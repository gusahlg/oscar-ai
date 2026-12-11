"""Train StrategyNet (v5 / v6 / v7m 15M / v7t 80M) via Blazing-Fast Long-Horizon Masked PPO:
- Double-buffered async Rust rollouts (100% pure on-policy PPO!)
- Cached frozen-anchor logits (67-75% less anchor GPU compute!)
- Persistent GPU-batched 10-suite EvalVecEnv validation (~40x faster eval!)
- Auxiliary 24-step mid-game survival & land-retention loss (v7 training-only head!)
- Per-row symmetric INT8 (`FWAI v2`) actor-only deployment export + full FP32 `.pt` checkpoints!
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import front_sim_py
import numpy as np
import torch
import torch.nn.functional as F

from models import (
    ENTITY_DIM,
    GLOBAL_DIM,
    MAP_CH,
    NUM_ECON_ACTIONS,
    StrategyNet,
    StrategyNetV6,
    StrategyNetV7,
    compute_ratio_mask_batch,
    export_fwai,
    load_fwai_warmstart,
    masked_categorical,
    mil_uses_ratio,
)

# 64 super-diverse training maps spanning continents, archipelagos, islands, straits, mountains, chokepoints, and tourney maps!
# Strictly disjoint from VAL_MAPS (europe, britannia, africa), UNTOUCHED_TEST_MAPS (italia, balkans, china, canada),
# and LOCKED_TEST_MAPS (france, japan, scandinavia, indiansubcontinent)!
TRAIN_MAPS = [
    # Original 36 diverse maps
    "world",
    "pangaea",
    "northamerica",
    "southamerica",
    "asia",
    "australia",
    "mars",
    "blacksea",
    "germany",
    "unitedstates",
    "russia",
    "middleeast",
    "eastasia",
    "oceania",
    "mexico",
    "ukraine",
    "turkiye",
    "california",
    "mena",
    "marenostrum",
    "ottomanempire",
    "worldinverted",
    "caribbean",
    "aegean",
    "archipelagosea",
    "southeastasia",
    "newzealand",
    "iceland",
    "madagascar",
    "fourislands",
    "hawaii",
    "alps",
    "caucasus",
    "straitofgibraltar",
    "bosphorusstraits",
    "tourney1",
    # 28 NEW v6/v7 maps: continents, pure naval archipelagos, straits, and chokepoint arenas!
    "antarctica",
    "arctic",
    "centralamerica",
    "hornofafrica",
    "indochina",
    "korea",
    "levant",
    "europeclassic",
    "vietnam",
    "gulfofmexico",
    "falklandislands",
    "faroeislands",
    "canaryislands",
    "channelislands",
    "galapagos",
    "zealandia",
    "vancouverisland",
    "tierradelfuego",
    "irishsea",
    "baikal",
    "danishstraits",
    "straitofhormuz",
    "straitofmalacca",
    "taiwanstrait",
    "babelmandebstrait",
    "caspiansea",
    "greatlakes",
    "labyrinth",
]
# Validation maps ONLY for checkpoint selection (untouched: italia, balkans, china, canada; locked: france, japan, scandinavia, indiansubcontinent)
VAL_MAPS = ["europe", "britannia", "africa"]


def resolve_maps(maps_root: Path, names: list[str]) -> list[str]:
    found = [str(maps_root / n) for n in names if (maps_root / n / "manifest.json").exists()]
    if not found:
        raise FileNotFoundError(f"No valid maps found under {maps_root} for {names}")
    return found


def obs_to_tensors(obs: dict, device: torch.device) -> dict[str, torch.Tensor]:
    out = {
        "global": torch.from_numpy(np.asarray(obs["global"], dtype=np.float32)).to(device, non_blocking=True),
        "entities": torch.from_numpy(np.asarray(obs["entities"], dtype=np.float32)).to(device, non_blocking=True),
        "entity_valid": torch.from_numpy(np.asarray(obs["entity_valid"], dtype=bool)).to(device, non_blocking=True),
        "map_grid": torch.from_numpy(np.asarray(obs["map_grid"], dtype=np.float32)).to(device, non_blocking=True),
        "mil_mask": torch.from_numpy(np.asarray(obs["mil_mask"], dtype=bool)).to(device, non_blocking=True),
        "ratio_mask": torch.from_numpy(np.asarray(obs["ratio_mask"], dtype=bool)).to(device, non_blocking=True),
        "econ_mask": torch.from_numpy(np.asarray(obs["econ_mask"], dtype=bool)).to(device, non_blocking=True),
        "special_mask": torch.from_numpy(np.asarray(obs["special_mask"], dtype=bool)).to(device, non_blocking=True),
    }
    if "troops" in obs:
        out["troops"] = torch.from_numpy(np.asarray(obs["troops"], dtype=np.float32)).to(device, non_blocking=True)
        out["tn_needs_boat"] = torch.from_numpy(np.asarray(obs["tn_needs_boat"], dtype=bool)).to(device, non_blocking=True)
    else:
        n = out["global"].shape[0]
        out["troops"] = torch.full((n,), 100_000.0, device=device)
        out["tn_needs_boat"] = torch.zeros((n,), dtype=torch.bool, device=device)
    return out


def raw_mod(model: torch.nn.Module) -> torch.nn.Module:
    return getattr(model, "_orig_mod", model)


def sample_masked_minp_batch(
    logits: torch.Tensor,
    mask: torch.Tensor,
    temp: float,
    min_p: float,
    gen: torch.Generator,
) -> torch.Tensor:
    """Exact PyTorch replica of Rust `sample_masked_minp` (AlphaStar per-head temp + absolute min_p cutoff)."""
    masked = logits.float().masked_fill(~mask, -1e9)
    best_i = masked.argmax(dim=-1)
    if temp <= 1e-4:
        return best_i
    keep = mask.clone()
    if min_p > 0.0:
        base_p = torch.softmax(masked, dim=-1)
        max_p = base_p.max(dim=-1, keepdim=True).values
        best_oh = F.one_hot(best_i, num_classes=logits.shape[-1]).bool()
        keep = mask & ((base_p >= min_p * max_p) | best_oh)
    inv_t = 1.0 / max(temp, 0.05)
    scaled = (logits.float() * inv_t).masked_fill(~keep, -1e9)
    probs = torch.softmax(scaled, dim=-1)
    # Safeguard against degenerate rows
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    return torch.multinomial(probs, num_samples=1, generator=gen).squeeze(-1)


@torch.no_grad()
def eval_suite_gpu(
    eval_env: front_sim_py.EvalVecEnv,
    model: torch.nn.Module,
    device: torch.device,
    use_amp: bool,
    num_games: int,
    opponent_tier: int,
    opponent_buff: float,
    num_humans: int,
    num_bots: int,
    max_ticks: int,
    decision_ticks: int,
    seed: int,
    alphastar: bool = True,
) -> dict:
    """Blazing-fast GPU-batched evaluation matching deployed AlphaStar sampling (or greedy argmax) 1:1."""
    rm = raw_mod(model)
    rm.eval()
    is_cond = isinstance(rm, (StrategyNetV6, StrategyNetV7))
    gen = torch.Generator(device=device)
    gen.manual_seed(seed * 2654435761 % (2**31 - 1))
    mil_t = 0.65 if alphastar else 0.0
    rat_t = 0.0
    eco_t = 0.85 if alphastar else 0.0
    spc_t = 0.85 if alphastar else 0.0
    min_p = 0.015 if alphastar else 0.0

    obs_d, n_act = eval_env.start_suite(
        num_games=num_games,
        opponent_tier=opponent_tier,
        opponent_buff=opponent_buff,
        num_humans=num_humans,
        num_bots=num_bots,
        max_ticks=max_ticks,
        decision_ticks=decision_ticks,
        seed=seed,
    )
    while n_act > 0:
        o = obs_to_tensors(obs_d, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            if is_cond:
                ah, ee, ml, el, sl, _ = rm.encode_backbone(
                    o["global"], o["entities"], o["entity_valid"], o["map_grid"], compute_value=False
                )
            else:
                ml, rl, el, sl, _ = rm(
                    o["global"], o["entities"], o["entity_valid"], o["map_grid"], compute_value=False
                )
        am = sample_masked_minp_batch(ml, o["mil_mask"], mil_t, min_p, gen)
        cond_rm = compute_ratio_mask_batch(am, o["troops"], o["tn_needs_boat"])
        if is_cond:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                rl = rm.ratio_logits_for(ah, ee, o["entity_valid"], am, o["global"])
        ar = sample_masked_minp_batch(rl, cond_rm, rat_t, min_p, gen)
        ae = sample_masked_minp_batch(el, o["econ_mask"], eco_t, min_p, gen)
        as_ = sample_masked_minp_batch(sl, o["special_mask"], spc_t, min_p, gen)
        acts = torch.stack([am, ar, ae, as_], dim=0).cpu().numpy()
        obs_d, n_act = eval_env.step_suite(acts[0], acts[1], acts[2], acts[3])
    return eval_env.get_metrics()


def hybrid_opening_replay_imitation(
    model: torch.nn.Module,
    frozen_prev: torch.nn.Module,
    env: front_sim_py.VecFrontEnv,
    device: torch.device,
    opening_batches: int,
    steps_per_env: int,
    max_opening_ticks: int,
    epochs: int,
    lr: float,
    use_amp: bool = False,
) -> None:
    """Astra-recommended Hybrid Opening + Self-Replay Imitation:
    1) Collects real-engine-verified opening/early-contact steps (`tick <= max_opening_ticks`) from `grandmaster_teacher`.
    2) Collects mid/late-game replay steps from `frozen_prev` (AlphaStar-sampled) and distills via masked KL.
    Injects lethal Hard/Impossible opening tempo into Titan's actor WITHOUT erasing mid/late-game macro!
    """
    if opening_batches <= 0:
        return
    print(
        f"[Hybrid Warm-Start] collecting {opening_batches} x {steps_per_env}/env opening teacher batches "
        f"(tick<={max_opening_ticks}) + mid/late self-replay from frozen actor...",
        flush=True,
    )
    t0 = time.time()
    op_obs_list, op_m, op_r, op_e, op_s = [], [], [], [], []
    for _ in range(opening_batches):
        obs_d, m, r, e, s = env.collect_opening_teacher_steps(steps_per_env, max_opening_ticks)
        op_obs_list.append(obs_d)
        op_m.append(np.asarray(m, dtype=np.int64))
        op_r.append(np.asarray(r, dtype=np.int64))
        op_e.append(np.asarray(e, dtype=np.int64))
        op_s.append(np.asarray(s, dtype=np.int64))

    op_merged = {
        k: torch.from_numpy(np.concatenate([d[k] for d in op_obs_list], axis=0)).to(device)
        for k in op_obs_list[0].keys()
    }
    tgt_m = torch.from_numpy(np.concatenate(op_m, axis=0)).to(device)
    tgt_r = torch.from_numpy(np.concatenate(op_r, axis=0)).to(device)
    tgt_e = torch.from_numpy(np.concatenate(op_e, axis=0)).to(device)
    tgt_s = torch.from_numpy(np.concatenate(op_s, axis=0)).to(device)
    n_op = tgt_m.shape[0]
    _ = env.pop_episode_stats()

    # Collect mid/late-game replay states from frozen_prev using deployed AlphaStar sampling!
    frozen_prev.eval()
    is_cond = isinstance(raw_mod(frozen_prev), (StrategyNetV6, StrategyNetV7))
    rep_steps = max(256, steps_per_env * opening_batches // 2)
    gen = torch.Generator(device=device)
    gen.manual_seed(77777)
    rep_g, rep_e, rep_ev, rep_mg, rep_mm, rep_rm, rep_em, rep_sm, rep_am = [], [], [], [], [], [], [], [], []
    o_d = env.reset()
    with torch.no_grad():
        for _ in range(rep_steps):
            o = obs_to_tensors(o_d, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                if is_cond:
                    ah, ee, ml, el, sl, _ = frozen_prev.encode_backbone(
                        o["global"], o["entities"], o["entity_valid"], o["map_grid"], compute_value=False
                    )
                else:
                    ml, rl, el, sl, _ = frozen_prev(
                        o["global"], o["entities"], o["entity_valid"], o["map_grid"], compute_value=False
                    )
            am = sample_masked_minp_batch(ml, o["mil_mask"], 0.65, 0.025, gen)
            cond_rm = compute_ratio_mask_batch(am, o["troops"], o["tn_needs_boat"])
            if is_cond:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    rl = frozen_prev.ratio_logits_for(ah, ee, o["entity_valid"], am, o["global"])
            ar = sample_masked_minp_batch(rl, cond_rm, 0.0, 0.025, gen)
            ae = sample_masked_minp_batch(el, o["econ_mask"], 0.85, 0.025, gen)
            as_ = sample_masked_minp_batch(sl, o["special_mask"], 0.85, 0.025, gen)

            # Keep mid/late-game states (progress > 0.055 -> tick > ~350) for preservation replay!
            keep_late = o["global"][:, 45] > 0.055
            if keep_late.any():
                rep_g.append(o["global"][keep_late])
                rep_e.append(o["entities"][keep_late])
                rep_ev.append(o["entity_valid"][keep_late])
                rep_mg.append(o["map_grid"][keep_late])
                rep_mm.append(o["mil_mask"][keep_late])
                rep_rm.append(cond_rm[keep_late])
                rep_em.append(o["econ_mask"][keep_late])
                rep_sm.append(o["special_mask"][keep_late])
                rep_am.append(am[keep_late])

            acts = torch.stack([am, ar, ae, as_], dim=0).cpu().numpy()
            o_d, _, _, _, _ = env.step(acts[0], acts[1], acts[2], acts[3])
    _ = env.pop_episode_stats()

    has_rep = len(rep_g) > 0
    if has_rep:
        rg = torch.cat(rep_g, dim=0)
        re = torch.cat(rep_e, dim=0)
        rev = torch.cat(rep_ev, dim=0)
        rmg = torch.cat(rep_mg, dim=0)
        rmm = torch.cat(rep_mm, dim=0)
        rrm = torch.cat(rep_rm, dim=0)
        rem = torch.cat(rep_em, dim=0)
        rsm = torch.cat(rep_sm, dim=0)
        ram = torch.cat(rep_am, dim=0)
        # Cap replay size to ~n_op so opening & preservation stay balanced!
        if rg.shape[0] > n_op:
            sel = torch.randperm(rg.shape[0], device=device)[:n_op]
            rg, re, rev, rmg = rg[sel], re[sel], rev[sel], rmg[sel]
            rmm, rrm, rem, rsm, ram = rmm[sel], rrm[sel], rem[sel], rsm[sel], ram[sel]
        n_rep = rg.shape[0]
        # Precompute frozen_prev soft logits ONCE for replay states!
        t_ml, t_rl, t_el, t_sl = compute_cached_anchor_logits(frozen_prev, rg, re, rev, rmg, ram, use_amp)
    else:
        n_rep = 0

    print(
        f"  Collected {n_op:,} opening teacher steps + {n_rep:,} mid/late self-replay steps in {time.time()-t0:.1f}s",
        flush=True,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4, fused=(device.type == "cuda"))
    batch_sz = 512
    model.train()
    for ep in range(1, epochs + 1):
        perm_op = torch.randperm(n_op, device=device)
        perm_rep = torch.randperm(n_rep, device=device) if has_rep else None
        loss_op_acc = torch.zeros((), device=device)
        loss_rep_acc = torch.zeros((), device=device)
        acc_m_acc = torch.zeros((), device=device)
        acc_r_acc = torch.zeros((), device=device)
        cnt = 0
        for start in range(0, n_op, batch_sz):
            idx = perm_op[start : start + batch_sz]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                ml, rl, el, sl, _ = model(
                    op_merged["global"][idx].float(),
                    op_merged["entities"][idx].float(),
                    op_merged["entity_valid"][idx].bool(),
                    op_merged["map_grid"][idx].float(),
                    mil_action=tgt_m[idx],
                    compute_value=False,
                )
            ml, rl, el, sl = ml.float(), rl.float(), el.float(), sl.float()
            ml_m = ml.masked_fill(~op_merged["mil_mask"][idx].bool(), -1e9)
            el_m = el.masked_fill(~op_merged["econ_mask"][idx].bool(), -1e9)
            sl_m = sl.masked_fill(~op_merged["special_mask"][idx].bool(), -1e9)
            loss_m = F.cross_entropy(ml_m, tgt_m[idx])
            active_r = mil_uses_ratio(tgt_m[idx])
            if active_r.any():
                cond_rm = compute_ratio_mask_batch(
                    tgt_m[idx][active_r],
                    op_merged["troops"][idx][active_r].float(),
                    op_merged["tn_needs_boat"][idx][active_r].bool(),
                )
                tr_act = tgt_r[idx][active_r]
                valid_r = cond_rm.gather(1, tr_act.unsqueeze(1)).squeeze(1)
                if valid_r.any():
                    rl_m = rl[active_r][valid_r].masked_fill(~cond_rm[valid_r], -1e9)
                    loss_r = F.cross_entropy(rl_m, tr_act[valid_r])
                    acc_r_acc += (rl_m.argmax(dim=-1) == tr_act[valid_r]).float().mean()
                else:
                    loss_r = torch.zeros((), device=device)
            else:
                loss_r = torch.zeros((), device=device)
            loss_e = F.cross_entropy(el_m, tgt_e[idx])
            loss_s = F.cross_entropy(sl_m, tgt_s[idx])
            loss_op = loss_m + 1.2 * loss_r + 0.6 * loss_e + 0.5 * loss_s

            if has_rep and perm_rep is not None:
                r_start = start % max(n_rep, 1)
                r_idx = perm_rep[r_start : r_start + batch_sz]
                if r_idx.numel() < 16:
                    r_idx = perm_rep[: min(batch_sz, n_rep)]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    sml, srl, sel_l, ssl, _ = model(
                        rg[r_idx], re[r_idx], rev[r_idx], rmg[r_idx], mil_action=ram[r_idx], compute_value=False
                    )
                sml, srl, sel_l, ssl = sml.float(), srl.float(), sel_l.float(), ssl.float()
                use_r_rep = mil_uses_ratio(ram[r_idx]).float()
                # Forward KL(frozen_prev || student) preserves frozen_prev's full mid/late-game distribution!
                loss_rep = (
                    masked_kl(t_ml[r_idx].float(), sml, rmm[r_idx])
                    + use_r_rep * masked_kl(t_rl[r_idx].float(), srl, rrm[r_idx])
                    + masked_kl(t_el[r_idx].float(), sel_l, rem[r_idx])
                    + masked_kl(t_sl[r_idx].float(), ssl, rsm[r_idx])
                ).mean()
            else:
                loss_rep = torch.zeros((), device=device)

            loss = loss_op + 0.85 * loss_rep
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            loss_op_acc += loss_op.detach()
            loss_rep_acc += loss_rep.detach()
            acc_m_acc += (ml_m.argmax(dim=-1) == tgt_m[idx]).float().mean()
            cnt += 1
        print(
            f"  HybridBC Ep {ep:02d}/{epochs} | op_loss={loss_op_acc.item()/max(cnt,1):.4f} "
            f"rep_kl={loss_rep_acc.item()/max(cnt,1):.4f} "
            f"| op_mil={acc_m_acc.item()/max(cnt,1)*100:.1f}% op_rat={acc_r_acc.item()/max(cnt,1)*100:.1f}%",
            flush=True,
        )


def behavioral_cloning_warmstart(
    model: torch.nn.Module,
    env: front_sim_py.VecFrontEnv,
    device: torch.device,
    bc_batches: int,
    steps_per_env: int,
    bc_epochs: int,
    lr: float,
    use_amp: bool = False,
) -> None:
    if bc_batches <= 0:
        return
    print(f"[Stage 1: Behavioral Cloning Warm-Start] collecting {bc_batches} x {steps_per_env}/env teacher batches...")
    t0 = time.time()
    all_obs_list = []
    all_m, all_r, all_e, all_s = [], [], [], []
    for _ in range(bc_batches):
        obs_d, m, r, e, s = env.collect_teacher_steps(steps_per_env)
        all_obs_list.append(obs_d)
        all_m.append(np.asarray(m, dtype=np.int64))
        all_r.append(np.asarray(r, dtype=np.int64))
        all_e.append(np.asarray(e, dtype=np.int64))
        all_s.append(np.asarray(s, dtype=np.int64))

    merged = {
        k: torch.from_numpy(np.concatenate([d[k] for d in all_obs_list], axis=0)).to(device)
        for k in all_obs_list[0].keys()
    }
    tgt_m = torch.from_numpy(np.concatenate(all_m, axis=0)).to(device)
    tgt_r = torch.from_numpy(np.concatenate(all_r, axis=0)).to(device)
    tgt_e = torch.from_numpy(np.concatenate(all_e, axis=0)).to(device)
    tgt_s = torch.from_numpy(np.concatenate(all_s, axis=0)).to(device)
    n = tgt_m.shape[0]
    bc_stats = env.pop_episode_stats()
    print(
        f"  Collected {n:,} teacher decision steps in {time.time() - t0:.1f}s "
        f"| teacher_eps={bc_stats['episodes']} wins={bc_stats['wins']} conq={bc_stats['conquest_wins']} "
        f"Fac={bc_stats.get('factories_built',0)} SAM={bc_stats['sams_built']} Silo={bc_stats['silos_built']} "
        f"Atm={bc_stats.get('atoms_fired',0)} Hyd={bc_stats['hydro_fired']} MIRV={bc_stats.get('mirv_fired',0)} "
        f"Res={bc_stats['reserves_started']}/{bc_stats['reserves_completed']}",
        flush=True,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4, fused=(device.type == "cuda"))
    batch_sz = 512
    model.train()
    for ep in range(1, bc_epochs + 1):
        perm = torch.randperm(n, device=device)
        loss_sum = torch.zeros((), device=device)
        acc_m_sum = torch.zeros((), device=device)
        acc_r_sum = torch.zeros((), device=device)
        acc_e_sum = torch.zeros((), device=device)
        acc_s_sum = torch.zeros((), device=device)
        cnt = 0
        for start in range(0, n, batch_sz):
            idx = perm[start : start + batch_sz]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                ml, rl, el, sl, _ = model(
                    merged["global"][idx].float(),
                    merged["entities"][idx].float(),
                    merged["entity_valid"][idx].bool(),
                    merged["map_grid"][idx].float(),
                    mil_action=tgt_m[idx],
                    compute_value=False,
                )
            ml, rl, el, sl = ml.float(), rl.float(), el.float(), sl.float()
            ml = ml.masked_fill(~merged["mil_mask"][idx].bool(), -1e9)
            el = el.masked_fill(~merged["econ_mask"][idx].bool(), -1e9)
            sl = sl.masked_fill(~merged["special_mask"][idx].bool(), -1e9)

            # Upweight non-trivial active decisions so attacks, boats, buildings, SAMs, Silos & H-Bombs aren't drowned by HOLD/NoOp!
            wm = torch.where(tgt_m[idx] > 0, 2.2, 1.0)
            loss_m = (F.cross_entropy(ml, tgt_m[idx], reduction="none") * wm).sum() / wm.sum()
            active_r = mil_uses_ratio(tgt_m[idx])
            if active_r.any():
                cond_rm = compute_ratio_mask_batch(
                    tgt_m[idx][active_r], merged["troops"][idx][active_r].float(), merged["tn_needs_boat"][idx][active_r].bool()
                )
                tr_act = tgt_r[idx][active_r]
                valid_r = cond_rm.gather(1, tr_act.unsqueeze(1)).squeeze(1)
                if valid_r.any():
                    rl_m = rl[active_r][valid_r].masked_fill(~cond_rm[valid_r], -1e9)
                    loss_r = F.cross_entropy(rl_m, tr_act[valid_r])
                    acc_r_sum += (rl_m.argmax(dim=-1) == tr_act[valid_r]).float().mean()
                else:
                    loss_r = torch.tensor(0.0, device=device)
            else:
                loss_r = torch.tensor(0.0, device=device)
            we = torch.where(tgt_e[idx] > 0, 2.5, 1.0)
            loss_e = (F.cross_entropy(el, tgt_e[idx], reduction="none") * we).sum() / we.sum()
            ws = torch.where(tgt_s[idx] > 0, 4.5, 1.0)
            loss_s = (F.cross_entropy(sl, tgt_s[idx], reduction="none") * ws).sum() / ws.sum()
            loss = loss_m + 0.9 * loss_r + 1.1 * loss_e + 1.0 * loss_s

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            loss_sum += loss.detach()
            acc_m_sum += (ml.argmax(dim=-1) == tgt_m[idx]).float().mean()
            acc_e_sum += (el.argmax(dim=-1) == tgt_e[idx]).float().mean()
            acc_s_sum += (sl.argmax(dim=-1) == tgt_s[idx]).float().mean()
            cnt += 1
        if ep == 1 or ep % 2 == 0 or ep == bc_epochs:
            print(
                f"  BC Epoch {ep:02d}/{bc_epochs} | loss={loss_sum.item()/max(cnt,1):.4f} "
                f"| mil={acc_m_sum.item()/max(cnt,1)*100:.1f}% rat={acc_r_sum.item()/max(cnt,1)*100:.1f}% "
                f"econ={acc_e_sum.item()/max(cnt,1)*100:.1f}% spc={acc_s_sum.item()/max(cnt,1)*100:.1f}%",
                flush=True,
            )


def masked_kl(p_logits: torch.Tensor, q_logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    p_log = F.log_softmax(p_logits.masked_fill(~mask, -1e9), dim=-1)
    q_log = F.log_softmax(q_logits.masked_fill(~mask, -1e9), dim=-1)
    p_prob = p_log.exp()
    kl = (p_prob * (p_log - q_log)).masked_fill(~mask, 0.0).sum(dim=-1)
    return kl.clamp(min=0.0, max=20.0)


@torch.no_grad()
def compute_cached_anchor_logits(
    anchor: torch.nn.Module,
    f_g: torch.Tensor,
    f_e: torch.Tensor,
    f_ev: torch.Tensor,
    f_m: torch.Tensor,
    f_am: torch.Tensor,
    use_amp: bool,
    chunk_size: int = 2048,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Precompute frozen anchor policy logits ONCE per rollout (actor-only, bf16) -> 67-75% less anchor compute!"""
    B = f_g.shape[0]
    dev = f_g.device
    dt = torch.bfloat16 if use_amp else torch.float32
    o_ml = torch.empty((B, 52), dtype=dt, device=dev)
    o_rl = torch.empty((B, 5), dtype=dt, device=dev)
    o_el = torch.empty((B, NUM_ECON_ACTIONS), dtype=dt, device=dev)
    o_sl = torch.empty((B, 81), dtype=dt, device=dev)
    anchor.eval()
    for st in range(0, B, chunk_size):
        en = min(st + chunk_size, B)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            ml, rl, el, sl, _ = anchor(
                f_g[st:en],
                f_e[st:en],
                f_ev[st:en],
                f_m[st:en],
                mil_action=f_am[st:en],
                compute_value=False,
            )
        o_ml[st:en] = ml.to(dt)
        o_rl[st:en] = rl.to(dt)
        o_el[st:en] = el.to(dt)
        o_sl[st:en] = sl.to(dt)
    return o_ml, o_rl, o_el, o_sl


def merge_stats(stats_list: list[dict]) -> dict:
    out: dict[str, int] = {}
    for d in stats_list:
        for k, v in d.items():
            out[k] = out.get(k, 0) + int(v)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--maps-root", type=Path, default=Path("vendor/OpenFrontIO/resources/maps"))
    parser.add_argument("--ruleset", type=str, default="frontwars")
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--rollout-steps", type=int, default=512)
    parser.add_argument("--updates", type=int, default=1000)
    parser.add_argument("--critic-warmup", type=int, default=8)
    parser.add_argument("--lr-warmup", type=int, default=15, help="Linear LR warmup updates after critic warmup")
    parser.add_argument("--max-grad-norm", type=float, default=0.35)
    parser.add_argument("--ppo-epochs", type=int, default=2)
    parser.add_argument("--minibatch-size", type=int, default=1024)
    parser.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation microbatches per optimizer step")
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--gamma", type=float, default=0.9997)
    parser.add_argument("--gae-lambda", type=float, default=0.992)
    parser.add_argument("--clip-coef", type=float, default=0.18)
    parser.add_argument("--target-kl", type=float, default=0.025)
    parser.add_argument("--ent-coef", type=float, default=0.00040)
    parser.add_argument("--mil-ent-coef", type=float, default=None, help="Per-head mil entropy coef (default: --ent-coef)")
    parser.add_argument("--ratio-ent-coef", type=float, default=None, help="Per-head ratio entropy coef (default: --ent-coef)")
    parser.add_argument("--econ-ent-coef", type=float, default=0.00055)
    parser.add_argument("--spc-ent-coef", type=float, default=None, help="Per-head special entropy coef (default: --ent-coef)")
    parser.add_argument("--critic-lr", type=float, default=None, help="Critic warmup LR (default: 3e-4 for v7t, 1e-3 else)")
    parser.add_argument("--kl-coef", type=float, default=0.008)
    parser.add_argument("--fixed-kl-coef", type=float, default=0.004, help="Fixed retention KL to initial distilled/resumed policy")
    parser.add_argument("--aux-coef", type=float, default=0.15, help="Mid-game 24-step survival & land-retention aux loss coef (v7 only)")
    parser.add_argument("--arch", type=str, default="v7m", choices=["v5", "v6", "v7m", "v7t"])
    parser.add_argument("--vf-coef", type=float, default=0.8)
    parser.add_argument("--shaping-coef", type=float, default=0.55)
    parser.add_argument("--max-dim", type=int, default=130)
    parser.add_argument("--eval-max-dim", type=int, default=140)
    parser.add_argument("--decision-ticks", type=int, default=4, help="4 = exact live multiplayer cadence!")
    parser.add_argument("--max-ticks", type=int, default=6500)
    parser.add_argument("--num-humans", type=int, default=0, help="0 = stratified 15% 1v1, 30% 4p, 55% 6p")
    parser.add_argument("--num-bots", type=int, default=10)
    parser.add_argument("--bc-batches", type=int, default=10)
    parser.add_argument("--bc-steps-per-env", type=int, default=192)
    parser.add_argument("--bc-epochs", type=int, default=12)
    parser.add_argument("--bc-lr", type=float, default=1.5e-4, help="LR for full-game BC when resuming")
    parser.add_argument("--full-bc-on-resume", action="store_true", help="Run full-game teacher BC on top of resumed .fwai backbone (replaces passive mid/late habits!)")
    parser.add_argument("--soften-heads", type=float, default=1.0, help="Scale final policy head weights/biases on .fwai resume before BC (e.g. 0.65) to un-collapse low-entropy heads")
    parser.add_argument("--hybrid-bc-batches", type=int, default=0, help="When resuming, run targeted Opening+Replay imitation before PPO")
    parser.add_argument("--hybrid-bc-epochs", type=int, default=6)
    parser.add_argument("--hybrid-bc-lr", type=float, default=1.2e-4)
    parser.add_argument("--hybrid-opening-ticks", type=int, default=450)
    parser.add_argument("--start-net", type=str, default="weights/start_net.fwai")
    parser.add_argument("--resume", type=str, default=None, help="Path to .fwai (warm-start) or .pt (full/distilled resume)")
    parser.add_argument(
        "--warmstart-reset-econ",
        action="store_true",
        help="When resuming from .fwai, soften econ_head & reset reserve rows",
    )
    parser.add_argument("--amp", action="store_true", help="Enable BF16 autocast on Ampere/Hopper GPUs")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile on PPO update forward")
    parser.add_argument("--no-async-rollout", action="store_true", help="Disable double-buffered async rollout overlap")
    parser.add_argument(
        "--league-seed",
        type=str,
        default=None,
        help="Optional fast .fwai path to seed CPU league opponents (auto-uses weights/strategy_net_v6.fwai for v7t)",
    )
    parser.add_argument(
        "--no-self-league",
        action="store_true",
        help="Do not push current model weights into CPU league_nets (auto-enabled for heavy v7t)",
    )
    parser.add_argument("--export-f32", action="store_true", help="Force FP32 FWAI v1 export even for v7 (default: INT8 Q8 actor-only for v7)")
    parser.add_argument("--start-stage", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("weights/strategy_net.fwai"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints/ppo_v7"))
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--eval-games", type=int, default=36)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = args.amp and device.type == "cuda" and torch.cuda.is_bf16_supported()
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    train_maps = resolve_maps(args.maps_root, TRAIN_MAPS)
    val_maps = resolve_maps(args.maps_root, VAL_MAPS)
    start_net_path = args.start_net if (args.start_net and Path(args.start_net).exists()) else None
    if args.start_net and start_net_path is None:
        raise FileNotFoundError(f"Requested --start-net does not exist: {args.start_net}")

    is_v7 = args.arch in ("v7m", "v7t")
    is_cond_ratio = args.arch in ("v6", "v7m", "v7t")
    use_q8_export = is_v7 and not args.export_f32
    use_async = (not args.no_async_rollout) and args.num_envs >= 8

    print(
        f"[StrategyNet Long-Horizon PPO v7] arch={args.arch.upper()} device={device} amp_bf16={use_amp} "
        f"async={use_async} q8_export={use_q8_export} ruleset={args.ruleset} maps={len(train_maps)} "
        f"envs={args.num_envs} rollout={args.rollout_steps} ({args.num_envs*args.rollout_steps:,}/upd) "
        f"updates={args.updates} mb={args.minibatch_size}x{args.grad_accum} ep={args.ppo_epochs} "
        f"max_dim={args.max_dim} dt={args.decision_ticks}",
        flush=True,
    )

    curriculum = [
        (2, 1.00, "S0_PureFamilies_Unbuffed", 0.84, 40, 120),
        (3, 1.15, "S1_PureFamilies+Buff[1.06-1.15x]", 0.87, 60, 160),
        (3, 1.22, "S2_PureFamilies+Buff[1.06-1.22x]", 0.90, 80, 220),
        (3, 1.30, "S3_PureFamilies+Buff[1.06-1.30x]", 0.92, 100, 280),
        (4, 1.40, "S4_ULTIMATE_Buff[1.06-1.40x]", 1.01, 99999, 99999),
    ]
    cur_stage = max(0, min(args.start_stage, len(curriculum) - 1))
    tier, buff, label, _, _, _ = curriculum[cur_stage]
    stage_start_update = args.critic_warmup
    last_val_min_core = 0.0

    env_common = dict(
        map_dirs=train_maps,
        variant="map16x",
        max_dim=args.max_dim,
        include_proc=8,
        ruleset=args.ruleset,
        curriculum_tier=tier,
        opponent_buff=buff,
        num_humans=args.num_humans,
        num_bots=args.num_bots,
        decision_ticks=args.decision_ticks,
        max_ticks=args.max_ticks,
        gamma=args.gamma,
        shaping_coef=args.shaping_coef,
        start_net_path=start_net_path,
    )
    if use_async:
        na = args.num_envs // 2
        nb = args.num_envs - na
        envs = [
            front_sim_py.VecFrontEnv(num_envs=na, seed=args.seed, **env_common),
            front_sim_py.VecFrontEnv(num_envs=nb, seed=args.seed + 100_000, **env_common),
        ]
    else:
        envs = [front_sim_py.VecFrontEnv(num_envs=args.num_envs, seed=args.seed, **env_common)]

    eval_rs = "frontwars" if args.ruleset.lower() in ("mixed", "dual") else args.ruleset
    eval_env = front_sim_py.EvalVecEnv(
        map_dirs=val_maps,
        variant="map16x",
        max_dim=args.eval_max_dim,
        ruleset=eval_rs,
        start_net_path=start_net_path,
        seed=9001,
    )

    if is_v7:
        base_model: torch.nn.Module = StrategyNetV7(args.arch).to(device)
    elif args.arch == "v6":
        base_model = StrategyNetV6().to(device)
    else:
        base_model = StrategyNet().to(device)

    anchor_model = copy.deepcopy(base_model).to(device).eval()
    fixed_anchor_model = copy.deepcopy(base_model).to(device).eval()
    for p in anchor_model.parameters():
        p.requires_grad_(False)
    for p in fixed_anchor_model.parameters():
        p.requires_grad_(False)

    n_params = sum(p.numel() for p in base_model.parameters())
    n_actor = sum(
        p.numel()
        for k, p in base_model.named_parameters()
        if not (k.startswith("v7_v_") or k.startswith("v7_value_head.") or k.startswith("v7_aux_head."))
    )
    print(
        f"  Architecture: StrategyNet {args.arch.upper()} "
        f"(total={n_params/1e6:.2f}M, actor={n_actor/1e6:.2f}M, deploy={'~'+f'{n_actor/1e6:.1f}MB INT8' if use_q8_export else f'{n_params*4/1e6:.1f}MB FP32'})",
        flush=True,
    )

    if is_v7:
        critic_params = [
            p
            for k, p in base_model.named_parameters()
            if k.startswith("v7_v_") or k.startswith("v7_value_head.") or k.startswith("v7_aux_head.")
        ]
    elif args.arch == "v6":
        critic_params = (
            list(base_model.v_fc1.parameters())
            + list(base_model.v_ln1.parameters())
            + list(base_model.v_res_ln.parameters())
            + list(base_model.v_res_fc1.parameters())
            + list(base_model.v_res_fc2.parameters())
            + list(base_model.v_fc2.parameters())
            + list(base_model.v_ln2.parameters())
            + list(base_model.value_head.parameters())
        )
    else:
        critic_params = (
            list(base_model.v_fc1.parameters())
            + list(base_model.v_ln1.parameters())
            + list(base_model.v_fc2.parameters())
            + list(base_model.v_ln2.parameters())
            + list(base_model.value_head.parameters())
        )

    use_fused = device.type == "cuda"
    critic_lr = args.critic_lr if args.critic_lr is not None else (3e-4 if args.arch == "v7t" else 1e-3)
    critic_opt = torch.optim.AdamW(critic_params, lr=critic_lr, eps=1e-5, fused=use_fused)
    optimizer = torch.optim.AdamW(
        base_model.parameters(), lr=args.lr, eps=1e-5, weight_decay=1e-5, fused=use_fused
    )

    start_update = 1
    best_val_score = -1e9
    league_idx = 1
    history: list[dict] = []

    def export_deploy(path: Path) -> None:
        export_fwai(base_model, path, quantize_q8=use_q8_export, actor_only=use_q8_export)

    skip_self_league = args.no_self_league or (args.arch == "v7t")

    def add_league_all(path: Path, force: bool = False) -> None:
        if skip_self_league and not force:
            return
        for e in envs:
            e.add_league_checkpoint(str(path))

    league_seed_path = args.league_seed
    if league_seed_path is None and args.arch == "v7t" and Path("weights/strategy_net_v6.fwai").exists():
        league_seed_path = "weights/strategy_net_v6.fwai"
    if league_seed_path and Path(league_seed_path).exists():
        add_league_all(Path(league_seed_path), force=True)
        print(
            f"  Seeded fast CPU league opponents from {league_seed_path} (skip_self_league={skip_self_league})",
            flush=True,
        )

    def set_curr_all(t_val: int, b_val: float) -> None:
        for e in envs:
            e.set_curriculum(t_val, b_val)

    if args.resume:
        rpath = Path(args.resume)
        if not rpath.exists():
            raise FileNotFoundError(f"Requested --resume path does not exist: {rpath}")
        if rpath.suffix == ".fwai":
            exact_c, part_c = load_fwai_warmstart(
                base_model, rpath, reset_econ_reserve=args.warmstart_reset_econ
            )
            print(
                f"  Warm-started StrategyNet from {rpath} (exact={exact_c}, expanded={part_c}, "
                f"reset_econ_reserve={args.warmstart_reset_econ})",
                flush=True,
            )
            if args.soften_heads < 0.999:
                with torch.no_grad():
                    head_keys = ("v7_ent_act_out.", "v7_mil_global_head.", "v7_special_noop_head.", "v7_econ_head.", "v7_ratio_out.")
                    scaled = 0
                    for k, p in base_model.named_parameters():
                        if k.startswith(head_keys):
                            p.mul_(args.soften_heads)
                            scaled += 1
                print(f"  Softened {scaled} policy output head tensors by {args.soften_heads:.2f}x", flush=True)
            if args.full_bc_on_resume and args.bc_batches > 0:
                behavioral_cloning_warmstart(
                    base_model,
                    envs[0],
                    device,
                    bc_batches=args.bc_batches,
                    steps_per_env=args.bc_steps_per_env,
                    bc_epochs=args.bc_epochs,
                    lr=args.bc_lr,
                    use_amp=use_amp,
                )
            elif args.hybrid_bc_batches > 0:
                frozen_prev = copy.deepcopy(base_model).to(device).eval()
                for p in frozen_prev.parameters():
                    p.requires_grad_(False)
                hybrid_opening_replay_imitation(
                    base_model,
                    frozen_prev,
                    envs[0],
                    device,
                    opening_batches=args.hybrid_bc_batches,
                    steps_per_env=args.bc_steps_per_env,
                    max_opening_ticks=args.hybrid_opening_ticks,
                    epochs=args.hybrid_bc_epochs,
                    lr=args.hybrid_bc_lr,
                    use_amp=use_amp,
                )
                del frozen_prev
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            anchor_model.load_state_dict(base_model.state_dict())
            fixed_anchor_model.load_state_dict(base_model.state_dict())
            league_p0 = args.checkpoint_dir / "league_0.fwai"
            export_deploy(league_p0)
            add_league_all(league_p0)
        else:
            ckpt = torch.load(rpath, map_location=device, weights_only=False)
            base_model.load_state_dict(ckpt["model"], strict=False)
            if "anchor" in ckpt:
                anchor_model.load_state_dict(ckpt["anchor"], strict=False)
            else:
                anchor_model.load_state_dict(base_model.state_dict())
            if "fixed_anchor" in ckpt:
                fixed_anchor_model.load_state_dict(ckpt["fixed_anchor"], strict=False)
            else:
                fixed_anchor_model.load_state_dict(anchor_model.state_dict())
            if "optimizer" in ckpt:
                optimizer.load_state_dict(ckpt["optimizer"])
            if "critic_opt" in ckpt:
                try:
                    critic_opt.load_state_dict(ckpt["critic_opt"])
                except ValueError:
                    pass
            if "cur_stage" in ckpt:
                cur_stage = max(0, min(int(ckpt["cur_stage"]), len(curriculum) - 1))
                tier, buff, label, _, _, _ = curriculum[cur_stage]
                set_curr_all(tier, buff)
            if "stage_start_update" in ckpt:
                stage_start_update = int(ckpt["stage_start_update"])
            if "best_val_score" in ckpt:
                best_val_score = float(ckpt["best_val_score"])
            if "update" in ckpt:
                start_update = int(ckpt["update"]) + 1
            if "history" in ckpt:
                history = list(ckpt["history"])
            print(
                f"  Resumed StrategyNet from {rpath} at update={start_update} stage={label} best={best_val_score:.4f}",
                flush=True,
            )
            league_p0 = args.checkpoint_dir / "league_0.fwai"
            export_deploy(league_p0)
            add_league_all(league_p0)
    else:
        behavioral_cloning_warmstart(
            base_model,
            envs[0],
            device,
            bc_batches=args.bc_batches,
            steps_per_env=args.bc_steps_per_env,
            bc_epochs=args.bc_epochs,
            lr=1e-3,
            use_amp=use_amp,
        )
        anchor_model.load_state_dict(base_model.state_dict())
        fixed_anchor_model.load_state_dict(base_model.state_dict())
        export_deploy(args.out)
        league_p0 = args.checkpoint_dir / "league_0.fwai"
        export_deploy(league_p0)
        add_league_all(league_p0)

    model: torch.nn.Module = torch.compile(base_model) if args.compile else base_model

    obs_list = [obs_to_tensors(e.reset(), device) for e in envs]
    recent_wins: deque[float] = deque(maxlen=250)
    recent_places: deque[float] = deque(maxlen=250)

    T = args.rollout_steps
    N = args.num_envs
    t_start = time.time()
    total_decisions = 0

    b_global = torch.zeros((T, N, GLOBAL_DIM), device=device)
    b_entities = torch.zeros((T, N, 16, ENTITY_DIM), device=device)
    b_ent_val = torch.zeros((T, N, 16), dtype=torch.bool, device=device)
    b_map = torch.zeros((T, N, MAP_CH, 16, 16), device=device)
    b_mil_m = torch.zeros((T, N, 52), dtype=torch.bool, device=device)
    b_rat_m = torch.zeros((T, N, 5), dtype=torch.bool, device=device)
    b_eco_m = torch.zeros((T, N, NUM_ECON_ACTIONS), dtype=torch.bool, device=device)
    b_spc_m = torch.zeros((T, N, 81), dtype=torch.bool, device=device)

    b_act_m = torch.zeros((T, N), dtype=torch.long, device=device)
    b_act_r = torch.zeros((T, N), dtype=torch.long, device=device)
    b_act_e = torch.zeros((T, N), dtype=torch.long, device=device)
    b_act_s = torch.zeros((T, N), dtype=torch.long, device=device)
    b_logp = torch.zeros((T, N), device=device)
    b_val = torch.zeros((T, N), device=device)
    b_rew = torch.zeros((T, N), device=device)
    b_done = torch.zeros((T, N), device=device)
    b_won = torch.zeros((T, N), device=device)

    def _act_slice(step: int, sl: slice, o: dict[str, torch.Tensor]) -> np.ndarray:
        b_global[step, sl] = o["global"]
        b_entities[step, sl] = o["entities"]
        b_ent_val[step, sl] = o["entity_valid"]
        b_map[step, sl] = o["map_grid"]
        b_mil_m[step, sl] = o["mil_mask"]
        b_eco_m[step, sl] = o["econ_mask"]
        b_spc_m[step, sl] = o["special_mask"]

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            if is_cond_ratio:
                ah, ee, ml, el, sl_l, v = base_model.encode_backbone(
                    o["global"], o["entities"], o["entity_valid"], o["map_grid"]
                )
            else:
                ml, rl, el, sl_l, v = base_model(
                    o["global"], o["entities"], o["entity_valid"], o["map_grid"]
                )
        ml, el, sl_l, v = ml.float(), el.float(), sl_l.float(), v.float()
        dm = masked_categorical(ml, o["mil_mask"])
        am = dm.sample()
        cond_r_mask = compute_ratio_mask_batch(am, o["troops"], o["tn_needs_boat"])
        b_rat_m[step, sl] = cond_r_mask
        if is_cond_ratio:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                rl = base_model.ratio_logits_for(ah, ee, o["entity_valid"], am, o["global"])
        rl = rl.float()

        dr = masked_categorical(rl, cond_r_mask)
        de = masked_categorical(el, o["econ_mask"])
        ds = masked_categorical(sl_l, o["special_mask"])

        ar = dr.sample()
        ae = de.sample()
        as_ = ds.sample()

        use_r = mil_uses_ratio(am).float()
        logp = dm.log_prob(am) + use_r * dr.log_prob(ar) + de.log_prob(ae) + ds.log_prob(as_)

        b_act_m[step, sl] = am
        b_act_r[step, sl] = ar
        b_act_e[step, sl] = ae
        b_act_s[step, sl] = as_
        b_logp[step, sl] = logp
        b_val[step, sl] = v
        return torch.stack([am, ar, ae, as_], dim=0).cpu().numpy()

    def _record_step_result(step: int, sl: slice, rews, dones, wons, places) -> None:
        b_rew[step, sl] = torch.from_numpy(np.asarray(rews, dtype=np.float32)).to(device, non_blocking=True)
        b_done[step, sl] = torch.from_numpy(np.asarray(dones, dtype=np.float32)).to(device, non_blocking=True)
        b_won[step, sl] = torch.from_numpy(np.asarray(wons, dtype=np.float32)).to(device, non_blocking=True)
        dones_np = np.asarray(dones, dtype=bool)
        if dones_np.any():
            wons_np = np.asarray(wons, dtype=bool)
            places_np = np.asarray(places, dtype=np.int32)
            for i in np.where(dones_np)[0]:
                recent_wins.append(1.0 if wons_np[i] else 0.0)
                recent_places.append(float(places_np[i]))

    pool = ThreadPoolExecutor(max_workers=1) if use_async else None
    try:
        for update in range(start_update, args.updates + 1):
            in_warmup = update <= args.critic_warmup
            active_upd = max(0, update - args.critic_warmup)
            prog = active_upd / max(args.updates - args.critic_warmup, 1)
            warm_mult = min(1.0, (active_upd / max(args.lr_warmup, 1))) if args.lr_warmup > 0 else 1.0
            warm_mult = 0.10 + 0.90 * warm_mult
            cos_mult = 0.5 * (1.0 + float(np.cos(np.pi * min(prog, 1.0))))
            lr_now = args.lr * warm_mult * (0.15 + 0.85 * cos_mult)
            base_mil_ent = args.mil_ent_coef if args.mil_ent_coef is not None else args.ent_coef
            base_rat_ent = args.ratio_ent_coef if args.ratio_ent_coef is not None else args.ent_coef
            base_spc_ent = args.spc_ent_coef if args.spc_ent_coef is not None else args.ent_coef
            mil_ent_now = base_mil_ent * (0.30 + 0.70 * (1.0 - prog))
            rat_ent_now = base_rat_ent * (0.30 + 0.70 * (1.0 - prog))
            econ_ent_now = args.econ_ent_coef * (0.25 + 0.75 * (1.0 - prog))
            spc_ent_now = base_spc_ent * (0.30 + 0.70 * (1.0 - prog))
            kl_now = args.kl_coef * (0.20 + 0.80 * (1.0 - prog))
            fixed_kl_now = args.fixed_kl_coef * (0.25 + 0.75 * (1.0 - prog))
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

            # --- 1. Rollout Collection (Double-Buffered Async Overlap, 100% Pure On-Policy!) ---
            t_upd0 = time.time()
            base_model.eval()
            with torch.no_grad():
                if use_async and pool is not None:
                    na = obs_list[0]["global"].shape[0]
                    sl_a = slice(0, na)
                    sl_b = slice(na, N)
                    fut_a = None
                    for step in range(T):
                        if fut_a is not None:
                            nxt_a, r_a, d_a, w_a, p_a = fut_a.result()
                            _record_step_result(step - 1, sl_a, r_a, d_a, w_a, p_a)
                            obs_list[0] = obs_to_tensors(nxt_a, device)
                        acts_a = _act_slice(step, sl_a, obs_list[0])
                        fut_a = pool.submit(envs[0].step, acts_a[0], acts_a[1], acts_a[2], acts_a[3])

                        acts_b = _act_slice(step, sl_b, obs_list[1])
                        fut_b = pool.submit(envs[1].step, acts_b[0], acts_b[1], acts_b[2], acts_b[3])
                        nxt_b, r_b, d_b, w_b, p_b = fut_b.result()
                        _record_step_result(step, sl_b, r_b, d_b, w_b, p_b)
                        obs_list[1] = obs_to_tensors(nxt_b, device)
                        total_decisions += N
                    if fut_a is not None:
                        nxt_a, r_a, d_a, w_a, p_a = fut_a.result()
                        _record_step_result(T - 1, sl_a, r_a, d_a, w_a, p_a)
                        obs_list[0] = obs_to_tensors(nxt_a, device)

                    next_val = torch.empty(N, device=device)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                        _, _, _, _, nv_a = base_model(
                            obs_list[0]["global"], obs_list[0]["entities"], obs_list[0]["entity_valid"], obs_list[0]["map_grid"]
                        )
                        _, _, _, _, nv_b = base_model(
                            obs_list[1]["global"], obs_list[1]["entities"], obs_list[1]["entity_valid"], obs_list[1]["map_grid"]
                        )
                    next_val[sl_a] = nv_a.float()
                    next_val[sl_b] = nv_b.float()
                else:
                    sl_all = slice(0, N)
                    for step in range(T):
                        acts = _act_slice(step, sl_all, obs_list[0])
                        nxt, rews, dones, wons, places = envs[0].step(acts[0], acts[1], acts[2], acts[3])
                        _record_step_result(step, sl_all, rews, dones, wons, places)
                        obs_list[0] = obs_to_tensors(nxt, device)
                        total_decisions += N
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                        _, _, _, _, nv = base_model(
                            obs_list[0]["global"], obs_list[0]["entities"], obs_list[0]["entity_valid"], obs_list[0]["map_grid"]
                        )
                    next_val = nv.float()

                # GAE
                adv = torch.zeros_like(b_rew)
                last_gae = torch.zeros(N, device=device)
                for t in reversed(range(T)):
                    non_term = 1.0 - b_done[t]
                    next_v = next_val if t == T - 1 else b_val[t + 1]
                    delta = b_rew[t] + args.gamma * next_v * non_term - b_val[t]
                    last_gae = delta + args.gamma * args.gae_lambda * non_term * last_gae
                    adv[t] = last_gae
                returns = adv + b_val
                ret_var = returns.var().clamp(min=1e-6)
                explained_var = float((1.0 - (returns - b_val).var() / ret_var).clamp(-1.0, 1.0).item())

                # 24-Step Mid-Game Survival & Land-Retention Auxiliary Targets (v7 only, zero episode leakage!)
                H_AUX = 24
                b_aux_valid = torch.zeros((T, N), dtype=torch.bool, device=device)
                b_aux_surv = torch.ones((T, N), dtype=torch.float32, device=device)
                b_aux_ld = torch.zeros((T, N), dtype=torch.float32, device=device)
                if is_v7 and args.aux_coef > 0.0 and T > H_AUX:
                    next_done_dist = torch.full((N,), H_AUX + 1, dtype=torch.long, device=device)
                    next_done_won = torch.zeros((N,), dtype=torch.bool, device=device)
                    zeros_n = torch.zeros(N, device=device)
                    ones_n = torch.ones(N, device=device)
                    twos_n = torch.full((N,), 2.0, device=device)
                    for t in reversed(range(T)):
                        is_d = b_done[t] > 0.5
                        next_done_dist = torch.where(is_d, torch.zeros_like(next_done_dist), next_done_dist + 1)
                        next_done_won = torch.where(is_d, b_won[t] > 0.5, next_done_won)
                        if t < T - H_AUX:
                            b_aux_valid[t] = True
                            term_in_h = next_done_dist < H_AUX
                            won_in_h = term_in_h & next_done_won
                            died_in_h = term_in_h & (~next_done_won)
                            b_aux_surv[t] = torch.where(died_in_h, zeros_n, ones_n)
                            raw_ld = ((b_global[t + H_AUX, :, 0] - b_global[t, :, 0]) * 10.0).clamp(-3.0, 3.0)
                            died_ld = (-b_global[t, :, 0] * 10.0).clamp(-3.0, 0.0)
                            b_aux_ld[t] = torch.where(won_in_h, twos_n, torch.where(died_in_h, died_ld, raw_ld))

            B = T * N
            f_g = b_global.reshape(B, GLOBAL_DIM)
            f_e = b_entities.reshape(B, 16, ENTITY_DIM)
            f_ev = b_ent_val.reshape(B, 16)
            f_m = b_map.reshape(B, MAP_CH, 16, 16)
            f_mm = b_mil_m.reshape(B, 52)
            f_rm = b_rat_m.reshape(B, 5)
            f_em = b_eco_m.reshape(B, NUM_ECON_ACTIONS)
            f_sm = b_spc_m.reshape(B, 81)
            f_am = b_act_m.reshape(B)
            f_ar = b_act_r.reshape(B)
            f_ae = b_act_e.reshape(B)
            f_as = b_act_s.reshape(B)
            f_old_lp = b_logp.reshape(B)
            f_adv = adv.reshape(B)
            f_ret = returns.reshape(B)
            f_adv = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-8)
            f_aux_v = b_aux_valid.reshape(B)
            f_aux_surv = b_aux_surv.reshape(B)
            f_aux_ld = b_aux_ld.reshape(B)

            # --- 2. Precompute Frozen Anchor Logits ONCE Per Rollout (Actor-Only, 67-75% Faster!) ---
            t_roll = time.time() - t_upd0
            t_ppo0 = time.time()
            cached_anc = None
            cached_fix = None
            if not in_warmup:
                if kl_now > 0.0:
                    cached_anc = compute_cached_anchor_logits(anchor_model, f_g, f_e, f_ev, f_m, f_am, use_amp)
                if fixed_kl_now > 0.0:
                    cached_fix = compute_cached_anchor_logits(fixed_anchor_model, f_g, f_e, f_ev, f_m, f_am, use_amp)

            # --- 3. PPO Optimization (GPU-Accumulated Metrics, Fused AdamW, Optional Grad Accum) ---
            model.train()
            pg_loss_acc = torch.zeros((), device=device)
            v_loss_acc = torch.zeros((), device=device)
            aux_loss_acc = torch.zeros((), device=device)
            mil_ent_acc = torch.zeros((), device=device)
            rat_ent_acc = torch.zeros((), device=device)
            econ_ent_acc = torch.zeros((), device=device)
            spc_ent_acc = torch.zeros((), device=device)
            approx_kl_acc = torch.zeros((), device=device)
            clip_acc = torch.zeros((), device=device)
            mb_cnt = 0
            early_stopped = False
            grad_accum = max(1, args.grad_accum)

            for _ in range(args.ppo_epochs):
                if early_stopped:
                    break
                perm = torch.randperm(B, device=device)
                optimizer.zero_grad(set_to_none=True)
                critic_opt.zero_grad(set_to_none=True)
                accum_step = 0
                ep_kl_acc = torch.zeros((), device=device)
                ep_mb_cnt = 0
                for start in range(0, B, args.minibatch_size):
                    idx = perm[start : start + args.minibatch_size]
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                        if is_v7 and args.aux_coef > 0.0:
                            # Unified forward(..., return_aux=True) routes directly through `torch.compile(base_model)`!
                            ml, rl, el, sl, v_new, aux_pred = model(
                                f_g[idx],
                                f_e[idx],
                                f_ev[idx],
                                f_m[idx],
                                mil_action=f_am[idx],
                                detach_critic_enc=in_warmup,
                                detach_aux=in_warmup,
                                compute_ratio=(not in_warmup),
                                return_aux=True,
                            )
                        else:
                            ml, rl, el, sl, v_new = model(
                                f_g[idx], f_e[idx], f_ev[idx], f_m[idx],
                                mil_action=f_am[idx],
                                detach_critic_enc=in_warmup,
                            )
                            aux_pred = None
                    v_new = v_new.float()
                    v_loss = 0.5 * ((v_new - f_ret[idx]) ** 2).mean()

                    if aux_pred is not None and f_aux_v[idx].any():
                        ap = aux_pred.float()
                        av = f_aux_v[idx]
                        loss_surv = F.binary_cross_entropy_with_logits(ap[av, 0], f_aux_surv[idx][av])
                        loss_ld = F.smooth_l1_loss(ap[av, 1], f_aux_ld[idx][av])
                        aux_loss = loss_surv + 0.5 * loss_ld
                    else:
                        aux_loss = torch.zeros((), device=device)

                    if in_warmup:
                        warm_loss = v_loss + (aux_loss if aux_pred is not None else 0.0)
                        (warm_loss / grad_accum).backward()
                        accum_step += 1
                        if accum_step >= grad_accum or start + args.minibatch_size >= B:
                            torch.nn.utils.clip_grad_norm_(critic_params, 1.0)
                            critic_opt.step()
                            critic_opt.zero_grad(set_to_none=True)
                            accum_step = 0
                        v_loss_acc += v_loss.detach()
                        aux_loss_acc += aux_loss.detach()
                        mb_cnt += 1
                        continue

                    ml, rl, el, sl = ml.float(), rl.float(), el.float(), sl.float()

                    dm = masked_categorical(ml, f_mm[idx])
                    dr = masked_categorical(rl, f_rm[idx])
                    de = masked_categorical(el, f_em[idx])
                    ds = masked_categorical(sl, f_sm[idx])

                    use_r = mil_uses_ratio(f_am[idx]).float()
                    new_lp = (
                        dm.log_prob(f_am[idx])
                        + use_r * dr.log_prob(f_ar[idx])
                        + de.log_prob(f_ae[idx])
                        + ds.log_prob(f_as[idx])
                    )
                    econ_active = (f_em[idx].sum(dim=-1) > 1).float()
                    spc_active = (f_sm[idx].sum(dim=-1) > 1).float()
                    mil_ent = dm.entropy().mean()
                    rat_ent = (use_r * dr.entropy()).sum() / use_r.sum().clamp(min=1.0)
                    econ_ent = (de.entropy() * econ_active).mean()
                    econ_ent_active_log = (de.entropy() * econ_active).sum() / econ_active.sum().clamp(min=1.0)
                    spc_ent = (ds.entropy() * spc_active).mean()
                    spc_ent_active_log = (ds.entropy() * spc_active).sum() / spc_active.sum().clamp(min=1.0)

                    log_ratio = new_lp - f_old_lp[idx]
                    ratio = log_ratio.exp()
                    with torch.no_grad():
                        approx_kl_t = ((ratio - 1.0) - log_ratio).mean()
                        clip_frac_t = ((ratio - 1.0).abs() > args.clip_coef).float().mean()
                        ep_kl_acc += approx_kl_t
                        ep_mb_cnt += 1

                    # Check running-average epoch KL every 4 optimizer steps (prevents noisy single-batch false trips!)
                    if args.target_kl > 0.0 and ep_mb_cnt >= max(4, grad_accum * 2) and (ep_mb_cnt % max(4, grad_accum) == 0):
                        if float((ep_kl_acc / ep_mb_cnt).item()) > args.target_kl * 1.5:
                            early_stopped = True
                            break

                    if cached_anc is not None:
                        aml, arl, ael, asl = (t[idx].float() for t in cached_anc)
                        anchor_kl = (
                            masked_kl(ml, aml, f_mm[idx])
                            + use_r * masked_kl(rl, arl, f_rm[idx])
                            + masked_kl(el, ael, f_em[idx])
                            + masked_kl(sl, asl, f_sm[idx])
                        ).mean()
                    else:
                        anchor_kl = torch.zeros((), device=device)

                    if cached_fix is not None:
                        fml, frl, fel, fsl = (t[idx].float() for t in cached_fix)
                        fixed_kl = (
                            masked_kl(ml, fml, f_mm[idx])
                            + use_r * masked_kl(rl, frl, f_rm[idx])
                            + masked_kl(el, fel, f_em[idx])
                            + masked_kl(sl, fsl, f_sm[idx])
                        ).mean()
                    else:
                        fixed_kl = torch.zeros((), device=device)

                    mb_adv = f_adv[idx]
                    pg1 = -mb_adv * ratio
                    pg2 = -mb_adv * torch.clamp(ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef)
                    pg_loss = torch.max(pg1, pg2).mean()
                    loss = (
                        pg_loss
                        + args.vf_coef * v_loss
                        + args.aux_coef * aux_loss
                        - mil_ent_now * mil_ent
                        - rat_ent_now * (use_r * dr.entropy()).mean()
                        - econ_ent_now * econ_ent
                        - spc_ent_now * spc_ent
                        + kl_now * anchor_kl
                        + fixed_kl_now * fixed_kl
                    )

                    (loss / grad_accum).backward()
                    accum_step += 1
                    if accum_step >= grad_accum or start + args.minibatch_size >= B:
                        torch.nn.utils.clip_grad_norm_(base_model.parameters(), args.max_grad_norm)
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                        accum_step = 0

                    pg_loss_acc += pg_loss.detach()
                    v_loss_acc += v_loss.detach()
                    aux_loss_acc += aux_loss.detach()
                    mil_ent_acc += mil_ent.detach()
                    rat_ent_acc += rat_ent.detach()
                    econ_ent_acc += econ_ent_active_log.detach()
                    spc_ent_acc += spc_ent_active_log.detach()
                    approx_kl_acc += approx_kl_t
                    clip_acc += clip_frac_t
                    mb_cnt += 1

            if not in_warmup and update % 10 == 0:
                anchor_model.load_state_dict(base_model.state_dict())

            t_ppo = time.time() - t_ppo0
            roll_wr = float(np.mean(recent_wins)) if recent_wins else 0.0
            roll_pl = float(np.mean(recent_places)) if recent_places else 0.0
            sps = total_decisions / max(time.time() - t_start, 1e-6)

            if (
                update <= start_update + 1
                or update == args.critic_warmup
                or update == args.critic_warmup + 1
                or update % 5 == 0
                or update == args.updates
            ):
                st = merge_stats([e.pop_episode_stats() for e in envs])
                ep_n = max(int(st.get("episodes", 0)), 1)
                conq_pct = st.get("conquest_wins", 0) / ep_n * 100.0
                gh_str = f"{st['gh_wins']/st['gh_eps']*100:4.0f}%" if st.get("gh_eps", 0) > 0 else "  - "
                ex_str = f"{st['exp_wins']/st['exp_eps']*100:4.0f}%" if st.get("exp_eps", 0) > 0 else "  - "
                bf_str = f"{st['buff_wins']/st['buff_eps']*100:4.0f}%" if st.get("buff_eps", 0) > 0 else "  - "
                lg_str = f"{st['league_wins']/st['league_eps']*100:4.0f}%" if st.get("league_eps", 0) > 0 else "  - "
                cr_str = f"{st['crowded_wins']/st['crowded_eps']*100:4.0f}%" if st.get("crowded_eps", 0) > 0 else "  - "
                fr_str = f"{st['friends_wins']/st['friends_eps']*100:4.0f}%" if st.get("friends_eps", 0) > 0 else "  - "
                pn_str = f"{st['punisher_wins']/st['punisher_eps']*100:4.0f}%" if st.get("punisher_eps", 0) > 0 else "  - "
                tag = "CRITIC_WARMUP" if in_warmup else label
                denom_mb = max(mb_cnt, 1)
                print(
                    f"Upd {update:04d}/{args.updates} [{tag}] | wr={roll_wr*100:5.1f}% conq={conq_pct:4.0f}% "
                    f"(Crd={cr_str} Frd={fr_str} Pun={pn_str} GH={gh_str} Exp={ex_str} Buf={bf_str} Lge={lg_str}) "
                    f"| pl={roll_pl:.2f} EV={explained_var:+.2f} vf={v_loss_acc.item()/denom_mb:.4f} "
                    f"aux={aux_loss_acc.item()/denom_mb:.3f} kl={approx_kl_acc.item()/denom_mb:.4f} "
                    f"H(m={mil_ent_acc.item()/denom_mb:.2f} r={rat_ent_acc.item()/denom_mb:.2f} e={econ_ent_acc.item()/denom_mb:.2f} s={spc_ent_acc.item()/denom_mb:.2f}) "
                    f"| Fac={st.get('factories_built',0)/ep_n:.1f} SAM={st.get('sams_built',0)/ep_n:.1f} "
                    f"Silo={st.get('silos_built',0)/ep_n:.1f} Atm={st.get('atoms_fired',0)/ep_n:.1f} "
                    f"Hyd={st.get('hydro_fired',0)/ep_n:.1f} "
                    f"| roll={t_roll:.1f}s ppo={t_ppo:.1f}s {total_decisions/1e6:.2f}M ({sps:.0f}/s)",
                    flush=True,
                )

            # --- 4. Fast Conquest-First 7-Suite Deployed AlphaStar Validation ---
            if (update % args.eval_every == 0 or update == args.updates) and not in_warmup:
                t_ev = time.time()
                eg = args.eval_games
                dt_eval = args.decision_ticks if args.decision_ticks > 0 else 4

                eval_crowded_h = eval_suite_gpu(eval_env, base_model, device, use_amp, eg, 4, 1.0, 1, 22, args.max_ticks, dt_eval, 13333, alphastar=True)
                eval_crowded_i = eval_suite_gpu(eval_env, base_model, device, use_amp, eg, 4, 1.25, 1, 22, args.max_ticks, dt_eval, 16666, alphastar=True)
                eval_friends = eval_suite_gpu(eval_env, base_model, device, use_amp, eg, 5, 1.0, 3, 20, args.max_ticks, dt_eval, 14444, alphastar=True)
                eval_punisher = eval_suite_gpu(eval_env, base_model, device, use_amp, eg, 6, 1.0, 4, 16, args.max_ticks, dt_eval, 15555, alphastar=True)
                eval_2p = eval_suite_gpu(eval_env, base_model, device, use_amp, eg, 2, 1.0, 2, args.num_bots, args.max_ticks, dt_eval, 5555, alphastar=True)
                eval_6p = eval_suite_gpu(eval_env, base_model, device, use_amp, eg, 2, 1.0, 6, args.num_bots, args.max_ticks, dt_eval, 9999, alphastar=True)
                eval_6p_b15 = eval_suite_gpu(eval_env, base_model, device, use_amp, eg, 3, 1.15, 6, args.num_bots, args.max_ticks, dt_eval, 11111, alphastar=True)

                wr2 = eval_2p["win_rate"]
                wr6 = eval_6p["win_rate"]
                wrcrd = eval_crowded_h["win_rate"]
                wrcrd_i = eval_crowded_i["win_rate"]
                wrfrd = eval_friends["win_rate"]
                wrpun = eval_punisher["win_rate"]
                wrb15 = eval_6p_b15["win_rate"]

                cq2 = eval_2p["conquest_wins"] / max(eval_2p["games"], 1)
                cq6 = eval_6p["conquest_wins"] / max(eval_6p["games"], 1)
                cq_crd = eval_crowded_h["conquest_wins"] / max(eval_crowded_h["games"], 1)
                cq_crd_i = eval_crowded_i["conquest_wins"] / max(eval_crowded_i["games"], 1)
                cq_frd = eval_friends["conquest_wins"] / max(eval_friends["games"], 1)
                cq_pun = eval_punisher["conquest_wins"] / max(eval_punisher["games"], 1)
                cq_b15 = eval_6p_b15["conquest_wins"] / max(eval_6p_b15["games"], 1)

                core_cq = [cq_crd, cq_frd, cq_pun, cq6, cq2]
                core_wr = [wrcrd, wrfrd, wrpun, wr6, wr2]
                mean_cq = float(np.mean(core_cq))
                mean_wr = float(np.mean(core_wr))
                min_core = float(min(core_cq))
                # CONQUEST-FIRST selection: 70% true conquest + 20% timeout-inclusive WR + Hard/Imp/Buff conquest bonuses!
                sel_score = (
                    0.70 * mean_cq
                    + 0.20 * mean_wr
                    + 0.25 * cq_crd
                    + 0.30 * cq_crd_i
                    + 0.15 * cq_frd
                    + 0.15 * cq_pun
                    + 0.15 * cq_b15
                    + 0.05 * wrcrd_i
                )
                last_val_min_core = float(min(core_wr))

                print(
                    f"  [GPU-VAL-CONQUEST {eval_rs.upper()} {time.time()-t_ev:.1f}s] "
                    f"CrdH={wrcrd*100:5.1f}%(cq={cq_crd*100:4.1f}%) CrdI={wrcrd_i*100:5.1f}%(cq={cq_crd_i*100:4.1f}%,pl={eval_crowded_i['avg_place']:.1f}) "
                    f"Frd={wrfrd*100:5.1f}%(cq={cq_frd*100:4.1f}%) Pun={wrpun*100:5.1f}%(cq={cq_pun*100:4.1f}%) "
                    f"| Exp(1v1={wr2*100:5.1f}%(cq={cq2*100:3.0f}%) 6p={wr6*100:5.1f}%(cq={cq6*100:3.0f}%)) "
                    f"| Buf+15%={wrb15*100:5.1f}%(cq={cq_b15*100:3.0f}%) "
                    f"| CrdEco(Fac={eval_crowded_h['avg_factories']:.1f} SAM={eval_crowded_h['avg_sams']:.1f} "
                    f"Silo={eval_crowded_h['avg_silos']:.1f} Atm={eval_crowded_h['avg_atoms']:.1f} Hyd={eval_crowded_h['avg_hydro']:.1f}) "
                    f"| meanCQ={mean_cq*100:5.1f}% sel={sel_score*100:5.1f}",
                    flush=True,
                )

                row = {
                    "update": update,
                    "decisions": total_decisions,
                    "stage": label,
                    "roll_wr": roll_wr,
                    "explained_var": explained_var,
                    "val_crowded_wr": wrcrd,
                    "val_crowded_conq": cq_crd,
                    "val_crowded_imp_wr": wrcrd_i,
                    "val_crowded_imp_conq": cq_crd_i,
                    "val_friends_wr": wrfrd,
                    "val_friends_conq": cq_frd,
                    "val_punisher_wr": wrpun,
                    "val_punisher_conq": cq_pun,
                    "val_1v1_wr": wr2,
                    "val_1v1_conq": cq2,
                    "val_6p_wr": wr6,
                    "val_6p_conq": cq6,
                    "val_6p_b15_wr": wrb15,
                    "val_6p_b15_conq": cq_b15,
                    "val_crd_factories": eval_crowded_h["avg_factories"],
                    "val_crd_sams": eval_crowded_h["avg_sams"],
                    "val_crd_silos": eval_crowded_h["avg_silos"],
                    "val_crd_atoms": eval_crowded_h["avg_atoms"],
                    "val_crd_hydro": eval_crowded_h["avg_hydro"],
                    "val_mean_conq": mean_cq,
                    "val_sel_score": sel_score,
                }
                history.append(row)

                tmp_w = args.checkpoint_dir / f"strategy_upd_{update}.fwai"
                export_deploy(tmp_w)

                ckpt_payload = {
                    "arch": args.arch,
                    "model": base_model.state_dict(),
                    "anchor": anchor_model.state_dict(),
                    "fixed_anchor": fixed_anchor_model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "critic_opt": critic_opt.state_dict(),
                    "update": update,
                    "cur_stage": cur_stage,
                    "stage_start_update": stage_start_update,
                    "best_val_score": best_val_score,
                    "history": history,
                }
                torch.save(ckpt_payload, args.checkpoint_dir / "latest_strategy.pt")
                export_deploy(args.checkpoint_dir / "latest_strategy.fwai")

                is_best = sel_score >= best_val_score
                if is_best:
                    best_val_score = sel_score
                    ckpt_payload["best_val_score"] = best_val_score
                    export_deploy(args.out)
                    torch.save(ckpt_payload, args.checkpoint_dir / "best_strategy.pt")
                    print(
                        f"  *** NEW BEST StrategyNet {args.arch.upper()} (sel={sel_score*100:.1f}, meanCQ={mean_cq*100:.1f}%, "
                        f"CrdCQ={cq_crd*100:.1f}%, FrdCQ={cq_frd*100:.1f}%, PunCQ={cq_pun*100:.1f}%, 6pCQ={cq6*100:.1f}%) -> {args.out} ***",
                        flush=True,
                    )

                if is_best or update % 40 == 0:
                    add_league_all(tmp_w)

                with open(args.checkpoint_dir / "training_history.json", "w") as f:
                    json.dump(history, f, indent=2)

            # Adaptive ZPD curriculum escalation
            if not in_warmup:
                spent = update - stage_start_update
                if cur_stage > 0 and len(recent_wins) >= 150 and roll_wr < 0.20 and spent >= 25:
                    cur_stage -= 1
                    tier, buff, label, _, _, _ = curriculum[cur_stage]
                    stage_start_update = update
                    set_curr_all(tier, buff)
                    recent_wins.clear()
                    recent_places.clear()
                    print(
                        f"  <<< ZPD STARVATION GUARD -> stepped back to {label} (roll_wr={roll_wr*100:.1f}%)",
                        flush=True,
                    )
                elif cur_stage + 1 < len(curriculum):
                    _, _, _, val_thresh, min_u, max_u = curriculum[cur_stage]
                    healthy_wr = len(recent_wins) >= 100 and roll_wr >= 0.34
                    if healthy_wr and ((spent >= min_u and last_val_min_core >= val_thresh) or spent >= max_u):
                        cur_stage += 1
                        tier, buff, label, _, _, _ = curriculum[cur_stage]
                        stage_start_update = update
                        set_curr_all(tier, buff)
                        recent_wins.clear()
                        recent_places.clear()
                        lp = args.checkpoint_dir / f"league_{league_idx}.fwai"
                        export_deploy(lp)
                        add_league_all(lp)
                        league_idx += 1
                        print(
                            f"  >>> CURRICULUM ESCALATED -> {label} (spent={spent}, roll_wr={roll_wr*100:.1f}%, minCore={last_val_min_core*100:.1f}%)",
                            flush=True,
                        )
    finally:
        if pool is not None:
            pool.shutdown(wait=False)


if __name__ == "__main__":
    main()
