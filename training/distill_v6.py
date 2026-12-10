"""Two-round Soft Policy+Value Distillation + DAgger to bootstrap StrategyNetV6 (2.35M) from a champion v5 teacher in ~5 minutes!"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import front_sim_py
import numpy as np
import torch
import torch.nn.functional as F

from models import (
    ENTITY_DIM,
    GLOBAL_DIM,
    MAP_CH,
    MAP_GRID,
    MAX_ENTITIES,
    NUM_ECON_ACTIONS,
    NUM_MIL_ACTIONS,
    NUM_RATIO_ACTIONS,
    NUM_SPECIAL_ACTIONS,
    StrategyNetV6,
    compute_ratio_mask_batch,
    export_fwai,
    load_strategy_model,
    masked_categorical,
    mil_uses_ratio,
)
from train_ppo import TRAIN_MAPS, VAL_MAPS, obs_to_tensors, resolve_maps


def masked_kl_teacher_student(
    t_logits: torch.Tensor, s_logits: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """Exact KL(teacher || student) over legal masked support."""
    t_log = F.log_softmax(t_logits.masked_fill(~mask, -1e9), dim=-1)
    s_log = F.log_softmax(s_logits.masked_fill(~mask, -1e9), dim=-1)
    t_prob = t_log.exp()
    kl = (t_prob * (t_log - s_log)).masked_fill(~mask, 0.0).sum(dim=-1)
    return kl.clamp(min=0.0, max=25.0)


@torch.no_grad()
def collect_distill_round(
    env: front_sim_py.VecFrontEnv,
    driver: torch.nn.Module,
    teacher: torch.nn.Module,
    steps: int,
    num_envs: int,
    device: torch.device,
    use_amp: bool,
    temperature: float = 1.0,
) -> dict[str, torch.Tensor]:
    driver.eval()
    teacher.eval()
    B = steps * num_envs
    buf = {
        "global": torch.empty((B, GLOBAL_DIM), dtype=torch.float32),
        "entities": torch.empty((B, MAX_ENTITIES, ENTITY_DIM), dtype=torch.float32),
        "entity_valid": torch.empty((B, MAX_ENTITIES), dtype=torch.bool),
        "map_grid": torch.empty((B, MAP_CH, MAP_GRID, MAP_GRID), dtype=torch.float32),
        "mil_mask": torch.empty((B, NUM_MIL_ACTIONS), dtype=torch.bool),
        "ratio_mask": torch.empty((B, NUM_RATIO_ACTIONS), dtype=torch.bool),
        "econ_mask": torch.empty((B, NUM_ECON_ACTIONS), dtype=torch.bool),
        "special_mask": torch.empty((B, NUM_SPECIAL_ACTIONS), dtype=torch.bool),
        "cond_mil": torch.empty((B,), dtype=torch.long),
        "t_mil": torch.empty((B, NUM_MIL_ACTIONS), dtype=torch.float16),
        "t_rat": torch.empty((B, NUM_RATIO_ACTIONS), dtype=torch.float16),
        "t_eco": torch.empty((B, NUM_ECON_ACTIONS), dtype=torch.float16),
        "t_spc": torch.empty((B, NUM_SPECIAL_ACTIONS), dtype=torch.float16),
        "t_val": torch.empty((B,), dtype=torch.float32),
    }

    obs = obs_to_tensors(env.reset(), device)
    is_driver_v6 = isinstance(driver, StrategyNetV6)
    is_teacher_v6 = isinstance(teacher, StrategyNetV6)

    for s in range(steps):
        lo = s * num_envs
        hi = lo + num_envs

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            if is_driver_v6:
                ah, ee, d_ml, d_el, d_sl, _ = driver.encode_backbone(
                    obs["global"], obs["entities"], obs["entity_valid"], obs["map_grid"]
                )
            else:
                d_ml, d_rl, d_el, d_sl, _ = driver(
                    obs["global"], obs["entities"], obs["entity_valid"], obs["map_grid"]
                )
        d_ml, d_el, d_sl = d_ml.float(), d_el.float(), d_sl.float()
        dm = masked_categorical(d_ml / temperature, obs["mil_mask"])
        am = dm.sample()
        r_mask = compute_ratio_mask_batch(am, obs["troops"], obs["tn_needs_boat"])

        if is_driver_v6:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                d_rl = driver.ratio_logits_for(ah, ee, obs["entity_valid"], am)
        d_rl = d_rl.float()
        dr = masked_categorical(d_rl / temperature, r_mask)
        de = masked_categorical(d_el / temperature, obs["econ_mask"])
        ds = masked_categorical(d_sl / temperature, obs["special_mask"])
        ar, ae, as_ = dr.sample(), de.sample(), ds.sample()

        # Query frozen teacher on the EXACT same state (for ratio, condition on teacher's greedy mil!)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            if is_teacher_v6:
                t_ah, t_ee, t_ml, t_el, t_sl, t_v = teacher.encode_backbone(
                    obs["global"], obs["entities"], obs["entity_valid"], obs["map_grid"]
                )
                t_mil_pick = t_ml.float().masked_fill(~obs["mil_mask"], -1e9).argmax(dim=-1)
                t_rl = teacher.ratio_logits_for(t_ah, t_ee, obs["entity_valid"], t_mil_pick)
            else:
                t_ml, t_rl, t_el, t_sl, t_v = teacher(
                    obs["global"], obs["entities"], obs["entity_valid"], obs["map_grid"]
                )
                t_mil_pick = t_ml.float().masked_fill(~obs["mil_mask"], -1e9).argmax(dim=-1)
        t_r_mask = compute_ratio_mask_batch(t_mil_pick, obs["troops"], obs["tn_needs_boat"])

        buf["global"][lo:hi] = obs["global"].cpu()
        buf["entities"][lo:hi] = obs["entities"].cpu()
        buf["entity_valid"][lo:hi] = obs["entity_valid"].cpu()
        buf["map_grid"][lo:hi] = obs["map_grid"].cpu()
        buf["mil_mask"][lo:hi] = obs["mil_mask"].cpu()
        buf["ratio_mask"][lo:hi] = t_r_mask.cpu()
        buf["econ_mask"][lo:hi] = obs["econ_mask"].cpu()
        buf["special_mask"][lo:hi] = obs["special_mask"].cpu()
        buf["cond_mil"][lo:hi] = t_mil_pick.cpu()
        buf["t_mil"][lo:hi] = t_ml.float().cpu().to(torch.float16)
        buf["t_rat"][lo:hi] = t_rl.float().cpu().to(torch.float16)
        buf["t_eco"][lo:hi] = t_el.float().cpu().to(torch.float16)
        buf["t_spc"][lo:hi] = t_sl.float().cpu().to(torch.float16)
        buf["t_val"][lo:hi] = t_v.float().cpu()

        acts = torch.stack([am, ar, ae, as_], dim=0).cpu().numpy()
        next_obs_d, _, _, _, _ = env.step(acts[0], acts[1], acts[2], acts[3])
        obs = obs_to_tensors(next_obs_d, device)

    return buf


def train_distill_epochs(
    student: StrategyNetV6,
    data: dict[str, torch.Tensor],
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    use_amp: bool,
    tag: str,
) -> None:
    opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=lr * 0.1)
    n = data["global"].shape[0]
    student.train()
    for ep in range(1, epochs + 1):
        perm = torch.randperm(n)
        kl_m_s = kl_r_s = kl_e_s = kl_s_s = vl_s = 0.0
        acc_m_s = acc_e_s = 0.0
        cnt = 0
        for st in range(0, n, batch_size):
            idx = perm[st : st + batch_size]
            g = data["global"][idx].to(device, non_blocking=True)
            e = data["entities"][idx].to(device, non_blocking=True)
            ev = data["entity_valid"][idx].to(device, non_blocking=True)
            mg = data["map_grid"][idx].to(device, non_blocking=True)
            mm = data["mil_mask"][idx].to(device, non_blocking=True)
            rm = data["ratio_mask"][idx].to(device, non_blocking=True)
            em = data["econ_mask"][idx].to(device, non_blocking=True)
            sm = data["special_mask"][idx].to(device, non_blocking=True)
            cm = data["cond_mil"][idx].to(device, non_blocking=True)
            tm = data["t_mil"][idx].to(device, dtype=torch.float32, non_blocking=True)
            tr = data["t_rat"][idx].to(device, dtype=torch.float32, non_blocking=True)
            te = data["t_eco"][idx].to(device, dtype=torch.float32, non_blocking=True)
            ts = data["t_spc"][idx].to(device, dtype=torch.float32, non_blocking=True)
            tv = data["t_val"][idx].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                s_ml, s_rl, s_el, s_sl, s_v = student(g, e, ev, mg, mil_action=cm)
            s_ml, s_rl, s_el, s_sl, s_v = (
                s_ml.float(), s_rl.float(), s_el.float(), s_sl.float(), s_v.float()
            )
            use_r = mil_uses_ratio(cm).float()
            kl_m = masked_kl_teacher_student(tm, s_ml, mm).mean()
            kl_r = (masked_kl_teacher_student(tr, s_rl, rm) * use_r).sum() / use_r.sum().clamp(min=1.0)
            kl_e = masked_kl_teacher_student(te, s_el, em).mean()
            kl_s = masked_kl_teacher_student(ts, s_sl, sm).mean()
            v_loss = F.smooth_l1_loss(s_v, tv)
            loss = kl_m + 0.6 * kl_r + 1.2 * kl_e + 1.1 * kl_s + 0.8 * v_loss

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()

            with torch.no_grad():
                t_am = tm.masked_fill(~mm, -1e9).argmax(dim=-1)
                s_am = s_ml.masked_fill(~mm, -1e9).argmax(dim=-1)
                t_ae = te.masked_fill(~em, -1e9).argmax(dim=-1)
                s_ae = s_el.masked_fill(~em, -1e9).argmax(dim=-1)
                acc_m_s += float((t_am == s_am).float().mean().item())
                acc_e_s += float((t_ae == s_ae).float().mean().item())
                kl_m_s += float(kl_m.item())
                kl_r_s += float(kl_r.item())
                kl_e_s += float(kl_e.item())
                kl_s_s += float(kl_s.item())
                vl_s += float(v_loss.item())
                cnt += 1
        sched.step()
        print(
            f"  [{tag}] Ep {ep:02d}/{epochs} | KL(m={kl_m_s/cnt:.4f} r={kl_r_s/cnt:.4f} "
            f"e={kl_e_s/cnt:.4f} s={kl_s_s/cnt:.4f}) v={vl_s/cnt:.4f} "
            f"| agree(mil={acc_m_s/cnt*100:.1f}% econ={acc_e_s/cnt*100:.1f}%)",
            flush=True,
        )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--maps-root", type=Path, default=Path("vendor/OpenFrontIO/resources/maps"))
    p.add_argument("--ruleset", type=str, default="frontwars")
    p.add_argument("--teacher", type=Path, required=True)
    p.add_argument("--start-net", type=str, default="weights/start_net_v5.fwai")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--num-envs", type=int, default=64)
    p.add_argument("--round-steps", type=int, default=2400, help="Steps per env per DAgger round (64*2400=153K)")
    p.add_argument("--epochs-r1", type=int, default=6)
    p.add_argument("--epochs-r2", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--max-dim", type=int, default=115)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--seed", type=int, default=7001)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = args.amp and device.type == "cuda" and torch.cuda.is_bf16_supported()

    train_maps = resolve_maps(args.maps_root, TRAIN_MAPS)
    val_maps = resolve_maps(args.maps_root, VAL_MAPS)
    start_net_path = args.start_net if (args.start_net and Path(args.start_net).exists()) else None

    teacher = load_strategy_model(args.teacher, device=device).eval()
    for param in teacher.parameters():
        param.requires_grad_(False)
    student = StrategyNetV6().to(device)
    n_params = sum(x.numel() for x in student.parameters())
    print(
        f"[Distill v6] teacher={args.teacher} -> StrategyNetV6 ({n_params:,} params, {n_params*4/1e6:.2f} MB) "
        f"ruleset={args.ruleset} maps={len(train_maps)} envs={args.num_envs} device={device}",
        flush=True,
    )

    env = front_sim_py.VecFrontEnv(
        num_envs=args.num_envs,
        map_dirs=train_maps,
        variant="map16x",
        max_dim=args.max_dim,
        include_proc=8,
        ruleset=args.ruleset,
        curriculum_tier=3,
        opponent_buff=1.18,
        num_humans=0,
        num_bots=10,
        decision_ticks=0,  # Mix dt=4 and dt=6!
        max_ticks=6500,
        gamma=0.9997,
        shaping_coef=0.5,
        start_net_path=start_net_path,
        seed=args.seed,
    )
    env.add_league_checkpoint(str(args.teacher))

    t0 = time.time()
    print(f"Round 1: Collecting {args.num_envs * args.round_steps:,} teacher-driven transitions...", flush=True)
    d1 = collect_distill_round(env, teacher, teacher, args.round_steps, args.num_envs, device, use_amp, temperature=1.05)
    print(f"  Collected Round 1 in {time.time() - t0:.1f}s", flush=True)
    train_distill_epochs(student, d1, args.epochs_r1, args.batch_size, args.lr, device, use_amp, "R1-Teacher")

    t1 = time.time()
    print(f"Round 2 (DAgger): Collecting {args.num_envs * args.round_steps:,} student-driven transitions...", flush=True)
    d2 = collect_distill_round(env, student, teacher, args.round_steps, args.num_envs, device, use_amp, temperature=1.0)
    print(f"  Collected Round 2 in {time.time() - t1:.1f}s", flush=True)
    merged = {k: torch.cat([d1[k], d2[k]], dim=0) for k in d1.keys()}
    del d1, d2
    train_distill_epochs(student, merged, args.epochs_r2, args.batch_size, args.lr * 0.5, device, use_amp, "R2-DAgger")

    export_fwai(student, args.out)
    print(f"[Distill v6] Exported distilled StrategyNetV6 -> {args.out} ({time.time() - t0:.1f}s total)", flush=True)

    # Quick parity + strength verification against teacher on VAL maps!
    lat = front_sim_py.bench_strategy_latency_ms(str(args.out), 100)
    print(f"  Rust select_greedy latency: p50={lat['p50_ms']:.2f}ms p95={lat['p95_ms']:.2f}ms mean={lat['mean_ms']:.2f}ms", flush=True)
    for label, path in [("Teacher(v5)", str(args.teacher)), ("Distilled(v6)", str(args.out))]:
        e_crd = front_sim_py.evaluate_rust_agent(
            map_dirs=val_maps, num_games=24, variant="map16x", max_dim=140,
            ruleset=args.ruleset, opponent_tier=4, opponent_buff=1.0, num_humans=1, num_bots=18,
            max_ticks=6500, start_net_path=start_net_path, strategy_net_path=path, seed=13333,
        )
        e_6p = front_sim_py.evaluate_rust_agent(
            map_dirs=val_maps, num_games=24, variant="map16x", max_dim=140,
            ruleset=args.ruleset, opponent_tier=2, opponent_buff=1.0, num_humans=6, num_bots=10,
            max_ticks=6500, start_net_path=start_net_path, strategy_net_path=path, seed=9999,
        )
        print(
            f"  [VAL {label:13s}] CrdHard={e_crd['win_rate']*100:5.1f}% (conq={e_crd['conquest_wins']}/{e_crd['games']}) "
            f"| 6pExp={e_6p['win_rate']*100:5.1f}% (conq={e_6p['conquest_wins']}/{e_6p['games']})",
            flush=True,
        )


if __name__ == "__main__":
    main()
