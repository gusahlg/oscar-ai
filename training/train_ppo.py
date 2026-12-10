"""Train StrategyNet v3 via Warm-Start / BC + Long-Horizon Masked PPO + Persistent ReserveGoal + Explicit Benchmark Lobby Families."""

from __future__ import annotations

import argparse
import copy
import json
import time
from collections import deque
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
    compute_ratio_mask_batch,
    export_fwai,
    load_fwai,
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
    # 28 NEW v6 maps: continents, pure naval archipelagos, straits, and chokepoint arenas!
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


def behavioral_cloning_warmstart(
    model: StrategyNet,
    env: front_sim_py.VecFrontEnv,
    device: torch.device,
    bc_batches: int,
    steps_per_env: int,
    bc_epochs: int,
    lr: float,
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
        f"| teacher_eps={bc_stats['episodes']} SAM={bc_stats['sams_built']} Silo={bc_stats['silos_built']} "
        f"Hyd={bc_stats['hydro_fired']} Res={bc_stats['reserves_started']}/{bc_stats['reserves_completed']}"
    )

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    batch_sz = 1024
    model.train()
    for ep in range(1, bc_epochs + 1):
        perm = torch.randperm(n, device=device)
        loss_sum = 0.0
        acc_m_sum = 0.0
        acc_e_sum = 0.0
        cnt = 0
        for start in range(0, n, batch_sz):
            idx = perm[start : start + batch_sz]
            ml, rl, el, sl, _ = model(
                merged["global"][idx].float(),
                merged["entities"][idx].float(),
                merged["entity_valid"][idx].bool(),
                merged["map_grid"][idx].float(),
            )
            ml = ml.masked_fill(~merged["mil_mask"][idx].bool(), -1e9)
            el = el.masked_fill(~merged["econ_mask"][idx].bool(), -1e9)
            sl = sl.masked_fill(~merged["special_mask"][idx].bool(), -1e9)

            loss_m = F.cross_entropy(ml, tgt_m[idx])
            active_r = mil_uses_ratio(tgt_m[idx])
            if active_r.any():
                loss_r = F.cross_entropy(rl[active_r], tgt_r[idx][active_r])
            else:
                loss_r = torch.tensor(0.0, device=device)
            loss_e = F.cross_entropy(el, tgt_e[idx])
            loss_s = F.cross_entropy(sl, tgt_s[idx])
            loss = loss_m + 0.5 * loss_r + 1.0 * loss_e + 0.8 * loss_s

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            loss_sum += float(loss.item())
            acc_m_sum += float((ml.argmax(dim=-1) == tgt_m[idx]).float().mean().item())
            acc_e_sum += float((el.argmax(dim=-1) == tgt_e[idx]).float().mean().item())
            cnt += 1
        if ep == 1 or ep % 3 == 0 or ep == bc_epochs:
            print(
                f"  BC Epoch {ep:02d}/{bc_epochs} | loss={loss_sum/max(cnt,1):.4f} "
                f"| mil_acc={acc_m_sum/max(cnt,1)*100:.1f}% | econ_acc={acc_e_sum/max(cnt,1)*100:.1f}%"
            )


def masked_kl(p_logits: torch.Tensor, q_logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    p_log = F.log_softmax(p_logits.masked_fill(~mask, -1e9), dim=-1)
    q_log = F.log_softmax(q_logits.masked_fill(~mask, -1e9), dim=-1)
    p_prob = p_log.exp()
    kl = (p_prob * (p_log - q_log)).masked_fill(~mask, 0.0).sum(dim=-1)
    return kl.clamp(min=0.0, max=20.0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--maps-root", type=Path, default=Path("vendor/OpenFrontIO/resources/maps"))
    parser.add_argument("--ruleset", type=str, default="frontwars")
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--rollout-steps", type=int, default=512)
    parser.add_argument("--updates", type=int, default=1000)
    parser.add_argument("--critic-warmup", type=int, default=8)
    parser.add_argument("--lr-warmup", type=int, default=15, help="Linear LR warmup updates after critic warmup (essential for Transformer PPO!)")
    parser.add_argument("--max-grad-norm", type=float, default=0.35)
    parser.add_argument("--ppo-epochs", type=int, default=3)
    parser.add_argument("--minibatch-size", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=2.0e-4)
    parser.add_argument("--gamma", type=float, default=0.9997)
    parser.add_argument("--gae-lambda", type=float, default=0.992)
    parser.add_argument("--clip-coef", type=float, default=0.18)
    parser.add_argument("--target-kl", type=float, default=0.025)
    parser.add_argument("--ent-coef", type=float, default=0.00035)
    parser.add_argument("--econ-ent-coef", type=float, default=0.00045)
    parser.add_argument("--kl-coef", type=float, default=0.008)
    parser.add_argument("--fixed-kl-coef", type=float, default=0.004, help="Fixed retention KL to initial distilled/resumed policy")
    parser.add_argument("--arch", type=str, default="v6", choices=["v5", "v6"])
    parser.add_argument("--vf-coef", type=float, default=0.8)
    parser.add_argument("--shaping-coef", type=float, default=0.5)
    parser.add_argument("--max-dim", type=int, default=110)
    parser.add_argument("--eval-max-dim", type=int, default=140)
    parser.add_argument("--decision-ticks", type=int, default=6)
    parser.add_argument("--max-ticks", type=int, default=6500)
    parser.add_argument("--num-humans", type=int, default=0, help="0 = stratified 15% 1v1, 30% 4p, 55% 6p")
    parser.add_argument("--num-bots", type=int, default=10)
    parser.add_argument("--bc-batches", type=int, default=10)
    parser.add_argument("--bc-steps-per-env", type=int, default=192)
    parser.add_argument("--bc-epochs", type=int, default=12)
    parser.add_argument("--start-net", type=str, default="weights/start_net.fwai")
    parser.add_argument("--resume", type=str, default=None, help="Path to .fwai (warm-start) or .pt (full resume)")
    parser.add_argument(
        "--warmstart-reset-econ",
        action="store_true",
        help="When resuming from .fwai, soften econ_head & reset reserve rows (8,9,11..14) for immediate SAM/Silo/Hydro discovery",
    )
    parser.add_argument("--amp", action="store_true", help="Enable BF16 autocast on Ampere/Hopper GPUs")
    parser.add_argument("--start-stage", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("weights/strategy_net.fwai"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints/ppo_v15"))
    parser.add_argument("--eval-every", type=int, default=25)
    parser.add_argument("--eval-games", type=int, default=48)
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

    print(
        f"[StrategyNet Long-Horizon PPO v4] device={device} amp_bf16={use_amp} ruleset={args.ruleset} "
        f"maps={len(train_maps)} envs={args.num_envs} rollout={args.rollout_steps} "
        f"({args.num_envs*args.rollout_steps:,}/upd) updates={args.updates} "
        f"gamma={args.gamma} lam={args.gae_lambda} max_dim={args.max_dim} dt={args.decision_ticks}"
    )

    # Explicit Benchmark-Matching Lobby Curriculum:
    # Each episode samples a PURE lobby family (30% GH, 28% Exp, 24% Buffed Exp, 18% League)
    # (tier, max_buff, label, val_core_min_threshold, min_stage_updates, max_stage_updates)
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

    env = front_sim_py.VecFrontEnv(
        num_envs=args.num_envs,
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
        seed=args.seed,
    )

    is_v6 = args.arch == "v6"
    model: torch.nn.Module = StrategyNetV6().to(device) if is_v6 else StrategyNet().to(device)
    anchor_model = copy.deepcopy(model).to(device).eval()
    fixed_anchor_model = copy.deepcopy(model).to(device).eval()
    for p in anchor_model.parameters():
        p.requires_grad_(False)
    for p in fixed_anchor_model.parameters():
        p.requires_grad_(False)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Architecture: StrategyNet {args.arch.upper()} ({n_params:,} params, {n_params*4/1e6:.2f} MB)", flush=True)

    critic_params = (
        list(model.v_fc1.parameters())
        + list(model.v_ln1.parameters())
        + (
            list(model.v_res_ln.parameters())
            + list(model.v_res_fc1.parameters())
            + list(model.v_res_fc2.parameters())
            if is_v6
            else []
        )
        + list(model.v_fc2.parameters())
        + list(model.v_ln2.parameters())
        + list(model.value_head.parameters())
    )
    critic_opt = torch.optim.AdamW(critic_params, lr=1e-3, eps=1e-5)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, eps=1e-5, weight_decay=1e-5)

    start_update = 1
    best_val_score = -1e9
    league_idx = 1
    history = []

    if args.resume:
        rpath = Path(args.resume)
        if not rpath.exists():
            raise FileNotFoundError(f"Requested --resume path does not exist: {rpath}")
        if rpath.suffix == ".fwai":
            exact_c, part_c = load_fwai_warmstart(
                model, rpath, reset_econ_reserve=args.warmstart_reset_econ
            )
            anchor_model.load_state_dict(model.state_dict())
            fixed_anchor_model.load_state_dict(model.state_dict())
            print(
                f"  Warm-started StrategyNet from {rpath} (exact={exact_c}, expanded={part_c}, "
                f"reset_econ_reserve={args.warmstart_reset_econ})"
            )
            league_p0 = args.checkpoint_dir / "league_0.fwai"
            export_fwai(model, league_p0)
            env.add_league_checkpoint(str(league_p0))
        else:
            ckpt = torch.load(rpath, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model"])
            if "anchor" in ckpt:
                anchor_model.load_state_dict(ckpt["anchor"])
            else:
                anchor_model.load_state_dict(model.state_dict())
            if "fixed_anchor" in ckpt:
                fixed_anchor_model.load_state_dict(ckpt["fixed_anchor"])
            else:
                fixed_anchor_model.load_state_dict(anchor_model.state_dict())
            if "optimizer" in ckpt:
                optimizer.load_state_dict(ckpt["optimizer"])
            if "critic_opt" in ckpt:
                critic_opt.load_state_dict(ckpt["critic_opt"])
            if "cur_stage" in ckpt:
                cur_stage = max(0, min(int(ckpt["cur_stage"]), len(curriculum) - 1))
                tier, buff, label, _, _, _ = curriculum[cur_stage]
                env.set_curriculum(tier, buff)
            if "stage_start_update" in ckpt:
                stage_start_update = int(ckpt["stage_start_update"])
            if "best_val_score" in ckpt:
                best_val_score = float(ckpt["best_val_score"])
            if "update" in ckpt:
                start_update = int(ckpt["update"]) + 1
            if "history" in ckpt:
                history = list(ckpt["history"])
            print(
                f"  Exact-resumed StrategyNet from {rpath} at update={start_update} stage={label} best={best_val_score:.4f}"
            )
            league_p0 = args.checkpoint_dir / "league_0.fwai"
            export_fwai(model, league_p0)
            env.add_league_checkpoint(str(league_p0))
    else:
        behavioral_cloning_warmstart(
            model,
            env,
            device,
            bc_batches=args.bc_batches,
            steps_per_env=args.bc_steps_per_env,
            bc_epochs=args.bc_epochs,
            lr=1e-3,
        )
        anchor_model.load_state_dict(model.state_dict())
        fixed_anchor_model.load_state_dict(model.state_dict())
        export_fwai(model, args.out)
        league_p0 = args.checkpoint_dir / "league_0.fwai"
        export_fwai(model, league_p0)
        env.add_league_checkpoint(str(league_p0))

    obs = obs_to_tensors(env.reset(), device)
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

    for update in range(start_update, args.updates + 1):
        in_warmup = update <= args.critic_warmup
        active_upd = max(0, update - args.critic_warmup)
        prog = active_upd / max(args.updates - args.critic_warmup, 1)
        # Linear LR warmup for cold Transformer Adam moments (prevents Update-11 KL shock!), then smooth cosine decay!
        warm_mult = min(1.0, (active_upd / max(args.lr_warmup, 1))) if args.lr_warmup > 0 else 1.0
        warm_mult = 0.10 + 0.90 * warm_mult
        cos_mult = 0.5 * (1.0 + float(np.cos(np.pi * min(prog, 1.0))))
        lr_now = args.lr * warm_mult * (0.15 + 0.85 * cos_mult)
        ent_now = args.ent_coef * (0.30 + 0.70 * (1.0 - prog))
        econ_ent_now = args.econ_ent_coef * (0.25 + 0.75 * (1.0 - prog))
        kl_now = args.kl_coef * (0.20 + 0.80 * (1.0 - prog))
        fixed_kl_now = args.fixed_kl_coef * (0.25 + 0.75 * (1.0 - prog))
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        model.eval()
        with torch.no_grad():
            for step in range(T):
                b_global[step] = obs["global"]
                b_entities[step] = obs["entities"]
                b_ent_val[step] = obs["entity_valid"]
                b_map[step] = obs["map_grid"]
                b_mil_m[step] = obs["mil_mask"]
                b_eco_m[step] = obs["econ_mask"]
                b_spc_m[step] = obs["special_mask"]

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    if is_v6:
                        ah, ee, ml, el, sl, v = model.encode_backbone(
                            obs["global"], obs["entities"], obs["entity_valid"], obs["map_grid"]
                        )
                    else:
                        ml, rl, el, sl, v = model(
                            obs["global"], obs["entities"], obs["entity_valid"], obs["map_grid"]
                        )
                ml, el, sl, v = ml.float(), el.float(), sl.float(), v.float()
                dm = masked_categorical(ml, obs["mil_mask"])
                am = dm.sample()
                cond_r_mask = compute_ratio_mask_batch(am, obs["troops"], obs["tn_needs_boat"])
                b_rat_m[step] = cond_r_mask
                if is_v6:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                        rl = model.ratio_logits_for(ah, ee, obs["entity_valid"], am)
                rl = rl.float()

                dr = masked_categorical(rl, cond_r_mask)
                de = masked_categorical(el, obs["econ_mask"])
                ds = masked_categorical(sl, obs["special_mask"])

                ar = dr.sample()
                ae = de.sample()
                as_ = ds.sample()

                use_r = mil_uses_ratio(am).float()
                logp = dm.log_prob(am) + use_r * dr.log_prob(ar) + de.log_prob(ae) + ds.log_prob(as_)

                b_act_m[step] = am
                b_act_r[step] = ar
                b_act_e[step] = ae
                b_act_s[step] = as_
                b_logp[step] = logp
                b_val[step] = v

                # Single packed GPU->CPU transfer for all 4 actions!
                acts_np = torch.stack([am, ar, ae, as_], dim=0).cpu().numpy()
                next_obs_d, rews, dones, wons, places = env.step(
                    acts_np[0], acts_np[1], acts_np[2], acts_np[3]
                )
                b_rew[step] = torch.from_numpy(np.asarray(rews, dtype=np.float32)).to(device, non_blocking=True)
                b_done[step] = torch.from_numpy(np.asarray(dones, dtype=np.float32)).to(device, non_blocking=True)

                dones_np = np.asarray(dones, dtype=bool)
                if dones_np.any():
                    wons_np = np.asarray(wons, dtype=bool)
                    places_np = np.asarray(places, dtype=np.int32)
                    for i in np.where(dones_np)[0]:
                        recent_wins.append(1.0 if wons_np[i] else 0.0)
                        recent_places.append(float(places_np[i]))

                obs = obs_to_tensors(next_obs_d, device)
                total_decisions += N

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                _, _, _, _, next_val = model(
                    obs["global"], obs["entities"], obs["entity_valid"], obs["map_grid"]
                )
            next_val = next_val.float()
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

        model.train()
        pg_loss_acc = 0.0
        v_loss_acc = 0.0
        ent_acc = 0.0
        econ_ent_acc = 0.0
        approx_kl_acc = 0.0
        clip_acc = 0.0
        mb_cnt = 0
        early_stopped = False

        for _ in range(args.ppo_epochs):
            if early_stopped:
                break
            perm = torch.randperm(B, device=device)
            for start in range(0, B, args.minibatch_size):
                idx = perm[start : start + args.minibatch_size]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    ml, rl, el, sl, v_new = model(
                        f_g[idx], f_e[idx], f_ev[idx], f_m[idx],
                        mil_action=f_am[idx],
                        detach_critic_enc=in_warmup,
                    )
                ml, rl, el, sl, v_new = ml.float(), rl.float(), el.float(), sl.float(), v_new.float()
                v_loss = 0.5 * ((v_new - f_ret[idx]) ** 2).mean()

                if in_warmup:
                    critic_opt.zero_grad(set_to_none=True)
                    v_loss.backward()
                    torch.nn.utils.clip_grad_norm_(critic_params, 1.0)
                    critic_opt.step()
                    v_loss_acc += float(v_loss.item())
                    mb_cnt += 1
                    continue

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
                econ_ent = (de.entropy() * econ_active).mean()
                econ_ent_active_log = (de.entropy() * econ_active).sum() / econ_active.sum().clamp(min=1.0)
                other_ent = (dm.entropy() + use_r * dr.entropy() + ds.entropy()).mean()

                log_ratio = new_lp - f_old_lp[idx]
                ratio = log_ratio.exp()
                with torch.no_grad():
                    approx_kl = float(((ratio - 1.0) - log_ratio).mean().item())
                    clip_frac = float(((ratio - 1.0).abs() > args.clip_coef).float().mean().item())

                if args.target_kl > 0.0 and approx_kl > args.target_kl * 1.5 and mb_cnt >= 4:
                    early_stopped = True
                    break

                if kl_now > 0.0:
                    with torch.no_grad():
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                            aml, arl, ael, asl, _ = anchor_model(
                                f_g[idx], f_e[idx], f_ev[idx], f_m[idx], mil_action=f_am[idx]
                            )
                        aml, arl, ael, asl = aml.float(), arl.float(), ael.float(), asl.float()
                    anchor_kl = (
                        masked_kl(ml, aml, f_mm[idx])
                        + use_r * masked_kl(rl, arl, f_rm[idx])
                        + masked_kl(el, ael, f_em[idx])
                        + masked_kl(sl, asl, f_sm[idx])
                    ).mean()
                else:
                    anchor_kl = torch.tensor(0.0, device=device)

                if fixed_kl_now > 0.0:
                    with torch.no_grad():
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                            fml, frl, fel, fsl, _ = fixed_anchor_model(
                                f_g[idx], f_e[idx], f_ev[idx], f_m[idx], mil_action=f_am[idx]
                            )
                        fml, frl, fel, fsl = fml.float(), frl.float(), fel.float(), fsl.float()
                    fixed_kl = (
                        masked_kl(ml, fml, f_mm[idx])
                        + use_r * masked_kl(rl, frl, f_rm[idx])
                        + masked_kl(el, fel, f_em[idx])
                        + masked_kl(sl, fsl, f_sm[idx])
                    ).mean()
                else:
                    fixed_kl = torch.tensor(0.0, device=device)

                mb_adv = f_adv[idx]
                pg1 = -mb_adv * ratio
                pg2 = -mb_adv * torch.clamp(ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef)
                pg_loss = torch.max(pg1, pg2).mean()
                loss = (
                    pg_loss
                    + args.vf_coef * v_loss
                    - ent_now * other_ent
                    - econ_ent_now * econ_ent
                    + kl_now * anchor_kl
                    + fixed_kl_now * fixed_kl
                )

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()

                pg_loss_acc += float(pg_loss.item())
                v_loss_acc += float(v_loss.item())
                ent_acc += float(other_ent.item())
                econ_ent_acc += float(econ_ent_active_log.item())
                approx_kl_acc += approx_kl
                clip_acc += clip_frac
                mb_cnt += 1

        if not in_warmup and update % 10 == 0:
            anchor_model.load_state_dict(model.state_dict())

        roll_wr = float(np.mean(recent_wins)) if recent_wins else 0.0
        roll_pl = float(np.mean(recent_places)) if recent_places else 0.0
        sps = total_decisions / max(time.time() - t_start, 1e-6)

        if update == start_update or update == args.critic_warmup or update % 5 == 0 or update == args.updates:
            st = env.pop_episode_stats()
            ep_n = max(int(st["episodes"]), 1)
            conq_pct = st["conquest_wins"] / ep_n * 100.0
            gh_str = f"{st['gh_wins']/st['gh_eps']*100:4.0f}%" if st["gh_eps"] > 0 else "  - "
            ex_str = f"{st['exp_wins']/st['exp_eps']*100:4.0f}%" if st["exp_eps"] > 0 else "  - "
            bf_str = f"{st['buff_wins']/st['buff_eps']*100:4.0f}%" if st["buff_eps"] > 0 else "  - "
            lg_str = f"{st['league_wins']/st['league_eps']*100:4.0f}%" if st["league_eps"] > 0 else "  - "
            cr_str = f"{st['crowded_wins']/st['crowded_eps']*100:4.0f}%" if st.get("crowded_eps", 0) > 0 else "  - "
            fr_str = f"{st['friends_wins']/st['friends_eps']*100:4.0f}%" if st.get("friends_eps", 0) > 0 else "  - "
            tag = "CRITIC_WARMUP" if in_warmup else label
            print(
                f"Upd {update:04d}/{args.updates} [{tag}] | wr={roll_wr*100:5.1f}% conq={conq_pct:4.0f}% "
                f"(Crd={cr_str} Frd={fr_str} GH={gh_str} Exp={ex_str} Buf={bf_str} Lge={lg_str}) "
                f"| pl={roll_pl:.2f} | EV={explained_var:+.2f} vf={v_loss_acc/max(mb_cnt,1):.4f} "
                f"ent={ent_acc/max(mb_cnt,1):.2f}/{econ_ent_acc/max(mb_cnt,1):.2f} kl={approx_kl_acc/max(mb_cnt,1):.4f} "
                f"| SAM={st['sams_built']/ep_n:.2f} Silo={st['silos_built']/ep_n:.2f} Hyd={st['hydro_fired']/ep_n:.2f} "
                f"| {total_decisions/1e6:.2f}M ({sps:.0f}/s)",
                flush=True,
            )

        if (update % args.eval_every == 0 or update == args.updates) and not in_warmup:
            tmp_w = args.checkpoint_dir / f"strategy_upd_{update}.fwai"
            export_fwai(model, tmp_w)
            eval_rs = "frontwars" if args.ruleset.lower() in ("mixed", "dual") else args.ruleset
            eg = args.eval_games
            eg_half = max(30, eg)

            eval_2p = front_sim_py.evaluate_rust_agent(
                map_dirs=val_maps, num_games=eg, variant="map16x", max_dim=args.eval_max_dim,
                ruleset=eval_rs, opponent_tier=2, opponent_buff=1.0, num_humans=2, num_bots=args.num_bots,
                max_ticks=args.max_ticks, start_net_path=start_net_path, strategy_net_path=str(tmp_w), seed=5555,
            )
            eval_4p = front_sim_py.evaluate_rust_agent(
                map_dirs=val_maps, num_games=eg, variant="map16x", max_dim=args.eval_max_dim,
                ruleset=eval_rs, opponent_tier=2, opponent_buff=1.0, num_humans=4, num_bots=args.num_bots,
                max_ticks=args.max_ticks, start_net_path=start_net_path, strategy_net_path=str(tmp_w), seed=7777,
            )
            eval_6p = front_sim_py.evaluate_rust_agent(
                map_dirs=val_maps, num_games=eg, variant="map16x", max_dim=args.eval_max_dim,
                ruleset=eval_rs, opponent_tier=2, opponent_buff=1.0, num_humans=6, num_bots=args.num_bots,
                max_ticks=args.max_ticks, start_net_path=start_net_path, strategy_net_path=str(tmp_w), seed=9999,
            )
            eval_4p_gh = front_sim_py.evaluate_rust_agent(
                map_dirs=val_maps, num_games=eg, variant="map16x", max_dim=args.eval_max_dim,
                ruleset=eval_rs, opponent_tier=1, opponent_buff=1.0, num_humans=4, num_bots=args.num_bots,
                max_ticks=args.max_ticks, start_net_path=start_net_path, strategy_net_path=str(tmp_w), seed=6666,
            )
            eval_6p_gh = front_sim_py.evaluate_rust_agent(
                map_dirs=val_maps, num_games=eg, variant="map16x", max_dim=args.eval_max_dim,
                ruleset=eval_rs, opponent_tier=1, opponent_buff=1.0, num_humans=6, num_bots=args.num_bots,
                max_ticks=args.max_ticks, start_net_path=start_net_path, strategy_net_path=str(tmp_w), seed=8888,
            )
            eval_crowded = front_sim_py.evaluate_rust_agent(
                map_dirs=val_maps, num_games=eg_half, variant="map16x", max_dim=args.eval_max_dim,
                ruleset=eval_rs, opponent_tier=4, opponent_buff=1.0, num_humans=1, num_bots=18,
                max_ticks=args.max_ticks, start_net_path=start_net_path, strategy_net_path=str(tmp_w), seed=13333,
            )
            eval_friends = front_sim_py.evaluate_rust_agent(
                map_dirs=val_maps, num_games=eg_half, variant="map16x", max_dim=args.eval_max_dim,
                ruleset=eval_rs, opponent_tier=5, opponent_buff=1.0, num_humans=3, num_bots=16,
                max_ticks=args.max_ticks, start_net_path=start_net_path, strategy_net_path=str(tmp_w), seed=14444,
            )
            eval_6p_b15 = front_sim_py.evaluate_rust_agent(
                map_dirs=val_maps, num_games=eg_half, variant="map16x", max_dim=args.eval_max_dim,
                ruleset=eval_rs, opponent_tier=3, opponent_buff=1.15, num_humans=6, num_bots=args.num_bots,
                max_ticks=args.max_ticks, start_net_path=start_net_path, strategy_net_path=str(tmp_w), seed=11111,
            )
            eval_6p_b20 = front_sim_py.evaluate_rust_agent(
                map_dirs=val_maps, num_games=eg_half, variant="map16x", max_dim=args.eval_max_dim,
                ruleset=eval_rs, opponent_tier=3, opponent_buff=1.20, num_humans=6, num_bots=args.num_bots,
                max_ticks=args.max_ticks, start_net_path=start_net_path, strategy_net_path=str(tmp_w), seed=12222,
            )

            wr2 = eval_2p["win_rate"]
            wr4 = eval_4p["win_rate"]
            wr6 = eval_6p["win_rate"]
            wr4g = eval_4p_gh["win_rate"]
            wr6g = eval_6p_gh["win_rate"]
            wrcrd = eval_crowded["win_rate"]
            wrfrd = eval_friends["win_rate"]
            conq_crd = eval_crowded["conquest_wins"] / max(eval_crowded["games"], 1)
            conq_6p = eval_6p["conquest_wins"] / max(eval_6p["games"], 1)
            wrb15 = eval_6p_b15["win_rate"]
            wrb20 = eval_6p_b20["win_rate"]

            core = [wr2, wr4, wr6, wr4g, wr6g, wrcrd, wrfrd]
            mean_core = float(np.mean(core))
            min_core = float(min(core))
            deficit_90 = float(sum(max(0.0, 0.90 - w) for w in core))
            sel_score = mean_core - 0.50 * deficit_90 + 0.14 * wrb15 + 0.14 * wrb20 + 0.12 * (0.5 * conq_crd + 0.5 * conq_6p)
            last_val_min_core = min_core

            print(
                f"  [VAL {eval_rs.upper()}] Crd={wrcrd*100:5.1f}%(cq={conq_crd*100:4.0f}%) Frd={wrfrd*100:5.1f}% "
                f"| Exp(1v1={wr2*100:5.1f}% 4p={wr4*100:5.1f}% 6p={wr6*100:5.1f}% cq={conq_6p*100:4.0f}%) "
                f"| GH(4p={wr4g*100:5.1f}% 6p={wr6g*100:5.1f}%) "
                f"| Buf(+15%={wrb15*100:5.1f}% +20%={wrb20*100:5.1f}%) "
                f"| minCore={min_core*100:5.1f}% sel={sel_score*100:5.1f}",
                flush=True,
            )

            row = {
                "update": update,
                "decisions": total_decisions,
                "stage": label,
                "roll_wr": roll_wr,
                "explained_var": explained_var,
                "val_crowded_wr": wrcrd,
                "val_friends_wr": wrfrd,
                "val_crowded_conq": conq_crd,
                "val_1v1_wr": wr2,
                "val_4p_wr": wr4,
                "val_6p_wr": wr6,
                "val_6p_conq": conq_6p,
                "val_4p_gh_wr": wr4g,
                "val_6p_gh_wr": wr6g,
                "val_6p_b15_wr": wrb15,
                "val_6p_b20_wr": wrb20,
                "val_6p_gh_sams": eval_6p_gh["avg_sams"],
                "val_6p_gh_silos": eval_6p_gh["avg_silos"],
                "val_6p_gh_hydro": eval_6p_gh["avg_hydro"],
                "val_min_core": min_core,
                "val_sel_score": sel_score,
            }
            history.append(row)

            ckpt_payload = {
                "model": model.state_dict(),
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
            export_fwai(model, args.checkpoint_dir / "latest_strategy.fwai")

            is_best = sel_score >= best_val_score
            if is_best:
                best_val_score = sel_score
                ckpt_payload["best_val_score"] = best_val_score
                export_fwai(model, args.out)
                torch.save(ckpt_payload, args.checkpoint_dir / "best_strategy.pt")
                print(
                    f"  *** NEW BEST StrategyNet (minCore={min_core*100:.1f}%, 6pExp={wr6*100:.1f}%, "
                    f"6pGH={wr6g*100:.1f}%, +15%={wrb15*100:.1f}%, +20%={wrb20*100:.1f}%) -> {args.out} ***",
                    flush=True,
                )

            if is_best or update % 50 == 0:
                env.add_league_checkpoint(str(tmp_w))

            with open(args.checkpoint_dir / "training_history.json", "w") as f:
                json.dump(history, f, indent=2)

        # Adaptive ZPD curriculum escalation gated by BOTH rollout health AND weak-suite VAL floor!
        if not in_warmup:
            spent = update - stage_start_update
            if cur_stage > 0 and len(recent_wins) >= 150 and roll_wr < 0.20 and spent >= 25:
                cur_stage -= 1
                tier, buff, label, _, _, _ = curriculum[cur_stage]
                stage_start_update = update
                env.set_curriculum(tier, buff)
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
                    env.set_curriculum(tier, buff)
                    recent_wins.clear()
                    recent_places.clear()
                    lp = args.checkpoint_dir / f"league_{league_idx}.fwai"
                    export_fwai(model, lp)
                    env.add_league_checkpoint(str(lp))
                    league_idx += 1
                    print(
                        f"  >>> CURRICULUM ESCALATED -> {label} (spent={spent}, roll_wr={roll_wr*100:.1f}%, minCore={last_val_min_core*100:.1f}%)",
                        flush=True,
                    )

    print(f"[StrategyNet Long-Horizon PPO v4] Complete! Best sel_score={best_val_score*100:.1f}, exported to {args.out}")


if __name__ == "__main__":
    main()
