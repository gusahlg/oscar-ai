"""Two-round Soft Policy+Value Distillation + DAgger to bootstrap StrategyNet (v6 / v7m 15M / v7t 80M) from a champion teacher!"""

from __future__ import annotations

import argparse
import time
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
    MAP_GRID,
    MAX_ENTITIES,
    NUM_ECON_ACTIONS,
    NUM_MIL_ACTIONS,
    NUM_RATIO_ACTIONS,
    NUM_SPECIAL_ACTIONS,
    StrategyNetV6,
    StrategyNetV7,
    compute_ratio_mask_batch,
    export_fwai,
    load_strategy_model,
    masked_categorical,
    mil_uses_ratio,
)
from train_ppo import TRAIN_MAPS, VAL_MAPS, eval_suite_gpu, obs_to_tensors, resolve_maps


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
def _sample_driver_and_query_teacher(
    driver: torch.nn.Module,
    teacher: torch.nn.Module,
    obs: dict[str, torch.Tensor],
    use_amp: bool,
    temperature: float,
) -> tuple[np.ndarray, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    is_driver_cond = isinstance(driver, (StrategyNetV6, StrategyNetV7))
    is_teacher_cond = isinstance(teacher, (StrategyNetV6, StrategyNetV7))
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        if is_driver_cond:
            ah, ee, d_ml, d_el, d_sl, _ = driver.encode_backbone(
                obs["global"], obs["entities"], obs["entity_valid"], obs["map_grid"], compute_value=False
            )
        else:
            d_ml, d_rl, d_el, d_sl, _ = driver(
                obs["global"], obs["entities"], obs["entity_valid"], obs["map_grid"], compute_value=False
            )
    d_ml, d_el, d_sl = d_ml.float(), d_el.float(), d_sl.float()
    dm = masked_categorical(d_ml / temperature, obs["mil_mask"])
    am = dm.sample()
    r_mask = compute_ratio_mask_batch(am, obs["troops"], obs["tn_needs_boat"])
    if is_driver_cond:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            d_rl = driver.ratio_logits_for(ah, ee, obs["entity_valid"], am, obs["global"])
    d_rl = d_rl.float()
    dr = masked_categorical(d_rl / temperature, r_mask)
    de = masked_categorical(d_el / temperature, obs["econ_mask"])
    ds = masked_categorical(d_sl / temperature, obs["special_mask"])
    ar, ae, as_ = dr.sample(), de.sample(), ds.sample()

    # Query frozen teacher on exact same state (ratio conditioned on teacher's greedy mil!)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        if is_teacher_cond:
            t_ah, t_ee, t_ml, t_el, t_sl, t_v = teacher.encode_backbone(
                obs["global"], obs["entities"], obs["entity_valid"], obs["map_grid"], compute_value=True
            )
            t_mil_pick = t_ml.float().masked_fill(~obs["mil_mask"], -1e9).argmax(dim=-1)
            t_rl = teacher.ratio_logits_for(t_ah, t_ee, obs["entity_valid"], t_mil_pick, obs["global"])
        else:
            t_ml, t_rl, t_el, t_sl, t_v = teacher(
                obs["global"], obs["entities"], obs["entity_valid"], obs["map_grid"], compute_value=True
            )
            t_mil_pick = t_ml.float().masked_fill(~obs["mil_mask"], -1e9).argmax(dim=-1)
    t_r_mask = compute_ratio_mask_batch(t_mil_pick, obs["troops"], obs["tn_needs_boat"])
    acts = torch.stack([am, ar, ae, as_], dim=0).cpu().numpy()
    return acts, t_mil_pick, t_r_mask, t_ml.float(), t_rl.float(), t_el.float(), t_sl.float(), t_v.float()


@torch.no_grad()
def collect_distill_round(
    envs: list[front_sim_py.VecFrontEnv],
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

    def _store(lo: int, hi: int, o: dict[str, torch.Tensor], t_pick, t_rm, t_ml, t_rl, t_el, t_sl, t_v) -> None:
        buf["global"][lo:hi] = o["global"].cpu()
        buf["entities"][lo:hi] = o["entities"].cpu()
        buf["entity_valid"][lo:hi] = o["entity_valid"].cpu()
        buf["map_grid"][lo:hi] = o["map_grid"].cpu()
        buf["mil_mask"][lo:hi] = o["mil_mask"].cpu()
        buf["ratio_mask"][lo:hi] = t_rm.cpu()
        buf["econ_mask"][lo:hi] = o["econ_mask"].cpu()
        buf["special_mask"][lo:hi] = o["special_mask"].cpu()
        buf["cond_mil"][lo:hi] = t_pick.cpu()
        buf["t_mil"][lo:hi] = t_ml.cpu().to(torch.float16)
        buf["t_rat"][lo:hi] = t_rl.cpu().to(torch.float16)
        buf["t_eco"][lo:hi] = t_el.cpu().to(torch.float16)
        buf["t_spc"][lo:hi] = t_sl.cpu().to(torch.float16)
        buf["t_val"][lo:hi] = t_v.cpu()

    if len(envs) == 2:
        env_a, env_b = envs
        obs_a = obs_to_tensors(env_a.reset(), device)
        obs_b = obs_to_tensors(env_b.reset(), device)
        na = obs_a["global"].shape[0]
        nb = obs_b["global"].shape[0]
        with ThreadPoolExecutor(max_workers=1) as pool:
            fut_a = None
            for s in range(steps):
                lo_a = s * num_envs
                lo_b = lo_a + na
                if fut_a is not None:
                    obs_a = obs_to_tensors(fut_a.result()[0], device)
                acts_a, *ta = _sample_driver_and_query_teacher(driver, teacher, obs_a, use_amp, temperature)
                fut_a = pool.submit(env_a.step, acts_a[0], acts_a[1], acts_a[2], acts_a[3])
                _store(lo_a, lo_a + na, obs_a, *ta)

                acts_b, *tb = _sample_driver_and_query_teacher(driver, teacher, obs_b, use_amp, temperature)
                fut_b = pool.submit(env_b.step, acts_b[0], acts_b[1], acts_b[2], acts_b[3])
                _store(lo_b, lo_b + nb, obs_b, *tb)
                obs_b = obs_to_tensors(fut_b.result()[0], device)
            if fut_a is not None:
                fut_a.result()
    else:
        env = envs[0]
        obs = obs_to_tensors(env.reset(), device)
        for s in range(steps):
            lo = s * num_envs
            hi = lo + num_envs
            acts, *t_out = _sample_driver_and_query_teacher(driver, teacher, obs, use_amp, temperature)
            _store(lo, hi, obs, *t_out)
            next_obs_d, _, _, _, _ = env.step(acts[0], acts[1], acts[2], acts[3])
            obs = obs_to_tensors(next_obs_d, device)

    return buf


def train_distill_epochs(
    student: torch.nn.Module,
    data: dict[str, torch.Tensor],
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    use_amp: bool,
    tag: str,
) -> None:
    use_fused = device.type == "cuda"
    opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=1e-5, fused=use_fused)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=lr * 0.1)
    n = data["global"].shape[0]
    student.train()
    for ep in range(1, epochs + 1):
        perm = torch.randperm(n)
        kl_m_s = torch.zeros((), device=device)
        kl_r_s = torch.zeros((), device=device)
        kl_e_s = torch.zeros((), device=device)
        kl_s_s = torch.zeros((), device=device)
        vl_s = torch.zeros((), device=device)
        acc_m_s = torch.zeros((), device=device)
        acc_e_s = torch.zeros((), device=device)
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
                s_ml.float(),
                s_rl.float(),
                s_el.float(),
                s_sl.float(),
                s_v.float(),
            )
            use_r = mil_uses_ratio(cm).float()
            kl_m = masked_kl_teacher_student(tm, s_ml, mm).mean()
            kl_r = (masked_kl_teacher_student(tr, s_rl, rm) * use_r).sum() / use_r.sum().clamp(min=1.0)
            kl_e = masked_kl_teacher_student(te, s_el, em).mean()
            kl_s = masked_kl_teacher_student(ts, s_sl, sm).mean()
            v_loss = F.smooth_l1_loss(s_v, tv)
            loss = kl_m + 0.65 * kl_r + 1.2 * kl_e + 1.1 * kl_s + 0.8 * v_loss

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()

            with torch.no_grad():
                t_am = tm.masked_fill(~mm, -1e9).argmax(dim=-1)
                s_am = s_ml.masked_fill(~mm, -1e9).argmax(dim=-1)
                t_ae = te.masked_fill(~em, -1e9).argmax(dim=-1)
                s_ae = s_el.masked_fill(~em, -1e9).argmax(dim=-1)
                acc_m_s += (t_am == s_am).float().mean()
                acc_e_s += (t_ae == s_ae).float().mean()
                kl_m_s += kl_m.detach()
                kl_r_s += kl_r.detach()
                kl_e_s += kl_e.detach()
                kl_s_s += kl_s.detach()
                vl_s += v_loss.detach()
                cnt += 1
        sched.step()
        print(
            f"  [{tag}] Ep {ep:02d}/{epochs} | KL(m={kl_m_s.item()/cnt:.4f} r={kl_r_s.item()/cnt:.4f} "
            f"e={kl_e_s.item()/cnt:.4f} s={kl_s_s.item()/cnt:.4f}) v={vl_s.item()/cnt:.4f} "
            f"| agree(mil={acc_m_s.item()/cnt*100:.1f}% econ={acc_e_s.item()/cnt*100:.1f}%)",
            flush=True,
        )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--maps-root", type=Path, default=Path("vendor/OpenFrontIO/resources/maps"))
    p.add_argument("--ruleset", type=str, default="frontwars")
    p.add_argument("--arch", type=str, default="v7m", choices=["v6", "v7m", "v7t"])
    p.add_argument("--teacher", type=Path, required=True)
    p.add_argument("--start-net", type=str, default="weights/start_net.fwai")
    p.add_argument("--out", type=Path, required=True, help="Output .fwai path (Q8 actor-only for v7, FP32 for v6)")
    p.add_argument("--pt-out", type=Path, default=None, help="Optional full FP32 .pt checkpoint for exact PPO warm-start")
    p.add_argument("--num-envs", type=int, default=64)
    p.add_argument("--round-steps", type=int, default=2000, help="Steps per env per DAgger round")
    p.add_argument("--epochs-r1", type=int, default=6)
    p.add_argument("--epochs-r2", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--max-dim", type=int, default=120)
    p.add_argument("--decision-ticks", type=int, default=4)
    p.add_argument("--eval-games", type=int, default=18)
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
    is_v7 = args.arch in ("v7m", "v7t")
    student: torch.nn.Module = (
        StrategyNetV7(args.arch).to(device) if is_v7 else StrategyNetV6().to(device)
    )
    n_params = sum(x.numel() for x in student.parameters())
    print(
        f"[Distill {args.arch.upper()}] teacher={args.teacher} -> {args.arch.upper()} ({n_params/1e6:.2f}M params) "
        f"ruleset={args.ruleset} maps={len(train_maps)} envs={args.num_envs} dt={args.decision_ticks} "
        f"device={device} bf16={use_amp}",
        flush=True,
    )

    # Double-buffered env pair for overlapping Rust sim with GPU inference!
    na = args.num_envs // 2
    nb = args.num_envs - na
    env_kwargs = dict(
        map_dirs=train_maps,
        variant="map16x",
        max_dim=args.max_dim,
        include_proc=8,
        ruleset=args.ruleset,
        curriculum_tier=3,
        opponent_buff=1.18,
        num_humans=0,
        num_bots=10,
        decision_ticks=args.decision_ticks,
        max_ticks=6500,
        gamma=0.9997,
        shaping_coef=0.5,
        start_net_path=start_net_path,
    )
    envs = [
        front_sim_py.VecFrontEnv(num_envs=na, seed=args.seed, **env_kwargs),
        front_sim_py.VecFrontEnv(num_envs=nb, seed=args.seed + 100_000, **env_kwargs),
    ]
    for e in envs:
        e.add_league_checkpoint(str(args.teacher))

    t0 = time.time()
    print(f"Round 1: Collecting {args.num_envs * args.round_steps:,} teacher-driven transitions...", flush=True)
    d1 = collect_distill_round(envs, teacher, teacher, args.round_steps, args.num_envs, device, use_amp, temperature=1.05)
    print(f"  Collected Round 1 in {time.time() - t0:.1f}s ({(args.num_envs*args.round_steps)/max(time.time()-t0,1e-6):.0f}/s)", flush=True)
    train_distill_epochs(student, d1, args.epochs_r1, args.batch_size, args.lr, device, use_amp, "R1-Teacher")

    t1 = time.time()
    print(f"Round 2 (DAgger): Collecting {args.num_envs * args.round_steps:,} student-driven transitions...", flush=True)
    d2 = collect_distill_round(envs, student, teacher, args.round_steps, args.num_envs, device, use_amp, temperature=1.0)
    print(f"  Collected Round 2 in {time.time() - t1:.1f}s ({(args.num_envs*args.round_steps)/max(time.time()-t1,1e-6):.0f}/s)", flush=True)
    merged = {k: torch.cat([d1[k], d2[k]], dim=0) for k in d1.keys()}
    del d1, d2
    train_distill_epochs(student, merged, args.epochs_r2, args.batch_size, args.lr * 0.5, device, use_amp, "R2-DAgger")

    export_fwai(student, args.out, quantize_q8=is_v7, actor_only=is_v7)
    if args.pt_out is not None:
        args.pt_out.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": student.state_dict(), "arch": args.arch}, args.pt_out)
    print(f"[Distill {args.arch.upper()}] Exported -> {args.out} ({time.time() - t0:.1f}s total)", flush=True)

    # Fast GPU-batched verification + Rust Q8 latency benchmark!
    lat = front_sim_py.bench_strategy_latency_ms(str(args.out), 40)
    print(f"  Rust Q8/F32 select_greedy CPU latency: p50={lat['p50_ms']:.2f}ms p95={lat['p95_ms']:.2f}ms", flush=True)
    if args.eval_games > 0:
        eval_env = front_sim_py.EvalVecEnv(
            map_dirs=val_maps,
            variant="map16x",
            max_dim=140,
            ruleset=args.ruleset,
            start_net_path=start_net_path,
            seed=9001,
        )
        eg = args.eval_games
        for label, mdl in [("Teacher", teacher), (f"Distilled({args.arch})", student)]:
            e_crd = eval_suite_gpu(eval_env, mdl, device, use_amp, eg, 4, 1.0, 1, 18, 6500, args.decision_ticks, 13333)
            e_pun = eval_suite_gpu(eval_env, mdl, device, use_amp, eg, 6, 1.0, 4, 12, 6500, args.decision_ticks, 15555)
            e_6p = eval_suite_gpu(eval_env, mdl, device, use_amp, eg, 2, 1.0, 6, 10, 6500, args.decision_ticks, 9999)
            print(
                f"  [GPU-VAL {label:16s}] Crd={e_crd['win_rate']*100:5.1f}%(cq={e_crd['conquest_wins']}/{e_crd['games']}) "
                f"| Pun={e_pun['win_rate']*100:5.1f}%(t={e_pun['avg_agent_ticks']:.0f}) "
                f"| 6pExp={e_6p['win_rate']*100:5.1f}% "
                f"| Fac={e_pun['avg_factories']:.1f} SAM={e_pun['avg_sams']:.1f} Atm={e_pun['avg_atoms']:.1f} Hyd={e_pun['avg_hydro']:.1f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
