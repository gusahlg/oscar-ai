"""Train StrategyNet via BC Warm-Start + Dedicated Nonlinear Critic Warmup + Long-Horizon PPO + Early League Self-Play."""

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
    StrategyNet,
    export_fwai,
    load_fwai,
    masked_categorical,
    mil_uses_ratio,
)

TRAIN_MAPS = [
    "world",
    "pangaea",
    "northamerica",
    "southamerica",
    "asia",
    "australia",
    "mars",
    "blacksea",
]
# Validation maps ONLY for checkpoint selection (untouched test maps: italia, balkans, china, canada!)
VAL_MAPS = ["europe", "britannia", "africa"]


def resolve_maps(maps_root: Path, names: list[str]) -> list[str]:
    return [str(maps_root / n) for n in names if (maps_root / n / "manifest.json").exists()]


def obs_to_tensors(obs: dict, device: torch.device) -> dict[str, torch.Tensor]:
    return {
        "global": torch.from_numpy(np.asarray(obs["global"], dtype=np.float32)).to(device),
        "entities": torch.from_numpy(np.asarray(obs["entities"], dtype=np.float32)).to(device),
        "entity_valid": torch.from_numpy(np.asarray(obs["entity_valid"], dtype=bool)).to(device),
        "map_grid": torch.from_numpy(np.asarray(obs["map_grid"], dtype=np.float32)).to(device),
        "mil_mask": torch.from_numpy(np.asarray(obs["mil_mask"], dtype=bool)).to(device),
        "ratio_mask": torch.from_numpy(np.asarray(obs["ratio_mask"], dtype=bool)).to(device),
        "econ_mask": torch.from_numpy(np.asarray(obs["econ_mask"], dtype=bool)).to(device),
        "special_mask": torch.from_numpy(np.asarray(obs["special_mask"], dtype=bool)).to(device),
    }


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
    print(f"  Collected {n:,} teacher decision steps in {time.time() - t0:.1f}s")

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
    parser.add_argument("--rollout-steps", type=int, default=256)
    parser.add_argument("--updates", type=int, default=500)
    parser.add_argument("--critic-warmup", type=int, default=10)
    parser.add_argument("--ppo-epochs", type=int, default=3)
    parser.add_argument("--minibatch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=2.0e-4)
    parser.add_argument("--gamma", type=float, default=0.9995)
    parser.add_argument("--gae-lambda", type=float, default=0.985)
    parser.add_argument("--clip-coef", type=float, default=0.18)
    parser.add_argument("--target-kl", type=float, default=0.025)
    parser.add_argument("--ent-coef", type=float, default=0.0012)
    parser.add_argument("--kl-coef", type=float, default=0.008)
    parser.add_argument("--vf-coef", type=float, default=0.8)
    parser.add_argument("--shaping-coef", type=float, default=0.5)
    parser.add_argument("--max-dim", type=int, default=96)
    parser.add_argument("--eval-max-dim", type=int, default=128)
    parser.add_argument("--decision-ticks", type=int, default=6)
    parser.add_argument("--max-ticks", type=int, default=6500)
    parser.add_argument("--num-humans", type=int, default=0, help="0 = stratified 25% 1v1, 25% 4p, 50% 6p")
    parser.add_argument("--num-bots", type=int, default=10)
    parser.add_argument("--bc-batches", type=int, default=10)
    parser.add_argument("--bc-steps-per-env", type=int, default=192)
    parser.add_argument("--bc-epochs", type=int, default=12)
    parser.add_argument("--start-net", type=str, default="weights/start_net.fwai")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--start-stage", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("weights/strategy_net.fwai"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints/ppo_v3"))
    parser.add_argument("--eval-every", type=int, default=25)
    parser.add_argument("--eval-games", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    train_maps = resolve_maps(args.maps_root, TRAIN_MAPS)
    val_maps = resolve_maps(args.maps_root, VAL_MAPS)
    start_net_path = args.start_net if (args.start_net and Path(args.start_net).exists()) else None

    print(
        f"[StrategyNet Long-Horizon PPO v3] device={device} ruleset={args.ruleset} envs={args.num_envs} "
        f"rollout={args.rollout_steps} ({args.num_envs*args.rollout_steps:,}/upd) updates={args.updates} "
        f"gamma={args.gamma} lam={args.gae_lambda} max_dim={args.max_dim} dt={args.decision_ticks}"
    )

    # Zone-of-Proximal-Development (ZPD) curriculum:
    # Per-episode buff is sampled in [1.0, buff], keeping finishing mastery sharp while forging against buffed elites!
    # (tier, max_buff, label, val_weighted_threshold, min_stage_updates, max_stage_updates)
    curriculum = [
        (2, 1.00, "S0_Exact5Experts+League22%_1.00x", 0.87, 50, 140),
        (3, 1.12, "S1_ZPD_Buffed[1.00-1.12x]+League25%", 0.90, 75, 180),
        (3, 1.24, "S2_ZPD_Buffed[1.00-1.24x]+League25%", 0.92, 100, 200),
        (4, 1.38, "S3_ZPD_Buffed[1.00-1.38x]+League30%", 0.94, 120, 220),
        (4, 1.50, "S4_ULTIMATE_Buffed[1.00-1.50x]+League30%", 1.01, 99999, 99999),
    ]
    cur_stage = max(0, min(args.start_stage, len(curriculum) - 1))
    tier, buff, label, _, _, _ = curriculum[cur_stage]
    stage_start_update = args.critic_warmup
    last_val_combo = 0.0

    env = front_sim_py.VecFrontEnv(
        num_envs=args.num_envs,
        map_dirs=train_maps,
        variant="map16x",
        max_dim=args.max_dim,
        include_proc=4,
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

    model = StrategyNet().to(device)
    if args.resume and Path(args.resume).exists():
        if args.resume.endswith(".fwai"):
            load_fwai(model, args.resume)
        else:
            ckpt = torch.load(args.resume, map_location=device)
            model.load_state_dict(ckpt["model"])
        print(f"  Resumed StrategyNet from {args.resume}")
        league_p0 = args.checkpoint_dir / "league_0.fwai"
        export_fwai(model, league_p0)
        env.add_league_checkpoint(str(league_p0))
        print(f"  Seeded League self-play pool with {league_p0.name}")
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
        export_fwai(model, args.out)
        league_p0 = args.checkpoint_dir / "league_0.fwai"
        export_fwai(model, league_p0)
        env.add_league_checkpoint(str(league_p0))

    # Short-lived rolling KL anchor refreshed every 10 updates (trust-region stabilization without freezing!)
    anchor_model = copy.deepcopy(model).to(device).eval()
    for p in anchor_model.parameters():
        p.requires_grad_(False)

    critic_params = (
        list(model.v_fc1.parameters())
        + list(model.v_ln1.parameters())
        + list(model.v_fc2.parameters())
        + list(model.v_ln2.parameters())
        + list(model.value_head.parameters())
    )
    critic_opt = torch.optim.AdamW(critic_params, lr=1e-3, eps=1e-5)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, eps=1e-5, weight_decay=1e-5)

    obs = obs_to_tensors(env.reset(), device)
    recent_wins: deque[float] = deque(maxlen=200)
    recent_places: deque[float] = deque(maxlen=200)
    best_val_score = -1.0
    league_idx = 1

    T = args.rollout_steps
    N = args.num_envs
    t_start = time.time()
    total_decisions = 0
    history = []

    for update in range(1, args.updates + 1):
        in_warmup = update <= args.critic_warmup
        prog = max(0.0, (update - args.critic_warmup) / max(args.updates - args.critic_warmup, 1))
        lr_now = args.lr * (0.15 + 0.85 * (1.0 - prog))
        ent_now = args.ent_coef * (0.15 + 0.85 * (1.0 - prog))
        kl_now = args.kl_coef * (0.10 + 0.90 * (1.0 - prog))
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        b_global = torch.zeros((T, N, 64), device=device)
        b_entities = torch.zeros((T, N, 16, ENTITY_DIM), device=device)
        b_ent_val = torch.zeros((T, N, 16), dtype=torch.bool, device=device)
        b_map = torch.zeros((T, N, 8, 16, 16), device=device)
        b_mil_m = torch.zeros((T, N, 52), dtype=torch.bool, device=device)
        b_rat_m = torch.zeros((T, N, 5), dtype=torch.bool, device=device)
        b_eco_m = torch.zeros((T, N, 11), dtype=torch.bool, device=device)
        b_spc_m = torch.zeros((T, N, 81), dtype=torch.bool, device=device)

        b_act_m = torch.zeros((T, N), dtype=torch.long, device=device)
        b_act_r = torch.zeros((T, N), dtype=torch.long, device=device)
        b_act_e = torch.zeros((T, N), dtype=torch.long, device=device)
        b_act_s = torch.zeros((T, N), dtype=torch.long, device=device)
        b_logp = torch.zeros((T, N), device=device)
        b_val = torch.zeros((T, N), device=device)
        b_rew = torch.zeros((T, N), device=device)
        b_done = torch.zeros((T, N), device=device)

        model.eval()
        with torch.no_grad():
            for step in range(T):
                b_global[step] = obs["global"]
                b_entities[step] = obs["entities"]
                b_ent_val[step] = obs["entity_valid"]
                b_map[step] = obs["map_grid"]
                b_mil_m[step] = obs["mil_mask"]
                b_rat_m[step] = obs["ratio_mask"]
                b_eco_m[step] = obs["econ_mask"]
                b_spc_m[step] = obs["special_mask"]

                ml, rl, el, sl, v = model(
                    obs["global"], obs["entities"], obs["entity_valid"], obs["map_grid"]
                )
                dm = masked_categorical(ml, obs["mil_mask"])
                dr = masked_categorical(rl, obs["ratio_mask"])
                de = masked_categorical(el, obs["econ_mask"])
                ds = masked_categorical(sl, obs["special_mask"])

                am = dm.sample()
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

                next_obs_d, rews, dones, wons, places = env.step(
                    am.cpu().numpy(), ar.cpu().numpy(), ae.cpu().numpy(), as_.cpu().numpy()
                )
                b_rew[step] = torch.from_numpy(np.asarray(rews, dtype=np.float32)).to(device)
                b_done[step] = torch.from_numpy(np.asarray(dones, dtype=np.float32)).to(device)

                dones_np = np.asarray(dones, dtype=bool)
                wons_np = np.asarray(wons, dtype=bool)
                places_np = np.asarray(places, dtype=np.int32)
                for i in np.where(dones_np)[0]:
                    recent_wins.append(1.0 if wons_np[i] else 0.0)
                    recent_places.append(float(places_np[i]))

                obs = obs_to_tensors(next_obs_d, device)
                total_decisions += N

            _, _, _, _, next_val = model(
                obs["global"], obs["entities"], obs["entity_valid"], obs["map_grid"]
            )
            adv = torch.zeros_like(b_rew)
            last_gae = torch.zeros(N, device=device)
            for t in reversed(range(T)):
                non_term = 1.0 - b_done[t]
                next_v = next_val if t == T - 1 else b_val[t + 1]
                delta = b_rew[t] + args.gamma * next_v * non_term - b_val[t]
                last_gae = delta + args.gamma * args.gae_lambda * non_term * last_gae
                adv[t] = last_gae
            returns = adv + b_val

        B = T * N
        f_g = b_global.reshape(B, 64)
        f_e = b_entities.reshape(B, 16, ENTITY_DIM)
        f_ev = b_ent_val.reshape(B, 16)
        f_m = b_map.reshape(B, 8, 16, 16)
        f_mm = b_mil_m.reshape(B, 52)
        f_rm = b_rat_m.reshape(B, 5)
        f_em = b_eco_m.reshape(B, 11)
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
                ml, rl, el, sl, v_new = model(f_g[idx], f_e[idx], f_ev[idx], f_m[idx])
                v_loss = 0.5 * ((v_new - f_ret[idx]) ** 2).mean()

                if in_warmup:
                    critic_opt.zero_grad()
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
                ent = (dm.entropy() + use_r * dr.entropy() + de.entropy() + ds.entropy()).mean()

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
                        aml, arl, ael, asl, _ = anchor_model(f_g[idx], f_e[idx], f_ev[idx], f_m[idx])
                    anchor_kl = (
                        masked_kl(ml, aml, f_mm[idx])
                        + use_r * masked_kl(rl, arl, f_rm[idx])
                        + masked_kl(el, ael, f_em[idx])
                        + masked_kl(sl, asl, f_sm[idx])
                    ).mean()
                else:
                    anchor_kl = torch.tensor(0.0, device=device)

                mb_adv = f_adv[idx]
                pg1 = -mb_adv * ratio
                pg2 = -mb_adv * torch.clamp(ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef)
                pg_loss = torch.max(pg1, pg2).mean()
                loss = pg_loss + args.vf_coef * v_loss - ent_now * ent + kl_now * anchor_kl

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()

                pg_loss_acc += float(pg_loss.item())
                v_loss_acc += float(v_loss.item())
                ent_acc += float(ent.item())
                approx_kl_acc += approx_kl
                clip_acc += clip_frac
                mb_cnt += 1

        # Refresh rolling KL anchor every 10 updates so PPO can drift freely while staying smooth!
        if not in_warmup and update % 10 == 0:
            anchor_model.load_state_dict(model.state_dict())

        roll_wr = float(np.mean(recent_wins)) if recent_wins else 0.0
        roll_pl = float(np.mean(recent_places)) if recent_places else 0.0
        sps = total_decisions / max(time.time() - t_start, 1e-6)

        if update == 1 or update == args.critic_warmup or update % 5 == 0 or update == args.updates:
            tag = "CRITIC_WARMUP" if in_warmup else label
            print(
                f"Upd {update:03d}/{args.updates} [{tag}] | wr={roll_wr*100:5.1f}% (n={len(recent_wins):3d}) "
                f"| pl={roll_pl:.2f} | pg={pg_loss_acc/max(mb_cnt,1):+.4f} vf={v_loss_acc/max(mb_cnt,1):.4f} "
                f"ent={ent_acc/max(mb_cnt,1):.3f} kl={approx_kl_acc/max(mb_cnt,1):.4f} clip={clip_acc/max(mb_cnt,1):.2f} "
                f"| {total_decisions/1e6:.2f}M dec ({sps:.0f}/s)"
            )

        if (update % args.eval_every == 0 or update == args.updates) and not in_warmup:
            tmp_w = args.checkpoint_dir / f"strategy_upd_{update}.fwai"
            export_fwai(model, tmp_w)
            is_mixed = args.ruleset.lower() in ("mixed", "dual")
            eval_rs = "frontwars" if is_mixed else args.ruleset
            # Fixed validation seeds for low-variance, apples-to-apples checkpoint selection
            eval_2p = front_sim_py.evaluate_rust_agent(
                map_dirs=val_maps if val_maps else train_maps,
                num_games=args.eval_games,
                variant="map16x",
                max_dim=args.eval_max_dim,
                ruleset=eval_rs,
                opponent_tier=2,
                opponent_buff=1.0,
                num_humans=2,
                num_bots=args.num_bots,
                max_ticks=args.max_ticks,
                start_net_path=start_net_path,
                strategy_net_path=str(tmp_w),
                seed=5555,
            )
            eval_4p = front_sim_py.evaluate_rust_agent(
                map_dirs=val_maps if val_maps else train_maps,
                num_games=args.eval_games,
                variant="map16x",
                max_dim=args.eval_max_dim,
                ruleset=eval_rs,
                opponent_tier=2,
                opponent_buff=1.0,
                num_humans=4,
                num_bots=args.num_bots,
                max_ticks=args.max_ticks,
                start_net_path=start_net_path,
                strategy_net_path=str(tmp_w),
                seed=7777,
            )
            eval_6p = front_sim_py.evaluate_rust_agent(
                map_dirs=val_maps if val_maps else train_maps,
                num_games=args.eval_games,
                variant="map16x",
                max_dim=args.eval_max_dim,
                ruleset=eval_rs,
                opponent_tier=2,
                opponent_buff=1.0,
                num_humans=6,
                num_bots=args.num_bots,
                max_ticks=args.max_ticks,
                start_net_path=start_net_path,
                strategy_net_path=str(tmp_w),
                seed=9999,
            )
            eval_6p_buff = front_sim_py.evaluate_rust_agent(
                map_dirs=val_maps if val_maps else train_maps,
                num_games=max(30, args.eval_games // 2),
                variant="map16x",
                max_dim=args.eval_max_dim,
                ruleset=eval_rs,
                opponent_tier=3,
                opponent_buff=1.20,
                num_humans=6,
                num_bots=args.num_bots,
                max_ticks=args.max_ticks,
                start_net_path=start_net_path,
                strategy_net_path=str(tmp_w),
                seed=11111,
            )
            eval_1v1_gh = front_sim_py.evaluate_rust_agent(
                map_dirs=val_maps if val_maps else train_maps,
                num_games=max(30, args.eval_games // 2),
                variant="map16x",
                max_dim=args.eval_max_dim,
                ruleset=eval_rs,
                opponent_tier=1,
                opponent_buff=1.0,
                num_humans=2,
                num_bots=args.num_bots,
                max_ticks=args.max_ticks,
                start_net_path=start_net_path,
                strategy_net_path=str(tmp_w),
                seed=6666,
            )
            eval_6p_gh = front_sim_py.evaluate_rust_agent(
                map_dirs=val_maps if val_maps else train_maps,
                num_games=max(30, args.eval_games // 2),
                variant="map16x",
                max_dim=args.eval_max_dim,
                ruleset=eval_rs,
                opponent_tier=1,
                opponent_buff=1.0,
                num_humans=6,
                num_bots=args.num_bots,
                max_ticks=args.max_ticks,
                start_net_path=start_net_path,
                strategy_net_path=str(tmp_w),
                seed=8888,
            )
            wr2 = eval_2p["win_rate"]
            wr4 = eval_4p["win_rate"]
            wr6 = eval_6p["win_rate"]
            wr6b = eval_6p_buff["win_rate"]
            wr1g = eval_1v1_gh["win_rate"]
            wr6g = eval_6p_gh["win_rate"]
            fw_combo = 0.15 * wr2 + 0.25 * wr4 + 0.30 * wr6 + 0.15 * wr1g + 0.15 * wr6g
            if is_mixed:
                eval_of6 = front_sim_py.evaluate_rust_agent(
                    map_dirs=val_maps if val_maps else train_maps,
                    num_games=args.eval_games,
                    variant="map16x",
                    max_dim=args.eval_max_dim,
                    ruleset="openfront",
                    opponent_tier=2,
                    opponent_buff=1.0,
                    num_humans=6,
                    num_bots=args.num_bots,
                    max_ticks=args.max_ticks,
                    start_net_path=start_net_path,
                    strategy_net_path=str(tmp_w),
                    seed=13333,
                )
                wrof6 = eval_of6["win_rate"]
                combo = 0.55 * fw_combo + 0.35 * wrof6 + 0.10 * wr6b
                last_val_combo = 0.60 * fw_combo + 0.40 * wrof6
                print(
                    f"  [VAL vs Experts+GH] FW(1v1={wr2*100:5.1f}% 4p={wr4*100:5.1f}% 6p={wr6*100:5.1f}% 1v1GH={wr1g*100:5.1f}% 6pGH={wr6g*100:5.1f}% 6p+20%={wr6b*100:5.1f}%) "
                    f"| OF(6p={wrof6*100:5.1f}% pl={eval_of6['avg_place']:.2f}) | weighted={combo*100:5.1f}%"
                )
            else:
                wrof6 = None
                combo = 0.90 * fw_combo + 0.10 * wr6b
                last_val_combo = fw_combo
                print(
                    f"  [VAL maps] Exp(1v1={wr2*100:5.1f}% 4p={wr4*100:5.1f}% 6p={wr6*100:5.1f}% t={eval_6p['avg_ticks']:.0f}) "
                    f"| GH(1v1={wr1g*100:5.1f}% 6p={wr6g*100:5.1f}%) | 6p+20%={wr6b*100:5.1f}% | weighted={combo*100:5.1f}%"
                )
            history.append(
                {
                    "update": update,
                    "decisions": total_decisions,
                    "stage": label,
                    "roll_wr": roll_wr,
                    "val_1v1_wr": wr2,
                    "val_4p_wr": wr4,
                    "val_6p_wr": wr6,
                    "val_1v1_gh_wr": wr1g,
                    "val_6p_gh_wr": wr6g,
                    "val_6p_buff20_wr": wr6b,
                    "val_of_6p_wr": wrof6,
                    "val_weighted": combo,
                }
            )
            is_best = combo >= best_val_score
            if is_best:
                best_val_score = combo
                export_fwai(model, args.out)
                torch.save(
                    {
                        "model": model.state_dict(),
                        "update": update,
                        "val_1v1": wr2,
                        "val_4p": wr4,
                        "val_6p": wr6,
                        "val_6p_buff20": wr6b,
                    },
                    args.checkpoint_dir / "best_strategy.pt",
                )
                print(
                    f"  *** New best StrategyNet (1v1={wr2*100:.1f}%, 4p={wr4*100:.1f}%, 6p={wr6*100:.1f}%, 6p+20%={wr6b*100:.1f}%) saved to {args.out} ***"
                )

            # Add strong/diverse snapshots to League self-play pool without flooding out older styles
            if is_best or update % 50 == 0:
                env.add_league_checkpoint(str(tmp_w))

        # Adaptive ZPD curriculum controller:
        # Escalate only when rollout WR stays healthy (>= 28%) so PPO never starves on 0%-WR trajectories;
        # step down 1 notch if rollout WR ever falls below 16% over >= 120 episodes!
        if not in_warmup:
            spent = update - stage_start_update
            if cur_stage > 0 and len(recent_wins) >= 120 and roll_wr < 0.16 and spent >= 25:
                cur_stage -= 1
                tier, buff, label, _, _, _ = curriculum[cur_stage]
                stage_start_update = update
                env.set_curriculum(tier, buff)
                recent_wins.clear()
                recent_places.clear()
                print(
                    f"  <<< ZPD STARVATION GUARD -> stepped back to {label} (roll_wr was {roll_wr*100:.1f}%)"
                )
            elif cur_stage + 1 < len(curriculum):
                _, _, _, val_thresh, min_u, max_u = curriculum[cur_stage]
                healthy_wr = len(recent_wins) >= 80 and roll_wr >= 0.28
                if healthy_wr and ((spent >= min_u and last_val_combo >= val_thresh) or spent >= max_u):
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
                        f"  >>> CURRICULUM ESCALATED -> {label} (spent={spent} upd, roll_wr={roll_wr*100:.1f}%, val={last_val_combo*100:.1f}%, saved {lp.name})!"
                    )

    with open(args.checkpoint_dir / "training_history.json", "w") as f:
        json.dump(history, f, indent=2)
    print(f"[StrategyNet Long-Horizon PPO v3] Complete! Best val weighted WR: {best_val_score*100:.1f}%, exported to {args.out}")


if __name__ == "__main__":
    main()
