"""Train StartLocationNet using paired-seed counterfactual rollouts in Rust."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import front_sim_py
import numpy as np
import torch
import torch.nn.functional as F

from models import StartLocationNet, export_fwai, load_fwai

DEFAULT_TRAIN_MAPS = [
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
]
DEFAULT_VAL_MAPS = ["europe", "britannia", "africa"]


def resolve_maps(maps_root: Path, names: list[str]) -> list[str]:
    return [str(maps_root / n) for n in names if (maps_root / n / "manifest.json").exists()]


def compute_loss(
    logits: torch.Tensor, eval_mask: torch.Tensor, eval_scores: torch.Tensor
) -> torch.Tensor:
    # 1. Masked MSE on evaluated candidates (predicts exact relative spawn advantage)
    mse = ((logits - eval_scores) ** 2 * eval_mask.float()).sum() / eval_mask.float().sum().clamp(min=1.0)

    # 2. ListNet cross-entropy ranking loss across paired candidates per scenario
    masked_pred = logits.masked_fill(~eval_mask, -1e9)
    masked_tgt = (eval_scores * 1.5).masked_fill(~eval_mask, -1e9)
    target_probs = torch.softmax(masked_tgt, dim=-1)
    log_pred_probs = F.log_softmax(masked_pred, dim=-1)
    valid_rows = eval_mask.sum(dim=-1) >= 2
    if valid_rows.any():
        listnet = -(target_probs[valid_rows] * log_pred_probs[valid_rows]).sum(dim=-1).mean()
    else:
        listnet = torch.tensor(0.0, device=logits.device)
    return 0.5 * mse + 1.0 * listnet


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--maps-root", type=Path, default=Path("vendor/OpenFrontIO/resources/maps"))
    parser.add_argument("--ruleset", type=str, default="frontwars")
    parser.add_argument("--scenarios", type=int, default=900)
    parser.add_argument("--val-scenarios", type=int, default=160)
    parser.add_argument("--candidates", type=int, default=6)
    parser.add_argument("--rollout-ticks", type=int, default=3000)
    parser.add_argument("--max-dim", type=int, default=120)
    parser.add_argument("--num-humans", type=int, default=0, help="0 = mixed 2/4/6p lobbies")
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--strategy-net", type=str, default=None)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--out", type=Path, default=Path("weights/start_net.fwai"))
    parser.add_argument("--seed", type=int, default=101)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[StartLocationNet] device={device} ruleset={args.ruleset} scenarios={args.scenarios}")

    train_maps = resolve_maps(args.maps_root, DEFAULT_TRAIN_MAPS)
    val_maps = resolve_maps(args.maps_root, DEFAULT_VAL_MAPS)
    print(f"  Train maps ({len(train_maps)}): {[Path(m).name for m in train_maps]}")
    print(f"  Held-out val maps ({len(val_maps)}): {[Path(m).name for m in val_maps]}")

    t0 = time.time()
    train_ds = front_sim_py.collect_start_dataset(
        train_maps,
        num_scenarios=args.scenarios,
        candidates_per_scenario=args.candidates,
        rollout_ticks=args.rollout_ticks,
        variant="map16x",
        max_dim=args.max_dim,
        include_proc=4,
        ruleset=args.ruleset,
        num_humans=args.num_humans,
        num_bots=8,
        strategy_net_path=args.strategy_net,
        seed=args.seed,
    )
    val_ds = front_sim_py.collect_start_dataset(
        val_maps if val_maps else train_maps,
        num_scenarios=args.val_scenarios,
        candidates_per_scenario=args.candidates,
        rollout_ticks=args.rollout_ticks,
        variant="map16x",
        max_dim=args.max_dim,
        include_proc=0,
        ruleset=args.ruleset,
        num_humans=args.num_humans,
        num_bots=8,
        strategy_net_path=args.strategy_net,
        seed=args.seed + 50_000,
    )
    print(f"  Collected {args.scenarios}+{args.val_scenarios} paired counterfactual scenarios in {time.time() - t0:.1f}s")

    def to_tensors(ds: dict) -> tuple[torch.Tensor, ...]:
        return (
            torch.from_numpy(np.asarray(ds["map_grid"], dtype=np.float32)).to(device),
            torch.from_numpy(np.asarray(ds["cells_x"], dtype=np.int64)).to(device),
            torch.from_numpy(np.asarray(ds["cells_y"], dtype=np.int64)).to(device),
            torch.from_numpy(np.asarray(ds["locals"], dtype=np.float32)).to(device),
            torch.from_numpy(np.asarray(ds["valid"], dtype=bool)).to(device),
            torch.from_numpy(np.asarray(ds["eval_mask"], dtype=bool)).to(device),
            torch.from_numpy(np.asarray(ds["eval_scores"], dtype=np.float32)).to(device),
        )

    tr_map, tr_cx, tr_cy, tr_loc, tr_val, tr_em, tr_sc = to_tensors(train_ds)
    va_map, va_cx, va_cy, va_loc, va_val, va_em, va_sc = to_tensors(val_ds)

    model = StartLocationNet().to(device)
    if args.resume and Path(args.resume).exists():
        load_fwai(model, args.resume)
        print(f"  Resumed weights from {args.resume}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best_val_top1 = -1e9
    best_val_loss = float("inf")
    n_tr = tr_map.shape[0]
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        tr_loss_sum = 0.0
        steps = 0
        for s in range(0, n_tr, args.batch_size):
            idx = perm[s : s + args.batch_size]
            mg = tr_map[idx]
            cx = tr_cx[idx]
            cy = tr_cy[idx]
            # Dihedral flip augmentation so the CNN learns map-invariant coastal/chokepoint geometry!
            if torch.rand(1).item() < 0.5:
                mg = torch.flip(mg, dims=[-1])
                cx = 31 - cx
            if torch.rand(1).item() < 0.5:
                mg = torch.flip(mg, dims=[-2])
                cy = 31 - cy
            logits = model(mg, cx, cy, tr_loc[idx], tr_val[idx])
            loss = compute_loss(logits, tr_em[idx], tr_sc[idx])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss_sum += float(loss.item())
            steps += 1
        sched.step()

        model.eval()
        with torch.no_grad():
            va_logits = model(va_map, va_cx, va_cy, va_loc, va_val)
            va_loss = float(compute_loss(va_logits, va_em, va_sc).item())
            masked_va = va_logits.masked_fill(~va_em, -1e9)
            top1_idx = masked_va.argmax(dim=-1)
            top1_score = float(va_sc[torch.arange(va_sc.shape[0], device=device), top1_idx].mean().item())
            best_possible = float(va_sc.masked_fill(~va_em, -1e9).max(dim=-1).values.mean().item())

        if top1_score > best_val_top1 or (abs(top1_score - best_val_top1) < 1e-4 and va_loss < best_val_loss):
            best_val_top1 = top1_score
            best_val_loss = va_loss
            export_fwai(model, args.out)
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(
                f"  Epoch {epoch:02d}/{args.epochs} | tr_loss={tr_loss_sum/max(steps,1):.4f} "
                f"| val_loss={va_loss:.4f} | val_top1_adv=+{top1_score:.3f} (oracle=+{best_possible:.3f})"
            )

    print(f"[StartLocationNet] Saved best pure-Rust weights to {args.out}")


if __name__ == "__main__":
    main()
