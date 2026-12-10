"""Comprehensive honest benchmark evaluating pure-Rust StartLocationNet + StrategyNet across untouched & newly-locked test maps."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import front_sim_py

SEEN_MAPS = ["world", "pangaea", "northamerica", "asia"]
VAL_MAPS = ["europe", "britannia", "africa"]
UNTOUCHED_TEST_MAPS = ["italia", "balkans", "china", "canada"]
# Brand-new strictly locked held-out maps (never inspected or tuned against!)
LOCKED_TEST_MAPS = ["france", "japan", "scandinavia", "indiansubcontinent"]


def resolve(root: Path, names: list[str]) -> list[str]:
    found = [str(root / n) for n in names if (root / n / "manifest.json").exists()]
    if len(found) != len(names):
        missing = [n for n in names if not (root / n / "manifest.json").exists()]
        raise FileNotFoundError(f"Missing maps under {root}: {missing}")
    return found


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--maps-root", type=Path, default=Path("vendor/OpenFrontIO/resources/maps"))
    parser.add_argument("--start-net", type=str, default="weights/start_net.fwai")
    parser.add_argument("--strategy-net", type=str, default="weights/strategy_net.fwai")
    parser.add_argument("--openfront-strategy-net", type=str, default="weights/strategy_net_openfront.fwai")
    parser.add_argument("--games", type=int, default=120)
    parser.add_argument("--max-dim", type=int, default=140)
    parser.add_argument("--max-ticks", type=int, default=6500)
    parser.add_argument("--out-json", type=Path, default=Path("checkpoints/eval_report.json"))
    args = parser.parse_args()

    for label, p in (
        ("start-net", args.start_net),
        ("strategy-net", args.strategy_net),
        ("openfront-strategy-net", args.openfront_strategy_net),
    ):
        if p and not Path(p).exists():
            raise FileNotFoundError(f"Required --{label} does not exist: {p}")

    s_net = args.start_net
    p_net = args.strategy_net
    of_net = args.openfront_strategy_net
    seen = resolve(args.maps_root, SEEN_MAPS)
    val = resolve(args.maps_root, VAL_MAPS)
    test = resolve(args.maps_root, UNTOUCHED_TEST_MAPS)
    locked = resolve(args.maps_root, LOCKED_TEST_MAPS)

    suites = [
        ("FW | Untouched Test | 1v1 vs GoodHuman (10b)", test, "frontwars", 1, 1.0, 2, 10, args.max_dim),
        ("FW | Untouched Test | 1v1 vs Experts (10b)", test, "frontwars", 2, 1.0, 2, 10, args.max_dim),
        ("FW | Untouched Test | 4p FFA vs GoodHumans (10b)", test, "frontwars", 1, 1.0, 4, 10, args.max_dim),
        ("FW | Untouched Test | 4p FFA vs Experts (10b)", test, "frontwars", 2, 1.0, 4, 10, args.max_dim),
        ("FW | Untouched Test | 6p FFA vs GoodHumans (10b)", test, "frontwars", 1, 1.0, 6, 10, args.max_dim),
        ("FW | Untouched Test | 6p FFA vs All 5 Experts (10b)", test, "frontwars", 2, 1.0, 6, 10, args.max_dim),
        ("FW | Locked New4    | 6p FFA vs GoodHumans (10b)", locked, "frontwars", 1, 1.0, 6, 10, args.max_dim),
        ("FW | Locked New4    | 6p FFA vs All 5 Experts (10b)", locked, "frontwars", 2, 1.0, 6, 10, args.max_dim),
        ("FW | Val Maps       | 6p FFA vs All 5 Experts (10b)", val, "frontwars", 2, 1.0, 6, 10, args.max_dim),
        ("FW | Seen Maps      | 6p FFA vs All 5 Experts (10b)", seen, "frontwars", 2, 1.0, 6, 10, args.max_dim),
        ("FW | Untouched Test | 6p FFA vs Buffed +15% Experts", test, "frontwars", 3, 1.15, 6, 10, args.max_dim),
        ("FW | Untouched Test | 6p FFA vs Buffed +20% Experts", test, "frontwars", 3, 1.20, 6, 10, args.max_dim),
        ("FW | Untouched Test | Crowded 24 Nations+18b (Hard)", test, "frontwars", 4, 1.0, 1, 18, args.max_dim),
        ("FW | Locked New4    | Crowded 24 Nations+18b (Hard)", locked, "frontwars", 4, 1.0, 1, 18, args.max_dim),
        ("FW | Untouched Test | Friends(3)+Nations+16b (Hard)", test, "frontwars", 5, 1.0, 3, 16, args.max_dim),
        ("OF | Untouched Test | 4p FFA vs Experts (10b)", test, "openfront", 2, 1.0, 4, 10, args.max_dim),
        ("OF | Untouched Test | 6p FFA vs All 5 Experts (10b)", test, "openfront", 2, 1.0, 6, 10, args.max_dim),
        ("OF | Locked New4    | 6p FFA vs All 5 Experts (10b)", locked, "openfront", 2, 1.0, 6, 10, args.max_dim),
        ("OF | Untouched Test | Crowded 24 Nations+18b (Hard)", test, "openfront", 4, 1.0, 1, 18, args.max_dim),
        ("OF | Untouched Test | Friends(3)+Nations+16b (Hard)", test, "openfront", 5, 1.0, 3, 16, args.max_dim),
        ("FW | Higher-Res 220 | 6p FFA vs All 5 Experts (10b)", test, "frontwars", 2, 1.0, 6, 10, 220),
    ]

    report = {}
    print(f"=== Front-AI Comprehensive Benchmark (start_net={s_net}, fw_net={p_net}, of_net={of_net}) ===")
    for name, maps, rs, tier, buff, nh, nb, mdim in suites:
        active_net = of_net if rs == "openfront" else p_net
        res = front_sim_py.evaluate_rust_agent(
            map_dirs=maps,
            num_games=args.games,
            variant="map16x" if mdim <= 260 else "map4x",
            max_dim=mdim,
            ruleset=rs,
            opponent_tier=tier,
            opponent_buff=buff,
            num_humans=nh,
            num_bots=nb,
            max_ticks=args.max_ticks,
            start_net_path=s_net,
            strategy_net_path=active_net,
            seed=424242,
        )
        report[name] = res
        print(
            f"  {name:54s} | {res['wins']:3d}/{res['games']:3d} "
            f"({res['win_rate']*100:5.1f}%, CI [{res['wilson_lo95']*100:4.1f}%, {res['wilson_hi95']*100:4.1f}%]) "
            f"| pl={res['avg_place']:.2f} | agT={res['avg_agent_ticks']:.0f} "
            f"| SAM={res['avg_sams']:.2f} Silo={res['avg_silos']:.2f} Hyd={res['avg_hydro']:.2f} MIRV={res['avg_mirv']:.2f}",
            flush=True,
        )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Saved report to {args.out_json}")


if __name__ == "__main__":
    main()
