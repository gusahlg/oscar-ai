"""Verify PyTorch <-> Pure-Rust numerical equivalence (< 1e-4) for BOTH v5 and v6 architectures, actor-only greedy parity, and VecFrontEnv sanity."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import front_sim_py
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
from models import (
    ENTITY_DIM,
    GLOBAL_DIM,
    MAP_CH,
    NUM_ECON_ACTIONS,
    StartLocationNet,
    StartLocationNetV6,
    StrategyNet,
    StrategyNetV6,
    StrategyNetV7,
    export_fwai,
)


def _check_start_net_equiv(model: torch.nn.Module, name: str) -> None:
    model.eval()
    with tempfile.TemporaryDirectory() as td:
        wpath = Path(td) / f"{name}.fwai"
        export_fwai(model, wpath)

        map_grid = torch.randn(1, 9, 32, 32, dtype=torch.float32)
        cells_x = torch.randint(0, 32, (1, 64), dtype=torch.int64)
        cells_y = torch.randint(0, 32, (1, 64), dtype=torch.int64)
        locals_f = torch.randn(1, 64, 16, dtype=torch.float32)
        valid = torch.zeros(1, 64, dtype=torch.bool)
        valid[0, :40] = True

        with torch.no_grad():
            pt_logits = model(map_grid, cells_x, cells_y, locals_f, valid)[0].numpy()

        rs_logits = np.asarray(
            front_sim_py.rust_forward_start(
                str(wpath),
                map_grid[0].numpy(),
                cells_x[0].numpy(),
                cells_y[0].numpy(),
                locals_f[0].numpy(),
                valid[0].numpy(),
            )
        )

        valid_mask = valid[0].numpy()
        max_diff = float(np.max(np.abs(pt_logits[valid_mask] - rs_logits[valid_mask])))
        assert max_diff < 1e-4, f"{name} PyTorch vs Rust max_diff={max_diff}"
        assert np.all(rs_logits[~valid_mask] <= -1e8)


def test_start_net_v5_and_v6_pytorch_rust_equivalence() -> None:
    torch.manual_seed(123)
    _check_start_net_equiv(StartLocationNet(), "start_v5")
    torch.manual_seed(124)
    _check_start_net_equiv(StartLocationNetV6(), "start_v6")


def _check_strategy_net_equiv(
    model: torch.nn.Module,
    name: str,
    quantize_q8: bool = False,
    actor_only: bool = False,
) -> None:
    model.eval()
    with tempfile.TemporaryDirectory() as td:
        wpath = Path(td) / f"{name}.fwai"
        export_fwai(model, wpath, quantize_q8=quantize_q8, actor_only=actor_only)

        g = torch.randn(1, GLOBAL_DIM, dtype=torch.float32)
        e = torch.randn(1, 16, ENTITY_DIM, dtype=torch.float32)
        ev = torch.zeros(1, 16, dtype=torch.bool)
        ev[0, :9] = True
        mg = torch.randn(1, MAP_CH, 16, 16, dtype=torch.float32)

        mil_m = np.ones(52, dtype=bool)
        spc_m = np.ones(81, dtype=bool)
        for k in range(16):
            if not bool(ev[0, k]):
                mil_m[2 + k] = False
                mil_m[2 + 16 + k] = False
                mil_m[2 + 32 + k] = False
                spc_m[1 + k] = False
                spc_m[1 + 16 + k] = False
                spc_m[1 + 32 + k] = False
                spc_m[1 + 48 + k] = False
                spc_m[1 + 64 + k] = False

        with torch.no_grad():
            if isinstance(model, (StrategyNetV6, StrategyNetV7)):
                ml, rl, el, sl, v = model(
                    g, e, ev, mg, mil_mask=torch.from_numpy(mil_m).unsqueeze(0)
                )
            else:
                ml, rl, el, sl, v = model(g, e, ev, mg)

        rs = front_sim_py.rust_forward_strategy(
            str(wpath),
            g[0].numpy(),
            e[0].numpy(),
            ev[0].numpy(),
            mg[0].numpy(),
        )

        # Compare only legal/valid logits (invalid entity slots are -inf in Rust v6/v7!)
        tol = 3e-2 if quantize_q8 else 1e-4
        diffs = {
            "mil": float(np.max(np.abs(ml[0].numpy()[mil_m] - np.asarray(rs["mil_logits"])[mil_m]))),
            "ratio": float(np.max(np.abs(rl[0].numpy() - np.asarray(rs["ratio_logits"])))),
            "econ": float(np.max(np.abs(el[0].numpy() - np.asarray(rs["econ_logits"])))),
            "special": float(np.max(np.abs(sl[0].numpy()[spc_m] - np.asarray(rs["special_logits"])[spc_m]))),
        }
        if not actor_only:
            diffs["value"] = abs(float(v[0].item()) - float(rs["value"]))
        for k, d in diffs.items():
            assert d < tol, f"{name} PyTorch vs Rust mismatch on {k}: {d} (tol={tol})"

        if not quantize_q8:
            assert int(rs["greedy_mil"]) == int(np.where(mil_m, ml[0].numpy(), -1e9).argmax())
            assert int(rs["greedy_ratio"]) == int(rl[0].numpy().argmax())
            assert int(rs["greedy_econ"]) == int(el[0].numpy().argmax())
            assert int(rs["greedy_special"]) == int(np.where(spc_m, sl[0].numpy(), -1e9).argmax())

        if isinstance(model, (StrategyNetV6, StrategyNetV7)):
            lat = front_sim_py.bench_strategy_latency_ms(str(wpath), 20)
            if isinstance(model, StrategyNetV7):
                assert lat["is_v7"] is True
            else:
                assert lat["is_v6"] is True
            print(f"\n[{name} Rust CPU latency] p50={lat['p50_ms']:.2f}ms p95={lat['p95_ms']:.2f}ms")


def test_strategy_net_v5_v6_v7_pytorch_rust_equivalence() -> None:
    torch.manual_seed(456)
    _check_strategy_net_equiv(StrategyNet(), "strategy_v5")
    torch.manual_seed(457)
    _check_strategy_net_equiv(StrategyNetV6(), "strategy_v6")
    torch.manual_seed(458)
    m7m = StrategyNetV7("v7m")
    _check_strategy_net_equiv(m7m, "strategy_v7m_f32", quantize_q8=False, actor_only=False)
    _check_strategy_net_equiv(m7m, "strategy_v7m_q8_actor", quantize_q8=True, actor_only=True)
    torch.manual_seed(459)
    m7t = StrategyNetV7("v7t")
    _check_strategy_net_equiv(m7t, "strategy_v7t_q8_actor", quantize_q8=True, actor_only=True)


def test_vec_env_and_masks() -> None:
    env = front_sim_py.VecFrontEnv(
        num_envs=4,
        map_dirs=["vendor/OpenFrontIO/resources/maps/pangaea"],
        variant="map16x",
        max_dim=100,
        include_proc=1,
        ruleset="frontwars",
        curriculum_tier=2,
        num_humans=4,
        num_bots=6,
        max_ticks=400,
        seed=7,
    )
    obs = env.reset()
    assert obs["global"].shape == (4, GLOBAL_DIM)
    assert obs["entities"].shape == (4, 16, ENTITY_DIM)
    assert obs["map_grid"].shape == (4, MAP_CH, 16, 16)
    assert obs["econ_mask"].shape == (4, NUM_ECON_ACTIONS)
    assert obs["troops"].shape == (4,)
    assert obs["tn_needs_boat"].shape == (4,)
    assert np.all(obs["mil_mask"].any(axis=-1))
    assert np.all(obs["econ_mask"].any(axis=-1))
    assert np.all(obs["special_mask"].any(axis=-1))

    t_obs, tm, tr, te, ts = env.collect_teacher_steps(10)
    assert tm.shape == (40,)
    assert np.all(np.isfinite(t_obs["global"]))
    stats = env.pop_episode_stats()
    assert "sams_built" in stats and "factories_built" in stats and "punisher_eps" in stats

    # Verify persistent EvalVecEnv (GPU-batched evaluation harness)
    ev_env = front_sim_py.EvalVecEnv(
        map_dirs=["vendor/OpenFrontIO/resources/maps/pangaea"],
        variant="map16x",
        max_dim=100,
        ruleset="frontwars",
        seed=123,
    )
    e_obs, n_act = ev_env.start_suite(
        num_games=4,
        opponent_tier=6,
        opponent_buff=1.0,
        num_humans=3,
        num_bots=6,
        max_ticks=80,
        decision_ticks=4,
        seed=123,
    )
    assert n_act == 4
    while n_act > 0:
        z = np.zeros(n_act, dtype=np.int64)
        e_obs, n_act = ev_env.step_suite(z, z, z, z)
    metrics = ev_env.get_metrics()
    assert metrics["games"] == 4
    assert "avg_factories" in metrics and "avg_atoms" in metrics
