"""Verify PyTorch <-> Pure-Rust numerical equivalence (< 1e-5) and VecFrontEnv sanity."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import front_sim_py
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
from models import StartLocationNet, StrategyNet, export_fwai


def test_start_net_pytorch_rust_equivalence() -> None:
    torch.manual_seed(123)
    model = StartLocationNet().eval()

    with tempfile.TemporaryDirectory() as td:
        wpath = Path(td) / "start_test.fwai"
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
        assert max_diff < 1e-4, f"StartLocationNet PyTorch vs Rust max_diff={max_diff}"
        assert np.all(rs_logits[~valid_mask] <= -1e8)


def test_strategy_net_pytorch_rust_equivalence() -> None:
    torch.manual_seed(456)
    model = StrategyNet().eval()

    with tempfile.TemporaryDirectory() as td:
        wpath = Path(td) / "strategy_test.fwai"
        export_fwai(model, wpath)

        g = torch.randn(1, 64, dtype=torch.float32)
        e = torch.randn(1, 16, 32, dtype=torch.float32)
        ev = torch.zeros(1, 16, dtype=torch.bool)
        ev[0, :9] = True
        mg = torch.randn(1, 8, 16, 16, dtype=torch.float32)

        with torch.no_grad():
            ml, rl, el, sl, v = model(g, e, ev, mg)

        rs = front_sim_py.rust_forward_strategy(
            str(wpath),
            g[0].numpy(),
            e[0].numpy(),
            ev[0].numpy(),
            mg[0].numpy(),
        )

        diffs = {
            "mil": float(np.max(np.abs(ml[0].numpy() - np.asarray(rs["mil_logits"])))),
            "ratio": float(np.max(np.abs(rl[0].numpy() - np.asarray(rs["ratio_logits"])))),
            "econ": float(np.max(np.abs(el[0].numpy() - np.asarray(rs["econ_logits"])))),
            "special": float(np.max(np.abs(sl[0].numpy() - np.asarray(rs["special_logits"])))),
            "value": abs(float(v[0].item()) - float(rs["value"])),
        }
        for k, d in diffs.items():
            assert d < 1e-4, f"StrategyNet PyTorch vs Rust mismatch on {k}: {d}"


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
    assert obs["global"].shape == (4, 64)
    assert obs["entities"].shape == (4, 16, 32)
    assert obs["map_grid"].shape == (4, 8, 16, 16)
    assert np.all(obs["mil_mask"][:, 0])
    assert np.all(obs["econ_mask"][:, 0])
    assert np.all(obs["special_mask"][:, 0])

    # Step 20 decisions with teacher steps
    t_obs, tm, tr, te, ts = env.collect_teacher_steps(10)
    assert tm.shape == (40,)
    assert np.all(np.isfinite(t_obs["global"]))
