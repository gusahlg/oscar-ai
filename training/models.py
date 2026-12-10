"""PyTorch architectures for StartLocationNet and StrategyNet, matching crates/front-ai-core 1:1."""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

FWAI_MAGIC = b"FWAI"
FWAI_VERSION = 1

START_GRID = 32
START_MAP_CH = 9
START_LOCAL_DIM = 16
START_CANDIDATES = 64

GLOBAL_DIM = 72
MAX_ENTITIES = 16
ENTITY_DIM = 32
MAP_CH = 8
MAP_GRID = 16

NUM_MIL_ACTIONS = 52
NUM_RATIO_ACTIONS = 5
NUM_ECON_ACTIONS = 15
NUM_SPECIAL_ACTIONS = 81


class StartLocationNet(nn.Module):
    """Candidate-aware spatial CNN + local high-res scorer for optimal spawn selection."""

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(START_MAP_CH, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 32, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(32, 16, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(16 + START_LOCAL_DIM, 64)
        self.ln1 = nn.LayerNorm(64)
        self.fc2 = nn.Linear(64, 64)
        self.ln2 = nn.LayerNorm(64)
        self.head = nn.Linear(64, 1)

    def forward(
        self,
        map_grid: torch.Tensor,
        cells_x: torch.Tensor,
        cells_y: torch.Tensor,
        locals_feat: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        x1 = F.silu(self.conv1(map_grid))
        x2 = F.silu(self.conv2(x1) + x1)
        emb_map = F.silu(self.conv3(x2))  # [B, 16, 32, 32]

        bsz, k = cells_x.shape
        batch_idx = torch.arange(bsz, device=map_grid.device).unsqueeze(1).expand(bsz, k)
        cell_emb = emb_map[batch_idx, :, cells_y, cells_x]  # [B, K, 16]
        inp = torch.cat([cell_emb, locals_feat], dim=-1)  # [B, K, 32]

        h = F.silu(self.ln1(self.fc1(inp)))
        h = F.silu(self.ln2(self.fc2(h)))
        logits = self.head(h).squeeze(-1)
        logits = logits.masked_fill(~valid, -1e9)
        return logits


class StrategyNet(nn.Module):
    """Dual-stream + Masked Attention + Permutation-Equivariant Entity-Pointer Policy/Value Network."""

    def __init__(self) -> None:
        super().__init__()
        self.g_fc = nn.Linear(GLOBAL_DIM, 128)
        self.g_ln = nn.LayerNorm(128)

        self.m_conv1 = nn.Conv2d(MAP_CH, 24, kernel_size=3, stride=2, padding=1)
        self.m_conv2 = nn.Conv2d(24, 32, kernel_size=3, stride=2, padding=1)
        self.m_fc = nn.Linear(32 * 4 * 4, 128)
        self.m_ln = nn.LayerNorm(128)

        self.e_fc1 = nn.Linear(ENTITY_DIM, 64)
        self.e_ln1 = nn.LayerNorm(64)
        self.e_fc2 = nn.Linear(128, 64)
        self.e_ln2 = nn.LayerNorm(64)
        self.e_attn = nn.Linear(64, 1)

        self.t_fc1 = nn.Linear(128 + 128 + 64, 256)
        self.t_ln1 = nn.LayerNorm(256)
        self.t_fc2 = nn.Linear(256, 256)
        self.t_ln2 = nn.LayerNorm(256)

        # Dedicated nonlinear Critic branch (decoupled from actor trunk!)
        self.v_fc1 = nn.Linear(128 + 128 + 64, 256)
        self.v_ln1 = nn.LayerNorm(256)
        self.v_fc2 = nn.Linear(256, 128)
        self.v_ln2 = nn.LayerNorm(128)
        self.value_head = nn.Linear(128, 1)

        # Permutation-equivariant per-entity action pointer head
        self.h_to_ent = nn.Linear(256, 64)
        self.ent_act_fc = nn.Linear(128, 64)
        self.ent_act_ln = nn.LayerNorm(64)
        self.ent_act_out = nn.Linear(64, 8)

        # Global heads
        self.mil_global_head = nn.Linear(256, 4)
        self.special_noop_head = nn.Linear(256, 1)
        self.ratio_head = nn.Linear(256, NUM_RATIO_ACTIONS)
        self.econ_head = nn.Linear(256, NUM_ECON_ACTIONS)

        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv2d)):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2.0))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        for head in (
            self.ent_act_out,
            self.mil_global_head,
            self.special_noop_head,
            self.ratio_head,
            self.econ_head,
        ):
            nn.init.orthogonal_(head.weight, gain=0.05)
        nn.init.orthogonal_(self.value_head.weight, gain=1.0)

    def forward(
        self,
        global_feat: torch.Tensor,
        entities: torch.Tensor,
        entity_valid: torch.Tensor,
        map_grid: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz = global_feat.shape[0]
        g = F.silu(self.g_ln(self.g_fc(global_feat)))

        m = F.silu(self.m_conv1(map_grid))
        m = F.silu(self.m_conv2(m))
        m = m.reshape(bsz, -1)
        m = F.silu(self.m_ln(self.m_fc(m)))

        e1 = F.silu(self.e_ln1(self.e_fc1(entities)))  # [B, 16, 64]
        valid_f = entity_valid.float().unsqueeze(-1)  # [B, 16, 1]
        e_mean = (e1 * valid_f).sum(dim=1) / valid_f.sum(dim=1).clamp(min=1.0)  # [B, 64]
        e_cat = torch.cat([e1, e_mean.unsqueeze(1).expand_as(e1)], dim=-1)  # [B, 16, 128]
        e = F.silu(self.e_ln2(self.e_fc2(e_cat)))  # [B, 16, 64]
        attn_logits = self.e_attn(e).squeeze(-1)  # [B, 16]
        attn_logits = attn_logits.masked_fill(~entity_valid, -1e9)
        any_valid = entity_valid.any(dim=-1, keepdim=True)
        attn_weights = torch.softmax(attn_logits, dim=-1)
        attn_weights = torch.where(any_valid, attn_weights, torch.zeros_like(attn_weights))
        e_pool = torch.bmm(attn_weights.unsqueeze(1), e).squeeze(1)  # [B, 64]

        enc = torch.cat([g, m, e_pool], dim=-1)
        h = F.silu(self.t_ln1(self.t_fc1(enc)))
        h = F.silu(self.t_ln2(self.t_fc2(h)))

        vh = F.silu(self.v_ln1(self.v_fc1(enc)))
        vh = F.silu(self.v_ln2(self.v_fc2(vh)))
        value = self.value_head(vh).squeeze(-1)

        # Per-entity equivariant scores: [B, 16, 8]
        h_proj = F.silu(self.h_to_ent(h)).unsqueeze(1).expand(bsz, MAX_ENTITIES, 64)
        pair = torch.cat([h_proj, e], dim=-1)  # [B, 16, 128]
        eh = F.silu(self.ent_act_ln(self.ent_act_fc(pair)))
        escores = self.ent_act_out(eh)  # [B, 16, 8]

        mil_g = self.mil_global_head(h)  # [B, 4]: Hold, ExpandTN, Cancel, Counter
        spc_noop = self.special_noop_head(h)  # [B, 1]

        mil_logits = torch.cat(
            [
                mil_g[:, 0:2],
                escores[:, :, 0],
                escores[:, :, 1],
                escores[:, :, 2],
                mil_g[:, 2:4],
            ],
            dim=-1,
        )  # [B, 52]
        special_logits = torch.cat(
            [
                spc_noop,
                escores[:, :, 3],
                escores[:, :, 4],
                escores[:, :, 5],
                escores[:, :, 6],
                escores[:, :, 7],
            ],
            dim=-1,
        )  # [B, 81]

        return (
            mil_logits,
            self.ratio_head(h),
            self.econ_head(h),
            special_logits,
            value,
        )


def masked_categorical(logits: torch.Tensor, mask: torch.Tensor) -> torch.distributions.Categorical:
    masked_logits = logits.masked_fill(~mask, -1e9)
    return torch.distributions.Categorical(logits=masked_logits)


def mil_uses_ratio(mil_action: torch.Tensor) -> torch.Tensor:
    return (mil_action != 0) & (mil_action != 50)


def export_fwai(model: nn.Module, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state: Dict[str, torch.Tensor] = {
        k: v.detach().cpu().contiguous().to(torch.float32)
        for k, v in model.state_dict().items()
    }
    keys = sorted(state.keys())
    with open(path, "wb") as f:
        f.write(FWAI_MAGIC)
        f.write(struct.pack("<II", FWAI_VERSION, len(keys)))
        for k in keys:
            t = state[k]
            kb = k.encode("utf-8")
            f.write(struct.pack("<I", len(kb)))
            f.write(kb)
            f.write(struct.pack("<I", t.ndim))
            for d in t.shape:
                f.write(struct.pack("<I", d))
            f.write(t.numpy().tobytes())


def load_fwai(model: nn.Module, path: str | Path) -> None:
    tensors = _read_fwai_tensors(path)
    model.load_state_dict(tensors, strict=True)


def _read_fwai_tensors(path: str | Path) -> Dict[str, torch.Tensor]:
    tensors: Dict[str, torch.Tensor] = {}
    with open(path, "rb") as f:
        magic = f.read(4)
        assert magic == FWAI_MAGIC, f"Bad magic: {magic!r}"
        ver, num = struct.unpack("<II", f.read(8))
        assert ver == FWAI_VERSION, f"Bad version: {ver}"
        for _ in range(num):
            (nlen,) = struct.unpack("<I", f.read(4))
            name = f.read(nlen).decode("utf-8")
            (ndims,) = struct.unpack("<I", f.read(4))
            shape = struct.unpack(f"<{ndims}I", f.read(4 * ndims))
            total = int(np.prod(shape))
            arr = np.frombuffer(f.read(4 * total), dtype=np.float32).reshape(shape).copy()
            tensors[name] = torch.from_numpy(arr)
    return tensors


def load_fwai_warmstart(
    model: nn.Module, path: str | Path, reset_econ_reserve: bool = False
) -> tuple[int, int]:
    """Load `.fwai` weights with seamless partial-shape transfer (e.g., 64->72 global, 11->15 econ).
    When `reset_econ_reserve=True`, softens pretrained economy logits and re-initializes reserve/SAM/Silo
    rows (8, 9, 11, 12, 13, 14) so PPO immediately explores SAMs, Silos, H-Bombs, and MIRVs on Update 1!
    """
    src = _read_fwai_tensors(path)
    dst = model.state_dict()
    exact_cnt = 0
    partial_cnt = 0
    with torch.no_grad():
        for k, d_t in dst.items():
            if k not in src:
                continue
            s_t = src[k].to(device=d_t.device, dtype=d_t.dtype)
            if s_t.shape == d_t.shape:
                d_t.copy_(s_t)
                exact_cnt += 1
            elif s_t.ndim == d_t.ndim:
                # Copy overlapping leading slices; keep new feature cols / new action rows zeroed!
                d_t.zero_()
                slices = tuple(slice(0, min(a, b)) for a, b in zip(s_t.shape, d_t.shape))
                d_t[slices].copy_(s_t[slices])
                partial_cnt += 1
        if reset_econ_reserve and "econ_head.weight" in dst and "econ_head.bias" in dst:
            w = dst["econ_head.weight"]
            b = dst["econ_head.bias"]
            # Soften sharp City-only logit dominance so reserve actions get immediate exploration!
            w.mul_(0.55)
            b.mul_(0.55)
            for row in (8, 9, 11, 12, 13, 14):
                if row < w.shape[0]:
                    nn.init.normal_(w[row], mean=0.0, std=0.04)
                    b[row].fill_(-1.5 if row == 14 else 0.0)
    model.load_state_dict(dst, strict=True)
    return exact_cnt, partial_cnt
