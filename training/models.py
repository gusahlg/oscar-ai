"""PyTorch architectures for StartLocationNet (v5 & v6) and StrategyNet (v5 & v6), matching crates/front-ai-core 1:1."""

from __future__ import annotations

import math
import struct
from pathlib import Path
from typing import Dict, Optional, Tuple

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

# v6 feature dimensions (leading slices 0..72, 0..32, 0..8 are bit-for-bit identical to v5!)
GLOBAL_DIM = 80
V5_GLOBAL_DIM = 72
MAX_ENTITIES = 16
ENTITY_DIM = 38
V5_ENTITY_DIM = 32
MAP_CH = 10
V5_MAP_CH = 8
MAP_GRID = 16

NUM_MIL_ACTIONS = 52
NUM_RATIO_ACTIONS = 5
NUM_ECON_ACTIONS = 15
NUM_SPECIAL_ACTIONS = 81
RATIO_BUCKETS = (0.10, 0.20, 0.32, 0.48, 0.70)


def mil_action_kind_tensor(mil_action: torch.Tensor) -> torch.Tensor:
    """Map mil_action in 0..52 -> kind in 0..7: 0=Hold, 1=ExpandTN, 2=Attack, 3=Encircle, 4=Boat, 5=Cancel, 6=Counter."""
    kind = torch.zeros_like(mil_action)
    kind = torch.where(mil_action == 1, torch.full_like(kind, 1), kind)
    kind = torch.where((mil_action >= 2) & (mil_action <= 17), torch.full_like(kind, 2), kind)
    kind = torch.where((mil_action >= 18) & (mil_action <= 33), torch.full_like(kind, 3), kind)
    kind = torch.where((mil_action >= 34) & (mil_action <= 49), torch.full_like(kind, 4), kind)
    kind = torch.where(mil_action == 50, torch.full_like(kind, 5), kind)
    kind = torch.where(mil_action >= 51, torch.full_like(kind, 6), kind)
    return kind


def compute_ratio_mask_batch(
    mil_action: torch.Tensor,
    troops: torch.Tensor,
    tn_needs_boat: torch.Tensor,
) -> torch.Tensor:
    """Exact conditional ratio legality `[B, 5]` matching Rust `ratio_mask_for_mil`."""
    device = mil_action.device
    buckets = torch.tensor(RATIO_BUCKETS, device=device, dtype=torch.float32).unsqueeze(0)  # [1, 5]
    is_boat = ((mil_action >= 34) & (mil_action <= 49)) | ((mil_action == 1) & tn_needs_boat)
    min_send = torch.where(is_boat, torch.full_like(troops, 300.0), torch.full_like(troops, 100.0))
    mask = (troops.unsqueeze(-1) * buckets) >= min_send.unsqueeze(-1)
    # No-ratio actions (Hold=0, Cancel=50) keep all True
    no_ratio = (mil_action == 0) | (mil_action == 50)
    mask = torch.where(no_ratio.unsqueeze(-1), torch.ones_like(mask), mask)
    # Fallback to largest bucket if all False
    none_ok = ~mask.any(dim=-1)
    if none_ok.any():
        mask = mask.clone()
        mask[none_ok, -1] = True
    return mask


class StartLocationNet(nn.Module):
    """Legacy v5 Candidate-aware spatial CNN + local high-res scorer (23K params)."""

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


class StartLocationNetV6(nn.Module):
    """Multiscale Dilated StartLocationNet v6 (~187K params, 33x33 full-map receptive field + global context!)."""

    def __init__(self) -> None:
        super().__init__()
        self.ms_conv1 = nn.Conv2d(START_MAP_CH, 32, kernel_size=3, stride=1, padding=1)
        self.ms_conv2 = nn.Conv2d(32, 48, kernel_size=3, stride=2, padding=1)
        self.ms_conv3 = nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=1)
        self.ms_res1 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, dilation=1)
        self.ms_res2 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=2, dilation=2)
        self.fc1 = nn.Linear(32 + 48 + 64 + 64 + START_LOCAL_DIM, 192)
        self.ln1 = nn.LayerNorm(192)
        self.fc2 = nn.Linear(192, 128)
        self.ln2 = nn.LayerNorm(128)
        self.head = nn.Linear(128, 1)

        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv2d)):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2.0))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.head.weight, gain=0.1)

    def forward(
        self,
        map_grid: torch.Tensor,
        cells_x: torch.Tensor,
        cells_y: torch.Tensor,
        locals_feat: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        f1 = F.silu(self.ms_conv1(map_grid))  # [B, 32, 32, 32]
        f2 = F.silu(self.ms_conv2(f1))  # [B, 48, 16, 16]
        f3 = F.silu(self.ms_conv3(f2))  # [B, 64, 8, 8]
        r1 = F.silu(self.ms_res1(f3))
        f3_res = F.silu(self.ms_res2(r1) + f3)  # [B, 64, 8, 8]

        bsz, k = cells_x.shape
        batch_idx = torch.arange(bsz, device=map_grid.device).unsqueeze(1).expand(bsz, k)
        cx2 = (cells_x // 2).clamp(0, f2.shape[3] - 1)
        cy2 = (cells_y // 2).clamp(0, f2.shape[2] - 1)
        cx3 = (cells_x // 4).clamp(0, f3_res.shape[3] - 1)
        cy3 = (cells_y // 4).clamp(0, f3_res.shape[2] - 1)

        c1 = f1[batch_idx, :, cells_y, cells_x]  # [B, K, 32]
        c2 = f2[batch_idx, :, cy2, cx2]  # [B, K, 48]
        c3 = f3_res[batch_idx, :, cy3, cx3]  # [B, K, 64]
        g_avg = f3_res.mean(dim=(2, 3)).unsqueeze(1).expand(bsz, k, 64)  # [B, K, 64]

        inp = torch.cat([c1, c2, c3, g_avg, locals_feat], dim=-1)  # [B, K, 224]
        h = F.dropout(F.silu(self.ln1(self.fc1(inp))), p=0.22, training=self.training)
        h = F.dropout(F.silu(self.ln2(self.fc2(h))), p=0.15, training=self.training)
        logits = self.head(h).squeeze(-1)
        logits = logits.masked_fill(~valid, -1e9)
        return logits


class MultiHeadAttn(nn.Module):
    """Exact PyTorch Multi-Head Attention matching Rust `MultiHeadAttnLayer` bit-for-bit."""

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(
        self,
        q_in: torch.Tensor,
        kv_in: torch.Tensor,
        q_valid: Optional[torch.Tensor] = None,
        kv_valid: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, n_q, d = q_in.shape
        n_kv = kv_in.shape[1]
        q = self.q_proj(q_in).view(bsz, n_q, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(kv_in).view(bsz, n_kv, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(kv_in).view(bsz, n_kv, self.n_heads, self.d_head).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(self.d_head))
        if kv_valid is not None:
            scores = scores.masked_fill(~kv_valid[:, None, None, :], -1e9)
            any_kv = kv_valid.any(dim=-1, keepdim=True)[:, :, None, None]
            attn = torch.softmax(scores, dim=-1)
            attn = torch.where(any_kv, attn, torch.zeros_like(attn))
        else:
            attn = torch.softmax(scores, dim=-1)

        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, n_q, d)
        out = self.out_proj(ctx)
        if q_valid is not None:
            out = out * q_valid.float().unsqueeze(-1)
        return out


class StrategyNet(nn.Module):
    """Legacy v5 StrategyNet (391K params) — accepts v5 (72/32/8) OR v6 (80/38/10) tensors by slicing cleanly!"""

    def __init__(self) -> None:
        super().__init__()
        self.g_fc = nn.Linear(V5_GLOBAL_DIM, 128)
        self.g_ln = nn.LayerNorm(128)

        self.m_conv1 = nn.Conv2d(V5_MAP_CH, 24, kernel_size=3, stride=2, padding=1)
        self.m_conv2 = nn.Conv2d(24, 32, kernel_size=3, stride=2, padding=1)
        self.m_fc = nn.Linear(32 * 4 * 4, 128)
        self.m_ln = nn.LayerNorm(128)

        self.e_fc1 = nn.Linear(V5_ENTITY_DIM, 64)
        self.e_ln1 = nn.LayerNorm(64)
        self.e_fc2 = nn.Linear(128, 64)
        self.e_ln2 = nn.LayerNorm(64)
        self.e_attn = nn.Linear(64, 1)

        self.t_fc1 = nn.Linear(128 + 128 + 64, 256)
        self.t_ln1 = nn.LayerNorm(256)
        self.t_fc2 = nn.Linear(256, 256)
        self.t_ln2 = nn.LayerNorm(256)

        self.v_fc1 = nn.Linear(128 + 128 + 64, 256)
        self.v_ln1 = nn.LayerNorm(256)
        self.v_fc2 = nn.Linear(256, 128)
        self.v_ln2 = nn.LayerNorm(128)
        self.value_head = nn.Linear(128, 1)

        self.h_to_ent = nn.Linear(256, 64)
        self.ent_act_fc = nn.Linear(128, 64)
        self.ent_act_ln = nn.LayerNorm(64)
        self.ent_act_out = nn.Linear(64, 8)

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
        mil_action: Optional[torch.Tensor] = None,
        detach_critic_enc: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz = global_feat.shape[0]
        g = F.silu(self.g_ln(self.g_fc(global_feat[:, :V5_GLOBAL_DIM])))

        m = F.silu(self.m_conv1(map_grid[:, :V5_MAP_CH]))
        m = F.silu(self.m_conv2(m))
        m = m.reshape(bsz, -1)
        m = F.silu(self.m_ln(self.m_fc(m)))

        e1 = F.silu(self.e_ln1(self.e_fc1(entities[:, :, :V5_ENTITY_DIM])))
        valid_f = entity_valid.float().unsqueeze(-1)
        e_mean = (e1 * valid_f).sum(dim=1) / valid_f.sum(dim=1).clamp(min=1.0)
        e_cat = torch.cat([e1, e_mean.unsqueeze(1).expand_as(e1)], dim=-1)
        e = F.silu(self.e_ln2(self.e_fc2(e_cat)))
        attn_logits = self.e_attn(e).squeeze(-1).masked_fill(~entity_valid, -1e9)
        any_valid = entity_valid.any(dim=-1, keepdim=True)
        attn_weights = torch.where(any_valid, torch.softmax(attn_logits, dim=-1), torch.zeros_like(attn_logits))
        e_pool = torch.bmm(attn_weights.unsqueeze(1), e).squeeze(1)

        enc = torch.cat([g, m, e_pool], dim=-1)
        h = F.silu(self.t_ln1(self.t_fc1(enc)))
        h = F.silu(self.t_ln2(self.t_fc2(h)))

        venc = enc.detach() if detach_critic_enc else enc
        vh = F.silu(self.v_ln1(self.v_fc1(venc)))
        vh = F.silu(self.v_ln2(self.v_fc2(vh)))
        value = self.value_head(vh).squeeze(-1)

        h_proj = F.silu(self.h_to_ent(h)).unsqueeze(1).expand(bsz, MAX_ENTITIES, 64)
        eh = F.silu(self.ent_act_ln(self.ent_act_fc(torch.cat([h_proj, e], dim=-1))))
        escores = self.ent_act_out(eh)

        mil_g = self.mil_global_head(h)
        spc_noop = self.special_noop_head(h)

        mil_logits = torch.cat(
            [mil_g[:, 0:2], escores[:, :, 0], escores[:, :, 1], escores[:, :, 2], mil_g[:, 2:4]],
            dim=-1,
        )
        special_logits = torch.cat(
            [spc_noop, escores[:, :, 3], escores[:, :, 4], escores[:, :, 5], escores[:, :, 6], escores[:, :, 7]],
            dim=-1,
        )
        return mil_logits, self.ratio_head(h), self.econ_head(h), special_logits, value


class StrategyNetV6(nn.Module):
    """StrategyNet v6 ('Big Brain', ~2.35M params) matching Rust `StrategyNetV6` 1:1!

    Global ResMLP + Spatial Map ResNet + 2-Layer Entity Self-Attention Transformer +
    Spatial-to-Entity Cross-Attention + 2-Head Attention Pool + Decoupled Residual Actor/Critic Trunks +
    Entity-Pointer Head + Action-Conditioned Ratio Head π(r | o, m)!
    """

    def __init__(self) -> None:
        super().__init__()
        # Global ResMLP: 80 -> 160 -> 160
        self.g_fc1 = nn.Linear(GLOBAL_DIM, 160)
        self.g_ln1 = nn.LayerNorm(160)
        self.g_fc2 = nn.Linear(160, 160)
        self.g_ln2 = nn.LayerNorm(160)

        # Spatial Map ResNet: [10, 16, 16] -> [32, 8, 8] -> [64, 4, 4] + ResBlock(64)
        self.m_conv1 = nn.Conv2d(MAP_CH, 32, kernel_size=3, stride=2, padding=1)
        self.m_conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)
        self.m_res1 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1)
        self.m_res2 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1)
        self.m_fc = nn.Linear(64 * 4 * 4, 192)
        self.m_ln = nn.LayerNorm(192)
        self.m_tok_proj = nn.Linear(64 + 4, 128)
        self.m_tok_ln = nn.LayerNorm(128)

        # Fixed 2D spatial coordinates for 4x4 = 16 map tokens (non-parameter buffer)
        coords = []
        for ry in range(4):
            ry_n = (ry + 0.5) / 4.0
            sy = math.sin(math.pi * ry_n)
            for rx in range(4):
                rx_n = (rx + 0.5) / 4.0
                sx = math.sin(math.pi * rx_n)
                coords.append([rx_n, ry_n, sx, sy])
        self.register_buffer("_sp_coords", torch.tensor(coords, dtype=torch.float32), persistent=False)

        # Entity Relational Transformer (16 x 38 -> 16 x 128)
        self.e_in = nn.Linear(ENTITY_DIM, 128)
        self.e_in_ln = nn.LayerNorm(128)

        self.e_tf0_ln1 = nn.LayerNorm(128)
        self.e_tf0_attn = MultiHeadAttn(128, 4)
        self.e_tf0_ln2 = nn.LayerNorm(128)
        self.e_tf0_ff1 = nn.Linear(128, 256)
        self.e_tf0_ff2 = nn.Linear(256, 128)

        self.e_tf1_ln1 = nn.LayerNorm(128)
        self.e_tf1_attn = MultiHeadAttn(128, 4)
        self.e_tf1_ln2 = nn.LayerNorm(128)
        self.e_tf1_ff1 = nn.Linear(128, 256)
        self.e_tf1_ff2 = nn.Linear(256, 128)

        # Spatial-to-Entity Cross-Attention Block
        self.e_x_qln = nn.LayerNorm(128)
        self.e_x_kvln = nn.LayerNorm(128)
        self.e_x_attn = MultiHeadAttn(128, 4)
        self.e_x_ln2 = nn.LayerNorm(128)
        self.e_x_ff1 = nn.Linear(128, 256)
        self.e_x_ff2 = nn.Linear(256, 128)

        self.e_out_ln = nn.LayerNorm(128)
        self.e_pool_attn = nn.Linear(128, 2)
        self.e_pool_proj = nn.Linear(256, 160)
        self.e_pool_ln = nn.LayerNorm(160)

        # Decoupled Residual Actor Trunk: 512 -> 384 + Pre-LN ResFFN(384->768->384)
        self.t_fc1 = nn.Linear(160 + 192 + 160, 384)
        self.t_ln1 = nn.LayerNorm(384)
        self.t_res_ln = nn.LayerNorm(384)
        self.t_res_fc1 = nn.Linear(384, 768)
        self.t_res_fc2 = nn.Linear(768, 384)
        self.t_out_ln = nn.LayerNorm(384)

        # Decoupled Residual Critic Trunk: 512 -> 512 + Pre-LN ResFFN(512->512->512) -> 256 -> 1
        self.v_fc1 = nn.Linear(160 + 192 + 160, 512)
        self.v_ln1 = nn.LayerNorm(512)
        self.v_res_ln = nn.LayerNorm(512)
        self.v_res_fc1 = nn.Linear(512, 512)
        self.v_res_fc2 = nn.Linear(512, 512)
        self.v_fc2 = nn.Linear(512, 256)
        self.v_ln2 = nn.LayerNorm(256)
        self.value_head = nn.Linear(256, 1)

        # Entity-Pointer Head
        self.h_to_ent = nn.Linear(384, 128)
        self.ent_act_fc = nn.Linear(256, 128)
        self.ent_act_ln = nn.LayerNorm(128)
        self.ent_act_out = nn.Linear(128, 8)

        # Global Heads
        self.mil_global_head = nn.Linear(384, 4)
        self.special_noop_head = nn.Linear(384, 1)
        self.econ_head = nn.Linear(384, NUM_ECON_ACTIONS)

        # Action-Conditioned Ratio Head: [actor(384), chosen_ent(128), kind_emb(16)] = 528 -> 128 -> 5
        self.mil_kind_emb = nn.Embedding(7, 16)
        self.ratio_fc1 = nn.Linear(384 + 128 + 16, 128)
        self.ratio_ln1 = nn.LayerNorm(128)
        self.ratio_out = nn.Linear(128, NUM_RATIO_ACTIONS)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv2d)):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2.0))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.1)
        # Scale residual output projections down for ultra-stable deep RL training!
        for res_out in (
            self.g_fc2,
            self.e_tf0_attn.out_proj,
            self.e_tf0_ff2,
            self.e_tf1_attn.out_proj,
            self.e_tf1_ff2,
            self.e_x_attn.out_proj,
            self.e_x_ff2,
            self.t_res_fc2,
            self.v_res_fc2,
        ):
            nn.init.orthogonal_(res_out.weight, gain=0.35)
        for head in (
            self.ent_act_out,
            self.mil_global_head,
            self.special_noop_head,
            self.ratio_out,
            self.econ_head,
        ):
            nn.init.orthogonal_(head.weight, gain=0.05)
        nn.init.orthogonal_(self.value_head.weight, gain=1.0)

    def encode_backbone(
        self,
        global_feat: torch.Tensor,
        entities: torch.Tensor,
        entity_valid: torch.Tensor,
        map_grid: torch.Tensor,
        detach_critic_enc: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz = global_feat.shape[0]
        vf = entity_valid.float().unsqueeze(-1)  # [B, 16, 1]

        # 1. Global ResMLP
        g1 = F.silu(self.g_ln1(self.g_fc1(global_feat)))
        g = g1 + F.silu(self.g_ln2(self.g_fc2(g1)))

        # 2. Spatial Map ResNet + 16 spatial tokens
        m1 = F.silu(self.m_conv1(map_grid))
        m2 = F.silu(self.m_conv2(m1))
        r1 = F.silu(self.m_res1(m2))
        m_feat = F.silu(self.m_res2(r1) + m2)  # [B, 64, 4, 4]

        m_vec = F.silu(self.m_ln(self.m_fc(m_feat.reshape(bsz, -1))))  # [B, 192]

        # [B, 16, 64] + fixed 2D coords [B, 16, 4] -> [B, 16, 128]
        m_flat = m_feat.flatten(2).transpose(1, 2)  # [B, 16, 64]
        coords = self._sp_coords.unsqueeze(0).expand(bsz, -1, -1)
        m_toks = F.silu(self.m_tok_ln(self.m_tok_proj(torch.cat([m_flat, coords], dim=-1))))

        # 3. Entity Relational Transformer + Spatial Cross-Attention
        e = F.silu(self.e_in_ln(self.e_in(entities))) * vf

        # Block 0
        e = (e + self.e_tf0_attn(self.e_tf0_ln1(e), self.e_tf0_ln1(e), entity_valid, entity_valid)) * vf
        e = (e + self.e_tf0_ff2(F.silu(self.e_tf0_ff1(self.e_tf0_ln2(e))))) * vf

        # Block 1
        e = (e + self.e_tf1_attn(self.e_tf1_ln1(e), self.e_tf1_ln1(e), entity_valid, entity_valid)) * vf
        e = (e + self.e_tf1_ff2(F.silu(self.e_tf1_ff1(self.e_tf1_ln2(e))))) * vf

        # Cross-Attention to Spatial Map Tokens
        e = (e + self.e_x_attn(self.e_x_qln(e), self.e_x_kvln(m_toks), entity_valid, None)) * vf
        e = (e + self.e_x_ff2(F.silu(self.e_x_ff1(self.e_x_ln2(e))))) * vf

        e = self.e_out_ln(e) * vf

        # 2-Head Attention Pool -> [B, 160]
        p_logits = self.e_pool_attn(e).masked_fill(~entity_valid.unsqueeze(-1), -1e9)  # [B, 16, 2]
        any_v = entity_valid.any(dim=-1, keepdim=True).unsqueeze(-1)  # [B, 1, 1]
        p_w = torch.where(any_v, torch.softmax(p_logits, dim=1), torch.zeros_like(p_logits))
        p0 = torch.bmm(p_w[:, :, 0].unsqueeze(1), e).squeeze(1)
        p1 = torch.bmm(p_w[:, :, 1].unsqueeze(1), e).squeeze(1)
        e_pool = F.silu(self.e_pool_ln(self.e_pool_proj(torch.cat([p0, p1], dim=-1))))

        # 4. Shared enc [B, 512] -> Decoupled Residual Actor & Critic Trunks
        enc = torch.cat([g, m_vec, e_pool], dim=-1)

        ah = F.silu(self.t_ln1(self.t_fc1(enc)))
        ah = ah + self.t_res_fc2(F.silu(self.t_res_fc1(self.t_res_ln(ah))))
        actor_h = F.silu(self.t_out_ln(ah))

        venc = enc.detach() if detach_critic_enc else enc
        vh = F.silu(self.v_ln1(self.v_fc1(venc)))
        vh = vh + self.v_res_fc2(F.silu(self.v_res_fc1(self.v_res_ln(vh))))
        vh2 = F.silu(self.v_ln2(self.v_fc2(vh)))
        value = self.value_head(vh2).squeeze(-1)

        # 5. Global & Entity-Pointer Heads
        h_proj = F.silu(self.h_to_ent(actor_h)).unsqueeze(1).expand(bsz, MAX_ENTITIES, 128)
        eh = F.silu(self.ent_act_ln(self.ent_act_fc(torch.cat([h_proj, e], dim=-1))))
        escores = self.ent_act_out(eh)  # [B, 16, 8]

        mil_g = self.mil_global_head(actor_h)
        spc_noop = self.special_noop_head(actor_h)
        econ_logits = self.econ_head(actor_h)

        mil_logits = torch.cat(
            [mil_g[:, 0:2], escores[:, :, 0], escores[:, :, 1], escores[:, :, 2], mil_g[:, 2:4]],
            dim=-1,
        )
        special_logits = torch.cat(
            [spc_noop, escores[:, :, 3], escores[:, :, 4], escores[:, :, 5], escores[:, :, 6], escores[:, :, 7]],
            dim=-1,
        )
        return actor_h, e, mil_logits, econ_logits, special_logits, value

    def ratio_logits_for(
        self,
        actor_h: torch.Tensor,
        ent_embs: torch.Tensor,
        entity_valid: torch.Tensor,
        mil_action: torch.Tensor,
    ) -> torch.Tensor:
        """Exact Action-Conditioned Ratio Head `π(r | o, mil_action)`."""
        bsz = actor_h.shape[0]
        is_ent_act = (mil_action >= 2) & (mil_action < 2 + MAX_ENTITIES * 3)
        slot = ((mil_action - 2).clamp(min=0) % MAX_ENTITIES).long()
        b_idx = torch.arange(bsz, device=actor_h.device)
        chosen_ent = ent_embs[b_idx, slot]
        slot_ok = is_ent_act & entity_valid[b_idx, slot]
        chosen_ent = chosen_ent * slot_ok.float().unsqueeze(-1)
        kind_emb = self.mil_kind_emb(mil_action_kind_tensor(mil_action))
        r_in = torch.cat([actor_h, chosen_ent, kind_emb], dim=-1)
        rh = F.silu(self.ratio_ln1(self.ratio_fc1(r_in)))
        return self.ratio_out(rh)

    def forward(
        self,
        global_feat: torch.Tensor,
        entities: torch.Tensor,
        entity_valid: torch.Tensor,
        map_grid: torch.Tensor,
        mil_action: Optional[torch.Tensor] = None,
        mil_mask: Optional[torch.Tensor] = None,
        detach_critic_enc: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        actor_h, ent_embs, mil_logits, econ_logits, special_logits, value = self.encode_backbone(
            global_feat, entities, entity_valid, map_grid, detach_critic_enc=detach_critic_enc
        )
        if mil_action is None:
            if mil_mask is not None:
                mil_action = mil_logits.masked_fill(~mil_mask, -1e9).argmax(dim=-1)
            else:
                mil_action = mil_logits.argmax(dim=-1)
        ratio_logits = self.ratio_logits_for(actor_h, ent_embs, entity_valid, mil_action)
        return mil_logits, ratio_logits, econ_logits, special_logits, value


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


def load_fwai(model: nn.Module, path: str | Path) -> None:
    tensors = _read_fwai_tensors(path)
    model.load_state_dict(tensors, strict=True)


def load_strategy_model(path: str | Path, device: torch.device | str = "cpu") -> nn.Module:
    """Auto-detect v5 vs v6 StrategyNet from `.fwai` file and load cleanly."""
    tensors = _read_fwai_tensors(path)
    model: nn.Module = StrategyNetV6() if "e_tf0_attn.q_proj.weight" in tensors else StrategyNet()
    model.load_state_dict(tensors, strict=True)
    return model.to(device)


def load_start_model(path: str | Path, device: torch.device | str = "cpu") -> nn.Module:
    """Auto-detect v5 vs v6 StartLocationNet from `.fwai` file and load cleanly."""
    tensors = _read_fwai_tensors(path)
    model: nn.Module = StartLocationNetV6() if "ms_conv2.weight" in tensors else StartLocationNet()
    model.load_state_dict(tensors, strict=True)
    return model.to(device)


def load_fwai_warmstart(
    model: nn.Module, path: str | Path, reset_econ_reserve: bool = False
) -> tuple[int, int]:
    """Load `.fwai` weights with seamless partial-shape transfer (for same-arch upgrades)."""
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
                d_t.zero_()
                slices = tuple(slice(0, min(a, b)) for a, b in zip(s_t.shape, d_t.shape))
                d_t[slices].copy_(s_t[slices])
                partial_cnt += 1
        if reset_econ_reserve and "econ_head.weight" in dst and "econ_head.bias" in dst:
            w = dst["econ_head.weight"]
            b = dst["econ_head.bias"]
            w.mul_(0.55)
            b.mul_(0.55)
            for row in (8, 9, 11, 12, 13, 14):
                if row < w.shape[0]:
                    nn.init.normal_(w[row], mean=0.0, std=0.04)
                    b[row].fill_(-1.5 if row == 14 else 0.0)
    model.load_state_dict(dst, strict=True)
    return exact_cnt, partial_cnt
