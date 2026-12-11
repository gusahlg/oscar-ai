use crate::features::*;
use crate::weights::{
    silu_inplace, softmax_masked, Conv2dLayer, EmbeddingLayer, LayerNormLayer, LinearLayer,
    MultiHeadAttnLayer, WeightStore,
};
use anyhow::Result;
use rand::Rng;
use std::path::Path;

#[derive(Debug, Clone, Copy)]
pub struct StrategyDecision {
    pub mil_action: usize,
    pub ratio_action: usize,
    pub econ_action: usize,
    pub special_action: usize,
    pub value: f32,
}

#[derive(Debug, Clone)]
pub struct StrategyOutput {
    pub mil_logits: Vec<f32>,
    pub ratio_logits: Vec<f32>,
    pub econ_logits: Vec<f32>,
    pub special_logits: Vec<f32>,
    pub value: f32,
}

/// Legacy v5 StrategyNet (391K params) — kept 100% intact for seamless v5 league opponents,
/// A/B head-to-head benchmarking, and fallback safety! Automatically slices v6 observations to v5 dims.
#[derive(Debug, Clone)]
struct StrategyNetV5 {
    g_fc: LinearLayer,
    g_ln: LayerNormLayer,
    m_conv1: Conv2dLayer,
    m_conv2: Conv2dLayer,
    m_fc: LinearLayer,
    m_ln: LayerNormLayer,
    e_fc1: LinearLayer,
    e_ln1: LayerNormLayer,
    e_fc2: LinearLayer,
    e_ln2: LayerNormLayer,
    e_attn: LinearLayer,
    t_fc1: LinearLayer,
    t_ln1: LayerNormLayer,
    t_fc2: LinearLayer,
    t_ln2: LayerNormLayer,
    v_fc1: LinearLayer,
    v_ln1: LayerNormLayer,
    v_fc2: LinearLayer,
    v_ln2: LayerNormLayer,
    value_head: LinearLayer,
    h_to_ent: LinearLayer,
    ent_act_fc: LinearLayer,
    ent_act_ln: LayerNormLayer,
    ent_act_out: LinearLayer,
    mil_global_head: LinearLayer,
    special_noop_head: LinearLayer,
    ratio_head: LinearLayer,
    econ_head: LinearLayer,
}

impl StrategyNetV5 {
    fn from_store(store: &WeightStore) -> Result<Self> {
        Ok(Self {
            g_fc: LinearLayer::from_store(store, "g_fc")?,
            g_ln: LayerNormLayer::from_store(store, "g_ln")?,
            m_conv1: Conv2dLayer::from_store(store, "m_conv1", 2, 1)?,
            m_conv2: Conv2dLayer::from_store(store, "m_conv2", 2, 1)?,
            m_fc: LinearLayer::from_store(store, "m_fc")?,
            m_ln: LayerNormLayer::from_store(store, "m_ln")?,
            e_fc1: LinearLayer::from_store(store, "e_fc1")?,
            e_ln1: LayerNormLayer::from_store(store, "e_ln1")?,
            e_fc2: LinearLayer::from_store(store, "e_fc2")?,
            e_ln2: LayerNormLayer::from_store(store, "e_ln2")?,
            e_attn: LinearLayer::from_store(store, "e_attn")?,
            t_fc1: LinearLayer::from_store(store, "t_fc1")?,
            t_ln1: LayerNormLayer::from_store(store, "t_ln1")?,
            t_fc2: LinearLayer::from_store(store, "t_fc2")?,
            t_ln2: LayerNormLayer::from_store(store, "t_ln2")?,
            v_fc1: LinearLayer::from_store(store, "v_fc1")?,
            v_ln1: LayerNormLayer::from_store(store, "v_ln1")?,
            v_fc2: LinearLayer::from_store(store, "v_fc2")?,
            v_ln2: LayerNormLayer::from_store(store, "v_ln2")?,
            value_head: LinearLayer::from_store(store, "value_head")?,
            h_to_ent: LinearLayer::from_store(store, "h_to_ent")?,
            ent_act_fc: LinearLayer::from_store(store, "ent_act_fc")?,
            ent_act_ln: LayerNormLayer::from_store(store, "ent_act_ln")?,
            ent_act_out: LinearLayer::from_store(store, "ent_act_out")?,
            mil_global_head: LinearLayer::from_store(store, "mil_global_head")?,
            special_noop_head: LinearLayer::from_store(store, "special_noop_head")?,
            ratio_head: LinearLayer::from_store(store, "ratio_head")?,
            econ_head: LinearLayer::from_store(store, "econ_head")?,
        })
    }

    fn forward(&self, obs: &StrategyObs) -> StrategyOutput {
        let g_in = &obs.global[..self.g_fc.in_dim.min(obs.global.len())];
        let mut g = self.g_fc.forward(g_in);
        self.g_ln.forward_inplace(&mut g);
        silu_inplace(&mut g);

        let m_len = self.m_conv1.in_ch * MAP_GRID * MAP_GRID;
        let (mut m1, h1, w1) = self.m_conv1.forward(&obs.map_grid[..m_len], MAP_GRID, MAP_GRID);
        silu_inplace(&mut m1);
        let (mut m2, _, _) = self.m_conv2.forward(&m1, h1, w1);
        silu_inplace(&mut m2);
        let mut m = self.m_fc.forward(&m2);
        self.m_ln.forward_inplace(&mut m);
        silu_inplace(&mut m);

        let e_in_d = self.e_fc1.in_dim;
        let mut ent_h1: Vec<Vec<f32>> = Vec::with_capacity(MAX_ENTITIES);
        let mut e_mean = [0.0f32; 64];
        let mut valid_cnt = 0.0f32;
        for i in 0..MAX_ENTITIES {
            let mut h = self.e_fc1.forward(&obs.entities[i][..e_in_d]);
            self.e_ln1.forward_inplace(&mut h);
            silu_inplace(&mut h);
            if obs.entity_valid[i] {
                valid_cnt += 1.0;
                for d in 0..64 {
                    e_mean[d] += h[d];
                }
            }
            ent_h1.push(h);
        }
        if valid_cnt > 0.0 {
            let inv = 1.0 / valid_cnt;
            for d in 0..64 {
                e_mean[d] *= inv;
            }
        }

        let mut ent_embs: Vec<Vec<f32>> = Vec::with_capacity(MAX_ENTITIES);
        let mut attn_logits = [f32::NEG_INFINITY; MAX_ENTITIES];
        let mut e_cat = [0.0f32; 128];
        e_cat[64..].copy_from_slice(&e_mean);
        for i in 0..MAX_ENTITIES {
            e_cat[..64].copy_from_slice(&ent_h1[i]);
            let mut h2 = self.e_fc2.forward(&e_cat);
            self.e_ln2.forward_inplace(&mut h2);
            silu_inplace(&mut h2);
            if obs.entity_valid[i] {
                attn_logits[i] = self.e_attn.forward(&h2)[0];
            }
            ent_embs.push(h2);
        }

        let mut e_pool = [0.0f32; 64];
        if obs.entity_valid.iter().any(|&v| v) {
            let weights = softmax_masked(&attn_logits, &obs.entity_valid);
            for i in 0..MAX_ENTITIES {
                if obs.entity_valid[i] {
                    let w = weights[i];
                    for d in 0..64 {
                        e_pool[d] += w * ent_embs[i][d];
                    }
                }
            }
        }

        let mut concat = Vec::with_capacity(320);
        concat.extend_from_slice(&g);
        concat.extend_from_slice(&m);
        concat.extend_from_slice(&e_pool);

        let mut h = self.t_fc1.forward(&concat);
        self.t_ln1.forward_inplace(&mut h);
        silu_inplace(&mut h);
        let mut h2 = self.t_fc2.forward(&h);
        self.t_ln2.forward_inplace(&mut h2);
        silu_inplace(&mut h2);

        let mut vh1 = self.v_fc1.forward(&concat);
        self.v_ln1.forward_inplace(&mut vh1);
        silu_inplace(&mut vh1);
        let mut vh2 = self.v_fc2.forward(&vh1);
        self.v_ln2.forward_inplace(&mut vh2);
        silu_inplace(&mut vh2);
        let value = self.value_head.forward(&vh2)[0];

        let mil_g = self.mil_global_head.forward(&h2);
        let spc_noop = self.special_noop_head.forward(&h2)[0];
        let ratio_logits = self.ratio_head.forward(&h2);
        let econ_logits = self.econ_head.forward(&h2);

        let mut h_proj = self.h_to_ent.forward(&h2);
        silu_inplace(&mut h_proj);

        let mut mil_logits = vec![0.0f32; NUM_MIL_ACTIONS];
        mil_logits[0] = mil_g[0];
        mil_logits[1] = mil_g[1];
        mil_logits[50] = mil_g[2];
        mil_logits[51] = mil_g[3];

        let mut special_logits = vec![0.0f32; NUM_SPECIAL_ACTIONS];
        special_logits[0] = spc_noop;

        let mut pair = [0.0f32; 128];
        pair[..64].copy_from_slice(&h_proj);
        for k in 0..MAX_ENTITIES {
            pair[64..].copy_from_slice(&ent_embs[k]);
            let mut eh = self.ent_act_fc.forward(&pair);
            self.ent_act_ln.forward_inplace(&mut eh);
            silu_inplace(&mut eh);
            let scores = self.ent_act_out.forward(&eh);
            mil_logits[2 + k] = scores[0];
            mil_logits[2 + MAX_ENTITIES + k] = scores[1];
            mil_logits[2 + MAX_ENTITIES * 2 + k] = scores[2];
            special_logits[1 + k] = scores[3];
            special_logits[1 + MAX_ENTITIES + k] = scores[4];
            special_logits[1 + MAX_ENTITIES * 2 + k] = scores[5];
            special_logits[1 + MAX_ENTITIES * 3 + k] = scores[6];
            special_logits[1 + MAX_ENTITIES * 4 + k] = scores[7];
        }

        StrategyOutput {
            mil_logits,
            ratio_logits,
            econ_logits,
            special_logits,
            value,
        }
    }

    fn select_greedy(&self, obs: &StrategyObs) -> StrategyDecision {
        let g_in = &obs.global[..self.g_fc.in_dim.min(obs.global.len())];
        let mut g = self.g_fc.forward(g_in);
        self.g_ln.forward_inplace(&mut g);
        silu_inplace(&mut g);

        let m_len = self.m_conv1.in_ch * MAP_GRID * MAP_GRID;
        let (mut m1, h1, w1) = self.m_conv1.forward(&obs.map_grid[..m_len], MAP_GRID, MAP_GRID);
        silu_inplace(&mut m1);
        let (mut m2, _, _) = self.m_conv2.forward(&m1, h1, w1);
        silu_inplace(&mut m2);
        let mut m = self.m_fc.forward(&m2);
        self.m_ln.forward_inplace(&mut m);
        silu_inplace(&mut m);

        let e_in_d = self.e_fc1.in_dim;
        let mut ent_h1: [Option<Vec<f32>>; MAX_ENTITIES] = Default::default();
        let mut e_mean = [0.0f32; 64];
        let mut valid_cnt = 0.0f32;
        for i in 0..MAX_ENTITIES {
            if !obs.entity_valid[i] {
                continue;
            }
            let mut h = self.e_fc1.forward(&obs.entities[i][..e_in_d]);
            self.e_ln1.forward_inplace(&mut h);
            silu_inplace(&mut h);
            valid_cnt += 1.0;
            for d in 0..64 {
                e_mean[d] += h[d];
            }
            ent_h1[i] = Some(h);
        }
        if valid_cnt > 0.0 {
            let inv = 1.0 / valid_cnt;
            for d in 0..64 {
                e_mean[d] *= inv;
            }
        }

        let mut ent_embs: [Option<Vec<f32>>; MAX_ENTITIES] = Default::default();
        let mut attn_logits = [f32::NEG_INFINITY; MAX_ENTITIES];
        let mut e_cat = [0.0f32; 128];
        e_cat[64..].copy_from_slice(&e_mean);
        for i in 0..MAX_ENTITIES {
            if let Some(ref h1i) = ent_h1[i] {
                e_cat[..64].copy_from_slice(h1i);
                let mut h2 = self.e_fc2.forward(&e_cat);
                self.e_ln2.forward_inplace(&mut h2);
                silu_inplace(&mut h2);
                attn_logits[i] = self.e_attn.forward(&h2)[0];
                ent_embs[i] = Some(h2);
            }
        }

        let mut e_pool = [0.0f32; 64];
        if valid_cnt > 0.0 {
            let weights = softmax_masked(&attn_logits, &obs.entity_valid);
            for i in 0..MAX_ENTITIES {
                if let Some(ref emb) = ent_embs[i] {
                    let w = weights[i];
                    for d in 0..64 {
                        e_pool[d] += w * emb[d];
                    }
                }
            }
        }

        let mut concat = Vec::with_capacity(320);
        concat.extend_from_slice(&g);
        concat.extend_from_slice(&m);
        concat.extend_from_slice(&e_pool);

        let mut h = self.t_fc1.forward(&concat);
        self.t_ln1.forward_inplace(&mut h);
        silu_inplace(&mut h);
        let mut h2 = self.t_fc2.forward(&h);
        self.t_ln2.forward_inplace(&mut h2);
        silu_inplace(&mut h2);

        let mil_g = self.mil_global_head.forward(&h2);
        let spc_noop = self.special_noop_head.forward(&h2)[0];
        let ratio_logits = self.ratio_head.forward(&h2);
        let econ_logits = self.econ_head.forward(&h2);

        let mut h_proj = self.h_to_ent.forward(&h2);
        silu_inplace(&mut h_proj);

        let mut mil_logits = [f32::NEG_INFINITY; NUM_MIL_ACTIONS];
        mil_logits[0] = mil_g[0];
        mil_logits[1] = mil_g[1];
        mil_logits[50] = mil_g[2];
        mil_logits[51] = mil_g[3];

        let mut special_logits = [f32::NEG_INFINITY; NUM_SPECIAL_ACTIONS];
        special_logits[0] = spc_noop;

        let mut pair = [0.0f32; 128];
        pair[..64].copy_from_slice(&h_proj);
        for k in 0..MAX_ENTITIES {
            if let Some(ref emb) = ent_embs[k] {
                pair[64..].copy_from_slice(emb);
                let mut eh = self.ent_act_fc.forward(&pair);
                self.ent_act_ln.forward_inplace(&mut eh);
                silu_inplace(&mut eh);
                let scores = self.ent_act_out.forward(&eh);
                mil_logits[2 + k] = scores[0];
                mil_logits[2 + MAX_ENTITIES + k] = scores[1];
                mil_logits[2 + MAX_ENTITIES * 2 + k] = scores[2];
                special_logits[1 + k] = scores[3];
                special_logits[1 + MAX_ENTITIES + k] = scores[4];
                special_logits[1 + MAX_ENTITIES * 2 + k] = scores[5];
                special_logits[1 + MAX_ENTITIES * 3 + k] = scores[6];
                special_logits[1 + MAX_ENTITIES * 4 + k] = scores[7];
            }
        }

        let mil = argmax_masked(&mil_logits, &obs.mil_mask);
        let r_mask = ratio_mask_for_mil(mil, obs.troops, obs.tn_needs_boat);
        let ratio = argmax_masked(&ratio_logits, &r_mask);
        let econ = argmax_masked(&econ_logits, &obs.econ_mask);
        let special = argmax_masked(&special_logits, &obs.special_mask);
        StrategyDecision {
            mil_action: mil,
            ratio_action: ratio,
            econ_action: econ,
            special_action: special,
            value: 0.0,
        }
    }
}

#[derive(Debug, Clone)]
struct TransformerBlock {
    ln1: LayerNormLayer,
    attn: MultiHeadAttnLayer,
    ln2: LayerNormLayer,
    ff1: LinearLayer,
    ff2: LinearLayer,
}

impl TransformerBlock {
    fn from_store(store: &WeightStore, prefix: &str, n_heads: usize) -> Result<Self> {
        Ok(Self {
            ln1: LayerNormLayer::from_store(store, &format!("{}_ln1", prefix))?,
            attn: MultiHeadAttnLayer::from_store(store, &format!("{}_attn", prefix), n_heads)?,
            ln2: LayerNormLayer::from_store(store, &format!("{}_ln2", prefix))?,
            ff1: LinearLayer::from_store(store, &format!("{}_ff1", prefix))?,
            ff2: LinearLayer::from_store(store, &format!("{}_ff2", prefix))?,
        })
    }

    fn forward_inplace(&self, x: &mut [f32], n_tok: usize, valid: &[bool]) {
        let d = self.ln1.dim;
        let mut normed = vec![0.0f32; n_tok * d];
        for i in 0..n_tok {
            if valid[i] {
                let dst = &mut normed[i * d..(i + 1) * d];
                dst.copy_from_slice(&x[i * d..(i + 1) * d]);
                self.ln1.forward_inplace(dst);
            }
        }
        let attn_out = self.attn.forward(&normed, n_tok, &normed, n_tok, Some(valid), Some(valid));
        let mut v_idx = Vec::with_capacity(n_tok);
        let mut n2_packed = Vec::with_capacity(n_tok * d);
        for i in 0..n_tok {
            if valid[i] {
                let row = &mut x[i * d..(i + 1) * d];
                let arow = &attn_out[i * d..(i + 1) * d];
                for j in 0..d {
                    row[j] += arow[j];
                }
                v_idx.push(i);
                let start = n2_packed.len();
                n2_packed.extend_from_slice(row);
                self.ln2.forward_inplace(&mut n2_packed[start..start + d]);
            }
        }
        let nv = v_idx.len();
        if nv == 0 {
            return;
        }
        let mut h_ff = vec![0.0f32; nv * self.ff1.out_dim];
        let mut out_ff = vec![0.0f32; nv * d];
        self.ff1.forward_batch_into(&n2_packed, nv, &mut h_ff);
        silu_inplace(&mut h_ff);
        self.ff2.forward_batch_into(&h_ff, nv, &mut out_ff);
        for (vi, &i) in v_idx.iter().enumerate() {
            let row = &mut x[i * d..(i + 1) * d];
            let frow = &out_ff[vi * d..(vi + 1) * d];
            for j in 0..d {
                row[j] += frow[j];
            }
        }
    }
}

#[derive(Debug, Clone)]
struct CrossAttnBlock {
    qln: LayerNormLayer,
    kvln: LayerNormLayer,
    attn: MultiHeadAttnLayer,
    ln2: LayerNormLayer,
    ff1: LinearLayer,
    ff2: LinearLayer,
}

impl CrossAttnBlock {
    fn from_store(store: &WeightStore, prefix: &str, n_heads: usize) -> Result<Self> {
        Ok(Self {
            qln: LayerNormLayer::from_store(store, &format!("{}_qln", prefix))?,
            kvln: LayerNormLayer::from_store(store, &format!("{}_kvln", prefix))?,
            attn: MultiHeadAttnLayer::from_store(store, &format!("{}_attn", prefix), n_heads)?,
            ln2: LayerNormLayer::from_store(store, &format!("{}_ln2", prefix))?,
            ff1: LinearLayer::from_store(store, &format!("{}_ff1", prefix))?,
            ff2: LinearLayer::from_store(store, &format!("{}_ff2", prefix))?,
        })
    }

    fn forward_inplace(&self, q_x: &mut [f32], n_q: usize, kv_x: &[f32], n_kv: usize, q_valid: &[bool]) {
        let d = self.qln.dim;
        let mut qn = vec![0.0f32; n_q * d];
        for i in 0..n_q {
            if q_valid[i] {
                let dst = &mut qn[i * d..(i + 1) * d];
                dst.copy_from_slice(&q_x[i * d..(i + 1) * d]);
                self.qln.forward_inplace(dst);
            }
        }
        let mut kvn = vec![0.0f32; n_kv * d];
        for j in 0..n_kv {
            let dst = &mut kvn[j * d..(j + 1) * d];
            dst.copy_from_slice(&kv_x[j * d..(j + 1) * d]);
            self.kvln.forward_inplace(dst);
        }
        let attn_out = self.attn.forward(&qn, n_q, &kvn, n_kv, Some(q_valid), None);
        let mut v_idx = Vec::with_capacity(n_q);
        let mut n2_packed = Vec::with_capacity(n_q * d);
        for i in 0..n_q {
            if q_valid[i] {
                let row = &mut q_x[i * d..(i + 1) * d];
                let arow = &attn_out[i * d..(i + 1) * d];
                for j in 0..d {
                    row[j] += arow[j];
                }
                v_idx.push(i);
                let start = n2_packed.len();
                n2_packed.extend_from_slice(row);
                self.ln2.forward_inplace(&mut n2_packed[start..start + d]);
            }
        }
        let nv = v_idx.len();
        if nv == 0 {
            return;
        }
        let mut h_ff = vec![0.0f32; nv * self.ff1.out_dim];
        let mut out_ff = vec![0.0f32; nv * d];
        self.ff1.forward_batch_into(&n2_packed, nv, &mut h_ff);
        silu_inplace(&mut h_ff);
        self.ff2.forward_batch_into(&h_ff, nv, &mut out_ff);
        for (vi, &i) in v_idx.iter().enumerate() {
            let row = &mut q_x[i * d..(i + 1) * d];
            let frow = &out_ff[vi * d..(vi + 1) * d];
            for j in 0..d {
                row[j] += frow[j];
            }
        }
    }
}

/// StrategyNet v6 ("Big Brain", ~2.35M params):
/// Global ResMLP + Spatial Map ResNet + 2-Layer Entity Self-Attention Transformer +
/// Spatial-to-Entity Cross-Attention + 2-Head Attention Pool + Decoupled Residual Actor/Critic Trunks +
/// Permutation-Equivariant Entity-Pointer Head + Action-Conditioned Ratio Head `π(r | o, m)`!
#[derive(Debug, Clone)]
struct StrategyNetV6 {
    // Global ResMLP: 80 -> 160 -> 160
    g_fc1: LinearLayer,
    g_ln1: LayerNormLayer,
    g_fc2: LinearLayer,
    g_ln2: LayerNormLayer,

    // Spatial Map ResNet: [10, 16, 16] -> [32, 8, 8] -> [64, 4, 4] + ResBlock(64) -> 192 + 16x128 spatial tokens
    m_conv1: Conv2dLayer,
    m_conv2: Conv2dLayer,
    m_res1: Conv2dLayer,
    m_res2: Conv2dLayer,
    m_fc: LinearLayer,
    m_ln: LayerNormLayer,
    m_tok_proj: LinearLayer,
    m_tok_ln: LayerNormLayer,

    // Entity Relational Transformer (16 x 38 -> 16 x 128)
    e_in: LinearLayer,
    e_in_ln: LayerNormLayer,
    e_tf0: TransformerBlock,
    e_tf1: TransformerBlock,
    e_x: CrossAttnBlock,
    e_out_ln: LayerNormLayer,
    e_pool_attn: LinearLayer, // 128 -> 2
    e_pool_proj: LinearLayer, // 256 -> 160
    e_pool_ln: LayerNormLayer,

    // Decoupled Residual Actor Trunk: 512 -> 384 + Pre-LN ResFFN(384->768->384)
    t_fc1: LinearLayer,
    t_ln1: LayerNormLayer,
    t_res_ln: LayerNormLayer,
    t_res_fc1: LinearLayer,
    t_res_fc2: LinearLayer,
    t_out_ln: LayerNormLayer,

    // Decoupled Residual Critic Trunk (training only, skipped in select_greedy!): 512 -> 512 + ResFFN -> 256 -> 1
    v_fc1: LinearLayer,
    v_ln1: LayerNormLayer,
    v_res_ln: LayerNormLayer,
    v_res_fc1: LinearLayer,
    v_res_fc2: LinearLayer,
    v_fc2: LinearLayer,
    v_ln2: LayerNormLayer,
    value_head: LinearLayer,

    // Entity-Pointer Head: actor(384->128) + entity(128) -> 256 -> 128 -> 8
    h_to_ent: LinearLayer,
    ent_act_fc: LinearLayer,
    ent_act_ln: LayerNormLayer,
    ent_act_out: LinearLayer,

    // Global Heads
    mil_global_head: LinearLayer,   // 384 -> 4
    special_noop_head: LinearLayer, // 384 -> 1
    econ_head: LinearLayer,         // 384 -> 15

    // Action-Conditioned Ratio Head: [actor(384), chosen_ent(128), kind_emb(16)] = 528 -> 128 -> 5
    mil_kind_emb: EmbeddingLayer,
    ratio_fc1: LinearLayer,
    ratio_ln1: LayerNormLayer,
    ratio_out: LinearLayer,
}

impl StrategyNetV6 {
    fn from_store(store: &WeightStore) -> Result<Self> {
        Ok(Self {
            g_fc1: LinearLayer::from_store(store, "g_fc1")?,
            g_ln1: LayerNormLayer::from_store(store, "g_ln1")?,
            g_fc2: LinearLayer::from_store(store, "g_fc2")?,
            g_ln2: LayerNormLayer::from_store(store, "g_ln2")?,
            m_conv1: Conv2dLayer::from_store(store, "m_conv1", 2, 1)?,
            m_conv2: Conv2dLayer::from_store(store, "m_conv2", 2, 1)?,
            m_res1: Conv2dLayer::from_store(store, "m_res1", 1, 1)?,
            m_res2: Conv2dLayer::from_store(store, "m_res2", 1, 1)?,
            m_fc: LinearLayer::from_store(store, "m_fc")?,
            m_ln: LayerNormLayer::from_store(store, "m_ln")?,
            m_tok_proj: LinearLayer::from_store(store, "m_tok_proj")?,
            m_tok_ln: LayerNormLayer::from_store(store, "m_tok_ln")?,
            e_in: LinearLayer::from_store(store, "e_in")?,
            e_in_ln: LayerNormLayer::from_store(store, "e_in_ln")?,
            e_tf0: TransformerBlock::from_store(store, "e_tf0", 4)?,
            e_tf1: TransformerBlock::from_store(store, "e_tf1", 4)?,
            e_x: CrossAttnBlock::from_store(store, "e_x", 4)?,
            e_out_ln: LayerNormLayer::from_store(store, "e_out_ln")?,
            e_pool_attn: LinearLayer::from_store(store, "e_pool_attn")?,
            e_pool_proj: LinearLayer::from_store(store, "e_pool_proj")?,
            e_pool_ln: LayerNormLayer::from_store(store, "e_pool_ln")?,
            t_fc1: LinearLayer::from_store(store, "t_fc1")?,
            t_ln1: LayerNormLayer::from_store(store, "t_ln1")?,
            t_res_ln: LayerNormLayer::from_store(store, "t_res_ln")?,
            t_res_fc1: LinearLayer::from_store(store, "t_res_fc1")?,
            t_res_fc2: LinearLayer::from_store(store, "t_res_fc2")?,
            t_out_ln: LayerNormLayer::from_store(store, "t_out_ln")?,
            v_fc1: LinearLayer::from_store(store, "v_fc1")?,
            v_ln1: LayerNormLayer::from_store(store, "v_ln1")?,
            v_res_ln: LayerNormLayer::from_store(store, "v_res_ln")?,
            v_res_fc1: LinearLayer::from_store(store, "v_res_fc1")?,
            v_res_fc2: LinearLayer::from_store(store, "v_res_fc2")?,
            v_fc2: LinearLayer::from_store(store, "v_fc2")?,
            v_ln2: LayerNormLayer::from_store(store, "v_ln2")?,
            value_head: LinearLayer::from_store(store, "value_head")?,
            h_to_ent: LinearLayer::from_store(store, "h_to_ent")?,
            ent_act_fc: LinearLayer::from_store(store, "ent_act_fc")?,
            ent_act_ln: LayerNormLayer::from_store(store, "ent_act_ln")?,
            ent_act_out: LinearLayer::from_store(store, "ent_act_out")?,
            mil_global_head: LinearLayer::from_store(store, "mil_global_head")?,
            special_noop_head: LinearLayer::from_store(store, "special_noop_head")?,
            econ_head: LinearLayer::from_store(store, "econ_head")?,
            mil_kind_emb: EmbeddingLayer::from_store(store, "mil_kind_emb")?,
            ratio_fc1: LinearLayer::from_store(store, "ratio_fc1")?,
            ratio_ln1: LayerNormLayer::from_store(store, "ratio_ln1")?,
            ratio_out: LinearLayer::from_store(store, "ratio_out")?,
        })
    }

    fn encode_backbone(
        &self,
        obs: &StrategyObs,
        compute_value: bool,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, f32) {
        // 1. Global ResMLP
        let mut g1 = self.g_fc1.forward(&obs.global);
        self.g_ln1.forward_inplace(&mut g1);
        silu_inplace(&mut g1);
        let mut g2 = self.g_fc2.forward(&g1);
        self.g_ln2.forward_inplace(&mut g2);
        silu_inplace(&mut g2);
        for i in 0..g1.len() {
            g1[i] += g2[i];
        }

        // 2. Spatial Map ResNet + 16 spatial tokens with fixed 2D coords
        let (mut m1, h1, w1) = self.m_conv1.forward(&obs.map_grid, MAP_GRID, MAP_GRID);
        silu_inplace(&mut m1);
        let (mut m2, h2, w2) = self.m_conv2.forward(&m1, h1, w1);
        silu_inplace(&mut m2);
        let (mut r1, _, _) = self.m_res1.forward(&m2, h2, w2);
        silu_inplace(&mut r1);
        let (mut m_feat, _, _) = self.m_res2.forward(&r1, h2, w2);
        for i in 0..m_feat.len() {
            m_feat[i] += m2[i];
        }
        silu_inplace(&mut m_feat);

        let mut m_vec = self.m_fc.forward(&m_feat);
        self.m_ln.forward_inplace(&mut m_vec);
        silu_inplace(&mut m_vec);

        let n_sp = h2 * w2; // 16
        let mut tok_in_batch = vec![0.0f32; n_sp * 68];
        for ry in 0..h2 {
            let ry_n = (ry as f32 + 0.5) / (h2 as f32);
            let sy = (std::f32::consts::PI * ry_n).sin();
            for rx in 0..w2 {
                let rx_n = (rx as f32 + 0.5) / (w2 as f32);
                let sx = (std::f32::consts::PI * rx_n).sin();
                let ti = ry * w2 + rx;
                let dst = &mut tok_in_batch[ti * 68..(ti + 1) * 68];
                for ch in 0..64 {
                    dst[ch] = m_feat[ch * n_sp + ti];
                }
                dst[64] = rx_n;
                dst[65] = ry_n;
                dst[66] = sx;
                dst[67] = sy;
            }
        }
        let mut m_toks = vec![0.0f32; n_sp * 128];
        self.m_tok_proj.forward_batch_into(&tok_in_batch, n_sp, &mut m_toks);
        for ti in 0..n_sp {
            let dst = &mut m_toks[ti * 128..(ti + 1) * 128];
            self.m_tok_ln.forward_inplace(dst);
            silu_inplace(dst);
        }

        // 3. Entity Relational Transformer + Spatial Cross-Attention
        let d_e = 128usize;
        let mut ent = vec![0.0f32; MAX_ENTITIES * d_e];
        let mut valid_slots = Vec::with_capacity(MAX_ENTITIES);
        let mut e_in_batch = Vec::with_capacity(MAX_ENTITIES * ENTITY_DIM);
        for i in 0..MAX_ENTITIES {
            if obs.entity_valid[i] {
                valid_slots.push(i);
                e_in_batch.extend_from_slice(&obs.entities[i]);
            }
        }
        let any_valid = !valid_slots.is_empty();
        if any_valid {
            let nv = valid_slots.len();
            let mut e_proj = vec![0.0f32; nv * d_e];
            self.e_in.forward_batch_into(&e_in_batch, nv, &mut e_proj);
            for (vi, &slot) in valid_slots.iter().enumerate() {
                let dst = &mut ent[slot * d_e..(slot + 1) * d_e];
                dst.copy_from_slice(&e_proj[vi * d_e..(vi + 1) * d_e]);
                self.e_in_ln.forward_inplace(dst);
                silu_inplace(dst);
            }
            self.e_tf0.forward_inplace(&mut ent, MAX_ENTITIES, &obs.entity_valid);
            self.e_tf1.forward_inplace(&mut ent, MAX_ENTITIES, &obs.entity_valid);
            self.e_x
                .forward_inplace(&mut ent, MAX_ENTITIES, &m_toks, n_sp, &obs.entity_valid);
            for &slot in &valid_slots {
                self.e_out_ln.forward_inplace(&mut ent[slot * d_e..(slot + 1) * d_e]);
            }
        }

        // 2-Head Attention Pool over valid entities -> 256 -> 160
        let mut pool256 = [0.0f32; 256];
        if any_valid {
            let mut l0 = [f32::NEG_INFINITY; MAX_ENTITIES];
            let mut l1 = [f32::NEG_INFINITY; MAX_ENTITIES];
            let mut sc = [0.0f32; 2];
            for i in 0..MAX_ENTITIES {
                if obs.entity_valid[i] {
                    self.e_pool_attn.forward_into(&ent[i * d_e..(i + 1) * d_e], &mut sc);
                    l0[i] = sc[0];
                    l1[i] = sc[1];
                }
            }
            let w0 = softmax_masked(&l0, &obs.entity_valid);
            let w1 = softmax_masked(&l1, &obs.entity_valid);
            for i in 0..MAX_ENTITIES {
                if obs.entity_valid[i] {
                    let e_i = &ent[i * d_e..(i + 1) * d_e];
                    let a0 = w0[i];
                    let a1 = w1[i];
                    for d in 0..d_e {
                        pool256[d] += a0 * e_i[d];
                        pool256[d_e + d] += a1 * e_i[d];
                    }
                }
            }
        }
        let mut e_pool = self.e_pool_proj.forward(&pool256);
        self.e_pool_ln.forward_inplace(&mut e_pool);
        silu_inplace(&mut e_pool);

        // 4. Shared enc [160 + 192 + 160 = 512] -> Residual Actor Trunk (and optional Critic)
        let mut enc = Vec::with_capacity(512);
        enc.extend_from_slice(&g1);
        enc.extend_from_slice(&m_vec);
        enc.extend_from_slice(&e_pool);

        let mut actor_h = self.t_fc1.forward(&enc);
        self.t_ln1.forward_inplace(&mut actor_h);
        silu_inplace(&mut actor_h);
        let mut a_rn = actor_h.clone();
        self.t_res_ln.forward_inplace(&mut a_rn);
        let mut a_ff = self.t_res_fc1.forward(&a_rn);
        silu_inplace(&mut a_ff);
        let a_ff2 = self.t_res_fc2.forward(&a_ff);
        for i in 0..actor_h.len() {
            actor_h[i] += a_ff2[i];
        }
        self.t_out_ln.forward_inplace(&mut actor_h);
        silu_inplace(&mut actor_h);

        let value = if compute_value {
            let mut vh = self.v_fc1.forward(&enc);
            self.v_ln1.forward_inplace(&mut vh);
            silu_inplace(&mut vh);
            let mut v_rn = vh.clone();
            self.v_res_ln.forward_inplace(&mut v_rn);
            let mut v_ff = self.v_res_fc1.forward(&v_rn);
            silu_inplace(&mut v_ff);
            let v_ff2 = self.v_res_fc2.forward(&v_ff);
            for i in 0..vh.len() {
                vh[i] += v_ff2[i];
            }
            let mut vh2 = self.v_fc2.forward(&vh);
            self.v_ln2.forward_inplace(&mut vh2);
            silu_inplace(&mut vh2);
            self.value_head.forward(&vh2)[0]
        } else {
            0.0
        };

        // 5. Global & Entity-Pointer Heads
        let mil_g = self.mil_global_head.forward(&actor_h);
        let spc_noop = self.special_noop_head.forward(&actor_h)[0];
        let econ_logits = self.econ_head.forward(&actor_h);

        let mut h_proj = self.h_to_ent.forward(&actor_h);
        silu_inplace(&mut h_proj);

        let mut mil_logits = vec![f32::NEG_INFINITY; NUM_MIL_ACTIONS];
        mil_logits[0] = mil_g[0];
        mil_logits[1] = mil_g[1];
        mil_logits[50] = mil_g[2];
        mil_logits[51] = mil_g[3];

        let mut special_logits = vec![f32::NEG_INFINITY; NUM_SPECIAL_ACTIONS];
        special_logits[0] = spc_noop;

        if !valid_slots.is_empty() {
            let nv = valid_slots.len();
            let mut pair_batch = vec![0.0f32; nv * 256];
            for (vi, &k) in valid_slots.iter().enumerate() {
                pair_batch[vi * 256..vi * 256 + 128].copy_from_slice(&h_proj);
                pair_batch[vi * 256 + 128..(vi + 1) * 256].copy_from_slice(&ent[k * d_e..(k + 1) * d_e]);
            }
            let mut eh_batch = vec![0.0f32; nv * 128];
            self.ent_act_fc.forward_batch_into(&pair_batch, nv, &mut eh_batch);
            for vi in 0..nv {
                let row = &mut eh_batch[vi * 128..(vi + 1) * 128];
                self.ent_act_ln.forward_inplace(row);
                silu_inplace(row);
            }
            let mut scores_batch = vec![0.0f32; nv * 8];
            self.ent_act_out.forward_batch_into(&eh_batch, nv, &mut scores_batch);
            for (vi, &k) in valid_slots.iter().enumerate() {
                let scores = &scores_batch[vi * 8..(vi + 1) * 8];
                mil_logits[2 + k] = scores[0];
                mil_logits[2 + MAX_ENTITIES + k] = scores[1];
                mil_logits[2 + MAX_ENTITIES * 2 + k] = scores[2];
                special_logits[1 + k] = scores[3];
                special_logits[1 + MAX_ENTITIES + k] = scores[4];
                special_logits[1 + MAX_ENTITIES * 2 + k] = scores[5];
                special_logits[1 + MAX_ENTITIES * 3 + k] = scores[6];
                special_logits[1 + MAX_ENTITIES * 4 + k] = scores[7];
            }
        }

        (actor_h, ent, mil_logits, econ_logits, special_logits, value)
    }

    /// Action-conditioned Ratio Head: `π(r | o, mil_action)`.
    fn ratio_logits_for(&self, actor_h: &[f32], ent: &[f32], obs: &StrategyObs, mil_action: usize) -> Vec<f32> {
        let mut r_in = [0.0f32; 384 + 128 + 16];
        r_in[..384].copy_from_slice(actor_h);
        if let Some(slot) = mil_action_entity_slot(mil_action) {
            if obs.entity_valid[slot] {
                r_in[384..512].copy_from_slice(&ent[slot * 128..(slot + 1) * 128]);
            }
        }
        let kind = mil_action_kind(mil_action);
        r_in[512..528].copy_from_slice(self.mil_kind_emb.lookup(kind));
        let mut h = [0.0f32; 128];
        self.ratio_fc1.forward_into(&r_in, &mut h);
        self.ratio_ln1.forward_inplace(&mut h);
        silu_inplace(&mut h);
        self.ratio_out.forward(&h)
    }

    fn forward(&self, obs: &StrategyObs) -> StrategyOutput {
        let (actor_h, ent, mil_logits, econ_logits, special_logits, value) =
            self.encode_backbone(obs, true);
        let mil_best = argmax_masked(&mil_logits, &obs.mil_mask);
        let ratio_logits = self.ratio_logits_for(&actor_h, &ent, obs, mil_best);
        StrategyOutput {
            mil_logits,
            ratio_logits,
            econ_logits,
            special_logits,
            value,
        }
    }

    fn select_greedy(&self, obs: &StrategyObs) -> StrategyDecision {
        let (actor_h, ent, mil_logits, econ_logits, special_logits, _) =
            self.encode_backbone(obs, false);
        let mil = argmax_masked(&mil_logits, &obs.mil_mask);
        let ratio_logits = self.ratio_logits_for(&actor_h, &ent, obs, mil);
        let r_mask = ratio_mask_for_mil(mil, obs.troops, obs.tn_needs_boat);
        let ratio = argmax_masked(&ratio_logits, &r_mask);
        let econ = argmax_masked(&econ_logits, &obs.econ_mask);
        let special = argmax_masked(&special_logits, &obs.special_mask);
        StrategyDecision {
            mil_action: mil,
            ratio_action: ratio,
            econ_action: econ,
            special_action: special,
            value: 0.0,
        }
    }

    fn select_sampled(&self, obs: &StrategyObs, temp: f32, rng: &mut impl Rng) -> StrategyDecision {
        let (actor_h, ent, mil_logits, econ_logits, special_logits, value) =
            self.encode_backbone(obs, true);
        let mil = sample_masked(&mil_logits, &obs.mil_mask, temp, rng);
        let ratio_logits = self.ratio_logits_for(&actor_h, &ent, obs, mil);
        let r_mask = ratio_mask_for_mil(mil, obs.troops, obs.tn_needs_boat);
        let ratio = sample_masked(&ratio_logits, &r_mask, temp, rng);
        let econ = sample_masked(&econ_logits, &obs.econ_mask, temp, rng);
        let special = sample_masked(&special_logits, &obs.special_mask, temp, rng);
        StrategyDecision {
            mil_action: mil,
            ratio_action: ratio,
            econ_action: econ,
            special_action: special,
            value,
        }
    }
}

#[derive(Debug, Clone)]
enum StrategyArch {
    V5(StrategyNetV5),
    V6(StrategyNetV6),
}

/// Pure-Rust StrategyNet (auto-detecting legacy v5 or Big-Brain v6 weights from `.fwai`!).
#[derive(Debug, Clone)]
pub struct StrategyNet {
    arch: StrategyArch,
}

impl StrategyNet {
    pub fn load(path: &Path) -> Result<Self> {
        let store = WeightStore::load(path)?;
        Self::from_store(&store)
    }

    pub fn from_store(store: &WeightStore) -> Result<Self> {
        if store.tensors.contains_key("e_tf0_attn.q_proj.weight") {
            Ok(Self {
                arch: StrategyArch::V6(StrategyNetV6::from_store(store)?),
            })
        } else {
            Ok(Self {
                arch: StrategyArch::V5(StrategyNetV5::from_store(store)?),
            })
        }
    }

    pub fn is_v6(&self) -> bool {
        matches!(self.arch, StrategyArch::V6(_))
    }

    pub fn forward(&self, obs: &StrategyObs) -> StrategyOutput {
        match &self.arch {
            StrategyArch::V5(m) => m.forward(obs),
            StrategyArch::V6(m) => m.forward(obs),
        }
    }

    /// Fast actor-only greedy selection (skips critic & invalid entity slots).
    pub fn select_greedy(&self, obs: &StrategyObs) -> StrategyDecision {
        match &self.arch {
            StrategyArch::V5(m) => m.select_greedy(obs),
            StrategyArch::V6(m) => m.select_greedy(obs),
        }
    }

    pub fn select_sampled(&self, obs: &StrategyObs, temp: f32, rng: &mut impl Rng) -> StrategyDecision {
        match &self.arch {
            StrategyArch::V5(m) => {
                let out = m.forward(obs);
                let mil = sample_masked(&out.mil_logits, &obs.mil_mask, temp, rng);
                let r_mask = ratio_mask_for_mil(mil, obs.troops, obs.tn_needs_boat);
                let ratio = sample_masked(&out.ratio_logits, &r_mask, temp, rng);
                let econ = sample_masked(&out.econ_logits, &obs.econ_mask, temp, rng);
                let special = sample_masked(&out.special_logits, &obs.special_mask, temp, rng);
                StrategyDecision {
                    mil_action: mil,
                    ratio_action: ratio,
                    econ_action: econ,
                    special_action: special,
                    value: out.value,
                }
            }
            StrategyArch::V6(m) => m.select_sampled(obs, temp, rng),
        }
    }
}

fn argmax_masked(logits: &[f32], mask: &[bool]) -> usize {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if mask[i] && v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i
}

fn sample_masked(logits: &[f32], mask: &[bool], temp: f32, rng: &mut impl Rng) -> usize {
    let scaled: Vec<f32> = logits.iter().map(|&v| v / temp.max(0.05)).collect();
    let probs = softmax_masked(&scaled, mask);
    let r: f32 = rng.gen();
    let mut acc = 0.0f32;
    for (i, &p) in probs.iter().enumerate() {
        acc += p;
        if r <= acc && mask[i] {
            return i;
        }
    }
    argmax_masked(logits, mask)
}
