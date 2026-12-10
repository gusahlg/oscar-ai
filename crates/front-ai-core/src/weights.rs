use anyhow::{bail, Context, Result};
use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

pub const FWAI_MAGIC: &[u8; 4] = b"FWAI";
pub const FWAI_VERSION: u32 = 1;

#[derive(Debug, Clone)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

impl Tensor {
    pub fn new(shape: Vec<usize>, data: Vec<f32>) -> Result<Self> {
        let expected: usize = shape.iter().product();
        anyhow::ensure!(
            expected == data.len(),
            "Tensor shape {:?} expects {} elements, got {}",
            shape,
            expected,
            data.len()
        );
        Ok(Self { shape, data })
    }
}

#[derive(Debug, Clone, Default)]
pub struct WeightStore {
    pub tensors: HashMap<String, Tensor>,
}

impl WeightStore {
    pub fn load(path: &Path) -> Result<Self> {
        let f = File::open(path)
            .with_context(|| format!("Failed to open weight file {}", path.display()))?;
        let mut r = BufReader::new(f);
        let mut magic = [0u8; 4];
        r.read_exact(&mut magic)?;
        if &magic != FWAI_MAGIC {
            bail!("Invalid FWAI magic header in {}", path.display());
        }
        let ver = r.read_u32::<LittleEndian>()?;
        if ver != FWAI_VERSION {
            bail!("Unsupported FWAI version {} (expected {})", ver, FWAI_VERSION);
        }
        let num = r.read_u32::<LittleEndian>()? as usize;
        let mut tensors = HashMap::with_capacity(num);
        for _ in 0..num {
            let name_len = r.read_u32::<LittleEndian>()? as usize;
            let mut name_buf = vec![0u8; name_len];
            r.read_exact(&mut name_buf)?;
            let name = String::from_utf8(name_buf)?;
            let ndims = r.read_u32::<LittleEndian>()? as usize;
            let mut shape = Vec::with_capacity(ndims);
            let mut total = 1usize;
            for _ in 0..ndims {
                let d = r.read_u32::<LittleEndian>()? as usize;
                shape.push(d);
                total *= d;
            }
            let mut data = vec![0f32; total];
            r.read_f32_into::<LittleEndian>(&mut data)?;
            tensors.insert(name, Tensor { shape, data });
        }
        Ok(Self { tensors })
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let f = File::create(path)?;
        let mut w = BufWriter::new(f);
        w.write_all(FWAI_MAGIC)?;
        w.write_u32::<LittleEndian>(FWAI_VERSION)?;
        w.write_u32::<LittleEndian>(self.tensors.len() as u32)?;
        let mut keys: Vec<&String> = self.tensors.keys().collect();
        keys.sort();
        for k in keys {
            let t = &self.tensors[k];
            let kb = k.as_bytes();
            w.write_u32::<LittleEndian>(kb.len() as u32)?;
            w.write_all(kb)?;
            w.write_u32::<LittleEndian>(t.shape.len() as u32)?;
            for &d in &t.shape {
                w.write_u32::<LittleEndian>(d as u32)?;
            }
            for &v in &t.data {
                w.write_f32::<LittleEndian>(v)?;
            }
        }
        w.flush()?;
        Ok(())
    }

    pub fn get(&self, name: &str) -> Result<&Tensor> {
        self.tensors
            .get(name)
            .with_context(|| format!("Missing tensor '{}'", name))
    }
}

// =========================================================================
// Fast Pure-Rust Inference Primitives (Exact PyTorch Layout & Semantics!)
// =========================================================================

#[inline(always)]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = [0.0f32; 8];
    let ac = a.chunks_exact(8);
    let bc = b.chunks_exact(8);
    let a_rem = ac.remainder();
    let b_rem = bc.remainder();
    for (ax, bx) in ac.zip(bc) {
        acc[0] += ax[0] * bx[0];
        acc[1] += ax[1] * bx[1];
        acc[2] += ax[2] * bx[2];
        acc[3] += ax[3] * bx[3];
        acc[4] += ax[4] * bx[4];
        acc[5] += ax[5] * bx[5];
        acc[6] += ax[6] * bx[6];
        acc[7] += ax[7] * bx[7];
    }
    let mut sum = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
    for (&x, &y) in a_rem.iter().zip(b_rem.iter()) {
        sum += x * y;
    }
    sum
}

#[derive(Debug, Clone)]
pub struct LinearLayer {
    pub in_dim: usize,
    pub out_dim: usize,
    /// Row-major `[out_dim, in_dim]` (matches PyTorch `nn.Linear.weight`)
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

impl LinearLayer {
    pub fn from_store(store: &WeightStore, prefix: &str) -> Result<Self> {
        let w = store.get(&format!("{}.weight", prefix))?;
        let b = store.get(&format!("{}.bias", prefix))?;
        anyhow::ensure!(w.shape.len() == 2 && b.shape.len() == 1);
        anyhow::ensure!(w.shape[0] == b.shape[0]);
        Ok(Self {
            out_dim: w.shape[0],
            in_dim: w.shape[1],
            weight: w.data.clone(),
            bias: b.data.clone(),
        })
    }

    #[inline]
    pub fn forward_into(&self, x: &[f32], out: &mut [f32]) {
        debug_assert_eq!(x.len(), self.in_dim);
        debug_assert_eq!(out.len(), self.out_dim);
        let in_d = self.in_dim;
        for o in 0..self.out_dim {
            let row = &self.weight[o * in_d..(o + 1) * in_d];
            out[o] = self.bias[o] + dot_f32(row, x);
        }
    }

    #[inline]
    pub fn forward(&self, x: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; self.out_dim];
        self.forward_into(x, &mut out);
        out
    }
}

#[derive(Debug, Clone)]
pub struct EmbeddingLayer {
    pub num_embeddings: usize,
    pub dim: usize,
    pub weight: Vec<f32>,
}

impl EmbeddingLayer {
    pub fn from_store(store: &WeightStore, prefix: &str) -> Result<Self> {
        let w = store.get(&format!("{}.weight", prefix))?;
        anyhow::ensure!(w.shape.len() == 2);
        Ok(Self {
            num_embeddings: w.shape[0],
            dim: w.shape[1],
            weight: w.data.clone(),
        })
    }

    #[inline]
    pub fn lookup(&self, idx: usize) -> &[f32] {
        let i = idx.min(self.num_embeddings.saturating_sub(1));
        &self.weight[i * self.dim..(i + 1) * self.dim]
    }
}

/// Multi-Head Attention (both Self-Attention and Cross-Attention) matching PyTorch
/// `q_proj`, `k_proj`, `v_proj`, `out_proj` (`nn.Linear`) within `< 1e-5`!
#[derive(Debug, Clone)]
pub struct MultiHeadAttnLayer {
    pub d_model: usize,
    pub n_heads: usize,
    pub d_head: usize,
    pub q_proj: LinearLayer,
    pub k_proj: LinearLayer,
    pub v_proj: LinearLayer,
    pub out_proj: LinearLayer,
}

impl MultiHeadAttnLayer {
    pub fn from_store(store: &WeightStore, prefix: &str, n_heads: usize) -> Result<Self> {
        let q_proj = LinearLayer::from_store(store, &format!("{}.q_proj", prefix))?;
        let k_proj = LinearLayer::from_store(store, &format!("{}.k_proj", prefix))?;
        let v_proj = LinearLayer::from_store(store, &format!("{}.v_proj", prefix))?;
        let out_proj = LinearLayer::from_store(store, &format!("{}.out_proj", prefix))?;
        let d_model = q_proj.out_dim;
        anyhow::ensure!(n_heads > 0 && d_model % n_heads == 0);
        Ok(Self {
            d_model,
            n_heads,
            d_head: d_model / n_heads,
            q_proj,
            k_proj,
            v_proj,
            out_proj,
        })
    }

    /// Computes multi-head attention:
    /// - `queries`: flat `[n_q, d_model]`
    /// - `keys_vals`: flat `[n_kv, d_model]`
    /// - `q_valid`: optional `[n_q]` mask (invalid queries skip work and output 0)
    /// - `kv_valid`: optional `[n_kv]` mask (invalid keys masked to -inf)
    /// Returns flat `[n_q, d_model]`.
    pub fn forward(
        &self,
        queries: &[f32],
        n_q: usize,
        keys_vals: &[f32],
        n_kv: usize,
        q_valid: Option<&[bool]>,
        kv_valid: Option<&[bool]>,
    ) -> Vec<f32> {
        let d = self.d_model;
        let nh = self.n_heads;
        let dh = self.d_head;
        let scale = 1.0 / (dh as f32).sqrt();

        let mut k_buf = vec![0.0f32; n_kv * d];
        let mut v_buf = vec![0.0f32; n_kv * d];
        for j in 0..n_kv {
            if kv_valid.map_or(true, |m| m[j]) {
                let kv_j = &keys_vals[j * d..(j + 1) * d];
                self.k_proj.forward_into(kv_j, &mut k_buf[j * d..(j + 1) * d]);
                self.v_proj.forward_into(kv_j, &mut v_buf[j * d..(j + 1) * d]);
            }
        }

        let mut out = vec![0.0f32; n_q * d];
        let mut q_i = vec![0.0f32; d];
        let mut ctx_i = vec![0.0f32; d];
        let mut scores = vec![0.0f32; n_kv];

        for i in 0..n_q {
            if q_valid.map_or(false, |m| !m[i]) {
                continue;
            }
            self.q_proj.forward_into(&queries[i * d..(i + 1) * d], &mut q_i);
            ctx_i.fill(0.0);

            for h in 0..nh {
                let hoff = h * dh;
                let qh = &q_i[hoff..hoff + dh];
                let mut max_s = f32::NEG_INFINITY;
                for j in 0..n_kv {
                    if kv_valid.map_or(true, |m| m[j]) {
                        let kh = &k_buf[j * d + hoff..j * d + hoff + dh];
                        let s = dot_f32(qh, kh) * scale;
                        scores[j] = s;
                        if s > max_s {
                            max_s = s;
                        }
                    } else {
                        scores[j] = f32::NEG_INFINITY;
                    }
                }
                if !max_s.is_finite() {
                    continue;
                }
                let mut sum_w = 0.0f32;
                for j in 0..n_kv {
                    if kv_valid.map_or(true, |m| m[j]) {
                        let e = (scores[j] - max_s).exp();
                        scores[j] = e;
                        sum_w += e;
                    } else {
                        scores[j] = 0.0;
                    }
                }
                if sum_w > 0.0 {
                    let inv = 1.0 / sum_w;
                    let ch = &mut ctx_i[hoff..hoff + dh];
                    for j in 0..n_kv {
                        let w = scores[j] * inv;
                        if w > 0.0 {
                            let vh = &v_buf[j * d + hoff..j * d + hoff + dh];
                            for t in 0..dh {
                                ch[t] += w * vh[t];
                            }
                        }
                    }
                }
            }
            self.out_proj.forward_into(&ctx_i, &mut out[i * d..(i + 1) * d]);
        }
        out
    }
}

#[derive(Debug, Clone)]
pub struct LayerNormLayer {
    pub dim: usize,
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
    pub eps: f32,
}

impl LayerNormLayer {
    pub fn from_store(store: &WeightStore, prefix: &str) -> Result<Self> {
        let w = store.get(&format!("{}.weight", prefix))?;
        let b = store.get(&format!("{}.bias", prefix))?;
        Ok(Self {
            dim: w.shape[0],
            weight: w.data.clone(),
            bias: b.data.clone(),
            eps: 1e-5,
        })
    }

    #[inline]
    pub fn forward_inplace(&self, x: &mut [f32]) {
        debug_assert_eq!(x.len(), self.dim);
        let n = self.dim as f32;
        let mean: f32 = x.iter().sum::<f32>() / n;
        let var: f32 = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / n;
        let inv_std = 1.0 / (var + self.eps).sqrt();
        for i in 0..self.dim {
            x[i] = (x[i] - mean) * inv_std * self.weight[i] + self.bias[i];
        }
    }
}

#[derive(Debug, Clone)]
pub struct Conv2dLayer {
    pub out_ch: usize,
    pub in_ch: usize,
    pub k: usize,
    pub stride: usize,
    pub pad: usize,
    pub dilation: usize,
    /// `[out_ch, in_ch, k, k]` (matches PyTorch `nn.Conv2d.weight`)
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

impl Conv2dLayer {
    pub fn from_store(store: &WeightStore, prefix: &str, stride: usize, pad: usize) -> Result<Self> {
        Self::from_store_dilated(store, prefix, stride, pad, 1)
    }

    pub fn from_store_dilated(
        store: &WeightStore,
        prefix: &str,
        stride: usize,
        pad: usize,
        dilation: usize,
    ) -> Result<Self> {
        let w = store.get(&format!("{}.weight", prefix))?;
        let b = store.get(&format!("{}.bias", prefix))?;
        anyhow::ensure!(w.shape.len() == 4 && w.shape[2] == w.shape[3]);
        Ok(Self {
            out_ch: w.shape[0],
            in_ch: w.shape[1],
            k: w.shape[2],
            stride,
            pad,
            dilation,
            weight: w.data.clone(),
            bias: b.data.clone(),
        })
    }

    /// Input shape `[in_ch, h, w]`, output shape `[out_ch, out_h, out_w]`.
    pub fn forward(&self, x: &[f32], h: usize, w: usize) -> (Vec<f32>, usize, usize) {
        let eff_k = self.dilation * (self.k - 1) + 1;
        let out_h = (h + 2 * self.pad - eff_k) / self.stride + 1;
        let out_w = (w + 2 * self.pad - eff_k) / self.stride + 1;
        let mut out = vec![0.0f32; self.out_ch * out_h * out_w];

        let k2 = self.k * self.k;
        let hw = h * w;
        let ohw = out_h * out_w;
        let dil = self.dilation as isize;

        for oc in 0..self.out_ch {
            let bval = self.bias[oc];
            let w_oc = &self.weight[oc * self.in_ch * k2..(oc + 1) * self.in_ch * k2];
            for oy in 0..out_h {
                let iy_base = (oy * self.stride) as isize - (self.pad as isize);
                for ox in 0..out_w {
                    let ix_base = (ox * self.stride) as isize - (self.pad as isize);
                    let mut acc = bval;
                    for ic in 0..self.in_ch {
                        let x_ic = &x[ic * hw..(ic + 1) * hw];
                        let w_ic = &w_oc[ic * k2..(ic + 1) * k2];
                        for ky in 0..self.k {
                            let iy = iy_base + (ky as isize) * dil;
                            if iy < 0 || iy >= h as isize {
                                continue;
                            }
                            let row_off = (iy as usize) * w;
                            let krow_off = ky * self.k;
                            for kx in 0..self.k {
                                let ix = ix_base + (kx as isize) * dil;
                                if ix < 0 || ix >= w as isize {
                                    continue;
                                }
                                acc += x_ic[row_off + (ix as usize)] * w_ic[krow_off + kx];
                            }
                        }
                    }
                    out[oc * ohw + oy * out_w + ox] = acc;
                }
            }
        }
        (out, out_h, out_w)
    }
}

#[inline]
pub fn silu_inplace(x: &mut [f32]) {
    for v in x.iter_mut() {
        let s = 1.0 / (1.0 + (-*v).exp());
        *v *= s;
    }
}

#[inline]
pub fn softmax_masked(logits: &[f32], mask: &[bool]) -> Vec<f32> {
    let mut max_v = f32::NEG_INFINITY;
    for (i, &l) in logits.iter().enumerate() {
        if mask[i] && l > max_v {
            max_v = l;
        }
    }
    if !max_v.is_finite() {
        let mut out = vec![0.0f32; logits.len()];
        if !out.is_empty() {
            out[0] = 1.0;
        }
        return out;
    }
    let mut probs = vec![0.0f32; logits.len()];
    let mut sum = 0.0f32;
    for (i, &l) in logits.iter().enumerate() {
        if mask[i] {
            let e = (l - max_v).exp();
            probs[i] = e;
            sum += e;
        }
    }
    if sum > 0.0 {
        for p in &mut probs {
            *p /= sum;
        }
    }
    probs
}
