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
    pub fn forward(&self, x: &[f32]) -> Vec<f32> {
        debug_assert_eq!(x.len(), self.in_dim);
        let mut out = vec![0.0f32; self.out_dim];
        for o in 0..self.out_dim {
            let row = &self.weight[o * self.in_dim..(o + 1) * self.in_dim];
            let mut acc = self.bias[o];
            for i in 0..self.in_dim {
                acc += row[i] * x[i];
            }
            out[o] = acc;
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
    /// `[out_ch, in_ch, k, k]` (matches PyTorch `nn.Conv2d.weight`)
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

impl Conv2dLayer {
    pub fn from_store(store: &WeightStore, prefix: &str, stride: usize, pad: usize) -> Result<Self> {
        let w = store.get(&format!("{}.weight", prefix))?;
        let b = store.get(&format!("{}.bias", prefix))?;
        anyhow::ensure!(w.shape.len() == 4 && w.shape[2] == w.shape[3]);
        Ok(Self {
            out_ch: w.shape[0],
            in_ch: w.shape[1],
            k: w.shape[2],
            stride,
            pad,
            weight: w.data.clone(),
            bias: b.data.clone(),
        })
    }

    /// Input shape `[in_ch, h, w]`, output shape `[out_ch, out_h, out_w]`.
    pub fn forward(&self, x: &[f32], h: usize, w: usize) -> (Vec<f32>, usize, usize) {
        let out_h = (h + 2 * self.pad - self.k) / self.stride + 1;
        let out_w = (w + 2 * self.pad - self.k) / self.stride + 1;
        let mut out = vec![0.0f32; self.out_ch * out_h * out_w];

        let k2 = self.k * self.k;
        let hw = h * w;
        let ohw = out_h * out_w;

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
                            let iy = iy_base + ky as isize;
                            if iy < 0 || iy >= h as isize {
                                continue;
                            }
                            let row_off = (iy as usize) * w;
                            let krow_off = ky * self.k;
                            for kx in 0..self.k {
                                let ix = ix_base + kx as isize;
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
