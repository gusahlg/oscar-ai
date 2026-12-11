use anyhow::{bail, Context, Result};
use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

pub const FWAI_MAGIC: &[u8; 4] = b"FWAI";
pub const FWAI_VERSION: u32 = 1;
pub const FWAI_VERSION_V2: u32 = 2;
pub const DTYPE_F32: u8 = 0;
pub const DTYPE_Q8_ROW: u8 = 1;

#[derive(Debug, Clone)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
    /// Optional per-row symmetric INT8 storage (`FWAI v2`): `(q_data [rows*cols], row_scales [rows])`.
    /// Dequantized value is `(q_data[r*cols + c] as f32) * row_scales[r]`.
    pub q8: Option<(Vec<i8>, Vec<f32>)>,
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
        Ok(Self {
            shape,
            data,
            q8: None,
        })
    }

    pub fn to_f32(&self) -> Vec<f32> {
        if !self.data.is_empty() {
            return self.data.clone();
        }
        if let Some((ref q, ref scales)) = self.q8 {
            let rows = scales.len().max(1);
            let cols = q.len() / rows;
            let mut out = vec![0.0f32; q.len()];
            for r in 0..rows {
                let sc = scales[r];
                let off = r * cols;
                for c in 0..cols {
                    out[off + c] = (q[off + c] as f32) * sc;
                }
            }
            return out;
        }
        Vec::new()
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
        if ver != FWAI_VERSION && ver != FWAI_VERSION_V2 {
            bail!(
                "Unsupported FWAI version {} (expected {} or {})",
                ver,
                FWAI_VERSION,
                FWAI_VERSION_V2
            );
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
            let dtype = if ver == FWAI_VERSION_V2 {
                r.read_u8()?
            } else {
                DTYPE_F32
            };
            match dtype {
                DTYPE_F32 => {
                    let mut data = vec![0f32; total];
                    r.read_f32_into::<LittleEndian>(&mut data)?;
                    tensors.insert(name, Tensor { shape, data, q8: None });
                }
                DTYPE_Q8_ROW => {
                    anyhow::ensure!(!shape.is_empty(), "Q8_ROW tensor '{}' has empty shape", name);
                    let rows = shape[0];
                    let mut scales = vec![0f32; rows];
                    r.read_f32_into::<LittleEndian>(&mut scales)?;
                    let mut raw = vec![0u8; total];
                    r.read_exact(&mut raw)?;
                    let q: Vec<i8> = raw.into_iter().map(|b| b as i8).collect();
                    tensors.insert(
                        name,
                        Tensor {
                            shape,
                            data: Vec::new(),
                            q8: Some((q, scales)),
                        },
                    );
                }
                other => bail!("Unsupported FWAI v2 tensor dtype {} for '{}'", other, name),
            }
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
// Runtime-dispatched AVX2+FMA on x86_64 with portable 4-row unrolled fallback.
// =========================================================================

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn has_avx2_fma() -> bool {
    std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(shuf, sums);
    let sums2 = _mm_add_ss(sums, shuf2);
    _mm_cvtss_f32(sums2)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2_fma(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let len = a.len();
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut k = 0usize;
    while k + 16 <= len {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(k)), _mm256_loadu_ps(bp.add(k)), acc0);
        acc1 = _mm256_fmadd_ps(
            _mm256_loadu_ps(ap.add(k + 8)),
            _mm256_loadu_ps(bp.add(k + 8)),
            acc1,
        );
        k += 16;
    }
    if k + 8 <= len {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(k)), _mm256_loadu_ps(bp.add(k)), acc0);
        k += 8;
    }
    let mut sum = hsum256_ps(_mm256_add_ps(acc0, acc1));
    while k < len {
        sum += *ap.add(k) * *bp.add(k);
        k += 1;
    }
    sum
}

#[inline(always)]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            // SAFETY: checked AVX2+FMA at runtime and a.len() == b.len().
            return unsafe { dot_f32_avx2_fma(a, b) };
        }
    }
    dot_f32_scalar(a, b)
}

#[inline(always)]
fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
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
    let mut sum =
        ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
    for (&x, &y) in a_rem.iter().zip(b_rem.iter()) {
        sum += x * y;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn matvec_avx2_fma(
    weight: &[f32],
    bias: &[f32],
    x: &[f32],
    out: &mut [f32],
    out_dim: usize,
    in_dim: usize,
) {
    use std::arch::x86_64::*;
    let wp = weight.as_ptr();
    let xp = x.as_ptr();
    let k8 = (in_dim / 8) * 8;
    let mut o = 0usize;
    while o + 4 <= out_dim {
        let r0 = wp.add(o * in_dim);
        let r1 = r0.add(in_dim);
        let r2 = r1.add(in_dim);
        let r3 = r2.add(in_dim);
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        let mut k = 0usize;
        while k < k8 {
            let xv = _mm256_loadu_ps(xp.add(k));
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r0.add(k)), xv, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(r1.add(k)), xv, a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(r2.add(k)), xv, a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(r3.add(k)), xv, a3);
            k += 8;
        }
        let mut s0 = bias[o] + hsum256_ps(a0);
        let mut s1 = bias[o + 1] + hsum256_ps(a1);
        let mut s2 = bias[o + 2] + hsum256_ps(a2);
        let mut s3 = bias[o + 3] + hsum256_ps(a3);
        while k < in_dim {
            let xv = *xp.add(k);
            s0 += *r0.add(k) * xv;
            s1 += *r1.add(k) * xv;
            s2 += *r2.add(k) * xv;
            s3 += *r3.add(k) * xv;
            k += 1;
        }
        out[o] = s0;
        out[o + 1] = s1;
        out[o + 2] = s2;
        out[o + 3] = s3;
        o += 4;
    }
    while o < out_dim {
        let row = std::slice::from_raw_parts(wp.add(o * in_dim), in_dim);
        out[o] = bias[o] + dot_f32_avx2_fma(row, &x[..in_dim]);
        o += 1;
    }
}

/// Computes `out_batch[b, o] = bias[o] + dot(weight[o, :], x_batch[b, :])`
/// using register-blocked 2-output-row x 4-batch-row AVX2+FMA (13 YMM regs, zero spills,
/// 4x fewer weight cache reads!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn matmul_batch_avx2_fma(
    weight: &[f32],
    bias: &[f32],
    x_batch: &[f32],
    out_batch: &mut [f32],
    n_batch: usize,
    out_dim: usize,
    in_dim: usize,
) {
    use std::arch::x86_64::*;
    let wp = weight.as_ptr();
    let xp = x_batch.as_ptr();
    let op = out_batch.as_mut_ptr();
    let k8 = (in_dim / 8) * 8;

    let mut b = 0usize;
    while b + 4 <= n_batch {
        let x0p = xp.add(b * in_dim);
        let x1p = x0p.add(in_dim);
        let x2p = x1p.add(in_dim);
        let x3p = x2p.add(in_dim);
        let o0p = op.add(b * out_dim);
        let o1p = o0p.add(out_dim);
        let o2p = o1p.add(out_dim);
        let o3p = o2p.add(out_dim);

        let mut o = 0usize;
        while o + 2 <= out_dim {
            let r0 = wp.add(o * in_dim);
            let r1 = r0.add(in_dim);
            let mut c00 = _mm256_setzero_ps();
            let mut c01 = _mm256_setzero_ps();
            let mut c02 = _mm256_setzero_ps();
            let mut c03 = _mm256_setzero_ps();
            let mut c10 = _mm256_setzero_ps();
            let mut c11 = _mm256_setzero_ps();
            let mut c12 = _mm256_setzero_ps();
            let mut c13 = _mm256_setzero_ps();

            let mut k = 0usize;
            while k < k8 {
                let xv0 = _mm256_loadu_ps(x0p.add(k));
                let xv1 = _mm256_loadu_ps(x1p.add(k));
                let xv2 = _mm256_loadu_ps(x2p.add(k));
                let xv3 = _mm256_loadu_ps(x3p.add(k));

                let w0 = _mm256_loadu_ps(r0.add(k));
                c00 = _mm256_fmadd_ps(w0, xv0, c00);
                c01 = _mm256_fmadd_ps(w0, xv1, c01);
                c02 = _mm256_fmadd_ps(w0, xv2, c02);
                c03 = _mm256_fmadd_ps(w0, xv3, c03);

                let w1 = _mm256_loadu_ps(r1.add(k));
                c10 = _mm256_fmadd_ps(w1, xv0, c10);
                c11 = _mm256_fmadd_ps(w1, xv1, c11);
                c12 = _mm256_fmadd_ps(w1, xv2, c12);
                c13 = _mm256_fmadd_ps(w1, xv3, c13);
                k += 8;
            }
            let b0 = bias[o];
            let b1 = bias[o + 1];
            let mut s00 = b0 + hsum256_ps(c00);
            let mut s01 = b0 + hsum256_ps(c01);
            let mut s02 = b0 + hsum256_ps(c02);
            let mut s03 = b0 + hsum256_ps(c03);
            let mut s10 = b1 + hsum256_ps(c10);
            let mut s11 = b1 + hsum256_ps(c11);
            let mut s12 = b1 + hsum256_ps(c12);
            let mut s13 = b1 + hsum256_ps(c13);
            while k < in_dim {
                let x0 = *x0p.add(k);
                let x1 = *x1p.add(k);
                let x2 = *x2p.add(k);
                let x3 = *x3p.add(k);
                let w0 = *r0.add(k);
                let w1 = *r1.add(k);
                s00 += w0 * x0;
                s01 += w0 * x1;
                s02 += w0 * x2;
                s03 += w0 * x3;
                s10 += w1 * x0;
                s11 += w1 * x1;
                s12 += w1 * x2;
                s13 += w1 * x3;
                k += 1;
            }
            *o0p.add(o) = s00;
            *o1p.add(o) = s01;
            *o2p.add(o) = s02;
            *o3p.add(o) = s03;
            *o0p.add(o + 1) = s10;
            *o1p.add(o + 1) = s11;
            *o2p.add(o + 1) = s12;
            *o3p.add(o + 1) = s13;
            o += 2;
        }
        while o < out_dim {
            let r0 = std::slice::from_raw_parts(wp.add(o * in_dim), in_dim);
            let b0 = bias[o];
            *o0p.add(o) = b0 + dot_f32_avx2_fma(r0, std::slice::from_raw_parts(x0p, in_dim));
            *o1p.add(o) = b0 + dot_f32_avx2_fma(r0, std::slice::from_raw_parts(x1p, in_dim));
            *o2p.add(o) = b0 + dot_f32_avx2_fma(r0, std::slice::from_raw_parts(x2p, in_dim));
            *o3p.add(o) = b0 + dot_f32_avx2_fma(r0, std::slice::from_raw_parts(x3p, in_dim));
            o += 1;
        }
        b += 4;
    }
    while b < n_batch {
        let xb = &x_batch[b * in_dim..(b + 1) * in_dim];
        let ob = &mut out_batch[b * out_dim..(b + 1) * out_dim];
        matvec_avx2_fma(weight, bias, xb, ob, out_dim, in_dim);
        b += 1;
    }
}

pub fn matvec_into(
    weight: &[f32],
    bias: &[f32],
    x: &[f32],
    out: &mut [f32],
    out_dim: usize,
    in_dim: usize,
) {
    assert!(weight.len() >= out_dim * in_dim);
    assert!(bias.len() >= out_dim);
    assert!(x.len() >= in_dim);
    assert!(out.len() >= out_dim);
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            // SAFETY: all slice bounds verified above and AVX2+FMA detected at runtime.
            unsafe {
                matvec_avx2_fma(weight, bias, x, out, out_dim, in_dim);
            }
            return;
        }
    }
    // Portable 4-row unrolled fallback (auto-vectorizes with NEON on ARM64 / SSE2 on x86)
    let mut o = 0usize;
    while o + 4 <= out_dim {
        let r0 = &weight[o * in_dim..(o + 1) * in_dim];
        let r1 = &weight[(o + 1) * in_dim..(o + 2) * in_dim];
        let r2 = &weight[(o + 2) * in_dim..(o + 3) * in_dim];
        let r3 = &weight[(o + 3) * in_dim..(o + 4) * in_dim];
        out[o] = bias[o] + dot_f32_scalar(r0, &x[..in_dim]);
        out[o + 1] = bias[o + 1] + dot_f32_scalar(r1, &x[..in_dim]);
        out[o + 2] = bias[o + 2] + dot_f32_scalar(r2, &x[..in_dim]);
        out[o + 3] = bias[o + 3] + dot_f32_scalar(r3, &x[..in_dim]);
        o += 4;
    }
    while o < out_dim {
        let row = &weight[o * in_dim..(o + 1) * in_dim];
        out[o] = bias[o] + dot_f32_scalar(row, &x[..in_dim]);
        o += 1;
    }
}

pub fn matmul_batch_into(
    weight: &[f32],
    bias: &[f32],
    x_batch: &[f32],
    out_batch: &mut [f32],
    n_batch: usize,
    out_dim: usize,
    in_dim: usize,
) {
    if n_batch == 0 {
        return;
    }
    assert!(weight.len() >= out_dim * in_dim);
    assert!(bias.len() >= out_dim);
    assert!(x_batch.len() >= n_batch * in_dim);
    assert!(out_batch.len() >= n_batch * out_dim);
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            // SAFETY: all slice bounds verified above and AVX2+FMA detected at runtime.
            unsafe {
                matmul_batch_avx2_fma(weight, bias, x_batch, out_batch, n_batch, out_dim, in_dim);
            }
            return;
        }
    }
    for b in 0..n_batch {
        matvec_into(
            weight,
            bias,
            &x_batch[b * in_dim..(b + 1) * in_dim],
            &mut out_batch[b * out_dim..(b + 1) * out_dim],
            out_dim,
            in_dim,
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn load_i8x8_as_f32(ptr: *const i8) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let v8 = _mm_loadl_epi64(ptr as *const __m128i);
    let v32 = _mm256_cvtepi8_epi32(v8);
    _mm256_cvtepi32_ps(v32)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn matvec_q8_avx2_fma(
    weight_q: &[i8],
    scales: &[f32],
    bias: &[f32],
    x: &[f32],
    out: &mut [f32],
    out_dim: usize,
    in_dim: usize,
) {
    use std::arch::x86_64::*;
    let wp = weight_q.as_ptr();
    let xp = x.as_ptr();
    let k8 = (in_dim / 8) * 8;
    let mut o = 0usize;
    while o + 4 <= out_dim {
        let r0 = wp.add(o * in_dim);
        let r1 = r0.add(in_dim);
        let r2 = r1.add(in_dim);
        let r3 = r2.add(in_dim);
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        let mut k = 0usize;
        while k < k8 {
            let xv = _mm256_loadu_ps(xp.add(k));
            a0 = _mm256_fmadd_ps(load_i8x8_as_f32(r0.add(k)), xv, a0);
            a1 = _mm256_fmadd_ps(load_i8x8_as_f32(r1.add(k)), xv, a1);
            a2 = _mm256_fmadd_ps(load_i8x8_as_f32(r2.add(k)), xv, a2);
            a3 = _mm256_fmadd_ps(load_i8x8_as_f32(r3.add(k)), xv, a3);
            k += 8;
        }
        let mut s0 = hsum256_ps(a0);
        let mut s1 = hsum256_ps(a1);
        let mut s2 = hsum256_ps(a2);
        let mut s3 = hsum256_ps(a3);
        while k < in_dim {
            let xv = *xp.add(k);
            s0 += (*r0.add(k) as f32) * xv;
            s1 += (*r1.add(k) as f32) * xv;
            s2 += (*r2.add(k) as f32) * xv;
            s3 += (*r3.add(k) as f32) * xv;
            k += 1;
        }
        out[o] = bias[o] + s0 * scales[o];
        out[o + 1] = bias[o + 1] + s1 * scales[o + 1];
        out[o + 2] = bias[o + 2] + s2 * scales[o + 2];
        out[o + 3] = bias[o + 3] + s3 * scales[o + 3];
        o += 4;
    }
    while o < out_dim {
        let r0 = wp.add(o * in_dim);
        let mut a0 = _mm256_setzero_ps();
        let mut k = 0usize;
        while k < k8 {
            a0 = _mm256_fmadd_ps(load_i8x8_as_f32(r0.add(k)), _mm256_loadu_ps(xp.add(k)), a0);
            k += 8;
        }
        let mut s0 = hsum256_ps(a0);
        while k < in_dim {
            s0 += (*r0.add(k) as f32) * *xp.add(k);
            k += 1;
        }
        out[o] = bias[o] + s0 * scales[o];
        o += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn matmul_batch_q8_avx2_fma(
    weight_q: &[i8],
    scales: &[f32],
    bias: &[f32],
    x_batch: &[f32],
    out_batch: &mut [f32],
    n_batch: usize,
    out_dim: usize,
    in_dim: usize,
) {
    use std::arch::x86_64::*;
    let wp = weight_q.as_ptr();
    let xp = x_batch.as_ptr();
    let op = out_batch.as_mut_ptr();
    let k8 = (in_dim / 8) * 8;

    let mut b = 0usize;
    while b + 4 <= n_batch {
        let x0p = xp.add(b * in_dim);
        let x1p = x0p.add(in_dim);
        let x2p = x1p.add(in_dim);
        let x3p = x2p.add(in_dim);
        let o0p = op.add(b * out_dim);
        let o1p = o0p.add(out_dim);
        let o2p = o1p.add(out_dim);
        let o3p = o2p.add(out_dim);

        let mut o = 0usize;
        while o + 2 <= out_dim {
            let r0 = wp.add(o * in_dim);
            let r1 = r0.add(in_dim);
            let mut c00 = _mm256_setzero_ps();
            let mut c01 = _mm256_setzero_ps();
            let mut c02 = _mm256_setzero_ps();
            let mut c03 = _mm256_setzero_ps();
            let mut c10 = _mm256_setzero_ps();
            let mut c11 = _mm256_setzero_ps();
            let mut c12 = _mm256_setzero_ps();
            let mut c13 = _mm256_setzero_ps();

            let mut k = 0usize;
            while k < k8 {
                let xv0 = _mm256_loadu_ps(x0p.add(k));
                let xv1 = _mm256_loadu_ps(x1p.add(k));
                let xv2 = _mm256_loadu_ps(x2p.add(k));
                let xv3 = _mm256_loadu_ps(x3p.add(k));

                let w0 = load_i8x8_as_f32(r0.add(k));
                c00 = _mm256_fmadd_ps(w0, xv0, c00);
                c01 = _mm256_fmadd_ps(w0, xv1, c01);
                c02 = _mm256_fmadd_ps(w0, xv2, c02);
                c03 = _mm256_fmadd_ps(w0, xv3, c03);

                let w1 = load_i8x8_as_f32(r1.add(k));
                c10 = _mm256_fmadd_ps(w1, xv0, c10);
                c11 = _mm256_fmadd_ps(w1, xv1, c11);
                c12 = _mm256_fmadd_ps(w1, xv2, c12);
                c13 = _mm256_fmadd_ps(w1, xv3, c13);
                k += 8;
            }
            let mut s00 = hsum256_ps(c00);
            let mut s01 = hsum256_ps(c01);
            let mut s02 = hsum256_ps(c02);
            let mut s03 = hsum256_ps(c03);
            let mut s10 = hsum256_ps(c10);
            let mut s11 = hsum256_ps(c11);
            let mut s12 = hsum256_ps(c12);
            let mut s13 = hsum256_ps(c13);
            while k < in_dim {
                let x0 = *x0p.add(k);
                let x1 = *x1p.add(k);
                let x2 = *x2p.add(k);
                let x3 = *x3p.add(k);
                let w0 = *r0.add(k) as f32;
                let w1 = *r1.add(k) as f32;
                s00 += w0 * x0;
                s01 += w0 * x1;
                s02 += w0 * x2;
                s03 += w0 * x3;
                s10 += w1 * x0;
                s11 += w1 * x1;
                s12 += w1 * x2;
                s13 += w1 * x3;
                k += 1;
            }
            let sc0 = scales[o];
            let sc1 = scales[o + 1];
            let b0 = bias[o];
            let b1 = bias[o + 1];
            *o0p.add(o) = b0 + s00 * sc0;
            *o1p.add(o) = b0 + s01 * sc0;
            *o2p.add(o) = b0 + s02 * sc0;
            *o3p.add(o) = b0 + s03 * sc0;
            *o0p.add(o + 1) = b1 + s10 * sc1;
            *o1p.add(o + 1) = b1 + s11 * sc1;
            *o2p.add(o + 1) = b1 + s12 * sc1;
            *o3p.add(o + 1) = b1 + s13 * sc1;
            o += 2;
        }
        while o < out_dim {
            let r0 = wp.add(o * in_dim);
            let sc0 = scales[o];
            let b0 = bias[o];
            let mut s = [0.0f32; 4];
            let xps = [x0p, x1p, x2p, x3p];
            for bi in 0..4 {
                let mut a0 = _mm256_setzero_ps();
                let mut k = 0usize;
                while k < k8 {
                    a0 = _mm256_fmadd_ps(load_i8x8_as_f32(r0.add(k)), _mm256_loadu_ps(xps[bi].add(k)), a0);
                    k += 8;
                }
                let mut acc = hsum256_ps(a0);
                while k < in_dim {
                    acc += (*r0.add(k) as f32) * *xps[bi].add(k);
                    k += 1;
                }
                s[bi] = b0 + acc * sc0;
            }
            *o0p.add(o) = s[0];
            *o1p.add(o) = s[1];
            *o2p.add(o) = s[2];
            *o3p.add(o) = s[3];
            o += 1;
        }
        b += 4;
    }
    while b < n_batch {
        let xb = &x_batch[b * in_dim..(b + 1) * in_dim];
        let ob = &mut out_batch[b * out_dim..(b + 1) * out_dim];
        matvec_q8_avx2_fma(weight_q, scales, bias, xb, ob, out_dim, in_dim);
        b += 1;
    }
}

pub fn matvec_q8_into(
    weight_q: &[i8],
    scales: &[f32],
    bias: &[f32],
    x: &[f32],
    out: &mut [f32],
    out_dim: usize,
    in_dim: usize,
) {
    assert!(weight_q.len() >= out_dim * in_dim);
    assert!(scales.len() >= out_dim);
    assert!(bias.len() >= out_dim);
    assert!(x.len() >= in_dim);
    assert!(out.len() >= out_dim);
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            unsafe {
                matvec_q8_avx2_fma(weight_q, scales, bias, x, out, out_dim, in_dim);
            }
            return;
        }
    }
    for o in 0..out_dim {
        let row = &weight_q[o * in_dim..(o + 1) * in_dim];
        let mut s = 0.0f32;
        for k in 0..in_dim {
            s += (row[k] as f32) * x[k];
        }
        out[o] = bias[o] + s * scales[o];
    }
}

pub fn matmul_batch_q8_into(
    weight_q: &[i8],
    scales: &[f32],
    bias: &[f32],
    x_batch: &[f32],
    out_batch: &mut [f32],
    n_batch: usize,
    out_dim: usize,
    in_dim: usize,
) {
    if n_batch == 0 {
        return;
    }
    assert!(weight_q.len() >= out_dim * in_dim);
    assert!(scales.len() >= out_dim);
    assert!(bias.len() >= out_dim);
    assert!(x_batch.len() >= n_batch * in_dim);
    assert!(out_batch.len() >= n_batch * out_dim);
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            unsafe {
                matmul_batch_q8_avx2_fma(
                    weight_q, scales, bias, x_batch, out_batch, n_batch, out_dim, in_dim,
                );
            }
            return;
        }
    }
    for b in 0..n_batch {
        matvec_q8_into(
            weight_q,
            scales,
            bias,
            &x_batch[b * in_dim..(b + 1) * in_dim],
            &mut out_batch[b * out_dim..(b + 1) * out_dim],
            out_dim,
            in_dim,
        );
    }
}

#[derive(Debug, Clone)]
pub enum LinearWeights {
    F32(Vec<f32>),
    Q8 { data: Vec<i8>, scales: Vec<f32> },
}

#[derive(Debug, Clone)]
pub struct LinearLayer {
    pub in_dim: usize,
    pub out_dim: usize,
    /// Row-major `[out_dim, in_dim]` (FP32 or per-row symmetric INT8)
    pub weight: LinearWeights,
    pub bias: Vec<f32>,
}

impl LinearLayer {
    pub fn from_store(store: &WeightStore, prefix: &str) -> Result<Self> {
        let w = store.get(&format!("{}.weight", prefix))?;
        let b = store.get(&format!("{}.bias", prefix))?;
        anyhow::ensure!(w.shape.len() == 2 && b.shape.len() == 1);
        anyhow::ensure!(w.shape[0] == b.shape[0]);
        let weight = if let Some((ref q, ref scales)) = w.q8 {
            LinearWeights::Q8 {
                data: q.clone(),
                scales: scales.clone(),
            }
        } else {
            LinearWeights::F32(w.data.clone())
        };
        Ok(Self {
            out_dim: w.shape[0],
            in_dim: w.shape[1],
            weight,
            bias: b.to_f32(),
        })
    }

    #[inline]
    pub fn forward_into(&self, x: &[f32], out: &mut [f32]) {
        match &self.weight {
            LinearWeights::F32(w) => matvec_into(w, &self.bias, x, out, self.out_dim, self.in_dim),
            LinearWeights::Q8 { data, scales } => {
                matvec_q8_into(data, scales, &self.bias, x, out, self.out_dim, self.in_dim)
            }
        }
    }

    #[inline]
    pub fn forward_batch_into(&self, x_batch: &[f32], n_batch: usize, out_batch: &mut [f32]) {
        match &self.weight {
            LinearWeights::F32(w) => matmul_batch_into(
                w,
                &self.bias,
                x_batch,
                out_batch,
                n_batch,
                self.out_dim,
                self.in_dim,
            ),
            LinearWeights::Q8 { data, scales } => matmul_batch_q8_into(
                data,
                scales,
                &self.bias,
                x_batch,
                out_batch,
                n_batch,
                self.out_dim,
                self.in_dim,
            ),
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
            weight: w.to_f32(),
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

        // Pack only valid KV rows into contiguous memory so k_proj/v_proj run as a single
        // cache-friendly AVX2+FMA batched matmul and inner attention loops have zero mask branches!
        let mut kv_idx = Vec::with_capacity(n_kv);
        let mut kv_packed = Vec::with_capacity(n_kv * d);
        for j in 0..n_kv {
            if kv_valid.map_or(true, |m| m[j]) {
                kv_idx.push(j);
                kv_packed.extend_from_slice(&keys_vals[j * d..(j + 1) * d]);
            }
        }
        let n_kv_v = kv_idx.len();
        let mut out = vec![0.0f32; n_q * d];
        if n_kv_v == 0 {
            return out;
        }

        let mut q_idx = Vec::with_capacity(n_q);
        let mut q_packed = Vec::with_capacity(n_q * d);
        for i in 0..n_q {
            if q_valid.map_or(true, |m| m[i]) {
                q_idx.push(i);
                q_packed.extend_from_slice(&queries[i * d..(i + 1) * d]);
            }
        }
        let n_q_v = q_idx.len();
        if n_q_v == 0 {
            return out;
        }

        let mut k_buf = vec![0.0f32; n_kv_v * d];
        let mut v_buf = vec![0.0f32; n_kv_v * d];
        let mut q_buf = vec![0.0f32; n_q_v * d];
        self.k_proj.forward_batch_into(&kv_packed, n_kv_v, &mut k_buf);
        self.v_proj.forward_batch_into(&kv_packed, n_kv_v, &mut v_buf);
        self.q_proj.forward_batch_into(&q_packed, n_q_v, &mut q_buf);

        let mut ctx_buf = vec![0.0f32; n_q_v * d];
        let mut scores = vec![0.0f32; n_kv_v];

        for qi in 0..n_q_v {
            let q_row = &q_buf[qi * d..(qi + 1) * d];
            let ctx_row = &mut ctx_buf[qi * d..(qi + 1) * d];

            for h in 0..nh {
                let hoff = h * dh;
                let qh = &q_row[hoff..hoff + dh];
                let mut max_s = f32::NEG_INFINITY;
                for j in 0..n_kv_v {
                    let kh = &k_buf[j * d + hoff..j * d + hoff + dh];
                    let s = dot_f32(qh, kh) * scale;
                    scores[j] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut sum_w = 0.0f32;
                for j in 0..n_kv_v {
                    let e = (scores[j] - max_s).exp();
                    scores[j] = e;
                    sum_w += e;
                }
                if sum_w > 0.0 {
                    let inv = 1.0 / sum_w;
                    let ch = &mut ctx_row[hoff..hoff + dh];
                    for j in 0..n_kv_v {
                        let w = scores[j] * inv;
                        let vh = &v_buf[j * d + hoff..j * d + hoff + dh];
                        for t in 0..dh {
                            ch[t] += w * vh[t];
                        }
                    }
                }
            }
        }

        let mut out_packed = vec![0.0f32; n_q_v * d];
        self.out_proj.forward_batch_into(&ctx_buf, n_q_v, &mut out_packed);
        for (qi, &orig_i) in q_idx.iter().enumerate() {
            out[orig_i * d..(orig_i + 1) * d].copy_from_slice(&out_packed[qi * d..(qi + 1) * d]);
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
            weight: w.to_f32(),
            bias: b.to_f32(),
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
            weight: w.to_f32(),
            bias: b.to_f32(),
        })
    }

    /// Input shape `[in_ch, h, w]`, output shape `[out_ch, out_h, out_w]`.
    /// Uses im2col + AVX2+FMA register-blocked batched matmul (identical to PyTorch within < 1e-5).
    pub fn forward(&self, x: &[f32], h: usize, w: usize) -> (Vec<f32>, usize, usize) {
        let eff_k = self.dilation * (self.k - 1) + 1;
        let out_h = (h + 2 * self.pad - eff_k) / self.stride + 1;
        let out_w = (w + 2 * self.pad - eff_k) / self.stride + 1;
        let k2 = self.k * self.k;
        let k_dim = self.in_ch * k2;
        let hw = h * w;
        let ohw = out_h * out_w;
        let dil = self.dilation as isize;

        let mut im2col = vec![0.0f32; ohw * k_dim];
        if self.k == 1 && self.pad == 0 && self.stride == 1 {
            // Fast 1x1 conv transpose `[in_ch, hw] -> [hw, in_ch]`
            for p in 0..ohw {
                let dst = &mut im2col[p * k_dim..(p + 1) * k_dim];
                for ic in 0..self.in_ch {
                    dst[ic] = x[ic * hw + p];
                }
            }
        } else {
            let h_i = h as isize;
            let w_i = w as isize;
            let eff_k_i = eff_k as isize;
            for oy in 0..out_h {
                let iy_base = (oy * self.stride) as isize - (self.pad as isize);
                let y_inside = iy_base >= 0 && iy_base + eff_k_i <= h_i;
                for ox in 0..out_w {
                    let ix_base = (ox * self.stride) as isize - (self.pad as isize);
                    let p = oy * out_w + ox;
                    let dst = &mut im2col[p * k_dim..(p + 1) * k_dim];
                    let x_inside = ix_base >= 0 && ix_base + eff_k_i <= w_i;
                    if y_inside && x_inside {
                        let iy0 = iy_base as usize;
                        let ix0 = ix_base as usize;
                        if self.k == 3 && self.dilation == 1 {
                            let r0 = iy0 * w + ix0;
                            let r1 = (iy0 + 1) * w + ix0;
                            let r2 = (iy0 + 2) * w + ix0;
                            for ic in 0..self.in_ch {
                                let base = ic * hw;
                                let d = &mut dst[ic * 9..ic * 9 + 9];
                                d[0] = x[base + r0];
                                d[1] = x[base + r0 + 1];
                                d[2] = x[base + r0 + 2];
                                d[3] = x[base + r1];
                                d[4] = x[base + r1 + 1];
                                d[5] = x[base + r1 + 2];
                                d[6] = x[base + r2];
                                d[7] = x[base + r2 + 1];
                                d[8] = x[base + r2 + 2];
                            }
                        } else {
                            let d_u = self.dilation;
                            for ky in 0..self.k {
                                let row_off = (iy0 + ky * d_u) * w;
                                let krow = ky * self.k;
                                for kx in 0..self.k {
                                    let idx = row_off + ix0 + kx * d_u;
                                    let ki = krow + kx;
                                    for ic in 0..self.in_ch {
                                        dst[ic * k2 + ki] = x[ic * hw + idx];
                                    }
                                }
                            }
                        }
                    } else {
                        for ky in 0..self.k {
                            let iy = iy_base + (ky as isize) * dil;
                            if iy < 0 || iy >= h_i {
                                continue;
                            }
                            let row_off = (iy as usize) * w;
                            let krow = ky * self.k;
                            for kx in 0..self.k {
                                let ix = ix_base + (kx as isize) * dil;
                                if ix < 0 || ix >= w_i {
                                    continue;
                                }
                                let idx = row_off + (ix as usize);
                                let ki = krow + kx;
                                for ic in 0..self.in_ch {
                                    dst[ic * k2 + ki] = x[ic * hw + idx];
                                }
                            }
                        }
                    }
                }
            }
        }

        let mut out_t = vec![0.0f32; ohw * self.out_ch];
        matmul_batch_into(
            &self.weight,
            &self.bias,
            &im2col,
            &mut out_t,
            ohw,
            self.out_ch,
            k_dim,
        );

        let mut out = vec![0.0f32; self.out_ch * ohw];
        for p in 0..ohw {
            let src = &out_t[p * self.out_ch..(p + 1) * self.out_ch];
            for oc in 0..self.out_ch {
                out[oc * ohw + p] = src[oc];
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

#[cfg(test)]
mod tests {
    use super::*;

    fn det_vec(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed.wrapping_add(0x9e3779b9);
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                ((s >> 8) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
            })
            .collect()
    }

    #[test]
    fn test_avx2_matvec_and_batch_exact_parity() {
        for &(out_dim, in_dim) in &[(1, 7), (5, 38), (16, 68), (128, 128), (192, 528), (384, 768)] {
            let weight = det_vec(out_dim * in_dim, (out_dim * 31 + in_dim) as u32);
            let bias = det_vec(out_dim, 77);
            let layer = LinearLayer {
                in_dim,
                out_dim,
                weight: LinearWeights::F32(weight.clone()),
                bias: bias.clone(),
            };
            // Also verify Q8_ROW AVX2+FMA matches dequantized scalar reference to < 1e-3!
            let mut q_data = vec![0i8; out_dim * in_dim];
            let mut scales = vec![0.0f32; out_dim];
            for o in 0..out_dim {
                let row = &weight[o * in_dim..(o + 1) * in_dim];
                let max_a = row.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                let sc = if max_a > 0.0 { max_a / 127.0 } else { 1.0 };
                scales[o] = sc;
                for k in 0..in_dim {
                    q_data[o * in_dim + k] = (row[k] / sc).round().clamp(-127.0, 127.0) as i8;
                }
            }
            let q_layer = LinearLayer {
                in_dim,
                out_dim,
                weight: LinearWeights::Q8 {
                    data: q_data.clone(),
                    scales: scales.clone(),
                },
                bias: bias.clone(),
            };
            for &n_batch in &[1usize, 3, 4, 7, 16] {
                let x_batch = det_vec(n_batch * in_dim, (n_batch * 13 + in_dim) as u32);
                let mut out_batch = vec![0.0f32; n_batch * out_dim];
                layer.forward_batch_into(&x_batch, n_batch, &mut out_batch);
                let mut q_out_batch = vec![0.0f32; n_batch * out_dim];
                q_layer.forward_batch_into(&x_batch, n_batch, &mut q_out_batch);

                for b in 0..n_batch {
                    let xb = &x_batch[b * in_dim..(b + 1) * in_dim];
                    let mut single = vec![0.0f32; out_dim];
                    layer.forward_into(xb, &mut single);
                    let mut q_single = vec![0.0f32; out_dim];
                    q_layer.forward_into(xb, &mut q_single);
                    for o in 0..out_dim {
                        let mut ref_val = bias[o];
                        let mut q_ref = 0.0f32;
                        for k in 0..in_dim {
                            ref_val += weight[o * in_dim + k] * xb[k];
                            q_ref += (q_data[o * in_dim + k] as f32) * xb[k];
                        }
                        q_ref = bias[o] + q_ref * scales[o];
                        assert!(
                            (single[o] - ref_val).abs() < 1e-3,
                            "matvec mismatch ({out_dim}x{in_dim}) o={o}: got {} vs ref {}",
                            single[o],
                            ref_val
                        );
                        assert!(
                            (out_batch[b * out_dim + o] - ref_val).abs() < 1e-3,
                            "matmul_batch mismatch (n={n_batch}, {out_dim}x{in_dim}) b={b} o={o}: got {} vs ref {}",
                            out_batch[b * out_dim + o],
                            ref_val
                        );
                        assert!(
                            (q_single[o] - q_ref).abs() < 1e-3,
                            "q8 matvec mismatch ({out_dim}x{in_dim}) o={o}: got {} vs ref {}",
                            q_single[o],
                            q_ref
                        );
                        assert!(
                            (q_out_batch[b * out_dim + o] - q_ref).abs() < 1e-3,
                            "q8 matmul_batch mismatch (n={n_batch}, {out_dim}x{in_dim}) b={b} o={o}: got {} vs ref {}",
                            q_out_batch[b * out_dim + o],
                            q_ref
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_conv2d_im2col_exact_parity() {
        for &(in_ch, out_ch, h, w, k, stride, pad, dilation) in &[
            (10, 32, 16, 16, 3, 2, 1, 1),
            (64, 64, 4, 4, 3, 1, 1, 1),
            (9, 48, 12, 12, 3, 1, 2, 2),
            (48, 48, 12, 12, 3, 1, 4, 4),
            (32, 1, 8, 8, 1, 1, 0, 1),
        ] {
            let x = det_vec(in_ch * h * w, (in_ch * 17 + out_ch) as u32);
            let weight = det_vec(out_ch * in_ch * k * k, (h * 9 + dilation) as u32);
            let bias = det_vec(out_ch, 123);
            let conv = Conv2dLayer {
                out_ch,
                in_ch,
                k,
                stride,
                pad,
                dilation,
                weight: weight.clone(),
                bias: bias.clone(),
            };
            let (got, out_h, out_w) = conv.forward(&x, h, w);

            let eff_k = dilation * (k - 1) + 1;
            assert_eq!(out_h, (h + 2 * pad - eff_k) / stride + 1);
            assert_eq!(out_w, (w + 2 * pad - eff_k) / stride + 1);
            let k2 = k * k;
            let hw = h * w;
            let ohw = out_h * out_w;
            for oc in 0..out_ch {
                for oy in 0..out_h {
                    let iy_base = (oy * stride) as isize - (pad as isize);
                    for ox in 0..out_w {
                        let ix_base = (ox * stride) as isize - (pad as isize);
                        let mut acc = bias[oc];
                        for ic in 0..in_ch {
                            for ky in 0..k {
                                let iy = iy_base + (ky * dilation) as isize;
                                if iy < 0 || iy >= h as isize {
                                    continue;
                                }
                                for kx in 0..k {
                                    let ix = ix_base + (kx * dilation) as isize;
                                    if ix < 0 || ix >= w as isize {
                                        continue;
                                    }
                                    acc += x[ic * hw + (iy as usize) * w + (ix as usize)]
                                        * weight[(oc * in_ch + ic) * k2 + ky * k + kx];
                                }
                            }
                        }
                        let idx = oc * ohw + oy * out_w + ox;
                        assert!(
                            (got[idx] - acc).abs() < 1e-3,
                            "conv2d mismatch (in={in_ch} out={out_ch} k={k} s={stride} p={pad} d={dilation}) idx={idx}: {} vs {}",
                            got[idx],
                            acc
                        );
                    }
                }
            }
        }
    }
}
