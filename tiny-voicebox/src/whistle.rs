//! Cactus Whistle (`Cactus-Compute/whistle`, 16.9 MB `.cact`, 7 languages, Apache 2.0)
//! pure-Rust speech-to-text engine powered by Hugging Face `candle` (Metal / CUDA / CPU).
//!
//! Reads the self-contained Needle 3 `.cact` archive directly (weights + mel filterbank +
//! SentencePiece BPE tokenizer in one 16.9 MB file), unpacks Hadamard-rotated CQ2/CQ4 weights
//! via Fast Walsh-Hadamard Transform, keeps the large Engram tables compressed in CQ2 (~5 MB)
//! with on-the-fly 4-row decode lookup, and executes the full mHC 4-lane Conformer encoder +
//! 8-layer Engram/Hadamard/GQA Transformer decoder natively on Metal, CUDA, or CPU.

use std::fs;
use std::path::Path;

use anyhow::{anyhow, bail, ensure, Context, Result};
use candle_core::{Device, IndexOp, Tensor, D};
use candle_nn::ops::{rms_norm, sigmoid, silu, softmax_last_dim};
use candle_nn::rotary_emb::rope;

use crate::stt::{
    depthwise_conv1d_same, depthwise_conv2d_3x3_s2, hann_window_symmetric, rfft_power_512,
    split_audio_chunks_energy, SttOptions, TranscriptResult, STT_SAMPLE_RATE,
};

pub const WHISTLE_CACT_FILENAME: &str = "whistle.cact";
pub const WHISTLE_LANGUAGES: &[&str] = &["en", "de", "fr", "es", "it", "nl", "pl"];

const CACT_TAG: u32 = 0x05E12A84;
const AUDIO_MANIFEST_MAGIC: f32 = 3246.0;
const DTYPE_FP16: u8 = 1;
const DTYPE_FP32: u8 = 2;
const DTYPE_CQ: u8 = 3;
const DTYPE_RAW: u8 = 4;
const TERNARY_RECORD_BITS: u32 = 5;

const TK_UNKNOWN: u8 = 1;
const TK_CONTROL: u8 = 2;
const TK_USER_DEFINED: u8 = 3;
const TK_BYTE: u8 = 4;

const ENGRAM_SEED: u32 = 0x9E37_79B9;
const ENGRAM_PRIME: u32 = 0x0100_0193;
const RMS_EPS: f32 = 1e-6;
const LOG_ZERO_GUARD: f32 = 5.960_464_5e-8; // 2^-24

// --------------------------------------------------------------------------- Low-level Binary & CQ Helpers

#[inline]
fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let mant = (bits & 0x03ff) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal f16: (-1)^s * 2^-14 * (mant / 1024)
        let val = (mant as f32) * (2.0f32).powi(-24);
        return if sign != 0 { -val } else { val };
    }
    if exp == 31 {
        let f_bits = sign | (0xff << 23) | (mant << 13);
        return f32::from_bits(f_bits);
    }
    let f_exp = exp + 112; // 127 - 15
    f32::from_bits(sign | (f_exp << 23) | (mant << 13))
}

#[inline]
fn read_u16_le(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

#[inline]
fn read_u32_le(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

#[inline]
fn read_u64_le(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        b[off],
        b[off + 1],
        b[off + 2],
        b[off + 3],
        b[off + 4],
        b[off + 5],
        b[off + 6],
        b[off + 7],
    ])
}

#[inline]
fn read_f32_le(b: &[u8], off: usize) -> f32 {
    f32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

/// Normalized in-place Walsh-Hadamard transform (`v @ H` where `H = H_n / sqrt(n)`).
#[inline]
fn fwht_normalized_inplace(buf: &mut [f32]) {
    let n = buf.len();
    debug_assert!(n.is_power_of_two());
    let mut h = 1usize;
    while h < n {
        let mut i = 0usize;
        while i < n {
            for j in i..i + h {
                let x = buf[j];
                let y = buf[j + h];
                buf[j] = x + y;
                buf[j + h] = x - y;
            }
            i += h << 1;
        }
        h <<= 1;
    }
    let inv = 1.0f32 / (n as f32).sqrt();
    for v in buf.iter_mut() {
        *v *= inv;
    }
}

struct Codebooks {
    cb2: Vec<f32>,
    cb3: Vec<f32>,
    cb4: Vec<f32>,
}

impl Codebooks {
    fn from_slice(raw: &[f32]) -> Result<Self> {
        ensure!(
            raw.len() >= 28,
            "Unexpected .cact codebook length {} (expected >= 28)",
            raw.len()
        );
        Ok(Self {
            cb2: raw[0..4].to_vec(),
            cb3: raw[4..12].to_vec(),
            cb4: raw[12..28].to_vec(),
        })
    }

    fn resolve(&self, bits: u32, group: usize) -> Result<Vec<f32>> {
        match bits {
            1 => {
                let c = (2.0f32 / std::f32::consts::PI).sqrt() / (group as f32).sqrt();
                Ok(vec![-c, c])
            }
            2 => Ok(self.cb2.clone()),
            3 => Ok(self.cb3.clone()),
            4 => Ok(self.cb4.clone()),
            TERNARY_RECORD_BITS => {
                let c = 1.224_006_4f32 / (group as f32).sqrt();
                Ok(vec![-c, 0.0, c])
            }
            other => bail!("Unsupported CQ bit width {other}"),
        }
    }
}

#[inline]
fn packed_row_bytes(in_pad: usize, bits: u32) -> usize {
    let eff_bits = if bits == TERNARY_RECORD_BITS { 2 } else { bits as usize };
    in_pad * eff_bits / 8
}

fn unpack_cq_row_into(
    row_packed: &[u8],
    row_norms_bytes: &[u8],
    in_dim: usize,
    group: usize,
    bits: u32,
    cb: &[f32],
    tmp_group: &mut [f32],
    out_row: &mut [f32],
) {
    let eff_bits = if bits == TERNARY_RECORD_BITS { 2usize } else { bits as usize };
    let mask = (1u64 << eff_bits) - 1;
    let in_pad = ((in_dim + group - 1) / group) * group;
    let n_groups = in_pad / group;
    let chunks_per_group = group / 8;

    for g in 0..n_groups {
        let norm = f16_to_f32(read_u16_le(row_norms_bytes, g * 2));
        for c in 0..chunks_per_group {
            let chunk_idx = g * chunks_per_group + c;
            let byte_off = chunk_idx * eff_bits;
            let mut word = 0u64;
            for b in 0..eff_bits {
                word |= (row_packed[byte_off + b] as u64) << (8 * b);
            }
            for i in 0..8 {
                let raw_idx = ((word >> (i * eff_bits)) & mask) as usize;
                let idx = if bits == TERNARY_RECORD_BITS {
                    if raw_idx == 3 { 0 } else { raw_idx + 1 }
                } else {
                    raw_idx
                };
                tmp_group[c * 8 + i] = cb[idx] * norm;
            }
        }
        fwht_normalized_inplace(&mut tmp_group[..group]);
        let dst_start = g * group;
        let copy_len = in_dim.saturating_sub(dst_start).min(group);
        if copy_len > 0 {
            out_row[dst_start..dst_start + copy_len].copy_from_slice(&tmp_group[..copy_len]);
        }
    }
}

/// Compact compressed CQ table (used for Whistle's 73,728 x 128 Engram tables so they occupy
/// only ~2.5 MB each instead of ~38 MB each and load instantaneously).
struct CompactCqTable {
    rows: usize,
    in_dim: usize,
    group: usize,
    bits: u32,
    row_packed_bytes: usize,
    row_norm_bytes: usize,
    cb: Vec<f32>,
    packed: Vec<u8>,
    norms: Vec<u8>,
}

impl CompactCqTable {
    fn from_blob(
        blob: &[u8],
        rows: usize,
        in_dim: usize,
        group: usize,
        bits: u32,
        cbs: &Codebooks,
    ) -> Result<Self> {
        let in_pad = ((in_dim + group - 1) / group) * group;
        let rpb = packed_row_bytes(in_pad, bits);
        let rnb = (in_pad / group) * 2;
        let n_packed = rows * rpb;
        let n_norms = rows * rnb;
        ensure!(
            blob.len() >= n_packed + n_norms,
            "Truncated CQ table blob: {} < {}",
            blob.len(),
            n_packed + n_norms
        );
        let cb = cbs.resolve(bits, group)?;
        Ok(Self {
            rows,
            in_dim,
            group,
            bits,
            row_packed_bytes: rpb,
            row_norm_bytes: rnb,
            cb,
            packed: blob[..n_packed].to_vec(),
            norms: blob[n_packed..n_packed + n_norms].to_vec(),
        })
    }

    fn decode_row(&self, row: usize, out: &mut [f32]) {
        debug_assert!(row < self.rows);
        let rp = &self.packed[row * self.row_packed_bytes..(row + 1) * self.row_packed_bytes];
        let rn = &self.norms[row * self.row_norm_bytes..(row + 1) * self.row_norm_bytes];
        let mut tmp = vec![0.0f32; self.group];
        unpack_cq_row_into(
            rp,
            rn,
            self.in_dim,
            self.group,
            self.bits,
            &self.cb,
            &mut tmp,
            out,
        );
    }
}

#[derive(Debug, Clone)]
struct CactRecord {
    dtype: u8,
    shape: Vec<usize>,
    offset: usize,
    nbytes: usize,
    group: usize,
    bits: u32,
}

impl CactRecord {
    fn blob<'a>(&self, raw: &'a [u8]) -> Result<&'a [u8]> {
        let end = self.offset.checked_add(self.nbytes).context("record offset overflow")?;
        ensure!(end <= raw.len(), "record extends past end of .cact file");
        Ok(&raw[self.offset..end])
    }

    fn unpack_f32(&self, raw: &[u8], cbs: &Codebooks) -> Result<Vec<f32>> {
        let blob = self.blob(raw)?;
        match self.dtype {
            DTYPE_FP16 => {
                let n: usize = self.shape.iter().product();
                ensure!(blob.len() >= n * 2, "Truncated FP16 tensor");
                let mut out = Vec::with_capacity(n);
                for i in 0..n {
                    out.push(f16_to_f32(read_u16_le(blob, i * 2)));
                }
                Ok(out)
            }
            DTYPE_FP32 => {
                let n: usize = self.shape.iter().product();
                ensure!(blob.len() >= n * 4, "Truncated FP32 tensor");
                let mut out = Vec::with_capacity(n);
                for i in 0..n {
                    out.push(read_f32_le(blob, i * 4));
                }
                Ok(out)
            }
            DTYPE_CQ => {
                ensure!(self.shape.len() == 2, "Expected 2D CQ tensor, got {:?}", self.shape);
                let out_dim = self.shape[0];
                let in_dim = self.shape[1];
                let group = self.group;
                let in_pad = ((in_dim + group - 1) / group) * group;
                let rpb = packed_row_bytes(in_pad, self.bits);
                let rnb = (in_pad / group) * 2;
                let n_packed = out_dim * rpb;
                ensure!(
                    blob.len() >= n_packed + out_dim * rnb,
                    "Truncated CQ tensor: {} < {}",
                    blob.len(),
                    n_packed + out_dim * rnb
                );
                let cb = cbs.resolve(self.bits, group)?;
                let mut out = vec![0.0f32; out_dim * in_dim];
                let mut tmp = vec![0.0f32; group];
                for r in 0..out_dim {
                    let rp = &blob[r * rpb..(r + 1) * rpb];
                    let rn = &blob[n_packed + r * rnb..n_packed + (r + 1) * rnb];
                    unpack_cq_row_into(
                        rp,
                        rn,
                        in_dim,
                        group,
                        self.bits,
                        &cb,
                        &mut tmp,
                        &mut out[r * in_dim..(r + 1) * in_dim],
                    );
                }
                Ok(out)
            }
            other => bail!("Cannot unpack dtype {other} as f32"),
        }
    }
}

// --------------------------------------------------------------------------- Embedded Tokenizer

struct WhistleTokenizer {
    pieces: Vec<String>,
    types: Vec<u8>,
    pad_id: u32,
    eos_id: u32,
    bos_id: u32,
    add_dummy_prefix: bool,
    languages: Vec<(String, u32)>,
}

impl WhistleTokenizer {
    fn from_raw_blob(blob: &[u8]) -> Result<Self> {
        ensure!(blob.len() >= 24, "Truncated Whistle tokenizer blob");
        let n_pieces = read_u32_le(blob, 0) as usize;
        let pad_id = read_u32_le(blob, 4);
        let eos_id = read_u32_le(blob, 8);
        let bos_id = read_u32_le(blob, 12);
        let _unk_id = read_u32_le(blob, 16);
        let add_dummy_prefix = blob[20] != 0;
        let _byte_fb = blob[21] != 0;

        let mut off = 24usize;
        let mut pieces = Vec::with_capacity(n_pieces);
        let mut types = Vec::with_capacity(n_pieces);
        let mut languages = Vec::new();
        for id in 0..n_pieces {
            ensure!(off + 7 <= blob.len(), "Truncated tokenizer piece {id}");
            let _score = read_f32_le(blob, off);
            let tp = blob[off + 4];
            let ln = read_u16_le(blob, off + 5) as usize;
            off += 7;
            ensure!(off + ln <= blob.len(), "Truncated tokenizer surface {id}");
            let surface = String::from_utf8_lossy(&blob[off..off + ln]).into_owned();
            off += ln;
            if tp == TK_USER_DEFINED && surface.starts_with("<|") && surface.ends_with("|>") {
                let code = &surface[2..surface.len() - 2];
                // Skip chat markers like <|im_start|> / <|im_end|>; language codes are short tags at end of vocab.
                if WHISTLE_LANGUAGES.contains(&code) || (code.len() <= 3 && code.chars().all(|c| c.is_ascii_lowercase())) {
                    languages.push((code.to_string(), id as u32));
                }
            }
            pieces.push(surface);
            types.push(tp);
        }
        Ok(Self {
            pieces,
            types,
            pad_id,
            eos_id,
            bos_id,
            add_dummy_prefix,
            languages,
        })
    }

    fn decode(&self, ids: &[u32]) -> String {
        let mut buf: Vec<u8> = Vec::with_capacity(ids.len() * 6);
        for &id in ids {
            let idx = id as usize;
            if idx >= self.pieces.len() {
                continue;
            }
            let tp = self.types[idx];
            if tp == TK_BYTE {
                let s = &self.pieces[idx];
                if s.len() >= 6 && s.starts_with("<0x") && s.ends_with('>') {
                    if let Ok(b) = u8::from_str_radix(&s[3..5], 16) {
                        buf.push(b);
                    }
                }
            } else if tp == TK_CONTROL || tp == TK_UNKNOWN || tp == TK_USER_DEFINED {
                continue;
            } else {
                buf.extend_from_slice(self.pieces[idx].as_bytes());
            }
        }
        let text = String::from_utf8_lossy(&buf).replace('\u{2581}', " ");
        if self.add_dummy_prefix {
            text.strip_prefix(' ').unwrap_or(&text).trim().to_string()
        } else {
            text.trim().to_string()
        }
    }
}

// --------------------------------------------------------------------------- Model Submodules

struct Linear {
    w_t: Tensor, // (in, out) pre-transposed contiguous
}

impl Linear {
    fn from_out_in(data: Vec<f32>, out_dim: usize, in_dim: usize, dev: &Device) -> Result<Self> {
        let w = Tensor::from_vec(data, (out_dim, in_dim), dev)?;
        let w_t = w.t()?.contiguous()?;
        Ok(Self { w_t })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        Ok(x.broadcast_matmul(&self.w_t)?)
    }
}

struct ZcRmsNorm {
    eff_scale: Tensor, // 1.0 + scale
}

impl ZcRmsNorm {
    fn from_scale(mut scale: Vec<f32>, dev: &Device) -> Result<Self> {
        for v in &mut scale {
            *v += 1.0;
        }
        let n = scale.len();
        Ok(Self {
            eff_scale: Tensor::from_vec(scale, (n,), dev)?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        Ok(rms_norm(x, &self.eff_scale, RMS_EPS)?)
    }
}

struct HadamardMlp {
    d1: Tensor,
    d2: Tensor,
    b2: Tensor,
    d3: Tensor,
    d4: Tensor,
    w1a_t: Tensor, // (1, 16, 16)
    w1b: Tensor,   // (1, 32, 32)
    w2a_t: Tensor,
    w2b: Tensor,
    w3a_t: Tensor,
    w3b: Tensor,
    cond_v: Tensor, // (512, 8)
    cond_u: Tensor, // (8, 512)
}

impl HadamardMlp {
    fn kron_apply(z: &Tensor, a_t: &Tensor, b: &Tensor) -> Result<Tensor> {
        let (batch, seq, dim) = z.dims3()?;
        let n_tok = batch * seq;
        let z2 = z.reshape((n_tok, 16, 32))?;
        let tmp = z2.broadcast_matmul(b)?;
        let out = a_t.broadcast_matmul(&tmp)?;
        Ok(out.reshape((batch, seq, dim))?)
    }

    fn forward(&self, x: &Tensor, p1: &Tensor, p2: &Tensor) -> Result<Tensor> {
        // cond = 1 + softmax(x @ cond_v, -1) @ cond_u
        let cv = softmax_last_dim(&x.broadcast_matmul(&self.cond_v)?)?;
        let cond = (cv.broadcast_matmul(&self.cond_u)? + 1.0)?;

        let z = x.broadcast_mul(&self.d1)?;
        let z = Self::kron_apply(&z, &self.w1a_t, &self.w1b)?;
        let z = z.index_select(p1, 2)?;

        let z = silu(&z.broadcast_mul(&self.d2)?.mul(&cond)?.broadcast_add(&self.b2)?)?;
        let z = Self::kron_apply(&z, &self.w2a_t, &self.w2b)?;
        let z = z.index_select(p2, 2)?;

        let z = z.broadcast_mul(&self.d3)?;
        let z = Self::kron_apply(&z, &self.w3a_t, &self.w3b)?;
        Ok(z.broadcast_mul(&self.d4)?)
    }
}

struct MhcParams {
    a_pre: Vec<f32>,
    a_post: Vec<f32>,
    a_res: Vec<f32>,
    b_pre: Vec<Vec<f32>>,  // [L][lanes]
    b_post: Vec<Vec<f32>>, // [L][lanes]
    b_res: Vec<Vec<f32>>,  // [L][lanes * lanes]
    phi_pre: Vec<Linear>,  // [L]: (nC -> lanes)
    phi_post: Vec<Linear>, // [L]: (nC -> lanes)
    phi_res: Vec<Linear>,  // [L]: (nC -> lanes * lanes)
}

fn rms_unit(x: &Tensor) -> Result<Tensor> {
    let sq_mean = x.sqr()?.mean_keepdim(D::Minus1)?;
    let inv = (sq_mean + (RMS_EPS as f64))?.sqrt()?.recip()?;
    Ok(x.broadcast_mul(&inv)?)
}

fn sinkhorn_4x4_cpu(logits: &[f32], n_frames: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; n_frames * 16];
    for t in 0..n_frames {
        let mut m = [0.0f32; 16];
        m.copy_from_slice(&logits[t * 16..(t + 1) * 16]);
        for _ in 0..20 {
            // Row log-softmax
            for r in 0..4 {
                let row = &mut m[r * 4..r * 4 + 4];
                let mx = row[0].max(row[1]).max(row[2]).max(row[3]);
                let sum = (row[0] - mx).exp()
                    + (row[1] - mx).exp()
                    + (row[2] - mx).exp()
                    + (row[3] - mx).exp();
                let lse = mx + sum.ln();
                for v in row.iter_mut() {
                    *v -= lse;
                }
            }
            // Col log-softmax
            for c in 0..4 {
                let mx = m[c].max(m[4 + c]).max(m[8 + c]).max(m[12 + c]);
                let sum = (m[c] - mx).exp()
                    + (m[4 + c] - mx).exp()
                    + (m[8 + c] - mx).exp()
                    + (m[12 + c] - mx).exp();
                let lse = mx + sum.ln();
                m[c] -= lse;
                m[4 + c] -= lse;
                m[8 + c] -= lse;
                m[12 + c] -= lse;
            }
        }
        for k in 0..16 {
            out[t * 16 + k] = m[k].exp();
        }
    }
    out
}

fn mhc_pre_and_mix<F>(
    stream: &Tensor, // (1, T, 4, 512)
    layer_idx: usize,
    mhc: &MhcParams,
    block_fn: F,
) -> Result<Tensor>
where
    F: FnOnce(&Tensor) -> Result<Tensor>,
{
    let (b, t_len, lanes, dim) = stream.dims4()?;
    let dev = stream.device();
    let nx = rms_unit(&stream.reshape((b, t_len, lanes * dim))?)?;

    let active_lane = layer_idx % lanes;
    let mut pre_bias = vec![0.0f32; lanes];
    let mut post_bias = vec![0.0f32; lanes];
    for m in 0..lanes {
        let pre_off = if m == active_lane { 4.0 } else { -4.0 };
        let post_off = if m == active_lane { 0.0 } else { -4.0 };
        pre_bias[m] = mhc.b_pre[layer_idx][m] + pre_off;
        post_bias[m] = mhc.b_post[layer_idx][m] + post_off;
    }
    let pre_b = Tensor::from_vec(pre_bias, (1, 1, lanes), dev)?;
    let post_b = Tensor::from_vec(post_bias, (1, 1, lanes), dev)?;
    let res_b = Tensor::from_vec(mhc.b_res[layer_idx].clone(), (1, 1, lanes * lanes), dev)?;

    let hpre_logits = (mhc.phi_pre[layer_idx].forward(&nx)? * (mhc.a_pre[layer_idx] as f64))?
        .broadcast_add(&pre_b)?;
    let hpre = sigmoid(&hpre_logits)?; // (1, T, 4)

    // u = sum_n hpre[t, n] * stream[t, n, c]
    let u = stream
        .broadcast_mul(&hpre.unsqueeze(3)?)?
        .sum(2)?; // (1, T, 512)

    let y = (block_fn(&u)? - &u)?;

    let hpost_logits = (mhc.phi_post[layer_idx].forward(&nx)? * (mhc.a_post[layer_idx] as f64))?
        .broadcast_add(&post_b)?;
    let hpost = (sigmoid(&hpost_logits)? * 2.0)?; // (1, T, 4)

    let hres_logits = (mhc.phi_res[layer_idx].forward(&nx)? * (mhc.a_res[layer_idx] as f64))?
        .broadcast_add(&res_b)?; // (1, T, 16)
    let hres_cpu = hres_logits.flatten_all()?.to_vec1::<f32>()?;
    let hres_vec = sinkhorn_4x4_cpu(&hres_cpu, t_len);
    let hres = Tensor::from_vec(hres_vec, (t_len, lanes, lanes), dev)?;

    // stream_mixed[t, i, c] = sum_j hres[t, i, j] * stream[t, j, c]
    let s3 = stream.reshape((t_len, lanes, dim))?;
    let mixed = hres.matmul(&s3)?.reshape((b, t_len, lanes, dim))?;
    let update = hpost.unsqueeze(3)?.broadcast_mul(&y.unsqueeze(2)?)?;
    Ok((mixed + update)?)
}

fn repeat_kv(x: &Tensor, repeats: usize) -> Result<Tensor> {
    if repeats == 1 {
        return Ok(x.clone());
    }
    let (b, n_kv, s, d) = x.dims4()?;
    Ok(x.unsqueeze(2)?
        .expand((b, n_kv, repeats, s, d))?
        .reshape((b, n_kv * repeats, s, d))?
        .contiguous()?)
}

struct StemWeights {
    w0: Tensor,            // (128, 1, 3, 3)
    dw1: [Tensor; 9],      // depthwise 3x3 s=2 (1, 128, 1, 1) each
    pw1: Linear,           // (128 -> 128)
    dw2: [Tensor; 9],      // depthwise 3x3 s=2
    pw2: Linear,           // (128 -> 128)
    out: Linear,           // (1280 -> 512)
}

impl StemWeights {
    fn forward(&self, mel: &Tensor, valid_len: usize) -> Result<(Tensor, usize)> {
        let dev = mel.device();
        let mask_frames = |x: &Tensor, len: usize| -> Result<Tensor> {
            let t = x.dim(2)?;
            if len >= t {
                return Ok(x.clone());
            }
            let m: Vec<f32> = (0..t).map(|i| if i < len { 1.0 } else { 0.0 }).collect();
            let mt = Tensor::from_vec(m, (1, 1, t, 1), dev)?;
            Ok(x.broadcast_mul(&mt)?)
        };

        // mel: (1, T, 80) -> (1, 1, T, 80)
        let x = mel.unsqueeze(1)?;
        let mut x = x.conv2d(&self.w0, 1, 2, 1, 1)?;
        let mut cur_len = (valid_len + 1) / 2;
        x = mask_frames(&x, cur_len)?;

        // Stage 1
        x = silu(&x)?;
        x = depthwise_conv2d_3x3_s2(&x, &self.dw1, None)?;
        cur_len = (cur_len + 1) / 2;
        x = mask_frames(&x, cur_len)?;
        // Pointwise along channel dim: (1, 128, T1, F1) -> (1, T1, F1, 128) -> matmul -> back
        let (_, c, t1, f1) = x.dims4()?;
        x = self
            .pw1
            .forward(&x.permute((0, 2, 3, 1))?.contiguous()?)?
            .permute((0, 3, 1, 2))?
            .contiguous()?;
        let _ = (c, t1, f1);

        // Stage 2
        x = silu(&x)?;
        x = depthwise_conv2d_3x3_s2(&x, &self.dw2, None)?;
        cur_len = (cur_len + 1) / 2;
        x = mask_frames(&x, cur_len)?;
        x = self
            .pw2
            .forward(&x.permute((0, 2, 3, 1))?.contiguous()?)?
            .permute((0, 3, 1, 2))?
            .contiguous()?;

        // Final silu + channel-major flatten (1, 128, T2, 10) -> (1, T2, 1280) -> (1, T2, 512)
        x = silu(&x)?;
        let (b, c_out, t_out, f_out) = x.dims4()?;
        let flat = x.transpose(1, 2)?.contiguous()?.reshape((b, t_out, c_out * f_out))?;
        let out = self.out.forward(&flat)?;
        Ok((out, cur_len))
    }
}

struct WhistleEncoderLayer {
    pre_hada_norm_0: ZcRmsNorm,
    norm_attn: ZcRmsNorm,
    post_attn_norm: ZcRmsNorm,
    conv_norm: ZcRmsNorm,
    conv_out_norm: ZcRmsNorm,
    pre_hada_norm: ZcRmsNorm,
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    gate_proj: Linear,
    out_proj: Linear,
    q_norm: ZcRmsNorm,
    k_norm: ZcRmsNorm,
    attn_gate_sig: f32, // sigmoid(attn_gate)
    pw1: Linear,
    pw2: Linear,
    dw_taps: Vec<Tensor>, // 9 tensors of (1, 512, 1)
    hada0: HadamardMlp,
    hada1: HadamardMlp,
}

impl WhistleEncoderLayer {
    fn forward(
        &self,
        x: &Tensor,
        valid_mask_1d: &Tensor,    // (1, T, 1)
        attn_bias: Option<&Tensor>, // (1, 1, 1, T) 0 or -inf
        cos: &Tensor,
        sin: &Tensor,
        p1: &Tensor,
        p2: &Tensor,
        heads: usize,
        kv_heads: usize,
        qk_dim: usize,
        v_dim: usize,
    ) -> Result<Tensor> {
        let (b, t_len, _) = x.dims3()?;
        // 1. First half-step Hadamard MLP
        let h0 = self.hada0.forward(&self.pre_hada_norm_0.forward(x)?, p1, p2)?;
        let x = (x + &(h0 * 0.5)?)?;

        // 2. Bidirectional GQA Self-Attention with QK-norm, RoPE, output gate
        let xn = self.norm_attn.forward(&x)?;
        let q = self
            .q_proj
            .forward(&xn)?
            .reshape((b, t_len, heads, qk_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let k = self
            .k_proj
            .forward(&xn)?
            .reshape((b, t_len, kv_heads, qk_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let v = self
            .v_proj
            .forward(&xn)?
            .reshape((b, t_len, kv_heads, v_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let q = rope(&self.q_norm.forward(&q)?.contiguous()?, cos, sin)?;
        let k = rope(&self.k_norm.forward(&k)?.contiguous()?, cos, sin)?;
        let k = repeat_kv(&k, heads / kv_heads)?;
        let v = repeat_kv(&v, heads / kv_heads)?;
        let scale = 1.0 / (qk_dim as f64).sqrt();
        let mut scores = (q.matmul(&k.transpose(2, 3)?.contiguous()?)? * scale)?;
        if let Some(ab) = attn_bias {
            scores = scores.broadcast_add(ab)?;
        }
        let probs = softmax_last_dim(&scores)?;
        let attn = probs
            .matmul(&v)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, t_len, heads * v_dim))?;
        let gate = sigmoid(&self.gate_proj.forward(&xn)?)?;
        let attn = self.out_proj.forward(&(attn * gate)?)?;
        let attn = self.post_attn_norm.forward(&attn)?;
        let x = (&x + &(attn * (self.attn_gate_sig as f64))?)?;

        // 3. Conformer depthwise conv module
        let hc = self.pw1.forward(&self.conv_norm.forward(&x)?)?;
        let half = hc.dim(2)? / 2;
        let a = hc.narrow(2, 0, half)?;
        let g = sigmoid(&hc.narrow(2, half, half)?)?;
        let hc = (a * g)?.broadcast_mul(valid_mask_1d)?;
        let hc_t = hc.transpose(1, 2)?.contiguous()?;
        let hc_conv = depthwise_conv1d_same(&hc_t, &self.dw_taps, None)?;
        let hc_out = silu(&self.conv_out_norm.forward(&hc_conv.transpose(1, 2)?.contiguous()?)?)?;
        let x = (&x + &self.pw2.forward(&hc_out)?)?;

        // 4. Second half-step Hadamard MLP
        let h1 = self.hada1.forward(&self.pre_hada_norm.forward(&x)?, p1, p2)?;
        Ok((&x + &(h1 * 0.5)?)?)
    }
}

struct WhistleDecoderLayer {
    norm_in: ZcRmsNorm,
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    q_taps: [Tensor; 3], // each (1, 1, D)
    k_taps: [Tensor; 3],
    v_taps: [Tensor; 3],
    q_norm: ZcRmsNorm,
    k_norm: ZcRmsNorm,
    gate_proj: Linear,
    out_proj: Linear,
    post_attn_norm: ZcRmsNorm,
    attn_gate_sig: f32,

    cross_norm: ZcRmsNorm,
    cross_q_proj: Linear,
    cross_k_proj: Linear,
    cross_v_proj: Linear,
    cross_gate_proj: Linear,
    cross_out_proj: Linear,
    cross_q_norm: ZcRmsNorm,
    cross_k_norm: ZcRmsNorm,
    post_cross_norm: ZcRmsNorm,
    cross_gate_sig: f32,

    pre_hada_norm: ZcRmsNorm,
    hada: HadamardMlp,
}

struct DecoderLayerCache {
    self_k: Option<Tensor>,
    self_v: Option<Tensor>,
    q_raw_hist: Vec<Tensor>, // last up to 2 raw q tensors
    k_raw_hist: Vec<Tensor>,
    v_raw_hist: Vec<Tensor>,
    cross_k: Tensor, // (1, heads, T_enc, qk_dim)
    cross_v: Tensor, // (1, heads, T_enc, v_dim)
}

struct WhistleEngramSite {
    layer_idx: usize,
    table: CompactCqTable, // (4 * 18432, 128)
    key_proj: Linear,      // (512 -> 512)
    value_proj: Linear,    // (512 -> 512)
    taps: [Tensor; 4],     // each (1, 1, 512)
}

// --------------------------------------------------------------------------- Whistle Engine

pub struct WhistleStt {
    device: Device,
    backend_label: String,
    dim: usize,
    heads: usize,
    kv_heads: usize,
    qk_dim: usize,
    v_dim: usize,
    text_vocab: usize,
    max_tokens: usize,
    engram_slots: usize,
    engram_orders: Vec<usize>,
    engram_heads: usize,
    engram_dilation: usize,
    rope_theta: f64,
    win_len: usize,
    hop_len: usize,
    n_mels: usize,

    hann_win: Vec<f32>,
    mel_matrix: Vec<f32>, // (257, 80) row-major
    tokenizer: WhistleTokenizer,

    embedding: Tensor,   // (vocab, 512)
    embedding_t: Tensor, // (512, vocab)
    stem: StemWeights,
    enc_layers: Vec<WhistleEncoderLayer>,
    enc_mhc: MhcParams,
    enc_final_norm: ZcRmsNorm,
    pe_gate_sig: f32,
    dec_layers: Vec<WhistleDecoderLayer>,
    dec_mhc: MhcParams,
    dec_final_norm: ZcRmsNorm,
    engrams: Vec<WhistleEngramSite>,
    hada_p1: Tensor, // (512,) u32
    hada_p2: Tensor, // (512,) u32
}

fn load_linear(rec: &CactRecord, raw: &[u8], cbs: &Codebooks, dev: &Device) -> Result<Linear> {
    ensure!(rec.shape.len() == 2, "Expected 2D matrix for Linear, got {:?}", rec.shape);
    let data = rec.unpack_f32(raw, cbs)?;
    Linear::from_out_in(data, rec.shape[0], rec.shape[1], dev)
}

fn load_zc_norm(rec: &CactRecord, raw: &[u8], cbs: &Codebooks, dev: &Device) -> Result<ZcRmsNorm> {
    let data = rec.unpack_f32(raw, cbs)?;
    ZcRmsNorm::from_scale(data, dev)
}

fn load_scalar_sig(rec: &CactRecord, raw: &[u8], cbs: &Codebooks) -> Result<f32> {
    let data = rec.unpack_f32(raw, cbs)?;
    ensure!(!data.is_empty(), "Empty scalar gate tensor");
    Ok(1.0 / (1.0 + (-data[0]).exp()))
}

fn load_hada(
    recs: &[CactRecord],
    cur: &mut usize,
    raw: &[u8],
    cbs: &Codebooks,
    dev: &Device,
) -> Result<HadamardMlp> {
    let take_1d = |c: &mut usize| -> Result<Tensor> {
        let r = &recs[*c];
        *c += 1;
        let v = r.unpack_f32(raw, cbs)?;
        let n = v.len();
        Ok(Tensor::from_vec(v, (1, 1, n), dev)?)
    };
    let take_mat = |c: &mut usize, transpose: bool| -> Result<Tensor> {
        let r = &recs[*c];
        *c += 1;
        let v = r.unpack_f32(raw, cbs)?;
        let t = Tensor::from_vec(v, (r.shape[0], r.shape[1]), dev)?;
        let t = if transpose { t.t()?.contiguous()? } else { t };
        Ok(t.unsqueeze(0)?)
    };
    let d1 = take_1d(cur)?;
    let d2 = take_1d(cur)?;
    let b2 = take_1d(cur)?;
    let d3 = take_1d(cur)?;
    let d4 = take_1d(cur)?;
    let w1a_t = take_mat(cur, true)?;
    let w1b = take_mat(cur, false)?;
    let w2a_t = take_mat(cur, true)?;
    let w2b = take_mat(cur, false)?;
    let w3a_t = take_mat(cur, true)?;
    let w3b = take_mat(cur, false)?;

    let r_cv = &recs[*cur];
    *cur += 1;
    let cond_v = Tensor::from_vec(r_cv.unpack_f32(raw, cbs)?, (r_cv.shape[0], r_cv.shape[1]), dev)?;
    let r_cu = &recs[*cur];
    *cur += 1;
    let cond_u = Tensor::from_vec(r_cu.unpack_f32(raw, cbs)?, (r_cu.shape[0], r_cu.shape[1]), dev)?;

    Ok(HadamardMlp {
        d1,
        d2,
        b2,
        d3,
        d4,
        w1a_t,
        w1b,
        w2a_t,
        w2b,
        w3a_t,
        w3b,
        cond_v,
        cond_u,
    })
}

fn load_mhc(
    recs: &[CactRecord],
    cur: &mut usize,
    raw: &[u8],
    cbs: &Codebooks,
    num_layers: usize,
    lanes: usize,
    dev: &Device,
) -> Result<MhcParams> {
    let a_pre = recs[*cur].unpack_f32(raw, cbs)?;
    *cur += 1;
    let a_post = recs[*cur].unpack_f32(raw, cbs)?;
    *cur += 1;
    let a_res = recs[*cur].unpack_f32(raw, cbs)?;
    *cur += 1;
    let b_pre_flat = recs[*cur].unpack_f32(raw, cbs)?;
    *cur += 1;
    let b_post_flat = recs[*cur].unpack_f32(raw, cbs)?;
    *cur += 1;
    let b_res_flat = recs[*cur].unpack_f32(raw, cbs)?;
    *cur += 1;

    let phi_pre_rec = &recs[*cur];
    let phi_pre_all = phi_pre_rec.unpack_f32(raw, cbs)?;
    let nc = phi_pre_rec.shape[1];
    *cur += 1;
    let phi_post_all = recs[*cur].unpack_f32(raw, cbs)?;
    *cur += 1;
    let phi_res_all = recs[*cur].unpack_f32(raw, cbs)?;
    *cur += 1;

    let mut b_pre = Vec::with_capacity(num_layers);
    let mut b_post = Vec::with_capacity(num_layers);
    let mut b_res = Vec::with_capacity(num_layers);
    let mut phi_pre = Vec::with_capacity(num_layers);
    let mut phi_post = Vec::with_capacity(num_layers);
    let mut phi_res = Vec::with_capacity(num_layers);

    let ll = lanes * lanes;
    for l in 0..num_layers {
        b_pre.push(b_pre_flat[l * lanes..(l + 1) * lanes].to_vec());
        b_post.push(b_post_flat[l * lanes..(l + 1) * lanes].to_vec());
        b_res.push(b_res_flat[l * ll..(l + 1) * ll].to_vec());
        phi_pre.push(Linear::from_out_in(
            phi_pre_all[l * lanes * nc..(l + 1) * lanes * nc].to_vec(),
            lanes,
            nc,
            dev,
        )?);
        phi_post.push(Linear::from_out_in(
            phi_post_all[l * lanes * nc..(l + 1) * lanes * nc].to_vec(),
            lanes,
            nc,
            dev,
        )?);
        phi_res.push(Linear::from_out_in(
            phi_res_all[l * ll * nc..(l + 1) * ll * nc].to_vec(),
            ll,
            nc,
            dev,
        )?);
    }

    Ok(MhcParams {
        a_pre,
        a_post,
        a_res,
        b_pre,
        b_post,
        b_res,
        phi_pre,
        phi_post,
        phi_res,
    })
}

fn load_stem_dw_3x3(rec: &CactRecord, raw: &[u8], cbs: &Codebooks, dev: &Device) -> Result<[Tensor; 9]> {
    // Stored as (9, C) where axis 0 is kh*3 + kw and axis 1 is channel.
    ensure!(rec.shape.len() == 2 && rec.shape[0] == 9, "Bad stem dw shape {:?}", rec.shape);
    let c = rec.shape[1];
    let data = rec.unpack_f32(raw, cbs)?;
    let mut taps = Vec::with_capacity(9);
    for k in 0..9 {
        let slice = data[k * c..(k + 1) * c].to_vec();
        taps.push(Tensor::from_vec(slice, (1, c, 1, 1), dev)?);
    }
    taps.try_into().map_err(|_| anyhow!("Expected 9 taps"))
}

fn load_taps_3(rec: &CactRecord, raw: &[u8], cbs: &Codebooks, dev: &Device) -> Result<[Tensor; 3]> {
    ensure!(rec.shape.len() == 2 && rec.shape[0] == 3, "Bad QKV tap shape {:?}", rec.shape);
    let d = rec.shape[1];
    let data = rec.unpack_f32(raw, cbs)?;
    let mut taps = Vec::with_capacity(3);
    for k in 0..3 {
        taps.push(Tensor::from_vec(data[k * d..(k + 1) * d].to_vec(), (1, 1, d), dev)?);
    }
    taps.try_into().map_err(|_| anyhow!("Expected 3 taps"))
}

impl WhistleStt {
    pub fn load(model_dir: &Path, device: Device, backend_label: String) -> Result<Self> {
        let cact_path = model_dir.join(WHISTLE_CACT_FILENAME);
        let raw = fs::read(&cact_path)
            .with_context(|| format!("Failed to read {}", cact_path.display()))?;
        ensure!(raw.len() >= 196, "Truncated whistle.cact header");

        let tag = read_u32_le(&raw, 0);
        ensure!(
            tag == CACT_TAG,
            "Invalid .cact magic 0x{tag:08X} in {}",
            cact_path.display()
        );
        let num_tensors = read_u32_le(&raw, 4) as usize;
        let cb_len = read_u32_le(&raw, 8) as usize;
        let vocab_size = read_u32_le(&raw, 20) as usize;
        let d_model = read_u32_le(&raw, 28) as usize;
        let num_heads = read_u32_le(&raw, 32) as usize;
        let num_kv_heads = read_u32_le(&raw, 36) as usize;
        let dec_layers_n = read_u32_le(&raw, 40) as usize;
        let qk_dim = read_u32_le(&raw, 44) as usize;
        let v_dim = read_u32_le(&raw, 48) as usize;
        let max_seq_len = read_u32_le(&raw, 52) as usize;
        let mhc_lanes = read_u32_le(&raw, 60) as usize;
        let qkv_conv_taps = read_u32_le(&raw, 76) as usize;
        let engram_slots = read_u32_le(&raw, 80) as usize;
        let engram_sub_dim = read_u32_le(&raw, 84) as usize;
        let num_engram_tables = read_u32_le(&raw, 88) as usize;
        let engram_conv_taps = read_u32_le(&raw, 92) as usize;
        let engram_dilation = read_u32_le(&raw, 96) as usize;
        let num_orders = read_u32_le(&raw, 104) as usize;
        let mut engram_orders = Vec::with_capacity(num_orders);
        for i in 0..num_orders {
            engram_orders.push(read_u32_le(&raw, 108 + i * 4) as usize);
        }
        let num_sites = read_u32_le(&raw, 124) as usize;
        let mut engram_sites = Vec::with_capacity(num_sites);
        for i in 0..num_sites {
            engram_sites.push(read_u32_le(&raw, 128 + i * 4) as usize);
        }
        let rope_theta = read_f32_le(&raw, 192) as f64;

        ensure!(qkv_conv_taps == 3, "Expected qkv_conv_taps=3, got {qkv_conv_taps}");
        ensure!(engram_conv_taps == 4, "Expected engram_conv_taps=4, got {engram_conv_taps}");
        ensure!(mhc_lanes == 4, "Expected mhc_lanes=4, got {mhc_lanes}");

        let mut off = 196usize;
        ensure!(off + cb_len * 4 <= raw.len(), "Truncated codebook");
        let mut cb_raw = Vec::with_capacity(cb_len);
        for i in 0..cb_len {
            cb_raw.push(read_f32_le(&raw, off + i * 4));
        }
        off += cb_len * 4;
        let cbs = Codebooks::from_slice(&cb_raw)?;

        let rec_size = 44usize;
        ensure!(
            off + num_tensors * rec_size <= raw.len(),
            "Truncated tensor directory"
        );
        let mut recs = Vec::with_capacity(num_tensors);
        for _ in 0..num_tensors {
            let dtype = raw[off];
            let ndim = raw[off + 1] as usize;
            let mut shape = Vec::with_capacity(ndim);
            for d in 0..ndim {
                shape.push(read_u32_le(&raw, off + 4 + d * 4) as usize);
            }
            let offset = read_u64_le(&raw, off + 20) as usize;
            let nbytes = read_u64_le(&raw, off + 28) as usize;
            let group = read_u32_le(&raw, off + 36) as usize;
            let bits = read_u32_le(&raw, off + 40);
            recs.push(CactRecord {
                dtype,
                shape,
                offset,
                nbytes,
                group,
                bits,
            });
            off += rec_size;
        }

        // Walk tensors in canonical Needle 3 + Whistle order.
        let mut cur = 0usize;

        // 1. Embedding (vocab, d_model)
        let emb_data = recs[cur].unpack_f32(&raw, &cbs)?;
        cur += 1;
        let embedding = Tensor::from_vec(emb_data, (vocab_size, d_model), &device)?;
        let embedding_t = embedding.t()?.contiguous()?;

        // 2. Decoder self-attention + Hadamard blocks (cross-attn comes later in audio section)
        struct PartialDecLayer {
            norm_in: ZcRmsNorm,
            q_proj: Linear,
            k_proj: Linear,
            v_proj: Linear,
            q_taps: [Tensor; 3],
            k_taps: [Tensor; 3],
            v_taps: [Tensor; 3],
            q_norm: ZcRmsNorm,
            k_norm: ZcRmsNorm,
            gate_proj: Linear,
            out_proj: Linear,
            post_attn_norm: ZcRmsNorm,
            attn_gate_sig: f32,
            pre_hada_norm: ZcRmsNorm,
            hada: HadamardMlp,
        }
        let mut partial_dec = Vec::with_capacity(dec_layers_n);
        for _ in 0..dec_layers_n {
            let norm_in = load_zc_norm(&recs[cur], &raw, &cbs, &device)?;
            cur += 1;
            let q_proj = load_linear(&recs[cur], &raw, &cbs, &device)?;
            cur += 1;
            let k_proj = load_linear(&recs[cur], &raw, &cbs, &device)?;
            cur += 1;
            let v_proj = load_linear(&recs[cur], &raw, &cbs, &device)?;
            cur += 1;
            let q_taps = load_taps_3(&recs[cur], &raw, &cbs, &device)?;
            cur += 1;
            let k_taps = load_taps_3(&recs[cur], &raw, &cbs, &device)?;
            cur += 1;
            let v_taps = load_taps_3(&recs[cur], &raw, &cbs, &device)?;
            cur += 1;
            let q_norm = load_zc_norm(&recs[cur], &raw, &cbs, &device)?;
            cur += 1;
            let k_norm = load_zc_norm(&recs[cur], &raw, &cbs, &device)?;
            cur += 1;
            let gate_proj = load_linear(&recs[cur], &raw, &cbs, &device)?;
            cur += 1;
            let out_proj = load_linear(&recs[cur], &raw, &cbs, &device)?;
            cur += 1;
            let post_attn_norm = load_zc_norm(&recs[cur], &raw, &cbs, &device)?;
            cur += 1;
            let attn_gate_sig = load_scalar_sig(&recs[cur], &raw, &cbs)?;
            cur += 1;
            let pre_hada_norm = load_zc_norm(&recs[cur], &raw, &cbs, &device)?;
            cur += 1;
            let hada = load_hada(&recs, &mut cur, &raw, &cbs, &device)?;
            partial_dec.push(PartialDecLayer {
                norm_in,
                q_proj,
                k_proj,
                v_proj,
                q_taps,
                k_taps,
                v_taps,
                q_norm,
                k_norm,
                gate_proj,
                out_proj,
                post_attn_norm,
                attn_gate_sig,
                pre_hada_norm,
                hada,
            });
        }

        // 3. Decoder mHC params
        let dec_mhc = load_mhc(&recs, &mut cur, &raw, &cbs, dec_layers_n, mhc_lanes, &device)?;

        // 4. Hadamard permutations p1, p2
        let p1_vec: Vec<u32> = recs[cur]
            .unpack_f32(&raw, &cbs)?
            .into_iter()
            .map(|v| v as u32)
            .collect();
        cur += 1;
        let p2_vec: Vec<u32> = recs[cur]
            .unpack_f32(&raw, &cbs)?
            .into_iter()
            .map(|v| v as u32)
            .collect();
        cur += 1;
        let hada_p1 = Tensor::from_vec(p1_vec, (d_model,), &device)?;
        let hada_p2 = Tensor::from_vec(p2_vec, (d_model,), &device)?;

        // 5. Engram sites (keep tables compact in CQ2!)
        let mut engrams = Vec::with_capacity(engram_sites.len());
        for &layer_idx in &engram_sites {
            let tbl_rec = &recs[cur];
            cur += 1;
            ensure!(
                tbl_rec.dtype == DTYPE_CQ && tbl_rec.shape.len() == 2,
                "Expected CQ Engram table"
            );
            let table = CompactCqTable::from_blob(
                tbl_rec.blob(&raw)?,
                tbl_rec.shape[0],
                tbl_rec.shape[1],
                tbl_rec.group,
                tbl_rec.bits,
                &cbs,
            )?;
            ensure!(
                tbl_rec.shape[0] == num_engram_tables * engram_slots && tbl_rec.shape[1] == engram_sub_dim,
                "Engram table shape mismatch: {:?}",
                tbl_rec.shape
            );
            let key_proj = load_linear(&recs[cur], &raw, &cbs, &device)?;
            cur += 1;
            let value_proj = load_linear(&recs[cur], &raw, &cbs, &device)?;
            cur += 1;
            let taps_data = recs[cur].unpack_f32(&raw, &cbs)?;
            cur += 1;
            let mut taps_v = Vec::with_capacity(4);
            for k in 0..4 {
                taps_v.push(Tensor::from_vec(
                    taps_data[k * d_model..(k + 1) * d_model].to_vec(),
                    (1, 1, d_model),
                    &device,
                )?);
            }
            let taps: [Tensor; 4] = taps_v.try_into().map_err(|_| anyhow!("4 engram taps"))?;
            engrams.push(WhistleEngramSite {
                layer_idx,
                table,
                key_proj,
                value_proj,
                taps,
            });
        }

        // 6. Decoder final norm
        let dec_final_norm = load_zc_norm(&recs[cur], &raw, &cbs, &device)?;
        cur += 1;

        // 7. Audio manifest
        let manifest = recs[cur].unpack_f32(&raw, &cbs)?;
        cur += 1;
        ensure!(
            manifest.len() == 13 && (manifest[0] - AUDIO_MANIFEST_MAGIC).abs() < 1e-3,
            "Missing or invalid Whistle audio.manifest at record {}",
            cur - 1
        );
        let text_vocab = manifest[2] as usize;
        let enc_layers_n = manifest[3] as usize;
        let enc_lanes = manifest[4] as usize;
        let conv_kernel = manifest[5] as usize;
        let stem_ch = manifest[6] as usize;
        let stem_stages = manifest[7] as usize;
        let n_mels = manifest[8] as usize;
        let win_len = manifest[11] as usize;
        let hop_len = manifest[12] as usize;
        ensure!(stem_stages == 3, "Expected stem_stages=3, got {stem_stages}");
        ensure!(enc_lanes == 4, "Expected enc_lanes=4, got {enc_lanes}");

        // 8. Decoder cross-attention tensors
        let mut dec_layers = Vec::with_capacity(dec_layers_n);
        for p in partial_dec {
            let cross_norm = load_zc_norm(&recs[cur], &raw, &cbs, &device)?;
            cur += 1;
            let cross_q_proj = load_linear(&recs[cur], &raw, &cbs, &device)?;
            cur += 1;
            let cross_k_proj = load_linear(&recs[cur], &raw, &cbs, &device)?;
            cur += 1;
            let cross_v_proj = load_linear(&recs[cur], &raw, &cbs, &device)?;
            cur += 1;
            let cross_gate_proj = load_linear(&recs[cur], &raw, &cbs, &device)?;
            cur += 1;
            let cross_out_proj = load_linear(&recs[cur], &raw, &cbs, &device)?;
            cur += 1;
            let cross_q_norm = load_zc_norm(&recs[cur], &raw, &cbs, &device)?;
            cur += 1;
            let cross_k_norm = load_zc_norm(&recs[cur], &raw, &cbs, &device)?;
            cur += 1;
            let post_cross_norm = load_zc_norm(&recs[cur], &raw, &cbs, &device)?;
            cur += 1;
            let cross_gate_sig = load_scalar_sig(&recs[cur], &raw, &cbs)?;
            cur += 1;
            dec_layers.push(WhistleDecoderLayer {
                norm_in: p.norm_in,
                q_proj: p.q_proj,
                k_proj: p.k_proj,
                v_proj: p.v_proj,
                q_taps: p.q_taps,
                k_taps: p.k_taps,
                v_taps: p.v_taps,
                q_norm: p.q_norm,
                k_norm: p.k_norm,
                gate_proj: p.gate_proj,
                out_proj: p.out_proj,
                post_attn_norm: p.post_attn_norm,
                attn_gate_sig: p.attn_gate_sig,
                cross_norm,
                cross_q_proj,
                cross_k_proj,
                cross_v_proj,
                cross_gate_proj,
                cross_out_proj,
                cross_q_norm,
                cross_k_norm,
                post_cross_norm,
                cross_gate_sig,
                pre_hada_norm: p.pre_hada_norm,
                hada: p.hada,
            });
        }

        // 9. Positional encoding gate
        let pe_gate_sig = load_scalar_sig(&recs[cur], &raw, &cbs)?;
        cur += 1;

        // 10. Encoder blocks
        let mut enc_layers = Vec::with_capacity(enc_layers_n);
        for _ in 0..enc_layers_n {
            let pre_hada_norm_0 = load_zc_norm(&recs[cur], &raw, &cbs, &device)?;
            cur += 1;
            let norm_attn = load_zc_norm(&recs[cur], &raw, &cbs, &device)?;
            cur += 1;
            let post_attn_norm = load_zc_norm(&recs[cur], &raw, &cbs, &device)?;
            cur += 1;
            let conv_norm = load_zc_norm(&recs[cur], &raw, &cbs, &device)?;
            cur += 1;
            let conv_out_norm = load_zc_norm(&recs[cur], &raw, &cbs, &device)?;
            cur += 1;
            let pre_hada_norm = load_zc_norm(&recs[cur], &raw, &cbs, &device)?;
            cur += 1;
            let q_proj = load_linear(&recs[cur], &raw, &cbs, &device)?;
            cur += 1;
            let k_proj = load_linear(&recs[cur], &raw, &cbs, &device)?;
            cur += 1;
            let v_proj = load_linear(&recs[cur], &raw, &cbs, &device)?;
            cur += 1;
            let gate_proj = load_linear(&recs[cur], &raw, &cbs, &device)?;
            cur += 1;
            let out_proj = load_linear(&recs[cur], &raw, &cbs, &device)?;
            cur += 1;
            let q_norm = load_zc_norm(&recs[cur], &raw, &cbs, &device)?;
            cur += 1;
            let k_norm = load_zc_norm(&recs[cur], &raw, &cbs, &device)?;
            cur += 1;
            let attn_gate_sig = load_scalar_sig(&recs[cur], &raw, &cbs)?;
            cur += 1;
            let pw1 = load_linear(&recs[cur], &raw, &cbs, &device)?;
            cur += 1;
            let pw2 = load_linear(&recs[cur], &raw, &cbs, &device)?;
            cur += 1;
            // dw stored as (conv_kernel, d_model)
            let dw_data = recs[cur].unpack_f32(&raw, &cbs)?;
            cur += 1;
            let mut dw_taps = Vec::with_capacity(conv_kernel);
            for k in 0..conv_kernel {
                dw_taps.push(Tensor::from_vec(
                    dw_data[k * d_model..(k + 1) * d_model].to_vec(),
                    (1, d_model, 1),
                    &device,
                )?);
            }
            let hada0 = load_hada(&recs, &mut cur, &raw, &cbs, &device)?;
            let hada1 = load_hada(&recs, &mut cur, &raw, &cbs, &device)?;

            enc_layers.push(WhistleEncoderLayer {
                pre_hada_norm_0,
                norm_attn,
                post_attn_norm,
                conv_norm,
                conv_out_norm,
                pre_hada_norm,
                q_proj,
                k_proj,
                v_proj,
                gate_proj,
                out_proj,
                q_norm,
                k_norm,
                attn_gate_sig,
                pw1,
                pw2,
                dw_taps,
                hada0,
                hada1,
            });
        }

        // 11. Encoder mHC + final norm
        let enc_mhc = load_mhc(&recs, &mut cur, &raw, &cbs, enc_layers_n, enc_lanes, &device)?;
        let enc_final_norm = load_zc_norm(&recs[cur], &raw, &cbs, &device)?;
        cur += 1;

        // 12. Stem
        // stem.w stored as (9, stem_ch) -> transpose to (stem_ch, 1, 3, 3) OIHW
        let w0_raw = recs[cur].unpack_f32(&raw, &cbs)?;
        cur += 1;
        let mut w0_oihw = vec![0.0f32; stem_ch * 9];
        for k in 0..9 {
            for c in 0..stem_ch {
                w0_oihw[c * 9 + k] = w0_raw[k * stem_ch + c];
            }
        }
        let w0 = Tensor::from_vec(w0_oihw, (stem_ch, 1, 3, 3), &device)?;
        let dw1 = load_stem_dw_3x3(&recs[cur], &raw, &cbs, &device)?;
        cur += 1;
        let pw1 = load_linear(&recs[cur], &raw, &cbs, &device)?;
        cur += 1;
        let dw2 = load_stem_dw_3x3(&recs[cur], &raw, &cbs, &device)?;
        cur += 1;
        let pw2 = load_linear(&recs[cur], &raw, &cbs, &device)?;
        cur += 1;
        let out = load_linear(&recs[cur], &raw, &cbs, &device)?;
        cur += 1;
        let stem = StemWeights {
            w0,
            dw1,
            pw1,
            dw2,
            pw2,
            out,
        };

        // 13. Mel filterbank (257, 80)
        let mel_matrix = recs[cur].unpack_f32(&raw, &cbs)?;
        cur += 1;
        ensure!(
            mel_matrix.len() == 257 * n_mels,
            "Unexpected mel matrix length {}",
            mel_matrix.len()
        );

        // 14. Embedded RAW SentencePiece tokenizer
        ensure!(
            cur < recs.len() && recs[cur].dtype == DTYPE_RAW,
            "Expected RAW tokenizer at record {cur}"
        );
        let tokenizer = WhistleTokenizer::from_raw_blob(recs[cur].blob(&raw)?)?;
        cur += 1;
        ensure!(
            cur == num_tensors,
            "Unconsumed .cact records: walked {cur}/{num_tensors}"
        );

        let engram_heads = num_engram_tables / engram_orders.len().max(1);
        Ok(Self {
            device,
            backend_label,
            dim: d_model,
            heads: num_heads,
            kv_heads: num_kv_heads,
            qk_dim,
            v_dim,
            text_vocab,
            max_tokens: max_seq_len,
            engram_slots,
            engram_orders,
            engram_heads,
            engram_dilation,
            rope_theta,
            win_len,
            hop_len,
            n_mels,
            hann_win: hann_window_symmetric(win_len),
            mel_matrix,
            tokenizer,
            embedding,
            embedding_t,
            stem,
            enc_layers,
            enc_mhc,
            enc_final_norm,
            pe_gate_sig,
            dec_layers,
            dec_mhc,
            dec_final_norm,
            engrams,
            hada_p1,
            hada_p2,
        })
    }

    pub fn backend_label(&self) -> &str {
        &self.backend_label
    }

    /// Extract normalized 80-bin log-mel spectrogram matching `whistle.py::features()`.
    fn extract_features(&self, pcm: &[f32]) -> Result<(Tensor, usize)> {
        let len = pcm.len();
        let valid_frames = len / self.hop_len;
        ensure!(valid_frames >= 1, "Audio clip too short ({len} samples)");

        // scipy.signal.stft(..., boundary="zeros", padded=False) pads nperseg//2 = 200 zeros on each side.
        let pad = self.win_len / 2;
        let total_frames = valid_frames + 1;
        let mut mel_data = vec![0.0f32; total_frames * self.n_mels];
        let mut frame_512 = [0.0f32; 512];
        let mut power = [0.0f32; 257];

        for t in 0..valid_frames {
            let start = t * self.hop_len;
            frame_512.fill(0.0);
            for n in 0..self.win_len {
                let s_idx = start + n;
                let sample = if s_idx >= pad && (s_idx - pad) < len {
                    pcm[s_idx - pad]
                } else {
                    0.0
                };
                frame_512[n] = sample * self.hann_win[n];
            }
            rfft_power_512(&frame_512, &mut power);

            let row = &mut mel_data[t * self.n_mels..(t + 1) * self.n_mels];
            for (k, &p) in power.iter().enumerate() {
                let mk = &self.mel_matrix[k * self.n_mels..(k + 1) * self.n_mels];
                for m in 0..self.n_mels {
                    row[m] += p * mk[m];
                }
            }
            for v in row.iter_mut() {
                *v = (*v + LOG_ZERO_GUARD).ln();
            }
        }

        // Per-mel-bin normalization over valid_frames (matching whistle.py lines 109-112).
        let n_f = valid_frames.max(1) as f64;
        let denom_var = valid_frames.saturating_sub(1).max(1) as f64;
        for m in 0..self.n_mels {
            let mut sum = 0.0f64;
            for t in 0..valid_frames {
                sum += mel_data[t * self.n_mels + m] as f64;
            }
            let mean = sum / n_f;
            let mut var_sum = 0.0f64;
            for t in 0..valid_frames {
                let d = mel_data[t * self.n_mels + m] as f64 - mean;
                var_sum += d * d;
            }
            let std = (var_sum / denom_var).sqrt() + 1e-5;
            for t in 0..valid_frames {
                let idx = t * self.n_mels + m;
                mel_data[idx] = ((mel_data[idx] as f64 - mean) / std) as f32;
            }
            // Masked trailing frame remains 0.0.
            mel_data[valid_frames * self.n_mels + m] = 0.0;
        }

        let tensor = Tensor::from_vec(mel_data, (1, total_frames, self.n_mels), &self.device)?;
        Ok((tensor, valid_frames))
    }

    fn build_rope(&self, seq_len: usize) -> Result<(Tensor, Tensor)> {
        let half = self.qk_dim / 2;
        let mut inv_freq = Vec::with_capacity(half);
        for i in 0..half {
            inv_freq.push(1.0 / self.rope_theta.powf((2 * i) as f64 / self.qk_dim as f64));
        }
        let mut cos = Vec::with_capacity(seq_len * half);
        let mut sin = Vec::with_capacity(seq_len * half);
        for pos in 0..seq_len {
            let p = pos as f64;
            for &f in &inv_freq {
                let a = p * f;
                cos.push(a.cos() as f32);
                sin.push(a.sin() as f32);
            }
        }
        Ok((
            Tensor::from_vec(cos, (seq_len, half), &self.device)?,
            Tensor::from_vec(sin, (seq_len, half), &self.device)?,
        ))
    }

    fn build_sinusoids(&self, frames: usize) -> Result<Tensor> {
        let half = self.dim / 2;
        let log_scale = -(10_000.0f64.ln()) / (half - 1) as f64;
        let mut freqs = Vec::with_capacity(half);
        for k in 0..half {
            freqs.push((log_scale * k as f64).exp());
        }
        let mut data = vec![0.0f32; frames * self.dim];
        for t in 0..frames {
            let tf = t as f64;
            let row = &mut data[t * self.dim..(t + 1) * self.dim];
            for k in 0..half {
                let a = tf * freqs[k];
                row[k] = a.sin() as f32;
                row[half + k] = a.cos() as f32;
            }
        }
        Ok(Tensor::from_vec(data, (1, frames, self.dim), &self.device)?)
    }

    fn encode(&self, pcm: &[f32]) -> Result<(Tensor, usize)> {
        let (mel, mel_len) = self.extract_features(pcm)?;
        let (mut x, enc_len) = self.stem.forward(&mel, mel_len)?;
        let t_raw = x.dim(1)?;
        if t_raw % 2 == 1 {
            x = x.pad_with_zeros(1, 0, 1)?;
        }
        let t_pad = x.dim(1)?;
        let valid_vec: Vec<f32> = (0..t_pad).map(|i| if i < enc_len { 1.0 } else { 0.0 }).collect();
        let valid_1d = Tensor::from_vec(valid_vec, (1, t_pad, 1), &self.device)?;
        let attn_bias = if enc_len < t_pad {
            let b_vec: Vec<f32> = (0..t_pad)
                .map(|i| if i < enc_len { 0.0 } else { f32::NEG_INFINITY })
                .collect();
            Some(Tensor::from_vec(b_vec, (1, 1, 1, t_pad), &self.device)?)
        } else {
            None
        };
        let (cos, sin) = self.build_rope(t_pad)?;

        // Broadcast to 4 mHC lanes: (1, T, 4, 512)
        let mut stream = x.unsqueeze(2)?.expand((1, t_pad, 4, self.dim))?.contiguous()?;
        for (l, layer) in self.enc_layers.iter().enumerate() {
            stream = mhc_pre_and_mix(&stream, l, &self.enc_mhc, |u| {
                layer.forward(
                    u,
                    &valid_1d,
                    attn_bias.as_ref(),
                    &cos,
                    &sin,
                    &self.hada_p1,
                    &self.hada_p2,
                    self.heads,
                    self.kv_heads,
                    self.qk_dim,
                    self.v_dim,
                )
            })?;
        }
        let enc = self.enc_final_norm.forward(&stream.mean(2)?)?;
        // Add gated sinusoidal PE and slice to valid encoder frames.
        let pe = (self.build_sinusoids(t_pad)? * (self.pe_gate_sig as f64))?;
        let mem = (enc + pe)?.narrow(1, 0, enc_len)?.contiguous()?;
        Ok((mem, enc_len))
    }

    fn resolve_language_tag(&self, lang: Option<&str>) -> Result<Option<(String, u32)>> {
        let Some(code) = lang else {
            return Ok(None);
        };
        let lc = code.to_lowercase();
        for (k, id) in &self.tokenizer.languages {
            if k == &lc {
                return Ok(Some((k.clone(), *id)));
            }
        }
        let supported: Vec<&str> = self.tokenizer.languages.iter().map(|(k, _)| k.as_str()).collect();
        bail!(
            "Unsupported language '{code}' for Whistle (supported: {}, or 'auto')",
            supported.join(", ")
        );
    }

    fn language_name_for_tag(&self, tag_id: u32) -> Option<String> {
        self.tokenizer
            .languages
            .iter()
            .find(|(_, id)| *id == tag_id)
            .map(|(k, _)| k.clone())
    }

    fn transcribe_chunk(
        &self,
        pcm: &[f32],
        forced_lang: Option<&(String, u32)>,
    ) -> Result<(String, Option<String>)> {
        if pcm.len() < self.hop_len {
            return Ok((String::new(), forced_lang.map(|(l, _)| l.clone())));
        }
        // Skip pure digital silence (< -80 dBFS RMS) to prevent decoder hallucinations.
        let rms = (pcm.iter().map(|&s| (s as f64) * (s as f64)).sum::<f64>() / pcm.len() as f64).sqrt();
        if rms < 1e-4 {
            return Ok((String::new(), forced_lang.map(|(l, _)| l.clone())));
        }
        let (mem, enc_len) = self.encode(pcm)?;

        // Precompute cross-attention K/V for all decoder layers.
        let mut caches: Vec<DecoderLayerCache> = Vec::with_capacity(self.dec_layers.len());
        for layer in &self.dec_layers {
            let ck = layer
                .cross_k_proj
                .forward(&mem)?
                .reshape((1, enc_len, self.heads, self.qk_dim))?
                .transpose(1, 2)?
                .contiguous()?;
            let ck = layer.cross_k_norm.forward(&ck)?.contiguous()?;
            let cv = layer
                .cross_v_proj
                .forward(&mem)?
                .reshape((1, enc_len, self.heads, self.v_dim))?
                .transpose(1, 2)?
                .contiguous()?;
            caches.push(DecoderLayerCache {
                self_k: None,
                self_v: None,
                q_raw_hist: Vec::with_capacity(2),
                k_raw_hist: Vec::with_capacity(2),
                v_raw_hist: Vec::with_capacity(2),
                cross_k: ck,
                cross_v: cv,
            });
        }

        let (dec_cos, dec_sin) = self.build_rope(self.max_tokens)?;
        let emb_scale = (self.dim as f64).sqrt();
        let qk_scale = 1.0 / (self.qk_dim as f64).sqrt();
        let gqa_rep = self.heads / self.kv_heads;
        let sub_dim = self.dim / (self.engram_orders.len() * self.engram_heads);

        // Engram raw-value history per site for dilated causal conv taps.
        let mut engram_ev_hist: Vec<Vec<Tensor>> = (0..self.engrams.len())
            .map(|_| Vec::with_capacity(64))
            .collect();

        let mut tokens: Vec<u32> = Vec::with_capacity(64);
        tokens.push(self.tokenizer.bos_id);
        let mut detected_lang: Option<String> = forced_lang.map(|(l, _)| l.clone());

        let max_steps = self.max_tokens.saturating_sub(1);
        for pos in 0..max_steps {
            let cur_tok = tokens[pos];

            // 1. Compute Engram (ek, ev) for each site at position `pos`.
            let mut site_kv: Vec<(usize, Tensor, Tensor)> = Vec::with_capacity(self.engrams.len());
            if !self.engrams.is_empty() {
                // Compute hashed table slots for current token history.
                let mut table_slots: Vec<(usize, bool)> =
                    Vec::with_capacity(self.engram_orders.len() * self.engram_heads);
                for (oi, &order) in self.engram_orders.iter().enumerate() {
                    let ok = pos + 1 >= order;
                    for h in 0..self.engram_heads {
                        let seed = ENGRAM_SEED.wrapping_mul((oi * self.engram_heads + h + 1) as u32);
                        let mut acc = seed;
                        for j in 0..order {
                            let tok_j = if pos >= j { tokens[pos - j] } else { 0 };
                            acc = (acc ^ tok_j).wrapping_mul(ENGRAM_PRIME);
                        }
                        acc ^= acc >> 15;
                        let slot = (acc as usize) % self.engram_slots;
                        table_slots.push((slot, ok));
                    }
                }

                for (s_idx, site) in self.engrams.iter().enumerate() {
                    let mut e_buf = vec![0.0f32; self.dim];
                    for (t_idx, &(slot, ok)) in table_slots.iter().enumerate() {
                        if ok {
                            let row = t_idx * self.engram_slots + slot;
                            site.table
                                .decode_row(row, &mut e_buf[t_idx * sub_dim..(t_idx + 1) * sub_dim]);
                        }
                    }
                    let e_t = Tensor::from_vec(e_buf, (1, 1, self.dim), &self.device)?;
                    let ek = site.key_proj.forward(&e_t)?;
                    let ev_raw = site.value_proj.forward(&e_t)?;
                    engram_ev_hist[s_idx].push(ev_raw);

                    let hist = &engram_ev_hist[s_idx];
                    let mut ev = hist[pos].broadcast_mul(&site.taps[0])?;
                    for j in 1..4 {
                        let off = j * self.engram_dilation;
                        if pos >= off {
                            let term = hist[pos - off].broadcast_mul(&site.taps[j])?;
                            ev = (ev + term)?;
                        }
                    }
                    site_kv.push((site.layer_idx, ek, ev));
                }
            }

            // 2. Embed token * sqrt(dim), broadcast across 4 lanes.
            let x0 = (self.embedding.i(cur_tok as usize)? * emb_scale)?
                .reshape((1, 1, self.dim))?;
            let mut stream = x0.unsqueeze(2)?.expand((1, 1, 4, self.dim))?.contiguous()?;

            let cos_p = dec_cos.narrow(0, pos, 1)?.contiguous()?;
            let sin_p = dec_sin.narrow(0, pos, 1)?.contiguous()?;

            for (l, layer) in self.dec_layers.iter().enumerate() {
                let cache = &mut caches[l];
                let engram_for_l = site_kv.iter().find(|(li, _, _)| *li == l);

                stream = mhc_pre_and_mix(&stream, l, &self.dec_mhc, |u_in| {
                    let mut u = u_in.clone();
                    // Engram residual injection
                    if let Some((_, ek, ev)) = engram_for_l {
                        let dot = (rms_unit(&u)? * rms_unit(ek)?)?.sum_keepdim(D::Minus1)?;
                        let alpha = sigmoid(&(dot / emb_scale)?)?;
                        u = (&u + &ev.broadcast_mul(&alpha)?)?;
                    }

                    // Causal GQA Self-Attention with 3-tap QKV conv + KV cache
                    let xn = layer.norm_in.forward(&u)?;
                    let q_raw = layer.q_proj.forward(&xn)?;
                    let k_raw = layer.k_proj.forward(&xn)?;
                    let v_raw = layer.v_proj.forward(&xn)?;

                    let apply_taps = |cur: &Tensor, hist: &mut Vec<Tensor>, taps: &[Tensor; 3]| -> Result<Tensor> {
                        let mut acc = cur.broadcast_mul(&taps[0])?;
                        if let Some(prev1) = hist.last() {
                            acc = (acc + prev1.broadcast_mul(&taps[1])?)?;
                        }
                        if hist.len() >= 2 {
                            acc = (acc + hist[hist.len() - 2].broadcast_mul(&taps[2])?)?;
                        }
                        if hist.len() == 2 {
                            hist.remove(0);
                        }
                        hist.push(cur.clone());
                        Ok(acc)
                    };

                    let q = apply_taps(&q_raw, &mut cache.q_raw_hist, &layer.q_taps)?;
                    let k = apply_taps(&k_raw, &mut cache.k_raw_hist, &layer.k_taps)?;
                    let v = apply_taps(&v_raw, &mut cache.v_raw_hist, &layer.v_taps)?;

                    let q = q
                        .reshape((1, 1, self.heads, self.qk_dim))?
                        .transpose(1, 2)?
                        .contiguous()?;
                    let k = k
                        .reshape((1, 1, self.kv_heads, self.qk_dim))?
                        .transpose(1, 2)?
                        .contiguous()?;
                    let v = v
                        .reshape((1, 1, self.kv_heads, self.v_dim))?
                        .transpose(1, 2)?
                        .contiguous()?;

                    let q = rope(&layer.q_norm.forward(&q)?.contiguous()?, &cos_p, &sin_p)?;
                    let k = rope(&layer.k_norm.forward(&k)?.contiguous()?, &cos_p, &sin_p)?;

                    let (k_all, v_all) = match (&cache.self_k, &cache.self_v) {
                        (Some(pk), Some(pv)) => (
                            Tensor::cat(&[pk, &k], 2)?,
                            Tensor::cat(&[pv, &v], 2)?,
                        ),
                        _ => (k, v),
                    };
                    cache.self_k = Some(k_all.clone());
                    cache.self_v = Some(v_all.clone());

                    let k_rep = repeat_kv(&k_all, gqa_rep)?;
                    let v_rep = repeat_kv(&v_all, gqa_rep)?;
                    let scores = (q.matmul(&k_rep.transpose(2, 3)?.contiguous()?)? * qk_scale)?;
                    let probs = softmax_last_dim(&scores)?;
                    let attn = probs
                        .matmul(&v_rep)?
                        .transpose(1, 2)?
                        .contiguous()?
                        .reshape((1, 1, self.heads * self.v_dim))?;
                    let gate = sigmoid(&layer.gate_proj.forward(&xn)?)?;
                    let attn = layer.out_proj.forward(&(attn * gate)?)?;
                    let attn = layer.post_attn_norm.forward(&attn)?;
                    u = (&u + &(attn * (layer.attn_gate_sig as f64))?)?;

                    // Cross-Attention over cached encoder K/V
                    let xc = layer.cross_norm.forward(&u)?;
                    let cq = layer
                        .cross_q_proj
                        .forward(&xc)?
                        .reshape((1, 1, self.heads, self.qk_dim))?
                        .transpose(1, 2)?
                        .contiguous()?;
                    let cq = layer.cross_q_norm.forward(&cq)?.contiguous()?;
                    let cscores =
                        (cq.matmul(&cache.cross_k.transpose(2, 3)?.contiguous()?)? * qk_scale)?;
                    let cprobs = softmax_last_dim(&cscores)?;
                    let cattn = cprobs
                        .matmul(&cache.cross_v)?
                        .transpose(1, 2)?
                        .contiguous()?
                        .reshape((1, 1, self.heads * self.v_dim))?;
                    let cgate = sigmoid(&layer.cross_gate_proj.forward(&xc)?)?;
                    let cattn = layer.cross_out_proj.forward(&(cattn * cgate)?)?;
                    let cattn = layer.post_cross_norm.forward(&cattn)?;
                    u = (&u + &(cattn * (layer.cross_gate_sig as f64))?)?;

                    // Hadamard MLP
                    let h = layer.hada.forward(
                        &layer.pre_hada_norm.forward(&u)?,
                        &self.hada_p1,
                        &self.hada_p2,
                    )?;
                    Ok((&u + &h)?)
                })?;
            }

            // Pick next token
            let next_tok = if pos == 0 {
                if let Some((lang_name, tag_id)) = forced_lang {
                    detected_lang = Some(lang_name.clone());
                    *tag_id
                } else {
                    let final_h = self.dec_final_norm.forward(&stream.mean(2)?)?;
                    let logits = final_h
                        .broadcast_matmul(&self.embedding_t)?
                        .flatten_all()?
                        .to_vec1::<f32>()?;
                    // Position 0 predicts language tag (ids >= text_vocab)
                    let mut best_id = self.text_vocab as u32;
                    let mut best_val = f32::NEG_INFINITY;
                    for (id, &v) in logits.iter().enumerate().skip(self.text_vocab) {
                        if v > best_val {
                            best_val = v;
                            best_id = id as u32;
                        }
                    }
                    detected_lang = self.language_name_for_tag(best_id);
                    best_id
                }
            } else {
                let final_h = self.dec_final_norm.forward(&stream.mean(2)?)?;
                let logits = final_h
                    .broadcast_matmul(&self.embedding_t)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                // Position >= 1 predicts text tokens (ids < text_vocab)
                let mut best_id = self.tokenizer.eos_id;
                let mut best_val = f32::NEG_INFINITY;
                for (id, &v) in logits.iter().enumerate().take(self.text_vocab) {
                    if id as u32 == self.tokenizer.pad_id {
                        continue;
                    }
                    if v > best_val {
                        best_val = v;
                        best_id = id as u32;
                    }
                }
                best_id
            };

            if pos >= 1 && next_tok == self.tokenizer.eos_id {
                break;
            }
            tokens.push(next_tok);

            // Repeat-loop guard on generated text tokens.
            let gen_len = tokens.len().saturating_sub(2);
            if gen_len >= 12 {
                let tail = &tokens[tokens.len() - 12..];
                if tail.iter().all(|&t| t == tail[0]) {
                    tokens.truncate(tokens.len() - 11);
                    break;
                }
            }
            if gen_len >= 18 {
                let mut stuck = false;
                for pat_len in 2..=4 {
                    if gen_len >= pat_len * 5 {
                        let start = tokens.len() - pat_len * 5;
                        let pat = &tokens[start..start + pat_len];
                        if (1..5).all(|k| &tokens[start + k * pat_len..start + (k + 1) * pat_len] == pat) {
                            tokens.truncate(start + pat_len);
                            stuck = true;
                            break;
                        }
                    }
                }
                if stuck {
                    break;
                }
            }
        }

        let text_ids = if tokens.len() > 2 { &tokens[2..] } else { &[] };
        Ok((self.tokenizer.decode(text_ids), detected_lang))
    }

    pub fn transcribe(&self, pcm_16k: &[f32], opts: &SttOptions) -> Result<TranscriptResult> {
        let forced_lang = self.resolve_language_tag(opts.normalized_lang())?;
        if pcm_16k.len() < self.hop_len {
            return Ok(TranscriptResult {
                text: String::new(),
                language: forced_lang.map(|(l, _)| l),
                words: Vec::new(),
            });
        }

        // Whistle handles up to 30s per pass; split longer audio at quiet energy gaps.
        let ranges = split_audio_chunks_energy(pcm_16k, STT_SAMPLE_RATE, 30.0, 5.0, 1600);
        let mut texts = Vec::with_capacity(ranges.len());
        let mut final_lang = forced_lang.as_ref().map(|(l, _)| l.clone());

        for (start, end) in ranges {
            let (chunk_text, chunk_lang) =
                self.transcribe_chunk(&pcm_16k[start..end], forced_lang.as_ref())?;
            if final_lang.is_none() {
                final_lang = chunk_lang;
            }
            let trimmed = chunk_text.trim();
            if !trimmed.is_empty() {
                texts.push(trimmed.to_string());
            }
        }

        Ok(TranscriptResult {
            text: texts.join(" "),
            language: final_lang,
            words: Vec::new(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_conversion_handles_common_values() {
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        assert_eq!(f16_to_f32(0xBC00), -1.0);
        assert!((f16_to_f32(0x3800) - 0.5).abs() < 1e-6);
        assert!((f16_to_f32(0x4000) - 2.0).abs() < 1e-6);
        // Smallest positive subnormal: 2^-24
        assert!((f16_to_f32(0x0001) - (2.0f32).powi(-24)).abs() < 1e-10);
    }

    #[test]
    fn fwht_is_self_inverse_and_orthogonal() {
        let orig: Vec<f32> = (0..128).map(|i| ((i as f32) * 0.13).sin()).collect();
        let mut buf = orig.clone();
        fwht_normalized_inplace(&mut buf);
        // Energy preserved
        let e0: f32 = orig.iter().map(|x| x * x).sum();
        let e1: f32 = buf.iter().map(|x| x * x).sum();
        assert!((e0 - e1).abs() < 1e-4);
        // Self-inverse: H @ H = I
        fwht_normalized_inplace(&mut buf);
        for (a, b) in orig.iter().zip(buf.iter()) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }
    }

    #[test]
    fn sinkhorn_produces_doubly_stochastic_matrix() {
        let logits = [
            0.2f32, -0.5, 1.1, 0.0,
            -1.0, 2.0, 0.3, -0.4,
            0.5, 0.1, -0.8, 1.5,
            -0.2, 0.7, 0.9, -0.1,
        ];
        let ds = sinkhorn_4x4_cpu(&logits, 1);
        for r in 0..4 {
            let row_sum: f32 = (0..4).map(|c| ds[r * 4 + c]).sum();
            assert!((row_sum - 1.0).abs() < 1e-4, "row {r} sum={row_sum}");
        }
        for c in 0..4 {
            let col_sum: f32 = (0..4).map(|r| ds[r * 4 + c]).sum();
            assert!((col_sum - 1.0).abs() < 1e-4, "col {c} sum={col_sum}");
        }
    }
}
