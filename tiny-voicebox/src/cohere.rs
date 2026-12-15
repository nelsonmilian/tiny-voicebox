//! Cohere Transcribe 2.0 Nano (`CohereLabs/cohere-transcribe-2.0-nano`, 450M, 14 languages,
//! Apache 2.0) pure-Rust speech-to-text engine powered by Hugging Face `candle` (Metal / CUDA / CPU).
//!
//! Supports both INT8 block-quantized `Q8_0` (`model.q8_0.gguf`, ~490 MB — fast quantized GEMM/GEMV
//! on Metal/CUDA/CPU) and full BF16 (`model.safetensors`, 912 MB), with:
//! - 14 languages (`ar, de, el, en, es, fr, it, ja, ko, nl, pl, pt, vi, zh`) + auto-LID (`auto`)
//! - `verbatim` (default) and `clean` (strips fillers/repetitions) transcript modes
//! - Energy-based quiet-point chunking for long audio (>30 s)
//! - Native 10 ms word-level timestamps via the encoder CTC head (layer 8) + dilated Conv1d
//!   word-boundary head (layer 18) and pure-Rust Viterbi + boundary DP (zero Python/torchaudio).

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{anyhow, bail, ensure, Context, Result};
use candle_core::quantized::{gguf_file, GgmlDType, QMatMul, QTensor};
use candle_core::{DType, Device, Module, Tensor};
use candle_nn::ops::{rms_norm, sigmoid, silu, softmax_last_dim};
use candle_nn::rotary_emb::rope;
use serde::Deserialize;
use unicode_normalization::UnicodeNormalization;

use crate::stt::{
    depthwise_conv1d_same, depthwise_conv2d_3x3_s2, hann_window_symmetric, rfft_power_512,
    split_audio_chunks_energy, SttOptions, TranscriptResult, WordTimestamp, STT_SAMPLE_RATE,
};

pub const COHERE_Q8_FILENAME: &str = "model.q8_0.gguf";
pub const COHERE_LANGUAGES: &[&str] = &[
    "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh",
];

const LOG_ZERO_GUARD: f32 = 5.960_464_5e-8; // 2^-24
const MEL_NORM_EPS: f64 = 1e-5;
const BN_EPS: f64 = 1e-5;
const GN_EPS: f64 = 1e-5;
const PREEMPHASIS: f32 = 0.97;
const DITHER: f32 = 1e-5;
const MAX_DECODE_TOKENS: usize = 512;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CohereQuant {
    Q8,
    Bf16,
}

// --------------------------------------------------------------------------- Config

#[derive(Debug, Clone, Deserialize)]
struct CohereConfig {
    encoder_config: CohereEncoderConfig,
    decoder_config: CohereDecoderConfig,
    #[serde(default)]
    alignment_head_config: Option<CohereAlignmentHeadConfig>,
    #[serde(default = "default_eos")]
    eos_token_id: u32,
    #[serde(default = "default_pad")]
    pad_token_id: u32,
}

#[derive(Debug, Clone, Deserialize)]
struct CohereEncoderConfig {
    hidden_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    #[serde(default = "default_rms_eps")]
    rms_norm_eps: f64,
    #[serde(default = "default_conv_kernel")]
    conv_kernel_size: usize,
    #[serde(default = "default_sub_factor")]
    subsampling_factor: usize,
    #[serde(default = "default_mel_bins")]
    num_mel_bins: usize,
    #[serde(default = "default_ff_scale")]
    feed_forward_residual_scale: f64,
    #[serde(default)]
    rope_parameters: Option<RopeParams>,
}

#[derive(Debug, Clone, Deserialize)]
struct CohereDecoderConfig {
    vocab_size: usize,
    #[serde(default)]
    _hidden_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    #[serde(default = "default_rms_eps")]
    rms_norm_eps: f64,
    #[serde(default)]
    rope_parameters: Option<RopeParams>,
}

#[derive(Debug, Clone, Deserialize)]
struct CohereAlignmentHeadConfig {
    word_timestamp_layer: usize,
    vocab_size: usize,
    word_boundary_layer: usize,
    hidden_size: usize,
    #[serde(default = "default_boundary_dilations")]
    word_boundary_dilations: Vec<usize>,
}

#[derive(Debug, Clone, Deserialize)]
struct RopeParams {
    #[serde(default = "default_rope_theta")]
    rope_theta: f64,
}

fn default_eos() -> u32 {
    3
}
fn default_pad() -> u32 {
    2
}
fn default_rms_eps() -> f64 {
    2.44140625e-10
}
fn default_conv_kernel() -> usize {
    9
}
fn default_sub_factor() -> usize {
    8
}
fn default_mel_bins() -> usize {
    128
}
fn default_ff_scale() -> f64 {
    0.5
}
fn default_rope_theta() -> f64 {
    10_000.0
}
fn default_boundary_dilations() -> Vec<usize> {
    vec![1, 2, 4, 8]
}

// --------------------------------------------------------------------------- Tokenizer & Alignment BPE

#[derive(Debug, Deserialize)]
struct HfTokJson {
    #[serde(default)]
    added_tokens: Vec<HfAddedTok>,
    model: HfTokModel,
}

#[derive(Debug, Deserialize)]
struct HfAddedTok {
    id: u32,
    content: String,
    #[serde(default)]
    special: bool,
}

#[derive(Debug, Deserialize)]
struct HfTokModel {
    vocab: HashMap<String, u32>,
    #[serde(default)]
    merges: Vec<serde_json::Value>,
}

struct CohereTokenizer {
    id_to_piece: Vec<String>,
    piece_to_id: HashMap<String, u32>,
    special_ids: HashSet<u32>,
}

impl CohereTokenizer {
    fn from_file(path: &Path) -> Result<Self> {
        let raw = fs::read_to_string(path)
            .with_context(|| format!("Failed to read {}", path.display()))?;
        let parsed: HfTokJson = serde_json::from_str(&raw)
            .with_context(|| format!("Failed to parse {}", path.display()))?;

        let mut max_id = parsed.model.vocab.values().copied().max().unwrap_or(0) as usize;
        for a in &parsed.added_tokens {
            max_id = max_id.max(a.id as usize);
        }
        let mut id_to_piece = vec![String::new(); max_id + 1];
        let mut piece_to_id = HashMap::with_capacity(parsed.model.vocab.len() + parsed.added_tokens.len());
        for (piece, id) in parsed.model.vocab {
            id_to_piece[id as usize] = piece.clone();
            piece_to_id.insert(piece, id);
        }
        let mut special_ids = HashSet::new();
        for a in parsed.added_tokens {
            id_to_piece[a.id as usize] = a.content.clone();
            piece_to_id.insert(a.content, a.id);
            if a.special {
                special_ids.insert(a.id);
            }
        }
        Ok(Self {
            id_to_piece,
            piece_to_id,
            special_ids,
        })
    }

    fn token_id(&self, token: &str) -> Result<u32> {
        self.piece_to_id
            .get(token)
            .copied()
            .with_context(|| format!("Missing token '{token}' in Cohere tokenizer.json"))
    }

    fn decode(&self, ids: &[u32], extra_skip: &[u32]) -> String {
        let mut bytes: Vec<u8> = Vec::with_capacity(ids.len() * 6);
        for &id in ids {
            if self.special_ids.contains(&id) || extra_skip.contains(&id) {
                continue;
            }
            let Some(piece) = self.id_to_piece.get(id as usize) else {
                continue;
            };
            if piece.is_empty() {
                continue;
            }
            if piece.len() == 6 && piece.starts_with("<0x") && piece.ends_with('>') {
                if let Ok(b) = u8::from_str_radix(&piece[3..5], 16) {
                    bytes.push(b);
                    continue;
                }
            }
            let replaced = piece.replace('\u{2581}', " ");
            bytes.extend_from_slice(replaced.as_bytes());
        }
        let s = String::from_utf8_lossy(&bytes);
        s.strip_prefix(' ').unwrap_or(&s).trim().to_string()
    }
}

/// Pure-Rust SentencePiece BPE encoder for `alignment_tokenizer/tokenizer.json` (14,965 CTC classes).
struct AlignmentTokenizer {
    vocab: HashMap<String, u32>,
    merge_ranks: HashMap<(String, String), usize>,
    byte_ids: [Option<u32>; 256],
    blank_id: u32,
}

impl AlignmentTokenizer {
    fn from_file(path: &Path) -> Result<Self> {
        let raw = fs::read_to_string(path)
            .with_context(|| format!("Failed to read {}", path.display()))?;
        let parsed: HfTokJson = serde_json::from_str(&raw)
            .with_context(|| format!("Failed to parse {}", path.display()))?;
        let mut vocab = parsed.model.vocab;
        for a in parsed.added_tokens {
            vocab.insert(a.content, a.id);
        }
        let blank_id = *vocab
            .get("\u{2581}")
            .context("alignment_tokenizer missing blank token '▁'")?;
        let mut byte_ids = [None; 256];
        for b in 0..=255u8 {
            let key = format!("<0x{b:02X}>");
            byte_ids[b as usize] = vocab.get(&key).copied();
        }
        let mut merge_ranks = HashMap::with_capacity(parsed.model.merges.len());
        for (rank, m) in parsed.model.merges.iter().enumerate() {
            let pair = match m {
                serde_json::Value::String(s) => {
                    let mut it = s.splitn(2, ' ');
                    match (it.next(), it.next()) {
                        (Some(a), Some(b)) => Some((a.to_string(), b.to_string())),
                        _ => None,
                    }
                }
                serde_json::Value::Array(arr) if arr.len() == 2 => {
                    match (arr[0].as_str(), arr[1].as_str()) {
                        (Some(a), Some(b)) => Some((a.to_string(), b.to_string())),
                        _ => None,
                    }
                }
                _ => None,
            };
            if let Some(p) = pair {
                merge_ranks.insert(p, rank);
            }
        }
        Ok(Self {
            vocab,
            merge_ranks,
            byte_ids,
            blank_id,
        })
    }

    /// Normalize a single word for CTC alignment: NFKC + lowercase + strip punctuation/symbols
    /// (preserving decimal points between digits).
    fn normalize_word(word: &str) -> String {
        let nfkc: String = word.nfkc().collect::<String>().to_lowercase();
        let chars: Vec<char> = nfkc.chars().collect();
        let mut out = String::with_capacity(nfkc.len());
        for (i, &c) in chars.iter().enumerate() {
            if c == '.' || c == '\u{066B}' {
                let prev_digit = i > 0 && chars[i - 1].is_numeric();
                let next_digit = i + 1 < chars.len() && chars[i + 1].is_numeric();
                if prev_digit && next_digit {
                    out.push('.');
                }
                continue;
            }
            if c.is_alphanumeric() {
                out.push(c);
            }
        }
        out
    }

    fn encode_word_labels(&self, word: &str) -> Vec<u32> {
        let norm = Self::normalize_word(word);
        if norm.is_empty() {
            return Vec::new();
        }
        let mut syms: Vec<String> = Vec::with_capacity(norm.len() + 1);
        syms.push("\u{2581}".to_string());
        for ch in norm.chars() {
            syms.push(ch.to_string());
        }
        // Standard BPE merge loop
        while syms.len() > 1 {
            let mut best_rank = usize::MAX;
            let mut best_pos = None;
            for i in 0..syms.len() - 1 {
                if let Some(&r) = self.merge_ranks.get(&(syms[i].clone(), syms[i + 1].clone())) {
                    if r < best_rank {
                        best_rank = r;
                        best_pos = Some(i);
                    }
                }
            }
            let Some(pos) = best_pos else {
                break;
            };
            let merged = format!("{}{}", syms[pos], syms[pos + 1]);
            syms[pos] = merged;
            syms.remove(pos + 1);
        }

        let mut ids = Vec::with_capacity(syms.len());
        for s in syms {
            if let Some(&id) = self.vocab.get(&s) {
                if id != self.blank_id {
                    ids.push(id);
                }
            } else {
                for b in s.as_bytes() {
                    if let Some(id) = self.byte_ids[*b as usize] {
                        if id != self.blank_id {
                            ids.push(id);
                        }
                    }
                }
            }
        }
        ids
    }
}

// --------------------------------------------------------------------------- Offline Q8_0 Quantizer

/// Quantize `dir/model.safetensors` (BF16, ~912 MB) to `dir/model.q8_0.gguf` (INT8 `Q8_0`, ~490 MB).
///
/// Squeezes 1x1 Conv1d weights (`pointwise_conv1`, `pointwise_conv2`, `aux_ctc.heads.8.net.1.weight`)
/// to 2D so they quantize cleanly to `Q8_0` as well, and pre-folds encoder Conv BatchNorm1d stats
/// into F32 `(bn_scale, bn_bias)`.
pub fn quantize_cohere_to_q8(dir: &Path, remove_bf16: bool, quiet: bool) -> Result<PathBuf> {
    let src_path = dir.join("model.safetensors");
    let dst_path = dir.join(COHERE_Q8_FILENAME);
    if !src_path.is_file() {
        if dst_path.is_file() {
            return Ok(dst_path);
        }
        bail!(
            "Cannot quantize Cohere Transcribe 2.0 Nano: {} not found",
            src_path.display()
        );
    }

    let t0 = Instant::now();
    let src_bytes = fs::metadata(&src_path).map(|m| m.len()).unwrap_or(0);
    if !quiet {
        eprintln!(
            "Quantizing Cohere Transcribe 2.0 Nano to INT8 (Q8_0): {} -> {} ...",
            src_path.display(),
            dst_path.display()
        );
    }

    let w = candle_core::safetensors::load(&src_path, &Device::Cpu)
        .with_context(|| format!("Failed to load {} on CPU", src_path.display()))?;

    let mut out_tensors: Vec<(String, QTensor)> = Vec::with_capacity(w.len());
    for (name, tensor) in &w {
        if name.ends_with(".num_batches_tracked") {
            continue;
        }
        // Squeeze 1x1 pointwise Conv1d weights to 2D for Q8_0 linear execution.
        let is_pw_1d = (name.ends_with(".conv.pointwise_conv1.weight")
            || name.ends_with(".conv.pointwise_conv2.weight")
            || name.ends_with(".net.1.weight"))
            && tensor.rank() == 3
            && tensor.dim(2)? == 1;

        let t = if is_pw_1d {
            tensor.squeeze(2)?.to_dtype(DType::F32)?.contiguous()?
        } else {
            tensor.to_dtype(DType::F32)?.contiguous()?
        };

        // Quantize large 2D linear/embedding matrices whose inner dim is divisible by 32.
        let keep_f32 = name.starts_with("preprocessor.")
            || name.ends_with(".sub")
            || t.rank() != 2
            || t.dim(1)? % 32 != 0
            || t.elem_count() < 16_384;

        let q = if keep_f32 {
            QTensor::quantize(&t, GgmlDType::F32)?
        } else {
            QTensor::quantize(&t, GgmlDType::Q8_0)?
        };
        out_tensors.push((name.clone(), q));
    }

    out_tensors.sort_by(|a, b| a.0.cmp(&b.0));

    let tmp_path = dst_path.with_extension(format!("gguf.tmp.{}", std::process::id()));
    let write_res: Result<()> = (|| {
        let mut writer = BufWriter::new(
            File::create(&tmp_path)
                .with_context(|| format!("Failed to create {}", tmp_path.display()))?,
        );
        let refs: Vec<(&str, &QTensor)> = out_tensors.iter().map(|(k, v)| (k.as_str(), v)).collect();
        gguf_file::write(&mut writer, &[], &refs)?;
        Ok(())
    })();
    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(e);
    }
    fs::rename(&tmp_path, &dst_path)
        .with_context(|| format!("Failed to move {} -> {}", tmp_path.display(), dst_path.display()))?;

    let dst_bytes = fs::metadata(&dst_path).map(|m| m.len()).unwrap_or(0);
    if remove_bf16 {
        let _ = fs::remove_file(&src_path);
    }
    if !quiet {
        eprintln!(
            "  quantized Q8_0 in {:.1}s: {:.1} MB -> {:.1} MB{}",
            t0.elapsed().as_secs_f64(),
            src_bytes as f64 / (1024.0 * 1024.0),
            dst_bytes as f64 / (1024.0 * 1024.0),
            if remove_bf16 { " (removed BF16 copy)" } else { "" }
        );
    }
    Ok(dst_path)
}

// --------------------------------------------------------------------------- Linear & Weight Store

enum WeightStore {
    Safetensors(HashMap<String, Tensor>),
    Gguf {
        content: gguf_file::Content,
        file: File,
    },
}

impl WeightStore {
    fn get_f32(&mut self, name: &str, dev: &Device) -> Result<Tensor> {
        match self {
            Self::Safetensors(map) => {
                let t = map
                    .get(name)
                    .with_context(|| format!("Missing tensor '{name}' in safetensors"))?;
                Ok(t.to_dtype(DType::F32)?.to_device(dev)?.contiguous()?)
            }
            Self::Gguf { content, file } => {
                let qt = content
                    .tensor(file, name, dev)
                    .with_context(|| format!("Missing tensor '{name}' in model.q8_0.gguf"))?;
                Ok(qt.dequantize(dev)?.contiguous()?)
            }
        }
    }

    fn get_opt_f32(&mut self, name: &str, dev: &Device) -> Result<Option<Tensor>> {
        match self {
            Self::Safetensors(map) => match map.get(name) {
                Some(t) => Ok(Some(t.to_dtype(DType::F32)?.to_device(dev)?.contiguous()?)),
                None => Ok(None),
            },
            Self::Gguf { content, file } => {
                if !content.tensor_infos.contains_key(name) {
                    return Ok(None);
                }
                let qt = content.tensor(file, name, dev)?;
                Ok(Some(qt.dequantize(dev)?.contiguous()?))
            }
        }
    }

    fn get_linear(&mut self, weight_name: &str, bias_name: Option<&str>, dev: &Device) -> Result<CohereLinear> {
        let bias = match bias_name {
            Some(bn) => Some(self.get_f32(bn, dev)?),
            None => None,
        };
        match self {
            Self::Safetensors(map) => {
                let raw = map
                    .get(weight_name)
                    .with_context(|| format!("Missing linear '{weight_name}'"))?;
                let w = if raw.rank() == 3 && raw.dim(2)? == 1 {
                    raw.squeeze(2)?
                } else {
                    raw.clone()
                };
                let w_t = w.to_dtype(DType::F32)?.to_device(dev)?.t()?.contiguous()?;
                Ok(CohereLinear {
                    proj: LinearProj::Dense(w_t),
                    bias,
                })
            }
            Self::Gguf { content, file } => {
                let qt = content
                    .tensor(file, weight_name, dev)
                    .with_context(|| format!("Missing linear '{weight_name}' in GGUF"))?;
                let proj = if matches!(qt.dtype(), GgmlDType::Q8_0) {
                    LinearProj::Quantized(QMatMul::from_qtensor(qt)?)
                } else {
                    let t = qt.dequantize(dev)?;
                    let t2 = if t.rank() == 3 && t.dim(2)? == 1 {
                        t.squeeze(2)?
                    } else {
                        t
                    };
                    LinearProj::Dense(t2.t()?.contiguous()?)
                };
                Ok(CohereLinear { proj, bias })
            }
        }
    }
}

enum LinearProj {
    Dense(Tensor), // (in, out) pre-transposed F32
    Quantized(QMatMul),
}

struct CohereLinear {
    proj: LinearProj,
    bias: Option<Tensor>,
}

impl CohereLinear {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let y = match &self.proj {
            LinearProj::Dense(w_t) => x.broadcast_matmul(w_t)?,
            LinearProj::Quantized(qm) => {
                let dims = x.dims();
                if dims.len() == 3 {
                    let (b, t, c) = (dims[0], dims[1], dims[2]);
                    let flat = x.reshape((b * t, c))?.contiguous()?;
                    let out = qm.forward(&flat)?;
                    let out_dim = out.dim(1)?;
                    out.reshape((b, t, out_dim))?
                } else {
                    qm.forward(x)?
                }
            }
        };
        match &self.bias {
            Some(b) => Ok(y.broadcast_add(b)?),
            None => Ok(y),
        }
    }
}

// --------------------------------------------------------------------------- Model Layers

struct PreEncode {
    conv0_w: Tensor, // (256, 1, 3, 3)
    conv0_b: Tensor, // (1, 256, 1, 1)
    conv2_dw: [Tensor; 9],
    conv2_b: Tensor, // (1, 256, 1, 1)
    conv3_pw: CohereLinear,
    conv5_dw: [Tensor; 9],
    conv5_b: Tensor,
    conv6_pw: CohereLinear,
    out: CohereLinear,
}

impl PreEncode {
    fn forward(&self, mel: &Tensor) -> Result<Tensor> {
        // mel: (1, T_mel, 128) -> (1, 1, T_mel, 128)
        let x = mel.unsqueeze(1)?;
        let x = silu(&x.conv2d(&self.conv0_w, 1, 2, 1, 1)?.broadcast_add(&self.conv0_b)?)?;

        // Stage 1: depthwise 3x3 s=2 -> pointwise 1x1 -> silu
        let x = depthwise_conv2d_3x3_s2(&x, &self.conv2_dw, Some(&self.conv2_b))?;
        let x = self
            .conv3_pw
            .forward(&x.permute((0, 2, 3, 1))?.contiguous()?)?;
        let x = silu(&x)?.permute((0, 3, 1, 2))?.contiguous()?;

        // Stage 2: depthwise 3x3 s=2 -> pointwise 1x1 -> silu
        let x = depthwise_conv2d_3x3_s2(&x, &self.conv5_dw, Some(&self.conv5_b))?;
        let x = self
            .conv6_pw
            .forward(&x.permute((0, 2, 3, 1))?.contiguous()?)?;
        let x = silu(&x)?.permute((0, 3, 1, 2))?.contiguous()?;

        // (1, 256, T_enc, 16) -> (1, T_enc, 4096) -> (1, T_enc, 768)
        let (b, c, t, f) = x.dims4()?;
        let flat = x.transpose(1, 2)?.contiguous()?.reshape((b, t, c * f))?;
        self.out.forward(&flat)
    }
}

struct SwiGluMlp {
    gate: CohereLinear,
    up: CohereLinear,
    down: CohereLinear,
}

impl SwiGluMlp {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let g = silu(&self.gate.forward(x)?)?;
        let u = self.up.forward(x)?;
        self.down.forward(&(g * u)?)
    }
}

struct CohereEncoderLayer {
    norm_ff1: Tensor,
    ff1: SwiGluMlp,
    norm_attn: Tensor,
    q_proj: CohereLinear,
    k_proj: CohereLinear,
    v_proj: CohereLinear,
    o_proj: CohereLinear,
    q_norm: Tensor,
    k_norm: Tensor,
    norm_conv: Tensor,
    pw1: CohereLinear,      // (768 -> 1536)
    dw_taps: Vec<Tensor>,   // 9 tensors of (1, 768, 1)
    dw_bias: Tensor,        // (1, 768, 1)
    bn_scale: Tensor,       // (1, 768, 1) pre-folded batch norm
    bn_bias: Tensor,        // (1, 768, 1)
    pw2: CohereLinear,      // (768 -> 768)
    norm_ff2: Tensor,
    ff2: SwiGluMlp,
}

impl CohereEncoderLayer {
    fn forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        heads: usize,
        head_dim: usize,
        rms_eps: f32,
        ff_scale: f64,
    ) -> Result<Tensor> {
        let (b, t_len, _) = x.dims3()?;
        // 1. FF1 (0.5x residual)
        let h = self.ff1.forward(&rms_norm(x, &self.norm_ff1, rms_eps)?)?;
        let x = (x + &(h * ff_scale)?)?;

        // 2. Bidirectional Self-Attention with per-head QK RMSNorm before split-half RoPE
        let xn = rms_norm(&x, &self.norm_attn, rms_eps)?;
        let q = self
            .q_proj
            .forward(&xn)?
            .reshape((b, t_len, heads, head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let k = self
            .k_proj
            .forward(&xn)?
            .reshape((b, t_len, heads, head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let v = self
            .v_proj
            .forward(&xn)?
            .reshape((b, t_len, heads, head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        let q = rope(&rms_norm(&q, &self.q_norm, rms_eps)?.contiguous()?, cos, sin)?;
        let k = rope(&rms_norm(&k, &self.k_norm, rms_eps)?.contiguous()?, cos, sin)?;

        let scale = 1.0 / (head_dim as f64).sqrt();
        let scores = (q.matmul(&k.transpose(2, 3)?.contiguous()?)? * scale)?;
        let probs = softmax_last_dim(&scores)?;
        let attn = probs
            .matmul(&v)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, t_len, heads * head_dim))?;
        let x = (&x + &self.o_proj.forward(&attn)?)?;

        // 3. Conformer Conv Module: PW1 -> GLU -> DW1D(k=9) -> BN -> SiLU -> PW2
        let hc = self.pw1.forward(&rms_norm(&x, &self.norm_conv, rms_eps)?)?;
        let half = hc.dim(2)? / 2;
        let a = hc.narrow(2, 0, half)?;
        let g = sigmoid(&hc.narrow(2, half, half)?)?;
        let hc = (a * g)?.transpose(1, 2)?.contiguous()?;
        let hc = depthwise_conv1d_same(&hc, &self.dw_taps, Some(&self.dw_bias))?;
        let hc = silu(&hc.broadcast_mul(&self.bn_scale)?.broadcast_add(&self.bn_bias)?)?;
        let hc = self.pw2.forward(&hc.transpose(1, 2)?.contiguous()?)?;
        let x = (&x + &hc)?;

        // 4. FF2 (0.5x residual)
        let h2 = self.ff2.forward(&rms_norm(&x, &self.norm_ff2, rms_eps)?)?;
        Ok((&x + &(h2 * ff_scale)?)?)
    }
}

struct CohereDecoderLayer {
    self_norm: Tensor,
    sa_q: CohereLinear,
    sa_k: CohereLinear,
    sa_v: CohereLinear,
    sa_o: CohereLinear,
    sa_q_norm: Tensor,
    sa_k_norm: Tensor,

    cross_norm: Tensor,
    ca_q: CohereLinear,
    ca_k: CohereLinear,
    ca_v: CohereLinear,
    ca_o: CohereLinear,
    ca_q_norm: Tensor,
    ca_k_norm: Tensor,

    ffn_norm: Tensor,
    ffn: SwiGluMlp,
}

struct CohereDecCache {
    self_k: Option<Tensor>,
    self_v: Option<Tensor>,
    cross_k: Tensor,
    cross_v: Tensor,
}

struct BoundaryBlock {
    norm_w: Tensor, // (1, C, 1)
    norm_b: Tensor, // (1, C, 1)
    conv_w: Tensor, // (256, 256, 5)
    conv_b: Tensor, // (1, 256, 1)
    pw_w: Tensor,   // (256, 256, 1)
    pw_b: Tensor,   // (1, 256, 1)
    dilation: usize,
}

struct CohereAlignmentHeads {
    word_timestamp_layer: usize,
    word_boundary_layer: usize,
    ctc_head: CohereLinear, // (768 -> 14965) + bias
    enc_proj: CohereLinear, // (768 -> 256) + bias
    sub: Tensor,            // (1, 1, 8, 256)
    mel_proj_w: Tensor,     // (256, 128, 5)
    mel_proj_b: Tensor,     // (1, 256, 1)
    blocks: Vec<BoundaryBlock>,
    out_w: Tensor,          // (2, 256, 1)
    out_b: Tensor,          // (1, 2, 1)
}

fn group_norm_1(x: &Tensor, w: &Tensor, b: &Tensor) -> Result<Tensor> {
    // x: (1, C, T) -> normalize across (C, T)
    let mean = x.mean_all()?;
    let xc = x.broadcast_sub(&mean)?;
    let var = xc.sqr()?.mean_all()?;
    let inv = (var + GN_EPS)?.sqrt()?.recip()?;
    Ok(xc.broadcast_mul(&inv)?.broadcast_mul(w)?.broadcast_add(b)?)
}

impl CohereAlignmentHeads {
    fn compute_ctc_log_probs(&self, hidden_l8: &Tensor) -> Result<Vec<Vec<f32>>> {
        let logits = self.ctc_head.forward(hidden_l8)?; // (1, T_enc, V)
        let (_, t_enc, vocab) = logits.dims3()?;
        let flat = logits.flatten_all()?.to_vec1::<f32>()?;
        let mut out = Vec::with_capacity(t_enc);
        for t in 0..t_enc {
            let row = &flat[t * vocab..(t + 1) * vocab];
            let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum_exp: f32 = row.iter().map(|&v| (v - mx).exp()).sum();
            let lse = mx + sum_exp.ln();
            out.push(row.iter().map(|&v| v - lse).collect());
        }
        Ok(out)
    }

    fn compute_boundary_log_sig(&self, hidden_l18: &Tensor, mel: &Tensor) -> Result<(Vec<f64>, Vec<f64>)> {
        // hidden_l18: (1, T_enc, 768), mel: (1, T_mel, 128)
        let t_mel = mel.dim(1)?;
        let ep = self.enc_proj.forward(hidden_l18)?; // (1, T_enc, 256)
        let (b, t_enc, c) = ep.dims3()?;
        let up = ep
            .unsqueeze(2)?
            .broadcast_add(&self.sub)? // (1, T_enc, 8, 256)
            .reshape((b, t_enc * 8, c))?;
        let up_len = up.dim(1)?;
        let up_aligned = if up_len < t_mel {
            up.pad_with_zeros(1, 0, t_mel - up_len)?
        } else {
            up.narrow(1, 0, t_mel)?
        };
        let mel_t = mel.transpose(1, 2)?.contiguous()?; // (1, 128, T_mel)
        let mel_p = mel_t
            .conv1d(&self.mel_proj_w, 2, 1, 1, 1)?
            .broadcast_add(&self.mel_proj_b)?;
        let mut h = (up_aligned.transpose(1, 2)?.contiguous()? + mel_p)?;

        for blk in &self.blocks {
            let res = h.clone();
            let x = group_norm_1(&h, &blk.norm_w, &blk.norm_b)?;
            let pad = blk.dilation * 2;
            let x = x
                .conv1d(&blk.conv_w, pad, 1, blk.dilation, 1)?
                .broadcast_add(&blk.conv_b)?;
            let x = silu(&x)?;
            let x = x
                .conv1d(&blk.pw_w, 0, 1, 1, 1)?
                .broadcast_add(&blk.pw_b)?;
            h = (res + x)?;
        }

        let logits = h
            .conv1d(&self.out_w, 0, 1, 1, 1)?
            .broadcast_add(&self.out_b)?
            .transpose(1, 2)?
            .contiguous()?
            .flatten_all()?
            .to_vec1::<f32>()?; // length 2 * t_mel

        let log_sig = |x: f32| -> f64 {
            let xd = x as f64;
            if xd >= 0.0 {
                -((-xd).exp().ln_1p())
            } else {
                xd - (xd.exp().ln_1p())
            }
        };
        let mut start_s = Vec::with_capacity(t_mel + 1);
        let mut end_s = Vec::with_capacity(t_mel + 1);
        for t in 0..t_mel {
            start_s.push(log_sig(logits[t * 2]));
            end_s.push(log_sig(logits[t * 2 + 1]));
        }
        // Repeat final position so the last word can end on frame t_mel (matches processing_cohere_asr_v2.py line 738).
        if let (Some(&ls), Some(&le)) = (start_s.last(), end_s.last()) {
            start_s.push(ls);
            end_s.push(le);
        }
        Ok((start_s, end_s))
    }
}

// --------------------------------------------------------------------------- Pure-Rust CTC & Boundary Alignment

/// Pure-Rust CTC Viterbi forced alignment (mirrors `torchaudio.functional.forced_align` + `merge_tokens`).
/// Returns `(start_frame, end_frame_exclusive)` for each target label in `labels`.
fn ctc_forced_align(
    log_probs: &[Vec<f32>],
    labels: &[u32],
    blank_id: u32,
) -> Option<Vec<(usize, usize)>> {
    let t_len = log_probs.len();
    let m = labels.len();
    if m == 0 || t_len == 0 {
        return Some(Vec::new());
    }
    let repeats = labels.windows(2).filter(|w| w[0] == w[1]).count();
    let split = if t_len >= m + repeats {
        1usize
    } else if t_len * 2 >= m + repeats {
        2usize
    } else {
        return None;
    };
    let eff_t = t_len * split;
    let s_len = 2 * m + 1;
    let neg_inf = f32::NEG_INFINITY;

    let mut prev = vec![neg_inf; s_len];
    let mut curr = vec![neg_inf; s_len];
    let mut back = vec![0u8; eff_t * s_len]; // 0 = stay, 1 = s-1, 2 = s-2

    let frame_lp = |t: usize, tok: u32| -> f32 { log_probs[t / split][tok as usize] };

    prev[0] = frame_lp(0, blank_id);
    if s_len > 1 {
        prev[1] = frame_lp(0, labels[0]);
    }

    for t in 1..eff_t {
        curr.fill(neg_inf);
        for s in 0..s_len {
            let tok = if s % 2 == 0 { blank_id } else { labels[s / 2] };
            let emit = frame_lp(t, tok);

            let mut best = prev[s];
            let mut step = 0u8;
            if s >= 1 && prev[s - 1] > best {
                best = prev[s - 1];
                step = 1;
            }
            if s >= 2 && s % 2 == 1 && labels[s / 2] != labels[s / 2 - 1] && prev[s - 2] > best {
                best = prev[s - 2];
                step = 2;
            }
            if best > neg_inf / 2.0 {
                curr[s] = best + emit;
                back[t * s_len + s] = step;
            }
        }
        std::mem::swap(&mut prev, &mut curr);
    }

    // Best final state is either last label (s_len - 2) or trailing blank (s_len - 1).
    let mut state = if prev[s_len - 1] >= prev[s_len - 2] {
        s_len - 1
    } else {
        s_len - 2
    };
    if !prev[state].is_finite() {
        return None;
    }

    let mut path = vec![0usize; eff_t];
    for t in (0..eff_t).rev() {
        path[t] = state;
        if t > 0 {
            state -= back[t * s_len + state] as usize;
        }
    }

    // Extract `(start, end)` in spectrogram frames (8 / split frames per CTC frame).
    let step_frames = 8 / split;
    let mut spans = vec![(0usize, 0usize); m];
    let mut seen = vec![false; m];
    for (t, &s) in path.iter().enumerate() {
        if s % 2 == 1 {
            let li = s / 2;
            let f_start = t * step_frames;
            let f_end = (t + 1) * step_frames;
            if !seen[li] {
                spans[li] = (f_start, f_end);
                seen[li] = true;
            } else {
                spans[li].1 = f_end;
            }
        }
    }
    if seen.iter().all(|&x| x) {
        Some(spans)
    } else {
        None
    }
}

/// Exact port of `processing_cohere_asr_v2.py::_place_word_boundaries`.
fn place_word_boundaries(
    start_scores: &[f64],
    end_scores: &[f64],
    anchors: &[(f64, f64)],
    window: f64,
    penalty: f64,
    min_duration: usize,
) -> Option<Vec<(usize, usize)>> {
    if anchors.is_empty() {
        return Some(Vec::new());
    }
    let num_pos = start_scores.len();
    let unreachable = -1e18f64;
    let mut prev_start = 0usize;
    let mut prev_vals: Option<Vec<f64>> = None;
    let mut prev_best: Vec<f64> = Vec::new();
    let mut prev_best_idx: Vec<usize> = Vec::new();
    let mut backpointers: Vec<Option<(usize, Vec<usize>)>> = Vec::with_capacity(2 * anchors.len());

    for boundary in 0..2 * anchors.len() {
        let anchor = if boundary % 2 == 0 {
            anchors[boundary / 2].0
        } else {
            anchors[boundary / 2].1
        };
        let low = (anchor - window).floor().max(0.0) as usize;
        let high = ((anchor + window).ceil() as isize).min(num_pos as isize - 1) as isize;
        if (low as isize) > high {
            return None;
        }
        let high = high as usize;
        let len = high - low + 1;
        let score_arr = if boundary % 2 == 0 {
            start_scores
        } else {
            end_scores
        };

        let mut values = vec![unreachable; len];
        if prev_vals.is_none() {
            for i in 0..len {
                let p = low + i;
                values[i] = score_arr[p] - penalty * (p as f64 - anchor).abs();
            }
            backpointers.push(None);
        } else {
            let prev_len = prev_vals.as_ref().unwrap().len();
            let gap = if boundary % 2 == 1 { min_duration } else { 0 };
            let mut bp = vec![0usize; len];
            for i in 0..len {
                let p = low + i;
                let s_val = score_arr[p] - penalty * (p as f64 - anchor).abs();
                if p >= gap && (p - gap) >= prev_start {
                    let latest = (p - gap - prev_start).min(prev_len - 1);
                    let b = prev_best[latest];
                    if b > unreachable / 2.0 {
                        values[i] = s_val + b;
                        bp[i] = prev_best_idx[latest];
                    }
                }
            }
            backpointers.push(Some((prev_start, bp)));
        }

        let vmax = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if vmax < unreachable / 2.0 {
            return None;
        }
        prev_start = low;
        prev_best = vec![unreachable; len];
        prev_best_idx = vec![0usize; len];
        let mut run_max = unreachable;
        let mut run_idx = 0usize;
        for i in 0..len {
            if values[i] >= run_max {
                run_max = values[i];
                run_idx = i;
            }
            prev_best[i] = run_max;
            prev_best_idx[i] = run_idx;
        }
        prev_vals = Some(values);
    }

    let last_vals = prev_vals.as_ref()?;
    let (best_rel, _) = last_vals
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))?;
    let mut pos = prev_start + best_rel;
    let mut path = Vec::with_capacity(2 * anchors.len());
    path.push(pos);
    let mut win_start = prev_start;
    for b in (1..2 * anchors.len()).rev() {
        let (st, ref idxs) = backpointers[b].as_ref()?;
        pos = *st + idxs[pos - win_start];
        win_start = *st;
        path.push(pos);
    }
    path.reverse();
    Some((0..anchors.len()).map(|w| (path[2 * w], path[2 * w + 1])).collect())
}

// --------------------------------------------------------------------------- Cohere Engine

pub struct CohereStt {
    device: Device,
    backend_label: String,
    enc_heads: usize,
    enc_head_dim: usize,
    enc_rms_eps: f32,
    enc_ff_scale: f64,
    enc_rope_theta: f64,
    dec_heads: usize,
    dec_kv_heads: usize,
    dec_head_dim: usize,
    dec_rms_eps: f32,
    dec_rope_theta: f64,
    eos_token_id: u32,
    pad_token_id: u32,

    hann_win: Vec<f32>,
    mel_fb: Vec<f32>, // (128, 257) row-major
    tokenizer: CohereTokenizer,
    align_tokenizer: Option<AlignmentTokenizer>,

    pre_encode: PreEncode,
    enc_layers: Vec<CohereEncoderLayer>,
    enc_final_norm: Tensor,
    encoder_bridge: CohereLinear,

    embed_table: Tensor,    // (16384, 1024) F32 for token lookup
    lm_head: CohereLinear,  // tied (16384, 1024) Q8_0 or F32
    dec_layers: Vec<CohereDecoderLayer>,
    dec_final_norm: Tensor,

    alignment_heads: Option<CohereAlignmentHeads>,
}

fn slaney_mel_filterbank(n_fft: usize, n_mels: usize, sample_rate: u32) -> Vec<f32> {
    let n_freqs = n_fft / 2 + 1;
    let f_min = 0.0f64;
    let f_max = sample_rate as f64 / 2.0;
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = (6.4f64).ln() / 27.0;

    let hz_to_mel = |f: f64| -> f64 {
        if f >= min_log_hz {
            min_log_mel + (f / min_log_hz).ln() / logstep
        } else {
            f / f_sp
        }
    };
    let mel_to_hz = |m: f64| -> f64 {
        if m >= min_log_mel {
            min_log_hz * ((m - min_log_mel) * logstep).exp()
        } else {
            m * f_sp
        }
    };

    let m_min = hz_to_mel(f_min);
    let m_max = hz_to_mel(f_max);
    let mut f_pts = Vec::with_capacity(n_mels + 2);
    for i in 0..(n_mels + 2) {
        let m = m_min + (m_max - m_min) * (i as f64) / ((n_mels + 1) as f64);
        f_pts.push(mel_to_hz(m));
    }

    let mut fb = vec![0.0f32; n_mels * n_freqs];
    for m in 0..n_mels {
        let lo = f_pts[m];
        let mid = f_pts[m + 1];
        let hi = f_pts[m + 2];
        let enorm = 2.0 / (hi - lo);
        for k in 0..n_freqs {
            let f = f_max * (k as f64) / ((n_freqs - 1) as f64);
            let w = ((f - lo) / (mid - lo)).min((hi - f) / (hi - mid)).max(0.0);
            fb[m * n_freqs + k] = (w * enorm) as f32;
        }
    }
    fb
}

fn split_dw_conv2d_3x3(w: &Tensor) -> Result<[Tensor; 9]> {
    // w: (C, 1, 3, 3) -> 9 tensors of (1, C, 1, 1)
    let c = w.dim(0)?;
    let flat = w.reshape((c, 9))?;
    let mut taps = Vec::with_capacity(9);
    for k in 0..9 {
        taps.push(flat.narrow(1, k, 1)?.reshape((1, c, 1, 1))?.contiguous()?);
    }
    taps.try_into().map_err(|_| anyhow!("9 taps expected"))
}

fn split_dw_conv1d(w: &Tensor) -> Result<Vec<Tensor>> {
    // w: (C, 1, K) -> K tensors of (1, C, 1)
    let (c, _, k_size) = w.dims3()?;
    let mut taps = Vec::with_capacity(k_size);
    for k in 0..k_size {
        taps.push(w.narrow(2, k, 1)?.reshape((1, c, 1))?.contiguous()?);
    }
    Ok(taps)
}

impl CohereStt {
    pub fn load(
        model_dir: &Path,
        device: Device,
        backend_label: String,
        quant: CohereQuant,
        quiet: bool,
    ) -> Result<Self> {
        let cfg_raw = fs::read_to_string(model_dir.join("config.json"))
            .with_context(|| format!("Failed to read {}/config.json", model_dir.display()))?;
        let cfg: CohereConfig = serde_json::from_str(&cfg_raw)?;
        let tokenizer = CohereTokenizer::from_file(&model_dir.join("tokenizer.json"))?;
        let align_tok_path = model_dir.join("alignment_tokenizer").join("tokenizer.json");
        let align_tokenizer = if align_tok_path.is_file() {
            Some(AlignmentTokenizer::from_file(&align_tok_path)?)
        } else {
            None
        };

        let gguf_path = model_dir.join(COHERE_Q8_FILENAME);
        let st_path = model_dir.join("model.safetensors");

        let use_gguf = match quant {
            CohereQuant::Q8 => {
                if !gguf_path.is_file() && st_path.is_file() {
                    quantize_cohere_to_q8(model_dir, true, quiet)?;
                }
                gguf_path.is_file()
            }
            CohereQuant::Bf16 => !st_path.is_file() && gguf_path.is_file(),
        };

        let mut store = if use_gguf {
            let mut file = File::open(&gguf_path)
                .with_context(|| format!("Failed to open {}", gguf_path.display()))?;
            let content = gguf_file::Content::read(&mut file)
                .with_context(|| format!("Failed to parse {}", gguf_path.display()))?;
            WeightStore::Gguf { content, file }
        } else {
            let map = candle_core::safetensors::load(&st_path, &Device::Cpu)
                .with_context(|| format!("Failed to load {}", st_path.display()))?;
            WeightStore::Safetensors(map)
        };

        // Load exact mel filterbank & window from checkpoint if present (fallback to Slaney).
        let mel_fb = if let Some(fb_t) = store.get_opt_f32("preprocessor.featurizer.fb", &Device::Cpu)? {
            fb_t.flatten_all()?.to_vec1::<f32>()?
        } else {
            slaney_mel_filterbank(512, cfg.encoder_config.num_mel_bins, STT_SAMPLE_RATE)
        };
        let hann_win = if let Some(w_t) = store.get_opt_f32("preprocessor.featurizer.window", &Device::Cpu)? {
            w_t.flatten_all()?.to_vec1::<f32>()?
        } else {
            hann_window_symmetric(400)
        };

        // Subsampling Conv2d stem (`encoder.pre_encode.*`)
        let conv0_w = store.get_f32("encoder.pre_encode.conv.0.weight", &device)?;
        let conv0_b = store
            .get_f32("encoder.pre_encode.conv.0.bias", &device)?
            .reshape((1, 256, 1, 1))?;
        let conv2_dw = split_dw_conv2d_3x3(&store.get_f32("encoder.pre_encode.conv.2.weight", &device)?)?;
        let conv2_b = store
            .get_f32("encoder.pre_encode.conv.2.bias", &device)?
            .reshape((1, 256, 1, 1))?;
        let conv3_w = store
            .get_f32("encoder.pre_encode.conv.3.weight", &device)?
            .reshape((256, 256))?
            .t()?
            .contiguous()?;
        let conv3_b = store.get_f32("encoder.pre_encode.conv.3.bias", &device)?;
        let conv3_pw = CohereLinear {
            proj: LinearProj::Dense(conv3_w),
            bias: Some(conv3_b),
        };
        let conv5_dw = split_dw_conv2d_3x3(&store.get_f32("encoder.pre_encode.conv.5.weight", &device)?)?;
        let conv5_b = store
            .get_f32("encoder.pre_encode.conv.5.bias", &device)?
            .reshape((1, 256, 1, 1))?;
        let conv6_w = store
            .get_f32("encoder.pre_encode.conv.6.weight", &device)?
            .reshape((256, 256))?
            .t()?
            .contiguous()?;
        let conv6_b = store.get_f32("encoder.pre_encode.conv.6.bias", &device)?;
        let conv6_pw = CohereLinear {
            proj: LinearProj::Dense(conv6_w),
            bias: Some(conv6_b),
        };
        let pre_out = store.get_linear(
            "encoder.pre_encode.out.weight",
            Some("encoder.pre_encode.out.bias"),
            &device,
        )?;
        let pre_encode = PreEncode {
            conv0_w,
            conv0_b,
            conv2_dw,
            conv2_b,
            conv3_pw,
            conv5_dw,
            conv5_b,
            conv6_pw,
            out: pre_out,
        };

        // 24 FastConformer encoder layers
        let mut enc_layers = Vec::with_capacity(cfg.encoder_config.num_hidden_layers);
        for i in 0..cfg.encoder_config.num_hidden_layers {
            let p = format!("encoder.layers.{i}");
            let norm_ff1 = store.get_f32(&format!("{p}.norm_feed_forward1.weight"), &device)?;
            let ff1 = SwiGluMlp {
                gate: store.get_linear(
                    &format!("{p}.feed_forward1.gate_proj.weight"),
                    Some(&format!("{p}.feed_forward1.gate_proj.bias")),
                    &device,
                )?,
                up: store.get_linear(
                    &format!("{p}.feed_forward1.up_proj.weight"),
                    Some(&format!("{p}.feed_forward1.up_proj.bias")),
                    &device,
                )?,
                down: store.get_linear(
                    &format!("{p}.feed_forward1.down_proj.weight"),
                    Some(&format!("{p}.feed_forward1.down_proj.bias")),
                    &device,
                )?,
            };
            let norm_attn = store.get_f32(&format!("{p}.norm_self_att.weight"), &device)?;
            let q_proj = store.get_linear(&format!("{p}.self_attn.linear_q.weight"), None, &device)?;
            let k_proj = store.get_linear(&format!("{p}.self_attn.linear_k.weight"), None, &device)?;
            let v_proj = store.get_linear(&format!("{p}.self_attn.linear_v.weight"), None, &device)?;
            let o_proj = store.get_linear(
                &format!("{p}.self_attn.linear_out.weight"),
                Some(&format!("{p}.self_attn.linear_out.bias")),
                &device,
            )?;
            let q_norm = store.get_f32(&format!("{p}.self_attn.q_norm.weight"), &device)?;
            let k_norm = store.get_f32(&format!("{p}.self_attn.k_norm.weight"), &device)?;

            let norm_conv = store.get_f32(&format!("{p}.norm_conv.weight"), &device)?;
            let pw1 = store.get_linear(
                &format!("{p}.conv.pointwise_conv1.weight"),
                Some(&format!("{p}.conv.pointwise_conv1.bias")),
                &device,
            )?;
            let dw_w = store.get_f32(&format!("{p}.conv.depthwise_conv.weight"), &device)?;
            let dw_taps = split_dw_conv1d(&dw_w)?;
            let dw_bias = store
                .get_f32(&format!("{p}.conv.depthwise_conv.bias"), &device)?
                .reshape((1, cfg.encoder_config.hidden_size, 1))?;

            // Pre-fold BatchNorm1d inference parameters: y = x * scale + shift
            let bn_w = store.get_f32(&format!("{p}.conv.batch_norm.weight"), &device)?;
            let bn_b = store.get_f32(&format!("{p}.conv.batch_norm.bias"), &device)?;
            let bn_mean = store.get_f32(&format!("{p}.conv.batch_norm.running_mean"), &device)?;
            let bn_var = store.get_f32(&format!("{p}.conv.batch_norm.running_var"), &device)?;
            let inv_std = (bn_var + BN_EPS)?.sqrt()?.recip()?;
            let scale_1d = (&bn_w * &inv_std)?;
            let bn_scale = scale_1d.reshape((1, cfg.encoder_config.hidden_size, 1))?;
            let bn_bias = (&bn_b - &(&bn_mean * &scale_1d)?)?
                .reshape((1, cfg.encoder_config.hidden_size, 1))?;

            let pw2 = store.get_linear(
                &format!("{p}.conv.pointwise_conv2.weight"),
                Some(&format!("{p}.conv.pointwise_conv2.bias")),
                &device,
            )?;

            let norm_ff2 = store.get_f32(&format!("{p}.norm_feed_forward2.weight"), &device)?;
            let ff2 = SwiGluMlp {
                gate: store.get_linear(
                    &format!("{p}.feed_forward2.gate_proj.weight"),
                    Some(&format!("{p}.feed_forward2.gate_proj.bias")),
                    &device,
                )?,
                up: store.get_linear(
                    &format!("{p}.feed_forward2.up_proj.weight"),
                    Some(&format!("{p}.feed_forward2.up_proj.bias")),
                    &device,
                )?,
                down: store.get_linear(
                    &format!("{p}.feed_forward2.down_proj.weight"),
                    Some(&format!("{p}.feed_forward2.down_proj.bias")),
                    &device,
                )?,
            };

            enc_layers.push(CohereEncoderLayer {
                norm_ff1,
                ff1,
                norm_attn,
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                q_norm,
                k_norm,
                norm_conv,
                pw1,
                dw_taps,
                dw_bias,
                bn_scale,
                bn_bias,
                pw2,
                norm_ff2,
                ff2,
            });
        }
        let enc_final_norm = store.get_f32("encoder.final_norm.weight", &device)?;
        let encoder_bridge = store.get_linear(
            "transf_decoder._decoder.encoder_bridge.weight",
            None,
            &device,
        )?;

        // Tied token embedding + LM head
        let emb_key = "transf_decoder._decoder.embedding.token_embedding.weight";
        let embed_table = store.get_f32(emb_key, &device)?;
        let lm_head = store.get_linear(emb_key, None, &device)?;

        // 4 Transformer decoder layers
        let mut dec_layers = Vec::with_capacity(cfg.decoder_config.num_hidden_layers);
        for i in 0..cfg.decoder_config.num_hidden_layers {
            let p = format!("transf_decoder._decoder.layers.{i}");
            dec_layers.push(CohereDecoderLayer {
                self_norm: store.get_f32(&format!("{p}.self_norm.weight"), &device)?,
                sa_q: store.get_linear(&format!("{p}.self_attention.q_proj.weight"), None, &device)?,
                sa_k: store.get_linear(&format!("{p}.self_attention.k_proj.weight"), None, &device)?,
                sa_v: store.get_linear(&format!("{p}.self_attention.v_proj.weight"), None, &device)?,
                sa_o: store.get_linear(&format!("{p}.self_attention.o_proj.weight"), None, &device)?,
                sa_q_norm: store.get_f32(&format!("{p}.self_attention.q_norm.weight"), &device)?,
                sa_k_norm: store.get_f32(&format!("{p}.self_attention.k_norm.weight"), &device)?,

                cross_norm: store.get_f32(&format!("{p}.cross_norm.weight"), &device)?,
                ca_q: store.get_linear(&format!("{p}.cross_attention.q_proj.weight"), None, &device)?,
                ca_k: store.get_linear(&format!("{p}.cross_attention.k_proj.weight"), None, &device)?,
                ca_v: store.get_linear(&format!("{p}.cross_attention.v_proj.weight"), None, &device)?,
                ca_o: store.get_linear(&format!("{p}.cross_attention.o_proj.weight"), None, &device)?,
                ca_q_norm: store.get_f32(&format!("{p}.cross_attention.q_norm.weight"), &device)?,
                ca_k_norm: store.get_f32(&format!("{p}.cross_attention.k_norm.weight"), &device)?,

                ffn_norm: store.get_f32(&format!("{p}.ffn_norm.weight"), &device)?,
                ffn: SwiGluMlp {
                    gate: store.get_linear(&format!("{p}.ffn.gate_proj.weight"), None, &device)?,
                    up: store.get_linear(&format!("{p}.ffn.up_proj.weight"), None, &device)?,
                    down: store.get_linear(&format!("{p}.ffn.down_proj.weight"), None, &device)?,
                },
            });
        }
        let dec_final_norm = store.get_f32("transf_decoder._decoder.final_norm.weight", &device)?;

        // Optional word-timestamp / boundary alignment heads
        let alignment_heads = if let Some(ref ac) = cfg.alignment_head_config {
            let ctc_w_key = format!("aux_ctc.heads.{}.net.1.weight", ac.word_timestamp_layer);
            let ctc_b_key = format!("aux_ctc.heads.{}.net.1.bias", ac.word_timestamp_layer);
            if store.get_opt_f32(&ctc_b_key, &device)?.is_some() {
                let ctc_head = store.get_linear(&ctc_w_key, Some(&ctc_b_key), &device)?;
                let enc_proj = store.get_linear(
                    "aux_ctc.boundary_head.enc_proj.weight",
                    Some("aux_ctc.boundary_head.enc_proj.bias"),
                    &device,
                )?;
                let sub = store
                    .get_f32("aux_ctc.boundary_head.sub", &device)?
                    .reshape((1, 1, cfg.encoder_config.subsampling_factor, ac.hidden_size))?;
                let mel_proj_w = store.get_f32("aux_ctc.boundary_head.mel_proj.weight", &device)?;
                let mel_proj_b = store
                    .get_f32("aux_ctc.boundary_head.mel_proj.bias", &device)?
                    .reshape((1, ac.hidden_size, 1))?;
                let mut blocks = Vec::with_capacity(ac.word_boundary_dilations.len());
                for (bi, &dil) in ac.word_boundary_dilations.iter().enumerate() {
                    let bp = format!("aux_ctc.boundary_head.blocks.{bi}");
                    blocks.push(BoundaryBlock {
                        norm_w: store
                            .get_f32(&format!("{bp}.norm.weight"), &device)?
                            .reshape((1, ac.hidden_size, 1))?,
                        norm_b: store
                            .get_f32(&format!("{bp}.norm.bias"), &device)?
                            .reshape((1, ac.hidden_size, 1))?,
                        conv_w: store.get_f32(&format!("{bp}.conv.weight"), &device)?,
                        conv_b: store
                            .get_f32(&format!("{bp}.conv.bias"), &device)?
                            .reshape((1, ac.hidden_size, 1))?,
                        pw_w: store.get_f32(&format!("{bp}.pw.weight"), &device)?,
                        pw_b: store
                            .get_f32(&format!("{bp}.pw.bias"), &device)?
                            .reshape((1, ac.hidden_size, 1))?,
                        dilation: dil,
                    });
                }
                let out_w = store.get_f32("aux_ctc.boundary_head.out.weight", &device)?;
                let out_b = store
                    .get_f32("aux_ctc.boundary_head.out.bias", &device)?
                    .reshape((1, 2, 1))?;
                let _ = ac.vocab_size;
                Some(CohereAlignmentHeads {
                    word_timestamp_layer: ac.word_timestamp_layer,
                    word_boundary_layer: ac.word_boundary_layer,
                    ctc_head,
                    enc_proj,
                    sub,
                    mel_proj_w,
                    mel_proj_b,
                    blocks,
                    out_w,
                    out_b,
                })
            } else {
                None
            }
        } else {
            None
        };

        let q_tag = if use_gguf { "q8" } else { "bf16" };
        let full_label = format!("{backend_label}/{q_tag}");
        let enc_head_dim = cfg.encoder_config.hidden_size / cfg.encoder_config.num_attention_heads;
        let _ = (cfg.encoder_config.conv_kernel_size, cfg.decoder_config.vocab_size);

        Ok(Self {
            device,
            backend_label: full_label,
            enc_heads: cfg.encoder_config.num_attention_heads,
            enc_head_dim,
            enc_rms_eps: cfg.encoder_config.rms_norm_eps as f32,
            enc_ff_scale: cfg.encoder_config.feed_forward_residual_scale,
            enc_rope_theta: cfg
                .encoder_config
                .rope_parameters
                .map(|r| r.rope_theta)
                .unwrap_or(10_000.0),
            dec_heads: cfg.decoder_config.num_attention_heads,
            dec_kv_heads: cfg.decoder_config.num_key_value_heads,
            dec_head_dim: cfg.decoder_config.head_dim,
            dec_rms_eps: cfg.decoder_config.rms_norm_eps as f32,
            dec_rope_theta: cfg
                .decoder_config
                .rope_parameters
                .map(|r| r.rope_theta)
                .unwrap_or(10_000.0),
            eos_token_id: cfg.eos_token_id,
            pad_token_id: cfg.pad_token_id,
            hann_win,
            mel_fb,
            tokenizer,
            align_tokenizer,
            pre_encode,
            enc_layers,
            enc_final_norm,
            encoder_bridge,
            embed_table,
            lm_head,
            dec_layers,
            dec_final_norm,
            alignment_heads,
        })
    }

    pub fn backend_label(&self) -> &str {
        &self.backend_label
    }

    /// Extract normalized 128-bin log-mel spectrogram matching `CohereAsrFeatureExtractor`.
    fn extract_features(&self, pcm: &[f32]) -> Result<(Tensor, usize)> {
        let len = pcm.len();
        let num_frames = len / 160;
        ensure!(num_frames >= 1, "Audio clip too short ({len} samples)");

        // 1. Deterministic dither + preemphasis (0.97)
        let mut x = Vec::with_capacity(len);
        let mut rng_state = (len as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
        let mut next_u01 = || -> f64 {
            rng_state = rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = rng_state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            ((z >> 11) as f64 + 0.5) * (1.0 / ((1u64 << 53) as f64))
        };

        let mut prev_dithered = 0.0f32;
        for (i, &s) in pcm.iter().enumerate() {
            let u1 = next_u01().max(1e-12);
            let u2 = next_u01();
            let g = ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32;
            let d = s + DITHER * g;
            let pe = if i == 0 { d } else { d - PREEMPHASIS * prev_dithered };
            prev_dithered = d;
            x.push(pe);
        }

        // 2. Centered STFT (n_fft=512, win=400 centered at [56..456], hop=160, pad=256)
        let n_mels = 128usize;
        let mut mel_data = vec![0.0f32; num_frames * n_mels];
        let mut frame_512 = [0.0f32; 512];
        let mut power = [0.0f32; 257];
        let win_len = self.hann_win.len(); // 400
        let win_offset = (512 - win_len) / 2; // 56

        for t in 0..num_frames {
            frame_512.fill(0.0);
            let center_origin = (t * 160) as isize - 256 + win_offset as isize; // t*160 - 200
            for n in 0..win_len {
                let s_idx = center_origin + n as isize;
                let sample = if s_idx >= 0 && (s_idx as usize) < len {
                    x[s_idx as usize]
                } else {
                    0.0
                };
                frame_512[win_offset + n] = sample * self.hann_win[n];
            }
            rfft_power_512(&frame_512, &mut power);

            let row = &mut mel_data[t * n_mels..(t + 1) * n_mels];
            for m in 0..n_mels {
                let fb_row = &self.mel_fb[m * 257..(m + 1) * 257];
                let mut acc = 0.0f32;
                for k in 0..257 {
                    acc += fb_row[k] * power[k];
                }
                row[m] = (acc + LOG_ZERO_GUARD).ln();
            }
        }

        // 3. Per-mel-bin normalization over num_frames (unbiased variance, matches CohereAsrFeatureExtractor)
        let n_f = num_frames as f64;
        let denom_var = num_frames.saturating_sub(1).max(1) as f64;
        for m in 0..n_mels {
            let mut sum = 0.0f64;
            for t in 0..num_frames {
                sum += mel_data[t * n_mels + m] as f64;
            }
            let mean = sum / n_f;
            let mut var_sum = 0.0f64;
            for t in 0..num_frames {
                let d = mel_data[t * n_mels + m] as f64 - mean;
                var_sum += d * d;
            }
            let std = (var_sum / denom_var).sqrt() + MEL_NORM_EPS;
            for t in 0..num_frames {
                let idx = t * n_mels + m;
                mel_data[idx] = ((mel_data[idx] as f64 - mean) / std) as f32;
            }
        }

        let tensor = Tensor::from_vec(mel_data, (1, num_frames, n_mels), &self.device)?;
        Ok((tensor, num_frames))
    }

    fn build_rope(&self, head_dim: usize, seq_len: usize, theta: f64) -> Result<(Tensor, Tensor)> {
        let half = head_dim / 2;
        let mut inv_freq = Vec::with_capacity(half);
        for i in 0..half {
            inv_freq.push(1.0 / theta.powf((2 * i) as f64 / head_dim as f64));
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

    fn build_prompt_ids(&self, lang: Option<&str>, clean: bool) -> Result<Vec<u32>> {
        let lang_tok = match lang {
            None => "<|unklang|>".to_string(),
            Some(code) => {
                let lc = code.to_lowercase();
                if !COHERE_LANGUAGES.contains(&lc.as_str()) {
                    bail!(
                        "Unsupported language '{code}' for Cohere Transcribe 2.0 Nano (supported: {}, or 'auto')",
                        COHERE_LANGUAGES.join(", ")
                    );
                }
                format!("<|{lc}|>")
            }
        };
        let mode_tok = if clean { "<|clean|>" } else { "<|verbatim|>" };
        Ok(vec![
            self.tokenizer.token_id("\u{2581}")?,
            self.tokenizer.token_id("<|startofcontext|>")?,
            self.tokenizer.token_id("<|startoftranscript|>")?,
            self.tokenizer.token_id("<|pnc|>")?,
            self.tokenizer.token_id(mode_tok)?,
            self.tokenizer.token_id(&lang_tok)?,
        ])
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

    fn decoder_step(
        &self,
        input_ids: &[u32],
        start_pos: usize,
        caches: &mut [CohereDecCache],
        dec_cos: &Tensor,
        dec_sin: &Tensor,
    ) -> Result<Tensor> {
        let seq_len = input_ids.len();
        let idx_t = Tensor::from_vec(input_ids.to_vec(), (seq_len,), &self.device)?;
        let mut h = self.embed_table.index_select(&idx_t, 0)?.unsqueeze(0)?; // (1, S, 1024)

        let cos = dec_cos.narrow(0, start_pos, seq_len)?.contiguous()?;
        let sin = dec_sin.narrow(0, start_pos, seq_len)?.contiguous()?;
        let scale = 1.0 / (self.dec_head_dim as f64).sqrt();
        let gqa_rep = self.dec_heads / self.dec_kv_heads;

        let causal_mask = if seq_len > 1 {
            let total_kv = start_pos + seq_len;
            let mut m = vec![0.0f32; seq_len * total_kv];
            for r in 0..seq_len {
                let q_pos = start_pos + r;
                for c in (q_pos + 1)..total_kv {
                    m[r * total_kv + c] = f32::NEG_INFINITY;
                }
            }
            Some(Tensor::from_vec(m, (1, 1, seq_len, total_kv), &self.device)?)
        } else {
            None
        };

        for (l, layer) in self.dec_layers.iter().enumerate() {
            let cache = &mut caches[l];

            // 1. Causal GQA Self-Attention with per-head QK RMSNorm before RoPE
            let xn = rms_norm(&h, &layer.self_norm, self.dec_rms_eps)?;
            let q = layer
                .sa_q
                .forward(&xn)?
                .reshape((1, seq_len, self.dec_heads, self.dec_head_dim))?
                .transpose(1, 2)?
                .contiguous()?;
            let k = layer
                .sa_k
                .forward(&xn)?
                .reshape((1, seq_len, self.dec_kv_heads, self.dec_head_dim))?
                .transpose(1, 2)?
                .contiguous()?;
            let v = layer
                .sa_v
                .forward(&xn)?
                .reshape((1, seq_len, self.dec_kv_heads, self.dec_head_dim))?
                .transpose(1, 2)?
                .contiguous()?;

            let q = rope(&rms_norm(&q, &layer.sa_q_norm, self.dec_rms_eps)?.contiguous()?, &cos, &sin)?;
            let k = rope(&rms_norm(&k, &layer.sa_k_norm, self.dec_rms_eps)?.contiguous()?, &cos, &sin)?;

            let (k_all, v_all) = match (&cache.self_k, &cache.self_v) {
                (Some(pk), Some(pv)) => (Tensor::cat(&[pk, &k], 2)?, Tensor::cat(&[pv, &v], 2)?),
                _ => (k, v),
            };
            cache.self_k = Some(k_all.clone());
            cache.self_v = Some(v_all.clone());

            let k_rep = Self::repeat_kv(&k_all, gqa_rep)?;
            let v_rep = Self::repeat_kv(&v_all, gqa_rep)?;
            let mut scores = (q.matmul(&k_rep.transpose(2, 3)?.contiguous()?)? * scale)?;
            if let Some(ref cm) = causal_mask {
                scores = scores.broadcast_add(cm)?;
            }
            let attn = softmax_last_dim(&scores)?
                .matmul(&v_rep)?
                .transpose(1, 2)?
                .contiguous()?
                .reshape((1, seq_len, self.dec_heads * self.dec_head_dim))?;
            h = (&h + &layer.sa_o.forward(&attn)?)?;

            // 2. Cross-Attention over cached encoder K/V (per-head QK RMSNorm, no RoPE)
            let xc = rms_norm(&h, &layer.cross_norm, self.dec_rms_eps)?;
            let cq = layer
                .ca_q
                .forward(&xc)?
                .reshape((1, seq_len, self.dec_heads, self.dec_head_dim))?
                .transpose(1, 2)?
                .contiguous()?;
            let cq = rms_norm(&cq, &layer.ca_q_norm, self.dec_rms_eps)?;
            let cscores = (cq.matmul(&cache.cross_k.transpose(2, 3)?.contiguous()?)? * scale)?;
            let cattn = softmax_last_dim(&cscores)?
                .matmul(&cache.cross_v)?
                .transpose(1, 2)?
                .contiguous()?
                .reshape((1, seq_len, self.dec_heads * self.dec_head_dim))?;
            h = (&h + &layer.ca_o.forward(&cattn)?)?;

            // 3. SwiGLU FFN
            let xf = rms_norm(&h, &layer.ffn_norm, self.dec_rms_eps)?;
            h = (&h + &layer.ffn.forward(&xf)?)?;
        }

        let last_h = rms_norm(&h.narrow(1, seq_len - 1, 1)?, &self.dec_final_norm, self.dec_rms_eps)?;
        self.lm_head.forward(&last_h)
    }

    fn align_chunk_words(
        &self,
        text: &str,
        lang: Option<&str>,
        hidden_l8: &Tensor,
        hidden_l18: &Tensor,
        mel: &Tensor,
        num_mel_frames: usize,
        offset_s: f64,
    ) -> Result<Vec<WordTimestamp>> {
        let (Some(ref heads), Some(ref atok)) = (&self.alignment_heads, &self.align_tokenizer) else {
            return Ok(Vec::new());
        };
        let is_cjk = matches!(lang, Some("zh") | Some("ja"))
            || (lang.is_none() && is_mostly_cjk_or_kana(text));
        let raw_words: Vec<String> = if is_cjk {
            text.chars()
                .filter(|c| !c.is_whitespace())
                .map(|c| c.to_string())
                .collect()
        } else {
            text.split_whitespace().map(|s| s.to_string()).collect()
        };

        let mut word_labels: Vec<(String, Vec<u32>)> = Vec::with_capacity(raw_words.len());
        let mut flat_labels: Vec<u32> = Vec::new();
        for w in raw_words {
            let ls = atok.encode_word_labels(&w);
            flat_labels.extend_from_slice(&ls);
            word_labels.push((w, ls));
        }
        if flat_labels.is_empty() {
            return Ok(Vec::new());
        }

        let ctc_lp = heads.compute_ctc_log_probs(hidden_l8)?;
        let Some(label_spans) = ctc_forced_align(&ctc_lp, &flat_labels, atok.blank_id) else {
            return Ok(Vec::new());
        };

        let mut word_anchors: Vec<(String, f64, f64)> = Vec::new();
        let mut cursor = 0usize;
        for (word, ls) in word_labels {
            if ls.is_empty() {
                continue;
            }
            let start_f = label_spans[cursor].0;
            let end_f = label_spans[cursor + ls.len() - 1].1.min(num_mel_frames);
            cursor += ls.len();
            word_anchors.push((word, start_f as f64, end_f as f64));
        }
        if word_anchors.is_empty() {
            return Ok(Vec::new());
        }

        let hop_s = 160.0 / STT_SAMPLE_RATE as f64; // 0.01s = 10ms
        let anchors: Vec<(f64, f64)> = word_anchors.iter().map(|(_, s, e)| (*s, *e)).collect();

        let (start_s, end_s) = heads.compute_boundary_log_sig(hidden_l18, mel)?;
        if let Some(refined) = place_word_boundaries(&start_s, &end_s, &anchors, 48.0, 0.05, 6) {
            return Ok(word_anchors
                .into_iter()
                .zip(refined)
                .map(|((w, _, _), (sf, ef))| WordTimestamp {
                    text: w,
                    start: ((offset_s + sf as f64 * hop_s) * 100.0).round() / 100.0,
                    end: ((offset_s + ef as f64 * hop_s) * 100.0).round() / 100.0,
                })
                .collect());
        }

        // Fallback to 80 ms CTC anchor times if boundary DP is infeasible (very fast speech).
        Ok(word_anchors
            .into_iter()
            .map(|(w, sf, ef)| WordTimestamp {
                text: w,
                start: ((offset_s + sf * hop_s) * 100.0).round() / 100.0,
                end: ((offset_s + ef * hop_s) * 100.0).round() / 100.0,
            })
            .collect())
    }

    fn transcribe_chunk(
        &self,
        pcm: &[f32],
        prompt_ids: &[u32],
        lang: Option<&str>,
        want_timestamps: bool,
        offset_s: f64,
    ) -> Result<(String, Vec<WordTimestamp>)> {
        if pcm.len() < 160 {
            return Ok((String::new(), Vec::new()));
        }
        let (mel, num_mel_frames) = self.extract_features(pcm)?;
        let mut x = self.pre_encode.forward(&mel)?;
        let enc_len = x.dim(1)?;
        let (enc_cos, enc_sin) = self.build_rope(self.enc_head_dim, enc_len, self.enc_rope_theta)?;

        let want_align = want_timestamps && self.alignment_heads.is_some() && self.align_tokenizer.is_some();
        let ts_layer = self.alignment_heads.as_ref().map(|h| h.word_timestamp_layer);
        let bnd_layer = self.alignment_heads.as_ref().map(|h| h.word_boundary_layer);
        let mut hidden_l8: Option<Tensor> = None;
        let mut hidden_l18: Option<Tensor> = None;

        for (i, layer) in self.enc_layers.iter().enumerate() {
            x = layer.forward(
                &x,
                &enc_cos,
                &enc_sin,
                self.enc_heads,
                self.enc_head_dim,
                self.enc_rms_eps,
                self.enc_ff_scale,
            )?;
            if want_align {
                if ts_layer == Some(i) {
                    hidden_l8 = Some(x.clone());
                }
                if bnd_layer == Some(i) {
                    hidden_l18 = Some(x.clone());
                }
            }
        }
        let enc = rms_norm(&x, &self.enc_final_norm, self.enc_rms_eps)?;
        let enc_proj = self.encoder_bridge.forward(&enc)?; // (1, T_enc, 1024)

        // Precompute cross-attention K/V for the 4 decoder layers.
        let mut caches = Vec::with_capacity(self.dec_layers.len());
        for layer in &self.dec_layers {
            let ck = layer
                .ca_k
                .forward(&enc_proj)?
                .reshape((1, enc_len, self.dec_heads, self.dec_head_dim))?
                .transpose(1, 2)?
                .contiguous()?;
            let ck = rms_norm(&ck, &layer.ca_k_norm, self.dec_rms_eps)?.contiguous()?;
            let cv = layer
                .ca_v
                .forward(&enc_proj)?
                .reshape((1, enc_len, self.dec_heads, self.dec_head_dim))?
                .transpose(1, 2)?
                .contiguous()?;
            caches.push(CohereDecCache {
                self_k: None,
                self_v: None,
                cross_k: ck,
                cross_v: cv,
            });
        }

        let (dec_cos, dec_sin) = self.build_rope(
            self.dec_head_dim,
            prompt_ids.len() + MAX_DECODE_TOKENS + 4,
            self.dec_rope_theta,
        )?;

        // Prefill prompt tokens.
        let mut logits = self.decoder_step(prompt_ids, 0, &mut caches, &dec_cos, &dec_sin)?;
        let mut generated: Vec<u32> = Vec::with_capacity(64);
        let mut pos = prompt_ids.len();

        for _ in 0..MAX_DECODE_TOKENS {
            let next_id = logits
                .flatten_all()?
                .argmax(0)?
                .to_scalar::<u32>()?;
            if next_id == self.eos_token_id || next_id == self.pad_token_id {
                break;
            }
            generated.push(next_id);

            // Repeat-loop guard
            if generated.len() >= 12 {
                let tail = &generated[generated.len() - 12..];
                if tail.iter().all(|&t| t == tail[0]) {
                    generated.truncate(generated.len() - 11);
                    break;
                }
            }
            if generated.len() >= 20 {
                let mut stuck = false;
                for pat_len in 2..=4 {
                    if generated.len() >= pat_len * 5 {
                        let start = generated.len() - pat_len * 5;
                        let pat = &generated[start..start + pat_len];
                        if (1..5).all(|k| &generated[start + k * pat_len..start + (k + 1) * pat_len] == pat) {
                            generated.truncate(start + pat_len);
                            stuck = true;
                            break;
                        }
                    }
                }
                if stuck {
                    break;
                }
            }

            logits = self.decoder_step(&[next_id], pos, &mut caches, &dec_cos, &dec_sin)?;
            pos += 1;
        }

        let text = self
            .tokenizer
            .decode(&generated, &[self.eos_token_id, self.pad_token_id]);

        let words = if want_align && !text.is_empty() {
            if let (Some(h8), Some(h18)) = (hidden_l8.as_ref(), hidden_l18.as_ref()) {
                self.align_chunk_words(&text, lang, h8, h18, &mel, num_mel_frames, offset_s)?
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };

        Ok((text, words))
    }

    pub fn transcribe(&self, pcm_16k: &[f32], opts: &SttOptions) -> Result<TranscriptResult> {
        let lang = opts.normalized_lang();
        let prompt_ids = self.build_prompt_ids(lang, opts.clean)?;
        if pcm_16k.len() < 160 {
            return Ok(TranscriptResult {
                text: String::new(),
                language: lang.map(|s| s.to_lowercase()),
                words: Vec::new(),
            });
        }

        // Split long audio (>30s) at energy valleys (max_audio_clip_s=35, overlap=5).
        let ranges = split_audio_chunks_energy(pcm_16k, STT_SAMPLE_RATE, 35.0, 5.0, 1600);
        let mut texts = Vec::with_capacity(ranges.len());
        let mut all_words = Vec::new();
        for (start, end) in ranges {
            let offset_s = start as f64 / STT_SAMPLE_RATE as f64;
            let (ct, mut cw) =
                self.transcribe_chunk(&pcm_16k[start..end], &prompt_ids, lang, opts.timestamps, offset_s)?;
            if !ct.is_empty() {
                texts.push(ct);
            }
            all_words.append(&mut cw);
        }

        let no_space = matches!(lang, Some("zh") | Some("ja"))
            || (lang.is_none() && is_mostly_cjk_or_kana(&texts.join("")));
        let text = texts.join(if no_space { "" } else { " " });

        Ok(TranscriptResult {
            text,
            language: lang.map(|s| s.to_lowercase()),
            words: all_words,
        })
    }
}

fn is_cjk_or_kana(c: char) -> bool {
    let cp = c as u32;
    (0x4E00..=0x9FFF).contains(&cp)
        || (0x3400..=0x4DBF).contains(&cp)
        || (0x3040..=0x30FF).contains(&cp)
        || (0x31F0..=0x31FF).contains(&cp)
        || (0xFF66..=0xFF9F).contains(&cp)
}

fn is_mostly_cjk_or_kana(text: &str) -> bool {
    let mut letters = 0usize;
    let mut cjk = 0usize;
    for c in text.chars() {
        if c.is_alphabetic() {
            letters += 1;
            if is_cjk_or_kana(c) {
                cjk += 1;
            }
        }
    }
    letters > 0 && cjk * 2 > letters
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ctc_viterbi_forced_align_recovers_exact_spans() {
        // 6 frames, 3 classes: 0=A, 1=B, 2=blank
        // True alignment: [blank, A, A, blank, B, blank]
        let hi = -0.05f32;
        let lo = -5.0f32;
        let lp = vec![
            vec![lo, lo, hi], // blank
            vec![hi, lo, lo], // A
            vec![hi, lo, lo], // A
            vec![lo, lo, hi], // blank
            vec![lo, hi, lo], // B
            vec![lo, lo, hi], // blank
        ];
        let spans = ctc_forced_align(&lp, &[0, 1], 2).expect("align should succeed");
        assert_eq!(spans, vec![(8, 24), (32, 40)]);
    }

    #[test]
    fn boundary_dp_refines_to_peak_scores() {
        let mut starts = vec![-5.0f64; 40];
        let mut ends = vec![-5.0f64; 40];
        starts[5] = -0.01;
        ends[14] = -0.01;
        starts[20] = -0.01;
        ends[31] = -0.01;
        let res = place_word_boundaries(&starts, &ends, &[(8.0, 16.0), (16.0, 32.0)], 10.0, 0.05, 6)
            .expect("dp should succeed");
        assert_eq!(res, vec![(5, 14), (20, 31)]);
    }

    #[test]
    fn alignment_word_normalizer_preserves_decimals_and_strips_punct() {
        assert_eq!(AlignmentTokenizer::normalize_word("Hello,"), "hello");
        assert_eq!(AlignmentTokenizer::normalize_word("3.14!"), "3.14");
        assert_eq!(AlignmentTokenizer::normalize_word("..."), "");
    }
}
