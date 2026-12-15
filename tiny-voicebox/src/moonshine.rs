//! Moonshine Tiny (27M params, MIT, `UsefulSensors/moonshine-tiny`) pure-Rust speech-to-text
//! engine powered by Hugging Face `candle` (Apple Metal / NVIDIA CUDA / CPU — zero ONNX).
//!
//! Consumes raw 16 kHz mono float32 waveforms directly through 3 strided Conv1d layers (no mel
//! spectrogram or 30-second padding), a 6-layer interleaved-RoPE Transformer encoder, and a
//! 6-layer KV-cached Transformer decoder with cached encoder cross-attention.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

use anyhow::{anyhow, bail, ensure, Context, Result};
use candle_core::{DType, Device, Tensor, D};
use candle_nn::ops::{layer_norm, softmax_last_dim};
use candle_nn::rotary_emb::rope_i;
use serde::Deserialize;

pub const MOONSHINE_SAMPLE_RATE: u32 = 16_000;

// --------------------------------------------------------------------------- Config

#[derive(Debug, Clone, Deserialize)]
pub struct MoonshineConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub encoder_num_hidden_layers: usize,
    pub decoder_num_hidden_layers: usize,
    pub encoder_num_attention_heads: usize,
    pub decoder_num_attention_heads: usize,
    #[serde(default)]
    pub encoder_num_key_value_heads: Option<usize>,
    #[serde(default)]
    pub decoder_num_key_value_heads: Option<usize>,
    pub vocab_size: usize,
    #[serde(default = "default_partial_rotary")]
    pub partial_rotary_factor: f64,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default = "default_max_pos")]
    pub max_position_embeddings: usize,
    #[serde(default = "default_bos")]
    pub bos_token_id: u32,
    #[serde(default = "default_bos")]
    pub decoder_start_token_id: u32,
    #[serde(default = "default_eos")]
    pub eos_token_id: u32,
    #[serde(default = "default_eos")]
    pub pad_token_id: u32,
}

fn default_partial_rotary() -> f64 {
    0.9
}
fn default_rope_theta() -> f64 {
    10_000.0
}
fn default_max_pos() -> usize {
    194
}
fn default_bos() -> u32 {
    1
}
fn default_eos() -> u32 {
    2
}

// --------------------------------------------------------------------------- Tokenizer (Decode)

#[derive(Debug, Deserialize)]
struct HfTokenizerJson {
    #[serde(default)]
    added_tokens: Vec<HfAddedToken>,
    model: HfTokenizerModel,
}

#[derive(Debug, Deserialize)]
struct HfAddedToken {
    id: u32,
    content: String,
    #[serde(default)]
    special: bool,
}

#[derive(Debug, Deserialize)]
struct HfTokenizerModel {
    vocab: serde_json::Value,
}

pub struct MoonshineTokenizer {
    id_to_piece: Vec<String>,
    special_ids: HashSet<u32>,
}

impl MoonshineTokenizer {
    pub fn from_file(path: &Path) -> Result<Self> {
        let raw = fs::read_to_string(path)
            .with_context(|| format!("Failed to read {}", path.display()))?;
        Self::from_json_str(&raw)
            .with_context(|| format!("Failed to parse {}", path.display()))
    }

    pub fn from_json_str(raw: &str) -> Result<Self> {
        let parsed: HfTokenizerJson = serde_json::from_str(raw)?;
        let mut pairs: Vec<(u32, String)> = Vec::new();
        match &parsed.model.vocab {
            serde_json::Value::Object(map) => {
                pairs.reserve(map.len());
                for (tok, id_v) in map {
                    if let Some(id) = id_v.as_u64() {
                        pairs.push((id as u32, tok.clone()));
                    }
                }
            }
            serde_json::Value::Array(arr) => {
                // Unigram SentencePiece format: [[piece, score], ...]
                pairs.reserve(arr.len());
                for (idx, item) in arr.iter().enumerate() {
                    if let Some(piece) = item.as_array().and_then(|a| a.first()).and_then(|v| v.as_str()) {
                        pairs.push((idx as u32, piece.to_string()));
                    }
                }
            }
            _ => bail!("Unsupported tokenizer.json model.vocab format"),
        }

        let mut max_id = pairs.iter().map(|(id, _)| *id as usize).max().unwrap_or(0);
        for a in &parsed.added_tokens {
            max_id = max_id.max(a.id as usize);
        }

        let mut id_to_piece = vec![String::new(); max_id + 1];
        for (id, piece) in pairs {
            id_to_piece[id as usize] = piece;
        }
        let mut special_ids = HashSet::new();
        for a in parsed.added_tokens {
            id_to_piece[a.id as usize] = a.content;
            if a.special {
                special_ids.insert(a.id);
            }
        }
        Ok(Self {
            id_to_piece,
            special_ids,
        })
    }

    /// Decode Moonshine / Llama SentencePiece token IDs into clean UTF-8 text.
    pub fn decode(&self, ids: &[u32], skip_ids: &[u32]) -> String {
        let mut bytes: Vec<u8> = Vec::with_capacity(ids.len() * 6);
        for &id in ids {
            if self.special_ids.contains(&id) || skip_ids.contains(&id) {
                continue;
            }
            let Some(piece) = self.id_to_piece.get(id as usize) else {
                continue;
            };
            if piece.is_empty() {
                continue;
            }
            // Handle SentencePiece byte fallback tokens like `<0xE2>`
            if piece.len() == 6 && piece.starts_with("<0x") && piece.ends_with('>') {
                if let Ok(b) = u8::from_str_radix(&piece[3..5], 16) {
                    bytes.push(b);
                    continue;
                }
            }
            for ch in piece.chars() {
                if ch == '▁' {
                    bytes.push(b' ');
                } else {
                    let mut buf = [0u8; 4];
                    bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
            }
        }
        String::from_utf8_lossy(&bytes).trim().to_string()
    }
}

// --------------------------------------------------------------------------- Model Layers

struct LinearNoBias {
    w_t: Tensor, // [in, out]
}

impl LinearNoBias {
    fn from_weight(w: Tensor) -> Result<Self> {
        Ok(Self {
            w_t: w.t()?.contiguous()?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        // Supports 2D [T, D] or 3D [B, T, D]
        let dims = x.dims();
        if dims.len() == 3 {
            let (b, t, d) = x.dims3()?;
            let out_d = self.w_t.dim(1)?;
            let y = x.reshape((b * t, d))?.matmul(&self.w_t)?;
            Ok(y.reshape((b, t, out_d))?)
        } else {
            Ok(x.matmul(&self.w_t)?)
        }
    }
}

struct LinearBias {
    w_t: Tensor,
    b: Tensor,
}

impl LinearBias {
    fn new(w: Tensor, b: Tensor) -> Result<Self> {
        Ok(Self {
            w_t: w.t()?.contiguous()?,
            b,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let dims = x.dims();
        if dims.len() == 3 {
            let (b, t, d) = x.dims3()?;
            let out_d = self.w_t.dim(1)?;
            let y = x
                .reshape((b * t, d))?
                .matmul(&self.w_t)?
                .broadcast_add(&self.b)?;
            Ok(y.reshape((b, t, out_d))?)
        } else {
            Ok(x.matmul(&self.w_t)?.broadcast_add(&self.b)?)
        }
    }
}

struct AttentionBlock {
    q_proj: LinearNoBias,
    k_proj: LinearNoBias,
    v_proj: LinearNoBias,
    o_proj: LinearNoBias,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    scale: f64,
}

impl AttentionBlock {
    fn load(
        tensors: &HashMap<String, Tensor>,
        prefix: &str,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        dev: &Device,
    ) -> Result<Self> {
        let get = |name: &str| -> Result<Tensor> {
            let k = format!("{prefix}.{name}");
            tensors
                .get(&k)
                .ok_or_else(|| anyhow!("Missing Moonshine tensor '{k}'"))?
                .to_device(dev)?
                .to_dtype(DType::F32)
                .map_err(Into::into)
        };
        Ok(Self {
            q_proj: LinearNoBias::from_weight(get("q_proj.weight")?)?,
            k_proj: LinearNoBias::from_weight(get("k_proj.weight")?)?,
            v_proj: LinearNoBias::from_weight(get("v_proj.weight")?)?,
            o_proj: LinearNoBias::from_weight(get("o_proj.weight")?)?,
            n_heads,
            n_kv_heads,
            head_dim,
            scale: (head_dim as f64).powf(-0.5),
        })
    }

    fn project_kv(&self, x: &Tensor) -> Result<(Tensor, Tensor)> {
        let (b, t, _) = x.dims3()?;
        let k = self
            .k_proj
            .forward(x)?
            .reshape((b, t, self.n_kv_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let v = self
            .v_proj
            .forward(x)?
            .reshape((b, t, self.n_kv_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        Ok((k, v))
    }

    fn forward_self(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        rotary_dim: usize,
        kv_cache: Option<&mut Option<(Tensor, Tensor)>>,
        is_causal: bool,
    ) -> Result<Tensor> {
        let (b, t, _) = x.dims3()?;
        let q = self
            .q_proj
            .forward(x)?
            .reshape((b, t, self.n_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let (k_raw, v_new) = self.project_kv(x)?;
        let q = apply_partial_rope_i(&q, cos, sin, rotary_dim)?;
        let k_new = apply_partial_rope_i(&k_raw, cos, sin, rotary_dim)?;

        let (k, v) = if let Some(slot) = kv_cache {
            let (k_full, v_full) = if let Some((prev_k, prev_v)) = slot.take() {
                (
                    Tensor::cat(&[&prev_k, &k_new], 2)?,
                    Tensor::cat(&[&prev_v, &v_new], 2)?,
                )
            } else {
                (k_new, v_new)
            };
            *slot = Some((k_full.clone(), v_full.clone()));
            (k_full, v_full)
        } else {
            (k_new, v_new)
        };

        let attn = scaled_dot_product(&q, &k, &v, self.scale, is_causal && t > 1)?;
        let out = attn
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, t, self.n_heads * self.head_dim))?;
        self.o_proj.forward(&out)
    }

    fn forward_cross(&self, x: &Tensor, k_enc: &Tensor, v_enc: &Tensor) -> Result<Tensor> {
        let (b, t, _) = x.dims3()?;
        let q = self
            .q_proj
            .forward(x)?
            .reshape((b, t, self.n_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let attn = scaled_dot_product(&q, k_enc, v_enc, self.scale, false)?;
        let out = attn
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, t, self.n_heads * self.head_dim))?;
        self.o_proj.forward(&out)
    }
}

fn scaled_dot_product(
    q: &Tensor, // [B, H, Tq, D]
    k: &Tensor, // [B, H, Tk, D]
    v: &Tensor, // [B, H, Tk, D]
    scale: f64,
    causal: bool,
) -> Result<Tensor> {
    let (_, _, tq, _) = q.dims4()?;
    if tq == 1 {
        // Avoid Metal's batched-matmul edge case when M=1, N=1 (step 0 KV cache).
        let scores = (q.broadcast_mul(k)?.sum_keepdim(3)?.transpose(2, 3)? * scale)?;
        let probs = softmax_last_dim(&scores)?; // [B, H, 1, Tk]
        let out = probs.transpose(2, 3)?.broadcast_mul(v)?.sum_keepdim(2)?;
        return Ok(out);
    }
    let kt = k.transpose(2, 3)?.contiguous()?;
    let mut scores = (q.matmul(&kt)? * scale)?;
    if causal {
        let (_, _, tq, tk) = scores.dims4()?;
        let mut mask = vec![0.0f32; tq * tk];
        let offset = tk.saturating_sub(tq);
        for i in 0..tq {
            for j in (i + offset + 1)..tk {
                mask[i * tk + j] = f32::NEG_INFINITY;
            }
        }
        let mask_t = Tensor::from_vec(mask, (1, 1, tq, tk), scores.device())?;
        scores = scores.broadcast_add(&mask_t)?;
    }
    let probs = softmax_last_dim(&scores)?;
    Ok(probs.matmul(&v.contiguous()?)?)
}

/// Apply interleaved partial RoPE (`rotate_half` on even/odd pairs) to the first `rotary_dim`
/// channels of `x: [B, H, T, D]`, passing through `[rotary_dim..D]` unchanged.
fn apply_partial_rope_i(
    x: &Tensor,
    cos: &Tensor, // [T, rotary_dim / 2]
    sin: &Tensor, // [T, rotary_dim / 2]
    rotary_dim: usize,
) -> Result<Tensor> {
    let d = x.dim(3)?;
    if rotary_dim >= d {
        return Ok(rope_i(&x.contiguous()?, cos, sin)?);
    }
    let x_rot = x.narrow(3, 0, rotary_dim)?.contiguous()?;
    let x_pass = x.narrow(3, rotary_dim, d - rotary_dim)?;
    let rotated = rope_i(&x_rot, cos, sin)?;
    Ok(Tensor::cat(&[&rotated, &x_pass], 3)?)
}

fn build_rope_tables(
    max_pos: usize,
    rotary_dim: usize,
    theta: f64,
    dev: &Device,
) -> Result<(Tensor, Tensor)> {
    let half = rotary_dim / 2;
    let inv_freq: Vec<f64> = (0..half)
        .map(|i| 1.0 / theta.powf((2 * i) as f64 / rotary_dim as f64))
        .collect();
    let mut cos_v = Vec::with_capacity(max_pos * half);
    let mut sin_v = Vec::with_capacity(max_pos * half);
    for p in 0..max_pos {
        let pf = p as f64;
        for &f in &inv_freq {
            let ang = pf * f;
            cos_v.push(ang.cos() as f32);
            sin_v.push(ang.sin() as f32);
        }
    }
    let cos = Tensor::from_vec(cos_v, (max_pos, half), dev)?;
    let sin = Tensor::from_vec(sin_v, (max_pos, half), dev)?;
    Ok((cos, sin))
}

fn layer_norm_nobias(x: &Tensor, weight: &Tensor, zero_bias: &Tensor) -> Result<Tensor> {
    Ok(layer_norm(x, weight, zero_bias, 1e-5)?)
}

/// GroupNorm with `num_groups = 1` over `[1, C, L]` (exact match to PyTorch `nn.GroupNorm(1, C, eps=1e-5)`).
fn group_norm_1(x: &Tensor, weight_3d: &Tensor, bias_3d: &Tensor) -> Result<Tensor> {
    let mean = x.mean_all()?;
    let centered = x.broadcast_sub(&mean)?;
    let var = centered.sqr()?.mean_all()?;
    let std = (var + 1e-5f64)?.sqrt()?;
    Ok(centered
        .broadcast_div(&std)?
        .broadcast_mul(weight_3d)?
        .broadcast_add(bias_3d)?)
}

struct EncoderLayer {
    ln1: Tensor,
    self_attn: AttentionBlock,
    ln2: Tensor,
    fc1: LinearBias,
    fc2: LinearBias,
}

struct DecoderLayer {
    ln1: Tensor,
    self_attn: AttentionBlock,
    ln2: Tensor,
    encoder_attn: AttentionBlock,
    ln3: Tensor,
    fc1: LinearBias, // [D -> 2 * inter]
    fc2: LinearBias, // [inter -> D]
    inter: usize,
}

pub struct MoonshineStt {
    cfg: MoonshineConfig,
    tok: MoonshineTokenizer,
    dev: Device,
    backend_label: String,
    zero_bias: Tensor,
    rotary_dim: usize,
    rope_cos: Tensor,
    rope_sin: Tensor,
    // Encoder frontend
    conv1_w: Tensor,
    gn_w: Tensor,
    gn_b: Tensor,
    conv2_w: Tensor,
    conv2_b: Tensor,
    conv3_w: Tensor,
    conv3_b: Tensor,
    enc_layers: Vec<EncoderLayer>,
    enc_norm: Tensor,
    // Decoder
    embed_tokens: Tensor, // [V, D]
    proj_out_t: Tensor,   // [D, V]
    dec_layers: Vec<DecoderLayer>,
    dec_norm: Tensor,
}

impl MoonshineStt {
    #[allow(dead_code)]
    pub fn default_device(cuda_device_id: Option<usize>) -> (Device, String) {
        #[cfg(feature = "cuda")]
        if let Some(gpu_id) = cuda_device_id {
            if let Ok(Ok(dev)) = std::panic::catch_unwind(|| Device::new_cuda(gpu_id)) {
                return (dev, format!("cuda:{gpu_id}"));
            }
        }
        #[cfg(not(feature = "cuda"))]
        let _ = cuda_device_id;

        #[cfg(target_os = "macos")]
        {
            if let Ok(Ok(dev)) = std::panic::catch_unwind(|| Device::new_metal(0)) {
                return (dev, "metal".to_string());
            }
        }
        (Device::Cpu, "cpu".to_string())
    }

    pub fn backend_label(&self) -> &str {
        &self.backend_label
    }

    pub fn load(dir: &Path, dev: Device, backend_label: String) -> Result<Self> {
        let cfg_raw = fs::read_to_string(dir.join("config.json"))
            .with_context(|| format!("Failed to read {}", dir.join("config.json").display()))?;
        let cfg: MoonshineConfig = serde_json::from_str(&cfg_raw)?;
        let tok = MoonshineTokenizer::from_file(&dir.join("tokenizer.json"))?;

        let st_path = dir.join("model.safetensors");
        let tensors = candle_core::safetensors::load(&st_path, &Device::Cpu)
            .with_context(|| format!("Failed to load {}", st_path.display()))?;

        let get = |name: &str| -> Result<Tensor> {
            tensors
                .get(name)
                .ok_or_else(|| anyhow!("Missing Moonshine tensor '{name}'"))?
                .to_device(&dev)?
                .to_dtype(DType::F32)
                .map_err(Into::into)
        };

        let d = cfg.hidden_size;
        let enc_heads = cfg.encoder_num_attention_heads;
        let enc_kv = cfg.encoder_num_key_value_heads.unwrap_or(enc_heads);
        let dec_heads = cfg.decoder_num_attention_heads;
        let dec_kv = cfg.decoder_num_key_value_heads.unwrap_or(dec_heads);
        let head_dim = d / enc_heads;
        let rotary_dim = (((head_dim as f64) * cfg.partial_rotary_factor) as usize) & !1;
        ensure!(rotary_dim >= 2 && rotary_dim <= head_dim, "Invalid rotary_dim {rotary_dim}");

        // Support up to 60 seconds of audio (~2500 encoder frames) cleanly in RoPE table.
        let max_rope = cfg.max_position_embeddings.max(2560);
        let (rope_cos, rope_sin) = build_rope_tables(max_rope, rotary_dim, cfg.rope_theta, &dev)?;
        let zero_bias = Tensor::zeros((d,), DType::F32, &dev)?;

        let conv1_w = get("model.encoder.conv1.weight")?;
        let gn_w = get("model.encoder.groupnorm.weight")?.reshape((1, d, 1))?;
        let gn_b = get("model.encoder.groupnorm.bias")?.reshape((1, d, 1))?;
        let conv2_w = get("model.encoder.conv2.weight")?;
        let conv2_b = get("model.encoder.conv2.bias")?.reshape((1, 2 * d, 1))?;
        let conv3_w = get("model.encoder.conv3.weight")?;
        let conv3_b = get("model.encoder.conv3.bias")?.reshape((1, d, 1))?;

        let mut enc_layers = Vec::with_capacity(cfg.encoder_num_hidden_layers);
        for i in 0..cfg.encoder_num_hidden_layers {
            let p = format!("model.encoder.layers.{i}");
            enc_layers.push(EncoderLayer {
                ln1: get(&format!("{p}.input_layernorm.weight"))?,
                self_attn: AttentionBlock::load(
                    &tensors,
                    &format!("{p}.self_attn"),
                    enc_heads,
                    enc_kv,
                    head_dim,
                    &dev,
                )?,
                ln2: get(&format!("{p}.post_attention_layernorm.weight"))?,
                fc1: LinearBias::new(
                    get(&format!("{p}.mlp.fc1.weight"))?,
                    get(&format!("{p}.mlp.fc1.bias"))?,
                )?,
                fc2: LinearBias::new(
                    get(&format!("{p}.mlp.fc2.weight"))?,
                    get(&format!("{p}.mlp.fc2.bias"))?,
                )?,
            });
        }
        let enc_norm = get("model.encoder.layer_norm.weight")?;

        let embed_tokens = get("model.decoder.embed_tokens.weight")?;
        ensure!(
            embed_tokens.dim(0)? == cfg.vocab_size,
            "Moonshine embed_tokens vocab mismatch: {} != {}",
            embed_tokens.dim(0)?,
            cfg.vocab_size
        );
        let proj_out_t = if let Some(po) = tensors.get("proj_out.weight") {
            po.to_device(&dev)?.to_dtype(DType::F32)?.t()?.contiguous()?
        } else {
            embed_tokens.t()?.contiguous()?
        };

        let mut dec_layers = Vec::with_capacity(cfg.decoder_num_hidden_layers);
        for i in 0..cfg.decoder_num_hidden_layers {
            let p = format!("model.decoder.layers.{i}");
            dec_layers.push(DecoderLayer {
                ln1: get(&format!("{p}.input_layernorm.weight"))?,
                self_attn: AttentionBlock::load(
                    &tensors,
                    &format!("{p}.self_attn"),
                    dec_heads,
                    dec_kv,
                    head_dim,
                    &dev,
                )?,
                ln2: get(&format!("{p}.post_attention_layernorm.weight"))?,
                encoder_attn: AttentionBlock::load(
                    &tensors,
                    &format!("{p}.encoder_attn"),
                    dec_heads,
                    dec_kv,
                    head_dim,
                    &dev,
                )?,
                ln3: get(&format!("{p}.final_layernorm.weight"))?,
                fc1: LinearBias::new(
                    get(&format!("{p}.mlp.fc1.weight"))?,
                    get(&format!("{p}.mlp.fc1.bias"))?,
                )?,
                fc2: LinearBias::new(
                    get(&format!("{p}.mlp.fc2.weight"))?,
                    get(&format!("{p}.mlp.fc2.bias"))?,
                )?,
                inter: cfg.intermediate_size,
            });
        }
        let dec_norm = get("model.decoder.norm.weight")?;

        Ok(Self {
            cfg,
            tok,
            dev,
            backend_label,
            zero_bias,
            rotary_dim,
            rope_cos,
            rope_sin,
            conv1_w,
            gn_w,
            gn_b,
            conv2_w,
            conv2_b,
            conv3_w,
            conv3_b,
            enc_layers,
            enc_norm,
            embed_tokens,
            proj_out_t,
            dec_layers,
            dec_norm,
        })
    }

    fn encode(&self, audio_16k: &[f32]) -> Result<Tensor> {
        // Ensure minimum length so conv1(127,64) -> conv2(7,3) -> conv3(3,2) yields >= 2 frames
        let mut buf: Vec<f32> = audio_16k.to_vec();
        if buf.len() < 1600 {
            buf.resize(1600, 0.0);
        }
        let n = buf.len();
        let x = Tensor::from_vec(buf, (1, 1, n), &self.dev)?;

        let h = x.conv1d(&self.conv1_w, 0, 64, 1, 1)?.tanh()?;
        let h = group_norm_1(&h, &self.gn_w, &self.gn_b)?;
        let h = h
            .conv1d(&self.conv2_w, 0, 3, 1, 1)?
            .broadcast_add(&self.conv2_b)?
            .gelu_erf()?;
        let h = h
            .conv1d(&self.conv3_w, 0, 2, 1, 1)?
            .broadcast_add(&self.conv3_b)?
            .gelu_erf()?;
        let mut h = h.transpose(1, 2)?.contiguous()?; // [1, S, D]

        let seq_len = h.dim(1)?;
        let (cos, sin) = if seq_len <= self.rope_cos.dim(0)? {
            (
                self.rope_cos.narrow(0, 0, seq_len)?.contiguous()?,
                self.rope_sin.narrow(0, 0, seq_len)?.contiguous()?,
            )
        } else {
            build_rope_tables(seq_len, self.rotary_dim, self.cfg.rope_theta, &self.dev)?
        };

        for layer in &self.enc_layers {
            let hn = layer_norm_nobias(&h, &layer.ln1, &self.zero_bias)?;
            let attn = layer.self_attn.forward_self(
                &hn,
                &cos,
                &sin,
                self.rotary_dim,
                None,
                false,
            )?;
            h = (h + attn)?;

            let hn2 = layer_norm_nobias(&h, &layer.ln2, &self.zero_bias)?;
            let mlp = layer.fc2.forward(&layer.fc1.forward(&hn2)?.gelu_erf()?)?;
            h = (h + mlp)?;
        }

        layer_norm_nobias(&h, &self.enc_norm, &self.zero_bias)
    }

    /// Transcribe mono 16 kHz float32 audio (values in `[-1.0, 1.0]`) into English text.
    pub fn transcribe(&self, audio_16k: &[f32]) -> Result<String> {
        if audio_16k.len() < 640 {
            return Ok(String::new());
        }
        // Cap single utterance at 45s to stay well inside RoPE / memory bounds.
        let audio = if audio_16k.len() > 16_000 * 45 {
            &audio_16k[..16_000 * 45]
        } else {
            audio_16k
        };

        let enc_out = self.encode(audio)?;

        // Precompute cross-attention K/V once for all decoder layers.
        let mut cross_kv: Vec<(Tensor, Tensor)> = Vec::with_capacity(self.dec_layers.len());
        for layer in &self.dec_layers {
            cross_kv.push(layer.encoder_attn.project_kv(&enc_out)?);
        }
        let mut self_kv: Vec<Option<(Tensor, Tensor)>> = vec![None; self.dec_layers.len()];

        // Official Moonshine cap: ~6 tokens/sec prevents runaway repetition on noisy clips.
        let audio_secs = audio.len() as f64 / (MOONSHINE_SAMPLE_RATE as f64);
        let max_tokens = ((audio_secs * 6.5).ceil() as usize + 8)
            .clamp(12, self.cfg.max_position_embeddings.max(194));

        let mut token = self.cfg.decoder_start_token_id;
        let mut generated: Vec<u32> = Vec::with_capacity(max_tokens.min(64));

        for step in 0..max_tokens {
            let tok_t = Tensor::from_vec(vec![token], (1,), &self.dev)?;
            let mut h = self.embed_tokens.index_select(&tok_t, 0)?.unsqueeze(0)?; // [1, 1, D]

            let cos = self.rope_cos.narrow(0, step, 1)?.contiguous()?;
            let sin = self.rope_sin.narrow(0, step, 1)?.contiguous()?;

            for (li, layer) in self.dec_layers.iter().enumerate() {
                let hn = layer_norm_nobias(&h, &layer.ln1, &self.zero_bias)?;
                let sa = layer.self_attn.forward_self(
                    &hn,
                    &cos,
                    &sin,
                    self.rotary_dim,
                    Some(&mut self_kv[li]),
                    true,
                )?;
                h = (h + sa)?;

                let hn2 = layer_norm_nobias(&h, &layer.ln2, &self.zero_bias)?;
                let (ref kc, ref vc) = cross_kv[li];
                let ca = layer.encoder_attn.forward_cross(&hn2, kc, vc)?;
                h = (h + ca)?;

                let hn3 = layer_norm_nobias(&h, &layer.ln3, &self.zero_bias)?;
                let fc1 = layer.fc1.forward(&hn3)?;
                let hidden = fc1.narrow(2, 0, layer.inter)?;
                let gate = fc1.narrow(2, layer.inter, layer.inter)?.silu()?;
                let mlp = layer.fc2.forward(&(gate * hidden)?)?;
                h = (h + mlp)?;
            }

            let h_norm = layer_norm_nobias(&h, &self.dec_norm, &self.zero_bias)?.squeeze(0)?; // [1, D]
            let logits = h_norm.matmul(&self.proj_out_t)?.squeeze(0)?; // [V]
            let next_tok = logits.argmax(D::Minus1)?.to_scalar::<u32>()?;
            if next_tok == self.cfg.eos_token_id || next_tok == self.cfg.pad_token_id {
                break;
            }
            generated.push(next_tok);
            token = next_tok;

            // Simple 3-gram repetition loop guard for silence/noise edge cases.
            if generated.len() >= 12 {
                let n = generated.len();
                if generated[n - 3..n] == generated[n - 6..n - 3]
                    && generated[n - 6..n - 3] == generated[n - 9..n - 6]
                {
                    generated.truncate(n - 6);
                    break;
                }
            }
        }

        let skip = [
            self.cfg.bos_token_id,
            self.cfg.decoder_start_token_id,
            self.cfg.eos_token_id,
            self.cfg.pad_token_id,
        ];
        Ok(self.tok.decode(&generated, &skip))
    }
}

// --------------------------------------------------------------------------- WAV Loader + Resampler

/// Simple linear resampler for mono float32 PCM (`src_sr` -> `dst_sr`).
pub fn resample_linear(input: &[f32], src_sr: u32, dst_sr: u32) -> Vec<f32> {
    if input.is_empty() || src_sr == dst_sr || src_sr == 0 || dst_sr == 0 {
        return input.to_vec();
    }
    let ratio = src_sr as f64 / dst_sr as f64;
    let out_len = ((input.len() as f64) / ratio).round().max(1.0) as usize;
    let mut out = Vec::with_capacity(out_len);
    let last = input.len() - 1;
    for i in 0..out_len {
        let pos = (i as f64) * ratio;
        let idx = (pos.floor() as usize).min(last);
        let frac = (pos - idx as f64) as f32;
        let a = input[idx];
        let b = input[(idx + 1).min(last)];
        out.push(a + (b - a) * frac);
    }
    out
}

/// Read a standard PCM-16 or IEEE-float32 WAV file, downmix to mono, and resample to 16 kHz.
pub fn read_wav_mono_16k(path: &Path) -> Result<Vec<f32>> {
    let bytes =
        fs::read(path).with_context(|| format!("Failed to read WAV file {}", path.display()))?;
    ensure!(
        bytes.len() >= 44 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE",
        "{} is not a valid RIFF/WAVE file",
        path.display()
    );

    let mut pos = 12usize;
    let mut audio_format: u16 = 0;
    let mut channels: u16 = 0;
    let mut sample_rate: u32 = 0;
    let mut bits_per_sample: u16 = 0;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let sz = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let body_start = pos + 8;
        let body_end = (body_start + sz).min(bytes.len());
        if id == b"fmt " && sz >= 16 && body_end >= body_start + 16 {
            let b = &bytes[body_start..body_end];
            audio_format = u16::from_le_bytes([b[0], b[1]]);
            channels = u16::from_le_bytes([b[2], b[3]]);
            sample_rate = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
            bits_per_sample = u16::from_le_bytes([b[14], b[15]]);
        } else if id == b"data" {
            data_slice = Some(&bytes[body_start..body_end]);
        }
        pos = body_start + sz + (sz & 1);
    }

    let data = data_slice.context("WAV file missing 'data' chunk")?;
    ensure!(channels >= 1 && sample_rate > 0, "Invalid WAV fmt header");

    let ch = channels as usize;
    let mono: Vec<f32> = match (audio_format, bits_per_sample) {
        (1, 16) => {
            let mut out = Vec::with_capacity(data.len() / (2 * ch));
            for frame in data.chunks_exact(2 * ch) {
                let mut sum = 0.0f32;
                for c in 0..ch {
                    let s = i16::from_le_bytes([frame[2 * c], frame[2 * c + 1]]);
                    sum += (s as f32) / 32768.0;
                }
                out.push(sum / ch as f32);
            }
            out
        }
        (3, 32) => {
            let mut out = Vec::with_capacity(data.len() / (4 * ch));
            for frame in data.chunks_exact(4 * ch) {
                let mut sum = 0.0f32;
                for c in 0..ch {
                    let s = f32::from_le_bytes([
                        frame[4 * c],
                        frame[4 * c + 1],
                        frame[4 * c + 2],
                        frame[4 * c + 3],
                    ]);
                    sum += s;
                }
                out.push(sum / ch as f32);
            }
            out
        }
        other => bail!(
            "Unsupported WAV format {:?} (supported: 16-bit PCM or 32-bit float)",
            other
        ),
    };

    Ok(resample_linear(&mono, sample_rate, MOONSHINE_SAMPLE_RATE))
}

// --------------------------------------------------------------------------- Tests

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sentencepiece_detokenizer_handles_spaces_and_byte_tokens() -> Result<()> {
        let json = serde_json::json!({
            "added_tokens": [
                {"id": 1, "content": "<s>", "special": true},
                {"id": 2, "content": "</s>", "special": true}
            ],
            "model": {
                "vocab": {
                    "▁Hello": 10,
                    "▁world": 11,
                    "!": 12,
                    "<0xC3>": 13,
                    "<0xA9>": 14
                }
            }
        })
        .to_string();
        let tok = MoonshineTokenizer::from_json_str(&json)?;
        assert_eq!(tok.decode(&[1, 10, 11, 12, 2], &[1, 2]), "Hello world!");
        assert_eq!(tok.decode(&[10, 13, 14], &[1, 2]), "Helloé");
        Ok(())
    }

    #[test]
    fn group_norm_1_matches_reference() -> Result<()> {
        let dev = Device::Cpu;
        let data = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let x = Tensor::from_vec(data.clone(), (1, 2, 3), &dev)?;
        let w = Tensor::from_vec(vec![1.0f32, 2.0], (1, 2, 1), &dev)?;
        let b = Tensor::from_vec(vec![0.5f32, -0.5], (1, 2, 1), &dev)?;
        let y = group_norm_1(&x, &w, &b)?.flatten_all()?.to_vec1::<f32>()?;

        let mean = data.iter().sum::<f32>() / 6.0;
        let var = data.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / 6.0;
        let inv = 1.0 / (var + 1e-5).sqrt();
        for (i, &v) in data.iter().enumerate() {
            let c = i / 3;
            let expected = (v - mean) * inv * if c == 0 { 1.0 } else { 2.0 }
                + if c == 0 { 0.5 } else { -0.5 };
            assert!((y[i] - expected).abs() < 1e-5, "idx {i}: {} vs {expected}", y[i]);
        }
        Ok(())
    }

    #[test]
    fn partial_interleaved_rope_preserves_tail_dims() -> Result<()> {
        let dev = Device::Cpu;
        let (cos, sin) = build_rope_tables(4, 4, 10_000.0, &dev)?;
        let x = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0, 9.0, 10.0], (1, 1, 1, 6), &dev)?;
        let y = apply_partial_rope_i(&x, &cos.narrow(0, 1, 1)?, &sin.narrow(0, 1, 1)?, 4)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        // Tail dims [4, 5] must pass through unchanged.
        assert!((y[4] - 9.0).abs() < 1e-6);
        assert!((y[5] - 10.0).abs() < 1e-6);
        // Pair (1.0, 2.0) rotated by angle = 1.0 rad:
        let c0 = 1.0f32.cos();
        let s0 = 1.0f32.sin();
        assert!((y[0] - (1.0 * c0 - 2.0 * s0)).abs() < 1e-5);
        assert!((y[1] - (1.0 * s0 + 2.0 * c0)).abs() < 1e-5);
        Ok(())
    }
}
