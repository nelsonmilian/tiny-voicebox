//! Libra-TTS (0.3B, Apache 2.0, `Ekam/Libra-TTS`) Apple Silicon Metal backend in pure Rust
//! powered by Hugging Face `candle` (`candle-core` + `candle-nn` with `metal`).
//!
//! Supports both INT8 block-quantized `Q8_0` (`model.q8_0.gguf`, ~325 MB, default — uses Metal's
//! dedicated `kernel_mul_mv_q8_0_f32` GEMV kernel for fast autoregressive decoding) and BF16
//! (`model.safetensors`, 614 MB), paired with `codec.safetensors` (373 MB F32 head / F16 body).

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{anyhow, bail, ensure, Context, Result};
use candle_core::backend::BackendStorage;
use candle_core::quantized::{gguf_file, GgmlDType, QMatMul, QTensor};
use candle_core::{
    CpuStorage, CustomOp1, CustomOp2, CustomOp3, DType, Device, IndexOp, InplaceOp3, Layout,
    MetalStorage, Module, Shape, Tensor,
};
use candle_metal_kernels::metal::{ComputeCommandEncoder, ComputePipeline};
use candle_nn::ops::{layer_norm, rms_norm, sdpa};
use candle_nn::rotary_emb::rope;
use objc2_metal::MTLSize;

use crate::libra::{
    build_prompt, end_run_on, gumbel_noise_groups, language_runs, sample_first_code,
    LibraCodecConfig, LibraConfig, LibraFrontend, LibraPrompt, LibraVoice, TransformerDims,
    UTTERANCE_GAP_SECS,
};

pub const LIBRA_Q8_FILENAME: &str = "model.q8_0.gguf";
const CODEC_CHUNK: usize = 24;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LibraQuant {
    Q8,
    Bf16,
}

fn get_t<'a>(w: &'a HashMap<String, Tensor>, key: &str) -> Result<&'a Tensor> {
    w.get(key)
        .with_context(|| format!("Missing tensor '{key}' in safetensors"))
}

// --------------------------------------------------------------------------- Offline Q8_0 GGUF Quantizer

fn quantize_matrix_q8(t: &Tensor) -> Result<QTensor> {
    let f = t.to_dtype(DType::F32)?.contiguous()?;
    let dtype = if f.rank() == 2 && f.dim(1)? % 32 == 0 {
        GgmlDType::Q8_0
    } else {
        GgmlDType::F32
    };
    Ok(QTensor::quantize(&f, dtype)?)
}

fn quantize_tensor_f32(t: &Tensor) -> Result<QTensor> {
    let f = t.to_dtype(DType::F32)?.contiguous()?;
    Ok(QTensor::quantize(&f, GgmlDType::F32)?)
}

/// Quantize `dir/model.safetensors` (BF16, ~614 MB) to `dir/model.q8_0.gguf` (INT8 `Q8_0`, ~325 MB).
///
/// Pre-fuses QKV (`q.V`/`k.V`/`v.V` -> `qkv.V`) and Gate/Up (`gate.V`/`up.V` -> `gu.V`) low-rank
/// projections and pre-transposes factorized embedding `B` matrices (`*.B` -> `*.BT`) so Metal
/// loads directly into `QMatMul` with zero runtime transposition or concatenation.
pub fn quantize_libra_to_q8(dir: &Path, remove_bf16: bool, quiet: bool) -> Result<PathBuf> {
    let src_path = dir.join("model.safetensors");
    let dst_path = dir.join(LIBRA_Q8_FILENAME);
    if !src_path.is_file() {
        if dst_path.is_file() {
            return Ok(dst_path);
        }
        bail!(
            "Cannot quantize Libra-TTS: {} not found",
            src_path.display()
        );
    }

    let t0 = Instant::now();
    let src_bytes = fs::metadata(&src_path).map(|m| m.len()).unwrap_or(0);
    if !quiet {
        eprintln!(
            "Quantizing Libra-TTS to INT8 (Q8_0): {} -> {} ...",
            src_path.display(),
            dst_path.display()
        );
    }

    let cfg = LibraConfig::load(dir)?;
    let w = candle_core::safetensors::load(&src_path, &Device::Cpu)
        .with_context(|| format!("Failed to load {} on CPU", src_path.display()))?;

    let mut consumed: HashSet<String> = HashSet::new();
    let mut out_tensors: Vec<(String, QTensor)> = Vec::with_capacity(w.len());

    // Pre-fuse low-rank QKV and Gate/Up V projections along dim 0 ([rq+rk+rv, in]).
    for (prefix, n_layers) in [
        ("talker", cfg.talker.layers),
        ("predictor", cfg.predictor.layers),
    ] {
        for k in 0..n_layers {
            let p = format!("{prefix}.{k}");
            let (qv_k, kv_k, vv_k) = (format!("{p}.q.V"), format!("{p}.k.V"), format!("{p}.v.V"));
            if w.contains_key(&qv_k)
                && w.contains_key(&kv_k)
                && w.contains_key(&vv_k)
                && !w.contains_key(&format!("{p}.q.b"))
                && !w.contains_key(&format!("{p}.k.b"))
                && !w.contains_key(&format!("{p}.v.b"))
            {
                let qkv_v = Tensor::cat(&[&w[&qv_k], &w[&kv_k], &w[&vv_k]], 0)?;
                out_tensors.push((format!("{p}.qkv.V"), quantize_matrix_q8(&qkv_v)?));
                consumed.insert(qv_k);
                consumed.insert(kv_k);
                consumed.insert(vv_k);
            }

            let (gv_k, uv_k) = (format!("{p}.gate.V"), format!("{p}.up.V"));
            if w.contains_key(&gv_k)
                && w.contains_key(&uv_k)
                && !w.contains_key(&format!("{p}.gate.b"))
                && !w.contains_key(&format!("{p}.up.b"))
            {
                let gu_v = Tensor::cat(&[&w[&gv_k], &w[&uv_k]], 0)?;
                out_tensors.push((format!("{p}.gu.V"), quantize_matrix_q8(&gu_v)?));
                consumed.insert(gv_k);
                consumed.insert(uv_k);
            }
        }
    }

    let mut keys: Vec<&String> = w.keys().collect();
    keys.sort();
    for key in keys {
        if consumed.contains(key) {
            continue;
        }
        let t = &w[key];
        if let Some(stem) = key.strip_suffix(".B") {
            // Factorized embedding B is [r, hidden]; transpose to [hidden, r] so QMatMul computes A[ids] @ B.
            let bt = t.to_dtype(DType::F32)?.t()?.contiguous()?;
            out_tensors.push((format!("{stem}.BT"), quantize_matrix_q8(&bt)?));
        } else if t.rank() == 2 {
            out_tensors.push((key.clone(), quantize_matrix_q8(t)?));
        } else {
            out_tensors.push((key.clone(), quantize_tensor_f32(t)?));
        }
    }
    drop(w);

    out_tensors.sort_by(|a, b| a.0.cmp(&b.0));

    let tmp_path = dst_path.with_extension(format!("gguf.tmp.{}", std::process::id()));
    let write_res: Result<()> = (|| {
        let f = File::create(&tmp_path)
            .with_context(|| format!("Failed to create {}", tmp_path.display()))?;
        let mut writer = BufWriter::new(f);
        let arch_val = gguf_file::Value::String("libra-tts".to_string());
        let quant_val = gguf_file::Value::String("Q8_0".to_string());
        let metadata: Vec<(&str, &gguf_file::Value)> = vec![
            ("general.architecture", &arch_val),
            ("libra.quant", &quant_val),
        ];
        let refs: Vec<(&str, &QTensor)> = out_tensors
            .iter()
            .map(|(k, qt)| (k.as_str(), qt))
            .collect();
        gguf_file::write(&mut writer, &metadata, &refs)
            .context("Failed to write Q8_0 GGUF file")?;
        Ok(())
    })();

    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(e);
    }

    fs::rename(&tmp_path, &dst_path).with_context(|| {
        format!(
            "Failed to rename {} -> {}",
            tmp_path.display(),
            dst_path.display()
        )
    })?;

    let dst_bytes = fs::metadata(&dst_path).map(|m| m.len()).unwrap_or(0);
    if remove_bf16 {
        fs::remove_file(&src_path).with_context(|| {
            format!("Failed to remove BF16 weights {}", src_path.display())
        })?;
    }
    if !quiet {
        eprintln!(
            "  quantized Q8_0 GGUF ready: {:.1} MB -> {:.1} MB in {:.2}s{}",
            src_bytes as f64 / (1024.0 * 1024.0),
            dst_bytes as f64 / (1024.0 * 1024.0),
            t0.elapsed().as_secs_f64(),
            if remove_bf16 { " (removed BF16 model.safetensors)" } else { "" }
        );
    }
    Ok(dst_path)
}

struct GgufStore {
    file: File,
    content: gguf_file::Content,
    dev: Device,
}

impl GgufStore {
    fn open(path: &Path, dev: &Device) -> Result<Self> {
        let mut file = File::open(path)
            .with_context(|| format!("Failed to open {}", path.display()))?;
        let content = gguf_file::Content::read(&mut file)
            .with_context(|| format!("Failed to parse GGUF header in {}", path.display()))?;
        Ok(Self {
            file,
            content,
            dev: dev.clone(),
        })
    }

    fn contains(&self, key: &str) -> bool {
        self.content.tensor_infos.contains_key(key)
    }

    fn shape_dim(&self, key: &str, dim: usize) -> Result<usize> {
        let info = self
            .content
            .tensor_infos
            .get(key)
            .with_context(|| format!("Missing tensor '{key}' in GGUF"))?;
        Ok(info.shape.dim(dim)?)
    }

    /// Load a 1D or small F32 tensor directly onto Metal via CPU read (avoids GPU blit sync).
    fn tensor_f32(&mut self, key: &str) -> Result<Tensor> {
        let qt = self
            .content
            .tensor(&mut self.file, key, &Device::Cpu)
            .with_context(|| format!("Failed to load tensor '{key}' from GGUF"))?;
        Ok(qt.dequantize(&self.dev)?.contiguous()?)
    }

    /// Load a 2D weight matrix as `QMatMul` (`Q8_0` stays quantized on Metal; `F32` loads via CPU).
    fn qmatmul(&mut self, key: &str) -> Result<QMatMul> {
        let dtype = self
            .content
            .tensor_infos
            .get(key)
            .with_context(|| format!("Missing tensor '{key}' in GGUF"))?
            .ggml_dtype;
        match dtype {
            GgmlDType::F32 | GgmlDType::F16 | GgmlDType::BF16 => {
                let t = self.tensor_f32(key)?;
                Ok(QMatMul::Tensor(t))
            }
            _ => {
                let qt = self
                    .content
                    .tensor(&mut self.file, key, &self.dev)
                    .with_context(|| format!("Failed to load Q8 tensor '{key}' from GGUF"))?;
                Ok(QMatMul::from_qtensor(qt)?)
            }
        }
    }
}

// --------------------------------------------------------------------------- Linear & Embedding

enum OpWeight {
    Dense { wt: Tensor },
    LowRank { vt: Tensor, ut: Tensor },
    Q8Dense { w: QMatMul },
    Q8LowRank { v: QMatMul, u: QMatMul },
}

struct Op {
    w: OpWeight,
    b: Option<Tensor>,
}

impl Op {
    fn load(w: &HashMap<String, Tensor>, prefix: &str, dtype: DType) -> Result<Self> {
        let b = match w.get(&format!("{prefix}.b")) {
            Some(t) => Some(t.to_dtype(dtype)?.contiguous()?),
            None => None,
        };
        let weight = if let Some(dense) = w.get(&format!("{prefix}.W")) {
            OpWeight::Dense {
                wt: dense.to_dtype(dtype)?.t()?.contiguous()?,
            }
        } else {
            let u = get_t(w, &format!("{prefix}.U"))?
                .to_dtype(dtype)?
                .t()?
                .contiguous()?;
            let v = get_t(w, &format!("{prefix}.V"))?
                .to_dtype(dtype)?
                .t()?
                .contiguous()?;
            OpWeight::LowRank { vt: v, ut: u }
        };
        Ok(Self { w: weight, b })
    }

    fn load_gguf(store: &mut GgufStore, prefix: &str) -> Result<Self> {
        let b = if store.contains(&format!("{prefix}.b")) {
            Some(store.tensor_f32(&format!("{prefix}.b"))?)
        } else {
            None
        };
        let weight = if store.contains(&format!("{prefix}.W")) {
            OpWeight::Q8Dense {
                w: store.qmatmul(&format!("{prefix}.W"))?,
            }
        } else {
            let u = store.qmatmul(&format!("{prefix}.U"))?;
            let v = store.qmatmul(&format!("{prefix}.V"))?;
            OpWeight::Q8LowRank { v, u }
        };
        Ok(Self { w: weight, b })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let y = match &self.w {
            OpWeight::Dense { wt } => x.matmul(wt)?,
            OpWeight::LowRank { vt, ut } => x.matmul(vt)?.matmul(ut)?,
            OpWeight::Q8Dense { w } => w.forward(x)?,
            OpWeight::Q8LowRank { v, u } => u.forward(&v.forward(x)?)?,
        };
        match &self.b {
            Some(b) => Ok(y.broadcast_add(b)?),
            None => Ok(y),
        }
    }
}

enum Emb {
    Dense { w: Tensor },
    Factorized { a: Tensor, b: Tensor },
    Q8Dense { w: QMatMul, dev: Device },
    Q8Factorized { a: QMatMul, bt: QMatMul, dev: Device },
}

impl Emb {
    fn load(w: &HashMap<String, Tensor>, prefix: &str, dtype: DType) -> Result<Self> {
        if let Some(dense) = w.get(&format!("{prefix}.W")) {
            Ok(Self::Dense {
                w: dense.to_dtype(dtype)?.contiguous()?,
            })
        } else {
            let a = get_t(w, &format!("{prefix}.A"))?
                .to_dtype(dtype)?
                .contiguous()?;
            let b = get_t(w, &format!("{prefix}.B"))?
                .to_dtype(dtype)?
                .contiguous()?;
            Ok(Self::Factorized { a, b })
        }
    }

    fn load_gguf(store: &mut GgufStore, prefix: &str) -> Result<Self> {
        let dev = store.dev.clone();
        if store.contains(&format!("{prefix}.W")) {
            Ok(Self::Q8Dense {
                w: store.qmatmul(&format!("{prefix}.W"))?,
                dev,
            })
        } else {
            let a = store.qmatmul(&format!("{prefix}.A"))?;
            let bt = store.qmatmul(&format!("{prefix}.BT"))?;
            Ok(Self::Q8Factorized { a, bt, dev })
        }
    }

    fn forward(&self, ids: &Tensor) -> Result<Tensor> {
        match self {
            Self::Dense { w } => Ok(w.index_select(ids, 0)?),
            Self::Factorized { a, b } => Ok(a.index_select(ids, 0)?.matmul(b)?),
            Self::Q8Dense { w, .. } => Ok(w.embedding(ids)?),
            Self::Q8Factorized { a, bt, .. } => Ok(bt.forward(&a.embedding(ids)?)?),
        }
    }

    /// Single-token lookup (`[1, D]`).
    fn forward_one(&self, id: usize) -> Result<Tensor> {
        match self {
            Self::Dense { w } => Ok(w.narrow(0, id, 1)?),
            Self::Factorized { a, b } => Ok(a.narrow(0, id, 1)?.matmul(b)?),
            Self::Q8Dense { w, dev } => {
                let id_t = Tensor::from_vec(vec![id as u32], (1,), dev)?;
                Ok(w.embedding(&id_t)?)
            }
            Self::Q8Factorized { a, bt, dev } => {
                let id_t = Tensor::from_vec(vec![id as u32], (1,), dev)?;
                Ok(bt.forward(&a.embedding(&id_t)?)?)
            }
        }
    }
}

// --------------------------------------------------------------------------- Transformer Stack (Talker & Predictor)

enum QkvProj {
    FusedLowRank {
        qkv_vt: Tensor,
        rq: usize,
        rk: usize,
        rv: usize,
        q_ut: Tensor,
        k_ut: Tensor,
        v_ut: Tensor,
    },
    Q8FusedLowRank {
        qkv_v: QMatMul,
        rq: usize,
        rk: usize,
        rv: usize,
        q_u: QMatMul,
        k_u: QMatMul,
        v_u: QMatMul,
    },
    Separate {
        q: Op,
        k: Op,
        v: Op,
    },
}

enum GateUpProj {
    FusedLowRank {
        gu_vt: Tensor,
        rg: usize,
        ru: usize,
        g_ut: Tensor,
        u_ut: Tensor,
    },
    Q8FusedLowRank {
        gu_v: QMatMul,
        rg: usize,
        ru: usize,
        g_u: QMatMul,
        u_u: QMatMul,
    },
    Separate {
        gate: Op,
        up: Op,
    },
}

struct StackLayer {
    ln1: Tensor,
    ln2: Tensor,
    qn: Tensor,
    kn: Tensor,
    qkv: QkvProj,
    o: Op,
    gu: GateUpProj,
    down: Op,
}

struct Stack {
    n_heads: usize,
    n_kv: usize,
    hd: usize,
    eps: f32,
    scale: f32,
    layers: Vec<StackLayer>,
    norm: Tensor,
    cos_table: Tensor,
    sin_table: Tensor,
    cos_sin_table: Option<Tensor>, // [max_pos, head_dim] F32 for fused rmsnorm_rope_f32
}

fn precompute_rope_tables(
    max_pos: usize,
    head_dim: usize,
    theta: f64,
    dtype: DType,
    dev: &Device,
) -> Result<(Tensor, Tensor)> {
    let half = head_dim / 2;
    let mut inv = Vec::with_capacity(half);
    for j in 0..half {
        inv.push(1.0f64 / theta.powf((2 * j) as f64 / head_dim as f64));
    }
    let mut cos_v = Vec::with_capacity(max_pos * half);
    let mut sin_v = Vec::with_capacity(max_pos * half);
    for p in 0..max_pos {
        let pf = p as f64;
        for &f in &inv {
            let ang = pf * f;
            cos_v.push(ang.cos() as f32);
            sin_v.push(ang.sin() as f32);
        }
    }
    let cos = Tensor::from_vec(cos_v, (max_pos, half), dev)?
        .to_dtype(dtype)?
        .contiguous()?;
    let sin = Tensor::from_vec(sin_v, (max_pos, half), dev)?
        .to_dtype(dtype)?
        .contiguous()?;
    Ok((cos, sin))
}

impl Stack {
    fn load(
        w: &HashMap<String, Tensor>,
        prefix: &str,
        g: &TransformerDims,
        max_pos: usize,
        dtype: DType,
        dev: &Device,
    ) -> Result<Self> {
        let mut layers = Vec::with_capacity(g.layers);
        for k in 0..g.layers {
            let p = format!("{prefix}.{k}");
            let ln1 = get_t(w, &format!("{p}.ln1"))?.to_dtype(dtype)?.contiguous()?;
            let ln2 = get_t(w, &format!("{p}.ln2"))?.to_dtype(dtype)?.contiguous()?;
            let qn = get_t(w, &format!("{p}.qn"))?.to_dtype(dtype)?.contiguous()?;
            let kn = get_t(w, &format!("{p}.kn"))?.to_dtype(dtype)?.contiguous()?;
            let q = Op::load(w, &format!("{p}.q"), dtype)?;
            let kk = Op::load(w, &format!("{p}.k"), dtype)?;
            let v = Op::load(w, &format!("{p}.v"), dtype)?;
            let o = Op::load(w, &format!("{p}.o"), dtype)?;
            let gate = Op::load(w, &format!("{p}.gate"), dtype)?;
            let up = Op::load(w, &format!("{p}.up"), dtype)?;
            let down = Op::load(w, &format!("{p}.down"), dtype)?;

            let qkv = match (&q.w, &kk.w, &v.w, &q.b, &kk.b, &v.b) {
                (
                    OpWeight::LowRank { vt: qv, ut: qu },
                    OpWeight::LowRank { vt: kv, ut: ku },
                    OpWeight::LowRank { vt: vv, ut: vu },
                    None,
                    None,
                    None,
                ) => {
                    let rq = qv.dim(1)?;
                    let rk = kv.dim(1)?;
                    let rv = vv.dim(1)?;
                    let qkv_vt = Tensor::cat(&[qv, kv, vv], 1)?.contiguous()?;
                    QkvProj::FusedLowRank {
                        qkv_vt,
                        rq,
                        rk,
                        rv,
                        q_ut: qu.clone(),
                        k_ut: ku.clone(),
                        v_ut: vu.clone(),
                    }
                }
                _ => QkvProj::Separate { q, k: kk, v },
            };

            let gu = match (&gate.w, &up.w, &gate.b, &up.b) {
                (
                    OpWeight::LowRank { vt: gv, ut: gu_t },
                    OpWeight::LowRank { vt: uv, ut: uu },
                    None,
                    None,
                ) => {
                    let rg = gv.dim(1)?;
                    let ru = uv.dim(1)?;
                    let gu_vt = Tensor::cat(&[gv, uv], 1)?.contiguous()?;
                    GateUpProj::FusedLowRank {
                        gu_vt,
                        rg,
                        ru,
                        g_ut: gu_t.clone(),
                        u_ut: uu.clone(),
                    }
                }
                _ => GateUpProj::Separate { gate, up },
            };

            layers.push(StackLayer {
                ln1,
                ln2,
                qn,
                kn,
                qkv,
                o,
                gu,
                down,
            });
        }
        let norm = get_t(w, &format!("{prefix}.norm"))?
            .to_dtype(dtype)?
            .contiguous()?;
        let (cos_table, sin_table) =
            precompute_rope_tables(max_pos, g.head_dim, g.rope_theta, dtype, dev)?;
        Ok(Self {
            n_heads: g.heads,
            n_kv: g.kv_heads,
            hd: g.head_dim,
            eps: g.eps,
            scale: (g.head_dim as f32).powf(-0.5),
            layers,
            norm,
            cos_table,
            sin_table,
            cos_sin_table: None,
        })
    }

    fn load_gguf(
        store: &mut GgufStore,
        prefix: &str,
        g: &TransformerDims,
        max_pos: usize,
    ) -> Result<Self> {
        let mut layers = Vec::with_capacity(g.layers);
        for k in 0..g.layers {
            let p = format!("{prefix}.{k}");
            let ln1 = store.tensor_f32(&format!("{p}.ln1"))?;
            let ln2 = store.tensor_f32(&format!("{p}.ln2"))?;
            let qn = store.tensor_f32(&format!("{p}.qn"))?;
            let kn = store.tensor_f32(&format!("{p}.kn"))?;
            let o = Op::load_gguf(store, &format!("{p}.o"))?;
            let down = Op::load_gguf(store, &format!("{p}.down"))?;

            let qkv = if store.contains(&format!("{p}.qkv.V")) {
                let rq = store.shape_dim(&format!("{p}.q.U"), 1)?;
                let rk = store.shape_dim(&format!("{p}.k.U"), 1)?;
                let rv = store.shape_dim(&format!("{p}.v.U"), 1)?;
                QkvProj::Q8FusedLowRank {
                    qkv_v: store.qmatmul(&format!("{p}.qkv.V"))?,
                    rq,
                    rk,
                    rv,
                    q_u: store.qmatmul(&format!("{p}.q.U"))?,
                    k_u: store.qmatmul(&format!("{p}.k.U"))?,
                    v_u: store.qmatmul(&format!("{p}.v.U"))?,
                }
            } else {
                QkvProj::Separate {
                    q: Op::load_gguf(store, &format!("{p}.q"))?,
                    k: Op::load_gguf(store, &format!("{p}.k"))?,
                    v: Op::load_gguf(store, &format!("{p}.v"))?,
                }
            };

            let gu = if store.contains(&format!("{p}.gu.V")) {
                let rg = store.shape_dim(&format!("{p}.gate.U"), 1)?;
                let ru = store.shape_dim(&format!("{p}.up.U"), 1)?;
                GateUpProj::Q8FusedLowRank {
                    gu_v: store.qmatmul(&format!("{p}.gu.V"))?,
                    rg,
                    ru,
                    g_u: store.qmatmul(&format!("{p}.gate.U"))?,
                    u_u: store.qmatmul(&format!("{p}.up.U"))?,
                }
            } else {
                GateUpProj::Separate {
                    gate: Op::load_gguf(store, &format!("{p}.gate"))?,
                    up: Op::load_gguf(store, &format!("{p}.up"))?,
                }
            };

            layers.push(StackLayer {
                ln1,
                ln2,
                qn,
                kn,
                qkv,
                o,
                gu,
                down,
            });
        }
        let norm = store.tensor_f32(&format!("{prefix}.norm"))?;
        let (cos_table, sin_table) =
            precompute_rope_tables(max_pos, g.head_dim, g.rope_theta, DType::F32, &store.dev)?;
        let cos_sin_table = if g.head_dim == 128 {
            Some(Tensor::cat(&[&cos_table, &sin_table], 1)?.contiguous()?)
        } else {
            None
        };
        Ok(Self {
            n_heads: g.heads,
            n_kv: g.kv_heads,
            hd: g.head_dim,
            eps: g.eps,
            scale: (g.head_dim as f32).powf(-0.5),
            layers,
            norm,
            cos_table,
            sin_table,
            cos_sin_table,
        })
    }

    fn alloc_kv(&self, max_seq: usize, dtype: DType, dev: &Device) -> Result<Vec<(Tensor, Tensor)>> {
        let mut caches = Vec::with_capacity(self.layers.len());
        for _ in 0..self.layers.len() {
            let k = Tensor::zeros((1, self.n_kv, max_seq, self.hd), dtype, dev)?;
            let v = Tensor::zeros((1, self.n_kv, max_seq, self.hd), dtype, dev)?;
            caches.push((k, v));
        }
        Ok(caches)
    }

    /// Forward `x` (`[T, hidden]`) starting at sequence position `offset`.
    fn forward(
        &self,
        mut x: Tensor,
        offset: usize,
        caches: &[(Tensor, Tensor)],
        kernels: Option<&FusedKernels>,
    ) -> Result<Tensor> {
        let t_len = x.dim(0)?;
        let cos = self.cos_table.narrow(0, offset, t_len)?;
        let sin = self.sin_table.narrow(0, offset, t_len)?;
        let cos_sin_row = if t_len == 1 {
            self.cos_sin_table
                .as_ref()
                .map(|cs| cs.narrow(0, offset, 1))
                .transpose()?
        } else {
            None
        };
        let do_causal = t_len > 1;
        let kv_len = offset + t_len;
        let silu_mul = kernels.map(|k| &k.silu_mul_f32);
        let rmsnorm_rope = kernels.map(|k| &k.rmsnorm_rope_128_f32);

        for (layer_idx, l) in self.layers.iter().enumerate() {
            let h = rms_norm(&x, &l.ln1, self.eps)?;
            let (q_lin, k_lin, v_lin) = match &l.qkv {
                QkvProj::FusedLowRank {
                    qkv_vt,
                    rq,
                    rk,
                    rv,
                    q_ut,
                    k_ut,
                    v_ut,
                } => {
                    let r = h.matmul(qkv_vt)?;
                    let (rq_t, rk_t, rv_t) = if t_len == 1 {
                        (
                            r.narrow(1, 0, *rq)?,
                            r.narrow(1, *rq, *rk)?,
                            r.narrow(1, *rq + *rk, *rv)?,
                        )
                    } else {
                        (
                            r.narrow(1, 0, *rq)?.contiguous()?,
                            r.narrow(1, *rq, *rk)?.contiguous()?,
                            r.narrow(1, *rq + *rk, *rv)?.contiguous()?,
                        )
                    };
                    (rq_t.matmul(q_ut)?, rk_t.matmul(k_ut)?, rv_t.matmul(v_ut)?)
                }
                QkvProj::Q8FusedLowRank {
                    qkv_v,
                    rq,
                    rk,
                    rv,
                    q_u,
                    k_u,
                    v_u,
                } => {
                    let r = qkv_v.forward(&h)?;
                    let (rq_t, rk_t, rv_t) = if t_len == 1 {
                        (
                            r.narrow(1, 0, *rq)?,
                            r.narrow(1, *rq, *rk)?,
                            r.narrow(1, *rq + *rk, *rv)?,
                        )
                    } else {
                        (
                            r.narrow(1, 0, *rq)?.contiguous()?,
                            r.narrow(1, *rq, *rk)?.contiguous()?,
                            r.narrow(1, *rq + *rk, *rv)?.contiguous()?,
                        )
                    };
                    (q_u.forward(&rq_t)?, k_u.forward(&rk_t)?, v_u.forward(&rv_t)?)
                }
                QkvProj::Separate { q, k, v } => (q.forward(&h)?, k.forward(&h)?, v.forward(&h)?),
            };

            let (q, k, v) = if t_len == 1 {
                if let (Some(pipe), Some(cs_row)) = (rmsnorm_rope, cos_sin_row.as_ref()) {
                    if q_lin.dtype() == DType::F32 && self.hd == 128 {
                        let q = q_lin.apply_op3_no_bwd(
                            &l.qn,
                            cs_row,
                            &RmsNormRope128F32Op {
                                pipeline: pipe.clone(),
                                n_heads: self.n_heads,
                                eps: self.eps,
                            },
                        )?;
                        let k = k_lin.apply_op3_no_bwd(
                            &l.kn,
                            cs_row,
                            &RmsNormRope128F32Op {
                                pipeline: pipe.clone(),
                                n_heads: self.n_kv,
                                eps: self.eps,
                            },
                        )?;
                        let v = v_lin.reshape((1, self.n_kv, 1, self.hd))?;
                        (q, k, v)
                    } else {
                        let q = rope(
                            &rms_norm(&q_lin.reshape((1, self.n_heads, 1, self.hd))?, &l.qn, self.eps)?,
                            &cos,
                            &sin,
                        )?;
                        let k = rope(
                            &rms_norm(&k_lin.reshape((1, self.n_kv, 1, self.hd))?, &l.kn, self.eps)?,
                            &cos,
                            &sin,
                        )?;
                        let v = v_lin.reshape((1, self.n_kv, 1, self.hd))?;
                        (q, k, v)
                    }
                } else {
                    let q = rope(
                        &rms_norm(&q_lin.reshape((1, self.n_heads, 1, self.hd))?, &l.qn, self.eps)?,
                        &cos,
                        &sin,
                    )?;
                    let k = rope(
                        &rms_norm(&k_lin.reshape((1, self.n_kv, 1, self.hd))?, &l.kn, self.eps)?,
                        &cos,
                        &sin,
                    )?;
                    let v = v_lin.reshape((1, self.n_kv, 1, self.hd))?;
                    (q, k, v)
                }
            } else {
                let q = rms_norm(&q_lin.reshape((t_len, self.n_heads, self.hd))?, &l.qn, self.eps)?
                    .transpose(0, 1)?
                    .unsqueeze(0)?
                    .contiguous()?;
                let k = rms_norm(&k_lin.reshape((t_len, self.n_kv, self.hd))?, &l.kn, self.eps)?
                    .transpose(0, 1)?
                    .unsqueeze(0)?
                    .contiguous()?;
                let v = v_lin
                    .reshape((t_len, self.n_kv, self.hd))?
                    .transpose(0, 1)?
                    .unsqueeze(0)?
                    .contiguous()?;
                (rope(&q, &cos, &sin)?, rope(&k, &cos, &sin)?, v)
            };

            let (ref kc, ref vc) = caches[layer_idx];
            kc.slice_set(&k, 2, offset)?;
            vc.slice_set(&v, 2, offset)?;
            let k_view = kc.narrow(2, 0, kv_len)?;
            let v_view = vc.narrow(2, 0, kv_len)?;

            let a = sdpa(&q, &k_view, &v_view, None, do_causal, self.scale, 1.0)?;
            let a = if t_len == 1 {
                a.reshape((1, self.n_heads * self.hd))?
            } else {
                a.squeeze(0)?
                    .transpose(0, 1)?
                    .contiguous()?
                    .reshape((t_len, self.n_heads * self.hd))?
            };
            x = (x + l.o.forward(&a)?)?;

            let h2 = rms_norm(&x, &l.ln2, self.eps)?;
            let (g, u) = match &l.gu {
                GateUpProj::FusedLowRank {
                    gu_vt,
                    rg,
                    ru,
                    g_ut,
                    u_ut,
                } => {
                    let r = h2.matmul(gu_vt)?;
                    let (rg_t, ru_t) = if t_len == 1 {
                        (r.narrow(1, 0, *rg)?, r.narrow(1, *rg, *ru)?)
                    } else {
                        (
                            r.narrow(1, 0, *rg)?.contiguous()?,
                            r.narrow(1, *rg, *ru)?.contiguous()?,
                        )
                    };
                    (rg_t.matmul(g_ut)?, ru_t.matmul(u_ut)?)
                }
                GateUpProj::Q8FusedLowRank {
                    gu_v,
                    rg,
                    ru,
                    g_u,
                    u_u,
                } => {
                    let r = gu_v.forward(&h2)?;
                    let (rg_t, ru_t) = if t_len == 1 {
                        (r.narrow(1, 0, *rg)?, r.narrow(1, *rg, *ru)?)
                    } else {
                        (
                            r.narrow(1, 0, *rg)?.contiguous()?,
                            r.narrow(1, *rg, *ru)?.contiguous()?,
                        )
                    };
                    (g_u.forward(&rg_t)?, u_u.forward(&ru_t)?)
                }
                GateUpProj::Separate { gate, up } => (gate.forward(&h2)?, up.forward(&h2)?),
            };
            let act = match silu_mul {
                Some(pipe) if g.dtype() == DType::F32 => g.apply_op2_no_bwd(
                    &u,
                    &SiluMulF32Op {
                        pipeline: pipe.clone(),
                    },
                )?,
                _ => (g.silu()? * u)?,
            };
            let mlp = l.down.forward(&act)?;
            x = (x + mlp)?;
        }
        Ok(x)
    }
}

// --------------------------------------------------------------------------- Custom Fused Metal Kernels (Codec + Transformer + Sampler)

const LIBRA_FUSED_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

kernel void snake_f16(
    device const half* x [[buffer(0)]],
    device const float* a [[buffer(1)]],
    device const float* ib [[buffer(2)]],
    device half* y [[buffer(3)]],
    constant uint& C [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint idx = gid.y * C + c;
    float xf = float(x[idx]);
    float s = sin(xf * a[c]);
    y[idx] = half(xf + s * s * ib[c]);
}

kernel void add_bias_f16(
    device const half* x [[buffer(0)]],
    device const half* b [[buffer(1)]],
    device half* y [[buffer(2)]],
    constant uint& C [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint idx = gid.y * C + c;
    y[idx] = x[idx] + b[c];
}

kernel void add_bias_res_f16(
    device const half* x [[buffer(0)]],
    device const half* b [[buffer(1)]],
    device const half* res [[buffer(2)]],
    device half* y [[buffer(3)]],
    constant uint& C [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint idx = gid.y * C + c;
    y[idx] = x[idx] + b[c] + res[idx];
}

kernel void im2col_k7_f16(
    device const half* xp [[buffer(0)]],
    device half* col [[buffer(1)]],
    constant uint& C [[buffer(2)]],
    constant uint& dil [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint t = gid.y;
    uint dst_base = t * (7u * C) + c;
    for (uint j = 0; j < 7u; ++j) {
        col[dst_base + j * C] = xp[(t + j * dil) * C + c];
    }
}

kernel void silu_mul_f32(
    device const float* g [[buffer(0)]],
    device const float* u [[buffer(1)]],
    device float* y [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    float gv = g[tid];
    y[tid] = (gv / (1.0f + exp(-gv))) * u[tid];
}

// Single-simdgroup-per-head fused RMSNorm + half-split RoPE for T=1, head_dim=128, F32.
// Zero threadgroup barriers; replaces rms_norm + rope (2 kernels -> 1).
kernel void rmsnorm_rope_128_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* cos_sin [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    uint head [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_simdgroup]]
) {
    uint base = head * 128u;
    uint i0 = tid;
    uint i1 = tid + 32u;
    uint i2 = tid + 64u;
    uint i3 = tid + 96u;

    float x0 = x[base + i0];
    float x1 = x[base + i1];
    float x2 = x[base + i2];
    float x3 = x[base + i3];

    float ss = simd_sum(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3);
    float inv = rsqrt(ss * (1.0f / 128.0f) + eps);

    float n0 = x0 * inv * w[i0];
    float n1 = x1 * inv * w[i1];
    float n2 = x2 * inv * w[i2];
    float n3 = x3 * inv * w[i3];

    float c0 = cos_sin[i0];
    float s0 = cos_sin[64u + i0];
    float c1 = cos_sin[i1];
    float s1 = cos_sin[64u + i1];

    y[base + i0] = n0 * c0 - n2 * s0;
    y[base + i2] = n0 * s0 + n2 * c0;
    y[base + i1] = n1 * c1 - n3 * s1;
    y[base + i3] = n1 * s1 + n3 * c1;
}

// Single-dispatch exact top-k + Gumbel argmax on [vocab] F32 logits (vocab <= 4096).
// 1 threadgroup of 256 threads (8 simdgroups x 32 lanes) -> replaces 12 kernels + 2 bitonic sorts!
kernel void topk_gumbel_f32(
    device const float* logits [[buffer(0)]],
    device const float* noise [[buffer(1)]],
    device uint* out_idx [[buffer(2)]],
    constant uint& vocab [[buffer(3)]],
    constant uint& top_k [[buffer(4)]],
    constant float& inv_t [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tiisg [[thread_index_in_simdgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]]
) {
    float vals[16];
    uint idxs[16];
    uint count = 0u;
    uint use_topk = (top_k > 0u && top_k < vocab) ? 1u : 0u;
    uint iters = (use_topk != 0u) ? top_k : 1u;

    for (uint i = tid; i < vocab; i += 256u) {
        float v = logits[i] * inv_t;
        if (use_topk == 0u) {
            v += noise[i];
        }
        vals[count] = v;
        idxs[count] = i;
        count++;
    }

    threadgroup float sg_val[8];
    threadgroup uint sg_idx[8];
    threadgroup uint win_idx;

    float best_score = -INFINITY;
    uint best_code = 0u;

    for (uint it = 0u; it < iters; ++it) {
        float lv = -INFINITY;
        uint li = 0xFFFFFFFFu;
        for (uint j = 0u; j < count; ++j) {
            if (vals[j] > lv) {
                lv = vals[j];
                li = idxs[j];
            }
        }
        float sm = simd_max(lv);
        uint cand_i = (lv == sm) ? li : 0xFFFFFFFFu;
        uint best_sg_i = simd_min(cand_i);
        if (tiisg == 0u) {
            sg_val[sgitg] = sm;
            sg_idx[sgitg] = best_sg_i;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float bv = -INFINITY;
            uint bi = 0xFFFFFFFFu;
            for (uint s = 0u; s < 8u; ++s) {
                float sv = sg_val[s];
                uint si = sg_idx[s];
                if (sv > bv || (sv == bv && si < bi)) {
                    bv = sv;
                    bi = si;
                }
            }
            win_idx = bi;
            float sc = (use_topk != 0u) ? (bv + noise[bi]) : bv;
            if (sc > best_score || (sc == best_score && bi < best_code)) {
                best_score = sc;
                best_code = bi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint w = win_idx;
        for (uint j = 0u; j < count; ++j) {
            if (idxs[j] == w) {
                vals[j] = -INFINITY;
            }
        }
    }

    if (tid == 0u) {
        out_idx[0] = best_code;
    }
}
"#;

#[derive(Clone)]
struct FusedKernels {
    snake_f16: Arc<ComputePipeline>,
    add_bias_f16: Arc<ComputePipeline>,
    add_bias_res_f16: Arc<ComputePipeline>,
    im2col_k7_f16: Arc<ComputePipeline>,
    silu_mul_f32: Arc<ComputePipeline>,
    rmsnorm_rope_128_f32: Arc<ComputePipeline>,
    topk_gumbel_f32: Arc<ComputePipeline>,
}

impl FusedKernels {
    fn compile(dev: &Device) -> Result<Self> {
        let mdev = dev.as_metal_device()?;
        let lib = mdev
            .device()
            .new_library_with_source(LIBRA_FUSED_MSL, None)
            .map_err(|e| anyhow!("Failed to compile fused Metal shaders: {e}"))?;
        let make = |name: &str| -> Result<Arc<ComputePipeline>> {
            let f = lib
                .get_function(name, None)
                .map_err(|e| anyhow!("Missing Metal function '{name}': {e}"))?;
            let p = mdev
                .device()
                .new_compute_pipeline_state_with_function(&f)
                .map_err(|e| anyhow!("Failed to build pipeline '{name}': {e}"))?;
            Ok(Arc::new(p))
        };
        Ok(Self {
            snake_f16: make("snake_f16")?,
            add_bias_f16: make("add_bias_f16")?,
            add_bias_res_f16: make("add_bias_res_f16")?,
            im2col_k7_f16: make("im2col_k7_f16")?,
            silu_mul_f32: make("silu_mul_f32")?,
            rmsnorm_rope_128_f32: make("rmsnorm_rope_128_f32")?,
            topk_gumbel_f32: make("topk_gumbel_f32")?,
        })
    }
}

struct RmsNormRope128F32Op {
    pipeline: Arc<ComputePipeline>,
    n_heads: usize,
    eps: f32,
}

impl CustomOp3 for RmsNormRope128F32Op {
    fn name(&self) -> &'static str {
        "rmsnorm_rope_128_f32"
    }

    fn cpu_fwd(
        &self,
        _s1: &CpuStorage,
        _l1: &Layout,
        _s2: &CpuStorage,
        _l2: &Layout,
        _s3: &CpuStorage,
        _l3: &Layout,
    ) -> candle_core::Result<(CpuStorage, Shape)> {
        candle_core::bail!("rmsnorm_rope_128_f32 is Metal-only")
    }

    fn metal_fwd(
        &self,
        x: &MetalStorage,
        x_l: &Layout,
        w: &MetalStorage,
        w_l: &Layout,
        cs: &MetalStorage,
        cs_l: &Layout,
    ) -> candle_core::Result<(MetalStorage, Shape)> {
        if !x_l.is_contiguous() || !w_l.is_contiguous() || !cs_l.is_contiguous() {
            candle_core::bail!("rmsnorm_rope_128_f32 requires contiguous inputs");
        }
        let el = self.n_heads * 128;
        let out_shape = Shape::from_dims(&[1, self.n_heads, 1, 128]);
        let device = x.device();
        let output = device
            .new_buffer_builder()
            .with_size_for(el, DType::F32)
            .with_label("rmsnorm_rope_128_f32")
            .build()?;
        let encoder = device.command_encoder()?;
        let ce: &ComputeCommandEncoder = encoder.as_ref();
        ce.set_compute_pipeline_state(&self.pipeline);
        ce.set_input_buffer(
            0,
            Some(x.buffer()),
            x_l.start_offset() * x.dtype().size_in_bytes(),
        );
        ce.set_input_buffer(
            1,
            Some(w.buffer()),
            w_l.start_offset() * w.dtype().size_in_bytes(),
        );
        ce.set_input_buffer(
            2,
            Some(cs.buffer()),
            cs_l.start_offset() * cs.dtype().size_in_bytes(),
        );
        ce.set_output_buffer(3, Some(&output), 0);
        ce.set_bytes(4, &self.eps);
        ce.dispatch_thread_groups(
            MTLSize {
                width: self.n_heads,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            },
        );
        Ok((MetalStorage::new(output, device.clone(), el, DType::F32), out_shape))
    }
}

struct SiluMulF32Op {
    pipeline: Arc<ComputePipeline>,
}

impl CustomOp2 for SiluMulF32Op {
    fn name(&self) -> &'static str {
        "silu_mul_f32"
    }

    fn cpu_fwd(
        &self,
        _s1: &CpuStorage,
        _l1: &Layout,
        _s2: &CpuStorage,
        _l2: &Layout,
    ) -> candle_core::Result<(CpuStorage, Shape)> {
        candle_core::bail!("silu_mul_f32 is Metal-only")
    }

    fn metal_fwd(
        &self,
        g: &MetalStorage,
        g_l: &Layout,
        u: &MetalStorage,
        u_l: &Layout,
    ) -> candle_core::Result<(MetalStorage, Shape)> {
        if !g_l.is_contiguous() || !u_l.is_contiguous() {
            candle_core::bail!("silu_mul_f32 requires contiguous inputs");
        }
        let el = g_l.shape().elem_count();
        let device = g.device();
        let output = device
            .new_buffer_builder()
            .with_size_for(el, DType::F32)
            .with_label("silu_mul_f32")
            .build()?;
        let encoder = device.command_encoder()?;
        let ce: &ComputeCommandEncoder = encoder.as_ref();
        ce.set_compute_pipeline_state(&self.pipeline);
        ce.set_input_buffer(
            0,
            Some(g.buffer()),
            g_l.start_offset() * g.dtype().size_in_bytes(),
        );
        ce.set_input_buffer(
            1,
            Some(u.buffer()),
            u_l.start_offset() * u.dtype().size_in_bytes(),
        );
        ce.set_output_buffer(2, Some(&output), 0);
        let tg = self.pipeline.max_total_threads_per_threadgroup().min(256).min(el).max(1);
        ce.dispatch_threads(
            MTLSize {
                width: el,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: tg,
                height: 1,
                depth: 1,
            },
        );
        Ok((
            MetalStorage::new(output, device.clone(), el, DType::F32),
            g_l.shape().clone(),
        ))
    }
}

struct TopkGumbelF32Op {
    pipeline: Arc<ComputePipeline>,
    top_k: usize,
    inv_t: f32,
}

impl CustomOp2 for TopkGumbelF32Op {
    fn name(&self) -> &'static str {
        "topk_gumbel_f32"
    }

    fn cpu_fwd(
        &self,
        _s1: &CpuStorage,
        _l1: &Layout,
        _s2: &CpuStorage,
        _l2: &Layout,
    ) -> candle_core::Result<(CpuStorage, Shape)> {
        candle_core::bail!("topk_gumbel_f32 is Metal-only")
    }

    fn metal_fwd(
        &self,
        logits: &MetalStorage,
        l_l: &Layout,
        noise: &MetalStorage,
        n_l: &Layout,
    ) -> candle_core::Result<(MetalStorage, Shape)> {
        if !l_l.is_contiguous() || !n_l.is_contiguous() {
            candle_core::bail!("topk_gumbel_f32 requires contiguous inputs");
        }
        let vocab = l_l.shape().dims1()?;
        if vocab > 4096 {
            candle_core::bail!("topk_gumbel_f32 supports vocab <= 4096, got {vocab}");
        }
        let device = logits.device();
        let output = device
            .new_buffer_builder()
            .with_size_for(1, DType::U32)
            .with_label("topk_gumbel_f32")
            .build()?;
        let encoder = device.command_encoder()?;
        let ce: &ComputeCommandEncoder = encoder.as_ref();
        ce.set_compute_pipeline_state(&self.pipeline);
        ce.set_input_buffer(
            0,
            Some(logits.buffer()),
            l_l.start_offset() * logits.dtype().size_in_bytes(),
        );
        ce.set_input_buffer(
            1,
            Some(noise.buffer()),
            n_l.start_offset() * noise.dtype().size_in_bytes(),
        );
        ce.set_output_buffer(2, Some(&output), 0);
        let vocab_u32 = vocab as u32;
        let topk_u32 = self.top_k as u32;
        ce.set_bytes(3, &vocab_u32);
        ce.set_bytes(4, &topk_u32);
        ce.set_bytes(5, &self.inv_t);
        ce.dispatch_thread_groups(
            MTLSize {
                width: 1,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );
        Ok((
            MetalStorage::new(output, device.clone(), 1, DType::U32),
            Shape::from_dims(&[1]),
        ))
    }
}

fn dispatch_2d(ce: &ComputeCommandEncoder, pipeline: &ComputePipeline, width: usize, height: usize) {
    let max_tg = pipeline.max_total_threads_per_threadgroup().min(256);
    let tg_x = width.min(32).min(max_tg).max(1);
    let tg_y = (max_tg / tg_x).min(height).max(1);
    ce.dispatch_threads(
        MTLSize {
            width,
            height,
            depth: 1,
        },
        MTLSize {
            width: tg_x,
            height: tg_y,
            depth: 1,
        },
    );
}

impl InplaceOp3 for TopkGumbelF32Op {
    fn name(&self) -> &'static str {
        "topk_gumbel_f32_inplace"
    }

    fn cpu_fwd(
        &self,
        _s1: &mut CpuStorage,
        _l1: &Layout,
        _s2: &CpuStorage,
        _l2: &Layout,
        _s3: &CpuStorage,
        _l3: &Layout,
    ) -> candle_core::Result<()> {
        candle_core::bail!("topk_gumbel_f32_inplace is Metal-only")
    }

    fn metal_fwd(
        &self,
        dst: &mut MetalStorage,
        dst_l: &Layout,
        logits: &MetalStorage,
        l_l: &Layout,
        noise: &MetalStorage,
        n_l: &Layout,
    ) -> candle_core::Result<()> {
        if !dst_l.is_contiguous() || !l_l.is_contiguous() || !n_l.is_contiguous() {
            candle_core::bail!("topk_gumbel_f32_inplace requires contiguous inputs");
        }
        let vocab = l_l.shape().dims1()?;
        if vocab > 4096 {
            candle_core::bail!("topk_gumbel_f32 supports vocab <= 4096, got {vocab}");
        }
        let device = logits.device();
        let encoder = device.command_encoder()?;
        let ce: &ComputeCommandEncoder = encoder.as_ref();
        ce.set_compute_pipeline_state(&self.pipeline);
        ce.set_input_buffer(
            0,
            Some(logits.buffer()),
            l_l.start_offset() * logits.dtype().size_in_bytes(),
        );
        ce.set_input_buffer(
            1,
            Some(noise.buffer()),
            n_l.start_offset() * noise.dtype().size_in_bytes(),
        );
        ce.set_output_buffer(
            2,
            Some(dst.buffer()),
            dst_l.start_offset() * dst.dtype().size_in_bytes(),
        );
        let vocab_u32 = vocab as u32;
        let topk_u32 = self.top_k as u32;
        ce.set_bytes(3, &vocab_u32);
        ce.set_bytes(4, &topk_u32);
        ce.set_bytes(5, &self.inv_t);
        ce.dispatch_thread_groups(
            MTLSize {
                width: 1,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );
        Ok(())
    }
}

struct SnakeF16Op {
    pipeline: Arc<ComputePipeline>,
}

impl CustomOp3 for SnakeF16Op {
    fn name(&self) -> &'static str {
        "snake_f16"
    }

    fn cpu_fwd(
        &self,
        _s1: &CpuStorage,
        _l1: &Layout,
        _s2: &CpuStorage,
        _l2: &Layout,
        _s3: &CpuStorage,
        _l3: &Layout,
    ) -> candle_core::Result<(CpuStorage, Shape)> {
        candle_core::bail!("snake_f16 is Metal-only")
    }

    fn metal_fwd(
        &self,
        x: &MetalStorage,
        x_l: &Layout,
        a: &MetalStorage,
        a_l: &Layout,
        ib: &MetalStorage,
        ib_l: &Layout,
    ) -> candle_core::Result<(MetalStorage, Shape)> {
        if !x_l.is_contiguous() || !a_l.is_contiguous() || !ib_l.is_contiguous() {
            candle_core::bail!("snake_f16 requires contiguous inputs");
        }
        let (t, c) = x_l.shape().dims2()?;
        let el = t * c;
        let device = x.device();
        let output = device
            .new_buffer_builder()
            .with_size_for(el, DType::F16)
            .with_label("snake_f16")
            .build()?;
        let encoder = device.command_encoder()?;
        let ce: &ComputeCommandEncoder = encoder.as_ref();
        ce.set_compute_pipeline_state(&self.pipeline);
        ce.set_input_buffer(0, Some(x.buffer()), x_l.start_offset() * x.dtype().size_in_bytes());
        ce.set_input_buffer(1, Some(a.buffer()), a_l.start_offset() * a.dtype().size_in_bytes());
        ce.set_input_buffer(2, Some(ib.buffer()), ib_l.start_offset() * ib.dtype().size_in_bytes());
        ce.set_output_buffer(3, Some(&output), 0);
        let c_u32 = c as u32;
        ce.set_bytes(4, &c_u32);
        dispatch_2d(ce, &self.pipeline, c, t);
        Ok((
            MetalStorage::new(output, device.clone(), el, DType::F16),
            x_l.shape().clone(),
        ))
    }
}

struct AddBiasF16Op {
    pipeline: Arc<ComputePipeline>,
}

impl CustomOp2 for AddBiasF16Op {
    fn name(&self) -> &'static str {
        "add_bias_f16"
    }

    fn cpu_fwd(
        &self,
        _s1: &CpuStorage,
        _l1: &Layout,
        _s2: &CpuStorage,
        _l2: &Layout,
    ) -> candle_core::Result<(CpuStorage, Shape)> {
        candle_core::bail!("add_bias_f16 is Metal-only")
    }

    fn metal_fwd(
        &self,
        x: &MetalStorage,
        x_l: &Layout,
        b: &MetalStorage,
        b_l: &Layout,
    ) -> candle_core::Result<(MetalStorage, Shape)> {
        if !x_l.is_contiguous() || !b_l.is_contiguous() {
            candle_core::bail!("add_bias_f16 requires contiguous inputs");
        }
        let (t, c) = x_l.shape().dims2()?;
        let el = t * c;
        let device = x.device();
        let output = device
            .new_buffer_builder()
            .with_size_for(el, DType::F16)
            .with_label("add_bias_f16")
            .build()?;
        let encoder = device.command_encoder()?;
        let ce: &ComputeCommandEncoder = encoder.as_ref();
        ce.set_compute_pipeline_state(&self.pipeline);
        ce.set_input_buffer(0, Some(x.buffer()), x_l.start_offset() * x.dtype().size_in_bytes());
        ce.set_input_buffer(1, Some(b.buffer()), b_l.start_offset() * b.dtype().size_in_bytes());
        ce.set_output_buffer(2, Some(&output), 0);
        let c_u32 = c as u32;
        ce.set_bytes(3, &c_u32);
        dispatch_2d(ce, &self.pipeline, c, t);
        Ok((
            MetalStorage::new(output, device.clone(), el, DType::F16),
            x_l.shape().clone(),
        ))
    }
}

struct AddBiasResF16Op {
    pipeline: Arc<ComputePipeline>,
}

impl CustomOp3 for AddBiasResF16Op {
    fn name(&self) -> &'static str {
        "add_bias_res_f16"
    }

    fn cpu_fwd(
        &self,
        _s1: &CpuStorage,
        _l1: &Layout,
        _s2: &CpuStorage,
        _l2: &Layout,
        _s3: &CpuStorage,
        _l3: &Layout,
    ) -> candle_core::Result<(CpuStorage, Shape)> {
        candle_core::bail!("add_bias_res_f16 is Metal-only")
    }

    fn metal_fwd(
        &self,
        x: &MetalStorage,
        x_l: &Layout,
        b: &MetalStorage,
        b_l: &Layout,
        res: &MetalStorage,
        res_l: &Layout,
    ) -> candle_core::Result<(MetalStorage, Shape)> {
        if !x_l.is_contiguous() || !b_l.is_contiguous() || !res_l.is_contiguous() {
            candle_core::bail!("add_bias_res_f16 requires contiguous inputs");
        }
        let (t, c) = x_l.shape().dims2()?;
        let el = t * c;
        let device = x.device();
        let output = device
            .new_buffer_builder()
            .with_size_for(el, DType::F16)
            .with_label("add_bias_res_f16")
            .build()?;
        let encoder = device.command_encoder()?;
        let ce: &ComputeCommandEncoder = encoder.as_ref();
        ce.set_compute_pipeline_state(&self.pipeline);
        ce.set_input_buffer(0, Some(x.buffer()), x_l.start_offset() * x.dtype().size_in_bytes());
        ce.set_input_buffer(1, Some(b.buffer()), b_l.start_offset() * b.dtype().size_in_bytes());
        ce.set_input_buffer(
            2,
            Some(res.buffer()),
            res_l.start_offset() * res.dtype().size_in_bytes(),
        );
        ce.set_output_buffer(3, Some(&output), 0);
        let c_u32 = c as u32;
        ce.set_bytes(4, &c_u32);
        dispatch_2d(ce, &self.pipeline, c, t);
        Ok((
            MetalStorage::new(output, device.clone(), el, DType::F16),
            x_l.shape().clone(),
        ))
    }
}

struct Im2ColK7F16Op {
    pipeline: Arc<ComputePipeline>,
    t_len: usize,
    dilation: usize,
}

impl CustomOp1 for Im2ColK7F16Op {
    fn name(&self) -> &'static str {
        "im2col_k7_f16"
    }

    fn cpu_fwd(&self, _s: &CpuStorage, _l: &Layout) -> candle_core::Result<(CpuStorage, Shape)> {
        candle_core::bail!("im2col_k7_f16 is Metal-only")
    }

    fn metal_fwd(&self, xp: &MetalStorage, xp_l: &Layout) -> candle_core::Result<(MetalStorage, Shape)> {
        if !xp_l.is_contiguous() {
            candle_core::bail!("im2col_k7_f16 requires contiguous input");
        }
        let (_t_tot, c) = xp_l.shape().dims2()?;
        let out_shape = Shape::from_dims(&[self.t_len, 7 * c]);
        let el = self.t_len * 7 * c;
        let device = xp.device();
        let output = device
            .new_buffer_builder()
            .with_size_for(el, DType::F16)
            .with_label("im2col_k7_f16")
            .build()?;
        let encoder = device.command_encoder()?;
        let ce: &ComputeCommandEncoder = encoder.as_ref();
        ce.set_compute_pipeline_state(&self.pipeline);
        ce.set_input_buffer(
            0,
            Some(xp.buffer()),
            xp_l.start_offset() * xp.dtype().size_in_bytes(),
        );
        ce.set_output_buffer(1, Some(&output), 0);
        let c_u32 = c as u32;
        let d_u32 = self.dilation as u32;
        ce.set_bytes(2, &c_u32);
        ce.set_bytes(3, &d_u32);
        dispatch_2d(ce, &self.pipeline, c, self.t_len);
        Ok((MetalStorage::new(output, device.clone(), el, DType::F16), out_shape))
    }
}

// --------------------------------------------------------------------------- Codec Decoder (F32 Head + F16 Body)

struct SnakeParams {
    a: Tensor,  // F32 [C]
    ib: Tensor, // F32 [C]
}

impl SnakeParams {
    fn load(w: &HashMap<String, Tensor>, prefix: &str) -> Result<Self> {
        Ok(Self {
            a: get_t(w, &format!("{prefix}.a"))?
                .to_dtype(DType::F32)?
                .contiguous()?,
            ib: get_t(w, &format!("{prefix}.ib"))?
                .to_dtype(DType::F32)?
                .contiguous()?,
        })
    }

    fn forward(&self, x: &Tensor, kernels: Option<&FusedKernels>) -> Result<Tensor> {
        if let Some(k) = kernels {
            if x.dtype() == DType::F16 && x.device().is_metal() {
                return Ok(x.apply_op3_no_bwd(
                    &self.a,
                    &self.ib,
                    &SnakeF16Op {
                        pipeline: k.snake_f16.clone(),
                    },
                )?);
            }
        }
        let orig_dt = x.dtype();
        let xf = if orig_dt == DType::F32 {
            x.clone()
        } else {
            x.to_dtype(DType::F32)?
        };
        let y = (xf.clone() + xf.broadcast_mul(&self.a)?.sin()?.sqr()?.broadcast_mul(&self.ib)?)?;
        if orig_dt == DType::F32 {
            Ok(y)
        } else {
            Ok(y.to_dtype(orig_dt)?)
        }
    }
}

struct CausalConv {
    /// Pre-sliced `[K]` list of contiguous `[I, O]` weight matrices (used for F32 head convs).
    w: Vec<Tensor>,
    /// Pre-flattened `[7*I, O]` weight matrix for single-GEMM F16 body convolutions.
    w_flat: Option<Tensor>,
    b: Tensor,
    in_channels: usize,
}

impl CausalConv {
    fn load(w: &HashMap<String, Tensor>, prefix: &str) -> Result<Self> {
        let raw_w = get_t(w, &format!("{prefix}.w"))?;
        let b = get_t(w, &format!("{prefix}.b"))?.contiguous()?;
        // F32 head convs are stored [O, K, I]; F16 body convs are stored [K, I, O].
        let w_kio = if raw_w.dtype() == DType::F32 {
            raw_w.permute((1, 2, 0))?.contiguous()?
        } else {
            raw_w.contiguous()?
        };
        let (k, in_c, out_c) = w_kio.dims3()?;
        let w_flat = if raw_w.dtype() == DType::F16 && k == 7 {
            Some(w_kio.reshape((k * in_c, out_c))?.contiguous()?)
        } else {
            None
        };
        let mut slices = Vec::with_capacity(k);
        for j in 0..k {
            slices.push(w_kio.i(j)?.contiguous()?);
        }
        Ok(Self {
            w: slices,
            w_flat,
            b,
            in_channels: in_c,
        })
    }

    fn hist_len(&self, dilation: usize) -> usize {
        (self.w.len() - 1) * dilation
    }

    fn forward(
        &self,
        x: &Tensor,
        hist: &mut Tensor,
        dilation: usize,
        kernels: Option<&FusedKernels>,
    ) -> Result<Tensor> {
        let t_len = x.dim(0)?;
        let span = hist.dim(0)?;
        let xp = if span > 0 {
            Tensor::cat(&[&*hist, x], 0)?
        } else {
            x.clone()
        };
        let y = if let (Some(w_flat), Some(k)) = (&self.w_flat, kernels) {
            if x.dtype() == DType::F16 && x.device().is_metal() {
                let col = xp.apply_op1_no_bwd(&Im2ColK7F16Op {
                    pipeline: k.im2col_k7_f16.clone(),
                    t_len,
                    dilation,
                })?;
                let raw = col.matmul(w_flat)?;
                raw.apply_op2_no_bwd(
                    &self.b,
                    &AddBiasF16Op {
                        pipeline: k.add_bias_f16.clone(),
                    },
                )?
            } else {
                let mut acc = xp
                    .narrow(0, 0, t_len)?
                    .matmul(&self.w[0])?
                    .broadcast_add(&self.b)?;
                for (j, wj) in self.w.iter().enumerate().skip(1) {
                    acc = (acc + xp.narrow(0, j * dilation, t_len)?.matmul(wj)?)?;
                }
                acc
            }
        } else {
            let mut acc = xp
                .narrow(0, 0, t_len)?
                .matmul(&self.w[0])?
                .broadcast_add(&self.b)?;
            for (j, wj) in self.w.iter().enumerate().skip(1) {
                acc = (acc + xp.narrow(0, j * dilation, t_len)?.matmul(wj)?)?;
            }
            acc
        };
        if span > 0 {
            *hist = xp.narrow(0, xp.dim(0)? - span, span)?.contiguous()?;
        }
        Ok(y)
    }
}

struct CodecTrLayer {
    ln1: Tensor,
    wqkv: Tensor,
    wo: Tensor,
    ls1: Tensor,
    ln2: Tensor,
    wgu: Tensor,
    wd: Tensor,
    ls2: Tensor,
}

struct CodecTransformer {
    in_w: Tensor,
    in_b: Tensor,
    layers: Vec<CodecTrLayer>,
    norm: Tensor,
    out_w: Tensor,
    out_b: Tensor,
}

struct CodecUpsample {
    tw: Tensor,
    tb: Tensor,
    dw_w: Vec<Tensor>, // 7 vectors of [C]
    dw_b: Tensor,
    ln_w: Tensor,
    ln_b: Tensor,
    w1: Tensor,
    b1: Tensor,
    w2: Tensor,
    b2: Tensor,
    gamma: Tensor,
    channels: usize,
}

struct CodecResBlock {
    s1: SnakeParams,
    c1: CausalConv,
    s2: SnakeParams,
    w2: Tensor,
    b2: Tensor,
}

struct CodecBodyBlock {
    rate: usize,
    snake: SnakeParams,
    tw_a: Tensor,
    tw_b: Tensor,
    tb: Tensor,
    in_channels: usize,
    res: Vec<CodecResBlock>,
}

struct CodecState {
    pre: Tensor,
    k: Vec<Tensor>,
    v: Vec<Tensor>,
    up: Vec<Tensor>,
    conv0: Tensor,
    prev: Vec<Tensor>,
    res: Vec<Vec<Tensor>>,
    out: Tensor,
}

struct CodecDecoder {
    cfg: LibraCodecConfig,
    dev: Device,
    kernels: FusedKernels,
    inv_freq: Vec<f64>,
    // Head (F32)
    cb_first: Tensor,
    proj_first: Tensor,
    cb_rest: Tensor,
    proj_rest: Tensor,
    pre_conv: CausalConv,
    tr: CodecTransformer,
    up: Vec<CodecUpsample>,
    conv0: CausalConv,
    // Body (F16 weights, F32 snakes + conv_out.b)
    body_dtype: DType,
    blocks: Vec<CodecBodyBlock>,
    snake_out: SnakeParams,
    conv_out_w: Tensor,
    conv_out_b: Tensor,
}

impl CodecDecoder {
    fn load(path: &Path, cfg: &LibraCodecConfig, dev: &Device, kernels: FusedKernels) -> Result<Self> {
        let w = candle_core::safetensors::load(path, dev)
            .with_context(|| format!("Failed to load {}", path.display()))?;

        let cb_first = get_t(&w, "head.cb_first")?.contiguous()?;
        let proj_first = get_t(&w, "head.proj_first")?.contiguous()?;
        let cb_rest = get_t(&w, "head.cb_rest")?.contiguous()?;
        let proj_rest = get_t(&w, "head.proj_rest")?.contiguous()?;
        let pre_conv = CausalConv::load(&w, "head.pre_conv")?;

        let mut tr_layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let p = format!("head.tr.layers.{i}");
            tr_layers.push(CodecTrLayer {
                ln1: get_t(&w, &format!("{p}.ln1"))?.contiguous()?,
                wqkv: get_t(&w, &format!("{p}.wqkv"))?.contiguous()?,
                wo: get_t(&w, &format!("{p}.wo"))?.contiguous()?,
                ls1: get_t(&w, &format!("{p}.ls1"))?.contiguous()?,
                ln2: get_t(&w, &format!("{p}.ln2"))?.contiguous()?,
                wgu: get_t(&w, &format!("{p}.wgu"))?.contiguous()?,
                wd: get_t(&w, &format!("{p}.wd"))?.contiguous()?,
                ls2: get_t(&w, &format!("{p}.ls2"))?.contiguous()?,
            });
        }
        let tr = CodecTransformer {
            in_w: get_t(&w, "head.tr.in_w")?.contiguous()?,
            in_b: get_t(&w, "head.tr.in_b")?.contiguous()?,
            layers: tr_layers,
            norm: get_t(&w, "head.tr.norm")?.contiguous()?,
            out_w: get_t(&w, "head.tr.out_w")?.contiguous()?,
            out_b: get_t(&w, "head.tr.out_b")?.contiguous()?,
        };

        let mut up = Vec::new();
        for i in 0.. {
            let p = format!("head.up.{i}");
            if !w.contains_key(&format!("{p}.tw")) {
                break;
            }
            let dw_raw = get_t(&w, &format!("{p}.dw_w"))?.contiguous()?;
            let mut dw_w = Vec::with_capacity(7);
            for j in 0..7 {
                dw_w.push(dw_raw.i(j)?.contiguous()?);
            }
            let ln_w = get_t(&w, &format!("{p}.ln_w"))?.contiguous()?;
            let channels = ln_w.dim(0)?;
            up.push(CodecUpsample {
                tw: get_t(&w, &format!("{p}.tw"))?.contiguous()?,
                tb: get_t(&w, &format!("{p}.tb"))?.contiguous()?,
                dw_w,
                dw_b: get_t(&w, &format!("{p}.dw_b"))?.contiguous()?,
                ln_w,
                ln_b: get_t(&w, &format!("{p}.ln_b"))?.contiguous()?,
                w1: get_t(&w, &format!("{p}.w1"))?.contiguous()?,
                b1: get_t(&w, &format!("{p}.b1"))?.contiguous()?,
                w2: get_t(&w, &format!("{p}.w2"))?.contiguous()?,
                b2: get_t(&w, &format!("{p}.b2"))?.contiguous()?,
                gamma: get_t(&w, &format!("{p}.gamma"))?.contiguous()?,
                channels,
            });
        }
        let conv0 = CausalConv::load(&w, "head.conv0")?;

        let mut blocks = Vec::with_capacity(cfg.upsample_rates.len());
        let mut body_dtype = DType::F16;
        for (i, &rate) in cfg.upsample_rates.iter().enumerate() {
            let p = format!("body.blocks.{i}");
            let tw_a = get_t(&w, &format!("{p}.tw_a"))?.contiguous()?;
            if i == 0 {
                body_dtype = tw_a.dtype();
            }
            let in_channels = tw_a.dim(0)?;
            let mut res = Vec::with_capacity(3);
            for r in 0..3 {
                let rp = format!("{p}.res.{r}");
                res.push(CodecResBlock {
                    s1: SnakeParams::load(&w, &format!("{rp}.s1"))?,
                    c1: CausalConv::load(&w, &format!("{rp}.c1"))?,
                    s2: SnakeParams::load(&w, &format!("{rp}.s2"))?,
                    w2: get_t(&w, &format!("{rp}.w2"))?.contiguous()?,
                    b2: get_t(&w, &format!("{rp}.b2"))?.contiguous()?,
                });
            }
            blocks.push(CodecBodyBlock {
                rate,
                snake: SnakeParams::load(&w, &format!("{p}.snake"))?,
                tw_a,
                tw_b: get_t(&w, &format!("{p}.tw_b"))?.contiguous()?,
                tb: get_t(&w, &format!("{p}.tb"))?.contiguous()?,
                in_channels,
                res,
            });
        }
        let snake_out = SnakeParams::load(&w, "body.snake_out")?;
        let conv_out_w = get_t(&w, "body.conv_out.w")?.contiguous()?;
        let conv_out_b = get_t(&w, "body.conv_out.b")?
            .to_dtype(DType::F32)?
            .contiguous()?;

        let half = cfg.head_dim / 2;
        let mut inv_freq = Vec::with_capacity(half);
        for j in 0..half {
            inv_freq.push(1.0f64 / cfg.rope_theta.powf((2 * j) as f64 / cfg.head_dim as f64));
        }

        Ok(Self {
            cfg: cfg.clone(),
            dev: dev.clone(),
            kernels,
            inv_freq,
            cb_first,
            proj_first,
            cb_rest,
            proj_rest,
            pre_conv,
            tr,
            up,
            conv0,
            body_dtype,
            blocks,
            snake_out,
            conv_out_w,
            conv_out_b,
        })
    }

    fn initial_state(&self) -> Result<CodecState> {
        let hdt = self.proj_first.dtype();
        let bdt = self.body_dtype;
        let keep = self.cfg.sliding_window - 1;
        let kv_shape = (1, self.cfg.num_attention_heads, keep, self.cfg.head_dim);
        let mut k = Vec::with_capacity(self.tr.layers.len());
        let mut v = Vec::with_capacity(self.tr.layers.len());
        for _ in 0..self.tr.layers.len() {
            k.push(Tensor::zeros(kv_shape, hdt, &self.dev)?);
            v.push(Tensor::zeros(kv_shape, hdt, &self.dev)?);
        }
        let mut up = Vec::with_capacity(self.up.len());
        for u in &self.up {
            up.push(Tensor::zeros((6, u.channels), hdt, &self.dev)?);
        }
        let mut prev = Vec::with_capacity(self.blocks.len());
        let mut res = Vec::with_capacity(self.blocks.len());
        for b in &self.blocks {
            prev.push(Tensor::zeros((1, b.in_channels), bdt, &self.dev)?);
            let mut r_states = Vec::with_capacity(3);
            for (rb, &d) in b.res.iter().zip(&[1usize, 3, 9]) {
                r_states.push(Tensor::zeros((rb.c1.hist_len(d), rb.c1.in_channels), bdt, &self.dev)?);
            }
            res.push(r_states);
        }
        Ok(CodecState {
            pre: Tensor::zeros(
                (self.pre_conv.hist_len(1), self.pre_conv.in_channels),
                hdt,
                &self.dev,
            )?,
            k,
            v,
            up,
            conv0: Tensor::zeros(
                (self.conv0.hist_len(1), self.conv0.in_channels),
                hdt,
                &self.dev,
            )?,
            prev,
            res,
            out: Tensor::zeros((6, self.conv_out_w.dim(1)?), DType::F32, &self.dev)?,
        })
    }

    fn rope_and_mask(&self, start: usize, n: usize) -> Result<(Tensor, Tensor, Option<Tensor>)> {
        let half = self.inv_freq.len();
        let mut cos_v = Vec::with_capacity(n * half);
        let mut sin_v = Vec::with_capacity(n * half);
        for t in 0..n {
            let pos = (start + t) as f64;
            for &f in &self.inv_freq {
                let ang = pos * f;
                cos_v.push(ang.cos() as f32);
                sin_v.push(ang.sin() as f32);
            }
        }
        let cos = Tensor::from_vec(cos_v, (n, half), &self.dev)?;
        let sin = Tensor::from_vec(sin_v, (n, half), &self.dev)?;

        if n <= 1 {
            return Ok((cos, sin, None));
        }

        let win = self.cfg.sliding_window as isize;
        let k_len = (self.cfg.sliding_window - 1) + n;
        let mut mask_v = Vec::with_capacity(n * k_len);
        for qi in 0..n {
            let q_pos = (start + qi) as isize;
            for ki in 0..k_len {
                let k_pos = (start as isize) - (win - 1) + (ki as isize);
                let allowed = k_pos >= 0 && k_pos <= q_pos && k_pos > q_pos - win;
                mask_v.push(if allowed { 0.0f32 } else { f32::NEG_INFINITY });
            }
        }
        let mask = Tensor::from_vec(mask_v, (1, 1, n, k_len), &self.dev)?
            .broadcast_as((1, self.cfg.num_attention_heads, n, k_len))?
            .contiguous()?;
        Ok((cos, sin, Some(mask)))
    }

    fn decode_chunk(
        &self,
        chunk: &[Vec<i64>],
        start: usize,
        st: &mut CodecState,
    ) -> Result<Vec<f32>> {
        let n = chunk.len();
        let q_groups = chunk[0].len();
        let cb_size = self.cfg.codebook_size as u32;

        let mut c0_vec = Vec::with_capacity(n);
        let mut rest_vec = Vec::with_capacity(n * (q_groups - 1));
        for fr in chunk {
            c0_vec.push(fr[0].max(0) as u32);
            for (idx, &code) in fr[1..q_groups].iter().enumerate() {
                rest_vec.push((code.max(0) as u32) + (idx as u32) * cb_size);
            }
        }
        let c0_t = Tensor::from_vec(c0_vec, (n,), &self.dev)?;
        let rest_t = Tensor::from_vec(rest_vec, (n * (q_groups - 1),), &self.dev)?;

        let h_first = self
            .cb_first
            .index_select(&c0_t, 0)?
            .matmul(&self.proj_first)?;
        let h_rest = self
            .cb_rest
            .index_select(&rest_t, 0)?
            .reshape((n, q_groups - 1, self.cb_rest.dim(1)?))?
            .sum(1)?
            .matmul(&self.proj_rest)?;
        let h = (h_first + h_rest)?;

        let h = self.pre_conv.forward(&h, &mut st.pre, 1, None)?;

        // Sliding-window transformer (F32)
        let (cos, sin, mask_opt) = self.rope_and_mask(start, n)?;
        let h_heads = self.cfg.num_attention_heads;
        let hd = self.cfg.head_dim;
        let eps = self.cfg.rms_norm_eps;
        let inter = self.cfg.intermediate_size;
        let keep = self.cfg.sliding_window - 1;
        let scale = (hd as f32).powf(-0.5);

        let mut x = h.matmul(&self.tr.in_w)?.broadcast_add(&self.tr.in_b)?;
        for (i, lp) in self.tr.layers.iter().enumerate() {
            let hn = rms_norm(&x, &lp.ln1, eps)?;
            let qkv = hn.matmul(&lp.wqkv)?.reshape((n, 3, h_heads, hd))?;
            let q = qkv
                .narrow(1, 0, 1)?
                .squeeze(1)?
                .transpose(0, 1)?
                .unsqueeze(0)?
                .contiguous()?;
            let k = qkv
                .narrow(1, 1, 1)?
                .squeeze(1)?
                .transpose(0, 1)?
                .unsqueeze(0)?
                .contiguous()?;
            let v = qkv
                .narrow(1, 2, 1)?
                .squeeze(1)?
                .transpose(0, 1)?
                .unsqueeze(0)?
                .contiguous()?;

            let q = rope(&q, &cos, &sin)?;
            let k_rot = rope(&k, &cos, &sin)?;
            let k_full = Tensor::cat(&[&st.k[i], &k_rot], 2)?;
            let v_full = Tensor::cat(&[&st.v[i], &v], 2)?;
            st.k[i] = k_full.narrow(2, n, keep)?.contiguous()?;
            st.v[i] = v_full.narrow(2, n, keep)?.contiguous()?;

            let a = if let Some(ref mask) = mask_opt {
                sdpa(&q, &k_full, &v_full, Some(mask), false, scale, 1.0)?
            } else {
                // n == 1: keep only valid past keys [0..=start] within sliding window
                let valid = start.min(keep);
                let k_v = k_full.narrow(2, keep - valid, valid + 1)?;
                let v_v = v_full.narrow(2, keep - valid, valid + 1)?;
                sdpa(&q, &k_v, &v_v, None, false, scale, 1.0)?
            };
            let a = a
                .squeeze(0)?
                .transpose(0, 1)?
                .contiguous()?
                .reshape((n, h_heads * hd))?;
            x = (x + a.matmul(&lp.wo)?.broadcast_mul(&lp.ls1)?)?;

            let hn2 = rms_norm(&x, &lp.ln2, eps)?;
            let gu = hn2.matmul(&lp.wgu)?;
            let gt = gu.narrow(1, 0, inter)?.contiguous()?.silu()?;
            let up_h = gu.narrow(1, inter, inter)?.contiguous()?;
            x = (x + (gt * up_h)?.matmul(&lp.wd)?.broadcast_mul(&lp.ls2)?)?;
        }
        let mut h = rms_norm(&x, &self.tr.norm, eps)?
            .matmul(&self.tr.out_w)?
            .broadcast_add(&self.tr.out_b)?;

        // Two 2x upsample stages (F32)
        for (u, hist) in self.up.iter().zip(st.up.iter_mut()) {
            let t0 = h.dim(0)?;
            let x_up = h
                .matmul(&u.tw)?
                .broadcast_add(&u.tb)?
                .reshape((2 * t0, u.channels))?;
            let t2 = 2 * t0;
            let xp = Tensor::cat(&[&*hist, &x_up], 0)?;
            *hist = xp.narrow(0, xp.dim(0)? - 6, 6)?.contiguous()?;
            let mut y = xp
                .narrow(0, 0, t2)?
                .broadcast_mul(&u.dw_w[0])?
                .broadcast_add(&u.dw_b)?;
            for (j, dwj) in u.dw_w.iter().enumerate().skip(1) {
                y = (y + xp.narrow(0, j, t2)?.broadcast_mul(dwj)?)?;
            }
            let y = layer_norm(&y, &u.ln_w, &u.ln_b, 1e-6)?;
            let y = y.matmul(&u.w1)?.broadcast_add(&u.b1)?.gelu_erf()?;
            let y = y
                .matmul(&u.w2)?
                .broadcast_add(&u.b2)?
                .broadcast_mul(&u.gamma)?;
            h = (x_up + y)?;
        }

        // conv0 (F32) -> cast to F16 body
        let h = self.conv0.forward(&h, &mut st.conv0, 1, None)?;
        let mut h = h.to_dtype(self.body_dtype)?;

        // Four upsampling blocks (rates 8, 5, 4, 3 in F16 with custom fused Metal kernels)
        let use_fused = self.body_dtype == DType::F16;
        for (bi, bp) in self.blocks.iter().enumerate() {
            let t = h.dim(0)?;
            let x_sn = bp.snake.forward(&h, Some(&self.kernels))?;

            let xs = Tensor::cat(&[&st.prev[bi], &x_sn], 0)?.narrow(0, 0, t)?;
            st.prev[bi] = x_sn.narrow(0, t - 1, 1)?.contiguous()?;
            let ya = x_sn.matmul(&bp.tw_a)?;
            let yb = xs.matmul(&bp.tw_b)?;
            let y = if use_fused {
                ya.apply_op3_no_bwd(
                    &bp.tb,
                    &yb,
                    &AddBiasResF16Op {
                        pipeline: self.kernels.add_bias_res_f16.clone(),
                    },
                )?
            } else {
                (ya.broadcast_add(&bp.tb)? + yb)?
            };
            let out_c = y.dim(1)? / bp.rate;
            let mut x2 = y.reshape((t * bp.rate, out_c))?;

            for ((rb, &d), hist) in bp
                .res
                .iter()
                .zip(&[1usize, 3, 9])
                .zip(st.res[bi].iter_mut())
            {
                let s1_out = rb.s1.forward(&x2, Some(&self.kernels))?;
                let h1 = rb.c1.forward(&s1_out, hist, d, Some(&self.kernels))?;
                let s2_out = rb.s2.forward(&h1, Some(&self.kernels))?;
                let w2_out = s2_out.matmul(&rb.w2)?;
                x2 = if use_fused {
                    w2_out.apply_op3_no_bwd(
                        &rb.b2,
                        &x2,
                        &AddBiasResF16Op {
                            pipeline: self.kernels.add_bias_res_f16.clone(),
                        },
                    )?
                } else {
                    (x2 + w2_out.broadcast_add(&rb.b2)?)?
                };
            }
            h = x2;
        }

        // Final Snake + causal conv_out k=7 -> waveform [-1, 1] F32
        let h = self.snake_out.forward(&h, Some(&self.kernels))?;
        let t_wav = h.dim(0)?;
        let z_new = h.matmul(&self.conv_out_w)?.to_dtype(DType::F32)?;
        let z = Tensor::cat(&[&st.out, &z_new], 0)?;
        st.out = z.narrow(0, t_wav, 6)?.contiguous()?;
        let mut y = z.narrow(0, 0, t_wav)?.narrow(1, 0, 1)?.squeeze(1)?;
        for j in 1..7 {
            let tap = z.narrow(0, j, t_wav)?.narrow(1, j, 1)?.squeeze(1)?;
            y = (y + tap)?;
        }
        let wav = y
            .broadcast_add(&self.conv_out_b)?
            .clamp(-1.0f32, 1.0f32)?
            .to_vec1::<f32>()?;
        Ok(wav)
    }

    fn decode(&self, frames: &[Vec<i64>]) -> Result<Vec<f32>> {
        if frames.is_empty() {
            return Ok(Vec::new());
        }
        let mut st = self.initial_state()?;
        let mut out = Vec::with_capacity(frames.len() * 1920);
        for start in (0..frames.len()).step_by(CODEC_CHUNK) {
            let chunk = &frames[start..(start + CODEC_CHUNK).min(frames.len())];
            let wav = self.decode_chunk(chunk, start, &mut st)?;
            out.extend_from_slice(&wav);
        }
        Ok(out)
    }
}

/// Single-dispatch fused Metal top-k + Gumbel argmax over `[vocab]` F32 logits.
#[cfg(test)]
fn gpu_topk_gumbel_sample(
    logits: &Tensor, // [V] F32 (raw unscaled logits)
    noise_g: &Tensor, // [V] F32
    top_k: usize,
    inv_t: f32,
    kernels: &FusedKernels,
) -> Result<Tensor> {
    Ok(logits.apply_op2_no_bwd(
        noise_g,
        &TopkGumbelF32Op {
            pipeline: kernels.topk_gumbel_f32.clone(),
            top_k,
            inv_t,
        },
    )?)
}

// --------------------------------------------------------------------------- Main Metal Engine

pub struct LibraMetalEngine {
    pub cfg: LibraConfig,
    lang: String,
    voice: LibraVoice,
    style: Option<String>,
    pace: Option<String>,
    seed: u32,
    quiet: bool,
    front: LibraFrontend,
    dev: Device,
    dtype: DType,
    kernels: FusedKernels,
    talker: Stack,
    predictor: Stack,
    text_emb: Emb,
    codec_emb: Emb,
    fc1: Op,
    fc2: Op,
    codec_head: Op,
    pred_emb: Vec<Emb>,
    pred_head: Vec<Op>,
    pred_proj: Option<Op>,
    pad_embed: Tensor,
    decoder: CodecDecoder,
}

impl LibraMetalEngine {
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        dir: &Path,
        voice: Option<&str>,
        lang: &str,
        style: Option<&str>,
        pace: Option<&str>,
        seed: u32,
        lexicon: Option<&Path>,
        quant: LibraQuant,
        quiet: bool,
    ) -> Result<Self> {
        let cfg = LibraConfig::load(dir)?;
        let resolved_voice = cfg.resolve_voice(voice)?.clone();
        let _ = cfg.style_text(style, pace)?;
        let lang_norm = lang.trim().to_lowercase();
        if lang_norm != "auto" {
            let _ = cfg.language(&lang_norm)?;
        }

        let front = LibraFrontend::load(dir, lexicon)?;
        let dev = Device::new_metal(0)
            .map_err(|e| anyhow!("Failed to initialize Apple Metal GPU device: {e}"))?;
        let kernels = FusedKernels::compile(&dev)?;

        let talker_max_pos = cfg.max_frames + 1024;
        let n_res = cfg.num_code_groups - 1;

        let (
            dtype,
            talker,
            predictor,
            text_emb,
            codec_emb,
            fc1,
            fc2,
            codec_head,
            pred_emb,
            pred_head,
            pred_proj,
        ) = match quant {
            LibraQuant::Q8 => {
                let gguf_path = dir.join(LIBRA_Q8_FILENAME);
                if !gguf_path.is_file() {
                    quantize_libra_to_q8(dir, false, quiet)?;
                }
                let mut store = GgufStore::open(&gguf_path, &dev)?;
                let talker = Stack::load_gguf(&mut store, "talker", &cfg.talker, talker_max_pos)?;
                let predictor = Stack::load_gguf(
                    &mut store,
                    "predictor",
                    &cfg.predictor,
                    cfg.num_code_groups + 4,
                )?;
                let text_emb = Emb::load_gguf(&mut store, "text_emb")?;
                let codec_emb = Emb::load_gguf(&mut store, "codec_emb")?;
                let fc1 = Op::load_gguf(&mut store, "fc1")?;
                let fc2 = Op::load_gguf(&mut store, "fc2")?;
                let codec_head = Op::load_gguf(&mut store, "codec_head")?;
                let mut pred_emb = Vec::with_capacity(n_res);
                let mut pred_head = Vec::with_capacity(n_res);
                for i in 0..n_res {
                    pred_emb.push(Emb::load_gguf(&mut store, &format!("pred_emb.{i}"))?);
                    pred_head.push(Op::load_gguf(&mut store, &format!("pred_head.{i}"))?);
                }
                let pred_proj = if store.contains("pred_proj.W") || store.contains("pred_proj.U") {
                    Some(Op::load_gguf(&mut store, "pred_proj")?)
                } else {
                    None
                };
                (
                    DType::F32,
                    talker,
                    predictor,
                    text_emb,
                    codec_emb,
                    fc1,
                    fc2,
                    codec_head,
                    pred_emb,
                    pred_head,
                    pred_proj,
                )
            }
            LibraQuant::Bf16 => {
                let dtype = DType::BF16;
                let model_path = dir.join("model.safetensors");
                let w = candle_core::safetensors::load(&model_path, &dev)
                    .with_context(|| format!("Failed to load {}", model_path.display()))?;
                let talker = Stack::load(&w, "talker", &cfg.talker, talker_max_pos, dtype, &dev)?;
                let predictor = Stack::load(
                    &w,
                    "predictor",
                    &cfg.predictor,
                    cfg.num_code_groups + 4,
                    dtype,
                    &dev,
                )?;
                let text_emb = Emb::load(&w, "text_emb", dtype)?;
                let codec_emb = Emb::load(&w, "codec_emb", dtype)?;
                let fc1 = Op::load(&w, "fc1", dtype)?;
                let fc2 = Op::load(&w, "fc2", dtype)?;
                let codec_head = Op::load(&w, "codec_head", dtype)?;
                let mut pred_emb = Vec::with_capacity(n_res);
                let mut pred_head = Vec::with_capacity(n_res);
                for i in 0..n_res {
                    pred_emb.push(Emb::load(&w, &format!("pred_emb.{i}"), dtype)?);
                    pred_head.push(Op::load(&w, &format!("pred_head.{i}"), dtype)?);
                }
                let pred_proj = if w.contains_key("pred_proj.W") || w.contains_key("pred_proj.U") {
                    Some(Op::load(&w, "pred_proj", dtype)?)
                } else {
                    None
                };
                (
                    dtype,
                    talker,
                    predictor,
                    text_emb,
                    codec_emb,
                    fc1,
                    fc2,
                    codec_head,
                    pred_emb,
                    pred_head,
                    pred_proj,
                )
            }
        };

        let pad_ids = Tensor::from_vec(vec![cfg.tokens.tts_pad as u32], (1,), &dev)?;
        let pad_embed = fc2.forward(&fc1.forward(&text_emb.forward(&pad_ids)?)?.silu()?)?;

        let decoder = CodecDecoder::load(
            &dir.join("codec.safetensors"),
            &cfg.codec,
            &dev,
            kernels.clone(),
        )?;

        Ok(Self {
            cfg,
            lang: lang_norm,
            voice: resolved_voice,
            style: style.map(|s| s.to_string()),
            pace: pace.map(|s| s.to_string()),
            seed,
            quiet,
            front,
            dev,
            dtype,
            kernels,
            talker,
            predictor,
            text_emb,
            codec_emb,
            fc1,
            fc2,
            codec_head,
            pred_emb,
            pred_head,
            pred_proj,
            pad_embed,
            decoder,
        })
    }

    pub fn active_lang(&self) -> &str {
        &self.lang
    }

    pub fn active_voice(&self) -> &str {
        &self.voice.name
    }

    fn text_embed(&self, ids: &Tensor) -> Result<Tensor> {
        let h = self.fc1.forward(&self.text_emb.forward(ids)?)?.silu()?;
        self.fc2.forward(&h)
    }

    fn proj(&self, x: &Tensor) -> Result<Tensor> {
        match &self.pred_proj {
            Some(p) => p.forward(x),
            None => Ok(x.clone()),
        }
    }

    /// Run all 15 residual code steps completely on Metal GPU (zero CPU↔GPU sync stalls inside
    /// the residual loop!), writing sampled codes directly into `res_buf[frame * 15 ..]`.
    #[allow(clippy::too_many_arguments)]
    fn run_residuals_gpu(
        &self,
        h_last: &Tensor,
        c0: usize,
        seed: u32,
        frame: usize,
        pred_kv: &[(Tensor, Tensor)],
        res_buf: &Tensor,
    ) -> Result<Tensor> {
        let g_total = self.cfg.num_code_groups;
        let n_res = g_total - 1;
        let p_vocab = self.cfg.predictor.vocab;
        let inv_t = 1.0f32 / self.cfg.sampling.sub_temperature;
        let top_k = self.cfg.sampling.sub_top_k;

        // Upload all 15 × 2048 deterministic Gumbel draws in ONE single transfer per frame.
        let noise_vec = gumbel_noise_groups(seed, frame as u32, 1, n_res, p_vocab);
        let noise_all = Tensor::from_vec(noise_vec, (n_res, p_vocab), &self.dev)?;

        let c0_emb = self.codec_emb.forward_one(c0)?; // [1, 2048]
        let x0 = self.proj(&Tensor::cat(&[h_last, &c0_emb], 0)?)?; // [2, 1024]
        let out0 = self.predictor.forward(x0, 0, pred_kv, Some(&self.kernels))?;
        let mut h = rms_norm(&out0.narrow(0, 1, 1)?, &self.predictor.norm, self.predictor.eps)?;

        let mut emb_sum = c0_emb;
        let topk_op = TopkGumbelF32Op {
            pipeline: self.kernels.topk_gumbel_f32.clone(),
            top_k,
            inv_t,
        };

        for g in 1..g_total {
            let lg_raw = self.pred_head[g - 1].forward(&h)?.squeeze(0)?;
            let lg = if self.dtype == DType::F32 {
                lg_raw
            } else {
                lg_raw.to_dtype(DType::F32)?
            }; // [2048] F32 on Metal
            let noise_g = noise_all.i(g - 1)?; // [2048] F32 contiguous row
            let slot = frame * n_res + (g - 1);
            let cg_slot = res_buf.narrow(0, slot, 1)?;
            cg_slot.inplace_op3(&lg, &noise_g, &topk_op)?;

            let cg_emb = self.pred_emb[g - 1].forward(&cg_slot)?;
            emb_sum = (emb_sum + &cg_emb)?;

            if g + 1 == g_total {
                break;
            }
            let x_next = self.proj(&cg_emb)?;
            let out_g = self
                .predictor
                .forward(x_next, g + 1, pred_kv, Some(&self.kernels))?;
            h = rms_norm(&out_g, &self.predictor.norm, self.predictor.eps)?;
        }
        Ok(emb_sum)
    }

    fn generate_codes(
        &self,
        prompt: &LibraPrompt,
        seed: u32,
        max_frames: usize,
    ) -> Result<(Vec<Vec<i64>>, f64, f64)> {
        let p_len = prompt.text_ids.len();
        let max_seq = p_len + max_frames + 1;
        ensure!(
            max_seq <= self.talker.cos_table.dim(0)?,
            "Prompt + max_frames ({max_seq}) exceeds talker RoPE table"
        );
        let talker_kv = self.talker.alloc_kv(max_seq, self.dtype, &self.dev)?;
        let pred_kv = self
            .predictor
            .alloc_kv(self.cfg.num_code_groups + 2, self.dtype, &self.dev)?;

        let mut talker_s = 0.0f64;
        let mut pred_s = 0.0f64;
        let t0 = Instant::now();

        let ti_vec: Vec<u32> = prompt.text_ids.iter().map(|&v| v.max(0) as u32).collect();
        let ci_vec: Vec<u32> = prompt.codec_ids.iter().map(|&v| v.max(0) as u32).collect();
        let ti = Tensor::from_vec(ti_vec, (p_len,), &self.dev)?;
        let ci = Tensor::from_vec(ci_vec, (p_len,), &self.dev)?;
        let cm = Tensor::from_vec(prompt.codec_mask.clone(), (p_len, 1), &self.dev)?
            .to_dtype(self.dtype)?;

        let x_pre = (self.text_embed(&ti)?
            + self.codec_emb.forward(&ci)?.broadcast_mul(&cm)?)?;
        let pre_out = self.talker.forward(x_pre, 0, &talker_kv, Some(&self.kernels))?;
        let mut h_last = rms_norm(
            &pre_out.narrow(0, p_len - 1, 1)?,
            &self.talker.norm,
            self.talker.eps,
        )?;
        talker_s += t0.elapsed().as_secs_f64();

        let eos = self.cfg.codec_ids.eos as usize;
        let suppressed = self.cfg.suppressed_code0;
        let vocab_sz = self.cfg.talker.vocab;
        let n_res = self.cfg.num_code_groups - 1;
        let mut seen = vec![false; vocab_sz];
        let mut sample_buf = Vec::with_capacity(vocab_sz);
        let mut scratch = Vec::with_capacity(vocab_sz);
        let mut c0_list: Vec<i64> = Vec::with_capacity(max_frames.min(256));
        let res_buf = Tensor::zeros((max_frames * n_res,), DType::U32, &self.dev)?;

        for f in 0..max_frames {
            let ts = Instant::now();
            let lg_raw = self.codec_head.forward(&h_last)?.squeeze(0)?;
            let lg = if self.dtype == DType::F32 {
                lg_raw.to_vec1::<f32>()?
            } else {
                lg_raw.to_dtype(DType::F32)?.to_vec1::<f32>()?
            };
            let c0 = sample_first_code(
                &lg,
                &seen,
                f,
                &self.cfg.sampling,
                eos,
                suppressed,
                seed,
                &mut sample_buf,
                &mut scratch,
            );
            talker_s += ts.elapsed().as_secs_f64();
            if c0 == eos {
                break;
            }
            if c0 < seen.len() {
                seen[c0] = true;
            }

            let tp = Instant::now();
            let emb_sum = self.run_residuals_gpu(&h_last, c0, seed, f, &pred_kv, &res_buf)?;
            c0_list.push(c0 as i64);
            pred_s += tp.elapsed().as_secs_f64();

            if f + 1 < max_frames {
                let tt = Instant::now();
                let x_step = (emb_sum + &self.pad_embed)?;
                let out_step = self
                    .talker
                    .forward(x_step, p_len + f, &talker_kv, Some(&self.kernels))?;
                h_last = rms_norm(&out_step, &self.talker.norm, self.talker.eps)?;
                talker_s += tt.elapsed().as_secs_f64();
            }
        }

        let mut frames = Vec::with_capacity(c0_list.len());
        if !c0_list.is_empty() {
            let all_res = res_buf
                .narrow(0, 0, c0_list.len() * n_res)?
                .to_vec1::<u32>()?;
            for (c0, res_chunk) in c0_list.into_iter().zip(all_res.chunks_exact(n_res)) {
                let mut fr = Vec::with_capacity(self.cfg.num_code_groups);
                fr.push(c0);
                for &cg in res_chunk {
                    fr.push(cg as i64);
                }
                frames.push(fr);
            }
        }
        Ok((frames, talker_s, pred_s))
    }

    pub fn synthesize(&mut self, text: &str) -> Result<Vec<f32>> {
        let runs: Vec<(String, String)> = if self.lang == "auto" {
            language_runs(text)
        } else {
            vec![(self.lang.clone(), text.to_string())]
        };
        let instruction = self
            .cfg
            .style_text(self.style.as_deref(), self.pace.as_deref())?;
        let style_ids = instruction.as_deref().map(|s| self.front.encode_style(s));

        let mut utts: Vec<(String, String)> = Vec::new();
        for (lg, t) in runs {
            for u in self
                .front
                .prepare_utterances(&self.cfg, &t, &lg, self.quiet)?
            {
                utts.push((lg.clone(), u));
            }
        }
        if utts.is_empty() {
            return Ok(Vec::new());
        }

        let gap_samples = (UTTERANCE_GAP_SECS * self.cfg.sample_rate as f64) as usize;
        let profile = std::env::var("TINY_VOICEBOX_PROFILE")
            .ok()
            .and_then(|s| s.parse::<u8>().ok())
            .unwrap_or(0)
            >= 1;
        let mut out: Vec<f32> = Vec::new();
        for (i, (lg, u)) in utts.iter().enumerate() {
            let ids = self.front.encode_utterance(u, lg);
            let lang_cfg = self.cfg.language(lg)?;
            let prompt = build_prompt(
                &self.cfg,
                &ids,
                self.voice.id,
                lang_cfg.id,
                style_ids.as_deref(),
            )?;

            let est = (u.chars().count() as f64) / lang_cfg.chars_per_second * self.cfg.frame_rate;
            let cap = self.cfg.max_frames.min(((est * 2.5) as usize) + 75);
            let utt_seed = ((self.seed as u64)
                .wrapping_mul(1_000_003)
                .wrapping_add(7919 * (i as u64))
                & 0x7FFF_FFFF) as u32;

            let (codes, talker_s, pred_s) = self.generate_codes(&prompt, utt_seed, cap)?;
            let t_dec = Instant::now();
            let wav = self.decoder.decode(&codes)?;
            let dec_s = t_dec.elapsed().as_secs_f64();
            if profile {
                eprintln!(
                    "  [metal profile utt {}] {} frames | talker {:.3}s | predictor {:.3}s | decoder {:.3}s",
                    i + 1,
                    codes.len(),
                    talker_s,
                    pred_s,
                    dec_s
                );
            }

            let trimmed = end_run_on(wav, est, self.cfg.sample_rate, self.cfg.frame_rate);
            out.extend_from_slice(&trimmed);
            if i + 1 < utts.len() && gap_samples > 0 {
                out.resize(out.len() + gap_samples, 0.0);
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::libra::{sample_residual_code, LibraSampling};

    #[test]
    fn gpu_topk_gumbel_matches_cpu_exact() -> Result<()> {
        let Ok(Ok(dev)) = std::panic::catch_unwind(|| Device::new_metal(0)) else {
            return Ok(());
        };
        let kernels = FusedKernels::compile(&dev)?;
        let sampling = LibraSampling {
            temperature: 0.5,
            top_k: 50,
            repetition_penalty: 1.05,
            min_new_frames: 2,
            sub_temperature: 0.5,
            sub_top_k: 50,
        };
        let mut buf = Vec::new();
        let mut scratch = Vec::new();

        for trial in 0u32..25 {
            // Deterministic pseudo-random logits across [0..2048)
            let logits: Vec<f32> = (0usize..2048)
                .map(|i| {
                    let x = (i as u32)
                        .wrapping_mul(2654435761)
                        .wrapping_add(trial.wrapping_mul(1013904223));
                    let f = ((x >> 8) as f32) / ((1u32 << 24) as f32);
                    (f - 0.5) * 20.0
                })
                .collect();
            let cpu_pick = sample_residual_code(
                &logits,
                &sampling,
                trial * 7,
                trial as usize,
                (trial as usize % 15) + 1,
                &mut buf,
                &mut scratch,
            );
            let noise_vec = gumbel_noise_groups(
                trial * 7,
                trial,
                (trial % 15) + 1,
                1,
                2048,
            );
            let lg_t = Tensor::from_vec(logits, (2048,), &dev)?;
            let n_t = Tensor::from_vec(noise_vec, (2048,), &dev)?;
            let gpu_pick = gpu_topk_gumbel_sample(&lg_t, &n_t, 50, 2.0, &kernels)?
                .to_vec1::<u32>()?[0] as usize;
            assert_eq!(gpu_pick, cpu_pick, "mismatch on trial {trial}");
            let slot_buf = Tensor::zeros((3,), DType::U32, &dev)?;
            let slot = slot_buf.narrow(0, 1, 1)?;
            slot.inplace_op3(
                &lg_t,
                &n_t,
                &TopkGumbelF32Op {
                    pipeline: kernels.topk_gumbel_f32.clone(),
                    top_k: 50,
                    inv_t: 2.0,
                },
            )?;
            let ip_pick = slot_buf.to_vec1::<u32>()?[1] as usize;
            assert_eq!(ip_pick, cpu_pick, "inplace mismatch on trial {trial}");
        }
        Ok(())
    }

    #[test]
    fn q8_gguf_roundtrip_matmul_and_embedding() -> Result<()> {
        let mut w_data = Vec::with_capacity(64 * 128);
        for i in 0..(64 * 128) {
            let v = (((i * 37 + 13) % 200) as f32 - 100.0) / 100.0;
            w_data.push(v);
        }
        let w_cpu = Tensor::from_vec(w_data, (64, 128), &Device::Cpu)?;
        let qt = quantize_matrix_q8(&w_cpu)?;
        let norm_cpu = Tensor::from_vec(vec![1.25f32; 64], (64,), &Device::Cpu)?;
        let qt_norm = quantize_tensor_f32(&norm_cpu)?;

        let mut buf = std::io::Cursor::new(Vec::<u8>::new());
        let v = gguf_file::Value::String("Q8_0".to_string());
        gguf_file::write(&mut buf, &[("test.quant", &v)], &[("w", &qt), ("norm", &qt_norm)])?;
        buf.set_position(0);

        let dev = std::panic::catch_unwind(|| Device::new_metal(0))
            .ok()
            .and_then(|r| r.ok())
            .unwrap_or(Device::Cpu);

        let content = gguf_file::Content::read(&mut buf)?;
        let loaded_w = QMatMul::from_qtensor(content.tensor(&mut buf, "w", &dev)?)?;
        let loaded_norm = content
            .tensor(&mut buf, "norm", &Device::Cpu)?
            .dequantize(&dev)?;

        // Check matmul (M=1 GEMV + M=3 GEMM) against exact F32 reference
        for m in [1usize, 3usize] {
            let x_data: Vec<f32> = (0..(m * 128))
                .map(|i| (((i * 53 + 7) % 100) as f32 - 50.0) / 50.0)
                .collect();
            let x = Tensor::from_vec(x_data, (m, 128), &dev)?;
            let y_q8 = loaded_w.forward(&x)?.to_vec2::<f32>()?;
            let w_ref = w_cpu.to_device(&dev)?.t()?.contiguous()?;
            let y_ref = x.matmul(&w_ref)?.to_vec2::<f32>()?;
            let mut max_err = 0.0f32;
            let mut sum_sq = 0.0f64;
            let mut count = 0usize;
            for (r1, r2) in y_q8.iter().zip(y_ref.iter()) {
                for (&a, &b) in r1.iter().zip(r2.iter()) {
                    let err = (a - b).abs();
                    max_err = max_err.max(err);
                    sum_sq += (err as f64) * (err as f64);
                    count += 1;
                }
            }
            let rmse = (sum_sq / count as f64).sqrt();
            assert!(
                max_err < 0.15 && rmse < 0.03,
                "Q8_0 matmul (M={m}, dev={dev:?}) error too large: max={max_err}, rmse={rmse}"
            );
        }

        // Check quantized embedding lookup
        let ids = Tensor::from_vec(vec![0u32, 17, 63], (3,), &dev)?;
        let e_q8 = loaded_w.embedding(&ids)?.to_vec2::<f32>()?;
        let e_ref = w_cpu.to_device(&dev)?.index_select(&ids, 0)?.to_vec2::<f32>()?;
        let mut max_emb_err = 0.0f32;
        for (r1, r2) in e_q8.iter().zip(e_ref.iter()) {
            for (&a, &b) in r1.iter().zip(r2.iter()) {
                max_emb_err = max_emb_err.max((a - b).abs());
            }
        }
        assert!(
            max_emb_err < 0.02,
            "Q8_0 embedding max abs error too large: {max_emb_err}"
        );

        let norm_v = loaded_norm.to_vec1::<f32>()?;
        assert!((norm_v[0] - 1.25).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn fused_metal_kernels_match_reference() -> Result<()> {
        let Ok(Ok(dev)) = std::panic::catch_unwind(|| Device::new_metal(0)) else {
            return Ok(());
        };
        let kernels = FusedKernels::compile(&dev)?;
        let (t, c) = (37usize, 96usize);
        let x_v: Vec<f32> = (0..(t * c)).map(|i| (((i * 29 + 5) % 100) as f32 - 50.0) / 25.0).collect();
        let a_v: Vec<f32> = (0..c).map(|i| 0.3 + (i as f32) * 0.02).collect();
        let ib_v: Vec<f32> = (0..c).map(|i| 1.0 / (0.5 + (i as f32) * 0.01)).collect();
        let b_v: Vec<f32> = (0..c).map(|i| ((i as f32) - 48.0) * 0.01).collect();
        let res_v: Vec<f32> = (0..(t * c)).map(|i| (((i * 17 + 3) % 80) as f32 - 40.0) / 40.0).collect();

        let x = Tensor::from_vec(x_v, (t, c), &dev)?.to_dtype(DType::F16)?;
        let a = Tensor::from_vec(a_v, (c,), &dev)?;
        let ib = Tensor::from_vec(ib_v, (c,), &dev)?;
        let b = Tensor::from_vec(b_v, (c,), &dev)?.to_dtype(DType::F16)?;
        let res = Tensor::from_vec(res_v, (t, c), &dev)?.to_dtype(DType::F16)?;

        // 1. Snake F16
        let sn = SnakeParams { a: a.clone(), ib: ib.clone() };
        let y_fused = sn.forward(&x, Some(&kernels))?.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let y_ref = sn.forward(&x, None)?.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        for (&u, &v) in y_fused.iter().zip(y_ref.iter()) {
            assert!((u - v).abs() < 2e-3, "snake_f16 mismatch: {u} vs {v}");
        }

        // 2. AddBias + AddBiasRes F16
        let ab_fused = x
            .apply_op2_no_bwd(&b, &AddBiasF16Op { pipeline: kernels.add_bias_f16.clone() })?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let ab_ref = x.broadcast_add(&b)?.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        for (&u, &v) in ab_fused.iter().zip(ab_ref.iter()) {
            assert!((u - v).abs() < 2e-3, "add_bias_f16 mismatch: {u} vs {v}");
        }

        let abr_fused = x
            .apply_op3_no_bwd(&b, &res, &AddBiasResF16Op { pipeline: kernels.add_bias_res_f16.clone() })?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let abr_ref = (x.broadcast_add(&b)? + &res)?.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        for (&u, &v) in abr_fused.iter().zip(abr_ref.iter()) {
            assert!((u - v).abs() < 2e-3, "add_bias_res_f16 mismatch: {u} vs {v}");
        }

        // 3. CausalConv im2col_k7_f16 + single GEMM
        let dil = 3usize;
        let span = 6 * dil;
        let w_v: Vec<f32> = (0..(7 * c * c)).map(|i| (((i * 19 + 1) % 60) as f32 - 30.0) / 300.0).collect();
        let w_kio = Tensor::from_vec(w_v, (7, c, c), &dev)?.to_dtype(DType::F16)?;
        let mut map = HashMap::new();
        map.insert("c.w".to_string(), w_kio);
        map.insert("c.b".to_string(), b);
        let conv = CausalConv::load(&map, "c")?;
        let mut h1 = Tensor::zeros((span, c), DType::F16, &dev)?;
        let mut h2 = Tensor::zeros((span, c), DType::F16, &dev)?;
        let c_fused = conv.forward(&x, &mut h1, dil, Some(&kernels))?.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let c_ref = conv.forward(&x, &mut h2, dil, None)?.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        for (&u, &v) in c_fused.iter().zip(c_ref.iter()) {
            assert!((u - v).abs() < 1e-2, "causal_conv fused mismatch: {u} vs {v}");
        }

        // 4. SiluMul F32
        let g_v: Vec<f32> = (0..(2 * 128)).map(|i| (((i * 31 + 7) % 100) as f32 - 50.0) / 20.0).collect();
        let u_v: Vec<f32> = (0..(2 * 128)).map(|i| (((i * 41 + 3) % 100) as f32 - 50.0) / 20.0).collect();
        let g = Tensor::from_vec(g_v, (2, 128), &dev)?;
        let u = Tensor::from_vec(u_v, (2, 128), &dev)?;
        let sm_fused = g
            .apply_op2_no_bwd(
                &u,
                &SiluMulF32Op {
                    pipeline: kernels.silu_mul_f32.clone(),
                },
            )?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let sm_ref = (g.silu()? * u)?.flatten_all()?.to_vec1::<f32>()?;
        for (&a, &b) in sm_fused.iter().zip(sm_ref.iter()) {
            assert!((a - b).abs() < 1e-5, "silu_mul_f32 mismatch: {a} vs {b}");
        }

        // 5. RmsNormRope128 F32
        let q_v: Vec<f32> = (0..(8 * 128)).map(|i| (((i * 23 + 9) % 100) as f32 - 50.0) / 25.0).collect();
        let nw_v: Vec<f32> = (0..128).map(|i| 0.5 + (i as f32) * 0.01).collect();
        let cos_v: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.13).cos()).collect();
        let sin_v: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.13).sin()).collect();
        let mut cs_v = cos_v.clone();
        cs_v.extend_from_slice(&sin_v);
        let q_lin = Tensor::from_vec(q_v, (1, 8 * 128), &dev)?;
        let nw = Tensor::from_vec(nw_v, (128,), &dev)?;
        let cs = Tensor::from_vec(cs_v, (1, 128), &dev)?;
        let cos_t = Tensor::from_vec(cos_v, (1, 64), &dev)?;
        let sin_t = Tensor::from_vec(sin_v, (1, 64), &dev)?;
        let rr_fused = q_lin
            .apply_op3_no_bwd(
                &nw,
                &cs,
                &RmsNormRope128F32Op {
                    pipeline: kernels.rmsnorm_rope_128_f32.clone(),
                    n_heads: 8,
                    eps: 1e-6,
                },
            )?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let rr_ref = rope(
            &rms_norm(&q_lin.reshape((1, 8, 1, 128))?, &nw, 1e-6)?,
            &cos_t,
            &sin_t,
        )?
        .flatten_all()?
        .to_vec1::<f32>()?;
        for (&a, &b) in rr_fused.iter().zip(rr_ref.iter()) {
            assert!((a - b).abs() < 1e-5, "rmsnorm_rope_128_f32 mismatch: {a} vs {b}");
        }
        Ok(())
    }
}
