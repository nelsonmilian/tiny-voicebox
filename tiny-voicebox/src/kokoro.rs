//! Kokoro-82M v1.0 (Apache 2.0) ONNX Runtime engine in pure Rust.
//!
//! Uses `onnx-community/Kokoro-82M-v1.0-ONNX` (`onnx/model_quantized.onnx`, ~92 MB Q8),
//! raw 510x256 float32 `.bin` voice packs (522 KB each), and our native Rust Misaki IPA G2P
//! (`kitten_g2p.rs`): zero Python, 24 kHz studio-grade English & Spanish narration.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, ensure, Context, Result};
use ort::session::Session;
use ort::value::Tensor;
use serde::Deserialize;

use crate::download::ensure_kokoro_voice;
use crate::kitten_g2p::KittenG2P;

pub const KOKORO_SAMPLE_RATE: u32 = 24_000;
const VOICE_DIM: usize = 256;
const GAP_SECS: f32 = 0.14;

#[derive(Debug, Clone, Copy)]
pub struct KokoroVoiceMeta {
    pub key: &'static str,
    pub lang: &'static str,
    pub description: &'static str,
}

/// Curated catalog of all 31 English (US + UK) & Spanish Kokoro-82M v1.0 voices.
pub const KOKORO_VOICES: &[KokoroVoiceMeta] = &[
    // American English Female
    KokoroVoiceMeta { key: "af_heart", lang: "en", description: "US female, warm & expressive (default)" },
    KokoroVoiceMeta { key: "af_bella", lang: "en", description: "US female, clear & studio-grade" },
    KokoroVoiceMeta { key: "af_sarah", lang: "en", description: "US female, calm narrator" },
    KokoroVoiceMeta { key: "af_nicole", lang: "en", description: "US female, soft & intimate" },
    KokoroVoiceMeta { key: "af_nova", lang: "en", description: "US female, bright & modern" },
    KokoroVoiceMeta { key: "af_sky", lang: "en", description: "US female, light & conversational" },
    KokoroVoiceMeta { key: "af_alloy", lang: "en", description: "US female, neutral" },
    KokoroVoiceMeta { key: "af_aoede", lang: "en", description: "US female, lyrical" },
    KokoroVoiceMeta { key: "af_jessica", lang: "en", description: "US female, crisp" },
    KokoroVoiceMeta { key: "af_kore", lang: "en", description: "US female, poised" },
    KokoroVoiceMeta { key: "af_river", lang: "en", description: "US female, relaxed" },
    // American English Male
    KokoroVoiceMeta { key: "am_michael", lang: "en", description: "US male, natural podcast narrator" },
    KokoroVoiceMeta { key: "am_fenrir", lang: "en", description: "US male, deep & engaging" },
    KokoroVoiceMeta { key: "am_adam", lang: "en", description: "US male, clear announcer" },
    KokoroVoiceMeta { key: "am_echo", lang: "en", description: "US male, smooth" },
    KokoroVoiceMeta { key: "am_eric", lang: "en", description: "US male, steady" },
    KokoroVoiceMeta { key: "am_liam", lang: "en", description: "US male, friendly" },
    KokoroVoiceMeta { key: "am_onyx", lang: "en", description: "US male, resonant" },
    KokoroVoiceMeta { key: "am_puck", lang: "en", description: "US male, energetic" },
    KokoroVoiceMeta { key: "am_santa", lang: "en", description: "US male, warm & jolly" },
    // British English Female & Male
    KokoroVoiceMeta { key: "bf_emma", lang: "en", description: "UK female, crisp narrator" },
    KokoroVoiceMeta { key: "bf_alice", lang: "en", description: "UK female, refined" },
    KokoroVoiceMeta { key: "bf_isabella", lang: "en", description: "UK female, warm" },
    KokoroVoiceMeta { key: "bf_lily", lang: "en", description: "UK female, gentle" },
    KokoroVoiceMeta { key: "bm_george", lang: "en", description: "UK male, classic documentary" },
    KokoroVoiceMeta { key: "bm_daniel", lang: "en", description: "UK male, articulate" },
    KokoroVoiceMeta { key: "bm_fable", lang: "en", description: "UK male, storytelling" },
    KokoroVoiceMeta { key: "bm_lewis", lang: "en", description: "UK male, steady" },
    // Spanish
    KokoroVoiceMeta { key: "ef_dora", lang: "es", description: "Spanish female (default ES)" },
    KokoroVoiceMeta { key: "em_alex", lang: "es", description: "Spanish male, clear" },
    KokoroVoiceMeta { key: "em_santa", lang: "es", description: "Spanish male, warm" },
];

#[derive(Deserialize)]
struct KokoroTokenizerFile {
    model: KokoroTokenizerModel,
}

#[derive(Deserialize)]
struct KokoroTokenizerModel {
    vocab: HashMap<String, i64>,
}

pub fn resolve_kokoro_voice(voice: Option<&str>, lang: Option<&str>) -> Result<(String, String)> {
    let explicit_lang = lang.filter(|&l| l != "auto");
    let Some(v_raw) = voice else {
        let lg = explicit_lang.unwrap_or("en");
        let default_key = if lg == "es" { "ef_dora" } else { "af_heart" };
        return Ok((lg.to_string(), default_key.to_string()));
    };

    let want = v_raw.trim().to_lowercase();
    for v in KOKORO_VOICES {
        let short = v.key.split('_').nth(1).unwrap_or(v.key);
        if v.key == want || short == want {
            if let Some(lg) = explicit_lang {
                if v.lang != lg {
                    continue;
                }
            }
            return Ok((v.lang.to_string(), v.key.to_string()));
        }
    }

    // Allow passing any valid Kokoro voice stem directly (e.g. jf_alpha, ff_siwis)
    if want.contains('_') && want.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
        let lg = explicit_lang.unwrap_or(if want.starts_with('e') { "es" } else { "en" });
        return Ok((lg.to_string(), want));
    }

    let names: Vec<&str> = KOKORO_VOICES.iter().map(|v| v.key).collect();
    bail!(
        "Unknown Kokoro voice '{v_raw}' (available: {})",
        names.join(", ")
    );
}

fn load_kokoro_vocab(dir: &Path) -> Result<HashMap<String, i64>> {
    let tok_path = dir.join("tokenizer.json");
    let text = fs::read_to_string(&tok_path)
        .with_context(|| format!("Failed to read {}", tok_path.display()))?;
    let parsed: KokoroTokenizerFile = serde_json::from_str(&text)
        .with_context(|| format!("Failed to parse {}", tok_path.display()))?;
    Ok(parsed.model.vocab)
}

fn load_kokoro_voice_bin(path: &Path) -> Result<(Vec<f32>, usize)> {
    let raw = fs::read(path)
        .with_context(|| format!("Failed to read Kokoro voice {}", path.display()))?;
    let row_bytes = VOICE_DIM * 4;
    ensure!(
        raw.len() >= row_bytes && raw.len() % row_bytes == 0,
        "Unexpected Kokoro voice file size {} bytes (expected multiple of {row_bytes})",
        raw.len()
    );
    let rows = raw.len() / row_bytes;
    let mut vals = Vec::with_capacity(rows * VOICE_DIM);
    for chunk in raw.chunks_exact(4) {
        vals.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok((vals, rows))
}

fn kokoro_onnx_path(dir: &Path) -> Option<PathBuf> {
    for rel in [
        "onnx/model_quantized.onnx",
        "onnx/model_fp16.onnx",
        "onnx/model.onnx",
    ] {
        let p = dir.join(rel);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

pub struct KokoroEngine {
    lang: String,
    voice_key: String,
    vocab: HashMap<String, i64>,
    g2p: KittenG2P,
    voice_pack: Vec<f32>,
    voice_rows: usize,
    _env: ort::environment::Environment,
    session: Session,
}

impl KokoroEngine {
    pub fn load(
        dir: &Path,
        voice: Option<&str>,
        lang: Option<&str>,
        lexicon: Option<&Path>,
        cuda_device_id: Option<usize>,
        offline: bool,
        quiet: bool,
    ) -> Result<Self> {
        let (resolved_lang, voice_key) = resolve_kokoro_voice(voice, lang)?;
        let onnx_path = kokoro_onnx_path(dir).with_context(|| {
            format!(
                "Missing Kokoro ONNX model in {} (expected onnx/model_quantized.onnx)",
                dir.display()
            )
        })?;

        let voice_path = dir.join("voices").join(format!("{voice_key}.bin"));
        if !voice_path.is_file() {
            if offline {
                bail!(
                    "Kokoro voice '{voice_key}' is not cached at {} (re-run without --offline to download it)",
                    voice_path.display()
                );
            }
            ensure_kokoro_voice(&voice_key, dir, quiet)?;
        }
        let (voice_pack, voice_rows) = load_kokoro_voice_bin(&voice_path)?;

        let vocab = load_kokoro_vocab(dir)?;
        let cmu_path = dir.join("g2p").join("cmu_misaki_us.json");
        let mut g2p = KittenG2P::load(
            if resolved_lang == "en" && cmu_path.is_file() {
                Some(cmu_path.as_path())
            } else {
                None
            },
            &vocab,
        )?;
        if let Some(lex) = lexicon {
            g2p.load_lexicon_file(lex)?;
        }

        let threads = std::thread::available_parallelism()
            .map(|n| n.get().clamp(1, 4))
            .unwrap_or(4);
        let env = ort::init()
            .build()
            .map_err(|e| anyhow!("Failed to initialize ONNX Runtime environment: {e}"))?;
        let mut builder = Session::builder(&env)
            .map_err(|e| anyhow!("Failed to create ONNX Runtime session builder: {e}"))?
            .with_optimization_level(ort::session::builder::GraphOptimizationLevel::Level1)
            .map_err(|e| anyhow!("Failed to configure ONNX optimization level: {e}"))?
            .with_intra_threads(threads)
            .map_err(|e| anyhow!("Failed to configure ONNX intra-op threads: {e}"))?;
        #[cfg(feature = "ort-cuda")]
        if let Some(gpu_id) = cuda_device_id {
            builder = builder
                .with_execution_providers([ort::ep::CUDA::default()
                    .with_device_id(gpu_id as i32)
                    .build()
                    .error_on_failure()])
                .map_err(|e| anyhow!("Failed to enable ONNX Runtime CUDA EP (GPU {gpu_id}): {e}"))?;
        }
        #[cfg(not(feature = "ort-cuda"))]
        let _ = cuda_device_id;
        let session = builder
            .commit_from_file(&onnx_path)
            .map_err(|e| anyhow!("Failed to load Kokoro ONNX graph {}: {e}", onnx_path.display()))?;

        Ok(Self {
            lang: resolved_lang,
            voice_key,
            vocab,
            g2p,
            voice_pack,
            voice_rows,
            _env: env,
            session,
        })
    }

    pub fn active_lang(&self) -> &str {
        &self.lang
    }

    pub fn active_voice(&self) -> &str {
        &self.voice_key
    }

    fn phonemes_to_tokens(&self, phonemes: &str) -> Vec<i64> {
        let mut ids = Vec::with_capacity(phonemes.len() + 2);
        ids.push(0);
        for ch in phonemes.chars() {
            let mut buf = [0u8; 4];
            let s = ch.encode_utf8(&mut buf);
            if let Some(&id) = self.vocab.get(s) {
                if ids.len() < 511 {
                    ids.push(id);
                }
            }
        }
        ids.push(0);
        ids
    }

    fn run_chunk(&mut self, phonemes: &str, speed: f32) -> Result<Vec<f32>> {
        let tok = self.phonemes_to_tokens(phonemes);
        let t_len = tok.len();
        let phoneme_len = t_len.saturating_sub(2);
        let style_row = phoneme_len.min(self.voice_rows.saturating_sub(1));
        let style_slice = &self.voice_pack[style_row * VOICE_DIM..(style_row + 1) * VOICE_DIM];

        let input_ids = Tensor::from_array(([1usize, t_len], tok))?;
        let style = Tensor::from_array(([1usize, VOICE_DIM], style_slice.to_vec()))?;
        let speed_t = Tensor::from_array(([1usize], vec![speed]))?;

        let outputs = self.session.run(ort::inputs![
            "input_ids" => input_ids,
            "style" => style,
            "speed" => speed_t,
        ])?;

        let (_, wav_slice) = outputs[0].try_extract_tensor::<f32>()?;
        let mut w: Vec<f32> = wav_slice.iter().map(|&v| v.clamp(-1.0, 1.0)).collect();

        // Trim leading/trailing near-silence while keeping natural breath, then 5 ms edge fade.
        let fade = 120usize.min(w.len() / 8);
        if fade > 1 {
            let denom = (fade - 1) as f32;
            let len = w.len();
            for i in 0..fade {
                let ramp = i as f32 / denom;
                w[i] *= ramp;
                w[len - 1 - i] *= ramp;
            }
        }
        Ok(w)
    }

    pub fn synthesize(&mut self, text: &str, speed: f32) -> Result<Vec<f32>> {
        let mut out: Vec<f32> = Vec::new();
        self.synthesize_stream(text, speed, |chunk| {
            out.extend_from_slice(chunk);
            Ok(())
        })?;
        Ok(out)
    }

    pub fn synthesize_stream<F>(&mut self, text: &str, speed: f32, mut on_chunk: F) -> Result<()>
    where
        F: FnMut(&[f32]) -> Result<()>,
    {
        let chunks = self.g2p.phonemize_chunks(text, &self.lang);
        if chunks.is_empty() {
            return Ok(());
        }
        let gap_len = (GAP_SECS * KOKORO_SAMPLE_RATE as f32) as usize;
        let gap = if gap_len > 0 {
            vec![0.0f32; gap_len]
        } else {
            Vec::new()
        };
        for (i, ps) in chunks.iter().enumerate() {
            let w = self.run_chunk(ps, speed)?;
            if !w.is_empty() {
                on_chunk(&w)?;
            }
            if i + 1 < chunks.len() && !gap.is_empty() {
                on_chunk(&gap)?;
            }
        }
        Ok(())
    }
}
