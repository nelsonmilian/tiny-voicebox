//! Ultra-lightweight Kitten-TTS 2 (Nano 17M & Pico 7.2M) ONNX Runtime engine in pure Rust.
//!
//! Uses Apache 2.0 `KittenML/kitten-tts-2-{nano,pico}` INT4 ONNX graphs (4.0–8.8 MB/lang),
//! uncompressed `.npz` voice style packs, and native Rust EN+ES G2P (`kitten_g2p.rs`):
//! ~45–75 MB peak RSS, <0.15s load, 6–10x faster than real-time on CPU.

use std::collections::BTreeMap;
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, ensure, Context, Result};
use ort::session::Session;
use ort::value::Tensor;
use serde::Deserialize;

use crate::kitten_g2p::KittenG2P;

const END_TOKEN: i64 = 10;
const GAP_SECS: f32 = 0.15;

#[derive(Debug, Clone, Deserialize)]
pub struct KittenVoiceEntry {
    pub key: String,
    pub name: String,
    pub description: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct KittenLangFiles {
    pub model_file: String,
    #[serde(default)]
    pub model_files: HashMap<String, String>,
    pub voices: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct KittenConfig {
    pub name: String,
    pub sample_rate: u32,
    pub vocab: String,
    pub g2p_dir: String,
    pub default_language: String,
    pub languages: BTreeMap<String, KittenLangFiles>,
    pub voices: BTreeMap<String, Vec<KittenVoiceEntry>>,
}

impl KittenConfig {
    pub fn load(dir: &Path) -> Result<Self> {
        let p = dir.join("config.json");
        let text = fs::read_to_string(&p)
            .with_context(|| format!("Failed to read {}", p.display()))?;
        serde_json::from_str(&text).with_context(|| format!("Failed to parse {}", p.display()))
    }

    /// Languages whose ONNX file actually exists in `dir` (typically `en` and `es`).
    pub fn available_languages(&self, dir: &Path) -> Vec<String> {
        self.languages
            .iter()
            .filter(|(_, lf)| self.onnx_path(dir, lf).is_some())
            .map(|(k, _)| k.clone())
            .collect()
    }

    pub fn onnx_path(&self, dir: &Path, lf: &KittenLangFiles) -> Option<PathBuf> {
        // Prefer int8 (higher fidelity, e.g. mini 82M) if present, else int4 (nano/pico)
        for pref in ["int8", "int4"] {
            if let Some(fname) = lf.model_files.get(pref) {
                let cand = dir.join(fname);
                if cand.is_file() {
                    return Some(cand);
                }
            }
        }
        let cand = dir.join(&lf.model_file);
        if cand.is_file() {
            Some(cand)
        } else {
            None
        }
    }

    /// Resolve `(language, voice_key)` matching Kitten's case-insensitive lookup rules.
    pub fn resolve_voice(
        &self,
        dir: &Path,
        voice: Option<&str>,
        lang: Option<&str>,
    ) -> Result<(String, String)> {
        let avail = self.available_languages(dir);
        let explicit_lang = lang.filter(|&l| l != "auto");

        if let Some(lg) = explicit_lang {
            if !avail.iter().any(|a| a == lg) {
                bail!(
                    "Language '{lg}' is not installed in {} (available: {})",
                    dir.display(),
                    avail.join(", ")
                );
            }
        }

        let Some(v_raw) = voice else {
            let lg = explicit_lang
                .map(|s| s.to_string())
                .unwrap_or_else(|| self.default_language.clone());
            let first = self
                .voices
                .get(&lg)
                .and_then(|vs| vs.first())
                .with_context(|| format!("No voices configured for language '{lg}'"))?;
            return Ok((lg, first.key.clone()));
        };

        let want = v_raw.trim().to_lowercase();
        let search_langs: Vec<&String> = match explicit_lang {
            Some(lg) => avail.iter().filter(|a| a.as_str() == lg).collect(),
            None => avail.iter().collect(),
        };

        let mut hits: Vec<(String, String)> = Vec::new();
        for lg in &search_langs {
            if let Some(vlist) = self.voices.get(lg.as_str()) {
                for v in vlist {
                    if v.key.to_lowercase() == want || v.name.to_lowercase() == want {
                        hits.push(((*lg).clone(), v.key.clone()));
                    }
                }
            }
        }

        if hits.is_empty() {
            let mut choices = Vec::new();
            for lg in &search_langs {
                if let Some(vlist) = self.voices.get(lg.as_str()) {
                    let names: Vec<&str> = vlist.iter().map(|v| v.name.as_str()).collect();
                    choices.push(format!("{lg}: {}", names.join(", ")));
                }
            }
            bail!(
                "Unknown voice '{v_raw}' for {} (available: {})",
                self.name,
                choices.join(" | ")
            );
        }
        if hits.len() > 1 {
            if let Some(def) = hits.iter().find(|(lg, _)| lg == &self.default_language) {
                return Ok(def.clone());
            }
        }
        Ok(hits.remove(0))
    }
}

/// Zero-dependency reader for uncompressed (`STORED`) NumPy `.npz` archives holding float32 `.npy` arrays.
fn load_voice_from_npz(npz_path: &Path, voice_key: &str) -> Result<(Vec<f32>, usize, usize)> {
    let data = fs::read(npz_path)
        .with_context(|| format!("Failed to read voice pack {}", npz_path.display()))?;
    let want_name = format!("{voice_key}.npy");

    let mut pos = 0usize;
    while pos + 30 <= data.len() {
        // Local file header signature PK\x03\x04
        if &data[pos..pos + 4] != b"PK\x03\x04" {
            break;
        }
        let method = u16::from_le_bytes([data[pos + 8], data[pos + 9]]);
        let comp_size = u32::from_le_bytes([
            data[pos + 18],
            data[pos + 19],
            data[pos + 20],
            data[pos + 21],
        ]) as usize;
        let name_len = u16::from_le_bytes([data[pos + 26], data[pos + 27]]) as usize;
        let extra_len = u16::from_le_bytes([data[pos + 28], data[pos + 29]]) as usize;

        let name_start = pos + 30;
        let name_end = name_start + name_len;
        let payload_start = name_end + extra_len;
        let payload_end = payload_start + comp_size;
        ensure!(payload_end <= data.len(), "Truncated ZIP entry in {}", npz_path.display());

        let entry_name = std::str::from_utf8(&data[name_start..name_end]).unwrap_or("");
        if entry_name == want_name {
            ensure!(
                method == 0,
                "Expected uncompressed STORED .npz entry for {want_name}, got method {method}"
            );
            return parse_npy_f32_2d(&data[payload_start..payload_end]);
        }
        pos = payload_end;
    }

    bail!("Voice '{voice_key}' not found in {}", npz_path.display())
}

fn parse_npy_f32_2d(bytes: &[u8]) -> Result<(Vec<f32>, usize, usize)> {
    ensure!(bytes.len() >= 10 && &bytes[0..6] == b"\x93NUMPY", "Invalid .npy magic");
    let major = bytes[6];
    let (hdr_len, hdr_start) = if major == 1 {
        let l = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
        (l, 10usize)
    } else {
        let l = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
        (l, 12usize)
    };
    let data_start = hdr_start + hdr_len;
    ensure!(data_start <= bytes.len(), "Truncated .npy header");
    let hdr_str = std::str::from_utf8(&bytes[hdr_start..data_start])
        .context("Invalid UTF-8 in .npy header")?;

    // Parse shape: e.g. 'shape': (510, 256) or (510, 1, 256)
    let sh_start = hdr_str
        .find('(')
        .context("Missing shape tuple in .npy header")?;
    let sh_end = hdr_str[sh_start..]
        .find(')')
        .context("Unclosed shape tuple in .npy header")?
        + sh_start;
    let dims: Vec<usize> = hdr_str[sh_start + 1..sh_end]
        .split(',')
        .filter_map(|s| s.trim().parse::<usize>().ok())
        .collect();
    ensure!(dims.len() >= 2, "Expected >=2D voice pack shape, got {:?}", dims);
    let rows = dims[0];
    let cols = *dims.last().unwrap();

    let raw = &bytes[data_start..];
    ensure!(
        raw.len() >= rows * cols * 4,
        "Truncated .npy float32 payload ({} < {})",
        raw.len(),
        rows * cols * 4
    );
    let mut vals = Vec::with_capacity(rows * cols);
    for chunk in raw[..rows * cols * 4].chunks_exact(4) {
        vals.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok((vals, rows, cols))
}

pub struct KittenEngine {
    pub cfg: KittenConfig,
    lang: String,
    voice_key: String,
    vocab: HashMap<String, i64>,
    g2p: KittenG2P,
    voice_pack: Vec<f32>,
    voice_rows: usize,
    voice_dim: usize,
    _env: ort::environment::Environment,
    session: Session,
}

impl KittenEngine {
    /// Load ONLY the single requested language's ONNX model and single requested voice pack
    /// to minimize RAM (~45–120 MB total RSS).
    pub fn load(
        dir: &Path,
        voice: Option<&str>,
        lang: Option<&str>,
        lexicon: Option<&Path>,
        cuda_device_id: Option<usize>,
    ) -> Result<Self> {
        let cfg = KittenConfig::load(dir)?;
        let (resolved_lang, voice_key) = cfg.resolve_voice(dir, voice, lang)?;
        let lf = cfg
            .languages
            .get(&resolved_lang)
            .with_context(|| format!("Missing language entry '{resolved_lang}'"))?;
        let onnx_path = cfg
            .onnx_path(dir, lf)
            .with_context(|| format!("Missing ONNX model for '{resolved_lang}' in {}", dir.display()))?;

        let vocab_text = fs::read_to_string(dir.join(&cfg.vocab))
            .with_context(|| format!("Failed to read {}", dir.join(&cfg.vocab).display()))?;
        let vocab: HashMap<String, i64> = serde_json::from_str(&vocab_text)?;

        let cmu_path = dir.join(&cfg.g2p_dir).join("cmu_misaki_us.json");
        let mut g2p = KittenG2P::load(
            if resolved_lang == "en" {
                Some(cmu_path.as_path())
            } else {
                None
            },
            &vocab,
        )?;
        if let Some(lex) = lexicon {
            g2p.load_lexicon_file(lex)?;
        }

        let (voice_pack, voice_rows, voice_dim) =
            load_voice_from_npz(&dir.join(&lf.voices), &voice_key)?;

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
            .map_err(|e| anyhow!("Failed to load ONNX graph {}: {e}", onnx_path.display()))?;

        Ok(Self {
            cfg,
            lang: resolved_lang,
            voice_key,
            vocab,
            g2p,
            voice_pack,
            voice_rows,
            voice_dim,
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
        let mut ids = Vec::with_capacity(phonemes.len() + 3);
        ids.push(0);
        for ch in phonemes.chars() {
            let mut buf = [0u8; 4];
            let s = ch.encode_utf8(&mut buf);
            if let Some(&id) = self.vocab.get(s) {
                ids.push(id);
            } else if matches!(ch, '(' | ')') {
                if let Some(&id) = self.vocab.get(",") {
                    ids.push(id);
                }
            }
        }
        ids.push(END_TOKEN);
        ids.push(0);
        ids
    }

    fn run_chunk(&mut self, phonemes: &str, speed: f32, keep_start: bool) -> Result<Vec<f32>> {
        let tok = self.phonemes_to_tokens(phonemes);
        let t_len = tok.len();
        let style_row = (t_len.saturating_sub(1)).min(self.voice_rows.saturating_sub(1));
        let style_slice =
            &self.voice_pack[style_row * self.voice_dim..(style_row + 1) * self.voice_dim];

        let input_ids = Tensor::from_array(([1usize, t_len], tok))?;
        let style = Tensor::from_array(([1usize, self.voice_dim], style_slice.to_vec()))?;
        let speed_t = Tensor::from_array(([1usize], vec![speed]))?;

        let outputs = self.session.run(ort::inputs![
            "input_ids" => input_ids,
            "style" => style,
            "speed" => speed_t,
        ])?;

        let (_, wav_slice) = outputs[0].try_extract_tensor::<f32>()?;
        let (_, dur_slice) = outputs[1].try_extract_tensor::<i64>()?;

        let mut w: Vec<f32> = wav_slice.iter().map(|&v| v.clamp(-1.0, 1.0)).collect();
        let total_dur: i64 = dur_slice.iter().sum::<i64>().max(1);
        let spf = ((w.len() as f64) / (total_dur as f64)).round().max(1.0) as usize;
        let lead = if keep_start {
            0
        } else {
            (dur_slice.first().copied().unwrap_or(0) - 1).max(0) as usize * spf
        };
        let trail = (dur_slice.last().copied().unwrap_or(0) - 1).max(0) as usize * spf;
        if lead + trail + spf < w.len() {
            let end = w.len() - trail;
            w = w[lead..end].to_vec();
        }

        // 5 ms fade-in / fade-out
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
        let gap_len = (GAP_SECS * self.cfg.sample_rate as f32) as usize;
        let gap = if gap_len > 0 {
            vec![0.0f32; gap_len]
        } else {
            Vec::new()
        };
        for (i, ps) in chunks.iter().enumerate() {
            let w = self.run_chunk(ps, speed, i == 0)?;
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
