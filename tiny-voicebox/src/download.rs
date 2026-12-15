//! Self-bootstrapping Hugging Face model downloader with streaming SHA-256 verification
//! for Apache 2.0 Kitten-TTS 2 (Pico/Nano/Mini), Kokoro-82M v1.0, and Libra-TTS (0.3B).

use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{anyhow, bail, Context, Result};
use hmac_sha256::Hash as Sha256;

struct FileSpec<'a> {
    remote: &'a str,
    sha256: Option<&'a str>,
}

const NANO_REPO: &str = "https://huggingface.co/KittenML/kitten-tts-2-nano/resolve/main";
const PICO_REPO: &str = "https://huggingface.co/KittenML/kitten-tts-2-pico/resolve/main";
const MINI_REPO: &str = "https://huggingface.co/KittenML/kitten-tts-2-mini/resolve/main";
const KOKORO_REPO: &str = "https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/main";
const LIBRA_REPO: &str = "https://huggingface.co/Ekam/Libra-TTS/resolve/main";
const MOONSHINE_REPO: &str = "https://huggingface.co/UsefulSensors/moonshine-tiny/resolve/main";
const WHISTLE_REPO: &str = "https://huggingface.co/Cactus-Compute/whistle/resolve/main";
const COHERE_REPO: &str = "https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano/resolve/main";

const NANO_FILES: &[FileSpec<'static>] = &[
    FileSpec { remote: "config.json", sha256: None },
    FileSpec { remote: "vocab.json", sha256: None },
    FileSpec { remote: "g2p/cmu_misaki_us.json", sha256: None },
    FileSpec {
        remote: "kitten_tts_2_nano_en_int4.onnx",
        sha256: Some("f6a5c905c0cdc079c224dd569e934dd7aa1a3fd10b045624b34d3128779c21c2"),
    },
    FileSpec {
        remote: "kitten_tts_2_nano_es_int4.onnx",
        sha256: Some("297a4206f32ff99b235916f633cd0b6d9838e0eed2280c2b12b418448c97995c"),
    },
    FileSpec {
        remote: "voices_en.npz",
        sha256: Some("8dd673489b0130f23dd32d8c8b7cd49cf454cad029eaa6f0cd8c0f386c374e3e"),
    },
    FileSpec {
        remote: "voices_es.npz",
        sha256: Some("e88542f65387a9b00700ba0b65361ac6329cfc35a97386a6cd232267f8e50052"),
    },
];

const PICO_FILES: &[FileSpec<'static>] = &[
    FileSpec { remote: "config.json", sha256: None },
    FileSpec { remote: "vocab.json", sha256: None },
    FileSpec { remote: "g2p/cmu_misaki_us.json", sha256: None },
    FileSpec {
        remote: "kitten_tts_2_pico_en_int4.onnx",
        sha256: Some("9751511ba5d5311dd8557967af92bf437f57dfe490bf8a2c135d8f85359b4f58"),
    },
    FileSpec {
        remote: "kitten_tts_2_pico_es_int4.onnx",
        sha256: Some("53b72529e05b3bd92c754185cada01b9414947a6795a24540d792dcf2b7ad92c"),
    },
    FileSpec {
        remote: "voices_en.npz",
        sha256: Some("48496124eef320b70ccf741d871e401889597d5e14e15e6b2116bdc6100f1a0c"),
    },
    FileSpec {
        remote: "voices_es.npz",
        sha256: Some("832e908c27bc7f8e63dbd96e2a9b15c8e45c7c67b9fe2aff27435887ea2e7c07"),
    },
];

const MINI_FILES: &[FileSpec<'static>] = &[
    FileSpec { remote: "config.json", sha256: None },
    FileSpec { remote: "vocab.json", sha256: None },
    FileSpec { remote: "g2p/cmu_misaki_us.json", sha256: None },
    FileSpec {
        remote: "kitten_tts_2_mini.onnx",
        sha256: Some("fa821c1cdd8f7fbfdbd5d1cae0a767673871d62696b85af7db059a9bd26b42d2"),
    },
    FileSpec {
        remote: "voices_en.npz",
        sha256: Some("5c18573d075f53f6f218c2056dfc84ad10e976e81e23d55e5a7a6adc6e9135a4"),
    },
    FileSpec {
        remote: "voices_es.npz",
        sha256: Some("3de943ddab5eeced04a42c732d39152802df01fd94f194181a7bc5bd60d52c3b"),
    },
];

const KOKORO_FILES: &[FileSpec<'static>] = &[
    FileSpec { remote: "tokenizer.json", sha256: None },
    FileSpec {
        remote: "onnx/model_quantized.onnx",
        sha256: Some("fbae9257e1e05ffc727e951ef9b9c98418e6d79f1c9b6b13bd59f5c9028a1478"),
    },
    // Starter studio voices (522 KB each); any of the 31 EN+ES voices auto-downloads on demand.
    FileSpec { remote: "voices/af_heart.bin", sha256: None },
    FileSpec { remote: "voices/af_bella.bin", sha256: None },
    FileSpec { remote: "voices/am_michael.bin", sha256: None },
    FileSpec { remote: "voices/am_fenrir.bin", sha256: None },
    FileSpec { remote: "voices/bf_emma.bin", sha256: None },
    FileSpec { remote: "voices/bm_george.bin", sha256: None },
    FileSpec { remote: "voices/ef_dora.bin", sha256: None },
    FileSpec { remote: "voices/em_alex.bin", sha256: None },
];

const LIBRA_FILES: &[FileSpec<'static>] = &[
    FileSpec { remote: "config.json", sha256: None },
    FileSpec {
        remote: "tokenizer.json",
        sha256: Some("21cbba93fc2b3723c68db44ba5a8ff1a22a3f7bed34a5adbd5a165e17fff551c"),
    },
    FileSpec { remote: "frontend/en_acronyms.txt", sha256: None },
    FileSpec { remote: "frontend/en_lexicon.tsv", sha256: None },
    FileSpec { remote: "frontend/zh_rare_tokens.json", sha256: None },
    FileSpec {
        remote: "onnx/talker.onnx",
        sha256: Some("5cf29ea9c9ba21937e01f56be683bb6f6cc0e91cb309dd77b44f3925b9ab5eba"),
    },
    FileSpec {
        remote: "onnx/predictor.onnx",
        sha256: Some("a4eecb0ec7842075f8d91e2ae32e62b399f220c334a8e3c63491e2d1a3792fc2"),
    },
    FileSpec {
        remote: "onnx/decoder.onnx",
        sha256: Some("84dc39a3a7366002b721cc635d0f266dfde9846196f8f95796827b3ca604903e"),
    },
];

const LIBRA_GPU_FILES: &[FileSpec<'static>] = &[
    FileSpec { remote: "config.json", sha256: None },
    FileSpec {
        remote: "tokenizer.json",
        sha256: Some("21cbba93fc2b3723c68db44ba5a8ff1a22a3f7bed34a5adbd5a165e17fff551c"),
    },
    FileSpec { remote: "frontend/en_acronyms.txt", sha256: None },
    FileSpec { remote: "frontend/en_lexicon.tsv", sha256: None },
    FileSpec { remote: "frontend/zh_rare_tokens.json", sha256: None },
    FileSpec {
        remote: "model.safetensors",
        sha256: Some("f57fbe7cf62a429e470a7b90b4ad5ca4405ae909d17db6f641c5b9cec1ed9ec2"),
    },
    FileSpec {
        remote: "codec.safetensors",
        sha256: Some("6e943a7e31d72f3d51e012562756af941a7a01b60eb42c9a32f4fc166d62c00c"),
    },
];

const MOONSHINE_FILES: &[FileSpec<'static>] = &[
    FileSpec { remote: "config.json", sha256: None },
    FileSpec { remote: "tokenizer.json", sha256: None },
    FileSpec {
        remote: "model.safetensors",
        sha256: Some("867cd2215804859c55aa972d740bd5002be149b4e7526328c895d2408848c736"),
    },
];

const WHISTLE_FILES: &[FileSpec<'static>] = &[FileSpec {
    remote: "whistle.cact",
    sha256: Some("b6e02f048568ac5d01a2042556c658061e699acbc0aa2a1439f52f3d461dffeb"),
}];

const COHERE_FILES: &[FileSpec<'static>] = &[
    FileSpec { remote: "config.json", sha256: None },
    FileSpec { remote: "processor_config.json", sha256: None },
    FileSpec { remote: "tokenizer.json", sha256: None },
    FileSpec { remote: "alignment_tokenizer/tokenizer.json", sha256: None },
    FileSpec {
        remote: "model.safetensors",
        sha256: Some("4b59b6cec716eb988ac7e2e519293d42c5ddd6c615f58914849508f6d2bedc14"),
    },
];

pub fn model_folder_name(family: &str) -> String {
    match family {
        "kokoro" => "kokoro".to_string(),
        "moonshine" => "moonshine-tiny".to_string(),
        "whistle" => "whistle".to_string(),
        "cohere" | "cohere-bf16" => "cohere-transcribe-2.0-nano".to_string(),
        "libra" | "libra-gpu" | "libra-gpu-bf16" | "libra-metal" | "libra-metal-bf16" => {
            "libra".to_string()
        }
        _ => format!("kitten-{family}"),
    }
}

/// Default user-level data directory for storing auto-downloaded model weights.
pub fn default_model_dir(family: &str) -> Result<PathBuf> {
    let base = if let Some(xdg) = std::env::var_os("XDG_DATA_HOME").filter(|s| !s.is_empty()) {
        PathBuf::from(xdg)
    } else if let Some(home) = std::env::var_os("HOME").filter(|s| !s.is_empty()) {
        PathBuf::from(home).join(".local").join("share")
    } else if let Some(local) = std::env::var_os("LOCALAPPDATA").filter(|s| !s.is_empty()) {
        PathBuf::from(local)
    } else {
        bail!("Could not determine home/data directory (HOME / XDG_DATA_HOME / LOCALAPPDATA unset)");
    };
    Ok(base.join("tiny-voicebox").join(model_folder_name(family)))
}

fn sha256_file_hex(path: &Path) -> Result<String> {
    let mut f = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex_lower(&hasher.finalize()))
}

fn hex_lower(bytes: &[u8; 32]) -> String {
    let mut s = String::with_capacity(64);
    for b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

fn build_agent() -> ureq::Agent {
    let tls = ureq::tls::TlsConfig::builder()
        .provider(ureq::tls::TlsProvider::NativeTls)
        .build();
    let config = ureq::config::Config::builder()
        .tls_config(tls)
        .timeout_global(Some(Duration::from_secs(1800)))
        .build();
    ureq::Agent::new_with_config(config)
}

fn download_one(
    agent: &ureq::Agent,
    base_url: &str,
    spec: &FileSpec<'_>,
    out_dir: &Path,
    quiet: bool,
) -> Result<()> {
    let dest = out_dir.join(spec.remote);
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("Failed to create {}", parent.display()))?;
    }

    if dest.is_file() {
        if let Some(expected) = spec.sha256 {
            if let Ok(got) = sha256_file_hex(&dest) {
                if got == expected {
                    return Ok(());
                }
            }
        } else if fs::metadata(&dest).map(|m| m.len() > 0).unwrap_or(false) {
            return Ok(());
        }
    }

    let url = format!("{base_url}/{}", spec.remote);
    if !quiet {
        eprint!("  downloading {} ... ", spec.remote);
        let _ = std::io::stderr().flush();
    }

    let resp = agent
        .get(&url)
        .call()
        .map_err(|e| anyhow!("HTTP GET {url} failed: {e}"))?;

    let tmp = dest.with_extension(format!("tmp.{}", std::process::id()));
    let mut reader = resp.into_body().into_reader();
    let mut writer = BufWriter::new(
        File::create(&tmp).with_context(|| format!("Failed to create {}", tmp.display()))?,
    );
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    let mut total: u64 = 0;
    let mut next_progress_mb: u64 = 50;

    let copy_res: Result<()> = (|| {
        loop {
            let n = reader.read(&mut buf)?;
            if n == 0 {
                break;
            }
            writer.write_all(&buf[..n])?;
            hasher.update(&buf[..n]);
            total += n as u64;
            if !quiet && total >= next_progress_mb * 1024 * 1024 {
                eprint!("{} MB... ", next_progress_mb);
                let _ = std::io::stderr().flush();
                next_progress_mb += 50;
            }
        }
        writer.flush()?;
        Ok(())
    })();

    if let Err(e) = copy_res {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }

    if let Some(expected) = spec.sha256 {
        let got = hex_lower(&hasher.finalize());
        if got != expected {
            let _ = fs::remove_file(&tmp);
            bail!(
                "SHA-256 mismatch for {}: expected {expected}, got {got}",
                spec.remote
            );
        }
    }

    fs::rename(&tmp, &dest)
        .with_context(|| format!("Failed to move {} -> {}", tmp.display(), dest.display()))?;

    if !quiet {
        if total >= 1024 * 1024 {
            eprintln!("{:.1} MB ok", total as f64 / (1024.0 * 1024.0));
        } else {
            eprintln!("{:.1} KB ok", total as f64 / 1024.0);
        }
    }
    Ok(())
}

/// Download a single Kokoro voice `.bin` (522 KB) on demand.
pub fn ensure_kokoro_voice(voice_key: &str, out_dir: &Path, quiet: bool) -> Result<()> {
    let base_url = std::env::var("TINY_VOICEBOX_KOKORO_HF_BASE_URL")
        .unwrap_or_else(|_| KOKORO_REPO.to_string());
    let rel = format!("voices/{voice_key}.bin");
    let spec = FileSpec {
        remote: &rel,
        sha256: None,
    };
    let agent = build_agent();
    download_one(&agent, &base_url, &spec, out_dir, quiet)
}

/// Download and SHA-256 verify all required files for `"pico"`, `"nano"`, `"mini"`, `"kokoro"`, or `"libra"`.
pub fn ensure_model_downloaded(family: &str, out_dir: &Path, quiet: bool) -> Result<()> {
    let (default_base, label, files) = match family {
        "nano" => (NANO_REPO, "Kitten-TTS 2 nano (17M EN+ES INT4, Apache 2.0)", NANO_FILES),
        "pico" => (PICO_REPO, "Kitten-TTS 2 pico (7.2M EN+ES INT4, Apache 2.0)", PICO_FILES),
        "mini" => (MINI_REPO, "Kitten-TTS 2 mini (82M EN+ES INT8, Apache 2.0)", MINI_FILES),
        "kokoro" => (KOKORO_REPO, "Kokoro-82M v1.0 (82M Q8 EN+ES, Apache 2.0)", KOKORO_FILES),
        "libra" => (
            LIBRA_REPO,
            "Libra-TTS (0.3B 16-lang ONNX ~1.75 GB, Apache 2.0)",
            LIBRA_FILES,
        ),
        "libra-gpu" | "libra-gpu-bf16" | "libra-metal" | "libra-metal-bf16" => (
            LIBRA_REPO,
            "Libra-TTS (0.3B 16-lang GPU safetensors ~1.0 GB, Apache 2.0)",
            LIBRA_GPU_FILES,
        ),
        "moonshine" => (
            MOONSHINE_REPO,
            "Moonshine Tiny STT (27M EN safetensors ~108 MB, MIT)",
            MOONSHINE_FILES,
        ),
        "whistle" => (
            WHISTLE_REPO,
            "Cactus Whistle STT (16.9 MB 7-lang .cact, Apache 2.0)",
            WHISTLE_FILES,
        ),
        "cohere" | "cohere-bf16" => (
            COHERE_REPO,
            "Cohere Transcribe 2.0 Nano STT (450M 14-lang, Apache 2.0)",
            COHERE_FILES,
        ),
        other => bail!("Unknown model '{other}' (expected 'pico', 'nano', 'mini', 'kokoro', 'libra', 'libra-gpu', 'whistle', 'cohere', or 'moonshine')"),
    };
    let base_url = match family {
        "kokoro" => std::env::var("TINY_VOICEBOX_KOKORO_HF_BASE_URL")
            .unwrap_or_else(|_| default_base.to_string()),
        "moonshine" => std::env::var("TINY_VOICEBOX_MOONSHINE_HF_BASE_URL")
            .unwrap_or_else(|_| default_base.to_string()),
        "whistle" => std::env::var("TINY_VOICEBOX_WHISTLE_HF_BASE_URL")
            .unwrap_or_else(|_| default_base.to_string()),
        "cohere" | "cohere-bf16" => std::env::var("TINY_VOICEBOX_COHERE_HF_BASE_URL")
            .unwrap_or_else(|_| default_base.to_string()),
        "libra" | "libra-gpu" | "libra-gpu-bf16" | "libra-metal" | "libra-metal-bf16" => {
            std::env::var("TINY_VOICEBOX_LIBRA_HF_BASE_URL")
                .unwrap_or_else(|_| default_base.to_string())
        }
        _ => std::env::var("TINY_VOICEBOX_HF_BASE_URL")
            .unwrap_or_else(|_| default_base.to_string()),
    };

    if !quiet {
        eprintln!("Downloading {label} -> {}", out_dir.display());
    }
    let agent = build_agent();
    let has_libra_q8 =
        matches!(family, "libra-gpu" | "libra-metal") && out_dir.join("model.q8_0.gguf").is_file();
    let has_cohere_q8 = family == "cohere" && out_dir.join("model.q8_0.gguf").is_file();
    for spec in files {
        if (has_libra_q8 || has_cohere_q8) && spec.remote == "model.safetensors" {
            continue;
        }
        download_one(&agent, &base_url, spec, out_dir, quiet)?;
    }

    // Kokoro shares our Misaki CMUdict (`g2p/cmu_misaki_us.json`): copy from local kitten-nano if present, else fetch.
    if family == "kokoro" {
        let cmu_dest = out_dir.join("g2p").join("cmu_misaki_us.json");
        if !cmu_dest.is_file() {
            if let Ok(nano_dir) = default_model_dir("nano") {
                let local_cmu = nano_dir.join("g2p").join("cmu_misaki_us.json");
                if local_cmu.is_file() {
                    if let Some(p) = cmu_dest.parent() {
                        fs::create_dir_all(p)?;
                    }
                    fs::copy(&local_cmu, &cmu_dest)?;
                }
            }
            if !cmu_dest.is_file() {
                let cmu_spec = FileSpec { remote: "g2p/cmu_misaki_us.json", sha256: None };
                download_one(&agent, NANO_REPO, &cmu_spec, out_dir, quiet)?;
            }
        }
    }
    Ok(())
}

/// Returns `true` if `dir` contains all core files + installed weights for `family`.
pub fn is_model_complete(dir: &Path, family: &str) -> bool {
    if matches!(
        family,
        "libra-gpu" | "libra-gpu-bf16" | "libra-metal" | "libra-metal-bf16"
    ) {
        let has_model = if matches!(family, "libra-gpu-bf16" | "libra-metal-bf16") {
            dir.join("model.safetensors").is_file()
        } else {
            dir.join("model.q8_0.gguf").is_file() || dir.join("model.safetensors").is_file()
        };
        return dir.join("config.json").is_file()
            && dir.join("tokenizer.json").is_file()
            && dir.join("frontend").join("en_lexicon.tsv").is_file()
            && dir.join("frontend").join("en_acronyms.txt").is_file()
            && dir.join("frontend").join("zh_rare_tokens.json").is_file()
            && has_model
            && dir.join("codec.safetensors").is_file();
    }
    if family == "libra" {
        return dir.join("config.json").is_file()
            && dir.join("tokenizer.json").is_file()
            && dir.join("frontend").join("en_lexicon.tsv").is_file()
            && dir.join("frontend").join("en_acronyms.txt").is_file()
            && dir.join("frontend").join("zh_rare_tokens.json").is_file()
            && dir.join("onnx").join("talker.onnx").is_file()
            && dir.join("onnx").join("predictor.onnx").is_file()
            && dir.join("onnx").join("decoder.onnx").is_file();
    }
    if family == "moonshine" {
        return dir.join("config.json").is_file()
            && dir.join("tokenizer.json").is_file()
            && dir.join("model.safetensors").is_file();
    }
    if family == "whistle" {
        return dir.join("whistle.cact").is_file();
    }
    if family == "cohere" || family == "cohere-bf16" {
        let has_weights = if family == "cohere-bf16" {
            dir.join("model.safetensors").is_file()
        } else {
            dir.join("model.q8_0.gguf").is_file() || dir.join("model.safetensors").is_file()
        };
        return dir.join("config.json").is_file()
            && dir.join("tokenizer.json").is_file()
            && has_weights;
    }
    if family == "kokoro" {
        return dir.join("tokenizer.json").is_file()
            && dir.join("g2p").join("cmu_misaki_us.json").is_file()
            && (dir.join("onnx").join("model_quantized.onnx").is_file()
                || dir.join("onnx").join("model_fp16.onnx").is_file()
                || dir.join("onnx").join("model.onnx").is_file());
    }

    let core = dir.join("config.json").is_file()
        && dir.join("vocab.json").is_file()
        && dir.join("g2p").join("cmu_misaki_us.json").is_file();
    if !core {
        return false;
    }
    if family == "mini" {
        let has_onnx = dir.join("kitten_tts_2_mini.onnx").is_file()
            || dir.join("kitten_tts_2_mini_int4.onnx").is_file();
        return has_onnx && dir.join("voices_en.npz").is_file();
    }
    let en_int4 = dir.join(format!("kitten_tts_2_{family}_en_int4.onnx")).is_file();
    let en_int8 = dir.join(format!("kitten_tts_2_{family}_en.onnx")).is_file();
    let es_int4 = dir.join(format!("kitten_tts_2_{family}_es_int4.onnx")).is_file();
    let es_int8 = dir.join(format!("kitten_tts_2_{family}_es.onnx")).is_file();
    (en_int4 || en_int8) && (es_int4 || es_int8)
}
