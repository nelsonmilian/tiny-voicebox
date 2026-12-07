//! Self-bootstrapping Hugging Face model downloader with streaming SHA-256 verification
//! for Apache 2.0 Kitten-TTS 2 Nano (17M) and Pico (7.2M) English + Spanish packages.

use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{anyhow, bail, Context, Result};
use hmac_sha256::Hash as Sha256;

struct FileSpec {
    remote: &'static str,
    sha256: Option<&'static str>,
}

const NANO_REPO: &str = "https://huggingface.co/KittenML/kitten-tts-2-nano/resolve/main";
const PICO_REPO: &str = "https://huggingface.co/KittenML/kitten-tts-2-pico/resolve/main";

const NANO_FILES: &[FileSpec] = &[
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

const PICO_FILES: &[FileSpec] = &[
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
    Ok(base.join("tiny-voicebox").join(format!("kitten-{family}")))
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
        .timeout_global(Some(Duration::from_secs(300)))
        .build();
    ureq::Agent::new_with_config(config)
}

fn download_one(
    agent: &ureq::Agent,
    base_url: &str,
    spec: &FileSpec,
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

    let copy_res: Result<()> = (|| {
        loop {
            let n = reader.read(&mut buf)?;
            if n == 0 {
                break;
            }
            writer.write_all(&buf[..n])?;
            hasher.update(&buf[..n]);
            total += n as u64;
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

/// Download and SHA-256 verify all required files for `"nano"` or `"pico"` into `out_dir`.
pub fn ensure_model_downloaded(family: &str, out_dir: &Path, quiet: bool) -> Result<()> {
    let (default_base, files) = match family {
        "nano" => (NANO_REPO, NANO_FILES),
        "pico" => (PICO_REPO, PICO_FILES),
        other => bail!("Unknown model family '{other}' (expected 'nano' or 'pico')"),
    };
    let base_url = std::env::var("TINY_VOICEBOX_HF_BASE_URL")
        .unwrap_or_else(|_| default_base.to_string());

    if !quiet {
        eprintln!(
            "Downloading Kitten-TTS 2 {family} (EN+ES INT4, Apache 2.0) -> {}",
            out_dir.display()
        );
    }
    let agent = build_agent();
    for spec in files {
        download_one(&agent, &base_url, spec, out_dir, quiet)?;
    }
    Ok(())
}

/// Returns `true` if `dir` contains all core files + at least one installed ONNX model for `family`.
pub fn is_model_complete(dir: &Path, family: &str) -> bool {
    let core = dir.join("config.json").is_file()
        && dir.join("vocab.json").is_file()
        && dir.join("g2p").join("cmu_misaki_us.json").is_file();
    if !core {
        return false;
    }
    let en_int4 = dir.join(format!("kitten_tts_2_{family}_en_int4.onnx")).is_file();
    let en_int8 = dir.join(format!("kitten_tts_2_{family}_en.onnx")).is_file();
    let es_int4 = dir.join(format!("kitten_tts_2_{family}_es_int4.onnx")).is_file();
    let es_int8 = dir.join(format!("kitten_tts_2_{family}_es.onnx")).is_file();
    (en_int4 || en_int8) && (es_int4 || es_int8)
}
