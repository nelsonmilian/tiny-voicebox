//! Self-contained agent SKILL.md embedded directly in the `tiny-voicebox` binary.

use std::path::PathBuf;

use anyhow::{Context, Result};

pub const SKILL_MD: &str = r#"---
name: tiny-voicebox
description: Use the offline `tiny-voicebox` Rust CLI (powered by Apache 2.0 Kitten-TTS 2 Nano 17M & Pico 7.2M) to synthesize fast, ultra-low-memory English & Spanish speech to WAV files or direct speaker playback.
---

# tiny-voicebox

`tiny-voicebox` is a tiny, self-bootstrapping, offline English & Spanish text-to-speech CLI written in Rust (ONNX Runtime + native Rust EN/ES phonemizer, zero Python/PyTorch/espeak dependencies), powered by Apache 2.0 [Kitten-TTS 2 Nano](https://huggingface.co/KittenML/kitten-tts-2-nano) (17M) and [Pico](https://huggingface.co/KittenML/kitten-tts-2-pico) (7.2M).

| Size (`--size` / `-s`) | Params | Disk (EN + ES) | Peak RAM | Voices |
| --- | :---: | :---: | :---: | --- |
| `nano` *(default)* | 17M | ~28 MB | ~100–120 MB | 10 EN + 4 ES |
| `pico` | 7.2M | ~15 MB | ~80–92 MB | 4 EN + 4 ES |

## Quick Usage

```bash
# Speak directly through the system speakers (default: Nano 17M, auto-downloads on first run)
tiny-voicebox --play "Good morning! The build succeeded with zero warnings."

# Ultra-tiny 7.2M Pico model (4 MB per language, ~80-92 MB RAM)
tiny-voicebox --size pico --play "Running on seven million parameters completely offline."

# Spanish (auto-detected from Spanish accents/punctuation or Spanish voice name, or pass -l es)
tiny-voicebox -v sofia --play "Hola, ¿qué tal? Hoy hace un día maravilloso."
tiny-voicebox --size pico -v pablo -l es -o hola.wav "Buenos días desde Tiny Voicebox."

# Save to 24 kHz 16-bit PCM WAV with custom voice and speed
tiny-voicebox "The quick brown fox jumps over 42 lazy dogs." -v otis --speed 1.1 -o fox.wav

# Pipe stdin or read from a file
cat notes.txt | tiny-voicebox -v eleanor -o notes.wav
tiny-voicebox --file script.txt --play

# List installed languages and voices (auto-downloads weights on first run if missing)
tiny-voicebox --list
tiny-voicebox --size pico --list

# Pre-download or verify models explicitly (SHA-256 verified into ~/.local/share/tiny-voicebox/)
tiny-voicebox download --size both

# Strict offline mode (error instead of downloading if weights are absent)
tiny-voicebox --offline --play "Offline check."

# Benchmark synthesis latency & real-time factor
tiny-voicebox --benchmark 5 "Some days, the smallest moments are the ones we remember."
```

## Voices

- **Nano (`--size nano`, default):**
  - `en`: `eleanor`, `martha`, `serena`, `iris`, `grace`, `edith`, `otis`, `vincent`, `max`, `danny`
  - `es`: `sofia`, `elena`, `pablo`, `mateo`
- **Pico (`--size pico`, 7.2M):**
  - `en`: `eleanor`, `edith`, `otis`, `frank`
  - `es`: `sofia`, `elena`, `pablo`, `mateo`
"#;

pub fn install_skill(base_dir: Option<PathBuf>, global: bool) -> Result<PathBuf> {
    let dir = if let Some(d) = base_dir {
        d
    } else if global {
        let home = std::env::var_os("HOME")
            .map(PathBuf::from)
            .context("HOME environment variable is not set")?;
        home.join(".agents").join("skills")
    } else {
        PathBuf::from(".agents").join("skills")
    };
    let target = dir.join("tiny-voicebox").join("SKILL.md");
    if let Some(parent) = target.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("Failed to create directory {}", parent.display()))?;
    }
    std::fs::write(&target, SKILL_MD)
        .with_context(|| format!("Failed to write {}", target.display()))?;
    Ok(target)
}
