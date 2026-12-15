//! Self-contained agent SKILL.md embedded directly in the `tiny-voicebox` binary.

use std::path::PathBuf;

use anyhow::{Context, Result};

pub const SKILL_MD: &str = r#"---
name: tiny-voicebox
description: Use the offline `tiny-voicebox` Rust CLI (powered by Apache 2.0 Kitten-TTS 2 Pico/Nano/Mini, Kokoro-82M & Libra-TTS 0.3B) to synthesize fast, crisp offline speech to WAV files or direct speaker playback.
---

# tiny-voicebox

`tiny-voicebox` is a self-bootstrapping, offline text-to-speech CLI written in Rust (ONNX Runtime + native Rust phonemizers & BPE tokenizer, zero Python/PyTorch/espeak dependencies), supporting five Apache 2.0 model tiers:

| Model (`--model` / `-s`) | Params | Disk | Quality & Role | Voices & Languages |
| --- | :---: | :---: | --- | --- |
| `pico` | 7.2M INT4 | ~15 MB | Ultra-tiny & fastest | 4 EN + 4 ES |
| `nano` *(default)* | 17M INT4 | ~28 MB | Fast everyday speech | 10 EN + 4 ES |
| `mini` | 82M INT8 | ~96 MB | High-fidelity Kitten-TTS 2 | 11 EN + 13 ES |
| `kokoro` | 82M Q8 | ~98 MB | Studio-grade narration (Kokoro-82M v1.0) | 28 EN (US/UK) + 3 ES |
| `libra` | 0.3B Q8/FP32 | ~680 MB (Metal/CUDA Q8) / ~1.75 GB (CPU ONNX) | Expressive 16-language LLM TTS (Libra-TTS) | 8 voices, 16 langs, 12 styles + tags |

## Quick Usage

```bash
# Expressive 16-language narration with Libra-TTS (uses Metal on macOS, CUDA when built with --features cuda, ONNX CPU elsewhere)
# `--play` streams audio live as it generates (~0.5s time-to-first-audio on Metal/CUDA; pass `--no-stream` to buffer first)
tiny-voicebox --model libra -v nina --style documentary --play "Before you touch a single formula, ask why GPT was invented."
tiny-voicebox --model libra -v jon --style warm --pace slow -o story.wav "He paused <short pause> and smiled <chuckle>."
tiny-voicebox --model libra -v sofia -l es --play "Hola, esta es una prueba en español con Libra."
# Stream live AND save to WAV, or stream raw 24 kHz s16le mono PCM to stdout (`-o -`):
tiny-voicebox --model libra -v nina --play -o out.wav "Streams live while saving to disk."
tiny-voicebox --model libra -v nina -o - "Pipe raw PCM audio." | ffplay -nodisp -autoexit -f s16le -ar 24000 -ac 1 -
# Force CUDA GPU index, BF16 weights on GPU, or ONNX CPU if needed:
tiny-voicebox --model libra --device cuda --gpu 0 -v nina -o out.wav "Running Libra on CUDA Q8."
tiny-voicebox --model libra --quant bf16 -v nina -o out.wav "Running Libra GPU in BF16."
tiny-voicebox --model libra --device cpu -v nina -o out.wav "Running Libra on CPU ONNX."

# Studio-grade narration with Kokoro-82M (auto-downloads on first run)
tiny-voicebox --model kokoro -v am_michael --play "Welcome! This is Kokoro 82M running offline in Rust."
tiny-voicebox --model kokoro -v af_heart -o intro.wav "Before you touch a single formula, ask why GPT was invented."

# High-fidelity Kitten-TTS 2 Mini (82M INT8)
tiny-voicebox --model mini -v danny --play "Kitten Mini adds five times the parameters at 8-bit precision."

# Fast lightweight Nano (default) or Pico
tiny-voicebox --play "Good morning! The build succeeded with zero warnings."
tiny-voicebox --size pico --play "Running on seven million parameters completely offline."

# Custom pronunciation overrides ({"word": "IPA"})
tiny-voicebox --model kokoro --lexicon my_terms.json -o out.wav "Custom names pronounce cleanly."

# List installed languages, voices, styles, and inline tags for any model
tiny-voicebox --model libra --list
tiny-voicebox --model kokoro --list
tiny-voicebox --model mini --list

# Self-update binary from GitHub Releases (SHA-256 verified)
tiny-voicebox update --check
tiny-voicebox update

# Pre-download or verify models explicitly (SHA-256 verified into ~/.local/share/tiny-voicebox/)
tiny-voicebox download --size whistle
tiny-voicebox download --size cohere
tiny-voicebox download --size moonshine
tiny-voicebox download --size libra
tiny-voicebox download --size kokoro
tiny-voicebox download --size mini
tiny-voicebox download --size all

# Local full-duplex speech I/O (Mic + WebRTC AEC3 + RNN VAD + offline STT + streaming TTS, zero built-in LLM)
# Interactive echo & barge-in test (defaults to Kitten Pico TTS + Cactus Whistle 16.9 MB 7-lang STT):
tiny-voicebox duplex --echo
tiny-voicebox duplex --echo --stt cohere --clean   # Cohere Transcribe 2.0 Nano (14-lang, filler-stripped dictation)
# Built-in MCP stdio server (connects directly to Claude Code / Codex CLI / Antigravity):
tiny-voicebox duplex --mcp --size pico --stt whistle
# Raw JSONL full-duplex protocol on stdin/stdout (speech_start/barge_in/transcript <-> speak/speak_token/cancel):
tiny-voicebox duplex --stdio --size pico --stt cohere --clean
# Standalone offline WAV transcription (Candle Metal/CUDA/CPU):
tiny-voicebox transcribe recording.wav                                      # Cactus Whistle (16.9 MB, 7 langs, Apache 2.0)
tiny-voicebox transcribe --stt cohere recording.wav                         # Cohere Transcribe 2.0 Nano (450M Q8, 14 langs, Apache 2.0)
tiny-voicebox transcribe --stt cohere --clean --timestamps --json rec.wav   # Clean dictation + 10ms word timestamps JSON
tiny-voicebox transcribe --stt moonshine recording.wav                      # Moonshine Tiny (27M, EN, MIT)
```

## Highlighted Voices & Controls

- **Libra-TTS (`--model libra`, 0.3B Q8 Metal/CUDA / ONNX):**
  - Voices: `nina` *(default, F)*, `sofia` (F), `aliya` (F), `maya` (F), `omar` (M), `jon` (M), `bob` (M), `sam` (M)
  - Languages (16): `en`, `de`, `fr`, `es`, `it`, `pt`, `ru`, `ja`, `ko`, `zh`, `hi`, `pa`, `ar`, `id`, `bn`, `ur` (`auto` detects script; pass `-l` for non-English Latin languages)
  - Styles (`--style`): `warm`, `cheerful`, `excited`, `sad`, `frightened`, `calm`, `serious`, `wry`, `tender`, `whispering`, `dramatic`, `documentary` (+ optional `--pace slow|fast` with `--style`, deterministic `--seed <N>`, and inline tags like `<laugh>`, `<sigh>`, `<short pause>`)
- **Kokoro (`--model kokoro`, 82M Q8):**
  - US Female: `af_heart` *(default)*, `af_bella`, `af_sarah`, `af_nova`, `af_sky`, `af_nicole`
  - US Male: `am_michael`, `am_fenrir`, `am_adam`, `am_liam`, `am_onyx`, `am_puck`
  - UK: `bf_emma`, `bf_alice`, `bm_george`, `bm_daniel`, `bm_fable`
  - Spanish: `ef_dora` *(default ES)*, `em_alex`, `em_santa`
- **Kitten Mini (`--model mini`, 82M INT8):** `eleanor`, `martha`, `serena`, `iris`, `grace`, `edith`, `diana`, `otis`, `vincent`, `max`, `danny` (`en`); `lucia`, `carmen`, `javier`, `diego` (`es`).
- **Kitten Nano (`--size nano`):** `eleanor`, `martha`, `serena`, `iris`, `grace`, `edith`, `otis`, `vincent`, `max`, `danny` (`en`); `sofia`, `elena`, `pablo`, `mateo` (`es`).
- **Kitten Pico (`--size pico`):** `eleanor`, `edith`, `otis`, `frank` (`en`); `sofia`, `elena`, `pablo`, `mateo` (`es`).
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
