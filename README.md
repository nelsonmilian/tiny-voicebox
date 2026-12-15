# tiny-voicebox

`tiny-voicebox` is a self-bootstrapping, offline text-to-speech CLI written in Rust (zero Python, zero PyTorch, zero espeak-ng), powered by Apache 2.0 [Kitten-TTS 2](https://huggingface.co/KittenML) (Pico 7.2M, Nano 17M, Mini 82M), [Kokoro-82M v1.0](https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX), and [Libra-TTS 0.3B](https://huggingface.co/Ekam/Libra-TTS) via ONNX Runtime (`ort`), Apple Metal (`candle` on macOS), and NVIDIA CUDA (`candle` with `--features cuda` on Linux/Windows).

## Models

| Model (`--model` / `-s`) | Params | Disk | Quality & Role | Voices & Languages |
| --- | :---: | :---: | --- | --- |
| `pico` | 7.2M INT4 | ~15 MB | Ultra-tiny & fastest | 4 EN + 4 ES |
| `nano` *(default)* | 17M INT4 | ~28 MB | Fast everyday speech | 10 EN + 4 ES |
| `mini` | 82M INT8 | ~96 MB | High-fidelity Kitten-TTS 2 | 11 EN + 13 ES |
| `kokoro` | 82M Q8 | ~98 MB | Studio-grade narration (Kokoro-82M v1.0) | 28 EN (US/UK) + 3 ES |
| `libra` | 0.3B Q8/FP32 | ~680 MB (Metal/CUDA Q8) / ~1.75 GB (ONNX) | Expressive 16-language raw-text LLM TTS (Libra-TTS) | 8 voices, 16 langs, 12 styles + tags |

### Speech-to-Text (STT) Models (`--stt`)

| Model (`--stt`) | Params / Format | Disk | Quality & Role | Languages & Features |
| --- | :---: | :---: | --- | --- |
| `whistle` *(default)* | ~55M CQ2/4 (`.cact`) | **16.9 MB** | Ultra-tiny, fast, 0% silence hallucination ([Cactus Whistle](https://huggingface.co/Cactus-Compute/whistle), Apache 2.0) | 7 langs (`en, de, fr, es, it, nl, pl`), auto-LID |
| `cohere` | 450M Q8/BF16 | ~470 MB (Q8) / 870 MB (BF16) | High-accuracy multilingual ([Cohere Transcribe 2.0 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano), Apache 2.0) | 14 langs, auto-LID, `--clean` mode, 10 ms `--timestamps` |
| `moonshine` | 27M FP32 | ~108 MB | Lightweight English fallback ([Moonshine Tiny](https://huggingface.co/UsefulSensors/moonshine-tiny), MIT) | English |

## Quick Start

`tiny-voicebox` is **self-bootstrapping**: on first run, if the requested model isn't found locally, it automatically downloads and SHA-256-verifies the Apache 2.0 weights into `~/.local/share/tiny-voicebox/` (pass `--offline` to disable auto-download).

```bash
# Install latest prebuilt GitHub Release (macOS/Linux, SHA-256 verified):
curl -fsSL https://raw.githubusercontent.com/nelsonmilian/tiny-voicebox/main/scripts/install-release.sh | sh

# Self-update anytime from GitHub Releases:
tiny-voicebox update            # download, SHA-256 verify, and replace binary in place
tiny-voicebox update --check    # check if a newer release is available

# Or build standalone Rust release binary from source (macOS includes Metal GPU automatically; Linux/Windows CPU default):
cargo build --release --manifest-path tiny-voicebox/Cargo.toml

# 1b. Or build with NVIDIA CUDA GPU support on Linux/Windows (requires CUDA Toolkit 11.4–13.x, zero cuDNN needed):
cargo build --release --features cuda --manifest-path tiny-voicebox/Cargo.toml
# Tip: if a conda/mamba `nvcc` shadows your system CUDA toolkit, point to /usr/local/cuda:
# CUDA_HOME=/usr/local/cuda PATH="/usr/local/cuda/bin:$PATH" cargo build --release --features cuda --manifest-path tiny-voicebox/Cargo.toml

# Optional: also enable ONNX Runtime CUDA EP for Kitten/Kokoro (requires CUDA 13 + cuDNN 9):
# cargo build --release --features cuda,ort-cuda --manifest-path tiny-voicebox/Cargo.toml

# 2. Install to ~/.local/bin/tiny-voicebox + ~/.agents/skills/tiny-voicebox/SKILL.md
./scripts/install.sh

# Optional: pre-fetch models explicitly
tiny-voicebox download --size libra
tiny-voicebox download --size kokoro
tiny-voicebox download --size mini
tiny-voicebox download --size all
```

## Usage

```bash
# Expressive 16-language narration with Libra-TTS (auto-uses Metal on macOS, CUDA when built with --features cuda, ONNX CPU elsewhere)
# `--play` streams live to your speakers as audio generates (~0.5s time-to-first-audio on Metal/CUDA; use `--no-stream` to buffer first)
tiny-voicebox --model libra -v nina --style documentary --play "Before you touch a single formula, ask why GPT was invented."
tiny-voicebox --model libra -v jon --style warm --pace slow -o story.wav "He paused <short pause> and smiled <chuckle>."
tiny-voicebox --model libra -v sofia -l es --play "Hola, esta es una prueba en español con Libra."
# Stream live to speakers AND write WAV simultaneously, or stream raw 24 kHz s16le mono PCM to stdout (`-o -`):
tiny-voicebox --model libra -v nina --play -o narration.wav "Streams live while saving to disk."
tiny-voicebox --model libra -v nina -o - "Pipe raw PCM audio." | ffplay -nodisp -autoexit -f s16le -ar 24000 -ac 1 -
# Force CUDA GPU index, BF16 weights (Metal or NVIDIA Ampere+ SM 8.0), or CPU ONNX backend:
tiny-voicebox --model libra --device cuda --gpu 0 -v nina -o out.wav "Running Libra on CUDA Q8."
tiny-voicebox --model libra --quant bf16 -v nina -o out.wav "Running Libra GPU in BF16."
tiny-voicebox --model libra --device cpu -v nina -o out.wav "Running Libra on CPU ONNX."

# Studio-grade narration with Kokoro-82M (default EN voice: af_heart; male: am_michael, bm_george)
tiny-voicebox --model kokoro -v am_michael --play "Before you touch a single formula, ask why GPT was invented."
tiny-voicebox --model kokoro -v af_bella -o intro.wav "Kokoro 82M runs completely offline in pure Rust."

# High-fidelity Kitten-TTS 2 Mini (82M INT8)
tiny-voicebox --model mini -v danny --play "Kitten Mini adds five times the parameters at 8-bit precision."

# Lightweight Nano (default) or ultra-tiny Pico
tiny-voicebox --play "Some days, the smallest moments are the ones we remember."
tiny-voicebox --size pico --play "Running on seven million parameters completely offline."

# Spanish (auto-detected or pass -l es)
tiny-voicebox --model kokoro -v ef_dora --play "Hola, ¿qué tal? Hoy hace un día maravilloso."
tiny-voicebox --model mini -v lucia -l es -o hola.wav "Buenos días desde Tiny Voicebox."

# Custom pronunciation overrides ({"word": "IPA"})
tiny-voicebox --model kokoro --lexicon custom.json -o out.wav "Custom technical names pronounce cleanly."

# List voices, benchmark, or install agent SKILL.md
tiny-voicebox --model libra --list
tiny-voicebox --model kokoro --list
tiny-voicebox --model mini --list
tiny-voicebox --model kokoro --benchmark 3 "Some days, the smallest moments are the ones we remember."
tiny-voicebox skill --install --global

# Local full-duplex voice I/O (Mic + WebRTC AEC3 + RNN VAD + offline STT on Metal/CUDA/CPU + streaming TTS)
# No built-in LLM — connects directly to Claude Code, Codex CLI, Antigravity, or any script:
tiny-voicebox duplex --echo                                 # interactive local test (defaults to Whistle 16.9 MB STT + Pico TTS)
tiny-voicebox duplex --echo --stt cohere --clean            # high-accuracy 14-lang Cohere Transcribe 2.0 Nano + filler removal
tiny-voicebox duplex --mcp --size pico --stt whistle        # built-in stdio MCP server (duplex_listen, duplex_speak, duplex_cancel, duplex_status)
tiny-voicebox duplex --stdio --size pico --stt cohere       # newline-delimited JSONL duplex protocol on stdin/stdout

# Standalone offline WAV transcription (pure Rust Candle Metal/CUDA/CPU):
tiny-voicebox transcribe recording.wav                                      # Cactus Whistle (16.9 MB, 7 langs, Apache 2.0)
tiny-voicebox transcribe --stt cohere recording.wav                         # Cohere Transcribe 2.0 Nano (450M Q8, 14 langs, Apache 2.0)
tiny-voicebox transcribe --stt cohere --clean --timestamps --json rec.wav   # Clean dictation + 10ms word timestamps JSON
tiny-voicebox transcribe --stt moonshine recording.wav                      # Moonshine Tiny (27M, EN, MIT)
```

## Linux Notes

- **Speaker playback (`--play`):** Streams live via `pw-play` (PipeWire), `paplay` (PulseAudio), `aplay` (ALSA), or `ffplay` (macOS uses native CoreAudio `AudioQueue`).
- **Multi-GPU selection:** Pass `--gpu <INDEX>` (or set `TINY_VOICEBOX_GPU=<INDEX>` or `CUDA_VISIBLE_DEVICES=<INDEX>`).
- **Graceful CPU fallback:** A binary built with `--features cuda` automatically falls back to ONNX CPU when `--device auto` detects no NVIDIA GPU.

## License & Attribution

- **License:** [Apache 2.0](LICENSE)
- **Models:** [KittenML/kitten-tts-2-{pico,nano,mini}](https://huggingface.co/KittenML), [onnx-community/Kokoro-82M-v1.0-ONNX](https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX), [Ekam/Libra-TTS](https://huggingface.co/Ekam/Libra-TTS), [Cactus-Compute/whistle](https://huggingface.co/Cactus-Compute/whistle), [CohereLabs/cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) (Apache 2.0), & [UsefulSensors/moonshine-tiny](https://huggingface.co/UsefulSensors/moonshine-tiny) (MIT)
- **Runtime:** [ort](https://github.com/pykeio/ort) (ONNX Runtime for Rust) & [candle](https://github.com/huggingface/candle) (Apple Metal on macOS, NVIDIA CUDA with `--features cuda`)
