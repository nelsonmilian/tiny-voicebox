# tiny-voicebox

`tiny-voicebox` is a tiny, self-bootstrapping, ultra-low-memory, offline English & Spanish text-to-speech CLI written in Rust (zero Python, zero PyTorch, zero espeak-ng), powered by Apache 2.0 [Kitten-TTS 2 Nano](https://huggingface.co/KittenML/kitten-tts-2-nano) (17M) and [Kitten-TTS 2 Pico](https://huggingface.co/KittenML/kitten-tts-2-pico) (7.2M) via ONNX Runtime (`ort`).

## Model Sizes

| Size (`--size`) | Params | Disk (EN + ES INT4) | Peak RSS (EN / ES) | Speed (M4 CPU) | Voices |
| --- | :---: | :---: | :---: | :---: | --- |
| `nano` *(default)* | 17M | ~28 MB | ~120 MB / 100 MB | ~5.3x RT | 10 EN (`eleanor`, `martha`, `serena`, `iris`, `grace`, `edith`, `otis`, `vincent`, `max`, `danny`) + 4 ES (`sofia`, `elena`, `pablo`, `mateo`) |
| `pico` | 7.2M | ~15 MB | ~92 MB / 80 MB | ~8.6x RT | 4 EN (`eleanor`, `edith`, `otis`, `frank`) + 4 ES (`sofia`, `elena`, `pablo`, `mateo`) |

## Quick Start

`tiny-voicebox` is **self-bootstrapping**: on first run, if the requested model isn't found locally, it automatically downloads and SHA-256-verifies the Apache 2.0 Kitten-TTS 2 INT4 weights into `~/.local/share/tiny-voicebox/kitten-{nano,pico}` (pass `--offline` to disable auto-download).

```bash
# 1. Build standalone Rust release binary
cargo build --release --manifest-path tiny-voicebox/Cargo.toml

# 2. Install to ~/.local/bin/tiny-voicebox + ~/.agents/skills/tiny-voicebox/SKILL.md
./scripts/install.sh

# Optional: pre-fetch both Nano (~28 MB) and Pico (~15 MB) explicitly
tiny-voicebox download --size both
```

## Usage

```bash
# Speak directly through the system speakers (default: Nano 17M)
tiny-voicebox --play "Some days, the smallest moments are the ones we remember."

# Switch to 7.2M Pico (4 MB per language, ~80-92 MB RAM)
tiny-voicebox --size pico --play "Running on seven million parameters completely offline."

# Spanish (auto-detected from Spanish accents/punctuation or Spanish voice name, or pass -l es)
tiny-voicebox -v sofia --play "Hola, ¿qué tal? Hoy hace un día maravilloso para caminar."
tiny-voicebox --size pico -v pablo -l es -o hola.wav "Buenos días desde Tiny Voicebox."

# Save 24 kHz 16-bit PCM WAV with custom voice and speed
tiny-voicebox "The quick brown fox jumps over 42 lazy dogs." -v otis --speed 1.1 -o fox.wav

# Pipe stdin or read from a file
cat notes.txt | tiny-voicebox -v eleanor -o notes.wav
tiny-voicebox --file script.txt --play

# List installed languages & voices, benchmark, or install agent SKILL.md
tiny-voicebox --list
tiny-voicebox --size pico --list
tiny-voicebox --benchmark 5 "Some days, the smallest moments are the ones we remember."
tiny-voicebox skill --install --global
```

## License & Attribution

- **License:** [Apache 2.0](LICENSE)
- **Models:** [KittenML/kitten-tts-2-nano](https://huggingface.co/KittenML/kitten-tts-2-nano) & [KittenML/kitten-tts-2-pico](https://huggingface.co/KittenML/kitten-tts-2-pico) (Apache 2.0)
- **Runtime:** [ort](https://github.com/pykeio/ort) (ONNX Runtime for Rust)
