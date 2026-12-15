mod audio;
mod cohere;
mod download;
mod duplex;
mod duplex_audio;
mod kitten;
mod kitten_g2p;
mod kokoro;
mod libra;
mod libra_bpe;
#[cfg(feature = "cuda")]
mod libra_cuda_kernels;
#[cfg(any(target_os = "macos", feature = "cuda"))]
mod libra_gpu;
#[cfg(target_os = "macos")]
mod libra_metal_kernels;
mod moonshine;
mod skill;
mod stt;
mod update;
mod whistle;

use std::fs;
use std::io::{self, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand, ValueEnum};

use crate::audio::{play_audio, play_wav_file, write_pcm16_le, write_wav_pcm16, StreamingPlayer};
use crate::cohere::{quantize_cohere_to_q8, CohereQuant, CohereStt, COHERE_Q8_FILENAME};
use crate::download::{
    default_model_dir, ensure_model_downloaded, is_model_complete, model_folder_name,
};
use crate::duplex::{run_duplex, DuplexMode};
use crate::duplex_audio::DuplexAudioConfig;
use crate::kitten::{KittenConfig, KittenEngine};
use crate::kokoro::{KokoroEngine, KOKORO_SAMPLE_RATE, KOKORO_VOICES};
use crate::libra::{LibraConfig, LibraEngine};
#[cfg(any(target_os = "macos", feature = "cuda"))]
use crate::libra_gpu::{
    quantize_libra_to_q8, LibraGpuBackend, LibraGpuEngine, LibraQuant, LIBRA_Q8_FILENAME,
};
use crate::moonshine::{read_wav_mono_16k, MoonshineStt};
use crate::skill::{install_skill, SKILL_MD};
use crate::stt::{default_candle_device, SttEngine, SttOptions};
use crate::update::{run_update, UpdateOptions, DEFAULT_RELEASE_REPO};
use crate::whistle::WhistleStt;

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum ModelSize {
    /// Kitten-TTS 2 Nano (17M params, 8.8 MB/lang INT4, fast & lightweight)
    Nano,
    /// Kitten-TTS 2 Pico (7.2M params, 4.0 MB/lang INT4, ultra-tiny & fastest)
    Pico,
    /// Kitten-TTS 2 Mini (82M params, 83 MB INT8, much higher fidelity)
    Mini,
    /// Kokoro-82M v1.0 (82M params, 92 MB Q8, 31 EN+ES studio-grade voices)
    Kokoro,
    /// Libra-TTS (0.3B params, ~680 MB GPU Q8 / ~1.75 GB ONNX, 16 languages, 8 voices, 12 speaking styles, raw-text reading)
    Libra,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum ExecDevice {
    /// Automatically pick the fastest backend (Candle CUDA/Metal GPU for Libra when available, ONNX CPU elsewhere)
    Auto,
    /// Apple Metal GPU via Candle (macOS Libra-TTS, ~680 MB Q8_0 GGUF + F16 codec)
    Metal,
    /// NVIDIA CUDA GPU via Candle (Libra-TTS, ~680 MB Q8_0 GGUF + F16 codec; build with --features cuda)
    Cuda,
    /// ONNX Runtime CPU (Arm KleidiAI SME2 / NEON / AVX2)
    Cpu,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum QuantMode {
    /// INT8 block quantization (Q8_0 GGUF, ~325 MB, fastest GPU GEMV decode — default)
    Q8,
    /// Full BF16 safetensors (614 MB; requires Apple Silicon Metal or NVIDIA Ampere+ SM 8.0)
    Bf16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum SttModel {
    /// Cactus Whistle (16.9 MB Apache 2.0, 7 langs: en/es/de/fr/it/nl/pl, ultra-tiny & fast)
    Whistle,
    /// Cohere Transcribe 2.0 Nano (450M Apache 2.0, 14 langs, clean/verbatim, 10ms word timestamps)
    Cohere,
    /// Moonshine Tiny (27M MIT, ~108 MB, English-only)
    Moonshine,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum DownloadTarget {
    /// Kitten-TTS 2 Nano (~28 MB EN+ES INT4)
    Nano,
    /// Kitten-TTS 2 Pico (~15 MB EN+ES INT4)
    Pico,
    /// Kitten-TTS 2 Mini (~96 MB EN+ES INT8)
    Mini,
    /// Kokoro-82M v1.0 (~98 MB Q8 + starter EN+ES voices)
    Kokoro,
    /// Libra-TTS (~680 MB GPU Q8 on Metal/CUDA / ~1.75 GB ONNX CPU, 16 languages)
    Libra,
    /// Cactus Whistle STT (16.9 MB Apache 2.0, 7 languages: en/es/de/fr/it/nl/pl)
    Whistle,
    /// Cohere Transcribe 2.0 Nano STT (~470 MB Q8 / 870 MB BF16, Apache 2.0, 14 languages)
    Cohere,
    /// Moonshine Tiny STT (~108 MB pure safetensors for Candle Metal/CUDA/CPU)
    Moonshine,
    /// Both Nano and Pico (~43 MB total)
    Both,
    /// Lightweight & mid models: Pico, Nano, Mini, and Kokoro (~237 MB; pass --size libra/whistle/cohere/moonshine separately)
    All,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Download (or verify) TTS/STT model weights from Hugging Face
    Download {
        /// Which model to download (default: nano; options: pico, nano, mini, kokoro, libra, whistle, cohere, moonshine, both, all)
        #[arg(short = 's', long, alias = "model", value_enum, default_value_t = DownloadTarget::Nano)]
        size: DownloadTarget,
        /// Custom output directory (defaults to ~/.local/share/tiny-voicebox/<model>)
        #[arg(short, long)]
        dir: Option<PathBuf>,
    },
    /// Start local full-duplex voice I/O (Mic + WebRTC AEC3 + RNN VAD + offline STT + streaming TTS)
    Duplex {
        /// TTS model to use (default: pico for lowest latency; also nano, mini, kokoro, libra)
        #[arg(short = 's', long, alias = "model", value_enum, default_value_t = ModelSize::Pico)]
        size: ModelSize,
        /// STT model to use (default: whistle 16.9 MB 7-lang; also cohere 450M 14-lang or moonshine 27M EN)
        #[arg(long, value_enum, env = "TINY_VOICEBOX_STT", default_value_t = SttModel::Whistle)]
        stt: SttModel,
        /// STT language code (defaults to --lang when explicit; pass 'auto' for automatic language detection)
        #[arg(long)]
        stt_lang: Option<String>,
        /// Cohere clean dictation mode (strips fillers like "uh" and repetitions)
        #[arg(long)]
        clean: bool,
        /// TTS voice name
        #[arg(short, long)]
        voice: Option<String>,
        /// TTS language (default: en)
        #[arg(short, long, default_value = "en")]
        lang: String,
        /// Speech speed multiplier for Kitten/Kokoro (default: 1.0)
        #[arg(long, default_value_t = 1.0)]
        speed: f32,
        /// Speaking style for Libra-TTS
        #[arg(long)]
        style: Option<String>,
        /// Speaking pace for Libra-TTS (slow or fast; requires --style)
        #[arg(long)]
        pace: Option<String>,
        /// Run as a built-in MCP JSON-RPC 2.0 stdio server (for Claude Code, Codex CLI, Antigravity)
        #[arg(long, conflicts_with_all = ["stdio", "echo"])]
        mcp: bool,
        /// Run newline-delimited JSONL duplex protocol on stdin/stdout (default)
        #[arg(long, conflicts_with_all = ["mcp", "echo"])]
        stdio: bool,
        /// Run interactive echo test loop (speak, hear reply, interrupt mid-sentence to test barge-in)
        #[arg(long, conflicts_with_all = ["mcp", "stdio"])]
        echo: bool,
        /// Disable WebRTC AEC3 echo cancellation (use only with closed headphones)
        #[arg(long)]
        no_aec: bool,
        /// Estimated speaker-to-mic delay in ms for AEC3 (default: 40)
        #[arg(long, default_value_t = 40)]
        aec_delay_ms: i32,
        /// Neural RNN VAD speech probability threshold in [0.0, 1.0] (default: 0.55)
        #[arg(long, default_value_t = 0.55)]
        vad_threshold: f32,
        /// Sustained speech (ms) while speaking to trigger instant barge-in (default: 220)
        #[arg(long, default_value_t = 220)]
        barge_in_ms: u32,
        /// Trailing silence (ms) after speech to trigger transcription (default: 550)
        #[arg(long, default_value_t = 550)]
        silence_ms: u32,
        /// Custom STT model directory
        #[arg(long)]
        stt_dir: Option<PathBuf>,
        /// Custom TTS model directory
        #[arg(long)]
        tts_dir: Option<PathBuf>,
    },
    /// Transcribe a WAV file offline using Whistle (16.9 MB), Cohere Transcribe 2.0 Nano (450M), or Moonshine Tiny
    Transcribe {
        /// Path to input WAV file (16-bit PCM or 32-bit float)
        file: PathBuf,
        /// STT model to use (default: whistle; also cohere or moonshine)
        #[arg(long, value_enum, env = "TINY_VOICEBOX_STT", default_value_t = SttModel::Whistle)]
        stt: SttModel,
        /// Language code (default: auto; Whistle supports en/de/fr/es/it/nl/pl; Cohere supports 14 langs)
        #[arg(short, long, default_value = "auto")]
        lang: String,
        /// Cohere clean dictation mode (strips fillers like "uh" and repetitions; default is verbatim)
        #[arg(long)]
        clean: bool,
        /// Emit 10 ms word-level timestamps (Cohere Transcribe 2.0 Nano)
        #[arg(long)]
        timestamps: bool,
        /// Output structured JSON ({"text", "language", "words"?})
        #[arg(long)]
        json: bool,
        /// Custom STT model directory
        #[arg(long)]
        stt_dir: Option<PathBuf>,
    },
    /// Print or install the embedded agent SKILL.md for tiny-voicebox
    Skill {
        /// Write SKILL.md into .agents/skills/tiny-voicebox/SKILL.md (or --global / --dir)
        #[arg(long)]
        install: bool,
        /// Install into ~/.agents/skills/tiny-voicebox/SKILL.md
        #[arg(long)]
        global: bool,
        /// Custom base skills directory when using --install
        #[arg(long)]
        dir: Option<PathBuf>,
    },
    /// Self-update tiny-voicebox from GitHub Releases (SHA-256 verified)
    Update {
        /// Check if a newer release is available without modifying the binary
        #[arg(long)]
        check: bool,
        /// Install a specific release tag (e.g. v0.5.0)
        #[arg(long = "version", value_name = "TAG")]
        target_version: Option<String>,
        /// Reinstall even if already on the latest release (or overwrite a CUDA build)
        #[arg(long)]
        force: bool,
        /// GitHub owner/repo to fetch releases from
        #[arg(long, env = "TINY_VOICEBOX_UPDATE_REPO", default_value = DEFAULT_RELEASE_REPO)]
        repo: String,
    },
}

#[derive(Parser, Debug)]
#[command(
    name = "tiny-voicebox",
    version,
    about = "Offline TTS CLI powered by Kitten-TTS 2 (Pico/Nano/Mini), Kokoro-82M, and Libra-TTS 0.3B (Rust + ONNX / Metal / CUDA)"
)]
struct Args {
    #[command(subcommand)]
    command: Option<Command>,

    /// Model to use: nano (17M, default), pico (7.2M), mini (82M INT8), kokoro (82M Q8), or libra (0.3B 16-lang)
    #[arg(short = 's', long, alias = "model", value_enum, env = "TINY_VOICEBOX_SIZE", default_value_t = ModelSize::Nano)]
    size: ModelSize,

    /// Input text to synthesize (if omitted and --file not set, reads stdin)
    #[arg(value_name = "TEXT")]
    text: Option<String>,

    /// Read input text from a UTF-8 file
    #[arg(short, long)]
    file: Option<PathBuf>,

    /// Output WAV file path (or `-` to stream raw s16le mono PCM to stdout; defaults to tiny-voicebox.wav unless --play is used)
    #[arg(short, long)]
    output: Option<PathBuf>,

    /// Play generated speech directly through the system speakers (streams live as it generates)
    #[arg(short, long)]
    play: bool,

    /// Stream audio live as it generates (default for --play on real-time backends; implies --play if -o is not set)
    #[arg(long, conflicts_with = "no_stream")]
    stream: bool,

    /// Disable live streaming playback and buffer the entire audio before playing
    #[arg(long, conflicts_with = "stream")]
    no_stream: bool,

    /// Voice name (e.g. eleanor/danny for Kitten, af_heart/am_michael for Kokoro, nina/jon for Libra). Use --list to see all
    #[arg(short, long)]
    voice: Option<String>,

    /// Language code (auto, en, es; Libra also supports de, fr, it, pt, ru, ja, ko, zh, hi, pa, ar, id, bn, ur)
    #[arg(short, long, default_value = "auto")]
    lang: String,

    /// Speech speed multiplier for Kitten/Kokoro (default: 1.0, >1.0 faster; for Libra use --style + --pace)
    #[arg(long, default_value_t = 1.0)]
    speed: f32,

    /// Speaking style for Libra-TTS (warm, cheerful, excited, sad, frightened, calm, serious, wry, tender, whispering, dramatic, documentary)
    #[arg(long)]
    style: Option<String>,

    /// Speaking pace for Libra-TTS (slow or fast; requires --style)
    #[arg(long)]
    pace: Option<String>,

    /// Random seed for deterministic Libra-TTS sampling (default: 0)
    #[arg(long, default_value_t = 0)]
    seed: u32,

    /// Execution backend: auto (CUDA/Metal GPU for Libra when available, CPU elsewhere), cuda, metal, or cpu
    #[arg(long, value_enum, global = true, env = "TINY_VOICEBOX_DEVICE", default_value_t = ExecDevice::Auto)]
    device: ExecDevice,

    /// CUDA GPU device index (default: 0; also respects CUDA_VISIBLE_DEVICES)
    #[arg(long, global = true, env = "TINY_VOICEBOX_GPU", default_value_t = 0)]
    gpu: usize,

    /// Weight quantization for Libra-TTS GPU backend (Metal/CUDA): q8 (INT8 Q8_0 GGUF, default) or bf16
    #[arg(long, value_enum, global = true, env = "TINY_VOICEBOX_QUANT", default_value_t = QuantMode::Q8)]
    quant: QuantMode,

    /// Optional JSON pronunciation override file ({"word": "IPA"})
    #[arg(long, env = "TINY_VOICEBOX_LEXICON")]
    lexicon: Option<PathBuf>,

    /// Path to model directory
    #[arg(short = 'm', long, env = "TINY_VOICEBOX_MODEL_DIR")]
    model_dir: Option<PathBuf>,

    /// Disable automatic model download when weights are not found locally
    #[arg(long, global = true)]
    offline: bool,

    /// List installed languages and voices and exit
    #[arg(long)]
    list: bool,

    /// Run synthesis N times and report latency and real-time factor (x RT)
    #[arg(long)]
    benchmark: Option<usize>,

    /// Suppress timing summary on stderr
    #[arg(short, long, global = true)]
    quiet: bool,
}

fn resolve_or_bootstrap_dir(
    explicit: Option<PathBuf>,
    family: &str,
    offline: bool,
    quiet: bool,
) -> Result<PathBuf> {
    if let Some(p) = explicit {
        if is_model_complete(&p, family) {
            return Ok(p);
        }
        if offline {
            let dl_flag = if family.starts_with("libra-") {
                "libra"
            } else {
                family
            };
            bail!(
                "Model directory {} is missing required files (pass without --offline or run `tiny-voicebox download --size {dl_flag}`)",
                p.display()
            );
        }
        ensure_model_downloaded(family, &p, quiet)?;
        return Ok(p);
    }

    let folder = model_folder_name(family);
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            candidates.push(parent.join(&folder));
        }
    }
    candidates.push(PathBuf::from("dist").join(&folder));
    candidates.push(PathBuf::from("..").join("dist").join(&folder));
    candidates.push(PathBuf::from(&folder));
    if let Ok(def_dir) = default_model_dir(family) {
        candidates.push(def_dir);
    }

    for cand in candidates {
        if is_model_complete(&cand, family) {
            return Ok(cand);
        }
    }

    if offline {
        let dl_flag = if family.starts_with("libra-") {
            "libra"
        } else {
            family
        };
        bail!(
            "Could not locate {family} model directory (`{folder}`) in --offline mode. Run `tiny-voicebox download --size {dl_flag}` first."
        );
    }

    let target = default_model_dir(family)?;
    ensure_model_downloaded(family, &target, quiet)?;
    Ok(target)
}

fn guess_lang_from_text(text: &str) -> String {
    if text.chars().any(|c| {
        matches!(
            c,
            'á' | 'é' | 'í' | 'ó' | 'ú' | 'ü' | 'ñ' | 'Á' | 'É' | 'Í' | 'Ó' | 'Ú' | 'Ñ' | '¿' | '¡'
        )
    }) {
        "es".to_string()
    } else {
        "en".to_string()
    }
}

fn detect_kitten_lang(
    text: &str,
    lang_arg: &str,
    voice: Option<&str>,
    cfg: &KittenConfig,
    dir: &Path,
) -> Option<String> {
    if lang_arg != "auto" {
        return Some(lang_arg.to_lowercase());
    }
    if voice.is_some() && cfg.resolve_voice(dir, voice, None).is_ok() {
        return None;
    }
    Some(guess_lang_from_text(text))
}

fn read_input_text(args: &Args) -> Result<String> {
    if let Some(ref t) = args.text {
        return Ok(t.clone());
    }
    if let Some(ref path) = args.file {
        return fs::read_to_string(path)
            .with_context(|| format!("Failed to read input file {}", path.display()));
    }
    let mut buf = String::new();
    io::stdin()
        .read_to_string(&mut buf)
        .context("Failed to read input text from stdin")?;
    Ok(buf)
}

pub(crate) enum Engine {
    Kitten(KittenEngine),
    Kokoro(KokoroEngine),
    Libra(Box<LibraEngine>),
    #[cfg(any(target_os = "macos", feature = "cuda"))]
    LibraGpu(Box<LibraGpuEngine>),
}

impl Engine {
    pub(crate) fn sample_rate(&self) -> u32 {
        match self {
            Engine::Kitten(e) => e.cfg.sample_rate,
            Engine::Kokoro(_) => KOKORO_SAMPLE_RATE,
            Engine::Libra(e) => e.cfg.sample_rate,
            #[cfg(any(target_os = "macos", feature = "cuda"))]
            Engine::LibraGpu(e) => e.cfg.sample_rate,
        }
    }

    pub(crate) fn active_lang(&self) -> &str {
        match self {
            Engine::Kitten(e) => e.active_lang(),
            Engine::Kokoro(e) => e.active_lang(),
            Engine::Libra(e) => e.active_lang(),
            #[cfg(any(target_os = "macos", feature = "cuda"))]
            Engine::LibraGpu(e) => e.active_lang(),
        }
    }

    pub(crate) fn active_voice(&self) -> &str {
        match self {
            Engine::Kitten(e) => e.active_voice(),
            Engine::Kokoro(e) => e.active_voice(),
            Engine::Libra(e) => e.active_voice(),
            #[cfg(any(target_os = "macos", feature = "cuda"))]
            Engine::LibraGpu(e) => e.active_voice(),
        }
    }

    pub(crate) fn synthesize(&mut self, text: &str, speed: f32) -> Result<Vec<f32>> {
        match self {
            Engine::Kitten(e) => e.synthesize(text, speed),
            Engine::Kokoro(e) => e.synthesize(text, speed),
            Engine::Libra(e) => e.synthesize(text),
            #[cfg(any(target_os = "macos", feature = "cuda"))]
            Engine::LibraGpu(e) => e.synthesize(text),
        }
    }

    pub(crate) fn synthesize_stream<F>(&mut self, text: &str, speed: f32, on_chunk: F) -> Result<()>
    where
        F: FnMut(&[f32]) -> Result<()>,
    {
        match self {
            Engine::Kitten(e) => e.synthesize_stream(text, speed, on_chunk),
            Engine::Kokoro(e) => e.synthesize_stream(text, speed, on_chunk),
            Engine::Libra(e) => e.synthesize_stream(text, on_chunk),
            #[cfg(any(target_os = "macos", feature = "cuda"))]
            Engine::LibraGpu(e) => e.synthesize_stream(text, on_chunk),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LibraBackendChoice {
    Cpu,
    #[cfg(feature = "ort-cuda")]
    OrtCuda { device_id: usize },
    #[cfg(any(target_os = "macos", feature = "cuda"))]
    CandleGpu(LibraGpuBackend),
}

impl LibraBackendChoice {
    fn is_candle_gpu(&self) -> bool {
        #[cfg(any(target_os = "macos", feature = "cuda"))]
        {
            matches!(self, Self::CandleGpu(_))
        }
        #[cfg(not(any(target_os = "macos", feature = "cuda")))]
        {
            false
        }
    }
}

fn resolve_libra_backend(device: ExecDevice, gpu_id: usize) -> Result<LibraBackendChoice> {
    let _ = gpu_id;
    match device {
        ExecDevice::Cpu => Ok(LibraBackendChoice::Cpu),
        ExecDevice::Metal => {
            #[cfg(target_os = "macos")]
            {
                Ok(LibraBackendChoice::CandleGpu(LibraGpuBackend::Metal))
            }
            #[cfg(not(target_os = "macos"))]
            {
                bail!("--device metal is only supported on macOS");
            }
        }
        ExecDevice::Cuda => {
            #[cfg(feature = "cuda")]
            {
                Ok(LibraBackendChoice::CandleGpu(LibraGpuBackend::Cuda {
                    device_id: gpu_id,
                }))
            }
            #[cfg(all(not(feature = "cuda"), feature = "ort-cuda"))]
            {
                Ok(LibraBackendChoice::OrtCuda { device_id: gpu_id })
            }
            #[cfg(all(not(feature = "cuda"), not(feature = "ort-cuda")))]
            {
                bail!(
                    "--device cuda requires building with CUDA support: `cargo build --release --features cuda --manifest-path tiny-voicebox/Cargo.toml`"
                );
            }
        }
        ExecDevice::Auto => {
            #[cfg(feature = "cuda")]
            if crate::libra_cuda_kernels::cuda_device_available(gpu_id) {
                return Ok(LibraBackendChoice::CandleGpu(LibraGpuBackend::Cuda {
                    device_id: gpu_id,
                }));
            }
            #[cfg(target_os = "macos")]
            {
                Ok(LibraBackendChoice::CandleGpu(LibraGpuBackend::Metal))
            }
            #[cfg(not(target_os = "macos"))]
            {
                Ok(LibraBackendChoice::Cpu)
            }
        }
    }
}

fn resolve_ort_cuda_device(device: ExecDevice, gpu_id: usize) -> Result<Option<usize>> {
    match device {
        ExecDevice::Metal => bail!(
            "--device metal is supported for --model libra (Kitten and Kokoro run on ONNX CPU)"
        ),
        ExecDevice::Cuda => {
            #[cfg(feature = "ort-cuda")]
            {
                Ok(Some(gpu_id))
            }
            #[cfg(not(feature = "ort-cuda"))]
            {
                let _ = gpu_id;
                bail!(
                    "--device cuda for Kitten/Kokoro requires building with `--features ort-cuda` (Kitten and Kokoro already run fast on ONNX CPU; `--features cuda` accelerates Libra-TTS)"
                );
            }
        }
        ExecDevice::Auto | ExecDevice::Cpu => Ok(None),
    }
}

fn resolve_stt_device(device: ExecDevice, gpu_id: usize) -> Result<(candle_core::Device, String)> {
    match device {
        ExecDevice::Cpu => Ok((candle_core::Device::Cpu, "cpu".to_string())),
        ExecDevice::Metal => {
            #[cfg(target_os = "macos")]
            {
                let dev = candle_core::Device::new_metal(0)
                    .context("Failed to initialize Apple Metal device")?;
                Ok((dev, "metal".to_string()))
            }
            #[cfg(not(target_os = "macos"))]
            {
                let _ = gpu_id;
                bail!("--device metal is only supported on macOS");
            }
        }
        ExecDevice::Cuda => {
            #[cfg(feature = "cuda")]
            {
                let dev = candle_core::Device::new_cuda(gpu_id)
                    .with_context(|| format!("Failed to initialize CUDA device {gpu_id}"))?;
                Ok((dev, format!("cuda:{gpu_id}")))
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = gpu_id;
                bail!(
                    "--device cuda requires building with CUDA support: `cargo build --release --features cuda --manifest-path tiny-voicebox/Cargo.toml`"
                );
            }
        }
        ExecDevice::Auto => Ok(default_candle_device(Some(gpu_id))),
    }
}

fn load_stt_engine(
    stt: SttModel,
    stt_dir: Option<PathBuf>,
    device: ExecDevice,
    gpu_id: usize,
    quant: QuantMode,
    offline: bool,
    quiet: bool,
) -> Result<SttEngine> {
    let (dev, label) = resolve_stt_device(device, gpu_id)?;
    match stt {
        SttModel::Whistle => {
            let dir = resolve_or_bootstrap_dir(stt_dir, "whistle", offline, quiet)?;
            Ok(SttEngine::Whistle(Box::new(WhistleStt::load(
                &dir, dev, label,
            )?)))
        }
        SttModel::Cohere => {
            let fam = if quant == QuantMode::Bf16 {
                "cohere-bf16"
            } else {
                "cohere"
            };
            let dir = resolve_or_bootstrap_dir(stt_dir, fam, offline, quiet)?;
            let cq = match quant {
                QuantMode::Q8 => CohereQuant::Q8,
                QuantMode::Bf16 => CohereQuant::Bf16,
            };
            Ok(SttEngine::Cohere(Box::new(CohereStt::load(
                &dir, dev, label, cq, quiet,
            )?)))
        }
        SttModel::Moonshine => {
            let dir = resolve_or_bootstrap_dir(stt_dir, "moonshine", offline, quiet)?;
            Ok(SttEngine::Moonshine(Box::new(MoonshineStt::load(
                &dir, dev, label,
            )?)))
        }
    }
}

fn main() -> Result<()> {
    let args = Args::parse();

    if let Some(cmd) = args.command {
        match cmd {
            Command::Download { size, dir } => {
                let libra_backend = if matches!(size, DownloadTarget::Libra) {
                    resolve_libra_backend(args.device, args.gpu)?
                } else {
                    LibraBackendChoice::Cpu
                };
                let libra_fam = if libra_backend.is_candle_gpu() {
                    if args.quant == QuantMode::Bf16 {
                        "libra-gpu-bf16"
                    } else {
                        "libra-gpu"
                    }
                } else {
                    "libra"
                };
                let cohere_fam = if args.quant == QuantMode::Bf16 {
                    "cohere-bf16"
                } else {
                    "cohere"
                };
                let families: &[&str] = match size {
                    DownloadTarget::Nano => &["nano"],
                    DownloadTarget::Pico => &["pico"],
                    DownloadTarget::Mini => &["mini"],
                    DownloadTarget::Kokoro => &["kokoro"],
                    DownloadTarget::Libra => &[libra_fam],
                    DownloadTarget::Whistle => &["whistle"],
                    DownloadTarget::Cohere => &[cohere_fam],
                    DownloadTarget::Moonshine => &["moonshine"],
                    DownloadTarget::Both => &["nano", "pico"],
                    DownloadTarget::All => &["pico", "nano", "mini", "kokoro"],
                };
                if dir.is_some() && families.len() > 1 {
                    bail!("--dir can only be used with a single --size (pico, nano, mini, kokoro, libra, whistle, cohere, or moonshine)");
                }
                for &fam in families {
                    let target = match &dir {
                        Some(d) => d.clone(),
                        None => default_model_dir(fam)?,
                    };
                    ensure_model_downloaded(fam, &target, args.quiet)?;
                    #[cfg(any(target_os = "macos", feature = "cuda"))]
                    if fam == "libra-gpu" && !target.join(LIBRA_Q8_FILENAME).is_file() {
                        quantize_libra_to_q8(&target, true, args.quiet)?;
                    }
                    if fam == "cohere" && !target.join(COHERE_Q8_FILENAME).is_file() {
                        quantize_cohere_to_q8(&target, true, args.quiet)?;
                    }
                    println!("Ready: {} in {}", model_folder_name(fam), target.display());
                }
                return Ok(());
            }
            Command::Transcribe {
                file,
                stt,
                lang,
                clean,
                timestamps,
                json,
                stt_dir,
            } => {
                if (clean || timestamps) && stt != SttModel::Cohere {
                    bail!(
                        "--clean and --timestamps require `--stt cohere` (Cohere Transcribe 2.0 Nano)"
                    );
                }
                let t_load = Instant::now();
                let engine = load_stt_engine(
                    stt,
                    stt_dir,
                    args.device,
                    args.gpu,
                    args.quant,
                    args.offline,
                    args.quiet,
                )?;
                let load_s = t_load.elapsed().as_secs_f64();

                let pcm = read_wav_mono_16k(&file)?;
                let audio_s = pcm.len() as f64 / 16_000.0;
                let opts = SttOptions {
                    lang: Some(lang),
                    clean,
                    timestamps,
                };
                let t_stt = Instant::now();
                let res = engine.transcribe(&pcm, &opts)?;
                let stt_s = t_stt.elapsed().as_secs_f64();

                if json {
                    println!("{}", serde_json::to_string_pretty(&res)?);
                } else {
                    println!("{}", res.text);
                    if timestamps && !res.words.is_empty() {
                        for w in &res.words {
                            println!("  {:6.2} - {:6.2}  {}", w.start, w.end, w.text);
                        }
                    }
                }
                let _ = io::stdout().flush();
                if !args.quiet {
                    let lang_suffix = res
                        .language
                        .as_deref()
                        .map(|l| format!(" | lang={l}"))
                        .unwrap_or_default();
                    eprintln!(
                        "transcribe: {:.2}s audio in {:.3}s ({:.1}x RT | {}/{}{}, load {:.3}s)",
                        audio_s,
                        stt_s,
                        audio_s / stt_s.max(1e-9),
                        engine.model_label(),
                        engine.backend_label(),
                        lang_suffix,
                        load_s
                    );
                }
                return Ok(());
            }
            Command::Duplex {
                size,
                stt,
                stt_lang,
                clean,
                voice,
                lang,
                speed,
                style,
                pace,
                mcp,
                stdio: _,
                echo,
                no_aec,
                aec_delay_ms,
                vad_threshold,
                barge_in_ms,
                silence_ms,
                stt_dir,
                tts_dir,
            } => {
                if clean && stt != SttModel::Cohere {
                    bail!("--clean requires `--stt cohere` (Cohere Transcribe 2.0 Nano)");
                }
                let mode = if mcp {
                    DuplexMode::Mcp
                } else if echo {
                    DuplexMode::Echo
                } else {
                    DuplexMode::Stdio
                };

                // 1. Load offline STT engine (Whistle 16.9 MB default, Cohere Nano 450M, or Moonshine Tiny)
                let stt_engine = load_stt_engine(
                    stt,
                    stt_dir,
                    args.device,
                    args.gpu,
                    args.quant,
                    args.offline,
                    args.quiet,
                )?;
                let effective_stt_lang = stt_lang.or_else(|| {
                    if lang.eq_ignore_ascii_case("auto") {
                        None
                    } else {
                        Some(lang.clone())
                    }
                });
                let stt_opts = SttOptions {
                    lang: effective_stt_lang,
                    clean,
                    timestamps: false,
                };

                // 2. Load selected TTS engine (defaults to Kitten Pico for ~50ms TTFA)
                let libra_backend = if size == ModelSize::Libra {
                    resolve_libra_backend(args.device, args.gpu)?
                } else {
                    LibraBackendChoice::Cpu
                };
                let ort_cuda_dev = if size != ModelSize::Libra {
                    resolve_ort_cuda_device(args.device, args.gpu)?
                } else {
                    #[cfg(feature = "ort-cuda")]
                    {
                        match libra_backend {
                            LibraBackendChoice::OrtCuda { device_id } => Some(device_id),
                            _ => None,
                        }
                    }
                    #[cfg(not(feature = "ort-cuda"))]
                    {
                        None
                    }
                };
                let family = match size {
                    ModelSize::Nano => "nano",
                    ModelSize::Pico => "pico",
                    ModelSize::Mini => "mini",
                    ModelSize::Kokoro => "kokoro",
                    ModelSize::Libra => {
                        if libra_backend.is_candle_gpu() {
                            if args.quant == QuantMode::Bf16 {
                                "libra-gpu-bf16"
                            } else {
                                "libra-gpu"
                            }
                        } else {
                            "libra"
                        }
                    }
                };
                let tts_label = model_folder_name(family);
                let tts_path = resolve_or_bootstrap_dir(
                    tts_dir.or(args.model_dir.clone()),
                    family,
                    args.offline,
                    args.quiet,
                )?;

                let engine = match size {
                    ModelSize::Libra => match libra_backend {
                        #[cfg(any(target_os = "macos", feature = "cuda"))]
                        LibraBackendChoice::CandleGpu(gpu_backend) => {
                            let quant = match args.quant {
                                QuantMode::Q8 => LibraQuant::Q8,
                                QuantMode::Bf16 => LibraQuant::Bf16,
                            };
                            Engine::LibraGpu(Box::new(LibraGpuEngine::load(
                                &tts_path,
                                voice.as_deref(),
                                &lang,
                                style.as_deref(),
                                pace.as_deref(),
                                args.seed,
                                args.lexicon.as_deref(),
                                gpu_backend,
                                quant,
                                args.quiet,
                            )?))
                        }
                        _ => Engine::Libra(Box::new(LibraEngine::load(
                            &tts_path,
                            voice.as_deref(),
                            &lang,
                            style.as_deref(),
                            pace.as_deref(),
                            args.seed,
                            args.lexicon.as_deref(),
                            ort_cuda_dev,
                            args.quiet,
                        )?)),
                    },
                    ModelSize::Kokoro => Engine::Kokoro(KokoroEngine::load(
                        &tts_path,
                        voice.as_deref(),
                        if lang == "auto" { None } else { Some(lang.as_str()) },
                        args.lexicon.as_deref(),
                        ort_cuda_dev,
                        args.offline,
                        args.quiet,
                    )?),
                    _ => Engine::Kitten(KittenEngine::load(
                        &tts_path,
                        voice.as_deref(),
                        if lang == "auto" { Some("en") } else { Some(lang.as_str()) },
                        args.lexicon.as_deref(),
                        ort_cuda_dev,
                    )?),
                };

                let audio_cfg = DuplexAudioConfig {
                    aec: !no_aec,
                    aec_delay_ms,
                    vad_threshold,
                    barge_in_ms,
                    silence_ms,
                    ..Default::default()
                };
                return run_duplex(
                    mode,
                    engine,
                    tts_label,
                    speed,
                    stt_engine,
                    stt_opts,
                    audio_cfg,
                    args.quiet,
                );
            }
            Command::Skill {
                install,
                global,
                dir,
            } => {
                if install || global || dir.is_some() {
                    let path = install_skill(dir, global)?;
                    println!("Installed tiny-voicebox skill to {}", path.display());
                } else {
                    print!("{SKILL_MD}");
                }
                return Ok(());
            }
            Command::Update {
                check,
                target_version,
                force,
                repo,
            } => {
                if args.offline {
                    bail!("Cannot run `tiny-voicebox update` in --offline mode.");
                }
                return run_update(&UpdateOptions {
                    repo,
                    target_version,
                    check_only: check,
                    force,
                    quiet: args.quiet,
                });
            }
        }
    }

    let libra_backend = if args.size == ModelSize::Libra {
        resolve_libra_backend(args.device, args.gpu)?
    } else {
        LibraBackendChoice::Cpu
    };
    let ort_cuda_dev = if args.size != ModelSize::Libra {
        resolve_ort_cuda_device(args.device, args.gpu)?
    } else {
        #[cfg(feature = "ort-cuda")]
        {
            match libra_backend {
                LibraBackendChoice::OrtCuda { device_id } => Some(device_id),
                _ => None,
            }
        }
        #[cfg(not(feature = "ort-cuda"))]
        {
            None
        }
    };

    let family = match args.size {
        ModelSize::Nano => "nano",
        ModelSize::Pico => "pico",
        ModelSize::Mini => "mini",
        ModelSize::Kokoro => "kokoro",
        ModelSize::Libra => {
            if libra_backend.is_candle_gpu() {
                if args.quant == QuantMode::Bf16 {
                    "libra-gpu-bf16"
                } else {
                    "libra-gpu"
                }
            } else {
                "libra"
            }
        }
    };
    let model_label = match libra_backend {
        #[cfg(any(target_os = "macos", feature = "cuda"))]
        LibraBackendChoice::CandleGpu(b) if args.size == ModelSize::Libra => {
            let q = if args.quant == QuantMode::Bf16 { "bf16" } else { "q8" };
            format!("libra-{}-{q}", b.label())
        }
        #[cfg(feature = "ort-cuda")]
        LibraBackendChoice::OrtCuda { .. } if args.size == ModelSize::Libra => {
            "libra-ort-cuda".to_string()
        }
        _ => {
            let base = model_folder_name(family);
            if ort_cuda_dev.is_some() {
                format!("{base}-cuda")
            } else {
                base
            }
        }
    };
    let model_dir =
        resolve_or_bootstrap_dir(args.model_dir.clone(), family, args.offline, args.quiet)?;

    if args.list {
        if args.size == ModelSize::Libra {
            let cfg = LibraConfig::load(&model_dir)?;
            let mut langs: Vec<String> = cfg
                .languages
                .iter()
                .map(|(code, meta)| format!("{code} ({})", meta.name))
                .collect();
            langs.sort();
            let voices: Vec<String> = cfg
                .voices
                .iter()
                .map(|v| {
                    let def = if v.name == cfg.default_voice { ", default" } else { "" };
                    format!("{} ({}{})", v.name, v.gender, def)
                })
                .collect();
            let mut styles: Vec<&str> = cfg.styles.keys().map(|s| s.as_str()).collect();
            styles.sort_unstable();
            let mut paces: Vec<&str> = cfg.paces.keys().map(|s| s.as_str()).collect();
            paces.sort_unstable();
            println!("model:     {} 0.3B ({})", cfg.name, model_dir.display());
            println!("languages: {}", langs.join(", "));
            println!("voices:    {}", voices.join(", "));
            println!("styles:    {}", styles.join(", "));
            println!("paces:     {} (use with --style)", paces.join(", "));
            println!("tags:      {}", cfg.tags.join(" "));
            return Ok(());
        }
        if args.size == ModelSize::Kokoro {
            println!("model:     Kokoro-82M v1.0 ({})", model_dir.display());
            println!("languages: en es");
            for lg in ["en", "es"] {
                let names: Vec<String> = KOKORO_VOICES
                    .iter()
                    .filter(|v| v.lang == lg)
                    .map(|v| format!("{} ({})", v.key, v.description))
                    .collect();
                println!("voices[{lg}]: {}", names.join(", "));
            }
            return Ok(());
        }
        let cfg = KittenConfig::load(&model_dir)?;
        let avail = cfg.available_languages(&model_dir);
        println!("model:     {} ({})", cfg.name, model_dir.display());
        println!("languages: {}", avail.join(" "));
        for lg in &avail {
            if let Some(vs) = cfg.voices.get(lg) {
                let names: Vec<String> = vs
                    .iter()
                    .map(|v| format!("{} ({})", v.key, v.description))
                    .collect();
                println!("voices[{lg}]: {}", names.join(", "));
            }
        }
        return Ok(());
    }

    let text = read_input_text(&args)?;
    if text.trim().is_empty() {
        bail!("Input text is empty. Pass text as an argument, via --file, or on stdin.");
    }

    let t_load = Instant::now();
    let mut engine = match args.size {
        ModelSize::Libra => {
            if (args.speed - 1.0).abs() > 1e-3 && !args.quiet {
                eprintln!(
                    "note: --speed is ignored by Libra-TTS (use --style <STYLE> --pace slow|fast)"
                );
            }
            match libra_backend {
                #[cfg(any(target_os = "macos", feature = "cuda"))]
                LibraBackendChoice::CandleGpu(gpu_backend) => {
                    let quant = match args.quant {
                        QuantMode::Q8 => LibraQuant::Q8,
                        QuantMode::Bf16 => LibraQuant::Bf16,
                    };
                    Engine::LibraGpu(Box::new(LibraGpuEngine::load(
                        &model_dir,
                        args.voice.as_deref(),
                        &args.lang,
                        args.style.as_deref(),
                        args.pace.as_deref(),
                        args.seed,
                        args.lexicon.as_deref(),
                        gpu_backend,
                        quant,
                        args.quiet,
                    )?))
                }
                _ => Engine::Libra(Box::new(LibraEngine::load(
                    &model_dir,
                    args.voice.as_deref(),
                    &args.lang,
                    args.style.as_deref(),
                    args.pace.as_deref(),
                    args.seed,
                    args.lexicon.as_deref(),
                    ort_cuda_dev,
                    args.quiet,
                )?)),
            }
        }
        ModelSize::Kokoro => {
            let resolved_lang = if args.lang != "auto" {
                Some(args.lang.to_lowercase())
            } else if args.voice.is_some() {
                None
            } else {
                Some(guess_lang_from_text(&text))
            };
            Engine::Kokoro(KokoroEngine::load(
                &model_dir,
                args.voice.as_deref(),
                resolved_lang.as_deref(),
                args.lexicon.as_deref(),
                ort_cuda_dev,
                args.offline,
                args.quiet,
            )?)
        }
        _ => {
            let cfg = KittenConfig::load(&model_dir)?;
            let resolved_lang =
                detect_kitten_lang(&text, &args.lang, args.voice.as_deref(), &cfg, &model_dir);
            Engine::Kitten(KittenEngine::load(
                &model_dir,
                args.voice.as_deref(),
                resolved_lang.as_deref(),
                args.lexicon.as_deref(),
                ort_cuda_dev,
            )?)
        }
    };
    let load_secs = t_load.elapsed().as_secs_f64();

    if let Some(iters) = args.benchmark {
        let n = iters.max(1);
        let mut times = Vec::with_capacity(n);
        let mut last_audio_s = 0.0f64;
        for run in 0..n {
            let t0 = Instant::now();
            let samples = engine.synthesize(&text, args.speed)?;
            let dt = t0.elapsed().as_secs_f64();
            last_audio_s = samples.len() as f64 / engine.sample_rate() as f64;
            times.push(dt);
            if !args.quiet {
                eprintln!(
                    "  run {}/{}: {:.2}s audio in {:.3}s = {:.1}x RT",
                    run + 1,
                    n,
                    last_audio_s,
                    dt,
                    last_audio_s / dt.max(1e-9)
                );
            }
        }
        times.sort_by(|a, b| a.total_cmp(b));
        let median = times[times.len() / 2];
        let mean = times.iter().sum::<f64>() / times.len() as f64;
        println!(
            "benchmark ({model_label}/{}/{}, load {:.3}s, {} runs): {:.2}s audio | median {:.3}s ({:.1}x RT) | mean {:.3}s ({:.1}x RT)",
            engine.active_lang(),
            engine.active_voice(),
            load_secs,
            n,
            last_audio_s,
            median,
            last_audio_s / median.max(1e-9),
            mean,
            last_audio_s / mean.max(1e-9)
        );
        return Ok(());
    }

    let stdout_pcm = args
        .output
        .as_deref()
        .map(|p| p == Path::new("-"))
        .unwrap_or(false);
    let do_play = args.play || (args.stream && args.output.is_none());
    let realtime_capable =
        args.size != ModelSize::Libra || libra_backend != LibraBackendChoice::Cpu;
    let use_stream =
        stdout_pcm || (do_play && !args.no_stream && (args.stream || realtime_capable));

    if use_stream {
        let sample_rate = engine.sample_rate();
        let save_wav_path: Option<PathBuf> = if stdout_pcm {
            None
        } else {
            args.output.clone()
        };
        let mut player = if do_play {
            Some(StreamingPlayer::new(sample_rate)?)
        } else {
            None
        };
        let stdout = io::stdout();
        let mut pcm_out = if stdout_pcm {
            Some(BufWriter::new(stdout.lock()))
        } else {
            None
        };
        let mut recorded: Vec<f32> = Vec::new();
        let mut total_samples: usize = 0;
        let mut ttfa_secs: Option<f64> = None;

        let t_syn = Instant::now();
        engine.synthesize_stream(&text, args.speed, |chunk| {
            if chunk.is_empty() {
                return Ok(());
            }
            if ttfa_secs.is_none() {
                ttfa_secs = Some(t_syn.elapsed().as_secs_f64());
            }
            total_samples += chunk.len();
            if save_wav_path.is_some() {
                recorded.extend_from_slice(chunk);
            }
            if let Some(ref mut w) = pcm_out {
                write_pcm16_le(w, chunk)?;
                w.flush()?;
            }
            if let Some(ref mut p) = player {
                p.push(chunk)?;
            }
            Ok(())
        })?;
        let syn_secs = t_syn.elapsed().as_secs_f64();

        if let Some(ref mut w) = pcm_out {
            w.flush()?;
        }
        if let Some(ref out) = save_wav_path {
            write_wav_pcm16(out, &recorded, sample_rate)?;
        }
        if let Some(p) = player {
            p.finish()?;
        }

        if !args.quiet {
            let audio_secs = total_samples as f64 / sample_rate as f64;
            let ttfa = ttfa_secs.unwrap_or(syn_secs);
            let target_label = match (&save_wav_path, stdout_pcm, do_play) {
                (Some(p), false, true) => format!("{} + speakers (stream)", p.display()),
                (None, true, true) => format!("stdout (pcm s16le {sample_rate}Hz) + speakers"),
                (None, true, false) => format!("stdout (pcm s16le {sample_rate}Hz)"),
                _ => "speakers (stream)".to_string(),
            };
            eprintln!(
                "{}: {:.2}s audio in {:.3}s ({:.1}x RT | ttfa {:.3}s | {model_label}/{}/{}, load {:.3}s)",
                target_label,
                audio_secs,
                syn_secs,
                audio_secs / syn_secs.max(1e-9),
                ttfa,
                engine.active_lang(),
                engine.active_voice(),
                load_secs
            );
        }
        return Ok(());
    }

    let t_syn = Instant::now();
    let samples = engine.synthesize(&text, args.speed)?;
    let syn_secs = t_syn.elapsed().as_secs_f64();
    let audio_secs = samples.len() as f64 / engine.sample_rate() as f64;

    let saved_path: Option<PathBuf> = if let Some(ref out) = args.output {
        write_wav_pcm16(out, &samples, engine.sample_rate())?;
        Some(out.clone())
    } else if !do_play {
        let default_out = PathBuf::from("tiny-voicebox.wav");
        write_wav_pcm16(&default_out, &samples, engine.sample_rate())?;
        Some(default_out)
    } else {
        None
    };

    if !args.quiet {
        let target_label = match &saved_path {
            Some(p) => p.display().to_string(),
            None => "speakers".to_string(),
        };
        eprintln!(
            "{}: {:.2}s audio in {:.3}s ({:.1}x RT | {model_label}/{}/{}, load {:.3}s)",
            target_label,
            audio_secs,
            syn_secs,
            audio_secs / syn_secs.max(1e-9),
            engine.active_lang(),
            engine.active_voice(),
            load_secs
        );
    }

    if do_play {
        if let Some(ref p) = saved_path {
            play_wav_file(p)?;
        } else {
            play_audio(&samples, engine.sample_rate())?;
        }
    }

    Ok(())
}
