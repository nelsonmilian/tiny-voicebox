mod audio;
mod download;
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
mod skill;

use std::fs;
use std::io::{self, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand, ValueEnum};

use crate::audio::{play_audio, play_wav_file, write_pcm16_le, write_wav_pcm16, StreamingPlayer};
use crate::download::{
    default_model_dir, ensure_model_downloaded, is_model_complete, model_folder_name,
};
use crate::kitten::{KittenConfig, KittenEngine};
use crate::kokoro::{KokoroEngine, KOKORO_SAMPLE_RATE, KOKORO_VOICES};
use crate::libra::{LibraConfig, LibraEngine};
#[cfg(any(target_os = "macos", feature = "cuda"))]
use crate::libra_gpu::{
    quantize_libra_to_q8, LibraGpuBackend, LibraGpuEngine, LibraQuant, LIBRA_Q8_FILENAME,
};
use crate::skill::{install_skill, SKILL_MD};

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
    /// Both Nano and Pico (~43 MB total)
    Both,
    /// Lightweight & mid models: Pico, Nano, Mini, and Kokoro (~237 MB; pass --size libra separately for Libra-TTS)
    All,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Download (or verify) TTS model weights from Hugging Face
    Download {
        /// Which model to download (default: nano; options: pico, nano, mini, kokoro, libra, both, all)
        #[arg(short = 's', long, alias = "model", value_enum, default_value_t = DownloadTarget::Nano)]
        size: DownloadTarget,
        /// Custom output directory (defaults to ~/.local/share/tiny-voicebox/<model>)
        #[arg(short, long)]
        dir: Option<PathBuf>,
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
    #[arg(long)]
    offline: bool,

    /// List installed languages and voices and exit
    #[arg(long)]
    list: bool,

    /// Run synthesis N times and report latency and real-time factor (x RT)
    #[arg(long)]
    benchmark: Option<usize>,

    /// Suppress timing summary on stderr
    #[arg(short, long)]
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

enum Engine {
    Kitten(KittenEngine),
    Kokoro(KokoroEngine),
    Libra(Box<LibraEngine>),
    #[cfg(any(target_os = "macos", feature = "cuda"))]
    LibraGpu(Box<LibraGpuEngine>),
}

impl Engine {
    fn sample_rate(&self) -> u32 {
        match self {
            Engine::Kitten(e) => e.cfg.sample_rate,
            Engine::Kokoro(_) => KOKORO_SAMPLE_RATE,
            Engine::Libra(e) => e.cfg.sample_rate,
            #[cfg(any(target_os = "macos", feature = "cuda"))]
            Engine::LibraGpu(e) => e.cfg.sample_rate,
        }
    }

    fn active_lang(&self) -> &str {
        match self {
            Engine::Kitten(e) => e.active_lang(),
            Engine::Kokoro(e) => e.active_lang(),
            Engine::Libra(e) => e.active_lang(),
            #[cfg(any(target_os = "macos", feature = "cuda"))]
            Engine::LibraGpu(e) => e.active_lang(),
        }
    }

    fn active_voice(&self) -> &str {
        match self {
            Engine::Kitten(e) => e.active_voice(),
            Engine::Kokoro(e) => e.active_voice(),
            Engine::Libra(e) => e.active_voice(),
            #[cfg(any(target_os = "macos", feature = "cuda"))]
            Engine::LibraGpu(e) => e.active_voice(),
        }
    }

    fn synthesize(&mut self, text: &str, speed: f32) -> Result<Vec<f32>> {
        match self {
            Engine::Kitten(e) => e.synthesize(text, speed),
            Engine::Kokoro(e) => e.synthesize(text, speed),
            Engine::Libra(e) => e.synthesize(text),
            #[cfg(any(target_os = "macos", feature = "cuda"))]
            Engine::LibraGpu(e) => e.synthesize(text),
        }
    }

    fn synthesize_stream<F>(&mut self, text: &str, speed: f32, on_chunk: F) -> Result<()>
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
                let families: &[&str] = match size {
                    DownloadTarget::Nano => &["nano"],
                    DownloadTarget::Pico => &["pico"],
                    DownloadTarget::Mini => &["mini"],
                    DownloadTarget::Kokoro => &["kokoro"],
                    DownloadTarget::Libra => &[libra_fam],
                    DownloadTarget::Both => &["nano", "pico"],
                    DownloadTarget::All => &["pico", "nano", "mini", "kokoro"],
                };
                if dir.is_some() && families.len() > 1 {
                    bail!("--dir can only be used with a single --size (pico, nano, mini, kokoro, or libra)");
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
                    println!("Ready: {} in {}", model_folder_name(fam), target.display());
                }
                return Ok(());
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
