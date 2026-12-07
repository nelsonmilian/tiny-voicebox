mod audio;
mod download;
mod kitten;
mod kitten_g2p;
mod skill;

use std::fs;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand, ValueEnum};

use crate::audio::{play_audio, play_wav_file, write_wav_pcm16};
use crate::download::{default_model_dir, ensure_model_downloaded, is_model_complete};
use crate::kitten::{KittenConfig, KittenEngine};
use crate::skill::{install_skill, SKILL_MD};

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum ModelSize {
    /// Kitten-TTS 2 Nano (17M params, 8.8 MB/lang INT4, higher voice quality)
    Nano,
    /// Kitten-TTS 2 Pico (7.2M params, 4.0 MB/lang INT4, ultra-tiny & fastest)
    Pico,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum DownloadTarget {
    /// Kitten-TTS 2 Nano (~28 MB EN+ES INT4)
    Nano,
    /// Kitten-TTS 2 Pico (~15 MB EN+ES INT4)
    Pico,
    /// Both Nano and Pico (~43 MB total)
    Both,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Download (or verify) Kitten-TTS 2 EN+ES INT4 weights from Hugging Face
    Download {
        /// Which model size to download (default: nano)
        #[arg(short = 's', long, value_enum, default_value_t = DownloadTarget::Nano)]
        size: DownloadTarget,
        /// Custom output directory (defaults to ~/.local/share/tiny-voicebox/kitten-{nano,pico})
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
    about = "Tiny, ultra-low-RAM offline English & Spanish TTS CLI powered by Kitten-TTS 2 (Rust + ONNX)"
)]
struct Args {
    #[command(subcommand)]
    command: Option<Command>,

    /// Model size: nano (17M, default) or pico (7.2M)
    #[arg(short = 's', long, value_enum, env = "TINY_VOICEBOX_SIZE", default_value_t = ModelSize::Nano)]
    size: ModelSize,

    /// Input text to synthesize (if omitted and --file not set, reads stdin)
    #[arg(value_name = "TEXT")]
    text: Option<String>,

    /// Read input text from a UTF-8 file
    #[arg(short, long)]
    file: Option<PathBuf>,

    /// Output WAV file path (defaults to tiny-voicebox.wav unless --play is used alone)
    #[arg(short, long)]
    output: Option<PathBuf>,

    /// Play generated speech directly through the system speakers
    #[arg(short, long)]
    play: bool,

    /// Voice name (default: eleanor for en, sofia for es). Use --list to see all voices
    #[arg(short, long)]
    voice: Option<String>,

    /// Language code (en, es, or auto)
    #[arg(short, long, default_value = "auto")]
    lang: String,

    /// Speech speed multiplier (default: 1.0, >1.0 faster)
    #[arg(long, default_value_t = 1.0)]
    speed: f32,

    /// Path to model directory containing config.json, vocab.json, g2p/cmu_misaki_us.json, and ONNX weights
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

fn has_kitten_files(p: &Path) -> bool {
    p.join("config.json").is_file()
        && p.join("vocab.json").is_file()
        && p.join("g2p").join("cmu_misaki_us.json").is_file()
}

fn resolve_or_bootstrap_dir(
    explicit: Option<PathBuf>,
    family: &str,
    offline: bool,
    quiet: bool,
) -> Result<PathBuf> {
    if let Some(p) = explicit {
        if has_kitten_files(&p) {
            return Ok(p);
        }
        if offline {
            bail!(
                "Model directory {} is missing required files (pass without --offline or run `tiny-voicebox download`)",
                p.display()
            );
        }
        ensure_model_downloaded(family, &p, quiet)?;
        return Ok(p);
    }

    let folder = format!("kitten-{family}");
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
        bail!(
            "Could not locate Kitten-TTS 2 {family} model directory (`{folder}`) in --offline mode. Run `tiny-voicebox download --size {family}` first."
        );
    }

    let target = default_model_dir(family)?;
    ensure_model_downloaded(family, &target, quiet)?;
    Ok(target)
}

fn detect_lang(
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
    if text.chars().any(|c| {
        matches!(
            c,
            'á' | 'é' | 'í' | 'ó' | 'ú' | 'ü' | 'ñ' | 'Á' | 'É' | 'Í' | 'Ó' | 'Ú' | 'Ñ' | '¿' | '¡'
        )
    }) {
        return Some("es".to_string());
    }
    Some("en".to_string())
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

fn main() -> Result<()> {
    let args = Args::parse();

    if let Some(cmd) = args.command {
        match cmd {
            Command::Download { size, dir } => {
                let families: &[&str] = match size {
                    DownloadTarget::Nano => &["nano"],
                    DownloadTarget::Pico => &["pico"],
                    DownloadTarget::Both => &["nano", "pico"],
                };
                if dir.is_some() && families.len() > 1 {
                    bail!("--dir can only be used with a single --size (nano or pico), not both");
                }
                for &fam in families {
                    let target = match &dir {
                        Some(d) => d.clone(),
                        None => default_model_dir(fam)?,
                    };
                    ensure_model_downloaded(fam, &target, args.quiet)?;
                    println!("Ready: kitten-{fam} in {}", target.display());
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

    let family = match args.size {
        ModelSize::Nano => "nano",
        ModelSize::Pico => "pico",
    };
    let model_dir = resolve_or_bootstrap_dir(args.model_dir.clone(), family, args.offline, args.quiet)?;
    let cfg = KittenConfig::load(&model_dir)?;

    if args.list {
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

    let resolved_lang = detect_lang(&text, &args.lang, args.voice.as_deref(), &cfg, &model_dir);

    let t_load = Instant::now();
    let mut engine = KittenEngine::load(&model_dir, args.voice.as_deref(), resolved_lang.as_deref())?;
    let load_secs = t_load.elapsed().as_secs_f64();

    if let Some(iters) = args.benchmark {
        let n = iters.max(1);
        let mut times = Vec::with_capacity(n);
        let mut last_audio_s = 0.0f64;
        for run in 0..n {
            let t0 = Instant::now();
            let samples = engine.synthesize(&text, args.speed)?;
            let dt = t0.elapsed().as_secs_f64();
            last_audio_s = samples.len() as f64 / engine.cfg.sample_rate as f64;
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
            "benchmark (kitten-{family}/{}/{}, load {:.3}s, {} runs): {:.2}s audio | median {:.3}s ({:.1}x RT) | mean {:.3}s ({:.1}x RT)",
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

    let t_syn = Instant::now();
    let samples = engine.synthesize(&text, args.speed)?;
    let syn_secs = t_syn.elapsed().as_secs_f64();
    let audio_secs = samples.len() as f64 / engine.cfg.sample_rate as f64;

    let saved_path: Option<PathBuf> = if let Some(ref out) = args.output {
        write_wav_pcm16(out, &samples, engine.cfg.sample_rate)?;
        Some(out.clone())
    } else if !args.play {
        let default_out = PathBuf::from("tiny-voicebox.wav");
        write_wav_pcm16(&default_out, &samples, engine.cfg.sample_rate)?;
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
            "{}: {:.2}s audio in {:.3}s ({:.1}x RT | kitten-{family}/{}/{}, load {:.3}s)",
            target_label,
            audio_secs,
            syn_secs,
            audio_secs / syn_secs.max(1e-9),
            engine.active_lang(),
            engine.active_voice(),
            load_secs
        );
    }

    if args.play {
        if let Some(ref p) = saved_path {
            play_wav_file(p)?;
        } else {
            play_audio(&samples, engine.cfg.sample_rate)?;
        }
    }

    Ok(())
}
