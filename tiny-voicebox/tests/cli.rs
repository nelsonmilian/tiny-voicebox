use std::path::PathBuf;
use std::process::Command;

fn bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_tiny-voicebox"))
}

fn dist_dir(sub: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .join("dist")
        .join(sub)
}

#[test]
fn skill_prints_and_installs() {
    let out = Command::new(bin())
        .arg("skill")
        .output()
        .expect("run tiny-voicebox skill");
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("name: tiny-voicebox"));
    assert!(stdout.contains("tiny-voicebox --play"));

    let tmp =
        std::env::temp_dir().join(format!("tiny-voicebox-skill-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let inst = Command::new(bin())
        .args(["skill", "--install", "--dir"])
        .arg(&tmp)
        .output()
        .expect("run tiny-voicebox skill --install");
    assert!(inst.status.success());
    let installed = tmp.join("tiny-voicebox").join("SKILL.md");
    assert!(installed.is_file());
    let content = std::fs::read_to_string(&installed).unwrap();
    assert!(content.contains("name: tiny-voicebox"));
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn list_shows_nano_and_pico_voices() {
    for (size, folder) in [("nano", "kitten-nano"), ("pico", "kitten-pico")] {
        let dir = dist_dir(folder);
        if !dir.join("config.json").is_file() {
            continue;
        }
        let out = Command::new(bin())
            .args(["--offline", "--size", size, "--model-dir"])
            .arg(&dir)
            .arg("--list")
            .output()
            .expect("run tiny-voicebox --list");
        assert!(out.status.success());
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(stdout.contains("eleanor"));
        assert!(stdout.contains("sofia"));
    }
}

fn assert_valid_wav(path: &std::path::Path) {
    let bytes = std::fs::read(path).expect("read generated wav");
    assert!(bytes.len() > 44 + 4800, "WAV too small: {} bytes", bytes.len());
    assert_eq!(&bytes[0..4], b"RIFF");
    assert_eq!(&bytes[8..12], b"WAVE");
    let sr = u32::from_le_bytes(bytes[24..28].try_into().unwrap());
    assert_eq!(sr, 24_000);
    let samples: Vec<i16> = bytes[44..]
        .chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]))
        .collect();
    let peak = samples.iter().map(|s| s.unsigned_abs()).max().unwrap_or(0);
    assert!(peak > 1000, "Audio appears silent (peak={peak})");
}

#[test]
fn synthesize_nano_and_pico_en_es() {
    for (size, folder) in [("nano", "kitten-nano"), ("pico", "kitten-pico")] {
        let model = dist_dir(folder);
        if !model.join("config.json").is_file() {
            continue;
        }
        for (lg, voice, text) in [
            ("en", "eleanor", "Hello from Tiny Voicebox running offline in Rust."),
            ("es", "sofia", "Hola, buenos días desde Tiny Voicebox."),
        ] {
            let wav = std::env::temp_dir().join(format!(
                "tiny-voicebox-{size}-{lg}-{}.wav",
                std::process::id()
            ));
            let _ = std::fs::remove_file(&wav);
            let out = Command::new(bin())
                .args(["--offline", "--size", size, "--model-dir"])
                .arg(&model)
                .args(["-v", voice, "-l", lg, "-q", text, "-o"])
                .arg(&wav)
                .output()
                .expect("run tiny-voicebox synthesis");
            assert!(
                out.status.success(),
                "{size}/{lg} failed: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            assert_valid_wav(&wav);
            let _ = std::fs::remove_file(&wav);
        }
    }
}

#[test]
fn help_lists_cuda_device_and_gpu_flags() {
    let out = Command::new(bin())
        .arg("--help")
        .output()
        .expect("run tiny-voicebox --help");
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("--device"));
    assert!(stdout.contains("cuda"));
    assert!(stdout.contains("--gpu"));
}

#[cfg(not(target_os = "macos"))]
#[test]
fn metal_device_rejected_outside_macos() {
    let out = Command::new(bin())
        .args(["--offline", "--model", "libra", "--device", "metal", "hello"])
        .output()
        .expect("run tiny-voicebox --device metal");
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("only supported on macOS"),
        "unexpected stderr: {stderr}"
    );
}

#[cfg(all(not(feature = "cuda"), not(feature = "ort-cuda")))]
#[test]
fn cuda_device_hints_feature_flag_when_not_compiled() {
    let out = Command::new(bin())
        .args(["--offline", "--model", "libra", "--device", "cuda", "hello"])
        .output()
        .expect("run tiny-voicebox --device cuda");
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("--features cuda"),
        "unexpected stderr: {stderr}"
    );
}

#[test]
fn help_lists_streaming_flags() {
    let out = Command::new(bin())
        .arg("--help")
        .output()
        .expect("run tiny-voicebox --help");
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("--stream"));
    assert!(stdout.contains("--no-stream"));
}

#[test]
fn stream_stdout_pcm_matches_wav_payload() {
    let model = dist_dir("kitten-pico");
    if !model.join("config.json").is_file() {
        return;
    }
    let text = "Hello streaming from Tiny Voicebox. Second sentence arrives right behind it.";
    let wav = std::env::temp_dir().join(format!(
        "tiny-voicebox-stream-ref-{}.wav",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&wav);

    let ref_out = Command::new(bin())
        .args(["--offline", "--size", "pico", "--model-dir"])
        .arg(&model)
        .args(["-v", "eleanor", "-l", "en", "-q", text, "-o"])
        .arg(&wav)
        .output()
        .expect("run reference wav synthesis");
    assert!(
        ref_out.status.success(),
        "reference wav failed: {}",
        String::from_utf8_lossy(&ref_out.stderr)
    );
    let wav_bytes = std::fs::read(&wav).expect("read ref wav");
    let _ = std::fs::remove_file(&wav);
    assert!(wav_bytes.len() > 44 + 4800);

    let pcm_out = Command::new(bin())
        .args(["--offline", "--size", "pico", "--model-dir"])
        .arg(&model)
        .args(["-v", "eleanor", "-l", "en", "-q", text, "-o", "-"])
        .output()
        .expect("run stdout pcm streaming");
    assert!(
        pcm_out.status.success(),
        "stdout pcm failed: {}",
        String::from_utf8_lossy(&pcm_out.stderr)
    );
    assert_eq!(
        pcm_out.stdout.len(),
        wav_bytes.len() - 44,
        "PCM byte length should exactly match WAV data payload"
    );
    assert_eq!(pcm_out.stdout.len() % 2, 0);
    let peak = pcm_out
        .stdout
        .chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]).unsigned_abs())
        .max()
        .unwrap_or(0);
    assert!(peak > 1000, "Streamed PCM appears silent (peak={peak})");
}

#[test]
fn help_lists_duplex_and_transcribe_subcommands() {
    let out = Command::new(bin())
        .arg("--help")
        .output()
        .expect("run tiny-voicebox --help");
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("duplex"));
    assert!(stdout.contains("transcribe"));

    let d_help = Command::new(bin())
        .args(["duplex", "--help"])
        .output()
        .expect("run tiny-voicebox duplex --help");
    assert!(d_help.status.success());
    let d_out = String::from_utf8_lossy(&d_help.stdout);
    assert!(d_out.contains("--mcp"));
    assert!(d_out.contains("--stdio"));
    assert!(d_out.contains("--echo"));
    assert!(d_out.contains("--no-aec"));
    assert!(d_out.contains("--stt"));

    let t_help = Command::new(bin())
        .args(["transcribe", "--help"])
        .output()
        .expect("run tiny-voicebox transcribe --help");
    assert!(t_help.status.success());
    let t_out = String::from_utf8_lossy(&t_help.stdout);
    assert!(t_out.contains("--stt"));
    assert!(t_out.contains("whistle"));
    assert!(t_out.contains("cohere"));
    assert!(t_out.contains("moonshine"));
    assert!(t_out.contains("--clean"));
    assert!(t_out.contains("--timestamps"));
    assert!(t_out.contains("--json"));

    let u_help = Command::new(bin())
        .args(["update", "--help"])
        .output()
        .expect("run tiny-voicebox update --help");
    assert!(u_help.status.success());
    let u_out = String::from_utf8_lossy(&u_help.stdout);
    assert!(u_out.contains("--check"));
    assert!(u_out.contains("--version"));
    assert!(u_out.contains("--force"));
    assert!(u_out.contains("--repo"));

    let u_off = Command::new(bin())
        .args(["--offline", "update"])
        .output()
        .expect("run tiny-voicebox --offline update");
    assert!(!u_off.status.success());
    assert!(String::from_utf8_lossy(&u_off.stderr).contains("--offline"));
}
