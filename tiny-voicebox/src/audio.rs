//! WAV PCM-16 writer and direct speaker playback (`--play`).

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{bail, Context, Result};

/// Write mono float32 samples in `[-1.0, 1.0]` as standard 16-bit PCM WAV.
pub fn write_wav_pcm16(path: &Path, samples: &[f32], sample_rate: u32) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .with_context(|| format!("Failed to create directory {}", parent.display()))?;
        }
    }
    let file = File::create(path)
        .with_context(|| format!("Failed to create WAV file {}", path.display()))?;
    let mut w = BufWriter::new(file);

    let num_channels: u16 = 1;
    let bits_per_sample: u16 = 16;
    let block_align: u16 = num_channels * (bits_per_sample / 8);
    let byte_rate: u32 = sample_rate * (block_align as u32);
    let data_bytes: u32 = (samples.len() * 2)
        .try_into()
        .context("Audio too long for standard 32-bit WAV header")?;
    let riff_size: u32 = 36 + data_bytes;

    w.write_all(b"RIFF")?;
    w.write_all(&riff_size.to_le_bytes())?;
    w.write_all(b"WAVE")?;
    w.write_all(b"fmt ")?;
    w.write_all(&16u32.to_le_bytes())?;
    w.write_all(&1u16.to_le_bytes())?;
    w.write_all(&num_channels.to_le_bytes())?;
    w.write_all(&sample_rate.to_le_bytes())?;
    w.write_all(&byte_rate.to_le_bytes())?;
    w.write_all(&block_align.to_le_bytes())?;
    w.write_all(&bits_per_sample.to_le_bytes())?;
    w.write_all(b"data")?;
    w.write_all(&data_bytes.to_le_bytes())?;

    for &s in samples {
        let clamped = s.clamp(-1.0, 1.0);
        let q = (clamped * 32767.0).round() as i16;
        w.write_all(&q.to_le_bytes())?;
    }
    w.flush()?;
    Ok(())
}

/// Play float32 audio directly through the system speakers via the native OS audio player.
pub fn play_audio(samples: &[f32], sample_rate: u32) -> Result<()> {
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let tmp_path =
        std::env::temp_dir().join(format!("tiny-voicebox-play-{}-{ts}.wav", std::process::id()));
    write_wav_pcm16(&tmp_path, samples, sample_rate)?;

    let res = play_wav_file(&tmp_path);
    let _ = fs::remove_file(&tmp_path);
    res
}

pub fn play_wav_file(path: &Path) -> Result<()> {
    #[cfg(target_os = "macos")]
    {
        let status = Command::new("afplay")
            .arg(path)
            .status()
            .context("Failed to run macOS `afplay` for audio playback")?;
        if !status.success() {
            bail!("afplay exited with status {status}");
        }
        Ok(())
    }

    #[cfg(target_os = "linux")]
    {
        use std::process::Stdio;
        for (bin, args) in [
            ("pw-play", vec![path.as_os_str()]),
            ("paplay", vec![path.as_os_str()]),
            ("aplay", vec!["-q".as_ref(), path.as_os_str()]),
            (
                "ffplay",
                vec![
                    "-nodisp".as_ref(),
                    "-autoexit".as_ref(),
                    "-loglevel".as_ref(),
                    "quiet".as_ref(),
                    path.as_os_str(),
                ],
            ),
        ] {
            if let Ok(status) = Command::new(bin)
                .args(&args)
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
            {
                if status.success() {
                    return Ok(());
                }
            }
        }
        bail!("Could not play audio: install `pw-play`, `paplay`, `aplay`, or `ffplay`");
    }

    #[cfg(target_os = "windows")]
    {
        let script = format!(
            "(New-Object Media.SoundPlayer '{}').PlaySync()",
            path.display().to_string().replace('\'', "''")
        );
        let status = Command::new("powershell")
            .args(["-NoProfile", "-Command", &script])
            .status()
            .context("Failed to launch PowerShell SoundPlayer")?;
        if !status.success() {
            bail!("PowerShell SoundPlayer exited with status {status}");
        }
        Ok(())
    }
}
