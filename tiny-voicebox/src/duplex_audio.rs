//! Full-duplex audio engine: simultaneous microphone capture & interruptible speaker playback
//! (`cpal 0.18`) paired with pure-Rust WebRTC AEC3 echo cancellation, noise suppression,
//! AGC2, and neural RNN VAD (`sonora` + `sonora-agc2`).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use anyhow::{anyhow, bail, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, Sample, SampleFormat, SizedSample, Stream, StreamConfig};
use sonora::config::{
    AdaptiveDigital, EchoCanceller, GainController2, HighPassFilter, NoiseSuppression,
    NoiseSuppressionLevel,
};
use sonora::{AudioProcessing, Config as ApmConfig, StreamConfig as ApmStreamConfig};
use sonora_agc2::vad_wrapper::VoiceActivityDetectorWrapper;

pub const DSP_SAMPLE_RATE: u32 = 16_000;
const FRAME_SAMPLES_10MS: usize = 160; // 10 ms at 16 kHz
const PRE_ROLL_FRAMES: usize = 25; // 250 ms pre-roll so the first syllable is never clipped
const MAX_UTTERANCE_FRAMES: usize = 2500; // 25 s hard cap per turn

#[derive(Debug, Clone)]
pub struct DuplexAudioConfig {
    /// Enable WebRTC AEC3 acoustic echo cancellation (disable only with closed headphones).
    pub aec: bool,
    /// Estimated speaker-to-mic acoustic+buffer delay in ms (default: 40 ms).
    pub aec_delay_ms: i32,
    /// Neural RNN VAD speech probability threshold in `[0.0, 1.0]` when idle (default: 0.55).
    pub vad_threshold: f32,
    /// Minimum RMS amplitude (post-AEC/NS) to count as speech (default: 0.008).
    pub min_rms: f32,
    /// Sustained speech duration (ms) to trigger speech_start when idle (default: 120 ms).
    pub speech_start_ms: u32,
    /// Sustained speech duration (ms) while TTS is playing to trigger barge-in (default: 220 ms).
    pub barge_in_ms: u32,
    /// Trailing silence (ms) after speech to finalize an utterance (default: 550 ms).
    pub silence_ms: u32,
    /// Minimum total voiced duration (ms) required before sending to STT (default: 180 ms).
    pub min_speech_ms: u32,
}

impl Default for DuplexAudioConfig {
    fn default() -> Self {
        Self {
            aec: true,
            aec_delay_ms: 40,
            vad_threshold: 0.55,
            min_rms: 0.008,
            speech_start_ms: 120,
            barge_in_ms: 220,
            silence_ms: 550,
            min_speech_ms: 180,
        }
    }
}

#[derive(Debug)]
pub enum AudioEvent {
    SpeechStart,
    BargeIn,
    Utterance {
        pcm_16k: Vec<f32>,
        duration_ms: u64,
    },
}

// --------------------------------------------------------------------------- Stateful Resampler

/// Continuous fractional-phase linear resampler (zero boundary clicks across callbacks).
pub struct StreamResampler {
    src_sr: u32,
    dst_sr: u32,
    step: f64,
    phase: f64,
    prev: f32,
    has_prev: bool,
}

impl StreamResampler {
    pub fn new(src_sr: u32, dst_sr: u32) -> Self {
        Self {
            src_sr,
            dst_sr,
            step: if dst_sr > 0 {
                (src_sr as f64) / (dst_sr as f64)
            } else {
                1.0
            },
            phase: 0.0,
            prev: 0.0,
            has_prev: false,
        }
    }

    pub fn push(&mut self, input: &[f32], out: &mut Vec<f32>) {
        if input.is_empty() {
            return;
        }
        if self.src_sr == self.dst_sr {
            out.extend_from_slice(input);
            return;
        }
        let n = input.len();
        let mut p = self.phase;
        while p < n as f64 {
            let s = if p < 0.0 {
                let frac = (p + 1.0) as f32;
                let a = if self.has_prev { self.prev } else { input[0] };
                a + (input[0] - a) * frac
            } else {
                let i = p.floor() as usize;
                let frac = (p - i as f64) as f32;
                if i + 1 < n {
                    input[i] + (input[i + 1] - input[i]) * frac
                } else {
                    break;
                }
            };
            out.push(s);
            p += self.step;
        }
        self.prev = input[n - 1];
        self.has_prev = true;
        self.phase = p - (n as f64);
    }
}

// --------------------------------------------------------------------------- Playback Ring

struct PlaybackRing {
    samples: VecDeque<f32>,
    fade_out_left: usize,
    last_sample: f32,
}

impl PlaybackRing {
    fn new(cap: usize) -> Self {
        Self {
            samples: VecDeque::with_capacity(cap),
            fade_out_left: 0,
            last_sample: 0.0,
        }
    }

    fn flush_now(&mut self) {
        self.samples.clear();
        // ~2 ms smooth decay to zero on the next callback prevents any hard click on barge-in.
        if self.last_sample.abs() > 1e-4 {
            self.fade_out_left = 96;
        } else {
            self.fade_out_left = 0;
        }
    }

    fn pop_next(&mut self) -> (f32, bool) {
        if let Some(s) = self.samples.pop_front() {
            self.last_sample = s;
            self.fade_out_left = 0;
            (s, true)
        } else if self.fade_out_left > 0 {
            self.fade_out_left -= 1;
            let s = self.last_sample * (self.fade_out_left as f32 / 96.0);
            if self.fade_out_left == 0 {
                self.last_sample = 0.0;
            }
            (s, false)
        } else {
            self.last_sample = 0.0;
            (0.0, false)
        }
    }
}

// --------------------------------------------------------------------------- Full-Duplex Audio Engine

pub struct DuplexAudio {
    _in_stream: Stream,
    _out_stream: Stream,
    out_sr: u32,
    playback: Arc<Mutex<PlaybackRing>>,
    playing_flag: Arc<AtomicBool>,
    muted_flag: Arc<AtomicBool>,
    stop_flag: Arc<AtomicBool>,
    dsp_thread: Option<JoinHandle<()>>,
    pub input_device_name: String,
    pub output_device_name: String,
}

impl DuplexAudio {
    pub fn start(cfg: DuplexAudioConfig) -> Result<(Self, Receiver<AudioEvent>)> {
        let host = cpal::default_host();
        let in_dev = host
            .default_input_device()
            .ok_or_else(|| anyhow!("No default microphone input device found"))?;
        let out_dev = host
            .default_output_device()
            .ok_or_else(|| anyhow!("No default speaker output device found"))?;

        let input_device_name = in_dev.to_string();
        let output_device_name = out_dev.to_string();

        let in_supported = in_dev
            .default_input_config()
            .map_err(|e| anyhow!("Failed to query default microphone config: {e}"))?;
        let out_supported = out_dev
            .default_output_config()
            .map_err(|e| anyhow!("Failed to query default speaker config: {e}"))?;

        let in_sr = in_supported.sample_rate();
        let in_ch = in_supported.channels() as usize;
        let out_sr = out_supported.sample_rate();
        let out_ch = out_supported.channels() as usize;

        let playback = Arc::new(Mutex::new(PlaybackRing::new(out_sr as usize * 15)));
        let playing_flag = Arc::new(AtomicBool::new(false));
        let muted_flag = Arc::new(AtomicBool::new(false));
        let stop_flag = Arc::new(AtomicBool::new(false));

        // Render-reference queue (played mono samples at `out_sr`) fed from output callback -> DSP thread.
        let render_ref = Arc::new(Mutex::new(VecDeque::<f32>::with_capacity(
            out_sr as usize * 2,
        )));

        let (cap_tx, cap_rx) = mpsc::channel::<Vec<f32>>();
        let (evt_tx, evt_rx) = mpsc::channel::<AudioEvent>();

        let in_stream = build_input_stream(
            &in_dev,
            in_supported.sample_format(),
            in_supported.into(),
            in_ch,
            cap_tx,
        )?;
        let out_stream = build_output_stream(
            &out_dev,
            out_supported.sample_format(),
            out_supported.into(),
            out_ch,
            Arc::clone(&playback),
            Arc::clone(&playing_flag),
            Arc::clone(&render_ref),
        )?;

        in_stream
            .play()
            .map_err(|e| anyhow!("Failed to start microphone stream: {e}"))?;
        out_stream
            .play()
            .map_err(|e| anyhow!("Failed to start speaker stream: {e}"))?;

        let dsp_playback = Arc::clone(&playback);
        let dsp_playing = Arc::clone(&playing_flag);
        let dsp_muted = Arc::clone(&muted_flag);
        let dsp_stop = Arc::clone(&stop_flag);
        let dsp_render = Arc::clone(&render_ref);

        let dsp_thread = thread::spawn(move || {
            run_dsp_loop(
                cfg,
                in_sr,
                out_sr,
                cap_rx,
                dsp_render,
                dsp_playback,
                dsp_playing,
                dsp_muted,
                dsp_stop,
                evt_tx,
            );
        });

        Ok((
            Self {
                _in_stream: in_stream,
                _out_stream: out_stream,
                out_sr,
                playback,
                playing_flag,
                muted_flag,
                stop_flag,
                dsp_thread: Some(dsp_thread),
                input_device_name,
                output_device_name,
            },
            evt_rx,
        ))
    }

    /// Enqueue mono f32 TTS audio (`src_sr`, e.g. 24 kHz) for immediate speaker playback.
    pub fn push_tts(&self, samples: &[f32], src_sr: u32) {
        if samples.is_empty() {
            return;
        }
        let converted = crate::moonshine::resample_linear(samples, src_sr, self.out_sr);
        let mut ring = self.playback.lock().unwrap_or_else(|e| e.into_inner());
        ring.samples.extend(converted.into_iter().map(|s| s.clamp(-1.0, 1.0)));
        self.playing_flag.store(true, Ordering::Release);
    }

    /// Immediately cut off speaker playback (< 10 ms) on barge-in or cancel.
    pub fn flush_playback(&self) {
        let mut ring = self.playback.lock().unwrap_or_else(|e| e.into_inner());
        ring.flush_now();
        self.playing_flag.store(false, Ordering::Release);
    }

    pub fn is_playing(&self) -> bool {
        if self.playing_flag.load(Ordering::Acquire) {
            return true;
        }
        let ring = self.playback.lock().unwrap_or_else(|e| e.into_inner());
        !ring.samples.is_empty()
    }

    pub fn set_muted(&self, muted: bool) {
        self.muted_flag.store(muted, Ordering::Release);
    }
}

impl Drop for DuplexAudio {
    fn drop(&mut self) {
        self.stop_flag.store(true, Ordering::Release);
        self.flush_playback();
        if let Some(h) = self.dsp_thread.take() {
            let _ = h.join();
        }
    }
}

// --------------------------------------------------------------------------- CPAL Builders

fn build_input_stream(
    dev: &cpal::Device,
    fmt: SampleFormat,
    cfg: StreamConfig,
    channels: usize,
    tx: Sender<Vec<f32>>,
) -> Result<Stream> {
    match fmt {
        SampleFormat::F32 => build_input_typed::<f32>(dev, cfg, channels, tx),
        SampleFormat::I16 => build_input_typed::<i16>(dev, cfg, channels, tx),
        SampleFormat::U16 => build_input_typed::<u16>(dev, cfg, channels, tx),
        SampleFormat::I32 => build_input_typed::<i32>(dev, cfg, channels, tx),
        SampleFormat::F64 => build_input_typed::<f64>(dev, cfg, channels, tx),
        other => bail!("Unsupported microphone sample format: {other:?}"),
    }
}

fn build_input_typed<T>(
    dev: &cpal::Device,
    cfg: StreamConfig,
    channels: usize,
    tx: Sender<Vec<f32>>,
) -> Result<Stream>
where
    T: SizedSample,
    f32: FromSample<T>,
{
    let ch = channels.max(1);
    dev.build_input_stream(
        cfg,
        move |data: &[T], _| {
            let frames = data.len() / ch;
            let mut mono = Vec::with_capacity(frames);
            for frame in data.chunks_exact(ch) {
                let mut sum = 0.0f32;
                for &s in frame {
                    sum += f32::from_sample(s);
                }
                mono.push(sum / ch as f32);
            }
            let _ = tx.send(mono);
        },
        |err| {
            eprintln!("warning: microphone stream error: {err}");
        },
        None,
    )
    .map_err(|e| anyhow!("Failed to build microphone input stream: {e}"))
}

fn build_output_stream(
    dev: &cpal::Device,
    fmt: SampleFormat,
    cfg: StreamConfig,
    channels: usize,
    playback: Arc<Mutex<PlaybackRing>>,
    playing_flag: Arc<AtomicBool>,
    render_ref: Arc<Mutex<VecDeque<f32>>>,
) -> Result<Stream> {
    match fmt {
        SampleFormat::F32 => {
            build_output_typed::<f32>(dev, cfg, channels, playback, playing_flag, render_ref)
        }
        SampleFormat::I16 => {
            build_output_typed::<i16>(dev, cfg, channels, playback, playing_flag, render_ref)
        }
        SampleFormat::U16 => {
            build_output_typed::<u16>(dev, cfg, channels, playback, playing_flag, render_ref)
        }
        SampleFormat::I32 => {
            build_output_typed::<i32>(dev, cfg, channels, playback, playing_flag, render_ref)
        }
        SampleFormat::F64 => {
            build_output_typed::<f64>(dev, cfg, channels, playback, playing_flag, render_ref)
        }
        other => bail!("Unsupported speaker sample format: {other:?}"),
    }
}

fn build_output_typed<T>(
    dev: &cpal::Device,
    cfg: StreamConfig,
    channels: usize,
    playback: Arc<Mutex<PlaybackRing>>,
    playing_flag: Arc<AtomicBool>,
    render_ref: Arc<Mutex<VecDeque<f32>>>,
) -> Result<Stream>
where
    T: SizedSample + FromSample<f32>,
{
    let ch = channels.max(1);
    let max_ref = (cfg.sample_rate as usize) * 2;
    dev.build_output_stream(
        cfg,
        move |data: &mut [T], _| {
            let frames = data.len() / ch;
            let mut played_mono = Vec::with_capacity(frames);
            let mut any_active = false;
            {
                let mut ring = playback.lock().unwrap_or_else(|e| e.into_inner());
                for frame in data.chunks_exact_mut(ch) {
                    let (s, active) = ring.pop_next();
                    any_active |= active;
                    played_mono.push(s);
                    let out_s = T::from_sample(s);
                    for slot in frame.iter_mut() {
                        *slot = out_s;
                    }
                }
            }
            playing_flag.store(any_active, Ordering::Release);
            if let Ok(mut rr) = render_ref.try_lock() {
                if rr.len() + played_mono.len() > max_ref {
                    let drop_n = (rr.len() + played_mono.len()).saturating_sub(max_ref);
                    for _ in 0..drop_n {
                        rr.pop_front();
                    }
                }
                rr.extend(played_mono);
            }
        },
        |err| {
            eprintln!("warning: speaker stream error: {err}");
        },
        None,
    )
    .map_err(|e| anyhow!("Failed to build speaker output stream: {e}"))
}

// --------------------------------------------------------------------------- DSP / AEC3 / VAD Loop

#[allow(clippy::too_many_arguments)]
fn run_dsp_loop(
    cfg: DuplexAudioConfig,
    in_sr: u32,
    out_sr: u32,
    cap_rx: Receiver<Vec<f32>>,
    render_ref: Arc<Mutex<VecDeque<f32>>>,
    playback: Arc<Mutex<PlaybackRing>>,
    playing_flag: Arc<AtomicBool>,
    muted_flag: Arc<AtomicBool>,
    stop_flag: Arc<AtomicBool>,
    evt_tx: Sender<AudioEvent>,
) {
    let apm_cfg = ApmConfig {
        high_pass_filter: Some(HighPassFilter::default()),
        echo_canceller: if cfg.aec {
            Some(EchoCanceller::default())
        } else {
            None
        },
        noise_suppression: Some(NoiseSuppression {
            level: NoiseSuppressionLevel::High,
            analyze_linear_aec_output_when_available: cfg.aec,
        }),
        gain_controller2: Some(GainController2 {
            adaptive_digital: Some(AdaptiveDigital::default()),
            ..Default::default()
        }),
        ..Default::default()
    };
    let sc = ApmStreamConfig::new(DSP_SAMPLE_RATE, 1);
    let mut apm = AudioProcessing::builder()
        .config(apm_cfg)
        .capture_config(sc)
        .render_config(sc)
        .build();
    let _ = apm.set_stream_delay_ms(cfg.aec_delay_ms);

    let simd = sonora_simd::detect_backend();
    let mut vad = VoiceActivityDetectorWrapper::new(simd, DSP_SAMPLE_RATE as i32);

    let mut cap_resampler = StreamResampler::new(in_sr, DSP_SAMPLE_RATE);
    let mut ren_resampler = StreamResampler::new(out_sr, DSP_SAMPLE_RATE);

    let mut cap_16k: VecDeque<f32> = VecDeque::with_capacity(DSP_SAMPLE_RATE as usize);
    let mut ren_16k: VecDeque<f32> = VecDeque::with_capacity(DSP_SAMPLE_RATE as usize);
    let mut tmp_vec: Vec<f32> = Vec::with_capacity(4096);

    let mut ren_frame = [0.0f32; FRAME_SAMPLES_10MS];
    let mut ren_out = [0.0f32; FRAME_SAMPLES_10MS];
    let mut cap_frame = [0.0f32; FRAME_SAMPLES_10MS];
    let mut clean_frame = [0.0f32; FRAME_SAMPLES_10MS];
    let mut vad_s16_frame = [0.0f32; FRAME_SAMPLES_10MS];

    let start_frames = (cfg.speech_start_ms / 10).max(1) as usize;
    let barge_frames = (cfg.barge_in_ms / 10).max(1) as usize;
    let silence_frames_limit = (cfg.silence_ms / 10).max(5) as usize;
    let min_speech_frames = (cfg.min_speech_ms / 10).max(3) as usize;

    let mut pre_roll: VecDeque<[f32; FRAME_SAMPLES_10MS]> = VecDeque::with_capacity(PRE_ROLL_FRAMES + 1);
    let mut in_speech = false;
    let mut consec_speech: usize = 0;
    let mut consec_silence: usize = 0;
    let mut voiced_frames: usize = 0;
    let mut utterance: Vec<f32> = Vec::with_capacity(DSP_SAMPLE_RATE as usize * 5);
    let debug_audio = std::env::var("TINY_VOICEBOX_DUPLEX_DEBUG")
        .map(|v| v != "0" && !v.is_empty())
        .unwrap_or(false);
    let mut dbg_frames: usize = 0;
    let mut dbg_max_raw: f32 = 0.0;
    let mut dbg_max_clean: f32 = 0.0;
    let mut dbg_max_vad: f32 = 0.0;

    while !stop_flag.load(Ordering::Acquire) {
        let raw_cap = match cap_rx.recv_timeout(Duration::from_millis(50)) {
            Ok(v) => v,
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        };

        // Drain far-end render reference first so AEC3 models speaker output before capture arrives.
        {
            tmp_vec.clear();
            let mut rr = render_ref.lock().unwrap_or_else(|e| e.into_inner());
            if !rr.is_empty() {
                tmp_vec.extend(rr.drain(..));
            }
        }
        if !tmp_vec.is_empty() {
            let mut resampled = Vec::with_capacity(tmp_vec.len());
            ren_resampler.push(&tmp_vec, &mut resampled);
            ren_16k.extend(resampled);
        }
        while ren_16k.len() >= FRAME_SAMPLES_10MS {
            for slot in &mut ren_frame {
                *slot = ren_16k.pop_front().unwrap_or(0.0);
            }
            let _ = apm.process_render_f32(&[&ren_frame], &mut [&mut ren_out]);
        }

        if muted_flag.load(Ordering::Acquire) {
            in_speech = false;
            consec_speech = 0;
            consec_silence = 0;
            voiced_frames = 0;
            utterance.clear();
            pre_roll.clear();
            continue;
        }

        tmp_vec.clear();
        cap_resampler.push(&raw_cap, &mut tmp_vec);
        cap_16k.extend(tmp_vec.iter().copied());

        while cap_16k.len() >= FRAME_SAMPLES_10MS {
            for slot in &mut cap_frame {
                *slot = cap_16k.pop_front().unwrap_or(0.0);
            }
            let _ = apm.set_stream_delay_ms(cfg.aec_delay_ms);
            if apm
                .process_capture_f32(&[&cap_frame], &mut [&mut clean_frame])
                .is_err()
            {
                clean_frame.copy_from_slice(&cap_frame);
            }

            // Compute post-AEC/NS RMS and neural RNN VAD speech probability.
            let mut sum_sq = 0.0f32;
            for (&s, dst) in clean_frame.iter().zip(vad_s16_frame.iter_mut()) {
                sum_sq += s * s;
                *dst = s * 32768.0;
            }
            let rms = (sum_sq / FRAME_SAMPLES_10MS as f32).sqrt();
            let speech_prob = vad.analyze(&vad_s16_frame);

            if debug_audio {
                let raw_rms = (cap_frame.iter().map(|&x| x * x).sum::<f32>()
                    / FRAME_SAMPLES_10MS as f32)
                    .sqrt();
                dbg_max_raw = dbg_max_raw.max(raw_rms);
                dbg_max_clean = dbg_max_clean.max(rms);
                dbg_max_vad = dbg_max_vad.max(speech_prob);
                dbg_frames += 1;
                if dbg_frames >= 50 {
                    eprintln!(
                        "  [audio dbg] raw_rms={dbg_max_raw:.5} clean_rms={dbg_max_clean:.5} vad={dbg_max_vad:.3} tts={} in_speech={in_speech}",
                        playing_flag.load(Ordering::Acquire)
                    );
                    dbg_frames = 0;
                    dbg_max_raw = 0.0;
                    dbg_max_clean = 0.0;
                    dbg_max_vad = 0.0;
                }
            }

            let tts_active = playing_flag.load(Ordering::Acquire);
            let (prob_thresh, rms_thresh, need_frames) = if tts_active && !in_speech {
                (
                    (cfg.vad_threshold + 0.12).min(0.85),
                    cfg.min_rms * 1.6,
                    barge_frames,
                )
            } else {
                (cfg.vad_threshold, cfg.min_rms, start_frames)
            };
            let is_voiced = speech_prob >= prob_thresh && rms >= rms_thresh;

            if !in_speech {
                if pre_roll.len() == PRE_ROLL_FRAMES {
                    pre_roll.pop_front();
                }
                pre_roll.push_back(clean_frame);

                if is_voiced {
                    consec_speech += 1;
                    if consec_speech >= need_frames {
                        in_speech = true;
                        consec_silence = 0;
                        voiced_frames = consec_speech;
                        utterance.clear();
                        for fr in &pre_roll {
                            utterance.extend_from_slice(fr);
                        }
                        pre_roll.clear();

                        if tts_active {
                            // Instant hardware-level barge-in flush (< 10 ms)!
                            {
                                let mut ring = playback.lock().unwrap_or_else(|e| e.into_inner());
                                ring.flush_now();
                            }
                            playing_flag.store(false, Ordering::Release);
                            let _ = evt_tx.send(AudioEvent::BargeIn);
                        } else {
                            let _ = evt_tx.send(AudioEvent::SpeechStart);
                        }
                    }
                } else {
                    consec_speech = 0;
                }
            } else {
                utterance.extend_from_slice(&clean_frame);
                if is_voiced {
                    voiced_frames += 1;
                    consec_silence = 0;
                } else {
                    consec_silence += 1;
                }

                let total_frames = utterance.len() / FRAME_SAMPLES_10MS;
                if consec_silence >= silence_frames_limit || total_frames >= MAX_UTTERANCE_FRAMES {
                    if voiced_frames >= min_speech_frames {
                        // Trim excessive trailing silence while keeping ~150 ms natural decay.
                        let keep_tail = 15 * FRAME_SAMPLES_10MS;
                        let trim_sil = consec_silence
                            .saturating_sub(15)
                            .saturating_mul(FRAME_SAMPLES_10MS);
                        let keep_len = utterance.len().saturating_sub(trim_sil).max(keep_tail.min(utterance.len()));
                        utterance.truncate(keep_len);

                        let pcm_16k = std::mem::take(&mut utterance);
                        let duration_ms =
                            (pcm_16k.len() as u64 * 1000) / (DSP_SAMPLE_RATE as u64);
                        let _ = evt_tx.send(AudioEvent::Utterance {
                            pcm_16k,
                            duration_ms,
                        });
                    } else {
                        utterance.clear();
                    }
                    in_speech = false;
                    consec_speech = 0;
                    consec_silence = 0;
                    voiced_frames = 0;
                }
            }
        }
    }
}

// --------------------------------------------------------------------------- Tests

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stream_resampler_preserves_length_and_continuity() {
        let mut r = StreamResampler::new(48_000, 16_000);
        let mut out = Vec::new();
        // Feed 1 second of 48 kHz sine in 480-sample chunks (10 ms each).
        for chunk_idx in 0..100 {
            let chunk: Vec<f32> = (0..480)
                .map(|i| {
                    let t = (chunk_idx * 480 + i) as f32 / 48_000.0;
                    (2.0 * std::f32::consts::PI * 440.0 * t).sin() * 0.5
                })
                .collect();
            r.push(&chunk, &mut out);
        }
        assert!(
            (out.len() as isize - 16_000).abs() <= 4,
            "expected ~16000 samples, got {}",
            out.len()
        );
        // Check no NaN/Inf or spike discontinuities
        for w in out.windows(2) {
            assert!(w[0].is_finite() && (w[1] - w[0]).abs() < 0.2);
        }
    }

    #[test]
    fn sonora_aec3_and_rnn_vad_process_frames_cleanly() {
        let apm_cfg = ApmConfig {
            high_pass_filter: Some(HighPassFilter::default()),
            echo_canceller: Some(EchoCanceller::default()),
            noise_suppression: Some(NoiseSuppression::default()),
            ..Default::default()
        };
        let sc = ApmStreamConfig::new(DSP_SAMPLE_RATE, 1);
        let mut apm = AudioProcessing::builder()
            .config(apm_cfg)
            .capture_config(sc)
            .render_config(sc)
            .build();
        let mut vad = VoiceActivityDetectorWrapper::new(
            sonora_simd::detect_backend(),
            DSP_SAMPLE_RATE as i32,
        );

        let silence = [0.0f32; FRAME_SAMPLES_10MS];
        let mut out = [0.0f32; FRAME_SAMPLES_10MS];
        apm.process_render_f32(&[&silence], &mut [&mut out]).unwrap();
        apm.process_capture_f32(&[&silence], &mut [&mut out]).unwrap();
        let prob = vad.analyze(&out);
        assert!(
            (0.0..=0.2).contains(&prob),
            "silence should have low VAD probability, got {prob}"
        );
    }
}
