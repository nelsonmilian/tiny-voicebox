//! WAV PCM-16 writer, raw PCM stdout streaming, and direct/streaming speaker playback (`--play`).

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{bail, Context, Result};

/// Convert mono float32 samples in `[-1.0, 1.0]` to little-endian signed 16-bit PCM bytes.
pub fn write_pcm16_le<W: Write>(w: &mut W, samples: &[f32]) -> Result<()> {
    let mut buf = [0u8; 4096];
    let mut pos = 0usize;
    for &s in samples {
        let q = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        let b = q.to_le_bytes();
        buf[pos] = b[0];
        buf[pos + 1] = b[1];
        pos += 2;
        if pos == buf.len() {
            w.write_all(&buf)?;
            pos = 0;
        }
    }
    if pos > 0 {
        w.write_all(&buf[..pos])?;
    }
    Ok(())
}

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

    write_pcm16_le(&mut w, samples)?;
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

// =============================================================================
// Real-Time Streaming Audio Playback
// =============================================================================

/// Real-time streaming PCM speaker sink.
///
/// - **macOS**: Native CoreAudio `AudioQueue` (`AudioToolbox.framework`), zero external dependencies.
/// - **Linux**: Background PCM pipe to `pw-play`, `paplay`, `aplay`, or `ffplay`.
/// - **Windows**: Streams via `ffplay` if available, else buffers and plays via `SoundPlayer`.
pub struct StreamingPlayer {
    #[cfg(target_os = "macos")]
    inner: macos_aq::MacStreamingPlayer,
    #[cfg(target_os = "linux")]
    inner: linux_pipe::PipeStreamingPlayer,
    #[cfg(target_os = "windows")]
    inner: win_stream::WinStreamingPlayer,
}

impl StreamingPlayer {
    pub fn new(sample_rate: u32) -> Result<Self> {
        #[cfg(target_os = "macos")]
        {
            Ok(Self {
                inner: macos_aq::MacStreamingPlayer::new(sample_rate)?,
            })
        }
        #[cfg(target_os = "linux")]
        {
            Ok(Self {
                inner: linux_pipe::PipeStreamingPlayer::new(sample_rate)?,
            })
        }
        #[cfg(target_os = "windows")]
        {
            Ok(Self {
                inner: win_stream::WinStreamingPlayer::new(sample_rate)?,
            })
        }
    }

    /// Enqueue a chunk of mono f32 samples in `[-1.0, 1.0]` for immediate streaming playback.
    pub fn push(&mut self, samples: &[f32]) -> Result<()> {
        if samples.is_empty() {
            return Ok(());
        }
        self.inner.push(samples)
    }

    /// Signal end-of-stream and block until all queued audio finishes playing through the speakers.
    pub fn finish(self) -> Result<()> {
        self.inner.finish()
    }
}

#[cfg(target_os = "macos")]
mod macos_aq {
    use std::collections::VecDeque;
    use std::ffi::c_void;
    use std::ptr;
    use std::sync::{Arc, Condvar, Mutex};
    use std::time::{Duration, Instant};

    use anyhow::{bail, Result};

    const NUM_BUFS: usize = 8;
    const BUF_FRAMES: usize = 2048; // ~85.3 ms at 24 kHz (8 buffers ≈ 682 ms in flight)
    const K_AUDIO_FORMAT_LINEAR_PCM: u32 = u32::from_be_bytes(*b"lpcm");
    const K_AUDIO_FORMAT_FLAG_IS_FLOAT: u32 = 1 << 0;
    const K_AUDIO_FORMAT_FLAG_IS_PACKED: u32 = 1 << 3;
    const K_AUDIO_QUEUE_PROPERTY_IS_RUNNING: u32 = u32::from_be_bytes(*b"aqrn");

    type OSStatus = i32;
    type AudioQueueRef = *mut c_void;
    type AudioQueueBufferRef = *mut AudioQueueBuffer;

    #[repr(C)]
    struct AudioStreamBasicDescription {
        m_sample_rate: f64,
        m_format_id: u32,
        m_format_flags: u32,
        m_bytes_per_packet: u32,
        m_frames_per_packet: u32,
        m_bytes_per_frame: u32,
        m_channels_per_frame: u32,
        m_bits_per_channel: u32,
        m_reserved: u32,
    }

    #[repr(C)]
    struct AudioQueueBuffer {
        m_audio_data_bytes_capacity: u32,
        m_audio_data: *mut c_void,
        m_audio_data_byte_size: u32,
        m_user_data: *mut c_void,
        m_packet_description_capacity: u32,
        m_packet_descriptions: *mut c_void,
        m_packet_description_count: u32,
    }

    type AudioQueueOutputCallback =
        extern "C" fn(*mut c_void, AudioQueueRef, AudioQueueBufferRef);

    #[link(name = "AudioToolbox", kind = "framework")]
    extern "C" {
        fn AudioQueueNewOutput(
            in_format: *const AudioStreamBasicDescription,
            in_callback_proc: AudioQueueOutputCallback,
            in_user_data: *mut c_void,
            in_callback_run_loop: *mut c_void,
            in_callback_run_loop_mode: *mut c_void,
            in_flags: u32,
            out_aq: *mut AudioQueueRef,
        ) -> OSStatus;

        fn AudioQueueAllocateBuffer(
            in_aq: AudioQueueRef,
            in_buffer_byte_size: u32,
            out_buffer: *mut AudioQueueBufferRef,
        ) -> OSStatus;

        fn AudioQueueEnqueueBuffer(
            in_aq: AudioQueueRef,
            in_buffer: AudioQueueBufferRef,
            in_num_packet_descs: u32,
            in_packet_descs: *const c_void,
        ) -> OSStatus;

        fn AudioQueueStart(in_aq: AudioQueueRef, in_start_time: *const c_void) -> OSStatus;
        fn AudioQueueStop(in_aq: AudioQueueRef, in_immediate: u8) -> OSStatus;
        fn AudioQueueDispose(in_aq: AudioQueueRef, in_immediate: u8) -> OSStatus;
        fn AudioQueueGetProperty(
            in_aq: AudioQueueRef,
            in_id: u32,
            out_data: *mut c_void,
            io_data_size: *mut u32,
        ) -> OSStatus;
    }

    struct AqState {
        samples: VecDeque<f32>,
        free_bufs: Vec<usize>, // buffer pointer addresses stored as usize (Send-safe)
        in_flight: usize,
        eof: bool,
        aborted: bool,
    }

    struct SharedAq {
        mu: Mutex<AqState>,
        cv: Condvar,
    }

    /// Fill an owned `AudioQueueBuffer` with `n` clamped float32 samples from `src`.
    unsafe fn fill_buffer(buf: AudioQueueBufferRef, src: &mut VecDeque<f32>, n: usize) {
        let dst = std::slice::from_raw_parts_mut((*buf).m_audio_data as *mut f32, n);
        for slot in dst.iter_mut() {
            *slot = src.pop_front().unwrap_or(0.0).clamp(-1.0, 1.0);
        }
        (*buf).m_audio_data_byte_size = (n * std::mem::size_of::<f32>()) as u32;
    }

    extern "C" fn output_callback(
        user_data: *mut c_void,
        aq: AudioQueueRef,
        buf: AudioQueueBufferRef,
    ) {
        if user_data.is_null() || buf.is_null() {
            return;
        }
        // SAFETY: `user_data` is kept alive by `MacStreamingPlayer` until AFTER
        // `AudioQueueDispose(queue, 1)` returns synchronously.
        let shared = unsafe { &*(user_data as *const SharedAq) };
        let should_enqueue = {
            let mut st = shared.mu.lock().unwrap_or_else(|e| e.into_inner());
            if st.aborted {
                st.in_flight = st.in_flight.saturating_sub(1);
                shared.cv.notify_all();
                return;
            }
            // Refill right away if we have a full buffer, or on EOF, or if this is the last
            // buffer in flight so playback never starves on a partial tail.
            let avail = st.samples.len();
            let take = if avail >= BUF_FRAMES {
                BUF_FRAMES
            } else if avail > 0 && (st.eof || st.in_flight <= 1) {
                avail
            } else {
                0
            };
            if take > 0 {
                unsafe { fill_buffer(buf, &mut st.samples, take) };
                if st.samples.is_empty() {
                    shared.cv.notify_all();
                }
                true
            } else {
                st.free_bufs.push(buf as usize);
                st.in_flight = st.in_flight.saturating_sub(1);
                shared.cv.notify_all();
                false
            }
        };

        if should_enqueue {
            let status = unsafe { AudioQueueEnqueueBuffer(aq, buf, 0, ptr::null()) };
            if status != 0 {
                let mut st = shared.mu.lock().unwrap_or_else(|e| e.into_inner());
                st.free_bufs.push(buf as usize);
                st.in_flight = st.in_flight.saturating_sub(1);
                shared.cv.notify_all();
            }
        }
    }

    pub struct MacStreamingPlayer {
        queue: AudioQueueRef,
        shared: Arc<SharedAq>,
        raw_user_data: *mut c_void,
        started: bool,
        disposed: bool,
    }

    impl MacStreamingPlayer {
        pub fn new(sample_rate: u32) -> Result<Self> {
            let asbd = AudioStreamBasicDescription {
                m_sample_rate: sample_rate as f64,
                m_format_id: K_AUDIO_FORMAT_LINEAR_PCM,
                m_format_flags: K_AUDIO_FORMAT_FLAG_IS_FLOAT | K_AUDIO_FORMAT_FLAG_IS_PACKED,
                m_bytes_per_packet: 4,
                m_frames_per_packet: 1,
                m_bytes_per_frame: 4,
                m_channels_per_frame: 1,
                m_bits_per_channel: 32,
                m_reserved: 0,
            };

            let shared = Arc::new(SharedAq {
                mu: Mutex::new(AqState {
                    samples: VecDeque::with_capacity(BUF_FRAMES * NUM_BUFS * 2),
                    free_bufs: Vec::with_capacity(NUM_BUFS),
                    in_flight: 0,
                    eof: false,
                    aborted: false,
                }),
                cv: Condvar::new(),
            });
            let raw_user_data = Arc::into_raw(Arc::clone(&shared)) as *mut c_void;

            let mut queue: AudioQueueRef = ptr::null_mut();
            let status = unsafe {
                AudioQueueNewOutput(
                    &asbd,
                    output_callback,
                    raw_user_data,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    0,
                    &mut queue,
                )
            };
            if status != 0 || queue.is_null() {
                unsafe { drop(Arc::from_raw(raw_user_data as *const SharedAq)) };
                bail!("AudioQueueNewOutput failed with OSStatus {status}");
            }

            let buf_bytes = (BUF_FRAMES * std::mem::size_of::<f32>()) as u32;
            let mut free_bufs = Vec::with_capacity(NUM_BUFS);
            for _ in 0..NUM_BUFS {
                let mut buf: AudioQueueBufferRef = ptr::null_mut();
                let st = unsafe { AudioQueueAllocateBuffer(queue, buf_bytes, &mut buf) };
                if st != 0 || buf.is_null() {
                    unsafe {
                        AudioQueueDispose(queue, 1);
                        drop(Arc::from_raw(raw_user_data as *const SharedAq));
                    }
                    bail!("AudioQueueAllocateBuffer failed with OSStatus {st}");
                }
                free_bufs.push(buf as usize);
            }
            {
                let mut st = shared.mu.lock().unwrap_or_else(|e| e.into_inner());
                st.free_bufs = free_bufs;
            }

            Ok(Self {
                queue,
                shared,
                raw_user_data,
                started: false,
                disposed: false,
            })
        }

        fn pump_free_buffers(&mut self, flush_partial: bool) -> Result<()> {
            let mut enqueued_any = false;
            loop {
                let next_buf: Option<AudioQueueBufferRef> = {
                    let mut st = self.shared.mu.lock().unwrap_or_else(|e| e.into_inner());
                    let avail = st.samples.len();
                    let take = if avail >= BUF_FRAMES {
                        BUF_FRAMES
                    } else if avail > 0 && (flush_partial || st.eof || st.in_flight == 0) {
                        avail
                    } else {
                        0
                    };
                    if take == 0 {
                        None
                    } else if let Some(addr) = st.free_bufs.pop() {
                        let buf = addr as AudioQueueBufferRef;
                        unsafe { fill_buffer(buf, &mut st.samples, take) };
                        st.in_flight += 1;
                        Some(buf)
                    } else {
                        None
                    }
                };
                let Some(buf) = next_buf else {
                    break;
                };
                let status =
                    unsafe { AudioQueueEnqueueBuffer(self.queue, buf, 0, ptr::null()) };
                if status != 0 {
                    let mut st = self.shared.mu.lock().unwrap_or_else(|e| e.into_inner());
                    st.free_bufs.push(buf as usize);
                    st.in_flight = st.in_flight.saturating_sub(1);
                    bail!("AudioQueueEnqueueBuffer failed with OSStatus {status}");
                }
                enqueued_any = true;
            }
            if enqueued_any && !self.started {
                let st = unsafe { AudioQueueStart(self.queue, ptr::null()) };
                if st != 0 {
                    bail!("AudioQueueStart failed with OSStatus {st}");
                }
                self.started = true;
            }
            Ok(())
        }

        pub fn push(&mut self, samples: &[f32]) -> Result<()> {
            {
                let mut st = self.shared.mu.lock().unwrap_or_else(|e| e.into_inner());
                st.samples.extend(samples.iter().copied());
            }
            self.pump_free_buffers(false)
        }

        pub fn finish(mut self) -> Result<()> {
            {
                let mut st = self.shared.mu.lock().unwrap_or_else(|e| e.into_inner());
                st.eof = true;
            }
            self.pump_free_buffers(true)?;

            if self.started {
                // Wait until every sample from the ring buffer has been enqueued into CoreAudio.
                {
                    let mut st = self.shared.mu.lock().unwrap_or_else(|e| e.into_inner());
                    while !st.samples.is_empty() && st.in_flight > 0 {
                        st = self.shared.cv.wait(st).unwrap_or_else(|e| e.into_inner());
                    }
                }
                // Tell CoreAudio to finish playing all enqueued buffers + hardware DAC tail.
                unsafe {
                    AudioQueueStop(self.queue, 0);
                }
                {
                    let mut st = self.shared.mu.lock().unwrap_or_else(|e| e.into_inner());
                    while st.in_flight > 0 {
                        st = self.shared.cv.wait(st).unwrap_or_else(|e| e.into_inner());
                    }
                }
                // Wait briefly for CoreAudio's DAC output tail to report stopped.
                let deadline = Instant::now() + Duration::from_millis(500);
                while Instant::now() < deadline {
                    let mut running: u32 = 0;
                    let mut sz = std::mem::size_of::<u32>() as u32;
                    let st = unsafe {
                        AudioQueueGetProperty(
                            self.queue,
                            K_AUDIO_QUEUE_PROPERTY_IS_RUNNING,
                            (&mut running as *mut u32).cast(),
                            &mut sz,
                        )
                    };
                    if st != 0 || running == 0 {
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(10));
                }
            }

            self.dispose_now();
            Ok(())
        }

        fn dispose_now(&mut self) {
            if self.disposed {
                return;
            }
            {
                let mut st = self.shared.mu.lock().unwrap_or_else(|e| e.into_inner());
                st.aborted = true;
                self.shared.cv.notify_all();
            }
            unsafe {
                AudioQueueStop(self.queue, 1);
                AudioQueueDispose(self.queue, 1);
                drop(Arc::from_raw(self.raw_user_data as *const SharedAq));
            }
            self.disposed = true;
        }
    }

    impl Drop for MacStreamingPlayer {
        fn drop(&mut self) {
            self.dispose_now();
        }
    }
}

#[cfg(target_os = "linux")]
mod linux_pipe {
    use std::io::Write;
    use std::process::{Child, Command, Stdio};
    use std::sync::mpsc::{self, Sender};
    use std::thread::{self, JoinHandle};
    use std::time::{Duration, Instant};

    use anyhow::{bail, Result};

    use super::write_pcm16_le;

    /// Wait briefly after spawning a streaming audio player so immediate daemon/device
    /// connection failures (e.g. `pw-play` when PipeWire isn't running) exit and allow
    /// falling back to the next candidate instead of failing later with `BrokenPipe`.
    pub(super) fn wait_player_startup(child: &mut Child, grace: Duration) -> bool {
        let deadline = Instant::now() + grace;
        loop {
            match child.try_wait() {
                Ok(Some(_)) | Err(_) => return false,
                Ok(None) => {
                    let now = Instant::now();
                    if now >= deadline {
                        return true;
                    }
                    thread::sleep(Duration::from_millis(5).min(deadline - now));
                }
            }
        }
    }

    pub struct PipeStreamingPlayer {
        tx: Option<Sender<Vec<u8>>>,
        writer: Option<JoinHandle<Result<()>>>,
        child: Option<Child>,
    }

    impl PipeStreamingPlayer {
        pub fn new(sample_rate: u32) -> Result<Self> {
            let sr = sample_rate.to_string();
            let candidates: [(&str, Vec<String>); 4] = [
                (
                    "pw-play",
                    vec![
                        "--raw".into(),
                        "--format=s16".into(),
                        format!("--rate={sr}"),
                        "--channels=1".into(),
                        "-".into(),
                    ],
                ),
                (
                    "paplay",
                    vec![
                        "--raw".into(),
                        "--format=s16le".into(),
                        format!("--rate={sr}"),
                        "--channels=1".into(),
                    ],
                ),
                (
                    "aplay",
                    vec![
                        "-q".into(),
                        "-t".into(),
                        "raw".into(),
                        "-r".into(),
                        sr.clone(),
                        "-c".into(),
                        "1".into(),
                        "-f".into(),
                        "S16_LE".into(),
                        "-".into(),
                    ],
                ),
                (
                    "ffplay",
                    vec![
                        "-nodisp".into(),
                        "-autoexit".into(),
                        "-loglevel".into(),
                        "quiet".into(),
                        "-f".into(),
                        "s16le".into(),
                        "-ar".into(),
                        sr,
                        "-ac".into(),
                        "1".into(),
                        "-i".into(),
                        "pipe:0".into(),
                    ],
                ),
            ];

            let mut spawned: Option<Child> = None;
            for (bin, args) in &candidates {
                if let Ok(mut child) = Command::new(bin)
                    .args(args)
                    .stdin(Stdio::piped())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .spawn()
                {
                    if wait_player_startup(&mut child, Duration::from_millis(80)) {
                        spawned = Some(child);
                        break;
                    }
                }
            }
            let Some(mut child) = spawned else {
                bail!(
                    "Could not start streaming audio player: install `pw-play`, `paplay`, `aplay`, or `ffplay`"
                );
            };
            let mut stdin = child
                .stdin
                .take()
                .ok_or_else(|| anyhow::anyhow!("Failed to open stdin pipe to audio player"))?;
            let (tx, rx) = mpsc::channel::<Vec<u8>>();
            let writer = thread::spawn(move || -> Result<()> {
                while let Ok(bytes) = rx.recv() {
                    stdin.write_all(&bytes)?;
                    stdin.flush()?;
                }
                Ok(())
            });
            Ok(Self {
                tx: Some(tx),
                writer: Some(writer),
                child: Some(child),
            })
        }

        pub fn push(&mut self, samples: &[f32]) -> Result<()> {
            let mut bytes = Vec::with_capacity(samples.len() * 2);
            write_pcm16_le(&mut bytes, samples)?;
            if let Some(ref tx) = self.tx {
                tx.send(bytes)
                    .map_err(|_| anyhow::anyhow!("Audio player pipe closed unexpectedly"))?;
            }
            Ok(())
        }

        pub fn finish(mut self) -> Result<()> {
            drop(self.tx.take());
            if let Some(handle) = self.writer.take() {
                if let Ok(res) = handle.join() {
                    res?;
                }
            }
            if let Some(mut child) = self.child.take() {
                let status = child.wait()?;
                if !status.success() {
                    bail!("Streaming audio player exited with status {status}");
                }
            }
            Ok(())
        }
    }

    impl Drop for PipeStreamingPlayer {
        fn drop(&mut self) {
            drop(self.tx.take());
            if let Some(handle) = self.writer.take() {
                let _ = handle.join();
            }
            if let Some(mut child) = self.child.take() {
                let _ = child.kill();
                let _ = child.wait();
            }
        }
    }
}

#[cfg(target_os = "windows")]
mod win_stream {
    use std::io::Write;
    use std::process::{Child, Command, Stdio};
    use std::sync::mpsc::{self, Sender};
    use std::thread::{self, JoinHandle};

    use anyhow::{bail, Result};

    use super::{play_audio, write_pcm16_le};

    pub enum WinStreamingPlayer {
        Ffplay {
            tx: Option<Sender<Vec<u8>>>,
            writer: Option<JoinHandle<Result<()>>>,
            child: Option<Child>,
        },
        Buffered {
            sample_rate: u32,
            samples: Vec<f32>,
        },
    }

    impl WinStreamingPlayer {
        pub fn new(sample_rate: u32) -> Result<Self> {
            let sr = sample_rate.to_string();
            if let Ok(mut child) = Command::new("ffplay")
                .args([
                    "-nodisp",
                    "-autoexit",
                    "-loglevel",
                    "quiet",
                    "-f",
                    "s16le",
                    "-ar",
                    &sr,
                    "-ac",
                    "1",
                    "-i",
                    "pipe:0",
                ])
                .stdin(Stdio::piped())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
            {
                if child.try_wait().ok().flatten().is_none() {
                    if let Some(mut stdin) = child.stdin.take() {
                        let (tx, rx) = mpsc::channel::<Vec<u8>>();
                        let writer = thread::spawn(move || -> Result<()> {
                            while let Ok(bytes) = rx.recv() {
                                stdin.write_all(&bytes)?;
                                stdin.flush()?;
                            }
                            Ok(())
                        });
                        return Ok(Self::Ffplay {
                            tx: Some(tx),
                            writer: Some(writer),
                            child: Some(child),
                        });
                    }
                }
            }
            Ok(Self::Buffered {
                sample_rate,
                samples: Vec::new(),
            })
        }

        pub fn push(&mut self, chunk: &[f32]) -> Result<()> {
            match self {
                Self::Ffplay { tx, .. } => {
                    let mut bytes = Vec::with_capacity(chunk.len() * 2);
                    write_pcm16_le(&mut bytes, chunk)?;
                    if let Some(ref sender) = tx {
                        sender
                            .send(bytes)
                            .map_err(|_| anyhow::anyhow!("ffplay audio pipe closed"))?;
                    }
                    Ok(())
                }
                Self::Buffered { samples, .. } => {
                    samples.extend_from_slice(chunk);
                    Ok(())
                }
            }
        }

        pub fn finish(mut self) -> Result<()> {
            match &mut self {
                Self::Ffplay { tx, writer, child } => {
                    drop(tx.take());
                    if let Some(handle) = writer.take() {
                        if let Ok(res) = handle.join() {
                            res?;
                        }
                    }
                    if let Some(mut ch) = child.take() {
                        let status = ch.wait()?;
                        if !status.success() {
                            bail!("ffplay exited with status {status}");
                        }
                    }
                    Ok(())
                }
                Self::Buffered {
                    sample_rate,
                    samples,
                } => {
                    if samples.is_empty() {
                        return Ok(());
                    }
                    play_audio(samples, *sample_rate)
                }
            }
        }
    }

    impl Drop for WinStreamingPlayer {
        fn drop(&mut self) {
            if let Self::Ffplay { tx, writer, child } = self {
                drop(tx.take());
                if let Some(handle) = writer.take() {
                    let _ = handle.join();
                }
                if let Some(mut ch) = child.take() {
                    let _ = ch.kill();
                    let _ = ch.wait();
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pcm16_stream_bytes_match_wav_payload_exact() -> Result<()> {
        let samples: Vec<f32> = (0..5000)
            .map(|i| ((i as f32) * 0.03).sin() * 1.1) // exercises clamping too
            .collect();
        let wav_path = std::env::temp_dir().join(format!(
            "tiny-voicebox-pcm-unit-{}.wav",
            std::process::id()
        ));
        write_wav_pcm16(&wav_path, &samples, 24_000)?;
        let wav_bytes = fs::read(&wav_path)?;
        let _ = fs::remove_file(&wav_path);

        let mut streamed = Vec::new();
        for chunk in samples.chunks(137) {
            write_pcm16_le(&mut streamed, chunk)?;
        }
        assert_eq!(streamed.as_slice(), &wav_bytes[44..]);
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_player_startup_detects_early_exit_and_live_pipe() -> Result<()> {
        use std::process::Stdio;
        use std::time::Duration;

        // Simulates a player (e.g. pw-play without PipeWire) failing ~10 ms after spawn.
        let mut failing = Command::new("sh")
            .args(["-c", "sleep 0.01; exit 1"])
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()?;
        assert!(!linux_pipe::wait_player_startup(
            &mut failing,
            Duration::from_millis(80)
        ));

        // Simulates a healthy player blocked waiting for PCM bytes on stdin.
        let mut live = Command::new("cat")
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()?;
        assert!(linux_pipe::wait_player_startup(
            &mut live,
            Duration::from_millis(40)
        ));
        drop(live.stdin.take());
        let status = live.wait()?;
        assert!(status.success());
        Ok(())
    }
}
