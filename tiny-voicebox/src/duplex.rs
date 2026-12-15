//! Local-first full-duplex speech runtime (`tiny-voicebox duplex`).
//!
//! Connects mic (WebRTC AEC3 + NS + RNN VAD + Moonshine Tiny STT on Metal/CUDA/CPU) and
//! interruptible streaming TTS (`pico`/`nano`/`mini`/`kokoro`/`libra`) directly to any
//! existing AI coding harness (Claude Code, Codex CLI, Antigravity, or custom scripts) with
//! zero built-in LLM or cloud dependency:
//!
//! - `--stdio`: newline-delimited JSONL events on stdout & commands on stdin
//! - `--mcp`: built-in MCP JSON-RPC 2.0 stdio server (`duplex_listen`, `duplex_speak`, `duplex_cancel`, `duplex_status`)
//! - `--echo`:  interactive local test loop for verifying AEC3 echo cancellation & barge-in

use std::collections::VecDeque;
use std::io::{self, BufRead, BufReader, Write};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::duplex_audio::{AudioEvent, DuplexAudio, DuplexAudioConfig};
use crate::stt::{SttEngine, SttOptions};
use crate::Engine;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DuplexMode {
    Stdio,
    Mcp,
    Echo,
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum DuplexEvent {
    Ready {
        tts_model: String,
        tts_voice: String,
        stt_model: String,
        stt_backend: String,
        input_device: String,
        output_device: String,
        aec: bool,
    },
    SpeechStart,
    BargeIn,
    Transcript {
        text: String,
        duration_ms: u64,
        stt_ms: u64,
        barged_in: bool,
    },
    SpeakStart {
        id: String,
    },
    SpeakEnd {
        id: String,
        interrupted: bool,
    },
    Error {
        message: String,
    },
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum StdioCommand {
    Speak {
        #[serde(default)]
        id: Option<String>,
        text: String,
        #[serde(default)]
        interrupt: bool,
    },
    SpeakToken {
        #[serde(default)]
        id: Option<String>,
        delta: String,
    },
    SpeakFlush {
        #[serde(default)]
        id: Option<String>,
    },
    Cancel,
    Mute {
        muted: bool,
    },
    Quit,
}

struct TtsJob {
    id: String,
    text: String,
    epoch: u64,
    wait_done: Option<Arc<(Mutex<Option<bool>>, Condvar)>>,
}

#[derive(Debug, Clone, Serialize)]
struct QueuedTranscript {
    text: String,
    duration_ms: u64,
    stt_ms: u64,
    barged_in: bool,
}

struct SharedState {
    transcripts: VecDeque<QueuedTranscript>,
    barge_in_seen: bool,
    user_talking: bool,
    muted: bool,
    tts_busy: bool,
}

struct SpeechController {
    audio: Arc<DuplexAudio>,
    speech_epoch: Arc<AtomicU64>,
    tts_tx: Sender<TtsJob>,
    state: Arc<(Mutex<SharedState>, Condvar)>,
    next_id: AtomicU64,
}

impl SpeechController {
    fn alloc_id(&self, provided: Option<String>) -> String {
        provided.unwrap_or_else(|| {
            let n = self.next_id.fetch_add(1, Ordering::Relaxed) + 1;
            format!("utt-{n}")
        })
    }

    fn cancel_speech(&self) {
        self.speech_epoch.fetch_add(1, Ordering::SeqCst);
        self.audio.flush_playback();
    }

    fn enqueue_speak(
        &self,
        id: Option<String>,
        text: String,
        interrupt: bool,
        wait: bool,
    ) -> Result<(String, bool)> {
        let trimmed = text.trim();
        let job_id = self.alloc_id(id);
        if trimmed.is_empty() {
            return Ok((job_id, false));
        }
        if interrupt {
            self.cancel_speech();
        }
        let epoch = self.speech_epoch.load(Ordering::SeqCst);
        let wait_pair = if wait {
            Some(Arc::new((Mutex::new(None::<bool>), Condvar::new())))
        } else {
            None
        };
        let _ = self.tts_tx.send(TtsJob {
            id: job_id.clone(),
            text: trimmed.to_string(),
            epoch,
            wait_done: wait_pair.clone(),
        });
        if let Some(pair) = wait_pair {
            let mut guard = pair.0.lock().unwrap_or_else(|e| e.into_inner());
            while guard.is_none() {
                guard = pair.1.wait(guard).unwrap_or_else(|e| e.into_inner());
            }
            return Ok((job_id, guard.unwrap_or(false)));
        }
        Ok((job_id, false))
    }

    fn set_muted(&self, muted: bool) {
        self.audio.set_muted(muted);
        let mut st = self.state.0.lock().unwrap_or_else(|e| e.into_inner());
        st.muted = muted;
    }

    fn pop_transcript(&self, timeout: Duration) -> Option<QueuedTranscript> {
        let deadline = Instant::now() + timeout;
        let mut st = self.state.0.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(tr) = st.transcripts.pop_front() {
                return Some(tr);
            }
            let now = Instant::now();
            if now >= deadline {
                return None;
            }
            let (next_st, res) = self
                .state
                .1
                .wait_timeout(st, deadline - now)
                .unwrap_or_else(|e| e.into_inner());
            st = next_st;
            if res.timed_out() {
                return st.transcripts.pop_front();
            }
        }
    }
}

/// Extract a complete leading sentence from a streaming token buffer if a sentence boundary
/// has been reached (with at least 12 characters so short abbreviations stay grouped).
fn pop_ready_sentence(buf: &mut String) -> Option<String> {
    let bytes = buf.as_bytes();
    if bytes.len() < 12 {
        return None;
    }
    let mut split_at: Option<usize> = None;
    for (idx, ch) in buf.char_indices() {
        if idx < 10 {
            continue;
        }
        let end = idx + ch.len_utf8();
        let is_term = matches!(ch, '.' | '!' | '?' | '\n' | '。' | '！' | '？');
        if is_term {
            let followed_by_ws = buf[end..]
                .chars()
                .next()
                .map(|c| c.is_whitespace())
                .unwrap_or(false);
            if ch == '\n' || matches!(ch, '。' | '！' | '？') || followed_by_ws {
                split_at = Some(end);
                break;
            }
        }
    }
    if let Some(end) = split_at {
        let sentence = buf[..end].trim().to_string();
        buf.drain(..end);
        let trimmed_lead = buf.trim_start().len();
        let drop_ws = buf.len() - trimmed_lead;
        if drop_ws > 0 {
            buf.drain(..drop_ws);
        }
        if !sentence.is_empty() {
            return Some(sentence);
        }
    }
    None
}

fn emit_jsonl(out_mu: &Arc<Mutex<io::Stdout>>, evt: &DuplexEvent) {
    if let Ok(line) = serde_json::to_string(evt) {
        let mut out = out_mu.lock().unwrap_or_else(|e| e.into_inner());
        let _ = writeln!(out, "{line}");
        let _ = out.flush();
    }
}

/// Run the full-duplex voice session in `--stdio`, `--mcp`, or `--echo` mode.
#[allow(clippy::too_many_arguments)]
pub fn run_duplex(
    mode: DuplexMode,
    mut engine: Engine,
    tts_model_label: String,
    speed: f32,
    stt: SttEngine,
    stt_opts: SttOptions,
    audio_cfg: DuplexAudioConfig,
    quiet: bool,
) -> Result<()> {
    let aec_enabled = audio_cfg.aec;
    let (audio, audio_rx) = DuplexAudio::start(audio_cfg)?;
    let audio = Arc::new(audio);

    let tts_voice = engine.active_voice().to_string();
    let sample_rate = engine.sample_rate();
    let stt_model = stt.model_label().to_string();
    let stt_backend = stt.backend_label().to_string();

    let speech_epoch = Arc::new(AtomicU64::new(0));
    let shutdown = Arc::new(AtomicBool::new(false));
    let state = Arc::new((
        Mutex::new(SharedState {
            transcripts: VecDeque::new(),
            barge_in_seen: false,
            user_talking: false,
            muted: false,
            tts_busy: false,
        }),
        Condvar::new(),
    ));

    let (tts_tx, tts_rx) = mpsc::channel::<TtsJob>();
    let out_mu = Arc::new(Mutex::new(io::stdout()));

    let ctrl = Arc::new(SpeechController {
        audio: Arc::clone(&audio),
        speech_epoch: Arc::clone(&speech_epoch),
        tts_tx: tts_tx.clone(),
        state: Arc::clone(&state),
        next_id: AtomicU64::new(0),
    });

    // 1. TTS worker thread: streams synthesis directly into DuplexAudio, aborting immediately on barge-in.
    let tts_audio = Arc::clone(&audio);
    let tts_epoch = Arc::clone(&speech_epoch);
    let tts_state = Arc::clone(&state);
    let tts_out = Arc::clone(&out_mu);
    let tts_shutdown = Arc::clone(&shutdown);
    let tts_thread = thread::spawn(move || {
        while !tts_shutdown.load(Ordering::Acquire) {
            let job = match tts_rx.recv_timeout(Duration::from_millis(50)) {
                Ok(j) => j,
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            };

            let notify_done = |interrupted: bool| {
                if let Some(ref pair) = job.wait_done {
                    let mut g = pair.0.lock().unwrap_or_else(|e| e.into_inner());
                    *g = Some(interrupted);
                    pair.1.notify_all();
                }
            };

            if job.epoch != tts_epoch.load(Ordering::SeqCst) {
                notify_done(true);
                continue;
            }

            {
                let mut st = tts_state.0.lock().unwrap_or_else(|e| e.into_inner());
                st.tts_busy = true;
            }
            if mode == DuplexMode::Stdio {
                emit_jsonl(&tts_out, &DuplexEvent::SpeakStart { id: job.id.clone() });
            }

            let cancelled_sentinel = "__DUPLEX_INTERRUPTED__";
            let syn_res = engine.synthesize_stream(&job.text, speed, |chunk| {
                if job.epoch != tts_epoch.load(Ordering::SeqCst)
                    || tts_shutdown.load(Ordering::Acquire)
                {
                    anyhow::bail!("{cancelled_sentinel}");
                }
                tts_audio.push_tts(chunk, sample_rate);
                Ok(())
            });

            let mut interrupted = job.epoch != tts_epoch.load(Ordering::SeqCst);
            if let Err(ref err) = syn_res {
                if err.to_string().contains(cancelled_sentinel) {
                    interrupted = true;
                } else if mode == DuplexMode::Stdio {
                    emit_jsonl(
                        &tts_out,
                        &DuplexEvent::Error {
                            message: format!("TTS error: {err:#}"),
                        },
                    );
                } else {
                    eprintln!("duplex TTS error: {err:#}");
                }
            }

            if !interrupted {
                // Wait for speaker playback to finish draining (or abort immediately if epoch bumps).
                while !tts_shutdown.load(Ordering::Acquire) {
                    if job.epoch != tts_epoch.load(Ordering::SeqCst) {
                        interrupted = true;
                        break;
                    }
                    if !tts_audio.is_playing() {
                        break;
                    }
                    thread::sleep(Duration::from_millis(15));
                }
            }

            {
                let mut st = tts_state.0.lock().unwrap_or_else(|e| e.into_inner());
                st.tts_busy = false;
            }
            if mode == DuplexMode::Stdio {
                emit_jsonl(
                    &tts_out,
                    &DuplexEvent::SpeakEnd {
                        id: job.id.clone(),
                        interrupted,
                    },
                );
            }
            notify_done(interrupted);
        }
    });

    // 2. STT + Audio event worker thread: runs Moonshine Tiny on each VAD utterance.
    let stt_ctrl = Arc::clone(&ctrl);
    let stt_state = Arc::clone(&state);
    let stt_out = Arc::clone(&out_mu);
    let stt_shutdown = Arc::clone(&shutdown);
    let stt_thread = thread::spawn(move || {
        let mut pending_barge_in = false;
        while !stt_shutdown.load(Ordering::Acquire) {
            let ev = match audio_rx.recv_timeout(Duration::from_millis(50)) {
                Ok(e) => e,
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            };
            match ev {
                AudioEvent::SpeechStart => {
                    pending_barge_in = false;
                    {
                        let mut st = stt_state.0.lock().unwrap_or_else(|e| e.into_inner());
                        st.user_talking = true;
                    }
                    match mode {
                        DuplexMode::Stdio => emit_jsonl(&stt_out, &DuplexEvent::SpeechStart),
                        DuplexMode::Echo if !quiet => eprintln!("  [listening...]"),
                        _ => {}
                    }
                }
                AudioEvent::BargeIn => {
                    pending_barge_in = true;
                    // Bump speech epoch immediately so the TTS worker aborts mid-synthesis too.
                    stt_ctrl.cancel_speech();
                    {
                        let mut st = stt_state.0.lock().unwrap_or_else(|e| e.into_inner());
                        st.user_talking = true;
                        st.barge_in_seen = true;
                    }
                    match mode {
                        DuplexMode::Stdio => emit_jsonl(&stt_out, &DuplexEvent::BargeIn),
                        DuplexMode::Echo if !quiet => eprintln!("  [barge-in! playback cut]"),
                        _ => {}
                    }
                }
                AudioEvent::Utterance {
                    pcm_16k,
                    duration_ms,
                } => {
                    {
                        let mut st = stt_state.0.lock().unwrap_or_else(|e| e.into_inner());
                        st.user_talking = false;
                    }
                    let t0 = Instant::now();
                    let text_res = stt.transcribe(&pcm_16k, &stt_opts).map(|r| r.text);
                    let stt_ms = t0.elapsed().as_millis() as u64;
                    let barged_in = pending_barge_in;
                    pending_barge_in = false;

                    match text_res {
                        Ok(text) => {
                            let clean = text.trim().to_string();
                            if clean.is_empty() {
                                continue;
                            }
                            match mode {
                                DuplexMode::Stdio => {
                                    emit_jsonl(
                                        &stt_out,
                                        &DuplexEvent::Transcript {
                                            text: clean,
                                            duration_ms,
                                            stt_ms,
                                            barged_in,
                                        },
                                    );
                                }
                                DuplexMode::Mcp => {
                                    let mut st =
                                        stt_state.0.lock().unwrap_or_else(|e| e.into_inner());
                                    st.transcripts.push_back(QueuedTranscript {
                                        text: clean,
                                        duration_ms,
                                        stt_ms,
                                        barged_in,
                                    });
                                    stt_state.1.notify_all();
                                }
                                DuplexMode::Echo => {
                                    eprintln!(
                                        "[you] {} ({:.2}s audio | stt {}ms{})",
                                        clean,
                                        duration_ms as f64 / 1000.0,
                                        stt_ms,
                                        if barged_in { " | barged in" } else { "" }
                                    );
                                    let reply = format!("You said: {clean}");
                                    let _ = stt_ctrl.enqueue_speak(None, reply, true, false);
                                }
                            }
                        }
                        Err(err) => match mode {
                            DuplexMode::Stdio => emit_jsonl(
                                &stt_out,
                                &DuplexEvent::Error {
                                    message: format!("STT error: {err:#}"),
                                },
                            ),
                            _ => eprintln!("duplex STT error: {err:#}"),
                        },
                    }
                }
            }
        }
    });

    // 3. Foreground control loop according to mode.
    let res = match mode {
        DuplexMode::Stdio => {
            emit_jsonl(
                &out_mu,
                &DuplexEvent::Ready {
                    tts_model: tts_model_label,
                    tts_voice,
                    stt_model,
                    stt_backend,
                    input_device: audio.input_device_name.clone(),
                    output_device: audio.output_device_name.clone(),
                    aec: aec_enabled,
                },
            );
            run_stdio_loop(&ctrl, &out_mu)
        }
        DuplexMode::Mcp => {
            if !quiet {
                eprintln!(
                    "tiny-voicebox duplex MCP ready (tts={tts_model_label}/{tts_voice}, stt={stt_model}/{stt_backend}, aec={aec_enabled}, mic={}, spk={})",
                    audio.input_device_name, audio.output_device_name
                );
            }
            run_mcp_loop(&ctrl, &out_mu)
        }
        DuplexMode::Echo => {
            eprintln!(
                "tiny-voicebox duplex echo ready (tts={tts_model_label}/{tts_voice}, stt={stt_model}/{stt_backend}, aec={aec_enabled})"
            );
            eprintln!(
                "  mic: {} | speaker: {}",
                audio.input_device_name, audio.output_device_name
            );
            eprintln!(
                "  Speak naturally—interrupt mid-sentence to test barge-in! Press Enter or Ctrl+C to quit."
            );
            let _ = ctrl.enqueue_speak(
                None,
                "Tiny voicebox duplex is live. Go ahead and speak, or interrupt me anytime."
                    .to_string(),
                false,
                false,
            );
            let mut line = String::new();
            let _ = io::stdin().read_line(&mut line);
            Ok(())
        }
    };

    shutdown.store(true, Ordering::Release);
    ctrl.cancel_speech();
    drop(tts_tx);
    let _ = tts_thread.join();
    let _ = stt_thread.join();
    res
}

fn run_stdio_loop(ctrl: &SpeechController, out_mu: &Arc<Mutex<io::Stdout>>) -> Result<()> {
    let stdin = io::stdin();
    let reader = BufReader::new(stdin.lock());
    let mut token_buf = String::new();
    let mut token_id: Option<String> = None;

    for line_res in reader.lines() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        match serde_json::from_str::<StdioCommand>(trimmed) {
            Ok(StdioCommand::Speak {
                id,
                text,
                interrupt,
            }) => {
                if interrupt {
                    token_buf.clear();
                    token_id = None;
                }
                let _ = ctrl.enqueue_speak(id, text, interrupt, false);
            }
            Ok(StdioCommand::SpeakToken { id, delta }) => {
                if id.is_some() {
                    token_id = id;
                }
                token_buf.push_str(&delta);
                while let Some(sent) = pop_ready_sentence(&mut token_buf) {
                    let _ = ctrl.enqueue_speak(token_id.clone(), sent, false, false);
                }
            }
            Ok(StdioCommand::SpeakFlush { id }) => {
                let use_id = id.or_else(|| token_id.take());
                let rem = token_buf.trim().to_string();
                token_buf.clear();
                if !rem.is_empty() {
                    let _ = ctrl.enqueue_speak(use_id, rem, false, false);
                }
            }
            Ok(StdioCommand::Cancel) => {
                token_buf.clear();
                token_id = None;
                ctrl.cancel_speech();
            }
            Ok(StdioCommand::Mute { muted }) => {
                ctrl.set_muted(muted);
            }
            Ok(StdioCommand::Quit) => {
                break;
            }
            Err(err) => {
                emit_jsonl(
                    out_mu,
                    &DuplexEvent::Error {
                        message: format!("Invalid command JSON: {err}"),
                    },
                );
            }
        }
    }
    Ok(())
}

// --------------------------------------------------------------------------- Built-in MCP Server

fn send_mcp_json(out_mu: &Arc<Mutex<io::Stdout>>, v: &Value) {
    if let Ok(line) = serde_json::to_string(v) {
        let mut out = out_mu.lock().unwrap_or_else(|e| e.into_inner());
        let _ = writeln!(out, "{line}");
        let _ = out.flush();
    }
}

fn mcp_tool_result(id: &Value, payload: Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": {
            "content": [
                {
                    "type": "text",
                    "text": payload.to_string()
                }
            ]
        }
    })
}

fn run_mcp_loop(ctrl: &SpeechController, out_mu: &Arc<Mutex<io::Stdout>>) -> Result<()> {
    let stdin = io::stdin();
    let reader = BufReader::new(stdin.lock());

    for line_res in reader.lines() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(req) = serde_json::from_str::<Value>(trimmed) else {
            continue;
        };
        let method = req.get("method").and_then(|v| v.as_str()).unwrap_or("");
        let id = req.get("id").cloned();

        // Notifications (no id) require no response.
        let Some(req_id) = id else {
            continue;
        };

        match method {
            "initialize" => {
                let proto = req
                    .pointer("/params/protocolVersion")
                    .and_then(|v| v.as_str())
                    .unwrap_or("2024-11-05");
                send_mcp_json(
                    out_mu,
                    &json!({
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "protocolVersion": proto,
                            "capabilities": { "tools": {} },
                            "serverInfo": {
                                "name": "tiny-voicebox-duplex",
                                "version": env!("CARGO_PKG_VERSION")
                            }
                        }
                    }),
                );
            }
            "ping" => {
                send_mcp_json(
                    out_mu,
                    &json!({ "jsonrpc": "2.0", "id": req_id, "result": {} }),
                );
            }
            "tools/list" => {
                send_mcp_json(
                    out_mu,
                    &json!({
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "tools": [
                                {
                                    "name": "duplex_listen",
                                    "description": "Wait for and transcribe the user's next spoken utterance (returns immediately if a queued utterance was captured while you were working).",
                                    "inputSchema": {
                                        "type": "object",
                                        "properties": {
                                            "timeout_ms": {
                                                "type": "integer",
                                                "description": "Maximum milliseconds to wait for speech (default: 30000)."
                                            }
                                        }
                                    }
                                },
                                {
                                    "name": "duplex_speak",
                                    "description": "Speak text aloud using local streaming TTS with live barge-in support. Returns immediately by default so you can keep working while speaking.",
                                    "inputSchema": {
                                        "type": "object",
                                        "properties": {
                                            "text": { "type": "string", "description": "Text to speak aloud." },
                                            "wait": { "type": "boolean", "description": "Wait until speech finishes or is interrupted by user barge-in (default: false)." },
                                            "interrupt": { "type": "boolean", "description": "Cancel any currently playing speech before speaking (default: false)." }
                                        },
                                        "required": ["text"]
                                    }
                                },
                                {
                                    "name": "duplex_cancel",
                                    "description": "Immediately stop any active or queued TTS playback.",
                                    "inputSchema": { "type": "object", "properties": {} }
                                },
                                {
                                    "name": "duplex_status",
                                    "description": "Check live full-duplex state (whether user is talking, whether TTS is speaking, and any transcripts queued while you were busy).",
                                    "inputSchema": { "type": "object", "properties": {} }
                                }
                            ]
                        }
                    }),
                );
            }
            "tools/call" => {
                let name = req
                    .pointer("/params/name")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                let args = req
                    .pointer("/params/arguments")
                    .cloned()
                    .unwrap_or_else(|| json!({}));
                let resp = match name {
                    "duplex_listen" => {
                        let timeout_ms = args
                            .get("timeout_ms")
                            .and_then(|v| v.as_u64())
                            .unwrap_or(30_000)
                            .clamp(100, 300_000);
                        match ctrl.pop_transcript(Duration::from_millis(timeout_ms)) {
                            Some(tr) => mcp_tool_result(
                                &req_id,
                                json!({
                                    "status": "ok",
                                    "text": tr.text,
                                    "duration_ms": tr.duration_ms,
                                    "stt_ms": tr.stt_ms,
                                    "barged_in": tr.barged_in
                                }),
                            ),
                            None => mcp_tool_result(&req_id, json!({ "status": "timeout" })),
                        }
                    }
                    "duplex_speak" => {
                        let text = args
                            .get("text")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string();
                        let wait = args.get("wait").and_then(|v| v.as_bool()).unwrap_or(false);
                        let interrupt = args
                            .get("interrupt")
                            .and_then(|v| v.as_bool())
                            .unwrap_or(false);
                        match ctrl.enqueue_speak(None, text, interrupt, wait) {
                            Ok((job_id, interrupted)) => mcp_tool_result(
                                &req_id,
                                json!({
                                    "status": "ok",
                                    "id": job_id,
                                    "interrupted": interrupted
                                }),
                            ),
                            Err(e) => mcp_tool_result(
                                &req_id,
                                json!({ "status": "error", "message": format!("{e:#}") }),
                            ),
                        }
                    }
                    "duplex_cancel" => {
                        ctrl.cancel_speech();
                        mcp_tool_result(&req_id, json!({ "status": "ok" }))
                    }
                    "duplex_status" => {
                        let (speaking, user_talking, muted, barge_in_pending, pending) = {
                            let mut st = ctrl.state.0.lock().unwrap_or_else(|e| e.into_inner());
                            let barge = st.barge_in_seen;
                            st.barge_in_seen = false;
                            let items: Vec<QueuedTranscript> = st.transcripts.drain(..).collect();
                            (
                                st.tts_busy || ctrl.audio.is_playing(),
                                st.user_talking,
                                st.muted,
                                barge,
                                items,
                            )
                        };
                        mcp_tool_result(
                            &req_id,
                            json!({
                                "speaking": speaking,
                                "user_talking": user_talking,
                                "muted": muted,
                                "barge_in_pending": barge_in_pending,
                                "pending_transcripts": pending
                            }),
                        )
                    }
                    other => json!({
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": { "code": -32601, "message": format!("Unknown tool '{other}'") }
                    }),
                };
                send_mcp_json(out_mu, &resp);
            }
            _ => {
                send_mcp_json(
                    out_mu,
                    &json!({
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": { "code": -32601, "message": format!("Method not found: {method}") }
                    }),
                );
            }
        }
    }
    Ok(())
}

// --------------------------------------------------------------------------- Tests

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sentence_splitter_flushes_clean_boundaries() {
        let mut buf = String::from("Hello ");
        assert_eq!(pop_ready_sentence(&mut buf), None);
        buf.push_str("world! Next");
        assert_eq!(pop_ready_sentence(&mut buf).as_deref(), Some("Hello world!"));
        assert_eq!(buf, "Next");
        assert_eq!(pop_ready_sentence(&mut buf), None);
    }
}
