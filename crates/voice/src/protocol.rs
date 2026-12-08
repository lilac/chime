//! Binary length-prefixed framing protocol between the Chime IME host process and the isolated
//! `Chime --voice-worker` subprocess over anonymous pipes/sockets (zero disk writes).

use std::io::{self, Read, Write};

use serde::{Deserialize, Serialize};

use crate::{VoiceError, VoiceOutputStyle};

/// Maximum single protocol frame size (`16 MiB`, plenty for 1 s PCM chunks or text replies).
const MAX_FRAME_BYTES: usize = 16 * 1024 * 1024;

/// Messages sent from the host IME to `--voice-worker`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum HostMsg {
    /// Starts a new dictation utterance; loads `model_dir` lazily if not already resident.
    Init {
        /// Monotonic host session identifier echoed back on every [`WorkerMsg`] for this
        /// utterance so stale replies from an earlier session can never mutate a newer session.
        #[serde(default)]
        session_id: u64,
        /// Directory containing `model.safetensors`, `voice_config.json`, `vocab.json`,
        /// `merges.txt`.
        model_dir: String,
        /// Optional read-only context / personal entity biasing text.
        system_prompt: String,
        /// Emit incremental streaming previews while recording.
        live_preview: bool,
        /// Maximum recording duration in seconds.
        max_record_secs: u64,
        /// Post-processing output style (`raw`, `light_clean`, `written_polish`).
        #[serde(default)]
        output_style: VoiceOutputStyle,
        /// Optional immediately preceding committed voice utterance eligible for pure-voice
        /// in-place `[REPLACE]` repair (only populated within a short window when the caret
        /// remains at the end of that utterance).
        #[serde(default)]
        prev_commit: String,
    },
    /// Signals key release; worker runs final decode on the full utterance and emits `Final`.
    Flush,
    /// Aborts the active utterance without exiting the warm worker process.
    Cancel,
    /// Dynamically updates the worker's idle auto-exit timeout (`0` = stay resident forever;
    /// `> 0` = exit cleanly after that many seconds of inactivity).
    SetIdleTimeout {
        /// Idle timeout in seconds (`0` disables idle auto-exit).
        idle_timeout_secs: u64,
    },
    /// Asks the worker process to exit cleanly so the OS reclaims 100% of unified memory.
    Shutdown,
}

/// Structured per-utterance flight-recorder telemetry emitted by `--voice-worker` on `Final`.
///
/// Always carries lightweight text/timing diagnostics (`0` disk I/O); when `debug_mode` is enabled
/// via `debug_dir:`, `wav_path` also records the exact 16 kHz mono WAV file saved locally for
/// offline replay and scoring.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VoiceDebugTrace {
    /// Raw Pass 1 acoustic transcript before Pass 2 delivery.
    #[serde(default)]
    pub pass1_draft: String,
    /// Lifetime personal entities dynamically recalled by `< 0.5 ms` Phonetic RAG.
    #[serde(default)]
    pub rag_terms: Vec<String>,
    /// Unparsed Pass 2 raw output (`[APPEND]...` / `[REWRITE]...` / `[NOOP]`).
    #[serde(default)]
    pub pass2_raw: String,
    /// True if the host `[NOOP]` anti-swallow guard overrode a stray `[NOOP]` on a real sentence.
    #[serde(default)]
    pub noop_guarded: bool,
    /// Pass 1 acoustic decode duration in milliseconds.
    #[serde(default)]
    pub pass1_ms: u64,
    /// Pass 2 text-only delivery duration in milliseconds.
    #[serde(default)]
    pub pass2_ms: u64,
    /// Recorded audio duration in milliseconds.
    #[serde(default)]
    pub audio_ms: u64,
    /// Optional local 16 kHz WAV file path when `voice.debug_mode` is enabled.
    #[serde(default)]
    pub wav_path: Option<String>,
    /// Loaded voice model pack version stamp (e.g. `wave9-a8e8d4@fb1977f5` + any attached
    /// `LoRA`s).
    #[serde(default)]
    pub model_version: String,
    /// Structured JSON snapshot of per-stage intermediate outputs (`post_guard`, `post_scaffold`,
    /// `guard_reason`, `scaffold_changed`, `worker_final`) for offline debugging & graduation.
    #[serde(default)]
    pub stage_trace: String,
}

/// Messages sent from `--voice-worker` back to the host IME.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum WorkerMsg {
    /// Worker has started cold-loading model weights into unified memory (not emitted when
    /// reusing an already-warm resident model).
    Loading {
        /// Host session identifier echoed from [`HostMsg::Init`].
        #[serde(default)]
        session_id: u64,
    },
    /// Worker loaded (or reused) the model and is ready for PCM frames.
    Ready {
        /// Host session identifier echoed from [`HostMsg::Init`].
        #[serde(default)]
        session_id: u64,
        /// True when the loaded voice pack natively supports `mode: written` prosodic rewriting.
        #[serde(default)]
        native_written: bool,
    },
    /// Incremental streaming transcript while user is still holding the hotkey (active tail).
    Partial {
        /// Host session identifier echoed from [`HostMsg::Init`].
        #[serde(default)]
        session_id: u64,
        /// Active uncommitted tail transcript so far.
        text: String,
        /// True when the model indicates this utterance is revising `prev_commit` in place.
        #[serde(default)]
        replace_prev: bool,
    },
    /// Finalized rolling segment committed mid-utterance during long dictations so `markedText`
    /// stays short and completed paragraphs can never be lost on cutoff or client XPC limits.
    CommitSegment {
        /// Host session identifier echoed from [`HostMsg::Init`].
        #[serde(default)]
        session_id: u64,
        /// Finalized punctuated segment ready for immediate permanent `insertText`.
        text: String,
    },
    /// Final trailing transcript after `Flush`.
    Final {
        /// Host session identifier echoed from [`HostMsg::Init`].
        #[serde(default)]
        session_id: u64,
        /// Final punctuated tail transcript (empty when `replace_prev` deletes `prev_commit` or
        /// when `noop` discards an aborted draft).
        text: String,
        /// True when the model indicates `text` replaces `prev_commit` in place (`[REWRITE]` /
        /// `[REPLACE]`).
        #[serde(default)]
        replace_prev: bool,
        /// True when the model indicates the current draft was aborted (`[NOOP]`) so the host
        /// inserts nothing and leaves `prev_commit` intact.
        #[serde(default)]
        noop: bool,
        /// Structured per-utterance flight-recorder trace (Pass 1 draft, RAG terms, Pass 2 raw,
        /// timings, and optional local WAV path in debug mode).
        #[serde(default)]
        debug: Option<VoiceDebugTrace>,
    },
    /// Non-fatal or fatal recognition error.
    Error {
        /// Host session identifier echoed from [`HostMsg::Init`] (`0` for transport-level errors).
        #[serde(default)]
        session_id: u64,
        /// Human-readable error summary.
        message: String,
    },
}

impl WorkerMsg {
    /// Returns the echoed host session identifier (`0` if unspecified / transport-level).
    #[must_use]
    pub const fn session_id(&self) -> u64 {
        match self {
            Self::Loading { session_id }
            | Self::Ready { session_id, .. }
            | Self::Partial { session_id, .. }
            | Self::CommitSegment { session_id, .. }
            | Self::Final { session_id, .. }
            | Self::Error { session_id, .. } => *session_id,
        }
    }
}

const TAG_JSON: u8 = 1;
const TAG_PCM: u8 = 2;

/// Writes a JSON control message as `[tag=1][u32 len][utf8 json]`.
///
/// # Errors
///
/// Returns [`VoiceError`] on serialization or I/O failure.
pub fn write_json_frame<W: Write, T: Serialize>(w: &mut W, msg: &T) -> Result<(), VoiceError> {
    let payload = serde_json::to_vec(msg)
        .map_err(|e| VoiceError::Protocol(format!("serialize failed: {e}")))?;
    if payload.len() > MAX_FRAME_BYTES {
        return Err(VoiceError::Protocol("outbound JSON frame too large".into()));
    }
    let len_u32 = u32::try_from(payload.len())
        .map_err(|_| VoiceError::Protocol("outbound JSON frame too large".into()))?;
    w.write_all(&[TAG_JSON])?;
    w.write_all(&len_u32.to_le_bytes())?;
    w.write_all(&payload)?;
    w.flush()?;
    Ok(())
}

/// Writes raw `f32` little-endian PCM samples as `[tag=2][u32 byte_len][pcm bytes]`.
///
/// # Errors
///
/// Returns [`VoiceError`] on oversized buffer or I/O failure.
pub fn write_pcm_frame<W: Write>(w: &mut W, samples: &[f32]) -> Result<(), VoiceError> {
    let byte_len = samples.len().saturating_mul(4);
    if byte_len > MAX_FRAME_BYTES {
        return Err(VoiceError::Protocol("outbound PCM frame too large".into()));
    }
    let byte_len_u32 = u32::try_from(byte_len)
        .map_err(|_| VoiceError::Protocol("outbound PCM frame too large".into()))?;
    let mut buf = Vec::with_capacity(5 + byte_len);
    buf.push(TAG_PCM);
    buf.extend_from_slice(&byte_len_u32.to_le_bytes());
    for &s in samples {
        buf.extend_from_slice(&s.to_le_bytes());
    }
    w.write_all(&buf)?;
    w.flush()?;
    Ok(())
}

/// Decoded inbound frame from the host.
#[derive(Debug)]
pub enum InboundHostFrame {
    /// Control message.
    Control(HostMsg),
    /// `16 kHz` mono `f32` PCM samples.
    Pcm(Vec<f32>),
    /// Clean end-of-stream (host closed pipe).
    Eof,
}

/// Reads the next host frame from `r`.
///
/// # Errors
///
/// Returns [`VoiceError`] on framing corruption or unexpected I/O errors.
pub fn read_host_frame<R: Read>(r: &mut R) -> Result<InboundHostFrame, VoiceError> {
    let mut tag = [0u8; 1];
    match r.read_exact(&mut tag) {
        Ok(()) => {}
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(InboundHostFrame::Eof),
        Err(e) => return Err(VoiceError::Io(e)),
    }
    let mut len_buf = [0u8; 4];
    r.read_exact(&mut len_buf)?;
    let len = u32::from_le_bytes(len_buf) as usize;
    if len > MAX_FRAME_BYTES {
        return Err(VoiceError::Protocol(format!(
            "inbound frame exceeds limit: {len}"
        )));
    }
    let mut payload = vec![0u8; len];
    r.read_exact(&mut payload)?;

    match tag[0] {
        TAG_JSON => {
            let msg: HostMsg = serde_json::from_slice(&payload)
                .map_err(|e| VoiceError::Protocol(format!("invalid host JSON: {e}")))?;
            Ok(InboundHostFrame::Control(msg))
        }
        TAG_PCM => {
            if !len.is_multiple_of(4) {
                return Err(VoiceError::Protocol(
                    "PCM payload length not multiple of 4".into(),
                ));
            }
            let mut pcm = Vec::with_capacity(len / 4);
            for chunk in payload.as_chunks::<4>().0 {
                pcm.push(f32::from_le_bytes(*chunk));
            }
            Ok(InboundHostFrame::Pcm(pcm))
        }
        other => Err(VoiceError::Protocol(format!("unknown frame tag {other}"))),
    }
}

/// Reads the next [`WorkerMsg`] from `r` (returns `Ok(None)` on clean EOF).
///
/// # Errors
///
/// Returns [`VoiceError`] on framing corruption or I/O failure.
pub fn read_worker_msg<R: Read>(r: &mut R) -> Result<Option<WorkerMsg>, VoiceError> {
    let mut tag = [0u8; 1];
    match r.read_exact(&mut tag) {
        Ok(()) => {}
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(VoiceError::Io(e)),
    }
    if tag[0] != TAG_JSON {
        return Err(VoiceError::Protocol(format!(
            "unexpected worker frame tag {}",
            tag[0]
        )));
    }
    let mut len_buf = [0u8; 4];
    r.read_exact(&mut len_buf)?;
    let len = u32::from_le_bytes(len_buf) as usize;
    if len > MAX_FRAME_BYTES {
        return Err(VoiceError::Protocol(format!(
            "worker frame exceeds limit: {len}"
        )));
    }
    let mut payload = vec![0u8; len];
    r.read_exact(&mut payload)?;
    let msg: WorkerMsg = serde_json::from_slice(&payload)
        .map_err(|e| VoiceError::Protocol(format!("invalid worker JSON: {e}")))?;
    Ok(Some(msg))
}
