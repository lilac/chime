//! Lossless speculative decoding of the candle ASR device (ownership: WS-V2).
//!
//! The candle twin of `run_speculative_verify_loop` (`model.rs`): the drafters of
//! `crate::spec_decode` (`PreviewVerifyDrafter` for the final flush of a stream,
//! `PromptLookupDrafter` for Pass 2, and the `EAGLE` drafter of WS-E through the same
//! [`SpeculativeDrafter`] trait) only *propose* tokens; every token of the output is the decoder's
//! own greedy choice, so the result is the cold greedy decode and a drafter can never change it
//! (`golden/voice/ARCHITECTURE.md` section 9, contract B10).
//!
//! One pass verifies `[anchor, draft..]` (at most 1 + 7 rows) in a single causal batch
//! ([`Decoder::verify_batch`]): the model's prediction after row `j` is compared with draft token
//! `j + 1`; the first mismatch replaces the draft token with the prediction and the KV cache is
//! rewound to the valid rows (the padded rows of the batch and the rejected drafts are dropped by
//! an in-place offset change, `KvArena::truncate`). When every draft token matches, the prediction
//! after the last row is the next anchor for free, so a pass commits `accepted + 1` tokens.
//!
//! # `EAGLE`
//!
//! No shipped voice pack has a draft head (`has_eagle_drafter()` is false in production, see
//! `golden/voice/ARCHITECTURE.md` section 9.3), and the voice drafter of WS-E (`eagle.rs`, an
//! empty skeleton here, to be built on the kit's `EagleDraftHead`) is not in this tree, so the
//! device never mounts one. The loop is ready for it: a drafter that
//! `needs_hidden()` is handed, after every pass, the final-normed hidden states of the `1 + draft`
//! valid rows (`[1, 1 + draft.len(), hidden]`, `Decoder::argmax_rows` with `want_hidden`), exactly
//! as the reference device does, and the synthetic tests drive such a drafter (and check that it
//! cannot change the output). What the reference also does and this device does not yet is the
//! `EagleVoiceDrafter` set-up: the normed hidden states of the whole prompt after the prefill
//! (`decoder_prefill_with_hidden`) and the prompt embeddings shifted by one token; both are
//! available from `Decoder::forward` / `embed_ids` the day the head exists.
//!
//! The loop mirrors the reference one step for step, including the order of the guards
//! (cancellation, end of sequence, hand-off, repetition loop, budget), because the policy values
//! it returns (`stopped`, `handoff`, `cancelled`) tell the caller whether plain decoding goes on.

use chime_candle::{device::Tensor, kv::KvArena};

use super::{
    audio_tower::backend_err,
    decoder::{Decoded, Decoder},
};
use crate::{
    VoiceError,
    model_config::PreviewCancel,
    spec_decode::{
        MAX_SPEC_DRAFT, PromptLookupDrafter, SpecVerifyOutcome, SpeculativeDrafter,
        detect_repetition_loop,
    },
};

/// Rewinds the cache to its first `valid_offset` positions (`rewind_kv_caches`).
fn rewind(arena: &mut KvArena, valid_offset: usize) -> Result<(), VoiceError> {
    arena
        .truncate(valid_offset)
        .map_err(|e| backend_err("KV rewind", e))
}

/// The prediction after row `row` of a verification pass.
fn pred(preds: &[i32], row: usize) -> Result<i32, VoiceError> {
    preds.get(row).copied().ok_or_else(|| VoiceError::Backend {
        backend: "candle",
        message: format!(
            "verification pass returned {} predictions, row {row} needed",
            preds.len()
        ),
    })
}

/// The unified lossless verification loop shared by every drafter (`run_speculative_verify_loop`).
///
/// `next_tok` is the token the decoder predicted after the last cached position (not yet in the
/// cache, not yet in `out_ids`); `out_ids` receives the committed tokens; `total_cap` bounds
/// `out_ids`. The returned outcome tells the caller what stopped the loop and the token to
/// continue plain decoding from when it handed off.
///
/// # Errors
///
/// [`VoiceError::Backend`] on a device failure or a drafter failure.
pub(super) fn verify_loop<D: SpeculativeDrafter<Tensor>>(
    dec: &Decoder,
    drafter: &mut D,
    mut next_tok: i32,
    out_ids: &mut Vec<i32>,
    total_cap: usize,
    arena: &mut KvArena,
    cancel: Option<PreviewCancel<'_>>,
) -> Result<SpecVerifyOutcome, VoiceError> {
    while out_ids.len() < total_cap {
        if cancel.is_some_and(PreviewCancel::is_cancelled) {
            return Ok(SpecVerifyOutcome::cancelled(next_tok, false));
        }
        if dec.is_eos(next_tok) {
            return Ok(SpecVerifyOutcome::stopped(next_tok, false));
        }
        if !drafter.can_accept_anchor(next_tok) {
            return Ok(SpecVerifyOutcome::handoff(next_tok, false));
        }

        let room_after = total_cap.saturating_sub(out_ids.len() + 1);
        let spec_draft = drafter.propose(out_ids, next_tok, room_after.min(MAX_SPEC_DRAFT))?;
        if spec_draft.is_empty() && drafter.stop_when_empty() {
            return Ok(SpecVerifyOutcome::handoff(next_tok, false));
        }

        out_ids.push(next_tok);
        if let Some(trimmed) = detect_repetition_loop(out_ids) {
            out_ids.truncate(trimmed);
            return Ok(SpecVerifyOutcome::stopped(next_tok, true));
        }
        if out_ids.len() >= total_cap {
            return Ok(SpecVerifyOutcome::stopped(next_tok, false));
        }

        let base_offset = arena.offset();
        #[cfg(test)]
        let anchor = next_tok;
        let (preds, hidden) =
            dec.verify_batch(next_tok, &spec_draft, drafter.needs_hidden(), arena)?;

        let mut matched_all = true;
        let mut accepted = 0usize;
        for (j, &expected) in spec_draft.iter().enumerate() {
            let cand = pred(&preds, j)?;
            if dec.is_eos(cand) {
                return Ok(SpecVerifyOutcome::stopped(next_tok, false));
            }
            if cand == expected {
                out_ids.push(cand);
                accepted += 1;
                if let Some(trimmed) = detect_repetition_loop(out_ids) {
                    out_ids.truncate(trimmed);
                    return Ok(SpecVerifyOutcome::stopped(next_tok, true));
                }
                if out_ids.len() >= total_cap {
                    return Ok(SpecVerifyOutcome::stopped(next_tok, false));
                }
            } else {
                rewind(arena, base_offset + j + 1)?;
                next_tok = cand;
                matched_all = false;
                break;
            }
        }

        if matched_all {
            rewind(arena, base_offset + spec_draft.len() + 1)?;
            next_tok = pred(&preds, spec_draft.len())?;
        }

        drafter.on_verify_result(
            out_ids,
            &spec_draft,
            accepted,
            matched_all,
            next_tok,
            hidden.as_ref(),
        )?;

        #[cfg(test)]
        super::probe::record(|p| {
            p.verify.push(super::probe::VerifyEvent {
                anchor,
                draft: spec_draft.clone(),
                accepted,
                matched_all,
                next_tok,
                out_len: out_ids.len(),
            });
        });

        if !matched_all && drafter.stop_on_mismatch() {
            return Ok(SpecVerifyOutcome::handoff(next_tok, false));
        }
    }
    Ok(SpecVerifyOutcome::stopped(next_tok, false))
}

/// Cursor-guided Prompt-Lookup speculative decoding of a text prompt (Pass 2 `mode: deliver`,
/// `decode_speculative_from_embeds`): prefill, then the verification loop with a
/// [`PromptLookupDrafter`] over `(prev_ids, draft_ids)`. The output equals plain greedy decoding
/// of the same prompt.
///
/// # Errors
///
/// [`VoiceError::Backend`] on a device failure.
pub(super) fn deliver_speculative(
    dec: &Decoder,
    x: &Tensor,
    prev_ids: &[i32],
    draft_ids: &[i32],
    append_tag: Vec<i32>,
    rewrite_tag: Vec<i32>,
    max_tokens: usize,
) -> Result<Decoded, VoiceError> {
    let (_, prompt_len, _) = x.dims3().map_err(|e| backend_err("prompt embeddings", e))?;
    let mut arena = dec.lease(Decoder::arena_positions(prompt_len, max_tokens))?;
    let first = dec.prefill(x, &mut arena)?;
    let mut out_ids = Vec::with_capacity(max_tokens.min(256));
    let mut drafter = PromptLookupDrafter::new(prev_ids, draft_ids, append_tag, rewrite_tag);
    let outcome = verify_loop(
        dec,
        &mut drafter,
        first,
        &mut out_ids,
        max_tokens,
        &mut arena,
        None,
    )?;
    Ok(Decoded {
        ids: out_ids,
        hit_loop: outcome.hit_repetition_loop,
        cancelled: false,
    })
}
