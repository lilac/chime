//! Backend-neutral speculative-decoding policy: the lossless verify loop's outcome type, the
//! [`SpeculativeDrafter`] strategy trait, the two weight-free drafters (`PreviewVerifyDrafter`,
//! `PromptLookupDrafter`) and the repetition / hallucination guards.
//!
//! Moved verbatim out of `model.rs` so a second backend reuses the exact same policy instead of
//! re-implementing it. The only edit is that [`SpeculativeDrafter`] is generic over the device
//! hidden-state type `H` (MLX `Array`, candle `Tensor`), which the weight-free drafters ignore.

use crate::VoiceError;

pub(crate) struct SpecVerifyOutcome {
    // fields below are read by the device verify loop
    pub(crate) next_tok: i32,
    pub(crate) hit_repetition_loop: bool,
    pub(crate) stopped: bool,
    pub(crate) cancelled: bool,
}

impl SpecVerifyOutcome {
    pub(crate) const fn stopped(next_tok: i32, hit_repetition_loop: bool) -> Self {
        Self {
            next_tok,
            hit_repetition_loop,
            stopped: true,
            cancelled: false,
        }
    }

    pub(crate) const fn handoff(next_tok: i32, hit_repetition_loop: bool) -> Self {
        Self {
            next_tok,
            hit_repetition_loop,
            stopped: false,
            cancelled: false,
        }
    }

    pub(crate) const fn cancelled(next_tok: i32, hit_repetition_loop: bool) -> Self {
        Self {
            next_tok,
            hit_repetition_loop,
            stopped: true,
            cancelled: true,
        }
    }
}

/// Unified draft strategy for lossless speculative verification.
///
/// `H` is the device hidden-state tensor handed back after verification (only `EAGLE` drafters
/// read it).
pub(crate) trait SpeculativeDrafter<H> {
    fn can_accept_anchor(&self, _next_tok: i32) -> bool {
        true
    }

    fn stop_when_empty(&self) -> bool {
        false
    }

    fn stop_on_mismatch(&self) -> bool {
        false
    }

    fn needs_hidden(&self) -> bool {
        false
    }

    fn propose(
        &mut self,
        out_ids: &[i32],
        next_tok: i32,
        max_draft: usize,
    ) -> Result<Vec<i32>, VoiceError>;

    fn on_verify_result(
        &mut self,
        out_ids: &[i32],
        spec_draft: &[i32],
        accepted: usize,
        matched_all: bool,
        next_tok: i32,
        verified_hidden: Option<&H>,
    ) -> Result<(), VoiceError>;
}

/// Verifies the latest streaming preview continuation in parallel warp-aligned (`L = 8`) Metal
/// batches on final flush, resyncing forward across local 1-token insertions/substitutions so a
/// single mid-sentence diff in a 100-char utterance never falls back to cold token-by-token decode.
pub(crate) struct PreviewVerifyDrafter<'a> {
    verify_draft: &'a [i32],
    vpos: usize,
    miss_streak: usize,
}

impl<'a> PreviewVerifyDrafter<'a> {
    const MAX_RESYNC_LOOKAHEAD: usize = 12;
    const MAX_MISS_STREAK: usize = 6;

    pub(crate) const fn new(verify_draft: &'a [i32]) -> Self {
        Self {
            verify_draft,
            vpos: 0,
            miss_streak: 0,
        }
    }

    /// Finds the earliest forward position `p >= vpos` (within `MAX_RESYNC_LOOKAHEAD`) matching
    /// `next_tok`, preferring a 2-token `(prev_tok, next_tok)` alignment when available.
    fn find_resync_pos(&self, out_ids: &[i32], next_tok: i32) -> Option<usize> {
        let len = self.verify_draft.len();
        if self.vpos >= len {
            return None;
        }
        if self.verify_draft[self.vpos] == next_tok {
            return Some(self.vpos);
        }
        let end = (self.vpos + Self::MAX_RESYNC_LOOKAHEAD).min(len);
        if let Some(&prev_tok) = out_ids.last() {
            for p in self.vpos.max(1)..end {
                if self.verify_draft[p] == next_tok && self.verify_draft[p - 1] == prev_tok {
                    return Some(p);
                }
            }
        }
        (self.vpos..end).find(|&p| self.verify_draft[p] == next_tok)
    }
}

impl<H> SpeculativeDrafter<H> for PreviewVerifyDrafter<'_> {
    fn can_accept_anchor(&self, _next_tok: i32) -> bool {
        self.vpos < self.verify_draft.len() && self.miss_streak < Self::MAX_MISS_STREAK
    }

    fn stop_when_empty(&self) -> bool {
        self.vpos >= self.verify_draft.len() || self.miss_streak >= Self::MAX_MISS_STREAK
    }

    fn stop_on_mismatch(&self) -> bool {
        false
    }

    fn propose(
        &mut self,
        out_ids: &[i32],
        next_tok: i32,
        max_draft: usize,
    ) -> Result<Vec<i32>, VoiceError> {
        let Some(anchor_pos) = self.find_resync_pos(out_ids, next_tok) else {
            self.miss_streak += 1;
            return Ok(Vec::new());
        };
        self.vpos = anchor_pos;
        self.miss_streak = 0;
        let rem_after = self.verify_draft.len().saturating_sub(self.vpos + 1);
        let k = rem_after.min(max_draft);
        if k == 0 {
            self.vpos = self.verify_draft.len();
            return Ok(Vec::new());
        }
        Ok(self.verify_draft[(self.vpos + 1)..(self.vpos + 1 + k)].to_vec())
    }

    fn on_verify_result(
        &mut self,
        _out_ids: &[i32],
        spec_draft: &[i32],
        accepted: usize,
        matched_all: bool,
        _next_tok: i32,
        _verified_hidden: Option<&H>,
    ) -> Result<(), VoiceError> {
        if spec_draft.is_empty() {
            return Ok(());
        }
        if matched_all {
            self.vpos = (self.vpos + 1 + spec_draft.len()).min(self.verify_draft.len());
        } else {
            // Advance past the anchor plus all accepted tokens so the very next `propose` resyncs
            // immediately from the exact mismatch boundary instead of abandoning the rest of the
            // long-utterance preview.
            self.vpos = (self.vpos + 1 + accepted).min(self.verify_draft.len());
        }
        Ok(())
    }
}

/// Cursor-guided Prompt-Lookup Speculative Drafter (`PLD`) for Pass 2 `mode: deliver`.
pub(crate) struct PromptLookupDrafter<'a> {
    prev_ids: &'a [i32],
    draft_ids: &'a [i32],
    append_tag: Vec<i32>,
    rewrite_tag: Vec<i32>,
    is_rewrite: bool,
    header_done: bool,
    primary_cursor: usize,
    matched_header_spec: bool,
    matched_end: Option<usize>,
}

impl<'a> PromptLookupDrafter<'a> {
    pub(crate) const fn new(
        prev_ids: &'a [i32],
        draft_ids: &'a [i32],
        append_tag: Vec<i32>,
        rewrite_tag: Vec<i32>,
    ) -> Self {
        Self {
            prev_ids,
            draft_ids,
            append_tag,
            rewrite_tag,
            is_rewrite: false,
            header_done: false,
            primary_cursor: 0,
            matched_header_spec: false,
            matched_end: None,
        }
    }
}

impl<H> SpeculativeDrafter<H> for PromptLookupDrafter<'_> {
    fn propose(
        &mut self,
        out_ids: &[i32],
        next_tok: i32,
        max_draft: usize,
    ) -> Result<Vec<i32>, VoiceError> {
        let mut with_anchor = Vec::with_capacity(out_ids.len() + 1);
        with_anchor.extend_from_slice(out_ids);
        with_anchor.push(next_tok);

        let mut just_finished_header = false;
        if !self.header_done {
            if !self.append_tag.is_empty() && with_anchor == self.append_tag {
                self.header_done = true;
                self.is_rewrite = false;
                just_finished_header = true;
                self.primary_cursor = 0;
            } else if !self.rewrite_tag.is_empty() && with_anchor == self.rewrite_tag {
                self.header_done = true;
                self.is_rewrite = true;
                just_finished_header = true;
                self.primary_cursor = 0;
            } else if with_anchor.len() >= self.append_tag.len().max(self.rewrite_tag.len()) + 2 {
                self.header_done = true;
            }
        }

        self.matched_header_spec = false;
        self.matched_end = None;
        if max_draft == 0 {
            return Ok(Vec::new());
        }

        if !self.header_done
            && !self.append_tag.is_empty()
            && with_anchor.len() < self.append_tag.len()
            && self.append_tag.starts_with(&with_anchor)
        {
            self.matched_header_spec = true;
            let rem_hdr = &self.append_tag[with_anchor.len()..];
            let mut buf = Vec::with_capacity(max_draft);
            let hdr_take = rem_hdr.len().min(max_draft);
            buf.extend_from_slice(&rem_hdr[..hdr_take]);
            let body_room = max_draft.saturating_sub(buf.len());
            buf.extend_from_slice(&self.draft_ids[..self.draft_ids.len().min(body_room)]);
            return Ok(buf);
        }

        if !self.header_done
            && !self.rewrite_tag.is_empty()
            && with_anchor.len() < self.rewrite_tag.len()
            && self.rewrite_tag.starts_with(&with_anchor)
        {
            self.matched_header_spec = true;
            let rem_hdr = &self.rewrite_tag[with_anchor.len()..];
            let mut buf = Vec::with_capacity(max_draft);
            let hdr_take = rem_hdr.len().min(max_draft);
            buf.extend_from_slice(&rem_hdr[..hdr_take]);
            let body_room = max_draft.saturating_sub(buf.len());
            let primary = if self.prev_ids.is_empty() {
                self.draft_ids
            } else {
                self.prev_ids
            };
            buf.extend_from_slice(&primary[..primary.len().min(body_room)]);
            return Ok(buf);
        }

        if just_finished_header {
            let primary = if self.is_rewrite && !self.prev_ids.is_empty() {
                self.prev_ids
            } else {
                self.draft_ids
            };
            let take = primary.len().min(max_draft);
            self.matched_end = Some(0);
            return Ok(primary[..take].to_vec());
        }

        let (primary, secondary) = if self.is_rewrite {
            (self.prev_ids, self.draft_ids)
        } else {
            (self.draft_ids, self.prev_ids)
        };
        let (draft, matched_end) = lookup_prompt_draft(
            primary,
            secondary,
            &with_anchor,
            self.primary_cursor,
            max_draft,
        );
        self.matched_end = matched_end;
        Ok(draft)
    }

    fn on_verify_result(
        &mut self,
        out_ids: &[i32],
        _spec_draft: &[i32],
        accepted: usize,
        _matched_all: bool,
        _next_tok: i32,
        _verified_hidden: Option<&H>,
    ) -> Result<(), VoiceError> {
        if self.matched_header_spec && !self.header_done {
            if !self.append_tag.is_empty() && out_ids.starts_with(&self.append_tag) {
                self.header_done = true;
                self.is_rewrite = false;
                self.primary_cursor = out_ids.len() - self.append_tag.len();
            } else if !self.rewrite_tag.is_empty() && out_ids.starts_with(&self.rewrite_tag) {
                self.header_done = true;
                self.is_rewrite = true;
                self.primary_cursor = out_ids.len() - self.rewrite_tag.len();
            }
        }
        if let Some(start_pos) = self.matched_end
            && accepted > 0
        {
            self.primary_cursor = start_pos + accepted;
        }
        Ok(())
    }
}

/// Warp-aligned speculative verification window (`1` anchor token + up to `7` draft tokens =
/// `L = 8`), matching Apple Silicon MLX's fast `M <= 8` `qmv` matrix-vector kernel for both
/// 4-bit decoder layers and the 8-bit `120k` `lm_head`.
pub(crate) const MAX_SPEC_DRAFT: usize = 7;
pub(crate) const SPEC_VERIFY_LEN: usize = MAX_SPEC_DRAFT + 1;

/// Packs `[next_tok, draft...]` into a fixed verification shape (`L = 1` or `L = 8`) to prevent
/// Metal JIT pipeline recompilation across varying draft lengths.
pub(crate) fn pack_spec_verify_ids(next_tok: i32, draft: &[i32]) -> Vec<i32> {
    let k = draft.len();
    if k == 0 {
        return vec![next_tok];
    }
    let mut v = vec![0_i32; SPEC_VERIFY_LEN];
    v[0] = next_tok;
    v[1..=k].copy_from_slice(draft);
    v
}

/// Searches `primary` forward from `cursor` (then wrapping around, then `secondary`) for the
/// longest matching suffix of `generated` (`n = 3, 2, 1`) and returns `(draft_tokens,
/// matched_primary_start)` so repeated particles (`的`, `，`) advance monotonically through long
/// utterances instead of colliding with earlier occurrences.
pub(crate) fn lookup_prompt_draft(
    primary: &[i32],
    secondary: &[i32],
    generated: &[i32],
    cursor: usize,
    max_draft: usize,
) -> (Vec<i32>, Option<usize>) {
    if max_draft == 0 || generated.is_empty() {
        return (Vec::new(), None);
    }
    for n in (1..=3.min(generated.len())).rev() {
        let needle = &generated[generated.len() - n..];
        if primary.len() > n {
            let max_i = primary.len() - n;
            let start_i = cursor.saturating_sub(n).min(max_i);
            // Scan forward from monotonic cursor first, then earlier prefix if needed.
            for i in (start_i..max_i).chain(0..start_i) {
                if &primary[i..i + n] == needle {
                    let start = i + n;
                    let end = (start + max_draft).min(primary.len());
                    return (primary[start..end].to_vec(), Some(start));
                }
            }
        }
        if secondary.len() > n {
            for i in 0..(secondary.len() - n) {
                if &secondary[i..i + n] == needle {
                    let start = i + n;
                    let end = (start + max_draft).min(secondary.len());
                    return (secondary[start..end].to_vec(), None);
                }
            }
        }
    }
    (Vec::new(), None)
}

pub(crate) fn longest_common_prefix(a: &[i32], b: &[i32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

/// Detects trailing single-token (`>= 8` identical tokens) or multi-token n-gram (`period 2..=8`,
/// `>= 4` consecutive identical blocks, e.g. `用户，继续，用户，继续，...`) repetition loops.
/// Returns the trimmed length keeping only the first copy of the repeated cycle.
pub(crate) fn detect_repetition_loop(ids: &[i32]) -> Option<usize> {
    let n = ids.len();
    if n >= 8 && ids[n - 8..].iter().all(|&t| t == ids[n - 1]) {
        return Some(n - 7);
    }
    for period in 2..=8 {
        let span = period * 4;
        if n < span {
            continue;
        }
        let tail = &ids[n - period..n];
        if ids[n - period * 2..n - period] == *tail
            && ids[n - period * 3..n - period * 2] == *tail
            && ids[n - span..n - period * 3] == *tail
        {
            return Some(n - period * 3);
        }
    }
    None
}

/// Flags ASR outputs that either entered a repetition loop or emitted physically implausible
/// token counts relative to audio duration (a reliable signature of system-prompt echo
/// hallucinations on quiet audio onset).
pub(crate) fn is_suspicious_asr_output(
    out_ids: &[i32],
    hit_loop: bool,
    asr_tag_id: i32,
    pcm_len: usize,
) -> bool {
    if hit_loop {
        return true;
    }
    let text_tokens = out_ids
        .iter()
        .position(|&id| id == asr_tag_id)
        .map_or(out_ids.len(), |pos| out_ids.len().saturating_sub(pos + 1));
    let max_plausible = (pcm_len * 10 / 16_000).saturating_add(18);
    text_tokens > max_plausible
}

pub(crate) fn feat_out_len(input_len: usize) -> usize {
    let leave = input_len % 100;
    let extra = if leave == 0 {
        0
    } else {
        let f1 = (leave - 1) / 2 + 1;
        let f2 = (f1 - 1) / 2 + 1;
        (f2 - 1) / 2 + 1
    };
    extra + (input_len / 100) * 13
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;
    use crate::model_config::PreviewCancel;

    #[test]
    fn test_lookup_prompt_draft_advances_cursor_past_repeated_tokens() {
        // Repeated token `99` (e.g. `的` / `，`) appears at index 1 and index 5.
        let primary = [10, 99, 20, 21, 22, 99, 30, 31, 32];
        let secondary = [50, 51, 52, 53];
        // At cursor=0, matching `99` picks the first span `[20, 21, 22]`.
        let (d1, pos1) = lookup_prompt_draft(&primary, &secondary, &[99], 0, 3);
        assert_eq!(d1, vec![20, 21, 22]);
        assert_eq!(pos1, Some(2));
        // After advancing cursor to 5, matching `99` picks the forward span `[30, 31, 32]`!
        let (d2, pos2) = lookup_prompt_draft(&primary, &secondary, &[99], 5, 3);
        assert_eq!(d2, vec![30, 31, 32]);
        assert_eq!(pos2, Some(6));
        // Secondary fallback works when primary has no match.
        let (d3, pos3) = lookup_prompt_draft(&primary, &secondary, &[50, 51], 5, 2);
        assert_eq!(d3, vec![52, 53]);
        assert_eq!(pos3, None);
    }

    #[test]
    fn test_detect_repetition_loop_single_and_multi_token() {
        // Normal speech with natural 2x repetition must never trigger.
        assert_eq!(detect_repetition_loop(&[10, 20, 30, 10, 20, 30]), None);
        assert_eq!(detect_repetition_loop(&[5, 5, 5, 5, 5, 5, 5]), None);

        // Single-token 8x run triggers and trims to 1 copy.
        assert_eq!(
            detect_repetition_loop(&[1, 2, 5, 5, 5, 5, 5, 5, 5, 5]),
            Some(3)
        );

        // 4-token cycle (`用户，继续，`) repeated 4x triggers and trims to 1 copy.
        let mut cycle = vec![100, 101];
        for _ in 0..4 {
            cycle.extend_from_slice(&[11, 12, 13, 12]);
        }
        assert_eq!(detect_repetition_loop(&cycle), Some(6));
    }

    #[test]
    fn test_is_suspicious_asr_output_token_rate_guard() {
        // 0.5s of audio (`8000` samples) allows at most 5 + 18 = 23 text tokens.
        let mut ok_ids = vec![151_704];
        ok_ids.extend(0..10);
        assert!(!is_suspicious_asr_output(&ok_ids, false, 151_704, 8_000));
        assert!(is_suspicious_asr_output(&ok_ids, true, 151_704, 8_000));

        // 40 tokens on 0.5s of audio is a clear prompt-echo hallucination.
        let mut echo_ids = vec![151_704];
        echo_ids.extend(0..40);
        assert!(is_suspicious_asr_output(&echo_ids, false, 151_704, 8_000));
    }

    #[test]
    fn test_preview_cancel_and_spec_verify_packing() {
        let generation = AtomicU64::new(4);
        let tok = PreviewCancel::new(&generation, 4);
        assert!(!tok.is_cancelled());
        generation.fetch_add(1, Ordering::Release);
        assert!(tok.is_cancelled());

        assert_eq!(pack_spec_verify_ids(42, &[]), vec![42]);
        assert_eq!(
            pack_spec_verify_ids(42, &[10, 20, 30]),
            vec![42, 10, 20, 30, 0, 0, 0, 0]
        );
        assert_eq!(
            pack_spec_verify_ids(1, &[2, 3, 4, 5, 6, 7, 8]),
            vec![1, 2, 3, 4, 5, 6, 7, 8]
        );
    }

    #[test]
    fn test_preview_verify_drafter_resyncs_past_mid_sentence_diff() {
        let preview: Vec<i32> = (100..130).collect();
        let mut drafter = PreviewVerifyDrafter::new(&preview);
        // Step 1: exact match on anchor 100 -> proposes 101..=107
        let p1 = SpeculativeDrafter::<()>::propose(&mut drafter, &[], 100, 7).unwrap_or_default();
        assert_eq!(p1, vec![101, 102, 103, 104, 105, 106, 107]);
        // Suppose token 103 mismatched (only 2 draft tokens 101, 102 accepted) -> next_tok = 999
        let _ = SpeculativeDrafter::<()>::on_verify_result(
            &mut drafter,
            &[100, 101, 102],
            &p1,
            2,
            false,
            999,
            None,
        );
        assert!(!SpeculativeDrafter::<()>::stop_on_mismatch(&drafter));
        // Token 999 is a 1-token substitution: propose returns empty without aborting
        assert!(SpeculativeDrafter::<()>::can_accept_anchor(&drafter, 999));
        let p_miss = SpeculativeDrafter::<()>::propose(&mut drafter, &[100, 101, 102], 999, 7)
            .unwrap_or_default();
        assert_eq!(p_miss, Vec::<i32>::new());
        assert!(!SpeculativeDrafter::<()>::stop_when_empty(&drafter));
        // Next token 104 resyncs cleanly into preview and proposes 105..=111!
        let p2 = SpeculativeDrafter::<()>::propose(&mut drafter, &[100, 101, 102, 999], 104, 7)
            .unwrap_or_default();
        assert_eq!(p2, vec![105, 106, 107, 108, 109, 110, 111]);
    }
}
