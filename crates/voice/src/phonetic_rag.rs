//! Sub-millisecond Lifetime Personal Memory Phonetic RAG (`Pass 1 -> Pass 2`).
//!
//! Indexes up to hundreds of lifetime personal entities (typed keyboard habits + past spoken
//! entities + custom `.imepack` phrases) by Mandarin fuzzy-normalized syllable signatures so that
//! right after Pass 1 emits an acoustic draft (e.g. `"……就像受精体……离现在的圣下门很远……"`),
//! Chime retrieves matching personal terms (`瘦金体`, `上下文`) in `< 0.5 ms` regardless of how
//! far back in time or context they were last used, and injects them dynamically into Pass 2's
//! `terms:` prompt.

use std::{
    collections::{HashMap, HashSet},
    path::Path,
};

use chime_lexicon::CompiledDict;
use chime_phonetics::{SyllableId, lookup_syllable};
use pinyin::ToPinyinMulti;

/// A single CJK entry in the lifetime phonetic memory index.
#[derive(Debug, Clone)]
struct PhoneticEntry {
    surface: String,
    /// Primary fuzzy-normalized syllable sequence (one per CJK character).
    fuzzy_syls: Vec<String>,
    /// Rank priority (smaller index in the pre-ranked lifetime list = higher personal frequency).
    rank: usize,
}

/// A single ASCII / alphanumeric / mixed-script entry in the unified bilingual phonetic memory
/// index (e.g. `4-bit`, `Hydrogen`, `worktree`, `Qwen3`, `Fn`, `A100`).
#[derive(Debug, Clone)]
struct BilingualEntry {
    surface: String,
    compact_lower: String,
    alpha_raw: String,
    alpha_skel: String,
    digit_syls: Vec<&'static str>,
    rank: usize,
}

/// In-memory unified bilingual phonetic index over a user's lifetime high-information personal
/// entities (both CJK Mandarin and ASCII / alphanumeric / mixed tech terms).
#[derive(Debug, Default, Clone)]
pub struct PhoneticMemoryIndex {
    /// Exact fuzzy-key (`"sou|jin|ti"`) -> indices into `entries`.
    exact: HashMap<String, Vec<usize>>,
    /// Entries grouped by character length (`2..=6`) for fast 1-syllable near-phonetic scans on
    /// 3..=5 char spans (`圣下门` -> `上下文`).
    by_len: HashMap<usize, Vec<usize>>,
    entries: Vec<PhoneticEntry>,
    /// Unified ASCII / alphanumeric / mixed-script personal entities matched via general
    /// cross-lingual digit-to-Mandarin + Metaphone-style consonant-skeleton alignment.
    bilingual_entries: Vec<BilingualEntry>,
}

impl PhoneticMemoryIndex {
    /// Returns all indexed CJK and bilingual personal entity surfaces (ordered by priority) for
    /// decoding-time hotword prefix trie construction (`clade:RFC-64` M3.2).
    #[must_use]
    pub fn all_terms(&self) -> Vec<String> {
        let mut out = Vec::with_capacity(self.entries.len() + self.bilingual_entries.len());
        for e in &self.entries {
            out.push(e.surface.clone());
        }
        for b in &self.bilingual_entries {
            out.push(b.surface.clone());
        }
        out
    }

    /// Builds a unified bilingual phonetic index from pre-ranked lifetime personal entity surfaces
    /// (highest priority first), covering BOTH CJK 2..=6 char entities (with heteronym &
    /// near-phonetic support) AND ASCII/alphanumeric/mixed entities (`4-bit`, `Hydrogen`, `Fn`,
    /// `worktree`, `Qwen3`) through one general phonetic retrieval path.
    #[must_use]
    pub fn from_terms<'a, I>(terms: I) -> Self
    where
        I: IntoIterator<Item = &'a str>,
    {
        let mut idx = Self::default();
        let mut seen = HashSet::new();
        for (rank, raw) in terms.into_iter().enumerate() {
            let surf = raw.trim();
            if surf.is_empty() || !seen.insert(surf.to_string()) {
                continue;
            }
            let chars: Vec<char> = surf.chars().collect();
            let len = chars.len();
            if (2..=6).contains(&len) && chars.iter().all(|&c| is_cjk_han(c)) {
                let per_char_opts: Vec<Vec<String>> =
                    chars.iter().map(|&c| char_fuzzy_syllables(c)).collect();
                if per_char_opts.iter().any(Vec::is_empty) {
                    continue;
                }
                let primary: Vec<String> = per_char_opts.iter().map(|v| v[0].clone()).collect();
                let entry_idx = idx.entries.len();
                idx.entries.push(PhoneticEntry {
                    surface: surf.to_string(),
                    fuzzy_syls: primary,
                    rank,
                });
                idx.by_len.entry(len).or_default().push(entry_idx);

                // Index primary + up to 4 heteronym combinations so multi-pronunciation words like
                // `重`/`长`/`行` match reliably.
                let mut keys = Vec::with_capacity(4);
                expand_keys(
                    &per_char_opts,
                    0,
                    &mut Vec::with_capacity(len),
                    &mut keys,
                    4,
                );
                for key in keys {
                    idx.exact.entry(key).or_default().push(entry_idx);
                }
            } else if surf.chars().any(|c| c.is_ascii_alphanumeric())
                && let Some(be) = build_bilingual_entry(surf, rank)
            {
                idx.bilingual_entries.push(be);
            }
        }
        idx
    }

    /// Returns `true` when the index has no indexed personal entities.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty() && self.bilingual_entries.is_empty()
    }

    /// Scans Pass 1 `draft` for both CJK spans (exact fuzzy pinyin + 1-syllable near-phonetic) and
    /// ASCII / alphanumeric / cross-lingual spans (compact lexical match, cross-lingual Mandarin
    /// digit + consonant-skeleton match such as `四比特 -> 4-bit`, and general English phonetic
    /// skeleton match such as `Hydrgen / Hedger -> Hydrogen`), returning up to `max_hits` entities
    /// ordered by match strength and personal rank.
    #[must_use]
    pub fn retrieve_for_draft(&self, draft: &str, max_hits: usize) -> Vec<String> {
        if self.is_empty() || max_hits == 0 || draft.trim().is_empty() {
            return Vec::new();
        }
        let chars: Vec<char> = draft.chars().collect();
        let n = chars.len();

        // Precompute fuzzy syllables once per character in `draft` (`O(n)`).
        let char_opts: Vec<Vec<String>> = chars
            .iter()
            .map(|&c| {
                if is_cjk_han(c) {
                    char_fuzzy_syllables(c)
                } else {
                    Vec::new()
                }
            })
            .collect();

        // Track `(tier, rank)` per matched CJK entry_idx:
        //   tier 0 = exact fuzzy-pinyin match (`受精体 -> 瘦金体`),
        //   tier 1 = strong near-phonetic match on 3..=5 chars (`圣下门 -> 上下文`).
        let mut best_match: HashMap<usize, (u8, usize)> = HashMap::new();

        if !self.entries.is_empty() && n >= 2 {
            for span_len in (2..=5).rev() {
                if n < span_len {
                    continue;
                }
                for start in 0..=(n - span_len) {
                    if (start..start + span_len).any(|i| char_opts[i].is_empty()) {
                        continue;
                    }
                    let span_str: String = chars[start..start + span_len].iter().collect();

                    // 1. Exact fuzzy-pinyin lookup (handles `in/ing`, `en/eng`, `an/ang`, `z/zh`,
                    //    `c/ch`, `s/sh`, `n/l`, `f/h`, and heteronyms in O(1)).
                    let mut span_keys = Vec::with_capacity(4);
                    expand_keys(
                        &char_opts[start..start + span_len],
                        0,
                        &mut Vec::with_capacity(span_len),
                        &mut span_keys,
                        4,
                    );
                    for key in &span_keys {
                        if let Some(indices) = self.exact.get(key) {
                            for &eidx in indices {
                                let entry = &self.entries[eidx];
                                if entry.surface == span_str {
                                    continue;
                                }
                                best_match
                                    .entry(eidx)
                                    .and_modify(|cur| {
                                        if (0, entry.rank) < *cur {
                                            *cur = (0, entry.rank);
                                        }
                                    })
                                    .or_insert((0, entry.rank));
                            }
                        }
                    }

                    // 2. Near-phonetic match (3..=5 char tier 1, 2-char medial-glide tier 2).
                    self.scan_near_phonetic_span(
                        &char_opts[start..start + span_len],
                        &span_str,
                        &mut best_match,
                    );
                }
            }
        }

        let mut hits: Vec<(u8, usize, String)> = best_match
            .into_iter()
            .map(|(eidx, (tier, rank))| (tier, rank, self.entries[eidx].surface.clone()))
            .collect();

        if !self.bilingual_entries.is_empty() {
            let draft_ctx = DraftBilingualContext::new(draft, &chars, &char_opts);
            for be in &self.bilingual_entries {
                if let Some(tier) = draft_ctx.match_tier(be) {
                    hits.push((tier, be.rank, be.surface.clone()));
                }
            }
        }

        hits.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let mut out = Vec::with_capacity(max_hits);
        for (_, _, surf) in hits {
            if !out.contains(&surf) {
                out.push(surf);
                if out.len() >= max_hits {
                    break;
                }
            }
        }
        out
    }

    fn scan_near_phonetic_span(
        &self,
        span_opts: &[Vec<String>],
        span_str: &str,
        best_match: &mut HashMap<usize, (u8, usize)>,
    ) {
        let span_len = span_opts.len();
        let span_primary: Vec<&str> = span_opts.iter().map(|v| v[0].as_str()).collect();
        if let Some(cands) = self.by_len.get(&span_len) {
            for &eidx in cands {
                if best_match.contains_key(&eidx) {
                    continue;
                }
                let entry = &self.entries[eidx];
                if entry.surface == span_str {
                    continue;
                }
                if span_len >= 3 {
                    if is_near_phonetic_match(&span_primary, &entry.fuzzy_syls) {
                        best_match.insert(eidx, (1, entry.rank));
                    }
                } else if span_len == 2
                    && is_two_char_medial_glide_match(&span_primary, &entry.fuzzy_syls)
                {
                    best_match.insert(eidx, (2, entry.rank));
                }
            }
        }
        // 1-dropped-syllable subsequence match for 5..=6 char personal entities (`span_len >= 4`):
        // catches unstressed syllable elision in fast Mandarin speech (`地性原理` [4] ->
        // `第一性原理` [5]) while requiring >= 2 exact matching Hanzi characters so ordinary 3-char
        // phrases (`种问题` in `这种问题`) can never falsely collide with 4-char entities
        // (`中文字体`, #762).
        if (4..=5).contains(&span_len)
            && let Some(longer_cands) = self.by_len.get(&(span_len + 1))
        {
            for &eidx in longer_cands {
                if best_match.contains_key(&eidx) {
                    continue;
                }
                let entry = &self.entries[eidx];
                if is_one_dropped_syllable_match(&span_primary, &entry.fuzzy_syls)
                    && shared_hanzi_count(span_str, &entry.surface) >= 2
                {
                    best_match.insert(eidx, (1, entry.rank));
                }
            }
        }
    }

    /// Deterministically repairs unambiguous 1-dropped-syllable personal entity slips on 5..=6 char
    /// CJK entities (e.g. `地性原理` -> `第一性原理`) when Pass 2 leaves them uncorrected.
    #[must_use]
    pub fn apply_dropped_syllable_entity_repairs(&self, text: &str) -> String {
        if self.entries.is_empty() || text.chars().count() < 4 {
            return text.to_string();
        }
        let chars: Vec<char> = text.chars().collect();
        let n = chars.len();
        let char_opts: Vec<Vec<String>> = chars
            .iter()
            .map(|&c| {
                if is_cjk_han(c) {
                    char_fuzzy_syllables(c)
                } else {
                    Vec::new()
                }
            })
            .collect();

        let mut out = String::with_capacity(text.len() + 8);
        let mut i = 0;
        let mut changed = false;
        while i < n {
            let mut matched: Option<(usize, &str)> = None;
            for span_len in (4..=5).rev() {
                if i + span_len > n {
                    continue;
                }
                if (i..i + span_len).any(|k| char_opts[k].is_empty()) {
                    continue;
                }
                let Some(longer_cands) = self.by_len.get(&(span_len + 1)) else {
                    continue;
                };
                let span_str: String = chars[i..i + span_len].iter().collect();
                let span_primary: Vec<&str> = char_opts[i..i + span_len]
                    .iter()
                    .map(|v| v[0].as_str())
                    .collect();
                let mut best: Option<(usize, &str)> = None;
                for &eidx in longer_cands {
                    let entry = &self.entries[eidx];
                    if is_one_dropped_syllable_match(&span_primary, &entry.fuzzy_syls)
                        && shared_hanzi_count(&span_str, &entry.surface) >= 2
                        && best.is_none_or(|(r, _)| entry.rank < r)
                    {
                        best = Some((entry.rank, entry.surface.as_str()));
                    }
                }
                if let Some((_, surf)) = best {
                    // Guard: skip if the longer entity is ALREADY present at this position.
                    let existing: String = chars[i..n.min(i + span_len + 1)].iter().collect();
                    if existing != surf {
                        matched = Some((span_len, surf));
                        break;
                    }
                }
            }
            if let Some((consume, replacement)) = matched {
                out.push_str(replacement);
                i += consume;
                changed = true;
            } else {
                out.push(chars[i]);
                i += 1;
            }
        }
        if changed { out } else { text.to_string() }
    }

    /// Deterministically repairs out-of-vocabulary (OOV) ASCII ASR slips — including multi-word
    /// ASR splits (`C NAPS`/`Z Maps` -> `Synapse`, `To B F M`/`To be FM` -> `ToBFM`) as well as
    /// single-token slips (`Ligan`/`Ligang` -> `ligand`, `Phlour` -> `Fluor`, `Cilera`/`Celia` ->
    /// `Cilia`, `Cinaps`/`cineapps` -> `Synapse`, `cappies` -> `Capsid`) — on the fast
    /// `EditTagger` path without ever touching real common English words present in `en_dict`.
    #[must_use]
    pub fn apply_english_oov_entity_repairs(
        &self,
        text: &str,
        en_dict: Option<&CompiledDict>,
    ) -> String {
        if self.bilingual_entries.is_empty() {
            return text.to_string();
        }
        let cjk_translit_fixed = self.apply_cjk_translit_entity_repairs(text);
        if !cjk_translit_fixed.bytes().any(|b| b.is_ascii_alphabetic()) {
            return cjk_translit_fixed;
        }
        let split_fixed = self.apply_split_ascii_entity_repairs(&cjk_translit_fixed);
        let bytes = split_fixed.as_bytes();
        let n = bytes.len();
        let mut out = String::with_capacity(n + 8);
        let mut i = 0usize;
        let mut changed = split_fixed != text;

        while i < n {
            if !bytes[i].is_ascii_alphabetic() {
                let ch = split_fixed[i..].chars().next().unwrap_or(' ');
                out.push(ch);
                i += ch.len_utf8();
                continue;
            }
            let start = i;
            while i < n && (bytes[i].is_ascii_alphanumeric() || matches!(bytes[i], b'_' | b'-')) {
                i += 1;
            }
            let tok = &split_fixed[start..i];
            if tok.len() >= 4 && tok.bytes().all(|b| b.is_ascii_alphabetic()) {
                let lower = tok.to_ascii_lowercase();
                let left_cjk = split_fixed[..start]
                    .trim_end()
                    .chars()
                    .next_back()
                    .is_some_and(is_cjk_han);
                let right_cjk = split_fixed[i..]
                    .trim_start()
                    .chars()
                    .next()
                    .is_some_and(is_cjk_han);
                let cjk_embedded = left_cjk || right_cjk;
                let en_lp = en_dict
                    .and_then(|dict| dict.lookup_english(&lower))
                    .map(|e| e.log_prob);
                // OOV words (`en_lp.is_none() || lp < -11.5`) qualify anywhere; rare non-common
                // English words (`lp < -8.5`, e.g. `Flare` / `Celia`) qualify ONLY when embedded
                // directly inside Chinese speech and matching an exact consonant skeleton
                // (`skel_dist == 0`, `char_dist <= 2`) of a personal entity (`Fluor`, `Cilia`).
                let is_oov = en_lp.is_none_or(|lp| lp < -11.5);
                let is_cjk_embedded_rare = cjk_embedded && en_lp.is_some_and(|lp| lp < -8.5);
                if (is_oov || is_cjk_embedded_rare)
                    && let Some(replacement) = self.find_best_english_oov_entity(&lower, !is_oov)
                    && replacement != tok
                {
                    out.push_str(replacement);
                    changed = true;
                    continue;
                }
            }
            out.push_str(tok);
        }
        if changed { out } else { text.to_string() }
    }

    /// Repairs multi-word space-split ASR renderings of single personal English entities:
    /// - Exact compact matches (`To B F M` -> `ToBFM`, `work tree` -> `worktree`),
    /// - Single-letter orphan splits (`C NAPS` / `C Naps` / `Z Maps` -> `Synapse`), excluding real
    ///   English pronouns/articles `a` and `I`,
    /// - Acronym-ending splits (`To be FM` -> `ToBFM`).
    fn apply_split_ascii_entity_repairs(&self, text: &str) -> String {
        let bytes = text.as_bytes();
        let n = bytes.len();
        let mut words: Vec<(usize, usize, &str)> = Vec::new();
        let mut i = 0usize;
        while i < n {
            if bytes[i].is_ascii_alphanumeric() {
                let s = i;
                while i < n && bytes[i].is_ascii_alphanumeric() {
                    i += 1;
                }
                words.push((s, i, &text[s..i]));
            } else {
                i += 1;
            }
        }
        if words.len() < 2 {
            return text.to_string();
        }
        let mut out = String::with_capacity(n);
        let mut last_byte = 0usize;
        let mut widx = 0usize;
        let mut changed = false;

        while widx < words.len() {
            let mut matched: Option<(usize, &str)> = None;
            for span_len in (2..=4).rev() {
                if widx + span_len > words.len() {
                    continue;
                }
                let contiguous_spaces = (0..span_len - 1)
                    .all(|k| &text[words[widx + k].1..words[widx + k + 1].0] == " ");
                if !contiguous_spaces {
                    continue;
                }
                let slice = &words[widx..widx + span_len];
                if !slice
                    .iter()
                    .all(|(_, _, w)| w.bytes().all(|b| b.is_ascii_alphanumeric()))
                {
                    continue;
                }
                let mut joined = String::new();
                for (_, _, w) in slice {
                    joined.push_str(&w.to_ascii_lowercase());
                }
                if joined.len() < 4 {
                    continue;
                }
                // 1. Exact compact match (`To B F M` -> `ToBFM`, `work tree` -> `worktree`).
                if let Some(be) = self
                    .bilingual_entries
                    .iter()
                    .find(|be| be.compact_lower == joined && be.compact_lower.len() >= 4)
                {
                    matched = Some((span_len, be.surface.as_str()));
                    break;
                }
                // 2. Single-letter orphan split (`C NAPS` / `C Naps` / `Z Maps` -> `Synapse`).
                let first_w = slice[0].2;
                let second_w = slice[1].2;
                if span_len == 2
                    && first_w.len() == 1
                    && !matches!(first_w.as_bytes()[0].to_ascii_lowercase(), b'a' | b'i')
                    && second_w.len() >= 3
                    && joined.bytes().all(|b| b.is_ascii_alphabetic())
                    && let Some(surf) = self.find_best_orphan_split_entity(&joined)
                {
                    matched = Some((span_len, surf));
                    break;
                }
                // 3. Acronym-ending split (`To be FM` -> `ToBFM`).
                let last_w = slice[span_len - 1].2;
                let ends_with_acronym =
                    last_w.len() >= 2 && last_w.bytes().all(|b| b.is_ascii_uppercase());
                if ends_with_acronym
                    && joined.bytes().all(|b| b.is_ascii_alphabetic())
                    && let Some(surf) = self.find_best_english_oov_entity(&joined, true)
                {
                    matched = Some((span_len, surf));
                    break;
                }
            }
            if let Some((consume, replacement)) = matched {
                let byte_start = words[widx].0;
                let byte_end = words[widx + consume - 1].1;
                out.push_str(&text[last_byte..byte_start]);
                out.push_str(replacement);
                last_byte = byte_end;
                widx += consume;
                changed = true;
            } else {
                widx += 1;
            }
        }
        if !changed {
            return text.to_string();
        }
        out.push_str(&text[last_byte..]);
        out
    }

    fn find_best_orphan_split_entity(&self, joined_lower: &str) -> Option<&str> {
        // Note: in `C NAPS` (`cnaps`), leading `c` before `n` is pronounced soft `'s'` because the
        // speaker said `sy-napse` and ASR emitted letter `"C"` (`see`) + `"NAPS"`. Treat leading
        // single-letter `"c"` as soft `'s'` when computing the split skeleton!
        let mut norm_for_skel = joined_lower.to_string();
        if norm_for_skel.starts_with('c') {
            norm_for_skel.replace_range(0..1, "s");
        }
        let tok_skel = cross_lingual_voicing_fold(&english_phonetic_key(&norm_for_skel));
        if tok_skel.len() < 3 {
            return None;
        }
        let tok_lead = tok_skel.as_bytes()[0];
        let mut best: Option<(usize, usize, usize, &str)> = None;
        for be in &self.bilingual_entries {
            if !be.digit_syls.is_empty()
                || be.alpha_raw.len() < 5
                || !be.surface.bytes().all(|b| b.is_ascii_alphabetic())
            {
                continue;
            }
            let target_skel = cross_lingual_voicing_fold(&be.alpha_skel);
            if target_skel.len() < 3 || target_skel.as_bytes()[0] != tok_lead {
                continue;
            }
            let skel_dist = ascii_edit_distance(&tok_skel, &target_skel);
            if skel_dist > 1 {
                continue;
            }
            let len_diff = joined_lower.len().abs_diff(be.alpha_raw.len());
            let char_dist = ascii_edit_distance(&norm_for_skel, &be.alpha_raw);
            let ok = if skel_dist == 0 {
                len_diff <= 2
            } else {
                target_skel.len() >= 4 && len_diff <= 2 && char_dist <= 4
            };
            if !ok {
                continue;
            }
            let key = (skel_dist, char_dist, be.rank, be.surface.as_str());
            if best.is_none_or(|cur| (key.0, key.1, key.2) < (cur.0, cur.1, cur.2)) {
                best = Some(key);
            }
        }
        best.map(|(_, _, _, s)| s)
    }

    /// Repairs Mandarin phonetic transliterations of personal ASCII entities (`西利亚` -> `Cilia`,
    /// `xi|li|ya` -> `silia` == `cilia`) across 3..=5 char CJK spans with zero stopword chars and
    /// exact or distance-1 transliteration parity (zero hardcoded word tables).
    fn apply_cjk_translit_entity_repairs(&self, text: &str) -> String {
        const STOP_CHARS: &[char] = &[
            '的', '了', '是', '在', '我', '你', '他', '她', '不', '要', '这', '那', '有', '没',
            '也', '都', '就', '说', '把', '被', '让', '给', '和', '与', '很', '会', '能', '可',
            '一', '个', '人', '现', '时', '候', '什', '么', '样',
        ];
        if !text.chars().any(is_cjk_han) {
            return text.to_string();
        }
        let targets: Vec<(String, &str)> = self
            .bilingual_entries
            .iter()
            .filter(|be| {
                be.digit_syls.is_empty()
                    && be.alpha_raw.len() >= 5
                    && be.surface.bytes().all(|b| b.is_ascii_alphabetic())
            })
            .map(|be| {
                (
                    normalize_en_for_translit(&be.alpha_raw),
                    be.surface.as_str(),
                )
            })
            .collect();
        if targets.is_empty() {
            return text.to_string();
        }
        let chars: Vec<char> = text.chars().collect();
        let n = chars.len();
        let char_py: Vec<Option<String>> = chars
            .iter()
            .map(|&c| {
                if is_cjk_han(c) && !STOP_CHARS.contains(&c) {
                    c.to_pinyin_multi()
                        .and_then(|m| m.into_iter().next())
                        .map(|py| py.plain().to_string())
                } else {
                    None
                }
            })
            .collect();

        let mut out = String::with_capacity(text.len());
        let mut i = 0usize;
        let mut changed = false;
        while i < n {
            let mut matched: Option<(usize, &str)> = None;
            for span_len in (3..=5).rev() {
                if i + span_len > n {
                    continue;
                }
                if (i..i + span_len).any(|k| char_py[k].is_none()) {
                    continue;
                }
                let mut norm_py = String::new();
                for syl in char_py.iter().skip(i).take(span_len).flatten() {
                    let piece = normalize_pinyin_syl_for_translit(syl);
                    for ch in piece.chars() {
                        if !norm_py.ends_with(ch) {
                            norm_py.push(ch);
                        }
                    }
                }
                if norm_py.len() < 4 {
                    continue;
                }
                for (en_norm, surf) in &targets {
                    if en_norm == &norm_py
                        || (en_norm.len() >= 6
                            && en_norm.as_bytes()[0] == norm_py.as_bytes()[0]
                            && ascii_edit_distance(en_norm, &norm_py) <= 1)
                    {
                        matched = Some((span_len, *surf));
                        break;
                    }
                }
                if matched.is_some() {
                    break;
                }
            }
            if let Some((consume, surf)) = matched {
                out.push_str(surf);
                i += consume;
                changed = true;
            } else {
                out.push(chars[i]);
                i += 1;
            }
        }
        if changed { out } else { text.to_string() }
    }

    fn find_best_english_oov_entity(
        &self,
        lower_oov: &str,
        strict_exact_skel: bool,
    ) -> Option<&str> {
        // Invalid English onset `c` + consonant (`cnaps` from ASR rendering `sy-napse` as `C` +
        // `naps`) is pronounced soft `'s'`, not hard `'k'` (#808).
        let mut skel_input = lower_oov.to_string();
        if let Some(b1) = lower_oov.as_bytes().get(1).copied()
            && lower_oov.starts_with('c')
            && !matches!(
                b1,
                b'a' | b'e' | b'i' | b'o' | b'u' | b'y' | b'h' | b'k' | b'l' | b'r'
            )
        {
            skel_input.replace_range(0..1, "s");
        }
        let tok_skel = cross_lingual_voicing_fold(&english_phonetic_key(&skel_input));
        if tok_skel.len() < 2 {
            return None;
        }
        let tok_lead = tok_skel.as_bytes()[0];
        let mut best: Option<(usize, usize, usize, &str)> = None;

        for be in &self.bilingual_entries {
            if !be.digit_syls.is_empty()
                || be.alpha_raw.len() < 4
                || !be.surface.bytes().all(|b| b.is_ascii_alphabetic())
            {
                continue;
            }
            // Exact case-insensitive match to a personal OOV entity -> restore canonical casing.
            if be.alpha_raw == lower_oov {
                return Some(be.surface.as_str());
            }
            let target_skel = cross_lingual_voicing_fold(&be.alpha_skel);
            if target_skel.len() < 2 {
                continue;
            }
            if target_skel.as_bytes()[0] != tok_lead {
                continue;
            }
            let skel_dist = ascii_edit_distance(&tok_skel, &target_skel);
            if strict_exact_skel {
                if skel_dist != 0 {
                    continue;
                }
            } else if skel_dist > 1 {
                continue;
            }
            let char_dist = ascii_edit_distance(lower_oov, &be.alpha_raw);
            let min_len = lower_oov.len().min(be.alpha_raw.len());
            let max_char_dist = if strict_exact_skel {
                2
            } else if skel_dist == 0 {
                if target_skel.len() >= 4 && lower_oov.len().abs_diff(be.alpha_raw.len()) <= 2 {
                    usize::MAX
                } else if min_len >= 5 {
                    3
                } else {
                    2
                }
            } else if min_len >= 5 {
                2
            } else {
                1
            };
            if char_dist > max_char_dist {
                continue;
            }
            let key = (skel_dist, char_dist, be.rank, be.surface.as_str());
            if best.is_none_or(|cur| (key.0, key.1, key.2) < (cur.0, cur.1, cur.2)) {
                best = Some(key);
            }
        }
        best.map(|(_, _, _, s)| s)
    }
}

fn shared_hanzi_count(a: &str, b: &str) -> usize {
    a.chars().filter(|&ch| b.contains(ch)).count()
}

/// Normalizes an English entity spelling into a simplified phonetic form for cross-lingual
/// Mandarin transliteration matching (`Cilia` -> `silia`, `Sy...` -> `si...`, `ph` -> `f`).
fn normalize_en_for_translit(lower: &str) -> String {
    let mut s = lower.replace("ph", "f");
    if s.starts_with("ci") || s.starts_with("ce") || s.starts_with("cy") {
        s.replace_range(0..1, "s");
    }
    s.chars().map(|c| if c == 'y' { 'i' } else { c }).collect()
}

/// Normalizes a plain Mandarin Pinyin syllable for cross-lingual English transliteration
/// (`xi` -> `si`, `ya` -> `ia`, `yu` -> `iu`, `ye` -> `ie`, preserving exact `l` vs `n`).
fn normalize_pinyin_syl_for_translit(plain_syl: &str) -> String {
    let mut s = plain_syl.to_string();
    if s.starts_with("xi") {
        s.replace_range(0..1, "s");
    } else if s.starts_with('y') && s.len() >= 2 {
        s.replace_range(0..1, "i");
    }
    s
}

/// Returns `true` when `short_syls` (length `k >= 3`) matches `long_syls` (length `k + 1`) as an
/// exact ordered subsequence with identical first AND last fuzzy syllables (e.g. `di|xing|yuan|li`
/// inside `di|yi|xing|yuan|li`).
fn is_one_dropped_syllable_match(short_syls: &[&str], long_syls: &[String]) -> bool {
    let k = short_syls.len();
    if k < 3 || long_syls.len() != k + 1 {
        return false;
    }
    if short_syls[0] != long_syls[0] || short_syls[k - 1] != long_syls[k] {
        return false;
    }
    let mut si = 0;
    for ls in long_syls {
        if si < k && short_syls[si] == ls.as_str() {
            si += 1;
        }
    }
    si == k
}

fn build_bilingual_entry(surface: &str, rank: usize) -> Option<BilingualEntry> {
    let lower = surface.to_ascii_lowercase();
    let compact_lower: String = lower
        .chars()
        .filter(|c| !c.is_whitespace() && !matches!(c, '-' | '_' | '.'))
        .collect();
    if compact_lower.len() < 2 {
        return None;
    }
    let alpha_raw: String = lower.chars().filter(char::is_ascii_alphabetic).collect();
    let alpha_skel = english_phonetic_key(&alpha_raw);
    let digit_syls: Vec<&'static str> = lower.chars().filter_map(digit_to_mandarin_fuzzy).collect();
    Some(BilingualEntry {
        surface: surface.to_string(),
        compact_lower,
        alpha_raw,
        alpha_skel,
        digit_syls,
        rank,
    })
}

/// Universal Mandarin fuzzy-syllable reading for ASCII digits `'0'..='9'`, allowing general
/// cross-lingual alignment between spoken Mandarin numerals (`四比特`, `八比特`, `三核心`) and
/// alphanumeric tech entities (`4-bit`, `8-bit`, `3-core`) with zero per-word rules.
const fn digit_to_mandarin_fuzzy(c: char) -> Option<&'static str> {
    match c {
        '0' => Some("lin"),
        '1' => Some("yi"),
        '2' => Some("er"),
        '3' => Some("san"),
        '4' => Some("si"),
        '5' => Some("wu"),
        '6' => Some("liu"),
        '7' => Some("qi"),
        '8' => Some("ba"),
        '9' => Some("jiu"),
        _ => None,
    }
}

/// General Metaphone-style consonant-skeleton reducer for ASCII English words:
/// collapses standard English phonetic digraphs (`ph -> f`, `ck/q -> k`, `sh/ch/zh -> x`,
/// `dg -> j`, soft `c/g -> s/j`), strips interior vowels & silent `h`, and deduplicates adjacent
/// consonants (e.g. `Hydrogen -> hdrjn`, `Hydrgen -> hdrjn`, `Hedger -> hdjr`, `bit -> bt`,
/// `worktree -> wrktr`).
fn english_phonetic_key(word: &str) -> String {
    let bytes: Vec<u8> = word
        .bytes()
        .filter(u8::is_ascii_alphabetic)
        .map(|b| b.to_ascii_lowercase())
        .collect();
    if bytes.is_empty() {
        return String::new();
    }
    let mut out = String::with_capacity(bytes.len());
    let mut push_dedup = |c: char| {
        if !out.ends_with(c) {
            out.push(c);
        }
    };
    let n = bytes.len();
    let mut i = 0usize;
    while i < n {
        let b = bytes[i];
        let next = bytes.get(i + 1).copied().unwrap_or(0);
        if b == b'p' && next == b'h' {
            push_dedup('f');
            i += 2;
            continue;
        }
        if matches!(b, b's' | b'c' | b'z') && next == b'h' {
            push_dedup('x');
            i += 2;
            continue;
        }
        if b == b'd' && next == b'g' {
            push_dedup('j');
            i += 2;
            continue;
        }
        if b == b'c' && next == b'k' {
            push_dedup('k');
            i += 2;
            continue;
        }
        match b {
            b'a' | b'e' | b'i' | b'o' | b'u' | b'y' => {
                if i == 0 {
                    push_dedup(b as char);
                }
            }
            b'h' => {
                if i == 0 {
                    push_dedup('h');
                }
            }
            b'c' => {
                if matches!(next, b'e' | b'i' | b'y') {
                    push_dedup('s');
                } else {
                    push_dedup('k');
                }
            }
            b'g' => {
                if matches!(next, b'e' | b'i' | b'y') {
                    push_dedup('j');
                } else {
                    push_dedup('g');
                }
            }
            b'q' => push_dedup('k'),
            b'v' => push_dedup('f'),
            b'z' => push_dedup('s'),
            _ => push_dedup(b as char),
        }
        i += 1;
    }
    out
}

/// Extracts the leading phonetic consonant of a fuzzy Mandarin Pinyin syllable for cross-lingual
/// English-loanword alignment (`bi -> b`, `te -> t`, `ka -> k`, `fu -> f`).
fn cjk_syllable_consonant(fuzzy_syl: &str) -> Option<char> {
    let bytes = fuzzy_syl.as_bytes();
    let b = *bytes.first()?;
    if b == b'c' && bytes.get(1) == Some(&b'h')
        || b == b's' && bytes.get(1) == Some(&b'h')
        || b == b'z' && bytes.get(1) == Some(&b'h')
    {
        return Some('x');
    }
    match b {
        b'p' | b'b' => Some('b'),
        b't' | b'd' => Some('t'),
        b'k' | b'g' => Some('k'),
        b'q' | b'j' => Some('j'),
        b'z' | b'c' | b's' => Some('s'),
        b'a'..=b'z' => Some(b as char),
        _ => None,
    }
}

/// Normalizes voicing pairs (`p/b`, `t/d`, `k/g`) so cross-lingual Mandarin transliterations
/// (`比特` -> `bt`, `吉比特` -> `jbt`) align cleanly with English consonant skeletons.
fn cross_lingual_voicing_fold(skel: &str) -> String {
    skel.chars()
        .map(|c| match c {
            'p' => 'b',
            'd' => 't',
            'g' => 'k',
            other => other,
        })
        .collect()
}

/// Optimal String Alignment (Damerau-Levenshtein) distance allowing adjacent consonant
/// transpositions (`rt <-> tr` in `postmortem <-> postmodern`) at unit cost.
fn ascii_edit_distance(a: &str, b: &str) -> usize {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    let m = ab.len();
    let n = bb.len();
    if m == 0 {
        return n;
    }
    if n == 0 {
        return m;
    }
    let mut dp = vec![vec![0usize; n + 1]; m + 1];
    for (i, row) in dp.iter_mut().enumerate().take(m + 1) {
        row[0] = i;
    }
    for (j, cell) in dp[0].iter_mut().enumerate().take(n + 1) {
        *cell = j;
    }
    for i in 1..=m {
        for j in 1..=n {
            let cost = usize::from(ab[i - 1] != bb[j - 1]);
            let mut best = (dp[i - 1][j] + 1)
                .min(dp[i][j - 1] + 1)
                .min(dp[i - 1][j - 1] + cost);
            if i > 1 && j > 1 && ab[i - 1] == bb[j - 2] && ab[i - 2] == bb[j - 1] {
                best = best.min(dp[i - 2][j - 2] + 1);
            }
            dp[i][j] = best;
        }
    }
    dp[m][n]
}

struct DraftBilingualContext {
    lower: String,
    compact: String,
    ascii_words: Vec<(String, String)>,
    /// Linearized sequence of `(fuzzy_mandarin_syl, folded_consonant, original_char)` across CJK
    /// chars & digits in `draft`, enabling general cross-lingual alignment (`四比特` <-> `4-bit`,
    /// `八比特` <-> `8-bit`) without any word-specific rules.
    spoken_syls: Vec<(String, Option<char>, Option<char>)>,
}

/// Converts a contiguous Mandarin numeral slice (`一百`, `八百`, `二十四`, `一零零`, `五`, `两百`)
/// into its Arabic decimal string (`100`, `800`, `24`, `100`, `5`, `200`).
fn parse_mandarin_numeral_run(run: &[char]) -> Option<String> {
    if run.is_empty() {
        return None;
    }
    let digit_val = |c: char| -> Option<u64> {
        match c {
            '零' | '〇' => Some(0),
            '一' | '幺' => Some(1),
            '二' | '两' | '俩' => Some(2),
            '三' => Some(3),
            '四' => Some(4),
            '五' => Some(5),
            '六' => Some(6),
            '七' => Some(7),
            '八' => Some(8),
            '九' => Some(9),
            _ => None,
        }
    };
    let unit_val = |c: char| -> Option<u64> {
        match c {
            '十' => Some(10),
            '百' => Some(100),
            '千' => Some(1000),
            _ => None,
        }
    };

    let has_unit = run.iter().any(|&c| unit_val(c).is_some());
    if !has_unit {
        let mut out = String::with_capacity(run.len());
        for &c in run {
            let d = digit_val(c)?;
            out.push(char::from(b'0' + u8::try_from(d).ok()?));
        }
        return Some(out);
    }

    let mut total = 0u64;
    let mut current: Option<u64> = None;
    for &c in run {
        if let Some(d) = digit_val(c) {
            current = Some(d);
        } else {
            let u = unit_val(c)?;
            let mult = current.unwrap_or(1);
            total = total.saturating_add(mult.saturating_mul(u));
            current = None;
        }
    }
    if let Some(rem) = current {
        total = total.saturating_add(rem);
    }
    Some(total.to_string())
}

fn is_mandarin_numeral_char(c: char) -> bool {
    matches!(
        c,
        '零' | '〇'
            | '一'
            | '幺'
            | '二'
            | '两'
            | '俩'
            | '三'
            | '四'
            | '五'
            | '六'
            | '七'
            | '八'
            | '九'
            | '十'
            | '百'
            | '千'
    )
}

/// Normalizes spoken Mandarin numerals immediately following ASCII letters (`a一百 -> a100`,
/// `h八百 -> h800`, `g五 -> g5`, `gpt四 -> gpt4`, `qwen三 -> qwen3`) so pure-acoustic Pass 1
/// drafts match alphanumeric entities in Pass 2 Phonetic RAG with zero bias-prompt coupling.
fn normalize_alphanumeric_cn_numerals(lower: &str) -> String {
    let chars: Vec<char> = lower.chars().collect();
    let n = chars.len();
    let mut out = String::with_capacity(lower.len());
    let mut i = 0usize;
    let mut prev_was_ascii_alpha = false;
    while i < n {
        let c = chars[i];
        if prev_was_ascii_alpha && is_mandarin_numeral_char(c) {
            let start = i;
            while i < n && is_mandarin_numeral_char(chars[i]) {
                i += 1;
            }
            if let Some(digits) = parse_mandarin_numeral_run(&chars[start..i]) {
                out.push_str(&digits);
            } else {
                for &ch in &chars[start..i] {
                    out.push(ch);
                }
            }
            prev_was_ascii_alpha = false;
            continue;
        }
        out.push(c);
        if c.is_ascii_alphabetic() {
            prev_was_ascii_alpha = true;
        } else if !c.is_whitespace() && c != '-' {
            prev_was_ascii_alpha = false;
        }
        i += 1;
    }
    out
}

impl DraftBilingualContext {
    fn new(draft: &str, chars: &[char], char_opts: &[Vec<String>]) -> Self {
        let lower = normalize_alphanumeric_cn_numerals(&draft.to_ascii_lowercase());
        let compact: String = lower
            .chars()
            .filter(|c| !c.is_whitespace() && !matches!(c, '-' | '_' | '.'))
            .collect();
        let ascii_words: Vec<(String, String)> = lower
            .split(|c: char| !c.is_ascii_alphanumeric())
            .filter(|w| !w.is_empty())
            .map(|w| {
                let alpha: String = w.chars().filter(char::is_ascii_alphabetic).collect();
                (w.to_string(), english_phonetic_key(&alpha))
            })
            .collect();

        let mut spoken_syls = Vec::with_capacity(chars.len());
        for (i, &c) in chars.iter().enumerate() {
            if let Some(syl) = char_opts[i].first() {
                spoken_syls.push((syl.clone(), cjk_syllable_consonant(syl), Some(c)));
            } else if let Some(dsyl) = digit_to_mandarin_fuzzy(c) {
                spoken_syls.push((dsyl.to_string(), cjk_syllable_consonant(dsyl), Some(c)));
            } else if !spoken_syls.last().is_some_and(|(s, _, _)| s.is_empty()) {
                // Insert a clause/token boundary marker so cross-lingual CJK windows never bridge
                // across punctuation, spaces, or interleaved ASCII tokens.
                spoken_syls.push((String::new(), None, None));
            }
        }
        Self {
            lower,
            compact,
            ascii_words,
            spoken_syls,
        }
    }

    #[allow(clippy::too_many_lines)]
    fn match_tier(&self, entry: &BilingualEntry) -> Option<u8> {
        const TAIL_STOP_CHARS: &[char] = &[
            '的', '了', '是', '在', '我', '你', '他', '不', '要', '这', '那', '也', '都', '就',
        ];
        // 1. Exact/normalized lexical match (`work tree` -> `worktree`, `qwen 3` -> `Qwen3`,
        //    `gemini` -> `Gemini`, `4 bit` -> `4-bit`).
        if entry.compact_lower.len() >= 3 && self.compact.contains(&entry.compact_lower) {
            return Some(0);
        }
        if entry.compact_lower.len() == 2
            && self
                .ascii_words
                .iter()
                .any(|(w, _)| w == &entry.compact_lower)
        {
            return Some(0);
        }

        // 2. General cross-lingual digit + phonetic consonant alignment (`四比特 -> 4-bit`, `八比特
        //    -> 8-bit`, `三核 -> 3-core`), zero word-specific rules. Require the leading digit
        //    positions to be actual Mandarin/ASCII numerals and reject CJK function stopwords in
        //    the tail so ordinary prose (`识别的` -> `si|b|t`) never falsely triggers `4-bit`
        //    (#754).
        if !entry.digit_syls.is_empty() && entry.alpha_skel.len() >= 2 {
            if self.lower.contains(&entry.alpha_raw) {
                return Some(0);
            }
            let target_tail = cross_lingual_voicing_fold(&entry.alpha_skel);
            let dlen = entry.digit_syls.len();
            let tlen = target_tail.len();
            let total = dlen + tlen;
            if self.spoken_syls.len() >= total {
                for start in 0..=(self.spoken_syls.len() - total) {
                    if (0..total).any(|k| self.spoken_syls[start + k].0.is_empty()) {
                        continue;
                    }
                    let digits_match = (0..dlen).all(|k| {
                        let (ref syl, _, orig) = self.spoken_syls[start + k];
                        syl == entry.digit_syls[k]
                            && orig
                                .is_some_and(|c| c.is_ascii_digit() || is_mandarin_numeral_char(c))
                    });
                    if !digits_match {
                        continue;
                    }
                    if (0..tlen).any(|k| {
                        self.spoken_syls[start + dlen + k]
                            .2
                            .is_some_and(|c| TAIL_STOP_CHARS.contains(&c))
                    }) {
                        continue;
                    }
                    let tail_skel: String = (0..tlen)
                        .filter_map(|k| self.spoken_syls[start + dlen + k].1)
                        .collect();
                    if tail_skel == target_tail {
                        return Some(0);
                    }
                }
            }
            return None;
        }

        // 3. General English phonetic-skeleton fuzzy match with voicing fold (`p/b, t/d, k/g`) and
        //    Damerau-Levenshtein transposition (`Hydrogen` <-> `Hydrgen` / `Hyperion`, `postmortem`
        //    <-> `postmodern`, `Colab` <-> `Collab`, `GitHub` <-> `GetHub`), plus vowel-rich exact
        //    skeleton recall (`Lyria` <-> `Laria` / `Learia`) and clause-bounded cross-lingual CJK
        //    consonant-skeleton recall (`第八个` `tbk` <-> `debug` `tbk`, `克莱德` `klt` <->
        //    `Clade` `klt`).
        if entry.alpha_raw.len() >= 4 && entry.alpha_skel.len() >= 3 {
            let target_folded = cross_lingual_voicing_fold(&entry.alpha_skel);
            let lead = target_folded.as_bytes()[0];
            for (w, w_skel) in &self.ascii_words {
                if w.len() < 3 || w_skel.len() < 3 {
                    continue;
                }
                let w_folded = cross_lingual_voicing_fold(w_skel);
                if w_folded.as_bytes()[0] != lead {
                    continue;
                }
                let max_dist = if target_folded.len() >= 5 && w.len() >= 5 {
                    2
                } else {
                    usize::from(target_folded.len() >= 4)
                };
                if ascii_edit_distance(&w_folded, &target_folded) <= max_dist {
                    return Some(1);
                }
            }
            // Cross-lingual Mandarin homophone recall: require an exact contiguous 3+ consonant
            // match within a single CJK clause (no punctuation/ASCII bridging) so `第八个` (`tbk`)
            // recalls `debug` (`tbk`) and `克莱德` (`klt`) recalls `Clade` (`klt`) at tier 2.
            if self.matches_cjk_consonant_skeleton(&target_folded) {
                return Some(2);
            }
            return None;
        }

        // 3b. Vowel-rich English entities (`len >= 5`, `alpha_skel.len() == 2`, e.g. `Lyria` ->
        //     `lr`): match ASCII ASR mishearings (`Laria`, `Learia`) that share the exact same
        //     folded consonant skeleton and sit within edit distance `<= 2`.
        if entry.alpha_raw.len() >= 5 && entry.alpha_skel.len() == 2 {
            let target_folded = cross_lingual_voicing_fold(&entry.alpha_skel);
            for (w, w_skel) in &self.ascii_words {
                if w.len() < 4 || w_skel.len() != 2 {
                    continue;
                }
                if cross_lingual_voicing_fold(w_skel) == target_folded
                    && ascii_edit_distance(w, &entry.alpha_raw) <= 2
                {
                    return Some(1);
                }
            }
            return None;
        }

        // 4. Short 1-2 letter key/code token (`Fn`, `A100`, `L4`, `G4`, `M5`): when the entity
        //    carries digits (`A100`, `G5`, `M4`), require the matched draft token to also carry
        //    digits so bare English articles (`a`, `g`) never falsely trigger GPU/chip names;
        //    pure-alpha 2-letter keys (`Fn`) only match exact `fn` or a digit-bearing 2-char slip
        //    like `F1 -> Fn`, never ordinary English words (`at -> AI`, `let -> LE`, `protocol ->
        //    PR`).
        if !entry.alpha_raw.is_empty() && entry.alpha_raw.len() <= 2 {
            let lead = entry.alpha_raw.as_bytes()[0] as char;
            let has_digits = !entry.digit_syls.is_empty();
            for (w, _) in &self.ascii_words {
                let w_has_digit = w.bytes().any(|b| b.is_ascii_digit());
                if has_digits {
                    if w_has_digit
                        && w.starts_with(&entry.alpha_raw)
                        && w.len() <= entry.compact_lower.len() + 1
                    {
                        return Some(1);
                    }
                } else if w == &entry.compact_lower
                    || (w_has_digit && w.len() <= 3 && w.starts_with(lead))
                {
                    return Some(1);
                }
            }
        }
        None
    }

    fn matches_cjk_consonant_skeleton(&self, target_folded: &str) -> bool {
        const CJK_STOP_CHARS: &[char] = &[
            '把', '的', '了', '是', '在', '我', '你', '他', '不', '要', '这', '那', '可', '能',
            '会', '也', '都', '就', '说', '给', '和', '与', '很', '被', '让',
        ];
        let tlen = target_folded.len();
        if tlen < 3 || self.spoken_syls.len() < tlen {
            return false;
        }
        for start in 0..=(self.spoken_syls.len() - tlen) {
            let window = &self.spoken_syls[start..start + tlen];
            if window.iter().any(|(s, c, _)| s.is_empty() || c.is_none()) {
                continue;
            }
            // Reject ordinary Chinese grammar spans containing high-frequency function words
            // (flight-recorder #424: `可能把` `klb` must never falsely trigger `Colab` `klb`).
            if window
                .iter()
                .filter_map(|(_, _, ch)| *ch)
                .any(|ch| CJK_STOP_CHARS.contains(&ch))
            {
                continue;
            }
            let cjk_skel: String = window.iter().filter_map(|(_, c, _)| *c).collect();
            if cjk_skel == target_folded {
                return true;
            }
        }
        false
    }
}

/// Checks whether two same-length (3..=5) fuzzy syllable sequences are acoustically close enough
/// to represent an ASR mishearing of a personal term (e.g. `圣下门` `sen-xia-men` vs `上下文`
/// `san-xia-wen`, or `瘦金体` vs `首筋体`).
///
/// Requires:
/// - At least `len - 2` exact fuzzy-syllable matches (and `>= 1` exact match for 3-char terms, `>=
///   2` for 4-char, `>= 3` for 5-char),
/// - Every non-identical syllable pair must be acoustically confusable (edit distance `<= 1` on
///   fuzzy-normalized ASCII syllables, or shared final/initial with nasal/glide confusion such as
///   `en<->an`, `men<->wen`).
fn is_near_phonetic_match(a: &[&str], b: &[String]) -> bool {
    if a.len() != b.len() || a.len() < 3 {
        return false;
    }
    let mut exact = 0usize;
    let mut close_diffs = 0usize;
    for (&sa, sb) in a.iter().zip(b.iter()) {
        if sa == sb.as_str() {
            exact += 1;
        } else if syllables_acoustically_close(sa, sb) {
            close_diffs += 1;
        } else {
            return false;
        }
    }
    // For 3-char terms: either 2 exact + 1 close, OR 1 exact + 2 very-close (e.g. `圣下门` vs
    // `上下文`: `xia` exact, `sen~san` edit-1, `men~wen` edit-1).
    let min_exact = a.len().saturating_sub(2).max(1);
    exact >= min_exact && close_diffs > 0 && exact + close_diffs == a.len()
}

/// First-principles Mandarin phonology matcher for 2-char personal entities (#142):
/// requires ONE exact fuzzy syllable and ONE syllable differing ONLY by a Mandarin medial glide
/// (`i` / `u`) while preserving BOTH the initial onset AND the final coda (e.g. `yuan` <-> `yan`
/// for `圆凯` -> `颜楷`, `xuan` <-> `xian`, `guan` <-> `gan`). Rejects coda drops (`ji` vs `jin`
/// for `手机` vs `瘦金`) and initial mismatches (`da` vs `yan` for `打开` vs `颜楷`).
fn is_two_char_medial_glide_match(a: &[&str], b: &[String]) -> bool {
    if a.len() != 2 || b.len() != 2 {
        return false;
    }
    let (m0, m1) = (a[0] == b[0], a[1] == b[1]);
    if m0 && !m1 {
        syllables_medial_glide_close(a[1], &b[1])
    } else if !m0 && m1 {
        syllables_medial_glide_close(a[0], &b[0])
    } else {
        false
    }
}

fn syllables_medial_glide_close(a: &str, b: &str) -> bool {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    if ab.len() < 3 || bb.len() < 3 || ab == bb {
        return false;
    }
    // Same initial onset and same final coda (e.g. `y...n`, `g...n`, `x...n`).
    if ab[0] != bb[0] || ab[ab.len() - 1] != bb[bb.len() - 1] {
        return false;
    }
    let diff = ab.len().abs_diff(bb.len());
    if diff == 0 {
        // Single interior `'i' <-> 'u'` medial substitution (e.g. `xian` <-> `xuan`).
        let mut diffs = 0usize;
        for (&x, &y) in ab.iter().zip(bb.iter()) {
            if x != y {
                if !matches!((x, y), (b'i', b'u') | (b'u', b'i')) {
                    return false;
                }
                diffs += 1;
            }
        }
        return diffs == 1;
    }
    if diff == 1 {
        // Single interior `'i'` or `'u'` medial insertion/deletion (e.g. `yan` <-> `yuan`).
        let (short, long) = if ab.len() < bb.len() {
            (ab, bb)
        } else {
            (bb, ab)
        };
        let mut i = 0usize;
        let mut j = 0usize;
        let mut skipped: Option<u8> = None;
        while i < short.len() && j < long.len() {
            if short[i] == long[j] {
                i += 1;
                j += 1;
            } else if skipped.is_none() {
                skipped = Some(long[j]);
                j += 1;
            } else {
                return false;
            }
        }
        if skipped.is_none() && j + 1 == long.len() {
            skipped = Some(long[j]);
        }
        return matches!(skipped, Some(b'i' | b'u'));
    }
    false
}

fn syllables_acoustically_close(a: &str, b: &str) -> bool {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    if ab.is_empty() || bb.is_empty() || ab.len().abs_diff(bb.len()) > 1 {
        return false;
    }
    if ab[0] != bb[0] {
        let pair = if ab[0] < bb[0] {
            (ab[0] as char, bb[0] as char)
        } else {
            (bb[0] as char, ab[0] as char)
        };
        let valid_initial_confusion = matches!(
            pair,
            ('b', 'p')
                | ('c', 's' | 'z')
                | ('d', 't')
                | ('g', 'k')
                | ('j', 'q' | 'x')
                | ('l', 'r')
                | ('m', 'n' | 'w')
                | ('q', 'x')
                | ('r' | 'w', 'y')
                | ('s', 'z')
        );
        if !valid_initial_confusion {
            return false;
        }
    }
    // Single-character substitution / insertion / deletion (covers `sen<->san`, `men<->wen`,
    // `ji<->qi`, `di<->ti`, `gu<->ku`, `bu<->pu`, while rejecting bogus `xian<->tian` /
    // `den<->sen`).
    levenshtein_le_1(ab, bb)
}

fn levenshtein_le_1(a: &[u8], b: &[u8]) -> bool {
    if a == b {
        return true;
    }
    let (short, long) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    let diff = long.len() - short.len();
    if diff > 1 {
        return false;
    }
    if diff == 0 {
        let mut mismatches = 0usize;
        for (&x, &y) in short.iter().zip(long.iter()) {
            if x != y {
                mismatches += 1;
                if mismatches > 1 {
                    return false;
                }
            }
        }
        return mismatches <= 1;
    }
    // diff == 1: at most one insertion in `long`.
    let mut i = 0usize;
    let mut j = 0usize;
    let mut skipped = false;
    while i < short.len() && j < long.len() {
        if short[i] == long[j] {
            i += 1;
            j += 1;
        } else if !skipped {
            skipped = true;
            j += 1;
        } else {
            return false;
        }
    }
    true
}

fn is_cjk_han(c: char) -> bool {
    ('\u{4E00}'..='\u{9FFF}').contains(&c)
}

fn char_fuzzy_syllables(c: char) -> Vec<String> {
    let mut out = Vec::with_capacity(2);
    if let Some(multi) = c.to_pinyin_multi() {
        for py in multi {
            let norm = normalize_fuzzy_syllable(py.plain());
            if !norm.is_empty() && !out.contains(&norm) {
                out.push(norm);
                if out.len() >= 2 {
                    break;
                }
            }
        }
    }
    out
}

/// Folds Mandarin acoustic confusions (`zh->z`, `ch->c`, `sh->s`, `n->l`, `f->h`, `ang->an`,
/// `eng->en`, `ing->in`, `iang->ian`, `uang->uan`) into a canonical fuzzy key.
#[must_use]
pub fn normalize_fuzzy_syllable(raw: &str) -> String {
    let mut s = raw.trim().to_ascii_lowercase();
    if s.is_empty() {
        return s;
    }
    // Initial folding.
    if let Some(rest) = s.strip_prefix("zh") {
        s = format!("z{rest}");
    } else if let Some(rest) = s.strip_prefix("ch") {
        s = format!("c{rest}");
    } else if let Some(rest) = s.strip_prefix("sh") {
        s = format!("s{rest}");
    } else if let Some(rest) = s.strip_prefix('n') {
        s = format!("l{rest}");
    } else if let Some(rest) = s.strip_prefix('f') {
        s = format!("h{rest}");
    }
    // Final folding (`-ng -> -n`).
    if let Some(stem) = s.strip_suffix("ng") {
        s = format!("{stem}n");
    }
    s
}

fn expand_keys(
    opts: &[Vec<String>],
    pos: usize,
    cur: &mut Vec<String>,
    out: &mut Vec<String>,
    limit: usize,
) {
    if out.len() >= limit {
        return;
    }
    if pos == opts.len() {
        out.push(cur.join("|"));
        return;
    }
    for choice in &opts[pos] {
        cur.push(choice.clone());
        expand_keys(opts, pos + 1, cur, out, limit);
        cur.pop();
        if out.len() >= limit {
            break;
        }
    }
}

/// Zero-copy `mmap` Phonetic RAG over installed `.imepack` binary dictionaries (`pack.imedict`).
///
/// Shares read-only `mmap` pages with `Chime.app` (0 MB heap copy, `< 0.3 ms` open) so even a
/// compact `0.6B` voice model can accurately recover Tang/Song/Mao Zedong poetry, idioms (30K),
/// xiehouyu (14K), Chinese proverbs/sayings, and domain `.imepack` phrases in `< 0.2 ms` per
/// utterance without bloating model weights (e.g. `我是焦杨，军是柳，杨柳青杨，直上重霄` ->
/// `我失骄杨君失柳` + continuation `杨柳轻飏直上重霄九`).
#[derive(Default)]
pub struct PackDictRag {
    dicts: Vec<CompiledDict>,
}

impl std::fmt::Debug for PackDictRag {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PackDictRag")
            .field("dicts_len", &self.dicts.len())
            .finish()
    }
}

struct PackContinuationMatch {
    cmp_len: usize,
    cont_cjk_len: usize,
    joiner: Option<char>,
    clean: String,
}

struct PackSpanMatch {
    start: usize,
    span_len: usize,
    verse: String,
    continuation: Option<PackContinuationMatch>,
}

impl PackDictRag {
    /// Opens all readable `.imedict` pack files via zero-copy `mmap`.
    #[must_use]
    pub fn from_paths<P: AsRef<Path>>(paths: &[P]) -> Self {
        let mut dicts = Vec::with_capacity(paths.len());
        for p in paths {
            if let Ok(d) = CompiledDict::open_mmap(p.as_ref()) {
                dicts.push(d);
            }
        }
        Self { dicts }
    }

    /// Returns `true` when no `.imepack` dictionaries are mounted.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.dicts.is_empty()
    }

    fn find_pack_span_matches(
        &self,
        cjk_chars: &[char],
        require_strong_gate: bool,
    ) -> Vec<PackSpanMatch> {
        let n = cjk_chars.len();
        if n < 4 || self.dicts.is_empty() {
            return Vec::new();
        }
        let char_syls: Vec<Vec<SyllableId>> = cjk_chars
            .iter()
            .map(|&c| char_exact_syllable_ids(c))
            .collect();
        let mut covered = vec![false; n];
        let mut matches = Vec::new();
        let mut scratch = Vec::with_capacity(4);
        let mut combo_cur = Vec::with_capacity(12);
        let mut combos: Vec<Vec<SyllableId>> = Vec::with_capacity(4);

        let max_span = n.min(12);
        for span_len in (4..=max_span).rev() {
            let mut start = 0usize;
            while start + span_len <= n {
                if covered[start..start + span_len].iter().any(|&c| c)
                    || char_syls[start..start + span_len].iter().any(Vec::is_empty)
                {
                    start += 1;
                    continue;
                }
                combos.clear();
                combo_cur.clear();
                expand_syllable_ids(
                    &char_syls[start..start + span_len],
                    0,
                    &mut combo_cur,
                    &mut combos,
                    4,
                );
                let mut matched_entry: Option<(String, usize)> = None;
                'dict_loop: for (dict_idx, dict) in self.dicts.iter().enumerate() {
                    for combo in &combos {
                        scratch.clear();
                        dict.lookup_exact_into(combo, 2, &mut scratch);
                        if let Some(best) = scratch.iter().find(|e| {
                            e.surface.chars().count() == span_len
                                && e.surface.chars().all(is_cjk_han)
                        }) {
                            matched_entry = Some((best.surface.clone(), dict_idx));
                            break 'dict_loop;
                        }
                    }
                }

                if let Some((verse, dict_idx)) = matched_entry {
                    let rem_start = start + span_len;
                    let continuation =
                        self.match_continuation(cjk_chars, rem_start, &verse, dict_idx);
                    if !require_strong_gate || span_len >= 5 || continuation.is_some() {
                        for c in &mut covered[start..start + span_len] {
                            *c = true;
                        }
                        if let Some(cont) = &continuation {
                            for c in &mut covered[rem_start..rem_start + cont.cmp_len] {
                                *c = true;
                            }
                        }
                        matches.push(PackSpanMatch {
                            start,
                            span_len,
                            verse,
                            continuation,
                        });
                        start += span_len;
                        continue;
                    }
                }
                start += 1;
            }
        }
        matches
    }

    fn match_continuation(
        &self,
        cjk_chars: &[char],
        rem_start: usize,
        verse: &str,
        dict_idx: usize,
    ) -> Option<PackContinuationMatch> {
        let n = cjk_chars.len();
        if rem_start + 3 > n {
            return None;
        }
        let cont_raw = self.dicts[dict_idx].lookup_continuation(verse)?;
        let (joiner, clean) = strip_pack_continuation_joiner(cont_raw);
        let cont_cjk: Vec<char> = clean.chars().filter(|&c| is_cjk_han(c)).collect();
        if cont_cjk.len() < 3 {
            return None;
        }
        let cmp_len = (n - rem_start).min(cont_cjk.len());
        if cmp_len < 3
            || !phonetic_prefix_corroborates(
                &cjk_chars[rem_start..rem_start + cmp_len],
                &cont_cjk[..cmp_len],
            )
        {
            return None;
        }
        Some(PackContinuationMatch {
            cmp_len,
            cont_cjk_len: cont_cjk.len(),
            joiner,
            clean,
        })
    }

    /// Retrieves high-precision (`>= 4` CJK chars) phonetic matches + phonetically corroborated
    /// `Tab` continuations from mounted `.imepack` dictionaries in `< 0.5 ms`.
    #[must_use]
    pub fn retrieve_for_draft(&self, draft: &str, max_hits: usize) -> Vec<String> {
        if self.dicts.is_empty() || max_hits == 0 || draft.trim().is_empty() {
            return Vec::new();
        }
        let mut results: Vec<String> = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();

        // Split on strong sentence boundaries while bridging internal commas/pauses so a poem line
        // broken by commas (`我是焦杨，军是柳，杨柳青杨，直上重霄`) forms one continuous syllable
        // stream.
        for sentence in draft.split(['。', '！', '？', '!', '?', ';', '；', '\n']) {
            let chars: Vec<char> = sentence.chars().filter(|&c| is_cjk_han(c)).collect();
            for m in self.find_pack_span_matches(&chars, false) {
                let span_str: String = chars[m.start..m.start + m.span_len].iter().collect();
                // Only inject into Pass 2 `terms:` when the pack verse actually corrects
                // homophones in Pass 1 (`我是焦杨军是柳` -> `我失骄杨君失柳`).
                if m.verse != span_str && seen.insert(m.verse.clone()) {
                    results.push(m.verse);
                }
                if let Some(cont) = m.continuation {
                    let rem_start = m.start + m.span_len;
                    let rem_str: String =
                        chars[rem_start..rem_start + cont.cmp_len].iter().collect();
                    if (cont.clean != rem_str || cont.cont_cjk_len > cont.cmp_len)
                        && seen.insert(cont.clean.clone())
                    {
                        results.push(cont.clean);
                    }
                }
                if results.len() >= max_hits {
                    results.truncate(max_hits);
                    return results;
                }
            }
        }
        results
    }

    /// `[MODEL-GRADUATION SCAFFOLD -> Training v2.1 Mode I-Verse | Retire when trigger_rate < 0.5%
    /// on N>=150 real-audio eval]` Deterministically repairs mathematically unambiguous (`>= 5`
    /// exact-syllable match OR `4`-char exact match corroborated by its `Tab` continuation)
    /// misheard verses, idioms, xiehouyu, and proverbs directly from zero-copy `mmap` `.imepack`
    /// dictionaries when the `0.6B` Pass 2 model leaves long homophone spans unrepaired
    /// (`我是焦杨，军是柳，杨柳青杨，直上重霄。` -> `我失骄杨君失柳，杨柳轻飏直上重霄九。`).
    #[must_use]
    pub fn apply_exact_phonetic_repairs(&self, text: &str) -> String {
        if self.dicts.is_empty() || text.trim().is_empty() {
            return text.to_string();
        }
        let mut out = String::with_capacity(text.len() + 16);
        let mut seg_start = 0usize;
        for (idx, ch) in text.char_indices() {
            if matches!(ch, '。' | '！' | '？' | '!' | '?' | ';' | '；' | '\n') {
                let end = idx + ch.len_utf8();
                out.push_str(&self.repair_sentence(&text[seg_start..idx]));
                out.push(ch);
                seg_start = end;
            }
        }
        if seg_start < text.len() {
            out.push_str(&self.repair_sentence(&text[seg_start..]));
        }
        out
    }

    fn repair_sentence(&self, sentence: &str) -> String {
        // Track every CJK char along with its byte range `(start_byte, end_byte)` in `sentence` so
        // we can cleanly replace comma-bridged spans (`我是焦杨，军是柳` -> `我失骄杨君失柳`)
        // while preserving any surrounding prose verbatim!
        let mut cjk_chars: Vec<char> = Vec::new();
        let mut cjk_bytes: Vec<(usize, usize)> = Vec::new();
        for (b_idx, ch) in sentence.char_indices() {
            if is_cjk_han(ch) {
                cjk_chars.push(ch);
                cjk_bytes.push((b_idx, b_idx + ch.len_utf8()));
            }
        }
        let matches = self.find_pack_span_matches(&cjk_chars, true);
        if matches.is_empty() {
            return sentence.to_string();
        }

        let mut replacements: Vec<(usize, usize, String)> = Vec::new();
        for m in matches {
            let span_str: String = cjk_chars[m.start..m.start + m.span_len].iter().collect();
            let verse_byte_end = cjk_bytes[m.start + m.span_len - 1].1;
            if m.verse != span_str {
                replacements.push((cjk_bytes[m.start].0, verse_byte_end, m.verse));
            }
            if let Some(cont) = m.continuation {
                let rem_start = m.start + m.span_len;
                let rem_byte_from = cjk_bytes[rem_start].0;
                // Upgrade a weak comma between two halves when the keyboard Tab continuation
                // carries an authentic strong joiner (`？` / `！`, #96).
                if let Some(strong_punct) = cont.joiner
                    && verse_byte_end < rem_byte_from
                    && matches!(sentence[verse_byte_end..rem_byte_from].trim(), "，" | ",")
                {
                    replacements.push((verse_byte_end, rem_byte_from, strong_punct.to_string()));
                }
                let rem_str: String = cjk_chars[rem_start..rem_start + cont.cmp_len]
                    .iter()
                    .collect();
                if cont.clean != rem_str {
                    let byte_to = cjk_bytes[rem_start + cont.cmp_len - 1].1;
                    replacements.push((rem_byte_from, byte_to, cont.clean));
                }
            }
        }

        if replacements.is_empty() {
            return sentence.to_string();
        }
        replacements.sort_by_key(|r| r.0);
        let mut rebuilt = String::with_capacity(sentence.len() + 16);
        let mut cursor = 0usize;
        for (from, to, rep) in replacements {
            if from < cursor {
                continue;
            }
            rebuilt.push_str(&sentence[cursor..from]);
            rebuilt.push_str(&rep);
            cursor = to;
        }
        rebuilt.push_str(&sentence[cursor..]);
        rebuilt
    }
}

/// Strips any keyboard-Tab joiner punctuation (e.g. `？`, `！`, `——`, `，`, `。`, `：`) from
/// the start and end of an `.imepack` continuation entry, returning `(strong_joiner, clean_text)`
/// where `strong_joiner` is `Some('？')` or `Some('！')` if the pack entry explicitly starts with
/// a question/exclamation joiner (`问君能有几多愁` -> `？恰似一江春水向东流`).
fn strip_pack_continuation_joiner(raw: &str) -> (Option<char>, String) {
    let trimmed = raw.trim();
    let strong_joiner = match trimmed.chars().next() {
        Some('？' | '?') => Some('？'),
        Some('！' | '!') => Some('！'),
        _ => None,
    };
    let clean = trimmed
        .trim_start_matches(|c: char| !is_cjk_han(c))
        .trim_end_matches(|c: char| !is_cjk_han(c))
        .to_string();
    (strong_joiner, clean)
}

fn char_exact_syllable_ids(c: char) -> Vec<SyllableId> {
    let mut out = Vec::with_capacity(2);
    if let Some(multi) = c.to_pinyin_multi() {
        for py in multi {
            if let Some(id) = lookup_syllable(py.plain())
                && !out.contains(&id)
            {
                out.push(id);
                if out.len() >= 2 {
                    break;
                }
            }
        }
    }
    out
}

fn expand_syllable_ids(
    opts: &[Vec<SyllableId>],
    pos: usize,
    cur: &mut Vec<SyllableId>,
    out: &mut Vec<Vec<SyllableId>>,
    max_combos: usize,
) {
    if out.len() >= max_combos {
        return;
    }
    if pos == opts.len() {
        out.push(cur.clone());
        return;
    }
    for &id in &opts[pos] {
        cur.push(id);
        expand_syllable_ids(opts, pos + 1, cur, out, max_combos);
        cur.pop();
        if out.len() >= max_combos {
            return;
        }
    }
}

/// Checks whether a candidate continuation (`杨柳轻飏直上重霄九`) phonetically matches the
/// remaining spoken CJK chars in Pass 1 (`杨柳青杨直上重霄`), requiring `>= 65%` fuzzy-syllable
/// agreement so unrelated continuations are never falsely injected.
fn phonetic_prefix_corroborates(draft_rem: &[char], cont_prefix: &[char]) -> bool {
    if draft_rem.len() != cont_prefix.len() || draft_rem.len() < 3 {
        return false;
    }
    let mut hits = 0usize;
    for (&dc, &cc) in draft_rem.iter().zip(cont_prefix.iter()) {
        if dc == cc {
            hits += 1;
            continue;
        }
        let d_opts = char_fuzzy_syllables(dc);
        let c_opts = char_fuzzy_syllables(cc);
        let matched = d_opts.iter().any(|ds| {
            c_opts
                .iter()
                .any(|cs| ds == cs || syllables_acoustically_close(ds, cs))
        });
        if matched {
            hits += 1;
        }
    }
    hits.saturating_mul(100) >= draft_rem.len().saturating_mul(65)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retrieves_lifetime_personal_entities_for_exact_and_near_homophones() {
        let index = PhoneticMemoryIndex::from_terms([
            "瘦金体",
            "上下文",
            "基座",
            "异体字",
            "苹方",
            "北宋徽宗",
            "无关专名",
        ]);

        let draft = "哪怕离现在的圣下门很远，就像受精体，北宋徽宗皇帝的那个受精体，还有机作字体。";
        let hits = index.retrieve_for_draft(draft, 6);
        assert!(
            hits.contains(&"瘦金体".to_string()),
            "expected 瘦金体 in {hits:?}"
        );
        assert!(
            hits.contains(&"基座".to_string()),
            "expected 基座 in {hits:?}"
        );
        assert!(
            hits.contains(&"上下文".to_string()),
            "expected 上下文 in {hits:?}"
        );
        assert!(
            !hits.contains(&"无关专名".to_string()),
            "unrelated term should not match: {hits:?}"
        );
        // Live flight-recorder #83: unrelated 3-char phrase `先等我` (`xian den wo`) must NOT
        // falsely match `天生我` (`tian sen wo`) since `x<->t` and `d<->s` are non-confusable!
        let idx83 = PhoneticMemoryIndex::from_terms(["先等我", "上下文"]);
        assert!(
            idx83.retrieve_for_draft("天生我材必有用。", 6).is_empty(),
            "先等我 must not match 天生我"
        );
        assert!(
            !hits.contains(&"北宋徽宗".to_string()),
            "already exact surface in draft should not waste a hit slot: {hits:?}"
        );
    }

    #[test]
    fn skips_non_matching_biology_context_when_unrelated() {
        let index = PhoneticMemoryIndex::from_terms(["瘦金体", "上下文"]);
        let hits = index.retrieve_for_draft("今天天气真不错，我们去公园散步吧。", 6);
        assert!(hits.is_empty(), "expected no hits, got {hits:?}");
    }

    #[test]
    #[allow(clippy::expect_used)]
    fn pack_dict_rag_recovers_mao_poem_and_xiehouyu_via_zero_copy_mmap() {
        use chime_lexicon::{CompiledDictBuilder, Lexicon};

        let dir = tempfile::tempdir().expect("tempdir");
        let dict_path = dir.path().join("pack.imedict");
        let mut lex = Lexicon::new();
        assert!(lex.insert_pinyin_word(
            "我失骄杨君失柳",
            "wo shi jiao yang jun shi liu",
            -2.45,
            false
        ));
        lex.insert_continuation("我失骄杨君失柳", "杨柳轻飏直上重霄九");
        assert!(lex.insert_pinyin_word("和尚打伞", "he shang da san", -2.85, false));
        lex.insert_continuation("和尚打伞", "——无法无天");
        assert!(lex.insert_pinyin_word(
            "问君能有几多愁",
            "wen jun neng you ji duo chou",
            -2.45,
            false
        ));
        lex.insert_continuation("问君能有几多愁", "？恰似一江春水向东流");
        CompiledDictBuilder::from_lexicon(&lex)
            .write_to_file(&dict_path)
            .expect("write pack dict");

        let rag = PackDictRag::from_paths(&[&dict_path]);
        assert!(!rag.is_empty());

        let hits = rag.retrieve_for_draft("我是焦杨，军是柳，杨柳青杨，直上重霄。", 4);
        assert_eq!(
            hits,
            vec![
                "我失骄杨君失柳".to_string(),
                "杨柳轻飏直上重霄九".to_string()
            ],
            "expected full poem couplet recovery, got {hits:?}"
        );

        let xhits = rag.retrieve_for_draft("这人简直是和尚打散，胡法无天。", 4);
        assert_eq!(
            xhits,
            vec!["和尚打伞".to_string(), "无法无天".to_string()],
            "expected xiehouyu recovery, got {xhits:?}"
        );

        let clean = rag.retrieve_for_draft("今天下午三点在三号会议室开产品评审会。", 4);
        assert!(clean.is_empty(), "expected no hits on prose, got {clean:?}");

        // Exact phonetic repair directly restores both lines of Mao's poem + xiehouyu cleanly.
        assert_eq!(
            rag.apply_exact_phonetic_repairs("我是焦杨，军是柳，杨柳青杨，直上重霄。"),
            "我失骄杨君失柳，杨柳轻飏直上重霄九。"
        );
        assert_eq!(
            rag.apply_exact_phonetic_repairs("这人简直是和尚打散，胡法无天。"),
            "这人简直是和尚打伞，无法无天。"
        );
        assert_eq!(
            rag.apply_exact_phonetic_repairs("今天下午三点在三号会议室开产品评审会。"),
            "今天下午三点在三号会议室开产品评审会。"
        );
        // Live flight-recorder #96: keyboard Tab continuation `？恰似一江春水向东流` must NEVER
        // inject leading `？` into `rag_terms` or produce double punctuation `，？`!
        let li_yu_hits = rag.retrieve_for_draft("问君能有几多愁，恰似一江春水向东流。", 4);
        assert!(
            li_yu_hits.is_empty(),
            "exact-match couplet must not leak `？`-prefixed rag_terms: {li_yu_hits:?}"
        );
        assert_eq!(
            rag.apply_exact_phonetic_repairs("问君能有几多愁，恰似一江春水向东流。"),
            "问君能有几多愁？恰似一江春水向东流。"
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn unified_bilingual_phonetic_rag_matches_cross_lingual_and_rejects_distractors() {
        let idx = PhoneticMemoryIndex::from_terms([
            "4-bit",
            "8-bit",
            "Hydrogen",
            "Fn",
            "worktree",
            "Gemini",
            "瘦金体",
        ]);
        // Cross-lingual Mandarin digit + consonant skeleton (`四比特` -> `4-bit`, `八比特` ->
        // `8-bit`) works automatically without any word-specific rules!
        let h_4bit = idx.retrieve_for_draft("通过四比特进行 training 可以吗？", 6);
        assert_eq!(h_4bit, vec!["4-bit".to_string()]);

        let h_8bit = idx.retrieve_for_draft("用八比特量化音频编码器。", 6);
        assert_eq!(h_8bit, vec!["8-bit".to_string()]);

        // Flight-recorder #131/#132: `4-bit` and `Fn` MUST NOT fire on `三点八` or `Flash`, while
        // `Gemini` (lexical) and `Hydrogen` (Metaphone skeleton `hdrjn` <-> `Hydrgen` / `Hyperion`)
        // match cleanly without false positives!
        let h_gem = idx.retrieve_for_draft(
            "呃，Gemini 4，Hyperion和，呃，三点八，Flash，的价格差别多少。",
            6,
        );
        assert!(h_gem.contains(&"Gemini".to_string()), "got {h_gem:?}");
        assert!(h_gem.contains(&"Hydrogen".to_string()), "got {h_gem:?}");
        assert!(!h_gem.contains(&"4-bit".to_string()), "got {h_gem:?}");
        assert!(!h_gem.contains(&"Fn".to_string()), "got {h_gem:?}");

        let h_hyd = idx.retrieve_for_draft("我说的是 Gemini 4 Hydrgen 和 3.8 Flash。", 6);
        assert!(h_hyd.contains(&"Hydrogen".to_string()), "got {h_hyd:?}");
        assert!(!h_hyd.contains(&"4-bit".to_string()), "got {h_hyd:?}");

        // Short key code (`F1 -> Fn`) and spaced compound (`work tree -> worktree`) both work.
        assert_eq!(
            idx.retrieve_for_draft("不对，不是F1，是Fn。", 6),
            vec!["Fn".to_string()]
        );
        assert_eq!(
            idx.retrieve_for_draft("这个 work tree 是不是可以删掉了？", 6),
            vec!["worktree".to_string()]
        );

        // Flight-recorder #135: voicing-folded Damerau-Levenshtein recovers `postmortem` from
        // `postmodern` (`bstmtrn` <-> `bstmrtm`, dist 2) while rejecting unrelated words.
        let pm_idx = PhoneticMemoryIndex::from_terms(["postmortem", "Hydrogen", "4-bit"]);
        assert_eq!(
            pm_idx.retrieve_for_draft("而写一个 postmodern。", 4),
            vec!["postmortem".to_string()]
        );
        assert_eq!(
            pm_idx.retrieve_for_draft("Hardware problem today.", 4),
            Vec::<String>::new()
        );

        // Flight-recorder #142: 2-char Mandarin medial-glide near-phonetic retrieval recovers
        // `颜楷` from `圆凯` (`yuan kai` <-> `yan kai`) while rejecting coda drops (`手机` !->
        // `瘦金`) and unrelated initial mismatches (`打开` !-> `颜楷`).
        let font_idx = PhoneticMemoryIndex::from_terms(["颜楷", "瘦金", "汉隶"]);
        let font_hits = font_idx.retrieve_for_draft("另外这个受精圆凯兰亭行凯。", 4);
        assert!(font_hits.contains(&"瘦金".to_string()), "got {font_hits:?}");
        assert!(font_hits.contains(&"颜楷".to_string()), "got {font_hits:?}");
        assert!(
            font_idx
                .retrieve_for_draft("打开我的手机看看。", 4)
                .is_empty(),
            "must reject coda-drop (`手机` !-> `瘦金`) and onset mismatch (`打开` !-> `颜楷`)"
        );

        // Flight-recorder #264 / #321: clause-bounded cross-lingual Mandarin consonant-skeleton
        // recall (`第八个` `tbk` -> `debug` `tbk`, `克莱德` `klt` -> `Clade` `klt`) and vowel-rich
        // exact-skeleton recall (`Laria` / `Learia` -> `Lyria`), without bridging punctuation or
        // firing on ordinary prose!
        let dev_idx = PhoneticMemoryIndex::from_terms(["debug", "Clade", "Lyria", "commit"]);
        assert_eq!(
            dev_idx.retrieve_for_draft("你查看一下第八个，看看是怎么回事儿。", 4),
            vec!["debug".to_string()]
        );
        assert_eq!(
            dev_idx.retrieve_for_draft("把这个文档写到克莱德里面。", 4),
            vec!["Clade".to_string()]
        );
        assert_eq!(
            dev_idx.retrieve_for_draft("目前使用 Laria 3.5 去生成音乐。", 4),
            vec!["Lyria".to_string()]
        );
        assert_eq!(
            dev_idx.retrieve_for_draft("目前使用 Learia 3.5 去生成音乐。", 4),
            vec!["Lyria".to_string()]
        );
        assert!(
            dev_idx
                .retrieve_for_draft("今天天气真不错，我们去公园散步吧。", 4)
                .is_empty(),
            "ordinary prose must not falsely recall English dev terms"
        );
        assert!(
            dev_idx
                .retrieve_for_draft("等一下，吧，个头很大。", 4)
                .is_empty(),
            "cross-lingual window must never bridge across punctuation (`等，吧，个` !-> `debug`)"
        );

        // Flight-recorder #404 / #405: pure-acoustic Pass 1 emits `a一百` instead of `A100`;
        // Pass 2 Phonetic RAG must recall ONLY `A100` (zero leak from unrelated screen terms
        // `G5, GPU, agents, agents.md, clade, session`) and never fire on English article `a`.
        let gpu_idx = PhoneticMemoryIndex::from_terms([
            "A100",
            "G5",
            "GPU",
            "agents",
            "agents.md",
            "clade",
            "session",
            "M4",
        ]);
        assert_eq!(
            gpu_idx.retrieve_for_draft("a一百如果开始训练，那还用得着这个吗？", 6),
            vec!["A100".to_string()]
        );
        assert_eq!(
            gpu_idx.retrieve_for_draft("g五和m四芯片性能对比", 6),
            vec!["G5".to_string(), "M4".to_string()]
        );
        assert!(
            gpu_idx
                .retrieve_for_draft("this is a test sentence", 6)
                .is_empty(),
            "bare English article `a` must never falsely trigger `A100`"
        );
        // Flight-recorder #424: common Chinese function-word span `可能把` (`klb`) must never
        // falsely recall `Colab` (`klb`).
        let colab_idx = PhoneticMemoryIndex::from_terms(["Colab", "Collab", "ML"]);
        assert_eq!(
            colab_idx.retrieve_for_draft("第二句我可能把ML说成L M。", 6),
            vec!["ML".to_string()]
        );

        // Flight-recorder #689: 1-dropped-syllable subsequence match & deterministic repair
        // (`地性原理` -> `第一性原理`).
        let principle_idx = PhoneticMemoryIndex::from_terms(["第一性原理", "中文字体"]);
        assert_eq!(
            principle_idx.retrieve_for_draft("从地性原理来重新设计", 4),
            vec!["第一性原理".to_string()]
        );
        assert_eq!(
            principle_idx.apply_dropped_syllable_entity_repairs("从地性原理来重新设计"),
            "从第一性原理来重新设计"
        );
        // Flight-recorder #762: ordinary 3-char slice `种问题` in `这种问题` must NEVER be
        // corrupted into 4-char `中文字体`!
        assert_eq!(
            principle_idx.apply_dropped_syllable_entity_repairs("像这种问题的话该怎么处理呢？"),
            "像这种问题的话该怎么处理呢？"
        );

        // Flight-recorder #754 / #760: `识别的` (`si|b|t`) must NOT recall `4-bit`, and ordinary
        // English words (`at`, `let's`, `p.m.`, `protocol`) must NOT recall 2-letter acronyms.
        let strict_idx =
            PhoneticMemoryIndex::from_terms(["4-bit", "AI", "PR", "LE", "ML", "PM", "PT"]);
        assert_eq!(
            strict_idx.retrieve_for_draft("识别的时候总是cannap。", 6),
            Vec::<String>::new()
        );
        assert_eq!(
            strict_idx.retrieve_for_draft("let's have a meeting tomorrow afternoon at 4 p.m.", 6),
            Vec::<String>::new()
        );
        assert_eq!(
            strict_idx.retrieve_for_draft("另外我想challenge一下现在的这个protocol", 6),
            Vec::<String>::new()
        );

        // Flight-recorder #734 / #736 / #752 / #773 / #784 / #785: deterministic Pass 2 English
        // OOV & multi-word split entity repair (`C NAPS`/`Z Maps`/`Cinaps` -> `Synapse`,
        // `To B F M`/`To be FM` -> `ToBFM`, `Ligang`/`Ligan` -> `ligand`, `Phlour` -> `Fluor`,
        // `Cilera`/`Celia` -> `Cilia`).
        let tech_idx = PhoneticMemoryIndex::from_terms([
            "Synapse", "Capsid", "Fluor", "Cilia", "ligand", "ToBFM",
        ]);
        assert_eq!(
            tech_idx.apply_english_oov_entity_repairs("Cinaps还有什么需要去做的事情呢？", None),
            "Synapse还有什么需要去做的事情呢？"
        );
        assert_eq!(
            tech_idx.apply_english_oov_entity_repairs(
                "我现在自己的C NAPS和CILA，它的处理怎么样？",
                None
            ),
            "我现在自己的Synapse和Cilia，它的处理怎么样？"
        );
        assert_eq!(
            tech_idx.apply_english_oov_entity_repairs("Z Maps还是没有被正确的处理。", None),
            "Synapse还是没有被正确的处理。"
        );
        assert_eq!(
            tech_idx.apply_english_oov_entity_repairs("我说To be FM，你看To B F M怎么样？", None),
            "我说ToBFM，你看ToBFM怎么样？"
        );
        assert_eq!(
            tech_idx.apply_english_oov_entity_repairs("我们想做到Cnaps里面去。", None),
            "我们想做到Synapse里面去。"
        );
        assert_eq!(
            tech_idx.apply_english_oov_entity_repairs("西利亚现在是个什么样的状态？", None),
            "Cilia现在是个什么样的状态？"
        );
        assert_eq!(
            tech_idx.apply_english_oov_entity_repairs("在Ligang的下面", None),
            "在ligand的下面"
        );
        assert_eq!(
            tech_idx.apply_english_oov_entity_repairs("在Ligan的下面", None),
            "在ligand的下面"
        );
        assert_eq!(
            tech_idx
                .apply_english_oov_entity_repairs("另外，Phlour应用还没有注册到Cilera里面。", None),
            "另外，Fluor应用还没有注册到Cilia里面。"
        );
    }
}
