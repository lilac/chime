//! Zero-dependency, zero-allocation-hot-path GPT-2 / Qwen3 Byte-Level BPE tokenizer shared by
//! `chime-voice` and `chime-neural`.
//!
//! Pre-compiles `vocab.json` + `merges.txt` into:
//! - `byte_to_sym: [u32; 256]` (direct byte -> initial symbol ID),
//! - `merge_table: HashMap<(u32, u32), (u32, u32)>` (`(left, right) -> (rank, merged_sym)`), and
//! - `id_to_bytes: Vec<Box<[u8]>>` (pre-decoded raw UTF-8 bytes indexed directly by vocab ID),
//!
//! eliminating per-pair `String` allocations during BPE encoding and per-char `HashMap` lookups
//! during decoding.

use std::{collections::HashMap, fs, path::Path};

use crate::MetalError;

/// Shared Byte-Level BPE core for Qwen2/Qwen3 models (`vocab.json` + `merges.txt`).
#[derive(Debug, Clone)]
pub struct ByteLevelBpe {
    byte_to_sym: [u32; 256],
    /// Maps `(left_sym, right_sym)` -> `(merge_rank, merged_sym)`.
    merge_table: HashMap<(u32, u32), (u32, u32)>,
    /// Maps internal symbol ID -> vocab token ID (`None` if an intermediate merge symbol is absent
    /// from a pruned vocabulary).
    sym_to_vocab_id: Vec<Option<u32>>,
    /// Raw UTF-8 bytes for any non-vocab intermediate symbol fallback (sparse).
    sym_fallback_bytes: HashMap<u32, Box<[u8]>>,
    /// Direct token string (GPT-2 byte-mapped) -> vocab ID for exact single-piece lookups.
    token_to_id: HashMap<String, u32>,
    /// Dense table `id_to_bytes[id]` storing pre-decoded raw UTF-8 bytes for `id < dense_limit`.
    id_to_bytes: Vec<Box<[u8]>>,
    /// Sparse fallback for any vocab IDs outside `id_to_bytes`.
    sparse_id_to_bytes: HashMap<u32, Box<[u8]>>,
    byte_encoder: [char; 256],
}

impl ByteLevelBpe {
    /// Loads `vocab.json` and `merges.txt` from `dir`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Weights`] if `vocab.json` or `merges.txt` cannot be read or parsed.
    pub fn from_dir(dir: &Path) -> Result<Self, MetalError> {
        let vocab_path = dir.join("vocab.json");
        let merges_path = dir.join("merges.txt");

        let vocab_raw = fs::read_to_string(&vocab_path).map_err(|e| {
            MetalError::Weights(format!("failed to read {}: {e}", vocab_path.display()))
        })?;
        let token_to_id: HashMap<String, u32> = serde_json::from_str(&vocab_raw)
            .map_err(|e| MetalError::Weights(format!("invalid vocab.json: {e}")))?;

        let merges_raw = fs::read_to_string(&merges_path).map_err(|e| {
            MetalError::Weights(format!("failed to read {}: {e}", merges_path.display()))
        })?;

        Ok(Self::from_parts(token_to_id, &merges_raw))
    }

    /// Builds a [`ByteLevelBpe`] from an already-parsed `token_to_id` map and `merges.txt` text.
    #[must_use]
    pub fn from_parts(token_to_id: HashMap<String, u32>, merges_raw: &str) -> Self {
        let byte_encoder = build_gpt2_byte_encoder();
        let mut char_to_byte: HashMap<char, u8> = HashMap::with_capacity(256);
        for (b, &ch) in byte_encoder.iter().enumerate() {
            if let Ok(byte) = u8::try_from(b) {
                char_to_byte.insert(ch, byte);
            }
        }

        // Assign sequential internal `u32` symbol IDs to all vocab tokens + any extra merge parts.
        let mut sym_to_id_map: HashMap<String, u32> =
            HashMap::with_capacity(token_to_id.len() + 512);
        let mut sym_to_vocab_id: Vec<Option<u32>> = Vec::with_capacity(token_to_id.len() + 512);
        let mut sym_fallback_bytes: HashMap<u32, Box<[u8]>> = HashMap::new();

        let mut intern = |tok: &str, vocab_id: Option<u32>| -> u32 {
            if let Some(&existing) = sym_to_id_map.get(tok) {
                if vocab_id.is_some()
                    && let Some(slot) = sym_to_vocab_id.get_mut(existing as usize)
                {
                    *slot = vocab_id;
                }
                return existing;
            }
            let sym = u32::try_from(sym_to_vocab_id.len()).unwrap_or(u32::MAX);
            sym_to_id_map.insert(tok.to_owned(), sym);
            sym_to_vocab_id.push(vocab_id);
            if vocab_id.is_none() {
                let decoded: Vec<u8> = tok
                    .chars()
                    .filter_map(|c| char_to_byte.get(&c).copied())
                    .collect();
                sym_fallback_bytes.insert(sym, decoded.into_boxed_slice());
            }
            sym
        };

        // Pre-populate dense decode table `id_to_bytes`.
        let max_dense = token_to_id
            .values()
            .copied()
            .filter(|&id| id < 262_144)
            .max()
            .map_or(0, |m| m as usize + 1);
        let mut id_to_bytes: Vec<Box<[u8]>> = vec![Box::new([]); max_dense];
        let mut sparse_id_to_bytes: HashMap<u32, Box<[u8]>> = HashMap::new();

        for (tok, &id) in &token_to_id {
            intern(tok, Some(id));
            let decoded: Box<[u8]> = tok
                .chars()
                .filter_map(|c| char_to_byte.get(&c).copied())
                .collect::<Vec<u8>>()
                .into_boxed_slice();
            if let Some(slot) = id_to_bytes.get_mut(id as usize) {
                *slot = decoded;
            } else {
                sparse_id_to_bytes.insert(id, decoded);
            }
        }

        // Map all 256 single bytes to their internal symbol IDs.
        let mut byte_to_sym = [0u32; 256];
        for b in 0..256usize {
            let mut ch_buf = [0u8; 4];
            let s = byte_encoder[b].encode_utf8(&mut ch_buf);
            let vid = token_to_id.get(s).copied();
            byte_to_sym[b] = intern(s, vid);
        }

        // Compile `merges.txt` into integer `(left_sym, right_sym) -> (rank, merged_sym)`.
        let mut merge_table: HashMap<(u32, u32), (u32, u32)> =
            HashMap::with_capacity(merges_raw.lines().count());
        let mut rank = 0u32;
        let mut merged_buf = String::with_capacity(64);
        for line in merges_raw.lines() {
            let trimmed = line.trim_end_matches('\r').trim();
            if trimmed.is_empty() || trimmed.starts_with("#version:") {
                continue;
            }
            if let Some((a, b)) = trimmed.split_once(' ') {
                let left_sym = intern(a, token_to_id.get(a).copied());
                let right_sym = intern(b, token_to_id.get(b).copied());
                merged_buf.clear();
                merged_buf.push_str(a);
                merged_buf.push_str(b);
                let merged_vid = token_to_id.get(merged_buf.as_str()).copied();
                let merged_sym = intern(&merged_buf, merged_vid);
                merge_table
                    .entry((left_sym, right_sym))
                    .or_insert((rank, merged_sym));
                rank = rank.saturating_add(1);
            }
        }

        Self {
            byte_to_sym,
            merge_table,
            sym_to_vocab_id,
            sym_fallback_bytes,
            token_to_id,
            id_to_bytes,
            sparse_id_to_bytes,
            byte_encoder,
        }
    }

    /// Returns the vocab token ID for an exact raw string in `vocab.json` (unmapped, e.g. special
    /// tokens like `<|im_start|>`).
    #[must_use]
    pub fn raw_token_id(&self, token: &str) -> Option<u32> {
        self.token_to_id.get(token).copied()
    }

    /// Looks up a single exact UTF-8 piece after applying the GPT-2 byte-to-unicode mapping.
    #[must_use]
    pub fn encode_single_piece(&self, piece: &str) -> Option<u32> {
        let mut encoded = String::with_capacity(piece.len() * 2);
        for &b in piece.as_bytes() {
            encoded.push(self.byte_encoder[usize::from(b)]);
        }
        self.token_to_id.get(&encoded).copied()
    }

    /// Encodes plain UTF-8 text into `u32` token IDs using Qwen3 pre-tokenization and integer-ID
    /// BPE merges with zero per-step string allocations.
    #[must_use]
    pub fn encode_u32(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 2 + 4);
        let mut syms: Vec<u32> = Vec::with_capacity(32);
        for chunk in pretokenize_qwen3(text) {
            self.encode_chunk_into(chunk, &mut syms, &mut out);
        }
        out
    }

    /// Encodes plain UTF-8 text into `i32` token IDs.
    #[must_use]
    pub fn encode_i32(&self, text: &str) -> Vec<i32> {
        self.encode_u32(text)
            .into_iter()
            .map(|id| i32::try_from(id).unwrap_or(0))
            .collect()
    }

    /// Returns the pre-decoded raw UTF-8 bytes for `id`, or an empty slice if unknown.
    #[must_use]
    pub fn decode_id_bytes(&self, id: u32) -> &[u8] {
        if let Some(bytes) = self.id_to_bytes.get(id as usize) {
            bytes
        } else {
            self.sparse_id_to_bytes.get(&id).map_or(&[], Box::as_ref)
        }
    }

    fn encode_chunk_into(&self, chunk: &str, syms: &mut Vec<u32>, out: &mut Vec<u32>) {
        if chunk.is_empty() {
            return;
        }
        syms.clear();
        syms.extend(
            chunk
                .as_bytes()
                .iter()
                .map(|&b| self.byte_to_sym[usize::from(b)]),
        );

        while syms.len() >= 2 {
            let mut best_rank = u32::MAX;
            let mut best_pair = (0u32, 0u32);
            let mut best_merged = 0u32;
            for pair in syms.windows(2) {
                let key = (pair[0], pair[1]);
                if let Some(&(rank, merged)) = self.merge_table.get(&key)
                    && rank < best_rank
                {
                    best_rank = rank;
                    best_pair = key;
                    best_merged = merged;
                }
            }
            if best_rank == u32::MAX {
                break;
            }
            // In-place compaction: zero heap allocation per merge pass!
            let mut read = 0usize;
            let mut write = 0usize;
            let len = syms.len();
            while read < len {
                if read + 1 < len && syms[read] == best_pair.0 && syms[read + 1] == best_pair.1 {
                    syms[write] = best_merged;
                    write += 1;
                    read += 2;
                } else {
                    syms[write] = syms[read];
                    write += 1;
                    read += 1;
                }
            }
            syms.truncate(write);
        }

        for &sym in syms.iter() {
            if let Some(Some(vid)) = self.sym_to_vocab_id.get(sym as usize) {
                out.push(*vid);
            } else if let Some(raw_bytes) = self.sym_fallback_bytes.get(&sym) {
                for &b in raw_bytes {
                    let b_sym = self.byte_to_sym[usize::from(b)];
                    if let Some(Some(vid)) = self.sym_to_vocab_id.get(b_sym as usize) {
                        out.push(*vid);
                    }
                }
            }
        }
    }
}

/// Builds the standard GPT-2 byte-to-Unicode bijection table (`256` entries).
#[must_use]
pub fn build_gpt2_byte_encoder() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut extra = 0u32;
    for b in 0u16..=255 {
        let byte = u8::try_from(b).unwrap_or(0);
        let is_direct = matches!(byte, 33..=126 | 161..=172 | 174..=255);
        if is_direct {
            table[usize::from(byte)] = char::from(byte);
        } else {
            table[usize::from(byte)] = char::from_u32(256 + extra).unwrap_or('?');
            extra += 1;
        }
    }
    table
}

#[inline]
fn is_qwen_letter(c: char) -> bool {
    c.is_alphabetic()
}

#[inline]
fn is_qwen_number(c: char) -> bool {
    c.is_numeric()
}

#[inline]
fn is_qwen_punct_or_sym(c: char) -> bool {
    !c.is_whitespace() && !is_qwen_letter(c) && !is_qwen_number(c)
}

fn match_ascii_contraction(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    if bytes.first().copied() != Some(b'\'') || bytes.len() < 2 {
        return None;
    }
    if bytes.len() >= 3 {
        let b1 = bytes[1].to_ascii_lowercase();
        let b2 = bytes[2].to_ascii_lowercase();
        if matches!((b1, b2), (b'r' | b'v', b'e') | (b'l', b'l')) {
            return Some(3);
        }
    }
    let b1 = bytes[1].to_ascii_lowercase();
    if matches!(b1, b's' | b't' | b'm' | b'd') {
        return Some(2);
    }
    None
}

/// Qwen2 / Qwen3 byte-level BPE pre-tokenizer matching the official cl100k-derived regex:
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|
/// ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
#[must_use]
pub fn pretokenize_qwen3(text: &str) -> Vec<&str> {
    let mut chunks = Vec::new();
    let mut i = 0usize;
    let n = text.len();

    while i < n {
        let rest = &text[i..];
        if let Some(len) = match_ascii_contraction(rest) {
            chunks.push(&text[i..i + len]);
            i += len;
            continue;
        }

        let mut it = rest.char_indices();
        let Some((_, c0)) = it.next() else {
            break;
        };
        let c0_len = c0.len_utf8();
        let c1_opt = it.next().map(|(_, c)| c);

        // `[^\r\n\p{L}\p{N}]?\p{L}+`
        if is_qwen_letter(c0)
            || (c0 != '\r'
                && c0 != '\n'
                && !is_qwen_number(c0)
                && c1_opt.is_some_and(is_qwen_letter))
        {
            let mut end = i + c0_len;
            for (off, ch) in rest[c0_len..].char_indices() {
                if is_qwen_letter(ch) {
                    end = i + c0_len + off + ch.len_utf8();
                } else {
                    break;
                }
            }
            chunks.push(&text[i..end]);
            i = end;
            continue;
        }

        // Single digit `\p{N}`
        if is_qwen_number(c0) {
            chunks.push(&text[i..i + c0_len]);
            i += c0_len;
            continue;
        }

        // ` ?[^\s\p{L}\p{N}]+[\r\n]*`
        if is_qwen_punct_or_sym(c0) || (c0 == ' ' && c1_opt.is_some_and(is_qwen_punct_or_sym)) {
            let mut pos = if c0 == ' ' { i + 1 } else { i };
            while let Some(ch) = text[pos..].chars().next() {
                if is_qwen_punct_or_sym(ch) {
                    pos += ch.len_utf8();
                } else {
                    break;
                }
            }
            while let Some(ch) = text[pos..].chars().next() {
                if ch == '\r' || ch == '\n' {
                    pos += ch.len_utf8();
                } else {
                    break;
                }
            }
            chunks.push(&text[i..pos]);
            i = pos;
            continue;
        }

        // Whitespace: `\s*[\r\n]+` or `\s+(?!\S)` or `\s+`
        if c0.is_whitespace() {
            let next_i = consume_qwen3_whitespace(text, i, n);
            chunks.push(&text[i..next_i]);
            i = next_i;
            continue;
        }

        chunks.push(&text[i..i + c0_len]);
        i += c0_len;
    }

    chunks
}

fn consume_qwen3_whitespace(text: &str, i: usize, n: usize) -> usize {
    let mut ws_end = i;
    let mut last_nl_end = None;
    for (off, ch) in text[i..].char_indices() {
        if ch.is_whitespace() {
            let e = i + off + ch.len_utf8();
            ws_end = e;
            if ch == '\r' || ch == '\n' {
                last_nl_end = Some(e);
            }
        } else {
            break;
        }
    }
    if let Some(nl_end) = last_nl_end {
        return nl_end;
    }
    if ws_end < n
        && let Some((last_off, _)) = text[i..ws_end].char_indices().last()
        && last_off > 0
    {
        return i + last_off;
    }
    ws_end
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pretokenizer_matches_qwen3_boundaries() {
        assert_eq!(pretokenize_qwen3("。，"), vec!["。，"]);
        assert_eq!(pretokenize_qwen3("。今天天气不错"), vec!["。今天天气不错"]);
        assert_eq!(
            pretokenize_qwen3("。，在 VSCode 里调试代码"),
            vec!["。，", "在", " VSCode", " 里调试代码"]
        );
        assert_eq!(pretokenize_qwen3("123元"), vec!["1", "2", "3", "元"]);
        assert_eq!(
            pretokenize_qwen3("it's Rust/Swift!"),
            vec!["it", "'s", " Rust", "/Swift", "!"]
        );
    }

    #[test]
    fn gpt2_byte_encoder_maps_space_and_newline() {
        let enc = build_gpt2_byte_encoder();
        assert_eq!(enc[usize::from(b' ')], 'Ġ');
        assert_eq!(enc[usize::from(b'\n')], 'Ċ');
        assert_eq!(enc[usize::from(b'A')], 'A');
    }

    #[test]
    fn integer_bpe_merges_and_decodes_round_trip() {
        let enc = build_gpt2_byte_encoder();
        let mut vocab = HashMap::new();
        for (i, &ch) in enc.iter().enumerate() {
            vocab.insert(ch.to_string(), u32::try_from(i).unwrap_or(0));
        }
        vocab.insert("ab".to_string(), 256);
        vocab.insert("abc".to_string(), 257);
        vocab.insert("Ġab".to_string(), 258);
        let merges = "#version: 0.2\na b\nab c\nĠ ab\n";

        let bpe = ByteLevelBpe::from_parts(vocab, merges);
        let ids = bpe.encode_u32("abc ab");
        assert_eq!(ids, vec![257, 258]);

        let mut bytes = Vec::new();
        for &id in &ids {
            bytes.extend_from_slice(bpe.decode_id_bytes(id));
        }
        assert_eq!(String::from_utf8(bytes).ok().as_deref(), Some("abc ab"));
    }
}
