//! Zero-dependency pure-Rust Qwen3 Byte-Level BPE tokenizer (`vocab.json` + `merges.txt`)
//! tailored for Qwen3-ASR prompt construction and decoded transcript extraction.
//!
//! Delegates integer-ID BPE encoding and pre-decoded byte lookup to [`chime_metal::ByteLevelBpe`].

use std::{collections::HashMap, fs, path::Path};

use chime_metal::ByteLevelBpe;

use crate::VoiceError;

/// Special token IDs used by Qwen3-ASR prompts.
pub const IM_START_ID: i32 = 151_644;
/// `<|im_end|>` token ID.
pub const IM_END_ID: i32 = 151_645;
/// `<|endoftext|>` token ID.
pub const ENDOFTEXT_ID: i32 = 151_643;
/// `<|audio_start|>` token ID.
pub const AUDIO_START_ID: i32 = 151_669;
/// `<|audio_end|>` token ID.
pub const AUDIO_END_ID: i32 = 151_670;
/// `<|audio_pad|>` token ID.
pub const AUDIO_PAD_ID: i32 = 151_676;
/// `<asr_text>` tag delimiter emitted after language detection.
pub const ASR_TEXT_TAG: &str = "<asr_text>";

/// Compact Byte-Level BPE tokenizer for Qwen3-ASR.
#[derive(Debug)]
pub struct Qwen3Tokenizer {
    bpe: ByteLevelBpe,
    special_tokens: HashMap<String, i32>,
    special_ids: HashMap<i32, String>,
}

impl Qwen3Tokenizer {
    /// Loads `vocab.json` and `merges.txt` from a voice pack directory.
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError::InvalidPack`] or [`VoiceError::Parse`] if files are missing or
    /// malformed.
    pub fn from_dir(dir: &Path) -> Result<Self, VoiceError> {
        let bpe =
            ByteLevelBpe::from_dir(dir).map_err(|e| VoiceError::InvalidPack(e.to_string()))?;

        let mut special_tokens = HashMap::new();
        let mut special_ids = HashMap::new();
        for &(tok, id) in &[
            ("<|endoftext|>", ENDOFTEXT_ID),
            ("<|im_start|>", IM_START_ID),
            ("<|im_end|>", IM_END_ID),
            ("<|audio_start|>", AUDIO_START_ID),
            ("<|audio_end|>", AUDIO_END_ID),
            ("<|audio_pad|>", AUDIO_PAD_ID),
            (ASR_TEXT_TAG, 151_704),
        ] {
            special_tokens.insert(tok.to_owned(), id);
            special_ids.insert(id, tok.to_owned());
        }

        // Ingest any special tokens declared in tokenizer_config.json if present (overriding
        // default 151K IDs when using a pruned vocabulary pack).
        let tok_cfg_path = dir.join("tokenizer_config.json");
        if let Ok(raw) = fs::read_to_string(&tok_cfg_path)
            && let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw)
            && let Some(added) = val
                .get("added_tokens_decoder")
                .and_then(serde_json::Value::as_object)
        {
            for (id_str, entry) in added {
                if let (Ok(id), Some(content)) = (
                    id_str.parse::<i32>(),
                    entry.get("content").and_then(serde_json::Value::as_str),
                ) {
                    if let Some(old_id) = special_tokens.insert(content.to_owned(), id)
                        && old_id != id
                    {
                        special_ids.remove(&old_id);
                    }
                    special_ids.insert(id, content.to_owned());
                }
            }
        }
        // Also honor remapped special tokens stored directly in vocab.json.
        for tok in [
            "<|endoftext|>",
            "<|im_start|>",
            "<|im_end|>",
            "<|audio_start|>",
            "<|audio_end|>",
            "<|audio_pad|>",
            ASR_TEXT_TAG,
        ] {
            if let Some(raw_id) = bpe.raw_token_id(tok)
                && let Ok(id) = i32::try_from(raw_id)
            {
                if let Some(old_id) = special_tokens.insert(tok.to_owned(), id)
                    && old_id != id
                {
                    special_ids.remove(&old_id);
                }
                special_ids.insert(id, tok.to_owned());
            }
        }

        Ok(Self {
            bpe,
            special_tokens,
            special_ids,
        })
    }

    /// Builds `(prefix_ids, suffix_ids)` surrounding the audio feature embeddings:
    ///
    /// `<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\n<|audio_start|>`
    /// `[audio_features]`
    /// `<|audio_end|><|im_end|>\n<|im_start|>assistant\n`
    #[must_use]
    pub fn build_asr_prompt_parts(&self, system_prompt: &str) -> (Vec<i32>, Vec<i32>) {
        let im_start = self.special_id("<|im_start|>").unwrap_or(IM_START_ID);
        let im_end = self.special_id("<|im_end|>").unwrap_or(IM_END_ID);
        let audio_start = self.special_id("<|audio_start|>").unwrap_or(AUDIO_START_ID);
        let audio_end = self.special_id("<|audio_end|>").unwrap_or(AUDIO_END_ID);

        let mut prefix = Vec::with_capacity(64);
        prefix.push(im_start);
        prefix.extend(self.encode_plain("system\n"));
        if !system_prompt.trim().is_empty() {
            prefix.extend(self.encode_plain(system_prompt.trim()));
        }
        prefix.push(im_end);
        prefix.extend(self.encode_plain("\n"));
        prefix.push(im_start);
        prefix.extend(self.encode_plain("user\n"));
        prefix.push(audio_start);

        let mut suffix = Vec::with_capacity(16);
        suffix.push(audio_end);
        suffix.push(im_end);
        suffix.extend(self.encode_plain("\n"));
        suffix.push(im_start);
        suffix.extend(self.encode_plain("assistant\n"));

        (prefix, suffix)
    }

    /// Builds a pure text-only Qwen3 `ChatML` prompt for Pass 2 `mode: deliver` global rewriting:
    /// `<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\n{user_text}<|im_end|>\
    /// n<|im_start|>assistant\n`
    #[must_use]
    pub fn build_chat_prompt_ids(&self, system_prompt: &str, user_text: &str) -> Vec<i32> {
        let im_start = self.special_id("<|im_start|>").unwrap_or(IM_START_ID);
        let im_end = self.special_id("<|im_end|>").unwrap_or(IM_END_ID);

        let mut ids = Vec::with_capacity(128);
        ids.push(im_start);
        ids.extend(self.encode_plain("system\n"));
        if !system_prompt.trim().is_empty() {
            ids.extend(self.encode_plain(system_prompt.trim()));
        }
        ids.push(im_end);
        ids.extend(self.encode_plain("\n"));
        ids.push(im_start);
        ids.extend(self.encode_plain("user\n"));
        if !user_text.trim().is_empty() {
            ids.extend(self.encode_plain(user_text.trim()));
        }
        ids.push(im_end);
        ids.extend(self.encode_plain("\n"));
        ids.push(im_start);
        ids.extend(self.encode_plain("assistant\n"));
        ids
    }

    /// Encodes plain UTF-8 text (no special token parsing) via zero-alloc integer-ID BPE.
    #[must_use]
    pub fn encode_plain(&self, text: &str) -> Vec<i32> {
        self.bpe.encode_i32(text)
    }

    /// Decodes generated token IDs into raw text (preserving `<asr_text>` tag so caller can strip
    /// the `language X<asr_text>` header cleanly).
    #[must_use]
    pub fn decode_raw(&self, ids: &[i32]) -> String {
        let mut bytes: Vec<u8> = Vec::with_capacity(ids.len() * 3);
        let mut out = String::new();
        for &id in ids {
            if let Some(special) = self.special_ids.get(&id) {
                if !bytes.is_empty() {
                    out.push_str(&String::from_utf8_lossy(&bytes));
                    bytes.clear();
                }
                if special == ASR_TEXT_TAG {
                    out.push_str(ASR_TEXT_TAG);
                }
                continue;
            }
            if let Ok(uid) = u32::try_from(id) {
                bytes.extend_from_slice(self.bpe.decode_id_bytes(uid));
            }
        }
        if !bytes.is_empty() {
            out.push_str(&String::from_utf8_lossy(&bytes));
        }
        out
    }

    /// Looks up a special token ID by name.
    #[must_use]
    pub fn special_id(&self, name: &str) -> Option<i32> {
        self.special_tokens.get(name).copied()
    }
}

/// Extracts `(detected_language, transcript)` from Qwen3-ASR's `language X<asr_text>text` output.
/// Returns empty transcript when the model emits `language None` (silence / non-speech).
#[must_use]
pub fn parse_asr_output(raw: &str) -> (Option<String>, String) {
    if let Some(pos) = raw.find(ASR_TEXT_TAG) {
        let header = raw[..pos].trim();
        let body = raw[pos + ASR_TEXT_TAG.len()..].trim();
        if let Some(lang) = header.strip_prefix("language ") {
            let lang = lang.trim();
            if lang.eq_ignore_ascii_case("none") {
                return (None, String::new());
            }
            return (Some(lang.to_owned()), body.to_owned());
        }
        return (None, body.to_owned());
    }
    (None, raw.trim().to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_asr_language_tag_and_silence() {
        assert_eq!(
            parse_asr_output("language Chinese<asr_text>你好，世界。"),
            (Some("Chinese".into()), "你好，世界。".into())
        );
        assert_eq!(
            parse_asr_output("language None<asr_text>"),
            (None, String::new())
        );
        assert_eq!(parse_asr_output("纯文本测试"), (None, "纯文本测试".into()));
    }
}
