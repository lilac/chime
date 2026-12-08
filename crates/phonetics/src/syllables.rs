//! Canonical sorted Mandarin Pinyin syllable inventory (toneless).

use std::sync::OnceLock;

use pinyin::ToPinyinMulti;

/// Compact 16-bit identifier for a valid Mandarin syllable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SyllableId(pub u16);

/// Sorted table of standard toneless Mandarin Pinyin surface syllables (`v` normalized for `ü`).
pub static CANONICAL_SYLLABLES: &[&str] = &[
    "a", "ai", "an", "ang", "ao", "ba", "bai", "ban", "bang", "bao", "bei", "ben", "beng", "bi",
    "bian", "biao", "bie", "bin", "bing", "bo", "bu", "ca", "cai", "can", "cang", "cao", "ce",
    "cen", "ceng", "cha", "chai", "chan", "chang", "chao", "che", "chen", "cheng", "chi", "chong",
    "chou", "chu", "chua", "chuai", "chuan", "chuang", "chui", "chun", "chuo", "ci", "cong", "cou",
    "cu", "cuan", "cui", "cun", "cuo", "da", "dai", "dan", "dang", "dao", "de", "dei", "den",
    "deng", "di", "dia", "dian", "diao", "die", "ding", "diu", "dong", "dou", "du", "duan", "dui",
    "dun", "duo", "e", "ei", "en", "eng", "er", "fa", "fan", "fang", "fei", "fen", "feng", "fiao",
    "fo", "fou", "fu", "ga", "gai", "gan", "gang", "gao", "ge", "gei", "gen", "geng", "gong",
    "gou", "gu", "gua", "guai", "guan", "guang", "gui", "gun", "guo", "ha", "hai", "han", "hang",
    "hao", "he", "hei", "hen", "heng", "hong", "hou", "hu", "hua", "huai", "huan", "huang", "hui",
    "hun", "huo", "ji", "jia", "jian", "jiang", "jiao", "jie", "jin", "jing", "jiong", "jiu", "ju",
    "juan", "jue", "jun", "ka", "kai", "kan", "kang", "kao", "ke", "kei", "ken", "keng", "kong",
    "kou", "ku", "kua", "kuai", "kuan", "kuang", "kui", "kun", "kuo", "la", "lai", "lan", "lang",
    "lao", "le", "lei", "leng", "li", "lia", "lian", "liang", "liao", "lie", "lin", "ling", "liu",
    "lo", "long", "lou", "lu", "luan", "lun", "luo", "lv", "lve", "m", "ma", "mai", "man", "mang",
    "mao", "me", "mei", "men", "meng", "mi", "mian", "miao", "mie", "min", "ming", "miu", "mo",
    "mou", "mu", "n", "na", "nai", "nan", "nang", "nao", "ne", "nei", "nen", "neng", "ng", "ni",
    "nian", "niang", "niao", "nie", "nin", "ning", "niu", "nong", "nou", "nu", "nuan", "nun",
    "nuo", "nv", "nve", "o", "ou", "pa", "pai", "pan", "pang", "pao", "pei", "pen", "peng", "pi",
    "pian", "piao", "pie", "pin", "ping", "po", "pou", "pu", "qi", "qia", "qian", "qiang", "qiao",
    "qie", "qin", "qing", "qiong", "qiu", "qu", "quan", "que", "qun", "ran", "rang", "rao", "re",
    "ren", "reng", "ri", "rong", "rou", "ru", "rua", "ruan", "rui", "run", "ruo", "sa", "sai",
    "san", "sang", "sao", "se", "sen", "seng", "sha", "shai", "shan", "shang", "shao", "she",
    "shei", "shen", "sheng", "shi", "shou", "shu", "shua", "shuai", "shuan", "shuang", "shui",
    "shun", "shuo", "si", "song", "sou", "su", "suan", "sui", "sun", "suo", "ta", "tai", "tan",
    "tang", "tao", "te", "tei", "teng", "ti", "tian", "tiao", "tie", "ting", "tong", "tou", "tu",
    "tuan", "tui", "tun", "tuo", "wa", "wai", "wan", "wang", "wei", "wen", "weng", "wo", "wu",
    "xi", "xia", "xian", "xiang", "xiao", "xie", "xin", "xing", "xiong", "xiu", "xu", "xuan",
    "xue", "xun", "ya", "yan", "yang", "yao", "ye", "yi", "yin", "ying", "yo", "yong", "you", "yu",
    "yuan", "yue", "yun", "za", "zai", "zan", "zang", "zao", "ze", "zei", "zen", "zeng", "zha",
    "zhai", "zhan", "zhang", "zhao", "zhe", "zhei", "zhen", "zheng", "zhi", "zhong", "zhou", "zhu",
    "zhua", "zhuai", "zhuan", "zhuang", "zhui", "zhun", "zhuo", "zi", "zong", "zou", "zu", "zuan",
    "zui", "zun", "zuo",
];

/// Normalizes tone numbers and `ü`/`u:` into canonical lowercase Pinyin (`lv`, `nve`).
#[must_use]
pub fn normalize_pinyin_syllable(raw: &str) -> String {
    let trimmed = raw
        .trim()
        .trim_end_matches(|c: char| c.is_ascii_digit())
        .replace("u:", "v")
        .replace('ü', "v")
        .to_ascii_lowercase();
    match trimmed.as_str() {
        "lue" => "lve".to_string(),
        "nue" => "nve".to_string(),
        _ => trimmed,
    }
}

/// Looks up a normalized Pinyin syllable in $O(\log N)$ via binary search.
#[must_use]
pub fn lookup_syllable(s: &str) -> Option<SyllableId> {
    CANONICAL_SYLLABLES
        .binary_search(&s)
        .ok()
        .and_then(|idx| u16::try_from(idx).ok())
        .map(SyllableId)
}

/// Checks whether `s` is a valid standard Mandarin Pinyin syllable.
#[must_use]
pub fn is_valid_syllable(s: &str) -> bool {
    // Exclude bare nasal interjections `m`/`n` from greedy multi-syllable splits unless isolated.
    if matches!(s, "m" | "n" | "ng") {
        return false;
    }
    lookup_syllable(s).is_some()
}

/// Returns `true` if `s` is a non-empty strict prefix of at least one canonical Mandarin Pinyin
/// syllable (e.g. `"zh"`, `"zho"`, `"zhon"`, `"tia"`, `"xua"`, `"qion"`, `"g"`).
#[must_use]
pub fn is_proper_syllable_prefix(s: &str) -> bool {
    if s.is_empty() || s.len() >= 6 {
        return false;
    }
    let idx = CANONICAL_SYLLABLES.partition_point(|&syl| syl < s);
    for &cand in CANONICAL_SYLLABLES.get(idx..).into_iter().flatten().take(2) {
        if cand.len() > s.len() && cand.starts_with(s) {
            return true;
        }
        if !cand.starts_with(s) {
            break;
        }
    }
    false
}

/// Resolves a [`SyllableId`] back to its canonical string slice.
#[must_use]
pub fn canonical_syllable(id: SyllableId) -> &'static str {
    CANONICAL_SYLLABLES
        .get(usize::from(id.0))
        .copied()
        .unwrap_or("")
}

/// Returns `true` if `s` is a valid Mandarin Pinyin consonant initial (`b..w`, `zh`, `ch`, `sh`).
#[must_use]
pub fn is_pinyin_initial(s: &str) -> bool {
    matches!(
        s,
        "b" | "p"
            | "m"
            | "f"
            | "d"
            | "t"
            | "n"
            | "l"
            | "g"
            | "k"
            | "h"
            | "j"
            | "q"
            | "x"
            | "z"
            | "c"
            | "s"
            | "r"
            | "y"
            | "w"
            | "zh"
            | "ch"
            | "sh"
    )
}

/// Expands a Mandarin consonant initial (`k`, `b`, `z`, `zh`, `sh`, ...) into all canonical
/// [`SyllableId`]s sharing that prefix (for `z`/`c`/`s`, also includes `zh`/`ch`/`sh` so mixed
/// Jianpin+Quanpin like `zme` recovers both `怎么` and `这么`).
#[must_use]
pub fn syllables_for_initial(init: &str) -> Vec<SyllableId> {
    if !is_pinyin_initial(init) {
        return Vec::new();
    }
    let start = CANONICAL_SYLLABLES.partition_point(|&s| s < init);
    let mut out = Vec::with_capacity(24);
    for (offset, &syl) in CANONICAL_SYLLABLES[start..].iter().enumerate() {
        if !syl.starts_with(init) {
            break;
        }
        if matches!(syl, "m" | "n" | "ng") {
            continue;
        }
        if let Ok(id) = u16::try_from(start + offset) {
            out.push(SyllableId(id));
        }
    }
    out
}

/// Returns every Unicode CJK Unified Ideograph (`U+4E00..=U+9FFF`) whose Mandarin reading
/// (including heteronyms) maps to `id`, lazily built once on first single-syllable lookup (~2 ms).
#[must_use]
pub fn unicode_chars_for_syllable(id: SyllableId) -> &'static [char] {
    static INDEX: OnceLock<Vec<Vec<char>>> = OnceLock::new();
    let table = INDEX.get_or_init(|| {
        let mut buckets: Vec<Vec<char>> = vec![Vec::new(); CANONICAL_SYLLABLES.len()];
        for cp in 0x4E00_u32..=0x9FFF_u32 {
            let Some(ch) = char::from_u32(cp) else {
                continue;
            };
            let Some(multi) = ch.to_pinyin_multi() else {
                continue;
            };
            for py in multi {
                let norm = normalize_pinyin_syllable(py.plain());
                if let Some(sid) = lookup_syllable(&norm) {
                    let bucket = &mut buckets[usize::from(sid.0)];
                    if bucket.last().copied() != Some(ch) && !bucket.contains(&ch) {
                        bucket.push(ch);
                    }
                }
            }
        }
        buckets
    });
    table.get(usize::from(id.0)).map_or(&[], Vec::as_slice)
}

/// Extracts the 4-bit Mandarin tone mask for `ch` (`bit 0` = tone 1, `bit 1` = tone 2,
/// `bit 2` = tone 3, `bit 3` = tone 4; `0` for non-CJK or neutral-only characters).
/// When `syllable_hint` is non-empty, only readings matching that normalized toneless syllable are
/// counted first (with automatic fallback to all readings if no exact reading matches, e.g. fuzzy
/// or Shuangpin input).
#[must_use]
pub fn char_tone_mask_for_syllable(ch: char, syllable_hint: &str) -> u8 {
    let Some(multi) = ch.to_pinyin_multi() else {
        return 0;
    };
    let norm_hint = if syllable_hint.is_empty() {
        String::new()
    } else {
        normalize_pinyin_syllable(syllable_hint)
    };
    let mut matched_mask: u8 = 0;
    let mut all_mask: u8 = 0;
    for py in multi {
        let bit = match py.with_tone_num_end().as_bytes().last().copied() {
            Some(b'1') => 1_u8 << 0,
            Some(b'2') => 1_u8 << 1,
            Some(b'3') => 1_u8 << 2,
            Some(b'4') => 1_u8 << 3,
            _ => 0,
        };
        if bit == 0 {
            continue;
        }
        all_mask |= bit;
        if !norm_hint.is_empty() && normalize_pinyin_syllable(py.plain()) == norm_hint {
            matched_mask |= bit;
        }
    }
    if matched_mask != 0 {
        matched_mask
    } else {
        all_mask
    }
}

/// Extracts the 4-bit Mandarin tone mask across all standard readings of `ch`.
#[must_use]
pub fn char_tone_mask(ch: char) -> u8 {
    char_tone_mask_for_syllable(ch, "")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_keep_canonical_table_strictly_sorted() {
        for pair in CANONICAL_SYLLABLES.windows(2) {
            assert!(
                pair[0] < pair[1],
                "CANONICAL_SYLLABLES out of order: {} >= {}",
                pair[0],
                pair[1]
            );
        }
    }

    #[test]
    fn test_should_normalize_umlaut_and_tones() {
        assert_eq!(normalize_pinyin_syllable("lü4"), "lv");
        assert_eq!(normalize_pinyin_syllable("u:e"), "ve");
        assert_eq!(normalize_pinyin_syllable("shuang1"), "shuang");
    }

    #[test]
    fn test_should_extract_mandarin_tone_masks() {
        // 一 (yī) -> tone 1 (bit 0)
        assert_ne!(char_tone_mask_for_syllable('一', "yi") & (1 << 0), 0);
        // 是 (shì) -> tone 4 (bit 3)
        assert_eq!(char_tone_mask_for_syllable('是', "shi"), 1 << 3);
        // 好 (hǎo / hào) -> tones 3 & 4
        assert_eq!(
            char_tone_mask_for_syllable('好', "hao"),
            (1 << 2) | (1 << 3)
        );
        // Non-CJK returns 0
        assert_eq!(char_tone_mask('a'), 0);
    }
}
