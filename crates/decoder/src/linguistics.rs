//! Chinese linguistic, prosodic, syntactic, and pronoun-symmetry scoring primitives used by
//! [`crate::LatticeDecoder`].

use std::collections::HashMap;

use chime_lexicon::{Lexicon, annotate_chinese_word};
use chime_phonetics::{
    FuzzyConfig, ShuangpinScheme, SyllableId, expand_shuangpin_pair, lookup_syllable,
};
use smallvec::SmallVec;

use crate::{Candidate, DecodeContext, MatchKind};

/// Computes `O(N)` left-reachable and right-reachable canonical Pinyin syllable boundary masks so
/// modeless English substring lookup skips impossible mid-syllable positions on canonical inputs.
pub(crate) fn compute_canonical_boundary_masks(lower: &str) -> (Vec<bool>, Vec<bool>) {
    let n = lower.len();
    let bytes = lower.as_bytes();
    let mut left = vec![false; n + 1];
    left[0] = true;
    for i in 0..n {
        if !left[i] {
            continue;
        }
        if bytes[i] == b'\'' {
            left[i + 1] = true;
            continue;
        }
        let max_len = (n - i).min(6);
        for len in 1..=max_len {
            let sub = &lower[i..i + len];
            if sub.contains('\'') {
                break;
            }
            if chime_phonetics::is_valid_syllable(sub) {
                left[i + len] = true;
            }
        }
    }

    let mut right = vec![false; n + 1];
    right[n] = true;
    for i in (0..n).rev() {
        if bytes[i] == b'\'' {
            right[i] = right[i + 1];
            continue;
        }
        let max_len = (n - i).min(6);
        for len in 1..=max_len {
            if !right[i + len] {
                continue;
            }
            let sub = &lower[i..i + len];
            if sub.contains('\'') {
                break;
            }
            if chime_phonetics::is_valid_syllable(sub) {
                right[i] = true;
                break;
            }
        }
    }
    (left, right)
}

pub(crate) const fn combine_beam_kind(prev: MatchKind, next: MatchKind) -> MatchKind {
    if matches!(prev, MatchKind::TypoCorrected) || matches!(next, MatchKind::TypoCorrected) {
        MatchKind::TypoCorrected
    } else if matches!(prev, MatchKind::Fuzzy) || matches!(next, MatchKind::Fuzzy) {
        MatchKind::Fuzzy
    } else if matches!(prev, MatchKind::Abbreviation) || matches!(next, MatchKind::Abbreviation) {
        MatchKind::Abbreviation
    } else if matches!(prev, MatchKind::CodeSwitch) && matches!(next, MatchKind::CodeSwitch) {
        MatchKind::CodeSwitch
    } else {
        MatchKind::Exact
    }
}

pub(crate) const fn merge_match_kind(a: MatchKind, b: MatchKind) -> MatchKind {
    if matches!(a, MatchKind::TypoCorrected) || matches!(b, MatchKind::TypoCorrected) {
        MatchKind::TypoCorrected
    } else if matches!(a, MatchKind::Fuzzy) || matches!(b, MatchKind::Fuzzy) {
        MatchKind::Fuzzy
    } else if matches!(a, MatchKind::Abbreviation) || matches!(b, MatchKind::Abbreviation) {
        MatchKind::Abbreviation
    } else {
        MatchKind::Exact
    }
}

pub(crate) fn extract_greedy_syllables(
    lower: &str,
    scheme: ShuangpinScheme,
) -> Option<SmallVec<[SyllableId; 8]>> {
    if lower.is_empty() {
        return None;
    }
    let mut out = SmallVec::new();
    if scheme != ShuangpinScheme::Full {
        let bytes = lower.as_bytes();
        if !bytes.len().is_multiple_of(2) {
            return None;
        }
        let mut i = 0usize;
        while i < bytes.len() {
            let first = expand_shuangpin_pair(scheme, bytes[i], bytes[i + 1])
                .into_iter()
                .next()?;
            out.push(first);
            i += 2;
        }
        return Some(out);
    }

    let n = lower.len();
    let mut pos = 0usize;
    while pos < n {
        if lower.as_bytes()[pos] == b'\'' {
            pos += 1;
            continue;
        }
        let max_len = (n - pos).min(6);
        let mut matched = None;
        for len in (1..=max_len).rev() {
            let sub = &lower[pos..pos + len];
            if !sub.contains('\'')
                && let Some(id) = lookup_syllable(sub)
            {
                // Avoid greedy split failure like `tian` + `g` when `ti` + `ang` is valid:
                let rem = &lower[pos + len..];
                if rem.is_empty() || chime_phonetics::can_segment_exact(rem) {
                    matched = Some((id, len));
                    break;
                }
            }
        }
        let (id, len) = matched?;
        out.push(id);
        pos += len;
    }
    Some(out)
}

/// Promotes the highest-ranked `MatchKind::Completion` candidate into slot #2 (`index 1`) so
/// poetry/proverb/idiom `Tab` completions are always visible on Page 1 of the compact 1x5 bar.
pub fn promote_top_completion_into_bar(candidates: &mut [Candidate]) {
    if let Some(comp_pos) = candidates
        .iter()
        .position(|c| c.kind == MatchKind::Completion)
        && comp_pos >= 2
    {
        candidates[1..=comp_pos].rotate_right(1);
    }
}

pub(crate) fn matches_expected_clause_prefix(
    lower_raw: &str,
    expected_clause: &str,
    ctx: &DecodeContext<'_>,
) -> bool {
    let clean_raw: String = lower_raw
        .bytes()
        .filter(u8::is_ascii_lowercase)
        .map(char::from)
        .collect();
    if clean_raw.len() < 4 {
        return false;
    }
    let cjk_only: String = expected_clause
        .chars()
        .filter(|c| ('\u{4E00}'..='\u{9FA5}').contains(c))
        .collect();
    let Some(py_spaced) = annotate_chinese_word(&cjk_only, &HashMap::new()) else {
        return false;
    };
    let joined_py: String = py_spaced.split_whitespace().collect();
    if ctx.scheme == ShuangpinScheme::Full && joined_py.starts_with(&clean_raw) {
        return true;
    }
    let Some(typed_syls) = extract_greedy_syllables(lower_raw, ctx.scheme) else {
        return false;
    };
    if typed_syls.len() < 2 {
        return false;
    }
    let expected_syls: Vec<SyllableId> = py_spaced
        .split_whitespace()
        .filter_map(lookup_syllable)
        .collect();
    if expected_syls.len() < typed_syls.len() {
        return false;
    }
    expand_fuzzy_prefix_queries(&typed_syls, &ctx.fuzzy)
        .iter()
        .any(|(q, _)| expected_syls.starts_with(q))
}

pub(crate) fn expand_fuzzy_prefix_queries(
    exact: &[SyllableId],
    fuzzy: &FuzzyConfig,
) -> Vec<(SmallVec<[SyllableId; 8]>, f32)> {
    let mut variants: Vec<(SmallVec<[SyllableId; 8]>, f32)> =
        vec![(SmallVec::from_slice(exact), 0.0)];
    for (pos, &syl_id) in exact.iter().enumerate() {
        let canonical = chime_phonetics::canonical_syllable(syl_id);
        for (alt_id, pen) in fuzzy.expand(canonical).into_iter().take(2) {
            if variants.len() >= 6 {
                break;
            }
            let mut copy = SmallVec::from_slice(exact);
            copy[pos] = alt_id;
            variants.push((copy, pen));
        }
    }
    variants
}

pub(crate) fn is_grammatical_affix(word: &str) -> bool {
    matches!(
        word,
        "的" | "地"
            | "得"
            | "了"
            | "着"
            | "过"
            | "吧"
            | "吗"
            | "呢"
            | "啊"
            | "呀"
            | "啦"
            | "中"
            | "里"
            | "上"
            | "下"
            | "内"
            | "外"
            | "前"
            | "后"
            | "时"
            | "们"
            | "不"
            | "没"
            | "最"
            | "很"
            | "太"
            | "更"
            | "挺"
            | "也"
            | "都"
            | "就"
            | "才"
            | "还"
            | "又"
            | "再"
            | "把"
            | "被"
            | "给"
            | "让"
            | "对"
            | "和"
            | "与"
            | "个"
            | "些"
            | "本"
            | "这"
            | "那"
            | "该"
            | "每"
            | "各"
    )
}

pub(crate) fn is_numeral_or_dem_classifier(word: &str) -> bool {
    let mut chars = word.chars();
    let (Some(c1), Some(c2), None) = (chars.next(), chars.next(), chars.next()) else {
        return false;
    };
    is_numeral_or_dem_classifier_chars(c1, c2)
}

pub(crate) fn is_numeral_or_dem_classifier_chars(c1: char, c2: char) -> bool {
    matches!(
        c1,
        '一' | '二'
            | '两'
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
            | '几'
            | '每'
            | '这'
            | '那'
            | '哪'
            | '半'
            | '各'
            | '整'
            | '首'
    ) && matches!(
        c2,
        '个' | '位'
            | '只'
            | '条'
            | '张'
            | '件'
            | '种'
            | '块'
            | '杯'
            | '本'
            | '部'
            | '台'
            | '碗'
            | '次'
            | '场'
            | '段'
            | '套'
            | '份'
            | '家'
            | '双'
            | '顿'
            | '朵'
            | '颗'
            | '棵'
            | '辆'
            | '座'
            | '篇'
            | '层'
            | '句'
            | '步'
            | '名'
            | '员'
            | '把'
            | '副'
            | '幅'
            | '首'
            | '封'
            | '顶'
            | '支'
            | '束'
            | '盘'
            | '壶'
            | '粒'
            | '栋'
            | '门'
            | '项'
            | '笔'
            | '间'
            | '瓶'
            | '盒'
            | '页'
            | '格'
    )
}

pub(crate) fn is_non_nominal_functor(word: &str) -> bool {
    matches!(
        word,
        "并" | "且"
            | "或"
            | "及"
            | "与"
            | "而"
            | "但"
            | "却"
            | "把"
            | "被"
            | "从"
            | "向"
            | "往"
            | "替"
            | "了"
            | "着"
            | "过"
            | "也"
            | "都"
            | "就"
            | "才"
            | "又"
            | "还"
            | "再"
            | "更"
    )
}

pub(crate) fn is_dangling_final_functor(word: &str) -> bool {
    matches!(
        word,
        "把" | "被" | "并" | "且" | "及" | "与" | "从" | "往" | "向" | "对于" | "关于"
    )
}

pub(crate) fn has_feminine_or_neuter_cue(left_context: &str) -> bool {
    const INANIMATE_CUES: &[&str] = &[
        "模型",
        "系统",
        "代码",
        "程序",
        "软件",
        "工具",
        "服务",
        "接口",
        "应用",
        "输入法",
        "脚本",
        "版本",
        "功能",
        "框架",
        "引擎",
        "数据",
        "文件",
        "文档",
        "问题",
        "方案",
        "产品",
        "设备",
        "手机",
        "电脑",
        "键盘",
        "词库",
        "按钮",
        "页面",
        "日志",
        "项目",
        "仓库",
        "任务",
        "流程",
        "机制",
        "规则",
        "策略",
        "组件",
        "插件",
        "模块",
        "卡片",
        "弹窗",
    ];
    const TECH_ASCII_CUES: &[&str] = &[
        "app", "api", "agent", "skill", "model", "code", "cli", "gpu", "cpu", "python", "rust",
        "swift", "mac", "ios", "iphone", "xcode", "script", "log", "bug", "pr", "repo", "tool",
        "sdk", "llm", "asr", "ime", "coreml", "mlx", "clade", "chime",
    ];
    if left_context.chars().any(|c| {
        matches!(
            c,
            '她' | '女'
                | '妈'
                | '姐'
                | '妹'
                | '姑'
                | '娘'
                | '妻'
                | '婆'
                | '姨'
                | '嫂'
                | '妇'
                | '母'
                | '护'
                | '闺'
                | '它'
                | '猫'
                | '狗'
        )
    }) {
        return true;
    }
    // Technical / inanimate object antecedents (e.g. `模型`, `系统`, `输入法`, `agent`, `python3`,
    // `app`, `skill`) naturally take neuter `它`/`它们` — never let
    // `apply_unmarked_pronoun_symmetry` override the neural LM by demoting `它`/`它们` back below
    // `他`/`他们`!
    let has_human_masc = left_context.chars().any(|c| {
        matches!(
            c,
            '他' | '男'
                | '爸'
                | '父'
                | '哥'
                | '弟'
                | '爷'
                | '叔'
                | '伯'
                | '舅'
                | '兄'
                | '人'
                | '谁'
        )
    });
    if has_human_masc {
        return false;
    }
    if INANIMATE_CUES.iter().any(|w| left_context.contains(w)) {
        return true;
    }
    let lower = left_context.to_ascii_lowercase();
    TECH_ASCII_CUES.iter().any(|w| lower.contains(w))
}

pub(crate) fn has_explicit_feminine_antecedent(left_context: &str) -> bool {
    let last_fem = left_context.rfind(|c| {
        matches!(
            c,
            '她' | '女'
                | '妈'
                | '姐'
                | '妹'
                | '姑'
                | '娘'
                | '妻'
                | '婆'
                | '姨'
                | '嫂'
                | '妇'
                | '母'
        )
    });
    let last_masc = left_context.rfind(|c| {
        matches!(
            c,
            '他' | '男' | '爸' | '父' | '哥' | '弟' | '爷' | '叔' | '伯' | '舅' | '兄'
        )
    });
    match (last_fem, last_masc) {
        (Some(f), Some(m)) => f > m,
        (Some(_), None) => true,
        _ => left_context.contains("护士") || left_context.contains("闺蜜"),
    }
}

pub(crate) fn promote_or_synthesize_pronoun_twin(
    candidates: &mut Vec<Candidate>,
    full_bytes: usize,
    from_ch: char,
    to_ch: char,
    margin: f32,
) {
    let mut additions: Vec<Candidate> = Vec::new();
    for i in 0..candidates.len().min(6) {
        if candidates[i].consumed_bytes == full_bytes && candidates[i].text.contains(from_ch) {
            let twin_text: String = candidates[i]
                .text
                .chars()
                .map(|ch| if ch == from_ch { to_ch } else { ch })
                .collect();
            let target_score = candidates[i].score + margin;
            if let Some(existing) = candidates
                .iter_mut()
                .find(|c| c.consumed_bytes == full_bytes && c.text == twin_text)
            {
                if existing.score < target_score {
                    existing.score = target_score;
                }
            } else {
                additions.push(Candidate {
                    text: twin_text,
                    score: target_score,
                    kind: candidates[i].kind,
                    consumed_bytes: full_bytes,
                });
            }
        }
    }
    candidates.extend(additions);
    candidates.sort_by(|a, b| b.score.total_cmp(&a.score));
}

pub(crate) fn has_inherent_feminine_predicate(text: &str) -> bool {
    text.contains("妈妈")
        || text.contains("母亲")
        || text.contains("姐姐")
        || text.contains("妹妹")
        || text.contains("姑娘")
        || text.contains("妻子")
        || text.contains("老婆")
        || text.contains("阿姨")
        || text.contains("奶奶")
        || text.contains("外婆")
        || text.contains("女生")
        || text.contains("女孩")
        || text.contains("女士")
}

/// Ranks unmarked masculine `他` immediately ahead of its exact character-minimal-pair `她`/`它`
/// twin when `left_context` carries no feminine or neuter cue.
pub fn apply_unmarked_pronoun_symmetry(candidates: &mut Vec<Candidate>, full_bytes: usize) {
    let mut additions: Vec<Candidate> = Vec::new();
    for i in 0..candidates.len().min(6) {
        if candidates[i].consumed_bytes == full_bytes
            && candidates[i].text.contains('她')
            && !has_inherent_feminine_predicate(&candidates[i].text)
        {
            let masc_text: String = candidates[i]
                .text
                .chars()
                .map(|ch| if ch == '她' { '他' } else { ch })
                .collect();
            if !candidates
                .iter()
                .any(|c| c.consumed_bytes == full_bytes && c.text == masc_text)
            {
                additions.push(Candidate {
                    text: masc_text,
                    score: candidates[i].score + 0.15,
                    kind: candidates[i].kind,
                    consumed_bytes: full_bytes,
                });
            }
        }
    }
    candidates.extend(additions);

    let mut masc_scores: HashMap<String, f32> = HashMap::new();
    for c in candidates.iter() {
        if c.consumed_bytes == full_bytes && c.text.contains('他') {
            masc_scores
                .entry(c.text.clone())
                .and_modify(|s| *s = s.max(c.score))
                .or_insert(c.score);
        }
    }
    if masc_scores.is_empty() {
        return;
    }
    let mut changed = false;
    for c in candidates.iter_mut() {
        if c.consumed_bytes == full_bytes
            && (c.text.contains('她') || c.text.contains('它'))
            && !has_inherent_feminine_predicate(&c.text)
        {
            let is_neuter = c.text.contains('它');
            let masc_key: String = c
                .text
                .chars()
                .map(|ch| {
                    if matches!(ch, '她' | '它') {
                        '他'
                    } else {
                        ch
                    }
                })
                .collect();
            if let Some(&m_score) = masc_scores.get(&masc_key)
                && c.score - m_score <= 3.5
            {
                let margin = if is_neuter { 0.30 } else { 0.15 };
                if c.score >= m_score - margin {
                    c.score = m_score - margin;
                    changed = true;
                }
            }
        }
    }
    if changed {
        candidates.sort_by(|a, b| b.score.total_cmp(&a.score));
    }
}

pub(crate) fn starts_with_tech_acronym_plus_pinyin(sub: &str) -> bool {
    for acr in [
        "aws", "cpu", "gpu", "api", "ssh", "sql", "ios", "llm", "sdk", "ide", "pdf",
    ] {
        if let Some(rem) = sub.strip_prefix(acr)
            && !rem.is_empty()
            && chime_phonetics::can_segment_exact(rem)
        {
            return true;
        }
    }
    false
}

pub(crate) fn select_neural_checkpoints(total_bytes: usize) -> SmallVec<[usize; 3]> {
    let mut out = SmallVec::new();
    if total_bytes >= 36 {
        out.push(total_bytes / 3);
        out.push((total_bytes * 2) / 3);
    } else if total_bytes >= 26 {
        out.push((total_bytes * 2) / 5);
        out.push((total_bytes * 4) / 5);
    } else if total_bytes >= 18 {
        out.push(total_bytes / 2);
    }
    out
}

/// Prosodic clitic cohesion (`韵律附着内聚度`) for productive Mandarin `[Stem + Closed-Class
/// Clitic]` constructions that word-based corpora split into separate tokens (`Verb +
/// 了/着/过/得/起来/出来`, `Pronoun + Copula/Modal`, `Numeral/Dem + Classifier`). Defined strictly
/// over closed grammatical classes so every open-domain verb/adjective generalizes without lexical
/// hardcoding.
pub(crate) fn prosodic_clitic_cohesion(
    prev_word: &str,
    next_word: &str,
    prev_kind: MatchKind,
    next_kind: MatchKind,
) -> f32 {
    if prev_word.is_empty()
        || prev_kind != MatchKind::Exact
        || next_kind != MatchKind::Exact
        || is_non_nominal_functor(prev_word)
    {
        return 0.0;
    }
    let prev_len = prev_word.chars().count();
    // 1. Monosyllabic/disyllabic predicate + closed-class aspect / complement / modal clitic
    // (`得` complementizer primarily attaches to monosyllabic predicates `做得/跑得/写得`, while
    // `的` attaches freely to both 1- and 2-char modifiers `好的/使用的`)!
    if next_word == "得"
        && prev_len == 1
        && !matches!(prev_word, "是" | "的" | "地" | "不" | "没" | "很" | "最")
    {
        return 0.36;
    }
    if (1..=2).contains(&prev_len)
        && !matches!(
            prev_word,
            "是" | "我是" | "你是" | "他是" | "她是" | "它是" | "这是" | "那是" | "的" | "地"
        )
        && matches!(
            next_word,
            "的" | "了"
                | "着"
                | "过"
                | "吧"
                | "吗"
                | "呢"
                | "起来"
                | "出来"
                | "下来"
                | "过来"
                | "回来"
                | "下去"
                | "过去"
                | "回去"
                | "不到"
                | "不了"
                | "不起"
                | "不住"
                | "不懂"
                | "不开"
                | "不完"
                | "不着"
                | "一下"
        )
    {
        return if prev_len == 1 { 0.42 } else { 0.24 };
    }
    // 2. Closed-class pronoun + modal / directional / copula verb (`我想`, `我去`, `他有`, `你在`)
    if matches!(
        prev_word,
        "我" | "你" | "他" | "她" | "它" | "我们" | "你们" | "他们"
    ) && matches!(
        next_word,
        "是" | "有" | "在" | "想" | "要" | "会" | "能" | "去" | "来" | "看" | "说" | "做"
    ) {
        return 0.36;
    }
    // 3. Numeral / demonstrative + classifier (`三碗`, `两块`, `这把`, `这朵`, `哪位`)
    if prev_len == 1 {
        let mut next_chars = next_word.chars();
        if let (Some(c1), Some(c2), None) = (
            prev_word.chars().next(),
            next_chars.next(),
            next_chars.next(),
        ) && is_numeral_or_dem_classifier_chars(c1, c2)
        {
            return 0.38;
        }
    }
    0.0
}

pub(crate) fn syntactic_transition_penalty(
    prev_content_word: &str,
    prev_word: &str,
    next_word: &str,
    next_kind: MatchKind,
    is_utterance_end: bool,
    total_bytes: usize,
) -> f32 {
    let mut pen = 0.0_f32;
    if is_numeral_or_dem_classifier(prev_word)
        && is_non_nominal_functor(next_word)
        // Demonstrative / anaphoric classifier NPs (`这个`, `那个`, `几个`, `每个`, `两个`, `三个`)
        // freely take predicate adverbs (`都`, `也`, `就`, `才`, `还`, `又`, `再`, `很`, `太`, `最`,
        // `更`, `挺`, `没`, `不`), prepositions (`把`, `被`, `给`, `让`, `对`), and coordinators
        // (`和`, `与`), e.g. `这几个都放在一起`, `两个都不行`, `这个很好用`.
        && !matches!(
            next_word,
            "都" | "也"
                | "就"
                | "才"
                | "还"
                | "又"
                | "再"
                | "很"
                | "太"
                | "最"
                | "更"
                | "挺"
                | "没"
                | "不"
                | "把"
                | "被"
                | "给"
                | "让"
                | "对"
                | "和"
                | "与"
        )
    {
        pen -= 3.20;
    }
    // Productive Mandarin `A不A` (`忙不忙`, `累不累`, `好不好`) and `X一X` (`看一看`, `试一试`)
    // morphosyntactic reduplication frames!
    if next_kind == MatchKind::Exact
        && next_word.chars().count() == 1
        && prev_content_word == next_word
    {
        if prev_word == "不" {
            pen += 1.65;
        } else if prev_word == "一" {
            pen += 1.35;
        }
    }
    // Copula `是` cannot take perfective aspect clitic `了` (`*我是了一下` vs `我试了一下`)!
    if matches!(
        prev_word,
        "是" | "我是" | "你是" | "他是" | "她是" | "它是" | "这是" | "那是"
    ) && next_word == "了"
    {
        pen -= 2.60;
    }
    // Degree adverbs (`很/太/最/非常/...`) select gradable predicates, never pronoun+copula
    // (`*很他是` vs `很踏实`)!
    if matches!(
        prev_word,
        "很" | "太" | "最" | "更" | "挺" | "真" | "非常" | "特别" | "十分" | "相当"
    ) && matches!(
        next_word,
        "我是" | "你是" | "他是" | "她是" | "它是" | "是谁"
    ) {
        pen -= 3.00;
    }
    // Degree complementizer `得` takes verbal/adjectival predicates, never postpositional locative
    // nominals (`*使用得过程中` vs `使用的过程中`)!
    if prev_word == "得" && next_word.chars().count() >= 2 && next_word.ends_with('中') {
        pen -= 1.80;
    }
    if is_utterance_end && total_bytes >= 6 && is_dangling_final_functor(next_word) {
        pen -= 1.50;
    }
    pen
}

pub(crate) fn format_corrected_english_surface(typed_raw: &str, canonical_surface: &str) -> String {
    let lower = canonical_surface.to_ascii_lowercase();
    if canonical_surface != lower {
        return canonical_surface.to_string();
    }
    if typed_raw
        .as_bytes()
        .first()
        .is_some_and(u8::is_ascii_uppercase)
        && !typed_raw[1..].bytes().any(|b| b.is_ascii_uppercase())
    {
        let mut chars = canonical_surface.chars();
        if let Some(first) = chars.next() {
            let mut out = String::with_capacity(canonical_surface.len());
            out.push(first.to_ascii_uppercase());
            out.push_str(chars.as_str());
            return out;
        }
    }
    canonical_surface.to_string()
}

pub(crate) fn is_transparent_particle(word: &str) -> bool {
    matches!(
        word,
        "的" | "地"
            | "了"
            | "着"
            | "过"
            | "在"
            | "是"
            | "很"
            | "太"
            | "更"
            | "最"
            | "被"
            | "把"
            | "对"
    )
}

/// Probes `lexicon` for 2-character compounds spanning the boundary between the trailing CJK
/// character of `left_context` and the leading syllable `cur_syl` (e.g., `玉` + `gui` -> `玉桂`,
/// `苹` + `guo` -> `苹果`). Returns a mild additive cohesion bonus keyed by the second character.
pub(crate) fn cross_boundary_compound_chars(
    left_context: &str,
    cur_syl: SyllableId,
    lexicon: &Lexicon,
) -> HashMap<String, f32> {
    let mut bonuses = HashMap::new();
    let Some(prev_ch) = left_context.trim_end().chars().last() else {
        return bonuses;
    };
    if !('\u{4E00}'..='\u{9FA5}').contains(&prev_ch) {
        return bonuses;
    }
    let prev_str = prev_ch.to_string();
    let empty_overrides: HashMap<&str, &str> = HashMap::new();
    let Some(prev_py) = annotate_chinese_word(&prev_str, &empty_overrides) else {
        return bonuses;
    };
    let Some(prev_syl) = lookup_syllable(&prev_py) else {
        return bonuses;
    };
    for entry in lexicon.lookup_exact(&[prev_syl, cur_syl]) {
        let mut chars = entry.surface.chars();
        if chars.next() == Some(prev_ch)
            && let Some(second_ch) = chars.next()
            && chars.next().is_none()
        {
            let bonus = 1.60 + (entry.log_prob + 6.5).clamp(0.0, 2.0) * 0.40;
            let key = second_ch.to_string();
            let slot = bonuses.entry(key).or_insert(0.0_f32);
            *slot = slot.max(bonus);
        }
    }
    bonuses
}

pub(crate) fn extract_context_anchors(left_context: &str) -> (String, String) {
    let trimmed = left_context.trim_end_matches(|c: char| {
        c.is_whitespace() || matches!(c, '，' | '。' | '！' | '？' | '：' | ',' | '.')
    });
    if trimmed.is_empty() {
        return (String::new(), String::new());
    }
    if let Some(last_ascii) = trimmed
        .rsplit(|c: char| !c.is_ascii_alphanumeric())
        .next()
        .filter(|s| !s.is_empty())
    {
        return (String::new(), last_ascii.to_string());
    }

    let chars: Vec<char> = trimmed.chars().collect();
    let n = chars.len();
    let last_ch = chars[n - 1].to_string();
    if is_transparent_particle(&last_ch) && n >= 3 {
        let prev_content: String = chars[n - 3..n - 1].iter().collect();
        return (prev_content, last_ch);
    }
    let last_two: String = chars[n.saturating_sub(2)..].iter().collect();
    let prev_two: String = if n >= 4 {
        chars[n - 4..n - 2].iter().collect()
    } else {
        String::new()
    };
    (prev_two, last_two)
}

/// Applies the 60ms Anti-Jitter Freeze Window when an asynchronous Stage-2 rerank arrives.
#[must_use]
/// Anti-jitter WYSIWYG guard (`PM-24`): once the visible first page (`slots 1..=5`) has been on
/// screen longer than `freeze_after_ms`, freeze ALL visible first-page slots in place so late
/// async neural rerankers NEVER swap slot #1, #2, #3, #4, or #5 underneath the user's finger or
/// mouse click! Only off-page candidates (`index >= 5`) may be reordered.
pub fn apply_anti_jitter_freeze_window(
    displayed: &[Candidate],
    reranked: Vec<Candidate>,
    elapsed_ms: u64,
    freeze_after_ms: u64,
) -> Vec<Candidate> {
    if elapsed_ms <= freeze_after_ms || displayed.is_empty() || reranked.is_empty() {
        return reranked;
    }
    let freeze_count = displayed.len().min(5);
    let frozen_prefix = &displayed[..freeze_count];

    let mut stabilized = Vec::with_capacity(reranked.len().max(freeze_count));
    stabilized.extend_from_slice(frozen_prefix);
    for cand in reranked {
        if !frozen_prefix.iter().any(|f| f.text == cand.text) {
            stabilized.push(cand);
        }
    }
    stabilized
}
