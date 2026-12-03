//! eagle, smart_punct, ghost_e2e.

use anyhow::{Result, anyhow};
use chime_neural::{SMART_PUNCT_LABELS, mlx_backend::oracle};
use mlx_rs::{Array, Dtype, ops::indexing::TryIndexOp};
use serde_json::{Value, json};

use crate::{models::Models, util::*};

const MIN_FIRST_PROB: f32 = 0.12;
const MIN_STEP_PROB: f32 = 0.20;
const MIN_AVG_PROB: f32 = 0.18;
const MAX_EXTRA_STEPS: usize = 3;
const MAX_CHARS: usize = 10;

pub struct ChainStep {
    pub h_new: Array,
    pub tid: u32,
    pub prob: f32,
    pub low_prob: bool,
    pub repeat: bool,
    pub bad_piece: bool,
    pub too_long: bool,
    pub kv_offset_after: i32,
}

pub struct Chain {
    pub first_tid: u32,
    pub first_prob: f32,
    pub steps: Vec<ChainStep>,
    pub phrase: Option<String>,
}

/// `EagleGhostHead::draft_phrase` (mlx_backend.rs:2150) re-run step by step with a trace, built
/// only from the product's public pieces (`lm_head_top1`, `embed_sequence`,
/// `EagleDraftHead::step_draft`).  `force` bypasses every gate and runs exactly MAX_EXTRA_STEPS
/// steps (teacher-forced on the argmax chain), like the Python oracle.
pub fn eagle_chain(m: &Models, prompt_ids: &[u32], h_seq: &Array, force: bool) -> Result<Chain> {
    let head = m.eagle.oracle_head();
    let seq_len = h_seq.shape()[1];
    let h_last = h_seq.try_index((.., (seq_len - 1)..seq_len, ..)).x()?;
    let (first_tid, p0) = m.base.lm_head_top1(&h_last).x()?;
    let mut chain = Chain {
        first_tid,
        first_prob: p0,
        steps: Vec::new(),
        phrase: None,
    };
    if !force {
        if p0 < MIN_FIRST_PROB {
            return Ok(chain);
        }
        let ok = m
            .vocab_tokens
            .get(first_tid as usize)
            .is_some_and(|p| oracle::is_clean_ghost_piece(p));
        if !ok {
            return Ok(chain);
        }
    }
    let mut drafted = vec![first_tid];
    let mut out = m
        .vocab_tokens
        .get(first_tid as usize)
        .cloned()
        .unwrap_or_default();
    let mut prob_sum = p0;
    let mut kv = head.new_kv_state();
    let mut init: Vec<u32> = prompt_ids[1..].to_vec();
    init.push(first_tid);
    let mut pending_h = h_seq.clone();
    let mut pending_emb = m.base.embed_sequence(&init).x()?;
    for _ in 0..MAX_EXTRA_STEPS {
        if !force && out.chars().count() >= MAX_CHARS {
            break;
        }
        let h_new = head.step_draft(&pending_h, &pending_emb, &mut kv).x()?;
        let (nxt, p_step) = m.base.lm_head_top1(&h_new).x()?;
        let piece = m.vocab_tokens.get(nxt as usize);
        let low_prob = p_step < MIN_STEP_PROB;
        let repeat = drafted.contains(&nxt);
        let bad_piece = piece.is_none_or(|p| !oracle::is_clean_ghost_piece(p));
        let too_long = piece.is_some_and(|p| out.chars().count() + p.chars().count() > MAX_CHARS);
        chain.steps.push(ChainStep {
            h_new: h_new.clone(),
            tid: nxt,
            prob: p_step,
            low_prob,
            repeat,
            bad_piece,
            too_long,
            kv_offset_after: kv.offset(),
        });
        if !force && (low_prob || repeat || piece.is_none() || bad_piece || too_long) {
            break;
        }
        out.push_str(piece.map_or("", String::as_str));
        drafted.push(nxt);
        prob_sum += p_step;
        pending_h = h_new;
        pending_emb = m.base.embed_sequence(&[nxt]).x()?;
    }
    let avg = prob_sum / f32::from(u16::try_from(drafted.len()).unwrap_or(1));
    if out.chars().count() >= 2 && avg >= MIN_AVG_PROB {
        chain.phrase = Some(out);
    }
    Ok(chain)
}

fn chain_json(c: &Chain) -> Value {
    json!({
        "first": {"tid": c.first_tid, "prob": fl(c.first_prob)},
        "steps": c.steps.iter().enumerate().map(|(i, s)| json!({
            "step": i, "lm_head_top1_id": s.tid, "lm_head_top1_prob": fl(s.prob),
            "kv_offset_after_step": s.kv_offset_after,
            "gates": {"low_prob": s.low_prob, "repeat": s.repeat, "bad_piece": s.bad_piece, "too_long": s.too_long},
        })).collect::<Vec<_>>(),
        "phrase": c.phrase,
    })
}

pub fn eagle(m: &Models, g: &Golden) -> Result<GroupOut> {
    let meta = g.json("eagle")?;
    let gt = g.tensors("eagle")?;
    let mut out = GroupOut::new("eagle");
    let head = m.eagle.oracle_head();
    let d = m.d();
    let mut cases = Vec::new();
    for c in get(&meta, "cases")?
        .as_array()
        .ok_or_else(|| anyhow!("cases"))?
    {
        let pre = get(c, "id")?.as_str().unwrap_or_default().to_string();
        let prompt_ids = as_u32s(get(c, "prompt_ids")?)?;
        // tokenizer check: the real CompactVocab::encode of the context text must give the golden's
        // prompt ids
        let text = get(c, "text")?.as_str().unwrap_or_default();
        let tail: String = text
            .chars()
            .rev()
            .take(40)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        let prompt_ids_equal = m.reranker.oracle_encode(&tail, true) == prompt_ids;
        let h_seq_g = &gt[&format!("{pre}.h_seq")];
        let l = h_seq_g.shape()[0];
        let h_seq = h_seq_g
            .as_dtype(Dtype::Float16)
            .x()?
            .reshape(&[1, l, d])
            .x()?;
        let emb_init = gt[&format!("{pre}.emb_init")]
            .as_dtype(Dtype::Float16)
            .x()?
            .reshape(&[1, l, d])
            .x()?;
        let emb_f16 = |name: &str| -> Result<Array> {
            gt[name]
                .as_dtype(Dtype::Float16)
                .x()?
                .reshape(&[1, 1, d])
                .x()
        };
        // ---- golden-fed chain: golden h_seq / embeddings, real draft head + real KV state
        let mut kv = head.new_kv_state();
        let mut hs: Vec<Array> = Vec::new();
        let h0 = head.step_draft(&h_seq, &emb_init, &mut kv).x()?;
        out.put_as(&format!("{pre}.step0.h_new"), &h0, &[d])?;
        let mut offs = vec![kv.offset()];
        let e1 = emb_f16(&format!("{pre}.step1.emb_in"))?;
        let h1 = head.step_draft(&h0, &e1, &mut kv).x()?;
        out.put_as(&format!("{pre}.step1.h_new"), &h1, &[d])?;
        offs.push(kv.offset());
        let e2 = emb_f16(&format!("{pre}.step2.emb_in"))?;
        let h2 = head.step_draft(&h1, &e2, &mut kv).x()?;
        out.put_as(&format!("{pre}.step2.h_new"), &h2, &[d])?;
        offs.push(kv.offset());
        hs.extend([h0, h1, h2]);
        anyhow::ensure!(kv.offset() == l + 2, "kv offset after 3 steps");
        kv.truncate(l + 1);
        anyhow::ensure!(kv.offset() == l + 1, "kv offset after truncate");
        let emb_alt = emb_f16(&format!("{pre}.trunc.emb_alt"))?;
        let h2_alt = head.step_draft(&hs[1], &emb_alt, &mut kv).x()?;
        out.put_as(&format!("{pre}.trunc.step2_alt_h_new"), &h2_alt, &[d])?;
        let mut step_json = Vec::new();
        for (i, h) in hs.iter().enumerate() {
            let (tid, p) = m.base.lm_head_top1(h).x()?;
            step_json.push(
                json!({"step": i, "lm_head_top1_id": tid, "lm_head_top1_prob": fl(p),
                                  "kv_offset_after_step": offs[i]}),
            );
        }
        let h_last = h_seq.try_index((.., (l - 1)..l, ..)).x()?;
        let (ftid, fp) = m.base.lm_head_top1(&h_last).x()?;
        // gated phrase through the REAL draft_phrase with the golden backbone hidden
        let gated_real = m
            .eagle
            .draft_phrase(&m.base, &prompt_ids, &h_seq, &m.vocab_tokens)
            .x()?;
        // forced chain driven by the real argmax tokens (what the Python `forced_phrase` is)
        let forced = eagle_chain(m, &prompt_ids, &h_seq, true)?;
        // ---- end-to-end: real backbone hidden instead of the golden one
        let h_seq_real = m.base.forward_hidden_sequence(&prompt_ids).x()?;
        out.put_as(&format!("{pre}.e2e.h_seq"), &h_seq_real, &[l, d])?;
        let e2e_forced = eagle_chain(m, &prompt_ids, &h_seq_real, true)?;
        for (i, s) in e2e_forced.steps.iter().enumerate() {
            out.put_as(&format!("{pre}.e2e.step{i}.h_new"), &s.h_new, &[d])?;
        }
        let e2e_gated = m
            .eagle
            .draft_phrase(&m.base, &prompt_ids, &h_seq_real, &m.vocab_tokens)
            .x()?;
        let e2e_trace = eagle_chain(m, &prompt_ids, &h_seq_real, false)?;
        cases.push(json!({
            "id": pre,
            "prompt_ids_equal_golden": prompt_ids_equal,
            "golden_fed": {
                "first": {"tid": ftid, "prob": fl(fp)},
                "steps": step_json,
                "gated_phrase": gated_real,
                "forced_chain": chain_json(&forced),
                "forced_phrase": forced.phrase,
            },
            "e2e": {
                "forced_chain": chain_json(&e2e_forced),
                "gated_phrase": e2e_gated,
                "gated_trace_phrase": e2e_trace.phrase,
            },
        }));
    }
    out.set("cases", Value::Array(cases));
    Ok(out)
}

pub fn smart_punct(m: &Models, g: &Golden) -> Result<GroupOut> {
    let meta = g.json("smart_punct")?;
    let gt = g.tensors("smart_punct")?;
    let mut out = GroupOut::new("smart_punct");
    let h_in = gt["h"].as_dtype(Dtype::Float16).x()?;
    let n = get(&meta, "cases")?
        .as_array()
        .ok_or_else(|| anyhow!("cases"))?
        .len();
    let d = m.d();
    let mut logits_all: Vec<f32> = Vec::new();
    let mut cases = Vec::new();
    for i in 0..n {
        let ii = i32::try_from(i)?;
        let h_i = h_in
            .try_index((ii..(ii + 1), ..))
            .x()?
            .reshape(&[1, 1, d])
            .x()?;
        let (logits, _cs) = m.punct.oracle_logits(&h_i).x()?;
        let (cls, prob, cs_prob) = m.punct.predict_with_codeswitch(&h_i).x()?;
        let (tid, tp) = m.base.lm_head_top1(&h_i).x()?;
        // class/prob of the real function must follow from the same logits (cheap self-check)
        let best =
            logits
                .iter()
                .enumerate()
                .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (j, &v)| {
                    if v > bv { (j, v) } else { (bi, bv) }
                });
        logits_all.extend_from_slice(&logits);
        cases.push(json!({
            "id": i, "class": cls, "label": SMART_PUNCT_LABELS[cls], "prob": fl(prob),
            "codeswitch_prob": cs_prob.map(fl),
            "lm_head_top1": [tid, fl(tp)],
            "class_from_logits_equals_real": best.0 == cls,
        }));
    }
    out.put_f32("logits", vec![n, 7], logits_all);
    out.set("cases", Value::Array(cases));
    Ok(out)
}

pub fn ghost_e2e(m: &Models, g: &Golden) -> Result<GroupOut> {
    let meta = g.json("ghost_e2e")?;
    let mut out = GroupOut::new("ghost_e2e");
    // the product object (`Models::reranker`: its own copy of the model + the product's warm-up,
    // like the app)
    let reranker = &m.reranker;
    let mut cases = Vec::new();
    for c in get(&meta, "cases")?
        .as_array()
        .ok_or_else(|| anyhow!("cases"))?
    {
        let text = get(c, "left_context")?
            .as_str()
            .unwrap_or_default()
            .to_string();
        let ghost = reranker.predict_post_commit_ghost(&text, true, true);
        let mut item = json!({"left_context": text, "ghost": ghost});
        // trace of the same pipeline (mlx_backend/lib.rs:300) from public pieces
        let trimmed = text.trim_end();
        let cjk = trimmed
            .chars()
            .next_back()
            .is_some_and(|ch| ('\u{4e00}'..='\u{9fff}').contains(&ch));
        let clause_len = trimmed
            .rsplit(['，', '。', '？', '！', '；', '：', '\n', ',', '.', '?', '!'])
            .next()
            .unwrap_or(trimmed)
            .chars()
            .count();
        if cjk && clause_len >= 3 {
            let tail: String = trimmed
                .chars()
                .rev()
                .take(40)
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
                .collect();
            let prompt_ids = m.vocab.encode(&tail, true);
            if prompt_ids.len() >= 2 {
                let h_seq = m.base.forward_hidden_sequence(&prompt_ids).x()?;
                let sl = h_seq.shape()[1];
                let h_last = h_seq.try_index((.., (sl - 1)..sl, ..)).x()?;
                let (cls, prob) = m.punct.predict(&h_last).x()?;
                let tr = eagle_chain(m, &prompt_ids, &h_seq, false)?;
                let phrase_real = m
                    .eagle
                    .draft_phrase(&m.base, &prompt_ids, &h_seq, &m.vocab_tokens)
                    .x()?;
                let mut margins: Vec<f32> = [0.75_f32, 0.72, 0.84, 0.80, 0.78]
                    .iter()
                    .map(|t| (prob - t).abs())
                    .collect();
                margins.push((tr.first_prob - 0.12).abs());
                margins.extend(tr.steps.iter().map(|s| (s.prob - 0.20).abs()));
                let min_margin = margins.iter().copied().fold(f32::INFINITY, f32::min);
                item["prompt_ids"] = json!(prompt_ids);
                item["clause_len"] = json!(clause_len);
                item["punct_class"] = json!(cls);
                item["punct_label"] = json!(SMART_PUNCT_LABELS[cls]);
                item["punct_prob"] = fl(prob);
                item["eagle_phrase"] = json!(phrase_real);
                item["eagle_phrase_from_trace"] = json!(tr.phrase);
                item["eagle_first"] = json!([tr.first_tid, fl(tr.first_prob)]);
                item["eagle_steps"] = Value::Array(
                    tr.steps
                        .iter()
                        .map(|s| json!([s.tid, fl(s.prob)]))
                        .collect(),
                );
                item["min_gate_margin"] = fl(min_margin);
            }
        }
        cases.push(item);
    }
    out.set("cases", Value::Array(cases));
    Ok(out)
}
