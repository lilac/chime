//! Gate K.1: the `snlm_rows` goldens (11 tensors, 10 outputs): the self-normalizing candidate-row
//! head `f32(f16(h . E[ids])) - snlm_log_z` and the exact full-vocabulary log-probabilities of the
//! same (h, id) pairs, from the 8-bit tied embedding of `models/base/neural`, on CPU and Metal.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::many_single_char_names,
    clippy::too_many_lines,
    clippy::similar_names
)]

mod common;

use chime_candle::{
    device::{DType, Device, Tensor},
    embedding::Embedding,
    loader::load_raw_tensors,
    quant::QuantSpec,
};
use common::{BUILDS, Verdicts, devices, golden, host, model_path, to_device};

#[test]
fn snlm_rows_within_candle_tolerance_on_cpu_and_metal() {
    let (Some(model), true) = (
        model_path("base/neural"),
        std::env::var_os("CHIME_GOLDEN_DIR").is_some(),
    ) else {
        eprintln!("SKIP: golden or model fixtures are missing");
        return;
    };
    for device in devices() {
        let mut raw = load_raw_tensors(&model.join("model.safetensors"), &device).expect("model");
        let embed = Embedding::load(&mut raw, "model.embed_tokens", Some(QuantSpec::new(8, 64)))
            .expect("embed");
        for (label, build) in BUILDS {
            let Some(gold) = golden(build) else { return };
            let g = gold.group("snlm_rows").expect("snlm_rows");
            let log_z = g.meta["snlm_log_z"].as_f64().expect("snlm_log_z") as f32;
            let h: Tensor = to_device(g.tensor("h").expect("h"), DType::F16, &device);
            let rows = h.dim(0).expect("rows");
            // the exact head: one full-vocabulary projection and F32 log-softmax of all six rows
            let lp = host(&embed.log_probs(&h).expect("log_probs"));
            let vocab = embed.vocab_size();
            let mut v = Verdicts::default();
            let sets = g.meta["sets"].as_object().expect("sets");
            for (name, set) in sets {
                let ids: Vec<u32> = set["ids"]
                    .as_array()
                    .expect("ids")
                    .iter()
                    .map(|i| u32::try_from(i.as_u64().expect("id")).expect("u32"))
                    .collect();
                // SNLM: only the candidate rows are read and multiplied, then minus C in f32
                let dots = host(&embed.rows_dot(&h, &ids).expect("rows_dot"));
                let scores: Vec<f32> = dots.iter().map(|d| d - log_z).collect();
                v.judge(
                    &gold,
                    "snlm_rows",
                    &format!("{name}.scores"),
                    g.tensor(&format!("{name}.scores")).expect("scores"),
                    &scores,
                    &device,
                );
                let exact: Vec<f32> = (0..rows)
                    .flat_map(|r| ids.iter().map(move |&i| (r, i as usize)))
                    .map(|(r, i)| lp[r * vocab + i])
                    .collect();
                v.judge(
                    &gold,
                    "snlm_rows",
                    &format!("{name}.exact_lp"),
                    g.tensor(&format!("{name}.exact_lp")).expect("exact"),
                    &exact,
                    &device,
                );
            }
            v.finish(&gold, "snlm_rows", label, &device, 10);
            let _: &Device = &device;
        }
    }
}
