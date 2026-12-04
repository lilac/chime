//! Candle implementation of the neural backend seam: `impl NeuralBackend for CandleBackend`.
//!
//! Ownership: WS-N for this file and `lm`, `loader`, `prefix`, `prefix_plan`, `beam`, `lora` and
//! `tests`; WS-E for `heads` and `judge`. The seam landing ships a compiling skeleton whose
//! `load_*` entry points return a descriptive error, so that `--features candle` builds, and
//! `chime bench --backend candle` fails loudly instead of silently falling back to another engine,
//! from day one. Replace the bodies; do not change the trait signatures (`crate::backend`) without
//! a seam-owner review.
//!
//! Every file below is declared here so that no workstream edits a file it does not own: the
//! placeholder types live in the file of the workstream that will replace them.

mod beam;
mod heads;
mod judge;
mod lm;
mod loader;
mod lora;
mod prefix;
mod prefix_plan;
#[cfg(test)]
mod tests;

use chime_candle::CandleBackend;

use crate::NeuralBackend;

impl NeuralBackend for CandleBackend {
    type Lm = lm::CandleLm;
    type SmartPunct = heads::CandleSmartPunct;
    type Eagle = heads::CandleEagle;
    type Judge = judge::CandleJudge;
}
