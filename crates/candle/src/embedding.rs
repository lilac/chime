//! Tied, optionally quantized embedding (ownership: WS-K). Empty in the landing skeleton.
//!
//! Planned contents: `Embedding::{load, lookup_ids, lookup_batch, project_logits, to_tied_linear}`
//! plus `rows_dot`, the self-normalizing head that dequantizes and multiplies only the candidate
//! rows (`h . E[ids]^T`).
