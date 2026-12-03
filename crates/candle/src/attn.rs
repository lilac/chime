//! Scaled dot-product attention (ownership: WS-K). Empty in the landing skeleton.
//!
//! Planned contents: `sdpa` with `Mask::{None, Causal, Additive}` for grouped-query attention
//! (16 query : 8 KV heads, head dim 128), and the ragged / shared-prefix variant. The mask must be
//! honoured when the query length is 1; a test pins that.
