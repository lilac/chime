//! The kit's types cross threads: the engines run models on a worker thread, hand beam handles to
//! the seam and share loaded weights between requests. A `Send + Sync` regression (an `Rc`, a
//! `RefCell`, a raw pointer in a public type) is a compile error here instead of a surprise in an
//! engine crate.

use chime_candle::{
    CandleBackend,
    attn::{RaggedPlan, RowKeys},
    block::{BlockConfig, Qwen3Block},
    conv::Conv2dNhwc,
    embedding::Embedding,
    kv::{BeamKvHandle, CachedStep, KvArena, RaggedStep},
    loader::{RawTensors, TensorInfo},
    lora::{BlockLoras, LoraAdapterLayer, LoraOverlay, LoraStack},
    quant::{AffineQTensor, Linear, QuantSpec},
    rope::{RopeTables, RowPositions},
};

const fn send_sync<T: Send + Sync>() {}

#[test]
fn the_public_types_are_send_and_sync() {
    send_sync::<CandleBackend>();
    send_sync::<RawTensors>();
    send_sync::<TensorInfo>();
    send_sync::<AffineQTensor>();
    send_sync::<QuantSpec>();
    send_sync::<Linear>();
    send_sync::<Embedding>();
    send_sync::<RopeTables>();
    send_sync::<RowPositions>();
    send_sync::<RowKeys>();
    send_sync::<RaggedPlan>();
    send_sync::<KvArena>();
    send_sync::<BeamKvHandle>();
    send_sync::<CachedStep>();
    send_sync::<RaggedStep>();
    send_sync::<LoraOverlay>();
    send_sync::<LoraStack>();
    send_sync::<LoraAdapterLayer>();
    send_sync::<BlockLoras>();
    send_sync::<BlockConfig>();
    send_sync::<Qwen3Block>();
    send_sync::<Conv2dNhwc>();
}
