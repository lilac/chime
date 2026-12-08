//! Zero-MLX native Apple Metal 3.1 AOT inference runtime for Chime (`clade:RFC-66`).
//!
//! Isolates the minimal `objc2-metal` `unsafe` FFI boundary in one crate so all higher-level
//! Chime crates remain `#![forbid(unsafe_code)]`.

pub mod asr;
pub mod bpe;
pub mod buffer;
pub mod context;
pub mod error;
pub mod heads;
pub mod loader;
pub mod lora;
pub mod model;
pub mod qwen3;

pub use half::f16;

pub use crate::{
    asr::{
        AsrAudioConfig, AsrQuantConfig, AsrTextConfig, AsrVoiceConfig, MetalAsrAudioCache,
        MetalQwen3Asr, asr_feat_out_len,
    },
    bpe::{ByteLevelBpe, build_gpt2_byte_encoder},
    buffer::{ARENA_ALIGN, BufferView, MetalBuffer, ScratchArena, StorageMode},
    context::{CommandBatch, ComputePipeline, MetalContext},
    error::{MetalError, Result},
    heads::{MetalEagleHead, MetalLoraRouterHead, MetalSmartPunctHead},
    loader::{
        LoadedBi12lWeights, LoadedQwen3Weights, MetalModelConfig, MetalQuantConfig,
        MetalQwen3Layer, QuantLinear, load_optional_tensors_f32, load_qwen3_weights,
        load_tensor_f32,
    },
    lora::{MetalLoraAdapter, MetalLoraLayer, MetalLoraPair},
    model::{MetalBeamKv, MetalBi12lModel},
    qwen3::{MetalBidirQwen3, MetalCausalQwen3},
};
