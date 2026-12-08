//! TF32 and the voice engine (WS-TF32): the voice engine computes in `f16` on a GPU (the audio
//! tower, the text decoder and their adapters all take `audio_tower::activation_dtype`), so it
//! never asks for TF32 and its products are not the ones that TF32 changes: a process that hosts
//! the voice engine next to the rewrite model and the edit tagger runs the voice engine exactly as
//! a process without them. The tests of the kit (`tests/tf32_policy.rs`) show that no `f16`
//! product changes by a bit when an f32 engine asks, and that no engine but the two f32 ones calls
//! the policy; this one pins the dtype of the table of the policy to what the voice engine does,
//! so that a change of the activations of the tower or of the decoder fails here and sends its
//! author to `chime_candle::tf32`.

use chime_candle::{
    device::DType,
    tf32::{self, Engine},
};

use super::{super::audio_tower::activation_dtype, fixtures::devices};

#[test]
fn the_voice_engine_computes_in_the_dtype_of_the_tf32_table() {
    for device in devices() {
        let dtype = activation_dtype(&device);
        if device.is_cpu() {
            // candle's CPU matmul has no half-precision kernel; a CPU has no accelerators
            assert_eq!(dtype, DType::F32);
        } else {
            assert_eq!(
                dtype,
                Engine::Voice.gpu_activations(),
                "the activations of the voice engine on a GPU changed: update \
                 `tf32::Engine::gpu_activations` and `tf32::F32_ENGINES` (an f32 engine asks for \
                 TF32 on the accelerators, an f16 one never does)"
            );
        }
    }
    assert_eq!(Engine::Voice.gpu_activations(), DType::F16);
    assert!(!tf32::F32_ENGINES.contains(&Engine::Voice));
}
