//! Fused operators (ownership: WS-O).
//!
//! One file per fused op. Each is reached through a function with the signature of the composed
//! kit code it replaces and **falls back to it**, so correctness never depends on a kernel; the
//! kernels themselves live in the candle fork (`candle_nn::affine::AffineQTensor::matmul_t_fused`
//! and the Metal kernels behind it) and these files decide when to use them and what to do
//! otherwise.
//!
//! | op | replaces | fused work |
//! |---|---|---|
//! | [`rms_norm_linear`] | `norm::rms_norm` + `Linear::forward` | input norm + fused QKV projection |
//! | [`rms_norm_gate_up_swiglu`] | `norm::rms_norm` + `Linear::forward` + `block::silu_mul` | post-attention norm + fused gate/up projection + `silu(gate) * up` |
//! | [`linear_residual`] | `Linear::forward` + residual `add` | `o_proj` / `down_proj` + the residual connection |
//! | [`linear_gelu`] | `Linear::forward` + `conv::gelu` | the first projection of a GELU feed-forward (audio tower): bias + exact GELU |
//! | [`qk_rope_append`] | q / k norm, rotation, KV append (six dispatches) | one dispatch (reached through [`crate::attn::LayerAttend`]) |
//! | [`ragged_sdpa`] | `attn::sdpa_ragged` over the arena with a dense mask | one ragged decode attention kernel |
//! | [`fused_attention`] | the two ops above | the whole attention of a beam step, and of the decode step of a single sequence (one row of one token), in one dispatch |
//!
//! The residual epilogue is fused only on a GPU with the neural accelerators
//! ([`residual_fusion_allowed`]).
//!
//! [`FusionPolicy`] says which of the first three a [`Qwen3Block`](crate::block::Qwen3Block) uses
//! ([`linear_gelu`] belongs to the feed-forward of the audio tower); it defaults to all of them
//! (the ops are exact fallbacks on the CPU, for dense weights, for sizes the kernels do not cover,
//! for numbers of rows where fusing does not pay ([`FusedRows`]), for `bf16` activations and, in
//! the block, whenever an adapter is active on a fused projection) and can be turned off for an
//! A/B comparison with the environment variable `CHIME_CANDLE_FUSION` (`0` / `off` / `none`, or a
//! comma separated list of `norm_linear`, `gate_up`, `residual`); when it is set its value also
//! decides on every GPU whether the residual add is fused ([`residual_fusion_allowed`]), for the
//! audio tower as for the blocks.
//!
//! # One row (the decode step of a single sequence)
//!
//! The kernels that [`FusedRows`] chooses for two rows and more waste most of their tile on one
//! row, so the three block ops leave the product of ONE row to the composed code unless the policy
//! asks for it ([`FusionPolicy::one_row`], product by product: [`OneRowOps`]). The voice decoder
//! makes that choice for its model ([`FusionPolicy::decode_with`]; `CHIME_CANDLE_ONE_ROW` replaces
//! it as a whole; the rewrite decoder has its own composed layer), because the
//! fused products gain where the step is bound by the number of dispatches (a small decoder) and
//! nothing where it is bound by the weights it reads, and because the single rounding of a fused
//! product moves a near tie of a greedy decode that the composed code decides the other way. The
//! ops take the matrix-vector kernel of the fork (`affine_qmv_few`: the RMS norm of the
//! activations, the gated `SiLU`, the bias and the residual add run inside the product, every
//! intermediate value in `f32`, rounded once) for that row: 6 dispatches per layer of a decode step
//! instead of 12, see [`rms_norm_linear_decode`], [`rms_norm_gate_up_swiglu_decode`] and
//! [`linear_residual_decode`]. The Pinyin engine, whose steps have one row only when a beam search
//! has one beam, keeps the default (none), so that its numbers do not depend on how many beams are
//! alive. The guards are the same as for every other row count (`bf16`, the safety of the norm
//! product, adapters, kernels that do not cover the shape).
//!
//! The decode step of a single sequence has the attention of a layer in one dispatch as well
//! (`fused_attention::apply_decode`, asked for by a block whose [`FusionPolicy::one_row`] names the
//! attention ([`OneRowOps::attention`]: the engine's choice per model, the table of
//! `crates/voice/src/candle/one_row.rs` for the voice decoders) and by the rewrite decoder): 5
//! dispatches per layer with the products above.
//! The attention ops are not part of the policy otherwise: each has a process wide switch of its
//! own (an environment variable read once, or a setter) so that a benchmark can alternate the
//! composed and the fused code in one process. Kernels that need `unsafe` would live here, with a
//! `SAFETY` comment and a test.
//!
//! Every fused op falls back to the composed code, so a result that is right says nothing about
//! which of the two ran: a hook that stops reaching an op, an op whose condition stopped holding or
//! a kernel that the fork stopped covering all leave every numerical test green and cost the speed
//! that the fusion exists for. [`fused_calls`] counts, per thread, the fused kernels that the four
//! block ops have run; the tests of the ops, of the block, of the real-model goldens and of the
//! audio tower assert on it that the fused path is the one that ran. (The attention ops count
//! process wide with their own `calls()`.)
//!
//! Numerics: the kernels keep the normalized activations, the products and the activations in `f32`
//! and round once (the neural-accelerator kernels of the M5 multiply in `f16`, like they do for a
//! plain product); the composed code rounds to the activation dtype after every operation. The two
//! agree up to that rounding, for activations of any size: no kernel computes `x * norm_weight` in
//! `f16`, which leaves its range (65504) for the large values that a residual stream carries, where
//! the normalized value does not (tests: the `tests` module of each op, among them
//! `activations_beyond_the_range_of_f16_stay_finite_and_accurate`, and the model goldens of
//! `tests/model_goldens.rs`, which run through the fused path).

mod gate_up_swiglu;
mod linear_gelu;
mod linear_residual;
#[cfg(test)]
mod one_row_guards;
mod rms_norm_linear;

pub mod fused_attention;
pub mod qk_rope_append;
pub mod ragged_sdpa;

/// The numbers of activation rows for which a fused product is used (inclusive). Outside, the
/// vector kernels of the fork that the composed code runs are as fast or faster than the kernels
/// that take the work around the product: with one row 7 of 8 columns of their multiply are wasted,
/// which costs more than the dispatches saved are worth, and the norm of the input of a layer is
/// not worth fusing from the second tile of 16 rows of the accelerator kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rows {
    /// The fewest rows.
    pub min: usize,
    /// The most rows.
    pub max: usize,
}

impl Rows {
    /// Whether a product of `rows` activation rows is fused.
    #[must_use]
    pub const fn contains(&self, rows: usize) -> bool {
        self.min <= rows && rows <= self.max
    }

    /// Whether a product of `rows` activation rows is fused when `one_row` says that the product of
    /// a single row is fused whatever the range (the decode step of a single sequence, see
    /// [`FusionPolicy::one_row`]).
    #[must_use]
    pub const fn wants(&self, rows: usize, one_row: bool) -> bool {
        self.contains(rows) || (one_row && rows == 1)
    }
}

/// The row ranges of the three fused products. Measured on an Apple M5 Max in the model-API step of
/// the Pinyin model (`examples/kit_bench.rs`, `ab`, the accelerator kernels on, one step of each
/// policy after the other, 300 steps per policy, two sessions that agree to 1 %): fused `gate_up`
/// is ahead from 2 rows (by 7, 9 and 11 to 13 % at 2, 3 and 4 rows and more, 8 % at 18 rows),
/// `residual` from 2 rows (1 to 3 %), `norm_linear` from 4 rows (2.5 % ahead; 1.5 % behind at 2
/// rows, even at 3, and 2 % behind at 18 rows, where the kernel takes two tiles of 16 rows), and
/// none of them with one row (2 to 6 % behind). The environment variable
/// `CHIME_CANDLE_FUSION_ROWS` overrides them for such measurements: `1` (every product from one
/// row, no maximum), or a comma separated list like `norm_linear=4-16,gate_up=2,residual=2-`
/// (`op=min`, `op=min-max`, `op=min-`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FusedRows {
    /// [`rms_norm_linear`].
    pub norm_linear: Rows,
    /// [`rms_norm_gate_up_swiglu`].
    pub gate_up: Rows,
    /// [`linear_residual`].
    pub residual: Rows,
    /// [`linear_gelu`] (not part of a `Qwen3Block`: no policy, only this range).
    pub gelu: Rows,
}

impl FusedRows {
    /// The measured ranges.
    pub const MEASURED: Self = Self {
        norm_linear: Rows { min: 4, max: 16 },
        gate_up: Rows {
            min: 2,
            max: usize::MAX,
        },
        residual: Rows {
            min: 2,
            max: usize::MAX,
        },
        gelu: Rows {
            min: 4,
            max: usize::MAX,
        },
    };

    /// Parses the value of `CHIME_CANDLE_FUSION_ROWS` (the other products keep the measured ranges;
    /// unknown names and bad numbers are ignored).
    #[must_use]
    pub fn parse(value: &str) -> Self {
        let mut rows = Self::MEASURED;
        if let Ok(min) = value.trim().parse::<usize>() {
            let all = Rows {
                min,
                max: usize::MAX,
            };
            return Self {
                norm_linear: all,
                gate_up: all,
                residual: all,
                gelu: all,
            };
        }
        for item in value.split(',') {
            let Some((name, range)) = item.split_once('=') else {
                continue;
            };
            let (min, max) = match range.trim().split_once('-') {
                Some((min, "")) => (min.trim().parse::<usize>(), Ok(usize::MAX)),
                Some((min, max)) => (min.trim().parse::<usize>(), max.trim().parse::<usize>()),
                None => (range.trim().parse::<usize>(), Ok(usize::MAX)),
            };
            let (Ok(min), Ok(max)) = (min, max) else {
                continue;
            };
            let range = Rows { min, max };
            match name.trim() {
                "norm_linear" => rows.norm_linear = range,
                "gate_up" => rows.gate_up = range,
                "residual" => rows.residual = range,
                "gelu" => rows.gelu = range,
                _ => {}
            }
        }
        rows
    }
}

/// The ranges in force (the environment is read once per process).
pub(crate) fn fused_rows() -> FusedRows {
    static ROWS: OnceLock<FusedRows> = OnceLock::new();
    *ROWS.get_or_init(|| {
        std::env::var("CHIME_CANDLE_FUSION_ROWS")
            .map_or(FusedRows::MEASURED, |v| FusedRows::parse(&v))
    })
}

/// Number of rows of `x` (the product of its leading dimensions).
fn rows_of(x: &crate::device::Tensor) -> usize {
    x.dims()
        .split_last()
        .map_or(0, |(_, lead)| lead.iter().product())
}

/// Whether activations like `x` are fused at all: not `bf16`. The fused kernels keep the normalized
/// activations, the products and the activations in `f32` and round once, where the composed code
/// (and the CPU) rounds to the activation dtype after every operation; with the 8 bits of a `bf16`
/// the two differ by more than the CPU / GPU agreement that the tagger's gate asks of a two-layer
/// `bf16` network (4 % of the peak: a maximum of 18 % against 14.6 % allowed with the fused
/// products, measured on an M5 Max with every one of the three block fusions alone). No engine of
/// the port runs `bf16` activations with quantized weights (the Pinyin model and the audio tower
/// compute in `f16`, the rewrite layer and the tagger in `f32`), so the composed code costs nothing
/// there.
fn fusable(x: &crate::device::Tensor) -> bool {
    x.dtype() != crate::device::DType::BF16
}

/// How many fused kernels of each of the four block ops a thread has run: what [`fused_calls`]
/// returns. All zero where no op fuses (the CPU, `bf16`, dense weights, a number of rows outside
/// [`FusedRows`], an adapter on the projection, a GPU without a kernel for the shape, a fusion
/// switched off).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FusedCalls {
    /// [`rms_norm_linear`]: input norm + fused QKV projection.
    pub norm_linear: usize,
    /// [`rms_norm_gate_up_swiglu`]: post-attention norm + gate/up projection + `SwiGLU`.
    pub gate_up: usize,
    /// [`linear_residual`]: `o_proj` or `down_proj` + the residual connection (and the attention
    /// output and the second feed-forward projection of the audio tower).
    pub residual: usize,
    /// [`linear_gelu`]: the first feed-forward projection of the audio tower + GELU.
    pub gelu: usize,
}

impl FusedCalls {
    /// What was counted since `earlier`, a count that the same thread returned before.
    #[must_use]
    pub const fn since(self, earlier: Self) -> Self {
        Self {
            norm_linear: self.norm_linear.saturating_sub(earlier.norm_linear),
            gate_up: self.gate_up.saturating_sub(earlier.gate_up),
            residual: self.residual.saturating_sub(earlier.residual),
            gelu: self.gelu.saturating_sub(earlier.gelu),
        }
    }

    /// The fused kernels of every op together.
    #[must_use]
    pub const fn total(self) -> usize {
        self.norm_linear + self.gate_up + self.residual + self.gelu
    }
}

thread_local! {
    static CALLS: std::cell::Cell<FusedCalls> = const {
        std::cell::Cell::new(FusedCalls { norm_linear: 0, gate_up: 0, residual: 0, gelu: 0 })
    };
}

/// The fused kernels that the ops [`rms_norm_linear`], [`rms_norm_gate_up_swiglu`],
/// [`linear_residual`] and [`linear_gelu`] have run **on the calling thread** since it started
/// (take a count before and after a piece of work and subtract: [`FusedCalls::since`]).
///
/// Per thread and not process wide like the `calls()` of the attention ops, because what a test
/// needs is the work of the code it runs, and the tests of one process run in parallel threads that
/// call the ops directly: a process wide count of a block test could be moved by an op test, and a
/// block that had lost its hook would pass. The ops encode their kernels on the thread that calls
/// them, which is where the work of an engine call or a test is done.
///
/// An op counts a kernel when it asked the fork for the fused product (the fork says that it has a
/// kernel for it) and the product came back. The one case in which that is not the kernel that was
/// planned is the first accelerator product of a process whose neural-accelerator kernels do not
/// build (`CANDLE_METAL_NAX_FAIL_BUILD` simulates it): the fork runs that product with the kernels
/// of the other GPUs, or as separate operations where they have none for the shape, and turns the
/// accelerators off from then on (so [`residual_fusion_allowed`] changes its answer); the tests
/// allow for it.
#[must_use]
pub fn fused_calls() -> FusedCalls {
    CALLS.get()
}

/// The ops whose fused kernels [`fused_calls`] counts.
#[derive(Debug, Clone, Copy)]
enum FusedOp {
    NormLinear,
    GateUp,
    Residual,
    Gelu,
}

/// Counts one fused kernel of `op` on this thread.
fn record(op: FusedOp) {
    let mut calls = CALLS.get();
    match op {
        FusedOp::NormLinear => calls.norm_linear += 1,
        FusedOp::GateUp => calls.gate_up += 1,
        FusedOp::Residual => calls.residual += 1,
        FusedOp::Gelu => calls.gelu += 1,
    }
    CALLS.set(calls);
}

use std::sync::OnceLock;

use crate::{
    device::{DType, Device, Result, Tensor},
    quant::Linear,
};

/// Whether the residual add is fused into the product kernel on `device` ([`linear_residual`]).
///
/// It is on the GPUs with the neural accelerators (the M5: [`candle_metal_kernels::nax_supported`])
/// and off on the others, which compute the product and the add as the composed code does, and
/// MLX. The fused kernels round the sum once where MLX rounds the product to `f16` and then the
/// sum, and the beam search of the Pinyin model is sensitive enough to that to take another path
/// at a near tie. With the residual fused next to the fused gate/up product on the
/// simdgroup-matrix kernels of the older GPUs (`CANDLE_METAL_DISABLE_NAX=1` on an M5), the
/// `dev_suite` query `nashiyiduannanwangdehuiyi` of the parity gate (N.3) took another path:
/// its candidates were 0.4 to 0.8 below MLX's, one of them past the tolerance (0.825 against
/// 0.792; the composed code is within 0.003 of MLX on that query, each of the two fusions alone
/// within 0.01). The same query moves with another pair on the accelerators, where no query of
/// the four suites of the gate crosses the tolerance, and the fusion buys 1 to 3 % of a decode
/// step there. No kernel is wrong: a fused epilogue that rounds like MLX would make the
/// restriction unnecessary.
///
/// The residual epilogue is not the only fused product that moves near ties, and the accelerators
/// are not free of it. On a fresh query that is in no suite of the gate (`mingtianhaiyaojinhuo`,
/// among the first 2000 rows of `test_holdout_10k`, found by the independent review of the round
/// that introduced this restriction) the fused gate/up product and the fused norm + QKV product
/// each move one candidate by about 0.47 (0.889 of the tolerance of a four-token query, 0.528),
/// the residual epilogue alone does not (0.008), and neither does the composed code (0.009) or the
/// GPU without the accelerators (0.004); the top-1 and the order of the candidates did not change.
/// A query of three tokens with the same shift (tolerance 0.396) would cross the line, so the
/// margin of the default on the accelerators for queries outside the four suites is about 11 %. The
/// remedy is the same: kernels that round like MLX.
///
/// A request in the environment decides on every GPU, accelerators or not: when
/// `CHIME_CANDLE_FUSION` is set, the residual add is fused where its value names the residual
/// (`residual`, `all`, `1`, `on`, `true`, or empty: [`FusionPolicy::parse`]) and nowhere else
/// (`none`, `0`, `off`, `false`, a list without `residual`, an unknown word), the same answer for
/// the blocks and for the audio tower, which calls [`linear_residual`] directly.
#[must_use]
pub fn residual_fusion_allowed(device: &Device) -> bool {
    residual_decision(residual_requested(), has_accelerators(device))
}

/// [`residual_fusion_allowed`] from its two answers: what `CHIME_CANDLE_FUSION` says about the
/// residual (`None` when it is not set), and whether the GPU has the accelerators.
const fn residual_decision(requested: Option<bool>, accelerators: bool) -> bool {
    match requested {
        Some(requested) => requested,
        None => accelerators,
    }
}

/// What `CHIME_CANDLE_FUSION` says about the residual add: `None` when the variable is not set,
/// else whether its value names the residual ([`FusionPolicy::parse`]); read once per process.
fn residual_requested() -> Option<bool> {
    static REQUESTED: OnceLock<Option<bool>> = OnceLock::new();
    *REQUESTED.get_or_init(|| {
        std::env::var("CHIME_CANDLE_FUSION")
            .ok()
            .map(|v| FusionPolicy::parse(&v).residual)
    })
}

/// Which products of ONE row the decode variants fuse ([`rms_norm_linear_decode`] and the others,
/// the head of the voice decoder), and on which GPUs: carried by [`FusionPolicy::one_row`], chosen
/// by an engine for its model ([`FusionPolicy::decode_with`]) and, as a whole, by the value of
/// `CHIME_CANDLE_ONE_ROW` ([`one_row_override`]).
///
/// The value: `1`, `on`, `all`, `true` or empty: every product, the residual add on every GPU (the
/// matrix-vector kernel of one row is the same on all of them, and the reason for which
/// [`residual_fusion_allowed`] keeps the residual of more rows composed on the GPUs without the
/// accelerators, the near ties of the beam search of the Pinyin model, is not one of a greedy
/// decode: a waiver, see [`Self::residual_everywhere`] for what it rests on). `0`, `off`, `none` or
/// `false`: none. `nax`: every product, the residual add only on the GPUs with the accelerators
/// like the products of more rows. A comma separated list of
/// `norm_linear`, `gate_up`, `residual`, `head`, `attention` (and `nax`) fuses only what it names:
/// an A/B switch per product, for the measurements that say which fused epilogue moves a greedy
/// decision. Not set: what the engine chose for its model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)] // one switch per fused product
pub struct OneRowOps {
    /// The input norm + QKV product.
    pub norm_linear: bool,
    /// The post-attention norm + gate/up + `SwiGLU` product.
    pub gate_up: bool,
    /// `o_proj` and `down_proj` with their residual adds.
    pub residual: bool,
    /// The final norm + head product (the decoders that have one).
    pub head: bool,
    /// The whole attention of the step (q / k norm, rotation, cache write and attention) in ONE
    /// dispatch ([`LayerAttend::attend_decode`](crate::attn::LayerAttend::attend_decode)): which
    /// GPUs and which dtypes take it is [`fused_attention::DecodeSwitch`]'s (`auto` by default).
    pub attention: bool,
    /// The residual add of one row is fused on every GPU (else like the products of more rows:
    /// only where [`residual_fusion_allowed`] says so, a GPU with the neural accelerators).
    ///
    /// `true` is a **waiver**, not a measurement on every GPU: it is what the table of the voice
    /// engine says (`crates/voice/src/candle/one_row.rs`) and what `all` means, and no GPU without
    /// the accelerators has run a replay with it. The evidence is the replay of the voice worker
    /// over the three packs on an M5 with the accelerators switched off
    /// (`CANDLE_METAL_DISABLE_NAX=1`) and with their kernels failing to build
    /// (`CANDLE_METAL_NAX_FAIL_BUILD=1`): that changes the kernels of the products of more rows
    /// and not the kernel of one row, which this field is about. The argument that it is enough is
    /// that the kernel of one row does not depend on the generation of the GPU: the fork's planner
    /// takes the few-vector kernel (`affine_qmv_few`, from the one source file that every
    /// generation runs) for a fused product of one row before any branch for the accelerators or
    /// for the generation (`fused_plan_with` of `candle-metal-kernels`). An M1 to M4 was not
    /// available; the argument has not been tested there.
    ///
    /// `CHIME_CANDLE_ONE_ROW=nax`, or an entry of a table with `residual_everywhere: false`, gives
    /// the conservative behaviour back (the residual add of one row stays a separate dispatch on a
    /// GPU without the accelerators, like that of more rows) and gives up on those GPUs what the
    /// fused residual adds are worth: 7 to 9 % of the step of the 0.6B decoder (the table of
    /// `one_row.rs` has the sessions).
    pub residual_everywhere: bool,
}

impl OneRowOps {
    /// Every product, the residual add on every GPU.
    pub const ALL: Self = Self {
        norm_linear: true,
        gate_up: true,
        residual: true,
        head: true,
        attention: true,
        residual_everywhere: true,
    };

    /// No product of one row.
    pub const NONE: Self = Self {
        norm_linear: false,
        gate_up: false,
        residual: false,
        head: false,
        attention: false,
        residual_everywhere: true,
    };

    /// Whether any product of one row (the attention of the step included) is fused.
    #[must_use]
    pub const fn any(&self) -> bool {
        self.norm_linear || self.gate_up || self.residual || self.head || self.attention
    }

    /// Parses the value of `CHIME_CANDLE_ONE_ROW` (see the type).
    #[must_use]
    pub fn parse(value: &str) -> Self {
        let v = value.trim().to_ascii_lowercase();
        match v.as_str() {
            "" | "1" | "on" | "all" | "true" => Self::ALL,
            "0" | "off" | "none" | "false" => Self::NONE,
            "nax" => Self {
                residual_everywhere: false,
                ..Self::ALL
            },
            list => {
                let has = |name: &str| list.split(',').any(|n| n.trim() == name);
                Self {
                    norm_linear: has("norm_linear"),
                    gate_up: has("gate_up"),
                    residual: has("residual"),
                    head: has("head"),
                    attention: has("attention"),
                    residual_everywhere: !has("nax"),
                }
            }
        }
    }
}

/// What the environment says about the products of ONE row: [`OneRowOps::parse`] of
/// `CHIME_CANDLE_ONE_ROW` (read once per process), `None` when the variable is not set. It is the
/// choice of whoever runs the program and replaces the choice of an engine for its model
/// ([`FusionPolicy::decode_with`]); it is read when the policy is made, never later, so that a
/// layer's products do not change under a running decode.
#[must_use]
pub fn one_row_override() -> Option<OneRowOps> {
    static OVERRIDE: OnceLock<Option<OneRowOps>> = OnceLock::new();
    *OVERRIDE.get_or_init(|| {
        std::env::var("CHIME_CANDLE_ONE_ROW")
            .ok()
            .map(|v| OneRowOps::parse(&v))
    })
}

/// Whether `device` is a GPU that the kernels for the neural accelerators run on (the M5 family on
/// a system with Metal 4, unless `CANDLE_METAL_DISABLE_NAX` or a failure to build their kernels
/// turned them off). Their fused kernels cover far more products than the ones that every GPU has,
/// which stop at a few dozen rows (see the docs of the ops).
#[must_use]
#[cfg(target_vendor = "apple")]
pub fn has_accelerators(device: &Device) -> bool {
    device
        .as_metal_device()
        .is_ok_and(|metal| candle_metal_kernels::nax_supported(metal.device()))
}

/// Non-Apple builds have no GPU.
#[must_use]
#[cfg(not(target_vendor = "apple"))]
pub fn has_accelerators(_device: &Device) -> bool {
    false
}

/// The largest product of a decoded weight and a norm weight that a fused norm product may form in
/// half precision: the accelerator kernels (up to one tile of 16 rows, [`FusedRows`]) multiply the
/// decoded weights by the norm weight before the product, so the size of the activations does not
/// matter, but a product beyond the range of `f16` (65504) would be infinite. A quarter of the
/// range leaves room for the rounding of the products and for the bound being a bound.
const NORM_PRODUCT_LIMIT: f64 = 16384.0;

/// Whether a norm product with the weights of `linear` and the norm weight `norm_weight` is safe in
/// `f16` on the fused kernels (see `NORM_PRODUCT_LIMIT`): the bound on the magnitude of a decoded
/// weight (`|scale| * (2^bits - 1) + |bias|` of the largest group; no value of the matrix is
/// larger) times the largest magnitude of the norm weight stays within the limit. A dense
/// projection is not fused at all (the answer is `false`: the composed code runs); a bound that is
/// not finite is no bound. The norm weight is read as `f32` whatever its type, so the answer for a
/// weight of another type is the one its values give (a weight of 192 is safe in `f32` as well);
/// what keeps such a weight out of the kernel is the op's own check that the norm weight has the
/// dtype of the activations. This is a property of the parameters, read once when the layer loads:
/// the f16 packs of Chime are 26 to 38 times inside the limit (largest bound times norm weight: 620
/// for the Pinyin pack, 548 and 430 for the decoders of the voice 0.6B and Pro packs; norm weights
/// up to 192, decoded weights of a few units).
///
/// # Errors
///
/// Fails when the tensors cannot be read from the device.
pub fn norm_product_is_safe(norm_weight: &Tensor, linear: &Linear) -> Result<bool> {
    let Some(w) = linear.quantized() else {
        return Ok(false);
    };
    // the largest magnitude of the values of `t`; a value that is not finite makes it infinite
    let largest = |t: &Tensor| -> Result<f64> {
        NORM_READBACKS.set(NORM_READBACKS.get() + 1);
        let values = t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        Ok(if values.iter().all(|v| v.is_finite()) {
            values
                .iter()
                .fold(0.0, |m, v| f64::max(m, f64::from(*v).abs()))
        } else {
            f64::INFINITY
        })
    };
    Ok(norm_product_is_safe_from(
        largest(w.scales())?,
        largest(w.biases())?,
        w.bits(),
        largest(norm_weight)?,
    ))
}

thread_local! {
    static NORM_READBACKS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// How many tensors [`norm_product_is_safe`] has read back from the device **on the calling
/// thread** since it started (per thread, like [`fused_calls`], so that what a test counts is the
/// load that it runs and not another test's). A load that knew the bounds of the norm weights and
/// of the quantization parameters (`LoadOptions::with_bounds`: computed from the bytes that were
/// read) asks the device for none; one that did not reads three tensors for each of the two checks
/// of a layer (the scales, the biases and the norm weight: 60 ms for the 28 layers of the 0.6B
/// voice decoder). The verdicts are the same either way, so this count is what notices a load that
/// stopped using what the loader computed.
#[doc(hidden)]
#[must_use]
pub fn norm_readbacks() -> usize {
    NORM_READBACKS.get()
}

/// [`norm_product_is_safe`] from the largest magnitudes of the scales and of the biases of a
/// `bits`-bit quantized projection and of the norm weight (infinite when a value is not finite),
/// which a load with `LoadOptions::with_bounds` computes from the bytes it has just read: no
/// readback from the device (a command buffer round trip and a conversion kernel per tensor, four
/// tensors per layer: 60 ms for the decoder of the 0.6B voice pack).
#[must_use]
pub fn norm_product_is_safe_from(
    max_scale: f64,
    max_bias: f64,
    bits: usize,
    max_norm: f64,
) -> bool {
    let levels = f64::from((1u32 << bits.min(31)) - 1);
    let weight_bound = max_scale * levels + max_bias;
    // (an infinite bound times a zero is a NaN, which compares false)
    weight_bound * max_norm <= NORM_PRODUCT_LIMIT
}

pub use gate_up_swiglu::{rms_norm_gate_up_swiglu, rms_norm_gate_up_swiglu_decode};
pub use linear_gelu::linear_gelu;
pub use linear_residual::{linear_residual, linear_residual_decode};
pub use rms_norm_linear::{rms_norm_head_decode, rms_norm_linear, rms_norm_linear_decode};

/// Which fused operations a block runs (see the [module documentation](self)).
// One switch per fused operation (and the one for the products of one row): a set of independent
// bools is what the policy is, and what `CHIME_CANDLE_FUSION` names item by item.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FusionPolicy {
    /// [`rms_norm_linear`] for the input norm + QKV projection.
    pub norm_linear: bool,
    /// [`rms_norm_gate_up_swiglu`] for the post-attention norm + gate/up + `SwiGLU`.
    pub gate_up: bool,
    /// [`linear_residual`] for `o_proj` and `down_proj` with their residual connections.
    pub residual: bool,
    /// The products of ONE row that are fused as well, with the matrix-vector kernel of the decode
    /// step (see the [module documentation](self)): what an engine that decodes a single sequence
    /// asks for ([`Self::decode_with`]), product by product. Without them a product of one row is
    /// the composed code, whatever the other fields say: the ranges of [`FusedRows`] start at two
    /// rows or more.
    pub one_row: OneRowOps,
}

impl FusionPolicy {
    /// Every fusion on, for the row counts of [`FusedRows`] (a product of one row stays composed:
    /// see [`Self::one_row`]).
    #[must_use]
    pub const fn all() -> Self {
        Self {
            norm_linear: true,
            gate_up: true,
            residual: true,
            one_row: OneRowOps::NONE,
        }
    }

    /// No fusion: the composed kit code (the reference of the fused ops).
    #[must_use]
    pub const fn none() -> Self {
        Self {
            norm_linear: false,
            gate_up: false,
            residual: false,
            one_row: OneRowOps::NONE,
        }
    }

    /// This policy with every product of one row fused (or none: `on == false`).
    #[must_use]
    pub const fn with_one_row(self, on: bool) -> Self {
        self.with_one_row_ops(if on { OneRowOps::ALL } else { OneRowOps::NONE })
    }

    /// This policy with the products of one row that `one_row` names fused.
    #[must_use]
    pub const fn with_one_row_ops(self, one_row: OneRowOps) -> Self {
        Self { one_row, ..self }
    }

    /// The policy of an engine that decodes a single sequence token by token: [`Self::default`]
    /// (the environment's choice of fusions for the products of more rows) with the products of
    /// ONE row that `default` names fused, unless whoever runs the program chose otherwise:
    /// `CHIME_CANDLE_ONE_ROW` ([`one_row_override`]) replaces the engine's choice as a whole, and
    /// the `one_row` of a list in `CHIME_CANDLE_FUSION` (`all,one_row`) asks for every product.
    /// Which products an engine fuses for which model is the engine's decision (a fusion is on for
    /// a model only where it gains and the parity gates do not move;
    /// `crates/voice/src/candle/one_row.rs` has the voice decoders'), this is the mechanism.
    #[must_use]
    pub fn decode_with(default: OneRowOps) -> Self {
        Self::decode_choice(Self::default(), one_row_override(), default)
    }

    /// [`Self::decode_with`] from its three inputs: the policy of the environment, the override
    /// of `CHIME_CANDLE_ONE_ROW` and the engine's choice.
    fn decode_choice(base: Self, one_row_override: Option<OneRowOps>, engine: OneRowOps) -> Self {
        let requested = if base.one_row.any() {
            base.one_row
        } else {
            engine
        };
        base.with_one_row_ops(one_row_override.unwrap_or(requested))
    }

    /// Parses the value of `CHIME_CANDLE_FUSION`: `0` / `off` / `none` / `false` for none, `1` /
    /// `on` / `all` / `true` / empty for all (the products of one row stay composed), otherwise a
    /// comma separated list of `norm_linear`, `gate_up`, `residual` and `one_row` (`all` stands
    /// for the first three; unknown names are ignored): `all,one_row` fuses the products of one
    /// row of every block, the Pinyin engine's included.
    #[must_use]
    pub fn parse(value: &str) -> Self {
        let v = value.trim().to_ascii_lowercase();
        match v.as_str() {
            "" | "1" | "on" | "all" | "true" => Self::all(),
            "0" | "off" | "none" | "false" => Self::none(),
            list => {
                let has = |name: &str| list.split(',').any(|n| n.trim() == name);
                let all = has("all");
                Self {
                    norm_linear: all || has("norm_linear"),
                    gate_up: all || has("gate_up"),
                    residual: all || has("residual"),
                    one_row: if has("one_row") {
                        OneRowOps::ALL
                    } else {
                        OneRowOps::NONE
                    },
                }
            }
        }
    }
}

impl Default for FusionPolicy {
    /// The policy of the environment (`CHIME_CANDLE_FUSION`, read once per process), all on when it
    /// is not set.
    fn default() -> Self {
        static POLICY: OnceLock<FusionPolicy> = OnceLock::new();
        *POLICY.get_or_init(|| {
            std::env::var("CHIME_CANDLE_FUSION").map_or(Self::all(), |v| Self::parse(&v))
        })
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::many_single_char_names,
    clippy::too_many_lines
)]
pub(crate) mod testing {
    //! Helpers of the tests of the fused ops: affine-quantized projections and the f64 truth.

    use super::{FusedCalls, fused_calls, residual_fusion_allowed};
    use crate::{
        device::{
            DType, Device, Tensor,
            testing::{noise, tensor, to_f32},
        },
        loader::RawTensors,
        quant::{AffineQTensor, Linear, QuantSpec},
    };

    /// What a piece of work made the calling thread's fused kernels do ([`counted`]).
    pub(crate) struct Counted<R> {
        /// What the work returned.
        pub out: R,
        /// The fused kernels that ran while it did.
        pub calls: FusedCalls,
        /// Whether the work ran on a GPU (the CPU never fuses).
        metal: bool,
        /// Whether the GPU allowed the fused residual add before the work and after it.
        residual_allowed: (bool, bool),
    }

    /// Runs `work` and returns what it returned with the fused kernels it ran on this thread. The
    /// answer to "is the residual add fused on this GPU" is taken before and after: the
    /// neural-accelerator kernels that fail to build (`CANDLE_METAL_NAX_FAIL_BUILD` simulates a
    /// system that cannot build them) turn the accelerators off at their first product, so the
    /// first work of a process can see it change.
    pub(crate) fn counted<R>(device: &Device, work: impl FnOnce() -> R) -> Counted<R> {
        let before = fused_calls();
        let allowed_before = residual_fusion_allowed(device);
        let out = work();
        Counted {
            out,
            calls: fused_calls().since(before),
            metal: device.is_metal(),
            residual_allowed: (allowed_before, residual_fusion_allowed(device)),
        }
    }

    impl<R> Counted<R> {
        /// Whether the work ran `products` residual products that the GPU can fuse: that many where
        /// it allows the fused residual add and fuses at all, none on the CPU and where the
        /// residual add is not fused, and between the two when the answer changed during the work.
        pub(crate) fn residual_is(&self, products: usize) -> bool {
            let (before, after) = self.residual_allowed;
            let fused = |allowed: bool| if self.metal && allowed { products } else { 0 };
            (fused(after)..=fused(before)).contains(&self.calls.residual)
        }
    }

    /// A quantized projection `[n, k]` with random weights (and a bias when asked) on `device`.
    pub(crate) fn linear(n: usize, k: usize, seed: u64, bias: bool, device: &Device) -> Linear {
        let spec = QuantSpec::new(4, 64);
        let w = tensor(&noise(n * k, seed, 0.5), &[n, k], DType::F16, &Device::Cpu).unwrap();
        let q = AffineQTensor::quantize(&w, spec.bits, spec.group_size).unwrap();
        let mut raw = RawTensors::new();
        raw.insert("p.weight".into(), q.weight().to_device(device).unwrap());
        raw.insert("p.scales".into(), q.scales().to_device(device).unwrap());
        raw.insert("p.biases".into(), q.biases().to_device(device).unwrap());
        if bias {
            let b = tensor(&noise(n, seed + 99, 0.25), &[n], DType::F16, device).unwrap();
            raw.insert("p.bias".into(), b);
        }
        Linear::load(&mut raw, "p", Some(spec)).unwrap()
    }

    /// The same weights as a dense projection (the composed code runs for it).
    pub(crate) fn dense(lin: &Linear, device: &Device) -> Linear {
        let w = lin
            .dense_weight(DType::F16)
            .unwrap()
            .to_device(device)
            .unwrap();
        let mut raw = RawTensors::new();
        raw.insert("d.weight".into(), w);
        if let Some(b) = lin.bias() {
            raw.insert("d.bias".into(), b.clone());
        }
        Linear::load(&mut raw, "d", None).unwrap()
    }

    /// `x` of `rows` rows of `k` values as an F16 tensor of shape `[1, rows, k]`.
    pub(crate) fn activations(rows: usize, k: usize, seed: u64, device: &Device) -> Tensor {
        tensor(
            &noise(rows * k, seed, 2.0),
            &[1, rows, k],
            DType::F16,
            device,
        )
        .unwrap()
    }

    /// Like [`activations`] with one value of `size` in every row (at a column that depends on the
    /// row, the sign alternating): the residual stream of a model carries a few values 3 to 4
    /// orders of magnitude above the rest of its row.
    pub(crate) fn activations_with_outliers(
        rows: usize,
        k: usize,
        seed: u64,
        size: f32,
        device: &Device,
    ) -> Tensor {
        let mut v = noise(rows * k, seed, 2.0);
        for (row, values) in v.chunks_mut(k).enumerate() {
            values[(17 + 131 * row) % k] = if row % 2 == 0 { size } else { -size };
        }
        tensor(&v, &[1, rows, k], DType::F16, device).unwrap()
    }

    /// A Metal device of its own: a command queue, an allocator and an encoder counter that no
    /// other test touches (`None` without a GPU). The tests that count dispatches use it, because
    /// the process-wide device is shared with the tests that run at the same time.
    pub(crate) fn private_gpu() -> Option<Device> {
        if !crate::device::gpu_available() {
            return None;
        }
        Device::new_metal(0).ok()
    }

    /// How many encoders (one per kernel launch) the queue of `device` has handed out so far (zero
    /// on the CPU): the difference around a call is the number of dispatches it made.
    #[cfg(target_vendor = "apple")]
    pub(crate) fn encoders(device: &Device) -> u64 {
        match device {
            Device::Metal(d) => d.encoders_acquired(),
            _ => 0,
        }
    }

    /// Non-Apple builds have no GPU queue to count.
    #[cfg(not(target_vendor = "apple"))]
    pub(crate) fn encoders(_device: &Device) -> u64 {
        0
    }

    /// f64 `rms_norm(x) * weight` rows.
    pub(crate) fn norm_truth(x: &Tensor, weight: &Tensor, eps: f32) -> Vec<f64> {
        let xv = to_f32(x).unwrap();
        let wv = to_f32(weight).unwrap();
        let k = wv.len();
        xv.chunks(k)
            .flat_map(|row| {
                let ms = row.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / k as f64;
                let inv = 1.0 / (ms + f64::from(eps)).sqrt();
                row.iter()
                    .zip(&wv)
                    .map(move |(&v, &w)| f64::from(v) * inv * f64::from(w))
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    /// f64 `x @ W^T (+ bias)` for rows of `k` values.
    pub(crate) fn linear_truth(lin: &Linear, x: &[f64]) -> Vec<f64> {
        let w = to_f32(
            &lin.dense_weight(DType::F32)
                .unwrap()
                .to_device(&Device::Cpu)
                .unwrap(),
        )
        .unwrap();
        let (n, k) = (lin.out_features(), lin.in_features());
        let bias = lin.bias().map(|b| to_f32(b).unwrap());
        x.chunks(k)
            .flat_map(|row| {
                (0..n)
                    .map(|o| {
                        let dot: f64 = (0..k).map(|i| row[i] * f64::from(w[o * k + i])).sum();
                        dot + bias.as_ref().map_or(0.0, |b| f64::from(b[o]))
                    })
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    /// `(max, rms)` of the difference between `got` and the truth.
    pub(crate) fn errors(got: &Tensor, truth: &[f64]) -> (f64, f64) {
        let g = to_f32(got).unwrap();
        assert_eq!(g.len(), truth.len(), "length");
        let (mut max, mut sq) = (0f64, 0f64);
        for (a, b) in g.iter().zip(truth) {
            let d = (f64::from(*a) - b).abs();
            max = max.max(d);
            sq += d * d;
        }
        (max, (sq / g.len() as f64).sqrt())
    }

    /// Two f16 ulps of the largest magnitude of the truth (a floor for the allowed error).
    pub(crate) fn floor(truth: &[f64]) -> f64 {
        let big = truth.iter().fold(0f64, |m, v| m.max(v.abs()));
        2.0 * 2f64.powi(-10) * 2f64.powf(big.max(1e-3).log2().floor())
    }
}

#[cfg(test)]
mod tests {
    use super::{
        FusedCalls, FusedRows, FusionPolicy, OneRowOps, Rows, fused_calls, gate_up_swiglu,
        linear_gelu, linear_residual, norm_product_is_safe, one_row_override,
        rms_norm_gate_up_swiglu, rms_norm_linear, testing,
    };
    use crate::device::{
        DType,
        testing::{devices, noise, tensor, to_f32},
    };

    /// `bf16` activations run the composed code on every device: bit for bit what the composed
    /// expression gives, where the fused kernels (which round once) would differ (see
    /// [`super::fusable`]).
    #[test]
    #[allow(clippy::unwrap_used, clippy::too_many_lines)]
    fn bf16_activations_run_the_composed_code() {
        let (k, n, inter, eps) = (256usize, 512usize, 256usize, 1e-6_f32);
        let before = fused_calls();
        for device in devices() {
            let weight = tensor(
                &noise(k, 3, 0.4).iter().map(|v| v + 1.0).collect::<Vec<_>>(),
                &[k],
                DType::BF16,
                &device,
            )
            .unwrap();
            let qkv = testing::linear(n, k, 5, false, &device);
            let gate_up = testing::linear(2 * inter, k, 6, false, &device);
            let down = testing::linear(k, inter, 7, false, &device);
            let wide = testing::linear(n, k, 8, false, &device);
            for rows in [4usize, 8, 16] {
                let x = testing::activations(rows, k, 40 + rows as u64, &device)
                    .to_dtype(DType::BF16)
                    .unwrap();
                let act = testing::activations(rows, inter, 50 + rows as u64, &device)
                    .to_dtype(DType::BF16)
                    .unwrap();
                let residual = testing::activations(rows, k, 60 + rows as u64, &device)
                    .to_dtype(DType::BF16)
                    .unwrap();
                let same = |what: &str, a: &crate::device::Tensor, b: &crate::device::Tensor| {
                    assert_eq!(a.dtype(), DType::BF16, "{what}");
                    assert_eq!(
                        to_f32(a).unwrap(),
                        to_f32(b).unwrap(),
                        "{what}: {device:?} rows={rows}"
                    );
                };
                same(
                    "rms_norm_linear",
                    &rms_norm_linear(&x, &weight, eps, &qkv).unwrap(),
                    &rms_norm_linear::composed(&x, &weight, eps, &qkv).unwrap(),
                );
                same(
                    "rms_norm_gate_up_swiglu",
                    &rms_norm_gate_up_swiglu(&x, &weight, eps, &gate_up, inter).unwrap(),
                    &gate_up_swiglu::composed(&x, &weight, eps, &gate_up, inter).unwrap(),
                );
                same(
                    "linear_residual",
                    &linear_residual(&act, &down, &residual).unwrap(),
                    &linear_residual::composed(&act, &down, &residual).unwrap(),
                );
                same(
                    "linear_gelu",
                    &linear_gelu(&x, &wide).unwrap(),
                    &linear_gelu::composed(&x, &wide).unwrap(),
                );
            }
        }
        assert_eq!(
            fused_calls().since(before),
            FusedCalls::default(),
            "a bf16 product ran a fused kernel"
        );
    }

    #[test]
    fn the_row_ranges_parse_the_environment_value() {
        let from = |min| Rows {
            min,
            max: usize::MAX,
        };
        let all = |min| FusedRows {
            norm_linear: from(min),
            gate_up: from(min),
            residual: from(min),
            gelu: from(min),
        };
        assert_eq!(FusedRows::parse("1"), all(1));
        assert_eq!(FusedRows::parse(" 7 "), all(7));
        assert_eq!(
            FusedRows::parse("gate_up=3, residual = 5-9, norm_linear=2-"),
            FusedRows {
                norm_linear: from(2),
                gate_up: from(3),
                residual: Rows { min: 5, max: 9 },
                ..FusedRows::MEASURED
            }
        );
        assert_eq!(
            FusedRows::parse("bogus,gate_up=x,other=2,residual=4-y"),
            FusedRows::MEASURED
        );
        assert_eq!(FusedRows::parse(""), FusedRows::MEASURED);
        let norm = FusedRows::MEASURED.norm_linear;
        assert!(!norm.contains(3) && norm.contains(4) && norm.contains(16) && !norm.contains(17));
        assert!(
            !FusedRows::MEASURED.gate_up.contains(1) && FusedRows::MEASURED.gate_up.contains(1000)
        );
    }

    /// The bound of a fused norm product follows the parameters (the norm weight and the scales and
    /// biases of the projection), is false for a dense projection, and a value that is not finite
    /// is no bound.
    #[test]
    #[allow(clippy::unwrap_used)]
    fn the_bound_of_a_norm_product_follows_the_parameters() {
        for device in devices() {
            let lin = testing::linear(64, 128, 5, false, &device);
            let weight =
                |value: f32| tensor(&vec![value; 128], &[128], DType::F16, &device).unwrap();
            // the norm weights of the real packs reach 192, and the decoded weights are of a few
            // units
            assert!(norm_product_is_safe(&weight(1.0), &lin).unwrap());
            assert!(norm_product_is_safe(&weight(192.0), &lin).unwrap());
            // the decoded weights here are below 1.5 (a bound of the groups, not the largest value)
            assert!(!norm_product_is_safe(&weight(30000.0), &lin).unwrap());
            assert!(!norm_product_is_safe(&weight(f32::NAN), &lin).unwrap());
            assert!(!norm_product_is_safe(&weight(f32::INFINITY), &lin).unwrap());
            // dense projections are not fused at all
            assert!(!norm_product_is_safe(&weight(1.0), &testing::dense(&lin, &device)).unwrap());
            // a norm weight of another type is still bounded by its values
            let f32_weight = tensor(&vec![192.0; 128], &[128], DType::F32, &device).unwrap();
            assert!(norm_product_is_safe(&f32_weight, &lin).unwrap());
        }
    }

    /// The residual add is fused where the GPU has the accelerators when the environment says
    /// nothing, and where the environment names it when it does (a request for no fusion is no
    /// fusion on the accelerators either); the CPU has no accelerators.
    #[test]
    fn the_residual_add_is_fused_on_the_accelerators_or_on_request() {
        use super::{FusionPolicy, has_accelerators, residual_decision};
        // not set: the accelerators decide
        assert!(residual_decision(None, true));
        assert!(!residual_decision(None, false));
        // set: the value decides, on every GPU
        assert!(residual_decision(Some(true), false));
        assert!(residual_decision(Some(true), true));
        assert!(!residual_decision(Some(false), true));
        assert!(!residual_decision(Some(false), false));
        // what a value names (the request is the policy's own parse of the value)
        let names_the_residual = |v: &str| FusionPolicy::parse(v).residual;
        for yes in [
            "",
            "1",
            "on",
            "all",
            "true",
            "residual",
            "gate_up, Residual",
            " ALL ",
        ] {
            assert!(names_the_residual(yes), "{yes:?}");
        }
        for no in [
            "0",
            "off",
            "none",
            "false",
            "norm_linear,gate_up",
            "bogus",
            "one_row",
        ] {
            assert!(!names_the_residual(no), "{no:?}");
        }
        assert!(!has_accelerators(&crate::device::Device::Cpu));
    }

    /// The count follows the thread: another thread starts at zero and does not move this one's.
    #[test]
    #[allow(clippy::unwrap_used)]
    fn the_fused_calls_are_counted_per_thread() {
        use super::{FusedOp, record};
        let before = fused_calls();
        record(FusedOp::Residual);
        record(FusedOp::Residual);
        record(FusedOp::Gelu);
        let ran = fused_calls().since(before);
        assert_eq!(
            ran,
            FusedCalls {
                residual: 2,
                gelu: 1,
                ..FusedCalls::default()
            }
        );
        assert_eq!(ran.total(), 3);
        std::thread::spawn(|| {
            assert_eq!(fused_calls(), FusedCalls::default());
            record(FusedOp::NormLinear);
            record(FusedOp::GateUp);
            assert_eq!(fused_calls().total(), 2);
        })
        .join()
        .unwrap();
        assert_eq!(
            fused_calls().since(before),
            ran,
            "the other thread moved it"
        );
        // a count taken later than the one it is compared with never goes below zero
        assert_eq!(before.since(fused_calls()), FusedCalls::default());
    }

    #[test]
    fn the_products_of_one_row_parse_the_environment_value() {
        for on in ["", "1", " On ", "ALL", "true"] {
            assert_eq!(OneRowOps::parse(on), OneRowOps::ALL, "{on:?}");
        }
        for off in ["0", "off", "None", "false"] {
            assert_eq!(OneRowOps::parse(off), OneRowOps::NONE, "{off:?}");
            assert!(!OneRowOps::parse(off).any());
        }
        let nax = OneRowOps::parse("nax");
        assert!(nax.norm_linear && nax.gate_up && nax.residual && nax.head && nax.attention);
        assert!(!nax.residual_everywhere);
        // the attention of the step is the fifth product: named by itself, part of `all`, not of
        // `none`
        let attention = OneRowOps::parse("attention");
        assert!(attention.attention && attention.any());
        assert!(
            !attention.norm_linear && !attention.gate_up && !attention.residual && !attention.head
        );
        assert_eq!(
            (OneRowOps::ALL.attention, OneRowOps::NONE.attention),
            (true, false)
        );
        assert!(!OneRowOps::parse("gate_up,head").attention);
        let some = OneRowOps::parse("gate_up, head");
        assert!(!some.norm_linear && some.gate_up && !some.residual && some.head);
        assert!(some.residual_everywhere && some.any());
        let some = OneRowOps::parse("residual,nax,bogus");
        assert!(!some.norm_linear && !some.gate_up && some.residual && !some.head);
        assert!(!some.residual_everywhere);
        // a list that names nothing known fuses nothing
        assert!(!OneRowOps::parse("bogus").any());
    }

    #[test]
    fn the_policy_parses_the_environment_value() {
        assert_eq!(FusionPolicy::parse("0"), FusionPolicy::none());
        assert_eq!(FusionPolicy::parse(" Off "), FusionPolicy::none());
        assert_eq!(FusionPolicy::parse("all"), FusionPolicy::all());
        assert_eq!(FusionPolicy::parse(""), FusionPolicy::all());
        assert_eq!(
            FusionPolicy::parse("gate_up, residual"),
            FusionPolicy {
                norm_linear: false,
                gate_up: true,
                residual: true,
                one_row: OneRowOps::NONE
            }
        );
        assert_eq!(FusionPolicy::parse("bogus"), FusionPolicy::none());
        // the products of one row are a switch of their own: never part of "all"
        assert!(!FusionPolicy::all().one_row.any() && !FusionPolicy::none().one_row.any());
        assert!(
            !FusionPolicy::parse("all").one_row.any() && !FusionPolicy::parse("1").one_row.any()
        );
        assert_eq!(
            FusionPolicy::parse("all,one_row"),
            FusionPolicy::all().with_one_row(true)
        );
        assert_eq!(
            FusionPolicy::parse("residual, one_row"),
            FusionPolicy {
                residual: true,
                one_row: OneRowOps::ALL,
                ..FusionPolicy::none()
            }
        );
    }

    /// The choice of an engine for its model is the policy's, `CHIME_CANDLE_ONE_ROW` replaces it
    /// as a whole, and the policy of the Pinyin engine (`Default`) fuses no product of one row
    /// whatever the engine's choices are.
    #[test]
    fn the_engines_choice_of_the_products_of_one_row_is_the_default_of_the_decode_policy() {
        let some = OneRowOps {
            gate_up: true,
            head: true,
            ..OneRowOps::NONE
        };
        // (the environment of the test run: the variable decides when it is set)
        let expected = one_row_override().unwrap_or(some);
        assert_eq!(FusionPolicy::decode_with(some).one_row, expected);
        assert_eq!(
            FusionPolicy::decode_with(some).norm_linear,
            FusionPolicy::default().norm_linear
        );
        assert!(!FusionPolicy::default().one_row.any());
        assert_eq!(
            FusionPolicy::all().with_one_row_ops(some).one_row,
            some,
            "the switches are carried as they are"
        );
        assert_eq!(
            FusionPolicy::all().with_one_row(true).one_row,
            OneRowOps::ALL
        );
        assert_eq!(
            FusionPolicy::all().with_one_row(false).one_row,
            OneRowOps::NONE
        );
    }

    /// The three sources of the products of one row, in order of strength: `CHIME_CANDLE_ONE_ROW`
    /// (as a whole, `none` included), the `one_row` of `CHIME_CANDLE_FUSION`, the engine's table.
    #[test]
    fn the_override_beats_the_request_in_the_fusion_variable_and_that_beats_the_table() {
        let table = OneRowOps {
            head: true,
            ..OneRowOps::NONE
        };
        let plain = FusionPolicy::all();
        let asked = FusionPolicy::parse("all,one_row");
        // nothing in the environment: the engine's table
        assert_eq!(
            FusionPolicy::decode_choice(plain, None, table).one_row,
            table
        );
        // `CHIME_CANDLE_FUSION=all,one_row`: every product, over the table
        assert_eq!(
            FusionPolicy::decode_choice(asked, None, table).one_row,
            OneRowOps::ALL
        );
        // `CHIME_CANDLE_ONE_ROW` over both, `none` included
        let gate_up = OneRowOps::parse("gate_up");
        for base in [plain, asked] {
            assert_eq!(
                FusionPolicy::decode_choice(base, Some(gate_up), table).one_row,
                gate_up
            );
            assert_eq!(
                FusionPolicy::decode_choice(base, Some(OneRowOps::NONE), OneRowOps::ALL).one_row,
                OneRowOps::NONE
            );
        }
        // the other fusions are the environment's whatever is chosen for the rows of one
        assert!(
            !FusionPolicy::decode_choice(FusionPolicy::none(), None, OneRowOps::ALL).norm_linear
        );
    }
}
