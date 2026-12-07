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
//! | [`fused_attention`] | the two ops above | the whole attention of a beam step in one dispatch |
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
//! comma separated list of `norm_linear`, `gate_up`, `residual`).
//!
//! # One row (the decode step of a single sequence)
//!
//! The kernels that [`FusedRows`] chooses for two rows and more waste most of their tile on one
//! row, so the three block ops leave the product of ONE row to the composed code unless the policy
//! asks for it ([`FusionPolicy::one_row`], set by the engine that decodes a single sequence, the
//! voice decoder: [`FusionPolicy::decode`]). The ops take the matrix-vector kernel of the fork
//! (`affine_qmv_few`: the RMS norm of the activations, the gated `SiLU`, the bias and the residual
//! add run inside the product, every intermediate value in `f32`, rounded once) for that row, see
//! [`rms_norm_linear_decode`], [`rms_norm_gate_up_swiglu_decode`] and [`linear_residual_decode`].
//! Which of the products is a choice of [`OneRowOps`] (`CHIME_CANDLE_ONE_ROW`): by default the
//! gate/up product and the head, 9 dispatches per layer of a decode step instead of 12, the set
//! that keeps the product replay of the voice worker at the transcripts of the real engine; `all`
//! fuses the input norm + QKV product and the residual adds too (6 dispatches per layer) and moves
//! a near tie of that replay. The Pinyin engine, whose steps have one row only when a beam search
//! has one beam, keeps the default policy (off), so that its numbers do not depend on how many
//! beams are alive. The guards are the same as for every other row count (`bf16`, the safety of
//! the norm product, adapters, kernels that do not cover the shape).
//!
//! The three attention ops are not part of that policy: each has a process wide switch of its own
//! (an environment variable read once, or a setter) so that a benchmark can alternate the composed
//! and the fused code in one process. Kernels that need `unsafe` would live here, with a `SAFETY`
//! comment and a test.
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

use std::sync::{
    OnceLock,
    atomic::{AtomicU32, Ordering},
};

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
/// restriction unnecessary. A request in the environment (`CHIME_CANDLE_FUSION` set to anything)
/// is taken literally on every GPU, for measurements.
#[must_use]
pub fn residual_fusion_allowed(device: &Device) -> bool {
    residual_decision(explicit_fusion(), has_accelerators(device))
}

/// [`residual_fusion_allowed`] from its two answers: the environment named the fusions, and the GPU
/// has the accelerators.
const fn residual_decision(explicit: bool, accelerators: bool) -> bool {
    explicit || accelerators
}

/// Which products of ONE row the decode variants fuse ([`rms_norm_linear_decode`] and the others,
/// the head of the voice decoder), and on which GPUs: the value of `CHIME_CANDLE_ONE_ROW`.
///
/// Unset, empty, `1`, `on`, `default` or `true`: [`Self::DEFAULT`], the post-attention norm +
/// gate/up product + `silu(gate) * up` of every layer, and the final norm + head. `all`:
/// [`Self::ALL`], every product, the residual add on every GPU (the matrix-vector kernel of one row
/// is the same on all of them, and the reason for which [`residual_fusion_allowed`] keeps the
/// residual of more rows composed on the GPUs without the accelerators, the near ties of the beam
/// search of the Pinyin model, is not one of a greedy decode). `0`, `off`, `none` or `false`: none.
/// `nax`: every product, the residual add only on the GPUs with the accelerators like the products
/// of more rows. A comma separated list of `norm_linear`, `gate_up`, `residual`, `head` (and `nax`)
/// fuses only the products it names: an A/B switch per product, for the measurements that say
/// which fused epilogue moves a greedy decision.
///
/// Why the default is not `all`: with the input norm + QKV product or the residual adds fused, the
/// product replay of the voice worker (14 clips in 3 styles against the transcripts of the real
/// engine, `oracle/voice/worker_driver.py product`) moves one clip of the Pro pack with the
/// acoustic adapter (`zh_tech_01`, a near tie of the greedy decode, in all three styles: 39 of 42
/// transcripts). The composed products and the gate/up + head subset keep all 42, and the 0.6B and
/// the Pro pack are 42 of 42 with every product fused. What moves the tie is not the single
/// rounding of the epilogue (a kernel that rounds the product to `f16` before the residual add
/// moves it as well), presumably the order in which the kernel adds the products of a row. The
/// default is the set that keeps the gate; `all` has three dispatches per layer fewer, a faster
/// step and the moved tie.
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
    /// The residual add of one row is fused on every GPU (else like the products of more rows).
    pub residual_everywhere: bool,
}

impl OneRowOps {
    /// The products that keep the product replay of the voice worker at the transcripts of the real
    /// engine on all three packs (see the type): the gate/up product of every layer and the head.
    /// 9 dispatches per layer of a decode step instead of 12.
    pub const DEFAULT: Self = Self {
        norm_linear: false,
        gate_up: true,
        residual: false,
        head: true,
        residual_everywhere: true,
    };

    /// Every product, the residual add on every GPU: 6 dispatches per layer, and the near tie of
    /// the Pro pack with the acoustic adapter that the replay moves (see the type).
    pub const ALL: Self = Self {
        norm_linear: true,
        gate_up: true,
        residual: true,
        head: true,
        residual_everywhere: true,
    };

    /// No product of one row.
    pub const NONE: Self = Self {
        norm_linear: false,
        gate_up: false,
        residual: false,
        head: false,
        residual_everywhere: true,
    };

    /// Whether any product of one row is fused.
    #[must_use]
    pub const fn any(&self) -> bool {
        self.norm_linear || self.gate_up || self.residual || self.head
    }

    /// Parses the value of `CHIME_CANDLE_ONE_ROW` (see the type).
    #[must_use]
    pub fn parse(value: &str) -> Self {
        let v = value.trim().to_ascii_lowercase();
        match v.as_str() {
            "" | "1" | "on" | "default" | "true" => Self::DEFAULT,
            "all" => Self::ALL,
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
                    residual_everywhere: !has("nax"),
                }
            }
        }
    }
}

impl Default for OneRowOps {
    /// [`Self::DEFAULT`].
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl OneRowOps {
    const fn bits(self) -> u32 {
        (self.norm_linear as u32)
            | (self.gate_up as u32) << 1
            | (self.residual as u32) << 2
            | (self.head as u32) << 3
            | (self.residual_everywhere as u32) << 4
            | 1 << 31
    }

    const fn from_bits(bits: u32) -> Self {
        Self {
            norm_linear: bits & 1 != 0,
            gate_up: bits & 2 != 0,
            residual: bits & 4 != 0,
            head: bits & 8 != 0,
            residual_everywhere: bits & 16 != 0,
        }
    }
}

/// The products of one row in force: the environment, read once per process, until
/// [`set_one_row_ops`] says otherwise.
#[must_use]
pub fn one_row_ops() -> OneRowOps {
    let bits = ONE_ROW_OPS.load(Ordering::Relaxed);
    if bits != 0 {
        return OneRowOps::from_bits(bits);
    }
    let ops =
        std::env::var("CHIME_CANDLE_ONE_ROW").map_or(OneRowOps::DEFAULT, |v| OneRowOps::parse(&v));
    // (a race between two first calls stores the same value)
    ONE_ROW_OPS.store(ops.bits(), Ordering::Relaxed);
    ops
}

/// Chooses the products of one row for the whole process from now on (tests and benchmarks that
/// compare the subsets in one process; the layers read the choice at every step).
pub fn set_one_row_ops(ops: OneRowOps) {
    ONE_ROW_OPS.store(ops.bits(), Ordering::Relaxed);
}

/// The products of one row in force, as bits (`1 << 31` set once the environment was read).
static ONE_ROW_OPS: AtomicU32 = AtomicU32::new(0);

/// Whether the residual add of a product of ONE row is fused on every GPU
/// ([`OneRowOps::residual_everywhere`]).
#[must_use]
pub fn one_row_residual_everywhere() -> bool {
    one_row_ops().residual_everywhere
}

/// Whether `CHIME_CANDLE_FUSION` is set (read once per process).
fn explicit_fusion() -> bool {
    static EXPLICIT: OnceLock<bool> = OnceLock::new();
    *EXPLICIT.get_or_init(|| std::env::var_os("CHIME_CANDLE_FUSION").is_some())
}

/// Whether `device` is a GPU that the kernels for the neural accelerators run on.
#[cfg(target_vendor = "apple")]
fn has_accelerators(device: &Device) -> bool {
    device
        .as_metal_device()
        .is_ok_and(|metal| candle_metal_kernels::nax_supported(metal.device()))
}

/// Non-Apple builds have no GPU.
#[cfg(not(target_vendor = "apple"))]
fn has_accelerators(_device: &Device) -> bool {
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
/// projection and a norm weight of another type than `f16` are not fused at all (the answer is
/// `false`: the composed code runs); a bound that is not finite is no bound. This is a property of
/// the parameters, read once when the layer loads: the f16 packs of Chime are 26 to 38 times inside
/// the limit (largest bound times norm weight: 620 for the Pinyin pack, 548 and 430 for the
/// decoders of the voice 0.6B and Pro packs; norm weights up to 192, decoded weights of a few
/// units).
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
        let values = t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        Ok(if values.iter().all(|v| v.is_finite()) {
            values
                .iter()
                .fold(0.0, |m, v| f64::max(m, f64::from(*v).abs()))
        } else {
            f64::INFINITY
        })
    };
    let levels = f64::from((1u32 << w.bits().min(31)) - 1);
    let weight_bound = largest(w.scales())? * levels + largest(w.biases())?;
    // (an infinite bound times a zero is a NaN, which compares false)
    Ok(weight_bound * largest(norm_weight)? <= NORM_PRODUCT_LIMIT)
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
    /// The products of ONE row are fused as well, with the matrix-vector kernel of the decode step
    /// (see the [module documentation](self)): what an engine that decodes a single sequence asks
    /// for ([`Self::decode`]). Without it a product of one row is the composed code, whatever the
    /// other fields say: the ranges of [`FusedRows`] start at two rows or more.
    pub one_row: bool,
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
            one_row: false,
        }
    }

    /// No fusion: the composed kit code (the reference of the fused ops).
    #[must_use]
    pub const fn none() -> Self {
        Self {
            norm_linear: false,
            gate_up: false,
            residual: false,
            one_row: false,
        }
    }

    /// This policy with the products of one row fused too (or not: `on == false`).
    #[must_use]
    pub const fn with_one_row(self, on: bool) -> Self {
        Self {
            one_row: on,
            ..self
        }
    }

    /// The policy of an engine that decodes a single sequence token by token (the voice decoder):
    /// [`Self::default`] (the environment's choice of fusions) with the products of one row fused
    /// as `CHIME_CANDLE_ONE_ROW` says ([`OneRowOps::DEFAULT`] when it is not set: the gate/up
    /// product and the head; `all`: every product; `0`: none).
    #[must_use]
    pub fn decode() -> Self {
        Self {
            one_row: one_row_ops().any(),
            ..Self::default()
        }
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
                    one_row: has("one_row"),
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

    use std::sync::{Mutex, MutexGuard, PoisonError};

    use super::{OneRowOps, one_row_ops, set_one_row_ops};
    use crate::{
        device::{
            DType, Device, Tensor,
            testing::{noise, tensor, to_f32},
        },
        loader::RawTensors,
        quant::{AffineQTensor, Linear, QuantSpec},
    };

    /// The products of one row held at one choice while it lives ([`force_one_row_ops`]).
    pub(crate) struct OneRowGuard {
        before: OneRowOps,
        _alone: MutexGuard<'static, ()>,
    }

    impl Drop for OneRowGuard {
        fn drop(&mut self) {
            // (before the lock is released: the fields drop after this)
            set_one_row_ops(self.before);
        }
    }

    /// Makes `ops` the products of one row of the process until the guard is dropped, and keeps
    /// every other test that takes a guard out meanwhile. The choice is process wide
    /// ([`set_one_row_ops`]) and the tests of a binary run on several threads: a test whose outcome
    /// depends on it (it fuses a product of one row to look at the kernel, or counts the dispatches
    /// of a step) takes a guard first, so that neither the default of the environment nor another
    /// test's choice decides what it runs. Only one guard per test: a second one would wait for the
    /// first.
    pub(crate) fn force_one_row_ops(ops: OneRowOps) -> OneRowGuard {
        static ALONE: Mutex<()> = Mutex::new(());
        let alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
        let before = one_row_ops();
        set_one_row_ops(ops);
        OneRowGuard {
            before,
            _alone: alone,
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
        FusedRows, FusionPolicy, Rows, gate_up_swiglu, linear_gelu, linear_residual,
        norm_product_is_safe, rms_norm_gate_up_swiglu, rms_norm_linear, testing,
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

    /// The residual add is fused where the GPU has the accelerators or the environment asks for it
    /// by name, and nowhere else (the CPU has no accelerators).
    #[test]
    fn the_residual_add_is_fused_on_the_accelerators_or_on_request() {
        use super::{has_accelerators, residual_decision};
        assert!(residual_decision(false, true));
        assert!(residual_decision(true, false));
        assert!(residual_decision(true, true));
        assert!(!residual_decision(false, false));
        assert!(!has_accelerators(&crate::device::Device::Cpu));
    }

    #[test]
    fn the_products_of_one_row_parse_the_environment_value() {
        use super::OneRowOps;
        for on in ["", "1", " On ", "DEFAULT", "true"] {
            assert_eq!(OneRowOps::parse(on), OneRowOps::DEFAULT, "{on:?}");
        }
        for all in ["all", " ALL "] {
            assert_eq!(OneRowOps::parse(all), OneRowOps::ALL, "{all:?}");
        }
        for off in ["0", "off", "None", "false"] {
            assert_eq!(OneRowOps::parse(off), OneRowOps::NONE, "{off:?}");
            assert!(!OneRowOps::parse(off).any());
        }
        let nax = OneRowOps::parse("nax");
        assert!(nax.norm_linear && nax.gate_up && nax.residual && nax.head);
        assert!(!nax.residual_everywhere);
        let some = OneRowOps::parse("gate_up, head");
        assert!(!some.norm_linear && some.gate_up && !some.residual && some.head);
        assert!(some.residual_everywhere && some.any());
        let some = OneRowOps::parse("residual,nax,bogus");
        assert!(!some.norm_linear && !some.gate_up && some.residual && !some.head);
        assert!(!some.residual_everywhere);
        // a list that names nothing known fuses nothing
        assert!(!OneRowOps::parse("bogus").any());
    }

    /// The products of one row that a process fuses when `CHIME_CANDLE_ONE_ROW` does not say are
    /// the set that keeps the product replay of the voice worker at the transcripts of the real
    /// engine on the three packs, the Pro pack with the acoustic adapter included (42 of 42, on a
    /// GPU with the accelerators): the gate/up product and the head. The input norm + QKV product
    /// and the residual adds move a near tie of that pack (39 of 42), so they are asked for by
    /// name (`all`). A change of this set needs that replay on the three packs.
    #[test]
    fn the_default_products_of_one_row_are_the_set_that_keeps_the_replay() {
        use super::OneRowOps;
        let default = OneRowOps::DEFAULT;
        assert_eq!(OneRowOps::default(), default);
        assert_eq!(default, OneRowOps::parse("gate_up,head"));
        assert!(default.gate_up && default.head);
        assert!(!default.norm_linear && !default.residual);
        assert!(default.residual_everywhere && default.any());
        // every product is the opt-in, and it is more than the default
        let all = OneRowOps::ALL;
        assert!(all.norm_linear && all.gate_up && all.residual && all.head);
        assert_ne!(all, default);
    }

    #[test]
    fn the_policy_of_a_decoder_fuses_the_row_when_a_product_is_asked_for() {
        use super::{OneRowOps, testing::force_one_row_ops};
        let _guard = force_one_row_ops(OneRowOps::DEFAULT);
        assert!(FusionPolicy::decode().one_row, "the default products");
        super::set_one_row_ops(OneRowOps::ALL);
        assert!(FusionPolicy::decode().one_row, "every product");
        super::set_one_row_ops(OneRowOps::NONE);
        assert!(
            !FusionPolicy::decode().one_row,
            "no product: the composed layers"
        );
        assert_eq!(
            FusionPolicy::decode().with_one_row(false),
            FusionPolicy::default().with_one_row(false),
            "the rest of the policy is the environment's"
        );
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
                one_row: false
            }
        );
        assert_eq!(FusionPolicy::parse("bogus"), FusionPolicy::none());
        // the products of one row are a switch of their own: never part of "all"
        assert!(!FusionPolicy::all().one_row && !FusionPolicy::none().one_row);
        assert!(!FusionPolicy::parse("all").one_row && !FusionPolicy::parse("1").one_row);
        assert_eq!(
            FusionPolicy::parse("all,one_row"),
            FusionPolicy::all().with_one_row(true)
        );
        assert_eq!(
            FusionPolicy::parse("residual, one_row"),
            FusionPolicy {
                residual: true,
                one_row: true,
                ..FusionPolicy::none()
            }
        );
    }
}
