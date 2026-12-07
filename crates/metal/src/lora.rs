//! Multi-LoRA sidecar loader packing all per-layer low-rank `(lora_A, lora_B)` FP16 matrices into
//! one `MetalBuffer` per mounted adapter (`clade:RFC-66` Stage 2).

use std::{fs, path::Path};

use half::{bf16, f16};
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};

use crate::{
    buffer::{ARENA_ALIGN, MetalBuffer, StorageMode},
    context::MetalContext,
    error::{MetalError, Result},
    loader::WeightSpan,
};

/// One low-rank `(A [rank, in_dim], B [out_dim, rank])` FP16 projection inside an adapter arena.
#[derive(Debug, Clone, Copy)]
pub struct MetalLoraPair {
    /// `lora_A` `[rank, in_dim]` in FP16.
    pub a_mat: WeightSpan,
    /// `lora_B` `[out_dim, rank]` in FP16.
    pub b_mat: WeightSpan,
    /// Adapter rank (`R`, e.g. `8`).
    pub rank: u32,
    /// Input hidden dimension (`K`).
    pub in_dim: u32,
    /// Output projection dimension (`N`).
    pub out_dim: u32,
}

/// Optional per-projection `LoRA` pairs for one Transformer layer.
#[derive(Debug, Default, Clone, Copy)]
pub struct MetalLoraLayer {
    /// Query projection (`q_proj`).
    pub q: Option<MetalLoraPair>,
    /// Key projection (`k_proj`).
    pub k: Option<MetalLoraPair>,
    /// Value projection (`v_proj`).
    pub v: Option<MetalLoraPair>,
    /// Output projection (`o_proj`).
    pub o: Option<MetalLoraPair>,
    /// MLP gate projection (`gate_proj`).
    pub gate: Option<MetalLoraPair>,
    /// MLP up projection (`up_proj`).
    pub up: Option<MetalLoraPair>,
    /// MLP down projection (`down_proj`).
    pub down: Option<MetalLoraPair>,
}

impl MetalLoraLayer {
    /// Returns `true` if either `gate` or `up` carries a `LoRA` delta on this layer.
    #[must_use]
    pub const fn has_gate_or_up(&self) -> bool {
        self.gate.is_some() || self.up.is_some()
    }
}

/// Hot-mounted low-rank adapter backed by one contiguous FP16 `MetalBuffer`.
#[derive(Debug)]
pub struct MetalLoraAdapter {
    /// Unique adapter identifier (e.g. `"tech-developer"`, `"classics-poetry"`).
    pub id: String,
    /// Unified FP16 Metal buffer holding all `lora_A` and `lora_B` weights for this adapter.
    pub arena: MetalBuffer,
    /// Per-layer projection spans (`len == num_hidden_layers`).
    pub layers: Vec<MetalLoraLayer>,
}

struct OwnedArenaBuilder {
    chunks: Vec<(usize, Vec<u8>)>,
    cursor: usize,
}

impl OwnedArenaBuilder {
    const fn new() -> Self {
        Self {
            chunks: Vec::new(),
            cursor: 0,
        }
    }

    fn push_bytes(&mut self, bytes: Vec<u8>) -> WeightSpan {
        let offset = (self.cursor + (ARENA_ALIGN - 1)) & !(ARENA_ALIGN - 1);
        let len = bytes.len();
        self.chunks.push((offset, bytes));
        self.cursor = offset + len.max(16);
        WeightSpan { offset, len }
    }

    fn build(self, ctx: &MetalContext) -> Result<MetalBuffer> {
        let mut buf = ctx.alloc_buffer(self.cursor.max(16), StorageMode::Shared)?;
        for (offset, bytes) in self.chunks {
            buf.write_bytes(offset, &bytes)?;
        }
        Ok(buf)
    }
}

fn tensor_to_f16_bytes(st: &SafeTensors<'_>, name: &str) -> Result<Option<(Vec<usize>, Vec<u8>)>> {
    let Ok(view) = st.tensor(name) else {
        return Ok(None);
    };
    let shape = view.shape().to_vec();
    let bytes = match view.dtype() {
        Dtype::F16 => view.data().to_vec(),
        Dtype::BF16 => {
            let mut out = Vec::with_capacity(view.data().len());
            for &chunk in view.data().as_chunks::<2>().0 {
                let v = bf16::from_le_bytes(chunk).to_f32();
                out.extend_from_slice(&f16::from_f32(v).to_le_bytes());
            }
            out
        }
        Dtype::F32 => {
            let mut out = Vec::with_capacity(view.data().len() / 2);
            for &chunk in view.data().as_chunks::<4>().0 {
                let v = f32::from_le_bytes(chunk);
                out.extend_from_slice(&f16::from_f32(v).to_le_bytes());
            }
            out
        }
        other => {
            return Err(MetalError::Weights(format!(
                "LoRA tensor `{name}` has unsupported dtype {other:?}"
            )));
        }
    };
    Ok(Some((shape, bytes)))
}

fn take_lora_pair(
    builder: &mut OwnedArenaBuilder,
    st: &SafeTensors<'_>,
    layer_prefix: &str,
    proj: &str,
) -> Result<Option<MetalLoraPair>> {
    let a_opt = tensor_to_f16_bytes(st, &format!("{layer_prefix}.{proj}.lora_A"))?.or(
        tensor_to_f16_bytes(st, &format!("{layer_prefix}.{proj}.lora_A.weight"))?,
    );
    let b_opt = tensor_to_f16_bytes(st, &format!("{layer_prefix}.{proj}.lora_B"))?.or(
        tensor_to_f16_bytes(st, &format!("{layer_prefix}.{proj}.lora_B.weight"))?,
    );

    let (Some((a_shape, a_bytes)), Some((b_shape, b_bytes))) = (a_opt, b_opt) else {
        return Ok(None);
    };
    if a_shape.len() != 2 || b_shape.len() != 2 || a_shape[0] != b_shape[1] {
        return Err(MetalError::Weights(format!(
            "invalid LoRA shapes for `{layer_prefix}.{proj}`: A={a_shape:?}, B={b_shape:?}"
        )));
    }
    let rank = u32::try_from(a_shape[0])
        .map_err(|_| MetalError::Weights("LoRA rank overflow".to_owned()))?;
    let in_dim = u32::try_from(a_shape[1])
        .map_err(|_| MetalError::Weights("LoRA in_dim overflow".to_owned()))?;
    let out_dim = u32::try_from(b_shape[0])
        .map_err(|_| MetalError::Weights("LoRA out_dim overflow".to_owned()))?;
    if rank == 0 {
        return Ok(None);
    }

    let a_mat = builder.push_bytes(a_bytes);
    let b_mat = builder.push_bytes(b_bytes);
    Ok(Some(MetalLoraPair {
        a_mat,
        b_mat,
        rank,
        in_dim,
        out_dim,
    }))
}

/// Loads a `.safetensors` Multi-LoRA adapter into one contiguous FP16 `MetalBuffer`.
///
/// # Errors
///
/// Returns [`MetalError`] if the file cannot be mapped/parsed, shapes mismatch, or layer depth
/// does not match `num_hidden_layers`.
pub fn load_lora_adapter(
    ctx: &MetalContext,
    id: &str,
    path: &Path,
    num_hidden_layers: usize,
) -> Result<MetalLoraAdapter> {
    let file = fs::File::open(path)?;
    // SAFETY: Read-only immutable LoRA `.safetensors` file on local disk.
    #[allow(unsafe_code)]
    let mmap = unsafe { Mmap::map(&file)? };
    let st = SafeTensors::deserialize(&mmap)
        .map_err(|e| MetalError::Weights(format!("invalid LoRA {}: {e}", path.display())))?;

    let mut builder = OwnedArenaBuilder::new();
    let mut layers = Vec::with_capacity(num_hidden_layers);
    let mut matched_layers = 0usize;
    let mut loaded_any = false;

    for idx in 0..num_hidden_layers {
        let prefix = format!("model.layers.{idx}");
        let q = take_lora_pair(&mut builder, &st, &prefix, "self_attn.q_proj")?;
        let k = take_lora_pair(&mut builder, &st, &prefix, "self_attn.k_proj")?;
        let v = take_lora_pair(&mut builder, &st, &prefix, "self_attn.v_proj")?;
        let o = take_lora_pair(&mut builder, &st, &prefix, "self_attn.o_proj")?;
        let gate = take_lora_pair(&mut builder, &st, &prefix, "mlp.gate_proj")?;
        let up = take_lora_pair(&mut builder, &st, &prefix, "mlp.up_proj")?;
        let down = take_lora_pair(&mut builder, &st, &prefix, "mlp.down_proj")?;

        let has_any = q.is_some()
            || k.is_some()
            || v.is_some()
            || o.is_some()
            || gate.is_some()
            || up.is_some()
            || down.is_some();
        if has_any {
            loaded_any = true;
            matched_layers += 1;
        }
        layers.push(MetalLoraLayer {
            q,
            k,
            v,
            o,
            gate,
            up,
            down,
        });
    }

    if !loaded_any {
        return Err(MetalError::Weights(format!(
            "no valid model.layers.* lora_A/lora_B tensors found in {}",
            path.display()
        )));
    }

    let has_extra_layers = st.names().iter().any(|name| {
        name.strip_prefix("model.layers.")
            .and_then(|rest| rest.split('.').next())
            .and_then(|n| n.parse::<usize>().ok())
            .is_some_and(|idx| idx >= num_hidden_layers)
    });
    if num_hidden_layers >= 4 && (matched_layers != num_hidden_layers || has_extra_layers) {
        return Err(MetalError::Weights(format!(
            "incompatible LoRA layer depth in {} (matched {matched_layers}/{num_hidden_layers}, \
             extra_layers={has_extra_layers})",
            path.display()
        )));
    }

    let arena = builder.build(ctx)?;
    Ok(MetalLoraAdapter {
        id: id.to_owned(),
        arena,
        layers,
    })
}
