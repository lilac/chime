// Chime portable native Apple Metal 3.1 compute shaders (`clade:RFC-66`).
//
// Strictly compiled with `-std=metal3.1 -mmacosx-version-min=14.0` so the embedded AOT library
// runs identically across Apple M1/M2/M3/M4/M5 and macOS 14/15/26 with zero MLX dependency.
// All accumulations (RMSNorm, quantized dot products, attention softmax, SNLM logits) run in FP32
// while activations, KV cache, and group scales/biases match Chime's native FP16 safetensors.

#include <metal_stdlib>
#include <metal_simdgroup>

using namespace metal;

struct EmbedParams {
    uint M;
    uint hidden;
    uint G;
    uint vocab_size;
};

struct NormParams {
    uint M;
    uint D;
    float eps;
};

struct QuantParams {
    uint M;
    uint N;
    uint K;
    uint G;
    uint add_residual;
};

struct QkRopeParams {
    uint M;
    uint n_heads;
    uint n_kv;
    uint head_dim;
    float eps;
    float rope_theta;
};

struct PagedAttnParams {
    uint M;
    uint n_heads;
    uint n_kv;
    uint head_dim;
    uint max_seq_stride;
    float scale;
};

struct SwiGluParams {
    uint M;
    uint inter;
};

struct LoraDownParams {
    uint M;
    uint R;
    uint K;
    float scale;
};

struct LoraUpAddParams {
    uint M;
    uint N;
    uint R;
    uint out_row_stride;
    uint col_offset;
    uint col_stride;
};

struct SnlmGatherParams {
    uint M;
    uint K;
    uint hidden;
    uint G;
    uint per_row_ids;
    uint vocab_size;
    float log_z;
};

// ---------------------------------------------------------------------------
// Exact MLX affine dequantization for 8 consecutive weights at 8-aligned k_idx
// ---------------------------------------------------------------------------

template <int BITS>
inline void load_8_weights(
    const device uchar* row_bytes,
    uint k_idx,
    thread float (&w)[8]
);

template <>
inline void load_8_weights<8>(const device uchar* row_bytes, uint k_idx, thread float (&w)[8]) {
    const device uchar4* p = reinterpret_cast<const device uchar4*>(row_bytes + k_idx);
    uchar4 a = p[0];
    uchar4 b = p[1];
    w[0] = float(a.x); w[1] = float(a.y); w[2] = float(a.z); w[3] = float(a.w);
    w[4] = float(b.x); w[5] = float(b.y); w[6] = float(b.z); w[7] = float(b.w);
}

template <>
inline void load_8_weights<4>(const device uchar* row_bytes, uint k_idx, thread float (&w)[8]) {
    uint packed = *reinterpret_cast<const device uint*>(row_bytes + (k_idx >> 1));
    w[0] = float((packed      ) & 0xFu);
    w[1] = float((packed >>  4) & 0xFu);
    w[2] = float((packed >>  8) & 0xFu);
    w[3] = float((packed >> 12) & 0xFu);
    w[4] = float((packed >> 16) & 0xFu);
    w[5] = float((packed >> 20) & 0xFu);
    w[6] = float((packed >> 24) & 0xFu);
    w[7] = float((packed >> 28) & 0xFu);
}

// ---------------------------------------------------------------------------
// 1. 8-bit group-quantized embedding lookup -> FP16 [M, hidden]
// ---------------------------------------------------------------------------

kernel void embed_lookup_q8(
    const device uint* token_ids [[buffer(0)]],
    const device uchar* w_q [[buffer(1)]],
    const device half* scales [[buffer(2)]],
    const device half* biases [[buffer(3)]],
    device half* out [[buffer(4)]],
    constant EmbedParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint m = gid.y;
    if (d >= p.hidden || m >= p.M) {
        return;
    }
    uint tok = min(token_ids[m], p.vocab_size - 1);
    uint n_groups = p.hidden / p.G;
    uint g = d / p.G;
    float q = float(w_q[size_t(tok) * size_t(p.hidden) + d]);
    float sc = float(scales[size_t(tok) * size_t(n_groups) + g]);
    float bi = float(biases[size_t(tok) * size_t(n_groups) + g]);
    out[size_t(m) * size_t(p.hidden) + d] = half(fma(q, sc, bi));
}

// ---------------------------------------------------------------------------
// 2. Zero-Barrier Single-Simdgroup Vectorized FP16 RMSNorm (32 threads/row)
//    For D = 1024: each lane handles 8 x half4 (32 elements), zero shared mem / barriers!
// ---------------------------------------------------------------------------

kernel void rms_norm_f16(
    const device half* x [[buffer(0)]],
    const device half* w [[buffer(1)]],
    device half* y [[buffer(2)]],
    constant NormParams& p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint m = tg_id;
    if (m >= p.M) {
        return;
    }
    uint d4 = p.D >> 2;
    const device half4* x4 = reinterpret_cast<const device half4*>(x + size_t(m) * size_t(p.D));
    const device half4* w4 = reinterpret_cast<const device half4*>(w);
    device half4* y4 = reinterpret_cast<device half4*>(y + size_t(m) * size_t(p.D));

    float sum_sq = 0.0f;
    for (uint i = lane; i < d4; i += 32) {
        half4 v = x4[i];
        float a = float(v.x), b = float(v.y), c = float(v.z), d = float(v.w);
        sum_sq = fma(a, a, fma(b, b, fma(c, c, fma(d, d, sum_sq))));
    }
    float total = simd_sum(sum_sq);
    float inv_rms = rsqrt(total / float(p.D) + p.eps);

    for (uint i = lane; i < d4; i += 32) {
        half4 v = x4[i];
        half4 wi = w4[i];
        y4[i] = half4(
            half(float(v.x) * inv_rms * float(wi.x)),
            half(float(v.y) * inv_rms * float(wi.y)),
            half(float(v.z) * inv_rms * float(wi.z)),
            half(float(v.w) * inv_rms * float(wi.w))
        );
    }
}

// ---------------------------------------------------------------------------
// 3. M == 1 High-Bandwidth Affine QMV (NR = 4 or 2 rows/simdgroup, FP16 IO, FP32 acc)
//    When `FUSED_GATE_UP == true`, `w_q` rows are interleaved `[gate_0, up_0, gate_1, up_1, ...]`
//    so `lane == 0` fuses `silu(gate) * up` directly in registers (1x exp, zero intermediate write!).
// ---------------------------------------------------------------------------

template <int BITS, uint NR, bool FUSED_GATE_UP>
inline void qmv_affine_impl(
    const device half* x,
    const device uchar* w_q,
    const device half* scales,
    const device half* biases,
    device half* y,
    constant QuantParams& p,
    uint lane,
    uint sg_global
) {
    uint row0 = sg_global * NR;
    if (row0 >= p.N) {
        return;
    }

    uint K = p.K;
    uint G = p.G;
    uint n_groups = K / G;
    size_t row_stride_bytes = (size_t(K) * size_t(BITS)) >> 3;

    float acc[NR];
    const device uchar* w_rows[NR];
    const device half* s_rows[NR];
    const device half* b_rows[NR];
    #pragma clang loop unroll(full)
    for (uint r = 0; r < NR; ++r) {
        acc[r] = 0.0f;
        uint row = min(row0 + r, p.N - 1);
        w_rows[r] = w_q + size_t(row) * row_stride_bytes;
        s_rows[r] = scales + size_t(row) * size_t(n_groups);
        b_rows[r] = biases + size_t(row) * size_t(n_groups);
    }

    for (uint k_base = 0; k_base < K; k_base += 256) {
        uint k_idx = k_base + lane * 8;
        if (k_idx < K) {
            const device half4* xp = reinterpret_cast<const device half4*>(x + k_idx);
            half4 x0 = xp[0];
            half4 x1 = xp[1];
            float xv0 = float(x0.x), xv1 = float(x0.y), xv2 = float(x0.z), xv3 = float(x0.w);
            float xv4 = float(x1.x), xv5 = float(x1.y), xv6 = float(x1.z), xv7 = float(x1.w);
            float x_sum = (xv0 + xv1) + (xv2 + xv3) + (xv4 + xv5) + (xv6 + xv7);
            uint g_idx = k_idx / G;

            #pragma clang loop unroll(full)
            for (uint r = 0; r < NR; ++r) {
                float wv[8];
                load_8_weights<BITS>(w_rows[r], k_idx, wv);
                float dot = fma(wv[0], xv0,
                            fma(wv[1], xv1,
                            fma(wv[2], xv2,
                            fma(wv[3], xv3,
                            fma(wv[4], xv4,
                            fma(wv[5], xv5,
                            fma(wv[6], xv6, wv[7] * xv7)))))));
                float sc = float(s_rows[r][g_idx]);
                float bi = float(b_rows[r][g_idx]);
                acc[r] = fma(dot, sc, fma(x_sum, bi, acc[r]));
            }
        }
    }

    if (FUSED_GATE_UP) {
        #pragma clang loop unroll(full)
        for (uint r = 0; r < NR; r += 2) {
            float g = simd_sum(acc[r]);
            float u = simd_sum(acc[r + 1]);
            if (lane == 0 && (row0 + r + 1) < p.N) {
                float silu_g = g / (1.0f + exp(-g));
                y[(row0 + r) >> 1] = half(silu_g * u);
            }
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint r = 0; r < NR; ++r) {
            float total = simd_sum(acc[r]);
            if (lane == 0 && (row0 + r) < p.N) {
                if (p.add_residual != 0) {
                    y[row0 + r] = half(float(y[row0 + r]) + total);
                } else {
                    y[row0 + r] = half(total);
                }
            }
        }
    }
}

kernel void qmv_affine_4b(
    const device half* x [[buffer(0)]],
    const device uchar* w_q [[buffer(1)]],
    const device half* scales [[buffer(2)]],
    const device half* biases [[buffer(3)]],
    device half* y [[buffer(4)]],
    constant QuantParams& p [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 gid [[thread_position_in_grid]]
) {
    qmv_affine_impl<4, 4, false>(x, w_q, scales, biases, y, p, lane, gid.y);
}

kernel void qmv_narrow_4b(
    const device half* x [[buffer(0)]],
    const device uchar* w_q [[buffer(1)]],
    const device half* scales [[buffer(2)]],
    const device half* biases [[buffer(3)]],
    device half* y [[buffer(4)]],
    constant QuantParams& p [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 gid [[thread_position_in_grid]]
) {
    qmv_affine_impl<4, 2, false>(x, w_q, scales, biases, y, p, lane, gid.y);
}

kernel void qmv_gate_up_swiglu_4b(
    const device half* x [[buffer(0)]],
    const device uchar* w_q [[buffer(1)]],
    const device half* scales [[buffer(2)]],
    const device half* biases [[buffer(3)]],
    device half* y [[buffer(4)]],
    constant QuantParams& p [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 gid [[thread_position_in_grid]]
) {
    qmv_affine_impl<4, 4, true>(x, w_q, scales, biases, y, p, lane, gid.y);
}

kernel void qmv_affine_8b(
    const device half* x [[buffer(0)]],
    const device uchar* w_q [[buffer(1)]],
    const device half* scales [[buffer(2)]],
    const device half* biases [[buffer(3)]],
    device half* y [[buffer(4)]],
    constant QuantParams& p [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 gid [[thread_position_in_grid]]
) {
    qmv_affine_impl<8, 4, false>(x, w_q, scales, biases, y, p, lane, gid.y);
}

// ---------------------------------------------------------------------------
// 4. Zero-Spill Compile-Time Specialized Multi-Row Affine QMM (`M_FIXED in 2..=8`)
//    Unrolls `M_FIXED` at compile time so every accumulator stays 100% in hardware registers
//    (zero thread-local stack spill!) while reading each 4-bit/8-bit weight row ONCE across all
//    `M_FIXED` beam rows. When `FUSED_GATE_UP == true`, each simdgroup computes `(gate, up)` in
//    `acc[0][m]` / `acc[1][m]` and writes `silu(gate) * up` directly (1x exp, zero extra pass!).
// ---------------------------------------------------------------------------

template <int BITS, uint M_FIXED, uint NR, bool FUSED_GATE_UP>
inline void qmm_fixed_impl(
    const device half* x,
    const device uchar* w_q,
    const device half* scales,
    const device half* biases,
    device half* y,
    constant QuantParams& p,
    uint lane,
    uint sg_row_id,
    uint m_tile
) {
    uint row0 = sg_row_id * NR;
    uint m0 = m_tile * M_FIXED;
    if (row0 >= p.N || m0 >= p.M) {
        return;
    }
    uint K = p.K;
    uint G = p.G;
    uint n_groups = K / G;
    size_t row_stride_bytes = (size_t(K) * size_t(BITS)) >> 3;

    const device uchar* w_rows[NR];
    const device half* s_rows[NR];
    const device half* b_rows[NR];
    float acc[NR][M_FIXED];
    #pragma clang loop unroll(full)
    for (uint r = 0; r < NR; ++r) {
        uint row = min(row0 + r, p.N - 1);
        w_rows[r] = w_q + size_t(row) * row_stride_bytes;
        s_rows[r] = scales + size_t(row) * size_t(n_groups);
        b_rows[r] = biases + size_t(row) * size_t(n_groups);
        #pragma clang loop unroll(full)
        for (uint m = 0; m < M_FIXED; ++m) {
            acc[r][m] = 0.0f;
        }
    }

    for (uint k_base = 0; k_base < K; k_base += 256) {
        uint k_idx = k_base + lane * 8;
        if (k_idx < K) {
            uint g_idx = k_idx / G;
            float wv[NR][8];
            float sc[NR];
            float bi[NR];
            #pragma clang loop unroll(full)
            for (uint r = 0; r < NR; ++r) {
                load_8_weights<BITS>(w_rows[r], k_idx, wv[r]);
                sc[r] = float(s_rows[r][g_idx]);
                bi[r] = float(b_rows[r][g_idx]);
            }

            // Stream one beam row `m` at a time from L1-resident `x` so registers stay < 40!
            #pragma clang loop unroll(full)
            for (uint m = 0; m < M_FIXED; ++m) {
                uint m_abs = min(m0 + m, p.M - 1);
                const device half4* xp = reinterpret_cast<const device half4*>(
                    x + size_t(m_abs) * size_t(K) + k_idx
                );
                half4 h0 = xp[0];
                half4 h1 = xp[1];
                float xv0 = float(h0.x), xv1 = float(h0.y), xv2 = float(h0.z), xv3 = float(h0.w);
                float xv4 = float(h1.x), xv5 = float(h1.y), xv6 = float(h1.z), xv7 = float(h1.w);
                float x_sum = (xv0 + xv1) + (xv2 + xv3) + (xv4 + xv5) + (xv6 + xv7);

                #pragma clang loop unroll(full)
                for (uint r = 0; r < NR; ++r) {
                    float dot = fma(wv[r][0], xv0,
                                fma(wv[r][1], xv1,
                                fma(wv[r][2], xv2,
                                fma(wv[r][3], xv3,
                                fma(wv[r][4], xv4,
                                fma(wv[r][5], xv5,
                                fma(wv[r][6], xv6, wv[r][7] * xv7)))))));
                    acc[r][m] = fma(dot, sc[r], fma(x_sum, bi[r], acc[r][m]));
                }
            }
        }
    }

    if (FUSED_GATE_UP) {
        uint out_inter = p.N >> 1;
        #pragma clang loop unroll(full)
        for (uint r = 0; r < NR; r += 2) {
            if ((row0 + r + 1) < p.N) {
                uint col = (row0 + r) >> 1;
                #pragma clang loop unroll(full)
                for (uint m = 0; m < M_FIXED; ++m) {
                    float g = simd_sum(acc[r][m]);
                    float u = simd_sum(acc[r + 1][m]);
                    if (lane == 0 && (m0 + m) < p.M) {
                        float silu_g = g / (1.0f + exp(-g));
                        y[size_t(m0 + m) * size_t(out_inter) + col] = half(silu_g * u);
                    }
                }
            }
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint r = 0; r < NR; ++r) {
            if ((row0 + r) < p.N) {
                #pragma clang loop unroll(full)
                for (uint m = 0; m < M_FIXED; ++m) {
                    float total = simd_sum(acc[r][m]);
                    if (lane == 0 && (m0 + m) < p.M) {
                        size_t dst = size_t(m0 + m) * size_t(p.N) + (row0 + r);
                        if (p.add_residual != 0) {
                            y[dst] = half(float(y[dst]) + total);
                        } else {
                            y[dst] = half(total);
                        }
                    }
                }
            }
        }
    }
}

#define DEFINE_QMM_FIXED(M_VAL, NR_VAL, BITS)                                      \
    kernel void qmm_m##M_VAL##_##BITS##b(                                          \
        const device half* x [[buffer(0)]],                                        \
        const device uchar* w_q [[buffer(1)]],                                     \
        const device half* scales [[buffer(2)]],                                   \
        const device half* biases [[buffer(3)]],                                   \
        device half* y [[buffer(4)]],                                              \
        constant QuantParams& p [[buffer(5)]],                                     \
        uint lane [[thread_index_in_simdgroup]],                                   \
        uint3 gid [[thread_position_in_grid]]                                      \
    ) {                                                                            \
        qmm_fixed_impl<BITS, M_VAL, NR_VAL, false>(x, w_q, scales, biases, y, p, lane, gid.y, gid.z); \
    }

#define DEFINE_QMM_GATE_UP(M_VAL, NR_VAL)                                          \
    kernel void qmm_gate_up_m##M_VAL##_4b(                                         \
        const device half* x [[buffer(0)]],                                        \
        const device uchar* w_q [[buffer(1)]],                                     \
        const device half* scales [[buffer(2)]],                                   \
        const device half* biases [[buffer(3)]],                                   \
        device half* y [[buffer(4)]],                                              \
        constant QuantParams& p [[buffer(5)]],                                     \
        uint lane [[thread_index_in_simdgroup]],                                   \
        uint3 gid [[thread_position_in_grid]]                                      \
    ) {                                                                            \
        qmm_fixed_impl<4, M_VAL, NR_VAL, true>(x, w_q, scales, biases, y, p, lane, gid.y, gid.z); \
    }

DEFINE_QMM_FIXED(2, 2, 4)
DEFINE_QMM_FIXED(3, 2, 4)
DEFINE_QMM_FIXED(4, 2, 4)
DEFINE_QMM_FIXED(5, 2, 4)
DEFINE_QMM_FIXED(6, 2, 4)
DEFINE_QMM_FIXED(7, 2, 4)
DEFINE_QMM_FIXED(8, 2, 4)
DEFINE_QMM_GATE_UP(2, 2)
DEFINE_QMM_GATE_UP(3, 2)
DEFINE_QMM_GATE_UP(4, 2)
DEFINE_QMM_GATE_UP(5, 2)
DEFINE_QMM_GATE_UP(6, 2)
DEFINE_QMM_GATE_UP(7, 2)
DEFINE_QMM_GATE_UP(8, 2)
DEFINE_QMM_FIXED(2, 2, 8)
DEFINE_QMM_FIXED(3, 2, 8)
DEFINE_QMM_FIXED(4, 2, 8)
DEFINE_QMM_FIXED(5, 2, 8)
DEFINE_QMM_FIXED(6, 2, 8)
DEFINE_QMM_FIXED(7, 2, 8)
DEFINE_QMM_FIXED(8, 2, 8)

// ---------------------------------------------------------------------------
// 5. Fused QK-Norm + Neox RoPE + In-Place KV Pool Scatter
//    Grid: (n_heads + n_kv, M, 1) threadgroups, 64 threads/TG (for head_dim == 128).
// ---------------------------------------------------------------------------

kernel void qk_norm_rope_scatter_kv(
    const device half* qkv [[buffer(0)]],
    const device half* q_norm_w [[buffer(1)]],
    const device half* k_norm_w [[buffer(2)]],
    const device uint* rope_offsets [[buffer(3)]],
    const device uint* write_slots [[buffer(4)]],
    device half* q_out [[buffer(5)]],
    device half* k_pool [[buffer(6)]],
    device half* v_pool [[buffer(7)]],
    constant QkRopeParams& p [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    uint h_idx = tg_id.x;
    uint m = tg_id.y;
    uint half_d = p.head_dim >> 1;
    if (m >= p.M || h_idx >= (p.n_heads + p.n_kv) || tid >= half_d) {
        return;
    }

    uint q_dim = p.n_heads * p.head_dim;
    uint kv_dim = p.n_kv * p.head_dim;
    uint qkv_stride = q_dim + 2 * kv_dim;
    const device half* row = qkv + size_t(m) * size_t(qkv_stride);

    bool is_q = (h_idx < p.n_heads);
    uint local_h = is_q ? h_idx : (h_idx - p.n_heads);
    const device half* src = is_q
        ? (row + size_t(local_h) * size_t(p.head_dim))
        : (row + size_t(q_dim) + size_t(local_h) * size_t(p.head_dim));
    const device half* norm_w = is_q ? q_norm_w : k_norm_w;

    float v0 = float(src[tid]);
    float v1 = float(src[tid + half_d]);
    float sq = fma(v0, v0, v1 * v1);
    sq = simd_sum(sq);

    threadgroup float sg_sq[2];
    if (lane == 0) {
        sg_sq[sg] = sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_sq = sg_sq[0] + (half_d > 32 ? sg_sq[1] : 0.0f);
    float inv_rms = rsqrt(total_sq / float(p.head_dim) + p.eps);

    float n0 = v0 * inv_rms * float(norm_w[tid]);
    float n1 = v1 * inv_rms * float(norm_w[tid + half_d]);

    // Qwen3 / MLX Neox RoPE (`traditional = false`): pair (i, i + head_dim/2).
    float pos = float(rope_offsets[m]);
    float freq_exp = -2.0f * float(tid) / float(p.head_dim);
    float angle = pos * pow(p.rope_theta, freq_exp);
    float c = cos(angle);
    float s = sin(angle);
    float r0 = n0 * c - n1 * s;
    float r1 = n1 * c + n0 * s;

    if (is_q) {
        device half* dst = q_out + (size_t(m) * size_t(p.n_heads) + size_t(local_h)) * size_t(p.head_dim);
        dst[tid] = half(r0);
        dst[tid + half_d] = half(r1);
    } else {
        uint slot = write_slots[m];
        size_t kv_off = (size_t(slot) * size_t(p.n_kv) + size_t(local_h)) * size_t(p.head_dim);
        k_pool[kv_off + tid] = half(r0);
        k_pool[kv_off + tid + half_d] = half(r1);
        const device half* v_src = row + size_t(q_dim + kv_dim) + size_t(local_h) * size_t(p.head_dim);
        v_pool[kv_off + tid] = v_src[tid];
        v_pool[kv_off + tid + half_d] = v_src[tid + half_d];
    }
}

// ---------------------------------------------------------------------------
// 6. Zero-Copy Tree-Indexed Paged GQA Attention (Online FP32 Softmax, 1 SG/head)
//    Zero pad, zero concat, zero KV copy across heterogeneous beams!
//    Grid: (n_heads, M, 1) threadgroups, 32 threads/TG (each lane owns 4 dims of head_dim=128).
// ---------------------------------------------------------------------------

kernel void paged_gqa_attn(
    const device half* q [[buffer(0)]],
    const device half* k_pool [[buffer(1)]],
    const device half* v_pool [[buffer(2)]],
    const device uint* slot_tables [[buffer(3)]],
    const device uint* seq_lens [[buffer(4)]],
    device half* out [[buffer(5)]],
    constant PagedAttnParams& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint qh = tg_id.x;
    uint m = tg_id.y;
    if (qh >= p.n_heads || m >= p.M) {
        return;
    }

    uint gqa_ratio = p.n_heads / p.n_kv;
    uint kvh = qh / gqa_ratio;
    uint seq_len = seq_lens[m];
    uint d0 = lane * 4;

    const device half4* qp = reinterpret_cast<const device half4*>(
        q + (size_t(m) * size_t(p.n_heads) + size_t(qh)) * size_t(p.head_dim) + d0
    );
    half4 qh4 = qp[0];
    float q0 = float(qh4.x), q1 = float(qh4.y), q2 = float(qh4.z), q3 = float(qh4.w);

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    const device uint* slots = slot_tables + size_t(m) * size_t(p.max_seq_stride);
    for (uint t = 0; t < seq_len; ++t) {
        uint slot = slots[t];
        size_t kv_base = (size_t(slot) * size_t(p.n_kv) + size_t(kvh)) * size_t(p.head_dim) + d0;
        half4 kh4 = *reinterpret_cast<const device half4*>(k_pool + kv_base);
        float part = fma(q0, float(kh4.x),
                     fma(q1, float(kh4.y),
                     fma(q2, float(kh4.z), q3 * float(kh4.w))));
        float score = simd_sum(part) * p.scale;

        float new_max = max(m_max, score);
        float alpha = (m_max == -INFINITY) ? 0.0f : exp(m_max - new_max);
        float beta = exp(score - new_max);
        l_sum = l_sum * alpha + beta;
        m_max = new_max;

        half4 vh4 = *reinterpret_cast<const device half4*>(v_pool + kv_base);
        o0 = fma(o0, alpha, beta * float(vh4.x));
        o1 = fma(o1, alpha, beta * float(vh4.y));
        o2 = fma(o2, alpha, beta * float(vh4.z));
        o3 = fma(o3, alpha, beta * float(vh4.w));
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    device half4* op = reinterpret_cast<device half4*>(
        out + (size_t(m) * size_t(p.n_heads) + size_t(qh)) * size_t(p.head_dim) + d0
    );
    op[0] = half4(half(o0 * inv_l), half(o1 * inv_l), half(o2 * inv_l), half(o3 * inv_l));
}

// ---------------------------------------------------------------------------
// 7. Residual Add (FP16) & Fused SwiGLU Split (FP16 -> FP16 via FP32 silu)
// ---------------------------------------------------------------------------

kernel void residual_add_f16(
    device half* x [[buffer(0)]],
    const device half* delta [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) {
        return;
    }
    x[gid] = half(float(x[gid]) + float(delta[gid]));
}

kernel void swiglu_split_f16(
    const device half* gate_up [[buffer(0)]],
    device half* out [[buffer(1)]],
    constant SwiGluParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint i = gid.x;
    uint m = gid.y;
    if (i >= p.inter || m >= p.M) {
        return;
    }
    size_t row_off = size_t(m) * size_t(p.inter * 2);
    float g = float(gate_up[row_off + i]);
    float u = float(gate_up[row_off + p.inter + i]);
    float silu_g = g / (1.0f + exp(-g));
    out[size_t(m) * size_t(p.inter) + i] = half(silu_g * u);
}

kernel void swiglu_interleaved_f16(
    const device half* gate_up_interleaved [[buffer(0)]],
    device half* out [[buffer(1)]],
    constant SwiGluParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint i = gid.x;
    uint m = gid.y;
    if (i >= p.inter || m >= p.M) {
        return;
    }
    size_t row_off = size_t(m) * size_t(p.inter * 2);
    float g = float(gate_up_interleaved[row_off + i * 2]);
    float u = float(gate_up_interleaved[row_off + i * 2 + 1]);
    float silu_g = g / (1.0f + exp(-g));
    out[size_t(m) * size_t(p.inter) + i] = half(silu_g * u);
}

kernel void copy_f16(
    const device half* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < count) {
        dst[gid] = src[gid];
    }
}

kernel void concat_pair_f16(
    const device half* a [[buffer(0)]],
    const device half* b [[buffer(1)]],
    device half* dst [[buffer(2)]],
    constant SwiGluParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint m = gid.y;
    if (d >= p.inter || m >= p.M) {
        return;
    }
    size_t src_off = size_t(m) * size_t(p.inter) + d;
    size_t dst_off = size_t(m) * size_t(p.inter * 2);
    dst[dst_off + d] = a[src_off];
    dst[dst_off + p.inter + d] = b[src_off];
}

// ---------------------------------------------------------------------------
// 7b. Low-Rank Multi-LoRA (`low[m, r] = scale * dot(x[m], A[r])`, `y += low @ B^T`)
//     Grid for `lora_down_f16`: (R, M, 1) threadgroups, 32 threads/TG (1 SG per (r, m)).
//     Grid for `lora_up_add_f16`: (N, M, 1) threads.
// ---------------------------------------------------------------------------

kernel void lora_down_f16(
    const device half* x [[buffer(0)]],
    const device half* a_mat [[buffer(1)]],
    device float* low [[buffer(2)]],
    constant LoraDownParams& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint r = tg_id.x;
    uint m = tg_id.y;
    if (r >= p.R || m >= p.M) {
        return;
    }
    uint k4 = p.K >> 2;
    const device half4* x4 = reinterpret_cast<const device half4*>(x + size_t(m) * size_t(p.K));
    const device half4* a4 = reinterpret_cast<const device half4*>(a_mat + size_t(r) * size_t(p.K));
    float acc = 0.0f;
    for (uint i = lane; i < k4; i += 32) {
        half4 xv = x4[i];
        half4 av = a4[i];
        acc = fma(float(xv.x), float(av.x),
              fma(float(xv.y), float(av.y),
              fma(float(xv.z), float(av.z),
              fma(float(xv.w), float(av.w), acc))));
    }
    float total = simd_sum(acc);
    if (lane == 0) {
        low[size_t(m) * size_t(p.R) + r] = total * p.scale;
    }
}

kernel void lora_up_add_f16(
    const device float* low [[buffer(0)]],
    const device half* b_mat [[buffer(1)]],
    device half* y [[buffer(2)]],
    constant LoraUpAddParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint n = gid.x;
    uint m = gid.y;
    if (n >= p.N || m >= p.M) {
        return;
    }
    const device float* low_row = low + size_t(m) * size_t(p.R);
    const device half* b_row = b_mat + size_t(n) * size_t(p.R);
    float acc = 0.0f;
    for (uint r = 0; r < p.R; ++r) {
        acc = fma(low_row[r], float(b_row[r]), acc);
    }
    size_t dst = size_t(m) * size_t(p.out_row_stride) + size_t(p.col_offset) + size_t(n) * size_t(p.col_stride);
    y[dst] = half(float(y[dst]) + acc);
}

// ---------------------------------------------------------------------------
// 8. SNLM Sparse 8-bit Tied LM-Head Gather (zero 36K full-vocab materialization!)
//    Computes `out[m, k] = dot(h_norm[m], dequant_q8(embed[tok_id])) - log_z` in FP32.
//    Grid: (K, M, 1) threadgroups, 32 threads/TG (1 simdgroup per (m, k)).
// ---------------------------------------------------------------------------

kernel void snlm_gather_q8(
    const device half* h_norm [[buffer(0)]],
    const device uint* gather_ids [[buffer(1)]],
    const device uchar* w_q [[buffer(2)]],
    const device half* scales [[buffer(3)]],
    const device half* biases [[buffer(4)]],
    device float* out_lps [[buffer(5)]],
    constant SnlmGatherParams& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint k_slot = tg_id.x;
    uint m = tg_id.y;
    if (k_slot >= p.K || m >= p.M) {
        return;
    }
    uint id_idx = (p.per_row_ids != 0) ? (m * p.K + k_slot) : k_slot;
    uint tok = min(gather_ids[id_idx], p.vocab_size - 1);

    uint H = p.hidden;
    uint G = p.G;
    uint n_groups = H / G;
    const device half* h_row = h_norm + size_t(m) * size_t(H);
    const device uchar* w_row = w_q + size_t(tok) * size_t(H);
    const device half* s_row = scales + size_t(tok) * size_t(n_groups);
    const device half* b_row = biases + size_t(tok) * size_t(n_groups);

    float acc = 0.0f;
    for (uint k_base = 0; k_base < H; k_base += 256) {
        uint k_idx = k_base + lane * 8;
        if (k_idx < H) {
            const device half4* hp = reinterpret_cast<const device half4*>(h_row + k_idx);
            half4 h0 = hp[0];
            half4 h1 = hp[1];
            float hv0 = float(h0.x), hv1 = float(h0.y), hv2 = float(h0.z), hv3 = float(h0.w);
            float hv4 = float(h1.x), hv5 = float(h1.y), hv6 = float(h1.z), hv7 = float(h1.w);
            float h_sum = (hv0 + hv1) + (hv2 + hv3) + (hv4 + hv5) + (hv6 + hv7);
            uint g_idx = k_idx / G;

            float wv[8];
            load_8_weights<8>(w_row, k_idx, wv);
            float dot = fma(wv[0], hv0,
                        fma(wv[1], hv1,
                        fma(wv[2], hv2,
                        fma(wv[3], hv3,
                        fma(wv[4], hv4,
                        fma(wv[5], hv5,
                        fma(wv[6], hv6, wv[7] * hv7)))))));
            float sc = float(s_row[g_idx]);
            float bi = float(b_row[g_idx]);
            acc = fma(dot, sc, fma(h_sum, bi, acc));
        }
    }

    float logit = simd_sum(acc);
    if (lane == 0) {
        out_lps[size_t(m) * size_t(p.K) + k_slot] = logit - p.log_z;
    }
}
