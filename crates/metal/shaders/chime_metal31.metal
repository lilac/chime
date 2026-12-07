// Chime portable native Apple Metal 3.1 compute shaders (`clade:RFC-66`).
//
// Strictly compiled with `-std=metal3.1 -mmacosx-version-min=14.0` so the embedded AOT library
// runs identically across Apple M1/M2/M3/M4/M5 and macOS 14/15/26 with zero MLX dependency.
// All accumulations (RMSNorm, quantized dot products, attention softmax, SNLM logits) run in FP32
// while activations, KV cache, and group scales/biases match Chime's native FP16 safetensors.

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>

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
    uint has_qk_norm;
};

struct ArgmaxParams {
    uint M;
    uint N;
    uint num_blocks;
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

template <>
inline void load_8_weights<3>(const device uchar* row_bytes, uint k_idx, thread float (&w)[8]) {
    size_t off = (size_t(k_idx) * 3u) >> 3;
    uint pk = uint(row_bytes[off])
            | (uint(row_bytes[off + 1u]) << 8)
            | (uint(row_bytes[off + 2u]) << 16);
    w[0] = float((pk      ) & 0x7u);
    w[1] = float((pk >>  3) & 0x7u);
    w[2] = float((pk >>  6) & 0x7u);
    w[3] = float((pk >>  9) & 0x7u);
    w[4] = float((pk >> 12) & 0x7u);
    w[5] = float((pk >> 15) & 0x7u);
    w[6] = float((pk >> 18) & 0x7u);
    w[7] = float((pk >> 21) & 0x7u);
}

template <>
inline void load_8_weights<6>(const device uchar* row_bytes, uint k_idx, thread float (&w)[8]) {
    size_t off = (size_t(k_idx) * 6u) >> 3;
    uint pk0 = uint(row_bytes[off])
             | (uint(row_bytes[off + 1u]) << 8)
             | (uint(row_bytes[off + 2u]) << 16);
    uint pk1 = uint(row_bytes[off + 3u])
             | (uint(row_bytes[off + 4u]) << 8)
             | (uint(row_bytes[off + 5u]) << 16);
    w[0] = float((pk0      ) & 0x3Fu);
    w[1] = float((pk0 >>  6) & 0x3Fu);
    w[2] = float((pk0 >> 12) & 0x3Fu);
    w[3] = float((pk0 >> 18) & 0x3Fu);
    w[4] = float((pk1      ) & 0x3Fu);
    w[5] = float((pk1 >>  6) & 0x3Fu);
    w[6] = float((pk1 >> 12) & 0x3Fu);
    w[7] = float((pk1 >> 18) & 0x3Fu);
}

// ---------------------------------------------------------------------------
// 1. 4-bit & 8-bit group-quantized embedding lookup -> FP16 [M, hidden]
// ---------------------------------------------------------------------------

kernel void embed_lookup_q4(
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
    size_t row_bytes = size_t(p.hidden >> 1);
    uchar packed = w_q[size_t(tok) * row_bytes + (d >> 1)];
    float q = float((packed >> ((d & 1u) * 4u)) & 0xFu);
    float sc = float(scales[size_t(tok) * size_t(n_groups) + g]);
    float bi = float(biases[size_t(tok) * size_t(n_groups) + g]);
    out[size_t(m) * size_t(p.hidden) + d] = half(fma(q, sc, bi));
}

kernel void embed_lookup_q6(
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
    size_t row_bytes = (size_t(p.hidden) * 6u) >> 3;
    uint bit_off = d * 6u;
    size_t byte_off = size_t(tok) * row_bytes + (bit_off >> 3);
    uint bit_in_byte = bit_off & 7u;
    uint word = uint(w_q[byte_off]) | (uint(w_q[byte_off + 1u]) << 8);
    float q = float((word >> bit_in_byte) & 0x3Fu);
    float sc = float(scales[size_t(tok) * size_t(n_groups) + g]);
    float bi = float(biases[size_t(tok) * size_t(n_groups) + g]);
    out[size_t(m) * size_t(p.hidden) + d] = half(fma(q, sc, bi));
}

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

    for (uint k_base = 0; k_base < K; k_base += 512) {
        uint k_idx = k_base + lane * 16;
        if (k_idx + 15 < K) {
            const device half4* xp = reinterpret_cast<const device half4*>(x + k_idx);
            half4 h0 = xp[0];
            half4 h1 = xp[1];
            half4 h2 = xp[2];
            half4 h3 = xp[3];
            float xv0 = float(h0.x), xv1 = float(h0.y), xv2 = float(h0.z), xv3 = float(h0.w);
            float xv4 = float(h1.x), xv5 = float(h1.y), xv6 = float(h1.z), xv7 = float(h1.w);
            float xv8 = float(h2.x), xv9 = float(h2.y), xv10 = float(h2.z), xv11 = float(h2.w);
            float xv12 = float(h3.x), xv13 = float(h3.y), xv14 = float(h3.z), xv15 = float(h3.w);
            float x_sum = ((xv0 + xv1) + (xv2 + xv3)) + ((xv4 + xv5) + (xv6 + xv7))
                        + ((xv8 + xv9) + (xv10 + xv11)) + ((xv12 + xv13) + (xv14 + xv15));
            uint g_idx = k_idx / G;

            #pragma clang loop unroll(full)
            for (uint r = 0; r < NR; ++r) {
                float w0[8];
                float w1[8];
                load_8_weights<BITS>(w_rows[r], k_idx, w0);
                load_8_weights<BITS>(w_rows[r], k_idx + 8, w1);
                float dot0 = fma(w0[0], xv0,
                             fma(w0[1], xv1,
                             fma(w0[2], xv2,
                             fma(w0[3], xv3,
                             fma(w0[4], xv4,
                             fma(w0[5], xv5,
                             fma(w0[6], xv6, w0[7] * xv7)))))));
                float dot1 = fma(w1[0], xv8,
                             fma(w1[1], xv9,
                             fma(w1[2], xv10,
                             fma(w1[3], xv11,
                             fma(w1[4], xv12,
                             fma(w1[5], xv13,
                             fma(w1[6], xv14, w1[7] * xv15)))))));
                float sc = float(s_rows[r][g_idx]);
                float bi = float(b_rows[r][g_idx]);
                acc[r] = fma(dot0 + dot1, sc, fma(x_sum, bi, acc[r]));
            }
        } else if (k_idx < K) {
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

kernel void qmv_affine_3b(
    const device half* x [[buffer(0)]],
    const device uchar* w_q [[buffer(1)]],
    const device half* scales [[buffer(2)]],
    const device half* biases [[buffer(3)]],
    device half* y [[buffer(4)]],
    constant QuantParams& p [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 gid [[thread_position_in_grid]]
) {
    qmv_affine_impl<3, 4, false>(x, w_q, scales, biases, y, p, lane, gid.y);
}

kernel void qmv_gate_up_swiglu_3b(
    const device half* x [[buffer(0)]],
    const device uchar* w_q [[buffer(1)]],
    const device half* scales [[buffer(2)]],
    const device half* biases [[buffer(3)]],
    device half* y [[buffer(4)]],
    constant QuantParams& p [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 gid [[thread_position_in_grid]]
) {
    qmv_affine_impl<3, 4, true>(x, w_q, scales, biases, y, p, lane, gid.y);
}

kernel void qmv_affine_6b(
    const device half* x [[buffer(0)]],
    const device uchar* w_q [[buffer(1)]],
    const device half* scales [[buffer(2)]],
    const device half* biases [[buffer(3)]],
    device half* y [[buffer(4)]],
    constant QuantParams& p [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 gid [[thread_position_in_grid]]
) {
    qmv_affine_impl<6, 4, false>(x, w_q, scales, biases, y, p, lane, gid.y);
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
// 4b. Hardware `simdgroup_half8x8` Tiled 4-bit QMM (`BM=32, BN=32, BK=64`)
//     Reads each 4-bit weight row ONCE across 32 input rows and executes on Apple Silicon
//     hardware matrix units (M1–M5 Metal 3.1). Used for `M >= 8` prefill, PLD, and Bidir.
//     Grid: (ceil(N/32), ceil(M/32), 1) threadgroups, 128 threads/TG (4 simdgroups).
// ---------------------------------------------------------------------------

kernel void qmm_tiled_4b(
    const device half* x [[buffer(0)]],
    const device uchar* w_q [[buffer(1)]],
    const device half* scales [[buffer(2)]],
    const device half* biases [[buffer(3)]],
    device half* y [[buffer(4)]],
    constant QuantParams& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    uint n0 = tg_id.x * 32u;
    uint m0 = tg_id.y * 32u;
    if (n0 >= p.N || m0 >= p.M) {
        return;
    }

    uint K = p.K;
    uint G = p.G;
    uint n_groups = K / G;
    size_t row_stride_bytes = size_t(K) >> 1;

    // Padded shared tiles to eliminate bank conflicts (10.75 KiB total / TG).
    threadgroup half A_tile[32][72];
    threadgroup half B_tile[64][40];
    threadgroup float C_stage[4][64];

    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint row_local = tid >> 2;       // 0..31
    uint k_chunk = (tid & 3u) << 4;  // 0, 16, 32, 48
    uint m_abs_load = m0 + row_local;
    uint n_abs_load = n0 + row_local;

    uint sg_m = (sg >> 1) * 16u;
    uint sg_n = (sg & 1u) * 16u;

    for (uint k_base = 0; k_base < K; k_base += 64u) {
        uint k_abs = k_base + k_chunk;

        // 1. Cooperative load of A_tile[32][64] (16 halfs per thread)
        if (m_abs_load < p.M && k_abs < K) {
            const device half4* xp = reinterpret_cast<const device half4*>(
                x + size_t(m_abs_load) * size_t(K) + k_abs
            );
            threadgroup half4* ap = reinterpret_cast<threadgroup half4*>(
                &A_tile[row_local][k_chunk]
            );
            ap[0] = xp[0];
            ap[1] = xp[1];
            ap[2] = xp[2];
            ap[3] = xp[3];
        } else {
            threadgroup half4* ap = reinterpret_cast<threadgroup half4*>(
                &A_tile[row_local][k_chunk]
            );
            ap[0] = half4(0.0h);
            ap[1] = half4(0.0h);
            ap[2] = half4(0.0h);
            ap[3] = half4(0.0h);
        }

        // 2. Cooperative dequantize of B_tile[64][32] transposed (`B_tile[k][n]`)
        if (n_abs_load < p.N && k_abs < K) {
            uint g_idx = k_abs / G;
            float sc = float(scales[size_t(n_abs_load) * size_t(n_groups) + g_idx]);
            float bi = float(biases[size_t(n_abs_load) * size_t(n_groups) + g_idx]);
            const device uint2* wp = reinterpret_cast<const device uint2*>(
                w_q + size_t(n_abs_load) * row_stride_bytes + (k_abs >> 1)
            );
            uint2 pk = wp[0];
            uint p0 = pk.x;
            uint p1 = pk.y;
            B_tile[k_chunk +  0][row_local] = half(fma(float((p0      ) & 0xFu), sc, bi));
            B_tile[k_chunk +  1][row_local] = half(fma(float((p0 >>  4) & 0xFu), sc, bi));
            B_tile[k_chunk +  2][row_local] = half(fma(float((p0 >>  8) & 0xFu), sc, bi));
            B_tile[k_chunk +  3][row_local] = half(fma(float((p0 >> 12) & 0xFu), sc, bi));
            B_tile[k_chunk +  4][row_local] = half(fma(float((p0 >> 16) & 0xFu), sc, bi));
            B_tile[k_chunk +  5][row_local] = half(fma(float((p0 >> 20) & 0xFu), sc, bi));
            B_tile[k_chunk +  6][row_local] = half(fma(float((p0 >> 24) & 0xFu), sc, bi));
            B_tile[k_chunk +  7][row_local] = half(fma(float((p0 >> 28) & 0xFu), sc, bi));
            B_tile[k_chunk +  8][row_local] = half(fma(float((p1      ) & 0xFu), sc, bi));
            B_tile[k_chunk +  9][row_local] = half(fma(float((p1 >>  4) & 0xFu), sc, bi));
            B_tile[k_chunk + 10][row_local] = half(fma(float((p1 >>  8) & 0xFu), sc, bi));
            B_tile[k_chunk + 11][row_local] = half(fma(float((p1 >> 12) & 0xFu), sc, bi));
            B_tile[k_chunk + 12][row_local] = half(fma(float((p1 >> 16) & 0xFu), sc, bi));
            B_tile[k_chunk + 13][row_local] = half(fma(float((p1 >> 20) & 0xFu), sc, bi));
            B_tile[k_chunk + 14][row_local] = half(fma(float((p1 >> 24) & 0xFu), sc, bi));
            B_tile[k_chunk + 15][row_local] = half(fma(float((p1 >> 28) & 0xFu), sc, bi));
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 16u; ++j) {
                B_tile[k_chunk + j][row_local] = 0.0h;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Hardware 8x8 simdgroup matrix multiply-accumulate across BK=64
        #pragma clang loop unroll(full)
        for (uint ks = 0; ks < 64u; ks += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &A_tile[sg_m + 0u][ks], 72);
            simdgroup_load(a1, &A_tile[sg_m + 8u][ks], 72);
            simdgroup_load(b0, &B_tile[ks][sg_n + 0u], 40);
            simdgroup_load(b1, &B_tile[ks][sg_n + 8u], 40);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 4. Bounds-checked store of 4 x (8x8) tiles with optional residual add
    simdgroup_float8x8 tiles[4] = { c00, c01, c10, c11 };
    uint tile_m[4] = { sg_m, sg_m, sg_m + 8u, sg_m + 8u };
    uint tile_n[4] = { sg_n, sg_n + 8u, sg_n, sg_n + 8u };

    #pragma clang loop unroll(full)
    for (uint t = 0; t < 4u; ++t) {
        simdgroup_store(tiles[t], &C_stage[sg][0], 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = lane; idx < 64u; idx += 32u) {
            uint dm = idx >> 3;
            uint dn = idx & 7u;
            uint gm = m0 + tile_m[t] + dm;
            uint gn = n0 + tile_n[t] + dn;
            if (gm < p.M && gn < p.N) {
                size_t dst = size_t(gm) * size_t(p.N) + size_t(gn);
                float val = C_stage[sg][idx];
                if (p.add_residual != 0) {
                    y[dst] = half(float(y[dst]) + val);
                } else {
                    y[dst] = half(val);
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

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
    float n0 = v0;
    float n1 = v1;
    if (p.has_qk_norm != 0) {
        float sq = fma(v0, v0, v1 * v1);
        sq = simd_sum(sq);

        threadgroup float sg_sq[2];
        if (lane == 0) {
            sg_sq[sg] = sq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total_sq = sg_sq[0] + (half_d > 32 ? sg_sq[1] : 0.0f);
        float inv_rms = rsqrt(total_sq / float(p.head_dim) + p.eps);

        n0 = v0 * inv_rms * float(norm_w[tid]);
        n1 = v1 * inv_rms * float(norm_w[tid + half_d]);
    }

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
    bool active_lane = (d0 < p.head_dim);

    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    if (active_lane) {
        const device half4* qp = reinterpret_cast<const device half4*>(
            q + (size_t(m) * size_t(p.n_heads) + size_t(qh)) * size_t(p.head_dim) + d0
        );
        half4 qh4 = qp[0];
        q0 = float(qh4.x); q1 = float(qh4.y); q2 = float(qh4.z); q3 = float(qh4.w);
    }

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    const device uint* slots = slot_tables + size_t(m) * size_t(p.max_seq_stride);
    for (uint t = 0; t < seq_len; ++t) {
        uint slot = slots[t];
        float part = 0.0f;
        half4 vh4 = half4(0.0h);
        if (active_lane) {
            size_t kv_base = (size_t(slot) * size_t(p.n_kv) + size_t(kvh)) * size_t(p.head_dim) + d0;
            half4 kh4 = *reinterpret_cast<const device half4*>(k_pool + kv_base);
            part = fma(q0, float(kh4.x),
                   fma(q1, float(kh4.y),
                   fma(q2, float(kh4.z), q3 * float(kh4.w))));
            vh4 = *reinterpret_cast<const device half4*>(v_pool + kv_base);
        }
        float score = simd_sum(part) * p.scale;

        float new_max = max(m_max, score);
        float alpha = (m_max == -INFINITY) ? 0.0f : exp(m_max - new_max);
        float beta = exp(score - new_max);
        l_sum = l_sum * alpha + beta;
        m_max = new_max;

        if (active_lane) {
            o0 = fma(o0, alpha, beta * float(vh4.x));
            o1 = fma(o1, alpha, beta * float(vh4.y));
            o2 = fma(o2, alpha, beta * float(vh4.z));
            o3 = fma(o3, alpha, beta * float(vh4.w));
        }
    }

    if (active_lane) {
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        device half4* op = reinterpret_cast<device half4*>(
            out + (size_t(m) * size_t(p.n_heads) + size_t(qh)) * size_t(p.head_dim) + d0
        );
        op[0] = half4(half(o0 * inv_l), half(o1 * inv_l), half(o2 * inv_l), half(o3 * inv_l));
    }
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

// ---------------------------------------------------------------------------
// 9. Two-Stage Parallel GPU Argmax over FP16 Logits `[M, N]` (up to 151,936+ vocab)
//    Stage 1: Grid = (num_blocks, M, 1) threadgroups, 256 threads/TG (8 simdgroups).
//    Stage 2: Grid = (1, M, 1) threadgroups, 256 threads/TG -> writes `out_ids[m]`.
// ---------------------------------------------------------------------------

kernel void argmax_f16_stage1(
    const device half* logits [[buffer(0)]],
    device float* partial_vals [[buffer(1)]],
    device uint* partial_idxs [[buffer(2)]],
    constant ArgmaxParams& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    uint block = tg_id.x;
    uint m = tg_id.y;
    if (block >= p.num_blocks || m >= p.M) {
        return;
    }
    const device half* row = logits + size_t(m) * size_t(p.N);
    uint stride = p.num_blocks * 256u;
    float best_v = -INFINITY;
    uint best_i = 0u;
    for (uint i = block * 256u + tid; i < p.N; i += stride) {
        float v = float(row[i]);
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }

    // Simdgroup reduction (deterministic lowest-index tie break)
    for (ushort offset = 16; offset > 0; offset >>= 1) {
        float other_v = simd_shuffle_down(best_v, offset);
        uint other_i = simd_shuffle_down(best_i, offset);
        if (other_v > best_v || (other_v == best_v && other_i < best_i)) {
            best_v = other_v;
            best_i = other_i;
        }
    }

    threadgroup float sg_v[8];
    threadgroup uint sg_i[8];
    if (lane == 0) {
        sg_v[sg] = best_v;
        sg_i[sg] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float v = (lane < 8u) ? sg_v[lane] : -INFINITY;
        uint idx = (lane < 8u) ? sg_i[lane] : 0xFFFFFFFFu;
        for (ushort offset = 4; offset > 0; offset >>= 1) {
            float ov = simd_shuffle_down(v, offset);
            uint oi = simd_shuffle_down(idx, offset);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (lane == 0) {
            size_t out_off = size_t(m) * size_t(p.num_blocks) + size_t(block);
            partial_vals[out_off] = v;
            partial_idxs[out_off] = idx;
        }
    }
}

kernel void argmax_f16_stage2(
    const device float* partial_vals [[buffer(0)]],
    const device uint* partial_idxs [[buffer(1)]],
    device uint* out_ids [[buffer(2)]],
    constant ArgmaxParams& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    uint m = tg_id.y;
    if (m >= p.M) {
        return;
    }
    const device float* vals = partial_vals + size_t(m) * size_t(p.num_blocks);
    const device uint* idxs = partial_idxs + size_t(m) * size_t(p.num_blocks);
    float best_v = -INFINITY;
    uint best_i = 0xFFFFFFFFu;
    for (uint i = tid; i < p.num_blocks; i += 256u) {
        float v = vals[i];
        uint idx = idxs[i];
        if (v > best_v || (v == best_v && idx < best_i)) {
            best_v = v;
            best_i = idx;
        }
    }

    for (ushort offset = 16; offset > 0; offset >>= 1) {
        float other_v = simd_shuffle_down(best_v, offset);
        uint other_i = simd_shuffle_down(best_i, offset);
        if (other_v > best_v || (other_v == best_v && other_i < best_i)) {
            best_v = other_v;
            best_i = other_i;
        }
    }

    threadgroup float sg_v[8];
    threadgroup uint sg_i[8];
    if (lane == 0) {
        sg_v[sg] = best_v;
        sg_i[sg] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float v = (lane < 8u) ? sg_v[lane] : -INFINITY;
        uint idx = (lane < 8u) ? sg_i[lane] : 0xFFFFFFFFu;
        for (ushort offset = 4; offset > 0; offset >>= 1) {
            float ov = simd_shuffle_down(v, offset);
            uint oi = simd_shuffle_down(idx, offset);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (lane == 0) {
            out_ids[m] = idx;
        }
    }
}

// ---------------------------------------------------------------------------
// 10. Stage 3B Extensions: 3/6-bit QMM, Tiled 3/6/8-bit QMM, Dense FP16 GEMM,
//     AudioTower Conv2d/LayerNorm/Windowed-MHA, Sparse Hotword Biases & Fused Argmax+LSE
// ---------------------------------------------------------------------------

#define DEFINE_QMM_GATE_UP_3B(M_VAL, NR_VAL)                                       \
    kernel void qmm_gate_up_m##M_VAL##_3b(                                         \
        const device half* x [[buffer(0)]],                                        \
        const device uchar* w_q [[buffer(1)]],                                     \
        const device half* scales [[buffer(2)]],                                   \
        const device half* biases [[buffer(3)]],                                   \
        device half* y [[buffer(4)]],                                              \
        constant QuantParams& p [[buffer(5)]],                                     \
        uint lane [[thread_index_in_simdgroup]],                                   \
        uint3 gid [[thread_position_in_grid]]                                      \
    ) {                                                                            \
        qmm_fixed_impl<3, M_VAL, NR_VAL, true>(x, w_q, scales, biases, y, p, lane, gid.y, gid.z); \
    }

DEFINE_QMM_FIXED(2, 2, 3)
DEFINE_QMM_FIXED(3, 2, 3)
DEFINE_QMM_FIXED(4, 2, 3)
DEFINE_QMM_FIXED(5, 2, 3)
DEFINE_QMM_FIXED(6, 2, 3)
DEFINE_QMM_FIXED(7, 2, 3)
DEFINE_QMM_FIXED(8, 2, 3)
DEFINE_QMM_GATE_UP_3B(2, 2)
DEFINE_QMM_GATE_UP_3B(3, 2)
DEFINE_QMM_GATE_UP_3B(4, 2)
DEFINE_QMM_GATE_UP_3B(5, 2)
DEFINE_QMM_GATE_UP_3B(6, 2)
DEFINE_QMM_GATE_UP_3B(7, 2)
DEFINE_QMM_GATE_UP_3B(8, 2)
DEFINE_QMM_FIXED(2, 2, 6)
DEFINE_QMM_FIXED(3, 2, 6)
DEFINE_QMM_FIXED(4, 2, 6)
DEFINE_QMM_FIXED(5, 2, 6)
DEFINE_QMM_FIXED(6, 2, 6)
DEFINE_QMM_FIXED(7, 2, 6)
DEFINE_QMM_FIXED(8, 2, 6)

template <int BITS>
inline void qmm_tiled_generic_impl(
    const device half* x,
    const device uchar* w_q,
    const device half* scales,
    const device half* biases,
    device half* y,
    constant QuantParams& p,
    uint2 tg_id,
    uint tid,
    uint lane,
    uint sg,
    threadgroup half (&A_tile)[32][72],
    threadgroup half (&B_tile)[64][40],
    threadgroup float (&C_stage)[4][64]
) {
    uint n0 = tg_id.x * 32u;
    uint m0 = tg_id.y * 32u;
    if (n0 >= p.N || m0 >= p.M) {
        return;
    }

    uint K = p.K;
    uint G = p.G;
    uint n_groups = K / G;
    size_t row_stride_bytes = (size_t(K) * size_t(BITS)) >> 3;

    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint row_local = tid >> 2;
    uint k_chunk = (tid & 3u) << 4;
    uint m_abs_load = m0 + row_local;
    uint n_abs_load = n0 + row_local;

    uint sg_m = (sg >> 1) * 16u;
    uint sg_n = (sg & 1u) * 16u;

    for (uint k_base = 0; k_base < K; k_base += 64u) {
        uint k_abs = k_base + k_chunk;

        if (m_abs_load < p.M && k_abs < K) {
            const device half4* xp = reinterpret_cast<const device half4*>(
                x + size_t(m_abs_load) * size_t(K) + k_abs
            );
            threadgroup half4* ap = reinterpret_cast<threadgroup half4*>(
                &A_tile[row_local][k_chunk]
            );
            ap[0] = xp[0];
            ap[1] = xp[1];
            ap[2] = xp[2];
            ap[3] = xp[3];
        } else {
            threadgroup half4* ap = reinterpret_cast<threadgroup half4*>(
                &A_tile[row_local][k_chunk]
            );
            ap[0] = half4(0.0h);
            ap[1] = half4(0.0h);
            ap[2] = half4(0.0h);
            ap[3] = half4(0.0h);
        }

        if (n_abs_load < p.N && k_abs < K) {
            uint g_idx = k_abs / G;
            float sc = float(scales[size_t(n_abs_load) * size_t(n_groups) + g_idx]);
            float bi = float(biases[size_t(n_abs_load) * size_t(n_groups) + g_idx]);
            const device uchar* w_row = w_q + size_t(n_abs_load) * row_stride_bytes;
            float w0[8];
            float w1[8];
            load_8_weights<BITS>(w_row, k_abs, w0);
            load_8_weights<BITS>(w_row, k_abs + 8u, w1);
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 8u; ++j) {
                B_tile[k_chunk + j][row_local] = half(fma(w0[j], sc, bi));
                B_tile[k_chunk + 8u + j][row_local] = half(fma(w1[j], sc, bi));
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 16u; ++j) {
                B_tile[k_chunk + j][row_local] = 0.0h;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint ks = 0; ks < 64u; ks += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &A_tile[sg_m + 0u][ks], 72);
            simdgroup_load(a1, &A_tile[sg_m + 8u][ks], 72);
            simdgroup_load(b0, &B_tile[ks][sg_n + 0u], 40);
            simdgroup_load(b1, &B_tile[ks][sg_n + 8u], 40);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_float8x8 tiles[4] = { c00, c01, c10, c11 };
    uint tile_m[4] = { sg_m, sg_m, sg_m + 8u, sg_m + 8u };
    uint tile_n[4] = { sg_n, sg_n + 8u, sg_n, sg_n + 8u };

    #pragma clang loop unroll(full)
    for (uint t = 0; t < 4u; ++t) {
        simdgroup_store(tiles[t], &C_stage[sg][0], 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = lane; idx < 64u; idx += 32u) {
            uint dm = idx >> 3;
            uint dn = idx & 7u;
            uint gm = m0 + tile_m[t] + dm;
            uint gn = n0 + tile_n[t] + dn;
            if (gm < p.M && gn < p.N) {
                size_t dst = size_t(gm) * size_t(p.N) + size_t(gn);
                float val = C_stage[sg][idx];
                if (p.add_residual != 0) {
                    y[dst] = half(float(y[dst]) + val);
                } else {
                    y[dst] = half(val);
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void qmm_tiled_8b(
    const device half* x [[buffer(0)]],
    const device uchar* w_q [[buffer(1)]],
    const device half* scales [[buffer(2)]],
    const device half* biases [[buffer(3)]],
    device half* y [[buffer(4)]],
    constant QuantParams& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half A_tile[32][72];
    threadgroup half B_tile[64][40];
    threadgroup float C_stage[4][64];
    qmm_tiled_generic_impl<8>(x, w_q, scales, biases, y, p, tg_id, tid, lane, sg, A_tile, B_tile, C_stage);
}

kernel void qmm_tiled_3b(
    const device half* x [[buffer(0)]],
    const device uchar* w_q [[buffer(1)]],
    const device half* scales [[buffer(2)]],
    const device half* biases [[buffer(3)]],
    device half* y [[buffer(4)]],
    constant QuantParams& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half A_tile[32][72];
    threadgroup half B_tile[64][40];
    threadgroup float C_stage[4][64];
    qmm_tiled_generic_impl<3>(x, w_q, scales, biases, y, p, tg_id, tid, lane, sg, A_tile, B_tile, C_stage);
}

kernel void qmm_tiled_6b(
    const device half* x [[buffer(0)]],
    const device uchar* w_q [[buffer(1)]],
    const device half* scales [[buffer(2)]],
    const device half* biases [[buffer(3)]],
    device half* y [[buffer(4)]],
    constant QuantParams& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half A_tile[32][72];
    threadgroup half B_tile[64][40];
    threadgroup float C_stage[4][64];
    qmm_tiled_generic_impl<6>(x, w_q, scales, biases, y, p, tg_id, tid, lane, sg, A_tile, B_tile, C_stage);
}

// High-accuracy erf-based GELU (`max_err < 1.5e-7`, matches `mlx::nn::gelu` / PyTorch exact GELU).
inline float gelu_exact(float x) {
    float z = fabs(x) * 0.7071067811865475f;
    float t = 1.0f / (1.0f + 0.3275911f * z);
    float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f
               + t * (-1.453152027f + t * 1.061405429f))));
    float erf_abs = 1.0f - poly * exp(-z * z);
    float erf_x = (x >= 0.0f) ? erf_abs : -erf_abs;
    return 0.5f * x * (1.0f + erf_x);
}

struct Im2ColParams {
    uint B;
    uint H_in;
    uint W_in;
    uint C_in;
    uint H_out;
    uint W_out;
};

// Expands NHWC `[B, H_in, W_in, C_in]` with 3x3 kernel, stride=2, pad=1 into `[B*H_out*W_out, 9*C_in]`.
kernel void im2col_3x3_s2_p1_f16(
    const device half* inp [[buffer(0)]],
    device half* out [[buffer(1)]],
    constant Im2ColParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint row = gid.y;
    uint K = 9u * p.C_in;
    uint M = p.B * p.H_out * p.W_out;
    if (col >= K || row >= M) {
        return;
    }
    uint hw_out = p.H_out * p.W_out;
    uint b = row / hw_out;
    uint rem = row - b * hw_out;
    uint ho = rem / p.W_out;
    uint wo = rem - ho * p.W_out;

    uint k_idx = col / p.C_in;
    uint c = col - k_idx * p.C_in;
    uint kh = k_idx / 3u;
    uint kw = k_idx - kh * 3u;

    int hi = int(ho * 2u + kh) - 1;
    int wi = int(wo * 2u + kw) - 1;

    half val = 0.0h;
    if (hi >= 0 && hi < int(p.H_in) && wi >= 0 && wi < int(p.W_in)) {
        size_t src = (((size_t(b) * size_t(p.H_in) + size_t(hi)) * size_t(p.W_in) + size_t(wi))
                     * size_t(p.C_in)) + size_t(c);
        val = inp[src];
    }
    out[size_t(row) * size_t(K) + size_t(col)] = val;
}

struct DenseGemmParams {
    uint M;
    uint N;
    uint K;
    uint has_bias;
    uint apply_gelu;
    uint add_residual;
};

// Hardware `simdgroup_half8x8` Dense FP16 GEMM (`y = x @ W^T [+ bias] [-> gelu] [+ res]`),
// `BM=32, BN=32, BK=32`, arbitrary `M, N, K` (supports `K=9` for conv2d1 through `K=4320` for conv2d2/3).
kernel void gemm_f16_tiled(
    const device half* x [[buffer(0)]],
    const device half* w [[buffer(1)]],
    const device half* bias [[buffer(2)]],
    device half* y [[buffer(3)]],
    constant DenseGemmParams& p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    uint n0 = tg_id.x * 32u;
    uint m0 = tg_id.y * 32u;
    if (n0 >= p.N || m0 >= p.M) {
        return;
    }

    threadgroup half A_tile[32][40];
    threadgroup half B_tile[32][40];
    threadgroup float C_stage[4][64];

    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint row_local = tid >> 2;       // 0..31
    uint k_chunk = (tid & 3u) << 3;  // 0, 8, 16, 24
    uint m_abs = m0 + row_local;
    uint n_abs = n0 + row_local;
    uint sg_m = (sg >> 1) * 16u;
    uint sg_n = (sg & 1u) * 16u;

    for (uint k_base = 0; k_base < p.K; k_base += 32u) {
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 8u; ++j) {
            uint k = k_base + k_chunk + j;
            A_tile[row_local][k_chunk + j] = (m_abs < p.M && k < p.K)
                ? x[size_t(m_abs) * size_t(p.K) + size_t(k)]
                : 0.0h;
            B_tile[k_chunk + j][row_local] = (n_abs < p.N && k < p.K)
                ? w[size_t(n_abs) * size_t(p.K) + size_t(k)]
                : 0.0h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint ks = 0; ks < 32u; ks += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &A_tile[sg_m + 0u][ks], 40);
            simdgroup_load(a1, &A_tile[sg_m + 8u][ks], 40);
            simdgroup_load(b0, &B_tile[ks][sg_n + 0u], 40);
            simdgroup_load(b1, &B_tile[ks][sg_n + 8u], 40);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_float8x8 tiles[4] = { c00, c01, c10, c11 };
    uint tile_m[4] = { sg_m, sg_m, sg_m + 8u, sg_m + 8u };
    uint tile_n[4] = { sg_n, sg_n + 8u, sg_n, sg_n + 8u };

    #pragma clang loop unroll(full)
    for (uint t = 0; t < 4u; ++t) {
        simdgroup_store(tiles[t], &C_stage[sg][0], 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = lane; idx < 64u; idx += 32u) {
            uint gm = m0 + tile_m[t] + (idx >> 3);
            uint gn = n0 + tile_n[t] + (idx & 7u);
            if (gm < p.M && gn < p.N) {
                float val = C_stage[sg][idx];
                if (p.has_bias != 0) {
                    val += float(bias[gn]);
                }
                if (p.apply_gelu != 0) {
                    val = gelu_exact(val);
                }
                size_t dst = size_t(gm) * size_t(p.N) + size_t(gn);
                if (p.add_residual != 0) {
                    y[dst] = half(float(y[dst]) + val);
                } else {
                    y[dst] = half(val);
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

struct ConvReorderParams {
    uint B;
    uint F;
    uint T;
    uint C;
};

// Reorders `[B, F, T, C]` -> `[B, T, C * F]` (`transpose(0, 2, 3, 1)` + reshape).
kernel void conv_reorder_f16(
    const device half* inp [[buffer(0)]],
    device half* out [[buffer(1)]],
    constant ConvReorderParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint cf = gid.x;
    uint bt = gid.y;
    uint CF = p.C * p.F;
    uint BT = p.B * p.T;
    if (cf >= CF || bt >= BT) {
        return;
    }
    uint b = bt / p.T;
    uint t = bt - b * p.T;
    uint c = cf / p.F;
    uint f = cf - c * p.F;
    size_t src = (((size_t(b) * size_t(p.F) + size_t(f)) * size_t(p.T) + size_t(t))
                 * size_t(p.C)) + size_t(c);
    out[size_t(bt) * size_t(CF) + size_t(cf)] = inp[src];
}

struct PosEmbChunkParams {
    uint B;
    uint T;
    uint D;
    uint last_valid_t;
};

// Adds sinusoidal `pos_emb[t, d]` to `[B, T, D]` and compacts valid frames into `[total_valid, D]`.
kernel void add_pos_emb_chunks_f16(
    const device half* inp [[buffer(0)]],
    const device half* pos_emb [[buffer(1)]],
    device half* out [[buffer(2)]],
    constant PosEmbChunkParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint row = gid.y;
    uint total_rows = (p.B > 1u) ? ((p.B - 1u) * p.T + p.last_valid_t) : p.last_valid_t;
    if (d >= p.D || row >= total_rows) {
        return;
    }
    uint t = row % p.T;
    out[size_t(row) * size_t(p.D) + size_t(d)] =
        half(float(inp[size_t(row) * size_t(p.D) + size_t(d)])
           + float(pos_emb[size_t(t) * size_t(p.D) + size_t(d)]));
}

// Zero-barrier 1-SG FP16 LayerNorm (32 threads/row, FP32 mean/variance, matches `mlx::fast::layer_norm`).
kernel void layer_norm_f16(
    const device half* x [[buffer(0)]],
    const device half* w [[buffer(1)]],
    const device half* b [[buffer(2)]],
    device half* y [[buffer(3)]],
    constant NormParams& p [[buffer(4)]],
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
    const device half4* b4 = reinterpret_cast<const device half4*>(b);
    device half4* y4 = reinterpret_cast<device half4*>(y + size_t(m) * size_t(p.D));

    float sum = 0.0f;
    for (uint i = lane; i < d4; i += 32u) {
        half4 v = x4[i];
        sum += (float(v.x) + float(v.y)) + (float(v.z) + float(v.w));
    }
    float mean = simd_sum(sum) / float(p.D);

    float sq_sum = 0.0f;
    for (uint i = lane; i < d4; i += 32u) {
        half4 v = x4[i];
        float d0 = float(v.x) - mean;
        float d1 = float(v.y) - mean;
        float d2 = float(v.z) - mean;
        float d3 = float(v.w) - mean;
        sq_sum = fma(d0, d0, fma(d1, d1, fma(d2, d2, fma(d3, d3, sq_sum))));
    }
    float inv_std = rsqrt(simd_sum(sq_sum) / float(p.D) + p.eps);

    for (uint i = lane; i < d4; i += 32u) {
        half4 v = x4[i];
        half4 wi = w4[i];
        half4 bi = b4[i];
        y4[i] = half4(
            half(fma((float(v.x) - mean) * inv_std, float(wi.x), float(bi.x))),
            half(fma((float(v.y) - mean) * inv_std, float(wi.y), float(bi.y))),
            half(fma((float(v.z) - mean) * inv_std, float(wi.z), float(bi.z))),
            half(fma((float(v.w) - mean) * inv_std, float(wi.w), float(bi.w)))
        );
    }
}

struct BiasActParams {
    uint M;
    uint N;
    uint mode; // 0: y += bias, 1: y = gelu(y + bias), 2: y = res + delta + bias
};

kernel void add_bias_act_f16(
    device half* y [[buffer(0)]],
    const device half* bias [[buffer(1)]],
    const device half* delta [[buffer(2)]],
    constant BiasActParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint n = gid.x;
    uint m = gid.y;
    if (n >= p.N || m >= p.M) {
        return;
    }
    size_t idx = size_t(m) * size_t(p.N) + size_t(n);
    float b = float(bias[n]);
    if (p.mode == 0u) {
        y[idx] = half(float(y[idx]) + b);
    } else if (p.mode == 1u) {
        y[idx] = half(gelu_exact(float(y[idx]) + b));
    } else {
        y[idx] = half(float(y[idx]) + float(delta[idx]) + b);
    }
}

struct WindowedMhaParams {
    uint seq_len;
    uint n_heads;
    uint head_dim;
    uint win_size;
    float scale;
};

// Block-diagonal bidirectional multi-head self-attention for AuT AudioTower (`qkv` is `[S, 3*D]`).
// Grid: (n_heads, seq_len, 1) threadgroups, 32 threads/TG (each lane owns head_dim/32 dims: 2 for hd=64, 4 for hd=128).
kernel void windowed_mha_f16(
    const device half* qkv [[buffer(0)]],
    device half* out [[buffer(1)]],
    constant WindowedMhaParams& p [[buffer(2)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tg_id.x;
    uint m = tg_id.y;
    if (h >= p.n_heads || m >= p.seq_len) {
        return;
    }

    uint D = p.n_heads * p.head_dim;
    uint qkv_stride = 3u * D;
    uint win_start = (m / p.win_size) * p.win_size;
    uint win_end = min(win_start + p.win_size, p.seq_len);

    // Support head_dim = 64 (2 elems/lane) and head_dim = 128 (4 elems/lane)
    uint elems = p.head_dim >> 5; // 2 or 4
    uint d_off = lane * elems;

    const device half* q_ptr = qkv + size_t(m) * size_t(qkv_stride) + size_t(h * p.head_dim + d_off);
    float qv[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint e = 0; e < elems; ++e) {
        qv[e] = float(q_ptr[e]);
    }

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float ov[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    for (uint t = win_start; t < win_end; ++t) {
        const device half* row = qkv + size_t(t) * size_t(qkv_stride);
        const device half* k_ptr = row + size_t(D + h * p.head_dim + d_off);
        const device half* v_ptr = row + size_t(2u * D + h * p.head_dim + d_off);

        float part = 0.0f;
        for (uint e = 0; e < elems; ++e) {
            part = fma(qv[e], float(k_ptr[e]), part);
        }
        float score = simd_sum(part) * p.scale;

        float new_max = max(m_max, score);
        float alpha = (m_max == -INFINITY) ? 0.0f : exp(m_max - new_max);
        float beta = exp(score - new_max);
        l_sum = l_sum * alpha + beta;
        m_max = new_max;

        for (uint e = 0; e < elems; ++e) {
            ov[e] = fma(ov[e], alpha, beta * float(v_ptr[e]));
        }
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    device half* o_ptr = out + size_t(m) * size_t(D) + size_t(h * p.head_dim + d_off);
    for (uint e = 0; e < elems; ++e) {
        o_ptr[e] = half(ov[e] * inv_l);
    }
}

struct SparseBiasEntry {
    uint row;
    uint col;
    float bias;
};

struct SparseBiasParams {
    uint count;
    uint vocab_size;
};

// In-place sparse hotword logit biasing (zero dense [M, 151936] CPU alloc/upload!).
kernel void apply_sparse_biases_f16(
    device half* logits [[buffer(0)]],
    const device SparseBiasEntry* entries [[buffer(1)]],
    constant SparseBiasParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count) {
        return;
    }
    SparseBiasEntry e = entries[gid];
    if (e.col < p.vocab_size) {
        size_t idx = size_t(e.row) * size_t(p.vocab_size) + size_t(e.col);
        logits[idx] = half(float(logits[idx]) + e.bias);
    }
}

// Two-Stage Fused GPU Argmax + Exact LogSumExp -> outputs `(best_id, chosen_logprob = -ln(sum exp(x - max)))`
kernel void argmax_lse_f16_stage1(
    const device half* logits [[buffer(0)]],
    device float* partial_vals [[buffer(1)]],
    device uint* partial_idxs [[buffer(2)]],
    device float* partial_sums [[buffer(3)]],
    constant ArgmaxParams& p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    uint block = tg_id.x;
    uint m = tg_id.y;
    if (block >= p.num_blocks || m >= p.M) {
        return;
    }
    const device half* row = logits + size_t(m) * size_t(p.N);
    uint stride = p.num_blocks * 256u;
    float best_v = -INFINITY;
    uint best_i = 0xFFFFFFFFu;
    float sum_e = 0.0f;

    for (uint i = block * 256u + tid; i < p.N; i += stride) {
        float v = float(row[i]);
        if (v > best_v || (v == best_v && i < best_i)) {
            if (best_v != -INFINITY) {
                float diff = best_v - v;
                sum_e = (diff > -18.0f) ? (sum_e * exp(diff)) : 0.0f;
            }
            best_v = v;
            best_i = i;
            sum_e += 1.0f;
        } else if (best_v != -INFINITY) {
            float diff = v - best_v;
            if (diff > -18.0f) {
                sum_e += exp(diff);
            }
        }
    }

    // Simdgroup online (max, argmax, sum_exp) reduction
    for (ushort offset = 16; offset > 0; offset >>= 1) {
        float ov = simd_shuffle_down(best_v, offset);
        uint oi = simd_shuffle_down(best_i, offset);
        float os = simd_shuffle_down(sum_e, offset);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            float scale = (best_v == -INFINITY) ? 0.0f : exp(best_v - ov);
            sum_e = os + sum_e * scale;
            best_v = ov;
            best_i = oi;
        } else if (ov != -INFINITY && best_v != -INFINITY) {
            sum_e += os * exp(ov - best_v);
        }
    }

    threadgroup float sg_v[8];
    threadgroup uint sg_i[8];
    threadgroup float sg_s[8];
    if (lane == 0) {
        sg_v[sg] = best_v;
        sg_i[sg] = best_i;
        sg_s[sg] = sum_e;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float v = (lane < 8u) ? sg_v[lane] : -INFINITY;
        uint idx = (lane < 8u) ? sg_i[lane] : 0xFFFFFFFFu;
        float s = (lane < 8u) ? sg_s[lane] : 0.0f;
        for (ushort offset = 4; offset > 0; offset >>= 1) {
            float ov = simd_shuffle_down(v, offset);
            uint oi = simd_shuffle_down(idx, offset);
            float os = simd_shuffle_down(s, offset);
            if (ov > v || (ov == v && oi < idx)) {
                float scale = (v == -INFINITY) ? 0.0f : exp(v - ov);
                s = os + s * scale;
                v = ov;
                idx = oi;
            } else if (ov != -INFINITY && v != -INFINITY) {
                s += os * exp(ov - v);
            }
        }
        if (lane == 0) {
            size_t out_off = size_t(m) * size_t(p.num_blocks) + size_t(block);
            partial_vals[out_off] = v;
            partial_idxs[out_off] = idx;
            partial_sums[out_off] = s;
        }
    }
}

kernel void argmax_lse_f16_stage2(
    const device float* partial_vals [[buffer(0)]],
    const device uint* partial_idxs [[buffer(1)]],
    const device float* partial_sums [[buffer(2)]],
    device uint* out_ids [[buffer(3)]],
    device float* out_lps [[buffer(4)]],
    constant ArgmaxParams& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    uint m = tg_id.y;
    if (m >= p.M) {
        return;
    }
    const device float* vals = partial_vals + size_t(m) * size_t(p.num_blocks);
    const device uint* idxs = partial_idxs + size_t(m) * size_t(p.num_blocks);
    const device float* sums = partial_sums + size_t(m) * size_t(p.num_blocks);

    float best_v = -INFINITY;
    uint best_i = 0xFFFFFFFFu;
    float sum_e = 0.0f;
    for (uint i = tid; i < p.num_blocks; i += 256u) {
        float ov = vals[i];
        uint oi = idxs[i];
        float os = sums[i];
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            float scale = (best_v == -INFINITY) ? 0.0f : exp(best_v - ov);
            sum_e = os + sum_e * scale;
            best_v = ov;
            best_i = oi;
        } else if (ov != -INFINITY && best_v != -INFINITY) {
            sum_e += os * exp(ov - best_v);
        }
    }

    for (ushort offset = 16; offset > 0; offset >>= 1) {
        float ov = simd_shuffle_down(best_v, offset);
        uint oi = simd_shuffle_down(best_i, offset);
        float os = simd_shuffle_down(sum_e, offset);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            float scale = (best_v == -INFINITY) ? 0.0f : exp(best_v - ov);
            sum_e = os + sum_e * scale;
            best_v = ov;
            best_i = oi;
        } else if (ov != -INFINITY && best_v != -INFINITY) {
            sum_e += os * exp(ov - best_v);
        }
    }

    threadgroup float sg_v[8];
    threadgroup uint sg_i[8];
    threadgroup float sg_s[8];
    if (lane == 0) {
        sg_v[sg] = best_v;
        sg_i[sg] = best_i;
        sg_s[sg] = sum_e;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float v = (lane < 8u) ? sg_v[lane] : -INFINITY;
        uint idx = (lane < 8u) ? sg_i[lane] : 0xFFFFFFFFu;
        float s = (lane < 8u) ? sg_s[lane] : 0.0f;
        for (ushort offset = 4; offset > 0; offset >>= 1) {
            float ov = simd_shuffle_down(v, offset);
            uint oi = simd_shuffle_down(idx, offset);
            float os = simd_shuffle_down(s, offset);
            if (ov > v || (ov == v && oi < idx)) {
                float scale = (v == -INFINITY) ? 0.0f : exp(v - ov);
                s = os + s * scale;
                v = ov;
                idx = oi;
            } else if (ov != -INFINITY && v != -INFINITY) {
                s += os * exp(ov - v);
            }
        }
        if (lane == 0) {
            out_ids[m] = idx;
            out_lps[m] = (s > 0.0f) ? -log(s) : 0.0f;
        }
    }
}

struct CausalAttnParams {
    uint M;
    uint start_pos;
    uint n_heads;
    uint n_kv;
    uint head_dim;
    float scale;
};

// ---------------------------------------------------------------------------
// 11. 4-Simdgroup Split-KV Contiguous Causal GQA Attention (`FlashDecoding`)
//     Zero `slot_tables` indirection, 4x parallelism across KV sequence per head!
//     Grid: (n_heads, M, 1) threadgroups, 128 threads/TG (4 simdgroups x 32 lanes).
// ---------------------------------------------------------------------------
kernel void causal_gqa_attn_f16(
    const device half* q [[buffer(0)]],
    const device half* k_pool [[buffer(1)]],
    const device half* v_pool [[buffer(2)]],
    device half* out [[buffer(3)]],
    constant CausalAttnParams& p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    uint qh = tg_id.x;
    uint m = tg_id.y;
    if (qh >= p.n_heads || m >= p.M) {
        return;
    }

    uint gqa_ratio = p.n_heads / p.n_kv;
    uint kvh = qh / gqa_ratio;
    uint seq_len = p.start_pos + m + 1u;
    uint d0 = lane * 4u;
    bool active_lane = (d0 < p.head_dim);

    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    if (active_lane) {
        const device half4* qp = reinterpret_cast<const device half4*>(
            q + (size_t(m) * size_t(p.n_heads) + size_t(qh)) * size_t(p.head_dim) + d0
        );
        half4 qh4 = qp[0];
        q0 = float(qh4.x); q1 = float(qh4.y); q2 = float(qh4.z); q3 = float(qh4.w);
    }

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    size_t kv_stride = size_t(p.n_kv) * size_t(p.head_dim);
    size_t kv_head_off = size_t(kvh) * size_t(p.head_dim) + size_t(d0);

    for (uint t = sg; t < seq_len; t += 4u) {
        float part = 0.0f;
        half4 vh4 = half4(0.0h);
        if (active_lane) {
            size_t kv_base = size_t(t) * kv_stride + kv_head_off;
            half4 kh4 = *reinterpret_cast<const device half4*>(k_pool + kv_base);
            part = fma(q0, float(kh4.x),
                   fma(q1, float(kh4.y),
                   fma(q2, float(kh4.z), q3 * float(kh4.w))));
            vh4 = *reinterpret_cast<const device half4*>(v_pool + kv_base);
        }
        float score = simd_sum(part) * p.scale;

        float new_max = max(m_max, score);
        float alpha = (m_max == -INFINITY) ? 0.0f : exp(m_max - new_max);
        float beta = exp(score - new_max);
        l_sum = l_sum * alpha + beta;
        m_max = new_max;

        if (active_lane) {
            o0 = fma(o0, alpha, beta * float(vh4.x));
            o1 = fma(o1, alpha, beta * float(vh4.y));
            o2 = fma(o2, alpha, beta * float(vh4.z));
            o3 = fma(o3, alpha, beta * float(vh4.w));
        }
    }

    threadgroup float sg_m[4];
    threadgroup float sg_l[4];
    threadgroup float4 sg_o[4][32];

    if (lane == 0u) {
        sg_m[sg] = m_max;
        sg_l[sg] = l_sum;
    }
    sg_o[sg][lane] = float4(o0, o1, o2, o3);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u && active_lane) {
        float g_max = max(max(sg_m[0], sg_m[1]), max(sg_m[2], sg_m[3]));
        float w0 = (sg_m[0] == -INFINITY) ? 0.0f : exp(sg_m[0] - g_max);
        float w1 = (sg_m[1] == -INFINITY) ? 0.0f : exp(sg_m[1] - g_max);
        float w2 = (sg_m[2] == -INFINITY) ? 0.0f : exp(sg_m[2] - g_max);
        float w3 = (sg_m[3] == -INFINITY) ? 0.0f : exp(sg_m[3] - g_max);
        float g_l = w0 * sg_l[0] + w1 * sg_l[1] + w2 * sg_l[2] + w3 * sg_l[3];
        float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;

        float4 combined = (w0 * sg_o[0][lane] + w1 * sg_o[1][lane]
                         + w2 * sg_o[2][lane] + w3 * sg_o[3][lane]) * inv_l;
        device half4* op = reinterpret_cast<device half4*>(
            out + (size_t(m) * size_t(p.n_heads) + size_t(qh)) * size_t(p.head_dim) + d0
        );
        op[0] = half4(half(combined.x), half(combined.y), half(combined.z), half(combined.w));
    }
}
