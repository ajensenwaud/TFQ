// ============================================================================
// Apple Silicon Metal TFQ (TFP6) Deterministic GPU Converter Kernels
//
// Compiled with -fno-fast-math -fmetal-math-mode=safe
// -fmetal-math-fp32-functions=precise -ffp-contract=off for 100% SHA-256
// cross-platform bit-identity with src/converters/tfq6/tfq6_conv_kernels.cuh
// across Apple Silicon Metal, NVIDIA CUDA, and AMD ROCm/HIP!
// ============================================================================
#include <metal_stdlib>
using namespace metal;

#ifndef TF_UNROLL
#define TF_UNROLL _Pragma("clang loop unroll(full)")
#endif

constant uint TFQ6_M0[4] = {0x6A09E667u, 0xBB67AE85u, 0x3C6EF373u, 0xA54FF53Bu};
constant uint TFQ6_M1[4] = {0x510E527Fu, 0x9B05688Du, 0x1F83D9ABu, 0x5BE0CD19u};
constant uint TFQ6_SEED  = 0x9E375A5Au;
constant uint TFQ6_MASK  = 0x3FFFFu;

struct Tfq6MatParams {
    uint R;
    uint C;
};

struct Tfq6ScaleParams {
    uint n_blocks;
};

struct Tfq6EncParams {
    uint  n_tiles;
    uint  keep;      // 64 (turbo) or 128 (fast), ignored by vit18
    uint  use_hcol;
    uint  write_q;
    float unit;
    float inv_unit;
    float unit_sq;
    uint  pad0;
};

static inline float tfq6_exact_fdiv(float a, float b) {
    float y = 1.0f / b;
    float e = fma(-b, y, 1.0f);
    y = fma(y, e, y);
    float q = a * y;
    float r = fma(-b, q, a);
    q = fma(r, y, q);
    float r2 = fma(-b, q, a);
    return fma(r2, y, q);
}

static inline float tfq6_det_simd_sum(float v) {
    v = v + simd_shuffle_xor(v, 16);
    v = v + simd_shuffle_xor(v, 8);
    v = v + simd_shuffle_xor(v, 4);
    v = v + simd_shuffle_xor(v, 2);
    v = v + simd_shuffle_xor(v, 1);
    return v;
}

static inline void tfq6_fwht128_simd4(thread float4& v, ushort lane) {
    TF_UNROLL
    for (ushort d = 1; d <= 16; d <<= 1) {
        float4 o = simd_shuffle_xor(v, d);
        v = ((lane & d) == 0u) ? (v + o) : (o - v);
    }
    float a0 = v.x + v.y, b0 = v.x - v.y;
    float a1 = v.z + v.w, b1 = v.z - v.w;
    v = float4(a0 + a1, b0 + b1, a0 - a1, b0 - b1) * 0.08838834764831845f;
}

kernel void tfq6_row_fwht(
    const device float* W_in  [[buffer(0)]],
    device float* W_tmp       [[buffer(1)]],
    constant Tfq6MatParams& P [[buffer(2)]],
    uint2 gid                 [[threadgroup_position_in_grid]],
    ushort lane               [[thread_index_in_simdgroup]]
) {
    uint r = gid.y, bc = gid.x, c0 = bc * 128u;
    if (r >= P.R || c0 >= P.C) return;
    const device float* row = W_in + ulong(r) * P.C + c0;
    float4 v = float4(row[lane + 0u], row[lane + 32u], row[lane + 64u], row[lane + 96u]);
    tfq6_fwht128_simd4(v, lane);
    device float* dst = W_tmp + ulong(r) * P.C + c0;
    dst[lane +  0u] = v.x;
    dst[lane + 32u] = v.y;
    dst[lane + 64u] = v.z;
    dst[lane + 96u] = v.w;
}

kernel void tfq6_col_fwht_ss(
    const device float* W_tmp [[buffer(0)]],
    device float* W_rot       [[buffer(1)]],
    device float* col_ss      [[buffer(2)]],
    constant Tfq6MatParams& P [[buffer(3)]],
    uint2 gid                 [[threadgroup_position_in_grid]],
    ushort lane               [[thread_index_in_simdgroup]]
) {
    uint c = gid.x, br = gid.y, r0 = br * 128u;
    if (c >= P.C || r0 >= P.R) return;
    float4 v = float4(
        W_tmp[ulong(r0 + lane +  0u) * P.C + c],
        W_tmp[ulong(r0 + lane + 32u) * P.C + c],
        W_tmp[ulong(r0 + lane + 64u) * P.C + c],
        W_tmp[ulong(r0 + lane + 96u) * P.C + c]
    );
    tfq6_fwht128_simd4(v, lane);
    W_rot[ulong(r0 + lane +  0u) * P.C + c] = v.x;
    W_rot[ulong(r0 + lane + 32u) * P.C + c] = v.y;
    W_rot[ulong(r0 + lane + 64u) * P.C + c] = v.z;
    W_rot[ulong(r0 + lane + 96u) * P.C + c] = v.w;
    float ss = tfq6_det_simd_sum((v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w));
    uint bi = br * (P.C >> 7) + (c >> 7);
    if (lane == 0u) col_ss[ulong(bi) * 128ul + (c & 127u)] = ss;
}

kernel void tfq6_finalize_scales(
    const device float* col_ss   [[buffer(0)]],
    device half* scales_f16      [[buffer(1)]],
    constant Tfq6ScaleParams& SP [[buffer(2)]],
    uint bi                      [[threadgroup_position_in_grid]],
    ushort lane                  [[thread_index_in_simdgroup]]
) {
    if (bi >= SP.n_blocks) return;
    const device float* cs = col_ss + ulong(bi) * 128ul;
    float s = tfq6_det_simd_sum((cs[lane + 0u] + cs[lane + 32u]) + (cs[lane + 64u] + cs[lane + 96u]));
    if (lane == 0u) {
        if (s > 0.0f) {
            scales_f16[bi] = half(sqrt(s * (1.0f / 16384.0f) + 1e-12f));
        } else {
            scales_f16[bi] = as_type<half>(ushort(0u));
        }
    }
}

kernel void tfq6_extract_tiles(
    const device float* W_rot     [[buffer(0)]],
    const device half* scales_f16 [[buffer(1)]],
    device float* tiles_out       [[buffer(2)]],
    constant Tfq6MatParams& P     [[buffer(3)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    ushort tid                    [[thread_index_in_threadgroup]]
) {
    uint n_bc = P.C >> 7;
    uint n_br = P.R >> 7;
    uint total_tiles = n_br * n_bc * 64u;
    if (tgid >= total_tiles) return;

    uint p = uint(tid);
    uint blk_idx = tgid >> 6;
    uint t_in_blk = tgid & 63u;
    uint br = blk_idx / n_bc;
    uint bc = blk_idx - br * n_bc;
    uint tc8 = t_in_blk >> 3;
    uint tr8 = t_in_blk & 7u;

    uint out_r = p >> 4;
    uint in_c  = p & 15u;
    uint gr = br * 128u + tr8 * 16u + out_r;
    uint gc = bc * 128u + tc8 * 16u + in_c;

    float sc = float(scales_f16[blk_idx]);
    float inv_sc = (sc > 0.0f) ? tfq6_exact_fdiv(1.0f, sc) : 0.0f;
    tiles_out[ulong(tgid) * 256ul + p] = W_rot[ulong(gr) * P.C + gc] * inv_sc;
}

static inline uint tfq6_ror18_7(uint x) {
    return ((x >> 7u) | (x << 11u)) & TFQ6_MASK;
}

static inline char4 tfq6_ih4_from_AB(uint A, uint B) {
    const uint m = 0x0F0F0F0Fu;
    uint s = (A & m) + ((A >> 4) & m) + (B & m) + ((B >> 4) & m);
    return as_type<char4>((s + 0x62626262u) ^ 0x80808080u);
}

template <uint F_BITS, int A_MUL, int B_MUL>
static inline float tfq6_eval_ab_err(uint A, uint B, float4 tgt, float4 hw, float unit_sq) {
    const char4 z = tfq6_ih4_from_AB(A, B);
    const float c0 = float(z.x) * float(A_MUL);
    const float c1 = float(z.y) * float(A_MUL);
    const float c2 = float(z.z) * float(A_MUL);
    const float c3 = float(z.w) * float(A_MUL);

    float d0, d1, d2, d3;
    if (F_BITS == 0u) {
        d0 = c0 - tgt.x;
        d1 = c1 - tgt.y;
        d2 = c2 - tgt.z;
        d3 = c3 - tgt.w;
    } else {
        constexpr float nF_m1 = float((1u << F_BITS) - 1u);
        constexpr float nF_m1_half = 0.5f * nF_m1;
        constexpr float inv_2b = 0.5f / float(B_MUL ? B_MUL : 1);
        constexpr float bf = float(B_MUL);
        const float f0 = min(max(rint((tgt.x - c0) * inv_2b + nF_m1_half), 0.0f), nF_m1);
        const float f1 = min(max(rint((tgt.y - c1) * inv_2b + nF_m1_half), 0.0f), nF_m1);
        const float f2 = min(max(rint((tgt.z - c2) * inv_2b + nF_m1_half), 0.0f), nF_m1);
        const float f3 = min(max(rint((tgt.w - c3) * inv_2b + nF_m1_half), 0.0f), nF_m1);
        d0 = (c0 + bf * (2.0f * f0 - nF_m1)) - tgt.x;
        d1 = (c1 + bf * (2.0f * f1 - nF_m1)) - tgt.y;
        d2 = (c2 + bf * (2.0f * f2 - nF_m1)) - tgt.z;
        d3 = (c3 + bf * (2.0f * f3 - nF_m1)) - tgt.w;
    }
    const float e0 = hw.x * (d0 * d0);
    const float e1 = hw.y * (d1 * d1);
    const float e2 = hw.z * (d2 * d2);
    const float e3 = hw.w * (d3 * d3);
    return ((e0 + e1) + (e2 + e3)) * unit_sq;
}

template <uint F_BITS>
static inline void tfq6_pack_fine_planar(
    const threadgroup uint* s_syms, threadgroup uint* s_words, uint W_C, uint tid
) {
    if (F_BITS == 1u) {
        if (tid < 8u) {
            uint w = 0u;
            TF_UNROLL for (uint k = 0u; k < 8u; ++k) w |= s_syms[tid * 8u + k] << k;
            s_words[W_C + tid] = w;
        }
    } else if (F_BITS == 2u) {
        if (tid < 16u) {
            uint w = 0u;
            TF_UNROLL for (uint k = 0u; k < 4u; ++k) w |= s_syms[tid * 4u + k] << (k * 2u);
            s_words[W_C + tid] = w;
        }
    } else if (F_BITS == 3u) {
        if (tid < 24u) {
            uint p = tid >> 3, wi = tid & 7u;
            uint w = 0u;
            TF_UNROLL for (uint k = 0u; k < 8u; ++k) w |= ((s_syms[wi * 8u + k] >> p) & 0x01010101u) << k;
            s_words[W_C + tid] = w;
        }
    } else if (F_BITS == 4u) {
        if (tid < 32u) {
            s_words[W_C + tid] = s_syms[tid * 2u] | (s_syms[tid * 2u + 1u] << 4u);
        }
    }
}

template <uint KS_C, uint F_BITS, int A_MUL, int B_MUL>
static inline void tfq6_finalize_redecode_pack(
    const device float* tile_in,
    const threadgroup float* s_tgt,
    threadgroup uint* s_words,
    threadgroup uint* s_syms,
    threadgroup float* s_xx64,
    threadgroup float* s_xq64,
    threadgroup float* s_qq64,
    device uint* streams_out,
    device float* W_q_out,
    device float* stats_out,
    uint tgid,
    float unit,
    uint write_q,
    uint tid
) {
    constexpr uint W_C = (64u * KS_C) / 32u;
    constexpr uint W_TOT = W_C + (256u * F_BITS) / 32u;

    if (tid < 64u) {
        const uint t = tid;
        const int end_pos = int((t + 1u) * KS_C);
        uint x = 0u;
        TF_UNROLL
        for (int i = 0; i < 18; ++i) {
            const int pos = end_pos - 18 + i;
            const uint bit = (pos < 0)
                ? ((TFQ6_SEED >> uint(-1 - pos)) & 1u)
                : ((s_words[pos >> 5] >> (31 - (pos & 31))) & 1u);
            x = (x << 1) | bit;
        }
        x &= TFQ6_MASK;

        const uint ph = t & 3u;
        const char4 z = tfq6_ih4_from_AB(x * TFQ6_M0[ph], tfq6_ror18_7(x) * TFQ6_M1[ph]);
        const int c0 = int(z.x) * A_MUL;
        const int c1 = int(z.y) * A_MUL;
        const int c2 = int(z.z) * A_MUL;
        const int c3 = int(z.w) * A_MUL;

        const uint base = t * 4u;
        int q0, q1, q2, q3;
        uint f_packed = 0u;
        if (F_BITS == 0u) {
            q0 = c0; q1 = c1; q2 = c2; q3 = c3;
        } else {
            constexpr float nF_m1 = float((1u << F_BITS) - 1u);
            constexpr float nF_m1_half = 0.5f * nF_m1;
            constexpr float inv_2b = 0.5f / float(B_MUL ? B_MUL : 1);
            constexpr int nF_m1_i = int((1u << F_BITS) - 1u);
            const int f0 = int(min(max(rint((s_tgt[base + 0u] - float(c0)) * inv_2b + nF_m1_half), 0.0f), nF_m1));
            const int f1 = int(min(max(rint((s_tgt[base + 1u] - float(c1)) * inv_2b + nF_m1_half), 0.0f), nF_m1));
            const int f2 = int(min(max(rint((s_tgt[base + 2u] - float(c2)) * inv_2b + nF_m1_half), 0.0f), nF_m1));
            const int f3 = int(min(max(rint((s_tgt[base + 3u] - float(c3)) * inv_2b + nF_m1_half), 0.0f), nF_m1));
            q0 = c0 + B_MUL * (2 * f0 - nF_m1_i);
            q1 = c1 + B_MUL * (2 * f1 - nF_m1_i);
            q2 = c2 + B_MUL * (2 * f2 - nF_m1_i);
            q3 = c3 + B_MUL * (2 * f3 - nF_m1_i);
            f_packed = uint(f0) | (uint(f1) << 8u) | (uint(f2) << 16u) | (uint(f3) << 24u);
        }
        s_syms[t] = f_packed;

        const float qv0 = float(q0) * unit;
        const float qv1 = float(q1) * unit;
        const float qv2 = float(q2) * unit;
        const float qv3 = float(q3) * unit;
        if (write_q) {
            device float* tile_out = W_q_out + ulong(tgid) * 256ul;
            tile_out[base + 0u] = qv0;
            tile_out[base + 1u] = qv1;
            tile_out[base + 2u] = qv2;
            tile_out[base + 3u] = qv3;
        }
        const float xv0 = tile_in[base + 0u];
        const float xv1 = tile_in[base + 1u];
        const float xv2 = tile_in[base + 2u];
        const float xv3 = tile_in[base + 3u];
        s_xx64[t] = ((xv0 * xv0) + (xv1 * xv1)) + ((xv2 * xv2) + (xv3 * xv3));
        s_xq64[t] = ((xv0 * qv0) + (xv1 * qv1)) + ((xv2 * qv2) + (xv3 * qv3));
        s_qq64[t] = ((qv0 * qv0) + (qv1 * qv1)) + ((qv2 * qv2) + (qv3 * qv3));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (F_BITS > 0u) tfq6_pack_fine_planar<F_BITS>(s_syms, s_words, W_C, tid);
    if (tid == 64u) {
        float s = 0.0f;
        for (uint t = 0u; t < 64u; ++t) s = s + s_xx64[t];
        stats_out[ulong(tgid) * 3ul + 0ul] = s;
    } else if (tid == 128u) {
        float s = 0.0f;
        for (uint t = 0u; t < 64u; ++t) s = s + s_xq64[t];
        stats_out[ulong(tgid) * 3ul + 1ul] = s;
    } else if (tid == 192u) {
        float s = 0.0f;
        for (uint t = 0u; t < 64u; ++t) s = s + s_qq64[t];
        stats_out[ulong(tgid) * 3ul + 2ul] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < W_TOT) streams_out[ulong(tgid) * W_TOT + tid] = s_words[tid];
}

// ============================================================================
// 1. Exact 262,144-State Strength-Reduced Viterbi (L=18, <= 18 KiB TG SRAM)
// ============================================================================
template <uint KS_C, uint F_BITS, int A_MUL, int B_MUL>
kernel void tfq6_vit18_impl(
    const device float* W_in    [[buffer(0)]],
    const device float* H_col   [[buffer(1)]],
    device uchar* bp_buf        [[buffer(2)]],
    device uint* streams_out    [[buffer(3)]],
    device float* W_q_out       [[buffer(4)]],
    device float* stats_out     [[buffer(5)]],
    constant Tfq6EncParams& P   [[buffer(6)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    ushort sg                   [[simdgroup_index_in_threadgroup]],
    ushort lane                 [[thread_index_in_simdgroup]]
) {
    if (tgid >= P.n_tiles) return;

    constexpr uint L = 18u;
    constexpr uint R = 1u << (L - KS_C);       // 4096 or 1024
    constexpr uint R4 = R >> 2u;               // 1024 or 256
    constexpr uint A_CNT = 1u << KS_C;         // 64 or 256
    constexpr uint W_C = (64u * KS_C) / 32u;   // 12 or 16
    constexpr uint W_TOT = W_C + (256u * F_BITS) / 32u;
    constexpr uint SH_A = L - KS_C;            // 12 or 10
    constexpr uint SH_B = SH_A - 7u;           // 5 or 3
    constexpr uint U_SH = SH_A - KS_C;         // 6 or 2

    threadgroup half  s_M0[R];
    threadgroup half  s_M1[R];
    threadgroup float s_tgt[256];
    threadgroup float s_hcol[16];
    threadgroup uint  s_words[W_TOT];
    threadgroup uint  s_syms[64];
    threadgroup float s_red_c[8];
    threadgroup uint  s_red_s[8];
    threadgroup float s_xx64[64];
    threadgroup float s_xq64[64];
    threadgroup float s_qq64[64];

    const half INF_H = as_type<half>(ushort(0x7C00u));
    const device float* tile_in = W_in + ulong(tgid) * 256ul;
    s_tgt[tid] = tile_in[tid] * P.inv_unit;
    if (tid < 16u) s_hcol[tid] = P.use_hcol ? H_col[ulong(tgid) * 16ul + tid] : 1.0f;
    if (tid < W_TOT) s_words[tid] = 0u;

    const uint r_init = TFQ6_SEED & (R - 1u);
    for (uint r = tid; r < R; r += 256u) {
        s_M0[r] = (r == r_init) ? as_type<half>(ushort(0u)) : INF_H;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device uchar* bp = bp_buf + ulong(tgid) * (63ul * ulong(R));

    for (uint t = 0u; t < 64u; ++t) {
        const uint base = t * 4u;
        const uint c0 = base & 15u;
        const float4 tgt = float4(s_tgt[base], s_tgt[base + 1u], s_tgt[base + 2u], s_tgt[base + 3u]);
        const float4 hw  = float4(s_hcol[c0], s_hcol[c0 + 1u], s_hcol[c0 + 2u], s_hcol[c0 + 3u]);

        const uint m0 = TFQ6_M0[t & 3u];
        const uint m1 = TFQ6_M1[t & 3u];
        const uint m0_2 = m0 + m0;
        const uint m0_3 = m0_2 + m0;
        const uint b_step = m1 << 11u;
        const uint b_step2 = b_step + b_step;
        const uint b_step3 = b_step2 + b_step;
        const uint dA = m0 << SH_A;
        const uint dB = m1 << SH_B;

        threadgroup half* src = (t & 1u) ? s_M1 : s_M0;
        threadgroup half* dst = (t & 1u) ? s_M0 : s_M1;

        if (t < 63u) {
            device uchar* bp_row = bp + ulong(t) * ulong(R);
            float local_min = 1e30f;
            const bool all_finite = (t >= 2u);
            for (uint k = tid; k < R4; k += 256u) {
                const uint rn0 = k << 2u;
                const uint rn_hi = rn0 >> KS_C;
                uint Av = rn0 * m0;
                uint Bv = tfq6_ror18_7(rn0) * m1;

                float b0 = 1e30f, b1 = 1e30f, b2 = 1e30f, b3 = 1e30f;
                uint a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
                if (all_finite) {
                    for (uint a = 0u; a < A_CNT; ++a) {
                        const float pc = float(src[(a << U_SH) | rn_hi]);
                        const float c0v = pc + tfq6_eval_ab_err<F_BITS, A_MUL, B_MUL>(Av,        Bv,           tgt, hw, P.unit_sq);
                        const float c1v = pc + tfq6_eval_ab_err<F_BITS, A_MUL, B_MUL>(Av + m0,   Bv + b_step,  tgt, hw, P.unit_sq);
                        const float c2v = pc + tfq6_eval_ab_err<F_BITS, A_MUL, B_MUL>(Av + m0_2, Bv + b_step2, tgt, hw, P.unit_sq);
                        const float c3v = pc + tfq6_eval_ab_err<F_BITS, A_MUL, B_MUL>(Av + m0_3, Bv + b_step3, tgt, hw, P.unit_sq);
                        if (c0v < b0) { b0 = c0v; a0 = a; }
                        if (c1v < b1) { b1 = c1v; a1 = a; }
                        if (c2v < b2) { b2 = c2v; a2 = a; }
                        if (c3v < b3) { b3 = c3v; a3 = a; }
                        Av += dA;
                        Bv += dB;
                    }
                } else {
                    for (uint a = 0u; a < A_CNT; ++a) {
                        const float pc = float(src[(a << U_SH) | rn_hi]);
                        if (pc < 65000.0f) {
                            const float c0v = pc + tfq6_eval_ab_err<F_BITS, A_MUL, B_MUL>(Av,        Bv,           tgt, hw, P.unit_sq);
                            const float c1v = pc + tfq6_eval_ab_err<F_BITS, A_MUL, B_MUL>(Av + m0,   Bv + b_step,  tgt, hw, P.unit_sq);
                            const float c2v = pc + tfq6_eval_ab_err<F_BITS, A_MUL, B_MUL>(Av + m0_2, Bv + b_step2, tgt, hw, P.unit_sq);
                            const float c3v = pc + tfq6_eval_ab_err<F_BITS, A_MUL, B_MUL>(Av + m0_3, Bv + b_step3, tgt, hw, P.unit_sq);
                            if (c0v < b0) { b0 = c0v; a0 = a; }
                            if (c1v < b1) { b1 = c1v; a1 = a; }
                            if (c2v < b2) { b2 = c2v; a2 = a; }
                            if (c3v < b3) { b3 = c3v; a3 = a; }
                        }
                        Av += dA;
                        Bv += dB;
                    }
                }
                const half h0 = (b0 < 1e29f) ? half(min(b0, 60000.0f)) : INF_H;
                const half h1 = (b1 < 1e29f) ? half(min(b1, 60000.0f)) : INF_H;
                const half h2 = (b2 < 1e29f) ? half(min(b2, 60000.0f)) : INF_H;
                const half h3 = (b3 < 1e29f) ? half(min(b3, 60000.0f)) : INF_H;
                *(threadgroup half4*)(dst + rn0) = half4(h0, h1, h2, h3);
                *(device uchar4*)(bp_row + rn0) = uchar4(uchar(a0), uchar(a1), uchar(a2), uchar(a3));
                const float m01 = min(b0, b1);
                const float m23 = min(b2, b3);
                local_min = min(local_min, min(m01, m23));
            }
            local_min = simd_min(local_min);
            if (lane == 0u) s_red_c[sg] = local_min;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float g_min = s_red_c[0];
            TF_UNROLL for (uint g = 1u; g < 8u; ++g) g_min = min(g_min, s_red_c[g]);
            if (g_min < 1e29f) {
                const float sub = min(g_min, 60000.0f);
                for (uint rn = tid; rn < R; rn += 256u) {
                    const float v = float(dst[rn]);
                    if (v < 65000.0f) dst[rn] = half(max(0.0f, v - sub));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            float lb = 1e30f;
            uint ls = 0xFFFFFFFFu;
            for (uint k = tid; k < R4; k += 256u) {
                const uint rn0 = k << 2u;
                const uint rn_hi = rn0 >> KS_C;
                uint Av = rn0 * m0;
                uint Bv = tfq6_ror18_7(rn0) * m1;
                for (uint a = 0u; a < A_CNT; ++a) {
                    const float pc = float(src[(a << U_SH) | rn_hi]);
                    const uint s_base = (a << SH_A) | rn0;
                    const float c0v = pc + tfq6_eval_ab_err<F_BITS, A_MUL, B_MUL>(Av,        Bv,           tgt, hw, P.unit_sq);
                    const float c1v = pc + tfq6_eval_ab_err<F_BITS, A_MUL, B_MUL>(Av + m0,   Bv + b_step,  tgt, hw, P.unit_sq);
                    const float c2v = pc + tfq6_eval_ab_err<F_BITS, A_MUL, B_MUL>(Av + m0_2, Bv + b_step2, tgt, hw, P.unit_sq);
                    const float c3v = pc + tfq6_eval_ab_err<F_BITS, A_MUL, B_MUL>(Av + m0_3, Bv + b_step3, tgt, hw, P.unit_sq);
                    if (c0v < lb || (c0v == lb && (s_base + 0u) < ls)) { lb = c0v; ls = s_base + 0u; }
                    if (c1v < lb || (c1v == lb && (s_base + 1u) < ls)) { lb = c1v; ls = s_base + 1u; }
                    if (c2v < lb || (c2v == lb && (s_base + 2u) < ls)) { lb = c2v; ls = s_base + 2u; }
                    if (c3v < lb || (c3v == lb && (s_base + 3u) < ls)) { lb = c3v; ls = s_base + 3u; }
                    Av += dA;
                    Bv += dB;
                }
            }
            for (ushort d = 16u; d > 0u; d >>= 1) {
                const float oc = simd_shuffle_xor(lb, d);
                const uint os = simd_shuffle_xor(ls, d);
                if (oc < lb || (oc == lb && os < ls)) { lb = oc; ls = os; }
            }
            if (lane == 0u) { s_red_c[sg] = lb; s_red_s[sg] = ls; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float gb = s_red_c[0];
                uint gs = s_red_s[0];
                for (uint g = 1u; g < 8u; ++g) {
                    if (s_red_c[g] < gb || (s_red_c[g] == gb && s_red_s[g] < gs)) {
                        gb = s_red_c[g]; gs = s_red_s[g];
                    }
                }
                uint s = gs;
                constexpr uint SYM_MASK = (1u << KS_C) - 1u;
                for (int tt = 63; tt >= 0; --tt) {
                    s_syms[tt] = s & SYM_MASK;
                    if (tt > 0) {
                        const uint rn = s >> KS_C;
                        const uint a = uint(bp[ulong(tt - 1) * ulong(R) + rn]);
                        s = (a << SH_A) | rn;
                    }
                }
                for (uint tt = 0u; tt < 64u; ++tt) {
                    const uint sym = s_syms[tt];
                    const uint b0 = tt * KS_C;
                    for (uint b = 0u; b < KS_C; ++b) {
                        if ((sym >> (KS_C - 1u - b)) & 1u) {
                            const uint pos = b0 + b;
                            s_words[pos >> 5] |= (1u << (31u - (pos & 31u)));
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    tfq6_finalize_redecode_pack<KS_C, F_BITS, A_MUL, B_MUL>(
        tile_in, s_tgt, s_words, s_syms, s_xx64, s_xq64, s_qq64,
        streams_out, W_q_out, stats_out, tgid, P.unit, P.write_q, tid
    );
}

// ============================================================================
// 2. Fast 1-Pass Open-Start Wide-Beam (L=18, keep=128 fast / keep=64 turbo)
// ============================================================================
static inline void tfq6_bitonic_sort_512(
    threadgroup float* s_err,
    threadgroup uint*  s_state,
    threadgroup uint*  s_meta,
    uint tid
) {
    for (uint k = 2u; k <= 512u; k <<= 1) {
        for (uint j = k >> 1; j > 0u; j >>= 1) {
            const uint block_idx = tid / j;
            const uint offset    = tid % j;
            const uint i   = block_idx * (2u * j) + offset;
            const uint ixj = i + j;
            const bool asc = ((i & k) == 0u);
            const float e1 = s_err[i], e2 = s_err[ixj];
            const uint st1 = s_state[i], st2 = s_state[ixj];
            const uint m1  = s_meta[i],  m2  = s_meta[ixj];
            const bool gt = (e1 > e2) || (e1 == e2 && (st1 > st2 || (st1 == st2 && m1 > m2)));
            const bool lt = (e1 < e2) || (e1 == e2 && (st1 < st2 || (st1 == st2 && m1 < m2)));
            if ((asc && gt) || (!asc && lt)) {
                s_err[i] = e2;    s_err[ixj] = e1;
                s_state[i] = st2; s_state[ixj] = st1;
                s_meta[i] = m2;   s_meta[ixj] = m1;
            }
            if (j >= 64u || (j == 1u && k >= 64u)) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            } else {
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

template <uint KS_C, uint F_BITS, int A_MUL, int B_MUL>
kernel void tfq6_beam18_impl(
    const device float* W_in    [[buffer(0)]],
    const device float* H_col   [[buffer(1)]],
    device uint* bt_buf         [[buffer(2)]],
    device uint* streams_out    [[buffer(3)]],
    device float* W_q_out       [[buffer(4)]],
    device float* stats_out     [[buffer(5)]],
    constant Tfq6EncParams& P   [[buffer(6)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]]
) {
    if (tgid >= P.n_tiles) return;

    constexpr uint W_C = (64u * KS_C) / 32u;
    constexpr uint W_TOT = W_C + (256u * F_BITS) / 32u;
    constexpr uint N_SYM = 1u << KS_C;

    threadgroup float s_err[512];
    threadgroup uint  s_state[512];
    threadgroup uint  s_meta[512];
    threadgroup float s_cur_err[128];
    threadgroup uint  s_cur_st[128];
    threadgroup float s_tgt[256];
    threadgroup float s_hcol[16];
    threadgroup uint  s_words[W_TOT];
    threadgroup uint  s_syms[64];
    threadgroup float s_xx64[64];
    threadgroup float s_xq64[64];
    threadgroup float s_qq64[64];

    const device float* tile_in = W_in + ulong(tgid) * 256ul;
    s_tgt[tid] = tile_in[tid] * P.inv_unit;
    if (tid < 16u) s_hcol[tid] = P.use_hcol ? H_col[ulong(tgid) * 16ul + tid] : 1.0f;
    if (tid < W_TOT) s_words[tid] = 0u;
    if (tid == 0u) {
        s_cur_err[0] = 0.0f;
        s_cur_st[0]  = TFQ6_SEED & TFQ6_MASK;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device uint* bt = bt_buf + ulong(tgid) * (64ul * 128ul);
    const uint keep_c = (P.keep <= 128u) ? P.keep : 128u;
    uint n_act = 1u;

    for (uint t = 0u; t < 64u; ++t) {
        const uint base = t * 4u;
        const uint c0 = base & 15u;
        const float4 tgt = float4(s_tgt[base], s_tgt[base + 1u], s_tgt[base + 2u], s_tgt[base + 3u]);
        const float4 hw  = float4(s_hcol[c0], s_hcol[c0 + 1u], s_hcol[c0 + 2u], s_hcol[c0 + 3u]);
        const uint m0 = TFQ6_M0[t & 3u];
        const uint m1 = TFQ6_M1[t & 3u];

        const uint n_cand = n_act * N_SYM;
        if (n_cand <= 512u) {
            for (uint slot = tid; slot < 512u; slot += 256u) {
                if (slot < n_cand) {
                    const uint p = slot / N_SYM;
                    const uint sym = slot % N_SYM;
                    const uint nx = ((s_cur_st[p] << KS_C) | sym) & TFQ6_MASK;
                    const float e = s_cur_err[p] + tfq6_eval_ab_err<F_BITS, A_MUL, B_MUL>(
                        nx * m0, tfq6_ror18_7(nx) * m1, tgt, hw, P.unit_sq
                    );
                    s_err[slot] = e;
                    s_state[slot] = nx;
                    s_meta[slot] = (p << 16u) | sym;
                } else {
                    s_err[slot] = 1e30f;
                    s_state[slot] = 0xFFFFFFFFu;
                    s_meta[slot] = 0xFFFFFFFFu;
                }
            }
        } else {
            const uint t_per_p = (256u / n_act) ? (256u / n_act) : 1u;
            const uint p   = tid / t_per_p;
            const uint sub = tid % t_per_p;
            float b0_e = 1e30f, b1_e = 1e30f;
            uint b0_x = 0xFFFFFFFFu, b1_x = 0xFFFFFFFFu;
            uint b0_m = 0xFFFFFFFFu, b1_m = 0xFFFFFFFFu;
            if (p < n_act) {
                const float pe = s_cur_err[p];
                const uint px_sh = (s_cur_st[p] << KS_C) & TFQ6_MASK;
                uint Av = (px_sh + sub) * m0;
                const uint dA = t_per_p * m0;
                for (uint sym = sub; sym < N_SYM; sym += t_per_p) {
                    const uint nx = px_sh | sym;
                    const float e = pe + tfq6_eval_ab_err<F_BITS, A_MUL, B_MUL>(
                        Av, tfq6_ror18_7(nx) * m1, tgt, hw, P.unit_sq
                    );
                    if (e < b0_e) {
                        b1_e = b0_e; b1_x = b0_x; b1_m = b0_m;
                        b0_e = e;    b0_x = nx;   b0_m = (p << 16u) | sym;
                    } else if (e < b1_e) {
                        b1_e = e;    b1_x = nx;   b1_m = (p << 16u) | sym;
                    }
                    Av += dA;
                }
            }
            s_err[tid]        = b0_e; s_state[tid]        = b0_x; s_meta[tid]        = b0_m;
            s_err[tid + 256u] = b1_e; s_state[tid + 256u] = b1_x; s_meta[tid + 256u] = b1_m;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tfq6_bitonic_sort_512(s_err, s_state, s_meta, tid);

        const uint next_act = (keep_c < n_cand) ? keep_c : n_cand;
        const float e_min = s_err[0];
        if (tid < next_act) {
            s_cur_err[tid] = s_err[tid] - e_min;
            s_cur_st[tid]  = s_state[tid];
            bt[t * 128u + tid] = s_meta[tid];
        }
        n_act = next_act;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        uint cur = 0u;
        for (int t = 63; t >= 0; --t) {
            const uint meta = bt[uint(t) * 128u + cur];
            s_syms[t] = meta & 0xFFFFu;
            cur = meta >> 16u;
        }
        for (uint t = 0u; t < 64u; ++t) {
            const uint sym = s_syms[t];
            const uint b0 = t * KS_C;
            for (uint b = 0u; b < KS_C; ++b) {
                if ((sym >> (KS_C - 1u - b)) & 1u) {
                    const uint pos = b0 + b;
                    s_words[pos >> 5] |= (1u << (31u - (pos & 31u)));
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    tfq6_finalize_redecode_pack<KS_C, F_BITS, A_MUL, B_MUL>(
        tile_in, s_tgt, s_words, s_syms, s_xx64, s_xq64, s_qq64,
        streams_out, W_q_out, stats_out, tgid, P.unit, P.write_q, tid
    );
}

// Instantiate ALL 10 canonical TFQ rates (rate_x2 = 3..12 -> 1.5..6.0 bpw!)
template [[host_name("tfq6_vit18_r3")]]  [[kernel]] decltype(tfq6_vit18_impl<6u, 0u, 1, 0>) tfq6_vit18_impl<6u, 0u, 1, 0>;
template [[host_name("tfq6_vit18_r4")]]  [[kernel]] decltype(tfq6_vit18_impl<8u, 0u, 1, 0>) tfq6_vit18_impl<8u, 0u, 1, 0>;
template [[host_name("tfq6_vit18_r5")]]  [[kernel]] decltype(tfq6_vit18_impl<6u, 1u, 1, 6>) tfq6_vit18_impl<6u, 1u, 1, 6>;
template [[host_name("tfq6_vit18_r6")]]  [[kernel]] decltype(tfq6_vit18_impl<8u, 1u, 1, 5>) tfq6_vit18_impl<8u, 1u, 1, 5>;
template [[host_name("tfq6_vit18_r7")]]  [[kernel]] decltype(tfq6_vit18_impl<6u, 2u, 1, 3>) tfq6_vit18_impl<6u, 2u, 1, 3>;
template [[host_name("tfq6_vit18_r8")]]  [[kernel]] decltype(tfq6_vit18_impl<8u, 2u, 2, 5>) tfq6_vit18_impl<8u, 2u, 2, 5>;
template [[host_name("tfq6_vit18_r9")]]  [[kernel]] decltype(tfq6_vit18_impl<6u, 3u, 3, 5>) tfq6_vit18_impl<6u, 3u, 3, 5>;
template [[host_name("tfq6_vit18_r10")]] [[kernel]] decltype(tfq6_vit18_impl<8u, 3u, 3, 5>) tfq6_vit18_impl<8u, 3u, 3, 5>;
template [[host_name("tfq6_vit18_r11")]] [[kernel]] decltype(tfq6_vit18_impl<6u, 4u, 3, 2>) tfq6_vit18_impl<6u, 4u, 3, 2>;
template [[host_name("tfq6_vit18_r12")]] [[kernel]] decltype(tfq6_vit18_impl<8u, 4u, 3, 2>) tfq6_vit18_impl<8u, 4u, 3, 2>;

template [[host_name("tfq6_beam18_r3")]]  [[kernel]] decltype(tfq6_beam18_impl<6u, 0u, 1, 0>) tfq6_beam18_impl<6u, 0u, 1, 0>;
template [[host_name("tfq6_beam18_r4")]]  [[kernel]] decltype(tfq6_beam18_impl<8u, 0u, 1, 0>) tfq6_beam18_impl<8u, 0u, 1, 0>;
template [[host_name("tfq6_beam18_r5")]]  [[kernel]] decltype(tfq6_beam18_impl<6u, 1u, 1, 6>) tfq6_beam18_impl<6u, 1u, 1, 6>;
template [[host_name("tfq6_beam18_r6")]]  [[kernel]] decltype(tfq6_beam18_impl<8u, 1u, 1, 5>) tfq6_beam18_impl<8u, 1u, 1, 5>;
template [[host_name("tfq6_beam18_r7")]]  [[kernel]] decltype(tfq6_beam18_impl<6u, 2u, 1, 3>) tfq6_beam18_impl<6u, 2u, 1, 3>;
template [[host_name("tfq6_beam18_r8")]]  [[kernel]] decltype(tfq6_beam18_impl<8u, 2u, 2, 5>) tfq6_beam18_impl<8u, 2u, 2, 5>;
template [[host_name("tfq6_beam18_r9")]]  [[kernel]] decltype(tfq6_beam18_impl<6u, 3u, 3, 5>) tfq6_beam18_impl<6u, 3u, 3, 5>;
template [[host_name("tfq6_beam18_r10")]] [[kernel]] decltype(tfq6_beam18_impl<8u, 3u, 3, 5>) tfq6_beam18_impl<8u, 3u, 3, 5>;
template [[host_name("tfq6_beam18_r11")]] [[kernel]] decltype(tfq6_beam18_impl<6u, 4u, 3, 2>) tfq6_beam18_impl<6u, 4u, 3, 2>;
template [[host_name("tfq6_beam18_r12")]] [[kernel]] decltype(tfq6_beam18_impl<8u, 4u, 3, 2>) tfq6_beam18_impl<8u, 4u, 3, 2>;
