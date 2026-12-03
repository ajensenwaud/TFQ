// ============================================================================
// Apple Silicon Metal TFQ5 (Weyl-Golden-Angle 16-bit Gaussian Trellis)
// Deterministic GPU Converter Kernels
//
// Compiled with -fno-fast-math -fmetal-math-mode=safe
// -fmetal-math-fp32-functions=precise -ffp-contract=off for 100% SHA-256
// cross-platform bit-identity with src/converters/tfq/convert.cu.
//
// Bit-exact Viterbi optimizations (bit-packed backpointers, compile-time <KE,KO>
// specialization + branchless select, TG s_cost, and parallel backward decode/pack)
// inspired by MiaAI-Lab/exl3-fast-quant (MIT).
// ============================================================================
#include <metal_stdlib>
using namespace metal;

#ifndef TF_UNROLL
#define TF_UNROLL _Pragma("clang loop unroll(full)")
#endif

struct Tfq5MatParams {
    uint  R;
    uint  C;
    uint  rate_x2;
    float cb_scale;
};

struct Tfq5ScaleParams {
    uint  n_blocks;
    float cb_scale;
};

struct Tfq5ExtractParams {
    uint  R;
    uint  C;
    uint  rate_x2;
    float rate_mse;
};

struct Tfq5VitParams {
    uint num_tiles;
    uint k_even;
    uint k_odd;
    uint rate_x2;
    uint use_hweight;
    uint write_q;
    uint bp_stride;
    uint pad0;
};

static inline float tfq5_exact_fdiv(float a, float b) {
    float y = 1.0f / b;
    float e = fma(-b, y, 1.0f);
    y = fma(y, e, y);
    float q = a * y;
    float r = fma(-b, q, a);
    q = fma(r, y, q);
    float r2 = fma(-b, q, a);
    return fma(r2, y, q);
}

static inline float tfq5_det_simd_sum(float v) {
    v += simd_shuffle_xor(v, 16);
    v += simd_shuffle_xor(v, 8);
    v += simd_shuffle_xor(v, 4);
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 1);
    return v;
}

// Orthonormal 128-point Sylvester FWHT (zero hardcoded signs; su/sv handled explicitly).
static inline void fwht128_simd4(thread float4& v, ushort lane) {
    TF_UNROLL
    for (ushort d = 1; d <= 16; d <<= 1) {
        float4 o = simd_shuffle_xor(v, d);
        v = ((lane & d) == 0u) ? (v + o) : (o - v);
    }
    float a0 = v.x + v.y, b0 = v.x - v.y;
    float a1 = v.z + v.w, b1 = v.z - v.w;
    v = float4(a0 + a1, b0 + b1, a0 - a1, b0 - b1) * 0.08838834764831845f;
}

kernel void tfq5_row_fwht(
    const device float* W_in  [[buffer(0)]],
    device float* W_tmp       [[buffer(1)]],
    constant Tfq5MatParams& P [[buffer(2)]],
    uint2 gid                 [[threadgroup_position_in_grid]],
    ushort lane               [[thread_index_in_simdgroup]]
) {
    uint r = gid.y, bc = gid.x, c0 = bc * 128u;
    if (r >= P.R || c0 >= P.C) return;
    const device float* row = W_in + ulong(r) * P.C + c0;
    float4 v = float4(row[lane + 0u], row[lane + 32u], row[lane + 64u], row[lane + 96u]);
    fwht128_simd4(v, lane);
    device float* dst = W_tmp + ulong(r) * P.C + c0;
    dst[lane +  0u] = v.x;
    dst[lane + 32u] = v.y;
    dst[lane + 64u] = v.z;
    dst[lane + 96u] = v.w;
}

kernel void tfq5_col_fwht_ss(
    const device float* W_tmp [[buffer(0)]],
    device float* W_rot       [[buffer(1)]],
    device float* col_ss      [[buffer(2)]],
    constant Tfq5MatParams& P [[buffer(3)]],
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
    fwht128_simd4(v, lane);
    W_rot[ulong(r0 + lane +  0u) * P.C + c] = v.x;
    W_rot[ulong(r0 + lane + 32u) * P.C + c] = v.y;
    W_rot[ulong(r0 + lane + 64u) * P.C + c] = v.z;
    W_rot[ulong(r0 + lane + 96u) * P.C + c] = v.w;
    float ss = tfq5_det_simd_sum((v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w));
    uint bi = br * (P.C >> 7) + (c >> 7);
    if (lane == 0) col_ss[ulong(bi) * 128ul + (c & 127u)] = ss;
}

kernel void tfq5_finalize_scales(
    const device float* col_ss   [[buffer(0)]],
    device half* scales_f16      [[buffer(1)]],
    constant Tfq5ScaleParams& SP [[buffer(2)]],
    uint bi                      [[threadgroup_position_in_grid]],
    ushort lane                  [[thread_index_in_simdgroup]]
) {
    if (bi >= SP.n_blocks) return;
    const device float* cs = col_ss + ulong(bi) * 128ul;
    float s = tfq5_det_simd_sum((cs[lane + 0u] + cs[lane + 32u]) + (cs[lane + 64u] + cs[lane + 96u]));
    if (lane == 0) {
        if (s > 0.0f) {
            scales_f16[bi] = half(sqrt(s * (1.0f / 16384.0f) + 1e-12f) * SP.cb_scale);
        } else {
            scales_f16[bi] = half(0.0f);
        }
    }
}

// Extract normalized 16x16 tiles in br-major, bc, tc8-major (8*tc8 + tr8), placement(p) order
// and compute deterministic per-tile drift = mean(x^2) * rate_mse.
kernel void tfq5_extract_tiles(
    const device float* W_rot      [[buffer(0)]],
    const device half* scales_f16  [[buffer(1)]],
    device float* tiles_out        [[buffer(2)]],
    device float* drift_out        [[buffer(3)]],
    constant Tfq5ExtractParams& P  [[buffer(4)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    ushort tid                     [[thread_index_in_threadgroup]],
    ushort sg                      [[simdgroup_index_in_threadgroup]],
    ushort lane                    [[thread_index_in_simdgroup]]
) {
    uint n_bc = P.C >> 7;
    uint n_br = P.R >> 7;
    uint total_tiles = n_br * n_bc * 64u;
    if (tgid >= total_tiles) return;

    uint blk_idx = tgid >> 6;
    uint t_in_blk = tgid & 63u;
    uint br = blk_idx / n_bc;
    uint bc = blk_idx - br * n_bc;
    uint tc8 = t_in_blk >> 3;
    uint tr8 = t_in_blk & 7u;

    uint p = uint(tid);
    uint l = p >> 3;
    uint j = p & 7u;
    uint out_r = (l >> 2) + 8u * (j >> 2);
    uint in_c  = 2u * (l & 3u) + (j & 1u) + 8u * ((j >> 1) & 1u);

    uint gr = br * 128u + tr8 * 16u + out_r;
    uint gc = bc * 128u + tc8 * 16u + in_c;
    float sc = float(scales_f16[blk_idx]);
    float inv_sc = (sc > 0.0f) ? tfq5_exact_fdiv(1.0f, sc) : 0.0f;
    float xv = W_rot[ulong(gr) * P.C + gc] * inv_sc;
    tiles_out[ulong(tgid) * 256ul + p] = xv;

    float sg_e = tfq5_det_simd_sum(xv * xv);
    threadgroup float sm_e[8];
    if (lane == 0) sm_e[sg] = sg_e;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = ((sm_e[0] + sm_e[1]) + (sm_e[2] + sm_e[3]))
                  + ((sm_e[4] + sm_e[5]) + (sm_e[6] + sm_e[7]));
        drift_out[tgid] = (tot * (1.0f / 256.0f)) * P.rate_mse;
    }
}

static inline float cb_tfq5(uint s, constant half* lut2048) {
    return float(lut2048[(s * 0x61C88647u) >> 21]);
}

static inline float cb_tfq5_f32(uint s, constant float* lut2048_f32) {
    return lut2048_f32[(s * 0x61C88647u) >> 21];
}

static inline uint dev_reduce_argmin(float v, uint s, device float* dc, device uint* ds, uint sg, uint lane, uint n_sg) {
    float mv = simd_min(v);
    uint ms = simd_min((v == mv) ? s : 0xFFFFFFFFu);
    if (lane == 0) { dc[sg] = mv; ds[sg] = ms; }
    threadgroup_barrier(mem_flags::mem_device);
    float gv = (lane < n_sg) ? dc[lane] : 1e38f;
    uint gs = (lane < n_sg) ? ds[lane] : 0xFFFFFFFFu;
    float gmv = simd_min(gv);
    return simd_min((gv == gmv) ? gs : 0xFFFFFFFFu);
}

static inline void finalize_tile_pack(
    const thread uchar (&syms)[256],
    const device float* x,
    constant half* lut2048,
    device uint* words_out,
    device float* q_out,
    device float* stats_out,
    uint tgid,
    uint ke,
    uint ko,
    uint rate_x2,
    uint write_q
) {
    const uint nw = 4u * rate_x2;
    device uint* wo = words_out + ulong(tgid) * ulong(nw);
    for (uint w = 0u; w < nw; ++w) wo[w] = 0u;

    uint st = 0x5A5Au;
    uint bit_pos = 0u;
    float s_xx = 0.0f, s_xq = 0.0f, s_qq = 0.0f;
    device float* qo = write_q ? (q_out + ulong(tgid) * 256ul) : nullptr;

    for (uint p = 0u; p < 256u; ++p) {
        uint kp = (p & 1u) ? ko : ke;
        uint sym = uint(syms[p]) & ((1u << kp) - 1u);
        st = ((st << kp) | sym) & 0xFFFFu;
        float qv = cb_tfq5(st, lut2048);
        if (write_q) qo[p] = qv;
        float xv = x[p];
        s_xx = s_xx + xv * xv;
        s_xq = s_xq + xv * qv;
        s_qq = s_qq + qv * qv;

        for (int b = int(kp) - 1; b >= 0; --b) {
            if ((sym >> uint(b)) & 1u) {
                uint w = bit_pos >> 5;
                uint off = 31u - (bit_pos & 31u);
                wo[w] |= (1u << off);
            }
            ++bit_pos;
        }
    }
    stats_out[ulong(tgid) * 3ul + 0ul] = s_xx;
    stats_out[ulong(tgid) * 3ul + 1ul] = s_xq;
    stats_out[ulong(tgid) * 3ul + 2ul] = s_qq;
}

static inline void tfq5_store_half4(threadgroup half* dst, half4 v) {
    *(threadgroup half4*)dst = v;
}
static inline void tfq5_store_half4(device half* dst, half4 v) {
    *(device half4*)dst = v;
}
static inline void tfq5_barrier_for(threadgroup half*) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
static inline void tfq5_barrier_for(device half*) {
    threadgroup_barrier(mem_flags::mem_device);
}

static inline half tfq5_quant_half(float b, float drift, half INF_H) {
    return (b < 1e30f) ? half(min(max(b - drift, -60000.0f), 60000.0f)) : INF_H;
}

template <uint KN>
static inline uint tfq5_unpack_bp(const device uchar* bp_row, uint r_prev) {
    if (KN == 1u) {
        return (uint(bp_row[r_prev >> 3u]) >> (r_prev & 7u)) & 1u;
    } else if (KN == 2u) {
        return (uint(bp_row[r_prev >> 2u]) >> ((r_prev & 3u) << 1u)) & 3u;
    } else if (KN <= 4u) {
        return (uint(bp_row[r_prev >> 1u]) >> ((r_prev & 1u) << 2u)) & 15u;
    } else {
        return uint(bp_row[r_prev]);
    }
}

template <uint KP, uint KN, bool USE_SCOST, bool USE_HW, typename SrcPtr, typename DstPtr>
static inline void tfq5_viterbi_step(
    SrcPtr src,
    DstPtr dst,
    const threadgroup float* s_cost,
    constant float* lut2048_f32,
    device uchar* bpp,
    float xp,
    float wp,
    float drift,
    uint tid,
    uint nthreads
) {
    constexpr uint K_MUL1 = 0x61C88647u;
    constexpr uint K_MUL2 = 0xC3910C8Eu;
    constexpr uint K_MUL3 = 0x255992D5u;
    constexpr uint K_MUL4 = 0x8722191Cu;
    constexpr uint K_MUL5 = 0xE8EA9F63u;
    constexpr uint K_MUL6 = 0x4AB325AAu;
    constexpr uint K_MUL7 = 0xAC7BABF1u;
    constexpr uint RN = 65536u >> KN;
    constexpr uint MN = 1u << KN;
    constexpr uint SH = 16u - KN;
    constexpr uint H_STEP_U = K_MUL1 << SH;
    const half INF_H = as_type<half>(ushort(0x7C00u));

    if (KP >= 3u && KN >= 2u) {
        // 8-way rn-unrolled src reuse (1 src load -> 8 transitions) + additive Weyl hash + unroll_count(2)
        // to avoid register spill while hiding latency.
        constexpr uint RN8 = RN >> 3u;
        constexpr uint U_SH = SH - KP;
        for (uint k = tid; k < RN8; k += nthreads) {
            const uint rn0 = k << 3u;
            const uint r_hi = rn0 >> KP;
            uint hb = rn0 * K_MUL1;
            float b0 = 1e38f, b1 = 1e38f, b2 = 1e38f, b3 = 1e38f;
            float b4 = 1e38f, b5 = 1e38f, b6 = 1e38f, b7 = 1e38f;
            uint u0 = 0u, u1 = 0u, u2 = 0u, u3 = 0u;
            uint u4 = 0u, u5 = 0u, u6 = 0u, u7 = 0u;
            #pragma clang loop unroll_count(2)
            for (uint u = 0u; u < MN; ++u) {
                const float prev = float(src[(u << U_SH) | r_hi]);
                float c0, c1, c2, c3, c4, c5, c6, c7;
                if (USE_SCOST) {
                    c0 = prev + s_cost[hb >> 21];
                    c1 = prev + s_cost[(hb + K_MUL1) >> 21];
                    c2 = prev + s_cost[(hb + K_MUL2) >> 21];
                    c3 = prev + s_cost[(hb + K_MUL3) >> 21];
                    c4 = prev + s_cost[(hb + K_MUL4) >> 21];
                    c5 = prev + s_cost[(hb + K_MUL5) >> 21];
                    c6 = prev + s_cost[(hb + K_MUL6) >> 21];
                    c7 = prev + s_cost[(hb + K_MUL7) >> 21];
                } else {
                    const float d0 = xp - lut2048_f32[hb >> 21];
                    const float d1 = xp - lut2048_f32[(hb + K_MUL1) >> 21];
                    const float d2 = xp - lut2048_f32[(hb + K_MUL2) >> 21];
                    const float d3 = xp - lut2048_f32[(hb + K_MUL3) >> 21];
                    const float d4 = xp - lut2048_f32[(hb + K_MUL4) >> 21];
                    const float d5 = xp - lut2048_f32[(hb + K_MUL5) >> 21];
                    const float d6 = xp - lut2048_f32[(hb + K_MUL6) >> 21];
                    const float d7 = xp - lut2048_f32[(hb + K_MUL7) >> 21];
                    c0 = prev + (USE_HW ? (wp * (d0 * d0)) : (d0 * d0));
                    c1 = prev + (USE_HW ? (wp * (d1 * d1)) : (d1 * d1));
                    c2 = prev + (USE_HW ? (wp * (d2 * d2)) : (d2 * d2));
                    c3 = prev + (USE_HW ? (wp * (d3 * d3)) : (d3 * d3));
                    c4 = prev + (USE_HW ? (wp * (d4 * d4)) : (d4 * d4));
                    c5 = prev + (USE_HW ? (wp * (d5 * d5)) : (d5 * d5));
                    c6 = prev + (USE_HW ? (wp * (d6 * d6)) : (d6 * d6));
                    c7 = prev + (USE_HW ? (wp * (d7 * d7)) : (d7 * d7));
                }
                const bool t0 = (c0 < b0); b0 = t0 ? c0 : b0; u0 = t0 ? u : u0;
                const bool t1 = (c1 < b1); b1 = t1 ? c1 : b1; u1 = t1 ? u : u1;
                const bool t2 = (c2 < b2); b2 = t2 ? c2 : b2; u2 = t2 ? u : u2;
                const bool t3 = (c3 < b3); b3 = t3 ? c3 : b3; u3 = t3 ? u : u3;
                const bool t4 = (c4 < b4); b4 = t4 ? c4 : b4; u4 = t4 ? u : u4;
                const bool t5 = (c5 < b5); b5 = t5 ? c5 : b5; u5 = t5 ? u : u5;
                const bool t6 = (c6 < b6); b6 = t6 ? c6 : b6; u6 = t6 ? u : u6;
                const bool t7 = (c7 < b7); b7 = t7 ? c7 : b7; u7 = t7 ? u : u7;
                hb += H_STEP_U;
            }
            tfq5_store_half4(dst + rn0, half4(
                tfq5_quant_half(b0, drift, INF_H),
                tfq5_quant_half(b1, drift, INF_H),
                tfq5_quant_half(b2, drift, INF_H),
                tfq5_quant_half(b3, drift, INF_H)
            ));
            tfq5_store_half4(dst + rn0 + 4u, half4(
                tfq5_quant_half(b4, drift, INF_H),
                tfq5_quant_half(b5, drift, INF_H),
                tfq5_quant_half(b6, drift, INF_H),
                tfq5_quant_half(b7, drift, INF_H)
            ));
            if (KN == 2u) {
                reinterpret_cast<device ushort*>(bpp)[k] = ushort(
                    u0 | (u1 << 2u) | (u2 << 4u) | (u3 << 6u) |
                    (u4 << 8u) | (u5 << 10u) | (u6 << 12u) | (u7 << 14u)
                );
            } else if (KN <= 4u) {
                reinterpret_cast<device uint*>(bpp)[k] =
                    u0 | (u1 << 4u) | (u2 << 8u) | (u3 << 12u) |
                    (u4 << 16u) | (u5 << 20u) | (u6 << 24u) | (u7 << 28u);
            } else {
                *(device uchar4*)(bpp + rn0)      = uchar4(uchar(u0), uchar(u1), uchar(u2), uchar(u3));
                *(device uchar4*)(bpp + rn0 + 4u) = uchar4(uchar(u4), uchar(u5), uchar(u6), uchar(u7));
            }
        }
    } else if (KP == 2u && KN >= 2u) {
        // 4-way rn-unrolled src reuse (2.0 bpw, 2.5 bpw even step)
        constexpr uint RN4 = RN >> 2u;
        constexpr uint U_SH = SH - KP;
        for (uint k = tid; k < RN4; k += nthreads) {
            const uint rn0 = k << 2u;
            const uint r_hi = rn0 >> KP;
            uint hb = rn0 * K_MUL1;
            float b0 = 1e38f, b1 = 1e38f, b2 = 1e38f, b3 = 1e38f;
            uint u0 = 0u, u1 = 0u, u2 = 0u, u3 = 0u;
            TF_UNROLL
            for (uint u = 0u; u < MN; ++u) {
                const float prev = float(src[(u << U_SH) | r_hi]);
                float c0, c1, c2, c3;
                if (USE_SCOST) {
                    c0 = prev + s_cost[hb >> 21];
                    c1 = prev + s_cost[(hb + K_MUL1) >> 21];
                    c2 = prev + s_cost[(hb + K_MUL2) >> 21];
                    c3 = prev + s_cost[(hb + K_MUL3) >> 21];
                } else {
                    const float d0 = xp - lut2048_f32[hb >> 21];
                    const float d1 = xp - lut2048_f32[(hb + K_MUL1) >> 21];
                    const float d2 = xp - lut2048_f32[(hb + K_MUL2) >> 21];
                    const float d3 = xp - lut2048_f32[(hb + K_MUL3) >> 21];
                    c0 = prev + (USE_HW ? (wp * (d0 * d0)) : (d0 * d0));
                    c1 = prev + (USE_HW ? (wp * (d1 * d1)) : (d1 * d1));
                    c2 = prev + (USE_HW ? (wp * (d2 * d2)) : (d2 * d2));
                    c3 = prev + (USE_HW ? (wp * (d3 * d3)) : (d3 * d3));
                }
                const bool t0 = (c0 < b0); b0 = t0 ? c0 : b0; u0 = t0 ? u : u0;
                const bool t1 = (c1 < b1); b1 = t1 ? c1 : b1; u1 = t1 ? u : u1;
                const bool t2 = (c2 < b2); b2 = t2 ? c2 : b2; u2 = t2 ? u : u2;
                const bool t3 = (c3 < b3); b3 = t3 ? c3 : b3; u3 = t3 ? u : u3;
                hb += H_STEP_U;
            }
            tfq5_store_half4(dst + rn0, half4(
                tfq5_quant_half(b0, drift, INF_H),
                tfq5_quant_half(b1, drift, INF_H),
                tfq5_quant_half(b2, drift, INF_H),
                tfq5_quant_half(b3, drift, INF_H)
            ));
            if (KN == 2u) {
                bpp[k] = uchar(u0 | (u1 << 2u) | (u2 << 4u) | (u3 << 6u));
            } else {
                reinterpret_cast<device ushort*>(bpp)[k] = ushort(u0 | (u1 << 4u) | (u2 << 8u) | (u3 << 12u));
            }
        }
    } else if (KP == 1u && KN == 2u) {
        // 1.5 bpw even step: RN=16384, MN=4, SH=14 -> 4 states/iter -> 2-bit packed bp (4096 B)
        constexpr uint RN4 = RN >> 2u; // 4096
        for (uint k = tid; k < RN4; k += nthreads) {
            const uint rn0 = k << 2u;
            const uint r_hi0 = k << 1u;
            const uint r_hi1 = r_hi0 | 1u;
            uint hb = rn0 * K_MUL1;
            float b0 = 1e38f, b1 = 1e38f, b2 = 1e38f, b3 = 1e38f;
            uint u0 = 0u, u1 = 0u, u2 = 0u, u3 = 0u;
            TF_UNROLL
            for (uint u = 0u; u < 4u; ++u) {
                const float prev0 = float(src[(u << 13u) | r_hi0]);
                const float prev1 = float(src[(u << 13u) | r_hi1]);
                const float d0 = xp - lut2048_f32[hb >> 21];
                const float d1 = xp - lut2048_f32[(hb + K_MUL1) >> 21];
                const float d2 = xp - lut2048_f32[(hb + K_MUL2) >> 21];
                const float d3 = xp - lut2048_f32[(hb + K_MUL3) >> 21];
                const float c0 = prev0 + (USE_HW ? (wp * (d0 * d0)) : (d0 * d0));
                const float c1 = prev0 + (USE_HW ? (wp * (d1 * d1)) : (d1 * d1));
                const float c2 = prev1 + (USE_HW ? (wp * (d2 * d2)) : (d2 * d2));
                const float c3 = prev1 + (USE_HW ? (wp * (d3 * d3)) : (d3 * d3));
                const bool t0 = (c0 < b0); b0 = t0 ? c0 : b0; u0 = t0 ? u : u0;
                const bool t1 = (c1 < b1); b1 = t1 ? c1 : b1; u1 = t1 ? u : u1;
                const bool t2 = (c2 < b2); b2 = t2 ? c2 : b2; u2 = t2 ? u : u2;
                const bool t3 = (c3 < b3); b3 = t3 ? c3 : b3; u3 = t3 ? u : u3;
                hb += H_STEP_U;
            }
            tfq5_store_half4(dst + rn0, half4(
                tfq5_quant_half(b0, drift, INF_H),
                tfq5_quant_half(b1, drift, INF_H),
                tfq5_quant_half(b2, drift, INF_H),
                tfq5_quant_half(b3, drift, INF_H)
            ));
            bpp[k] = uchar(u0 | (u1 << 2u) | (u2 << 4u) | (u3 << 6u));
        }
    } else {
        // 1.5 bpw odd step (KP=2, KN=1): RN=32768, MN=2, SH=15 -> 8 states/iter -> 1-bit packed bp (4096 B)
        constexpr uint RN8 = RN >> 3u; // 4096
        constexpr uint U_SH = SH - KP; // 13
        for (uint k = tid; k < RN8; k += nthreads) {
            const uint rn0 = k << 3u;
            uint packed_u = 0u;
            TF_UNROLL
            for (uint half_i = 0u; half_i < 2u; ++half_i) {
                const uint rna = rn0 + (half_i << 2u);
                const uint r_hi = rna >> KP;
                uint hb = rna * K_MUL1;
                float b0 = 1e38f, b1 = 1e38f, b2 = 1e38f, b3 = 1e38f;
                uint u0 = 0u, u1 = 0u, u2 = 0u, u3 = 0u;
                TF_UNROLL
                for (uint u = 0u; u < 2u; ++u) {
                    const float prev = float(src[(u << U_SH) | r_hi]);
                    const float d0 = xp - lut2048_f32[hb >> 21];
                    const float d1 = xp - lut2048_f32[(hb + K_MUL1) >> 21];
                    const float d2 = xp - lut2048_f32[(hb + K_MUL2) >> 21];
                    const float d3 = xp - lut2048_f32[(hb + K_MUL3) >> 21];
                    const float c0 = prev + (USE_HW ? (wp * (d0 * d0)) : (d0 * d0));
                    const float c1 = prev + (USE_HW ? (wp * (d1 * d1)) : (d1 * d1));
                    const float c2 = prev + (USE_HW ? (wp * (d2 * d2)) : (d2 * d2));
                    const float c3 = prev + (USE_HW ? (wp * (d3 * d3)) : (d3 * d3));
                    const bool t0 = (c0 < b0); b0 = t0 ? c0 : b0; u0 = t0 ? u : u0;
                    const bool t1 = (c1 < b1); b1 = t1 ? c1 : b1; u1 = t1 ? u : u1;
                    const bool t2 = (c2 < b2); b2 = t2 ? c2 : b2; u2 = t2 ? u : u2;
                    const bool t3 = (c3 < b3); b3 = t3 ? c3 : b3; u3 = t3 ? u : u3;
                    hb += H_STEP_U;
                }
                tfq5_store_half4(dst + rna, half4(
                    tfq5_quant_half(b0, drift, INF_H),
                    tfq5_quant_half(b1, drift, INF_H),
                    tfq5_quant_half(b2, drift, INF_H),
                    tfq5_quant_half(b3, drift, INF_H)
                ));
                packed_u |= (u0 | (u1 << 1u) | (u2 << 2u) | (u3 << 3u)) << (half_i << 2u);
            }
            bpp[k] = uchar(packed_u);
        }
    }
}

template <uint KE, uint KO>
static inline void finalize_tile_pack_parallel(
    threadgroup float* smem_scratch, // >= 960 floats (3840 B), dead after best_s reduce
    const device uchar* bp_base,
    uint best_s,
    const device float* x,
    constant float* lut2048_f32,
    device uint* words_out,
    device float* q_out,
    device float* stats_out,
    uint tgid,
    uint write_q,
    uint tid,
    uint nthreads
) {
    constexpr uint RATE_X2 = KE + KO;
    constexpr uint NW = 4u * RATE_X2;
    constexpr ulong BP_ROW_BYTES = (KE >= 4u) ? 2048ul : 4096ul;

    threadgroup float*  sh_xx     = smem_scratch;
    threadgroup float*  sh_xq     = sh_xx + 256u;
    threadgroup float*  sh_qq     = sh_xq + 256u;
    threadgroup ushort* sh_states = reinterpret_cast<threadgroup ushort*>(sh_qq + 256u);
    threadgroup uchar*  sh_syms   = reinterpret_cast<threadgroup uchar*>(sh_states + 256u);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint st = best_s;
        for (int p = 255; p >= 0; --p) {
            sh_states[p] = ushort(st);
            if ((p & 1) != 0) {
                sh_syms[p] = uchar(st & ((1u << KO) - 1u));
                const uint r_prev = st >> KO;
                const uint u = tfq5_unpack_bp<KO>(bp_base + ulong(p - 1) * BP_ROW_BYTES, r_prev);
                st = (u << (16u - KO)) | r_prev;
            } else {
                sh_syms[p] = uchar(st & ((1u << KE) - 1u));
                if (p > 0) {
                    const uint r_prev = st >> KE;
                    const uint u = tfq5_unpack_bp<KE>(bp_base + ulong(p - 1) * BP_ROW_BYTES, r_prev);
                    st = (u << (16u - KE)) | r_prev;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* qo = write_q ? (q_out + ulong(tgid) * 256ul) : nullptr;
    for (uint p = tid; p < 256u; p += nthreads) {
        const float qv = cb_tfq5_f32(uint(sh_states[p]), lut2048_f32);
        if (write_q) qo[p] = qv;
        const float xv = x[p];
        sh_xx[p] = xv * xv;
        sh_xq[p] = xv * qv;
        sh_qq[p] = qv * qv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4-simdgroup concurrent finalize (nthreads >= 256 always):
    //   sg 0 (tid=0):   bit-exact sequential FP32 sum of sh_xx[0..255]
    //   sg 2 (tid=64):  bit-exact sequential FP32 sum of sh_xq[0..255]
    //   sg 4 (tid=128): bit-exact sequential FP32 sum of sh_qq[0..255]
    //   sg 6..7 (tid=192..192+NW-1): NW-way parallel word bit-packing -> words_out
    if (tid == 0u) {
        float s = 0.0f;
        for (uint p = 0u; p < 256u; ++p) s = s + sh_xx[p];
        stats_out[ulong(tgid) * 3ul + 0ul] = s;
    } else if (tid == 64u) {
        float s = 0.0f;
        for (uint p = 0u; p < 256u; ++p) s = s + sh_xq[p];
        stats_out[ulong(tgid) * 3ul + 1ul] = s;
    } else if (tid == 128u) {
        float s = 0.0f;
        for (uint p = 0u; p < 256u; ++p) s = s + sh_qq[p];
        stats_out[ulong(tgid) * 3ul + 2ul] = s;
    } else if (tid >= 192u && tid < 192u + NW) {
        const uint w = tid - 192u;
        const uint b0 = w << 5u;
        const uint b1 = b0 + 32u;
        const uint pair0 = b0 / RATE_X2;
        uint p = pair0 << 1u;
        uint bp = pair0 * RATE_X2;
        uint word = 0u;
        while (p < 256u && bp < b1) {
            const uint kp = (p & 1u) ? KO : KE;
            const uint be = bp + kp;
            if (be > b0) {
                uint val = uint(sh_syms[p]);
                if (bp < b0) {
                    val &= (1u << (be - b0)) - 1u;
                }
                const int shift = int(b1) - int(be);
                if (shift >= 0) {
                    word |= (val << uint(shift));
                } else {
                    word |= (val >> uint(-shift));
                }
            }
            bp = be;
            ++p;
        }
        words_out[ulong(tgid) * ulong(NW) + w] = word;
    }
}

// Symmetric all-TG core (KE == KO, M0 & M1 both in TG SRAM: 3.0, 4.0, 5.0 bpw) -> single compact loop!
template <uint K, bool USE_SCOST>
static inline void tfq5_viterbi_exact_sym_tg_metal(
    threadgroup half* M0,
    threadgroup half* M1,
    threadgroup float* s_cost,
    threadgroup float* smem_scratch,
    const device float* tiles_in,
    const device float* h_weights,
    const device float* drift_in,
    constant float* lut2048_f32,
    device uchar* bp_buf,
    device uint* words_out,
    device float* q_out,
    device float* stats_out,
    constant Tfq5VitParams& P,
    device float* red_c,
    device uint*  red_s,
    uint tgid,
    uint tid,
    uint nthreads,
    uint sg,
    uint lane
) {
    constexpr uint R_STATES = 65536u >> K;
    constexpr ulong BP_ROW_BYTES = (K >= 4u) ? 2048ul : 4096ul;
    constexpr uint K_MUL1 = 0x61C88647u;

    const float drift = drift_in[tgid];
    const half INF_H = as_type<half>(ushort(0x7C00u));
    const uint n_sg = nthreads >> 5u;

    const device float* x = tiles_in + ulong(tgid) * 256ul;
    const device float* hw = P.use_hweight ? (h_weights + ulong(tgid) * 256ul) : nullptr;
    device uchar* bp_base = bp_buf + ulong(tgid) * (255ul * BP_ROW_BYTES);
    device float* dc = red_c + ulong(tgid) * 32ul;
    device uint*  ds = red_s + ulong(tgid) * 32ul;

    const uint r0 = 0x5A5Au & ((1u << (16u - K)) - 1u);
    for (uint r = tid; r < R_STATES; r += nthreads) {
        M0[r] = (r == r0) ? half(0.0f) : INF_H;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool flip = false;
    for (uint p = 0u; p < 255u; ++p) {
        const float xp = x[p], wp = hw ? hw[p] : 1.0f;
        if (USE_SCOST) {
            for (uint i = tid; i < 2048u; i += nthreads) {
                const float d = xp - lut2048_f32[i];
                s_cost[i] = wp * (d * d);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup half* src = flip ? M1 : M0;
        threadgroup half* dst = flip ? M0 : M1;
        tfq5_viterbi_step<K, K, USE_SCOST, !USE_SCOST>(
            src, dst, s_cost, lut2048_f32, bp_base + ulong(p) * BP_ROW_BYTES, xp, wp, drift, tid, nthreads
        );
        threadgroup_barrier(mem_flags::mem_threadgroup);
        flip = !flip;
    }

    const float xp = x[255], wp = hw ? hw[255] : 1.0f;
    if (USE_SCOST) {
        for (uint i = tid; i < 2048u; i += nthreads) {
            const float d = xp - lut2048_f32[i];
            s_cost[i] = wp * (d * d);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float lb = 1e38f;
    uint ls = 0xFFFFFFFFu;
    for (uint s = tid; s < 65536u; s += nthreads) {
        const float prev = float(M1[s >> K]);
        float c;
        if (USE_SCOST) {
            c = prev + s_cost[(s * K_MUL1) >> 21];
        } else {
            const float d = xp - cb_tfq5_f32(s, lut2048_f32);
            c = prev + wp * (d * d);
        }
        const bool take = (c < lb);
        lb = take ? c : lb;
        ls = take ? s : ls;
    }
    const uint best_s = dev_reduce_argmin(lb, ls, dc, ds, sg, lane, n_sg);

    finalize_tile_pack_parallel<K, K>(
        smem_scratch, bp_base, best_s, x, lut2048_f32, words_out, q_out, stats_out, tgid, P.write_q, tid, nthreads
    );
}

// Asymmetric or hybrid (device M0 / TG M1) core (1.5, 2.0, 2.5, 3.5, 4.5 bpw)
template <uint KE, uint KO, bool USE_SCOST, typename M0Ptr, typename M1Ptr>
static inline void tfq5_viterbi_exact_core_metal(
    M0Ptr M0,
    M1Ptr M1,
    threadgroup float* s_cost,
    threadgroup float* smem_scratch,
    const device float* tiles_in,
    const device float* h_weights,
    const device float* drift_in,
    constant float* lut2048_f32,
    device uchar* bp_buf,
    device uint* words_out,
    device float* q_out,
    device float* stats_out,
    constant Tfq5VitParams& P,
    device float* red_c,
    device uint*  red_s,
    uint tgid,
    uint tid,
    uint nthreads,
    uint sg,
    uint lane
) {
    constexpr uint R_EVEN = 65536u >> KE;
    constexpr ulong BP_ROW_BYTES = (KE >= 4u) ? 2048ul : 4096ul;
    constexpr uint K_MUL1 = 0x61C88647u;

    const float drift = drift_in[tgid];
    const half INF_H = as_type<half>(ushort(0x7C00u));
    const uint n_sg = nthreads >> 5u;

    const device float* x = tiles_in + ulong(tgid) * 256ul;
    const device float* hw = P.use_hweight ? (h_weights + ulong(tgid) * 256ul) : nullptr;
    device uchar* bp_base = bp_buf + ulong(tgid) * (255ul * BP_ROW_BYTES);
    device float* dc = red_c + ulong(tgid) * 32ul;
    device uint*  ds = red_s + ulong(tgid) * 32ul;

    const uint r0 = 0x5A5Au & ((1u << (16u - KE)) - 1u);
    for (uint r = tid; r < R_EVEN; r += nthreads) {
        M0[r] = (r == r0) ? half(0.0f) : INF_H;
    }
    tfq5_barrier_for(M0);

    for (uint p = 0u; p < 254u; p += 2u) {
        {
            const float xp = x[p], wp = hw ? hw[p] : 1.0f;
            if (USE_SCOST) {
                for (uint i = tid; i < 2048u; i += nthreads) {
                    const float d = xp - lut2048_f32[i];
                    s_cost[i] = wp * (d * d);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            tfq5_viterbi_step<KE, KO, USE_SCOST, !USE_SCOST>(
                M0, M1, s_cost, lut2048_f32, bp_base + ulong(p) * BP_ROW_BYTES, xp, wp, drift, tid, nthreads
            );
            tfq5_barrier_for(M1);
        }
        {
            const uint p1 = p + 1u;
            const float xp = x[p1], wp = hw ? hw[p1] : 1.0f;
            if (USE_SCOST) {
                for (uint i = tid; i < 2048u; i += nthreads) {
                    const float d = xp - lut2048_f32[i];
                    s_cost[i] = wp * (d * d);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            tfq5_viterbi_step<KO, KE, USE_SCOST, !USE_SCOST>(
                M1, M0, s_cost, lut2048_f32, bp_base + ulong(p1) * BP_ROW_BYTES, xp, wp, drift, tid, nthreads
            );
            tfq5_barrier_for(M0);
        }
    }
    // Final forward step p = 254 (even): M0 -> M1
    {
        const float xp = x[254], wp = hw ? hw[254] : 1.0f;
        if (USE_SCOST) {
            for (uint i = tid; i < 2048u; i += nthreads) {
                const float d = xp - lut2048_f32[i];
                s_cost[i] = wp * (d * d);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        tfq5_viterbi_step<KE, KO, USE_SCOST, !USE_SCOST>(
            M0, M1, s_cost, lut2048_f32, bp_base + 254ul * BP_ROW_BYTES, xp, wp, drift, tid, nthreads
        );
        tfq5_barrier_for(M1);
    }

    // Final step p = 255: read M1[s >> KO] and reduce argmin
    const float xp = x[255], wp = hw ? hw[255] : 1.0f;
    if (USE_SCOST) {
        for (uint i = tid; i < 2048u; i += nthreads) {
            const float d = xp - lut2048_f32[i];
            s_cost[i] = wp * (d * d);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float lb = 1e38f;
    uint ls = 0xFFFFFFFFu;
    for (uint s = tid; s < 65536u; s += nthreads) {
        const float prev = float(M1[s >> KO]);
        float c;
        if (USE_SCOST) {
            c = prev + s_cost[(s * K_MUL1) >> 21];
        } else {
            const float d = xp - cb_tfq5_f32(s, lut2048_f32);
            c = prev + wp * (d * d);
        }
        const bool take = (c < lb);
        lb = take ? c : lb;
        ls = take ? s : ls;
    }
    const uint best_s = dev_reduce_argmin(lb, ls, dc, ds, sg, lane, n_sg);

    finalize_tile_pack_parallel<KE, KO>(
        smem_scratch, bp_base, best_s, x, lut2048_f32, words_out, q_out, stats_out, tgid, P.write_q, tid, nthreads
    );
}

// --- 8 Compile-Time Specialized Bit-Exact 65,536-State Viterbi Kernels (1.5..5.0 bpw) ---
// Uses pre-converted constant float lut2048_f32 (zero inner f16->f32 casts), 8-way rn reuse
// for KP>=3 + TG s_cost where <=32 KiB TG SRAM fits, bit-packed backpointers (2048..4096 B/step),
// branchless argmin, and parallel backward decode/pack.

// 1.5 bpw (rate_x2 = 3, KE=1, KO=2): M0[32768] in device, M1[16384] in 32 KiB TG SRAM, 1-bit/2-bit packed bp
kernel void tfq5_viterbi_exact_r3(
    const device float* tiles_in   [[buffer(0)]],
    const device float* h_weights  [[buffer(1)]],
    const device float* drift_in   [[buffer(2)]],
    constant float* lut2048_f32    [[buffer(3)]],
    device uchar* bp_buf           [[buffer(4)]],
    device uint* words_out         [[buffer(5)]],
    device float* q_out            [[buffer(6)]],
    device float* stats_out        [[buffer(7)]],
    constant Tfq5VitParams& P      [[buffer(8)]],
    device float* red_c            [[buffer(9)]],
    device uint*  red_s            [[buffer(10)]],
    device half* cost_scratch      [[buffer(11)]],
    uint tgid     [[threadgroup_position_in_grid]],
    uint tid      [[thread_index_in_threadgroup]],
    uint nthreads [[threads_per_threadgroup]],
    uint sg       [[simdgroup_index_in_threadgroup]],
    uint lane     [[thread_index_in_simdgroup]]
) {
    if (tgid >= P.num_tiles) return;
    threadgroup half4 M1_v[4096]; // 32.00 KiB TG SRAM
    threadgroup half* M1 = reinterpret_cast<threadgroup half*>(M1_v);
    threadgroup float* scratch = reinterpret_cast<threadgroup float*>(M1_v);
    device half* M0 = cost_scratch + ulong(tgid) * 32768ul;
    tfq5_viterbi_exact_core_metal<1u, 2u, false>(
        M0, M1, scratch, scratch, tiles_in, h_weights, drift_in, lut2048_f32, bp_buf,
        words_out, q_out, stats_out, P, red_c, red_s, tgid, tid, nthreads, sg, lane
    );
}

// 2.0 bpw (rate_x2 = 4, KE=2, KO=2): M0[16384] in device, M1[16384] in 32 KiB TG SRAM, 2-bit packed bp
kernel void tfq5_viterbi_exact_r4(
    const device float* tiles_in   [[buffer(0)]],
    const device float* h_weights  [[buffer(1)]],
    const device float* drift_in   [[buffer(2)]],
    constant float* lut2048_f32    [[buffer(3)]],
    device uchar* bp_buf           [[buffer(4)]],
    device uint* words_out         [[buffer(5)]],
    device float* q_out            [[buffer(6)]],
    device float* stats_out        [[buffer(7)]],
    constant Tfq5VitParams& P      [[buffer(8)]],
    device float* red_c            [[buffer(9)]],
    device uint*  red_s            [[buffer(10)]],
    device half* cost_scratch      [[buffer(11)]],
    uint tgid     [[threadgroup_position_in_grid]],
    uint tid      [[thread_index_in_threadgroup]],
    uint nthreads [[threads_per_threadgroup]],
    uint sg       [[simdgroup_index_in_threadgroup]],
    uint lane     [[thread_index_in_simdgroup]]
) {
    if (tgid >= P.num_tiles) return;
    threadgroup half4 M1_v[4096]; // 32.00 KiB TG SRAM
    threadgroup half* M1 = reinterpret_cast<threadgroup half*>(M1_v);
    threadgroup float* scratch = reinterpret_cast<threadgroup float*>(M1_v);
    device half* M0 = cost_scratch + ulong(tgid) * 16384ul;
    tfq5_viterbi_exact_core_metal<2u, 2u, false>(
        M0, M1, scratch, scratch, tiles_in, h_weights, drift_in, lut2048_f32, bp_buf,
        words_out, q_out, stats_out, P, red_c, red_s, tgid, tid, nthreads, sg, lane
    );
}

// 2.5 bpw (rate_x2 = 5, KE=2, KO=3): M0[16384] in device, M1[8192] + s_cost[2048] = 24 KiB TG SRAM, 4-bit/2-bit bp
kernel void tfq5_viterbi_exact_r5(
    const device float* tiles_in   [[buffer(0)]],
    const device float* h_weights  [[buffer(1)]],
    const device float* drift_in   [[buffer(2)]],
    constant float* lut2048_f32    [[buffer(3)]],
    device uchar* bp_buf           [[buffer(4)]],
    device uint* words_out         [[buffer(5)]],
    device float* q_out            [[buffer(6)]],
    device float* stats_out        [[buffer(7)]],
    constant Tfq5VitParams& P      [[buffer(8)]],
    device float* red_c            [[buffer(9)]],
    device uint*  red_s            [[buffer(10)]],
    device half* cost_scratch      [[buffer(11)]],
    uint tgid     [[threadgroup_position_in_grid]],
    uint tid      [[thread_index_in_threadgroup]],
    uint nthreads [[threads_per_threadgroup]],
    uint sg       [[simdgroup_index_in_threadgroup]],
    uint lane     [[thread_index_in_simdgroup]]
) {
    if (tgid >= P.num_tiles) return;
    threadgroup half4 M1_v[2048];   // 16 KiB
    threadgroup float s_cost[2048]; //  8 KiB -> 24 KiB total TG SRAM
    threadgroup half* M1 = reinterpret_cast<threadgroup half*>(M1_v);
    device half* M0 = cost_scratch + ulong(tgid) * 16384ul;
    tfq5_viterbi_exact_core_metal<2u, 3u, true>(
        M0, M1, s_cost, s_cost, tiles_in, h_weights, drift_in, lut2048_f32, bp_buf,
        words_out, q_out, stats_out, P, red_c, red_s, tgid, tid, nthreads, sg, lane
    );
}

// 3.0 bpw (rate_x2 = 6, KE=3, KO=3): M0[8192] + M1[8192] = 32 KiB TG SRAM, 8-way rn, 4-bit packed bp
kernel void tfq5_viterbi_exact_r6(
    const device float* tiles_in   [[buffer(0)]],
    const device float* h_weights  [[buffer(1)]],
    const device float* drift_in   [[buffer(2)]],
    constant float* lut2048_f32    [[buffer(3)]],
    device uchar* bp_buf           [[buffer(4)]],
    device uint* words_out         [[buffer(5)]],
    device float* q_out            [[buffer(6)]],
    device float* stats_out        [[buffer(7)]],
    constant Tfq5VitParams& P      [[buffer(8)]],
    device float* red_c            [[buffer(9)]],
    device uint*  red_s            [[buffer(10)]],
    uint tgid     [[threadgroup_position_in_grid]],
    uint tid      [[thread_index_in_threadgroup]],
    uint nthreads [[threads_per_threadgroup]],
    uint sg       [[simdgroup_index_in_threadgroup]],
    uint lane     [[thread_index_in_simdgroup]]
) {
    if (tgid >= P.num_tiles) return;
    threadgroup half4 M0_v[2048]; // 16 KiB
    threadgroup half4 M1_v[2048]; // 16 KiB -> 32 KiB total TG SRAM
    threadgroup half* M0 = reinterpret_cast<threadgroup half*>(M0_v);
    threadgroup half* M1 = reinterpret_cast<threadgroup half*>(M1_v);
    threadgroup float* scratch = reinterpret_cast<threadgroup float*>(M0_v);
    tfq5_viterbi_exact_sym_tg_metal<3u, false>(
        M0, M1, scratch, scratch, tiles_in, h_weights, drift_in, lut2048_f32, bp_buf,
        words_out, q_out, stats_out, P, red_c, red_s, tgid, tid, nthreads, sg, lane
    );
}

// 3.5 bpw (rate_x2 = 7, KE=3, KO=4): M0[8192] + M1[4096] + s_cost[2048] = 32 KiB TG SRAM, 8-way rn, 4-bit bp
kernel void tfq5_viterbi_exact_r7(
    const device float* tiles_in   [[buffer(0)]],
    const device float* h_weights  [[buffer(1)]],
    const device float* drift_in   [[buffer(2)]],
    constant float* lut2048_f32    [[buffer(3)]],
    device uchar* bp_buf           [[buffer(4)]],
    device uint* words_out         [[buffer(5)]],
    device float* q_out            [[buffer(6)]],
    device float* stats_out        [[buffer(7)]],
    constant Tfq5VitParams& P      [[buffer(8)]],
    device float* red_c            [[buffer(9)]],
    device uint*  red_s            [[buffer(10)]],
    uint tgid     [[threadgroup_position_in_grid]],
    uint tid      [[thread_index_in_threadgroup]],
    uint nthreads [[threads_per_threadgroup]],
    uint sg       [[simdgroup_index_in_threadgroup]],
    uint lane     [[thread_index_in_simdgroup]]
) {
    if (tgid >= P.num_tiles) return;
    threadgroup half4 M0_v[2048];   // 16 KiB
    threadgroup half4 M1_v[1024];   //  8 KiB
    threadgroup float s_cost[2048]; //  8 KiB -> 32 KiB total TG SRAM
    threadgroup half* M0 = reinterpret_cast<threadgroup half*>(M0_v);
    threadgroup half* M1 = reinterpret_cast<threadgroup half*>(M1_v);
    tfq5_viterbi_exact_core_metal<3u, 4u, true>(
        M0, M1, s_cost, s_cost, tiles_in, h_weights, drift_in, lut2048_f32, bp_buf,
        words_out, q_out, stats_out, P, red_c, red_s, tgid, tid, nthreads, sg, lane
    );
}

// 4.0 bpw (rate_x2 = 8, KE=4, KO=4): M0[4096] + M1[4096] + s_cost[2048] = 24 KiB TG SRAM, 8-way rn, 4-bit bp
kernel void tfq5_viterbi_exact_r8(
    const device float* tiles_in   [[buffer(0)]],
    const device float* h_weights  [[buffer(1)]],
    const device float* drift_in   [[buffer(2)]],
    constant float* lut2048_f32    [[buffer(3)]],
    device uchar* bp_buf           [[buffer(4)]],
    device uint* words_out         [[buffer(5)]],
    device float* q_out            [[buffer(6)]],
    device float* stats_out        [[buffer(7)]],
    constant Tfq5VitParams& P      [[buffer(8)]],
    device float* red_c            [[buffer(9)]],
    device uint*  red_s            [[buffer(10)]],
    uint tgid     [[threadgroup_position_in_grid]],
    uint tid      [[thread_index_in_threadgroup]],
    uint nthreads [[threads_per_threadgroup]],
    uint sg       [[simdgroup_index_in_threadgroup]],
    uint lane     [[thread_index_in_simdgroup]]
) {
    if (tgid >= P.num_tiles) return;
    threadgroup half4 M0_v[1024];   // 8 KiB
    threadgroup half4 M1_v[1024];   // 8 KiB
    threadgroup float s_cost[2048]; // 8 KiB -> 24 KiB total TG SRAM
    threadgroup half* M0 = reinterpret_cast<threadgroup half*>(M0_v);
    threadgroup half* M1 = reinterpret_cast<threadgroup half*>(M1_v);
    tfq5_viterbi_exact_sym_tg_metal<4u, true>(
        M0, M1, s_cost, s_cost, tiles_in, h_weights, drift_in, lut2048_f32, bp_buf,
        words_out, q_out, stats_out, P, red_c, red_s, tgid, tid, nthreads, sg, lane
    );
}

// 4.5 bpw (rate_x2 = 9, KE=4, KO=5): M0[4096] + M1[2048] + s_cost[2048] = 20 KiB TG SRAM, 8-way rn, 8-bit/4-bit bp
kernel void tfq5_viterbi_exact_r9(
    const device float* tiles_in   [[buffer(0)]],
    const device float* h_weights  [[buffer(1)]],
    const device float* drift_in   [[buffer(2)]],
    constant float* lut2048_f32    [[buffer(3)]],
    device uchar* bp_buf           [[buffer(4)]],
    device uint* words_out         [[buffer(5)]],
    device float* q_out            [[buffer(6)]],
    device float* stats_out        [[buffer(7)]],
    constant Tfq5VitParams& P      [[buffer(8)]],
    device float* red_c            [[buffer(9)]],
    device uint*  red_s            [[buffer(10)]],
    uint tgid     [[threadgroup_position_in_grid]],
    uint tid      [[thread_index_in_threadgroup]],
    uint nthreads [[threads_per_threadgroup]],
    uint sg       [[simdgroup_index_in_threadgroup]],
    uint lane     [[thread_index_in_simdgroup]]
) {
    if (tgid >= P.num_tiles) return;
    threadgroup half4 M0_v[1024];   // 8 KiB
    threadgroup half4 M1_v[512];    // 4 KiB
    threadgroup float s_cost[2048]; // 8 KiB -> 20 KiB total TG SRAM
    threadgroup half* M0 = reinterpret_cast<threadgroup half*>(M0_v);
    threadgroup half* M1 = reinterpret_cast<threadgroup half*>(M1_v);
    tfq5_viterbi_exact_core_metal<4u, 5u, true>(
        M0, M1, s_cost, s_cost, tiles_in, h_weights, drift_in, lut2048_f32, bp_buf,
        words_out, q_out, stats_out, P, red_c, red_s, tgid, tid, nthreads, sg, lane
    );
}

// 5.0 bpw (rate_x2 = 10, KE=5, KO=5): M0[2048] + M1[2048] + s_cost[2048] = 16 KiB TG SRAM, 8-way rn, 8-bit bp
kernel void tfq5_viterbi_exact_r10(
    const device float* tiles_in   [[buffer(0)]],
    const device float* h_weights  [[buffer(1)]],
    const device float* drift_in   [[buffer(2)]],
    constant float* lut2048_f32    [[buffer(3)]],
    device uchar* bp_buf           [[buffer(4)]],
    device uint* words_out         [[buffer(5)]],
    device float* q_out            [[buffer(6)]],
    device float* stats_out        [[buffer(7)]],
    constant Tfq5VitParams& P      [[buffer(8)]],
    device float* red_c            [[buffer(9)]],
    device uint*  red_s            [[buffer(10)]],
    uint tgid     [[threadgroup_position_in_grid]],
    uint tid      [[thread_index_in_threadgroup]],
    uint nthreads [[threads_per_threadgroup]],
    uint sg       [[simdgroup_index_in_threadgroup]],
    uint lane     [[thread_index_in_simdgroup]]
) {
    if (tgid >= P.num_tiles) return;
    threadgroup half4 M0_v[512];    // 4 KiB
    threadgroup half4 M1_v[512];    // 4 KiB
    threadgroup float s_cost[2048]; // 8 KiB -> 16 KiB total TG SRAM
    threadgroup half* M0 = reinterpret_cast<threadgroup half*>(M0_v);
    threadgroup half* M1 = reinterpret_cast<threadgroup half*>(M1_v);
    tfq5_viterbi_exact_sym_tg_metal<5u, true>(
        M0, M1, s_cost, s_cost, tiles_in, h_weights, drift_in, lut2048_f32, bp_buf,
        words_out, q_out, stats_out, P, red_c, red_s, tgid, tid, nthreads, sg, lane
    );
}

// 4) Fast Deterministic Top-1024 Beam Search on exact 16-bit trellis (all 8 rates 1.5..5.0 bpw)
//    22 KiB TG total, strict total-order bitonic sort -> 100% Metal == CUDA SHA-256 bit-identical!
kernel void tfq5_viterbi_beam1024(
    const device float* tiles_in   [[buffer(0)]],
    const device float* h_weights  [[buffer(1)]],
    const device float* drift_in   [[buffer(2)]],
    constant half* lut2048         [[buffer(3)]],
    device ushort* bp_beam         [[buffer(4)]], // [num_tiles, 256, 1024]
    device uint* words_out         [[buffer(5)]],
    device float* q_out            [[buffer(6)]],
    device float* stats_out        [[buffer(7)]],
    constant Tfq5VitParams& P      [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]
) {
    if (tgid >= P.num_tiles) return;
    (void)drift_in;
    const uint ke = P.k_even, ko = P.k_odd;

    threadgroup float  cand_cost[2048];
    threadgroup uint   cand_meta[2048];
    threadgroup ushort beam_st[1024];
    threadgroup float  beam_cost[1024];

    const device float* x = tiles_in + ulong(tgid) * 256ul;
    const device float* hw = P.use_hweight ? (h_weights + ulong(tgid) * 256ul) : nullptr;
    device ushort* bp_tile = bp_beam + ulong(tgid) * (256ul * 1024ul);

    if (tid == 0) {
        beam_st[0] = 0x5A5Au;
        beam_cost[0] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint B_cur = 1u;
    for (uint p = 0u; p < 256u; ++p) {
        const uint kp = (p & 1u) ? ko : ke;
        const uint m = 1u << kp;
        const float xp = x[p], wp = hw ? hw[p] : 1.0f;
        const float base_cost = beam_cost[0];
        uint n_cand;

        if (B_cur * m <= 2048u) {
            n_cand = B_cur * m;
            for (uint idx = tid; idx < n_cand; idx += 256u) {
                uint b = idx >> kp;
                uint sym = idx & (m - 1u);
                uint s_next = ((uint(beam_st[b]) << kp) | sym) & 0xFFFFu;
                float d = xp - cb_tfq5(s_next, lut2048);
                float c = (beam_cost[b] - base_cost) + wp * (d * d);
                cand_cost[idx] = c;
                cand_meta[idx] = (s_next << 16) | (b << 5) | sym;
            }
        } else {
            n_cand = B_cur * 2u;
            for (uint b = tid; b < B_cur; b += 256u) {
                uint pst = uint(beam_st[b]);
                float pc = beam_cost[b] - base_cost;
                float c0 = 1e38f, c1 = 1e38f;
                uint  m0 = 0xFFFFFFFFu, m1 = 0xFFFFFFFFu;
                for (uint sym = 0u; sym < m; ++sym) {
                    uint s_next = ((pst << kp) | sym) & 0xFFFFu;
                    float d = xp - cb_tfq5(s_next, lut2048);
                    float c = pc + wp * (d * d);
                    uint meta = (s_next << 16) | (b << 5) | sym;
                    if (c < c0 || (c == c0 && meta < m0)) {
                        c1 = c0; m1 = m0;
                        c0 = c;  m0 = meta;
                    } else if (c < c1 || (c == c1 && meta < m1)) {
                        c1 = c;  m1 = meta;
                    }
                }
                cand_cost[2u * b + 0u] = c0; cand_meta[2u * b + 0u] = m0;
                cand_cost[2u * b + 1u] = c1; cand_meta[2u * b + 1u] = m1;
            }
        }
        for (uint idx = n_cand + tid; idx < 2048u; idx += 256u) {
            cand_cost[idx] = 1e38f;
            cand_meta[idx] = 0xFFFFFFFFu;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Deterministic bitonic sort on strict total order (cost, meta).
        for (uint k = 2u; k <= 2048u; k <<= 1) {
            for (uint j = k >> 1; j > 0u; j >>= 1) {
                for (uint idx = tid; idx < 1024u; idx += 256u) {
                    uint lo = idx & (j - 1u);
                    uint i = ((idx - lo) << 1) | lo;
                    uint ixj = i | j;
                    bool asc = ((i & k) == 0u);
                    float ci = cand_cost[i], cj = cand_cost[ixj];
                    uint  mi = cand_meta[i], mj = cand_meta[ixj];
                    bool i_lt_j = (ci < cj) || (ci == cj && mi < mj);
                    if (asc ? !i_lt_j : i_lt_j) {
                        cand_cost[i] = cj; cand_meta[i] = mj;
                        cand_cost[ixj] = ci; cand_meta[ixj] = mi;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        uint B_next = min(n_cand, 1024u);
        device ushort* bpp = bp_tile + ulong(p) * 1024ul;
        for (uint b = tid; b < B_next; b += 256u) {
            uint meta = cand_meta[b];
            beam_st[b] = ushort(meta >> 16);
            beam_cost[b] = cand_cost[b];
            bpp[b] = ushort(meta & 0x7FFFu);
        }
        B_cur = B_next;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0) {
        uchar syms[256];
        uint b = 0u;
        for (int p = 255; p >= 0; --p) {
            uint rec = uint(bp_tile[ulong(p) * 1024ul + b]);
            syms[p] = uchar(rec & 31u);
            b = rec >> 5;
        }
        finalize_tile_pack(syms, x, lut2048, words_out, q_out, stats_out, tgid, ke, ko, P.rate_x2, P.write_q);
    }
}
