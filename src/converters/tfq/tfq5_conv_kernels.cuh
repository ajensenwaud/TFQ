#pragma once
// ============================================================================
// Deterministic CUDA & AMD ROCm/HIP GPU Converter Kernels for TFQ5
// (100% Bit-Identical to convert.metal across NVIDIA CUDA, AMD CDNA3 wave64 & RDNA3 wave32)
// Shared by convert.cu (dense) and convert_moe.cu (Frontier MoE).
//   CUDA: --fmad=false --prec-div=true --prec-sqrt=true -Xcompiler -ffp-contract=off
//   HIP:  -x hip -O3 -std=c++17 --offload-arch=gfx942 -ffp-contract=off -fno-fast-math
//
// Bit-exact Viterbi optimizations (bit-packed backpointers, compile-time <KE,KO>
// specialization + branchless select + __launch_bounds__, 72 KiB SMEM s_cost
// for 2.0 bpw, and parallel backward decode/pack) inspired by
// MiaAI-Lab/exl3-fast-quant (MIT).
// ============================================================================
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP__) || defined(__HIPCC__)
#define TFQ5_HIP_BACKEND 1
#ifndef __HIP_PLATFORM_AMD__
#define __HIP_PLATFORM_AMD__ 1
#endif
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#define TFQ5_SHFL_XOR(val, delta) __shfl_xor((val), (delta), 32)
#define TFQ5_LDG(ptr) (*(ptr))
// CUDA -> HIP runtime API aliases shared by convert.cu and convert_moe.cu
#define cudaError_t               hipError_t
#define cudaSuccess               hipSuccess
#define cudaGetErrorString        hipGetErrorString
#define cudaGetLastError          hipGetLastError
#define cudaDeviceProp            hipDeviceProp_t
#define cudaGetDeviceProperties   hipGetDeviceProperties
#define cudaMemGetInfo            hipMemGetInfo
#define cudaMalloc                hipMalloc
#define cudaFree                  hipFree
#define cudaMemcpy                hipMemcpy
#define cudaMemcpyAsync           hipMemcpyAsync
#define cudaMemcpyHostToDevice    hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost    hipMemcpyDeviceToHost
#define cudaDeviceSynchronize     hipDeviceSynchronize
#define cudaStream_t              hipStream_t
#define cudaStreamCreate          hipStreamCreate
#define cudaStreamDestroy         hipStreamDestroy
#define cudaStreamSynchronize     hipStreamSynchronize
#define cudaHostAlloc             hipHostMalloc
#define cudaHostAllocDefault      hipHostMallocDefault
#define cudaFreeHost              hipHostFree
#else
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#define TFQ5_SHFL_XOR(val, delta) __shfl_xor_sync(0xFFFFFFFFu, (val), (delta))
#define TFQ5_LDG(ptr) __ldg(ptr)
#endif
#include <cstdint>
#include <cmath>

__device__ __forceinline__ float tfq5_det_warp_sum(float v) {
    v = v + TFQ5_SHFL_XOR(v, 16);
    v = v + TFQ5_SHFL_XOR(v, 8);
    v = v + TFQ5_SHFL_XOR(v, 4);
    v = v + TFQ5_SHFL_XOR(v, 2);
    v = v + TFQ5_SHFL_XOR(v, 1);
    return v;
}

__device__ __forceinline__ void fwht128_warp4(float4& v, uint32_t lane) {
    #pragma unroll
    for (int d = 1; d <= 16; d <<= 1) {
        float4 o;
        o.x = TFQ5_SHFL_XOR(v.x, d);
        o.y = TFQ5_SHFL_XOR(v.y, d);
        o.z = TFQ5_SHFL_XOR(v.z, d);
        o.w = TFQ5_SHFL_XOR(v.w, d);
        bool keep = ((lane & (uint32_t)d) == 0u);
        v.x = keep ? (v.x + o.x) : (o.x - v.x);
        v.y = keep ? (v.y + o.y) : (o.y - v.y);
        v.z = keep ? (v.z + o.z) : (o.z - v.z);
        v.w = keep ? (v.w + o.w) : (o.w - v.w);
    }
    float a0 = v.x + v.y, b0 = v.x - v.y;
    float a1 = v.z + v.w, b1 = v.z - v.w;
    constexpr float inv = 0.08838834764831845f;
    v = make_float4((a0 + a1) * inv, (b0 + b1) * inv, (a0 - a1) * inv, (b0 - b1) * inv);
}

__global__ void tfq5_row_fwht_k(const float* __restrict__ W_in, float* __restrict__ W_tmp, uint32_t R, uint32_t C) {
    uint32_t r = blockIdx.y, bc = blockIdx.x, c0 = bc * 128u, lane = threadIdx.x;
    if (r >= R || c0 >= C) return;
    const float* row = W_in + (uint64_t)r * C + c0;
    float4 v = make_float4(row[lane + 0u], row[lane + 32u], row[lane + 64u], row[lane + 96u]);
    fwht128_warp4(v, lane);
    float* dst = W_tmp + (uint64_t)r * C + c0;
    dst[lane +  0u] = v.x;
    dst[lane + 32u] = v.y;
    dst[lane + 64u] = v.z;
    dst[lane + 96u] = v.w;
}

__global__ void tfq5_col_fwht_ss_k(
    const float* __restrict__ W_tmp, float* __restrict__ W_rot, float* __restrict__ col_ss,
    uint32_t R, uint32_t C
) {
    uint32_t c = blockIdx.x, br = blockIdx.y, r0 = br * 128u, lane = threadIdx.x;
    if (c >= C || r0 >= R) return;
    float4 v = make_float4(
        W_tmp[(uint64_t)(r0 + lane +  0u) * C + c],
        W_tmp[(uint64_t)(r0 + lane + 32u) * C + c],
        W_tmp[(uint64_t)(r0 + lane + 64u) * C + c],
        W_tmp[(uint64_t)(r0 + lane + 96u) * C + c]
    );
    fwht128_warp4(v, lane);
    W_rot[(uint64_t)(r0 + lane +  0u) * C + c] = v.x;
    W_rot[(uint64_t)(r0 + lane + 32u) * C + c] = v.y;
    W_rot[(uint64_t)(r0 + lane + 64u) * C + c] = v.z;
    W_rot[(uint64_t)(r0 + lane + 96u) * C + c] = v.w;
    float ss = tfq5_det_warp_sum((v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w));
    uint32_t bi = br * (C >> 7) + (c >> 7);
    if (lane == 0u) col_ss[(uint64_t)bi * 128ull + (c & 127u)] = ss;
}

__global__ void tfq5_finalize_scales_k(
    const float* __restrict__ col_ss, __half* __restrict__ scales_f16,
    uint32_t n_blocks, float cb_scale
) {
    uint32_t bi = blockIdx.x, lane = threadIdx.x;
    if (bi >= n_blocks) return;
    const float* cs = col_ss + (uint64_t)bi * 128ull;
    float s = tfq5_det_warp_sum((cs[lane + 0u] + cs[lane + 32u]) + (cs[lane + 64u] + cs[lane + 96u]));
    if (lane == 0u) {
        if (s > 0.0f) {
            scales_f16[bi] = __float2half_rn(sqrtf(s * (1.0f / 16384.0f) + 1e-12f) * cb_scale);
        } else {
            scales_f16[bi] = __ushort_as_half((unsigned short)0u);
        }
    }
}

__global__ void tfq5_extract_tiles_k(
    const float* __restrict__ W_rot, const __half* __restrict__ scales_f16,
    float* __restrict__ tiles_out, float* __restrict__ drift_out,
    uint32_t R, uint32_t C, float rate_mse
) {
    uint32_t n_bc = C >> 7;
    uint32_t n_br = R >> 7;
    uint32_t total_tiles = n_br * n_bc * 64u;
    uint32_t tgid = blockIdx.x;
    if (tgid >= total_tiles) return;

    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5, lane = tid & 31u;

    uint32_t blk_idx = tgid >> 6;
    uint32_t t_in_blk = tgid & 63u;
    uint32_t br = blk_idx / n_bc;
    uint32_t bc = blk_idx - br * n_bc;
    uint32_t tc8 = t_in_blk >> 3;
    uint32_t tr8 = t_in_blk & 7u;

    uint32_t p = tid;
    uint32_t l = p >> 3;
    uint32_t j = p & 7u;
    uint32_t out_r = (l >> 2) + 8u * (j >> 2);
    uint32_t in_c  = 2u * (l & 3u) + (j & 1u) + 8u * ((j >> 1) & 1u);

    uint32_t gr = br * 128u + tr8 * 16u + out_r;
    uint32_t gc = bc * 128u + tc8 * 16u + in_c;
    float sc = __half2float(scales_f16[blk_idx]);
    float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    float xv = W_rot[(uint64_t)gr * C + gc] * inv_sc;
    tiles_out[(uint64_t)tgid * 256ull + p] = xv;

    float sg_e = tfq5_det_warp_sum(xv * xv);
    __shared__ float sm_e[8];
    if (lane == 0u) sm_e[warp] = sg_e;
    __syncthreads();
    if (tid == 0u) {
        float tot = ((sm_e[0] + sm_e[1]) + (sm_e[2] + sm_e[3]))
                  + ((sm_e[4] + sm_e[5]) + (sm_e[6] + sm_e[7]));
        drift_out[tgid] = (tot * (1.0f / 256.0f)) * rate_mse;
    }
}

__device__ __forceinline__ float cb_tfq5(uint32_t s, const __half* __restrict__ lut2048) {
    return __half2float(TFQ5_LDG(&lut2048[(s * 0x61C88647u) >> 21]));
}

__device__ __forceinline__ uint32_t dev_reduce_argmin(
    float v, uint32_t s, float* dc, uint32_t* ds, uint32_t warp, uint32_t lane, uint32_t n_warps
) {
    float mv = v;
    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
        float ov = TFQ5_SHFL_XOR(mv, d);
        mv = (ov < mv) ? ov : mv;
    }
    uint32_t ms = (v == mv) ? s : 0xFFFFFFFFu;
    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
        uint32_t os = TFQ5_SHFL_XOR(ms, d);
        ms = (os < ms) ? os : ms;
    }
    if (lane == 0u) { dc[warp] = mv; ds[warp] = ms; }
    __threadfence_block();
    __syncthreads();
    float gv = (lane < n_warps) ? dc[lane] : 1e38f;
    uint32_t gs = (lane < n_warps) ? ds[lane] : 0xFFFFFFFFu;
    float gmv = gv;
    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
        float ov = TFQ5_SHFL_XOR(gmv, d);
        gmv = (ov < gmv) ? ov : gmv;
    }
    uint32_t gms = (gv == gmv) ? gs : 0xFFFFFFFFu;
    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
        uint32_t os = TFQ5_SHFL_XOR(gms, d);
        gms = (os < gms) ? os : gms;
    }
    return gms;
}

__device__ __forceinline__ void finalize_tile_pack(
    const uint8_t (&syms)[256],
    const float* __restrict__ x,
    const __half* __restrict__ lut2048,
    uint32_t* __restrict__ words_out,
    float* __restrict__ q_out,
    float* __restrict__ stats_out,
    uint32_t tgid,
    uint32_t ke,
    uint32_t ko,
    uint32_t rate_x2,
    uint32_t write_q
) {
    const uint32_t nw = 4u * rate_x2;
    uint32_t* wo = words_out + (uint64_t)tgid * nw;
    for (uint32_t w = 0u; w < nw; ++w) wo[w] = 0u;

    uint32_t st = 0x5A5Au;
    uint32_t bit_pos = 0u;
    float s_xx = 0.0f, s_xq = 0.0f, s_qq = 0.0f;
    float* qo = write_q ? (q_out + (uint64_t)tgid * 256ull) : nullptr;

    for (uint32_t p = 0u; p < 256u; ++p) {
        uint32_t kp = (p & 1u) ? ko : ke;
        uint32_t sym = (uint32_t)syms[p] & ((1u << kp) - 1u);
        st = ((st << kp) | sym) & 0xFFFFu;
        float qv = cb_tfq5(st, lut2048);
        if (write_q) qo[p] = qv;
        float xv = x[p];
        s_xx = s_xx + xv * xv;
        s_xq = s_xq + xv * qv;
        s_qq = s_qq + qv * qv;

        for (int b = (int)kp - 1; b >= 0; --b) {
            if ((sym >> (uint32_t)b) & 1u) {
                uint32_t w = bit_pos >> 5;
                uint32_t off = 31u - (bit_pos & 31u);
                wo[w] |= (1u << off);
            }
            ++bit_pos;
        }
    }
    stats_out[(uint64_t)tgid * 3ull + 0ull] = s_xx;
    stats_out[(uint64_t)tgid * 3ull + 1ull] = s_xq;
    stats_out[(uint64_t)tgid * 3ull + 2ull] = s_qq;
}

template <uint32_t KE>
struct Tfq5BpLayout {
    static constexpr uint32_t ROW_BYTES = (KE >= 4u) ? 2048u : 4096u;
};

template <uint32_t KN>
__device__ __forceinline__ uint32_t tfq5_unpack_bp(const uint8_t* __restrict__ bp_row, uint32_t r_prev) {
    if constexpr (KN == 1u) {
        return ((uint32_t)bp_row[r_prev >> 3u] >> (r_prev & 7u)) & 1u;
    } else if constexpr (KN == 2u) {
        return ((uint32_t)bp_row[r_prev >> 2u] >> ((r_prev & 3u) << 1u)) & 3u;
    } else if constexpr (KN <= 4u) {
        return ((uint32_t)bp_row[r_prev >> 1u] >> ((r_prev & 1u) << 2u)) & 15u;
    } else {
        return (uint32_t)bp_row[r_prev];
    }
}

__device__ __forceinline__ __half tfq5_quant_half(float b, float drift, __half INF_H) {
    return (b < 1e30f) ? __float2half_rn(fminf(fmaxf(b - drift, -60000.0f), 60000.0f)) : INF_H;
}

template <uint32_t KP, uint32_t KN, bool USE_SCOST, uint32_t BLOCK_THREADS>
__device__ __forceinline__ void tfq5_viterbi_step(
    const __half* __restrict__ src,
    __half* __restrict__ dst,
    const float* __restrict__ s_cost,
    const __half* __restrict__ lut2048,
    uint8_t* __restrict__ bpp,
    float xp,
    float wp,
    float drift,
    uint32_t tid
) {
    static constexpr uint32_t K_MUL1 = 0x61C88647u;
    static constexpr uint32_t K_MUL2 = 0xC3910C8Eu; // 2 * K_MUL1 mod 2^32
    static constexpr uint32_t K_MUL3 = 0x255992D5u; // 3 * K_MUL1 mod 2^32
    static constexpr uint32_t K_MUL4 = 0x8722191Cu; // 4 * K_MUL1 mod 2^32
    static constexpr uint32_t K_MUL5 = 0xE8EA9F63u; // 5 * K_MUL1 mod 2^32
    static constexpr uint32_t K_MUL6 = 0x4AB325AAu; // 6 * K_MUL1 mod 2^32
    static constexpr uint32_t K_MUL7 = 0xAC7BABF1u; // 7 * K_MUL1 mod 2^32
    static constexpr uint32_t RN = 65536u >> KN;
    static constexpr uint32_t MN = 1u << KN;
    static constexpr uint32_t SH = 16u - KN;
    static constexpr uint32_t H_STEP_U = K_MUL1 << SH;
    const __half INF_H = __ushort_as_half((unsigned short)0x7C00u);
    if constexpr (USE_SCOST) {
        (void)lut2048; (void)xp; (void)wp;
    } else {
        (void)s_cost;
    }

    if constexpr (KP >= 3u && KN >= 2u) {
        // 8-way rn-unrolled src reuse (1 SMEM load -> 8 transitions) + coalesced uint16/uint32/uchar4x2 bp stores
        static constexpr uint32_t RN8 = RN >> 3u;
        static constexpr uint32_t U_SH = SH - KP;
        for (uint32_t k = tid; k < RN8; k += BLOCK_THREADS) {
            const uint32_t rn0 = k << 3u;
            const uint32_t r_hi = rn0 >> KP;
            uint32_t hb = rn0 * K_MUL1;
            float b0 = 1e38f, b1 = 1e38f, b2 = 1e38f, b3 = 1e38f;
            float b4 = 1e38f, b5 = 1e38f, b6 = 1e38f, b7 = 1e38f;
            uint32_t u0 = 0u, u1 = 0u, u2 = 0u, u3 = 0u;
            uint32_t u4 = 0u, u5 = 0u, u6 = 0u, u7 = 0u;
            #pragma unroll 2
            for (uint32_t u = 0u; u < MN; ++u) {
                const float prev = __half2float(src[(u << U_SH) | r_hi]);
                float c0, c1, c2, c3, c4, c5, c6, c7;
                if constexpr (USE_SCOST) {
                    c0 = prev + s_cost[hb >> 21];
                    c1 = prev + s_cost[(hb + K_MUL1) >> 21];
                    c2 = prev + s_cost[(hb + K_MUL2) >> 21];
                    c3 = prev + s_cost[(hb + K_MUL3) >> 21];
                    c4 = prev + s_cost[(hb + K_MUL4) >> 21];
                    c5 = prev + s_cost[(hb + K_MUL5) >> 21];
                    c6 = prev + s_cost[(hb + K_MUL6) >> 21];
                    c7 = prev + s_cost[(hb + K_MUL7) >> 21];
                } else {
                    const float d0 = xp - __half2float(TFQ5_LDG(&lut2048[hb >> 21]));
                    const float d1 = xp - __half2float(TFQ5_LDG(&lut2048[(hb + K_MUL1) >> 21]));
                    const float d2 = xp - __half2float(TFQ5_LDG(&lut2048[(hb + K_MUL2) >> 21]));
                    const float d3 = xp - __half2float(TFQ5_LDG(&lut2048[(hb + K_MUL3) >> 21]));
                    const float d4 = xp - __half2float(TFQ5_LDG(&lut2048[(hb + K_MUL4) >> 21]));
                    const float d5 = xp - __half2float(TFQ5_LDG(&lut2048[(hb + K_MUL5) >> 21]));
                    const float d6 = xp - __half2float(TFQ5_LDG(&lut2048[(hb + K_MUL6) >> 21]));
                    const float d7 = xp - __half2float(TFQ5_LDG(&lut2048[(hb + K_MUL7) >> 21]));
                    c0 = prev + wp * (d0 * d0);
                    c1 = prev + wp * (d1 * d1);
                    c2 = prev + wp * (d2 * d2);
                    c3 = prev + wp * (d3 * d3);
                    c4 = prev + wp * (d4 * d4);
                    c5 = prev + wp * (d5 * d5);
                    c6 = prev + wp * (d6 * d6);
                    c7 = prev + wp * (d7 * d7);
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
            const uint32_t p01 = (uint32_t)__half_as_ushort(tfq5_quant_half(b0, drift, INF_H)) | ((uint32_t)__half_as_ushort(tfq5_quant_half(b1, drift, INF_H)) << 16);
            const uint32_t p23 = (uint32_t)__half_as_ushort(tfq5_quant_half(b2, drift, INF_H)) | ((uint32_t)__half_as_ushort(tfq5_quant_half(b3, drift, INF_H)) << 16);
            const uint32_t p45 = (uint32_t)__half_as_ushort(tfq5_quant_half(b4, drift, INF_H)) | ((uint32_t)__half_as_ushort(tfq5_quant_half(b5, drift, INF_H)) << 16);
            const uint32_t p67 = (uint32_t)__half_as_ushort(tfq5_quant_half(b6, drift, INF_H)) | ((uint32_t)__half_as_ushort(tfq5_quant_half(b7, drift, INF_H)) << 16);
            *reinterpret_cast<uint2*>(dst + rn0)      = make_uint2(p01, p23);
            *reinterpret_cast<uint2*>(dst + rn0 + 4u) = make_uint2(p45, p67);
            if constexpr (KN == 2u) {
                reinterpret_cast<uint16_t*>(bpp)[k] = (uint16_t)(
                    u0 | (u1 << 2u) | (u2 << 4u) | (u3 << 6u) |
                    (u4 << 8u) | (u5 << 10u) | (u6 << 12u) | (u7 << 14u)
                );
            } else if constexpr (KN <= 4u) {
                reinterpret_cast<uint32_t*>(bpp)[k] =
                    u0 | (u1 << 4u) | (u2 << 8u) | (u3 << 12u) |
                    (u4 << 16u) | (u5 << 20u) | (u6 << 24u) | (u7 << 28u);
            } else {
                *reinterpret_cast<uchar4*>(bpp + rn0)      = make_uchar4((uint8_t)u0, (uint8_t)u1, (uint8_t)u2, (uint8_t)u3);
                *reinterpret_cast<uchar4*>(bpp + rn0 + 4u) = make_uchar4((uint8_t)u4, (uint8_t)u5, (uint8_t)u6, (uint8_t)u7);
            }
        }
    } else if constexpr (KP == 2u && KN >= 2u) {
        static constexpr uint32_t RN4 = RN >> 2u;
        static constexpr uint32_t U_SH = SH - KP;
        for (uint32_t k = tid; k < RN4; k += BLOCK_THREADS) {
            const uint32_t rn0 = k << 2u;
            const uint32_t r_hi = rn0 >> KP;
            uint32_t hb = rn0 * K_MUL1;
            float b0 = 1e38f, b1 = 1e38f, b2 = 1e38f, b3 = 1e38f;
            uint32_t u0 = 0u, u1 = 0u, u2 = 0u, u3 = 0u;
            #pragma unroll
            for (uint32_t u = 0u; u < MN; ++u) {
                const float prev = __half2float(src[(u << U_SH) | r_hi]);
                float c0, c1, c2, c3;
                if constexpr (USE_SCOST) {
                    c0 = prev + s_cost[hb >> 21];
                    c1 = prev + s_cost[(hb + K_MUL1) >> 21];
                    c2 = prev + s_cost[(hb + K_MUL2) >> 21];
                    c3 = prev + s_cost[(hb + K_MUL3) >> 21];
                } else {
                    const float d0 = xp - __half2float(TFQ5_LDG(&lut2048[hb >> 21]));
                    const float d1 = xp - __half2float(TFQ5_LDG(&lut2048[(hb + K_MUL1) >> 21]));
                    const float d2 = xp - __half2float(TFQ5_LDG(&lut2048[(hb + K_MUL2) >> 21]));
                    const float d3 = xp - __half2float(TFQ5_LDG(&lut2048[(hb + K_MUL3) >> 21]));
                    c0 = prev + wp * (d0 * d0);
                    c1 = prev + wp * (d1 * d1);
                    c2 = prev + wp * (d2 * d2);
                    c3 = prev + wp * (d3 * d3);
                }
                const bool t0 = (c0 < b0); b0 = t0 ? c0 : b0; u0 = t0 ? u : u0;
                const bool t1 = (c1 < b1); b1 = t1 ? c1 : b1; u1 = t1 ? u : u1;
                const bool t2 = (c2 < b2); b2 = t2 ? c2 : b2; u2 = t2 ? u : u2;
                const bool t3 = (c3 < b3); b3 = t3 ? c3 : b3; u3 = t3 ? u : u3;
                hb += H_STEP_U;
            }
            const uint32_t p01 = (uint32_t)__half_as_ushort(tfq5_quant_half(b0, drift, INF_H)) | ((uint32_t)__half_as_ushort(tfq5_quant_half(b1, drift, INF_H)) << 16);
            const uint32_t p23 = (uint32_t)__half_as_ushort(tfq5_quant_half(b2, drift, INF_H)) | ((uint32_t)__half_as_ushort(tfq5_quant_half(b3, drift, INF_H)) << 16);
            *reinterpret_cast<uint2*>(dst + rn0) = make_uint2(p01, p23);
            if constexpr (KN == 2u) {
                bpp[k] = (uint8_t)(u0 | (u1 << 2u) | (u2 << 4u) | (u3 << 6u));
            } else {
                reinterpret_cast<uint16_t*>(bpp)[k] = (uint16_t)(u0 | (u1 << 4u) | (u2 << 8u) | (u3 << 12u));
            }
        }
    } else if constexpr (KP == 1u && KN == 2u) {
        // 1.5 bpw even step: RN=16384, MN=4, SH=14, 2-way src reuse x2 -> 4 states/iter -> 2-bit packed bp (4096 B)
        static constexpr uint32_t RN4 = RN >> 2u; // 4096
        for (uint32_t k = tid; k < RN4; k += BLOCK_THREADS) {
            const uint32_t rn0 = k << 2u;
            const uint32_t r_hi0 = k << 1u;
            const uint32_t r_hi1 = r_hi0 | 1u;
            uint32_t hb = rn0 * K_MUL1;
            float b0 = 1e38f, b1 = 1e38f, b2 = 1e38f, b3 = 1e38f;
            uint32_t u0 = 0u, u1 = 0u, u2 = 0u, u3 = 0u;
            #pragma unroll
            for (uint32_t u = 0u; u < 4u; ++u) {
                const float prev0 = __half2float(src[(u << 13u) | r_hi0]);
                const float prev1 = __half2float(src[(u << 13u) | r_hi1]);
                float c0, c1, c2, c3;
                if constexpr (USE_SCOST) {
                    c0 = prev0 + s_cost[hb >> 21];
                    c1 = prev0 + s_cost[(hb + K_MUL1) >> 21];
                    c2 = prev1 + s_cost[(hb + K_MUL2) >> 21];
                    c3 = prev1 + s_cost[(hb + K_MUL3) >> 21];
                } else {
                    const float d0 = xp - __half2float(TFQ5_LDG(&lut2048[hb >> 21]));
                    const float d1 = xp - __half2float(TFQ5_LDG(&lut2048[(hb + K_MUL1) >> 21]));
                    const float d2 = xp - __half2float(TFQ5_LDG(&lut2048[(hb + K_MUL2) >> 21]));
                    const float d3 = xp - __half2float(TFQ5_LDG(&lut2048[(hb + K_MUL3) >> 21]));
                    c0 = prev0 + wp * (d0 * d0);
                    c1 = prev0 + wp * (d1 * d1);
                    c2 = prev1 + wp * (d2 * d2);
                    c3 = prev1 + wp * (d3 * d3);
                }
                const bool t0 = (c0 < b0); b0 = t0 ? c0 : b0; u0 = t0 ? u : u0;
                const bool t1 = (c1 < b1); b1 = t1 ? c1 : b1; u1 = t1 ? u : u1;
                const bool t2 = (c2 < b2); b2 = t2 ? c2 : b2; u2 = t2 ? u : u2;
                const bool t3 = (c3 < b3); b3 = t3 ? c3 : b3; u3 = t3 ? u : u3;
                hb += H_STEP_U;
            }
            const uint32_t p01 = (uint32_t)__half_as_ushort(tfq5_quant_half(b0, drift, INF_H)) | ((uint32_t)__half_as_ushort(tfq5_quant_half(b1, drift, INF_H)) << 16);
            const uint32_t p23 = (uint32_t)__half_as_ushort(tfq5_quant_half(b2, drift, INF_H)) | ((uint32_t)__half_as_ushort(tfq5_quant_half(b3, drift, INF_H)) << 16);
            *reinterpret_cast<uint2*>(dst + rn0) = make_uint2(p01, p23);
            bpp[k] = (uint8_t)(u0 | (u1 << 2u) | (u2 << 4u) | (u3 << 6u));
        }
    } else {
        // 1.5 bpw odd step (KP=2, KN=1): RN=32768, MN=2, SH=15 -> 8 states/iter -> 1-bit packed bp (4096 B)
        static constexpr uint32_t RN8 = RN >> 3u; // 4096
        static constexpr uint32_t U_SH = SH - KP; // 13
        for (uint32_t k = tid; k < RN8; k += BLOCK_THREADS) {
            const uint32_t rn0 = k << 3u;
            uint32_t packed_u = 0u;
            #pragma unroll
            for (uint32_t half_i = 0u; half_i < 2u; ++half_i) {
                const uint32_t rna = rn0 + (half_i << 2u);
                const uint32_t r_hi = rna >> KP;
                uint32_t hb = rna * K_MUL1;
                float b0 = 1e38f, b1 = 1e38f, b2 = 1e38f, b3 = 1e38f;
                uint32_t u0 = 0u, u1 = 0u, u2 = 0u, u3 = 0u;
                #pragma unroll
                for (uint32_t u = 0u; u < 2u; ++u) {
                    const float prev = __half2float(src[(u << U_SH) | r_hi]);
                    float c0, c1, c2, c3;
                    if constexpr (USE_SCOST) {
                        c0 = prev + s_cost[hb >> 21];
                        c1 = prev + s_cost[(hb + K_MUL1) >> 21];
                        c2 = prev + s_cost[(hb + K_MUL2) >> 21];
                        c3 = prev + s_cost[(hb + K_MUL3) >> 21];
                    } else {
                        const float d0 = xp - __half2float(TFQ5_LDG(&lut2048[hb >> 21]));
                        const float d1 = xp - __half2float(TFQ5_LDG(&lut2048[(hb + K_MUL1) >> 21]));
                        const float d2 = xp - __half2float(TFQ5_LDG(&lut2048[(hb + K_MUL2) >> 21]));
                        const float d3 = xp - __half2float(TFQ5_LDG(&lut2048[(hb + K_MUL3) >> 21]));
                        c0 = prev + wp * (d0 * d0);
                        c1 = prev + wp * (d1 * d1);
                        c2 = prev + wp * (d2 * d2);
                        c3 = prev + wp * (d3 * d3);
                    }
                    const bool t0 = (c0 < b0); b0 = t0 ? c0 : b0; u0 = t0 ? u : u0;
                    const bool t1 = (c1 < b1); b1 = t1 ? c1 : b1; u1 = t1 ? u : u1;
                    const bool t2 = (c2 < b2); b2 = t2 ? c2 : b2; u2 = t2 ? u : u2;
                    const bool t3 = (c3 < b3); b3 = t3 ? c3 : b3; u3 = t3 ? u : u3;
                    hb += H_STEP_U;
                }
                const uint32_t p01 = (uint32_t)__half_as_ushort(tfq5_quant_half(b0, drift, INF_H)) | ((uint32_t)__half_as_ushort(tfq5_quant_half(b1, drift, INF_H)) << 16);
                const uint32_t p23 = (uint32_t)__half_as_ushort(tfq5_quant_half(b2, drift, INF_H)) | ((uint32_t)__half_as_ushort(tfq5_quant_half(b3, drift, INF_H)) << 16);
                *reinterpret_cast<uint2*>(dst + rna) = make_uint2(p01, p23);
                packed_u |= (u0 | (u1 << 1u) | (u2 << 2u) | (u3 << 3u)) << (half_i << 2u);
            }
            bpp[k] = (uint8_t)packed_u;
        }
    }
}

template <uint32_t KE, uint32_t KO>
__device__ __forceinline__ void finalize_tile_pack_parallel(
    void* smem_scratch, // >= 3840 bytes, 4-byte aligned, dead after best_s reduction
    const uint8_t* __restrict__ bp_base,
    uint32_t best_s,
    const float* __restrict__ x,
    const __half* __restrict__ lut2048,
    uint32_t* __restrict__ words_out,
    float* __restrict__ q_out,
    float* __restrict__ stats_out,
    uint32_t tgid,
    uint32_t write_q,
    uint32_t tid
) {
    static constexpr uint32_t RATE_X2 = KE + KO;
    static constexpr uint32_t NW = 4u * RATE_X2;
    static constexpr uint64_t BP_ROW_BYTES = (uint64_t)Tfq5BpLayout<KE>::ROW_BYTES;

    float*    sh_xx     = reinterpret_cast<float*>(smem_scratch);
    float*    sh_xq     = sh_xx + 256u;
    float*    sh_qq     = sh_xq + 256u;
    uint16_t* sh_states = reinterpret_cast<uint16_t*>(sh_qq + 256u);
    uint8_t*  sh_syms   = reinterpret_cast<uint8_t*>(sh_states + 256u);

    __syncthreads(); // ensure all threads finished reading M0/M1/s_cost before aliasing

    if (tid == 0u) {
        uint32_t st = best_s;
        for (int p = 255; p >= 0; --p) {
            sh_states[p] = (uint16_t)st;
            if ((p & 1) != 0) {
                sh_syms[p] = (uint8_t)(st & ((1u << KO) - 1u));
                const uint32_t r_prev = st >> KO;
                const uint32_t u = tfq5_unpack_bp<KO>(bp_base + (uint64_t)(p - 1) * BP_ROW_BYTES, r_prev);
                st = (u << (16u - KO)) | r_prev;
            } else {
                sh_syms[p] = (uint8_t)(st & ((1u << KE) - 1u));
                if (p > 0) {
                    const uint32_t r_prev = st >> KE;
                    const uint32_t u = tfq5_unpack_bp<KE>(bp_base + (uint64_t)(p - 1) * BP_ROW_BYTES, r_prev);
                    st = (u << (16u - KE)) | r_prev;
                }
            }
        }
    }
    __syncthreads();

    // 256-way parallel LUT decode, q_out write, and product evaluation
    float* qo = write_q ? (q_out + (uint64_t)tgid * 256ull) : nullptr;
    if (tid < 256u) {
        const float qv = cb_tfq5((uint32_t)sh_states[tid], lut2048);
        if (write_q) qo[tid] = qv;
        const float xv = x[tid];
        sh_xx[tid] = xv * xv;
        sh_xq[tid] = xv * qv;
        sh_qq[tid] = qv * qv;
    }
    __syncthreads();

    // 4-wavefront concurrent finalize (distinct waves on both wave32 CUDA and wave64 AMD CDNA3!):
    //   wave 0 (tid=0):   bit-exact sequential FP32 sum of sh_xx[0..255]
    //   wave 1 (tid=64):  bit-exact sequential FP32 sum of sh_xq[0..255]
    //   wave 2 (tid=128): bit-exact sequential FP32 sum of sh_qq[0..255]
    //   wave 3 (tid=192..192+NW-1): NW-way parallel word bit-packing -> words_out
    if (tid == 0u) {
        float s = 0.0f;
        for (uint32_t p = 0u; p < 256u; ++p) s = s + sh_xx[p];
        stats_out[(uint64_t)tgid * 3ull + 0ull] = s;
    } else if (tid == 64u) {
        float s = 0.0f;
        for (uint32_t p = 0u; p < 256u; ++p) s = s + sh_xq[p];
        stats_out[(uint64_t)tgid * 3ull + 1ull] = s;
    } else if (tid == 128u) {
        float s = 0.0f;
        for (uint32_t p = 0u; p < 256u; ++p) s = s + sh_qq[p];
        stats_out[(uint64_t)tgid * 3ull + 2ull] = s;
    } else if (tid >= 192u && tid < 192u + NW) {
        const uint32_t w = tid - 192u;
        const uint32_t b0 = w << 5u;
        const uint32_t b1 = b0 + 32u;
        const uint32_t pair0 = b0 / RATE_X2;
        uint32_t p = pair0 << 1u;
        uint32_t bp = pair0 * RATE_X2;
        uint32_t word = 0u;
        while (p < 256u && bp < b1) {
            const uint32_t kp = (p & 1u) ? KO : KE;
            const uint32_t be = bp + kp;
            if (be > b0) {
                uint32_t val = (uint32_t)sh_syms[p];
                if (bp < b0) {
                    val &= (1u << (be - b0)) - 1u;
                }
                const int shift = (int)b1 - (int)be;
                if (shift >= 0) {
                    word |= (val << (uint32_t)shift);
                } else {
                    word |= (val >> (uint32_t)(-shift));
                }
            }
            bp = be;
            ++p;
        }
        words_out[(uint64_t)tgid * NW + w] = word;
    }
}

template <uint32_t KE, uint32_t KO, bool USE_SCOST, uint32_t BLOCK_THREADS>
__device__ __forceinline__ void tfq5_viterbi_exact_core(
    __half* M0,
    __half* M1,
    float* s_cost,
    void* smem_scratch,
    const float* __restrict__ tiles_in,
    const float* __restrict__ h_weights,
    const float* __restrict__ drift_in,
    const __half* __restrict__ lut2048,
    uint8_t* __restrict__ bp_buf,
    uint32_t* __restrict__ words_out,
    float* __restrict__ q_out,
    float* __restrict__ stats_out,
    float* __restrict__ red_c,
    uint32_t* __restrict__ red_s,
    uint32_t tgid,
    uint32_t use_hweight,
    uint32_t write_q
) {
    static constexpr uint32_t R_EVEN = 65536u >> KE;
    static constexpr uint64_t BP_ROW_BYTES = (uint64_t)Tfq5BpLayout<KE>::ROW_BYTES;
    static constexpr uint32_t K_MUL1 = 0x61C88647u;
    static constexpr uint32_t N_WARPS = BLOCK_THREADS >> 5u;
    static constexpr uint32_t LUT_PER_THR = 2048u / BLOCK_THREADS;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u, lane = tid & 31u;
    const float drift = drift_in[tgid];
    const __half INF_H = __ushort_as_half((unsigned short)0x7C00u);

    // Register-resident lut2048 slice (2 floats @ 1024 threads, 4 @ 512 threads; zero stack spill)
    float r_lut[LUT_PER_THR];
    if constexpr (USE_SCOST) {
        #pragma unroll
        for (uint32_t ri = 0u; ri < LUT_PER_THR; ++ri) {
            r_lut[ri] = __half2float(TFQ5_LDG(&lut2048[tid + ri * BLOCK_THREADS]));
        }
    } else {
        (void)r_lut;
    }

    const float* x = tiles_in + (uint64_t)tgid * 256ull;
    const float* hw = use_hweight ? (h_weights + (uint64_t)tgid * 256ull) : nullptr;
    uint8_t* bp_base = bp_buf + (uint64_t)tgid * (255ull * BP_ROW_BYTES);
    float* dc = red_c + (uint64_t)tgid * 32ull;
    uint32_t* ds = red_s + (uint64_t)tgid * 32ull;

    const uint32_t r0 = 0x5A5Au & ((1u << (16u - KE)) - 1u);
    for (uint32_t r = tid; r < R_EVEN; r += BLOCK_THREADS) {
        M0[r] = (r == r0) ? __ushort_as_half((unsigned short)0u) : INF_H;
    }
    __syncthreads();

    // Unrolled even/odd step pairs (p = 0..253) eliminate runtime flip/parity branches
    for (uint32_t p = 0u; p < 254u; p += 2u) {
        {
            const float xp = x[p], wp = hw ? hw[p] : 1.0f;
            if constexpr (USE_SCOST) {
                #pragma unroll
                for (uint32_t ri = 0u; ri < LUT_PER_THR; ++ri) {
                    const float d = xp - r_lut[ri];
                    s_cost[tid + ri * BLOCK_THREADS] = wp * (d * d);
                }
                __syncthreads();
            }
            tfq5_viterbi_step<KE, KO, USE_SCOST, BLOCK_THREADS>(
                M0, M1, s_cost, lut2048, bp_base + (uint64_t)p * BP_ROW_BYTES, xp, wp, drift, tid
            );
            __syncthreads();
        }
        {
            const uint32_t p1 = p + 1u;
            const float xp = x[p1], wp = hw ? hw[p1] : 1.0f;
            if constexpr (USE_SCOST) {
                #pragma unroll
                for (uint32_t ri = 0u; ri < LUT_PER_THR; ++ri) {
                    const float d = xp - r_lut[ri];
                    s_cost[tid + ri * BLOCK_THREADS] = wp * (d * d);
                }
                __syncthreads();
            }
            tfq5_viterbi_step<KO, KE, USE_SCOST, BLOCK_THREADS>(
                M1, M0, s_cost, lut2048, bp_base + (uint64_t)p1 * BP_ROW_BYTES, xp, wp, drift, tid
            );
            __syncthreads();
        }
    }
    // Final forward step p = 254 (even): M0 -> M1
    {
        const float xp = x[254], wp = hw ? hw[254] : 1.0f;
        if constexpr (USE_SCOST) {
            #pragma unroll
            for (uint32_t ri = 0u; ri < LUT_PER_THR; ++ri) {
                const float d = xp - r_lut[ri];
                s_cost[tid + ri * BLOCK_THREADS] = wp * (d * d);
            }
            __syncthreads();
        }
        tfq5_viterbi_step<KE, KO, USE_SCOST, BLOCK_THREADS>(
            M0, M1, s_cost, lut2048, bp_base + 254ull * BP_ROW_BYTES, xp, wp, drift, tid
        );
        __syncthreads();
    }

    // Final step p = 255: read M1[s >> KO] and find global argmin best_s
    const float xp = x[255], wp = hw ? hw[255] : 1.0f;
    if constexpr (USE_SCOST) {
        #pragma unroll
        for (uint32_t ri = 0u; ri < LUT_PER_THR; ++ri) {
            const float d = xp - r_lut[ri];
            s_cost[tid + ri * BLOCK_THREADS] = wp * (d * d);
        }
        __syncthreads();
    }
    float lb = 1e38f;
    uint32_t ls = 0xFFFFFFFFu;
    for (uint32_t s = tid; s < 65536u; s += BLOCK_THREADS) {
        const float prev = __half2float(M1[s >> KO]);
        float c;
        if constexpr (USE_SCOST) {
            c = prev + s_cost[(s * K_MUL1) >> 21];
        } else {
            const float d = xp - cb_tfq5(s, lut2048);
            c = prev + wp * (d * d);
        }
        const bool take = (c < lb);
        lb = take ? c : lb;
        ls = take ? s : ls;
    }
    const uint32_t best_s = dev_reduce_argmin(lb, ls, dc, ds, warp, lane, N_WARPS);

    finalize_tile_pack_parallel<KE, KO>(
        smem_scratch, bp_base, best_s, x, lut2048, words_out, q_out, stats_out, tgid, write_q, tid
    );
}

// Static SMEM exact kernel for rates 3.0..5.0 bpw (16..40 KiB SMEM, 512 threads)
template <uint32_t KE, uint32_t KO, uint32_t BLOCK_THREADS, int MIN_BLOCKS>
__global__ __launch_bounds__(BLOCK_THREADS, MIN_BLOCKS)
void tfq5_viterbi_exact_smem_k(
    const float* __restrict__ tiles_in, const float* __restrict__ h_weights, const float* __restrict__ drift_in,
    const __half* __restrict__ lut2048, uint8_t* __restrict__ bp_buf, uint32_t* __restrict__ words_out,
    float* __restrict__ q_out, float* __restrict__ stats_out, float* __restrict__ red_c, uint32_t* __restrict__ red_s,
    uint32_t num_tiles, uint32_t use_hweight, uint32_t write_q
) {
    if (blockIdx.x >= num_tiles) return;
    __shared__ __half s_M0[65536u >> KE];
    __shared__ __half s_M1[65536u >> KO];
    __shared__ float  s_cost[2048];
    tfq5_viterbi_exact_core<KE, KO, true, BLOCK_THREADS>(
        s_M0, s_M1, s_cost, reinterpret_cast<void*>(s_cost),
        tiles_in, h_weights, drift_in, lut2048, bp_buf, words_out,
        q_out, stats_out, red_c, red_s, blockIdx.x, use_hweight, write_q
    );
}

// Dynamic SMEM exact kernel for 2.5 bpw (56 KiB w/ s_cost), 2.0 bpw (72 KiB w/ s_cost on sm_80+ or 64 KiB fallback),
// and 1.5 bpw (104 KiB w/ s_cost on >=104 KiB SMEM GPUs like A100/H100).
template <uint32_t KE, uint32_t KO, bool USE_SCOST, uint32_t BLOCK_THREADS>
__global__ __launch_bounds__(BLOCK_THREADS, 1)
void tfq5_viterbi_exact_dyn_k(
    const float* __restrict__ tiles_in, const float* __restrict__ h_weights, const float* __restrict__ drift_in,
    const __half* __restrict__ lut2048, uint8_t* __restrict__ bp_buf, uint32_t* __restrict__ words_out,
    float* __restrict__ q_out, float* __restrict__ stats_out, float* __restrict__ red_c, uint32_t* __restrict__ red_s,
    uint32_t num_tiles, uint32_t use_hweight, uint32_t write_q
) {
    if (blockIdx.x >= num_tiles) return;
    static constexpr uint32_t R_EVEN = 65536u >> KE;
    static constexpr uint32_t R_ODD  = 65536u >> KO;
    extern __shared__ __half dyn_M[];
    __half* M0 = dyn_M;
    __half* M1 = dyn_M + R_EVEN;
    float* s_cost = USE_SCOST ? reinterpret_cast<float*>(dyn_M + R_EVEN + R_ODD) : nullptr;
    tfq5_viterbi_exact_core<KE, KO, USE_SCOST, BLOCK_THREADS>(
        M0, M1, s_cost, reinterpret_cast<void*>(dyn_M),
        tiles_in, h_weights, drift_in, lut2048, bp_buf, words_out,
        q_out, stats_out, red_c, red_s, blockIdx.x, use_hweight, write_q
    );
}

// Hybrid SMEM/device exact kernel for 1.5 bpw on <=99 KiB SMEM GPUs (GB10/Ada/MI300X):
// keeps M1[16384] (32 KiB) + s_cost[2048] (8 KiB) = 40 KiB in SMEM/LDS and only M0[32768] in device scratch!
template <uint32_t KE, uint32_t KO, uint32_t BLOCK_THREADS>
__global__ __launch_bounds__(BLOCK_THREADS, 1)
void tfq5_viterbi_exact_hybrid_k(
    const float* __restrict__ tiles_in, const float* __restrict__ h_weights, const float* __restrict__ drift_in,
    const __half* __restrict__ lut2048, uint8_t* __restrict__ bp_buf, uint32_t* __restrict__ words_out,
    float* __restrict__ q_out, float* __restrict__ stats_out, float* __restrict__ red_c, uint32_t* __restrict__ red_s,
    __half* __restrict__ cost_scratch,
    uint32_t num_tiles, uint32_t use_hweight, uint32_t write_q
) {
    if (blockIdx.x >= num_tiles) return;
    static constexpr uint32_t R_EVEN = 65536u >> KE;
    static constexpr uint32_t R_ODD  = 65536u >> KO;
    __shared__ __half s_M1[R_ODD];
    __shared__ float  s_cost[2048];
    __half* M0 = cost_scratch + (uint64_t)blockIdx.x * (uint64_t)R_EVEN;
    tfq5_viterbi_exact_core<KE, KO, true, BLOCK_THREADS>(
        M0, s_M1, s_cost, reinterpret_cast<void*>(s_cost),
        tiles_in, h_weights, drift_in, lut2048, bp_buf, words_out,
        q_out, stats_out, red_c, red_s, blockIdx.x, use_hweight, write_q
    );
}

// Full device-scratch fallback (only if GPU has < 56 KiB shared memory)
template <uint32_t KE, uint32_t KO, uint32_t BLOCK_THREADS>
__global__ __launch_bounds__(BLOCK_THREADS, 1)
void tfq5_viterbi_exact_dev_k(
    const float* __restrict__ tiles_in, const float* __restrict__ h_weights, const float* __restrict__ drift_in,
    const __half* __restrict__ lut2048, uint8_t* __restrict__ bp_buf, uint32_t* __restrict__ words_out,
    float* __restrict__ q_out, float* __restrict__ stats_out, float* __restrict__ red_c, uint32_t* __restrict__ red_s,
    __half* __restrict__ cost_scratch,
    uint32_t num_tiles, uint32_t use_hweight, uint32_t write_q
) {
    if (blockIdx.x >= num_tiles) return;
    static constexpr uint32_t R_EVEN = 65536u >> KE;
    __shared__ float s_cost[2048];
    __half* M0 = cost_scratch + (uint64_t)blockIdx.x * (2ull * (uint64_t)R_EVEN);
    tfq5_viterbi_exact_core<KE, KO, true, BLOCK_THREADS>(
        M0, M0 + R_EVEN, s_cost, reinterpret_cast<void*>(s_cost),
        tiles_in, h_weights, drift_in, lut2048, bp_buf, words_out,
        q_out, stats_out, red_c, red_s, blockIdx.x, use_hweight, write_q
    );
}

struct Tfq5GpuSmemCaps {
    bool can_dyn56k  = false;
    bool can_dyn64k  = false;
    bool can_dyn72k  = false;
    bool can_dyn104k = false;
};

static inline cudaError_t tfq5_init_viterbi_caps(const cudaDeviceProp& prop, bool is_fast, Tfq5GpuSmemCaps& caps) {
    caps = Tfq5GpuSmemCaps{};
    if (is_fast) return cudaSuccess;
#ifdef TFQ5_HIP_BACKEND
    const size_t max_smem = (size_t)prop.sharedMemPerBlock;
    caps.can_dyn56k  = (max_smem >= 57344u);
    caps.can_dyn64k  = (max_smem >= 65536u);
    caps.can_dyn72k  = (max_smem >= 73728u);
    caps.can_dyn104k = (max_smem >= 106496u);
    return cudaSuccess;
#else
    const size_t max_smem = (size_t)prop.sharedMemPerBlockOptin;
    caps.can_dyn56k  = (max_smem >= 57344u);
    caps.can_dyn64k  = (max_smem >= 65536u);
    caps.can_dyn72k  = (max_smem >= 73728u);
    caps.can_dyn104k = (max_smem >= 106496u);
    cudaError_t e = cudaSuccess;
    if (caps.can_dyn56k) {
        e = cudaFuncSetAttribute(tfq5_viterbi_exact_dyn_k<2u, 3u, true, 1024u>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, 57344);
        if (e != cudaSuccess) return e;
    }
    if (caps.can_dyn72k) {
        e = cudaFuncSetAttribute(tfq5_viterbi_exact_dyn_k<2u, 2u, true, 1024u>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, 73728);
        if (e != cudaSuccess) return e;
    } else if (caps.can_dyn64k) {
        e = cudaFuncSetAttribute(tfq5_viterbi_exact_dyn_k<2u, 2u, false, 1024u>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
        if (e != cudaSuccess) return e;
    }
    if (caps.can_dyn104k) {
        e = cudaFuncSetAttribute(tfq5_viterbi_exact_dyn_k<1u, 2u, true, 1024u>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, 106496);
        if (e != cudaSuccess) return e;
    }
    return cudaSuccess;
#endif
}

static inline bool tfq5_need_cost_scratch(const Tfq5GpuSmemCaps& caps, bool is_fast, uint32_t min_r2) {
    if (is_fast) return false;
    if (min_r2 == 3u) return !caps.can_dyn104k;
    if (min_r2 == 4u) return !caps.can_dyn64k;
    if (min_r2 == 5u) return !caps.can_dyn56k;
    return false;
}

static inline void tfq5_launch_viterbi_exact(
    const Tfq5GpuSmemCaps& caps,
    uint32_t r2_cur,
    uint32_t n_tiles,
    cudaStream_t stream,
    const float* tptr,
    const float* hptr,
    const float* dptr,
    const __half* d_lut,
    uint8_t* d_bp,
    uint32_t* d_wout,
    float* d_qout,
    float* d_stats,
    float* d_red_c,
    uint32_t* d_red_s,
    __half* d_cost,
    uint32_t uhw,
    uint32_t wq
) {
#ifdef TFQ5_HIP_BACKEND
    static constexpr int MIN_BLK_40K = 1;
    static constexpr int MIN_BLK_32K = 2;
    static constexpr int MIN_BLK_24K = 2;
    static constexpr int MIN_BLK_20K = 3;
    static constexpr int MIN_BLK_16K = 4;
#else
    static constexpr int MIN_BLK_40K = 2;
    static constexpr int MIN_BLK_32K = 2;
    static constexpr int MIN_BLK_24K = 3;
    static constexpr int MIN_BLK_20K = 4;
    static constexpr int MIN_BLK_16K = 4;
#endif
    switch (r2_cur) {
        case 10u:
            tfq5_viterbi_exact_smem_k<5u, 5u, 256u, MIN_BLK_16K><<<n_tiles, 256, 0, stream>>>(
                tptr, hptr, dptr, d_lut, d_bp, d_wout, d_qout, d_stats, d_red_c, d_red_s, n_tiles, uhw, wq);
            break;
        case 9u:
            tfq5_viterbi_exact_smem_k<4u, 5u, 256u, MIN_BLK_20K><<<n_tiles, 256, 0, stream>>>(
                tptr, hptr, dptr, d_lut, d_bp, d_wout, d_qout, d_stats, d_red_c, d_red_s, n_tiles, uhw, wq);
            break;
        case 8u:
            tfq5_viterbi_exact_smem_k<4u, 4u, 512u, MIN_BLK_24K><<<n_tiles, 512, 0, stream>>>(
                tptr, hptr, dptr, d_lut, d_bp, d_wout, d_qout, d_stats, d_red_c, d_red_s, n_tiles, uhw, wq);
            break;
        case 7u:
            tfq5_viterbi_exact_smem_k<3u, 4u, 512u, MIN_BLK_32K><<<n_tiles, 512, 0, stream>>>(
                tptr, hptr, dptr, d_lut, d_bp, d_wout, d_qout, d_stats, d_red_c, d_red_s, n_tiles, uhw, wq);
            break;
        case 6u:
            tfq5_viterbi_exact_smem_k<3u, 3u, 512u, MIN_BLK_40K><<<n_tiles, 512, 0, stream>>>(
                tptr, hptr, dptr, d_lut, d_bp, d_wout, d_qout, d_stats, d_red_c, d_red_s, n_tiles, uhw, wq);
            break;
        case 5u:
            if (caps.can_dyn56k) {
                tfq5_viterbi_exact_dyn_k<2u, 3u, true, 1024u><<<n_tiles, 1024, 57344, stream>>>(
                    tptr, hptr, dptr, d_lut, d_bp, d_wout, d_qout, d_stats, d_red_c, d_red_s, n_tiles, uhw, wq);
            } else {
                tfq5_viterbi_exact_dev_k<2u, 3u, 1024u><<<n_tiles, 1024, 0, stream>>>(
                    tptr, hptr, dptr, d_lut, d_bp, d_wout, d_qout, d_stats, d_red_c, d_red_s, d_cost, n_tiles, uhw, wq);
            }
            break;
        case 4u:
            if (caps.can_dyn72k) {
                tfq5_viterbi_exact_dyn_k<2u, 2u, true, 1024u><<<n_tiles, 1024, 73728, stream>>>(
                    tptr, hptr, dptr, d_lut, d_bp, d_wout, d_qout, d_stats, d_red_c, d_red_s, n_tiles, uhw, wq);
            } else if (caps.can_dyn64k) {
                tfq5_viterbi_exact_dyn_k<2u, 2u, false, 1024u><<<n_tiles, 1024, 65536, stream>>>(
                    tptr, hptr, dptr, d_lut, d_bp, d_wout, d_qout, d_stats, d_red_c, d_red_s, n_tiles, uhw, wq);
            } else {
                tfq5_viterbi_exact_dev_k<2u, 2u, 1024u><<<n_tiles, 1024, 0, stream>>>(
                    tptr, hptr, dptr, d_lut, d_bp, d_wout, d_qout, d_stats, d_red_c, d_red_s, d_cost, n_tiles, uhw, wq);
            }
            break;
        case 3u:
        default:
            if (caps.can_dyn104k) {
                tfq5_viterbi_exact_dyn_k<1u, 2u, true, 1024u><<<n_tiles, 1024, 106496, stream>>>(
                    tptr, hptr, dptr, d_lut, d_bp, d_wout, d_qout, d_stats, d_red_c, d_red_s, n_tiles, uhw, wq);
            } else {
                tfq5_viterbi_exact_hybrid_k<1u, 2u, 1024u><<<n_tiles, 1024, 0, stream>>>(
                    tptr, hptr, dptr, d_lut, d_bp, d_wout, d_qout, d_stats, d_red_c, d_red_s, d_cost, n_tiles, uhw, wq);
            }
            break;
    }
}

__global__ void tfq5_viterbi_beam1024_k(
    const float* __restrict__ tiles_in,
    const float* __restrict__ h_weights,
    const __half* __restrict__ lut2048,
    uint16_t* __restrict__ bp_beam,
    uint32_t* __restrict__ words_out,
    float* __restrict__ q_out,
    float* __restrict__ stats_out,
    uint32_t num_tiles,
    uint32_t ke,
    uint32_t ko,
    uint32_t rate_x2,
    uint32_t use_hweight,
    uint32_t write_q
) {
    const uint32_t tgid = blockIdx.x;
    if (tgid >= num_tiles) return;
    const uint32_t tid = threadIdx.x;

    __shared__ float    cand_cost[2048];
    __shared__ uint32_t cand_meta[2048];
    __shared__ uint16_t beam_st[1024];
    __shared__ float    beam_cost[1024];

    const float* x = tiles_in + (uint64_t)tgid * 256ull;
    const float* hw = use_hweight ? (h_weights + (uint64_t)tgid * 256ull) : nullptr;
    uint16_t* bp_tile = bp_beam + (uint64_t)tgid * (256ull * 1024ull);

    if (tid == 0u) {
        beam_st[0] = 0x5A5Au;
        beam_cost[0] = 0.0f;
    }
    __syncthreads();

    uint32_t B_cur = 1u;
    for (uint32_t p = 0u; p < 256u; ++p) {
        const uint32_t kp = (p & 1u) ? ko : ke;
        const uint32_t m = 1u << kp;
        const float xp = x[p], wp = hw ? hw[p] : 1.0f;
        const float base_cost = beam_cost[0];
        uint32_t n_cand;

        if (B_cur * m <= 2048u) {
            n_cand = B_cur * m;
            for (uint32_t idx = tid; idx < n_cand; idx += 256u) {
                uint32_t b = idx >> kp;
                uint32_t sym = idx & (m - 1u);
                uint32_t s_next = (((uint32_t)beam_st[b] << kp) | sym) & 0xFFFFu;
                float d = xp - cb_tfq5(s_next, lut2048);
                float c = (beam_cost[b] - base_cost) + wp * (d * d);
                cand_cost[idx] = c;
                cand_meta[idx] = (s_next << 16) | (b << 5) | sym;
            }
        } else {
            n_cand = B_cur * 2u;
            for (uint32_t b = tid; b < B_cur; b += 256u) {
                uint32_t pst = (uint32_t)beam_st[b];
                float pc = beam_cost[b] - base_cost;
                float c0 = 1e38f, c1 = 1e38f;
                uint32_t m0 = 0xFFFFFFFFu, m1 = 0xFFFFFFFFu;
                for (uint32_t sym = 0u; sym < m; ++sym) {
                    uint32_t s_next = ((pst << kp) | sym) & 0xFFFFu;
                    float d = xp - cb_tfq5(s_next, lut2048);
                    float c = pc + wp * (d * d);
                    uint32_t meta = (s_next << 16) | (b << 5) | sym;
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
        for (uint32_t idx = n_cand + tid; idx < 2048u; idx += 256u) {
            cand_cost[idx] = 1e38f;
            cand_meta[idx] = 0xFFFFFFFFu;
        }
        __syncthreads();

        for (uint32_t k = 2u; k <= 2048u; k <<= 1) {
            for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
                for (uint32_t idx = tid; idx < 1024u; idx += 256u) {
                    uint32_t lo = idx & (j - 1u);
                    uint32_t i = ((idx - lo) << 1) | lo;
                    uint32_t ixj = i | j;
                    bool asc = ((i & k) == 0u);
                    float ci = cand_cost[i], cj = cand_cost[ixj];
                    uint32_t mi = cand_meta[i], mj = cand_meta[ixj];
                    bool i_lt_j = (ci < cj) || (ci == cj && mi < mj);
                    if (asc ? !i_lt_j : i_lt_j) {
                        cand_cost[i] = cj; cand_meta[i] = mj;
                        cand_cost[ixj] = ci; cand_meta[ixj] = mi;
                    }
                }
                __syncthreads();
            }
        }

        uint32_t B_next = (n_cand < 1024u) ? n_cand : 1024u;
        uint16_t* bpp = bp_tile + (uint64_t)p * 1024ull;
        for (uint32_t b = tid; b < B_next; b += 256u) {
            uint32_t meta = cand_meta[b];
            beam_st[b] = (uint16_t)(meta >> 16);
            beam_cost[b] = cand_cost[b];
            bpp[b] = (uint16_t)(meta & 0x7FFFu);
        }
        B_cur = B_next;
        __syncthreads();
    }

    if (tid == 0u) {
        uint8_t syms[256];
        uint32_t b = 0u;
        for (int p = 255; p >= 0; --p) {
            uint32_t rec = (uint32_t)bp_tile[(uint64_t)p * 1024ull + b];
            syms[p] = (uint8_t)(rec & 31u);
            b = rec >> 5;
        }
        finalize_tile_pack(syms, x, lut2048, words_out, q_out, stats_out, tgid, ke, ko, rate_x2, write_q);
    }
}
