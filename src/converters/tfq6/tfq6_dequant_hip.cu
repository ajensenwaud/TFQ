// ============================================================================
// Fast, Exact TFQ (TFP6) GPU Dequantizer & Normative A8 GEMM for AMD ROCm/HIP
// (MI300X gfx942 / CDNA3, CDNA2, RDNA3/4) — Zero External LUT!
//
// Exports C ABI (for ctypes / PyTorch / evaluation harnesses):
//   - tfq6_dequant_bf16:  TFP6 -> BF16 [orig_R, orig_C] (32 KiB int16 LDS 2D FWHT-128!)
//   - tfq6_dequant_f32:   TFP6 -> FP32 [orig_R, orig_C] (exact 0.00e+00 vs C99 FORMAT_TFP6.md)
//   - tfq6_decode_i8:     TFP6 -> raw rotated int8 [pad_R, pad_C] in [-125, +125]
//   - tfq6_gemm_a8_f32:   Normative A8 Hadamard INT8 activation matmul Y[M, orig_R]
//                         (FWHT-128(X*su) -> per-row-group128 int8 -> exact int32 dot
//                          with W_i8 -> scale -> inv-FWHT-128 -> sv)
//
// Build on MI300X:
//   hipcc -O3 -shared -fPIC --offload-arch=gfx942 -ffp-contract=off -fno-fast-math \
//         -x hip src/converters/tfq6/tfq6_dequant_hip.cu -o libtfq6_dequant_hip.so
// ============================================================================
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bfloat16.h>
#include <cmath>
#include <cstdint>

__device__ static constexpr uint32_t TFQ6_DQ_M0[4] = {
    0x6A09E667u, 0xBB67AE85u, 0x3C6EF373u, 0xA54FF53Bu
};
__device__ static constexpr uint32_t TFQ6_DQ_M1[4] = {
    0x510E527Fu, 0x9B05688Du, 0x1F83D9ABu, 0x5BE0CD19u
};
static constexpr uint32_t TFQ6_DQ_SEED = 0x9E375A5Au;
static constexpr uint32_t TFQ6_DQ_MASK = 0x3FFFFu;

struct Tfq6DevRateSpec {
    uint32_t kS_c;
    uint32_t f_bits;
    uint32_t a_mul;
    uint32_t b_mul;
    uint32_t bias_byte;
    uint32_t w_c;
    float    unit;
};

__device__ static constexpr Tfq6DevRateSpec TFQ6_DQ_RATES[13] = {
    {0, 0, 0, 0,  0u,  0, 0.0f   },
    {0, 0, 0, 0,  0u,  0, 0.0f   },
    {0, 0, 0, 0,  0u,  0, 0.0f   },
    {6, 0, 1, 0, 98u, 12, 0.1025f}, // 1.5 bpw
    {8, 0, 1, 0, 98u, 16, 0.1120f}, // 2.0 bpw
    {6, 1, 1, 6, 92u, 12, 0.0975f}, // 2.5 bpw
    {8, 1, 1, 5, 93u, 16, 0.1060f}, // 3.0 bpw
    {6, 2, 1, 3, 89u, 12, 0.1000f}, // 3.5 bpw
    {8, 2, 2, 5, 53u, 16, 0.0520f}, // 4.0 bpw
    {6, 3, 3, 5,  3u, 12, 0.0310f}, // 4.5 bpw
    {8, 3, 3, 5,  3u, 16, 0.0310f}, // 5.0 bpw
    {6, 4, 3, 2,  8u, 12, 0.0360f}, // 5.5 bpw
    {8, 4, 3, 2,  8u, 16, 0.0368f}, // 6.0 bpw
};

__device__ __forceinline__ uint32_t tfq6_dq_ror18_7(uint32_t x) {
    return ((x >> 7u) | (x << 11u)) & TFQ6_DQ_MASK;
}

// Decode 4 exact signed int8 weights for step `t` (0..63) of a 16x16 tile into packed uint32 (4 bytes).
__device__ __forceinline__ uint32_t tfq6_dq_decode_step4_packed(
    const uint32_t* __restrict__ tw,
    uint32_t t,
    const Tfq6DevRateSpec& rp
) {
    const uint32_t kS = rp.kS_c;
    const uint32_t W_c = rp.w_c;
    const uint32_t fb = rp.f_bits;

    // Exact open-start 18-bit state window via single 64-bit extract
    const uint32_t l = t >> 1;
    const uint32_t b0 = (32u - 18u + kS) + (2u * kS) * l;
    const uint32_t widx = b0 >> 5;
    const uint32_t off = b0 & 31u;
    const uint32_t t0w = (widx == 0u) ? TFQ6_DQ_SEED : tw[widx - 1u];
    const uint32_t t1w = (widx < W_c) ? tw[widx] : 0u;
    const uint32_t win = (uint32_t)(((((uint64_t)t0w << 32) | (uint64_t)t1w) << off) >> (64u - (18u + kS)));
    const uint32_t x = ((t & 1u) ? win : (win >> kS)) & TFQ6_DQ_MASK;

    const uint32_t ph = t & 3u;
    const uint32_t A = x * TFQ6_DQ_M0[ph];
    const uint32_t B = tfq6_dq_ror18_7(x) * TFQ6_DQ_M1[ph];
    const uint32_t s4 = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu)
                      + (B & 0x0F0F0F0Fu) + ((B >> 4) & 0x0F0F0F0Fu);
    uint32_t u = s4 * rp.a_mul;
    const uint32_t b2 = 2u * rp.b_mul;
    if (fb == 1u) {
        const uint32_t f = (tw[W_c + (t >> 3)] >> (t & 7u)) & 0x01010101u;
        u += f * b2;
    } else if (fb == 2u) {
        const uint32_t f = (tw[W_c + (t >> 2)] >> ((t & 3u) * 2u)) & 0x03030303u;
        u += f * b2;
    } else if (fb == 3u) {
        const uint32_t wi = t >> 3, sh = t & 7u;
        const uint32_t p0 = (tw[W_c + wi]       >> sh) & 0x01010101u;
        const uint32_t p1 = (tw[W_c + wi + 8u]  >> sh) & 0x01010101u;
        const uint32_t p2 = (tw[W_c + wi + 16u] >> sh) & 0x01010101u;
        u += (p0 | (p1 << 1) | (p2 << 2)) * b2;
    } else if (fb == 4u) {
        const uint32_t f = (tw[W_c + (t >> 1)] >> ((t & 1u) * 4u)) & 0x0F0F0F0Fu;
        u += f * b2;
    }
    return (u + rp.bias_byte * 0x01010101u) ^ 0x80808080u;
}

// Exact integer unnormalized 128-point Sylvester FWHT in a 32-lane sub-warp (4 ints/lane)
__device__ __forceinline__ void fwht128_i32_warp4(int32_t& v0, int32_t& v1, int32_t& v2, int32_t& v3, uint32_t lane) {
    #pragma unroll
    for (int d = 1; d <= 16; d <<= 1) {
        int32_t o0 = __shfl_xor(v0, d, 32);
        int32_t o1 = __shfl_xor(v1, d, 32);
        int32_t o2 = __shfl_xor(v2, d, 32);
        int32_t o3 = __shfl_xor(v3, d, 32);
        bool keep = ((lane & (uint32_t)d) == 0u);
        v0 = keep ? (v0 + o0) : (o0 - v0);
        v1 = keep ? (v1 + o1) : (o1 - v1);
        v2 = keep ? (v2 + o2) : (o2 - v2);
        v3 = keep ? (v3 + o3) : (o3 - v3);
    }
    int32_t a0 = v0 + v1, b0 = v0 - v1;
    int32_t a1 = v2 + v3, b1 = v2 - v3;
    v0 = a0 + a1;
    v1 = b0 + b1;
    v2 = a0 - a1;
    v3 = b0 - b1;
}

// 1 block per 128x128 super-block, 256 threads, ONLY 32 KiB int16 LDS (2x occupancy vs TFQ5!)
// Exact integer 2D FWHT-128 + FP64 final scaling -> 0.00e+00 vs ISO C99 FORMAT_TFP6.md!
template <bool OUT_BF16>
__global__ void tfq6_dequant_block128_k(
    const uint32_t* __restrict__ words,
    const __half*   __restrict__ scales,
    const __half*   __restrict__ su,                // nullptr if !has_su
    const __half*   __restrict__ sv,                // nullptr if !has_sv
    const uint8_t*  __restrict__ rowblk_rates,      // nullptr if uniform
    const uint64_t* __restrict__ rowblk_word_offs,  // nullptr if uniform
    void*           __restrict__ out_ptr,
    uint32_t pad_R, uint32_t pad_C,
    uint32_t orig_R, uint32_t orig_C,
    uint32_t uniform_rate_x2
) {
    __shared__ int16_t sm[128 * 128]; // 32 KiB exact!

    const uint32_t n_bc = pad_C >> 7;
    const uint32_t bi = blockIdx.x;
    const uint32_t br = bi / n_bc;
    const uint32_t bc = bi - br * n_bc;
    const uint32_t tid = threadIdx.x; // 0..255
    const uint32_t warp = tid >> 5;   // 0..7
    const uint32_t lane = tid & 31u;  // 0..31

    const uint32_t r2 = rowblk_rates ? (uint32_t)rowblk_rates[br] : uniform_rate_x2;
    const Tfq6DevRateSpec rp = TFQ6_DQ_RATES[r2];
    const uint32_t nw = 4u * r2;
    const uint64_t rb_w_base = rowblk_word_offs
        ? rowblk_word_offs[br]
        : ((uint64_t)br * (uint64_t)n_bc * 64ull * (uint64_t)nw);
    const uint64_t blk_w_base = rb_w_base + (uint64_t)bc * 64ull * (uint64_t)nw;

    // Step 1: Pure-ALU decode of all 64 tiles (4096 4-weight groups / 256 threads = 16 groups/thread)
    for (uint32_t iter = 0u; iter < 16u; ++iter) {
        const uint32_t g = iter * 256u + tid;
        const uint32_t tile = g >> 6;   // 0..63, tc8-major: 8*tc8 + tr8
        const uint32_t step = g & 63u;  // 0..63, row-major 16x16
        const uint32_t tc8 = tile >> 3;
        const uint32_t tr8 = tile & 7u;
        const uint32_t rr = step >> 2;
        const uint32_t cc4 = (step & 3u) << 2;
        const uint32_t* tw = words + blk_w_base + (uint64_t)tile * nw;
        const uint32_t pk = tfq6_dq_decode_step4_packed(tw, step, rp);

        const uint32_t base = (tr8 * 16u + rr) * 128u + (tc8 * 16u + cc4);
        sm[base + 0u] = (int16_t)(int8_t)(pk & 0xFFu);
        sm[base + 1u] = (int16_t)(int8_t)((pk >> 8u) & 0xFFu);
        sm[base + 2u] = (int16_t)(int8_t)((pk >> 16u) & 0xFFu);
        sm[base + 3u] = (int16_t)(int8_t)((pk >> 24u) & 0xFFu);
    }
    __syncthreads();

    // Step 2: Exact integer Row FWHT-128 (max |v| <= 128 * 125 = 16000 <= 32767 -> exact int16!)
    for (uint32_t iter = 0u; iter < 16u; ++iter) {
        const uint32_t r = iter * 8u + warp;
        int16_t* row = sm + r * 128u;
        int32_t v0 = (int32_t)row[lane +  0u];
        int32_t v1 = (int32_t)row[lane + 32u];
        int32_t v2 = (int32_t)row[lane + 64u];
        int32_t v3 = (int32_t)row[lane + 96u];
        fwht128_i32_warp4(v0, v1, v2, v3, lane);
        row[lane +  0u] = (int16_t)v0;
        row[lane + 32u] = (int16_t)v1;
        row[lane + 64u] = (int16_t)v2;
        row[lane + 96u] = (int16_t)v3;
    }
    __syncthreads();

    // Step 3: Exact integer Col FWHT-128 + FP64 final scale * (1/128) * sv * su -> BF16/FP32
    const double sc_u_inv = (double)__half2float(scales[bi]) * (double)rp.unit * 0.0078125; // 1/128 exact!
    const uint32_t r_base = br * 128u;
    const uint32_t c_base = bc * 128u;
    for (uint32_t iter = 0u; iter < 16u; ++iter) {
        const uint32_t c = iter * 8u + warp;
        const uint32_t gc = c_base + c;
        int32_t v0 = (int32_t)sm[(lane +  0u) * 128u + c];
        int32_t v1 = (int32_t)sm[(lane + 32u) * 128u + c];
        int32_t v2 = (int32_t)sm[(lane + 64u) * 128u + c];
        int32_t v3 = (int32_t)sm[(lane + 96u) * 128u + c];
        fwht128_i32_warp4(v0, v1, v2, v3, lane);
        if (gc < orig_C) {
            const double suc = su ? (double)__half2float(su[gc]) : 1.0;
            const uint32_t grs[4] = { r_base + lane, r_base + lane + 32u, r_base + lane + 64u, r_base + lane + 96u };
            const int32_t  vs[4]  = { v0, v1, v2, v3 };
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint32_t gr = grs[q];
                if (gr < orig_R) {
                    double val = (double)vs[q] * sc_u_inv;
                    if (sv) val *= (double)__half2float(sv[gr]);
                    if (su) val *= suc;
                    const float fv = (float)val;
                    if constexpr (OUT_BF16) {
                        reinterpret_cast<hip_bfloat16*>(out_ptr)[(uint64_t)gr * orig_C + gc] = hip_bfloat16(fv);
                    } else {
                        reinterpret_cast<float*>(out_ptr)[(uint64_t)gr * orig_C + gc] = fv;
                    }
                }
            }
        }
    }
}

// Decode TFP6 tensor into raw rotated signed int8 [pad_R, pad_C] in [-125, +125]
__global__ void tfq6_decode_i8_block128_k(
    const uint32_t* __restrict__ words,
    const uint8_t*  __restrict__ rowblk_rates,
    const uint64_t* __restrict__ rowblk_word_offs,
    int8_t*         __restrict__ out_i8,
    uint32_t pad_R, uint32_t pad_C,
    uint32_t uniform_rate_x2
) {
    const uint32_t n_bc = pad_C >> 7;
    const uint32_t bi = blockIdx.x;
    const uint32_t br = bi / n_bc;
    const uint32_t bc = bi - br * n_bc;
    const uint32_t tid = threadIdx.x;

    const uint32_t r2 = rowblk_rates ? (uint32_t)rowblk_rates[br] : uniform_rate_x2;
    const Tfq6DevRateSpec rp = TFQ6_DQ_RATES[r2];
    const uint32_t nw = 4u * r2;
    const uint64_t rb_w_base = rowblk_word_offs
        ? rowblk_word_offs[br]
        : ((uint64_t)br * (uint64_t)n_bc * 64ull * (uint64_t)nw);
    const uint64_t blk_w_base = rb_w_base + (uint64_t)bc * 64ull * (uint64_t)nw;

    for (uint32_t iter = 0u; iter < 16u; ++iter) {
        const uint32_t g = iter * 256u + tid;
        const uint32_t tile = g >> 6;
        const uint32_t step = g & 63u;
        const uint32_t tc8 = tile >> 3;
        const uint32_t tr8 = tile & 7u;
        const uint32_t rr = step >> 2;
        const uint32_t cc4 = (step & 3u) << 2;
        const uint32_t* tw = words + blk_w_base + (uint64_t)tile * nw;
        const uint32_t pk = tfq6_dq_decode_step4_packed(tw, step, rp);
        const uint32_t gr = br * 128u + tr8 * 16u + rr;
        const uint32_t gc = bc * 128u + tc8 * 16u + cc4;
        int8_t* dst = out_i8 + (uint64_t)gr * pad_C + gc;
        dst[0] = (int8_t)(pk & 0xFFu);
        dst[1] = (int8_t)((pk >> 8u) & 0xFFu);
        dst[2] = (int8_t)((pk >> 16u) & 0xFFu);
        dst[3] = (int8_t)((pk >> 24u) & 0xFFu);
    }
}

// ============================================================================
// Normative A8 Hadamard Activation Quantizer + Exact INT8xINT8->INT32 GEMM
// Matches FORMAT_TFP6.md Section 8 (`tfq6_gemm_a8_ref`)!
// ============================================================================
__device__ __forceinline__ void fwht128_f64_warp4(double& v0, double& v1, double& v2, double& v3, uint32_t lane) {
    #pragma unroll
    for (int d = 1; d <= 16; d <<= 1) {
        double o0 = __shfl_xor(v0, d, 32);
        double o1 = __shfl_xor(v1, d, 32);
        double o2 = __shfl_xor(v2, d, 32);
        double o3 = __shfl_xor(v3, d, 32);
        bool keep = ((lane & (uint32_t)d) == 0u);
        v0 = keep ? (v0 + o0) : (o0 - v0);
        v1 = keep ? (v1 + o1) : (o1 - v1);
        v2 = keep ? (v2 + o2) : (o2 - v2);
        v3 = keep ? (v3 + o3) : (o3 - v3);
    }
    double a0 = v0 + v1, b0 = v0 - v1;
    double a1 = v2 + v3, b1 = v2 - v3;
    const double inv = 1.0 / sqrt(128.0);
    v0 = (a0 + a1) * inv;
    v1 = (b0 + b1) * inv;
    v2 = (a0 - a1) * inv;
    v3 = (b0 - b1) * inv;
}

// Step A: Prepare rotated dynamic INT8 activations (X_i8[M, pad_C], sx[M, n_bc])
__global__ void tfq6_a8_quant_act_k(
    const float*  __restrict__ X_in,   // [M, orig_C]
    const __half* __restrict__ su,     // [pad_C] or nullptr
    int8_t*       __restrict__ X_i8,   // [M, pad_C]
    double*       __restrict__ sx_out, // [M, n_bc]
    uint32_t M, uint32_t orig_C, uint32_t pad_C
) {
    const uint32_t m = blockIdx.y;
    const uint32_t bc = blockIdx.x;
    const uint32_t lane = threadIdx.x; // 0..31
    if (m >= M || bc >= (pad_C >> 7)) return;

    const uint32_t c0 = bc * 128u;
    auto load_x = [&](uint32_t c) -> double {
        if (c >= orig_C) return 0.0;
        double v = (double)X_in[(uint64_t)m * orig_C + c];
        if (su) v *= (double)__half2float(su[c]);
        return v;
    };
    double v0 = load_x(c0 + lane +  0u);
    double v1 = load_x(c0 + lane + 32u);
    double v2 = load_x(c0 + lane + 64u);
    double v3 = load_x(c0 + lane + 96u);
    fwht128_f64_warp4(v0, v1, v2, v3, lane);

    double am = fmax(fmax(fabs(v0), fabs(v1)), fmax(fabs(v2), fabs(v3)));
    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
        double o = __shfl_xor(am, d, 32);
        if (o > am) am = o;
    }
    const double sx = (am > 0.0) ? (am / 127.0) : 0.0;
    const uint32_t n_bc = pad_C >> 7;
    if (lane == 0u) sx_out[(uint64_t)m * n_bc + bc] = sx;

    auto q_i8 = [&](double v) -> int8_t {
        if (sx <= 0.0) return 0;
        long q = lrint(v / sx);
        if (q < -127L) q = -127L;
        if (q >  127L) q =  127L;
        return (int8_t)q;
    };
    int8_t* dst = X_i8 + (uint64_t)m * pad_C + c0;
    dst[lane +  0u] = q_i8(v0);
    dst[lane + 32u] = q_i8(v1);
    dst[lane + 64u] = q_i8(v2);
    dst[lane + 96u] = q_i8(v3);
}

// Step B: Normative A8 GEMM: 1 block per (m, br), 32 lanes (4 output rows/lane -> 128 output rows)
__global__ void tfq6_a8_gemm_from_i8_k(
    const int8_t* __restrict__ X_i8,      // [M, pad_C]
    const double* __restrict__ sx_in,     // [M, n_bc]
    const int8_t* __restrict__ W_i8,      // [pad_R, pad_C]
    const __half* __restrict__ scales,    // [n_br * n_bc]
    const __half* __restrict__ sv,        // [pad_R] or nullptr
    const uint8_t* __restrict__ rowblk_rates,
    float*        __restrict__ Y_out,     // [M, orig_R]
    uint32_t M, uint32_t pad_R, uint32_t pad_C, uint32_t orig_R,
    uint32_t uniform_rate_x2
) {
    const uint32_t m = blockIdx.y;
    const uint32_t br = blockIdx.x;
    const uint32_t lane = threadIdx.x; // 0..31
    if (m >= M || br >= (pad_R >> 7)) return;

    const uint32_t n_bc = pad_C >> 7;
    const uint32_t r2 = rowblk_rates ? (uint32_t)rowblk_rates[br] : uniform_rate_x2;
    const double unit = (double)TFQ6_DQ_RATES[r2].unit;
    const uint32_t r0 = br * 128u;
    const int8_t* xrow = X_i8 + (uint64_t)m * pad_C;
    const double* sxrow = sx_in + (uint64_t)m * n_bc;
    const __half* scrow = scales + (uint64_t)br * n_bc;

    double y0 = 0.0, y1 = 0.0, y2 = 0.0, y3 = 0.0;
    const int8_t* w0 = W_i8 + (uint64_t)(r0 + lane +  0u) * pad_C;
    const int8_t* w1 = W_i8 + (uint64_t)(r0 + lane + 32u) * pad_C;
    const int8_t* w2 = W_i8 + (uint64_t)(r0 + lane + 64u) * pad_C;
    const int8_t* w3 = W_i8 + (uint64_t)(r0 + lane + 96u) * pad_C;

    for (uint32_t bc = 0u; bc < n_bc; ++bc) {
        const double sx = sxrow[bc];
        const double sc = (double)__half2float(scrow[bc]);
        if (sx == 0.0 || sc == 0.0) continue;
        const uint32_t c0 = bc * 128u;
        int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        for (uint32_t cc = 0u; cc < 128u; ++cc) {
            const int32_t xv = (int32_t)xrow[c0 + cc];
            a0 += xv * (int32_t)w0[c0 + cc];
            a1 += xv * (int32_t)w1[c0 + cc];
            a2 += xv * (int32_t)w2[c0 + cc];
            a3 += xv * (int32_t)w3[c0 + cc];
        }
        const double scale_tot = sx * sc * unit;
        y0 += (double)a0 * scale_tot;
        y1 += (double)a1 * scale_tot;
        y2 += (double)a2 * scale_tot;
        y3 += (double)a3 * scale_tot;
    }

    fwht128_f64_warp4(y0, y1, y2, y3, lane);
    const uint32_t grs[4] = { r0 + lane, r0 + lane + 32u, r0 + lane + 64u, r0 + lane + 96u };
    const double   ys[4]  = { y0, y1, y2, y3 };
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const uint32_t gr = grs[q];
        if (gr < orig_R) {
            double v = ys[q];
            if (sv) v *= (double)__half2float(sv[gr]);
            Y_out[(uint64_t)m * orig_R + gr] = (float)v;
        }
    }
}

extern "C" int tfq6_dequant_bf16(
    const void* words,
    const void* scales,
    const void* su,
    const void* sv,
    const void* rowblk_rates,
    const void* rowblk_word_offs,
    void* out_bf16,
    uint32_t pad_R, uint32_t pad_C,
    uint32_t orig_R, uint32_t orig_C,
    uint32_t uniform_rate_x2,
    void* stream_ptr
) {
    uint32_t n_blk = (pad_R >> 7) * (pad_C >> 7);
    hipStream_t st = reinterpret_cast<hipStream_t>(stream_ptr);
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(tfq6_dequant_block128_k<true>),
        dim3(n_blk), dim3(256), 0, st,
        reinterpret_cast<const uint32_t*>(words),
        reinterpret_cast<const __half*>(scales),
        reinterpret_cast<const __half*>(su),
        reinterpret_cast<const __half*>(sv),
        reinterpret_cast<const uint8_t*>(rowblk_rates),
        reinterpret_cast<const uint64_t*>(rowblk_word_offs),
        out_bf16, pad_R, pad_C, orig_R, orig_C, uniform_rate_x2
    );
    return (int)hipGetLastError();
}

extern "C" int tfq6_dequant_f32(
    const void* words,
    const void* scales,
    const void* su,
    const void* sv,
    const void* rowblk_rates,
    const void* rowblk_word_offs,
    void* out_f32,
    uint32_t pad_R, uint32_t pad_C,
    uint32_t orig_R, uint32_t orig_C,
    uint32_t uniform_rate_x2,
    void* stream_ptr
) {
    uint32_t n_blk = (pad_R >> 7) * (pad_C >> 7);
    hipStream_t st = reinterpret_cast<hipStream_t>(stream_ptr);
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(tfq6_dequant_block128_k<false>),
        dim3(n_blk), dim3(256), 0, st,
        reinterpret_cast<const uint32_t*>(words),
        reinterpret_cast<const __half*>(scales),
        reinterpret_cast<const __half*>(su),
        reinterpret_cast<const __half*>(sv),
        reinterpret_cast<const uint8_t*>(rowblk_rates),
        reinterpret_cast<const uint64_t*>(rowblk_word_offs),
        out_f32, pad_R, pad_C, orig_R, orig_C, uniform_rate_x2
    );
    return (int)hipGetLastError();
}

extern "C" int tfq6_decode_i8(
    const void* words,
    const void* rowblk_rates,
    const void* rowblk_word_offs,
    void* out_i8,
    uint32_t pad_R, uint32_t pad_C,
    uint32_t uniform_rate_x2,
    void* stream_ptr
) {
    uint32_t n_blk = (pad_R >> 7) * (pad_C >> 7);
    hipStream_t st = reinterpret_cast<hipStream_t>(stream_ptr);
    hipLaunchKernelGGL(
        tfq6_decode_i8_block128_k,
        dim3(n_blk), dim3(256), 0, st,
        reinterpret_cast<const uint32_t*>(words),
        reinterpret_cast<const uint8_t*>(rowblk_rates),
        reinterpret_cast<const uint64_t*>(rowblk_word_offs),
        reinterpret_cast<int8_t*>(out_i8),
        pad_R, pad_C, uniform_rate_x2
    );
    return (int)hipGetLastError();
}

extern "C" int tfq6_gemm_a8_f32(
    const void* X_f32,
    const void* words,
    const void* scales,
    const void* su,
    const void* sv,
    const void* rowblk_rates,
    const void* rowblk_word_offs,
    void* Y_f32,
    void* scratch_w_i8,   // [pad_R * pad_C] int8
    void* scratch_x_i8,   // [M * pad_C] int8
    void* scratch_sx_f64, // [M * (pad_C / 128)] double
    uint32_t M,
    uint32_t pad_R, uint32_t pad_C,
    uint32_t orig_R, uint32_t orig_C,
    uint32_t uniform_rate_x2,
    void* stream_ptr
) {
    hipStream_t st = reinterpret_cast<hipStream_t>(stream_ptr);
    uint32_t n_br = pad_R >> 7;
    uint32_t n_bc = pad_C >> 7;
    hipLaunchKernelGGL(
        tfq6_decode_i8_block128_k,
        dim3(n_br * n_bc), dim3(256), 0, st,
        reinterpret_cast<const uint32_t*>(words),
        reinterpret_cast<const uint8_t*>(rowblk_rates),
        reinterpret_cast<const uint64_t*>(rowblk_word_offs),
        reinterpret_cast<int8_t*>(scratch_w_i8),
        pad_R, pad_C, uniform_rate_x2
    );
    hipLaunchKernelGGL(
        tfq6_a8_quant_act_k,
        dim3(n_bc, M), dim3(32), 0, st,
        reinterpret_cast<const float*>(X_f32),
        reinterpret_cast<const __half*>(su),
        reinterpret_cast<int8_t*>(scratch_x_i8),
        reinterpret_cast<double*>(scratch_sx_f64),
        M, orig_C, pad_C
    );
    hipLaunchKernelGGL(
        tfq6_a8_gemm_from_i8_k,
        dim3(n_br, M), dim3(32), 0, st,
        reinterpret_cast<const int8_t*>(scratch_x_i8),
        reinterpret_cast<const double*>(scratch_sx_f64),
        reinterpret_cast<const int8_t*>(scratch_w_i8),
        reinterpret_cast<const __half*>(scales),
        reinterpret_cast<const __half*>(sv),
        reinterpret_cast<const uint8_t*>(rowblk_rates),
        reinterpret_cast<float*>(Y_f32),
        M, pad_R, pad_C, orig_R, uniform_rate_x2
    );
    return (int)hipGetLastError();
}
