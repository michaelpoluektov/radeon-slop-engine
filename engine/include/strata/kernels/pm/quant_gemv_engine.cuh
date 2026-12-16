// engine/include/strata/kernels/pm/quant_gemv_engine.cuh
// Unified quantized GEMV engine (P2) for gfx1103 (RDNA3 Wave32) & portable CUDA/HIP fallback.
//
// Consolidates:
//   - Dense Q8_1 v_dot4 GEMV (contiguous & row-indexed): q4_hc.cu (k_s8f_q8_halo*, k_skf_q8_halo*)
//   - Dense 1-slice INT8 v_dot4 GEMV (for dense N=5..24 crossover & non-pow2 WMMA tails)
//   - Dense F32-activation S_K GEMV: ling32_kernels.cu (gemv_sk_kernel), q4_gemv.cu (k_s8f_split), q4_hc.cu (k_s8f_f32_halo_idx)
//   - Fused Gate+Up SwiGLU S8_K GEMV (Q8_1 & F32): q4_hc.cu (k_gemv2_swiglu_s8_q8), ling32_layers.cu (gemv2_swiglu_kernel)
//   - Routed MoE strip-mined v_dot4 (c <= 8, replaces 48 k_moe_v3_i8_dot4 specializations with 14!)
//
// Performance & hardware guarantees on gfx1103:
//   - RDNA3 non-temporal (NT_LOAD=true -> SLC GL2 bypass) weight loads for N <= 8 streaming decode/verify (#8 A2)
//   - Zero spills, <= 56 VGPR for dense GEMV (avoiding the 64-VGPR LLVM RDNA3 scheduler cliff)
//   - Single-source codec unpacking via CodecTraits<C> / pm::unpack8<C, NT_LOAD>
#pragma once

#include "arch_gfx1103.cuh"
#include "codec_traits.cuh"
#include "norm_rope_router_engine.cuh"

#include <cstdint>

namespace strata::kernels::pm {

// Layout-identical 72-byte Q8_1 block (matches strata::ling32::gpu::Q8Blk)
struct Q8Block64 {
    int8_t qs[64];
    float d;
    float s;
};
static_assert(sizeof(Q8Block64) == 72, "Q8Block64 must match Q8Blk (72 B)");

#if defined(__CUDACC__) || defined(__HIPCC__)

__device__ __forceinline__ float pm_silu_exact(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float pm_silu_fast(float x) { return x / (1.0f + __expf(-x)); }
__device__ __forceinline__ float pm_swiglu_clamped(float g, float u, float lim, int post_silu) {
    if (lim > 0.0f) {
        const float gg = post_silu ? fminf(pm_silu_exact(g), lim) : pm_silu_exact(fminf(g, lim));
        return gg * fmaxf(-lim, fminf(u, lim));
    }
    return pm_silu_exact(g) * u;
}

// Load S_K header (fp16 D + u[g]) with optional non-temporal streaming hint for weight reads.
template <bool NT_LOAD>
__device__ __forceinline__ float ld_sb_eff_nt(const uint8_t* blk, int g) {
#if defined(__GFX11__) || defined(__GFX12__)
    const uint64_t hdr = ld_u64_a2<NT_LOAD>(blk);
    const float Dh = __half2float(__ushort_as_half(static_cast<unsigned short>(hdr & 0xFFFFu)));
    return Dh * div255(static_cast<uint32_t>((hdr >> (16 + (g << 3))) & 0xFFu));
#else
    return sb_eff_scale<NT_LOAD>(blk, g);
#endif
}

// =================================================================================================
// 1. Unified Dense Q8_1 v_dot4 GEMV (contiguous or row-indexed, WPR in {1, 4}, NT_TILE in {1,2,4,8})
//    grid = dim3((rows + (4/WPR) - 1) / (4/WPR), (N + NT_TILE - 1) / NT_TILE), block = 128
// =================================================================================================
template <int CODE, int WPR, int NT_TILE, bool INDEXED, bool NT_LOAD>
__global__ void __launch_bounds__(128)
k_gemv_sk_q8_engine(const uint8_t* __restrict__ W, const int32_t* __restrict__ row_ids,
                    int rows, int K, const Q8Block64* __restrict__ xq, int N,
                    float* __restrict__ out, int out_stride, int accumulate = 0) {
    static_assert(WPR == 1 || WPR == 4, "WPR must be 1 or 4");
    constexpr int RPB = 4 / WPR;
    constexpr int kSbBytes = CodecTraits<CODE>::kSbBytes;
    constexpr bool kSigned = CodecTraits<CODE>::kSigned;
    constexpr float kHalfDiv8 = CodecTraits<CODE>::kHalfOffset * 0.125f;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row_in_block = (WPR == 1) ? warp : 0;
    const int part = (WPR == 1) ? 0 : warp;
    const int row = static_cast<int>(blockIdx.x) * RPB + row_in_block;
    const int t0 = static_cast<int>(blockIdx.y) * NT_TILE;
    const int nt = min(NT_TILE, N - t0);
    if (nt <= 0) return;

    const int nsb = K >> 8;
    const int ngr = K >> 6;
    const int g = lane >> 3;
    const int l8 = (lane & 7) * 8;

    float acc[NT_TILE];
#pragma unroll
    for (int t = 0; t < NT_TILE; ++t) acc[t] = 0.0f;

    if (row < rows) {
        const int src_row = INDEXED ? row_ids[row] : row;
        const uint8_t* wr = W + static_cast<size_t>(src_row) * nsb * kSbBytes;
        constexpr int kUnr = (NT_TILE == 1) ? 2 : 1;
#pragma unroll kUnr
        for (int sb = part; sb < nsb; sb += WPR) {
            const uint8_t* sbp = wr + static_cast<size_t>(sb) * kSbBytes;
            const float eff = ld_sb_eff_nt<NT_LOAD>(sbp, g);
            uint32_t w0, w1;
            unpack8<CODE, NT_LOAD>(sbp, lane, nullptr, w0, w1);
            const int grp_off = sb * 4 + g;
#pragma unroll
            for (int t = 0; t < NT_TILE; ++t) {
                if (NT_TILE > 1 && t >= nt) break;
                const Q8Block64& xb = xq[static_cast<size_t>(t0 + t) * ngr + grp_off];
                const int2 x01 = *reinterpret_cast<const int2*>(xb.qs + l8);
                int isum = dp4a_i8(static_cast<int>(w0), x01.x, 0);
                isum = dp4a_i8(static_cast<int>(w1), x01.y, isum);
                if constexpr (kSigned) {
                    acc[t] = fmaf(eff * xb.d, static_cast<float>(isum), acc[t]);
                } else {
                    const float2 ds = *reinterpret_cast<const float2*>(&xb.d);
                    acc[t] = fmaf(eff, fmaf(ds.x, static_cast<float>(isum), -kHalfDiv8 * ds.y), acc[t]);
                }
            }
        }
    }

    if constexpr (WPR == 1) {
        if (row < rows) {
#pragma unroll
            for (int t = 0; t < NT_TILE; ++t) {
                if (NT_TILE > 1 && t >= nt) break;
                const float s = warp_sum_dpp(acc[t]);
                if (lane == 0) {
                    float* dst = out + static_cast<size_t>(t0 + t) * out_stride + row;
                    *dst = accumulate ? (*dst + s) : s;
                }
            }
        }
    } else {
        __shared__ float part_sum[4][NT_TILE];
#pragma unroll
        for (int t = 0; t < NT_TILE; ++t) {
            if (NT_TILE > 1 && t >= nt) break;
            const float s = warp_sum_dpp(acc[t]);
            if (lane == 0) part_sum[warp][t] = s;
        }
        __syncthreads();
        if (lane == 0 && part == 0 && row < rows) {
#pragma unroll
            for (int t = 0; t < NT_TILE; ++t) {
                if (NT_TILE > 1 && t >= nt) break;
                const float v = ((part_sum[0][t] + part_sum[1][t]) + part_sum[2][t]) + part_sum[3][t];
                float* dst = out + static_cast<size_t>(t0 + t) * out_stride + row;
                *dst = accumulate ? (*dst + v) : v;
            }
        }
    }
}

// =================================================================================================
// 2. Unified Dense 1-Slice INT8 (x1, xs) v_dot4 GEMV
//    Consumes the exact (int8_t* x1, float* xs) format of QuantWmmaEngine with zero extra quant_q8!
//    Used for model-driven dense crossover (S8_K N=5..24, S4..S6_K N=5..15) AND non-pow2 WMMA tails.
//    grid = dim3((rows + 3) / 4, (N + NT_TILE - 1) / NT_TILE), block = 128
// =================================================================================================
template <int CODE, int NT_TILE, bool NT_LOAD>
__global__ void __launch_bounds__(128)
k_gemv_sk_i8_engine(const uint8_t* __restrict__ W, int rows, int K,
                    const int8_t* __restrict__ x1, const float* __restrict__ xs, int N,
                    float* __restrict__ out, int out_stride) {
    constexpr int kSbBytes = CodecTraits<CODE>::kSbBytes;
    constexpr float kHsDiv255 = CodecTraits<CODE>::kWmmaScaleMul / 255.0f;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = static_cast<int>(blockIdx.x) * 4 + warp;
    const int t0 = static_cast<int>(blockIdx.y) * NT_TILE;
    const int nt = min(NT_TILE, N - t0);
    if (row >= rows || nt <= 0) return;

    const int nsb = K >> 8;
    const int ngr = K >> 6;
    const int g = lane >> 3;
    const int l8 = lane * 8;
    const uint8_t* wr = W + static_cast<size_t>(row) * nsb * kSbBytes;

    float acc[NT_TILE];
#pragma unroll
    for (int t = 0; t < NT_TILE; ++t) acc[t] = 0.0f;

#pragma unroll 1
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* sbp = wr + static_cast<size_t>(sb) * kSbBytes;
        const uint64_t hdr = ld_u64_a2<NT_LOAD>(sbp);
        const float eff = sb_hdr_eff(hdr, g, kHsDiv255);
        uint32_t w0, w1;
        unpack8<CODE, NT_LOAD>(sbp, lane, nullptr, w0, w1);
        const uint2 wi = i8_decode8<CODE>(w0, w1);
        const int grp_off = sb * 4 + g;
        const size_t xoff = static_cast<size_t>(sb) * 256 + l8;
#pragma unroll
        for (int t = 0; t < NT_TILE; ++t) {
            if (NT_TILE > 1 && t >= nt) break;
            const size_t tk = static_cast<size_t>(t0 + t);
            const int2 x01 = *reinterpret_cast<const int2*>(x1 + tk * K + xoff);
            const float isq = xs[tk * ngr + grp_off];
            int isum = dp4a_i8(static_cast<int>(wi.x), x01.x, 0);
            isum = dp4a_i8(static_cast<int>(wi.y), x01.y, isum);
            acc[t] = fmaf(eff * isq, static_cast<float>(isum), acc[t]);
        }
    }

#pragma unroll
    for (int t = 0; t < NT_TILE; ++t) {
        if (NT_TILE > 1 && t >= nt) break;
        const float s = warp_sum_dpp(acc[t]);
        if (lane == 0) out[static_cast<size_t>(t0 + t) * out_stride + row] = s;
    }
}

// =================================================================================================
// 3. Unified Dense FP32-Activation S_K GEMV (exact reference / fallback path)
//    Replaces ling32_kernels::gemv_sk_kernel<false>, q4_gemv::k_s8f_split, q4_hc::k_s8f_f32_halo_idx.
// =================================================================================================
template <int CODE, int WPR, int NT_TILE, bool INDEXED, bool NT_LOAD>
__global__ void __launch_bounds__(128)
k_gemv_sk_f32_engine(const uint8_t* __restrict__ W, const int32_t* __restrict__ row_ids,
                     int rows, int K, const float* __restrict__ x, int N,
                     float* __restrict__ out, int out_stride, int accumulate) {
    static_assert(WPR == 1 || WPR == 4, "WPR must be 1 or 4");
    constexpr int RPB = 4 / WPR;
    constexpr int kSbBytes = CodecTraits<CODE>::kSbBytes;
    constexpr bool kSigned = CodecTraits<CODE>::kSigned;
    constexpr float kHalf = CodecTraits<CODE>::kHalfOffset;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row_in_block = (WPR == 1) ? warp : 0;
    const int part = (WPR == 1) ? 0 : warp;
    const int row = static_cast<int>(blockIdx.x) * RPB + row_in_block;
    const int t0 = static_cast<int>(blockIdx.y) * NT_TILE;
    const int nt = min(NT_TILE, N - t0);
    if (nt <= 0) return;

    const int nsb = K >> 8;
    const int g = lane >> 3;
    const int idx0 = lane * 8;

    float acc[NT_TILE];
#pragma unroll
    for (int t = 0; t < NT_TILE; ++t) acc[t] = 0.0f;

    if (row < rows) {
        const int src_row = INDEXED ? row_ids[row] : row;
        const uint8_t* wr = W + static_cast<size_t>(src_row) * nsb * kSbBytes;
        constexpr int kUnr = (NT_TILE == 1) ? 2 : 1;
#pragma unroll kUnr
        for (int sb = part; sb < nsb; sb += WPR) {
            const uint8_t* sbp = wr + static_cast<size_t>(sb) * kSbBytes;
            const float eff = ld_sb_eff_nt<NT_LOAD>(sbp, g);
            uint32_t w0, w1;
            unpack8<CODE, NT_LOAD>(sbp, lane, nullptr, w0, w1);
            const uint32_t ww[2] = {w0, w1};
#pragma unroll
            for (int t = 0; t < NT_TILE; ++t) {
                if (NT_TILE > 1 && t >= nt) break;
                const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(t0 + t) * K + sb * 256 + idx0);
                const float4 xa = xp[0], xb = xp[1];
                const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
                float s = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint32_t byte = (ww[j >> 2] >> (8 * (j & 3))) & 0xFFu;
                    const float q = kSigned ? static_cast<float>(static_cast<int8_t>(byte))
                                            : (static_cast<float>(byte) - kHalf);
                    s += q * xs[j];
                }
                acc[t] += eff * s;
            }
        }
    }

    if constexpr (WPR == 1) {
        if (row < rows) {
#pragma unroll
            for (int t = 0; t < NT_TILE; ++t) {
                if (NT_TILE > 1 && t >= nt) break;
                const float v = warp_sum_f32(acc[t]);
                if (lane == 0) {
                    float* dst = out + static_cast<size_t>(t0 + t) * out_stride + row;
                    *dst = accumulate ? (*dst + v) : v;
                }
            }
        }
    } else {
        __shared__ float part_sum[4][NT_TILE];
#pragma unroll
        for (int t = 0; t < NT_TILE; ++t) {
            if (NT_TILE > 1 && t >= nt) break;
            const float v = warp_sum_f32(acc[t]);
            if (lane == 0) part_sum[warp][t] = v;
        }
        __syncthreads();
        if (lane == 0 && part == 0 && row < rows) {
#pragma unroll
            for (int t = 0; t < NT_TILE; ++t) {
                if (NT_TILE > 1 && t >= nt) break;
                const float r = ((part_sum[0][t] + part_sum[1][t]) + part_sum[2][t]) + part_sum[3][t];
                float* dst = out + static_cast<size_t>(t0 + t) * out_stride + row;
                *dst = accumulate ? (*dst + r) : r;
            }
        }
    }
}

// =================================================================================================
// 4. Unified Fused Gate+Up SwiGLU S8_K GEMV (Q8_1 v_dot4 & exact FP32)
//    Replaces 10 k_gemv2_swiglu_s8_q8<1..8,12,16> in q4_hc.cu and 3 gemv2_swiglu_kernel in ling32_layers.cu.
// =================================================================================================
template <int NT_TILE, bool NT_LOAD>
__global__ void __launch_bounds__(128)
k_gemv2_swiglu_s8_q8_engine(const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu,
                            int rows, int K, const Q8Block64* __restrict__ xq, int N,
                            float* __restrict__ out, int out_stride) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = static_cast<int>(blockIdx.x) * 4 + warp;
    const int t0 = static_cast<int>(blockIdx.y) * NT_TILE;
    const int nt = min(NT_TILE, N - t0);
    if (row >= rows || nt <= 0) return;

    const int nsb = K >> 8;
    const int ngr = K >> 6;
    const int g = lane >> 3;
    const int l8 = (lane & 7) * 8;
    const uint8_t* wg_r = Wg + static_cast<size_t>(row) * nsb * 262;
    const uint8_t* wu_r = Wu + static_cast<size_t>(row) * nsb * 262;

    float ag[NT_TILE], au[NT_TILE];
#pragma unroll
    for (int t = 0; t < NT_TILE; ++t) { ag[t] = 0.0f; au[t] = 0.0f; }

    constexpr int kUnr = (NT_TILE == 1) ? 2 : 1;
#pragma unroll kUnr
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* bg = wg_r + static_cast<size_t>(sb) * 262;
        const uint8_t* bu = wu_r + static_cast<size_t>(sb) * 262;
        const float effg = ld_sb_eff_nt<NT_LOAD>(bg, g);
        const float effu = ld_sb_eff_nt<NT_LOAD>(bu, g);
        uint32_t wg0, wg1, wu0, wu1;
        unpack8<8, NT_LOAD>(bg, lane, nullptr, wg0, wg1);
        unpack8<8, NT_LOAD>(bu, lane, nullptr, wu0, wu1);
        const int grp_off = sb * 4 + g;
#pragma unroll
        for (int t = 0; t < NT_TILE; ++t) {
            if (NT_TILE > 1 && t >= nt) break;
            const Q8Block64& xb = xq[static_cast<size_t>(t0 + t) * ngr + grp_off];
            const int2 x01 = *reinterpret_cast<const int2*>(xb.qs + l8);
            const float xd = xb.d;
            int ig = dp4a_i8(static_cast<int>(wg0), x01.x, 0);
            ig = dp4a_i8(static_cast<int>(wg1), x01.y, ig);
            int iu = dp4a_i8(static_cast<int>(wu0), x01.x, 0);
            iu = dp4a_i8(static_cast<int>(wu1), x01.y, iu);
            ag[t] = fmaf(effg * xd, static_cast<float>(ig), ag[t]);
            au[t] = fmaf(effu * xd, static_cast<float>(iu), au[t]);
        }
    }

#pragma unroll
    for (int t = 0; t < NT_TILE; ++t) {
        if (NT_TILE > 1 && t >= nt) break;
        const float sg = warp_sum_dpp(ag[t]);
        const float su = warp_sum_dpp(au[t]);
        if (lane == 0) out[static_cast<size_t>(t0 + t) * out_stride + row] = pm_silu_fast(sg) * su;
    }
}

template <int NT_TILE, bool NT_LOAD>
__global__ void __launch_bounds__(128)
k_gemv2_swiglu_s8_f32_engine(const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu,
                             int rows, int K, const float* __restrict__ act, int N,
                             float lim, int post_silu, float* __restrict__ out, int out_stride) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = static_cast<int>(blockIdx.x) * 4 + warp;
    const int t0 = static_cast<int>(blockIdx.y) * NT_TILE;
    const int nt = min(NT_TILE, N - t0);
    if (row >= rows || nt <= 0) return;

    const int nsb = K >> 8;
    const int g = lane >> 3;
    const int idx0 = lane * 8;
    const uint8_t* wg_r = Wg + static_cast<size_t>(row) * nsb * 262;
    const uint8_t* wu_r = Wu + static_cast<size_t>(row) * nsb * 262;

    float ag[NT_TILE], au[NT_TILE];
#pragma unroll
    for (int t = 0; t < NT_TILE; ++t) { ag[t] = 0.0f; au[t] = 0.0f; }

    constexpr int kUnr = (NT_TILE == 1) ? 2 : 1;
#pragma unroll kUnr
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* bg = wg_r + static_cast<size_t>(sb) * 262;
        const uint8_t* bu = wu_r + static_cast<size_t>(sb) * 262;
        const float effg = ld_sb_eff_nt<NT_LOAD>(bg, g);
        const float effu = ld_sb_eff_nt<NT_LOAD>(bu, g);
        uint32_t wg0, wg1, wu0, wu1;
        unpack8<8, NT_LOAD>(bg, lane, nullptr, wg0, wg1);
        unpack8<8, NT_LOAD>(bu, lane, nullptr, wu0, wu1);
        const uint32_t wwg[2] = {wg0, wg1}, wwu[2] = {wu0, wu1};
#pragma unroll
        for (int t = 0; t < NT_TILE; ++t) {
            if (NT_TILE > 1 && t >= nt) break;
            const float4* xp = reinterpret_cast<const float4*>(act + static_cast<size_t>(t0 + t) * K + sb * 256 + idx0);
            const float4 xa = xp[0], xb = xp[1];
            const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
            float sg = 0.0f, su = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                sg += static_cast<float>(static_cast<int8_t>((wwg[j >> 2] >> (8 * (j & 3))) & 0xFFu)) * xs[j];
                su += static_cast<float>(static_cast<int8_t>((wwu[j >> 2] >> (8 * (j & 3))) & 0xFFu)) * xs[j];
            }
            ag[t] += effg * sg;
            au[t] += effu * su;
        }
    }

#pragma unroll
    for (int t = 0; t < NT_TILE; ++t) {
        if (NT_TILE > 1 && t >= nt) break;
        const float sg = warp_sum_f32(ag[t]);
        const float su = warp_sum_f32(au[t]);
        if (lane == 0) out[static_cast<size_t>(t0 + t) * out_stride + row] = pm_swiglu_clamped(sg, su, lim, post_silu);
    }
}

// =================================================================================================
// 5. Unified Persistent Strip-Mined v_dot4 Routed MoE Engine (handles cnt in [1..8] in 1 weight pass!)
//    Replaces 48 k_moe_v3_i8_dot4<C, DN, FUSED_GU, NT_MAX, NT_MIN> kernels with 14 (7 active codecs x 2)!
//    Uses NT_LOAD=true for one-shot expert weights (keeping 2 MiB GL2 free for KV/GDN) & <=64 VGPR.
// =================================================================================================
template <int C, bool DN, bool FUSED_GU, typename ExpertDescT>
__global__ void __launch_bounds__(128)
k_moe_dot4_engine(const uint8_t* __restrict__ sec4, const ExpertDescT* __restrict__ desc, int layer_base,
                  const uint8_t* const* __restrict__ slab_ptrs, const int* __restrict__ perm,
                  const int* __restrict__ b_te, const int* __restrict__ b_toff, const int* __restrict__ b_ntiles, int slot,
                  int gx, int top_k, int rows, int K, int I,
                  const int8_t* __restrict__ x1, const float* __restrict__ xs,
                  uint16_t* __restrict__ out_b,
                  const uint32_t* __restrict__ e8p_tab, const uint32_t* __restrict__ trit_tab,
                  int sxd_is_inv = 0) {
    const int ntiles = b_ntiles[slot];
    const int total_work = ntiles * gx;
    if (static_cast<int>(blockIdx.x) >= total_work) return;

    __shared__ __align__(16) uint32_t s_tab[(C == 1 || C == 7) ? 512 : 1];
    __shared__ uint16_t s_lo[4][4];
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const uint32_t* tab = nullptr;
    if constexpr (C == 7) {
        reinterpret_cast<uint4*>(s_tab)[tid] = reinterpret_cast<const uint4*>(e8p_tab)[tid];
        __syncthreads();
        tab = s_tab;
    } else if constexpr (C == 1) {
        reinterpret_cast<uint4*>(s_tab)[tid] = reinterpret_cast<const uint4*>(trit_tab)[tid];
        __syncthreads();
        tab = s_tab;
    }

    constexpr int SBB = CodecTraits<C>::kSbBytes;
    constexpr float kHsDiv255 = CodecTraits<C>::kWmmaScaleMul / 255.0f;
    const int nsb = K >> 8, ngr = K >> 6;
    const int g = lane >> 3;
    const int l8 = lane * 8;

    for (int work = static_cast<int>(blockIdx.x); work < total_work; work += static_cast<int>(gridDim.x)) {
        const int tile = work / gx;
        const int rb = work - tile * gx;
        const int ec = b_te[tile];
        const int e = ec & 0xFFFF;
        const int cnt = ec >> 16;
        const int first = b_toff[tile];
        const ExpertDescT d = desc[layer_base + e];
        const uint8_t* slab = slab_ptrs ? slab_ptrs[layer_base + e] : (sec4 + d.off);
        if (!slab) continue;

        const uint8_t* wbase = slab + (DN ? d.dn_off : 2 * I);

        // Fast path for single-hit experts (cnt == 1, ~55-75% of verify experts at N=4..8):
        // scalar accumulators, zero token loop, simultaneous Gate+Up / Row0+Row1 global loads for 2x MLP.
        if (cnt == 1) {
            const int p0 = readfirstlane_i32(perm[first]);
            const int a0_row = readfirstlane_i32(DN ? p0 : (p0 / top_k));
            const int8_t* x1_row = x1 + static_cast<size_t>(a0_row) * K + l8;
            const float* xs_row = xs + static_cast<size_t>(a0_row) * ngr + g;
            if constexpr (FUSED_GU) {
                const int r_base = rb * 16 + warp * 4;
                const __half* sxd = reinterpret_cast<const __half*>(slab) + r_base;
#pragma unroll 1
                for (int pair = 0; pair < 2; ++pair) {
                    uint32_t opack = 0;
#pragma unroll 1
                    for (int sub = 0; sub < 2; ++sub) {
                        const int ch = pair * 2 + sub;
                        const int r = r_base + ch;
                        const uint8_t* wg_p = wbase + static_cast<size_t>(r) * nsb * SBB;
                        const uint8_t* wu_p = wbase + static_cast<size_t>(I + r) * nsb * SBB;
                        float g_acc = 0.0f, u_acc = 0.0f;
                        constexpr int kUnr1 = (C == 4 || C == 8) ? 2 : 1;
#pragma unroll kUnr1
                        for (int sb = 0; sb < nsb; ++sb) {
                            const uint8_t* bg = wg_p + static_cast<size_t>(sb) * SBB;
                            const uint8_t* bu = wu_p + static_cast<size_t>(sb) * SBB;
                            const uint64_t hg = ld_u64_a2<false>(bg);
                            const uint64_t hu = ld_u64_a2<false>(bu);
                            const float eg = sb_hdr_eff(hg, g, kHsDiv255);
                            const float eu = sb_hdr_eff(hu, g, kHsDiv255);
                            uint32_t gw0, gw1, uw0, uw1;
                            unpack8<C, false>(bg, lane, tab, gw0, gw1);
                            unpack8<C, false>(bu, lane, tab, uw0, uw1);
                            const uint2 gwi = i8_decode8<C>(gw0, gw1);
                            const uint2 uwi = i8_decode8<C>(uw0, uw1);
                            const int2 x01 = *reinterpret_cast<const int2*>(x1_row + static_cast<size_t>(sb) * 256);
                            const float isq = xs_row[sb * 4];
                            int ig = dp4a_i8(static_cast<int>(gwi.x), x01.x, 0);
                            ig = dp4a_i8(static_cast<int>(gwi.y), x01.y, ig);
                            int iu = dp4a_i8(static_cast<int>(uwi.x), x01.x, 0);
                            iu = dp4a_i8(static_cast<int>(uwi.y), x01.y, iu);
                            g_acc = fmaf(eg * isq, static_cast<float>(ig), g_acc);
                            u_acc = fmaf(eu * isq, static_cast<float>(iu), u_acc);
                        }
                        const float gv = warp_sum_dpp(g_acc);
                        const float uv = warp_sum_dpp(u_acc);
                        if (lane == 0) {
                            const float sv = __half2float(sxd[ch]);
                            const float inv_sxd = sxd_is_inv ? sv : (1.0f / sv);
                            const uint32_t bv = static_cast<uint32_t>(f32_to_bf16_rn(pm_silu_fast(gv) * uv * inv_sxd));
                            if (sub == 0) opack = bv;
                            else *reinterpret_cast<uint32_t*>(out_b + static_cast<size_t>(p0) * I + r_base + pair * 2) = opack | (bv << 16);
                        }
                    }
                }
            } else {
                const int r_base = rb * 32 + warp * 8;
#pragma unroll 1
                for (int ch = 0; ch < 4; ++ch) {
                    const int r0 = r_base + ch * 2;
                    if (r0 >= rows) break;
                    const uint8_t* w0_p = wbase + static_cast<size_t>(r0) * nsb * SBB;
                    const uint8_t* w1_p = wbase + static_cast<size_t>(min(r0 + 1, rows - 1)) * nsb * SBB;
                    float a0 = 0.0f, a1 = 0.0f;
                    constexpr int kUnr1 = (C == 4 || C == 8) ? 2 : 1;
#pragma unroll kUnr1
                    for (int sb = 0; sb < nsb; ++sb) {
                        const uint8_t* b0 = w0_p + static_cast<size_t>(sb) * SBB;
                        const uint8_t* b1 = w1_p + static_cast<size_t>(sb) * SBB;
                        const uint64_t h0 = ld_u64_a2<false>(b0);
                        const uint64_t h1 = ld_u64_a2<false>(b1);
                        const float e0 = sb_hdr_eff(h0, g, kHsDiv255);
                        const float e1 = sb_hdr_eff(h1, g, kHsDiv255);
                        uint32_t w00, w01, w10, w11;
                        unpack8<C, false>(b0, lane, tab, w00, w01);
                        unpack8<C, false>(b1, lane, tab, w10, w11);
                        const uint2 wi0 = i8_decode8<C>(w00, w01);
                        const uint2 wi1 = i8_decode8<C>(w10, w11);
                        const int2 x01 = *reinterpret_cast<const int2*>(x1_row + static_cast<size_t>(sb) * 256);
                        const float isq = xs_row[sb * 4];
                        int i0 = dp4a_i8(static_cast<int>(wi0.x), x01.x, 0);
                        i0 = dp4a_i8(static_cast<int>(wi0.y), x01.y, i0);
                        int i1 = dp4a_i8(static_cast<int>(wi1.x), x01.x, 0);
                        i1 = dp4a_i8(static_cast<int>(wi1.y), x01.y, i1);
                        a0 = fmaf(e0 * isq, static_cast<float>(i0), a0);
                        a1 = fmaf(e1 * isq, static_cast<float>(i1), a1);
                    }
                    const float v0 = warp_sum_dpp(a0);
                    const float v1 = warp_sum_dpp(a1);
                    if (lane == 0) {
                        *reinterpret_cast<uint32_t*>(out_b + static_cast<size_t>(p0) * rows + r0) = f32x2_to_bf16x2_rn(v0, v1);
                    }
                }
            }
            continue;
        }

        // Multi-token path (cnt >= 2, strip-mined by 4):
        // SGPR arow[4] via readfirstlane, LDS s_lo[warp][4], simultaneous Gate+Up / Row0+Row1 loads (1x x1/xs read).
        for (int t0 = 0; t0 < cnt; t0 += 4) {
            const int nt = min(4, cnt - t0);
            const int p_first = readfirstlane_i32(perm[first + t0]);
            int arow[4];
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const int p = (t < nt) ? readfirstlane_i32(perm[first + t0 + t]) : p_first;
                arow[t] = readfirstlane_i32(DN ? p : (p / top_k));
            }

            if constexpr (FUSED_GU) {
                const int r_base = rb * 16 + warp * 4;
                const __half* sxd = reinterpret_cast<const __half*>(slab) + r_base;
#pragma unroll 1
                for (int pair = 0; pair < 2; ++pair) {
#pragma unroll 1
                    for (int sub = 0; sub < 2; ++sub) {
                        const int ch = pair * 2 + sub;
                        const int r = r_base + ch;
                        const uint8_t* wg_p = wbase + static_cast<size_t>(r) * nsb * SBB;
                        const uint8_t* wu_p = wbase + static_cast<size_t>(I + r) * nsb * SBB;
                        float g_acc[4] = {}, u_acc[4] = {};
#pragma unroll 1
                        for (int sb = 0; sb < nsb; ++sb) {
                            const uint8_t* bg = wg_p + static_cast<size_t>(sb) * SBB;
                            const uint8_t* bu = wu_p + static_cast<size_t>(sb) * SBB;
                            const uint64_t hg = ld_u64_a2<false>(bg);
                            const uint64_t hu = ld_u64_a2<false>(bu);
                            const float eg = sb_hdr_eff(hg, g, kHsDiv255);
                            const float eu = sb_hdr_eff(hu, g, kHsDiv255);
                            uint32_t gw0, gw1, uw0, uw1;
                            unpack8<C, false>(bg, lane, tab, gw0, gw1);
                            unpack8<C, false>(bu, lane, tab, uw0, uw1);
                            const uint2 gwi = i8_decode8<C>(gw0, gw1);
                            const uint2 uwi = i8_decode8<C>(uw0, uw1);
                            const int grp_off = sb * 4 + g;
                            const size_t xoff = static_cast<size_t>(sb) * 256 + l8;
#pragma unroll
                            for (int t = 0; t < 4; ++t) {
                                if (t >= nt) break;
                                const int2 x01 = *reinterpret_cast<const int2*>(x1 + static_cast<size_t>(arow[t]) * K + xoff);
                                const float isq = xs[static_cast<size_t>(arow[t]) * ngr + grp_off];
                                int ig = dp4a_i8(static_cast<int>(gwi.x), x01.x, 0);
                                ig = dp4a_i8(static_cast<int>(gwi.y), x01.y, ig);
                                int iu = dp4a_i8(static_cast<int>(uwi.x), x01.x, 0);
                                iu = dp4a_i8(static_cast<int>(uwi.y), x01.y, iu);
                                g_acc[t] = fmaf(eg * isq, static_cast<float>(ig), g_acc[t]);
                                u_acc[t] = fmaf(eu * isq, static_cast<float>(iu), u_acc[t]);
                            }
                        }
                        float inv_sxd = 0.0f;
                        if (lane == 0) {
                            const float sv = __half2float(sxd[ch]);
                            inv_sxd = sxd_is_inv ? sv : (1.0f / sv);
                        }
#pragma unroll
                        for (int t = 0; t < 4; ++t) {
                            if (t >= nt) break;
                            const float gv = warp_sum_dpp(g_acc[t]);
                            const float uv = warp_sum_dpp(u_acc[t]);
                            if (lane == 0) {
                                const uint16_t bv = f32_to_bf16_rn(pm_silu_fast(gv) * uv * inv_sxd);
                                if (sub == 0) {
                                    s_lo[warp][t] = bv;
                                } else {
                                    const uint32_t packed = static_cast<uint32_t>(s_lo[warp][t]) | (static_cast<uint32_t>(bv) << 16);
                                    const int op_t = perm[first + t0 + t];
                                    *reinterpret_cast<uint32_t*>(out_b + static_cast<size_t>(op_t) * I + r_base + pair * 2) = packed;
                                }
                            }
                        }
                    }
                }
            } else {
                const int r_base = rb * 32 + warp * 8;
#pragma unroll 1
                for (int ch = 0; ch < 4; ++ch) {
                    const int r0 = r_base + ch * 2;
                    if (r0 >= rows) break;
                    const uint8_t* w0_p = wbase + static_cast<size_t>(r0) * nsb * SBB;
                    const uint8_t* w1_p = wbase + static_cast<size_t>(min(r0 + 1, rows - 1)) * nsb * SBB;
                    float a0[4] = {}, a1[4] = {};
#pragma unroll 1
                    for (int sb = 0; sb < nsb; ++sb) {
                        const uint8_t* b0 = w0_p + static_cast<size_t>(sb) * SBB;
                        const uint8_t* b1 = w1_p + static_cast<size_t>(sb) * SBB;
                        const uint64_t h0 = ld_u64_a2<false>(b0);
                        const uint64_t h1 = ld_u64_a2<false>(b1);
                        const float e0 = sb_hdr_eff(h0, g, kHsDiv255);
                        const float e1 = sb_hdr_eff(h1, g, kHsDiv255);
                        uint32_t w00, w01, w10, w11;
                        unpack8<C, false>(b0, lane, tab, w00, w01);
                        unpack8<C, false>(b1, lane, tab, w10, w11);
                        const uint2 wi0 = i8_decode8<C>(w00, w01);
                        const uint2 wi1 = i8_decode8<C>(w10, w11);
                        const int grp_off = sb * 4 + g;
                        const size_t xoff = static_cast<size_t>(sb) * 256 + l8;
#pragma unroll
                        for (int t = 0; t < 4; ++t) {
                            if (t >= nt) break;
                            const int2 x01 = *reinterpret_cast<const int2*>(x1 + static_cast<size_t>(arow[t]) * K + xoff);
                            const float isq = xs[static_cast<size_t>(arow[t]) * ngr + grp_off];
                            int i0 = dp4a_i8(static_cast<int>(wi0.x), x01.x, 0);
                            i0 = dp4a_i8(static_cast<int>(wi0.y), x01.y, i0);
                            int i1 = dp4a_i8(static_cast<int>(wi1.x), x01.x, 0);
                            i1 = dp4a_i8(static_cast<int>(wi1.y), x01.y, i1);
                            a0[t] = fmaf(e0 * isq, static_cast<float>(i0), a0[t]);
                            a1[t] = fmaf(e1 * isq, static_cast<float>(i1), a1[t]);
                        }
                    }
#pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        if (t >= nt) break;
                        const float v0 = warp_sum_dpp(a0[t]);
                        const float v1 = warp_sum_dpp(a1[t]);
                        if (lane == 0) {
                            const int op_t = perm[first + t0 + t];
                            *reinterpret_cast<uint32_t*>(out_b + static_cast<size_t>(op_t) * rows + r0) = f32x2_to_bf16x2_rn(v0, v1);
                        }
                    }
                }
            }
        }
    }
}

// =================================================================================================
// 6. TILE_16x64_W32_SOA (format "S8_K_T16", code 16) Layout Policy for QuantGemvEngine
//    Layout (opt_layout.hpp):
//      - Region 0 (offset 0):  uint16_t scales[M/16][K/64][16] (pre-multiplied fp16 eff_scale, 0 div255)
//      - Region 1 (128B aln):  int8_t   weights[M/16][K/64][4][16][16] (1024 B / 16x64 tile)
//    Wave32 mapping: lane = (half << 4) | r (r in 0..15, half in 0..1) -> ONE 512 B coalesced
//    global_load_b128 reads 2 sub-tiles x 16 rows with zero 6B headers, zero div255, and 1-shuffle
//    reduction (__shfl_xor_sync(..., 16)) -> 64 B coalesced output stores!
// =================================================================================================
__host__ __device__ __forceinline__ size_t s8k_t16_weights_offset(int rows, int K) {
    const size_t scales_bytes = static_cast<size_t>(rows) * static_cast<size_t>(K >> 6) * sizeof(uint16_t);
    return (scales_bytes + 127u) & ~size_t(127u);
}

template <int WPR_K, int NT_TILE, bool NT_LOAD>
__global__ void __launch_bounds__(128)
k_gemv_s8t16_q8_engine(const uint8_t* __restrict__ W, int rows, int total_rows, int K,
                       const Q8Block64* __restrict__ xq, int N,
                       float* __restrict__ out, int out_stride) {
    static_assert(WPR_K == 1 || WPR_K == 4, "WPR_K must be 1 or 4");
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = lane & 15;
    const int half = lane >> 4;
    const int m_tiles = rows >> 4;
    const int tm = (WPR_K == 1) ? (static_cast<int>(blockIdx.x) * 4 + warp) : static_cast<int>(blockIdx.x);
    const int part = (WPR_K == 1) ? 0 : warp;
    const int t0 = static_cast<int>(blockIdx.y) * NT_TILE;
    const int nt = min(NT_TILE, N - t0);
    if (nt <= 0) return;

    const int kt = K >> 6;
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(W);
    const uint8_t* weights = W + s8k_t16_weights_offset(total_rows, K);

    float acc[NT_TILE];
#pragma unroll
    for (int t = 0; t < NT_TILE; ++t) acc[t] = 0.0f;

    if (tm < m_tiles) {
#pragma unroll 1
        for (int tk = part; tk < kt; tk += WPR_K) {
            const size_t tidx = static_cast<size_t>(tm) * kt + tk;
            const float eff = __half2float(__ushort_as_half(
                ld_u16_a2<NT_LOAD>(reinterpret_cast<const uint8_t*>(scales + tidx * 16 + r))));
            const uint8_t* tile = weights + tidx * 1024;
            const uint4 w0 = ld_u4<NT_LOAD>(reinterpret_cast<const uint4*>(tile + static_cast<size_t>(half) * 256 + r * 16));
            const uint4 w1 = ld_u4<NT_LOAD>(reinterpret_cast<const uint4*>(tile + static_cast<size_t>(2 + half) * 256 + r * 16));
#pragma unroll
            for (int t = 0; t < NT_TILE; ++t) {
                if (NT_TILE > 1 && t >= nt) break;
                const Q8Block64& xb = xq[static_cast<size_t>(t0 + t) * kt + tk];
                const int2* xp0 = reinterpret_cast<const int2*>(xb.qs + half * 16);
                const int2* xp1 = reinterpret_cast<const int2*>(xb.qs + 32 + half * 16);
                const int2 xa = xp0[0], xb0 = xp0[1];
                const int2 xc = xp1[0], xd0 = xp1[1];
                int isum = dp4a_i8(static_cast<int>(w0.x), xa.x, 0);
                isum = dp4a_i8(static_cast<int>(w0.y), xa.y, isum);
                isum = dp4a_i8(static_cast<int>(w0.z), xb0.x, isum);
                isum = dp4a_i8(static_cast<int>(w0.w), xb0.y, isum);
                isum = dp4a_i8(static_cast<int>(w1.x), xc.x, isum);
                isum = dp4a_i8(static_cast<int>(w1.y), xc.y, isum);
                isum = dp4a_i8(static_cast<int>(w1.z), xd0.x, isum);
                isum = dp4a_i8(static_cast<int>(w1.w), xd0.y, isum);
                acc[t] = fmaf(eff * xb.d, static_cast<float>(isum), acc[t]);
            }
        }
    }

    if constexpr (WPR_K == 1) {
        if (tm < m_tiles) {
            const int row = tm * 16 + r;
#pragma unroll
            for (int t = 0; t < NT_TILE; ++t) {
                if (NT_TILE > 1 && t >= nt) break;
                const float s = acc[t] + __shfl_xor_sync(kFullMask, acc[t], 16);
                if (half == 0) out[static_cast<size_t>(t0 + t) * out_stride + row] = s;
            }
        }
    } else {
        __shared__ float part_sum[4][16][NT_TILE];
#pragma unroll
        for (int t = 0; t < NT_TILE; ++t) {
            if (NT_TILE > 1 && t >= nt) break;
            const float s = acc[t] + __shfl_xor_sync(kFullMask, acc[t], 16);
            if (half == 0) part_sum[warp][r][t] = s;
        }
        __syncthreads();
        if (warp == 0 && half == 0 && tm < m_tiles) {
            const int row = tm * 16 + r;
#pragma unroll
            for (int t = 0; t < NT_TILE; ++t) {
                if (NT_TILE > 1 && t >= nt) break;
                const float v = ((part_sum[0][r][t] + part_sum[1][r][t]) + part_sum[2][r][t]) + part_sum[3][r][t];
                out[static_cast<size_t>(t0 + t) * out_stride + row] = v;
            }
        }
    }
}

// Sparse row-indexed S8_K_T16 Q8_1 v_dot4 GEMV (for adaptive draft vocab & sparse head rows).
template <int NT_TILE, bool NT_LOAD>
__global__ void __launch_bounds__(128)
k_gemv_s8t16_q8_idx_engine(const uint8_t* __restrict__ W, const int32_t* __restrict__ row_ids,
                           int rows, int total_rows, int K, const Q8Block64* __restrict__ xq, int N,
                           float* __restrict__ out, int out_stride) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = static_cast<int>(blockIdx.x) * 4 + warp;
    const int t0 = static_cast<int>(blockIdx.y) * NT_TILE;
    const int nt = min(NT_TILE, N - t0);
    if (row >= rows || nt <= 0) return;

    const int src_row = row_ids[row];
    const int tm = src_row >> 4;
    const int r = src_row & 15;
    const int nsb = K >> 8;
    const int kt = K >> 6;
    const int g = lane >> 3;        // 0..3 k-tile within 256-block
    const int s = (lane >> 1) & 3;  // 0..3 16x16 sub-tile
    const int h8 = lane & 1;        // 0..1 8-byte half within sub-tile row

    const uint16_t* scales = reinterpret_cast<const uint16_t*>(W);
    const uint8_t* weights = W + s8k_t16_weights_offset(total_rows, K);

    float acc[NT_TILE];
#pragma unroll
    for (int t = 0; t < NT_TILE; ++t) acc[t] = 0.0f;

#pragma unroll 1
    for (int sb = 0; sb < nsb; ++sb) {
        const int tk = sb * 4 + g;
        const size_t tidx = static_cast<size_t>(tm) * kt + tk;
        const float eff = __half2float(__ushort_as_half(
            ld_u16_a2<NT_LOAD>(reinterpret_cast<const uint8_t*>(scales + tidx * 16 + r))));
        const uint2 w01 = ld_u2<NT_LOAD>(reinterpret_cast<const uint2*>(
            weights + tidx * 1024 + static_cast<size_t>(s) * 256 + r * 16 + h8 * 8));
        const int qs_off = s * 16 + h8 * 8;
#pragma unroll
        for (int t = 0; t < NT_TILE; ++t) {
            if (NT_TILE > 1 && t >= nt) break;
            const Q8Block64& xb = xq[static_cast<size_t>(t0 + t) * kt + tk];
            const int2 x01 = *reinterpret_cast<const int2*>(xb.qs + qs_off);
            int isum = dp4a_i8(static_cast<int>(w01.x), x01.x, 0);
            isum = dp4a_i8(static_cast<int>(w01.y), x01.y, isum);
            acc[t] = fmaf(eff * xb.d, static_cast<float>(isum), acc[t]);
        }
    }

#pragma unroll
    for (int t = 0; t < NT_TILE; ++t) {
        if (NT_TILE > 1 && t >= nt) break;
        const float v = warp_sum_dpp(acc[t]);
        if (lane == 0) out[static_cast<size_t>(t0 + t) * out_stride + row] = v;
    }
}

// 1-slice INT8 (x1, xs) v_dot4 GEMV for S8_K_T16 dense crossover & non-pow2 WMMA tails.
template <int NT_TILE, bool NT_LOAD>
__global__ void __launch_bounds__(128)
k_gemv_s8t16_i8_engine(const uint8_t* __restrict__ W, int rows, int K,
                       const int8_t* __restrict__ x1, const float* __restrict__ xs, int N,
                       float* __restrict__ out, int out_stride) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = lane & 15;
    const int half = lane >> 4;
    const int m_tiles = rows >> 4;
    const int tm = static_cast<int>(blockIdx.x) * 4 + warp;
    const int t0 = static_cast<int>(blockIdx.y) * NT_TILE;
    const int nt = min(NT_TILE, N - t0);
    if (tm >= m_tiles || nt <= 0) return;

    const int kt = K >> 6;
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(W);
    const uint8_t* weights = W + s8k_t16_weights_offset(rows, K);

    float acc[NT_TILE];
#pragma unroll
    for (int t = 0; t < NT_TILE; ++t) acc[t] = 0.0f;

#pragma unroll 1
    for (int tk = 0; tk < kt; ++tk) {
        const size_t tidx = static_cast<size_t>(tm) * kt + tk;
        const float eff = __half2float(__ushort_as_half(
            ld_u16_a2<NT_LOAD>(reinterpret_cast<const uint8_t*>(scales + tidx * 16 + r))));
        const uint8_t* tile = weights + tidx * 1024;
        const uint4 w0 = ld_u4<NT_LOAD>(reinterpret_cast<const uint4*>(tile + static_cast<size_t>(half) * 256 + r * 16));
        const uint4 w1 = ld_u4<NT_LOAD>(reinterpret_cast<const uint4*>(tile + static_cast<size_t>(2 + half) * 256 + r * 16));
        const size_t xoff0 = static_cast<size_t>(tk) * 64 + static_cast<size_t>(half) * 16;
        const size_t xoff1 = xoff0 + 32;
#pragma unroll
        for (int t = 0; t < NT_TILE; ++t) {
            if (NT_TILE > 1 && t >= nt) break;
            const size_t tki = static_cast<size_t>(t0 + t);
            const uint4 xv0 = *reinterpret_cast<const uint4*>(x1 + tki * K + xoff0);
            const uint4 xv1 = *reinterpret_cast<const uint4*>(x1 + tki * K + xoff1);
            const float isq = xs[tki * kt + tk];
            int isum = dp4a_i8(static_cast<int>(w0.x), static_cast<int>(xv0.x), 0);
            isum = dp4a_i8(static_cast<int>(w0.y), static_cast<int>(xv0.y), isum);
            isum = dp4a_i8(static_cast<int>(w0.z), static_cast<int>(xv0.z), isum);
            isum = dp4a_i8(static_cast<int>(w0.w), static_cast<int>(xv0.w), isum);
            isum = dp4a_i8(static_cast<int>(w1.x), static_cast<int>(xv1.x), isum);
            isum = dp4a_i8(static_cast<int>(w1.y), static_cast<int>(xv1.y), isum);
            isum = dp4a_i8(static_cast<int>(w1.z), static_cast<int>(xv1.z), isum);
            isum = dp4a_i8(static_cast<int>(w1.w), static_cast<int>(xv1.w), isum);
            acc[t] = fmaf(eff * isq, static_cast<float>(isum), acc[t]);
        }
    }

    const int row = tm * 16 + r;
#pragma unroll
    for (int t = 0; t < NT_TILE; ++t) {
        if (NT_TILE > 1 && t >= nt) break;
        const float s = acc[t] + __shfl_xor_sync(kFullMask, acc[t], 16);
        if (half == 0) out[static_cast<size_t>(t0 + t) * out_stride + row] = s;
    }
}

// Exact FP32-activation S8_K_T16 GEMV (reference / fallback / non-Q8 path).
template <int NT_TILE, bool NT_LOAD>
__global__ void __launch_bounds__(128)
k_gemv_s8t16_f32_engine(const uint8_t* __restrict__ W, int rows, int total_rows, int K,
                        const float* __restrict__ x, int N,
                        float* __restrict__ out, int out_stride) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = lane & 15;
    const int half = lane >> 4;
    const int m_tiles = rows >> 4;
    const int tm = static_cast<int>(blockIdx.x) * 4 + warp;
    const int t0 = static_cast<int>(blockIdx.y) * NT_TILE;
    const int nt = min(NT_TILE, N - t0);
    if (tm >= m_tiles || nt <= 0) return;

    const int kt = K >> 6;
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(W);
    const uint8_t* weights = W + s8k_t16_weights_offset(total_rows, K);

    float acc[NT_TILE];
#pragma unroll
    for (int t = 0; t < NT_TILE; ++t) acc[t] = 0.0f;

    auto dot16 = [](const uint4& w, const float* xp) -> float {
        float s = 0.0f;
#pragma unroll 1
        for (int j = 0; j < 4; ++j) {
            const float4 xv = *reinterpret_cast<const float4*>(xp + j * 4);
            const uint32_t u = (j == 0) ? w.x : ((j == 1) ? w.y : ((j == 2) ? w.z : w.w));
            s = fmaf(static_cast<float>(static_cast<int8_t>(u & 0xFFu)), xv.x, s);
            s = fmaf(static_cast<float>(static_cast<int8_t>((u >> 8) & 0xFFu)), xv.y, s);
            s = fmaf(static_cast<float>(static_cast<int8_t>((u >> 16) & 0xFFu)), xv.z, s);
            s = fmaf(static_cast<float>(static_cast<int8_t>((u >> 24) & 0xFFu)), xv.w, s);
        }
        return s;
    };

#pragma unroll 1
    for (int tk = 0; tk < kt; ++tk) {
        const size_t tidx = static_cast<size_t>(tm) * kt + tk;
        const float eff = __half2float(__ushort_as_half(
            ld_u16_a2<NT_LOAD>(reinterpret_cast<const uint8_t*>(scales + tidx * 16 + r))));
        const uint8_t* tile = weights + tidx * 1024;
        const uint4 w0 = ld_u4<NT_LOAD>(reinterpret_cast<const uint4*>(tile + static_cast<size_t>(half) * 256 + r * 16));
        const uint4 w1 = ld_u4<NT_LOAD>(reinterpret_cast<const uint4*>(tile + static_cast<size_t>(2 + half) * 256 + r * 16));
        const size_t xoff0 = static_cast<size_t>(tk) * 64 + static_cast<size_t>(half) * 16;
#pragma unroll
        for (int t = 0; t < NT_TILE; ++t) {
            if (NT_TILE > 1 && t >= nt) break;
            const float* xp = x + static_cast<size_t>(t0 + t) * K + xoff0;
            acc[t] = fmaf(eff, dot16(w0, xp) + dot16(w1, xp + 32), acc[t]);
        }
    }

    const int row = tm * 16 + r;
#pragma unroll
    for (int t = 0; t < NT_TILE; ++t) {
        if (NT_TILE > 1 && t >= nt) break;
        const float s = acc[t] + __shfl_xor_sync(kFullMask, acc[t], 16);
        if (half == 0) out[static_cast<size_t>(t0 + t) * out_stride + row] = s;
    }
}

// Sparse row-indexed FP32-activation S8_K_T16 GEMV (exact fallback when Q8 buffer unavailable or N > 16).
template <int NT_TILE, bool NT_LOAD>
__global__ void __launch_bounds__(128)
k_gemv_s8t16_f32_idx_engine(const uint8_t* __restrict__ W, const int32_t* __restrict__ row_ids,
                            int rows, int total_rows, int K, const float* __restrict__ x, int N,
                            float* __restrict__ out, int out_stride) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = static_cast<int>(blockIdx.x) * 4 + warp;
    const int t0 = static_cast<int>(blockIdx.y) * NT_TILE;
    const int nt = min(NT_TILE, N - t0);
    if (row >= rows || nt <= 0) return;

    const int src_row = row_ids[row];
    if (src_row < 0 || src_row >= total_rows) {
        if (lane == 0) {
            for (int t = 0; t < nt; ++t) out[static_cast<size_t>(t0 + t) * out_stride + row] = 0.0f;
        }
        return;
    }
    const int tm = src_row >> 4;
    const int r = src_row & 15;
    const int nsb = K >> 8;
    const int kt = K >> 6;
    const int g = lane >> 3;        // 0..3 k-tile within 256-block
    const int s = (lane >> 1) & 3;  // 0..3 16x16 sub-tile
    const int h8 = lane & 1;        // 0..1 8-byte half within sub-tile row

    const uint16_t* scales = reinterpret_cast<const uint16_t*>(W);
    const uint8_t* weights = W + s8k_t16_weights_offset(total_rows, K);

    float acc[NT_TILE];
#pragma unroll
    for (int t = 0; t < NT_TILE; ++t) acc[t] = 0.0f;

#pragma unroll 1
    for (int sb = 0; sb < nsb; ++sb) {
        const int tk = sb * 4 + g;
        const size_t tidx = static_cast<size_t>(tm) * kt + tk;
        const float eff = __half2float(__ushort_as_half(
            ld_u16_a2<NT_LOAD>(reinterpret_cast<const uint8_t*>(scales + tidx * 16 + r))));
        const uint2 w01 = ld_u2<NT_LOAD>(reinterpret_cast<const uint2*>(
            weights + tidx * 1024 + static_cast<size_t>(s) * 256 + r * 16 + h8 * 8));
        const size_t xoff = static_cast<size_t>(tk) * 64 + static_cast<size_t>(s) * 16 + static_cast<size_t>(h8) * 8;
#pragma unroll
        for (int t = 0; t < NT_TILE; ++t) {
            if (NT_TILE > 1 && t >= nt) break;
            const float* xp = x + static_cast<size_t>(t0 + t) * K + xoff;
            const float4 xa = *reinterpret_cast<const float4*>(xp);
            const float4 xb = *reinterpret_cast<const float4*>(xp + 4);
            float ds = 0.0f;
            ds = fmaf(static_cast<float>(static_cast<int8_t>(w01.x & 0xFFu)), xa.x, ds);
            ds = fmaf(static_cast<float>(static_cast<int8_t>((w01.x >> 8) & 0xFFu)), xa.y, ds);
            ds = fmaf(static_cast<float>(static_cast<int8_t>((w01.x >> 16) & 0xFFu)), xa.z, ds);
            ds = fmaf(static_cast<float>(static_cast<int8_t>((w01.x >> 24) & 0xFFu)), xa.w, ds);
            ds = fmaf(static_cast<float>(static_cast<int8_t>(w01.y & 0xFFu)), xb.x, ds);
            ds = fmaf(static_cast<float>(static_cast<int8_t>((w01.y >> 8) & 0xFFu)), xb.y, ds);
            ds = fmaf(static_cast<float>(static_cast<int8_t>((w01.y >> 16) & 0xFFu)), xb.z, ds);
            ds = fmaf(static_cast<float>(static_cast<int8_t>((w01.y >> 24) & 0xFFu)), xb.w, ds);
            acc[t] = fmaf(eff, ds, acc[t]);
        }
    }

#pragma unroll
    for (int t = 0; t < NT_TILE; ++t) {
        if (NT_TILE > 1 && t >= nt) break;
        const float v = warp_sum_dpp(acc[t]);
        if (lane == 0) out[static_cast<size_t>(t0 + t) * out_stride + row] = v;
    }
}

// Fused Gate+Up SwiGLU S8_K_T16 Q8_1 v_dot4 GEMV (shared expert).
template <int NT_TILE, bool NT_LOAD>
__global__ void __launch_bounds__(128)
k_gemv2_swiglu_s8t16_q8_engine(const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu,
                               int rows, int K, const Q8Block64* __restrict__ xq, int N,
                               float* __restrict__ out, int out_stride) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = lane & 15;
    const int half = lane >> 4;
    const int m_tiles = rows >> 4;
    const int tm = static_cast<int>(blockIdx.x) * 4 + warp;
    const int t0 = static_cast<int>(blockIdx.y) * NT_TILE;
    const int nt = min(NT_TILE, N - t0);
    if (tm >= m_tiles || nt <= 0) return;

    const int kt = K >> 6;
    const size_t woff = s8k_t16_weights_offset(rows, K);
    const uint16_t* sc_g = reinterpret_cast<const uint16_t*>(Wg);
    const uint16_t* sc_u = reinterpret_cast<const uint16_t*>(Wu);
    const uint8_t* wt_g = Wg + woff;
    const uint8_t* wt_u = Wu + woff;

    float ag[NT_TILE], au[NT_TILE];
#pragma unroll
    for (int t = 0; t < NT_TILE; ++t) { ag[t] = 0.0f; au[t] = 0.0f; }

#pragma unroll 1
    for (int tk = 0; tk < kt; ++tk) {
        const size_t tidx = static_cast<size_t>(tm) * kt + tk;
        const float eg = __half2float(__ushort_as_half(ld_u16_a2<NT_LOAD>(reinterpret_cast<const uint8_t*>(sc_g + tidx * 16 + r))));
        const float eu = __half2float(__ushort_as_half(ld_u16_a2<NT_LOAD>(reinterpret_cast<const uint8_t*>(sc_u + tidx * 16 + r))));
        const uint8_t* tg = wt_g + tidx * 1024;
        const uint8_t* tu = wt_u + tidx * 1024;
        const uint4 wg0 = ld_u4<NT_LOAD>(reinterpret_cast<const uint4*>(tg + static_cast<size_t>(half) * 256 + r * 16));
        const uint4 wg1 = ld_u4<NT_LOAD>(reinterpret_cast<const uint4*>(tg + static_cast<size_t>(2 + half) * 256 + r * 16));
        const uint4 wu0 = ld_u4<NT_LOAD>(reinterpret_cast<const uint4*>(tu + static_cast<size_t>(half) * 256 + r * 16));
        const uint4 wu1 = ld_u4<NT_LOAD>(reinterpret_cast<const uint4*>(tu + static_cast<size_t>(2 + half) * 256 + r * 16));
#pragma unroll
        for (int t = 0; t < NT_TILE; ++t) {
            if (NT_TILE > 1 && t >= nt) break;
            const Q8Block64& xb = xq[static_cast<size_t>(t0 + t) * kt + tk];
            const int2* xp0 = reinterpret_cast<const int2*>(xb.qs + half * 16);
            const int2* xp1 = reinterpret_cast<const int2*>(xb.qs + 32 + half * 16);
            const int2 xa = xp0[0], xb0 = xp0[1];
            const int2 xc = xp1[0], xd0 = xp1[1];
            const float xd = xb.d;
            int ig = dp4a_i8(static_cast<int>(wg0.x), xa.x, 0);
            ig = dp4a_i8(static_cast<int>(wg0.y), xa.y, ig);
            ig = dp4a_i8(static_cast<int>(wg0.z), xb0.x, ig);
            ig = dp4a_i8(static_cast<int>(wg0.w), xb0.y, ig);
            ig = dp4a_i8(static_cast<int>(wg1.x), xc.x, ig);
            ig = dp4a_i8(static_cast<int>(wg1.y), xc.y, ig);
            ig = dp4a_i8(static_cast<int>(wg1.z), xd0.x, ig);
            ig = dp4a_i8(static_cast<int>(wg1.w), xd0.y, ig);
            int iu = dp4a_i8(static_cast<int>(wu0.x), xa.x, 0);
            iu = dp4a_i8(static_cast<int>(wu0.y), xa.y, iu);
            iu = dp4a_i8(static_cast<int>(wu0.z), xb0.x, iu);
            iu = dp4a_i8(static_cast<int>(wu0.w), xb0.y, iu);
            iu = dp4a_i8(static_cast<int>(wu1.x), xc.x, iu);
            iu = dp4a_i8(static_cast<int>(wu1.y), xc.y, iu);
            iu = dp4a_i8(static_cast<int>(wu1.z), xd0.x, iu);
            iu = dp4a_i8(static_cast<int>(wu1.w), xd0.y, iu);
            ag[t] = fmaf(eg * xd, static_cast<float>(ig), ag[t]);
            au[t] = fmaf(eu * xd, static_cast<float>(iu), au[t]);
        }
    }

    const int row = tm * 16 + r;
#pragma unroll
    for (int t = 0; t < NT_TILE; ++t) {
        if (NT_TILE > 1 && t >= nt) break;
        const float sg = ag[t] + __shfl_xor_sync(kFullMask, ag[t], 16);
        const float su = au[t] + __shfl_xor_sync(kFullMask, au[t], 16);
        if (half == 0) out[static_cast<size_t>(t0 + t) * out_stride + row] = pm_silu_fast(sg) * su;
    }
}

#endif  // __CUDACC__ || __HIPCC__

}  // namespace strata::kernels::pm
