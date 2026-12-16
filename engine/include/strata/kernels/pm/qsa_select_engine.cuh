// engine/include/strata/kernels/pm/qsa_select_engine.cuh
// Unified QSA block-scoring and block-level radix-selection building blocks.
// Replaces 9 copy-pasted 8-bit radix-select loops and 7 ReLU-dot indexer scorers across qsa_select.cu.
#pragma once

#include "arch_gfx1103.cuh"
#include <cstdint>

namespace strata::kernels::pm {

#if defined(__CUDACC__) || defined(__HIPCC__)

// Order-preserving float32 -> uint32 radix key (NaN -> 0)
__device__ __forceinline__ uint32_t qsa_order_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__device__ __forceinline__ float qsa_float_from_order_key(uint32_t ok) {
    const uint32_t bits = (ok & 0x80000000u) ? (ok & 0x7FFFFFFFu) : (~ok);
    return __uint_as_float(bits);
}

// Single-source 4-head ReLU indexer dot product over 128 dims (32 lanes x float4).
// Uses 6-shuffle reduce-scatter: bit-identical head-order ReLU sum to 4x full-warp reductions with 2.7x fewer shuffles!
__device__ __forceinline__ float index_dot4_head_rs(const float4& k4, const float4 qh[4], int lane) {
    float d0 = k4.x * qh[0].x + k4.y * qh[0].y + k4.z * qh[0].z + k4.w * qh[0].w;
    float d1 = k4.x * qh[1].x + k4.y * qh[1].y + k4.z * qh[1].z + k4.w * qh[1].w;
    float d2 = k4.x * qh[2].x + k4.y * qh[2].y + k4.z * qh[2].z + k4.w * qh[2].w;
    float d3 = k4.x * qh[3].x + k4.y * qh[3].y + k4.z * qh[3].z + k4.w * qh[3].w;
    const bool hi16 = (lane & 16) != 0;
    const bool hi8 = (lane & 8) != 0;
    const float r2_0 = (hi16 ? d2 : d0) + __shfl_xor_sync(kFullMask, hi16 ? d0 : d2, 16);
    const float r2_1 = (hi16 ? d3 : d1) + __shfl_xor_sync(kFullMask, hi16 ? d1 : d3, 16);
    float r = (hi8 ? r2_1 : r2_0) + __shfl_xor_sync(kFullMask, hi8 ? r2_0 : r2_1, 8);
    r += __shfl_xor_sync(kFullMask, r, 4);
    r += __shfl_xor_sync(kFullMask, r, 2);
    r += __shfl_xor_sync(kFullMask, r, 1);
    const float s0 = __shfl_sync(kFullMask, r, 0);
    const float s1 = __shfl_sync(kFullMask, r, 8);
    const float s2 = __shfl_sync(kFullMask, r, 16);
    const float s3 = __shfl_sync(kFullMask, r, 24);
    float score = 0.0f;
    if (s0 > 0.0f) score += s0;
    if (s1 > 0.0f) score += s1;
    if (s2 > 0.0f) score += s2;
    if (s3 > 0.0f) score += s3;
    return score;
}

// Straightforward 4-head ReLU dot product when q is loaded from LDS/global on demand (exact head-by-head order)
__device__ __forceinline__ float index_dot4_head_ptr(const float4& k4, const float* q_lane_base, int idx_dim) {
    float score = 0.0f;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        const float4 q4 = *reinterpret_cast<const float4*>(q_lane_base + h * idx_dim);
        float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
        d = warp_sum_f32(d);
        if (d > 0.0f) score += d;
    }
    return score;
}

// Reusable exclusive prefix scan across a CTA of THREADS (256 or 512)
template <int THREADS>
__device__ __forceinline__ int block_excl_scan(int val, int* s_warp) {
    static_assert(THREADS == 256 || THREADS == 512 || THREADS == 1024, "block_excl_scan supports 256/512/1024");
    constexpr int kWarps = THREADS / 32;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    int x = val;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int y = __shfl_up_sync(kFullMask, x, off);
        if (lane >= off) x += y;
    }
    if (lane == 31) s_warp[warp] = x;
    __syncthreads();
    if (warp == 0) {
        int w = lane < kWarps ? s_warp[lane] : 0;
#pragma unroll
        for (int off = 1; off < kWarps; off <<= 1) {
            const int y = __shfl_up_sync(kFullMask, w, off);
            if (lane >= off) w += y;
        }
        if (lane < kWarps) s_warp[lane] = w;
    }
    __syncthreads();
    const int base = warp > 0 ? s_warp[warp - 1] : 0;
    __syncthreads();
    return base + x - val;
}

// Parallel 256-thread descending scan over a 256-bin histogram to find highest digit d where cum + hist[d] >= target.
// Replaces serial thread-0 256-step loops; requires t in [0, THREADS) and s_wscan[8] scratch.
__device__ __forceinline__ void radix_find_digit_256(const int* hist, int above, int target, int* s_wscan,
                                                     int* s_digit, int* s_above) {
    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    int v = 0, x = 0;
    if (t < 256) {
        v = hist[255 - t];
        x = v;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(kFullMask, x, o);
            if (lane >= o) x += y;
        }
        if (lane == 31) s_wscan[warp] = x;
    }
    __syncthreads();
    if (t < 256) {
        int inc = x;
#pragma unroll
        for (int w2 = 0; w2 < 8; ++w2) {
            if (w2 < warp) inc += s_wscan[w2];
        }
        const int before = above + inc - v;
        if (before < target && (above + inc >= target || t == 255)) {
            *s_digit = 255 - t;
            *s_above = before;
        }
    }
    __syncthreads();
}

// Reusable 4-pass 8-bit radix threshold finder (single shared 256-bin histogram, 256+ threads).
// Calls `accum_hist(shift, prefix, hi_mask, s_hist)` on each pass.
template <typename AccumFn>
__device__ __forceinline__ void radix_select_4pass_256(int target, uint32_t* s_hist, int* s_digit, int* s_above,
                                                       uint32_t& thr_out, int& eq_budget_out, AccumFn&& accum_hist) {
    const int t = threadIdx.x;
    uint32_t prefix = 0u;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (t < 256) s_hist[t] = 0u;
        __syncthreads();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xFFFFFFFFu << (shift + 8));
        accum_hist(shift, prefix, hi_mask, s_hist);
        __syncthreads();
        if (t == 0) {
            int cum = above, d = 255;
            for (; d > 0; --d) {
                if (cum + static_cast<int>(s_hist[d]) >= target) break;
                cum += static_cast<int>(s_hist[d]);
            }
            *s_digit = d;
            *s_above = cum;
        }
        __syncthreads();
        prefix |= static_cast<uint32_t>(*s_digit) << shift;
        above = *s_above;
        __syncthreads();
    }
    thr_out = prefix;
    eq_budget_out = target - above;
}

#endif  // __CUDACC__ || __HIPCC__

}  // namespace strata::kernels::pm
