// src/q4lite/q4_router.cu - single-token router in ONE launch: logits = gate . x (fp32 [E, D]), the shared-expert gate dot sigmoid input, then softmax + top-k + renormalise by the
// last block to finish (ticket counter, self-resetting: graph safe).  Replaces gemv_f32 + route_topk + gemv_f32 (3 launches, ~15 us) of the MoE layer.
// Also: gemv_f32_pair, two fp32 matrices of the same shape over the same x in one launch (the GDN a / b projections).
#include "q4_router.hpp"
#include "q4_halo.hpp"

#include <cstdint>
#include <cstdlib>

#if defined(STRATA_USE_HIP)
__device__ __forceinline__ float __ldcg(const float* p) { return __builtin_nontemporal_load(p); }   // HIP has no __ldcg: a cache-global load
#endif

namespace strata::q4lite::gpu {

namespace {

__device__ __forceinline__ float warp_sum(float v) {
#if defined(__GFX11__) || defined(__GFX12__)
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xf, 0xf, true));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xf, 0xf, true));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x104, 0xf, 0xf, true));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x108, 0xf, 0xf, true));
    v += __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(v), __float_as_int(v), 0x76543210u, 0xfedcba98u, false, false));
    return __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(v)));
#else
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
#endif
}

// dot of an fp32 row (D % 128 == 0) with x: lane l reads float4 chunks l, l + 32, ...
__device__ __forceinline__ float row_dot_f32(const float* __restrict__ w, const float* __restrict__ x, int D, int lane, bool fast) {
    float acc = 0.0f;
    if (fast && D == 2048) {   // STRATA_Q4_D_ROUTER (default on, =0 off): all 16 weight and 16 activation float4 loads in flight before the first use; the same arithmetic in the same order
        float4 a[16], b[16];
#pragma unroll
        for (int k = 0; k < 16; ++k) { a[k] = reinterpret_cast<const float4*>(w)[lane + 32 * k]; b[k] = reinterpret_cast<const float4*>(x)[lane + 32 * k]; }
#pragma unroll
        for (int k = 0; k < 16; ++k) acc += a[k].x * b[k].x + a[k].y * b[k].y + a[k].z * b[k].z + a[k].w * b[k].w;
        return warp_sum(acc);
    }
    for (int i = lane; i < D / 4; i += 32) {
        const float4 a = reinterpret_cast<const float4*>(w)[i], b = reinterpret_cast<const float4*>(x)[i];
        acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    return warp_sum(acc);
}

// grid E / 8 + 1 blocks of 256 threads (8 warps): warp (b, w) computes row b * 8 + w; the extra last block computes the shared-expert gate dot in its warp 0.
__global__ void __launch_bounds__(256) k_router(const float* __restrict__ gate, const float* __restrict__ x, const float* __restrict__ sgw, int E, int D, int top_k, int norm_topk,
                                                float* __restrict__ logits, float* __restrict__ sg, int* __restrict__ out_idx, float* __restrict__ out_w, unsigned int* __restrict__ ctr, bool fast) {
    __shared__ int is_last;
    const int tok = blockIdx.y;
    x += static_cast<size_t>(tok) * D;
    logits += static_cast<size_t>(tok) * E;
    sg += tok;
    out_idx += tok * top_k;
    out_w += tok * top_k;
    ctr += tok;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (blockIdx.x < E / 8) {
        const int row = blockIdx.x * 8 + warp;
        const float v = row_dot_f32(gate + static_cast<size_t>(row) * D, x, D, lane, fast);
        if (lane == 0) logits[row] = v;
    } else if (warp == 0) {
        const float v = row_dot_f32(sgw, x, D, lane, fast);
        if (lane == 0) *sg = v;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        is_last = (atomicAdd(ctr, 1u) == gridDim.x - 1) ? 1 : 0;
    }
    __syncthreads();
    if (!is_last) return;
    __threadfence();
    if (warp != 0) return;
    // softmax over E (E <= 256 -> 8 per lane), then top-k with the lowest index winning ties
    float p[8];
    float m = -INFINITY;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        p[i] = (i * 32 + lane < E) ? __ldcg(logits + i * 32 + lane) : -INFINITY;
        m = fmaxf(m, p[i]);
    }
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
    float ssum = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) { p[i] = (i * 32 + lane < E) ? expf(p[i] - m) : 0.0f; ssum += p[i]; }
    ssum = warp_sum(ssum);
#pragma unroll
    for (int i = 0; i < 8; ++i) p[i] = p[i] / ssum;
    float chosen[16];
    int cidx[16];
    float csum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        float bv = -1.0f;
        int bi = 0x7fffffff;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int e = i * 32 + lane;
            if (e < E && p[i] > bv) { bv = p[i]; bi = e; }
        }
        float mv = bv;
        int mi = bi;
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, mv, off);
            const int oi = __shfl_xor_sync(0xFFFFFFFFu, mi, off);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        chosen[k] = mv;
        cidx[k] = mi;
        csum += mv;
        if ((mi & 31) == lane) p[mi >> 5] = -1.0f;
    }
    if (lane == 0) {
        for (int k = 0; k < top_k; ++k) {
            out_idx[k] = cidx[k];
            out_w[k] = norm_topk ? chosen[k] / csum : chosen[k];
        }
        *ctr = 0;
    }
}

// dot of an fp32 row (D % 128 == 0) with up to NT token rows of x: reads each weight float4 ONCE across NT tokens
template <int NT>
__device__ __forceinline__ void row_dot_f32_nt(const float* __restrict__ w, const float* __restrict__ x, int D, int nv, int lane, bool fast, float (&acc)[NT]) {
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    if constexpr (NT == 1) {
        acc[0] = row_dot_f32(w, x, D, lane, fast);
        return;
    }
    const int n4 = D >> 2;
    for (int i = lane; i < n4; i += 32) {
        const float4 a = reinterpret_cast<const float4*>(w)[i];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t < nv) {
                const float4 b = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * D)[i];
                acc[t] += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t)
        if (t < nv) acc[t] = warp_sum(acc[t]);
}

// Multi-token FP32 router: tiles up to NT (1..4) tokens per blockIdx.y so gate [E, D] FP32 is read once per tile (2x less BW at B=2!).
template <int NT>
__global__ void __launch_bounds__(256) k_router_nt(const float* __restrict__ gate, const float* __restrict__ x, const float* __restrict__ sgw, int E, int D, int top_k, int norm_topk, int N,
                                                   float* __restrict__ logits, float* __restrict__ sg, int* __restrict__ out_idx, float* __restrict__ out_w, unsigned int* __restrict__ ctr, bool fast) {
    __shared__ int is_last;
    const int tok0 = blockIdx.y * NT;
    const int nv = min(NT, N - tok0);
    if (nv <= 0) return;
    x += static_cast<size_t>(tok0) * D;
    logits += static_cast<size_t>(tok0) * E;
    sg += tok0;
    out_idx += tok0 * top_k;
    out_w += tok0 * top_k;
    ctr += blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (blockIdx.x < E / 8) {
        const int row = blockIdx.x * 8 + warp;
        float v[NT];
        row_dot_f32_nt<NT>(gate + static_cast<size_t>(row) * D, x, D, nv, lane, fast, v);
        if (lane == 0) {
#pragma unroll
            for (int t = 0; t < NT; ++t) if (t < nv) logits[static_cast<size_t>(t) * E + row] = v[t];
        }
    } else if (warp < nv) {
        const float v = row_dot_f32(sgw, x + static_cast<size_t>(warp) * D, D, lane, fast);
        if (lane == 0) sg[warp] = v;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        is_last = (atomicAdd(ctr, 1u) == gridDim.x - 1) ? 1 : 0;
    }
    __syncthreads();
    if (!is_last) return;
    __threadfence();
    if (warp < nv) {
        const float* lg_t = logits + static_cast<size_t>(warp) * E;
        int* idx_t = out_idx + warp * top_k;
        float* w_t = out_w + warp * top_k;
        float p[8];
        float m = -INFINITY;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            p[i] = (i * 32 + lane < E) ? __ldcg(lg_t + i * 32 + lane) : -INFINITY;
            m = fmaxf(m, p[i]);
        }
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
        float ssum = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) { p[i] = (i * 32 + lane < E) ? expf(p[i] - m) : 0.0f; ssum += p[i]; }
        ssum = warp_sum(ssum);
#pragma unroll
        for (int i = 0; i < 8; ++i) p[i] = p[i] / ssum;
        float chosen[16];
        int cidx[16];
        float csum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            float bv = -1.0f;
            int bi = 0x7fffffff;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int e = i * 32 + lane;
                if (e < E && p[i] > bv) { bv = p[i]; bi = e; }
            }
            float mv = bv;
            int mi = bi;
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, mv, off);
                const int oi = __shfl_xor_sync(0xFFFFFFFFu, mi, off);
                if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
            }
            chosen[k] = mv;
            cidx[k] = mi;
            csum += mv;
            if ((mi & 31) == lane) p[mi >> 5] = -1.0f;
        }
        if (lane == 0) {
            for (int k = 0; k < top_k; ++k) {
                idx_t[k] = cidx[k];
                w_t[k] = norm_topk ? chosen[k] / csum : chosen[k];
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) *ctr = 0;
}

// rows_each rows of A then rows_each rows of B (both [rows_each, D] fp32) against the same x; out_a / out_b [rows_each].  grid (2 * rows_each + 7) / 8, 256 threads.
__global__ void __launch_bounds__(256) k_gemv_pair(const float* __restrict__ A, const float* __restrict__ B, int rows_each, int D, const float* __restrict__ x, float* __restrict__ out_a, float* __restrict__ out_b, bool fast) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    if (r >= 2 * rows_each) return;
    const int tok = blockIdx.y;
    const bool isb = r >= rows_each;
    const int row = isb ? r - rows_each : r;
    const float v = row_dot_f32((isb ? B : A) + static_cast<size_t>(row) * D, x + static_cast<size_t>(tok) * D, D, lane, fast);
    if (lane == 0) (isb ? out_b : out_a)[static_cast<size_t>(tok) * rows_each + row] = v;
}

// dot of a BF16 row (D % 256 == 0) with up to NT token rows of x: lane l reads 128-bit uint4 chunks (8 BF16 weights) ONCE and dots across NT tokens.
// On gfx11/gfx12, streaming unroll-2 beats the 96-VGPR preload path (34 vs 60 VGPRs, +14% faster at N=1).
template <int NT>
__device__ __forceinline__ void row_dot_bf16_nt(const uint16_t* __restrict__ w, const float* __restrict__ x, int D, int nv, int lane, bool fast, float (&acc)[NT]) {
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
#if !defined(__GFX11__) && !defined(__GFX12__)
    if (fast && D == 2048 && NT == 1) {
        uint4 a[8];
        float4 b0[8], b1[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            a[k] = reinterpret_cast<const uint4*>(w)[lane + 32 * k];
            b0[k] = reinterpret_cast<const float4*>(x)[2 * (lane + 32 * k)];
            b1[k] = reinterpret_cast<const float4*>(x)[2 * (lane + 32 * k) + 1];
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t u[4] = {a[k].x, a[k].y, a[k].z, a[k].w};
            const float xs[8] = {b0[k].x, b0[k].y, b0[k].z, b0[k].w, b1[k].x, b1[k].y, b1[k].z, b1[k].w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[0] += __uint_as_float(u[j] << 16) * xs[2 * j] + __uint_as_float(u[j] & 0xFFFF0000u) * xs[2 * j + 1];
            }
        }
        acc[0] = warp_sum(acc[0]);
        return;
    }
#else
    (void)fast;
#endif
    const int n8 = D >> 3;
#pragma unroll 2
    for (int i = lane; i < n8; i += 32) {
        const uint4 w4 = reinterpret_cast<const uint4*>(w)[i];
        const uint32_t u[4] = {w4.x, w4.y, w4.z, w4.w};
        float wf[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            wf[2 * j] = __uint_as_float(u[j] << 16);
            wf[2 * j + 1] = __uint_as_float(u[j] & 0xFFFF0000u);
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t < nv) {
                const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * D) + 2 * i;
                const float4 x0 = xp[0], x1 = xp[1];
                const float xs[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[t] = fmaf(wf[j], xs[j], acc[t]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t)
        if (t < nv) acc[t] = warp_sum(acc[t]);
}

// Multi-token BF16 router: tiles up to NT (1..4) tokens per blockIdx.y so gate [E, D] BF16 is read once per tile.
template <int NT>
__global__ void __launch_bounds__(256) k_router_bf16(const uint16_t* __restrict__ gate, const float* __restrict__ x, const float* __restrict__ sgw, int E, int D, int top_k, int norm_topk, int N,
                                                     float* __restrict__ logits, float* __restrict__ sg, int* __restrict__ out_idx, float* __restrict__ out_w, unsigned int* __restrict__ ctr, bool fast) {
    __shared__ int is_last;
    const int tok0 = blockIdx.y * NT;
    const int nv = min(NT, N - tok0);
    if (nv <= 0) return;
    x += static_cast<size_t>(tok0) * D;
    logits += static_cast<size_t>(tok0) * E;
    sg += tok0;
    out_idx += tok0 * top_k;
    out_w += tok0 * top_k;
    ctr += blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (blockIdx.x < E / 8) {
        const int row = blockIdx.x * 8 + warp;
        float v[NT];
        row_dot_bf16_nt<NT>(gate + static_cast<size_t>(row) * D, x, D, nv, lane, fast, v);
        if (lane == 0) {
#pragma unroll
            for (int t = 0; t < NT; ++t) if (t < nv) logits[static_cast<size_t>(t) * E + row] = v[t];
        }
    } else if (warp < nv) {
        const float v = row_dot_f32(sgw, x + static_cast<size_t>(warp) * D, D, lane, fast);
        if (lane == 0) sg[warp] = v;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        is_last = (atomicAdd(ctr, 1u) == gridDim.x - 1) ? 1 : 0;
    }
    __syncthreads();
    if (!is_last) return;
    __threadfence();
    if (warp < nv) {
        const float* lg_t = logits + static_cast<size_t>(warp) * E;
        int* idx_t = out_idx + warp * top_k;
        float* w_t = out_w + warp * top_k;
        float p[8];
        float m = -INFINITY;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            p[i] = (i * 32 + lane < E) ? __ldcg(lg_t + i * 32 + lane) : -INFINITY;
            m = fmaxf(m, p[i]);
        }
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
        float ssum = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) { p[i] = (i * 32 + lane < E) ? expf(p[i] - m) : 0.0f; ssum += p[i]; }
        ssum = warp_sum(ssum);
#pragma unroll
        for (int i = 0; i < 8; ++i) p[i] = p[i] / ssum;
        float chosen[16];
        int cidx[16];
        float csum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            float bv = -1.0f;
            int bi = 0x7fffffff;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int e = i * 32 + lane;
                if (e < E && p[i] > bv) { bv = p[i]; bi = e; }
            }
            float mv = bv;
            int mi = bi;
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, mv, off);
                const int oi = __shfl_xor_sync(0xFFFFFFFFu, mi, off);
                if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
            }
            chosen[k] = mv;
            cidx[k] = mi;
            csum += mv;
            if ((mi & 31) == lane) p[mi >> 5] = -1.0f;
        }
        if (lane == 0) {
            for (int k = 0; k < top_k; ++k) {
                idx_t[k] = cidx[k];
                w_t[k] = norm_topk ? chosen[k] / csum : chosen[k];
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) *ctr = 0;
}

template <int NT>
__global__ void __launch_bounds__(256) k_gemv_bf16_pair(const uint16_t* __restrict__ A, const uint16_t* __restrict__ B, int rows_each, int D, int N,
                                                        const float* __restrict__ x, float* __restrict__ out_a, float* __restrict__ out_b, bool fast) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    if (r >= 2 * rows_each) return;
    const int tok0 = blockIdx.y * NT, nv = min(NT, N - tok0);
    if (nv <= 0) return;
    const bool isb = r >= rows_each;
    const int row = isb ? r - rows_each : r;
    float v[NT];
    row_dot_bf16_nt<NT>((isb ? B : A) + static_cast<size_t>(row) * D, x + static_cast<size_t>(tok0) * D, D, nv, lane, fast, v);
    if (lane == 0) {
        float* dst = (isb ? out_b : out_a) + static_cast<size_t>(tok0) * rows_each + row;
#pragma unroll
        for (int t = 0; t < NT; ++t) if (t < nv) dst[static_cast<size_t>(t) * rows_each] = v[t];
    }
}

template <int NT>
__global__ void __launch_bounds__(256) k_gemv_bf16(const uint16_t* __restrict__ W, int rows, int D, int N, const float* __restrict__ x, float* __restrict__ out, bool fast) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    if (row >= rows) return;
    const int tok0 = blockIdx.y * NT, nv = min(NT, N - tok0);
    if (nv <= 0) return;
    float v[NT];
    row_dot_bf16_nt<NT>(W + static_cast<size_t>(row) * D, x + static_cast<size_t>(tok0) * D, D, nv, lane, fast, v);
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < NT; ++t) if (t < nv) out[static_cast<size_t>(tok0 + t) * rows + row] = v[t];
    }
}

template <int NT>
__global__ void __launch_bounds__(256) k_gemv_f32_pair_nt(const float* __restrict__ A, const float* __restrict__ B, int rows_each, int D, int N,
                                                          const float* __restrict__ x, float* __restrict__ out_a, float* __restrict__ out_b, bool fast) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    if (r >= 2 * rows_each) return;
    const int tok0 = blockIdx.y * NT, nv = min(NT, N - tok0);
    if (nv <= 0) return;
    const bool isb = r >= rows_each;
    const int row = isb ? r - rows_each : r;
    float v[NT];
    row_dot_f32_nt<NT>((isb ? B : A) + static_cast<size_t>(row) * D, x + static_cast<size_t>(tok0) * D, D, nv, lane, fast, v);
    if (lane == 0) {
        float* dst = (isb ? out_b : out_a) + static_cast<size_t>(tok0) * rows_each + row;
#pragma unroll
        for (int t = 0; t < NT; ++t) if (t < nv) dst[static_cast<size_t>(t) * rows_each] = v[t];
    }
}

#if defined(STRATA_USE_HIP)
// 2-slice HI+LO native gfx11 BF16 WMMA GEMM for prefill gemv_bf16 (router) and gemv_bf16_pair (GDN a/b):
// Splits FP32 x = bf16_hi(x) + bf16_lo(x - bf16_hi(x)) -> full 8-bit FP32 exponent (zero overflow!) + ~16-bit mantissa (~2e-5 err),
// 9.4x faster than scalar k_gemv_bf16 at N=1024, 16 KiB bank-conflict-free LDS, 0 register spills!
typedef short bf16_wmma_frag_t __attribute__((ext_vector_type(16)));
typedef float bf16_wmma_acc_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ uint16_t rtr_f32_to_bf16_rn(float x) {
    uint32_t u = __float_as_uint(x);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}
__device__ __forceinline__ float rtr_bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}
__device__ __forceinline__ int rtr_wmma_row(int i, int lane) {
    return (i << 1) + (lane >> 4);
}

template <bool PAIR>
__global__ void __launch_bounds__(128) k_gemm_bf16_wmma_hilo(const uint16_t* __restrict__ A, const uint16_t* __restrict__ B,
                                                             int rows_a, int D, int N, const float* __restrict__ x,
                                                             float* __restrict__ out_a, float* __restrict__ out_b) {
#if defined(__GFX11__)
    __shared__ uint4 xh_sh[2][2][2][64];   // [buf][k2=0..1][half8=0..1][tok=0..63], 8 KiB
    __shared__ uint4 xl_sh[2][2][2][64];   // 8 KiB (total 16 KiB, zero bank conflicts!)

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    const int l16 = lane & 15;
    const int total_rows = PAIR ? (2 * rows_a) : rows_a;
    const int grow0 = (static_cast<int>(blockIdx.x) * 4 + warp) * 16;
    const int tok0 = static_cast<int>(blockIdx.y) * 64;
    const int nkt = D >> 5;
    const int lt = tid >> 1, lh = tid & 1;
    const int tk_clamped = min(tok0 + lt, N - 1);
    const float* x_base = x + static_cast<size_t>(tk_clamped) * D + lh * 16;

    auto load_x_tile = [&](int buf, int kt) {
        const float4* xp = reinterpret_cast<const float4*>(x_base + kt * 32);
        const float4 f0 = xp[0], f1 = xp[1], f2 = xp[2], f3 = xp[3];
        const float fv[16] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w, f2.x, f2.y, f2.z, f2.w, f3.x, f3.y, f3.z, f3.w};
        uint16_t h[16], lo[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            h[i] = rtr_f32_to_bf16_rn(fv[i]);
            lo[i] = rtr_f32_to_bf16_rn(fv[i] - rtr_bf16_to_f32(h[i]));
        }
        uint4 u0, u1, l0, l1;
        __builtin_memcpy(&u0, h, 16);
        __builtin_memcpy(&u1, h + 8, 16);
        __builtin_memcpy(&l0, lo, 16);
        __builtin_memcpy(&l1, lo + 8, 16);
        xh_sh[buf][lh][0][lt] = u0;
        xh_sh[buf][lh][1][lt] = u1;
        xl_sh[buf][lh][0][lt] = l0;
        xl_sh[buf][lh][1][lt] = l1;
    };

    load_x_tile(0, 0);
    __syncthreads();

    const bool isb = PAIR && (grow0 >= rows_a);
    const int row0 = isb ? (grow0 - rows_a) : grow0;
    const int lim = rows_a;
    const int wr = min(row0 + l16, lim - 1);
    const uint16_t* w_base = (isb ? B : A) + static_cast<size_t>(wr) * D;

    bf16_wmma_acc_t acc[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) acc[q] = bf16_wmma_acc_t{0, 0, 0, 0, 0, 0, 0, 0};

#pragma unroll 1
    for (int kt = 0; kt < nkt; ++kt) {
        const int cur = kt & 1, nxt = cur ^ 1;
        if (kt + 1 < nkt) load_x_tile(nxt, kt + 1);
        const uint4* wp = reinterpret_cast<const uint4*>(w_base + kt * 32);
        bf16_wmma_frag_t wa0, wa1;
        {
            uint4 p0[2] = {wp[0], wp[1]};
            uint4 p1[2] = {wp[2], wp[3]};
            __builtin_memcpy(&wa0, p0, 32);
            __builtin_memcpy(&wa1, p1, 32);
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int idx = q * 16 + l16;
            bf16_wmma_frag_t bh;
            uint4 ph[2] = {xh_sh[cur][0][0][idx], xh_sh[cur][0][1][idx]};
            __builtin_memcpy(&bh, ph, 32);
            acc[q] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(wa0, bh, acc[q]);
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int idx = q * 16 + l16;
            bf16_wmma_frag_t bl;
            uint4 pl[2] = {xl_sh[cur][0][0][idx], xl_sh[cur][0][1][idx]};
            __builtin_memcpy(&bl, pl, 32);
            acc[q] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(wa0, bl, acc[q]);
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int idx = q * 16 + l16;
            bf16_wmma_frag_t bh;
            uint4 ph[2] = {xh_sh[cur][1][0][idx], xh_sh[cur][1][1][idx]};
            __builtin_memcpy(&bh, ph, 32);
            acc[q] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(wa1, bh, acc[q]);
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int idx = q * 16 + l16;
            bf16_wmma_frag_t bl;
            uint4 pl[2] = {xl_sh[cur][1][0][idx], xl_sh[cur][1][1][idx]};
            __builtin_memcpy(&bl, pl, 32);
            acc[q] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(wa1, bl, acc[q]);
        }
        __syncthreads();
    }
    if (grow0 < total_rows) {
        float* dst = isb ? out_b : out_a;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int tk = tok0 + q * 16 + l16;
            if (tk < N) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int r = row0 + rtr_wmma_row(i, lane);
                    if (r < lim) dst[static_cast<size_t>(tk) * lim + r] = acc[q][i];
                }
            }
        }
    }
#else
    (void)A; (void)B; (void)rows_a; (void)D; (void)N; (void)x; (void)out_a; (void)out_b;
#endif
}

bool bf16_wmma_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_Q4_BF16_WMMA");
        if (e && e[0] == '0') return false;
        const char* ex = std::getenv("STRATA_EXACT");
        if (ex && ex[0] != '\0' && ex[0] != '0') return false;
        return halo_q4_is_gfx1103();
    }();
    return on;
}

// Single-launch fused prefill router: 2-slice BF16 WMMA (all E=256 experts) + exact FP32 sh_gate_w dot +
// in-LDS transpose + warp-register softmax & top-k. Reads x [N, D] ONCE instead of 5x, zero rlog DRAM traffic!
// Grid: (N+31)/32 blocks, Block: 256 threads (8 warps x 32 rows = 256 rows), 32 KiB LDS, <= 128 VGPRs -> 2 blocks/CU!
__global__ void __launch_bounds__(256)
k_router_prefill_bf16_wmma(const uint16_t* __restrict__ gate, const float* __restrict__ x,
                           const float* __restrict__ sgw, int D, int top_k, int norm_topk, int N,
                           float* __restrict__ sg_out, int* __restrict__ idx_out, float* __restrict__ w_out) {
#if defined(__GFX11__)
    __shared__ __align__(16) union {
        struct {
            uint4 xh[2][2][32][3];               // [buf][kh=0..1][tok=0..31][0..1 + pad], 6,144 B (0 bank conflict!)
            uint4 xl[2][2][32][3];               // 6,144 B
        } k;
        float slog[32][256];                     // 32,768 B (exact 32 KiB -> 2 blocks/CU)
    } smem;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    const int l16 = lane & 15, r0 = lane >> 4;
    const int tok0 = static_cast<int>(blockIdx.x) * 32;
    const int nkt = D >> 5;
    const int lt = tid >> 3;         // 0..31 (token within block)
    const int lc = tid & 7;          // 0..7  (4-float chunk within 32-col K-tile)
    const int tk_clamped = min(tok0 + lt, N - 1);
    const float* x_row = x + static_cast<size_t>(tk_clamped) * D + lc * 4;
    const float* sw_base = sgw + lc * 4;
    const int kh_st = lc >> 2, sub_st = lc & 3;

    float sg_acc = 0.0f;
    auto load_x_tile = [&](int buf, int kt) {
        const float4 xv = *reinterpret_cast<const float4*>(x_row + kt * 32);
        const float4 sw = *reinterpret_cast<const float4*>(sw_base + kt * 32);
        sg_acc = fmaf(xv.x, sw.x, fmaf(xv.y, sw.y, fmaf(xv.z, sw.z, fmaf(xv.w, sw.w, sg_acc))));
        const uint16_t h0 = rtr_f32_to_bf16_rn(xv.x);
        const uint16_t h1 = rtr_f32_to_bf16_rn(xv.y);
        const uint16_t h2 = rtr_f32_to_bf16_rn(xv.z);
        const uint16_t h3 = rtr_f32_to_bf16_rn(xv.w);
        const uint2 uh = make_uint2(static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16),
                                    static_cast<uint32_t>(h2) | (static_cast<uint32_t>(h3) << 16));
        reinterpret_cast<uint2*>(&smem.k.xh[buf][kh_st][lt][0])[sub_st] = uh;
        const uint16_t l0 = rtr_f32_to_bf16_rn(xv.x - rtr_bf16_to_f32(h0));
        const uint16_t l1 = rtr_f32_to_bf16_rn(xv.y - rtr_bf16_to_f32(h1));
        const uint16_t l2 = rtr_f32_to_bf16_rn(xv.z - rtr_bf16_to_f32(h2));
        const uint16_t l3 = rtr_f32_to_bf16_rn(xv.w - rtr_bf16_to_f32(h3));
        const uint2 ul = make_uint2(static_cast<uint32_t>(l0) | (static_cast<uint32_t>(l1) << 16),
                                    static_cast<uint32_t>(l2) | (static_cast<uint32_t>(l3) << 16));
        reinterpret_cast<uint2*>(&smem.k.xl[buf][kh_st][lt][0])[sub_st] = ul;
    };

    load_x_tile(0, 0);
    __syncthreads();

    const uint16_t* w_base0 = gate + static_cast<size_t>(warp * 32 + l16) * D;
    const uint16_t* w_base1 = gate + static_cast<size_t>(warp * 32 + 16 + l16) * D;

    bf16_wmma_acc_t acc00 = {0, 0, 0, 0, 0, 0, 0, 0};
    bf16_wmma_acc_t acc10 = {0, 0, 0, 0, 0, 0, 0, 0};
    bf16_wmma_acc_t acc01 = {0, 0, 0, 0, 0, 0, 0, 0};
    bf16_wmma_acc_t acc11 = {0, 0, 0, 0, 0, 0, 0, 0};

#pragma unroll 1
    for (int kt = 0; kt < nkt; ++kt) {
        const int cur = kt & 1, nxt = cur ^ 1;
        if (kt + 1 < nkt) load_x_tile(nxt, kt + 1);
        const uint4* wp0 = reinterpret_cast<const uint4*>(w_base0 + kt * 32);
        const uint4* wp1 = reinterpret_cast<const uint4*>(w_base1 + kt * 32);
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            bf16_wmma_frag_t wa0, wa1, bh0, bh1;
            {
                const uint4 p0[2] = {wp0[2 * kh], wp0[2 * kh + 1]};
                const uint4 p1[2] = {wp1[2 * kh], wp1[2 * kh + 1]};
                __builtin_memcpy(&wa0, p0, 32);
                __builtin_memcpy(&wa1, p1, 32);
            }
            {
                const uint4 ph0[2] = {smem.k.xh[cur][kh][l16][0], smem.k.xh[cur][kh][l16][1]};
                const uint4 ph1[2] = {smem.k.xh[cur][kh][16 + l16][0], smem.k.xh[cur][kh][16 + l16][1]};
                __builtin_memcpy(&bh0, ph0, 32);
                __builtin_memcpy(&bh1, ph1, 32);
            }
            acc00 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(wa0, bh0, acc00);
            acc10 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(wa1, bh0, acc10);
            acc01 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(wa0, bh1, acc01);
            acc11 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(wa1, bh1, acc11);
            bf16_wmma_frag_t bl0, bl1;
            {
                const uint4 pl0[2] = {smem.k.xl[cur][kh][l16][0], smem.k.xl[cur][kh][l16][1]};
                const uint4 pl1[2] = {smem.k.xl[cur][kh][16 + l16][0], smem.k.xl[cur][kh][16 + l16][1]};
                __builtin_memcpy(&bl0, pl0, 32);
                __builtin_memcpy(&bl1, pl1, 32);
            }
            acc00 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(wa0, bl0, acc00);
            acc10 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(wa1, bl0, acc10);
            acc01 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(wa0, bl1, acc01);
            acc11 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(wa1, bl1, acc11);
        }
        __syncthreads();
    }

    // Reduce sh_gate_w dot product across the 8 threads owning token lt (within same warp!)
    sg_acc += __shfl_xor(sg_acc, 4);
    sg_acc += __shfl_xor(sg_acc, 2);
    sg_acc += __shfl_xor(sg_acc, 1);
    if (lc == 0 && tok0 + lt < N) sg_out[tok0 + lt] = sg_acc;

    // Transpose 256 logits x 32 tokens into smem.slog[tok][row] (final K-loop __syncthreads already done!)
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r_lo = warp * 32 + (i << 1) + r0;
        const int r_hi = r_lo + 16;
        smem.slog[l16][r_lo] = acc00[i];
        smem.slog[l16][r_hi] = acc10[i];
        smem.slog[16 + l16][r_lo] = acc01[i];
        smem.slog[16 + l16][r_hi] = acc11[i];
    }
    __syncthreads();

    // Warp-register exact FP32 softmax + top-k (4 tokens/warp, 8 experts/lane, zero __syncthreads, zero scratch spills!)
#pragma unroll 1
    for (int dt = 0; dt < 4; ++dt) {
        const int tok_loc = warp * 4 + dt;
        const int tk = tok0 + tok_loc;
        if (tk >= N) break;
        float v[8];
        float mx = -INFINITY;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] = smem.slog[tok_loc][lane + j * 32];
            mx = fmaxf(mx, v[j]);
        }
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) mx = fmaxf(mx, __shfl_xor(mx, off));
        float ssum = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] = expf(v[j] - mx);
            ssum += v[j];
        }
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) ssum += __shfl_xor(ssum, off);
        const float inv_s = 1.0f / ssum;
#pragma unroll
        for (int j = 0; j < 8; ++j) v[j] *= inv_s;

        float chosen_sum = 0.0f, my_w = 0.0f;
        int my_i = 0;
        for (int k = 0; k < top_k; ++k) {
            float bv = -1.0f;
            int bi = 0x7fffffff;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int ej = lane + j * 32;
                if (v[j] > bv || (v[j] == bv && ej < bi)) { bv = v[j]; bi = ej; }
            }
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                const float ov = __shfl_xor(bv, off);
                const int oi = __shfl_xor(bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == k) { my_i = bi; my_w = bv; }
            chosen_sum += bv;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (lane + j * 32 == bi) v[j] = -1.0f;
            }
        }
        if (lane < top_k) {
            idx_out[static_cast<size_t>(tk) * top_k + lane] = my_i;
            w_out[static_cast<size_t>(tk) * top_k + lane] = norm_topk ? (my_w / chosen_sum) : my_w;
        }
    }
#else
    (void)gate; (void)x; (void)sgw; (void)D; (void)top_k; (void)norm_topk; (void)N; (void)sg_out; (void)idx_out; (void)w_out;
#endif
}
#endif

}  // namespace

bool router_fused_ok(int E, int D, int top_k, int N) { return E % 8 == 0 && E <= 256 && D % 128 == 0 && top_k <= 16 && N >= 1 && N <= 16; }   // one ticket per token row (ctr[tok]): the engine allocates 32
bool router_fused_ok_halo(int E, int D, int top_k, int N) { return E % 8 == 0 && E <= 256 && D % 128 == 0 && top_k <= 16 && N >= 1 && N <= 256; }

bool router_prefill_bf16_wmma_ok(int E, int D, int top_k, int N) {
#if defined(STRATA_USE_HIP)
    return E == 256 && (D & 31) == 0 && top_k >= 1 && top_k <= 16 && N >= 32 && bf16_wmma_enabled();
#else
    (void)E; (void)D; (void)top_k; (void)N;
    return false;
#endif
}

void router_prefill_bf16_wmma(const uint16_t* gate, const float* x, const float* sgw, int E, int D, int top_k, bool norm_topk, int N, float* sg, int* idx, float* w, cudaStream_t s) {
#if defined(STRATA_USE_HIP)
    (void)E;
    const unsigned blocks = static_cast<unsigned>((N + 31) / 32);
    k_router_prefill_bf16_wmma<<<blocks, 256, 0, s>>>(gate, x, sgw, D, top_k, norm_topk ? 1 : 0, N, sg, idx, w);
#else
    (void)gate; (void)x; (void)sgw; (void)E; (void)D; (void)top_k; (void)norm_topk; (void)N; (void)sg; (void)idx; (void)w; (void)s;
#endif
}

void router_fused(const float* gate, const float* x, const float* sgw, int E, int D, int top_k, bool norm_topk, int N, float* logits, float* sg, int* idx, float* w, unsigned int* ctr, cudaStream_t s) {
    static const bool fast = [] { const char* e = std::getenv("STRATA_Q4_D_ROUTER"); return !(e && e[0] == '0'); }();
    const int ntk = norm_topk ? 1 : 0;
    const unsigned gx = static_cast<unsigned>(E / 8 + 1);
    switch (N) {
        case 1: k_router<<<dim3(gx, 1u), 256, 0, s>>>(gate, x, sgw, E, D, top_k, ntk, logits, sg, idx, w, ctr, fast); break;
        case 2: k_router_nt<2><<<dim3(gx, 1u), 256, 0, s>>>(gate, x, sgw, E, D, top_k, ntk, N, logits, sg, idx, w, ctr, fast); break;
        case 3: k_router_nt<3><<<dim3(gx, 1u), 256, 0, s>>>(gate, x, sgw, E, D, top_k, ntk, N, logits, sg, idx, w, ctr, fast); break;
        case 4: k_router_nt<4><<<dim3(gx, 1u), 256, 0, s>>>(gate, x, sgw, E, D, top_k, ntk, N, logits, sg, idx, w, ctr, fast); break;
        case 5: k_router_nt<5><<<dim3(gx, 1u), 256, 0, s>>>(gate, x, sgw, E, D, top_k, ntk, N, logits, sg, idx, w, ctr, fast); break;
        case 6: k_router_nt<6><<<dim3(gx, 1u), 256, 0, s>>>(gate, x, sgw, E, D, top_k, ntk, N, logits, sg, idx, w, ctr, fast); break;
        case 7: k_router_nt<7><<<dim3(gx, 1u), 256, 0, s>>>(gate, x, sgw, E, D, top_k, ntk, N, logits, sg, idx, w, ctr, fast); break;
        case 8: k_router_nt<8><<<dim3(gx, 1u), 256, 0, s>>>(gate, x, sgw, E, D, top_k, ntk, N, logits, sg, idx, w, ctr, fast); break;
        default: k_router_nt<8><<<dim3(gx, static_cast<unsigned>((N + 7) / 8)), 256, 0, s>>>(gate, x, sgw, E, D, top_k, ntk, N, logits, sg, idx, w, ctr, fast); break;
    }
}

void router_fused_bf16(const uint16_t* gate, const float* x, const float* sgw, int E, int D, int top_k, bool norm_topk, int N, float* logits, float* sg, int* idx, float* w, unsigned int* ctr, cudaStream_t s) {
    static const bool fast = [] { const char* e = std::getenv("STRATA_Q4_D_ROUTER"); return !(e && e[0] == '0'); }();
    const int ntk = norm_topk ? 1 : 0;
    const unsigned gx = static_cast<unsigned>(E / 8 + 1);
    switch (N) {
        case 1: k_router_bf16<1><<<dim3(gx, 1u), 256, 0, s>>>(gate, x, sgw, E, D, top_k, ntk, N, logits, sg, idx, w, ctr, fast); break;
        case 2: k_router_bf16<2><<<dim3(gx, 1u), 256, 0, s>>>(gate, x, sgw, E, D, top_k, ntk, N, logits, sg, idx, w, ctr, fast); break;
        case 3: k_router_bf16<3><<<dim3(gx, 1u), 256, 0, s>>>(gate, x, sgw, E, D, top_k, ntk, N, logits, sg, idx, w, ctr, fast); break;
        case 4: k_router_bf16<4><<<dim3(gx, 1u), 256, 0, s>>>(gate, x, sgw, E, D, top_k, ntk, N, logits, sg, idx, w, ctr, fast); break;
        case 5: k_router_bf16<5><<<dim3(gx, 1u), 256, 0, s>>>(gate, x, sgw, E, D, top_k, ntk, N, logits, sg, idx, w, ctr, fast); break;
        case 6: k_router_bf16<6><<<dim3(gx, 1u), 256, 0, s>>>(gate, x, sgw, E, D, top_k, ntk, N, logits, sg, idx, w, ctr, fast); break;
        case 7: k_router_bf16<7><<<dim3(gx, 1u), 256, 0, s>>>(gate, x, sgw, E, D, top_k, ntk, N, logits, sg, idx, w, ctr, fast); break;
        case 8: k_router_bf16<8><<<dim3(gx, 1u), 256, 0, s>>>(gate, x, sgw, E, D, top_k, ntk, N, logits, sg, idx, w, ctr, fast); break;
        default: k_router_bf16<8><<<dim3(gx, static_cast<unsigned>((N + 7) / 8)), 256, 0, s>>>(gate, x, sgw, E, D, top_k, ntk, N, logits, sg, idx, w, ctr, fast); break;
    }
}

void gemv_bf16(const uint16_t* W, int rows, int D, const float* x, int N, float* out, cudaStream_t s) {
#if defined(STRATA_USE_HIP)
    if (N >= 32 && (D & 31) == 0 && bf16_wmma_enabled()) {
        k_gemm_bf16_wmma_hilo<false><<<dim3(static_cast<unsigned>((rows + 63) / 64), static_cast<unsigned>((N + 63) / 64)), 128, 0, s>>>(
            W, nullptr, rows, D, N, x, out, nullptr);
        return;
    }
#endif
    static const bool fast = [] { const char* e = std::getenv("STRATA_Q4_D_ROUTER"); return !(e && e[0] == '0'); }();
    const unsigned gx = static_cast<unsigned>((rows + 7) / 8);
    switch (N) {
        case 1: k_gemv_bf16<1><<<dim3(gx, 1u), 256, 0, s>>>(W, rows, D, N, x, out, fast); break;
        case 2: k_gemv_bf16<2><<<dim3(gx, 1u), 256, 0, s>>>(W, rows, D, N, x, out, fast); break;
        case 3: k_gemv_bf16<3><<<dim3(gx, 1u), 256, 0, s>>>(W, rows, D, N, x, out, fast); break;
        case 4: k_gemv_bf16<4><<<dim3(gx, 1u), 256, 0, s>>>(W, rows, D, N, x, out, fast); break;
        case 5: k_gemv_bf16<5><<<dim3(gx, 1u), 256, 0, s>>>(W, rows, D, N, x, out, fast); break;
        case 6: k_gemv_bf16<6><<<dim3(gx, 1u), 256, 0, s>>>(W, rows, D, N, x, out, fast); break;
        case 7: k_gemv_bf16<7><<<dim3(gx, 1u), 256, 0, s>>>(W, rows, D, N, x, out, fast); break;
        case 8: k_gemv_bf16<8><<<dim3(gx, 1u), 256, 0, s>>>(W, rows, D, N, x, out, fast); break;
        default: k_gemv_bf16<8><<<dim3(gx, static_cast<unsigned>((N + 7) / 8)), 256, 0, s>>>(W, rows, D, N, x, out, fast); break;
    }
}

void gemv_bf16_pair(const uint16_t* A, const uint16_t* B, int rows_each, int D, const float* x, int N, float* out_a, float* out_b, cudaStream_t s) {
#if defined(STRATA_USE_HIP)
    if (N >= 32 && (D & 31) == 0 && (rows_each & 15) == 0 && bf16_wmma_enabled()) {
        k_gemm_bf16_wmma_hilo<true><<<dim3(static_cast<unsigned>((2 * rows_each + 63) / 64), static_cast<unsigned>((N + 63) / 64)), 128, 0, s>>>(
            A, B, rows_each, D, N, x, out_a, out_b);
        return;
    }
#endif
    static const bool fast = [] { const char* e = std::getenv("STRATA_Q4_D_ROUTER"); return !(e && e[0] == '0'); }();
    const unsigned gx = static_cast<unsigned>((2 * rows_each + 7) / 8);
    switch (N) {
        case 1: k_gemv_bf16_pair<1><<<dim3(gx, 1u), 256, 0, s>>>(A, B, rows_each, D, N, x, out_a, out_b, fast); break;
        case 2: k_gemv_bf16_pair<2><<<dim3(gx, 1u), 256, 0, s>>>(A, B, rows_each, D, N, x, out_a, out_b, fast); break;
        case 3: k_gemv_bf16_pair<3><<<dim3(gx, 1u), 256, 0, s>>>(A, B, rows_each, D, N, x, out_a, out_b, fast); break;
        case 4: k_gemv_bf16_pair<4><<<dim3(gx, 1u), 256, 0, s>>>(A, B, rows_each, D, N, x, out_a, out_b, fast); break;
        case 5: k_gemv_bf16_pair<5><<<dim3(gx, 1u), 256, 0, s>>>(A, B, rows_each, D, N, x, out_a, out_b, fast); break;
        case 6: k_gemv_bf16_pair<6><<<dim3(gx, 1u), 256, 0, s>>>(A, B, rows_each, D, N, x, out_a, out_b, fast); break;
        case 7: k_gemv_bf16_pair<7><<<dim3(gx, 1u), 256, 0, s>>>(A, B, rows_each, D, N, x, out_a, out_b, fast); break;
        case 8: k_gemv_bf16_pair<8><<<dim3(gx, 1u), 256, 0, s>>>(A, B, rows_each, D, N, x, out_a, out_b, fast); break;
        default: k_gemv_bf16_pair<8><<<dim3(gx, static_cast<unsigned>((N + 7) / 8)), 256, 0, s>>>(A, B, rows_each, D, N, x, out_a, out_b, fast); break;
    }
}

void gemv_f32_pair(const float* A, const float* B, int rows_each, int D, const float* x, int N, float* out_a, float* out_b, cudaStream_t s) {
    static const bool fast = [] { const char* e = std::getenv("STRATA_Q4_D_ROUTER"); return !(e && e[0] == '0'); }();
    const unsigned gx = static_cast<unsigned>((2 * rows_each + 7) / 8);
    switch (N) {
        case 1: k_gemv_pair<<<dim3(gx, 1u), 256, 0, s>>>(A, B, rows_each, D, x, out_a, out_b, fast); break;
        case 2: k_gemv_f32_pair_nt<2><<<dim3(gx, 1u), 256, 0, s>>>(A, B, rows_each, D, N, x, out_a, out_b, fast); break;
        case 3: k_gemv_f32_pair_nt<3><<<dim3(gx, 1u), 256, 0, s>>>(A, B, rows_each, D, N, x, out_a, out_b, fast); break;
        case 4: k_gemv_f32_pair_nt<4><<<dim3(gx, 1u), 256, 0, s>>>(A, B, rows_each, D, N, x, out_a, out_b, fast); break;
        case 5: k_gemv_f32_pair_nt<5><<<dim3(gx, 1u), 256, 0, s>>>(A, B, rows_each, D, N, x, out_a, out_b, fast); break;
        case 6: k_gemv_f32_pair_nt<6><<<dim3(gx, 1u), 256, 0, s>>>(A, B, rows_each, D, N, x, out_a, out_b, fast); break;
        case 7: k_gemv_f32_pair_nt<7><<<dim3(gx, 1u), 256, 0, s>>>(A, B, rows_each, D, N, x, out_a, out_b, fast); break;
        case 8: k_gemv_f32_pair_nt<8><<<dim3(gx, 1u), 256, 0, s>>>(A, B, rows_each, D, N, x, out_a, out_b, fast); break;
        default: k_gemv_f32_pair_nt<8><<<dim3(gx, static_cast<unsigned>((N + 7) / 8)), 256, 0, s>>>(A, B, rows_each, D, N, x, out_a, out_b, fast); break;
    }
}

}  // namespace strata::q4lite::gpu
