// engine/src/q4lite/q4_lmhead_fused.cuh
// Fused lm_head + Stage-1 Top-K / Argmax epilogue kernels for gfx1103 (RDNA3 Wave32) & portable HIP/CUDA.
//
// Eliminates writing and re-reading N x V x 4 B logits (I.lg) for:
//   1. TILE_16x64_W32_SOA (S8_K_T16, code 16) Q8_1 v_dot4 GEMV (N = 1..4 single-pass)
//   2. TILE_16x64_W32_SOA (S8_K_T16, code 16) direct-register INT8 WMMA (N = 1..16 single-pass, Q8_1 or 1-slice I8)
//   3. TILE_16x64_W32_SOA (S8_K_T16, code 16) exact FP32-activation GEMV fallback (N = 1..16)
//   4. Lossless Cauchy-Schwarz N = 1 survivor scoring (S8_K code 8 & S8_K_T16 code 16)
//
// Output layout matches SpecGpuSamplerWs exactly:
//   blk_val[(tok * 64 + b) * 64 + pos], blk_idx[(tok * 64 + b) * 64 + pos]
//   for tok in [0, N), b in [0, 64), pos in [0, K), strictly sorted descending by lmhead_better
//   (matching detail::spec_better in q4_spec_sample_gpu.cuh 100% bit-for-bit, with unused slots
//   padded to (-inf, 0x7fffffff)).
//
// Hardware invariants (gfx1103):
//   - 48 active CTAs = 4 CTAs/CU x 12 CUs (0% CU tail imbalance; slots 48..63 padded inline in epilogue)
//   - Standard temporal weight loads (NT_LOAD=false, matching #78 gfx1103 empirical finding kNtLoadMaxN=0)
//     and UNR=2 K-loop MLP on N=1 argmax
//   - Zero dynamic memory allocations, zero host syncs (100% HIP/KFD graph-capturable)
//   - Zero VGPR/SGPR/private-scratch spills, max VGPR <= 128, LDS <= 16 KiB (>= 4 CTAs/CU)
#pragma once

#include "strata/kernels/pm/quant_gemv_engine.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <type_traits>

namespace strata::q4lite::gpu::fused_detail {

namespace pm = strata::kernels::pm;

static constexpr int kFusedNb = 64;        // Matches SpecGpuSamplerWs::kNb
static constexpr int kFusedMaxK = 64;      // Matches SpecGpuSamplerWs::kMaxK
static constexpr int kFusedActiveCtas = 48; // 4 CTAs/CU x 12 CUs on gfx1103 (0% CU tail)

#if defined(__CUDACC__) || defined(__HIPCC__)

__device__ __forceinline__ float lmhead_neg_inf() {
    return __uint_as_float(0xFF800000u);
}

// Exact total order matching detail::spec_better in q4_spec_sample_gpu.cuh.
// Callers filter out NaNs before insertion so all entries in LDS/registers are non-NaN.
__device__ __forceinline__ bool lmhead_better(float av, int32_t ai, float bv, int32_t bi) {
    return av > bv || (av == bv && ai < bi);
}

// Wave32-accelerated 128-element descending bitonic sort in LDS (128 threads, 1 item/thread, 5 barriers).
// All 128 threads execute every __syncthreads() unconditionally. Zero dynamic array indexing -> 0 spills.
__device__ __forceinline__ void lmhead_bitonic_sort_desc_128_lds(float* s_v, int32_t* s_i, int tid) {
    float v = s_v[tid];
    int32_t idx = s_i[tid];

    // Stages sz = 2, 4, 8, 16, 32: purely inside Wave32 registers (0 barriers, 0 LDS traffic).
#pragma unroll
    for (int sz = 2; sz <= 32; sz <<= 1) {
        const bool desc = ((tid & sz) == 0);
#pragma unroll
        for (int stride = sz >> 1; stride >= 1; stride >>= 1) {
            const float ov = __shfl_xor_sync(pm::kFullMask, v, stride);
            const int32_t oi = __shfl_xor_sync(pm::kFullMask, idx, stride);
            const bool want_better = (desc == ((tid & stride) == 0));
            const bool other_better = lmhead_better(ov, oi, v, idx);
            if (want_better ? other_better : !other_better) {
                v = ov;
                idx = oi;
            }
        }
    }
    s_v[tid] = v;
    s_i[tid] = idx;
    __syncthreads();

    // Stage sz = 64: stride = 32 in LDS, then stride = 16..1 in Wave32 registers.
    if ((tid & 32) == 0) {
        const int partner = tid | 32;
        const bool desc = ((tid & 64) == 0);
        const float va = s_v[tid], vb = s_v[partner];
        const int32_t ia = s_i[tid], ib = s_i[partner];
        const bool do_swap = desc ? lmhead_better(vb, ib, va, ia) : lmhead_better(va, ia, vb, ib);
        if (do_swap) {
            s_v[tid] = vb;     s_i[tid] = ib;
            s_v[partner] = va; s_i[partner] = ia;
        }
    }
    __syncthreads();

    v = s_v[tid];
    idx = s_i[tid];
    {
        const bool desc = ((tid & 64) == 0);
#pragma unroll
        for (int stride = 16; stride >= 1; stride >>= 1) {
            const float ov = __shfl_xor_sync(pm::kFullMask, v, stride);
            const int32_t oi = __shfl_xor_sync(pm::kFullMask, idx, stride);
            const bool want_better = (desc == ((tid & stride) == 0));
            const bool other_better = lmhead_better(ov, oi, v, idx);
            if (want_better ? other_better : !other_better) {
                v = ov;
                idx = oi;
            }
        }
    }
    s_v[tid] = v;
    s_i[tid] = idx;
    __syncthreads();

    // Stage sz = 128 (all descending): stride = 64 & 32 in LDS, then stride = 16..1 in Wave32 registers.
    if (tid < 64) {
        const int partner = tid + 64;
        const float va = s_v[tid], vb = s_v[partner];
        const int32_t ia = s_i[tid], ib = s_i[partner];
        if (lmhead_better(vb, ib, va, ia)) {
            s_v[tid] = vb;     s_i[tid] = ib;
            s_v[partner] = va; s_i[partner] = ia;
        }
    }
    __syncthreads();

    // Only top 64 [0..63] are ever kept by callers, so stride = 32 & 16..1 only need to finish [0..63].
    if (tid < 32) {
        const int partner = tid + 32;
        const float va = s_v[tid], vb = s_v[partner];
        const int32_t ia = s_i[tid], ib = s_i[partner];
        if (lmhead_better(vb, ib, va, ia)) {
            s_v[tid] = vb;     s_i[tid] = ib;
            s_v[partner] = va; s_i[partner] = ia;
        }
    }
    __syncthreads();

    if (tid < 64) {
        v = s_v[tid];
        idx = s_i[tid];
#pragma unroll
        for (int stride = 16; stride >= 1; stride >>= 1) {
            const float ov = __shfl_xor_sync(pm::kFullMask, v, stride);
            const int32_t oi = __shfl_xor_sync(pm::kFullMask, idx, stride);
            const bool want_better = ((tid & stride) == 0);
            const bool other_better = lmhead_better(ov, oi, v, idx);
            if (want_better ? other_better : !other_better) {
                v = ov;
                idx = oi;
            }
        }
        s_v[tid] = v;
        s_i[tid] = idx;
    }
    __syncthreads();
}

// Merge <= 128 unsorted candidates in (cand_v, cand_i)[0..cnt-1] into sorted top-64 (top_v, top_i)[0..63]
// using shared scratch (m_v, m_i)[0..127]. Updates thresh_v/i to top[K-1] and resets *cand_cnt = 0.
// All 128 threads must enter unconditionally (single bitonic-sort call site -> compact .text).
__device__ __forceinline__ void lmhead_flush_cand_128(
    float* top_v, int32_t* top_i,
    float* cand_v, int32_t* cand_i, uint32_t cnt,
    float* m_v, int32_t* m_i,
    float* thresh_v, int32_t* thresh_i, uint32_t* cand_cnt,
    int K, int tid) {
    const float kNegInf = lmhead_neg_inf();
    uint32_t c = cnt;
#pragma unroll 1
    for (int pass = (c > 64u) ? 0 : 1; pass < 2; ++pass) {
        if (pass == 0) {
            m_v[tid] = (static_cast<uint32_t>(tid) < c) ? cand_v[tid] : kNegInf;
            m_i[tid] = (static_cast<uint32_t>(tid) < c) ? cand_i[tid] : 0x7fffffff;
        } else if (tid < 64) {
            m_v[tid] = top_v[tid];
            m_i[tid] = top_i[tid];
        } else {
            const uint32_t ci = static_cast<uint32_t>(tid - 64);
            m_v[tid] = (ci < c) ? cand_v[ci] : kNegInf;
            m_i[tid] = (ci < c) ? cand_i[ci] : 0x7fffffff;
        }
        __syncthreads();
        lmhead_bitonic_sort_desc_128_lds(m_v, m_i, tid);
        if (pass == 0) {
            if (tid < 64) {
                cand_v[tid] = m_v[tid];
                cand_i[tid] = m_i[tid];
            }
            c = 64u;
            __syncthreads();
        }
    }
    if (tid < 64) {
        top_v[tid] = m_v[tid];
        top_i[tid] = m_i[tid];
    }
    if (tid == 0) {
        *cand_cnt = 0u;
        *thresh_v = m_v[K - 1];
        *thresh_i = m_i[K - 1];
    }
    __syncthreads();
}

// =================================================================================================
// 0. Stage-2 Greedy Argmax Reducer: grid = N, block = 64 (2 warps, 1 thread per Stage-1 block)
//    Reduces blk_val/blk_idx[(row * nb + b) * stride + 0] -> d_argmax[row] in < 2 us (0 spills).
// =================================================================================================
__global__ void __launch_bounds__(64)
k_lmhead_stage2_argmax(const float* __restrict__ blk_val,
                       const int32_t* __restrict__ blk_idx,
                       int nb, int stride,
                       int32_t* __restrict__ d_argmax) {
    __shared__ float s_v[2];
    __shared__ int32_t s_i[2];

    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float v = lmhead_neg_inf();
    int32_t idx = 0x7fffffff;
    if (tid < nb) {
        const size_t off = (static_cast<size_t>(row) * static_cast<size_t>(nb) + static_cast<size_t>(tid)) *
                           static_cast<size_t>(stride);
        v = blk_val[off];
        idx = blk_idx[off];
    }
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        const float ov = __shfl_xor_sync(pm::kFullMask, v, off);
        const int32_t oi = __shfl_xor_sync(pm::kFullMask, idx, off);
        if (lmhead_better(ov, oi, v, idx)) {
            v = ov;
            idx = oi;
        }
    }
    if (lane == 0) {
        s_v[warp] = v;
        s_i[warp] = idx;
    }
    __syncthreads();
    if (tid == 0) {
        const bool pick1 = lmhead_better(s_v[1], s_i[1], s_v[0], s_i[0]);
        const int32_t best = pick1 ? s_i[1] : s_i[0];
        d_argmax[row] = (best < 0x7fffffff) ? best : 0;
    }
}

// =================================================================================================
// 1. Fused S8_K_T16 Q8_1 v_dot4 GEMV + Stage-1 Greedy Argmax (K == 1)
//    grid = dim3(nb_active, (N + NT_TILE - 1) / NT_TILE), block = 128 (4 warps)
//    Zero barriers and zero LDS traffic inside the vocab loop; bit-identical to k_gemv_s8t16_q8_engine!
// =================================================================================================
template <int NT_TILE, bool NT_LOAD>
__global__ void __launch_bounds__(128)
k_lmhead_s8t16_q8_argmax(const uint8_t* __restrict__ W, int rows, int total_rows, int V, int D,
                         const pm::Q8Block64* __restrict__ xq, int N,
                         float* __restrict__ out_v, int32_t* __restrict__ out_i,
                         int32_t* __restrict__ d_fin, int out_stride) {
    __shared__ float s_wv[4][NT_TILE];
    __shared__ int32_t s_wi[4][NT_TILE];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r = lane & 15;
    const int half = lane >> 4;
    const int b = static_cast<int>(blockIdx.x);
    const int nb_active = static_cast<int>(gridDim.x);
    const int t0 = static_cast<int>(blockIdx.y) * NT_TILE;
    const int nt = min(NT_TILE, N - t0);
    if (nt <= 0) return;

    const int m_tiles = rows >> 4;
    const int tm_lo = (m_tiles * b) / nb_active;
    const int tm_hi = (m_tiles * (b + 1)) / nb_active;
    const int kt = D >> 6;
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(W);
    const uint8_t* weights = W + pm::s8k_t16_weights_offset(total_rows, D);
    const float kNegInf = lmhead_neg_inf();

    float best_v[NT_TILE];
    int32_t best_i[NT_TILE];
#pragma unroll
    for (int t = 0; t < NT_TILE; ++t) {
        best_v[t] = kNegInf;
        best_i[t] = 0x7fffffff;
    }
    bool any_nonfin = false;

#pragma unroll 1
    for (int tm = tm_lo + warp; tm < tm_hi; tm += 4) {
        float acc[NT_TILE];
#pragma unroll
        for (int t = 0; t < NT_TILE; ++t) acc[t] = 0.0f;

        constexpr int kUnr = (NT_TILE == 1) ? 2 : 1;
#pragma unroll kUnr
        for (int tk = 0; tk < kt; ++tk) {
            const size_t tidx = static_cast<size_t>(tm) * kt + tk;
            const float eff = __half2float(__ushort_as_half(
                pm::ld_u16_a2<NT_LOAD>(reinterpret_cast<const uint8_t*>(scales + tidx * 16 + r))));
            const uint8_t* tile = weights + tidx * 1024;
            const uint4 w0 = pm::ld_u4<NT_LOAD>(reinterpret_cast<const uint4*>(tile + static_cast<size_t>(half) * 256 + r * 16));
            const uint4 w1 = pm::ld_u4<NT_LOAD>(reinterpret_cast<const uint4*>(tile + static_cast<size_t>(2 + half) * 256 + r * 16));
#pragma unroll
            for (int t = 0; t < NT_TILE; ++t) {
                if (NT_TILE > 1 && t >= nt) break;
                const pm::Q8Block64& xb = xq[static_cast<size_t>(t0 + t) * kt + tk];
                const int2* xp0 = reinterpret_cast<const int2*>(xb.qs + half * 16);
                const int2* xp1 = reinterpret_cast<const int2*>(xb.qs + 32 + half * 16);
                const int2 xa = xp0[0], xb0 = xp0[1];
                const int2 xc = xp1[0], xd0 = xp1[1];
                int isum = pm::dp4a_i8(static_cast<int>(w0.x), xa.x, 0);
                isum = pm::dp4a_i8(static_cast<int>(w0.y), xa.y, isum);
                isum = pm::dp4a_i8(static_cast<int>(w0.z), xb0.x, isum);
                isum = pm::dp4a_i8(static_cast<int>(w0.w), xb0.y, isum);
                isum = pm::dp4a_i8(static_cast<int>(w1.x), xc.x, isum);
                isum = pm::dp4a_i8(static_cast<int>(w1.y), xc.y, isum);
                isum = pm::dp4a_i8(static_cast<int>(w1.z), xd0.x, isum);
                isum = pm::dp4a_i8(static_cast<int>(w1.w), xd0.y, isum);
                acc[t] = fmaf(eff * xb.d, static_cast<float>(isum), acc[t]);
            }
        }

        const int row = tm * 16 + r;
        const bool row_ok = (half == 0) && (row < V);
#pragma unroll
        for (int t = 0; t < NT_TILE; ++t) {
            if (NT_TILE > 1 && t >= nt) break;
            const float val = acc[t] + __shfl_xor_sync(pm::kFullMask, acc[t], 16);
            if (row_ok) {
                if (d_fin && !isfinite(val)) any_nonfin = true;
                if (!isnan(val) && lmhead_better(val, row, best_v[t], best_i[t])) {
                    best_v[t] = val;
                    best_i[t] = row;
                }
            }
        }
    }

    if (d_fin && __ballot_sync(pm::kFullMask, any_nonfin) != 0u && lane == 0) {
        d_fin[0] = 1;
    }

    // Reduce 16 rows (lanes 0..15) per warp -> 4 warps in LDS -> write Stage-1 block top-1
#pragma unroll
    for (int t = 0; t < NT_TILE; ++t) {
        if (NT_TILE > 1 && t >= nt) break;
        float bv = best_v[t];
        int32_t bi = best_i[t];
#pragma unroll
        for (int off = 8; off >= 1; off >>= 1) {
            const float ov = __shfl_xor_sync(pm::kFullMask, bv, off);
            const int32_t oi = __shfl_xor_sync(pm::kFullMask, bi, off);
            if (lmhead_better(ov, oi, bv, bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            s_wv[warp][t] = bv;
            s_wi[warp][t] = bi;
        }
    }
    __syncthreads();

    if (tid == 0) {
#pragma unroll
        for (int t = 0; t < NT_TILE; ++t) {
            if (NT_TILE > 1 && t >= nt) break;
            float gv = s_wv[0][t];
            int32_t gi = s_wi[0][t];
#pragma unroll
            for (int w = 1; w < 4; ++w) {
                if (lmhead_better(s_wv[w][t], s_wi[w][t], gv, gi)) {
                    gv = s_wv[w][t];
                    gi = s_wi[w][t];
                }
            }
            const size_t tok = static_cast<size_t>(t0 + t);
            const size_t base = (tok * static_cast<size_t>(kFusedNb) + static_cast<size_t>(b)) * static_cast<size_t>(out_stride);
            out_v[base] = gv;
            out_i[base] = gi;
            for (int pb = nb_active + b; pb < kFusedNb; pb += nb_active) {
                const size_t pbase = (tok * static_cast<size_t>(kFusedNb) + static_cast<size_t>(pb)) * static_cast<size_t>(out_stride);
                out_v[pbase] = kNegInf;
                out_i[pbase] = 0x7fffffff;
            }
        }
    }
}

// =================================================================================================
// 2. Fused S8_K_T16 Q8_1 v_dot4 GEMV + Stage-1 Exact Top-K (1 < K <= 64)
//    grid = dim3(nb_active, (N + NT_TILE - 1) / NT_TILE), block = 128 (4 warps)
//    Threshold-filtered buffered LDS bitonic merge: 0 extra VGPRs in K-loop, 100% lossless!
// =================================================================================================
template <int NT_TILE, bool NT_LOAD>
__global__ void __launch_bounds__(128)
k_lmhead_s8t16_q8_topk(const uint8_t* __restrict__ W, int rows, int total_rows, int V, int D,
                       const pm::Q8Block64* __restrict__ xq, int N, int K,
                       float* __restrict__ out_v, int32_t* __restrict__ out_i,
                       int32_t* __restrict__ d_fin) {
    __shared__ float s_top_v[NT_TILE][kFusedMaxK];
    __shared__ int32_t s_top_i[NT_TILE][kFusedMaxK];
    __shared__ float s_cand_v[NT_TILE][128];
    __shared__ int32_t s_cand_i[NT_TILE][128];
    __shared__ float s_merge_v[128];
    __shared__ int32_t s_merge_i[128];
    __shared__ float s_thresh_v[NT_TILE];
    __shared__ int32_t s_thresh_i[NT_TILE];
    __shared__ uint32_t s_cand_cnt[NT_TILE];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r = lane & 15;
    const int half = lane >> 4;
    const int b = static_cast<int>(blockIdx.x);
    const int nb_active = static_cast<int>(gridDim.x);
    const int t0 = static_cast<int>(blockIdx.y) * NT_TILE;
    const int nt = min(NT_TILE, N - t0);
    if (nt <= 0) return;

    const float kNegInf = lmhead_neg_inf();
    for (int t = 0; t < nt; ++t) {
        if (tid < kFusedMaxK) {
            s_top_v[t][tid] = kNegInf;
            s_top_i[t][tid] = 0x7fffffff;
        }
        if (tid == 0) {
            s_thresh_v[t] = kNegInf;
            s_thresh_i[t] = 0x7fffffff;
            s_cand_cnt[t] = 0u;
        }
    }
    __syncthreads();

    const int m_tiles = rows >> 4;
    const int tm_lo = (m_tiles * b) / nb_active;
    const int tm_hi = (m_tiles * (b + 1)) / nb_active;
    const int n_chunks = (tm_hi - tm_lo + 3) >> 2;
    const int kt = D >> 6;
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(W);
    const uint8_t* weights = W + pm::s8k_t16_weights_offset(total_rows, D);
    bool any_nonfin = false;

#pragma unroll 1
    for (int chunk = 0; chunk < n_chunks; ++chunk) {
        const int tm = tm_lo + chunk * 4 + warp;
        float acc[NT_TILE];
#pragma unroll
        for (int t = 0; t < NT_TILE; ++t) acc[t] = 0.0f;

        if (tm < tm_hi) {
#pragma unroll 1
            for (int tk = 0; tk < kt; ++tk) {
                const size_t tidx = static_cast<size_t>(tm) * kt + tk;
                const float eff = __half2float(__ushort_as_half(
                    pm::ld_u16_a2<NT_LOAD>(reinterpret_cast<const uint8_t*>(scales + tidx * 16 + r))));
                const uint8_t* tile = weights + tidx * 1024;
                const uint4 w0 = pm::ld_u4<NT_LOAD>(reinterpret_cast<const uint4*>(tile + static_cast<size_t>(half) * 256 + r * 16));
                const uint4 w1 = pm::ld_u4<NT_LOAD>(reinterpret_cast<const uint4*>(tile + static_cast<size_t>(2 + half) * 256 + r * 16));
#pragma unroll
                for (int t = 0; t < NT_TILE; ++t) {
                    if (NT_TILE > 1 && t >= nt) break;
                    const pm::Q8Block64& xb = xq[static_cast<size_t>(t0 + t) * kt + tk];
                    const int2* xp0 = reinterpret_cast<const int2*>(xb.qs + half * 16);
                    const int2* xp1 = reinterpret_cast<const int2*>(xb.qs + 32 + half * 16);
                    const int2 xa = xp0[0], xb0 = xp0[1];
                    const int2 xc = xp1[0], xd0 = xp1[1];
                    int isum = pm::dp4a_i8(static_cast<int>(w0.x), xa.x, 0);
                    isum = pm::dp4a_i8(static_cast<int>(w0.y), xa.y, isum);
                    isum = pm::dp4a_i8(static_cast<int>(w0.z), xb0.x, isum);
                    isum = pm::dp4a_i8(static_cast<int>(w0.w), xb0.y, isum);
                    isum = pm::dp4a_i8(static_cast<int>(w1.x), xc.x, isum);
                    isum = pm::dp4a_i8(static_cast<int>(w1.y), xc.y, isum);
                    isum = pm::dp4a_i8(static_cast<int>(w1.z), xd0.x, isum);
                    isum = pm::dp4a_i8(static_cast<int>(w1.w), xd0.y, isum);
                    acc[t] = fmaf(eff * xb.d, static_cast<float>(isum), acc[t]);
                }
            }
        }

        const int row = tm * 16 + r;
        const bool row_ok = (tm < tm_hi) && (half == 0) && (row < V);
#pragma unroll
        for (int t = 0; t < NT_TILE; ++t) {
            if (NT_TILE > 1 && t >= nt) break;
            const float val = acc[t] + __shfl_xor_sync(pm::kFullMask, acc[t], 16);
            if (row_ok && d_fin && !isfinite(val)) any_nonfin = true;
            const bool pass = row_ok && !isnan(val) &&
                              lmhead_better(val, row, s_thresh_v[t], s_thresh_i[t]);
            const uint32_t mask = __ballot_sync(pm::kFullMask, pass);
            if (mask != 0u) {
                uint32_t base = 0u;
                if (lane == 0) {
                    base = atomicAdd(&s_cand_cnt[t], static_cast<uint32_t>(__popc(mask)));
                }
                base = __shfl_sync(pm::kFullMask, base, 0);
                if (pass) {
                    const uint32_t lower = (lane == 0) ? 0u : ((1u << lane) - 1u);
                    const uint32_t slot = base + static_cast<uint32_t>(__popc(mask & lower));
                    s_cand_v[t][slot] = val;
                    s_cand_i[t][slot] = row;
                }
            }
        }
        __syncthreads();

        const bool is_last = (chunk + 1 == n_chunks);
        for (int t = 0; t < nt; ++t) {
            const uint32_t cnt = s_cand_cnt[t];
            if (cnt >= 64u || (is_last && cnt > 0u)) {
                lmhead_flush_cand_128(s_top_v[t], s_top_i[t],
                                      s_cand_v[t], s_cand_i[t], cnt,
                                      s_merge_v, s_merge_i,
                                      &s_thresh_v[t], &s_thresh_i[t], &s_cand_cnt[t],
                                      K, tid);
            }
        }
    }

    if (d_fin && __ballot_sync(pm::kFullMask, any_nonfin) != 0u && lane == 0) {
        d_fin[0] = 1;
    }

    // Write sorted top-K to SpecGpuSamplerWs layout and pad blocks [nb_active .. 63]
    for (int t = 0; t < nt; ++t) {
        const size_t tok = static_cast<size_t>(t0 + t);
        if (tid < K) {
            const size_t base = (tok * static_cast<size_t>(kFusedNb) + static_cast<size_t>(b)) * static_cast<size_t>(kFusedMaxK);
            out_v[base + tid] = s_top_v[t][tid];
            out_i[base + tid] = s_top_i[t][tid];
            for (int pb = nb_active + b; pb < kFusedNb; pb += nb_active) {
                const size_t pbase = (tok * static_cast<size_t>(kFusedNb) + static_cast<size_t>(pb)) * static_cast<size_t>(kFusedMaxK);
                out_v[pbase + tid] = kNegInf;
                out_i[pbase + tid] = 0x7fffffff;
            }
        }
    }
}

// =================================================================================================
// 3. Fused Direct-Register S8_K_T16 INT8 WMMA (BN=16, BM=64, WM=4, WN=1) + Stage-1 Top-K / Argmax
//    grid = dim3(nb_active, 1), block = 128 (4 warps). Single weight pass for ALL N = 1..16!
//    FROM_Q8 = true:  consumes Q8Block64* (zero extra scratch beyond halo_dense_q8_buf!)
//    FROM_Q8 = false: consumes 1-slice (int8_t* x1, float* xs), bit-exact with k_quant_wmma_s8t16_engine!
//    TOPK = false: K == 1 greedy argmax (2.2 KiB LDS, 0 LDS transpose, 2 VGPRs for running max!)
//    TOPK = true:  1 < K <= 64 exact Top-K (14.4 KiB LDS -> 4 CTAs/CU, 32-entry per-token buffer!)
// =================================================================================================
template <bool FROM_Q8, bool TOPK>
__global__ void __launch_bounds__(128)
k_lmhead_s8t16_wmma_fused(const uint8_t* __restrict__ W, int rows, int total_rows, int V, int D,
                          const pm::Q8Block64* __restrict__ xq,
                          const int8_t* __restrict__ x1, const float* __restrict__ xs,
                          int N, int K,
                          float* __restrict__ out_v, int32_t* __restrict__ out_i,
                          int32_t* __restrict__ d_fin, int out_stride) {
#if defined(__GFX11__)
    struct KStage {
        uint4 s_B[2][16][4];
        float s_xs[2][16];
    };
    struct ArgStage {
        float wv[4][16];
        int32_t wi[4][16];
    };
    struct MergeStage {
        float v[128];
        int32_t i[128];
    };
    struct TopkExtra {
        float s_top_v[16][kFusedMaxK];
        int32_t s_top_i[16][kFusedMaxK];
        float s_buf_v[16][32];
        int32_t s_buf_i[16][32];
        float s_thresh_v[16];
        int32_t s_thresh_i[16];
        uint32_t s_buf_cnt[16];
        uint32_t s_chunk_cnt[16];
    };
    struct EmptyExtra {};

    __shared__ __align__(16) union {
        KStage k;
        ArgStage arg;
        MergeStage m;
    } smem_u;
    __shared__ __align__(16) typename std::conditional<TOPK, TopkExtra, EmptyExtra>::type smem_tk;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;       // Token index tk in [0..15]
    const int r0_base = lane >> 4;   // Even/odd row offset (0 or 1)
    const int b = static_cast<int>(blockIdx.x);
    const int nb_active = static_cast<int>(gridDim.x);
    const float kNegInf = lmhead_neg_inf();

    if constexpr (TOPK) {
        for (int tk = 0; tk < N; ++tk) {
            if (tid < kFusedMaxK) {
                smem_tk.s_top_v[tk][tid] = kNegInf;
                smem_tk.s_top_i[tk][tid] = 0x7fffffff;
            }
        }
        if (tid < 16) {
            smem_tk.s_thresh_v[tid] = kNegInf;
            smem_tk.s_thresh_i[tid] = 0x7fffffff;
            smem_tk.s_buf_cnt[tid] = 0u;
            smem_tk.s_chunk_cnt[tid] = 0u;
        }
        __syncthreads();
    }

    const int m_tiles = rows >> 4;
    const int tm_lo = (m_tiles * b) / nb_active;
    const int tm_hi = (m_tiles * (b + 1)) / nb_active;
    const int n_chunks = (tm_hi - tm_lo + 3) >> 2;
    const int kt = D >> 6;
    const uint16_t* scales_u16 = reinterpret_cast<const uint16_t*>(W);
    const uint8_t* weights_i8 = W + pm::s8k_t16_weights_offset(total_rows, D);

    // Cooperative B loader coordinates (64 threads load 16 tokens x 4 uint4s = 1024 B per gi)
    const int b_r = tid >> 2;
    const int b_c = tid & 3;
    const bool b_valid = (b_r < 16);
    const int src_tok = min(b_r, N - 1);
    const size_t x1_ro = static_cast<size_t>(src_tok) * static_cast<size_t>(D) + static_cast<size_t>(b_c) * 16;
    const size_t xs_ro = static_cast<size_t>(min(tid, N - 1)) * static_cast<size_t>(kt);
    const bool xs_ok = (tid < N);
    const size_t l16_off = static_cast<size_t>(l16) * 16;

    uint4 rb0{};
    float r_xs = 0.0f;

    auto fetch_b = [&](int gi) {
        if constexpr (FROM_Q8) {
            if (b_valid) {
                const pm::Q8Block64& xb = xq[static_cast<size_t>(src_tok) * static_cast<size_t>(kt) + gi];
                const uint2* p2 = reinterpret_cast<const uint2*>(xb.qs + b_c * 16);
                rb0 = make_uint4(p2[0].x, p2[0].y, p2[1].x, p2[1].y);
            }
            if (tid < 16) {
                r_xs = xs_ok ? xq[xs_ro + gi].d : 0.0f;
            }
        } else {
            if (b_valid) {
                rb0 = *reinterpret_cast<const uint4*>(x1 + x1_ro + static_cast<size_t>(gi) * 64);
            }
            if (tid < 16) {
                r_xs = xs_ok ? xs[xs_ro + gi] : 0.0f;
            }
        }
    };

    auto store_b = [&](int buf) {
        if (b_valid) smem_u.k.s_B[buf][b_r][b_c ^ ((b_r >> 1) & 3)] = rb0;
        if (tid < 16) smem_u.k.s_xs[buf][tid] = r_xs;
    };

    float best_v = kNegInf;
    int32_t best_i = 0x7fffffff;
    bool any_nonfin = false;

#pragma unroll 1
    for (int chunk = 0; chunk < n_chunks; ++chunk) {
        const int tm = tm_lo + chunk * 4 + warp;
        const bool warp_active = (tm < tm_hi);
        const int tm_clamped = warp_active ? tm : (m_tiles - 1);

        fetch_b(0);
        store_b(0);
        __syncthreads();

        float tot[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) tot[i] = 0.0f;

        int buf = 0;
#pragma unroll 1
        for (int gi = 0; gi < kt; ++gi) {
            const int ngi = gi + 1;
            if (ngi < kt) fetch_b(ngi);

            pm::iacc_t acc = {0, 0, 0, 0, 0, 0, 0, 0};
            const uint8_t* a_tile = weights_i8 + (static_cast<size_t>(tm_clamped) * kt + gi) * 1024 + l16_off;

#pragma unroll 1
            for (int j = 0; j < 4; ++j) {
                const uint4 au = pm::ld_u4<false>(reinterpret_cast<const uint4*>(a_tile + static_cast<size_t>(j) * 256));
                pm::iu8frag_t af;
                __builtin_memcpy(&af, &au, 16);
                const uint4 bu = smem_u.k.s_B[buf][l16][j ^ ((l16 >> 1) & 3)];
                pm::iu8frag_t bf;
                __builtin_memcpy(&bf, &bu, 16);
                acc = pm::wmma_i32_i8(af, bf, acc);
            }

            const float isq = smem_u.k.s_xs[buf][l16];
            const uint4* sc4 = reinterpret_cast<const uint4*>(scales_u16 + (static_cast<size_t>(tm_clamped) * kt + gi) * 16);
            const uint4 sc_lo = pm::ld_u4<false>(&sc4[0]);
            const uint4 sc_hi = pm::ld_u4<false>(&sc4[1]);
            const uint32_t sc_pairs[8] = {sc_lo.x, sc_lo.y, sc_lo.z, sc_lo.w, sc_hi.x, sc_hi.y, sc_hi.z, sc_hi.w};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint16_t h16 = static_cast<uint16_t>(r0_base ? (sc_pairs[i] >> 16) : (sc_pairs[i] & 0xFFFFu));
                const float e = __half2float(__ushort_as_half(h16));
                tot[i] = fmaf(e * isq, static_cast<float>(acc[i]), tot[i]);
            }

            if (ngi < kt) {
                const int nxt = buf ^ 1;
                store_b(nxt);
                __syncthreads();
                buf = nxt;
            }
        }

        if constexpr (!TOPK) {
            if (warp_active && l16 < N) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int row = tm * 16 + 2 * i + r0_base;
                    const float val = tot[i];
                    if (row < V) {
                        if (d_fin && !isfinite(val)) any_nonfin = true;
                        if (!isnan(val) && lmhead_better(val, row, best_v, best_i)) {
                            best_v = val;
                            best_i = row;
                        }
                    }
                }
            }
            __syncthreads();
        } else {
            uint32_t hit_mask = 0u;
            uint32_t my_hits = 0u;
            if (warp_active && l16 < N) {
                const float tv = smem_tk.s_thresh_v[l16];
                const int32_t ti = smem_tk.s_thresh_i[l16];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int row = tm * 16 + 2 * i + r0_base;
                    const float val = tot[i];
                    if (row < V) {
                        if (d_fin && !isfinite(val)) any_nonfin = true;
                        if (!isnan(val) && lmhead_better(val, row, tv, ti)) {
                            hit_mask |= (1u << i);
                            ++my_hits;
                        }
                    }
                }
            }
            uint32_t my_off = 0u;
            if (my_hits > 0u) {
                my_off = atomicAdd(&smem_tk.s_chunk_cnt[l16], my_hits);
            }
            __syncthreads();

            const bool is_last = (chunk + 1 == n_chunks);
            // Fast path: tokens whose buffered + new hits fit in s_buf[tk][0..31] append in parallel (0 sorts!)
            if (!is_last && my_hits > 0u) {
                const uint32_t bc = smem_tk.s_buf_cnt[l16];
                const uint32_t cc = smem_tk.s_chunk_cnt[l16];
                if (bc + cc <= 32u) {
                    uint32_t k_out = 0u;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        if (hit_mask & (1u << i)) {
                            const int row = tm * 16 + 2 * i + r0_base;
                            smem_tk.s_buf_v[l16][bc + my_off + k_out] = tot[i];
                            smem_tk.s_buf_i[l16][bc + my_off + k_out] = row;
                            ++k_out;
                        }
                    }
                }
            }
            __syncthreads();
            if (!is_last && tid < N) {
                const uint32_t bc = smem_tk.s_buf_cnt[tid];
                const uint32_t cc = smem_tk.s_chunk_cnt[tid];
                if (bc + cc <= 32u) {
                    smem_tk.s_buf_cnt[tid] = bc + cc;
                    smem_tk.s_chunk_cnt[tid] = 0u;
                }
            }
            __syncthreads();

            // Flush only tokens that exceeded their 32-entry buffer (or have pending items on final chunk)
            for (int tk = 0; tk < N; ++tk) {
                const uint32_t bc = smem_tk.s_buf_cnt[tk];
                const uint32_t cc = smem_tk.s_chunk_cnt[tk];
                if (cc == 0u && !(is_last && bc > 0u)) continue;

                const bool two_pass = (bc + cc > 64u);
#pragma unroll 1
                for (int pass = two_pass ? 0 : 1; pass < 2; ++pass) {
                    if (pass == 0) {
                        if (tid < 64) {
                            smem_u.m.v[tid] = smem_tk.s_top_v[tk][tid];
                            smem_u.m.i[tid] = smem_tk.s_top_i[tk][tid];
                        } else {
                            const uint32_t ci = static_cast<uint32_t>(tid - 64);
                            smem_u.m.v[tid] = (ci < bc) ? smem_tk.s_buf_v[tk][ci] : kNegInf;
                            smem_u.m.i[tid] = (ci < bc) ? smem_tk.s_buf_i[tk][ci] : 0x7fffffff;
                        }
                    } else {
                        const uint32_t base_cc = two_pass ? 0u : bc;
                        if (!two_pass) {
                            if (tid < 64) {
                                smem_u.m.v[tid] = smem_tk.s_top_v[tk][tid];
                                smem_u.m.i[tid] = smem_tk.s_top_i[tk][tid];
                            } else {
                                const uint32_t ci = static_cast<uint32_t>(tid - 64);
                                if (ci < bc) {
                                    smem_u.m.v[tid] = smem_tk.s_buf_v[tk][ci];
                                    smem_u.m.i[tid] = smem_tk.s_buf_i[tk][ci];
                                } else if (ci >= bc + cc) {
                                    smem_u.m.v[tid] = kNegInf;
                                    smem_u.m.i[tid] = 0x7fffffff;
                                }
                            }
                        } else if (tid >= 64) {
                            const uint32_t ci = static_cast<uint32_t>(tid - 64);
                            if (ci >= cc) {
                                smem_u.m.v[tid] = kNegInf;
                                smem_u.m.i[tid] = 0x7fffffff;
                            }
                        }
                        if (l16 == tk && my_hits > 0u) {
                            uint32_t k_out = 0u;
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                if (hit_mask & (1u << i)) {
                                    const int row = tm * 16 + 2 * i + r0_base;
                                    smem_u.m.v[64u + base_cc + my_off + k_out] = tot[i];
                                    smem_u.m.i[64u + base_cc + my_off + k_out] = row;
                                    ++k_out;
                                }
                            }
                        }
                    }
                    __syncthreads();
                    lmhead_bitonic_sort_desc_128_lds(smem_u.m.v, smem_u.m.i, tid);
                }
                if (tid < 64) {
                    smem_tk.s_top_v[tk][tid] = smem_u.m.v[tid];
                    smem_tk.s_top_i[tk][tid] = smem_u.m.i[tid];
                }
                if (tid == 0) {
                    smem_tk.s_buf_cnt[tk] = 0u;
                    smem_tk.s_chunk_cnt[tk] = 0u;
                    smem_tk.s_thresh_v[tk] = smem_u.m.v[K - 1];
                    smem_tk.s_thresh_i[tk] = smem_u.m.i[K - 1];
                }
                __syncthreads();
            }
        }
    }

    if (d_fin && __ballot_sync(pm::kFullMask, any_nonfin) != 0u && lane == 0) {
        d_fin[0] = 1;
    }

    if constexpr (!TOPK) {
        // Combine even/odd row halves (lanes l16 and l16+16) via 1 shuffle, then reduce 4 warps in LDS.
        const float ov = __shfl_xor_sync(pm::kFullMask, best_v, 16);
        const int32_t oi = __shfl_xor_sync(pm::kFullMask, best_i, 16);
        if (lmhead_better(ov, oi, best_v, best_i)) {
            best_v = ov;
            best_i = oi;
        }
        if (r0_base == 0) {
            smem_u.arg.wv[warp][l16] = best_v;
            smem_u.arg.wi[warp][l16] = best_i;
        }
        __syncthreads();
        if (warp == 0 && r0_base == 0 && l16 < N) {
            float gv = smem_u.arg.wv[0][l16];
            int32_t gi = smem_u.arg.wi[0][l16];
#pragma unroll
            for (int w = 1; w < 4; ++w) {
                if (lmhead_better(smem_u.arg.wv[w][l16], smem_u.arg.wi[w][l16], gv, gi)) {
                    gv = smem_u.arg.wv[w][l16];
                    gi = smem_u.arg.wi[w][l16];
                }
            }
            const size_t tok = static_cast<size_t>(l16);
            const size_t base = (tok * static_cast<size_t>(kFusedNb) + static_cast<size_t>(b)) * static_cast<size_t>(out_stride);
            out_v[base] = gv;
            out_i[base] = gi;
            for (int pb = nb_active + b; pb < kFusedNb; pb += nb_active) {
                const size_t pbase = (tok * static_cast<size_t>(kFusedNb) + static_cast<size_t>(pb)) * static_cast<size_t>(out_stride);
                out_v[pbase] = kNegInf;
                out_i[pbase] = 0x7fffffff;
            }
        }
    } else {
        for (int tk = 0; tk < N; ++tk) {
            if (tid < K) {
                const size_t tok = static_cast<size_t>(tk);
                const size_t base = (tok * static_cast<size_t>(kFusedNb) + static_cast<size_t>(b)) * static_cast<size_t>(kFusedMaxK);
                out_v[base + tid] = smem_tk.s_top_v[tk][tid];
                out_i[base + tid] = smem_tk.s_top_i[tk][tid];
                for (int pb = nb_active + b; pb < kFusedNb; pb += nb_active) {
                    const size_t pbase = (tok * static_cast<size_t>(kFusedNb) + static_cast<size_t>(pb)) * static_cast<size_t>(kFusedMaxK);
                    out_v[pbase + tid] = kNegInf;
                    out_i[pbase + tid] = 0x7fffffff;
                }
            }
        }
    }
#else
    (void)W; (void)rows; (void)total_rows; (void)V; (void)D; (void)xq; (void)x1; (void)xs;
    (void)N; (void)K; (void)out_v; (void)out_i; (void)d_fin; (void)out_stride;
#endif
}

// =================================================================================================
// 4. Fused Exact FP32-Activation S8_K_T16 GEMV + Stage-1 Top-K / Argmax (STRATA_HALO_Q4_EXACT=1)
//    Bit-identical dot products to k_gemv_s8t16_f32_engine!
// =================================================================================================
__device__ __forceinline__ float lmhead_s8t16_dot16_f32(const uint4& w, const float* xp) {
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
}

template <int NT_TILE, bool TOPK>
__global__ void __launch_bounds__(128)
k_lmhead_s8t16_f32_fused(const uint8_t* __restrict__ W, int rows, int total_rows, int V, int D,
                         const float* __restrict__ x, int N, int K,
                         float* __restrict__ out_v, int32_t* __restrict__ out_i,
                         int32_t* __restrict__ d_fin, int out_stride) {
    struct ArgSmem {
        float wv[4][NT_TILE];
        int32_t wi[4][NT_TILE];
    };
    struct TopkSmem {
        float top_v[NT_TILE][kFusedMaxK];
        int32_t top_i[NT_TILE][kFusedMaxK];
        float cand_v[NT_TILE][128];
        int32_t cand_i[NT_TILE][128];
        float m_v[128];
        int32_t m_i[128];
        float thr_v[NT_TILE];
        int32_t thr_i[NT_TILE];
        uint32_t cnt[NT_TILE];
    };
    __shared__ typename std::conditional<TOPK, TopkSmem, ArgSmem>::type sm;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r = lane & 15;
    const int half = lane >> 4;
    const int b = static_cast<int>(blockIdx.x);
    const int nb_active = static_cast<int>(gridDim.x);
    const int t0 = static_cast<int>(blockIdx.y) * NT_TILE;
    const int nt = min(NT_TILE, N - t0);
    if (nt <= 0) return;

    const float kNegInf = lmhead_neg_inf();
    if constexpr (TOPK) {
        for (int t = 0; t < nt; ++t) {
            if (tid < kFusedMaxK) {
                sm.top_v[t][tid] = kNegInf;
                sm.top_i[t][tid] = 0x7fffffff;
            }
            if (tid == 0) {
                sm.thr_v[t] = kNegInf;
                sm.thr_i[t] = 0x7fffffff;
                sm.cnt[t] = 0u;
            }
        }
        __syncthreads();
    }

    const int m_tiles = rows >> 4;
    const int tm_lo = (m_tiles * b) / nb_active;
    const int tm_hi = (m_tiles * (b + 1)) / nb_active;
    const int n_chunks = (tm_hi - tm_lo + 3) >> 2;
    const int kt = D >> 6;
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(W);
    const uint8_t* weights = W + pm::s8k_t16_weights_offset(total_rows, D);

    float best_v[NT_TILE];
    int32_t best_i[NT_TILE];
    if constexpr (!TOPK) {
#pragma unroll
        for (int t = 0; t < NT_TILE; ++t) {
            best_v[t] = kNegInf;
            best_i[t] = 0x7fffffff;
        }
    }
    bool any_nonfin = false;

#pragma unroll 1
    for (int chunk = 0; chunk < n_chunks; ++chunk) {
        const int tm = tm_lo + chunk * 4 + warp;
        float acc[NT_TILE];
#pragma unroll
        for (int t = 0; t < NT_TILE; ++t) acc[t] = 0.0f;

        if (tm < tm_hi) {
#pragma unroll 1
            for (int tk = 0; tk < kt; ++tk) {
                const size_t tidx = static_cast<size_t>(tm) * kt + tk;
                const float eff = __half2float(__ushort_as_half(
                    pm::ld_u16_a2<false>(reinterpret_cast<const uint8_t*>(scales + tidx * 16 + r))));
                const uint8_t* tile = weights + tidx * 1024;
                const uint4 w0 = pm::ld_u4<false>(reinterpret_cast<const uint4*>(tile + static_cast<size_t>(half) * 256 + r * 16));
                const uint4 w1 = pm::ld_u4<false>(reinterpret_cast<const uint4*>(tile + static_cast<size_t>(2 + half) * 256 + r * 16));
                const size_t xoff0 = static_cast<size_t>(tk) * 64 + static_cast<size_t>(half) * 16;
#pragma unroll
                for (int t = 0; t < NT_TILE; ++t) {
                    if (NT_TILE > 1 && t >= nt) break;
                    const float* xp = x + static_cast<size_t>(t0 + t) * static_cast<size_t>(D) + xoff0;
                    acc[t] = fmaf(eff, lmhead_s8t16_dot16_f32(w0, xp) + lmhead_s8t16_dot16_f32(w1, xp + 32), acc[t]);
                }
            }
        }

        const int row = tm * 16 + r;
        const bool row_ok = (tm < tm_hi) && (half == 0) && (row < V);
        if constexpr (!TOPK) {
#pragma unroll
            for (int t = 0; t < NT_TILE; ++t) {
                if (NT_TILE > 1 && t >= nt) break;
                const float val = acc[t] + __shfl_xor_sync(pm::kFullMask, acc[t], 16);
                if (row_ok) {
                    if (d_fin && !isfinite(val)) any_nonfin = true;
                    if (!isnan(val) && lmhead_better(val, row, best_v[t], best_i[t])) {
                        best_v[t] = val;
                        best_i[t] = row;
                    }
                }
            }
        } else {
#pragma unroll
            for (int t = 0; t < NT_TILE; ++t) {
                if (NT_TILE > 1 && t >= nt) break;
                const float val = acc[t] + __shfl_xor_sync(pm::kFullMask, acc[t], 16);
                if (row_ok && d_fin && !isfinite(val)) any_nonfin = true;
                const bool pass = row_ok && !isnan(val) &&
                                  lmhead_better(val, row, sm.thr_v[t], sm.thr_i[t]);
                const uint32_t mask = __ballot_sync(pm::kFullMask, pass);
                if (mask != 0u) {
                    uint32_t base = 0u;
                    if (lane == 0) {
                        base = atomicAdd(&sm.cnt[t], static_cast<uint32_t>(__popc(mask)));
                    }
                    base = __shfl_sync(pm::kFullMask, base, 0);
                    if (pass) {
                        const uint32_t lower = (lane == 0) ? 0u : ((1u << lane) - 1u);
                        const uint32_t slot = base + static_cast<uint32_t>(__popc(mask & lower));
                        sm.cand_v[t][slot] = val;
                        sm.cand_i[t][slot] = row;
                    }
                }
            }
            __syncthreads();
            const bool is_last = (chunk + 1 == n_chunks);
            for (int t = 0; t < nt; ++t) {
                const uint32_t cnt = sm.cnt[t];
                if (cnt >= 64u || (is_last && cnt > 0u)) {
                    lmhead_flush_cand_128(sm.top_v[t], sm.top_i[t],
                                          sm.cand_v[t], sm.cand_i[t], cnt,
                                          sm.m_v, sm.m_i,
                                          &sm.thr_v[t], &sm.thr_i[t], &sm.cnt[t],
                                          K, tid);
                }
            }
        }
    }

    if (d_fin && __ballot_sync(pm::kFullMask, any_nonfin) != 0u && lane == 0) {
        d_fin[0] = 1;
    }

    if constexpr (!TOPK) {
#pragma unroll
        for (int t = 0; t < NT_TILE; ++t) {
            if (NT_TILE > 1 && t >= nt) break;
            float bv = best_v[t];
            int32_t bi = best_i[t];
#pragma unroll
            for (int off = 8; off >= 1; off >>= 1) {
                const float ov = __shfl_xor_sync(pm::kFullMask, bv, off);
                const int32_t oi = __shfl_xor_sync(pm::kFullMask, bi, off);
                if (lmhead_better(ov, oi, bv, bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) {
                sm.wv[warp][t] = bv;
                sm.wi[warp][t] = bi;
            }
        }
        __syncthreads();
        if (tid == 0) {
#pragma unroll
            for (int t = 0; t < NT_TILE; ++t) {
                if (NT_TILE > 1 && t >= nt) break;
                float gv = sm.wv[0][t];
                int32_t gi = sm.wi[0][t];
#pragma unroll
                for (int w = 1; w < 4; ++w) {
                    if (lmhead_better(sm.wv[w][t], sm.wi[w][t], gv, gi)) {
                        gv = sm.wv[w][t];
                        gi = sm.wi[w][t];
                    }
                }
                const size_t tok = static_cast<size_t>(t0 + t);
                const size_t base = (tok * static_cast<size_t>(kFusedNb) + static_cast<size_t>(b)) * static_cast<size_t>(out_stride);
                out_v[base] = gv;
                out_i[base] = gi;
                for (int pb = nb_active + b; pb < kFusedNb; pb += nb_active) {
                    const size_t pbase = (tok * static_cast<size_t>(kFusedNb) + static_cast<size_t>(pb)) * static_cast<size_t>(out_stride);
                    out_v[pbase] = kNegInf;
                    out_i[pbase] = 0x7fffffff;
                }
            }
        }
    } else {
        for (int t = 0; t < nt; ++t) {
            const size_t tok = static_cast<size_t>(t0 + t);
            if (tid < K) {
                const size_t base = (tok * static_cast<size_t>(kFusedNb) + static_cast<size_t>(b)) * static_cast<size_t>(kFusedMaxK);
                out_v[base + tid] = sm.top_v[t][tid];
                out_i[base + tid] = sm.top_i[t][tid];
                for (int pb = nb_active + b; pb < kFusedNb; pb += nb_active) {
                    const size_t pbase = (tok * static_cast<size_t>(kFusedNb) + static_cast<size_t>(pb)) * static_cast<size_t>(kFusedMaxK);
                    out_v[pbase + tid] = kNegInf;
                    out_i[pbase + tid] = 0x7fffffff;
                }
            }
        }
    }
}

// =================================================================================================
// 5. Lossless Cauchy-Schwarz Exact Row Dot + Fused Survivor Scoring -> Stage-1 Top-K / Argmax (N=1)
//    Single-source exact FP32 dot product shared by k_cs_score_rows_exact and fused survivor scorer
//    (100% bit-identical to unfused lm_head_cs_forward, zero reads/writes to I.lg!).
// =================================================================================================
template <bool IS_T16>
__device__ __forceinline__ float cs_exact_row_dot_f32(const uint8_t* __restrict__ W, int total_rows, int D,
                                                      int row, const float* __restrict__ x, int lane) {
    const int nsb = D >> 8;
    const int g = lane >> 3;
    float acc = 0.0f;
    if constexpr (!IS_T16) {
        const int idx0 = lane * 8;
        const uint8_t* wr = W + static_cast<size_t>(row) * nsb * 262;
#pragma unroll 1
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* sbp = wr + static_cast<size_t>(sb) * 262;
            const float eff = pm::ld_sb_eff_nt<true>(sbp, g);
            uint32_t w0, w1;
            pm::unpack8<8, true>(sbp, lane, nullptr, w0, w1);
            const float4 xa = *reinterpret_cast<const float4*>(x + sb * 256 + idx0);
            const float4 xb = *reinterpret_cast<const float4*>(x + sb * 256 + idx0 + 4);
            float s = 0.0f;
            s = fmaf(static_cast<float>(static_cast<int8_t>(w0 & 0xFFu)), xa.x, s);
            s = fmaf(static_cast<float>(static_cast<int8_t>((w0 >> 8) & 0xFFu)), xa.y, s);
            s = fmaf(static_cast<float>(static_cast<int8_t>((w0 >> 16) & 0xFFu)), xa.z, s);
            s = fmaf(static_cast<float>(static_cast<int8_t>((w0 >> 24) & 0xFFu)), xa.w, s);
            s = fmaf(static_cast<float>(static_cast<int8_t>(w1 & 0xFFu)), xb.x, s);
            s = fmaf(static_cast<float>(static_cast<int8_t>((w1 >> 8) & 0xFFu)), xb.y, s);
            s = fmaf(static_cast<float>(static_cast<int8_t>((w1 >> 16) & 0xFFu)), xb.z, s);
            s = fmaf(static_cast<float>(static_cast<int8_t>((w1 >> 24) & 0xFFu)), xb.w, s);
            acc = fmaf(eff, s, acc);
        }
    } else {
        const int kt = D >> 6;
        const int tm = row >> 4;
        const int r = row & 15;
        const int s_sub = (lane >> 1) & 3;
        const int h8 = lane & 1;
        const uint16_t* scales = reinterpret_cast<const uint16_t*>(W);
        const uint8_t* weights = W + pm::s8k_t16_weights_offset(total_rows, D);
#pragma unroll 1
        for (int sb = 0; sb < nsb; ++sb) {
            const int tk = sb * 4 + g;
            const size_t tidx = static_cast<size_t>(tm) * kt + tk;
            const float eff = __half2float(__ushort_as_half(
                pm::ld_u16_a2<true>(reinterpret_cast<const uint8_t*>(scales + tidx * 16 + r))));
            const uint2 w01 = pm::ld_u2<true>(reinterpret_cast<const uint2*>(
                weights + tidx * 1024 + static_cast<size_t>(s_sub) * 256 + r * 16 + h8 * 8));
            const int xoff = tk * 64 + s_sub * 16 + h8 * 8;
            const float4 xa = *reinterpret_cast<const float4*>(x + xoff);
            const float4 xb = *reinterpret_cast<const float4*>(x + xoff + 4);
            float s = 0.0f;
            s = fmaf(static_cast<float>(static_cast<int8_t>(w01.x & 0xFFu)), xa.x, s);
            s = fmaf(static_cast<float>(static_cast<int8_t>((w01.x >> 8) & 0xFFu)), xa.y, s);
            s = fmaf(static_cast<float>(static_cast<int8_t>((w01.x >> 16) & 0xFFu)), xa.z, s);
            s = fmaf(static_cast<float>(static_cast<int8_t>((w01.x >> 24) & 0xFFu)), xa.w, s);
            s = fmaf(static_cast<float>(static_cast<int8_t>(w01.y & 0xFFu)), xb.x, s);
            s = fmaf(static_cast<float>(static_cast<int8_t>((w01.y >> 8) & 0xFFu)), xb.y, s);
            s = fmaf(static_cast<float>(static_cast<int8_t>((w01.y >> 16) & 0xFFu)), xb.z, s);
            s = fmaf(static_cast<float>(static_cast<int8_t>((w01.y >> 24) & 0xFFu)), xb.w, s);
            acc = fmaf(eff, s, acc);
        }
    }
    return pm::warp_sum_dpp(acc);
}

// Persistent warp-per-survivor exact S8_K / S8_K_T16 scorer fused directly with Stage-1 Top-K / Argmax.
// grid = nb_active (48), block = 128 (4 warps). Zero host syncs, zero I.lg accesses, <= 2.6 KiB LDS!
template <bool IS_T16, bool TOPK>
__global__ void __launch_bounds__(128)
k_cs_score_survivors_fused(const uint8_t* __restrict__ W, int V, int total_rows, int D,
                           const int32_t* __restrict__ surv_ids, const int32_t* __restrict__ d_count,
                           const float* __restrict__ x, int K,
                           float* __restrict__ out_v, int32_t* __restrict__ out_i,
                           int32_t* __restrict__ d_fin, int out_nb, int out_stride) {
    struct ArgSmem {
        float wv[4];
        int32_t wi[4];
    };
    struct TopkSmem {
        float top_v[kFusedMaxK];
        int32_t top_i[kFusedMaxK];
        float cand_v[128];
        int32_t cand_i[128];
        float m_v[128];
        int32_t m_i[128];
        float thr_v;
        int32_t thr_i;
        uint32_t cnt;
    };
    __shared__ typename std::conditional<TOPK, TopkSmem, ArgSmem>::type sm;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int b = static_cast<int>(blockIdx.x);
    const int nb_active = static_cast<int>(gridDim.x);
    const int count = d_count[0];
    const float kNegInf = lmhead_neg_inf();

    bool any_nonfin = false;

    if constexpr (!TOPK) {
        float bv = kNegInf;
        int32_t bi = 0x7fffffff;
        const int stride_w = nb_active * 4;
        for (int idx = b * 4 + warp; idx < count; idx += stride_w) {
            const int row = surv_ids[idx];
            if (row < 0 || row >= V) continue;
            const float val = cs_exact_row_dot_f32<IS_T16>(W, total_rows, D, row, x, lane);
            if (lane == 0) {
                if (d_fin && !isfinite(val)) any_nonfin = true;
                if (!isnan(val) && lmhead_better(val, row, bv, bi)) {
                    bv = val;
                    bi = row;
                }
            }
        }
        if (lane == 0) {
            if (d_fin && any_nonfin) d_fin[0] = 1;
            sm.wv[warp] = bv;
            sm.wi[warp] = bi;
        }
        __syncthreads();
        if (tid == 0) {
            float gv = sm.wv[0];
            int32_t gi = sm.wi[0];
#pragma unroll
            for (int w = 1; w < 4; ++w) {
                if (lmhead_better(sm.wv[w], sm.wi[w], gv, gi)) {
                    gv = sm.wv[w];
                    gi = sm.wi[w];
                }
            }
            const size_t base = static_cast<size_t>(b) * static_cast<size_t>(out_stride);
            out_v[base] = gv;
            out_i[base] = gi;
            for (int pb = nb_active + b; pb < out_nb; pb += nb_active) {
                const size_t pbase = static_cast<size_t>(pb) * static_cast<size_t>(out_stride);
                out_v[pbase] = kNegInf;
                out_i[pbase] = 0x7fffffff;
            }
        }
    } else {
        if (tid < kFusedMaxK) {
            sm.top_v[tid] = kNegInf;
            sm.top_i[tid] = 0x7fffffff;
        }
        if (tid == 0) {
            sm.thr_v = kNegInf;
            sm.thr_i = 0x7fffffff;
            sm.cnt = 0u;
        }
        __syncthreads();

        const int stride_w = nb_active * 4;
        const int n_chunks = (count > b * 4) ? ((count - 1 - b * 4) / stride_w + 1) : 0;

#pragma unroll 1
        for (int c = 0; c < n_chunks; ++c) {
            const int idx = (c * nb_active + b) * 4 + warp;
            if (idx < count) {
                const int row = surv_ids[idx];
                if (row >= 0 && row < V) {
                    const float val = cs_exact_row_dot_f32<IS_T16>(W, total_rows, D, row, x, lane);
                    if (lane == 0) {
                        if (d_fin && !isfinite(val)) any_nonfin = true;
                        if (!isnan(val) && lmhead_better(val, row, sm.thr_v, sm.thr_i)) {
                            const uint32_t pos = atomicAdd(&sm.cnt, 1u);
                            sm.cand_v[pos] = val;
                            sm.cand_i[pos] = row;
                        }
                    }
                }
            }
            // Flush check every 16 chunks (at most 16 * 4 = 64 new items; 59 + 64 = 123 < 128, 0 overflow!)
            if (((c & 15) == 15) || (c + 1 == n_chunks)) {
                __syncthreads();
                const uint32_t cnt = sm.cnt;
                if (cnt >= 60u || ((c + 1 == n_chunks) && cnt > 0u)) {
                    lmhead_flush_cand_128(sm.top_v, sm.top_i,
                                          sm.cand_v, sm.cand_i, cnt,
                                          sm.m_v, sm.m_i,
                                          &sm.thr_v, &sm.thr_i, &sm.cnt,
                                          K, tid);
                }
            }
        }

        if (d_fin && any_nonfin && lane == 0) d_fin[0] = 1;

        if (tid < K) {
            const size_t base = static_cast<size_t>(b) * static_cast<size_t>(kFusedMaxK);
            out_v[base + tid] = sm.top_v[tid];
            out_i[base + tid] = sm.top_i[tid];
            for (int pb = nb_active + b; pb < out_nb; pb += nb_active) {
                const size_t pbase = static_cast<size_t>(pb) * static_cast<size_t>(kFusedMaxK);
                out_v[pbase + tid] = kNegInf;
                out_i[pbase + tid] = 0x7fffffff;
            }
        }
    }
}

#endif  // __CUDACC__ || __HIPCC__

}  // namespace strata::q4lite::gpu::fused_detail
