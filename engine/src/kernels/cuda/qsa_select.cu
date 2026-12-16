// src/kernels/cuda/qsa_select.cu - Active gfx1103 HIP QSA block scoring, top-k, LSA scan, and Ward LSA kernels.
// P0: Eliminated 48B private spill in block_scores_multi_kernel & 528B private spill in k_qsa_ward_cluster_window;
//     pruned 4 off-by-default block_scores_rows_kernel<1..4> instantiations.
// P6: Unified radix-select, block-scan, and 4-head ReLU dot primitives via pm/qsa_select_engine.cuh.
#include "strata/core/geometry.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/pm/qsa_select_engine.cuh"
#include "strata/kernels/qsa_select.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::kernels {
namespace {

namespace pm = strata::kernels::pm;

constexpr int IDX_DIM = 128, IDX_HEADS = 4, R = 4;
static_assert(IDX_DIM == strata::core::kCompiledGeometry.idx_key_dim &&
              IDX_HEADS == strata::core::kCompiledGeometry.idx_q_heads &&
              R == strata::core::kCompiledGeometry.idx_block,
              "qsa_select is compiled for core/geometry.hpp");
constexpr int SCORE_WARPS = 8;
constexpr int TOPK_T = 256;
constexpr int TK_T = 1024;
constexpr int kTopkLdsT = 512;
constexpr int kTopkLdsMaxBlocks = 8448;
constexpr int MQ = 8;

__global__ void __launch_bounds__(SCORE_WARPS * 32)
block_scores_kernel(const float* __restrict__ pooled, const float* __restrict__ dead,
                    const float* __restrict__ q_idx, const int32_t* __restrict__ steps,
                    int64_t max_blocks, float* __restrict__ out) {
    const int64_t qi = blockIdx.y;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid];
    const int64_t b = (int64_t) blockIdx.x * SCORE_WARPS + (threadIdx.x >> 5);
    if (b > n_bid || b >= max_blocks) return;
    const int lane = threadIdx.x & 31;
    const float* key = (b == n_bid) ? dead : pooled + b * IDX_DIM;
    const float4 k4 = *reinterpret_cast<const float4*>(key + lane * 4);
    const float* q = q_idx + qi * IDX_HEADS * IDX_DIM + lane * 4;
    float score = pm::index_dot4_head_ptr(k4, q, IDX_DIM);
    if (lane == 0) {
        if (b == n_bid && n_kv % R != 0) score += 1e9f;
        out[qi * max_blocks + b] = score;
    }
}

__global__ void __launch_bounds__(TOPK_T)
block_topk_kernel(const float* __restrict__ scores, const int32_t* __restrict__ steps,
                  int64_t max_blocks, int64_t cap, int32_t* __restrict__ ids) {
    __shared__ uint32_t hist[256];
    __shared__ int s_warp[8];
    __shared__ int s_digit, s_above;
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    const int t = threadIdx.x;
    if (n_kv <= width) {
        for (int64_t j = t; j < n_kv; j += TOPK_T) out[j] = (int32_t) j;
        return;
    }
    const float* sc = scores + qi * max_blocks;
    const int64_t nb = n_bid + 1;
    const int64_t per = (nb + TOPK_T - 1) / TOPK_T;
    const int64_t b0 = (int64_t) t * per, b1 = (b0 + per < nb) ? b0 + per : nb;
    auto weight = [&](int64_t b) -> int { return b < n_bid ? R : (int) (n_kv - n_bid * R); };

    uint32_t thr = 0;
    int eq_budget = 0;
    pm::radix_select_4pass_256((int) width, hist, &s_digit, &s_above, thr, eq_budget,
        [&](int shift, uint32_t prefix, uint32_t hi_mask, uint32_t* h) {
            for (int64_t b = b0; b < b1; ++b) {
                const int w = weight(b);
                if (w == 0) continue;
                const uint32_t k = pm::qsa_order_key(sc[b]);
                if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&h[(k >> shift) & 255], (uint32_t) w);
            }
        });

    int gt = 0, eq = 0;
    for (int64_t b = b0; b < b1; ++b) {
        const int w = weight(b);
        if (w == 0) continue;
        const uint32_t k = pm::qsa_order_key(sc[b]);
        if (k > thr) gt += w;
        else if (k == thr) eq += w;
    }
    const int eq_before = pm::block_excl_scan<TOPK_T>(eq, s_warp);
    int my_eq = eq_budget - eq_before;
    if (my_eq < 0) my_eq = 0;
    if (my_eq > eq) my_eq = eq;
    int64_t wpos = pm::block_excl_scan<TOPK_T>(gt + my_eq, s_warp);
    int64_t eq_left = my_eq;
    for (int64_t b = b0; b < b1; ++b) {
        const int w = weight(b);
        if (w == 0) continue;
        const uint32_t k = pm::qsa_order_key(sc[b]);
        if (k > thr) {
            for (int c = 0; c < w; ++c) out[wpos++] = (int32_t) (b * R + c);
        } else if (k == thr) {
            for (int c = 0; c < w && eq_left > 0; ++c, --eq_left) out[wpos++] = (int32_t) (b * R + c);
        }
    }
}

// Unified wide/LDS-cached radix top-k (replaces separate block_topk_wide_kernel + block_topk_lds_kernel!)
template <int THREADS, bool USE_LDS>
__global__ void __launch_bounds__(THREADS)
block_topk_wide_engine(const float* __restrict__ scores, const int32_t* __restrict__ steps,
                       int64_t max_blocks, int64_t cap, int32_t* __restrict__ ids) {
    constexpr int kWarps = THREADS / 32;
    __shared__ uint32_t s_ok[USE_LDS ? kTopkLdsMaxBlocks : 1];
    __shared__ int hist[kWarps][256];
    __shared__ int s_gt[kWarps], s_eq[kWarps];
    __shared__ int s_digit, s_above;
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    if (n_kv <= width) {
        for (int64_t j = t; j < n_kv; j += THREADS) out[j] = (int32_t) j;
        return;
    }
    const float* sc = scores + qi * max_blocks;
    const int64_t nb = n_bid + 1;
    const int tail_w = (int) (n_kv - n_bid * R);
    const int64_t per = (nb + THREADS - 1) / THREADS;
    auto weight = [&](int64_t b) -> int { return b < n_bid ? R : tail_w; };

    uint32_t prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = lane; i < 256; i += 32) hist[warp][i] = 0;
        __syncwarp();
        if constexpr (USE_LDS) {
            if (shift == 24) {
                for (int b = t; b < (int) nb; b += THREADS) {
                    const uint32_t k = pm::qsa_order_key(sc[b]);
                    s_ok[b] = k;
                    const int w = weight(b);
                    if (w != 0) atomicAdd(&hist[warp][(k >> 24) & 255], w);
                }
            } else {
                const uint32_t hi_mask = 0xFFFFFFFFu << (shift + 8);
                for (int b = t; b < (int) nb; b += THREADS) {
                    const int w = weight(b);
                    if (w == 0) continue;
                    const uint32_t k = s_ok[b];
                    if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[warp][(k >> shift) & 255], w);
                }
            }
        } else {
            const uint32_t hi_mask = shift == 24 ? 0u : (0xFFFFFFFFu << (shift + 8));
            for (int64_t b = t; b < nb; b += THREADS) {
                const int w = weight(b);
                if (w == 0) continue;
                const uint32_t k = pm::qsa_order_key(sc[b]);
                if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[warp][(k >> shift) & 255], w);
            }
        }
        __syncthreads();
        if (t < 256) {
            int sum = 0;
            for (int w2 = 0; w2 < kWarps; ++w2) sum += hist[w2][t];
            hist[0][t] = sum;
        }
        __syncthreads();
        pm::radix_find_digit_256(hist[0], above, (int) width, s_gt, &s_digit, &s_above);
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        __syncthreads();
    }
    const uint32_t thr = prefix;
    const int eq_budget = (int) (width - above);
    const int64_t w0 = (int64_t) warp * 32 * per;
    const int64_t w1 = (w0 + 32 * per < nb) ? (w0 + 32 * per) : nb;
    int gt = 0, eq = 0;
    for (int64_t b = w0 + lane; b < w1; b += 32) {
        const int w = weight(b);
        if (w == 0) continue;
        const uint32_t k = USE_LDS ? s_ok[b] : pm::qsa_order_key(sc[b]);
        if (k > thr) gt += w;
        else if (k == thr) eq += w;
    }
    gt = pm::warp_sum_i32(gt);
    eq = pm::warp_sum_i32(eq);
    if (lane == 0) { s_gt[warp] = gt; s_eq[warp] = eq; }
    __syncthreads();
    if (warp == 0) {
        const int g2 = lane < kWarps ? s_gt[lane] : 0;
        const int e2 = lane < kWarps ? s_eq[lane] : 0;
        int pe_w = e2;
#pragma unroll
        for (int o = 1; o < kWarps; o <<= 1) {
            const int y = __shfl_up_sync(pm::kFullMask, pe_w, o);
            if (lane >= o) pe_w += y;
        }
        const int eb = pe_w - e2;
        const int take = eq_budget - eb < 0 ? 0 : (eq_budget - eb > e2 ? e2 : eq_budget - eb);
        int ps_w = g2 + take;
#pragma unroll
        for (int o = 1; o < kWarps; o <<= 1) {
            const int y = __shfl_up_sync(pm::kFullMask, ps_w, o);
            if (lane >= o) ps_w += y;
        }
        if (lane < kWarps) {
            s_gt[lane] = ps_w - (g2 + take);
            s_eq[lane] = eb;
        }
    }
    __syncthreads();
    int run_sel = s_gt[warp], run_eq = s_eq[warp];
    for (int64_t r0 = w0; r0 < w1; r0 += 32) {
        const int64_t b = r0 + lane;
        const int w = b < nb ? weight(b) : 0;
        const uint32_t k = w ? (USE_LDS ? s_ok[b] : pm::qsa_order_key(sc[b])) : 0u;
        const int my_gt = (w && k > thr) ? w : 0, my_eq = (w && k == thr) ? w : 0;
        if (__ballot_sync(pm::kFullMask, (my_gt | my_eq) != 0) == 0u) continue;
        int pe = my_eq;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(pm::kFullMask, pe, o);
            if (lane >= o) pe += y;
        }
        const int left = eq_budget - (run_eq + pe - my_eq);
        const int take = left < 0 ? 0 : (left > my_eq ? my_eq : left);
        const int my_sel = my_gt + take;
        int ps = my_sel;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(pm::kFullMask, ps, o);
            if (lane >= o) ps += y;
        }
        int32_t* dst = out + run_sel + ps - my_sel;
        for (int c = 0; c < my_sel; ++c) dst[c] = (int32_t) (b * R + c);
        run_eq += __shfl_sync(pm::kFullMask, pe, 31);
        run_sel += __shfl_sync(pm::kFullMask, ps, 31);
    }
}

// Spill-free multi-query scorer body: OWN_ROWS=false takes zero QsaScoreRows param (0B priv spill!);
// OWN_ROWS=true reads pointers staged into __shared__ via constant indices (0B priv spill!).
template <bool OWN_ROWS>
__device__ __forceinline__ void block_scores_multi_core(const float* __restrict__ pooled,
                                                        const float* __restrict__ dead,
                                                        const float* const* s_pooled,
                                                        const float* const* s_dead,
                                                        const float* __restrict__ q_idx,
                                                        const int32_t* __restrict__ steps, int nq,
                                                        int64_t max_blocks, float* __restrict__ out,
                                                        bool early_exit) {
    __shared__ __align__(16) float qs[MQ * IDX_HEADS * IDX_DIM];
    __shared__ int64_t s_nkv[MQ], s_nbid[MQ];
    if (!early_exit)
        for (int i = threadIdx.x; i < nq * IDX_HEADS * IDX_DIM; i += blockDim.x) qs[i] = q_idx[i];
    if (threadIdx.x < nq) {
        s_nkv[threadIdx.x] = steps[threadIdx.x * kStepCount + kStepNKv];
        s_nbid[threadIdx.x] = steps[threadIdx.x * kStepCount + kStepNBid];
    }
    __syncthreads();
    int64_t top = 0;
    for (int q = 0; q < nq; ++q) top = s_nbid[q] > top ? s_nbid[q] : top;
    if (early_exit) {
        if ((int64_t) blockIdx.x * SCORE_WARPS > top) return;
        for (int i = threadIdx.x; i < nq * IDX_HEADS * IDX_DIM; i += blockDim.x) qs[i] = q_idx[i];
        __syncthreads();
    }
    const int lane = threadIdx.x & 31;
    const int64_t wstride = (int64_t) gridDim.x * SCORE_WARPS;
    for (int64_t b = (int64_t) blockIdx.x * SCORE_WARPS + (threadIdx.x >> 5); b <= top && b < max_blocks; b += wstride) {
        float4 kp{}, kd{};
        if constexpr (!OWN_ROWS) {
            kp = *reinterpret_cast<const float4*>(pooled + b * IDX_DIM + lane * 4);
            kd = *reinterpret_cast<const float4*>(dead + lane * 4);
        }
        for (int qi = 0; qi < nq; ++qi) {
            const int64_t n_bid = s_nbid[qi];
            if (b > n_bid) continue;
            float4 k4;
            if constexpr (!OWN_ROWS) {
                k4 = (b == n_bid) ? kd : kp;
            } else {
                k4 = (b == n_bid) ? *reinterpret_cast<const float4*>(s_dead[qi] + lane * 4)
                                  : *reinterpret_cast<const float4*>(s_pooled[qi] + b * IDX_DIM + lane * 4);
            }
            const float* q = qs + qi * IDX_HEADS * IDX_DIM + lane * 4;
            float score = pm::index_dot4_head_ptr(k4, q, IDX_DIM);
            if (lane == 0) {
                if (b == n_bid && s_nkv[qi] % R != 0) score += 1e9f;
                out[qi * max_blocks + b] = score;
            }
        }
    }
}

__global__ void __launch_bounds__(SCORE_WARPS * 32)
block_scores_multi_kernel(const float* __restrict__ pooled, const float* __restrict__ dead,
                          const float* __restrict__ q_idx, const int32_t* __restrict__ steps, int nq,
                          int64_t max_blocks, float* __restrict__ out, bool early_exit) {
    block_scores_multi_core<false>(pooled, dead, nullptr, nullptr, q_idx, steps, nq, max_blocks, out, early_exit);
}

__global__ void __launch_bounds__(SCORE_WARPS * 32)
block_scores_multi_rows_kernel(QsaScoreRows srow, const float* __restrict__ q_idx,
                               const int32_t* __restrict__ steps, int nq,
                               int64_t max_blocks, float* __restrict__ out, bool early_exit) {
    __shared__ const float* s_pooled[MQ];
    __shared__ const float* s_dead[MQ];
    if (threadIdx.x == 0) {
        // Constant-indexed copies prevent LLVM from spilling the by-value QsaScoreRows struct to scratch!
        s_pooled[0] = srow.pooled[0]; s_dead[0] = srow.dead[0];
        s_pooled[1] = srow.pooled[1]; s_dead[1] = srow.dead[1];
        s_pooled[2] = srow.pooled[2]; s_dead[2] = srow.dead[2];
        s_pooled[3] = srow.pooled[3]; s_dead[3] = srow.dead[3];
        s_pooled[4] = srow.pooled[4]; s_dead[4] = srow.dead[4];
        s_pooled[5] = srow.pooled[5]; s_dead[5] = srow.dead[5];
        s_pooled[6] = srow.pooled[6]; s_dead[6] = srow.dead[6];
        s_pooled[7] = srow.pooled[7]; s_dead[7] = srow.dead[7];
    }
    __syncthreads();
    block_scores_multi_core<true>(nullptr, nullptr, s_pooled, s_dead, q_idx, steps, nq, max_blocks, out, early_exit);
}

__global__ void __launch_bounds__(SCORE_WARPS * 32)
block_scores_multi_tiled_kernel(const float* __restrict__ pooled, const float* __restrict__ dead,
                                const float* __restrict__ q_idx, const int32_t* __restrict__ steps,
                                int nq_total, int64_t max_blocks, float* __restrict__ out, bool early_exit) {
    const int q0 = (int) blockIdx.y * MQ;
    const int nq = nq_total - q0 < MQ ? (nq_total - q0) : MQ;
    if (nq <= 0) return;
    block_scores_multi_core<false>(pooled, dead, nullptr, nullptr, q_idx + (size_t) q0 * IDX_HEADS * IDX_DIM,
                                   steps + (size_t) q0 * kStepCount, nq, max_blocks,
                                   out + (size_t) q0 * (size_t) max_blocks, early_exit);
}

bool scores_multi_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_SCORES_MULTI"); return v == nullptr || std::atoi(v) != 0; }();
    return on;
}
bool scores_early_exit() {
    static const bool on = [] { const char* v = std::getenv("STRATA_QSA_EARLY_EXIT"); return v == nullptr || std::atoi(v) != 0; }();
    return on;
}

void block_topk_ref(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                    const QsaShapes& s, int32_t* ids, void* stream) {
    if (nq <= 0) return;
    if (s.idx_block != R || cap < qsa_selection_width(kTopkMaxCells, s)) {
        std::fprintf(stderr, "qsa_block_topk: unsupported geometry or cap\n");
        std::exit(1);
    }
    block_topk_kernel<<<(unsigned) nq, TOPK_T, 0, (cudaStream_t) stream>>>(scores, steps, max_blocks, cap, ids);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_topk: %s\n", cudaGetErrorString(e)); std::exit(1); }
}

}  // namespace

void qsa_block_scores(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                      int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks) {
    if (nq <= 0) return;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || nq > 65535) {
        std::fprintf(stderr, "qsa_block_scores: unsupported indexer geometry\n");
        std::exit(1);
    }
    if (scores_multi_on() && nq <= MQ && active_blocks <= 0) {
        block_scores_multi_kernel<<<256, SCORE_WARPS * 32, 0, (cudaStream_t) stream>>>(
            pooled, dead, q_idx, steps, (int) nq, max_blocks, scores, scores_early_exit());
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores multi: %s\n", cudaGetErrorString(e)); std::exit(1); }
        return;
    }
    if (scores_multi_on() && nq > MQ && nq <= 64 && active_blocks <= 0) {
        const unsigned gy = (unsigned) ((nq + MQ - 1) / MQ);
        block_scores_multi_tiled_kernel<<<dim3(256, gy), SCORE_WARPS * 32, 0, (cudaStream_t) stream>>>(
            pooled, dead, q_idx, steps, (int) nq, max_blocks, scores, scores_early_exit());
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores multi_tiled: %s\n", cudaGetErrorString(e)); std::exit(1); }
        return;
    }
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
    const dim3 grid((unsigned) ((reach + SCORE_WARPS - 1) / SCORE_WARPS), (unsigned) nq);
    block_scores_kernel<<<grid, SCORE_WARPS * 32, 0, (cudaStream_t) stream>>>(pooled, dead, q_idx, steps, max_blocks, scores);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores: %s\n", cudaGetErrorString(e)); std::exit(1); }
}

bool qsa_block_scores_rows(const float*, const float*, const float*, const int32_t*, int64_t nq,
                           int64_t, const QsaShapes&, float*, void*) {
    // Off-by-default block_scores_rows_kernel<1..4> pruned (P0); callers fall back cleanly to block_scores_multi_kernel.
    return nq <= 0;
}

void qsa_block_scores_rows(const QsaScoreRows& rows, const float* q_idx, const int32_t* steps, int64_t nq,
                           int64_t max_blocks, const QsaShapes& s, float* scores, void* stream) {
    if (nq <= 0) return;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || nq > MQ || rows.n != nq) {
        std::fprintf(stderr, "qsa_block_scores_rows: unsupported geometry\n");
        std::exit(1);
    }
    block_scores_multi_rows_kernel<<<256, SCORE_WARPS * 32, 0, (cudaStream_t) stream>>>(
        rows, q_idx, steps, (int) nq, max_blocks, scores, scores_early_exit());
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores_rows: %s\n", cudaGetErrorString(e)); std::exit(1); }
}

bool qsa_block_scores_tc(const float*, const float*, const float*, const int32_t*, int64_t nq,
                         int64_t, const QsaShapes&, float*, void*, int64_t) {
    return nq <= 0;
}

void qsa_block_topk(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                    const QsaShapes& s, int32_t* ids, void* stream, int64_t active_blocks) {
    static const bool old = std::getenv("STRATA_TOPK_OLD") != nullptr;
    if (nq <= 0) return;
    const bool counted = active_blocks > 0;
    const int64_t reach = counted && active_blocks < max_blocks ? active_blocks : max_blocks;
    static const int64_t kRegMinEnv = [] {
        const char* v = std::getenv("STRATA_TOPK_REG_MIN_BLOCKS");
        return v != nullptr ? (int64_t) std::atoll(v) : (int64_t) -1;
    }();
    const int64_t kRegMinBlocks = kRegMinEnv >= 0 ? kRegMinEnv : (int64_t) 7168;
    const bool too_small = counted && reach < kRegMinBlocks;
    if (old || too_small) {
        block_topk_ref(scores, steps, nq, max_blocks, cap, s, ids, stream);
        return;
    }
    if (s.idx_block != R || cap < qsa_selection_width(kTopkMaxCells, s)) {
        std::fprintf(stderr, "qsa_block_topk: unsupported geometry or cap\n");
        std::exit(1);
    }
    if (reach <= kTopkLdsMaxBlocks) {
        block_topk_wide_engine<kTopkLdsT, true><<<(unsigned) nq, kTopkLdsT, 0, (cudaStream_t) stream>>>(
            scores, steps, max_blocks, cap, ids);
    } else {
        block_topk_wide_engine<TK_T, false><<<(unsigned) nq, TK_T, 0, (cudaStream_t) stream>>>(
            scores, steps, max_blocks, cap, ids);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_topk: %s\n", cudaGetErrorString(e)); std::exit(1); }
}

// =================================================================================================
// LSA 3-Pass Zero-Score-Matrix Selection (using unified pm::index_dot4_head_rs & pm::radix_select)
// =================================================================================================
namespace {

constexpr int kLsaShortlistCap = 4096;
constexpr int kLsaSampleCap = 10240;
constexpr int kLsaSampleStride = 23;
constexpr float kLsaSafetyDelta = 1e-4f;

inline bool lsa_env_truthy(const char* name) {
    const char* v = std::getenv(name);
    return v && v[0] && v[0] != '0' && v[0] != 'f' && v[0] != 'F' && v[0] != 'n' && v[0] != 'N';
}

__global__ void __launch_bounds__(256)
k_qsa_sample_threshold(const float* __restrict__ pooled, const float* __restrict__ q_idx,
                       const int32_t* __restrict__ steps, int64_t max_blocks,
                       int target_cands, float* __restrict__ theta_out,
                       int32_t* __restrict__ cnt_out, int32_t* __restrict__ fail_out) {
    __shared__ uint32_t s_ok[kLsaSampleCap];
    __shared__ uint32_t s_hist[256];
    __shared__ int s_digit, s_above;
    const int64_t qi = blockIdx.x;
    const int t = threadIdx.x;
    const int lane = t & 31, warp = t >> 5;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];

    if (t == 0) { cnt_out[qi] = 0; fail_out[qi] = 0; }
    if (n_kv <= width || n_bid <= 512) {
        if (t == 0) theta_out[qi] = -FLT_MAX;
        return;
    }
    const int64_t nb = n_bid < max_blocks ? n_bid : max_blocks;
    int stride = kLsaSampleStride;
    while ((nb + stride - 1) / stride > kLsaSampleCap) stride += 6;
    const int n_samp = (int) ((nb + stride - 1) / stride);

    const float* qb = q_idx + qi * IDX_HEADS * IDX_DIM + lane * 4;
    float4 qh[IDX_HEADS];
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) qh[h] = *reinterpret_cast<const float4*>(qb + h * IDX_DIM);

    const int q_jit = (int) ((qi * 7) % stride);
    for (int si = warp; si < n_samp; si += 8) {
        int64_t b = (int64_t) si * stride + ((si * 13 + q_jit) % stride);
        if (b >= nb) b = nb - 1;
        const float4 k4 = *reinterpret_cast<const float4*>(pooled + b * IDX_DIM + lane * 4);
        const float score = pm::index_dot4_head_rs(k4, qh, lane);
        if (lane == 0) s_ok[si] = pm::qsa_order_key(score);
    }
    __syncthreads();

    int need = (target_cands + stride - 1) / stride + 4;
    if (need > n_samp) need = n_samp;
    if (need < 1) need = 1;

    uint32_t thr = 0u;
    int eq_unused = 0;
    pm::radix_select_4pass_256(need, s_hist, &s_digit, &s_above, thr, eq_unused,
        [&](int shift, uint32_t prefix, uint32_t hi_mask, uint32_t* h) {
            for (int i = t; i < n_samp; i += 256) {
                const uint32_t k = s_ok[i];
                if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&h[(k >> shift) & 255u], 1u);
            }
        });
    if (t == 0) theta_out[qi] = pm::qsa_float_from_order_key(thr) - kLsaSafetyDelta;
}

__global__ void __launch_bounds__(256)
k_qsa_fp32_shortlist(const float* __restrict__ pooled, const float* __restrict__ dead,
                     const float* __restrict__ q_idx, const int32_t* __restrict__ steps,
                     int64_t nq, int64_t max_blocks, int64_t reach,
                     const float* __restrict__ theta, uint64_t* __restrict__ shortlist,
                     int32_t* __restrict__ shortlist_cnt) {
    const int64_t qi = blockIdx.y;
    if (qi >= nq) return;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    if (n_kv <= width) return;

    const int t = threadIdx.x;
    const int lane = t & 31, warp = t >> 5;
    const float th = theta[qi];

    const float* qb = q_idx + qi * IDX_HEADS * IDX_DIM + lane * 4;
    float4 qh[IDX_HEADS];
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) qh[h] = *reinterpret_cast<const float4*>(qb + h * IDX_DIM);

    if (blockIdx.x == 0 && warp == 0 && (n_kv % R) != 0 && n_bid < max_blocks) {
        const float4 k4 = *reinterpret_cast<const float4*>(dead + lane * 4);
        float score = pm::index_dot4_head_rs(k4, qh, lane);
        if (lane == 0) {
            score += 1e9f;
            const int pos = atomicAdd(&shortlist_cnt[qi], 1);
            if (pos < kLsaShortlistCap) {
                shortlist[qi * kLsaShortlistCap + pos] =
                    ((uint64_t) pm::qsa_order_key(score) << 32) | (uint64_t) (~(uint32_t) n_bid);
            }
        }
    }

    __shared__ uint64_t s_buf[256];
    __shared__ int s_n, s_gbase;
    if (t == 0) s_n = 0;
    __syncthreads();

    const int64_t b_base = (int64_t) blockIdx.x * 256;
    const int64_t b_end = n_bid < reach ? n_bid : reach;
    const int64_t b_lim = b_end < max_blocks ? b_end : max_blocks;
    for (int step_b = 0; step_b < 32; ++step_b) {
        const int64_t b = b_base + step_b * 8 + warp;
        if (b >= b_lim) break;
        const float4 k4 = *reinterpret_cast<const float4*>(pooled + b * IDX_DIM + lane * 4);
        const float score = pm::index_dot4_head_rs(k4, qh, lane);
        if (lane == 0 && score >= th) {
            const int lp = atomicAdd(&s_n, 1);
            if (lp < 256) s_buf[lp] = ((uint64_t) pm::qsa_order_key(score) << 32) | (uint64_t) (~(uint32_t) b);
        }
    }
    __syncthreads();
    const int n_surv = s_n < 256 ? s_n : 256;
    if (n_surv > 0) {
        if (t == 0) s_gbase = atomicAdd(&shortlist_cnt[qi], n_surv);
        __syncthreads();
        const int gb = s_gbase;
        if (t < n_surv && gb + t < kLsaShortlistCap) shortlist[qi * kLsaShortlistCap + gb + t] = s_buf[t];
    }
}

template <bool SORT_OUT>
__global__ void __launch_bounds__(256)
k_qsa_radix64_expand(const uint64_t* __restrict__ shortlist, const int32_t* __restrict__ shortlist_cnt,
                     const int32_t* __restrict__ steps, int64_t cap,
                     int32_t* __restrict__ ids, int32_t* __restrict__ fail_out) {
    __shared__ uint64_t s_ent[kLsaShortlistCap];
    __shared__ uint32_t s_hist[256];
    __shared__ int s_warp[8];
    __shared__ int s_digit, s_above, s_eq_tot;
    __shared__ uint32_t s_win_b[1024];
    __shared__ int s_win_cnt;

    const int64_t qi = blockIdx.x;
    const int t = threadIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + qi * cap;

    if (n_kv <= width) {
        if (t == 0) fail_out[qi] = 0;
        for (int64_t j = t; j < n_kv; j += 256) out[j] = (int32_t) j;
        return;
    }
    const int cnt = shortlist_cnt[qi];
    if (cnt <= 0 || cnt > kLsaShortlistCap) {
        if (t == 0) fail_out[qi] = 1;
        return;
    }

    auto weight = [&](uint32_t b) -> int { return (int64_t) b < n_bid ? R : (int) (n_kv - n_bid * R); };
    const uint64_t* src = shortlist + qi * kLsaShortlistCap;
    int my_cells = 0;
    for (int i = t; i < cnt; i += 256) {
        const uint64_t e = src[i];
        s_ent[i] = e;
        my_cells += weight(~(uint32_t) e);
    }
    const int cells_before = pm::block_excl_scan<256>(my_cells, s_warp);
    if (t == 255) s_eq_tot = cells_before + my_cells;
    __syncthreads();
    if (s_eq_tot < (int) width) {
        if (t == 0) fail_out[qi] = 1;
        return;
    }
    if (t == 0) fail_out[qi] = 0;

    uint32_t thr = 0u;
    int eq_budget = 0;
    pm::radix_select_4pass_256((int) width, s_hist, &s_digit, &s_above, thr, eq_budget,
        [&](int shift, uint32_t prefix, uint32_t hi_mask, uint32_t* h) {
            for (int i = t; i < cnt; i += 256) {
                const uint64_t e = s_ent[i];
                const uint32_t sk = (uint32_t) (e >> 32);
                if ((sk & hi_mask) == (prefix & hi_mask)) {
                    const int w = weight(~(uint32_t) e);
                    if (w > 0) atomicAdd(&h[(sk >> shift) & 255u], (uint32_t) w);
                }
            }
        });

    int my_eq = 0;
    for (int i = t; i < cnt; i += 256) {
        const uint64_t e = s_ent[i];
        if ((uint32_t) (e >> 32) == thr) my_eq += weight(~(uint32_t) e);
    }
    const int eq_pre = pm::block_excl_scan<256>(my_eq, s_warp);
    if (t == 255) s_eq_tot = eq_pre + my_eq;
    __syncthreads();

    uint32_t id_thr = 0u;
    int id_eq_rem = eq_budget;
    const bool need_id_tie = (eq_budget > 0 && s_eq_tot > eq_budget);
    if (need_id_tie) {
        pm::radix_select_4pass_256(eq_budget, s_hist, &s_digit, &s_above, id_thr, id_eq_rem,
            [&](int shift, uint32_t prefix, uint32_t hi_mask, uint32_t* h) {
                for (int i = t; i < cnt; i += 256) {
                    const uint64_t e = s_ent[i];
                    if ((uint32_t) (e >> 32) == thr) {
                        const uint32_t inv_b = (uint32_t) e;
                        if ((inv_b & hi_mask) == (prefix & hi_mask)) {
                            const int w = weight(~inv_b);
                            if (w > 0) atomicAdd(&h[(inv_b >> shift) & 255u], (uint32_t) w);
                        }
                    }
                }
            });
    }

    auto take_cells = [&](uint64_t e) -> int {
        const uint32_t sk = (uint32_t) (e >> 32);
        const uint32_t inv_b = (uint32_t) e;
        const int w = weight(~inv_b);
        if (w <= 0) return 0;
        if (sk > thr) return w;
        if (sk < thr || eq_budget <= 0) return 0;
        if (!need_id_tie) return w;
        if (inv_b > id_thr) return w;
        if (inv_b == id_thr) return id_eq_rem < w ? id_eq_rem : w;
        return 0;
    };

    if constexpr (!SORT_OUT) {
        int my_sel = 0;
        for (int i = t; i < cnt; i += 256) my_sel += take_cells(s_ent[i]);
        int wpos = pm::block_excl_scan<256>(my_sel, s_warp);
        for (int i = t; i < cnt; i += 256) {
            const uint64_t e = s_ent[i];
            const int tk = take_cells(e);
            if (tk > 0) {
                const int64_t b = (int64_t) (~(uint32_t) e);
                for (int c = 0; c < tk; ++c) out[wpos++] = (int32_t) (b * R + c);
            }
        }
    } else {
        if (t == 0) s_win_cnt = 0;
        __syncthreads();
        for (int i = t; i < cnt; i += 256) {
            const uint64_t e = s_ent[i];
            const int tk = take_cells(e);
            if (tk > 0) {
                const uint32_t b = ~(uint32_t) e;
                const int pos = atomicAdd(&s_win_cnt, 1);
                if (pos < 1024) s_win_b[pos] = (b << 3) | (uint32_t) tk;
            }
        }
        __syncthreads();
        const int nw = s_win_cnt < 1024 ? s_win_cnt : 1024;
        int n2 = 1;
        while (n2 < nw) n2 <<= 1;
        for (int i = nw + t; i < n2; i += 256) s_win_b[i] = 0xFFFFFFFFu;
        __syncthreads();
        for (int kk = 2; kk <= n2; kk <<= 1) {
            for (int j = kk >> 1; j > 0; j >>= 1) {
                for (int i = t; i < n2; i += 256) {
                    const int p = i ^ j;
                    if (p > i) {
                        const bool up = (i & kk) == 0;
                        const uint32_t a = s_win_b[i], b = s_win_b[p];
                        if ((a > b) == up) { s_win_b[i] = b; s_win_b[p] = a; }
                    }
                }
                __syncthreads();
            }
        }
        int my_sel = 0;
        const int per = (nw + 255) / 256;
        const int i0 = t * per;
        const int i1 = i0 + per < nw ? i0 + per : nw;
        for (int i = i0; i < i1; ++i) my_sel += (int) (s_win_b[i] & 7u);
        int wpos = pm::block_excl_scan<256>(my_sel, s_warp);
        for (int i = i0; i < i1; ++i) {
            const uint32_t packed = s_win_b[i];
            const int64_t b = (int64_t) (packed >> 3);
            const int tk = (int) (packed & 7u);
            for (int c = 0; c < tk; ++c) out[wpos++] = (int32_t) (b * R + c);
        }
    }
}

__global__ void __launch_bounds__(256)
k_qsa_lsa_fallback(const float* __restrict__ pooled, const float* __restrict__ dead,
                   const float* __restrict__ q_idx, const int32_t* __restrict__ steps,
                   int64_t max_blocks, int64_t cap, const int32_t* __restrict__ fail_in,
                   int32_t* __restrict__ ids) {
    const int64_t qi = blockIdx.x;
    if (fail_in[qi] == 0) return;
    __shared__ uint32_t s_hist[256];
    __shared__ int s_warp[8];
    __shared__ int s_digit, s_above;
    const int t = threadIdx.x;
    const int lane = t & 31, warp = t >> 5;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    if (n_kv <= width) {
        for (int64_t j = t; j < n_kv; j += 256) out[j] = (int32_t) j;
        return;
    }
    const int64_t nb = (n_bid + 1) < max_blocks ? (n_bid + 1) : max_blocks;
    auto weight = [&](int64_t b) -> int { return b < n_bid ? R : (int) (n_kv - n_bid * R); };
    const float* qb = q_idx + qi * IDX_HEADS * IDX_DIM + lane * 4;
    float4 qh[IDX_HEADS];
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) qh[h] = *reinterpret_cast<const float4*>(qb + h * IDX_DIM);

    auto score_block = [&](int64_t b) -> uint32_t {
        const float* key = (b == n_bid) ? dead : (pooled + b * IDX_DIM);
        const float4 k4 = *reinterpret_cast<const float4*>(key + lane * 4);
        float sc = pm::index_dot4_head_rs(k4, qh, lane);
        if (b == n_bid && (n_kv % R) != 0) sc += 1e9f;
        return pm::qsa_order_key(sc);
    };

    uint32_t thr = 0u;
    int eq_budget = 0;
    pm::radix_select_4pass_256((int) width, s_hist, &s_digit, &s_above, thr, eq_budget,
        [&](int shift, uint32_t prefix, uint32_t hi_mask, uint32_t* h) {
            for (int64_t b = warp; b < nb; b += 8) {
                const int w = weight(b);
                if (w == 0) continue;
                const uint32_t sk = score_block(b);
                if (lane == 0 && (sk & hi_mask) == (prefix & hi_mask)) atomicAdd(&h[(sk >> shift) & 255u], (uint32_t) w);
            }
        });

    const int64_t per_w = (nb + 7) / 8;
    const int64_t b0 = (int64_t) warp * per_w;
    const int64_t b1 = (b0 + per_w < nb) ? (b0 + per_w) : nb;
    int w_gt = 0, w_eq = 0;
    for (int64_t b = b0; b < b1; ++b) {
        const int w = weight(b);
        if (w == 0) continue;
        const uint32_t sk = score_block(b);
        if (lane == 0) {
            if (sk > thr) w_gt += w;
            else if (sk == thr) w_eq += w;
        }
    }
    if (lane == 0) s_warp[warp] = w_eq;
    __syncthreads();
    int eq_before = 0;
    for (int w = 0; w < warp; ++w) eq_before += s_warp[w];
    int my_eq = eq_budget - eq_before;
    if (my_eq < 0) my_eq = 0;
    if (my_eq > w_eq) my_eq = w_eq;
    __syncthreads();
    if (lane == 0) s_warp[warp] = w_gt + my_eq;
    __syncthreads();
    int wpos = 0;
    for (int w = 0; w < warp; ++w) wpos += s_warp[w];
    int eq_left = my_eq;
    for (int64_t b = b0; b < b1; ++b) {
        const int w = weight(b);
        if (w == 0) continue;
        const uint32_t sk = score_block(b);
        if (lane == 0) {
            if (sk > thr) {
                for (int c = 0; c < w; ++c) out[wpos++] = (int32_t) (b * R + c);
            } else if (sk == thr && eq_left > 0) {
                const int tk = eq_left < w ? eq_left : w;
                for (int c = 0; c < tk; ++c) out[wpos++] = (int32_t) (b * R + c);
                eq_left -= tk;
            }
        }
    }
}

}  // namespace

bool qsa_lsa_scan_enabled() {
    const char* v = std::getenv("STRATA_QSA_LSA_SCAN");
    if (v && v[0]) return lsa_env_truthy("STRATA_QSA_LSA_SCAN");
    return lsa_env_truthy("STRATA_Q4_ARCH") || lsa_env_truthy("STRATA_Q4_ARCH_EXACT");
}

bool qsa_lsa_exact_mode() {
    return lsa_env_truthy("STRATA_EXACT") || lsa_env_truthy("STRATA_Q4_ARCH_EXACT") ||
           lsa_env_truthy("STRATA_QSA_LSA_SCAN_EXACT");
}

int64_t qsa_lsa_min_blocks() {
    const char* v = std::getenv("STRATA_QSA_LSA_MIN_TOK");
    int64_t min_tok = (v && v[0]) ? (int64_t) std::atoll(v) : 65536;
    if (min_tok < 2048) min_tok = 2048;
    return (min_tok + R - 1) / R;
}

int64_t qsa_lsa_bucket_blocks(int64_t n_kv, int64_t max_blocks) {
    if (max_blocks <= 0) return 1;
    int64_t need = (n_kv >> 2) + 1;
    if (need < 1) need = 1;
    if (need >= max_blocks) return max_blocks;
    if (need <= 256) return max_blocks < 256 ? max_blocks : 256;
    int64_t p = 256;
    while ((p << 1) <= need) p <<= 1;
    const int64_t step = p >> 3;
    int64_t bucket = ((need + step - 1) / step) * step;
    if (bucket > max_blocks) bucket = max_blocks;
    return bucket;
}

uint64_t qsa_lsa_scratch_bytes(int64_t nq) {
    if (nq <= 0) return 0;
    const auto al16 = [](uint64_t x) { return (x + 15ull) & ~15ull; };
    return al16((uint64_t) nq * kLsaShortlistCap * sizeof(uint64_t)) +
           al16((uint64_t) nq * sizeof(float)) +
           al16((uint64_t) nq * sizeof(int32_t)) +
           al16((uint64_t) nq * sizeof(int32_t));
}

bool qsa_block_select_lsa(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps,
                          int64_t nq, int64_t max_blocks, int64_t cap, const QsaShapes& s, int32_t* ids,
                          void* stream, int64_t active_blocks, void* scratch, uint64_t scratch_bytes) {
    if (nq <= 0) return true;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R ||
        cap < qsa_selection_width(kTopkMaxCells, s) || !pooled || !dead || !q_idx || !steps || !ids) {
        return false;
    }
    const int64_t reach = (active_blocks > 0 && active_blocks < max_blocks) ? active_blocks : max_blocks;
    const uint64_t need = qsa_lsa_scratch_bytes(nq);
    if (!scratch || scratch_bytes < need) return false;
    uint8_t* base = static_cast<uint8_t*>(scratch);
    const auto al16 = [](uint64_t x) { return (x + 15ull) & ~15ull; };
    uint64_t* d_shortlist = reinterpret_cast<uint64_t*>(base);
    base += al16((uint64_t) nq * kLsaShortlistCap * sizeof(uint64_t));
    float* d_theta = reinterpret_cast<float*>(base);
    base += al16((uint64_t) nq * sizeof(float));
    int32_t* d_cnt = reinterpret_cast<int32_t*>(base);
    base += al16((uint64_t) nq * sizeof(int32_t));
    int32_t* d_fail = reinterpret_cast<int32_t*>(base);

    cudaStream_t st = (cudaStream_t) stream;
    const bool exact = qsa_lsa_exact_mode();
    const int target_cands = exact ? 1024 : 896;

    k_qsa_sample_threshold<<<(unsigned) nq, 256, 0, st>>>(
        pooled, q_idx, steps, max_blocks, target_cands, d_theta, d_cnt, d_fail);
    {
        const dim3 grid((unsigned) ((reach + 255) / 256), (unsigned) nq);
        k_qsa_fp32_shortlist<<<grid, 256, 0, st>>>(
            pooled, dead, q_idx, steps, nq, max_blocks, reach, d_theta, d_shortlist, d_cnt);
    }
    if (exact || true) {
        // Always sort winning block IDs ascending & 4-aligned so QsaAttnEngine sparse prefill / verify-union stay exact.
        k_qsa_radix64_expand<true><<<(unsigned) nq, 256, 0, st>>>(d_shortlist, d_cnt, steps, cap, ids, d_fail);
    }
    k_qsa_lsa_fallback<<<(unsigned) nq, 256, 0, st>>>(pooled, dead, q_idx, steps, max_blocks, cap, d_fail, ids);

    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_block_select_lsa: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

// =================================================================================================
// Opt-in Semantic Mutual-NN Ward Clustering (0B spills: s_cand aliased with s_out_idx in LDS!)
// =================================================================================================
namespace {

std::atomic<int> g_ward_lsa_override{-1};

__global__ void __launch_bounds__(128)
k_qsa_ward_cluster_window(const float* __restrict__ ix_pooled, int win0, int n_wins,
                          const int32_t* __restrict__ d_step_opt, QsaWardState st) {
    const int win = win0 + (int) blockIdx.x;
    if (win < 0 || win >= st.max_wins) return;
    if (d_step_opt != nullptr) {
        const int n_bid = d_step_opt[kStepNBid];
        const int want_wins = (n_bid >= kWardWinBlocks + kWardExactTailBlocks)
                                  ? ((n_bid - kWardExactTailBlocks) / kWardWinBlocks)
                                  : 0;
        if (win >= want_wins) return;
    }
    if (win < *st.clustered_wins) return;

    __shared__ uint16_t s_key[kWardWinBlocks][IDX_DIM];
    __shared__ float s_norm2[kWardWinBlocks];
    __shared__ int32_t s_mem[kWardWinBlocks][kWardMaxMembers];
    __shared__ uint8_t s_cnt[kWardWinBlocks];
    __shared__ uint8_t s_alive[kWardWinBlocks];
    __shared__ uint8_t s_pin[kWardWinBlocks];
    __shared__ int16_t s_nn[kWardWinBlocks];
    __shared__ float s_nn_cost[kWardWinBlocks];
    __shared__ uint8_t s_merge[kWardWinBlocks];
    // Reused across clustering (cand[]) and compaction (out_idx[]): eliminates 528B private stack spill!
    __shared__ int s_scratch_idx[kWardWinBlocks];
    __shared__ int s_active;

    const int i = threadIdx.x;
    const int b_base = win * kWardWinBlocks;

    const float* src = ix_pooled + (size_t) (b_base + i) * IDX_DIM;
    float n2 = 0.0f;
    for (int d = 0; d < IDX_DIM; ++d) {
        const uint16_t h = pm::f32_to_bf16_rn(src[d]);
        s_key[i][d] = h;
        const float v = pm::bf16_to_f32(h);
        n2 = fmaf(v, v, n2);
    }
    s_norm2[i] = n2;
    s_mem[i][0] = b_base + i;
    for (int m = 1; m < kWardMaxMembers; ++m) s_mem[i][m] = -1;
    s_cnt[i] = 1;
    s_alive[i] = 1;
    s_pin[i] = (win == 0 && i < kWardSinkBlocks) ? 1 : 0;
    if (i == 0) s_active = kWardWinBlocks;
    __syncthreads();

    for (int iter = 0; iter < kWardWinBlocks && s_active > kWardCentroids; ++iter) {
        int best_j = -1;
        float best_cost = FLT_MAX;
        if (s_alive[i] && !s_pin[i] && s_cnt[i] < kWardMaxMembers) {
            const float ni = (float) s_cnt[i];
            const float n2i = s_norm2[i];
            for (int j = 0; j < kWardWinBlocks; ++j) {
                if (j == i || !s_alive[j] || s_pin[j]) continue;
                const int sum_n = (int) s_cnt[i] + (int) s_cnt[j];
                if (sum_n > kWardMaxMembers) continue;
                float dot = 0.0f;
#pragma unroll 4
                for (int d = 0; d < IDX_DIM; ++d) {
                    dot = fmaf(pm::bf16_to_f32(s_key[i][d]), pm::bf16_to_f32(s_key[j][d]), dot);
                }
                const float dist2 = fmaxf(0.0f, n2i + s_norm2[j] - 2.0f * dot);
                const float cost = (ni * (float) s_cnt[j] / (float) sum_n) * dist2;
                if (cost < best_cost || (cost == best_cost && (best_j < 0 || j < best_j))) {
                    best_cost = cost;
                    best_j = j;
                }
            }
        }
        s_nn[i] = (int16_t) best_j;
        s_nn_cost[i] = best_cost;
        s_merge[i] = 0;
        __syncthreads();

        if (i == 0) {
            const int need = s_active - kWardCentroids;
            int nc = 0;
            for (int a = 0; a < kWardWinBlocks; ++a) {
                const int b = (int) s_nn[a];
                if (b > a && s_alive[a] && s_alive[b] && (int) s_nn[b] == a) {
                    s_scratch_idx[nc++] = a;
                }
            }
            if (nc == 0) {
                int ga = -1;
                float gc = FLT_MAX;
                for (int a = 0; a < kWardWinBlocks; ++a) {
                    if (s_alive[a] && s_nn[a] >= 0 && s_nn_cost[a] < gc) {
                        gc = s_nn_cost[a];
                        ga = a;
                    }
                }
                if (ga >= 0) { s_merge[ga] = 1; s_active -= 1; }
                else { s_active = kWardCentroids; }
            } else if (nc <= need) {
                for (int k = 0; k < nc; ++k) s_merge[s_scratch_idx[k]] = 1;
                s_active -= nc;
            } else {
                for (int k = 0; k < need; ++k) {
                    int bi = k;
                    for (int m = k + 1; m < nc; ++m) {
                        if (s_nn_cost[s_scratch_idx[m]] < s_nn_cost[s_scratch_idx[bi]]) bi = m;
                    }
                    const int tmp = s_scratch_idx[k];
                    s_scratch_idx[k] = s_scratch_idx[bi];
                    s_scratch_idx[bi] = tmp;
                    s_merge[s_scratch_idx[k]] = 1;
                }
                s_active -= need;
            }
        }
        __syncthreads();

        if (s_merge[i]) {
            const int j = (int) s_nn[i];
            const int ni = (int) s_cnt[i], nj = (int) s_cnt[j], nt = ni + nj;
            const float wi = (float) ni / (float) nt, wj = (float) nj / (float) nt;
            float new_n2 = 0.0f;
            for (int d = 0; d < IDX_DIM; ++d) {
                const float v = wi * pm::bf16_to_f32(s_key[i][d]) + wj * pm::bf16_to_f32(s_key[j][d]);
                const uint16_t h = pm::f32_to_bf16_rn(v);
                s_key[i][d] = h;
                const float vh = pm::bf16_to_f32(h);
                new_n2 = fmaf(vh, vh, new_n2);
            }
            s_norm2[i] = new_n2;
            for (int m = 0; m < nj && (ni + m) < kWardMaxMembers; ++m) s_mem[i][ni + m] = s_mem[j][m];
            s_cnt[i] = (uint8_t) nt;
            s_alive[j] = 0;
        }
        __syncthreads();
    }

    if (i == 0) {
        int out_c = 0;
        for (int a = 0; a < kWardWinBlocks; ++a)
            s_scratch_idx[a] = (s_alive[a] && out_c < kWardCentroids) ? out_c++ : -1;
    }
    __syncthreads();

    const int oc = s_scratch_idx[i];
    if (oc >= 0) {
        const size_t gid = (size_t) win * kWardCentroids + (size_t) oc;
        uint16_t* dst_k = st.centroids + gid * IDX_DIM;
        for (int d = 0; d < IDX_DIM; ++d) dst_k[d] = s_key[i][d];
        int32_t* dst_m = st.members + gid * kWardMaxMembers;
        for (int m = 0; m < kWardMaxMembers; ++m) dst_m[m] = s_mem[i][m];
        st.member_cnt[gid] = s_cnt[i];
    }
}

__global__ void __launch_bounds__(32)
k_qsa_ward_advance_wins(int lim, const int32_t* __restrict__ d_step_opt, QsaWardState st) {
    if (threadIdx.x != 0) return;
    int want = lim;
    if (d_step_opt != nullptr) {
        const int n_bid = d_step_opt[kStepNBid];
        want = (n_bid >= kWardWinBlocks + kWardExactTailBlocks)
                   ? ((n_bid - kWardExactTailBlocks) / kWardWinBlocks)
                   : 0;
        if (want > st.max_wins) want = st.max_wins;
    }
    if (want > *st.clustered_wins) *st.clustered_wins = want;
}

__global__ void __launch_bounds__(256)
k_qsa_ward_score_items(QsaWardState ward, const float* __restrict__ ix_pooled, const float* __restrict__ dead,
                       const float* __restrict__ q_idx, const int32_t* __restrict__ steps,
                       int64_t nq, int64_t max_blocks, int64_t item_stride,
                       float* __restrict__ item_scores) {
    const int64_t qi = blockIdx.y;
    if (qi >= nq) return;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    if (n_kv <= width) return;

    const int cw_all = *ward.clustered_wins;
    const int cw_q = (int) ((n_bid >= kWardWinBlocks + kWardExactTailBlocks)
                                ? ((n_bid - kWardExactTailBlocks) / kWardWinBlocks)
                                : 0);
    const int cw = cw_all < cw_q ? cw_all : cw_q;
    const int64_t n_cent = (int64_t) cw * kWardCentroids;
    const int64_t b_exact0 = (int64_t) cw * kWardWinBlocks;
    const int64_t n_items = n_cent + (n_bid + 1) - b_exact0;

    const int64_t idx = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    if (idx >= n_items || idx >= item_stride) return;
    const int lane = threadIdx.x & 31;

    float4 k4;
    bool is_tail_boost = false;
    if (idx < n_cent) {
        const uint2 ck = *reinterpret_cast<const uint2*>(ward.centroids + idx * IDX_DIM + lane * 4);
        const float2 a = pm::bf16x2_to_f32x2(ck.x);
        const float2 b = pm::bf16x2_to_f32x2(ck.y);
        k4 = make_float4(a.x, a.y, b.x, b.y);
    } else {
        const int64_t b = b_exact0 + (idx - n_cent);
        if (b >= max_blocks) return;
        const float* key = (b == n_bid) ? dead : (ix_pooled + b * IDX_DIM);
        k4 = *reinterpret_cast<const float4*>(key + lane * 4);
        is_tail_boost = (b == n_bid && (n_kv % R) != 0);
    }

    const float* qb = q_idx + qi * IDX_HEADS * IDX_DIM + lane * 4;
    float score = pm::index_dot4_head_ptr(k4, qb, IDX_DIM);
    if (lane == 0) {
        if (is_tail_boost) score += 1e9f;
        item_scores[qi * item_stride + idx] = score;
    }
}

constexpr int kWardTkT = 512;
constexpr int kWardTkWarps = kWardTkT / 32;
constexpr int kWardTkBins = 4096;
constexpr int kWardTkMaxCand = 2048;
constexpr int kWardTkMaxWin = 1024;

union WardTkSmem {
    int hist[kWardTkBins];
    struct {
        uint32_t ckey[kWardTkMaxCand];
        int32_t  cidx[kWardTkMaxCand];
    } c;
};

__device__ __forceinline__ void ward_emit_item(const QsaWardState& ward, int64_t idx, int take, int64_t n_cent,
                                               int64_t b_exact0, int64_t n_bid, int w_tail, int cap,
                                               int& wpos, int32_t* out) {
    if (idx < n_cent) {
        const int mc = (int) ward.member_cnt[idx];
        const int32_t* mem = ward.members + idx * kWardMaxMembers;
        int rem = take;
        for (int m = 0; m < mc && rem > 0; ++m) {
            const int64_t b = mem[m];
            if (b < 0) continue;
            const int cw_b = (b < n_bid) ? R : w_tail;
            const int tk = rem < cw_b ? rem : cw_b;
            for (int c = 0; c < tk && wpos < cap; ++c) out[wpos++] = (int32_t) (b * R + c);
            rem -= tk;
        }
    } else {
        const int64_t b = b_exact0 + (idx - n_cent);
        for (int c = 0; c < take && wpos < cap; ++c) out[wpos++] = (int32_t) (b * R + c);
    }
}

__global__ void __launch_bounds__(kWardTkT, 2)
k_qsa_ward_topk_expand(QsaWardState ward, const float* __restrict__ item_scores,
                       const int32_t* __restrict__ steps,
                       int64_t item_stride, int64_t cap, int32_t* __restrict__ ids) {
    __shared__ __align__(16) WardTkSmem U;
    __shared__ int32_t s_win_idx[kWardTkMaxWin];
    __shared__ int32_t s_win_tk[kWardTkMaxWin];
    __shared__ int s_h2[256];
    __shared__ int s_wscan[kWardTkWarps];
    __shared__ int s_d0, s_above0, s_eq0, s_n_win, s_n_cand, s_digit, s_above;

    const int64_t qi = blockIdx.x;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid];
    const int width = (int) st[kStepWidth];
    int32_t* out = ids + qi * cap;

    if (n_kv <= width) {
        for (int64_t j = t; j < n_kv; j += kWardTkT) out[j] = (int32_t) j;
        return;
    }

    const int cw_all = *ward.clustered_wins;
    const int cw_q = (int) ((n_bid >= kWardWinBlocks + kWardExactTailBlocks)
                                ? ((n_bid - kWardExactTailBlocks) / kWardWinBlocks)
                                : 0);
    const int cw = cw_all < cw_q ? cw_all : cw_q;
    const int64_t n_cent = (int64_t) cw * kWardCentroids;
    const int64_t b_exact0 = (int64_t) cw * kWardWinBlocks;
    const int64_t n_items_raw = n_cent + ((n_bid + 1) - b_exact0);
    const int64_t n_items = n_items_raw < item_stride ? n_items_raw : item_stride;
    const int w_tail = (int) (n_kv - n_bid * R);

    auto item_weight = [&](int64_t idx) -> int {
        if (idx < n_cent) return (int) ward.member_cnt[idx] * R;
        const int64_t b = b_exact0 + (idx - n_cent);
        return b < n_bid ? R : w_tail;
    };

    auto refine_3pass = [&](uint32_t d0, int above0, uint32_t& thr_out, int& eq_out, auto&& accum_fn) {
        uint32_t prefix = d0 << 20;
        int above = above0;
        constexpr int shifts[3] = {12, 4, 0};
        constexpr uint32_t masks[3] = {0xffu, 0xffu, 0x0fu};
        constexpr uint32_t hmasks[3] = {0xfff00000u, 0xfffff000u, 0xfffffff0u};
#pragma unroll
        for (int pass = 0; pass < 3; ++pass) {
            if (t < 256) s_h2[t] = 0;
            __syncthreads();
            accum_fn(shifts[pass], masks[pass], hmasks[pass], prefix, s_h2);
            __syncthreads();
            if (t == 0) {
                int cum = above, d = (int) masks[pass];
                for (; d > 0; --d) {
                    if (cum + s_h2[d] >= width) break;
                    cum += s_h2[d];
                }
                s_digit = d; s_above = cum;
            }
            __syncthreads();
            prefix |= ((uint32_t) s_digit << shifts[pass]);
            above = s_above;
            __syncthreads();
        }
        thr_out = prefix;
        eq_out = width - above;
    };

    const float* sc = item_scores + qi * item_stride;
#pragma unroll
    for (int i = t; i < kWardTkBins; i += kWardTkT) U.hist[i] = 0;
    __syncthreads();
    for (int64_t i = t; i < n_items; i += kWardTkT) {
        const int w = item_weight(i);
        if (w > 0) atomicAdd(&U.hist[pm::qsa_order_key(sc[i]) >> 20], w);
    }
    __syncthreads();

    int local = 0;
    const int base_desc = (kWardTkBins - 1) - 8 * t;
#pragma unroll
    for (int j = 0; j < 8; ++j) local += U.hist[base_desc - j];
    const int before_t = pm::block_excl_scan<kWardTkT>(local, s_wscan);
    const int after_t = before_t + local;
    if (before_t < width && (after_t >= width || t == kWardTkT - 1)) {
        int cum = before_t, found = base_desc - 7, found_before = cum, found_cnt = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int bin = base_desc - j;
            const int cnt = U.hist[bin];
            if (cum + cnt >= width) { found = bin; found_before = cum; found_cnt = cnt; break; }
            cum += cnt;
        }
        s_d0 = found; s_above0 = found_before; s_eq0 = found_cnt;
    }
    __syncthreads();

    const uint32_t d0 = (uint32_t) s_d0;
    const int above0 = s_above0, eq0 = s_eq0;

    if (eq0 <= kWardTkMaxCand * R) {
        if (t == 0) { s_n_win = 0; s_n_cand = 0; }
        __syncthreads();
        for (int64_t i = t; i < n_items; i += kWardTkT) {
            const int w = item_weight(i);
            if (w <= 0) continue;
            const uint32_t k = pm::qsa_order_key(sc[i]);
            const uint32_t hi = k >> 20;
            if (hi > d0) {
                const int p = atomicAdd(&s_n_win, 1);
                if (p < kWardTkMaxWin) { s_win_idx[p] = (int32_t) i; s_win_tk[p] = w; }
            } else if (hi == d0) {
                const int p = atomicAdd(&s_n_cand, 1);
                if (p < kWardTkMaxCand) { U.c.ckey[p] = k; U.c.cidx[p] = (int32_t) i; }
            }
        }
        __syncthreads();
        const int n_cand = s_n_cand;
        if (n_cand <= kWardTkMaxCand && s_n_win <= kWardTkMaxWin) {
            uint32_t thr = 0u;
            int eq_budget = 0;
            refine_3pass(d0, above0, thr, eq_budget, [&](int sh, uint32_t mk, uint32_t hmk, uint32_t prefix, int* h) {
                for (int i = t; i < n_cand; i += kWardTkT) {
                    const uint32_t k = U.c.ckey[i];
                    if ((k & hmk) == prefix) atomicAdd(&h[(k >> sh) & mk], item_weight(U.c.cidx[i]));
                }
            });
            for (int i = t; i < n_cand; i += kWardTkT) {
                if (U.c.ckey[i] > thr) {
                    const int p = atomicAdd(&s_n_win, 1);
                    if (p < kWardTkMaxWin) { s_win_idx[p] = U.c.cidx[i]; s_win_tk[p] = item_weight(U.c.cidx[i]); }
                }
            }
            __syncthreads();
            if (t == 0 && eq_budget > 0) {
                for (int i = 0; i < n_cand && eq_budget > 0; ++i) {
                    if (U.c.ckey[i] == thr) {
                        const int32_t idx = U.c.cidx[i];
                        const int w = item_weight(idx);
                        const int tk = eq_budget < w ? eq_budget : w;
                        const int p = s_n_win;
                        if (p < kWardTkMaxWin) { s_win_idx[p] = idx; s_win_tk[p] = tk; s_n_win = p + 1; }
                        eq_budget -= tk;
                    }
                }
            }
            __syncthreads();
            const int n_win = s_n_win < kWardTkMaxWin ? s_n_win : kWardTkMaxWin;
            const int per = (n_win + kWardTkT - 1) / kWardTkT;
            const int i0 = t * per;
            const int i1 = i0 + per < n_win ? i0 + per : n_win;
            int my_sel = 0;
            for (int i = i0; i < i1; ++i) my_sel += s_win_tk[i];
            int wpos = pm::block_excl_scan<kWardTkT>(my_sel, s_wscan);
            for (int i = i0; i < i1; ++i) {
                ward_emit_item(ward, (int64_t) s_win_idx[i], s_win_tk[i], n_cent, b_exact0, n_bid, w_tail, (int) cap, wpos, out);
            }
            return;
        }
    }

    uint32_t thr = 0u;
    int eq_budget = 0;
    refine_3pass(d0, above0, thr, eq_budget, [&](int sh, uint32_t mk, uint32_t hmk, uint32_t prefix, int* h) {
        for (int64_t i = t; i < n_items; i += kWardTkT) {
            const int w = item_weight(i);
            if (w <= 0) continue;
            const uint32_t k = pm::qsa_order_key(sc[i]);
            if ((k & hmk) == prefix) atomicAdd(&h[(k >> sh) & mk], w);
        }
    });
    const int64_t per = (n_items + kWardTkT - 1) / kWardTkT;
    const int64_t i0 = (int64_t) t * per;
    const int64_t i1 = (i0 + per < n_items) ? (i0 + per) : n_items;
    int gt = 0, eq = 0;
    for (int64_t i = i0; i < i1; ++i) {
        const int w = item_weight(i);
        if (w <= 0) continue;
        const uint32_t k = pm::qsa_order_key(sc[i]);
        if (k > thr) gt += w;
        else if (k == thr) eq += w;
    }
    const int eq_before = pm::block_excl_scan<kWardTkT>(eq, s_wscan);
    int my_eq = eq_budget - eq_before;
    if (my_eq < 0) my_eq = 0;
    if (my_eq > eq) my_eq = eq;
    int wpos = pm::block_excl_scan<kWardTkT>(gt + my_eq, s_wscan);
    int eq_left = my_eq;
    for (int64_t i = i0; i < i1; ++i) {
        const int w = item_weight(i);
        if (w <= 0) continue;
        const uint32_t k = pm::qsa_order_key(sc[i]);
        int take = 0;
        if (k > thr) take = w;
        else if (k == thr && eq_left > 0) {
            take = eq_left < w ? eq_left : w;
            eq_left -= take;
        }
        if (take > 0) ward_emit_item(ward, i, take, n_cent, b_exact0, n_bid, w_tail, (int) cap, wpos, out);
    }
}

}  // namespace

void qsa_ward_lsa_set(bool on) { g_ward_lsa_override.store(on ? 1 : 0, std::memory_order_release); }

bool qsa_ward_lsa_enabled() {
    if (lsa_env_truthy("STRATA_EXACT") || lsa_env_truthy("STRATA_Q4_ARCH_EXACT") ||
        lsa_env_truthy("STRATA_QSA_WARD_LSA_EXACT")) {
        return false;
    }
    const int ov = g_ward_lsa_override.load(std::memory_order_acquire);
    if (ov >= 0) return ov != 0;
    return lsa_env_truthy("STRATA_QSA_WARD_LSA");
}

uint64_t qsa_ward_state_bytes(int max_ctx) {
    const int max_pages = max_ctx / R;
    const int max_wins = max_pages / kWardWinBlocks;
    if (max_wins <= 0) return 64;
    const auto al16 = [](uint64_t x) { return (x + 15ull) & ~15ull; };
    const uint64_t n_cent = (uint64_t) max_wins * kWardCentroids;
    return al16(n_cent * IDX_DIM * sizeof(uint16_t)) +
           al16(n_cent * kWardMaxMembers * sizeof(int32_t)) +
           al16(n_cent * sizeof(uint8_t)) + 16ull;
}

bool qsa_ward_state_assign(int max_ctx, void* base, QsaWardState& out) {
    out = QsaWardState{};
    if (!base) return false;
    const int max_pages = max_ctx / R;
    const int max_wins = max_pages / kWardWinBlocks;
    out.max_wins = max_wins;
    if (max_wins <= 0) { out.clustered_wins = reinterpret_cast<int32_t*>(base); return true; }
    const auto al16 = [](uint64_t x) { return (x + 15ull) & ~15ull; };
    const uint64_t n_cent = (uint64_t) max_wins * kWardCentroids;
    uint8_t* p = static_cast<uint8_t*>(base);
    out.centroids = reinterpret_cast<uint16_t*>(p); p += al16(n_cent * IDX_DIM * sizeof(uint16_t));
    out.members = reinterpret_cast<int32_t*>(p);    p += al16(n_cent * kWardMaxMembers * sizeof(int32_t));
    out.member_cnt = p;                              p += al16(n_cent * sizeof(uint8_t));
    out.clustered_wins = reinterpret_cast<int32_t*>(p);
    return true;
}

void qsa_ward_state_reset(const QsaWardState& st, void* stream) {
    if (st.clustered_wins) cudaMemsetAsync(st.clustered_wins, 0, sizeof(int32_t), (cudaStream_t) stream);
}

void qsa_ward_cluster_range(const float* ix_pooled, int n_blocks_completed, const QsaWardState& st, void* stream) {
    if (!ix_pooled || !st.centroids || !st.clustered_wins || st.max_wins <= 0) return;
    const int want_wins = (n_blocks_completed >= kWardWinBlocks + kWardExactTailBlocks)
                              ? ((n_blocks_completed - kWardExactTailBlocks) / kWardWinBlocks)
                              : 0;
    const int lim = want_wins < st.max_wins ? want_wins : st.max_wins;
    if (lim <= 0) return;
    k_qsa_ward_cluster_window<<<(unsigned) lim, 128, 0, (cudaStream_t) stream>>>(ix_pooled, 0, lim, nullptr, st);
    k_qsa_ward_advance_wins<<<1, 32, 0, (cudaStream_t) stream>>>(lim, nullptr, st);
}

void qsa_ward_cluster_dev_step(const float* ix_pooled, const int32_t* d_step, const QsaWardState& st, void* stream) {
    if (!ix_pooled || !d_step || !st.centroids || !st.clustered_wins || st.max_wins <= 0) return;
    k_qsa_ward_cluster_window<<<(unsigned) st.max_wins, 128, 0, (cudaStream_t) stream>>>(
        ix_pooled, 0, st.max_wins, d_step, st);
    k_qsa_ward_advance_wins<<<1, 32, 0, (cudaStream_t) stream>>>(st.max_wins, d_step, st);
}

bool qsa_block_select_ward_lsa(const QsaWardState& ward, const float* ix_pooled, const float* dead,
                               const float* q_idx, const int32_t* steps, int64_t nq, int64_t max_blocks,
                               int64_t cap, const QsaShapes& s, int32_t* ids, void* stream,
                               int64_t active_blocks, void* scratch, uint64_t scratch_bytes) {
    if (nq <= 0) return true;
    if (!ward.centroids || !ward.clustered_wins || ward.max_wins <= 0 ||
        s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R ||
        cap < qsa_selection_width(kTopkMaxCells, s) || !ix_pooled || !dead || !q_idx || !steps || !ids) {
        return false;
    }
    const int64_t reach = (active_blocks > 0 && active_blocks < max_blocks) ? active_blocks : max_blocks;
    if (reach < kWardWinBlocks + kWardExactTailBlocks) return false;
    const int64_t est_wins = (reach - kWardExactTailBlocks) / kWardWinBlocks;
    const int64_t max_cent = est_wins * kWardCentroids;
    const int64_t item_stride = max_cent + (reach - est_wins * kWardWinBlocks) + 16;
    const auto al16 = [](uint64_t x) { return (x + 15ull) & ~15ull; };
    const uint64_t sc_bytes = al16((uint64_t) nq * (uint64_t) item_stride * sizeof(float));
    if (!scratch || scratch_bytes < sc_bytes) return false;
    float* d_sc = static_cast<float*>(scratch);
    cudaStream_t st = (cudaStream_t) stream;

    const dim3 gscore((unsigned) ((item_stride + 7) / 8), (unsigned) nq);
    k_qsa_ward_score_items<<<gscore, 256, 0, st>>>(
        ward, ix_pooled, dead, q_idx, steps, nq, max_blocks, item_stride, d_sc);
    k_qsa_ward_topk_expand<<<(unsigned) nq, kWardTkT, 0, st>>>(
        ward, d_sc, steps, item_stride, cap, ids);

    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_block_select_ward_lsa: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

}  // namespace strata::kernels
