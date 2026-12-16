// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// src/q4lite/q4_spec_sample_gpu.cuh - on-device Top-K / Top-P / Min-P filtering, sparse repetition/frequency/presence
// penalty application, and lossless Leviathan-Kalman-Matias point-mass speculative rejection sampling for Q4Engine + Q4Mtp / Q4Dflash2.
// Eliminates the N * V * 4 B (4..16 MiB/round) D2H logits copy and mid-round stream synchronize during sampled speculation.
#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <vector>

namespace strata::q4lite::gpu {

struct SpecPenEntry {
    int32_t tok;
    int32_t count;
};

struct SpecGpuSamplerWs {
    float* blk_val = nullptr;       // [16 * kNb * 64]
    int32_t* blk_idx = nullptr;     // [16 * kNb * 64]
    SpecPenEntry* d_pen = nullptr;  // [pen_cap]
    int32_t* d_win = nullptr;       // [32]: win[0..15], drop_toks[0..15]
    double* d_u = nullptr;          // [32]: u_acc[0..15], u_draw[0..15]
    int32_t* h_win = nullptr;       // persistent/pinned host staging for async H2D
    double* h_u = nullptr;          // persistent/pinned host staging for async H2D
    int32_t h_win_inline[32] = {};
    double h_u_inline[32] = {};
    size_t pen_cap = 0;
    bool owned = true;

    static constexpr int kNb = 64;
    static constexpr int kMaxK = 64;
    static constexpr int kMaxN = 16;
    static constexpr size_t kDefaultPenCap = 4096;

    static constexpr size_t host_stage_bytes() {
        return 256u + 256u;  // aligned h_win[32] (128B) + h_u[32] (256B)
    }

    void bind_host_stage(void* h_slab, size_t bytes) {
        if (h_slab && bytes >= host_stage_bytes()) {
            uint8_t* p = static_cast<uint8_t*>(h_slab);
            h_win = reinterpret_cast<int32_t*>(p);
            h_u = reinterpret_cast<double*>(p + 256u);
        } else {
            h_win = h_win_inline;
            h_u = h_u_inline;
        }
    }

    int32_t* win_stage() { return h_win ? h_win : h_win_inline; }
    double* u_stage() { return h_u ? h_u : h_u_inline; }

    static size_t align256(size_t x) { return (x + 255u) & ~size_t(255u); }

    static size_t slab_bytes(size_t cap = kDefaultPenCap) {
        const size_t n_cand = static_cast<size_t>(kMaxN) * kNb * kMaxK;
        return align256(n_cand * sizeof(float)) +
               align256(n_cand * sizeof(int32_t)) +
               align256(2 * kMaxN * sizeof(int32_t)) +
               align256(2 * kMaxN * sizeof(double)) +
               align256(cap * sizeof(SpecPenEntry));
    }

    bool bind_slab(void* slab, size_t bytes, size_t cap = kDefaultPenCap) {
        if (!slab || bytes < slab_bytes(cap)) return false;
        release();
        uint8_t* p = static_cast<uint8_t*>(slab);
        const size_t n_cand = static_cast<size_t>(kMaxN) * kNb * kMaxK;
        blk_val = reinterpret_cast<float*>(p); p += align256(n_cand * sizeof(float));
        blk_idx = reinterpret_cast<int32_t*>(p); p += align256(n_cand * sizeof(int32_t));
        d_win   = reinterpret_cast<int32_t*>(p); p += align256(2 * kMaxN * sizeof(int32_t));
        d_u     = reinterpret_cast<double*>(p);  p += align256(2 * kMaxN * sizeof(double));
        d_pen   = reinterpret_cast<SpecPenEntry*>(p);
        pen_cap = cap;
        owned   = false;
        return true;
    }

    bool ensure(size_t want_pen) {
        if (!owned) return blk_val != nullptr && want_pen <= pen_cap;
        if (!blk_val) {
            const size_t n_cand = static_cast<size_t>(kMaxN) * kNb * kMaxK;
            if (cudaMalloc(reinterpret_cast<void**>(&blk_val), n_cand * sizeof(float)) != cudaSuccess ||
                cudaMalloc(reinterpret_cast<void**>(&blk_idx), n_cand * sizeof(int32_t)) != cudaSuccess ||
                cudaMalloc(reinterpret_cast<void**>(&d_win), 2 * kMaxN * sizeof(int32_t)) != cudaSuccess ||
                cudaMalloc(reinterpret_cast<void**>(&d_u), 2 * kMaxN * sizeof(double)) != cudaSuccess) {
                release();
                return false;
            }
        }
        if (want_pen > pen_cap) {
            if (d_pen) { cudaFree(d_pen); d_pen = nullptr; pen_cap = 0; }
            const size_t cap = std::max<size_t>(want_pen, 512);
            if (cudaMalloc(reinterpret_cast<void**>(&d_pen), cap * sizeof(SpecPenEntry)) != cudaSuccess) return false;
            pen_cap = cap;
        }
        return true;
    }

    void release() {
        if (owned) {
            if (blk_val) cudaFree(blk_val);
            if (blk_idx) cudaFree(blk_idx);
            if (d_pen) cudaFree(d_pen);
            if (d_win) cudaFree(d_win);
            if (d_u) cudaFree(d_u);
        }
        blk_val = nullptr;
        blk_idx = nullptr;
        d_pen = nullptr;
        d_win = nullptr;
        d_u = nullptr;
        h_win = nullptr;
        h_u = nullptr;
        pen_cap = 0;
        owned = true;
    }
};

namespace detail {

__device__ __forceinline__ bool spec_better(float av, int ai, float bv, int bi) {
    return av > bv || (av == bv && ai < bi);
}

// Strict order-preserving IEEE-754 float -> uint32 mapping matching spec_better's float comparison.
// Canonicalizes -0.0f == +0.0f and maps NaN to 0 (below -inf) so NaNs never beat valid logits.
__device__ __forceinline__ uint32_t float_to_ordered_u32(float x) {
    if (isnan(x)) return 0u;
    if (x == 0.0f) x = 0.0f;
    const uint32_t u = __float_as_uint(x);
    const uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

__device__ __forceinline__ float spec_neg_inf() {
    return __uint_as_float(0xFF800000u);
}

// Parallel bitonic sort in LDS (sort_n in {32, 64, 128, 256}), descending by spec_better.
// All 256 CTA threads execute every __syncthreads() unconditionally.
__device__ __forceinline__ void bitonic_sort_desc_lds(float* s_v, int32_t* s_i, int sort_n, int tid) {
    for (int sz = 2; sz <= sort_n; sz <<= 1) {
        for (int stride = sz >> 1; stride > 0; stride >>= 1) {
            const int partner = tid ^ stride;
            if (tid < sort_n && partner > tid) {
                const bool desc = ((tid & sz) == 0);
                const float va = s_v[tid], vb = s_v[partner];
                const int32_t ia = s_i[tid], ib = s_i[partner];
                const bool do_swap = desc ? spec_better(vb, ib, va, ia) : spec_better(va, ia, vb, ib);
                if (do_swap) {
                    s_v[tid] = vb; s_i[tid] = ib;
                    s_v[partner] = va; s_i[partner] = ia;
                }
            }
            __syncthreads();
        }
    }
}

__device__ __forceinline__ float spec_apply_tok_pen(float x, int tok, const SpecPenEntry* __restrict__ pen, int n_pen,
                                                    const int32_t* __restrict__ win, int row, int drop_old,
                                                    const int32_t* __restrict__ drop_toks,
                                                    float pen_repeat, float pen_freq, float pen_present) {
    int cnt = 0;
    if (n_pen > 0) {
        int lo = 0, hi = n_pen - 1;
        while (lo <= hi) {
            const int mid = (lo + hi) >> 1;
            const int mt = pen[mid].tok;
            if (mt == tok) { cnt = pen[mid].count; break; }
            if (mt < tok) lo = mid + 1;
            else hi = mid - 1;
        }
    }
    // Row j sees drafts win[1..j] appended to seq, and drops up to j oldest tokens when pen_last_n > 0 is at capacity.
    for (int r = 0; r < row; ++r) {
        if (win[1 + r] == tok) ++cnt;
        if (r < drop_old && drop_toks && drop_toks[r] == tok) --cnt;
    }
    if (cnt <= 0) return x;
    if (pen_repeat != 1.0f) x = x > 0.0f ? (x / pen_repeat) : (x * pen_repeat);
    x -= pen_freq * static_cast<float>(cnt) + pen_present;
    return x;
}

__device__ __forceinline__ float spec_apply_tok_pen_tree(float x, int tok, const SpecPenEntry* __restrict__ pen, int n_pen,
                                                         const int32_t* __restrict__ win, const int32_t* __restrict__ d_anc,
                                                         int depth, int row, int drop_old, const int32_t* __restrict__ drop_toks,
                                                         float pen_repeat, float pen_freq, float pen_present) {
    int cnt = 0;
    if (n_pen > 0) {
        int lo = 0, hi = n_pen - 1;
        while (lo <= hi) {
            const int mid = (lo + hi) >> 1;
            const int mt = pen[mid].tok;
            if (mt == tok) { cnt = pen[mid].count; break; }
            if (mt < tok) lo = mid + 1;
            else hi = mid - 1;
        }
    }
    const int32_t* anc_row = d_anc + row * 16;
    for (int r = 1; r <= depth; ++r) {
        if (win[anc_row[r]] == tok) ++cnt;
    }
    const int ndrop = depth < drop_old ? depth : drop_old;
    if (drop_toks) {
        for (int r = 0; r < ndrop; ++r) {
            if (drop_toks[r] == tok) --cnt;
        }
    }
    if (cnt <= 0) return x;
    if (pen_repeat != 1.0f) x = x > 0.0f ? (x / pen_repeat) : (x * pen_repeat);
    x -= pen_freq * static_cast<float>(cnt) + pen_present;
    return x;
}

// Stage 1: grid (kNb, N), block 256.  Zero-spill exact Top-K (K <= 64) over each block's contiguous V-slice
// using an 11-bit order-preserving float radix histogram in LDS + parallel LDS bitonic sort.
// Output out_v/out_i[row, b, 0..K-1] is strictly sorted descending by spec_better (enabling O(K) 2-warp k-way merge in Stage 2).
template <bool IS_TREE, bool HAS_PEN>
static __global__ void __launch_bounds__(256) k_spec_block_topk_radix(
    const float* __restrict__ logits, int V, int K, int per_blk,
    const SpecPenEntry* __restrict__ pen, int n_pen,
    const int32_t* __restrict__ win, const int32_t* __restrict__ d_anc, const int32_t* __restrict__ d_depth, int drop_old,
    float pen_repeat, float pen_freq, float pen_present,
    float* __restrict__ out_v, int32_t* __restrict__ out_i) {
    __shared__ uint32_t s_hist[2048];
    __shared__ float s_gt_v[SpecGpuSamplerWs::kMaxK];
    __shared__ int32_t s_gt_i[SpecGpuSamplerWs::kMaxK];
    __shared__ float s_eq_v[256];
    __shared__ int32_t s_eq_i[256];
    __shared__ uint32_t s_wsum[8];
    __shared__ uint32_t s_out_cnt;
    __shared__ uint32_t s_eq_cnt;
    __shared__ uint32_t s_pivot_bin;
    __shared__ uint32_t s_n_gt;
    __shared__ uint32_t s_n_eq;
    __shared__ float s_tie_val;

    const int b = blockIdx.x, row = blockIdx.y, tid = threadIdx.x;
    const int lo = b * per_blk, hi = min(V, lo + per_blk);
    const int n_slice = hi - lo;
    const float* lg = logits + static_cast<size_t>(row) * V;
    const int32_t* drop_toks = win + SpecGpuSamplerWs::kMaxN;
    const int depth = (IS_TREE && HAS_PEN) ? d_depth[row] : 0;
    const size_t base = (static_cast<size_t>(row) * gridDim.x + b) * SpecGpuSamplerWs::kMaxK;
    const float kNegInf = spec_neg_inf();

    auto load_logit = [&](int idx) __attribute__((always_inline)) -> float {
        float x = lg[idx];
        if constexpr (HAS_PEN) {
            if constexpr (IS_TREE) {
                x = spec_apply_tok_pen_tree(x, idx, pen, n_pen, win, d_anc, depth, row, drop_old, drop_toks, pen_repeat, pen_freq, pen_present);
            } else {
                x = spec_apply_tok_pen(x, idx, pen, n_pen, win, row, drop_old, drop_toks, pen_repeat, pen_freq, pen_present);
            }
        }
        return x;
    };

    if (n_slice <= 0) {
        if (tid < K) { out_v[base + tid] = kNegInf; out_i[base + tid] = 0x7fffffff; }
        return;
    }

    // Fast path for K == 1 (greedy / T <= 0): single-pass warp + block max reduction, 1 barrier, 0 atomics.
    if (K == 1) {
        float bv = kNegInf;
        int32_t bi = 0x7fffffff;
        for (int idx = lo + tid; idx < hi; idx += 256) {
            const float x = load_logit(idx);
            if (spec_better(x, idx, bv, bi)) { bv = x; bi = idx; }
        }
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (spec_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        }
        if ((tid & 31) == 0) { s_eq_v[tid >> 5] = bv; s_eq_i[tid >> 5] = bi; }
        __syncthreads();
        if (tid < 32) {
            float gv = (tid < 8) ? s_eq_v[tid] : kNegInf;
            int32_t gi = (tid < 8) ? s_eq_i[tid] : 0x7fffffff;
#pragma unroll
            for (int off = 4; off >= 1; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, gv, off);
                const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, gi, off);
                if (spec_better(ov, oi, gv, gi)) { gv = ov; gi = oi; }
            }
            if (tid == 0) { out_v[base] = gv; out_i[base] = gi; }
        }
        return;
    }

    // Small slice fast path (tiny vocabs <= 256 elements/block): load once to LDS & bitonic sort.
    if (n_slice <= 256) {
        if (tid < n_slice) {
            const int idx = lo + tid;
            s_eq_v[tid] = load_logit(idx);
            s_eq_i[tid] = idx;
        } else {
            s_eq_v[tid] = kNegInf;
            s_eq_i[tid] = 0x7fffffff;
        }
        __syncthreads();
        bitonic_sort_desc_lds(s_eq_v, s_eq_i, 256, tid);
        if (tid < K) {
            out_v[base + tid] = s_eq_v[tid];
            out_i[base + tid] = s_eq_i[tid];
        }
        return;
    }

    // General exact 11-11-10 bit radix histogram selection (99.99% of LLM slices finish in pass 0!).
    if (tid == 0) { s_out_cnt = 0u; s_tie_val = kNegInf; }
    uint32_t match_val = 0u, match_mask = 0u;
    bool finished = false;

    for (int pass = 0; pass < 3; ++pass) {
        const int shift = (pass == 0) ? 21 : ((pass == 1) ? 10 : 0);
        const int nbins = (pass == 2) ? 1024 : 2048;
        const uint32_t bmask = static_cast<uint32_t>(nbins - 1);
        const int per_t = nbins >> 8;  // 8 for 2048 bins, 4 for 1024 bins

        for (int i = tid; i < nbins; i += 256) s_hist[i] = 0u;
        if (tid == 0) { s_eq_cnt = 0u; s_pivot_bin = 0u; s_n_gt = 0u; s_n_eq = 0u; }
        __syncthreads();

        for (int idx = lo + tid; idx < hi; idx += 256) {
            const float x = load_logit(idx);
            const uint32_t key = float_to_ordered_u32(x);
            if ((key & match_mask) == match_val) {
                atomicAdd(&s_hist[(key >> shift) & bmask], 1u);
            }
        }
        __syncthreads();

        // Parallel descending suffix-sum over bins [nbins-1 .. 0] to locate exact pivot_bin.
        const int b_hi = nbins - 1 - tid * per_t;
        uint32_t my_sum = 0u;
        for (int j = 0; j < per_t; ++j) my_sum += s_hist[b_hi - j];

        uint32_t my_incl = my_sum;
        const int lane = tid & 31;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, my_incl, off);
            if (lane >= off) my_incl += up;
        }
        if (lane == 31) s_wsum[tid >> 5] = my_incl;
        __syncthreads();

        if (tid < 32) {
            const uint32_t orig_ws = (tid < 8) ? s_wsum[tid] : 0u;
            uint32_t ws = orig_ws;
#pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, ws, off);
                if (lane >= off) ws += up;
            }
            if (tid < 8) s_wsum[tid] = ws - orig_ws;
        }
        __syncthreads();

        uint32_t excl = s_wsum[tid >> 5] + (my_incl - my_sum);
        const uint32_t need = static_cast<uint32_t>(K) - s_out_cnt;
        if (excl < need && excl + my_sum >= need) {
            for (int j = 0; j < per_t; ++j) {
                const uint32_t c = s_hist[b_hi - j];
                if (excl + c >= need) {
                    s_pivot_bin = static_cast<uint32_t>(b_hi - j);
                    s_n_gt = excl;
                    s_n_eq = c;
                    break;
                }
                excl += c;
            }
        }
        __syncthreads();

        const uint32_t pivot_bin = s_pivot_bin;
        const uint32_t gt_cnt = s_n_gt;
        const uint32_t eq_cnt = s_n_eq;

        if (eq_cnt <= 256u) {
            // Common fast path: collect both strictly-greater (guaranteed top-K) and pivot-bin items in ONE L1-cached pass!
            for (int idx = lo + tid; idx < hi; idx += 256) {
                const float x = load_logit(idx);
                const uint32_t key = float_to_ordered_u32(x);
                if ((key & match_mask) == match_val) {
                    const uint32_t bval = (key >> shift) & bmask;
                    if (bval > pivot_bin) {
                        const uint32_t p = atomicAdd(&s_out_cnt, 1u);
                        if (p < static_cast<uint32_t>(SpecGpuSamplerWs::kMaxK)) { s_gt_v[p] = x; s_gt_i[p] = idx; }
                    } else if (bval == pivot_bin) {
                        const uint32_t p = atomicAdd(&s_eq_cnt, 1u);
                        if (p < 256u) { s_eq_v[p] = x; s_eq_i[p] = idx; }
                    }
                }
            }
            __syncthreads();

            const uint32_t eq_n = s_eq_cnt;
            const int sort_n = (eq_n <= 32u) ? 32 : ((eq_n <= 64u) ? 64 : ((eq_n <= 128u) ? 128 : 256));
            if (tid >= static_cast<int>(eq_n) && tid < sort_n) {
                s_eq_v[tid] = kNegInf;
                s_eq_i[tid] = 0x7fffffff;
            }
            __syncthreads();
            bitonic_sort_desc_lds(s_eq_v, s_eq_i, sort_n, tid);

            const int cur_out = static_cast<int>(s_out_cnt);
            const int take = K - cur_out;
            if (tid < take) {
                s_gt_v[cur_out + tid] = s_eq_v[tid];
                s_gt_i[cur_out + tid] = s_eq_i[tid];
            }
            __syncthreads();
            if (tid == 0) s_out_cnt = static_cast<uint32_t>(K);
            __syncthreads();
            finished = true;
            break;
        }

        // Dense/tied pivot bucket (>256 elements share this bin): harvest guaranteed >pivot items, narrow prefix, continue.
        if (gt_cnt > 0u) {
            for (int idx = lo + tid; idx < hi; idx += 256) {
                const float x = load_logit(idx);
                const uint32_t key = float_to_ordered_u32(x);
                if ((key & match_mask) == match_val && ((key >> shift) & bmask) > pivot_bin) {
                    const uint32_t p = atomicAdd(&s_out_cnt, 1u);
                    if (p < static_cast<uint32_t>(SpecGpuSamplerWs::kMaxK)) { s_gt_v[p] = x; s_gt_i[p] = idx; }
                }
            }
            __syncthreads();
        }
        match_val |= (pivot_bin << shift);
        match_mask |= (bmask << shift);
    }

    // Degenerate tie fallback (>256 elements share exact same 32-bit float value `match_val`): smallest idx wins.
    if (!finished) {
        if (n_slice <= 4096) {
            if (tid < 128) s_hist[tid] = 0u;
            __syncthreads();
            for (int idx = lo + tid; idx < hi; idx += 256) {
                const float x = load_logit(idx);
                if (float_to_ordered_u32(x) == match_val) {
                    const int rel = idx - lo;
                    atomicOr(&s_hist[rel >> 5], 1u << (rel & 31));
                    s_tie_val = x;
                }
            }
            __syncthreads();
            if (tid == 0) {
                const float tv = s_tie_val;
                for (int w = 0; w < 128 && s_out_cnt < static_cast<uint32_t>(K); ++w) {
                    uint32_t bits = s_hist[w];
                    while (bits && s_out_cnt < static_cast<uint32_t>(K)) {
                        const int bit = __ffs(static_cast<int>(bits)) - 1;
                        bits &= (bits - 1u);
                        const uint32_t p = s_out_cnt++;
                        s_gt_v[p] = tv;
                        s_gt_i[p] = lo + (w << 5) + bit;
                    }
                }
            }
            __syncthreads();
        } else {
            if (tid == 0) {
                for (int idx = lo; idx < hi && s_out_cnt < static_cast<uint32_t>(K); ++idx) {
                    const float x = load_logit(idx);
                    if (float_to_ordered_u32(x) == match_val) {
                        const uint32_t p = s_out_cnt++;
                        s_gt_v[p] = x;
                        s_gt_i[p] = idx;
                    }
                }
            }
            __syncthreads();
        }
    }

    // Final exact descending sort of the K winners in s_gt[0..63] so Stage 2 receives sorted lists.
    if (tid >= static_cast<int>(s_out_cnt) && tid < SpecGpuSamplerWs::kMaxK) {
        s_gt_v[tid] = kNegInf;
        s_gt_i[tid] = 0x7fffffff;
    }
    __syncthreads();
    bitonic_sort_desc_lds(s_gt_v, s_gt_i, SpecGpuSamplerWs::kMaxK, tid);
    if (tid < K) {
        out_v[base + tid] = s_gt_v[tid];
        out_i[base + tid] = s_gt_i[tid];
    }
}

// Stage 2 (unified linear + tree): 1 CTA of 64 threads (2 warps, 1 thread per Stage-1 block b=0..63) performs a
// zero-spill k-way merge of the 64 sorted candidate lists and exact Leviathan-Kalman-Matias / tree rejection sampling.
template <bool IS_TREE>
static __global__ void __launch_bounds__(64) k_spec_merge_and_reject_impl(
    const float* __restrict__ blk_v, const int32_t* __restrict__ blk_i,
    int N, int nb, int K, float temp, float top_p, float min_p,
    const int32_t* __restrict__ win, const int32_t* __restrict__ d_parent, const double* __restrict__ u_rand,
    int32_t* __restrict__ d_win_slots, int32_t* __restrict__ d_keep, int32_t* __restrict__ d_argmax, int32_t* __restrict__ d_bonus_tok) {
    static_assert(SpecGpuSamplerWs::kNb == 64, "64-thread 2-warp k-way merge assumes kNb == 64");
    __shared__ float s_wv[2][2];
    __shared__ int32_t s_wi[2][2];
    __shared__ int32_t s_wb[2][2];
    __shared__ float top_val[SpecGpuSamplerWs::kMaxK];
    __shared__ int32_t top_idx[SpecGpuSamplerWs::kMaxK];
    __shared__ double s_pr[SpecGpuSamplerWs::kMaxK];
    __shared__ int s_cur;
    __shared__ int s_done;
    __shared__ int s_keep;
    __shared__ int s_next;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float kNegInf = spec_neg_inf();

    if (tid == 0) {
        s_cur = 0;
        s_done = 0;
        s_keep = 1;
        s_next = -1;
        if constexpr (IS_TREE) d_win_slots[0] = 0;
    }
    __syncthreads();

    const int total_cand = nb * SpecGpuSamplerWs::kMaxK;
    const int nd = N - 1;
    for (int step = 0; step < N; ++step) {
        if (s_done) break;
        const int row = IS_TREE ? s_cur : step;
        const size_t rbase = static_cast<size_t>(row) * total_cand;
        int pos = 0;
        float cur_v = (tid < nb && K > 0) ? blk_v[rbase + tid * SpecGpuSamplerWs::kMaxK] : kNegInf;
        int32_t cur_i = (tid < nb && K > 0) ? blk_i[rbase + tid * SpecGpuSamplerWs::kMaxK] : 0x7fffffff;

        for (int k = 0; k < K; ++k) {
            float wv = cur_v;
            int32_t wi = cur_i;
            int32_t wb = tid;
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
                const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
                const int32_t ob = __shfl_xor_sync(0xFFFFFFFFu, wb, off);
                if (spec_better(ov, oi, wv, wi)) { wv = ov; wi = oi; wb = ob; }
            }
            const int buf = k & 1;
            if (lane == 0) {
                s_wv[buf][warp] = wv;
                s_wi[buf][warp] = wi;
                s_wb[buf][warp] = wb;
            }
            __syncthreads();
            const bool pick0 = !spec_better(s_wv[buf][1], s_wi[buf][1], s_wv[buf][0], s_wi[buf][0]);
            const float gv = pick0 ? s_wv[buf][0] : s_wv[buf][1];
            const int32_t gi = pick0 ? s_wi[buf][0] : s_wi[buf][1];
            const int32_t gb = pick0 ? s_wb[buf][0] : s_wb[buf][1];
            if (tid == 0) {
                top_val[k] = gv;
                top_idx[k] = gi;
            }
            if (tid == gb) {
                ++pos;
                if (pos < K) {
                    cur_v = blk_v[rbase + tid * SpecGpuSamplerWs::kMaxK + pos];
                    cur_i = blk_i[rbase + tid * SpecGpuSamplerWs::kMaxK + pos];
                } else {
                    cur_v = kNegInf;
                    cur_i = 0x7fffffff;
                }
            }
        }

        if (tid == 0) {
            int n = 0;
            while (n < K && top_idx[n] >= 0 && top_idx[n] < 0x7fffffff) ++n;
            int cut = 1;
            double zc = 1.0;
            if (temp <= 0.0f || n <= 1) {
                s_pr[0] = 1.0;
                cut = 1;
            } else {
                double z = 0.0;
                const double inv_t = 1.0 / static_cast<double>(temp);
                for (int i = 0; i < n; ++i) {
                    s_pr[i] = exp((static_cast<double>(top_val[i]) - static_cast<double>(top_val[0])) * inv_t);
                    z += s_pr[i];
                }
                cut = n;
                if (min_p > 0.0f) {
                    int c2 = 1;
                    while (c2 < n && s_pr[c2] >= static_cast<double>(min_p)) ++c2;
                    if (c2 < cut) cut = c2;
                }
                if (top_p < 1.0f && z > 0.0) {
                    double acc = 0.0;
                    for (int i = 0; i < cut; ++i) {
                        acc += s_pr[i] / z;
                        if (acc >= static_cast<double>(top_p)) { cut = i + 1; break; }
                    }
                }
                zc = 0.0;
                for (int i = 0; i < cut; ++i) zc += s_pr[i];
                if constexpr (!IS_TREE) {
                    if (zc > 0.0) for (int i = 0; i < cut; ++i) s_pr[i] /= zc;
                }
            }

            if constexpr (!IS_TREE) {
                auto draw_residual = [&](double u_unit, int skip_tok) -> int32_t {
                    double z = 0.0;
                    for (int i = 0; i < cut; ++i) if (top_idx[i] != skip_tok) z += s_pr[i];
                    if (z <= 0.0) return top_idx[0];
                    double r = u_unit * z;
                    int32_t last = top_idx[0];
                    for (int i = 0; i < cut; ++i) {
                        if (top_idx[i] == skip_tok) continue;
                        last = top_idx[i];
                        r -= s_pr[i];
                        if (r <= 0.0) return top_idx[i];
                    }
                    return last;
                };

                if (row < nd) {
                    const int32_t draft_d = win[1 + row];
                    double pd = 0.0;
                    for (int i = 0; i < cut; ++i) if (top_idx[i] == draft_d) { pd = s_pr[i]; break; }
                    if (u_rand[row] < pd) {
                        d_argmax[row] = draft_d;
                        ++s_keep;
                    } else {
                        const int32_t drawn = draw_residual(u_rand[SpecGpuSamplerWs::kMaxN + row], draft_d);
                        d_argmax[row] = drawn;
                        s_next = drawn;
                        s_done = 1;
                    }
                } else {
                    const int32_t bonus = draw_residual(u_rand[SpecGpuSamplerWs::kMaxN + nd], -1);
                    d_argmax[nd] = bonus;
                    s_next = bonus;
                    s_done = 1;
                }
            } else {
                int32_t drawn = (n > 0) ? top_idx[0] : 0;
                if (temp > 0.0f && n > 1 && zc > 0.0) {
                    double u = u_rand[step];
                    if (u < 0.0) u = 0.0;
                    if (u > 0.9999999999999999) u = 0.9999999999999999;
                    double r = u * zc;
                    drawn = top_idx[cut - 1];
                    for (int i = 0; i < cut; ++i) {
                        r -= s_pr[i];
                        if (r <= 0.0) { drawn = top_idx[i]; break; }
                    }
                }
                if (d_argmax) d_argmax[row] = drawn;
                int matched = -1;
                for (int v = row + 1; v < N; ++v) {
                    if (d_parent[v] == row && win[v] == drawn) { matched = v; break; }
                }
                if (matched >= 0 && s_keep < N) {
                    d_win_slots[s_keep] = matched;
                    ++s_keep;
                    s_cur = matched;
                } else {
                    s_next = drawn;
                    s_done = 1;
                }
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        *d_keep = s_keep;
        if constexpr (IS_TREE) {
            if (d_bonus_tok) *d_bonus_tok = s_next;
            if (d_argmax) d_argmax[s_keep - 1] = s_next;
        } else {
            d_argmax[s_keep - 1] = s_next;
        }
    }
}

}  // namespace detail

// Stage-2-only linear rejection sampler consuming ws.blk_val / ws.blk_idx already populated by fused lm_head Stage-1
// (lm_head_s8t16_fused_stage1 or lm_head_cs_fused_stage1). Zero I.lg reads, zero Stage-1 kernel launch, zero allocs!
inline bool spec_sample_window_stage2_gpu(SpecGpuSamplerWs& ws, int N, const int* win,
                                          float temperature, int top_k, float top_p, float min_p,
                                          const double u_rand[32], int32_t* d_keep, int32_t* d_argmax,
                                          cudaStream_t s, int nb = SpecGpuSamplerWs::kNb) {
    if (N <= 0 || N > SpecGpuSamplerWs::kMaxN || nb <= 0 || nb > SpecGpuSamplerWs::kNb) return false;
    if (!ws.ensure(0)) return false;
    int32_t* win_pack = ws.win_stage();
    double* u_stage = ws.u_stage();
    std::fill_n(win_pack, 2 * SpecGpuSamplerWs::kMaxN, 0);
    for (int i = 0; i < N; ++i) win_pack[i] = win[i];
    for (int i = 0; i < 2 * SpecGpuSamplerWs::kMaxN; ++i) u_stage[i] = u_rand[i];
    if (cudaMemcpyAsync(ws.d_win, win_pack, 2 * SpecGpuSamplerWs::kMaxN * sizeof(int32_t), cudaMemcpyHostToDevice, s) != cudaSuccess) return false;
    if (cudaMemcpyAsync(ws.d_u, u_stage, 2 * SpecGpuSamplerWs::kMaxN * sizeof(double), cudaMemcpyHostToDevice, s) != cudaSuccess) return false;
    const int K = temperature <= 0.0f ? 1 : std::min(std::max(1, top_k), SpecGpuSamplerWs::kMaxK);
    detail::k_spec_merge_and_reject_impl<false><<<1, 64, 0, s>>>(
        ws.blk_val, ws.blk_idx, N, nb, K, temperature, top_p, min_p, ws.d_win, nullptr, ws.d_u,
        nullptr, d_keep, d_argmax, nullptr);
    return cudaGetLastError() == cudaSuccess;
}

// Stage-2-only tree rejection sampler consuming ws.blk_val / ws.blk_idx already populated by fused lm_head Stage-1.
// Zero I.lg reads, zero Stage-1 kernel launch, zero post-seal allocs!
inline bool spec_sample_tree_stage2_gpu(SpecGpuSamplerWs& ws, int N, const int* win, const int32_t* d_parent,
                                        float temperature, int top_k, float top_p, float min_p,
                                        const double u_rand[16], int32_t* d_win_slots, int32_t* d_keep,
                                        int32_t* d_argmax, int32_t* d_bonus_tok,
                                        cudaStream_t s, int nb = SpecGpuSamplerWs::kNb) {
    if (N <= 0 || N > SpecGpuSamplerWs::kMaxN || nb <= 0 || nb > SpecGpuSamplerWs::kNb) return false;
    if (!ws.ensure(0)) return false;
    int32_t* win_pack = ws.win_stage();
    double* u_stage = ws.u_stage();
    std::fill_n(win_pack, 2 * SpecGpuSamplerWs::kMaxN, 0);
    for (int i = 0; i < N; ++i) win_pack[i] = win[i];
    for (int i = 0; i < SpecGpuSamplerWs::kMaxN; ++i) u_stage[i] = u_rand[i];
    if (cudaMemcpyAsync(ws.d_win, win_pack, 2 * SpecGpuSamplerWs::kMaxN * sizeof(int32_t), cudaMemcpyHostToDevice, s) != cudaSuccess) return false;
    if (cudaMemcpyAsync(ws.d_u, u_stage, SpecGpuSamplerWs::kMaxN * sizeof(double), cudaMemcpyHostToDevice, s) != cudaSuccess) return false;
    const int K = temperature <= 0.0f ? 1 : std::min(std::max(1, top_k), SpecGpuSamplerWs::kMaxK);
    detail::k_spec_merge_and_reject_impl<true><<<1, 64, 0, s>>>(
        ws.blk_val, ws.blk_idx, N, nb, K, temperature, top_p, min_p, ws.d_win, d_parent, ws.d_u,
        d_win_slots, d_keep, d_argmax, d_bonus_tok);
    return cudaGetLastError() == cudaSuccess;
}

inline bool spec_sample_window_gpu(SpecGpuSamplerWs& ws, const float* d_logits, int V, int N, const int* win,
                                   float temperature, int top_k, float top_p, float min_p,
                                   bool has_pen, float pen_repeat, float pen_freq, float pen_present, int pen_last_n, int pen_from,
                                   const std::vector<int>& seq, std::vector<int>& scratch, std::vector<SpecPenEntry>& pen_host,
                                   const double u_rand[32], int32_t* d_keep, int32_t* d_argmax, cudaStream_t s) {
    pen_host.clear();
    const bool use_pen = has_pen && pen_last_n != 0;
    if (!d_logits) {
        if (use_pen) return false;
        return spec_sample_window_stage2_gpu(ws, N, win, temperature, top_k, top_p, min_p, u_rand, d_keep, d_argmax, s);
    }
    int32_t* win_pack = ws.win_stage();
    double* u_stage = ws.u_stage();
    std::fill_n(win_pack, 2 * SpecGpuSamplerWs::kMaxN, 0);
    for (int i = 0; i < N; ++i) win_pack[i] = win[i];
    for (int i = 0; i < 2 * SpecGpuSamplerWs::kMaxN; ++i) u_stage[i] = u_rand[i];
    int drop_old = 0;
    if (use_pen) {
        const int n = static_cast<int>(seq.size());
        int lo = pen_last_n < 0 ? 0 : std::max(0, n - pen_last_n);
        const int floor_lo = pen_from >= 0 ? std::min(pen_from, n) : 0;
        if (pen_from >= 0) lo = std::max(lo, floor_lo);
        scratch.clear();
        for (int i = lo; i < n; ++i)
            if (seq[i] >= 0 && seq[i] < V) scratch.push_back(seq[i]);
        std::sort(scratch.begin(), scratch.end());
        for (size_t a = 0; a < scratch.size();) {
            size_t b = a + 1;
            while (b < scratch.size() && scratch[b] == scratch[a]) ++b;
            pen_host.push_back(SpecPenEntry{static_cast<int32_t>(scratch[a]), static_cast<int32_t>(b - a)});
            a = b;
        }
        // Track tokens sliding out of [n + r - pen_last_n, n + r) as drafts r = 0..N-2 are appended.
        if (pen_last_n > 0) {
            for (int r = 0; r < N - 1; ++r) {
                const int old_lo = std::max(floor_lo, std::max(0, n + r - pen_last_n));
                const int new_lo = std::max(floor_lo, std::max(0, n + r + 1 - pen_last_n));
                win_pack[SpecGpuSamplerWs::kMaxN + r] = (new_lo > old_lo && old_lo < n) ? seq[old_lo] : -1;
            }
            drop_old = N - 1;
        }
    }
    if (!ws.ensure(pen_host.size())) return false;
    if (!pen_host.empty() && cudaMemcpyAsync(ws.d_pen, pen_host.data(), pen_host.size() * sizeof(SpecPenEntry), cudaMemcpyHostToDevice, s) != cudaSuccess) return false;
    if (cudaMemcpyAsync(ws.d_win, win_pack, 2 * SpecGpuSamplerWs::kMaxN * sizeof(int32_t), cudaMemcpyHostToDevice, s) != cudaSuccess) return false;
    if (cudaMemcpyAsync(ws.d_u, u_stage, 2 * SpecGpuSamplerWs::kMaxN * sizeof(double), cudaMemcpyHostToDevice, s) != cudaSuccess) return false;

    const int K = temperature <= 0.0f ? 1 : std::min(std::max(1, top_k), SpecGpuSamplerWs::kMaxK);
    const int nb = SpecGpuSamplerWs::kNb;
    const int per_blk = (V + nb - 1) / nb;
    if (use_pen) {
        detail::k_spec_block_topk_radix<false, true><<<dim3(nb, N), 256, 0, s>>>(
            d_logits, V, K, per_blk, pen_host.empty() ? nullptr : ws.d_pen, static_cast<int>(pen_host.size()),
            ws.d_win, nullptr, nullptr, drop_old, pen_repeat, pen_freq, pen_present, ws.blk_val, ws.blk_idx);
    } else {
        detail::k_spec_block_topk_radix<false, false><<<dim3(nb, N), 256, 0, s>>>(
            d_logits, V, K, per_blk, nullptr, 0,
            ws.d_win, nullptr, nullptr, 0, 1.0f, 0.0f, 0.0f, ws.blk_val, ws.blk_idx);
    }
    detail::k_spec_merge_and_reject_impl<false><<<1, 64, 0, s>>>(
        ws.blk_val, ws.blk_idx, N, nb, K, temperature, top_p, min_p, ws.d_win, nullptr, ws.d_u,
        nullptr, d_keep, d_argmax, nullptr);
    return cudaGetLastError() == cudaSuccess;
}

inline bool spec_sample_tree_gpu(SpecGpuSamplerWs& ws, const float* d_logits, int V, int N, const int* win,
                                 const int32_t* d_parent, const int32_t* d_anc, const int32_t* d_depth,
                                 float temperature, int top_k, float top_p, float min_p,
                                 bool has_pen, float pen_repeat, float pen_freq, float pen_present, int pen_last_n, int pen_from,
                                 const std::vector<int>& seq, std::vector<int>& scratch, std::vector<SpecPenEntry>& pen_host,
                                 const double u_rand[16], int32_t* d_win_slots, int32_t* d_keep,
                                 int32_t* d_argmax, int32_t* d_bonus_tok, cudaStream_t s) {
    pen_host.clear();
    const bool use_pen = has_pen && pen_last_n != 0;
    if (!d_logits) {
        if (use_pen) return false;
        return spec_sample_tree_stage2_gpu(ws, N, win, d_parent, temperature, top_k, top_p, min_p, u_rand,
                                           d_win_slots, d_keep, d_argmax, d_bonus_tok, s);
    }
    int32_t* win_pack = ws.win_stage();
    double* u_stage = ws.u_stage();
    std::fill_n(win_pack, 2 * SpecGpuSamplerWs::kMaxN, 0);
    for (int i = 0; i < N; ++i) win_pack[i] = win[i];
    for (int i = 0; i < SpecGpuSamplerWs::kMaxN; ++i) u_stage[i] = u_rand[i];
    int drop_old = 0;
    if (use_pen) {
        const int n = static_cast<int>(seq.size());
        int lo = pen_last_n < 0 ? 0 : std::max(0, n - pen_last_n);
        const int floor_lo = pen_from >= 0 ? std::min(pen_from, n) : 0;
        if (pen_from >= 0) lo = std::max(lo, floor_lo);
        scratch.clear();
        for (int i = lo; i < n; ++i)
            if (seq[i] >= 0 && seq[i] < V) scratch.push_back(seq[i]);
        std::sort(scratch.begin(), scratch.end());
        for (size_t a = 0; a < scratch.size();) {
            size_t b = a + 1;
            while (b < scratch.size() && scratch[b] == scratch[a]) ++b;
            pen_host.push_back(SpecPenEntry{static_cast<int32_t>(scratch[a]), static_cast<int32_t>(b - a)});
            a = b;
        }
        if (pen_last_n > 0) {
            for (int r = 0; r < N - 1; ++r) {
                const int old_lo = std::max(floor_lo, std::max(0, n + r - pen_last_n));
                const int new_lo = std::max(floor_lo, std::max(0, n + r + 1 - pen_last_n));
                win_pack[SpecGpuSamplerWs::kMaxN + r] = (new_lo > old_lo && old_lo < n) ? seq[old_lo] : -1;
            }
            drop_old = N - 1;
        }
    }
    if (!ws.ensure(pen_host.size())) return false;
    if (!pen_host.empty() && cudaMemcpyAsync(ws.d_pen, pen_host.data(), pen_host.size() * sizeof(SpecPenEntry), cudaMemcpyHostToDevice, s) != cudaSuccess) return false;
    if (cudaMemcpyAsync(ws.d_win, win_pack, 2 * SpecGpuSamplerWs::kMaxN * sizeof(int32_t), cudaMemcpyHostToDevice, s) != cudaSuccess) return false;
    if (cudaMemcpyAsync(ws.d_u, u_stage, SpecGpuSamplerWs::kMaxN * sizeof(double), cudaMemcpyHostToDevice, s) != cudaSuccess) return false;

    const int K = temperature <= 0.0f ? 1 : std::min(std::max(1, top_k), SpecGpuSamplerWs::kMaxK);
    const int nb = SpecGpuSamplerWs::kNb;
    const int per_blk = (V + nb - 1) / nb;
    if (use_pen) {
        detail::k_spec_block_topk_radix<true, true><<<dim3(nb, N), 256, 0, s>>>(
            d_logits, V, K, per_blk, pen_host.empty() ? nullptr : ws.d_pen, static_cast<int>(pen_host.size()),
            ws.d_win, d_anc, d_depth, drop_old, pen_repeat, pen_freq, pen_present, ws.blk_val, ws.blk_idx);
    } else {
        detail::k_spec_block_topk_radix<true, false><<<dim3(nb, N), 256, 0, s>>>(
            d_logits, V, K, per_blk, nullptr, 0,
            ws.d_win, d_anc, d_depth, 0, 1.0f, 0.0f, 0.0f, ws.blk_val, ws.blk_idx);
    }
    detail::k_spec_merge_and_reject_impl<true><<<1, 64, 0, s>>>(
        ws.blk_val, ws.blk_idx, N, nb, K, temperature, top_p, min_p, ws.d_win, d_parent, ws.d_u,
        d_win_slots, d_keep, d_argmax, d_bonus_tok);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace strata::q4lite::gpu
