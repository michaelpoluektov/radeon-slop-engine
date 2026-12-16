// src/q4lite/pm_opt_layout.cu - Sharded GPU TU for opt_layout.hpp (tile_layout_id = 2) consumers:
//   1. TILE_16x64_W32_SOA (S8_K_T16, code 16) QuantGemvEngine launchers (Q8_1, 1-slice I8, FP32, indexed, SwiGLU)
//   2. Exact Lossless Cauchy-Schwarz lm_head pruning pipeline (N = 1 greedy / top_k <= 64, 0 host syncs, 0 spills)
#include "q4_opt_layout.hpp"
#include "q4_hc.hpp"
#include "q4_lmhead_fused.cuh"
#include "q4/mem_pool.hpp"
#include "strata/kernels/pm/quant_gemv_engine.cuh"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace strata::q4lite::gpu {

namespace pm = strata::kernels::pm;

namespace {

inline size_t cs_align256(size_t n) { return (n + 255u) & ~size_t(255u); }

// ------------------------------------------------------------------------------------------------
// Lossless Cauchy-Schwarz lm_head Pruning Kernels (<= 48 VGPR, 0 spills, 0 host syncs)
// ------------------------------------------------------------------------------------------------

__global__ void __launch_bounds__(256)
k_cs_xnorm_init(const float* __restrict__ x, int D, float* __restrict__ meta_f, int32_t* __restrict__ meta_i) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    float s = 0.0f;
    for (int i = tid; i < D; i += 256) {
        const float v = x[i];
        s = fmaf(v, v, s);
    }
    s = pm::warp_sum_dpp(s);
    __shared__ float wsum[8];
    if (lane == 0) wsum[warp] = s;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += wsum[w];
        meta_f[0] = sqrtf(tot);
        meta_f[1] = -INFINITY;
        meta_i[0] = 0;
        meta_i[1] = 0;
    }
}

__device__ __forceinline__ float cs_q4_dot16(const uint2& pk, const float* __restrict__ sx) {
    float s = 0.0f;
    const uint32_t p0 = pk.x;
    const uint32_t p1 = pk.y;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const uint32_t byte0 = (p0 >> (8 * b)) & 0xFFu;
        const float q0_lo = static_cast<float>(static_cast<int>(byte0 & 0x0Fu) - 8);
        const float q0_hi = static_cast<float>(static_cast<int>(byte0 >> 4) - 8);
        s = fmaf(q0_lo, sx[b], s);
        s = fmaf(q0_hi, sx[b + 8], s);

        const uint32_t byte1 = (p1 >> (8 * b)) & 0xFFu;
        const float q1_lo = static_cast<float>(static_cast<int>(byte1 & 0x0Fu) - 8);
        const float q1_hi = static_cast<float>(static_cast<int>(byte1 >> 4) - 8);
        s = fmaf(q1_lo, sx[b + 4], s);
        s = fmaf(q1_hi, sx[b + 12], s);
    }
    return s;
}

// Streams Q4_G256 TILE_16x64_W32_SOA proxy (258 MiB, 100% coalesced 256B Wave32 NT loads) + FP16 err norms.
// Computes upper bound ub[i] = dot(w_hat_i, x) + e_i * ||x||_2, initializes out_lg[i] = -1e30f, and emits
// top-2 coarse candidates per 64-row CTA for exact seed threshold computation.
__global__ void __launch_bounds__(128)
k_cs_proxy_scan(const uint16_t* __restrict__ proxy_scales,
                const uint8_t* __restrict__ proxy_weights,
                const uint16_t* __restrict__ err_norms,
                int V, int D,
                const float* __restrict__ x,
                const float* __restrict__ meta_f,
                float* __restrict__ d_ub,
                float* __restrict__ out_lg,
                float* __restrict__ d_blk_val,
                int32_t* __restrict__ d_blk_id) {
    __shared__ float s_x[256];
    __shared__ float s_cv[8];
    __shared__ int32_t s_ci[8];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r = lane & 15;
    const int half = lane >> 4;
    const int m_tiles = (V + 15) >> 4;
    const int tm = static_cast<int>(blockIdx.x) * 4 + warp;
    const int nsb = D >> 8;
    const int kt = D >> 6;

    float acc = 0.0f;
#pragma unroll 1
    for (int sb = 0; sb < nsb; ++sb) {
        const float* xsb = x + static_cast<size_t>(sb) * 256;
        s_x[tid] = xsb[tid];
        s_x[tid + 128] = xsb[tid + 128];
        __syncthreads();

        if (tm < m_tiles) {
            const float sc = __half2float(__ushort_as_half(
                pm::ld_u16_a2<true>(reinterpret_cast<const uint8_t*>(proxy_scales + (static_cast<size_t>(tm) * nsb + sb) * 16 + r))));
            float sb_acc = 0.0f;
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const int tk = sb * 4 + g;
                const uint8_t* tile = proxy_weights + (static_cast<size_t>(tm) * kt + tk) * 512;
                const uint2 pk0 = pm::ld_u2<true>(reinterpret_cast<const uint2*>(tile + static_cast<size_t>(half) * 128 + r * 8));
                const uint2 pk1 = pm::ld_u2<true>(reinterpret_cast<const uint2*>(tile + static_cast<size_t>(2 + half) * 128 + r * 8));
                sb_acc += cs_q4_dot16(pk0, s_x + g * 64 + half * 16);
                sb_acc += cs_q4_dot16(pk1, s_x + g * 64 + (2 + half) * 16);
            }
            acc = fmaf(sc, sb_acc, acc);
        }
        __syncthreads();
    }

    acc += __shfl_xor_sync(pm::kFullMask, acc, 16);

    const int row = tm * 16 + r;
    const bool valid = (half == 0) && (row < V);
    const float x_norm = meta_f[0];
    if (valid) {
        const float en = __half2float(__ushort_as_half(
            pm::ld_u16_a2<true>(reinterpret_cast<const uint8_t*>(err_norms + row))));
        // Small 1e-4 * ||x||_2 FMA-ordering slack on top of opt_fp64_to_fp16_ceil(e_safe) guarantees 0 false prunes.
        d_ub[row] = fmaf(en, x_norm, acc) + 1e-4f * x_norm;
        if (out_lg) out_lg[row] = -1e30f;
    }

    // Extract top-2 coarse candidates across the 16 rows of this warp (lanes 0..15)
    float v1 = valid ? acc : -1e38f;
    int32_t id1 = valid ? row : -1;
    auto reduce16 = [](float& bv, int32_t& bi) {
#pragma unroll
        for (int off = 8; off >= 1; off >>= 1) {
            const float ov = __shfl_xor_sync(pm::kFullMask, bv, off);
            const int32_t oi = __shfl_xor_sync(pm::kFullMask, bi, off);
            if (ov > bv || (ov == bv && oi >= 0 && (bi < 0 || oi < bi))) {
                bv = ov;
                bi = oi;
            }
        }
    };
    float best1_v = v1;
    int32_t best1_i = id1;
    reduce16(best1_v, best1_i);

    float best2_v = (valid && row != best1_i) ? acc : -1e38f;
    int32_t best2_i = (valid && row != best1_i) ? row : -1;
    reduce16(best2_v, best2_i);

    if (lane == 0) {
        s_cv[warp * 2 + 0] = best1_v;
        s_ci[warp * 2 + 0] = best1_i;
        s_cv[warp * 2 + 1] = best2_v;
        s_ci[warp * 2 + 1] = best2_i;
    }
    __syncthreads();

    if (tid == 0) {
        float b1v = -1e38f, b2v = -1e38f;
        int32_t b1i = -1, b2i = -1;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float cv = s_cv[k];
            const int32_t ci = s_ci[k];
            if (ci < 0) continue;
            if (cv > b1v || (cv == b1v && (b1i < 0 || ci < b1i))) {
                b2v = b1v; b2i = b1i;
                b1v = cv;  b1i = ci;
            } else if (cv > b2v || (cv == b2v && (b2i < 0 || ci < b2i))) {
                b2v = cv;  b2i = ci;
            }
        }
        d_blk_val[static_cast<size_t>(blockIdx.x) * 2 + 0] = b1v;
        d_blk_id[static_cast<size_t>(blockIdx.x) * 2 + 0] = b1i;
        d_blk_val[static_cast<size_t>(blockIdx.x) * 2 + 1] = b2v;
        d_blk_id[static_cast<size_t>(blockIdx.x) * 2 + 1] = b2i;
    }
}

// Reduces per-CTA coarse candidates into up to S_coarse <= 64 distinct seed IDs + optional adaptive-vocab pins (<= 32).
__global__ void __launch_bounds__(256)
k_cs_pick_seeds(const float* __restrict__ d_blk_val,
                const int32_t* __restrict__ d_blk_id,
                int n_cand,
                const int32_t* __restrict__ opt_seed_ids,
                int opt_seed_n,
                int V,
                int s_coarse,
                int k_req,
                int32_t* __restrict__ d_seed_ids,
                int32_t* __restrict__ meta_i) {
    __shared__ float s_v[512];
    __shared__ int32_t s_id[512];
    __shared__ float w_v[8];
    __shared__ int32_t w_idx[8];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float b1v = -1e38f, b2v = -1e38f;
    int32_t b1i = -1, b2i = -1;
    for (int i = tid; i < n_cand; i += 256) {
        const int32_t ci = d_blk_id[i];
        if (ci < 0) continue;
        const float cv = d_blk_val[i];
        if (cv > b1v || (cv == b1v && (b1i < 0 || ci < b1i))) {
            b2v = b1v; b2i = b1i;
            b1v = cv;  b1i = ci;
        } else if (cv > b2v || (cv == b2v && (b2i < 0 || ci < b2i))) {
            b2v = cv;  b2i = ci;
        }
    }
    s_v[tid] = b1v;
    s_id[tid] = b1i;
    s_v[tid + 256] = b2v;
    s_id[tid + 256] = b2i;
    __syncthreads();

    int out_cnt = 0;
    const int max_c = min(s_coarse, 64);
    for (int iter = 0; iter < max_c; ++iter) {
        float lv = s_v[tid];
        int32_t lidx = tid;
        if (s_v[tid + 256] > lv) {
            lv = s_v[tid + 256];
            lidx = tid + 256;
        }
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            const float ov = __shfl_xor_sync(pm::kFullMask, lv, off);
            const int32_t oi = __shfl_xor_sync(pm::kFullMask, lidx, off);
            if (ov > lv || (ov == lv && oi < lidx)) {
                lv = ov;
                lidx = oi;
            }
        }
        if (lane == 0) {
            w_v[warp] = lv;
            w_idx[warp] = lidx;
        }
        __syncthreads();
        if (tid == 0) {
            float gv = w_v[0];
            int32_t gidx = w_idx[0];
#pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (w_v[w] > gv || (w_v[w] == gv && w_idx[w] < gidx)) {
                    gv = w_v[w];
                    gidx = w_idx[w];
                }
            }
            const int32_t chosen_id = s_id[gidx];
            if (chosen_id >= 0 && chosen_id < V) {
                d_seed_ids[out_cnt++] = chosen_id;
            }
            s_v[gidx] = -1e38f;
            s_id[gidx] = -1;
        }
        __syncthreads();
    }

    if (tid == 0) {
        // Optionally union top active adaptive-vocab pins (strictly deduplicated so tau_K uses distinct rows!)
        if (opt_seed_ids && opt_seed_n > 0) {
            const int lim = min(opt_seed_n, 32);
            for (int j = 0; j < lim && out_cnt < 96; ++j) {
                const int32_t id = opt_seed_ids[j];
                if (id < 0 || id >= V) continue;
                bool dup = false;
                for (int u = 0; u < out_cnt; ++u) {
                    if (d_seed_ids[u] == id) { dup = true; break; }
                }
                if (!dup) d_seed_ids[out_cnt++] = id;
            }
        }
        // Guarantee at least min(k_req, V) distinct seeds even on tiny synthetic vocabs
        const int need = min(max(1, k_req), V);
        for (int32_t id = 0; id < V && out_cnt < need && out_cnt < 96; ++id) {
            bool dup = false;
            for (int u = 0; u < out_cnt; ++u) {
                if (d_seed_ids[u] == id) { dup = true; break; }
            }
            if (!dup) d_seed_ids[out_cnt++] = id;
        }
        meta_i[0] = out_cnt;
    }
}

// Persistent warp-per-row exact S8_K / S8_K_T16 scorer (used for both seeds and surviving rows, 0 CPU syncs).
template <bool IS_T16, bool SCATTER_OUT>
__global__ void __launch_bounds__(128)
k_cs_score_rows_exact(const uint8_t* __restrict__ W, int total_rows, int D,
                      const int32_t* __restrict__ row_ids, const int32_t* __restrict__ d_count,
                      const float* __restrict__ x, float* __restrict__ out) {
    const int count = d_count[0];
    const int warp_gid = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    const int total_warps = static_cast<int>(gridDim.x) * 4;
    const int lane = static_cast<int>(threadIdx.x) & 31;

    for (int idx = warp_gid; idx < count; idx += total_warps) {
        const int row = row_ids[idx];
        if (row < 0 || row >= total_rows) continue;
        const float val = fused_detail::cs_exact_row_dot_f32<IS_T16>(W, total_rows, D, row, x, lane);
        if (lane == 0) {
            if constexpr (SCATTER_OUT) out[row] = val;
            else out[idx] = val;
        }
    }
}

// Computes exact K-th largest threshold tau_K from the <= 96 distinct exact seed scores (1 warp).
__global__ void __launch_bounds__(32)
k_cs_compute_tau(const float* __restrict__ d_seed_scores,
                 const int32_t* __restrict__ meta_i,
                 int k_req,
                 float* __restrict__ meta_f) {
    __shared__ float sc[96];
    if (threadIdx.x != 0) return;
    const int n = min(meta_i[0], 96);
    if (n <= 0) {
        meta_f[1] = -INFINITY;
        return;
    }
    for (int i = 0; i < n; ++i) {
        const float v = d_seed_scores[i];
        if (!isfinite(v)) {
            meta_f[1] = -INFINITY;  // Never prune on non-finite activations/weights
            return;
        }
        sc[i] = v;
    }
    const int k_eff = min(max(1, k_req), n);
    // Partial selection sort for top k_eff descending
    for (int i = 0; i < k_eff; ++i) {
        int best = i;
        for (int j = i + 1; j < n; ++j) {
            if (sc[j] > sc[best]) best = j;
        }
        const float tmp = sc[i];
        sc[i] = sc[best];
        sc[best] = tmp;
    }
    const float tau = sc[k_eff - 1];
    meta_f[1] = tau - 1e-5f * fmaxf(1.0f, fabsf(tau));
}

// Wave32 ballot-compacted survivor filter: keeps every row with ub[i] >= tau_K (or non-finite ub).
__global__ void __launch_bounds__(256)
k_cs_compact_survivors(const float* __restrict__ d_ub, int V,
                       const float* __restrict__ meta_f,
                       int32_t* __restrict__ d_surv_ids,
                       int32_t* __restrict__ meta_i) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const float tau = meta_f[1];
    const bool keep = (i < V) && (!isfinite(d_ub[i]) || d_ub[i] >= tau);
    const uint32_t mask = __ballot_sync(pm::kFullMask, keep);
    if (mask == 0u) return;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    int base = 0;
    if (lane == 0) {
        base = atomicAdd(&meta_i[1], __popc(mask));
    }
    base = __shfl_sync(pm::kFullMask, base, 0);
    if (keep) {
        const uint32_t lower = (lane == 0) ? 0u : ((1u << lane) - 1u);
        d_surv_ids[base + __popc(mask & lower)] = i;
    }
}

}  // namespace

// ------------------------------------------------------------------------------------------------
// S8_K_T16 GEMV Public Launchers
// ------------------------------------------------------------------------------------------------

void gemv_s8t16_q8_pre_halo(const uint8_t* W, int rows, int K,
                            const strata::ling32::gpu::Q8Blk* q8x, int N,
                            float* out, int out_stride, cudaStream_t s, int total_rows) {
    if (rows <= 0 || N <= 0 || (rows & 15) != 0 || (K & 255) != 0) return;
    const int tot = (total_rows > 0) ? total_rows : rows;
    const auto* xq = reinterpret_cast<const pm::Q8Block64*>(q8x);
    const int kt = K >> 6;
    if (rows < 1024 && kt >= 16) {
        const unsigned gx = static_cast<unsigned>(rows >> 4);
        if (N == 1) {
            pm::k_gemv_s8t16_q8_engine<4, 1, true><<<dim3(gx, 1u), 128, 0, s>>>(W, rows, tot, K, xq, 1, out, out_stride);
        } else if (N == 2) {
            pm::k_gemv_s8t16_q8_engine<4, 2, true><<<dim3(gx, 1u), 128, 0, s>>>(W, rows, tot, K, xq, 2, out, out_stride);
        } else {
            pm::k_gemv_s8t16_q8_engine<4, 4, true><<<dim3(gx, static_cast<unsigned>((N + 3) / 4)), 128, 0, s>>>(W, rows, tot, K, xq, N, out, out_stride);
        }
        return;
    }
    const unsigned gx = static_cast<unsigned>((rows + 63) / 64);
    if (N == 1) {
        pm::k_gemv_s8t16_q8_engine<1, 1, true><<<dim3(gx, 1u), 128, 0, s>>>(W, rows, tot, K, xq, 1, out, out_stride);
    } else if (N == 2) {
        pm::k_gemv_s8t16_q8_engine<1, 2, true><<<dim3(gx, 1u), 128, 0, s>>>(W, rows, tot, K, xq, 2, out, out_stride);
    } else if (N <= 4) {
        pm::k_gemv_s8t16_q8_engine<1, 4, true><<<dim3(gx, 1u), 128, 0, s>>>(W, rows, tot, K, xq, N, out, out_stride);
    } else if (N <= 8) {
        pm::k_gemv_s8t16_q8_engine<1, 4, true><<<dim3(gx, static_cast<unsigned>((N + 3) / 4)), 128, 0, s>>>(W, rows, tot, K, xq, N, out, out_stride);
    } else {
        pm::k_gemv_s8t16_q8_engine<1, 4, false><<<dim3(gx, static_cast<unsigned>((N + 3) / 4)), 128, 0, s>>>(W, rows, tot, K, xq, N, out, out_stride);
    }
}

void gemv_s8t16_q8_halo(const uint8_t* W, int rows, int K,
                        const float* x, int N,
                        float* out, int out_stride, cudaStream_t s, int total_rows) {
    if (rows <= 0 || N <= 0) return;
    if (!halo_dense_q8_ready() || N > 16 || N * (K >> 6) > halo_dense_q8_cap()) {
        gemv_s8t16_f32(W, rows, K, x, N, out, out_stride, s, total_rows);
        return;
    }
    strata::ling32::gpu::quant_q8(x, halo_dense_q8_buf(), N, K, false, s);
    gemv_s8t16_q8_pre_halo(W, rows, K, halo_dense_q8_buf(), N, out, out_stride, s, total_rows);
}

void gemv_s8t16_q8_idx_pre_halo(const uint8_t* W, const int32_t* row_ids,
                                int rows, int total_rows, int K,
                                const strata::ling32::gpu::Q8Blk* q8x, int N,
                                float* out, int out_stride, cudaStream_t s) {
    if (rows <= 0 || N <= 0) return;
    const auto* xq = reinterpret_cast<const pm::Q8Block64*>(q8x);
    const unsigned gx = static_cast<unsigned>((rows + 3) / 4);
    if (N == 1) {
        pm::k_gemv_s8t16_q8_idx_engine<1, true><<<dim3(gx, 1u), 128, 0, s>>>(W, row_ids, rows, total_rows, K, xq, 1, out, out_stride);
    } else if (N == 2) {
        pm::k_gemv_s8t16_q8_idx_engine<2, true><<<dim3(gx, 1u), 128, 0, s>>>(W, row_ids, rows, total_rows, K, xq, 2, out, out_stride);
    } else {
        pm::k_gemv_s8t16_q8_idx_engine<4, true><<<dim3(gx, static_cast<unsigned>((N + 3) / 4)), 128, 0, s>>>(W, row_ids, rows, total_rows, K, xq, N, out, out_stride);
    }
}

void gemv_s8t16_q8_idx_halo(const uint8_t* W, const int32_t* row_ids,
                            int rows, int total_rows, int K,
                            const float* x, int N,
                            float* out, int out_stride, cudaStream_t s,
                            strata::ling32::gpu::Q8Blk* q8_scratch) {
    if (rows <= 0 || N <= 0) return;
    strata::ling32::gpu::Q8Blk* q8buf = q8_scratch ? q8_scratch : halo_dense_q8_buf();
    const bool q8_ok = q8buf && (q8_scratch != nullptr || (N <= 16 && N * (K >> 6) <= halo_dense_q8_cap()));
    if (q8_ok && N <= 16) {
        strata::ling32::gpu::quant_q8(x, q8buf, N, K, false, s);
        gemv_s8t16_q8_idx_pre_halo(W, row_ids, rows, total_rows, K, q8buf, N, out, out_stride, s);
        return;
    }
    const unsigned gx = static_cast<unsigned>((rows + 3) / 4);
    if (N == 1) {
        pm::k_gemv_s8t16_f32_idx_engine<1, true><<<dim3(gx, 1u), 128, 0, s>>>(W, row_ids, rows, total_rows, K, x, 1, out, out_stride);
    } else {
        pm::k_gemv_s8t16_f32_idx_engine<4, false><<<dim3(gx, static_cast<unsigned>((N + 3) / 4)), 128, 0, s>>>(
            W, row_ids, rows, total_rows, K, x, N, out, out_stride);
    }
}

void gemv_s8t16_f32(const uint8_t* W, int rows, int K,
                    const float* x, int N,
                    float* out, int out_stride, cudaStream_t s, int total_rows) {
    if (rows <= 0 || N <= 0 || (rows & 15) != 0 || (K & 255) != 0) return;
    const int tot = (total_rows > 0) ? total_rows : rows;
    const unsigned gx = static_cast<unsigned>((rows + 63) / 64);
    if (N == 1) {
        pm::k_gemv_s8t16_f32_engine<1, true><<<dim3(gx, 1u), 128, 0, s>>>(W, rows, tot, K, x, 1, out, out_stride);
    } else if (N <= 4) {
        pm::k_gemv_s8t16_f32_engine<4, true><<<dim3(gx, 1u), 128, 0, s>>>(W, rows, tot, K, x, N, out, out_stride);
    } else {
        pm::k_gemv_s8t16_f32_engine<4, false><<<dim3(gx, static_cast<unsigned>((N + 3) / 4)), 128, 0, s>>>(W, rows, tot, K, x, N, out, out_stride);
    }
}

void gemv2_swiglu_s8t16_q8_halo(const uint8_t* Wg, const uint8_t* Wu,
                                int rows, int K,
                                const strata::ling32::gpu::Q8Blk* q8x, int N,
                                float* out, int out_stride, cudaStream_t s) {
    if (rows <= 0 || N <= 0 || (rows & 15) != 0 || (K & 255) != 0) return;
    const auto* xq = reinterpret_cast<const pm::Q8Block64*>(q8x);
    const unsigned gx = static_cast<unsigned>((rows + 63) / 64);
    if (N == 1) {
        pm::k_gemv2_swiglu_s8t16_q8_engine<1, true><<<dim3(gx, 1u), 128, 0, s>>>(Wg, Wu, rows, K, xq, 1, out, out_stride);
    } else if (N == 2) {
        pm::k_gemv2_swiglu_s8t16_q8_engine<2, true><<<dim3(gx, 1u), 128, 0, s>>>(Wg, Wu, rows, K, xq, 2, out, out_stride);
    } else if (N <= 4) {
        pm::k_gemv2_swiglu_s8t16_q8_engine<4, true><<<dim3(gx, 1u), 128, 0, s>>>(Wg, Wu, rows, K, xq, N, out, out_stride);
    } else {
        pm::k_gemv2_swiglu_s8t16_q8_engine<4, false><<<dim3(gx, static_cast<unsigned>((N + 3) / 4)), 128, 0, s>>>(Wg, Wu, rows, K, xq, N, out, out_stride);
    }
}

namespace detail {
void pm_launch_dense_dot4_s8t16(const uint8_t* W, int rows, int K,
                                const int8_t* x1, const float* xs, int N,
                                float* out, int out_stride, bool nt_loads, cudaStream_t s) {
    if (rows <= 0 || N <= 0 || (rows & 15) != 0 || (K & 255) != 0) return;
    const unsigned gx = static_cast<unsigned>((rows + 63) / 64);
    if (N <= 4) {
        pm::k_gemv_s8t16_i8_engine<4, true><<<dim3(gx, 1u), 128, 0, s>>>(W, rows, K, x1, xs, N, out, out_stride);
    } else if (nt_loads) {
        pm::k_gemv_s8t16_i8_engine<4, true><<<dim3(gx, static_cast<unsigned>((N + 3) / 4)), 128, 0, s>>>(W, rows, K, x1, xs, N, out, out_stride);
    } else {
        pm::k_gemv_s8t16_i8_engine<4, false><<<dim3(gx, static_cast<unsigned>((N + 3) / 4)), 128, 0, s>>>(W, rows, K, x1, xs, N, out, out_stride);
    }
}
}  // namespace detail

// ------------------------------------------------------------------------------------------------
// Lossless Cauchy-Schwarz lm_head Workspace & Pipeline
// ------------------------------------------------------------------------------------------------

bool lm_head_cs_enabled() {
    static const bool on = []() {
        const char* e = std::getenv("STRATA_LM_HEAD_CS");
        if (!e || !e[0]) return true;  // auto-enabled when metadata is present
        return e[0] != '0' && e[0] != 'f' && e[0] != 'F' && e[0] != 'n' && e[0] != 'N';
    }();
    return on;
}

bool lm_head_cs_alloc(LmHeadCsWs& ws, int vocab, std::string& err) {
    lm_head_cs_free(ws);
    if (vocab <= 0) return true;
    const int max_blocks = (vocab + 63) / 64;
    const size_t sz_ub = cs_align256(static_cast<size_t>(vocab) * sizeof(float));
    const size_t sz_surv = cs_align256(static_cast<size_t>(vocab) * sizeof(int32_t));
    const size_t sz_bv = cs_align256(static_cast<size_t>(max_blocks) * 2u * sizeof(float));
    const size_t sz_bi = cs_align256(static_cast<size_t>(max_blocks) * 2u * sizeof(int32_t));
    const size_t sz_seeds = cs_align256(128u * sizeof(int32_t));
    const size_t sz_sscores = cs_align256(128u * sizeof(float));
    const size_t sz_meta = 256u;
    const size_t total = sz_ub + sz_surv + sz_bv + sz_bi + sz_seeds + sz_sscores + sz_meta;

    void* ptr = nullptr;
    bool from_pool = false;
    if (global_pool().active()) {
        ptr = global_pool().alloc(ArenaKind::Scratch, total, 256, "lm_head_cs_ws", err);
        if (!ptr) return false;
        from_pool = true;
    } else {
        const cudaError_t ce = cudaMalloc(&ptr, total);
        if (ce != cudaSuccess || !ptr) {
            err = std::string("cudaMalloc (lm_head_cs_ws): ") + cudaGetErrorString(ce);
            return false;
        }
    }

    uint8_t* base = static_cast<uint8_t*>(ptr);
    size_t off = 0;
    ws.slab = ptr;
    ws.from_pool = from_pool;
    ws.vocab = vocab;
    ws.max_blocks = max_blocks;
    ws.d_ub = reinterpret_cast<float*>(base + off);           off += sz_ub;
    ws.d_surv_ids = reinterpret_cast<int32_t*>(base + off);   off += sz_surv;
    ws.d_blk_val = reinterpret_cast<float*>(base + off);      off += sz_bv;
    ws.d_blk_id = reinterpret_cast<int32_t*>(base + off);     off += sz_bi;
    ws.d_seed_ids = reinterpret_cast<int32_t*>(base + off);   off += sz_seeds;
    ws.d_seed_scores = reinterpret_cast<float*>(base + off);  off += sz_sscores;
    ws.d_meta_f = reinterpret_cast<float*>(base + off);
    ws.d_meta_i = reinterpret_cast<int32_t*>(base + off + 64u);
    return true;
}

void lm_head_cs_free(LmHeadCsWs& ws) {
    if (ws.slab) {
        if (ws.from_pool) {
            if (global_pool().active()) global_pool().free_slice(ArenaKind::Scratch, ws.slab);
        } else {
            (void)cudaFree(ws.slab);
        }
    }
    ws = LmHeadCsWs{};
}

void lm_head_cs_forward(const LmHeadCsWs& ws,
                        const uint8_t* W_head, int head_code, int V, int D,
                        const uint8_t* proxy_base, uint32_t scales_off, uint32_t weights_off,
                        const uint16_t* err_norms_fp16,
                        const float* x_rot, int top_k,
                        const int32_t* opt_seed_ids, int opt_seed_n,
                        float* out_lg, cudaStream_t s) {
    if (!ws.slab || V <= 0 || V > ws.vocab || (D & 255) != 0) return;
    const int k_req = std::clamp(top_k, 1, 64);
    const int s_coarse = std::min(std::max(k_req, 16), 64);
    const unsigned n_blocks = static_cast<unsigned>((V + 63) / 64);
    const uint16_t* proxy_scales = reinterpret_cast<const uint16_t*>(proxy_base + scales_off);
    const uint8_t* proxy_weights = proxy_base + weights_off;

    // 1. Compute ||x||_2 and zero device counters
    k_cs_xnorm_init<<<1, 256, 0, s>>>(x_rot, D, ws.d_meta_f, ws.d_meta_i);

    // 2. Stream Q4_G256 proxy + FP16 error norms -> upper bounds d_ub[V], init out_lg = -1e30f, emit block top-2
    k_cs_proxy_scan<<<n_blocks, 128, 0, s>>>(
        proxy_scales, proxy_weights, err_norms_fp16, V, D, x_rot, ws.d_meta_f,
        ws.d_ub, out_lg, ws.d_blk_val, ws.d_blk_id);

    // 3. Select <= 64 coarse top candidates + <= 32 deduplicated active adaptive-vocab seed IDs
    k_cs_pick_seeds<<<1, 256, 0, s>>>(
        ws.d_blk_val, ws.d_blk_id, static_cast<int>(n_blocks) * 2,
        opt_seed_ids, opt_seed_n, V, s_coarse, k_req, ws.d_seed_ids, ws.d_meta_i);

    // 4. Score exact S8_K / S8_K_T16 on the <= 96 seed rows and compute exact lower-bound threshold tau_K
    const bool is_t16 = (head_code == pm::kCodeS8KT16);
    if (is_t16) {
        k_cs_score_rows_exact<true, false><<<24, 128, 0, s>>>(W_head, V, D, ws.d_seed_ids, ws.d_meta_i, x_rot, ws.d_seed_scores);
    } else {
        k_cs_score_rows_exact<false, false><<<24, 128, 0, s>>>(W_head, V, D, ws.d_seed_ids, ws.d_meta_i, x_rot, ws.d_seed_scores);
    }
    k_cs_compute_tau<<<1, 32, 0, s>>>(ws.d_seed_scores, ws.d_meta_i, k_req, ws.d_meta_f);

    // 5. Compact surviving rows (ub[i] >= tau_K) via Wave32 ballot and score ONLY survivors exactly into out_lg!
    k_cs_compact_survivors<<<static_cast<unsigned>((V + 255) / 256), 256, 0, s>>>(
        ws.d_ub, V, ws.d_meta_f, ws.d_surv_ids, ws.d_meta_i);
    if (is_t16) {
        k_cs_score_rows_exact<true, true><<<64, 128, 0, s>>>(W_head, V, D, ws.d_surv_ids, ws.d_meta_i + 1, x_rot, out_lg);
    } else {
        k_cs_score_rows_exact<false, true><<<64, 128, 0, s>>>(W_head, V, D, ws.d_surv_ids, ws.d_meta_i + 1, x_rot, out_lg);
    }
}

// ------------------------------------------------------------------------------------------------
// Fused lm_head + Stage-1 Top-K / Argmax Epilogue Launchers (Part A A3)
// ------------------------------------------------------------------------------------------------

bool lm_head_fused_enabled() {
    static const bool on = []() {
        const char* e = std::getenv("STRATA_LM_HEAD_FUSED");
        if (!e || !e[0]) return true;
        return e[0] != '0' && e[0] != 'f' && e[0] != 'F' && e[0] != 'n' && e[0] != 'N';
    }();
    return on;
}

void lm_head_stage2_argmax(const float* blk_val, const int32_t* blk_idx,
                           int N, int32_t* d_argmax, cudaStream_t s,
                           int nb, int stride) {
    if (!blk_val || !blk_idx || !d_argmax || N <= 0 || nb <= 0 || nb > kLmHeadFusedNb || stride <= 0) return;
    fused_detail::k_lmhead_stage2_argmax<<<static_cast<unsigned>(N), 64, 0, s>>>(
        blk_val, blk_idx, nb, stride, d_argmax);
}

bool lm_head_s8t16_fused_stage1(const uint8_t* W, int rows, int V, int D,
                                const float* x_rot, int N, int top_k,
                                float* blk_val, int32_t* blk_idx,
                                int32_t* d_argmax, int32_t* d_fin,
                                bool use_q8, cudaStream_t s,
                                int total_rows,
                                strata::ling32::gpu::Q8Blk* q8_scratch) {
    if (!lm_head_fused_enabled()) return false;
    if (!W || !x_rot || !blk_val || !blk_idx) return false;
    if (rows <= 0 || V <= 0 || V > rows || (rows & 15) != 0 || (D & 255) != 0) return false;
    if (N <= 0 || N > kLmHeadFusedMaxN || top_k < 1 || top_k > kLmHeadFusedMaxK) return false;

    const int tot = (total_rows > 0) ? total_rows : rows;
    const int m_tiles = rows >> 4;
    const unsigned nb_active = static_cast<unsigned>(std::min(fused_detail::kFusedActiveCtas, std::max(1, m_tiles)));

    strata::ling32::gpu::Q8Blk* q8buf = q8_scratch ? q8_scratch : halo_dense_q8_buf();
    const bool q8_ok = use_q8 && q8buf != nullptr &&
                       (q8_scratch != nullptr || (N <= kLmHeadFusedMaxN && N * (D >> 6) <= halo_dense_q8_cap()));

    if (q8_ok) {
        strata::ling32::gpu::quant_q8(x_rot, q8buf, N, D, false, s);
        const auto* xq = reinterpret_cast<const pm::Q8Block64*>(q8buf);
        if (top_k == 1) {
            if (N == 1) {
                fused_detail::k_lmhead_s8t16_q8_argmax<1, false><<<dim3(nb_active, 1u), 128, 0, s>>>(
                    W, rows, tot, V, D, xq, 1, blk_val, blk_idx, d_fin, kLmHeadFusedMaxK);
            } else if (N == 2) {
                fused_detail::k_lmhead_s8t16_q8_argmax<2, false><<<dim3(nb_active, 1u), 128, 0, s>>>(
                    W, rows, tot, V, D, xq, 2, blk_val, blk_idx, d_fin, kLmHeadFusedMaxK);
            } else if (N <= 4) {
                fused_detail::k_lmhead_s8t16_q8_argmax<4, false><<<dim3(nb_active, 1u), 128, 0, s>>>(
                    W, rows, tot, V, D, xq, N, blk_val, blk_idx, d_fin, kLmHeadFusedMaxK);
            } else {
#if defined(STRATA_WMMA_GFX11)
                // Single weight pass for ALL N = 5..16 at 58 VGPR (2.1 KiB LDS, 15.58 TOPS INT8 WMMA)
                fused_detail::k_lmhead_s8t16_wmma_fused<true, false><<<dim3(nb_active, 1u), 128, 0, s>>>(
                    W, rows, tot, V, D, xq, nullptr, nullptr, N, 1, blk_val, blk_idx, d_fin, kLmHeadFusedMaxK);
#else
                fused_detail::k_lmhead_s8t16_q8_argmax<4, false><<<dim3(nb_active, static_cast<unsigned>((N + 3) / 4)), 128, 0, s>>>(
                    W, rows, tot, V, D, xq, N, blk_val, blk_idx, d_fin, kLmHeadFusedMaxK);
#endif
            }
            if (d_argmax) {
                lm_head_stage2_argmax(blk_val, blk_idx, N, d_argmax, s, kLmHeadFusedNb, kLmHeadFusedMaxK);
            }
        } else {
            if (N == 1) {
                fused_detail::k_lmhead_s8t16_q8_topk<1, false><<<dim3(nb_active, 1u), 128, 0, s>>>(
                    W, rows, tot, V, D, xq, 1, top_k, blk_val, blk_idx, d_fin);
            } else if (N == 2) {
                fused_detail::k_lmhead_s8t16_q8_topk<2, false><<<dim3(nb_active, 1u), 128, 0, s>>>(
                    W, rows, tot, V, D, xq, 2, top_k, blk_val, blk_idx, d_fin);
            } else if (N <= 4) {
                fused_detail::k_lmhead_s8t16_q8_topk<4, false><<<dim3(nb_active, 1u), 128, 0, s>>>(
                    W, rows, tot, V, D, xq, N, top_k, blk_val, blk_idx, d_fin);
            } else {
#if defined(STRATA_WMMA_GFX11)
                // Single weight pass for ALL N = 5..16 at 68 VGPR (14.4 KiB LDS -> 4 CTAs/CU, 0 spills)
                fused_detail::k_lmhead_s8t16_wmma_fused<true, true><<<dim3(nb_active, 1u), 128, 0, s>>>(
                    W, rows, tot, V, D, xq, nullptr, nullptr, N, top_k, blk_val, blk_idx, d_fin, kLmHeadFusedMaxK);
#else
                fused_detail::k_lmhead_s8t16_q8_topk<4, false><<<dim3(nb_active, static_cast<unsigned>((N + 3) / 4)), 128, 0, s>>>(
                    W, rows, tot, V, D, xq, N, top_k, blk_val, blk_idx, d_fin);
#endif
            }
        }
        return true;
    }

    // Exact FP32-activation S8_K_T16 fused path (STRATA_HALO_Q4_EXACT=1 or Q8 scratch unavailable)
    if (top_k == 1) {
        if (N == 1) {
            fused_detail::k_lmhead_s8t16_f32_fused<1, false><<<dim3(nb_active, 1u), 128, 0, s>>>(
                W, rows, tot, V, D, x_rot, 1, 1, blk_val, blk_idx, d_fin, kLmHeadFusedMaxK);
        } else {
            fused_detail::k_lmhead_s8t16_f32_fused<4, false><<<dim3(nb_active, static_cast<unsigned>((N + 3) / 4)), 128, 0, s>>>(
                W, rows, tot, V, D, x_rot, N, 1, blk_val, blk_idx, d_fin, kLmHeadFusedMaxK);
        }
        if (d_argmax) {
            lm_head_stage2_argmax(blk_val, blk_idx, N, d_argmax, s, kLmHeadFusedNb, kLmHeadFusedMaxK);
        }
    } else {
        if (N == 1) {
            fused_detail::k_lmhead_s8t16_f32_fused<1, true><<<dim3(nb_active, 1u), 128, 0, s>>>(
                W, rows, tot, V, D, x_rot, 1, top_k, blk_val, blk_idx, d_fin, kLmHeadFusedMaxK);
        } else {
            fused_detail::k_lmhead_s8t16_f32_fused<4, true><<<dim3(nb_active, static_cast<unsigned>((N + 3) / 4)), 128, 0, s>>>(
                W, rows, tot, V, D, x_rot, N, top_k, blk_val, blk_idx, d_fin, kLmHeadFusedMaxK);
        }
    }
    return true;
}

bool lm_head_s8t16_i8_wmma_fused_stage1(const uint8_t* W, int rows, int V, int D,
                                        const int8_t* x1, const float* xs, int N, int top_k,
                                        float* blk_val, int32_t* blk_idx,
                                        int32_t* d_argmax, int32_t* d_fin,
                                        cudaStream_t s, int total_rows) {
#if defined(STRATA_WMMA_GFX11)
    if (!lm_head_fused_enabled()) return false;
    if (!W || !x1 || !xs || !blk_val || !blk_idx) return false;
    if (rows <= 0 || V <= 0 || V > rows || (rows & 15) != 0 || (D & 255) != 0) return false;
    if (N <= 0 || N > kLmHeadFusedMaxN || top_k < 1 || top_k > kLmHeadFusedMaxK) return false;

    const int tot = (total_rows > 0) ? total_rows : rows;
    const int m_tiles = rows >> 4;
    const unsigned nb_active = static_cast<unsigned>(std::min(fused_detail::kFusedActiveCtas, std::max(1, m_tiles)));

    if (top_k == 1) {
        fused_detail::k_lmhead_s8t16_wmma_fused<false, false><<<dim3(nb_active, 1u), 128, 0, s>>>(
            W, rows, tot, V, D, nullptr, x1, xs, N, 1, blk_val, blk_idx, d_fin, kLmHeadFusedMaxK);
        if (d_argmax) {
            lm_head_stage2_argmax(blk_val, blk_idx, N, d_argmax, s, kLmHeadFusedNb, kLmHeadFusedMaxK);
        }
    } else {
        fused_detail::k_lmhead_s8t16_wmma_fused<false, true><<<dim3(nb_active, 1u), 128, 0, s>>>(
            W, rows, tot, V, D, nullptr, x1, xs, N, top_k, blk_val, blk_idx, d_fin, kLmHeadFusedMaxK);
    }
    return true;
#else
    (void)W; (void)rows; (void)V; (void)D; (void)x1; (void)xs; (void)N; (void)top_k;
    (void)blk_val; (void)blk_idx; (void)d_argmax; (void)d_fin; (void)s; (void)total_rows;
    return false;
#endif
}

bool lm_head_cs_fused_stage1(const LmHeadCsWs& ws,
                             const uint8_t* W_head, int head_code, int V, int D,
                             const uint8_t* proxy_base, uint32_t scales_off, uint32_t weights_off,
                             const uint16_t* err_norms_fp16,
                             const float* x_rot, int top_k,
                             const int32_t* opt_seed_ids, int opt_seed_n,
                             float* blk_val, int32_t* blk_idx,
                             int32_t* d_argmax, int32_t* d_fin,
                             cudaStream_t s, int total_rows) {
    if (!lm_head_fused_enabled() || !lm_head_cs_enabled()) return false;
    if (!ws.slab || !W_head || !proxy_base || !err_norms_fp16 || !x_rot) return false;
    if (V <= 0 || V > ws.vocab || (D & 255) != 0) return false;
    if (top_k < 1 || top_k > kLmHeadFusedMaxK) return false;
    if (head_code != 8 && head_code != pm::kCodeS8KT16) return false;

    const bool use_ws_scratch_argmax = (top_k == 1 && !blk_val && !blk_idx && d_argmax != nullptr);
    if (!use_ws_scratch_argmax && (!blk_val || !blk_idx)) return false;

    const int tot = (total_rows > 0) ? total_rows : V;
    const int k_req = std::clamp(top_k, 1, kLmHeadFusedMaxK);
    const int s_coarse = std::min(std::max(k_req, 16), 64);
    const unsigned n_blocks = static_cast<unsigned>((V + 63) / 64);
    const uint16_t* proxy_scales = reinterpret_cast<const uint16_t*>(proxy_base + scales_off);
    const uint8_t* proxy_weights = proxy_base + weights_off;
    const bool is_t16 = (head_code == pm::kCodeS8KT16);

    // 1. Compute ||x||_2 and zero device counters
    k_cs_xnorm_init<<<1, 256, 0, s>>>(x_rot, D, ws.d_meta_f, ws.d_meta_i);

    // 2. Stream Q4_G256 proxy + FP16 error norms -> d_ub[V] and block top-2 (out_lg = nullptr: NEVER touches I.lg!)
    k_cs_proxy_scan<<<n_blocks, 128, 0, s>>>(
        proxy_scales, proxy_weights, err_norms_fp16, V, D, x_rot, ws.d_meta_f,
        ws.d_ub, nullptr, ws.d_blk_val, ws.d_blk_id);

    // 3. Select <= 64 coarse top candidates + <= 32 deduplicated active adaptive-vocab seed IDs
    k_cs_pick_seeds<<<1, 256, 0, s>>>(
        ws.d_blk_val, ws.d_blk_id, static_cast<int>(n_blocks) * 2,
        opt_seed_ids, opt_seed_n, V, s_coarse, k_req, ws.d_seed_ids, ws.d_meta_i);

    // 4. Score exact S8_K / S8_K_T16 on the <= 96 seed rows and compute exact lower-bound threshold tau_K
    if (is_t16) {
        k_cs_score_rows_exact<true, false><<<24, 128, 0, s>>>(W_head, tot, D, ws.d_seed_ids, ws.d_meta_i, x_rot, ws.d_seed_scores);
    } else {
        k_cs_score_rows_exact<false, false><<<24, 128, 0, s>>>(W_head, tot, D, ws.d_seed_ids, ws.d_meta_i, x_rot, ws.d_seed_scores);
    }
    k_cs_compute_tau<<<1, 32, 0, s>>>(ws.d_seed_scores, ws.d_meta_i, k_req, ws.d_meta_f);

    // 5. Compact surviving rows (ub[i] >= tau_K) via Wave32 ballot
    k_cs_compact_survivors<<<static_cast<unsigned>((V + 255) / 256), 256, 0, s>>>(
        ws.d_ub, V, ws.d_meta_f, ws.d_surv_ids, ws.d_meta_i);

    // 6. Fused exact survivor scoring directly into Stage-1 Top-K / Argmax (zero I.lg scatter, zero I.lg read!)
    if (top_k == 1) {
        float* dst_v = use_ws_scratch_argmax ? ws.d_blk_val : blk_val;
        int32_t* dst_i = use_ws_scratch_argmax ? ws.d_blk_id : blk_idx;
        const int out_nb = use_ws_scratch_argmax
                               ? std::min(fused_detail::kFusedActiveCtas, std::max(1, ws.max_blocks * 2))
                               : kLmHeadFusedNb;
        const unsigned nb_active = static_cast<unsigned>(std::min(fused_detail::kFusedActiveCtas, out_nb));
        const int out_stride = use_ws_scratch_argmax ? 1 : kLmHeadFusedMaxK;
        if (is_t16) {
            fused_detail::k_cs_score_survivors_fused<true, false><<<nb_active, 128, 0, s>>>(
                W_head, V, tot, D, ws.d_surv_ids, ws.d_meta_i + 1, x_rot, 1, dst_v, dst_i, d_fin, out_nb, out_stride);
        } else {
            fused_detail::k_cs_score_survivors_fused<false, false><<<nb_active, 128, 0, s>>>(
                W_head, V, tot, D, ws.d_surv_ids, ws.d_meta_i + 1, x_rot, 1, dst_v, dst_i, d_fin, out_nb, out_stride);
        }
        if (d_argmax) {
            lm_head_stage2_argmax(dst_v, dst_i, 1, d_argmax, s, out_nb, out_stride);
        }
    } else {
        const unsigned nb_active = static_cast<unsigned>(fused_detail::kFusedActiveCtas);
        if (is_t16) {
            fused_detail::k_cs_score_survivors_fused<true, true><<<nb_active, 128, 0, s>>>(
                W_head, V, tot, D, ws.d_surv_ids, ws.d_meta_i + 1, x_rot, k_req, blk_val, blk_idx, d_fin, kLmHeadFusedNb, kLmHeadFusedMaxK);
        } else {
            fused_detail::k_cs_score_survivors_fused<false, true><<<nb_active, 128, 0, s>>>(
                W_head, V, tot, D, ws.d_surv_ids, ws.d_meta_i + 1, x_rot, k_req, blk_val, blk_idx, d_fin, kLmHeadFusedNb, kLmHeadFusedMaxK);
        }
    }
    return true;
}

}  // namespace strata::q4lite::gpu
