// src/kernels/cuda/qsa_select.cu - Active gfx1103 HIP QSA block scoring, top-k, LSA scan, and Ward LSA kernels.
// Dead CUDA sm_60/70/75/80/90/120, RDNA1/RDNA2/RDNA4, two-pass, and unused entry points removed for build slimming.
#include "strata/core/geometry.hpp"
#include "strata/kernels/gfx_arch.hpp"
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
constexpr int IDX_DIM = 128, IDX_HEADS = 4, R = 4;
static_assert(IDX_DIM == strata::core::kCompiledGeometry.idx_key_dim && IDX_HEADS == strata::core::kCompiledGeometry.idx_q_heads && R == strata::core::kCompiledGeometry.idx_block,
              "qsa_select is compiled for core/geometry.hpp");
constexpr int SCORE_WARPS = 8;
constexpr int TOPK_T = 256;

__device__ __forceinline__ uint32_t order_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__global__ void __launch_bounds__(SCORE_WARPS * 32) block_scores_kernel(const float* __restrict__ pooled,
                                                                        const float* __restrict__ dead,
                                                                        const float* __restrict__ q_idx,
                                                                        const int32_t* __restrict__ steps,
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
    float score = 0.0f;
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) {
        const float4 q4 = *reinterpret_cast<const float4*>(q + h * IDX_DIM);
        float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
        score += d > 0.0f ? d : 0.0f;
    }
    if (lane == 0) {
        if (b == n_bid && n_kv % R != 0) score += 1e9f;
        out[qi * max_blocks + b] = score;
    }
}

__global__ void __launch_bounds__(TOPK_T) block_topk_kernel(const float* __restrict__ scores,
                                                            const int32_t* __restrict__ steps, int64_t max_blocks,
                                                            int64_t cap, int32_t* __restrict__ ids) {
    __shared__ int hist[256];
    __shared__ int s_a[TOPK_T], s_b[TOPK_T];
    __shared__ int s_digit, s_above;
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    const int t = threadIdx.x;
    if (n_kv <= width) {                               // everything is selected: the identity, ascending
        for (int64_t j = t; j < n_kv; j += TOPK_T) out[j] = (int32_t) j;
        return;
    }
    const float* sc = scores + qi * max_blocks;
    const int64_t nb = n_bid + 1;                      // blocks 0..n_bid, the last possibly empty
    const int64_t per = (nb + TOPK_T - 1) / TOPK_T;
    const int64_t b0 = (int64_t) t * per, b1 = (b0 + per < nb) ? b0 + per : nb;
    auto weight = [&](int64_t b) -> int { return b < n_bid ? R : (int) (n_kv - n_bid * R); };
    // ---- radix select: the largest key thr with (cells with key >= thr) >= width, 8 bits at a time
    uint32_t prefix = 0;
    int above = 0;                                     // cells strictly above the digits fixed so far
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = t; i < 256; i += TOPK_T) hist[i] = 0;
        __syncthreads();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int64_t b = b0; b < b1; ++b) {
            const int w = weight(b);
            if (w == 0) continue;
            const uint32_t k = order_key(sc[b]);
            if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[(k >> shift) & 255], w);
        }
        __syncthreads();
        if (t == 0) {
            int cum = above, d = 255;
            for (; d > 0; --d) {
                if (cum + hist[d] >= width) break;
                cum += hist[d];
            }
            s_digit = d;
            s_above = cum;
        }
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        __syncthreads();
    }
    const uint32_t thr = prefix;
    const int64_t eq_budget = width - above;          // cells equal to thr that fit, lowest index first
    // ---- per-thread counts of cells above and at the threshold, then their exclusive prefixes
    int gt = 0, eq = 0;
    for (int64_t b = b0; b < b1; ++b) {
        const int w = weight(b);
        if (w == 0) continue;
        const uint32_t k = order_key(sc[b]);
        if (k > thr) gt += w;
        else if (k == thr) eq += w;
    }
    s_a[t] = gt;
    s_b[t] = eq;
    __syncthreads();
    if (t == 0) {
        int ag = 0, ae = 0;
        for (int i = 0; i < TOPK_T; ++i) {
            const int g = s_a[i], e = s_b[i];
            s_a[i] = ag; s_b[i] = ae;
            ag += g; ae += e;
        }
    }
    __syncthreads();
    const int64_t eq_before = s_b[t];
    int64_t my_eq = eq_budget - eq_before;
    if (my_eq < 0) my_eq = 0;
    if (my_eq > eq) my_eq = eq;
    const int sel = gt + (int) my_eq;
    __syncthreads();
    s_a[t] = sel;
    __syncthreads();
    if (t == 0) {
        int a = 0;
        for (int i = 0; i < TOPK_T; ++i) { const int c = s_a[i]; s_a[i] = a; a += c; }
    }
    __syncthreads();
    int64_t wpos = s_a[t];
    int64_t eq_left = my_eq;
    for (int64_t b = b0; b < b1; ++b) {
        const int w = weight(b);
        if (w == 0) continue;
        const uint32_t k = order_key(sc[b]);
        if (k > thr) {
            for (int c = 0; c < w; ++c) out[wpos++] = (int32_t) (b * R + c);
        } else if (k == thr) {
            for (int c = 0; c < w && eq_left > 0; ++c, --eq_left) out[wpos++] = (int32_t) (b * R + c);
        }
    }
}


constexpr int TC_QT = 16;

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || \
    defined(__gfx1151__)
#define STRATA_SEL_GFX11 1
#else
#define STRATA_SEL_GFX11 0
#endif
constexpr int SEL_KL = 16;
#define SEL_KOFF(g) 0
#define SEL_ROW(i, g) (2 * (i) + (g))
typedef short sel_s8 __attribute__((ext_vector_type(SEL_KL)));
typedef float sel_f8 __attribute__((ext_vector_type(8)));
typedef uint32_t sel_u4 __attribute__((ext_vector_type(SEL_KL / 2)));
constexpr int WQT = 16;
constexpr int WITER = 4;
constexpr int WQS = IDX_DIM + 8;

__device__ __forceinline__ sel_f8 wmma_bf16(const sel_s8& a, const sel_s8& b, const sel_f8& c) {
#if STRATA_SEL_GFX11
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
#else
    __trap();
    return c;
#endif
}
// the bf16 pieces of x as fp32 bit patterns whose upper 16 bits are the bf16 (lower 16 are zero)
__device__ __forceinline__ void split3(float x, uint32_t& hi, uint32_t& mid, uint32_t& lo) {
    hi = __float_as_uint(x) & 0xffff0000u;
    const float r1 = x - __uint_as_float(hi);                   // exact
    mid = __float_as_uint(r1) & 0xffff0000u;
    lo = __float_as_uint(r1 - __uint_as_float(mid)) & 0xffff0000u;   // exact: at most 8 significant bits left
}
__device__ __forceinline__ uint32_t pack_bf16x2(uint32_t a, uint32_t b) {   // low half = a's bf16, high half = b's
#if STRATA_SEL_GFX12 || STRATA_SEL_GFX11
    return __builtin_amdgcn_perm(b, a, 0x07060302u);
#else
    return (a >> 16) | (b & 0xffff0000u);
#endif
}

__global__ void __launch_bounds__(128) block_scores_wmma_kernel(const float* __restrict__ pooled,
                                                                const float* __restrict__ q_idx,
                                                                const int32_t* __restrict__ steps, int64_t nq,
                                                                int64_t max_blocks, int64_t reach,
                                                                float* __restrict__ out) {
    __shared__ __align__(16) uint16_t sq[3][IDX_HEADS][WQT][WQS];   // hi / mid / lo, [head][query][dim]
    __shared__ int s_nbid[WQT];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, l16 = lane & 15, g = lane >> 4;
    const int64_t q0 = (int64_t) blockIdx.y * WQT;
    for (int i = t; i < WQT * IDX_HEADS * IDX_DIM / 4; i += 128) {
        const int row = i / (IDX_DIM / 4), c = i % (IDX_DIM / 4);
        const int qr = row / IDX_HEADS, h = row % IDX_HEADS;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (q0 + qr < nq) v = reinterpret_cast<const float4*>(q_idx + (q0 + qr) * IDX_HEADS * IDX_DIM)[h * (IDX_DIM / 4) + c];
        const float x[4] = {v.x, v.y, v.z, v.w};
        uint32_t hb[4], mb[4], lb[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) split3(x[j], hb[j], mb[j], lb[j]);
        *reinterpret_cast<uint2*>(&sq[0][h][qr][c * 4]) = make_uint2(pack_bf16x2(hb[0], hb[1]), pack_bf16x2(hb[2], hb[3]));
        *reinterpret_cast<uint2*>(&sq[1][h][qr][c * 4]) = make_uint2(pack_bf16x2(mb[0], mb[1]), pack_bf16x2(mb[2], mb[3]));
        *reinterpret_cast<uint2*>(&sq[2][h][qr][c * 4]) = make_uint2(pack_bf16x2(lb[0], lb[1]), pack_bf16x2(lb[2], lb[3]));
    }
    if (t < WQT) s_nbid[t] = q0 + t < nq ? steps[(q0 + t) * kStepCount + kStepNBid] : 0;
    __syncthreads();
    int hi_nbid = 0;
#pragma unroll
    for (int i = 0; i < WQT; ++i) hi_nbid = max(hi_nbid, s_nbid[i]);
    const int64_t qi = q0 + l16;
    const int nb_q = s_nbid[l16];
    for (int it = 0; it < WITER; ++it) {
        const int64_t b0 = (((int64_t) blockIdx.x * WITER + it) * 4 + warp) * 16;
        if (b0 >= reach || b0 >= hi_nbid) break;          // warp-uniform; later tiles start higher
        const int64_t row = b0 + l16;
        const bool rv = row < hi_nbid && row < max_blocks;
        const float* kp = pooled + (rv ? row : 0) * IDX_DIM + SEL_KOFF(g);
        // acc: the hi*hi products; cor: the five smaller ones (<= 2^-8 of it). Kept apart and added once at the end: a
        // correction summed into the big accumulator is rounded to ITS ulp at every one of the 48 steps (measured: 8e-7
        // of the score scale; apart, near the warp kernel's)
        sel_f8 acc[IDX_HEADS], cor[IDX_HEADS];
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) acc[h] = cor[h] = sel_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 2
        for (int kk = 0; kk < IDX_DIM / 16; ++kk) {
            float x[SEL_KL];
#pragma unroll
            for (int j = 0; j < SEL_KL / 4; ++j) {
                float4 kv = make_float4(0.f, 0.f, 0.f, 0.f);
                if (rv) kv = *reinterpret_cast<const float4*>(kp + kk * 16 + 4 * j);
                x[4 * j] = kv.x; x[4 * j + 1] = kv.y; x[4 * j + 2] = kv.z; x[4 * j + 3] = kv.w;
            }
            uint32_t hb[SEL_KL], mb[SEL_KL], lb[SEL_KL];
#pragma unroll
            for (int j = 0; j < SEL_KL; ++j) split3(x[j], hb[j], mb[j], lb[j]);
            sel_u4 ah, am, al;
#pragma unroll
            for (int j = 0; j < SEL_KL / 2; ++j) {
                ah[j] = pack_bf16x2(hb[2 * j], hb[2 * j + 1]);
                am[j] = pack_bf16x2(mb[2 * j], mb[2 * j + 1]);
                al[j] = pack_bf16x2(lb[2 * j], lb[2 * j + 1]);
            }
            const sel_s8 Ah = __builtin_bit_cast(sel_s8, ah), Am = __builtin_bit_cast(sel_s8, am),
                         Al = __builtin_bit_cast(sel_s8, al);
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const sel_s8 Bh = *reinterpret_cast<const sel_s8*>(&sq[0][h][l16][kk * 16 + SEL_KOFF(g)]);
                const sel_s8 Bm = *reinterpret_cast<const sel_s8*>(&sq[1][h][l16][kk * 16 + SEL_KOFF(g)]);
                const sel_s8 Bl = *reinterpret_cast<const sel_s8*>(&sq[2][h][l16][kk * 16 + SEL_KOFF(g)]);
                cor[h] = wmma_bf16(Al, Bh, cor[h]);
                cor[h] = wmma_bf16(Ah, Bl, cor[h]);
                cor[h] = wmma_bf16(Am, Bm, cor[h]);
                cor[h] = wmma_bf16(Ah, Bm, cor[h]);
                cor[h] = wmma_bf16(Am, Bh, cor[h]);
                acc[h] = wmma_bf16(Ah, Bh, acc[h]);
            }
        }
        // relu per head, heads added in order (as the warp kernel); this lane: query qi, blocks b0 + SEL_ROW(i, g)
        if (qi < nq) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int64_t b = b0 + SEL_ROW(i, g);
                if (b >= nb_q || b >= max_blocks) continue;
                float score = 0.0f;
#pragma unroll
                for (int h = 0; h < IDX_HEADS; ++h) {
                    const float d = acc[h][i] + cor[h][i];
                    score += d > 0.0f ? d : 0.0f;
                }
                out[qi * max_blocks + b] = score;
            }
        }
    }
}


bool sel_gfx11_device() {
    static int ok[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (ok[dev] == 0) {
        cudaDeviceProp prop;
        ok[dev] = (cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
                   strata::kernels::gfx_arch_is_gfx11_wmma(prop.gcnArchName))
                      ? 1 : 2;
        cudaGetLastError();
    }
    return ok[dev] == 1;
}
// the tail block n_bid of each query: exactly block_scores_kernel's arithmetic for that block
__global__ void __launch_bounds__(32) block_scores_tail_kernel(const float* __restrict__ dead,
                                                               const float* __restrict__ q_idx,
                                                               const int32_t* __restrict__ steps,
                                                               int64_t max_blocks, float* __restrict__ out) {
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid];
    if (n_bid >= max_blocks) return;
    const int lane = threadIdx.x & 31;
    const float4 k4 = *reinterpret_cast<const float4*>(dead + lane * 4);
    const float* q = q_idx + qi * IDX_HEADS * IDX_DIM + lane * 4;
    float score = 0.0f;
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) {
        const float4 q4 = *reinterpret_cast<const float4*>(q + h * IDX_DIM);
        float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
        score += d > 0.0f ? d : 0.0f;
    }
    if (lane == 0) {
        if (n_kv % R != 0) score += 1e9f;
        out[qi * max_blocks + n_bid] = score;
    }
}

// ---- the block scores as an FP32 tiled GEMM for cards without a matrix-core scorer (CUDA below sm_80; HIP, opt-in):
// rows (query, indexer head) x columns (blocks), K = 128 through shared memory, 2 queries x 4 heads x TN blocks per
// thread, relu per head summed in registers.  The warp kernel spends 5 shuffles per 4 products and reached ~1 TFLOPS
// on an RTX 2080 Ti; this one ~6.9 (256 queries: 4.5x at 4K, 6.8x at 120K-250K).  FP32 like the warp kernel in another
// summation order, so not bitwise (as the tensor-core scorer).  Blocks < n_bid only; the tail block is
// block_scores_tail_kernel's.
//
// The tiling (QT queries and NB blocks per CTA, KC of K per shared-memory pass, TN blocks per thread) only decides
// which thread computes which score: every score is still the fmaf chain over k = 0..127 in order and the same relu sum
// over the heads, so every tiling gives the same bytes (an RX 6900 XT, qsa_select_bench at 32K and 128K, 14 tilings,
// also with 60 and 72 of its 80 CUs: all byte-identical).  CUDA keeps the tiling it was written with (32/64/32/4);
// gfx103x runs 32/128/16/8, 15% faster there at 128K (0.695 -> 0.587 ms per 256 queries).
template <int QT, int NB, int KC, int TN>
__global__ void __launch_bounds__(256) block_scores_simt_kernel(const float* __restrict__ pooled,
                                                                const float* __restrict__ q_idx,
                                                                const int32_t* __restrict__ steps, int64_t nq,
                                                                int64_t max_blocks, int64_t reach,
                                                                float* __restrict__ out) {
    constexpr int ROWS = QT * IDX_HEADS, QS = ROWS + 4, KS = NB + 4, CX = NB / TN;
    static_assert((ROWS / 8) * CX == 256, "256 threads, 8 rows (2 queries x 4 heads) each");
    static_assert(TN % 4 == 0 && KC % 4 == 0 && IDX_DIM % KC == 0, "float4 loads");
    __shared__ __align__(16) float Qs[KC][QS];
    __shared__ __align__(16) float Ks[KC][KS];
    const int64_t q0 = (int64_t) blockIdx.y * QT, b0 = (int64_t) blockIdx.x * NB;
    const int64_t qlast = (q0 + QT < nq ? q0 + QT : nq) - 1;
    if (b0 >= steps[qlast * kStepCount + kStepNBid]) return;   // n_bid rises with the position
    const int tid = threadIdx.x, tx = tid % CX, ty = tid / CX;
    float acc[8][TN] = {};
    for (int kc = 0; kc < IDX_DIM; kc += KC) {
        for (int idx = tid; idx < ROWS * (KC / 4); idx += 256) {   // the query rows: ROWS x KC/4 float4
            const int r = idx / (KC / 4), k4 = idx % (KC / 4);
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (q0 + (r >> 2) < nq)
                v = *reinterpret_cast<const float4*>(q_idx + (q0 * IDX_HEADS + r) * IDX_DIM + kc + k4 * 4);
            Qs[k4 * 4 + 0][r] = v.x; Qs[k4 * 4 + 1][r] = v.y; Qs[k4 * 4 + 2][r] = v.z; Qs[k4 * 4 + 3][r] = v.w;
        }
        for (int idx = tid; idx < NB * (KC / 4); idx += 256) {   // the pooled keys: NB x KC/4 float4
            const int c = idx / (KC / 4), k4 = idx % (KC / 4);
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (b0 + c < reach) v = *reinterpret_cast<const float4*>(pooled + (b0 + c) * IDX_DIM + kc + k4 * 4);
            Ks[k4 * 4 + 0][c] = v.x; Ks[k4 * 4 + 1][c] = v.y; Ks[k4 * 4 + 2][c] = v.z; Ks[k4 * 4 + 3][c] = v.w;
        }
        __syncthreads();
#pragma unroll 8
        for (int k = 0; k < KC; ++k) {
            float qr[8], kr[TN];
            *reinterpret_cast<float4*>(&qr[0]) = *reinterpret_cast<const float4*>(&Qs[k][ty * 8]);
            *reinterpret_cast<float4*>(&qr[4]) = *reinterpret_cast<const float4*>(&Qs[k][ty * 8 + 4]);
#pragma unroll
            for (int t = 0; t < TN; t += 4)
                *reinterpret_cast<float4*>(&kr[t]) = *reinterpret_cast<const float4*>(&Ks[k][tx * TN + t]);
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] = fmaf(qr[i], kr[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int64_t q = q0 + ty * 2 + i;
        if (q >= nq) continue;
        const int64_t n_bid = steps[q * kStepCount + kStepNBid];
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int64_t b = b0 + tx * TN + j;
            if (b >= n_bid || b >= max_blocks) continue;
            float sc = 0.0f;
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const float d = acc[i * 4 + h][j];
                sc += d > 0.0f ? d : 0.0f;
            }
            out[q * max_blocks + b] = sc;
        }
    }
}


static bool block_scores_simt(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps,
                              int64_t nq, int64_t max_blocks, int64_t reach, float* scores, cudaStream_t stream) {
    const int64_t qt = 32, nb = 64;
    const dim3 grid((unsigned) ((reach + nb - 1) / nb), (unsigned) ((nq + qt - 1) / qt));
    if (grid.y > 65535) return false;
    block_scores_simt_kernel<32, 64, 32, 4><<<grid, 256, 0, stream>>>(pooled, q_idx, steps, nq, max_blocks, reach, scores);
    block_scores_tail_kernel<<<(unsigned) nq, 32, 0, stream>>>(dead, q_idx, steps, max_blocks, scores);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores (simt): %s\n", cudaGetErrorString(e)); std::exit(1); }
    return true;
}
// block_scores_simt_kernel with larger tiles (QT queries x NB blocks, RI x CJ products per thread) and the next K
// chunk's loads in registers while the current one is used.  Every (row, block) dot is the same fmaf chain over
// k = 0..127 from 0, and the relu sum over the heads in the same order: the same bits as block_scores_simt_kernel.
// STRATA_SELECT_SIMT=2.
constexpr int S2_KC = 32;
template <int QT, int NB>
__global__ void __launch_bounds__(256, 1) block_scores_simt2_kernel(const float* __restrict__ pooled,
                                                                    const float* __restrict__ q_idx,
                                                                    const int32_t* __restrict__ steps, int64_t nq,
                                                                    int64_t max_blocks, int64_t reach,
                                                                    float* __restrict__ out) {
    constexpr int ROWS = QT * IDX_HEADS, RI = ROWS / 16, CJ = NB / 16, QS = ROWS + 4, KS = NB + 4;
    constexpr int QL = ROWS * S2_KC / 4 / 256, KL = NB * S2_KC / 4 / 256;   // float4 loads per thread
    static_assert(RI % 4 == 0 && CJ % 4 == 0 && QL >= 1 && KL >= 1, "tile");
    __shared__ __align__(16) float Qs[S2_KC][QS];
    __shared__ __align__(16) float Ks[S2_KC][KS];
    const int64_t q0 = (int64_t) blockIdx.y * QT, b0 = (int64_t) blockIdx.x * NB;
    const int64_t qlast = (q0 + QT < nq ? q0 + QT : nq) - 1;
    if (b0 >= steps[qlast * kStepCount + kStepNBid]) return;   // n_bid rises with the position
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    float acc[RI][CJ];
#pragma unroll
    for (int i = 0; i < RI; ++i)
#pragma unroll
        for (int j = 0; j < CJ; ++j) acc[i][j] = 0.0f;
    float4 qv[QL], kv[KL];
    auto load = [&](int kc) {
#pragma unroll
        for (int i = 0; i < QL; ++i) {
            const int idx = tid + i * 256, r = idx >> 3, k4 = idx & 7;
            qv[i] = make_float4(0.f, 0.f, 0.f, 0.f);
            if (q0 + (r >> 2) < nq)
                qv[i] = *reinterpret_cast<const float4*>(q_idx + (q0 * IDX_HEADS + r) * IDX_DIM + kc + k4 * 4);
        }
#pragma unroll
        for (int i = 0; i < KL; ++i) {
            const int idx = tid + i * 256, c = idx >> 3, k4 = idx & 7;
            kv[i] = make_float4(0.f, 0.f, 0.f, 0.f);
            if (b0 + c < reach) kv[i] = *reinterpret_cast<const float4*>(pooled + (b0 + c) * IDX_DIM + kc + k4 * 4);
        }
    };
    load(0);
#pragma unroll 1
    for (int kc = 0; kc < IDX_DIM; kc += S2_KC) {
#pragma unroll
        for (int i = 0; i < QL; ++i) {
            const int idx = tid + i * 256, r = idx >> 3, k4 = idx & 7;
            Qs[k4 * 4 + 0][r] = qv[i].x; Qs[k4 * 4 + 1][r] = qv[i].y; Qs[k4 * 4 + 2][r] = qv[i].z; Qs[k4 * 4 + 3][r] = qv[i].w;
        }
#pragma unroll
        for (int i = 0; i < KL; ++i) {
            const int idx = tid + i * 256, c = idx >> 3, k4 = idx & 7;
            Ks[k4 * 4 + 0][c] = kv[i].x; Ks[k4 * 4 + 1][c] = kv[i].y; Ks[k4 * 4 + 2][c] = kv[i].z; Ks[k4 * 4 + 3][c] = kv[i].w;
        }
        __syncthreads();
        if (kc + S2_KC < IDX_DIM) load(kc + S2_KC);   // in flight during this chunk's products
#pragma unroll 4
        for (int k = 0; k < S2_KC; ++k) {
            float qr[RI], kr[CJ];
#pragma unroll
            for (int m = 0; m < RI / 4; ++m) {
                const float4 a = *reinterpret_cast<const float4*>(&Qs[k][ty * RI + 4 * m]);
                qr[4 * m] = a.x; qr[4 * m + 1] = a.y; qr[4 * m + 2] = a.z; qr[4 * m + 3] = a.w;
            }
#pragma unroll
            for (int g = 0; g < CJ / 4; ++g) {
                const float4 b = *reinterpret_cast<const float4*>(&Ks[k][g * 64 + tx * 4]);
                kr[4 * g] = b.x; kr[4 * g + 1] = b.y; kr[4 * g + 2] = b.z; kr[4 * g + 3] = b.w;
            }
#pragma unroll
            for (int i = 0; i < RI; ++i)
#pragma unroll
                for (int j = 0; j < CJ; ++j) acc[i][j] = fmaf(qr[i], kr[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int qi = 0; qi < RI / 4; ++qi) {
        const int64_t q = q0 + ty * (RI / 4) + qi;
        if (q >= nq) continue;
        const int64_t n_bid = steps[q * kStepCount + kStepNBid];
#pragma unroll
        for (int j = 0; j < CJ; ++j) {
            const int64_t b = b0 + (j >> 2) * 64 + tx * 4 + (j & 3);
            if (b >= n_bid || b >= max_blocks) continue;
            float sc = 0.0f;
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const float d = acc[qi * 4 + h][j];
                sc += d > 0.0f ? d : 0.0f;
            }
            out[q * max_blocks + b] = sc;
        }
    }
}

// ---- the same top-k with each query's keys read once: 1,024 threads hold up to TK_PER consecutive blocks' keys in
// registers (contexts up to 4 * 1024 * TK_PER cells), per-warp histograms, block-wide scans. The selection rule is
// block_topk_kernel's (radix threshold, ties to the lowest index, cells ascending): identical ids.
constexpr int TK_T = 1024;
constexpr int TK_PER = 33;
constexpr int TK_PER_MAX = 66;

__device__ __forceinline__ int block_excl_scan(int v, int* s_warp, int& total) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) s_warp[warp] = x;
    __syncthreads();
    if (warp == 0) {
        int w = s_warp[lane];
        int z = w;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, z, o);
            if (lane >= o) z += y;
        }
        s_warp[lane] = z - w;               // exclusive per warp
        if (lane == 31) s_warp[32] = z;     // total
    }
    __syncthreads();
    const int r = s_warp[warp] + x - v;
    total = s_warp[32];
    __syncthreads();
    return r;
}

template <int PER>
__global__ void __launch_bounds__(TK_T) block_topk_reg_kernel(const float* __restrict__ scores,
                                                              const int32_t* __restrict__ steps, int64_t max_blocks,
                                                              int64_t cap, int32_t* __restrict__ ids) {
    __shared__ int hist[TK_T / 32][256];
    __shared__ int s_warp[33];
    __shared__ int s_digit, s_above;
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    if (n_kv <= width) {
        for (int64_t j = t; j < n_kv; j += TK_T) out[j] = (int32_t) j;
        return;
    }
    const float* sc = scores + qi * max_blocks;
    const int64_t nb = n_bid + 1;
    const int64_t per = (nb + TK_T - 1) / TK_T;       // <= PER (the caller checks)
    const int64_t b0 = (int64_t) t * per, b1 = (b0 + per < nb) ? b0 + per : nb;
    uint32_t key[PER];
#pragma unroll
    for (int j = 0; j < PER; ++j) key[j] = (b0 + j < b1) ? order_key(sc[b0 + j]) : 0u;
    auto weight = [&](int64_t b) -> int { return b < n_bid ? R : (int) (n_kv - n_bid * R); };
    uint32_t prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = lane; i < 256; i += 32) hist[warp][i] = 0;
        __syncwarp();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
#pragma unroll
        for (int j = 0; j < PER; ++j) {
            const int64_t b = b0 + j;
            if (b >= b1) break;
            const int w = weight(b);
            if (w == 0) continue;
            if ((key[j] & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[warp][(key[j] >> shift) & 255], w);
        }
        __syncthreads();
        if (t < 256) {                                // fold the warps' histograms into warp 0's
            int s = 0;
            for (int w2 = 0; w2 < TK_T / 32; ++w2) s += hist[w2][t];
            hist[0][t] = s;
        }
        __syncthreads();
        // the digit: the first bin from the top where the count above reaches `width` (bin 0 when none of 255..1
        // does).  Threads 0-255 (warps 0-7) prefix-sum the 256 bins in descending order instead of one thread
        // walking them: the same digit and count above.
        int v = 0, x = 0;
        if (t < 256) {
            v = hist[0][255 - t];
            x = v;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int y = __shfl_up_sync(0xffffffffu, x, o);
                if (lane >= o) x += y;
            }
            if (lane == 31) s_warp[warp] = x;
        }
        __syncthreads();
        if (t < 256) {
            int inc = x;
            for (int w2 = 0; w2 < warp; ++w2) inc += s_warp[w2];
            const int before = above + inc - v;
            if (before < width && (above + inc >= width || t == 255)) {
                s_digit = 255 - t;
                s_above = before;
            }
        }
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        __syncthreads();
    }
    const uint32_t thr = prefix;
    const int64_t eq_budget = width - above;
    int gt = 0, eq = 0;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int64_t b = b0 + j;
        if (b >= b1) break;
        const int w = weight(b);
        if (w == 0) continue;
        if (key[j] > thr) gt += w;
        else if (key[j] == thr) eq += w;
    }
    int tot;
    const int eq_before = block_excl_scan(eq, s_warp, tot);
    int64_t my_eq = eq_budget - eq_before;
    if (my_eq < 0) my_eq = 0;
    if (my_eq > eq) my_eq = eq;
    const int sel = gt + (int) my_eq;
    int64_t wpos = block_excl_scan(sel, s_warp, tot);
    int64_t eq_left = my_eq;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int64_t b = b0 + j;
        if (b >= b1) break;
        const int w = weight(b);
        if (w == 0) continue;
        if (key[j] > thr) {
            for (int c = 0; c < w; ++c) out[wpos++] = (int32_t) (b * R + c);
        } else if (key[j] == thr) {
            for (int c = 0; c < w && eq_left > 0; ++c, --eq_left) out[wpos++] = (int32_t) (b * R + c);
        }
    }
}

__global__ void __launch_bounds__(TK_T) block_topk_wide_kernel(const float* __restrict__ scores,
                                                               const int32_t* __restrict__ steps, int64_t max_blocks,
                                                               int64_t cap, int32_t* __restrict__ ids) {
    __shared__ int hist[TK_T / 32][256];
    __shared__ int s_gt[TK_T / 32], s_eq[TK_T / 32];
    __shared__ int s_digit, s_above;
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    if (n_kv <= width) {
        for (int64_t j = t; j < n_kv; j += TK_T) out[j] = (int32_t) j;
        return;
    }
    const float* sc = scores + qi * max_blocks;
    const int64_t nb = n_bid + 1;
    const int64_t per = (nb + TK_T - 1) / TK_T;       // rows of 32 blocks per warp
    auto weight = [&](int64_t b) -> int { return b < n_bid ? R : (int) (n_kv - n_bid * R); };
    uint32_t prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = lane; i < 256; i += 32) hist[warp][i] = 0;
        __syncwarp();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int64_t b = t; b < nb; b += TK_T) {
            const int w = weight(b);
            if (w == 0) continue;
            const uint32_t k = order_key(sc[b]);
            if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[warp][(k >> shift) & 255], w);
        }
        __syncthreads();
        if (t < 256) {                                // fold the warps' histograms into warp 0's
            int sum = 0;
            for (int w2 = 0; w2 < TK_T / 32; ++w2) sum += hist[w2][t];
            hist[0][t] = sum;
        }
        __syncthreads();
        if (t == 0) {
            int cum = above, d = 255;
            for (; d > 0; --d) {
                if (cum + hist[0][d] >= width) break;
                cum += hist[0][d];
            }
            s_digit = d;
            s_above = cum;
        }
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        __syncthreads();
    }
    const uint32_t thr = prefix;
    const int eq_budget = (int) (width - above);      // cells equal to thr that fit, lowest index first
    const int64_t w0 = (int64_t) warp * 32 * per;
    int gt = 0, eq = 0;
    for (int64_t b = w0 + lane; b < nb && b < w0 + 32 * per; b += 32) {
        const int w = weight(b);
        if (w == 0) continue;
        const uint32_t k = order_key(sc[b]);
        if (k > thr) gt += w;
        else if (k == thr) eq += w;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        gt += __shfl_xor_sync(0xffffffffu, gt, o);
        eq += __shfl_xor_sync(0xffffffffu, eq, o);
    }
    if (lane == 0) { s_gt[warp] = gt; s_eq[warp] = eq; }
    __syncthreads();
    if (t == 0) {                                     // per warp: the selected cells and the tied cells before it
        int eb = 0, sb = 0;
        for (int w2 = 0; w2 < TK_T / 32; ++w2) {
            const int g2 = s_gt[w2], e2 = s_eq[w2];
            const int take = eq_budget - eb < 0 ? 0 : (eq_budget - eb > e2 ? e2 : eq_budget - eb);
            s_gt[w2] = sb;
            s_eq[w2] = eb;
            sb += g2 + take;
            eb += e2;
        }
    }
    __syncthreads();
    int run_sel = s_gt[warp], run_eq = s_eq[warp];
    for (int64_t r0 = w0; r0 < nb && r0 < w0 + 32 * per; r0 += 32) {
        const int64_t b = r0 + lane;
        const int w = b < nb ? weight(b) : 0;
        const uint32_t k = w ? order_key(sc[b]) : 0u;
        const int my_gt = (w && k > thr) ? w : 0, my_eq = (w && k == thr) ? w : 0;
        if (__ballot_sync(0xffffffffu, (my_gt | my_eq) != 0) == 0u) continue;   // a row without a selected block
        int pe = my_eq;                               // tied cells up to and with this lane
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, pe, o);
            if (lane >= o) pe += y;
        }
        const int left = eq_budget - (run_eq + pe - my_eq);
        const int take = left < 0 ? 0 : (left > my_eq ? my_eq : left);
        const int my_sel = my_gt + take;
        int ps = my_sel;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, ps, o);
            if (lane >= o) ps += y;
        }
        int32_t* dst = out + run_sel + ps - my_sel;
        for (int c = 0; c < my_sel; ++c) dst[c] = (int32_t) (b * R + c);
        run_eq += __shfl_sync(0xffffffffu, pe, 31);
        run_sel += __shfl_sync(0xffffffffu, ps, 31);
    }
}

constexpr int MQ = 8;
__device__ __forceinline__ void block_scores_multi_body(const float* __restrict__ pooled,
                                                        const float* __restrict__ dead,
                                                        const float* __restrict__ q_idx,
                                                        const int32_t* __restrict__ steps, int nq, int64_t max_blocks,
                                                        float* __restrict__ out, bool early_exit,
                                                        const QsaScoreRows& srow) {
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
        // (#783, stuchapin909) a CTA whose first block is past the batch's largest n_bid has no work: the grid is a
        // fixed 256 CTAs and a decode window reaches only a few of them, so those return before staging the queries.
        // Every thread of the CTA takes the same branch (top and blockIdx are CTA-uniform), so the barrier is safe.
        if ((int64_t) blockIdx.x * SCORE_WARPS > top) return;
        for (int i = threadIdx.x; i < nq * IDX_HEADS * IDX_DIM; i += blockDim.x) qs[i] = q_idx[i];
        __syncthreads();
    }
    const int lane = threadIdx.x & 31;
    const int64_t wstride = (int64_t) gridDim.x * SCORE_WARPS;
    for (int64_t b = (int64_t) blockIdx.x * SCORE_WARPS + (threadIdx.x >> 5); b <= top && b < max_blocks; b += wstride) {
        // srow.n > 0: each query reads its own sequence's keys; else one set of keys for every query
        const bool own = srow.n > 0;
        const float4 kp = own ? float4{} : *reinterpret_cast<const float4*>(pooled + b * IDX_DIM + lane * 4);
        const float4 kd = own ? float4{} : *reinterpret_cast<const float4*>(dead + lane * 4);
        for (int qi = 0; qi < nq; ++qi) {
            const int64_t n_bid = s_nbid[qi];
            if (b > n_bid) continue;
            const float4 k4 = !own ? ((b == n_bid) ? kd : kp)
                            : (b == n_bid) ? *reinterpret_cast<const float4*>(srow.dead[qi] + lane * 4)
                                           : *reinterpret_cast<const float4*>(srow.pooled[qi] + b * IDX_DIM + lane * 4);
            const float* q = qs + qi * IDX_HEADS * IDX_DIM + lane * 4;
            float score = 0.0f;
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const float4 q4 = *reinterpret_cast<const float4*>(q + h * IDX_DIM);
                float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
                score += d > 0.0f ? d : 0.0f;
            }
            if (lane == 0) {
                if (b == n_bid && s_nkv[qi] % R != 0) score += 1e9f;
                out[qi * max_blocks + b] = score;
            }
        }
    }
}

__global__ void __launch_bounds__(SCORE_WARPS * 32) block_scores_multi_kernel(const float* __restrict__ pooled,
                                                                              const float* __restrict__ dead,
                                                                              const float* __restrict__ q_idx,
                                                                              const int32_t* __restrict__ steps, int nq,
                                                                              int64_t max_blocks, float* __restrict__ out,
                                                                              bool early_exit, QsaScoreRows srow = {}) {
    block_scores_multi_body(pooled, dead, q_idx, steps, nq, max_blocks, out, early_exit, srow);
}

// Wide decode windows (nq = 9..64, no active_blocks): tile block_scores_multi_body across blockIdx.y in groups of MQ.
// Preserves the exact 0-ULP per-(block, query) arithmetic and early_exit of block_scores_multi_kernel while avoiding
// launching up to (max_blocks / SCORE_WARPS) * nq empty CTAs in block_scores_kernel on large --max-context reservations.
__global__ void __launch_bounds__(SCORE_WARPS * 32) block_scores_multi_tiled_kernel(
    const float* __restrict__ pooled, const float* __restrict__ dead, const float* __restrict__ q_idx,
    const int32_t* __restrict__ steps, int nq_total, int64_t max_blocks, float* __restrict__ out, bool early_exit) {
    const int q0 = (int) blockIdx.y * MQ;
    const int nq = nq_total - q0 < MQ ? (nq_total - q0) : MQ;
    if (nq <= 0) return;
    block_scores_multi_body(pooled, dead, q_idx + (size_t) q0 * IDX_HEADS * IDX_DIM,
                            steps + (size_t) q0 * kStepCount, nq, max_blocks,
                            out + (size_t) q0 * (size_t) max_blocks, early_exit, {});
}

template <int NQ>
__device__ __forceinline__ void block_scores_rows_body(const float* __restrict__ pooled,
                                                       const float* __restrict__ dead,
                                                       const float* __restrict__ q_idx,
                                                       const int32_t* __restrict__ steps, int nq,
                                                       int64_t max_blocks, float* __restrict__ out) {
    __shared__ int64_t s_nkv[NQ], s_nbid[NQ];
    if (threadIdx.x < nq) {
        s_nkv[threadIdx.x] = steps[threadIdx.x * kStepCount + kStepNKv];
        s_nbid[threadIdx.x] = steps[threadIdx.x * kStepCount + kStepNBid];
    }
    __syncthreads();
    int64_t top = 0;
    for (int q = 0; q < nq; ++q) top = s_nbid[q] > top ? s_nbid[q] : top;
    if ((int64_t) blockIdx.x * SCORE_WARPS > top) return;   // the multi kernel's early exit (CTA-uniform)
    const int lane = threadIdx.x & 31;
    float4 qr[NQ][IDX_HEADS];
#pragma unroll
    for (int qi = 0; qi < NQ; ++qi)
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h)
            qr[qi][h] = qi < nq ? *reinterpret_cast<const float4*>(q_idx + qi * IDX_HEADS * IDX_DIM + h * IDX_DIM + lane * 4)
                                : make_float4(0.f, 0.f, 0.f, 0.f);
    const float4 kd = *reinterpret_cast<const float4*>(dead + lane * 4);
    const bool hi16 = (lane & 16) != 0, hi8 = (lane & 8) != 0;
    const int64_t wstride = (int64_t) gridDim.x * SCORE_WARPS;
    for (int64_t b = (int64_t) blockIdx.x * SCORE_WARPS + (threadIdx.x >> 5); b <= top && b < max_blocks; b += wstride) {
        const float4 kp = *reinterpret_cast<const float4*>(pooled + b * IDX_DIM + lane * 4);
#pragma unroll
        for (int qi = 0; qi < NQ; ++qi) {
            if (qi >= nq) break;
            const int64_t n_bid = s_nbid[qi];
            if (b > n_bid) continue;
            const float4 k4 = (b == n_bid) ? kd : kp;
            float d[IDX_HEADS];
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const float4 q4 = qr[qi][h];
                d[h] = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
            }
            // reduce-scatter: after xor 16 the lane keeps heads {0,1} (bit 4 clear) or {2,3}; after xor 8 one head
            float r2[2];
#pragma unroll
            for (int i = 0; i < 2; ++i)
                r2[i] = (hi16 ? d[i + 2] : d[i]) + __shfl_xor_sync(0xffffffffu, hi16 ? d[i] : d[i + 2], 16);
            float r = (hi8 ? r2[1] : r2[0]) + __shfl_xor_sync(0xffffffffu, hi8 ? r2[0] : r2[1], 8);
            r += __shfl_xor_sync(0xffffffffu, r, 4);
            r += __shfl_xor_sync(0xffffffffu, r, 2);
            r += __shfl_xor_sync(0xffffffffu, r, 1);
            // lane 8h holds head h's full sum: gather to lane 0 and add the relus in head order, as the warp kernel
            const float s1 = __shfl_sync(0xffffffffu, r, 8);
            const float s2 = __shfl_sync(0xffffffffu, r, 16);
            const float s3 = __shfl_sync(0xffffffffu, r, 24);
            if (lane == 0) {
                float score = 0.0f;
                score += r > 0.0f ? r : 0.0f;
                score += s1 > 0.0f ? s1 : 0.0f;
                score += s2 > 0.0f ? s2 : 0.0f;
                score += s3 > 0.0f ? s3 : 0.0f;
                if (b == n_bid && s_nkv[qi] % R != 0) score += 1e9f;
                out[qi * max_blocks + b] = score;
            }
        }
    }
}

template <int NQ>
__global__ void __launch_bounds__(SCORE_WARPS * 32) block_scores_rows_kernel(const float* __restrict__ pooled,
                                                                             const float* __restrict__ dead,
                                                                             const float* __restrict__ q_idx,
                                                                             const int32_t* __restrict__ steps, int nq,
                                                                             int64_t max_blocks, float* __restrict__ out) {
    block_scores_rows_body<NQ>(pooled, dead, q_idx, steps, nq, max_blocks, out);
}

bool scores_multi_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_SCORES_MULTI"); return v == nullptr || std::atoi(v) != 0; }();
    return on;
}
// STRATA_QSA_EARLY_EXIT=0 keeps the old staging (every CTA loads the queries first); the scores are the same bits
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
        static const bool rows_env = [] { const char* v = std::getenv("STRATA_QSA_ROWS"); return v != nullptr && v[0] == '1' && v[1] == '\0'; }();
        if (rows_env && qsa_block_scores_rows(pooled, dead, q_idx, steps, nq, max_blocks, s, scores, stream)) return;
        block_scores_multi_kernel<<<256, SCORE_WARPS * 32, 0, (cudaStream_t) stream>>>(pooled, dead, q_idx, steps, (int) nq,
                                                                                     max_blocks, scores, scores_early_exit());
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
    block_scores_kernel<<<grid, SCORE_WARPS * 32, 0, (cudaStream_t) stream>>>(pooled, dead, q_idx, steps, max_blocks,
                                                                              scores);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores: %s\n", cudaGetErrorString(e)); std::exit(1); }
}

bool qsa_block_scores_rows(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                           int64_t max_blocks, const QsaShapes& s, float* scores, void* stream) {
    if (nq <= 0) return true;
    if (nq > 4 || s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R) return false;
    cudaStream_t st = (cudaStream_t) stream;
    const int n = (int) nq;
    if (n == 1) block_scores_rows_kernel<1><<<256, SCORE_WARPS * 32, 0, st>>>(pooled, dead, q_idx, steps, n, max_blocks, scores);
    else if (n == 2) block_scores_rows_kernel<2><<<256, SCORE_WARPS * 32, 0, st>>>(pooled, dead, q_idx, steps, n, max_blocks, scores);
    else if (n == 3) block_scores_rows_kernel<3><<<256, SCORE_WARPS * 32, 0, st>>>(pooled, dead, q_idx, steps, n, max_blocks, scores);
    else block_scores_rows_kernel<4><<<256, SCORE_WARPS * 32, 0, st>>>(pooled, dead, q_idx, steps, n, max_blocks, scores);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores rows: %s\n", cudaGetErrorString(e)); std::exit(1); }
    return true;
}

void qsa_block_scores_rows(const QsaScoreRows& rows, const float* q_idx, const int32_t* steps, int64_t nq,
                           int64_t max_blocks, const QsaShapes& s, float* scores, void* stream) {
    if (nq <= 0) return;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || nq > MQ || rows.n != nq) {
        std::fprintf(stderr, "qsa_block_scores_rows: unsupported geometry\n");
        std::exit(1);
    }
    static const bool early = [] { const char* v = std::getenv("STRATA_QSA_EARLY_EXIT"); return v == nullptr || std::atoi(v) != 0; }();
    block_scores_multi_kernel<<<256, SCORE_WARPS * 32, 0, (cudaStream_t) stream>>>(nullptr, nullptr, q_idx, steps, (int) nq,
                                                                                 max_blocks, scores, early, rows);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores_rows: %s\n", cudaGetErrorString(e)); std::exit(1); }
}

bool qsa_block_scores_tc(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                         int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks) {
    if (nq <= 0) return true;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || nq > 65535 * TC_QT) return false;
    static const bool wmma_on = [] {
        const char* v = std::getenv("STRATA_SELECT_WMMA");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    static const int simt_v = [] {
        const char* v = std::getenv("STRATA_SELECT_SIMT");
        return v == nullptr ? 0 : v[0] == '1' ? 1 : v[0] == '2' ? 2 : 0;
    }();
    static const int64_t alt_min_env = [] {
        const char* v = std::getenv("STRATA_SELECT_ALT_MIN_TOKENS");
        return v != nullptr && v[0] != 0 ? (int64_t) std::atoll(v) : (int64_t) -1;
    }();
    if (simt_v != 0 || wmma_on) {
        const int64_t reach_all = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
        const int64_t min_tok = alt_min_env >= 0 ? alt_min_env : 0;
        if (reach_all * R < min_tok) return false;
    }
    if (simt_v != 0 && !(wmma_on && sel_gfx11_device())) {
        const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
        static std::atomic<bool> said{false};
        if (!said.exchange(true))
            std::fprintf(stderr, "qsa select: FP32 tiled scorer (STRATA_SELECT_SIMT=%d), tiles %s\n", simt_v,
                         simt_v == 2 ? "simt2 32x128 (#2071)" : "32/64/32/4");
        if (simt_v == 2) {
            const dim3 grid((unsigned) ((reach + 127) / 128), (unsigned) ((nq + 31) / 32));
            if (grid.y > 65535) return false;
            block_scores_simt2_kernel<32, 128><<<grid, 256, 0, (cudaStream_t) stream>>>(pooled, q_idx, steps, nq,
                                                                                       max_blocks, reach, scores);
            block_scores_tail_kernel<<<(unsigned) nq, 32, 0, (cudaStream_t) stream>>>(dead, q_idx, steps, max_blocks,
                                                                                    scores);
            const cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores (simt2): %s\n", cudaGetErrorString(e)); std::exit(1); }
            return true;
        }
        return block_scores_simt(pooled, dead, q_idx, steps, nq, max_blocks, reach, scores, (cudaStream_t) stream);
    }
    if (!wmma_on || !sel_gfx11_device()) return false;
    {
        const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
        const int64_t per = (int64_t) 4 * WITER * 16;
        const dim3 grid((unsigned) ((reach + per - 1) / per), (unsigned) ((nq + WQT - 1) / WQT));
        block_scores_wmma_kernel<<<grid, 128, 0, (cudaStream_t) stream>>>(pooled, q_idx, steps, nq, max_blocks, reach, scores);
        block_scores_tail_kernel<<<(unsigned) nq, 32, 0, (cudaStream_t) stream>>>(dead, q_idx, steps, max_blocks, scores);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores_tc: %s\n", cudaGetErrorString(e)); std::exit(1); }
        return true;
    }
}

void qsa_block_topk(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                    const QsaShapes& s, int32_t* ids, void* stream, int64_t active_blocks) {
    static const bool old = std::getenv("STRATA_TOPK_OLD") != nullptr;
    if (nq <= 0) return;
    const bool counted = active_blocks > 0;
    const int64_t reach = counted && active_blocks < max_blocks ? active_blocks : max_blocks;
    const int64_t fit = (int64_t) TK_T * (counted ? TK_PER_MAX : TK_PER);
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
    static const bool turing_wide = [] {
        const char* v = std::getenv("STRATA_TOPK_STREAM");
        return v == nullptr || v[0] != '0';
    }();
    if (reach > fit || (turing_wide && counted && reach > 22528)) {
        block_topk_wide_kernel<<<(unsigned) nq, TK_T, 0, (cudaStream_t) stream>>>(scores, steps, max_blocks, cap, ids);
    } else if (reach <= (int64_t) TK_T * TK_PER) {
        block_topk_reg_kernel<TK_PER><<<(unsigned) nq, TK_T, 0, (cudaStream_t) stream>>>(scores, steps, max_blocks, cap, ids);
    } else {
        block_topk_reg_kernel<TK_PER_MAX><<<(unsigned) nq, TK_T, 0, (cudaStream_t) stream>>>(scores, steps, max_blocks, cap, ids);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_topk: %s\n", cudaGetErrorString(e)); std::exit(1); }
}

namespace {

constexpr int kLsaShortlistCap = 4096;   // 4096 * 8 B = 32 KiB/query shortlist (vs 1.05 MiB/query full score row at 1M!)
constexpr int kLsaSampleCap = 10240;     // 10240 * 4 B = 40 KiB SMEM: EXACT 32-bit order keys (0 quantization widening!)
constexpr int kLsaSampleStride = 23;   // prime stride + stratified jitter prevents periodic aliasing
constexpr float kLsaSafetyDelta = 1e-4f;

inline bool lsa_env_truthy(const char* name) {
    const char* v = std::getenv(name);
    return v && v[0] && v[0] != '0' && v[0] != 'f' && v[0] != 'F' && v[0] != 'n' && v[0] != 'N';
}

__device__ __forceinline__ float lsa_float_from_order_key(uint32_t ok) {
    const uint32_t bits = (ok & 0x80000000u) ? (ok & 0x7fffffffu) : (~ok);
    return __uint_as_float(bits);
}

__device__ __forceinline__ int lsa_block_scan_256(int val, int* s_warp) {
    const int t = threadIdx.x;
    const int lane = t & 31, warp = t >> 5;
    int x = val;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, off);
        if (lane >= off) x += y;
    }
    if (lane == 31) s_warp[warp] = x;
    __syncthreads();
    if (warp == 0) {
        int w = lane < 8 ? s_warp[lane] : 0;
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, w, off);
            if (lane >= off) w += y;
        }
        if (lane < 8) s_warp[lane] = w;
    }
    __syncthreads();
    const int base = warp > 0 ? s_warp[warp - 1] : 0;
    __syncthreads();
    return base + x - val;
}

// Pass 1: Floyd-Rivest stride-24 register/SMEM exact 32-bit histogram -> conservative threshold theta[qi] (0 HBM score writes!)
__global__ void __launch_bounds__(256)
k_qsa_sample_threshold(const float* __restrict__ pooled, const float* __restrict__ q_idx,
                       const int32_t* __restrict__ steps, int64_t max_blocks,
                       int target_cands, float* __restrict__ theta_out,
                       int32_t* __restrict__ cnt_out, int32_t* __restrict__ fail_out) {
    __shared__ uint32_t s_ok[kLsaSampleCap];   // 40,960 B: exact 32-bit order keys (no 16-bit bin bloat!)
    __shared__ uint32_t s_hist[256];           //  1,024 B
    __shared__ int s_digit, s_above;
    const int64_t qi = blockIdx.x;
    const int t = threadIdx.x;
    const int lane = t & 31, warp = t >> 5;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv];
    const int64_t n_bid = st[kStepNBid];
    const int64_t width = st[kStepWidth];

    if (t == 0) {
        cnt_out[qi] = 0;
        fail_out[qi] = 0;
    }
    if (n_kv <= width || n_bid <= 512) {
        if (t == 0) theta_out[qi] = -FLT_MAX;
        return;
    }
    const int64_t nb = n_bid < max_blocks ? n_bid : max_blocks;
    int stride = kLsaSampleStride;
    while ((nb + stride - 1) / stride > kLsaSampleCap) stride += 6;
    const int n_samp = (int) ((nb + stride - 1) / stride);

    // Load this query's 4 indexer heads into registers (16 floats/lane)
    const float* qb = q_idx + qi * IDX_HEADS * IDX_DIM + lane * 4;
    float4 qh[IDX_HEADS];
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) qh[h] = *reinterpret_cast<const float4*>(qb + h * IDX_DIM);
    const bool hi16 = (lane & 16) != 0, hi8 = (lane & 8) != 0;

    // Stratified prime-stride scan computing exact sum_h ReLU(q_h . k_b) in registers using 6-shuffle reduce-scatter
    const int q_jit = (int) ((qi * 7) % stride);
    for (int si = warp; si < n_samp; si += 8) {
        int64_t b = (int64_t) si * stride + ((si * 13 + q_jit) % stride);
        if (b >= nb) b = nb - 1;
        const float4 k4 = *reinterpret_cast<const float4*>(pooled + b * IDX_DIM + lane * 4);
        float d[IDX_HEADS];
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) {
            d[h] = k4.x * qh[h].x + k4.y * qh[h].y + k4.z * qh[h].z + k4.w * qh[h].w;
        }
        float r2[2];
#pragma unroll
        for (int i = 0; i < 2; ++i)
            r2[i] = (hi16 ? d[i + 2] : d[i]) + __shfl_xor_sync(0xffffffffu, hi16 ? d[i] : d[i + 2], 16);
        float r = (hi8 ? r2[1] : r2[0]) + __shfl_xor_sync(0xffffffffu, hi8 ? r2[0] : r2[1], 8);
        r += __shfl_xor_sync(0xffffffffu, r, 4);
        r += __shfl_xor_sync(0xffffffffu, r, 2);
        r += __shfl_xor_sync(0xffffffffu, r, 1);
        const float s1 = __shfl_sync(0xffffffffu, r, 8);
        const float s2 = __shfl_sync(0xffffffffu, r, 16);
        const float s3 = __shfl_sync(0xffffffffu, r, 24);
        if (lane == 0) {
            float score = 0.0f;
            if (r > 0.0f) score += r;
            if (s1 > 0.0f) score += s1;
            if (s2 > 0.0f) score += s2;
            if (s3 > 0.0f) score += s3;
            s_ok[si] = order_key(score);
        }
    }
    __syncthreads();

    // Floyd-Rivest conservative sample rank admitting ~target_cands (768..1024) blocks
    int need = (target_cands + stride - 1) / stride + 4;
    if (need > n_samp) need = n_samp;
    if (need < 1) need = 1;

    // 4-pass 256-bin exact 32-bit radix select over s_ok[0..n_samp-1] (0 HBM traffic)
    uint32_t prefix = 0u;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        s_hist[t] = 0u;
        __syncthreads();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int i = t; i < n_samp; i += 256) {
            const uint32_t k = s_ok[i];
            if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&s_hist[(k >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (t == 0) {
            int cum = above, d = 255;
            for (; d > 0; --d) {
                if (cum + (int) s_hist[d] >= need) break;
                cum += (int) s_hist[d];
            }
            s_digit = d;
            s_above = cum;
        }
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        __syncthreads();
    }
    if (t == 0) {
        const float th = lsa_float_from_order_key(prefix);
        theta_out[qi] = th - kLsaSafetyDelta;
    }
}

// Pass 2 (Exact / Pre-sm80 / HIP): Exact FP32 warp dot products filtering score >= theta[qi] in registers
__global__ void __launch_bounds__(256)
k_qsa_fp32_shortlist(const float* __restrict__ pooled, const float* __restrict__ dead,
                     const float* __restrict__ q_idx, const int32_t* __restrict__ steps,
                     int64_t nq, int64_t max_blocks, int64_t reach,
                     const float* __restrict__ theta, uint64_t* __restrict__ shortlist,
                     int32_t* __restrict__ shortlist_cnt) {
    const int64_t qi = blockIdx.y;
    if (qi >= nq) return;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv];
    const int64_t n_bid = st[kStepNBid];
    const int64_t width = st[kStepWidth];
    if (n_kv <= width) return;

    const int t = threadIdx.x;
    const int lane = t & 31, warp = t >> 5;
    const float th = theta[qi];

    // Load query once per warp
    const float* qb = q_idx + qi * IDX_HEADS * IDX_DIM + lane * 4;
    float4 qh[IDX_HEADS];
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) qh[h] = *reinterpret_cast<const float4*>(qb + h * IDX_DIM);

    // Block 0, warp 0 appends the unfinished tail block n_bid (+1e9f) if present
    if (blockIdx.x == 0 && warp == 0 && (n_kv % R) != 0 && n_bid < max_blocks) {
        const float4 k4 = *reinterpret_cast<const float4*>(dead + lane * 4);
        float score = 0.0f;
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) {
            float d = k4.x * qh[h].x + k4.y * qh[h].y + k4.z * qh[h].z + k4.w * qh[h].w;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
            if (d > 0.0f) score += d;
        }
        if (lane == 0) {
            score += 1e9f;
            const int pos = atomicAdd(&shortlist_cnt[qi], 1);
            if (pos < kLsaShortlistCap) {
                shortlist[qi * kLsaShortlistCap + pos] =
                    ((uint64_t) order_key(score) << 32) | (uint64_t) (~(uint32_t) n_bid);
            }
        }
    }

    // Each CTA scans 256 blocks (8 warps x 32 blocks/warp), compacting survivors in SMEM
    __shared__ uint64_t s_buf[256];
    __shared__ int s_n;
    __shared__ int s_gbase;
    if (t == 0) s_n = 0;
    __syncthreads();

    const int64_t b_base = (int64_t) blockIdx.x * 256;
    const int64_t b_end = n_bid < reach ? n_bid : reach;
    const int64_t b_lim = b_end < max_blocks ? b_end : max_blocks;
    for (int step_b = 0; step_b < 32; ++step_b) {
        const int64_t b = b_base + step_b * 8 + warp;
        if (b >= b_lim) break;
        const float4 k4 = *reinterpret_cast<const float4*>(pooled + b * IDX_DIM + lane * 4);
        float score = 0.0f;
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) {
            float d = k4.x * qh[h].x + k4.y * qh[h].y + k4.z * qh[h].z + k4.w * qh[h].w;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
            if (d > 0.0f) score += d;
        }
        if (lane == 0 && score >= th) {
            const int lp = atomicAdd(&s_n, 1);
            if (lp < 256) s_buf[lp] = ((uint64_t) order_key(score) << 32) | (uint64_t) (~(uint32_t) b);
        }
    }
    __syncthreads();
    const int n_surv = s_n < 256 ? s_n : 256;
    if (n_surv > 0) {
        if (t == 0) s_gbase = atomicAdd(&shortlist_cnt[qi], n_surv);
        __syncthreads();
        const int gb = s_gbase;
        if (t < n_surv && gb + t < kLsaShortlistCap) {
            shortlist[qi * kLsaShortlistCap + gb + t] = s_buf[t];
        }
    }
}


// Pass 3: 4-pass 8-bit radix cutoff on packed (ordered_fp32(score) << 32) | (~block_id) emitting <= 2,051 cell indices
// without full sort (SORT_OUT=false in fast mode; SORT_OUT=true in exact mode sorts only the <=513 winning block IDs).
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
    const int64_t n_kv = st[kStepNKv];
    const int64_t n_bid = st[kStepNBid];
    const int64_t width = st[kStepWidth];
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

    auto weight = [&](uint32_t b) -> int {
        return (int64_t) b < n_bid ? R : (int) (n_kv - n_bid * R);
    };

    const uint64_t* src = shortlist + qi * kLsaShortlistCap;
    int my_cells = 0;
    for (int i = t; i < cnt; i += 256) {
        const uint64_t e = src[i];
        s_ent[i] = e;
        const uint32_t b = ~(uint32_t) e;
        my_cells += weight(b);
    }
    const int cells_before = lsa_block_scan_256(my_cells, s_warp);
    if (t == 255) s_eq_tot = cells_before + my_cells;
    __syncthreads();
    if (s_eq_tot < (int) width) {
        if (t == 0) fail_out[qi] = 1;
        return;
    }
    if (t == 0) fail_out[qi] = 0;

    // 4-pass 8-bit radix cutoff on upper 32 bits (ordered_fp32 score)
    uint32_t prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        s_hist[t] = 0;
        __syncthreads();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int i = t; i < cnt; i += 256) {
            const uint64_t e = s_ent[i];
            const uint32_t sk = (uint32_t) (e >> 32);
            if ((sk & hi_mask) == (prefix & hi_mask)) {
                const int w = weight(~(uint32_t) e);
                if (w > 0) atomicAdd(&s_hist[(sk >> shift) & 255u], (uint32_t) w);
            }
        }
        __syncthreads();
        if (t == 0) {
            int cum = above, d = 255;
            for (; d > 0; --d) {
                if (cum + (int) s_hist[d] >= (int) width) break;
                cum += (int) s_hist[d];
            }
            s_digit = d;
            s_above = cum;
        }
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        __syncthreads();
    }
    const uint32_t thr = prefix;
    const int eq_budget = (int) width - above;

    // Tie-break on lower 32 bits (~block_id) via 4-pass 8-bit radix cutoff only when eq_cells > eq_budget
    int my_eq = 0;
    for (int i = t; i < cnt; i += 256) {
        const uint64_t e = s_ent[i];
        if ((uint32_t) (e >> 32) == thr) my_eq += weight(~(uint32_t) e);
    }
    const int eq_pre = lsa_block_scan_256(my_eq, s_warp);
    if (t == 255) s_eq_tot = eq_pre + my_eq;
    __syncthreads();

    uint32_t id_thr = 0u;
    int id_eq_rem = eq_budget;
    const bool need_id_tie = (eq_budget > 0 && s_eq_tot > eq_budget);
    if (need_id_tie) {
        uint32_t id_pref = 0;
        int id_above = 0;
        for (int shift = 24; shift >= 0; shift -= 8) {
            s_hist[t] = 0;
            __syncthreads();
            const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
            for (int i = t; i < cnt; i += 256) {
                const uint64_t e = s_ent[i];
                if ((uint32_t) (e >> 32) == thr) {
                    const uint32_t inv_b = (uint32_t) e;
                    if ((inv_b & hi_mask) == (id_pref & hi_mask)) {
                        const int w = weight(~inv_b);
                        if (w > 0) atomicAdd(&s_hist[(inv_b >> shift) & 255u], (uint32_t) w);
                    }
                }
            }
            __syncthreads();
            if (t == 0) {
                int cum = id_above, d = 255;
                for (; d > 0; --d) {
                    if (cum + (int) s_hist[d] >= eq_budget) break;
                    cum += (int) s_hist[d];
                }
                s_digit = d;
                s_above = cum;
            }
            __syncthreads();
            id_pref |= (uint32_t) s_digit << shift;
            id_above = s_above;
            __syncthreads();
        }
        id_thr = id_pref;
        id_eq_rem = eq_budget - id_above;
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
        // Direct emit without any sort!
        int my_sel = 0;
        for (int i = t; i < cnt; i += 256) my_sel += take_cells(s_ent[i]);
        int wpos = lsa_block_scan_256(my_sel, s_warp);
        for (int i = t; i < cnt; i += 256) {
            const uint64_t e = s_ent[i];
            const int tk = take_cells(e);
            if (tk > 0) {
                const int64_t b = (int64_t) (~(uint32_t) e);
                for (int c = 0; c < tk; ++c) out[wpos++] = (int32_t) (b * R + c);
            }
        }
    } else {
        // Exact mode: collect <= 513 winning blocks (packed (b << 3) | tk) and sort only the winners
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
        for (int i = nw + t; i < n2; i += 256) s_win_b[i] = 0xffffffffu;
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
        // Emit cells in ascending block order
        int my_sel = 0;
        const int per = (nw + 255) / 256;
        const int i0 = t * per;
        const int i1 = i0 + per < nw ? i0 + per : nw;
        for (int i = i0; i < i1; ++i) my_sel += (int) (s_win_b[i] & 7u);
        int wpos = lsa_block_scan_256(my_sel, s_warp);
        for (int i = i0; i < i1; ++i) {
            const uint32_t packed = s_win_b[i];
            const int64_t b = (int64_t) (packed >> 3);
            const int tk = (int) (packed & 7u);
            for (int c = 0; c < tk; ++c) out[wpos++] = (int32_t) (b * R + c);
        }
    }
}

// On-GPU exact fallback (0 D2H sync, 0 score matrix): only runs for queries where fail[qi] != 0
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
        float sc = 0.0f;
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) {
            float d = k4.x * qh[h].x + k4.y * qh[h].y + k4.z * qh[h].z + k4.w * qh[h].w;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
            if (d > 0.0f) sc += d;
        }
        if (b == n_bid && (n_kv % R) != 0) sc += 1e9f;
        return order_key(sc);
    };

    uint32_t prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        s_hist[t] = 0;
        __syncthreads();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int64_t b = warp; b < nb; b += 8) {
            const int w = weight(b);
            if (w == 0) continue;
            const uint32_t sk = score_block(b);
            if (lane == 0 && (sk & hi_mask) == (prefix & hi_mask)) atomicAdd(&s_hist[(sk >> shift) & 255u], (uint32_t) w);
        }
        __syncthreads();
        if (t == 0) {
            int cum = above, d = 255;
            for (; d > 0; --d) {
                if (cum + (int) s_hist[d] >= (int) width) break;
                cum += (int) s_hist[d];
            }
            s_digit = d;
            s_above = cum;
        }
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        __syncthreads();
    }
    const uint32_t thr = prefix;
    const int eq_budget = (int) width - above;

    // Partition blocks contiguously across 8 warps so output is ascending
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

struct LsaDevBuf {
    void* ptr = nullptr;
    uint64_t bytes = 0;
};
LsaDevBuf g_lsa_buf[64];

void* lsa_get_scratch(int dev, uint64_t need) {
    if (dev < 0 || dev >= 64) return nullptr;
    if (g_lsa_buf[dev].bytes >= need && g_lsa_buf[dev].ptr) return g_lsa_buf[dev].ptr;
    if (g_lsa_buf[dev].ptr) {
        cudaFree(g_lsa_buf[dev].ptr);
        g_lsa_buf[dev].ptr = nullptr;
        g_lsa_buf[dev].bytes = 0;
    }
    if (cudaMalloc(&g_lsa_buf[dev].ptr, (size_t) need) != cudaSuccess) {
        cudaGetLastError();
        g_lsa_buf[dev].ptr = nullptr;
        return nullptr;
    }
    g_lsa_buf[dev].bytes = need;
    return g_lsa_buf[dev].ptr;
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
    const int64_t step = p >> 3;   // 0.125 * 2^e -> 1.000, 1.125, 1.250, ..., 2.000 * 2^e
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
    uint8_t* base = nullptr;
    if (scratch && scratch_bytes >= need) {
        base = static_cast<uint8_t*>(scratch);
    } else {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) { cudaGetLastError(); return false; }
        base = static_cast<uint8_t*>(lsa_get_scratch(dev, need));
        if (!base) return false;
    }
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

    // Pass 1: Floyd-Rivest stride-24 register/SMEM threshold estimation (0 HBM score writes!)
    k_qsa_sample_threshold<<<(unsigned) nq, 256, 0, st>>>(
        pooled, q_idx, steps, max_blocks, target_cands, d_theta, d_cnt, d_fail);

    // Pass 2: Tiled scan filtering score >= theta_i - 1e-4 in registers -> global shortlist
    {
        const dim3 grid((unsigned) ((reach + 255) / 256), (unsigned) nq);
        k_qsa_fp32_shortlist<<<grid, 256, 0, st>>>(
            pooled, dead, q_idx, steps, nq, max_blocks, reach, d_theta, d_shortlist, d_cnt);
    }

    // Pass 3: 4-pass 8-bit radix cutoff on packed (ordered_fp32(score) << 32) | (~block_id)
    if (exact) {
        k_qsa_radix64_expand<true><<<(unsigned) nq, 256, 0, st>>>(d_shortlist, d_cnt, steps, cap, ids, d_fail);
    } else {
        k_qsa_radix64_expand<false><<<(unsigned) nq, 256, 0, st>>>(d_shortlist, d_cnt, steps, cap, ids, d_fail);
    }

    // Automatic on-GPU fallback for any query that overflowed/underflowed shortlist (0 D2H sync!)
    k_qsa_lsa_fallback<<<(unsigned) nq, 256, 0, st>>>(pooled, dead, q_idx, steps, max_blocks, cap, d_fail, ids);

    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_block_select_lsa: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}


// =================================================================================================
// PR 3.3 (--qsa-lsa / STRATA_QSA_WARD_LSA): Opt-in Semantic Mutual-NN Ward Clustering
// =================================================================================================
namespace {

std::atomic<int> g_ward_lsa_override{-1};   // -1 = env, 0 = off, 1 = on (--qsa-lsa)

__device__ __forceinline__ uint16_t ward_f32_to_bf16(float x) {
    const uint32_t bits = __float_as_uint(x);
    const uint32_t lsb = (bits >> 16) & 1u;
    return (uint16_t) ((bits + 0x7fffu + lsb) >> 16);
}

__device__ __forceinline__ float ward_bf16_to_f32(uint16_t h) {
    return __uint_as_float(((uint32_t) h) << 16);
}

// Parallel Mutual-Nearest-Neighbor Ward Clustering of one 512-token window (128 4-token blocks -> 64 BF16 centroids,
// max 8 blocks/centroid). Window 0 pins the first 4 sink blocks (0..3) as exact unmerged singletons.
// Grid: (n_windows), Block: 128 threads (1 thread per initial block).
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

    // 32 KiB BF16 keys + 4 KiB members + ~2 KiB metadata = ~38.5 KiB static SMEM (<= 48 KiB on all SMs)
    __shared__ uint16_t s_key[kWardWinBlocks][IDX_DIM];
    __shared__ float s_norm2[kWardWinBlocks];
    __shared__ int32_t s_mem[kWardWinBlocks][kWardMaxMembers];
    __shared__ uint8_t s_cnt[kWardWinBlocks];
    __shared__ uint8_t s_alive[kWardWinBlocks];
    __shared__ uint8_t s_pin[kWardWinBlocks];
    __shared__ int16_t s_nn[kWardWinBlocks];
    __shared__ float s_nn_cost[kWardWinBlocks];
    __shared__ uint8_t s_merge[kWardWinBlocks];
    __shared__ int s_active;

    const int i = threadIdx.x;   // 0..127
    const int b_base = win * kWardWinBlocks;

    // Load 128 block keys into BF16 SMEM and compute L2 norm^2
    const float* src = ix_pooled + (size_t) (b_base + i) * IDX_DIM;
    float n2 = 0.0f;
    for (int d = 0; d < IDX_DIM; ++d) {
        const uint16_t h = ward_f32_to_bf16(src[d]);
        s_key[i][d] = h;
        const float v = ward_bf16_to_f32(h);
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

    // Parallel Mutual-NN Ward Clustering rounds until exactly 64 centroids remain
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
                    dot = fmaf(ward_bf16_to_f32(s_key[i][d]), ward_bf16_to_f32(s_key[j][d]), dot);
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
            int cand[kWardWinBlocks];
            int nc = 0;
            for (int a = 0; a < kWardWinBlocks; ++a) {
                const int b = (int) s_nn[a];
                if (b > a && s_alive[a] && s_alive[b] && (int) s_nn[b] == a) {
                    cand[nc++] = a;
                }
            }
            if (nc == 0) {
                // Fallback when no mutual-NN pair remains: pick the single lowest-cost valid pair
                int ga = -1;
                float gc = FLT_MAX;
                for (int a = 0; a < kWardWinBlocks; ++a) {
                    if (s_alive[a] && s_nn[a] >= 0 && s_nn_cost[a] < gc) {
                        gc = s_nn_cost[a];
                        ga = a;
                    }
                }
                if (ga >= 0) {
                    s_merge[ga] = 1;
                    s_active -= 1;
                } else {
                    s_active = kWardCentroids;   // no valid merge left (capacity cap)
                }
            } else if (nc <= need) {
                for (int k = 0; k < nc; ++k) s_merge[cand[k]] = 1;
                s_active -= nc;
            } else {
                // Select the `need` lowest-cost mutual-NN pairs (nc <= 64, simple partial selection)
                for (int k = 0; k < need; ++k) {
                    int bi = k;
                    for (int m = k + 1; m < nc; ++m) {
                        if (s_nn_cost[cand[m]] < s_nn_cost[cand[bi]]) bi = m;
                    }
                    const int tmp = cand[k]; cand[k] = cand[bi]; cand[bi] = tmp;
                    s_merge[cand[k]] = 1;
                }
                s_active -= need;
            }
        }
        __syncthreads();

        // Execute selected mutual-NN merges in parallel (pairs are strictly disjoint!)
        if (s_merge[i]) {
            const int j = (int) s_nn[i];
            const int ni = (int) s_cnt[i];
            const int nj = (int) s_cnt[j];
            const int nt = ni + nj;
            const float wi = (float) ni / (float) nt;
            const float wj = (float) nj / (float) nt;
            float new_n2 = 0.0f;
            for (int d = 0; d < IDX_DIM; ++d) {
                const float v = wi * ward_bf16_to_f32(s_key[i][d]) + wj * ward_bf16_to_f32(s_key[j][d]);
                const uint16_t h = ward_f32_to_bf16(v);
                s_key[i][d] = h;
                const float vh = ward_bf16_to_f32(h);
                new_n2 = fmaf(vh, vh, new_n2);
            }
            s_norm2[i] = new_n2;
            for (int m = 0; m < nj && (ni + m) < kWardMaxMembers; ++m) {
                s_mem[i][ni + m] = s_mem[j][m];
            }
            s_cnt[i] = (uint8_t) nt;
            s_alive[j] = 0;
        }
        __syncthreads();
    }

    // Compact remaining <= 64 alive centroids to global Ward state
    __shared__ int s_out_idx[kWardWinBlocks];
    if (i == 0) {
        int out_c = 0;
        for (int a = 0; a < kWardWinBlocks; ++a) {
            if (s_alive[a] && out_c < kWardCentroids) s_out_idx[a] = out_c++;
            else s_out_idx[a] = -1;
        }
    }
    __syncthreads();

    const int oc = s_out_idx[i];
    if (oc >= 0) {
        const size_t gid = (size_t) win * kWardCentroids + (size_t) oc;
        uint16_t* dst_k = st.centroids + gid * IDX_DIM;
        for (int d = 0; d < IDX_DIM; ++d) dst_k[d] = s_key[i][d];
        int32_t* dst_m = st.members + gid * kWardMaxMembers;
        for (int m = 0; m < kWardMaxMembers; ++m) dst_m[m] = s_mem[i][m];
        st.member_cnt[gid] = s_cnt[i];
    }
    __syncthreads();
    if (i == 0) atomicMax(st.clustered_wins, win + 1);
}


// Generic warp fallback scorer (HIP / pre-sm80 / small nq < 8): scores centroids + exact recent tail
__global__ void __launch_bounds__(256)
k_qsa_ward_score_items(QsaWardState ward, const float* __restrict__ ix_pooled, const float* __restrict__ dead,
                       const float* __restrict__ q_idx, const int32_t* __restrict__ steps,
                       int64_t nq, int64_t max_blocks, int64_t item_stride,
                       float* __restrict__ item_scores) {
    const int64_t qi = blockIdx.y;
    if (qi >= nq) return;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv];
    const int64_t n_bid = st[kStepNBid];
    const int64_t width = st[kStepWidth];
    if (n_kv <= width) return;

    const int cw_all = *ward.clustered_wins;
    const int cw_q = (int) ((n_bid >= kWardWinBlocks + kWardExactTailBlocks)
                                ? ((n_bid - kWardExactTailBlocks) / kWardWinBlocks)
                                : 0);
    const int cw = cw_all < cw_q ? cw_all : cw_q;
    const int64_t n_cent = (int64_t) cw * kWardCentroids;
    const int64_t b_exact0 = (int64_t) cw * kWardWinBlocks;
    const int64_t n_exact = (n_bid + 1) - b_exact0;
    const int64_t n_items = n_cent + n_exact;

    const int64_t idx = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    if (idx >= n_items || idx >= item_stride) return;
    const int lane = threadIdx.x & 31;

    float k4v[4];
    bool is_tail_boost = false;
    if (idx < n_cent) {
        const uint16_t* ck = ward.centroids + idx * IDX_DIM + lane * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) k4v[j] = ward_bf16_to_f32(ck[j]);
    } else {
        const int64_t b = b_exact0 + (idx - n_cent);
        if (b >= max_blocks) return;
        const float* key = (b == n_bid) ? dead : (ix_pooled + b * IDX_DIM);
        const float4 kv = *reinterpret_cast<const float4*>(key + lane * 4);
        k4v[0] = kv.x; k4v[1] = kv.y; k4v[2] = kv.z; k4v[3] = kv.w;
        is_tail_boost = (b == n_bid && (n_kv % R) != 0);
    }

    const float* qb = q_idx + qi * IDX_HEADS * IDX_DIM + lane * 4;
    float score = 0.0f;
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) {
        const float4 q4 = *reinterpret_cast<const float4*>(qb + h * IDX_DIM);
        float d = k4v[0] * q4.x + k4v[1] * q4.y + k4v[2] * q4.z + k4v[3] * q4.w;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
        if (d > 0.0f) score += d;
    }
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

__device__ __forceinline__ int ward_block_scan_512(int val, int* s_warp) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int x = val;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, off);
        if (lane >= off) x += y;
    }
    if (lane == 31) s_warp[warp] = x;
    __syncthreads();
    int prev = 0;
#pragma unroll
    for (int w = 0; w < kWardTkWarps; ++w) {
        if (w < warp) prev += s_warp[w];
    }
    __syncthreads();
    return prev + x - val;
}

// 2-pass 512-thread 12-bit + SMEM candidate radix select over Ward centroids + exact tail blocks, expanding winners.
// Zero item_weights HBM buffer (reads 1-byte member_cnt directly from L2). Grid: (nq), Block: 512.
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
    const int64_t n_kv = st[kStepNKv];
    const int64_t n_bid = st[kStepNBid];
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

    const float* sc = item_scores + qi * item_stride;

    // Pass 0: 12-bit 4096-bin coalesced histogram (1 global read of item_scores)
#pragma unroll
    for (int i = t; i < kWardTkBins; i += kWardTkT) U.hist[i] = 0;
    __syncthreads();
    for (int64_t i = t; i < n_items; i += kWardTkT) {
        const int w = item_weight(i);
        if (w > 0) atomicAdd(&U.hist[order_key(sc[i]) >> 20], w);
    }
    __syncthreads();

    int local = 0;
    const int base_desc = (kWardTkBins - 1) - 8 * t;
#pragma unroll
    for (int j = 0; j < 8; ++j) local += U.hist[base_desc - j];
    int x = local;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) s_wscan[warp] = x;
    __syncthreads();
    int prev = 0;
#pragma unroll
    for (int w2 = 0; w2 < kWardTkWarps; ++w2) {
        if (w2 < warp) prev += s_wscan[w2];
    }
    const int before_t = prev + x - local;
    const int after_t = prev + x;
    if (before_t < width && (after_t >= width || t == kWardTkT - 1)) {
        int cum = before_t, found = base_desc - 7, found_before = cum, found_cnt = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int bin = base_desc - j;
            const int cnt = U.hist[bin];
            if (cum + cnt >= width) {
                found = bin; found_before = cum; found_cnt = cnt; break;
            }
            cum += cnt;
        }
        s_d0 = found; s_above0 = found_before; s_eq0 = found_cnt;
    }
    __syncthreads();

    const uint32_t d0 = (uint32_t) s_d0;
    const int above0 = s_above0;
    const int eq0 = s_eq0;

    // Pass 1: Compact hi > d0 winners and hi == d0 border candidates into SMEM (2nd and FINAL global read!)
    if (eq0 <= kWardTkMaxCand * R) {
        if (t == 0) { s_n_win = 0; s_n_cand = 0; }
        __syncthreads();
        for (int64_t i = t; i < n_items; i += kWardTkT) {
            const int w = item_weight(i);
            if (w <= 0) continue;
            const uint32_t k = order_key(sc[i]);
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
            uint32_t prefix = d0 << 20;
            int above = above0;
            const int shifts[3] = {12, 4, 0};
            const uint32_t masks[3] = {0xffu, 0xffu, 0x0fu};
            const uint32_t hmasks[3] = {0xfff00000u, 0xfffff000u, 0xfffffff0u};
#pragma unroll
            for (int pass = 0; pass < 3; ++pass) {
                const int sh = shifts[pass];
                const uint32_t mk = masks[pass];
                const uint32_t hmk = hmasks[pass];
                if (t < 256) s_h2[t] = 0;
                __syncthreads();
                for (int i = t; i < n_cand; i += kWardTkT) {
                    const uint32_t k = U.c.ckey[i];
                    if ((k & hmk) == prefix) atomicAdd(&s_h2[(k >> sh) & mk], item_weight(U.c.cidx[i]));
                }
                __syncthreads();
                if (t == 0) {
                    int cum = above, d = (int) mk;
                    for (; d > 0; --d) {
                        if (cum + s_h2[d] >= width) break;
                        cum += s_h2[d];
                    }
                    s_digit = d; s_above = cum;
                }
                __syncthreads();
                prefix |= ((uint32_t) s_digit << sh);
                above = s_above;
                __syncthreads();
            }
            const uint32_t thr = prefix;
            int eq_budget = width - above;
            for (int i = t; i < n_cand; i += kWardTkT) {
                if (U.c.ckey[i] > thr) {
                    const int p = atomicAdd(&s_n_win, 1);
                    if (p < kWardTkMaxWin) {
                        s_win_idx[p] = U.c.cidx[i];
                        s_win_tk[p] = item_weight(U.c.cidx[i]);
                    }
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
            int wpos = ward_block_scan_512(my_sel, s_wscan);
            for (int i = i0; i < i1; ++i) {
                const int64_t idx = (int64_t) s_win_idx[i];
                const int take = s_win_tk[i];
                if (idx < n_cent) {
                    const int mc = (int) ward.member_cnt[idx];
                    const int32_t* mem = ward.members + idx * kWardMaxMembers;
                    int rem = take;
                    for (int m = 0; m < mc && rem > 0; ++m) {
                        const int64_t b = mem[m];
                        if (b < 0) continue;
                        const int cw_b = (b < n_bid) ? R : w_tail;
                        const int tk = rem < cw_b ? rem : cw_b;
                        for (int c = 0; c < tk && wpos < (int) cap; ++c) out[wpos++] = (int32_t) (b * R + c);
                        rem -= tk;
                    }
                } else {
                    const int64_t b = b_exact0 + (idx - n_cent);
                    for (int c = 0; c < take && wpos < (int) cap; ++c) out[wpos++] = (int32_t) (b * R + c);
                }
            }
            return;
        }
    }

    // Exact global fallback for degenerate distributions (many identical scores in d0)
    uint32_t prefix = d0 << 20;
    int above = above0;
    const int f_shifts[3] = {12, 4, 0};
    const uint32_t f_masks[3] = {0xffu, 0xffu, 0x0fu};
    const uint32_t f_hmasks[3] = {0xfff00000u, 0xfffff000u, 0xfffffff0u};
    for (int pass = 0; pass < 3; ++pass) {
        const int sh = f_shifts[pass];
        const uint32_t mk = f_masks[pass];
        const uint32_t hmk = f_hmasks[pass];
        if (t < 256) s_h2[t] = 0;
        __syncthreads();
        for (int64_t i = t; i < n_items; i += kWardTkT) {
            const int w = item_weight(i);
            if (w <= 0) continue;
            const uint32_t k = order_key(sc[i]);
            if ((k & hmk) == prefix) atomicAdd(&s_h2[(k >> sh) & mk], w);
        }
        __syncthreads();
        if (t == 0) {
            int cum = above, d = (int) mk;
            for (; d > 0; --d) {
                if (cum + s_h2[d] >= width) break;
                cum += s_h2[d];
            }
            s_digit = d; s_above = cum;
        }
        __syncthreads();
        prefix |= ((uint32_t) s_digit << sh);
        above = s_above;
        __syncthreads();
    }
    const uint32_t thr = prefix;
    const int eq_budget = width - above;
    const int64_t per = (n_items + kWardTkT - 1) / kWardTkT;
    const int64_t i0 = (int64_t) t * per;
    const int64_t i1 = (i0 + per < n_items) ? (i0 + per) : n_items;
    int gt = 0, eq = 0;
    for (int64_t i = i0; i < i1; ++i) {
        const int w = item_weight(i);
        if (w <= 0) continue;
        const uint32_t k = order_key(sc[i]);
        if (k > thr) gt += w;
        else if (k == thr) eq += w;
    }
    const int eq_before = ward_block_scan_512(eq, s_wscan);
    int my_eq = eq_budget - eq_before;
    if (my_eq < 0) my_eq = 0;
    if (my_eq > eq) my_eq = eq;
    const int my_sel = gt + my_eq;
    int wpos = ward_block_scan_512(my_sel, s_wscan);
    int eq_left = my_eq;
    for (int64_t i = i0; i < i1; ++i) {
        const int w = item_weight(i);
        if (w <= 0) continue;
        const uint32_t k = order_key(sc[i]);
        int take = 0;
        if (k > thr) take = w;
        else if (k == thr && eq_left > 0) {
            take = eq_left < w ? eq_left : w;
            eq_left -= take;
        }
        if (take <= 0) continue;
        if (i < n_cent) {
            const int mc = (int) ward.member_cnt[i];
            const int32_t* mem = ward.members + i * kWardMaxMembers;
            int rem = take;
            for (int m = 0; m < mc && rem > 0; ++m) {
                const int64_t b = mem[m];
                if (b < 0) continue;
                const int cw_b = (b < n_bid) ? R : w_tail;
                const int tk = rem < cw_b ? rem : cw_b;
                for (int c = 0; c < tk && wpos < (int) cap; ++c) out[wpos++] = (int32_t) (b * R + c);
                rem -= tk;
            }
        } else {
            const int64_t b = b_exact0 + (i - n_cent);
            for (int c = 0; c < take && wpos < (int) cap; ++c) out[wpos++] = (int32_t) (b * R + c);
        }
    }
}

struct WardScratchDev {
    void* ptr = nullptr;
    uint64_t bytes = 0;
};
WardScratchDev g_ward_sc[64];

void* ward_get_scratch(int dev, uint64_t need) {
    if (dev < 0 || dev >= 64) return nullptr;
    if (g_ward_sc[dev].bytes >= need && g_ward_sc[dev].ptr) return g_ward_sc[dev].ptr;
    if (g_ward_sc[dev].ptr) {
        cudaFree(g_ward_sc[dev].ptr);
        g_ward_sc[dev].ptr = nullptr;
        g_ward_sc[dev].bytes = 0;
    }
    if (cudaMalloc(&g_ward_sc[dev].ptr, (size_t) need) != cudaSuccess) {
        cudaGetLastError();
        g_ward_sc[dev].ptr = nullptr;
        return nullptr;
    }
    g_ward_sc[dev].bytes = need;
    return g_ward_sc[dev].ptr;
}

}  // namespace

void qsa_ward_lsa_set(bool on) { g_ward_lsa_override.store(on ? 1 : 0, std::memory_order_release); }

bool qsa_ward_lsa_enabled() {
    // Strictly opt-in ONLY (default OFF even under STRATA_Q4_ARCH=1; disabled in EXACT mode)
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
    if (max_wins <= 0) {
        out.clustered_wins = reinterpret_cast<int32_t*>(base);
        return true;
    }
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
    // Launch across [0..lim-1]; already-clustered windows return on thread 0 in <100 ns (zero D2H sync)
    k_qsa_ward_cluster_window<<<(unsigned) lim, 128, 0, (cudaStream_t) stream>>>(ix_pooled, 0, lim, nullptr, st);
}

void qsa_ward_cluster_dev_step(const float* ix_pooled, const int32_t* d_step, const QsaWardState& st, void* stream) {
    if (!ix_pooled || !d_step || !st.centroids || !st.clustered_wins || st.max_wins <= 0) return;
    // Check latest possible window inside graph without host sync; returns immediately if already clustered
    k_qsa_ward_cluster_window<<<(unsigned) st.max_wins, 128, 0, (cudaStream_t) stream>>>(
        ix_pooled, 0, st.max_wins, d_step, st);
}

bool qsa_block_select_ward_lsa(const QsaWardState& ward, const float* ix_pooled, const float* dead,
                               const float* q_idx, const int32_t* steps, int64_t nq, int64_t max_blocks,
                               int64_t cap, const QsaShapes& s, int32_t* ids, void* stream,
                               int64_t active_blocks) {
    if (nq <= 0) return true;
    if (!ward.centroids || !ward.clustered_wins || ward.max_wins <= 0 ||
        s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R ||
        cap < qsa_selection_width(kTopkMaxCells, s) || !ix_pooled || !dead || !q_idx || !steps || !ids) {
        return false;
    }
    const int64_t reach = (active_blocks > 0 && active_blocks < max_blocks) ? active_blocks : max_blocks;
    if (reach < kWardWinBlocks + kWardExactTailBlocks) return false;
    // Upper bound on items per query: est_wins * 64 + exact tail (approx reach/2 + 256)
    const int64_t est_wins = (reach - kWardExactTailBlocks) / kWardWinBlocks;
    const int64_t max_cent = est_wins * kWardCentroids;
    const int64_t item_stride = max_cent + (reach - est_wins * kWardWinBlocks) + 16;
    const auto al16 = [](uint64_t x) { return (x + 15ull) & ~15ull; };
    const uint64_t sc_bytes = al16((uint64_t) nq * (uint64_t) item_stride * sizeof(float));
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { cudaGetLastError(); return false; }
    float* d_sc = static_cast<float*>(ward_get_scratch(dev, sc_bytes));
    if (!d_sc) return false;
    cudaStream_t st = (cudaStream_t) stream;

    {
        const dim3 gscore((unsigned) ((item_stride + 7) / 8), (unsigned) nq);
        k_qsa_ward_score_items<<<gscore, 256, 0, st>>>(
            ward, ix_pooled, dead, q_idx, steps, nq, max_blocks, item_stride, d_sc);
    }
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
