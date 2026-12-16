// src/q4lite/q4_attn.cu - QSA attention for Qwen4-35B-A3B on gfx1103 HIP (tiled FP16 WMMA FlashAttention for prefill,
// WMMA QSA block scorer, exact-union shared-KV verify attention, graph-capturable decode/window/tree paths).
#include "q4_attn.hpp"
#include "q4_halo.hpp"
#include "q4/runtime_config.hpp"
#include "q4_qsa_two_pass.cuh"
#include "strata/kernels/pm/qsa_attn_engine.cuh"
#include "q4/kfd_replay.hpp"
#include "q4/mem_pool.hpp"

#include "strata/core/geometry.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/kv_fp8.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/rope.hpp"
#include "strata/kernels/rope_scaling.hpp"

#include <cuda_fp16.h>

#include <algorithm>
#include <cfloat>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace strata::q4lite {
namespace K = strata::kernels;
namespace pm = strata::kernels::pm;
namespace {

constexpr float kEps = 1e-6f;
constexpr int kTail = 3;   // ixb - 1

inline size_t al16(size_t x) { return (x + 15) & ~size_t(15); }

float* g_cos = nullptr;
float* g_sin = nullptr;
bool g_rope_from_pool = false;

bool shape_ok(const AttnShape& s, std::string& err) {
    const auto& g = strata::core::kCompiledGeometry;
    if (s.nh != g.n_head || s.nkv != g.n_head_kv || s.hd != g.head_dim || s.n_rot != g.n_rot || s.ixh != g.idx_q_heads || s.ixd != g.idx_key_dim ||
        s.ixb != g.idx_block || s.ix_budget != g.idx_top_k) {
        err = "attn: the shape differs from the compiled geometry (core/geometry.hpp)";
        return false;
    }
    return true;
}
bool launch_ok(std::string& err, const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}

K::QsaShapes qshapes(const AttnShape& s) {
    K::QsaShapes q = K::qsa_real_shapes();   // page_size 4
    q.n_head = s.nh; q.n_head_kv = s.nkv; q.head_dim = s.hd; q.n_rot = s.n_rot;
    q.idx_n_head = s.ixh; q.idx_dim = s.ixd; q.idx_block = s.ixb; q.idx_top_k = s.ix_budget;
    return q;
}

// The prompt path's decode-kernel attention runs in batches of this many queries (the scratch holds that many queries'
// partials).  Default 32 (saves ~116 MiB per engine/MTP arena since prefill uses zero-scratch pf_fa_wmma;
// STRATA_HALO_Q4_ATTN_BATCH overrides, 32..1024).
int attn_batch_of(int max_n) {
    const int want = std::max(32, std::min(1024, halo_q4_env_sub_int("STRATA_HALO_Q4_ATTN_BATCH", 32)));
    return std::max(32, std::min(want, max_n));
}

#if defined(__HIPCC__)
// Tail block exact FP32 dead-key score + 1e9 bonus (pairs with pm::k_qsa_block_scores_wmma_lowv)
__global__ void __launch_bounds__(32)
k_q4_qsa_block_scores_tail(const float* __restrict__ ix_dead, const float* __restrict__ qi,
                           const int32_t* __restrict__ steps, int max_blocks, float* __restrict__ scores) {
    const int qid = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    const int n_kv = __ldg(steps + static_cast<size_t>(qid) * K::kStepCount + K::kStepNKv);
    const int n_bid = __ldg(steps + static_cast<size_t>(qid) * K::kStepCount + K::kStepNBid);
    if (n_bid >= max_blocks) return;
    const float4 k4 = *reinterpret_cast<const float4*>(ix_dead + lane * 4);
    const float* q = qi + static_cast<size_t>(qid) * 4 * 128 + lane * 4;
    float score = 0.0f;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        const float4 q4 = *reinterpret_cast<const float4*>(q + h * 128);
        float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
        d = pm::pm_qsa_warp_sum(d);
        score += d > 0.0f ? d : 0.0f;
    }
    if (lane == 0) {
        if ((n_kv & 3) != 0) score += 1e9f;
        scores[static_cast<size_t>(qid) * max_blocks + n_bid] = score;
    }
}

inline bool pf_fa_wmma_enabled() {
#if STRATA_WMMA_GFX11
    return Q4RuntimeConfig::get().pf_attn_wmma;
#else
    return false;
#endif
}

inline bool pf_score_wmma_enabled() {
#if STRATA_WMMA_GFX11
    return Q4RuntimeConfig::get().score_wmma;
#else
    return false;
#endif
}

inline bool verify_union_enabled() {
    return Q4RuntimeConfig::get().verify_union;
}

inline bool verify_union_wmma_enabled() {
#if STRATA_WMMA_GFX11
    return Q4RuntimeConfig::get().verify_wmma;
#else
    return false;
#endif
}

template <int KV_MODE>
inline void launch_prefill_gqa_wmma(const float* q, const K::QsaAttnPools& pools, const int32_t* ids,
                                    const int32_t* steps, const float* q_proj, float* out,
                                    int N, int pos0, int nkv, int cap, int bm_rows, bool causal,
                                    cudaStream_t stream) {
    if (N <= 0) return;
    if (bm_rows == 16) {
        const dim3 grid(static_cast<unsigned>((N + 1) / 2), static_cast<unsigned>(nkv));
        pm::k_qsa_gqa_wmma_attn<KV_MODE, 16, false><<<grid, 128, 0, stream>>>(
            q, pools, ids, steps, nullptr, q_proj, out, nullptr, nullptr,
            N, pos0, nkv, cap, 1, causal);
    } else {
        const dim3 grid(static_cast<unsigned>((N + 3) / 4), static_cast<unsigned>(nkv));
        pm::k_qsa_gqa_wmma_attn<KV_MODE, 32, false><<<grid, 256, 0, stream>>>(
            q, pools, ids, steps, nullptr, q_proj, out, nullptr, nullptr,
            N, pos0, nkv, cap, 1, causal);
    }
}

// Unified Performance-Model-Driven Verify-Union Attention (N = 2..16, linear & tree, ALL 4 KV formats including k8v4!)
inline bool launch_verify_union_attn(const AttnShape& s, const AttnState& st, AttnScratch& sc,
                                     const K::QsaAttnPools& pools, const int32_t* steps,
                                     const float* q_proj, float* out, int n, const K::QsaShapes& q,
                                     bool exact_mode, cudaStream_t stream,
                                     const int32_t* d_tree_anc = nullptr, const int32_t* d_tree_pos0 = nullptr) {
    if (!verify_union_enabled() || n < 2 || n > kAttnVerifyMax || s.hd != 256 || s.nh != s.nkv * 8) return false;
    if (d_tree_anc && st.max_ctx > 32768) return false;
    if (K::qsa_pools_fp8(pools)) return false;

    const bool kv_ok = (st.kv_fmt == kKvFp16 && pools.k_pool && pools.v_pool) ||
                       (st.kv_fmt == kKvInt8 && pools.k_q && pools.v_q && pools.k_scale && pools.v_scale) ||
                       (st.kv_fmt == kKvQ4   && pools.k_q4 && pools.v_q4) ||
                       (st.kv_fmt == kKvK8V4 && pools.k_q && pools.k_scale && pools.v_q4);
    if (!kv_ok) return false;

    const bool wmma_ok = verify_union_wmma_enabled();
    // Exact scalar fallback is specialized for fp16/int8; rotated 4-bit formats require WMMA verify-union (or decode fallback).
    if ((exact_mode || !wmma_ok) && st.kv_fmt != kKvFp16 && st.kv_fmt != kKvInt8) return false;

    const size_t avail_floats = static_cast<size_t>(sc.attn_batch) * static_cast<size_t>(K::qsa_decode_attn_scratch_floats(sc.cap, q));
    const size_t max_u = static_cast<size_t>(n) * static_cast<size_t>(sc.cap);
    const size_t al4 = (max_u + 3u) & ~size_t(3);
    const size_t per_sp_floats = static_cast<size_t>(n) * s.nh * (s.hd + 2u) + 8u;
    if (avail_floats <= 4u + 2u * al4 + per_sp_floats) return false;
    const int max_sp_fit = static_cast<int>(std::min<size_t>(
        pm::QsaArchSpec::kVerifyMaxSplits, (avail_floats - 4u - 2u * al4) / per_sp_floats));

    const pm::QsaAttnPlan plan = pm::select_qsa_attn_plan(
        n, s.nkv, st.kv_fmt, exact_mode, wmma_ok, /*is_verify=*/true, max_sp_fit);
    const int n_splits = plan.splits;
    const size_t part_acc_f = static_cast<size_t>(n) * n_splits * s.nh * s.hd;
    const size_t part_ml_f = (static_cast<size_t>(n) * n_splits * s.nh + 3u) & ~size_t(3);
    const size_t need_floats = 4u + 2u * al4 + part_acc_f + 2u * part_ml_f;
    if (need_floats > avail_floats) return false;

    float* base = sc.attn_scratch;
    int32_t* d_union_n = reinterpret_cast<int32_t*>(base); base += 4;
    int32_t* union_ids = reinterpret_cast<int32_t*>(base); base += al4;
    uint32_t* union_mask = reinterpret_cast<uint32_t*>(base); base += al4;
    float* part_acc = base; base += part_acc_f;
    float* part_m = base; base += part_ml_f;
    float* part_l = base;

    pm::k_qsa_verify_union_build_unified<<<1, 256, 0, stream>>>(
        sc.sel_ids, steps, (d_tree_anc && d_tree_pos0) ? d_tree_pos0 : nullptr, d_tree_anc,
        n, sc.cap, union_ids, union_mask, d_union_n);

    if (plan.kind == pm::QsaAttnKind::GqaWmma16 || plan.kind == pm::QsaAttnKind::GqaWmma32) {
        const unsigned mg = static_cast<unsigned>((n + plan.bq - 1) / plan.bq);
        const dim3 grid(static_cast<unsigned>(n_splits), static_cast<unsigned>(s.nkv), mg);
        auto go_wmma = [&](auto kv_tag) {
            constexpr int KM = decltype(kv_tag)::value;
            if (plan.kind == pm::QsaAttnKind::GqaWmma16) {
                pm::k_qsa_gqa_wmma_attn<KM, 16, true><<<grid, 128, 0, stream>>>(
                    sc.q, pools, union_ids, union_mask, d_union_n, nullptr, part_acc, part_m, part_l,
                    n, 0, s.nkv, static_cast<int>(q.page_size), n_splits, false);
            } else {
                pm::k_qsa_gqa_wmma_attn<KM, 32, true><<<grid, 256, 0, stream>>>(
                    sc.q, pools, union_ids, union_mask, d_union_n, nullptr, part_acc, part_m, part_l,
                    n, 0, s.nkv, static_cast<int>(q.page_size), n_splits, false);
            }
        };
        if (st.kv_fmt == kKvInt8) go_wmma(std::integral_constant<int, 1>{});
        else if (st.kv_fmt == kKvFp16) go_wmma(std::integral_constant<int, 0>{});
        else if (st.kv_fmt == kKvK8V4) go_wmma(std::integral_constant<int, 3>{});
        else go_wmma(std::integral_constant<int, 2>{});
    } else {
        const unsigned mg = static_cast<unsigned>((n + 1) / 2);
        const dim3 grid(static_cast<unsigned>(n_splits), static_cast<unsigned>(s.nkv), mg);
        if (st.kv_fmt == kKvInt8) {
            pm::k_qsa_verify_union_scalar<1><<<grid, 256, 0, stream>>>(
                sc.q, pools, union_ids, union_mask, d_union_n, part_acc, part_m, part_l,
                s.nkv, static_cast<int>(q.page_size), n, n_splits);
        } else {
            pm::k_qsa_verify_union_scalar<0><<<grid, 256, 0, stream>>>(
                sc.q, pools, union_ids, union_mask, d_union_n, part_acc, part_m, part_l,
                s.nkv, static_cast<int>(q.page_size), n, n_splits);
        }
    }

    const dim3 mgrid(static_cast<unsigned>(s.nh), static_cast<unsigned>(n));
    if (plan.fused_gate) {
        pm::k_qsa_verify_union_merge<true><<<mgrid, 256, 0, stream>>>(
            part_acc, part_m, part_l, q_proj, out, s.nh, n_splits);
    } else {
        // k8v4 / q4_0 store FWHT-256 rotated V: merge raw into sc.attn, inverse-rotate, then apply sigmoid gate!
        pm::k_qsa_verify_union_merge<false><<<mgrid, 256, 0, stream>>>(
            part_acc, part_m, part_l, nullptr, sc.attn, s.nh, n_splits);
        K::fwht256_inplace_cuda(sc.attn, static_cast<int64_t>(n) * s.nh, stream);
        K::native_qsa_gate_apply(sc.attn, q_proj, out, n * s.nh, s.hd, stream);
    }
    return true;
}
#endif

bool halo_two_pass_on() {
    static const bool sub = halo_q4_env_sub("STRATA_HALO_Q4_TWO_PASS", true);
    return sub && halo_q4_fast();
}
int halo_two_pass_sb() {
    static const int sb = halo_q4_env_sub_int("STRATA_HALO_Q4_TWO_PASS_SB", halo_qsa::kCandSbDefault);
    return sb;
}
// Graph-capture safe min max_ctx for two-pass inside attn_window_dev: default 32768 avoids firing
// 55 extra kernels/round under default --max-ctx 32768 when live pos <= 8192!
int halo_two_pass_win_min_ctx() {
    static const int mc = halo_q4_env_sub_int("STRATA_HALO_Q4_TWO_PASS_WIN_MIN_CTX", 32768);
    return mc;
}
size_t halo_ix_extra_bytes(size_t pages) {
    if (!halo_two_pass_on()) return 0;
    const size_t n_sb = (pages + halo_qsa::kSbBlocks) / halo_qsa::kSbBlocks + 1;
    return al16((pages + 1) * sizeof(halo_qsa::HaloIxBlockI8)) + al16(n_sb * sizeof(halo_qsa::HaloIxSuperEnvI8));
}
size_t ward_ix_extra_bytes(int max_ctx) {
    return K::qsa_ward_lsa_enabled() ? al16((size_t) K::qsa_ward_state_bytes(max_ctx)) : 0;
}

// positions of the rows of a [N][per] row-major block: pos0 + row / per
__global__ void fill_pos_kernel(int32_t* pos, int rows, int per, int pos0) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows) pos[i] = pos0 + i / per;
}

__global__ void fill_iota_kernel(int32_t* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = i;
}

// index_qk_proj [N][(ixh+1)*ixd] -> qi [N][ixh*ixd], raw [N][ixd], and optional raw_save [N][ixd]
__global__ void split_idx_kernel(const float* __restrict__ idx, float* __restrict__ qi, float* __restrict__ raw, int N, int qw, int kw, float* __restrict__ raw_save = nullptr) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t) N * (qw + kw);
    if (i >= total) return;
    const size_t t = i / (qw + kw);
    const int c = (int) (i % (qw + kw));
    const float v = idx[i];
    if (c < qw) {
        qi[t * qw + c] = v;
    } else {
        const size_t ro = t * kw + (c - qw);
        raw[ro] = v;
        if (raw_save) raw_save[ro] = v;
    }
}

// fp16 KV append unified via pm::k_qsa_kv_append_fp16 (replaces 5 legacy FP16 append kernels!)
inline void launch_kv_append_fp16(const AttnShape& s, const AttnState& st, const float* k, const float* v,
                                  int n, int pos0_imm, const int32_t* pos0p, const int32_t* keep_dev,
                                  const int32_t* steps, cudaStream_t stream) {
    const unsigned grid = static_cast<unsigned>((static_cast<size_t>(n) * s.kv_width() + 255) / 256);
    pm::k_qsa_kv_append_fp16<<<grid, 256, 0, stream>>>(
        st.k_pool, st.v_pool, st.paged ? st.page_table : nullptr, k, v,
        n, s.nkv, s.hd, 4, pos0_imm, pos0p, keep_dev, steps);
}

__global__ void gamma_kernel(const float* __restrict__ w, float* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = 1.0f + w[i];
}

__global__ void fill_ones_kernel(int32_t* p, int n, int v) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = v;
}

// step records {pos, n_kv, n_bid, width} of N queries, written on the device (no host copy: nothing synchronises the stream).
// HF width: 512 complete groups + the unfinished group's tokens (NOT the GGUF engine's min(n_kv, budget + r - 1) cells).
__global__ void steps_kernel(int32_t* steps, int N, int pos0, int budget, int ixb) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= N) return;
    const int n_kv = pos0 + t + 1;
    int32_t* r = steps + (size_t) t * K::kStepCount;
    r[K::kStepPos] = pos0 + t;
    r[K::kStepNKv] = n_kv;
    r[K::kStepNBid] = n_kv / ixb;
    r[K::kStepWidth] = min(n_kv, budget + n_kv % ixb);
}
void upload_steps(const AttnShape& s, AttnScratch& sc, int N, int pos0, cudaStream_t st) {
    steps_kernel<<<(N + 127) / 128, 128, 0, st>>>(sc.steps, N, pos0, s.ix_budget, s.ixb);
}

// native_qsa_rms_norm_rope launches one block per row and refuses more than 65535 rows: long prefill chunks (N * 16 query rows) go in slices
void norm_rope_rows(const float* x, int in_stride, const float* gamma, float* out, int rows, int head_dim, int n_rot, float eps, const K::RopeScaling& sc, const int32_t* pos,
                    cudaStream_t stream) {
    constexpr int kMaxRows = 65535;
    for (int r0 = 0; r0 < rows; r0 += kMaxRows) {
        const int nr = std::min(kMaxRows, rows - r0);
        K::native_qsa_rms_norm_rope(x + (size_t) r0 * in_stride, in_stride, gamma, out + (size_t) r0 * head_dim, nr, head_dim, n_rot, eps, sc, pos + r0, stream);
    }
}

K::QsaAttnPools pools_of(const AttnState& st) {
    K::QsaAttnPools p;
    p.k_pool = st.k_pool;
    p.v_pool = st.v_pool;
    p.page_table = st.page_table;
    if (st.kv_fmt != kKvFp16) {   // --kv int8 | fp8 | k8v4 (p.fp8 took the process-wide switch when p was built)
        p.k_q = st.k_q;
        p.v_q = st.v_q;
        p.k_scale = st.k_scale;
        p.v_scale = st.v_scale;
        p.v_q4 = st.v_q4;
        p.k_q4 = st.k_q4;
    }
    return p;
}

int g_kv_fmt = kKvFp16;

// bytes of the K/V pools of `pages` pages (4 cells each) per format; fp16 is the 2 x al16 it always was
size_t kv_pool_bytes(const AttnShape& s, size_t pages, int fmt) {
    const size_t cells = pages * s.nkv * 4;
    if (fmt == kKvInt8 || fmt == kKvFp8) return 2 * al16(cells * s.hd) + 2 * al16(cells * (s.hd / 64) * 2);
    if (fmt == kKvQ4) return 2 * al16(cells * K::kv_q4_bytes_per_head(s.hd));
    if (fmt == kKvK8V4) return al16(cells * s.hd) + al16(cells * (s.hd / 64) * 2) + al16(cells * K::kv_q4_bytes_per_head(s.hd));
    return 2 * al16(cells * s.hd * 2);
}

// KV append of N tokens whose step records (kStepCount ints each, position in kStepPos, on the device) are `steps`: N == 1 is the decode token (the *_step kernels), N > 1 a
// batch / speculative window (the *_steps kernels).  Quantized formats only (fp16 has its own append kernels at the call sites).
void kv_append_fmt(const AttnShape& s, const AttnState& st, AttnScratch& sc, const float* k, const float* v, int N, const int32_t* steps, cudaStream_t stream) {
    const K::QsaShapes q = qshapes(s);
    const bool one = N == 1;
    const int32_t* d_steps = steps;
    if (st.kv_fmt == kKvInt8 || st.kv_fmt == kKvFp8) {
        if (one) K::kv_append_q8_step(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, d_steps, k, v, q, stream);
        else K::kv_append_q8_steps(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, steps, K::kStepCount, k, v, s.kv_width(), N, q, stream, nullptr);
    } else if (st.kv_fmt == kKvQ4) {   // q4_0: K and V rotated (K in place in sc.k, V into sc.v_rot), the queries are rotated by the caller
        K::fwht256_cuda(k, sc.k, (int64_t) (one ? 1 : N) * s.nkv, stream);
        K::fwht256_cuda(v, sc.v_rot, (int64_t) (one ? 1 : N) * s.nkv, stream);
        if (one) K::kv_append_q4_step(st.k_q4, st.v_q4, st.page_table, d_steps, sc.k, sc.v_rot, q, stream);
        else K::kv_append_q4_steps(st.k_q4, st.v_q4, st.page_table, steps, K::kStepCount, N, sc.k, sc.v_rot, q, stream);
    } else {   // k8v4: int8 K (unrotated, so the scores stay exact; both halves of the call write K's array) + rotated q4_0 V
        if (one) {
            K::kv_append_q8_step(st.k_q, st.k_q, st.k_scale, st.k_scale, st.page_table, d_steps, k, k, q, stream);
            K::fwht256_cuda(v, sc.v_rot, (int64_t) s.nkv, stream);
            K::kv_append_q4_step(st.v_q4, st.v_q4, st.page_table, d_steps, sc.v_rot, sc.v_rot, q, stream);
        } else {
            K::kv_append_q8_steps(st.k_q, st.k_q, st.k_scale, st.k_scale, st.page_table, steps, K::kStepCount, k, k, s.kv_width(), N, q, stream, nullptr);
            K::fwht256_cuda(v, sc.v_rot, (int64_t) N * s.nkv, stream);
            K::kv_append_q4_steps(st.v_q4, st.v_q4, st.page_table, steps, K::kStepCount, N, sc.v_rot, sc.v_rot, q, stream);
        }
    }
}

// the indexer append of N raw keys at p0 (steps already uploaded for these positions when !native)
void indexer_append(const AttnShape& s, const AttnWeights& w, const AttnState& st, AttnScratch& sc, const float* raw, int N, int p0, const AttnOptions& opt,
                    cudaStream_t stream, bool* steps_uploaded = nullptr) {
    const K::QsaShapes q = qshapes(s);
    const K::QsaIndexerBuffers ib{st.ix_tail, st.ix_dead, st.ix_pooled, st.ix_block_pos};
    if (opt.ix_native) {
        K::native_qsa_indexer_append_batch(raw, N, p0, 0, w.ixk_g, kEps, ib, q, st.max_ctx, K::rope_scaling(), stream);
    } else {
        if (!steps_uploaded || !*steps_uploaded) {
            upload_steps(s, sc, N, p0, stream);
            if (steps_uploaded) *steps_uploaded = true;
        }
        for (int t = 0; t < N; ++t)
            K::indexer_key_append(raw + (size_t) t * s.ixd, sc.steps + (size_t) t * K::kStepCount + K::kStepPos, 0, w.ixk_g, kEps, ib, q, g_cos, g_sin, stream);
    }
    if (st.ix_i8 && st.ix_env) {
        halo_qsa::halo_ix_update_range(st.ix_pooled, p0, N, static_cast<halo_qsa::HaloIxBlockI8*>(st.ix_i8),
                                       static_cast<halo_qsa::HaloIxSuperEnvI8*>(st.ix_env), stream);
    }
    if (st.ward.centroids && K::qsa_ward_lsa_enabled()) {
        K::qsa_ward_cluster_range(st.ix_pooled, (p0 + N) / s.ixb, st.ward, stream);
    }
}

// PR 3.1 (STRATA_QSA_VERIFY_SHARE): mean/anchor indexer query across M=2..9 verify rows + tail block union
__global__ void k_qsa_verify_mean_qi(const float* __restrict__ qi, float* __restrict__ out, int n, int qw, bool anchor_only) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= qw) return;
    if (anchor_only || n <= 1) {
        out[i] = qi[i];
        return;
    }
    float acc = 0.0f;
    for (int m = 0; m < n; ++m) acc += qi[(size_t) m * qw + i];
    out[i] = acc * (1.0f / (float) n);
}

// Union row 0's selected cells (< tail_lo) with all tail blocks covering [p - 4 .. p + n - 1].
// Writes shared_ids in place into sel_ids[0..shared_n-1] and stores shared_n in *d_shared_n (CUDA-Graph capturable).
__global__ void __launch_bounds__(256)
k_qsa_verify_union_tail(int32_t* __restrict__ sel_ids, const int32_t* __restrict__ steps, int n, int max_out,
                        int32_t* __restrict__ d_shared_n) {
    __shared__ int32_t s_ids[2080];
    __shared__ int32_t s_cnt;
    const int t = threadIdx.x;
    const int32_t p0 = steps[K::kStepPos];
    const int32_t w0 = steps[K::kStepWidth];
    const int32_t tail_lo = (p0 >= 4) ? ((p0 - 4) & ~3) : 0;
    const int32_t tail_hi = p0 + n - 1;
    if (t == 0) {
        int32_t cnt = 0;
        const int32_t lim = w0 < 2064 ? w0 : 2064;
        for (int32_t i = 0; i < lim; ++i) {
            const int32_t c = sel_ids[i];
            if (c < tail_lo && cnt < 2080) s_ids[cnt++] = c;
        }
        for (int32_t c = tail_lo; c <= tail_hi; ++c) {
            if (cnt < max_out && cnt < 2080) s_ids[cnt++] = c;
        }
        s_cnt = cnt;
        *d_shared_n = cnt;
    }
    __syncthreads();
    const int32_t cnt = s_cnt;
    for (int32_t i = t; i < cnt; i += blockDim.x) sel_ids[i] = s_ids[i];
}

inline bool env_truthy_local(const char* name) {
    const char* v = std::getenv(name);
    return v && v[0] && v[0] != '0' && v[0] != 'f' && v[0] != 'F' && v[0] != 'n' && v[0] != 'N';
}

bool qsa_verify_share_anchor_only() {
    return env_truthy_local("STRATA_QSA_VERIFY_SHARE_ANCHOR");
}

}  // namespace

bool qsa_verify_share_enabled() {
    if (env_truthy_local("STRATA_EXACT") || env_truthy_local("STRATA_Q4_ARCH_EXACT") ||
        env_truthy_local("STRATA_QSA_VERIFY_SHARE_EXACT")) {
        return false;
    }
    const char* v = std::getenv("STRATA_QSA_VERIFY_SHARE");
    if (v && v[0]) return env_truthy_local("STRATA_QSA_VERIFY_SHARE");
    return env_truthy_local("STRATA_Q4_ARCH");
}

bool attn_set_kv_format(int fmt) {
    if (fmt < kKvFp16 || fmt > kKvQ4 || (fmt == kKvFp8 && !K::kKvFp8Built)) return false;
    g_kv_fmt = fmt;
    K::kv_set_fp8(fmt == kKvFp8);
    return true;
}
int attn_kv_format() { return g_kv_fmt; }
bool attn_parse_kv_format(const char* name, int& fmt) {
    const std::string n = name ? name : "";
    if (n == "fp16") fmt = kKvFp16;
    else if (n == "int8") fmt = kKvInt8;
    else if (n == "fp8") fmt = kKvFp8;
    else if (n == "k8v4") fmt = kKvK8V4;
    else if (n == "q4_0" || n == "q4") fmt = kKvQ4;
    else return false;
    return true;
}
const char* attn_kv_format_name(int fmt) {
    return fmt == kKvInt8 ? "int8" : fmt == kKvFp8 ? "fp8" : fmt == kKvK8V4 ? "k8v4" :
           fmt == kKvQ4 ? "q4_0" : "fp16";
}
size_t attn_state_bytes(const AttnShape& s, int max_ctx) {
    const size_t pages = (size_t) max_ctx / 4;
    return kv_pool_bytes(s, pages, g_kv_fmt) + al16(pages * 4) + al16((size_t) kTail * s.ixd * 4) + al16((size_t) s.ixd * 4) + al16((pages + 1) * s.ixd * 4) + 16 +
           halo_ix_extra_bytes(pages) + ward_ix_extra_bytes(max_ctx);
}

bool attn_state_assign(const AttnShape& s, int max_ctx, void* base, AttnState& o) {
    if (!base || max_ctx % 4 != 0 || max_ctx < 8) return false;
    const size_t pages = (size_t) max_ctx / 4;
    uint8_t* p = (uint8_t*) base;
    o.max_ctx = max_ctx;
    o.kv_fmt = g_kv_fmt;
    {
        const size_t cells = pages * s.nkv * 4;
        if (g_kv_fmt == kKvFp16) {
            o.k_pool = (uint16_t*) p; p += al16(cells * s.hd * 2);
            o.v_pool = (uint16_t*) p; p += al16(cells * s.hd * 2);
        } else if (g_kv_fmt == kKvInt8 || g_kv_fmt == kKvFp8) {
            o.k_q = (int8_t*) p;      p += al16(cells * s.hd);
            o.v_q = (int8_t*) p;      p += al16(cells * s.hd);
            o.k_scale = (uint16_t*) p; p += al16(cells * (s.hd / 64) * 2);
            o.v_scale = (uint16_t*) p; p += al16(cells * (s.hd / 64) * 2);
        } else if (g_kv_fmt == kKvQ4) {
            o.k_q4 = (uint8_t*) p;    p += al16(cells * K::kv_q4_bytes_per_head(s.hd));
            o.v_q4 = (uint8_t*) p;    p += al16(cells * K::kv_q4_bytes_per_head(s.hd));
        } else {
            o.k_q = (int8_t*) p;      p += al16(cells * s.hd);
            o.k_scale = (uint16_t*) p; p += al16(cells * (s.hd / 64) * 2);
            o.v_q4 = (uint8_t*) p;    p += al16(cells * K::kv_q4_bytes_per_head(s.hd));
        }
    }
    o.page_table = (int32_t*) p; p += al16(pages * 4);
    o.ix_tail = (float*) p;   p += al16((size_t) kTail * s.ixd * 4);
    o.ix_dead = (float*) p;   p += al16((size_t) s.ixd * 4);
    o.ix_pooled = (float*) p; p += al16((pages + 1) * s.ixd * 4);
    o.ix_block_pos = (int32_t*) p; p += 16;
    if (halo_two_pass_on()) {
        const size_t n_sb = (pages + halo_qsa::kSbBlocks) / halo_qsa::kSbBlocks + 1;
        o.ix_i8 = p; p += al16((pages + 1) * sizeof(halo_qsa::HaloIxBlockI8));
        o.ix_env = p; p += al16(n_sb * sizeof(halo_qsa::HaloIxSuperEnvI8));
    } else {
        o.ix_i8 = nullptr;
        o.ix_env = nullptr;
    }
    if (K::qsa_ward_lsa_enabled()) {
        K::qsa_ward_state_assign(max_ctx, p, o.ward);
        p += ward_ix_extra_bytes(max_ctx);
    } else {
        o.ward = K::QsaWardState{};
    }
    fill_iota_kernel<<<static_cast<unsigned>((pages + 255) / 256), 256>>>(o.page_table, static_cast<int>(pages));
    return cudaStreamSynchronize(nullptr) == cudaSuccess;
}

int attn_kv_pool_specs(const AttnShape& s, int max_ctx, KvPoolSpec out[4]) {
    const uint64_t pos = (uint64_t) max_ctx;
    const uint64_t nkv = (uint64_t) s.nkv, hd = (uint64_t) s.hd;
    auto put = [&](int i, uint64_t per_cell) { out[i].per_cell = per_cell; out[i].full = per_cell * pos; };
    const uint64_t scale = nkv * (hd / 64) * 2, q4 = nkv * (uint64_t) K::kv_q4_bytes_per_head(s.hd);
    if (g_kv_fmt == kKvFp16) { put(0, nkv * hd * 2); put(1, nkv * hd * 2); return 2; }
    if (g_kv_fmt == kKvInt8 || g_kv_fmt == kKvFp8) { put(0, nkv * hd); put(1, nkv * hd); put(2, scale); put(3, scale); return 4; }
    if (g_kv_fmt == kKvQ4) { put(0, q4); put(1, q4); return 2; }
    put(0, nkv * hd); put(1, scale); put(2, q4); return 3;   // k8v4: K int8 + its scales, V q4_0
}

size_t attn_state_bytes_paged_meta(const AttnShape& s, int max_ctx) {
    const size_t pages = (size_t) max_ctx / 4;
    return al16((size_t) kTail * s.ixd * 4) + al16((size_t) s.ixd * 4) + al16((pages + 1) * s.ixd * 4) + 16 + halo_ix_extra_bytes(pages) + ward_ix_extra_bytes(max_ctx);
}

bool attn_state_assign_paged(const AttnShape& s, int max_ctx, void* meta_base, uint8_t* const* pools, int n_pools,
                             int32_t* ext_page_table, AttnState& o) {
    KvPoolSpec sp[4];
    if (!meta_base || !pools || !ext_page_table || max_ctx % 4 != 0 || max_ctx < 8 || n_pools != attn_kv_pool_specs(s, max_ctx, sp)) return false;
    const size_t pg = (size_t) max_ctx / 4;
    uint8_t* p = (uint8_t*) meta_base;
    o = AttnState{};
    o.max_ctx = max_ctx;
    o.kv_fmt = g_kv_fmt;
    o.paged = true;
    if (g_kv_fmt == kKvFp16) {
        o.k_pool = (uint16_t*) pools[0]; o.v_pool = (uint16_t*) pools[1];
    } else if (g_kv_fmt == kKvInt8 || g_kv_fmt == kKvFp8) {
        o.k_q = (int8_t*) pools[0]; o.v_q = (int8_t*) pools[1]; o.k_scale = (uint16_t*) pools[2]; o.v_scale = (uint16_t*) pools[3];
    } else if (g_kv_fmt == kKvQ4) {
        o.k_q4 = pools[0]; o.v_q4 = pools[1];
    } else {
        o.k_q = (int8_t*) pools[0]; o.k_scale = (uint16_t*) pools[1]; o.v_q4 = pools[2];
    }
    o.page_table = ext_page_table;
    o.ix_tail = (float*) p;   p += al16((size_t) kTail * s.ixd * 4);
    o.ix_dead = (float*) p;   p += al16((size_t) s.ixd * 4);
    o.ix_pooled = (float*) p; p += al16((pg + 1) * s.ixd * 4);
    o.ix_block_pos = (int32_t*) p; p += 16;
    if (halo_two_pass_on()) {
        const size_t n_sb = (pg + halo_qsa::kSbBlocks) / halo_qsa::kSbBlocks + 1;
        o.ix_i8 = p; p += al16((pg + 1) * sizeof(halo_qsa::HaloIxBlockI8));
        o.ix_env = p; p += al16(n_sb * sizeof(halo_qsa::HaloIxSuperEnvI8));
    }
    if (K::qsa_ward_lsa_enabled()) {
        K::qsa_ward_state_assign(max_ctx, p, o.ward);
        p += ward_ix_extra_bytes(max_ctx);
    }
    return true;
}

void attn_state_reset(const AttnShape& s, const AttnState& st, cudaStream_t stream) {
    const size_t pages = (size_t) st.max_ctx / 4;
    cudaMemsetAsync(st.ix_tail, 0, (size_t) kTail * s.ixd * 4, stream);
    cudaMemsetAsync(st.ix_dead, 0, (size_t) s.ixd * 4, stream);
    cudaMemsetAsync(st.ix_pooled, 0, (pages + 1) * s.ixd * 4, stream);
    cudaMemsetAsync(st.ix_block_pos, 0, 4, stream);
    if (st.ix_i8 && st.ix_env) {
        const size_t n_sb = (pages + halo_qsa::kSbBlocks) / halo_qsa::kSbBlocks + 1;
        cudaMemsetAsync(st.ix_i8, 0, (pages + 1) * sizeof(halo_qsa::HaloIxBlockI8), stream);
        cudaMemsetAsync(st.ix_env, 0, n_sb * sizeof(halo_qsa::HaloIxSuperEnvI8), stream);
    }
    if (st.ward.clustered_wins) K::qsa_ward_state_reset(st.ward, stream);
    // the KV pools need no clearing: cells are read only after they are written
}

size_t attn_scratch_bytes(const AttnShape& s, int max_n, int max_ctx) {
    const K::QsaShapes q = qshapes(s);
    const int cap = (int) K::qsa_selection_width(K::kTopkMaxCells, q);
    const int max_blocks = max_ctx / 4 + 2;
    const int sel_batch = std::min(256, std::max(1, max_n));
    const size_t attn_scr = (size_t) attn_batch_of(max_n) * K::qsa_decode_attn_scratch_floats(cap, q) * 4;
    const size_t tp_extra = (max_n >= 16 && halo_two_pass_on()) ? al16(halo_qsa::two_pass_scratch_bytes(sel_batch, max_ctx)) : 0;
    // Persistent across Phase 1 (norm+rope+append) -> Phase 2 (block select) -> Phase 3 (attention):
    const size_t fixed = al16((size_t) max_n * s.q_width() * 4) +
                         al16((size_t) max_n * s.nh * 4) +
                         al16((size_t) max_n * K::kStepCount * 4) +
                         al16((size_t) max_n * cap * 4);
    // Phase 1+2 only (strictly dead once sel_ids is written, before Phase 3 attention starts; sel_scores and tp_buf are mutually exclusive):
    const size_t v_rot_b = (g_kv_fmt == kKvK8V4 || g_kv_fmt == kKvQ4) ? al16((size_t) max_n * s.kv_width() * 4) : 0;
    const size_t sel_b = std::max(al16((size_t) sel_batch * max_blocks * 4), tp_extra);
    const size_t phase12 = al16((size_t) max_n * s.kv_width() * 4) +
                           al16((size_t) max_n * s.ixh * s.ixd * 4) +
                           al16((size_t) max_n * s.ixd * 4) +
                           v_rot_b + sel_b;
    // Phase 3 only (untouched until sel_ids is complete):
    const size_t phase3 = al16((size_t) max_n * s.q_width() * 4) + al16(attn_scr);
    return fixed + std::max(phase12, phase3) + 64;
}

bool attn_scratch_assign(const AttnShape& s, int max_n, int max_ctx, void* base, AttnScratch& o) {
    if (!base) return false;
    const K::QsaShapes q = qshapes(s);
    o.max_n = max_n;
    o.cap = (int) K::qsa_selection_width(K::kTopkMaxCells, q);
    o.max_blocks = max_ctx / 4 + 2;
    o.sel_batch = std::min(256, std::max(1, max_n));
    o.attn_batch = attn_batch_of(max_n);
    uint8_t* p = (uint8_t*) base;
    o.q       = (float*) p;   p += al16((size_t) max_n * s.q_width() * 4);
    o.pos     = (int32_t*) p; p += al16((size_t) max_n * s.nh * 4);
    o.steps   = (int32_t*) p; p += al16((size_t) max_n * K::kStepCount * 4);
    o.sel_ids = (int32_t*) p; p += al16((size_t) max_n * o.cap * 4);
    // Intra-aliased Phase 1+2 vs Phase 3 region (both start at `p`):
    uint8_t* p12 = p;
    o.k   = (float*) p12; p12 += al16((size_t) max_n * s.kv_width() * 4);
    o.qi  = (float*) p12; p12 += al16((size_t) max_n * s.ixh * s.ixd * 4);
    o.raw = (float*) p12; p12 += al16((size_t) max_n * s.ixd * 4);
    if (g_kv_fmt == kKvK8V4 || g_kv_fmt == kKvQ4) { o.v_rot = (float*) p12; p12 += al16((size_t) max_n * s.kv_width() * 4); }
    else o.v_rot = nullptr;
    o.sel_scores = (float*) p12;
    o.tp_buf = (max_n >= 16 && halo_two_pass_on()) ? (void*) p12 : nullptr;
    uint8_t* p3 = p;
    o.attn = (float*) p3; p3 += al16((size_t) max_n * s.q_width() * 4);
    o.attn_scratch = (float*) p3;
    return true;
}

void attn_gamma_1pw(const float* w, float* out, int n, cudaStream_t st) { gamma_kernel<<<(n + 127) / 128, 128, 0, st>>>(w, out, n); }

bool attn_global_init(const AttnShape& s, int max_pos, std::string& err) {
    if (!shape_ok(s, err)) return false;
    setenv("STRATA_ROPE_TABLE", "1", 1);
    if (std::getenv("STRATA_ATTN_DAILY") == nullptr) {
        setenv("STRATA_ATTN_DAILY", "1", 1);
    }
    if (g_cos) attn_global_release();
    const int pairs = s.n_rot / 2;
    const size_t n_elems = static_cast<size_t>(max_pos) * static_cast<size_t>(pairs);
    const size_t bytes = n_elems * sizeof(float);
    std::vector<float> hc(n_elems), hs(n_elems);
    K::build_rope_table(s.n_rot, K::rope_scaling(), max_pos, hc.data(), hs.data());
    if (global_pool().active()) {
        g_cos = static_cast<float*>(global_pool().alloc(ArenaKind::DeviceMutable, bytes, 256, "attn_rope_cos", err));
        if (!g_cos) return false;
        g_sin = static_cast<float*>(global_pool().alloc(ArenaKind::DeviceMutable, bytes, 256, "attn_rope_sin", err));
        if (!g_sin) {
            global_pool().free_slice(ArenaKind::DeviceMutable, g_cos);
            g_cos = nullptr;
            return false;
        }
        g_rope_from_pool = true;
    } else {
        if (cudaMalloc((void**) &g_cos, bytes) != cudaSuccess || cudaMalloc((void**) &g_sin, bytes) != cudaSuccess) {
            cudaFree(g_cos);
            cudaFree(g_sin);
            g_cos = g_sin = nullptr;
            err = "attn_global_init: cudaMalloc failed";
            return false;
        }
        g_rope_from_pool = false;
    }
    cudaMemcpy(g_cos, hc.data(), bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(g_sin, hs.data(), bytes, cudaMemcpyHostToDevice);
    K::rope_table_set(g_cos, g_sin, max_pos, K::rope_scaling());
    return true;
}

void attn_global_release() {
    if (g_cos) K::rope_table_release(g_cos);
    if (g_rope_from_pool) {
        if (g_cos) global_pool().free_slice(ArenaKind::DeviceMutable, g_cos);
        if (g_sin) global_pool().free_slice(ArenaKind::DeviceMutable, g_sin);
    } else {
        cudaFree(g_cos);
        cudaFree(g_sin);
    }
    g_cos = g_sin = nullptr;
    g_rope_from_pool = false;
}

size_t attn_verify_bytes(const AttnShape& s, int max_n) {
    const size_t n = static_cast<size_t>(std::max(kAttnVerifyMax, max_n));
    return al16((size_t) kTail * s.ixd * 4)
         + al16(n * s.ixd * 4)
         + 2 * al16((size_t) kAttnVerifyMax * s.kv_width() * 4);
}
bool attn_verify_assign(const AttnShape& s, void* base, AttnVerifyBuf& o, int max_n) {
    if (!base) return false;
    const int cap = std::max(kAttnVerifyMax, max_n);
    const size_t n = static_cast<size_t>(cap);
    uint8_t* p = (uint8_t*) base;
    o.tail_save = (float*) p; p += al16((size_t) kTail * s.ixd * 4);
    o.raw       = (float*) p; p += al16(n * s.ixd * 4);
    o.k_save    = (float*) p; p += al16((size_t) kAttnVerifyMax * s.kv_width() * 4);
    o.v_save    = (float*) p;
    o.n = 0;
    o.cap = cap;
    return true;
}

bool attn_run(const AttnShape& s, const AttnWeights& w, const AttnState& st, AttnScratch& sc, const float* q_proj, const float* k_proj, const float* v_proj,
              const float* idx_qk, int N, int pos0, float* out, cudaStream_t stream, std::string& err, const AttnOptions& opt, AttnVerifyBuf* vb) {
    if (!shape_ok(s, err)) return false;
    if (N < 1 || N > sc.max_n) { err = "attn_run: N out of range of the scratch"; return false; }
    if (pos0 < 0 || pos0 + N > st.max_ctx) { err = "attn_run: context exceeds max_ctx"; return false; }
    if (vb && N > kAttnVerifyMax) { err = "attn_run: a verify window holds at most 16 tokens"; return false; }
    const K::QsaShapes q = qshapes(s);
    const int qw = s.ixh * s.ixd;
    try {
        // 1. q / k norm + rope (q rows are the per-head [query | gate] rows of q_proj: stride 2*hd, the gate half is skipped), index split
        fill_pos_kernel<<<(N * s.nh + 255) / 256, 256, 0, stream>>>(sc.pos, N * s.nh, s.nh, pos0);
        norm_rope_rows(q_proj, 2 * s.hd, w.q_g, sc.q, N * s.nh, s.hd, s.n_rot, kEps, K::rope_scaling(), sc.pos, stream);
        fill_pos_kernel<<<(N * s.nkv + 255) / 256, 256, 0, stream>>>(sc.pos, N * s.nkv, s.nkv, pos0);
        norm_rope_rows(k_proj, s.hd, w.k_g, sc.k, N * s.nkv, s.hd, s.n_rot, kEps, K::rope_scaling(), sc.pos, stream);
        split_idx_kernel<<<(unsigned) (((size_t) N * (qw + s.ixd) + 255) / 256), 256, 0, stream>>>(idx_qk, sc.qi, sc.raw, N, qw, s.ixd);
        fill_pos_kernel<<<(N * s.ixh + 255) / 256, 256, 0, stream>>>(sc.pos, N * s.ixh, s.ixh, pos0);
        norm_rope_rows(sc.qi, s.ixd, w.ixq_g, sc.qi, N * s.ixh, s.ixd, s.n_rot, kEps, K::rope_scaling(), sc.pos, stream);
        // 2. KV append
        bool steps_uploaded = false;
        if (st.kv_fmt == kKvFp16) {
            launch_kv_append_fp16(s, st, sc.k, v_proj, N, pos0, nullptr, nullptr, nullptr, stream);
        } else {
            upload_steps(s, sc, N, pos0, stream);
            steps_uploaded = true;
            kv_append_fmt(s, st, sc, sc.k, v_proj, N, sc.steps, stream);
        }
        // 3. indexer append (a window keeps what it needs to be undone)
        if (vb) {
            cudaMemcpyAsync(vb->tail_save, st.ix_tail, (size_t) kTail * s.ixd * 4, cudaMemcpyDeviceToDevice, stream);
            cudaMemcpyAsync(vb->raw, sc.raw, (size_t) N * s.ixd * 4, cudaMemcpyDeviceToDevice, stream);
            vb->n = N;
            vb->pos0 = pos0;
        }
        indexer_append(s, w, st, sc, sc.raw, N, pos0, opt, stream, &steps_uploaded);
        // 4. selection: scores + top-k per query (HF widths in the step records)
        if (!steps_uploaded) {
            upload_steps(s, sc, N, pos0, stream);
            steps_uploaded = true;
        }
        const bool verify_share_ctx_ok = std::getenv("STRATA_QSA_VERIFY_SHARE") != nullptr || pos0 >= 4096;
        const bool use_verify_share = (vb != nullptr) && (N >= 2 && N <= 9) &&
                                      qsa_verify_share_enabled() && verify_share_ctx_ok &&
                                      ((uint64_t) N * K::qsa_decode_attn_scratch_floats(sc.cap + 16, q) <=
                                       (uint64_t) sc.attn_batch * K::qsa_decode_attn_scratch_floats(sc.cap, q));
        if (use_verify_share) {
            const int64_t active0 = (int64_t) ((pos0 + 1) / s.ixb) + 1;
            // sc.k is dead after Phase 1 KV append and disjoint from sc.qi & sc.sel_scores.
            k_qsa_verify_mean_qi<<<(qw + 255) / 256, 256, 0, stream>>>(sc.qi, sc.k, N, qw, qsa_verify_share_anchor_only());
            K::qsa_block_scores(st.ix_pooled, st.ix_dead, sc.k, sc.steps, 1, sc.max_blocks, q, sc.sel_scores, stream, active0);
            K::qsa_block_topk(sc.sel_scores, sc.steps, 1, sc.max_blocks, sc.cap, q, sc.sel_ids, stream, active0);
            int32_t* d_shared_n = sc.sel_ids + (size_t) N * sc.cap - 1;
            k_qsa_verify_union_tail<<<1, 256, 0, stream>>>(sc.sel_ids, sc.steps, N, sc.cap + 16, d_shared_n);
            if (st.kv_fmt == kKvQ4) K::fwht256_inplace_cuda(sc.q, (int64_t) N * s.nh, stream);
            const K::QsaAttnPools pools = pools_of(st);
            K::qsa_decode_attn_verify_shared(sc.q, pools, sc.sel_ids, d_shared_n, sc.steps, sc.cap, q, sc.attn_scratch, sc.attn, N, stream);
            if (st.kv_fmt == kKvK8V4 || st.kv_fmt == kKvQ4) K::fwht256_inplace_cuda(sc.attn, (int64_t) N * s.nh, stream);
            K::native_qsa_gate_apply(sc.attn, q_proj, out, N * s.nh, s.hd, stream);
            return launch_ok(err, "attn_run");
        }
        const K::QsaAttnPools pools = pools_of(st);
        const bool exact_mode = halo_q4_exact() || env_truthy_local("STRATA_EXACT");
#if defined(__HIPCC__)
        const bool fa_kv_ok = !K::qsa_pools_fp8(pools) &&
                              ((st.kv_fmt == kKvInt8 && pools.k_q && pools.v_q && pools.k_scale && pools.v_scale) ||
                               (st.kv_fmt == kKvFp16 && pools.k_pool && pools.v_pool) ||
                               (st.kv_fmt == kKvQ4 && pools.k_q4 && pools.v_q4) ||
                               (st.kv_fmt == kKvK8V4 && pools.k_q && pools.k_scale && pools.v_q4));
        const bool use_fa_wmma = (vb == nullptr) && opt.prompt_tc && !exact_mode && N > kAttnVerifyMax &&
                                 s.hd == 256 && s.nh == s.nkv * 8 && q.page_size == 4 &&
                                 fa_kv_ok && pf_fa_wmma_enabled();
        const pm::QsaAttnPlan pf_plan = pm::select_qsa_attn_plan(
            N, s.nkv, st.kv_fmt, exact_mode, use_fa_wmma, /*is_verify=*/false, 1);
        const int fa_bq = pf_plan.bq;
        const int dense_limit = s.ix_budget + s.ixb - 1;   // n_kv <= width for pos <= 2050 (pos + 1 <= 2051)
        const int n_causal_raw = std::max(0, std::min(N, dense_limit - pos0));
        const int n_causal_aligned = use_fa_wmma ? ((n_causal_raw == N) ? N : ((n_causal_raw / fa_bq) * fa_bq)) : 0;
#else
        const bool use_fa_wmma = false;
        const int n_causal_aligned = 0;
#endif
        bool sel_sorted = true;
        for (int t0 = 0; t0 < N; t0 += sc.sel_batch) {
            const int nb = std::min(sc.sel_batch, N - t0);
            if (use_fa_wmma && !opt.dump_sel && (t0 + nb <= n_causal_aligned)) continue;
            const int32_t* steps0 = sc.steps + (size_t) t0 * K::kStepCount;
            const int64_t active = (int64_t) ((pos0 + t0 + nb) / s.ixb) + 1;
            const float* qi0 = sc.qi + (size_t) t0 * qw;
            bool tp_done = false;
            if (st.ix_i8 && st.ix_env && sc.tp_buf && N >= 2) {   // STRATA_HALO_Q4 fast form: the two-pass int8 scorer selects by itself
                halo_qsa::TwoPassScratch tp;
                halo_qsa::two_pass_scratch_assign(sc.sel_batch, st.max_ctx, sc.tp_buf, tp);
                tp_done = halo_qsa::halo_qsa_two_pass_select(
                    static_cast<const halo_qsa::HaloIxBlockI8*>(st.ix_i8),
                    static_cast<const halo_qsa::HaloIxSuperEnvI8*>(st.ix_env),
                    qi0, steps0, nb, static_cast<int>(active), sc.cap, halo_two_pass_sb(), tp,
                    sc.sel_ids + (size_t) t0 * sc.cap, stream);
            }
            if (!tp_done && st.ward.centroids && K::qsa_ward_lsa_enabled()) {
                tp_done = K::qsa_block_select_ward_lsa(
                    st.ward, st.ix_pooled, st.ix_dead, qi0, steps0, nb, sc.max_blocks, sc.cap, q,
                    sc.sel_ids + (size_t) t0 * sc.cap, stream, active,
                    sc.sel_scores, (uint64_t) sc.sel_batch * (uint64_t) sc.max_blocks * sizeof(float));
                if (tp_done) sel_sorted = false;
            }
            if (!tp_done && K::qsa_lsa_scan_enabled() && active >= K::qsa_lsa_min_blocks()) {
                tp_done = K::qsa_block_select_lsa(
                    st.ix_pooled, st.ix_dead, qi0, steps0, nb, sc.max_blocks, sc.cap, q,
                    sc.sel_ids + (size_t) t0 * sc.cap, stream, active,
                    sc.sel_scores, (uint64_t) sc.sel_batch * (uint64_t) sc.max_blocks * sizeof(float));
            }
            if (!tp_done) {
                bool scored = false;
#if defined(__HIPCC__)
                if (opt.score_tc && !exact_mode && nb >= 4 && active >= 1 && s.ixh == 4 && s.ixd == 128 && s.ixb == 4 &&
                    pf_score_wmma_enabled()) {
                    const dim3 sgrid(static_cast<unsigned>((active + 31) / 32), static_cast<unsigned>((nb + 15) / 16));
                    pm::k_qsa_block_scores_wmma_lowv<<<sgrid, 128, 0, stream>>>(
                        st.ix_pooled, qi0, steps0, nb, sc.max_blocks, static_cast<int>(active), sc.sel_scores);
                    k_q4_qsa_block_scores_tail<<<static_cast<unsigned>(nb), 32, 0, stream>>>(
                        st.ix_dead, qi0, steps0, sc.max_blocks, sc.sel_scores);
                    scored = true;
                }
#endif
                if (!scored && !(opt.score_tc && K::qsa_block_scores_tc(st.ix_pooled, st.ix_dead, qi0, steps0, nb, sc.max_blocks, q, sc.sel_scores, stream, active)))
                    K::qsa_block_scores(st.ix_pooled, st.ix_dead, qi0, steps0, nb, sc.max_blocks, q, sc.sel_scores, stream, active);
                K::qsa_block_topk(sc.sel_scores, steps0, nb, sc.max_blocks, sc.cap, q, sc.sel_ids + (size_t) t0 * sc.cap, stream, active);
            }
        }
        // 5. attention over the selected tokens
        if (st.kv_fmt == kKvQ4) K::fwht256_inplace_cuda(sc.q, (int64_t) N * s.nh, stream);   // <Hq, Hk> = <q, k>
        bool done = false;
        bool gate_done = false;
#if defined(__HIPCC__)
        if (sel_sorted && N >= 2 && N <= kAttnVerifyMax) {
            if (launch_verify_union_attn(s, st, sc, pools, sc.steps, q_proj, out, N, q, exact_mode, stream)) {
                done = true;
                gate_done = true;
            }
        }
        if (!done && use_fa_wmma && (sel_sorted || n_causal_aligned == N)) {
            auto run_fa = [&](auto kv_tag) {
                constexpr int KM = decltype(kv_tag)::value;
                float* dst = pf_plan.fused_gate ? out : sc.attn;
                if (n_causal_aligned > 0) {
                    launch_prefill_gqa_wmma<KM>(
                        sc.q, pools, nullptr, sc.steps, q_proj, dst,
                        n_causal_aligned, pos0, s.nkv, sc.cap, pf_plan.bm_rows, /*causal=*/true, stream);
                }
                if (n_causal_aligned < N) {
                    const int n_sp = N - n_causal_aligned;
                    launch_prefill_gqa_wmma<KM>(
                        sc.q + static_cast<size_t>(n_causal_aligned) * s.q_width(), pools,
                        sc.sel_ids + static_cast<size_t>(n_causal_aligned) * sc.cap,
                        sc.steps + static_cast<size_t>(n_causal_aligned) * K::kStepCount,
                        q_proj + static_cast<size_t>(n_causal_aligned) * 2 * s.q_width(),
                        dst + static_cast<size_t>(n_causal_aligned) * s.q_width(),
                        n_sp, pos0 + n_causal_aligned, s.nkv, sc.cap, pf_plan.bm_rows, /*causal=*/false, stream);
                }
            };
            if (st.kv_fmt == kKvInt8) {
                run_fa(std::integral_constant<int, 1>{});
                done = true; gate_done = pf_plan.fused_gate;
            } else if (st.kv_fmt == kKvFp16) {
                run_fa(std::integral_constant<int, 0>{});
                done = true; gate_done = pf_plan.fused_gate;
            } else if (st.kv_fmt == kKvQ4) {
                run_fa(std::integral_constant<int, 2>{});
                done = true; gate_done = pf_plan.fused_gate;
            } else if (st.kv_fmt == kKvK8V4) {
                run_fa(std::integral_constant<int, 3>{});
                done = true; gate_done = pf_plan.fused_gate;
            }
        }
#endif
        if (!done) {
            for (int t0 = 0; t0 < N; t0 += sc.attn_batch) {
                const int nb = std::min(sc.attn_batch, N - t0);
                K::qsa_decode_attn_batch(sc.q + (size_t) t0 * s.q_width(), pools, sc.sel_ids + (size_t) t0 * sc.cap, sc.steps + (size_t) t0 * K::kStepCount, sc.cap,
                                         q, sc.attn_scratch, sc.attn + (size_t) t0 * s.q_width(), nb, stream);
            }
        }
        if (!gate_done && (st.kv_fmt == kKvK8V4 || st.kv_fmt == kKvQ4)) K::fwht256_inplace_cuda(sc.attn, (int64_t) N * s.nh, stream);   // rotate back when not already handled by verify-union
        // 6. sigmoid output gate (second half of each q_proj head row)
        if (!gate_done) K::native_qsa_gate_apply(sc.attn, q_proj, out, N * s.nh, s.hd, stream);
    } catch (const std::exception& e) {
        err = std::string("attn_run: ") + e.what();
        return false;
    }
    return launch_ok(err, "attn_run");
}

// ---- graph-capturable decode
namespace {
__global__ void decode_pos_kernel(int32_t* pos, int32_t* steps, int p, int budget, int ixb) {
    const int i = threadIdx.x;
    if (i < 16) pos[i] = p;
    if (i == 0) {
        const int n_kv = p + 1;
        steps[K::kStepPos] = p;
        steps[K::kStepNKv] = n_kv;
        steps[K::kStepNBid] = n_kv / ixb;
        steps[K::kStepWidth] = min(n_kv, budget + n_kv % ixb);
    }
}
}  // namespace

size_t attn_decode_dev_bytes() { return 128; }
bool attn_decode_dev_assign(void* base, AttnDecodeDev& o) {
    if (!base) return false;
    o.pos = (int32_t*) base;
    o.steps = (int32_t*) ((uint8_t*) base + 64);
    return true;
}
void attn_decode_set_pos(const AttnShape& s, const AttnDecodeDev& d, int pos, cudaStream_t stream) {
    decode_pos_kernel<<<1, 32, 0, stream>>>(d.pos, d.steps, pos, s.ix_budget, s.ixb);
}

bool attn_decode_dev(const AttnShape& s, const AttnWeights& w, const AttnState& st, AttnScratch& sc, const AttnDecodeDev& d, const float* q_proj, const float* k_proj,
                     const float* v_proj, const float* idx_qk, float* out, cudaStream_t stream, std::string& err,
                     int64_t active_blocks_cap) {
    if (!shape_ok(s, err)) return false;
    if (s.nh > 16 || s.nkv > 16 || s.ixh > 16) { err = "attn_decode_dev: more than 16 rows per token"; return false; }
    const K::QsaShapes q = qshapes(s);
    const int qw = s.ixh * s.ixd;
    try {
        K::native_qsa_rms_norm_rope(q_proj, 2 * s.hd, w.q_g, sc.q, s.nh, s.hd, s.n_rot, kEps, K::rope_scaling(), d.pos, stream);
        K::native_qsa_rms_norm_rope(k_proj, s.hd, w.k_g, sc.k, s.nkv, s.hd, s.n_rot, kEps, K::rope_scaling(), d.pos, stream);
        split_idx_kernel<<<(unsigned) ((qw + s.ixd + 255) / 256), 256, 0, stream>>>(idx_qk, sc.qi, sc.raw, 1, qw, s.ixd);
        K::native_qsa_rms_norm_rope(sc.qi, s.ixd, w.ixq_g, sc.qi, s.ixh, s.ixd, s.n_rot, kEps, K::rope_scaling(), d.pos, stream);
        if (st.kv_fmt == kKvFp16) K::kv_append_step(st.k_pool, st.v_pool, st.page_table, d.steps, sc.k, v_proj, q, stream);
        else kv_append_fmt(s, st, sc, sc.k, v_proj, 1, d.steps, stream);
        const K::QsaIndexerBuffers ib{st.ix_tail, st.ix_dead, st.ix_pooled, st.ix_block_pos};
        K::native_qsa_indexer_append(sc.raw, d.steps + K::kStepPos, 0, w.ixk_g, kEps, ib, q, st.max_ctx, K::rope_scaling(), stream);
        if (st.ix_i8 && st.ix_env) {
            halo_qsa::k_halo_ix_sync_dev<<<1, 128, 0, stream>>>(
                st.ix_pooled, d.steps + K::kStepNKv, nullptr, static_cast<halo_qsa::HaloIxBlockI8*>(st.ix_i8),
                static_cast<halo_qsa::HaloIxSuperEnvI8*>(st.ix_env));
        }
        bool ward_sel_done = false;
        if (st.ward.centroids && K::qsa_ward_lsa_enabled()) {
            K::qsa_ward_cluster_dev_step(st.ix_pooled, d.steps, st.ward, stream);
            ward_sel_done = K::qsa_block_select_ward_lsa(
                st.ward, st.ix_pooled, st.ix_dead, sc.qi, d.steps, 1, sc.max_blocks, sc.cap, q,
                sc.sel_ids, stream, active_blocks_cap,
                sc.sel_scores, (uint64_t) sc.sel_batch * (uint64_t) sc.max_blocks * sizeof(float));
        }
        if (!ward_sel_done) {
            K::qsa_block_scores(st.ix_pooled, st.ix_dead, sc.qi, d.steps, 1, sc.max_blocks, q, sc.sel_scores, stream, active_blocks_cap);
            K::qsa_block_topk(sc.sel_scores, d.steps, 1, sc.max_blocks, sc.cap, q, sc.sel_ids, stream, active_blocks_cap);
        }
        if (st.kv_fmt == kKvQ4) K::fwht256_inplace_cuda(sc.q, (int64_t) s.nh, stream);
        K::qsa_decode_attn_batch(sc.q, pools_of(st), sc.sel_ids, d.steps, sc.cap, q, sc.attn_scratch, sc.attn, 1, stream);
        if (st.kv_fmt == kKvK8V4 || st.kv_fmt == kKvQ4) K::fwht256_inplace_cuda(sc.attn, (int64_t) s.nh, stream);
        K::native_qsa_gate_apply(sc.attn, q_proj, out, s.nh, s.hd, stream);
    } catch (const std::exception& e) {
        char dbg[512];
        std::snprintf(dbg, sizeof dbg, " [q=%p qg=%p out=%p pos=%p stream=%p nh=%d nkv=%d hd=%d ixd=%d rot=%d scaling.type=%d base=%g]", (const void*) q_proj, (const void*) w.q_g,
                      (const void*) sc.q, (const void*) d.pos, (void*) stream, s.nh, s.nkv, s.hd, s.ixd, s.n_rot, (int) K::rope_scaling().type, K::rope_scaling().freq_base);
        err = std::string("attn_decode_dev: ") + e.what() + dbg;
        return false;
    }
    return launch_ok(err, "attn_decode_dev");
}

// ---- graph-capturable windows
namespace {
// Fused tail restore (vb.tail_save -> st.ix_tail) + commit_pos: eliminates 10 D2D blit launches + 10 barriers per verify commit!
__global__ void commit_prep_kernel(float* __restrict__ ix_tail, const float* __restrict__ tail_save, int tail_floats,
                                   int32_t* __restrict__ posc, const int32_t* __restrict__ steps, const int32_t* __restrict__ keep, int n) {
    const int tid = static_cast<int>(threadIdx.x);
    for (int i = tid; i < tail_floats; i += static_cast<int>(blockDim.x)) ix_tail[i] = tail_save[i];
    if (tid < n) posc[tid] = tid < *keep ? steps[tid * K::kStepCount + K::kStepPos] : -1;
}
}  // namespace

size_t attn_win_dev_bytes(const AttnShape&) { return 32768; }
bool attn_win_dev_assign(const AttnShape&, void* base, AttnWinDev& o) {
    if (!base) return false;
    uint8_t* p = (uint8_t*) base;
    o.pos_q     = (int32_t*) p; p += 4096;
    o.pos_k     = (int32_t*) p; p += 4096;
    o.pos_i     = (int32_t*) p; p += 4096;
    o.steps     = (int32_t*) p; p += 2048;
    o.posc      = (int32_t*) p; p += 2048;
    o.steps_kv  = (int32_t*) p; p += 2048;
    o.steps_win = (int32_t*) p; p += 2048;
    o.pos0_save = (int32_t*) p;
    return true;
}
void attn_win_set_pos(const AttnShape& s, const AttnWinDev& d, int pos0, int n, cudaStream_t stream) {
    pm::k_qsa_win_pos_unified<<<4, 256, 0, stream>>>(
        s.nh, s.nkv, s.ixh, s.ixb, s.ix_budget, kAttnVerifyWideMax * 16,
        d.pos_q, d.pos_k, d.pos_i, d.steps, pos0, nullptr, 0, n);
}
// the same with the first position in DEVICE memory: *pos0_dev + add (MTP drafter)
void attn_win_set_pos_dev(const AttnShape& s, const AttnWinDev& d, const int32_t* pos0_dev, int add, int n, cudaStream_t stream) {
    pm::k_qsa_win_pos_unified<<<4, 256, 0, stream>>>(
        s.nh, s.nkv, s.ixh, s.ixb, s.ix_budget, kAttnVerifyWideMax * 16,
        d.pos_q, d.pos_k, d.pos_i, d.steps, 0, pos0_dev, add, n);
}

bool attn_window_dev(const AttnShape& s, const AttnWeights& w, const AttnState& st, AttnScratch& sc, const AttnWinDev& d, const AttnVerifyBuf& vb, int n, const float* q_proj,
                     const float* k_proj, const float* v_proj, const float* idx_qk, float* out, cudaStream_t stream, std::string& err) {
    if (!shape_ok(s, err)) return false;
    if (n < 1 || n > vb.cap || n > sc.max_n || s.nh > 16 || s.nkv > 16 || s.ixh > 16) { err = "attn_window_dev: n out of range"; return false; }
    const K::QsaShapes q = qshapes(s);
    const int qw = s.ixh * s.ixd;
    try {
        // Pass 1 (all 4 kernels/copies read/write strictly disjoint buffers; vb.raw copy fused into split_idx_kernel!)
        {
            q4kfd::ConcurrentScope conc(stream);
            K::native_qsa_rms_norm_rope(q_proj, 2 * s.hd, w.q_g, sc.q, n * s.nh, s.hd, s.n_rot, kEps, K::rope_scaling(), d.pos_q, stream);
            K::native_qsa_rms_norm_rope(k_proj, s.hd, w.k_g, sc.k, n * s.nkv, s.hd, s.n_rot, kEps, K::rope_scaling(), d.pos_k, stream);
            split_idx_kernel<<<(unsigned) (((size_t) n * (qw + s.ixd) + 255) / 256), 256, 0, stream>>>(idx_qk, sc.qi, sc.raw, n, qw, s.ixd, vb.raw);
            cudaMemcpyAsync(vb.tail_save, st.ix_tail, (size_t) kTail * s.ixd * 4, cudaMemcpyDeviceToDevice, stream);
        }
        // Pass 2 (kv_append on sc.k/v_proj, qi norm+rope on sc.qi, and indexer append on sc.raw -> st.ix_* are 100% disjoint;
        // guard ConcurrentScope to single-kernel kv_append formats since Q4/K8V4 run fwht256 -> kv_append_q4 sequentially!)
        const K::QsaIndexerBuffers ib{st.ix_tail, st.ix_dead, st.ix_pooled, st.ix_block_pos};
        const bool kv_one_kernel = (st.kv_fmt == kKvFp16 || st.kv_fmt == kKvInt8 || st.kv_fmt == kKvFp8);
        {
            q4kfd::ConcurrentScope conc(stream, kv_one_kernel);
            if (st.kv_fmt == kKvFp16) {
                launch_kv_append_fp16(s, st, sc.k, v_proj, n, 0, nullptr, nullptr, d.steps, stream);
            } else kv_append_fmt(s, st, sc, sc.k, v_proj, n, d.steps, stream);   // --kv int8 | fp8 | k8v4 | q4_0: the window's cells go through the format's own append (device step records)
            if (st.kv_fmt == kKvQ4) K::fwht256_inplace_cuda(sc.q, (int64_t) n * s.nh, stream);   // <Hq, Hk> = <q, k>
            K::native_qsa_rms_norm_rope(sc.qi, s.ixd, w.ixq_g, sc.qi, n * s.ixh, s.ixd, s.n_rot, kEps, K::rope_scaling(), d.pos_i, stream);
            K::native_qsa_indexer_append_steps(sc.raw, d.steps + K::kStepPos, K::kStepCount, n, 0, w.ixk_g, kEps, ib, q, st.max_ctx, K::rope_scaling(), stream);
        }
        const bool verify_share_ctx_ok = std::getenv("STRATA_QSA_VERIFY_SHARE") != nullptr || st.max_ctx >= 4096;
        const bool use_verify_share = (n >= 2 && n <= 9) && qsa_verify_share_enabled() &&
                                      verify_share_ctx_ok &&
                                      ((uint64_t) n * K::qsa_decode_attn_scratch_floats(sc.cap + 16, q) <=
                                       (uint64_t) sc.attn_batch * K::qsa_decode_attn_scratch_floats(sc.cap, q));
        if (use_verify_share) {
            // sc.k is dead after Pass 2 KV append and disjoint from sc.qi & sc.sel_scores.
            k_qsa_verify_mean_qi<<<(qw + 255) / 256, 256, 0, stream>>>(sc.qi, sc.k, n, qw, qsa_verify_share_anchor_only());
            K::qsa_block_scores(st.ix_pooled, st.ix_dead, sc.k, d.steps, 1, sc.max_blocks, q, sc.sel_scores, stream);
            K::qsa_block_topk(sc.sel_scores, d.steps, 1, sc.max_blocks, sc.cap, q, sc.sel_ids, stream);
            int32_t* d_shared_n = sc.sel_ids + (size_t) n * sc.cap - 1;
            k_qsa_verify_union_tail<<<1, 256, 0, stream>>>(sc.sel_ids, d.steps, n, sc.cap + 16, d_shared_n);
            const K::QsaAttnPools pools = pools_of(st);
            K::qsa_decode_attn_verify_shared(sc.q, pools, sc.sel_ids, d_shared_n, d.steps, sc.cap, q, sc.attn_scratch, sc.attn, n, stream);
            if (st.kv_fmt == kKvK8V4 || st.kv_fmt == kKvQ4) K::fwht256_inplace_cuda(sc.attn, (int64_t) n * s.nh, stream);
            K::native_qsa_gate_apply(sc.attn, q_proj, out, n * s.nh, s.hd, stream);
            return launch_ok(err, "attn_window_dev");
        }
        bool tp_done = false;
        // #7 fix: do NOT fire 55 extra two-pass kernels under default --max-ctx 32768 when live pos <= 8192;
        // for --max-ctx > 32768 (64K..256K graphed windows), two-pass kernels also early-exit on live pos <= 8192!
        if (st.max_ctx > halo_two_pass_win_min_ctx() && st.ix_i8 && st.ix_env && sc.tp_buf && n >= 2) {
            // Sync newly completed intra-window blocks into ix_i8/ix_env before two-pass selection.
            halo_qsa::k_halo_ix_sync_dev<<<1, 128, 0, stream>>>(
                st.ix_pooled, d.steps + K::kStepPos, nullptr,
                static_cast<halo_qsa::HaloIxBlockI8*>(st.ix_i8),
                static_cast<halo_qsa::HaloIxSuperEnvI8*>(st.ix_env), n);
            halo_qsa::TwoPassScratch tp;
            halo_qsa::two_pass_scratch_assign(sc.sel_batch, st.max_ctx, sc.tp_buf, tp);
            tp_done = halo_qsa::halo_qsa_two_pass_select(
                static_cast<const halo_qsa::HaloIxBlockI8*>(st.ix_i8),
                static_cast<const halo_qsa::HaloIxSuperEnvI8*>(st.ix_env),
                sc.qi, d.steps, n, sc.max_blocks, sc.cap, halo_two_pass_sb(), tp, sc.sel_ids, stream);
        }
        if (!tp_done) {
            K::qsa_block_scores(st.ix_pooled, st.ix_dead, sc.qi, d.steps, n, sc.max_blocks, q, sc.sel_scores, stream);             // capacity grid (active = -1)
            K::qsa_block_topk(sc.sel_scores, d.steps, n, sc.max_blocks, sc.cap, q, sc.sel_ids, stream);
        }
        const K::QsaAttnPools pools = pools_of(st);
#if defined(__HIPCC__)
        const bool exact_mode = halo_q4_exact() || env_truthy_local("STRATA_EXACT");
        if (n >= 2 && n <= kAttnVerifyMax && launch_verify_union_attn(s, st, sc, pools, d.steps, q_proj, out, n, q, exact_mode, stream)) {
            return launch_ok(err, "attn_window_dev");
        }
#endif
        for (int t0 = 0; t0 < n; t0 += sc.attn_batch) {
            const int nb = std::min(sc.attn_batch, n - t0);
            K::qsa_decode_attn_batch(sc.q + (size_t) t0 * s.q_width(), pools, sc.sel_ids + (size_t) t0 * sc.cap,
                                     d.steps + (size_t) t0 * K::kStepCount, sc.cap, q, sc.attn_scratch,
                                     sc.attn + (size_t) t0 * s.q_width(), nb, stream);
        }
        if (st.kv_fmt == kKvK8V4 || st.kv_fmt == kKvQ4) K::fwht256_inplace_cuda(sc.attn, (int64_t) n * s.nh, stream);   // the values are stored rotated: rotate the mix back
        K::native_qsa_gate_apply(sc.attn, q_proj, out, n * s.nh, s.hd, stream);
    } catch (const std::exception& e) {
        err = std::string("attn_window_dev: ") + e.what();
        return false;
    }
    return launch_ok(err, "attn_window_dev");
}

bool attn_window_commit_dev(const AttnShape& s, const AttnWeights& w, const AttnState& st, const AttnWinDev& d, const AttnVerifyBuf& vb, int n, const int32_t* keep_dev,
                            cudaStream_t stream, std::string& err) {
    if (n < 1 || n > vb.cap) { err = "attn_window_commit_dev: n out of range"; return false; }
    const K::QsaShapes q = qshapes(s);
    try {
        commit_prep_kernel<<<1, 256, 0, stream>>>(st.ix_tail, vb.tail_save, kTail * s.ixd, d.posc, d.steps, keep_dev, n);
        const K::QsaIndexerBuffers ib{st.ix_tail, st.ix_dead, st.ix_pooled, st.ix_block_pos};
        K::native_qsa_indexer_append_steps(vb.raw, d.posc, 1, n, 0, w.ixk_g, kEps, ib, q, st.max_ctx, K::rope_scaling(), stream);
        if (st.ix_i8 && st.ix_env) {
            halo_qsa::k_halo_ix_sync_dev<<<1, 128, 0, stream>>>(
                st.ix_pooled, d.steps + K::kStepPos, keep_dev, static_cast<halo_qsa::HaloIxBlockI8*>(st.ix_i8),
                static_cast<halo_qsa::HaloIxSuperEnvI8*>(st.ix_env), n);
        }
    } catch (const std::exception& e) {
        err = std::string("attn_window_commit_dev: ") + e.what();
        return false;
    }
    return launch_ok(err, "attn_window_commit_dev");
}

// ---- Blackwell Stage 9: graph-capturable m<=16 tree verify + commit (100% greedy bit-identical to T=1)
namespace {

__global__ void win_tree_pos_dev_kernel(const AttnShape s,
                                        int32_t* __restrict__ pos_q,
                                        int32_t* __restrict__ pos_k,
                                        int32_t* __restrict__ pos_i,
                                        int32_t* __restrict__ steps,
                                        int32_t* __restrict__ steps_kv,
                                        int32_t* __restrict__ pos0_save,
                                        const int32_t* __restrict__ pos0p,
                                        const int32_t* __restrict__ d_depth,
                                        const int32_t* __restrict__ d_kv_slot,
                                        int n) {
    const int pos0 = *pos0p;
    const int i = threadIdx.x;
    if (i == 0) *pos0_save = pos0;
    if (i < 16 * 16) {
        const int tq = min(i / s.nh, n - 1);
        const int tk = min(i / s.nkv, n - 1);
        const int ti = min(i / s.ixh, n - 1);
        pos_q[i] = pos0 + d_depth[tq];
        pos_k[i] = pos0 + d_depth[tk];
        pos_i[i] = pos0 + d_depth[ti];
    }
    if (i < n) {
        const int dep = d_depth[i];
        const int lpos = pos0 + dep;
        const int n_kv = lpos + 1;
        int32_t* r = steps + (size_t) i * K::kStepCount;
        r[K::kStepPos]   = lpos;
        r[K::kStepNKv]   = n_kv;
        r[K::kStepNBid]  = n_kv / s.ixb;
        r[K::kStepWidth] = min(n_kv, s.ix_budget + n_kv % s.ixb);

        // Provisional KV write places node i into unique cell pos0 + kv_slot (zero sibling/step collision)
        const int kv_slot = d_kv_slot ? d_kv_slot[i] : i;
        int32_t* rk = steps_kv + (size_t) i * K::kStepCount;
        rk[K::kStepPos]   = pos0 + kv_slot;
        rk[K::kStepNKv]   = pos0 + kv_slot + 1;
        rk[K::kStepNBid]  = (pos0 + kv_slot + 1) / s.ixb;
        rk[K::kStepWidth] = min(pos0 + kv_slot + 1, s.ix_budget + (pos0 + kv_slot + 1) % s.ixb);
    }
}

__global__ void scatter_raw_slots_kernel(const float* __restrict__ src,
                                         float* __restrict__ dst,
                                         const int32_t* __restrict__ slots,
                                         int n, int ixd) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * ixd) return;
    const int r = idx / ixd;
    const int c = idx - r * ixd;
    const int s = slots[r];
    if (s >= 0 && s < kAttnVerifyMax) dst[(size_t) s * ixd + c] = src[idx];
}

// Exact per-node intra-window indexer block score for completed 4-token blocks b in [pos0/4, n_bid[t]).
// Matches native_qsa_indexer.cu bit-for-bit without mutating st.ix_tail or st.ix_pooled.
// Grid: (n, 5), Block: 128 (4 warps = ixd=128 dims).
__global__ void __launch_bounds__(128)
k_tree_intra_block_scores(const float* __restrict__ ix_tail,
                          const float* __restrict__ raw_win,
                          const float* __restrict__ ixk_g,
                          const float* __restrict__ qi,
                          const int32_t* __restrict__ steps,
                          const int32_t* __restrict__ pos0p,
                          const int32_t* __restrict__ d_anc,
                          const float* __restrict__ cos_tab,
                          const float* __restrict__ sin_tab,
                          int max_blocks,
                          float* __restrict__ sel_scores) {
    const int t = blockIdx.x;
    const int b_off = blockIdx.y;
    const int d = threadIdx.x;   // 0..127
    const int pos0 = *pos0p;
    const int b0 = pos0 / 4;
    const int n_bid = steps[t * K::kStepCount + K::kStepNBid];
    const int b = b0 + b_off;
    if (b >= n_bid || b >= max_blocks) return;

    __shared__ float s_val[128];
    __shared__ float s_part[4];

    // Gather 4 F16-rounded raw keys for logical positions 4*b + j (j=0..3)
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int p = b * 4 + j;
        float v = 0.0f;
        if (p < pos0) {
            v = ix_tail[(p & 3) * 128 + d];
        } else {
            const int anc_node = d_anc[t * 16 + (p - pos0)];
            v = __half2float(__float2half_rn(raw_win[(size_t) anc_node * 128 + d]));
        }
        sum = (j == 0) ? v : __fadd_rn(sum, v);
    }
    const float mean = __fmaf_rn(0.25f, sum, 0.0f);

    float sq = mean * mean;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    if ((d & 31) == 0) s_part[d >> 5] = sq;
    __syncthreads();
    const float tot_sq = s_part[0] + s_part[1] + s_part[2] + s_part[3];
    const float inv = rsqrtf(tot_sq * (1.0f / 128.0f) + kEps);
    s_val[d] = inv * mean * ixk_g[d];
    __syncthreads();

    float ky = s_val[d];
    if (d < 64) {
        const int pair = d & 31;
        const int rope_pos = b * 4;
        const float c = cos_tab[(size_t) rope_pos * 32 + pair];
        const float s = sin_tab[(size_t) rope_pos * 32 + pair];
        const float a = s_val[pair];
        const float z = s_val[pair + 32];
        ky = (d < 32) ? (a * c - z * s) : (a * s + z * c);
    }

    float score = 0.0f;
    const float* qt = qi + (size_t) t * 4 * 128;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        float dot = ky * qt[h * 128 + d];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
        if ((d & 31) == 0) s_part[d >> 5] = dot;
        __syncthreads();
        if (d == 0) {
            const float hd_sum = s_part[0] + s_part[1] + s_part[2] + s_part[3];
            if (hd_sum > 0.0f) score += hd_sum;
        }
        __syncthreads();
    }
    if (d == 0) sel_scores[(size_t) t * max_blocks + b] = score;
}

// Remap selected logical cells >= pos0 to their provisional physical KV cells pos0 + anc[t][cell - pos0].
// Grid: (n, 1), Block: 256.
__global__ void __launch_bounds__(256)
k_remap_tree_sel_ids(int32_t* __restrict__ sel_ids,
                     const int32_t* __restrict__ steps,
                     const int32_t* __restrict__ pos0p,
                     const int32_t* __restrict__ d_anc,
                     int cap) {
    const int t = blockIdx.x;
    const int pos0 = *pos0p;
    const int width = steps[t * K::kStepCount + K::kStepWidth];
    int32_t* row = sel_ids + (size_t) t * cap;
    const int32_t* anc = d_anc + t * 16;
    for (int j = threadIdx.x; j < width; j += blockDim.x) {
        const int cell = row[j];
        if (cell >= pos0) {
            const int d = cell - pos0;
            if (d < 16) row[j] = pos0 + anc[d];
        }
    }
}

__global__ void k_tree_commit_meta(int32_t* __restrict__ posc,
                                   int32_t* __restrict__ steps_win,
                                   const int32_t* __restrict__ pos0p,
                                   const int32_t* __restrict__ keep_dev,
                                   int n, int budget, int ixb) {
    const int t = threadIdx.x;
    if (t >= n) return;
    const int pos0 = *pos0p;
    const int keep = max(1, min(*keep_dev, n));
    const bool active = (t < keep);
    posc[t] = active ? (pos0 + t) : -1;
    const int cpos = active ? (pos0 + t) : -1;
    const int nkv = active ? (pos0 + t + 1) : 0;
    int32_t* r = steps_win + (size_t) t * K::kStepCount;
    r[K::kStepPos]   = cpos;
    r[K::kStepNKv]   = nkv;
    r[K::kStepNBid]  = nkv / ixb;
    r[K::kStepWidth] = min(nkv, budget + nkv % ixb);
}

__global__ void __launch_bounds__(256)
k_tree_gather_commit(const float* __restrict__ k_save,
                     const float* __restrict__ v_save,
                     const float* __restrict__ raw_save,
                     float* __restrict__ k_win,
                     float* __restrict__ v_win,
                     float* __restrict__ raw_win,
                     const int32_t* __restrict__ win_slots,
                     const int32_t* __restrict__ keep_dev,
                     int n, int kv_w, int ixd) {
    const int keep = max(1, min(*keep_dev, n));
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int tot_kv = n * kv_w;
    if (i < tot_kv) {
        const int t = i / kv_w;
        const int c = i - t * kv_w;
        const int slot = win_slots[min(t, keep - 1)];
        k_win[i] = k_save[(size_t) slot * kv_w + c];
        v_win[i] = v_save[(size_t) slot * kv_w + c];
    }
    const int tot_raw = n * ixd;
    if (i < tot_raw) {
        const int t = i / ixd;
        const int c = i - t * ixd;
        const int slot = win_slots[min(t, keep - 1)];
        raw_win[i] = raw_save[(size_t) slot * ixd + c];
    }
}

}  // namespace

void attn_win_set_tree_dev(const AttnShape& s, const AttnWinDev& d, const int32_t* pos0_dev, const int32_t* d_depth, int n, cudaStream_t stream) {
    win_tree_pos_dev_kernel<<<1, 256, 0, stream>>>(s, d.pos_q, d.pos_k, d.pos_i, d.steps, d.steps_kv, d.pos0_save, pos0_dev, d_depth, nullptr, n);
}

void attn_win_set_tree_slots_dev(const AttnShape& s, const AttnWinDev& d, const int32_t* pos0_dev, const int32_t* d_depth, const int32_t* d_kv_slot, int n, cudaStream_t stream) {
    win_tree_pos_dev_kernel<<<1, 256, 0, stream>>>(s, d.pos_q, d.pos_k, d.pos_i, d.steps, d.steps_kv, d.pos0_save, pos0_dev, d_depth, d_kv_slot, n);
}

bool attn_window_tree_dev(const AttnShape& s, const AttnWeights& w, const AttnState& st, AttnScratch& sc, const AttnWinDev& d, const AttnVerifyBuf& vb, int n,
                          const int32_t* d_anc, const float* q_proj, const float* k_proj, const float* v_proj, const float* idx_qk, float* out,
                          cudaStream_t stream, std::string& err, const int32_t* d_kv_slot, bool allow_union) {
    if (!shape_ok(s, err)) return false;
    if (n < 1 || n > kAttnVerifyMax || n > sc.max_n || s.nh > 16 || s.nkv > 16 || s.ixh > 16) {
        err = "attn_window_tree_dev: n out of range";
        return false;
    }
    const K::QsaShapes q = qshapes(s);
    const int qw = s.ixh * s.ixd;
    const bool provisional_slots = (d_kv_slot != nullptr);
    try {
        // 1. Q/K RMSNorm + RoPE at logical depth positions pos0 + depth[t], split idx_qk, save raw V (target commit path only)
        {
            q4kfd::ConcurrentScope conc(stream);
            K::native_qsa_rms_norm_rope(q_proj, 2 * s.hd, w.q_g, sc.q, n * s.nh, s.hd, s.n_rot, kEps, K::rope_scaling(), d.pos_q, stream);
            K::native_qsa_rms_norm_rope(k_proj, s.hd, w.k_g, sc.k, n * s.nkv, s.hd, s.n_rot, kEps, K::rope_scaling(), d.pos_k, stream);
            split_idx_kernel<<<(unsigned) (((size_t) n * (qw + s.ixd) + 255) / 256), 256, 0, stream>>>(
                idx_qk, sc.qi, sc.raw, n, qw, s.ixd, provisional_slots ? nullptr : vb.raw);
            if (!provisional_slots)
                cudaMemcpyAsync(vb.v_save, v_proj, (size_t) n * s.kv_width() * 4, cudaMemcpyDeviceToDevice, stream);
        }

        // 2. Save unrotated K (target commit path), scatter raw indexer keys (MTP slot path), provisional KV write, IXQ norm+rope
        // Guard ConcurrentScope to single-kernel read-only-on-sc.k formats (Q4 rotates sc.k in-place!).
        const bool kv_one_kernel = (st.kv_fmt == kKvFp16 || st.kv_fmt == kKvInt8 || st.kv_fmt == kKvFp8);
        {
            q4kfd::ConcurrentScope conc(stream, kv_one_kernel);
            if (provisional_slots) {
                scatter_raw_slots_kernel<<<(unsigned) (((size_t) n * s.ixd + 255) / 256), 256, 0, stream>>>(
                    sc.raw, vb.raw, d_kv_slot, n, s.ixd);
            } else {
                cudaMemcpyAsync(vb.k_save, sc.k, (size_t) n * s.kv_width() * 4, cudaMemcpyDeviceToDevice, stream);
            }
            if (st.kv_fmt == kKvFp16) {
                launch_kv_append_fp16(s, st, sc.k, v_proj, n, 0, nullptr, nullptr, d.steps_kv, stream);
            } else {
                kv_append_fmt(s, st, sc, sc.k, v_proj, n, d.steps_kv, stream);
            }
            if (st.kv_fmt == kKvQ4) K::fwht256_inplace_cuda(sc.q, (int64_t) n * s.nh, stream);
            K::native_qsa_rms_norm_rope(sc.qi, s.ixd, w.ixq_g, sc.qi, n * s.ixh, s.ixd, s.n_rot, kEps, K::rope_scaling(), d.pos_i, stream);
        }

        // 3. Indexer block scores WITHOUT mutating st.ix_tail / st.ix_pooled:
        //    - committed blocks b < pos0/4 are already exact in st.ix_pooled
        //    - intra-window blocks pos0/4 <= b < n_bid[t] are overwritten per-node along d_anc[t] (using vb.raw)
        K::qsa_block_scores(st.ix_pooled, st.ix_dead, sc.qi, d.steps, n, sc.max_blocks, q, sc.sel_scores, stream);
        if (g_cos && g_sin) {
            k_tree_intra_block_scores<<<dim3(n, 5), 128, 0, stream>>>(
                st.ix_tail, vb.raw, w.ixk_g, sc.qi, d.steps, d.pos0_save, d_anc, g_cos, g_sin, sc.max_blocks, sc.sel_scores);
        }
        K::qsa_block_topk(sc.sel_scores, d.steps, n, sc.max_blocks, sc.cap, q, sc.sel_ids, stream);

        // 4. Remap logical cells >= pos0 to provisional physical cells pos0 + d_anc[t][cell - pos0]
        k_remap_tree_sel_ids<<<n, 256, 0, stream>>>(sc.sel_ids, d.steps, d.pos0_save, d_anc, sc.cap);

        // 5. Shared-KV exact-union tree attention (preserves n >= 5 WMMA guard!) with exact fallback
        const K::QsaAttnPools pools = pools_of(st);
#if defined(__HIPCC__)
        const bool exact_mode = halo_q4_exact() || env_truthy_local("STRATA_EXACT");
        if (allow_union && n >= 2 && n <= kAttnVerifyMax &&
            launch_verify_union_attn(s, st, sc, pools, d.steps, q_proj, out, n, q, exact_mode, stream, d_anc, d.pos0_save)) {
            return launch_ok(err, "attn_window_tree_dev");
        }
#endif
        K::qsa_decode_attn_batch(sc.q, pools, sc.sel_ids, d.steps, sc.cap, q, sc.attn_scratch, sc.attn, n, stream);
        if (st.kv_fmt == kKvK8V4 || st.kv_fmt == kKvQ4) K::fwht256_inplace_cuda(sc.attn, (int64_t) n * s.nh, stream);
        K::native_qsa_gate_apply(sc.attn, q_proj, out, n * s.nh, s.hd, stream);
    } catch (const std::exception& e) {
        err = std::string("attn_window_tree_dev: ") + e.what();
        return false;
    }
    return launch_ok(err, "attn_window_tree_dev");
}

bool attn_window_commit_tree_dev(const AttnShape& s, const AttnWeights& w, const AttnState& st, AttnScratch& sc, const AttnWinDev& d, const AttnVerifyBuf& vb, int n,
                                 const int32_t* d_win_slots, const int32_t* keep_dev, cudaStream_t stream, std::string& err) {
    if (n < 1 || n > kAttnVerifyMax) { err = "attn_window_commit_tree_dev: n out of range"; return false; }
    // Single-layer transient gather buffers live in sc.q (dead during commit, disjoint from sc.k & sc.v_rot used by kv_append_fmt).
    const size_t kv_win_b = al16((size_t) kAttnVerifyMax * s.kv_width() * 4);
    const size_t raw_win_b = al16((size_t) kAttnVerifyMax * s.ixd * 4);
    const size_t q_bytes = (size_t) sc.max_n * s.q_width() * 4;
    if (!sc.q || q_bytes < 2 * kv_win_b + raw_win_b) { err = "attn_window_commit_tree_dev: scratch too small for commit gather"; return false; }
    uint8_t* wp = reinterpret_cast<uint8_t*>(sc.q);
    float* k_win = reinterpret_cast<float*>(wp); wp += kv_win_b;
    float* v_win = reinterpret_cast<float*>(wp); wp += kv_win_b;
    float* raw_win = reinterpret_cast<float*>(wp);
    const K::QsaShapes q = qshapes(s);
    try {
        k_tree_commit_meta<<<1, 32, 0, stream>>>(d.posc, d.steps_win, d.pos0_save, keep_dev, n, s.ix_budget, s.ixb);
        const int max_el = std::max(n * s.kv_width(), n * s.ixd);
        k_tree_gather_commit<<<(max_el + 255) / 256, 256, 0, stream>>>(
            vb.k_save, vb.v_save, vb.raw, k_win, v_win, raw_win, d_win_slots, keep_dev, n, s.kv_width(), s.ixd);
        // Write winning KV cells into contiguous positions pos0 .. pos0 + keep - 1 (t >= keep skipped cleanly!)
        if (st.kv_fmt == kKvFp16) {
            launch_kv_append_fp16(s, st, k_win, v_win, n, 0, d.pos0_save, keep_dev, nullptr, stream);
        } else {
            kv_append_fmt(s, st, sc, k_win, v_win, n, d.steps_win, stream);
        }
        // Append winning raw indexer keys at pos0 .. pos0 + keep - 1 (st.ix_tail was untouched during verify!)
        const K::QsaIndexerBuffers ib{st.ix_tail, st.ix_dead, st.ix_pooled, st.ix_block_pos};
        K::native_qsa_indexer_append_steps(raw_win, d.posc, 1, n, 0, w.ixk_g, kEps, ib, q, st.max_ctx, K::rope_scaling(), stream);
        // Sync INT8 two-pass indexer blocks & super-envelopes for newly committed blocks
        if (st.ix_i8 && st.ix_env) {
            halo_qsa::k_halo_ix_sync_dev<<<1, 128, 0, stream>>>(
                st.ix_pooled, d.pos0_save, keep_dev,
                static_cast<halo_qsa::HaloIxBlockI8*>(st.ix_i8),
                static_cast<halo_qsa::HaloIxSuperEnvI8*>(st.ix_env));
        }
    } catch (const std::exception& e) {
        err = std::string("attn_window_commit_tree_dev: ") + e.what();
        return false;
    }
    return launch_ok(err, "attn_window_commit_tree_dev");
}

bool attn_rollback(const AttnShape& s, const AttnWeights& w, const AttnState& st, AttnScratch& sc, AttnVerifyBuf& vb, int n_keep, cudaStream_t stream, std::string& err,
                   const AttnOptions& opt) {
    if (n_keep < 0 || n_keep > vb.n) { err = "attn_rollback: n_keep out of range"; return false; }
    try {
        cudaMemcpyAsync(st.ix_tail, vb.tail_save, (size_t) kTail * s.ixd * 4, cudaMemcpyDeviceToDevice, stream);
        if (n_keep > 0) indexer_append(s, w, st, sc, vb.raw, n_keep, vb.pos0, opt, stream);
    } catch (const std::exception& e) {
        err = std::string("attn_rollback: ") + e.what();
        return false;
    }
    vb.n = 0;
    return launch_ok(err, "attn_rollback");
}

// ---- STRATA_HALO_Q4: Single-Stream Batched QSA Decode across B independent slots ----
namespace {

constexpr int kHaloBatchChunk = 16;

struct HaloBatchPosChunk {
    int32_t pos[64];
};

__global__ void __launch_bounds__(256) k_halo_batch_pos_steps(HaloBatchPosChunk bp, int n, int r0, int budget, int ixb,
                                                              int nh, int nkv, int ixh,
                                                              int32_t* __restrict__ steps,
                                                              int32_t* __restrict__ pos_q,
                                                              int32_t* __restrict__ pos_k,
                                                              int32_t* __restrict__ pos_i) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        const int p = bp.pos[tid];
        const int n_kv = p + 1;
        int32_t* r = steps + (size_t) (r0 + tid) * K::kStepCount;
        r[K::kStepPos] = p;
        r[K::kStepNKv] = n_kv;
        r[K::kStepNBid] = n_kv / ixb;
        r[K::kStepWidth] = min(n_kv, budget + n_kv % ixb);
    }
    const int total_q = n * nh;
    for (int i = tid; i < total_q; i += blockDim.x * gridDim.x) {
        pos_q[(size_t) r0 * nh + i] = bp.pos[i / nh];
    }
    if (pos_k) {
        const int total_k = n * nkv;
        for (int i = tid; i < total_k; i += blockDim.x * gridDim.x) {
            pos_k[(size_t) r0 * nkv + i] = bp.pos[i / nkv];
        }
    }
    if (pos_i) {
        const int total_i = n * ixh;
        for (int i = tid; i < total_i; i += blockDim.x * gridDim.x) {
            pos_i[(size_t) r0 * ixh + i] = bp.pos[i / ixh];
        }
    }
}

__global__ void __launch_bounds__(256) k_halo_batch_pos_expand(const int32_t* __restrict__ steps, int B, int per,
                                                               int32_t* __restrict__ out_pos) {
    const int total = B * per;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += blockDim.x * gridDim.x) {
        out_pos[i] = steps[(size_t) (i / per) * K::kStepCount + K::kStepPos];
    }
}

struct HaloKvFp16Slots {
    uint16_t* kp[kHaloBatchChunk];
    uint16_t* vp[kHaloBatchChunk];
    const int32_t* pt[kHaloBatchChunk];
    int32_t pos[kHaloBatchChunk];
};

__global__ void __launch_bounds__(256) k_halo_kv_append_fp16_slots(HaloKvFp16Slots a, const float* __restrict__ k,
                                                                   const float* __restrict__ v, int nkv, int hd) {
    const int r = blockIdx.y;
    const int h = blockIdx.x;
    const int d = threadIdx.x;
    if (d >= hd) return;
    const int cell = a.pos[r];
    const int32_t page = a.pt[r][cell >> 2];
    if (page < 0) return;
    const size_t row = ((size_t) page * nkv + h) * 4 + (cell & 3);
    const size_t src = ((size_t) r * nkv + h) * hd + d;
    a.kp[r][row * hd + d] = K::f16_from_f32(k[src]);
    a.vp[r][row * hd + d] = K::f16_from_f32(v[src]);
}

struct HaloKvI8Slots {
    int8_t* kq[kHaloBatchChunk];
    int8_t* vq[kHaloBatchChunk];
    uint16_t* ks[kHaloBatchChunk];
    uint16_t* vs[kHaloBatchChunk];
    const int32_t* pt[kHaloBatchChunk];
    int32_t pos[kHaloBatchChunk];
};

// Exact same arithmetic as strata::kernels::kv_append_q8_kernel (non-FP8 int8) for up to 16 slots in 1 launch.
__global__ void __launch_bounds__(64) k_halo_kv_append_i8_slots(HaloKvI8Slots a, const float* __restrict__ kcur,
                                                                const float* __restrict__ vcur, int nkv, int hd) {
    const int r = blockIdx.z >> 1;
    const bool is_v = (blockIdx.z & 1) == 1;
    const int h = blockIdx.x;
    const int g = blockIdx.y;
    const int t = threadIdx.x;   // 0..63
    const int groups = hd >> 6;
    const size_t src = ((size_t) r * nkv + h) * hd + g * 64 + t;
    const float x = (is_v ? vcur : kcur)[src];
    float am = fabsf(x);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    __shared__ float wmax[2];
    if ((t & 31) == 0) wmax[t >> 5] = am;
    __syncthreads();
    const float amax = fmaxf(wmax[0], wmax[1]);
    const uint16_t sbits = K::f16_from_f32(amax / 127.0f);
    const float sf = K::f32_from_f16(sbits);
    int q = 0;
    if (sf > 0.0f) {
        q = __float2int_rn(x / sf);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
    }
    const int cell = a.pos[r];
    const int32_t page = a.pt[r][cell >> 2];
    if (page >= 0) {
        const size_t row = ((size_t) page * nkv + h) * 4 + (cell & 3);
        (is_v ? a.vq[r] : a.kq[r])[row * hd + g * 64 + t] = (int8_t) q;
        if (t == 0) (is_v ? a.vs[r] : a.ks[r])[row * groups + g] = sbits;
    }
}

struct HaloIxAppendSlots {
    float* tail[kHaloBatchChunk];
    float* dead[kHaloBatchChunk];
    float* pooled[kHaloBatchChunk];
    int32_t* block_pos[kHaloBatchChunk];
    halo_qsa::HaloIxBlockI8* ix_i8[kHaloBatchChunk];
    halo_qsa::HaloIxSuperEnvI8* ix_env[kHaloBatchChunk];
    int32_t pos[kHaloBatchChunk];
};

// Invariants relied upon by parameterized KFD AQL batch-graph pos subfield patching (q4_engine.cu).
static_assert(offsetof(HaloBatchPosChunk, pos) == 0u, "HaloBatchPosChunk::pos offset changed");
static_assert(offsetof(HaloKvFp16Slots, pos) == 384u, "HaloKvFp16Slots::pos offset changed");
static_assert(offsetof(HaloKvI8Slots, pos) == 640u, "HaloKvI8Slots::pos offset changed");
static_assert(offsetof(HaloIxAppendSlots, pos) == 768u, "HaloIxAppendSlots::pos offset changed");

// Bit-identical batched form of native_qsa_indexer_append (with g_cos/g_sin table) + inline two-pass INT8 sync.
__global__ void __launch_bounds__(128) k_halo_batch_ix_append(HaloIxAppendSlots a, const float* __restrict__ raw,
                                                              const float* __restrict__ gamma, const float* __restrict__ cos_tab,
                                                              const float* __restrict__ sin_tab, int max_cells) {
    constexpr int D = 128, R = 4, ROT = 64;
    __shared__ float values[D];
    __shared__ float partials[4];
    const int r = blockIdx.x;
    const int d = threadIdx.x;   // 0..127
    const int pos = a.pos[r];
    if (pos < 0 || pos >= max_cells) return;
    const float* raw_step = raw + (size_t) r * D;
    float* tail = a.tail[r];
    float* dead = a.dead[r];
    float* pooled = a.pooled[r];
    const int slot = pos & 3;
    const float incoming = __half2float(__float2half_rn(raw_step[d]));
    if (slot < R - 1) tail[slot * D + d] = incoming;
    if (pos == 0 || slot == R - 1) {
        float sum = (pos == 0) ? incoming : tail[d];
#pragma unroll
        for (int j = 1; j < R; ++j)
            sum = __fadd_rn(sum, (pos == 0 || j == R - 1) ? incoming : tail[j * D + d]);
        const float mean = __fmaf_rn(0.25f, sum, 0.0f);
        float sq = mean * mean;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        const int lane = d & 31;
        if (lane == 0) partials[d >> 5] = sq;
        __syncthreads();
        const float tot_sq = (partials[0] + partials[1]) + (partials[2] + partials[3]);
        const float scale = rsqrtf(tot_sq / (float) D + kEps);
        values[d] = scale * mean * gamma[d];
        __syncthreads();
        const int b = pos >> 2;
        const int rope_pos = (pos == 0) ? 0 : (R * b);
        float y = values[d];
        if (d < ROT) {
            const int pair = d & 31;
            const float c = cos_tab[(size_t) rope_pos * (ROT / 2) + pair];
            const float s = sin_tab[(size_t) rope_pos * (ROT / 2) + pair];
            const float av = values[pair], zv = values[pair + ROT / 2];
            y = (d < ROT / 2) ? (av * c - zv * s) : (av * s + zv * c);
        }
        pooled[(size_t) b * D + d] = y;
        if (pos == 0) dead[d] = y;
        else pooled[(size_t) (b + 1) * D + d] = dead[d];
        if (d == 0 && pos != 0) *a.block_pos[r] = rope_pos;
        // Keep fast-mode Two-Pass INT8 indexer blocks & envelopes synchronized (shared pm helpers!)
        if (pos != 0 && a.ix_i8[r] && a.ix_env[r]) {
            __syncthreads();
            pm::pm_ix_quant_block_128(pooled, b, d, partials, a.ix_i8[r][b].k, &a.ix_i8[r][b].scale);
            __syncthreads();
            const int sb = b >> 4;
            pm::pm_ix_update_env_128(pooled, sb, b + 1, d, partials,
                                     a.ix_env[r][sb].k_max, a.ix_env[r][sb].k_min, &a.ix_env[r][sb].scale);
        }
    }
}

}  // namespace

bool attn_decode_batch_slots(const AttnShape& s, const AttnWeights& w, const AttnState* const* sts, AttnScratch& sc,
                             const float* q_proj, const float* k_proj, const float* v_proj, const float* idx_qk,
                             int B, const int* pos_of, float* out, cudaStream_t stream, std::string& err) {
    if (!shape_ok(s, err)) return false;
    if (B < 1 || B > sc.max_n || B > sc.sel_batch) { err = "attn_decode_batch_slots: B out of range"; return false; }
    const K::QsaShapes q = qshapes(s);
    const int qw = s.ixh * s.ixd;
    const int kv_fmt = sts[0]->kv_fmt;
    int max_active = 1;
    for (int r = 0; r < B; ++r) {
        if (pos_of[r] < 0 || pos_of[r] >= sts[r]->max_ctx) { err = "attn_decode_batch_slots: position out of range"; return false; }
        const int act = (pos_of[r] + 1) / s.ixb + 1;
        if (act > max_active) max_active = act;
    }
    try {
        const bool packed_pos = static_cast<size_t>(B) * static_cast<size_t>(s.nh + s.nkv + s.ixh) <=
                                static_cast<size_t>(sc.max_n) * static_cast<size_t>(s.nh);
        int32_t* const pos_q = sc.pos;
        int32_t* const pos_k = packed_pos ? (sc.pos + static_cast<size_t>(B) * s.nh) : sc.pos;
        int32_t* const pos_i = packed_pos ? (sc.pos + static_cast<size_t>(B) * (s.nh + s.nkv)) : sc.pos;
        // 1. Build steps [B][4] and pos_q / pos_k / pos_i on GPU without host sync (1 launch when packed_pos fits in sc.pos)
        for (int r0 = 0; r0 < B; r0 += 64) {
            const int nb = std::min(64, B - r0);
            HaloBatchPosChunk bp{};
            for (int i = 0; i < nb; ++i) bp.pos[i] = pos_of[r0 + i];
            k_halo_batch_pos_steps<<<1, 256, 0, stream>>>(
                bp, nb, r0, s.ix_budget, s.ixb, s.nh, s.nkv, s.ixh, sc.steps,
                pos_q, packed_pos ? pos_k : nullptr, packed_pos ? pos_i : nullptr);
        }
        // 2. Q / K / index_qk norm + RoPE (1 launch each across all B slots)
        norm_rope_rows(q_proj, 2 * s.hd, w.q_g, sc.q, B * s.nh, s.hd, s.n_rot, kEps, K::rope_scaling(), pos_q, stream);
        if (!packed_pos) k_halo_batch_pos_expand<<<(B * s.nkv + 255) / 256, 256, 0, stream>>>(sc.steps, B, s.nkv, pos_k);
        norm_rope_rows(k_proj, s.hd, w.k_g, sc.k, B * s.nkv, s.hd, s.n_rot, kEps, K::rope_scaling(), pos_k, stream);
        split_idx_kernel<<<(unsigned) (((size_t) B * (qw + s.ixd) + 255) / 256), 256, 0, stream>>>(idx_qk, sc.qi, sc.raw, B, qw, s.ixd);
        if (!packed_pos) k_halo_batch_pos_expand<<<(B * s.ixh + 255) / 256, 256, 0, stream>>>(sc.steps, B, s.ixh, pos_i);
        norm_rope_rows(sc.qi, s.ixd, w.ixq_g, sc.qi, B * s.ixh, s.ixd, s.n_rot, kEps, K::rope_scaling(), pos_i, stream);

        // 3. Batched KV append across B slots
        if (kv_fmt == kKvFp16) {
            for (int r0 = 0; r0 < B; r0 += kHaloBatchChunk) {
                const int nb = std::min(kHaloBatchChunk, B - r0);
                HaloKvFp16Slots a{};
                for (int i = 0; i < nb; ++i) {
                    a.kp[i] = sts[r0 + i]->k_pool;
                    a.vp[i] = sts[r0 + i]->v_pool;
                    a.pt[i] = sts[r0 + i]->page_table;
                    a.pos[i] = pos_of[r0 + i];
                }
                k_halo_kv_append_fp16_slots<<<dim3((unsigned) s.nkv, (unsigned) nb), (unsigned) s.hd, 0, stream>>>(
                    a, sc.k + (size_t) r0 * s.kv_width(), v_proj + (size_t) r0 * s.kv_width(), s.nkv, s.hd);
            }
        } else if (kv_fmt == kKvInt8) {
            for (int r0 = 0; r0 < B; r0 += kHaloBatchChunk) {
                const int nb = std::min(kHaloBatchChunk, B - r0);
                HaloKvI8Slots a{};
                for (int i = 0; i < nb; ++i) {
                    a.kq[i] = sts[r0 + i]->k_q;
                    a.vq[i] = sts[r0 + i]->v_q;
                    a.ks[i] = sts[r0 + i]->k_scale;
                    a.vs[i] = sts[r0 + i]->v_scale;
                    a.pt[i] = sts[r0 + i]->page_table;
                    a.pos[i] = pos_of[r0 + i];
                }
                k_halo_kv_append_i8_slots<<<dim3((unsigned) s.nkv, (unsigned) (s.hd / 64), (unsigned) (2 * nb)), 64, 0, stream>>>(
                    a, sc.k + (size_t) r0 * s.kv_width(), v_proj + (size_t) r0 * s.kv_width(), s.nkv, s.hd);
            }
        } else {
            // fp8 / q4_0 / k8v4: reuse existing format-specific append per slot (still single-stream, 0 OS threads)
            for (int r = 0; r < B; ++r) {
                kv_append_fmt(s, *sts[r], sc, sc.k + (size_t) r * s.kv_width(), v_proj + (size_t) r * s.kv_width(),
                              1, sc.steps + (size_t) r * K::kStepCount, stream);
            }
        }

        // 4. Batched indexer append across B slots (1..4 launches instead of B)
        if (g_cos && g_sin) {
            for (int r0 = 0; r0 < B; r0 += kHaloBatchChunk) {
                const int nb = std::min(kHaloBatchChunk, B - r0);
                HaloIxAppendSlots a{};
                for (int i = 0; i < nb; ++i) {
                    a.tail[i] = sts[r0 + i]->ix_tail;
                    a.dead[i] = sts[r0 + i]->ix_dead;
                    a.pooled[i] = sts[r0 + i]->ix_pooled;
                    a.block_pos[i] = sts[r0 + i]->ix_block_pos;
                    a.ix_i8[i] = static_cast<halo_qsa::HaloIxBlockI8*>(sts[r0 + i]->ix_i8);
                    a.ix_env[i] = static_cast<halo_qsa::HaloIxSuperEnvI8*>(sts[r0 + i]->ix_env);
                    a.pos[i] = pos_of[r0 + i];
                }
                k_halo_batch_ix_append<<<(unsigned) nb, 128, 0, stream>>>(
                    a, sc.raw + (size_t) r0 * s.ixd, w.ixk_g, g_cos, g_sin, sts[0]->max_ctx);
            }
        } else {
            for (int r = 0; r < B; ++r) {
                const K::QsaIndexerBuffers ib{sts[r]->ix_tail, sts[r]->ix_dead, sts[r]->ix_pooled, sts[r]->ix_block_pos};
                K::native_qsa_indexer_append(sc.raw + (size_t) r * s.ixd, sc.steps + (size_t) r * K::kStepCount + K::kStepPos,
                                             0, w.ixk_g, kEps, ib, q, sts[r]->max_ctx, K::rope_scaling(), stream);
                if (sts[r]->ix_i8 && sts[r]->ix_env) {
                    halo_qsa::k_halo_ix_sync_dev<<<1, 128, 0, stream>>>(
                        sts[r]->ix_pooled, sc.steps + (size_t) r * K::kStepCount + K::kStepNKv, nullptr,
                        static_cast<halo_qsa::HaloIxBlockI8*>(sts[r]->ix_i8),
                        static_cast<halo_qsa::HaloIxSuperEnvI8*>(sts[r]->ix_env));
                }
            }
        }

        // 5. Batched QSA block scores (chunks of 8 slots per launch) + single-launch top-k across all B slots
        for (int r0 = 0; r0 < B; r0 += 8) {
            const int nb = std::min(8, B - r0);
            K::QsaScoreRows sr{};
            sr.n = nb;
            for (int i = 0; i < nb; ++i) {
                sr.pooled[i] = sts[r0 + i]->ix_pooled;
                sr.dead[i] = sts[r0 + i]->ix_dead;
            }
            K::qsa_block_scores_rows(sr, sc.qi + (size_t) r0 * qw, sc.steps + (size_t) r0 * K::kStepCount,
                                     nb, sc.max_blocks, q, sc.sel_scores + (size_t) r0 * sc.max_blocks, stream);
        }
        K::qsa_block_topk(sc.sel_scores, sc.steps, B, sc.max_blocks, sc.cap, q, sc.sel_ids, stream, max_active);

        // 6. Batched QSA decode attention (chunks of 8 slots per launch; sc.attn_batch >= 32 >= 8)
        if (kv_fmt == kKvQ4) K::fwht256_inplace_cuda(sc.q, (int64_t) B * s.nh, stream);
        for (int r0 = 0; r0 < B; r0 += K::kAttnRowsMax) {
            const int nb = std::min(K::kAttnRowsMax, B - r0);
            K::QsaAttnPoolsRows rows{};
            rows.n = nb;
            for (int i = 0; i < nb; ++i) rows.p[i] = pools_of(*sts[r0 + i]);
            K::qsa_decode_attn_batch_rows(sc.q + (size_t) r0 * s.q_width(), rows, sc.sel_ids + (size_t) r0 * sc.cap,
                                          sc.steps + (size_t) r0 * K::kStepCount, sc.cap, q, sc.attn_scratch,
                                          sc.attn + (size_t) r0 * s.q_width(), nb, stream);
        }
        if (kv_fmt == kKvK8V4 || kv_fmt == kKvQ4) K::fwht256_inplace_cuda(sc.attn, (int64_t) B * s.nh, stream);

        // 7. Sigmoid output gate across all B slots in 1 launch
        K::native_qsa_gate_apply(sc.attn, q_proj, out, B * s.nh, s.hd, stream);
    } catch (const std::exception& e) {
        err = std::string("attn_decode_batch_slots: ") + e.what();
        return false;
    }
    return launch_ok(err, "attn_decode_batch_slots");
}

}  // namespace strata::q4lite
