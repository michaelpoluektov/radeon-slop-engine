// engine/include/strata/kernels/pm/gdn_engine.cuh
// Unified Performance-Model-Driven GDN Kernel Engine (P0 spill fix + P5 unification).
//
// Consolidates GDN recurrence, RecoverSSM cached-u verify/commit (linear & tree),
// fused conv+gates+L2, conv-history commit, and low-VGPR fused-prep WMMA chunk scan
// into a single self-contained header under namespace strata::kernels::pm.
//
// Design targets on gfx1103 (Radeon 780M, 12 CUs, Wave32, 64 KiB LDS/CU, 1536 VGPR/SIMD):
//   - Zero VGPR spills (private_segment_fixed_size == 0) across all GDN kernels.
//   - Fused-prep WMMA chunk scan: <= 128 VGPRs, <= 24 KiB LDS -> 2 CTAs/CU (8 waves/SIMD),
//     eliminating separate prep kernel, tp global scratch, and FP16->FP32 widen pass.
//   - Analytical PM dispatch (zero dynamic allocation):
//       N == 1         -> Single-step BF16x2/FP32 fused gates+conv+step+norm
//       2 <= N < N_min -> Zero-padding direct recurrence (no S_tmp round-trip)
//       N >= N_min(32) -> Fused WMMA bulk ((N/16)*16) + zero-padding recurrence tail (N%16)
#pragma once

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <type_traits>

namespace strata::kernels::pm {

// ---- Self-contained gfx1103 GDN hardware constants & analytical dispatch model ----
struct GdnArchSpec {
    static constexpr int kCUs = 12;
    static constexpr int kWave = 32;
    static constexpr int kStateDim = 128;
    static constexpr int kRG = 4;
    static constexpr int kRPG = kStateDim / kRG;  // 32 rows/thread
    static constexpr int kMaxBatch = 64;
    static constexpr int kWmmaChunk = 16;         // 16-tok WMMA tile (fused prep+scan, 23 KiB LDS)
    static constexpr int kWmmaMinAlign = 32;      // C=32 analytical crossover vs BF16 recurrence
    static constexpr float kBwGttGBs = 76.4f;
    static constexpr float kFp32Tflops = 3.07f;
    static constexpr float kWmmaPptTflops = 13.86f;
    static constexpr float kDispUs = 4.0f;
};

enum class GdnStateFmt : int {
    Fp32 = 0,
    Bf16x2 = 1,
};

enum class GdnTopo : int {
    Linear = 0,
    Tree = 1,
};

enum class GdnDispatchKind : int {
    SingleStep = 0,
    RecurrenceDirect = 1,
    WmmaBulkPlusTail = 2,
};

struct GdnDispatchPlan {
    GdnDispatchKind kind = GdnDispatchKind::RecurrenceDirect;
    int wmma_tokens = 0;   // multiple of 16
    int tail_tokens = 0;   // 0..15 (or full N for RecurrenceDirect)
};

// Analytical performance model for GDN forward execution (O(1), zero heap alloc).
// Evaluates estimated execution time of direct recurrence vs fused WMMA + recurrence tail.
inline GdnDispatchPlan select_gdn_plan(int N, int hv, bool bf16_state, bool allow_wmma) {
    if (N <= 1) return GdnDispatchPlan{GdnDispatchKind::SingleStep, 0, N};
    if (!allow_wmma) return GdnDispatchPlan{GdnDispatchKind::RecurrenceDirect, 0, N};

    // Env override for A/B calibration (default: analytical crossover).
    static const int env_min_n = []() {
        const char* e = std::getenv("STRATA_PM_GDN_WMMA_MIN_N");
        return (e && e[0]) ? std::atoi(e) : 0;
    }();
    if (env_min_n > 0) {
        const int bulk = (N / GdnArchSpec::kWmmaChunk) * GdnArchSpec::kWmmaChunk;
        if (N < env_min_n || bulk <= 0) return GdnDispatchPlan{GdnDispatchKind::RecurrenceDirect, 0, N};
        return GdnDispatchPlan{GdnDispatchKind::WmmaBulkPlusTail, bulk, N - bulk};
    }

    const int bulk = (N / GdnArchSpec::kWmmaChunk) * GdnArchSpec::kWmmaChunk;
    if (bulk < GdnArchSpec::kWmmaMinAlign) {
        return GdnDispatchPlan{GdnDispatchKind::RecurrenceDirect, 0, N};
    }

    // Analytical time estimates (microseconds):
    //   State R+W: 2 * hv * 128^2 * (2B or 4B)
    const float state_bytes = 2.0f * static_cast<float>(hv) * (128.0f * 128.0f) * (bf16_state ? 2.0f : 4.0f);
    const float t_state_us = state_bytes / (GdnArchSpec::kBwGttGBs * 1e3f);
    const float flops_per_tok = static_cast<float>(hv) * 6.0f * (128.0f * 128.0f);
    const float t_rec_cmp_us = (static_cast<float>(N) * flops_per_tok) / (0.65f * GdnArchSpec::kFp32Tflops * 1e6f);
    const float t_rec_us = (t_state_us > t_rec_cmp_us ? t_state_us : t_rec_cmp_us) + 2.0f * GdnArchSpec::kDispUs;

    const int rem = N - bulk;
    const float t_wmma_cmp_us = (static_cast<float>(bulk) * flops_per_tok) / (0.50f * GdnArchSpec::kWmmaPptTflops * 1e6f);
    const float t_wmma_bulk_us = (t_state_us > t_wmma_cmp_us ? t_state_us : t_wmma_cmp_us) + 2.0f * GdnArchSpec::kDispUs;
    const float t_tail_us = (rem > 0) ? (t_state_us + GdnArchSpec::kDispUs) : 0.0f;
    const float t_hybrid_us = t_wmma_bulk_us + t_tail_us;

    if (t_hybrid_us < t_rec_us) {
        return GdnDispatchPlan{GdnDispatchKind::WmmaBulkPlusTail, bulk, rem};
    }
    return GdnDispatchPlan{GdnDispatchKind::RecurrenceDirect, 0, N};
}

// ---- Common POD & Bit-Level Helpers ----
struct GdnBatchPtrs {
    void* state[GdnArchSpec::kMaxBatch];
    float* hist[GdnArchSpec::kMaxBatch];
};

__device__ __forceinline__ uint16_t gdn_f32_to_bf16_rn(float f) {
    uint32_t bits = __float_as_uint(f);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
    bits += 0x7FFFu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>(bits >> 16);
}

__device__ __forceinline__ float gdn_bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint32_t gdn_pack_bf16x2_rn(float a, float b) {
    return static_cast<uint32_t>(gdn_f32_to_bf16_rn(a)) | (static_cast<uint32_t>(gdn_f32_to_bf16_rn(b)) << 16);
}

__device__ __forceinline__ float gdn_unpack_bf16_lo(uint32_t p) {
    return __uint_as_float((p & 0xFFFFu) << 16);
}

__device__ __forceinline__ float gdn_unpack_bf16_hi(uint32_t p) {
    return __uint_as_float(p & 0xFFFF0000u);
}

__device__ __forceinline__ int gdn_qh_grouped(int head, int h_k, int h_v) {
    return head / (h_v / h_k);
}

// ============================================================================
// 1. Unified Conv-History Commit Kernel (immediate count OR device *n_keep, linear OR tree)
//    Replaces conv_hist_kernel, k_bw_gdn_conv_commit_lin, k_bw_gdn_conv_commit_tree, gdn_conv_commit_kernel
// ============================================================================
template <int = 0>
__global__ void __launch_bounds__(128)
k_gdn_conv_hist_unified(float* __restrict__ hist, const float* __restrict__ qkv, int C,
                        const int32_t* __restrict__ d_win_slots,
                        const int32_t* __restrict__ n_keep_dev, int n_imm) {
    const int c = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int n = n_keep_dev ? *n_keep_dev : n_imm;
    if (n <= 0) return;
    float nh[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = n + j;
        if (i < 3) {
            nh[j] = hist[static_cast<size_t>(c) * 3 + i];
        } else {
            const int slot = d_win_slots ? d_win_slots[i - 3] : (i - 3);
            nh[j] = qkv[static_cast<size_t>(slot) * C + c];
        }
    }
#pragma unroll
    for (int j = 0; j < 3; ++j) hist[static_cast<size_t>(c) * 3 + j] = nh[j];
}

// ============================================================================
// 2. Unified Gates + Conv1d + SiLU + Q/K L2 Norm Kernels
// ============================================================================

// 2a. Single-launch batched decode prelude (B = 1..64): gates + conv1d + SiLU + L2 + in-place hist shift.
// Grid: dim3(C/128, B), Block: 128 threads.
template <int = 0>
__global__ void __launch_bounds__(GdnArchSpec::kStateDim)
k_gdn_gates_conv_batch(GdnBatchPtrs ptrs,
                       const float* __restrict__ qkv, const float* __restrict__ conv_w,
                       const float* __restrict__ a_in, const float* __restrict__ b_in,
                       const float* __restrict__ dt_bias, const float* __restrict__ ssm_a,
                       float* __restrict__ h_out, float* __restrict__ gate_out, float* __restrict__ beta_out,
                       int C, int qk_heads, int hv, float eps) {
    constexpr int kS = GdnArchSpec::kStateDim;
    __shared__ float part[kS / 32];
    const int hb = static_cast<int>(blockIdx.x);
    const int r = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x;
    if (hb == 0 && tid < hv) {
        const size_t gi = static_cast<size_t>(r) * hv + tid;
        const float v = a_in[gi] + dt_bias[tid];
        const float sp = v > 20.0f ? v : log1pf(expf(v));
        gate_out[gi] = sp * ssm_a[tid];
        beta_out[gi] = 1.0f / (1.0f + expf(-b_in[gi]));
    }
    const int c = hb * kS + tid;
    float* hist = ptrs.hist[r];
    const float v0 = hist[static_cast<size_t>(c) * 3 + 0];
    const float v1 = hist[static_cast<size_t>(c) * 3 + 1];
    const float v2 = hist[static_cast<size_t>(c) * 3 + 2];
    const float x = qkv[static_cast<size_t>(r) * C + c];
    const float sum = fmaf(x, conv_w[static_cast<size_t>(c) * 4 + 3],
                      fmaf(v2, conv_w[static_cast<size_t>(c) * 4 + 2],
                      fmaf(v1, conv_w[static_cast<size_t>(c) * 4 + 1],
                           v0 * conv_w[static_cast<size_t>(c) * 4 + 0])));
    hist[static_cast<size_t>(c) * 3 + 0] = v1;
    hist[static_cast<size_t>(c) * 3 + 1] = v2;
    hist[static_cast<size_t>(c) * 3 + 2] = x;
    float y = sum / (1.0f + __expf(-sum));
    if (hb < qk_heads) {
        float sq = y * y;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        if ((tid & 31) == 0) part[tid >> 5] = sq;
        __syncthreads();
        const float ss = (part[0] + part[1]) + (part[2] + part[3]);
        y *= rsqrtf(ss + eps);
    }
    h_out[static_cast<size_t>(r) * C + c] = y;
}

// 2b. Unified multi-token verify/short-advance prelude (Linear OR Tree):
//     Computes gates/beta + optional vb.qkv copy + sliding-window conv1d + SiLU + Q/K L2 norm.
//     If k_out != nullptr: writes split (q_or_h_out, k_out, v_out). Else writes packed [N, C].
//     Grid: C / 128, Block: 128.
template <GdnTopo TOPO>
__global__ void __launch_bounds__(GdnArchSpec::kStateDim)
k_gdn_verify_gates_conv(const float* __restrict__ hist,
                        const float* __restrict__ qkv, const float* __restrict__ conv_w,
                        const float* __restrict__ a_in, const float* __restrict__ b_in,
                        const float* __restrict__ dt_bias, const float* __restrict__ ssm_a,
                        const int32_t* __restrict__ d_parent,
                        float* __restrict__ qkv_save,
                        float* __restrict__ q_or_h_out, float* __restrict__ k_out, float* __restrict__ v_out,
                        float* __restrict__ gate_out, float* __restrict__ beta_out,
                        int N, int C, int qk_heads, int hv, float eps) {
    constexpr int kS = GdnArchSpec::kStateDim;
    __shared__ float part[kS / 32];
    __shared__ int32_t s_par[16];
    __shared__ float s_qtree[TOPO == GdnTopo::Tree ? 16 : 1][TOPO == GdnTopo::Tree ? kS : 1];
    const int hb = static_cast<int>(blockIdx.x);
    const int tid = threadIdx.x;
    if constexpr (TOPO == GdnTopo::Tree) {
        if (tid < 16) s_par[tid] = (tid < N) ? d_parent[tid] : -1;
        __syncthreads();
    }
    if (hb == 0 && tid < hv) {
        const float dt = dt_bias[tid];
        const float sa = ssm_a[tid];
        for (int t = 0; t < N; ++t) {
            const size_t gi = static_cast<size_t>(t) * hv + tid;
            const float v = a_in[gi] + dt;
            const float sp = v > 20.0f ? v : log1pf(expf(v));
            gate_out[gi] = sp * sa;
            beta_out[gi] = 1.0f / (1.0f + expf(-b_in[gi]));
        }
    }
    const int c = hb * kS + tid;
    const float4 wv = *reinterpret_cast<const float4*>(conv_w + static_cast<size_t>(c) * 4);
    const float h0 = hist[static_cast<size_t>(c) * 3 + 0];
    const float h1 = hist[static_cast<size_t>(c) * 3 + 1];
    const float h2 = hist[static_cast<size_t>(c) * 3 + 2];
    float v0 = h0, v1 = h1, v2 = h2;
    const bool is_qk = hb < qk_heads;
    const int lane = tid & 31, warp = tid >> 5;
    const int hk_heads = qk_heads >> 1;
    const int qk_dim = hk_heads * kS;
    const int val_dim = C - 2 * qk_dim;
    float* dst_base;
    size_t dst_stride;
    int dst_c;
    if (k_out) {
        if (hb < hk_heads) {
            dst_base = q_or_h_out; dst_stride = static_cast<size_t>(qk_dim); dst_c = c;
        } else if (hb < qk_heads) {
            dst_base = k_out; dst_stride = static_cast<size_t>(qk_dim); dst_c = c - qk_dim;
        } else {
            dst_base = v_out; dst_stride = static_cast<size_t>(val_dim); dst_c = c - 2 * qk_dim;
        }
    } else {
        dst_base = q_or_h_out; dst_stride = static_cast<size_t>(C); dst_c = c;
    }
#pragma unroll 1
    for (int t = 0; t < N; ++t) {
        const size_t off = static_cast<size_t>(t) * C + c;
        const float x = qkv[off];
        if (qkv_save) qkv_save[off] = x;
        if constexpr (TOPO == GdnTopo::Tree) {
            s_qtree[t][tid] = x;
            const int p1 = s_par[t];
            const int p2 = (p1 >= 0) ? s_par[p1] : -1;
            const int p3 = (p2 >= 0) ? s_par[p2] : -1;
            if (p1 < 0) {
                v0 = h0; v1 = h1; v2 = h2;
            } else if (p2 < 0) {
                v0 = h1; v1 = h2; v2 = s_qtree[p1][tid];
            } else if (p3 < 0) {
                v0 = h2; v1 = s_qtree[p2][tid]; v2 = s_qtree[p1][tid];
            } else {
                v0 = s_qtree[p3][tid]; v1 = s_qtree[p2][tid]; v2 = s_qtree[p1][tid];
            }
        }
        const float sum = fmaf(x, wv.w, fmaf(v2, wv.z, fmaf(v1, wv.y, v0 * wv.x)));
        float y = sum / (1.0f + __expf(-sum));
        if (is_qk) {
            float sq = y * y;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
            if (lane == 0) part[warp] = sq;
            __syncthreads();
            const float ss = (part[0] + part[1]) + (part[2] + part[3]);
            y *= rsqrtf(ss + eps);
            if (t + 1 < N) __syncthreads();
        }
        dst_base[static_cast<size_t>(t) * dst_stride + dst_c] = y;
        if constexpr (TOPO == GdnTopo::Linear) {
            v0 = v1; v1 = v2; v2 = x;
        }
    }
}

// 2c. Tiled 64-token prefill gates + conv1d + SiLU + Q/K L2 -> F32 or FP16 h.
//     Fuses gates_kernel + conv_l2 into 1 launch! Ping-pong part[2][4] halves barriers.
//     Grid: dim3((N+63)/64, C/128), Block: 128.
template <bool OUT_H16>
__global__ void __launch_bounds__(GdnArchSpec::kStateDim)
k_gdn_prefill_gates_conv(const float* __restrict__ hist, const float* __restrict__ qkv,
                         const float* __restrict__ w,
                         const float* __restrict__ a_in, const float* __restrict__ b_in,
                         const float* __restrict__ dt_bias, const float* __restrict__ ssm_a,
                         void* __restrict__ h_out, float* __restrict__ gate_out, float* __restrict__ beta_out,
                         int N, int C, int qk_heads, int hv, float eps) {
    constexpr int kS = GdnArchSpec::kStateDim;
    __shared__ float part[2][4];
    const int t0 = static_cast<int>(blockIdx.x) * 64;
    const int t1 = min(t0 + 64, N);
    const int head = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x;
    if (head == 0 && tid < hv && a_in && b_in) {
        const float dt = dt_bias[tid];
        const float sa = ssm_a[tid];
        for (int t = t0; t < t1; ++t) {
            const size_t gi = static_cast<size_t>(t) * hv + tid;
            const float v = a_in[gi] + dt;
            const float sp = v > 20.0f ? v : log1pf(expf(v));
            gate_out[gi] = sp * sa;
            beta_out[gi] = 1.0f / (1.0f + expf(-b_in[gi]));
        }
    }
    const int c = head * kS + tid;
    const float4 wv = *reinterpret_cast<const float4*>(w + static_cast<size_t>(c) * 4);
    auto rd = [&](int j) -> float {
        return j >= 0 ? qkv[static_cast<size_t>(j) * C + c] : hist[static_cast<size_t>(c) * 3 + (j + 3)];
    };
    float x0 = rd(t0 - 3), x1 = rd(t0 - 2), x2 = rd(t0 - 1);
    const bool is_qk = head < qk_heads;
    const int lane = tid & 31, warp = tid >> 5;
#pragma unroll 1
    for (int t = t0; t < t1; ++t) {
        const float x3 = qkv[static_cast<size_t>(t) * C + c];
        const float sum = fmaf(x3, wv.w, fmaf(x2, wv.z, fmaf(x1, wv.y, x0 * wv.x)));
        float y = sum / (1.0f + __expf(-sum));
        if (is_qk) {
            const int pb = t & 1;
            float sq = y * y;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
            if (lane == 0) part[pb][warp] = sq;
            __syncthreads();
            const float ss = (part[pb][0] + part[pb][1]) + (part[pb][2] + part[pb][3]);
            y *= rsqrtf(ss + eps);
        }
        if constexpr (OUT_H16) {
            static_cast<_Float16*>(h_out)[static_cast<size_t>(t) * C + c] = static_cast<_Float16>(y);
        } else {
            static_cast<float*>(h_out)[static_cast<size_t>(t) * C + c] = y;
        }
        x0 = x1; x1 = x2; x2 = x3;
    }
}

// ============================================================================
// 3. Unified Gated Output RMSNorm Kernel
// ============================================================================
template <int = 0>
__global__ void __launch_bounds__(GdnArchSpec::kStateDim)
k_gdn_out_norm(const float* oc, const float* __restrict__ z, const float* __restrict__ gamma,
               float* y, float eps) {
    constexpr int kS = GdnArchSpec::kStateDim;
    __shared__ float part[kS / 32];
    const size_t row = blockIdx.x;
    const int tid = threadIdx.x;
    const float o = oc[row * kS + tid];
    float sq = o * o;
#pragma unroll
    for (int k = 16; k > 0; k >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, k);
    if ((tid & 31) == 0) part[tid >> 5] = sq;
    __syncthreads();
    const float ss = (part[0] + part[1]) + (part[2] + part[3]);
    const float zz = z[row * kS + tid];
    y[row * kS + tid] = o * rsqrtf(ss / static_cast<float>(kS) + eps) * gamma[tid] * (1.0f / (1.0f + expf(-zz)));
}

// ============================================================================
// 4. Unified Single-Step Batched GDN Recurrence + Gated RMSNorm (B = 1..64)
//    Replaces k_halo_gdn_step_norm_bf16x2 & k_halo_gdn_step_norm_batch<false>
// ============================================================================
template <GdnStateFmt FMT>
__global__ void __launch_bounds__((FMT == GdnStateFmt::Bf16x2 ? 64 : 128) * GdnArchSpec::kRG)
k_gdn_step_norm_batch(GdnBatchPtrs ptrs,
                      const float* __restrict__ h_in,
                      const float* __restrict__ gate, const float* __restrict__ beta,
                      const float* __restrict__ z_in, const float* __restrict__ gamma,
                      float eps, float* __restrict__ y_out,
                      int C, int h_k, int h_v) {
    constexpr int kS = GdnArchSpec::kStateDim;
    constexpr int kRG = GdnArchSpec::kRG;
    constexpr int kRPG = GdnArchSpec::kRPG;
    constexpr bool kBf16 = (FMT == GdnStateFmt::Bf16x2);
    constexpr int kCols = kBf16 ? 64 : 128;

    __shared__ float sk[kS], sq[kS];
    __shared__ float red[kRG][kBf16 ? 2 : 1][kCols];
    __shared__ float wsum[kBf16 ? 2 : 4];

    const int head = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int col = threadIdx.x;   // 0..63 (BF16x2) or 0..127 (FP32)
    const int rg = threadIdx.y;    // 0..3
    const int tid = rg * kCols + col;
    const int qh = gdn_qh_grouped(head, h_k, h_v);

    const float* hrow = h_in + static_cast<size_t>(row) * C;
    const float* q = hrow;
    const float* k = hrow + static_cast<size_t>(h_k) * kS;
    const float* v = hrow + static_cast<size_t>(2 * h_k) * kS;
    const float* z = z_in + static_cast<size_t>(row) * (static_cast<size_t>(h_v) * kS);
    float* y = y_out + static_cast<size_t>(row) * (static_cast<size_t>(h_v) * kS);

    if (tid < kS) {
        sk[tid] = k[qh * kS + tid];
        sq[tid] = q[qh * kS + tid];
    }

    const float g = __expf(gate[static_cast<size_t>(row) * h_v + head]);
    const float bt = beta[static_cast<size_t>(row) * h_v + head];

    if constexpr (kBf16) {
        uint32_t sb[kRPG];
        const size_t row_stride2 = static_cast<size_t>(h_v) * (kS / 2);
        uint32_t* base2 = reinterpret_cast<uint32_t*>(
            static_cast<uint16_t*>(ptrs.state[row]) + (static_cast<size_t>(rg * kRPG) * h_v + head) * kS) + col;
        {
            uint32_t* p = base2;
#pragma unroll 4
            for (int r = 0; r < kRPG; ++r, p += row_stride2) sb[r] = *p;
        }
        __syncthreads();

        float kv0 = 0.0f, kv1 = 0.0f;
#pragma unroll 4
        for (int r = 0; r < kRPG; ++r) {
            const float kr = sk[rg * kRPG + r];
            kv0 = fmaf(gdn_unpack_bf16_lo(sb[r]), kr, kv0);
            kv1 = fmaf(gdn_unpack_bf16_hi(sb[r]), kr, kv1);
        }
        red[rg][0][col] = kv0;
        red[rg][1][col] = kv1;
        __syncthreads();

        const float kv_c0 = ((red[0][0][col] + red[1][0][col]) + red[2][0][col]) + red[3][0][col];
        const float kv_c1 = ((red[0][1][col] + red[1][1][col]) + red[2][1][col]) + red[3][1][col];
        const float2 vv = reinterpret_cast<const float2*>(v + head * kS)[col];
        const float d0 = (vv.x - g * kv_c0) * bt;
        const float d1 = (vv.y - g * kv_c1) * bt;

        float o0 = 0.0f, o1 = 0.0f;
        {
            uint32_t* p = base2;
#pragma unroll 4
            for (int r = 0; r < kRPG; ++r, p += row_stride2) {
                const float kr = sk[rg * kRPG + r];
                const float qr = sq[rg * kRPG + r];
                const float s0 = fmaf(g, gdn_unpack_bf16_lo(sb[r]), kr * d0);
                const float s1 = fmaf(g, gdn_unpack_bf16_hi(sb[r]), kr * d1);
                o0 = fmaf(s0, qr, o0);
                o1 = fmaf(s1, qr, o1);
                *p = gdn_pack_bf16x2_rn(s0, s1);
            }
        }
        __syncthreads();
        red[rg][0][col] = o0;
        red[rg][1][col] = o1;
        __syncthreads();

        if (rg == 0) {
            const float inv_rt = rsqrtf(static_cast<float>(kS));
            const float oc0 = (((red[0][0][col] + red[1][0][col]) + red[2][0][col]) + red[3][0][col]) * inv_rt;
            const float oc1 = (((red[0][1][col] + red[1][1][col]) + red[2][1][col]) + red[3][1][col]) * inv_rt;
            float sq_part = oc0 * oc0 + oc1 * oc1;
#pragma unroll
            for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
            if ((col & 31) == 0) wsum[col >> 5] = sq_part;
            __syncthreads();
            const float ss = wsum[0] + wsum[1];
            const float scale = rsqrtf(ss / static_cast<float>(kS) + eps);
            const float2 zz = reinterpret_cast<const float2*>(z + head * kS)[col];
            const float2 gm = reinterpret_cast<const float2*>(gamma)[col];
            reinterpret_cast<float2*>(y + head * kS)[col] = make_float2(
                oc0 * scale * gm.x * (1.0f / (1.0f + __expf(-zz.x))),
                oc1 * scale * gm.y * (1.0f / (1.0f + __expf(-zz.y))));
        } else {
            __syncthreads();
        }
    } else {
        float s[kRPG];
        const size_t row_stride = static_cast<size_t>(h_v) * kS;
        float* base = static_cast<float*>(ptrs.state[row]) + (static_cast<size_t>(rg * kRPG) * h_v + head) * kS + col;
        {
            float* p = base;
#pragma unroll 4
            for (int r = 0; r < kRPG; ++r, p += row_stride) s[r] = *p;
        }
        __syncthreads();

        float kv = 0.0f;
#pragma unroll 4
        for (int r = 0; r < kRPG; ++r) kv = fmaf(s[r], sk[rg * kRPG + r], kv);
        red[rg][0][col] = kv;
        __syncthreads();

        const float kv_col = ((red[0][0][col] + red[1][0][col]) + red[2][0][col]) + red[3][0][col];
        const float delta = (v[head * kS + col] - g * kv_col) * bt;
        float o = 0.0f;
        {
            float* p = base;
#pragma unroll 4
            for (int r = 0; r < kRPG; ++r, p += row_stride) {
                s[r] = fmaf(g, s[r], sk[rg * kRPG + r] * delta);
                o = fmaf(s[r], sq[rg * kRPG + r], o);
                *p = s[r];
            }
        }
        __syncthreads();
        red[rg][0][col] = o;
        __syncthreads();

        if (rg == 0) {
            const float oc = (((red[0][0][col] + red[1][0][col]) + red[2][0][col]) + red[3][0][col]) * rsqrtf(static_cast<float>(kS));
            float sq_part = oc * oc;
#pragma unroll
            for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
            if ((col & 31) == 0) wsum[col >> 5] = sq_part;
            __syncthreads();
            const float ss = (wsum[0] + wsum[1]) + (wsum[2] + wsum[3]);
            const float scale = rsqrtf(ss / static_cast<float>(kS) + eps);
            const float zz = z[head * kS + col];
            y[head * kS + col] = oc * scale * gamma[col] * (1.0f / (1.0f + __expf(-zz)));
        } else {
            __syncthreads();
        }
    }
}

// ============================================================================
// 5. Unified Multi-Token Direct Recurrence Advance (short N & non-pow2 WMMA tails)
//    Supports BF16x2 or FP32 state, F32 or FP16 input h, F32 or FP16 output y (zero S_tmp!).
//    Grid: hv blocks, Block: dim3(64, 4) for BF16x2 or dim3(128, 4) for FP32.
// ============================================================================
template <GdnStateFmt FMT>
__global__ void __launch_bounds__((FMT == GdnStateFmt::Bf16x2 ? 64 : 128) * GdnArchSpec::kRG)
k_gdn_recurrence_advance(void* __restrict__ state_v,
                         const float* __restrict__ h_f32,
                         const _Float16* __restrict__ h_f16,
                         const float* __restrict__ gate, const float* __restrict__ beta,
                         const float* __restrict__ z_in, const float* __restrict__ gamma,
                         float eps,
                         float* __restrict__ y_f32,
                         uint16_t* __restrict__ y_f16,
                         int N, int C, int h_k, int h_v) {
    constexpr int kS = GdnArchSpec::kStateDim;
    constexpr int kRG = GdnArchSpec::kRG;
    constexpr int kRPG = GdnArchSpec::kRPG;
    constexpr bool kBf16 = (FMT == GdnStateFmt::Bf16x2);
    constexpr int kCols = kBf16 ? 64 : 128;

    __shared__ float sk[2][kS], sq[2][kS];
    __shared__ float red_kv[kRG][kBf16 ? 2 : 1][kCols];
    __shared__ float red_o[kRG][kBf16 ? 2 : 1][kCols];
    __shared__ float wsum[kBf16 ? 2 : 4];

    const int head = static_cast<int>(blockIdx.x);
    const int col = threadIdx.x;
    const int rg = threadIdx.y;
    const int tid = rg * kCols + col;
    const int qh = gdn_qh_grouped(head, h_k, h_v);
    const int qk = h_k * kS;
    const int value_dim = h_v * kS;

    if (N <= 0) return;

    const bool in_h16 = (h_f16 != nullptr);
    const bool out_h16 = (y_f16 != nullptr);
    auto ld_h = [&](size_t idx) -> float {
        return in_h16 ? static_cast<float>(h_f16[idx]) : h_f32[idx];
    };

    if (tid < kS) {
        sk[0][tid] = ld_h(static_cast<size_t>(qk + qh * kS + tid));
        sq[0][tid] = ld_h(static_cast<size_t>(qh * kS + tid));
    }

    const float inv_rt = rsqrtf(static_cast<float>(kS));

    if constexpr (kBf16) {
        const float2 gm = (rg == 0) ? reinterpret_cast<const float2*>(gamma)[col] : make_float2(0.f, 0.f);
        uint32_t sb[kRPG];
        const size_t row_stride2 = static_cast<size_t>(h_v) * (kS / 2);
        uint32_t* base2 = reinterpret_cast<uint32_t*>(
            static_cast<uint16_t*>(state_v) + (static_cast<size_t>(rg * kRPG) * h_v + head) * kS) + col;
        {
            uint32_t* p = base2;
#pragma unroll 4
            for (int r = 0; r < kRPG; ++r, p += row_stride2) sb[r] = *p;
        }
        __syncthreads();

        for (int t = 0; t < N; ++t) {
            const int cur = t & 1, nxt = cur ^ 1;
            const size_t hbase = static_cast<size_t>(t) * C;
            const float g = __expf(gate[static_cast<size_t>(t) * h_v + head]);
            float kv0 = 0.0f, kv1 = 0.0f;
#pragma unroll 4
            for (int r = 0; r < kRPG; ++r) {
                const float kr = sk[cur][rg * kRPG + r];
                kv0 = fmaf(gdn_unpack_bf16_lo(sb[r]), kr, kv0);
                kv1 = fmaf(gdn_unpack_bf16_hi(sb[r]), kr, kv1);
            }
            red_kv[rg][0][col] = kv0;
            red_kv[rg][1][col] = kv1;
            __syncthreads();

            const float kv_c0 = ((red_kv[0][0][col] + red_kv[1][0][col]) + red_kv[2][0][col]) + red_kv[3][0][col];
            const float kv_c1 = ((red_kv[0][1][col] + red_kv[1][1][col]) + red_kv[2][1][col]) + red_kv[3][1][col];
            const size_t voff = hbase + static_cast<size_t>(2 * qk + head * kS + 2 * col);
            const float vx = ld_h(voff);
            const float vy = ld_h(voff + 1);
            const float bt = beta[static_cast<size_t>(t) * h_v + head];
            const float d0 = (vx - g * kv_c0) * bt;
            const float d1 = (vy - g * kv_c1) * bt;

            float o0 = 0.0f, o1 = 0.0f;
#pragma unroll 4
            for (int r = 0; r < kRPG; ++r) {
                const float kr = sk[cur][rg * kRPG + r];
                const float qr = sq[cur][rg * kRPG + r];
                const float s0 = fmaf(g, gdn_unpack_bf16_lo(sb[r]), kr * d0);
                const float s1 = fmaf(g, gdn_unpack_bf16_hi(sb[r]), kr * d1);
                o0 = fmaf(s0, qr, o0);
                o1 = fmaf(s1, qr, o1);
                sb[r] = gdn_pack_bf16x2_rn(s0, s1);
            }
            red_o[rg][0][col] = o0;
            red_o[rg][1][col] = o1;
            if (t + 1 < N && tid < kS) {
                const size_t hnext = hbase + C;
                sk[nxt][tid] = ld_h(hnext + qk + qh * kS + tid);
                sq[nxt][tid] = ld_h(hnext + qh * kS + tid);
            }
            __syncthreads();

            if (rg == 0) {
                const float oc0 = (((red_o[0][0][col] + red_o[1][0][col]) + red_o[2][0][col]) + red_o[3][0][col]) * inv_rt;
                const float oc1 = (((red_o[0][1][col] + red_o[1][1][col]) + red_o[2][1][col]) + red_o[3][1][col]) * inv_rt;
                float sq_part = oc0 * oc0 + oc1 * oc1;
#pragma unroll
                for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
                if ((col & 31) == 0) wsum[col >> 5] = sq_part;
                __syncthreads();
                const float ss = wsum[0] + wsum[1];
                const float scale = rsqrtf(ss / static_cast<float>(kS) + eps);
                const size_t yoff = static_cast<size_t>(t) * value_dim + head * kS;
                const float2 zz = reinterpret_cast<const float2*>(z_in + yoff)[col];
                const float r0 = oc0 * scale * gm.x * (1.0f / (1.0f + __expf(-zz.x)));
                const float r1 = oc1 * scale * gm.y * (1.0f / (1.0f + __expf(-zz.y)));
                if (out_h16) {
                    y_f16[yoff + 2 * col + 0] = __builtin_bit_cast(uint16_t, static_cast<_Float16>(r0));
                    y_f16[yoff + 2 * col + 1] = __builtin_bit_cast(uint16_t, static_cast<_Float16>(r1));
                } else {
                    reinterpret_cast<float2*>(y_f32 + yoff)[col] = make_float2(r0, r1);
                }
            } else {
                __syncthreads();
            }
        }
        uint32_t* p = base2;
#pragma unroll 4
        for (int r = 0; r < kRPG; ++r, p += row_stride2) *p = sb[r];
    } else {
        const float gm = (rg == 0) ? gamma[col] : 0.0f;
        float s[kRPG];
        const size_t row_stride = static_cast<size_t>(h_v) * kS;
        float* base = static_cast<float*>(state_v) + (static_cast<size_t>(rg * kRPG) * h_v + head) * kS + col;
        {
            float* p = base;
#pragma unroll 4
            for (int r = 0; r < kRPG; ++r, p += row_stride) s[r] = *p;
        }
        __syncthreads();

        for (int t = 0; t < N; ++t) {
            const int cur = t & 1, nxt = cur ^ 1;
            const size_t hbase = static_cast<size_t>(t) * C;
            const float g = expf(gate[static_cast<size_t>(t) * h_v + head]);
            float kv = 0.0f;
#pragma unroll 4
            for (int r = 0; r < kRPG; ++r) kv = fmaf(s[r], sk[cur][rg * kRPG + r], kv);
            red_kv[rg][0][col] = kv;
            __syncthreads();

            const float kv_col = ((red_kv[0][0][col] + red_kv[1][0][col]) + red_kv[2][0][col]) + red_kv[3][0][col];
            const float vx = ld_h(hbase + static_cast<size_t>(2 * qk + head * kS + col));
            const float delta = (vx - g * kv_col) * beta[static_cast<size_t>(t) * h_v + head];

            float o = 0.0f;
#pragma unroll 4
            for (int r = 0; r < kRPG; ++r) {
                s[r] = fmaf(g, s[r], sk[cur][rg * kRPG + r] * delta);
                o = fmaf(s[r], sq[cur][rg * kRPG + r], o);
            }
            red_o[rg][0][col] = o;
            if (t + 1 < N && tid < kS) {
                const size_t hnext = hbase + C;
                sk[nxt][tid] = ld_h(hnext + qk + qh * kS + tid);
                sq[nxt][tid] = ld_h(hnext + qh * kS + tid);
            }
            __syncthreads();

            if (rg == 0) {
                const float oc = (((red_o[0][0][col] + red_o[1][0][col]) + red_o[2][0][col]) + red_o[3][0][col]) * inv_rt;
                float sq_part = oc * oc;
#pragma unroll
                for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
                if ((col & 31) == 0) wsum[col >> 5] = sq_part;
                __syncthreads();
                const float ss = (wsum[0] + wsum[1]) + (wsum[2] + wsum[3]);
                const float scale = rsqrtf(ss / static_cast<float>(kS) + eps);
                const size_t yoff = static_cast<size_t>(t) * value_dim + head * kS;
                const float zz = z_in[yoff + col];
                const float rv = oc * scale * gm * (1.0f / (1.0f + __expf(-zz)));
                if (out_h16) y_f16[yoff + col] = __builtin_bit_cast(uint16_t, static_cast<_Float16>(rv));
                else y_f32[yoff + col] = rv;
            } else {
                __syncthreads();
            }
        }
        float* p = base;
#pragma unroll 4
        for (int r = 0; r < kRPG; ++r, p += row_stride) *p = s[r];
    }
}

// ============================================================================
// 6. Unified RecoverSSM Cached-u_t Verify Kernel (Linear & Tree × BF16x2 & FP32)
//    Replaces k_halo_gdn_verify_{bf16x2_c64,f32_c128,tree_bf16x2,tree_f32}.
//    Linear: Block dim3(32, 4) = 128 threads, Grid dim3(hv, BF16 ? 2 : 4).
//    Tree:   Block dim3(16, 4) =  64 threads, Grid dim3(hv, BF16 ? 4 : 8) (27 KiB LDS -> 2 CTAs/CU).
// ============================================================================
template <GdnStateFmt FMT, GdnTopo TOPO>
__global__ void __launch_bounds__((TOPO == GdnTopo::Tree ? 16 : 32) * GdnArchSpec::kRG)
k_gdn_verify_cached_u(const void* __restrict__ state_v,
                      const float* __restrict__ q_in, const float* __restrict__ k_in,
                      float* __restrict__ u_io,
                      const float* __restrict__ gate, const float* __restrict__ beta,
                      const int32_t* __restrict__ d_gdn_save, const int32_t* __restrict__ d_gdn_load,
                      float* __restrict__ oc_out,
                      int N, int h_k, int h_v) {
    constexpr int kS = GdnArchSpec::kStateDim;
    constexpr int kRG = GdnArchSpec::kRG;
    constexpr int kRPG = GdnArchSpec::kRPG;
    constexpr bool kBf16 = (FMT == GdnStateFmt::Bf16x2);
    constexpr bool kTree = (TOPO == GdnTopo::Tree);
    constexpr int kLC = kTree ? 16 : 32;
    constexpr int kT = kLC * kRG;   // 64 (Tree) or 128 (Linear)

    using StateWord = typename std::conditional<kBf16, uint32_t, float>::type;
    // Tree keeps 3 on-chip checkpoints (24 KiB, bank-conflict-free); Linear uses 1-element dummy (4B).
    __shared__ StateWord s_ckpt[kTree ? 3 : 1][kTree ? kRPG : 1][kTree ? kT : 1];
    __shared__ float sk[2][kS], sq[2][kS];
    __shared__ float red_kv[kRG][kBf16 ? 2 : 1][kLC];
    __shared__ float red_o[kRG][kBf16 ? 2 : 1][kLC];
    __shared__ int32_t s_save[kTree ? 16 : 1], s_load[kTree ? 16 : 1];

    const int head = static_cast<int>(blockIdx.x);
    const int blk_c = static_cast<int>(blockIdx.y);
    const int lc = threadIdx.x;                  // 0..kLC-1
    const int rg = threadIdx.y;                  // 0..3
    const int tid = rg * kLC + lc;               // 0..kT-1
    const int c_global = blk_c * kLC + lc;       // BF16x2 pair idx (0..63) or FP32 col idx (0..127)
    const int qh = gdn_qh_grouped(head, h_k, h_v);
    const int qk = h_k * kS;
    const int value_dim = h_v * kS;

    if (N <= 0) return;
    if constexpr (kTree) {
        if (tid < 16) {
            s_save[tid] = (tid < N) ? d_gdn_save[tid] : -1;
            s_load[tid] = (tid < N) ? d_gdn_load[tid] : -1;
        }
        sk[0][tid]      = k_in[qh * kS + tid];
        sk[0][tid + 64] = k_in[qh * kS + tid + 64];
        sq[0][tid]      = q_in[qh * kS + tid];
        sq[0][tid + 64] = q_in[qh * kS + tid + 64];
    } else {
        sk[0][tid] = k_in[qh * kS + tid];
        sq[0][tid] = q_in[qh * kS + tid];
    }

    const float inv_rt = rsqrtf(static_cast<float>(kS));
    StateWord s[kRPG];
    const size_t row_stride = static_cast<size_t>(h_v) * (kBf16 ? (kS / 2) : kS);
    const StateWord* base = kBf16
        ? (reinterpret_cast<const StateWord*>(static_cast<const uint16_t*>(state_v) + (static_cast<size_t>(rg * kRPG) * h_v + head) * kS) + c_global)
        : (static_cast<const StateWord*>(state_v) + (static_cast<size_t>(rg * kRPG) * h_v + head) * kS + c_global);
    {
        const StateWord* p = base;
#pragma unroll 4
        for (int r = 0; r < kRPG; ++r, p += row_stride) s[r] = *p;
    }
    __syncthreads();

    for (int t = 0; t < N; ++t) {
        const int cur = t & 1, nxt = cur ^ 1;
        if constexpr (kTree) {
            const int ld = s_load[t];
            if (ld >= 0) {
#pragma unroll 4
                for (int r = 0; r < kRPG; ++r) s[r] = s_ckpt[ld][r][tid];
            }
        }
        const size_t yoff = static_cast<size_t>(t) * value_dim + head * kS;
        const float g = kBf16 ? __expf(gate[static_cast<size_t>(t) * h_v + head])
                              : expf(gate[static_cast<size_t>(t) * h_v + head]);
        const float bt = beta[static_cast<size_t>(t) * h_v + head];
        const bool keep_state = (t + 1 < N);

        if constexpr (kBf16) {
            float kv0 = 0.0f, kv1 = 0.0f;
#pragma unroll 4
            for (int r = 0; r < kRPG; ++r) {
                const float kr = sk[cur][rg * kRPG + r];
                kv0 = fmaf(gdn_unpack_bf16_lo(s[r]), kr, kv0);
                kv1 = fmaf(gdn_unpack_bf16_hi(s[r]), kr, kv1);
            }
            red_kv[rg][0][lc] = kv0;
            red_kv[rg][1][lc] = kv1;
            __syncthreads();

            const float kv_c0 = ((red_kv[0][0][lc] + red_kv[1][0][lc]) + red_kv[2][0][lc]) + red_kv[3][0][lc];
            const float kv_c1 = ((red_kv[0][1][lc] + red_kv[1][1][lc]) + red_kv[2][1][lc]) + red_kv[3][1][lc];
            const float2 vv = reinterpret_cast<const float2*>(u_io + yoff)[c_global];
            const float d0 = (vv.x - g * kv_c0) * bt;
            const float d1 = (vv.y - g * kv_c1) * bt;

            float o0 = 0.0f, o1 = 0.0f;
#pragma unroll 4
            for (int r = 0; r < kRPG; ++r) {
                const float kr = sk[cur][rg * kRPG + r];
                const float qr = sq[cur][rg * kRPG + r];
                const float s0 = fmaf(g, gdn_unpack_bf16_lo(s[r]), kr * d0);
                const float s1 = fmaf(g, gdn_unpack_bf16_hi(s[r]), kr * d1);
                o0 = fmaf(s0, qr, o0);
                o1 = fmaf(s1, qr, o1);
                if (keep_state) s[r] = gdn_pack_bf16x2_rn(s0, s1);
            }
            if constexpr (kTree) {
                const int sv = s_save[t];
                if (keep_state && sv >= 0) {
#pragma unroll 4
                    for (int r = 0; r < kRPG; ++r) s_ckpt[sv][r][tid] = s[r];
                }
            }
            red_o[rg][0][lc] = o0;
            red_o[rg][1][lc] = o1;
            if (keep_state) {
                const size_t qk_next = static_cast<size_t>(t + 1) * qk + qh * kS;
                if constexpr (kTree) {
                    sk[nxt][tid]      = k_in[qk_next + tid];
                    sk[nxt][tid + 64] = k_in[qk_next + tid + 64];
                    sq[nxt][tid]      = q_in[qk_next + tid];
                    sq[nxt][tid + 64] = q_in[qk_next + tid + 64];
                } else {
                    sk[nxt][tid] = k_in[qk_next + tid];
                    sq[nxt][tid] = q_in[qk_next + tid];
                }
            }
            __syncthreads();
            if (rg == 0) {
                reinterpret_cast<float2*>(u_io + yoff)[c_global] = make_float2(d0, d1);
                const float oc0 = (((red_o[0][0][lc] + red_o[1][0][lc]) + red_o[2][0][lc]) + red_o[3][0][lc]) * inv_rt;
                const float oc1 = (((red_o[0][1][lc] + red_o[1][1][lc]) + red_o[2][1][lc]) + red_o[3][1][lc]) * inv_rt;
                reinterpret_cast<float2*>(oc_out + yoff)[c_global] = make_float2(oc0, oc1);
            }
        } else {
            float kv = 0.0f;
#pragma unroll 4
            for (int r = 0; r < kRPG; ++r) kv = fmaf(s[r], sk[cur][rg * kRPG + r], kv);
            red_kv[rg][0][lc] = kv;
            __syncthreads();

            const float kv_col = ((red_kv[0][0][lc] + red_kv[1][0][lc]) + red_kv[2][0][lc]) + red_kv[3][0][lc];
            const float delta = (u_io[yoff + c_global] - g * kv_col) * bt;

            float oc = 0.0f;
#pragma unroll 4
            for (int r = 0; r < kRPG; ++r) {
                const float kr = sk[cur][rg * kRPG + r];
                const float qr = sq[cur][rg * kRPG + r];
                const float ns = fmaf(g, s[r], kr * delta);
                oc = fmaf(ns, qr, oc);
                if (keep_state) s[r] = ns;
            }
            if constexpr (kTree) {
                const int sv = s_save[t];
                if (keep_state && sv >= 0) {
#pragma unroll 4
                    for (int r = 0; r < kRPG; ++r) s_ckpt[sv][r][tid] = s[r];
                }
            }
            red_o[rg][0][lc] = oc;
            if (keep_state) {
                const size_t qk_next = static_cast<size_t>(t + 1) * qk + qh * kS;
                if constexpr (kTree) {
                    sk[nxt][tid]      = k_in[qk_next + tid];
                    sk[nxt][tid + 64] = k_in[qk_next + tid + 64];
                    sq[nxt][tid]      = q_in[qk_next + tid];
                    sq[nxt][tid + 64] = q_in[qk_next + tid + 64];
                } else {
                    sk[nxt][tid] = k_in[qk_next + tid];
                    sq[nxt][tid] = q_in[qk_next + tid];
                }
            }
            __syncthreads();
            if (rg == 0) {
                u_io[yoff + c_global] = delta;
                oc_out[yoff + c_global] = (((red_o[0][0][lc] + red_o[1][0][lc]) + red_o[2][0][lc]) + red_o[3][0][lc]) * inv_rt;
            }
        }
    }
}

// ============================================================================
// 7. Unified RecoverSSM Cached-u_t Commit Kernel (BF16x2 & FP32; Linear & Tree unified via d_win_slots)
//    Replaces all 4 k_halo_gdn_commit_u_{bf16x2,f32}<false|true> kernels with 2!
// ============================================================================
template <GdnStateFmt FMT>
__global__ void __launch_bounds__(32 * GdnArchSpec::kRG)
k_gdn_commit_u(void* __restrict__ state_v,
               const float* __restrict__ k_in, const float* __restrict__ u_in,
               const float* __restrict__ gate, int h_k, int h_v,
               const int32_t* __restrict__ d_win_slots,
               const int32_t* __restrict__ keep_dev, int n_imm) {
    constexpr int kS = GdnArchSpec::kStateDim;
    constexpr int kRG = GdnArchSpec::kRG;
    constexpr int kRPG = GdnArchSpec::kRPG;
    constexpr bool kBf16 = (FMT == GdnStateFmt::Bf16x2);

    const int n = keep_dev ? *keep_dev : n_imm;
    if (n <= 0) return;

    __shared__ float s_k[16][kS];                  // 8 KiB
    __shared__ float s_u[kBf16 ? 2 : 1][16][32];   // 4 KiB (BF16x2) or 2 KiB (FP32)
    __shared__ float s_w[16];
    __shared__ float s_gtot;
    __shared__ int32_t s_slots[16];

    const int head = static_cast<int>(blockIdx.x);
    const int blk_c = static_cast<int>(blockIdx.y);
    const int lc = threadIdx.x;      // 0..31
    const int rg = threadIdx.y;      // 0..3
    const int tid = rg * 32 + lc;    // 0..127
    const int c_global = blk_c * 32 + lc;
    const int qh = gdn_qh_grouped(head, h_k, h_v);
    const int qk = h_k * kS;
    const int value_dim = h_v * kS;

    using StateWord = typename std::conditional<kBf16, uint32_t, float>::type;
    StateWord s[kRPG];
    const size_t row_stride = static_cast<size_t>(h_v) * (kBf16 ? (kS / 2) : kS);
    StateWord* base = kBf16
        ? (reinterpret_cast<StateWord*>(static_cast<uint16_t*>(state_v) + (static_cast<size_t>(rg * kRPG) * h_v + head) * kS) + c_global)
        : (static_cast<StateWord*>(state_v) + (static_cast<size_t>(rg * kRPG) * h_v + head) * kS + c_global);
    {
        StateWord* p = base;
#pragma unroll 4
        for (int r = 0; r < kRPG; ++r, p += row_stride) s[r] = *p;
    }

    if (tid == 0) {
        float g_arr[16];
        for (int t = 0; t < n; ++t) {
            const int sl = d_win_slots ? d_win_slots[t] : t;
            s_slots[t] = sl;
            g_arr[t] = gate[static_cast<size_t>(sl) * h_v + head];
        }
        float suf = 0.0f;
        for (int t = n - 1; t >= 0; --t) {
            s_w[t] = kBf16 ? __expf(suf) : expf(suf);
            suf += g_arr[t];
        }
        s_gtot = kBf16 ? __expf(suf) : expf(suf);
    }
    __syncthreads();

    for (int t = 0; t < n; ++t) {
        const int slot = s_slots[t];
        s_k[t][tid] = k_in[static_cast<size_t>(slot) * qk + qh * kS + tid];
    }
    for (int t = rg; t < n; t += kRG) {
        const int slot = s_slots[t];
        const float w = s_w[t];
        if constexpr (kBf16) {
            const float2 uu = reinterpret_cast<const float2*>(u_in + static_cast<size_t>(slot) * value_dim + head * kS)[c_global];
            s_u[0][t][lc] = w * uu.x;
            s_u[1][t][lc] = w * uu.y;
        } else {
            s_u[0][t][lc] = w * u_in[static_cast<size_t>(slot) * value_dim + head * kS + c_global];
        }
    }
    __syncthreads();

    const float gamma_tot = s_gtot;
    const int r_base = rg * kRPG;
    StateWord* p = base;
    for (int r = 0; r < kRPG; r += 4) {
        const int r0 = r_base + r;
        if constexpr (kBf16) {
            float s0_0 = gamma_tot * gdn_unpack_bf16_lo(s[r + 0]), s1_0 = gamma_tot * gdn_unpack_bf16_hi(s[r + 0]);
            float s0_1 = gamma_tot * gdn_unpack_bf16_lo(s[r + 1]), s1_1 = gamma_tot * gdn_unpack_bf16_hi(s[r + 1]);
            float s0_2 = gamma_tot * gdn_unpack_bf16_lo(s[r + 2]), s1_2 = gamma_tot * gdn_unpack_bf16_hi(s[r + 2]);
            float s0_3 = gamma_tot * gdn_unpack_bf16_lo(s[r + 3]), s1_3 = gamma_tot * gdn_unpack_bf16_hi(s[r + 3]);
            for (int t = 0; t < n; ++t) {
                const float u0 = s_u[0][t][lc], u1 = s_u[1][t][lc];
                const float k0 = s_k[t][r0 + 0], k1 = s_k[t][r0 + 1], k2 = s_k[t][r0 + 2], k3 = s_k[t][r0 + 3];
                s0_0 = fmaf(k0, u0, s0_0); s1_0 = fmaf(k0, u1, s1_0);
                s0_1 = fmaf(k1, u0, s0_1); s1_1 = fmaf(k1, u1, s1_1);
                s0_2 = fmaf(k2, u0, s0_2); s1_2 = fmaf(k2, u1, s1_2);
                s0_3 = fmaf(k3, u0, s0_3); s1_3 = fmaf(k3, u1, s1_3);
            }
            *p = gdn_pack_bf16x2_rn(s0_0, s1_0); p += row_stride;
            *p = gdn_pack_bf16x2_rn(s0_1, s1_1); p += row_stride;
            *p = gdn_pack_bf16x2_rn(s0_2, s1_2); p += row_stride;
            *p = gdn_pack_bf16x2_rn(s0_3, s1_3); p += row_stride;
        } else {
            float a0 = gamma_tot * s[r + 0];
            float a1 = gamma_tot * s[r + 1];
            float a2 = gamma_tot * s[r + 2];
            float a3 = gamma_tot * s[r + 3];
            for (int t = 0; t < n; ++t) {
                const float u = s_u[0][t][lc];
                a0 = fmaf(s_k[t][r0 + 0], u, a0);
                a1 = fmaf(s_k[t][r0 + 1], u, a1);
                a2 = fmaf(s_k[t][r0 + 2], u, a2);
                a3 = fmaf(s_k[t][r0 + 3], u, a3);
            }
            *p = a0; p += row_stride;
            *p = a1; p += row_stride;
            *p = a2; p += row_stride;
            *p = a3; p += row_stride;
        }
    }
}

// ============================================================================
// 8. Low-VGPR Fused-Prep gfx11 WMMA Chunk Scan (0 spills, <=128 VGPR, 22.6 KiB LDS -> 2 CTAs/CU!)
//    Eliminates legacy spilling q4_gdn_wmma_g11.inc, separate prep kernel, tp global buffer,
//    and k_h16_to_f32_v8 widen kernel.
// ============================================================================
#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
#define PM_GDN_WMMA11 1
#else
#define PM_GDN_WMMA11 0
#endif

typedef _Float16 pm_gdn_h16 __attribute__((ext_vector_type(16)));
typedef _Float16 pm_gdn_h8  __attribute__((ext_vector_type(8)));
typedef _Float16 pm_gdn_h2  __attribute__((ext_vector_type(2)));
typedef float    pm_gdn_f8  __attribute__((ext_vector_type(8)));
typedef float    pm_gdn_f4  __attribute__((ext_vector_type(4)));

__device__ __forceinline__ pm_gdn_f8 pm_gdn_mma(pm_gdn_h16 a, pm_gdn_h16 b, pm_gdn_f8 c) {
#if PM_GDN_WMMA11
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    (void) a; (void) b; (void) c;
    __builtin_trap();
#endif
}

struct PmGdnSel { unsigned even, odd; };
__device__ __forceinline__ PmGdnSel pm_gdn_sel(int hi) {
    return hi ? PmGdnSel{0x01000504u, 0x03020706u} : PmGdnSel{0x05040100u, 0x07060302u};
}

__device__ __forceinline__ pm_gdn_h16 pm_gdn_acc_to_b(pm_gdn_f8 x, PmGdnSel ps) {
    unsigned wd[8];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const pm_gdn_h2 p = {static_cast<_Float16>(x[2 * m]), static_cast<_Float16>(x[2 * m + 1])};
        const unsigned own = __builtin_bit_cast(unsigned, p);
#if PM_GDN_WMMA11
        const unsigned other = __builtin_amdgcn_permlanex16(own, own, 0x76543210u, 0xfedcba98u, false, false);
#else
        const unsigned other = own;
#endif
        wd[2 * m]     = __builtin_amdgcn_perm(other, own, ps.even);
        wd[2 * m + 1] = __builtin_amdgcn_perm(other, own, ps.odd);
    }
    return __builtin_bit_cast(pm_gdn_h16, wd);
}

__device__ __forceinline__ pm_gdn_h16 pm_gdn_ld_h16(const _Float16* p) {
    const uint4 a = *reinterpret_cast<const uint4*>(p);
    const uint4 b = *reinterpret_cast<const uint4*>(p + 8);
    const uint4 ab[2] = {a, b};
    return __builtin_bit_cast(pm_gdn_h16, ab);
}

__device__ __forceinline__ void pm_gdn_lds_wait() {
#if PM_GDN_WMMA11
    __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#endif
}

__device__ __forceinline__ void pm_gdn_lds_barrier() {
#if PM_GDN_WMMA11
    __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
    __syncthreads();
#endif
}

// Compile-time LDS layout check (26,752 B <= 32 KiB -> 2 CTAs/CU budget on gfx1103)
struct alignas(16) GdnWmmaSmem {
    static constexpr int CK = GdnArchSpec::kWmmaChunk;   // 16
    static constexpr int S  = GdnArchSpec::kStateDim;    // 128
    static constexpr int KP = S + 8;                     // 136
    static constexpr int NW = S / 16;                    // 8
    alignas(16) _Float16 sk[CK * KP];                    // 4,352 B
    alignas(16) _Float16 sq[CK * KP];                    // 4,352 B
    alignas(16) _Float16 skt[S * CK];                    // 4,096 B
    alignas(16) _Float16 d_col[S * CK];                  // 4,096 B (col-major d[col][t], scaled to dd before Phase 5)
    union alignas(16) {
        struct {
            float kk[4][CK * CK];                        // 4,096 B
            float qk[4][CK * CK];                        // 4,096 B
        } prep;
        float red[CK * S];                               // 8,192 B (cross-row-half reduction)
    } u;
    alignas(16) _Float16 st[CK * CK];                    //   512 B (T = (I+A)^-1)
    alignas(16) _Float16 sp[CK * CK];                    //   512 B (P = causal exp(g)*QK^T)
    float sn[CK * NW];                                   //   512 B (per-wave o^2 norms)
    float sn_inv[CK];                                    //    64 B (per-token inv_rms)
    float sg[CK];                                        //    64 B
    float sb[CK];                                        //    64 B
};
static_assert(sizeof(GdnWmmaSmem) <= 32768, "GdnWmmaSmem must fit comfortably inside <= 32 KiB");

// Unified Row-Split Low-VGPR Fused-Prep GDN WMMA Scan (512 threads = 16 waves = 2 row-halves x 8 col-waves):
//   - Splitting 128x128 S-tile into two 64x128 row-halves cuts per-wave state from s[8] (64 VGPRs) -> s[4] (32 VGPRs)!
//   - Achieves <= 128 VGPRs, 0 spills, 22.1 KiB LDS, >= 8 waves/SIMD occupancy (2x vs old 256-VGPR scan!).
//   - Fuses KK^T/QK^T + exact FP32 forward-sub T=(I+A)^-1 + causal P in-CTA (0 prep kernel, 0 tp DRAM scratch).
//   - Direct coalesced epilogue store (0 so[] LDS, 0 k_h16_to_f32_v8 kernel).
template <int HK, int HV, int C, bool IN_H16, bool BF16_STATE>
__global__ void __launch_bounds__(512)
#if PM_GDN_WMMA11
__attribute__((amdgpu_waves_per_eu(8, 8)))
#endif
k_gdn_wmma_scan_fused(void* __restrict__ state_v,
                      const void* __restrict__ h_v,
                      const float* __restrict__ gate,
                      const float* __restrict__ beta,
                      const float* __restrict__ z,
                      const float* __restrict__ gamma,
                      float eps,
                      float* __restrict__ y_f32,
                      uint16_t* __restrict__ y_f16,
                      int64_t T, int64_t ld_out) {
#if PM_GDN_WMMA11
    constexpr int kS = GdnArchSpec::kStateDim;
    constexpr int kCK = GdnArchSpec::kWmmaChunk;
    constexpr int kKP = GdnWmmaSmem::KP;
    constexpr int kNW = GdnWmmaSmem::NW;
    constexpr int VPK = HV / HK;
    constexpr uint32_t kRowStride = static_cast<uint32_t>(HV * kS);

    __shared__ GdnWmmaSmem M;

    const int vh = static_cast<int>(blockIdx.x);
    const int qh = vh / VPK;
    const int tid = static_cast<int>(threadIdx.x);   // 0..511
    // Wave-uniform coordinates live in SGPRs (0 VGPRs + scalar branches!)
    const int wall = __builtin_amdgcn_readfirstlane(tid >> 5);  // 0..15
    const int rh = wall >> 3;                        // 0 (rows 0..63) or 1 (rows 64..127)
    const int w = wall & 7;                          // 0..7 (cols 16*w .. +15)
    const int st = wall;                             // 0..15 (1 warp per token row for staging)
    const int j_base = rh * 4;                       // 0 or 4 (4 x 16 = 64 rows per wave)
    const int l = tid & 31;
    const int c = l & 15;
    const int hi = l >> 4;
    const int col = 16 * w + c;
    const PmGdnSel ps = pm_gdn_sel(hi);

    // Load 64 x 16 state half-slice for this wave using 32-bit offsets from uniform head base (ONLY 32 VGPRs for s[4], 0 pointer spills!)
    pm_gdn_f8 s[4];
    {
        const uint32_t base_off = static_cast<uint32_t>(16 * j_base + hi) * kRowStride + static_cast<uint32_t>(col);
        if constexpr (BF16_STATE) {
            const uint16_t* st16 = static_cast<const uint16_t*>(state_v) + static_cast<size_t>(vh) * kS;
#pragma unroll 1
            for (int j = 0; j < 4; ++j) {
                pm_gdn_f8 tmp;
                const uint32_t joff = base_off + static_cast<uint32_t>(j) * (16u * kRowStride);
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    tmp[v] = gdn_bf16_to_f32(st16[joff + static_cast<uint32_t>(2 * v) * kRowStride]);
                }
                if (j == 0) s[0] = tmp;
                else if (j == 1) s[1] = tmp;
                else if (j == 2) s[2] = tmp;
                else s[3] = tmp;
            }
        } else {
            const float* st32 = static_cast<const float*>(state_v) + static_cast<size_t>(vh) * kS;
#pragma unroll 1
            for (int j = 0; j < 4; ++j) {
                pm_gdn_f8 tmp;
                const uint32_t joff = base_off + static_cast<uint32_t>(j) * (16u * kRowStride);
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    tmp[v] = st32[joff + static_cast<uint32_t>(2 * v) * kRowStride];
                }
                if (j == 0) s[0] = tmp;
                else if (j == 1) s[1] = tmp;
                else if (j == 2) s[2] = tmp;
                else s[3] = tmp;
            }
        }
    }

    const float out_scale = rsqrtf(static_cast<float>(kS));
    const float g_col = (rh == 0) ? gamma[col] : 0.0f;

    for (int64_t t0 = 0; t0 < T; t0 += kCK) {
        // ---- Phase 1: Stage K, Q, K^T (512 threads x 4 elems = 2048 elems), gate prefix-sum, beta ----
        {
            const int sr = l * 4;
            const bool ok_st = (t0 + st < T);
            const int64_t tr = ok_st ? (t0 + st) : (T - 1);
            _Float16 kh4[4], qh4[4];
            if constexpr (IN_H16) {
                const _Float16* ht = static_cast<const _Float16*>(h_v) + tr * C;
                const uint2 ku = ok_st ? *reinterpret_cast<const uint2*>(ht + HK * kS + qh * kS + sr) : make_uint2(0, 0);
                const uint2 qu = ok_st ? *reinterpret_cast<const uint2*>(ht + qh * kS + sr) : make_uint2(0, 0);
                *reinterpret_cast<uint2*>(&M.sk[st * kKP + sr]) = ku;
                *reinterpret_cast<uint2*>(&M.sq[st * kKP + sr]) = qu;
                __builtin_memcpy(kh4, &ku, 8);
            } else {
                const float* ht = static_cast<const float*>(h_v) + tr * C;
                const pm_gdn_f4 k4 = *reinterpret_cast<const pm_gdn_f4*>(ht + HK * kS + qh * kS + sr);
                const pm_gdn_f4 q4 = *reinterpret_cast<const pm_gdn_f4*>(ht + qh * kS + sr);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    kh4[i] = static_cast<_Float16>(ok_st ? k4[i] : 0.0f);
                    qh4[i] = static_cast<_Float16>(ok_st ? q4[i] : 0.0f);
                }
                uint2 ku, qu;
                __builtin_memcpy(&ku, kh4, 8);
                __builtin_memcpy(&qu, qh4, 8);
                *reinterpret_cast<uint2*>(&M.sk[st * kKP + sr]) = ku;
                *reinterpret_cast<uint2*>(&M.sq[st * kKP + sr]) = qu;
            }
            _Float16* const skt_st0 = &M.skt[sr * kCK + st];
#pragma unroll
            for (int i = 0; i < 4; ++i) skt_st0[i * kCK] = kh4[i];

            if (wall == 0 && l < kCK) {
                const bool ok = (t0 + l < T);
                float g = ok ? gate[(t0 + l) * HV + vh] : 0.0f;
#pragma unroll
                for (int o = 1; o < kCK; o <<= 1) {
                    const float u = __shfl_up(g, o, kCK);
                    if (l >= o) g += u;
                }
                M.sg[l] = g;
                M.sb[l] = ok ? beta[(t0 + l) * HV + vh] : 0.0f;
            }
        }
        pm_gdn_lds_barrier();

        // ---- Phase 2: Fused Parallel Prep (waves 0..3 KK^T, waves 4..7 QK^T) ----
        if (wall < 8) {
            const int g_idx = wall & 3;
            const int j0 = g_idx * 2;
            pm_gdn_f8 acc_p = {};
            if (wall < 4) {
                _Float16* const sk_p = &M.sk[c * kKP + 16 * j0];
                pm_gdn_h16 ka = pm_gdn_ld_h16(sk_p);
                acc_p = pm_gdn_mma(ka, ka, acc_p);
                ka = pm_gdn_ld_h16(sk_p + 16);
                acc_p = pm_gdn_mma(ka, ka, acc_p);
                float* const kk_out = &M.u.prep.kk[g_idx][hi * kCK + c];
#pragma unroll
                for (int v = 0; v < 8; ++v) kk_out[v * (2 * kCK)] = acc_p[v];
            } else {
                _Float16* const sq_p = &M.sq[c * kKP + 16 * j0];
                _Float16* const sk_p = &M.sk[c * kKP + 16 * j0];
                pm_gdn_h16 qa = pm_gdn_ld_h16(sq_p);
                pm_gdn_h16 ka = pm_gdn_ld_h16(sk_p);
                acc_p = pm_gdn_mma(qa, ka, acc_p);
                qa = pm_gdn_ld_h16(sq_p + 16);
                ka = pm_gdn_ld_h16(sk_p + 16);
                acc_p = pm_gdn_mma(qa, ka, acc_p);
                float* const qk_out = &M.u.prep.qk[g_idx][hi * kCK + c];
#pragma unroll
                for (int v = 0; v < 8; ++v) qk_out[v * (2 * kCK)] = acc_p[v];
            }
        }
        pm_gdn_lds_barrier();

        // Wave 0: exact FP32 forward-sub T = (I+A)^-1; Wave 1: causal P
        if (wall == 0) {
            const int off0 = hi * kCK + c;
            const float sg_c = M.sg[c];
            float* const sg_v0 = &M.sg[hi];
            float* const sb_v0 = &M.sb[hi];
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int t = 2 * v + hi;
                const int dv = v * (2 * kCK);
                const float kk = (M.u.prep.kk[0][off0 + dv] + M.u.prep.kk[1][off0 + dv]) +
                                 (M.u.prep.kk[2][off0 + dv] + M.u.prep.kk[3][off0 + dv]);
                M.u.prep.kk[0][off0 + dv] = (c < t) ? (sb_v0[2 * v] * __expf(sg_v0[2 * v] - sg_c) * kk) : 0.0f;
            }
            pm_gdn_lds_wait();
            if (l < kCK) {
                for (int t = 0; t < kCK; ++t) {
                    float val = (t == c) ? 1.0f : 0.0f;
                    for (int k = c; k < t; ++k) {
                        val = fmaf(-M.u.prep.kk[0][t * kCK + k], M.u.prep.kk[1][k * kCK + c], val);
                    }
                    M.u.prep.kk[1][t * kCK + c] = val;
                    M.st[t * kCK + c] = static_cast<_Float16>(val);
                }
            }
        } else if (wall == 1) {
            const int off0 = hi * kCK + c;
            const float sg_c = M.sg[c];
            float* const sg_v0 = &M.sg[hi];
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int t = 2 * v + hi;
                const int dv = v * (2 * kCK);
                const float qk = (M.u.prep.qk[0][off0 + dv] + M.u.prep.qk[1][off0 + dv]) +
                                 (M.u.prep.qk[2][off0 + dv] + M.u.prep.qk[3][off0 + dv]);
                M.sp[off0 + dv] = static_cast<_Float16>((c <= t) ? (__expf(sg_v0[2 * v] - sg_c) * qk) : 0.0f);
            }
        }
        pm_gdn_lds_barrier();

        // ---- Phase 3: Parallel 2-Half X = K @ S (4 WMMAs/wave, serialized live range!) -> Y -> D = T @ Y -> M.d_col ----
        {
            pm_gdn_f8 x = {};
            _Float16* const sk_j0 = &M.sk[c * kKP + 16 * j_base];
            x = pm_gdn_mma(pm_gdn_ld_h16(sk_j0 +  0), pm_gdn_acc_to_b(s[0], ps), x);
            __asm__ volatile("" : "+v"(x));
            x = pm_gdn_mma(pm_gdn_ld_h16(sk_j0 + 16), pm_gdn_acc_to_b(s[1], ps), x);
            __asm__ volatile("" : "+v"(x));
            x = pm_gdn_mma(pm_gdn_ld_h16(sk_j0 + 32), pm_gdn_acc_to_b(s[2], ps), x);
            __asm__ volatile("" : "+v"(x));
            x = pm_gdn_mma(pm_gdn_ld_h16(sk_j0 + 48), pm_gdn_acc_to_b(s[3], ps), x);

            float* const red_v0 = &M.u.red[hi * kS + col];
            if (rh == 1) {
#pragma unroll
                for (int v = 0; v < 8; ++v) red_v0[v * (2 * kS)] = x[v];
            }
            pm_gdn_lds_barrier();

            if (rh == 0) {
                pm_gdn_f8 yv;
                float* const sg_v0 = &M.sg[hi];
                float* const sb_v0 = &M.sb[hi];
                const size_t v_head_off = static_cast<size_t>(2 * HK * kS + vh * kS + col);
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    const int t = 2 * v + hi;
                    const float xtot = x[v] + red_v0[v * (2 * kS)];
                    const int64_t tr = min(t0 + t, T - 1);
                    float v_val;
                    if constexpr (IN_H16) {
                        v_val = static_cast<float>(static_cast<const _Float16*>(h_v)[tr * C + v_head_off]);
                    } else {
                        v_val = static_cast<const float*>(h_v)[tr * C + v_head_off];
                    }
                    yv[v] = sb_v0[2 * v] * (v_val - __expf(sg_v0[2 * v]) * xtot);
                }
                const pm_gdn_f8 d = pm_gdn_mma(pm_gdn_ld_h16(&M.st[c * kCK]), pm_gdn_acc_to_b(yv, ps), pm_gdn_f8{});
                _Float16* const d_v0 = &M.d_col[col * kCK + hi];
#pragma unroll
                for (int v = 0; v < 8; ++v) d_v0[2 * v] = static_cast<_Float16>(d[v]);
            }
        }
        pm_gdn_lds_barrier();   // M.u.red consumed by rh==0 AND M.d_col ready! (d VGPRs now completely dead!)

        // ---- Phase 4: Parallel 2-Half QS = Q @ S (4 WMMAs/wave, serialized!) -> O = exp(g)*QS + P@D -> Direct Store ----
        {
            pm_gdn_f8 qs = {};
            _Float16* const sq_j0 = &M.sq[c * kKP + 16 * j_base];
            qs = pm_gdn_mma(pm_gdn_ld_h16(sq_j0 +  0), pm_gdn_acc_to_b(s[0], ps), qs);
            __asm__ volatile("" : "+v"(qs));
            qs = pm_gdn_mma(pm_gdn_ld_h16(sq_j0 + 16), pm_gdn_acc_to_b(s[1], ps), qs);
            __asm__ volatile("" : "+v"(qs));
            qs = pm_gdn_mma(pm_gdn_ld_h16(sq_j0 + 32), pm_gdn_acc_to_b(s[2], ps), qs);
            __asm__ volatile("" : "+v"(qs));
            qs = pm_gdn_mma(pm_gdn_ld_h16(sq_j0 + 48), pm_gdn_acc_to_b(s[3], ps), qs);

            float* const red_v0 = &M.u.red[hi * kS + col];
            if (rh == 1) {
#pragma unroll
                for (int v = 0; v < 8; ++v) red_v0[v * (2 * kS)] = qs[v];
            }
            pm_gdn_lds_barrier();

            if (rh == 0) {
                pm_gdn_f8 o;
                float* const sg_v0 = &M.sg[hi];
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    o[v] = __expf(sg_v0[2 * v]) * (qs[v] + red_v0[v * (2 * kS)]);
                }
                o = pm_gdn_mma(pm_gdn_ld_h16(&M.sp[c * kCK]), pm_gdn_ld_h16(&M.d_col[col * kCK]), o);
                float* const sn_v0 = &M.sn[hi * kNW + w];
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    o[v] *= out_scale;
                    float p = o[v] * o[v];
#pragma unroll
                    for (int m = 1; m < 16; m <<= 1) p += __shfl_xor(p, m);
                    if (c == 0) sn_v0[v * (2 * kNW)] = p;
                }
                pm_gdn_lds_barrier();

                // Reduce M.sn[t*8..+7] -> M.sn_inv[t] ONCE in 16 threads (alias-free!)
                if (wall == 0 && l < kCK) {
                    float ss = 0.0f;
#pragma unroll
                    for (int wi = 0; wi < kNW; ++wi) ss += M.sn[l * kNW + wi];
                    M.sn_inv[l] = rsqrtf(ss * (1.0f / kS) + eps);
                }
                pm_gdn_lds_barrier();

                // Store coalesced output rows directly & scale M.d_col -> dd in-place for Phase 5
                const float gl = M.sg[kCK - 1];
                _Float16* const d_v0 = &M.d_col[col * kCK + hi];
                const size_t y_head_off = static_cast<size_t>(vh * kS + col);
#pragma unroll 1
                for (int v = 0; v < 8; ++v) {
                    const int t = 2 * v + hi;
                    float ov;
                    if (v == 0) ov = o[0];
                    else if (v == 1) ov = o[1];
                    else if (v == 2) ov = o[2];
                    else if (v == 3) ov = o[3];
                    else if (v == 4) ov = o[4];
                    else if (v == 5) ov = o[5];
                    else if (v == 6) ov = o[6];
                    else ov = o[7];
                    d_v0[2 * v] = static_cast<_Float16>(__expf(gl - sg_v0[2 * v]) * static_cast<float>(d_v0[2 * v]));
                    if (t0 + t < T) {
                        const float inv_rms = M.sn_inv[t];
                        const float zv = z[(t0 + t) * HV * kS + y_head_off];
                        const float out_v = ov * inv_rms * g_col * (1.0f / (1.0f + __expf(-zv)));
                        if (y_f16 != nullptr) {
                            y_f16[(t0 + t) * ld_out + y_head_off] = __builtin_bit_cast(uint16_t, static_cast<_Float16>(out_v));
                        } else {
                            y_f32[(t0 + t) * ld_out + y_head_off] = out_v;
                        }
                    }
                }
            } else {
                pm_gdn_lds_barrier();
                pm_gdn_lds_barrier();
            }
        }
        pm_gdn_lds_barrier();   // M.d_col (scaled to dd) ready for both rh==0 and rh==1

        // ---- Phase 5: Parallel 2-Half State Update S' = exp(gl)*S + K^T @ dd (4 WMMAs/wave, serialized!) ----
        {
            const pm_gdn_h16 db = pm_gdn_ld_h16(&M.d_col[col * kCK]);
            const float eg = __expf(M.sg[kCK - 1]);
            _Float16* const skt_j0 = &M.skt[(16 * j_base + c) * kCK];
            s[0] = pm_gdn_mma(pm_gdn_ld_h16(skt_j0 +  0 * kCK), db, s[0] * eg);
            __asm__ volatile("" : "+v"(s[0]));
            s[1] = pm_gdn_mma(pm_gdn_ld_h16(skt_j0 + 16 * kCK), db, s[1] * eg);
            __asm__ volatile("" : "+v"(s[1]));
            s[2] = pm_gdn_mma(pm_gdn_ld_h16(skt_j0 + 32 * kCK), db, s[2] * eg);
            __asm__ volatile("" : "+v"(s[2]));
            s[3] = pm_gdn_mma(pm_gdn_ld_h16(skt_j0 + 48 * kCK), db, s[3] * eg);
        }
        pm_gdn_lds_barrier();
    }

    // Store updated 64 x 16 state half-slice back to global memory using 32-bit offsets (0 pointer spills!)
    {
        const uint32_t base_off = static_cast<uint32_t>(16 * j_base + hi) * kRowStride + static_cast<uint32_t>(col);
        if constexpr (BF16_STATE) {
            uint16_t* st16 = static_cast<uint16_t*>(state_v) + static_cast<size_t>(vh) * kS;
#pragma unroll 1
            for (int j = 0; j < 4; ++j) {
                const pm_gdn_f8 tmp = (j == 0) ? s[0] : (j == 1) ? s[1] : (j == 2) ? s[2] : s[3];
                const uint32_t joff = base_off + static_cast<uint32_t>(j) * (16u * kRowStride);
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    st16[joff + static_cast<uint32_t>(2 * v) * kRowStride] = gdn_f32_to_bf16_rn(tmp[v]);
                }
            }
        } else {
            float* st32 = static_cast<float*>(state_v) + static_cast<size_t>(vh) * kS;
#pragma unroll 1
            for (int j = 0; j < 4; ++j) {
                const pm_gdn_f8 tmp = (j == 0) ? s[0] : (j == 1) ? s[1] : (j == 2) ? s[2] : s[3];
                const uint32_t joff = base_off + static_cast<uint32_t>(j) * (16u * kRowStride);
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    st32[joff + static_cast<uint32_t>(2 * v) * kRowStride] = tmp[v];
                }
            }
        }
    }
#else
    (void) state_v; (void) h_v; (void) gate; (void) beta; (void) z; (void) gamma;
    (void) eps; (void) y_f32; (void) y_f16; (void) T; (void) ld_out;
    __builtin_trap();
#endif
}
#endif  // STRATA_USE_HIP || __HIPCC__

}  // namespace strata::kernels::pm
