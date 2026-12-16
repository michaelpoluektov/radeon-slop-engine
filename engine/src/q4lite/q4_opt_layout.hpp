// src/q4lite/q4_opt_layout.hpp - Engine-side consumers of opt_layout.hpp (tile_layout_id = 2):
//   - TILE_16x64_W32_SOA (S8_K_T16, code 16) dense Q8_1 / FP32 / indexed / fused-SwiGLU GEMV launchers
//   - Exact lossless Cauchy-Schwarz lm_head pruning workspace & N=1 GPU pipeline (zero post-seal allocs)
#pragma once

#include "ling32_kernels.hpp"

#include <cuda_runtime.h>
#include <cstdint>
#include <string>

namespace strata::q4lite::gpu {

// ---- S8_K_T16 (TILE_16x64_W32_SOA, code 16) GEMV launchers backed by pm::QuantGemvEngine ----
void gemv_s8t16_q8_pre_halo(const uint8_t* W, int rows, int K,
                            const strata::ling32::gpu::Q8Blk* q8x, int N,
                            float* out, int out_stride, cudaStream_t s, int total_rows = 0);
void gemv_s8t16_q8_halo(const uint8_t* W, int rows, int K,
                        const float* x, int N,
                        float* out, int out_stride, cudaStream_t s, int total_rows = 0);
void gemv_s8t16_q8_idx_pre_halo(const uint8_t* W, const int32_t* row_ids,
                                int rows, int total_rows, int K,
                                const strata::ling32::gpu::Q8Blk* q8x, int N,
                                float* out, int out_stride, cudaStream_t s);
void gemv_s8t16_q8_idx_halo(const uint8_t* W, const int32_t* row_ids,
                            int rows, int total_rows, int K,
                            const float* x, int N,
                            float* out, int out_stride, cudaStream_t s,
                            strata::ling32::gpu::Q8Blk* q8_scratch = nullptr);
void gemv_s8t16_f32(const uint8_t* W, int rows, int K,
                    const float* x, int N,
                    float* out, int out_stride, cudaStream_t s, int total_rows = 0);
void gemv2_swiglu_s8t16_q8_halo(const uint8_t* Wg, const uint8_t* Wu,
                                int rows, int K,
                                const strata::ling32::gpu::Q8Blk* q8x, int N,
                                float* out, int out_stride, cudaStream_t s);

// ---- Exact Lossless Cauchy-Schwarz lm_head Pruning (N = 1 greedy or top_k <= 64) ----
struct LmHeadCsWs {
    void* slab = nullptr;
    bool from_pool = false;
    int vocab = 0;
    int max_blocks = 0;
    float* d_ub = nullptr;           // [vocab]
    int32_t* d_surv_ids = nullptr;   // [vocab]
    float* d_blk_val = nullptr;      // [max_blocks * 2]
    int32_t* d_blk_id = nullptr;     // [max_blocks * 2]
    int32_t* d_seed_ids = nullptr;   // [128]
    float* d_seed_scores = nullptr;  // [128]
    float* d_meta_f = nullptr;       // [4]: [0]=x_norm, [1]=tau_K
    int32_t* d_meta_i = nullptr;     // [4]: [0]=seed_count, [1]=surv_count
};

bool lm_head_cs_alloc(LmHeadCsWs& ws, int vocab, std::string& err);
void lm_head_cs_free(LmHeadCsWs& ws);

// Env toggle: STRATA_LM_HEAD_CS=0 disables; default ON when Sec 2 metadata is present.
bool lm_head_cs_enabled();

// Lossless N=1 lm_head forward via Cauchy-Schwarz upper-bound screening (Q4_G256 proxy + FP16 ceil residual norms)
// followed by exact S8_K (head_code=8) or S8_K_T16 (head_code=16) scoring of surviving rows only.
// Writes exact logits to out_lg[row] for every survivor and -1e30f (finite) for mathematically pruned rows.
// Zero host syncs (100% HIP/KFD graph-capturable) and zero dynamic memory allocations.
void lm_head_cs_forward(const LmHeadCsWs& ws,
                        const uint8_t* W_head, int head_code, int V, int D,
                        const uint8_t* proxy_base, uint32_t scales_off, uint32_t weights_off,
                        const uint16_t* err_norms_fp16,
                        const float* x_rot, int top_k,
                        const int32_t* opt_seed_ids, int opt_seed_n,
                        float* out_lg, cudaStream_t s);

// ---- Fused lm_head + Stage-1 Top-K / Argmax Epilogue (Part A A3, zero I.lg traffic, 0 post-seal allocs) ----
static constexpr int kLmHeadFusedNb = 64;    // Matches SpecGpuSamplerWs::kNb
static constexpr int kLmHeadFusedMaxK = 64;  // Matches SpecGpuSamplerWs::kMaxK
static constexpr int kLmHeadFusedMaxN = 16;  // Matches SpecGpuSamplerWs::kMaxN

// Env toggle: STRATA_LM_HEAD_FUSED=0 disables; default ON.
bool lm_head_fused_enabled();

// Fast 2-warp Stage-2 greedy argmax reducer over (blk_val, blk_idx) [N, nb, stride] -> d_argmax[0..N-1].
void lm_head_stage2_argmax(const float* blk_val, const int32_t* blk_idx,
                           int N, int32_t* d_argmax, cudaStream_t s,
                           int nb = kLmHeadFusedNb, int stride = kLmHeadFusedMaxK);

// Fused S8_K_T16 (code 16) lm_head + Stage-1 Top-K / Argmax epilogue for N = 1..16, top_k = 1..64.
// Never reads or writes I.lg! Emits sorted descending per-block candidates into (blk_val, blk_idx) using the
// exact SpecGpuSamplerWs layout [(tok * 64 + b) * 64 + pos] consumed by k_spec_merge_and_reject_impl.
//   - top_k == 1 and d_argmax != nullptr: also launches 2-warp Stage-2 reduction into d_argmax[0..N-1].
//   - use_q8 == true: Q8_1 v_dot4 (N = 1..4) / direct-register INT8 WMMA (N = 5..16), single weight pass.
//   - use_q8 == false: exact FP32-activation S8_K_T16 GEMV + fused Stage-1 epilogue.
//   - d_fin != nullptr (pre-zeroed by caller): sets d_fin[0] = 1 if any computed logit is non-finite.
// Returns true if dispatched; returns false when preconditions fail so caller cleanly falls back to I.lg.
bool lm_head_s8t16_fused_stage1(const uint8_t* W, int rows, int V, int D,
                                const float* x_rot, int N, int top_k,
                                float* blk_val, int32_t* blk_idx,
                                int32_t* d_argmax, int32_t* d_fin,
                                bool use_q8, cudaStream_t s,
                                int total_rows = 0,
                                strata::ling32::gpu::Q8Blk* q8_scratch = nullptr);

// Pre-quantized 1-slice INT8 (x1, xs) direct-register S8_K_T16 WMMA + fused Stage-1 Top-K / Argmax (N = 1..16).
// Bit-for-bit identical dot products to k_quant_wmma_s8t16_engine<BN=16, WM=4, WN=1> (dense_gemm_fwht).
bool lm_head_s8t16_i8_wmma_fused_stage1(const uint8_t* W, int rows, int V, int D,
                                        const int8_t* x1, const float* xs, int N, int top_k,
                                        float* blk_val, int32_t* blk_idx,
                                        int32_t* d_argmax, int32_t* d_fin,
                                        cudaStream_t s, int total_rows = 0);

// Lossless Cauchy-Schwarz N = 1 lm_head pruning with FUSED Stage-1 Top-K / Argmax epilogue.
// Streams Q4_G256 proxy without touching I.lg, establishes exact tau_K, compacts survivors, and fuses exact
// S8_K (head_code=8) or S8_K_T16 (head_code=16) survivor scoring directly into (blk_val, blk_idx) [64 x 64].
//   - top_k == 1 and d_argmax != nullptr: also reduces directly into d_argmax[0].
//   - top_k == 1 and blk_val == nullptr && blk_idx == nullptr: reuses ws.d_blk_val / ws.d_blk_id (standalone
//     greedy N = 1 decode needs zero SpecGpuSamplerWs!).
// Zero host syncs (100% HIP/KFD graph-capturable) and zero post-seal dynamic allocations.
bool lm_head_cs_fused_stage1(const LmHeadCsWs& ws,
                             const uint8_t* W_head, int head_code, int V, int D,
                             const uint8_t* proxy_base, uint32_t scales_off, uint32_t weights_off,
                             const uint16_t* err_norms_fp16,
                             const float* x_rot, int top_k,
                             const int32_t* opt_seed_ids, int opt_seed_n,
                             float* blk_val, int32_t* blk_idx,
                             int32_t* d_argmax, int32_t* d_fin,
                             cudaStream_t s, int total_rows = 0);

namespace detail {
void pm_launch_dense_dot4_s8t16(const uint8_t* W, int rows, int K,
                                const int8_t* x1, const float* xs, int N,
                                float* out, int out_stride, bool nt_loads, cudaStream_t s);
}  // namespace detail

}  // namespace strata::q4lite::gpu
