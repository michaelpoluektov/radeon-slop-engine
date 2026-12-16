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

namespace detail {
void pm_launch_dense_dot4_s8t16(const uint8_t* W, int rows, int K,
                                const int8_t* x1, const float* xs, int N,
                                float* out, int out_stride, bool nt_loads, cudaStream_t s);
}  // namespace detail

}  // namespace strata::q4lite::gpu
