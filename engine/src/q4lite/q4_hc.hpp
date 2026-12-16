// src/q4lite/q4_hc.hpp - see q4_hc.cu
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "ling32_kernels.hpp"

namespace strata::q4lite::gpu {

// the fused read supports hc = 4, D = 2048, rank = 256, K = hc * D (Qwen4-35B-A3B) and 1..4 tokens
bool hc_fused_ok(int hc, int D, int rank, int K, int N);

// N tokens.  h [N][hc*D] -> x [N][D] (mixed input), raw [N][hc] (inject weights, when q_inj != null), through packed S8_K matrices (q int8 + ep fp32 scales).
// scratch: hn [N][hc*D], rot [N][hc*D], t [N][rank].  Same math as hc_norm + fwht128 + down GEMV + hc_down_act + fwht128 + up GEMV + hc_mix + inject GEMV.
void hc_read_fused(const float* h, const float* norm_w, const int8_t* q_down, const float* e_down, const int8_t* q_up, const float* e_up, const int8_t* q_inj, const float* e_inj, int hc, int D, int rank,
                   float eps, int N, float* hn, float* rot, float* t, float* raw, float* x, cudaStream_t s);

// one token, the same read over the FILE form of the three S8_K matrices (262-byte superblocks): cards without packed copies (STRATA_Q4_D_S8F=1); w_inj may be null (the final mixer)
void hc_read_fused_f(const float* h, const float* norm_w, const uint8_t* w_down, const uint8_t* w_up, const uint8_t* w_inj, int hc, int D, int rank, float eps, float* hn, float* rot, float* t, float* raw,
                     float* x, cudaStream_t s);

// N = 1..16 tokens over the FILE form of the three S8_K matrices (262-byte superblocks), no packed qp required (Blackwell 5090/5080/5070 Ti verify windows & batched decode)
void hc_read_fused_fn(const float* h, const float* norm_w, const uint8_t* w_down, const uint8_t* w_up, const uint8_t* w_inj, int hc, int D, int rank, float eps, int N, float* hn, float* rot, float* t,
                      float* raw, float* x, cudaStream_t s);

// Stage 7: Bit-exact prefill fusions for arbitrary N >= 1 (D == 2048, rank == 256):
//   - hc_norm_rot_prefill: fused hc_norm + fwht128 (0.0 ULP bit-identical, eliminates 128 MB hn re-read)
//   - hc_down_act_rot_prefill: fused hc_down_act + fwht128 (0.0 ULP bit-identical; optionally outputs __half)
void hc_norm_rot_prefill(const float* h, const float* norm_w, int hc, int D, float eps, int N, float* hn, float* rot, cudaStream_t s);
void hc_down_act_rot_prefill(const float* t, int N, int rank, int hc, float* trot_f32, void* trot_f16, cudaStream_t s);

// Stage 7 FAST prefill HC4 (zero u[N][8192] & zero hn[N][8192] HBM round-trips, FP16/FP32 precision -> zero KL drift):
//   1. hc_prefill_norm_rot_inj_f16: reads h once, writes rstd [N][4] + rot_f16 [N][8192] (__half) + raw [N][4] (inject in-SMEM!)
//   2. (caller runs bw_dense_gemm_cublaslt_x16 on hw.down @ rot_f16 -> t [N][256], then hc_down_act_rot_prefill -> trot_f16)
//   3. hc_prefill_up_mix_tc_f16: sm_120 m16n8k16 FP16 TC up @ trot_f16 + fused sigmoid * h * rstd * (1+norm_w) -> x [N][2048]
void hc_prefill_norm_rot_inj_f16(const float* h, const float* norm_w, const int8_t* q_inj, const float* e_inj, const uint8_t* w_inj,
                                 int hc, int D, float eps, int N, float* rstd_out, void* rot_f16_out, float* raw_out, cudaStream_t s);
void hc_prefill_up_mix_tc_f16(const void* trot_f16, const int8_t* q_up, const float* e_up, const uint8_t* w_up,
                              const float* h, const float* norm_w, const float* rstd, int hc, int D, int N, float* x_out, cudaStream_t s);

// STRATA_HALO_Q4 (Strix Halo runs without the packed copies): the read of N = 1..64 tokens over the FILE form.  Per (row, token) the arithmetic of hc_read_fused over the packed copy
// (k_s8_split2 / k_s8_split2_nt and k_hc_up_mix_m: the same lane sequence, butterfly and fixed combine orders), so the results are bit-identical to it; w_inj may be null.
bool hc_fused_ok_halo(int hc, int D, int rank, int K, int N);
void hc_read_fused_fn_halo(const float* h, const float* norm_w, const uint8_t* w_down, const uint8_t* w_up, const uint8_t* w_inj, int hc, int D, int rank, float eps, int N, float* hn, float* rot,
                      float* t, float* raw, float* x, cudaStream_t s);

// STRATA_HALO_Q4 fast form: Q8_1 + v_dot4 fused HC read for N = 1..64 (fuses Q8 quantization into hc_norm_rot; reuses rot as Q8Blk scratch, zero extra VRAM).
void hc_read_fused_fn_q8(const float* h, const float* norm_w, const uint8_t* w_down, const uint8_t* w_up, const uint8_t* w_inj, int hc, int D, int rank, float eps, int N, float* hn, float* rot,
                         float* t, float* raw, float* x, cudaStream_t s);

// STRATA_HALO_Q4 fast form (HIP gfx11/gfx12): fused prefill HC read for N >= 128 using 1-slice INT8 WMMA.
// Eliminates I.hn [N, 8192], FP32 I.rot [N, 8192], I.u [N, 8192], and redundant inject passes (~112 GB -> ~31 GB DRAM per 4K chunk; zero extra VRAM, reuses rot/u/trot scratch).
// Returns false on non-HIP or unsupported shapes (caller falls back cleanly).
bool hc_read_prefill_halo(const float* h, const float* norm_w, const uint8_t* w_down, const uint8_t* w_up, const uint8_t* w_inj, int hc, int D, int rank, float eps, int N, float* rot_scratch,
                          float* u_scratch, float* t, float* trot_scratch, float* raw, float* x, cudaStream_t s, float* xr_out = nullptr);

// Fused hc_inject(h, y_prev, raw_prev) + HC read (eliminates a full h R+W pass & launch per sub-layer).
// raw_prev may safely alias raw; if y_prev == nullptr || raw_prev == nullptr, skips inject and behaves identically to hc_read_*.
#define Q4_HC_HAS_FUSED_INJECT_READ 1
void hc_inject_read_fused_fn_q8(float* h, const float* y_prev, const float* raw_prev, const float* norm_w,
                                const uint8_t* w_down, const uint8_t* w_up, const uint8_t* w_inj,
                                int hc, int D, int rank, float eps, int N, float* hn, float* rot,
                                float* t, float* raw, float* x, cudaStream_t s);
void hc_inject_read_fused_fn_halo(float* h, const float* y_prev, const float* raw_prev, const float* norm_w,
                                  const uint8_t* w_down, const uint8_t* w_up, const uint8_t* w_inj,
                                  int hc, int D, int rank, float eps, int N, float* hn, float* rot,
                                  float* t, float* raw, float* x, cudaStream_t s);
bool hc_inject_read_prefill_halo(float* h, const float* y_prev, const float* raw_prev, const float* norm_w,
                                 const uint8_t* w_down, const uint8_t* w_up, const uint8_t* w_inj,
                                 int hc, int D, int rank, float eps, int N, float* rot_scratch,
                                 float* u_scratch, float* t, float* trot_scratch, float* raw, float* x, cudaStream_t s, float* xr_out = nullptr);

// BF16 residual-stream prefill HC helpers (HIP gfx11/gfx12, zero extra pool bytes when caller aliases h_bf16 onto I.hn):
void hc_f32_to_bf16_halo(const float* src, uint16_t* dst, size_t n, cudaStream_t s);
void hc_bf16_to_f32_halo(const uint16_t* src, float* dst, size_t n, cudaStream_t s);
void hc_inject_bf16_halo(uint16_t* h_bf16, const float* y, const float* raw, int hc, int D, int N, cudaStream_t s);
bool hc_inject_read_prefill_halo_bf16(uint16_t* h_bf16, const float* y_prev, const float* raw_prev, const float* norm_w,
                                      const uint8_t* w_down, const uint8_t* w_up, const uint8_t* w_inj,
                                      int hc, int D, int rank, float eps, int N, float* rot_scratch,
                                      float* u_scratch, float* t, float* trot_scratch, float* raw, float* x, float* xr_out, cudaStream_t s,
                                      int8_t* xr_i8_out = nullptr, float* xr_xs_out = nullptr);

// STRATA_HALO_Q4 fast form: barrier-free WPR=1 (K <= 2048) Q8_1 + v_dot4 dense S8_K GEMVs and fused SwiGLU (N = 1..16).
void halo_dense_q8_init(int max_n, int max_k);
void halo_dense_q8_free();
bool halo_dense_q8_ready();
int halo_dense_q8_cap();
strata::ling32::gpu::Q8Blk* halo_dense_q8_buf();
void gemv_s8f_q8_pre_halo(const uint8_t* W, int rows, int K, const strata::ling32::gpu::Q8Blk* q8x, int N, float* out, int out_stride, cudaStream_t s);
void gemv_s8f_q8_halo(const uint8_t* W, int rows, int K, const float* x, int N, float* out, int out_stride, cudaStream_t s);
// Sparse row-indexed S8_K Q8_1 + v_dot4 GEMV: output row r reads W[row_ids[r], :] directly (zero weight copy, adaptive draft vocab).
void gemv_s8f_q8_idx_pre_halo(const uint8_t* W, const int32_t* row_ids, int rows, int K, const strata::ling32::gpu::Q8Blk* q8x, int N, float* out, int out_stride, cudaStream_t s);
void gemv_s8f_q8_idx_halo(const uint8_t* W, const int32_t* row_ids, int rows, int K, const float* x, int N, float* out, int out_stride, cudaStream_t s,
                          strata::ling32::gpu::Q8Blk* q8_scratch = nullptr);
void gemv2_swiglu_s8_q8_halo(const uint8_t* Wg, const uint8_t* Wu, int rows, int K, const strata::ling32::gpu::Q8Blk* q8x, int N, float* out, int out_stride, cudaStream_t s);

// Multi-codec (S4_K / S5_K / S6_K / S8_K) Q8_1 + v_dot4 dense GEMV for custom tighter-quantized checkpoints & S4_K MTP screen heads (N = 1..16).
#define Q4_HC_HAS_SKF_Q8 1
void gemv_skf_q8_pre_halo(const uint8_t* W, int code, int rows, int K, const strata::ling32::gpu::Q8Blk* q8x, int N, float* out, int out_stride, cudaStream_t s);
void gemv_skf_q8_halo(const uint8_t* W, int code, int rows, int K, const float* x, int N, float* out, int out_stride, cudaStream_t s);

}  // namespace strata::q4lite::gpu
