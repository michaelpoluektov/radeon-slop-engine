// src/q4lite/q4_hc.hpp - Native S8_K_T16 + F32 inject Hyper-Connection (Qwen4MoeTextGatedResidual)
// & multi-codec Q8_1 dense GEMV scratch/launchers (see q4_hc.cu).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "ling32_kernels.hpp"

namespace strata::q4lite::gpu {

// Native S8_K_T16 (w_down, w_up) + exact F32 (w_inj, optional/null on final mixer) fused HC read for N = 1..64.
bool hc_fused_ok_halo(int hc, int D, int rank, int K, int N);

void hc_read_fused_fn_halo(const float* h, const float* norm_w, const uint8_t* w_down, const uint8_t* w_up, const float* w_inj,
                           int hc, int D, int rank, float eps, int N, float* hn, float* rot,
                           float* t, float* raw, float* x, cudaStream_t s);

void hc_read_fused_fn_q8(const float* h, const float* norm_w, const uint8_t* w_down, const uint8_t* w_up, const float* w_inj,
                         int hc, int D, int rank, float eps, int N, float* hn, float* rot,
                         float* t, float* raw, float* x, cudaStream_t s);

// Direct-register S8_K_T16 INT8 WMMA + exact F32 inject prefill HC read (HIP gfx11).
bool hc_read_prefill_halo(const float* h, const float* norm_w, const uint8_t* w_down, const uint8_t* w_up, const float* w_inj,
                          int hc, int D, int rank, float eps, int N, float* rot_scratch,
                          float* u_scratch, float* t, float* trot_scratch, float* raw, float* x, cudaStream_t s, float* xr_out = nullptr);

// Fused hc_inject(h, y_prev, raw_prev) + HC read (eliminates a full h R+W pass & launch per sub-layer).
// raw_prev may safely alias raw; if y_prev == nullptr || raw_prev == nullptr, skips inject and behaves identically to hc_read_*.
#define Q4_HC_HAS_FUSED_INJECT_READ 1
void hc_inject_read_fused_fn_q8(float* h, const float* y_prev, const float* raw_prev, const float* norm_w,
                                const uint8_t* w_down, const uint8_t* w_up, const float* w_inj,
                                int hc, int D, int rank, float eps, int N, float* hn, float* rot,
                                float* t, float* raw, float* x, cudaStream_t s);
void hc_inject_read_fused_fn_halo(float* h, const float* y_prev, const float* raw_prev, const float* norm_w,
                                  const uint8_t* w_down, const uint8_t* w_up, const float* w_inj,
                                  int hc, int D, int rank, float eps, int N, float* hn, float* rot,
                                  float* t, float* raw, float* x, cudaStream_t s);
bool hc_inject_read_prefill_halo(float* h, const float* y_prev, const float* raw_prev, const float* norm_w,
                                 const uint8_t* w_down, const uint8_t* w_up, const float* w_inj,
                                 int hc, int D, int rank, float eps, int N, float* rot_scratch,
                                 float* u_scratch, float* t, float* trot_scratch, float* raw, float* x, cudaStream_t s, float* xr_out = nullptr);

// Direct-register S8_K_T16 prefill HC outputting pre-quantized 1-slice INT8 xr directly into dense_ws.
bool hc_inject_read_prefill_halo_f32_i8(float* h, const float* y_prev, const float* raw_prev, const float* norm_w,
                                        const uint8_t* w_down, const uint8_t* w_up, const float* w_inj,
                                        int hc, int D, int rank, float eps, int N, float* rot_scratch,
                                        float* u_scratch, float* t, float* trot_scratch, float* raw, float* x, float* xr_out, cudaStream_t s,
                                        int8_t* xr_i8_out, float* xr_xs_out);

// BF16 residual-stream prefill HC helpers (HIP gfx11, zero extra pool bytes when caller aliases h_bf16 onto I.hn):
void hc_f32_to_bf16_halo(const float* src, uint16_t* dst, size_t n, cudaStream_t s);
void hc_bf16_to_f32_halo(const uint16_t* src, float* dst, size_t n, cudaStream_t s);
void hc_inject_bf16_halo(uint16_t* h_bf16, const float* y, const float* raw, int hc, int D, int N, cudaStream_t s);
bool hc_inject_read_prefill_halo_bf16(uint16_t* h_bf16, const float* y_prev, const float* raw_prev, const float* norm_w,
                                      const uint8_t* w_down, const uint8_t* w_up, const float* w_inj,
                                      int hc, int D, int rank, float eps, int N, float* rot_scratch,
                                      float* u_scratch, float* t, float* trot_scratch, float* raw, float* x, float* xr_out, cudaStream_t s,
                                      int8_t* xr_i8_out = nullptr, float* xr_xs_out = nullptr);

// Shared dense Q8_1 scratch buffer (used by S8_K_T16 and custom S4_K..S6_K dense GEMVs).
void halo_dense_q8_init(int max_n, int max_k);
void halo_dense_q8_free();
bool halo_dense_q8_ready();
int halo_dense_q8_cap();
strata::ling32::gpu::Q8Blk* halo_dense_q8_buf();

// Custom tighter-quantized dense S4_K / S5_K / S6_K Q8_1 + v_dot4 GEMV (N = 1..16).
#define Q4_HC_HAS_SKF_Q8 1
void gemv_skf_q8_pre_halo(const uint8_t* W, int code, int rows, int K, const strata::ling32::gpu::Q8Blk* q8x, int N, float* out, int out_stride, cudaStream_t s);
void gemv_skf_q8_halo(const uint8_t* W, int code, int rows, int K, const float* x, int N, float* out, int out_stride, cudaStream_t s);

}  // namespace strata::q4lite::gpu
