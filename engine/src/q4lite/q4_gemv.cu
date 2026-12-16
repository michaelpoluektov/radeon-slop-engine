// src/q4lite/q4_gemv.cu - Wire-direct S8_K FP32-activation GEMV via pm::QuantGemvEngine.
// Dead CUDA-only packed GEMVs, WPR=2, and NT=2,3 instantiations pruned (12 -> 4 kernels).
#include "q4_gemv.hpp"
#include "strata/kernels/pm/quant_gemv_engine.cuh"

#include <cstdlib>

namespace strata::q4lite::gpu {

namespace pm = strata::kernels::pm;

void gemv_s8f(const uint8_t* W, int rows, int K, const float* x, int N, float* out, int out_stride, cudaStream_t s) {
    if (N <= 0 || rows <= 0) return;
    const int nsb = K >> 8;
    const bool use_wpr4 = (nsb >= 16 && rows < 512);
    if (N == 1) {
        if (use_wpr4) {
            pm::k_gemv_sk_f32_engine<8, 4, 1, false, true><<<dim3(rows, 1), 128, 0, s>>>(W, nullptr, rows, K, x, 1, out, out_stride, 0);
        } else {
            pm::k_gemv_sk_f32_engine<8, 1, 1, false, true><<<dim3((rows + 3) / 4, 1), 128, 0, s>>>(W, nullptr, rows, K, x, 1, out, out_stride, 0);
        }
        return;
    }
    const unsigned ny = static_cast<unsigned>((N + 3) / 4);
    if (use_wpr4) {
        pm::k_gemv_sk_f32_engine<8, 4, 4, false, false><<<dim3(rows, ny), 128, 0, s>>>(W, nullptr, rows, K, x, N, out, out_stride, 0);
    } else {
        pm::k_gemv_sk_f32_engine<8, 1, 4, false, false><<<dim3((rows + 3) / 4, ny), 128, 0, s>>>(W, nullptr, rows, K, x, N, out, out_stride, 0);
    }
}

void gemv_s8_split(const int8_t* q, const float* ep, int rows, int K, const float* x, int N, float* out, int out_stride, cudaStream_t s) {
    (void)q; (void)ep; (void)rows; (void)K; (void)x; (void)N; (void)out; (void)out_stride; (void)s;
    std::abort();
}

void gemv2_swiglu_s8_split(const int8_t* qg, const float* epg, const int8_t* qu, const float* epu, int rows, int K, const float* x, int N, float* out, int out_stride, cudaStream_t s) {
    (void)qg; (void)epg; (void)qu; (void)epu; (void)rows; (void)K; (void)x; (void)N; (void)out; (void)out_stride; (void)s;
    std::abort();
}

}  // namespace strata::q4lite::gpu
