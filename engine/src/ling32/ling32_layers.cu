// src/ling32/ling32_layers.cu - Active shared kernels used by qwen4-engine (gemv2_swiglu_s8, argmax_rows),
// backed by pm::QuantGemvEngine.
#include "ling32_dev.cuh"
#include "strata/kernels/pm/quant_gemv_engine.cuh"

#include <cfloat>
#include <cmath>

namespace strata::ling32::gpu {
namespace {

namespace pm = strata::kernels::pm;

__global__ void argmax_kernel(const float* __restrict__ logits, int V, int* __restrict__ out) {
    const float* r = logits + static_cast<size_t>(blockIdx.x) * V;
    float bv = -FLT_MAX;
    int bi = 0;
    for (int i = threadIdx.x; i < V; i += blockDim.x)
        if (r[i] > bv) { bv = r[i]; bi = i; }
    __shared__ float sv[32];
    __shared__ int si[32];
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
        const int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if ((threadIdx.x & 31) == 0) { sv[threadIdx.x >> 5] = bv; si[threadIdx.x >> 5] = bi; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float b = sv[0];
        int i = si[0];
        for (int w = 1; w < (blockDim.x >> 5); ++w)
            if (sv[w] > b || (sv[w] == b && si[w] < i)) { b = sv[w]; i = si[w]; }
        out[blockIdx.x] = i;
    }
}

}  // namespace

void gemv2_swiglu_s8(const uint8_t* Wg, const uint8_t* Wu, int rows, int K, const float* act, int N, float lim, bool post_silu, float* out, int out_stride, cudaStream_t s) {
    const int ps = post_silu ? 1 : 0;
    if (N <= 1) {
        pm::k_gemv2_swiglu_s8_f32_engine<1, true><<<dim3((rows + 3) / 4, 1), 128, 0, s>>>(Wg, Wu, rows, K, act, N, lim, ps, out, out_stride);
    } else {
        pm::k_gemv2_swiglu_s8_f32_engine<4, false><<<dim3((rows + 3) / 4, (N + 3) / 4), 128, 0, s>>>(Wg, Wu, rows, K, act, N, lim, ps, out, out_stride);
    }
}

void argmax_rows(const float* logits, int N, int V, int* out, cudaStream_t s) {
    argmax_kernel<<<N, 256, 0, s>>>(logits, V, out);
}

}  // namespace strata::ling32::gpu
