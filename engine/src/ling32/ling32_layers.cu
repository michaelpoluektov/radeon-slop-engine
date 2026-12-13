// src/ling32/ling32_layers.cu - Active shared kernels used by qwen4-engine (gemv2_swiglu_s8, argmax_rows).
// Dead Ling-32B KDA/MLA/ALF-LB/MoE kernels removed for gfx1103 build slimming.
#include "ling32_dev.cuh"

#include <cfloat>
#include <cmath>

namespace strata::ling32::gpu {
namespace {

using namespace dev;

__device__ __forceinline__ float siluf(float x) { return x / (1.0f + expf(-x)); }

// post_silu: min(silu(g), lim) * clamp(u, -lim, lim); else silu(min(g, lim)) * clamp(u). lim <= 0: no clamp.
__device__ __forceinline__ float swiglu1(float g, float u, float lim, int post_silu) {
    if (lim > 0.0f) {
        const float gg = post_silu ? fminf(siluf(g), lim) : siluf(fminf(g, lim));
        return gg * fmaxf(-lim, fminf(u, lim));
    }
    return siluf(g) * u;
}

// out[t][r] = swiglu(W_gate[r] . x[t], W_up[r] . x[t]): one pass over both S8_K matrices (shared experts), float activations
template <int NT>
__global__ void __launch_bounds__(128) gemv2_swiglu_kernel(const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu, int rows, int K, const float* __restrict__ act, int N, float lim, int post_silu,
                                                           float* __restrict__ out, int out_stride) {
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= rows) return;
    const int lane = threadIdx.x & 31, t0 = blockIdx.y * NT, nsb = K >> 8;
    float ag[NT], au[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) ag[t] = au[t] = 0.0f;
    row_dot<8, NT, false>(Wg + static_cast<size_t>(row) * nsb * 262, nsb, act, K, N, t0, lane, ag);
    row_dot<8, NT, false>(Wu + static_cast<size_t>(row) * nsb * 262, nsb, act, K, N, t0, lane, au);
#pragma unroll
    for (int t = 0; t < NT; ++t) {
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            ag[t] += __shfl_xor_sync(0xFFFFFFFFu, ag[t], off);
            au[t] += __shfl_xor_sync(0xFFFFFFFFu, au[t], off);
        }
    }
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < NT; ++t)
            if (t0 + t < N) out[static_cast<size_t>(t0 + t) * out_stride + row] = swiglu1(ag[t], au[t], lim, post_silu);
    }
}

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
    if (N <= 1) gemv2_swiglu_kernel<1><<<dim3((rows + 3) / 4, N), 128, 0, s>>>(Wg, Wu, rows, K, act, N, lim, post_silu ? 1 : 0, out, out_stride);
    else if (N <= 4) gemv2_swiglu_kernel<4><<<dim3((rows + 3) / 4, (N + 3) / 4), 128, 0, s>>>(Wg, Wu, rows, K, act, N, lim, post_silu ? 1 : 0, out, out_stride);
    else gemv2_swiglu_kernel<8><<<dim3((rows + 3) / 4, (N + 7) / 8), 128, 0, s>>>(Wg, Wu, rows, K, act, N, lim, post_silu ? 1 : 0, out, out_stride);
}

void argmax_rows(const float* logits, int N, int V, int* out, cudaStream_t s) { argmax_kernel<<<N, 256, 0, s>>>(logits, V, out); }

}  // namespace strata::ling32::gpu
