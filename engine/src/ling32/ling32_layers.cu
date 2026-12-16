// src/ling32/ling32_layers.cu - Active shared argmax_rows fallback kernel used by qwen4-engine.
#include "ling32_dev.cuh"

#include <cfloat>
#include <cmath>

namespace strata::ling32::gpu {
namespace {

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

void argmax_rows(const float* logits, int N, int V, int* out, cudaStream_t s) {
    argmax_kernel<<<N, 256, 0, s>>>(logits, V, out);
}

}  // namespace strata::ling32::gpu
