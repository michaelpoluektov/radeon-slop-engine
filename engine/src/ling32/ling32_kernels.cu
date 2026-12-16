// src/ling32/ling32_kernels.cu - Shared FWHT-128, Q8_1 quantizer, RMSNorm, S8_K embed/repack,
// FP32 GEMV, and unified QuantGemvEngine S_K dispatchers (dead S2_K & unused packed GEMV pruned).
#include "ling32_dev.cuh"
#include "strata/kernels/pm/quant_gemv_engine.cuh"

#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>

namespace strata::ling32::gpu {

namespace {

using namespace dev;
namespace pm = strata::kernels::pm;

template <bool FWHT>
__global__ void quant_q8_kernel(const float* __restrict__ x, Q8Blk* __restrict__ out, int n128) {
    const int blk = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (blk >= n128) return;
    const float4 f = *reinterpret_cast<const float4*>(x + static_cast<size_t>(blk) * 128 + lane * 4);
    float v[4] = {f.x, f.y, f.z, f.w};
    if constexpr (FWHT) fwht128_warp(v, lane);
    q8_store_warp(v, lane, out + static_cast<size_t>(blk) * 2);
}

__global__ void fwht128_kernel(const float* __restrict__ x, float* __restrict__ y, int n128) {
    const int blk = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (blk >= n128) return;
    const float4 f = *reinterpret_cast<const float4*>(x + static_cast<size_t>(blk) * 128 + lane * 4);
    float v[4] = {f.x, f.y, f.z, f.w};
    fwht128_warp(v, lane);
    *reinterpret_cast<float4*>(y + static_cast<size_t>(blk) * 128 + lane * 4) = make_float4(v[0], v[1], v[2], v[3]);
}

template <int CODE>
void launch_gemv_code(const uint8_t* W, int rows, int K, const void* act, bool q8, int N,
                      float* out, int out_stride, int accumulate, cudaStream_t s) {
    if (q8) {
        const auto* xq = reinterpret_cast<const pm::Q8Block64*>(act);
        const dim3 grid((rows + 3) / 4, (N + 3) / 4);
        pm::k_gemv_sk_q8_engine<CODE, 1, 4, false, false><<<grid, 128, 0, s>>>(
            W, nullptr, rows, K, xq, N, out, out_stride, accumulate);
        return;
    }
    const float* xf = static_cast<const float*>(act);
    if (N <= 1) {
        const dim3 grid((rows + 3) / 4, 1);
        pm::k_gemv_sk_f32_engine<CODE, 1, 1, false, true><<<grid, 128, 0, s>>>(
            W, nullptr, rows, K, xf, N, out, out_stride, accumulate);
    } else {
        const dim3 grid((rows + 3) / 4, (N + 3) / 4);
        pm::k_gemv_sk_f32_engine<CODE, 1, 4, false, false><<<grid, 128, 0, s>>>(
            W, nullptr, rows, K, xf, N, out, out_stride, accumulate);
    }
}

// Unified FP32 GEMV engine: NR weight rows per warp, NT tokens per tile (replaces gemv_f32_kernel + gemv_f32_rows_kernel).
template <int NT, int NR, bool NT_LOAD>
__global__ void __launch_bounds__(128)
gemv_f32_engine(const float* __restrict__ W, int rows, int K, const float* __restrict__ x, int N, float* __restrict__ out) {
    const int row0 = (static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5)) * NR;
    if (row0 >= rows) return;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int t0 = static_cast<int>(blockIdx.y) * NT;
    float acc[NR][NT];
#pragma unroll
    for (int r = 0; r < NR; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[r][t] = 0.0f;
    const float4* wr[NR];
#pragma unroll
    for (int r = 0; r < NR; ++r)
        wr[r] = reinterpret_cast<const float4*>(W + static_cast<size_t>(min(row0 + r, rows - 1)) * K);
    const int k4 = K >> 2;
    for (int i = lane; i < k4; i += 32) {
        float4 w[NR];
#pragma unroll
        for (int r = 0; r < NR; ++r) w[r] = pm::ld_f4<NT_LOAD>(wr[r] + i);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (NT > 1 && t0 + t >= N) break;
            const float4 xv = reinterpret_cast<const float4*>(x + static_cast<size_t>(t0 + t) * K)[i];
#pragma unroll
            for (int r = 0; r < NR; ++r) acc[r][t] += w[r].x * xv.x + w[r].y * xv.y + w[r].z * xv.z + w[r].w * xv.w;
        }
    }
    const int k_rem = K & 3;
    if (k_rem > 0 && lane < k_rem) {
        const int ki = (k4 << 2) + lane;
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            const float wv = W[static_cast<size_t>(min(row0 + r, rows - 1)) * K + ki];
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (NT > 1 && t0 + t >= N) break;
                acc[r][t] += wv * x[static_cast<size_t>(t0 + t) * K + ki];
            }
        }
    }
#pragma unroll
    for (int r = 0; r < NR; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t)
            if (NT == 1 || t0 + t < N) acc[r][t] = pm::warp_sum_dpp(acc[r][t]);
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < NR; ++r)
#pragma unroll
            for (int t = 0; t < NT; ++t)
                if (row0 + r < rows && (NT == 1 || t0 + t < N))
                    out[static_cast<size_t>(t0 + t) * rows + row0 + r] = acc[r][t];
    }
}

__global__ void rmsnorm_kernel(const float* __restrict__ x, const float* __restrict__ gamma, float eps, float* __restrict__ y, int D) {
    const float* xr = x + static_cast<size_t>(blockIdx.x) * D;
    float* yr = y + static_cast<size_t>(blockIdx.x) * D;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) ss += xr[i] * xr[i];
    __shared__ float part[32];
    ss = pm::warp_sum_dpp(ss);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = threadIdx.x < (blockDim.x >> 5) ? part[threadIdx.x] : 0.0f;
        v = pm::warp_sum_dpp(v);
        if (threadIdx.x == 0) part[0] = v;
    }
    __syncthreads();
    const float r = 1.0f / sqrtf(part[0] / static_cast<float>(D) + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) yr[i] = xr[i] * r * (gamma ? gamma[i] : 1.0f);
}

__global__ void embed_s8k_kernel(const uint8_t* __restrict__ W, int D, const int* __restrict__ ids, float* __restrict__ x) {
    const int nsb = D >> 8;
    const uint8_t* row = W + static_cast<size_t>(ids[blockIdx.x]) * nsb * 262;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const uint8_t* blk = row + (i >> 8) * 262;
        const float eff = pm::sb_eff_scale<false>(blk, (i & 255) >> 6);
        x[static_cast<size_t>(blockIdx.x) * D + i] = static_cast<float>(static_cast<int8_t>(blk[6 + (i & 255)])) * eff;
    }
}

__global__ void repack_s8_kernel(const uint8_t* __restrict__ W, int rows, int K, int8_t* __restrict__ q, float* __restrict__ sc) {
    const int nsb = K >> 8;
    const size_t total = static_cast<size_t>(rows) * nsb * 4;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const size_t g = i & 3, sbi = i >> 2;
        const uint8_t* blk = W + sbi * 262;
        const size_t row = sbi / nsb, sb = sbi % nsb;
        sc[row * (K >> 6) + sb * 4 + g] = pm::sb_eff_scale<false>(blk, static_cast<int>(g));
        int8_t* dst = q + row * K + sb * 256 + g * 64;
        for (int j = 0; j < 64; ++j) dst[j] = static_cast<int8_t>(blk[6 + g * 64 + j]);
    }
}

}  // namespace

void quant_q8(const float* x, Q8Blk* out, int M, int K, bool fwht, cudaStream_t s) {
    const int n128 = M * (K / 128);
    const int blocks = (n128 + 3) / 4;
    if (fwht) quant_q8_kernel<true><<<blocks, 128, 0, s>>>(x, out, n128);
    else quant_q8_kernel<false><<<blocks, 128, 0, s>>>(x, out, n128);
}

void fwht128(const float* x, float* y, int M, int K, cudaStream_t s) {
    const int n128 = M * (K / 128);
    fwht128_kernel<<<(n128 + 3) / 4, 128, 0, s>>>(x, y, n128);
}

void repack_s8(const uint8_t* W, int rows, int K, int8_t* q, float* sc, cudaStream_t s) {
    repack_s8_kernel<<<4096, 256, 0, s>>>(W, rows, K, q, sc);
}

void gemv_s8p(const int8_t* q, const float* sc, int rows, int K, const float* x, int N, float* out, int out_stride, bool accumulate, cudaStream_t s) {
    (void)q; (void)sc; (void)rows; (void)K; (void)x; (void)N; (void)out; (void)out_stride; (void)accumulate; (void)s;
    std::abort();   // Packed S8_K GEMV pruned on HIP gfx1103 (wire-direct QuantGemvEngine used instead)
}

void gemv_s8p1(const int8_t* q, const float* ep, int rows, int K, const float* x, float* out, bool accumulate, cudaStream_t s) {
    (void)q; (void)ep; (void)rows; (void)K; (void)x; (void)out; (void)accumulate; (void)s;
    std::abort();
}

int g_tc_min_n = 0;
int g_tc_mode = 0;

void gemv_sk(const uint8_t* W, int code, int rows, int K, const void* act, bool act_q8, int N, float* out, int out_stride, bool accumulate, cudaStream_t s) {
    const int acc = accumulate ? 1 : 0;
    switch (code) {
    case 3: launch_gemv_code<3>(W, rows, K, act, act_q8, N, out, out_stride, acc, s); break;
    case 4: launch_gemv_code<4>(W, rows, K, act, act_q8, N, out, out_stride, acc, s); break;
    case 5: launch_gemv_code<5>(W, rows, K, act, act_q8, N, out, out_stride, acc, s); break;
    case 6: launch_gemv_code<6>(W, rows, K, act, act_q8, N, out, out_stride, acc, s); break;
    case 8: launch_gemv_code<8>(W, rows, K, act, act_q8, N, out, out_stride, acc, s); break;
    default: std::fprintf(stderr, "ling32: gemv_sk: unsupported S_K code %d\n", code); std::abort();
    }
}

static bool gemv_f32_rows_on() {
    static const bool on = [] { const char* e = std::getenv("STRATA_L32_GATE_ROWS"); return !(e && e[0] == '0'); }();
    return on;
}

void gemv_f32(const float* W, int rows, int K, const float* x, int N, float* out, cudaStream_t s) {
    if (N <= 0 || rows <= 0 || K <= 0) return;
    if (N <= 1) gemv_f32_engine<1, 1, true><<<dim3((rows + 3) / 4, N), 128, 0, s>>>(W, rows, K, x, N, out);
    else if (N >= 64 && rows % 4 == 0 && (K & 3) == 0 && gemv_f32_rows_on())
        gemv_f32_engine<8, 4, false><<<dim3((rows + 15) / 16, (N + 7) / 8), 128, 0, s>>>(W, rows, K, x, N, out);
    else gemv_f32_engine<4, 1, false><<<dim3((rows + 3) / 4, (N + 3) / 4), 128, 0, s>>>(W, rows, K, x, N, out);
}

void rmsnorm(const float* x, const float* gamma, float eps, float* y, int N, int D, cudaStream_t s) {
    rmsnorm_kernel<<<N, 256, 0, s>>>(x, gamma, eps, y, D);
}

void embed_s8k(const uint8_t* W, int D, const int* ids, int N, float* x, cudaStream_t s) {
    embed_s8k_kernel<<<N, 256, 0, s>>>(W, D, ids, x);
}

}  // namespace strata::ling32::gpu
