// src/q4lite/q4_hc.cu - the fused hyper-connection read (Qwen4MoeTextGatedResidual) for 1..4 tokens: 4 launches instead of 9 per sub-layer.
//
//   hc_norm_rot      h -> hn (group RMS, 1 + w) and rot = FWHT-128(hn)                                   (was hc_norm + fwht128)
//   s8_split2        down(rot) and inject(rot): two packed S8_K matrices over the same input, one launch  (was 2 GEMVs)
//   hc_up_mix        t -> silu(t / hc) -> FWHT-128 -> up GEMV -> sigmoid -> mean over the branches of (m * hn) -> x
//                                                                                                        (was hc_down_act + fwht128 + GEMV + hc_mix)
// All arithmetic is float32 with the same operations as the separate kernels; only the summation order of the GEMV differs from Ling's (as gemv_s8_split).
#include "q4_hc.hpp"
#include "q4_gemv.hpp"
#include "q4_halo.hpp"
#include "q4/mem_pool.hpp"
#include "strata/core/q4_arch_switch.hpp"

#include "ling32_dev.cuh"
#include "ling32_kernels.hpp"

#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <string>
#if !defined(STRATA_USE_HIP)
#include <cuda_fp16.h>
#endif

namespace strata::q4lite::gpu {

namespace dk = strata::ling32::gpu::dev;

namespace {

__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float siluf_(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float hc_fast_sig(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ float hc_fast_silu(float x) { return x / (1.0f + __expf(-x)); }

#if defined(__GFX11__) || defined(__GFX12__)
__device__ __forceinline__ float hc_readfirstlane_f32(float x) {
    return __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(x)));
}

// Fast Wave32 DPP reduction: group-8 integer sum -> scale -> wave sum in lane 0 (zero ds_bpermute / lgkmcnt).
__device__ __forceinline__ float hc_dpp_reduce_g8_lane0(int isum, float scale) {
    isum += __builtin_amdgcn_mov_dpp(isum, 0xB1, 0xf, 0xf, true);   // xor 1 (quad_perm:[1,0,3,2])
    isum += __builtin_amdgcn_mov_dpp(isum, 0x4E, 0xf, 0xf, true);   // xor 2 (quad_perm:[2,3,0,1])
    isum += __builtin_amdgcn_mov_dpp(isum, 0x104, 0xf, 0xf, true);  // row_shl:4 (lanes 0,8,16,24 hold group sums)
    float acc = scale * static_cast<float>(isum);
    acc += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(acc), 0x108, 0xf, 0xf, true));  // row_shl:8
    acc += __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(acc), __float_as_int(acc), 0x76543210u, 0xfedcba98u, false, false));
    return acc;
}

__device__ __forceinline__ float hc_dpp_reduce_f32_lane0(float acc) {
    acc += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(acc), 0xB1, 0xf, 0xf, true));
    acc += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(acc), 0x4E, 0xf, 0xf, true));
    acc += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(acc), 0x104, 0xf, 0xf, true));
    acc += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(acc), 0x108, 0xf, 0xf, true));
    acc += __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(acc), __float_as_int(acc), 0x76543210u, 0xfedcba98u, false, false));
    return acc;
}
#else
__device__ __forceinline__ float hc_readfirstlane_f32(float x) {
    return __shfl_sync(0xFFFFFFFFu, x, 0);
}
__device__ __forceinline__ float hc_dpp_reduce_g8_lane0(int isum, float scale) {
    float acc = scale * static_cast<float>(isum);
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    return acc;
}
__device__ __forceinline__ float hc_dpp_reduce_f32_lane0(float acc) {
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    return acc;
}
#endif

// grid (hc, N), block 256: one group of D = 2048 values per block (D must be 2048: 8 warps x 2 slices x 128)
// Optional FUSE_INJ: fuses hc_inject(h, y_prev, raw_prev) in-place before RMSNorm + FWHT-128 (0-ULP identical).
template <bool FUSE_INJ>
__global__ void __launch_bounds__(256) k_hc_norm_rot_t(float* __restrict__ h, const float* __restrict__ y_prev, const float* __restrict__ raw_prev,
                                                       const float* __restrict__ w, int hc, int D, float eps, float* __restrict__ hn, float* __restrict__ rot) {
    __shared__ float sh[32];
    __shared__ float tile[2048];
    const int c = static_cast<int>(blockIdx.x);
    const int tok = static_cast<int>(blockIdx.y);
    const size_t base = (static_cast<size_t>(tok) * hc + c) * D;
    const size_t wb = static_cast<size_t>(c) * D;
    float wgt = 0.0f;
    if constexpr (FUSE_INJ) {
        wgt = 2.0f * sigmoidf_(raw_prev[static_cast<size_t>(tok) * hc + c] / static_cast<float>(hc));
    }
    const float* y_row = FUSE_INJ ? (y_prev + static_cast<size_t>(tok) * D) : nullptr;
    float hv[8];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = i * 256 + threadIdx.x;
        float v = h[base + d];
        if constexpr (FUSE_INJ) {
            v += y_row[d] * wgt;
            h[base + d] = v;
        }
        hv[i] = v;
        ss += v * v;
    }
    for (int off = 16; off >= 1; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) sh[warp] = ss;
    __syncthreads();
    float tot = 0.0f;
    for (int i = 0; i < 8; ++i) tot += sh[i];   // fixed order
    const float r = rsqrtf(tot / static_cast<float>(D) + eps);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = i * 256 + threadIdx.x;
        const float v = hv[i] * r * (1.0f + w[wb + d]);
        hn[base + d] = v;
        tile[d] = v;
    }
    __syncthreads();
    for (int sl = warp; sl < D / 128; sl += 8) {
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = tile[sl * 128 + lane * 4 + i];
        dk::fwht128_warp(v, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) rot[base + sl * 128 + lane * 4 + i] = v[i];
    }
}

__global__ void __launch_bounds__(256) k_hc_norm_rot(const float* __restrict__ h, const float* __restrict__ w, int hc, int D, float eps, float* __restrict__ hn, float* __restrict__ rot) {
    __shared__ float sh[32];
    __shared__ float tile[2048];
    const size_t base = (static_cast<size_t>(blockIdx.y) * hc + blockIdx.x) * D;
    const size_t wb = static_cast<size_t>(blockIdx.x) * D;
    float hv[8];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = i * 256 + threadIdx.x;
        const float v = h[base + d];
        hv[i] = v;
        ss += v * v;
    }
    for (int off = 16; off >= 1; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) sh[warp] = ss;
    __syncthreads();
    float tot = 0.0f;
    for (int i = 0; i < 8; ++i) tot += sh[i];   // fixed order
    const float r = rsqrtf(tot / static_cast<float>(D) + eps);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = i * 256 + threadIdx.x;
        const float v = hv[i] * r * (1.0f + w[wb + d]);
        hn[base + d] = v;
        tile[d] = v;
    }
    __syncthreads();
    for (int sl = warp; sl < D / 128; sl += 8) {
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = tile[sl * 128 + lane * 4 + i];
        dk::fwht128_warp(v, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) rot[base + sl * 128 + lane * 4 + i] = v[i];
    }
}

// one row per block of 4 warps over a packed S8_K matrix with nsb = K / 256 superblocks split over the 4 warps; block b < rows_a reads matrix A, else matrix B; NT tokens share the weight reads
template <int NT>
__global__ void __launch_bounds__(128) k_s8_split2(const int8_t* __restrict__ qa, const float* __restrict__ epa, int rows_a, const int8_t* __restrict__ qb, const float* __restrict__ epb, int rows_b, int K,
                                                   const float* __restrict__ x, float* __restrict__ out_a, float* __restrict__ out_b) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const bool isb = static_cast<int>(blockIdx.x) >= rows_a;
    const int row = isb ? blockIdx.x - rows_a : blockIdx.x;
    const int8_t* qr = (isb ? qb : qa) + static_cast<size_t>(row) * K;
    const float* er = (isb ? epb : epa) + static_cast<size_t>(row) * (K >> 6);
    const int nsb = K >> 8, g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
#pragma unroll 8
    for (int sb = warp; sb < nsb; sb += 4) {
        const float eff = er[sb * 4 + g];
        const uint2 w = *reinterpret_cast<const uint2*>(qr + sb * 256 + idx0);
        const uint32_t ww[2] = {w.x, w.y};
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * K + sb * 256 + idx0);
            const float4 xa = xp[0], xb = xp[1];
            const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
            float s = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) s += static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)) * xs[j];
            acc[t] += eff * s;
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) acc[t] += __shfl_xor_sync(0xFFFFFFFFu, acc[t], off);
    __shared__ float part[4][NT];
#pragma unroll
    for (int t = 0; t < NT; ++t)
        if (lane == 0) part[warp][t] = acc[t];
    __syncthreads();
    if (threadIdx.x == 0) {
#pragma unroll
        for (int t = 0; t < NT; ++t) (isb ? out_b + static_cast<size_t>(t) * rows_b : out_a + static_cast<size_t>(t) * rows_a)[row] = ((part[0][t] + part[1][t]) + part[2][t]) + part[3][t];
    }
}

// grid (D / 2, N), block 256 (8 warps = 2 output positions d x 4 branches c).  t [N][rank = 256] (the down GEMV output).  up: packed S8_K [hc * D rows, K = rank = 256].
__global__ void __launch_bounds__(256) k_hc_up_mix(const float* __restrict__ t_all, const int8_t* __restrict__ qu, const float* __restrict__ epu, const float* __restrict__ hn_all, int hc, int D, float inv_hc,
                                                   float* __restrict__ x_all) {
    __shared__ float trot[256];
    __shared__ float part[8];
    const int tok = blockIdx.y;
    const float* t = t_all + static_cast<size_t>(tok) * 256;
    const float* hn = hn_all + static_cast<size_t>(tok) * hc * D;
    float* x = x_all + static_cast<size_t>(tok) * D;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (warp < 2) {   // silu(t / hc) then FWHT-128 of each half
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = siluf_(t[warp * 128 + lane * 4 + i] * inv_hc);
        dk::fwht128_warp(v, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) trot[warp * 128 + lane * 4 + i] = v[i];
    }
    __syncthreads();
    const int dloc = warp >> 2, c = warp & 3;
    const int d = blockIdx.x * 2 + dloc;
    const int row = c * D + d;
    const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    const float eff = epu[static_cast<size_t>(row) * 4 + g];
    const uint2 w = *reinterpret_cast<const uint2*>(qu + static_cast<size_t>(row) * 256 + idx0);
    const uint32_t ww[2] = {w.x, w.y};
    float s = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) s += static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)) * trot[idx0 + j];
    float acc = eff * s;
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) part[warp] = sigmoidf_(acc) * hn[static_cast<size_t>(c) * D + d];
    __syncthreads();
    if (threadIdx.x < 2) {
        const int dd = blockIdx.x * 2 + threadIdx.x;
        float sum = 0.0f;
        for (int cc = 0; cc < 4; ++cc) sum += part[threadIdx.x * 4 + cc];   // fixed order over the branches (hc == 4)
        x[dd] = sum / static_cast<float>(hc);
    }
}

// DPB output positions per block instead of 2: the silu + FWHT of the 256 down outputs is done once per block (it was repeated by every
// 2-position block, 1024 times) and the DPB / 2 row loads of a warp are issued together; bit-identical to k_hc_up_mix.  grid (D / DPB, N), block 256.
template <int DPB>
__global__ void __launch_bounds__(256) k_hc_up_mix_m(const float* __restrict__ t_all, const int8_t* __restrict__ qu, const float* __restrict__ epu, const float* __restrict__ hn_all, int hc, int D,
                                                     float inv_hc, float* __restrict__ x_all) {
    constexpr int IT = DPB / 2;
    __shared__ float trot[256];
    __shared__ float part[DPB * 4];
    const int tok = blockIdx.y;
    const float* t = t_all + static_cast<size_t>(tok) * 256;
    const float* hn = hn_all + static_cast<size_t>(tok) * hc * D;
    float* x = x_all + static_cast<size_t>(tok) * D;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int c = warp & 3, pj = warp >> 2;
    const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    uint2 w[IT];
    float eff[IT], hv[IT];
#pragma unroll
    for (int it = 0; it < IT; ++it) {   // the weight rows do not depend on trot: issue their loads before the FWHT
        const int d = blockIdx.x * DPB + it * 2 + pj;
        const int row = c * D + d;
        eff[it] = epu[static_cast<size_t>(row) * 4 + g];
        w[it] = *reinterpret_cast<const uint2*>(qu + static_cast<size_t>(row) * 256 + idx0);
        hv[it] = hn[static_cast<size_t>(c) * D + d];
    }
    if (warp < 2) {   // silu(t / hc) then FWHT-128 of each half
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = siluf_(t[warp * 128 + lane * 4 + i] * inv_hc);
        dk::fwht128_warp(v, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) trot[warp * 128 + lane * 4 + i] = v[i];
    }
    __syncthreads();
#pragma unroll
    for (int it = 0; it < IT; ++it) {
        const uint32_t ww[2] = {w[it].x, w[it].y};
        float s = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) s += static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)) * trot[idx0 + j];
        float acc = eff[it] * s;
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
        if (lane == 0) part[(it * 2 + pj) * 4 + c] = sigmoidf_(acc) * hv[it];
    }
    __syncthreads();
    if (threadIdx.x < DPB) {
        float sum = 0.0f;
        for (int cc = 0; cc < 4; ++cc) sum += part[threadIdx.x * 4 + cc];   // fixed order over the branches (hc == 4)
        x[blockIdx.x * DPB + threadIdx.x] = sum / static_cast<float>(hc);
    }
}

#if !defined(STRATA_USE_HIP)
// STRATA_Q4_D_HC (default on, =0 off), one token: norm + rotation + down + inject in ONE kernel (4 warps = the 4 branches).  Every block recomputes the group RMS and the FWHT-128 rotation of the whole 8192-vector in shared
// memory with the very operations of the three-kernel path (the summation order of the 256-thread block of k_hc_norm_rot is emulated; the products h * r * (1 + w) are explicit __fmul_rn / __fadd_rn: the
// compiler would contract them into an FMA and change the last bit, see phaseA-tests/qwen4/decode/hctest.cu), after it has issued every global load up front (weight row, the warp's group of h and of w).
// It writes t (down), raw (inject) and the four group rstd values (rstd_out, read by k_hc_up_mix_r: hn = h * rstd * (1 + w) is formed there, bit-identical to hn).
__global__ void __launch_bounds__(128) k_hc_nd(const int8_t* __restrict__ qa, const float* __restrict__ epa, int rows_a, const int8_t* __restrict__ qb, const float* __restrict__ epb, const float* __restrict__ h,
                                                const float* __restrict__ w, float eps, float* __restrict__ out_a, float* __restrict__ out_b, float* __restrict__ rstd_out) {
    constexpr int D = 2048, K = 8192;
    __shared__ __align__(16) float rot[K];
    __shared__ float part[4];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const bool isb = static_cast<int>(blockIdx.x) >= rows_a;
    const int row = isb ? blockIdx.x - rows_a : blockIdx.x;
    const int8_t* qr = (isb ? qb : qa) + static_cast<size_t>(row) * K;
    const float* er = (isb ? epb : epa) + static_cast<size_t>(row) * (K >> 6);
    const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    uint2 wv[8];
    float ev[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int sb = warp + 4 * i;
        ev[i] = er[sb * 4 + g];
        wv[i] = *reinterpret_cast<const uint2*>(qr + sb * 256 + idx0);
    }
    dk::pdl_trigger();   // STRATA_Q4_D_PDL: k_hc_up_mix_r (launched with the programmatic attribute) may start once every block of this grid is here; it waits for our completion before it reads t / rstd
    const float4* hg4 = reinterpret_cast<const float4*>(h + static_cast<size_t>(warp) * D);
    const float4* wg4 = reinterpret_cast<const float4*>(w + static_cast<size_t>(warp) * D);
    float4 hv[16], nw[16];
#pragma unroll
    for (int sl = 0; sl < 16; ++sl) { hv[sl] = hg4[sl * 32 + lane]; nw[sl] = wg4[sl * 32 + lane]; }
    float* mine = rot + warp * D;
#pragma unroll
    for (int sl = 0; sl < 16; ++sl) *reinterpret_cast<float4*>(mine + sl * 128 + lane * 4) = hv[sl];
    __syncwarp();
    float tot = 0.0f;
#pragma unroll
    for (int vw = 0; vw < 8; ++vw) {
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) { const float v = mine[vw * 32 + lane + 256 * i]; ss += v * v; }
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
        tot += __shfl_sync(0xFFFFFFFFu, ss, 0);
    }
    const float r = rsqrtf(tot / static_cast<float>(D) + eps);
    if (blockIdx.x == 0 && lane == 0) rstd_out[warp] = r;
#pragma unroll
    for (int sl = 0; sl < 16; ++sl) {
        float v[4] = {__fmul_rn(__fmul_rn(hv[sl].x, r), __fadd_rn(1.0f, nw[sl].x)), __fmul_rn(__fmul_rn(hv[sl].y, r), __fadd_rn(1.0f, nw[sl].y)), __fmul_rn(__fmul_rn(hv[sl].z, r), __fadd_rn(1.0f, nw[sl].z)), __fmul_rn(__fmul_rn(hv[sl].w, r), __fadd_rn(1.0f, nw[sl].w))};   // explicit: no contraction
        dk::fwht128_warp(v, lane);
        *reinterpret_cast<float4*>(mine + sl * 128 + lane * 4) = make_float4(v[0], v[1], v[2], v[3]);
    }
    __syncthreads();
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int sb = warp + 4 * i;
        const uint32_t ww[2] = {wv[i].x, wv[i].y};
        float s = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) s += static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)) * rot[sb * 256 + idx0 + j];
        acc += ev[i] * s;
    }
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) part[warp] = acc;
    __syncthreads();
    if (threadIdx.x == 0) (isb ? out_b : out_a)[row] = ((part[0] + part[1]) + part[2]) + part[3];
}

// k_hc_up_mix reading hn as h * rstd * (1 + w) (the same float operations that formed hn), for k_hc_nd
__global__ void __launch_bounds__(256) k_hc_up_mix_r(const float* __restrict__ t_all, const int8_t* __restrict__ qu, const float* __restrict__ epu, const float* __restrict__ h, const float* __restrict__ w,
                                                     const float* __restrict__ rstd, int hc, int D, float inv_hc, float* __restrict__ x_all) {
    __shared__ float trot[256];
    __shared__ float part[8];
    const float* t = t_all;
    float* x = x_all;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int dloc = warp >> 2, c = warp & 3;
    const int d = blockIdx.x * 2 + dloc;
    const int row = c * D + d;
    const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    const float eff = epu[static_cast<size_t>(row) * 4 + g];   // the weight loads first
    const uint2 wq = *reinterpret_cast<const uint2*>(qu + static_cast<size_t>(row) * 256 + idx0);
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    (void)bw::pdl_wait_fenced(wq.x ^ wq.y ^ __float_as_uint(eff));
#else
    dk::pdl_wait();   // t and rstd come from k_hc_nd (the weight loads above do not depend on it)
#endif
    float hnv = 0.0f;
    if (lane == 0) hnv = __fmul_rn(__fmul_rn(h[static_cast<size_t>(c) * D + d], rstd[c]), __fadd_rn(1.0f, w[static_cast<size_t>(c) * D + d]));
    if (warp < 2) {   // silu(t / hc) then FWHT-128 of each half
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = siluf_(t[warp * 128 + lane * 4 + i] * inv_hc);
        dk::fwht128_warp(v, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) trot[warp * 128 + lane * 4 + i] = v[i];
    }
    __syncthreads();
    const uint32_t ww[2] = {wq.x, wq.y};
    float s = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) s += static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)) * trot[idx0 + j];
    float acc = eff * s;
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) part[warp] = sigmoidf_(acc) * hnv;
    __syncthreads();
    if (threadIdx.x < 2) {
        const int dd = blockIdx.x * 2 + threadIdx.x;
        float sum = 0.0f;
        for (int cc = 0; cc < 4; ++cc) sum += part[threadIdx.x * 4 + cc];   // fixed order over the branches (hc == 4)
        x[dd] = sum / static_cast<float>(hc);
    }
}

// k_hc_up_mix_m<DPB> reading hn as h * rstd * (1 + w) (bit-identical to k_hc_up_mix_r), for k_hc_nd when STRATA_Q4_HC_DPB=4 / STRATA_Q4_ARCH=1
template <int DPB>
__global__ void __launch_bounds__(256) k_hc_up_mix_r_m(const float* __restrict__ t_all, const int8_t* __restrict__ qu, const float* __restrict__ epu, const float* __restrict__ h, const float* __restrict__ w,
                                                       const float* __restrict__ rstd, int hc, int D, float inv_hc, float* __restrict__ x_all) {
    constexpr int IT = DPB / 2;
    __shared__ float trot[256];
    __shared__ float part[DPB * 4];
    const float* t = t_all;
    float* x = x_all;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int dloc = warp >> 2, c = warp & 3;
    const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    uint2 wq[IT];
    float eff[IT];
    uint32_t fence_dep = 0u;
#pragma unroll
    for (int it = 0; it < IT; ++it) {
        const int d = blockIdx.x * DPB + it * 2 + dloc;
        const int row = c * D + d;
        eff[it] = epu[static_cast<size_t>(row) * 4 + g];   // issue independent weight loads before pdl_wait
        wq[it] = *reinterpret_cast<const uint2*>(qu + static_cast<size_t>(row) * 256 + idx0);
        fence_dep ^= wq[it].x ^ wq[it].y ^ __float_as_uint(eff[it]);
    }
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    (void)bw::pdl_wait_fenced(fence_dep);
#else
    (void)fence_dep;
    dk::pdl_wait();   // t and rstd come from k_hc_nd (the weight loads above do not depend on it)
#endif
    float hnv[IT];
#pragma unroll
    for (int it = 0; it < IT; ++it) {
        const int d = blockIdx.x * DPB + it * 2 + dloc;
        hnv[it] = lane == 0 ? __fmul_rn(__fmul_rn(h[static_cast<size_t>(c) * D + d], rstd[c]), __fadd_rn(1.0f, w[static_cast<size_t>(c) * D + d])) : 0.0f;
    }
    if (warp < 2) {   // silu(t / hc) then FWHT-128 of each half
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = siluf_(t[warp * 128 + lane * 4 + i] * inv_hc);
        dk::fwht128_warp(v, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) trot[warp * 128 + lane * 4 + i] = v[i];
    }
    __syncthreads();
#pragma unroll
    for (int it = 0; it < IT; ++it) {
        const uint32_t ww[2] = {wq[it].x, wq[it].y};
        float s = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) s += static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)) * trot[idx0 + j];
        float acc = eff[it] * s;
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
        if (lane == 0) part[(it * 2 + dloc) * 4 + c] = sigmoidf_(acc) * hnv[it];
    }
    __syncthreads();
    if (threadIdx.x < DPB) {
        const int dd = blockIdx.x * DPB + threadIdx.x;
        float sum = 0.0f;
        for (int cc = 0; cc < 4; ++cc) sum += part[threadIdx.x * 4 + cc];   // fixed order over the branches (hc == 4)
        x[dd] = sum / static_cast<float>(hc);
    }
}
#endif

// ---- STRATA_Q4_D_S8F=1, one token, cards without packed copies: the same kernels as k_s8_split2 / k_hc_up_mix over the FILE form of the S8_K matrices (262-byte superblocks; see k_s8f_split in q4_gemv.cu)
typedef uint32_t hc_u32_a2_t __attribute__((aligned(2)));
typedef uint64_t hc_u64_a2_t __attribute__((aligned(2)));
__device__ __forceinline__ uint32_t hc_ld32_a2(const uint8_t* p) { return *reinterpret_cast<const hc_u32_a2_t*>(p); }
__device__ __forceinline__ uint64_t hc_ld64_a2(const uint8_t* p) { return *reinterpret_cast<const hc_u64_a2_t*>(p); }
__device__ __forceinline__ float div255_hc_fast(uint32_t u) {
    const float uf = __uint_as_float(u | 0x4B000000u) - 8388608.0f;
    const float rcp = 1.0f / 255.0f;
    const float q = uf * rcp;
    const float r = fmaf(-q, 255.0f, uf);
    return fmaf(r, rcp, q);
}

__device__ __forceinline__ void ld_s8f(const uint8_t* sbp, int g, int idx0, uint32_t ww[2], float& eff) {
#if defined(__GFX11__) || defined(__GFX12__)
    const uint64_t hdr = hc_ld64_a2(sbp);
    const float Dh = __half2float(__ushort_as_half(static_cast<unsigned short>(hdr & 0xFFFFu)));
    eff = Dh * div255_hc_fast(static_cast<uint32_t>((hdr >> (16 + (g << 3))) & 0xFFu));
    const uint64_t w64 = hc_ld64_a2(sbp + 6 + idx0);
    ww[0] = static_cast<uint32_t>(w64);
    ww[1] = static_cast<uint32_t>(w64 >> 32);
#else
    const float Dh = __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(sbp)));
    eff = Dh * div255_hc_fast(sbp[2 + g]);
    const uintptr_t a = reinterpret_cast<uintptr_t>(sbp + 6 + idx0);
    const uint32_t* wp = reinterpret_cast<const uint32_t*>(a & ~static_cast<uintptr_t>(3));
    if (a & 2) {
        const uint32_t w0 = wp[0], w1 = wp[1], w2 = wp[2];
        ww[0] = __funnelshift_r(w0, w1, 16);
        ww[1] = __funnelshift_r(w1, w2, 16);
    } else {
        ww[0] = wp[0];
        ww[1] = wp[1];
    }
#endif
}

__global__ void __launch_bounds__(128) k_s8_split2f(const uint8_t* __restrict__ wa, int rows_a, const uint8_t* __restrict__ wb, int K, const float* __restrict__ x, float* __restrict__ out_a, float* __restrict__ out_b) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const bool isb = static_cast<int>(blockIdx.x) >= rows_a;
    const int row = isb ? blockIdx.x - rows_a : blockIdx.x;
    const int nsb = K >> 8, g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    const uint8_t* wr = (isb ? wb : wa) + static_cast<size_t>(row) * nsb * 262;
    float acc = 0.0f;
#pragma unroll 8
    for (int sb = warp; sb < nsb; sb += 4) {
        uint32_t ww[2];
        float eff;
        ld_s8f(wr + static_cast<size_t>(sb) * 262, g, idx0, ww, eff);
        const float4* xp = reinterpret_cast<const float4*>(x + sb * 256 + idx0);
        const float4 xa = xp[0], xb = xp[1];
        const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
        float s = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) s += static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)) * xs[j];
        acc += eff * s;
    }
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    __shared__ float part[4];
    if (lane == 0) part[warp] = acc;
    __syncthreads();
    if (threadIdx.x == 0) (isb ? out_b : out_a)[row] = ((part[0] + part[1]) + part[2]) + part[3];
}

__global__ void __launch_bounds__(256) k_hc_up_mix_f(const float* __restrict__ t, const uint8_t* __restrict__ wu, const float* __restrict__ hn, int hc, int D, float inv_hc, float* __restrict__ x) {
    __shared__ float trot[256];
    __shared__ float part[8];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (warp < 2) {
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = siluf_(t[warp * 128 + lane * 4 + i] * inv_hc);
        dk::fwht128_warp(v, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) trot[warp * 128 + lane * 4 + i] = v[i];
    }
    __syncthreads();
    const int dloc = warp >> 2, c = warp & 3;
    const int d = blockIdx.x * 2 + dloc;
    const int row = c * D + d;
    const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    uint32_t ww[2];
    float eff;
    ld_s8f(wu + static_cast<size_t>(row) * 262, g, idx0, ww, eff);
    float s = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) s += static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)) * trot[idx0 + j];
    float acc = eff * s;
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) part[warp] = sigmoidf_(acc) * hn[static_cast<size_t>(c) * D + d];
    __syncthreads();
    if (threadIdx.x < 2) {
        const int dd = blockIdx.x * 2 + threadIdx.x;
        float sum = 0.0f;
        for (int cc = 0; cc < 4; ++cc) sum += part[threadIdx.x * 4 + cc];
        x[dd] = sum / static_cast<float>(hc);
    }
}

// ---- STRATA_HALO_Q4 (Strix Halo: no packed copies, hc_read_fused_fn_halo): N = 1..16 tokens over the FILE form.  One row per block of 4 warps (k_s8_split2's layout for every NT): per (row, token)
// the superblocks split over the 4 warps by parity, the same lane sequence, eff * s accumulated in the same order, the same butterfly and the ((p0 + p1) + p2) + p3 combine as k_s8_split2 and
// k_s8_split2_nt (whose per-(row, token) arithmetic is that of k_s8_split2), with the group scale of ld_s8f (= repack_s8's expression): bit-identical to the packed read.
template <int NT>
__global__ void __launch_bounds__(128) k_s8_split2f_halo_n(const uint8_t* __restrict__ wa, int rows_a, const uint8_t* __restrict__ wb, int rows_b, int K, const float* __restrict__ x, float* __restrict__ out_a,
                                                      float* __restrict__ out_b) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const bool isb = static_cast<int>(blockIdx.x) >= rows_a;
    const int row = isb ? blockIdx.x - rows_a : blockIdx.x;
    const int nsb = K >> 8, g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    const uint8_t* wr = (isb ? wb : wa) + static_cast<size_t>(row) * nsb * 262;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
#pragma unroll 4
    for (int sb = warp; sb < nsb; sb += 4) {
        uint32_t ww[2];
        float eff;
        ld_s8f(wr + static_cast<size_t>(sb) * 262, g, idx0, ww, eff);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * K + sb * 256 + idx0);
            const float4 xa = xp[0], xb = xp[1];
            const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
            float s = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) s += static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)) * xs[j];
            acc[t] += eff * s;
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) acc[t] += __shfl_xor_sync(0xFFFFFFFFu, acc[t], off);
    __shared__ float part[4][NT];
#pragma unroll
    for (int t = 0; t < NT; ++t)
        if (lane == 0) part[warp][t] = acc[t];
    __syncthreads();
    for (int t = threadIdx.x; t < NT; t += blockDim.x)
        (isb ? out_b + static_cast<size_t>(t) * rows_b : out_a + static_cast<size_t>(t) * rows_a)[row] = ((part[0][t] + part[1][t]) + part[2][t]) + part[3][t];
}

// the up / mix half of hc_read_fused_fn_halo: k_hc_up_mix_m's layout (DPB output positions per block, grid (D / DPB, N)) over the file form of the up matrix (rank = 256: one superblock per row);
// per position the arithmetic of k_hc_up_mix / k_hc_up_mix_m / k_hc_up_mix_f
template <int DPB>
__global__ void __launch_bounds__(256) k_hc_up_mix_mf(const float* __restrict__ t_all, const uint8_t* __restrict__ wu, const float* __restrict__ hn_all, int hc, int D, float inv_hc,
                                                      float* __restrict__ x_all) {
    constexpr int IT = DPB / 2;
    __shared__ float trot[256];
    __shared__ float part[DPB * 4];
    const int tok = blockIdx.y;
    const float* t = t_all + static_cast<size_t>(tok) * 256;
    const float* hn = hn_all + static_cast<size_t>(tok) * hc * D;
    float* x = x_all + static_cast<size_t>(tok) * D;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int c = warp & 3, pj = warp >> 2;
    const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    uint32_t w[IT][2];
    float eff[IT], hv[IT];
#pragma unroll
    for (int it = 0; it < IT; ++it) {   // the weight rows do not depend on trot: issue their loads before the FWHT
        const int d = blockIdx.x * DPB + it * 2 + pj;
        const int row = c * D + d;
        ld_s8f(wu + static_cast<size_t>(row) * 262, g, idx0, w[it], eff[it]);
        hv[it] = hn[static_cast<size_t>(c) * D + d];
    }
    if (warp < 2) {   // silu(t / hc) then FWHT-128 of each half
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = siluf_(t[warp * 128 + lane * 4 + i] * inv_hc);
        dk::fwht128_warp(v, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) trot[warp * 128 + lane * 4 + i] = v[i];
    }
    __syncthreads();
#pragma unroll
    for (int it = 0; it < IT; ++it) {
        float s = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) s += static_cast<float>(static_cast<int8_t>((w[it][j >> 2] >> (8 * (j & 3))) & 0xFFu)) * trot[idx0 + j];
        float acc = eff[it] * s;
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
        if (lane == 0) part[(it * 2 + pj) * 4 + c] = sigmoidf_(acc) * hv[it];
    }
    __syncthreads();
    if (threadIdx.x < DPB) {
        float sum = 0.0f;
        for (int cc = 0; cc < 4; ++cc) sum += part[threadIdx.x * 4 + cc];   // fixed order over the branches (hc == 4)
        x[blockIdx.x * DPB + threadIdx.x] = sum / static_cast<float>(hc);
    }
}

template <int NT>
void run_split2f_halo_n(const uint8_t* w_down, int rank, const uint8_t* w_inj, int hc, int K, const float* rot, float* t, float* raw, cudaStream_t s) {
    k_s8_split2f_halo_n<NT><<<rank + (w_inj ? hc : 0), 128, 0, s>>>(w_down, rank, w_inj ? w_inj : w_down, hc, K, rot, t, raw);
}

// Tiled variant for N = 17..64 (C32/C64 batched decode under STRATA_HALO_Q4): blockIdx.y covers 16-token tiles in one launch.
__global__ void __launch_bounds__(128) k_s8_split2f_tile16(const uint8_t* __restrict__ wa, int rows_a, const uint8_t* __restrict__ wb, int rows_b, int K, int N, const float* __restrict__ x,
                                                           float* __restrict__ out_a, float* __restrict__ out_b) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const bool isb = static_cast<int>(blockIdx.x) >= rows_a;
    const int row = isb ? blockIdx.x - rows_a : blockIdx.x;
    const int t0 = static_cast<int>(blockIdx.y) * 16;
    const int nt = (N - t0) < 16 ? (N - t0) : 16;
    const int nsb = K >> 8, g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    const uint8_t* wr = (isb ? wb : wa) + static_cast<size_t>(row) * nsb * 262;
    float acc[16];
#pragma unroll
    for (int t = 0; t < 16; ++t) acc[t] = 0.0f;
#pragma unroll 4
    for (int sb = warp; sb < nsb; sb += 4) {
        uint32_t ww[2];
        float eff;
        ld_s8f(wr + static_cast<size_t>(sb) * 262, g, idx0, ww, eff);
#pragma unroll
        for (int t = 0; t < 16; ++t) {
            if (t >= nt) break;
            const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(t0 + t) * K + sb * 256 + idx0);
            const float4 xa = xp[0], xb = xp[1];
            const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
            float s = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) s += static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)) * xs[j];
            acc[t] += eff * s;
        }
    }
#pragma unroll
    for (int t = 0; t < 16; ++t) {
        if (t >= nt) break;
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) acc[t] += __shfl_xor_sync(0xFFFFFFFFu, acc[t], off);
    }
    __shared__ float part[4][16];
#pragma unroll
    for (int t = 0; t < 16; ++t)
        if (lane == 0 && t < nt) part[warp][t] = acc[t];
    __syncthreads();
    for (int t = threadIdx.x; t < nt; t += blockDim.x)
        (isb ? out_b + static_cast<size_t>(t0 + t) * rows_b : out_a + static_cast<size_t>(t0 + t) * rows_a)[row] = ((part[0][t] + part[1][t]) + part[2][t]) + part[3][t];
}

template <int NT>
void run_split2(const int8_t* q_down, const float* e_down, int rank, const int8_t* q_inj, const float* e_inj, int hc, int K, const float* rot, float* t, float* raw, cudaStream_t s) {
    if (q_inj) k_s8_split2<NT><<<rank + hc, 128, 0, s>>>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw);
    else k_s8_split2<NT><<<rank, 128, 0, s>>>(q_down, e_down, rank, q_down, e_down, hc, K, rot, t, raw);
}

#if !defined(STRATA_USE_HIP)
// the same for NT = 2..4 tokens in one block: the up weights of a position are read once for all NT tokens (grid D / 2, no token axis); every token's arithmetic is the one of k_hc_up_mix
template <int NT>
__global__ void __launch_bounds__(256) k_hc_up_mix_n(const float* __restrict__ t_all, const int8_t* __restrict__ qu, const float* __restrict__ epu, const float* __restrict__ hn_all, int hc, int D,
                                                     float inv_hc, float* __restrict__ x_all) {
    __shared__ float trot[NT][256];
    __shared__ float part[NT][8];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (warp < 2) {   // silu(t / hc) then FWHT-128 of each half, per token
#pragma unroll
        for (int tk = 0; tk < NT; ++tk) {
            const float* t = t_all + static_cast<size_t>(tk) * 256;
            float v[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = siluf_(t[warp * 128 + lane * 4 + i] * inv_hc);
            dk::fwht128_warp(v, lane);
#pragma unroll
            for (int i = 0; i < 4; ++i) trot[tk][warp * 128 + lane * 4 + i] = v[i];
        }
    }
    __syncthreads();
    const int dloc = warp >> 2, c = warp & 3;
    const int d = blockIdx.x * 2 + dloc;
    const int row = c * D + d;
    const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    const float eff = epu[static_cast<size_t>(row) * 4 + g];
    const uint2 w = *reinterpret_cast<const uint2*>(qu + static_cast<size_t>(row) * 256 + idx0);
    const uint32_t ww[2] = {w.x, w.y};
#pragma unroll
    for (int tk = 0; tk < NT; ++tk) {
        float s = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) s += static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)) * trot[tk][idx0 + j];
        float acc = eff * s;
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
        if (lane == 0) part[tk][warp] = sigmoidf_(acc) * hn_all[static_cast<size_t>(tk) * hc * D + static_cast<size_t>(c) * D + d];
    }
    __syncthreads();
    if (threadIdx.x < 2 * NT) {
        const int tk = threadIdx.x >> 1, dd = blockIdx.x * 2 + (threadIdx.x & 1);
        float sum = 0.0f;
        for (int cc = 0; cc < 4; ++cc) sum += part[tk][(threadIdx.x & 1) * 4 + cc];   // fixed order over the branches (hc == 4)
        x_all[static_cast<size_t>(tk) * D + dd] = sum / static_cast<float>(hc);
    }
}
#endif

}  // namespace

bool hc_fused_ok(int hc, int D, int rank, int K, int N) { return hc == 4 && D == 2048 && rank == 256 && K == hc * D && N >= 1 && N <= 16; }   // 5..8 rows run as NT = 8, 9..16 as NT = 16 (rows beyond N are scratch: the buffers hold max_tokens >= 16 rows)

void hc_read_fused(const float* h, const float* norm_w, const int8_t* q_down, const float* e_down, const int8_t* q_up, const float* e_up, const int8_t* q_inj, const float* e_inj, int hc, int D, int rank,
                   float eps, int N, float* hn, float* rot, float* t, float* raw, float* x, cudaStream_t s) {
#if !defined(STRATA_USE_HIP)
    // default on, except on a card below sm_75: on a V100 the one-kernel form is 4.7 % slower than the three launches (Compact plain decode 88.9 against 93.1 tok/s, same ids);
    // STRATA_Q4_D_HC=1 forces it on there, =0 off everywhere
    static const bool nd = [] {
        const char* e = std::getenv("STRATA_Q4_D_HC");
        if (e && e[0] == '0') return false;
        if (e && e[0] == '1') return true;
        int dev = 0, major = 0, minor = 0;
        if (cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess)
            return major * 10 + minor >= 75;
        (void) cudaGetLastError();
        return true;
    }();
    if (nd && N == 1 && hc == 4 && D == 2048 && rank == 256) {   // two launches instead of three (hn holds the four group rstd values)
        static const int dpb = strata::core::q4_arch_int("STRATA_Q4_HC_DPB", 2, 4);
        k_hc_nd<<<rank + (q_inj ? hc : 0), 128, 0, s>>>(q_down, e_down, rank, q_inj ? q_inj : q_down, q_inj ? e_inj : e_down, h, norm_w, eps, t, raw, hn);
        if (dpb == 4) strata::ling32::gpu::launch_pdl(k_hc_up_mix_r_m<4>, dim3(D / 4), dim3(256), 0, s, t, q_up, e_up, h, norm_w, hn, hc, D, 1.0f / static_cast<float>(hc), x);
        else strata::ling32::gpu::launch_pdl(k_hc_up_mix_r, dim3(D / 2), dim3(256), 0, s, t, q_up, e_up, h, norm_w, hn, hc, D, 1.0f / static_cast<float>(hc), x);   // programmatic launch when STRATA_Q4_D_PDL is on (sm_90+), a plain launch otherwise
        return;
    }
#endif
    k_hc_norm_rot<<<dim3(hc, N), 256, 0, s>>>(h, norm_w, hc, D, eps, hn, rot);
    const int K = hc * D;
    for (int t0 = 0; t0 < N; t0 += 4) {
        const int nb = (N - t0 < 4) ? (N - t0) : 4;
        const float* rb = rot + static_cast<size_t>(t0) * K;
        float* tb = t + static_cast<size_t>(t0) * rank;
        float* rawb = raw + static_cast<size_t>(t0) * hc;
        switch (nb) {
            case 1: run_split2<1>(q_down, e_down, rank, q_inj, e_inj, hc, K, rb, tb, rawb, s); break;
            case 2: run_split2<2>(q_down, e_down, rank, q_inj, e_inj, hc, K, rb, tb, rawb, s); break;
            case 3: run_split2<3>(q_down, e_down, rank, q_inj, e_inj, hc, K, rb, tb, rawb, s); break;
            default: run_split2<4>(q_down, e_down, rank, q_inj, e_inj, hc, K, rb, tb, rawb, s); break;
        }
    }
    const float inv_hc = 1.0f / static_cast<float>(hc);
#if defined(STRATA_USE_HIP)
    if (D % 4 == 0) {
        k_hc_up_mix_m<4><<<dim3(D / 4, N), 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x);
        return;
    }
    k_hc_up_mix<<<dim3(D / 2, N), 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x);
#else
    static const int cuda_dpb = strata::core::q4_arch_int("STRATA_Q4_HC_DPB", 2, 4);
    if (cuda_dpb == 4 && N == 1 && D % 4 == 0) {
        k_hc_up_mix_m<4><<<dim3(D / 4, 1), 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x);
        return;
    }
    switch (N) {
        case 1: k_hc_up_mix<<<dim3(D / 2, 1), 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x); break;
        case 2: k_hc_up_mix_n<2><<<D / 2, 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x); break;
        case 3: k_hc_up_mix_n<3><<<D / 2, 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x); break;
        case 4: k_hc_up_mix_n<4><<<D / 2, 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x); break;
        case 5: k_hc_up_mix_n<5><<<D / 2, 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x); break;
        case 6: k_hc_up_mix_n<6><<<D / 2, 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x); break;
        case 7: k_hc_up_mix_n<7><<<D / 2, 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x); break;
        case 8: k_hc_up_mix_n<8><<<D / 2, 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x); break;
        case 9: k_hc_up_mix_n<9><<<D / 2, 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x); break;
        case 10: k_hc_up_mix_n<10><<<D / 2, 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x); break;
        case 11: k_hc_up_mix_n<11><<<D / 2, 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x); break;
        case 12: k_hc_up_mix_n<12><<<D / 2, 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x); break;
        case 13: k_hc_up_mix_n<13><<<D / 2, 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x); break;
        case 14: k_hc_up_mix_n<14><<<D / 2, 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x); break;
        case 15: k_hc_up_mix_n<15><<<D / 2, 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x); break;
        case 16: k_hc_up_mix_n<16><<<D / 2, 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x); break;
        default: k_hc_up_mix_n<16><<<D / 2, 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x); break;
    }
#endif
}

void hc_read_fused_f(const float* h, const float* norm_w, const uint8_t* w_down, const uint8_t* w_up, const uint8_t* w_inj, int hc, int D, int rank, float eps, float* hn, float* rot, float* t, float* raw,
                     float* x, cudaStream_t s) {
    k_hc_norm_rot<<<dim3(hc, 1), 256, 0, s>>>(h, norm_w, hc, D, eps, hn, rot);
    const int K = hc * D;
    k_s8_split2f<<<rank + (w_inj ? hc : 0), 128, 0, s>>>(w_down, rank, w_inj ? w_inj : w_down, K, rot, t, raw);
    k_hc_up_mix_f<<<D / 2, 256, 0, s>>>(t, w_up, hn, hc, D, 1.0f / static_cast<float>(hc), x);
}
bool hc_fused_ok_halo(int hc, int D, int rank, int K, int N) { return hc == 4 && D == 2048 && rank == 256 && K == hc * D && N >= 1 && N <= 64; }

namespace {

__device__ __forceinline__ int hc_dp4a(int a, int b, int c) {
#if defined(STRATA_USE_HIP) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610)
    return __dp4a(a, b, c);
#else
    int r = c;
    r += static_cast<int>(static_cast<int8_t>(a)) * static_cast<int>(static_cast<int8_t>(b));
    r += static_cast<int>(static_cast<int8_t>(a >> 8)) * static_cast<int>(static_cast<int8_t>(b >> 8));
    r += static_cast<int>(static_cast<int8_t>(a >> 16)) * static_cast<int>(static_cast<int8_t>(b >> 16));
    r += static_cast<int>(static_cast<int8_t>(a >> 24)) * static_cast<int>(static_cast<int8_t>(b >> 24));
    return r;
#endif
}

__device__ __forceinline__ float div255_hc(uint32_t u) {
    const float uf = __uint_as_float(u | 0x4B000000u) - 8388608.0f;
    const float rcp = 1.0f / 255.0f;
    const float q = uf * rcp;
    const float r = fmaf(-q, 255.0f, uf);
    return fmaf(r, rcp, q);
}

// ---- STRATA_HALO_Q4 Stage 3 (EXACT & FAST, 0.0-ULP bit-identical to k_hc_up_mix_mf<4>):
// Reads w_up ONCE per (d, c) and reuses across NT tokens in the tile (eliminates (N - 1) * 173.8 MB redundant w_up traffic per verify window / batch).
template <int DPB, int NT>
__global__ void __launch_bounds__(256) k_hc_up_mix_mfn(const float* __restrict__ t_all, const uint8_t* __restrict__ wu, const float* __restrict__ hn_all, int hc, int D, int N, float inv_hc,
                                                       float* __restrict__ x_all) {
    constexpr int IT = DPB / 2;
    __shared__ float trot[NT][256];
    __shared__ float part[NT][DPB * 4];
    const int t0 = static_cast<int>(blockIdx.y) * NT;
    const int nt = (N - t0) < NT ? (N - t0) : NT;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int c = warp & 3, pj = warp >> 2;
    const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    uint32_t w[IT][2];
    float eff[IT];
#pragma unroll
    for (int it = 0; it < IT; ++it) {
        const int d = blockIdx.x * DPB + it * 2 + pj;
        const int row = c * D + d;
        ld_s8f(wu + static_cast<size_t>(row) * 262, g, idx0, w[it], eff[it]);
    }
    for (int h = warp; h < 2 * nt; h += 8) {
        const int tk = h >> 1, half = h & 1;
        const float* t = t_all + static_cast<size_t>(t0 + tk) * 256;
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = siluf_(t[half * 128 + lane * 4 + i] * inv_hc);
        dk::fwht128_warp(v, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) trot[tk][half * 128 + lane * 4 + i] = v[i];
    }
    __syncthreads();
#pragma unroll
    for (int tk = 0; tk < NT; ++tk) {
        if (NT > 8 && tk >= nt) break;
        const float* hn = hn_all + static_cast<size_t>(t0 + tk) * hc * D;
#pragma unroll
        for (int it = 0; it < IT; ++it) {
            const int d = blockIdx.x * DPB + it * 2 + pj;
            float s = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) s += static_cast<float>(static_cast<int8_t>((w[it][j >> 2] >> (8 * (j & 3))) & 0xFFu)) * trot[tk][idx0 + j];
            float acc = eff[it] * s;
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
            if (lane == 0) part[tk][(it * 2 + pj) * 4 + c] = sigmoidf_(acc) * hn[static_cast<size_t>(c) * D + d];
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < nt * DPB; i += blockDim.x) {
        const int tk = i / DPB, dloc = i % DPB;
        float sum = 0.0f;
        for (int cc = 0; cc < 4; ++cc) sum += part[tk][dloc * 4 + cc];
        x_all[static_cast<size_t>(t0 + tk) * D + blockIdx.x * DPB + dloc] = sum / static_cast<float>(hc);
    }
}

// Single-barrier warp-per-d exact up_mix (DPB = 32 -> 64 blocks instead of 512, 0 second barrier, prefetches all 4 branches, bit-identical to k_hc_up_mix_mf).
template <int DPB, int NT>
__global__ void __launch_bounds__(256) k_hc_up_mix_exact_n(const float* __restrict__ t_all, const uint8_t* __restrict__ wu, const float* __restrict__ hn_all, int hc, int D, int N, float inv_hc,
                                                           float* __restrict__ x_all) {
    __shared__ float trot[NT][256];
    const int t0 = static_cast<int>(blockIdx.y) * NT;
    const int nt = (N - t0) < NT ? (N - t0) : NT;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    for (int h = warp; h < 2 * nt; h += 8) {
        const int tk = h >> 1, half = h & 1;
        const float* t = t_all + static_cast<size_t>(t0 + tk) * 256;
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = siluf_(t[half * 128 + lane * 4 + i] * inv_hc);
        dk::fwht128_warp(v, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) trot[tk][half * 128 + lane * 4 + i] = v[i];
    }
    __syncthreads();
#pragma unroll 1
    for (int it = 0; it < DPB / 8; ++it) {
        const int d = static_cast<int>(blockIdx.x) * DPB + it * 8 + warp;
        uint32_t ww[4][2];
        float eff[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) ld_s8f(wu + static_cast<size_t>(c * D + d) * 262, g, idx0, ww[c], eff[c]);
        float sum[NT];
#pragma unroll
        for (int tk = 0; tk < NT; ++tk) sum[tk] = 0.0f;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
#pragma unroll
            for (int tk = 0; tk < NT; ++tk) {
                if (NT > 8 && tk >= nt) break;
                float s = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) s += static_cast<float>(static_cast<int8_t>((ww[c][j >> 2] >> (8 * (j & 3))) & 0xFFu)) * trot[tk][idx0 + j];
                float acc = eff[c] * s;
#pragma unroll
                for (int off = 16; off >= 1; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
                if (lane == 0) sum[tk] = __fadd_rn(sum[tk], __fmul_rn(sigmoidf_(acc), hn_all[static_cast<size_t>(t0 + tk) * hc * D + static_cast<size_t>(c) * D + d]));
            }
        }
        if (lane == 0) {
#pragma unroll
            for (int tk = 0; tk < NT; ++tk)
                if (NT <= 8 || tk < nt) x_all[static_cast<size_t>(t0 + tk) * D + d] = sum[tk] / static_cast<float>(hc);
        }
    }
}

// Single-barrier Q8_1 v_dot4 up_mix (FAST): quantizes trot[NT][256] once in LDS, preloads trot_q8 in registers (NT<=8),
// prefetches all 4 branches + pre-issues hn[4] across lanes 0..nt-1, uses gfx11 DPP group-8 reduction & parallel-token sigmoid/store!
template <int DPB, int NT>
__global__ void __launch_bounds__(256) k_hc_up_mix_q8_n(const float* __restrict__ t_all, const uint8_t* __restrict__ wu, const float* __restrict__ hn_all, int hc, int D, int N, float inv_hc,
                                                        float* __restrict__ x_all) {
    __shared__ strata::ling32::gpu::Q8Blk trot_q8[NT][4];
    const int t0 = static_cast<int>(blockIdx.y) * NT;
    const int nt = (N - t0) < NT ? (N - t0) : NT;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int hw = lane >> 4, hl = lane & 15;
    for (int h = warp; h < 2 * nt; h += 8) {
        const int tk = h >> 1, half = h & 1;
        const float* t = t_all + static_cast<size_t>(t0 + tk) * 256;
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = hc_fast_silu(t[half * 128 + lane * 4 + i] * inv_hc);
        dk::fwht128_warp(v, lane);
        float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
        for (int off = 8; off >= 1; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
        const float d = am * (1.0f / 127.0f);
        const float inv = am > 0.0f ? (127.0f / am) : 0.0f;
        const int q0 = max(-127, min(127, __float2int_rn(v[0] * inv)));
        const int q1 = max(-127, min(127, __float2int_rn(v[1] * inv)));
        const int q2 = max(-127, min(127, __float2int_rn(v[2] * inv)));
        const int q3 = max(-127, min(127, __float2int_rn(v[3] * inv)));
        const uint32_t pack = (static_cast<uint32_t>(q0 & 0xFF)) | (static_cast<uint32_t>(q1 & 0xFF) << 8) |
                              (static_cast<uint32_t>(q2 & 0xFF) << 16) | (static_cast<uint32_t>(q3 & 0xFF) << 24);
        strata::ling32::gpu::Q8Blk& ob = trot_q8[tk][half * 2 + hw];
        *reinterpret_cast<uint32_t*>(ob.qs + hl * 4) = pack;
        if (hl == 0) ob.d = d;
    }
    __syncthreads();
    const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8, l8 = (lane & 7) * 8;
    int2 xq_reg[NT <= 8 ? NT : 1];
    float xd_reg[NT <= 8 ? NT : 1];
    if constexpr (NT <= 8) {
#pragma unroll
        for (int tk = 0; tk < NT; ++tk) {
            const strata::ling32::gpu::Q8Blk& xb = trot_q8[tk][g];
            xq_reg[tk] = *reinterpret_cast<const int2*>(xb.qs + l8);
            xd_reg[tk] = xb.d;
        }
    }
#pragma unroll 1
    for (int it = 0; it < DPB / 8; ++it) {
        const int d = static_cast<int>(blockIdx.x) * DPB + it * 8 + warp;
        float my_hn[4];
        if (lane < nt) {
            const float* hnp = hn_all + static_cast<size_t>(t0 + lane) * hc * D + d;
            my_hn[0] = hnp[0 * D];
            my_hn[1] = hnp[1 * D];
            my_hn[2] = hnp[2 * D];
            my_hn[3] = hnp[3 * D];
        }
        uint32_t ww[4][2];
        float eff[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) ld_s8f(wu + static_cast<size_t>(c * D + d) * 262, g, idx0, ww[c], eff[c]);
        float my_sum = 0.0f;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            float my_u = 0.0f;
#pragma unroll
            for (int tk = 0; tk < NT; ++tk) {
                if (NT > 8 && tk >= nt) break;
                int2 x01;
                float xd;
                if constexpr (NT <= 8) {
                    x01 = xq_reg[tk];
                    xd = xd_reg[tk];
                } else {
                    const strata::ling32::gpu::Q8Blk& xb = trot_q8[tk][g];
                    x01 = *reinterpret_cast<const int2*>(xb.qs + l8);
                    xd = xb.d;
                }
                int isum = hc_dp4a(static_cast<int>(ww[c][0]), x01.x, 0);
                isum = hc_dp4a(static_cast<int>(ww[c][1]), x01.y, isum);
                const float u = hc_readfirstlane_f32(hc_dpp_reduce_g8_lane0(isum, eff[c] * xd));
                if (lane == tk) my_u = u;
            }
            if (lane < nt) my_sum = fmaf(hc_fast_sig(my_u), my_hn[c], my_sum);
        }
        if (lane < nt) x_all[static_cast<size_t>(t0 + lane) * D + d] = my_sum * inv_hc;
    }
}

void launch_hc_up_mfn(const float* t, const uint8_t* w_up, const float* hn, int hc, int D, int N, float inv_hc, float* x, cudaStream_t s) {
#if defined(STRATA_USE_HIP)
    if (halo_q4_is_gfx1103() && (D & 31) == 0 && hc == 4) {
        constexpr int kDpb = 32;
        switch (N) {
            case 1: k_hc_up_mix_exact_n<kDpb, 1><<<dim3(D / kDpb, 1), 256, 0, s>>>(t, w_up, hn, hc, D, 1, inv_hc, x); return;
            case 2: k_hc_up_mix_exact_n<kDpb, 2><<<dim3(D / kDpb, 1), 256, 0, s>>>(t, w_up, hn, hc, D, 2, inv_hc, x); return;
            case 3: k_hc_up_mix_exact_n<kDpb, 3><<<dim3(D / kDpb, 1), 256, 0, s>>>(t, w_up, hn, hc, D, 3, inv_hc, x); return;
            case 4: k_hc_up_mix_exact_n<kDpb, 4><<<dim3(D / kDpb, 1), 256, 0, s>>>(t, w_up, hn, hc, D, 4, inv_hc, x); return;
            case 5: k_hc_up_mix_exact_n<kDpb, 5><<<dim3(D / kDpb, 1), 256, 0, s>>>(t, w_up, hn, hc, D, 5, inv_hc, x); return;
            case 6: k_hc_up_mix_exact_n<kDpb, 6><<<dim3(D / kDpb, 1), 256, 0, s>>>(t, w_up, hn, hc, D, 6, inv_hc, x); return;
            case 7: k_hc_up_mix_exact_n<kDpb, 7><<<dim3(D / kDpb, 1), 256, 0, s>>>(t, w_up, hn, hc, D, 7, inv_hc, x); return;
            case 8: k_hc_up_mix_exact_n<kDpb, 8><<<dim3(D / kDpb, 1), 256, 0, s>>>(t, w_up, hn, hc, D, 8, inv_hc, x); return;
            default: k_hc_up_mix_exact_n<kDpb, 16><<<dim3(D / kDpb, (N + 15) / 16), 256, 0, s>>>(t, w_up, hn, hc, D, N, inv_hc, x); return;
        }
    }
#endif
    switch (N) {
        case 1: k_hc_up_mix_mf<4><<<dim3(D / 4, 1), 256, 0, s>>>(t, w_up, hn, hc, D, inv_hc, x); break;
        case 2: k_hc_up_mix_mfn<4, 2><<<dim3(D / 4, 1), 256, 0, s>>>(t, w_up, hn, hc, D, N, inv_hc, x); break;
        case 3: k_hc_up_mix_mfn<4, 3><<<dim3(D / 4, 1), 256, 0, s>>>(t, w_up, hn, hc, D, N, inv_hc, x); break;
        case 4: k_hc_up_mix_mfn<4, 4><<<dim3(D / 4, 1), 256, 0, s>>>(t, w_up, hn, hc, D, N, inv_hc, x); break;
        case 5: k_hc_up_mix_mfn<4, 5><<<dim3(D / 4, 1), 256, 0, s>>>(t, w_up, hn, hc, D, N, inv_hc, x); break;
        case 6: k_hc_up_mix_mfn<4, 6><<<dim3(D / 4, 1), 256, 0, s>>>(t, w_up, hn, hc, D, N, inv_hc, x); break;
        case 7: k_hc_up_mix_mfn<4, 7><<<dim3(D / 4, 1), 256, 0, s>>>(t, w_up, hn, hc, D, N, inv_hc, x); break;
        case 8: k_hc_up_mix_mfn<4, 8><<<dim3(D / 4, 1), 256, 0, s>>>(t, w_up, hn, hc, D, N, inv_hc, x); break;
        default: k_hc_up_mix_mfn<4, 16><<<dim3(D / 4, (N + 15) / 16), 256, 0, s>>>(t, w_up, hn, hc, D, N, inv_hc, x); break;
    }
}

void launch_hc_up_q8(const float* t, const uint8_t* w_up, const float* hn, int hc, int D, int N, float inv_hc, float* x, cudaStream_t s) {
#if defined(STRATA_USE_HIP)
    if (halo_q4_is_gfx1103() && (D & 31) == 0 && hc == 4) {
        constexpr int kDpb = 32;
        switch (N) {
            case 1: k_hc_up_mix_q8_n<kDpb, 1><<<dim3(D / kDpb, 1), 256, 0, s>>>(t, w_up, hn, hc, D, 1, inv_hc, x); return;
            case 2: k_hc_up_mix_q8_n<kDpb, 2><<<dim3(D / kDpb, 1), 256, 0, s>>>(t, w_up, hn, hc, D, 2, inv_hc, x); return;
            case 3: k_hc_up_mix_q8_n<kDpb, 3><<<dim3(D / kDpb, 1), 256, 0, s>>>(t, w_up, hn, hc, D, 3, inv_hc, x); return;
            case 4: k_hc_up_mix_q8_n<kDpb, 4><<<dim3(D / kDpb, 1), 256, 0, s>>>(t, w_up, hn, hc, D, 4, inv_hc, x); return;
            case 5: k_hc_up_mix_q8_n<kDpb, 5><<<dim3(D / kDpb, 1), 256, 0, s>>>(t, w_up, hn, hc, D, 5, inv_hc, x); return;
            case 6: k_hc_up_mix_q8_n<kDpb, 6><<<dim3(D / kDpb, 1), 256, 0, s>>>(t, w_up, hn, hc, D, 6, inv_hc, x); return;
            case 7: k_hc_up_mix_q8_n<kDpb, 7><<<dim3(D / kDpb, 1), 256, 0, s>>>(t, w_up, hn, hc, D, 7, inv_hc, x); return;
            case 8: k_hc_up_mix_q8_n<kDpb, 8><<<dim3(D / kDpb, 1), 256, 0, s>>>(t, w_up, hn, hc, D, 8, inv_hc, x); return;
            default: k_hc_up_mix_q8_n<kDpb, 16><<<dim3(D / kDpb, (N + 15) / 16), 256, 0, s>>>(t, w_up, hn, hc, D, N, inv_hc, x); return;
        }
    }
#endif
    launch_hc_up_mfn(t, w_up, hn, hc, D, N, inv_hc, x, s);
}

// ---- STRATA_HALO_Q4 Stage 3 (FAST only): Q8_1 fused HC read (fuses optional hc_inject + Q8Blk quantization into k_hc_norm_rot -> v_dot4 down/inject)
// Single float4 read of h kept in registers (2 float4s/thread for D=2048 -> eliminates 2nd h DRAM read!).
template <bool FUSE_INJ>
__global__ void __launch_bounds__(256) k_hc_norm_rot_q8_t(float* __restrict__ h, const float* __restrict__ y_prev, const float* __restrict__ raw_prev,
                                                          const float* __restrict__ w, int hc, int D, float eps, float* __restrict__ hn,
                                                          strata::ling32::gpu::Q8Blk* __restrict__ rot_q8) {
    __shared__ float sh[8];
    __shared__ float tile[2048];
    const int c = static_cast<int>(blockIdx.x);
    const int tok = static_cast<int>(blockIdx.y);
    const size_t base = (static_cast<size_t>(tok) * hc + c) * D;
    const size_t wb = static_cast<size_t>(c) * D;
    float4* h4 = reinterpret_cast<float4*>(h + base);
    const float4* w4 = reinterpret_cast<const float4*>(w + wb);
    float4* hn4 = reinterpret_cast<float4*>(hn + base);
    float4* t4 = reinterpret_cast<float4*>(tile);
    const int tid = static_cast<int>(threadIdx.x);
    float4 hv0 = h4[tid];
    float4 hv1 = h4[tid + 256];
    if constexpr (FUSE_INJ) {
        const float wgt = 2.0f * sigmoidf_(raw_prev[static_cast<size_t>(tok) * hc + c] / static_cast<float>(hc));
        const float4* y4 = reinterpret_cast<const float4*>(y_prev + static_cast<size_t>(tok) * D);
        const float4 y0 = y4[tid], y1 = y4[tid + 256];
        hv0 = make_float4(hv0.x + y0.x * wgt, hv0.y + y0.y * wgt, hv0.z + y0.z * wgt, hv0.w + y0.w * wgt);
        hv1 = make_float4(hv1.x + y1.x * wgt, hv1.y + y1.y * wgt, hv1.z + y1.z * wgt, hv1.w + y1.w * wgt);
        h4[tid] = hv0;
        h4[tid + 256] = hv1;
    }
    float ss = (hv0.x * hv0.x + hv0.y * hv0.y) + (hv0.z * hv0.z + hv0.w * hv0.w) +
               (hv1.x * hv1.x + hv1.y * hv1.y) + (hv1.z * hv1.z + hv1.w * hv1.w);
    const int warp = tid >> 5, lane = tid & 31;
    ss = hc_dpp_reduce_f32_lane0(ss);
    if (lane == 0) sh[warp] = ss;
    __syncthreads();
    const float tot = ((sh[0] + sh[1]) + (sh[2] + sh[3])) + ((sh[4] + sh[5]) + (sh[6] + sh[7]));
    const float r = rsqrtf(tot / static_cast<float>(D) + eps);
    {
        const float4 wv0 = w4[tid], wv1 = w4[tid + 256];
        const float4 o0 = make_float4(hv0.x * r * (1.0f + wv0.x), hv0.y * r * (1.0f + wv0.y), hv0.z * r * (1.0f + wv0.z), hv0.w * r * (1.0f + wv0.w));
        const float4 o1 = make_float4(hv1.x * r * (1.0f + wv1.x), hv1.y * r * (1.0f + wv1.y), hv1.z * r * (1.0f + wv1.z), hv1.w * r * (1.0f + wv1.w));
        hn4[tid] = o0;
        hn4[tid + 256] = o1;
        t4[tid] = o0;
        t4[tid + 256] = o1;
    }
    __syncthreads();
    const int hw = lane >> 4, hl = lane & 15;
    for (int sl = warp; sl < D / 128; sl += 8) {
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = tile[sl * 128 + lane * 4 + i];
        dk::fwht128_warp(v, lane);
        float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
        for (int off = 8; off >= 1; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
        const float d = am * (1.0f / 127.0f);
        const float inv = am > 0.0f ? (127.0f / am) : 0.0f;
        const int q0 = max(-127, min(127, __float2int_rn(v[0] * inv)));
        const int q1 = max(-127, min(127, __float2int_rn(v[1] * inv)));
        const int q2 = max(-127, min(127, __float2int_rn(v[2] * inv)));
        const int q3 = max(-127, min(127, __float2int_rn(v[3] * inv)));
        int qsum = q0 + q1 + q2 + q3;
#pragma unroll
        for (int off = 8; off >= 1; off >>= 1) qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, off);
        strata::ling32::gpu::Q8Blk& ob = rot_q8[(base + static_cast<size_t>(sl) * 128) / 64 + hw];
        const uint32_t pack = (static_cast<uint32_t>(q0 & 0xFF)) | (static_cast<uint32_t>(q1 & 0xFF) << 8) |
                              (static_cast<uint32_t>(q2 & 0xFF) << 16) | (static_cast<uint32_t>(q3 & 0xFF) << 24);
        *reinterpret_cast<uint32_t*>(ob.qs + hl * 4) = pack;
        if (hl == 0) { ob.d = d; ob.s = d * static_cast<float>(qsum); }
    }
}

// Barrier-free WPR=1 split2f Q8 GEMV for N=1..8 (4 rows/block -> 65 blocks, ZERO LDS, ZERO __syncthreads(), L1-friendly xq sharing across 4 lockstep warps!).
template <int NT>
__global__ void __launch_bounds__(128) k_s8_split2f_q8_wpr1(const uint8_t* __restrict__ wa, int rows_a, const uint8_t* __restrict__ wb, int rows_b, int K,
                                                            const strata::ling32::gpu::Q8Blk* __restrict__ xq, float* __restrict__ out_a, float* __restrict__ out_b) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int grow = static_cast<int>(blockIdx.x) * 4 + warp;
    if (grow >= rows_a + rows_b) return;
    const bool isb = grow >= rows_a;
    const int row = isb ? grow - rows_a : grow;
    const int nsb = K >> 8, ngr = K >> 6, g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8, l8 = (lane & 7) * 8;
    const uint8_t* wr = (isb ? wb : wa) + static_cast<size_t>(row) * nsb * 262;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
#pragma unroll 1
    for (int sb = 0; sb < nsb; ++sb) {
        uint32_t ww[2];
        float eff;
        ld_s8f(wr + static_cast<size_t>(sb) * 262, g, idx0, ww, eff);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const strata::ling32::gpu::Q8Blk& xb = xq[static_cast<size_t>(t) * ngr + sb * 4 + g];
            const int2 x01 = *reinterpret_cast<const int2*>(xb.qs + l8);
            int isum = hc_dp4a(static_cast<int>(ww[0]), x01.x, 0);
            isum = hc_dp4a(static_cast<int>(ww[1]), x01.y, isum);
            acc[t] = fmaf(eff * xb.d, static_cast<float>(isum), acc[t]);
        }
    }
    float my_v = 0.0f;
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const float s = hc_readfirstlane_f32(hc_dpp_reduce_f32_lane0(acc[t]));
        if (lane == t) my_v = s;
    }
    if (lane < NT) (isb ? out_b + static_cast<size_t>(lane) * rows_b : out_a + static_cast<size_t>(lane) * rows_a)[row] = my_v;
}

// WPR=2, RB=2 split2f Q8 GEMV for N=7..8 and tiled N>8 (2x xq register reuse avoids L1 thrash when NT*xq > 64 KB!).
// Grid: dim3((rows_a + rows_b + 3) / 4, (N + NT - 1) / NT), Block: 128 (2 row-pairs x 2 K-halves = 4 rows/block).
template <int NT>
__global__ void __launch_bounds__(128) k_s8_split2f_q8_wpr2_rb2(const uint8_t* __restrict__ wa, int rows_a, const uint8_t* __restrict__ wb, int rows_b, int K, int N,
                                                                const strata::ling32::gpu::Q8Blk* __restrict__ xq, float* __restrict__ out_a, float* __restrict__ out_b) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int part = warp & 1, pair = warp >> 1;
    const int grow0 = (static_cast<int>(blockIdx.x) * 2 + pair) * 2;
    const int total_rows = rows_a + rows_b;
    const bool valid0 = grow0 < total_rows;
    const bool isb0 = grow0 >= rows_a;
    const int row0 = isb0 ? grow0 - rows_a : grow0;
    const int lim0 = isb0 ? rows_b : rows_a;
    const bool valid1 = valid0 && (row0 + 1 < lim0);
    const int t0 = static_cast<int>(blockIdx.y) * NT;
    const int nt = (N - t0) < NT ? (N - t0) : NT;
    const int nsb = K >> 8, ngr = K >> 6, g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8, l8 = (lane & 7) * 8;
    const uint8_t* wr0 = valid0 ? ((isb0 ? wb : wa) + static_cast<size_t>(row0) * nsb * 262) : wa;
    const uint8_t* wr1 = valid1 ? (wr0 + static_cast<size_t>(nsb) * 262) : wr0;
    float acc0[NT], acc1[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }
    if (valid0) {
#pragma unroll 1
        for (int sb = part; sb < nsb; sb += 2) {
            uint32_t w0[2], w1[2];
            float e0, e1;
            ld_s8f(wr0 + static_cast<size_t>(sb) * 262, g, idx0, w0, e0);
            ld_s8f(wr1 + static_cast<size_t>(sb) * 262, g, idx0, w1, e1);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (t >= nt) break;
                const strata::ling32::gpu::Q8Blk& xb = xq[static_cast<size_t>(t0 + t) * ngr + sb * 4 + g];
                const int2 x01 = *reinterpret_cast<const int2*>(xb.qs + l8);
                const float xd = xb.d;
                int i0 = hc_dp4a(static_cast<int>(w0[0]), x01.x, 0);
                i0 = hc_dp4a(static_cast<int>(w0[1]), x01.y, i0);
                int i1 = hc_dp4a(static_cast<int>(w1[0]), x01.x, 0);
                i1 = hc_dp4a(static_cast<int>(w1[1]), x01.y, i1);
                acc0[t] = fmaf(e0 * xd, static_cast<float>(i0), acc0[t]);
                acc1[t] = fmaf(e1 * xd, static_cast<float>(i1), acc1[t]);
            }
        }
    }
    __shared__ float psum[2][2][2][NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        if (t >= nt) break;
        const float s0 = hc_dpp_reduce_f32_lane0(acc0[t]);
        const float s1 = hc_dpp_reduce_f32_lane0(acc1[t]);
        if (lane == 0) {
            psum[pair][part][0][t] = s0;
            psum[pair][part][1][t] = s1;
        }
    }
    __syncthreads();
    if (part == 0 && valid0 && lane < nt) {
        float* dst = (isb0 ? out_b + static_cast<size_t>(t0 + lane) * rows_b : out_a + static_cast<size_t>(t0 + lane) * rows_a) + row0;
        dst[0] = psum[pair][0][0][lane] + psum[pair][1][0][lane];
        if (valid1) dst[1] = psum[pair][0][1][lane] + psum[pair][1][1][lane];
    }
}

template <int NT>
void run_split2f_q8_n(const uint8_t* w_down, int rank, const uint8_t* w_inj, int hc, int K, const strata::ling32::gpu::Q8Blk* xq, float* t, float* raw, cudaStream_t s) {
    const int rows_b = w_inj ? hc : 0;
    const unsigned grid = static_cast<unsigned>((rank + rows_b + 3) / 4);
    if constexpr (NT <= 8) {
        k_s8_split2f_q8_wpr1<NT><<<grid, 128, 0, s>>>(w_down, rank, w_inj ? w_inj : w_down, rows_b, K, xq, t, raw);
    } else {
        k_s8_split2f_q8_wpr2_rb2<NT><<<dim3(grid, 1u), 128, 0, s>>>(w_down, rank, w_inj ? w_inj : w_down, rows_b, K, NT, xq, t, raw);
    }
}

// ---- STRATA_HALO_Q4 Stage 3 (FAST only, HIP gfx11/gfx12): Fused prefill HC read (N >= 128)
// Cuts DRAM traffic per sub-layer from ~1,405 MB down to ~350 MB, fuses optional hc_inject into Pass 1,
// folds w_inj into Pass 2 reusing the LDS B-tile, uses 100% coalesced WMMA weight tiles & bank-conflict-free LDS,
// and eliminates all 32 per-warp workgroup barriers in Pass 4!
#if defined(STRATA_USE_HIP)
#if defined(__GFX12__)
typedef int hc_iu8frag_t __attribute__((ext_vector_type(2)));
#else
typedef int hc_iu8frag_t __attribute__((ext_vector_type(4)));
#endif
typedef int hc_iacc_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ hc_iu8frag_t hc_u4_frag(const uint4& u, int half_sel) {
    hc_iu8frag_t f;
#if defined(__GFX12__)
    const uint2 p = half_sel ? make_uint2(u.z, u.w) : make_uint2(u.x, u.y);
    __builtin_memcpy(&f, &p, 8);
#else
    (void)half_sel;
    __builtin_memcpy(&f, &u, 16);
#endif
    return f;
}

__device__ __forceinline__ hc_iacc_t hc_wmma_iu8(const hc_iu8frag_t& a, const hc_iu8frag_t& b, const hc_iacc_t& c) {
#if defined(__GFX12__)
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
#elif defined(__GFX11__)
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
#else
    (void)a; (void)b;
    return c;
#endif
}

__device__ __forceinline__ float hc_dpp_max16(float am) {
#if defined(__GFX11__) || defined(__GFX12__)
    am = fmaxf(am, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(am), 0xB1, 0xf, 0xf, true)));
    am = fmaxf(am, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(am), 0x4E, 0xf, 0xf, true)));
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 4));
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 8));
#else
#pragma unroll
    for (int off = 8; off >= 1; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
#endif
    return am;
}

typedef uint16_t hc_u16_a2_t __attribute__((aligned(2)));
__device__ __forceinline__ uint16_t hc_ld16_a2(const uint8_t* p) { return *reinterpret_cast<const hc_u16_a2_t*>(p); }
__device__ __forceinline__ float hc_bf16_to_f32(uint16_t b) { return __uint_as_float(static_cast<uint32_t>(b) << 16); }
__device__ __forceinline__ uint16_t hc_f32_to_bf16_rn(float x) {
    uint32_t u = __float_as_uint(x);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

constexpr int kHcLd = 80;

__global__ void __launch_bounds__(256)
k_hc_f32_to_bf16_v4(const float* __restrict__ src, uint16_t* __restrict__ dst, size_t n4) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4 v = reinterpret_cast<const float4*>(src)[i];
    uint2 out;
    out.x = static_cast<uint32_t>(hc_f32_to_bf16_rn(v.x)) | (static_cast<uint32_t>(hc_f32_to_bf16_rn(v.y)) << 16);
    out.y = static_cast<uint32_t>(hc_f32_to_bf16_rn(v.z)) | (static_cast<uint32_t>(hc_f32_to_bf16_rn(v.w)) << 16);
    reinterpret_cast<uint2*>(dst)[i] = out;
}

__global__ void __launch_bounds__(256)
k_hc_bf16_to_f32_v4(const uint16_t* __restrict__ src, float* __restrict__ dst, size_t n4) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const uint2 v = reinterpret_cast<const uint2*>(src)[i];
    reinterpret_cast<float4*>(dst)[i] = make_float4(
        hc_bf16_to_f32(v.x & 0xFFFFu), hc_bf16_to_f32(v.x >> 16),
        hc_bf16_to_f32(v.y & 0xFFFFu), hc_bf16_to_f32(v.y >> 16));
}

__global__ void __launch_bounds__(256)
k_hc_inject_bf16_v4(uint16_t* __restrict__ h_bf16, const float* __restrict__ y, const float* __restrict__ raw, int hc, int D, int N) {
    const int c = static_cast<int>(blockIdx.x), tok = static_cast<int>(blockIdx.y);
    if (tok >= N) return;
    const int tid = static_cast<int>(threadIdx.x);
    const float wgt = 2.0f * hc_fast_sig(raw[static_cast<size_t>(tok) * hc + c] / static_cast<float>(hc));
    uint2* h2 = reinterpret_cast<uint2*>(h_bf16 + (static_cast<size_t>(tok) * hc + c) * D);
    const float4* y4 = reinterpret_cast<const float4*>(y + static_cast<size_t>(tok) * D);
    const int n4 = D >> 2;
    for (int i = tid; i < n4; i += 256) {
        const uint2 r = h2[i];
        const float4 yv = y4[i];
        uint2 out;
        out.x = static_cast<uint32_t>(hc_f32_to_bf16_rn(fmaf(yv.x, wgt, hc_bf16_to_f32(r.x & 0xFFFFu)))) |
                (static_cast<uint32_t>(hc_f32_to_bf16_rn(fmaf(yv.y, wgt, hc_bf16_to_f32(r.x >> 16)))) << 16);
        out.y = static_cast<uint32_t>(hc_f32_to_bf16_rn(fmaf(yv.z, wgt, hc_bf16_to_f32(r.y & 0xFFFFu)))) |
                (static_cast<uint32_t>(hc_f32_to_bf16_rn(fmaf(yv.w, wgt, hc_bf16_to_f32(r.y >> 16)))) << 16);
        h2[i] = out;
    }
}

// Pass 1 (Wave 2+5): Register-only FWHT-128 + optional fused hc_inject + fused w_inj [4, 8192] v_dot4!
// Computing w_inj while rot_i8 & sc are already in registers eliminates k_hc_p2_inj_dp4_pf (-671 MB/chunk DRAM, -11 ms)!
template <bool FUSE_INJ, bool H_BF16>
__global__ void __launch_bounds__(256)
k_hc_p1_pf(void* __restrict__ h_ptr, const float* __restrict__ y_prev, const float* __restrict__ raw_prev,
           const float* __restrict__ norm_w, int D, float eps,
           int8_t* __restrict__ rot_i8, float* __restrict__ rot_xs, float* __restrict__ rstd_out,
           const uint8_t* __restrict__ w_inj, float* __restrict__ raw_part) {
    __shared__ float sh_sum[8];
    __shared__ float sh_inj[4][8];
    const int c = static_cast<int>(blockIdx.x), tok = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const size_t base = (static_cast<size_t>(tok) * 4 + c) * D;
    const size_t wb = static_cast<size_t>(c) * D;
    const float wgt = FUSE_INJ ? (2.0f * hc_fast_sig(raw_prev[static_cast<size_t>(tok) * 4 + c] * 0.25f)) : 0.0f;
    const float4* yp = FUSE_INJ ? reinterpret_cast<const float4*>(y_prev + static_cast<size_t>(tok) * D) : nullptr;
    float hv[2][4];
    float ss = 0.0f;
#pragma unroll
    for (int sl = 0; sl < 2; ++sl) {
        const int idx4 = (warp + sl * 8) * 32 + lane;
        if constexpr (H_BF16) {
            uint2* hp = reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(h_ptr) + base) + idx4;
            const uint2 raw2 = *hp;
            hv[sl][0] = hc_bf16_to_f32(raw2.x & 0xFFFFu);
            hv[sl][1] = hc_bf16_to_f32(raw2.x >> 16);
            hv[sl][2] = hc_bf16_to_f32(raw2.y & 0xFFFFu);
            hv[sl][3] = hc_bf16_to_f32(raw2.y >> 16);
            if constexpr (FUSE_INJ) {
                const float4 y4 = yp[idx4];
                hv[sl][0] = fmaf(y4.x, wgt, hv[sl][0]);
                hv[sl][1] = fmaf(y4.y, wgt, hv[sl][1]);
                hv[sl][2] = fmaf(y4.z, wgt, hv[sl][2]);
                hv[sl][3] = fmaf(y4.w, wgt, hv[sl][3]);
                uint2 out2;
                out2.x = static_cast<uint32_t>(hc_f32_to_bf16_rn(hv[sl][0])) | (static_cast<uint32_t>(hc_f32_to_bf16_rn(hv[sl][1])) << 16);
                out2.y = static_cast<uint32_t>(hc_f32_to_bf16_rn(hv[sl][2])) | (static_cast<uint32_t>(hc_f32_to_bf16_rn(hv[sl][3])) << 16);
                *hp = out2;
            }
        } else {
            float4* hp = reinterpret_cast<float4*>(reinterpret_cast<float*>(h_ptr) + base) + idx4;
            float4 h4 = *hp;
            if constexpr (FUSE_INJ) {
                const float4 y4 = yp[idx4];
                h4.x = fmaf(y4.x, wgt, h4.x); h4.y = fmaf(y4.y, wgt, h4.y);
                h4.z = fmaf(y4.z, wgt, h4.z); h4.w = fmaf(y4.w, wgt, h4.w);
                *hp = h4;
            }
            hv[sl][0] = h4.x; hv[sl][1] = h4.y; hv[sl][2] = h4.z; hv[sl][3] = h4.w;
        }
        ss = fmaf(hv[sl][0], hv[sl][0], ss); ss = fmaf(hv[sl][1], hv[sl][1], ss);
        ss = fmaf(hv[sl][2], hv[sl][2], ss); ss = fmaf(hv[sl][3], hv[sl][3], ss);
    }
    ss = hc_dpp_reduce_f32_lane0(ss);
    if (lane == 0) sh_sum[warp] = ss;
    __syncthreads();
    const float tot = ((sh_sum[0] + sh_sum[1]) + (sh_sum[2] + sh_sum[3])) + ((sh_sum[4] + sh_sum[5]) + (sh_sum[6] + sh_sum[7]));
    const float r = rsqrtf(tot / static_cast<float>(D) + eps);
    if (tid == 0) rstd_out[static_cast<size_t>(tok) * 4 + c] = r;
    const float4* wp = reinterpret_cast<const float4*>(norm_w + wb);
    const int hw = lane >> 4, hl = lane & 15;
    float inj_acc[4] = {};
    const bool do_inj = (w_inj != nullptr && raw_part != nullptr);
#pragma unroll
    for (int sl = 0; sl < 2; ++sl) {
        const int slice = warp + sl * 8;
        const float4 nw = wp[slice * 32 + lane];
        float v[4] = {
            hv[sl][0] * r * (1.0f + nw.x),
            hv[sl][1] * r * (1.0f + nw.y),
            hv[sl][2] * r * (1.0f + nw.z),
            hv[sl][3] * r * (1.0f + nw.w)
        };
        dk::fwht128_warp(v, lane);
        float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        am = hc_dpp_max16(am);
        const float sc = am * (1.0f / 127.0f), inv = am > 0.0f ? (127.0f / am) : 0.0f;
        const uint32_t pack = (static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v[0] * inv)))) & 0xFFu) |
                              ((static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v[1] * inv)))) & 0xFFu) << 8) |
                              ((static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v[2] * inv)))) & 0xFFu) << 16) |
                              ((static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v[3] * inv)))) & 0xFFu) << 24);
        *reinterpret_cast<uint32_t*>(rot_i8 + base + static_cast<size_t>(slice) * 128 + lane * 4) = pack;
        if (hl == 0) rot_xs[(static_cast<size_t>(tok) * 4 + c) * 32 + slice * 2 + hw] = sc;
        if (do_inj) {
            const int sb = c * 8 + (slice >> 1);
            const int g = (slice & 1) * 2 + hw;
            const int poff = 6 + (slice & 1) * 128 + lane * 4;
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const uint8_t* sbp = w_inj + (static_cast<size_t>(ri) * 32 + sb) * 262;
                const uint64_t hdr = hc_ld64_a2(sbp);
                const float Dh = __half2float(__ushort_as_half(static_cast<unsigned short>(hdr & 0xFFFFu))) * (1.0f / 255.0f);
                const float eff = Dh * static_cast<float>((static_cast<uint32_t>(hdr >> 16) >> (8 * g)) & 0xFFu);
                const uint32_t w32 = hc_ld32_a2(sbp + poff);
                const int isum = hc_dp4a(static_cast<int>(w32), static_cast<int>(pack), 0);
                inj_acc[ri] = fmaf(eff * sc, static_cast<float>(isum), inj_acc[ri]);
            }
        }
    }
    if (do_inj) {
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const float s = hc_dpp_reduce_f32_lane0(inj_acc[ri]);
            if (lane == 0) sh_inj[ri][warp] = s;
        }
        __syncthreads();
        if (tid < 4) {
            raw_part[(static_cast<size_t>(tok) * 4 + c) * 4 + tid] =
                ((sh_inj[tid][0] + sh_inj[tid][1]) + (sh_inj[tid][2] + sh_inj[tid][3])) +
                ((sh_inj[tid][4] + sh_inj[tid][5]) + (sh_inj[tid][6] + sh_inj[tid][7]));
        }
    }
}

// Pass 2a (Wave 2+5): Split-K double-buffered 64x128 INT8 WMMA for w_down [256, 8192] directly from file-form S8_K!
// Pure raw-prefetch (a_c==0 64-bit header load, decoded AFTER WMMA -> zero s_waitcnt vmcnt before WMMA!).
// 121 VGPRs, 32,256 B LDS, 8 waves/SIMD (2 blocks/CU), 0 spills.
__global__ void __launch_bounds__(256)
k_hc_p2_down_sk_pf(const uint8_t* __restrict__ w_down, int N, const int8_t* __restrict__ rot_i8,
                   const float* __restrict__ rot_xs, float* __restrict__ part, int nz) {
#if defined(__GFX11__) || defined(__GFX12__)
    __shared__ __align__(16) union {
        struct { uint8_t s_A[2][64][kHcLd]; uint8_t s_B[2][128][kHcLd]; float s_eff[2][64]; float s_xs[2][128]; } k;
        float s_out[8][16][36];
    } smem;
    const int bx = static_cast<int>(blockIdx.x);
    const int by = static_cast<int>(blockIdx.y);
    const int bz = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int m_warp = warp >> 2, n_warp = warp & 3, l16 = lane & 15;
    const int row0_blk = bx * 64, tok0_blk = by * 128;
    const int nt_blk = min(128, N - tok0_blk);
    if (nt_blk <= 0) return;

    constexpr int K = 8192, nsb = 32, ngr = 128;
    const int per_g = ngr / nz;
    const int g0 = bz * per_g, g1 = g0 + per_g;
    const int a_r = tid >> 2, a_c = tid & 3;
    const uint8_t* wrow_a = w_down + static_cast<size_t>(row0_blk + a_r) * nsb * 262;
    const int b_r0 = tid >> 2, b_r1 = b_r0 + 64, b_c = tid & 3;
    const size_t b_ro0 = static_cast<size_t>(tok0_blk + min(b_r0, nt_blk - 1)) * K + static_cast<size_t>(b_c) * 16;
    const size_t b_ro1 = static_cast<size_t>(tok0_blk + min(b_r1, nt_blk - 1)) * K + static_cast<size_t>(b_c) * 16;
    const size_t xs_ro = static_cast<size_t>(tok0_blk + min(tid & 127, nt_blk - 1)) * ngr;
    const bool xs_ok = (tid < nt_blk);

    const uint8_t* blk_a = wrow_a + static_cast<size_t>(g0 >> 2) * 262;
    uint64_t raw_hdr = 0;
    uint64_t ra_q0 = 0, ra_q1 = 0;
    uint4 rb0{}, rb1{};
    float r_xs = 0.0f;

    auto fetch_ab = [&](int gi) {
        const size_t goff = static_cast<size_t>(gi) * 64;
        rb0 = *reinterpret_cast<const uint4*>(rot_i8 + b_ro0 + goff);
        rb1 = *reinterpret_cast<const uint4*>(rot_i8 + b_ro1 + goff);
        if (tid < 128) r_xs = xs_ok ? rot_xs[xs_ro + gi] : 0.0f;
        const int g = gi & 3;
        if (g == 0) {
            if (gi != g0) blk_a = wrow_a + static_cast<size_t>(gi >> 2) * 262;
            if (a_c == 0) raw_hdr = hc_ld64_a2(blk_a);
        }
        const uint8_t* pl = blk_a + 6 + g * 64 + a_c * 16;
        ra_q0 = hc_ld64_a2(pl);
        ra_q1 = hc_ld64_a2(pl + 8);
    };
    auto store_ab = [&](int buf, int gi) {
        *reinterpret_cast<uint4*>(smem.k.s_A[buf][a_r] + a_c * 16) =
            make_uint4(static_cast<uint32_t>(ra_q0), static_cast<uint32_t>(ra_q0 >> 32),
                       static_cast<uint32_t>(ra_q1), static_cast<uint32_t>(ra_q1 >> 32));
        if (a_c == 0) {
            const float dh = __half2float(__ushort_as_half(static_cast<unsigned short>(raw_hdr & 0xFFFFu))) * (1.0f / 255.0f);
            smem.k.s_eff[buf][a_r] = dh * static_cast<float>((static_cast<uint32_t>(raw_hdr >> 16) >> (8 * (gi & 3))) & 0xFFu);
        }
        *reinterpret_cast<uint4*>(smem.k.s_B[buf][b_r0] + b_c * 16) = rb0;
        *reinterpret_cast<uint4*>(smem.k.s_B[buf][b_r1] + b_c * 16) = rb1;
        if (tid < 128) smem.k.s_xs[buf][tid] = r_xs;
    };

    fetch_ab(g0); store_ab(0, g0); __syncthreads();
    float tot00[8] = {}, tot10[8] = {}, tot01[8] = {}, tot11[8] = {};
    const int ar0 = m_warp * 32 + l16, ar1 = ar0 + 16;
    const int bt0 = n_warp * 32 + l16, bt1 = bt0 + 16;
    const int er_base = m_warp * 32;
#if defined(__GFX12__)
    const int k_base = (lane >> 4) * 2;
#endif
    int buf = 0;
#pragma unroll 1
    for (int gi = g0; gi < g1; ++gi) {
        const int ngi = gi + 1;
        if (ngi < g1) fetch_ab(ngi);
        const uint4* a0 = reinterpret_cast<const uint4*>(smem.k.s_A[buf][ar0]);
        const uint4* a1 = reinterpret_cast<const uint4*>(smem.k.s_A[buf][ar1]);
        const uint4* b0 = reinterpret_cast<const uint4*>(smem.k.s_B[buf][bt0]);
        const uint4* b1 = reinterpret_cast<const uint4*>(smem.k.s_B[buf][bt1]);
        hc_iacc_t c00 = {}, c10 = {}, c01 = {}, c11 = {};
#pragma unroll 1
        for (int j = 0; j < 4; ++j) {
#if defined(__GFX12__)
            const int v = k_base + (j >> 1), hs = j & 1;
#else
            const int v = j, hs = 0;
#endif
            const hc_iu8frag_t af0 = hc_u4_frag(a0[v], hs), af1 = hc_u4_frag(a1[v], hs);
            const hc_iu8frag_t bf0 = hc_u4_frag(b0[v], hs), bf1 = hc_u4_frag(b1[v], hs);
            c00 = hc_wmma_iu8(af0, bf0, c00); c10 = hc_wmma_iu8(af1, bf0, c10);
            c01 = hc_wmma_iu8(af0, bf1, c01); c11 = hc_wmma_iu8(af1, bf1, c11);
        }
        const float isq0 = smem.k.s_xs[buf][bt0], isq1 = smem.k.s_xs[buf][bt1];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int rloc = dk::wmma_row_of(i, lane);
            const float e0 = smem.k.s_eff[buf][er_base + rloc];
            const float e1 = smem.k.s_eff[buf][er_base + 16 + rloc];
            tot00[i] = fmaf(e0 * isq0, static_cast<float>(c00[i]), tot00[i]);
            tot10[i] = fmaf(e1 * isq0, static_cast<float>(c10[i]), tot10[i]);
            tot01[i] = fmaf(e0 * isq1, static_cast<float>(c01[i]), tot01[i]);
            tot11[i] = fmaf(e1 * isq1, static_cast<float>(c11[i]), tot11[i]);
        }
        if (ngi < g1) { int nxt = buf ^ 1; store_ab(nxt, ngi); __syncthreads(); buf = nxt; }
    }
    __syncthreads();
    float* out = part + static_cast<size_t>(bz) * N * 256;
    const int row0_w = row0_blk + m_warp * 32, tok0_w = tok0_blk + n_warp * 32, tr = lane >> 3, c4 = lane & 7;
    for (int q = 0; q < 2; ++q) {
        for (int i = 0; i < 8; ++i) {
            const int rloc = dk::wmma_row_of(i, lane);
            smem.s_out[warp][l16][rloc] = (q == 0 ? tot00[i] : tot01[i]);
            smem.s_out[warp][l16][16 + rloc] = (q == 0 ? tot10[i] : tot11[i]);
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        for (int pass = 0; pass < 4; ++pass) {
            const int lt = pass * 4 + tr, tk = tok0_w + q * 16 + lt;
            if (tk < N) {
                *reinterpret_cast<float4*>(out + static_cast<size_t>(tk) * 256 + row0_w + c4 * 4) =
                    *reinterpret_cast<const float4*>(&smem.s_out[warp][lt][c4 * 4]);
            }
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    }
#endif
}

// Small-N (N <= 16) split-K double-buffered 32x16 INT8 WMMA for w_down [256, 8192]:
// 64 blocks (dim3(8, 1, 8)) x 64 threads = 128 waves across 12 CUs, ~8 KiB LDS, ~48 VGPRs, ZERO wasted N-waves!
__global__ void __launch_bounds__(64)
k_hc_p2_down_n16(const uint8_t* __restrict__ w_down, int N, const int8_t* __restrict__ rot_i8,
                 const float* __restrict__ rot_xs, float* __restrict__ part, int nz) {
#if defined(__GFX11__) || defined(__GFX12__)
    __shared__ __align__(16) union {
        struct { uint8_t s_A[2][32][kHcLd]; uint8_t s_B[2][16][kHcLd]; float s_eff[2][32]; float s_xs[2][16]; } k;
        float s_out[2][16][20];
    } smem;
    const int bx = static_cast<int>(blockIdx.x);
    const int bz = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31, l16 = lane & 15;
    const int row0_blk = bx * 32;

    constexpr int K = 8192, nsb = 32, ngr = 128;
    const int per_g = ngr / nz;
    const int g0 = bz * per_g, g1 = g0 + per_g;
    const int a_r = tid >> 1, a_h = tid & 1;
    const uint8_t* wrow_a = w_down + static_cast<size_t>(row0_blk + a_r) * nsb * 262;
    const int b_r = tid >> 2, b_c = tid & 3;
    const size_t b_ro = static_cast<size_t>(min(b_r, N - 1)) * K + static_cast<size_t>(b_c) * 16;
    const bool b_ok = (b_r < N);
    const size_t xs_ro = static_cast<size_t>(min(tid & 15, N - 1)) * ngr;
    const bool xs_ok = (tid < N);

    const uint8_t* blk_a = wrow_a + static_cast<size_t>(g0 >> 2) * 262;
    uint64_t raw_hdr = 0;
    uint64_t ra_q0 = 0, ra_q1 = 0, ra_q2 = 0, ra_q3 = 0;
    uint4 rb{};
    float r_xs = 0.0f;

    auto fetch_ab = [&](int gi) {
        const size_t goff = static_cast<size_t>(gi) * 64;
        rb = b_ok ? *reinterpret_cast<const uint4*>(rot_i8 + b_ro + goff) : make_uint4(0u, 0u, 0u, 0u);
        if (tid < 16) r_xs = xs_ok ? rot_xs[xs_ro + gi] : 0.0f;
        const int g = gi & 3;
        if (g == 0) {
            if (gi != g0) blk_a = wrow_a + static_cast<size_t>(gi >> 2) * 262;
            if (a_h == 0) raw_hdr = hc_ld64_a2(blk_a);
        }
        const uint8_t* pl = blk_a + 6 + g * 64 + a_h * 32;
        ra_q0 = hc_ld64_a2(pl);
        ra_q1 = hc_ld64_a2(pl + 8);
        ra_q2 = hc_ld64_a2(pl + 16);
        ra_q3 = hc_ld64_a2(pl + 24);
    };
    auto store_ab = [&](int buf, int gi) {
        uint4* dst = reinterpret_cast<uint4*>(smem.k.s_A[buf][a_r] + a_h * 32);
        dst[0] = make_uint4(static_cast<uint32_t>(ra_q0), static_cast<uint32_t>(ra_q0 >> 32),
                            static_cast<uint32_t>(ra_q1), static_cast<uint32_t>(ra_q1 >> 32));
        dst[1] = make_uint4(static_cast<uint32_t>(ra_q2), static_cast<uint32_t>(ra_q2 >> 32),
                            static_cast<uint32_t>(ra_q3), static_cast<uint32_t>(ra_q3 >> 32));
        if (a_h == 0) {
            const float dh = __half2float(__ushort_as_half(static_cast<unsigned short>(raw_hdr & 0xFFFFu))) * (1.0f / 255.0f);
            smem.k.s_eff[buf][a_r] = dh * static_cast<float>((static_cast<uint32_t>(raw_hdr >> 16) >> (8 * (gi & 3))) & 0xFFu);
        }
        *reinterpret_cast<uint4*>(smem.k.s_B[buf][b_r] + b_c * 16) = rb;
        if (tid < 16) smem.k.s_xs[buf][tid] = r_xs;
    };

    fetch_ab(g0); store_ab(0, g0); __syncthreads();
    float tot[8] = {};
    const int ar = warp * 16 + l16, er_base = warp * 16;
#if defined(__GFX12__)
    const int k_base = (lane >> 4) * 2;
#endif
    int buf = 0;
#pragma unroll 1
    for (int gi = g0; gi < g1; ++gi) {
        const int ngi = gi + 1;
        if (ngi < g1) fetch_ab(ngi);
        const uint4* a0 = reinterpret_cast<const uint4*>(smem.k.s_A[buf][ar]);
        const uint4* b0 = reinterpret_cast<const uint4*>(smem.k.s_B[buf][l16]);
        hc_iacc_t c0 = {};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#if defined(__GFX12__)
            const int v = k_base + (j >> 1), hs = j & 1;
#else
            const int v = j, hs = 0;
#endif
            c0 = hc_wmma_iu8(hc_u4_frag(a0[v], hs), hc_u4_frag(b0[v], hs), c0);
        }
        const float isq = smem.k.s_xs[buf][l16];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float e0 = smem.k.s_eff[buf][er_base + dk::wmma_row_of(i, lane)];
            tot[i] = fmaf(e0 * isq, static_cast<float>(c0[i]), tot[i]);
        }
        if (ngi < g1) { const int nxt = buf ^ 1; store_ab(nxt, ngi); __syncthreads(); buf = nxt; }
    }
    __syncthreads();
    float* out = part + static_cast<size_t>(bz) * N * 256;
    const int row0_w = row0_blk + warp * 16, tr = lane >> 2, c4 = lane & 3;
#pragma unroll
    for (int i = 0; i < 8; ++i) smem.s_out[warp][l16][dk::wmma_row_of(i, lane)] = tot[i];
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int tk = pass * 8 + tr;
        if (tk < N) {
            *reinterpret_cast<float4*>(out + static_cast<size_t>(tk) * 256 + row0_w + c4 * 4) =
                *reinterpret_cast<const float4*>(&smem.s_out[warp][tk][c4 * 4]);
        }
    }
#endif
}

// Pass 3 (Wave 2+5): Fused split-K reduce + silu(t / 4) + fwht128 + 1-slice int8 quant -> trot_i8/xs,
// plus deterministic 4-branch reduction of raw_part -> raw_out (completing fused w_inj from Pass 1)!
__global__ void __launch_bounds__(64)
k_hc_p3_sk_pf(const float* __restrict__ part, int N, int nz, int8_t* __restrict__ trot_i8, float* __restrict__ trot_xs,
              const float* __restrict__ raw_part, float* __restrict__ raw_out) {
    const int tok = static_cast<int>(blockIdx.x), warp = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
    if (raw_part && raw_out && threadIdx.x < 4) {
        const int r = static_cast<int>(threadIdx.x);
        const size_t b = static_cast<size_t>(tok) * 16 + r;
        raw_out[static_cast<size_t>(tok) * 4 + r] = (raw_part[b] + raw_part[b + 4]) + (raw_part[b + 8] + raw_part[b + 12]);
    }
    const size_t stride = static_cast<size_t>(N) * 256;
    const size_t base = static_cast<size_t>(tok) * 256 + warp * 128 + lane * 4;
    float4 s4 = *reinterpret_cast<const float4*>(part + base);
    for (int z = 1; z < nz; ++z) {
        const float4 a4 = *reinterpret_cast<const float4*>(part + static_cast<size_t>(z) * stride + base);
        s4.x += a4.x; s4.y += a4.y; s4.z += a4.z; s4.w += a4.w;
    }
    float v[4] = {hc_fast_silu(s4.x * 0.25f), hc_fast_silu(s4.y * 0.25f), hc_fast_silu(s4.z * 0.25f), hc_fast_silu(s4.w * 0.25f)};
    dk::fwht128_warp(v, lane);
    const int hw = lane >> 4, hl = lane & 15;
    float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    am = hc_dpp_max16(am);
    const float sc = am * (1.0f / 127.0f), inv = am > 0.0f ? (127.0f / am) : 0.0f;
    const uint32_t pack = (static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v[0] * inv)))) & 0xFFu) |
                          ((static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v[1] * inv)))) & 0xFFu) << 8) |
                          ((static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v[2] * inv)))) & 0xFFu) << 16) |
                          ((static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v[3] * inv)))) & 0xFFu) << 24);
    *reinterpret_cast<uint32_t*>(trot_i8 + static_cast<size_t>(tok) * 256 + warp * 128 + lane * 4) = pack;
    if (hl == 0) trot_xs[static_cast<size_t>(tok) * 4 + warp * 2 + hw] = sc;
}

// Pass 4 (Wave 2+5): 128 cols x TN (16 or 32) toks, double-buffered s_A[2][128][80],
// 4-d_blk DDR5 subchannel swizzle, fused h_bf16/h_fp32 mix + optional fused fwht128 -> xr_out OR direct INT8 xr_i8_out/xr_xs_out!
template <bool H_BF16, int TN = 32>
__global__ void __launch_bounds__(256)
k_hc_p4_up_mix_swiz4_pf(const uint8_t* __restrict__ w_up,
                        const int8_t* __restrict__ trot_i8, const float* __restrict__ trot_xs,
                        const void* __restrict__ h_ptr, const float* __restrict__ norm_w,
                        const float* __restrict__ rstd, int D, int N,
                        float* __restrict__ x_out, float* __restrict__ xr_out,
                        int8_t* __restrict__ xr_i8_out, float* __restrict__ xr_xs_out) {
#if defined(__GFX11__) || defined(__GFX12__)
    constexpr int kNq = TN / 16;
    __shared__ __align__(16) union {
        struct {
            uint8_t s_B[4][TN][kHcLd];       // 5,120 B (TN=16) / 10,240 B (TN=32)
            float s_txs[4][TN];              // 256 B / 512 B
            float s_eff[2][128];             // 1,024 B
            union {
                uint8_t s_A[2][128][kHcLd];  // 20,480 B
                float u_sh[16][132];         // 8,448 B
            } au;
        } k;
        float x_sh[TN][128];                 // 8,192 B / 16,384 B
    } smem;

    const int ntb = (N + TN - 1) / TN;
    const int d_grp = static_cast<int>(blockIdx.x) / (ntb * 4);
    const int rem = static_cast<int>(blockIdx.x) - d_grp * (ntb * 4);
    const int t_blk = rem >> 2;
    const int d_blk = d_grp * 4 + (rem & 3);
    const int tok0 = t_blk * TN, d0_blk = d_blk * 128;
    const int nt = min(TN, N - tok0);
    if (nt <= 0 || d0_blk >= D) return;

    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int l16 = lane & 15;

#pragma unroll
    for (int it = 0; it < kNq; ++it) {
        const int idx = it * 256 + tid;
        const int t = idx >> 4, g = (idx >> 2) & 3, c4 = idx & 3;
        const int tk = tok0 + min(t, nt - 1);
        *reinterpret_cast<uint4*>(smem.k.s_B[g][t] + c4 * 16) =
            reinterpret_cast<const uint4*>(trot_i8 + static_cast<size_t>(tk) * 256)[g * 4 + c4];
    }
    if (tid < TN * 4) {
        const int t = tid >> 2, g = tid & 3;
        const int tk = tok0 + min(t, nt - 1);
        smem.k.s_txs[g][t] = (t < nt) ? trot_xs[static_cast<size_t>(tk) * 4 + g] : 0.0f;
    }

    const int ct = tid >> 4, cd = (tid & 15) * 8;
    const int a_r = tid >> 1, a_h = tid & 1;
    const int ar = warp * 16 + l16, er_base = warp * 16;
#if defined(__GFX12__)
    const int k_base = (lane >> 4) * 2;
#endif
    float x_reg[kNq][8] = {};

#pragma unroll 1
    for (int c = 0; c < 4; ++c) {
        const uint8_t* wblk = w_up + static_cast<size_t>(c * D + d0_blk + a_r) * 262;
        uint64_t raw_hdr = 0;
        if (a_h == 0) raw_hdr = hc_ld64_a2(wblk);
        uint4 ra0{}, ra1{};
        auto fetch_a = [&](int g) {
            const uint8_t* pl = wblk + 6 + g * 64 + a_h * 32;
            const uint64_t q0 = hc_ld64_a2(pl), q1 = hc_ld64_a2(pl + 8);
            const uint64_t q2 = hc_ld64_a2(pl + 16), q3 = hc_ld64_a2(pl + 24);
            ra0 = make_uint4(static_cast<uint32_t>(q0), static_cast<uint32_t>(q0 >> 32),
                             static_cast<uint32_t>(q1), static_cast<uint32_t>(q1 >> 32));
            ra1 = make_uint4(static_cast<uint32_t>(q2), static_cast<uint32_t>(q2 >> 32),
                             static_cast<uint32_t>(q3), static_cast<uint32_t>(q3 >> 32));
        };
        auto store_a = [&](int buf, int g) {
            uint4* dst = reinterpret_cast<uint4*>(smem.k.au.s_A[buf][a_r] + a_h * 32);
            dst[0] = ra0; dst[1] = ra1;
            if (a_h == 0) {
                const float dh = __half2float(__ushort_as_half(static_cast<unsigned short>(raw_hdr & 0xFFFFu))) * (1.0f / 255.0f);
                smem.k.s_eff[buf][a_r] = dh * static_cast<float>((static_cast<uint32_t>(raw_hdr >> 16) >> (8 * g)) & 0xFFu);
            }
        };
        fetch_a(0); store_a(0, 0); __syncthreads();
        float u0[8] = {}, u1[kNq > 1 ? 8 : 1] = {};
        int buf = 0;
#pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            if (g + 1 < 4) fetch_a(g + 1);
            const uint4* a0 = reinterpret_cast<const uint4*>(smem.k.au.s_A[buf][ar]);
            const uint4* b0 = reinterpret_cast<const uint4*>(smem.k.s_B[g][l16]);
            const uint4* b1 = (kNq > 1) ? reinterpret_cast<const uint4*>(smem.k.s_B[g][16 + l16]) : b0;
            hc_iacc_t cg0 = {}, cg1 = {};
#pragma unroll 1
            for (int j = 0; j < 4; ++j) {
#if defined(__GFX12__)
                const int v = k_base + (j >> 1), hs = j & 1;
#else
                const int v = j, hs = 0;
#endif
                const hc_iu8frag_t af = hc_u4_frag(a0[v], hs);
                cg0 = hc_wmma_iu8(af, hc_u4_frag(b0[v], hs), cg0);
                if constexpr (kNq > 1) cg1 = hc_wmma_iu8(af, hc_u4_frag(b1[v], hs), cg1);
            }
            const float is0 = smem.k.s_txs[g][l16];
            const float is1 = (kNq > 1) ? smem.k.s_txs[g][16 + l16] : 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float e = smem.k.s_eff[buf][er_base + dk::wmma_row_of(i, lane)];
                u0[i] = fmaf(e * is0, static_cast<float>(cg0[i]), u0[i]);
                if constexpr (kNq > 1) u1[i] = fmaf(e * is1, static_cast<float>(cg1[i]), u1[i]);
            }
            if (g + 1 < 4) { int nxt = buf ^ 1; store_a(nxt, g + 1); __syncthreads(); buf = nxt; }
        }
        __syncthreads();
        const float4* nwp = reinterpret_cast<const float4*>(norm_w + static_cast<size_t>(c) * D + d0_blk + cd);
        const float4 nw0 = nwp[0], nw1 = nwp[1];
        const float nw[8] = {1.0f + nw0.x, 1.0f + nw0.y, 1.0f + nw0.z, 1.0f + nw0.w,
                             1.0f + nw1.x, 1.0f + nw1.y, 1.0f + nw1.z, 1.0f + nw1.w};
#pragma unroll
        for (int q = 0; q < kNq; ++q) {
            if (q == 1) __syncthreads();
#pragma unroll
            for (int i = 0; i < 8; ++i)
                smem.k.au.u_sh[l16][er_base + dk::wmma_row_of(i, lane)] = (q == 0 ? u0[i] : u1[kNq > 1 ? i : 0]);
            __syncthreads();
            const int tk = tok0 + q * 16 + ct;
            if (tk < N) {
                const float rs = rstd[static_cast<size_t>(tk) * 4 + c];
                const float4 uv0 = *reinterpret_cast<const float4*>(&smem.k.au.u_sh[ct][cd]);
                const float4 uv1 = *reinterpret_cast<const float4*>(&smem.k.au.u_sh[ct][cd + 4]);
                float hv[8];
                if constexpr (H_BF16) {
                    const uint4 hraw = *reinterpret_cast<const uint4*>(
                        reinterpret_cast<const uint16_t*>(h_ptr) + (static_cast<size_t>(tk) * 4 + c) * D + d0_blk + cd);
                    hv[0] = hc_bf16_to_f32(hraw.x & 0xFFFFu); hv[1] = hc_bf16_to_f32(hraw.x >> 16);
                    hv[2] = hc_bf16_to_f32(hraw.y & 0xFFFFu); hv[3] = hc_bf16_to_f32(hraw.y >> 16);
                    hv[4] = hc_bf16_to_f32(hraw.z & 0xFFFFu); hv[5] = hc_bf16_to_f32(hraw.z >> 16);
                    hv[6] = hc_bf16_to_f32(hraw.w & 0xFFFFu); hv[7] = hc_bf16_to_f32(hraw.w >> 16);
                } else {
                    const float4* hp = reinterpret_cast<const float4*>(
                        reinterpret_cast<const float*>(h_ptr) + (static_cast<size_t>(tk) * 4 + c) * D + d0_blk + cd);
                    const float4 h0 = hp[0], h1 = hp[1];
                    hv[0] = h0.x; hv[1] = h0.y; hv[2] = h0.z; hv[3] = h0.w;
                    hv[4] = h1.x; hv[5] = h1.y; hv[6] = h1.z; hv[7] = h1.w;
                }
                x_reg[q][0] = fmaf(hc_fast_sig(uv0.x), hv[0] * rs * nw[0], x_reg[q][0]);
                x_reg[q][1] = fmaf(hc_fast_sig(uv0.y), hv[1] * rs * nw[1], x_reg[q][1]);
                x_reg[q][2] = fmaf(hc_fast_sig(uv0.z), hv[2] * rs * nw[2], x_reg[q][2]);
                x_reg[q][3] = fmaf(hc_fast_sig(uv0.w), hv[3] * rs * nw[3], x_reg[q][3]);
                x_reg[q][4] = fmaf(hc_fast_sig(uv1.x), hv[4] * rs * nw[4], x_reg[q][4]);
                x_reg[q][5] = fmaf(hc_fast_sig(uv1.y), hv[5] * rs * nw[5], x_reg[q][5]);
                x_reg[q][6] = fmaf(hc_fast_sig(uv1.z), hv[6] * rs * nw[6], x_reg[q][6]);
                x_reg[q][7] = fmaf(hc_fast_sig(uv1.w), hv[7] * rs * nw[7], x_reg[q][7]);
            }
        }
        if (c < 3) __syncthreads();
    }

    __syncthreads();
    const bool want_rot = (xr_out != nullptr) || (xr_i8_out != nullptr && xr_xs_out != nullptr);
#pragma unroll
    for (int q = 0; q < kNq; ++q) {
        const int lt = q * 16 + ct, tk = tok0 + lt;
        if (tk < N) {
            const float4 v0 = make_float4(x_reg[q][0] * 0.25f, x_reg[q][1] * 0.25f, x_reg[q][2] * 0.25f, x_reg[q][3] * 0.25f);
            const float4 v1 = make_float4(x_reg[q][4] * 0.25f, x_reg[q][5] * 0.25f, x_reg[q][6] * 0.25f, x_reg[q][7] * 0.25f);
            if (x_out) {
                float4* xp = reinterpret_cast<float4*>(x_out + static_cast<size_t>(tk) * D + d0_blk + cd);
                xp[0] = v0; xp[1] = v1;
            }
            if (want_rot) {
                float4* sp = reinterpret_cast<float4*>(&smem.x_sh[lt][cd]);
                sp[0] = v0; sp[1] = v1;
            }
        }
    }
    if (want_rot) {
        __syncthreads();
        const int hw = lane >> 4, hl = lane & 15;
#pragma unroll
        for (int it = 0; it < (TN / 8); ++it) {
            const int lt = warp * (TN / 8) + it, tk = tok0 + lt;
            if (tk < N) {
                const float4 v4 = *reinterpret_cast<const float4*>(&smem.x_sh[lt][lane * 4]);
                float v[4] = {v4.x, v4.y, v4.z, v4.w};
                dk::fwht128_warp(v, lane);
                if (xr_i8_out && xr_xs_out) {
                    float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
                    for (int off = 8; off >= 1; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
                    const float inv = am > 0.0f ? 127.0f / am : 0.0f;
                    const float r0 = rintf(v[0] * inv), r1 = rintf(v[1] * inv), r2 = rintf(v[2] * inv), r3 = rintf(v[3] * inv);
                    const uint32_t pk = (static_cast<uint32_t>(static_cast<int>(r0)) & 0xFFu) |
                                        ((static_cast<uint32_t>(static_cast<int>(r1)) & 0xFFu) << 8) |
                                        ((static_cast<uint32_t>(static_cast<int>(r2)) & 0xFFu) << 16) |
                                        ((static_cast<uint32_t>(static_cast<int>(r3)) & 0xFFu) << 24);
                    *reinterpret_cast<uint32_t*>(xr_i8_out + static_cast<size_t>(tk) * D + d0_blk + lane * 4) = pk;
                    if (hl == 0) xr_xs_out[static_cast<size_t>(tk) * (D >> 6) + (d0_blk >> 6) + hw] = am / 127.0f;
                } else if (xr_out) {
                    *reinterpret_cast<float4*>(xr_out + static_cast<size_t>(tk) * D + d0_blk + lane * 4) =
                        make_float4(v[0], v[1], v[2], v[3]);
                }
            }
        }
    }
#endif
}

template <bool H_BF16>
bool run_hc_prefill_halo_impl(void* h_ptr, const float* y_prev, const float* raw_prev, const float* norm_w,
                              const uint8_t* w_down, const uint8_t* w_up, const uint8_t* w_inj,
                              int hc, int D, int rank, float eps, int N, float* rot_scratch,
                              float* u_scratch, float* t, float* trot_scratch, float* raw, float* x, float* xr_out, cudaStream_t s,
                              int8_t* xr_i8_out = nullptr, float* xr_xs_out = nullptr) {
    (void)t;
    if (hc != 4 || D != 2048 || rank != 256 || N < 4 || !w_down || !w_up || !rot_scratch || !u_scratch || !trot_scratch) return false;
    auto al256 = [](size_t v) { return (v + 255) & ~size_t(255); };
    uint8_t* rb = reinterpret_cast<uint8_t*>(rot_scratch);
    const size_t n = static_cast<size_t>(N);
    int8_t* rot_i8 = reinterpret_cast<int8_t*>(rb);
    size_t roff = al256(n * 8192);
    float* rot_xs = reinterpret_cast<float*>(rb + roff);
    roff += al256(n * 128 * sizeof(float));
    float* rstd = reinterpret_cast<float*>(rb + roff);
    roff += al256(n * 4 * sizeof(float));
    float* raw_part = (w_inj && raw) ? reinterpret_cast<float*>(rb + roff) : nullptr;

    uint8_t* tb = reinterpret_cast<uint8_t*>(trot_scratch);
    int8_t* trot_i8 = reinterpret_cast<int8_t*>(tb);
    float* trot_xs = reinterpret_cast<float*>(tb + al256(n * 256));

    // Pass 1: Register-only norm + fwht128 + i8 quant + optional fused in-place hc_inject + fused w_inj v_dot4!
    if (y_prev && raw_prev) {
        k_hc_p1_pf<true, H_BF16><<<dim3(4, static_cast<unsigned>(N)), 256, 0, s>>>(
            h_ptr, y_prev, raw_prev, norm_w, D, eps, rot_i8, rot_xs, rstd, raw_part ? w_inj : nullptr, raw_part);
    } else {
        k_hc_p1_pf<false, H_BF16><<<dim3(4, static_cast<unsigned>(N)), 256, 0, s>>>(
            h_ptr, nullptr, nullptr, norm_w, D, eps, rot_i8, rot_xs, rstd, raw_part ? w_inj : nullptr, raw_part);
    }

    // Pass 2: Split-K INT8 WMMA directly from file-form S8_K w_down -> u_scratch (part)
    const int nz = (N <= 16) ? 8 : ((N >= 256) ? 2 : 4);
    if (N <= 16) {
        k_hc_p2_down_n16<<<dim3(8u, 1u, static_cast<unsigned>(nz)), 64, 0, s>>>(
            w_down, N, rot_i8, rot_xs, u_scratch, nz);
    } else {
        k_hc_p2_down_sk_pf<<<dim3(4u, static_cast<unsigned>((N + 127) / 128), static_cast<unsigned>(nz)), 256, 0, s>>>(
            w_down, N, rot_i8, rot_xs, u_scratch, nz);
    }

    // Pass 3: Split-K reduce + silu(t / 4) + fwht128 + i8 quant -> trot_i8/xs (+ deterministic 4-branch raw_part reduce -> raw)
    k_hc_p3_sk_pf<<<static_cast<unsigned>(N), 64, 0, s>>>(u_scratch, N, nz, trot_i8, trot_xs, raw_part, raw_part ? raw : nullptr);

    // Pass 4: 128x16 (N<=16) / 128x32 (N>16) SWIZ4 double-buffered s_A INT8 WMMA up_mix + optional fused fwht128 -> x (+ xr or direct INT8 xr_i8/xs)
    const unsigned ndb = static_cast<unsigned>(D >> 7);
    if (N <= 16) {
        k_hc_p4_up_mix_swiz4_pf<H_BF16, 16><<<ndb, 256, 0, s>>>(
            w_up, trot_i8, trot_xs, h_ptr, norm_w, rstd, D, N, x, xr_out, xr_i8_out, xr_xs_out);
    } else {
        const unsigned ntb = static_cast<unsigned>((N + 31) >> 5);
        k_hc_p4_up_mix_swiz4_pf<H_BF16, 32><<<ntb * ndb, 256, 0, s>>>(
            w_up, trot_i8, trot_xs, h_ptr, norm_w, rstd, D, N, x, xr_out, xr_i8_out, xr_xs_out);
    }
    return true;
}
#endif  // STRATA_USE_HIP

// ---- STRATA_HALO_Q4 Stage 3 (FAST only): Barrier-free WPR=1 (K <= 2048) Q8_1 + v_dot4 dense S8_K GEMVs & fused SwiGLU
strata::ling32::gpu::Q8Blk* g_halo_q8_buf = nullptr;
int g_halo_q8_cap = 0;
bool g_halo_q8_from_pool = false;

template <int WPR, int NT, int RB>
__global__ void __launch_bounds__(128) k_s8f_q8_halo(const uint8_t* __restrict__ W, int rows, int K, const strata::ling32::gpu::Q8Blk* __restrict__ xq, int nv,
                                                     float* __restrict__ out, int out_stride) {
    constexpr int RPB = 4 / WPR;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row_in_block = warp / WPR, part = warp % WPR;
    const int row0 = (blockIdx.x * RPB + row_in_block) * RB;
    const int nsb = K >> 8, ngr = K >> 6;
    const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8, l8 = (lane & 7) * 8;
    float acc[RB][NT];
#pragma unroll
    for (int r = 0; r < RB; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[r][t] = 0.0f;
    if (row0 < rows) {
#pragma unroll 1
        for (int sb = part; sb < nsb; sb += WPR) {
            uint32_t ww[RB][2];
            float eff[RB];
#pragma unroll
            for (int r = 0; r < RB; ++r) {
                const int rr = min(row0 + r, rows - 1);
                ld_s8f(W + (static_cast<size_t>(rr) * nsb + sb) * 262, g, idx0, ww[r], eff[r]);
            }
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (NT > 8 && t >= nv) break;
                const strata::ling32::gpu::Q8Blk& xb = xq[static_cast<size_t>(t) * ngr + sb * 4 + g];
                const int2 x01 = *reinterpret_cast<const int2*>(xb.qs + l8);
                const float xd = xb.d;
#pragma unroll
                for (int r = 0; r < RB; ++r) {
                    int isum = hc_dp4a(static_cast<int>(ww[r][0]), x01.x, 0);
                    isum = hc_dp4a(static_cast<int>(ww[r][1]), x01.y, isum);
                    acc[r][t] = fmaf(eff[r] * xd, static_cast<float>(isum), acc[r][t]);
                }
            }
        }
    }
    if constexpr (WPR == 1) {
#pragma unroll
        for (int r = 0; r < RB; ++r) {
            if (row0 + r < rows) {
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    if (NT > 8 && t >= nv) break;
                    const float s = hc_dpp_reduce_f32_lane0(acc[r][t]);
                    if (lane == 0) out[static_cast<size_t>(t) * out_stride + row0 + r] = s;
                }
            }
        }
    } else {
        __shared__ float part_sum[4][RB][NT];
#pragma unroll
        for (int r = 0; r < RB; ++r)
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (NT > 8 && t >= nv) break;
                const float s = hc_dpp_reduce_f32_lane0(acc[r][t]);
                if (lane == 0) part_sum[warp][r][t] = s;
            }
        __syncthreads();
        if (lane == 0 && part == 0 && row0 < rows) {
#pragma unroll
            for (int r = 0; r < RB; ++r)
                if (row0 + r < rows)
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        if (NT > 8 && t >= nv) break;
                        float v = part_sum[warp][r][t];
#pragma unroll
                        for (int p = 1; p < WPR; ++p) v += part_sum[warp + p][r][t];
                        out[static_cast<size_t>(t) * out_stride + row0 + r] = v;
                    }
        }
    }
}

// Single-launch in-register Q8 + v_dot4 GEMV for small-K (K <= 512, N <= 2): eliminates 1-block quant_q8 launch overhead!
template <int NT, int RB>
__global__ void __launch_bounds__(128) k_s8f_q8_inreg(const uint8_t* __restrict__ W, int rows, int K, const float* __restrict__ x, float* __restrict__ out, int out_stride) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (static_cast<int>(blockIdx.x) * 4 + warp) * RB;
    if (row0 >= rows) return;
    const int nsb = K >> 8;
    const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    float acc[RB][NT];
#pragma unroll
    for (int r = 0; r < RB; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[r][t] = 0.0f;
#pragma unroll 2
    for (int sb = 0; sb < nsb; ++sb) {
        uint32_t ww[RB][2];
        float eff[RB];
#pragma unroll
        for (int r = 0; r < RB; ++r) {
            const int rr = min(row0 + r, rows - 1);
            ld_s8f(W + (static_cast<size_t>(rr) * nsb + sb) * 262, g, idx0, ww[r], eff[r]);
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * K + sb * 256 + idx0);
            const float4 xa = xp[0], xb = xp[1];
            const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
            float am = fmaxf(fmaxf(fmaxf(fabsf(xs[0]), fabsf(xs[1])), fmaxf(fabsf(xs[2]), fabsf(xs[3]))),
                             fmaxf(fmaxf(fabsf(xs[4]), fabsf(xs[5])), fmaxf(fabsf(xs[6]), fabsf(xs[7]))));
            am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
            am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
            am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 4));
            const float dx = am * (1.0f / 127.0f);
            const float inv = am > 0.0f ? (127.0f / am) : 0.0f;
            uint32_t xq0 = 0u, xq1 = 0u;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                xq0 |= (static_cast<uint32_t>(max(-127, min(127, __float2int_rn(xs[j] * inv)))) & 0xFFu) << (8 * j);
                xq1 |= (static_cast<uint32_t>(max(-127, min(127, __float2int_rn(xs[4 + j] * inv)))) & 0xFFu) << (8 * j);
            }
#pragma unroll
            for (int r = 0; r < RB; ++r) {
                int isum = hc_dp4a(static_cast<int>(ww[r][0]), static_cast<int>(xq0), 0);
                isum = hc_dp4a(static_cast<int>(ww[r][1]), static_cast<int>(xq1), isum);
                acc[r][t] = fmaf(eff[r] * dx, static_cast<float>(isum), acc[r][t]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < RB; ++r)
        if (row0 + r < rows)
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float s = hc_dpp_reduce_f32_lane0(acc[r][t]);
                if (lane == 0) out[static_cast<size_t>(t) * out_stride + row0 + r] = s;
            }
}

template <int NT>
void launch_s8f_q8(const uint8_t* W, int rows, int K, const strata::ling32::gpu::Q8Blk* xq, int nv, float* out, int out_stride, cudaStream_t s) {
    const int nsb = K >> 8;
#if defined(STRATA_USE_HIP)
    // On 12-CU (6-WGP) gfx1103: RB=1 WPR=1 gives low VGPRs (<=52, 0 spills), 4-warp lockstep L1 sharing of xq, and ZERO LDS/barriers!
    if (halo_q4_is_gfx1103() && rows >= 192) {
        k_s8f_q8_halo<1, NT, 1><<<(rows + 3) / 4, 128, 0, s>>>(W, rows, K, xq, nv, out, out_stride);
        return;
    }
#endif
    constexpr int RB = (NT <= 2) ? 1 : 2;
    if (nsb >= 32) {
        k_s8f_q8_halo<4, NT, RB><<<(rows + RB - 1) / RB, 128, 0, s>>>(W, rows, K, xq, nv, out, out_stride);
    } else if (nsb >= 16) {
        k_s8f_q8_halo<2, NT, RB><<<(rows + 2 * RB - 1) / (2 * RB), 128, 0, s>>>(W, rows, K, xq, nv, out, out_stride);
    } else {
        k_s8f_q8_halo<1, NT, RB><<<(rows + 4 * RB - 1) / (4 * RB), 128, 0, s>>>(W, rows, K, xq, nv, out, out_stride);
    }
}

// Sparse row-indexed S8_K Q8_1 + v_dot4 GEMV: reads src_row = row_ids[out_row] once per warp (scalar SGPR)
// and streams full 2,096 B contiguous S8_K rows directly from tgt->head with zero weight duplication.
template <int WPR, int NT, int RB>
__global__ void __launch_bounds__(128) k_s8f_q8_halo_idx(const uint8_t* __restrict__ W, const int32_t* __restrict__ row_ids,
                                                         int rows, int K, const strata::ling32::gpu::Q8Blk* __restrict__ xq, int nv,
                                                         float* __restrict__ out, int out_stride) {
    constexpr int RPB = 4 / WPR;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row_in_block = warp / WPR, part = warp % WPR;
    const int row0 = (blockIdx.x * RPB + row_in_block) * RB;
    const int nsb = K >> 8, ngr = K >> 6;
    const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8, l8 = (lane & 7) * 8;
    float acc[RB][NT];
#pragma unroll
    for (int r = 0; r < RB; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[r][t] = 0.0f;
    if (row0 < rows) {
        int src_row[RB];
#pragma unroll
        for (int r = 0; r < RB; ++r) {
            const int rr = min(row0 + r, rows - 1);
            src_row[r] = row_ids[rr];
        }
#pragma unroll 1
        for (int sb = part; sb < nsb; sb += WPR) {
            uint32_t ww[RB][2];
            float eff[RB];
#pragma unroll
            for (int r = 0; r < RB; ++r) {
                ld_s8f(W + (static_cast<size_t>(src_row[r]) * nsb + sb) * 262, g, idx0, ww[r], eff[r]);
            }
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (NT > 4 && t >= nv) break;
                const strata::ling32::gpu::Q8Blk& xb = xq[static_cast<size_t>(t) * ngr + sb * 4 + g];
                const int2 x01 = *reinterpret_cast<const int2*>(xb.qs + l8);
                const float xd = xb.d;
#pragma unroll
                for (int r = 0; r < RB; ++r) {
                    int isum = hc_dp4a(static_cast<int>(ww[r][0]), x01.x, 0);
                    isum = hc_dp4a(static_cast<int>(ww[r][1]), x01.y, isum);
                    acc[r][t] = fmaf(eff[r] * xd, static_cast<float>(isum), acc[r][t]);
                }
            }
        }
    }
    if constexpr (WPR == 1) {
#pragma unroll
        for (int r = 0; r < RB; ++r) {
            if (row0 + r < rows) {
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    if (NT > 4 && t >= nv) break;
                    const float s = hc_dpp_reduce_f32_lane0(acc[r][t]);
                    if (lane == 0) out[static_cast<size_t>(t) * out_stride + row0 + r] = s;
                }
            }
        }
    } else {
        __shared__ float part_sum[4][RB][NT];
#pragma unroll
        for (int r = 0; r < RB; ++r)
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (NT > 4 && t >= nv) break;
                const float s = hc_dpp_reduce_f32_lane0(acc[r][t]);
                if (lane == 0) part_sum[warp][r][t] = s;
            }
        __syncthreads();
        if (lane == 0 && part == 0 && row0 < rows) {
#pragma unroll
            for (int r = 0; r < RB; ++r)
                if (row0 + r < rows)
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        if (NT > 4 && t >= nv) break;
                        float v = part_sum[warp][r][t];
#pragma unroll
                        for (int p = 1; p < WPR; ++p) v += part_sum[warp + p][r][t];
                        out[static_cast<size_t>(t) * out_stride + row0 + r] = v;
                    }
        }
    }
}

// Fallback F32-activation sparse row-indexed S8_K GEMV (used only if no Q8 scratch buffer is available).
__global__ void __launch_bounds__(128) k_s8f_f32_halo_idx(const uint8_t* __restrict__ W, const int32_t* __restrict__ row_ids,
                                                          int rows, int K, const float* __restrict__ x, int N,
                                                          float* __restrict__ out, int out_stride) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = static_cast<int>(blockIdx.x) * 4 + warp;
    if (r >= rows) return;
    const int src_row = row_ids[r];
    const int nsb = K >> 8;
    const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    for (int t = 0; t < N; ++t) {
        const float* xt = x + static_cast<size_t>(t) * K;
        float acc = 0.0f;
        for (int sb = 0; sb < nsb; ++sb) {
            uint32_t ww[2];
            float eff;
            ld_s8f(W + (static_cast<size_t>(src_row) * nsb + sb) * 262, g, idx0, ww, eff);
            const float4* xp = reinterpret_cast<const float4*>(xt + sb * 256 + idx0);
            const float4 xa = xp[0], xb = xp[1];
            float dot = 0.0f;
            dot = fmaf(static_cast<float>(static_cast<int8_t>(ww[0] & 0xFFu)), xa.x, dot);
            dot = fmaf(static_cast<float>(static_cast<int8_t>((ww[0] >> 8) & 0xFFu)), xa.y, dot);
            dot = fmaf(static_cast<float>(static_cast<int8_t>((ww[0] >> 16) & 0xFFu)), xa.z, dot);
            dot = fmaf(static_cast<float>(static_cast<int8_t>((ww[0] >> 24) & 0xFFu)), xa.w, dot);
            dot = fmaf(static_cast<float>(static_cast<int8_t>(ww[1] & 0xFFu)), xb.x, dot);
            dot = fmaf(static_cast<float>(static_cast<int8_t>((ww[1] >> 8) & 0xFFu)), xb.y, dot);
            dot = fmaf(static_cast<float>(static_cast<int8_t>((ww[1] >> 16) & 0xFFu)), xb.z, dot);
            dot = fmaf(static_cast<float>(static_cast<int8_t>((ww[1] >> 24) & 0xFFu)), xb.w, dot);
            acc = fmaf(eff, dot, acc);
        }
        const float s = hc_dpp_reduce_f32_lane0(acc);
        if (lane == 0) out[static_cast<size_t>(t) * out_stride + r] = s;
    }
}

template <int NT>
void launch_s8f_q8_idx(const uint8_t* W, const int32_t* row_ids, int rows, int K,
                       const strata::ling32::gpu::Q8Blk* xq, int nv, float* out, int out_stride, cudaStream_t s) {
    const int nsb = K >> 8;
#if defined(STRATA_USE_HIP)
    if (halo_q4_is_gfx1103() && rows >= 192) {
        k_s8f_q8_halo_idx<1, NT, 1><<<(rows + 3) / 4, 128, 0, s>>>(W, row_ids, rows, K, xq, nv, out, out_stride);
        return;
    }
#endif
    constexpr int RB = (NT <= 2) ? 1 : 2;
    if (nsb >= 32) {
        k_s8f_q8_halo_idx<4, NT, RB><<<(rows + RB - 1) / RB, 128, 0, s>>>(W, row_ids, rows, K, xq, nv, out, out_stride);
    } else if (nsb >= 16) {
        k_s8f_q8_halo_idx<2, NT, RB><<<(rows + 2 * RB - 1) / (2 * RB), 128, 0, s>>>(W, row_ids, rows, K, xq, nv, out, out_stride);
    } else {
        k_s8f_q8_halo_idx<1, NT, RB><<<(rows + 4 * RB - 1) / (4 * RB), 128, 0, s>>>(W, row_ids, rows, K, xq, nv, out, out_stride);
    }
}

// Fast 2-byte-aligned S4_K / S5_K / S6_K weight loader + Q8_1 v_dot4 dense GEMV (custom tighter-quantized dense layers & S4_K MTP screen heads)
template <int CODE>
__device__ __forceinline__ void ld_skf(const uint8_t* sbp, int g, int idx0, uint32_t ww[2], float& eff) {
#if defined(__GFX11__) || defined(__GFX12__)
    const uint64_t hdr = hc_ld64_a2(sbp);
    const float Dh = __half2float(__ushort_as_half(static_cast<unsigned short>(hdr & 0xFFFFu)));
    eff = Dh * div255_hc_fast(static_cast<uint32_t>((hdr >> (16 + (g << 3))) & 0xFFu));
    const uint8_t* pl = sbp + 6;
    const uint32_t lo4 = hc_ld32_a2(pl + (idx0 >> 1));
    uint32_t a = (lo4 & 0x0Fu) | ((lo4 & 0xF0u) << 4) | ((lo4 & 0x0F00u) << 8) | ((lo4 & 0xF000u) << 12);
    uint32_t b = ((lo4 >> 16) & 0x0Fu) | (((lo4 >> 16) & 0xF0u) << 4) | (((lo4 >> 16) & 0x0F00u) << 8) | (((lo4 >> 16) & 0xF000u) << 12);
    if constexpr (CODE == 5) {
        const uint32_t hb = pl[128 + (idx0 >> 3)];
        a |= ((hb & 1u) << 4) | (((hb >> 1) & 1u) << 12) | (((hb >> 2) & 1u) << 20) | (((hb >> 3) & 1u) << 28);
        b |= (((hb >> 4) & 1u) << 4) | (((hb >> 5) & 1u) << 12) | (((hb >> 6) & 1u) << 20) | (((hb >> 7) & 1u) << 28);
    } else if constexpr (CODE == 6) {
        const uint32_t h01 = *reinterpret_cast<const uint16_t*>(pl + 128 + (idx0 >> 2));
        const uint32_t h0 = h01 & 0xFFu, h1 = h01 >> 8;
        a |= ((h0 & 3u) << 4) | (((h0 >> 2) & 3u) << 12) | (((h0 >> 4) & 3u) << 20) | (((h0 >> 6) & 3u) << 28);
        b |= ((h1 & 3u) << 4) | (((h1 >> 2) & 3u) << 12) | (((h1 >> 4) & 3u) << 20) | (((h1 >> 6) & 3u) << 28);
    }
    ww[0] = a;
    ww[1] = b;
#else
    const float Dh = __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(sbp)));
    eff = Dh * div255_hc_fast(sbp[2 + g]);
    dk::load_w8<CODE>(sbp + 6, idx0, ww);
#endif
}

template <int CODE, int WPR, int NT>
__global__ void __launch_bounds__(128) k_skf_q8_halo(const uint8_t* __restrict__ W, int rows, int K, const strata::ling32::gpu::Q8Blk* __restrict__ xq, int nv,
                                                     float* __restrict__ out, int out_stride) {
    constexpr int RPB = 4 / WPR;
    constexpr int kSbBytes = dk::Sk<CODE>::kBytes;
    constexpr float kHalfDiv8 = dk::Sk<CODE>::kHalf * 0.125f;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row_in_block = warp / WPR, part = warp % WPR;
    const int row = static_cast<int>(blockIdx.x) * RPB + row_in_block;
    const int nsb = K >> 8, ngr = K >> 6;
    const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8, l8 = (lane & 7) * 8;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    if (row < rows) {
        const uint8_t* wr = W + static_cast<size_t>(row) * nsb * kSbBytes;
#pragma unroll 1
        for (int sb = part; sb < nsb; sb += WPR) {
            uint32_t ww[2];
            float eff;
            ld_skf<CODE>(wr + static_cast<size_t>(sb) * kSbBytes, g, idx0, ww, eff);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (NT > 8 && t >= nv) break;
                const strata::ling32::gpu::Q8Blk& xb = xq[static_cast<size_t>(t) * ngr + sb * 4 + g];
                const int2 x01 = *reinterpret_cast<const int2*>(xb.qs + l8);
                int isum = hc_dp4a(static_cast<int>(ww[0]), x01.x, 0);
                isum = hc_dp4a(static_cast<int>(ww[1]), x01.y, isum);
                acc[t] = fmaf(eff, fmaf(xb.d, static_cast<float>(isum), -kHalfDiv8 * xb.s), acc[t]);
            }
        }
    }
    if constexpr (WPR == 1) {
        if (row < rows) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (NT > 8 && t >= nv) break;
                const float s = hc_dpp_reduce_f32_lane0(acc[t]);
                if (lane == 0) out[static_cast<size_t>(t) * out_stride + row] = s;
            }
        }
    } else {
        __shared__ float part_sum[4][NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (NT > 8 && t >= nv) break;
            const float s = hc_dpp_reduce_f32_lane0(acc[t]);
            if (lane == 0) part_sum[warp][t] = s;
        }
        __syncthreads();
        if (lane == 0 && part == 0 && row < rows) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (NT > 8 && t >= nv) break;
                float v = part_sum[warp][t];
#pragma unroll
                for (int p = 1; p < WPR; ++p) v += part_sum[warp + p][t];
                out[static_cast<size_t>(t) * out_stride + row] = v;
            }
        }
    }
}

template <int CODE, int NT>
void launch_skf_q8(const uint8_t* W, int rows, int K, const strata::ling32::gpu::Q8Blk* xq, int nv, float* out, int out_stride, cudaStream_t s) {
    k_skf_q8_halo<CODE, 1, NT><<<(rows + 3) / 4, 128, 0, s>>>(W, rows, K, xq, nv, out, out_stride);
}

template <int CODE>
void dispatch_skf_q8(const uint8_t* W, int rows, int K, const strata::ling32::gpu::Q8Blk* q8x, int N, float* out, int out_stride, cudaStream_t s) {
    switch (N) {
        case 1: launch_skf_q8<CODE, 1>(W, rows, K, q8x, 1, out, out_stride, s); break;
        case 2: launch_skf_q8<CODE, 2>(W, rows, K, q8x, 2, out, out_stride, s); break;
        case 3: launch_skf_q8<CODE, 3>(W, rows, K, q8x, 3, out, out_stride, s); break;
        case 4: launch_skf_q8<CODE, 4>(W, rows, K, q8x, 4, out, out_stride, s); break;
        case 5: launch_skf_q8<CODE, 5>(W, rows, K, q8x, 5, out, out_stride, s); break;
        case 6: launch_skf_q8<CODE, 6>(W, rows, K, q8x, 6, out, out_stride, s); break;
        case 7: launch_skf_q8<CODE, 7>(W, rows, K, q8x, 7, out, out_stride, s); break;
        case 8: launch_skf_q8<CODE, 8>(W, rows, K, q8x, 8, out, out_stride, s); break;
        default: launch_skf_q8<CODE, 16>(W, rows, K, q8x, N, out, out_stride, s); break;
    }
}

template <int NT>
__global__ void __launch_bounds__(128) k_gemv2_swiglu_s8_q8(const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu, int rows, int K,
                                                            const strata::ling32::gpu::Q8Blk* __restrict__ xq, int nv, float* __restrict__ out, int out_stride) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= rows) return;
    const int nsb = K >> 8, ngr = K >> 6;
    const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8, l8 = (lane & 7) * 8;
    const uint8_t* wg_r = Wg + static_cast<size_t>(row) * nsb * 262;
    const uint8_t* wu_r = Wu + static_cast<size_t>(row) * nsb * 262;
    float ag[NT], au[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) { ag[t] = 0.0f; au[t] = 0.0f; }
#pragma unroll 1
    for (int sb = 0; sb < nsb; ++sb) {
        uint32_t wwg[2], wwu[2];
        float effg, effu;
        ld_s8f(wg_r + static_cast<size_t>(sb) * 262, g, idx0, wwg, effg);
        ld_s8f(wu_r + static_cast<size_t>(sb) * 262, g, idx0, wwu, effu);
        if constexpr (NT == 8) {
#pragma unroll
            for (int tb = 0; tb < 8; tb += 4) {
                int2 x01[4];
                float xd[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const strata::ling32::gpu::Q8Blk& xb = xq[static_cast<size_t>(tb + k) * ngr + sb * 4 + g];
                    x01[k] = *reinterpret_cast<const int2*>(xb.qs + l8);
                    xd[k] = xb.d;
                }
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    int ig = hc_dp4a(static_cast<int>(wwg[0]), x01[k].x, 0);
                    ig = hc_dp4a(static_cast<int>(wwg[1]), x01[k].y, ig);
                    int iu = hc_dp4a(static_cast<int>(wwu[0]), x01[k].x, 0);
                    iu = hc_dp4a(static_cast<int>(wwu[1]), x01[k].y, iu);
                    ag[tb + k] = fmaf(effg * xd[k], static_cast<float>(ig), ag[tb + k]);
                    au[tb + k] = fmaf(effu * xd[k], static_cast<float>(iu), au[tb + k]);
                }
            }
        } else {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (NT > 8 && t >= nv) break;
                const strata::ling32::gpu::Q8Blk& xb = xq[static_cast<size_t>(t) * ngr + sb * 4 + g];
                const int2 x01 = *reinterpret_cast<const int2*>(xb.qs + l8);
                const float xd = xb.d;
                int ig = hc_dp4a(static_cast<int>(wwg[0]), x01.x, 0);
                ig = hc_dp4a(static_cast<int>(wwg[1]), x01.y, ig);
                int iu = hc_dp4a(static_cast<int>(wwu[0]), x01.x, 0);
                iu = hc_dp4a(static_cast<int>(wwu[1]), x01.y, iu);
                ag[t] = fmaf(effg * xd, static_cast<float>(ig), ag[t]);
                au[t] = fmaf(effu * xd, static_cast<float>(iu), au[t]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        if (NT > 8 && t >= nv) break;
        const float sg = hc_dpp_reduce_f32_lane0(ag[t]);
        const float su = hc_dpp_reduce_f32_lane0(au[t]);
        if (lane == 0) out[static_cast<size_t>(t) * out_stride + row] = hc_fast_silu(sg) * su;
    }
}

}  // namespace

void hc_inject_read_fused_fn_halo(float* h, const float* y_prev, const float* raw_prev, const float* norm_w,
                                  const uint8_t* w_down, const uint8_t* w_up, const uint8_t* w_inj,
                                  int hc, int D, int rank, float eps, int N, float* hn, float* rot,
                                  float* t, float* raw, float* x, cudaStream_t s) {
    using Fn = void (*)(const uint8_t*, int, const uint8_t*, int, int, const float*, float*, float*, cudaStream_t);
    static constexpr Fn kSplit[9] = {nullptr,          run_split2f_halo_n<1>, run_split2f_halo_n<2>, run_split2f_halo_n<3>, run_split2f_halo_n<4>,
                                     run_split2f_halo_n<5>, run_split2f_halo_n<6>, run_split2f_halo_n<7>, run_split2f_halo_n<8>};
    if (N < 1) return;
    if (N > 64) N = 64;
    if (y_prev && raw_prev) {
        k_hc_norm_rot_t<true><<<dim3(hc, N), 256, 0, s>>>(h, y_prev, raw_prev, norm_w, hc, D, eps, hn, rot);
    } else {
        k_hc_norm_rot<<<dim3(hc, N), 256, 0, s>>>(h, norm_w, hc, D, eps, hn, rot);
    }
    if (N <= 8) kSplit[N](w_down, rank, w_inj, hc, hc * D, rot, t, raw, s);
    else k_s8_split2f_tile16<<<dim3(rank + (w_inj ? hc : 0), (N + 15) / 16), 128, 0, s>>>(w_down, rank, w_inj ? w_inj : w_down, hc, hc * D, N, rot, t, raw);
    launch_hc_up_mfn(t, w_up, hn, hc, D, N, 1.0f / static_cast<float>(hc), x, s);
}

void hc_read_fused_fn_halo(const float* h, const float* norm_w, const uint8_t* w_down, const uint8_t* w_up, const uint8_t* w_inj, int hc, int D, int rank, float eps, int N, float* hn, float* rot,
                      float* t, float* raw, float* x, cudaStream_t s) {
    hc_inject_read_fused_fn_halo(const_cast<float*>(h), nullptr, nullptr, norm_w, w_down, w_up, w_inj, hc, D, rank, eps, N, hn, rot, t, raw, x, s);
}

void hc_inject_read_fused_fn_q8(float* h, const float* y_prev, const float* raw_prev, const float* norm_w,
                                const uint8_t* w_down, const uint8_t* w_up, const uint8_t* w_inj,
                                int hc, int D, int rank, float eps, int N, float* hn, float* rot,
                                float* t, float* raw, float* x, cudaStream_t s) {
    using FnQ8 = void (*)(const uint8_t*, int, const uint8_t*, int, int, const strata::ling32::gpu::Q8Blk*, float*, float*, cudaStream_t);
    static constexpr FnQ8 kSplitQ8[9] = {nullptr,             run_split2f_q8_n<1>, run_split2f_q8_n<2>, run_split2f_q8_n<3>, run_split2f_q8_n<4>,
                                         run_split2f_q8_n<5>, run_split2f_q8_n<6>, run_split2f_q8_n<7>, run_split2f_q8_n<8>};
    if (N < 1) return;
    if (N > 64) N = 64;
    auto* xq = reinterpret_cast<strata::ling32::gpu::Q8Blk*>(rot);
    if (y_prev && raw_prev) {
        k_hc_norm_rot_q8_t<true><<<dim3(hc, N), 256, 0, s>>>(h, y_prev, raw_prev, norm_w, hc, D, eps, hn, xq);
    } else {
        k_hc_norm_rot_q8_t<false><<<dim3(hc, N), 256, 0, s>>>(h, nullptr, nullptr, norm_w, hc, D, eps, hn, xq);
    }
    if (N <= 8) {
        kSplitQ8[N](w_down, rank, w_inj, hc, hc * D, xq, t, raw, s);
    } else {
        const int rows_b = w_inj ? hc : 0;
        const unsigned gridx = static_cast<unsigned>((rank + rows_b + 3) / 4);
        k_s8_split2f_q8_wpr2_rb2<8><<<dim3(gridx, static_cast<unsigned>((N + 7) / 8)), 128, 0, s>>>(w_down, rank, w_inj ? w_inj : w_down, rows_b, hc * D, N, xq, t, raw);
    }
    launch_hc_up_q8(t, w_up, hn, hc, D, N, 1.0f / static_cast<float>(hc), x, s);
}

void hc_read_fused_fn_q8(const float* h, const float* norm_w, const uint8_t* w_down, const uint8_t* w_up, const uint8_t* w_inj, int hc, int D, int rank, float eps, int N, float* hn, float* rot,
                         float* t, float* raw, float* x, cudaStream_t s) {
    hc_inject_read_fused_fn_q8(const_cast<float*>(h), nullptr, nullptr, norm_w, w_down, w_up, w_inj, hc, D, rank, eps, N, hn, rot, t, raw, x, s);
}

bool hc_read_prefill_halo(const float* h, const float* norm_w, const uint8_t* w_down, const uint8_t* w_up, const uint8_t* w_inj, int hc, int D, int rank, float eps, int N, float* rot_scratch,
                          float* u_scratch, float* t, float* trot_scratch, float* raw, float* x, cudaStream_t s, float* xr_out) {
    return hc_inject_read_prefill_halo(const_cast<float*>(h), nullptr, nullptr, norm_w, w_down, w_up, w_inj, hc, D, rank, eps, N, rot_scratch, u_scratch, t, trot_scratch, raw, x, s, xr_out);
}

bool hc_inject_read_prefill_halo(float* h, const float* y_prev, const float* raw_prev, const float* norm_w,
                                 const uint8_t* w_down, const uint8_t* w_up, const uint8_t* w_inj,
                                 int hc, int D, int rank, float eps, int N, float* rot_scratch,
                                 float* u_scratch, float* t, float* trot_scratch, float* raw, float* x, cudaStream_t s, float* xr_out) {
#if defined(STRATA_USE_HIP)
    return run_hc_prefill_halo_impl<false>(h, y_prev, raw_prev, norm_w, w_down, w_up, w_inj, hc, D, rank, eps, N,
                                           rot_scratch, u_scratch, t, trot_scratch, raw, x, xr_out, s);
#else
    (void)h; (void)y_prev; (void)raw_prev; (void)norm_w; (void)w_down; (void)w_up; (void)w_inj; (void)hc; (void)D; (void)rank; (void)eps; (void)N;
    (void)rot_scratch; (void)u_scratch; (void)t; (void)trot_scratch; (void)raw; (void)x; (void)xr_out; (void)s;
    return false;
#endif
}

bool hc_inject_read_prefill_halo_f32_i8(float* h, const float* y_prev, const float* raw_prev, const float* norm_w,
                                        const uint8_t* w_down, const uint8_t* w_up, const uint8_t* w_inj,
                                        int hc, int D, int rank, float eps, int N, float* rot_scratch,
                                        float* u_scratch, float* t, float* trot_scratch, float* raw, float* x, float* xr_out, cudaStream_t s,
                                        int8_t* xr_i8_out, float* xr_xs_out) {
#if defined(STRATA_USE_HIP)
    return run_hc_prefill_halo_impl<false>(h, y_prev, raw_prev, norm_w, w_down, w_up, w_inj, hc, D, rank, eps, N,
                                           rot_scratch, u_scratch, t, trot_scratch, raw, x, xr_out, s, xr_i8_out, xr_xs_out);
#else
    (void)h; (void)y_prev; (void)raw_prev; (void)norm_w; (void)w_down; (void)w_up; (void)w_inj; (void)hc; (void)D; (void)rank; (void)eps; (void)N;
    (void)rot_scratch; (void)u_scratch; (void)t; (void)trot_scratch; (void)raw; (void)x; (void)xr_out; (void)s; (void)xr_i8_out; (void)xr_xs_out;
    return false;
#endif
}

void hc_f32_to_bf16_halo(const float* src, uint16_t* dst, size_t n, cudaStream_t s) {
#if defined(STRATA_USE_HIP)
    if (n == 0) return;
    const size_t n4 = n >> 2;
    k_hc_f32_to_bf16_v4<<<static_cast<unsigned>((n4 + 255) / 256), 256, 0, s>>>(src, dst, n4);
#else
    (void)src; (void)dst; (void)n; (void)s;
#endif
}

void hc_bf16_to_f32_halo(const uint16_t* src, float* dst, size_t n, cudaStream_t s) {
#if defined(STRATA_USE_HIP)
    if (n == 0) return;
    const size_t n4 = n >> 2;
    k_hc_bf16_to_f32_v4<<<static_cast<unsigned>((n4 + 255) / 256), 256, 0, s>>>(src, dst, n4);
#else
    (void)src; (void)dst; (void)n; (void)s;
#endif
}

void hc_inject_bf16_halo(uint16_t* h_bf16, const float* y, const float* raw, int hc, int D, int N, cudaStream_t s) {
#if defined(STRATA_USE_HIP)
    if (N <= 0) return;
    k_hc_inject_bf16_v4<<<dim3(static_cast<unsigned>(hc), static_cast<unsigned>(N)), 256, 0, s>>>(h_bf16, y, raw, hc, D, N);
#else
    (void)h_bf16; (void)y; (void)raw; (void)hc; (void)D; (void)N; (void)s;
#endif
}

bool hc_inject_read_prefill_halo_bf16(uint16_t* h_bf16, const float* y_prev, const float* raw_prev, const float* norm_w,
                                      const uint8_t* w_down, const uint8_t* w_up, const uint8_t* w_inj,
                                      int hc, int D, int rank, float eps, int N, float* rot_scratch,
                                      float* u_scratch, float* t, float* trot_scratch, float* raw, float* x, float* xr_out, cudaStream_t s,
                                      int8_t* xr_i8_out, float* xr_xs_out) {
#if defined(STRATA_USE_HIP)
    return run_hc_prefill_halo_impl<true>(h_bf16, y_prev, raw_prev, norm_w, w_down, w_up, w_inj, hc, D, rank, eps, N,
                                          rot_scratch, u_scratch, t, trot_scratch, raw, x, xr_out, s, xr_i8_out, xr_xs_out);
#else
    (void)h_bf16; (void)y_prev; (void)raw_prev; (void)norm_w; (void)w_down; (void)w_up; (void)w_inj; (void)hc; (void)D; (void)rank; (void)eps; (void)N;
    (void)rot_scratch; (void)u_scratch; (void)t; (void)trot_scratch; (void)raw; (void)x; (void)xr_out; (void)s; (void)xr_i8_out; (void)xr_xs_out;
    return false;
#endif
}

void halo_dense_q8_init(int max_n, int max_k) {
    const int need = max_n * (max_k >> 6);
    if (g_halo_q8_buf && g_halo_q8_cap >= need) return;
    halo_dense_q8_free();
    if (need <= 0) return;
    const size_t bytes = static_cast<size_t>(need) * sizeof(strata::ling32::gpu::Q8Blk);
    if (strata::q4lite::global_pool().active()) {
        std::string err;
        void* p = strata::q4lite::global_pool().alloc(strata::q4lite::ArenaKind::Scratch, bytes, 256, "halo_dense_q8", err);
        if (p) {
            g_halo_q8_buf = static_cast<strata::ling32::gpu::Q8Blk*>(p);
            g_halo_q8_cap = need;
            g_halo_q8_from_pool = true;
            return;
        }
        return;
    }
    if (cudaMalloc(reinterpret_cast<void**>(&g_halo_q8_buf), bytes) == cudaSuccess) {
        g_halo_q8_cap = need;
        g_halo_q8_from_pool = false;
    } else {
        g_halo_q8_buf = nullptr;
        g_halo_q8_cap = 0;
        g_halo_q8_from_pool = false;
        (void)cudaGetLastError();
    }
}

void halo_dense_q8_free() {
    if (g_halo_q8_buf) {
        if (g_halo_q8_from_pool) {
            if (strata::q4lite::global_pool().active())
                strata::q4lite::global_pool().free_slice(strata::q4lite::ArenaKind::Scratch, g_halo_q8_buf);
        } else {
            (void)cudaFree(g_halo_q8_buf);
        }
        g_halo_q8_buf = nullptr;
    }
    g_halo_q8_cap = 0;
    g_halo_q8_from_pool = false;
}

bool halo_dense_q8_ready() { return g_halo_q8_buf != nullptr && g_halo_q8_cap > 0; }
strata::ling32::gpu::Q8Blk* halo_dense_q8_buf() { return g_halo_q8_buf; }

void gemv_s8f_q8_pre_halo(const uint8_t* W, int rows, int K, const strata::ling32::gpu::Q8Blk* q8x, int N, float* out, int out_stride, cudaStream_t s) {
    switch (N) {
        case 1: launch_s8f_q8<1>(W, rows, K, q8x, 1, out, out_stride, s); break;
        case 2: launch_s8f_q8<2>(W, rows, K, q8x, 2, out, out_stride, s); break;
        case 3: launch_s8f_q8<3>(W, rows, K, q8x, 3, out, out_stride, s); break;
        case 4: launch_s8f_q8<4>(W, rows, K, q8x, 4, out, out_stride, s); break;
        case 5: launch_s8f_q8<5>(W, rows, K, q8x, 5, out, out_stride, s); break;
        case 6: launch_s8f_q8<6>(W, rows, K, q8x, 6, out, out_stride, s); break;
        case 7: launch_s8f_q8<7>(W, rows, K, q8x, 7, out, out_stride, s); break;
        case 8: launch_s8f_q8<8>(W, rows, K, q8x, 8, out, out_stride, s); break;
        default: launch_s8f_q8<16>(W, rows, K, q8x, N, out, out_stride, s); break;
    }
}

void gemv_s8f_q8_halo(const uint8_t* W, int rows, int K, const float* x, int N, float* out, int out_stride, cudaStream_t s) {
#if defined(STRATA_USE_HIP)
    // In-register quantization wins for N <= 2 (eliminates quant_q8 launch overhead); for N >= 3, quant_q8 once + launch_s8f_q8 is faster!
    if (halo_q4_is_gfx1103() && K <= 512 && N >= 1 && N <= 2 && rows >= 128) {
        constexpr int RB = 2;
        const unsigned grid = static_cast<unsigned>((rows + 4 * RB - 1) / (4 * RB));
        if (N == 1) k_s8f_q8_inreg<1, RB><<<grid, 128, 0, s>>>(W, rows, K, x, out, out_stride);
        else k_s8f_q8_inreg<2, RB><<<grid, 128, 0, s>>>(W, rows, K, x, out, out_stride);
        return;
    }
#endif
    if (!g_halo_q8_buf || N < 1 || N > 16 || N * (K >> 6) > g_halo_q8_cap) {
        gemv_s8f(W, rows, K, x, N, out, out_stride, s);
        return;
    }
    strata::ling32::gpu::quant_q8(x, g_halo_q8_buf, N, K, false, s);
    gemv_s8f_q8_pre_halo(W, rows, K, g_halo_q8_buf, N, out, out_stride, s);
}

void gemv_s8f_q8_idx_pre_halo(const uint8_t* W, const int32_t* row_ids, int rows, int K,
                              const strata::ling32::gpu::Q8Blk* q8x, int N, float* out, int out_stride, cudaStream_t s) {
    if (rows <= 0 || N <= 0) return;
    switch (N) {
        case 1: launch_s8f_q8_idx<1>(W, row_ids, rows, K, q8x, 1, out, out_stride, s); break;
        case 2: launch_s8f_q8_idx<2>(W, row_ids, rows, K, q8x, 2, out, out_stride, s); break;
        case 3: launch_s8f_q8_idx<3>(W, row_ids, rows, K, q8x, 3, out, out_stride, s); break;
        case 4: launch_s8f_q8_idx<4>(W, row_ids, rows, K, q8x, 4, out, out_stride, s); break;
        default: launch_s8f_q8_idx<8>(W, row_ids, rows, K, q8x, N, out, out_stride, s); break;
    }
}

void gemv_s8f_q8_idx_halo(const uint8_t* W, const int32_t* row_ids, int rows, int K,
                          const float* x, int N, float* out, int out_stride, cudaStream_t s,
                          strata::ling32::gpu::Q8Blk* q8_scratch) {
    if (rows <= 0 || N <= 0) return;
    strata::ling32::gpu::Q8Blk* q8buf = q8_scratch ? q8_scratch : g_halo_q8_buf;
    const bool q8_ok = q8buf && (q8_scratch != nullptr || (N <= 16 && N * (K >> 6) <= g_halo_q8_cap));
    if (q8_ok && N <= 8) {
        strata::ling32::gpu::quant_q8(x, q8buf, N, K, false, s);
        gemv_s8f_q8_idx_pre_halo(W, row_ids, rows, K, q8buf, N, out, out_stride, s);
        return;
    }
    k_s8f_f32_halo_idx<<<static_cast<unsigned>((rows + 3) / 4), 128, 0, s>>>(W, row_ids, rows, K, x, N, out, out_stride);
}

void gemv2_swiglu_s8_q8_halo(const uint8_t* Wg, const uint8_t* Wu, int rows, int K, const strata::ling32::gpu::Q8Blk* q8x, int N, float* out, int out_stride, cudaStream_t s) {
    const unsigned grid = static_cast<unsigned>((rows + 3) / 4);
    switch (N) {
        case 1: k_gemv2_swiglu_s8_q8<1><<<grid, 128, 0, s>>>(Wg, Wu, rows, K, q8x, 1, out, out_stride); break;
        case 2: k_gemv2_swiglu_s8_q8<2><<<grid, 128, 0, s>>>(Wg, Wu, rows, K, q8x, 2, out, out_stride); break;
        case 3: k_gemv2_swiglu_s8_q8<3><<<grid, 128, 0, s>>>(Wg, Wu, rows, K, q8x, 3, out, out_stride); break;
        case 4: k_gemv2_swiglu_s8_q8<4><<<grid, 128, 0, s>>>(Wg, Wu, rows, K, q8x, 4, out, out_stride); break;
        case 5: k_gemv2_swiglu_s8_q8<5><<<grid, 128, 0, s>>>(Wg, Wu, rows, K, q8x, 5, out, out_stride); break;
        case 6: k_gemv2_swiglu_s8_q8<6><<<grid, 128, 0, s>>>(Wg, Wu, rows, K, q8x, 6, out, out_stride); break;
        case 7: k_gemv2_swiglu_s8_q8<7><<<grid, 128, 0, s>>>(Wg, Wu, rows, K, q8x, 7, out, out_stride); break;
        case 8: k_gemv2_swiglu_s8_q8<8><<<grid, 128, 0, s>>>(Wg, Wu, rows, K, q8x, 8, out, out_stride); break;
        default:
            if (N <= 12) k_gemv2_swiglu_s8_q8<12><<<grid, 128, 0, s>>>(Wg, Wu, rows, K, q8x, N, out, out_stride);
            else k_gemv2_swiglu_s8_q8<16><<<grid, 128, 0, s>>>(Wg, Wu, rows, K, q8x, N, out, out_stride);
            break;
    }
}

void gemv_skf_q8_pre_halo(const uint8_t* W, int code, int rows, int K, const strata::ling32::gpu::Q8Blk* q8x, int N, float* out, int out_stride, cudaStream_t s) {
    if (N < 1) return;
    if (code == 8) {
        gemv_s8f_q8_pre_halo(W, rows, K, q8x, N, out, out_stride, s);
        return;
    }
    if (N <= 16 && (K & 255) == 0) {
        switch (code) {
            case 4: dispatch_skf_q8<4>(W, rows, K, q8x, N, out, out_stride, s); return;
            case 5: dispatch_skf_q8<5>(W, rows, K, q8x, N, out, out_stride, s); return;
            case 6: dispatch_skf_q8<6>(W, rows, K, q8x, N, out, out_stride, s); return;
            default: break;
        }
    }
    strata::ling32::gpu::gemv_sk(W, code, rows, K, q8x, true, N, out, out_stride, false, s);
}

void gemv_skf_q8_halo(const uint8_t* W, int code, int rows, int K, const float* x, int N, float* out, int out_stride, cudaStream_t s) {
    if (N < 1) return;
    if (code == 8) {
        gemv_s8f_q8_halo(W, rows, K, x, N, out, out_stride, s);
        return;
    }
    if (!g_halo_q8_buf || N > 16 || (K & 255) != 0 || N * (K >> 6) > g_halo_q8_cap || (code != 4 && code != 5 && code != 6)) {
        strata::ling32::gpu::gemv_sk(W, code, rows, K, x, false, N, out, out_stride, false, s);
        return;
    }
    strata::ling32::gpu::quant_q8(x, g_halo_q8_buf, N, K, false, s);
    gemv_skf_q8_pre_halo(W, code, rows, K, g_halo_q8_buf, N, out, out_stride, s);
}


void hc_read_fused_fn(const float* h, const float* norm_w, const uint8_t* w_down, const uint8_t* w_up, const uint8_t* w_inj, int hc, int D, int rank, float eps, int N, float* hn, float* rot, float* t,
                      float* raw, float* x, cudaStream_t s) {
    if (N <= 1) { hc_read_fused_f(h, norm_w, w_down, w_up, w_inj, hc, D, rank, eps, hn, rot, t, raw, x, s); return; }
    hc_read_fused_fn_halo(h, norm_w, w_down, w_up, w_inj, hc, D, rank, eps, N, hn, rot, t, raw, x, s);
}

namespace {

// Bit-exact fused hc_down_act + fwht128 for rank == 256 (grid = N, block = 64 = 2 warps x 128).
template <bool OUT_F16>
__global__ void __launch_bounds__(64)
k_bw_hc_down_act_rot(const float* __restrict__ t_all, int N, float inv_hc, float* __restrict__ trot_f32, void* __restrict__ trot_f16) {
    const int tok = static_cast<int>(blockIdx.x);
    if (tok >= N) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const float* t = t_all + static_cast<size_t>(tok) * 256 + warp * 128;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = siluf_(t[lane * 4 + i] * inv_hc);
    dk::fwht128_warp(v, lane);
    if constexpr (!OUT_F16) {
        float* dst = trot_f32 + static_cast<size_t>(tok) * 256 + warp * 128;
        *reinterpret_cast<float4*>(dst + lane * 4) = make_float4(v[0], v[1], v[2], v[3]);
    } else {
#if !defined(STRATA_USE_HIP)
        __half2* dst = reinterpret_cast<__half2*>(trot_f16) + static_cast<size_t>(tok) * 128 + warp * 64 + lane * 2;
        dst[0] = __floats2half2_rn(v[0], v[1]);
        dst[1] = __floats2half2_rn(v[2], v[3]);
#else
        (void)trot_f16;
#endif
    }
}

}  // namespace

void hc_norm_rot_prefill(const float* h, const float* norm_w, int hc, int D, float eps, int N, float* hn, float* rot, cudaStream_t s) {
    if (N <= 0) return;
    k_hc_norm_rot<<<dim3(static_cast<unsigned>(hc), static_cast<unsigned>(N)), 256, 0, s>>>(h, norm_w, hc, D, eps, hn, rot);
}

void hc_down_act_rot_prefill(const float* t, int N, int rank, int hc, float* trot_f32, void* trot_f16, cudaStream_t s) {
    if (N <= 0 || rank != 256) return;
    const float inv_hc = 1.0f / static_cast<float>(hc);
    if (trot_f16) {
        k_bw_hc_down_act_rot<true><<<static_cast<unsigned>(N), 64, 0, s>>>(t, N, inv_hc, nullptr, trot_f16);
    } else {
        k_bw_hc_down_act_rot<false><<<static_cast<unsigned>(N), 64, 0, s>>>(t, N, inv_hc, trot_f32, nullptr);
    }
}

void hc_prefill_norm_rot_inj_f16(const float* h, const float* norm_w, const int8_t* q_inj, const float* e_inj, const uint8_t* w_inj,
                                 int hc, int D, float eps, int N, float* rstd_out, void* rot_f16_out, float* raw_out, cudaStream_t s) {
    (void)h; (void)norm_w; (void)q_inj; (void)e_inj; (void)w_inj; (void)hc; (void)D; (void)eps; (void)N; (void)rstd_out; (void)rot_f16_out; (void)raw_out; (void)s;
}

void hc_prefill_up_mix_tc_f16(const void* trot_f16, const int8_t* q_up, const float* e_up, const uint8_t* w_up,
                              const float* h, const float* norm_w, const float* rstd, int hc, int D, int N, float* x_out, cudaStream_t s) {
    (void)trot_f16; (void)q_up; (void)e_up; (void)w_up; (void)h; (void)norm_w; (void)rstd; (void)hc; (void)D; (void)N; (void)x_out; (void)s;
}

}  // namespace strata::q4lite::gpu
