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

// Wide windows (NT 5..16): RB rows per block share every activation load (rot[t] is read once per superblock and token for RB rows).  The arithmetic of each (row, token) is the one of k_s8_split2:
// the superblocks split over the 4 warps by parity, the same sequence per lane, the same butterfly and the same ((p0 + p1) + p2) + p3 combine.  rows_a and rows_b are multiples of RB.
template <int NT, int RB>
__global__ void __launch_bounds__(128) k_s8_split2_nt(const int8_t* __restrict__ qa, const float* __restrict__ epa, int rows_a, const int8_t* __restrict__ qb, const float* __restrict__ epb, int rows_b, int K,
                                                      const float* __restrict__ x, float* __restrict__ out_a, float* __restrict__ out_b) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r0 = blockIdx.x * RB;
    const bool isb = r0 >= rows_a;
    const int row0 = isb ? r0 - rows_a : r0;
    const int8_t* q = isb ? qb : qa;
    const float* ep = isb ? epb : epa;
    const int nsb = K >> 8, g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    float acc[RB][NT];
#pragma unroll
    for (int r = 0; r < RB; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[r][t] = 0.0f;
#pragma unroll 2
    for (int sb = warp; sb < nsb; sb += 4) {
        uint2 w[RB];
        float eff[RB];
#pragma unroll
        for (int r = 0; r < RB; ++r) {
            eff[r] = ep[static_cast<size_t>(row0 + r) * (K >> 6) + sb * 4 + g];
            w[r] = *reinterpret_cast<const uint2*>(q + static_cast<size_t>(row0 + r) * K + sb * 256 + idx0);
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * K + sb * 256 + idx0);
            const float4 xa = xp[0], xb = xp[1];
            const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
            for (int r = 0; r < RB; ++r) {
                const uint32_t ww[2] = {w[r].x, w[r].y};
                float s = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) s += static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)) * xs[j];
                acc[r][t] += eff[r] * s;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < RB; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t)
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) acc[r][t] += __shfl_xor_sync(0xFFFFFFFFu, acc[r][t], off);
    __shared__ float part[4][RB][NT];
#pragma unroll
    for (int r = 0; r < RB; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t)
            if (lane == 0) part[warp][r][t] = acc[r][t];
    __syncthreads();
    for (int i = threadIdx.x; i < RB * NT; i += blockDim.x) {
        const int r = i / NT, t = i % NT;
        (isb ? out_b + static_cast<size_t>(t) * rows_b : out_a + static_cast<size_t>(t) * rows_a)[row0 + r] = ((part[0][r][t] + part[1][r][t]) + part[2][r][t]) + part[3][r][t];
    }
}

template <int NT>
void run_split2(const int8_t* q_down, const float* e_down, int rank, const int8_t* q_inj, const float* e_inj, int hc, int K, const float* rot, float* t, float* raw, cudaStream_t s) {
    if constexpr (NT > 4) {   // wide windows: RB rows per block share the activation loads
        constexpr int RB = NT >= 9 ? 4 : 2;
        k_s8_split2_nt<NT, RB><<<(rank + (q_inj ? hc : 0)) / RB, 128, 0, s>>>(q_down, e_down, rank, q_inj ? q_inj : q_down, q_inj ? e_inj : e_down, hc, K, rot, t, raw);
        return;
    }
    if constexpr (NT <= 4) {
    if (q_inj) k_s8_split2<NT><<<rank + hc, 128, 0, s>>>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw);
    else k_s8_split2<NT><<<rank, 128, 0, s>>>(q_down, e_down, rank, q_down, e_down, hc, K, rot, t, raw);
    }
}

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
    switch (N) {
        case 1: run_split2<1>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
        case 2: run_split2<2>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
        case 3: run_split2<3>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
        case 4: run_split2<4>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
        case 5: run_split2<5>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
        case 6: run_split2<6>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
        case 7: run_split2<7>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
        case 8: run_split2<8>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
        case 9: run_split2<9>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
        case 10: run_split2<10>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
        case 11: run_split2<11>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
        case 12: run_split2<12>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
        case 13: run_split2<13>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
        case 14: run_split2<14>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
        case 15: run_split2<15>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
        case 16: run_split2<16>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
        default: run_split2<16>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
    }
    const float inv_hc = 1.0f / static_cast<float>(hc);
#if defined(STRATA_USE_HIP)
    static const bool hip_verify_n = strata::core::q4_arch_flag("STRATA_Q4_HC_DPB");
    if (D % 4 == 0 && (!hip_verify_n || N == 1)) {
        k_hc_up_mix_m<4><<<dim3(D / 4, N), 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x);   // 4 positions per block: 6.4 us per call against 23.6 us for the 2-position kernel (R9700; 8 positions: 17 us, 16: 7.5 us)
        return;
    }
#else
    static const int cuda_dpb = strata::core::q4_arch_int("STRATA_Q4_HC_DPB", 2, 4);
    if (cuda_dpb == 4 && N == 1 && D % 4 == 0) {
        k_hc_up_mix_m<4><<<dim3(D / 4, 1), 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x);   // 4 positions per block: halves silu+FWHT recomputation and keeps all 8 warps busy
        return;
    }
#endif
    switch (N) {   // CUDA and HIP (when verify reuse active): a window of 2..16 tokens in one block (the up weights are read once across all tokens)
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

// Barrier-free WPR=1 split2f Q8 GEMV for N=1..6 (4 rows/block -> 65 blocks, ZERO LDS, ZERO __syncthreads(), L1-friendly xq sharing across 4 lockstep warps!).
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
    if constexpr (NT <= 6) {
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

// Pass 1: Single float4 read of h (optional in-place hc_inject) -> rstd [N, 4] + 1-slice int8 rot_i8 [N, 8192] + rot_xs [N, 128].
// Zero I.hn write, zero FP32 I.rot write, zero w_inj work (folded into Pass 2!).
template <bool FUSE_INJ>
__global__ void __launch_bounds__(256) k_hc_norm_rot_i8_pf(float* __restrict__ h, const float* __restrict__ y_prev, const float* __restrict__ raw_prev,
                                                           const float* __restrict__ w, int hc, int D, float eps,
                                                           int8_t* __restrict__ rot_i8, float* __restrict__ rot_xs, float* __restrict__ rstd_out) {
    __shared__ float sh[8];
    __shared__ float tile[2048];
    const int c = static_cast<int>(blockIdx.x), tok = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    const size_t base = (static_cast<size_t>(tok) * hc + c) * D;
    const size_t wb = static_cast<size_t>(c) * D;
    float4* h4 = reinterpret_cast<float4*>(h + base);
    const float4* w4 = reinterpret_cast<const float4*>(w + wb);
    float4* t4 = reinterpret_cast<float4*>(tile);
    float4 hv0 = h4[tid], hv1 = h4[tid + 256];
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
    ss = hc_dpp_reduce_f32_lane0(ss);
    if (lane == 0) sh[warp] = ss;
    __syncthreads();
    const float tot = ((sh[0] + sh[1]) + (sh[2] + sh[3])) + ((sh[4] + sh[5]) + (sh[6] + sh[7]));
    const float r = rsqrtf(tot / static_cast<float>(D) + eps);
    if (tid == 0) rstd_out[static_cast<size_t>(tok) * hc + c] = r;
    {
        const float4 wv0 = w4[tid], wv1 = w4[tid + 256];
        t4[tid] = make_float4(hv0.x * r * (1.0f + wv0.x), hv0.y * r * (1.0f + wv0.y), hv0.z * r * (1.0f + wv0.z), hv0.w * r * (1.0f + wv0.w));
        t4[tid + 256] = make_float4(hv1.x * r * (1.0f + wv1.x), hv1.y * r * (1.0f + wv1.y), hv1.z * r * (1.0f + wv1.z), hv1.w * r * (1.0f + wv1.w));
    }
    __syncthreads();
    const int hw = lane >> 4, hl = lane & 15;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int sl = warp * 2 + half;
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = tile[sl * 128 + lane * 4 + i];
        dk::fwht128_warp(v, lane);
        float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        am = hc_dpp_max16(am);
        const float sc = am * (1.0f / 127.0f);
        const float inv = am > 0.0f ? (127.0f / am) : 0.0f;
        const int q0 = max(-127, min(127, __float2int_rn(v[0] * inv)));
        const int q1 = max(-127, min(127, __float2int_rn(v[1] * inv)));
        const int q2 = max(-127, min(127, __float2int_rn(v[2] * inv)));
        const int q3 = max(-127, min(127, __float2int_rn(v[3] * inv)));
        const uint32_t pack = (static_cast<uint32_t>(q0 & 0xFF)) | (static_cast<uint32_t>(q1 & 0xFF) << 8) |
                              (static_cast<uint32_t>(q2 & 0xFF) << 16) | (static_cast<uint32_t>(q3 & 0xFF) << 24);
        *reinterpret_cast<uint32_t*>(rot_i8 + base + static_cast<size_t>(sl) * 128 + lane * 4) = pack;
        if (hl == 0) rot_xs[(base + static_cast<size_t>(sl) * 128) / 64 + hw] = sc;
    }
}

// Decode S8_K [rows_a + rows_b] -> 100% WMMA-coalesced tile layout:
//   wq_t: [rtile = row/16][g = 0..ngr-1][v = 0..3][l16 = row%16] of uint4 (256 B contiguous per chunk)
//   we_t: [rtile][g][l16] of float (64 B contiguous per group)
__global__ void __launch_bounds__(256) k_hc_dec_s8f_coalesced(const uint8_t* __restrict__ wa, int rows_a, const uint8_t* __restrict__ wb, int rows_b,
                                                              int nsb, uint4* __restrict__ wq_t, float* __restrict__ we_t) {
    const int sb = static_cast<int>(blockIdx.x);
    const int rtile = static_cast<int>(blockIdx.y);
    const int ngr = nsb * 4;
    const int tid = static_cast<int>(threadIdx.x);
    const int rloc = tid >> 4, chunk = tid & 15;
    const int grow = rtile * 16 + rloc;
    const int total = rows_a + rows_b;
    const int g = chunk >> 2, v = chunk & 3;
    uint4 val = make_uint4(0u, 0u, 0u, 0u);
    float eff = 0.0f;
    if (grow < total) {
        const bool isb = grow >= rows_a;
        const int row = isb ? (grow - rows_a) : grow;
        const uint8_t* sbp = (isb ? wb : wa) + (static_cast<size_t>(row) * nsb + sb) * 262;
        const uint8_t* p = sbp + 6 + chunk * 16;
        const uint64_t lo = hc_ld64_a2(p);
        const uint64_t hi = hc_ld64_a2(p + 8);
        val = make_uint4(static_cast<uint32_t>(lo), static_cast<uint32_t>(lo >> 32),
                         static_cast<uint32_t>(hi), static_cast<uint32_t>(hi >> 32));
        if (v == 0) {
            const uint64_t hdr = hc_ld64_a2(sbp);
            const float Dh = __half2float(__ushort_as_half(static_cast<unsigned short>(hdr & 0xFFFFu)));
            eff = Dh * div255_hc_fast(static_cast<uint32_t>((hdr >> (16 + (g << 3))) & 0xFFu));
        }
    }
    __shared__ uint4 sh_q[16][16];
    __shared__ float sh_e[4][16];
    sh_q[rloc][chunk] = val;
    if (v == 0) sh_e[g][rloc] = eff;
    __syncthreads();
    const int w_chunk = tid >> 4, w_rloc = tid & 15;
    const int wg = w_chunk >> 2, wv = w_chunk & 3;
    wq_t[((static_cast<size_t>(rtile) * ngr + sb * 4 + wg) * 4 + wv) * 16 + w_rloc] = sh_q[w_rloc][w_chunk];
    if (tid < 64) {
        const int eg = tid >> 4, er = tid & 15;
        we_t[(static_cast<size_t>(rtile) * ngr + sb * 4 + eg) * 16 + er] = sh_e[eg][er];
    }
}

// Pass 2: Coalesced M=128 (4 warps x 32 rows), N=32 double-buffered bank-conflict-free LDS B-tile INT8 WMMA for hc_down [256, 8192] + fused w_inj [4, 8192]!
// Grid: dim3((N + 31) / 32, 2), Block: 128. Zero split-K, zero extra rot_i8 read for w_inj!
__global__ void __launch_bounds__(128) k_hc_down_wmma_pf(const uint4* __restrict__ wq_t, const float* __restrict__ we_t,
                                                         const uint4* __restrict__ wq_inj, const float* __restrict__ we_inj,
                                                         int rows, int K, int N,
                                                         const int8_t* __restrict__ x1, const float* __restrict__ xs,
                                                         float* __restrict__ out, float* __restrict__ raw_out) {
#if defined(__GFX11__) || defined(__GFX12__)
    __shared__ uint4 b_sh[2][4][32];
    __shared__ float xs_sh[2][32];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    const int l16 = lane & 15;
    const int tok0 = static_cast<int>(blockIdx.x) * 32;
    const int rtile0 = (static_cast<int>(blockIdx.y) * 4 + warp) * 2;
    const int ngr = K >> 6;
    const int bt = tid >> 2, bv = tid & 3;
    const int b_tk = min(tok0 + bt, N - 1);
    const int8_t* bx_base = x1 + static_cast<size_t>(b_tk) * K;
    const float* xs_base = xs + static_cast<size_t>(b_tk) * ngr;

    b_sh[0][bv][bt] = reinterpret_cast<const uint4*>(bx_base)[bv];
    if (bv == 0) xs_sh[0][bt] = xs_base[0];
    __syncthreads();

    const uint4* wa0 = wq_t + static_cast<size_t>(rtile0) * ngr * 64;
    const uint4* wa1 = wa0 + static_cast<size_t>(ngr) * 64;
    const float* we0 = we_t + static_cast<size_t>(rtile0) * ngr * 16;
    const float* we1 = we0 + static_cast<size_t>(ngr) * 16;
    const bool do_inj = (blockIdx.y == 0) && (wq_inj != nullptr) && (warp < 2);

    float tot[2][2][8];
#pragma unroll
    for (int t = 0; t < 2; ++t)
#pragma unroll
        for (int q = 0; q < 2; ++q)
#pragma unroll
            for (int i = 0; i < 8; ++i) tot[t][q][i] = 0.0f;
    float tot_inj[2] = {0.0f, 0.0f};

#if defined(__GFX12__)
    const int k_base = (lane >> 4) * 2;
#endif

#pragma unroll 1
    for (int g = 0; g < ngr; ++g) {
        const int cur = g & 1, nxt = cur ^ 1;
        if (g + 1 < ngr) {
            b_sh[nxt][bv][bt] = reinterpret_cast<const uint4*>(bx_base + (g + 1) * 64)[bv];
            if (bv == 0) xs_sh[nxt][bt] = xs_base[g + 1];
        }
        const uint4* wg0 = wa0 + static_cast<size_t>(g) * 64;
        const uint4* wg1 = wa1 + static_cast<size_t>(g) * 64;
        const float* eg0 = we0 + static_cast<size_t>(g) * 16;
        const float* eg1 = we1 + static_cast<size_t>(g) * 16;
        const float is0 = xs_sh[cur][l16], is1 = xs_sh[cur][16 + l16];
        hc_iacc_t cg00 = {0, 0, 0, 0, 0, 0, 0, 0};
        hc_iacc_t cg01 = {0, 0, 0, 0, 0, 0, 0, 0};
        hc_iacc_t cg10 = {0, 0, 0, 0, 0, 0, 0, 0};
        hc_iacc_t cg11 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#if defined(__GFX12__)
            const int v = k_base + (j >> 1), hs = j & 1;
#else
            const int v = j, hs = 0;
#endif
            const hc_iu8frag_t a0 = hc_u4_frag(wg0[v * 16 + l16], hs);
            const hc_iu8frag_t a1 = hc_u4_frag(wg1[v * 16 + l16], hs);
            const hc_iu8frag_t b0 = hc_u4_frag(b_sh[cur][v][l16], hs);
            const hc_iu8frag_t b1 = hc_u4_frag(b_sh[cur][v][16 + l16], hs);
            cg00 = hc_wmma_iu8(a0, b0, cg00);
            cg10 = hc_wmma_iu8(a1, b0, cg10);
            cg01 = hc_wmma_iu8(a0, b1, cg01);
            cg11 = hc_wmma_iu8(a1, b1, cg11);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int rloc = dk::wmma_row_of(i, lane);
            const float e0 = eg0[rloc], e1 = eg1[rloc];
            tot[0][0][i] = fmaf(e0 * is0, static_cast<float>(cg00[i]), tot[0][0][i]);
            tot[0][1][i] = fmaf(e0 * is1, static_cast<float>(cg01[i]), tot[0][1][i]);
            tot[1][0][i] = fmaf(e1 * is0, static_cast<float>(cg10[i]), tot[1][0][i]);
            tot[1][1][i] = fmaf(e1 * is1, static_cast<float>(cg11[i]), tot[1][1][i]);
        }
        if (do_inj) {
            const uint4* wig = wq_inj + static_cast<size_t>(g) * 64;
            const float* eig = we_inj + static_cast<size_t>(g) * 16;
            const int itk = warp * 16 + l16;
            hc_iacc_t ci = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
#if defined(__GFX12__)
                const int v = k_base + (j >> 1), hs = j & 1;
#else
                const int v = j, hs = 0;
#endif
                ci = hc_wmma_iu8(hc_u4_frag(wig[v * 16 + l16], hs), hc_u4_frag(b_sh[cur][v][itk], hs), ci);
            }
            const float is = xs_sh[cur][itk];
            tot_inj[0] = fmaf(eig[dk::wmma_row_of(0, lane)] * is, static_cast<float>(ci[0]), tot_inj[0]);
            tot_inj[1] = fmaf(eig[dk::wmma_row_of(1, lane)] * is, static_cast<float>(ci[1]), tot_inj[1]);
        }
        __syncthreads();
    }
    const int row0 = rtile0 * 16;
    if (tok0 + l16 < N) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int rloc = dk::wmma_row_of(i, lane);
            out[static_cast<size_t>(tok0 + l16) * rows + row0 + rloc] = tot[0][0][i];
            out[static_cast<size_t>(tok0 + l16) * rows + row0 + 16 + rloc] = tot[1][0][i];
        }
    }
    if (tok0 + 16 + l16 < N) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int rloc = dk::wmma_row_of(i, lane);
            out[static_cast<size_t>(tok0 + 16 + l16) * rows + row0 + rloc] = tot[0][1][i];
            out[static_cast<size_t>(tok0 + 16 + l16) * rows + row0 + 16 + rloc] = tot[1][1][i];
        }
    }
    if (do_inj) {
        const int tk = tok0 + warp * 16 + l16;
        if (tk < N) {
            const int r0 = dk::wmma_row_of(0, lane), r1 = dk::wmma_row_of(1, lane);
            if (r0 < 4) raw_out[static_cast<size_t>(tk) * 4 + r0] = tot_inj[0];
            if (r1 < 4) raw_out[static_cast<size_t>(tk) * 4 + r1] = tot_inj[1];
        }
    }
#endif
}

// Pass 3: Fused silu(t / hc) + fwht128 + 1-slice int8 quant -> trot_i8 [N, 256] + trot_xs [N, 4]
__global__ void __launch_bounds__(64) k_hc_down_act_rot_i8_pf(const float* __restrict__ t, float inv_hc, int8_t* __restrict__ trot_i8, float* __restrict__ trot_xs) {
    const int tok = static_cast<int>(blockIdx.x), warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float* tp = t + static_cast<size_t>(tok) * 256 + warp * 128;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = hc_fast_silu(tp[lane * 4 + i] * inv_hc);
    dk::fwht128_warp(v, lane);
    const int hw = lane >> 4, hl = lane & 15;
    float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    am = hc_dpp_max16(am);
    const float sc = am * (1.0f / 127.0f);
    const float inv = am > 0.0f ? (127.0f / am) : 0.0f;
    const int q0 = max(-127, min(127, __float2int_rn(v[0] * inv)));
    const int q1 = max(-127, min(127, __float2int_rn(v[1] * inv)));
    const int q2 = max(-127, min(127, __float2int_rn(v[2] * inv)));
    const int q3 = max(-127, min(127, __float2int_rn(v[3] * inv)));
    const uint32_t pack = (static_cast<uint32_t>(q0 & 0xFF)) | (static_cast<uint32_t>(q1 & 0xFF) << 8) |
                          (static_cast<uint32_t>(q2 & 0xFF) << 16) | (static_cast<uint32_t>(q3 & 0xFF) << 24);
    *reinterpret_cast<uint32_t*>(trot_i8 + static_cast<size_t>(tok) * 256 + warp * 128 + lane * 4) = pack;
    if (hl == 0) trot_xs[static_cast<size_t>(tok) * 4 + warp * 2 + hw] = sc;
}

// Pass 4: Fused hc_up (1-slice INT8 WMMA) + sigmoid * h * rstd * (1 + norm_w) + branch mean -> x [N, D].
// Preloads trot_i8/trot_xs ONCE into bank-conflict-free LDS, uses 100% coalesced wq_t, interleaved cg[NQ],
// and eliminates all 32 per-warp __syncthreads() (per-warp u_sh[warp] needs lgkmcnt(0) only!).
template <int NQ>
__global__ void __launch_bounds__(128) k_hc_up_mix_wmma_pf(const uint4* __restrict__ wq_t, const float* __restrict__ we_t,
                                                           const int8_t* __restrict__ trot_i8, const float* __restrict__ trot_xs,
                                                           const float* __restrict__ h, const float* __restrict__ norm_w,
                                                           const float* __restrict__ rstd, int D, int N, float* __restrict__ x_out) {
#if defined(__GFX11__) || defined(__GFX12__)
    __shared__ uint4 trot_sh[16][NQ * 16];
    __shared__ float txs_sh[4][NQ * 16];
    __shared__ float u_sh[4][16][17];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    const int l16 = lane & 15;
    const int d_tile = static_cast<int>(blockIdx.x) * 4 + warp;
    const int tok0 = static_cast<int>(blockIdx.y) * (NQ * 16);
    const int d0 = d_tile * 16;
    if (d0 >= D) return;
    const int tk_loc = lane >> 1, d_half = (lane & 1) * 8;
    const int d_tiles = D >> 4;

    for (int idx = tid; idx < NQ * 16 * 16; idx += 128) {
        const int t = idx >> 4, v = idx & 15;
        const int tk = min(tok0 + t, N - 1);
        trot_sh[v][t] = reinterpret_cast<const uint4*>(trot_i8 + static_cast<size_t>(tk) * 256)[v];
    }
    for (int idx = tid; idx < NQ * 16 * 4; idx += 128) {
        const int t = idx >> 2, g = idx & 3;
        const int tk = min(tok0 + t, N - 1);
        txs_sh[g][t] = trot_xs[static_cast<size_t>(tk) * 4 + g];
    }
    __syncthreads();

#if defined(__GFX12__)
    const int k_base = (lane >> 4) * 2;
#endif
    float x_reg[NQ][8];
#pragma unroll
    for (int q = 0; q < NQ; ++q)
#pragma unroll
        for (int j = 0; j < 8; ++j) x_reg[q][j] = 0.0f;

#pragma unroll 1
    for (int c = 0; c < 4; ++c) {
        const int rtile = c * d_tiles + d_tile;
        const uint4* wa_tile = wq_t + static_cast<size_t>(rtile) * 4 * 64;
        const float* we_tile = we_t + static_cast<size_t>(rtile) * 4 * 16;
        float utot[NQ][8];
#pragma unroll
        for (int q = 0; q < NQ; ++q)
#pragma unroll
            for (int i = 0; i < 8; ++i) utot[q][i] = 0.0f;

#pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            const uint4* wg = wa_tile + static_cast<size_t>(g) * 64;
            const float* eg = we_tile + static_cast<size_t>(g) * 16;
            float eff[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) eff[i] = eg[dk::wmma_row_of(i, lane)];
            hc_iacc_t cg[NQ];
#pragma unroll
            for (int q = 0; q < NQ; ++q) cg[q] = hc_iacc_t{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
#if defined(__GFX12__)
                const int v = k_base + (j >> 1), hs = j & 1;
#else
                const int v = j, hs = 0;
#endif
                const hc_iu8frag_t af = hc_u4_frag(wg[v * 16 + l16], hs);
#pragma unroll
                for (int q = 0; q < NQ; ++q)
                    cg[q] = hc_wmma_iu8(af, hc_u4_frag(trot_sh[g * 4 + v][q * 16 + l16], hs), cg[q]);
            }
#pragma unroll
            for (int q = 0; q < NQ; ++q) {
                const float is = txs_sh[g][q * 16 + l16];
#pragma unroll
                for (int i = 0; i < 8; ++i) utot[q][i] = fmaf(eff[i] * is, static_cast<float>(cg[q][i]), utot[q][i]);
            }
        }
        const float4* nwp = reinterpret_cast<const float4*>(norm_w + static_cast<size_t>(c) * D + d0 + d_half);
        const float4 nw0 = nwp[0], nw1 = nwp[1];
        const float nw[8] = {1.0f + nw0.x, 1.0f + nw0.y, 1.0f + nw0.z, 1.0f + nw0.w, 1.0f + nw1.x, 1.0f + nw1.y, 1.0f + nw1.z, 1.0f + nw1.w};
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
#pragma unroll
            for (int i = 0; i < 8; ++i) u_sh[warp][l16][dk::wmma_row_of(i, lane)] = utot[q][i];
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            const int tk = tok0 + 16 * q + tk_loc;
            if (tk < N) {
                const float rs = rstd[static_cast<size_t>(tk) * 4 + c];
                const float4* hp = reinterpret_cast<const float4*>(h + (static_cast<size_t>(tk) * 4 + c) * D + d0 + d_half);
                const float4 h0 = hp[0], h1 = hp[1];
                const float hv[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float uv = u_sh[warp][tk_loc][d_half + j];
                    x_reg[q][j] = fmaf(hc_fast_sig(uv), hv[j] * rs * nw[j], x_reg[q][j]);
                }
            }
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        }
    }
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        const int tk = tok0 + 16 * q + tk_loc;
        if (tk < N) {
            float4* xp = reinterpret_cast<float4*>(x_out + static_cast<size_t>(tk) * D + d0 + d_half);
            xp[0] = make_float4(x_reg[q][0] * 0.25f, x_reg[q][1] * 0.25f, x_reg[q][2] * 0.25f, x_reg[q][3] * 0.25f);
            xp[1] = make_float4(x_reg[q][4] * 0.25f, x_reg[q][5] * 0.25f, x_reg[q][6] * 0.25f, x_reg[q][7] * 0.25f);
        }
    }
#endif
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
    const int nsb = K >> 8;
    if (rows >= 192 || nsb < 16) {
        k_skf_q8_halo<CODE, 1, NT><<<(rows + 3) / 4, 128, 0, s>>>(W, rows, K, xq, nv, out, out_stride);
    } else if (nsb >= 32) {
        k_skf_q8_halo<CODE, 4, NT><<<rows, 128, 0, s>>>(W, rows, K, xq, nv, out, out_stride);
    } else {
        k_skf_q8_halo<CODE, 2, NT><<<(rows + 1) / 2, 128, 0, s>>>(W, rows, K, xq, nv, out, out_stride);
    }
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
                          float* u_scratch, float* t, float* trot_scratch, float* raw, float* x, cudaStream_t s) {
    return hc_inject_read_prefill_halo(const_cast<float*>(h), nullptr, nullptr, norm_w, w_down, w_up, w_inj, hc, D, rank, eps, N, rot_scratch, u_scratch, t, trot_scratch, raw, x, s);
}

bool hc_inject_read_prefill_halo(float* h, const float* y_prev, const float* raw_prev, const float* norm_w,
                                 const uint8_t* w_down, const uint8_t* w_up, const uint8_t* w_inj,
                                 int hc, int D, int rank, float eps, int N, float* rot_scratch,
                                 float* u_scratch, float* t, float* trot_scratch, float* raw, float* x, cudaStream_t s) {
#if defined(STRATA_USE_HIP)
    if (hc != 4 || D != 2048 || rank != 256 || N < 128 || !w_down || !w_up || !rot_scratch || !u_scratch || !trot_scratch) return false;
    auto al256 = [](size_t v) { return (v + 255) & ~size_t(255); };
    uint8_t* rb = reinterpret_cast<uint8_t*>(rot_scratch);
    const size_t n = static_cast<size_t>(N);
    int8_t* rot_i8 = reinterpret_cast<int8_t*>(rb);
    size_t roff = al256(n * 8192);
    float* rot_xs = reinterpret_cast<float*>(rb + roff);
    roff += al256(n * 128 * sizeof(float));
    float* rstd = reinterpret_cast<float*>(rb + roff);

    // u_scratch (caller allocates N * 8192 * 4 >= 4 MiB for N >= 128): holds coalesced wq_t + we_t (<= 2.26 MiB)
    uint8_t* ub = reinterpret_cast<uint8_t*>(u_scratch);
    uint4* wq_t = reinterpret_cast<uint4*>(ub);
    float* we_t = reinterpret_cast<float*>(ub + al256(272ULL * 8192));

    uint8_t* tb = reinterpret_cast<uint8_t*>(trot_scratch);
    int8_t* trot_i8 = reinterpret_cast<int8_t*>(tb);
    float* trot_xs = reinterpret_cast<float*>(tb + al256(n * 256));

    // Pass 1: Single float4 read of h (optional fused in-place hc_inject) -> rstd + rot_i8 + rot_xs
    if (y_prev && raw_prev) {
        k_hc_norm_rot_i8_pf<true><<<dim3(4, N), 256, 0, s>>>(h, y_prev, raw_prev, norm_w, hc, D, eps, rot_i8, rot_xs, rstd);
    } else {
        k_hc_norm_rot_i8_pf<false><<<dim3(4, N), 256, 0, s>>>(h, nullptr, nullptr, norm_w, hc, D, eps, rot_i8, rot_xs, rstd);
    }

    // Pass 2: Coalesced S8_K decode (w_down + optional w_inj) + single-pass INT8 WMMA (M=128, N=32, fused w_inj on LDS B-tile!)
    const int nsb_dn = 8192 >> 8;
    const int rows_b = (w_inj && raw) ? hc : 0;
    const int dn_tiles = (rank + rows_b + 15) / 16;
    k_hc_dec_s8f_coalesced<<<dim3(static_cast<unsigned>(nsb_dn), static_cast<unsigned>(dn_tiles)), 256, 0, s>>>(
        w_down, rank, rows_b ? w_inj : w_down, rows_b, nsb_dn, wq_t, we_t);
    const uint4* wq_inj = rows_b ? (wq_t + static_cast<size_t>(rank / 16) * (nsb_dn * 4) * 64) : nullptr;
    const float* we_inj = rows_b ? (we_t + static_cast<size_t>(rank / 16) * (nsb_dn * 4) * 16) : nullptr;
    k_hc_down_wmma_pf<<<dim3(static_cast<unsigned>((N + 31) / 32), 2u), 128, 0, s>>>(
        wq_t, we_t, wq_inj, we_inj, rank, 8192, N, rot_i8, rot_xs, t, rows_b ? raw : nullptr);

    // Pass 3: silu(t / 4) + fwht128 + 1-slice int8 quant -> trot_i8 [N, 256]
    k_hc_down_act_rot_i8_pf<<<static_cast<unsigned>(N), 64, 0, s>>>(t, 0.25f, trot_i8, trot_xs);

    // Pass 4: Coalesced S8_K decode (w_up) + barrier-free fused INT8 WMMA up_mix -> x [N, 2048]
    k_hc_dec_s8f_coalesced<<<dim3(1u, static_cast<unsigned>((hc * D) / 16)), 256, 0, s>>>(
        w_up, hc * D, w_up, 0, 1, wq_t, we_t);
    k_hc_up_mix_wmma_pf<4><<<dim3(static_cast<unsigned>(D / 64), static_cast<unsigned>((N + 63) / 64)), 128, 0, s>>>(
        wq_t, we_t, trot_i8, trot_xs, h, norm_w, rstd, D, N, x);
    return true;
#else
    (void)h; (void)y_prev; (void)raw_prev; (void)norm_w; (void)w_down; (void)w_up; (void)w_inj; (void)hc; (void)D; (void)rank; (void)eps; (void)N;
    (void)rot_scratch; (void)u_scratch; (void)t; (void)trot_scratch; (void)raw; (void)x; (void)s;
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
