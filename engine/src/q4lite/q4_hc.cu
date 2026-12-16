// src/q4lite/q4_hc.cu - Native S8_K_T16 + exact F32 inject Hyper-Connection (Qwen4MoeTextGatedResidual)
// & custom multi-codec (S4_K..S6_K) Q8_1 dense GEMV scratch/dispatchers.
//
// Zero legacy un-swizzled dense S8_K paths:
//   - w_down [256, 8192] & w_up [8192, 256]: native TILE_16x64_W32_SOA (S8_K_T16, 0 div255, coalesced uint4)
//   - w_inj  [4, 8192]: exact F32 (fused into norm+FWHT in both decode Q8 and prefill WMMA!)
//   - Prefill WMMA (k_hc_p2_down_wmma & k_hc_p4_up_mix_swiz4_pf): direct-register S8_K_T16 A-loads
//     (zero s_A / s_eff LDS, <= 17.4 KiB LDS, 0 inner barriers across g=0..3 in p4!)
#include "q4_hc.hpp"
#include "q4_halo.hpp"
#include "q4_opt_layout.hpp"
#include "q4/mem_pool.hpp"

#include "ling32_dev.cuh"
#include "ling32_kernels.hpp"
#include "strata/kernels/pm/arch_gfx1103.cuh"
#include "strata/kernels/pm/codec_traits.cuh"
#include "strata/kernels/pm/quant_gemv_engine.cuh"

#include <cstdint>
#include <cstdlib>
#include <string>

namespace strata::q4lite::gpu {

namespace dk = strata::ling32::gpu::dev;
namespace pm = strata::kernels::pm;

namespace {

__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float siluf_(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float hc_fast_sig(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ float hc_fast_silu(float x) { return x / (1.0f + __expf(-x)); }

#if defined(__GFX11__) || defined(__GFX12__)
__device__ __forceinline__ float hc_dpp_max16(float am) {
    am = fmaxf(am, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(am), 0xB1, 0xf, 0xf, true)));
    am = fmaxf(am, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(am), 0x4E, 0xf, 0xf, true)));
    am = fmaxf(am, __shfl_xor_sync(pm::kFullMask, am, 4));
    am = fmaxf(am, __shfl_xor_sync(pm::kFullMask, am, 8));
    return am;
}
#else
__device__ __forceinline__ float hc_dpp_max16(float am) {
#pragma unroll
    for (int off = 8; off >= 1; off >>= 1) am = fmaxf(am, __shfl_xor_sync(pm::kFullMask, am, off));
    return am;
}
#endif

__device__ __forceinline__ float hc_dot16_f32(const uint4& w, const float* xp) {
    float s = 0.0f;
#pragma unroll 1
    for (int j = 0; j < 4; ++j) {
        const float4 xv = *reinterpret_cast<const float4*>(xp + j * 4);
        const uint32_t u = (j == 0) ? w.x : ((j == 1) ? w.y : ((j == 2) ? w.z : w.w));
        s = fmaf(static_cast<float>(static_cast<int8_t>(u & 0xFFu)), xv.x, s);
        s = fmaf(static_cast<float>(static_cast<int8_t>((u >> 8) & 0xFFu)), xv.y, s);
        s = fmaf(static_cast<float>(static_cast<int8_t>((u >> 16) & 0xFFu)), xv.z, s);
        s = fmaf(static_cast<float>(static_cast<int8_t>((u >> 24) & 0xFFu)), xv.w, s);
    }
    return s;
}

// ------------------------------------------------------------------------------------------------
// 1. Fused HC Norm + FWHT-128 (+ optional in-place hc_inject + exact F32 w_inj) — FP32 & Q8_1 forms
// ------------------------------------------------------------------------------------------------
template <bool FUSE_INJ>
__global__ void __launch_bounds__(256)
k_hc_norm_rot_t(float* __restrict__ h, const float* __restrict__ y_prev, const float* __restrict__ raw_prev,
                const float* __restrict__ w, int hc, int D, float eps, float* __restrict__ hn, float* __restrict__ rot) {
    __shared__ float sh[8];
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
    ss = pm::warp_sum_f32(ss);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) sh[warp] = ss;
    __syncthreads();
    float tot = 0.0f;
    for (int i = 0; i < 8; ++i) tot += sh[i];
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

template <bool FUSE_INJ>
__global__ void __launch_bounds__(256)
k_hc_norm_rot_q8_t(float* __restrict__ h, const float* __restrict__ y_prev, const float* __restrict__ raw_prev,
                   const float* __restrict__ w, int hc, int D, float eps, float* __restrict__ hn,
                   strata::ling32::gpu::Q8Blk* __restrict__ rot_q8,
                   const float* __restrict__ w_inj, float* __restrict__ raw_part) {
    __shared__ float sh[8];
    __shared__ float sh_inj[4][8];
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
    ss = pm::warp_sum_dpp(ss);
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
    const bool do_inj = (w_inj != nullptr && raw_part != nullptr);
    float inj_acc[4] = {};
    const size_t hd = static_cast<size_t>(hc) * D;
    for (int sl = warp; sl < D / 128; sl += 8) {
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = tile[sl * 128 + lane * 4 + i];
        dk::fwht128_warp(v, lane);
        dk::q8_store_warp(v, lane, rot_q8 + (base + static_cast<size_t>(sl) * 128) / 64);
        if (do_inj) {
            const size_t col_off = wb + static_cast<size_t>(sl) * 128 + lane * 4;
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const float4 iw = *reinterpret_cast<const float4*>(w_inj + static_cast<size_t>(ri) * hd + col_off);
                inj_acc[ri] = fmaf(iw.x, v[0], fmaf(iw.y, v[1], fmaf(iw.z, v[2], fmaf(iw.w, v[3], inj_acc[ri]))));
            }
        }
    }
    if (do_inj) {
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const float sv = pm::warp_sum_dpp(inj_acc[ri]);
            if (lane == 0) sh_inj[ri][warp] = sv;
        }
        __syncthreads();
        if (tid < 4) {
            raw_part[(static_cast<size_t>(tok) * 4 + c) * 4 + tid] =
                ((sh_inj[tid][0] + sh_inj[tid][1]) + (sh_inj[tid][2] + sh_inj[tid][3])) +
                ((sh_inj[tid][4] + sh_inj[tid][5]) + (sh_inj[tid][6] + sh_inj[tid][7]));
        }
    }
}

// ------------------------------------------------------------------------------------------------
// 2. Native S8_K_T16 HC up+mix kernels (fast Q8_1 v_dot4 & exact FP32)
//    Q8 path: block = 128 (4 warps x 8 rows/warp = 32 cols/CTA -> 64 CTAs on 12 CUs for D=2048!),
//    128 B coalesced uint4 weight loads, 0 div255, broadcast LDS trot reads, 2 shuffles.
// ------------------------------------------------------------------------------------------------
template <int NT>
__global__ void __launch_bounds__(128)
k_hc_up_mix_s8t16_q8_n(const float* __restrict__ t_all, const uint8_t* __restrict__ w_up,
                       const float* __restrict__ hn_all, int hc, int D, int N, float inv_hc,
                       float* __restrict__ x_all,
                       const float* __restrict__ raw_part, float* __restrict__ raw_out) {
    __shared__ pm::Q8Block64 trot_q8[NT][4];
    const int tid = static_cast<int>(threadIdx.x);
    if (raw_part && raw_out && blockIdx.x == 0 && blockIdx.y == 0) {
        for (int idx = tid; idx < N * 4; idx += 128) {
            const int tk = idx >> 2, ri = idx & 3;
            const size_t b = static_cast<size_t>(tk) * 16 + ri;
            raw_out[idx] = (raw_part[b] + raw_part[b + 4]) + (raw_part[b + 8] + raw_part[b + 12]);
        }
    }
    const int t0 = static_cast<int>(blockIdx.y) * NT;
    const int nt = min(NT, N - t0);
    if (nt <= 0) return;

    const int warp = tid >> 5, lane = tid & 31;
    const int hw = lane >> 4, hl = lane & 15;
    for (int h = warp; h < 2 * nt; h += 4) {
        const int tk = h >> 1, half_t = h & 1;
        const float* t = t_all + static_cast<size_t>(t0 + tk) * 256;
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = hc_fast_silu(t[half_t * 128 + lane * 4 + i] * inv_hc);
        dk::fwht128_warp(v, lane);
        float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        am = hc_dpp_max16(am);
        const float d = am * (1.0f / 127.0f);
        const float inv = am > 0.0f ? (127.0f / am) : 0.0f;
        const uint32_t pack = (static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v[0] * inv)))) & 0xFFu) |
                              ((static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v[1] * inv)))) & 0xFFu) << 8) |
                              ((static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v[2] * inv)))) & 0xFFu) << 16) |
                              ((static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v[3] * inv)))) & 0xFFu) << 24);
        pm::Q8Block64& ob = trot_q8[tk][half_t * 2 + hw];
        *reinterpret_cast<uint32_t*>(ob.qs + hl * 4) = pack;
        if (hl == 0) ob.d = d;
    }
    __syncthreads();

    const int r_sub = lane & 7;
    const int s = lane >> 3;
    const int d0_warp = static_cast<int>(blockIdx.x) * 32 + warp * 8;
    const int d = d0_warp + r_sub;
    const int r = (d0_warp & 15) + r_sub;
    const size_t sub_row_off = static_cast<size_t>(s) * 256 + static_cast<size_t>(r) * 16;
    const int qs_off = s * 16;
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(w_up);
    const uint8_t* weights = w_up + pm::s8k_t16_weights_offset(hc * D, 256);

    float sum[NT];
#pragma unroll
    for (int tk = 0; tk < NT; ++tk) sum[tk] = 0.0f;

#pragma unroll 1
    for (int c = 0; c < 4; ++c) {
        const int tm = (c * D + d0_warp) >> 4;
        float u_acc[NT];
#pragma unroll
        for (int tk = 0; tk < NT; ++tk) u_acc[tk] = 0.0f;

#pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            const size_t tidx = static_cast<size_t>(tm) * 4 + g;
            const float eff = __half2float(__ushort_as_half(
                pm::ld_u16_a2<false>(reinterpret_cast<const uint8_t*>(scales + tidx * 16 + r))));
            const uint4 w = pm::ld_u4<false>(reinterpret_cast<const uint4*>(weights + tidx * 1024 + sub_row_off));
#pragma unroll
            for (int tk = 0; tk < NT; ++tk) {
                if (NT > 1 && tk >= nt) break;
                const pm::Q8Block64& xb = trot_q8[tk][g];
                const uint32_t* xp = reinterpret_cast<const uint32_t*>(xb.qs + qs_off);
                int isum = pm::dp4a_i8(static_cast<int>(w.x), static_cast<int>(xp[0]), 0);
                isum = pm::dp4a_i8(static_cast<int>(w.y), static_cast<int>(xp[1]), isum);
                isum = pm::dp4a_i8(static_cast<int>(w.z), static_cast<int>(xp[2]), isum);
                isum = pm::dp4a_i8(static_cast<int>(w.w), static_cast<int>(xp[3]), isum);
                u_acc[tk] = fmaf(eff * xb.d, static_cast<float>(isum), u_acc[tk]);
            }
        }
#pragma unroll
        for (int tk = 0; tk < NT; ++tk) {
            if (NT > 1 && tk >= nt) break;
            float u = u_acc[tk];
            u += __shfl_xor_sync(pm::kFullMask, u, 16);
            u += __shfl_xor_sync(pm::kFullMask, u, 8);
            if (s == 0) {
                const float hnv = hn_all[(static_cast<size_t>(t0 + tk) * hc + c) * D + d];
                sum[tk] = fmaf(hc_fast_sig(u), hnv, sum[tk]);
            }
        }
    }

    if (s == 0) {
#pragma unroll
        for (int tk = 0; tk < NT; ++tk) {
            if (NT > 1 && tk >= nt) break;
            x_all[static_cast<size_t>(t0 + tk) * D + d] = sum[tk] * inv_hc;
        }
    }
}

template <int NT>
__global__ void __launch_bounds__(256)
k_hc_up_mix_s8t16_f32_n(const float* __restrict__ t_all, const uint8_t* __restrict__ w_up,
                        const float* __restrict__ hn_all, int hc, int D, int N, float inv_hc,
                        float* __restrict__ x_all) {
    __shared__ float trot[NT][256];
    const int t0 = static_cast<int>(blockIdx.y) * NT;
    const int nt = min(NT, N - t0);
    if (nt <= 0) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    for (int h = warp; h < 2 * nt; h += 8) {
        const int tk = h >> 1, half_t = h & 1;
        const float* t = t_all + static_cast<size_t>(t0 + tk) * 256;
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = siluf_(t[half_t * 128 + lane * 4 + i] * inv_hc);
        dk::fwht128_warp(v, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) trot[tk][half_t * 128 + lane * 4 + i] = v[i];
    }
    __syncthreads();

    const int r = lane & 15;
    const int half = lane >> 4;
    const int d0_warp = static_cast<int>(blockIdx.x) * 128 + warp * 16;
    const int d = d0_warp + r;
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(w_up);
    const uint8_t* weights = w_up + pm::s8k_t16_weights_offset(hc * D, 256);

    float sum[NT];
#pragma unroll
    for (int tk = 0; tk < NT; ++tk) sum[tk] = 0.0f;

#pragma unroll 1
    for (int c = 0; c < 4; ++c) {
        const int tm = (c * D + d0_warp) >> 4;
        float u_acc[NT];
#pragma unroll
        for (int tk = 0; tk < NT; ++tk) u_acc[tk] = 0.0f;
#pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            const size_t tidx = static_cast<size_t>(tm) * 4 + g;
            const float eff = __half2float(__ushort_as_half(
                pm::ld_u16_a2<false>(reinterpret_cast<const uint8_t*>(scales + tidx * 16 + r))));
            const uint8_t* tile = weights + tidx * 1024;
            const uint4 w0 = pm::ld_u4<false>(reinterpret_cast<const uint4*>(tile + static_cast<size_t>(half) * 256 + r * 16));
            const uint4 w1 = pm::ld_u4<false>(reinterpret_cast<const uint4*>(tile + static_cast<size_t>(2 + half) * 256 + r * 16));
            const int xoff0 = g * 64 + half * 16;
#pragma unroll
            for (int tk = 0; tk < NT; ++tk) {
                if (NT > 1 && tk >= nt) break;
                const float* xp = trot[tk] + xoff0;
                u_acc[tk] = fmaf(eff, hc_dot16_f32(w0, xp) + hc_dot16_f32(w1, xp + 32), u_acc[tk]);
            }
        }
#pragma unroll
        for (int tk = 0; tk < NT; ++tk) {
            if (NT > 1 && tk >= nt) break;
            const float u = u_acc[tk] + __shfl_xor_sync(pm::kFullMask, u_acc[tk], 16);
            if (half == 0) {
                const float hnv = hn_all[(static_cast<size_t>(t0 + tk) * hc + c) * D + d];
                sum[tk] = __fadd_rn(sum[tk], __fmul_rn(sigmoidf_(u), hnv));
            }
        }
    }

    if (half == 0) {
#pragma unroll
        for (int tk = 0; tk < NT; ++tk) {
            if (NT > 1 && tk >= nt) break;
            x_all[static_cast<size_t>(t0 + tk) * D + d] = sum[tk] / static_cast<float>(hc);
        }
    }
}

// ------------------------------------------------------------------------------------------------
// 3. Direct-Register S8_K_T16 Prefill HC Read (HIP gfx11, 1-slice INT8 WMMA + exact F32 w_inj)
// ------------------------------------------------------------------------------------------------
#if defined(STRATA_USE_HIP)
__device__ __forceinline__ pm::iu8frag_t hc_u4_frag(const uint4& u, int half_sel) {
    pm::iu8frag_t f;
#if defined(__GFX12__)
    const uint2 p = half_sel ? make_uint2(u.z, u.w) : make_uint2(u.x, u.y);
    __builtin_memcpy(&f, &p, 8);
#else
    (void)half_sel;
    __builtin_memcpy(&f, &u, 16);
#endif
    return f;
}

__global__ void __launch_bounds__(256)
k_hc_f32_to_bf16_v4(const float* __restrict__ src, uint16_t* __restrict__ dst, size_t n4) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4 v = reinterpret_cast<const float4*>(src)[i];
    reinterpret_cast<uint2*>(dst)[i] = make_uint2(pm::f32x2_to_bf16x2_rn(v.x, v.y), pm::f32x2_to_bf16x2_rn(v.z, v.w));
}

__global__ void __launch_bounds__(256)
k_hc_bf16_to_f32_v4(const uint16_t* __restrict__ src, float* __restrict__ dst, size_t n4) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const uint2 v = reinterpret_cast<const uint2*>(src)[i];
    const float2 a = pm::bf16x2_to_f32x2(v.x), b = pm::bf16x2_to_f32x2(v.y);
    reinterpret_cast<float4*>(dst)[i] = make_float4(a.x, a.y, b.x, b.y);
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
        const float2 ha = pm::bf16x2_to_f32x2(r.x), hb = pm::bf16x2_to_f32x2(r.y);
        h2[i] = make_uint2(pm::f32x2_to_bf16x2_rn(fmaf(yv.x, wgt, ha.x), fmaf(yv.y, wgt, ha.y)),
                           pm::f32x2_to_bf16x2_rn(fmaf(yv.z, wgt, hb.x), fmaf(yv.w, wgt, hb.y)));
    }
}

template <bool FUSE_INJ, bool H_BF16>
__global__ void __launch_bounds__(256)
k_hc_p1_pf(void* __restrict__ h_ptr, const float* __restrict__ y_prev, const float* __restrict__ raw_prev,
           const float* __restrict__ norm_w, int D, float eps,
           int8_t* __restrict__ rot_i8, float* __restrict__ rot_xs, float* __restrict__ rstd_out,
           const float* __restrict__ w_inj, float* __restrict__ raw_part) {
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
            const float2 ha = pm::bf16x2_to_f32x2(raw2.x), hb = pm::bf16x2_to_f32x2(raw2.y);
            hv[sl][0] = ha.x; hv[sl][1] = ha.y; hv[sl][2] = hb.x; hv[sl][3] = hb.y;
            if constexpr (FUSE_INJ) {
                const float4 y4 = yp[idx4];
                hv[sl][0] = fmaf(y4.x, wgt, hv[sl][0]); hv[sl][1] = fmaf(y4.y, wgt, hv[sl][1]);
                hv[sl][2] = fmaf(y4.z, wgt, hv[sl][2]); hv[sl][3] = fmaf(y4.w, wgt, hv[sl][3]);
                *hp = make_uint2(pm::f32x2_to_bf16x2_rn(hv[sl][0], hv[sl][1]),
                                 pm::f32x2_to_bf16x2_rn(hv[sl][2], hv[sl][3]));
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
    ss = pm::warp_sum_dpp(ss);
    if (lane == 0) sh_sum[warp] = ss;
    __syncthreads();
    const float tot = ((sh_sum[0] + sh_sum[1]) + (sh_sum[2] + sh_sum[3])) + ((sh_sum[4] + sh_sum[5]) + (sh_sum[6] + sh_sum[7]));
    const float r = rsqrtf(tot / static_cast<float>(D) + eps);
    if (tid == 0) rstd_out[static_cast<size_t>(tok) * 4 + c] = r;
    const float4* wp = reinterpret_cast<const float4*>(norm_w + wb);
    const int hw = lane >> 4, hl = lane & 15;
    float inj_acc[4] = {};
    const bool do_inj = (w_inj != nullptr && raw_part != nullptr);
    const size_t hd = static_cast<size_t>(4) * D;
#pragma unroll
    for (int sl = 0; sl < 2; ++sl) {
        const int slice = warp + sl * 8;
        const float4 nw = wp[slice * 32 + lane];
        float v[4] = {
            hv[sl][0] * r * (1.0f + nw.x), hv[sl][1] * r * (1.0f + nw.y),
            hv[sl][2] * r * (1.0f + nw.z), hv[sl][3] * r * (1.0f + nw.w)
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
            const size_t col_off = wb + static_cast<size_t>(slice) * 128 + lane * 4;
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const float4 iw = *reinterpret_cast<const float4*>(w_inj + static_cast<size_t>(ri) * hd + col_off);
                inj_acc[ri] = fmaf(iw.x, v[0], fmaf(iw.y, v[1], fmaf(iw.z, v[2], fmaf(iw.w, v[3], inj_acc[ri]))));
            }
        }
    }
    if (do_inj) {
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const float s = pm::warp_sum_dpp(inj_acc[ri]);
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

// Pass 2: Direct-register S8_K_T16 split-K double-buffered INT8 WMMA for w_down [256, 8192].
// Zero s_A and zero s_eff in LDS (17.0 KiB at 64x128 -> 3 CTAs/CU; 0 div255!).
template <int BM, int BN, int THREADS>
__global__ void __launch_bounds__(THREADS)
k_hc_p2_down_wmma(const uint8_t* __restrict__ w_down, int N, const int8_t* __restrict__ rot_i8,
                  const float* __restrict__ rot_xs, float* __restrict__ part, int nz) {
#if defined(__GFX11__)
    static_assert((BM == 64 && BN == 128 && THREADS == 256) || (BM == 32 && BN == 16 && THREADS == 64));
    constexpr int kWarps = THREADS / 32;
    constexpr int kOutStride = (BM == 64) ? 36 : 20;
    __shared__ __align__(16) union {
        struct { uint4 s_B[2][BN][4]; float s_xs[2][BN]; } k;
        float s_out[kWarps][16][kOutStride];
    } smem;

    const int bx = static_cast<int>(blockIdx.x);
    const int by = static_cast<int>(blockIdx.y);
    const int bz = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31, l16 = lane & 15, r0_base = lane >> 4;
    const int row0_blk = bx * BM;
    const int tok0_blk = by * BN;
    const int nt_blk = min(BN, N - tok0_blk);
    if (nt_blk <= 0) return;

    constexpr int K = 8192, ngr = 128;
    const int per_g = ngr / nz;
    const int g0 = bz * per_g, g1 = g0 + per_g;

    const uint16_t* scales_u16 = reinterpret_cast<const uint16_t*>(w_down);
    const uint8_t* weights_i8 = w_down + pm::s8k_t16_weights_offset(256, K);

    const int b_r0 = tid >> 2, b_c = tid & 3;
    const size_t b_ro0 = static_cast<size_t>(tok0_blk + min(b_r0, nt_blk - 1)) * K + static_cast<size_t>(b_c) * 16;
    const size_t b_ro1 = (BN == 128) ? (static_cast<size_t>(tok0_blk + min(b_r0 + 64, nt_blk - 1)) * K + static_cast<size_t>(b_c) * 16) : 0;
    const bool b_ok0 = (b_r0 < nt_blk);
    const size_t xs_ro = static_cast<size_t>(tok0_blk + min(tid & (BN - 1), nt_blk - 1)) * ngr;
    const bool xs_ok = (tid < nt_blk);

    uint4 rb0{}, rb1{};
    float r_xs = 0.0f;

    auto fetch_b = [&](int gi) {
        const size_t goff = static_cast<size_t>(gi) * 64;
        if constexpr (BN == 128) {
            rb0 = *reinterpret_cast<const uint4*>(rot_i8 + b_ro0 + goff);
            rb1 = *reinterpret_cast<const uint4*>(rot_i8 + b_ro1 + goff);
        } else {
            rb0 = b_ok0 ? *reinterpret_cast<const uint4*>(rot_i8 + b_ro0 + goff) : make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < BN) r_xs = xs_ok ? rot_xs[xs_ro + gi] : 0.0f;
    };
    auto store_b = [&](int buf) {
        smem.k.s_B[buf][b_r0][b_c ^ ((b_r0 >> 1) & 3)] = rb0;
        if constexpr (BN == 128) smem.k.s_B[buf][b_r0 + 64][b_c ^ (((b_r0 + 64) >> 1) & 3)] = rb1;
        if (tid < BN) smem.k.s_xs[buf][tid] = r_xs;
    };

    fetch_b(g0); store_b(0); __syncthreads();
    int buf = 0;
    const size_t l16_off = static_cast<size_t>(l16) * 16;

    if constexpr (BM == 64) {
        const int m_warp = warp >> 2, n_warp = warp & 3;
        float tot00[8] = {}, tot10[8] = {}, tot01[8] = {}, tot11[8] = {};
        const int tm0 = (row0_blk + m_warp * 32) >> 4, tm1 = tm0 + 1;
        const int bt0 = n_warp * 32 + l16, bt1 = bt0 + 16;
#pragma unroll 1
        for (int gi = g0; gi < g1; ++gi) {
            const int ngi = gi + 1;
            if (ngi < g1) fetch_b(ngi);
            const uint8_t* a_tile0 = weights_i8 + (static_cast<size_t>(tm0) * ngr + gi) * 1024 + l16_off;
            const uint8_t* a_tile1 = weights_i8 + (static_cast<size_t>(tm1) * ngr + gi) * 1024 + l16_off;
            pm::iacc_t c00 = {}, c10 = {}, c01 = {}, c11 = {};
#pragma unroll 1
            for (int j = 0; j < 4; ++j) {
                const pm::iu8frag_t af0 = hc_u4_frag(*reinterpret_cast<const uint4*>(a_tile0 + static_cast<size_t>(j) * 256), 0);
                const pm::iu8frag_t af1 = hc_u4_frag(*reinterpret_cast<const uint4*>(a_tile1 + static_cast<size_t>(j) * 256), 0);
                const pm::iu8frag_t bf0 = hc_u4_frag(smem.k.s_B[buf][bt0][j ^ ((bt0 >> 1) & 3)], 0);
                const pm::iu8frag_t bf1 = hc_u4_frag(smem.k.s_B[buf][bt1][j ^ ((bt1 >> 1) & 3)], 0);
                c00 = pm::wmma_i32_i8(af0, bf0, c00); c10 = pm::wmma_i32_i8(af1, bf0, c10);
                c01 = pm::wmma_i32_i8(af0, bf1, c01); c11 = pm::wmma_i32_i8(af1, bf1, c11);
            }
            const float isq0 = smem.k.s_xs[buf][bt0], isq1 = smem.k.s_xs[buf][bt1];
            const uint4* sc4_0 = reinterpret_cast<const uint4*>(scales_u16 + (static_cast<size_t>(tm0) * ngr + gi) * 16);
            const uint4* sc4_1 = reinterpret_cast<const uint4*>(scales_u16 + (static_cast<size_t>(tm1) * ngr + gi) * 16);
            const uint4 s0a = sc4_0[0], s0b = sc4_0[1];
            const uint4 s1a = sc4_1[0], s1b = sc4_1[1];
            const uint32_t p0[8] = {s0a.x, s0a.y, s0a.z, s0a.w, s0b.x, s0b.y, s0b.z, s0b.w};
            const uint32_t p1[8] = {s1a.x, s1a.y, s1a.z, s1a.w, s1b.x, s1b.y, s1b.z, s1b.w};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float e0 = __half2float(__ushort_as_half(static_cast<uint16_t>(r0_base ? (p0[i] >> 16) : (p0[i] & 0xFFFFu))));
                const float e1 = __half2float(__ushort_as_half(static_cast<uint16_t>(r0_base ? (p1[i] >> 16) : (p1[i] & 0xFFFFu))));
                tot00[i] = fmaf(e0 * isq0, static_cast<float>(c00[i]), tot00[i]);
                tot10[i] = fmaf(e1 * isq0, static_cast<float>(c10[i]), tot10[i]);
                tot01[i] = fmaf(e0 * isq1, static_cast<float>(c01[i]), tot01[i]);
                tot11[i] = fmaf(e1 * isq1, static_cast<float>(c11[i]), tot11[i]);
            }
            if (ngi < g1) { const int nxt = buf ^ 1; store_b(nxt); __syncthreads(); buf = nxt; }
        }
        __syncthreads();
        float* out = part + static_cast<size_t>(bz) * N * 256;
        const int row0_w = row0_blk + m_warp * 32, tok0_w = tok0_blk + n_warp * 32, tr = lane >> 3, c4 = lane & 7;
        for (int q = 0; q < 2; ++q) {
            for (int i = 0; i < 8; ++i) {
                const int rloc = 2 * i + r0_base;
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
    } else {
        float tot[8] = {};
        const int tm = (row0_blk + warp * 16) >> 4;
#pragma unroll 1
        for (int gi = g0; gi < g1; ++gi) {
            const int ngi = gi + 1;
            if (ngi < g1) fetch_b(ngi);
            const uint8_t* a_tile = weights_i8 + (static_cast<size_t>(tm) * ngr + gi) * 1024 + l16_off;
            pm::iacc_t c0 = {};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const pm::iu8frag_t af = hc_u4_frag(*reinterpret_cast<const uint4*>(a_tile + static_cast<size_t>(j) * 256), 0);
                const pm::iu8frag_t bf = hc_u4_frag(smem.k.s_B[buf][l16][j ^ ((l16 >> 1) & 3)], 0);
                c0 = pm::wmma_i32_i8(af, bf, c0);
            }
            const float isq = smem.k.s_xs[buf][l16];
            const uint4* sc4 = reinterpret_cast<const uint4*>(scales_u16 + (static_cast<size_t>(tm) * ngr + gi) * 16);
            const uint4 sa = sc4[0], sb = sc4[1];
            const uint32_t sp[8] = {sa.x, sa.y, sa.z, sa.w, sb.x, sb.y, sb.z, sb.w};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float e0 = __half2float(__ushort_as_half(static_cast<uint16_t>(r0_base ? (sp[i] >> 16) : (sp[i] & 0xFFFFu))));
                tot[i] = fmaf(e0 * isq, static_cast<float>(c0[i]), tot[i]);
            }
            if (ngi < g1) { const int nxt = buf ^ 1; store_b(nxt); __syncthreads(); buf = nxt; }
        }
        __syncthreads();
        float* out = part + static_cast<size_t>(bz) * N * 256;
        const int row0_w = row0_blk + warp * 16, tr = lane >> 2, c4 = lane & 3;
#pragma unroll
        for (int i = 0; i < 8; ++i) smem.s_out[warp][l16][2 * i + r0_base] = tot[i];
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int tk = pass * 8 + tr;
            if (tk < N) {
                *reinterpret_cast<float4*>(out + static_cast<size_t>(tk) * 256 + row0_w + c4 * 4) =
                    *reinterpret_cast<const float4*>(&smem.s_out[warp][tk][c4 * 4]);
            }
        }
    }
#else
    (void)w_down; (void)N; (void)rot_i8; (void)rot_xs; (void)part; (void)nz;
#endif
}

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

// Pass 4: Direct-register S8_K_T16 INT8 WMMA for w_up [8192, 256] + fused sigmoid mix + optional FWHT-128 xr / i8.
// Zero s_A, zero s_eff, ZERO inner barriers across g=0..3! (16.75 KiB LDS at TN=32 -> 3 CTAs/CU!)
template <bool H_BF16, int TN = 32>
__global__ void __launch_bounds__(256)
k_hc_p4_up_mix_swiz4_pf(const uint8_t* __restrict__ w_up,
                        const int8_t* __restrict__ trot_i8, const float* __restrict__ trot_xs,
                        const void* __restrict__ h_ptr, const float* __restrict__ norm_w,
                        const float* __restrict__ rstd, int D, int N,
                        float* __restrict__ x_out, float* __restrict__ xr_out,
                        int8_t* __restrict__ xr_i8_out, float* __restrict__ xr_xs_out) {
#if defined(__GFX11__)
    constexpr int kNq = TN / 16;
    __shared__ __align__(16) union {
        struct {
            uint4 s_B[4][TN][4];
            float s_txs[4][TN];
            float u_sh[16][132];
        } k;
        float x_sh[TN][128];
    } smem;

    const int ntb = (N + TN - 1) / TN;
    const int d_grp = static_cast<int>(blockIdx.x) / (ntb * 4);
    const int rem = static_cast<int>(blockIdx.x) - d_grp * (ntb * 4);
    const int t_blk = rem >> 2;
    const int d_blk = d_grp * 4 + (rem & 3);
    const int tok0 = t_blk * TN, d0_blk = d_blk * 128;
    const int nt = min(TN, N - tok0);
    if (nt <= 0 || d0_blk >= D) return;

    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31, l16 = lane & 15, r0_base = lane >> 4;
#pragma unroll
    for (int it = 0; it < kNq; ++it) {
        const int idx = it * 256 + tid;
        const int t = idx >> 4, g = (idx >> 2) & 3, c4 = idx & 3;
        const int tk = tok0 + min(t, nt - 1);
        smem.k.s_B[g][t][c4 ^ ((t >> 1) & 3)] =
            reinterpret_cast<const uint4*>(trot_i8 + static_cast<size_t>(tk) * 256)[g * 4 + c4];
    }
    if (tid < TN * 4) {
        const int t = tid >> 2, g = tid & 3;
        const int tk = tok0 + min(t, nt - 1);
        smem.k.s_txs[g][t] = (t < nt) ? trot_xs[static_cast<size_t>(tk) * 4 + g] : 0.0f;
    }
    __syncthreads();

    const uint16_t* scales_u16 = reinterpret_cast<const uint16_t*>(w_up);
    const uint8_t* weights_i8 = w_up + pm::s8k_t16_weights_offset(4 * D, 256);
    const size_t l16_off = static_cast<size_t>(l16) * 16;

    const int ct = tid >> 4, cd = (tid & 15) * 8;
    const int er_base = warp * 16;
    float x_reg[kNq][8] = {};

#pragma unroll 1
    for (int c = 0; c < 4; ++c) {
        const int tm = ((c * D + d0_blk) >> 4) + warp;
        float u0[8] = {}, u1[kNq > 1 ? 8 : 1] = {};
#pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            const uint8_t* a_tile = weights_i8 + (static_cast<size_t>(tm) * 4 + g) * 1024 + l16_off;
            pm::iacc_t cg0 = {}, cg1 = {};
#pragma unroll 1
            for (int j = 0; j < 4; ++j) {
                const pm::iu8frag_t af = hc_u4_frag(*reinterpret_cast<const uint4*>(a_tile + static_cast<size_t>(j) * 256), 0);
                cg0 = pm::wmma_i32_i8(af, hc_u4_frag(smem.k.s_B[g][l16][j ^ ((l16 >> 1) & 3)], 0), cg0);
                if constexpr (kNq > 1) {
                    const int c1 = 16 + l16;
                    cg1 = pm::wmma_i32_i8(af, hc_u4_frag(smem.k.s_B[g][c1][j ^ ((c1 >> 1) & 3)], 0), cg1);
                }
            }
            const float is0 = smem.k.s_txs[g][l16];
            const float is1 = (kNq > 1) ? smem.k.s_txs[g][16 + l16] : 0.0f;
            const uint4* sc4 = reinterpret_cast<const uint4*>(scales_u16 + (static_cast<size_t>(tm) * 4 + g) * 16);
            const uint4 sa = sc4[0], sb = sc4[1];
            const uint32_t sp[8] = {sa.x, sa.y, sa.z, sa.w, sb.x, sb.y, sb.z, sb.w};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float e = __half2float(__ushort_as_half(static_cast<uint16_t>(r0_base ? (sp[i] >> 16) : (sp[i] & 0xFFFFu))));
                u0[i] = fmaf(e * is0, static_cast<float>(cg0[i]), u0[i]);
                if constexpr (kNq > 1) u1[i] = fmaf(e * is1, static_cast<float>(cg1[i]), u1[i]);
            }
        }
        const float4* nwp = reinterpret_cast<const float4*>(norm_w + static_cast<size_t>(c) * D + d0_blk + cd);
        const float4 nw0 = nwp[0], nw1 = nwp[1];
        const float nw[8] = {1.0f + nw0.x, 1.0f + nw0.y, 1.0f + nw0.z, 1.0f + nw0.w,
                             1.0f + nw1.x, 1.0f + nw1.y, 1.0f + nw1.z, 1.0f + nw1.w};
#pragma unroll
        for (int q = 0; q < kNq; ++q) {
            if (q == 1) __syncthreads();
#pragma unroll
            for (int i = 0; i < 8; ++i)
                smem.k.u_sh[l16][er_base + 2 * i + r0_base] = (q == 0 ? u0[i] : u1[kNq > 1 ? i : 0]);
            __syncthreads();
            const int tk = tok0 + q * 16 + ct;
            if (tk < N) {
                const float rs = rstd[static_cast<size_t>(tk) * 4 + c];
                const float4 uv0 = *reinterpret_cast<const float4*>(&smem.k.u_sh[ct][cd]);
                const float4 uv1 = *reinterpret_cast<const float4*>(&smem.k.u_sh[ct][cd + 4]);
                float hv[8];
                if constexpr (H_BF16) {
                    const uint4 hraw = *reinterpret_cast<const uint4*>(
                        reinterpret_cast<const uint16_t*>(h_ptr) + (static_cast<size_t>(tk) * 4 + c) * D + d0_blk + cd);
                    const float2 h0 = pm::bf16x2_to_f32x2(hraw.x), h1 = pm::bf16x2_to_f32x2(hraw.y);
                    const float2 h2 = pm::bf16x2_to_f32x2(hraw.z), h3 = pm::bf16x2_to_f32x2(hraw.w);
                    hv[0] = h0.x; hv[1] = h0.y; hv[2] = h1.x; hv[3] = h1.y;
                    hv[4] = h2.x; hv[5] = h2.y; hv[6] = h3.x; hv[7] = h3.y;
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
                    am = hc_dpp_max16(am);
                    const float inv = am > 0.0f ? 127.0f / am : 0.0f;
                    const uint32_t pk = (static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v[0] * inv)))) & 0xFFu) |
                                        ((static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v[1] * inv)))) & 0xFFu) << 8) |
                                        ((static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v[2] * inv)))) & 0xFFu) << 16) |
                                        ((static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v[3] * inv)))) & 0xFFu) << 24);
                    *reinterpret_cast<uint32_t*>(xr_i8_out + static_cast<size_t>(tk) * D + d0_blk + lane * 4) = pk;
                    if (hl == 0) xr_xs_out[static_cast<size_t>(tk) * (D >> 6) + (d0_blk >> 6) + hw] = am / 127.0f;
                }
                if (xr_out) {
                    *reinterpret_cast<float4*>(xr_out + static_cast<size_t>(tk) * D + d0_blk + lane * 4) =
                        make_float4(v[0], v[1], v[2], v[3]);
                }
            }
        }
    }
#else
    (void)w_up; (void)trot_i8; (void)trot_xs; (void)h_ptr; (void)norm_w; (void)rstd;
    (void)D; (void)N; (void)x_out; (void)xr_out; (void)xr_i8_out; (void)xr_xs_out;
#endif
}

template <bool H_BF16>
bool run_hc_prefill_halo_impl(void* h_ptr, const float* y_prev, const float* raw_prev, const float* norm_w,
                              const uint8_t* w_down, const uint8_t* w_up, const float* w_inj,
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

    if (y_prev && raw_prev) {
        k_hc_p1_pf<true, H_BF16><<<dim3(4, static_cast<unsigned>(N)), 256, 0, s>>>(
            h_ptr, y_prev, raw_prev, norm_w, D, eps, rot_i8, rot_xs, rstd, raw_part ? w_inj : nullptr, raw_part);
    } else {
        k_hc_p1_pf<false, H_BF16><<<dim3(4, static_cast<unsigned>(N)), 256, 0, s>>>(
            h_ptr, nullptr, nullptr, norm_w, D, eps, rot_i8, rot_xs, rstd, raw_part ? w_inj : nullptr, raw_part);
    }

    const int nz = (N <= 16) ? 8 : ((N >= 256) ? 2 : 4);
    if (N <= 16) {
        k_hc_p2_down_wmma<32, 16, 64><<<dim3(8u, 1u, static_cast<unsigned>(nz)), 64, 0, s>>>(
            w_down, N, rot_i8, rot_xs, u_scratch, nz);
    } else {
        k_hc_p2_down_wmma<64, 128, 256><<<dim3(4u, static_cast<unsigned>((N + 127) / 128), static_cast<unsigned>(nz)), 256, 0, s>>>(
            w_down, N, rot_i8, rot_xs, u_scratch, nz);
    }

    k_hc_p3_sk_pf<<<static_cast<unsigned>(N), 64, 0, s>>>(u_scratch, N, nz, trot_i8, trot_xs, raw_part, raw_part ? raw : nullptr);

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

// ------------------------------------------------------------------------------------------------
// 4. Shared dense Q8_1 scratch & custom S4_K..S6_K dispatcher
// ------------------------------------------------------------------------------------------------
strata::ling32::gpu::Q8Blk* g_halo_q8_buf = nullptr;
int g_halo_q8_cap = 0;
bool g_halo_q8_from_pool = false;

template <int CODE>
void dispatch_skf_q8(const uint8_t* W, int rows, int K, const strata::ling32::gpu::Q8Blk* q8x, int N,
                     float* out, int out_stride, cudaStream_t s) {
    const auto* xq = reinterpret_cast<const pm::Q8Block64*>(q8x);
    const unsigned gx = static_cast<unsigned>((rows + 3) / 4);
    if (N == 1) {
        pm::k_gemv_sk_q8_engine<CODE, 1, 1, false, false><<<dim3(gx, 1u), 128, 0, s>>>(W, nullptr, rows, K, xq, 1, out, out_stride, 0);
    } else {
        pm::k_gemv_sk_q8_engine<CODE, 1, 4, false, false><<<dim3(gx, static_cast<unsigned>((N + 3) / 4)), 128, 0, s>>>(W, nullptr, rows, K, xq, N, out, out_stride, 0);
    }
}

}  // namespace

// ------------------------------------------------------------------------------------------------
// Public API
// ------------------------------------------------------------------------------------------------
bool hc_fused_ok_halo(int hc, int D, int rank, int K, int N) {
    return hc == 4 && D == 2048 && rank == 256 && K == hc * D && N >= 1 && N <= 64;
}

void hc_inject_read_fused_fn_halo(float* h, const float* y_prev, const float* raw_prev, const float* norm_w,
                                  const uint8_t* w_down, const uint8_t* w_up, const float* w_inj,
                                  int hc, int D, int rank, float eps, int N, float* hn, float* rot,
                                  float* t, float* raw, float* x, cudaStream_t s) {
    if (N < 1) return;
    if (N > 64) N = 64;
    if (y_prev && raw_prev) {
        k_hc_norm_rot_t<true><<<dim3(hc, N), 256, 0, s>>>(h, y_prev, raw_prev, norm_w, hc, D, eps, hn, rot);
    } else {
        k_hc_norm_rot_t<false><<<dim3(hc, N), 256, 0, s>>>(h, nullptr, nullptr, norm_w, hc, D, eps, hn, rot);
    }
    gemv_s8t16_f32(w_down, rank, hc * D, rot, N, t, rank, s);
    if (w_inj && raw) {
        strata::ling32::gpu::gemv_f32(w_inj, hc, hc * D, rot, N, raw, s);
    }
    const unsigned gx = static_cast<unsigned>(D >> 7);
    const float inv_hc = 1.0f / static_cast<float>(hc);
    if (N == 1) {
        k_hc_up_mix_s8t16_f32_n<1><<<dim3(gx, 1u), 256, 0, s>>>(t, w_up, hn, hc, D, 1, inv_hc, x);
    } else {
        k_hc_up_mix_s8t16_f32_n<4><<<dim3(gx, static_cast<unsigned>((N + 3) / 4)), 256, 0, s>>>(t, w_up, hn, hc, D, N, inv_hc, x);
    }
}

void hc_read_fused_fn_halo(const float* h, const float* norm_w, const uint8_t* w_down, const uint8_t* w_up, const float* w_inj,
                           int hc, int D, int rank, float eps, int N, float* hn, float* rot,
                           float* t, float* raw, float* x, cudaStream_t s) {
    hc_inject_read_fused_fn_halo(const_cast<float*>(h), nullptr, nullptr, norm_w, w_down, w_up, w_inj, hc, D, rank, eps, N, hn, rot, t, raw, x, s);
}

void hc_inject_read_fused_fn_q8(float* h, const float* y_prev, const float* raw_prev, const float* norm_w,
                                const uint8_t* w_down, const uint8_t* w_up, const float* w_inj,
                                int hc, int D, int rank, float eps, int N, float* hn, float* rot,
                                float* t, float* raw, float* x, cudaStream_t s) {
    if (N < 1) return;
    if (N > 64) N = 64;
    auto* xq = reinterpret_cast<strata::ling32::gpu::Q8Blk*>(rot);
    const size_t q8_bytes = ((static_cast<size_t>(N) * static_cast<size_t>((hc * D) >> 6) * sizeof(strata::ling32::gpu::Q8Blk)) + 255u) & ~size_t(255u);
    float* raw_part = (w_inj && raw) ? reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(rot) + q8_bytes) : nullptr;
    if (y_prev && raw_prev) {
        k_hc_norm_rot_q8_t<true><<<dim3(hc, N), 256, 0, s>>>(h, y_prev, raw_prev, norm_w, hc, D, eps, hn, xq, raw_part ? w_inj : nullptr, raw_part);
    } else {
        k_hc_norm_rot_q8_t<false><<<dim3(hc, N), 256, 0, s>>>(h, nullptr, nullptr, norm_w, hc, D, eps, hn, xq, raw_part ? w_inj : nullptr, raw_part);
    }
    gemv_s8t16_q8_pre_halo(w_down, rank, hc * D, xq, N, t, rank, s);
    const unsigned gx = static_cast<unsigned>(D >> 5);
    const float inv_hc = 1.0f / static_cast<float>(hc);
    if (N == 1) {
        k_hc_up_mix_s8t16_q8_n<1><<<dim3(gx, 1u), 128, 0, s>>>(t, w_up, hn, hc, D, 1, inv_hc, x, raw_part, raw_part ? raw : nullptr);
    } else if (N == 2) {
        k_hc_up_mix_s8t16_q8_n<2><<<dim3(gx, 1u), 128, 0, s>>>(t, w_up, hn, hc, D, 2, inv_hc, x, raw_part, raw_part ? raw : nullptr);
    } else if (N <= 4) {
        k_hc_up_mix_s8t16_q8_n<4><<<dim3(gx, 1u), 128, 0, s>>>(t, w_up, hn, hc, D, N, inv_hc, x, raw_part, raw_part ? raw : nullptr);
    } else {
        k_hc_up_mix_s8t16_q8_n<8><<<dim3(gx, static_cast<unsigned>((N + 7) / 8)), 128, 0, s>>>(t, w_up, hn, hc, D, N, inv_hc, x, raw_part, raw_part ? raw : nullptr);
    }
}

void hc_read_fused_fn_q8(const float* h, const float* norm_w, const uint8_t* w_down, const uint8_t* w_up, const float* w_inj,
                         int hc, int D, int rank, float eps, int N, float* hn, float* rot,
                         float* t, float* raw, float* x, cudaStream_t s) {
    hc_inject_read_fused_fn_q8(const_cast<float*>(h), nullptr, nullptr, norm_w, w_down, w_up, w_inj, hc, D, rank, eps, N, hn, rot, t, raw, x, s);
}

bool hc_read_prefill_halo(const float* h, const float* norm_w, const uint8_t* w_down, const uint8_t* w_up, const float* w_inj,
                          int hc, int D, int rank, float eps, int N, float* rot_scratch,
                          float* u_scratch, float* t, float* trot_scratch, float* raw, float* x, cudaStream_t s, float* xr_out) {
    return hc_inject_read_prefill_halo(const_cast<float*>(h), nullptr, nullptr, norm_w, w_down, w_up, w_inj, hc, D, rank, eps, N, rot_scratch, u_scratch, t, trot_scratch, raw, x, s, xr_out);
}

bool hc_inject_read_prefill_halo(float* h, const float* y_prev, const float* raw_prev, const float* norm_w,
                                 const uint8_t* w_down, const uint8_t* w_up, const float* w_inj,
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
                                        const uint8_t* w_down, const uint8_t* w_up, const float* w_inj,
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
                                      const uint8_t* w_down, const uint8_t* w_up, const float* w_inj,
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
int halo_dense_q8_cap() { return g_halo_q8_cap; }
strata::ling32::gpu::Q8Blk* halo_dense_q8_buf() { return g_halo_q8_buf; }

void gemv_skf_q8_pre_halo(const uint8_t* W, int code, int rows, int K,
                          const strata::ling32::gpu::Q8Blk* q8x, int N, float* out, int out_stride, cudaStream_t s) {
    if (N < 1) return;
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
    if (!g_halo_q8_buf || N > 16 || (K & 255) != 0 || N * (K >> 6) > g_halo_q8_cap || (code != 4 && code != 5 && code != 6)) {
        strata::ling32::gpu::gemv_sk(W, code, rows, K, x, false, N, out, out_stride, false, s);
        return;
    }
    strata::ling32::gpu::quant_q8(x, g_halo_q8_buf, N, K, false, s);
    gemv_skf_q8_pre_halo(W, code, rows, K, g_halo_q8_buf, N, out, out_stride, s);
}

}  // namespace strata::q4lite::gpu
