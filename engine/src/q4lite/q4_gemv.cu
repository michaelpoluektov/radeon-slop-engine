// src/q4lite/q4_gemv.cu - GEMV over the packed S8_K matrices (Ling's repack_s8 layout: int8 codes [rows][K], fp32 group scales eff [rows][K / 64]) for 1..4 tokens.
//
// Ling's gemv_s8p1 gives one warp a whole row and unrolls the superblock loop by 2, so a 2 MB hyper-connection matrix (256 rows x 8192) runs as 64 blocks whose
// warps each walk 32 superblocks with two loads in flight: 12 us instead of the 3 us its bytes need.  Here WPR warps share a row (split along the superblocks,
// partial sums combined in a fixed order through shared memory) and the loop is unrolled far enough to keep all loads of a warp in flight; NT tokens share the weight
// reads (speculative verify windows).  The result differs from gemv_s8p1 only by the float summation order (rounding level, deterministic).
#include "q4_gemv.hpp"
#include "strata/core/q4_arch_switch.hpp"

#include <cuda_fp16.h>

#include <cstdint>
#include <cstdlib>

namespace strata::q4lite::gpu {

namespace {

typedef uint32_t gemv_u32_a2_t __attribute__((aligned(2)));
typedef uint64_t gemv_u64_a2_t __attribute__((aligned(2)));
__device__ __forceinline__ uint32_t gemv_ld32_a2(const uint8_t* p) { return *reinterpret_cast<const gemv_u32_a2_t*>(p); }
__device__ __forceinline__ uint64_t gemv_ld64_a2(const uint8_t* p) { return *reinterpret_cast<const gemv_u64_a2_t*>(p); }
__device__ __forceinline__ float div255_gemv(uint32_t u) {
    const float uf = __uint_as_float(u | 0x4B000000u) - 8388608.0f;
    const float rcp = 1.0f / 255.0f;
    const float q = uf * rcp;
    const float r = fmaf(-q, 255.0f, uf);
    return fmaf(r, rcp, q);
}

#if !defined(STRATA_USE_HIP)
template <int WPR, int UNR, int NT>
__global__ void __launch_bounds__(128) k_s8_split(const int8_t* __restrict__ q, const float* __restrict__ ep, int rows, int K, const float* __restrict__ x, float* __restrict__ out, int out_stride, int nv) {
    constexpr int RPB = 4 / WPR;                       // rows per block (4 warps per block)
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row_in_block = warp / WPR, part = warp % WPR;
    const int row = blockIdx.x * RPB + row_in_block;
    const int nsb = K >> 8;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    if (row < rows) {
        const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
        const int8_t* qr = q + static_cast<size_t>(row) * K;
        const float* er = ep + static_cast<size_t>(row) * (K >> 6);
#pragma unroll UNR
        for (int sb = part; sb < nsb; sb += WPR) {
            const float eff = er[sb * 4 + g];
            const uint2 w = *reinterpret_cast<const uint2*>(qr + sb * 256 + idx0);
            const uint32_t ww[2] = {w.x, w.y};
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (NT > 4 && t >= nv) break;   // window of nv < NT tokens (NT = 8, 12, 16 pad up)
                const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * K + sb * 256 + idx0);
                const float4 xa = xp[0], xb = xp[1];
                const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
                float s = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) s += static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)) * xs[j];
                acc[t] += eff * s;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) acc[t] += __shfl_xor_sync(0xFFFFFFFFu, acc[t], off);
    if (WPR == 1) {
        if (lane == 0 && row < rows)
#pragma unroll
            for (int t = 0; t < NT; ++t) if (NT <= 4 || t < nv) out[static_cast<size_t>(t) * out_stride + row] = acc[t];
    } else {
        __shared__ float part_sum[4][NT];
#pragma unroll
        for (int t = 0; t < NT; ++t)
            if (lane == 0) part_sum[warp][t] = acc[t];
        __syncthreads();
        if (lane == 0 && part == 0 && row < rows) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (NT > 4 && t >= nv) break;   // window of nv < NT tokens (NT = 8, 12, 16 pad up)
                float r = part_sum[warp][t];
#pragma unroll
                for (int p = 1; p < WPR; ++p) r += part_sum[warp + p][t];   // fixed order
                if (NT <= 4 || t < nv) out[static_cast<size_t>(t) * out_stride + row] = r;
            }
        }
    }
}
#endif

// The same GEMV straight over the FILE form of an S8_K matrix (262-byte superblocks: fp16 D, 4 group bytes u, 256 int8 codes; rows are nsb * 262 bytes, so a superblock starts 2 mod 4 bytes
// apart): the 8 codes of a lane are read as aligned 32-bit words (two words, or three and a funnel shift when the superblock phase is 2 mod 4: warp-uniform) and the group scale is
// computed with the expression of ling32's repack_s8 (Dh * (u / 255.0f)), so every result is bit-identical to k_s8_split over the packed copy.  No packed copy needed (cards that are short of VRAM).
template <int WPR, int UNR, int NT>
__global__ void __launch_bounds__(128) k_s8f_split(const uint8_t* __restrict__ W, int rows, int K, const float* __restrict__ x, float* __restrict__ out, int out_stride, int nv) {
    constexpr int RPB = 4 / WPR;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row_in_block = warp / WPR, part = warp % WPR;
    const int row = blockIdx.x * RPB + row_in_block;
    const int nsb = K >> 8;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    if (row < rows) {
        const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
        const uint8_t* wr = W + static_cast<size_t>(row) * nsb * 262;
#pragma unroll UNR
        for (int sb = part; sb < nsb; sb += WPR) {
            const uint8_t* sbp = wr + static_cast<size_t>(sb) * 262;
            uint32_t ww[2];
#if defined(__GFX11__) || defined(__GFX12__)
            const uint64_t hdr = gemv_ld64_a2(sbp);
            const float Dh = __half2float(__ushort_as_half(static_cast<unsigned short>(hdr & 0xFFFFu)));
            const float eff = Dh * div255_gemv(static_cast<uint32_t>((hdr >> (16 + (g << 3))) & 0xFFu));
            const uint64_t w64 = gemv_ld64_a2(sbp + 6 + idx0);
            ww[0] = static_cast<uint32_t>(w64);
            ww[1] = static_cast<uint32_t>(w64 >> 32);
#else
            const float Dh = __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(sbp)));
            const float eff = Dh * div255_gemv(sbp[2 + g]);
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
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (NT > 4 && t >= nv) break;   // window of nv < NT tokens (NT = 8, 12, 16 pad up)
                const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * K + sb * 256 + idx0);
                const float4 xa = xp[0], xb = xp[1];
                const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
                float s = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) s += static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)) * xs[j];
                acc[t] += eff * s;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) acc[t] += __shfl_xor_sync(0xFFFFFFFFu, acc[t], off);
    if (WPR == 1) {
        if (lane == 0 && row < rows)
#pragma unroll
            for (int t = 0; t < NT; ++t) if (NT <= 4 || t < nv) out[static_cast<size_t>(t) * out_stride + row] = acc[t];
    } else {
        __shared__ float part_sum[4][NT];
#pragma unroll
        for (int t = 0; t < NT; ++t)
            if (lane == 0) part_sum[warp][t] = acc[t];
        __syncthreads();
        if (lane == 0 && part == 0 && row < rows) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (NT > 4 && t >= nv) break;   // window of nv < NT tokens (NT = 8, 12, 16 pad up)
                float r = part_sum[warp][t];
#pragma unroll
                for (int p = 1; p < WPR; ++p) r += part_sum[warp + p][t];   // fixed order
                if (NT <= 4 || t < nv) out[static_cast<size_t>(t) * out_stride + row] = r;
            }
        }
    }
}

template <int NT>
void launch_f(const uint8_t* W, int rows, int K, const float* x, float* out, int out_stride, int nv, cudaStream_t s) {
    const int nsb = K >> 8;
#if defined(STRATA_USE_HIP)
    constexpr int kUnr = 2;   // HIP RDNA3: avoids 108-176 VGPR blowup while keeping full load pipelining
#else
    constexpr int kUnr = 8;
#endif
    if (nsb >= 16) k_s8f_split<4, kUnr, NT><<<rows, 128, 0, s>>>(W, rows, K, x, out, out_stride, nv);
    else if (nsb >= 4) k_s8f_split<2, kUnr, NT><<<(rows + 1) / 2, 128, 0, s>>>(W, rows, K, x, out, out_stride, nv);
    else k_s8f_split<1, 4, NT><<<(rows + 3) / 4, 128, 0, s>>>(W, rows, K, x, out, out_stride, nv);
}

#if !defined(STRATA_USE_HIP)
template <int NT>
void launch(const int8_t* q, const float* ep, int rows, int K, const float* x, float* out, int out_stride, int nv, cudaStream_t s) {
    const int nsb = K >> 8;
#if defined(STRATA_USE_HIP)
    constexpr int kUnr = 2;
#else
    constexpr int kUnr = 8;
#endif
    if (nsb >= 16) k_s8_split<4, kUnr, NT><<<rows, 128, 0, s>>>(q, ep, rows, K, x, out, out_stride, nv);
    else if (nsb >= 4) k_s8_split<2, kUnr, NT><<<(rows + 1) / 2, 128, 0, s>>>(q, ep, rows, K, x, out, out_stride, nv);
    else k_s8_split<1, 4, NT><<<(rows + 3) / 4, 128, 0, s>>>(q, ep, rows, K, x, out, out_stride, nv);
}

__device__ __forceinline__ float s8_swiglu_val(float g, float u) {
    return (g / (1.0f + expf(-g))) * u;
}

template <int WPR, int UNR, int NT>
__global__ void __launch_bounds__(128) k_s8_swiglu2(const int8_t* __restrict__ qg, const float* __restrict__ epg, const int8_t* __restrict__ qu, const float* __restrict__ epu, int rows, int K,
                                                    const float* __restrict__ x, float* __restrict__ out, int out_stride, int nv) {
    constexpr int RPB = 4 / WPR;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row_in_block = warp / WPR, part = warp % WPR;
    const int row = blockIdx.x * RPB + row_in_block;
    const int nsb = K >> 8;
    float ag[NT], au[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) ag[t] = au[t] = 0.0f;
    if (row < rows) {
        const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
        const int8_t* qgr = qg + static_cast<size_t>(row) * K;
        const int8_t* qur = qu + static_cast<size_t>(row) * K;
        const float* egr = epg + static_cast<size_t>(row) * (K >> 6);
        const float* eur = epu + static_cast<size_t>(row) * (K >> 6);
#pragma unroll UNR
        for (int sb = part; sb < nsb; sb += WPR) {
            const float effg = egr[sb * 4 + g], effu = eur[sb * 4 + g];
            const uint2 wg = *reinterpret_cast<const uint2*>(qgr + sb * 256 + idx0);
            const uint2 wu = *reinterpret_cast<const uint2*>(qur + sb * 256 + idx0);
            const uint32_t wwg[2] = {wg.x, wg.y}, wwu[2] = {wu.x, wu.y};
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (NT > 4 && t >= nv) break;
                const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * K + sb * 256 + idx0);
                const float4 xa = xp[0], xb = xp[1];
                const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
                float sg = 0.0f, su = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    sg += static_cast<float>(static_cast<int8_t>((wwg[j >> 2] >> (8 * (j & 3))) & 0xFFu)) * xs[j];
                    su += static_cast<float>(static_cast<int8_t>((wwu[j >> 2] >> (8 * (j & 3))) & 0xFFu)) * xs[j];
                }
                ag[t] += effg * sg;
                au[t] += effu * su;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            ag[t] += __shfl_xor_sync(0xFFFFFFFFu, ag[t], off);
            au[t] += __shfl_xor_sync(0xFFFFFFFFu, au[t], off);
        }
    }
    if (WPR == 1) {
        if (lane == 0 && row < rows)
#pragma unroll
            for (int t = 0; t < NT; ++t) if (NT <= 4 || t < nv) out[static_cast<size_t>(t) * out_stride + row] = s8_swiglu_val(ag[t], au[t]);
    } else {
        __shared__ float pg[4][NT], pu[4][NT];
#pragma unroll
        for (int t = 0; t < NT; ++t)
            if (lane == 0) { pg[warp][t] = ag[t]; pu[warp][t] = au[t]; }
        __syncthreads();
        if (lane == 0 && part == 0 && row < rows) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (NT > 4 && t >= nv) break;
                float rg = pg[warp][t], ru = pu[warp][t];
#pragma unroll
                for (int p = 1; p < WPR; ++p) { rg += pg[warp + p][t]; ru += pu[warp + p][t]; }
                out[static_cast<size_t>(t) * out_stride + row] = s8_swiglu_val(rg, ru);
            }
        }
    }
}

template <int NT>
void launch_swiglu2(const int8_t* qg, const float* epg, const int8_t* qu, const float* epu, int rows, int K, const float* x, float* out, int out_stride, int nv, cudaStream_t s) {
    const int nsb = K >> 8;
    if (nsb >= 16) k_s8_swiglu2<4, 4, NT><<<rows, 128, 0, s>>>(qg, epg, qu, epu, rows, K, x, out, out_stride, nv);
    else if (nsb >= 4) k_s8_swiglu2<2, 4, NT><<<(rows + 1) / 2, 128, 0, s>>>(qg, epg, qu, epu, rows, K, x, out, out_stride, nv);
    else k_s8_swiglu2<1, 4, NT><<<(rows + 3) / 4, 128, 0, s>>>(qg, epg, qu, epu, rows, K, x, out, out_stride, nv);
}
#endif

}  // namespace

void gemv_s8f(const uint8_t* W, int rows, int K, const float* x, int N, float* out, int out_stride, cudaStream_t s) {
    for (int t0 = 0; t0 < N; t0 += 4) {
        const int nb = (N - t0 < 4) ? (N - t0) : 4;
        const float* xb = x + static_cast<size_t>(t0) * K;
        float* ob = out + static_cast<size_t>(t0) * out_stride;
        switch (nb) {
            case 1: launch_f<1>(W, rows, K, xb, ob, out_stride, nb, s); break;
            case 2: launch_f<2>(W, rows, K, xb, ob, out_stride, nb, s); break;
            case 3: launch_f<3>(W, rows, K, xb, ob, out_stride, nb, s); break;
            default: launch_f<4>(W, rows, K, xb, ob, out_stride, nb, s); break;
        }
    }
}

void gemv_s8_split(const int8_t* q, const float* ep, int rows, int K, const float* x, int N, float* out, int out_stride, cudaStream_t s) {
#if defined(STRATA_USE_HIP)
    (void)q; (void)ep; (void)rows; (void)K; (void)x; (void)N; (void)out; (void)out_stride; (void)s;
    std::abort();
#else
    for (int t0 = 0; t0 < N; t0 += 4) {
        const int nb = (N - t0 < 4) ? (N - t0) : 4;
        const float* xb = x + static_cast<size_t>(t0) * K;
        float* ob = out + static_cast<size_t>(t0) * out_stride;
        switch (nb) {
            case 1: launch<1>(q, ep, rows, K, xb, ob, out_stride, nb, s); break;
            case 2: launch<2>(q, ep, rows, K, xb, ob, out_stride, nb, s); break;
            case 3: launch<3>(q, ep, rows, K, xb, ob, out_stride, nb, s); break;
            default: launch<4>(q, ep, rows, K, xb, ob, out_stride, nb, s); break;
        }
    }
#endif
}

void gemv2_swiglu_s8_split(const int8_t* qg, const float* epg, const int8_t* qu, const float* epu, int rows, int K, const float* x, int N, float* out, int out_stride, cudaStream_t s) {
#if defined(STRATA_USE_HIP)
    (void)qg; (void)epg; (void)qu; (void)epu; (void)rows; (void)K; (void)x; (void)N; (void)out; (void)out_stride; (void)s;
    std::abort();
#else
    for (int t0 = 0; t0 < N; t0 += 4) {
        const int nb = (N - t0 < 4) ? (N - t0) : 4;
        const float* xb = x + static_cast<size_t>(t0) * K;
        float* ob = out + static_cast<size_t>(t0) * out_stride;
        switch (nb) {
            case 1: launch_swiglu2<1>(qg, epg, qu, epu, rows, K, xb, ob, out_stride, nb, s); break;
            case 2: launch_swiglu2<2>(qg, epg, qu, epu, rows, K, xb, ob, out_stride, nb, s); break;
            case 3: launch_swiglu2<3>(qg, epg, qu, epu, rows, K, xb, ob, out_stride, nb, s); break;
            default: launch_swiglu2<4>(qg, epg, qu, epu, rows, K, xb, ob, out_stride, nb, s); break;
        }
    }
#endif
}

}  // namespace strata::q4lite::gpu
