// src/ling32/ling32_dev.cuh - device helpers shared by the Ling-3.2-Air & Qwen4 kernels:
// FWHT-128 warp butterfly, Q8_1 block store, WMMA row mapping, and CodecTraits-backed S_K helpers.
#pragma once
#include "ling32_kernels.hpp"
#include "strata/kernels/pm/arch_gfx1103.cuh"
#include "strata/kernels/pm/codec_traits.cuh"

#include <cuda_fp16.h>
#include <cstdint>
#include <atomic>

namespace strata::ling32::gpu {
namespace dev {

namespace pm = strata::kernels::pm;

constexpr float kNorm128 = 0.08838834764831845f;

// Programmatic dependent launch helpers (no-ops on HIP / below sm_90)
__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !defined(STRATA_USE_HIP)
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !defined(STRATA_USE_HIP)
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void prefetch_row_l2(const void* p, int bytes, int lane) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !defined(STRATA_USE_HIP)
    const char* c = static_cast<const char*>(p);
    for (int o = lane * 128; o < bytes; o += 4096) asm volatile("prefetch.global.L2 [%0];" ::"l"(c + o));
#else
    (void)p; (void)bytes; (void)lane;
#endif
}

// FWHT-128 warp butterfly: 1 warp = 128 elements (4 consecutive elements per lane).
__device__ __forceinline__ void fwht128_warp(float v[4], int lane) {
    const float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
    v[0] = a0 + a2;
    v[1] = a1 + a3;
    v[2] = a0 - a2;
    v[3] = a1 - a3;
#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const bool upper = (lane & mask) != 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float p = __shfl_xor_sync(0xFFFFFFFFu, v[i], mask);
            v[i] = upper ? (p - v[i]) : (v[i] + p);
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= kNorm128;
}

// Single-source S_K codec metadata & unpacker backed by pm::CodecTraits
__host__ __device__ constexpr int sk_sb_bytes(int code) { return pm::sb_bytes_rt(code); }

template <int CODE>
struct Sk {
    static constexpr int kBytes = pm::CodecTraits<CODE>::kSbBytes;
    static constexpr float kHalf = pm::CodecTraits<CODE>::kHalfOffset;
};

template <int CODE>
__device__ __forceinline__ void load_w8(const uint8_t* pl, int idx0, uint32_t w[2]) {
    pm::unpack8<CODE, false>(pl - 6, idx0 >> 3, nullptr, w[0], w[1]);
}

// Q8_1 of one 128-wide block held 4 values per lane: writes two 64-blocks dst2[0], dst2[1].
__device__ __forceinline__ void q8_store_warp(const float v[4], int lane, Q8Blk* dst2) {
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
    for (int off = 8; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    const float d = amax / 127.0f;
    const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
    int q[4], qsum = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        q[i] = max(-127, min(127, __float2int_rn(v[i] * inv)));
        qsum += q[i];
    }
#pragma unroll
    for (int off = 8; off >= 1; off >>= 1) qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, off);
    Q8Blk& dst = dst2[lane >> 4];
    const uint32_t packed = (static_cast<uint32_t>(q[0]) & 0xFFu) | ((static_cast<uint32_t>(q[1]) & 0xFFu) << 8) |
                            ((static_cast<uint32_t>(q[2]) & 0xFFu) << 16) | ((static_cast<uint32_t>(q[3]) & 0xFFu) << 24);
    *reinterpret_cast<uint32_t*>(dst.qs + (lane & 15) * 4) = packed;
    if ((lane & 15) == 0) {
        dst.d = d;
        dst.s = d * static_cast<float>(qsum);
    }
}

#if defined(STRATA_USE_HIP)
__device__ __forceinline__ int wmma_row_of(int i, int lane) {
#if defined(__GFX12__)
    return 8 * (lane >> 4) + i;
#else
    return 2 * i + (lane >> 4);
#endif
}
inline size_t volta_extra_smem() { return 0; }
#else
inline size_t volta_extra_smem() { return 0; }
#endif

}  // namespace dev
}  // namespace strata::ling32::gpu
