// engine/include/strata/kernels/pm/arch_gfx1103.cuh
// Hardware architectural specification and core gfx11 (RDNA 3 Radeon 780M) device primitives.
// Single source of truth replacing duplicate div255, bf16/fp16 conversion, WMMA, perm, and NT-load helpers.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace strata::kernels::pm {

struct Gfx1103Tag {};

template <typename ArchTag = Gfx1103Tag>
struct ArchSpec;

template <>
struct ArchSpec<Gfx1103Tag> {
    static constexpr int kCuCount = 12;
    static constexpr int kWgpCount = 6;
    static constexpr int kSimdPerCu = 2;
    static constexpr int kTotalSimds = kCuCount * kSimdPerCu;  // 24
    static constexpr int kWaveSize = 32;
    static constexpr int kMaxWavesPerSimd = 16;
    static constexpr int kMaxWavesPerCu = kMaxWavesPerSimd * kSimdPerCu;  // 32
    static constexpr int kMaxWavesGpu = kCuCount * kMaxWavesPerCu;        // 384

    static constexpr int kVgprPerSimd = 1536;
    static constexpr int kVgprGran = 16;
    static constexpr int kMaxVgprPerWave = 256;
    static constexpr int kVgprCliff = 64;   // LLVM RDNA3 scheduler serialization cliff above 64 VGPR for GEMV
    static constexpr int kLdsPerCu = 65536; // 64 KiB/CU (32 banks x 4B)
    static constexpr int kL0BytesPerCu = 32768;
    static constexpr int kL2Bytes = 2097152; // 2 MiB GL2

    // Measured ThinkPad P14s AMD Gen 5 (Radeon 780M gfx1103, DDR5-5600 UMA)
    static constexpr double kBwDevGbs = 80.0;        // DEVICE_LOCAL read
    static constexpr double kBwGttGbs = 76.4;        // GTT NonCoherent 2MiB-aligned
    static constexpr double kBwCopyGbs = 70.9;       // D2D copy
    static constexpr double kL2BwGbs = 420.0;        // GL2 effective bandwidth

    static constexpr double kWmmaFp16TflopsPeak = 16.09; // 2.70 GHz
    static constexpr double kWmmaFp16TflopsPpt = 13.86;  // 40W PPT (2.33 GHz)
    static constexpr double kWmmaI8TopsPeak = 15.58;     // 2.70 GHz
    static constexpr double kWmmaI8TopsPpt = 13.44;      // 40W PPT (2.33 GHz)
    static constexpr double kDot4TopsPeak = 6.92;        // 2.70 GHz v_dot4_i32_iu8
    static constexpr double kDot4TopsPpt = 5.97;         // 40W PPT
    static constexpr double kFp32TflopsPeak = 3.07;      // 2.70 GHz
    static constexpr double kFp32TflopsPpt = 2.65;       // 40W PPT

    static constexpr double kDispAqlUs = 4.0;
    static constexpr double kDispEagerUs = 10.0;

    static constexpr int waves_per_simd(int vgpr) {
        if (vgpr <= 0) return kMaxWavesPerSimd;
        const int rounded = ((vgpr + kVgprGran - 1) / kVgprGran) * kVgprGran;
        const int w = kVgprPerSimd / rounded;
        return w > kMaxWavesPerSimd ? kMaxWavesPerSimd : (w < 1 ? 1 : w);
    }

    static constexpr int ctas_per_cu(int vgpr, int lds_bytes, int threads) {
        const int w_cta = (threads + kWaveSize - 1) / kWaveSize;
        if (w_cta <= 0) return 0;
        const int by_reg = (waves_per_simd(vgpr) * kSimdPerCu) / w_cta;
        const int by_lds = lds_bytes > 0 ? (kLdsPerCu / lds_bytes) : kMaxWavesPerCu;
        const int by_slots = kMaxWavesPerCu / w_cta;
        int m = by_reg < by_lds ? by_reg : by_lds;
        m = m < by_slots ? m : by_slots;
        return m < 1 ? 1 : m;
    }

    static constexpr double wave_efficiency(int total_ctas, int vgpr, int lds_bytes, int threads) {
        if (total_ctas <= 0) return 1.0;
        const int g_wave = kCuCount * ctas_per_cu(vgpr, lds_bytes, threads);
        const int waves = (total_ctas + g_wave - 1) / g_wave;
        return static_cast<double>(total_ctas) / static_cast<double>(waves * g_wave);
    }
};

using Gfx1103 = ArchSpec<Gfx1103Tag>;

// Compile-time validated tile configuration descriptor
template <int BM_, int BN_, int BK_, int WM_, int WN_, int WPR_ = 1, int Stages_ = 2, int SplitK_ = 1>
struct TileConfig {
    static constexpr int kBM = BM_;
    static constexpr int kBN = BN_;
    static constexpr int kBK = BK_;
    static constexpr int kWM = WM_;
    static constexpr int kWN = WN_;
    static constexpr int kWPR = WPR_;
    static constexpr int kStages = Stages_;
    static constexpr int kSplitK = SplitK_;
    static constexpr int kWaves = WM_ * WN_;
    static constexpr int kThreads = kWaves * 32;
    static_assert(kThreads >= 32 && kThreads <= 1024, "TileConfig: invalid thread count");
    static_assert(kStages >= 1 && kStages <= 2, "TileConfig: stages must be 1 or 2");
};

// ---- Device math & RDNA3 primitives (HIP / CUDA portable) ----
#if defined(__CUDACC__) || defined(__HIPCC__)

constexpr uint32_t kFullMask = 0xFFFFFFFFu;
constexpr int kI8LdsStride = 80; // 64B + 16B pad: zero bank conflicts on gfx11 ds_read_b128

// Aligned(2) global/generic load helpers + RDNA3 non-temporal (SLC GL2-bypass) streaming loads (#8 A2)
using u16_a2_t = uint16_t __attribute__((aligned(2)));
using u32_a2_t = uint32_t __attribute__((aligned(2)));
using u64_a2_t = uint64_t __attribute__((aligned(2)));

#if defined(__GFX11__)
using g_u8_t  = const uint8_t  __attribute__((address_space(1)));
using g_u16_t = const uint16_t __attribute__((address_space(1), aligned(2)));
using g_u32_t = const uint32_t __attribute__((address_space(1), aligned(2)));
using g_u64_t = const uint64_t __attribute__((address_space(1), aligned(2)));

__device__ __forceinline__ g_u8_t* to_global_u8(const uint8_t* p) {
    return reinterpret_cast<g_u8_t*>(reinterpret_cast<uintptr_t>(p));
}
#endif

template <bool NT = false>
__device__ __forceinline__ uint8_t ld_u8(const uint8_t* p) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    if constexpr (NT) {
        return __builtin_nontemporal_load(to_global_u8(p));
    }
    return *to_global_u8(p);
#else
    return *p;
#endif
}

template <bool NT = false>
__device__ __forceinline__ uint16_t ld_u16_a2(const uint8_t* p) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    const g_u16_t* gp = reinterpret_cast<const g_u16_t*>(reinterpret_cast<uintptr_t>(p));
    if constexpr (NT) {
        return __builtin_nontemporal_load(gp);
    }
    return *gp;
#else
    return *reinterpret_cast<const u16_a2_t*>(p);
#endif
}

template <bool NT = false>
__device__ __forceinline__ uint32_t ld_u32_a2(const uint8_t* p) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    const g_u32_t* gp = reinterpret_cast<const g_u32_t*>(reinterpret_cast<uintptr_t>(p));
    if constexpr (NT) {
        return __builtin_nontemporal_load(gp);
    }
    return *gp;
#else
    return *reinterpret_cast<const u32_a2_t*>(p);
#endif
}

template <bool NT = false>
__device__ __forceinline__ uint64_t ld_u64_a2(const uint8_t* p) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    const g_u64_t* gp = reinterpret_cast<const g_u64_t*>(reinterpret_cast<uintptr_t>(p));
    if constexpr (NT) {
        return __builtin_nontemporal_load(gp);
    }
    return *gp;
#else
    return *reinterpret_cast<const u64_a2_t*>(p);
#endif
}

using f32x4_v = float __attribute__((ext_vector_type(4)));
using u32x4_v = uint32_t __attribute__((ext_vector_type(4)));
using u32x2_v = uint32_t __attribute__((ext_vector_type(2)));

template <bool NT = false, typename T>
__device__ __forceinline__ T ld_val(const T* p) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    if constexpr (NT) {
        return __builtin_nontemporal_load(p);
    }
#endif
    return *p;
}

template <bool NT = false>
__device__ __forceinline__ float4 ld_f4(const float4* p) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    if constexpr (NT) {
        const f32x4_v v = __builtin_nontemporal_load(reinterpret_cast<const f32x4_v*>(p));
        return make_float4(v[0], v[1], v[2], v[3]);
    }
#endif
    return *p;
}

template <bool NT = false>
__device__ __forceinline__ uint4 ld_u4(const uint4* p) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    if constexpr (NT) {
        const u32x4_v v = __builtin_nontemporal_load(reinterpret_cast<const u32x4_v*>(p));
        return make_uint4(v[0], v[1], v[2], v[3]);
    }
#endif
    return *p;
}

template <bool NT = false>
__device__ __forceinline__ uint2 ld_u2(const uint2* p) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    if constexpr (NT) {
        const u32x2_v v = __builtin_nontemporal_load(reinterpret_cast<const u32x2_v*>(p));
        return make_uint2(v[0], v[1]);
    }
#endif
    return *p;
}

// Correctly-rounded u / 255.0f for all u in [0, 255] without division (single source replacing 4 copies)
__device__ __forceinline__ float div255(uint32_t u) {
    const float uf = __uint_as_float(u | 0x4B000000u) - 8388608.0f;
    const float rcp = 1.0f / 255.0f;
    const float q = uf * rcp;
    const float r = fmaf(-q, 255.0f, uf);
    return fmaf(r, rcp, q);
}

__device__ __forceinline__ uint32_t swar_sub4(uint32_t x, uint32_t y) {
    return ((x | 0x80808080u) - (y & 0x7F7F7F7Fu)) ^ ((x ^ ~y) & 0x80808080u);
}

// Single-source BF16 conversions (replacing 5 copies across q4_moe/q4_hc/q4_router/qsa_select/vision)
__device__ __forceinline__ uint16_t f32_to_bf16_rn(float x) {
    const uint32_t u = __float_as_uint(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    const uint32_t rb = 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + rb) >> 16);
}

__device__ __forceinline__ float bf16_to_f32(uint16_t h) {
    return __uint_as_float(static_cast<uint32_t>(h) << 16);
}

__device__ __forceinline__ float2 bf16x2_to_f32x2(uint32_t u) {
    return make_float2(__uint_as_float(u << 16), __uint_as_float(u & 0xFFFF0000u));
}

__device__ __forceinline__ uint32_t f32x2_to_bf16x2_rn(float a, float b) {
    return static_cast<uint32_t>(f32_to_bf16_rn(a)) | (static_cast<uint32_t>(f32_to_bf16_rn(b)) << 16);
}

__device__ __forceinline__ int dp4a_i8(int a, int b, int c) {
#if defined(STRATA_USE_HIP) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610)
    return __dp4a(a, b, c);
#else
    const int8_t* p = reinterpret_cast<const int8_t*>(&a);
    const int8_t* q = reinterpret_cast<const int8_t*>(&b);
    return c + p[0] * q[0] + p[1] * q[1] + p[2] * q[2] + p[3] * q[3];
#endif
}

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(kFullMask, v, off);
    return v;
}

__device__ __forceinline__ float warp_max_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(kFullMask, v, off));
    return v;
}

__device__ __forceinline__ int warp_sum_i32(int v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(kFullMask, v, off);
    return v;
}

__device__ __forceinline__ int readfirstlane_i32(int v) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_readfirstlane(v);
#else
    return __shfl_sync(kFullMask, v, 0);
#endif
}

// WMMA types & wrappers (gfx11 / gfx12 Wave32)
#if defined(STRATA_USE_HIP)
#if defined(__GFX12__)
typedef int iu8frag_t __attribute__((ext_vector_type(2)));
typedef short bf16frag_t __attribute__((ext_vector_type(8)));
typedef _Float16 f16frag_t __attribute__((ext_vector_type(8)));
constexpr int kWmmaNV = 2;
#else
typedef int iu8frag_t __attribute__((ext_vector_type(4)));
typedef short bf16frag_t __attribute__((ext_vector_type(16)));
typedef _Float16 f16frag_t __attribute__((ext_vector_type(16)));
constexpr int kWmmaNV = 4;
#endif
typedef int iacc_t __attribute__((ext_vector_type(8)));
typedef float facc_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ iacc_t wmma_i32_i8(const iu8frag_t& a, const iu8frag_t& b, const iacc_t& c) {
#if defined(__GFX12__)
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
#elif defined(__GFX11__)
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
#else
    (void) a; (void) b;
    return c;
#endif
}

__device__ __forceinline__ facc_t wmma_f32_bf16(const bf16frag_t& a, const bf16frag_t& b, const facc_t& c) {
#if defined(__GFX12__)
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
#elif defined(__GFX11__)
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
#else
    (void) a; (void) b;
    return c;
#endif
}

__device__ __forceinline__ facc_t wmma_f32_f16(const f16frag_t& a, const f16frag_t& b, const facc_t& c) {
#if defined(__GFX12__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#elif defined(__GFX11__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    (void) a; (void) b;
    return c;
#endif
}

__device__ __forceinline__ iu8frag_t load_iu8_frag_lds(const int8_t* row_k0, int lane) {
    iu8frag_t f;
#if defined(__GFX12__)
    const uint2 v = *reinterpret_cast<const uint2*>(row_k0 + (lane >> 4) * 8);
    __builtin_memcpy(&f, &v, 8);
#else
    (void) lane;
    const uint4 v = *reinterpret_cast<const uint4*>(row_k0);
    __builtin_memcpy(&f, &v, 16);
#endif
    return f;
}

__device__ __forceinline__ iu8frag_t dir_frag_u4(const uint4* v, int j) {
    iu8frag_t f;
#if defined(__GFX12__)
    const uint4 w = v[j >> 1];
    const uint2 p = (j & 1) ? make_uint2(w.z, w.w) : make_uint2(w.x, w.y);
    __builtin_memcpy(&f, &p, 8);
#else
    __builtin_memcpy(&f, &v[j], 16);
#endif
    return f;
}
#endif  // STRATA_USE_HIP

#endif  // __CUDACC__ || __HIPCC__

}  // namespace strata::kernels::pm
