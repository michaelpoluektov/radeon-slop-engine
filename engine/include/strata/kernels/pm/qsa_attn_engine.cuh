// include/strata/kernels/pm/qsa_attn_engine.cuh - Unified Performance-Model-Driven QSA Attention,
// Verify-Union, Indexer-Sync, and KV-Append Engine for gfx11 (RDNA3 Wave32) & CUDA.
//
// Self-contained under namespace strata::kernels::pm so it composes cleanly with pm_core without
// coupling build order. Zero dynamic memory allocation; all dispatch decisions are constexpr POD.
//
// Key architectural guarantees (gfx1103 Radeon 780M: 12 CUs, 1024 VGPR/SIMD, 64 KiB LDS/CU):
//   - Unified GqaWmmaSplitKv<KV_MODE, BM_ROWS, SPLIT_KV> replaces 18 legacy attention kernels:
//       * k_q4_prefill_fa_wmma (8x, 232 VGPR, 52.2 KiB LDS -> 1 CTA/CU)
//       * k_q4_verify_union_wmma (2x, 230 VGPR, 52.2 KiB LDS -> 1 CTA/CU)
//       * k_q4_verify_union_split (6x, 207 VGPR, 41.7 KiB LDS)
//       * k_q4_prefill_attn_i8 (2x, 152 VGPR, 22.8 KiB LDS)
//   - Splits HD=256 across 4 dim-quarters (64 dims/wave) -> qr[4] (32 VGPR) + acc[4] (32 VGPR),
//     drops cross-barrier V prefetch -> <= 128 VGPR, 0 spills, 8 waves/SIMD (2x occupancy!).
//   - Unions disjoint-lifetime sk[32][256] and sv_t[16][16][32] with zero-bank-conflict XOR swizzles:
//       * BM_ROWS=16 (BQ=2, 128 thr, 0% WMMA M-pad at N=2): 24.5 KiB LDS (<= 32 KiB)
//       * BM_ROWS=32 (BQ=4, 256 thr): 31.8 KiB LDS (<= 32 KiB -> 2 CTAs/CU!)
//   - Supports ALL 4 KV formats (fp16, int8, q4_0, k8v4) across prefill AND verify-union (linear & tree).
//   - Unifies verify-union builders (2->1), FP16 KV appends (5->1), win_pos (2->1), and INT8 ix sync (4->1).
#pragma once

#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <climits>
#include <cstdint>
#include <cmath>

namespace strata::kernels::pm {

// ============================================================================
// 1. Hardware Architecture Spec & Analytical QSA Attention Dispatch Model
// ============================================================================
struct QsaArchSpec {
    static constexpr int kCUs = 12;
    static constexpr int kWaveSize = 32;
    static constexpr int kTargetCtasPerCu = 2;       // 24 CTAs saturate all 12 CUs at 2 CTAs/CU
    static constexpr int kMaxLdsBytes = 32768;       // <= 32 KiB LDS guarantees 2 CTAs/CU on 64 KiB CU
    static constexpr int kMaxVgpr = 128;             // <= 128 VGPR guarantees 8 waves/SIMD on gfx1103
    static constexpr int kG = 8;                     // GQA ratio (16 Q heads / 2 KV heads)
    static constexpr int kHD = 256;                  // head dimension
    static constexpr int kPageSize = 4;              // QSA indexer block / KV page size
    static constexpr int kVerifyMaxSplits = 16;      // max split-KV partitions for verify union
    static constexpr float kBwGttGBs = 76.4f;        // measured 2 MiB-aligned GTT BW
    static constexpr float kWmmaPptTflops = 13.86f;  // sustained FP16 WMMA at 40W PPT
    static constexpr float kFp32Tflops = 3.07f;      // sustained FP32 VALU
};

enum class QsaAttnKind : uint8_t {
    DecodeScalar = 0,
    VerifyUnionScalar = 1,
    GqaWmma16 = 2,   // BM_ROWS=16 (BQ=2, 128 thr, 24.5 KiB LDS, 0% M-pad at N=2)
    GqaWmma32 = 3,   // BM_ROWS=32 (BQ=4, 256 thr, 31.8 KiB LDS, 2 CTAs/CU)
};

struct QsaAttnPlan {
    QsaAttnKind kind = QsaAttnKind::DecodeScalar;
    int bm_rows = 8;
    int bq = 1;
    int splits = 1;
    bool fused_gate = false;
};

// Analytical performance-model selector:
//   - N == 1: scalar split-KV decode (KV-bandwidth bound, M=8 < 16 WMMA threshold).
//   - exact_mode (STRATA_EXACT=1): scalar FP32 verify union (MGRP=2, dynamic splits).
//   - Verify (N=2..16, linear & tree):
//       * N=2..3 -> GqaWmma16 (BQ=2, 0% WMMA padding at N=2, splits=12 -> 24..48 CTAs)
//       * N=4..16 -> GqaWmma32 (BQ=4, 31.8 KiB LDS, splits chosen so ceil(N/4)*nkv*splits >= 24)
//   - Prefill (N >= 17, pow2 & non-pow2):
//       * N=17..47 -> GqaWmma16 (BQ=2, S_kv=1, 18..48 CTAs saturating all 12 CUs, zero scratch)
//       * N>=48    -> GqaWmma32 (BQ=4, S_kv=1, >=24 CTAs, 2x KV reuse per CTA, zero scratch)
constexpr QsaAttnPlan select_qsa_attn_plan(int N, int nkv, int kv_fmt, bool exact_mode,
                                           bool allow_wmma, bool is_verify, int max_splits) {
    QsaAttnPlan plan{};
    const bool can_fuse_gate = (kv_fmt == 0 || kv_fmt == 1);  // fp16, int8 (q4/k8v4 need inverse FWHT first)
    const int cap_sp = (max_splits < 1) ? 1 : ((max_splits > QsaArchSpec::kVerifyMaxSplits) ? QsaArchSpec::kVerifyMaxSplits : max_splits);
    const int target_ctas = QsaArchSpec::kCUs * QsaArchSpec::kTargetCtasPerCu;  // 24 CTAs

    if (N <= 1) {
        plan.kind = QsaAttnKind::DecodeScalar;
        plan.bm_rows = QsaArchSpec::kG;
        plan.bq = 1;
        plan.splits = 1;
        plan.fused_gate = false;
        return plan;
    }

    if (is_verify) {
        if (exact_mode || !allow_wmma) {
            const int n_qt = (N + 1) / 2;
            int sp = (target_ctas + n_qt * nkv - 1) / (n_qt * nkv);
            if (sp < 4) sp = 4;
            if (sp > cap_sp) sp = cap_sp;
            plan.kind = QsaAttnKind::VerifyUnionScalar;
            plan.bm_rows = 16;
            plan.bq = 2;
            plan.splits = sp;
            plan.fused_gate = can_fuse_gate;
            return plan;
        }
        if (N <= 3) {
            const int n_qt = (N + 1) / 2;
            int sp = (target_ctas + n_qt * nkv - 1) / (n_qt * nkv);
            if (sp < 8) sp = 8;
            if (sp > cap_sp) sp = cap_sp;
            plan.kind = QsaAttnKind::GqaWmma16;
            plan.bm_rows = 16;
            plan.bq = 2;
            plan.splits = sp;
            plan.fused_gate = can_fuse_gate;
            return plan;
        }
        const int n_qt = (N + 3) / 4;
        int sp = (target_ctas + n_qt * nkv - 1) / (n_qt * nkv);
        if (sp < 4) sp = 4;
        if (sp > cap_sp) sp = cap_sp;
        plan.kind = QsaAttnKind::GqaWmma32;
        plan.bm_rows = 32;
        plan.bq = 4;
        plan.splits = sp;
        plan.fused_gate = can_fuse_gate;
        return plan;
    }

    // Prefill regime (N >= 2, S_kv = 1 zero-scratch fused epilogue)
    if (!allow_wmma || exact_mode) {
        plan.kind = QsaAttnKind::DecodeScalar;
        plan.bm_rows = QsaArchSpec::kG;
        plan.bq = 1;
        plan.splits = 1;
        plan.fused_gate = false;
        return plan;
    }
    const int ctas_bm32 = ((N + 3) / 4) * nkv;
    if (ctas_bm32 < target_ctas) {
        plan.kind = QsaAttnKind::GqaWmma16;
        plan.bm_rows = 16;
        plan.bq = 2;
        plan.splits = 1;
        plan.fused_gate = can_fuse_gate;
    } else {
        plan.kind = QsaAttnKind::GqaWmma32;
        plan.bm_rows = 32;
        plan.bq = 4;
        plan.splits = 1;
        plan.fused_gate = can_fuse_gate;
    }
    return plan;
}

// ============================================================================
// 2. Shared Device Primitives (HIP gfx11 WMMA + DPP + KV Decoders)
// ============================================================================
#if defined(__HIPCC__)
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
#define PM_QSA_WMMA11 1
#else
#define PM_QSA_WMMA11 0
#endif

typedef _Float16 pm_qsa_h16 __attribute__((ext_vector_type(16)));
typedef _Float16 pm_qsa_h2  __attribute__((ext_vector_type(2)));
typedef float    pm_qsa_f8  __attribute__((ext_vector_type(8)));

__device__ __forceinline__ pm_qsa_f8 pm_qsa_wmma(pm_qsa_h16 a, pm_qsa_h16 b, pm_qsa_f8 c) {
#if PM_QSA_WMMA11
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    (void) a; (void) b;
    __builtin_trap();
    return c;
#endif
}

__device__ __forceinline__ void pm_qsa_lds_barrier() {
#if PM_QSA_WMMA11
    __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
    __syncthreads();
#endif
}

template <int M>
__device__ __forceinline__ float pm_qsa_shfl_x(float v) {
    const int x = __float_as_int(v);
    if constexpr (M == 16) return __int_as_float(__builtin_amdgcn_permlanex16(x, x, 0x76543210, 0xfedcba98, false, false));
    else return __int_as_float(__builtin_amdgcn_mov_dpp(x, 0x160 | M, 0xF, 0xF, false));
}

__device__ __forceinline__ float pm_qsa_warp_max(float v) {
    v = fmaxf(v, pm_qsa_shfl_x<16>(v)); v = fmaxf(v, pm_qsa_shfl_x<8>(v)); v = fmaxf(v, pm_qsa_shfl_x<4>(v));
    v = fmaxf(v, pm_qsa_shfl_x<2>(v));  v = fmaxf(v, pm_qsa_shfl_x<1>(v));
    return v;
}

__device__ __forceinline__ float pm_qsa_warp_sum(float v) {
    v += pm_qsa_shfl_x<16>(v); v += pm_qsa_shfl_x<8>(v); v += pm_qsa_shfl_x<4>(v);
    v += pm_qsa_shfl_x<2>(v);  v += pm_qsa_shfl_x<1>(v);
    return v;
}

// Exact reduce-scatter of 8 heads (G = 8) with pairing order xor 16, 8, 4, 2, 1.
// After reduction, lane (2 * h) for h = 0..7 holds the exact dot product of head h.
__device__ __forceinline__ float pm_qsa_reduce8(const float (&part)[8], int lane) {
    float r8[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) r8[i] = part[i] + pm_qsa_shfl_x<16>(part[i]);
    const bool b8 = (lane & 8) != 0;
    float r4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) r4[i] = (b8 ? r8[i + 4] : r8[i]) + pm_qsa_shfl_x<8>(b8 ? r8[i] : r8[i + 4]);
    const bool b4 = (lane & 4) != 0;
    float r2[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) r2[i] = (b4 ? r4[i + 2] : r4[i]) + pm_qsa_shfl_x<4>(b4 ? r4[i] : r4[i + 2]);
    const bool b2 = (lane & 2) != 0;
    const float r1 = (b2 ? r2[1] : r2[0]) + pm_qsa_shfl_x<2>(b2 ? r2[0] : r2[1]);
    return r1 + pm_qsa_shfl_x<1>(r1);
}

__device__ __forceinline__ pm_qsa_h16 pm_qsa_ld_h16(const _Float16* p) {
    const uint4 a = *reinterpret_cast<const uint4*>(p);
    const uint4 b = *reinterpret_cast<const uint4*>(p + 8);
    const uint4 ab[2] = {a, b};
    return __builtin_bit_cast(pm_qsa_h16, ab);
}

__device__ __forceinline__ void pm_qsa_st_h16(_Float16* dst, pm_qsa_h16 v) {
    uint4 ab[2];
    __builtin_memcpy(ab, &v, 32);
    *reinterpret_cast<uint4*>(dst) = ab[0];
    *reinterpret_cast<uint4*>(dst + 8) = ab[1];
}

// Unified 16-element KV load + FP16 decode + direct LDS store (0=fp16, 1=int8, 2=q4_0, 3=k8v4).
// For is_i8, stages 2x8-half (K: two ds_write_b128) or 4x4-half (V: strided) directly to LDS so out2[8]
// never holds 8 VGPRs simultaneously alongside pk[4] -> saves 4-6 VGPRs with identical ISA!
template <int KV_MODE, bool IS_V>
__device__ __forceinline__ void pm_qsa_stage_kv16(_Float16* dst, const QsaAttnPools& p, long long row, int g_d) {
    constexpr bool is_fp16 = (KV_MODE == 0);
    constexpr bool is_i8 = (KV_MODE == 1) || (KV_MODE == 3 && !IS_V);
    constexpr int kStr = IS_V ? 40 : 1;
    if (row < 0) {
        if constexpr (!IS_V) {
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(dst) = z;
            *reinterpret_cast<uint4*>(dst + 8) = z;
        } else {
#pragma unroll
            for (int i = 0; i < 16; ++i) dst[i * kStr] = static_cast<_Float16>(0.0f);
        }
        return;
    }
    if constexpr (is_fp16) {
        const size_t elem = (static_cast<size_t>(row) << 8) | static_cast<size_t>(g_d << 4);
        const uint16_t* base = (IS_V ? p.v_pool : p.k_pool) + elem;
        const uint4* src = reinterpret_cast<const uint4*>(base);
        const uint4 a0 = __ldg(src);
        const uint4 a1 = __ldg(src + 1);
        if constexpr (!IS_V) {
            *reinterpret_cast<uint4*>(dst) = a0;
            *reinterpret_cast<uint4*>(dst + 8) = a1;
        } else {
            const uint4 ab[2] = {a0, a1};
            const pm_qsa_h16 vh = __builtin_bit_cast(pm_qsa_h16, ab);
#pragma unroll
            for (int i = 0; i < 16; ++i) dst[i * kStr] = vh[i];
        }
    } else if constexpr (is_i8) {
        const size_t q_off = (static_cast<size_t>(row) << 8) | static_cast<size_t>(g_d << 4);
        const size_t s_off = (static_cast<size_t>(row) << 2) | static_cast<size_t>(g_d >> 2);
        const int8_t* qbase = (IS_V ? p.v_q : p.k_q) + q_off;
        const uint16_t* sbase = (IS_V ? p.v_scale : p.k_scale) + s_off;
        const uint4 pk = __ldg(reinterpret_cast<const uint4*>(qbase));
        const _Float16 sc = __builtin_bit_cast(_Float16, __ldg(sbase));
        const pm_qsa_h2 sc2 = {sc, sc};
        const uint32_t w[4] = {pk.x, pk.y, pk.z, pk.w};
        if constexpr (!IS_V) {
#pragma unroll 1
            for (int h = 0; h < 2; ++h) {
                const uint32_t w0 = w[2 * h + 0];
                const uint32_t w1 = w[2 * h + 1];
                pm_qsa_h2 seg[4];
                seg[0] = pm_qsa_h2{static_cast<_Float16>(static_cast<int8_t>(w0      )),
                                   static_cast<_Float16>(static_cast<int8_t>(w0 >>  8))} * sc2;
                seg[1] = pm_qsa_h2{static_cast<_Float16>(static_cast<int8_t>(w0 >> 16)),
                                   static_cast<_Float16>(static_cast<int8_t>(w0 >> 24))} * sc2;
                seg[2] = pm_qsa_h2{static_cast<_Float16>(static_cast<int8_t>(w1      )),
                                   static_cast<_Float16>(static_cast<int8_t>(w1 >>  8))} * sc2;
                seg[3] = pm_qsa_h2{static_cast<_Float16>(static_cast<int8_t>(w1 >> 16)),
                                   static_cast<_Float16>(static_cast<int8_t>(w1 >> 24))} * sc2;
                uint4 st;
                __builtin_memcpy(&st, seg, 16);
                *reinterpret_cast<uint4*>(dst + h * 8) = st;
            }
        } else {
#pragma unroll 1
            for (int k = 0; k < 4; ++k) {
                const uint32_t wk = w[k];
                const pm_qsa_h2 a = pm_qsa_h2{static_cast<_Float16>(static_cast<int8_t>(wk      )),
                                              static_cast<_Float16>(static_cast<int8_t>(wk >>  8))} * sc2;
                const pm_qsa_h2 b = pm_qsa_h2{static_cast<_Float16>(static_cast<int8_t>(wk >> 16)),
                                              static_cast<_Float16>(static_cast<int8_t>(wk >> 24))} * sc2;
                dst[(4 * k + 0) * kStr] = a[0];
                dst[(4 * k + 1) * kStr] = a[1];
                dst[(4 * k + 2) * kStr] = b[0];
                dst[(4 * k + 3) * kStr] = b[1];
            }
        }
    } else {
        // q4_0 (KV_MODE == 2) or V of k8v4 (KV_MODE == 3 && IS_V): 8 x 18-byte blocks = 144 B/row
        const int blk = g_d >> 1;
        const int hi = g_d & 1;
        const uint8_t* bp = (IS_V ? p.v_q4 : p.k_q4) + row * 144 + blk * 18;
        const uint16_t sc_u = static_cast<uint16_t>(__ldg(bp)) | (static_cast<uint16_t>(__ldg(bp + 1)) << 8);
        const _Float16 sc = __builtin_bit_cast(_Float16, sc_u);
        const int sh = hi << 2;
        if constexpr (!IS_V) {
#pragma unroll 1
            for (int h = 0; h < 2; ++h) {
                _Float16 seg[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint8_t byte = __ldg(bp + 2 + h * 8 + j);
                    const int nib = static_cast<int>((byte >> sh) & 0x0Fu);
                    seg[j] = static_cast<_Float16>(nib - 8) * sc;
                }
                uint4 st;
                __builtin_memcpy(&st, seg, 16);
                *reinterpret_cast<uint4*>(dst + h * 8) = st;
            }
        } else {
#pragma unroll 4
            for (int i = 0; i < 16; ++i) {
                const uint8_t byte = __ldg(bp + 2 + i);
                const int nib = static_cast<int>((byte >> sh) & 0x0Fu);
                dst[i * kStr] = static_cast<_Float16>(nib - 8) * sc;
            }
        }
    }
}

// Scalar exact FP32 KV decoders (used by exact_mode scalar verify-union fallback)
template <int KV_MODE>
__device__ __forceinline__ void pm_qsa_load8_k_f32(const QsaAttnPools& p, long long row, int lane, float (&k8)[8]) {
    if constexpr (KV_MODE == 1 || KV_MODE == 3) {
        const float sc = __half2float(__ushort_as_half(__ldg(p.k_scale + row * 4 + (lane >> 3))));
        const uint2 pk = *reinterpret_cast<const uint2*>(p.k_q + row * 256 + lane * 8);
        k8[0] = static_cast<float>(static_cast<int8_t>(pk.x)) * sc;
        k8[1] = static_cast<float>(static_cast<int8_t>(pk.x >> 8)) * sc;
        k8[2] = static_cast<float>(static_cast<int8_t>(pk.x >> 16)) * sc;
        k8[3] = static_cast<float>(static_cast<int8_t>(pk.x >> 24)) * sc;
        k8[4] = static_cast<float>(static_cast<int8_t>(pk.y)) * sc;
        k8[5] = static_cast<float>(static_cast<int8_t>(pk.y >> 8)) * sc;
        k8[6] = static_cast<float>(static_cast<int8_t>(pk.y >> 16)) * sc;
        k8[7] = static_cast<float>(static_cast<int8_t>(pk.y >> 24)) * sc;
    } else if constexpr (KV_MODE == 2) {
        const int d0 = lane * 8;
        const int blk = d0 >> 5;
        const int in_blk = d0 & 31;
        const uint8_t* bp = p.k_q4 + row * 144 + blk * 18;
        const uint16_t sc_u = static_cast<uint16_t>(__ldg(bp)) | (static_cast<uint16_t>(__ldg(bp + 1)) << 8);
        const float sc = __half2float(__ushort_as_half(sc_u));
        const int hi = in_blk >> 4;
        const int off = in_blk & 15;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint8_t byte = __ldg(bp + 2 + off + i);
            const int nib = hi ? static_cast<int>(byte >> 4) : static_cast<int>(byte & 0x0Fu);
            k8[i] = static_cast<float>(nib - 8) * sc;
        }
    } else {
        const uint4 pk = __ldg(reinterpret_cast<const uint4*>(p.k_pool + row * 256 + lane * 8));
        uint16_t hs[8];
        __builtin_memcpy(hs, &pk, 16);
#pragma unroll
        for (int i = 0; i < 8; ++i) k8[i] = __half2float(__ushort_as_half(hs[i]));
    }
}

template <int KV_MODE>
__device__ __forceinline__ float pm_qsa_load1_v_f32(const QsaAttnPools& p, long long row, int d) {
    if constexpr (KV_MODE == 1) {
        const float sc = __half2float(__ushort_as_half(__ldg(p.v_scale + row * 4 + (d >> 6))));
        return static_cast<float>(__ldg(p.v_q + row * 256 + d)) * sc;
    } else if constexpr (KV_MODE == 2 || KV_MODE == 3) {
        const int blk = d >> 5;
        const int in_blk = d & 31;
        const uint8_t* bp = p.v_q4 + row * 144 + blk * 18;
        const uint16_t sc_u = static_cast<uint16_t>(__ldg(bp)) | (static_cast<uint16_t>(__ldg(bp + 1)) << 8);
        const float sc = __half2float(__ushort_as_half(sc_u));
        const uint8_t byte = __ldg(bp + 2 + (in_blk & 15));
        const int nib = (in_blk >= 16) ? static_cast<int>(byte >> 4) : static_cast<int>(byte & 0x0Fu);
        return static_cast<float>(nib - 8) * sc;
    } else {
        return __half2float(__ushort_as_half(__ldg(p.v_pool + row * 256 + d)));
    }
}

// ============================================================================
// 3. Unified GqaWmmaSplitKv<KV_MODE, BM_ROWS, SPLIT_KV>
//    - BM_ROWS = 16 -> NQG=1 (BQ=2, 4 waves = 128 thr, 24,968 B LDS <= 32 KiB)
//    - BM_ROWS = 32 -> NQG=2 (BQ=4, 8 waves = 256 thr, 32,520 B LDS <= 32 KiB -> 2 CTAs/CU!)
//    - 4 dim-quarters (dh=0..3, 64 dims/wave) -> qr[4] (32 VGPR) + acc[4] (32 VGPR) -> <= 128 VGPR, 0 spills!
//    - Unions {sk[32][264], part[NQG][3][16][32]} with sv_t[16][16][40]: linear padded zero-bank-conflict
//      strides (zero XOR address VGPRs!), softmax runs BEFORE V staging so s0/s1 die before V loads!
//    - SPLIT_KV = false: Prefill (both causal prefix & sparse union-merge via runtime SGPR `causal` flag)
//    - SPLIT_KV = true:  Verify-Union Split-KV (linear & tree, dynamic `n_splits`, writes part_acc/m/l)
// ============================================================================
template <int NQG>
struct alignas(16) QsaWmmaSmem {
    union alignas(16) {
        struct alignas(16) {
            alignas(16) _Float16 sk[32][264];        // 16,896 B (stride 264 -> 0 bank conflicts on ds_read_b128)
            alignas(16) float    part[NQG][3][16][32]; //  6,144 B (NQG=1) or 12,288 B (NQG=2)
        } qk;
        alignas(16) _Float16 sv_t[16][16][40];       // 20,480 B (stride 40 -> 0 bank conflicts on ds_read_b128)
    } u;
    alignas(16) _Float16 p[NQG][16][40];             //  1,280 B (NQG=1) or  2,560 B (NQG=2)
    float     alpha[NQG][16];                        //     64 B / 128 B
    float     m_run[NQG][16];                        //     64 B / 128 B (keeps m_row out of VGPRs -> -8 VGPRs!)
    float     lsum[NQG][16];                         //     64 B / 128 B (keeps l_row out of VGPRs -> -8 VGPRs!)
    int32_t   row[2][32];                            //    256 B
    uint32_t  qmask[2][32];                          //    256 B
    int       has_more[2];                           //      8 B
    // Sparse-merge cursor for warp 1 (only BQ<=4 lanes -> keeps 8 VGPRs out of ALL waves!)
    int32_t   ms_ptr[4];
    int32_t   ms_bid[4];
    uint32_t  ms_cmask[4];
    int32_t   ms_n_ids[4];
};
static_assert(sizeof(QsaWmmaSmem<1>) <= QsaArchSpec::kMaxLdsBytes, "QsaWmmaSmem<1> must fit in <= 32 KiB");
static_assert(sizeof(QsaWmmaSmem<2>) <= QsaArchSpec::kMaxLdsBytes, "QsaWmmaSmem<2> must fit in <= 32 KiB");

template <int KV_MODE, int BM_ROWS, bool SPLIT_KV>
__global__ void __launch_bounds__(BM_ROWS == 16 ? 128 : 256)
#if PM_QSA_WMMA11
__attribute__((amdgpu_waves_per_eu(8, 8)))
#endif
k_qsa_gqa_wmma_attn(const float* __restrict__ q,
                    QsaAttnPools p,
                    // Prefill (SPLIT_KV=false): ids/steps/causal/pos0/cap; Verify (SPLIT_KV=true): union_ids/union_mask/d_union_n/n_splits/page_size
                    const int32_t* __restrict__ ids_or_uids,
                    const void* __restrict__ steps_or_umask,
                    const int32_t* __restrict__ d_union_n,
                    const float* __restrict__ q_proj,
                    float* __restrict__ out_or_part_acc,
                    float* __restrict__ part_m,
                    float* __restrict__ part_l,
                    int N, int pos0, int n_kv_heads, int cap_or_ps,
                    int n_splits, bool causal) {
#if PM_QSA_WMMA11
    constexpr int G = 8;
    constexpr int HD = 256;
    constexpr int NQG = BM_ROWS / 16;          // 1 or 2
    constexpr int BQ = NQG * 2;                // 2 or 4 tokens/CTA
    constexpr int kThreads = NQG * 128;        // 128 or 256 threads
    constexpr bool kFuseGate = (!SPLIT_KV) && (KV_MODE == 0 || KV_MODE == 1);
    constexpr float kScaleLog2 = 1.4426950408889634f * 0.0625f;
    constexpr float kLn2 = 0.6931471805599453f;
    constexpr float kPScale = 1024.0f;
    constexpr float kPInvScale = 1.0f / 1024.0f;

    const int kvh = static_cast<int>(blockIdx.y);
    const int n_head = n_kv_heads * G;
    const int t = static_cast<int>(threadIdx.x);
    // Keep wave-uniform coordinates in SGPRs (0 VGPRs + scalar branches + LICM barrier on qg_active!)
    const int warp = __builtin_amdgcn_readfirstlane(t >> 5);
    const int qg = warp >> 2;                      // 0 .. NQG-1 (2 tokens = 16 rows)
    const int dh = warp & 3;                       // 0 .. 3     (64 dims = 4 x 16)
    const int dim0 = dh * 64;
    const int lane = t & 31;
    const int col = lane & 15;
    const int half = lane >> 4;

    const int q_tile_base = SPLIT_KV ? (static_cast<int>(blockIdx.z) * BQ) : (static_cast<int>(blockIdx.x) * BQ);
    const int nm = min(BQ, N - q_tile_base);
    if (nm <= 0) return;

    int sp = 0, ch_beg = 0, ch_end = 0, u_n = 0;
    if constexpr (SPLIT_KV) {
        sp = static_cast<int>(blockIdx.x);
        u_n = __ldg(d_union_n);
        const int n_chunks = (u_n + 31) >> 5;
        const int per_sp = (n_chunks + n_splits - 1) / n_splits;
        ch_beg = sp * per_sp;
        ch_end = min(n_chunks, ch_beg + per_sp);
        if (ch_beg >= ch_end) {
            if (t < G) {
                for (int mi = 0; mi < nm; ++mi) {
                    const size_t idx = (static_cast<size_t>(q_tile_base + mi) * n_splits + sp) * n_head + kvh * G + t;
                    part_m[idx] = -FLT_MAX;
                    part_l[idx] = 0.0f;
                }
            }
            return;
        }
    }

    __shared__ QsaWmmaSmem<NQG> S;

    // 1. Load Q [16 x 64] FP16 into registers (ONLY 32 VGPRs per wave!)
    const bool qg_active = (qg * 2 < nm);
    pm_qsa_h16 qr[4];
    if (qg_active) {
        const int qt = q_tile_base + qg * 2 + (col >> 3);
        const int h = col & 7;
        if (qt < N) {
            const float* qsrc = q + (static_cast<size_t>(qt) * n_head + static_cast<size_t>(kvh) * G + h) * HD + dim0;
#pragma unroll 1
            for (int kk = 0; kk < 4; ++kk) {
                const float4 a0 = *reinterpret_cast<const float4*>(qsrc + kk * 16 + 0);
                const float4 a1 = *reinterpret_cast<const float4*>(qsrc + kk * 16 + 4);
                const float4 a2 = *reinterpret_cast<const float4*>(qsrc + kk * 16 + 8);
                const float4 a3 = *reinterpret_cast<const float4*>(qsrc + kk * 16 + 12);
                pm_qsa_h16 tmp;
                tmp[0]  = static_cast<_Float16>(a0.x); tmp[1]  = static_cast<_Float16>(a0.y);
                tmp[2]  = static_cast<_Float16>(a0.z); tmp[3]  = static_cast<_Float16>(a0.w);
                tmp[4]  = static_cast<_Float16>(a1.x); tmp[5]  = static_cast<_Float16>(a1.y);
                tmp[6]  = static_cast<_Float16>(a1.z); tmp[7]  = static_cast<_Float16>(a1.w);
                tmp[8]  = static_cast<_Float16>(a2.x); tmp[9]  = static_cast<_Float16>(a2.y);
                tmp[10] = static_cast<_Float16>(a2.z); tmp[11] = static_cast<_Float16>(a2.w);
                tmp[12] = static_cast<_Float16>(a3.x); tmp[13] = static_cast<_Float16>(a3.y);
                tmp[14] = static_cast<_Float16>(a3.z); tmp[15] = static_cast<_Float16>(a3.w);
                if (kk == 0) qr[0] = tmp;
                else if (kk == 1) qr[1] = tmp;
                else if (kk == 2) qr[2] = tmp;
                else qr[3] = tmp;
            }
        } else {
            const pm_qsa_h16 z = {};
            qr[0] = z; qr[1] = z; qr[2] = z; qr[3] = z;
        }
    } else {
        const pm_qsa_h16 z = {};
        qr[0] = z; qr[1] = z; qr[2] = z; qr[3] = z;
    }

    // 2. Initialize O [16 x 64] FP32 accumulators (ONLY 32 VGPRs per wave!) & LDS softmax state
    pm_qsa_f8 acc[4];
    acc[0] = pm_qsa_f8{}; acc[1] = pm_qsa_f8{}; acc[2] = pm_qsa_f8{}; acc[3] = pm_qsa_f8{};
    if (t < NQG * 16) {
        S.m_run[t >> 4][t & 15] = -INFINITY;
        S.lsum[t >> 4][t & 15] = 0.0f;
    }

    // 3. Cell-metadata producer in warp 1 (qg == 0, dh == 1 -> overlaps with dh == 0 softmax!)
    const int max_pos_tile = pos0 + q_tile_base + nm - 1;
    if constexpr (!SPLIT_KV) {
        if (!causal && warp == 1 && lane < BQ) {
            if (lane < nm) {
                const int qt = q_tile_base + lane;
                const int32_t* steps = static_cast<const int32_t*>(steps_or_umask);
                const int n_ids = __ldg(steps + static_cast<size_t>(qt) * kStepCount + kStepWidth);
                const int n_full = n_ids >> 2;
                const int tail = n_ids & 3;
                const int ntot = n_full + (tail > 0 ? 1 : 0);
                S.ms_ptr[lane] = 0;
                S.ms_n_ids[lane] = n_ids;
                if (ntot > 0) {
                    S.ms_bid[lane] = __ldg(ids_or_uids + static_cast<size_t>(qt) * cap_or_ps) >> 2;
                    S.ms_cmask[lane] = (n_full > 0) ? 0xFu : ((1u << tail) - 1u);
                } else {
                    S.ms_bid[lane] = INT_MAX;
                    S.ms_cmask[lane] = 0u;
                }
            } else {
                S.ms_ptr[lane] = 0;
                S.ms_n_ids[lane] = 0;
                S.ms_bid[lane] = INT_MAX;
                S.ms_cmask[lane] = 0u;
            }
        }
    }

    auto produce_chunk = [&](int buf_idx, int arg) {
        if (warp != 1) return;
        if constexpr (SPLIT_KV) {
            const int ch = arg;
            const int c0 = ch * 32;
            int32_t rr = -1;
            uint32_t qm = 0u;
            if (ch < ch_end && c0 + lane < u_n) {
                const int cell = __ldg(ids_or_uids + c0 + lane);
                const uint32_t* umask = static_cast<const uint32_t*>(steps_or_umask);
                qm = (__ldg(umask + c0 + lane) >> q_tile_base) & ((1u << BQ) - 1u);
                if (qm != 0u) {
                    const int32_t pg = __ldg(p.page_table + cell / cap_or_ps);
                    if (pg >= 0) rr = (pg * n_kv_heads + kvh) * cap_or_ps + (cell % cap_or_ps);
                }
            }
            S.row[buf_idx][lane] = rr;
            S.qmask[buf_idx][lane] = qm;
        } else if (causal) {
            const int next_c0 = arg;
            const bool more = (next_c0 <= max_pos_tile);
            int32_t rr = -1;
            if (more && next_c0 + lane <= max_pos_tile) {
                const int cell = next_c0 + lane;
                const int32_t pg = __ldg(p.page_table + (cell >> 2));
                if (pg >= 0) rr = (pg * n_kv_heads + kvh) * 4 + (cell & 3);
            }
            S.row[buf_idx][lane] = rr;
            if (lane == 0) S.has_more[buf_idx] = more ? 1 : 0;
        } else {
            int32_t out_row = -1;
            uint32_t out_qm = 0u;
            int any_valid = 0;
            constexpr uint32_t kLaneMask = (1u << BQ) - 1u;
            int cur_bid = (lane < BQ) ? S.ms_bid[lane] : INT_MAX;
            uint32_t cur_cm = (lane < BQ) ? S.ms_cmask[lane] : 0u;
            int cur_ptr = (lane < BQ) ? S.ms_ptr[lane] : 0;
#pragma unroll 1
            for (int u = 0; u < 8; ++u) {
                int mb = cur_bid;
                if constexpr (BQ > 2) mb = min(mb, __shfl_xor(mb, 2));
                mb = min(mb, __shfl_xor(mb, 1));
                mb = __shfl(mb, 0);
                if (mb == INT_MAX) break;
                any_valid = 1;
                const bool hit = (lane < BQ) && (cur_bid == mb);
                const uint32_t cm = hit ? cur_cm : 0u;
                const uint32_t qm0 = static_cast<uint32_t>(__ballot((cm & 1u) != 0u)) & kLaneMask;
                const uint32_t qm1 = static_cast<uint32_t>(__ballot((cm & 2u) != 0u)) & kLaneMask;
                const uint32_t qm2 = static_cast<uint32_t>(__ballot((cm & 4u) != 0u)) & kLaneMask;
                const uint32_t qm3 = static_cast<uint32_t>(__ballot((cm & 8u) != 0u)) & kLaneMask;
                if ((lane >> 2) == u) {
                    const int sub = lane & 3;
                    const uint32_t mq = (sub == 0) ? qm0 : ((sub == 1) ? qm1 : ((sub == 2) ? qm2 : qm3));
                    out_qm = mq;
                    if (mq != 0u) {
                        const int32_t pg = __ldg(p.page_table + mb);
                        if (pg >= 0) out_row = (pg * n_kv_heads + kvh) * 4 + sub;
                    }
                }
                if (hit) {
                    ++cur_ptr;
                    const int n_ids = S.ms_n_ids[lane];
                    const int n_full = n_ids >> 2;
                    const int tail = n_ids & 3;
                    const int ntot = n_full + (tail > 0 ? 1 : 0);
                    if (cur_ptr < ntot) {
                        cur_bid = __ldg(ids_or_uids + static_cast<size_t>(q_tile_base + lane) * cap_or_ps + cur_ptr * 4) >> 2;
                        cur_cm = (cur_ptr < n_full) ? 0xFu : ((1u << tail) - 1u);
                    } else {
                        cur_bid = INT_MAX;
                        cur_cm = 0u;
                    }
                }
            }
            if (lane < BQ) {
                S.ms_ptr[lane] = cur_ptr;
                S.ms_bid[lane] = cur_bid;
                S.ms_cmask[lane] = cur_cm;
            }
            S.row[buf_idx][lane] = out_row;
            S.qmask[buf_idx][lane] = out_qm;
            if (lane == 0) S.has_more[buf_idx] = any_valid;
        }
    };

    produce_chunk(0, SPLIT_KV ? ch_beg : 0);
    pm_qsa_lds_barrier();

    constexpr int kPairsPerThr = (kThreads == 128) ? 2 : 1;

    // 4. Mainloop over 32-cell KV chunks
    for (int it = 0;; ++it) {
        if constexpr (SPLIT_KV) {
            if (ch_beg + it >= ch_end) break;
        } else {
            if (!S.has_more[it & 1]) break;
        }
        const int buf = it & 1;
        const int nbuf = buf ^ 1;
        const int c0 = it * 32;

        // 4a. Stage K[32][256] -> S.u.qk.sk (1 cell at a time -> minimal live VGPRs!)
        if (it > 0) pm_qsa_lds_barrier();   // ensure prev P@V finished reading S.u.sv_t
        {
            int g_d = t & 15;
            __asm__ volatile("" : "+v"(g_d)); // keep K global/LDS addresses local to 4a (stop LICM across 4b/4c/4e)
            const int g_c = t >> 4;
            constexpr int kCellsPerThr = kPairsPerThr * 2;
#pragma unroll 1
            for (int cc = 0; cc < kCellsPerThr; ++cc) {
                const int cell = g_c * kCellsPerThr + cc;
                pm_qsa_stage_kv16<KV_MODE, false>(&S.u.qk.sk[cell][g_d * 16], p, S.row[buf][cell], g_d);
            }
        }
        pm_qsa_lds_barrier();

        // 4b. S = Q @ K^T split into 2 passes (cells 0..15 -> s0, then cells 16..31 -> s1) so s0 and s1
        //     NEVER coexist in VGPRs (-8 aligned VGPRs -> 0 spills & <= 128 VGPR across ALL 4 KV formats!)
        {
            pm_qsa_f8 s1 = {};
            if (qg_active) {
                const _Float16* const sk0 = &S.u.qk.sk[col][dim0];
                constexpr int kSk16 = 16 * 264;
                const int c_a = (half << 4) + col;
                const int c_b = ((half ^ 1) << 4) + col;
                // Pass 1: cells 0..15 -> s0 -> store immediately into part (dh>0) or dead S.p (dh==0)
                {
                    pm_qsa_f8 s0 = {};
                    s0 = pm_qsa_wmma(qr[0], pm_qsa_ld_h16(sk0 +  0), s0);
                    __asm__ volatile("" : "+v"(s0));
                    s0 = pm_qsa_wmma(qr[1], pm_qsa_ld_h16(sk0 + 16), s0);
                    __asm__ volatile("" : "+v"(s0));
                    s0 = pm_qsa_wmma(qr[2], pm_qsa_ld_h16(sk0 + 32), s0);
                    __asm__ volatile("" : "+v"(s0));
                    s0 = pm_qsa_wmma(qr[3], pm_qsa_ld_h16(sk0 + 48), s0);
                    if (dh > 0) {
                        float* const pa = &S.u.qk.part[qg][dh - 1][half][c_a];
#pragma unroll
                        for (int i = 0; i < 8; ++i) pa[i * 64] = s0[i];
                    } else {
                        float* const ps0 = reinterpret_cast<float*>(S.p[qg]) + half * 16 + col;
#pragma unroll
                        for (int i = 0; i < 8; ++i) ps0[i * 32] = s0[i];
                    }
                }
                // Pass 2: cells 16..31 -> s1 (reuses s0's 8 VGPRs!)
                s1 = pm_qsa_wmma(qr[0], pm_qsa_ld_h16(sk0 + kSk16 +  0), s1);
                __asm__ volatile("" : "+v"(s1));
                s1 = pm_qsa_wmma(qr[1], pm_qsa_ld_h16(sk0 + kSk16 + 16), s1);
                __asm__ volatile("" : "+v"(s1));
                s1 = pm_qsa_wmma(qr[2], pm_qsa_ld_h16(sk0 + kSk16 + 32), s1);
                __asm__ volatile("" : "+v"(s1));
                s1 = pm_qsa_wmma(qr[3], pm_qsa_ld_h16(sk0 + kSk16 + 48), s1);
                if (dh > 0) {
                    float* const pb = &S.u.qk.part[qg][dh - 1][half][c_b];
#pragma unroll
                    for (int i = 0; i < 8; ++i) pb[i * 64] = s1[i];
                }
            }
            pm_qsa_lds_barrier();   // S.u.qk.part ready AND S.u.qk.sk dead!

            // 4c. Online softmax in dh == 0 (mutually exclusive with warp == 1 produce_chunk so VGPRs never interfere!)
            //     dh == 0 stages its s0 (from S.p) & s1 into dead S.u.qk.sk right after Barrier B -> s1 dies immediately!
            if (qg_active && dh == 0) {
                float (*s0_lds)[16][32] = reinterpret_cast<float (*)[16][32]>(S.u.qk.sk);
                {
                    const int c_a = (half << 4) + col;
                    const int c_b = ((half ^ 1) << 4) + col;
                    const float* const ps0 = reinterpret_cast<const float*>(S.p[qg]) + half * 16 + col;
                    float* const sa = &s0_lds[qg][half][c_a];
                    float* const sb = &s0_lds[qg][half][c_b];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        sa[i * 64] = ps0[i * 32];
                        sb[i * 64] = s1[i];
                    }
                }
                const bool r0_ok = S.row[buf][col] >= 0;
                const bool r1_ok = S.row[buf][16 + col] >= 0;
                const uint32_t qm0 = (!SPLIT_KV && causal) ? 0u : S.qmask[buf][col];
                const uint32_t qm1 = (!SPLIT_KV && causal) ? 0u : S.qmask[buf][16 + col];
                const int c_a = (half << 4) + col;
                const int c_b = ((half ^ 1) << 4) + col;
                // Share a single float* base across s0_lds & part[0..2] so all 4 ds_loads fold into
                // constant immediate offsets (-4 VGPRs & -2 VALU adds/iter in 4c softmax!).
                constexpr int kPartBaseF = static_cast<int>(offsetof(QsaWmmaSmem<NQG>, u.qk.part) / sizeof(float));
                constexpr int kPartStride = 16 * 32;
                const int part_delta = kPartBaseF + qg * (2 * kPartStride);
                const float* const f_a = reinterpret_cast<const float*>(&S) + qg * kPartStride + half * 32 + c_a;
                const float* const f_b = reinterpret_cast<const float*>(&S) + qg * kPartStride + half * 32 + c_b;
                _Float16* const sp_base = &S.p[qg][half][col];
#pragma unroll 1
                for (int i = 0; i < 8; ++i) {
                    const int r = 2 * i + half;
                    const int my_r = qg * 2 + (r >> 3);
                    const int off = i * 64;
                    const float sum0 = (f_a[off] + f_a[off + part_delta]) +
                                       (f_a[off + part_delta + kPartStride] + f_a[off + part_delta + 2 * kPartStride]);
                    const float sum1 = (f_b[off] + f_b[off + part_delta]) +
                                       (f_b[off + part_delta + kPartStride] + f_b[off + part_delta + 2 * kPartStride]);
                    bool ok0, ok1;
                    if (!SPLIT_KV && causal) {
                        const int my_pos = pos0 + q_tile_base + my_r;
                        const bool in_n = (q_tile_base + my_r) < N;
                        ok0 = in_n && r0_ok && (c0 + col <= my_pos);
                        ok1 = in_n && r1_ok && (c0 + 16 + col <= my_pos);
                    } else {
                        ok0 = r0_ok && (((qm0 >> my_r) & 1u) != 0u);
                        ok1 = r1_ok && (((qm1 >> my_r) & 1u) != 0u);
                    }
                    const float v0 = ok0 ? (sum0 * kScaleLog2) : -INFINITY;
                    const float v1 = ok1 ? (sum1 * kScaleLog2) : -INFINITY;
                    float mx = fmaxf(v0, v1);
                    mx = fmaxf(mx, __shfl_xor(mx, 8));
                    mx = fmaxf(mx, __shfl_xor(mx, 4));
                    mx = fmaxf(mx, __shfl_xor(mx, 2));
                    mx = fmaxf(mx, __shfl_xor(mx, 1));
                    const float m_old = S.m_run[qg][r];
                    const float m_new = fmaxf(m_old, mx);
                    const float alpha = (m_old == -INFINITY) ? 0.0f : exp2f(m_old - m_new);
                    const float e0 = (v0 == -INFINITY) ? 0.0f : exp2f(v0 - m_new);
                    const float e1 = (v1 == -INFINITY) ? 0.0f : exp2f(v1 - m_new);
                    float lc = e0 + e1;
                    lc += __shfl_xor(lc, 8);
                    lc += __shfl_xor(lc, 4);
                    lc += __shfl_xor(lc, 2);
                    lc += __shfl_xor(lc, 1);
                    if (col == 0) {
                        S.m_run[qg][r] = m_new;
                        S.lsum[qg][r] = fmaf(S.lsum[qg][r], alpha, lc);
                        S.alpha[qg][r] = alpha;
                    }
                    sp_base[i * 80     ] = static_cast<_Float16>(e0 * kPScale);
                    sp_base[i * 80 + 16] = static_cast<_Float16>(e1 * kPScale);
                }
            } else if (warp == 1) {
                // Overlap next-chunk metadata producer in warp 1 while dh==0 runs softmax (disjoint CFG!)
                if constexpr (SPLIT_KV) {
                    if (ch_beg + it + 1 < ch_end) produce_chunk(nbuf, ch_beg + it + 1);
                } else {
                    produce_chunk(nbuf, c0 + 32);
                }
            }
        }
        pm_qsa_lds_barrier();   // S.u.qk (sk + part) completely dead, S.p & S.alpha ready, s0/s1 VGPRs dead!

        // 4d. Stage transposed V into S.u.sv_t (1 cell at a time -> halves live VGPRs vs pair staging!)
        {
            int g_d = t & 15;
            __asm__ volatile("" : "+v"(g_d)); // keep V global/LDS addresses local to 4d (stop LICM across 4a/4b/4c/4e)
            const int g_c = t >> 4;
            constexpr int kCellsPerThr = kPairsPerThr * 2;
#pragma unroll 1
            for (int cc = 0; cc < kCellsPerThr; ++cc) {
                const int cell = g_c * kCellsPerThr + cc;
                pm_qsa_stage_kv16<KV_MODE, true>(&S.u.sv_t[g_d][0][cell], p, S.row[buf][cell], g_d);
            }
        }
        pm_qsa_lds_barrier();   // S.u.sv_t ready!

        // 4e. Rescale O by alpha & accumulate P @ V (8 WMMAs/wave, serialized!)
        if (qg_active) {
            const float* const al_base = &S.alpha[qg][half];
#pragma unroll 2
            for (int i = 0; i < 8; ++i) {
                const float al = al_base[i * 2];
                acc[0][i] *= al; acc[1][i] *= al;
                acc[2][i] *= al; acc[3][i] *= al;
            }
            const int db0 = dh * 4;
            const _Float16* const p_row = &S.p[qg][col][0];
            const _Float16* const sv0 = &S.u.sv_t[db0][col][0];
            constexpr int kSvBlk = 16 * 40;
#pragma unroll 1
            for (int ks = 0; ks < 2; ++ks) {
                const int k16 = ks * 16;
                const pm_qsa_h16 pa = pm_qsa_ld_h16(p_row + k16);
                acc[0] = pm_qsa_wmma(pa, pm_qsa_ld_h16(sv0 + 0 * kSvBlk + k16), acc[0]);
                __asm__ volatile("" : "+v"(acc[0]));
                acc[1] = pm_qsa_wmma(pa, pm_qsa_ld_h16(sv0 + 1 * kSvBlk + k16), acc[1]);
                __asm__ volatile("" : "+v"(acc[1]));
                acc[2] = pm_qsa_wmma(pa, pm_qsa_ld_h16(sv0 + 2 * kSvBlk + k16), acc[2]);
                __asm__ volatile("" : "+v"(acc[2]));
                acc[3] = pm_qsa_wmma(pa, pm_qsa_ld_h16(sv0 + 3 * kSvBlk + k16), acc[3]);
            }
        }
    }

    // 5. Epilogue (S.m_run & S.lsum already live in LDS -> zero extra copy or barrier needed!)
    if constexpr (SPLIT_KV) {
        if (qg_active) {
#pragma unroll 1
            for (int i = 0; i < 8; ++i) {
                const int r = 2 * i + half;
                const int qt = q_tile_base + qg * 2 + (r >> 3);
                if (qt >= N) continue;
                const int h = kvh * G + (r & 7);
                const size_t base = (static_cast<size_t>(qt) * n_splits + sp) * n_head + h;
                float a0, a1, a2, a3;
                if (i == 0) { a0 = acc[0][0]; a1 = acc[1][0]; a2 = acc[2][0]; a3 = acc[3][0]; }
                else if (i == 1) { a0 = acc[0][1]; a1 = acc[1][1]; a2 = acc[2][1]; a3 = acc[3][1]; }
                else if (i == 2) { a0 = acc[0][2]; a1 = acc[1][2]; a2 = acc[2][2]; a3 = acc[3][2]; }
                else if (i == 3) { a0 = acc[0][3]; a1 = acc[1][3]; a2 = acc[2][3]; a3 = acc[3][3]; }
                else if (i == 4) { a0 = acc[0][4]; a1 = acc[1][4]; a2 = acc[2][4]; a3 = acc[3][4]; }
                else if (i == 5) { a0 = acc[0][5]; a1 = acc[1][5]; a2 = acc[2][5]; a3 = acc[3][5]; }
                else if (i == 6) { a0 = acc[0][6]; a1 = acc[1][6]; a2 = acc[2][6]; a3 = acc[3][6]; }
                else { a0 = acc[0][7]; a1 = acc[1][7]; a2 = acc[2][7]; a3 = acc[3][7]; }
                float* dst = out_or_part_acc + base * HD + dim0 + col;
                dst[0]  = a0 * kPInvScale;
                dst[16] = a1 * kPInvScale;
                dst[32] = a2 * kPInvScale;
                dst[48] = a3 * kPInvScale;
                if (dh == 0 && col == 0) {
                    const float lv = S.lsum[qg][r];
                    part_m[base] = (lv > 0.0f) ? (S.m_run[qg][r] * kLn2) : -FLT_MAX;
                    part_l[base] = lv;
                }
            }
        }
    } else {
        if (qg_active) {
#pragma unroll 1
            for (int i = 0; i < 8; ++i) {
                const int r = 2 * i + half;
                const int qt = q_tile_base + qg * 2 + (r >> 3);
                if (qt >= N) continue;
                const float lv = S.lsum[qg][r];
                const float inv_l = (lv > 0.0f) ? (1.0f / (kPScale * lv)) : 0.0f;
                const int h = kvh * G + (r & 7);
                const size_t o_row = (static_cast<size_t>(qt) * n_head + h) * HD + dim0 + col;
                const size_t g_row = (static_cast<size_t>(qt) * n_head + h) * (2 * HD) + HD + dim0 + col;
                float vals[4];
                if (i == 0) { vals[0] = acc[0][0]; vals[1] = acc[1][0]; vals[2] = acc[2][0]; vals[3] = acc[3][0]; }
                else if (i == 1) { vals[0] = acc[0][1]; vals[1] = acc[1][1]; vals[2] = acc[2][1]; vals[3] = acc[3][1]; }
                else if (i == 2) { vals[0] = acc[0][2]; vals[1] = acc[1][2]; vals[2] = acc[2][2]; vals[3] = acc[3][2]; }
                else if (i == 3) { vals[0] = acc[0][3]; vals[1] = acc[1][3]; vals[2] = acc[2][3]; vals[3] = acc[3][3]; }
                else if (i == 4) { vals[0] = acc[0][4]; vals[1] = acc[1][4]; vals[2] = acc[2][4]; vals[3] = acc[3][4]; }
                else if (i == 5) { vals[0] = acc[0][5]; vals[1] = acc[1][5]; vals[2] = acc[2][5]; vals[3] = acc[3][5]; }
                else if (i == 6) { vals[0] = acc[0][6]; vals[1] = acc[1][6]; vals[2] = acc[2][6]; vals[3] = acc[3][6]; }
                else { vals[0] = acc[0][7]; vals[1] = acc[1][7]; vals[2] = acc[2][7]; vals[3] = acc[3][7]; }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float a = vals[j] * inv_l;
                    if constexpr (kFuseGate) {
                        const float raw = q_proj[g_row + j * 16];
                        out_or_part_acc[o_row + j * 16] = a * (1.0f / (1.0f + expf(-raw)));
                    } else {
                        out_or_part_acc[o_row + j * 16] = a;
                    }
                }
            }
        }
    }
#else
    (void) q; (void) p; (void) ids_or_uids; (void) steps_or_umask; (void) d_union_n;
    (void) q_proj; (void) out_or_part_acc; (void) part_m; (void) part_l;
    (void) N; (void) pos0; (void) n_kv_heads; (void) cap_or_ps; (void) n_splits; (void) causal;
    __builtin_trap();
#endif
}

// ============================================================================
// 4. Lean Exact-FP32 Scalar Verify-Union Fallback (MGRP=2, <=20 KiB LDS, <=112 VGPR)
//    Replaces 6 bloated k_q4_verify_union_split<0|1, 2|3|4> kernels (207 VGPR, 41.7 KiB LDS).
//    Supports all 4 KV formats + dynamic n_splits.
// ============================================================================
template <int KV_MODE>
__global__ void __launch_bounds__(256)
#if PM_QSA_WMMA11
__attribute__((amdgpu_waves_per_eu(8, 8)))
#endif
k_qsa_verify_union_scalar(const float* __restrict__ q, QsaAttnPools p,
                          const int32_t* __restrict__ union_ids, const uint32_t* __restrict__ union_mask,
                          const int32_t* __restrict__ d_union_n,
                          float* __restrict__ part_acc, float* __restrict__ part_m, float* __restrict__ part_l,
                          int n_kv_heads, int page_size, int n_q, int n_splits) {
    constexpr int G = 8;
    constexpr int HD = 256;
    constexpr int MGRP = 2;
    constexpr int CHUNK = 32;
    constexpr int WARPS = 8;
    constexpr float kScale = 0.0625f;

    const int sp = static_cast<int>(blockIdx.x);
    const int kvh = static_cast<int>(blockIdx.y);
    const int m0 = static_cast<int>(blockIdx.z) * MGRP;
    const int nm = min(MGRP, n_q - m0);
    if (nm <= 0) return;

    const int t = static_cast<int>(threadIdx.x);
    const int lane = t & 31;
    const int warp = t >> 5;
    const int n_head = n_kv_heads * G;

    const int u_n = __ldg(d_union_n);
    const int n_chunks = (u_n + CHUNK - 1) / CHUNK;
    const int per_sp = (n_chunks + n_splits - 1) / n_splits;
    const int ch_beg = sp * per_sp;
    const int ch_end = min(n_chunks, ch_beg + per_sp);

    if (ch_beg >= ch_end) {
        if (t < G) {
            for (int mi = 0; mi < nm; ++mi) {
                const size_t idx = (static_cast<size_t>(m0 + mi) * n_splits + sp) * n_head + kvh * G + t;
                part_m[idx] = -FLT_MAX;
                part_l[idx] = 0.0f;
            }
        }
        return;
    }

    __shared__ alignas(16) float sq[MGRP][G][HD];     // 16,384 B
    __shared__ float sp_s[MGRP][G][CHUNK];            //  2,048 B
    __shared__ alignas(16) float spt[MGRP][CHUNK][G]; //  2,048 B
    __shared__ float sm_run[MGRP][G];
    __shared__ float sl_run[MGRP][G];
    __shared__ float s_alpha[MGRP][G];
    __shared__ long long srow[CHUNK];
    __shared__ uint32_t smask[CHUNK];

    for (int mi = 0; mi < nm; ++mi) {
        const float* qm = q + (static_cast<size_t>(m0 + mi) * n_head + static_cast<size_t>(kvh) * G) * HD;
        for (int i = t; i < G * HD; i += 256) sq[mi][i >> 8][i & 255] = qm[i];
        if (t < G) {
            sm_run[mi][t] = -FLT_MAX;
            sl_run[mi][t] = 0.0f;
            s_alpha[mi][t] = 0.0f;
        }
    }
    __syncthreads();

    float acc[MGRP][G];
#pragma unroll
    for (int mi = 0; mi < MGRP; ++mi) {
#pragma unroll
        for (int h = 0; h < G; ++h) acc[mi][h] = 0.0f;
    }

    const int hd = lane >> 1;
    for (int ch = ch_beg; ch < ch_end; ++ch) {
        const int c0 = ch * CHUNK;
        const int n_here = min(CHUNK, u_n - c0);
        if (t < CHUNK) {
            long long r = -1;
            uint32_t qm = 0u;
            if (t < n_here) {
                const int cell = __ldg(union_ids + c0 + t);
                qm = __ldg(union_mask + c0 + t);
                const long long page = static_cast<long long>(__ldg(p.page_table + cell / page_size));
                if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
            }
            srow[t] = r;
            smask[t] = qm;
        }
        __syncthreads();

#pragma unroll
        for (int i = 0; i < CHUNK / WARPS; ++i) {
            const int c = warp + WARPS * i;
            if (c >= n_here || srow[c] < 0) {
                if (lane < G) {
                    for (int mi = 0; mi < nm; ++mi) sp_s[mi][lane][c] = -FLT_MAX;
                }
                continue;
            }
            float k8[8];
            pm_qsa_load8_k_f32<KV_MODE>(p, srow[c], lane, k8);
            const uint32_t qm = smask[c];
            for (int mi = 0; mi < nm; ++mi) {
                if (((qm >> (m0 + mi)) & 1u) == 0u) {
                    if (lane < G) sp_s[mi][lane][c] = -FLT_MAX;
                    continue;
                }
                float part[G];
#pragma unroll
                for (int h = 0; h < G; ++h) {
                    const float4 qa = *reinterpret_cast<const float4*>(&sq[mi][h][lane * 8]);
                    const float4 qb = *reinterpret_cast<const float4*>(&sq[mi][h][lane * 8 + 4]);
                    part[h] = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                              k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                }
                const float sj = pm_qsa_reduce8(part, lane);
                if (lane < 16 && (lane & 1) == 0) sp_s[mi][hd][c] = sj * kScale;
            }
        }
        __syncthreads();

        const int total_mh = nm * G;
        for (int mh = warp; mh < total_mh; mh += WARPS) {
            const int mi = mh / G;
            const int h = mh % G;
            const float a = sp_s[mi][h][lane];
            const float mc = pm_qsa_warp_max(a);
            const bool valid = (lane < n_here) && (srow[lane] >= 0) && (((smask[lane] >> (m0 + mi)) & 1u) != 0u) && (a > -FLT_MAX * 0.5f);
            const float ea = valid ? __expf(a - mc) : 0.0f;
            const float lc = pm_qsa_warp_sum(ea);
            const float m_old = sm_run[mi][h];
            const float m_new = fmaxf(m_old, mc);
            const float alpha = (m_old == -FLT_MAX) ? 0.0f : __expf(m_old - m_new);
            const float beta = (mc == -FLT_MAX || lc <= 0.0f) ? 0.0f : __expf(mc - m_new);
            spt[mi][lane][h] = ea * beta;
            if (lane == 0) {
                s_alpha[mi][h] = alpha;
                sm_run[mi][h] = m_new;
                sl_run[mi][h] = fmaf(sl_run[mi][h], alpha, lc * beta);
            }
        }
        __syncthreads();

        if (ch > ch_beg) {
#pragma unroll
            for (int mi = 0; mi < MGRP; ++mi) {
                if (mi >= nm) break;
#pragma unroll
                for (int h = 0; h < G; ++h) acc[mi][h] *= s_alpha[mi][h];
            }
        }
        auto fold_row = [&](int mi, int c, float v) {
            const float4 pa = *reinterpret_cast<const float4*>(&spt[mi][c][0]);
            const float4 pb = *reinterpret_cast<const float4*>(&spt[mi][c][4]);
            acc[mi][0] = fmaf(pa.x, v, acc[mi][0]); acc[mi][1] = fmaf(pa.y, v, acc[mi][1]);
            acc[mi][2] = fmaf(pa.z, v, acc[mi][2]); acc[mi][3] = fmaf(pa.w, v, acc[mi][3]);
            acc[mi][4] = fmaf(pb.x, v, acc[mi][4]); acc[mi][5] = fmaf(pb.y, v, acc[mi][5]);
            acc[mi][6] = fmaf(pb.z, v, acc[mi][6]); acc[mi][7] = fmaf(pb.w, v, acc[mi][7]);
        };
        for (int c = 0; c < n_here; ++c) {
            if (srow[c] < 0) continue;
            const float v = pm_qsa_load1_v_f32<KV_MODE>(p, srow[c], t);
#pragma unroll
            for (int mi = 0; mi < MGRP; ++mi) {
                if (mi >= nm) break;
                fold_row(mi, c, v);
            }
        }
        if (ch + 1 < ch_end) __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < MGRP; ++mi) {
        if (mi >= nm) break;
        const size_t base = (static_cast<size_t>(m0 + mi) * n_splits + sp) * n_head + static_cast<size_t>(kvh) * G;
#pragma unroll
        for (int h = 0; h < G; ++h) part_acc[(base + h) * HD + t] = acc[mi][h];
        if (t < G) {
            part_m[base + t] = (sl_run[mi][t] > 0.0f) ? sm_run[mi][t] : -FLT_MAX;
            part_l[base + t] = sl_run[mi][t];
        }
    }
}

// ============================================================================
// 5. Low-VGPR 3xFP16 WMMA QSA Block Scorer (<= 128 VGPR, 0 spills, 27 KiB LDS)
// ============================================================================
template <int = 0>
__global__ void __launch_bounds__(128)
#if PM_QSA_WMMA11
__attribute__((amdgpu_waves_per_eu(8, 8)))
#endif
k_qsa_block_scores_wmma_lowv(const float* __restrict__ ix_pooled, const float* __restrict__ qi,
                             const int32_t* __restrict__ steps, int nb, int max_blocks, int active_blocks,
                             float* __restrict__ scores) {
#if PM_QSA_WMMA11
    constexpr int D = 128;
    constexpr int H = 4;
    constexpr int KS = 72;
    constexpr float kLoScale = 1024.0f;
    constexpr float kLoInv = 1.0f / 1024.0f;
    __shared__ alignas(16) _Float16 sk_hi[32][KS];   // 4,608 B
    __shared__ alignas(16) _Float16 sk_lo[32][KS];   // 4,608 B
    __shared__ alignas(16) _Float16 sq_hi[64][KS];   // 9,216 B
    __shared__ alignas(16) _Float16 sq_lo[64][KS];   // 9,216 B  -> 27,648 B

    const int b_base = static_cast<int>(blockIdx.x) * 32;
    const int q_tile = static_cast<int>(blockIdx.y) * 16;
    const int t = static_cast<int>(threadIdx.x);
    const int warp = __builtin_amdgcn_readfirstlane(t >> 5);
    const int lane = t & 31;
    const int col = lane & 15;
    const int half = lane >> 4;
    const int q_base = q_tile + warp * 4;

    int max_nbid = 0;
#pragma unroll
    for (int dq = 0; dq < 16; ++dq) {
        const int qid = q_tile + dq;
        if (qid < nb) {
            const int nb_q = __ldg(steps + static_cast<size_t>(qid) * kStepCount + kStepNBid);
            if (nb_q > max_nbid) max_nbid = nb_q;
        }
    }
    if (b_base >= max_nbid) return;

    const int b_lim = min(active_blocks, max_nbid);
    pm_qsa_f8 acc_hi[2] = {{}, {}};
    pm_qsa_f8 acc_lo[2] = {{}, {}};

    auto split16_lowv = [&](const float* src, _Float16* d_hi, _Float16* d_lo) {
#pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            const float4 a = *reinterpret_cast<const float4*>(src + g * 4);
            const _Float16 h0 = static_cast<_Float16>(a.x), h1 = static_cast<_Float16>(a.y);
            const _Float16 h2 = static_cast<_Float16>(a.z), h3 = static_cast<_Float16>(a.w);
            d_hi[g * 4 + 0] = h0; d_hi[g * 4 + 1] = h1; d_hi[g * 4 + 2] = h2; d_hi[g * 4 + 3] = h3;
            d_lo[g * 4 + 0] = static_cast<_Float16>((a.x - static_cast<float>(h0)) * kLoScale);
            d_lo[g * 4 + 1] = static_cast<_Float16>((a.y - static_cast<float>(h1)) * kLoScale);
            d_lo[g * 4 + 2] = static_cast<_Float16>((a.z - static_cast<float>(h2)) * kLoScale);
            d_lo[g * 4 + 3] = static_cast<_Float16>((a.w - static_cast<float>(h3)) * kLoScale);
        }
    };

    const pm_qsa_h16 zero_h = {};
#pragma unroll 1
    for (int kc = 0; kc < 2; ++kc) {
        const int d_off = kc * 64;
        {
            const int rk = t >> 2;
            const int dk = (t & 3) * 16;
            const int b_glob = b_base + rk;
            if (b_glob < b_lim) {
                split16_lowv(ix_pooled + static_cast<size_t>(b_glob) * D + d_off + dk,
                             &sk_hi[rk][dk], &sk_lo[rk][dk]);
            } else {
                pm_qsa_st_h16(&sk_hi[rk][dk], zero_h);
                pm_qsa_st_h16(&sk_lo[rk][dk], zero_h);
            }
        }
#pragma unroll 1
        for (int p = 0; p < 2; ++p) {
            const int tid = t + p * 128;
            const int rq = tid >> 2;
            const int dq = (tid & 3) * 16;
            const int qi_id = q_tile + (rq >> 2);
            const int qh = rq & 3;
            if (qi_id < nb) {
                split16_lowv(qi + (static_cast<size_t>(qi_id) * H + qh) * D + d_off + dq,
                             &sq_hi[rq][dq], &sq_lo[rq][dq]);
            } else {
                pm_qsa_st_h16(&sq_hi[rq][dq], zero_h);
                pm_qsa_st_h16(&sq_lo[rq][dq], zero_h);
            }
        }
        pm_qsa_lds_barrier();

        const int qrow = warp * 16 + col;
#pragma unroll 1
        for (int kk = 0; kk < 4; ++kk) {
            const pm_qsa_h16 qa_hi = pm_qsa_ld_h16(&sq_hi[qrow][kk * 16]);
            const pm_qsa_h16 qa_lo = pm_qsa_ld_h16(&sq_lo[qrow][kk * 16]);
            {
                const pm_qsa_h16 kb_hi = pm_qsa_ld_h16(&sk_hi[col][kk * 16]);
                const pm_qsa_h16 kb_lo = pm_qsa_ld_h16(&sk_lo[col][kk * 16]);
                acc_hi[0] = pm_qsa_wmma(qa_hi, kb_hi, acc_hi[0]);
                acc_lo[0] = pm_qsa_wmma(qa_hi, kb_lo, acc_lo[0]);
                acc_lo[0] = pm_qsa_wmma(qa_lo, kb_hi, acc_lo[0]);
                __asm__ volatile("" : "+v"(acc_hi[0]), "+v"(acc_lo[0]));
            }
            {
                const pm_qsa_h16 kb_hi = pm_qsa_ld_h16(&sk_hi[16 + col][kk * 16]);
                const pm_qsa_h16 kb_lo = pm_qsa_ld_h16(&sk_lo[16 + col][kk * 16]);
                acc_hi[1] = pm_qsa_wmma(qa_hi, kb_hi, acc_hi[1]);
                acc_lo[1] = pm_qsa_wmma(qa_hi, kb_lo, acc_lo[1]);
                acc_lo[1] = pm_qsa_wmma(qa_lo, kb_hi, acc_lo[1]);
                __asm__ volatile("" : "+v"(acc_hi[1]), "+v"(acc_lo[1]));
            }
        }
        if (kc == 0) pm_qsa_lds_barrier();
    }

    int q_nbid[4];
#pragma unroll
    for (int ql = 0; ql < 4; ++ql) {
        const int qi_id = q_base + ql;
        q_nbid[ql] = (qi_id < nb) ? __ldg(steps + static_cast<size_t>(qi_id) * kStepCount + kStepNBid) : 0;
    }

#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int b = b_base + nt * 16 + col;
#pragma unroll
        for (int ql = 0; ql < 4; ++ql) {
            const float d0 = fmaf(acc_lo[nt][2 * ql], kLoInv, acc_hi[nt][2 * ql]);
            const float d1 = fmaf(acc_lo[nt][2 * ql + 1], kLoInv, acc_hi[nt][2 * ql + 1]);
            float s = fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f);
            s += __shfl_xor(s, 16);
            if (half == 0 && b < q_nbid[ql] && b < max_blocks) {
                scores[static_cast<size_t>(q_base + ql) * max_blocks + b] = s;
            }
        }
    }
#else
    (void) ix_pooled; (void) qi; (void) steps; (void) nb; (void) max_blocks; (void) active_blocks; (void) scores;
    __builtin_trap();
#endif
}
#endif  // __HIPCC__

// ============================================================================
// 6. Unified Verify-Union Builder (replaces BOTH linear & tree union builders!)
//    d_anc == nullptr -> linear causal/sparse union; d_anc != nullptr -> tree16 union.
// ============================================================================
template <int = 0>
__global__ void __launch_bounds__(256)
k_qsa_verify_union_build_unified(const int32_t* __restrict__ sel_ids, const int32_t* __restrict__ steps,
                                 const int32_t* __restrict__ pos0p, const int32_t* __restrict__ d_anc,
                                 int n, int cap, int32_t* __restrict__ union_ids, uint32_t* __restrict__ union_mask,
                                 int32_t* __restrict__ d_union_n) {
    constexpr int kFastMaxBlocks = 8192;
    __shared__ uint32_t s_bmask[kFastMaxBlocks];
    __shared__ uint32_t s_tail_cmask[32];
    __shared__ uint32_t s_desc_mask[16];
    __shared__ int s_wcnt[8];
    __shared__ int s_woff[8];
    __shared__ int s_total;

    const int t = static_cast<int>(threadIdx.x);
    const int warp = t >> 5;
    const int lane = t & 31;
    const bool is_tree = (d_anc != nullptr);
    const int p0 = pos0p ? __ldg(pos0p) : __ldg(steps + kStepPos);
    const uint32_t all_mask = (n >= 32) ? 0xffffffffu : ((1u << n) - 1u);

    // Check whether all n queries lie inside the contiguous causal prefix (n_kv <= width)
    bool all_causal = true;
    if (is_tree) {
        for (int m = 0; m < n; ++m) {
            const int nkv_m = __ldg(steps + static_cast<size_t>(m) * kStepCount + kStepNKv);
            const int w_m = __ldg(steps + static_cast<size_t>(m) * kStepCount + kStepWidth);
            if (nkv_m > w_m) { all_causal = false; break; }
        }
    } else {
        const int last_nkv = __ldg(steps + static_cast<size_t>(n - 1) * kStepCount + kStepNKv);
        const int last_w = __ldg(steps + static_cast<size_t>(n - 1) * kStepCount + kStepWidth);
        all_causal = (last_nkv <= last_w);
    }

    // Fast path 1: contiguous causal prefix
    if (all_causal) {
        if (is_tree) {
            if (t < 16) s_desc_mask[t] = 0u;
            __syncthreads();
            if (t < n) {
                const int dep = __ldg(steps + static_cast<size_t>(t) * kStepCount + kStepPos) - p0;
                const int32_t* anc_row = d_anc + t * 16;
                const uint32_t bit = 1u << t;
                for (int d = 0; d <= dep && d < 16; ++d) {
                    const int node = __ldg(anc_row + d);
                    if (node >= 0 && node < 16) atomicOr(&s_desc_mask[node], bit);
                }
            }
            __syncthreads();
        }
        const int total = p0 + n;
        for (int c = t; c < total; c += 256) {
            union_ids[c] = c;
            if (is_tree) {
                union_mask[c] = (c < p0) ? all_mask : s_desc_mask[c - p0];
            } else {
                union_mask[c] = (c <= p0) ? all_mask : (all_mask & ~((1u << (c - p0)) - 1u));
            }
        }
        if (t == 0) *d_union_n = total;
        return;
    }

    // Fast path 2: 256-thread parallel LDS bitmask compaction for pos0 <= 32K
    const int tail_blk0 = p0 >> 2;
    const int tail_cell0 = tail_blk0 << 2;
    const int tail_span = (p0 + n) - tail_cell0;
    if (tail_blk0 <= kFastMaxBlocks && tail_span <= 32) {
        for (int b = t; b < tail_blk0; b += 256) s_bmask[b] = 0u;
        if (t < 32) s_tail_cmask[t] = 0u;
        if (t == 0) s_total = 0;
        __syncthreads();

        for (int m = 0; m < n; ++m) {
            const int n_ids = __ldg(steps + static_cast<size_t>(m) * kStepCount + kStepWidth);
            const int n_full = n_ids >> 2;
            const int tail = n_ids & 3;
            const int32_t* ids_m = sel_ids + static_cast<size_t>(m) * cap;
            const uint32_t bit = 1u << m;
            for (int k = t; k < n_full; k += 256) {
                const int c0 = __ldg(ids_m + k * 4);
                const int bid = c0 >> 2;
                if (bid < tail_blk0) {
                    atomicOr(&s_bmask[bid], bit);
                } else {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int cell = __ldg(ids_m + k * 4 + j);
                        const int off = cell - tail_cell0;
                        if (off >= 0 && off < 32) atomicOr(&s_tail_cmask[off], bit);
                    }
                }
            }
            if (t < tail) {
                const int cell = __ldg(ids_m + n_full * 4 + t);
                const int off = cell - tail_cell0;
                if (off >= 0 && off < 32) atomicOr(&s_tail_cmask[off], bit);
            }
        }
        __syncthreads();

        for (int b0 = 0; b0 < tail_blk0; b0 += 256) {
            const int b = b0 + t;
            const uint32_t bm = (b < tail_blk0) ? s_bmask[b] : 0u;
            const uint64_t bal = __ballot(bm != 0u);
            const int r_in_w = __popcll(bal & ((1ULL << lane) - 1ULL));
            if (lane == 0) s_wcnt[warp] = __popcll(bal);
            __syncthreads();
            if (t == 0) {
                int acc = s_total;
#pragma unroll
                for (int w = 0; w < 8; ++w) { s_woff[w] = acc; acc += s_wcnt[w]; }
                s_total = acc;
            }
            __syncthreads();
            if (bm != 0u) {
                const int dst = (s_woff[warp] + r_in_w) * 4;
                union_ids[dst + 0] = b * 4 + 0; union_mask[dst + 0] = bm;
                union_ids[dst + 1] = b * 4 + 1; union_mask[dst + 1] = bm;
                union_ids[dst + 2] = b * 4 + 2; union_mask[dst + 2] = bm;
                union_ids[dst + 3] = b * 4 + 3; union_mask[dst + 3] = bm;
            }
            __syncthreads();
        }

        if (t == 0) {
            int u_cnt = s_total * 4;
            for (int off = 0; off < tail_span; ++off) {
                const uint32_t cm = s_tail_cmask[off];
                if (cm != 0u) {
                    union_ids[u_cnt] = tail_cell0 + off;
                    union_mask[u_cnt] = cm;
                    ++u_cnt;
                }
            }
            *d_union_n = u_cnt;
        }
        return;
    }

    // General fallback (>32K context): warp 0 merges n <= 16 sorted lists in ascending order.
    // Note: requires d_anc == nullptr (enforced by host guard at launch_verify_union_attn for max_ctx > 32768).
    if (d_anc != nullptr) { if (t == 0) *d_union_n = 0; return; }
    if (t >= 32) return;
    int m_ptr = 0, m_nfull = 0, m_ntot = 0;
    uint32_t m_tail_mask = 0u;
    const int32_t* m_ids = nullptr;
    int m_cur_bid = INT_MAX;
    uint32_t m_cur_cmask = 0u;
    if (lane < n) {
        const int n_ids = __ldg(steps + static_cast<size_t>(lane) * kStepCount + kStepWidth);
        m_nfull = n_ids >> 2;
        const int tail = n_ids & 3;
        m_ntot = m_nfull + (tail > 0 ? 1 : 0);
        m_tail_mask = (1u << tail) - 1u;
        m_ids = sel_ids + static_cast<size_t>(lane) * cap;
        if (m_ntot > 0) {
            m_cur_bid = __ldg(m_ids) >> 2;
            m_cur_cmask = (m_nfull > 0) ? 0xFu : m_tail_mask;
        }
    }

    int u_cnt = 0;
    for (;;) {
        int mb = m_cur_bid;
        mb = min(mb, __shfl_xor(mb, 8));
        mb = min(mb, __shfl_xor(mb, 4));
        mb = min(mb, __shfl_xor(mb, 2));
        mb = min(mb, __shfl_xor(mb, 1));
        mb = __shfl(mb, 0);
        if (mb == INT_MAX) break;
        const bool hit = (lane < n) && (m_cur_bid == mb);
        const uint32_t cm = hit ? m_cur_cmask : 0u;
        const uint32_t qm0 = static_cast<uint32_t>(__ballot((cm & 1u) != 0u)) & all_mask;
        const uint32_t qm1 = static_cast<uint32_t>(__ballot((cm & 2u) != 0u)) & all_mask;
        const uint32_t qm2 = static_cast<uint32_t>(__ballot((cm & 4u) != 0u)) & all_mask;
        const uint32_t qm3 = static_cast<uint32_t>(__ballot((cm & 8u) != 0u)) & all_mask;
        if (lane == 0) {
            if (qm0) { union_ids[u_cnt] = mb * 4 + 0; union_mask[u_cnt] = qm0; ++u_cnt; }
            if (qm1) { union_ids[u_cnt] = mb * 4 + 1; union_mask[u_cnt] = qm1; ++u_cnt; }
            if (qm2) { union_ids[u_cnt] = mb * 4 + 2; union_mask[u_cnt] = qm2; ++u_cnt; }
            if (qm3) { union_ids[u_cnt] = mb * 4 + 3; union_mask[u_cnt] = qm3; ++u_cnt; }
        }
        if (hit) {
            ++m_ptr;
            if (m_ptr < m_ntot) {
                m_cur_bid = __ldg(m_ids + m_ptr * 4) >> 2;
                m_cur_cmask = (m_ptr < m_nfull) ? 0xFu : m_tail_mask;
            } else {
                m_cur_bid = INT_MAX;
                m_cur_cmask = 0u;
            }
        }
    }
    if (lane == 0) *d_union_n = u_cnt;
}

// ============================================================================
// 7. Unified Verify-Union Split-KV Merge (dynamic n_splits, gated or ungated for k8v4/q4_0!)
// ============================================================================
template <bool GATE>
__global__ void __launch_bounds__(256)
k_qsa_verify_union_merge(const float* __restrict__ part_acc, const float* __restrict__ part_m,
                         const float* __restrict__ part_l, const float* __restrict__ q_proj,
                         float* __restrict__ out, int n_head, int n_splits) {
    constexpr int HD = 256;
    const int head = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x);

    float M = -FLT_MAX;
    for (int sp = 0; sp < n_splits; ++sp) {
        const size_t idx = (static_cast<size_t>(m) * n_splits + sp) * n_head + head;
        M = fmaxf(M, part_m[idx]);
    }
    float L = 0.0f;
    float acc = 0.0f;
    if (M > -FLT_MAX * 0.5f) {
        for (int sp = 0; sp < n_splits; ++sp) {
            const size_t idx = (static_cast<size_t>(m) * n_splits + sp) * n_head + head;
            const float mc = part_m[idx];
            const float lc = part_l[idx];
            if (lc > 0.0f && mc > -FLT_MAX * 0.5f) {
                const float w = __expf(mc - M);
                L = fmaf(lc, w, L);
                acc = fmaf(part_acc[idx * HD + d], w, acc);
            }
        }
    }
    const float a = L > 0.0f ? (acc / L) : 0.0f;
    const size_t o_idx = (static_cast<size_t>(m) * n_head + head) * HD + d;
    if constexpr (GATE) {
        const size_t g_idx = (static_cast<size_t>(m) * n_head + head) * (2 * HD) + HD + d;
        const float raw = q_proj[g_idx];
        out[o_idx] = a * (1.0f / (1.0f + expf(-raw)));
    } else {
        out[o_idx] = a;
    }
}

// ============================================================================
// 8. Unified FP16 KV Append (replaces 5 kernels in q4_attn.cu: batch/win/tree x contiguous/paged!)
// ============================================================================
template <int = 0>
__global__ void __launch_bounds__(256)
k_qsa_kv_append_fp16(uint16_t* __restrict__ kp, uint16_t* __restrict__ vp,
                     const int32_t* __restrict__ page_table,
                     const float* __restrict__ k, const float* __restrict__ v,
                     int n, int nkv, int hd, int page_size,
                     int pos0_imm, const int32_t* __restrict__ pos0p,
                     const int32_t* __restrict__ keep_dev,
                     const int32_t* __restrict__ steps) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t per_tok = static_cast<size_t>(nkv) * hd;
    const size_t total = static_cast<size_t>(n) * per_tok;
    if (i >= total) return;
    const int t = static_cast<int>(i / per_tok);
    if (keep_dev && t >= *keep_dev) return;
    const int r = static_cast<int>(i % per_tok);
    const int h = r / hd;
    const int dd = r % hd;
    const int cell = steps ? steps[static_cast<size_t>(t) * kStepCount + kStepPos]
                           : ((pos0p ? *pos0p : pos0_imm) + t);
    if (cell < 0) return;
    const int logical_page = cell / page_size;
    const int32_t phys_page = page_table ? page_table[logical_page] : logical_page;
    if (phys_page < 0) return;
    const size_t row = (static_cast<size_t>(phys_page) * nkv + h) * page_size + static_cast<size_t>(cell % page_size);
    kp[row * hd + dd] = f16_from_f32(k[i]);
    vp[row * hd + dd] = f16_from_f32(v[i]);
}

// ============================================================================
// 9. Unified Window Pos Kernel (replaces win_pos_kernel + win_pos_dev_kernel)
// ============================================================================
template <int = 0>
__global__ void __launch_bounds__(256)
k_qsa_win_pos_unified(int nh, int nkv, int ixh, int ixb, int ix_budget, int max_wide_rows,
                      int32_t* __restrict__ pos_q, int32_t* __restrict__ pos_k,
                      int32_t* __restrict__ pos_i, int32_t* __restrict__ steps,
                      int pos0_imm, const int32_t* __restrict__ pos0p, int add, int n) {
    const int pos0 = pos0p ? (*pos0p + add) : pos0_imm;
    const int i = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
    if (i < max_wide_rows) {
        pos_q[i] = pos0 + min(i / nh, n - 1);
        pos_k[i] = pos0 + min(i / nkv, n - 1);
        pos_i[i] = pos0 + min(i / ixh, n - 1);
    }
    if (i < n) {
        const int n_kv = pos0 + i + 1;
        int32_t* r = steps + static_cast<size_t>(i) * kStepCount;
        r[kStepPos] = pos0 + i;
        r[kStepNKv] = n_kv;
        r[kStepNBid] = n_kv / ixb;
        r[kStepWidth] = min(n_kv, ix_budget + n_kv % ixb);
    }
}

// ============================================================================
// 10. Unified INT8 Indexer Block Quant & Super-Block Envelope Device Helpers
//     Eliminates all 4 copies across q4_qsa_two_pass.cuh and q4_attn.cu!
// ============================================================================
__device__ __forceinline__ int8_t pm_ix_qclamp(float x) {
    int q = static_cast<int>(rintf(x));
    q = q < -127 ? -127 : (q > 127 ? 127 : q);
    return static_cast<int8_t>(q);
}

// 128-thread cooperative quantization of a single 128-dim block b (ix_pooled[b, 0..127] -> dst_k[0..127], dst_scale)
__device__ __forceinline__ void pm_ix_quant_block_128(const float* __restrict__ ix_pooled, int b, int d,
                                                      float (&s_am)[4],
                                                      int8_t* __restrict__ dst_k, float* __restrict__ dst_scale) {
    const float v = ix_pooled[static_cast<size_t>(b) * 128 + d];
    float am = fabsf(v);
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    if ((d & 31) == 0) s_am[d >> 5] = am;
    __syncthreads();
    am = fmaxf(fmaxf(s_am[0], s_am[1]), fmaxf(s_am[2], s_am[3]));
    const float inv = am > 0.0f ? 127.0f / am : 0.0f;
    dst_k[d] = pm_ix_qclamp(v * inv);
    if (d == 0) *dst_scale = am / 127.0f;
}

// 128-thread cooperative exact min/max bounding-box envelope update for super-block sb (16 blocks)
__device__ __forceinline__ void pm_ix_update_env_128(const float* __restrict__ ix_pooled, int sb, int n_valid, int d,
                                                     float (&s_am)[4],
                                                     int8_t* __restrict__ dst_kmax, int8_t* __restrict__ dst_kmin,
                                                     float* __restrict__ dst_scale) {
    const int b_lo = sb * 16;
    const int b_hi = min(b_lo + 16, n_valid);
    float lo = 1e30f, hi = -1e30f;
    for (int bi = b_lo; bi < b_hi; ++bi) {
        const float v = ix_pooled[static_cast<size_t>(bi) * 128 + d];
        lo = fminf(lo, v);
        hi = fmaxf(hi, v);
    }
    if (b_lo >= b_hi) { lo = 0.0f; hi = 0.0f; }
    float am = fmaxf(fabsf(lo), fabsf(hi));
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    if ((d & 31) == 0) s_am[d >> 5] = am;
    __syncthreads();
    am = fmaxf(fmaxf(s_am[0], s_am[1]), fmaxf(s_am[2], s_am[3]));
    const float sc = am > 0.0f ? am / 127.0f : 0.0f;
    const float inv = am > 0.0f ? 127.0f / am : 0.0f;
    int qhi = am > 0.0f ? static_cast<int>(ceilf(hi * inv)) : 0;
    int qlo = am > 0.0f ? static_cast<int>(floorf(lo * inv)) : 0;
    qhi = qhi < -127 ? -127 : (qhi > 127 ? 127 : qhi);
    qlo = qlo < -127 ? -127 : (qlo > 127 ? 127 : qlo);
    dst_kmax[d] = static_cast<int8_t>(qhi);
    dst_kmin[d] = static_cast<int8_t>(qlo);
    if (d == 0) *dst_scale = sc;
}

// Shared 256-thread single-pass VGPR radix selection helper (unifies Pass 1 & Pass 2 top-K in q4_qsa_two_pass.cuh!)
// Returns (thr, my_eq, wpos_base) for this thread's keys[0..cnt-1].
struct PmRadixSelResult {
    uint32_t thr;
    int my_eq;
    int wpos;
};

template <bool CHECK_BID>
__device__ __forceinline__ PmRadixSelResult pm_radix_select_256(const uint32_t (&keys)[32],
                                                                const int32_t* bids,
                                                                int cnt, int target_k, int t,
                                                                int (&hist)[256], int (&s_a)[256], int (&s_b)[256],
                                                                int& s_digit, int& s_above) {
    uint32_t prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[t] = 0;
        __syncthreads();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int i = 0; i < cnt; ++i) {
            if constexpr (CHECK_BID) { if (bids[i] < 0) continue; }
            const uint32_t k = keys[i];
            if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[(k >> shift) & 255], 1);
        }
        __syncthreads();
        if (t == 0) {
            int cum = above, d = 255;
            for (; d > 0; --d) {
                if (cum + hist[d] >= target_k) break;
                cum += hist[d];
            }
            s_digit = d;
            s_above = cum;
        }
        __syncthreads();
        prefix |= static_cast<uint32_t>(s_digit) << shift;
        above = s_above;
        __syncthreads();
    }
    const uint32_t thr = prefix;
    const int eq_budget = target_k - above;
    int gt = 0, eq = 0;
    for (int i = 0; i < cnt; ++i) {
        if constexpr (CHECK_BID) { if (bids[i] < 0) continue; }
        if (keys[i] > thr) ++gt;
        else if (keys[i] == thr) ++eq;
    }
    s_a[t] = gt;
    s_b[t] = eq;
    __syncthreads();
    if (t == 0) {
        int ag = 0, ae = 0;
        for (int i = 0; i < 256; ++i) {
            const int g = s_a[i], e = s_b[i];
            s_a[i] = ag; s_b[i] = ae;
            ag += g; ae += e;
        }
    }
    __syncthreads();
    const int my_eq = max(0, min(eq, eq_budget - s_b[t]));
    const int sel = gt + my_eq;
    __syncthreads();
    s_a[t] = sel;
    __syncthreads();
    if (t == 0) {
        int a = 0;
        for (int i = 0; i < 256; ++i) { const int c = s_a[i]; s_a[i] = a; a += c; }
    }
    __syncthreads();
    return PmRadixSelResult{thr, my_eq, s_a[t]};
}

}  // namespace strata::kernels::pm
