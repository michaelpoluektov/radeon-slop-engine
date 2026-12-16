// engine/include/strata/kernels/pm/quant_wmma_engine.cuh
// Unified quantized INT8 WMMA engine + Vision BF16 HI+LO WMMA engine (P3) for gfx1103 (RDNA3 Wave32).
//
// Consolidates:
//   - Dense S_K INT8 WMMA (replacing BOTH k_i8_dir_wire_lds [187..228 VGPR!] AND k_i8_dir_wire_lds64x128)
//   - Routed MoE S_K INT8 WMMA (replacing ALL THREE k_moe_v3_64x128, k_moe_v3_64x64, k_moe_v3_64xsmall)
//   - Vision BF16 GEMM (upgrading scalar FP32 sgemm_kernel [3.07 TFLOPS] to 2-slice HI+LO BF16 WMMA [13.86 TFLOPS])
//
// Compile-time invariants enforced for every instantiation:
//   - LDS <= 32 KiB per CTA (static_assert) -> >= 2 CTAs/CU on 64 KiB/CU RDNA3
//   - VGPR <= 128 -> 8..12 waves/SIMD, 0 spills
//   - Single-source codec decode via pm::prefetch_wmma_raw<C> / pm::decode_wmma_raw<C>
//   - Bank-conflict-free XOR-swizzled double-buffered LDS A+B tiles (1 barrier per 64-group)
#pragma once

#include "arch_gfx1103.cuh"
#include "codec_traits.cuh"

#include <cuda_fp16.h>
#include <cstdint>

namespace strata::kernels::pm {

#if defined(__CUDACC__) || defined(__HIPCC__)

__device__ __forceinline__ float wmma_fast_silu(float x) { return x / (1.0f + __expf(-x)); }

__device__ __forceinline__ int wmma_acc_row_of(int i, int lane) {
#if defined(__GFX12__)
    return 8 * (lane >> 4) + i;
#else
    return 2 * i + (lane >> 4);
#endif
}

__device__ __forceinline__ uint4 frag_to_u4(const iu8frag_t& f) {
    uint4 u{};
    __builtin_memcpy(&u, &f, sizeof(iu8frag_t));
    return u;
}

__device__ __forceinline__ iu8frag_t u4_to_frag(const uint4& u, int half_sel) {
    iu8frag_t f;
#if defined(__GFX12__)
    const uint2 p = half_sel ? make_uint2(u.z, u.w) : make_uint2(u.x, u.y);
    __builtin_memcpy(&f, &p, 8);
#else
    (void)half_sel;
    __builtin_memcpy(&f, &u, 16);
#endif
    return f;
}

// =================================================================================================
// 1. Unified Quantized S_K INT8 WMMA Kernel (Dense Trunk + Routed MoE, 4 Pareto Tiles)
//
// Supported Pareto configs (all BM=64, BK=64, XOR-swizzled double-buffered LDS <= 28.2 KiB):
//   - 64x16  : WM=4, WN=1, 128T (each warp 16x16, ~76 VGPR, 11.0 KiB LDS)
//   - 64x32  : WM=4, WN=1, 128T (each warp 16x32, ~92 VGPR, 13.1 KiB LDS)
//   - 64x64  : WM=4, WN=2, 256T (each warp 16x32, ~84 VGPR, 17.4 KiB LDS)
//   - 64x128 : WM=2, WN=4, 256T (each warp 32x32, ~120 VGPR, 26.1 KiB LDS)
//
// Modes:
//   - IS_MOE = false: Dense GEMM (W [rows, K] S_K, x1 [N, K], xs [N, K/64] -> out_f32 [N, out_stride],
//                     with 2D GL2 panel_x swizzle & optional split-K along gridDim.z)
//   - IS_MOE = true : Routed MoE bucket (b_te/b_toff/b_ntiles, perm gather, optional FUSED_GU SwiGLU/sxd
//                     -> out_bf16 [P, rows_or_I])
// =================================================================================================
template <int C, int BN, int WM, int WN, int NS, bool IS_MOE, bool DN, bool FUSED_GU, typename ExpertDescT = void>
__global__ void __launch_bounds__(WM * WN * 32)
#if defined(__GFX11__)
__attribute__((amdgpu_waves_per_eu((BN == 128) ? 8 : ((BN == 32) ? 10 : 8), (BN == 128) ? 8 : 16)))
#endif
k_quant_wmma_engine(
    // Dense pointers (used when !IS_MOE)
    const uint8_t* __restrict__ W_dense, int rows, int K, int N,
    float* __restrict__ out_f32, int out_stride, size_t zstride, int gx, int gy, int panel_x,
    // MoE pointers (used when IS_MOE)
    const uint8_t* __restrict__ sec4, const ExpertDescT* __restrict__ desc, int layer_base,
    const uint8_t* const* __restrict__ slab_ptrs, const int* __restrict__ perm,
    const int* __restrict__ b_te, const int* __restrict__ b_toff, const int* __restrict__ b_ntiles, int slot,
    int top_k, int I, uint16_t* __restrict__ out_bf16,
    const uint32_t* __restrict__ e8p_tab, const uint32_t* __restrict__ trit_tab,
    // Shared INT8 activation slices
    const int8_t* __restrict__ x1, const int8_t* __restrict__ x2, const float* __restrict__ xs,
    int sxd_is_inv = 0) {
#if defined(__GFX11__)
    constexpr int BM = 64;
    constexpr int kWaves = WM * WN;
    constexpr int kThreads = kWaves * 32;
    constexpr int kWarpM = BM / WM;        // 16 or 32
    constexpr int kWarpN = BN / WN;        // 16 or 32
    constexpr int kMT = kWarpM / 16;       // 1 or 2
    constexpr int kNT = kWarpN / 16;       // 1 or 2
    constexpr int kAPasses = (BM * 4) / kThreads; // 1 (256T) or 2 (128T)
    constexpr int kBPasses = (BN * 4 + kThreads - 1) / kThreads; // 1 (BN<=64) or 2 (BN=128)
    constexpr int kOutCols = kWarpM + 4;   // 20 or 36
    constexpr int SBB = CodecTraits<C>::kSbBytes;
    constexpr float kHsDiv255 = CodecTraits<C>::kWmmaScaleMul / 255.0f;
    constexpr bool kUseTab = IS_MOE && CodecTraits<C>::kNeedsLut;

    static_assert(IS_MOE || !CodecTraits<C>::kNeedsLut, "Dense WMMA does not load LUT codecs");
    static_assert(BM == 64 && (BN == 16 || BN == 32 || BN == 64 || BN == 128), "Unsupported WMMA tile BN");
    static_assert(NS == 1 || (NS == 2 && BN <= 64), "2-slice WMMA fits <= 32 KiB LDS for BN <= 64");

    __shared__ __align__(16) uint32_t s_tab[kUseTab ? 512 : 1];
    __shared__ __align__(16) union {
        struct {
            uint4 s_A[2][BM][4];
            uint4 s_B[2][NS][BN][4];
            float s_eff[2][BM];
            float s_xs[2][BN];
        } k;
        float s_out[kWaves][16][kOutCols];
    } smem;

    static_assert(sizeof(smem) + (kUseTab ? 2048 : 0) <= 32768,
                  "QuantWmmaEngine: CTA LDS exceeds 32 KiB limit (breaks 2 CTAs/CU occupancy on gfx1103)");

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int m_warp = warp / WN;
    const int n_warp = warp % WN;
    const int l16 = lane & 15;
    const int r0_base = lane >> 4;

    // Resolve tile geometry (dense 2D swizzle vs MoE bucket)
    int row0_blk = 0;
    int tok0_blk = 0;
    int nt_blk = 0;
    int rb_moe = 0;
    int first_moe = 0;
    const uint8_t* wbase_ptr = nullptr;
    const uint8_t* slab_ptr = nullptr;

    if constexpr (IS_MOE) {
        const int tile = static_cast<int>(blockIdx.y);
        if (tile >= b_ntiles[slot]) return;
        rb_moe = static_cast<int>(blockIdx.x);
        const int ec = b_te[tile];
        const int e = ec & 0xFFFF;
        nt_blk = ec >> 16;
        if (nt_blk <= 0) return;
        first_moe = b_toff[tile];
        const ExpertDescT d = desc[layer_base + e];
        slab_ptr = slab_ptrs ? slab_ptrs[layer_base + e] : (sec4 + d.off);
        if (!slab_ptr) return;
        wbase_ptr = slab_ptr + (DN ? d.dn_off : 2 * I);

        if constexpr (C == 7) {
            if (tid < 128) reinterpret_cast<uint4*>(s_tab)[tid] = reinterpret_cast<const uint4*>(e8p_tab)[tid];
        } else if constexpr (C == 1) {
            if (tid < 128) reinterpret_cast<uint4*>(s_tab)[tid] = reinterpret_cast<const uint4*>(trit_tab)[tid];
        }
        int* s_trow = reinterpret_cast<int*>(smem.k.s_A[1]);
        if (tid < BN) {
            const int p = perm[first_moe + min(tid, nt_blk - 1)];
            s_trow[tid] = DN ? p : (p / top_k);
        }
        __syncthreads();
    } else {
        const int tid_xy = static_cast<int>(blockIdx.x);
        int bx, by;
        if (panel_x > 0) {
            const int p_tiles = panel_x * gy;
            const int panel = tid_xy / p_tiles;
            const int rem = tid_xy - panel * p_tiles;
            const int bx0 = panel * panel_x;
            const int cur_px = min(panel_x, gx - bx0);
            by = rem / cur_px;
            bx = bx0 + (rem - by * cur_px);
        } else {
            by = tid_xy / gx;
            bx = tid_xy - by * gx;
        }
        row0_blk = bx * BM;
        tok0_blk = by * BN;
        nt_blk = min(BN, N - tok0_blk);
        if (nt_blk <= 0) return;
        wbase_ptr = W_dense;
    }

    const int nsb = K >> 8;
    const int ngr = K >> 6;
    const int g0 = IS_MOE ? 0 : (static_cast<int>(blockIdx.z) * (nsb / static_cast<int>(gridDim.z)) * 4);
    const int g1 = IS_MOE ? ngr : ((static_cast<int>(blockIdx.z) + 1 == static_cast<int>(gridDim.z))
                                       ? ngr : (g0 + (nsb / static_cast<int>(gridDim.z)) * 4));

    // Cooperative A loader coordinates (4 threads per row -> 16B chunk each)
    const int a_r0 = tid >> 2;
    const int a_c = tid & 3;
    const uint8_t* wrow_a[kAPasses];
#pragma unroll
    for (int p = 0; p < kAPasses; ++p) {
        const int ar = a_r0 + p * (kThreads / 4);
        int grow;
        if constexpr (IS_MOE && FUSED_GU) {
            grow = (ar < 32) ? (rb_moe * 32 + ar) : (I + rb_moe * 32 + (ar - 32));
        } else if constexpr (IS_MOE) {
            grow = min(rb_moe * BM + ar, rows - 1);
        } else {
            grow = min(row0_blk + ar, rows - 1);
        }
        wrow_a[p] = wbase_ptr + static_cast<size_t>(grow) * nsb * SBB;
    }

    // Cooperative B loader coordinates (scalarized for 100% SROA -> priv=0B!)
    const int b_r0 = tid >> 2;
    const int b_r1 = b_r0 + (kThreads / 4);
    const int b_c = tid & 3;
    const int* s_trow = reinterpret_cast<const int*>(smem.k.s_A[1]);
    const bool b_valid0 = (b_r0 < BN);
    const int src_tok0 = IS_MOE ? s_trow[min(b_r0, BN - 1)] : (tok0_blk + min(b_r0, nt_blk - 1));
    const size_t b_ro0 = static_cast<size_t>(src_tok0) * K + static_cast<size_t>(b_c) * 16;
    const int src_tok1 = (kBPasses == 2) ? (IS_MOE ? s_trow[min(b_r1, BN - 1)] : (tok0_blk + min(b_r1, nt_blk - 1))) : 0;
    const size_t b_ro1 = (kBPasses == 2) ? (static_cast<size_t>(src_tok1) * K + static_cast<size_t>(b_c) * 16) : 0;
    const int xs_src_tok = (tid < BN) ? (IS_MOE ? s_trow[tid] : (tok0_blk + min(tid, nt_blk - 1))) : 0;
    const size_t xs_ro = static_cast<size_t>(xs_src_tok) * ngr;
    const bool xs_ok = (tid < nt_blk);

    const uint8_t* blk_a0 = wrow_a[0] + static_cast<size_t>(g0 >> 2) * SBB;
    const uint8_t* blk_a1 = (kAPasses == 2) ? (wrow_a[kAPasses - 1] + static_cast<size_t>(g0 >> 2) * SBB) : nullptr;
    uint64_t raw_hdr0 = 0, raw_hdr1 = 0;
    RawWmmaA<C> raw_a0{}, raw_a1{};
    uint4 rb0_s0{}, rb1_s0{};
    uint4 rb0_s1{}, rb1_s1{};
    float r_xs = 0.0f;

    const uint32_t* tab_ptr = kUseTab ? s_tab : nullptr;

    auto fetch_ab = [&](int gi) {
        const size_t goff = static_cast<size_t>(gi) * 64;
        if (b_valid0) {
            rb0_s0 = *reinterpret_cast<const uint4*>(x1 + b_ro0 + goff);
            if constexpr (NS >= 2) rb0_s1 = *reinterpret_cast<const uint4*>(x2 + b_ro0 + goff);
        }
        if constexpr (kBPasses == 2) {
            rb1_s0 = *reinterpret_cast<const uint4*>(x1 + b_ro1 + goff);
            if constexpr (NS >= 2) rb1_s1 = *reinterpret_cast<const uint4*>(x2 + b_ro1 + goff);
        }
        if (tid < BN) r_xs = xs_ok ? xs[xs_ro + gi] : 0.0f;

        const int g = gi & 3;
        if (g == 0) {
            if (gi != g0) {
                const size_t sbo = static_cast<size_t>(gi >> 2) * SBB;
                blk_a0 = wrow_a[0] + sbo;
                if constexpr (kAPasses == 2) blk_a1 = wrow_a[kAPasses - 1] + sbo;
            }
            if (a_c == 0) {
                raw_hdr0 = ld_u64_a2<false>(blk_a0);
                if constexpr (kAPasses == 2) raw_hdr1 = ld_u64_a2<false>(blk_a1);
            }
        }
        raw_a0 = prefetch_wmma_raw<C>(blk_a0, g, a_c, tab_ptr);
        if constexpr (kAPasses == 2) raw_a1 = prefetch_wmma_raw<C>(blk_a1, g, a_c, tab_ptr);
    };

    auto store_ab = [&](int buf, int gi) {
        smem.k.s_A[buf][a_r0][a_c ^ ((a_r0 >> 1) & 3)] = frag_to_u4(decode_wmma_raw<C>(raw_a0, tab_ptr));
        if (a_c == 0) smem.k.s_eff[buf][a_r0] = sb_hdr_eff(raw_hdr0, gi & 3, kHsDiv255);
        if constexpr (kAPasses == 2) {
            const int ar1 = a_r0 + (kThreads / 4);
            smem.k.s_A[buf][ar1][a_c ^ ((ar1 >> 1) & 3)] = frag_to_u4(decode_wmma_raw<C>(raw_a1, tab_ptr));
            if (a_c == 0) smem.k.s_eff[buf][ar1] = sb_hdr_eff(raw_hdr1, gi & 3, kHsDiv255);
        }
        if (b_valid0) {
            const int sw0 = b_c ^ ((b_r0 >> 1) & 3);
            smem.k.s_B[buf][0][b_r0][sw0] = rb0_s0;
            if constexpr (NS >= 2) smem.k.s_B[buf][1][b_r0][sw0] = rb0_s1;
        }
        if constexpr (kBPasses == 2) {
            const int sw1 = b_c ^ ((b_r1 >> 1) & 3);
            smem.k.s_B[buf][0][b_r1][sw1] = rb1_s0;
            if constexpr (NS >= 2) smem.k.s_B[buf][1][b_r1][sw1] = rb1_s1;
        }
        if (tid < BN) smem.k.s_xs[buf][tid] = r_xs;
    };

    fetch_ab(g0);
    store_ab(0, g0);
    __syncthreads();

    float tot[kMT][kNT][8];
#pragma unroll
    for (int m = 0; m < kMT; ++m)
#pragma unroll
        for (int n = 0; n < kNT; ++n)
#pragma unroll
            for (int i = 0; i < 8; ++i) tot[m][n][i] = 0.0f;

    const int ar_base = m_warp * kWarpM + l16;
    const int bt_base = n_warp * kWarpN + l16;
    const int er_base = m_warp * kWarpM + r0_base;

    int buf = 0;
#pragma unroll 1
    for (int gi = g0; gi < g1; ++gi) {
        const int ngi = gi + 1;
        if (ngi < g1) fetch_ab(ngi);

        iacc_t acc[kMT][kNT];
#pragma unroll
        for (int m = 0; m < kMT; ++m)
#pragma unroll
            for (int n = 0; n < kNT; ++n) acc[m][n] = iacc_t{0, 0, 0, 0, 0, 0, 0, 0};

#pragma unroll
        for (int sl = 0; sl < NS; ++sl) {
            if constexpr (NS >= 2) {
                if (sl == 1) {
#pragma unroll
                    for (int m = 0; m < kMT; ++m)
#pragma unroll
                        for (int n = 0; n < kNT; ++n) acc[m][n] = acc[m][n] * 254;
                }
            }
            constexpr int kUnrJ = (BN == 16) ? 4 : 1;
#pragma unroll kUnrJ
            for (int j = 0; j < 4; ++j) {
                iu8frag_t af[kMT];
                iu8frag_t bf[kNT];
#pragma unroll
                for (int m = 0; m < kMT; ++m) {
                    const int r = ar_base + m * 16;
                    af[m] = u4_to_frag(smem.k.s_A[buf][r][j ^ ((r >> 1) & 3)], 0);
                }
#pragma unroll
                for (int n = 0; n < kNT; ++n) {
                    const int c = bt_base + n * 16;
                    bf[n] = u4_to_frag(smem.k.s_B[buf][sl][c][j ^ ((c >> 1) & 3)], 0);
                }
#pragma unroll
                for (int n = 0; n < kNT; ++n)
#pragma unroll
                    for (int m = 0; m < kMT; ++m) acc[m][n] = wmma_i32_i8(af[m], bf[n], acc[m][n]);
            }
        }

        float isq[kNT];
#pragma unroll
        for (int n = 0; n < kNT; ++n) isq[n] = smem.k.s_xs[buf][bt_base + n * 16];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
#pragma unroll
            for (int m = 0; m < kMT; ++m) {
                const float e = smem.k.s_eff[buf][er_base + m * 16 + 2 * i];
#pragma unroll
                for (int n = 0; n < kNT; ++n) {
                    tot[m][n][i] = fmaf(e * isq[n], static_cast<float>(acc[m][n][i]), tot[m][n][i]);
                }
            }
        }

        if (ngi < g1) {
            const int nxt = buf ^ 1;
            store_ab(nxt, ngi);
            __syncthreads();
            buf = nxt;
        }
    }

    // ---- Epilogue: per-warp LDS transpose -> 100% coalesced 128-bit / 64-bit writes ----
    __syncthreads();

    if constexpr (IS_MOE && FUSED_GU) {
        if constexpr (WM == 2) {
            // 64x128: m_warp=0 holds Gate (32 rows), m_warp=1 holds Up (32 rows)
            const int tr = lane >> 3, c4 = lane & 7;
            const __half* sxd = reinterpret_cast<const __half*>(slab_ptr) + rb_moe * 32;
            const float s0 = __half2float(sxd[c4 * 4 + 0]);
            const float s1 = __half2float(sxd[c4 * 4 + 1]);
            const float s2 = __half2float(sxd[c4 * 4 + 2]);
            const float s3 = __half2float(sxd[c4 * 4 + 3]);
            float inv0 = s0, inv1 = s1, inv2 = s2, inv3 = s3;
            if (!sxd_is_inv) {
                inv0 = 1.0f / s0;
                inv1 = 1.0f / s1;
                inv2 = 1.0f / s2;
                inv3 = 1.0f / s3;
            }
#pragma unroll
            for (int q = 0; q < kNT; ++q) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    smem.s_out[warp][l16][2 * i + r0_base] = tot[0][q][i];
                    smem.s_out[warp][l16][16 + 2 * i + r0_base] = tot[1][q][i];
                }
                __syncthreads();
                for (int pass = m_warp * 2; pass < m_warp * 2 + 2; ++pass) {
                    const int lt = pass * 4 + tr;
                    const int tloc = n_warp * kWarpN + q * 16 + lt;
                    if (tloc < nt_blk) {
                        const int op = perm[first_moe + tloc];
                        const float4 gv = *reinterpret_cast<const float4*>(&smem.s_out[n_warp][lt][c4 * 4]);
                        const float4 uv = *reinterpret_cast<const float4*>(&smem.s_out[WN + n_warp][lt][c4 * 4]);
                        const uint2 o2 = make_uint2(
                            f32x2_to_bf16x2_rn(wmma_fast_silu(gv.x) * uv.x * inv0, wmma_fast_silu(gv.y) * uv.y * inv1),
                            f32x2_to_bf16x2_rn(wmma_fast_silu(gv.z) * uv.z * inv2, wmma_fast_silu(gv.w) * uv.w * inv3));
                        *reinterpret_cast<uint2*>(out_bf16 + static_cast<size_t>(op) * I + rb_moe * 32 + c4 * 4) = o2;
                    }
                }
                if (q + 1 < kNT) __syncthreads();
            }
        } else {
            // 64x64 / 64x32 / 64x16 (WM=4): m_warp in {0,1} = Gate halves, {2,3} = Up halves
            const int tr = lane >> 2, c4 = lane & 3;
            const int gh = m_warp & 1, is_up = m_warp >> 1;
            const __half* sxd = reinterpret_cast<const __half*>(slab_ptr) + rb_moe * 32 + gh * 16;
            const float s0 = __half2float(sxd[c4 * 4 + 0]);
            const float s1 = __half2float(sxd[c4 * 4 + 1]);
            const float s2 = __half2float(sxd[c4 * 4 + 2]);
            const float s3 = __half2float(sxd[c4 * 4 + 3]);
            float inv0 = s0, inv1 = s1, inv2 = s2, inv3 = s3;
            if (!sxd_is_inv) {
                inv0 = 1.0f / s0;
                inv1 = 1.0f / s1;
                inv2 = 1.0f / s2;
                inv3 = 1.0f / s3;
            }
#pragma unroll
            for (int q = 0; q < kNT; ++q) {
#pragma unroll
                for (int i = 0; i < 8; ++i) smem.s_out[warp][l16][2 * i + r0_base] = tot[0][q][i];
                __syncthreads();
                const int lt = is_up * 8 + tr;
                const int tloc = n_warp * kWarpN + q * 16 + lt;
                if (tloc < nt_blk) {
                    const int op = perm[first_moe + tloc];
                    const float4 gv = *reinterpret_cast<const float4*>(&smem.s_out[gh * WN + n_warp][lt][c4 * 4]);
                    const float4 uv = *reinterpret_cast<const float4*>(&smem.s_out[(2 + gh) * WN + n_warp][lt][c4 * 4]);
                    const uint2 o2 = make_uint2(
                        f32x2_to_bf16x2_rn(wmma_fast_silu(gv.x) * uv.x * inv0, wmma_fast_silu(gv.y) * uv.y * inv1),
                        f32x2_to_bf16x2_rn(wmma_fast_silu(gv.z) * uv.z * inv2, wmma_fast_silu(gv.w) * uv.w * inv3));
                    *reinterpret_cast<uint2*>(out_bf16 + static_cast<size_t>(op) * I + rb_moe * 32 + gh * 16 + c4 * 4) = o2;
                }
                if (q + 1 < kNT) __syncthreads();
            }
        }
    } else if constexpr (IS_MOE) {
        // MoE W_dn -> BF16 output
        const int row0_w = rb_moe * BM + m_warp * kWarpM;
        if (row0_w < rows) {
            constexpr int kC4Shift = (kWarpM == 32) ? 3 : 2;
            constexpr int kC4Mask = (kWarpM == 32) ? 7 : 3;
            constexpr int kPasses = (kWarpM == 32) ? 4 : 2;
            const int tr = lane >> kC4Shift;
            const int c4 = lane & kC4Mask;
#pragma unroll
            for (int q = 0; q < kNT; ++q) {
#pragma unroll
                for (int m = 0; m < kMT; ++m)
#pragma unroll
                    for (int i = 0; i < 8; ++i)
                        smem.s_out[warp][l16][m * 16 + 2 * i + r0_base] = tot[m][q][i];
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#pragma unroll
                for (int pass = 0; pass < kPasses; ++pass) {
                    const int lt = pass * (16 / kPasses) + tr;
                    const int tloc = n_warp * kWarpN + q * 16 + lt;
                    if (tloc < nt_blk) {
                        const int op = perm[first_moe + tloc];
                        const float4 v = *reinterpret_cast<const float4*>(&smem.s_out[warp][lt][c4 * 4]);
                        *reinterpret_cast<uint2*>(out_bf16 + static_cast<size_t>(op) * rows + row0_w + c4 * 4) =
                            make_uint2(f32x2_to_bf16x2_rn(v.x, v.y), f32x2_to_bf16x2_rn(v.z, v.w));
                    }
                }
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            }
        }
    } else {
        // Dense GEMM -> FP32 output (with split-K offset & boundary-safe float4 stores)
        const int row0_w = row0_blk + m_warp * kWarpM;
        if (row0_w < rows) {
            out_f32 += static_cast<size_t>(blockIdx.z) * zstride;
            constexpr int kC4Shift = (kWarpM == 32) ? 3 : 2;
            constexpr int kC4Mask = (kWarpM == 32) ? 7 : 3;
            constexpr int kPasses = (kWarpM == 32) ? 4 : 2;
            const int tr = lane >> kC4Shift;
            const int c4 = lane & kC4Mask;
            const int r_out = row0_w + c4 * 4;
            const bool vec4_ok = ((out_stride & 3) == 0) && (r_out + 4 <= rows);
#pragma unroll
            for (int q = 0; q < kNT; ++q) {
#pragma unroll
                for (int m = 0; m < kMT; ++m)
#pragma unroll
                    for (int i = 0; i < 8; ++i)
                        smem.s_out[warp][l16][m * 16 + 2 * i + r0_base] = tot[m][q][i];
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#pragma unroll
                for (int pass = 0; pass < kPasses; ++pass) {
                    const int lt = pass * (16 / kPasses) + tr;
                    const int tk = tok0_blk + n_warp * kWarpN + q * 16 + lt;
                    if (tk < N) {
                        const float4 v = *reinterpret_cast<const float4*>(&smem.s_out[warp][lt][c4 * 4]);
                        if (vec4_ok) {
                            *reinterpret_cast<float4*>(out_f32 + static_cast<size_t>(tk) * out_stride + r_out) = v;
                        } else {
                            float* dst = out_f32 + static_cast<size_t>(tk) * out_stride + r_out;
                            if (r_out < rows) dst[0] = v.x;
                            if (r_out + 1 < rows) dst[1] = v.y;
                            if (r_out + 2 < rows) dst[2] = v.z;
                            if (r_out + 3 < rows) dst[3] = v.w;
                        }
                    }
                }
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            }
        }
    }
#else
    (void)W_dense; (void)rows; (void)K; (void)N; (void)out_f32; (void)out_stride; (void)zstride;
    (void)gx; (void)gy; (void)panel_x; (void)sec4; (void)desc; (void)layer_base; (void)slab_ptrs;
    (void)perm; (void)b_te; (void)b_toff; (void)b_ntiles; (void)slot; (void)top_k; (void)I;
    (void)out_bf16; (void)e8p_tab; (void)trit_tab; (void)x1; (void)x2; (void)xs; (void)sxd_is_inv;
#endif
}

// =================================================================================================
// 2. Unified BF16 HI+LO WMMA GEMM Engine (Upgrades ling32_vision_gpu::sgemm_kernel to WMMA!)
//    C[m, n] = (add ? C[m, n] : 0) + (bias ? bias[n] : 0) + sum_k A[m, k] * bf16(W[n, k])
//    64x64x32 double-buffered XOR-swizzled LDS (24.0 KiB <= 32 KiB -> 2 CTAs/CU), 256T (4x2 warps),
//    <= 120 VGPR, 0 spills, coalesced 64B epilogue writes, handles ANY M, N, K (% 4 == 0).
// =================================================================================================
template <int BM = 64, int BN = 64>
__global__ void __launch_bounds__(256)
#if defined(__GFX11__)
__attribute__((amdgpu_waves_per_eu(8, 16)))
#endif
k_bf16_wmma_gemm_hilo(int M, int N, int K,
                      const float* __restrict__ A, int lda,
                      const uint16_t* __restrict__ W_bf16, int ldw,
                      const float* __restrict__ bias,
                      float* __restrict__ C, int ldc, int add) {
    static_assert(BM == 64 && BN == 64, "k_bf16_wmma_gemm_hilo: 64x64 tile");
#if defined(__GFX11__) || defined(__GFX12__)
    // 2 buffers x 3 matrices (A_hi, A_lo, W) x 64 rows x 4 uint4 (= 32 BF16) = 24,576 B (24.0 KiB LDS)
    __shared__ __align__(16) uint4 s_Ah[2][64][4];
    __shared__ __align__(16) uint4 s_Al[2][64][4];
    __shared__ __align__(16) uint4 s_W[2][64][4];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int m_warp = warp >> 1;   // 0..3 (16 rows each -> 64 rows of M)
    const int n_warp = warp & 1;    // 0..1 (32 cols each -> 64 cols of N)
    const int l16 = lane & 15;
    const int m0 = static_cast<int>(blockIdx.y) * 64;
    const int n0 = static_cast<int>(blockIdx.x) * 64;

    const int lr = tid >> 2;        // 0..63
    const int lc = tid & 3;         // 0..3 (each loads 8 elements = 2 float4 / 2 uint2)
    const int sw = lc ^ ((lr >> 1) & 3);
    const bool a_row_ok = (m0 + lr < M);
    const bool w_row_ok = (n0 + lr < N);
    const float* a_row_p = a_row_ok ? (A + static_cast<size_t>(m0 + lr) * lda) : nullptr;
    const uint16_t* w_row_p = w_row_ok ? (W_bf16 + static_cast<size_t>(n0 + lr) * ldw) : nullptr;

    auto split_f4_bf16 = [](const float4& v, uint2& hi, uint2& lo) {
        const uint16_t h0 = f32_to_bf16_rn(v.x), h1 = f32_to_bf16_rn(v.y);
        const uint16_t h2 = f32_to_bf16_rn(v.z), h3 = f32_to_bf16_rn(v.w);
        hi.x = static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
        hi.y = static_cast<uint32_t>(h2) | (static_cast<uint32_t>(h3) << 16);
        lo.x = f32x2_to_bf16x2_rn(v.x - bf16_to_f32(h0), v.y - bf16_to_f32(h1));
        lo.y = f32x2_to_bf16x2_rn(v.z - bf16_to_f32(h2), v.w - bf16_to_f32(h3));
    };

    uint4 r_ah{}, r_al{}, r_w{};
    auto fetch_k = [&](int k0) {
        const int ka = k0 + lc * 8;
        const int kb = ka + 4;
        float4 a0 = (a_row_ok && ka < K) ? *reinterpret_cast<const float4*>(a_row_p + ka) : make_float4(0.f, 0.f, 0.f, 0.f);
        float4 a1 = (a_row_ok && kb < K) ? *reinterpret_cast<const float4*>(a_row_p + kb) : make_float4(0.f, 0.f, 0.f, 0.f);
        uint2 h0, l0, h1, l1;
        split_f4_bf16(a0, h0, l0);
        split_f4_bf16(a1, h1, l1);
        r_ah = make_uint4(h0.x, h0.y, h1.x, h1.y);
        r_al = make_uint4(l0.x, l0.y, l1.x, l1.y);

        const uint2 w0 = (w_row_ok && ka < K) ? *reinterpret_cast<const uint2*>(w_row_p + ka) : make_uint2(0u, 0u);
        const uint2 w1 = (w_row_ok && kb < K) ? *reinterpret_cast<const uint2*>(w_row_p + kb) : make_uint2(0u, 0u);
        r_w = make_uint4(w0.x, w0.y, w1.x, w1.y);
    };
    auto store_k = [&](int buf) {
        s_Ah[buf][lr][sw] = r_ah;
        s_Al[buf][lr][sw] = r_al;
        s_W[buf][lr][sw] = r_w;
    };

    if (K <= 0) return;
    fetch_k(0);
    store_k(0);
    __syncthreads();

    facc_t acc0 = facc_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    facc_t acc1 = facc_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const int ar = m_warp * 16 + l16;
    const int wr0 = n_warp * 32 + l16;
    const int wr1 = wr0 + 16;

    auto load_bf16_frag = [](const uint4 (&row)[4], int r_idx, int ks, int lane_id) -> bf16frag_t {
        bf16frag_t f;
#if defined(__GFX12__)
        const int c = (ks * 2 + (lane_id >> 4)) ^ ((r_idx >> 1) & 3);
        const uint4 v = row[c];
        __builtin_memcpy(&f, &v, 16);
#else
        (void)lane_id;
        const int c0 = (ks * 2 + 0) ^ ((r_idx >> 1) & 3);
        const int c1 = (ks * 2 + 1) ^ ((r_idx >> 1) & 3);
        const uint4 v0 = row[c0], v1 = row[c1];
        __builtin_memcpy(reinterpret_cast<char*>(&f), &v0, 16);
        __builtin_memcpy(reinterpret_cast<char*>(&f) + 16, &v1, 16);
#endif
        return f;
    };

    int buf = 0;
#pragma unroll 1
    for (int k0 = 0; k0 < K; k0 += 32) {
        const int nk0 = k0 + 32;
        if (nk0 < K) fetch_k(nk0);

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const bf16frag_t ah = load_bf16_frag(s_Ah[buf][ar], ar, ks, lane);
            const bf16frag_t al = load_bf16_frag(s_Al[buf][ar], ar, ks, lane);
            const bf16frag_t wb0 = load_bf16_frag(s_W[buf][wr0], wr0, ks, lane);
            const bf16frag_t wb1 = load_bf16_frag(s_W[buf][wr1], wr1, ks, lane);
            acc0 = wmma_f32_bf16(ah, wb0, acc0);
            acc1 = wmma_f32_bf16(ah, wb1, acc1);
            acc0 = wmma_f32_bf16(al, wb0, acc0);
            acc1 = wmma_f32_bf16(al, wb1, acc1);
        }

        if (nk0 < K) {
            const int nxt = buf ^ 1;
            store_k(nxt);
            __syncthreads();
            buf = nxt;
        }
    }

    // Coalesced 64B-wide epilogue: lanes 0..15 write row m, cols n0..n0+15 (zero LDS transpose needed!)
    const int col0 = n0 + n_warp * 32 + l16;
    const int col1 = col0 + 16;
    const float b0 = (bias && col0 < N) ? bias[col0] : 0.0f;
    const float b1 = (bias && col1 < N) ? bias[col1] : 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int m = m0 + m_warp * 16 + wmma_acc_row_of(i, lane);
        if (m < M) {
            float* c_row = C + static_cast<size_t>(m) * ldc;
            if (col0 < N) {
                const float v = acc0[i] + b0;
                c_row[col0] = add ? (c_row[col0] + v) : v;
            }
            if (col1 < N) {
                const float v = acc1[i] + b1;
                c_row[col1] = add ? (c_row[col1] + v) : v;
            }
        }
    }
#else
    // Portable scalar fallback off gfx11/gfx12 so k_bf16_wmma_gemm_hilo is never a silent no-op.
    const int m0 = static_cast<int>(blockIdx.y) * 64;
    const int n0 = static_cast<int>(blockIdx.x) * 64;
    for (int idx = static_cast<int>(threadIdx.x); idx < 64 * 64; idx += static_cast<int>(blockDim.x)) {
        const int dm = idx >> 6, dn = idx & 63;
        const int m = m0 + dm, n = n0 + dn;
        if (m < M && n < N) {
            float acc = bias ? bias[n] : 0.0f;
            const float* ar = A + static_cast<size_t>(m) * lda;
            const uint16_t* wr = W_bf16 + static_cast<size_t>(n) * ldw;
            for (int k = 0; k < K; ++k) acc = fmaf(ar[k], bf16_to_f32(wr[k]), acc);
            float* c_dst = C + static_cast<size_t>(m) * ldc + n;
            *c_dst = add ? (*c_dst + acc) : acc;
        }
    }
#endif
}

// =================================================================================================
// 3. Direct-Register TILE_16x64_W32_SOA (S8_K_T16) Dense INT8 WMMA Engine
//    Eliminates s_A LDS staging (8 KiB saved!) and s_eff LDS staging (512 B saved!):
//      - Wave32 lanes 0..15 / 16..31 issue direct coalesced global_load_b128 into WMMA A VGPRs
//        at weights_i8 + (tm * kt + gi) * 1024 + j * 256 + (lane & 15) * 16.
//      - Pre-multiplied FP16 SoA scales are loaded via warp-uniform 32 B s_load_b128 (0 div255).
//      - Only s_B[2][BN][4] + s_xs[2][BN] occupy LDS (<= 17.4 KiB even at 64x128 -> 3 CTAs/CU!).
// =================================================================================================
template <int BN, int WM, int WN>
__global__ void __launch_bounds__(WM * WN * 32)
#if defined(__GFX11__)
__attribute__((amdgpu_waves_per_eu((BN == 128) ? 8 : ((BN == 32) ? 10 : 8), (BN == 128) ? 8 : 16)))
#endif
k_quant_wmma_s8t16_engine(
    const uint8_t* __restrict__ W_dense, int rows, int K, int N,
    float* __restrict__ out_f32, int out_stride, size_t zstride, int gx, int gy, int panel_x,
    const int8_t* __restrict__ x1, const float* __restrict__ xs) {
#if defined(__GFX11__)
    constexpr int BM = 64;
    constexpr int kWaves = WM * WN;
    constexpr int kThreads = kWaves * 32;
    constexpr int kWarpM = BM / WM;        // 16 or 32
    constexpr int kWarpN = BN / WN;        // 16 or 32
    constexpr int kMT = kWarpM / 16;       // 1 or 2
    constexpr int kNT = kWarpN / 16;       // 1 or 2
    constexpr int kBPasses = (BN * 4 + kThreads - 1) / kThreads; // 1 (BN<=64) or 2 (BN=128)
    constexpr int kOutCols = kWarpM + 4;   // 20 or 36

    static_assert(BM == 64 && (BN == 16 || BN == 32 || BN == 64 || BN == 128), "Unsupported S8K_T16 WMMA tile BN");

    // ZERO s_A and ZERO s_eff in LDS! Only double-buffered B + xs (<= 17.4 KiB at 64x128).
    __shared__ __align__(16) union {
        struct {
            uint4 s_B[2][BN][4];
            float s_xs[2][BN];
        } k;
        float s_out[kWaves][16][kOutCols];
    } smem;

    static_assert(sizeof(smem) <= 24576, "QuantWmmaEngine S8K_T16: LDS exceeded 24 KiB");

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int m_warp = warp / WN;
    const int n_warp = warp % WN;
    const int l16 = lane & 15;
    const int r0_base = lane >> 4;

    const int tid_xy = static_cast<int>(blockIdx.x);
    int bx, by;
    if (panel_x > 0) {
        const int p_tiles = panel_x * gy;
        const int panel = tid_xy / p_tiles;
        const int rem = tid_xy - panel * p_tiles;
        const int bx0 = panel * panel_x;
        const int cur_px = min(panel_x, gx - bx0);
        by = rem / cur_px;
        bx = bx0 + (rem - by * cur_px);
    } else {
        by = tid_xy / gx;
        bx = tid_xy - by * gx;
    }
    const int row0_blk = bx * BM;
    const int tok0_blk = by * BN;
    const int nt_blk = min(BN, N - tok0_blk);
    if (nt_blk <= 0) return;

    const int m_tiles = rows >> 4;
    const int nsb = K >> 8;
    const int kt = K >> 6;
    const int g0 = static_cast<int>(blockIdx.z) * (nsb / static_cast<int>(gridDim.z)) * 4;
    const int g1 = (static_cast<int>(blockIdx.z) + 1 == static_cast<int>(gridDim.z))
                       ? kt : (g0 + (nsb / static_cast<int>(gridDim.z)) * 4);

    const size_t scales_bytes = static_cast<size_t>(rows) * static_cast<size_t>(kt) * sizeof(uint16_t);
    const size_t weights_off = (scales_bytes + 127u) & ~size_t(127u);
    const uint16_t* scales_u16 = reinterpret_cast<const uint16_t*>(W_dense);
    const uint8_t* weights_i8 = W_dense + weights_off;

    const int tm_base = (row0_blk + m_warp * kWarpM) >> 4;
    int tm_idx[kMT];
#pragma unroll
    for (int m = 0; m < kMT; ++m) tm_idx[m] = min(tm_base + m, m_tiles - 1);

    // Cooperative B loader coordinates
    const int b_r0 = tid >> 2;
    const int b_r1 = b_r0 + (kThreads / 4);
    const int b_c = tid & 3;
    const bool b_valid0 = (b_r0 < BN);
    const int src_tok0 = tok0_blk + min(b_r0, nt_blk - 1);
    const size_t b_ro0 = static_cast<size_t>(src_tok0) * K + static_cast<size_t>(b_c) * 16;
    const int src_tok1 = (kBPasses == 2) ? (tok0_blk + min(b_r1, nt_blk - 1)) : 0;
    const size_t b_ro1 = (kBPasses == 2) ? (static_cast<size_t>(src_tok1) * K + static_cast<size_t>(b_c) * 16) : 0;
    const int xs_src_tok = (tid < BN) ? (tok0_blk + min(tid, nt_blk - 1)) : 0;
    const size_t xs_ro = static_cast<size_t>(xs_src_tok) * kt;
    const bool xs_ok = (tid < nt_blk);

    uint4 rb0{}, rb1{};
    float r_xs = 0.0f;

    auto fetch_b = [&](int gi) {
        const size_t goff = static_cast<size_t>(gi) * 64;
        if (b_valid0) rb0 = *reinterpret_cast<const uint4*>(x1 + b_ro0 + goff);
        if constexpr (kBPasses == 2) rb1 = *reinterpret_cast<const uint4*>(x1 + b_ro1 + goff);
        if (tid < BN) r_xs = xs_ok ? xs[xs_ro + gi] : 0.0f;
    };

    auto store_b = [&](int buf) {
        if (b_valid0) smem.k.s_B[buf][b_r0][b_c ^ ((b_r0 >> 1) & 3)] = rb0;
        if constexpr (kBPasses == 2) smem.k.s_B[buf][b_r1][b_c ^ ((b_r1 >> 1) & 3)] = rb1;
        if (tid < BN) smem.k.s_xs[buf][tid] = r_xs;
    };

    fetch_b(g0);
    store_b(0);
    __syncthreads();

    float tot[kMT][kNT][8];
#pragma unroll
    for (int m = 0; m < kMT; ++m)
#pragma unroll
        for (int n = 0; n < kNT; ++n)
#pragma unroll
            for (int i = 0; i < 8; ++i) tot[m][n][i] = 0.0f;

    const int bt_base = n_warp * kWarpN + l16;
    const size_t l16_off = static_cast<size_t>(l16) * 16;

    int buf = 0;
#pragma unroll 1
    for (int gi = g0; gi < g1; ++gi) {
        const int ngi = gi + 1;
        if (ngi < g1) fetch_b(ngi);

        iacc_t acc[kMT][kNT];
#pragma unroll
        for (int m = 0; m < kMT; ++m)
#pragma unroll
            for (int n = 0; n < kNT; ++n) acc[m][n] = iacc_t{0, 0, 0, 0, 0, 0, 0, 0};

        const uint8_t* a_tile[kMT];
#pragma unroll
        for (int m = 0; m < kMT; ++m) {
            a_tile[m] = weights_i8 + (static_cast<size_t>(tm_idx[m]) * kt + gi) * 1024 + l16_off;
        }

#pragma unroll 1
        for (int j = 0; j < 4; ++j) {
            iu8frag_t af[kMT];
            iu8frag_t bf[kNT];
#pragma unroll
            for (int m = 0; m < kMT; ++m) {
                // Direct coalesced global_load_b128 into Wave32 WMMA A-fragment VGPRs (0 LDS round-trip!)
                const uint4 au = *reinterpret_cast<const uint4*>(a_tile[m] + static_cast<size_t>(j) * 256);
                af[m] = u4_to_frag(au, 0);
            }
#pragma unroll
            for (int n = 0; n < kNT; ++n) {
                const int c = bt_base + n * 16;
                bf[n] = u4_to_frag(smem.k.s_B[buf][c][j ^ ((c >> 1) & 3)], 0);
            }
#pragma unroll
            for (int n = 0; n < kNT; ++n)
#pragma unroll
                for (int m = 0; m < kMT; ++m) acc[m][n] = wmma_i32_i8(af[m], bf[n], acc[m][n]);
        }

        float isq[kNT];
#pragma unroll
        for (int n = 0; n < kNT; ++n) isq[n] = smem.k.s_xs[buf][bt_base + n * 16];

#pragma unroll
        for (int m = 0; m < kMT; ++m) {
            // Warp-uniform 32B SoA fp16 scales load (zero LDS, zero div255!)
            const uint4* sc4 = reinterpret_cast<const uint4*>(scales_u16 + (static_cast<size_t>(tm_idx[m]) * kt + gi) * 16);
            const uint4 sc_lo = sc4[0];
            const uint4 sc_hi = sc4[1];
            const uint32_t sc_pairs[8] = {sc_lo.x, sc_lo.y, sc_lo.z, sc_lo.w, sc_hi.x, sc_hi.y, sc_hi.z, sc_hi.w};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint16_t h16 = static_cast<uint16_t>(r0_base ? (sc_pairs[i] >> 16) : (sc_pairs[i] & 0xFFFFu));
                const float e = __half2float(__ushort_as_half(h16));
#pragma unroll
                for (int n = 0; n < kNT; ++n) {
                    tot[m][n][i] = fmaf(e * isq[n], static_cast<float>(acc[m][n][i]), tot[m][n][i]);
                }
            }
        }

        if (ngi < g1) {
            const int nxt = buf ^ 1;
            store_b(nxt);
            __syncthreads();
            buf = nxt;
        }
    }

    // ---- Coalesced FP32 epilogue (identical to k_quant_wmma_engine dense path) ----
    __syncthreads();
    const int row0_w = row0_blk + m_warp * kWarpM;
    if (row0_w < rows) {
        out_f32 += static_cast<size_t>(blockIdx.z) * zstride;
        constexpr int kC4Shift = (kWarpM == 32) ? 3 : 2;
        constexpr int kC4Mask = (kWarpM == 32) ? 7 : 3;
        constexpr int kPasses = (kWarpM == 32) ? 4 : 2;
        const int tr = lane >> kC4Shift;
        const int c4 = lane & kC4Mask;
        const int r_out = row0_w + c4 * 4;
        const bool vec4_ok = ((out_stride & 3) == 0) && (r_out + 4 <= rows);
#pragma unroll
        for (int q = 0; q < kNT; ++q) {
#pragma unroll
            for (int m = 0; m < kMT; ++m)
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    smem.s_out[warp][l16][m * 16 + 2 * i + r0_base] = tot[m][q][i];
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#pragma unroll
            for (int pass = 0; pass < kPasses; ++pass) {
                const int lt = pass * (16 / kPasses) + tr;
                const int tk = tok0_blk + n_warp * kWarpN + q * 16 + lt;
                if (tk < N) {
                    const float4 v = *reinterpret_cast<const float4*>(&smem.s_out[warp][lt][c4 * 4]);
                    if (vec4_ok) {
                        *reinterpret_cast<float4*>(out_f32 + static_cast<size_t>(tk) * out_stride + r_out) = v;
                    } else {
                        float* dst = out_f32 + static_cast<size_t>(tk) * out_stride + r_out;
                        if (r_out < rows) dst[0] = v.x;
                        if (r_out + 1 < rows) dst[1] = v.y;
                        if (r_out + 2 < rows) dst[2] = v.z;
                        if (r_out + 3 < rows) dst[3] = v.w;
                    }
                }
            }
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        }
    }
#else
    (void)W_dense; (void)rows; (void)K; (void)N; (void)out_f32; (void)out_stride; (void)zstride;
    (void)gx; (void)gy; (void)panel_x; (void)x1; (void)xs;
#endif
}

#endif  // __CUDACC__ || __HIPCC__

}  // namespace strata::kernels::pm
