// src/q4lite/q4_moe.cu - HIP (gfx1103 / gfx11 / gfx12) routed-expert & dense prefill kernels for Qwen4-35B-A3B.
//
// - Per-pair decode (N=1): k_gemv_ch4 (32 rows/block, Q8_1 v_dot4, 1-inst uint4 LDS table copy for C=1,7; 0 barriers for C=2..6,8).
// - Grouped verify (N=2..16): parallel k_route_grouped (LPT-sorted tn=8 buckets) -> k_grp_q8_unified / k_grp_q8_bucket (32 rows/block,
//   small-cnt buckets 1 / 2 / 3..4 / 5..8, SGPR-uniform token indices, aligned float2 (d,s) loads, all 8 codecs 1..8).
// - Prefill MoE & Dense INT8 WMMA: compacted per-code persistent k_i8_dirx_lds_c (double-buffered LDS-shared B-tile),
//   k_i8_dir_wire_lds (double-buffered LDS B-tile), and k_i8_dir_wire_lds128 (128x128 LDS A+B 8-wave tile).
// - Zero untracked dynamic allocations: all workspace buffers route through StaticPool::Scratch pre-allocated before pool.seal().
#include "q4_moe.hpp"
#include "q4_halo.hpp"
#include "q4_prefill.hpp"
#include "q4/mem_pool.hpp"
#include "strata/core/q4_arch_switch.hpp"

#include <cuda_fp16.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <type_traits>

#include "ling32_dev.cuh"

namespace strata::q4lite::gpu {

namespace {

namespace dk = strata::ling32::gpu::dev;

#define Q4_LDCG(p) (*reinterpret_cast<const volatile float*>(p))
constexpr unsigned kFull = 0xFFFFFFFFu;
#ifndef Q4_RB
#define Q4_RB 2
#endif
#ifndef Q4_SB_UNROLL
#define Q4_SB_UNROLL 2
#endif
#ifndef Q4_FRB
#define Q4_FRB 4
#endif
constexpr int kFRB = Q4_FRB;
constexpr int kRB = Q4_RB;
constexpr int kSbUnroll = Q4_SB_UNROLL;
constexpr int kGRB = 2;
constexpr int kGNT = 16;

// ---------------------------------------------------------------------------------------------------------------------------------------------- StaticPool::Scratch helpers
constexpr size_t moe_align256(size_t n) noexcept { return (n + 255u) & ~size_t(255u); }

inline void* moe_scratch_alloc(size_t bytes, const char* tag, bool& from_pool) {
    from_pool = false;
    if (bytes == 0) return nullptr;
    if (global_pool().active()) {
        if (global_pool().sealed()) {
            std::fprintf(stderr, "q4_moe: refusing post-seal scratch alloc (%s, %zu B)\n", tag, bytes);
            return nullptr;
        }
        std::string err;
        void* p = global_pool().alloc(ArenaKind::Scratch, bytes, 256, tag, err);
        if (!p) {
            std::fprintf(stderr, "q4_moe: %s\n", err.c_str());
            return nullptr;
        }
        from_pool = true;
        return p;
    }
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
    return p;
}

inline void moe_scratch_free(void* p, bool from_pool) {
    if (!p) return;
    if (from_pool) {
        if (global_pool().active()) global_pool().free_slice(ArenaKind::Scratch, p);
    } else {
        cudaFree(p);
    }
}

// Allocate / reallocate GroupWork pre-split activation slab (xh, xl, [xm], xs) in ONE contiguous StaticPool::Scratch slice.
inline bool group_alloc_act(GroupWork& w, size_t elems, bool fp16, bool want_mid) {
    const size_t cap = std::max(elems, w.x_cap);
    const size_t elem_bytes = fp16 ? 2u : 1u;
    const size_t slice_bytes = moe_align256(cap * elem_bytes);
    const size_t mid_bytes = (fp16 && want_mid) ? slice_bytes : 0u;
    const size_t xs_bytes = moe_align256((cap / 64) * sizeof(float));
    const size_t total = slice_bytes * 2u + mid_bytes + xs_bytes;

    if (w.act_slab && elems <= w.x_cap && elems * elem_bytes <= w.x_bytes && (!want_mid || w.xm != nullptr)) {
        return true;
    }
    if (global_pool().active() && global_pool().sealed()) {
        std::fprintf(stderr, "q4_moe: GroupWork act scratch undersized after pool.seal() (need %zu elems, have %zu)\n", elems, w.x_cap);
        return false;
    }
    moe_scratch_free(w.act_slab, w.act_from_pool);
    w.act_slab = nullptr;
    w.act_from_pool = false;
    w.xh = w.xl = w.xm = nullptr;
    w.xs = nullptr;
    w.x_cap = 0;
    w.x_bytes = 0;

    bool fp = false;
    uint8_t* base = static_cast<uint8_t*>(moe_scratch_alloc(total, "moe_group_act", fp));
    if (!base) return false;
    w.act_slab = base;
    w.act_from_pool = fp;
    w.xh = reinterpret_cast<__half*>(base);
    w.xl = reinterpret_cast<__half*>(base + slice_bytes);
    w.xm = (mid_bytes > 0) ? reinterpret_cast<__half*>(base + slice_bytes * 2u) : nullptr;
    w.xs = reinterpret_cast<float*>(base + slice_bytes * 2u + mid_bytes);
    w.x_cap = cap;
    w.x_bytes = slice_bytes;
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------------------------------- small device helpers
__device__ __forceinline__ int q4_dp4a(int a, int b, int c) { return __dp4a(a, b, c); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) v += __shfl_xor_sync(kFull, v, o);
    return v;
}
__device__ __forceinline__ uint32_t ld16(const uint8_t* p) { return *reinterpret_cast<const uint16_t*>(p); }
typedef uint32_t moe_u32_a2_t __attribute__((aligned(2)));
__device__ __forceinline__ uint32_t moe_ld32_a2(const uint8_t* p) { return *reinterpret_cast<const moe_u32_a2_t*>(p); }
__device__ __forceinline__ uint32_t swar_sub4(uint32_t x, uint32_t y) {
    return ((x | 0x80808080u) - (y & 0x7F7F7F7Fu)) ^ ((x ^ ~y) & 0x80808080u);
}

// u / 255.0f correctly rounded without slow division (checked against true division for all 256 values)
__device__ __forceinline__ float div255(uint32_t u) {
    const float uf = __uint_as_float(u | 0x4B000000u) - 8388608.0f;
    const float rcp = 1.0f / 255.0f;
    const float q = uf * rcp;
    const float r = fmaf(-q, 255.0f, uf);
    return fmaf(r, rcp, q);
}

template <class F>
__device__ __forceinline__ void dispatch_code(int code, F&& f) {
    switch (code) {
    case 1: f(std::integral_constant<int, 1>()); break;
    case 2: f(std::integral_constant<int, 2>()); break;
    case 3: f(std::integral_constant<int, 3>()); break;
    case 4: f(std::integral_constant<int, 4>()); break;
    case 5: f(std::integral_constant<int, 5>()); break;
    case 6: f(std::integral_constant<int, 6>()); break;
    case 7: f(std::integral_constant<int, 7>()); break;
    case 8: f(std::integral_constant<int, 8>()); break;
    default: break;
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------------------- static device LUTs (0 cudaMalloc!)
__device__ __align__(16) uint32_t g_e8p_tab[512];
__device__ __align__(16) uint32_t g_trit_tab[512];

template <int C>
__device__ __forceinline__ void fill_tab(uint32_t* s_tab, const uint32_t* e8p, int tid, int nt) {
    if constexpr (C == 7) {
        if (nt == 128) reinterpret_cast<uint4*>(s_tab)[tid] = reinterpret_cast<const uint4*>(e8p)[tid];
        else for (int i = tid; i < 512; i += nt) s_tab[i] = e8p[i];
        __syncthreads();
    } else if constexpr (C == 1) {
        if (nt == 128) reinterpret_cast<uint4*>(s_tab)[tid] = reinterpret_cast<const uint4*>(g_trit_tab)[tid];
        else for (int i = tid; i < 512; i += nt) s_tab[i] = g_trit_tab[i];
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------------------- weight unpack: 8 weights of a lane as 2 words of 4 bytes
template <int C>
__device__ __forceinline__ void unpack8(const uint8_t* blk, int lane, const uint32_t* tab, uint32_t& w0, uint32_t& w1) {
    if constexpr (C == 7) {
        const uint32_t v = ld16(blk + 6 + 2 * lane);
        const uint32_t idx = v & 0xFFu, sg = v >> 8;
        const uint2 m = reinterpret_cast<const uint2*>(tab)[idx];
        const uint32_t n0 = (((sg & 15u) * 0x00204081u) & 0x01010101u) * 255u;
        const uint32_t n1 = ((((sg >> 4) & 15u) * 0x00204081u) & 0x01010101u) * 255u;
        w0 = swar_sub4(m.x ^ n0, n0);
        w1 = swar_sub4(m.y ^ n1, n1);
    } else if constexpr (C == 1) {
        const uint8_t* pl = blk + 6;
        const int p = 8 * lane, k0 = p / 5, o = p - 5 * k0;
        const int b0 = pl[k0], b1 = pl[k0 + 1], b2 = pl[k0 + 2];
        const uint64_t u0 = static_cast<uint64_t>(tab[2 * b0]) | (static_cast<uint64_t>(tab[2 * b0 + 1]) << 32);
        const uint64_t u1 = static_cast<uint64_t>(tab[2 * b1]) | (static_cast<uint64_t>(tab[2 * b1 + 1]) << 32);
        const uint64_t u2 = static_cast<uint64_t>(tab[2 * b2]) | (static_cast<uint64_t>(tab[2 * b2 + 1]) << 32);
        const uint64_t lo = u0 | (u1 << 40);
        const uint64_t hi = (u1 >> 24) | (u2 << 16);
        const uint64_t win = (lo >> (8 * o)) | ((hi << (63 - 8 * o)) << 1);
        w0 = static_cast<uint32_t>(win);
        w1 = static_cast<uint32_t>(win >> 32);
#if defined(__GFX11__)
    } else if constexpr (C == 2 || C == 3) {
        const uint8_t* pl = blk + 6;
        const uint32_t c01 = ld16(pl + 2 * lane);
        const uint32_t c0 = c01 & 0xFFu, c1 = c01 >> 8;
        const uint32_t x0 = (c0 | (c0 << 12)) & 0x000F000Fu;
        const uint32_t x1 = (c1 | (c1 << 12)) & 0x000F000Fu;
        uint32_t a = (x0 | (x0 << 6)) & 0x03030303u;
        uint32_t b = (x1 | (x1 << 6)) & 0x03030303u;
        if constexpr (C == 3) {
            const uint32_t hb = pl[64 + lane];
            a |= ((hb & 0xFu) * 0x00810204u) & 0x04040404u;
            b |= ((hb >> 4) * 0x00810204u) & 0x04040404u;
        }
        w0 = a;
        w1 = b;
    } else if constexpr (C == 4 || C == 5 || C == 6) {
        const uint8_t* pl = blk + 6;
        const uint32_t pk = moe_ld32_a2(pl + 4 * lane);
        const uint32_t ev = pk & 0x0F0F0F0Fu, od = (pk >> 4) & 0x0F0F0F0Fu;
        uint32_t a = __builtin_amdgcn_perm(od, ev, 0x05010400u);
        uint32_t b = __builtin_amdgcn_perm(od, ev, 0x07030602u);
        if constexpr (C == 5) {
            const uint32_t hb = pl[128 + lane];
            a |= ((hb & 0xFu) * 0x02040810u) & 0x10101010u;
            b |= ((hb >> 4) * 0x02040810u) & 0x10101010u;
        } else if constexpr (C == 6) {
            const uint32_t h01 = ld16(pl + 128 + 2 * lane);
            const uint32_t h0 = h01 & 0xFFu, h1 = h01 >> 8;
            const uint32_t x0 = (h0 | (h0 << 12)) & 0x000F000Fu;
            const uint32_t x1 = (h1 | (h1 << 12)) & 0x000F000Fu;
            a |= ((x0 | (x0 << 6)) & 0x03030303u) << 4;
            b |= ((x1 | (x1 << 6)) & 0x03030303u) << 4;
        }
        w0 = a;
        w1 = b;
    } else if constexpr (C == 8) {
        const uint8_t* pl = blk + 6 + 8 * lane;
        w0 = moe_ld32_a2(pl);
        w1 = moe_ld32_a2(pl + 4);
#endif
    } else {
        uint32_t w[2];
        dk::load_w8<C>(blk + 6, 8 * lane, w);
        w0 = w[0];
        w1 = w[1];
    }
}

template <int C>
__device__ __forceinline__ uint32_t qprep(uint32_t w) { return code_signed(C) ? (w ^ 0x80808080u) : w; }
template <int C>
__device__ __forceinline__ float qval(uint32_t wp, int j) {
    const float f = __uint_as_float(((wp >> (8 * j)) & 0xFFu) | 0x4B000000u);
    if constexpr (code_signed(C)) return f - 8388736.0f;
    else return (f - 8388608.0f) - sk_half(C);
}

// ---------------------------------------------------------------------------------------------------------------------------------------------- row_dot
template <int C, bool Q8, int RB, int NT, int UNR = kSbUnroll>
__device__ __forceinline__ void row_dot(const uint8_t* const (&rowp)[RB], int nsb, const void* const (&act)[NT], int ntok, int lane, const uint32_t* tab, float (&acc)[RB][NT]) {
    constexpr int SB = sb_bytes(C);
    const int g = lane >> 3, idx0 = lane * 8;
#pragma unroll
    for (int r = 0; r < RB; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[r][t] = 0.0f;
#pragma unroll UNR
    for (int sb = 0; sb < nsb; ++sb) {
        uint32_t w0[RB], w1[RB];
        float eff[RB];
#pragma unroll
        for (int r = 0; r < RB; ++r) {
            const uint8_t* blk = rowp[r] + static_cast<size_t>(sb) * SB;
            const float D = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16(blk))));
            eff[r] = D * div255(blk[2 + g]);
            unpack8<C>(blk, lane, tab, w0[r], w1[r]);
        }
        if constexpr (!Q8) {
            float q[RB][8];
#pragma unroll
            for (int r = 0; r < RB; ++r)
#pragma unroll
                for (int j = 0; j < 8; ++j) q[r][j] = qval<C>(qprep<C>(j < 4 ? w0[r] : w1[r]), j & 3);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (t < ntok) {
                    const float4* xp = reinterpret_cast<const float4*>(static_cast<const float*>(act[t]) + sb * 256 + idx0);
                    const float4 xa = xp[0], xb = xp[1];
                    const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
                    for (int r = 0; r < RB; ++r) {
                        float s = 0.0f;
#pragma unroll
                        for (int j = 0; j < 8; ++j) s = fmaf(q[r][j], xs[j], s);
                        acc[r][t] = fmaf(eff[r], s, acc[r][t]);
                    }
                }
            }
        } else {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (t < ntok) {
                    const Q8Blk& xb = static_cast<const Q8Blk*>(act[t])[sb * 4 + g];
                    const int2 x01 = *reinterpret_cast<const int2*>(xb.qs + (lane & 7) * 8);
                    const float xd = xb.d;
                    const float xbias = code_signed(C) ? 0.0f : -((sk_half(C) * 0.125f) * xb.s);
#pragma unroll
                    for (int r = 0; r < RB; ++r) {
                        int isum = q4_dp4a(static_cast<int>(w0[r]), x01.x, 0);
                        isum = q4_dp4a(static_cast<int>(w1[r]), x01.y, isum);
                        if constexpr (code_signed(C)) {
                            acc[r][t] = fmaf(eff[r] * xd, static_cast<float>(isum), acc[r][t]);
                        } else {
                            const float tt = fmaf(xd, static_cast<float>(isum), xbias);
                            acc[r][t] = fmaf(eff[r], tt, acc[r][t]);
                        }
                    }
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < RB; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t)
            if (t < ntok) acc[r][t] = warp_sum(acc[r][t]);
}

// ---------------------------------------------------------------------------------------------------------------------------------------------- per-pair gate/up and down (N = 1 decode)
template <bool DN, bool Q8, int RB = kRB, int UNR = kSbUnroll>
__global__ void __launch_bounds__(128) k_gemv(const uint8_t* __restrict__ sec4, const ExpertDesc* __restrict__ desc, int layer_base, const int* __restrict__ idx, int top_k, int rows, int K, int I,
                                              const void* __restrict__ act, float* __restrict__ out, const uint8_t* const* __restrict__ slab_ptrs, const uint32_t* __restrict__ e8p) {
    const int p = blockIdx.y, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int e = layer_base + idx[p];
    const ExpertDesc d = desc[e];
    const uint8_t* slab = slab_ptrs ? slab_ptrs[e] : sec4 + d.off;
    if (!slab) return;
    const int code = DN ? d.dn_code : d.gu_code;
    const size_t a_off = DN ? static_cast<size_t>(p) : static_cast<size_t>(p / top_k);
    const void* a = Q8 ? static_cast<const void*>(static_cast<const Q8Blk*>(act) + a_off * (K >> 6)) : static_cast<const void*>(static_cast<const float*>(act) + a_off * K);
    const uint8_t* wbase = slab + (DN ? d.dn_off : 2 * I);
    const int row0 = (blockIdx.x * 4 + warp) * RB;
    dispatch_code(code, [&](auto cc) {
        constexpr int C = decltype(cc)::value;
        const uint32_t* tab = (C == 7) ? e8p : (C == 1) ? g_trit_tab : nullptr;
        const int nsb = K >> 8;
        const uint8_t* rp[RB];
#pragma unroll
        for (int r = 0; r < RB; ++r) rp[r] = wbase + static_cast<size_t>(min(row0 + r, rows - 1)) * nsb * sb_bytes(C);
        float acc[RB][1];
        const void* ap[1] = {a};
        row_dot<C, Q8, RB, 1, UNR>(rp, nsb, ap, 1, lane, tab, acc);
        if (lane == 0) {
#pragma unroll
            for (int r = 0; r < RB; ++r)
                if (row0 + r < rows) out[static_cast<size_t>(p) * rows + row0 + r] = acc[r][0];
        }
    });
}

// gfx1103 32-row/block chunked MoE GEMV: amortizes 1-inst uint4 LDS table copy across 32 rows for C=1,7; 0 barriers for C=2..6,8.
template <bool DN, bool Q8>
__global__ void __launch_bounds__(128) k_gemv_ch4(const uint8_t* __restrict__ sec4, const ExpertDesc* __restrict__ desc, int layer_base, const int* __restrict__ idx, int top_k, int rows, int K, int I,
                                                  const void* __restrict__ act, float* __restrict__ out, const uint8_t* const* __restrict__ slab_ptrs, const uint32_t* __restrict__ e8p) {
    __shared__ __align__(16) uint32_t s_tab[512];
    const int p = blockIdx.y, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int e = layer_base + idx[p];
    const ExpertDesc d = desc[e];
    const uint8_t* slab = slab_ptrs ? slab_ptrs[e] : sec4 + d.off;
    if (!slab) return;
    const int code = DN ? d.dn_code : d.gu_code;
    const size_t a_off = DN ? static_cast<size_t>(p) : static_cast<size_t>(p / top_k);
    const void* a = Q8 ? static_cast<const void*>(static_cast<const Q8Blk*>(act) + a_off * (K >> 6)) : static_cast<const void*>(static_cast<const float*>(act) + a_off * K);
    const uint8_t* wbase = slab + (DN ? d.dn_off : 2 * I);
    const int base_row = static_cast<int>(blockIdx.x) * 32 + warp * 2;
    dispatch_code(code, [&](auto cc) {
        constexpr int C = decltype(cc)::value;
        const uint32_t* tab = nullptr;
        if constexpr (C == 7) {
            reinterpret_cast<uint4*>(s_tab)[threadIdx.x] = reinterpret_cast<const uint4*>(e8p)[threadIdx.x];
            __syncthreads();
            tab = s_tab;
        } else if constexpr (C == 1) {
            reinterpret_cast<uint4*>(s_tab)[threadIdx.x] = reinterpret_cast<const uint4*>(g_trit_tab)[threadIdx.x];
            __syncthreads();
            tab = s_tab;
        }
        const int nsb = K >> 8;
        const void* ap[1] = {a};
#pragma unroll 1
        for (int ch = 0; ch < 4; ++ch) {
            const int row0 = base_row + ch * 8;
            if (row0 >= rows) break;
            const uint8_t* rp[2] = {
                wbase + static_cast<size_t>(row0) * nsb * sb_bytes(C),
                wbase + static_cast<size_t>(min(row0 + 1, rows - 1)) * nsb * sb_bytes(C)
            };
            float acc[2][1];
            row_dot<C, Q8, 2, 1, kSbUnroll>(rp, nsb, ap, 1, lane, tab, acc);
            if (lane == 0) {
                out[static_cast<size_t>(p) * rows + row0] = acc[0][0];
                if (row0 + 1 < rows) out[static_cast<size_t>(p) * rows + row0 + 1] = acc[1][0];
            }
        }
    });
}

template <bool Q8>
__global__ void k_act(const uint8_t* __restrict__ sec4, const ExpertDesc* __restrict__ desc, int layer_base, const int* __restrict__ idx, const float* __restrict__ gu, int I, float lim, int post_silu,
                      void* __restrict__ out, const uint8_t* const* __restrict__ slab_ptrs) {
    const int p = blockIdx.x, lane = threadIdx.x & 31, b = threadIdx.x >> 5;
    const uint8_t* slab = slab_ptrs ? slab_ptrs[layer_base + idx[p]] : sec4 + desc[layer_base + idx[p]].off;
    if (!slab) return;
    const __half* sxd = reinterpret_cast<const __half*>(slab);
    const float* g = gu + static_cast<size_t>(p) * 2 * I;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int e = b * 128 + lane * 4 + i;
        v[i] = q4_swiglu(g[e], g[I + e], lim, post_silu) / __half2float(sxd[e]);
    }
    dk::fwht128_warp(v, lane);
    if (Q8) dk::q8_store_warp(v, lane, static_cast<Q8Blk*>(out) + (static_cast<size_t>(p) * (I / 64) + b * 2));
    else *reinterpret_cast<float4*>(static_cast<float*>(out) + static_cast<size_t>(p) * I + b * 128 + lane * 4) = make_float4(v[0], v[1], v[2], v[3]);
}

// ---------------------------------------------------------------------------------------------------------------------------------------------- one token, all three stages (opt-in STRATA_Q4_FUSED)
__device__ __forceinline__ int ld_volatile_int(const int* p) { return *reinterpret_cast<const volatile int*>(p); }

template <int C>
__device__ __forceinline__ void ensure_tab(int& kind, uint32_t* s_tab, const uint32_t* e8p, int tid, int nt) {
    constexpr int want = (C == 1) ? 1 : (C == 7) ? 7 : 0;
    if constexpr (want != 0) {
        if (kind != want) {
            __syncthreads();
            fill_tab<C>(s_tab, e8p, tid, nt);
            kind = want;
        }
    }
}

__global__ void __launch_bounds__(256) k_fused(const uint8_t* __restrict__ sec4, const ExpertDesc* __restrict__ desc, int layer_base, const int* __restrict__ idx, int top_k, int D, int I,
                                               const float* __restrict__ act_in, float lim, int post_silu, float* gu, float* __restrict__ ye, int* ctr, const uint8_t* const* __restrict__ slab_ptrs,
                                               const uint32_t* __restrict__ e8p) {
    __shared__ __align__(16) float act_s[1024];
    __shared__ __align__(16) uint32_t s_tab[512];
    __shared__ int s_unit;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nw = blockDim.x >> 5, nt = blockDim.x;
    const int per_unit = nw * kFRB;
    const int rows1 = 2 * I, u1 = (rows1 + per_unit - 1) / per_unit, u2 = (D + per_unit - 1) / per_unit;
    const int n1 = top_k * u1, n2 = top_k * u2;
    int cur = -1, tab_kind = 0;
    for (;;) {
        if (tid == 0) s_unit = atomicAdd(&ctr[0], 1);
        __syncthreads();
        const int u = s_unit;
        __syncthreads();
        if (u >= n1 + n2) break;
        if (u < n1) {
            const int p = u / u1, rbase = ((u % u1) * nw + warp) * kFRB;
            const ExpertDesc d = desc[layer_base + idx[p]];
            const uint8_t* slab = slab_ptrs ? slab_ptrs[layer_base + idx[p]] : sec4 + d.off;
            if (slab) {
                dispatch_code(d.gu_code, [&](auto cc) {
                    constexpr int C = decltype(cc)::value;
                    ensure_tab<C>(tab_kind, s_tab, e8p, tid, nt);
                    const int nsb = D >> 8;
                    const uint8_t* rp[kFRB];
#pragma unroll
                    for (int r = 0; r < kFRB; ++r) rp[r] = slab + 2 * I + static_cast<size_t>(min(rbase + r, rows1 - 1)) * nsb * sb_bytes(C);
                    float acc[kFRB][1];
                    const void* ap[1];
                    ap[0] = act_in;
                    row_dot<C, false, kFRB, 1>(rp, nsb, ap, 1, lane, s_tab, acc);
                    if (lane == 0) {
#pragma unroll
                        for (int r = 0; r < kFRB; ++r)
                            if (rbase + r < rows1) gu[static_cast<size_t>(p) * rows1 + rbase + r] = acc[r][0];
                    }
                });
            }
            __syncthreads();
            if (tid == 0) {
                __threadfence();
                atomicAdd(&ctr[2 + p], 1);
            }
        } else {
            const int v = u - n1, p = v / u2, rbase = ((v % u2) * nw + warp) * kFRB;
            const ExpertDesc d = desc[layer_base + idx[p]];
            const uint8_t* slab = slab_ptrs ? slab_ptrs[layer_base + idx[p]] : sec4 + d.off;
            if (!slab) continue;
            if (cur != p) {
                if (tid == 0) {
                    while (ld_volatile_int(&ctr[2 + p]) < u1) __nanosleep(64);
                    __threadfence();
                }
                __syncthreads();
                if (warp * 128 < I) {
                    const __half* sxd = reinterpret_cast<const __half*>(slab);
                    const float* g = gu + static_cast<size_t>(p) * rows1;
                    float vv[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int e = warp * 128 + lane * 4 + i;
                        vv[i] = q4_swiglu(Q4_LDCG(g + e), Q4_LDCG(g + I + e), lim, post_silu) / __half2float(sxd[e]);
                    }
                    dk::fwht128_warp(vv, lane);
                    *reinterpret_cast<float4*>(act_s + warp * 128 + lane * 4) = make_float4(vv[0], vv[1], vv[2], vv[3]);
                }
                __syncthreads();
                cur = p;
            }
            dispatch_code(d.dn_code, [&](auto cc) {
                constexpr int C = decltype(cc)::value;
                ensure_tab<C>(tab_kind, s_tab, e8p, tid, nt);
                const int nsb = I >> 8;
                const uint8_t* rp[kFRB];
#pragma unroll
                for (int r = 0; r < kFRB; ++r) rp[r] = slab + d.dn_off + static_cast<size_t>(min(rbase + r, D - 1)) * nsb * sb_bytes(C);
                float acc[kFRB][1];
                const void* ap[1];
                ap[0] = act_s;
                row_dot<C, false, kFRB, 1>(rp, nsb, ap, 1, lane, s_tab, acc);
                if (lane == 0) {
#pragma unroll
                    for (int r = 0; r < kFRB; ++r)
                        if (rbase + r < D) ye[static_cast<size_t>(p) * D + rbase + r] = acc[r][0];
                }
            });
        }
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        if (atomicAdd(&ctr[1], 1) == static_cast<int>(gridDim.x) - 1) {
            ctr[0] = 0;
            ctr[1] = 0;
            for (int i = 0; i < top_k; ++i) ctr[2 + i] = 0;
            __threadfence();
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------------------- grouped routing (parallel E<=256 + generic E>256)
__device__ __forceinline__ int scan256_excl(int val, int* wsum, int& total_out) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int inc = val;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int n = __shfl_up_sync(kFull, inc, d);
        if (lane >= d) inc += n;
    }
    if (lane == 31) wsum[warp] = inc;
    __syncthreads();
    if (warp == 0) {
        int w = (lane < 8) ? wsum[lane] : 0;
#pragma unroll
        for (int d = 1; d < 8; d <<= 1) {
            const int n = __shfl_up_sync(kFull, w, d);
            if (lane >= d) w += n;
        }
        if (lane < 8) wsum[lane] = w;
    }
    __syncthreads();
    const int base = (warp > 0) ? wsum[warp - 1] : 0;
    total_out = wsum[7];
    __syncthreads();
    return base + inc - val;
}

// Generic fallback for E > 256: builds perm, tile_e/j (tn), and optional LPT-sorted tn=8 Q8 bucket tiles.
__global__ void __launch_bounds__(1024) k_route(const int* __restrict__ idx, int P, int E, int* perm, int* tile_e, int* tile_j, int* exp_start, int* exp_cnt, int* ntiles, int tn,
                                                int* q8_tile_e, int* q8_tile_off, int* q8_tile_cnt, int* q8_ntiles) {
    extern __shared__ int sm[];
    int* cnt = sm;
    int* cur = sm + E;
    for (int e = threadIdx.x; e < 2 * E; e += blockDim.x) sm[e] = 0;
    __syncthreads();
    for (int p = threadIdx.x; p < P; p += blockDim.x) atomicAdd(&cnt[idx[p]], 1);
    __syncthreads();
    if (threadIdx.x == 0) {
        int run = 0, nt = 0;
        int t3 = 0, t2 = 0, t1 = 0, t0 = 0;
        for (int e = 0; e < E; ++e) {
            const int c = cnt[e];
            exp_start[e] = run;
            exp_cnt[e] = c;
            run += c;
            for (int j = 0; j * tn < c; ++j) {
                tile_e[nt] = e;
                tile_j[nt] = j;
                ++nt;
            }
            if (q8_ntiles && c > 0) {
                const int nf = c >> 3, rem = c & 7;
                t3 += nf + (rem >= 5 ? 1 : 0);
                t2 += (rem >= 3 && rem <= 4) ? 1 : 0;
                t1 += (rem == 2) ? 1 : 0;
                t0 += (rem == 1) ? 1 : 0;
            }
        }
        ntiles[0] = nt;
        if (q8_ntiles) {
            q8_ntiles[0] = t3 + t2 + t1 + t0;
            q8_ntiles[1] = t0;
            q8_ntiles[2] = t1;
            q8_ntiles[3] = t2;
            q8_ntiles[4] = t3;
            int p3 = 0, p2 = t3, p1 = t3 + t2, p0 = t3 + t2 + t1;
            for (int e = 0; e < E; ++e) {
                const int c = cnt[e];
                if (c <= 0) continue;
                const int st = exp_start[e];
                const int nf = c >> 3, rem = c & 7;
                for (int j = 0; j < nf; ++j) {
                    q8_tile_e[p3] = e; q8_tile_off[p3] = st + j * 8; q8_tile_cnt[p3] = 8; ++p3;
                }
                if (rem >= 5) {
                    q8_tile_e[p3] = e; q8_tile_off[p3] = st + nf * 8; q8_tile_cnt[p3] = rem; ++p3;
                } else if (rem >= 3) {
                    q8_tile_e[p2] = e; q8_tile_off[p2] = st + nf * 8; q8_tile_cnt[p2] = rem; ++p2;
                } else if (rem == 2) {
                    q8_tile_e[p1] = e; q8_tile_off[p1] = st + nf * 8; q8_tile_cnt[p1] = 2; ++p1;
                } else if (rem == 1) {
                    q8_tile_e[p0] = e; q8_tile_off[p0] = st + nf * 8; q8_tile_cnt[p0] = 1; ++p0;
                }
            }
        }
    }
    __syncthreads();
    for (int p = threadIdx.x; p < P; p += blockDim.x) {
        const int e = idx[p];
        perm[exp_start[e] + atomicAdd(&cur[e], 1)] = p;
    }
}

// Parallel 256-thread k_route_grouped for E <= 256: builds perm, exp_start, exp_cnt, standard tile_e/j (tn=16),
// AND LPT-sorted tn=8 bucketed tiles (b3=5..8, b2=3..4, b1=2, b0=1) in one ~2 us kernel!
__global__ void __launch_bounds__(256) k_route_grouped(const int* __restrict__ idx, int P, int E, int* perm,
                                                       int* tile_e, int* tile_j, int* exp_start, int* exp_cnt, int* ntiles,
                                                       int* q8_tile_e, int* q8_tile_off, int* q8_tile_cnt, int* q8_ntiles) {
    __shared__ int cnt[256];
    __shared__ int cur[256];
    __shared__ int wsum[8];
    const int tid = threadIdx.x;
    cnt[tid] = 0;
    cur[tid] = 0;
    __syncthreads();
    for (int p = tid; p < P; p += 256) atomicAdd(&cnt[idx[p]], 1);
    __syncthreads();

    const int my_cnt = (tid < E) ? cnt[tid] : 0;
    int dummy_tot = 0;
    const int my_start = scan256_excl(my_cnt, wsum, dummy_tot);
    if (tid < E) {
        exp_start[tid] = my_start;
        exp_cnt[tid] = my_cnt;
    }

    // Standard kGNT=16 tiles (for FP32 k_grouped compatibility)
    const int my_tiles16 = (my_cnt > 0) ? (my_cnt + kGNT - 1) / kGNT : 0;
    int tot16 = 0;
    const int my_toff16 = scan256_excl(my_tiles16, wsum, tot16);
    if (tid == 0) ntiles[0] = tot16;
    for (int j = 0; j < my_tiles16; ++j) {
        tile_e[my_toff16 + j] = tid;
        tile_j[my_toff16 + j] = j;
    }

    // LPT-sorted tn=8 bucketed tiles for lean Q8 verify (5..8 -> 3..4 -> 2 -> 1)
    if (q8_ntiles) {
        const int nf = my_cnt >> 3;
        const int rem = my_cnt & 7;
        const int c3 = nf + (rem >= 5 ? 1 : 0);
        const int c2 = (rem >= 3 && rem <= 4) ? 1 : 0;
        const int c1 = (rem == 2) ? 1 : 0;
        const int c0 = (rem == 1) ? 1 : 0;
        int tot3 = 0, tot2 = 0, tot1 = 0, tot0 = 0;
        const int off3 = scan256_excl(c3, wsum, tot3);
        const int off2 = scan256_excl(c2, wsum, tot2);
        const int off1 = scan256_excl(c1, wsum, tot1);
        const int off0 = scan256_excl(c0, wsum, tot0);
        if (tid == 0) {
            q8_ntiles[0] = tot3 + tot2 + tot1 + tot0;
            q8_ntiles[1] = tot0;
            q8_ntiles[2] = tot1;
            q8_ntiles[3] = tot2;
            q8_ntiles[4] = tot3;
        }
        for (int j = 0; j < nf; ++j) {
            const int dst = off3 + j;
            q8_tile_e[dst] = tid;
            q8_tile_off[dst] = my_start + j * 8;
            q8_tile_cnt[dst] = 8;
        }
        if (rem >= 5) {
            const int dst = off3 + nf;
            q8_tile_e[dst] = tid;
            q8_tile_off[dst] = my_start + nf * 8;
            q8_tile_cnt[dst] = rem;
        } else if (c2) {
            const int dst = tot3 + off2;
            q8_tile_e[dst] = tid;
            q8_tile_off[dst] = my_start + nf * 8;
            q8_tile_cnt[dst] = rem;
        } else if (c1) {
            const int dst = tot3 + tot2 + off1;
            q8_tile_e[dst] = tid;
            q8_tile_off[dst] = my_start + nf * 8;
            q8_tile_cnt[dst] = 2;
        } else if (c0) {
            const int dst = tot3 + tot2 + tot1 + off0;
            q8_tile_e[dst] = tid;
            q8_tile_off[dst] = my_start + nf * 8;
            q8_tile_cnt[dst] = 1;
        }
    }
    __syncthreads();
    for (int p = tid; p < P; p += 256) {
        const int e = idx[p];
        perm[exp_start[e] + atomicAdd(&cur[e], 1)] = p;
    }
}

// Parallel k_route for E <= 256 (prefill): builds perm, exp_start, exp_cnt, tile_e/j, ntiles,
// and optional per-code compacted tile lists (gu 0..8, dn 9..17) + zeroed work-stealing cursors.
__global__ void __launch_bounds__(256) k_route_rdna23(const int* __restrict__ idx, int P, int E, const ExpertDesc* __restrict__ desc, int layer_base,
                                                      const uint8_t* const* __restrict__ slab_ptrs, int* perm, int* tile_e, int* tile_j, int* exp_start,
                                                      int* exp_cnt, int* ntiles, int* code_tile_e, int* code_tile_j, int code_stride,
                                                      int* code_ntiles, int* code_cursor, int tn) {
    __shared__ int cnt[256];
    __shared__ int cur[256];
    __shared__ int wsum[8];
    const int tid = threadIdx.x;
    cnt[tid] = 0;
    cur[tid] = 0;
    __syncthreads();
    for (int p = tid; p < P; p += 256) atomicAdd(&cnt[idx[p]], 1);
    __syncthreads();

    const int my_cnt = (tid < E) ? cnt[tid] : 0;
    int dummy_tot = 0;
    const int my_start = scan256_excl(my_cnt, wsum, dummy_tot);
    if (tid < E) {
        exp_start[tid] = my_start;
        exp_cnt[tid] = my_cnt;
    }

    const bool slab_ok = !slab_ptrs || (tid < E && slab_ptrs[layer_base + tid] != nullptr);
    const int my_tiles = (my_cnt > 0 && slab_ok) ? (my_cnt + tn - 1) / tn : 0;
    int tot_tiles = 0;
    const int my_toff = scan256_excl(my_tiles, wsum, tot_tiles);
    if (tid == 0) ntiles[0] = tot_tiles;
    for (int j = 0; j < my_tiles; ++j) {
        tile_e[my_toff + j] = tid;
        tile_j[my_toff + j] = j;
    }

    if (code_ntiles && desc) {
        const bool active = my_cnt > 0 && slab_ok;
        const ExpertDesc d = (tid < E && active) ? desc[layer_base + tid] : ExpertDesc{};
        const int gc = active ? d.gu_code : 0;
        const int dc = active ? d.dn_code : 0;
        for (int c = 1; c <= 8; ++c) {
            int g_tot = 0;
            const int g_off = scan256_excl(gc == c ? my_tiles : 0, wsum, g_tot);
            if (tid == 0) {
                code_ntiles[c] = g_tot;
                if (code_cursor) code_cursor[c] = 0;
            }
            if (gc == c) {
                for (int j = 0; j < my_tiles; ++j) {
                    code_tile_e[c * code_stride + g_off + j] = tid;
                    code_tile_j[c * code_stride + g_off + j] = j;
                }
            }
            int d_tot = 0;
            const int d_off = scan256_excl(dc == c ? my_tiles : 0, wsum, d_tot);
            if (tid == 0) {
                code_ntiles[9 + c] = d_tot;
                if (code_cursor) code_cursor[9 + c] = 0;
            }
            if (dc == c) {
                for (int j = 0; j < my_tiles; ++j) {
                    code_tile_e[(9 + c) * code_stride + d_off + j] = tid;
                    code_tile_j[(9 + c) * code_stride + d_off + j] = j;
                }
            }
        }
        if (tid == 0) {
            code_ntiles[0] = 0;
            code_ntiles[9] = 0;
            if (code_cursor) {
                code_cursor[0] = 0;
                code_cursor[9] = 0;
            }
        }
    }
    __syncthreads();
    for (int p = tid; p < P; p += 256) {
        const int e = idx[p];
        perm[exp_start[e] + atomicAdd(&cur[e], 1)] = p;
    }
}

// Exact FP32 grouped kernel (and generic Q8 fallback when q8_tile_e is null)
template <bool DN, bool Q8 = false>
__global__ void __launch_bounds__(128) k_grouped(const uint8_t* __restrict__ sec4, const ExpertDesc* __restrict__ desc, int layer_base, const uint8_t* const* __restrict__ slab_ptrs,
                                                 const int* __restrict__ perm, const int* __restrict__ tile_e, const int* __restrict__ tile_j, const int* __restrict__ exp_start,
                                                 const int* __restrict__ exp_cnt, const int* __restrict__ ntiles, int top_k, int rows, int K, int I, const void* __restrict__ act,
                                                 float* __restrict__ out, const uint32_t* __restrict__ e8p) {
    __shared__ __align__(16) uint32_t s_tab[512];
    const int tile = blockIdx.y;
    if (tile >= ntiles[0]) return;
    const int e = tile_e[tile], j = tile_j[tile];
    const int e_glob = layer_base + e;
    const ExpertDesc d = desc[e_glob];
    const uint8_t* slab = slab_ptrs ? slab_ptrs[e_glob] : sec4 + d.off;
    if (!slab) return;
    const int start = exp_start[e] + j * kGNT;
    const int cnt = min(kGNT, exp_cnt[e] - j * kGNT);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const void* ap[kGNT];
    int pp[kGNT];
#pragma unroll
    for (int t = 0; t < kGNT; ++t) {
        pp[t] = t < cnt ? perm[start + t] : perm[start];
        const size_t idx_r = static_cast<size_t>(DN ? pp[t] : pp[t] / top_k);
        if constexpr (Q8) ap[t] = static_cast<const Q8Blk*>(act) + idx_r * static_cast<size_t>(K >> 6);
        else ap[t] = static_cast<const float*>(act) + idx_r * static_cast<size_t>(K);
    }
    const int code = DN ? d.dn_code : d.gu_code;
    const uint8_t* wbase = slab + (DN ? d.dn_off : 2 * I);
    const int row0 = (blockIdx.x * 4 + warp) * kGRB;
    dispatch_code(code, [&](auto cc) {
        constexpr int C = decltype(cc)::value;
        fill_tab<C>(s_tab, e8p, threadIdx.x, blockDim.x);
        const int nsb = K >> 8;
        const uint8_t* rp[kGRB];
#pragma unroll
        for (int r = 0; r < kGRB; ++r) rp[r] = wbase + static_cast<size_t>(min(row0 + r, rows - 1)) * nsb * sb_bytes(C);
        float acc[kGRB][kGNT];
        row_dot<C, Q8, kGRB, kGNT>(rp, nsb, ap, cnt, lane, s_tab, acc);
        if (lane == 0) {
#pragma unroll
            for (int r = 0; r < kGRB; ++r)
                if (row0 + r < rows)
#pragma unroll
                    for (int t = 0; t < kGNT; ++t)
                        if (t < cnt) out[static_cast<size_t>(pp[t]) * rows + row0 + r] = acc[r][t];
        }
    });
}

// ---------------------------------------------------------------------------------------------------------------------------------------------- FP16 WMMA fallback (STRATA_Q4_PF_I8=0)
constexpr int kTcM = 64, kTcLd = 72, kTcCl = kTcM + 4;
constexpr int tc_nterms(int mode) { return (mode & 4) ? 1 : (mode & 1) ? 3 : 2; }
template <int C>
constexpr size_t tc_smem_bytes(int mode, int tn) {
    return kTcM * kTcLd * 2 + static_cast<size_t>(tc_nterms(mode)) * tn * kTcLd * 2 + ((C == 1 || C == 7) ? 2048 : 0) + tn * 4;
}

template <int MODE>
__global__ void __launch_bounds__(256) k_split_act(const float* __restrict__ x, size_t n_groups, __half* __restrict__ xh, __half* __restrict__ xl, __half* __restrict__ xm, float* __restrict__ isc_out) {
    const size_t gi = static_cast<size_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (gi >= n_groups) return;
    const int lane = threadIdx.x & 31;
    const float2 v = *reinterpret_cast<const float2*>(x + gi * 64 + lane * 2);
    float am = fmaxf(fabsf(v.x), fabsf(v.y));
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) am = fmaxf(am, __shfl_xor_sync(kFull, am, off));
    float sc, isc;
    dk::group_pow2(am, sc, isc);
    uint2 hi, mid, lo;
    dk::split_x4<(MODE & 1) != 0>(make_float4(v.x * sc, v.y * sc, 0.0f, 0.0f), hi, mid, lo);
    *reinterpret_cast<uint32_t*>(xh + gi * 64 + lane * 2) = hi.x;
    if (!(MODE & 4)) *reinterpret_cast<uint32_t*>(xl + gi * 64 + lane * 2) = lo.x;
    if (MODE & 1) *reinterpret_cast<uint32_t*>(xm + gi * 64 + lane * 2) = mid.x;
    if (lane == 0) isc_out[gi] = isc;
}

template <int C, bool DN, int MODE, int TN>
__device__ __forceinline__ void tc_body(uint8_t* smem, const uint8_t* wbase, int rows, int K, int sb0, int sb1, const int* pairs, int tok0, int nt, int top_k, const __half* __restrict__ xh,
                                        const __half* __restrict__ xl, const __half* __restrict__ xm, const float* __restrict__ xs, float* __restrict__ out, int out_stride, const uint32_t* __restrict__ e8p) {
    constexpr int NQ = TN / 16, SBB = sb_bytes(C);
    auto pair_of = [&](int tk) { return pairs ? pairs[tk] : tok0 + tk; };
    __half* Ws = reinterpret_cast<__half*>(smem);
    __half* Xh = Ws + kTcM * kTcLd;
    __half* Xl = Xh + TN * kTcLd;
    __half* Xm = Xl + ((MODE & 4) ? 0 : TN * kTcLd);
    uint32_t* s_tab = reinterpret_cast<uint32_t*>(Xm + ((MODE & 1) ? TN * kTcLd : 0));
    float* Sx = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(s_tab) + ((C == 1 || C == 7) ? 2048 : 0));
    float* Cb = reinterpret_cast<float*>(smem);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int row0 = blockIdx.x * kTcM;
    const int nsb = K >> 8, ngr = K >> 6;
    const int wr = tid >> 1;
    const int grow = row0 + wr < rows ? row0 + wr : row0;
    const uint8_t* wrow = wbase + static_cast<size_t>(grow) * nsb * SBB;
    const int xc8 = (tid & 7) * 8, xr0 = tid >> 3;
    int xrow[NQ];
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        const int tk = xr0 + 16 * q;
        xrow[q] = tk < nt ? (DN ? pair_of(tk) : pair_of(tk) / top_k) : -1;
    }
    const int sxrow = tid < nt ? (DN ? pair_of(tid) : pair_of(tid) / top_k) : -1;
    fill_tab<C>(s_tab, e8p, tid, 128);
    int arow[8];
    bool aok[8];
    const uint8_t* abase[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        arow[i] = warp * 16 + dk::wmma_row_of(i, lane);
        aok[i] = row0 + arow[i] < rows;
        abase[i] = wbase + static_cast<size_t>(aok[i] ? row0 + arow[i] : row0) * nsb * SBB;
    }
    float tot[NQ][8];
#pragma unroll
    for (int q = 0; q < NQ; ++q)
#pragma unroll
        for (int i = 0; i < 8; ++i) tot[q][i] = 0.0f;
    uint4 rh[NQ], rl[NQ], rm[NQ];
    float rs = 1.0f;
    auto fetch_x = [&](int gi) {
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            if (xrow[q] >= 0) {
                const size_t o = static_cast<size_t>(xrow[q]) * K + static_cast<size_t>(gi) * 64 + xc8;
                rh[q] = *reinterpret_cast<const uint4*>(xh + o);
                if (!(MODE & 4)) rl[q] = *reinterpret_cast<const uint4*>(xl + o);
                if (MODE & 1) rm[q] = *reinterpret_cast<const uint4*>(xm + o);
            }
        }
        if (tid < TN) rs = sxrow >= 0 ? xs[static_cast<size_t>(sxrow) * ngr + gi] : 1.0f;
    };
    auto store_x = [&]() {
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            if (xrow[q] >= 0) {
                const int tk = xr0 + 16 * q;
                *reinterpret_cast<uint4*>(Xh + tk * kTcLd + xc8) = rh[q];
                if (!(MODE & 4)) *reinterpret_cast<uint4*>(Xl + tk * kTcLd + xc8) = rl[q];
                if (MODE & 1) *reinterpret_cast<uint4*>(Xm + tk * kTcLd + xc8) = rm[q];
            }
        }
        if (tid < TN) Sx[tid] = rs;
    };
    fetch_x(sb0 * 4);
    store_x();
    constexpr float kHalfScale = code_signed(C) ? 1.0f : 0.5f;
    for (int sb = sb0; sb < sb1; ++sb) {
        const uint8_t* blk = wrow + static_cast<size_t>(sb) * SBB;
        float Dh[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) Dh[i] = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16(abase[i] + static_cast<size_t>(sb) * SBB))));
#pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            const int gi = sb * 4 + g;
            if (gi + 1 < sb1 * 4) fetch_x(gi + 1);
            uint4* wd = reinterpret_cast<uint4*>(Ws + wr * kTcLd + (tid & 1) * 32);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint32_t w0, w1;
                unpack8<C>(blk, g * 8 + (tid & 1) * 4 + c, s_tab, w0, w1);
                const uint32_t w[2] = {w0, w1};
                wd[c] = dk::decode8_int<code_signed(C) ? 8 : C>(w);
            }
            __syncthreads();
            dk::wacc_t cg[NQ];
#pragma unroll
            for (int q = 0; q < NQ; ++q) cg[q] = dk::wacc_t{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int k16 = 0; k16 < 4; ++k16) {
                const dk::wfrag_t a = dk::wmma_load(Ws + (warp * 16 + (lane & 15)) * kTcLd + k16 * 16, lane);
#pragma unroll
                for (int q = 0; q < NQ; ++q) {
                    if (q * 16 < nt) {
                        const int off = (q * 16 + (lane & 15)) * kTcLd + k16 * 16;
                        cg[q] = dk::wmma_f16(a, dk::wmma_load(Xh + off, lane), cg[q]);
                        if (MODE & 1) cg[q] = dk::wmma_f16(a, dk::wmma_load(Xm + off, lane), cg[q]);
                        if (!(MODE & 4)) cg[q] = dk::wmma_f16(a, dk::wmma_load(Xl + off, lane), cg[q]);
                    }
                }
            }
            float eff[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) eff[i] = aok[i] ? Dh[i] * (static_cast<float>(abase[i][static_cast<size_t>(sb) * SBB + 2 + g]) / 255.0f) * kHalfScale : 0.0f;
#pragma unroll
            for (int q = 0; q < NQ; ++q) {
                const float c0 = Sx[q * 16 + (lane & 15)];
#pragma unroll
                for (int i = 0; i < 8; ++i) tot[q][i] += (eff[i] * c0) * cg[q][i];
            }
            __syncthreads();
            if (gi + 1 < sb1 * 4) store_x();
        }
    }
#pragma unroll
    for (int q = 0; q < NQ; ++q)
#pragma unroll
        for (int i = 0; i < 8; ++i) Cb[(q * 16 + (lane & 15)) * kTcCl + arow[i]] = tot[q][i];
    __syncthreads();
    for (int i = tid; i < TN * kTcM; i += 128) {
        const int c = i / kTcM, r = i % kTcM;
        if (c < nt && row0 + r < rows) out[static_cast<size_t>(pair_of(c)) * out_stride + row0 + r] = Cb[c * kTcCl + r];
    }
}

template <int C, bool DN, int MODE, int TN>
__global__ void __launch_bounds__(128) k_tc(const uint8_t* __restrict__ sec4, const ExpertDesc* __restrict__ desc, int layer_base, const uint8_t* const* __restrict__ slab_ptrs, const int* __restrict__ perm,
                                            const int* __restrict__ tile_e, const int* __restrict__ tile_j, const int* __restrict__ exp_start, const int* __restrict__ exp_cnt,
                                            const int* __restrict__ ntiles, int top_k, int rows, int K, int I, const __half* __restrict__ xh, const __half* __restrict__ xl, const __half* __restrict__ xm,
                                            const float* __restrict__ xs, float* __restrict__ out, const uint32_t* __restrict__ e8p) {
    extern __shared__ __align__(128) uint8_t smem[];
    const int tile = blockIdx.y;
    if (tile >= ntiles[0]) return;
    const int e = tile_e[tile], j = tile_j[tile];
    const ExpertDesc d = desc[layer_base + e];
    if ((DN ? d.dn_code : d.gu_code) != C) return;
    const uint8_t* slab = slab_ptrs ? slab_ptrs[layer_base + e] : sec4 + d.off;
    if (!slab) return;
    const int first = exp_start[e] + j * TN, nt = min(TN, exp_cnt[e] - j * TN);
    tc_body<C, DN, MODE, TN>(smem, slab + (DN ? d.dn_off : 2 * I), rows, K, 0, K >> 8, perm + first, 0, nt, top_k, xh, xl, xm, xs, out, rows, e8p);
}

// Forward declaration needed by q4_moe_halo.inc
const uint32_t* e8p_dev();

#include "q4_moe_i8_dev.inc"      // Wave32 INT8 WMMA helpers + fallback LDS tile
#include "q4_moe_i8_direct.inc"   // LDS-shared B-tile & 128x128 A+B dense WMMA + compacted persistent MoE WMMA
#include "q4_moe_halo.inc"        // Lean grouped Q8 v_dot4 verify MoE + small-row S8_K + fused FWHT-split

// ---------------------------------------------------------------------------------------------------------------------------------------------- utilities & debug
template <bool FWHT>
__global__ void k_quant_q8(const float* __restrict__ x, Q8Blk* __restrict__ out, int n128) {
    const int blk = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (blk >= n128) return;
    const float4 f = *reinterpret_cast<const float4*>(x + static_cast<size_t>(blk) * 128 + lane * 4);
    float v[4] = {f.x, f.y, f.z, f.w};
    if (FWHT) dk::fwht128_warp(v, lane);
    dk::q8_store_warp(v, lane, out + static_cast<size_t>(blk) * 2);
}

__global__ void k_fwht128(const float* __restrict__ x, float* __restrict__ y, int n128) {
    const int blk = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (blk >= n128) return;
    const float4 f = *reinterpret_cast<const float4*>(x + static_cast<size_t>(blk) * 128 + lane * 4);
    float v[4] = {f.x, f.y, f.z, f.w};
    dk::fwht128_warp(v, lane);
    *reinterpret_cast<float4*>(y + static_cast<size_t>(blk) * 128 + lane * 4) = make_float4(v[0], v[1], v[2], v[3]);
}

__global__ void __launch_bounds__(32) k_debug_decode(int code, const uint8_t* __restrict__ blocks, float* __restrict__ out, const uint32_t* __restrict__ e8p) {
    __shared__ __align__(16) uint32_t s_tab[512];
    const int lane = threadIdx.x;
    dispatch_code(code, [&](auto cc) {
        constexpr int C = decltype(cc)::value;
        fill_tab<C>(s_tab, e8p, lane, 32);
        const uint8_t* blk = blocks + static_cast<size_t>(blockIdx.x) * sb_bytes(C);
        const float D = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16(blk))));
        const float eff = D * div255(blk[2 + (lane >> 3)]);
        uint32_t w0, w1;
        unpack8<C>(blk, lane, s_tab, w0, w1);
#pragma unroll
        for (int j = 0; j < 8; ++j) out[static_cast<size_t>(blockIdx.x) * 256 + lane * 8 + j] = qval<C>(qprep<C>(j < 4 ? w0 : w1), j & 3) * eff;
    });
}

__global__ void k_div255(float* out) { out[threadIdx.x] = div255(threadIdx.x); }

template <bool Q8>
__global__ void __launch_bounds__(128) k_debug_dot(int code, const uint8_t* __restrict__ W, int rows, int K, const void* __restrict__ act, float* __restrict__ out, const uint32_t* __restrict__ e8p) {
    __shared__ __align__(16) uint32_t s_tab[512];
    const int lane = threadIdx.x & 31, row = blockIdx.x * 4 + (threadIdx.x >> 5);
    dispatch_code(code, [&](auto cc) {
        constexpr int C = decltype(cc)::value;
        fill_tab<C>(s_tab, e8p, threadIdx.x, blockDim.x);
        const int nsb = K >> 8;
        const uint8_t* rp[1] = {W + static_cast<size_t>(min(row, rows - 1)) * nsb * sb_bytes(C)};
        float acc[1][1];
        const void* ap[1] = {act};
        row_dot<C, Q8, 1, 1>(rp, nsb, ap, 1, lane, s_tab, acc);
        if (lane == 0 && row < rows) out[row] = acc[0][0];
    });
}

// ---------------------------------------------------------------------------------------------------------------------------------------------- host side: static device E8P/trit tables (0 cudaMalloc)
std::mutex g_mu;
const uint32_t* g_e8p_dev[64] = {};

const uint32_t* e8p_dev() {
    int dev = 0;
    cudaGetDevice(&dev);
    const uint32_t* p = g_e8p_dev[dev & 63];
    if (!p) {
        moe_init(dev);
        p = g_e8p_dev[dev & 63];
    }
    return p;
}

}  // namespace

bool moe_set_e8p_table(const uint8_t* host_2048) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    std::lock_guard<std::mutex> lk(g_mu);
    void* sym_addr = nullptr;
    if (hipGetSymbolAddress(&sym_addr, HIP_SYMBOL(g_e8p_tab)) != hipSuccess || !sym_addr) return false;
    uint32_t trit_host[512] = {};
    for (int b = 0; b < 243; ++b) {
        int x = b;
        uint32_t lo = 0;
        for (int j = 0; j < 4; ++j) {
            lo |= static_cast<uint32_t>((x % 3 - 1) & 0xFF) << (8 * j);
            x /= 3;
        }
        trit_host[2 * b] = lo;
        trit_host[2 * b + 1] = static_cast<uint32_t>((x % 3 - 1) & 0xFF);
    }
    const bool ok = cudaMemcpyToSymbol(g_e8p_tab, host_2048, 2048) == cudaSuccess &&
                    cudaMemcpyToSymbol(g_trit_tab, trit_host, 2048) == cudaSuccess;
    if (ok) g_e8p_dev[dev & 63] = static_cast<const uint32_t*>(sym_addr);
    return ok;
}

bool moe_init(int device) {
    int cur = 0;
    if (cudaGetDevice(&cur) != cudaSuccess) return false;
    if (device >= 0 && device != cur && cudaSetDevice(device) != cudaSuccess) return false;
    uint8_t tab[2048];
    build_e8p_codebook(tab);
    bool ok = true;
    int dev = 0;
    cudaGetDevice(&dev);
    {
        std::lock_guard<std::mutex> lk(g_mu);
        ok = g_e8p_dev[dev & 63] != nullptr;
    }
    if (!ok) ok = moe_set_e8p_table(tab);
    if (device >= 0 && device != cur) cudaSetDevice(cur);
    return ok;
}

const uint32_t* moe_e8p_table_dev(int device) {
    int dev = device;
    if (dev < 0) {
        if (cudaGetDevice(&dev) != cudaSuccess) return nullptr;
    }
    const uint32_t* p = g_e8p_dev[dev & 63];
    if (!p) {
        moe_init(dev);
        p = g_e8p_dev[dev & 63];
    }
    return p;
}

void fwht128(const float* x, float* y, int M, int K, cudaStream_t s) {
    const int n128 = M * (K / 128);
    k_fwht128<<<(n128 + 3) / 4, 128, 0, s>>>(x, y, n128);
}

void quant_q8(const float* x, Q8Blk* out, int M, int K, bool fwht, cudaStream_t s) {
    const int n128 = M * (K / 128);
    if (fwht) k_quant_q8<true><<<(n128 + 3) / 4, 128, 0, s>>>(x, out, n128);
    else k_quant_q8<false><<<(n128 + 3) / 4, 128, 0, s>>>(x, out, n128);
}

void moe_gu(const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const int* idx, int N, int top_k, int E, int D, int I, const void* act, bool act_q8, float* gu, cudaStream_t s,
            const uint8_t* const* slab_ptrs) {
    (void) E;
    if (halo_q4_is_gfx1103()) {
        const dim3 grid4((2 * I + 31) / 32, N * top_k);
        if (act_q8) k_gemv_ch4<false, true><<<grid4, 128, 0, s>>>(sec4, desc, layer_base, idx, top_k, 2 * I, D, I, act, gu, slab_ptrs, e8p_dev());
        else k_gemv_ch4<false, false><<<grid4, 128, 0, s>>>(sec4, desc, layer_base, idx, top_k, 2 * I, D, I, act, gu, slab_ptrs, e8p_dev());
        return;
    }
    const dim3 grid((2 * I + 4 * kRB - 1) / (4 * kRB), N * top_k);
    if (act_q8) k_gemv<false, true><<<grid, 128, 0, s>>>(sec4, desc, layer_base, idx, top_k, 2 * I, D, I, act, gu, slab_ptrs, e8p_dev());
    else k_gemv<false, false><<<grid, 128, 0, s>>>(sec4, desc, layer_base, idx, top_k, 2 * I, D, I, act, gu, slab_ptrs, e8p_dev());
}

void moe_act(const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const int* idx, const float* gu, int N, int top_k, int I, float lim, bool post_silu, void* out, bool out_q8,
             cudaStream_t s, const uint8_t* const* slab_ptrs) {
    if (out_q8) k_act<true><<<N * top_k, (I / 128) * 32, 0, s>>>(sec4, desc, layer_base, idx, gu, I, lim, post_silu ? 1 : 0, out, slab_ptrs);
    else k_act<false><<<N * top_k, (I / 128) * 32, 0, s>>>(sec4, desc, layer_base, idx, gu, I, lim, post_silu ? 1 : 0, out, slab_ptrs);
}

void moe_dn(const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const int* idx, int N, int top_k, int E, int D, int I, const void* act, bool act_q8, float* ye, cudaStream_t s,
            const uint8_t* const* slab_ptrs) {
    (void) E;
    if (halo_q4_is_gfx1103()) {
        const dim3 grid4((D + 31) / 32, N * top_k);
        if (act_q8) k_gemv_ch4<true, true><<<grid4, 128, 0, s>>>(sec4, desc, layer_base, idx, top_k, D, I, I, act, ye, slab_ptrs, e8p_dev());
        else k_gemv_ch4<true, false><<<grid4, 128, 0, s>>>(sec4, desc, layer_base, idx, top_k, D, I, I, act, ye, slab_ptrs, e8p_dev());
        return;
    }
    const dim3 grid((D + 4 * kRB - 1) / (4 * kRB), N * top_k);
    if (act_q8) k_gemv<true, true><<<grid, 128, 0, s>>>(sec4, desc, layer_base, idx, top_k, D, I, I, act, ye, slab_ptrs, e8p_dev());
    else k_gemv<true, false><<<grid, 128, 0, s>>>(sec4, desc, layer_base, idx, top_k, D, I, I, act, ye, slab_ptrs, e8p_dev());
}

bool moe_experts_fused_ok(int top_k, int D, int I) { return top_k == 8 && I >= 128 && I <= 1024 && (I % 128) == 0 && (D & 255) == 0 && (I & 255) == 0; }

void moe_experts_fused(const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const int* idx, int top_k, int D, int I, const float* act_in, float lim, bool post_silu, float* gu, float* ye, int* ctr,
                       const uint8_t* const* slab_ptrs, cudaStream_t s) {
    static std::atomic<int> sms[64];
    int dev = 0;
    cudaGetDevice(&dev);
    int n = sms[dev & 63].load();
    if (n == 0) {
        cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
        sms[dev & 63].store(n);
    }
    const int nw = I / 128, per_unit = nw * kFRB;
    const int units = top_k * ((2 * I + per_unit - 1) / per_unit) + top_k * ((D + per_unit - 1) / per_unit);
    static const int mult = std::getenv("Q4_FUSED_BLK") ? std::atoi(std::getenv("Q4_FUSED_BLK")) : 4;
    const int blocks = std::min(units, mult * n);
    k_fused<<<blocks, nw * 32, 0, s>>>(sec4, desc, layer_base, idx, top_k, D, I, act_in, lim, post_silu ? 1 : 0, gu, ye, ctr, slab_ptrs, e8p_dev());
}

bool grouped_alloc(GroupWork& w, int max_pairs, int n_exp, size_t max_x_elems) {
    grouped_free(w);
    w.max_pairs = max_pairs;
    w.n_exp = n_exp;
    w.max_tiles = max_pairs / 8 + n_exp + 1;   // covers tn=8 (Q8 verify) and tn=16/32/64 (prefill)
    w.code_stride = w.max_tiles;

    // Pack all routing + compacted per-code + Q8 bucket metadata into ONE 256B-aligned StaticPool::Scratch slice.
    const size_t sz_perm = moe_align256(static_cast<size_t>(max_pairs) * sizeof(int));
    const size_t sz_tile = moe_align256(static_cast<size_t>(w.max_tiles) * sizeof(int));
    const size_t sz_exp  = moe_align256(static_cast<size_t>(n_exp) * sizeof(int));
    const size_t sz_hdr  = 256u;   // ntiles[16], code_ntiles[18], code_cursor[18], q8_ntiles[8]
    const size_t sz_ct   = moe_align256(static_cast<size_t>(18) * w.code_stride * sizeof(int));
    const size_t route_total = sz_perm + sz_tile * 5u + sz_exp * 2u + sz_hdr + sz_ct * 2u;

    bool route_fp = false;
    uint8_t* rbase = static_cast<uint8_t*>(moe_scratch_alloc(route_total, "moe_group_route", route_fp));
    if (!rbase) return false;
    w.route_slab = rbase;
    w.route_from_pool = route_fp;

    size_t off = 0;
    auto take_i = [&](size_t bytes) -> int* {
        int* p = reinterpret_cast<int*>(rbase + off);
        off += bytes;
        return p;
    };
    w.perm        = take_i(sz_perm);
    w.tile_e      = take_i(sz_tile);
    w.tile_j      = take_i(sz_tile);
    w.q8_tile_e   = take_i(sz_tile);
    w.q8_tile_off = take_i(sz_tile);
    w.q8_tile_cnt = take_i(sz_tile);
    w.exp_start   = take_i(sz_exp);
    w.exp_cnt     = take_i(sz_exp);
    w.code_tile_e = take_i(sz_ct);
    w.code_tile_j = take_i(sz_ct);
    int* hdr      = take_i(sz_hdr);
    w.ntiles      = hdr;
    w.code_ntiles = hdr + 16;
    w.code_cursor = hdr + 34;
    w.q8_ntiles   = hdr + 52;

    // Pre-allocate INT8 pre-split activation buffers (xh, xl, xs) before pool.seal().
    // Default max_x_elems = max_pairs * 512 covers Qwen4-35B-A3B (max(M*D, M*top_k*I_moe) = M*4096 = max_pairs*512).
    const size_t eff_x_elems = (max_x_elems > 0) ? max_x_elems : static_cast<size_t>(max_pairs) * 512u;
    if (eff_x_elems > 0 && !group_alloc_act(w, eff_x_elems, /*fp16=*/false, /*want_mid=*/false)) {
        grouped_free(w);
        return false;
    }

    // Pre-allocate Q8_1 scratch buffer (zero-alloc replacement for halo_q8_quant in float grouped_gu/dn & hybrid prefill).
    const size_t q8_blks = eff_x_elems / 64u;
    if (q8_blks > 0) {
        bool q8_fp = false;
        w.q8_buf = static_cast<Q8Blk*>(moe_scratch_alloc(q8_blks * sizeof(Q8Blk), "moe_group_q8", q8_fp));
        if (!w.q8_buf) {
            grouped_free(w);
            return false;
        }
        w.q8_cap = q8_blks;
        w.q8_from_pool = q8_fp;
    }

    // Safety net: if dense_reserve() was not called yet before pool.seal(), auto-reserve dense WMMA workspace now
    // (covers Qwen4 max dense input hc_down: M * 8192 = max_pairs * 1024 when top_k=8).
    if (!global_pool().active() || !global_pool().sealed()) {
        const size_t auto_dense_elems = std::max(eff_x_elems * 2u, static_cast<size_t>(max_pairs) * 1024u);
        (void) dense_reserve(auto_dense_elems, 4ULL << 20, 1);
    }
    return true;
}

void grouped_free(GroupWork& w) {
    moe_scratch_free(w.route_slab, w.route_from_pool);
    moe_scratch_free(w.act_slab, w.act_from_pool);
    moe_scratch_free(w.q8_buf, w.q8_from_pool);
    w = GroupWork{};
}

void grouped_route(const GroupWork& w, const int* idx, int P, cudaStream_t s) {
    if (w.n_exp <= 256) {
        k_route_grouped<<<1, 256, 0, s>>>(idx, P, w.n_exp, w.perm, w.tile_e, w.tile_j, w.exp_start, w.exp_cnt, w.ntiles,
                                          w.q8_tile_e, w.q8_tile_off, w.q8_tile_cnt, w.q8_ntiles);
    } else {
        k_route<<<1, 1024, sizeof(int) * 2 * w.n_exp, s>>>(idx, P, w.n_exp, w.perm, w.tile_e, w.tile_j, w.exp_start, w.exp_cnt, w.ntiles, kGNT,
                                                           w.q8_tile_e, w.q8_tile_off, w.q8_tile_cnt, w.q8_ntiles);
    }
}

void grouped_gu(const GroupWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int D, int I, const float* x, float* gu,
                cudaStream_t s) {
    static const bool bucket_moe = halo_q4_env_sub("STRATA_HALO_Q4_BUCKET_MOE", true);
    const size_t n_rows = static_cast<size_t>(P / top_k);
    const size_t q8_need = n_rows * static_cast<size_t>(D >> 6);
    if (bucket_moe && halo_q4_fast() && w.q8_buf && q8_need <= w.q8_cap && w.q8_tile_e) {
        strata::q4lite::gpu::quant_q8(x, w.q8_buf, static_cast<int>(n_rows), D, false, s);
        launch_grouped_q8_gfx11<false>(w, sec4, desc, layer_base, slab_ptrs, P, top_k, 2 * I, D, I, w.q8_buf, gu, s);
        return;
    }
    const int max_tiles = std::min(w.max_tiles, std::min(P, P / kGNT + w.n_exp + 1));
    const dim3 grid((2 * I + 4 * kGRB - 1) / (4 * kGRB), max_tiles);
    k_grouped<false, false><<<grid, 128, 0, s>>>(sec4, desc, layer_base, slab_ptrs, w.perm, w.tile_e, w.tile_j, w.exp_start, w.exp_cnt, w.ntiles, top_k, 2 * I, D, I, x, gu, e8p_dev());
}

void grouped_dn(const GroupWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int D, int I, const float* act, float* ye,
                cudaStream_t s) {
    static const bool bucket_moe = halo_q4_env_sub("STRATA_HALO_Q4_BUCKET_MOE", true);
    const size_t q8_need = static_cast<size_t>(P) * static_cast<size_t>(I >> 6);
    if (bucket_moe && halo_q4_fast() && w.q8_buf && q8_need <= w.q8_cap && w.q8_tile_e) {
        strata::q4lite::gpu::quant_q8(act, w.q8_buf, P, I, false, s);
        launch_grouped_q8_gfx11<true>(w, sec4, desc, layer_base, slab_ptrs, P, top_k, D, I, I, w.q8_buf, ye, s);
        return;
    }
    const int max_tiles = std::min(w.max_tiles, std::min(P, P / kGNT + w.n_exp + 1));
    const dim3 grid((D + 4 * kGRB - 1) / (4 * kGRB), max_tiles);
    k_grouped<true, false><<<grid, 128, 0, s>>>(sec4, desc, layer_base, slab_ptrs, w.perm, w.tile_e, w.tile_j, w.exp_start, w.exp_cnt, w.ntiles, top_k, D, I, I, act, ye, e8p_dev());
}

void grouped_gu_q8(const GroupWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int D, int I, const Q8Blk* x, float* gu,
                   cudaStream_t s) {
    if (w.q8_tile_e && w.q8_ntiles) {
        launch_grouped_q8_gfx11<false>(w, sec4, desc, layer_base, slab_ptrs, P, top_k, 2 * I, D, I, x, gu, s);
        return;
    }
    const int max_tiles = std::min(w.max_tiles, std::min(P, P / kGNT + w.n_exp + 1));
    const dim3 grid((2 * I + 4 * kGRB - 1) / (4 * kGRB), max_tiles);
    k_grouped<false, true><<<grid, 128, 0, s>>>(sec4, desc, layer_base, slab_ptrs, w.perm, w.tile_e, w.tile_j, w.exp_start, w.exp_cnt, w.ntiles, top_k, 2 * I, D, I, x, gu, e8p_dev());
}

void grouped_dn_q8(const GroupWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int D, int I, const Q8Blk* act, float* ye,
                   cudaStream_t s) {
    if (w.q8_tile_e && w.q8_ntiles) {
        launch_grouped_q8_gfx11<true>(w, sec4, desc, layer_base, slab_ptrs, P, top_k, D, I, I, act, ye, s);
        return;
    }
    const int max_tiles = std::min(w.max_tiles, std::min(P, P / kGNT + w.n_exp + 1));
    const dim3 grid((D + 4 * kGRB - 1) / (4 * kGRB), max_tiles);
    k_grouped<true, true><<<grid, 128, 0, s>>>(sec4, desc, layer_base, slab_ptrs, w.perm, w.tile_e, w.tile_j, w.exp_start, w.exp_cnt, w.ntiles, top_k, D, I, I, act, ye, e8p_dev());
}

// ---------------------------------------------------------------------------------------------------------------------------------------------- host side of the tensor-core grouped kernels
namespace {
struct TcArgs {
    const GroupWork* w;
    const uint8_t* sec4;
    const ExpertDesc* desc;
    int layer_base;
    const uint8_t* const* slab_ptrs;
    int P, top_k, rows, K, I;
    float* out;
    unsigned mask;
    cudaStream_t s;
};

template <bool DN, int MODE, int TN, int C>
void tc_run(const TcArgs& a) {
    const size_t smem = tc_smem_bytes<C>(MODE, TN);
    const GroupWork& w = *a.w;
    const int max_tiles = std::min(w.max_tiles, a.P / TN + w.n_exp + 1);
    const dim3 grid((a.rows + kTcM - 1) / kTcM, max_tiles);
    k_tc<C, DN, MODE, TN><<<grid, 128, smem, a.s>>>(a.sec4, a.desc, a.layer_base, a.slab_ptrs, w.perm, w.tile_e, w.tile_j, w.exp_start, w.exp_cnt, w.ntiles, a.top_k, a.rows, a.K, a.I, w.xh, w.xl, w.xm, w.xs, a.out, e8p_dev());
}
template <bool DN, int MODE, int TN>
void tc_codes(const TcArgs& a) {
    if (a.mask & (1u << 1)) tc_run<DN, MODE, TN, 1>(a);
    if (a.mask & (1u << 2)) tc_run<DN, MODE, TN, 2>(a);
    if (a.mask & (1u << 3)) tc_run<DN, MODE, TN, 3>(a);
    if (a.mask & (1u << 4)) tc_run<DN, MODE, TN, 4>(a);
    if (a.mask & (1u << 5)) tc_run<DN, MODE, TN, 5>(a);
    if (a.mask & (1u << 6)) tc_run<DN, MODE, TN, 6>(a);
    if (a.mask & (1u << 7)) tc_run<DN, MODE, TN, 7>(a);
    if (a.mask & (1u << 8)) tc_run<DN, MODE, TN, 8>(a);
}
template <bool DN, int MODE>
void tc_tn(const TcArgs& a) {
    switch (a.w->tn) {
    case 64: tc_codes<DN, MODE, 64>(a); break;
    case 32: tc_codes<DN, MODE, 32>(a); break;
    default: tc_codes<DN, MODE, 16>(a); break;
    }
}
template <bool DN>
void tc_mode(int mode, const TcArgs& a) {
    switch (mode) {
    case 1: tc_tn<DN, 1>(a); break;
    case 4: tc_tn<DN, 4>(a); break;
    default: tc_tn<DN, 0>(a); break;
    }
}

bool tc_split(GroupWork& w, const float* x, size_t n_rows, int K, int mode, cudaStream_t s) {
    const size_t elems = n_rows * static_cast<size_t>(K);
    const bool want_mid = (mode & 1) != 0;
    if (!group_alloc_act(w, elems, /*fp16=*/true, want_mid)) return false;
    const size_t n_groups = elems / 64;
    const unsigned blocks = static_cast<unsigned>((n_groups + 7) / 8);
    if (mode & 1) k_split_act<1><<<blocks, 256, 0, s>>>(x, n_groups, w.xh, w.xl, w.xm, w.xs);
    else if (mode & 4) k_split_act<4><<<blocks, 256, 0, s>>>(x, n_groups, w.xh, w.xl, w.xm, w.xs);
    else k_split_act<0><<<blocks, 256, 0, s>>>(x, n_groups, w.xh, w.xl, w.xm, w.xs);
    return true;
}

#include "q4_moe_i8_host.inc"

bool tc_go(bool dn, GroupWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int D, int I, const float* x, float* out, int mode,
           unsigned mask, cudaStream_t s) {
    if (w.tn == 0) return false;
    int dev = 0;
    cudaGetDevice(&dev);
    if (g_pf_i8_moe > 0 && tc8_available(dev)) {
        const int ns_moe = tc8_ns(g_pf_i8_moe);
        return tc8_go(dn, w, sec4, desc, layer_base, slab_ptrs, P, top_k, D, I, x, out, ns_moe, mask, s);
    }
    const int K = dn ? I : D;
    if (!tc_split(w, x, dn ? static_cast<size_t>(P) : static_cast<size_t>(P / top_k), K, mode, s)) return false;
    TcArgs a{&w, sec4, desc, layer_base, slab_ptrs, P, top_k, dn ? D : 2 * I, K, I, out, mask, s};
    if (dn) tc_mode<true>(mode, a);
    else tc_mode<false>(mode, a);
    return true;
}
}  // namespace

bool grouped_tc_available(int device) {
    cudaDeviceProp dp{};
    return cudaGetDeviceProperties(&dp, device < 0 ? 0 : device) == cudaSuccess &&
           (std::strncmp(dp.gcnArchName, "gfx11", 5) == 0 || std::strncmp(dp.gcnArchName, "gfx12", 5) == 0);
}
bool grouped_tc_code_ok(int code) { return code >= 1 && code <= 8; }

// ---------------------------------------------------------------------------------------------------------------------------------------------- dense GEMM on INT8 WMMA (q4_prefill.hpp)
namespace {
__global__ void k_swiglu_mul(const float* __restrict__ g, const float* __restrict__ u, float* __restrict__ out, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = q4_swiglu(g[i], u[i], 0.0f, 0);
}
}  // namespace
void swiglu_mul(const float* g, const float* u, float* out, size_t n, cudaStream_t s) { k_swiglu_mul<<<static_cast<unsigned>((n + 255) / 256), 256, 0, s>>>(g, u, out, n); }

int g_dense_tc_min_n = 0;
int g_dense_tc_mode = 0;
int g_pf_i8_moe = 0;
int g_pf_i8_dense = 0;
int g_moe_unified_override = -1;

namespace {
template <int R>
__global__ void __launch_bounds__(128) k_s8_rows_tok(const int8_t* __restrict__ q, const float* __restrict__ ep, int K, int N, const float* __restrict__ x, float* __restrict__ out, int out_stride) {
    const int t = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (t >= N) return;
    const int nsb = K >> 8, g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    const float* xr = x + static_cast<size_t>(t) * K;
#pragma unroll 4
    for (int sb = 0; sb < nsb; ++sb) {
        const float4 xa = *reinterpret_cast<const float4*>(xr + sb * 256 + idx0), xb = *reinterpret_cast<const float4*>(xr + sb * 256 + idx0 + 4);
        const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint2 w = *reinterpret_cast<const uint2*>(q + static_cast<size_t>(r) * K + sb * 256 + idx0);
            const float eff = ep[static_cast<size_t>(r) * (K >> 6) + sb * 4 + g];
            const uint32_t ww[2] = {w.x, w.y};
            float s = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) s = fmaf(static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)), xs[j], s);
            acc[r] = fmaf(eff, s, acc[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float v = acc[r];
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) v += __shfl_xor_sync(kFull, v, o);
        if (lane == 0) out[static_cast<size_t>(t) * out_stride + r] = v;
    }
}

// Fixed-capacity stream workspace table (ZERO std::map heap allocs, ZERO post-seal cudaMalloc!).
constexpr int kMaxDenseStreams = 4;
struct DenseWsH {
    cudaStream_t stream = nullptr;
    bool in_use = false;
    // Main slab: x1[x_cap] + x2[x_cap] + xs[x_cap/64] + part[part_cap]
    void* slab = nullptr;
    bool from_pool = false;
    int8_t *x1 = nullptr, *x2 = nullptr;
    float *xs = nullptr, *part = nullptr;
    size_t x_cap = 0, part_cap = 0;
    // Legacy decoded weight scratch (only used when STRATA_Q4_DIR_WIRE=0 and !qp)
    int8_t* dq = nullptr;
    float* de = nullptr;
    size_t dq_cap = 0, de_cap = 0;
    bool dq_from_pool = false, de_from_pool = false;
};

std::mutex g_dw_mu;
DenseWsH g_dense_ws[kMaxDenseStreams];

bool dense_ws_alloc_locked(DenseWsH& ws, size_t x_elems, size_t part_floats, bool need_x2) {
    const size_t new_x = std::max(x_elems, ws.x_cap);
    const size_t new_p = std::max(part_floats, ws.part_cap);
    const bool have_x2 = ws.x2 != nullptr;
    if (ws.slab && new_x <= ws.x_cap && new_p <= ws.part_cap && (!need_x2 || have_x2)) return true;
    if (global_pool().active() && global_pool().sealed()) return false;

    const bool alloc_x2 = need_x2 || have_x2;
    const size_t sz_x = moe_align256(new_x);
    const size_t sz_xs = moe_align256((new_x / 64u) * sizeof(float));
    const size_t sz_part = moe_align256(new_p * sizeof(float));
    const size_t x_total = alloc_x2 ? (sz_x * 2u) : sz_x;
    const size_t total = x_total + sz_xs + sz_part;

    moe_scratch_free(ws.slab, ws.from_pool);
    ws.slab = nullptr;
    ws.from_pool = false;
    ws.x1 = ws.x2 = nullptr;
    ws.xs = ws.part = nullptr;
    ws.x_cap = ws.part_cap = 0;

    bool fp = false;
    uint8_t* base = static_cast<uint8_t*>(moe_scratch_alloc(total, "moe_dense_ws", fp));
    if (!base) return false;
    ws.slab = base;
    ws.from_pool = fp;
    ws.x1 = reinterpret_cast<int8_t*>(base);
    ws.x2 = alloc_x2 ? reinterpret_cast<int8_t*>(base + sz_x) : nullptr;
    ws.xs = reinterpret_cast<float*>(base + x_total);
    ws.part = (sz_part > 0) ? reinterpret_cast<float*>(base + x_total + sz_xs) : nullptr;
    ws.x_cap = new_x;
    ws.part_cap = new_p;
    return true;
}

bool dense_ws_default_need_x2() {
    int dev = 0;
    cudaGetDevice(&dev);
    const int halo_m = halo_q4_mode(dev);
    static const int halo_ns = halo_q4_env_sub_int("STRATA_HALO_Q4_PF_I8_NS", 1);
    return !(halo_m == 2 && halo_ns == 1);
}

DenseWsH* dense_ws_for_stream(cudaStream_t s) {
    std::lock_guard<std::mutex> lk(g_dw_mu);
    for (int i = 0; i < kMaxDenseStreams; ++i) {
        if (g_dense_ws[i].in_use && g_dense_ws[i].stream == s) return &g_dense_ws[i];
    }
    // Bind first pre-allocated unbound slot!
    for (int i = 0; i < kMaxDenseStreams; ++i) {
        if (!g_dense_ws[i].in_use && g_dense_ws[i].slab != nullptr) {
            g_dense_ws[i].in_use = true;
            g_dense_ws[i].stream = s;
            return &g_dense_ws[i];
        }
    }
    // Bind first empty slot (only allocable if pool inactive or unsealed)
    for (int i = 0; i < kMaxDenseStreams; ++i) {
        if (!g_dense_ws[i].in_use) {
            g_dense_ws[i].in_use = true;
            g_dense_ws[i].stream = s;
            return &g_dense_ws[i];
        }
    }
    return &g_dense_ws[0];
}

__global__ void k_sum_z(const float* __restrict__ part, int nz, size_t zstride, int N, int rows, float* __restrict__ out, int out_stride) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<size_t>(N) * rows) return;
    const size_t t = i / rows, r = i - t * rows;
    float a = part[i];
    for (int z = 1; z < nz; ++z) a += part[z * zstride + i];
    out[t * out_stride + r] = a;
}
#include "q4_moe_i8_dense.inc"
}  // namespace

bool dense_reserve(size_t max_elems, size_t max_part_floats, int max_streams) {
    if (max_elems == 0) return true;
    const size_t eff_part = (max_part_floats > 0) ? max_part_floats : (4ULL << 20);   // 16 MiB covers split-K on gfx1103
    const int nst = std::max(1, std::min(max_streams, kMaxDenseStreams));
    const bool need_x2 = dense_ws_default_need_x2();
    std::lock_guard<std::mutex> lk(g_dw_mu);
    for (int i = 0; i < nst; ++i) {
        const size_t slot_elems = (i == 0) ? max_elems : std::max<size_t>(max_elems / 2u, 1ULL << 20);
        const size_t slot_part = (i == 0) ? eff_part : (eff_part / 2u);
        if (!dense_ws_alloc_locked(g_dense_ws[i], slot_elems, slot_part, need_x2)) return false;
    }
    return true;
}

// split_mode: 0 = normal split, 1 = reuse existing split in ws, 2 = fused FWHT-128 + split (FP32), 3 = fused FP16->FWHT-128 + split
static bool dense_gemm_hip_impl(const uint8_t* W, int code, int rows, int K, const int8_t* qp, const float* ep,
                                const void* x_in, int N, float* out, int out_stride, cudaStream_t s, int split_mode) {
    if ((!W && !(code == 8 && qp && ep)) || (K & 255) || N < 1 || rows < 1) return false;
    int dev = 0;
    cudaGetDevice(&dev);
    if (rows <= 8 && split_mode == 0 && code == 8 && qp && ep && (!W || ::strata::core::q4_arch_flag("STRATA_Q4_PACK_S8"))) {
        const unsigned blocks = static_cast<unsigned>((N + 3) / 4);
        const float* xf = static_cast<const float*>(x_in);
        switch (rows) {
        case 1: k_s8_rows_tok<1><<<blocks, 128, 0, s>>>(qp, ep, K, N, xf, out, out_stride); break;
        case 2: k_s8_rows_tok<2><<<blocks, 128, 0, s>>>(qp, ep, K, N, xf, out, out_stride); break;
        case 3: k_s8_rows_tok<3><<<blocks, 128, 0, s>>>(qp, ep, K, N, xf, out, out_stride); break;
        case 4: k_s8_rows_tok<4><<<blocks, 128, 0, s>>>(qp, ep, K, N, xf, out, out_stride); break;
        default: k_s8_rows_tok<8><<<blocks, 128, 0, s>>>(qp, ep, K, N, xf, out, out_stride); break;
        }
        return true;
    }
    if (g_pf_i8_dense <= 0) return false;
    const int halo_m = halo_q4_mode(dev);
    if (rows <= 8) {
        // Exact wire-direct FP32 small-row S8_K GEMM (e.g. hc_pre inject 4x8192): enabled on gfx1103 too (zero untracked allocs, zero 16x WMMA padding!).
        if (W && split_mode == 0 && halo_m >= 1 && code == 8 && N >= 16) {
            const unsigned blocks = static_cast<unsigned>((N + 3) / 4);
            const float* xf = static_cast<const float*>(x_in);
            switch (rows) {
            case 1: k_halo_s8_rows_tok<1><<<blocks, 128, 0, s>>>(W, rows, K, N, xf, out, out_stride); break;
            case 2: k_halo_s8_rows_tok<2><<<blocks, 128, 0, s>>>(W, rows, K, N, xf, out, out_stride); break;
            case 3: k_halo_s8_rows_tok<3><<<blocks, 128, 0, s>>>(W, rows, K, N, xf, out, out_stride); break;
            case 4: k_halo_s8_rows_tok<4><<<blocks, 128, 0, s>>>(W, rows, K, N, xf, out, out_stride); break;
            default: k_halo_s8_rows_tok<8><<<blocks, 128, 0, s>>>(W, rows, K, N, xf, out, out_stride); break;
            }
            return true;
        }
        return false;
    }
    if (code != 3 && code != 4 && code != 5 && code != 6 && code != 8) return false;
    if (!tc8_available(dev)) return false;
    if (split_mode >= 2 && halo_m == 0) return false;

    static const int halo_ns = halo_q4_env_sub_int("STRATA_HALO_Q4_PF_I8_NS", 1);
    const int i8 = (halo_m == 2 && (halo_ns == 1 || halo_ns == 2)) ? halo_ns : tc8_ns(g_pf_i8_dense);

    DenseWsH* ws = dense_ws_for_stream(s);
    const size_t elems = static_cast<size_t>(N) * static_cast<size_t>(K);
    if (elems > ws->x_cap || !ws->x1 || (i8 >= 2 && !ws->x2) || !ws->xs) {
        std::lock_guard<std::mutex> lk(g_dw_mu);
        if (!dense_ws_alloc_locked(*ws, elems, ws->part_cap ? ws->part_cap : (4ULL << 20), i8 >= 2)) return false;
    }

    if (split_mode == 1) {
        if (halo_m == 0) {
            const size_t n_groups = elems / 64;
            const unsigned blocks = static_cast<unsigned>((n_groups + 15) / 16);
            if (i8 >= 2) k_split_act_i8<2><<<blocks, 256, 0, s>>>(static_cast<const float*>(x_in), n_groups, ws->x1, ws->x2, ws->xs);
            else k_split_act_i8<1><<<blocks, 256, 0, s>>>(static_cast<const float*>(x_in), n_groups, ws->x1, ws->x2, ws->xs);
        }
    } else if (split_mode == 2 || split_mode == 3) {
        const size_t n128 = elems / 128;
        const unsigned blocks = static_cast<unsigned>((n128 + 3) / 4);
        if (split_mode == 3) {
            if (i8 >= 2) k_halo_fwht_split_i8<true, 2><<<blocks, 128, 0, s>>>(x_in, n128, ws->x1, ws->x2, ws->xs);
            else k_halo_fwht_split_i8<true, 1><<<blocks, 128, 0, s>>>(x_in, n128, ws->x1, ws->x2, ws->xs);
        } else {
            if (i8 >= 2) k_halo_fwht_split_i8<false, 2><<<blocks, 128, 0, s>>>(x_in, n128, ws->x1, ws->x2, ws->xs);
            else k_halo_fwht_split_i8<false, 1><<<blocks, 128, 0, s>>>(x_in, n128, ws->x1, ws->x2, ws->xs);
        }
    } else {
        const size_t n_groups = elems / 64;
        const unsigned blocks = static_cast<unsigned>((n_groups + 15) / 16);
        if (i8 >= 2) k_split_act_i8<2><<<blocks, 256, 0, s>>>(static_cast<const float*>(x_in), n_groups, ws->x1, ws->x2, ws->xs);
        else k_split_act_i8<1><<<blocks, 256, 0, s>>>(static_cast<const float*>(x_in), n_groups, ws->x1, ws->x2, ws->xs);
    }

    static const int use_dir = std::getenv("STRATA_Q4_PF_I8_DIR") ? std::atoi(std::getenv("STRATA_Q4_PF_I8_DIR")) : 1;
    if ((use_dir && N >= 16) || (!W && qp && ep)) {
        const int nsb_d = K >> 8;
        const int nq = N >= 64 ? 4 : N >= 32 ? 2 : 1;
        static const int use_128 = []() {
            const char* e = std::getenv("STRATA_Q4_PF_I8_128");
            return (e && e[0] == '0') ? 0 : 1;
        }();
        const bool is_64x128 = (W && i8 == 1 && nq == 4 && use_128 && N >= 128 && rows >= 256);
        const int blocks = is_64x128 ? (((rows + 63) / 64) * ((N + 127) / 128))
                                     : (((rows + 127) / 128) * ((N + nq * 16 - 1) / (nq * 16)));
        // On 12-CU (6-WGP) gfx1103, 36 blocks already fills 3 blocks/CU (12-24 waves/CU); avoid wasteful split-K + k_sum_z DRAM round-trips!
        const int z_target = halo_q4_is_gfx1103(dev) ? (is_64x128 ? 24 : 36) : (halo_m == 2 ? 80 : 192);
        int z = 1;
        while (blocks * z < z_target && z < 8 && nsb_d % (z * 2) == 0 && nsb_d / (z * 2) >= 2) z *= 2;
        float* dst_d = out;
        int stride_d = out_stride;
        size_t zstride_d = 0;
        if (z > 1) {
            size_t need = static_cast<size_t>(z) * N * rows;
            if (need > ws->part_cap) {
                std::lock_guard<std::mutex> lk(g_dw_mu);
                if (!dense_ws_alloc_locked(*ws, ws->x_cap, need, i8 >= 2)) {
                    // Pool sealed: clamp z down until it fits pre-allocated part buffer (zero untracked allocs!).
                    while (z > 1 && static_cast<size_t>(z) * N * rows > ws->part_cap) z >>= 1;
                }
            }
            if (z > 1) {
                dst_d = ws->part;
                stride_d = rows;
                zstride_d = static_cast<size_t>(N) * rows;
            }
        }
        static const bool wire_en = []() {
            const char* e = std::getenv("STRATA_Q4_DIR_WIRE");
            return !(e && e[0] == '0');
        }();
        if (W && wire_en) {
            if (i8 >= 2) dir_wire_code<2>(code, nq, W, rows, K, N, ws->x1, ws->x2, ws->xs, dst_d, stride_d, zstride_d, z, s);
            else dir_wire_code<1>(code, nq, W, rows, K, N, ws->x1, ws->x2, ws->xs, dst_d, stride_d, zstride_d, z, s);
            if (z > 1) k_sum_z<<<static_cast<unsigned>((static_cast<size_t>(N) * rows + 255) / 256), 256, 0, s>>>(ws->part, z, zstride_d, N, rows, out, out_stride);
            return true;
        }
        const int8_t* q = qp;
        const float* e = ep;
        if (!q || !e) {
            const size_t nq_b = static_cast<size_t>(rows) * K, ne = static_cast<size_t>(rows) * (K >> 6);
            if (nq_b > ws->dq_cap) {
                moe_scratch_free(ws->dq, ws->dq_from_pool);
                ws->dq = static_cast<int8_t*>(moe_scratch_alloc(nq_b, "moe_dense_dq", ws->dq_from_pool));
                ws->dq_cap = ws->dq ? nq_b : 0;
                if (!ws->dq) return false;
            }
            if (ne > ws->de_cap) {
                moe_scratch_free(ws->de, ws->de_from_pool);
                ws->de = static_cast<float*>(moe_scratch_alloc(ne * sizeof(float), "moe_dense_de", ws->de_from_pool));
                ws->de_cap = ws->de ? ne : 0;
                if (!ws->de) return false;
            }
            const int nsb = K >> 8;
            auto launch_dec = [&](auto cc) {
                constexpr int C = decltype(cc)::value;
                k_i8_decq<C><<<static_cast<unsigned>((static_cast<size_t>(rows) * nsb * 32 + 255) / 256), 256, 0, s>>>(W, rows, nsb, ws->dq);
                k_i8_deceff<C><<<static_cast<unsigned>((static_cast<size_t>(rows) * nsb * 4 + 255) / 256), 256, 0, s>>>(W, rows, nsb, ws->de);
            };
            switch (code) {
            case 3: launch_dec(std::integral_constant<int, 3>()); break;
            case 4: launch_dec(std::integral_constant<int, 4>()); break;
            case 5: launch_dec(std::integral_constant<int, 5>()); break;
            case 6: launch_dec(std::integral_constant<int, 6>()); break;
            default: launch_dec(std::integral_constant<int, 8>()); break;
            }
            q = ws->dq;
            e = ws->de;
        }
        if (i8 >= 2) dir_nq_packed<2>(nq, q, e, rows, K, N, ws->x1, ws->x2, ws->xs, dst_d, stride_d, zstride_d, z, s);
        else dir_nq_packed<1>(nq, q, e, rows, K, N, ws->x1, ws->x2, ws->xs, dst_d, stride_d, zstride_d, z, s);
        if (z > 1) k_sum_z<<<static_cast<unsigned>((static_cast<size_t>(N) * rows + 255) / 256), 256, 0, s>>>(ws->part, z, zstride_d, N, rows, out, out_stride);
        return true;
    }

    // Fallback LDS tile (STRATA_Q4_PF_I8_DIR=0)
    const int rb = (rows + kTcM - 1) / kTcM, nsb = K >> 8;
    int tn = 16;
    for (int cand : {64, 32}) {
        if (rb * ((N + cand - 1) / cand) >= 48) { tn = cand; break; }
    }
    int tt = (N + tn - 1) / tn;
    int nz = 1;
    while (rb * tt * nz < 48 && nz < 8 && nsb % (nz * 2) == 0 && nsb / (nz * 2) >= 4) nz *= 2;
    float* dst = out;
    int stride = out_stride;
    size_t zstride = 0;
    if (nz > 1) {
        const size_t need = static_cast<size_t>(nz) * N * rows;
        if (need > ws->part_cap) {
            std::lock_guard<std::mutex> lk(g_dw_mu);
            if (!dense_ws_alloc_locked(*ws, ws->x_cap, need, i8 >= 2)) {
                while (nz > 1 && static_cast<size_t>(nz) * N * rows > ws->part_cap) nz >>= 1;
            }
        }
        if (nz > 1) {
            dst = ws->part;
            stride = rows;
            zstride = static_cast<size_t>(N) * rows;
        }
    }
    switch (code) {
    case 3: dense8_ns<3>(i8, tn, W, rows, K, N, ws->x1, ws->x2, ws->xs, dst, stride, zstride, nz, s); break;
    case 4: dense8_ns<4>(i8, tn, W, rows, K, N, ws->x1, ws->x2, ws->xs, dst, stride, zstride, nz, s); break;
    case 5: dense8_ns<5>(i8, tn, W, rows, K, N, ws->x1, ws->x2, ws->xs, dst, stride, zstride, nz, s); break;
    case 6: dense8_ns<6>(i8, tn, W, rows, K, N, ws->x1, ws->x2, ws->xs, dst, stride, zstride, nz, s); break;
    default: dense8_ns<8>(i8, tn, W, rows, K, N, ws->x1, ws->x2, ws->xs, dst, stride, zstride, nz, s); break;
    }
    if (nz > 1) k_sum_z<<<static_cast<unsigned>((static_cast<size_t>(N) * rows + 255) / 256), 256, 0, s>>>(ws->part, nz, zstride, N, rows, out, out_stride);
    return true;
}

bool dense_gemm(const uint8_t* W, int code, int rows, int K, const int8_t* qp, const float* ep, const float* x, int N, float* out, int out_stride, cudaStream_t s) {
    return dense_gemm_hip_impl(W, code, rows, K, qp, ep, x, N, out, out_stride, s, 0);
}
bool dense_gemm_reuse(const uint8_t* W, int code, int rows, int K, const int8_t* qp, const float* ep, const float* x, int N, float* out, int out_stride, cudaStream_t s) {
    return dense_gemm_hip_impl(W, code, rows, K, qp, ep, x, N, out, out_stride, s, 1);
}
bool dense_gemm_fwht(const uint8_t* W, int code, int rows, int K, const int8_t* qp, const float* ep, const float* x, int N, float* out, int out_stride, cudaStream_t s) {
    return dense_gemm_hip_impl(W, code, rows, K, qp, ep, x, N, out, out_stride, s, 2);
}
bool dense_gemm_fwht_h16(const uint8_t* W, int code, int rows, int K, const uint16_t* y16, int N, float* out, int out_stride, cudaStream_t s) {
    return dense_gemm_hip_impl(W, code, rows, K, nullptr, nullptr, y16, N, out, out_stride, s, 3);
}
bool dense_ws_prepare_i8(size_t elems, cudaStream_t s, int8_t*& x1_out, float*& xs_out) {
    x1_out = nullptr;
    xs_out = nullptr;
    if (g_pf_i8_dense <= 0 || elems == 0 || (elems & 63u) != 0) return false;
    int dev = 0;
    cudaGetDevice(&dev);
    if (halo_q4_mode(dev) != 2 || !tc8_available(dev)) return false;
    static const int halo_ns = halo_q4_env_sub_int("STRATA_HALO_Q4_PF_I8_NS", 1);
    if (halo_ns != 1) return false;
    DenseWsH* ws = dense_ws_for_stream(s);
    if (!ws) return false;
    if (elems > ws->x_cap || !ws->x1 || !ws->xs) {
        std::lock_guard<std::mutex> lk(g_dw_mu);
        if (!dense_ws_alloc_locked(*ws, elems, ws->part_cap ? ws->part_cap : (4ULL << 20), false)) return false;
    }
    x1_out = ws->x1;
    xs_out = ws->xs;
    return true;
}
void dense_release() {
    std::lock_guard<std::mutex> lk(g_dw_mu);
    for (int i = 0; i < kMaxDenseStreams; ++i) {
        moe_scratch_free(g_dense_ws[i].slab, g_dense_ws[i].from_pool);
        moe_scratch_free(g_dense_ws[i].dq, g_dense_ws[i].dq_from_pool);
        moe_scratch_free(g_dense_ws[i].de, g_dense_ws[i].de_from_pool);
        g_dense_ws[i] = DenseWsH{};
    }
}

void grouped_tc_route(GroupWork& w, const int* idx, int P, cudaStream_t s) {
    static const int force = std::getenv("STRATA_Q4_TC_TN") ? std::atoi(std::getenv("STRATA_Q4_TC_TN")) : 0;
    const int avg = P / std::max(1, w.n_exp);
    const int auto_tn = avg >= 24 ? 64 : avg >= 10 ? 32 : 16;
    w.tn = (force == 16 || force == 32 || force == 64) ? force : auto_tn;
    w.use_code_lists = false;
    for (int i = 0; i < 18; ++i) w.h_code_ntiles[i] = -1;
    if (w.n_exp <= 256) {
        k_route_rdna23<<<1, 256, 0, s>>>(idx, P, w.n_exp, nullptr, 0, nullptr, w.perm, w.tile_e, w.tile_j, w.exp_start, w.exp_cnt, w.ntiles,
                                         nullptr, nullptr, 0, nullptr, nullptr, w.tn);
    } else {
        k_route<<<1, 1024, sizeof(int) * 2 * w.n_exp, s>>>(idx, P, w.n_exp, w.perm, w.tile_e, w.tile_j, w.exp_start, w.exp_cnt, w.ntiles, w.tn,
                                                           nullptr, nullptr, nullptr, nullptr);
    }
}

void grouped_tc_route_rdna23(GroupWork& w, const int* idx, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, cudaStream_t s) {
    static const int force = std::getenv("STRATA_Q4_TC_TN") ? std::atoi(std::getenv("STRATA_Q4_TC_TN")) : 0;
    const int avg = P / std::max(1, w.n_exp);
    w.tn = (force == 16 || force == 32 || force == 64) ? force : avg >= 24 ? 64 : avg >= 10 ? 32 : 16;
    if (w.n_exp > 256 || !desc || !w.code_tile_e || !w.code_ntiles) {
        grouped_tc_route(w, idx, P, s);
        return;
    }
    w.use_code_lists = true;
    for (int i = 0; i < 18; ++i) w.h_code_ntiles[i] = -1;
    k_route_rdna23<<<1, 256, 0, s>>>(idx, P, w.n_exp, desc, layer_base, slab_ptrs, w.perm, w.tile_e, w.tile_j, w.exp_start, w.exp_cnt, w.ntiles,
                                     w.code_tile_e, w.code_tile_j, w.code_stride, w.code_ntiles, w.code_cursor, w.tn);
}

bool grouped_tc_gu(GroupWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int D, int I, const float* x, float* gu, int mode,
                   unsigned code_mask, cudaStream_t s) {
    return tc_go(false, w, sec4, desc, layer_base, slab_ptrs, P, top_k, D, I, x, gu, mode, code_mask, s);
}

bool grouped_tc_dn(GroupWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int D, int I, const float* act, float* ye, int mode,
                   unsigned code_mask, cudaStream_t s) {
    return tc_go(true, w, sec4, desc, layer_base, slab_ptrs, P, top_k, D, I, act, ye, mode, code_mask, s);
}

bool grouped_tc_moe_v3_bf16(GroupWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs,
                            const int* d_idx, int N, int top_k, int D, int I, const float* d_xr, uint16_t* d_act_bf16, uint16_t* d_ye_bf16,
                            unsigned gu_mask, unsigned dn_mask, cudaStream_t s,
                            const int* gu_code_cnt, const int* dn_code_cnt, bool reuse_dense_xr) {
#if defined(STRATA_USE_HIP)
    const int8_t* pre_x1 = nullptr;
    const float* pre_xs = nullptr;
    if (reuse_dense_xr) {
        static const int halo_ns = halo_q4_env_sub_int("STRATA_HALO_Q4_PF_I8_NS", 1);
        DenseWsH* ws = dense_ws_for_stream(s);
        if (halo_ns == 1 && ws && ws->x1 && ws->xs && ws->x_cap >= static_cast<size_t>(N) * static_cast<size_t>(D)) {
            pre_x1 = ws->x1;
            pre_xs = ws->xs;
        }
    }
    return tc8_v3_moe_bf16(w, sec4, desc, layer_base, slab_ptrs, d_idx, N, top_k, D, I, d_xr, d_act_bf16, d_ye_bf16,
                           gu_mask, dn_mask, gu_code_cnt, dn_code_cnt, pre_x1, pre_xs, s);
#else
    (void)w; (void)sec4; (void)desc; (void)layer_base; (void)slab_ptrs; (void)d_idx; (void)N; (void)top_k; (void)D; (void)I;
    (void)d_xr; (void)d_act_bf16; (void)d_ye_bf16; (void)gu_mask; (void)dn_mask; (void)s;
    (void)gu_code_cnt; (void)dn_code_cnt; (void)reuse_dense_xr;
    return false;
#endif
}

bool dense_gemm_gdn_in_fused(const uint8_t*, int, int, const uint8_t*, int, int, const float*, const float*, int, int, const float*, const float*, int,
                             float*, float*, float*, float*, bool, cudaStream_t) {
    return false;
}

namespace debug {
void div255_all(float* out256, cudaStream_t s) { k_div255<<<1, 256, 0, s>>>(out256); }
void decode_sb(int code, const uint8_t* blocks, int n_sb, float* out, cudaStream_t s) { k_debug_decode<<<n_sb, 32, 0, s>>>(code, blocks, out, e8p_dev()); }
void dot_rows(int code, const uint8_t* W, int rows, int K, const float* x, const Q8Blk* q8, float* out, cudaStream_t s) {
    const int grid = (rows + 3) / 4;
    if (q8) k_debug_dot<true><<<grid, 128, 0, s>>>(code, W, rows, K, q8, out, e8p_dev());
    else k_debug_dot<false><<<grid, 128, 0, s>>>(code, W, rows, K, x, out, e8p_dev());
}
}  // namespace debug

}  // namespace strata::q4lite::gpu
