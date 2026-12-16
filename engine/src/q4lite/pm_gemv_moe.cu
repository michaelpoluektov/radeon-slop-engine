// src/q4lite/pm_gemv_moe.cu - Sharded GEMV & v_dot4 TU for routed MoE + dense crossover/tails:
//   - Unified strip-mined k_moe_dot4_engine (14 kernels for 7 active codecs x 2 phases, replacing 48!)
//   - Unified dense 1-slice INT8 v_dot4 k_gemv_sk_i8_engine (for N<25 S8_K crossover & non-pow2 WMMA tails)
//   - Decode N=1 k_gemv_ch4, k_act, FP32 k_grouped, Q8 k_grp_q8_unified, small-row k_halo_s8_rows_tok
#include "q4_moe_internal.cuh"
#include "ling32_dev.cuh"
#include "strata/kernels/pm/arch_gfx1103.cuh"
#include "strata/kernels/pm/codec_traits.cuh"
#include "strata/kernels/pm/norm_rope_router_engine.cuh"
#include "strata/kernels/pm/quant_gemv_engine.cuh"

#include <algorithm>

namespace strata::q4lite::gpu::detail {

namespace dk = strata::ling32::gpu::dev;
namespace pm = strata::kernels::pm;

namespace {

constexpr int kGRB = 2;
constexpr int kGNT = 8;

template <int C>
__device__ __forceinline__ void fill_tab_lds(uint32_t* s_tab, const uint32_t* e8p, const uint32_t* trit, int tid, int nt) {
    if constexpr (C == 7) {
        if (nt == 128) reinterpret_cast<uint4*>(s_tab)[tid] = reinterpret_cast<const uint4*>(e8p)[tid];
        else for (int i = tid; i < 512; i += nt) s_tab[i] = e8p[i];
        __syncthreads();
    } else if constexpr (C == 1) {
        if (nt == 128) reinterpret_cast<uint4*>(s_tab)[tid] = reinterpret_cast<const uint4*>(trit)[tid];
        else for (int i = tid; i < 512; i += nt) s_tab[i] = trit[i];
        __syncthreads();
    }
}

template <int C, bool Q8, int RB, int NT, bool NT_LOAD, int UNR = 1>
__device__ __forceinline__ void row_dot_moe(const uint8_t* const (&rowp)[RB], int nsb,
                                            const void* const (&act)[NT], int ntok, int lane,
                                            const uint32_t* tab, float (&acc)[RB][NT]) {
    constexpr int SB = pm::CodecTraits<C>::kSbBytes;
    constexpr bool kSigned = pm::CodecTraits<C>::kSigned;
    constexpr float kHalf = pm::CodecTraits<C>::kHalfOffset;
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
            eff[r] = pm::ld_sb_eff_nt<NT_LOAD>(blk, g);
            pm::unpack8<C, NT_LOAD>(blk, lane, tab, w0[r], w1[r]);
        }
        if constexpr (!Q8) {
            float q[RB][8];
#pragma unroll
            for (int r = 0; r < RB; ++r)
#pragma unroll
                for (int j = 0; j < 8; ++j) q[r][j] = pm::qval<C>(pm::qprep<C>(j < 4 ? w0[r] : w1[r]), j & 3);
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
                    const float xbias = kSigned ? 0.0f : -((kHalf * 0.125f) * xb.s);
#pragma unroll
                    for (int r = 0; r < RB; ++r) {
                        int isum = pm::dp4a_i8(static_cast<int>(w0[r]), x01.x, 0);
                        isum = pm::dp4a_i8(static_cast<int>(w1[r]), x01.y, isum);
                        if constexpr (kSigned) {
                            acc[r][t] = fmaf(eff[r] * xd, static_cast<float>(isum), acc[r][t]);
                        } else {
                            acc[r][t] = fmaf(eff[r], fmaf(xd, static_cast<float>(isum), xbias), acc[r][t]);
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
            if (t < ntok) acc[r][t] = pm::warp_sum_dpp(acc[r][t]);
}

// Per-pair decode (N=1) 32-row/block chunked MoE GEMV with RDNA3 non-temporal weight streaming (#8 A2).
template <bool DN, bool Q8>
__global__ void __launch_bounds__(128)
k_gemv_ch4(const uint8_t* __restrict__ sec4, const ExpertDesc* __restrict__ desc, int layer_base,
           const int* __restrict__ idx, int top_k, int rows, int K, int I,
           const void* __restrict__ act, float* __restrict__ out,
           const uint8_t* const* __restrict__ slab_ptrs,
           const uint32_t* __restrict__ e8p, const uint32_t* __restrict__ trit) {
    __shared__ __align__(16) uint32_t s_tab[512];
    const int p = static_cast<int>(blockIdx.y), lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int e = layer_base + idx[p];
    const ExpertDesc d = desc[e];
    const uint8_t* slab = slab_ptrs ? slab_ptrs[e] : sec4 + d.off;
    if (!slab) return;
    const int code = DN ? d.dn_code : d.gu_code;
    const size_t a_off = DN ? static_cast<size_t>(p) : static_cast<size_t>(p / top_k);
    const void* a = Q8 ? static_cast<const void*>(static_cast<const Q8Blk*>(act) + a_off * (K >> 6))
                       : static_cast<const void*>(static_cast<const float*>(act) + a_off * K);
    const uint8_t* wbase = slab + (DN ? d.dn_off : 2 * I);
    const int base_row = static_cast<int>(blockIdx.x) * 32 + warp * 2;
    pm::dispatch_active_code(code, [&](auto cc) {
        constexpr int C = decltype(cc)::value;
        fill_tab_lds<C>(s_tab, e8p, trit, threadIdx.x, 128);
        const uint32_t* tab = pm::CodecTraits<C>::kNeedsLut ? s_tab : nullptr;
        const int nsb = K >> 8;
        const void* ap[1] = {a};
#pragma unroll 1
        for (int ch = 0; ch < 4; ++ch) {
            const int row0 = base_row + ch * 8;
            if (row0 >= rows) break;
            const uint8_t* rp[2] = {
                wbase + static_cast<size_t>(row0) * nsb * pm::CodecTraits<C>::kSbBytes,
                wbase + static_cast<size_t>(min(row0 + 1, rows - 1)) * nsb * pm::CodecTraits<C>::kSbBytes
            };
            float acc[2][1];
            row_dot_moe<C, Q8, 2, 1, false, 2>(rp, nsb, ap, 1, lane, tab, acc);
            if (lane == 0) {
                out[static_cast<size_t>(p) * rows + row0] = acc[0][0];
                if (row0 + 1 < rows) out[static_cast<size_t>(p) * rows + row0 + 1] = acc[1][0];
            }
        }
    });
}

template <bool Q8>
__global__ void k_act(const uint8_t* __restrict__ sec4, const ExpertDesc* __restrict__ desc, int layer_base,
                      const int* __restrict__ idx, const float* __restrict__ gu, int I, float lim, int post_silu,
                      void* __restrict__ out, const uint8_t* const* __restrict__ slab_ptrs, int sxd_is_inv) {
    const int p = static_cast<int>(blockIdx.x), lane = threadIdx.x & 31, b = threadIdx.x >> 5;
    const uint8_t* slab = slab_ptrs ? slab_ptrs[layer_base + idx[p]] : sec4 + desc[layer_base + idx[p]].off;
    if (!slab) return;
    const __half* sxd = reinterpret_cast<const __half*>(slab);
    const float* g = gu + static_cast<size_t>(p) * 2 * I;
    float v[4];
    if (sxd_is_inv) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int e = b * 128 + lane * 4 + i;
            v[i] = q4_swiglu(g[e], g[I + e], lim, post_silu) * __half2float(sxd[e]);
        }
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int e = b * 128 + lane * 4 + i;
            v[i] = q4_swiglu(g[e], g[I + e], lim, post_silu) / __half2float(sxd[e]);
        }
    }
    dk::fwht128_warp(v, lane);
    if constexpr (Q8) dk::q8_store_warp(v, lane, static_cast<Q8Blk*>(out) + (static_cast<size_t>(p) * (I / 64) + b * 2));
    else *reinterpret_cast<float4*>(static_cast<float*>(out) + static_cast<size_t>(p) * I + b * 128 + lane * 4) = make_float4(v[0], v[1], v[2], v[3]);
}

template <bool DN>
__global__ void __launch_bounds__(128)
k_grouped(const uint8_t* __restrict__ sec4, const ExpertDesc* __restrict__ desc, int layer_base,
          const uint8_t* const* __restrict__ slab_ptrs, const int* __restrict__ perm,
          const int* __restrict__ tile_e, const int* __restrict__ tile_j,
          const int* __restrict__ exp_start, const int* __restrict__ exp_cnt, const int* __restrict__ ntiles,
          int top_k, int rows, int K, int I, const float* __restrict__ act, float* __restrict__ out,
          const uint32_t* __restrict__ e8p, const uint32_t* __restrict__ trit) {
    __shared__ __align__(16) uint32_t s_tab[512];
    const int tile = static_cast<int>(blockIdx.y);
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
        pp[t] = (t < cnt) ? perm[start + t] : perm[start];
        const size_t idx_r = static_cast<size_t>(DN ? pp[t] : pp[t] / top_k);
        ap[t] = act + idx_r * static_cast<size_t>(K);
    }
    const int code = DN ? d.dn_code : d.gu_code;
    const uint8_t* wbase = slab + (DN ? d.dn_off : 2 * I);
    const int row0 = (static_cast<int>(blockIdx.x) * 4 + warp) * kGRB;
    pm::dispatch_active_code(code, [&](auto cc) {
        constexpr int C = decltype(cc)::value;
        fill_tab_lds<C>(s_tab, e8p, trit, threadIdx.x, 128);
        const uint32_t* tab = pm::CodecTraits<C>::kNeedsLut ? s_tab : nullptr;
        const int nsb = K >> 8;
        const uint8_t* rp[kGRB];
#pragma unroll
        for (int r = 0; r < kGRB; ++r)
            rp[r] = wbase + static_cast<size_t>(min(row0 + r, rows - 1)) * nsb * pm::CodecTraits<C>::kSbBytes;
        float acc[kGRB][kGNT];
        row_dot_moe<C, false, kGRB, kGNT, false, 1>(rp, nsb, ap, cnt, lane, tab, acc);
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

// Unified LPT-ordered Q8_1 grouped verify MoE kernel (cnt==1 2-row ILP fast path + strip-mined 4-tok loop, <= 60 VGPR).
template <int C, bool DN>
__device__ __forceinline__ void grp_q8_ch4_unified(const uint8_t* wbase, int base_row, int rows, int nsb, int ngr,
                                                   const Q8Blk* __restrict__ act_q8, const int* __restrict__ perm,
                                                   int start, int cnt, int top_k, int lane, const uint32_t* tab,
                                                   float* __restrict__ out) {
    constexpr int SB = pm::CodecTraits<C>::kSbBytes;
    constexpr bool kSigned = pm::CodecTraits<C>::kSigned;
    constexpr float kHalfDiv8 = pm::CodecTraits<C>::kHalfOffset * 0.125f;

    if (cnt == 1) {
        const int p0 = pm::readfirstlane_i32(perm[start]);
        const int a0 = pm::readfirstlane_i32(DN ? p0 : (p0 / top_k));
        const void* ap[1] = {static_cast<const void*>(act_q8 + static_cast<size_t>(a0) * ngr)};
#pragma unroll 1
        for (int ch = 0; ch < 4; ++ch) {
            const int row0 = base_row + ch * 8;
            if (row0 >= rows) break;
            const uint8_t* rp[2] = {
                wbase + static_cast<size_t>(row0) * nsb * SB,
                wbase + static_cast<size_t>(min(row0 + 1, rows - 1)) * nsb * SB
            };
            float acc[2][1];
            row_dot_moe<C, true, 2, 1, false, 2>(rp, nsb, ap, 1, lane, tab, acc);
            if (lane == 0) {
                out[static_cast<size_t>(p0) * rows + row0] = acc[0][0];
                if (row0 + 1 < rows) out[static_cast<size_t>(p0) * rows + row0 + 1] = acc[1][0];
            }
        }
        return;
    }

    const int g = lane >> 3, qs_off = (lane & 7) * 8;
    for (int t0 = 0; t0 < cnt; t0 += 4) {
        const int nt = min(4, cnt - t0);
        const int p_first = pm::readfirstlane_i32(perm[start + t0]);
        int arow[4];
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int p = (t < nt) ? pm::readfirstlane_i32(perm[start + t0 + t]) : p_first;
            arow[t] = pm::readfirstlane_i32(DN ? p : (p / top_k));
        }
#pragma unroll 1
        for (int ch = 0; ch < 4; ++ch) {
            const int row0 = base_row + ch * 8;
            if (row0 >= rows) break;
#pragma unroll 1
            for (int r = 0; r < 2; ++r) {
                const int rr = row0 + r;
                if (rr >= rows) break;
                const uint8_t* wp = wbase + static_cast<size_t>(rr) * nsb * SB;
                float acc[4] = {};
#pragma unroll 1
                for (int sb = 0; sb < nsb; ++sb) {
                    const uint8_t* blk = wp + static_cast<size_t>(sb) * SB;
                    const float eff = pm::ld_sb_eff_nt<false>(blk, g);
                    uint32_t w0, w1;
                    pm::unpack8<C, false>(blk, lane, tab, w0, w1);
                    const int grp_off = sb * 4 + g;
#pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        if (t >= nt) break;
                        const Q8Blk& xb = act_q8[static_cast<size_t>(arow[t]) * ngr + grp_off];
                        const int2 x01 = *reinterpret_cast<const int2*>(xb.qs + qs_off);
                        int is0 = pm::dp4a_i8(static_cast<int>(w0), x01.x, 0);
                        is0 = pm::dp4a_i8(static_cast<int>(w1), x01.y, is0);
                        if constexpr (kSigned) {
                            acc[t] = fmaf(eff * xb.d, static_cast<float>(is0), acc[t]);
                        } else {
                            const float2 ds = *reinterpret_cast<const float2*>(&xb.d);
                            acc[t] = fmaf(eff, fmaf(ds.x, static_cast<float>(is0), -kHalfDiv8 * ds.y), acc[t]);
                        }
                    }
                }
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    if (t >= nt) break;
                    const float v = pm::warp_sum_dpp(acc[t]);
                    if (lane == 0) out[static_cast<size_t>(perm[start + t0 + t]) * rows + rr] = v;
                }
            }
        }
    }
}

template <bool DN>
__global__ void __launch_bounds__(128)
k_grp_q8_unified(const uint8_t* __restrict__ sec4, const ExpertDesc* __restrict__ desc, int layer_base,
                 const uint8_t* const* __restrict__ slab_ptrs, const int* __restrict__ perm,
                 const int* __restrict__ q8_tile_e, const int* __restrict__ q8_tile_off,
                 const int* __restrict__ q8_tile_cnt, const int* __restrict__ q8_ntiles,
                 int top_k, int rows, int K, int I,
                 const Q8Blk* __restrict__ act_q8, float* __restrict__ out,
                 const uint32_t* __restrict__ e8p, const uint32_t* __restrict__ trit) {
    const int tile = static_cast<int>(blockIdx.y);
    if (tile >= q8_ntiles[0]) return;
    const int e = q8_tile_e[tile];
    const int start = q8_tile_off[tile];
    const int cnt = q8_tile_cnt[tile];
    const int e_glob = layer_base + e;
    const ExpertDesc d = desc[e_glob];
    const uint8_t* slab = slab_ptrs ? slab_ptrs[e_glob] : (sec4 + d.off);
    if (!slab) return;

    __shared__ __align__(16) uint32_t s_tab[512];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int code = DN ? d.dn_code : d.gu_code;
    const uint8_t* wbase = slab + (DN ? d.dn_off : 2 * I);
    const int base_row = static_cast<int>(blockIdx.x) * 32 + warp * 2;
    const int nsb = K >> 8, ngr = K >> 6;

    pm::dispatch_active_code(code, [&](auto cc) {
        constexpr int C = decltype(cc)::value;
        fill_tab_lds<C>(s_tab, e8p, trit, tid, 128);
        const uint32_t* tab = pm::CodecTraits<C>::kNeedsLut ? s_tab : nullptr;
        grp_q8_ch4_unified<C, DN>(wbase, base_row, rows, nsb, ngr, act_q8, perm, start, cnt, top_k, lane, tab, out);
    });
}

// Wire-direct S8_K small-row GEMM (rows <= 8, e.g. hc_pre inject [4 x 8192]): R in {4, 8} (down from 5 instantiations).
template <int R>
__global__ void __launch_bounds__(128)
k_halo_s8_rows_tok(const uint8_t* __restrict__ W, int rows, int K, int N,
                   const float* __restrict__ x, float* __restrict__ out, int out_stride) {
    const int t = static_cast<int>(blockIdx.x) * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (t >= N) return;
    const int nsb = K >> 8, g = lane >> 3, idx0 = lane * 8;
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    const float* xr = x + static_cast<size_t>(t) * K;
#pragma unroll 2
    for (int sb = 0; sb < nsb; ++sb) {
        const float4 xa = *reinterpret_cast<const float4*>(xr + sb * 256 + idx0);
        const float4 xb = *reinterpret_cast<const float4*>(xr + sb * 256 + idx0 + 4);
        const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int rr = r < rows ? r : rows - 1;
            const uint8_t* blk = W + (static_cast<size_t>(rr) * nsb + sb) * 262;
            const float eff = pm::ld_sb_eff_nt<false>(blk, g);
            uint32_t w0, w1;
            pm::unpack8<8, false>(blk, lane, nullptr, w0, w1);
            const uint32_t ww[2] = {w0, w1};
            float s = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j)
                s = fmaf(static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)), xs[j], s);
            acc[r] = fmaf(eff, s, acc[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (r < rows) {
            const float v = pm::warp_sum_dpp(acc[r]);
            if (lane == 0) out[static_cast<size_t>(t) * out_stride + r] = v;
        }
    }
}

template <int C>
void launch_dense_dot4_code(const uint8_t* W, int rows, int K,
                            const int8_t* x1, const float* xs, int N,
                            float* out, int out_stride, bool nt_loads, cudaStream_t s) {
    (void)nt_loads;
    const unsigned gx = static_cast<unsigned>((rows + 3) / 4);
    if (N <= 4) {
        pm::k_gemv_sk_i8_engine<C, 4, false><<<dim3(gx, 1u), 128, 0, s>>>(W, rows, K, x1, xs, N, out, out_stride);
    } else {
        pm::k_gemv_sk_i8_engine<C, 8, false><<<dim3(gx, static_cast<unsigned>((N + 7) / 8)), 128, 0, s>>>(W, rows, K, x1, xs, N, out, out_stride);
    }
}

}  // namespace

void pm_launch_moe_dot4_code(int code, bool dn, bool fused_gu, const MoeWmmaArgs& a, unsigned grid_x, cudaStream_t s) {
    auto go = [&](auto cc) {
        constexpr int C = decltype(cc)::value;
        if (dn) {
            pm::k_moe_dot4_engine<C, true, false, ExpertDesc><<<grid_x, 128, 0, s>>>(
                a.sec4, a.desc, a.layer_base, a.slab_ptrs, a.perm,
                a.b_te, a.b_toff, a.b_ntiles, a.slot, static_cast<int>(a.gx),
                a.top_k, a.rows, a.K, a.I, a.x1, a.xs, a.out_bf16, a.e8p_tab, a.trit_tab);
        } else if (fused_gu) {
            pm::k_moe_dot4_engine<C, false, true, ExpertDesc><<<grid_x, 128, 0, s>>>(
                a.sec4, a.desc, a.layer_base, a.slab_ptrs, a.perm,
                a.b_te, a.b_toff, a.b_ntiles, a.slot, static_cast<int>(a.gx),
                a.top_k, a.rows, a.K, a.I, a.x1, a.xs, a.out_bf16, a.e8p_tab, a.trit_tab, a.sxd_is_inv);
        }
    };
    switch (code) {
    case 1: go(std::integral_constant<int, 1>{}); break;
    case 3: go(std::integral_constant<int, 3>{}); break;
    case 4: go(std::integral_constant<int, 4>{}); break;
    case 5: go(std::integral_constant<int, 5>{}); break;
    case 6: go(std::integral_constant<int, 6>{}); break;
    case 7: go(std::integral_constant<int, 7>{}); break;
    case 8: go(std::integral_constant<int, 8>{}); break;
    default: break;
    }
}

void pm_launch_dense_dot4_i8(int code, const uint8_t* W, int rows, int K,
                             const int8_t* x1, const float* xs, int N,
                             float* out, int out_stride, bool nt_loads, cudaStream_t s) {
    switch (code) {
    case 3: launch_dense_dot4_code<3>(W, rows, K, x1, xs, N, out, out_stride, nt_loads, s); break;
    case 4: launch_dense_dot4_code<4>(W, rows, K, x1, xs, N, out, out_stride, nt_loads, s); break;
    case 5: launch_dense_dot4_code<5>(W, rows, K, x1, xs, N, out, out_stride, nt_loads, s); break;
    case 6: launch_dense_dot4_code<6>(W, rows, K, x1, xs, N, out, out_stride, nt_loads, s); break;
    case 8: launch_dense_dot4_code<8>(W, rows, K, x1, xs, N, out, out_stride, nt_loads, s); break;
    default: break;
    }
}

void pm_launch_halo_s8_rows_tok(const uint8_t* W, int rows, int K, int N, const float* x, float* out, int out_stride, cudaStream_t s) {
    const unsigned blocks = static_cast<unsigned>((N + 3) / 4);
    if (rows <= 4) k_halo_s8_rows_tok<4><<<blocks, 128, 0, s>>>(W, rows, K, N, x, out, out_stride);
    else k_halo_s8_rows_tok<8><<<blocks, 128, 0, s>>>(W, rows, K, N, x, out, out_stride);
}

void pm_launch_moe_ch4(bool dn, bool act_q8, const uint8_t* sec4, const ExpertDesc* desc, int layer_base,
                       const int* idx, int N, int top_k, int rows, int K, int I,
                       const void* act, float* out, const uint8_t* const* slab_ptrs,
                       const uint32_t* e8p_tab, const uint32_t* trit_tab, cudaStream_t s) {
    const dim3 grid((rows + 31) / 32, N * top_k);
    if (dn) {
        if (act_q8) k_gemv_ch4<true, true><<<grid, 128, 0, s>>>(sec4, desc, layer_base, idx, top_k, rows, K, I, act, out, slab_ptrs, e8p_tab, trit_tab);
        else k_gemv_ch4<true, false><<<grid, 128, 0, s>>>(sec4, desc, layer_base, idx, top_k, rows, K, I, act, out, slab_ptrs, e8p_tab, trit_tab);
    } else {
        if (act_q8) k_gemv_ch4<false, true><<<grid, 128, 0, s>>>(sec4, desc, layer_base, idx, top_k, rows, K, I, act, out, slab_ptrs, e8p_tab, trit_tab);
        else k_gemv_ch4<false, false><<<grid, 128, 0, s>>>(sec4, desc, layer_base, idx, top_k, rows, K, I, act, out, slab_ptrs, e8p_tab, trit_tab);
    }
}

void pm_launch_moe_act(bool out_q8, const uint8_t* sec4, const ExpertDesc* desc, int layer_base,
                       const int* idx, const float* gu, int N, int top_k, int I, float lim, bool post_silu,
                       void* out, const uint8_t* const* slab_ptrs, cudaStream_t s, bool sxd_is_inv) {
    const int ps = post_silu ? 1 : 0;
    const int inv = sxd_is_inv ? 1 : 0;
    if (out_q8) k_act<true><<<N * top_k, (I / 128) * 32, 0, s>>>(sec4, desc, layer_base, idx, gu, I, lim, ps, out, slab_ptrs, inv);
    else k_act<false><<<N * top_k, (I / 128) * 32, 0, s>>>(sec4, desc, layer_base, idx, gu, I, lim, ps, out, slab_ptrs, inv);
}

void pm_launch_moe_grouped_f32(bool dn, const GroupWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base,
                               const uint8_t* const* slab_ptrs, int P, int top_k, int rows, int K, int I,
                               const float* act, float* out, const uint32_t* e8p_tab, const uint32_t* trit_tab, cudaStream_t s) {
    const int max_tiles = std::min(w.max_tiles, std::min(P, P / kGNT + w.n_exp + 1));
    const dim3 grid((rows + 4 * kGRB - 1) / (4 * kGRB), max_tiles);
    if (dn) k_grouped<true><<<grid, 128, 0, s>>>(sec4, desc, layer_base, slab_ptrs, w.perm, w.tile_e, w.tile_j, w.exp_start, w.exp_cnt, w.ntiles, top_k, rows, K, I, act, out, e8p_tab, trit_tab);
    else k_grouped<false><<<grid, 128, 0, s>>>(sec4, desc, layer_base, slab_ptrs, w.perm, w.tile_e, w.tile_j, w.exp_start, w.exp_cnt, w.ntiles, top_k, rows, K, I, act, out, e8p_tab, trit_tab);
}

void pm_launch_moe_grouped_q8(bool dn, const GroupWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base,
                              const uint8_t* const* slab_ptrs, int P, int top_k, int rows, int K, int I,
                              const Q8Blk* act_q8, float* out, const uint32_t* e8p_tab, const uint32_t* trit_tab, cudaStream_t s) {
    const int gx = (rows + 31) / 32;
    const int max_tiles = std::min(w.max_tiles, std::min(P, P / 8 + w.n_exp + 1));
    if (dn) k_grp_q8_unified<true><<<dim3(gx, max_tiles), 128, 0, s>>>(sec4, desc, layer_base, slab_ptrs, w.perm, w.q8_tile_e, w.q8_tile_off, w.q8_tile_cnt, w.q8_ntiles, top_k, rows, K, I, act_q8, out, e8p_tab, trit_tab);
    else k_grp_q8_unified<false><<<dim3(gx, max_tiles), 128, 0, s>>>(sec4, desc, layer_base, slab_ptrs, w.perm, w.q8_tile_e, w.q8_tile_off, w.q8_tile_cnt, w.q8_ntiles, top_k, rows, K, I, act_q8, out, e8p_tab, trit_tab);
}

}  // namespace strata::q4lite::gpu::detail
