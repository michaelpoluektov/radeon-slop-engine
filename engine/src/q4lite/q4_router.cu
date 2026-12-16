// src/q4lite/q4_router.cu - see q4_router.hpp.
// P3 + P6: Unified strip-mined FP32/BF16 router & pair GEMV kernels (collapses 43 -> 13 kernels!),
// single-source pm::warp_softmax_topk_e256, RDNA3 non-temporal weight loads for N<=8 (#8 A2),
// and model-driven pm::select_router_wmma (BF16 WMMA crossover at N>=16).
#include "q4_router.hpp"
#include "q4_halo.hpp"
#include "strata/kernels/pm/norm_rope_router_engine.cuh"
#include "strata/kernels/pm/pm_dispatch.hpp"

#include <cstdint>
#include <cstdlib>

namespace strata::q4lite::gpu {

namespace pm = strata::kernels::pm;

namespace {

template <typename WtT, int NT, bool USE_NT_LOAD>
__device__ __forceinline__ void row_dot_strip(const WtT* __restrict__ w, const float* __restrict__ x,
                                              int D, int nv, int lane, float (&acc)[NT]) {
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    if constexpr (sizeof(WtT) == 4) {
        const int n4 = D >> 2;
        for (int i = lane; i < n4; i += 32) {
            const float4 a = pm::ld_f4<USE_NT_LOAD>(reinterpret_cast<const float4*>(w) + i);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (t < nv) {
                    const float4 b = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * D)[i];
                    acc[t] += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
                }
            }
        }
    } else {
        const int n8 = D >> 3;
#pragma unroll 2
        for (int i = lane; i < n8; i += 32) {
            const uint4 w4 = pm::ld_u4<USE_NT_LOAD>(reinterpret_cast<const uint4*>(w) + i);
            const float2 f0 = pm::bf16x2_to_f32x2(w4.x);
            const float2 f1 = pm::bf16x2_to_f32x2(w4.y);
            const float2 f2 = pm::bf16x2_to_f32x2(w4.z);
            const float2 f3 = pm::bf16x2_to_f32x2(w4.w);
            const float wf[8] = {f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y};
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (t < nv) {
                    const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * D) + 2 * i;
                    const float4 x0 = xp[0], x1 = xp[1];
                    acc[t] = fmaf(wf[0], x0.x, fmaf(wf[1], x0.y, fmaf(wf[2], x0.z, fmaf(wf[3], x0.w, acc[t]))));
                    acc[t] = fmaf(wf[4], x1.x, fmaf(wf[5], x1.y, fmaf(wf[6], x1.z, fmaf(wf[7], x1.w, acc[t]))));
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t)
        if (t < nv) acc[t] = pm::warp_sum_dpp(acc[t]);
}

// Unified fused router kernel for both FP32 (float) and BF16 (uint16_t) weights.
// NT_MAX = 1 (single-token fast path) or 8 (strip-mined in 4-token chunks -> <=48 VGPR, 1 counter per 8 tokens!).
template <typename WtT, int NT_MAX>
__global__ void __launch_bounds__(256)
k_router_unified(const WtT* __restrict__ gate, const float* __restrict__ x, const float* __restrict__ sgw,
                 int E, int D, int top_k, int norm_topk, int N,
                 float* __restrict__ logits, float* __restrict__ sg,
                 int* __restrict__ out_idx, float* __restrict__ out_w, unsigned int* __restrict__ ctr) {
    constexpr int kStrip = (NT_MAX == 1) ? 1 : 4;
    __shared__ int is_last;
    const int tok0 = static_cast<int>(blockIdx.y) * NT_MAX;
    const int nv = min(NT_MAX, N - tok0);
    if (nv <= 0) return;
    x += static_cast<size_t>(tok0) * D;
    logits += static_cast<size_t>(tok0) * E;
    sg += tok0;
    out_idx += static_cast<size_t>(tok0) * top_k;
    out_w += static_cast<size_t>(tok0) * top_k;
    ctr += blockIdx.y;

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (static_cast<int>(blockIdx.x) < E / 8) {
        const int row = static_cast<int>(blockIdx.x) * 8 + warp;
        const WtT* wrow = gate + static_cast<size_t>(row) * D;
        for (int s0 = 0; s0 < nv; s0 += kStrip) {
            const int sv = min(kStrip, nv - s0);
            float v[kStrip];
            row_dot_strip<WtT, kStrip, (NT_MAX == 1)>(wrow, x + static_cast<size_t>(s0) * D, D, sv, lane, v);
            if (lane == 0) {
#pragma unroll
                for (int t = 0; t < kStrip; ++t)
                    if (t < sv) logits[static_cast<size_t>(s0 + t) * E + row] = v[t];
            }
        }
    } else if (warp < nv) {
        float v1[1];
        row_dot_strip<float, 1, false>(sgw, x + static_cast<size_t>(warp) * D, D, 1, lane, v1);
        if (lane == 0) sg[warp] = v1[0];
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        is_last = (atomicAdd(ctr, 1u) == gridDim.x - 1) ? 1 : 0;
    }
    __syncthreads();
    if (!is_last) return;
    __threadfence();

    if (warp < nv) {
        const float* lg_t = logits + static_cast<size_t>(warp) * E;
        pm::warp_softmax_topk_e256(
            E, top_k, norm_topk, lane,
            [&](int e) { return pm::ld_val<true>(lg_t + e); },
            out_idx + static_cast<size_t>(warp) * top_k,
            out_w + static_cast<size_t>(warp) * top_k);
    }
    __syncthreads();
    if (threadIdx.x == 0) *ctr = 0;
}

// Unified single/pair BF16/FP32 GEMV with strip-mined NT_TILE in {1, 4} (replaces 24 kernels -> 6!)
template <typename WtT, bool PAIR, int NT_TILE>
__global__ void __launch_bounds__(256)
k_gemv_dense_wt(const WtT* __restrict__ A, const WtT* __restrict__ B, int rows_each, int D, int N,
                const float* __restrict__ x, float* __restrict__ out_a, float* __restrict__ out_b) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = static_cast<int>(blockIdx.x) * 8 + warp;
    const int lim = PAIR ? (2 * rows_each) : rows_each;
    if (r >= lim) return;
    const int tok0 = static_cast<int>(blockIdx.y) * NT_TILE;
    const int nv = min(NT_TILE, N - tok0);
    if (nv <= 0) return;
    const bool isb = PAIR && (r >= rows_each);
    const int row = isb ? (r - rows_each) : r;
    const WtT* wrow = (isb ? B : A) + static_cast<size_t>(row) * D;
    float v[NT_TILE];
    row_dot_strip<WtT, NT_TILE, (NT_TILE == 1)>(wrow, x + static_cast<size_t>(tok0) * D, D, nv, lane, v);
    if (lane == 0) {
        float* dst = (isb ? out_b : out_a) + static_cast<size_t>(tok0) * rows_each + row;
#pragma unroll
        for (int t = 0; t < NT_TILE; ++t)
            if (t < nv) dst[static_cast<size_t>(t) * rows_each] = v[t];
    }
}

#if defined(STRATA_USE_HIP)
__device__ __forceinline__ int rtr_wmma_row(int i, int lane) { return (i << 1) + (lane >> 4); }

template <bool PAIR>
__global__ void __launch_bounds__(128)
k_gemm_bf16_wmma_hilo(const uint16_t* __restrict__ A, const uint16_t* __restrict__ B,
                      int rows_a, int D, int N, const float* __restrict__ x,
                      float* __restrict__ out_a, float* __restrict__ out_b) {
#if defined(__GFX11__)
    __shared__ uint4 xh_sh[2][2][2][64];   // 8 KiB
    __shared__ uint4 xl_sh[2][2][2][64];   // 8 KiB (total 16 KiB, 2+ CTAs/CU)

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    const int l16 = lane & 15;
    const int total_rows = PAIR ? (2 * rows_a) : rows_a;
    const int grow0 = (static_cast<int>(blockIdx.x) * 4 + warp) * 16;
    const int tok0 = static_cast<int>(blockIdx.y) * 64;
    const int nkt = D >> 5;
    const int lt = tid >> 1, lh = tid & 1;
    const int tk_clamped = min(tok0 + lt, N - 1);
    const float* x_base = x + static_cast<size_t>(tk_clamped) * D + lh * 16;

    auto load_x_tile = [&](int buf, int kt) {
        const float4* xp = reinterpret_cast<const float4*>(x_base + kt * 32);
        const float4 f0 = xp[0], f1 = xp[1], f2 = xp[2], f3 = xp[3];
        const float fv[16] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w, f2.x, f2.y, f2.z, f2.w, f3.x, f3.y, f3.z, f3.w};
        uint16_t h[16], lo[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            h[i] = pm::f32_to_bf16_rn(fv[i]);
            lo[i] = pm::f32_to_bf16_rn(fv[i] - pm::bf16_to_f32(h[i]));
        }
        uint4 u0, u1, l0, l1;
        __builtin_memcpy(&u0, h, 16);
        __builtin_memcpy(&u1, h + 8, 16);
        __builtin_memcpy(&l0, lo, 16);
        __builtin_memcpy(&l1, lo + 8, 16);
        xh_sh[buf][lh][0][lt] = u0;
        xh_sh[buf][lh][1][lt] = u1;
        xl_sh[buf][lh][0][lt] = l0;
        xl_sh[buf][lh][1][lt] = l1;
    };

    load_x_tile(0, 0);
    __syncthreads();

    const bool isb = PAIR && (grow0 >= rows_a);
    const int row0 = isb ? (grow0 - rows_a) : grow0;
    const int wr = min(row0 + l16, rows_a - 1);
    const uint16_t* w_base = (isb ? B : A) + static_cast<size_t>(wr) * D;

    pm::facc_t acc[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) acc[q] = pm::facc_t{0, 0, 0, 0, 0, 0, 0, 0};

#pragma unroll 1
    for (int kt = 0; kt < nkt; ++kt) {
        const int cur = kt & 1, nxt = cur ^ 1;
        if (kt + 1 < nkt) load_x_tile(nxt, kt + 1);
        const uint4* wp = reinterpret_cast<const uint4*>(w_base + kt * 32);
        pm::bf16frag_t wa0, wa1;
        {
            uint4 p0[2] = {wp[0], wp[1]};
            uint4 p1[2] = {wp[2], wp[3]};
            __builtin_memcpy(&wa0, p0, 32);
            __builtin_memcpy(&wa1, p1, 32);
        }
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            const pm::bf16frag_t& wa = (kh == 0) ? wa0 : wa1;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int idx = q * 16 + l16;
                pm::bf16frag_t bh, bl;
                uint4 ph[2] = {xh_sh[cur][kh][0][idx], xh_sh[cur][kh][1][idx]};
                uint4 pl[2] = {xl_sh[cur][kh][0][idx], xl_sh[cur][kh][1][idx]};
                __builtin_memcpy(&bh, ph, 32);
                __builtin_memcpy(&bl, pl, 32);
                acc[q] = pm::wmma_f32_bf16(wa, bh, acc[q]);
                acc[q] = pm::wmma_f32_bf16(wa, bl, acc[q]);
            }
        }
        __syncthreads();
    }
    if (grow0 < total_rows) {
        float* dst = isb ? out_b : out_a;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int tk = tok0 + q * 16 + l16;
            if (tk < N) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int r = row0 + rtr_wmma_row(i, lane);
                    if (r < rows_a) dst[static_cast<size_t>(tk) * rows_a + r] = acc[q][i];
                }
            }
        }
    }
#else
    (void)A; (void)B; (void)rows_a; (void)D; (void)N; (void)x; (void)out_a; (void)out_b;
#endif
}

bool bf16_wmma_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_Q4_BF16_WMMA");
        if (e && e[0] == '0') return false;
        const char* ex = std::getenv("STRATA_EXACT");
        if (ex && ex[0] != '\0' && ex[0] != '0') return false;
        return halo_q4_is_gfx1103();
    }();
    return on;
}

__global__ void __launch_bounds__(256)
#if defined(__GFX11__)
__attribute__((amdgpu_waves_per_eu(8, 8)))
#endif
k_router_prefill_bf16_wmma(const uint16_t* __restrict__ gate, const float* __restrict__ x,
                           const float* __restrict__ sgw, int D, int top_k, int norm_topk, int N,
                           float* __restrict__ sg_out, int* __restrict__ idx_out, float* __restrict__ w_out) {
#if defined(__GFX11__)
    __shared__ __align__(16) union {
        struct {
            uint4 xh[2][2][32][3];
            uint4 xl[2][2][32][3];
        } k;
        float slog[32][256];
    } smem;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    const int l16 = lane & 15, r0 = lane >> 4;
    const int tok0 = static_cast<int>(blockIdx.x) * 32;
    const int nkt = D >> 5;
    const int lt = tid >> 3, lc = tid & 7;
    const int tk_clamped = min(tok0 + lt, N - 1);
    const float* x_row = x + static_cast<size_t>(tk_clamped) * D + lc * 4;
    const float* sw_base = sgw + lc * 4;
    const int kh_st = lc >> 2, sub_st = lc & 3;

    float sg_acc = 0.0f;
    auto load_x_tile = [&](int buf, int kt) {
        const float4 xv = *reinterpret_cast<const float4*>(x_row + kt * 32);
        const float4 sw = *reinterpret_cast<const float4*>(sw_base + kt * 32);
        sg_acc = fmaf(xv.x, sw.x, fmaf(xv.y, sw.y, fmaf(xv.z, sw.z, fmaf(xv.w, sw.w, sg_acc))));
        const uint16_t h0 = pm::f32_to_bf16_rn(xv.x);
        const uint16_t h1 = pm::f32_to_bf16_rn(xv.y);
        const uint16_t h2 = pm::f32_to_bf16_rn(xv.z);
        const uint16_t h3 = pm::f32_to_bf16_rn(xv.w);
        const uint2 uh = make_uint2(static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16),
                                    static_cast<uint32_t>(h2) | (static_cast<uint32_t>(h3) << 16));
        reinterpret_cast<uint2*>(&smem.k.xh[buf][kh_st][lt][0])[sub_st] = uh;
        const uint16_t l0 = pm::f32_to_bf16_rn(xv.x - pm::bf16_to_f32(h0));
        const uint16_t l1 = pm::f32_to_bf16_rn(xv.y - pm::bf16_to_f32(h1));
        const uint16_t l2 = pm::f32_to_bf16_rn(xv.z - pm::bf16_to_f32(h2));
        const uint16_t l3 = pm::f32_to_bf16_rn(xv.w - pm::bf16_to_f32(h3));
        const uint2 ul = make_uint2(static_cast<uint32_t>(l0) | (static_cast<uint32_t>(l1) << 16),
                                    static_cast<uint32_t>(l2) | (static_cast<uint32_t>(l3) << 16));
        reinterpret_cast<uint2*>(&smem.k.xl[buf][kh_st][lt][0])[sub_st] = ul;
    };

    load_x_tile(0, 0);
    __syncthreads();

    const uint16_t* w_base0 = gate + static_cast<size_t>(warp * 32 + l16) * D;
    const uint16_t* w_base1 = gate + static_cast<size_t>(warp * 32 + 16 + l16) * D;

    pm::facc_t acc00 = {0, 0, 0, 0, 0, 0, 0, 0};
    pm::facc_t acc10 = {0, 0, 0, 0, 0, 0, 0, 0};
    pm::facc_t acc01 = {0, 0, 0, 0, 0, 0, 0, 0};
    pm::facc_t acc11 = {0, 0, 0, 0, 0, 0, 0, 0};

#pragma unroll 1
    for (int kt = 0; kt < nkt; ++kt) {
        const int cur = kt & 1, nxt = cur ^ 1;
        if (kt + 1 < nkt) load_x_tile(nxt, kt + 1);
        const uint4* wp0 = reinterpret_cast<const uint4*>(w_base0 + kt * 32);
        const uint4* wp1 = reinterpret_cast<const uint4*>(w_base1 + kt * 32);
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            pm::bf16frag_t wa0, wa1, bh0, bh1, bl0, bl1;
            {
                const uint4 p0[2] = {wp0[2 * kh], wp0[2 * kh + 1]};
                const uint4 p1[2] = {wp1[2 * kh], wp1[2 * kh + 1]};
                __builtin_memcpy(&wa0, p0, 32);
                __builtin_memcpy(&wa1, p1, 32);
            }
            {
                const uint4 ph0[2] = {smem.k.xh[cur][kh][l16][0], smem.k.xh[cur][kh][l16][1]};
                const uint4 ph1[2] = {smem.k.xh[cur][kh][16 + l16][0], smem.k.xh[cur][kh][16 + l16][1]};
                __builtin_memcpy(&bh0, ph0, 32);
                __builtin_memcpy(&bh1, ph1, 32);
            }
            acc00 = pm::wmma_f32_bf16(wa0, bh0, acc00);
            acc10 = pm::wmma_f32_bf16(wa1, bh0, acc10);
            acc01 = pm::wmma_f32_bf16(wa0, bh1, acc01);
            acc11 = pm::wmma_f32_bf16(wa1, bh1, acc11);
            {
                const uint4 pl0[2] = {smem.k.xl[cur][kh][l16][0], smem.k.xl[cur][kh][l16][1]};
                const uint4 pl1[2] = {smem.k.xl[cur][kh][16 + l16][0], smem.k.xl[cur][kh][16 + l16][1]};
                __builtin_memcpy(&bl0, pl0, 32);
                __builtin_memcpy(&bl1, pl1, 32);
            }
            acc00 = pm::wmma_f32_bf16(wa0, bl0, acc00);
            acc10 = pm::wmma_f32_bf16(wa1, bl0, acc10);
            acc01 = pm::wmma_f32_bf16(wa0, bl1, acc01);
            acc11 = pm::wmma_f32_bf16(wa1, bl1, acc11);
        }
        __syncthreads();
    }

    sg_acc += __shfl_xor(sg_acc, 4);
    sg_acc += __shfl_xor(sg_acc, 2);
    sg_acc += __shfl_xor(sg_acc, 1);
    if (lc == 0 && tok0 + lt < N) sg_out[tok0 + lt] = sg_acc;

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r_lo = warp * 32 + (i << 1) + r0;
        const int r_hi = r_lo + 16;
        smem.slog[l16][r_lo] = acc00[i];
        smem.slog[l16][r_hi] = acc10[i];
        smem.slog[16 + l16][r_lo] = acc01[i];
        smem.slog[16 + l16][r_hi] = acc11[i];
    }
    __syncthreads();

#pragma unroll 1
    for (int dt = 0; dt < 4; ++dt) {
        const int tok_loc = warp * 4 + dt;
        const int tk = tok0 + tok_loc;
        if (tk >= N) break;
        pm::warp_softmax_topk_e256(
            256, top_k, norm_topk, lane,
            [&](int e) { return smem.slog[tok_loc][e]; },
            idx_out + static_cast<size_t>(tk) * top_k,
            w_out + static_cast<size_t>(tk) * top_k);
    }
#else
    (void)gate; (void)x; (void)sgw; (void)D; (void)top_k; (void)norm_topk; (void)N; (void)sg_out; (void)idx_out; (void)w_out;
#endif
}
#endif

}  // namespace

bool router_fused_ok(int E, int D, int top_k, int N) { return E % 8 == 0 && E <= 256 && D % 128 == 0 && top_k <= 16 && N >= 1 && N <= 16; }
bool router_fused_ok_halo(int E, int D, int top_k, int N) { return E % 8 == 0 && E <= 256 && D % 128 == 0 && top_k <= 16 && N >= 1 && N <= 256; }

bool router_prefill_bf16_wmma_ok(int E, int D, int top_k, int N) {
#if defined(STRATA_USE_HIP)
    return (D & 31) == 0 && top_k >= 1 && top_k <= 16 && bf16_wmma_enabled() && pm::select_router_wmma(E, D, N);
#else
    (void)E; (void)D; (void)top_k; (void)N;
    return false;
#endif
}

void router_prefill_bf16_wmma(const uint16_t* gate, const float* x, const float* sgw, int E, int D, int top_k, bool norm_topk, int N, float* sg, int* idx, float* w, cudaStream_t s) {
#if defined(STRATA_USE_HIP)
    (void)E;
    const unsigned blocks = static_cast<unsigned>((N + 31) / 32);
    k_router_prefill_bf16_wmma<<<blocks, 256, 0, s>>>(gate, x, sgw, D, top_k, norm_topk ? 1 : 0, N, sg, idx, w);
#else
    (void)gate; (void)x; (void)sgw; (void)E; (void)D; (void)top_k; (void)norm_topk; (void)N; (void)sg; (void)idx; (void)w; (void)s;
#endif
}

void router_fused(const float* gate, const float* x, const float* sgw, int E, int D, int top_k, bool norm_topk, int N, float* logits, float* sg, int* idx, float* w, unsigned int* ctr, cudaStream_t s) {
    const int ntk = norm_topk ? 1 : 0;
    const unsigned gx = static_cast<unsigned>(E / 8 + 1);
    if (N == 1) {
        k_router_unified<float, 1><<<dim3(gx, 1u), 256, 0, s>>>(gate, x, sgw, E, D, top_k, ntk, N, logits, sg, idx, w, ctr);
    } else {
        k_router_unified<float, 8><<<dim3(gx, static_cast<unsigned>((N + 7) / 8)), 256, 0, s>>>(gate, x, sgw, E, D, top_k, ntk, N, logits, sg, idx, w, ctr);
    }
}

void router_fused_bf16(const uint16_t* gate, const float* x, const float* sgw, int E, int D, int top_k, bool norm_topk, int N, float* logits, float* sg, int* idx, float* w, unsigned int* ctr, cudaStream_t s) {
    const int ntk = norm_topk ? 1 : 0;
    const unsigned gx = static_cast<unsigned>(E / 8 + 1);
    if (N == 1) {
        k_router_unified<uint16_t, 1><<<dim3(gx, 1u), 256, 0, s>>>(gate, x, sgw, E, D, top_k, ntk, N, logits, sg, idx, w, ctr);
    } else {
        k_router_unified<uint16_t, 8><<<dim3(gx, static_cast<unsigned>((N + 7) / 8)), 256, 0, s>>>(gate, x, sgw, E, D, top_k, ntk, N, logits, sg, idx, w, ctr);
    }
}

void gemv_bf16(const uint16_t* W, int rows, int D, const float* x, int N, float* out, cudaStream_t s) {
#if defined(STRATA_USE_HIP)
    if (N >= 16 && (D & 31) == 0 && bf16_wmma_enabled()) {
        k_gemm_bf16_wmma_hilo<false><<<dim3(static_cast<unsigned>((rows + 63) / 64), static_cast<unsigned>((N + 63) / 64)), 128, 0, s>>>(
            W, nullptr, rows, D, N, x, out, nullptr);
        return;
    }
#endif
    const unsigned gx = static_cast<unsigned>((rows + 7) / 8);
    if (N == 1) {
        k_gemv_dense_wt<uint16_t, false, 1><<<dim3(gx, 1u), 256, 0, s>>>(W, nullptr, rows, D, N, x, out, nullptr);
    } else {
        k_gemv_dense_wt<uint16_t, false, 4><<<dim3(gx, static_cast<unsigned>((N + 3) / 4)), 256, 0, s>>>(W, nullptr, rows, D, N, x, out, nullptr);
    }
}

void gemv_bf16_pair(const uint16_t* A, const uint16_t* B, int rows_each, int D, const float* x, int N, float* out_a, float* out_b, cudaStream_t s) {
#if defined(STRATA_USE_HIP)
    if (N >= 16 && (D & 31) == 0 && (rows_each & 15) == 0 && bf16_wmma_enabled()) {
        k_gemm_bf16_wmma_hilo<true><<<dim3(static_cast<unsigned>((2 * rows_each + 63) / 64), static_cast<unsigned>((N + 63) / 64)), 128, 0, s>>>(
            A, B, rows_each, D, N, x, out_a, out_b);
        return;
    }
#endif
    const unsigned gx = static_cast<unsigned>((2 * rows_each + 7) / 8);
    if (N == 1) {
        k_gemv_dense_wt<uint16_t, true, 1><<<dim3(gx, 1u), 256, 0, s>>>(A, B, rows_each, D, N, x, out_a, out_b);
    } else {
        k_gemv_dense_wt<uint16_t, true, 4><<<dim3(gx, static_cast<unsigned>((N + 3) / 4)), 256, 0, s>>>(A, B, rows_each, D, N, x, out_a, out_b);
    }
}

void gemv_f32_pair(const float* A, const float* B, int rows_each, int D, const float* x, int N, float* out_a, float* out_b, cudaStream_t s) {
    const unsigned gx = static_cast<unsigned>((2 * rows_each + 7) / 8);
    if (N == 1) {
        k_gemv_dense_wt<float, true, 1><<<dim3(gx, 1u), 256, 0, s>>>(A, B, rows_each, D, N, x, out_a, out_b);
    } else {
        k_gemv_dense_wt<float, true, 4><<<dim3(gx, static_cast<unsigned>((N + 3) / 4)), 256, 0, s>>>(A, B, rows_each, D, N, x, out_a, out_b);
    }
}

}  // namespace strata::q4lite::gpu
