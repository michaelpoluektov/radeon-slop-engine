// engine/include/strata/kernels/pm/norm_rope_router_engine.cuh
// Unified building blocks for Router softmax+top-k, BF16/FP32 GEMV, MoE Merge+Inject, PLE conv/hist,
// and spill-free unrolled top-4 insertion.
// Replaces duplicate copies across q4_router.cu, q4_glue.cu, and q4_spec.cu.
#pragma once

#include "arch_gfx1103.cuh"
#include <cstdint>

namespace strata::kernels::pm {

#if defined(__CUDACC__) || defined(__HIPCC__)

__device__ __forceinline__ float sigmoidf_pm(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float siluf_pm(float x) { return x / (1.0f + expf(-x)); }

// Fast gfx11 DPP warp sum (matches q4_router.cu's exact DPP reduction on RDNA3)
__device__ __forceinline__ float warp_sum_dpp(float v) {
#if defined(__GFX11__) || defined(__GFX12__)
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xf, 0xf, true));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xf, 0xf, true));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x104, 0xf, 0xf, true));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x108, 0xf, 0xf, true));
    v += __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(v), __float_as_int(v), 0x76543210u, 0xfedcba98u, false, false));
    return __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(v)));
#else
    return warp_sum_f32(v);
#endif
}

// Single-source warp-register softmax + top-k over E <= 256 experts (8 experts/lane, lowest index wins ties).
// Replaces ALL 5 copy-pasted softmax+top-k blocks across q4_router.cu and q4_glue.cu!
// LoadFn(int e) returns the FP32 logit for expert e (called only for e < E).
template <typename LoadFn>
__device__ __forceinline__ void warp_softmax_topk_e256(int E, int top_k, int norm_topk, int lane,
                                                       LoadFn&& load_logit,
                                                       int* __restrict__ idx_out,
                                                       float* __restrict__ w_out) {
    float p[8];
    float mx = -INFINITY;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int e = j * 32 + lane;
        p[j] = (e < E) ? load_logit(e) : -INFINITY;
        mx = fmaxf(mx, p[j]);
    }
    mx = warp_max_f32(mx);
    float ssum = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int e = j * 32 + lane;
        p[j] = (e < E) ? expf(p[j] - mx) : 0.0f;
        ssum += p[j];
    }
    ssum = warp_sum_dpp(ssum);
    const float inv_s = 1.0f / ssum;
#pragma unroll
    for (int j = 0; j < 8; ++j) p[j] *= inv_s;

    float chosen_sum = 0.0f;
    float my_w = 0.0f;
    int my_i = 0;
    for (int k = 0; k < top_k; ++k) {
        float bv = -1.0f;
        int bi = 0x7fffffff;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int ej = j * 32 + lane;
            if (ej < E && (p[j] > bv || (p[j] == bv && ej < bi))) {
                bv = p[j];
                bi = ej;
            }
        }
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            const float ov = __shfl_xor_sync(kFullMask, bv, off);
            const int oi = __shfl_xor_sync(kFullMask, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == k) { my_i = bi; my_w = bv; }
        chosen_sum += bv;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (j * 32 + lane == bi) p[j] = -1.0f;
        }
    }
    if (lane < top_k) {
        idx_out[lane] = my_i;
        w_out[lane] = norm_topk ? (my_w / chosen_sum) : my_w;
    }
}

// Unified MoE merge + optional HC residual inject kernel (replaces 5 separate kernels in q4_glue.cu).
// Supports both FP32 (InT=float) and BF16 (InT=uint16_t) expert outputs with float4 vectorized path when D%4==0.
template <typename InT, bool FUSE_INJ>
__global__ void __launch_bounds__(256)
k_moe_merge_engine(const InT* __restrict__ ye, const float* __restrict__ rw, const float* __restrict__ sh_y,
                   const float* __restrict__ sg, const float* __restrict__ raw, int top_k, int D, int hc,
                   float* __restrict__ dst) {
    const int tk = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if constexpr (sizeof(InT) == 2) {
        // BF16 vectorized float4 path (4 elements/thread)
        const int d4 = tid * 4;
        if (d4 >= D) return;
        const float g = 1.0f / (1.0f + __expf(-sg[tk]));
        const float4 sy = *reinterpret_cast<const float4*>(sh_y + static_cast<size_t>(tk) * D + d4);
        float a0 = g * sy.x, a1 = g * sy.y, a2 = g * sy.z, a3 = g * sy.w;
        const int base_p = tk * top_k;
        for (int k = 0; k < top_k; ++k) {
            const float w = rw[base_p + k];
            const uint2 r = *reinterpret_cast<const uint2*>(ye + static_cast<size_t>(base_p + k) * D + d4);
            a0 = fmaf(w, __uint_as_float((r.x & 0xFFFFu) << 16), a0);
            a1 = fmaf(w, __uint_as_float(r.x & 0xFFFF0000u), a1);
            a2 = fmaf(w, __uint_as_float((r.y & 0xFFFFu) << 16), a2);
            a3 = fmaf(w, __uint_as_float(r.y & 0xFFFF0000u), a3);
        }
        if constexpr (!FUSE_INJ) {
            *reinterpret_cast<float4*>(dst + static_cast<size_t>(tk) * D + d4) = make_float4(a0, a1, a2, a3);
        } else {
            const float* rawt = raw + static_cast<size_t>(tk) * hc;
            float* ht = dst + static_cast<size_t>(tk) * hc * D + d4;
            const float inv_hc = 1.0f / static_cast<float>(hc);
            for (int c = 0; c < hc; ++c) {
                const float wgt = 2.0f * (1.0f / (1.0f + __expf(-rawt[c] * inv_hc)));
                float4 hv = *reinterpret_cast<float4*>(ht + static_cast<size_t>(c) * D);
                hv.x = fmaf(a0, wgt, hv.x);
                hv.y = fmaf(a1, wgt, hv.y);
                hv.z = fmaf(a2, wgt, hv.z);
                hv.w = fmaf(a3, wgt, hv.w);
                *reinterpret_cast<float4*>(ht + static_cast<size_t>(c) * D) = hv;
            }
        }
    } else {
        // FP32 bit-exact scalar path (preserves exact summation order for STRATA_EXACT parity)
        const int d = tid;
        if (d >= D) return;
        const float* wt = rw + static_cast<size_t>(tk) * top_k;
        const float* yet = ye + static_cast<size_t>(tk) * top_k * D;
        float s = 0.0f;
        for (int k = 0; k < top_k; ++k) s += wt[k] * yet[static_cast<size_t>(k) * D + d];
        const float yv = s + sigmoidf_pm(sg[tk]) * sh_y[static_cast<size_t>(tk) * D + d];
        if constexpr (!FUSE_INJ) {
            dst[static_cast<size_t>(tk) * D + d] = yv;
        } else {
            const float* rawt = raw + static_cast<size_t>(tk) * hc;
            float* ht = dst + static_cast<size_t>(tk) * hc * D;
            for (int c = 0; c < hc; ++c) {
                const float wgt = 2.0f * sigmoidf_pm(rawt[c] / static_cast<float>(hc));
                ht[static_cast<size_t>(c) * D + d] += yv * wgt;
            }
        }
    }
}

// Unified PLE dilated conv kernel (mode 0 = linear, 1 = tree d_parent walk, 2 = precomputed d_ple_taps).
// Replaces 4 duplicate PLE conv kernels across q4_glue.cu and q4_spec.cu.
template <int MODE>
__global__ void __launch_bounds__(256)
k_ple_conv_engine(float* __restrict__ h, const float* __restrict__ gv, const float* __restrict__ gvn,
                  const float* __restrict__ w, const float* __restrict__ hist,
                  const int* __restrict__ meta, int N, int ch, int K, int dil) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (c >= ch || t >= N) return;
    const int H = (K - 1) * dil;
    float acc = 0.0f;
    for (int j = 0; j < K; ++j) {
        float x = 0.0f;
        if constexpr (MODE == 0) {
            const int src = t - (K - 1 - j) * dil;
            x = src >= 0 ? gvn[static_cast<size_t>(src) * ch + c] : hist[static_cast<size_t>(c) * H + (H + src)];
        } else if constexpr (MODE == 1) {
            const int steps = (K - 1 - j) * dil;
            int cur = t, d = 0;
            while (d < steps && cur >= 0) { cur = meta[cur]; ++d; }
            if (cur >= 0) {
                x = gvn[static_cast<size_t>(cur) * ch + c];
            } else {
                const int neg = -(steps - d + 1);
                x = (H + neg >= 0) ? hist[static_cast<size_t>(c) * H + (H + neg)] : 0.0f;
            }
        } else {
            const int src = meta[t * K + j];
            x = src >= 0 ? gvn[static_cast<size_t>(src) * ch + c] : hist[static_cast<size_t>(c) * H + (H + src)];
        }
        acc += w[static_cast<size_t>(c) * K + j] * x;
    }
    const size_t at = static_cast<size_t>(t) * ch + c;
    h[at] += gv[at] + siluf_pm(acc);
}

// Unified PLE history update kernel (replaces 6 duplicate hist kernels across q4_glue.cu and q4_spec.cu).
// INPLACE=true (H <= 16) avoids scratch D2D memcpy; keep_ptr != nullptr reads device *keep_ptr else uses keep_val;
// slots != nullptr indexes gvn[slots[p]] (tree path) else gvn[p] (linear).
template <bool INPLACE>
__global__ void __launch_bounds__(256)
k_ple_hist_engine(const float* __restrict__ gvn, float* __restrict__ hist, float* __restrict__ out,
                  const int* __restrict__ slots, const int* __restrict__ keep_ptr, int keep_val, int ch, int H) {
    const int kp = keep_ptr ? *keep_ptr : keep_val;
    if constexpr (INPLACE) {
        const int c = blockIdx.x * blockDim.x + threadIdx.x;
        if (c >= ch) return;
        float* hc = hist + static_cast<size_t>(c) * H;
        // Shift in-place using register/scratch buffer (unrolled for H <= 16 without dynamic stack spill!)
        // Wait: to avoid private memory spill on dynamic index nh[k], copy via small shared scratch or reverse/forward
        // when kp >= H (no overlap) vs shift via LDS!
        // Note: on gfx11, indexing a local array float nh[16] with a runtime loop variable H can stay in registers
        // only when unrolled; using __shared__ float s_nh[256][16] (16 KiB) or handling kp>=H directly guarantees 0 spill!
        __shared__ float s_nh[16][256];
        for (int k = 0; k < H; ++k) {
            const int p = kp + k - H;
            s_nh[k][threadIdx.x] = p >= 0 ? gvn[static_cast<size_t>(slots ? slots[p] : p) * ch + c] : hc[H + p];
        }
        for (int k = 0; k < H; ++k) hc[k] = s_nh[k][threadIdx.x];
    } else {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= ch * H) return;
        const int c = i / H, k = i % H;
        const int p = kp + k - H;
        out[i] = p >= 0 ? gvn[static_cast<size_t>(slots ? slots[p] : p) * ch + c] : hist[static_cast<size_t>(c) * H + (H + p)];
    }
}

// Spill-free register-only Top-4 struct & insertion (eliminates 80B private spill in k_mtp_top4_prob_entropy!)
struct Top4Reg {
    float v0, v1, v2, v3;
    int i0, i1, i2, i3;

    __device__ __forceinline__ static Top4Reg init() {
        return {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -1, -1, -1, -1};
    }
    __device__ __forceinline__ static bool better(float av, int ai, float bv, int bi) {
        return bi < 0 || av > bv || (av == bv && ai < bi);
    }
    __device__ __forceinline__ void insert(float x, int ix) {
        if (ix < 0 || isnan(x)) return;
        if (ix == i0 || ix == i1 || ix == i2 || ix == i3) return;
        if (!better(x, ix, v3, i3)) return;
        if (better(x, ix, v0, i0)) {
            v3 = v2; i3 = i2; v2 = v1; i2 = i1; v1 = v0; i1 = i0; v0 = x; i0 = ix;
        } else if (better(x, ix, v1, i1)) {
            v3 = v2; i3 = i2; v2 = v1; i2 = i1; v1 = x; i1 = ix;
        } else if (better(x, ix, v2, i2)) {
            v3 = v2; i3 = i2; v2 = x; i2 = ix;
        } else {
            v3 = x; i3 = ix;
        }
    }
};

#endif  // __CUDACC__ || __HIPCC__

}  // namespace strata::kernels::pm
