// src/q4lite/q4_glue.cu - see q4_glue.hpp.
// P6: Unified pm::k_moe_merge_engine (5 -> 4 instantiations, shared body), pm::k_ple_hist_engine,
//     ple_conv_only reuse from q4_spec.hpp, and pm::warp_softmax_topk_e256 fast path in route_topk.
#include "q4_glue.hpp"
#include "q4_spec.hpp"

#include <cstdint>
#include <cstdlib>

#include "ling32_dev.cuh"
#include "ling32_kernels.hpp"
#include "strata/kernels/pm/codec_traits.cuh"
#include "strata/kernels/pm/norm_rope_router_engine.cuh"

namespace strata::q4lite::gpu {

namespace pm = strata::kernels::pm;

namespace {

// block-wide sum of v over blockDim.x threads (<= 1024); deterministic fixed-order warp fold
__device__ __forceinline__ float block_sum(float v, float* sh) {
    v = pm::warp_sum_f32(v);
    const int w = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
    __syncthreads();
    if ((threadIdx.x & 31) == 0) sh[w] = v;
    __syncthreads();
    float r = 0.0f;
    for (int i = 0; i < nw; ++i) r += sh[i];
    return r;
}

__global__ void hc_norm_kernel(const float* h, const float* __restrict__ w, int hc, int D, float eps, float* hn) {
    __shared__ float sh[32];
    const size_t base = (static_cast<size_t>(blockIdx.x) * hc + blockIdx.y) * D;
    const size_t wb = static_cast<size_t>(blockIdx.y) * D;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) { const float v = h[base + d]; ss += v * v; }
    ss = block_sum(ss, sh);
    const float r = rsqrtf(ss / static_cast<float>(D) + eps);
    for (int d = threadIdx.x; d < D; d += blockDim.x) hn[base + d] = h[base + d] * r * (1.0f + w[wb + d]);
}

__global__ void hc_down_act_kernel(float* __restrict__ t, int total, float inv_hc) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) t[i] = pm::siluf_pm(t[i] * inv_hc);
}

__global__ void hc_mix_kernel(const float* __restrict__ u, const float* __restrict__ hn, int hc, int D, float* __restrict__ x) {
    const int t = blockIdx.y, d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    float s = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const size_t at = (static_cast<size_t>(t) * hc + c) * D + d;
        s += pm::sigmoidf_pm(u[at]) * hn[at];
    }
    x[static_cast<size_t>(t) * D + d] = s / static_cast<float>(hc);
}

__global__ void hc_inject_kernel(float* __restrict__ h, const float* __restrict__ y, const float* __restrict__ raw, int hc, int D) {
    const int t = blockIdx.y, d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    const float yv = y[static_cast<size_t>(t) * D + d];
    for (int c = 0; c < hc; ++c) {
        const float wgt = 2.0f * pm::sigmoidf_pm(raw[t * hc + c] / static_cast<float>(hc));
        h[(static_cast<size_t>(t) * hc + c) * D + d] += yv * wgt;
    }
}

__global__ void hc_repeat_kernel(const float* __restrict__ x, int hc, int D, float* __restrict__ h) {
    const int t = blockIdx.y, d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    const float v = x[static_cast<size_t>(t) * D + d];
    for (int c = 0; c < hc; ++c) h[(static_cast<size_t>(t) * hc + c) * D + d] = v;
}

__global__ void __launch_bounds__(64)
k_bw_embed_fwht_hc_s8k(const uint8_t* __restrict__ emb, int D, const int* __restrict__ ids, int N, int hc, float* __restrict__ h) {
    const int t = static_cast<int>(blockIdx.x);
    const int sb = static_cast<int>(blockIdx.y);
    if (t >= N) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int id = ids[t];
    const int nsb = D >> 8;
    const uint8_t* blk = emb + (static_cast<size_t>(id) * nsb + sb) * 262u;
    const int g = warp * 2 + (lane >> 4);
    const float eff = pm::sb_eff_scale<false>(blk, g);
    const int off = warp * 128 + lane * 4;
    const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 6 + off);
    float v[4] = {
        static_cast<float>(qs[0]) * eff,
        static_cast<float>(qs[1]) * eff,
        static_cast<float>(qs[2]) * eff,
        static_cast<float>(qs[3]) * eff
    };
    strata::ling32::gpu::dev::fwht128_warp(v, lane);
    const int d = sb * 256 + off;
    const float4 v4 = make_float4(v[0], v[1], v[2], v[3]);
    for (int c = 0; c < hc; ++c) {
        *reinterpret_cast<float4*>(h + (static_cast<size_t>(t) * hc + c) * D + d) = v4;
    }
}

// Unified route_topk using single-source pm::warp_softmax_topk_e256 for E <= 256 (zero LDS, 1 warp/tok),
// with generic block fallback only for E > 256.
__global__ void __launch_bounds__(256)
route_topk_kernel(const float* __restrict__ logits, int E, int top_k, int norm_topk, int* __restrict__ idx, float* __restrict__ w) {
    const int t = blockIdx.x;
    const float* lg = logits + static_cast<size_t>(t) * E;
    if (E <= 256) {
        if (threadIdx.x >= 32) return;
        pm::warp_softmax_topk_e256(
            E, top_k, norm_topk, threadIdx.x,
            [&](int e) { return lg[e]; },
            idx + static_cast<size_t>(t) * top_k,
            w + static_cast<size_t>(t) * top_k);
        return;
    }
    extern __shared__ float sm[];
    float* p = sm;
    float* redv = sm + E;
    int* redi = reinterpret_cast<int*>(sm + E + 32);
    const int e = threadIdx.x;
    float m = -INFINITY;
    for (int j = e; j < E; j += blockDim.x) m = fmaxf(m, lg[j]);
    m = pm::warp_max_f32(m);
    if ((e & 31) == 0) redv[e >> 5] = m;
    __syncthreads();
    m = -INFINITY;
    for (int i = 0; i < ((blockDim.x + 31) >> 5); ++i) m = fmaxf(m, redv[i]);
    __syncthreads();
    float ssum = 0.0f;
    for (int j = e; j < E; j += blockDim.x) {
        const float ex = expf(lg[j] - m);
        p[j] = ex;
        ssum += ex;
    }
    ssum = block_sum(ssum, redv);
    __syncthreads();
    for (int j = e; j < E; j += blockDim.x) p[j] /= ssum;
    __syncthreads();
    float chosen_sum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        float mv = -1.0f;
        int mi = 0x7fffffff;
        for (int j = e; j < E; j += blockDim.x) {
            if (p[j] > mv || (p[j] == mv && j < mi)) { mv = p[j]; mi = j; }
        }
        for (int off = 16; off >= 1; off >>= 1) {
            const float ov = __shfl_xor_sync(pm::kFullMask, mv, off);
            const int oi = __shfl_xor_sync(pm::kFullMask, mi, off);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if ((e & 31) == 0) { redv[e >> 5] = mv; redi[e >> 5] = mi; }
        __syncthreads();
        mv = -2.0f; mi = 0x7fffffff;
        for (int i = 0; i < ((blockDim.x + 31) >> 5); ++i)
            if (redv[i] > mv || (redv[i] == mv && redi[i] < mi)) { mv = redv[i]; mi = redi[i]; }
        __syncthreads();
        if (e == 0) {
            idx[static_cast<size_t>(t) * top_k + k] = mi;
            w[static_cast<size_t>(t) * top_k + k] = mv;
        }
        if (e == 0 && mi < E) p[mi] = -1.0f;
        chosen_sum += mv;
        __syncthreads();
    }
    if (norm_topk && e < top_k) w[static_cast<size_t>(t) * top_k + e] /= chosen_sum;
}

__global__ void ple_gate_kernel(const float* key_n, const float* __restrict__ q_n, const float* __restrict__ value, int hc, int D, float* gv) {
    __shared__ float sh[32];
    const int c = blockIdx.x, t = blockIdx.y;
    const size_t base = (static_cast<size_t>(t) * hc + c) * D;
    float acc = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) acc += key_n[base + d] * q_n[base + d];
    acc = block_sum(acc, sh);
    float gate = acc / sqrtf(static_cast<float>(D));
    const float sgn = gate > 0.0f ? 1.0f : (gate < 0.0f ? -1.0f : 0.0f);
    gate = sqrtf(fmaxf(fabsf(gate), 1e-6f)) * sgn;
    const float sg = pm::sigmoidf_pm(gate);
    for (int d = threadIdx.x; d < D; d += blockDim.x) gv[base + d] = sg * value[static_cast<size_t>(t) * D + d];
}

// ---- multi-block argmax
constexpr int kArgSlots = 4096, kArgNb = 64, kArgThr = 256;
__device__ float g_arg_v[kArgSlots * kArgNb];
__device__ int g_arg_i[kArgSlots * kArgNb];
__device__ unsigned g_arg_ctr[kArgSlots];

__device__ __forceinline__ void arg_better(float& bv, int& bi, float ov, int oi) {
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
}

__global__ void __launch_bounds__(kArgThr) k_argmax_par(const float* __restrict__ logits, int V, int per_block, int* __restrict__ out, int slot) {
    const int row = blockIdx.y, b = blockIdx.x, nb = gridDim.x;
    const int sl = slot + row;
    const float* r = logits + static_cast<size_t>(row) * V;
    const int lo = b * per_block, hi = min(V, lo + per_block);
    float bv = -3.402823466e+38f;
    int bi = 0;
    for (int i = lo + threadIdx.x; i < hi; i += kArgThr)
        if (r[i] > bv) { bv = r[i]; bi = i; }
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) {
        const float ov = __shfl_xor_sync(pm::kFullMask, bv, o);
        const int oi = __shfl_xor_sync(pm::kFullMask, bi, o);
        arg_better(bv, bi, ov, oi);
    }
    __shared__ float sv[kArgThr / 32];
    __shared__ int si[kArgThr / 32];
    __shared__ bool last;
    if ((threadIdx.x & 31) == 0) { sv[threadIdx.x >> 5] = bv; si[threadIdx.x >> 5] = bi; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float v = sv[0];
        int i = si[0];
        for (int w = 1; w < kArgThr / 32; ++w) arg_better(v, i, sv[w], si[w]);
        g_arg_v[sl * kArgNb + b] = v;
        g_arg_i[sl * kArgNb + b] = i;
        __threadfence();
        last = atomicAdd(&g_arg_ctr[sl], 1u) == static_cast<unsigned>(nb - 1);
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (threadIdx.x < 32) {
        float v = -3.402823466e+38f;
        int i = 0;
        for (int k = threadIdx.x; k < nb; k += 32) arg_better(v, i, ((volatile const float*)g_arg_v)[sl * kArgNb + k], ((volatile const int*)g_arg_i)[sl * kArgNb + k]);
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) {
            const float ov = __shfl_xor_sync(pm::kFullMask, v, o);
            const int oi = __shfl_xor_sync(pm::kFullMask, i, o);
            arg_better(v, i, ov, oi);
        }
        if (threadIdx.x == 0) {
            out[row] = i;
            g_arg_ctr[sl] = 0;
        }
    }
}

}  // namespace

void ple_gate(const float* key_n, const float* q_n, const float* value, int N, int hc, int D, float* gv, cudaStream_t s) {
    ple_gate_kernel<<<dim3(hc, N), 256, 0, s>>>(key_n, q_n, value, hc, D, gv);
}
void ple_conv_add(float* h, const float* gv, const float* gvn, const float* w, float* hist, float* scratch, int N, int ch, int K, int dil, cudaStream_t s) {
    const int H = (K - 1) * dil;
    ple_conv_only(h, gv, gvn, w, hist, N, ch, K, dil, s);
    if (H <= 16) {
        pm::k_ple_hist_engine<true><<<(ch + 255) / 256, 256, 0, s>>>(gvn, hist, nullptr, nullptr, nullptr, N, ch, H);
    } else {
        pm::k_ple_hist_engine<false><<<(ch * H + 255) / 256, 256, 0, s>>>(gvn, hist, scratch, nullptr, nullptr, N, ch, H);
        cudaMemcpyAsync(hist, scratch, static_cast<size_t>(ch) * H * sizeof(float), cudaMemcpyDeviceToDevice, s);
    }
}

void hc_norm(const float* h, const float* w, int N, int hc, int D, float eps, float* hn, cudaStream_t s) { hc_norm_kernel<<<dim3(N, hc), 256, 0, s>>>(h, w, hc, D, eps, hn); }
void hc_down_act(float* t, int N, int rank, int hc, cudaStream_t s) {
    const int total = N * rank;
    hc_down_act_kernel<<<(total + 255) / 256, 256, 0, s>>>(t, total, 1.0f / static_cast<float>(hc));
}
void hc_mix(const float* u, const float* hn, int N, int hc, int D, float* x, cudaStream_t s) { hc_mix_kernel<<<dim3((D + 255) / 256, N), 256, 0, s>>>(u, hn, hc, D, x); }
void hc_inject(float* h, const float* y, const float* raw, int N, int hc, int D, cudaStream_t s) { hc_inject_kernel<<<dim3((D + 255) / 256, N), 256, 0, s>>>(h, y, raw, hc, D); }
void hc_repeat(const float* x, int N, int hc, int D, float* h, cudaStream_t s) { hc_repeat_kernel<<<dim3((D + 255) / 256, N), 256, 0, s>>>(x, hc, D, h); }
void embed_fwht_hc_s8k(const uint8_t* embed_s8k, int D, const int* d_ids, int N, int hc, float* h_out, cudaStream_t s) {
    if (N <= 0 || (D & 255) != 0) return;
    k_bw_embed_fwht_hc_s8k<<<dim3(static_cast<unsigned>(N), static_cast<unsigned>(D >> 8)), 64, 0, s>>>(embed_s8k, D, d_ids, N, hc, h_out);
}
void route_topk(const float* logits, int N, int E, int top_k, bool norm_topk, int* idx, float* w, cudaStream_t s) {
    const int thr = E <= 256 ? 32 : 256;
    const size_t smem = E <= 256 ? 0 : static_cast<size_t>(E + 64) * sizeof(float);
    route_topk_kernel<<<N, thr, smem, s>>>(logits, E, top_k, norm_topk ? 1 : 0, idx, w);
}

void moe_merge(const float* ye, const float* w, const float* sh, const float* sg, int N, int top_k, int D, float* y, cudaStream_t s) {
    if (N <= 0 || D <= 0) return;
    pm::k_moe_merge_engine<float, false><<<dim3((D + 255) / 256, static_cast<unsigned>(N)), 256, 0, s>>>(ye, w, sh, sg, nullptr, top_k, D, 0, y);
}
void moe_merge_bf16(const uint16_t* ye_bf16, const float* w, const float* sh, const float* sg, int N, int top_k, int D, float* y, cudaStream_t s) {
    if (N <= 0 || D <= 0) return;
    const unsigned gx = static_cast<unsigned>(((D >> 2) + 255) / 256);
    pm::k_moe_merge_engine<uint16_t, false><<<dim3(gx, static_cast<unsigned>(N)), 256, 0, s>>>(ye_bf16, w, sh, sg, nullptr, top_k, D, 0, y);
}
void moe_merge_inject_bf16(const uint16_t* ye_bf16, const float* w, const float* sh, const float* sg, const float* raw, int N, int top_k, int D, int hc, float* h, cudaStream_t s) {
    if (N <= 0 || D <= 0) return;
    const unsigned gx = static_cast<unsigned>(((D >> 2) + 255) / 256);
    pm::k_moe_merge_engine<uint16_t, true><<<dim3(gx, static_cast<unsigned>(N)), 256, 0, s>>>(ye_bf16, w, sh, sg, raw, top_k, D, hc, h);
}
void moe_merge_inject(const float* ye, const float* w, const float* sh, const float* sg, const float* raw, int top_k, int D, int hc, float* h, cudaStream_t s) {
    pm::k_moe_merge_engine<float, true><<<dim3((D + 255) / 256, 1u), 256, 0, s>>>(ye, w, sh, sg, raw, top_k, D, hc, h);
}
void moe_merge_inject_n(const float* ye, const float* w, const float* sh, const float* sg, const float* raw, int N, int top_k, int D, int hc, float* h, cudaStream_t s) {
    if (N <= 0 || D <= 0) return;
    pm::k_moe_merge_engine<float, true><<<dim3((D + 255) / 256, static_cast<unsigned>(N)), 256, 0, s>>>(ye, w, sh, sg, raw, top_k, D, hc, h);
}

void argmax_rows_par(const float* logits, int N, int V, int* out, int slot, cudaStream_t s) {
    const int nb = min(kArgNb, max(1, (V + 4095) / 4096));
    const int per_block = (V + nb - 1) / nb;
    k_argmax_par<<<dim3(nb, N), kArgThr, 0, s>>>(logits, V, per_block, out, slot);
}

void argmax_rows_q4(const float* logits, int N, int V, int* out, int slot, cudaStream_t s) {
    static const bool par = [] { const char* e = std::getenv("STRATA_Q4_D_ARGMAX"); return !(e && e[0] == '0'); }();
    if (par) argmax_rows_par(logits, N, V, out, slot, s);
    else strata::ling32::gpu::argmax_rows(logits, N, V, out, s);
}

}  // namespace strata::q4lite::gpu
