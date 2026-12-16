// src/q4lite/pm_wmma_s8_bf16.cu - Sharded QuantWmmaEngine TU for S8_K (code 8) dense + MoE WMMA
// plus activation quantization/FWHT-split, split-K reduction, and SwiGLU kernels.
#include "q4_moe_internal.cuh"
#include "ling32_dev.cuh"
#include "strata/kernels/pm/quant_wmma_engine.cuh"

namespace strata::q4lite::gpu::detail {

namespace dk = strata::ling32::gpu::dev;
namespace pm = strata::kernels::pm;

namespace {

template <int BN, int WM, int WN>
void launch_dense_s8(const uint8_t* W, int rows, int K, int N,
                     const int8_t* x1, const float* xs, float* out, int out_stride,
                     size_t zstride, int nz, int panel_x, cudaStream_t s) {
    const int gx = (rows + 63) / 64;
    const int gy = (N + BN - 1) / BN;
    const dim3 grid(static_cast<unsigned>(gx * gy), 1u, static_cast<unsigned>(nz));
    pm::k_quant_wmma_engine<8, BN, WM, WN, 1, false, false, false, ExpertDesc><<<grid, WM * WN * 32, 0, s>>>(
        W, rows, K, N, out, out_stride, zstride, gx, gy, panel_x,
        nullptr, nullptr, 0, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, 0, nullptr,
        nullptr, nullptr, x1, nullptr, xs);
}

template <int BN, int WM, int WN>
void launch_dense_s8t16(const uint8_t* W, int rows, int K, int N,
                        const int8_t* x1, const float* xs, float* out, int out_stride,
                        size_t zstride, int nz, int panel_x, cudaStream_t s) {
    const int gx = (rows + 63) / 64;
    const int gy = (N + BN - 1) / BN;
    const dim3 grid(static_cast<unsigned>(gx * gy), 1u, static_cast<unsigned>(nz));
    pm::k_quant_wmma_s8t16_engine<BN, WM, WN><<<grid, WM * WN * 32, 0, s>>>(
        W, rows, K, N, out, out_stride, zstride, gx, gy, panel_x, x1, xs);
}

template <bool DN, bool FUSED_GU>
void launch_moe_s8(int bn, const MoeWmmaArgs& a, cudaStream_t s) {
    const dim3 grid(a.gx, a.max_tiles);
    auto go = [&](auto bn_c, auto wm_c, auto wn_c) {
        constexpr int BN = decltype(bn_c)::value;
        constexpr int WM = decltype(wm_c)::value;
        constexpr int WN = decltype(wn_c)::value;
        pm::k_quant_wmma_engine<8, BN, WM, WN, 1, true, DN, FUSED_GU, ExpertDesc><<<grid, WM * WN * 32, 0, s>>>(
            nullptr, a.rows, a.K, 0, nullptr, 0, 0, 0, 0, 0,
            a.sec4, a.desc, a.layer_base, a.slab_ptrs, a.perm,
            a.b_te, a.b_toff, a.b_ntiles, a.slot, a.top_k, a.I, a.out_bf16,
            a.e8p_tab, a.trit_tab, a.x1, nullptr, a.xs, a.sxd_is_inv);
    };
    switch (bn) {
    case 128: go(std::integral_constant<int, 128>{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{}); break;
    case 64:  go(std::integral_constant<int, 64>{},  std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{}); break;
    case 32:  go(std::integral_constant<int, 32>{},  std::integral_constant<int, 4>{}, std::integral_constant<int, 1>{}); break;
    default:  go(std::integral_constant<int, 16>{},  std::integral_constant<int, 4>{}, std::integral_constant<int, 1>{}); break;
    }
}

__global__ void __launch_bounds__(256)
k_split_act_i8_s1(const float* __restrict__ x, size_t n_groups, int8_t* __restrict__ q1, float* __restrict__ sc_out) {
    const size_t gi = static_cast<size_t>(blockIdx.x) * (blockDim.x >> 4) + (threadIdx.x >> 4);
    if (gi >= n_groups) return;
    const int sub = threadIdx.x & 15;
    const float4 v = reinterpret_cast<const float4*>(x + gi * 64)[sub];
    float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int off = 8; off >= 1; off >>= 1) am = fmaxf(am, __shfl_xor_sync(pm::kFullMask, am, off));
    const float inv = am > 0.0f ? 127.0f / am : 0.0f;
    const uint32_t h = (static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v.x * inv)))) & 0xFFu) |
                       ((static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v.y * inv)))) & 0xFFu) << 8) |
                       ((static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v.z * inv)))) & 0xFFu) << 16) |
                       ((static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v.w * inv)))) & 0xFFu) << 24);
    reinterpret_cast<uint32_t*>(q1 + gi * 64)[sub] = h;
    if (sub == 0) sc_out[gi] = am / 127.0f;
}

template <bool FROM_H16>
__global__ void __launch_bounds__(128)
k_fwht_split_i8_s1(const void* __restrict__ x_in, size_t n128, int8_t* __restrict__ q1, float* __restrict__ sc_out) {
    const size_t blk = static_cast<size_t>(blockIdx.x) * 4 + (threadIdx.x >> 5);
    if (blk >= n128) return;
    const int lane = threadIdx.x & 31;
    float v[4];
    if constexpr (FROM_H16) {
        const uint2 h4 = *reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(x_in) + blk * 128 + lane * 4);
        v[0] = __half2float(__ushort_as_half(static_cast<unsigned short>(h4.x & 0xFFFFu)));
        v[1] = __half2float(__ushort_as_half(static_cast<unsigned short>(h4.x >> 16)));
        v[2] = __half2float(__ushort_as_half(static_cast<unsigned short>(h4.y & 0xFFFFu)));
        v[3] = __half2float(__ushort_as_half(static_cast<unsigned short>(h4.y >> 16)));
    } else {
        const float4 f = *reinterpret_cast<const float4*>(static_cast<const float*>(x_in) + blk * 128 + lane * 4);
        v[0] = f.x; v[1] = f.y; v[2] = f.z; v[3] = f.w;
    }
    dk::fwht128_warp(v, lane);
    float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
    for (int off = 8; off >= 1; off >>= 1) am = fmaxf(am, __shfl_xor_sync(pm::kFullMask, am, off));
    const float inv = am > 0.0f ? 127.0f / am : 0.0f;
    const uint32_t h = (static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v[0] * inv)))) & 0xFFu) |
                       ((static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v[1] * inv)))) & 0xFFu) << 8) |
                       ((static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v[2] * inv)))) & 0xFFu) << 16) |
                       ((static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v[3] * inv)))) & 0xFFu) << 24);
    *reinterpret_cast<uint32_t*>(q1 + blk * 128 + lane * 4) = h;
    if ((lane & 15) == 0) sc_out[blk * 2 + (lane >> 4)] = am / 127.0f;
}

__global__ void __launch_bounds__(128)
k_fwht128_split_i8_bf16(const uint16_t* __restrict__ act_b, int I, int8_t* __restrict__ xh, float* __restrict__ xs) {
    const int p = static_cast<int>(blockIdx.x), b = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
    const size_t base = static_cast<size_t>(p) * I + static_cast<size_t>(b) * 128 + lane * 4;
    const uint2 r = *reinterpret_cast<const uint2*>(act_b + base);
    const float2 a = pm::bf16x2_to_f32x2(r.x), c = pm::bf16x2_to_f32x2(r.y);
    float v[4] = {a.x, a.y, c.x, c.y};
    dk::fwht128_warp(v, lane);
    const int hw = lane >> 4, hl = lane & 15;
    float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
    for (int off = 8; off >= 1; off >>= 1) am = fmaxf(am, __shfl_xor_sync(pm::kFullMask, am, off));
    const float sc = am * (1.0f / 127.0f), inv = am > 0.0f ? (127.0f / am) : 0.0f;
    const uint32_t pk = (static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v[0] * inv)))) & 0xFFu) |
                        ((static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v[1] * inv)))) & 0xFFu) << 8) |
                        ((static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v[2] * inv)))) & 0xFFu) << 16) |
                        ((static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v[3] * inv)))) & 0xFFu) << 24);
    *reinterpret_cast<uint32_t*>(xh + base) = pk;
    if (hl == 0) xs[static_cast<size_t>(p) * (I >> 6) + b * 2 + hw] = sc;
}

__global__ void k_sum_z(const float* __restrict__ part, int nz, size_t zstride, int N, int rows, float* __restrict__ out, int out_stride) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<size_t>(N) * rows) return;
    const size_t t = i / rows, r = i - t * rows;
    float a = part[i];
    for (int z = 1; z < nz; ++z) a += part[z * zstride + i];
    out[t * out_stride + r] = a;
}

__global__ void k_swiglu_mul(const float* __restrict__ g, const float* __restrict__ u, float* __restrict__ out, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = q4_swiglu(g[i], u[i], 0.0f, 0);
}

}  // namespace

void pm_launch_dense_wmma_s8(int bn, const uint8_t* W, int rows, int K, int N,
                             const int8_t* x1, const float* xs, float* out, int out_stride,
                             size_t zstride, int nz, int panel_x, cudaStream_t s) {
    switch (bn) {
    case 128: launch_dense_s8<128, 2, 4>(W, rows, K, N, x1, xs, out, out_stride, zstride, nz, panel_x, s); break;
    case 64:  launch_dense_s8<64,  4, 2>(W, rows, K, N, x1, xs, out, out_stride, zstride, nz, panel_x, s); break;
    case 32:  launch_dense_s8<32,  4, 1>(W, rows, K, N, x1, xs, out, out_stride, zstride, nz, panel_x, s); break;
    default:  launch_dense_s8<16,  4, 1>(W, rows, K, N, x1, xs, out, out_stride, zstride, nz, panel_x, s); break;
    }
}

void pm_launch_dense_wmma_s8t16(int bn, const uint8_t* W, int rows, int K, int N,
                                const int8_t* x1, const float* xs, float* out, int out_stride,
                                size_t zstride, int nz, int panel_x, cudaStream_t s) {
    switch (bn) {
    case 128: launch_dense_s8t16<128, 2, 4>(W, rows, K, N, x1, xs, out, out_stride, zstride, nz, panel_x, s); break;
    case 64:  launch_dense_s8t16<64,  4, 2>(W, rows, K, N, x1, xs, out, out_stride, zstride, nz, panel_x, s); break;
    case 32:  launch_dense_s8t16<32,  4, 1>(W, rows, K, N, x1, xs, out, out_stride, zstride, nz, panel_x, s); break;
    default:  launch_dense_s8t16<16,  4, 1>(W, rows, K, N, x1, xs, out, out_stride, zstride, nz, panel_x, s); break;
    }
}

void pm_launch_moe_wmma_s8(bool dn, bool fused_gu, int bn, const MoeWmmaArgs& a, cudaStream_t s) {
    if (dn) launch_moe_s8<true, false>(bn, a, s);
    else if (fused_gu) launch_moe_s8<false, true>(bn, a, s);
}

void pm_launch_split_act_i8(const float* x, size_t n_groups, int8_t* q1, float* sc_out, cudaStream_t s) {
    const unsigned blocks = static_cast<unsigned>((n_groups + 15) / 16);
    k_split_act_i8_s1<<<blocks, 256, 0, s>>>(x, n_groups, q1, sc_out);
}

void pm_launch_fwht_split_i8(const void* x_in, bool from_h16, size_t n128, int8_t* q1, float* sc_out, cudaStream_t s) {
    const unsigned blocks = static_cast<unsigned>((n128 + 3) / 4);
    if (from_h16) k_fwht_split_i8_s1<true><<<blocks, 128, 0, s>>>(x_in, n128, q1, sc_out);
    else k_fwht_split_i8_s1<false><<<blocks, 128, 0, s>>>(x_in, n128, q1, sc_out);
}

void pm_launch_fwht128_split_i8_bf16(const uint16_t* act_b, int P, int I, int8_t* xh, float* xs, cudaStream_t s) {
    k_fwht128_split_i8_bf16<<<static_cast<unsigned>(P), static_cast<unsigned>((I / 128) * 32), 0, s>>>(act_b, I, xh, xs);
}

void pm_launch_sum_z(const float* part, int nz, size_t zstride, int N, int rows, float* out, int out_stride, cudaStream_t s) {
    k_sum_z<<<static_cast<unsigned>((static_cast<size_t>(N) * rows + 255) / 256), 256, 0, s>>>(part, nz, zstride, N, rows, out, out_stride);
}

void pm_launch_swiglu_mul(const float* g, const float* u, float* out, size_t n, cudaStream_t s) {
    k_swiglu_mul<<<static_cast<unsigned>((n + 255) / 256), 256, 0, s>>>(g, u, out, n);
}

}  // namespace strata::q4lite::gpu::detail
