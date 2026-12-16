// src/q4lite/pm_wmma_lowbit.cu - Sharded QuantWmmaEngine TU for low-bit codecs: S1.5 (1), S3_K (3), S2_E8P (7).
// Dead S2_K (code 2) pruned; compiles in parallel with midbit, s8_bf16, gemv_moe, and moe_host.
#include "q4_moe_internal.cuh"
#include "strata/kernels/pm/quant_wmma_engine.cuh"

namespace strata::q4lite::gpu::detail {

namespace pm = strata::kernels::pm;

namespace {

template <int C, int BN, int WM, int WN>
void launch_dense_tile(const uint8_t* W, int rows, int K, int N,
                       const int8_t* x1, const float* xs, float* out, int out_stride,
                       size_t zstride, int nz, int panel_x, cudaStream_t s) {
    const int gx = (rows + 63) / 64;
    const int gy = (N + BN - 1) / BN;
    const dim3 grid(static_cast<unsigned>(gx * gy), 1u, static_cast<unsigned>(nz));
    pm::k_quant_wmma_engine<C, BN, WM, WN, 1, false, false, false, ExpertDesc><<<grid, WM * WN * 32, 0, s>>>(
        W, rows, K, N, out, out_stride, zstride, gx, gy, panel_x,
        nullptr, nullptr, 0, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, 0, nullptr,
        nullptr, nullptr, x1, nullptr, xs);
}

template <int C, bool DN, bool FUSED_GU>
void launch_moe_code(int bn, const MoeWmmaArgs& a, cudaStream_t s) {
    const dim3 grid(a.gx, a.max_tiles);
    auto go = [&](auto bn_c, auto wm_c, auto wn_c) {
        constexpr int BN = decltype(bn_c)::value;
        constexpr int WM = decltype(wm_c)::value;
        constexpr int WN = decltype(wn_c)::value;
        pm::k_quant_wmma_engine<C, BN, WM, WN, 1, true, DN, FUSED_GU, ExpertDesc><<<grid, WM * WN * 32, 0, s>>>(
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

}  // namespace

void pm_launch_dense_wmma_lowbit(int code, int bn, const uint8_t* W, int rows, int K, int N,
                                 const int8_t* x1, const float* xs, float* out, int out_stride,
                                 size_t zstride, int nz, int panel_x, cudaStream_t s) {
    if (code != 3) return;
    switch (bn) {
    case 128: launch_dense_tile<3, 128, 2, 4>(W, rows, K, N, x1, xs, out, out_stride, zstride, nz, panel_x, s); break;
    case 64:  launch_dense_tile<3, 64,  4, 2>(W, rows, K, N, x1, xs, out, out_stride, zstride, nz, panel_x, s); break;
    case 32:  launch_dense_tile<3, 32,  4, 1>(W, rows, K, N, x1, xs, out, out_stride, zstride, nz, panel_x, s); break;
    default:  launch_dense_tile<3, 16,  4, 1>(W, rows, K, N, x1, xs, out, out_stride, zstride, nz, panel_x, s); break;
    }
}

void pm_launch_moe_wmma_lowbit(int code, bool dn, bool fused_gu, int bn, const MoeWmmaArgs& a, cudaStream_t s) {
    auto dispatch_phase = [&](auto cc) {
        constexpr int C = decltype(cc)::value;
        if (dn) launch_moe_code<C, true, false>(bn, a, s);
        else if (fused_gu) launch_moe_code<C, false, true>(bn, a, s);
    };
    switch (code) {
    case 1: dispatch_phase(std::integral_constant<int, 1>{}); break;
    case 3: dispatch_phase(std::integral_constant<int, 3>{}); break;
    case 7: dispatch_phase(std::integral_constant<int, 7>{}); break;
    default: break;
    }
}

}  // namespace strata::q4lite::gpu::detail
