// src/q4lite/q4_moe_i8_host.inc - host side of the HIP Wave32 INT8 WMMA grouped routed experts.
// Included by q4_moe.cu inside the anonymous namespace of the tensor-core host code, after tc_split and before tc_go.

bool tc8_available(int dev) { return grouped_tc_available(dev); }   // wave32 WMMA: gfx11 / gfx12

// x [n_rows][K] floats -> int8 slices (w.xh, [w.xl]) and per-64-group scales (w.xs); zero runtime alloc when pre-allocated by grouped_alloc.
bool tc8_split(GroupWork& w, const float* x, size_t n_rows, int K, int ns, cudaStream_t s) {
    (void)ns;
    const size_t elems = n_rows * static_cast<size_t>(K);
    if (elems > w.x_cap || !w.xh || !w.xs) {
        if (!group_alloc_act(w, elems, /*fp16=*/false, /*want_mid=*/false, false)) return false;
    }
    const size_t n_groups = elems / 64;
    const unsigned blocks = static_cast<unsigned>((n_groups + 15) / 16);
    k_split_act_i8<1><<<blocks, 256, 0, s>>>(x, n_groups, reinterpret_cast<int8_t*>(w.xh), nullptr, w.xs);
    return true;
}

// ----------------------------------------------------------------------------------------------------------------------------------------------
// Wave 3 Zero-split 4-bucket ({128, 64, 32, 16}) Routed MoE + Fused Gate+Up SwiGLU -> BF16 + Fused FWHT-128 split_i8!

template <bool DN>
__global__ void __launch_bounds__(256)
k_build_moe_buckets(const int* __restrict__ exp_start, const int* __restrict__ exp_cnt, int E,
                    const ExpertDesc* __restrict__ desc, int layer_base,
                    const uint8_t* const* __restrict__ slab_ptrs,
                    int* __restrict__ b_te, int* __restrict__ b_toff, int sub_stride,
                    int* __restrict__ b_ntiles, unsigned mask, bool small_split = false) {
    __shared__ int wsum[8];
    const int tid = static_cast<int>(threadIdx.x);
    const int my_cnt = (tid < E) ? exp_cnt[tid] : 0;
    const bool active = (my_cnt > 0) && (!slab_ptrs || slab_ptrs[layer_base + tid] != nullptr);
    const int my_code = active ? (DN ? desc[layer_base + tid].dn_code : desc[layer_base + tid].gu_code) : 0;
    const int my_start = active ? exp_start[tid] : 0;

    int n128 = 0, n64 = 0, n32 = 0, n16 = 0;
    if (active) {
        if (small_split) {
            // Verify-window hybrid split (max_hits <= 16): repurpose the 4 existing per-codec slots with ZERO extra pool bytes!
            //   slot 0: cnt == 1     -> persistent k_moe_v3_i8_dot4<1,1>
            //   slot 1: cnt == 2     -> persistent k_moe_v3_i8_dot4<2,2>
            //   slot 2: cnt in 3..4  -> persistent k_moe_v3_i8_dot4<4,3>
            //   slot 3: cnt in 5..16 -> persistent k_moe_v3_64xsmall_p
            if (my_cnt == 1) n128 = 1;
            else if (my_cnt == 2) n64 = 1;
            else if (my_cnt <= 4) n32 = 1;
            else n16 = 1;
        } else {
            int r = my_cnt;
            while (r > 64) { ++n128; r -= min(128, r); }
            if (r > 32) n64 = 1;
            else if (r > 16) n32 = 1;
            else if (r > 0) n16 = 1;
        }
    }

    for (int c = 1; c <= 8; ++c) {
        const int base_slot = (c - 1) * 4;
        if ((mask & (1u << c)) == 0u) {
            if (tid == 0) {
                b_ntiles[base_slot + 0] = 0;
                b_ntiles[base_slot + 1] = 0;
                b_ntiles[base_slot + 2] = 0;
                b_ntiles[base_slot + 3] = 0;
            }
            continue;
        }
        const bool match = (my_code == c);
        int tot0 = 0, tot1 = 0, tot2 = 0, tot3 = 0;
        const int o0 = scan256_excl(match ? n128 : 0, wsum, tot0);
        const int o1 = scan256_excl(match ? n64 : 0, wsum, tot1);
        const int o2 = scan256_excl(match ? n32 : 0, wsum, tot2);
        const int o3 = scan256_excl(match ? n16 : 0, wsum, tot3);
        if (tid == 0) {
            b_ntiles[base_slot + 0] = tot0;
            b_ntiles[base_slot + 1] = tot1;
            b_ntiles[base_slot + 2] = tot2;
            b_ntiles[base_slot + 3] = tot3;
        }
        if (match) {
            int r = my_cnt, pos = my_start;
            for (int k = 0; k < n128; ++k) {
                const int cnt = min(128, r);
                const int idx = (base_slot + 0) * sub_stride + o0 + k;
                b_te[idx] = (tid & 0xFFFF) | (cnt << 16);
                b_toff[idx] = pos;
                pos += cnt;
                r -= cnt;
            }
            if (n64) {
                const int idx = (base_slot + 1) * sub_stride + o1;
                b_te[idx] = (tid & 0xFFFF) | (r << 16);
                b_toff[idx] = pos;
            } else if (n32) {
                const int idx = (base_slot + 2) * sub_stride + o2;
                b_te[idx] = (tid & 0xFFFF) | (r << 16);
                b_toff[idx] = pos;
            } else if (n16) {
                const int idx = (base_slot + 3) * sub_stride + o3;
                b_te[idx] = (tid & 0xFFFF) | (r << 16);
                b_toff[idx] = pos;
            }
        }
    }
}

template <bool DN, bool FUSED_GU, int C>
void tc8_v3_launch_code(const GroupWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base,
                        const uint8_t* const* slab_ptrs, int P, int top_k, int rows, int K, int I,
                        int sub_stride, int cnt_c, const int8_t* x1, const float* xs, uint16_t* out_b,
                        bool small_split, cudaStream_t s) {
    if (cnt_c <= 0) return;
    const int max_hits = P / std::max(1, top_k);   // each token routes to an expert at most once -> my_cnt <= N
    const unsigned gx = static_cast<unsigned>(FUSED_GU ? (I / 32) : ((rows + 63) / 64));
    const int base_slot = (C - 1) * 4;
    const uint32_t* tab = e8p_dev();

    if (small_split) {
        const unsigned gx_d4 = static_cast<unsigned>(FUSED_GU ? (I / 16) : ((rows + 31) / 32));
        static const unsigned max_p_d4_0 = static_cast<unsigned>(std::max(48, halo_q4_mp_count() * 6));
        static const unsigned max_p_d4_s = static_cast<unsigned>(std::max(36, halo_q4_mp_count() * 4));
        const unsigned g0 = std::min(gx_d4 * static_cast<unsigned>(std::min(sub_stride, std::min(cnt_c, P))), max_p_d4_0);
        k_moe_v3_i8_dot4<C, DN, FUSED_GU, 1, 1><<<g0, 128, 0, s>>>(
            sec4, desc, layer_base, slab_ptrs, w.perm,
            w.code_tile_e + (base_slot + 0) * sub_stride, w.code_tile_j + (base_slot + 0) * sub_stride, w.code_ntiles, base_slot + 0,
            static_cast<int>(gx_d4), top_k, rows, K, I, x1, xs, out_b, tab);
        if (max_hits >= 2) {
            const unsigned g1 = std::min(gx_d4 * static_cast<unsigned>(std::min(sub_stride, std::min(cnt_c, std::max(1, P / 2)))), max_p_d4_s);
            k_moe_v3_i8_dot4<C, DN, FUSED_GU, 2, 2><<<g1, 128, 0, s>>>(
                sec4, desc, layer_base, slab_ptrs, w.perm,
                w.code_tile_e + (base_slot + 1) * sub_stride, w.code_tile_j + (base_slot + 1) * sub_stride, w.code_ntiles, base_slot + 1,
                static_cast<int>(gx_d4), top_k, rows, K, I, x1, xs, out_b, tab);
        }
        if (max_hits >= 3) {
            const unsigned g2 = std::min(gx_d4 * static_cast<unsigned>(std::min(sub_stride, std::min(cnt_c, std::max(1, P / 3)))), max_p_d4_s);
            k_moe_v3_i8_dot4<C, DN, FUSED_GU, 4, 3><<<g2, 128, 0, s>>>(
                sec4, desc, layer_base, slab_ptrs, w.perm,
                w.code_tile_e + (base_slot + 2) * sub_stride, w.code_tile_j + (base_slot + 2) * sub_stride, w.code_ntiles, base_slot + 2,
                static_cast<int>(gx_d4), top_k, rows, K, I, x1, xs, out_b, tab);
        }
        if (max_hits >= 5) {
            const unsigned m5 = static_cast<unsigned>(std::min(sub_stride, std::min(cnt_c, std::max(1, P / 5))));
            k_moe_v3_64xsmall<C, DN, FUSED_GU, 1><<<dim3(gx, m5), 128, 0, s>>>(
                sec4, desc, layer_base, slab_ptrs, w.perm,
                w.code_tile_e + (base_slot + 3) * sub_stride, w.code_tile_j + (base_slot + 3) * sub_stride, w.code_ntiles, base_slot + 3,
                top_k, rows, K, I, x1, xs, out_b, tab);
        }
        return;
    }

    const unsigned m128 = static_cast<unsigned>(std::min(sub_stride, std::max(1, P / 65)));
    const unsigned m64  = static_cast<unsigned>(std::min(sub_stride, std::min(cnt_c, std::max(1, P / 33))));
    const unsigned m32  = static_cast<unsigned>(std::min(sub_stride, std::min(cnt_c, std::max(1, P / 17))));
    const unsigned m16  = static_cast<unsigned>(std::min(sub_stride, std::min(cnt_c, P)));

    if (max_hits > 64) {
        k_moe_v3_64x128<C, DN, FUSED_GU><<<dim3(gx, m128), 256, 0, s>>>(
            sec4, desc, layer_base, slab_ptrs, w.perm,
            w.code_tile_e + (base_slot + 0) * sub_stride, w.code_tile_j + (base_slot + 0) * sub_stride, w.code_ntiles, base_slot + 0,
            top_k, rows, K, I, x1, xs, out_b, tab);
    }
    if (max_hits > 32) {
        k_moe_v3_64x64<C, DN, FUSED_GU><<<dim3(gx, m64), 256, 0, s>>>(
            sec4, desc, layer_base, slab_ptrs, w.perm,
            w.code_tile_e + (base_slot + 1) * sub_stride, w.code_tile_j + (base_slot + 1) * sub_stride, w.code_ntiles, base_slot + 1,
            top_k, rows, K, I, x1, xs, out_b, tab);
    }
    if (max_hits > 16) {
        k_moe_v3_64xsmall<C, DN, FUSED_GU, 2><<<dim3(gx, m32), 128, 0, s>>>(
            sec4, desc, layer_base, slab_ptrs, w.perm,
            w.code_tile_e + (base_slot + 2) * sub_stride, w.code_tile_j + (base_slot + 2) * sub_stride, w.code_ntiles, base_slot + 2,
            top_k, rows, K, I, x1, xs, out_b, tab);
    }
    k_moe_v3_64xsmall<C, DN, FUSED_GU, 1><<<dim3(gx, m16), 128, 0, s>>>(
        sec4, desc, layer_base, slab_ptrs, w.perm,
        w.code_tile_e + (base_slot + 3) * sub_stride, w.code_tile_j + (base_slot + 3) * sub_stride, w.code_ntiles, base_slot + 3,
        top_k, rows, K, I, x1, xs, out_b, tab);
}

template <bool DN, bool FUSED_GU>
void tc8_v3_launch_codes(const GroupWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base,
                         const uint8_t* const* slab_ptrs, int P, int top_k, int rows, int K, int I,
                         int sub_stride, unsigned mask, const int* code_cnt,
                         const int8_t* x1, const float* xs, uint16_t* out_b, bool small_split, cudaStream_t s) {
    // All codec/bucket dispatches in one phase read read-only inputs and write strictly disjoint perm rows:
    // overlap them on the KFD AQL queue (BARRIER=0) to eliminate inter-codec/bucket GPU pipeline drains.
    q4kfd::ConcurrentScope conc(s);
    auto go = [&](auto cc) {
        constexpr int C = decltype(cc)::value;
        const int cnt_c = code_cnt ? code_cnt[C] : w.n_exp;
        if ((mask & (1u << C)) && cnt_c > 0) {
            tc8_v3_launch_code<DN, FUSED_GU, C>(w, sec4, desc, layer_base, slab_ptrs, P, top_k, rows, K, I, sub_stride, cnt_c, x1, xs, out_b, small_split, s);
        }
    };
    go(std::integral_constant<int, 1>{});
    go(std::integral_constant<int, 2>{});
    go(std::integral_constant<int, 3>{});
    go(std::integral_constant<int, 4>{});
    go(std::integral_constant<int, 5>{});
    go(std::integral_constant<int, 6>{});
    go(std::integral_constant<int, 7>{});
    go(std::integral_constant<int, 8>{});
}

bool tc8_v3_moe_bf16(GroupWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base,
                     const uint8_t* const* slab_ptrs, const int* d_idx, int N, int top_k, int D, int I,
                     const float* d_xr, uint16_t* d_act_bf16, uint16_t* d_ye_bf16, unsigned gu_mask, unsigned dn_mask,
                     const int* gu_code_cnt, const int* dn_code_cnt, const int8_t* pre_x1, const float* pre_xs,
                     cudaStream_t s) {
    if (!halo_q4_is_gfx1103() || !halo_q4_fast() || w.n_exp > 256 || !desc || !w.code_tile_e || !w.code_tile_j || !w.code_ntiles)
        return false;
    if ((D & 255) != 0 || (I & 127) != 0 || (I & 31) != 0 || I != 512) return false;
    const int P = N * top_k;
    const int sub_stride = (18 * w.code_stride) / 32;
    if (sub_stride < std::max(w.n_exp, P / 65 + 1)) return false;
    if (static_cast<size_t>(P) * static_cast<size_t>(I) > w.x_cap || static_cast<size_t>(N) * static_cast<size_t>(D) > w.x_cap)
        return false;

    static const int moe_hyb = Q4RuntimeConfig::env_int("STRATA_HALO_Q4_MOE_HYB", 1);
    const bool small_split = (moe_hyb != 0) && (N <= 16);

    // 1+2) Route pairs by expert -> w.perm/exp_start/exp_cnt concurrently with d_xr INT8 quant (disjoint outputs).
    const int8_t* gu_x1 = pre_x1;
    const float* gu_xs = pre_xs;
    {
        q4kfd::ConcurrentScope conc(s, (!gu_x1 || !gu_xs));
        k_route_rdna23<<<1, 256, 0, s>>>(d_idx, P, w.n_exp, nullptr, 0, nullptr, w.perm, w.tile_e, w.tile_j,
                                         w.exp_start, w.exp_cnt, w.ntiles, nullptr, nullptr, 0, nullptr, nullptr, 64);
        if (!gu_x1 || !gu_xs) {
            if (!tc8_split(w, d_xr, static_cast<size_t>(N), D, 1, s)) return false;
            gu_x1 = reinterpret_cast<const int8_t*>(w.xh);
            gu_xs = w.xs;
        }
    }

    // 3) Build 4-bucket lists for W_gu + launch fused Gate+Up SwiGLU -> d_act_bf16 [P, I]
    k_build_moe_buckets<false><<<1, 256, 0, s>>>(w.exp_start, w.exp_cnt, w.n_exp, desc, layer_base, slab_ptrs,
                                                 w.code_tile_e, w.code_tile_j, sub_stride, w.code_ntiles, gu_mask, small_split);
    tc8_v3_launch_codes<false, true>(w, sec4, desc, layer_base, slab_ptrs, P, top_k, 2 * I, D, I, sub_stride, gu_mask, gu_code_cnt, gu_x1, gu_xs, d_act_bf16, small_split, s);

    // 4) Fused FWHT-128 + 1-slice INT8 quant: d_act_bf16 [P, I] -> w.xh [P, I] + w.xs [P, I/64]
    k_fwht128_split_i8_bf16<<<static_cast<unsigned>(P), static_cast<unsigned>((I / 128) * 32), 0, s>>>(
        d_act_bf16, I, reinterpret_cast<int8_t*>(w.xh), w.xs);

    // 5) Build 4-bucket lists for W_dn + launch W_dn -> d_ye_bf16 [P, D] (skips tc8_split!)
    k_build_moe_buckets<true><<<1, 256, 0, s>>>(w.exp_start, w.exp_cnt, w.n_exp, desc, layer_base, slab_ptrs,
                                                w.code_tile_e, w.code_tile_j, sub_stride, w.code_ntiles, dn_mask, small_split);
    tc8_v3_launch_codes<true, false>(w, sec4, desc, layer_base, slab_ptrs, P, top_k, D, I, I, sub_stride, dn_mask, dn_code_cnt,
                                     reinterpret_cast<const int8_t*>(w.xh), w.xs, d_ye_bf16, small_split, s);
    return true;
}
