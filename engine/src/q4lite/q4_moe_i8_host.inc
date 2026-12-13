// src/q4lite/q4_moe_i8_host.inc - host side of the HIP Wave32 INT8 WMMA grouped routed experts.
// Included by q4_moe.cu inside the anonymous namespace of the tensor-core host code, after tc_split and before tc_go.

bool tc8_available(int dev) { return grouped_tc_available(dev); }   // wave32 WMMA: gfx11 / gfx12

// Compacted per-code tile list builder + cursor reset (1 block of 256 threads, ~1.5 us).
// Populates code_tile_e/j[c] and resets code_cursor[c] = 0 for codes present in `mask` (c in 1..8) with exp_cnt[e] >= min_nt.
// When min_nt > 0 (hybrid bucketed mode, min_nt = 8), also emits LPT-sorted q8_tile_* for 1 <= exp_cnt[e] < min_nt!
template <bool DN>
__global__ void __launch_bounds__(256) k_compact_code_tiles(const int* __restrict__ exp_start, const int* __restrict__ exp_cnt,
                                                            int E, const ExpertDesc* __restrict__ desc, int layer_base,
                                                            const uint8_t* const* __restrict__ slab_ptrs,
                                                            int* __restrict__ code_tile_e, int* __restrict__ code_tile_j,
                                                            int code_stride, int* __restrict__ code_ntiles, int* __restrict__ code_cursor,
                                                            int* __restrict__ q8_tile_e, int* __restrict__ q8_tile_off,
                                                            int* __restrict__ q8_tile_cnt, int* __restrict__ q8_ntiles,
                                                            int tn, int min_nt, unsigned mask) {
    __shared__ int wsum[8];
    const int tid = threadIdx.x;
    const int my_cnt = (tid < E) ? exp_cnt[tid] : 0;
    const bool slab_ok = (tid < E) && (!slab_ptrs || slab_ptrs[layer_base + tid] != nullptr);
    const bool active = (my_cnt > 0) && slab_ok;
    const bool wm_ok = active && (my_cnt >= min_nt);
    const int my_tiles = wm_ok ? (my_cnt + tn - 1) / tn : 0;
    const int my_code = wm_ok ? (DN ? desc[layer_base + tid].dn_code : desc[layer_base + tid].gu_code) : 0;

    if (tid == 0) {
        code_ntiles[0] = 0;
        code_cursor[0] = 0;
    }
    for (int c = 1; c <= 8; ++c) {
        if ((mask & (1u << c)) == 0u) {
            if (tid == 0) {
                code_ntiles[c] = 0;
                code_cursor[c] = 0;
            }
            continue;
        }
        int tot = 0;
        const int off = scan256_excl(my_code == c ? my_tiles : 0, wsum, tot);
        if (tid == 0) {
            code_ntiles[c] = tot;
            code_cursor[c] = 0;
        }
        if (my_code == c) {
            for (int j = 0; j < my_tiles; ++j) {
                code_tile_e[c * code_stride + off + j] = tid;
                code_tile_j[c * code_stride + off + j] = j;
            }
        }
    }

    if (min_nt > 0 && q8_ntiles) {
        const bool q8_ok = active && (my_cnt < min_nt);
        const int c3 = (q8_ok && my_cnt >= 5) ? 1 : 0;
        const int c2 = (q8_ok && my_cnt >= 3 && my_cnt <= 4) ? 1 : 0;
        const int c1 = (q8_ok && my_cnt == 2) ? 1 : 0;
        const int c0 = (q8_ok && my_cnt == 1) ? 1 : 0;
        int tot3 = 0, tot2 = 0, tot1 = 0, tot0 = 0;
        const int off3 = scan256_excl(c3, wsum, tot3);
        const int off2 = scan256_excl(c2, wsum, tot2);
        const int off1 = scan256_excl(c1, wsum, tot1);
        const int off0 = scan256_excl(c0, wsum, tot0);
        if (q8_ok) {
            const int my_start = exp_start[tid];
            int dst = 0;
            if (c3) dst = off3;
            else if (c2) dst = tot3 + off2;
            else if (c1) dst = tot3 + tot2 + off1;
            else dst = tot3 + tot2 + tot1 + off0;
            q8_tile_e[dst] = tid;
            q8_tile_off[dst] = my_start;
            q8_tile_cnt[dst] = my_cnt;
        }
        if (tid == 0) {
            q8_ntiles[0] = tot3 + tot2 + tot1 + tot0;
            q8_ntiles[1] = tot0;
            q8_ntiles[2] = tot1;
            q8_ntiles[3] = tot2;
            q8_ntiles[4] = tot3;
        }
    }
}

// x [n_rows][K] floats -> int8 slices (w.xh, w.xl) and per-64-group scales (w.xs); zero runtime alloc when pre-allocated by grouped_alloc.
bool tc8_split(GroupWork& w, const float* x, size_t n_rows, int K, int ns, cudaStream_t s) {
    const size_t elems = n_rows * static_cast<size_t>(K);
    if (elems > w.x_cap || !w.xh || (ns >= 2 && !w.xl) || !w.xs) {
        if (!group_alloc_act(w, elems, /*fp16=*/false, /*want_mid=*/false)) return false;
    }
    const size_t n_groups = elems / 64;
    const unsigned blocks = static_cast<unsigned>((n_groups + 15) / 16);
    if (ns >= 2) k_split_act_i8<2><<<blocks, 256, 0, s>>>(x, n_groups, reinterpret_cast<int8_t*>(w.xh), reinterpret_cast<int8_t*>(w.xl), w.xs);
    else k_split_act_i8<1><<<blocks, 256, 0, s>>>(x, n_groups, reinterpret_cast<int8_t*>(w.xh), reinterpret_cast<int8_t*>(w.xl), w.xs);
    return true;
}

template <bool DN, int NS, int TN, int C>
void tc8_run(const TcArgs& a, int min_nt = 0) {
    static const int use_dx = std::getenv("STRATA_Q4_PF_I8_DIRX") ? std::atoi(std::getenv("STRATA_Q4_PF_I8_DIRX")) : 1;
    const GroupWork& wd = *a.w;
    if (use_dx) {
        const int c_off = DN ? 9 : 0;
        const int gx = (a.rows + 127) / 128;
        if (wd.use_code_lists && wd.code_tile_e && wd.code_ntiles && wd.code_cursor) {
            const int h_cnt = wd.h_code_ntiles[c_off + C];
            const int max_tiles_d = h_cnt >= 0 ? h_cnt : std::min(wd.max_tiles, a.P / TN + wd.n_exp + 1);
            if (max_tiles_d > 0) {
                static const int max_persist = std::max(48, halo_q4_mp_count() * 8);
                const int grid_x = std::min(gx * max_tiles_d, max_persist);
                k_i8_dirx_lds_c<C, DN, NS, TN / 16><<<static_cast<unsigned>(grid_x), 128, 0, a.s>>>(
                    a.sec4, a.desc, a.layer_base, a.slab_ptrs, wd.perm,
                    wd.code_tile_e + c_off * wd.code_stride, wd.code_tile_j + c_off * wd.code_stride, wd.code_stride,
                    wd.exp_start, wd.exp_cnt, wd.code_ntiles + c_off, wd.code_cursor + c_off,
                    gx, a.top_k, a.rows, a.K, a.I,
                    reinterpret_cast<const int8_t*>(wd.xh), reinterpret_cast<const int8_t*>(wd.xl), wd.xs, a.out, e8p_dev());
            }
            return;
        }
        const int max_tiles_d = std::min(wd.max_tiles, a.P / TN + wd.n_exp + 1);
        const dim3 grid_d(static_cast<unsigned>(gx), static_cast<unsigned>(max_tiles_d));
        k_i8_dirx_lds<C, DN, NS, TN / 16><<<grid_d, 128, 0, a.s>>>(
            a.sec4, a.desc, a.layer_base, a.slab_ptrs, wd.perm, wd.tile_e, wd.tile_j, wd.exp_start, wd.exp_cnt, wd.ntiles,
            a.top_k, a.rows, a.K, a.I, reinterpret_cast<const int8_t*>(wd.xh), reinterpret_cast<const int8_t*>(wd.xl),
            wd.xs, a.out, e8p_dev(), min_nt);
        return;
    }
    const size_t smem = tc8_smem_bytes<C>(NS, TN);
    const int max_tiles = std::min(wd.max_tiles, a.P / TN + wd.n_exp + 1);
    const dim3 grid((a.rows + kTcM - 1) / kTcM, max_tiles);
    k_tc8<C, DN, NS, TN><<<grid, 128, smem, a.s>>>(a.sec4, a.desc, a.layer_base, a.slab_ptrs, wd.perm, wd.tile_e, wd.tile_j, wd.exp_start, wd.exp_cnt, wd.ntiles, a.top_k, a.rows, a.K, a.I,
                                                    reinterpret_cast<const int8_t*>(wd.xh), reinterpret_cast<const int8_t*>(wd.xl), wd.xs, a.out, e8p_dev());
}

template <bool DN, int NS, int TN>
void tc8_codes(const TcArgs& a, int min_nt = 0) {
    if (a.mask & (1u << 1)) tc8_run<DN, NS, TN, 1>(a, min_nt);
    if (a.mask & (1u << 2)) tc8_run<DN, NS, TN, 2>(a, min_nt);
    if (a.mask & (1u << 3)) tc8_run<DN, NS, TN, 3>(a, min_nt);
    if (a.mask & (1u << 4)) tc8_run<DN, NS, TN, 4>(a, min_nt);
    if (a.mask & (1u << 5)) tc8_run<DN, NS, TN, 5>(a, min_nt);
    if (a.mask & (1u << 6)) tc8_run<DN, NS, TN, 6>(a, min_nt);
    if (a.mask & (1u << 7)) tc8_run<DN, NS, TN, 7>(a, min_nt);
    if (a.mask & (1u << 8)) tc8_run<DN, NS, TN, 8>(a, min_nt);
}

template <bool DN, int NS>
void tc8_tn(const TcArgs& a) {
    switch (a.w->tn) {
    case 64: tc8_codes<DN, NS, 64>(a); break;
    case 32: tc8_codes<DN, NS, 32>(a); break;
    default: tc8_codes<DN, NS, 16>(a); break;
    }
}

// ns: 1 or 2 int8 activation slices
bool tc8_go(bool dn, GroupWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int D, int I, const float* x, float* out, int ns,
            unsigned mask, cudaStream_t s) {
    const int K = dn ? I : D;
    const int rows = dn ? D : 2 * I;
    const size_t n_rows = dn ? static_cast<size_t>(P) : static_cast<size_t>(P / top_k);
    static const int halo_ns = halo_q4_env_sub_int("STRATA_HALO_Q4_PF_I8_NS", 1);
    if ((halo_ns == 1 || halo_ns == 2) && halo_q4_fast()) ns = halo_ns;

    static const bool bucket_moe = halo_q4_env_sub("STRATA_HALO_Q4_BUCKET_MOE", true);
    static const int use_dx_b = std::getenv("STRATA_Q4_PF_I8_DIRX") ? std::atoi(std::getenv("STRATA_Q4_PF_I8_DIRX")) : 1;
    static const bool compact_en = []() {
        const char* e = std::getenv("STRATA_Q4_MOE_COMPACT");
        return !(e && e[0] == '0');
    }();

    const int c_off = dn ? 9 : 0;
    const bool can_compact = compact_en && use_dx_b && w.n_exp <= 256 && w.code_tile_e && w.code_ntiles && w.code_cursor && desc != nullptr;

    // Hybrid bucketed mode for sparse TN=16 batches (P <= 2048):
    //   cnt in 1..7  -> lean k_grp_q8_unified using pre-allocated w.q8_buf (zero untracked alloc, zero WMMA padding waste!)
    //   cnt in 8..16 -> compacted persistent k_i8_dirx_lds_c (Wave32 INT8 WMMA on dense experts only)
    const size_t q8_need = n_rows * static_cast<size_t>(K >> 6);
    if (bucket_moe && use_dx_b && halo_q4_fast() && w.tn == 16 && P <= 2048 && w.q8_buf && q8_need <= w.q8_cap && can_compact) {
        if (!tc8_split(w, x, n_rows, K, ns, s)) return false;
        strata::q4lite::gpu::quant_q8(x, w.q8_buf, static_cast<int>(n_rows), K, false, s);
        const bool saved_use_code = w.use_code_lists;
        if (dn) {
            k_compact_code_tiles<true><<<1, 256, 0, s>>>(w.exp_start, w.exp_cnt, w.n_exp, desc, layer_base, slab_ptrs,
                                                         w.code_tile_e + c_off * w.code_stride, w.code_tile_j + c_off * w.code_stride,
                                                         w.code_stride, w.code_ntiles + c_off, w.code_cursor + c_off,
                                                         w.q8_tile_e, w.q8_tile_off, w.q8_tile_cnt, w.q8_ntiles,
                                                         16, 8, mask);
        } else {
            k_compact_code_tiles<false><<<1, 256, 0, s>>>(w.exp_start, w.exp_cnt, w.n_exp, desc, layer_base, slab_ptrs,
                                                          w.code_tile_e + c_off * w.code_stride, w.code_tile_j + c_off * w.code_stride,
                                                          w.code_stride, w.code_ntiles + c_off, w.code_cursor + c_off,
                                                          w.q8_tile_e, w.q8_tile_off, w.q8_tile_cnt, w.q8_ntiles,
                                                          16, 8, mask);
        }
        w.use_code_lists = true;
        const int gx_q8 = (rows + 31) / 32;
        const int max_q8_tiles = std::min(w.max_tiles, std::min(P, w.n_exp));
        if (dn) k_grp_q8_unified<true, false><<<dim3(gx_q8, max_q8_tiles), 128, 0, s>>>(sec4, desc, layer_base, slab_ptrs, w.perm, w.q8_tile_e, w.q8_tile_off, w.q8_tile_cnt, w.q8_ntiles, top_k, rows, K, I, w.q8_buf, out, e8p_dev());
        else k_grp_q8_unified<false, false><<<dim3(gx_q8, max_q8_tiles), 128, 0, s>>>(sec4, desc, layer_base, slab_ptrs, w.perm, w.q8_tile_e, w.q8_tile_off, w.q8_tile_cnt, w.q8_ntiles, top_k, rows, K, I, w.q8_buf, out, e8p_dev());
        TcArgs a{&w, sec4, desc, layer_base, slab_ptrs, P, top_k, rows, K, I, out, mask, s};
        if (dn) {
            if (ns >= 2) tc8_codes<true, 2, 16>(a, 8);
            else tc8_codes<true, 1, 16>(a, 8);
        } else {
            if (ns >= 2) tc8_codes<false, 2, 16>(a, 8);
            else tc8_codes<false, 1, 16>(a, 8);
        }
        w.use_code_lists = saved_use_code;
        return true;
    }

    if (!tc8_split(w, x, n_rows, K, ns, s)) return false;

    // Auto-compact per-code tile lists on gfx1103 when grouped_tc_route (rather than grouped_tc_route_rdna23) was called!
    const bool saved_use_code = w.use_code_lists;
    if (can_compact && !w.use_code_lists) {
        if (dn) {
            k_compact_code_tiles<true><<<1, 256, 0, s>>>(w.exp_start, w.exp_cnt, w.n_exp, desc, layer_base, slab_ptrs,
                                                         w.code_tile_e + c_off * w.code_stride, w.code_tile_j + c_off * w.code_stride,
                                                         w.code_stride, w.code_ntiles + c_off, w.code_cursor + c_off,
                                                         nullptr, nullptr, nullptr, nullptr,
                                                         w.tn, 0, mask);
        } else {
            k_compact_code_tiles<false><<<1, 256, 0, s>>>(w.exp_start, w.exp_cnt, w.n_exp, desc, layer_base, slab_ptrs,
                                                          w.code_tile_e + c_off * w.code_stride, w.code_tile_j + c_off * w.code_stride,
                                                          w.code_stride, w.code_ntiles + c_off, w.code_cursor + c_off,
                                                          nullptr, nullptr, nullptr, nullptr,
                                                          w.tn, 0, mask);
        }
        w.use_code_lists = true;
    }

    TcArgs a{&w, sec4, desc, layer_base, slab_ptrs, P, top_k, rows, K, I, out, mask, s};
    if (dn) {
        if (ns >= 2) tc8_tn<true, 2>(a);
        else tc8_tn<true, 1>(a);
    } else {
        if (ns >= 2) tc8_tn<false, 2>(a);
        else tc8_tn<false, 1>(a);
    }
    w.use_code_lists = saved_use_code;
    return true;
}
