// src/q4lite/q4_moe_halo.inc - HIP (gfx1103 / gfx1151) lean grouped Q8 v_dot4 MoE verify kernels,
// wire-direct small-row S8_K GEMM, and fused FWHT-128 + INT8 split.
// Included by q4_moe.cu inside its anonymous namespace under #if defined(STRATA_USE_HIP), right after q4_moe_i8_direct.inc.
//
// Zero untracked cudaMalloc: all scratch comes from pre-allocated GroupWork / Q4Engine buffers via StaticPool::Scratch.

typedef uint32_t halo_u32_a2_t __attribute__((aligned(2)));
__device__ __forceinline__ uint32_t halo_ld32_a2(const uint8_t* p) {
    return *reinterpret_cast<const halo_u32_a2_t*>(p);
}

// ----------------------------------------------------------------------------------------------------------------------------------------------
// Lean gfx1103 grouped Q8_1 v_dot4 MoE verify kernels (N = 2..16, all 8 codecs 1..8).
//
// Why this cuts N=5 verify moe_routed from ~45-47 ms toward ~25-30 ms:
//   - Deduplicates shared experts across verify tokens (each unique expert weight read ONCE for all cnt pairs).
//   - 32 rows/block (4 chunks x 4 warps x 2 rows = matching k_gemv_ch4): 4x fewer blocks, 4x fewer perm/desc loads,
//     1-instruction uint4 LDS copy of e8p/g_trit_tab amortized over 32 rows for C=1,7; 0 LDS touches & 0 barriers for C=2..6,8.
//   - LPT-sorted tn=8 buckets (cnt 5..8 -> 3..4 -> 2 -> 1) emitted in parallel by k_route_grouped; specialized per-bucket
//     row_dot_q8_grp keeps VGPRs low (<= 96 VGPRs, 0 spills, max 16 waves/SIMD) with uniform SGPR token indices & 64-bit (d,s) loads.

template <int C, int NT_MAX, int NT_MIN, int UNR = 1>
__device__ __forceinline__ void row_dot_q8_grp(const uint8_t* w0_p, const uint8_t* w1_p, int nsb,
                                               const Q8Blk* __restrict__ act_q8, int ngr,
                                               const int (&arow)[NT_MAX], int cnt,
                                               int lane, const uint32_t* tab, float (&acc)[2][NT_MAX]) {
    constexpr int SB = sb_bytes(C);
    const int g = lane >> 3;
    const int qs_off = (lane & 7) * 8;
#pragma unroll
    for (int t = 0; t < NT_MAX; ++t) {
        acc[0][t] = 0.0f;
        acc[1][t] = 0.0f;
    }
#pragma unroll UNR
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk0 = w0_p + static_cast<size_t>(sb) * SB;
        const uint8_t* blk1 = w1_p + static_cast<size_t>(sb) * SB;
        const float eff0 = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16(blk0)))) * div255(blk0[2 + g]);
        const float eff1 = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16(blk1)))) * div255(blk1[2 + g]);
        uint32_t w00, w01, w10, w11;
        unpack8<C>(blk0, lane, tab, w00, w01);
        unpack8<C>(blk1, lane, tab, w10, w11);
        const int grp_off = sb * 4 + g;
#pragma unroll
        for (int t = 0; t < NT_MAX; ++t) {
            if (t < NT_MIN || t < cnt) {
                const Q8Blk& xb = act_q8[static_cast<size_t>(arow[t]) * ngr + grp_off];
                const int2 x01 = *reinterpret_cast<const int2*>(xb.qs + qs_off);
                int is0 = q4_dp4a(static_cast<int>(w00), x01.x, 0);
                is0 = q4_dp4a(static_cast<int>(w01), x01.y, is0);
                int is1 = q4_dp4a(static_cast<int>(w10), x01.x, 0);
                is1 = q4_dp4a(static_cast<int>(w11), x01.y, is1);
                if constexpr (code_signed(C)) {
                    const float xd = xb.d;
                    acc[0][t] = fmaf(eff0 * xd, static_cast<float>(is0), acc[0][t]);
                    acc[1][t] = fmaf(eff1 * xd, static_cast<float>(is1), acc[1][t]);
                } else {
                    const float2 ds = *reinterpret_cast<const float2*>(&xb.d);
                    const float xbias = -((sk_half(C) * 0.125f) * ds.y);
                    acc[0][t] = fmaf(eff0, fmaf(ds.x, static_cast<float>(is0), xbias), acc[0][t]);
                    acc[1][t] = fmaf(eff1, fmaf(ds.x, static_cast<float>(is1), xbias), acc[1][t]);
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT_MAX; ++t) {
        if (t < NT_MIN || t < cnt) {
            acc[0][t] = warp_sum(acc[0][t]);
            acc[1][t] = warp_sum(acc[1][t]);
        }
    }
}

// 1-row-at-a-time variant for larger cnt (5..8): keeps VGPRs <= 96 (max 16 waves/SIMD!) with 0 spills
// while still amortizing each weight superblock across 5..8 tokens.
template <int C>
__device__ __forceinline__ void row_dot_q8_grp1(const uint8_t* w_p, int nsb,
                                                const Q8Blk* __restrict__ act_q8, int ngr,
                                                const int (&arow)[8], int cnt,
                                                int lane, const uint32_t* tab, float (&acc)[8]) {
    constexpr int SB = sb_bytes(C);
    const int g = lane >> 3;
    const int qs_off = (lane & 7) * 8;
#pragma unroll
    for (int t = 0; t < 8; ++t) acc[t] = 0.0f;
#pragma unroll 1
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = w_p + static_cast<size_t>(sb) * SB;
        const float eff = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16(blk)))) * div255(blk[2 + g]);
        uint32_t w0, w1;
        unpack8<C>(blk, lane, tab, w0, w1);
        const int grp_off = sb * 4 + g;
#pragma unroll 2
        for (int t = 0; t < 8; ++t) {
            if (t < 5 || t < cnt) {
                const Q8Blk& xb = act_q8[static_cast<size_t>(arow[t]) * ngr + grp_off];
                const int2 x01 = *reinterpret_cast<const int2*>(xb.qs + qs_off);
                int is0 = q4_dp4a(static_cast<int>(w0), x01.x, 0);
                is0 = q4_dp4a(static_cast<int>(w1), x01.y, is0);
                if constexpr (code_signed(C)) {
                    acc[t] = fmaf(eff * xb.d, static_cast<float>(is0), acc[t]);
                } else {
                    const float2 ds = *reinterpret_cast<const float2*>(&xb.d);
                    const float xbias = -((sk_half(C) * 0.125f) * ds.y);
                    acc[t] = fmaf(eff, fmaf(ds.x, static_cast<float>(is0), xbias), acc[t]);
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (t < 5 || t < cnt) acc[t] = warp_sum(acc[t]);
    }
}

template <int C, bool DN, int NT_MAX, int NT_MIN, int UNR = 1>
__device__ __forceinline__ void grp_q8_ch4_run(const uint8_t* wbase, int base_row, int rows, int nsb, int ngr,
                                               const Q8Blk* __restrict__ act_q8, const int* __restrict__ perm,
                                               int start, int cnt, int top_k, int lane, const uint32_t* tab,
                                               float* __restrict__ out) {
    int arow[NT_MAX];
#pragma unroll
    for (int t = 0; t < NT_MAX; ++t) {
        const int p = (t < NT_MIN || t < cnt) ? perm[start + t] : perm[start];
        arow[t] = DN ? p : (p / top_k);
    }
    constexpr int SB = sb_bytes(C);
    if constexpr (NT_MAX == 8) {
#pragma unroll 1
        for (int ch = 0; ch < 4; ++ch) {
            const int row0 = base_row + ch * 8;
            if (row0 >= rows) break;
#pragma unroll 1
            for (int r = 0; r < 2; ++r) {
                const int rr = row0 + r;
                if (rr >= rows) break;
                const uint8_t* wp = wbase + static_cast<size_t>(rr) * nsb * SB;
                float acc[8];
                row_dot_q8_grp1<C>(wp, nsb, act_q8, ngr, arow, cnt, lane, tab, acc);
                if (lane == 0) {
#pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        if (t < 5 || t < cnt) {
                            const int p = DN ? arow[t] : perm[start + t];
                            out[static_cast<size_t>(p) * rows + rr] = acc[t];
                        }
                    }
                }
            }
        }
        return;
    }
#pragma unroll 1
    for (int ch = 0; ch < 4; ++ch) {
        const int row0 = base_row + ch * 8;
        if (row0 >= rows) break;
        const uint8_t* w0_p = wbase + static_cast<size_t>(row0) * nsb * SB;
        const uint8_t* w1_p = wbase + static_cast<size_t>(min(row0 + 1, rows - 1)) * nsb * SB;
        float acc[2][NT_MAX];
        row_dot_q8_grp<C, NT_MAX, NT_MIN, UNR>(w0_p, w1_p, nsb, act_q8, ngr, arow, cnt, lane, tab, acc);
        if (lane == 0) {
#pragma unroll
            for (int t = 0; t < NT_MAX; ++t) {
                if (t < NT_MIN || t < cnt) {
                    const int p = DN ? arow[t] : perm[start + t];
                    const size_t dst = static_cast<size_t>(p) * rows + row0;
                    out[dst] = acc[0][t];
                    if (row0 + 1 < rows) out[dst + 1] = acc[1][t];
                }
            }
        }
    }
}

// Bucket-specialized grouped Q8 kernel (NT_MAX = 1, 2, 4, 8; zero LDS touches / barriers for codes 2..6, 8).
// Reads a contiguous bucket slice [tile_off .. tile_off + my_ntiles - 1] from LPT-sorted q8_tile_*.
template <bool DN, int NT_MAX, int NT_MIN, int UNR = 1>
__global__ void __launch_bounds__(128) k_grp_q8_bucket(const uint8_t* __restrict__ sec4, const ExpertDesc* __restrict__ desc, int layer_base,
                                                       const uint8_t* const* __restrict__ slab_ptrs, const int* __restrict__ perm,
                                                       const int* __restrict__ q8_tile_e, const int* __restrict__ q8_tile_off,
                                                       const int* __restrict__ q8_tile_cnt, const int* __restrict__ q8_ntiles,
                                                       int bucket_idx, int top_k, int rows, int K, int I,
                                                       const Q8Blk* __restrict__ act_q8, float* __restrict__ out, const uint32_t* __restrict__ e8p) {
    // q8_ntiles layout: [0]=total, [1]=b0(cnt==1), [2]=b1(cnt==2), [3]=b2(3..4), [4]=b3(5..8)
    // LPT order in q8_tile_*: [b3][b2][b1][b0]
    int b_cnt = 0, b_base = 0;
    if (bucket_idx == 3) {
        b_cnt = q8_ntiles[4];
        b_base = 0;
    } else if (bucket_idx == 2) {
        b_cnt = q8_ntiles[3];
        b_base = q8_ntiles[4];
    } else if (bucket_idx == 1) {
        b_cnt = q8_ntiles[2];
        b_base = q8_ntiles[4] + q8_ntiles[3];
    } else {
        b_cnt = q8_ntiles[1];
        b_base = q8_ntiles[4] + q8_ntiles[3] + q8_ntiles[2];
    }
    const int lt = static_cast<int>(blockIdx.y);
    if (lt >= b_cnt) return;
    const int tile = b_base + lt;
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

    dispatch_code(code, [&](auto cc) {
        constexpr int C = decltype(cc)::value;
        const uint32_t* tab = nullptr;
        if constexpr (C == 7) {
            reinterpret_cast<uint4*>(s_tab)[tid] = reinterpret_cast<const uint4*>(e8p)[tid];
            __syncthreads();
            tab = s_tab;
        } else if constexpr (C == 1) {
            reinterpret_cast<uint4*>(s_tab)[tid] = reinterpret_cast<const uint4*>(g_trit_tab)[tid];
            __syncthreads();
            tab = s_tab;
        }
        grp_q8_ch4_run<C, DN, NT_MAX, NT_MIN, UNR>(wbase, base_row, rows, nsb, ngr, act_q8, perm, start, cnt, top_k, lane, tab, out);
    });
}

// Unified single-launch LPT-ordered grouped Q8 kernel (zero inter-bucket pipeline drains!).
// Processes all tiles in [0 .. q8_ntiles[0] - 1] (or ONLY cnt < 8 tiles when ONLY_LT8=true for hybrid prefill).
template <bool DN, bool ONLY_LT8 = false>
__global__ void __launch_bounds__(128) k_grp_q8_unified(const uint8_t* __restrict__ sec4, const ExpertDesc* __restrict__ desc, int layer_base,
                                                        const uint8_t* const* __restrict__ slab_ptrs, const int* __restrict__ perm,
                                                        const int* __restrict__ q8_tile_e, const int* __restrict__ q8_tile_off,
                                                        const int* __restrict__ q8_tile_cnt, const int* __restrict__ q8_ntiles,
                                                        int top_k, int rows, int K, int I,
                                                        const Q8Blk* __restrict__ act_q8, float* __restrict__ out, const uint32_t* __restrict__ e8p) {
    const int tile = static_cast<int>(blockIdx.y);
    if (tile >= q8_ntiles[0]) return;
    const int e = q8_tile_e[tile];
    const int start = q8_tile_off[tile];
    const int cnt = q8_tile_cnt[tile];
    if constexpr (ONLY_LT8) {
        if (cnt >= 8) return;
    }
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

    dispatch_code(code, [&](auto cc) {
        constexpr int C = decltype(cc)::value;
        const uint32_t* tab = nullptr;
        if constexpr (C == 7) {
            reinterpret_cast<uint4*>(s_tab)[tid] = reinterpret_cast<const uint4*>(e8p)[tid];
            __syncthreads();
            tab = s_tab;
        } else if constexpr (C == 1) {
            reinterpret_cast<uint4*>(s_tab)[tid] = reinterpret_cast<const uint4*>(g_trit_tab)[tid];
            __syncthreads();
            tab = s_tab;
        }
        if (cnt == 1) {
            grp_q8_ch4_run<C, DN, 1, 1, 2>(wbase, base_row, rows, nsb, ngr, act_q8, perm, start, 1, top_k, lane, tab, out);
        } else if (cnt == 2) {
            grp_q8_ch4_run<C, DN, 2, 2, 1>(wbase, base_row, rows, nsb, ngr, act_q8, perm, start, 2, top_k, lane, tab, out);
        } else if (cnt <= 4) {
            grp_q8_ch4_run<C, DN, 4, 3, 1>(wbase, base_row, rows, nsb, ngr, act_q8, perm, start, cnt, top_k, lane, tab, out);
        } else {
            grp_q8_ch4_run<C, DN, 8, 5, 1>(wbase, base_row, rows, nsb, ngr, act_q8, perm, start, cnt, top_k, lane, tab, out);
        }
    });
}

// Launch helper for grouped Q8 verify:
// Mode 0 (default): single-launch LPT-sorted k_grp_q8_unified (zero inter-bucket GPU drains, low VGPRs).
// Mode 1 (STRATA_Q4_GRP_SPLIT=1): separate per-bucket launches (cnt==1, cnt==2, 3..4, 5..8) for A/B tuning.
template <bool DN>
inline void launch_grouped_q8_gfx11(const GroupWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base,
                                    const uint8_t* const* slab_ptrs, int P, int top_k, int rows, int K, int I,
                                    const Q8Blk* act_q8, float* out, cudaStream_t s) {
    static const int split_mode = []() {
        const char* e = std::getenv("STRATA_Q4_GRP_SPLIT");
        return (e && e[0] == '1') ? 1 : 0;
    }();
    const int gx = (rows + 31) / 32;
    const uint32_t* e8p = e8p_dev();
    if (split_mode == 1) {
        const int m0 = std::min(w.max_tiles, P);
        const int m1 = std::min(w.max_tiles, P / 2);
        const int m2 = std::min(w.max_tiles, P / 3);
        const int m3 = std::min(w.max_tiles, P / 5);
        if (m3 > 0) k_grp_q8_bucket<DN, 8, 5, 1><<<dim3(gx, m3), 128, 0, s>>>(sec4, desc, layer_base, slab_ptrs, w.perm, w.q8_tile_e, w.q8_tile_off, w.q8_tile_cnt, w.q8_ntiles, 3, top_k, rows, K, I, act_q8, out, e8p);
        if (m2 > 0) k_grp_q8_bucket<DN, 4, 3, 1><<<dim3(gx, m2), 128, 0, s>>>(sec4, desc, layer_base, slab_ptrs, w.perm, w.q8_tile_e, w.q8_tile_off, w.q8_tile_cnt, w.q8_ntiles, 2, top_k, rows, K, I, act_q8, out, e8p);
        if (m1 > 0) k_grp_q8_bucket<DN, 2, 2, 1><<<dim3(gx, m1), 128, 0, s>>>(sec4, desc, layer_base, slab_ptrs, w.perm, w.q8_tile_e, w.q8_tile_off, w.q8_tile_cnt, w.q8_ntiles, 1, top_k, rows, K, I, act_q8, out, e8p);
        if (m0 > 0) k_grp_q8_bucket<DN, 1, 1, 2><<<dim3(gx, m0), 128, 0, s>>>(sec4, desc, layer_base, slab_ptrs, w.perm, w.q8_tile_e, w.q8_tile_off, w.q8_tile_cnt, w.q8_ntiles, 0, top_k, rows, K, I, act_q8, out, e8p);
        return;
    }
    const int max_tiles = std::min(w.max_tiles, std::min(P, P / 8 + w.n_exp + 1));
    k_grp_q8_unified<DN, false><<<dim3(gx, max_tiles), 128, 0, s>>>(sec4, desc, layer_base, slab_ptrs, w.perm,
                                                                     w.q8_tile_e, w.q8_tile_off, w.q8_tile_cnt, w.q8_ntiles,
                                                                     top_k, rows, K, I, act_q8, out, e8p);
}

// ----------------------------------------------------------------------------------------------------------------------------------------------
// Wire-direct S8_K small-row GEMM (rows <= 8, e.g. hc_pre inject [4 x 8192]).
// One warp per token, exact FP32 arithmetic, reads wire S8_K directly (eliminates 16x-padded FP16 WMMA fallback & untracked allocs).
template <int R>
__global__ void __launch_bounds__(128) k_halo_s8_rows_tok(const uint8_t* __restrict__ W, int rows, int K, int N,
                                                          const float* __restrict__ x, float* __restrict__ out, int out_stride) {
    const int t = static_cast<int>(blockIdx.x) * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (t >= N) return;
    const int nsb = K >> 8, g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    constexpr int SBB = sb_bytes(8);
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    const float* xr = x + static_cast<size_t>(t) * K;
#pragma unroll 4
    for (int sb = 0; sb < nsb; ++sb) {
        const float4 xa = *reinterpret_cast<const float4*>(xr + sb * 256 + idx0);
        const float4 xb = *reinterpret_cast<const float4*>(xr + sb * 256 + idx0 + 4);
        const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int rr = r < rows ? r : rows - 1;
            const uint8_t* blk = W + (static_cast<size_t>(rr) * nsb + sb) * SBB;
            const float Dh = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16(blk))));
            const float eff = Dh * div255(blk[2 + g]);
            const uint32_t ww[2] = {halo_ld32_a2(blk + 6 + idx0), halo_ld32_a2(blk + 6 + idx0 + 4)};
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
            float v = acc[r];
#pragma unroll
            for (int o = 16; o >= 1; o >>= 1) v += __shfl_xor_sync(kFull, v, o);
            if (lane == 0) out[static_cast<size_t>(t) * out_stride + r] = v;
        }
    }
}

// Fused FWHT-128 + INT8 activation split (FP32 or FP16 input -> q1, [q2], sc) in 1 kernel.
template <bool FROM_H16, int NS>
__global__ void __launch_bounds__(128) k_halo_fwht_split_i8(const void* __restrict__ x_in, size_t n128,
                                                            int8_t* __restrict__ q1, int8_t* __restrict__ q2,
                                                            float* __restrict__ sc_out) {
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
    for (int off = 8; off >= 1; off >>= 1) am = fmaxf(am, __shfl_xor_sync(kFull, am, off));
    const float inv = am > 0.0f ? 127.0f / am : 0.0f;
    uint32_t h = 0, l = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float u = v[i] * inv;
        const float r = rintf(u);
        h |= (static_cast<uint32_t>(static_cast<int>(r)) & 0xFFu) << (8 * i);
        if constexpr (NS >= 2) {
            const float d = rintf((u - r) * 254.0f);
            l |= (static_cast<uint32_t>(static_cast<int>(d)) & 0xFFu) << (8 * i);
        }
    }
    *reinterpret_cast<uint32_t*>(q1 + blk * 128 + lane * 4) = h;
    if constexpr (NS >= 2) *reinterpret_cast<uint32_t*>(q2 + blk * 128 + lane * 4) = l;
    if ((lane & 15) == 0) {
        sc_out[blk * 2 + (lane >> 4)] = (NS >= 2) ? (am / (127.0f * 254.0f)) : (am / 127.0f);
    }
}
