// src/q4lite/q4_moe_i8_dev.inc - HIP (gfx11 / gfx12) Wave32 INT8 WMMA helpers and fallback LDS tile.
// Included by q4_moe.cu inside its anonymous namespace, right after k_tc_dense.
//
// Weights are decoded to exact int8 integers: signed bytes for codes 1, 7, 8; odd integers 2q - (2^b - 1) for codes 2..6
// (group scale carries kHalfScale = 0.5f).  Activations are split per 64-group into NS = 1 or 2 int8 slices (k_split_act_i8):
//   u = x * 127 / amax, q1 = rint(u), q2 = rint((u - q1) * 254);  x ~= sc * (q1 * 254 + q2) (NS=2) or sc * q1 (NS=1).
// |dot| <= 64 * 127 * 128 * 254 < 2^31 for every code, so int32 accumulation cannot overflow.
constexpr int kI8Ld = 80;   // bytes per row of int8 LDS tiles (64 values + 16B pad: bank-conflict-free ds_read_b128 on RDNA3)

// 8 weights of unpack8 -> 8 int8 weights: signed q for codes 1, 7, 8; 2q - (2^b - 1) for unsigned codes 2..6.
template <int C>
__device__ __forceinline__ uint2 i8_decode8(uint32_t w0, uint32_t w1) {
    if constexpr (code_signed(C)) {
        return make_uint2(w0, w1);
    } else {
        constexpr uint32_t M = C == 2 ? 3u : C == 3 ? 7u : C == 4 ? 15u : C == 5 ? 31u : 63u;
        constexpr uint32_t Kc = (0x80u - M) * 0x01010101u;
        return make_uint2(((w0 << 1) + Kc) ^ 0x80808080u, ((w1 << 1) + Kc) ^ 0x80808080u);
    }
}

constexpr int tc8_ns(int mode) { return mode == 1 ? 1 : 2; }   // 1 = one int8 slice, 2 = two slices

template <int C>
constexpr size_t tc8_smem_bytes(int ns, int tn) {
    const size_t main = kTcM * kI8Ld + static_cast<size_t>(ns) * tn * kI8Ld + ((C == 1 || C == 7) ? 2048 : 0) + tn * 4;
    const size_t cb = static_cast<size_t>(tn) * kTcCl * 4;
    return main > cb ? main : cb;
}

template <int NS>
__global__ void __launch_bounds__(256) k_split_act_i8(const float* __restrict__ x, size_t n_groups, int8_t* __restrict__ q1, int8_t* __restrict__ q2, float* __restrict__ sc_out) {
    // 16 lanes x float4 = one 64-group (16 groups per 256-thread block, coalesced 16B loads and 4B stores)
    const size_t gi = static_cast<size_t>(blockIdx.x) * (blockDim.x >> 4) + (threadIdx.x >> 4);
    if (gi >= n_groups) return;
    const int sub = threadIdx.x & 15;
    const float4 v = reinterpret_cast<const float4*>(x + gi * 64)[sub];
    float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int off = 8; off >= 1; off >>= 1) am = fmaxf(am, __shfl_xor_sync(kFull, am, off));
    const float inv = am > 0.0f ? 127.0f / am : 0.0f;
    const float u0 = v.x * inv, u1 = v.y * inv, u2 = v.z * inv, u3 = v.w * inv;
    const float r0 = rintf(u0), r1 = rintf(u1), r2 = rintf(u2), r3 = rintf(u3);
    const uint32_t h = (static_cast<uint32_t>(static_cast<int>(r0)) & 0xFFu) |
                       ((static_cast<uint32_t>(static_cast<int>(r1)) & 0xFFu) << 8) |
                       ((static_cast<uint32_t>(static_cast<int>(r2)) & 0xFFu) << 16) |
                       ((static_cast<uint32_t>(static_cast<int>(r3)) & 0xFFu) << 24);
    reinterpret_cast<uint32_t*>(q1 + gi * 64)[sub] = h;
    if constexpr (NS >= 2) {
        const float d0 = rintf((u0 - r0) * 254.0f), d1 = rintf((u1 - r1) * 254.0f);
        const float d2 = rintf((u2 - r2) * 254.0f), d3 = rintf((u3 - r3) * 254.0f);
        const uint32_t l = (static_cast<uint32_t>(static_cast<int>(d0)) & 0xFFu) |
                           ((static_cast<uint32_t>(static_cast<int>(d1)) & 0xFFu) << 8) |
                           ((static_cast<uint32_t>(static_cast<int>(d2)) & 0xFFu) << 16) |
                           ((static_cast<uint32_t>(static_cast<int>(d3)) & 0xFFu) << 24);
        reinterpret_cast<uint32_t*>(q2 + gi * 64)[sub] = l;
    }
    if (sub == 0) sc_out[gi] = NS >= 2 ? am / (127.0f * 254.0f) : am / 127.0f;
}

#if defined(__GFX12__)
typedef int iu8frag_t __attribute__((ext_vector_type(2)));   // gfx12: 8 int8 per lane
#else
typedef int iu8frag_t __attribute__((ext_vector_type(4)));   // gfx11: 16 int8 per lane (row l % 16, all 16 k; lanes 16..31 repeat 0..15)
#endif
typedef int iacc_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ iu8frag_t iu8_load(const uint8_t* row_k0, int lane) {
    iu8frag_t f;
#if defined(__GFX12__)
    const uint2 v = *reinterpret_cast<const uint2*>(row_k0 + (lane >> 4) * 8);
    __builtin_memcpy(&f, &v, 8);
#else
    (void) lane;
    const uint4 v = *reinterpret_cast<const uint4*>(row_k0);
    __builtin_memcpy(&f, &v, 16);
#endif
    return f;
}

__device__ __forceinline__ iacc_t wmma_iu8(const iu8frag_t& a, const iu8frag_t& b, const iacc_t& c) {
#if defined(__GFX12__)
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
#elif defined(__GFX11__)
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
#else
    (void) a; (void) b;
    return c;
#endif
}

// Fallback LDS INT8 WMMA tile (used only when STRATA_Q4_PF_I8_DIR=0 or STRATA_Q4_PF_I8_DIRX=0)
template <int C, bool DN, int NS, int TN>
__device__ __forceinline__ void tc8_body(uint8_t* smem, const uint8_t* wbase, int rows, int K, int sb0, int sb1, const int* pairs, int tok0, int nt, int top_k, const int8_t* __restrict__ x1,
                                         const int8_t* __restrict__ x2, const float* __restrict__ xs, float* __restrict__ out, int out_stride, const uint32_t* __restrict__ e8p) {
    constexpr int NQ = TN / 16, SBB = sb_bytes(C);
    auto pair_of = [&](int tk) { return pairs ? pairs[tk] : tok0 + tk; };
    uint8_t* Ws = smem;
    uint8_t* X1 = Ws + kTcM * kI8Ld;
    uint8_t* X2 = X1 + TN * kI8Ld;
    uint32_t* s_tab = reinterpret_cast<uint32_t*>(X1 + NS * TN * kI8Ld);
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
    uint2 r1[NQ], r2[NQ];
    float rs = 1.0f;
    auto fetch_x = [&](int gi) {
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            if (xrow[q] >= 0) {
                const size_t o = static_cast<size_t>(xrow[q]) * K + static_cast<size_t>(gi) * 64 + xc8;
                r1[q] = *reinterpret_cast<const uint2*>(x1 + o);
                if constexpr (NS >= 2) r2[q] = *reinterpret_cast<const uint2*>(x2 + o);
            }
        }
        if (tid < TN) rs = sxrow >= 0 ? xs[static_cast<size_t>(sxrow) * ngr + gi] : 1.0f;
    };
    auto store_x = [&]() {
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            if (xrow[q] >= 0) {
                const int tk = xr0 + 16 * q;
                *reinterpret_cast<uint2*>(X1 + tk * kI8Ld + xc8) = r1[q];
                if constexpr (NS >= 2) *reinterpret_cast<uint2*>(X2 + tk * kI8Ld + xc8) = r2[q];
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
            uint2* wd = reinterpret_cast<uint2*>(Ws + wr * kI8Ld + (tid & 1) * 32);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint32_t w0, w1;
                unpack8<C>(blk, g * 8 + (tid & 1) * 4 + c, s_tab, w0, w1);
                wd[c] = i8_decode8<C>(w0, w1);
            }
            __syncthreads();
            iacc_t cg[NQ];
#pragma unroll
            for (int q = 0; q < NQ; ++q) cg[q] = iacc_t{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int sl = 0; sl < NS; ++sl) {
                if (sl == 1) {
#pragma unroll
                    for (int q = 0; q < NQ; ++q) cg[q] = cg[q] * 254;
                }
                const uint8_t* Xs = sl == 0 ? X1 : X2;
#pragma unroll
                for (int k16 = 0; k16 < 4; ++k16) {
                    const iu8frag_t a = iu8_load(Ws + (warp * 16 + (lane & 15)) * kI8Ld + k16 * 16, lane);
#pragma unroll
                    for (int q = 0; q < NQ; ++q) {
                        if (q * 16 < nt) {
                            const iu8frag_t bq = iu8_load(Xs + (q * 16 + (lane & 15)) * kI8Ld + k16 * 16, lane);
                            cg[q] = wmma_iu8(a, bq, cg[q]);
                        }
                    }
                }
            }
            float eff[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) eff[i] = aok[i] ? Dh[i] * div255(abase[i][static_cast<size_t>(sb) * SBB + 2 + g]) * kHalfScale : 0.0f;
#pragma unroll
            for (int q = 0; q < NQ; ++q) {
                const float c0 = Sx[q * 16 + (lane & 15)];
#pragma unroll
                for (int i = 0; i < 8; ++i) tot[q][i] += (eff[i] * c0) * static_cast<float>(cg[q][i]);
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

template <int C, bool DN, int NS, int TN>
__global__ void __launch_bounds__(128) k_tc8(const uint8_t* __restrict__ sec4, const ExpertDesc* __restrict__ desc, int layer_base, const uint8_t* const* __restrict__ slab_ptrs, const int* __restrict__ perm,
                                             const int* __restrict__ tile_e, const int* __restrict__ tile_j, const int* __restrict__ exp_start, const int* __restrict__ exp_cnt,
                                             const int* __restrict__ ntiles, int top_k, int rows, int K, int I, const int8_t* __restrict__ x1, const int8_t* __restrict__ x2,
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
    tc8_body<C, DN, NS, TN>(smem, slab + (DN ? d.dn_off : 2 * I), rows, K, 0, K >> 8, perm + first, 0, nt, top_k, x1, x2, xs, out, rows, e8p);
}

template <int C, int NS, int TN>
__global__ void __launch_bounds__(128) k_tc8_dense(const uint8_t* __restrict__ W, int rows, int K, int N, const int8_t* __restrict__ x1, const int8_t* __restrict__ x2, const float* __restrict__ xs,
                                                   float* __restrict__ out, int out_stride, size_t zstride, const uint32_t* __restrict__ e8p) {
    extern __shared__ __align__(128) uint8_t smem[];
    const int nsb = K >> 8, per = nsb / gridDim.z;
    const int tok0 = blockIdx.y * TN;
    tc8_body<C, true, NS, TN>(smem, W, rows, K, blockIdx.z * per, (blockIdx.z + 1) * per, nullptr, tok0, min(TN, N - tok0), 1, x1, x2, xs, out + blockIdx.z * zstride, out_stride, e8p);
}
