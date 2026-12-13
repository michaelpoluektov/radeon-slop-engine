// src/q4lite/q4_moe_i8_direct.inc - HIP (gfx11 / gfx12) Wave32 INT8 WMMA prefill kernels (dense trunk + routed MoE).
// Included by q4_moe.cu inside its anonymous namespace under #if defined(STRATA_USE_HIP), right after q4_moe_i8_dev.inc.
//
// Features:
//   - Fast aligned(2) wire-format S_K decoders directly into Wave32 iu8frag_t for ALL 8 codes (1..8),
//     including uint2 ds_read_b64 for S2_E8P (7) and __builtin_amdgcn_perm for S4/S5/S6_K.
//   - Double-buffered LDS-shared B-tile (s_B[2][NS][TN][80], 0 bank conflicts on RDNA3 ds_read_b128)
//     eliminating 8x duplicate global activation loads across waves and half-waves, with 4-lane 64B coalesced
//     loads overlapped behind WMMA and only 1 __syncthreads() per 64-group.
//   - 128x128 LDS-shared A+B 8-wave (4x2) dense WMMA tile for large prefill matrices (4x less weight decode,
//     2x weight reuse across N-waves, 4x B reuse across M-waves, 0 shuffles, ~112 VGPRs).
//   - Compacted per-code persistent work-stealing MoE WMMA (k_i8_dirx_lds_c): zero wasted empty blocks for
//     non-matching codes, single s_tab LDS load amortized across all tiles processed by a block.

#if defined(__GFX12__)
constexpr int kDirNV = 2;
#else
constexpr int kDirNV = 4;
#endif

__device__ __forceinline__ iu8frag_t dir_frag(const uint4* v, int j) {
    iu8frag_t f;
#if defined(__GFX12__)
    const uint4 w = v[j >> 1];
    const uint2 p = (j & 1) ? make_uint2(w.z, w.w) : make_uint2(w.x, w.y);
    __builtin_memcpy(&f, &p, 8);
#else
    __builtin_memcpy(&f, &v[j], 16);
#endif
    return f;
}

typedef uint32_t dir_u32_a2_t __attribute__((aligned(2)));
typedef uint16_t dir_u16_a2_t __attribute__((aligned(2)));
__device__ __forceinline__ uint32_t dir_ld32_a2(const uint8_t* p) { return *reinterpret_cast<const dir_u32_a2_t*>(p); }
__device__ __forceinline__ uint32_t dir_ld16_a2(const uint8_t* p) { return static_cast<uint32_t>(*reinterpret_cast<const dir_u16_a2_t*>(p)); }

// Fast aligned(2) wire-format decoder directly into a gfx11/gfx12 Wave32 iu8frag_t.
// Bit-identical to unpack8<C> + i8_decode8<C> for ALL 8 codes (1, 2, 3, 4, 5, 6, 7, 8).
template <int C>
__device__ __forceinline__ iu8frag_t dirx_afrag(const uint8_t* blk, int g, int h, int j, const uint32_t* s_tab) {
    iu8frag_t f;
#if defined(__GFX12__)
    uint32_t w0, w1;
    unpack8<C>(blk, g * 8 + h * 4 + j, s_tab, w0, w1);
    const uint2 p = i8_decode8<C>(w0, w1);
    __builtin_memcpy(&f, &p, 8);
#elif defined(__GFX11__)
    (void) h;
    if constexpr (C == 8) {
        const uint8_t* pl = blk + 6 + g * 64 + j * 16;
        uint32_t u[4];
#pragma unroll
        for (int w = 0; w < 4; ++w) u[w] = dir_ld32_a2(pl + w * 4);
        __builtin_memcpy(&f, u, 16);
    } else if constexpr (C == 4) {
        const uint8_t* pl = blk + 6 + g * 32 + j * 8;
        const uint32_t p0 = dir_ld32_a2(pl);
        const uint32_t p1 = dir_ld32_a2(pl + 4);
        auto unpack4 = [](uint32_t pk, uint32_t& o0, uint32_t& o1) {
            const uint32_t lo = pk & 0x0F0F0F0Fu, hi = (pk >> 4) & 0x0F0F0F0Fu;
            const uint32_t w0 = __builtin_amdgcn_perm(hi, lo, 0x05010400u);
            const uint32_t w1 = __builtin_amdgcn_perm(hi, lo, 0x07030602u);
            constexpr uint32_t Kc = (0x80u - 15u) * 0x01010101u;
            o0 = ((w0 << 1) + Kc) ^ 0x80808080u;
            o1 = ((w1 << 1) + Kc) ^ 0x80808080u;
        };
        uint32_t u[4];
        unpack4(p0, u[0], u[1]);
        unpack4(p1, u[2], u[3]);
        __builtin_memcpy(&f, u, 16);
    } else if constexpr (C == 2) {
        const uint8_t* pl = blk + 6;
        const int idx0 = g * 64 + j * 16;
        const uint32_t pk = dir_ld32_a2(pl + (idx0 >> 2));
        auto unpack2_4 = [](uint32_t c) -> uint32_t {
            const uint32_t x = (c | (c << 12)) & 0x000F000Fu;
            const uint32_t w = (x | (x << 6)) & 0x03030303u;
            constexpr uint32_t Kc = (0x80u - 3u) * 0x01010101u;
            return ((w << 1) + Kc) ^ 0x80808080u;
        };
        uint32_t u[4];
        u[0] = unpack2_4(pk & 0xFFu);
        u[1] = unpack2_4((pk >> 8) & 0xFFu);
        u[2] = unpack2_4((pk >> 16) & 0xFFu);
        u[3] = unpack2_4(pk >> 24);
        __builtin_memcpy(&f, u, 16);
    } else if constexpr (C == 3) {
        const uint8_t* pl = blk + 6;
        const int idx0 = g * 64 + j * 16;
        const uint32_t pk = dir_ld32_a2(pl + (idx0 >> 2));
        const uint32_t hb = dir_ld16_a2(pl + 64 + (idx0 >> 3));
        auto unpack3_4 = [](uint32_t c, uint32_t h4) -> uint32_t {
            const uint32_t x = (c | (c << 12)) & 0x000F000Fu;
            uint32_t w = (x | (x << 6)) & 0x03030303u;
            w |= ((h4 * 0x00204081u) & 0x01010101u) << 2;
            constexpr uint32_t Kc = (0x80u - 7u) * 0x01010101u;
            return ((w << 1) + Kc) ^ 0x80808080u;
        };
        uint32_t u[4];
        u[0] = unpack3_4(pk & 0xFFu, hb & 0xFu);
        u[1] = unpack3_4((pk >> 8) & 0xFFu, (hb >> 4) & 0xFu);
        u[2] = unpack3_4((pk >> 16) & 0xFFu, (hb >> 8) & 0xFu);
        u[3] = unpack3_4(pk >> 24, (hb >> 12) & 0xFu);
        __builtin_memcpy(&f, u, 16);
    } else if constexpr (C == 5) {
        const uint8_t* pl = blk + 6;
        const int idx0 = g * 64 + j * 16;
        const uint32_t p0 = dir_ld32_a2(pl + (idx0 >> 1));
        const uint32_t p1 = dir_ld32_a2(pl + (idx0 >> 1) + 4);
        const uint32_t hb = dir_ld16_a2(pl + 128 + (idx0 >> 3));
        auto unpack5 = [](uint32_t pk, uint32_t h8, uint32_t& o0, uint32_t& o1) {
            const uint32_t lo = pk & 0x0F0F0F0Fu, hi = (pk >> 4) & 0x0F0F0F0Fu;
            uint32_t w0 = __builtin_amdgcn_perm(hi, lo, 0x05010400u);
            uint32_t w1 = __builtin_amdgcn_perm(hi, lo, 0x07030602u);
            w0 |= (((h8 & 0xFu) * 0x00204081u) & 0x01010101u) << 4;
            w1 |= (((h8 >> 4) * 0x00204081u) & 0x01010101u) << 4;
            constexpr uint32_t Kc = (0x80u - 31u) * 0x01010101u;
            o0 = ((w0 << 1) + Kc) ^ 0x80808080u;
            o1 = ((w1 << 1) + Kc) ^ 0x80808080u;
        };
        uint32_t u[4];
        unpack5(p0, hb & 0xFFu, u[0], u[1]);
        unpack5(p1, hb >> 8, u[2], u[3]);
        __builtin_memcpy(&f, u, 16);
    } else if constexpr (C == 6) {
        const uint8_t* pl = blk + 6;
        const int idx0 = g * 64 + j * 16;
        const uint32_t p0 = dir_ld32_a2(pl + (idx0 >> 1));
        const uint32_t p1 = dir_ld32_a2(pl + (idx0 >> 1) + 4);
        const uint32_t ph = dir_ld32_a2(pl + 128 + (idx0 >> 2));
        auto unpack6 = [](uint32_t pk, uint32_t h16, uint32_t& o0, uint32_t& o1) {
            const uint32_t lo = pk & 0x0F0F0F0Fu, hi = (pk >> 4) & 0x0F0F0F0Fu;
            uint32_t w0 = __builtin_amdgcn_perm(hi, lo, 0x05010400u);
            uint32_t w1 = __builtin_amdgcn_perm(hi, lo, 0x07030602u);
            const uint32_t h0 = h16 & 0xFFu, h1 = (h16 >> 8) & 0xFFu;
            const uint32_t x0 = (h0 | (h0 << 12)) & 0x000F000Fu;
            const uint32_t x1 = (h1 | (h1 << 12)) & 0x000F000Fu;
            w0 |= ((x0 | (x0 << 6)) & 0x03030303u) << 4;
            w1 |= ((x1 | (x1 << 6)) & 0x03030303u) << 4;
            constexpr uint32_t Kc = (0x80u - 63u) * 0x01010101u;
            o0 = ((w0 << 1) + Kc) ^ 0x80808080u;
            o1 = ((w1 << 1) + Kc) ^ 0x80808080u;
        };
        uint32_t u[4];
        unpack6(p0, ph & 0xFFFFu, u[0], u[1]);
        unpack6(p1, ph >> 16, u[2], u[3]);
        __builtin_memcpy(&f, u, 16);
    } else if constexpr (C == 7) {
        const uint32_t v01 = dir_ld32_a2(blk + 6 + g * 16 + j * 4);
        auto dec_e8 = [&](uint32_t v, uint32_t& o0, uint32_t& o1) {
            const uint32_t idx = v & 0xFFu, sg = v >> 8;
            const uint2 m = reinterpret_cast<const uint2*>(s_tab)[idx];
            const uint32_t n0 = (((sg & 15u) * 0x00204081u) & 0x01010101u) * 255u;
            const uint32_t n1 = ((((sg >> 4) & 15u) * 0x00204081u) & 0x01010101u) * 255u;
            o0 = swar_sub4(m.x ^ n0, n0);
            o1 = swar_sub4(m.y ^ n1, n1);
        };
        uint32_t u[4];
        dec_e8(v01 & 0xFFFFu, u[0], u[1]);
        dec_e8(v01 >> 16, u[2], u[3]);
        __builtin_memcpy(&f, u, 16);
    } else {
        uint32_t w0, w1, w2, w3;
        unpack8<C>(blk, g * 8 + 2 * j, s_tab, w0, w1);
        unpack8<C>(blk, g * 8 + 2 * j + 1, s_tab, w2, w3);
        const uint2 p = i8_decode8<C>(w0, w1), q = i8_decode8<C>(w2, w3);
        const uint4 u = make_uint4(p.x, p.y, q.x, q.y);
        __builtin_memcpy(&f, &u, 16);
    }
#else
    (void) h;
    uint32_t w0, w1, w2, w3;
    unpack8<C>(blk, g * 8 + 2 * j, s_tab, w0, w1);
    unpack8<C>(blk, g * 8 + 2 * j + 1, s_tab, w2, w3);
    const uint2 p = i8_decode8<C>(w0, w1), q = i8_decode8<C>(w2, w3);
    const uint4 u = make_uint4(p.x, p.y, q.x, q.y);
    __builtin_memcpy(&f, &u, 16);
#endif
    return f;
}

// Planar packed S8_K dense INT8 WMMA (used only when packed qp/ep are supplied without wire W).
template <int NQ, int NS>
__global__ void __launch_bounds__(128) k_i8_dir(const int8_t* __restrict__ qp, const float* __restrict__ ep, int rows, int K, int N, const int8_t* __restrict__ x1, const int8_t* __restrict__ x2,
                                                const float* __restrict__ xs, float* __restrict__ out, int out_stride, size_t zstride) {
#if defined(__GFX11__) || defined(__GFX12__)
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 4 + warp) * 32;
    if (row0 >= rows) return;
    const int tok0 = blockIdx.y * (NQ * 16);
    const int ntv = min(NQ, (N - tok0 + 15) >> 4);
    const int ngr = K >> 6, nsb = K >> 8, per = nsb / static_cast<int>(gridDim.z);
    const int g0 = static_cast<int>(blockIdx.z) * per * 4, g1 = g0 + per * 4;
    const int l16 = lane & 15;
#if defined(__GFX12__)
    const int boff = (lane >> 4) * 32;
#else
    const int boff = 0;
    const int r0_base = lane >> 4;
#endif
    const int8_t* ap[2];
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        const int r = row0 + 16 * t + l16;
        ap[t] = qp + static_cast<size_t>(r < rows ? r : rows - 1) * K + boff;
    }
    int trow[NQ];
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        const int tk = tok0 + 16 * q + l16;
        trow[q] = tk < N ? tk : N - 1;
    }
    float tot[2][NQ][8];
#pragma unroll
    for (int t = 0; t < 2; ++t)
#pragma unroll
        for (int q = 0; q < NQ; ++q)
#pragma unroll
            for (int i = 0; i < 8; ++i) tot[t][q][i] = 0.0f;
#pragma unroll 1
    for (int g = g0; g < g1; ++g) {
        uint4 va[2][kDirNV];
#pragma unroll
        for (int t = 0; t < 2; ++t)
#pragma unroll
            for (int v = 0; v < kDirNV; ++v) va[t][v] = *reinterpret_cast<const uint4*>(ap[t] + g * 64 + v * 16);
        float eff[2][8];
#pragma unroll
        for (int t = 0; t < 2; ++t)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
#if defined(__GFX11__)
                const int r = row0 + 16 * t + (2 * i + r0_base);
#else
                const int r = row0 + 16 * t + dk::wmma_row_of(i, lane);
#endif
                eff[t][i] = ep[static_cast<size_t>(r < rows ? r : rows - 1) * ngr + g];
            }
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            if (q < ntv) {
                const size_t tr = static_cast<size_t>(trow[q]);
                const float isq = xs[tr * ngr + g];
                iacc_t cg0 = iacc_t{0, 0, 0, 0, 0, 0, 0, 0};
                iacc_t cg1 = iacc_t{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
                for (int sl = 0; sl < NS; ++sl) {
                    if (sl == 1) {
                        cg0 = cg0 * 254;
                        cg1 = cg1 * 254;
                    }
                    uint4 vb[kDirNV];
                    const int8_t* bp = (sl == 0 ? x1 : x2) + tr * K + boff + g * 64;
#pragma unroll
                    for (int v = 0; v < kDirNV; ++v) vb[v] = *reinterpret_cast<const uint4*>(bp + v * 16);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const iu8frag_t b = dir_frag(vb, j);
                        cg0 = wmma_iu8(dir_frag(va[0], j), b, cg0);
                        cg1 = wmma_iu8(dir_frag(va[1], j), b, cg1);
                    }
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    tot[0][q][i] = fmaf(eff[0][i] * isq, static_cast<float>(cg0[i]), tot[0][q][i]);
                    tot[1][q][i] = fmaf(eff[1][i] * isq, static_cast<float>(cg1[i]), tot[1][q][i]);
                }
            }
        }
    }
    out += static_cast<size_t>(blockIdx.z) * zstride;
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        const int tk = tok0 + 16 * q + l16;
        if (q < ntv && tk < N) {
#pragma unroll
            for (int t = 0; t < 2; ++t)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
#if defined(__GFX11__)
                    const int r = row0 + 16 * t + (2 * i + r0_base);
#else
                    const int r = row0 + 16 * t + dk::wmma_row_of(i, lane);
#endif
                    if (r < rows) out[static_cast<size_t>(tk) * out_stride + r] = tot[t][q][i];
                }
        }
    }
#endif
}

// ----------------------------------------------------------------------------------------------------------------------------------------------
// Dense INT8 WMMA with double-buffered LDS-shared B-tile (128 rows x NQ*16 tokens, 128 threads = 4 waves).
// - 4 waves cooperatively load TN x 64B activations (4 lanes = 64B coalesced cache line per token; 8x fewer global B loads!).
// - Bank-conflict-free kI8Ld = 80B stride for ds_read_b128 on RDNA3; 1 __syncthreads() per 64-group via double buffering.
// - t-outer loop keeps only 1 weight sub-tile (af[4], cg, eff[8]) live -> low VGPRs & higher CU occupancy!
// - Supports all dense S_K codes (3, 4, 5, 6, 8) and 2D L2 tile swizzle (panel_x).
template <int C, int NQ, int NS>
__global__ void __launch_bounds__(128) k_i8_dir_wire_lds(const uint8_t* __restrict__ W, int rows, int K, int N,
                                                            const int8_t* __restrict__ x1, const int8_t* __restrict__ x2,
                                                            const float* __restrict__ xs, float* __restrict__ out,
                                                            int out_stride, size_t zstride, int gx, int gy, int panel_x) {
#if defined(__GFX11__)
    constexpr int TN = NQ * 16;
    constexpr int SBB = sb_bytes(C);
    constexpr float kHalfScale = code_signed(C) ? 1.0f : 0.5f;

    __shared__ __align__(16) uint8_t s_B[2][NS][TN][kI8Ld];
    __shared__ __align__(16) float s_xs[2][TN];

    const int tid_xy = static_cast<int>(blockIdx.x);
    int bx, by;
    if (panel_x > 0) {
        const int p_tiles = panel_x * gy;
        const int panel = tid_xy / p_tiles;
        const int rem = tid_xy - panel * p_tiles;
        const int bx0 = panel * panel_x;
        const int cur_px = min(panel_x, gx - bx0);
        by = rem / cur_px;
        bx = bx0 + (rem - by * cur_px);
    } else {
        by = tid_xy / gx;
        bx = tid_xy - by * gx;
    }

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int row0 = (bx * 4 + warp) * 32;
    const int tok0 = by * TN;
    const int nt = min(TN, N - tok0);
    if (nt <= 0) return;
    const int ntv = (nt + 15) >> 4;
    const int nsb = K >> 8, ngr = K >> 6;
    const int per = nsb / static_cast<int>(gridDim.z);
    const int g0 = static_cast<int>(blockIdx.z) * per * 4;
    const int g1 = g0 + per * 4;
    const int l16 = lane & 15;
    const int r0_base = lane >> 4;

    const uint8_t* wrow[2];
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        const int r = row0 + 16 * t + l16;
        wrow[t] = W + static_cast<size_t>(r < rows ? r : rows - 1) * nsb * SBB;
    }

    // Cooperative B-tile coordinates: 4 consecutive lanes read 64 contiguous bytes of one token row!
    const int b_c = tid & 3;
    const int b_r0 = tid >> 2;
    const int b_r1 = b_r0 + 32;

    uint4 rb00{}, rb01{}, rb10{}, rb11{};
    float r_xs = 0.0f;
    auto fetch_b = [&](int gi) {
        const size_t goff = static_cast<size_t>(gi) * 64 + static_cast<size_t>(b_c) * 16;
        if (b_r0 < nt) {
            const size_t ro = static_cast<size_t>(tok0 + b_r0) * K + goff;
            rb00 = *reinterpret_cast<const uint4*>(x1 + ro);
            if constexpr (NS >= 2) rb10 = *reinterpret_cast<const uint4*>(x2 + ro);
        }
        if constexpr (NQ == 4) {
            if (b_r1 < nt) {
                const size_t ro = static_cast<size_t>(tok0 + b_r1) * K + goff;
                rb01 = *reinterpret_cast<const uint4*>(x1 + ro);
                if constexpr (NS >= 2) rb11 = *reinterpret_cast<const uint4*>(x2 + ro);
            }
        }
        if (tid < TN) r_xs = (tid < nt) ? xs[static_cast<size_t>(tok0 + tid) * ngr + gi] : 0.0f;
    };
    auto store_b = [&](int buf) {
        if (b_r0 < nt) {
            *reinterpret_cast<uint4*>(s_B[buf][0][b_r0] + b_c * 16) = rb00;
            if constexpr (NS >= 2) *reinterpret_cast<uint4*>(s_B[buf][1][b_r0] + b_c * 16) = rb10;
        }
        if constexpr (NQ == 4) {
            if (b_r1 < nt) {
                *reinterpret_cast<uint4*>(s_B[buf][0][b_r1] + b_c * 16) = rb01;
                if constexpr (NS >= 2) *reinterpret_cast<uint4*>(s_B[buf][1][b_r1] + b_c * 16) = rb11;
            }
        }
        if (tid < TN) s_xs[buf][tid] = r_xs;
    };

    fetch_b(g0);
    store_b(0);
    __syncthreads();

    float tot[2][NQ][8];
#pragma unroll
    for (int t = 0; t < 2; ++t)
#pragma unroll
        for (int q = 0; q < NQ; ++q)
#pragma unroll
            for (int i = 0; i < 8; ++i) tot[t][q][i] = 0.0f;

    int buf = 0;
    const uint8_t* blk[2];
    float Dh_s[2];
    uint32_t u4[2];

#pragma unroll 1
    for (int gi = g0; gi < g1; ++gi) {
        const int g = gi & 3;
        if (g == 0) {
            const int sb = gi >> 2;
            blk[0] = wrow[0] + static_cast<size_t>(sb) * SBB;
            blk[1] = wrow[1] + static_cast<size_t>(sb) * SBB;
            Dh_s[0] = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16(blk[0])))) * (kHalfScale / 255.0f);
            Dh_s[1] = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16(blk[1])))) * (kHalfScale / 255.0f);
            u4[0] = dir_ld32_a2(blk[0] + 2);
            u4[1] = dir_ld32_a2(blk[1] + 2);
        }
        const int ngi = gi + 1;
        if constexpr (!(NS == 2 && NQ == 4)) {
            if (ngi < g1) fetch_b(ngi);
        }

        if (row0 < rows) {
            if constexpr (NQ == 1) {
                // Single token-tile (16 tokens): pair t=0,1 into 2 independent WMMA chains (cg0, cg1) sharing bf!
                float eff0[8], eff1[8];
                const float eown0 = Dh_s[0] * static_cast<float>((u4[0] >> (8 * g)) & 0xFFu);
                const float eown1 = Dh_s[1] * static_cast<float>((u4[1] >> (8 * g)) & 0xFFu);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    eff0[i] = __shfl(eown0, 2 * i + r0_base);
                    eff1[i] = __shfl(eown1, 2 * i + r0_base);
                }
                iu8frag_t af0[4], af1[4];
                auto load_af = [&](int t, iu8frag_t (&af)[4]) {
                    if constexpr (C == 8) {
#pragma unroll
                        for (int j = 0; j < 4; ++j) af[j] = dirx_afrag<C>(blk[t], g, 0, j, nullptr);
                    } else {
                        const iu8frag_t m0 = dirx_afrag<C>(blk[t], g, 0, r0_base * 2, nullptr);
                        const iu8frag_t m1 = dirx_afrag<C>(blk[t], g, 0, r0_base * 2 + 1, nullptr);
                        uint32_t u0[4], u1[4], p0[4], p1[4];
                        __builtin_memcpy(u0, &m0, 16);
                        __builtin_memcpy(u1, &m1, 16);
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            p0[k] = __shfl_xor_sync(kFull, u0[k], 16);
                            p1[k] = __shfl_xor_sync(kFull, u1[k], 16);
                        }
                        iu8frag_t f0, f1;
                        __builtin_memcpy(&f0, p0, 16);
                        __builtin_memcpy(&f1, p1, 16);
                        af[0] = r0_base ? f0 : m0;
                        af[1] = r0_base ? f1 : m1;
                        af[2] = r0_base ? m0 : f0;
                        af[3] = r0_base ? m1 : f1;
                    }
                };
                load_af(0, af0);
                load_af(1, af1);
                const float isq = s_xs[buf][l16];
                iacc_t cg0 = iacc_t{0, 0, 0, 0, 0, 0, 0, 0};
                iacc_t cg1 = iacc_t{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
                for (int sl = 0; sl < NS; ++sl) {
                    if (sl == 1) { cg0 = cg0 * 254; cg1 = cg1 * 254; }
                    const uint4* bp = reinterpret_cast<const uint4*>(s_B[buf][sl][l16]);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint4 vj = bp[j];
                        iu8frag_t bf;
                        __builtin_memcpy(&bf, &vj, 16);
                        cg0 = wmma_iu8(af0[j], bf, cg0);
                        cg1 = wmma_iu8(af1[j], bf, cg1);
                    }
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    tot[0][0][i] = fmaf(eff0[i] * isq, static_cast<float>(cg0[i]), tot[0][0][i]);
                    tot[1][0][i] = fmaf(eff1[i] * isq, static_cast<float>(cg1[i]), tot[1][0][i]);
                }
            } else {
                // NQ == 2 or 4: t-outer keeps only 1 af[4] live, while pairing q by 2 (cg0, cg1) gives 2x WMMA ILP!
#pragma unroll
                for (int t = 0; t < 2; ++t) {
                    const float eown = Dh_s[t] * static_cast<float>((u4[t] >> (8 * g)) & 0xFFu);
                    float eff[8];
#pragma unroll
                    for (int i = 0; i < 8; ++i) eff[i] = __shfl(eown, 2 * i + r0_base);

                    iu8frag_t af[4];
                    if constexpr (C == 8) {
#pragma unroll
                        for (int j = 0; j < 4; ++j) af[j] = dirx_afrag<C>(blk[t], g, 0, j, nullptr);
                    } else {
                        const iu8frag_t m0 = dirx_afrag<C>(blk[t], g, 0, r0_base * 2, nullptr);
                        const iu8frag_t m1 = dirx_afrag<C>(blk[t], g, 0, r0_base * 2 + 1, nullptr);
                        uint32_t u0[4], u1[4], p0[4], p1[4];
                        __builtin_memcpy(u0, &m0, 16);
                        __builtin_memcpy(u1, &m1, 16);
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            p0[k] = __shfl_xor_sync(kFull, u0[k], 16);
                            p1[k] = __shfl_xor_sync(kFull, u1[k], 16);
                        }
                        iu8frag_t f0, f1;
                        __builtin_memcpy(&f0, p0, 16);
                        __builtin_memcpy(&f1, p1, 16);
                        af[0] = r0_base ? f0 : m0;
                        af[1] = r0_base ? f1 : m1;
                        af[2] = r0_base ? m0 : f0;
                        af[3] = r0_base ? m1 : f1;
                    }

#pragma unroll
                    for (int p = 0; p < NQ; p += 2) {
                        if (p < ntv) {
                            const bool v1 = (p + 1 < ntv);
                            const int tk0 = p * 16 + l16;
                            const int tk1 = (p + 1) * 16 + l16;
                            const float isq0 = s_xs[buf][tk0];
                            const float isq1 = v1 ? s_xs[buf][tk1] : 0.0f;
                            iacc_t cg0 = iacc_t{0, 0, 0, 0, 0, 0, 0, 0};
                            iacc_t cg1 = iacc_t{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
                            for (int sl = 0; sl < NS; ++sl) {
                                if (sl == 1) {
                                    cg0 = cg0 * 254;
                                    if (v1) cg1 = cg1 * 254;
                                }
                                const uint4* bp0 = reinterpret_cast<const uint4*>(s_B[buf][sl][tk0]);
                                const uint4* bp1 = reinterpret_cast<const uint4*>(s_B[buf][sl][v1 ? tk1 : tk0]);
#pragma unroll
                                for (int j = 0; j < 4; ++j) {
                                    const uint4 vj0 = bp0[j];
                                    iu8frag_t bf0;
                                    __builtin_memcpy(&bf0, &vj0, 16);
                                    cg0 = wmma_iu8(af[j], bf0, cg0);
                                    if (v1) {
                                        const uint4 vj1 = bp1[j];
                                        iu8frag_t bf1;
                                        __builtin_memcpy(&bf1, &vj1, 16);
                                        cg1 = wmma_iu8(af[j], bf1, cg1);
                                    }
                                }
                            }
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                tot[t][p][i] = fmaf(eff[i] * isq0, static_cast<float>(cg0[i]), tot[t][p][i]);
                                if (v1) tot[t][p + 1][i] = fmaf(eff[i] * isq1, static_cast<float>(cg1[i]), tot[t][p + 1][i]);
                            }
                        }
                    }
                }
            }
        }
        if (ngi < g1) {
            if constexpr (NS == 2 && NQ == 4) fetch_b(ngi);
            const int nxt = buf ^ 1;
            store_b(nxt);
            __syncthreads();
            buf = nxt;
        }
    }

    if (row0 < rows) {
        out += static_cast<size_t>(blockIdx.z) * zstride;
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            const int tk = tok0 + 16 * q + l16;
            if (q < ntv && tk < N) {
#pragma unroll
                for (int t = 0; t < 2; ++t)
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int r = row0 + 16 * t + (2 * i + r0_base);
                        if (r < rows) out[static_cast<size_t>(tk) * out_stride + r] = tot[t][q][i];
                    }
            }
        }
    }
#endif
}

// ----------------------------------------------------------------------------------------------------------------------------------------------
// 128x128 LDS-shared A+B Dense INT8 WMMA (256 threads = 4 M-waves x 2 N-waves, each wave 32x64).
// - Cooperative A-decode (each thread decodes only 32 weights -> 4x less weight decode, 2x weight reuse across N-waves!).
// - Cooperative B-load (4-lane 64B coalesced loads -> 4x B reuse across M-waves, software-pipelined behind WMMA!).
// - s_eff[128] in LDS eliminates all scale __shfl instructions; loading A/B fragments per j keeps VGPRs ~112-128!
// - LDS: 21.5 KiB (NS=1) / 31.7 KiB (NS=2) -> fits 2 full 256-thread blocks (16 waves/CU) in 64 KiB LDS!
template <int C, int NS>
__global__ void __launch_bounds__(256) k_i8_dir_wire_lds128(const uint8_t* __restrict__ W, int rows, int K, int N,
                                                               const int8_t* __restrict__ x1, const int8_t* __restrict__ x2,
                                                               const float* __restrict__ xs, float* __restrict__ out,
                                                               int out_stride, size_t zstride, int gx, int gy, int panel_x) {
#if defined(__GFX11__)
    constexpr int SBB = sb_bytes(C);
    constexpr float kHalfScale = code_signed(C) ? 1.0f : 0.5f;

    __shared__ __align__(16) uint8_t s_A[128][kI8Ld];
    __shared__ __align__(16) uint8_t s_B[NS][128][kI8Ld];
    __shared__ __align__(16) float s_eff[128];
    __shared__ __align__(16) float s_xs[128];

    const int tid_xy = static_cast<int>(blockIdx.x);
    int bx, by;
    if (panel_x > 0) {
        const int p_tiles = panel_x * gy;
        const int panel = tid_xy / p_tiles;
        const int rem = tid_xy - panel * p_tiles;
        const int bx0 = panel * panel_x;
        const int cur_px = min(panel_x, gx - bx0);
        by = rem / cur_px;
        bx = bx0 + (rem - by * cur_px);
    } else {
        by = tid_xy / gx;
        bx = tid_xy - by * gx;
    }

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int m_warp = warp >> 1;   // 0..3 (32 rows each -> 128 rows)
    const int n_warp = warp & 1;    // 0..1 (64 tokens each -> 128 tokens)
    const int row0_blk = bx * 128;
    const int tok0_blk = by * 128;
    const int nt_blk = min(128, N - tok0_blk);
    if (nt_blk <= 0) return;

    const int row0_w = row0_blk + m_warp * 32;
    const int tk_w0 = n_warp * 64;
    const int ntv_w = min(4, max(0, (nt_blk - tk_w0 + 15) >> 4));
    const int nsb = K >> 8, ngr = K >> 6;
    const int per = nsb / static_cast<int>(gridDim.z);
    const int g0 = static_cast<int>(blockIdx.z) * per * 4;
    const int g1 = g0 + per * 4;
    const int l16 = lane & 15;
    const int r0_base = lane >> 4;

    // Cooperative A-decode indices (256 threads = 128 rows x 2 halves of 32 weights)
    const int a_r = tid >> 1;
    const int a_h = tid & 1;
    const int grow = (row0_blk + a_r < rows) ? (row0_blk + a_r) : (rows - 1);
    const uint8_t* wrow_a = W + static_cast<size_t>(grow) * nsb * SBB;

    // Cooperative B-load indices (256 threads = 64 rows x 4 lanes x 2 passes = 128 rows x 64B)
    const int b_c = tid & 3;
    const int b_r0 = tid >> 2;
    const int b_r1 = b_r0 + 64;

    uint4 rb00{}, rb01{}, rb10{}, rb11{};
    float r_xs = 0.0f;
    auto fetch_b = [&](int gi) {
        const size_t goff = static_cast<size_t>(gi) * 64 + static_cast<size_t>(b_c) * 16;
        if (b_r0 < nt_blk) {
            const size_t ro = static_cast<size_t>(tok0_blk + b_r0) * K + goff;
            rb00 = *reinterpret_cast<const uint4*>(x1 + ro);
            if constexpr (NS >= 2) rb10 = *reinterpret_cast<const uint4*>(x2 + ro);
        }
        if (b_r1 < nt_blk) {
            const size_t ro = static_cast<size_t>(tok0_blk + b_r1) * K + goff;
            rb01 = *reinterpret_cast<const uint4*>(x1 + ro);
            if constexpr (NS >= 2) rb11 = *reinterpret_cast<const uint4*>(x2 + ro);
        }
        if (tid < 128) r_xs = (tid < nt_blk) ? xs[static_cast<size_t>(tok0_blk + tid) * ngr + gi] : 0.0f;
    };
    auto store_b = [&]() {
        if (b_r0 < nt_blk) {
            *reinterpret_cast<uint4*>(s_B[0][b_r0] + b_c * 16) = rb00;
            if constexpr (NS >= 2) *reinterpret_cast<uint4*>(s_B[1][b_r0] + b_c * 16) = rb10;
        }
        if (b_r1 < nt_blk) {
            *reinterpret_cast<uint4*>(s_B[0][b_r1] + b_c * 16) = rb01;
            if constexpr (NS >= 2) *reinterpret_cast<uint4*>(s_B[1][b_r1] + b_c * 16) = rb11;
        }
        if (tid < 128) s_xs[tid] = r_xs;
    };

    const uint8_t* blk_a = wrow_a + static_cast<size_t>(g0 >> 2) * SBB;
    float Dh_s = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16(blk_a)))) * (kHalfScale / 255.0f);
    uint32_t u4_a = dir_ld32_a2(blk_a + 2);

    auto decode_a = [&](int g) {
        const iu8frag_t f0 = dirx_afrag<C>(blk_a, g, 0, a_h * 2, nullptr);
        const iu8frag_t f1 = dirx_afrag<C>(blk_a, g, 0, a_h * 2 + 1, nullptr);
        uint4 v0, v1;
        __builtin_memcpy(&v0, &f0, 16);
        __builtin_memcpy(&v1, &f1, 16);
        *reinterpret_cast<uint4*>(s_A[a_r] + a_h * 32) = v0;
        *reinterpret_cast<uint4*>(s_A[a_r] + a_h * 32 + 16) = v1;
        if (a_h == 0) s_eff[a_r] = Dh_s * static_cast<float>((u4_a >> (8 * g)) & 0xFFu);
    };

    // Prologue: load gi = g0 into LDS
    fetch_b(g0);
    store_b();
    decode_a(0);
    __syncthreads();

    float tot[2][4][8];
#pragma unroll
    for (int t = 0; t < 2; ++t)
#pragma unroll
        for (int q = 0; q < 4; ++q)
#pragma unroll
            for (int i = 0; i < 8; ++i) tot[t][q][i] = 0.0f;

    const uint4* a0_p = reinterpret_cast<const uint4*>(s_A[m_warp * 32 + l16]);
    const uint4* a1_p = reinterpret_cast<const uint4*>(s_A[m_warp * 32 + 16 + l16]);

#pragma unroll 1
    for (int gi = g0; gi < g1; ++gi) {
        const int ngi = gi + 1;
        if (ngi < g1) fetch_b(ngi);

        if (row0_w < rows && ntv_w > 0) {
            // 2x2 interleaved 4-accumulator WMMA (cg00, cg10, cg01, cg11): 4x WMMA ILP (zero RDNA3 RAW stalls)
            // and 2x fewer LDS reads of both s_A and s_B!
#pragma unroll
            for (int p = 0; p < 4; p += 2) {
                if (p < ntv_w) {
                    const bool v1 = (p + 1 < ntv_w);
                    const int tk0 = tk_w0 + p * 16 + l16;
                    const int tk1 = tk_w0 + (p + 1) * 16 + l16;
                    const float isq0 = s_xs[tk0];
                    const float isq1 = v1 ? s_xs[tk1] : 0.0f;
                    iacc_t cg00 = iacc_t{0, 0, 0, 0, 0, 0, 0, 0};
                    iacc_t cg10 = iacc_t{0, 0, 0, 0, 0, 0, 0, 0};
                    iacc_t cg01 = iacc_t{0, 0, 0, 0, 0, 0, 0, 0};
                    iacc_t cg11 = iacc_t{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
                    for (int sl = 0; sl < NS; ++sl) {
                        if (sl == 1) {
                            cg00 = cg00 * 254;
                            cg10 = cg10 * 254;
                            if (v1) {
                                cg01 = cg01 * 254;
                                cg11 = cg11 * 254;
                            }
                        }
                        const uint4* bp0 = reinterpret_cast<const uint4*>(s_B[sl][tk0]);
                        const uint4* bp1 = reinterpret_cast<const uint4*>(s_B[sl][v1 ? tk1 : tk0]);
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const uint4 va0 = a0_p[j], va1 = a1_p[j], vb0 = bp0[j];
                            iu8frag_t af0, af1, bf0;
                            __builtin_memcpy(&af0, &va0, 16);
                            __builtin_memcpy(&af1, &va1, 16);
                            __builtin_memcpy(&bf0, &vb0, 16);
                            cg00 = wmma_iu8(af0, bf0, cg00);
                            cg10 = wmma_iu8(af1, bf0, cg10);
                            if (v1) {
                                const uint4 vb1 = bp1[j];
                                iu8frag_t bf1;
                                __builtin_memcpy(&bf1, &vb1, 16);
                                cg01 = wmma_iu8(af0, bf1, cg01);
                                cg11 = wmma_iu8(af1, bf1, cg11);
                            }
                        }
                    }
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float e0 = s_eff[m_warp * 32 + (2 * i + r0_base)];
                        const float e1 = s_eff[m_warp * 32 + 16 + (2 * i + r0_base)];
                        tot[0][p][i] = fmaf(e0 * isq0, static_cast<float>(cg00[i]), tot[0][p][i]);
                        tot[1][p][i] = fmaf(e1 * isq0, static_cast<float>(cg10[i]), tot[1][p][i]);
                        if (v1) {
                            tot[0][p + 1][i] = fmaf(e0 * isq1, static_cast<float>(cg01[i]), tot[0][p + 1][i]);
                            tot[1][p + 1][i] = fmaf(e1 * isq1, static_cast<float>(cg11[i]), tot[1][p + 1][i]);
                        }
                    }
                }
            }
        }

        if (ngi < g1) {
            __syncthreads();
            store_b();
            const int ng = ngi & 3;
            if (ng == 0) {
                blk_a = wrow_a + static_cast<size_t>(ngi >> 2) * SBB;
                Dh_s = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16(blk_a)))) * (kHalfScale / 255.0f);
                u4_a = dir_ld32_a2(blk_a + 2);
            }
            decode_a(ng);
            __syncthreads();
        }
    }

    if (row0_w < rows && ntv_w > 0) {
        out += static_cast<size_t>(blockIdx.z) * zstride;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int tk = tok0_blk + tk_w0 + q * 16 + l16;
            if (q < ntv_w && tk < N) {
#pragma unroll
                for (int t = 0; t < 2; ++t)
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int r = row0_w + 16 * t + (2 * i + r0_base);
                        if (r < rows) out[static_cast<size_t>(tk) * out_stride + r] = tot[t][q][i];
                    }
            }
        }
    }
#endif
}

template <int C>
__global__ void __launch_bounds__(256) k_i8_decq(const uint8_t* __restrict__ W, int rows, int nsb, int8_t* __restrict__ q) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    if (gid >= static_cast<size_t>(rows) * nsb * 32) return;
    const int c = static_cast<int>(gid & 31);
    const size_t blk = gid >> 5;
    const int sb = static_cast<int>(blk % nsb);
    const size_t row = blk / nsb;
    uint32_t w0, w1;
    unpack8<C>(W + (row * nsb + sb) * sb_bytes(C), c, nullptr, w0, w1);
    *reinterpret_cast<uint2*>(q + row * nsb * 256 + sb * 256 + c * 8) = i8_decode8<C>(w0, w1);
}
template <int C>
__global__ void __launch_bounds__(256) k_i8_deceff(const uint8_t* __restrict__ W, int rows, int nsb, float* __restrict__ ep) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    if (gid >= static_cast<size_t>(rows) * nsb * 4) return;
    const int g = static_cast<int>(gid & 3);
    const size_t blk = gid >> 2;
    const int sb = static_cast<int>(blk % nsb);
    const size_t row = blk / nsb;
    const uint8_t* b = W + (row * nsb + sb) * sb_bytes(C);
    constexpr float kHalfScale = code_signed(C) ? 1.0f : 0.5f;
    ep[gid] = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16(b)))) * div255(b[2 + g]) * kHalfScale;
}

template <int C, int NQ, int NS>
void dir_wire_run(const uint8_t* W, int rows, int K, int N, const int8_t* x1, const int8_t* x2, const float* xs, float* out, int out_stride, size_t zstride, int nz, cudaStream_t s) {
    static const int swiz_kb = []() {
        const char* e = std::getenv("STRATA_Q4_DIR_SWIZZLE");
        if (!e || !e[0]) return 1024;   // ~1 MiB W panel inside gfx1103 2 MiB L2
        return std::atoi(e);
    }();
    static const int use_128 = []() {
        const char* e = std::getenv("STRATA_Q4_PF_I8_128");
        return (e && e[0] == '0') ? 0 : 1;
    }();
    if constexpr (NQ == 4 && C != 8) {
        if (use_128 && N >= 128 && rows >= 512) {
            const int gx = (rows + 127) / 128;
            const int gy = (N + 127) / 128;
            int panel_x = 0;
            if (swiz_kb > 0 && gx > 1 && gy > 1) {
                const int rb_kb = std::max(1, static_cast<int>((static_cast<size_t>(128) * (K >> 8) * sb_bytes(C)) >> 10));
                panel_x = std::max(1, std::min(gx, swiz_kb / rb_kb));
            }
            const dim3 grid(static_cast<unsigned>(gx * gy), 1u, static_cast<unsigned>(nz));
            k_i8_dir_wire_lds128<C, NS><<<grid, 256, 0, s>>>(W, rows, K, N, x1, x2, xs, out, out_stride, zstride, gx, gy, panel_x);
            return;
        }
    }
    const int gx = (rows + 127) / 128;
    const int gy = (N + NQ * 16 - 1) / (NQ * 16);
    int panel_x = 0;
    if (swiz_kb > 0 && gx > 1 && gy > 1) {
        const int rb_kb = std::max(1, static_cast<int>((static_cast<size_t>(128) * (K >> 8) * sb_bytes(C)) >> 10));
        panel_x = std::max(1, std::min(gx, swiz_kb / rb_kb));
    }
    const dim3 grid(static_cast<unsigned>(gx * gy), 1u, static_cast<unsigned>(nz));
    k_i8_dir_wire_lds<C, NQ, NS><<<grid, 128, 0, s>>>(W, rows, K, N, x1, x2, xs, out, out_stride, zstride, gx, gy, panel_x);
}

template <int NS>
void dir_wire_code(int code, int nq, const uint8_t* W, int rows, int K, int N, const int8_t* x1, const int8_t* x2, const float* xs, float* out, int out_stride, size_t zstride, int nz, cudaStream_t s) {
    auto go = [&](auto cc) {
        constexpr int C = decltype(cc)::value;
        if (nq == 4) dir_wire_run<C, 4, NS>(W, rows, K, N, x1, x2, xs, out, out_stride, zstride, nz, s);
        else if (nq == 2) dir_wire_run<C, 2, NS>(W, rows, K, N, x1, x2, xs, out, out_stride, zstride, nz, s);
        else dir_wire_run<C, 1, NS>(W, rows, K, N, x1, x2, xs, out, out_stride, zstride, nz, s);
    };
    switch (code) {
    case 3: go(std::integral_constant<int, 3>()); break;
    case 4: go(std::integral_constant<int, 4>()); break;
    case 5: go(std::integral_constant<int, 5>()); break;
    case 6: go(std::integral_constant<int, 6>()); break;
    default: go(std::integral_constant<int, 8>()); break;
    }
}

template <int NQ, int NS>
void dir_run(const int8_t* qp, const float* ep, int rows, int K, int N, const int8_t* x1, const int8_t* x2, const float* xs, float* out, int out_stride, size_t zstride, int nz, cudaStream_t s) {
    const dim3 grid(static_cast<unsigned>((rows + 127) / 128), static_cast<unsigned>((N + NQ * 16 - 1) / (NQ * 16)), static_cast<unsigned>(nz));
    k_i8_dir<NQ, NS><<<grid, 128, 0, s>>>(qp, ep, rows, K, N, x1, x2, xs, out, out_stride, zstride);
}
template <int NS>
void dir_nq_packed(int nq, const int8_t* qp, const float* ep, int rows, int K, int N, const int8_t* x1, const int8_t* x2, const float* xs, float* out, int out_stride, size_t zstride, int nz, cudaStream_t s) {
    if (nq == 4) dir_run<4, NS>(qp, ep, rows, K, N, x1, x2, xs, out, out_stride, zstride, nz, s);
    else if (nq == 2) dir_run<2, NS>(qp, ep, rows, K, N, x1, x2, xs, out, out_stride, zstride, nz, s);
    else dir_run<1, NS>(qp, ep, rows, K, N, x1, x2, xs, out, out_stride, zstride, nz, s);
}

// ----------------------------------------------------------------------------------------------------------------------------------------------
// Routed MoE INT8 WMMA with double-buffered LDS-shared B-tile + compacted persistent work-stealing (all 8 codes 1..8).
// - s_tab[512] loaded ONCE per block before the persistent loop (1-inst uint4 copy for C=1,7; 0 LDS for C=2,3,4,5,6,8).
// - Cooperative gathered B-tile load: 4 consecutive lanes read 64 contiguous bytes of one pair's activation row (8x less
//   global B traffic, 4x better coalescing, 0 bank conflicts on ds_read_b128, 1 __syncthreads() per 64-group).
// - t-outer loop keeps VGPRs low (~120-150 VGPRs vs 215-254 baseline!) -> higher wave occupancy on 6-WGP gfx1103!

template <int C, bool DN, int NS, int NQ>
__device__ __forceinline__ void dirx_lds_tile(const uint8_t* __restrict__ wbase, int rb, int rows, int K,
                                              const int* __restrict__ pairs, int nt, int top_k,
                                              const int8_t* __restrict__ x1, const int8_t* __restrict__ x2,
                                              const float* __restrict__ xs, float* __restrict__ out,
                                              const uint32_t* s_tab,
                                              uint8_t (&s_B)[2][NS][NQ * 16][kI8Ld],
                                              float (&s_xs)[2][NQ * 16],
                                              int (&s_trow)[NQ * 16],
                                              int (&s_opair)[NQ * 16]) {
#if defined(__GFX11__)
    constexpr int TN = NQ * 16;
    constexpr int kBP = (NQ == 4) ? 2 : 1;
    constexpr int SBB = sb_bytes(C);
    constexpr float kHalfScale = code_signed(C) ? 1.0f : 0.5f;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int row0 = (rb * 4 + warp) * 32;
    const int ntv = (nt + 15) >> 4;
    const int nsb = K >> 8, ngr = K >> 6;
    const int l16 = lane & 15;
    const int r0_base = lane >> 4;

    // Load gathered pair/token indices for this tile once into LDS
    if (tid < TN) {
        if (tid < nt) {
            const int p = pairs[tid];
            s_opair[tid] = p;
            s_trow[tid] = DN ? p : (p / top_k);
        } else {
            s_opair[tid] = -1;
            s_trow[tid] = -1;
        }
    }
    __syncthreads();

    const uint8_t* wrow[2];
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        const int r = row0 + 16 * t + l16;
        wrow[t] = wbase + static_cast<size_t>(r < rows ? r : rows - 1) * nsb * SBB;
    }

    const int b_c = tid & 3;
    const int b_r0 = tid >> 2;
    const int b_r1 = b_r0 + 32;

    uint4 rb00{}, rb01{}, rb10{}, rb11{};
    float r_xs = 0.0f;
    auto fetch_b = [&](int gi) {
        const size_t goff = static_cast<size_t>(gi) * 64 + static_cast<size_t>(b_c) * 16;
        if (b_r0 < nt) {
            const size_t ro = static_cast<size_t>(s_trow[b_r0]) * K + goff;
            rb00 = *reinterpret_cast<const uint4*>(x1 + ro);
            if constexpr (NS >= 2) rb10 = *reinterpret_cast<const uint4*>(x2 + ro);
        }
        if constexpr (NQ == 4) {
            if (b_r1 < nt) {
                const size_t ro = static_cast<size_t>(s_trow[b_r1]) * K + goff;
                rb01 = *reinterpret_cast<const uint4*>(x1 + ro);
                if constexpr (NS >= 2) rb11 = *reinterpret_cast<const uint4*>(x2 + ro);
            }
        }
        if (tid < TN) r_xs = (tid < nt) ? xs[static_cast<size_t>(s_trow[tid]) * ngr + gi] : 0.0f;
    };
    auto store_b = [&](int buf) {
        if (b_r0 < nt) {
            *reinterpret_cast<uint4*>(s_B[buf][0][b_r0] + b_c * 16) = rb00;
            if constexpr (NS >= 2) *reinterpret_cast<uint4*>(s_B[buf][1][b_r0] + b_c * 16) = rb10;
        }
        if constexpr (NQ == 4) {
            if (b_r1 < nt) {
                *reinterpret_cast<uint4*>(s_B[buf][0][b_r1] + b_c * 16) = rb01;
                if constexpr (NS >= 2) *reinterpret_cast<uint4*>(s_B[buf][1][b_r1] + b_c * 16) = rb11;
            }
        }
        if (tid < TN) s_xs[buf][tid] = r_xs;
    };

    fetch_b(0);
    store_b(0);
    __syncthreads();

    float tot[2][NQ][8];
#pragma unroll
    for (int t = 0; t < 2; ++t)
#pragma unroll
        for (int q = 0; q < NQ; ++q)
#pragma unroll
            for (int i = 0; i < 8; ++i) tot[t][q][i] = 0.0f;

    int buf = 0;
    const uint8_t* blk[2];
    float Dh_s[2];
    uint32_t u4[2];

#pragma unroll 1
    for (int gi = 0; gi < ngr; ++gi) {
        const int g = gi & 3;
        if (g == 0) {
            const int sb = gi >> 2;
            blk[0] = wrow[0] + static_cast<size_t>(sb) * SBB;
            blk[1] = wrow[1] + static_cast<size_t>(sb) * SBB;
            Dh_s[0] = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16(blk[0])))) * (kHalfScale / 255.0f);
            Dh_s[1] = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16(blk[1])))) * (kHalfScale / 255.0f);
            u4[0] = dir_ld32_a2(blk[0] + 2);
            u4[1] = dir_ld32_a2(blk[1] + 2);
        }
        const int ngi = gi + 1;
        if (ngi < ngr) fetch_b(ngi);

        if (row0 < rows) {
            if constexpr (NQ == 1) {
                float eff0[8], eff1[8];
                const float eown0 = Dh_s[0] * static_cast<float>((u4[0] >> (8 * g)) & 0xFFu);
                const float eown1 = Dh_s[1] * static_cast<float>((u4[1] >> (8 * g)) & 0xFFu);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    eff0[i] = __shfl(eown0, 2 * i + r0_base);
                    eff1[i] = __shfl(eown1, 2 * i + r0_base);
                }
                iu8frag_t af0[4], af1[4];
                auto load_af = [&](int t, iu8frag_t (&af)[4]) {
                    if constexpr (C == 8) {
#pragma unroll
                        for (int j = 0; j < 4; ++j) af[j] = dirx_afrag<C>(blk[t], g, 0, j, s_tab);
                    } else {
                        const iu8frag_t m0 = dirx_afrag<C>(blk[t], g, 0, r0_base * 2, s_tab);
                        const iu8frag_t m1 = dirx_afrag<C>(blk[t], g, 0, r0_base * 2 + 1, s_tab);
                        uint32_t u0[4], u1[4], p0[4], p1[4];
                        __builtin_memcpy(u0, &m0, 16);
                        __builtin_memcpy(u1, &m1, 16);
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            p0[k] = __shfl_xor_sync(kFull, u0[k], 16);
                            p1[k] = __shfl_xor_sync(kFull, u1[k], 16);
                        }
                        iu8frag_t f0, f1;
                        __builtin_memcpy(&f0, p0, 16);
                        __builtin_memcpy(&f1, p1, 16);
                        af[0] = r0_base ? f0 : m0;
                        af[1] = r0_base ? f1 : m1;
                        af[2] = r0_base ? m0 : f0;
                        af[3] = r0_base ? m1 : f1;
                    }
                };
                load_af(0, af0);
                load_af(1, af1);
                const float isq = s_xs[buf][l16];
                iacc_t cg0 = iacc_t{0, 0, 0, 0, 0, 0, 0, 0};
                iacc_t cg1 = iacc_t{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
                for (int sl = 0; sl < NS; ++sl) {
                    if (sl == 1) { cg0 = cg0 * 254; cg1 = cg1 * 254; }
                    const uint4* bp = reinterpret_cast<const uint4*>(s_B[buf][sl][l16]);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint4 vj = bp[j];
                        iu8frag_t bf;
                        __builtin_memcpy(&bf, &vj, 16);
                        cg0 = wmma_iu8(af0[j], bf, cg0);
                        cg1 = wmma_iu8(af1[j], bf, cg1);
                    }
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    tot[0][0][i] = fmaf(eff0[i] * isq, static_cast<float>(cg0[i]), tot[0][0][i]);
                    tot[1][0][i] = fmaf(eff1[i] * isq, static_cast<float>(cg1[i]), tot[1][0][i]);
                }
            } else {
#pragma unroll
                for (int t = 0; t < 2; ++t) {
                    const float eown = Dh_s[t] * static_cast<float>((u4[t] >> (8 * g)) & 0xFFu);
                    float eff[8];
#pragma unroll
                    for (int i = 0; i < 8; ++i) eff[i] = __shfl(eown, 2 * i + r0_base);

                    iu8frag_t af[4];
                    if constexpr (C == 8) {
#pragma unroll
                        for (int j = 0; j < 4; ++j) af[j] = dirx_afrag<C>(blk[t], g, 0, j, s_tab);
                    } else {
                        // Half-wave cooperative A-decode: lanes 0..15 decode j=0,1; lanes 16..31 decode j=2,3; swap via xor 16!
                        // Halves global W loads, bit-unpack ALU, and E8P/trit LDS traffic with 0 extra LDS and 0 barriers.
                        const iu8frag_t m0 = dirx_afrag<C>(blk[t], g, 0, r0_base * 2, s_tab);
                        const iu8frag_t m1 = dirx_afrag<C>(blk[t], g, 0, r0_base * 2 + 1, s_tab);
                        uint32_t u0[4], u1[4], p0[4], p1[4];
                        __builtin_memcpy(u0, &m0, 16);
                        __builtin_memcpy(u1, &m1, 16);
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            p0[k] = __shfl_xor_sync(kFull, u0[k], 16);
                            p1[k] = __shfl_xor_sync(kFull, u1[k], 16);
                        }
                        iu8frag_t f0, f1;
                        __builtin_memcpy(&f0, p0, 16);
                        __builtin_memcpy(&f1, p1, 16);
                        af[0] = r0_base ? f0 : m0;
                        af[1] = r0_base ? f1 : m1;
                        af[2] = r0_base ? m0 : f0;
                        af[3] = r0_base ? m1 : f1;
                    }

#pragma unroll
                    for (int p = 0; p < NQ; p += 2) {
                        if (p < ntv) {
                            const bool v1 = (p + 1 < ntv);
                            const int tk0 = p * 16 + l16;
                            const int tk1 = (p + 1) * 16 + l16;
                            const float isq0 = s_xs[buf][tk0];
                            const float isq1 = v1 ? s_xs[buf][tk1] : 0.0f;
                            iacc_t cg0 = iacc_t{0, 0, 0, 0, 0, 0, 0, 0};
                            iacc_t cg1 = iacc_t{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
                            for (int sl = 0; sl < NS; ++sl) {
                                if (sl == 1) {
                                    cg0 = cg0 * 254;
                                    if (v1) cg1 = cg1 * 254;
                                }
                                const uint4* bp0 = reinterpret_cast<const uint4*>(s_B[buf][sl][tk0]);
                                const uint4* bp1 = reinterpret_cast<const uint4*>(s_B[buf][sl][v1 ? tk1 : tk0]);
#pragma unroll
                                for (int j = 0; j < 4; ++j) {
                                    const uint4 vj0 = bp0[j];
                                    iu8frag_t bf0;
                                    __builtin_memcpy(&bf0, &vj0, 16);
                                    cg0 = wmma_iu8(af[j], bf0, cg0);
                                    if (v1) {
                                        const uint4 vj1 = bp1[j];
                                        iu8frag_t bf1;
                                        __builtin_memcpy(&bf1, &vj1, 16);
                                        cg1 = wmma_iu8(af[j], bf1, cg1);
                                    }
                                }
                            }
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                tot[t][p][i] = fmaf(eff[i] * isq0, static_cast<float>(cg0[i]), tot[t][p][i]);
                                if (v1) tot[t][p + 1][i] = fmaf(eff[i] * isq1, static_cast<float>(cg1[i]), tot[t][p + 1][i]);
                            }
                        }
                    }
                }
            }
        }
        if (ngi < ngr) {
            const int nxt = buf ^ 1;
            store_b(nxt);
            __syncthreads();
            buf = nxt;
        }
    }

    if (row0 < rows) {
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            const int op = s_opair[q * 16 + l16];
            if (op >= 0) {
#pragma unroll
                for (int t = 0; t < 2; ++t)
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int r = row0 + 16 * t + (2 * i + r0_base);
                        if (r < rows) out[static_cast<size_t>(op) * rows + r] = tot[t][q][i];
                    }
            }
        }
    }
#endif
}

// Persistent compacted per-code MoE INT8 WMMA kernel: launches only a compact persistent grid (zero wasted empty blocks!),
// amortizes s_tab LDS load across all tiles processed by a block, and dynamically load-balances heavy vs light tiles.
template <int C, bool DN, int NS, int NQ>
__global__ void __launch_bounds__(128) k_i8_dirx_lds_c(const uint8_t* __restrict__ sec4, const ExpertDesc* __restrict__ desc, int layer_base,
                                                       const uint8_t* const* __restrict__ slab_ptrs, const int* __restrict__ perm,
                                                       const int* __restrict__ code_tile_e, const int* __restrict__ code_tile_j, int code_stride,
                                                       const int* __restrict__ exp_start, const int* __restrict__ exp_cnt,
                                                       const int* __restrict__ code_ntiles, int* __restrict__ code_cursor,
                                                       int gx, int top_k, int rows, int K, int I,
                                                       const int8_t* __restrict__ x1, const int8_t* __restrict__ x2,
                                                       const float* __restrict__ xs, float* __restrict__ out, const uint32_t* __restrict__ e8p) {
#if defined(__GFX11__)
    const int n_tiles = code_ntiles[C];
    if (n_tiles <= 0) return;

    __shared__ __align__(16) uint32_t s_tab[(C == 1 || C == 7) ? 512 : 1];
    __shared__ __align__(16) uint8_t s_B[2][NS][NQ * 16][kI8Ld];
    __shared__ __align__(16) float s_xs[2][NQ * 16];
    __shared__ int s_trow[NQ * 16];
    __shared__ int s_opair[NQ * 16];
    __shared__ int s_w;

    const int tid = threadIdx.x;
    if constexpr (C == 7) {
        reinterpret_cast<uint4*>(s_tab)[tid] = reinterpret_cast<const uint4*>(e8p)[tid];
        __syncthreads();
    } else if constexpr (C == 1) {
        reinterpret_cast<uint4*>(s_tab)[tid] = reinterpret_cast<const uint4*>(g_trit_tab)[tid];
        __syncthreads();
    }

    const int total_work = n_tiles * gx;
    const int* cte = code_tile_e + C * code_stride;
    const int* ctj = code_tile_j + C * code_stride;

    for (;;) {
        if (tid == 0) s_w = atomicAdd(&code_cursor[C], 1);
        __syncthreads();
        const int w = s_w;
        if (w >= total_work) break;
        const int tile = w / gx;
        const int rb = w - tile * gx;
        const int e = cte[tile], jt = ctj[tile];
        const ExpertDesc d = desc[layer_base + e];
        const uint8_t* slab = slab_ptrs ? slab_ptrs[layer_base + e] : (sec4 + d.off);
        if (slab) {
            const int first = exp_start[e] + jt * (NQ * 16);
            const int nt = min(NQ * 16, exp_cnt[e] - jt * (NQ * 16));
            dirx_lds_tile<C, DN, NS, NQ>(slab + (DN ? d.dn_off : 2 * I), rb, rows, K, perm + first, nt, top_k,
                                         x1, x2, xs, out, s_tab, s_B, s_xs, s_trow, s_opair);
        }
        __syncthreads();   // protect s_B/s_trow/s_opair/s_w before next persistent iteration
    }
#endif
}

// Non-compacted fallback (only when n_exp > 256 so code_tile lists are inactive).
template <int C, bool DN, int NS, int NQ>
__global__ void __launch_bounds__(128) k_i8_dirx_lds(const uint8_t* __restrict__ sec4, const ExpertDesc* __restrict__ desc, int layer_base,
                                                     const uint8_t* const* __restrict__ slab_ptrs, const int* __restrict__ perm,
                                                     const int* __restrict__ tile_e, const int* __restrict__ tile_j,
                                                     const int* __restrict__ exp_start, const int* __restrict__ exp_cnt,
                                                     const int* __restrict__ ntiles, int top_k, int rows, int K, int I,
                                                     const int8_t* __restrict__ x1, const int8_t* __restrict__ x2,
                                                     const float* __restrict__ xs, float* __restrict__ out,
                                                     const uint32_t* __restrict__ e8p, int min_nt = 0) {
#if defined(__GFX11__)
    const int tile = blockIdx.y;
    if (tile >= ntiles[0]) return;
    const int e = tile_e[tile], jt = tile_j[tile];
    const int ecnt = exp_cnt[e];
    if (ecnt < min_nt) return;
    const ExpertDesc d = desc[layer_base + e];
    if ((DN ? d.dn_code : d.gu_code) != C) return;
    const uint8_t* slab = slab_ptrs ? slab_ptrs[layer_base + e] : (sec4 + d.off);
    if (!slab) return;

    __shared__ __align__(16) uint32_t s_tab[(C == 1 || C == 7) ? 512 : 1];
    __shared__ __align__(16) uint8_t s_B[2][NS][NQ * 16][kI8Ld];
    __shared__ __align__(16) float s_xs[2][NQ * 16];
    __shared__ int s_trow[NQ * 16];
    __shared__ int s_opair[NQ * 16];

    const int tid = threadIdx.x;
    if constexpr (C == 7) {
        reinterpret_cast<uint4*>(s_tab)[tid] = reinterpret_cast<const uint4*>(e8p)[tid];
        __syncthreads();
    } else if constexpr (C == 1) {
        reinterpret_cast<uint4*>(s_tab)[tid] = reinterpret_cast<const uint4*>(g_trit_tab)[tid];
        __syncthreads();
    }
    const int first = exp_start[e] + jt * (NQ * 16);
    const int nt = min(NQ * 16, ecnt - jt * (NQ * 16));
    dirx_lds_tile<C, DN, NS, NQ>(slab + (DN ? d.dn_off : 2 * I), static_cast<int>(blockIdx.x), rows, K, perm + first, nt, top_k,
                                 x1, x2, xs, out, s_tab, s_B, s_xs, s_trow, s_opair);
#endif
}
