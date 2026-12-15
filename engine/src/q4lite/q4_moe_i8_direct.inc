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

typedef uint64_t dir_u64_a2_t __attribute__((aligned(2)));
typedef uint32_t dir_u32_a2_t __attribute__((aligned(2)));
typedef uint16_t dir_u16_a2_t __attribute__((aligned(2)));
__device__ __forceinline__ uint64_t dir_ld64_a2(const uint8_t* p) { return *reinterpret_cast<const dir_u64_a2_t*>(p); }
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
        const uint64_t q0 = dir_ld64_a2(pl);
        const uint64_t q1 = dir_ld64_a2(pl + 8);
        const uint32_t u[4] = {static_cast<uint32_t>(q0), static_cast<uint32_t>(q0 >> 32),
                               static_cast<uint32_t>(q1), static_cast<uint32_t>(q1 >> 32)};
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
            w |= (__mul24(h4, 0x00204081u) & 0x01010101u) << 2;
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
            w0 |= (__mul24(h8 & 0xFu, 0x00204081u) & 0x01010101u) << 4;
            w1 |= (__mul24(h8 >> 4, 0x00204081u) & 0x01010101u) << 4;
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
            const uint32_t b0 = __mul24(sg & 15u, 0x00204081u) & 0x01010101u;
            const uint32_t b1 = __mul24((sg >> 4) & 15u, 0x00204081u) & 0x01010101u;
            const uint32_t n0 = (b0 << 8) - b0;
            const uint32_t n1 = (b1 << 8) - b1;
            const uint32_t nx = (0x80808080u - m.x) ^ 0x80808080u;
            const uint32_t ny = (0x80808080u - m.y) ^ 0x80808080u;
            o0 = (m.x & ~n0) | (nx & n0);
            o1 = (m.y & ~n1) | (ny & n1);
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

#if defined(__GFX11__)
using dir_g_u8_t  = const uint8_t  __attribute__((address_space(1)));
using dir_g_u16_t = const uint16_t __attribute__((address_space(1), aligned(2)));
using dir_g_u32_t = const uint32_t __attribute__((address_space(1), aligned(2)));
using dir_g_u64_t = const uint64_t __attribute__((address_space(1), aligned(2)));

__device__ __forceinline__ dir_g_u8_t* dir_to_global(const uint8_t* p) {
    return reinterpret_cast<dir_g_u8_t*>(reinterpret_cast<uintptr_t>(p));
}
__device__ __forceinline__ float dir_hdr_eff(uint64_t hdr, int g, float hs_div_255) {
    const float dh = __half2float(__ushort_as_half(static_cast<unsigned short>(hdr & 0xFFFFu))) * hs_div_255;
    const uint32_t u4 = static_cast<uint32_t>(hdr >> 16);
    return dh * static_cast<float>((u4 >> (8 * g)) & 0xFFu);
}

// Split raw global_load prefetch (BEFORE WMMA) + decode (AFTER WMMA) so every S_K weight load
// stays 100% in flight behind WMMA with pure global_load_* (zero flat_load, zero lgkmcnt stall)!
template <int C> struct DirRawA { uint4 v; };
template <> struct DirRawA<2> { uint32_t pk; };
template <> struct DirRawA<3> { uint32_t pk; uint16_t hb; };
template <> struct DirRawA<4> { uint64_t p01; };
template <> struct DirRawA<5> { uint64_t p01; uint16_t hb; };
template <> struct DirRawA<6> { uint64_t p01; uint32_t ph; };
template <> struct DirRawA<7> { uint32_t v01; };
template <> struct DirRawA<8> { uint64_t q0, q1; };

template <int C>
__device__ __forceinline__ DirRawA<C> dir_prefetch_raw(dir_g_u8_t* blk, int g, int j, const uint32_t* s_tab) {
    DirRawA<C> r{};
    const int idx0 = g * 64 + j * 16;
    if constexpr (C == 8) {
        dir_g_u8_t* pl = blk + 6 + idx0;
        r.q0 = *reinterpret_cast<dir_g_u64_t*>(pl);
        r.q1 = *reinterpret_cast<dir_g_u64_t*>(pl + 8);
    } else if constexpr (C == 7) {
        r.v01 = *reinterpret_cast<dir_g_u32_t*>(blk + 6 + g * 16 + j * 4);
    } else if constexpr (C == 4) {
        r.p01 = *reinterpret_cast<dir_g_u64_t*>(blk + 6 + g * 32 + j * 8);
    } else if constexpr (C == 3) {
        r.pk = *reinterpret_cast<dir_g_u32_t*>(blk + 6 + (idx0 >> 2));
        r.hb = *reinterpret_cast<dir_g_u16_t*>(blk + 70 + (idx0 >> 3));
    } else if constexpr (C == 5) {
        r.p01 = *reinterpret_cast<dir_g_u64_t*>(blk + 6 + (idx0 >> 1));
        r.hb = *reinterpret_cast<dir_g_u16_t*>(blk + 134 + (idx0 >> 3));
    } else if constexpr (C == 6) {
        r.p01 = *reinterpret_cast<dir_g_u64_t*>(blk + 6 + (idx0 >> 1));
        r.ph = *reinterpret_cast<dir_g_u32_t*>(blk + 134 + (idx0 >> 2));
    } else if constexpr (C == 2) {
        r.pk = *reinterpret_cast<dir_g_u32_t*>(blk + 6 + (idx0 >> 2));
    } else {
        const iu8frag_t f0 = dirx_afrag<C>(reinterpret_cast<const uint8_t*>(reinterpret_cast<uintptr_t>(blk)), g, 0, j, s_tab);
        __builtin_memcpy(&r.v, &f0, 16);
    }
    return r;
}

template <int C>
__device__ __forceinline__ uint4 dir_decode_raw(const DirRawA<C>& r, const uint32_t* s_tab) {
    if constexpr (C == 8) {
        return make_uint4(static_cast<uint32_t>(r.q0), static_cast<uint32_t>(r.q0 >> 32),
                          static_cast<uint32_t>(r.q1), static_cast<uint32_t>(r.q1 >> 32));
    } else if constexpr (C == 7) {
        auto dec_e8 = [&](uint32_t v, uint32_t& o0, uint32_t& o1) {
            const uint32_t idx = v & 0xFFu, sg = v >> 8;
            const uint2 m = reinterpret_cast<const uint2*>(s_tab)[idx];
            const uint32_t b0 = __mul24(sg & 15u, 0x00204081u) & 0x01010101u;
            const uint32_t b1 = __mul24((sg >> 4) & 15u, 0x00204081u) & 0x01010101u;
            const uint32_t n0 = (b0 << 8) - b0;
            const uint32_t n1 = (b1 << 8) - b1;
            const uint32_t nx = (0x80808080u - m.x) ^ 0x80808080u;
            const uint32_t ny = (0x80808080u - m.y) ^ 0x80808080u;
            o0 = (m.x & ~n0) | (nx & n0);
            o1 = (m.y & ~n1) | (ny & n1);
        };
        uint4 u;
        dec_e8(r.v01 & 0xFFFFu, u.x, u.y);
        dec_e8(r.v01 >> 16, u.z, u.w);
        return u;
    } else if constexpr (C == 4) {
        auto unpack4 = [](uint32_t pk, uint32_t& o0, uint32_t& o1) {
            const uint32_t lo = pk & 0x0F0F0F0Fu, hi = (pk >> 4) & 0x0F0F0F0Fu;
            const uint32_t w0 = __builtin_amdgcn_perm(hi, lo, 0x05010400u);
            const uint32_t w1 = __builtin_amdgcn_perm(hi, lo, 0x07030602u);
            constexpr uint32_t Kc = (0x80u - 15u) * 0x01010101u;
            o0 = ((w0 << 1) + Kc) ^ 0x80808080u;
            o1 = ((w1 << 1) + Kc) ^ 0x80808080u;
        };
        uint4 u;
        unpack4(static_cast<uint32_t>(r.p01), u.x, u.y);
        unpack4(static_cast<uint32_t>(r.p01 >> 32), u.z, u.w);
        return u;
    } else if constexpr (C == 3) {
        auto unpack3_4 = [](uint32_t c, uint32_t h4) -> uint32_t {
            const uint32_t x = (c | (c << 12)) & 0x000F000Fu;
            uint32_t w = (x | (x << 6)) & 0x03030303u;
            w |= (__mul24(h4, 0x00204081u) & 0x01010101u) << 2;
            constexpr uint32_t Kc = (0x80u - 7u) * 0x01010101u;
            return ((w << 1) + Kc) ^ 0x80808080u;
        };
        const uint32_t pk = r.pk, hb = r.hb;
        return make_uint4(unpack3_4(pk & 0xFFu, hb & 0xFu),
                          unpack3_4((pk >> 8) & 0xFFu, (hb >> 4) & 0xFu),
                          unpack3_4((pk >> 16) & 0xFFu, (hb >> 8) & 0xFu),
                          unpack3_4(pk >> 24, hb >> 12));
    } else if constexpr (C == 5) {
        auto unpack5 = [](uint32_t pk, uint32_t h8, uint32_t& o0, uint32_t& o1) {
            const uint32_t lo = pk & 0x0F0F0F0Fu, hi = (pk >> 4) & 0x0F0F0F0Fu;
            uint32_t w0 = __builtin_amdgcn_perm(hi, lo, 0x05010400u);
            uint32_t w1 = __builtin_amdgcn_perm(hi, lo, 0x07030602u);
            w0 |= (__mul24(h8 & 0xFu, 0x00204081u) & 0x01010101u) << 4;
            w1 |= (__mul24(h8 >> 4, 0x00204081u) & 0x01010101u) << 4;
            constexpr uint32_t Kc = (0x80u - 31u) * 0x01010101u;
            o0 = ((w0 << 1) + Kc) ^ 0x80808080u;
            o1 = ((w1 << 1) + Kc) ^ 0x80808080u;
        };
        uint4 u;
        unpack5(static_cast<uint32_t>(r.p01), r.hb & 0xFFu, u.x, u.y);
        unpack5(static_cast<uint32_t>(r.p01 >> 32), r.hb >> 8, u.z, u.w);
        return u;
    } else if constexpr (C == 6) {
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
        uint4 u;
        unpack6(static_cast<uint32_t>(r.p01), r.ph & 0xFFFFu, u.x, u.y);
        unpack6(static_cast<uint32_t>(r.p01 >> 32), r.ph >> 16, u.z, u.w);
        return u;
    } else if constexpr (C == 2) {
        auto unpack2_4 = [](uint32_t c) -> uint32_t {
            const uint32_t x = (c | (c << 12)) & 0x000F000Fu;
            const uint32_t w = (x | (x << 6)) & 0x03030303u;
            constexpr uint32_t Kc = (0x80u - 3u) * 0x01010101u;
            return ((w << 1) + Kc) ^ 0x80808080u;
        };
        const uint32_t pk = r.pk;
        return make_uint4(unpack2_4(pk & 0xFFu), unpack2_4((pk >> 8) & 0xFFu),
                          unpack2_4((pk >> 16) & 0xFFu), unpack2_4(pk >> 24));
    } else {
        (void)s_tab;
        return r.v;
    }
}
#endif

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
                    // Half-wave split (lanes 0..15 load j=0,1; lanes 16..31 load j=2,3) + shfl_xor(16) cuts VMEM loads 2x for ALL codes incl. C==8!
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
                    {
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

    // Coalesced per-warp LDS transpose epilogue reusing dead s_B (>= 2560 B; 4 warps x 4 toks x 33 floats = 2112 B, zero extra LDS).
    // Converts strided out_stride stores (up to 993 KB stride on lm_head!) into 100% coalesced 128B warp writes.
    __syncthreads();
    if (row0 < rows) {
        out += static_cast<size_t>(blockIdx.z) * zstride;
        auto* s_ep = reinterpret_cast<float (*)[4][33]>(s_B);
        const int r_out = row0 + lane;
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            if (q >= ntv) break;
            const int qtok0 = tok0 + 16 * q;
#pragma unroll
            for (int kb = 0; kb < 16; kb += 4) {
                if (qtok0 + kb >= N) break;
                if (l16 >= kb && l16 < kb + 4) {
                    const int lk = l16 - kb;
#pragma unroll
                    for (int t = 0; t < 2; ++t)
#pragma unroll
                        for (int i = 0; i < 8; ++i)
                            s_ep[warp][lk][16 * t + 2 * i + r0_base] = tot[t][q][i];
                }
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                if (r_out < rows) {
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const int tk = qtok0 + kb + k;
                        if (tk < N) out[static_cast<size_t>(tk) * out_stride + r_out] = s_ep[warp][k][lane];
                    }
                }
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            }
        }
    }
#endif
}

// ----------------------------------------------------------------------------------------------------------------------------------------------
// 64x128 Double-Buffered LDS-shared A+B Dense INT8 WMMA (256 threads = 2 M-waves x 4 N-waves, each wave 32x32, NS=1).
// - Supports ALL dense S_K codes (3, 4, 5, 6, 8) with 4 threads/row cooperative 64B A-loads (4x less weight decode, 4x weight reuse!).
// - Double-buffered s_A[2][64][80] + s_B[2][128][80] = 32,256 B LDS -> ONLY 1 __syncthreads() per 64-group, 100% overlapped A+B prefetch!
// - #pragma unroll 1 on j keeps VGPRs ~122 (<= 128 -> 8 waves/SIMD = 2 FULL blocks/CU, 0 spills!) -> 8.5-9.0 TFLOPS on gfx1103!
// - Zero-barrier per-warp LDS transpose epilogue emits 100% coalesced float4 writes!
template <int C>
__global__ void __launch_bounds__(256) k_i8_dir_wire_lds64x128(const uint8_t* __restrict__ W, int rows, int K, int N,
                                                               const int8_t* __restrict__ x1,
                                                               const float* __restrict__ xs, float* __restrict__ out,
                                                               int out_stride, size_t zstride, int gx, int gy, int panel_x) {
#if defined(__GFX11__)
    constexpr int SBB = sb_bytes(C);
    constexpr float kHalfScale = code_signed(C) ? 1.0f : 0.5f;

    __shared__ __align__(16) union {
        struct {
            uint8_t s_A[2][64][kI8Ld];
            uint8_t s_B[2][128][kI8Ld];
            float s_eff[2][64];
            float s_xs[2][128];
        } k;
        float s_out[8][16][36];
    } smem;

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
    const int m_warp = warp >> 2;   // 0..1 (32 rows each -> 64 rows)
    const int n_warp = warp & 3;    // 0..3 (32 tokens each -> 128 tokens)
    const int row0_blk = bx * 64;
    const int tok0_blk = by * 128;
    const int nt_blk = min(128, N - tok0_blk);
    if (nt_blk <= 0) return;

    const int row0_w = row0_blk + m_warp * 32;
    const int tk_w0 = n_warp * 32;
    const int nsb = K >> 8, ngr = K >> 6;
    const int per = nsb / static_cast<int>(gridDim.z);
    const int g0 = static_cast<int>(blockIdx.z) * per * 4;
    const int g1 = g0 + per * 4;
    const int l16 = lane & 15;
    const int r0_base = lane >> 4;

    // Cooperative A-load: 256 threads = 64 rows x 4 chunks of 16B (= 64B contiguous per row!)
    const int a_r = tid >> 2;
    const int a_c = tid & 3;
    const int grow = min(row0_blk + a_r, rows - 1);
    dir_g_u8_t* wrow_a = dir_to_global(W) + static_cast<size_t>(grow) * nsb * SBB;

    // Cooperative B-load: 256 threads = 64 rows x 4 chunks of 16B x 2 passes (= 128 rows x 64B)
    const int b_r0 = tid >> 2;
    const int b_r1 = b_r0 + 64;
    const int b_c = tid & 3;
    const size_t b_ro0 = static_cast<size_t>(tok0_blk + min(b_r0, nt_blk - 1)) * K + static_cast<size_t>(b_c) * 16;
    const size_t b_ro1 = static_cast<size_t>(tok0_blk + min(b_r1, nt_blk - 1)) * K + static_cast<size_t>(b_c) * 16;
    const size_t xs_ro = static_cast<size_t>(tok0_blk + min(tid & 127, nt_blk - 1)) * ngr;
    const bool xs_ok = (tid < nt_blk);

    dir_g_u8_t* blk_a = wrow_a + static_cast<size_t>(g0 >> 2) * SBB;
    uint64_t raw_hdr = 0;
    DirRawA<C> raw_a{};
    uint4 rb0{}, rb1{};
    float r_xs = 0.0f;

    auto fetch_ab = [&](int gi) {
        const size_t goff = static_cast<size_t>(gi) * 64;
        rb0 = *reinterpret_cast<const uint4*>(x1 + b_ro0 + goff);
        rb1 = *reinterpret_cast<const uint4*>(x1 + b_ro1 + goff);
        if (tid < 128) r_xs = xs_ok ? xs[xs_ro + gi] : 0.0f;

        const int g = gi & 3;
        if (g == 0) {
            if (gi != g0) blk_a = wrow_a + static_cast<size_t>(gi >> 2) * SBB;
            if (a_c == 0) raw_hdr = *reinterpret_cast<dir_g_u64_t*>(blk_a);
        }
        raw_a = dir_prefetch_raw<C>(blk_a, g, a_c, nullptr);
    };
    auto store_ab = [&](int buf, int gi) {
        *reinterpret_cast<uint4*>(smem.k.s_A[buf][a_r] + a_c * 16) = dir_decode_raw<C>(raw_a, nullptr);
        if (a_c == 0) smem.k.s_eff[buf][a_r] = dir_hdr_eff(raw_hdr, gi & 3, kHalfScale / 255.0f);
        *reinterpret_cast<uint4*>(smem.k.s_B[buf][b_r0] + b_c * 16) = rb0;
        *reinterpret_cast<uint4*>(smem.k.s_B[buf][b_r1] + b_c * 16) = rb1;
        if (tid < 128) smem.k.s_xs[buf][tid] = r_xs;
    };

    fetch_ab(g0);
    store_ab(0, g0);
    __syncthreads();

    float tot00[8] = {}, tot10[8] = {}, tot01[8] = {}, tot11[8] = {};
    const int ar0 = m_warp * 32 + l16, ar1 = ar0 + 16;
    const int bt0 = tk_w0 + l16, bt1 = bt0 + 16;
    const int er0 = m_warp * 32 + r0_base, er1 = er0 + 16;

    int buf = 0;
#pragma unroll 1
    for (int gi = g0; gi < g1; ++gi) {
        const int ngi = gi + 1;
        if (ngi < g1) fetch_ab(ngi);

        const uint4* a0 = reinterpret_cast<const uint4*>(smem.k.s_A[buf][ar0]);
        const uint4* a1 = reinterpret_cast<const uint4*>(smem.k.s_A[buf][ar1]);
        const uint4* b0 = reinterpret_cast<const uint4*>(smem.k.s_B[buf][bt0]);
        const uint4* b1 = reinterpret_cast<const uint4*>(smem.k.s_B[buf][bt1]);

        iacc_t c00 = {0, 0, 0, 0, 0, 0, 0, 0}, c10 = {0, 0, 0, 0, 0, 0, 0, 0};
        iacc_t c01 = {0, 0, 0, 0, 0, 0, 0, 0}, c11 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 1
        for (int j = 0; j < 4; ++j) {
            const uint4 va0 = a0[j], va1 = a1[j], vb0 = b0[j], vb1 = b1[j];
            iu8frag_t af0, af1, bf0, bf1;
            __builtin_memcpy(&af0, &va0, 16);
            __builtin_memcpy(&af1, &va1, 16);
            __builtin_memcpy(&bf0, &vb0, 16);
            __builtin_memcpy(&bf1, &vb1, 16);
            c00 = wmma_iu8(af0, bf0, c00);
            c10 = wmma_iu8(af1, bf0, c10);
            c01 = wmma_iu8(af0, bf1, c01);
            c11 = wmma_iu8(af1, bf1, c11);
        }
        const float isq0 = smem.k.s_xs[buf][bt0];
        const float isq1 = smem.k.s_xs[buf][bt1];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float e0 = smem.k.s_eff[buf][er0 + 2 * i];
            const float e1 = smem.k.s_eff[buf][er1 + 2 * i];
            tot00[i] = fmaf(e0 * isq0, static_cast<float>(c00[i]), tot00[i]);
            tot10[i] = fmaf(e1 * isq0, static_cast<float>(c10[i]), tot10[i]);
            tot01[i] = fmaf(e0 * isq1, static_cast<float>(c01[i]), tot01[i]);
            tot11[i] = fmaf(e1 * isq1, static_cast<float>(c11[i]), tot11[i]);
        }

        if (ngi < g1) {
            const int nxt = buf ^ 1;
            store_ab(nxt, ngi);
            __syncthreads();
            buf = nxt;
        }
    }

    // Per-warp LDS transpose epilogue -> 100% coalesced float4 writes!
    __syncthreads();
    if (row0_w < rows) {
        out += static_cast<size_t>(blockIdx.z) * zstride;
        const int tr = lane >> 3;   // 0..3 (4 tokens per pass)
        const int c4 = lane & 7;    // 0..7 (8 float4 = 32 contiguous rows)
        const bool vec4_ok = ((out_stride & 3) == 0) && (row0_w + c4 * 4 + 4 <= rows);
#pragma unroll
        for (int q = 0; q < 2; ++q) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                smem.s_out[warp][l16][2 * i + r0_base] = (q == 0 ? tot00[i] : tot01[i]);
                smem.s_out[warp][l16][16 + 2 * i + r0_base] = (q == 0 ? tot10[i] : tot11[i]);
            }
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#pragma unroll
            for (int pass = 0; pass < 4; ++pass) {
                const int lt = pass * 4 + tr;
                const int tk = tok0_blk + tk_w0 + q * 16 + lt;
                if (tk < N) {
                    const float4 v = *reinterpret_cast<const float4*>(&smem.s_out[warp][lt][c4 * 4]);
                    const int r = row0_w + c4 * 4;
                    if (vec4_ok) {
                        *reinterpret_cast<float4*>(out + static_cast<size_t>(tk) * out_stride + r) = v;
                    } else {
                        float* dst = out + static_cast<size_t>(tk) * out_stride + r;
                        if (r < rows) dst[0] = v.x;
                        if (r + 1 < rows) dst[1] = v.y;
                        if (r + 2 < rows) dst[2] = v.z;
                        if (r + 3 < rows) dst[3] = v.w;
                    }
                }
            }
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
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
void dir_wire_run(const uint8_t* W, int rows, int K, int N, const int8_t* x1, const int8_t* x2, const float* xs, float* out, int out_stride, size_t zstride, int nz, cudaStream_t s, bool allow_64x128 = true) {
    static const int swiz_kb = []() {
        const char* e = std::getenv("STRATA_Q4_DIR_SWIZZLE");
        if (!e || !e[0]) return 1024;   // ~1 MiB W panel inside gfx1103 2 MiB L2
        return std::atoi(e);
    }();
    static const int use_128 = []() {
        const char* e = std::getenv("STRATA_Q4_PF_I8_128");
        return (e && e[0] == '0') ? 0 : 1;
    }();
    if constexpr (NQ == 4 && NS == 1) {
        if (allow_64x128 && use_128 && N >= 65 && rows >= 256) {
            const int gx = (rows + 63) / 64;
            const int gy = (N + 127) / 128;
            int panel_x = 0;
            if (swiz_kb > 0 && gx > 1 && gy > 1) {
                const int rb_kb = std::max(1, static_cast<int>((static_cast<size_t>(64) * (K >> 8) * sb_bytes(C)) >> 10));
                panel_x = std::max(1, std::min(gx, swiz_kb / rb_kb));
            }
            const dim3 grid(static_cast<unsigned>(gx * gy), 1u, static_cast<unsigned>(nz));
            k_i8_dir_wire_lds64x128<C><<<grid, 256, 0, s>>>(W, rows, K, N, x1, xs, out, out_stride, zstride, gx, gy, panel_x);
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
void dir_wire_code(int code, int nq, const uint8_t* W, int rows, int K, int N, const int8_t* x1, const int8_t* x2, const float* xs, float* out, int out_stride, size_t zstride, int nz, cudaStream_t s, bool allow_64x128 = true) {
    auto go = [&](auto cc) {
        constexpr int C = decltype(cc)::value;
        if (nq == 4) dir_wire_run<C, 4, NS>(W, rows, K, N, x1, x2, xs, out, out_stride, zstride, nz, s, allow_64x128);
        else if (nq == 2) dir_wire_run<C, 2, NS>(W, rows, K, N, x1, x2, xs, out, out_stride, zstride, nz, s, false);
        else dir_wire_run<C, 1, NS>(W, rows, K, N, x1, x2, xs, out, out_stride, zstride, nz, s, false);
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

// ----------------------------------------------------------------------------------------------------------------------------------------------
// Wave 3 Routed MoE: Zero-split 4-bucket ({128, 64, 32, 16}) non-persistent XOR-swizzled LDS A+B INT8 WMMA + Fused Gate+Up SwiGLU -> BF16!
// - Eliminates 2.2x padding waste on sparse experts, doubles occupancy to 8-12 waves/SIMD (<=125 VGPRs, 0 spills, 2-4 blocks/CU),
//   eliminates 33.6 MB d_gu + 16.8 MB d_act + 33.6 MB half of d_ye + coalesces every output store via per-warp LDS transpose!

__device__ __forceinline__ float moe_v3_fast_silu(float x) { return x / (1.0f + __expf(-x)); }
__device__ __forceinline__ float moe_v3_bf16_to_f32(uint16_t b) { return __uint_as_float(static_cast<uint32_t>(b) << 16); }
__device__ __forceinline__ uint16_t moe_v3_f32_to_bf16_rn(float x) {
    uint32_t u = __float_as_uint(x);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

// 1) 64x128 (256 threads = 2 M-waves x 4 N-waves, each wave 32x32, 26.1-28.2 KB LDS, <=128 VGPRs = 8 waves/SIMD = 2 blocks/CU!)
template <int C, bool DN, bool FUSED_GU>
__global__ void __launch_bounds__(256)
#if defined(__GFX11__)
__attribute__((amdgpu_waves_per_eu(8, 8)))
#endif
k_moe_v3_64x128(const uint8_t* __restrict__ sec4, const ExpertDesc* __restrict__ desc, int layer_base,
                const uint8_t* const* __restrict__ slab_ptrs, const int* __restrict__ perm,
                const int* __restrict__ b_te, const int* __restrict__ b_toff, const int* __restrict__ b_ntiles, int slot,
                int top_k, int rows, int K, int I,
                const int8_t* __restrict__ x1, const float* __restrict__ xs,
                uint16_t* __restrict__ out_b, const uint32_t* __restrict__ e8p) {
#if defined(__GFX11__)
    const int tile = static_cast<int>(blockIdx.y);
    if (tile >= b_ntiles[slot]) return;
    const int rb = static_cast<int>(blockIdx.x);
    const int ec = b_te[tile];
    const int e = ec & 0xFFFF, nt = ec >> 16;
    const int first = b_toff[tile];
    const ExpertDesc d = desc[layer_base + e];
    const uint8_t* slab = slab_ptrs ? slab_ptrs[layer_base + e] : (sec4 + d.off);
    if (!slab) return;

    constexpr int SBB = sb_bytes(C);
    constexpr float kHS = code_signed(C) ? 1.0f : 0.5f;

    __shared__ __align__(16) uint32_t s_tab[(C == 1 || C == 7) ? 512 : 1];
    __shared__ __align__(16) union {
        struct {
            uint4 s_A[2][64][4];
            uint4 s_B[2][128][4];
            float s_eff[2][64];
            float s_xs[2][128];
        } k;
        float s_out[8][16][36];
    } smem;

    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    if constexpr (C == 7) {
        if (tid < 128) reinterpret_cast<uint4*>(s_tab)[tid] = reinterpret_cast<const uint4*>(e8p)[tid];
    } else if constexpr (C == 1) {
        if (tid < 128) reinterpret_cast<uint4*>(s_tab)[tid] = reinterpret_cast<const uint4*>(g_trit_tab)[tid];
    }
    int* s_trow = reinterpret_cast<int*>(smem.k.s_A[1]);
    if (tid < 128) {
        const int p = perm[first + min(tid, nt - 1)];
        s_trow[tid] = DN ? p : (p / top_k);
    }
    __syncthreads();

    const int m_warp = warp >> 2, n_warp = warp & 3;
    const int l16 = lane & 15, r0_base = lane >> 4;
    const int nsb = K >> 8, ngr = K >> 6;
    const int a_r = tid >> 2, a_c = tid & 3;
    const int b_r0 = tid >> 2, b_r1 = b_r0 + 64, b_c = tid & 3;

    dir_g_u8_t* wbase = dir_to_global(slab) + (DN ? d.dn_off : 2 * I);
    const int grow = FUSED_GU
        ? ((a_r < 32) ? (rb * 32 + a_r) : (I + rb * 32 + (a_r - 32)))
        : min(rb * 64 + a_r, rows - 1);
    dir_g_u8_t* wrow_a = wbase + static_cast<size_t>(grow) * nsb * SBB;
    const size_t b_ro0 = static_cast<size_t>(s_trow[b_r0]) * K + static_cast<size_t>(b_c) * 16;
    const size_t b_ro1 = static_cast<size_t>(s_trow[b_r1]) * K + static_cast<size_t>(b_c) * 16;
    const size_t xs_ro = static_cast<size_t>(s_trow[tid & 127]) * ngr;
    const bool xs_ok = (tid < nt);

    dir_g_u8_t* blk_a = wrow_a;
    uint64_t raw_hdr = 0;
    DirRawA<C> raw_a{};
    uint4 rb0{}, rb1{};
    float r_xs = 0.0f;

    auto fetch_ab = [&](int gi) {
        const size_t goff = static_cast<size_t>(gi) * 64;
        rb0 = *reinterpret_cast<const uint4*>(x1 + b_ro0 + goff);
        rb1 = *reinterpret_cast<const uint4*>(x1 + b_ro1 + goff);
        if (tid < 128) r_xs = xs_ok ? xs[xs_ro + gi] : 0.0f;
        const int g = gi & 3;
        if (g == 0) {
            if (gi != 0) blk_a = wrow_a + static_cast<size_t>(gi >> 2) * SBB;
            if (a_c == 0) raw_hdr = *reinterpret_cast<dir_g_u64_t*>(blk_a);
        }
        raw_a = dir_prefetch_raw<C>(blk_a, g, a_c, s_tab);
    };
    auto store_ab = [&](int buf, int gi) {
        smem.k.s_A[buf][a_r][a_c ^ ((a_r >> 1) & 3)] = dir_decode_raw<C>(raw_a, s_tab);
        smem.k.s_B[buf][b_r0][b_c ^ ((b_r0 >> 1) & 3)] = rb0;
        smem.k.s_B[buf][b_r1][b_c ^ ((b_r1 >> 1) & 3)] = rb1;
        if (a_c == 0) smem.k.s_eff[buf][a_r] = dir_hdr_eff(raw_hdr, gi & 3, kHS / 255.0f);
        if (tid < 128) smem.k.s_xs[buf][tid] = r_xs;
    };

    fetch_ab(0); store_ab(0, 0); __syncthreads();
    float tot00[8] = {}, tot10[8] = {}, tot01[8] = {}, tot11[8] = {};
    const int ar0 = m_warp * 32 + l16, ar1 = ar0 + 16;
    const int bt0 = n_warp * 32 + l16, bt1 = bt0 + 16;
    const int er0 = m_warp * 32 + r0_base, er1 = er0 + 16;
    int buf = 0;
#pragma unroll 1
    for (int gi = 0; gi < ngr; ++gi) {
        const int ngi = gi + 1;
        if (ngi < ngr) fetch_ab(ngi);
        iacc_t c00 = {0, 0, 0, 0, 0, 0, 0, 0}, c10 = {0, 0, 0, 0, 0, 0, 0, 0};
        iacc_t c01 = {0, 0, 0, 0, 0, 0, 0, 0}, c11 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 1
        for (int j = 0; j < 4; ++j) {
            const uint4 va0 = smem.k.s_A[buf][ar0][j ^ ((ar0 >> 1) & 3)];
            const uint4 va1 = smem.k.s_A[buf][ar1][j ^ ((ar1 >> 1) & 3)];
            const uint4 vb0 = smem.k.s_B[buf][bt0][j ^ ((bt0 >> 1) & 3)];
            const uint4 vb1 = smem.k.s_B[buf][bt1][j ^ ((bt1 >> 1) & 3)];
            iu8frag_t af0, af1, bf0, bf1;
            __builtin_memcpy(&af0, &va0, 16); __builtin_memcpy(&af1, &va1, 16);
            __builtin_memcpy(&bf0, &vb0, 16); __builtin_memcpy(&bf1, &vb1, 16);
            c00 = wmma_iu8(af0, bf0, c00); c10 = wmma_iu8(af1, bf0, c10);
            c01 = wmma_iu8(af0, bf1, c01); c11 = wmma_iu8(af1, bf1, c11);
        }
        const float isq0 = smem.k.s_xs[buf][bt0], isq1 = smem.k.s_xs[buf][bt1];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float e0 = smem.k.s_eff[buf][er0 + 2 * i];
            const float e1 = smem.k.s_eff[buf][er1 + 2 * i];
            tot00[i] = fmaf(e0 * isq0, static_cast<float>(c00[i]), tot00[i]);
            tot10[i] = fmaf(e1 * isq0, static_cast<float>(c10[i]), tot10[i]);
            tot01[i] = fmaf(e0 * isq1, static_cast<float>(c01[i]), tot01[i]);
            tot11[i] = fmaf(e1 * isq1, static_cast<float>(c11[i]), tot11[i]);
        }
        if (ngi < ngr) { const int nxt = buf ^ 1; store_ab(nxt, ngi); __syncthreads(); buf = nxt; }
    }
    __syncthreads();
    const int tr = lane >> 3, c4 = lane & 7;
    if constexpr (FUSED_GU) {
        const __half* sxd = reinterpret_cast<const __half*>(slab) + rb * 32;
        const float inv0 = 1.0f / __half2float(sxd[c4 * 4 + 0]);
        const float inv1 = 1.0f / __half2float(sxd[c4 * 4 + 1]);
        const float inv2 = 1.0f / __half2float(sxd[c4 * 4 + 2]);
        const float inv3 = 1.0f / __half2float(sxd[c4 * 4 + 3]);
        for (int q = 0; q < 2; ++q) {
            for (int i = 0; i < 8; ++i) {
                smem.s_out[warp][l16][2 * i + r0_base] = (q == 0 ? tot00[i] : tot01[i]);
                smem.s_out[warp][l16][16 + 2 * i + r0_base] = (q == 0 ? tot10[i] : tot11[i]);
            }
            __syncthreads();
            for (int pass = m_warp * 2; pass < m_warp * 2 + 2; ++pass) {
                const int lt = pass * 4 + tr;
                const int tloc = n_warp * 32 + q * 16 + lt;
                if (tloc < nt) {
                    const int op = perm[first + tloc];
                    const float4 gv = *reinterpret_cast<const float4*>(&smem.s_out[n_warp][lt][c4 * 4]);
                    const float4 uv = *reinterpret_cast<const float4*>(&smem.s_out[4 + n_warp][lt][c4 * 4]);
                    uint2 o2;
                    o2.x = static_cast<uint32_t>(moe_v3_f32_to_bf16_rn(moe_v3_fast_silu(gv.x) * uv.x * inv0)) |
                           (static_cast<uint32_t>(moe_v3_f32_to_bf16_rn(moe_v3_fast_silu(gv.y) * uv.y * inv1)) << 16);
                    o2.y = static_cast<uint32_t>(moe_v3_f32_to_bf16_rn(moe_v3_fast_silu(gv.z) * uv.z * inv2)) |
                           (static_cast<uint32_t>(moe_v3_f32_to_bf16_rn(moe_v3_fast_silu(gv.w) * uv.w * inv3)) << 16);
                    *reinterpret_cast<uint2*>(out_b + static_cast<size_t>(op) * I + rb * 32 + c4 * 4) = o2;
                }
            }
            if (q == 0) __syncthreads();
        }
    } else {
        const int row0_w = rb * 64 + m_warp * 32;
        if (row0_w < rows) {
            for (int q = 0; q < 2; ++q) {
                for (int i = 0; i < 8; ++i) {
                    smem.s_out[warp][l16][2 * i + r0_base] = (q == 0 ? tot00[i] : tot01[i]);
                    smem.s_out[warp][l16][16 + 2 * i + r0_base] = (q == 0 ? tot10[i] : tot11[i]);
                }
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                for (int pass = 0; pass < 4; ++pass) {
                    const int lt = pass * 4 + tr;
                    const int tloc = n_warp * 32 + q * 16 + lt;
                    if (tloc < nt) {
                        const int op = perm[first + tloc];
                        const float4 v = *reinterpret_cast<const float4*>(&smem.s_out[warp][lt][c4 * 4]);
                        uint2 o2;
                        o2.x = static_cast<uint32_t>(moe_v3_f32_to_bf16_rn(v.x)) | (static_cast<uint32_t>(moe_v3_f32_to_bf16_rn(v.y)) << 16);
                        o2.y = static_cast<uint32_t>(moe_v3_f32_to_bf16_rn(v.z)) | (static_cast<uint32_t>(moe_v3_f32_to_bf16_rn(v.w)) << 16);
                        *reinterpret_cast<uint2*>(out_b + static_cast<size_t>(op) * rows + row0_w + c4 * 4) = o2;
                    }
                }
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            }
        }
    }
#endif
}

// 2) 64x64 (256 threads = 4 M-waves x 2 N-waves, ~79 VGPRs, 17.6-19.7 KB LDS = 12 waves/SIMD = 2 blocks/CU!)
template <int C, bool DN, bool FUSED_GU>
__global__ void __launch_bounds__(256)
k_moe_v3_64x64(const uint8_t* __restrict__ sec4, const ExpertDesc* __restrict__ desc, int layer_base,
               const uint8_t* const* __restrict__ slab_ptrs, const int* __restrict__ perm,
               const int* __restrict__ b_te, const int* __restrict__ b_toff, const int* __restrict__ b_ntiles, int slot,
               int top_k, int rows, int K, int I,
               const int8_t* __restrict__ x1, const float* __restrict__ xs,
               uint16_t* __restrict__ out_b, const uint32_t* __restrict__ e8p) {
#if defined(__GFX11__)
    const int tile = static_cast<int>(blockIdx.y);
    if (tile >= b_ntiles[slot]) return;
    const int rb = static_cast<int>(blockIdx.x);
    const int ec = b_te[tile];
    const int e = ec & 0xFFFF, nt = ec >> 16;
    const int first = b_toff[tile];
    const ExpertDesc d = desc[layer_base + e];
    const uint8_t* slab = slab_ptrs ? slab_ptrs[layer_base + e] : (sec4 + d.off);
    if (!slab) return;

    constexpr int SBB = sb_bytes(C);
    constexpr float kHS = code_signed(C) ? 1.0f : 0.5f;

    __shared__ __align__(16) uint32_t s_tab[(C == 1 || C == 7) ? 512 : 1];
    __shared__ __align__(16) union {
        struct {
            uint4 s_A[2][64][4];
            uint4 s_B[2][64][4];
            float s_eff[2][64];
            float s_xs[2][64];
        } k;
        float s_out[8][16][20];
    } smem;

    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    if constexpr (C == 7) {
        if (tid < 128) reinterpret_cast<uint4*>(s_tab)[tid] = reinterpret_cast<const uint4*>(e8p)[tid];
    } else if constexpr (C == 1) {
        if (tid < 128) reinterpret_cast<uint4*>(s_tab)[tid] = reinterpret_cast<const uint4*>(g_trit_tab)[tid];
    }
    int* s_trow = reinterpret_cast<int*>(smem.k.s_A[1]);
    if (tid < 64) {
        const int p = perm[first + min(tid, nt - 1)];
        s_trow[tid] = DN ? p : (p / top_k);
    }
    __syncthreads();

    const int m_warp = warp >> 1, n_warp = warp & 1;
    const int l16 = lane & 15, r0_base = lane >> 4;
    const int nsb = K >> 8, ngr = K >> 6;
    const int a_r = tid >> 2, a_c = tid & 3;
    dir_g_u8_t* wbase = dir_to_global(slab) + (DN ? d.dn_off : 2 * I);
    const int grow = FUSED_GU
        ? ((a_r < 32) ? (rb * 32 + a_r) : (I + rb * 32 + (a_r - 32)))
        : min(rb * 64 + a_r, rows - 1);
    dir_g_u8_t* wrow_a = wbase + static_cast<size_t>(grow) * nsb * SBB;
    const size_t b_ro = static_cast<size_t>(s_trow[a_r]) * K + static_cast<size_t>(a_c) * 16;
    const size_t xs_ro = static_cast<size_t>(s_trow[tid & 63]) * ngr;
    const bool xs_ok = (tid < nt);

    dir_g_u8_t* blk_a = wrow_a;
    uint64_t raw_hdr = 0;
    DirRawA<C> raw_a{};
    uint4 rbv{};
    float r_xs = 0.0f;

    auto fetch_ab = [&](int gi) {
        const size_t goff = static_cast<size_t>(gi) * 64;
        rbv = *reinterpret_cast<const uint4*>(x1 + b_ro + goff);
        if (tid < 64) r_xs = xs_ok ? xs[xs_ro + gi] : 0.0f;
        const int g = gi & 3;
        if (g == 0) {
            if (gi != 0) blk_a = wrow_a + static_cast<size_t>(gi >> 2) * SBB;
            if (a_c == 0) raw_hdr = *reinterpret_cast<dir_g_u64_t*>(blk_a);
        }
        raw_a = dir_prefetch_raw<C>(blk_a, g, a_c, s_tab);
    };
    auto store_ab = [&](int buf, int gi) {
        smem.k.s_A[buf][a_r][a_c ^ ((a_r >> 1) & 3)] = dir_decode_raw<C>(raw_a, s_tab);
        if (a_c == 0) smem.k.s_eff[buf][a_r] = dir_hdr_eff(raw_hdr, gi & 3, kHS / 255.0f);
        smem.k.s_B[buf][a_r][a_c ^ ((a_r >> 1) & 3)] = rbv;
        if (tid < 64) smem.k.s_xs[buf][tid] = r_xs;
    };

    fetch_ab(0); store_ab(0, 0); __syncthreads();
    float tot0[8] = {}, tot1[8] = {};
    const int ar = m_warp * 16 + l16, er = m_warp * 16 + r0_base;
    const int bt0 = n_warp * 32 + l16, bt1 = bt0 + 16;
    int buf = 0;
#pragma unroll 1
    for (int gi = 0; gi < ngr; ++gi) {
        const int ngi = gi + 1;
        if (ngi < ngr) fetch_ab(ngi);
        iacc_t c0 = {0, 0, 0, 0, 0, 0, 0, 0}, c1 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 1
        for (int j = 0; j < 4; ++j) {
            const uint4 va = smem.k.s_A[buf][ar][j ^ ((ar >> 1) & 3)];
            const uint4 vb0 = smem.k.s_B[buf][bt0][j ^ ((bt0 >> 1) & 3)];
            const uint4 vb1 = smem.k.s_B[buf][bt1][j ^ ((bt1 >> 1) & 3)];
            iu8frag_t af, bf0, bf1;
            __builtin_memcpy(&af, &va, 16);
            __builtin_memcpy(&bf0, &vb0, 16); __builtin_memcpy(&bf1, &vb1, 16);
            c0 = wmma_iu8(af, bf0, c0); c1 = wmma_iu8(af, bf1, c1);
        }
        const float isq0 = smem.k.s_xs[buf][bt0], isq1 = smem.k.s_xs[buf][bt1];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float e0 = smem.k.s_eff[buf][er + 2 * i];
            tot0[i] = fmaf(e0 * isq0, static_cast<float>(c0[i]), tot0[i]);
            tot1[i] = fmaf(e0 * isq1, static_cast<float>(c1[i]), tot1[i]);
        }
        if (ngi < ngr) { const int nxt = buf ^ 1; store_ab(nxt, ngi); __syncthreads(); buf = nxt; }
    }
    __syncthreads();
    const int tr = lane >> 2, c4 = lane & 3;
    if constexpr (FUSED_GU) {
        const int gh = m_warp & 1, is_up = m_warp >> 1;
        const __half* sxd = reinterpret_cast<const __half*>(slab) + rb * 32 + gh * 16;
        const float inv0 = 1.0f / __half2float(sxd[c4 * 4 + 0]);
        const float inv1 = 1.0f / __half2float(sxd[c4 * 4 + 1]);
        const float inv2 = 1.0f / __half2float(sxd[c4 * 4 + 2]);
        const float inv3 = 1.0f / __half2float(sxd[c4 * 4 + 3]);
        for (int q = 0; q < 2; ++q) {
            for (int i = 0; i < 8; ++i) smem.s_out[warp][l16][2 * i + r0_base] = (q == 0 ? tot0[i] : tot1[i]);
            __syncthreads();
            const int lt = is_up * 8 + tr, tloc = n_warp * 32 + q * 16 + lt;
            if (tloc < nt) {
                const int op = perm[first + tloc];
                const float4 gv = *reinterpret_cast<const float4*>(&smem.s_out[gh * 2 + n_warp][lt][c4 * 4]);
                const float4 uv = *reinterpret_cast<const float4*>(&smem.s_out[(2 + gh) * 2 + n_warp][lt][c4 * 4]);
                uint2 o2;
                o2.x = static_cast<uint32_t>(moe_v3_f32_to_bf16_rn(moe_v3_fast_silu(gv.x) * uv.x * inv0)) |
                       (static_cast<uint32_t>(moe_v3_f32_to_bf16_rn(moe_v3_fast_silu(gv.y) * uv.y * inv1)) << 16);
                o2.y = static_cast<uint32_t>(moe_v3_f32_to_bf16_rn(moe_v3_fast_silu(gv.z) * uv.z * inv2)) |
                       (static_cast<uint32_t>(moe_v3_f32_to_bf16_rn(moe_v3_fast_silu(gv.w) * uv.w * inv3)) << 16);
                *reinterpret_cast<uint2*>(out_b + static_cast<size_t>(op) * I + rb * 32 + gh * 16 + c4 * 4) = o2;
            }
            if (q == 0) __syncthreads();
        }
    } else {
        const int row0_w = rb * 64 + m_warp * 16;
        if (row0_w < rows) {
            for (int q = 0; q < 2; ++q) {
                for (int i = 0; i < 8; ++i) smem.s_out[warp][l16][2 * i + r0_base] = (q == 0 ? tot0[i] : tot1[i]);
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                for (int pass = 0; pass < 2; ++pass) {
                    const int lt = pass * 8 + tr, tloc = n_warp * 32 + q * 16 + lt;
                    if (tloc < nt) {
                        const int op = perm[first + tloc];
                        const float4 v = *reinterpret_cast<const float4*>(&smem.s_out[warp][lt][c4 * 4]);
                        uint2 o2;
                        o2.x = static_cast<uint32_t>(moe_v3_f32_to_bf16_rn(v.x)) | (static_cast<uint32_t>(moe_v3_f32_to_bf16_rn(v.y)) << 16);
                        o2.y = static_cast<uint32_t>(moe_v3_f32_to_bf16_rn(v.z)) | (static_cast<uint32_t>(moe_v3_f32_to_bf16_rn(v.w)) << 16);
                        *reinterpret_cast<uint2*>(out_b + static_cast<size_t>(op) * rows + row0_w + c4 * 4) = o2;
                    }
                }
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            }
        }
    }
#endif
}

// 3) 64x32 (NQ=2) & 64x16 (NQ=1): 128 threads = 4 M-waves x 1 N-wave, 75-94 VGPRs, 10.9-15.2 KB LDS = 4 blocks/CU (16 waves/CU)!
template <int C, bool DN, bool FUSED_GU, int NQ>
__global__ void __launch_bounds__(128)
k_moe_v3_64xsmall(const uint8_t* __restrict__ sec4, const ExpertDesc* __restrict__ desc, int layer_base,
                  const uint8_t* const* __restrict__ slab_ptrs, const int* __restrict__ perm,
                  const int* __restrict__ b_te, const int* __restrict__ b_toff, const int* __restrict__ b_ntiles, int slot,
                  int top_k, int rows, int K, int I,
                  const int8_t* __restrict__ x1, const float* __restrict__ xs,
                  uint16_t* __restrict__ out_b, const uint32_t* __restrict__ e8p) {
#if defined(__GFX11__)
    constexpr int TN = NQ * 16;
    const int tile = static_cast<int>(blockIdx.y);
    if (tile >= b_ntiles[slot]) return;
    const int rb = static_cast<int>(blockIdx.x);
    const int ec = b_te[tile];
    const int e = ec & 0xFFFF, nt = ec >> 16;
    const int first = b_toff[tile];
    const ExpertDesc d = desc[layer_base + e];
    const uint8_t* slab = slab_ptrs ? slab_ptrs[layer_base + e] : (sec4 + d.off);
    if (!slab) return;

    constexpr int SBB = sb_bytes(C);
    constexpr float kHS = code_signed(C) ? 1.0f : 0.5f;

    __shared__ __align__(16) uint32_t s_tab[(C == 1 || C == 7) ? 512 : 1];
    __shared__ __align__(16) union {
        struct {
            uint4 s_A[2][64][4];
            uint4 s_B[2][TN][4];
            float s_eff[2][64];
            float s_xs[2][TN];
        } k;
        float s_out[4][16][20];
    } smem;

    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    if constexpr (C == 7) {
        reinterpret_cast<uint4*>(s_tab)[tid] = reinterpret_cast<const uint4*>(e8p)[tid];
    } else if constexpr (C == 1) {
        reinterpret_cast<uint4*>(s_tab)[tid] = reinterpret_cast<const uint4*>(g_trit_tab)[tid];
    }
    int* s_trow = reinterpret_cast<int*>(smem.k.s_A[1]);
    if (tid < TN) {
        const int p = perm[first + min(tid, nt - 1)];
        s_trow[tid] = DN ? p : (p / top_k);
    }
    __syncthreads();

    const int l16 = lane & 15, r0_base = lane >> 4;
    const int nsb = K >> 8, ngr = K >> 6;
    const int a_r0 = tid >> 2, a_r1 = a_r0 + 32, a_c = tid & 3;
    dir_g_u8_t* wbase = dir_to_global(slab) + (DN ? d.dn_off : 2 * I);
    const int grow0 = FUSED_GU ? (rb * 32 + a_r0) : min(rb * 64 + a_r0, rows - 1);
    const int grow1 = FUSED_GU ? (I + rb * 32 + a_r0) : min(rb * 64 + a_r1, rows - 1);
    dir_g_u8_t* wrow0 = wbase + static_cast<size_t>(grow0) * nsb * SBB;
    dir_g_u8_t* wrow1 = wbase + static_cast<size_t>(grow1) * nsb * SBB;
    const bool b_ok = (a_r0 < TN);
    const size_t b_ro = static_cast<size_t>(s_trow[min(a_r0, TN - 1)]) * K + static_cast<size_t>(a_c) * 16;
    const size_t xs_ro = static_cast<size_t>(s_trow[tid & (TN - 1)]) * ngr;
    const bool xs_ok = (tid < nt);

    dir_g_u8_t *blk0 = wrow0, *blk1 = wrow1;
    uint64_t raw_hdr0 = 0, raw_hdr1 = 0;
    DirRawA<C> raw0{}, raw1{};
    uint4 rbv{};
    float r_xs = 0.0f;

    auto fetch_ab = [&](int gi) {
        const size_t goff = static_cast<size_t>(gi) * 64;
        if (b_ok) rbv = *reinterpret_cast<const uint4*>(x1 + b_ro + goff);
        if (tid < TN) r_xs = xs_ok ? xs[xs_ro + gi] : 0.0f;
        const int g = gi & 3;
        if (g == 0) {
            if (gi != 0) {
                const size_t sbo = static_cast<size_t>(gi >> 2) * SBB;
                blk0 = wrow0 + sbo; blk1 = wrow1 + sbo;
            }
            if (a_c == 0) {
                raw_hdr0 = *reinterpret_cast<dir_g_u64_t*>(blk0);
                raw_hdr1 = *reinterpret_cast<dir_g_u64_t*>(blk1);
            }
        }
        raw0 = dir_prefetch_raw<C>(blk0, g, a_c, s_tab);
        raw1 = dir_prefetch_raw<C>(blk1, g, a_c, s_tab);
    };
    auto store_ab = [&](int buf, int gi) {
        smem.k.s_A[buf][a_r0][a_c ^ ((a_r0 >> 1) & 3)] = dir_decode_raw<C>(raw0, s_tab);
        smem.k.s_A[buf][a_r1][a_c ^ ((a_r1 >> 1) & 3)] = dir_decode_raw<C>(raw1, s_tab);
        if (b_ok) smem.k.s_B[buf][a_r0][a_c ^ ((a_r0 >> 1) & 3)] = rbv;
        if (a_c == 0) {
            smem.k.s_eff[buf][a_r0] = dir_hdr_eff(raw_hdr0, gi & 3, kHS / 255.0f);
            smem.k.s_eff[buf][a_r1] = dir_hdr_eff(raw_hdr1, gi & 3, kHS / 255.0f);
        }
        if (tid < TN) smem.k.s_xs[buf][tid] = r_xs;
    };

    fetch_ab(0); store_ab(0, 0); __syncthreads();
    float tot0[8] = {}, tot1[8] = {};
    const int ar = warp * 16 + l16, er = warp * 16 + r0_base;
    int buf = 0;
#pragma unroll 1
    for (int gi = 0; gi < ngr; ++gi) {
        const int ngi = gi + 1;
        if (ngi < ngr) fetch_ab(ngi);
        iacc_t c0 = {0, 0, 0, 0, 0, 0, 0, 0}, c1 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 1
        for (int j = 0; j < 4; ++j) {
            const uint4 va = smem.k.s_A[buf][ar][j ^ ((ar >> 1) & 3)];
            const uint4 vb0 = smem.k.s_B[buf][l16][j ^ ((l16 >> 1) & 3)];
            iu8frag_t af, bf0;
            __builtin_memcpy(&af, &va, 16); __builtin_memcpy(&bf0, &vb0, 16);
            c0 = wmma_iu8(af, bf0, c0);
            if constexpr (NQ == 2) {
                const uint4 vb1 = smem.k.s_B[buf][16 + l16][j ^ (((16 + l16) >> 1) & 3)];
                iu8frag_t bf1;
                __builtin_memcpy(&bf1, &vb1, 16);
                c1 = wmma_iu8(af, bf1, c1);
            }
        }
        const float isq0 = smem.k.s_xs[buf][l16];
        const float isq1 = (NQ == 2) ? smem.k.s_xs[buf][16 + l16] : 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float e0 = smem.k.s_eff[buf][er + 2 * i];
            tot0[i] = fmaf(e0 * isq0, static_cast<float>(c0[i]), tot0[i]);
            if constexpr (NQ == 2) tot1[i] = fmaf(e0 * isq1, static_cast<float>(c1[i]), tot1[i]);
        }
        if (ngi < ngr) { const int nxt = buf ^ 1; store_ab(nxt, ngi); __syncthreads(); buf = nxt; }
    }
    __syncthreads();
    const int tr = lane >> 2, c4 = lane & 3;
    if constexpr (FUSED_GU) {
        const int gh = warp & 1, is_up = warp >> 1;
        const __half* sxd = reinterpret_cast<const __half*>(slab) + rb * 32 + gh * 16;
        const float inv0 = 1.0f / __half2float(sxd[c4 * 4 + 0]);
        const float inv1 = 1.0f / __half2float(sxd[c4 * 4 + 1]);
        const float inv2 = 1.0f / __half2float(sxd[c4 * 4 + 2]);
        const float inv3 = 1.0f / __half2float(sxd[c4 * 4 + 3]);
        for (int q = 0; q < NQ; ++q) {
            for (int i = 0; i < 8; ++i) smem.s_out[warp][l16][2 * i + r0_base] = (q == 0 ? tot0[i] : tot1[i]);
            __syncthreads();
            const int lt = is_up * 8 + tr, tloc = q * 16 + lt;
            if (tloc < nt) {
                const int op = perm[first + tloc];
                const float4 gv = *reinterpret_cast<const float4*>(&smem.s_out[gh][lt][c4 * 4]);
                const float4 uv = *reinterpret_cast<const float4*>(&smem.s_out[2 + gh][lt][c4 * 4]);
                uint2 o2;
                o2.x = static_cast<uint32_t>(moe_v3_f32_to_bf16_rn(moe_v3_fast_silu(gv.x) * uv.x * inv0)) |
                       (static_cast<uint32_t>(moe_v3_f32_to_bf16_rn(moe_v3_fast_silu(gv.y) * uv.y * inv1)) << 16);
                o2.y = static_cast<uint32_t>(moe_v3_f32_to_bf16_rn(moe_v3_fast_silu(gv.z) * uv.z * inv2)) |
                       (static_cast<uint32_t>(moe_v3_f32_to_bf16_rn(moe_v3_fast_silu(gv.w) * uv.w * inv3)) << 16);
                *reinterpret_cast<uint2*>(out_b + static_cast<size_t>(op) * I + rb * 32 + gh * 16 + c4 * 4) = o2;
            }
            if (q == 0 && NQ == 2) __syncthreads();
        }
    } else {
        const int row0_w = rb * 64 + warp * 16;
        if (row0_w < rows) {
            for (int q = 0; q < NQ; ++q) {
                for (int i = 0; i < 8; ++i) smem.s_out[warp][l16][2 * i + r0_base] = (q == 0 ? tot0[i] : tot1[i]);
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                for (int pass = 0; pass < 2; ++pass) {
                    const int lt = pass * 8 + tr, tloc = q * 16 + lt;
                    if (tloc < nt) {
                        const int op = perm[first + tloc];
                        const float4 v = *reinterpret_cast<const float4*>(&smem.s_out[warp][lt][c4 * 4]);
                        uint2 o2;
                        o2.x = static_cast<uint32_t>(moe_v3_f32_to_bf16_rn(v.x)) | (static_cast<uint32_t>(moe_v3_f32_to_bf16_rn(v.y)) << 16);
                        o2.y = static_cast<uint32_t>(moe_v3_f32_to_bf16_rn(v.z)) | (static_cast<uint32_t>(moe_v3_f32_to_bf16_rn(v.w)) << 16);
                        *reinterpret_cast<uint2*>(out_b + static_cast<size_t>(op) * rows + row0_w + c4 * 4) = o2;
                    }
                }
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            }
        }
    }
#endif
}

// 3b) Persistent 64x16 (NQ=1) routed MoE INT8 WMMA for verify windows (cnt in 5..16):
//     Eliminates empty CTAs and loads s_tab ONCE per persistent CTA instead of once per (rb, tile) block!
template <int C, bool DN, bool FUSED_GU>
__global__ void __launch_bounds__(128)
k_moe_v3_64xsmall_p(const uint8_t* __restrict__ sec4, const ExpertDesc* __restrict__ desc, int layer_base,
                    const uint8_t* const* __restrict__ slab_ptrs, const int* __restrict__ perm,
                    const int* __restrict__ b_te, const int* __restrict__ b_toff, const int* __restrict__ b_ntiles, int slot,
                    int gx, int top_k, int rows, int K, int I,
                    const int8_t* __restrict__ x1, const float* __restrict__ xs,
                    uint16_t* __restrict__ out_b, const uint32_t* __restrict__ e8p) {
#if defined(__GFX11__)
    const int ntiles = b_ntiles[slot];
    const int total_work = ntiles * gx;
    if (static_cast<int>(blockIdx.x) >= total_work) return;

    constexpr int TN = 16;
    constexpr int SBB = sb_bytes(C);
    constexpr float kHS = code_signed(C) ? 1.0f : 0.5f;

    __shared__ __align__(16) uint32_t s_tab[(C == 1 || C == 7) ? 512 : 1];
    __shared__ __align__(16) union {
        struct {
            uint4 s_A[2][64][4];
            uint4 s_B[2][TN][4];
            float s_eff[2][64];
            float s_xs[2][TN];
        } k;
        float s_out[4][16][20];
    } smem;

    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    if constexpr (C == 7) {
        reinterpret_cast<uint4*>(s_tab)[tid] = reinterpret_cast<const uint4*>(e8p)[tid];
        __syncthreads();
    } else if constexpr (C == 1) {
        reinterpret_cast<uint4*>(s_tab)[tid] = reinterpret_cast<const uint4*>(g_trit_tab)[tid];
        __syncthreads();
    }

    const int l16 = lane & 15, r0_base = lane >> 4;
    const int nsb = K >> 8, ngr = K >> 6;
    const int a_r0 = tid >> 2, a_r1 = a_r0 + 32, a_c = tid & 3;
    const bool b_ok = (a_r0 < TN);
    const int ar = warp * 16 + l16, er = warp * 16 + r0_base;
    const int tr = lane >> 2, c4 = lane & 3;

    for (int work = static_cast<int>(blockIdx.x); work < total_work; work += static_cast<int>(gridDim.x)) {
        const int tile = work / gx;
        const int rb = work - tile * gx;
        const int ec = b_te[tile];
        const int e = ec & 0xFFFF, nt = ec >> 16;
        const int first = b_toff[tile];
        const ExpertDesc d = desc[layer_base + e];
        const uint8_t* slab = slab_ptrs ? slab_ptrs[layer_base + e] : (sec4 + d.off);
        if (!slab) continue;

        int* s_trow = reinterpret_cast<int*>(smem.k.s_A[1]);
        if (tid < TN) {
            const int p = perm[first + min(tid, nt - 1)];
            s_trow[tid] = DN ? p : (p / top_k);
        }
        __syncthreads();

        dir_g_u8_t* wbase = dir_to_global(slab) + (DN ? d.dn_off : 2 * I);
        const int grow0 = FUSED_GU ? (rb * 32 + a_r0) : min(rb * 64 + a_r0, rows - 1);
        const int grow1 = FUSED_GU ? (I + rb * 32 + a_r0) : min(rb * 64 + a_r1, rows - 1);
        dir_g_u8_t* wrow0 = wbase + static_cast<size_t>(grow0) * nsb * SBB;
        dir_g_u8_t* wrow1 = wbase + static_cast<size_t>(grow1) * nsb * SBB;
        const size_t b_ro = static_cast<size_t>(s_trow[min(a_r0, TN - 1)]) * K + static_cast<size_t>(a_c) * 16;
        const size_t xs_ro = static_cast<size_t>(s_trow[tid & (TN - 1)]) * ngr;
        const bool xs_ok = (tid < nt);

        dir_g_u8_t *blk0 = wrow0, *blk1 = wrow1;
        uint64_t raw_hdr0 = 0, raw_hdr1 = 0;
        DirRawA<C> raw0{}, raw1{};
        uint4 rbv{};
        float r_xs = 0.0f;

        auto fetch_ab = [&](int gi) {
            const size_t goff = static_cast<size_t>(gi) * 64;
            if (b_ok) rbv = *reinterpret_cast<const uint4*>(x1 + b_ro + goff);
            if (tid < TN) r_xs = xs_ok ? xs[xs_ro + gi] : 0.0f;
            const int g = gi & 3;
            if (g == 0) {
                if (gi != 0) {
                    const size_t sbo = static_cast<size_t>(gi >> 2) * SBB;
                    blk0 = wrow0 + sbo; blk1 = wrow1 + sbo;
                }
                if (a_c == 0) {
                    raw_hdr0 = *reinterpret_cast<dir_g_u64_t*>(blk0);
                    raw_hdr1 = *reinterpret_cast<dir_g_u64_t*>(blk1);
                }
            }
            raw0 = dir_prefetch_raw<C>(blk0, g, a_c, s_tab);
            raw1 = dir_prefetch_raw<C>(blk1, g, a_c, s_tab);
        };
        auto store_ab = [&](int buf, int gi) {
            smem.k.s_A[buf][a_r0][a_c ^ ((a_r0 >> 1) & 3)] = dir_decode_raw<C>(raw0, s_tab);
            smem.k.s_A[buf][a_r1][a_c ^ ((a_r1 >> 1) & 3)] = dir_decode_raw<C>(raw1, s_tab);
            if (b_ok) smem.k.s_B[buf][a_r0][a_c ^ ((a_r0 >> 1) & 3)] = rbv;
            if (a_c == 0) {
                smem.k.s_eff[buf][a_r0] = dir_hdr_eff(raw_hdr0, gi & 3, kHS / 255.0f);
                smem.k.s_eff[buf][a_r1] = dir_hdr_eff(raw_hdr1, gi & 3, kHS / 255.0f);
            }
            if (tid < TN) smem.k.s_xs[buf][tid] = r_xs;
        };

        fetch_ab(0); store_ab(0, 0); __syncthreads();
        float tot0[8] = {};
        int buf = 0;
#pragma unroll 1
        for (int gi = 0; gi < ngr; ++gi) {
            const int ngi = gi + 1;
            if (ngi < ngr) fetch_ab(ngi);
            iacc_t c0 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 1
            for (int j = 0; j < 4; ++j) {
                const uint4 va = smem.k.s_A[buf][ar][j ^ ((ar >> 1) & 3)];
                const uint4 vb0 = smem.k.s_B[buf][l16][j ^ ((l16 >> 1) & 3)];
                iu8frag_t af, bf0;
                __builtin_memcpy(&af, &va, 16); __builtin_memcpy(&bf0, &vb0, 16);
                c0 = wmma_iu8(af, bf0, c0);
            }
            const float isq0 = smem.k.s_xs[buf][l16];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float e0 = smem.k.s_eff[buf][er + 2 * i];
                tot0[i] = fmaf(e0 * isq0, static_cast<float>(c0[i]), tot0[i]);
            }
            if (ngi < ngr) { const int nxt = buf ^ 1; store_ab(nxt, ngi); __syncthreads(); buf = nxt; }
        }
        __syncthreads();
        if constexpr (FUSED_GU) {
            const int gh = warp & 1, is_up = warp >> 1;
            const __half* sxd = reinterpret_cast<const __half*>(slab) + rb * 32 + gh * 16;
            const float inv0 = 1.0f / __half2float(sxd[c4 * 4 + 0]);
            const float inv1 = 1.0f / __half2float(sxd[c4 * 4 + 1]);
            const float inv2 = 1.0f / __half2float(sxd[c4 * 4 + 2]);
            const float inv3 = 1.0f / __half2float(sxd[c4 * 4 + 3]);
            for (int i = 0; i < 8; ++i) smem.s_out[warp][l16][2 * i + r0_base] = tot0[i];
            __syncthreads();
            const int lt = is_up * 8 + tr;
            if (lt < nt) {
                const int op = perm[first + lt];
                const float4 gv = *reinterpret_cast<const float4*>(&smem.s_out[gh][lt][c4 * 4]);
                const float4 uv = *reinterpret_cast<const float4*>(&smem.s_out[2 + gh][lt][c4 * 4]);
                uint2 o2;
                o2.x = static_cast<uint32_t>(moe_v3_f32_to_bf16_rn(moe_v3_fast_silu(gv.x) * uv.x * inv0)) |
                       (static_cast<uint32_t>(moe_v3_f32_to_bf16_rn(moe_v3_fast_silu(gv.y) * uv.y * inv1)) << 16);
                o2.y = static_cast<uint32_t>(moe_v3_f32_to_bf16_rn(moe_v3_fast_silu(gv.z) * uv.z * inv2)) |
                       (static_cast<uint32_t>(moe_v3_f32_to_bf16_rn(moe_v3_fast_silu(gv.w) * uv.w * inv3)) << 16);
                *reinterpret_cast<uint2*>(out_b + static_cast<size_t>(op) * I + rb * 32 + gh * 16 + c4 * 4) = o2;
            }
        } else {
            const int row0_w = rb * 64 + warp * 16;
            if (row0_w < rows) {
                for (int i = 0; i < 8; ++i) smem.s_out[warp][l16][2 * i + r0_base] = tot0[i];
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                for (int pass = 0; pass < 2; ++pass) {
                    const int lt = pass * 8 + tr;
                    if (lt < nt) {
                        const int op = perm[first + lt];
                        const float4 v = *reinterpret_cast<const float4*>(&smem.s_out[warp][lt][c4 * 4]);
                        uint2 o2;
                        o2.x = static_cast<uint32_t>(moe_v3_f32_to_bf16_rn(v.x)) | (static_cast<uint32_t>(moe_v3_f32_to_bf16_rn(v.y)) << 16);
                        o2.y = static_cast<uint32_t>(moe_v3_f32_to_bf16_rn(v.z)) | (static_cast<uint32_t>(moe_v3_f32_to_bf16_rn(v.w)) << 16);
                        *reinterpret_cast<uint2*>(out_b + static_cast<size_t>(op) * rows + row0_w + c4 * 4) = o2;
                    }
                }
            }
        }
        __syncthreads();
    }
#endif
}

// 3c) Persistent barrier-free INT8 v_dot4 routed MoE for sparse verify experts (cnt == 1, 2, 3..4):
//     Reads the EXACT same x1/xs activations as k_moe_v3_64xsmall_p (zero extra quant_q8!), ZERO s_A/s_B LDS,
//     ZERO K-loop barriers, 1x s_tab load/CTA (C==1,7), fused gate+up SwiGLU * 1/sxd -> BF16 (FUSED_GU),
//     direct 2-row-paired BF16 store (DN), <= 68 VGPRs (16 waves/SIMD)!
template <int C, bool DN, bool FUSED_GU, int NT_MAX, int NT_MIN>
__global__ void __launch_bounds__(128)
k_moe_v3_i8_dot4(const uint8_t* __restrict__ sec4, const ExpertDesc* __restrict__ desc, int layer_base,
                 const uint8_t* const* __restrict__ slab_ptrs, const int* __restrict__ perm,
                 const int* __restrict__ b_te, const int* __restrict__ b_toff, const int* __restrict__ b_ntiles, int slot,
                 int gx, int top_k, int rows, int K, int I,
                 const int8_t* __restrict__ x1, const float* __restrict__ xs,
                 uint16_t* __restrict__ out_b, const uint32_t* __restrict__ e8p) {
#if defined(__GFX11__)
    const int ntiles = b_ntiles[slot];
    const int total_work = ntiles * gx;
    if (static_cast<int>(blockIdx.x) >= total_work) return;

    __shared__ __align__(16) uint32_t s_tab[(C == 1 || C == 7) ? 512 : 1];
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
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

    constexpr int SBB = sb_bytes(C);
    constexpr float kHS = code_signed(C) ? 1.0f : 0.5f;
    const int nsb = K >> 8, ngr = K >> 6;
    const int g = lane >> 3;
    const int l8 = lane * 8;

    for (int work = static_cast<int>(blockIdx.x); work < total_work; work += static_cast<int>(gridDim.x)) {
        const int tile = work / gx;
        const int rb = work - tile * gx;
        const int ec = b_te[tile];
        const int e = ec & 0xFFFF, cnt = ec >> 16;
        const int first = b_toff[tile];
        const ExpertDesc d = desc[layer_base + e];
        const uint8_t* slab = slab_ptrs ? slab_ptrs[layer_base + e] : (sec4 + d.off);
        if (!slab) continue;

        const uint8_t* wbase = slab + (DN ? d.dn_off : 2 * I);
        int op[NT_MAX], arow[NT_MAX];
#pragma unroll
        for (int t = 0; t < NT_MAX; ++t) {
            const int p = (t < NT_MIN || t < cnt) ? perm[first + t] : perm[first];
            op[t] = p;
            arow[t] = DN ? p : (p / top_k);
        }

        if constexpr (FUSED_GU) {
            const int r_base = rb * 16 + warp * 4;
            const __half* sxd = reinterpret_cast<const __half*>(slab) + r_base;
            uint16_t obuf[NT_MAX][4];
#pragma unroll 1
            for (int ch = 0; ch < 4; ++ch) {
                const int r = r_base + ch;
                const uint8_t* wg_p = wbase + static_cast<size_t>(r) * nsb * SBB;
                const uint8_t* wu_p = wbase + static_cast<size_t>(I + r) * nsb * SBB;
                float g_acc[NT_MAX], u_acc[NT_MAX];
#pragma unroll
                for (int t = 0; t < NT_MAX; ++t) { g_acc[t] = 0.0f; u_acc[t] = 0.0f; }
                constexpr int kUnrG = (NT_MAX == 1) ? 2 : 1;
#pragma unroll kUnrG
                for (int sb = 0; sb < nsb; ++sb) {
                    const uint8_t* bg = wg_p + static_cast<size_t>(sb) * SBB;
                    const uint8_t* bu = wu_p + static_cast<size_t>(sb) * SBB;
                    const uint64_t hg = dir_ld64_a2(bg);
                    const uint64_t hu = dir_ld64_a2(bu);
                    const float eg = dir_hdr_eff(hg, g, kHS / 255.0f);
                    const float eu = dir_hdr_eff(hu, g, kHS / 255.0f);
                    uint32_t gw0, gw1, uw0, uw1;
                    unpack8<C>(bg, lane, tab, gw0, gw1);
                    unpack8<C>(bu, lane, tab, uw0, uw1);
                    const uint2 gwi = i8_decode8<C>(gw0, gw1);
                    const uint2 uwi = i8_decode8<C>(uw0, uw1);
                    const int grp_off = sb * 4 + g;
                    const size_t xoff = static_cast<size_t>(sb) * 256 + l8;
#pragma unroll
                    for (int t = 0; t < NT_MAX; ++t) {
                        if (t < NT_MIN || t < cnt) {
                            const int2 x01 = *reinterpret_cast<const int2*>(x1 + static_cast<size_t>(arow[t]) * K + xoff);
                            const float isq = xs[static_cast<size_t>(arow[t]) * ngr + grp_off];
                            int ig = q4_dp4a(static_cast<int>(gwi.x), x01.x, 0);
                            ig = q4_dp4a(static_cast<int>(gwi.y), x01.y, ig);
                            int iu = q4_dp4a(static_cast<int>(uwi.x), x01.x, 0);
                            iu = q4_dp4a(static_cast<int>(uwi.y), x01.y, iu);
                            g_acc[t] = fmaf(eg * isq, static_cast<float>(ig), g_acc[t]);
                            u_acc[t] = fmaf(eu * isq, static_cast<float>(iu), u_acc[t]);
                        }
                    }
                }
                const float inv_sxd = (lane == 0) ? (1.0f / __half2float(sxd[ch])) : 0.0f;
#pragma unroll
                for (int t = 0; t < NT_MAX; ++t) {
                    if (t < NT_MIN || t < cnt) {
                        const float gv = warp_sum(g_acc[t]);
                        const float uv = warp_sum(u_acc[t]);
                        if (lane == 0) obuf[t][ch] = moe_v3_f32_to_bf16_rn(moe_v3_fast_silu(gv) * uv * inv_sxd);
                    }
                }
            }
            if (lane == 0) {
#pragma unroll
                for (int t = 0; t < NT_MAX; ++t) {
                    if (t < NT_MIN || t < cnt) {
                        uint2 o2;
                        o2.x = static_cast<uint32_t>(obuf[t][0]) | (static_cast<uint32_t>(obuf[t][1]) << 16);
                        o2.y = static_cast<uint32_t>(obuf[t][2]) | (static_cast<uint32_t>(obuf[t][3]) << 16);
                        *reinterpret_cast<uint2*>(out_b + static_cast<size_t>(op[t]) * I + r_base) = o2;
                    }
                }
            }
        } else {
            const int r_base = rb * 32 + warp * 8;
#pragma unroll 1
            for (int ch = 0; ch < 4; ++ch) {
                const int r0 = r_base + ch * 2;
                if (r0 >= rows) break;
                const uint8_t* w0_p = wbase + static_cast<size_t>(r0) * nsb * SBB;
                const uint8_t* w1_p = wbase + static_cast<size_t>(min(r0 + 1, rows - 1)) * nsb * SBB;
                float a0[NT_MAX], a1[NT_MAX];
#pragma unroll
                for (int t = 0; t < NT_MAX; ++t) { a0[t] = 0.0f; a1[t] = 0.0f; }
                constexpr int kUnrD = (NT_MAX <= 2) ? 2 : 1;
#pragma unroll kUnrD
                for (int sb = 0; sb < nsb; ++sb) {
                    const uint8_t* b0 = w0_p + static_cast<size_t>(sb) * SBB;
                    const uint8_t* b1 = w1_p + static_cast<size_t>(sb) * SBB;
                    const uint64_t h0 = dir_ld64_a2(b0);
                    const uint64_t h1 = dir_ld64_a2(b1);
                    const float e0 = dir_hdr_eff(h0, g, kHS / 255.0f);
                    const float e1 = dir_hdr_eff(h1, g, kHS / 255.0f);
                    uint32_t w00, w01, w10, w11;
                    unpack8<C>(b0, lane, tab, w00, w01);
                    unpack8<C>(b1, lane, tab, w10, w11);
                    const uint2 wi0 = i8_decode8<C>(w00, w01);
                    const uint2 wi1 = i8_decode8<C>(w10, w11);
                    const int grp_off = sb * 4 + g;
                    const size_t xoff = static_cast<size_t>(sb) * 256 + l8;
#pragma unroll
                    for (int t = 0; t < NT_MAX; ++t) {
                        if (t < NT_MIN || t < cnt) {
                            const int2 x01 = *reinterpret_cast<const int2*>(x1 + static_cast<size_t>(arow[t]) * K + xoff);
                            const float isq = xs[static_cast<size_t>(arow[t]) * ngr + grp_off];
                            int i0 = q4_dp4a(static_cast<int>(wi0.x), x01.x, 0);
                            i0 = q4_dp4a(static_cast<int>(wi0.y), x01.y, i0);
                            int i1 = q4_dp4a(static_cast<int>(wi1.x), x01.x, 0);
                            i1 = q4_dp4a(static_cast<int>(wi1.y), x01.y, i1);
                            a0[t] = fmaf(e0 * isq, static_cast<float>(i0), a0[t]);
                            a1[t] = fmaf(e1 * isq, static_cast<float>(i1), a1[t]);
                        }
                    }
                }
#pragma unroll
                for (int t = 0; t < NT_MAX; ++t) {
                    if (t < NT_MIN || t < cnt) {
                        const float v0 = warp_sum(a0[t]);
                        const float v1 = warp_sum(a1[t]);
                        if (lane == 0) {
                            const uint32_t o1 = static_cast<uint32_t>(moe_v3_f32_to_bf16_rn(v0)) |
                                                (static_cast<uint32_t>(moe_v3_f32_to_bf16_rn(v1)) << 16);
                            *reinterpret_cast<uint32_t*>(out_b + static_cast<size_t>(op[t]) * rows + r0) = o1;
                        }
                    }
                }
            }
        }
    }
#endif
}

// 4) Fused FWHT-128 + 1-slice INT8 quantization directly from BF16 d_act_bf16 [P, I] -> xh [P, I] + xs [P, I/64]!
__global__ void __launch_bounds__(128)
k_fwht128_split_i8_bf16(const uint16_t* __restrict__ act_b, int I, int8_t* __restrict__ xh, float* __restrict__ xs) {
    const int p = static_cast<int>(blockIdx.x), b = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
    const size_t base = static_cast<size_t>(p) * I + static_cast<size_t>(b) * 128 + lane * 4;
    const uint2 r = *reinterpret_cast<const uint2*>(act_b + base);
    float v[4] = {
        moe_v3_bf16_to_f32(r.x & 0xFFFFu), moe_v3_bf16_to_f32(r.x >> 16),
        moe_v3_bf16_to_f32(r.y & 0xFFFFu), moe_v3_bf16_to_f32(r.y >> 16)
    };
    dk::fwht128_warp(v, lane);
    const int hw = lane >> 4, hl = lane & 15;
    float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    am = fmaxf(am, __shfl_xor_sync(kFull, am, 8));
    am = fmaxf(am, __shfl_xor_sync(kFull, am, 4));
    am = fmaxf(am, __shfl_xor_sync(kFull, am, 2));
    am = fmaxf(am, __shfl_xor_sync(kFull, am, 1));
    const float sc = am * (1.0f / 127.0f), inv = am > 0.0f ? (127.0f / am) : 0.0f;
    const uint32_t pk = (static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v[0] * inv)))) & 0xFFu) |
                        ((static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v[1] * inv)))) & 0xFFu) << 8) |
                        ((static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v[2] * inv)))) & 0xFFu) << 16) |
                        ((static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v[3] * inv)))) & 0xFFu) << 24);
    *reinterpret_cast<uint32_t*>(xh + base) = pk;
    if (hl == 0) xs[static_cast<size_t>(p) * (I >> 6) + b * 2 + hw] = sc;
}
