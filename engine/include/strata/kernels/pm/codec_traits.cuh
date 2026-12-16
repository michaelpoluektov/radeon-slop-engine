// engine/include/strata/kernels/pm/codec_traits.cuh
// Single-source S_K weight codec metadata and device unpackers (replaces all 5 unpacker copies).
// Supports:
//   - Active codecs on Qwen4-35B-A3B: 1 (S1.5), 3 (S3_K), 4 (S4_K), 5 (S5_K), 6 (S6_K), 7 (S2_E8P), 8 (S8_K)
//   - Code 2 (S2_K) marked kActive = false so compile-time tables prune unused instantiations
//   - Optional RDNA3 non-temporal (NT=true -> SLC GL2 bypass) loads for N<=8 streaming decode/verify weights
//   - Split WMMA prefetch_raw + decode_raw backed by the SAME bit-unpack logic as direct load_wmma_afrag
#pragma once

#include "arch_gfx1103.cuh"
#include <cstdint>
#include <type_traits>

namespace strata::kernels::pm {

template <int Code>
struct CodecTraits {
    static constexpr int kCode = Code;
    static constexpr int kSbWeights = 256;
    static constexpr int kSbBytes =
        Code == 1 ? 58 : Code == 2 ? 70 : Code == 3 ? 102 : Code == 4 ? 134 :
        Code == 5 ? 166 : Code == 6 ? 198 : Code == 7 ? 70 : Code == 8 ? 262 : 0;
    static constexpr bool kSupported = (kSbBytes != 0);
    // Code 2 (S2_K) is absent from all Qwen4 checkpoints (Compact/Balanced/Ultra); prune from default builds.
    static constexpr bool kActive = kSupported && (Code != 2);
    static constexpr bool kSigned = (Code == 1 || Code == 7 || Code == 8);
    static constexpr float kHalfOffset =
        Code == 2 ? 1.5f : Code == 3 ? 3.5f : Code == 4 ? 7.5f :
        Code == 5 ? 15.5f : Code == 6 ? 31.5f : 0.0f;
    // WMMA represents unsigned half-integer codes 2..6 as exact odd int8 = 2*q - (2^b - 1), carrying 0.5 scale.
    static constexpr float kWmmaScaleMul = kSigned ? 1.0f : 0.5f;
    static constexpr bool kNeedsLut = (Code == 1 || Code == 7);
    static constexpr double kBytesPerWeight = static_cast<double>(kSbBytes) / 256.0;
};

constexpr int kCodeS8KT16 = 16;  // Pre-swizzled TILE_16x64_W32_SOA S8_K (fp16 SoA eff_scale + 16x64 int8 tiles)

constexpr int sb_bytes_rt(int code) {
    return code == 1 ? 58 : code == 2 ? 70 : code == 3 ? 102 : code == 4 ? 134 :
           code == 5 ? 166 : code == 6 ? 198 : code == 7 ? 70 : code == 8 ? 262 :
           code == kCodeS8KT16 ? 264 : 0;
}

constexpr double codec_bpw_rt(int code) {
    return code == 0 ? 2.0 : (sb_bytes_rt(code) > 0 ? static_cast<double>(sb_bytes_rt(code)) / 256.0 : 1.0234375);
}

#if defined(__CUDACC__) || defined(__HIPCC__)

// Load 6-byte superblock header (fp16 D + 4x u8 sub-scales) with optional non-temporal hint.
template <bool NT = false>
__device__ __forceinline__ float sb_eff_scale(const uint8_t* blk, int g) {
    const uint16_t d16 = ld_u16_a2<NT>(blk);
    const uint8_t ug = ld_u8<NT>(blk + 2 + g);
    return __half2float(__ushort_as_half(d16)) * div255(ug);
}

template <bool NT = false>
__device__ __forceinline__ void sb_load_hdr(const uint8_t* blk, float& D_out, uint32_t& u4_out) {
    const uint16_t d16 = ld_u16_a2<NT>(blk);
    D_out = __half2float(__ushort_as_half(d16));
    u4_out = ld_u32_a2<NT>(blk + 2);
}

__device__ __forceinline__ float sb_hdr_eff(uint64_t hdr, int g, float hs_div_255) {
    const float dh = __half2float(__ushort_as_half(static_cast<unsigned short>(hdr & 0xFFFFu))) * hs_div_255;
    const uint32_t u4 = static_cast<uint32_t>(hdr >> 16);
    return dh * static_cast<float>((u4 >> (8 * g)) & 0xFFu);
}

// -----------------------------------------------------------------------------
// Unified 8-weight lane unpacker (for v_dot4 GEMV, FP32 GEMV, and scalar decode).
// Returns two 32-bit words (w0, w1) holding 8 quantized weight bytes:
//   - Signed codes (1, 7, 8): signed int8 bytes (int8_t in each byte lane)
//   - Unsigned codes (2..6): raw unsigned bits in [0, 2^b - 1] (subtract kHalfOffset in dot)
// Supports NT=true (RDNA3 SLC non-temporal global loads) for N<=8 streaming weights!
// -----------------------------------------------------------------------------
template <int C, bool NT = false>
__device__ __forceinline__ void unpack8(const uint8_t* blk, int lane, const uint32_t* tab, uint32_t& w0, uint32_t& w1) {
    if constexpr (C == 8) {
        const uint8_t* pl = blk + 6 + 8 * lane;
        w0 = ld_u32_a2<NT>(pl);
        w1 = ld_u32_a2<NT>(pl + 4);
    } else if constexpr (C == 7) {
        const uint32_t v = ld_u16_a2<NT>(blk + 6 + 2 * lane);
        const uint32_t idx = v & 0xFFu, sg = v >> 8;
        const uint2 m = reinterpret_cast<const uint2*>(tab)[idx];
        const uint32_t n0 = (((sg & 15u) * 0x00204081u) & 0x01010101u) * 255u;
        const uint32_t n1 = ((((sg >> 4) & 15u) * 0x00204081u) & 0x01010101u) * 255u;
        w0 = swar_sub4(m.x ^ n0, n0);
        w1 = swar_sub4(m.y ^ n1, n1);
    } else if constexpr (C == 1) {
        const uint8_t* pl = blk + 6;
        const int p = 8 * lane, k0 = p / 5, o = p - 5 * k0;
        const int b0 = ld_u8<NT>(pl + k0);
        const int b1 = ld_u8<NT>(pl + k0 + 1);
        const int b2 = ld_u8<NT>(pl + k0 + 2);
        const uint64_t u0 = static_cast<uint64_t>(tab[2 * b0]) | (static_cast<uint64_t>(tab[2 * b0 + 1]) << 32);
        const uint64_t u1 = static_cast<uint64_t>(tab[2 * b1]) | (static_cast<uint64_t>(tab[2 * b1 + 1]) << 32);
        const uint64_t u2 = static_cast<uint64_t>(tab[2 * b2]) | (static_cast<uint64_t>(tab[2 * b2 + 1]) << 32);
        const uint64_t lo = u0 | (u1 << 40);
        const uint64_t hi = (u1 >> 24) | (u2 << 16);
        const uint64_t win = (lo >> (8 * o)) | ((hi << (63 - 8 * o)) << 1);
        w0 = static_cast<uint32_t>(win);
        w1 = static_cast<uint32_t>(win >> 32);
    } else if constexpr (C == 2 || C == 3) {
        const uint8_t* pl = blk + 6;
        const uint32_t c01 = ld_u16_a2<NT>(pl + 2 * lane);
        const uint32_t c0 = c01 & 0xFFu, c1 = c01 >> 8;
        const uint32_t x0 = (c0 | (c0 << 12)) & 0x000F000Fu;
        const uint32_t x1 = (c1 | (c1 << 12)) & 0x000F000Fu;
        uint32_t a = (x0 | (x0 << 6)) & 0x03030303u;
        uint32_t b = (x1 | (x1 << 6)) & 0x03030303u;
        if constexpr (C == 3) {
            const uint32_t hb = ld_u8<NT>(pl + 64 + lane);
            a |= ((hb & 0xFu) * 0x00810204u) & 0x04040404u;
            b |= ((hb >> 4) * 0x00810204u) & 0x04040404u;
        }
        w0 = a;
        w1 = b;
    } else if constexpr (C == 4 || C == 5 || C == 6) {
        const uint8_t* pl = blk + 6;
        const uint32_t pk = ld_u32_a2<NT>(pl + 4 * lane);
        const uint32_t ev = pk & 0x0F0F0F0Fu, od = (pk >> 4) & 0x0F0F0F0Fu;
#if defined(__GFX11__) || defined(__GFX12__)
        uint32_t a = __builtin_amdgcn_perm(od, ev, 0x05010400u);
        uint32_t b = __builtin_amdgcn_perm(od, ev, 0x07030602u);
#else
        uint32_t a = (ev & 0xFFu) | ((od & 0xFFu) << 8) | ((ev & 0xFF00u) << 8) | ((od & 0xFF00u) << 16);
        uint32_t b = ((ev >> 16) & 0xFFu) | (((od >> 16) & 0xFFu) << 8) | ((ev >> 8) & 0xFF0000u) | (od & 0xFF000000u);
#endif
        if constexpr (C == 5) {
            const uint32_t hb = ld_u8<NT>(pl + 128 + lane);
            a |= ((hb & 0xFu) * 0x02040810u) & 0x10101010u;
            b |= ((hb >> 4) * 0x02040810u) & 0x10101010u;
        } else if constexpr (C == 6) {
            const uint32_t h01 = ld_u16_a2<NT>(pl + 128 + 2 * lane);
            const uint32_t h0 = h01 & 0xFFu, h1 = h01 >> 8;
            const uint32_t x0 = (h0 | (h0 << 12)) & 0x000F000Fu;
            const uint32_t x1 = (h1 | (h1 << 12)) & 0x000F000Fu;
            a |= ((x0 | (x0 << 6)) & 0x03030303u) << 4;
            b |= ((x1 | (x1 << 6)) & 0x03030303u) << 4;
        }
        w0 = a;
        w1 = b;
    } else {
        w0 = 0u;
        w1 = 0u;
    }
}

template <int C>
__device__ __forceinline__ uint32_t qprep(uint32_t w) {
    return CodecTraits<C>::kSigned ? (w ^ 0x80808080u) : w;
}

template <int C>
__device__ __forceinline__ float qval(uint32_t wp, int j) {
    const float f = __uint_as_float(((wp >> (8 * j)) & 0xFFu) | 0x4B000000u);
    if constexpr (CodecTraits<C>::kSigned) return f - 8388736.0f;
    else return (f - 8388608.0f) - CodecTraits<C>::kHalfOffset;
}

// Convert unpack8 words into exact signed int8 bytes for WMMA (2q - (2^b-1) for unsigned codes 2..6).
template <int C>
__device__ __forceinline__ uint2 i8_decode8(uint32_t w0, uint32_t w1) {
    if constexpr (CodecTraits<C>::kSigned) {
        return make_uint2(w0, w1);
    } else {
        constexpr uint32_t M = C == 2 ? 3u : C == 3 ? 7u : C == 4 ? 15u : C == 5 ? 31u : 63u;
        constexpr uint32_t Kc = (0x80u - M) * 0x01010101u;
        return make_uint2(((w0 << 1) + Kc) ^ 0x80808080u, ((w1 << 1) + Kc) ^ 0x80808080u);
    }
}

// -----------------------------------------------------------------------------
// Single-source WMMA 16-weight A-fragment prefetch + decode (replaces BOTH
// dirx_afrag AND dir_prefetch_raw + dir_decode_raw!).
// -----------------------------------------------------------------------------
#if defined(STRATA_USE_HIP)
template <int C> struct RawWmmaA { uint4 v; };
template <> struct RawWmmaA<2> { uint32_t pk; };
template <> struct RawWmmaA<3> { uint32_t pk; uint16_t hb; };
template <> struct RawWmmaA<4> { uint64_t p01; };
template <> struct RawWmmaA<5> { uint64_t p01; uint16_t hb; };
template <> struct RawWmmaA<6> { uint64_t p01; uint32_t ph; };
template <> struct RawWmmaA<7> { uint32_t v01; };
template <> struct RawWmmaA<8> { uint64_t q0, q1; };

template <int C>
__device__ __forceinline__ RawWmmaA<C> prefetch_wmma_raw(const uint8_t* blk, int g, int j, const uint32_t* s_tab) {
    RawWmmaA<C> r{};
    if constexpr (C == 8) {
        const uint8_t* pl = blk + 6 + g * 64 + j * 16;
        r.q0 = ld_u64_a2<false>(pl);
        r.q1 = ld_u64_a2<false>(pl + 8);
    } else if constexpr (C == 4) {
        r.p01 = ld_u64_a2<false>(blk + 6 + g * 32 + j * 8);
    } else if constexpr (C == 2) {
        const int idx0 = g * 64 + j * 16;
        r.pk = ld_u32_a2<false>(blk + 6 + (idx0 >> 2));
    } else if constexpr (C == 3) {
        const int idx0 = g * 64 + j * 16;
        r.pk = ld_u32_a2<false>(blk + 6 + (idx0 >> 2));
        r.hb = ld_u16_a2<false>(blk + 6 + 64 + (idx0 >> 3));
    } else if constexpr (C == 5) {
        const int idx0 = g * 64 + j * 16;
        r.p01 = ld_u64_a2<false>(blk + 6 + (idx0 >> 1));
        r.hb = ld_u16_a2<false>(blk + 6 + 128 + (idx0 >> 3));
    } else if constexpr (C == 6) {
        const int idx0 = g * 64 + j * 16;
        r.p01 = ld_u64_a2<false>(blk + 6 + (idx0 >> 1));
        r.ph = ld_u32_a2<false>(blk + 6 + 128 + (idx0 >> 2));
    } else if constexpr (C == 7) {
        r.v01 = ld_u32_a2<false>(blk + 6 + g * 16 + j * 4);
    } else {
        uint32_t w0, w1, w2, w3;
        unpack8<C, false>(blk, g * 8 + 2 * j, s_tab, w0, w1);
        unpack8<C, false>(blk, g * 8 + 2 * j + 1, s_tab, w2, w3);
        const uint2 p = i8_decode8<C>(w0, w1), q = i8_decode8<C>(w2, w3);
        r.v = make_uint4(p.x, p.y, q.x, q.y);
    }
    return r;
}

template <int C>
__device__ __forceinline__ iu8frag_t decode_wmma_raw(const RawWmmaA<C>& r, const uint32_t* s_tab) {
    static_assert(sizeof(iu8frag_t) == 16, "decode_wmma_raw assumes 16-byte GFX11 iu8frag_t");
    iu8frag_t f;
    if constexpr (C == 8) {
        const uint32_t u[4] = {
            static_cast<uint32_t>(r.q0), static_cast<uint32_t>(r.q0 >> 32),
            static_cast<uint32_t>(r.q1), static_cast<uint32_t>(r.q1 >> 32)};
        __builtin_memcpy(&f, u, 16);
    } else if constexpr (C == 4) {
        auto unpack4 = [](uint32_t pk, uint32_t& o0, uint32_t& o1) {
            const uint32_t lo = pk & 0x0F0F0F0Fu, hi = (pk >> 4) & 0x0F0F0F0Fu;
            const uint32_t w0 = __builtin_amdgcn_perm(hi, lo, 0x05010400u);
            const uint32_t w1 = __builtin_amdgcn_perm(hi, lo, 0x07030602u);
            constexpr uint32_t Kc = (0x80u - 15u) * 0x01010101u;
            o0 = ((w0 << 1) + Kc) ^ 0x80808080u;
            o1 = ((w1 << 1) + Kc) ^ 0x80808080u;
        };
        uint32_t u[4];
        unpack4(static_cast<uint32_t>(r.p01), u[0], u[1]);
        unpack4(static_cast<uint32_t>(r.p01 >> 32), u[2], u[3]);
        __builtin_memcpy(&f, u, 16);
    } else if constexpr (C == 2) {
        auto unpack2_4 = [](uint32_t c) -> uint32_t {
            const uint32_t x = (c | (c << 12)) & 0x000F000Fu;
            const uint32_t w = (x | (x << 6)) & 0x03030303u;
            constexpr uint32_t Kc = (0x80u - 3u) * 0x01010101u;
            return ((w << 1) + Kc) ^ 0x80808080u;
        };
        const uint32_t pk = r.pk;
        const uint32_t u[4] = {unpack2_4(pk & 0xFFu), unpack2_4((pk >> 8) & 0xFFu),
                               unpack2_4((pk >> 16) & 0xFFu), unpack2_4(pk >> 24)};
        __builtin_memcpy(&f, u, 16);
    } else if constexpr (C == 3) {
        auto unpack3_4 = [](uint32_t c, uint32_t h4) -> uint32_t {
            const uint32_t x = (c | (c << 12)) & 0x000F000Fu;
            uint32_t w = (x | (x << 6)) & 0x03030303u;
            w |= (__mul24(h4, 0x00204081u) & 0x01010101u) << 2;
            constexpr uint32_t Kc = (0x80u - 7u) * 0x01010101u;
            return ((w << 1) + Kc) ^ 0x80808080u;
        };
        const uint32_t pk = r.pk, hb = r.hb;
        const uint32_t u[4] = {unpack3_4(pk & 0xFFu, hb & 0xFu), unpack3_4((pk >> 8) & 0xFFu, (hb >> 4) & 0xFu),
                               unpack3_4((pk >> 16) & 0xFFu, (hb >> 8) & 0xFu), unpack3_4(pk >> 24, (hb >> 12) & 0xFu)};
        __builtin_memcpy(&f, u, 16);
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
        uint32_t u[4];
        unpack5(static_cast<uint32_t>(r.p01), r.hb & 0xFFu, u[0], u[1]);
        unpack5(static_cast<uint32_t>(r.p01 >> 32), r.hb >> 8, u[2], u[3]);
        __builtin_memcpy(&f, u, 16);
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
        uint32_t u[4];
        unpack6(static_cast<uint32_t>(r.p01), r.ph & 0xFFFFu, u[0], u[1]);
        unpack6(static_cast<uint32_t>(r.p01 >> 32), r.ph >> 16, u[2], u[3]);
        __builtin_memcpy(&f, u, 16);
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
        uint32_t u[4];
        dec_e8(r.v01 & 0xFFFFu, u[0], u[1]);
        dec_e8(r.v01 >> 16, u[2], u[3]);
        __builtin_memcpy(&f, u, 16);
    } else {
        __builtin_memcpy(&f, &r.v, 16);
    }
    return f;
}

template <int C>
__device__ __forceinline__ iu8frag_t load_wmma_afrag(const uint8_t* blk, int g, int j, const uint32_t* s_tab) {
    return decode_wmma_raw<C>(prefetch_wmma_raw<C>(blk, g, j, s_tab), s_tab);
}
#endif  // STRATA_USE_HIP

// Active-codec runtime dispatcher (omits dead S2_K code 2 unless PM_ENABLE_S2K=1)
template <class F>
__device__ __forceinline__ void dispatch_active_code(int code, F&& f) {
    switch (code) {
    case 1: f(std::integral_constant<int, 1>()); break;
#if defined(PM_ENABLE_S2K)
    case 2: f(std::integral_constant<int, 2>()); break;
#endif
    case 3: f(std::integral_constant<int, 3>()); break;
    case 4: f(std::integral_constant<int, 4>()); break;
    case 5: f(std::integral_constant<int, 5>()); break;
    case 6: f(std::integral_constant<int, 6>()); break;
    case 7: f(std::integral_constant<int, 7>()); break;
    case 8: f(std::integral_constant<int, 8>()); break;
    default: break;
    }
}

#endif  // __CUDACC__ || __HIPCC__

}  // namespace strata::kernels::pm
