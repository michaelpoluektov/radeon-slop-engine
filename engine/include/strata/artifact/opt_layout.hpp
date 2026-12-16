// include/strata/artifact/opt_layout.hpp
// Single source of truth for lossless offline checkpoint layout optimizations (tile_layout_id = 2)
// shared between tools/strata_repack.cpp, StrataFileReader, and future gfx1103 WMMA/GEMV engines.
//
// C++17/C++20 and HIP/CUDA header-only compatible; zero dynamic allocations in core codec math.
//
// Summary of lossless binary format upgrades (strata_v1.2 compatible):
//   1. 2 MiB (2,097,152 B) superpage file alignment for Section 1 (dense trunk) and Section 4 (routed experts).
//   2. TILE_16x64_W32_SOA (tile_layout_id = 2, format "S8_K_T16"):
//        - Contiguous 64 B-aligned SoA pre-multiplied fp16 scales:
//            scales[M/16][K/64][16] where eff_scale = fp16(D_fp16 * (u_g / 255.0f))
//            Eliminates misaligned 6 B super-block headers and runtime /255 divisions.
//        - 128 B-aligned pre-swizzled int8 weight tiles:
//            weights[M/16][K/64][4][16][16] (1,024 B per 16x64 tile = 8 x 128 B cache lines).
//            Each 16x16 sub-tile s in 0..3 is 256 B: lane l in 0..15 reads uint4 at
//            tile_base + s * 256 + (l & 15) * 16 directly into gfx1103 Wave32
//            v_wmma_i32_16x16x16_iu8 A-fragment registers (and 100% coalesced for v_dot4).
//        - Extensible OptCodecTag geometry for future Q8_T16 and Q4_T16 codecs.
//        - embed_tokens remains row-major S8_K (for O_DIRECT random disk row reads);
//          non-embed_tokens S8_K matrices with M % 16 != 0 (e.g. block_inject_weight [4, 8192])
//          are losslessly decoded to exact F32 (0.0 ULP) so zero legacy GPU dense S8_K paths remain.
//   3. sxd_is_inv: offline fp16(1.0f / S_xd[I]) in-place in Section 4 expert slabs (with safe zero/subnormal clamp).
//   4. lm_head exact lossless Cauchy-Schwarz pruning metadata (Section 2):
//        - "lm_head_cs_q4_proxy": 64 B header + SoA fp16 per-256 scales + 16x64 tiled packed INT4 proxy
//          (u4 = q + 8, q in [-7, +7], low nibble k=0..7, high nibble k=8..15 per 8 B lane uint2).
//        - "lm_head_cs_err_norms_fp16": V x fp16 residual L2 norms e_i = ||w_i - w_hat_i||_2 rounded UP
//          toward +inf in IEEE-754 binary16 so dot(w_hat_i, x) + e_i * ||x||_2 >= dot(w_i, x) always holds.
//   5. Global STRP hotness ordering for Section 4 expert slabs and --slim-aux Section 2 pruning.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_OPT_HD __host__ __device__
#else
#define STRATA_OPT_HD
#endif

namespace strata::artifact {

// ---------------------------------------------------------------------------
// Container alignment, layout IDs, flags, and naming constants
// ---------------------------------------------------------------------------
constexpr uint64_t STRATA_ALIGN_2M = 2ull * 1024ull * 1024ull;  // 2,097,152 B superpage alignment
constexpr size_t   STRATA_OPT_SCALE_ALIGN = 64;                 // 64 B aligned SoA scales
constexpr size_t   STRATA_OPT_TILE_ALIGN  = 128;                // 128 B DDR5/GL2 cache-line aligned tiles

constexpr uint16_t TILE_LAYOUT_ROW_MAJOR_4K  = 0;
constexpr uint16_t TILE_LAYOUT_ROW_MAJOR_16K = 1;
constexpr uint16_t TILE_LAYOUT_16x64_W32_SOA = 2;

// Binary flags (backward-compatible unused high bits)
constexpr uint16_t STRATA_EXPERT_FLAG_INV_SXD     = (1u << 1);  // Expert slab prefix holds fp16(1/S_xd)
constexpr uint32_t STRATA_SEC4_FLAG_INV_SXD       = (1u << 1);  // Section 4 slabs use inv_sxd
constexpr uint32_t STRATA_SEC4_FLAG_STRP_SORTED   = (1u << 2);  // Section 4 physical order is STRP-sorted
constexpr uint32_t STRATA_SEC_FLAG_ALIGN_2M       = (1u << 3);  // Section file_offset is 2 MiB aligned

// Extensible codec tags for tile_layout_id = 2 unified kernels
enum class OptCodecTag : uint8_t {
    None       = 0,
    S8K_T16x64 = 1,  // Lossless swizzled S8_K: per-64 fp16 SoA eff_scale + 16x64 int8 tiles (1,024 B/tile)
    Q8_T16     = 2,  // Reserved for custom per-256 fp16 SoA scale + 16x64 int8 tiles (1,024 B/tile)
    Q4_T16     = 3,  // Reserved for custom per-256 fp16 scale + 4x2b shifts + 16x64 int4 tiles (512 B/tile)
    LmHeadQ4CS = 4,  // Lossless Cauchy-Schwarz Q4_G256 coarse proxy + fp16 upper-bound residual norms
};

constexpr const char* kOptTileLayoutNameW32 = "TILE_16x64_W32_SOA";
constexpr const char* kOptFmtS8K            = "S8_K";
constexpr const char* kOptFmtS8KT16         = "S8_K_T16";
constexpr const char* kOptFmtQ8T16          = "Q8_T16";
constexpr const char* kOptFmtQ4T16          = "Q4_T16";

constexpr const char* kSec2LmHeadCsProxy    = "lm_head_cs_q4_proxy";
constexpr const char* kSec2LmHeadCsNorms    = "lm_head_cs_err_norms_fp16";

// S8_K super-block geometry (exact match with engine/src/q4lite/q4_codec.hpp)
constexpr int kOptS8kSbWeights = 256;
constexpr int kOptS8kSbHeader  = 6;    // fp16 D (2 B) + uint8 u[4] (4 B)
constexpr int kOptS8kSbBytes   = 262;  // 6 B header + 256 B int8 payload

// TILE_16x64_W32_SOA geometry
constexpr int kOptTileM        = 16;
constexpr int kOptTileK        = 64;
constexpr int kOptSubtileK     = 16;
constexpr int kOptSubtilesPerK = 4;     // 64 / 16
constexpr int kOptTileBytesQ8  = 1024;  // 16 * 64 * 1 B = 8 * 128 B cache lines
constexpr int kOptTileBytesQ4  = 512;   // 16 * 64 * 0.5 B = 4 * 128 B cache lines

// Safe reciprocal bounds for fp16 inv_sxd
constexpr float STRATA_INV_SXD_MAX_MAG = 65504.0f;          // Max finite IEEE-754 binary16
constexpr float STRATA_INV_SXD_MIN_ABS = 1.0f / 65504.0f;   // Below this |1/s| overflows binary16

STRATA_OPT_HD constexpr uint64_t opt_align_up(uint64_t v, uint64_t a) noexcept {
    return a == 0 ? v : ((v + a - 1) / a) * a;
}

// ---------------------------------------------------------------------------
// Manifest "opt_layout" metadata (parsed by StrataFileReader)
// ---------------------------------------------------------------------------
struct StrataOptMetadata {
    bool present = false;
    uint32_t version = 0;
    uint16_t tile_layout_id = TILE_LAYOUT_ROW_MAJOR_16K;
    bool section_align_2m = false;
    bool sxd_is_inv = false;
    bool strp_sorted = false;
    bool slim_aux = false;
    bool lm_head_cs = false;
    bool experts_q4 = false;
    uint32_t swizzled_tensors = 0;
    uint32_t decoded_f32_tensors = 0;
    uint32_t kept_row_major_s8k = 0;
    std::string tile_layout_name;
    std::string lm_head_cs_proxy_tensor;
    std::string lm_head_cs_norms_tensor;
};

// ---------------------------------------------------------------------------
// Exact IEEE-754 binary16 <-> binary32/binary64 conversions
// ---------------------------------------------------------------------------
STRATA_OPT_HD inline float opt_fp16_to_fp32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp5 = (h >> 10) & 0x1Fu;
    const uint32_t man  = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp5 == 0x1Fu) {
        bits = sign | 0x7F800000u | (man << 13);
    } else if (exp5 == 0) {
        if (man == 0) {
            bits = sign;
        } else {
            uint32_t e = 127u - 14u;
            uint32_t m = man;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | (e << 23) | (m << 13);
        }
    } else {
        bits = sign | ((exp5 + 112u) << 23) | (man << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

// IEEE-754 binary32 -> binary16 round-to-nearest-even (exact for normals, subnormals, inf, nan).
STRATA_OPT_HD inline uint16_t opt_fp32_to_fp16_rn(float x) noexcept {
    uint32_t f = 0;
    std::memcpy(&f, &x, sizeof(f));
    const uint32_t sign = (f >> 16) & 0x8000u;
    const uint32_t exp  = (f >> 23) & 0xFFu;
    const uint32_t mant = f & 0x007FFFFFu;

    if (exp == 0xFFu) {
        if (mant == 0) return static_cast<uint16_t>(sign | 0x7C00u);  // Inf
        const uint32_t qnan = (mant >> 13) | 0x0200u;
        return static_cast<uint16_t>(sign | 0x7C00u | (qnan & 0x03FFu));
    }

    const int32_t new_exp = static_cast<int32_t>(exp) - 127 + 15;
    if (new_exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);  // Overflow -> Inf
    }
    if (new_exp <= 0) {
        if (new_exp < -10) return static_cast<uint16_t>(sign);  // Underflow -> +-0
        const uint32_t m = mant | 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - new_exp);  // 14..24
        const uint32_t half = 1u << (shift - 1);
        const uint32_t rem_mask = (1u << shift) - 1u;
        const uint32_t rem = m & rem_mask;
        uint32_t sub = m >> shift;
        if (rem > half || (rem == half && (sub & 1u))) ++sub;
        return static_cast<uint16_t>(sign | sub);
    }

    const uint32_t rem = mant & 0x1FFFu;
    uint32_t h = (static_cast<uint32_t>(new_exp) << 10) | (mant >> 13);
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return static_cast<uint16_t>(sign | h);
}

// IEEE-754 binary64 (non-negative) -> binary16 rounded UP toward +inf.
// Guarantees: static_cast<double>(opt_fp16_to_fp32(ret)) >= x for every finite x >= 0.
STRATA_OPT_HD inline uint16_t opt_fp64_to_fp16_ceil(double x) noexcept {
    if (!(x > 0.0)) {
        return (x == 0.0) ? static_cast<uint16_t>(0x0000u) : static_cast<uint16_t>(0x7C00u);  // NaN -> +inf (safe)
    }
    if (x > static_cast<double>(STRATA_INV_SXD_MAX_MAG)) {
        return static_cast<uint16_t>(0x7C00u);  // +inf (never falsely prunes)
    }
    uint16_t h = opt_fp32_to_fp16_rn(static_cast<float>(x));
    if (h > 0x7C00u) h = 0x7C00u;
    // Positive IEEE-754 binary16 bit patterns [0x0000..0x7C00] are strictly monotonic.
    while (h > 0u && static_cast<double>(opt_fp16_to_fp32(static_cast<uint16_t>(h - 1u))) >= x) {
        --h;
    }
    while (h < 0x7C00u && static_cast<double>(opt_fp16_to_fp32(h)) < x) {
        ++h;
    }
    return h;
}

// Offline reciprocal S_xd -> fp16(1.0f / S_xd) with safe zero/subnormal/overflow clamp.
STRATA_OPT_HD inline uint16_t opt_invert_sxd_fp16(uint16_t sxd_h) noexcept {
    const float s = opt_fp16_to_fp32(sxd_h);
    if (s == 0.0f || !(s == s)) return 0x0000u;  // 0 or NaN -> safe 0.0f
    const float abs_s = s < 0.0f ? -s : s;
    if (abs_s > 1.0e30f) return 0x0000u;         // +-Inf -> 0.0f
    if (abs_s < STRATA_INV_SXD_MIN_ABS) {
        // Tiny subnormal whose reciprocal would overflow binary16: clamp to +-65504.0f
        return s < 0.0f ? static_cast<uint16_t>(0xFBFFu) : static_cast<uint16_t>(0x7BFFu);
    }
    float inv = 1.0f / s;
    if (inv > STRATA_INV_SXD_MAX_MAG) inv = STRATA_INV_SXD_MAX_MAG;
    if (inv < -STRATA_INV_SXD_MAX_MAG) inv = -STRATA_INV_SXD_MAX_MAG;
    return opt_fp32_to_fp16_rn(inv);
}

// ---------------------------------------------------------------------------
// Unified TILE_16x64_W32_SOA layout descriptor (S8K_T16x64, Q8_T16, Q4_T16)
// ---------------------------------------------------------------------------
struct OptTileLayoutInfo {
    OptCodecTag codec = OptCodecTag::None;
    uint32_t M = 0;
    uint32_t K = 0;
    uint32_t m_tiles = 0;         // M / 16
    uint32_t k_tiles = 0;         // K / 64
    uint32_t scale_groups_k = 0;  // K / 64 for S8K_T16x64; K / 256 for Q8_T16 / Q4_T16
    uint64_t scales_offset = 0;
    uint64_t scales_bytes = 0;
    uint64_t shifts_offset = 0;   // Q4_T16 only (4x2b sub-shifts per 256-group), 0 otherwise
    uint64_t shifts_bytes = 0;
    uint64_t weights_offset = 0;  // 128 B aligned
    uint64_t weights_bytes = 0;
    uint64_t total_bytes = 0;     // 128 B aligned
};

STRATA_OPT_HD inline OptTileLayoutInfo opt_tile_layout_info(OptCodecTag codec, uint32_t M, uint32_t K) noexcept {
    OptTileLayoutInfo info{};
    info.codec = codec;
    info.M = M;
    info.K = K;
    if (M == 0 || K == 0 || (M % kOptTileM) != 0 || (K % kOptTileK) != 0) return info;
    info.m_tiles = M / kOptTileM;
    info.k_tiles = K / kOptTileK;
    info.scales_offset = 0;

    if (codec == OptCodecTag::S8K_T16x64) {
        info.scale_groups_k = info.k_tiles;  // 1 fp16 eff_scale per 64 weights
        info.scales_bytes   = static_cast<uint64_t>(info.m_tiles) * info.scale_groups_k * kOptTileM * sizeof(uint16_t);
        info.weights_offset = opt_align_up(info.scales_bytes, STRATA_OPT_TILE_ALIGN);
        info.weights_bytes  = static_cast<uint64_t>(info.m_tiles) * info.k_tiles * kOptTileBytesQ8;
        info.total_bytes    = opt_align_up(info.weights_offset + info.weights_bytes, STRATA_OPT_TILE_ALIGN);
    } else if (codec == OptCodecTag::Q8_T16) {
        if ((K % 256u) != 0) return OptTileLayoutInfo{};
        info.scale_groups_k = K / 256u;
        info.scales_bytes   = static_cast<uint64_t>(info.m_tiles) * info.scale_groups_k * kOptTileM * sizeof(uint16_t);
        info.weights_offset = opt_align_up(info.scales_bytes, STRATA_OPT_TILE_ALIGN);
        info.weights_bytes  = static_cast<uint64_t>(info.m_tiles) * info.k_tiles * kOptTileBytesQ8;
        info.total_bytes    = opt_align_up(info.weights_offset + info.weights_bytes, STRATA_OPT_TILE_ALIGN);
    } else if (codec == OptCodecTag::Q4_T16) {
        if ((K % 256u) != 0) return OptTileLayoutInfo{};
        info.scale_groups_k = K / 256u;
        info.scales_bytes   = static_cast<uint64_t>(info.m_tiles) * info.scale_groups_k * kOptTileM * sizeof(uint16_t);
        info.shifts_offset  = opt_align_up(info.scales_bytes, STRATA_OPT_SCALE_ALIGN);
        info.shifts_bytes   = static_cast<uint64_t>(info.m_tiles) * info.scale_groups_k * kOptTileM * sizeof(uint8_t);
        info.weights_offset = opt_align_up(info.shifts_offset + info.shifts_bytes, STRATA_OPT_TILE_ALIGN);
        info.weights_bytes  = static_cast<uint64_t>(info.m_tiles) * info.k_tiles * kOptTileBytesQ4;
        info.total_bytes    = opt_align_up(info.weights_offset + info.weights_bytes, STRATA_OPT_TILE_ALIGN);
    }
    return info;
}

// Element indexing inside TILE_16x64_W32_SOA (S8K_T16x64):
//   scales_u16[opt_s8k_tile_scale_index(m, k, K)]     -> fp16 eff_scale for (row m, 64-group k/64)
//   weights_i8[opt_s8k_tile_weight_offset(m, k, K)]   -> exact int8 weight q[m, k]
//   weights_i8 + opt_wmma_a_frag_byte_offset(tm, tk, s, lane, K) -> uint4 A-fragment for gfx1103 Wave32 WMMA!
STRATA_OPT_HD inline uint64_t opt_s8k_tile_scale_index(uint32_t m, uint32_t k, uint32_t K) noexcept {
    const uint64_t tm = m >> 4;
    const uint64_t r  = m & 15u;
    const uint64_t tk = k >> 6;
    const uint64_t kt = K >> 6;
    return (tm * kt + tk) * 16ull + r;
}

STRATA_OPT_HD inline uint64_t opt_s8k_tile_weight_offset(uint32_t m, uint32_t k, uint32_t K) noexcept {
    const uint64_t tm = m >> 4;
    const uint64_t r  = m & 15u;
    const uint64_t tk = k >> 6;
    const uint64_t kt = K >> 6;
    const uint64_t s  = (k >> 4) & 3u;
    const uint64_t c  = k & 15u;
    return (tm * kt + tk) * 1024ull + s * 256ull + r * 16ull + c;
}

STRATA_OPT_HD inline uint64_t opt_wmma_a_frag_byte_offset(uint32_t tm, uint32_t tk, uint32_t subtile_s, uint32_t lane, uint32_t K) noexcept {
    const uint64_t kt = K >> 6;
    return (static_cast<uint64_t>(tm) * kt + tk) * 1024ull + static_cast<uint64_t>(subtile_s) * 256ull + static_cast<uint64_t>(lane & 15u) * 16ull;
}

// ---------------------------------------------------------------------------
// Reference S8_K <-> TILE_16x64_W32_SOA encode / decode / dot / verify helpers
// ---------------------------------------------------------------------------

// Stream-encode one 16-row stripe (1 M-tile) of row-major S8_K into SoA fp16 scales + 16x64 pre-swizzled int8 tiles.
//   src_s8k_16rows : 16 * (K / 256) * 262 bytes
//   dst_scales     : (K / 64) * 16 uint16_t values (one tm slice of scales[M/16][K/64][16])
//   dst_weights    : (K / 64) * 1024 int8_t values (one tm slice of weights[M/16][K/64][4][16][16])
inline void encode_s8k_tile_stripe_16rows(const uint8_t* src_s8k_16rows,
                                          uint32_t K,
                                          uint16_t* dst_scales,
                                          int8_t* dst_weights) noexcept {
    const uint32_t nsb = K / kOptS8kSbWeights;
    const size_t row_bytes = static_cast<size_t>(nsb) * kOptS8kSbBytes;

    for (uint32_t r = 0; r < kOptTileM; ++r) {
        const uint8_t* row_ptr = src_s8k_16rows + static_cast<size_t>(r) * row_bytes;
        for (uint32_t sb = 0; sb < nsb; ++sb) {
            const uint8_t* blk = row_ptr + static_cast<size_t>(sb) * kOptS8kSbBytes;
            uint16_t d_u16 = 0;
            std::memcpy(&d_u16, blk, 2);
            const float d_f32 = opt_fp16_to_fp32(d_u16);
            const uint8_t* q_src = blk + kOptS8kSbHeader;

            for (uint32_t g = 0; g < 4; ++g) {
                const uint32_t tk = sb * 4u + g;
                const float eff = d_f32 * (static_cast<float>(blk[2 + g]) / 255.0f);
                dst_scales[static_cast<size_t>(tk) * kOptTileM + r] = opt_fp32_to_fp16_rn(eff);

                const uint8_t* g_src = q_src + g * 64u;
                int8_t* tile_dst = dst_weights + static_cast<size_t>(tk) * kOptTileBytesQ8;
                for (uint32_t s = 0; s < kOptSubtilesPerK; ++s) {
                    std::memcpy(tile_dst + s * 256u + r * 16u, g_src + s * 16u, 16u);
                }
            }
        }
    }
}

// Whole-matrix reference encoder (S8_K -> TILE_16x64_W32_SOA). dst must be >= opt_tile_layout_info(S8K_T16x64, M, K).total_bytes.
inline bool encode_s8k_to_tile16x64(const uint8_t* src_s8k, uint32_t M, uint32_t K, uint8_t* dst) noexcept {
    if ((M % kOptTileM) != 0 || (K % kOptS8kSbWeights) != 0) return false;
    const OptTileLayoutInfo info = opt_tile_layout_info(OptCodecTag::S8K_T16x64, M, K);
    if (info.total_bytes == 0) return false;
    // Zero any alignment gap between scales and weights (zero for K % 256 == 0, still safe)
    if (info.weights_offset > info.scales_bytes) {
        std::memset(dst + info.scales_bytes, 0, static_cast<size_t>(info.weights_offset - info.scales_bytes));
    }
    const uint64_t tail_start = info.weights_offset + info.weights_bytes;
    if (info.total_bytes > tail_start) {
        std::memset(dst + tail_start, 0, static_cast<size_t>(info.total_bytes - tail_start));
    }

    const size_t stripe_src_bytes = static_cast<size_t>(kOptTileM) * (K / kOptS8kSbWeights) * kOptS8kSbBytes;
    const size_t stripe_scales_u16 = static_cast<size_t>(info.k_tiles) * kOptTileM;
    const size_t stripe_weights_b  = static_cast<size_t>(info.k_tiles) * kOptTileBytesQ8;
    uint16_t* scales_base = reinterpret_cast<uint16_t*>(dst + info.scales_offset);
    int8_t*   weights_base = reinterpret_cast<int8_t*>(dst + info.weights_offset);

    for (uint32_t tm = 0; tm < info.m_tiles; ++tm) {
        encode_s8k_tile_stripe_16rows(src_s8k + static_cast<size_t>(tm) * stripe_src_bytes,
                                      K,
                                      scales_base + static_cast<size_t>(tm) * stripe_scales_u16,
                                      weights_base + static_cast<size_t>(tm) * stripe_weights_b);
    }
    return true;
}

// Reference decode of one row of original S8_K to float32.
// If quantize_scale_fp16 is true, evaluates using fp16-rounded eff_scale (matching TILE_16x64_W32_SOA exactly).
inline void decode_s8k_row(const uint8_t* row_s8k, uint32_t K, float* out_f32, bool quantize_scale_fp16 = false) noexcept {
    const uint32_t nsb = K / kOptS8kSbWeights;
    for (uint32_t sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = row_s8k + static_cast<size_t>(sb) * kOptS8kSbBytes;
        uint16_t d_u16 = 0;
        std::memcpy(&d_u16, blk, 2);
        const float d_f32 = opt_fp16_to_fp32(d_u16);
        const int8_t* qs = reinterpret_cast<const int8_t*>(blk + kOptS8kSbHeader);
        for (uint32_t g = 0; g < 4; ++g) {
            float eff = d_f32 * (static_cast<float>(blk[2 + g]) / 255.0f);
            if (quantize_scale_fp16) eff = opt_fp16_to_fp32(opt_fp32_to_fp16_rn(eff));
            float* dst = out_f32 + static_cast<size_t>(sb) * 256u + g * 64u;
            const int8_t* qg = qs + g * 64u;
            for (uint32_t j = 0; j < 64u; ++j) dst[j] = eff * static_cast<float>(qg[j]);
        }
    }
}

// Reference decode of one row of TILE_16x64_W32_SOA (S8K_T16x64) to float32.
inline void decode_tile16x64_row(const uint8_t* base, uint32_t M, uint32_t K, uint32_t row, float* out_f32) noexcept {
    const OptTileLayoutInfo info = opt_tile_layout_info(OptCodecTag::S8K_T16x64, M, K);
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(base + info.scales_offset);
    const int8_t*   weights = reinterpret_cast<const int8_t*>(base + info.weights_offset);
    const uint32_t tm = row >> 4;
    const uint32_t r  = row & 15u;
    for (uint32_t tk = 0; tk < info.k_tiles; ++tk) {
        const float eff = opt_fp16_to_fp32(scales[(static_cast<size_t>(tm) * info.k_tiles + tk) * kOptTileM + r]);
        const int8_t* tile = weights + (static_cast<size_t>(tm) * info.k_tiles + tk) * kOptTileBytesQ8;
        float* dst = out_f32 + static_cast<size_t>(tk) * 64u;
        for (uint32_t s = 0; s < kOptSubtilesPerK; ++s) {
            const int8_t* sub = tile + s * 256u + r * 16u;
            for (uint32_t c = 0; c < 16u; ++c) {
                dst[s * 16u + c] = eff * static_cast<float>(sub[c]);
            }
        }
    }
}

// Reference float dot product of one S8_K row with float x[K].
inline float dot_s8k_row(const uint8_t* row_s8k, uint32_t K, const float* x) noexcept {
    const uint32_t nsb = K / kOptS8kSbWeights;
    float sum = 0.0f;
    for (uint32_t sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = row_s8k + static_cast<size_t>(sb) * kOptS8kSbBytes;
        uint16_t d_u16 = 0;
        std::memcpy(&d_u16, blk, 2);
        const float d_f32 = opt_fp16_to_fp32(d_u16);
        const int8_t* qs = reinterpret_cast<const int8_t*>(blk + kOptS8kSbHeader);
        for (uint32_t g = 0; g < 4; ++g) {
            const float eff = d_f32 * (static_cast<float>(blk[2 + g]) / 255.0f);
            const int8_t* qg = qs + g * 64u;
            const float* xg = x + static_cast<size_t>(sb) * 256u + g * 64u;
            float acc = 0.0f;
            for (uint32_t j = 0; j < 64u; ++j) acc += static_cast<float>(qg[j]) * xg[j];
            sum += eff * acc;
        }
    }
    return sum;
}

// Reference float dot product of one TILE_16x64_W32_SOA (S8K_T16x64) row with float x[K].
inline float dot_tile16x64_row(const uint8_t* base, uint32_t M, uint32_t K, uint32_t row, const float* x) noexcept {
    const OptTileLayoutInfo info = opt_tile_layout_info(OptCodecTag::S8K_T16x64, M, K);
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(base + info.scales_offset);
    const int8_t*   weights = reinterpret_cast<const int8_t*>(base + info.weights_offset);
    const uint32_t tm = row >> 4;
    const uint32_t r  = row & 15u;
    float sum = 0.0f;
    for (uint32_t tk = 0; tk < info.k_tiles; ++tk) {
        const float eff = opt_fp16_to_fp32(scales[(static_cast<size_t>(tm) * info.k_tiles + tk) * kOptTileM + r]);
        const int8_t* tile = weights + (static_cast<size_t>(tm) * info.k_tiles + tk) * kOptTileBytesQ8;
        const float* xg = x + static_cast<size_t>(tk) * 64u;
        float acc = 0.0f;
        for (uint32_t s = 0; s < kOptSubtilesPerK; ++s) {
            const int8_t* sub = tile + s * 256u + r * 16u;
            for (uint32_t c = 0; c < 16u; ++c) acc += static_cast<float>(sub[c]) * xg[s * 16u + c];
        }
        sum += eff * acc;
    }
    return sum;
}

// Verify bit-exact int8 weights and FP16 scale parity between one S8_K row and its TILE_16x64_W32_SOA encoding.
struct S8kRowVerifyResult {
    uint32_t int8_mismatches = 0;
    float max_scale_abs_err = 0.0f;
    float max_scale_rel_err = 0.0f;
};

inline S8kRowVerifyResult verify_s8k_row_vs_tile16x64(const uint8_t* row_s8k,
                                                      const uint8_t* tile_base,
                                                      uint32_t M,
                                                      uint32_t K,
                                                      uint32_t row) noexcept {
    S8kRowVerifyResult res{};
    const OptTileLayoutInfo info = opt_tile_layout_info(OptCodecTag::S8K_T16x64, M, K);
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(tile_base + info.scales_offset);
    const int8_t*   weights = reinterpret_cast<const int8_t*>(tile_base + info.weights_offset);
    const uint32_t nsb = K / kOptS8kSbWeights;
    const uint32_t tm = row >> 4;
    const uint32_t r  = row & 15u;

    for (uint32_t sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = row_s8k + static_cast<size_t>(sb) * kOptS8kSbBytes;
        uint16_t d_u16 = 0;
        std::memcpy(&d_u16, blk, 2);
        const float d_f32 = opt_fp16_to_fp32(d_u16);
        const int8_t* qs = reinterpret_cast<const int8_t*>(blk + kOptS8kSbHeader);

        for (uint32_t g = 0; g < 4; ++g) {
            const uint32_t tk = sb * 4u + g;
            const float eff_ref = d_f32 * (static_cast<float>(blk[2 + g]) / 255.0f);
            const float eff_got = opt_fp16_to_fp32(scales[(static_cast<size_t>(tm) * info.k_tiles + tk) * kOptTileM + r]);
            const float ae = std::fabs(eff_ref - eff_got);
            if (ae > res.max_scale_abs_err) res.max_scale_abs_err = ae;
            if (std::fabs(eff_ref) > 1e-12f) {
                const float re = ae / std::fabs(eff_ref);
                if (re > res.max_scale_rel_err) res.max_scale_rel_err = re;
            }
            const int8_t* tile = weights + (static_cast<size_t>(tm) * info.k_tiles + tk) * kOptTileBytesQ8;
            for (uint32_t s = 0; s < kOptSubtilesPerK; ++s) {
                const int8_t* sub = tile + s * 256u + r * 16u;
                const int8_t* ref = qs + g * 64u + s * 16u;
                for (uint32_t c = 0; c < 16u; ++c) {
                    if (sub[c] != ref[c]) ++res.int8_mismatches;
                }
            }
        }
    }
    return res;
}

// ---------------------------------------------------------------------------
// lm_head Exact Lossless Cauchy-Schwarz Pruning Metadata (Section 2)
// ---------------------------------------------------------------------------
// Binary format of "lm_head_cs_q4_proxy":
//   Offset 0..63               : LmHeadCsProxyHeader (64 B, magic "LMCS", version 1)
//   Offset scales_offset (64)  : fp16 scales[V_pad / 16][D / 256][16] (1 fp16 scale per 256 weights)
//   Offset weights_offset      : 128 B aligned packed Q4 tiles[V_pad / 16][D / 64][4][16][8] (512 B/tile)
//     Inside each 16x16 sub-tile (128 B = 1 cache line):
//       Row r in 0..15 occupies 8 bytes (uint2):
//         byte b in 0..7 holds:
//           low  nibble (bits 0..3) = u4(k_sub = b)     = q + 8  (q in [-7, +7], u4 in [1, 15])
//           high nibble (bits 4..7) = u4(k_sub = b + 8) = q + 8  (q in [-7, +7], u4 in [1, 15])
//       Reconstructed proxy weight: w_hat = fp16_to_fp32(scale) * static_cast<float>(static_cast<int>(u4) - 8)
//
// Binary format of "lm_head_cs_err_norms_fp16":
//   V x uint16_t (248,320 x 2 B = 496,640 B = 485 KiB):
//     e_i = opt_fp64_to_fp16_ceil(||w_i - w_hat_i||_2 * (1 + 1e-5) + 1e-6 * ||w_i||_2)
//     Guaranteed exact upper bound: dot(w_hat_i, x) + fp16_to_fp32(e_i) * ||x||_2 >= dot(w_i, x).
struct LmHeadCsProxyHeader {
    char     magic[4];       // "LMCS"
    uint32_t version;        // 1
    uint32_t vocab_size;     // V (e.g. 248320)
    uint32_t hidden_size;    // D (e.g. 2048, multiple of 256)
    uint32_t vocab_padded;   // align_up(V, 16)
    uint32_t group_size;     // 256
    uint32_t tile_layout_id; // TILE_LAYOUT_16x64_W32_SOA (2)
    uint32_t flags;          // bit 0: built against fp16 eff_scale (S8_K_T16), else raw S8_K fp32 eff_scale
    uint64_t scales_offset;  // 64
    uint64_t weights_offset; // align_up(64 + scales_bytes, 128)
    uint64_t total_bytes;    // align_up(weights_offset + weights_bytes, 128)
    uint64_t reserved;       // 0
};
static_assert(sizeof(LmHeadCsProxyHeader) == 64, "LmHeadCsProxyHeader must be 64 B");

constexpr uint32_t LM_HEAD_CS_FLAG_FP16_EFF_SCALE = (1u << 0);

STRATA_OPT_HD inline LmHeadCsProxyHeader make_lm_head_cs_header(uint32_t V, uint32_t D, bool fp16_eff_scale) noexcept {
    LmHeadCsProxyHeader h{};
    h.magic[0] = 'L'; h.magic[1] = 'M'; h.magic[2] = 'C'; h.magic[3] = 'S';
    h.version = 1u;
    h.vocab_size = V;
    h.hidden_size = D;
    h.vocab_padded = static_cast<uint32_t>(opt_align_up(V, kOptTileM));
    h.group_size = 256u;
    h.tile_layout_id = TILE_LAYOUT_16x64_W32_SOA;
    h.flags = fp16_eff_scale ? LM_HEAD_CS_FLAG_FP16_EFF_SCALE : 0u;
    h.scales_offset = sizeof(LmHeadCsProxyHeader);
    const uint64_t m_tiles = h.vocab_padded / kOptTileM;
    const uint64_t nsb = D / 256u;
    const uint64_t kt = D / kOptTileK;
    const uint64_t scales_bytes = m_tiles * nsb * kOptTileM * sizeof(uint16_t);
    h.weights_offset = opt_align_up(h.scales_offset + scales_bytes, STRATA_OPT_TILE_ALIGN);
    const uint64_t weights_bytes = m_tiles * kt * kOptTileBytesQ4;
    h.total_bytes = opt_align_up(h.weights_offset + weights_bytes, STRATA_OPT_TILE_ALIGN);
    h.reserved = 0;
    return h;
}

inline bool validate_lm_head_cs_header(const LmHeadCsProxyHeader& h, uint64_t blob_bytes) noexcept {
    if (std::memcmp(h.magic, "LMCS", 4) != 0) return false;
    if (h.version != 1u || h.vocab_size == 0 || h.hidden_size == 0) return false;
    if ((h.hidden_size % 256u) != 0 || h.group_size != 256u) return false;
    const LmHeadCsProxyHeader exp = make_lm_head_cs_header(h.vocab_size, h.hidden_size, (h.flags & LM_HEAD_CS_FLAG_FP16_EFF_SCALE) != 0);
    return h.vocab_padded == exp.vocab_padded &&
           h.scales_offset == exp.scales_offset &&
           h.weights_offset == exp.weights_offset &&
           h.total_bytes == exp.total_bytes &&
           blob_bytes >= h.total_bytes;
}

// Quantize one 16-row (or partial tail `valid_rows <= 16`) stripe of exact lm_head float weights into:
//   - dst_scales    : (D / 256) * 16 fp16 scales (optional; pass nullptr if only emitting weights with precomputed scales)
//   - dst_weights   : (D / 64) * 512 bytes packed Q4 tiles (optional; pass nullptr in Pass 1 to compute only scales+norms)
//   - dst_err_norms : valid_rows fp16 upper-bound residual L2 norms (optional; pass nullptr in Pass 2)
//   - src_rows_f32  : valid_rows * D floats (decoded from the exact stored lm_head representation)
inline void encode_lm_head_cs_stripe_16rows(const float* src_rows_f32,
                                            uint32_t valid_rows,
                                            uint32_t D,
                                            uint16_t* dst_scales,
                                            uint8_t* dst_weights,
                                            uint16_t* dst_err_norms) noexcept {
    const uint32_t nsb = D / 256u;
    const uint32_t kt  = D / kOptTileK;

    if (dst_scales) {
        std::memset(dst_scales, 0, static_cast<size_t>(nsb) * kOptTileM * sizeof(uint16_t));
    }
    if (dst_weights) {
        // Fill padded inactive rows with zero (u4 = 8 => q = 0 -> byte 0x88)
        std::memset(dst_weights, 0x88, static_cast<size_t>(kt) * kOptTileBytesQ4);
    }

    for (uint32_t r = 0; r < valid_rows; ++r) {
        const float* w = src_rows_f32 + static_cast<size_t>(r) * D;
        double err_sq = 0.0;
        double w_sq   = 0.0;

        for (uint32_t sb = 0; sb < nsb; ++sb) {
            const float* w_sb = w + static_cast<size_t>(sb) * 256u;
            float amax = 0.0f;
            for (uint32_t j = 0; j < 256u; ++j) {
                const float av = std::fabs(w_sb[j]);
                if (av > amax) amax = av;
            }
            const uint16_t sc_h = (amax > 0.0f) ? opt_fp32_to_fp16_rn(amax / 7.0f) : 0x0000u;
            const float sc_f = opt_fp16_to_fp32(sc_h);
            const float inv_sc = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;

            if (dst_scales) {
                dst_scales[static_cast<size_t>(sb) * kOptTileM + r] = sc_h;
            }

            // Process 4 x 64-element k-tiles within this 256-weight super-block
            for (uint32_t g = 0; g < 4u; ++g) {
                const uint32_t tk = sb * 4u + g;
                uint8_t* tile_dst = dst_weights ? (dst_weights + static_cast<size_t>(tk) * kOptTileBytesQ4) : nullptr;
                for (uint32_t s = 0; s < kOptSubtilesPerK; ++s) {
                    const float* w_sub = w_sb + g * 64u + s * 16u;
                    uint8_t* row_dst = tile_dst ? (tile_dst + s * 128u + r * 8u) : nullptr;
                    for (uint32_t b = 0; b < 8u; ++b) {
                        const float w0 = w_sub[b];
                        const float w1 = w_sub[b + 8u];
                        int q0 = (inv_sc > 0.0f) ? static_cast<int>(std::lrintf(w0 * inv_sc)) : 0;
                        int q1 = (inv_sc > 0.0f) ? static_cast<int>(std::lrintf(w1 * inv_sc)) : 0;
                        if (q0 < -7) q0 = -7; else if (q0 > 7) q0 = 7;
                        if (q1 < -7) q1 = -7; else if (q1 > 7) q1 = 7;
                        if (row_dst) {
                            const uint8_t lo = static_cast<uint8_t>(q0 + 8);
                            const uint8_t hi = static_cast<uint8_t>(q1 + 8);
                            row_dst[b] = static_cast<uint8_t>((lo & 0x0Fu) | ((hi & 0x0Fu) << 4));
                        }
                        if (dst_err_norms) {
                            const double wh0 = static_cast<double>(sc_f) * static_cast<double>(q0);
                            const double wh1 = static_cast<double>(sc_f) * static_cast<double>(q1);
                            const double d0 = static_cast<double>(w0) - wh0;
                            const double d1 = static_cast<double>(w1) - wh1;
                            err_sq += d0 * d0 + d1 * d1;
                            w_sq   += static_cast<double>(w0) * static_cast<double>(w0) +
                                      static_cast<double>(w1) * static_cast<double>(w1);
                        }
                    }
                }
            }
        }

        if (dst_err_norms) {
            // Add tiny FP32 dot-product summation slack (1e-5 relative + 1e-6 * ||w||_2) BEFORE ceiling to FP16
            // so dot_f32(w_hat, x) + fp16_to_fp32(e_i) * ||x||_2 >= dot_f32(w, x) holds with ZERO false prunes
            // even across different FP32 accumulation orders or zero-residual rows.
            const double e_exact = std::sqrt(err_sq);
            const double w_norm  = std::sqrt(w_sq);
            const double e_safe  = e_exact * (1.0 + 1e-5) + 1e-6 * w_norm;
            dst_err_norms[r] = opt_fp64_to_fp16_ceil(e_safe);
        }
    }
}

// Reference float dot product of one row of lm_head_cs_q4_proxy with float x[D].
inline float dot_lm_head_cs_proxy_row(const uint8_t* proxy_base, uint32_t row, const float* x) noexcept {
    LmHeadCsProxyHeader h{};
    std::memcpy(&h, proxy_base, sizeof(h));
    const uint32_t D   = h.hidden_size;
    const uint32_t nsb = D / 256u;
    const uint32_t kt  = D / kOptTileK;
    const uint32_t tm  = row >> 4;
    const uint32_t r   = row & 15u;

    const uint16_t* scales = reinterpret_cast<const uint16_t*>(proxy_base + h.scales_offset);
    const uint8_t*  weights = proxy_base + h.weights_offset;

    float sum = 0.0f;
    for (uint32_t sb = 0; sb < nsb; ++sb) {
        const float sc = opt_fp16_to_fp32(scales[(static_cast<size_t>(tm) * nsb + sb) * kOptTileM + r]);
        float sb_acc = 0.0f;
        for (uint32_t g = 0; g < 4u; ++g) {
            const uint32_t tk = sb * 4u + g;
            const uint8_t* tile = weights + (static_cast<size_t>(tm) * kt + tk) * kOptTileBytesQ4;
            for (uint32_t s = 0; s < kOptSubtilesPerK; ++s) {
                const uint8_t* row_p = tile + s * 128u + r * 8u;
                const float*   x_sub = x + static_cast<size_t>(sb) * 256u + g * 64u + s * 16u;
                for (uint32_t b = 0; b < 8u; ++b) {
                    const uint8_t pk = row_p[b];
                    const int q0 = static_cast<int>(pk & 0x0Fu) - 8;
                    const int q1 = static_cast<int>(pk >> 4) - 8;
                    sb_acc += static_cast<float>(q0) * x_sub[b] + static_cast<float>(q1) * x_sub[b + 8u];
                }
            }
        }
        sum += sc * sb_acc;
    }
    return sum;
}

// Exact lossless Cauchy-Schwarz upper bound on dot(w_row, x):
//   ub = dot(w_hat_row, x) + e_row * ||x||_2 >= dot(w_row, x)
inline float lm_head_cs_upper_bound(const uint8_t* proxy_base,
                                    const uint16_t* err_norms_fp16,
                                    uint32_t row,
                                    const float* x,
                                    float x_l2_norm) noexcept {
    const float coarse = dot_lm_head_cs_proxy_row(proxy_base, row, x);
    const float err_norm = opt_fp16_to_fp32(err_norms_fp16[row]);
    return coarse + err_norm * x_l2_norm;
}

// ---------------------------------------------------------------------------
// S_K (S4_K / S5_K / S6_K / S8_K) super-block decode & MSE-optimal -> S4_K re-quantizer
// Used by tools/strata_repack --experts-q4 (Balanced-v3 -> uniform S4_K in FWHT-128 domain).
// Exact bit-packing match with engine/src/quant/sk_codecs.cpp.
// ---------------------------------------------------------------------------
constexpr int kOptSkCodeS4K = 4;
constexpr int kOptSkCodeS5K = 5;
constexpr int kOptSkCodeS6K = 6;
constexpr int kOptSkCodeS8K = 8;

inline bool decode_sk_sb_f32(const uint8_t* blk, int code, float out[256]) noexcept {
    uint16_t d_bits = 0;
    std::memcpy(&d_bits, blk, 2);
    const float D = opt_fp16_to_fp32(d_bits);
    const uint8_t* u = blk + 2;
    const uint8_t* pl = blk + 6;

    if (code == kOptSkCodeS8K) {
        const int8_t* q = reinterpret_cast<const int8_t*>(pl);
        for (int g = 0; g < 4; ++g) {
            const float eff = D * (static_cast<float>(u[g]) / 255.0f);
            for (int i = 0; i < 64; ++i) out[g * 64 + i] = static_cast<float>(q[g * 64 + i]) * eff;
        }
        return true;
    }

    uint8_t q[256];
    float half = 0.0f;
    if (code == kOptSkCodeS4K) {
        half = 7.5f;
        for (int i = 0; i < 128; ++i) {
            const uint8_t b = pl[i];
            q[2 * i + 0] = b & 0x0Fu;
            q[2 * i + 1] = (b >> 4) & 0x0Fu;
        }
    } else if (code == kOptSkCodeS5K) {
        half = 15.5f;
        const uint8_t* p_hi = pl + 128;
        for (int i = 0; i < 128; ++i) {
            const uint8_t b = pl[i];
            q[2 * i + 0] = b & 0x0Fu;
            q[2 * i + 1] = (b >> 4) & 0x0Fu;
        }
        for (int i = 0; i < 32; ++i) {
            const uint8_t h = p_hi[i];
            for (int b = 0; b < 8; ++b) q[8 * i + b] |= static_cast<uint8_t>(((h >> b) & 1u) << 4);
        }
    } else if (code == kOptSkCodeS6K) {
        half = 31.5f;
        const uint8_t* p_hi = pl + 128;
        for (int i = 0; i < 128; ++i) {
            const uint8_t b = pl[i];
            q[2 * i + 0] = b & 0x0Fu;
            q[2 * i + 1] = (b >> 4) & 0x0Fu;
        }
        for (int i = 0; i < 64; ++i) {
            const uint8_t h = p_hi[i];
            q[4 * i + 0] |= static_cast<uint8_t>((h & 0x03u) << 4);
            q[4 * i + 1] |= static_cast<uint8_t>(((h >> 2) & 0x03u) << 4);
            q[4 * i + 2] |= static_cast<uint8_t>(((h >> 4) & 0x03u) << 4);
            q[4 * i + 3] |= static_cast<uint8_t>(((h >> 6) & 0x03u) << 4);
        }
    } else {
        return false;
    }

    for (int g = 0; g < 4; ++g) {
        const float eff = D * (static_cast<float>(u[g]) / 255.0f);
        for (int i = 0; i < 64; ++i) {
            out[g * 64 + i] = (static_cast<float>(q[g * 64 + i]) - half) * eff;
        }
    }
    return true;
}

// Per-64-group MSE-optimal S4_K encoder for a 256-weight super-block (zero retraining, FWHT-128 domain).
// Tests clipped initial scales + 2 Lloyd-Max least-squares scale iterations per 64-group, then fits fp16 D + u[4].
inline void quantize_sb_f32_to_s4k_mse(const float w[256], uint8_t out_s4k[134]) noexcept {
    static constexpr float kClipRatios[5] = {1.00f, 0.94f, 0.88f, 0.82f, 0.76f};
    float best_sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float max_sc = 0.0f;

    for (int g = 0; g < 4; ++g) {
        const float* wg = w + g * 64;
        float amax = 0.0f;
        for (int i = 0; i < 64; ++i) {
            const float av = std::fabs(wg[i]);
            if (av > amax) amax = av;
        }
        if (!(amax > 0.0f)) {
            best_sc[g] = 0.0f;
            continue;
        }
        float g_best_s = amax / 7.5f;
        double g_best_mse = 1.0e300;
        for (int ci = 0; ci < 5; ++ci) {
            float s = (amax / 7.5f) * kClipRatios[ci];
            if (!(s > 0.0f)) continue;
            for (int it = 0; it < 2; ++it) {
                const float inv_s = 1.0f / s;
                double num = 0.0, den = 0.0;
                for (int i = 0; i < 64; ++i) {
                    int b = static_cast<int>(std::floor(wg[i] * inv_s + 8.0f));
                    if (b < 0) b = 0; else if (b > 15) b = 15;
                    const double c = static_cast<double>(b) - 7.5;
                    num += static_cast<double>(wg[i]) * c;
                    den += c * c;
                }
                if (den > 0.0 && num > 0.0) s = static_cast<float>(num / den);
            }
            const float inv_s = 1.0f / s;
            double mse = 0.0;
            for (int i = 0; i < 64; ++i) {
                int b = static_cast<int>(std::floor(wg[i] * inv_s + 8.0f));
                if (b < 0) b = 0; else if (b > 15) b = 15;
                const double diff = static_cast<double>(wg[i]) - static_cast<double>(s) * (static_cast<double>(b) - 7.5);
                mse += diff * diff;
            }
            if (mse < g_best_mse) {
                g_best_mse = mse;
                g_best_s = s;
            }
        }
        best_sc[g] = g_best_s;
        if (g_best_s > max_sc) max_sc = g_best_s;
    }

    const uint16_t d_h = (max_sc > 0.0f) ? opt_fp32_to_fp16_rn(max_sc) : 0x0000u;
    const float D = opt_fp16_to_fp32(d_h);
    std::memcpy(out_s4k, &d_h, 2);

    uint8_t* pl = out_s4k + 6;
    for (int g = 0; g < 4; ++g) {
        uint8_t ug = 0;
        if (D > 0.0f && best_sc[g] > 0.0f) {
            int ui = static_cast<int>(std::lrintf((best_sc[g] / D) * 255.0f));
            if (ui < 1) ui = 1;
            if (ui > 255) ui = 255;
            ug = static_cast<uint8_t>(ui);
        }
        out_s4k[2 + g] = ug;
        const float eff = D * (static_cast<float>(ug) / 255.0f);
        const float inv = (eff > 0.0f) ? (1.0f / eff) : 0.0f;
        const float* wg = w + g * 64;
        uint8_t* pg = pl + g * 32;
        for (int i = 0; i < 32; ++i) {
            int b0 = (inv > 0.0f) ? static_cast<int>(std::floor(wg[2 * i + 0] * inv + 8.0f)) : 8;
            int b1 = (inv > 0.0f) ? static_cast<int>(std::floor(wg[2 * i + 1] * inv + 8.0f)) : 8;
            if (b0 < 0) b0 = 0; else if (b0 > 15) b0 = 15;
            if (b1 < 0) b1 = 0; else if (b1 > 15) b1 = 15;
            pg[i] = static_cast<uint8_t>((b0 & 0x0Fu) | ((b1 & 0x0Fu) << 4));
        }
    }
}

// Re-quantize one super-block from S5_K/S6_K/S8_K to S4_K (leaves S4_K bit-exact untouched).
inline bool requantize_sk_sb_to_s4k_mse(const uint8_t* src_sb, int src_code, uint8_t out_s4k[134]) noexcept {
    if (src_code == kOptSkCodeS4K) {
        std::memcpy(out_s4k, src_sb, 134);
        return true;
    }
    if (src_code != kOptSkCodeS5K && src_code != kOptSkCodeS6K && src_code != kOptSkCodeS8K) {
        return false;
    }
    float w[256];
    if (!decode_sk_sb_f32(src_sb, src_code, w)) return false;
    quantize_sb_f32_to_s4k_mse(w, out_s4k);
    return true;
}

// ---------------------------------------------------------------------------
// Selection predicates (shared between repacker, tests, and engine)
// ---------------------------------------------------------------------------
inline bool is_embed_tokens_name(const std::string& name) noexcept {
    return name.find("embed_tokens") != std::string::npos;
}

inline bool is_lm_head_name(const std::string& name) noexcept {
    return name == "lm_head.weight" || name == "model.lm_head.weight";
}

// Eligible for lossless S8_K -> S8_K_T16 (TILE_16x64_W32_SOA) swizzling:
//   - format == "S8_K"
//   - 2D shape [M, K] with M % 16 == 0 and K % 256 == 0
//   - NOT embed_tokens (kept row-major S8_K for O_DIRECT random disk row reads!)
//   - NOT host_ddr5_pinned residency
inline bool is_swizzle_eligible_s8k(const std::string& name,
                                    const std::string& format,
                                    const std::vector<int64_t>& shape,
                                    const std::string& residency = std::string()) noexcept {
    if (format != kOptFmtS8K) return false;
    if (is_embed_tokens_name(name)) return false;
    if (residency == "host_ddr5_pinned") return false;
    if (shape.size() != 2) return false;
    if (shape[0] <= 0 || shape[1] <= 0) return false;
    if ((shape[0] % kOptTileM) != 0) return false;
    if ((shape[1] % kOptS8kSbWeights) != 0) return false;
    return true;
}

// Eligible for lossless S8_K -> exact F32 decode so zero non-embed_tokens S8_K tensors remain:
//   - format == "S8_K"
//   - NOT embed_tokens and NOT host_ddr5_pinned residency (embed_tokens stays row-major S8_K for O_DIRECT)
//   - NOT swizzle-eligible (M % 16 == 0, K % 256 == 0 -> goes to S8_K_T16 instead)
//   - Total element count > 0 and divisible by 256 (valid S8_K super-block count)
inline bool is_f32_decode_eligible_s8k(const std::string& name,
                                       const std::string& format,
                                       const std::vector<int64_t>& shape,
                                       const std::string& residency = std::string()) noexcept {
    if (format != kOptFmtS8K) return false;
    if (is_embed_tokens_name(name)) return false;
    if (residency == "host_ddr5_pinned") return false;
    if (is_swizzle_eligible_s8k(name, format, shape, residency)) return false;
    if (shape.empty()) return false;
    uint64_t numel = 1;
    for (int64_t d : shape) {
        if (d <= 0) return false;
        if (numel > (UINT64_MAX / static_cast<uint64_t>(d))) return false;
        numel *= static_cast<uint64_t>(d);
    }
    return (numel % kOptS8kSbWeights) == 0;
}

// High-ROI Section 2 entries retained under --slim-aux.
// Drops dead lookahead tables (alpha_stream_bf16, hc_lookahead_k2/k4/k6_s8k),
// redundant 67 MiB high-ID non-ASCII skewed screen head (dfly_screen_head_s4k), and optional PLE hot seed.
inline bool is_sec2_retained_under_slim_aux(const std::string& name) noexcept {
    if (name == "embed_lookahead_L0_L5_s8k" || name.rfind("embed_lookahead_L0_L5", 0) == 0) return true;
    if (name == "top64k_screen_ids_i32" || name == "top64k_freq_ids") return true;
    if (name == "sq.expert_profile_strp" || name == "sq.e8p_tables") return true;
    if (name == kSec2LmHeadCsProxy || name == kSec2LmHeadCsNorms) return true;
    return false;
}

// ---------------------------------------------------------------------------
// Zero-dependency parser for top-level "opt_layout": { ... } in manifest JSON
// ---------------------------------------------------------------------------
namespace opt_detail {

inline void skip_ws(const std::string& s, size_t& i) noexcept {
    const size_t n = s.size();
    while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
}

inline bool read_json_string(const std::string& s, size_t& i, std::string* out) {
    const size_t n = s.size();
    if (i >= n || s[i] != '"') return false;
    ++i;
    if (out) out->clear();
    while (i < n && s[i] != '"') {
        if (s[i] == '\\' && i + 1 < n) {
            ++i;
            if (out) {
                switch (s[i]) {
                    case 'n': out->push_back('\n'); break;
                    case 'r': out->push_back('\r'); break;
                    case 't': out->push_back('\t'); break;
                    default:  out->push_back(s[i]); break;
                }
            }
            ++i;
        } else {
            if (out) out->push_back(s[i]);
            ++i;
        }
    }
    if (i >= n) return false;
    ++i;
    return true;
}

// Locate the substring `{ ... }` of a top-level object key in a JSON object string.
inline bool find_top_object(const std::string& json, const char* key, size_t& obj_begin, size_t& obj_end) {
    const size_t n = json.size();
    size_t i = 0;
    int depth = 0;
    while (i < n) {
        const char c = json[i];
        if (c == '{' || c == '[') {
            ++depth;
            ++i;
        } else if (c == '}' || c == ']') {
            --depth;
            ++i;
        } else if (c == '"') {
            std::string k;
            if (!read_json_string(json, i, depth == 1 ? &k : nullptr)) return false;
            if (depth != 1 || k != key) continue;
            skip_ws(json, i);
            if (i >= n || json[i] != ':') continue;
            ++i;
            skip_ws(json, i);
            if (i >= n || json[i] != '{') return false;
            obj_begin = i;
            int d = 0;
            while (i < n) {
                if (json[i] == '"') {
                    if (!read_json_string(json, i, nullptr)) return false;
                } else if (json[i] == '{') {
                    ++d; ++i;
                } else if (json[i] == '}') {
                    --d; ++i;
                    if (d == 0) { obj_end = i; return true; }
                } else {
                    ++i;
                }
            }
            return false;
        } else {
            ++i;
        }
    }
    return false;
}

inline void skip_json_value(const std::string& s, size_t& i) {
    const size_t n = s.size();
    skip_ws(s, i);
    if (i >= n) return;
    if (s[i] == '"') {
        (void)read_json_string(s, i, nullptr);
    } else if (s[i] == '{' || s[i] == '[') {
        const char open = s[i], close = (open == '{') ? '}' : ']';
        int d = 0;
        while (i < n) {
            if (s[i] == '"') {
                if (!read_json_string(s, i, nullptr)) break;
            } else if (s[i] == open) {
                ++d; ++i;
            } else if (s[i] == close) {
                --d; ++i;
                if (d == 0) break;
            } else {
                ++i;
            }
        }
    } else {
        while (i < n && s[i] != ',' && s[i] != '}' && s[i] != ']' &&
               s[i] != ' ' && s[i] != '\t' && s[i] != '\r' && s[i] != '\n') ++i;
    }
}

}  // namespace opt_detail

// Parse top-level `"opt_layout": { ... }` from a manifest JSON string into `out`.
// Returns true iff `"opt_layout"` was found and parsed cleanly; leaves `out.present = false` otherwise.
inline bool parse_opt_layout_json(const std::string& manifest_json, StrataOptMetadata& out) {
    out = StrataOptMetadata{};
    size_t beg = 0, end = 0;
    if (!opt_detail::find_top_object(manifest_json, "opt_layout", beg, end)) {
        return false;
    }
    size_t i = beg + 1;
    while (i < end) {
        opt_detail::skip_ws(manifest_json, i);
        if (i >= end || manifest_json[i] == '}') break;
        if (manifest_json[i] == ',') { ++i; continue; }
        std::string key;
        if (!opt_detail::read_json_string(manifest_json, i, &key)) return false;
        opt_detail::skip_ws(manifest_json, i);
        if (i >= end || manifest_json[i] != ':') return false;
        ++i;
        opt_detail::skip_ws(manifest_json, i);
        if (i >= end) return false;

        auto read_bool = [&](bool& dst) {
            if (manifest_json.compare(i, 4, "true") == 0) { dst = true; i += 4; return true; }
            if (manifest_json.compare(i, 5, "false") == 0) { dst = false; i += 5; return true; }
            opt_detail::skip_json_value(manifest_json, i);
            return false;
        };
        auto read_uint = [&](uint64_t& dst) {
            size_t s0 = i;
            while (i < end && manifest_json[i] >= '0' && manifest_json[i] <= '9') ++i;
            if (i == s0) { opt_detail::skip_json_value(manifest_json, i); return false; }
            dst = std::strtoull(manifest_json.substr(s0, i - s0).c_str(), nullptr, 10);
            return true;
        };

        uint64_t uval = 0;
        if (key == "version") {
            if (read_uint(uval)) out.version = static_cast<uint32_t>(uval);
        } else if (key == "tile_layout_id") {
            if (read_uint(uval)) out.tile_layout_id = static_cast<uint16_t>(uval);
        } else if (key == "section_align_2m") {
            read_bool(out.section_align_2m);
        } else if (key == "sxd_is_inv") {
            read_bool(out.sxd_is_inv);
        } else if (key == "strp_sorted") {
            read_bool(out.strp_sorted);
        } else if (key == "slim_aux") {
            read_bool(out.slim_aux);
        } else if (key == "lm_head_cs") {
            read_bool(out.lm_head_cs);
        } else if (key == "experts_q4") {
            read_bool(out.experts_q4);
        } else if (key == "swizzled_tensors") {
            if (read_uint(uval)) out.swizzled_tensors = static_cast<uint32_t>(uval);
        } else if (key == "decoded_f32_tensors") {
            if (read_uint(uval)) out.decoded_f32_tensors = static_cast<uint32_t>(uval);
        } else if (key == "kept_row_major_s8k") {
            if (read_uint(uval)) out.kept_row_major_s8k = static_cast<uint32_t>(uval);
        } else if (key == "tile_layout_name") {
            if (manifest_json[i] == '"') opt_detail::read_json_string(manifest_json, i, &out.tile_layout_name);
            else opt_detail::skip_json_value(manifest_json, i);
        } else if (key == "lm_head_cs_proxy_tensor") {
            if (manifest_json[i] == '"') opt_detail::read_json_string(manifest_json, i, &out.lm_head_cs_proxy_tensor);
            else opt_detail::skip_json_value(manifest_json, i);
        } else if (key == "lm_head_cs_norms_tensor") {
            if (manifest_json[i] == '"') opt_detail::read_json_string(manifest_json, i, &out.lm_head_cs_norms_tensor);
            else opt_detail::skip_json_value(manifest_json, i);
        } else {
            opt_detail::skip_json_value(manifest_json, i);
        }
    }
    out.present = true;
    return true;
}

}  // namespace strata::artifact
