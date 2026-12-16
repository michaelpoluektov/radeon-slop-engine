// tools/test_strata_repack.cpp
// Fast (<0.2s) synthetic unit & integration test for opt_layout.hpp, StrataFileReader, and tools/strata_repack.
//
// Build:
//   g++ -O3 -std=c++20 -pthread -Iengine/include tools/test_strata_repack.cpp
//       engine/src/artifact/strata_reader.cpp engine/src/io/storage_io.cpp
//       $(pkg-config --cflags --libs libzstd) -o build/tools/test_strata_repack
//
// Run:
//   ./build/tools/test_strata_repack [path/to/strata_repack] [--export-fixture <dir>]

#include "strata/artifact/opt_layout.hpp"
#include "strata/artifact/strata_layout.hpp"
#include "strata/artifact/strata_reader.hpp"
#include "strata/ling32/ling32_json.hpp"

#include <zstd.h>

#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace strata::artifact;
using strata::ling32::json::JVal;

namespace fs = std::filesystem;

static int g_fail = 0;
#define CHECK(cond, ...)                                                     \
    do {                                                                     \
        if (!(cond)) {                                                       \
            std::fprintf(stderr, "  FAIL [%s:%d]: ", __FILE__, __LINE__);    \
            std::fprintf(stderr, __VA_ARGS__);                               \
            std::fprintf(stderr, "\n");                                      \
            ++g_fail;                                                        \
        }                                                                    \
    } while (0)

namespace {

int sk_sb_bytes(int code) {
    switch (code) {
        case 1: return 58;
        case 2: return 70;
        case 3: return 102;
        case 4: return 134;
        case 5: return 166;
        case 6: return 198;
        case 7: return 70;
        case 8: return 262;
        default: return 0;
    }
}

// Encode a float row [K] (K % 256 == 0) into authentic S8_K superblocks (262 B per 256 weights).
void quantize_row_s8k(const float* src, uint32_t K, uint8_t* dst, bool force_u255 = false) {
    const uint32_t nsb = K / 256u;
    for (uint32_t sb = 0; sb < nsb; ++sb) {
        const float* x = src + sb * 256u;
        uint8_t* blk = dst + sb * 262u;
        float gmax[4] = {};
        float sb_max = 0.0f;
        for (int g = 0; g < 4; ++g) {
            float m = 0.0f;
            for (int j = 0; j < 64; ++j) m = std::max(m, std::fabs(x[g * 64 + j]));
            gmax[g] = m;
            sb_max = std::max(sb_max, m);
        }
        const uint16_t d_h = (sb_max > 0.0f) ? opt_fp32_to_fp16_rn(sb_max / 127.0f) : 0x0000u;
        const float d_f = opt_fp16_to_fp32(d_h);
        std::memcpy(blk, &d_h, 2);
        int8_t* qs = reinterpret_cast<int8_t*>(blk + 6);
        for (int g = 0; g < 4; ++g) {
            uint8_t u = 0;
            if (d_f > 0.0f) {
                if (force_u255) {
                    u = 255u;
                } else {
                    const float ratio = (gmax[g] / 127.0f) / d_f;
                    int ui = static_cast<int>(std::lrintf(std::clamp(ratio, 0.0f, 1.0f) * 255.0f));
                    if (ui == 0 && gmax[g] > 0.0f) ui = 1;
                    u = static_cast<uint8_t>(std::clamp(ui, 0, 255));
                }
            }
            blk[2 + g] = u;
            const float eff = d_f * (static_cast<float>(u) / 255.0f);
            const float inv = eff > 0.0f ? (1.0f / eff) : 0.0f;
            for (int j = 0; j < 64; ++j) {
                int q = (inv > 0.0f) ? static_cast<int>(std::lrintf(x[g * 64 + j] * inv)) : 0;
                qs[g * 64 + j] = static_cast<int8_t>(std::clamp(q, -127, 127));
            }
        }
    }
}

// Encode a 256-weight superblock into S4_K (4), S5_K (5), S6_K (6), or S8_K (8) matching sk_codecs.cpp.
void encode_sk_sb_ref(const float w[256], int code, uint8_t* dst) {
    if (code == kOptSkCodeS8K) {
        quantize_row_s8k(w, 256, dst, false);
        return;
    }
    if (code == kOptSkCodeS4K) {
        quantize_sb_f32_to_s4k_mse(w, dst);
        return;
    }
    const int bits = (code == kOptSkCodeS5K) ? 5 : 6;
    const int max_q = (1 << bits) - 1;
    const float half = static_cast<float>(max_q) * 0.5f;
    float gmax[4] = {}, sb_max = 0.0f;
    for (int g = 0; g < 4; ++g) {
        for (int j = 0; j < 64; ++j) gmax[g] = std::max(gmax[g], std::fabs(w[g * 64 + j]));
        sb_max = std::max(sb_max, gmax[g]);
    }
    const uint16_t d_h = (sb_max > 0.0f) ? opt_fp32_to_fp16_rn(sb_max / half) : 0x0000u;
    const float D = opt_fp16_to_fp32(d_h);
    std::memcpy(dst, &d_h, 2);
    uint8_t q[256]{};
    for (int g = 0; g < 4; ++g) {
        uint8_t u = 0;
        if (D > 0.0f && gmax[g] > 0.0f) {
            int ui = static_cast<int>(std::lrintf(((gmax[g] / half) / D) * 255.0f));
            u = static_cast<uint8_t>(std::clamp(ui, 1, 255));
        }
        dst[2 + g] = u;
        const float eff = D * (static_cast<float>(u) / 255.0f);
        const float inv = eff > 0.0f ? (1.0f / eff) : 0.0f;
        for (int j = 0; j < 64; ++j) {
            int b = (inv > 0.0f) ? static_cast<int>(std::floor(w[g * 64 + j] * inv + half + 0.5f)) : (max_q / 2);
            q[g * 64 + j] = static_cast<uint8_t>(std::clamp(b, 0, max_q));
        }
    }
    uint8_t* pl = dst + 6;
    for (int i = 0; i < 128; ++i) {
        pl[i] = static_cast<uint8_t>((q[2 * i] & 0x0Fu) | ((q[2 * i + 1] & 0x0Fu) << 4));
    }
    if (code == kOptSkCodeS5K) {
        uint8_t* p_hi = pl + 128;
        std::memset(p_hi, 0, 32);
        for (int i = 0; i < 32; ++i) {
            uint8_t h = 0;
            for (int b = 0; b < 8; ++b) h |= static_cast<uint8_t>(((q[8 * i + b] >> 4) & 1u) << b);
            p_hi[i] = h;
        }
    } else if (code == kOptSkCodeS6K) {
        uint8_t* p_hi = pl + 128;
        for (int i = 0; i < 64; ++i) {
            p_hi[i] = static_cast<uint8_t>(
                (((q[4 * i + 0] >> 4) & 3u) << 0) |
                (((q[4 * i + 1] >> 4) & 3u) << 2) |
                (((q[4 * i + 2] >> 4) & 3u) << 4) |
                (((q[4 * i + 3] >> 4) & 3u) << 6));
        }
    }
}

std::vector<uint8_t> compress_s0_16k(const std::string& json_str) {
    std::vector<uint8_t> out(ZSTD_compressBound(json_str.size()));
    const size_t c = ZSTD_compress(out.data(), out.size(), json_str.data(), json_str.size(), 1);
    CHECK(!ZSTD_isError(c), "ZSTD_compress synthetic manifest");
    out.resize(c);
    size_t padded = static_cast<size_t>(opt_align_up(c, STRATA_PAGE_SIZE_16K));
    if (padded > c) {
        if (padded - c < 8u) padded += STRATA_PAGE_SIZE_16K;
        const uint32_t magic = 0x184D2A50u;
        const uint32_t skip_len = static_cast<uint32_t>(padded - c - 8u);
        out.resize(padded, 0);
        std::memcpy(out.data() + c, &magic, 4);
        std::memcpy(out.data() + c + 4, &skip_len, 4);
    }
    return out;
}

// ---------------------------------------------------------------------------
// Test 1: Direct opt_layout.hpp primitives + exact gfx1103 Wave32 WMMA mapping
// ---------------------------------------------------------------------------
void test_opt_layout_primitives() {
    // 1a. FP16 round-to-nearest & round-up toward +inf
    {
        std::mt19937 rng(101);
        std::uniform_real_distribution<double> logd(-7.0, 4.7);
        for (int i = 0; i < 4096; ++i) {
            const double x = std::pow(10.0, logd(rng));
            const uint16_t h_up = opt_fp64_to_fp16_ceil(x);
            const double v_up = static_cast<double>(opt_fp16_to_fp32(h_up));
            CHECK(v_up >= x, "fp16_ceil failed: x=%.10g got=%.10g (0x%04x)", x, v_up, h_up);
            if (h_up > 0 && h_up < 0x7C00u) {
                const double v_prev = static_cast<double>(opt_fp16_to_fp32(static_cast<uint16_t>(h_up - 1u)));
                CHECK(v_prev < x, "fp16_ceil not minimal: x=%.10g prev=%.10g", x, v_prev);
            }
        }
        CHECK(opt_fp64_to_fp16_ceil(0.0) == 0x0000u, "fp16_ceil(0) == 0");
        CHECK(opt_fp64_to_fp16_ceil(1e-12) == 0x0001u, "fp16_ceil(tiny) == smallest subnormal 0x0001");
        CHECK(opt_fp64_to_fp16_ceil(70000.0) == 0x7C00u, "fp16_ceil(overflow) == +inf");
    }

    // 1b. invert_sxd_fp16 safe clamps & accuracy
    {
        CHECK(opt_invert_sxd_fp16(0x0000u) == 0x0000u, "inv_sxd(+0) == 0");
        CHECK(opt_invert_sxd_fp16(0x8000u) == 0x0000u, "inv_sxd(-0) == 0");
        CHECK(opt_invert_sxd_fp16(0x7C00u) == 0x0000u, "inv_sxd(+inf) == 0");
        CHECK(opt_invert_sxd_fp16(0x7E00u) == 0x0000u, "inv_sxd(NaN) == 0");
        CHECK(opt_invert_sxd_fp16(0x0001u) == 0x7BFFu, "inv_sxd(+min_subnorm) clamps to +65504");
        CHECK(opt_invert_sxd_fp16(0x8001u) == 0xFBFFu, "inv_sxd(-min_subnorm) clamps to -65504");
        for (float s : {0.5f, 0.7275f, 1.0f, 1.333f, 1.6426f, -1.25f, 2.5f}) {
            const uint16_t hs = opt_fp32_to_fp16_rn(s);
            const float sf = opt_fp16_to_fp32(hs);
            const uint16_t hi = opt_invert_sxd_fp16(hs);
            const float invf = opt_fp16_to_fp32(hi);
            const float rel = std::fabs(invf - (1.0f / sf)) / std::fabs(1.0f / sf);
            CHECK(std::isfinite(invf) && rel <= 6e-4f, "inv_sxd accuracy s=%g rel=%g", sf, rel);
        }
    }

    // 1c. Extensible layout info checks (S8K_T16x64, Q8_T16, Q4_T16)
    {
        const auto s8 = opt_tile_layout_info(OptCodecTag::S8K_T16x64, 256, 2048);
        CHECK(s8.scales_offset == 0 && (s8.weights_offset % 128u) == 0 && (s8.total_bytes % 128u) == 0, "S8K_T16x64 align");
        CHECK(s8.weights_bytes == 256ull * 2048ull, "S8K_T16x64 weights bytes");
        const auto q8 = opt_tile_layout_info(OptCodecTag::Q8_T16, 256, 2048);
        CHECK(q8.scales_bytes == 256ull * 8ull * 2ull && (q8.weights_offset % 128u) == 0, "Q8_T16 layout");
        const auto q4 = opt_tile_layout_info(OptCodecTag::Q4_T16, 256, 2048);
        CHECK((q4.shifts_offset % 64u) == 0 && (q4.weights_offset % 128u) == 0 && q4.weights_bytes == 256ull * 1024ull, "Q4_T16 layout");
    }

    // 1d. TILE_16x64_W32_SOA bit-exact Wave32 WMMA lane mapping + dot-product parity
    {
        constexpr uint32_t M = 32, K = 512;
        std::mt19937 rng(2026);
        std::normal_distribution<float> nd(0.0f, 0.02f);  // realistic Qwen4 weight scale ~2e-2
        std::vector<float> wf(M * K);
        for (float& v : wf) v = nd(rng);

        // Case A: u_g = 255 (exact FP16 scale -> BIT-EXACT float dot product!)
        std::vector<uint8_t> s8k_exact(M * (K / 256) * 262);
        for (uint32_t m = 0; m < M; ++m) quantize_row_s8k(wf.data() + m * K, K, s8k_exact.data() + m * (K / 256) * 262, true);
        const auto info = opt_tile_layout_info(OptCodecTag::S8K_T16x64, M, K);
        std::vector<uint8_t> tiled_exact(static_cast<size_t>(info.total_bytes), 0);
        CHECK(encode_s8k_to_tile16x64(s8k_exact.data(), M, K, tiled_exact.data()), "encode_s8k_to_tile16x64 exact");

        std::vector<float> x(K);
        double xsq = 0.0;
        for (uint32_t k = 0; k < K; ++k) { x[k] = nd(rng) * 5.0f; xsq += x[k] * x[k]; }
        const float inv_xn = 1.0f / static_cast<float>(std::sqrt(xsq));
        for (float& v : x) v *= inv_xn;  // unit-norm query

        for (uint32_t m = 0; m < M; ++m) {
            const float d0 = dot_s8k_row(s8k_exact.data() + m * (K / 256) * 262, K, x.data());
            const float d1 = dot_tile16x64_row(tiled_exact.data(), M, K, m, x.data());
            CHECK(d0 == d1, "u=255 bit-exact dot mismatch at row %u: %g vs %g", m, d0, d1);
        }

        // Case B: general u_g in [0..255] -> exact int8 WMMA lane mapping + <=1e-5 FP16 dot parity
        std::vector<uint8_t> s8k_gen(M * (K / 256) * 262);
        for (uint32_t m = 0; m < M; ++m) quantize_row_s8k(wf.data() + m * K, K, s8k_gen.data() + m * (K / 256) * 262, false);
        std::vector<uint8_t> tiled_gen(static_cast<size_t>(info.total_bytes), 0);
        CHECK(encode_s8k_to_tile16x64(s8k_gen.data(), M, K, tiled_gen.data()), "encode_s8k_to_tile16x64 gen");

        float max_dot_err = 0.0f;
        for (uint32_t m = 0; m < M; ++m) {
            const auto vr = verify_s8k_row_vs_tile16x64(s8k_gen.data() + m * (K / 256) * 262, tiled_gen.data(), M, K, m);
            CHECK(vr.int8_mismatches == 0, "int8 mismatch row %u: %u", m, vr.int8_mismatches);
            const float d0 = dot_s8k_row(s8k_gen.data() + m * (K / 256) * 262, K, x.data());
            const float d1 = dot_tile16x64_row(tiled_gen.data(), M, K, m, x.data());
            max_dot_err = std::max(max_dot_err, std::fabs(d0 - d1));
        }
        CHECK(max_dot_err <= 1e-5f, "general FP16 dot parity exceeded 1e-5: got %.3e", max_dot_err);

        // Simulate gfx1103 Wave32 v_wmma_i32_16x16x16_iu8 A-fragment loads (lanes 0..31)
        const int8_t* w_base = reinterpret_cast<const int8_t*>(tiled_gen.data() + info.weights_offset);
        std::vector<int8_t> b_mat(16 * K);
        for (size_t i = 0; i < b_mat.size(); ++i) b_mat[i] = static_cast<int8_t>((rng() % 255) - 127);

        for (uint32_t tm = 0; tm < M / 16u; ++tm) {
            for (uint32_t tk = 0; tk < K / 64u; ++tk) {
                int32_t c_wmma[16][16]{};
                for (uint32_t s = 0; s < 4u; ++s) {
                    // Every lane 0..31 loads 16 contiguous bytes directly (uint4)
                    int8_t lane_frag[32][16];
                    for (uint32_t lane = 0; lane < 32u; ++lane) {
                        const uint64_t off = opt_wmma_a_frag_byte_offset(tm, tk, s, lane, K);
                        CHECK((off % 16u) == 0, "WMMA uint4 load not 16 B aligned");
                        std::memcpy(lane_frag[lane], w_base + off, 16);
                    }
                    // Verify lanes 16..31 duplicate lanes 0..15 (gfx11 Wave32 WMMA requirement)
                    for (uint32_t l = 0; l < 16u; ++l) {
                        CHECK(std::memcmp(lane_frag[l], lane_frag[l + 16u], 16) == 0, "Wave32 half replication");
                        for (uint32_t n = 0; n < 16u; ++n) {
                            for (uint32_t c = 0; c < 16u; ++c) {
                                c_wmma[l][n] += static_cast<int32_t>(lane_frag[l][c]) *
                                                static_cast<int32_t>(b_mat[n * K + tk * 64u + s * 16u + c]);
                            }
                        }
                    }
                }
                // Compare integer WMMA accumulator against row-major S8_K ground truth
                for (uint32_t r = 0; r < 16u; ++r) {
                    const uint32_t row = tm * 16u + r;
                    const uint8_t* blk = s8k_gen.data() + (row * (K / 256u) + (tk >> 2)) * 262u;
                    const int8_t* q_ref = reinterpret_cast<const int8_t*>(blk + 6 + (tk & 3u) * 64u);
                    for (uint32_t n = 0; n < 16u; ++n) {
                        int32_t ref_acc = 0;
                        for (uint32_t kk = 0; kk < 64u; ++kk) {
                            ref_acc += static_cast<int32_t>(q_ref[kk]) * static_cast<int32_t>(b_mat[n * K + tk * 64u + kk]);
                        }
                        CHECK(c_wmma[r][n] == ref_acc, "WMMA int32 acc mismatch tm=%u tk=%u r=%u n=%u", tm, tk, r, n);
                    }
                }
            }
        }
    }
    std::printf("  [PASS] opt_layout.hpp primitives + exact gfx1103 Wave32 WMMA lane mapping\n");
}

// ---------------------------------------------------------------------------
// Synthetic strata_v1.2 generator (main model + MTP sidecar)
// ---------------------------------------------------------------------------
struct SyntheticTruth {
    uint32_t V = 256, D = 256, I_moe = 256, n_layers = 2, n_exp = 4;
    std::vector<uint8_t> lm_head_s8k;
    std::vector<uint8_t> embed_s8k;
    std::vector<uint8_t> qkv_s8k;
    std::vector<uint8_t> inj_s8k;
    std::vector<uint8_t> lookahead_l05;
    std::vector<uint8_t> top64k_ids;
    std::vector<std::vector<uint8_t>> expert_slabs;  // indexed by k = il * n_exp + eid
    std::vector<uint32_t> expected_strp_order;
    std::vector<std::vector<uint8_t>> mtp_slabs;
};

void write_strata_v12_file(const fs::path& path,
                           uint16_t tile_layout_id,
                           const std::vector<uint8_t>& sec1,
                           const std::vector<uint8_t>& sec2,
                           const std::vector<uint8_t>& sec3,
                           const std::vector<uint8_t>& sec4,
                           const std::vector<uint8_t>& sec5,
                           const std::string& manifest_json) {
    const std::vector<uint8_t> sec0 = compress_s0_16k(manifest_json);
    auto pad16k = [](const std::vector<uint8_t>& v) {
        std::vector<uint8_t> p = v;
        if (!p.empty()) p.resize(static_cast<size_t>(opt_align_up(p.size(), STRATA_PAGE_SIZE_16K)), 0);
        return p;
    };
    const std::vector<uint8_t> p1 = pad16k(sec1);
    const std::vector<uint8_t> p2 = pad16k(sec2);
    const std::vector<uint8_t> p4 = pad16k(sec4);
    const std::vector<uint8_t> p3 = pad16k(sec3);
    const std::vector<uint8_t> p5 = pad16k(sec5);

    StrataSectionEntry secs[STRATA_NUM_SECTIONS]{};
    for (int i = 0; i < STRATA_NUM_SECTIONS; ++i) secs[i].section_id = static_cast<uint32_t>(i);
    secs[1].flags = 1; secs[2].flags = p2.empty() ? 0 : 1; secs[4].flags = p4.empty() ? 0 : 1;

    uint64_t pos = STRATA_PAGE_SIZE_16K;
    auto place = [&](int id, const std::vector<uint8_t>& data) {
        if (data.empty()) {
            secs[id].file_offset = 0;
            secs[id].byte_length = 0;
        } else {
            secs[id].file_offset = pos;
            secs[id].byte_length = data.size();
            pos += data.size();
        }
    };
    place(1, p1);
    place(2, p2);
    place(4, p4);
    place(3, p3);
    place(5, p5);
    place(0, sec0);

    std::vector<uint8_t> hdr(STRATA_PAGE_SIZE_16K, 0);
    static const uint8_t kMagic[8] = {'S', 'T', 'R', 'A', 'T', 'A', 0x00, 0x01};
    std::memcpy(hdr.data(), kMagic, 8);
    uint32_t flags = 1u;
    uint16_t prof = 0u, nsec = STRATA_NUM_SECTIONS;
    std::memcpy(hdr.data() + 8, &flags, 4);
    std::memcpy(hdr.data() + 12, &prof, 2);
    std::memcpy(hdr.data() + 14, &nsec, 2);
    std::memcpy(hdr.data() + 0x10, &tile_layout_id, 2);
    for (int i = 0; i < STRATA_NUM_SECTIONS; ++i) {
        std::memcpy(hdr.data() + STRATA_TABLE_OFFSET_16K + i * sizeof(StrataSectionEntry), &secs[i], sizeof(StrataSectionEntry));
    }

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    CHECK(ofs.good(), "create synthetic file %s", path.c_str());
    ofs.write(reinterpret_cast<const char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));
    auto emit = [&](const std::vector<uint8_t>& d) {
        if (!d.empty()) ofs.write(reinterpret_cast<const char*>(d.data()), static_cast<std::streamsize>(d.size()));
    };
    emit(p1); emit(p2); emit(p4); emit(p3); emit(p5); emit(sec0);
    ofs.flush();
    CHECK(ofs.good(), "write synthetic file %s", path.c_str());
}

void build_synthetic_fixtures(const fs::path& dir, SyntheticTruth& tr) {
    fs::create_directories(dir);
    std::mt19937 rng(424242);
    std::normal_distribution<float> nd(0.0f, 0.018f);  // realistic Qwen4 weight std (~1.8e-2)

    const uint32_t V = tr.V, D = tr.D, I = tr.I_moe;
    const uint32_t n_layers = tr.n_layers, n_exp = tr.n_exp;
    const uint32_t n_tot_exp = n_layers * n_exp;
    const size_t row_s8k_b = (D / 256u) * 262u;

    // Generate realistic S8_K matrices
    auto make_s8k = [&](uint32_t M, uint32_t K, bool include_edge_rows) {
        std::vector<uint8_t> out(static_cast<size_t>(M) * (K / 256u) * 262u);
        std::vector<float> row(K);
        for (uint32_t m = 0; m < M; ++m) {
            if (include_edge_rows && m == 0) {
                std::fill(row.begin(), row.end(), 0.0f);  // zero row edge case
            } else if (include_edge_rows && m == 1) {
                // Exact Q4-representable row (zero quantization residual edge case!)
                for (uint32_t k = 0; k < K; ++k) row[k] = static_cast<float>(static_cast<int>(k % 15) - 7) * 0.01f;
            } else {
                for (uint32_t k = 0; k < K; ++k) row[k] = nd(rng);
            }
            quantize_row_s8k(row.data(), K, out.data() + static_cast<size_t>(m) * (K / 256u) * 262u, false);
        }
        return out;
    };

    tr.lm_head_s8k = make_s8k(V, D, true);
    tr.embed_s8k   = make_s8k(V, D, false);
    tr.qkv_s8k     = make_s8k(64, D, false);
    tr.inj_s8k     = make_s8k(4, D, false);  // M=4 (%16 != 0) -> losslessly decoded to exact F32 (0.0 ULP)

    // Build 8 expert slabs (mixed codecs: S2_E8P=7, S3_K=3, S4_K=4)
    tr.expert_slabs.resize(n_tot_exp);
    std::vector<StrataExpertEntry> dir_entries(n_tot_exp);
    const int gu_codes[8] = {7, 3, 4, 7, 3, 4, 7, 3};
    const int dn_codes[8] = {3, 3, 4, 4, 3, 4, 3, 4};

    for (uint32_t k = 0; k < n_tot_exp; ++k) {
        const int gc = gu_codes[k], dc = dn_codes[k];
        const uint64_t gu_b = (2ull * I * D / 256ull) * sk_sb_bytes(gc);
        const uint64_t dn_b = (static_cast<uint64_t>(D) * I / 256ull) * sk_sb_bytes(dc);
        const uint64_t dn_off = 2ull * I + gu_b;
        const uint64_t body_b = opt_align_up(dn_off + dn_b, STRATA_PAGE_SIZE_16K);

        std::vector<uint8_t> slab(static_cast<size_t>(body_b), 0);
        // S_xd[I]: realistic values in [0.65, 1.85]
        std::uniform_real_distribution<float> sd(0.65f, 1.85f);
        for (uint32_t c = 0; c < I; ++c) {
            const uint16_t h = opt_fp32_to_fp16_rn(sd(rng));
            std::memcpy(slab.data() + c * 2u, &h, 2);
        }
        // Deterministic pseudo-random payload for W_gu + W_dn
        for (size_t b = 2u * I; b < dn_off + dn_b; ++b) {
            slab[b] = static_cast<uint8_t>((k * 37u + b * 13u) & 0xFFu);
        }
        tr.expert_slabs[k] = std::move(slab);

        StrataExpertEntry& e = dir_entries[k];
        e.expert_id = static_cast<uint16_t>(k % n_exp);
        e.gu_code_id = static_cast<uint8_t>(gc);
        e.dn_code_id = static_cast<uint8_t>(dc);
        e.cluster_id = 1;
        e.flags = 1;
        e.body_bytes = static_cast<uint32_t>(body_b);
        e.dn_offset = static_cast<uint32_t>(dn_off);
    }

    // Deliberately choose a scrambled STRP hotness order and write Section 4 in REVERSE order!
    const float phits[8] = {0.05f, 0.35f, 0.12f, 0.01f, 0.28f, 0.19f, 0.08f, 0.42f};
    std::vector<uint8_t> strp(8 + n_tot_exp * 16, 0);
    std::memcpy(strp.data(), "STRP", 4);
    std::memcpy(strp.data() + 4, &n_tot_exp, 4);
    struct SRec { float pb; uint32_t k; };
    std::vector<SRec> srecs;
    for (uint32_t k = 0; k < n_tot_exp; ++k) {
        const uint16_t il = static_cast<uint16_t>(k / n_exp);
        const uint16_t eid = static_cast<uint16_t>(k % n_exp);
        const float p = phits[k];
        const uint32_t b = dir_entries[k].body_bytes;
        const float pb = p / static_cast<float>(b);
        uint8_t* dst = strp.data() + 8 + k * 16;
        std::memcpy(dst, &il, 2);
        std::memcpy(dst + 2, &eid, 2);
        std::memcpy(dst + 4, &p, 4);
        std::memcpy(dst + 8, &pb, 4);
        std::memcpy(dst + 12, &b, 4);
        srecs.push_back({pb, k});
    }
    std::stable_sort(srecs.begin(), srecs.end(), [](const SRec& a, const SRec& b) { return a.pb > b.pb; });
    tr.expected_strp_order.clear();
    for (const auto& r : srecs) tr.expected_strp_order.push_back(r.k);

    // Pack Section 4 in REVERSE STRP order so --strp-sort MUST physically reorder slabs!
    std::vector<uint8_t> sec4;
    for (auto it = tr.expected_strp_order.rbegin(); it != tr.expected_strp_order.rend(); ++it) {
        const uint32_t k = *it;
        dir_entries[k].body_offset = sec4.size();
        sec4.insert(sec4.end(), tr.expert_slabs[k].begin(), tr.expert_slabs[k].end());
    }
    std::vector<uint8_t> sec3(n_tot_exp * sizeof(StrataExpertEntry));
    std::memcpy(sec3.data(), dir_entries.data(), sec3.size());

    // Pack Section 1
    std::vector<uint8_t> sec1;
    std::string trunk_json = "[";
    auto add_s1 = [&](const std::string& name, const std::string& fmt, const std::string& shape_json,
                      const std::vector<uint8_t>& data, const std::string& extra = "") {
        sec1.resize(static_cast<size_t>(opt_align_up(sec1.size(), 256)), 0);
        const uint64_t off = sec1.size();
        sec1.insert(sec1.end(), data.begin(), data.end());
        if (trunk_json.size() > 1) trunk_json += ",";
        trunk_json += "{\"name\":\"" + name + "\",\"format\":\"" + fmt + "\",\"shape\":" + shape_json +
                      ",\"offset\":" + std::to_string(off) + ",\"bytes\":" + std::to_string(data.size()) + extra + "}";
    };
    std::vector<uint8_t> e8p(2048, 0x22);
    std::vector<uint8_t> gate_bf16(4 * D * 2, 0x3F);
    std::vector<uint8_t> norm_f32(D * 4, 0x00);
    add_s1("sq.e8p_tables", "U8", "[256,8]", e8p);
    add_s1("sq.expert_profile_strp", "BIN", "[" + std::to_string(strp.size()) + "]", strp);
    add_s1("lm_head.weight", "S8_K", "[" + std::to_string(V) + "," + std::to_string(D) + "]", tr.lm_head_s8k, ",\"residency\":\"gpu_vram\"");
    add_s1("model.language_model.embed_tokens.weight", "S8_K", "[" + std::to_string(V) + "," + std::to_string(D) + "]", tr.embed_s8k, ",\"residency\":\"host_ddr5_pinned\"");
    add_s1("model.language_model.layers.0.linear_attn.in_proj_qkv.weight", "S8_K", "[64," + std::to_string(D) + "]", tr.qkv_s8k);
    add_s1("model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight", "S8_K", "[4," + std::to_string(D) + "]", tr.inj_s8k);
    add_s1("model.language_model.layers.0.mlp.gate.weight", "BF16", "[4," + std::to_string(D) + "]", gate_bf16);
    add_s1("model.language_model.norm.weight", "F32", "[" + std::to_string(D) + "]", norm_f32);
    trunk_json += "]";

    // Pack Section 2 (mix of retained high-ROI and droppable dead lookahead / screen head)
    tr.lookahead_l05.assign(4096, 0x5A);
    tr.top64k_ids.assign(1024, 0xA5);
    std::vector<uint8_t> dead_alpha(2048, 0x11), dead_hc2(8192, 0x22), dead_screen(32768, 0x33), dead_ple(16384, 0x44);
    std::vector<uint8_t> sec2;
    std::string sec2_json = "[";
    auto add_s2 = [&](const std::string& name, const std::vector<uint8_t>& data) {
        const uint64_t off = sec2.size();
        sec2.insert(sec2.end(), data.begin(), data.end());
        if (sec2_json.size() > 1) sec2_json += ",";
        sec2_json += "{\"name\":\"" + name + "\",\"offset\":" + std::to_string(off) + ",\"bytes\":" + std::to_string(data.size()) + "}";
    };
    add_s2("alpha_stream_bf16", dead_alpha);
    add_s2("embed_lookahead_L0_L5_s8k", tr.lookahead_l05);
    add_s2("hc_lookahead_k2_s8k", dead_hc2);
    add_s2("top64k_screen_ids_i32", tr.top64k_ids);
    add_s2("dfly_screen_head_s4k", dead_screen);
    add_s2("ple_hot_seed_ids_u32", dead_alpha);
    add_s2("ple_hot_seed_q8_0", dead_ple);
    sec2_json += "]";

    std::vector<uint8_t> sec5(4096, 0x77);
    const std::string main_manifest =
        "{\"format\":\"strata_v1.2\",\"optimization_version\":\"synthetic_test\",\"model_name\":\"Qwen4-35B-A3B-Synthetic\","
        "\"tier\":\"compact\",\"geometry\":\"q4_lite\",\"fwht_block\":128,\"page_align_bytes\":16384,"
        "\"config\":{\"model_type\":\"qwen4_moe\",\"text_config\":{\"num_hidden_layers\":" + std::to_string(n_layers) +
        ",\"hidden_size\":" + std::to_string(D) + ",\"vocab_size\":" + std::to_string(V) +
        ",\"moe_intermediate_size\":" + std::to_string(I) + ",\"num_experts\":" + std::to_string(n_exp) + "}},"
        "\"trunk_tensors\":" + trunk_json + ",\"section2_preknowing\":" + sec2_json + "}";

    write_strata_v12_file(dir / "Qwen4-35B-A3B-Compact-v3.strata", TILE_LAYOUT_ROW_MAJOR_16K, sec1, sec2, sec3, sec4, sec5, main_manifest);

    // Build synthetic MTP sidecar (NO S_xd prefix, empty Sec 2, BF16 trunk)
    std::vector<uint8_t> mtp_s1(D * D * 2, 0x3C);
    std::vector<uint8_t> mtp_s4;
    std::vector<StrataExpertEntry> mtp_dir(n_exp);
    tr.mtp_slabs.resize(n_exp);
    for (uint32_t e = 0; e < n_exp; ++e) {
        const int gc = 7, dc = 3;
        const uint64_t gu_b = (2ull * I * D / 256ull) * sk_sb_bytes(gc);
        const uint64_t dn_b = (static_cast<uint64_t>(D) * I / 256ull) * sk_sb_bytes(dc);
        const uint64_t body_b = opt_align_up(gu_b + dn_b, STRATA_PAGE_SIZE_16K);
        std::vector<uint8_t> slab(static_cast<size_t>(body_b), 0);
        for (size_t b = 0; b < gu_b + dn_b; ++b) slab[b] = static_cast<uint8_t>((e * 53u + b * 7u + 1u) & 0xFFu);
        tr.mtp_slabs[e] = slab;
        mtp_dir[e].expert_id = static_cast<uint16_t>(e);
        mtp_dir[e].gu_code_id = static_cast<uint8_t>(gc);
        mtp_dir[e].dn_code_id = static_cast<uint8_t>(dc);
        mtp_dir[e].flags = 1;
        mtp_dir[e].body_offset = mtp_s4.size();
        mtp_dir[e].body_bytes = static_cast<uint32_t>(body_b);
        mtp_dir[e].dn_offset = static_cast<uint32_t>(gu_b);  // NO S_xd prefix!
        mtp_s4.insert(mtp_s4.end(), slab.begin(), slab.end());
    }
    std::vector<uint8_t> mtp_s3(n_exp * sizeof(StrataExpertEntry));
    std::memcpy(mtp_s3.data(), mtp_dir.data(), mtp_s3.size());
    const std::string mtp_manifest =
        "{\"format\":\"strata_v1.2\",\"shard_role\":\"mtp_drafter_1L\",\"tag\":\"ptq_only_mtp1207\","
        "\"fwht_block\":128,\"num_experts\":" + std::to_string(n_exp) + ",\"top_k\":2,"
        "\"trunk_tensors\":[{\"name\":\"mtp.fc_embedding.weight\",\"format\":\"BF16\",\"shape\":[" +
        std::to_string(D) + "," + std::to_string(D) + "],\"offset\":0,\"bytes\":" + std::to_string(mtp_s1.size()) + "}]}";
    write_strata_v12_file(dir / "Qwen4-35B-A3B-MTP.strata", TILE_LAYOUT_ROW_MAJOR_16K, mtp_s1, {}, mtp_s3, mtp_s4, sec5, mtp_manifest);

    // Tiny synthetic tokenizer.json + PLE placeholder for fetch_checkpoint.py fixture tests
    std::ofstream(dir / "tokenizer.json") << "{\"version\":\"1.0\"}\n";
    (void)row_s8k_b;
}

int run_cmd(const std::string& cmd) {
    int rc = std::system(cmd.c_str());
    if (WIFEXITED(rc)) return WEXITSTATUS(rc);
    return -1;
}

const JVal* find_tensor_json(const JVal& arr, const std::string& name) {
    if (arr.t != JVal::Arr) return nullptr;
    for (const auto& t : arr.a) {
        if (t.t == JVal::Obj && t.get("name") && t.get("name")->str() == name) return &t;
    }
    return nullptr;
}

// ---------------------------------------------------------------------------
// Test 2: Full end-to-end synthetic strata_repack + StrataFileReader validation
// ---------------------------------------------------------------------------
void test_end_to_end_repack(const std::string& repack_bin, const fs::path& work_dir) {
    SyntheticTruth tr;
    const fs::path src_dir = work_dir / "src";
    const fs::path out_dir = work_dir / "out";
    fs::create_directories(out_dir);
    build_synthetic_fixtures(src_dir, tr);

    const fs::path main_in  = src_dir / "Qwen4-35B-A3B-Compact-v3.strata";
    const fs::path main_out = out_dir / "Qwen4-35B-A3B-Compact-v3.strata";
    const fs::path main_out2 = out_dir / "Qwen4-35B-A3B-Compact-v3.idem.strata";
    const fs::path mtp_in   = src_dir / "Qwen4-35B-A3B-MTP.strata";
    const fs::path mtp_out  = out_dir / "Qwen4-35B-A3B-MTP.strata";

    // 2a. Backward compatibility: original tile_layout_id = 1 opens identically via StrataFileReader
    {
        StrataFileReader rd;
        std::string err;
        CHECK(rd.open(main_in.string(), err), "open orig tile_layout_id=1: %s", err.c_str());
        CHECK(rd.header().layout == StrataLayout::Page16K, "orig layout Page16K");
        CHECK(rd.tile_layout_id() == TILE_LAYOUT_ROW_MAJOR_16K, "orig tile_layout_id==1");
        CHECK(!rd.opt_metadata().present, "orig opt_metadata.present==false");
        CHECK(!rd.has_2m_aligned_weights(), "orig not 2MiB aligned");
        CHECK(!rd.sxd_is_inv(), "orig sxd_is_inv==false");
        CHECK(!rd.has_lm_head_cs(), "orig has_lm_head_cs==false");
        CHECK(rd.expert_directory().size() == tr.n_layers * tr.n_exp, "orig expert count");
    }

    // 2b. Invoke strata_repack with all optimizations + --verify
    {
        const std::string cmd = repack_bin + " --in " + main_in.string() + " --out " + main_out.string() + " --verify > /dev/null";
        CHECK(run_cmd(cmd) == 0, "strata_repack main failed");
        const std::string cmd_mtp = repack_bin + " --in " + mtp_in.string() + " --out " + mtp_out.string() + " --verify > /dev/null";
        CHECK(run_cmd(cmd_mtp) == 0, "strata_repack mtp failed");
    }

    // 2c. Open repacked main checkpoint via StrataFileReader and verify EVERY invariant
    StrataFileReader rd;
    std::string err;
    CHECK(rd.open(main_out.string(), err), "open repacked main: %s", err.c_str());
    CHECK(rd.header().layout == StrataLayout::Page16K, "repacked layout Page16K");
    CHECK(rd.tile_layout_id() == TILE_LAYOUT_16x64_W32_SOA, "repacked tile_layout_id==2");
    CHECK(rd.opt_metadata().present, "opt_metadata.present==true");
    CHECK(rd.opt_metadata().section_align_2m, "opt_metadata.section_align_2m==true");
    CHECK(rd.has_2m_aligned_weights(), "has_2m_aligned_weights==true");
    CHECK((rd.header().sections[1].file_offset % STRATA_ALIGN_2M) == 0, "Sec 1 exact 2 MiB multiple");
    CHECK((rd.header().sections[4].file_offset % STRATA_ALIGN_2M) == 0, "Sec 4 exact 2 MiB multiple");
    CHECK(rd.sxd_is_inv(), "sxd_is_inv==true");
    CHECK(rd.opt_metadata().strp_sorted, "strp_sorted==true");
    CHECK(rd.opt_metadata().slim_aux, "slim_aux==true");
    CHECK(!rd.opt_metadata().experts_q4, "default compact-v3 has experts_q4==false");
    CHECK(rd.has_lm_head_cs(), "has_lm_head_cs==true");
    CHECK(rd.opt_metadata().swizzled_tensors == 2u, "swizzled_tensors==2 (got %u)", rd.opt_metadata().swizzled_tensors);
    CHECK(rd.opt_metadata().decoded_f32_tensors == 1u, "decoded_f32_tensors==1 (got %u)", rd.opt_metadata().decoded_f32_tensors);
    CHECK(rd.opt_metadata().kept_row_major_s8k == 1u, "kept_row_major_s8k==1 (got %u)", rd.opt_metadata().kept_row_major_s8k);

    const JVal man = strata::ling32::json::json_parse(rd.manifest_json());
    const JVal& trunk = man.at("trunk_tensors");
    const JVal& sec2_tbl = man.at("section2_preknowing");

    // 2d. Assert ZERO non-embed_tokens S8_K dense tensors remain in Sec 1;
    //     embed_tokens stayed byte-identical S8_K; M=4 block_inject_weight losslessly decoded to exact F32 (0.0 ULP)
    {
        uint32_t non_embed_s8k = 0;
        for (const auto& t : trunk.a) {
            if (t.t != JVal::Obj) continue;
            const std::string fmt = t.get("format") ? t.get("format")->str() : std::string();
            const std::string name = t.get("name") ? t.get("name")->str() : std::string();
            if (fmt == "S8_K" && !is_embed_tokens_name(name)) ++non_embed_s8k;
        }
        CHECK(non_embed_s8k == 0u, "expected 0 non-embed_tokens S8_K tensors in repacked Sec 1 (got %u)", non_embed_s8k);

        const JVal* emb = find_tensor_json(trunk, "model.language_model.embed_tokens.weight");
        const JVal* inj = find_tensor_json(trunk, "model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight");
        CHECK(emb && emb->at("format").str() == "S8_K", "embed_tokens kept row-major S8_K");
        CHECK(inj && inj->at("format").str() == "F32" && inj->get("orig_format") && inj->at("orig_format").str() == "S8_K",
              "block_inject_weight (M=4) losslessly decoded S8_K -> F32");
        CHECK(inj && static_cast<uint64_t>(inj->at("bytes").i()) == 4ull * tr.D * sizeof(float),
              "block_inject_weight F32 byte count");
        CHECK(inj && (static_cast<uint64_t>(inj->at("offset").i()) % 256u) == 0,
              "block_inject_weight F32 256 B aligned");

        std::vector<uint8_t> got_emb(static_cast<size_t>(emb->at("bytes").i()));
        std::vector<float> got_inj(4u * tr.D);
        std::vector<float> ref_inj(4u * tr.D);
        CHECK(rd.read_at(rd.header().sections[1].file_offset + static_cast<uint64_t>(emb->at("offset").i()), got_emb.data(), got_emb.size(), err), "read embed");
        CHECK(rd.read_at(rd.header().sections[1].file_offset + static_cast<uint64_t>(inj->at("offset").i()), got_inj.data(), got_inj.size() * sizeof(float), err), "read inj F32");
        CHECK(got_emb == tr.embed_s8k, "embed_tokens byte-for-byte identical");
        for (uint32_t r = 0; r < 4u; ++r) {
            decode_s8k_row(tr.inj_s8k.data() + r * (tr.D / 256u) * 262u, tr.D, ref_inj.data() + r * tr.D, false);
        }
        CHECK(std::memcmp(got_inj.data(), ref_inj.data(), got_inj.size() * sizeof(float)) == 0,
              "block_inject_weight F32 100%% bit-exact (0.0 ULP) vs exact S8_K decode");
    }

    // 2e. Verify swizzled in_proj_qkv & lm_head parity against original S8_K
    std::vector<uint8_t> lm_head_tiled;
    {
        const JVal* qkv = find_tensor_json(trunk, "model.language_model.layers.0.linear_attn.in_proj_qkv.weight");
        const JVal* lmh = find_tensor_json(trunk, "lm_head.weight");
        CHECK(qkv && qkv->at("format").str() == "S8_K_T16" && qkv->at("tile_layout_id").i() == 2, "qkv swizzled S8_K_T16");
        CHECK(lmh && lmh->at("format").str() == "S8_K_T16" && lmh->at("tile_layout_id").i() == 2, "lm_head swizzled S8_K_T16");
        CHECK((static_cast<uint64_t>(qkv->at("offset").i()) % 128u) == 0, "qkv 128 B aligned in Sec 1");
        CHECK((static_cast<uint64_t>(lmh->at("offset").i()) % 128u) == 0, "lm_head 128 B aligned in Sec 1");

        std::vector<uint8_t> qkv_tiled(static_cast<size_t>(qkv->at("bytes").i()));
        lm_head_tiled.resize(static_cast<size_t>(lmh->at("bytes").i()));
        CHECK(rd.read_at(rd.header().sections[1].file_offset + static_cast<uint64_t>(qkv->at("offset").i()), qkv_tiled.data(), qkv_tiled.size(), err), "read qkv tiled");
        CHECK(rd.read_at(rd.header().sections[1].file_offset + static_cast<uint64_t>(lmh->at("offset").i()), lm_head_tiled.data(), lm_head_tiled.size(), err), "read lmh tiled");

        std::mt19937 rng(777);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> x(tr.D);
        double xsq = 0.0;
        for (float& v : x) { v = nd(rng); xsq += v * v; }
        for (float& v : x) v /= static_cast<float>(std::sqrt(xsq));

        float max_err = 0.0f;
        for (uint32_t r = 0; r < 64u; ++r) {
            const auto vr = verify_s8k_row_vs_tile16x64(tr.qkv_s8k.data() + r * (tr.D / 256u) * 262u, qkv_tiled.data(), 64, tr.D, r);
            CHECK(vr.int8_mismatches == 0, "qkv int8 exact row %u", r);
            const float d0 = dot_s8k_row(tr.qkv_s8k.data() + r * (tr.D / 256u) * 262u, tr.D, x.data());
            const float d1 = dot_tile16x64_row(qkv_tiled.data(), 64, tr.D, r, x.data());
            max_err = std::max(max_err, std::fabs(d0 - d1));
        }
        CHECK(max_err <= 1e-5f, "qkv FP16 dot parity <= 1e-5 (got %.3e)", max_err);
    }

    // 2f. Verify STRP physical ordering & inv_sxd parity on all 8 routed experts
    {
        const auto& dir = rd.expert_directory();
        CHECK(dir.size() == tr.n_layers * tr.n_exp, "repacked expert count");
        uint64_t expected_off = 0;
        for (size_t i = 0; i < tr.expected_strp_order.size(); ++i) {
            const uint32_t k = tr.expected_strp_order[i];
            CHECK(dir[k].body_offset == expected_off, "STRP order mismatch at rank %zu (expert %u: off=%llu expected=%llu)",
                  i, k, static_cast<unsigned long long>(dir[k].body_offset), static_cast<unsigned long long>(expected_off));
            CHECK((dir[k].flags & STRATA_EXPERT_FLAG_INV_SXD) != 0, "STRATA_EXPERT_FLAG_INV_SXD set on expert %u", k);
            expected_off += dir[k].body_bytes;

            std::vector<uint8_t> slab;
            CHECK(rd.read_expert_body(k, slab, err), "read expert body %u", k);
            CHECK(slab.size() == tr.expert_slabs[k].size(), "slab size unchanged");
            for (uint32_t c = 0; c < tr.I_moe; ++c) {
                uint16_t h_orig = 0, h_got = 0;
                std::memcpy(&h_orig, tr.expert_slabs[k].data() + c * 2u, 2);
                std::memcpy(&h_got, slab.data() + c * 2u, 2);
                CHECK(h_got == opt_invert_sxd_fp16(h_orig), "inv_sxd exact match expert %u ch %u", k, c);
                const float s_orig = opt_fp16_to_fp32(h_orig);
                const float s_inv  = opt_fp16_to_fp32(h_got);
                const float test_act = 3.25f;
                const float rel = std::fabs(test_act * s_inv - test_act / s_orig) / std::fabs(test_act / s_orig);
                CHECK(rel <= 6e-4f, "inv_sxd math parity expert %u ch %u rel=%g", k, c, rel);
            }
            const size_t sxd_bytes = static_cast<size_t>(tr.I_moe) * 2u;
            CHECK(std::memcmp(slab.data() + sxd_bytes, tr.expert_slabs[k].data() + sxd_bytes, slab.size() - sxd_bytes) == 0,
                  "expert %u W_gu/W_dn payload byte-identical", k);
        }
    }

    // 2g. Verify --slim-aux Section 2 pruning
    {
        CHECK(find_tensor_json(sec2_tbl, "embed_lookahead_L0_L5_s8k") != nullptr, "retained embed_lookahead_L0_L5_s8k");
        CHECK(find_tensor_json(sec2_tbl, "top64k_screen_ids_i32") != nullptr, "retained top64k_screen_ids_i32");
        CHECK(find_tensor_json(sec2_tbl, kSec2LmHeadCsNorms) != nullptr, "emitted lm_head_cs_err_norms_fp16");
        CHECK(find_tensor_json(sec2_tbl, kSec2LmHeadCsProxy) != nullptr, "emitted lm_head_cs_q4_proxy");
        CHECK(find_tensor_json(sec2_tbl, "alpha_stream_bf16") == nullptr, "dropped alpha_stream_bf16");
        CHECK(find_tensor_json(sec2_tbl, "hc_lookahead_k2_s8k") == nullptr, "dropped hc_lookahead_k2_s8k");
        CHECK(find_tensor_json(sec2_tbl, "dfly_screen_head_s4k") == nullptr, "dropped dfly_screen_head_s4k");
        CHECK(find_tensor_json(sec2_tbl, "ple_hot_seed_q8_0") == nullptr, "dropped ple_hot_seed_q8_0");

        const JVal* la = find_tensor_json(sec2_tbl, "embed_lookahead_L0_L5_s8k");
        std::vector<uint8_t> got_la(static_cast<size_t>(la->at("bytes").i()));
        CHECK(rd.read_at(rd.header().sections[2].file_offset + static_cast<uint64_t>(la->at("offset").i()), got_la.data(), got_la.size(), err), "read lookahead");
        CHECK(got_la == tr.lookahead_l05, "embed_lookahead_L0_L5_s8k byte-identical");
    }

    // 2h. Verify Cauchy-Schwarz lm_head bound: 0 false prunes across 1,000 random queries!
    {
        const JVal* norms_j = find_tensor_json(sec2_tbl, kSec2LmHeadCsNorms);
        const JVal* proxy_j = find_tensor_json(sec2_tbl, kSec2LmHeadCsProxy);
        CHECK(norms_j && proxy_j, "found lm_head CS tensors in Sec 2");
        const uint64_t s2_off = rd.header().sections[2].file_offset;

        std::vector<uint16_t> err_norms(tr.V);
        CHECK(static_cast<uint64_t>(norms_j->at("bytes").i()) == static_cast<uint64_t>(tr.V) * 2u, "norms byte size == V*2");
        CHECK(rd.read_at(s2_off + static_cast<uint64_t>(norms_j->at("offset").i()), err_norms.data(), tr.V * 2u, err), "read norms");

        std::vector<uint8_t> proxy_blob(static_cast<size_t>(proxy_j->at("bytes").i()));
        CHECK(rd.read_at(s2_off + static_cast<uint64_t>(proxy_j->at("offset").i()), proxy_blob.data(), proxy_blob.size(), err), "read proxy");
        LmHeadCsProxyHeader cs_hdr{};
        std::memcpy(&cs_hdr, proxy_blob.data(), sizeof(cs_hdr));
        CHECK(validate_lm_head_cs_header(cs_hdr, proxy_blob.size()), "valid LmHeadCsProxyHeader");

        // Pre-decode exact stored lm_head rows (from S8_K_T16) so we can also construct adversarial residual queries!
        std::vector<std::vector<float>> w_rows(tr.V, std::vector<float>(tr.D));
        for (uint32_t r = 0; r < tr.V; ++r) {
            decode_tile16x64_row(lm_head_tiled.data(), tr.V, tr.D, r, w_rows[r].data());
        }

        std::mt19937 rng(98765);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        uint64_t bound_violations = 0;
        uint64_t false_prunes_top1 = 0;
        uint64_t false_prunes_top8 = 0;
        uint64_t peaked_pruned_rows = 0;
        uint64_t peaked_total_rows = 0;

        constexpr int kNumQueries = 1000;
        std::vector<float> x(tr.D), exact_dots(tr.V), ubs(tr.V);
        for (int q = 0; q < kNumQueries; ++q) {
            if (q < 400) {
                // Peaked query aligned to a random target row + noise (simulates real decode hidden state)
                const uint32_t target = 2u + (rng() % (tr.V - 2u));
                for (uint32_t j = 0; j < tr.D; ++j) x[j] = w_rows[target][j] * 6.0f + nd(rng) * 0.02f;
            } else if (q < 800) {
                // Isotropic Gaussian query with varying scale
                const float scale = (q % 2 == 0) ? 1.0f : 17.5f;
                for (uint32_t j = 0; j < tr.D; ++j) x[j] = nd(rng) * scale;
            } else {
                // Adversarial query aligned directly to (w_target - w_hat_target) to stress-test exact Cauchy-Schwarz tightness!
                const uint32_t target = rng() % tr.V;
                const uint32_t nsb = tr.D / 256u, kt = tr.D / kOptTileK;
                const uint32_t tm = target >> 4, r = target & 15u;
                const uint16_t* sc_ptr = reinterpret_cast<const uint16_t*>(proxy_blob.data() + cs_hdr.scales_offset);
                const uint8_t* wt_ptr = proxy_blob.data() + cs_hdr.weights_offset;
                for (uint32_t sb = 0; sb < nsb; ++sb) {
                    const float sc = opt_fp16_to_fp32(sc_ptr[(static_cast<size_t>(tm) * nsb + sb) * kOptTileM + r]);
                    for (uint32_t g = 0; g < 4u; ++g) {
                        const uint8_t* tile = wt_ptr + (static_cast<size_t>(tm) * kt + sb * 4u + g) * kOptTileBytesQ4;
                        for (uint32_t s = 0; s < 4u; ++s) {
                            const uint8_t* rp = tile + s * 128u + r * 8u;
                            for (uint32_t b = 0; b < 8u; ++b) {
                                const uint32_t j0 = sb * 256u + g * 64u + s * 16u + b;
                                const uint32_t j1 = j0 + 8u;
                                const float wh0 = sc * static_cast<float>(static_cast<int>(rp[b] & 0x0Fu) - 8);
                                const float wh1 = sc * static_cast<float>(static_cast<int>(rp[b] >> 4) - 8);
                                x[j0] = w_rows[target][j0] - wh0;
                                x[j1] = w_rows[target][j1] - wh1;
                            }
                        }
                    }
                }
            }

            double xsq = 0.0;
            for (float v : x) xsq += static_cast<double>(v) * static_cast<double>(v);
            const float x_norm = static_cast<float>(std::sqrt(xsq));

            for (uint32_t i = 0; i < tr.V; ++i) {
                exact_dots[i] = dot_tile16x64_row(lm_head_tiled.data(), tr.V, tr.D, i, x.data());
                ubs[i] = lm_head_cs_upper_bound(proxy_blob.data(), err_norms.data(), i, x.data(), x_norm);
                if (ubs[i] < exact_dots[i]) ++bound_violations;
            }

            // Compute exact top-1 and top-8 thresholds
            std::vector<float> sorted = exact_dots;
            std::sort(sorted.begin(), sorted.end(), std::greater<float>());
            const float tau1 = sorted[0];
            const float tau8 = sorted[7];
            for (uint32_t i = 0; i < tr.V; ++i) {
                if (ubs[i] < tau1) {
                    if (exact_dots[i] >= tau1) ++false_prunes_top1;
                    if (q < 400) ++peaked_pruned_rows;
                }
                if (ubs[i] < tau8 && exact_dots[i] >= tau8) ++false_prunes_top8;
            }
            if (q < 400) peaked_total_rows += tr.V;
        }

        const double prune_pct = 100.0 * static_cast<double>(peaked_pruned_rows) / static_cast<double>(peaked_total_rows);
        CHECK(bound_violations == 0, "Cauchy-Schwarz upper-bound violations across 1,000 queries: %llu",
              static_cast<unsigned long long>(bound_violations));
        CHECK(false_prunes_top1 == 0, "Cauchy-Schwarz top-1 false prunes: %llu",
              static_cast<unsigned long long>(false_prunes_top1));
        CHECK(false_prunes_top8 == 0, "Cauchy-Schwarz top-8 false prunes: %llu",
              static_cast<unsigned long long>(false_prunes_top8));
        CHECK(prune_pct > 75.0, "Cauchy-Schwarz peaked pruning efficiency too low: %.1f%%", prune_pct);
        std::printf("  [PASS] Cauchy-Schwarz lm_head: 1,000 queries x %u rows = 0 violations, 0 false prunes, %.1f%% peaked skip\n",
                    tr.V, prune_pct);
    }

    // 2i. Verify MTP sidecar repack (2 MiB alignment, NO S_xd corruption!)
    {
        StrataFileReader mrd;
        CHECK(mrd.open(mtp_out.string(), err), "open repacked mtp: %s", err.c_str());
        CHECK(mrd.has_2m_aligned_weights(), "mtp 2 MiB aligned");
        CHECK(!mrd.sxd_is_inv(), "mtp sxd_is_inv==false (no S_xd prefix)");
        CHECK(mrd.expert_directory().size() == tr.n_exp, "mtp expert count");
        for (uint32_t e = 0; e < tr.n_exp; ++e) {
            std::vector<uint8_t> slab;
            CHECK(mrd.read_expert_body(e, slab, err), "read mtp expert %u", e);
            CHECK(slab == tr.mtp_slabs[e], "mtp expert %u slab byte-identical (no S_xd corruption)", e);
        }
        std::printf("  [PASS] MTP sidecar repack (2 MiB aligned, zero S_xd corruption)\n");
    }

    // 2j. Verify idempotence: repacking main_out -> main_out2 does NOT double-invert S_xd!
    {
        const std::string cmd2 = repack_bin + " --in " + main_out.string() + " --out " + main_out2.string() + " --verify > /dev/null";
        CHECK(run_cmd(cmd2) == 0, "idempotent second repack failed");
        StrataFileReader rd2;
        CHECK(rd2.open(main_out2.string(), err), "open idempotent repacked file: %s", err.c_str());
        CHECK(rd2.tile_layout_id() == TILE_LAYOUT_16x64_W32_SOA, "idem tile_layout_id==2");
        CHECK(rd2.opt_metadata().swizzled_tensors == 2u, "idem swizzled_tensors==2");
        CHECK(rd2.opt_metadata().decoded_f32_tensors == 1u, "idem decoded_f32_tensors==1");
        CHECK(rd2.opt_metadata().kept_row_major_s8k == 1u, "idem kept_row_major_s8k==1");
        CHECK(rd2.sxd_is_inv(), "idem sxd_is_inv==true");
        CHECK(rd2.has_lm_head_cs(), "idem has_lm_head_cs==true");
        for (uint32_t k = 0; k < tr.n_layers * tr.n_exp; ++k) {
            std::vector<uint8_t> s1, s2;
            CHECK(rd.read_expert_body(k, s1, err) && rd2.read_expert_body(k, s2, err), "read idem expert %u", k);
            CHECK(s1 == s2, "idem expert %u NOT double-inverted", k);
        }
        std::printf("  [PASS] Idempotent repack (no S_xd double-inversion, preserved lm_head CS)\n");
    }

    // 2k. Verify --experts-q4 (Balanced-v3 -> balanced-q4): S4_K bit-exact, S5/S6/S8 -> S4_K low MSE
    {
        const uint32_t D = 256, I = 256, n_exp = 4;
        const uint64_t nsb_gu = (2ull * I * D) / 256ull;
        const uint64_t nsb_dn = (static_cast<uint64_t>(D) * I) / 256ull;
        const int gu_codes[4] = {4, 4, 5, 6};
        const int dn_codes[4] = {4, 5, 6, 8};

        std::mt19937 rng(20261216);
        std::normal_distribution<float> nd(0.0f, 0.04f);
        std::uniform_real_distribution<float> sd(0.75f, 1.5f);

        std::vector<std::vector<uint8_t>> src_slabs(n_exp);
        std::vector<StrataExpertEntry> b_dir(n_exp);
        std::vector<uint8_t> b_sec4;
        for (uint32_t e = 0; e < n_exp; ++e) {
            const int gc = gu_codes[e], dc = dn_codes[e];
            const size_t gc_b = static_cast<size_t>(sk_sb_bytes(gc));
            const size_t dc_b = static_cast<size_t>(sk_sb_bytes(dc));
            const uint64_t dn_off = 2ull * I + nsb_gu * gc_b;
            const uint64_t body_b = opt_align_up(dn_off + nsb_dn * dc_b, STRATA_PAGE_SIZE_16K);
            std::vector<uint8_t> slab(static_cast<size_t>(body_b), 0);
            for (uint32_t c = 0; c < I; ++c) {
                const uint16_t h = opt_fp32_to_fp16_rn(sd(rng));
                std::memcpy(slab.data() + c * 2u, &h, 2);
            }
            float buf[256];
            for (uint64_t sb = 0; sb < nsb_gu; ++sb) {
                for (float& v : buf) v = nd(rng);
                encode_sk_sb_ref(buf, gc, slab.data() + 2u * I + sb * gc_b);
            }
            for (uint64_t sb = 0; sb < nsb_dn; ++sb) {
                for (float& v : buf) v = nd(rng);
                encode_sk_sb_ref(buf, dc, slab.data() + dn_off + sb * dc_b);
            }
            b_dir[e].expert_id = static_cast<uint16_t>(e);
            b_dir[e].gu_code_id = static_cast<uint8_t>(gc);
            b_dir[e].dn_code_id = static_cast<uint8_t>(dc);
            b_dir[e].flags = 1;
            b_dir[e].body_offset = b_sec4.size();
            b_dir[e].body_bytes = static_cast<uint32_t>(body_b);
            b_dir[e].dn_offset = static_cast<uint32_t>(dn_off);
            src_slabs[e] = slab;
            b_sec4.insert(b_sec4.end(), slab.begin(), slab.end());
        }
        std::vector<uint8_t> b_sec3(n_exp * sizeof(StrataExpertEntry));
        std::memcpy(b_sec3.data(), b_dir.data(), b_sec3.size());
        std::vector<uint8_t> b_sec1(D * 4, 0x3F);
        std::vector<uint8_t> b_sec5(4096, 0x55);
        const std::string bal_man =
            "{\"format\":\"strata_v1.2\",\"optimization_version\":\"v3_antiloop_langdrift_wsp_qat\","
            "\"model_name\":\"Qwen4-35B-A3B-Balanced\",\"tier\":\"balanced\",\"geometry\":\"q4_lite\","
            "\"fwht_block\":128,\"page_align_bytes\":16384,"
            "\"config\":{\"model_type\":\"qwen4_moe\",\"text_config\":{\"num_hidden_layers\":1,"
            "\"hidden_size\":256,\"vocab_size\":256,\"moe_intermediate_size\":256,\"num_experts\":4}},"
            "\"trunk_tensors\":[{\"name\":\"model.language_model.norm.weight\",\"format\":\"F32\",\"shape\":[256],\"offset\":0,\"bytes\":1024}]}";
        const fs::path bal_in  = src_dir / "Qwen4-35B-A3B-Balanced-v3.strata";
        const fs::path bal_out = out_dir / "Qwen4-35B-A3B-Balanced-v3-Q4.strata";
        write_strata_v12_file(bal_in, TILE_LAYOUT_ROW_MAJOR_16K, b_sec1, {}, b_sec3, b_sec4, b_sec5, bal_man);

        const std::string cmd_q4 = repack_bin + " --in " + bal_in.string() + " --out " + bal_out.string() +
                                   " --experts-q4 --verify > /dev/null";
        CHECK(run_cmd(cmd_q4) == 0, "strata_repack --experts-q4 failed");

        StrataFileReader brd;
        CHECK(brd.open(bal_out.string(), err), "open balanced-q4: %s", err.c_str());
        CHECK(brd.has_2m_aligned_weights(), "balanced-q4 2 MiB aligned");
        CHECK(brd.opt_metadata().experts_q4, "balanced-q4 opt_metadata.experts_q4==true");
        CHECK(brd.sxd_is_inv(), "balanced-q4 sxd_is_inv==true");
        CHECK(brd.expert_directory().size() == n_exp, "balanced-q4 expert count");

        double max_rel_mse = 0.0;
        const uint64_t q4_dn_off = 2ull * I + nsb_gu * 134ull;
        const uint64_t q4_body_b = opt_align_up(q4_dn_off + nsb_dn * 134ull, STRATA_PAGE_SIZE_16K);
        for (uint32_t e = 0; e < n_exp; ++e) {
            const auto& eo = brd.expert_directory()[e];
            CHECK(eo.gu_code_id == kOptSkCodeS4K && eo.dn_code_id == kOptSkCodeS4K, "expert %u uniform S4_K", e);
            CHECK(eo.dn_offset == q4_dn_off && eo.body_bytes == q4_body_b, "expert %u Q4 slab geometry", e);

            std::vector<uint8_t> out_slab;
            CHECK(brd.read_expert_body(e, out_slab, err), "read balanced-q4 expert %u", e);

            auto verify_mat = [&](uint64_t in_off, uint64_t out_off, uint64_t nsb, int src_code, const char* tag) {
                const size_t src_sb_b = static_cast<size_t>(sk_sb_bytes(src_code));
                if (src_code == kOptSkCodeS4K) {
                    CHECK(std::memcmp(src_slabs[e].data() + in_off, out_slab.data() + out_off, nsb * 134u) == 0,
                          "expert %u %s S4_K bit-exact preserved", e, tag);
                } else {
                    double mse = 0.0, ref_sq = 0.0;
                    float a[256], b[256];
                    for (uint64_t sb = 0; sb < nsb; ++sb) {
                        CHECK(decode_sk_sb_f32(src_slabs[e].data() + in_off + sb * src_sb_b, src_code, a), "decode src");
                        CHECK(decode_sk_sb_f32(out_slab.data() + out_off + sb * 134u, kOptSkCodeS4K, b), "decode q4");
                        for (int j = 0; j < 256; ++j) {
                            const double d = static_cast<double>(a[j]) - static_cast<double>(b[j]);
                            mse += d * d;
                            ref_sq += static_cast<double>(a[j]) * static_cast<double>(a[j]);
                        }
                    }
                    const double rel_mse = mse / std::max(ref_sq, 1e-12);
                    max_rel_mse = std::max(max_rel_mse, rel_mse);
                    CHECK(rel_mse < 0.01, "expert %u %s (code %d -> S4_K) rel_mse=%.5f >= 0.01", e, tag, src_code, rel_mse);
                }
            };
            verify_mat(2u * I, 2u * I, nsb_gu, gu_codes[e], "W_gu");
            verify_mat(b_dir[e].dn_offset, eo.dn_offset, nsb_dn, dn_codes[e], "W_dn");
        }
        std::printf("  [PASS] --experts-q4 (S4_K bit-exact preserved; S5/S6/S8->S4_K max rel_mse=%.5f)\n", max_rel_mse);
    }
}

}  // namespace

int main(int argc, char** argv) {
    const auto t0 = std::chrono::steady_clock::now();
    std::string repack_bin = "build/tools/strata_repack";
    std::string export_fixture;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--export-fixture" && i + 1 < argc) {
            export_fixture = argv[++i];
        } else if (a[0] != '-') {
            repack_bin = a;
        }
    }

    if (!export_fixture.empty()) {
        SyntheticTruth tr;
        build_synthetic_fixtures(export_fixture, tr);
        std::printf("Exported synthetic fixtures to %s\n", export_fixture.c_str());
        return g_fail ? 1 : 0;
    }

    std::printf("Running test_strata_repack (repack_bin=%s)...\n", repack_bin.c_str());
    test_opt_layout_primitives();

    const fs::path work_dir = fs::temp_directory_path() / ("test_strata_repack_" + std::to_string(::getpid()));
    test_end_to_end_repack(repack_bin, work_dir);
    std::error_code ec;
    fs::remove_all(work_dir, ec);

    const double elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (g_fail) {
        std::fprintf(stderr, "test_strata_repack: %d FAILED (%.1f ms)\n", g_fail, elapsed_ms);
        return 1;
    }
    std::printf("test_strata_repack: ALL CHECKS PASSED (%.1f ms)\n", elapsed_ms);
    return 0;
}
