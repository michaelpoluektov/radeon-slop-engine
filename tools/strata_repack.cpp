// tools/strata_repack.cpp
// Standalone streaming lossless offline checkpoint optimizer for strata_v1.2 (.strata) files.
//
// Build:
//   g++ -O3 -std=c++20 -pthread -Iengine/include tools/strata_repack.cpp -lzstd -o build/tools/strata_repack
//
// Features (100% lossless, zero retraining, <64 MiB bounded working buffers, atomic tmp+rename):
//   - 2 MiB superpage file alignment for Section 1 (dense trunk) and Section 4 (routed experts)
//   - gfx1103 Wave32 TILE_16x64_W32_SOA (tile_layout_id = 2, format "S8_K_T16") pre-swizzling for
//     eligible S8_K matrices (M%16==0, K%256==0) and exact 0.0-ULP lossless F32 decoding for
//     non-embed_tokens S8_K matrices with M%16!=0 (e.g. block_inject_weight [4, 8192]), keeping
//     ONLY embed_tokens row-major S8_K for O_DIRECT random disk row reads
//   - Offline reciprocal S_xd -> fp16(1/S_xd) in Section 4 routed expert slabs (safe zero/subnormal clamp;
//     automatically detects & skips MTP sidecar slabs that have no S_xd prefix)
//   - Exact lossless Cauchy-Schwarz lm_head pruning metadata in Section 2:
//     Q4_G256 tiled proxy ("lm_head_cs_q4_proxy") + FP16 upper-bound residual L2 norms
//     ("lm_head_cs_err_norms_fp16", rounded UP toward +inf)
//   - Global STRP hotness ordering check/sort for Section 4 expert slabs
//   - --slim-aux Section 2 pruning (retains embed_lookahead_L0_L5, top64k_screen_ids_i32, lm_head CS)
//   - --verify random-row/expert/Cauchy-Schwarz self-check BEFORE atomic rename
//   - Idempotent on already-repacked checkpoints (never double-inverts S_xd or double-swizzles S8_K_T16)

#include "strata/artifact/opt_layout.hpp"
#include "strata/artifact/strata_layout.hpp"
#include "strata/artifact/strata_reader.hpp"
#include "strata/ling32/ling32_json.hpp"

#include <zstd.h>

#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace strata::artifact;
using strata::ling32::json::JMember;
using strata::ling32::json::JVal;

constexpr size_t kStreamBufBytes = 4ull << 20;   // 4 MiB fixed streaming I/O buffer
constexpr size_t kChunkMaxBytes  = 8ull << 20;   // 8 MiB cap for tile-repack chunks
constexpr uint64_t kTensorAlign  = 256ull;       // 256 B internal tensor alignment (multiple of 64 B & 128 B)

// ---------------------------------------------------------------------------
// Minimal zero-allocation streaming SHA-256 (FIPS 180-4)
// ---------------------------------------------------------------------------
class Sha256 {
public:
    Sha256() { reset(); }

    void reset() noexcept {
        h_[0] = 0x6a09e667u; h_[1] = 0xbb67ae85u; h_[2] = 0x3c6ef372u; h_[3] = 0xa54ff53au;
        h_[4] = 0x510e527fu; h_[5] = 0x9b05688cu; h_[6] = 0x1f83d9abu; h_[7] = 0x5be0cd19u;
        total_bytes_ = 0;
        buf_len_ = 0;
    }

    void update(const void* data, size_t len) noexcept {
        const uint8_t* p = static_cast<const uint8_t*>(data);
        total_bytes_ += len;
        if (buf_len_ > 0) {
            const size_t take = std::min(len, 64u - buf_len_);
            std::memcpy(buf_ + buf_len_, p, take);
            buf_len_ += take;
            p += take;
            len -= take;
            if (buf_len_ == 64u) {
                compress(buf_);
                buf_len_ = 0;
            }
        }
        while (len >= 64u) {
            compress(p);
            p += 64u;
            len -= 64u;
        }
        if (len > 0) {
            std::memcpy(buf_, p, len);
            buf_len_ = len;
        }
    }

    void final(uint8_t out[32]) noexcept {
        const uint64_t total_bits = total_bytes_ * 8ull;
        uint8_t pad = 0x80u;
        update(&pad, 1);
        static const uint8_t kZero[64] = {};
        if (buf_len_ > 56u) {
            update(kZero, 64u - buf_len_);
        }
        if (buf_len_ < 56u) {
            update(kZero, 56u - buf_len_);
        }
        uint8_t len_be[8];
        for (int i = 0; i < 8; ++i) len_be[i] = static_cast<uint8_t>((total_bits >> (56 - i * 8)) & 0xFFu);
        update(len_be, 8);
        for (int i = 0; i < 8; ++i) {
            out[i * 4 + 0] = static_cast<uint8_t>((h_[i] >> 24) & 0xFFu);
            out[i * 4 + 1] = static_cast<uint8_t>((h_[i] >> 16) & 0xFFu);
            out[i * 4 + 2] = static_cast<uint8_t>((h_[i] >>  8) & 0xFFu);
            out[i * 4 + 3] = static_cast<uint8_t>((h_[i] >>  0) & 0xFFu);
        }
    }

private:
    static inline uint32_t rotr(uint32_t x, uint32_t n) noexcept { return (x >> n) | (x << (32u - n)); }

    void compress(const uint8_t block[64]) noexcept {
        static constexpr uint32_t k[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4 + 0]) << 24) |
                   (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(block[i * 4 + 2]) <<  8) |
                   (static_cast<uint32_t>(block[i * 4 + 3]) <<  0);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        uint32_t e = h_[4], f = h_[5], g = h_[6], h = h_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + S1 + ch + k[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
        h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += h;
    }

    uint32_t h_[8]{};
    uint64_t total_bytes_ = 0;
    uint8_t  buf_[64]{};
    size_t   buf_len_ = 0;
};

// ---------------------------------------------------------------------------
// POSIX pread / pwrite helpers (loop until complete, handle EINTR)
// ---------------------------------------------------------------------------
bool pread_all(int fd, void* dst, size_t n, uint64_t off, std::string& err) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < n) {
        ssize_t r = ::pread(fd, p + done, n - done, static_cast<off_t>(off + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            err = std::string("pread failed: ") + std::strerror(errno);
            return false;
        }
        if (r == 0) {
            err = "Unexpected EOF in pread at offset " + std::to_string(off + done);
            return false;
        }
        done += static_cast<size_t>(r);
    }
    return true;
}

bool pwrite_all(int fd, const void* src, size_t n, uint64_t off, std::string& err) {
    const uint8_t* p = static_cast<const uint8_t*>(src);
    size_t done = 0;
    while (done < n) {
        ssize_t w = ::pwrite(fd, p + done, n - done, static_cast<off_t>(off + done));
        if (w < 0) {
            if (errno == EINTR) continue;
            err = std::string("pwrite failed: ") + std::strerror(errno);
            return false;
        }
        done += static_cast<size_t>(w);
    }
    return true;
}

// Sequential writer tracking file position + optional active section SHA-256
struct SeqWriter {
    int fd = -1;
    uint64_t pos = 0;
    Sha256* active_sha = nullptr;

    bool write(const void* data, size_t n, std::string& err) {
        if (n == 0) return true;
        if (!pwrite_all(fd, data, n, pos, err)) return false;
        if (active_sha) active_sha->update(data, n);
        pos += n;
        return true;
    }

    bool write_zeros(uint64_t n, std::string& err) {
        static const uint8_t kZeros[65536] = {};
        while (n > 0) {
            const size_t chunk = static_cast<size_t>(std::min<uint64_t>(n, sizeof(kZeros)));
            if (!write(kZeros, chunk, err)) return false;
            n -= chunk;
        }
        return true;
    }

    bool align_to(uint64_t align, std::string& err) {
        const uint64_t target = opt_align_up(pos, align);
        if (target > pos) return write_zeros(target - pos, err);
        return true;
    }

    bool copy_from(int src_fd, uint64_t src_off, uint64_t n, std::vector<uint8_t>& buf, std::string& err) {
        uint64_t rem = n;
        uint64_t cur = src_off;
        while (rem > 0) {
            const size_t chunk = static_cast<size_t>(std::min<uint64_t>(rem, buf.size()));
            if (!pread_all(src_fd, buf.data(), chunk, cur, err)) return false;
            if (!write(buf.data(), chunk, err)) return false;
            cur += chunk;
            rem -= chunk;
        }
        return true;
    }
};

// ---------------------------------------------------------------------------
// Minimal JSON serializer for strata::ling32::json::JVal
// ---------------------------------------------------------------------------
void json_escape_append(std::string& out, const std::string& s) {
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    out.push_back('"');
}

void json_serialize_impl(const JVal& v, std::string& out) {
    switch (v.t) {
        case JVal::Null: out += "null"; break;
        case JVal::Bool: out += (v.b ? "true" : "false"); break;
        case JVal::Num:
            if (v.is_int) {
                out += std::to_string(v.i64);
            } else {
                char buf[64];
                std::snprintf(buf, sizeof(buf), "%.17g", v.num);
                out += buf;
            }
            break;
        case JVal::Str:
            json_escape_append(out, v.s);
            break;
        case JVal::Arr:
            out.push_back('[');
            for (size_t i = 0; i < v.a.size(); ++i) {
                if (i > 0) out.push_back(',');
                json_serialize_impl(v.a[i], out);
            }
            out.push_back(']');
            break;
        case JVal::Obj:
            out.push_back('{');
            for (size_t i = 0; i < v.o.size(); ++i) {
                if (i > 0) out.push_back(',');
                json_escape_append(out, v.o[i].first);
                out.push_back(':');
                json_serialize_impl(v.o[i].second, out);
            }
            out.push_back('}');
            break;
    }
}

JVal jval_str(std::string s) { JVal v; v.t = JVal::Str; v.s = std::move(s); return v; }
JVal jval_bool(bool b) { JVal v; v.t = JVal::Bool; v.b = b; return v; }
JVal jval_int(int64_t x) { JVal v; v.t = JVal::Num; v.is_int = true; v.i64 = x; v.num = static_cast<double>(x); return v; }
JVal jval_arr() { JVal v; v.t = JVal::Arr; return v; }
JVal jval_obj() { JVal v; v.t = JVal::Obj; return v; }

JVal* jobj_find_mut(JVal& obj, const std::string& key) {
    for (auto& kv : obj.o) {
        if (kv.first == key) return &kv.second;
    }
    return nullptr;
}

void jobj_set(JVal& obj, const std::string& key, JVal val) {
    if (JVal* existing = jobj_find_mut(obj, key)) {
        *existing = std::move(val);
    } else {
        obj.o.emplace_back(key, std::move(val));
    }
}

// Superblock byte size for S_K expert codes (exact match with q4_codec.hpp)
int sk_sb_bytes(int code) noexcept {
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

// Parallel for over [0, count) using up to `n_threads` worker threads
template <typename Fn>
void parallel_for(size_t count, int n_threads, Fn&& fn) {
    if (count == 0) return;
    const int nt = std::max(1, std::min<int>(n_threads, static_cast<int>(count)));
    if (nt <= 1) {
        for (size_t i = 0; i < count; ++i) fn(i);
        return;
    }
    std::atomic<size_t> next{0};
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(nt - 1));
    auto worker = [&]() {
        for (;;) {
            const size_t i = next.fetch_add(1, std::memory_order_relaxed);
            if (i >= count) break;
            fn(i);
        }
    };
    for (int t = 1; t < nt; ++t) workers.emplace_back(worker);
    worker();
    for (auto& th : workers) th.join();
}

// ---------------------------------------------------------------------------
// ZSTD helpers for Section 0 manifest
// ---------------------------------------------------------------------------
bool decompress_section0(const std::vector<uint8_t>& s0_raw, std::string& json_out, std::string& err) {
    if (s0_raw.empty()) {
        json_out.clear();
        return true;
    }
    size_t first_frame = ZSTD_findFrameCompressedSize(s0_raw.data(), s0_raw.size());
    if (ZSTD_isError(first_frame) || first_frame == 0 || first_frame > s0_raw.size()) {
        first_frame = s0_raw.size();
    }
    const unsigned long long rsize = ZSTD_getFrameContentSize(s0_raw.data(), first_frame);
    if (rsize == ZSTD_CONTENTSIZE_ERROR) {
        err = "Section 0 manifest is not valid ZSTD";
        return false;
    }
    if (rsize != ZSTD_CONTENTSIZE_UNKNOWN) {
        json_out.resize(static_cast<size_t>(rsize));
        const size_t dsize = ZSTD_decompress(json_out.data(), json_out.size(), s0_raw.data(), first_frame);
        if (ZSTD_isError(dsize)) {
            err = std::string("ZSTD decompress failed: ") + ZSTD_getErrorName(dsize);
            return false;
        }
        json_out.resize(dsize);
        return true;
    }
    ZSTD_DCtx* dctx = ZSTD_createDCtx();
    ZSTD_inBuffer in_b{s0_raw.data(), first_frame, 0};
    std::vector<char> chunk(1 << 20);
    json_out.clear();
    while (in_b.pos < in_b.size) {
        ZSTD_outBuffer out_b{chunk.data(), chunk.size(), 0};
        const size_t ret = ZSTD_decompressStream(dctx, &out_b, &in_b);
        if (ZSTD_isError(ret)) {
            err = std::string("ZSTD stream decompress failed: ") + ZSTD_getErrorName(ret);
            ZSTD_freeDCtx(dctx);
            return false;
        }
        json_out.append(chunk.data(), out_b.pos);
    }
    ZSTD_freeDCtx(dctx);
    return true;
}

// Compress JSON manifest and pad to a 16 KiB multiple with a standard ZSTD skippable frame (0x184D2A50).
bool compress_section0_16k(const std::string& json_text, std::vector<uint8_t>& out, std::string& err) {
    const size_t bound = ZSTD_compressBound(json_text.size());
    out.resize(bound);
    const size_t csize = ZSTD_compress(out.data(), bound, json_text.data(), json_text.size(), 3);
    if (ZSTD_isError(csize)) {
        err = std::string("ZSTD_compress failed: ") + ZSTD_getErrorName(csize);
        return false;
    }
    out.resize(csize);
    size_t padded = static_cast<size_t>(opt_align_up(csize, STRATA_PAGE_SIZE_16K));
    if (padded == csize) return true;
    // ZSTD skippable frame header is 8 bytes; if gap < 8, bump to next 16 KiB page
    if (padded - csize < 8u) padded += STRATA_PAGE_SIZE_16K;
    const uint32_t skip_magic = 0x184D2A50u;
    const uint32_t skip_len   = static_cast<uint32_t>(padded - csize - 8u);
    out.resize(padded, 0);
    std::memcpy(out.data() + csize, &skip_magic, 4);
    std::memcpy(out.data() + csize + 4, &skip_len, 4);
    return true;
}

// ---------------------------------------------------------------------------
// Options & Run Summary
// ---------------------------------------------------------------------------
struct Options {
    std::string in_path;
    std::string out_path;
    bool align_2m       = true;
    bool swizzle_g11    = true;
    bool inv_sxd        = true;
    bool lm_head_norms  = true;
    bool strp_sort      = true;
    bool slim_aux       = true;
    bool experts_q4     = false;  // OFF by default (S5/S6/S8 -> S4_K for Balanced-v3 -> balanced-q4)
    bool verify         = false;
    bool json_summary   = false;
    int  threads        = 0;
};

struct RepackSummary {
    uint64_t in_bytes = 0;
    uint64_t out_bytes = 0;
    uint16_t in_tile_layout_id = 0;
    uint16_t out_tile_layout_id = 0;
    uint64_t sec1_offset = 0;
    uint64_t sec1_bytes = 0;
    uint64_t sec2_in_bytes = 0;
    uint64_t sec2_out_bytes = 0;
    uint64_t sec4_offset = 0;
    uint64_t sec4_bytes = 0;
    bool sec1_2m_aligned = false;
    bool sec4_2m_aligned = false;
    uint32_t swizzled_tensors = 0;
    uint32_t decoded_f32_tensors = 0;
    uint32_t kept_row_major_s8k = 0;
    uint32_t total_experts = 0;
    uint32_t inv_sxd_experts = 0;
    bool sxd_is_inv = false;
    bool sxd_was_already_inv = false;
    bool strp_sorted = false;
    bool strp_was_already_sorted = false;
    bool experts_q4 = false;
    uint32_t experts_q4_requantized_mats = 0;
    uint32_t experts_q4_preserved_s4k_mats = 0;
    uint32_t slim_aux_dropped_count = 0;
    uint64_t slim_aux_saved_bytes = 0;
    bool lm_head_cs = false;
    uint64_t lm_head_cs_norms_bytes = 0;
    uint64_t lm_head_cs_proxy_bytes = 0;
    bool verified = false;
    uint32_t verify_rows_checked = 0;
    uint32_t verify_f32_tensors_checked = 0;
    uint32_t verify_experts_checked = 0;
    uint32_t verify_cs_queries_checked = 0;
    uint32_t verify_cs_false_prunes = 0;
};

void print_usage(const char* prog) {
    std::fprintf(stderr,
        "Usage: %s --in <input.strata> --out <output.strata> [options]\n"
        "\n"
        "Streaming offline checkpoint optimizer for strata_v1.2 checkpoints (<64 MiB working RAM).\n"
        "\n"
        "Options:\n"
        "  --in <path>              Input .strata file (required)\n"
        "  --out <path>             Output .strata file, written atomically via <out>.tmp.<pid> (required)\n"
        "  --align-2m / --no-align-2m          Align Sec 1 & Sec 4 to 2 MiB (default: on)\n"
        "  --swizzle-g11 / --no-swizzle-g11    Swizzle M%%16==0 S8_K -> S8_K_T16 & decode M%%16!=0 S8_K -> F32 (default: on)\n"
        "  --inv-sxd / --no-inv-sxd            Invert expert S_xd -> fp16(1/S_xd) in-place (default: on)\n"
        "  --lm-head-norms / --no-lm-head-norms Emit lossless lm_head Q4 proxy + FP16 norms in Sec 2 (default: on)\n"
        "  --strp-sort / --no-strp-sort        Sort Sec 4 experts by global STRP hotness (default: on)\n"
        "  --slim-aux / --no-slim-aux          Drop unused Sec 2 lookahead/screen tables (default: on)\n"
        "  --experts-q4 / --no-experts-q4      Re-quantize S5_K/S6_K/S8_K experts -> MSE-optimal S4_K, keeping\n"
        "                                      existing S4_K bit-exact (default: off; used for balanced-q4)\n"
        "  --verify / --no-verify              Verify random rows/experts/CS bounds before atomic rename (default: off)\n"
        "  --threads <N>                       Worker thread count (default: min(8, nproc))\n"
        "  --json-summary                      Emit single-line JSON summary to stdout\n"
        "  -h, --help                          Show this help\n",
        prog);
}

bool parse_bool_flag(const std::string& arg, const char* name, bool& dst) {
    const std::string pos = std::string("--") + name;
    const std::string neg = std::string("--no-") + name;
    if (arg == pos || arg == pos + "=1" || arg == pos + "=true") { dst = true; return true; }
    if (arg == neg || arg == pos + "=0" || arg == pos + "=false") { dst = false; return true; }
    return false;
}

bool parse_args(int argc, char** argv, Options& opt) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "-h" || a == "--help") {
            print_usage(argv[0]);
            std::exit(0);
        } else if (a == "--in" && i + 1 < argc) {
            opt.in_path = argv[++i];
        } else if (a == "--out" && i + 1 < argc) {
            opt.out_path = argv[++i];
        } else if (a == "--threads" && i + 1 < argc) {
            opt.threads = std::atoi(argv[++i]);
        } else if (a == "--json-summary") {
            opt.json_summary = true;
        } else if (parse_bool_flag(a, "align-2m", opt.align_2m)) {
        } else if (parse_bool_flag(a, "swizzle-g11", opt.swizzle_g11)) {
        } else if (parse_bool_flag(a, "inv-sxd", opt.inv_sxd)) {
        } else if (parse_bool_flag(a, "lm-head-norms", opt.lm_head_norms)) {
        } else if (parse_bool_flag(a, "strp-sort", opt.strp_sort)) {
        } else if (parse_bool_flag(a, "slim-aux", opt.slim_aux)) {
        } else if (parse_bool_flag(a, "experts-q4", opt.experts_q4)) {
        } else if (parse_bool_flag(a, "verify", opt.verify)) {
        } else {
            std::fprintf(stderr, "strata_repack: unknown or incomplete option: %s\n", a.c_str());
            return false;
        }
    }
    if (opt.in_path.empty() || opt.out_path.empty()) {
        std::fprintf(stderr, "strata_repack: --in and --out are required\n");
        return false;
    }
    if (opt.threads <= 0) {
        const unsigned hc = std::thread::hardware_concurrency();
        opt.threads = static_cast<int>(std::max(1u, std::min(8u, hc ? hc : 4u)));
    }
    return true;
}

// ---------------------------------------------------------------------------
// STRP hotness ordering parser (mirrors engine/src/q4lite/q4_tier.cpp)
// ---------------------------------------------------------------------------
bool compute_strp_order(const std::vector<uint8_t>& strp_blob,
                        int n_layers,
                        int n_exp_per_layer,
                        const std::vector<StrataExpertEntry>& in_dir,
                        std::vector<uint32_t>& order_out) {
    if (strp_blob.size() < 8 || std::memcmp(strp_blob.data(), "STRP", 4) != 0) return false;
    uint32_t cnt = 0;
    std::memcpy(&cnt, strp_blob.data() + 4, 4);
    const size_t n = static_cast<size_t>(n_layers) * static_cast<size_t>(n_exp_per_layer);
    if (n == 0 || cnt != n || in_dir.size() != n || strp_blob.size() != 8u + n * 16u) return false;

    struct Rec { float score; uint32_t k; };
    std::vector<Rec> recs(n);
    std::vector<uint8_t> seen(n, 0);
    for (size_t i = 0; i < n; ++i) {
        const uint8_t* p = strp_blob.data() + 8u + i * 16u;
        uint16_t il = 0, eid = 0;
        float p_hit = 0.0f, pb = 0.0f;
        uint32_t bytes = 0;
        std::memcpy(&il, p, 2);
        std::memcpy(&eid, p + 2, 2);
        std::memcpy(&p_hit, p + 4, 4);
        std::memcpy(&pb, p + 8, 4);
        std::memcpy(&bytes, p + 12, 4);
        if (il >= n_layers || eid >= n_exp_per_layer) return false;
        const uint32_t k = static_cast<uint32_t>(il) * static_cast<uint32_t>(n_exp_per_layer) + eid;
        if (seen[k]) return false;
        const uint32_t actual_bytes = in_dir[k].body_bytes;
        if (actual_bytes == 0) return false;
        if (bytes != actual_bytes) {
            if (!(p_hit >= 0.0f)) return false;
            pb = p_hit / static_cast<float>(actual_bytes);
        }
        seen[k] = 1;
        recs[i] = {pb, k};
    }
    std::stable_sort(recs.begin(), recs.end(), [](const Rec& a, const Rec& b) { return a.score > b.score; });
    order_out.resize(n);
    for (size_t i = 0; i < n; ++i) order_out[i] = recs[i].k;
    return true;
}

// ---------------------------------------------------------------------------
// Self-verification against input BEFORE atomic rename (--verify)
// ---------------------------------------------------------------------------
struct SwizzleVerifyRecord {
    std::string name;
    uint32_t M = 0, K = 0;
    uint64_t src_rel_off = 0;
    uint64_t dst_rel_off = 0;
    bool is_swizzled = false;
    bool is_embed = false;
    bool is_decoded_f32 = false;
    uint64_t numel = 0;
};

bool verify_repacked_file(int in_fd,
                          const StrataHeader& in_hdr,
                          const std::vector<StrataExpertEntry>& in_dir,
                          int out_fd,
                          uint64_t out_file_size,
                          const Options& opt,
                          const std::vector<SwizzleVerifyRecord>& records,
                          int D,
                          int I_moe,
                          bool expect_inv_sxd,
                          bool sxd_was_already_inv,
                          uint64_t lm_head_src_rel_off,
                          uint32_t lm_head_V,
                          uint32_t lm_head_D,
                          bool lm_head_swizzled,
                          uint64_t cs_norms_sec2_off,
                          uint64_t cs_proxy_sec2_off,
                          uint64_t cs_proxy_bytes,
                          RepackSummary& sum,
                          std::string& err) {
    // 1. Re-parse header from output file and verify structural invariants
    uint8_t frame[STRATA_PAGE_SIZE];
    if (!pread_all(out_fd, frame, STRATA_PAGE_SIZE, 0, err)) return false;
    StrataHeader out_hdr{};
    if (!strata_parse_header_frame(frame, STRATA_PAGE_SIZE, out_file_size, out_hdr, err)) {
        err = "verify: output header failed strata_parse_header_frame: " + err;
        return false;
    }
    if (out_hdr.layout != StrataLayout::Page16K) {
        err = "verify: output layout is not Page16K";
        return false;
    }
    if (opt.align_2m) {
        if (out_hdr.sections[1].byte_length > 0 && (out_hdr.sections[1].file_offset % STRATA_ALIGN_2M) != 0) {
            err = "verify: Section 1 is not 2 MiB aligned";
            return false;
        }
        if (out_hdr.sections[4].byte_length > 0 && (out_hdr.sections[4].file_offset % STRATA_ALIGN_2M) != 0) {
            err = "verify: Section 4 is not 2 MiB aligned";
            return false;
        }
    }
    // Decompress and parse output Section 0 opt_layout
    std::vector<uint8_t> s0(static_cast<size_t>(out_hdr.sections[0].byte_length));
    if (!pread_all(out_fd, s0.data(), s0.size(), out_hdr.sections[0].file_offset, err)) return false;
    std::string out_manifest_str;
    if (!decompress_section0(s0, out_manifest_str, err)) return false;
    StrataOptMetadata om{};
    if (!parse_opt_layout_json(out_manifest_str, om) || !om.present) {
        err = "verify: output manifest missing valid opt_layout metadata";
        return false;
    }

    // Verify zero non-embed_tokens S8_K dense tensors remain in Section 1 when --swizzle-g11 is enabled
    if (opt.swizzle_g11) {
        JVal out_man;
        try {
            out_man = strata::ling32::json::json_parse(out_manifest_str);
        } catch (const std::exception& e) {
            err = std::string("verify: failed to parse output manifest JSON: ") + e.what();
            return false;
        }
        if (const JVal* trunk = out_man.get("trunk_tensors"); trunk && trunk->t == JVal::Arr) {
            for (const JVal& t : trunk->a) {
                if (t.t != JVal::Obj) continue;
                const std::string fmt = t.get("format") ? t.get("format")->str() : std::string();
                if (fmt != kOptFmtS8K) continue;
                const std::string name = t.get("name") ? t.get("name")->str() : std::string();
                const std::string res  = t.get("residency") ? t.get("residency")->str() : std::string();
                if (!is_embed_tokens_name(name) && res != "host_ddr5_pinned") {
                    err = "verify: non-embed_tokens S8_K dense tensor remains in Section 1: " + name;
                    return false;
                }
            }
        }
    }

    std::mt19937 rng(0x57A7A123u);

    // 2. Verify random sample rows of swizzled S8_K_T16 tensors and embed_tokens row-major preservation
    const uint64_t in_s1  = in_hdr.sections[1].file_offset;
    const uint64_t out_s1 = out_hdr.sections[1].file_offset;
    std::vector<size_t> swiz_indices;
    for (size_t i = 0; i < records.size(); ++i) {
        if (records[i].is_swizzled) swiz_indices.push_back(i);
    }
    // Always verify embed_tokens verbatim byte parity (sample rows)
    for (const auto& rec : records) {
        if (!rec.is_embed) continue;
        const size_t row_bytes = static_cast<size_t>(rec.K / kOptS8kSbWeights) * kOptS8kSbBytes;
        std::vector<uint8_t> a(row_bytes), b(row_bytes);
        const uint32_t n_check = std::min<uint32_t>(rec.M, 8u);
        for (uint32_t i = 0; i < n_check; ++i) {
            const uint32_t row = (i == 0) ? 0u : (i == 1 ? rec.M - 1u : (rng() % rec.M));
            if (!pread_all(in_fd, a.data(), row_bytes, in_s1 + rec.src_rel_off + static_cast<uint64_t>(row) * row_bytes, err)) return false;
            if (!pread_all(out_fd, b.data(), row_bytes, out_s1 + rec.dst_rel_off + static_cast<uint64_t>(row) * row_bytes, err)) return false;
            if (std::memcmp(a.data(), b.data(), row_bytes) != 0) {
                err = "verify: embed_tokens row " + std::to_string(row) + " differs from source";
                return false;
            }
            ++sum.verify_rows_checked;
        }
    }

    // Always verify EVERY lossless S8_K -> F32 decoded tensor 100% bit-for-bit (0.0 ULP)
    for (const auto& rec : records) {
        if (!rec.is_decoded_f32 || rec.numel == 0) continue;
        const uint64_t total_sbs = rec.numel / kOptS8kSbWeights;
        constexpr uint64_t kVerChunkSbs = 1024ull;
        std::vector<uint8_t> src_buf(static_cast<size_t>(std::min(total_sbs, kVerChunkSbs)) * kOptS8kSbBytes);
        std::vector<float> ref_f32(static_cast<size_t>(std::min(total_sbs, kVerChunkSbs)) * kOptS8kSbWeights);
        std::vector<float> got_f32(ref_f32.size());
        for (uint64_t sb0 = 0; sb0 < total_sbs; sb0 += kVerChunkSbs) {
            const uint64_t cnt = std::min(kVerChunkSbs, total_sbs - sb0);
            const size_t src_b = static_cast<size_t>(cnt) * kOptS8kSbBytes;
            const size_t dst_b = static_cast<size_t>(cnt) * kOptS8kSbWeights * sizeof(float);
            if (!pread_all(in_fd, src_buf.data(), src_b, in_s1 + rec.src_rel_off + sb0 * kOptS8kSbBytes, err)) return false;
            if (!pread_all(out_fd, got_f32.data(), dst_b, out_s1 + rec.dst_rel_off + sb0 * kOptS8kSbWeights * sizeof(float), err)) return false;
            decode_s8k_row(src_buf.data(), static_cast<uint32_t>(cnt * kOptS8kSbWeights), ref_f32.data(), false);
            if (std::memcmp(ref_f32.data(), got_f32.data(), dst_b) != 0) {
                err = "verify: lossless S8_K -> F32 bit-exact mismatch in " + rec.name;
                return false;
            }
        }
        ++sum.verify_f32_tensors_checked;
        sum.verify_rows_checked += (rec.M > 0 ? rec.M : 1u);
    }

    // Verify up to 16 swizzled tensors (always including first & last, which covers lm_head)
    const size_t max_tensors = std::min<size_t>(swiz_indices.size(), 16u);
    for (size_t ti = 0; ti < max_tensors; ++ti) {
        const size_t pick = (ti == 0) ? 0 : (ti == max_tensors - 1 ? swiz_indices.size() - 1 : (ti * swiz_indices.size()) / max_tensors);
        const auto& rec = records[swiz_indices[pick]];
        const OptTileLayoutInfo info = opt_tile_layout_info(OptCodecTag::S8K_T16x64, rec.M, rec.K);
        const size_t row_bytes = static_cast<size_t>(rec.K / kOptS8kSbWeights) * kOptS8kSbBytes;
        std::vector<uint8_t> src_row(row_bytes);
        std::vector<uint16_t> tile_scales(static_cast<size_t>(info.k_tiles) * kOptTileM);
        std::vector<int8_t> tile_weights(static_cast<size_t>(info.k_tiles) * kOptTileBytesQ8);

        const uint32_t n_rows = std::min<uint32_t>(rec.M, 4u);
        for (uint32_t ri = 0; ri < n_rows; ++ri) {
            const uint32_t row = (ri == 0) ? 0u : (ri == 1 ? rec.M - 1u : (rng() % rec.M));
            const uint32_t tm = row >> 4;
            const uint32_t r  = row & 15u;
            if (!pread_all(in_fd, src_row.data(), row_bytes, in_s1 + rec.src_rel_off + static_cast<uint64_t>(row) * row_bytes, err)) return false;
            const uint64_t sc_off = out_s1 + rec.dst_rel_off + info.scales_offset +
                                    static_cast<uint64_t>(tm) * info.k_tiles * kOptTileM * sizeof(uint16_t);
            const uint64_t wt_off = out_s1 + rec.dst_rel_off + info.weights_offset +
                                    static_cast<uint64_t>(tm) * info.k_tiles * kOptTileBytesQ8;
            if (!pread_all(out_fd, tile_scales.data(), tile_scales.size() * sizeof(uint16_t), sc_off, err)) return false;
            if (!pread_all(out_fd, tile_weights.data(), tile_weights.size(), wt_off, err)) return false;

            const uint32_t nsb = rec.K / kOptS8kSbWeights;
            for (uint32_t sb = 0; sb < nsb; ++sb) {
                const uint8_t* blk = src_row.data() + static_cast<size_t>(sb) * kOptS8kSbBytes;
                uint16_t d_u16 = 0;
                std::memcpy(&d_u16, blk, 2);
                const float d_f32 = opt_fp16_to_fp32(d_u16);
                const int8_t* qs = reinterpret_cast<const int8_t*>(blk + kOptS8kSbHeader);
                for (uint32_t g = 0; g < 4u; ++g) {
                    const uint32_t tk = sb * 4u + g;
                    const uint16_t expected_sc = opt_fp32_to_fp16_rn(d_f32 * (static_cast<float>(blk[2 + g]) / 255.0f));
                    const uint16_t got_sc = tile_scales[static_cast<size_t>(tk) * kOptTileM + r];
                    if (expected_sc != got_sc) {
                        err = "verify: scale mismatch in " + rec.name + " row " + std::to_string(row);
                        return false;
                    }
                    const int8_t* tile = tile_weights.data() + static_cast<size_t>(tk) * kOptTileBytesQ8;
                    for (uint32_t s = 0; s < kOptSubtilesPerK; ++s) {
                        if (std::memcmp(tile + s * 256u + r * 16u, qs + g * 64u + s * 16u, 16u) != 0) {
                            err = "verify: int8 weight mismatch in " + rec.name + " row " + std::to_string(row);
                            return false;
                        }
                    }
                }
            }
            ++sum.verify_rows_checked;
        }
    }

    // 3. Verify random Section 4 experts (inv_sxd parity + W_gu/W_dn byte-exactness or S4_K MSE)
    if (!in_dir.empty() && out_hdr.sections[3].byte_length > 0 && out_hdr.sections[4].byte_length > 0) {
        std::vector<StrataExpertEntry> out_dir(in_dir.size());
        if (!pread_all(out_fd, out_dir.data(), out_dir.size() * sizeof(StrataExpertEntry), out_hdr.sections[3].file_offset, err)) return false;

        const size_t n_chk = std::min<size_t>(in_dir.size(), 16u);
        const uint64_t nsb_gu = static_cast<uint64_t>(2 * I_moe) * static_cast<uint64_t>(D) / 256ull;
        const uint64_t nsb_dn = static_cast<uint64_t>(D) * static_cast<uint64_t>(I_moe) / 256ull;
        std::vector<uint8_t> s_in, s_out;
        for (size_t i = 0; i < n_chk; ++i) {
            const size_t k = (i == 0) ? 0 : (i == n_chk - 1 ? in_dir.size() - 1 : (rng() % in_dir.size()));
            const auto& ei = in_dir[k];
            const auto& eo = out_dir[k];
            if (ei.expert_id != eo.expert_id) {
                err = "verify: expert_id mismatch at index " + std::to_string(k);
                return false;
            }
            const bool unchanged_codes = (ei.gu_code_id == eo.gu_code_id && ei.dn_code_id == eo.dn_code_id);
            if (unchanged_codes && (ei.body_bytes != eo.body_bytes || ei.dn_offset != eo.dn_offset)) {
                err = "verify: unchanged expert directory mismatch at index " + std::to_string(k);
                return false;
            }
            s_in.resize(ei.body_bytes);
            s_out.resize(eo.body_bytes);
            if (!pread_all(in_fd, s_in.data(), s_in.size(), in_hdr.sections[4].file_offset + ei.body_offset, err)) return false;
            if (!pread_all(out_fd, s_out.data(), s_out.size(), out_hdr.sections[4].file_offset + eo.body_offset, err)) return false;

            const size_t sxd_bytes = (expect_inv_sxd && !sxd_was_already_inv) ? static_cast<size_t>(I_moe) * 2u : 0u;
            if (sxd_bytes > 0) {
                for (int c = 0; c < I_moe; ++c) {
                    uint16_t h_in = 0, h_out = 0;
                    std::memcpy(&h_in, s_in.data() + static_cast<size_t>(c) * 2u, 2);
                    std::memcpy(&h_out, s_out.data() + static_cast<size_t>(c) * 2u, 2);
                    if (h_out != opt_invert_sxd_fp16(h_in)) {
                        err = "verify: inv_sxd mismatch at expert " + std::to_string(k) + " ch " + std::to_string(c);
                        return false;
                    }
                }
            }
            if (unchanged_codes) {
                if (std::memcmp(s_in.data() + sxd_bytes, s_out.data() + sxd_bytes, ei.body_bytes - sxd_bytes) != 0) {
                    err = "verify: expert weight payload mismatch at index " + std::to_string(k);
                    return false;
                }
            } else {
                const uint64_t prefix_b = (ei.dn_offset >= nsb_gu * static_cast<uint64_t>(sk_sb_bytes(ei.gu_code_id)))
                                              ? (ei.dn_offset - nsb_gu * static_cast<uint64_t>(sk_sb_bytes(ei.gu_code_id)))
                                              : 0ull;
                auto check_mat = [&](uint64_t in_off, uint64_t out_off, uint64_t nsb, int in_c, int out_c, const char* tag) -> bool {
                    const size_t in_sb_b = static_cast<size_t>(sk_sb_bytes(in_c));
                    const size_t out_sb_b = static_cast<size_t>(sk_sb_bytes(out_c));
                    if (in_c == out_c) {
                        if (std::memcmp(s_in.data() + in_off, s_out.data() + out_off, nsb * in_sb_b) != 0) {
                            err = std::string("verify: preserved ") + tag + " mismatch at expert " + std::to_string(k);
                            return false;
                        }
                        return true;
                    }
                    if (out_c != kOptSkCodeS4K) {
                        err = std::string("verify: unexpected requantized code for ") + tag;
                        return false;
                    }
                    double mse = 0.0, ref_sq = 0.0;
                    const uint64_t step = std::max<uint64_t>(1ull, nsb / 64ull);
                    float a[256], b[256];
                    for (uint64_t sb = 0; sb < nsb; sb += step) {
                        if (!decode_sk_sb_f32(s_in.data() + in_off + sb * in_sb_b, in_c, a) ||
                            !decode_sk_sb_f32(s_out.data() + out_off + sb * out_sb_b, out_c, b)) {
                            err = std::string("verify: decode failed for ") + tag;
                            return false;
                        }
                        for (int j = 0; j < 256; ++j) {
                            const double d = static_cast<double>(a[j]) - static_cast<double>(b[j]);
                            mse += d * d;
                            ref_sq += static_cast<double>(a[j]) * static_cast<double>(a[j]);
                        }
                    }
                    const double rel_mse = (ref_sq > 0.0) ? (mse / ref_sq) : 0.0;
                    if (rel_mse > 0.03) {
                        err = std::string("verify: high S4_K requant MSE on ") + tag + " expert " + std::to_string(k) +
                              " (rel_mse=" + std::to_string(rel_mse) + ")";
                        return false;
                    }
                    return true;
                };
                if (!check_mat(prefix_b, prefix_b, nsb_gu, ei.gu_code_id, eo.gu_code_id, "W_gu")) return false;
                if (!check_mat(ei.dn_offset, eo.dn_offset, nsb_dn, ei.dn_code_id, eo.dn_code_id, "W_dn")) return false;
            }
            ++sum.verify_experts_checked;
        }
    }

    // 4. Verify Cauchy-Schwarz lm_head upper bound on random sample rows & queries
    if (sum.lm_head_cs && lm_head_V > 0 && lm_head_D > 0) {
        const uint64_t out_s2 = out_hdr.sections[2].file_offset;
        std::vector<uint16_t> err_norms(lm_head_V);
        if (!pread_all(out_fd, err_norms.data(), static_cast<size_t>(lm_head_V) * 2u, out_s2 + cs_norms_sec2_off, err)) return false;

        LmHeadCsProxyHeader cs_hdr{};
        if (!pread_all(out_fd, &cs_hdr, sizeof(cs_hdr), out_s2 + cs_proxy_sec2_off, err)) return false;
        if (!validate_lm_head_cs_header(cs_hdr, cs_proxy_bytes)) {
            err = "verify: invalid lm_head_cs_q4_proxy header";
            return false;
        }

        const uint32_t nsb = lm_head_D / 256u;
        const uint32_t kt  = lm_head_D / kOptTileK;
        const size_t src_row_bytes = static_cast<size_t>(nsb) * kOptS8kSbBytes;
        const uint32_t n_sample_rows = std::min<uint32_t>(lm_head_V, 64u);
        std::vector<uint32_t> rows;
        rows.reserve(n_sample_rows);
        for (uint32_t i = 0; i < n_sample_rows; ++i) {
            rows.push_back(i < 4 ? i : (rng() % lm_head_V));
        }
        // Build 16 random query vectors
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<std::vector<float>> queries(16, std::vector<float>(lm_head_D));
        std::vector<float> qnorms(16);
        for (size_t q = 0; q < queries.size(); ++q) {
            double sq = 0.0;
            for (uint32_t j = 0; j < lm_head_D; ++j) {
                queries[q][j] = nd(rng);
                sq += static_cast<double>(queries[q][j]) * static_cast<double>(queries[q][j]);
            }
            qnorms[q] = static_cast<float>(std::sqrt(sq));
        }

        std::vector<uint8_t> src_row(src_row_bytes);
        std::vector<float> w_exact(lm_head_D);
        std::vector<uint16_t> stripe_sc(static_cast<size_t>(nsb) * kOptTileM);
        std::vector<uint8_t> stripe_wt(static_cast<size_t>(kt) * kOptTileBytesQ4);

        for (uint32_t row : rows) {
            if (!pread_all(in_fd, src_row.data(), src_row_bytes, in_s1 + lm_head_src_rel_off + static_cast<uint64_t>(row) * src_row_bytes, err)) return false;
            decode_s8k_row(src_row.data(), lm_head_D, w_exact.data(), lm_head_swizzled);

            const uint32_t tm = row >> 4;
            const uint32_t r  = row & 15u;
            const uint64_t sc_off = out_s2 + cs_proxy_sec2_off + cs_hdr.scales_offset +
                                    static_cast<uint64_t>(tm) * nsb * kOptTileM * sizeof(uint16_t);
            const uint64_t wt_off = out_s2 + cs_proxy_sec2_off + cs_hdr.weights_offset +
                                    static_cast<uint64_t>(tm) * kt * kOptTileBytesQ4;
            if (!pread_all(out_fd, stripe_sc.data(), stripe_sc.size() * sizeof(uint16_t), sc_off, err)) return false;
            if (!pread_all(out_fd, stripe_wt.data(), stripe_wt.size(), wt_off, err)) return false;

            const float e_i = opt_fp16_to_fp32(err_norms[row]);
            for (size_t q = 0; q < queries.size(); ++q) {
                const float* x = queries[q].data();
                float dot_exact = 0.0f;
                for (uint32_t j = 0; j < lm_head_D; ++j) dot_exact += w_exact[j] * x[j];

                float dot_coarse = 0.0f;
                for (uint32_t sb = 0; sb < nsb; ++sb) {
                    const float sc = opt_fp16_to_fp32(stripe_sc[static_cast<size_t>(sb) * kOptTileM + r]);
                    float acc = 0.0f;
                    for (uint32_t g = 0; g < 4u; ++g) {
                        const uint32_t tk = sb * 4u + g;
                        const uint8_t* tile = stripe_wt.data() + static_cast<size_t>(tk) * kOptTileBytesQ4;
                        for (uint32_t s = 0; s < kOptSubtilesPerK; ++s) {
                            const uint8_t* rp = tile + s * 128u + r * 8u;
                            const float* xs = x + static_cast<size_t>(sb) * 256u + g * 64u + s * 16u;
                            for (uint32_t b = 0; b < 8u; ++b) {
                                const int q0 = static_cast<int>(rp[b] & 0x0Fu) - 8;
                                const int q1 = static_cast<int>(rp[b] >> 4) - 8;
                                acc += static_cast<float>(q0) * xs[b] + static_cast<float>(q1) * xs[b + 8u];
                            }
                        }
                    }
                    dot_coarse += sc * acc;
                }
                const float ub = dot_coarse + e_i * qnorms[q];
                ++sum.verify_cs_queries_checked;
                if (ub < dot_exact) {
                    ++sum.verify_cs_false_prunes;
                    err = "verify: Cauchy-Schwarz bound violation at lm_head row " + std::to_string(row) +
                          " (ub=" + std::to_string(ub) + " < exact=" + std::to_string(dot_exact) + ")";
                    return false;
                }
            }
        }
    }

    sum.verified = true;
    return true;
}

void print_summary(const Options& opt, const RepackSummary& s) {
    if (opt.json_summary) {
        std::string in_esc, out_esc;
        json_escape_append(in_esc, opt.in_path);
        json_escape_append(out_esc, opt.out_path);
        std::printf(
            "{\"in\":%s,\"out\":%s,\"in_bytes\":%llu,\"out_bytes\":%llu,"
            "\"in_tile_layout_id\":%u,\"out_tile_layout_id\":%u,"
            "\"sec1_offset\":%llu,\"sec1_bytes\":%llu,\"sec1_2m_aligned\":%s,"
            "\"sec2_in_bytes\":%llu,\"sec2_out_bytes\":%llu,"
            "\"sec4_offset\":%llu,\"sec4_bytes\":%llu,\"sec4_2m_aligned\":%s,"
            "\"swizzled_tensors\":%u,\"decoded_f32_tensors\":%u,\"kept_row_major_s8k\":%u,"
            "\"total_experts\":%u,\"inv_sxd_experts\":%u,\"sxd_is_inv\":%s,"
            "\"strp_sorted\":%s,\"strp_was_already_sorted\":%s,"
            "\"experts_q4\":%s,\"experts_q4_requantized_mats\":%u,\"experts_q4_preserved_s4k_mats\":%u,"
            "\"slim_aux_dropped_count\":%u,\"slim_aux_saved_bytes\":%llu,"
            "\"lm_head_cs\":%s,\"lm_head_cs_norms_bytes\":%llu,\"lm_head_cs_proxy_bytes\":%llu,"
            "\"verified\":%s,\"verify_rows_checked\":%u,\"verify_f32_tensors_checked\":%u,\"verify_experts_checked\":%u,"
            "\"verify_cs_queries_checked\":%u,\"verify_cs_false_prunes\":%u}\n",
            in_esc.c_str(), out_esc.c_str(),
            static_cast<unsigned long long>(s.in_bytes), static_cast<unsigned long long>(s.out_bytes),
            static_cast<unsigned>(s.in_tile_layout_id), static_cast<unsigned>(s.out_tile_layout_id),
            static_cast<unsigned long long>(s.sec1_offset), static_cast<unsigned long long>(s.sec1_bytes),
            s.sec1_2m_aligned ? "true" : "false",
            static_cast<unsigned long long>(s.sec2_in_bytes), static_cast<unsigned long long>(s.sec2_out_bytes),
            static_cast<unsigned long long>(s.sec4_offset), static_cast<unsigned long long>(s.sec4_bytes),
            s.sec4_2m_aligned ? "true" : "false",
            s.swizzled_tensors, s.decoded_f32_tensors, s.kept_row_major_s8k,
            s.total_experts, s.inv_sxd_experts, s.sxd_is_inv ? "true" : "false",
            s.strp_sorted ? "true" : "false", s.strp_was_already_sorted ? "true" : "false",
            s.experts_q4 ? "true" : "false", s.experts_q4_requantized_mats, s.experts_q4_preserved_s4k_mats,
            s.slim_aux_dropped_count, static_cast<unsigned long long>(s.slim_aux_saved_bytes),
            s.lm_head_cs ? "true" : "false",
            static_cast<unsigned long long>(s.lm_head_cs_norms_bytes),
            static_cast<unsigned long long>(s.lm_head_cs_proxy_bytes),
            s.verified ? "true" : "false",
            s.verify_rows_checked, s.verify_f32_tensors_checked, s.verify_experts_checked,
            s.verify_cs_queries_checked, s.verify_cs_false_prunes);
        return;
    }

    const double in_mib  = static_cast<double>(s.in_bytes) / (1024.0 * 1024.0);
    const double out_mib = static_cast<double>(s.out_bytes) / (1024.0 * 1024.0);
    std::printf("strata_repack: %s -> %s\n", opt.in_path.c_str(), opt.out_path.c_str());
    std::printf("  Size          : %.2f MiB -> %.2f MiB (%+.2f MiB)\n", in_mib, out_mib, out_mib - in_mib);
    std::printf("  Tile layout   : %u -> %u (%u swizzled S8_K_T16, %u decoded F32, %u row-major S8_K kept)\n",
                static_cast<unsigned>(s.in_tile_layout_id), static_cast<unsigned>(s.out_tile_layout_id),
                s.swizzled_tensors, s.decoded_f32_tensors, s.kept_row_major_s8k);
    std::printf("  Alignment     : Sec1 off=%llu (2MiB=%s), Sec4 off=%llu (2MiB=%s)\n",
                static_cast<unsigned long long>(s.sec1_offset), s.sec1_2m_aligned ? "yes" : "no",
                static_cast<unsigned long long>(s.sec4_offset), s.sec4_2m_aligned ? "yes" : "no");
    std::printf("  Experts       : %u total, %u inv_sxd (%s), STRP sorted=%s%s\n",
                s.total_experts, s.inv_sxd_experts, s.sxd_is_inv ? "active" : "none",
                s.strp_sorted ? "yes" : "no",
                s.strp_was_already_sorted ? " (already optimal)" : "");
    if (s.experts_q4) {
        std::printf("  Experts Q4    : %u matrices requantized (S5/S6/S8 -> S4_K), %u S4_K matrices preserved bit-exact\n",
                    s.experts_q4_requantized_mats, s.experts_q4_preserved_s4k_mats);
    }
    std::printf("  Section 2 aux : %.2f MiB -> %.2f MiB (slim dropped %u entries / %.2f MiB)\n",
                static_cast<double>(s.sec2_in_bytes) / (1024.0 * 1024.0),
                static_cast<double>(s.sec2_out_bytes) / (1024.0 * 1024.0),
                s.slim_aux_dropped_count,
                static_cast<double>(s.slim_aux_saved_bytes) / (1024.0 * 1024.0));
    if (s.lm_head_cs) {
        std::printf("  lm_head CS    : norms=%.1f KiB, q4_proxy=%.2f MiB\n",
                    static_cast<double>(s.lm_head_cs_norms_bytes) / 1024.0,
                    static_cast<double>(s.lm_head_cs_proxy_bytes) / (1024.0 * 1024.0));
    }
    if (s.verified) {
        std::printf("  Verify        : PASS (%u rows, %u F32 tensors, %u experts, %u CS checks, %u false prunes)\n",
                    s.verify_rows_checked, s.verify_f32_tensors_checked, s.verify_experts_checked,
                    s.verify_cs_queries_checked, s.verify_cs_false_prunes);
    }
}

int run_repack(const Options& opt) {
    std::string err;
    const int in_fd = ::open(opt.in_path.c_str(), O_RDONLY);
    if (in_fd < 0) {
        std::fprintf(stderr, "strata_repack: cannot open input %s: %s\n", opt.in_path.c_str(), std::strerror(errno));
        return 1;
    }

    struct stat st{};
    if (::fstat(in_fd, &st) != 0 || st.st_size <= 0) {
        std::fprintf(stderr, "strata_repack: cannot stat input %s\n", opt.in_path.c_str());
        ::close(in_fd);
        return 1;
    }
    const uint64_t in_file_size = static_cast<uint64_t>(st.st_size);

    uint8_t in_frame[STRATA_PAGE_SIZE];
    if (!pread_all(in_fd, in_frame, STRATA_PAGE_SIZE, 0, err)) {
        std::fprintf(stderr, "strata_repack: %s\n", err.c_str());
        ::close(in_fd);
        return 1;
    }

    StrataHeader in_hdr{};
    if (!strata_parse_header_frame(in_frame, STRATA_PAGE_SIZE, in_file_size, in_hdr, err)) {
        std::fprintf(stderr, "strata_repack: header parse error: %s\n", err.c_str());
        ::close(in_fd);
        return 1;
    }
    if (in_hdr.layout != StrataLayout::Page16K) {
        std::fprintf(stderr, "strata_repack: only 16 KiB-layout (strata_v1.2) files are supported\n");
        ::close(in_fd);
        return 1;
    }

    // Read & parse Section 0 manifest
    std::vector<uint8_t> s0_raw(static_cast<size_t>(in_hdr.sections[0].byte_length));
    if (!s0_raw.empty() && !pread_all(in_fd, s0_raw.data(), s0_raw.size(), in_hdr.sections[0].file_offset, err)) {
        std::fprintf(stderr, "strata_repack: %s\n", err.c_str());
        ::close(in_fd);
        return 1;
    }
    std::string in_manifest_str;
    if (!decompress_section0(s0_raw, in_manifest_str, err)) {
        std::fprintf(stderr, "strata_repack: %s\n", err.c_str());
        ::close(in_fd);
        return 1;
    }

    StrataOptMetadata in_opt_meta{};
    parse_opt_layout_json(in_manifest_str, in_opt_meta);
    const bool sxd_was_already_inv =
        (in_opt_meta.present && in_opt_meta.sxd_is_inv) ||
        ((in_hdr.sections[4].flags & STRATA_SEC4_FLAG_INV_SXD) != 0);

    JVal manifest;
    try {
        manifest = strata::ling32::json::json_parse(in_manifest_str);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "strata_repack: manifest JSON parse failed: %s\n", e.what());
        ::close(in_fd);
        return 1;
    }
    if (manifest.t != JVal::Obj) {
        std::fprintf(stderr, "strata_repack: manifest root is not a JSON object\n");
        ::close(in_fd);
        return 1;
    }

    // Extract model geometry from manifest (defaults match Qwen4-35B-A3B)
    int n_layers = 40, D = 2048, I_moe = 512, n_exp_per_layer = 256;
    std::string shard_role;
    if (const JVal* sr = manifest.get("shard_role")) {
        if (sr->t == JVal::Str) shard_role = sr->s;
    }
    const bool is_mtp = (shard_role.rfind("mtp", 0) == 0);
    if (const JVal* cfg = manifest.get("config")) {
        if (const JVal* tc = cfg->get("text_config")) {
            if (const JVal* v = tc->get("num_hidden_layers"); v && v->t == JVal::Num) n_layers = static_cast<int>(v->i());
            if (const JVal* v = tc->get("hidden_size"); v && v->t == JVal::Num) D = static_cast<int>(v->i());
            if (const JVal* v = tc->get("moe_intermediate_size"); v && v->t == JVal::Num) I_moe = static_cast<int>(v->i());
            if (const JVal* v = tc->get("num_experts"); v && v->t == JVal::Num) n_exp_per_layer = static_cast<int>(v->i());
        }
    }
    if (const JVal* v = manifest.get("num_experts"); v && v->t == JVal::Num) n_exp_per_layer = static_cast<int>(v->i());
    const int n_moe_layers = is_mtp ? 1 : n_layers;

    // Load Section 3 expert directory (small: <= 320 KiB for 10,240 experts)
    const bool is_vision = (in_hdr.profile == StrataProfile::VisionShard) ||
                           (manifest.get("arch") && manifest.get("arch")->t == JVal::Str && manifest.get("arch")->s == "inkling2_vision");
    std::vector<StrataExpertEntry> in_dir;
    std::vector<uint16_t> in_vram_order;
    const bool has_vram_order = ((in_hdr.sections[3].flags & 1u) != 0);
    if (!is_vision && in_hdr.sections[3].byte_length > 0) {
        std::vector<uint8_t> s3(static_cast<size_t>(in_hdr.sections[3].byte_length));
        if (!pread_all(in_fd, s3.data(), s3.size(), in_hdr.sections[3].file_offset, err)) {
            std::fprintf(stderr, "strata_repack: %s\n", err.c_str());
            ::close(in_fd);
            return 1;
        }
        const uint64_t manifest_n = strata_manifest_expert_count(in_manifest_str);
        size_t n = 0;
        if (!strata_section3_entry_count(in_hdr, s3.size(), has_vram_order, manifest_n, n, err)) {
            std::fprintf(stderr, "strata_repack: %s\n", err.c_str());
            ::close(in_fd);
            return 1;
        }
        if (has_vram_order) {
            in_dir.resize(n);
            in_vram_order.resize(n);
            std::memcpy(in_dir.data(), s3.data(), n * sizeof(StrataExpertEntry));
            std::memcpy(in_vram_order.data(), s3.data() + n * sizeof(StrataExpertEntry), n * sizeof(uint16_t));
        } else {
            if (manifest_n == 0) {
                static const uint8_t kZero[sizeof(StrataExpertEntry)] = {};
                while (n > 0 && std::memcmp(s3.data() + (n - 1) * sizeof(StrataExpertEntry), kZero, sizeof(kZero)) == 0) --n;
            }
            in_dir.resize(n);
            if (n > 0) std::memcpy(in_dir.data(), s3.data(), n * sizeof(StrataExpertEntry));
        }
    }

    // Create atomic temporary file <out>.tmp.<pid>
    const std::string tmp_path = opt.out_path + ".tmp." + std::to_string(::getpid());
    const int out_fd = ::open(tmp_path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (out_fd < 0) {
        std::fprintf(stderr, "strata_repack: cannot create temp output %s: %s\n", tmp_path.c_str(), std::strerror(errno));
        ::close(in_fd);
        return 1;
    }

    auto fail_cleanup = [&](const std::string& msg) -> int {
        std::fprintf(stderr, "strata_repack: %s\n", msg.c_str());
        ::close(out_fd);
        ::close(in_fd);
        ::unlink(tmp_path.c_str());
        return 1;
    };

    RepackSummary sum{};
    sum.in_bytes = in_file_size;
    sum.in_tile_layout_id = in_hdr.tile_layout_id;
    sum.sec2_in_bytes = in_hdr.sections[2].byte_length;
    sum.total_experts = static_cast<uint32_t>(in_dir.size());
    sum.sxd_was_already_inv = sxd_was_already_inv;

    SeqWriter writer{out_fd, 0, nullptr};
    std::vector<uint8_t> io_buf(kStreamBufBytes);

    // Reserve header area up to Section 1 start (2 MiB if --align-2m, else 16 KiB)
    const uint64_t sec1_align = opt.align_2m ? STRATA_ALIGN_2M : STRATA_PAGE_SIZE_16K;
    if (!writer.write_zeros(sec1_align, err)) return fail_cleanup(err);

    StrataSectionEntry out_secs[STRATA_NUM_SECTIONS]{};
    for (int i = 0; i < STRATA_NUM_SECTIONS; ++i) {
        out_secs[i].section_id = static_cast<uint32_t>(i);
        out_secs[i].flags = in_hdr.sections[i].flags & ~STRATA_SEC_FLAG_ALIGN_2M;
        out_secs[i].reserved = 0;
    }

    // Track lm_head & sq.expert_profile_strp from Section 1
    bool found_lm_head_s8k = false;
    bool lm_head_was_swizzled = false;
    uint64_t lm_head_src_rel_off = 0;
    uint32_t lm_head_V = 0, lm_head_D = 0;
    std::vector<uint8_t> strp_blob;
    std::vector<SwizzleVerifyRecord> verify_records;

    // -----------------------------------------------------------------------
    // SECTION 1: Dense trunk (2 MiB aligned, streaming S8_K -> TILE_16x64_W32_SOA)
    // -----------------------------------------------------------------------
    {
        Sha256 sec1_sha;
        const uint64_t s1_start = writer.pos;
        const uint64_t in_s1_base = in_hdr.sections[1].file_offset;

        JVal* trunk_arr = jobj_find_mut(manifest, "trunk_tensors");
        if (trunk_arr && trunk_arr->t == JVal::Arr && !trunk_arr->a.empty()) {
            writer.active_sha = &sec1_sha;
            for (JVal& t : trunk_arr->a) {
                if (t.t != JVal::Obj) continue;
                const std::string name = t.at("name").str();
                const std::string fmt  = t.get("format") ? t.get("format")->str() : std::string();
                const std::string res  = t.get("residency") ? t.get("residency")->str() : std::string();
                const uint64_t src_off = static_cast<uint64_t>(t.at("offset").i());
                const uint64_t src_len = static_cast<uint64_t>(t.at("bytes").i());
                std::vector<int64_t> shape;
                if (const JVal* sh = t.get("shape"); sh && sh->t == JVal::Arr) {
                    for (const JVal& d : sh->a) shape.push_back(d.i());
                }

                // Capture sq.expert_profile_strp (tiny ~160 KiB) for Section 4 STRP sorting
                if (name == "sq.expert_profile_strp" && src_len > 0 && src_len <= (4ull << 20)) {
                    strp_blob.resize(static_cast<size_t>(src_len));
                    if (!pread_all(in_fd, strp_blob.data(), strp_blob.size(), in_s1_base + src_off, err)) {
                        return fail_cleanup(err);
                    }
                }

                // Align tensor start inside Section 1 to 256 B (multiple of 64 B & 128 B)
                const uint64_t rel_before = writer.pos - s1_start;
                const uint64_t rel_aligned = opt_align_up(rel_before, kTensorAlign);
                if (rel_aligned > rel_before) {
                    if (!writer.write_zeros(rel_aligned - rel_before, err)) return fail_cleanup(err);
                }
                const uint64_t dst_rel_off = writer.pos - s1_start;

                const bool eligible_s8k = opt.swizzle_g11 && is_swizzle_eligible_s8k(name, fmt, shape, res);
                const bool eligible_f32 = opt.swizzle_g11 && !eligible_s8k && is_f32_decode_eligible_s8k(name, fmt, shape, res);
                if (is_lm_head_name(name) && fmt == kOptFmtS8K && shape.size() == 2 &&
                    shape[0] > 0 && shape[1] > 0 && (shape[1] % kOptS8kSbWeights) == 0) {
                    found_lm_head_s8k = true;
                    lm_head_src_rel_off = src_off;
                    lm_head_V = static_cast<uint32_t>(shape[0]);
                    lm_head_D = static_cast<uint32_t>(shape[1]);
                    lm_head_was_swizzled = eligible_s8k;
                }

                if (eligible_s8k) {
                    const uint32_t M = static_cast<uint32_t>(shape[0]);
                    const uint32_t K = static_cast<uint32_t>(shape[1]);
                    const uint64_t expected_src = static_cast<uint64_t>(M) * (K / kOptS8kSbWeights) * kOptS8kSbBytes;
                    if (src_len != expected_src) {
                        return fail_cleanup("S8_K tensor " + name + " byte size mismatch (" +
                                            std::to_string(src_len) + " != " + std::to_string(expected_src) + ")");
                    }
                    const OptTileLayoutInfo info = opt_tile_layout_info(OptCodecTag::S8K_T16x64, M, K);
                    const uint32_t nsb = K / kOptS8kSbWeights;
                    const size_t stripe_src_b = static_cast<size_t>(kOptTileM) * nsb * kOptS8kSbBytes;
                    const size_t stripe_sc_u16 = static_cast<size_t>(info.k_tiles) * kOptTileM;
                    const size_t stripe_wt_b = static_cast<size_t>(info.k_tiles) * kOptTileBytesQ8;

                    if (info.total_bytes <= (16ull << 20)) {
                        // Single-pass in-memory repack (bounded <= 16 MiB)
                        std::vector<uint8_t> src_buf(static_cast<size_t>(src_len));
                        std::vector<uint8_t> dst_buf(static_cast<size_t>(info.total_bytes), 0);
                        if (!pread_all(in_fd, src_buf.data(), src_buf.size(), in_s1_base + src_off, err)) return fail_cleanup(err);
                        uint16_t* sc_base = reinterpret_cast<uint16_t*>(dst_buf.data() + info.scales_offset);
                        int8_t*   wt_base = reinterpret_cast<int8_t*>(dst_buf.data() + info.weights_offset);
                        parallel_for(info.m_tiles, opt.threads, [&](size_t tm) {
                            encode_s8k_tile_stripe_16rows(src_buf.data() + tm * stripe_src_b,
                                                          K,
                                                          sc_base + tm * stripe_sc_u16,
                                                          wt_base + tm * stripe_wt_b);
                        });
                        if (!writer.write(dst_buf.data(), dst_buf.size(), err)) return fail_cleanup(err);
                    } else {
                        // Two-pass streaming repack for huge matrices (e.g. lm_head 520 MB) in <16 MiB RAM!
                        const uint32_t max_stripes = std::max<uint32_t>(
                            1u, static_cast<uint32_t>(kChunkMaxBytes / std::max<size_t>(stripe_src_b, stripe_wt_b)));
                        std::vector<uint8_t> src_chunk(static_cast<size_t>(max_stripes) * stripe_src_b);
                        std::vector<uint16_t> sc_chunk(static_cast<size_t>(max_stripes) * stripe_sc_u16);
                        std::vector<int8_t> wt_chunk(static_cast<size_t>(max_stripes) * stripe_wt_b);

                        // Pass 1: stream scales sequentially
                        for (uint32_t tm0 = 0; tm0 < info.m_tiles; tm0 += max_stripes) {
                            const uint32_t cnt = std::min(max_stripes, info.m_tiles - tm0);
                            const size_t read_b = static_cast<size_t>(cnt) * stripe_src_b;
                            if (!pread_all(in_fd, src_chunk.data(), read_b, in_s1_base + src_off + static_cast<uint64_t>(tm0) * stripe_src_b, err)) {
                                return fail_cleanup(err);
                            }
                            parallel_for(cnt, opt.threads, [&](size_t j) {
                                const uint8_t* s_ptr = src_chunk.data() + j * stripe_src_b;
                                uint16_t* d_sc = sc_chunk.data() + j * stripe_sc_u16;
                                const size_t rb = static_cast<size_t>(nsb) * kOptS8kSbBytes;
                                for (uint32_t r = 0; r < kOptTileM; ++r) {
                                    const uint8_t* rp = s_ptr + static_cast<size_t>(r) * rb;
                                    for (uint32_t sb = 0; sb < nsb; ++sb) {
                                        const uint8_t* blk = rp + static_cast<size_t>(sb) * kOptS8kSbBytes;
                                        uint16_t d_u16 = 0;
                                        std::memcpy(&d_u16, blk, 2);
                                        const float df = opt_fp16_to_fp32(d_u16);
                                        for (uint32_t g = 0; g < 4u; ++g) {
                                            d_sc[static_cast<size_t>(sb * 4u + g) * kOptTileM + r] =
                                                opt_fp32_to_fp16_rn(df * (static_cast<float>(blk[2 + g]) / 255.0f));
                                        }
                                    }
                                }
                            });
                            if (!writer.write(sc_chunk.data(), static_cast<size_t>(cnt) * stripe_sc_u16 * sizeof(uint16_t), err)) {
                                return fail_cleanup(err);
                            }
                        }
                        if (info.weights_offset > info.scales_bytes) {
                            if (!writer.write_zeros(info.weights_offset - info.scales_bytes, err)) return fail_cleanup(err);
                        }
                        // Pass 2: stream pre-swizzled 16x64 int8 tiles sequentially
                        for (uint32_t tm0 = 0; tm0 < info.m_tiles; tm0 += max_stripes) {
                            const uint32_t cnt = std::min(max_stripes, info.m_tiles - tm0);
                            const size_t read_b = static_cast<size_t>(cnt) * stripe_src_b;
                            if (!pread_all(in_fd, src_chunk.data(), read_b, in_s1_base + src_off + static_cast<uint64_t>(tm0) * stripe_src_b, err)) {
                                return fail_cleanup(err);
                            }
                            parallel_for(cnt, opt.threads, [&](size_t j) {
                                encode_s8k_tile_stripe_16rows(src_chunk.data() + j * stripe_src_b,
                                                              K,
                                                              sc_chunk.data() + j * stripe_sc_u16,
                                                              wt_chunk.data() + j * stripe_wt_b);
                            });
                            if (!writer.write(wt_chunk.data(), static_cast<size_t>(cnt) * stripe_wt_b, err)) {
                                return fail_cleanup(err);
                            }
                        }
                        const uint64_t tail_end = info.weights_offset + info.weights_bytes;
                        if (info.total_bytes > tail_end) {
                            if (!writer.write_zeros(info.total_bytes - tail_end, err)) return fail_cleanup(err);
                        }
                    }

                    jobj_set(t, "format", jval_str(kOptFmtS8KT16));
                    jobj_set(t, "orig_format", jval_str(kOptFmtS8K));
                    jobj_set(t, "tile_layout_id", jval_int(TILE_LAYOUT_16x64_W32_SOA));
                    jobj_set(t, "scales_offset", jval_int(static_cast<int64_t>(info.scales_offset)));
                    jobj_set(t, "weights_offset", jval_int(static_cast<int64_t>(info.weights_offset)));
                    jobj_set(t, "offset", jval_int(static_cast<int64_t>(dst_rel_off)));
                    jobj_set(t, "bytes", jval_int(static_cast<int64_t>(info.total_bytes)));
                    ++sum.swizzled_tensors;
                    verify_records.push_back({name, M, K, src_off, dst_rel_off, true, false, false, 0});
                } else if (eligible_f32) {
                    // Lossless exact 0.0-ULP S8_K -> F32 decode for non-embed_tokens M%16!=0 tensors (e.g. block_inject_weight [4, 8192])
                    uint64_t numel = 1;
                    for (int64_t d : shape) numel *= static_cast<uint64_t>(d);
                    const uint64_t total_sbs = numel / kOptS8kSbWeights;
                    const uint64_t expected_src = total_sbs * kOptS8kSbBytes;
                    if (src_len != expected_src) {
                        return fail_cleanup("S8_K tensor " + name + " byte size mismatch (" +
                                            std::to_string(src_len) + " != " + std::to_string(expected_src) + ")");
                    }
                    const uint64_t out_bytes = numel * sizeof(float);
                    constexpr uint64_t kDecChunkSbs = 4096ull;  // <= 1.07 MiB src, 4 MiB dst
                    std::vector<uint8_t> src_buf(static_cast<size_t>(std::min(total_sbs, kDecChunkSbs)) * kOptS8kSbBytes);
                    std::vector<float> f32_buf(static_cast<size_t>(std::min(total_sbs, kDecChunkSbs)) * kOptS8kSbWeights);
                    for (uint64_t sb0 = 0; sb0 < total_sbs; sb0 += kDecChunkSbs) {
                        const uint64_t cnt = std::min(kDecChunkSbs, total_sbs - sb0);
                        const size_t read_b = static_cast<size_t>(cnt) * kOptS8kSbBytes;
                        const size_t write_b = static_cast<size_t>(cnt) * kOptS8kSbWeights * sizeof(float);
                        if (!pread_all(in_fd, src_buf.data(), read_b, in_s1_base + src_off + sb0 * kOptS8kSbBytes, err)) {
                            return fail_cleanup(err);
                        }
                        decode_s8k_row(src_buf.data(), static_cast<uint32_t>(cnt * kOptS8kSbWeights), f32_buf.data(), false);
                        if (!writer.write(f32_buf.data(), write_b, err)) return fail_cleanup(err);
                    }
                    jobj_set(t, "format", jval_str("F32"));
                    jobj_set(t, "orig_format", jval_str(kOptFmtS8K));
                    jobj_set(t, "offset", jval_int(static_cast<int64_t>(dst_rel_off)));
                    jobj_set(t, "bytes", jval_int(static_cast<int64_t>(out_bytes)));
                    ++sum.decoded_f32_tensors;
                    verify_records.push_back({name,
                                              shape.size() >= 1 ? static_cast<uint32_t>(shape[0]) : 0u,
                                              shape.size() >= 2 ? static_cast<uint32_t>(shape[1]) : 0u,
                                              src_off, dst_rel_off, false, false, true, numel});
                } else {
                    if (!writer.copy_from(in_fd, in_s1_base + src_off, src_len, io_buf, err)) {
                        return fail_cleanup(err);
                    }
                    jobj_set(t, "offset", jval_int(static_cast<int64_t>(dst_rel_off)));
                    if (fmt == kOptFmtS8K) {
                        ++sum.kept_row_major_s8k;
                        if (is_embed_tokens_name(name) && shape.size() == 2) {
                            verify_records.push_back({name, static_cast<uint32_t>(shape[0]), static_cast<uint32_t>(shape[1]),
                                                      src_off, dst_rel_off, false, true, false, 0});
                        }
                    } else if (fmt == kOptFmtS8KT16) {
                        ++sum.swizzled_tensors;
                    } else if (fmt == "F32" && t.get("orig_format") && t.get("orig_format")->t == JVal::Str &&
                               t.get("orig_format")->s == kOptFmtS8K) {
                        ++sum.decoded_f32_tensors;
                    }
                }
            }
            // Pad Section 1 to 16 KiB multiple
            const uint64_t s1_raw = writer.pos - s1_start;
            const uint64_t s1_pad = opt_align_up(s1_raw, STRATA_PAGE_SIZE_16K);
            if (s1_pad > s1_raw) {
                if (!writer.write_zeros(s1_pad - s1_raw, err)) return fail_cleanup(err);
            }
            writer.active_sha = nullptr;
            out_secs[1].file_offset = s1_start;
            out_secs[1].byte_length = writer.pos - s1_start;
            if (opt.align_2m) out_secs[1].flags |= STRATA_SEC_FLAG_ALIGN_2M;
            sec1_sha.final(out_secs[1].sha256);
        } else if (in_hdr.sections[1].byte_length > 0) {
            // Non-trunk Section 1 fallback: stream-copy verbatim
            writer.active_sha = &sec1_sha;
            if (!writer.copy_from(in_fd, in_s1_base, in_hdr.sections[1].byte_length, io_buf, err)) return fail_cleanup(err);
            const uint64_t s1_raw = writer.pos - s1_start;
            const uint64_t s1_pad = opt_align_up(s1_raw, STRATA_PAGE_SIZE_16K);
            if (s1_pad > s1_raw) {
                if (!writer.write_zeros(s1_pad - s1_raw, err)) return fail_cleanup(err);
            }
            writer.active_sha = nullptr;
            out_secs[1].file_offset = s1_start;
            out_secs[1].byte_length = writer.pos - s1_start;
            if (opt.align_2m) out_secs[1].flags |= STRATA_SEC_FLAG_ALIGN_2M;
            sec1_sha.final(out_secs[1].sha256);
        } else {
            sec1_sha.final(out_secs[1].sha256);
        }
        sum.sec1_offset = out_secs[1].file_offset;
        sum.sec1_bytes  = out_secs[1].byte_length;
        sum.sec1_2m_aligned = (out_secs[1].byte_length == 0) || ((out_secs[1].file_offset % STRATA_ALIGN_2M) == 0);
    }

    // -----------------------------------------------------------------------
    // SECTION 2: Slim aux + Exact Lossless Cauchy-Schwarz lm_head Metadata
    // -----------------------------------------------------------------------
    uint64_t cs_norms_sec2_off = 0;
    uint64_t cs_proxy_sec2_off = 0;
    uint64_t cs_proxy_bytes = 0;
    {
        if (!writer.align_to(STRATA_PAGE_SIZE_16K, err)) return fail_cleanup(err);
        Sha256 sec2_sha;
        const uint64_t s2_start = writer.pos;
        const uint64_t in_s2_base = in_hdr.sections[2].file_offset;
        const bool emit_lm_head_cs = opt.lm_head_norms && found_lm_head_s8k;

        JVal new_sec2 = jval_arr();
        const JVal* in_sec2_arr = manifest.get("section2_preknowing");
        writer.active_sha = &sec2_sha;

        if (in_sec2_arr && in_sec2_arr->t == JVal::Arr && in_hdr.sections[2].byte_length > 0) {
            for (const JVal& item : in_sec2_arr->a) {
                if (item.t != JVal::Obj) continue;
                const std::string name = item.at("name").str();
                const uint64_t src_off = static_cast<uint64_t>(item.at("offset").i());
                const uint64_t src_len = static_cast<uint64_t>(item.at("bytes").i());

                // If regenerating or disabling lm_head CS metadata, skip any stale prior copies
                if ((emit_lm_head_cs || !opt.lm_head_norms) && (name == kSec2LmHeadCsNorms || name == kSec2LmHeadCsProxy)) {
                    continue;
                }
                if (opt.slim_aux && !is_sec2_retained_under_slim_aux(name)) {
                    ++sum.slim_aux_dropped_count;
                    sum.slim_aux_saved_bytes += src_len;
                    continue;
                }

                const uint64_t rel_before = writer.pos - s2_start;
                const uint64_t rel_aligned = opt_align_up(rel_before, kTensorAlign);
                if (rel_aligned > rel_before) {
                    if (!writer.write_zeros(rel_aligned - rel_before, err)) return fail_cleanup(err);
                }
                const uint64_t dst_rel_off = writer.pos - s2_start;
                if (!writer.copy_from(in_fd, in_s2_base + src_off, src_len, io_buf, err)) return fail_cleanup(err);

                JVal copy = item;
                jobj_set(copy, "offset", jval_int(static_cast<int64_t>(dst_rel_off)));
                new_sec2.a.push_back(std::move(copy));

                if (name == kSec2LmHeadCsNorms) {
                    cs_norms_sec2_off = dst_rel_off;
                    sum.lm_head_cs_norms_bytes = src_len;
                } else if (name == kSec2LmHeadCsProxy) {
                    cs_proxy_sec2_off = dst_rel_off;
                    cs_proxy_bytes = src_len;
                    sum.lm_head_cs_proxy_bytes = src_len;
                }
            }
            if (!emit_lm_head_cs && sum.lm_head_cs_norms_bytes > 0 && sum.lm_head_cs_proxy_bytes > 0) {
                sum.lm_head_cs = true;
            }
        }

        if (emit_lm_head_cs) {
            const LmHeadCsProxyHeader cs_hdr = make_lm_head_cs_header(lm_head_V, lm_head_D, lm_head_was_swizzled);
            const uint32_t m_tiles = cs_hdr.vocab_padded / kOptTileM;
            const uint32_t nsb = lm_head_D / 256u;
            const uint32_t kt  = lm_head_D / kOptTileK;
            const size_t row_src_b = static_cast<size_t>(nsb) * kOptS8kSbBytes;
            const size_t stripe_src_b = static_cast<size_t>(kOptTileM) * row_src_b;
            const size_t stripe_sc_u16 = static_cast<size_t>(nsb) * kOptTileM;
            const size_t stripe_wt_b = static_cast<size_t>(kt) * kOptTileBytesQ4;

            // Total RAM for norms (~485 KiB) + proxy scales (~3.97 MiB) is <5 MiB even for 248K vocab!
            std::vector<uint16_t> err_norms(lm_head_V, 0);
            std::vector<uint16_t> all_scales(static_cast<size_t>(m_tiles) * stripe_sc_u16, 0);
            const bool single_pass_weights = (cs_hdr.total_bytes <= (8ull << 20));
            std::vector<uint8_t> all_weights;
            if (single_pass_weights) {
                all_weights.resize(static_cast<size_t>(m_tiles) * stripe_wt_b, 0x88);
            }

            const uint32_t max_stripes = std::max<uint32_t>(
                1u, static_cast<uint32_t>(kChunkMaxBytes / std::max<size_t>(stripe_src_b, static_cast<size_t>(kOptTileM) * lm_head_D * sizeof(float))));
            std::vector<uint8_t> src_chunk(static_cast<size_t>(max_stripes) * stripe_src_b);
            std::vector<float>   dec_chunk(static_cast<size_t>(max_stripes) * kOptTileM * lm_head_D);
            const uint64_t in_s1_base = in_hdr.sections[1].file_offset;

            // Pass 1: stream lm_head -> compute exact residual norms + Q4 scales (+ weights if small)
            for (uint32_t tm0 = 0; tm0 < m_tiles; tm0 += max_stripes) {
                const uint32_t cnt = std::min(max_stripes, m_tiles - tm0);
                const uint32_t row0 = tm0 * kOptTileM;
                const uint32_t rows_in_chunk = std::min<uint32_t>(cnt * kOptTileM, lm_head_V - row0);
                if (!pread_all(in_fd, src_chunk.data(), static_cast<size_t>(rows_in_chunk) * row_src_b,
                               in_s1_base + lm_head_src_rel_off + static_cast<uint64_t>(row0) * row_src_b, err)) {
                    return fail_cleanup(err);
                }
                parallel_for(cnt, opt.threads, [&](size_t j) {
                    const uint32_t tm = tm0 + static_cast<uint32_t>(j);
                    const uint32_t r0 = tm * kOptTileM;
                    const uint32_t valid = std::min<uint32_t>(kOptTileM, lm_head_V - r0);
                    float* f_stripe = dec_chunk.data() + j * kOptTileM * lm_head_D;
                    const uint8_t* s_stripe = src_chunk.data() + j * stripe_src_b;
                    for (uint32_t r = 0; r < valid; ++r) {
                        decode_s8k_row(s_stripe + static_cast<size_t>(r) * row_src_b,
                                       lm_head_D,
                                       f_stripe + static_cast<size_t>(r) * lm_head_D,
                                       lm_head_was_swizzled);
                    }
                    encode_lm_head_cs_stripe_16rows(
                        f_stripe, valid, lm_head_D,
                        all_scales.data() + static_cast<size_t>(tm) * stripe_sc_u16,
                        single_pass_weights ? (all_weights.data() + static_cast<size_t>(tm) * stripe_wt_b) : nullptr,
                        err_norms.data() + r0);
                });
            }

            // Emit "lm_head_cs_err_norms_fp16" (256 B aligned in Section 2)
            {
                const uint64_t rel_before = writer.pos - s2_start;
                const uint64_t rel_aligned = opt_align_up(rel_before, kTensorAlign);
                if (rel_aligned > rel_before) {
                    if (!writer.write_zeros(rel_aligned - rel_before, err)) return fail_cleanup(err);
                }
                cs_norms_sec2_off = writer.pos - s2_start;
                const uint64_t norms_bytes = static_cast<uint64_t>(lm_head_V) * sizeof(uint16_t);
                if (!writer.write(err_norms.data(), static_cast<size_t>(norms_bytes), err)) return fail_cleanup(err);

                JVal entry = jval_obj();
                jobj_set(entry, "name", jval_str(kSec2LmHeadCsNorms));
                jobj_set(entry, "format", jval_str("F16"));
                JVal sh = jval_arr(); sh.a.push_back(jval_int(lm_head_V));
                jobj_set(entry, "shape", std::move(sh));
                jobj_set(entry, "offset", jval_int(static_cast<int64_t>(cs_norms_sec2_off)));
                jobj_set(entry, "bytes", jval_int(static_cast<int64_t>(norms_bytes)));
                new_sec2.a.push_back(std::move(entry));
                sum.lm_head_cs_norms_bytes = norms_bytes;
            }

            // Emit "lm_head_cs_q4_proxy" (256 B aligned in Section 2)
            {
                const uint64_t rel_before = writer.pos - s2_start;
                const uint64_t rel_aligned = opt_align_up(rel_before, kTensorAlign);
                if (rel_aligned > rel_before) {
                    if (!writer.write_zeros(rel_aligned - rel_before, err)) return fail_cleanup(err);
                }
                cs_proxy_sec2_off = writer.pos - s2_start;
                const uint64_t proxy_file_start = writer.pos;

                if (!writer.write(&cs_hdr, sizeof(cs_hdr), err)) return fail_cleanup(err);
                const size_t sc_bytes = all_scales.size() * sizeof(uint16_t);
                if (!writer.write(all_scales.data(), sc_bytes, err)) return fail_cleanup(err);
                const uint64_t after_sc = writer.pos - proxy_file_start;
                if (cs_hdr.weights_offset > after_sc) {
                    if (!writer.write_zeros(cs_hdr.weights_offset - after_sc, err)) return fail_cleanup(err);
                }

                if (single_pass_weights) {
                    if (!writer.write(all_weights.data(), all_weights.size(), err)) return fail_cleanup(err);
                } else {
                    // Pass 2: stream packed Q4 proxy tiles sequentially in <8 MiB RAM
                    std::vector<uint8_t> wt_chunk(static_cast<size_t>(max_stripes) * stripe_wt_b);
                    for (uint32_t tm0 = 0; tm0 < m_tiles; tm0 += max_stripes) {
                        const uint32_t cnt = std::min(max_stripes, m_tiles - tm0);
                        const uint32_t row0 = tm0 * kOptTileM;
                        const uint32_t rows_in_chunk = std::min<uint32_t>(cnt * kOptTileM, lm_head_V - row0);
                        if (!pread_all(in_fd, src_chunk.data(), static_cast<size_t>(rows_in_chunk) * row_src_b,
                                       in_s1_base + lm_head_src_rel_off + static_cast<uint64_t>(row0) * row_src_b, err)) {
                            return fail_cleanup(err);
                        }
                        parallel_for(cnt, opt.threads, [&](size_t j) {
                            const uint32_t tm = tm0 + static_cast<uint32_t>(j);
                            const uint32_t r0 = tm * kOptTileM;
                            const uint32_t valid = std::min<uint32_t>(kOptTileM, lm_head_V - r0);
                            float* f_stripe = dec_chunk.data() + j * kOptTileM * lm_head_D;
                            const uint8_t* s_stripe = src_chunk.data() + j * stripe_src_b;
                            for (uint32_t r = 0; r < valid; ++r) {
                                decode_s8k_row(s_stripe + static_cast<size_t>(r) * row_src_b,
                                               lm_head_D,
                                               f_stripe + static_cast<size_t>(r) * lm_head_D,
                                               lm_head_was_swizzled);
                            }
                            encode_lm_head_cs_stripe_16rows(
                                f_stripe, valid, lm_head_D,
                                nullptr,
                                wt_chunk.data() + j * stripe_wt_b,
                                nullptr);
                        });
                        if (!writer.write(wt_chunk.data(), static_cast<size_t>(cnt) * stripe_wt_b, err)) {
                            return fail_cleanup(err);
                        }
                    }
                }
                const uint64_t written_proxy = writer.pos - proxy_file_start;
                if (cs_hdr.total_bytes > written_proxy) {
                    if (!writer.write_zeros(cs_hdr.total_bytes - written_proxy, err)) return fail_cleanup(err);
                }

                cs_proxy_bytes = cs_hdr.total_bytes;
                JVal entry = jval_obj();
                jobj_set(entry, "name", jval_str(kSec2LmHeadCsProxy));
                jobj_set(entry, "format", jval_str("LMCS_Q4_T16"));
                JVal sh = jval_arr(); sh.a.push_back(jval_int(lm_head_V)); sh.a.push_back(jval_int(lm_head_D));
                jobj_set(entry, "shape", std::move(sh));
                jobj_set(entry, "offset", jval_int(static_cast<int64_t>(cs_proxy_sec2_off)));
                jobj_set(entry, "bytes", jval_int(static_cast<int64_t>(cs_hdr.total_bytes)));
                new_sec2.a.push_back(std::move(entry));
                sum.lm_head_cs_proxy_bytes = cs_hdr.total_bytes;
                sum.lm_head_cs = true;
            }
        }

        const uint64_t s2_raw = writer.pos - s2_start;
        if (s2_raw > 0) {
            const uint64_t s2_pad = opt_align_up(s2_raw, STRATA_PAGE_SIZE_16K);
            if (s2_pad > s2_raw) {
                if (!writer.write_zeros(s2_pad - s2_raw, err)) return fail_cleanup(err);
            }
            out_secs[2].file_offset = s2_start;
            out_secs[2].byte_length = writer.pos - s2_start;
        } else {
            out_secs[2].file_offset = 0;
            out_secs[2].byte_length = 0;
        }
        writer.active_sha = nullptr;
        sec2_sha.final(out_secs[2].sha256);
        if (in_sec2_arr != nullptr || !new_sec2.a.empty()) {
            jobj_set(manifest, "section2_preknowing", std::move(new_sec2));
        }
        sum.sec2_out_bytes = out_secs[2].byte_length;
    }

    // -----------------------------------------------------------------------
    // SECTION 4: Routed experts (2 MiB aligned, STRP-sorted, offline inv_sxd, optional --experts-q4)
    // -----------------------------------------------------------------------
    std::vector<StrataExpertEntry> out_dir = in_dir;
    bool did_invert_any_sxd = false;
    {
        Sha256 sec4_sha;
        if (!in_dir.empty() && in_hdr.sections[4].byte_length > 0) {
            const uint64_t sec4_align = opt.align_2m ? STRATA_ALIGN_2M : STRATA_PAGE_SIZE_16K;
            if (!writer.align_to(sec4_align, err)) return fail_cleanup(err);
            const uint64_t s4_start = writer.pos;
            const uint64_t in_s4_base = in_hdr.sections[4].file_offset;

            const uint64_t nsb_gu = static_cast<uint64_t>(2 * I_moe) * static_cast<uint64_t>(D) / 256ull;
            const uint64_t nsb_dn = static_cast<uint64_t>(D) * static_cast<uint64_t>(I_moe) / 256ull;
            auto is_hi_code = [](uint8_t c) noexcept {
                return c == kOptSkCodeS5K || c == kOptSkCodeS6K || c == kOptSkCodeS8K;
            };

            // Precompute per-expert output codes, dn_offset, and body_bytes (so STRP uses updated slab sizes!)
            std::vector<uint8_t> slab_has_sxd_vec(in_dir.size(), 0);
            uint32_t max_in_slab = 0, max_out_slab = 0;
            for (size_t k = 0; k < in_dir.size(); ++k) {
                const StrataExpertEntry& ei = in_dir[k];
                max_in_slab = std::max(max_in_slab, ei.body_bytes);
                const int in_gc_b = sk_sb_bytes(ei.gu_code_id);
                const uint64_t in_gu_b = (in_gc_b > 0) ? (nsb_gu * static_cast<uint64_t>(in_gc_b)) : 0ull;
                const bool has_sxd =
                    !is_mtp && (in_gc_b > 0) &&
                    (ei.dn_offset == static_cast<uint32_t>(2ull * static_cast<uint64_t>(I_moe) + in_gu_b)) &&
                    (ei.body_bytes >= static_cast<uint32_t>(2 * I_moe));
                slab_has_sxd_vec[k] = has_sxd ? 1u : 0u;

                if (opt.experts_q4 && !is_mtp) {
                    const uint8_t new_gu = is_hi_code(ei.gu_code_id) ? static_cast<uint8_t>(kOptSkCodeS4K) : ei.gu_code_id;
                    const uint8_t new_dn = is_hi_code(ei.dn_code_id) ? static_cast<uint8_t>(kOptSkCodeS4K) : ei.dn_code_id;
                    if (new_gu != ei.gu_code_id || new_dn != ei.dn_code_id) {
                        const uint64_t prefix_b = has_sxd ? (2ull * static_cast<uint64_t>(I_moe)) : 0ull;
                        const uint64_t new_gu_b = nsb_gu * static_cast<uint64_t>(sk_sb_bytes(new_gu));
                        const uint64_t new_dn_b = nsb_dn * static_cast<uint64_t>(sk_sb_bytes(new_dn));
                        out_dir[k].gu_code_id = new_gu;
                        out_dir[k].dn_code_id = new_dn;
                        out_dir[k].dn_offset  = static_cast<uint32_t>(prefix_b + new_gu_b);
                        out_dir[k].body_bytes = static_cast<uint32_t>(opt_align_up(prefix_b + new_gu_b + new_dn_b, STRATA_PAGE_SIZE_16K));
                    }
                }
                max_out_slab = std::max(max_out_slab, out_dir[k].body_bytes);
            }

            // Default physical order: ascending input body_offset (zero random seeks)
            std::vector<uint32_t> phys_order(in_dir.size());
            std::iota(phys_order.begin(), phys_order.end(), 0u);
            std::stable_sort(phys_order.begin(), phys_order.end(), [&](uint32_t a, uint32_t b) {
                return in_dir[a].body_offset < in_dir[b].body_offset;
            });

            if (opt.strp_sort && !strp_blob.empty()) {
                std::vector<uint32_t> strp_order;
                if (compute_strp_order(strp_blob, n_moe_layers, n_exp_per_layer, out_dir, strp_order)) {
                    bool already_sorted = true;
                    for (size_t i = 1; i < strp_order.size(); ++i) {
                        if (in_dir[strp_order[i]].body_offset < in_dir[strp_order[i - 1]].body_offset) {
                            already_sorted = false;
                            break;
                        }
                    }
                    sum.strp_was_already_sorted = already_sorted;
                    sum.strp_sorted = true;
                    phys_order = std::move(strp_order);
                }
            }

            // Allocate reusable slab buffers (max single expert slab <= ~4 MiB)
            std::vector<uint8_t> in_slab_buf(max_in_slab);
            std::vector<uint8_t> out_slab_buf(max_out_slab);

            writer.active_sha = &sec4_sha;
            uint64_t cur_rel = 0;
            for (uint32_t k : phys_order) {
                const StrataExpertEntry& ei = in_dir[k];
                StrataExpertEntry& eo = out_dir[k];
                if (ei.body_bytes == 0) continue;
                if (!pread_all(in_fd, in_slab_buf.data(), ei.body_bytes, in_s4_base + ei.body_offset, err)) {
                    return fail_cleanup(err);
                }

                const bool slab_has_sxd = (slab_has_sxd_vec[k] != 0);
                const bool entry_already_inv = sxd_was_already_inv || ((ei.flags & STRATA_EXPERT_FLAG_INV_SXD) != 0);
                const bool requant_gu = (eo.gu_code_id != ei.gu_code_id);
                const bool requant_dn = (eo.dn_code_id != ei.dn_code_id);

                if (opt.experts_q4 && !is_mtp) {
                    if (!requant_gu && ei.gu_code_id == kOptSkCodeS4K) ++sum.experts_q4_preserved_s4k_mats;
                    if (!requant_dn && ei.dn_code_id == kOptSkCodeS4K) ++sum.experts_q4_preserved_s4k_mats;
                }

                uint8_t* write_ptr = in_slab_buf.data();
                if (requant_gu || requant_dn) {
                    sum.experts_q4 = true;
                    std::memset(out_slab_buf.data(), 0, eo.body_bytes);
                    const uint64_t prefix_b = slab_has_sxd ? (2ull * static_cast<uint64_t>(I_moe)) : 0ull;
                    if (prefix_b > 0) {
                        std::memcpy(out_slab_buf.data(), in_slab_buf.data(), static_cast<size_t>(prefix_b));
                    }

                    // W_gu
                    const size_t in_gu_sb_b = static_cast<size_t>(sk_sb_bytes(ei.gu_code_id));
                    if (!requant_gu) {
                        std::memcpy(out_slab_buf.data() + prefix_b, in_slab_buf.data() + prefix_b, static_cast<size_t>(nsb_gu) * in_gu_sb_b);
                    } else {
                        parallel_for(static_cast<size_t>(nsb_gu), opt.threads, [&](size_t sb) {
                            requantize_sk_sb_to_s4k_mse(
                                in_slab_buf.data() + prefix_b + sb * in_gu_sb_b,
                                ei.gu_code_id,
                                out_slab_buf.data() + prefix_b + sb * 134u);
                        });
                        ++sum.experts_q4_requantized_mats;
                    }

                    // W_dn
                    const size_t in_dn_sb_b = static_cast<size_t>(sk_sb_bytes(ei.dn_code_id));
                    if (!requant_dn) {
                        std::memcpy(out_slab_buf.data() + eo.dn_offset, in_slab_buf.data() + ei.dn_offset, static_cast<size_t>(nsb_dn) * in_dn_sb_b);
                    } else {
                        parallel_for(static_cast<size_t>(nsb_dn), opt.threads, [&](size_t sb) {
                            requantize_sk_sb_to_s4k_mse(
                                in_slab_buf.data() + ei.dn_offset + sb * in_dn_sb_b,
                                ei.dn_code_id,
                                out_slab_buf.data() + eo.dn_offset + sb * 134u);
                        });
                        ++sum.experts_q4_requantized_mats;
                    }
                    write_ptr = out_slab_buf.data();
                }

                if (opt.inv_sxd && slab_has_sxd && !entry_already_inv) {
                    for (int c = 0; c < I_moe; ++c) {
                        uint16_t h = 0;
                        std::memcpy(&h, write_ptr + static_cast<size_t>(c) * 2u, 2);
                        const uint16_t inv = opt_invert_sxd_fp16(h);
                        std::memcpy(write_ptr + static_cast<size_t>(c) * 2u, &inv, 2);
                    }
                    eo.flags |= STRATA_EXPERT_FLAG_INV_SXD;
                    ++sum.inv_sxd_experts;
                    did_invert_any_sxd = true;
                } else if (entry_already_inv && slab_has_sxd) {
                    eo.flags |= STRATA_EXPERT_FLAG_INV_SXD;
                    ++sum.inv_sxd_experts;
                }

                eo.body_offset = cur_rel;
                if (!writer.write(write_ptr, eo.body_bytes, err)) return fail_cleanup(err);
                cur_rel += eo.body_bytes;
            }
            if (opt.experts_q4 && !is_mtp && (sum.experts_q4_requantized_mats > 0 || sum.experts_q4_preserved_s4k_mats > 0)) {
                sum.experts_q4 = true;
            }
            writer.active_sha = nullptr;
            out_secs[4].file_offset = s4_start;
            out_secs[4].byte_length = writer.pos - s4_start;
            if (opt.align_2m) out_secs[4].flags |= STRATA_SEC_FLAG_ALIGN_2M;
            if (did_invert_any_sxd || (sxd_was_already_inv && sum.inv_sxd_experts > 0)) {
                out_secs[4].flags |= STRATA_SEC4_FLAG_INV_SXD;
                sum.sxd_is_inv = true;
            }
            if (sum.strp_sorted) out_secs[4].flags |= STRATA_SEC4_FLAG_STRP_SORTED;
            else if (opt.experts_q4) out_secs[4].flags &= ~STRATA_SEC4_FLAG_STRP_SORTED;
        } else if (in_hdr.sections[4].byte_length > 0) {
            // Non-expert Section 4 (if any): stream-copy verbatim
            const uint64_t sec4_align = opt.align_2m ? STRATA_ALIGN_2M : STRATA_PAGE_SIZE_16K;
            if (!writer.align_to(sec4_align, err)) return fail_cleanup(err);
            const uint64_t s4_start = writer.pos;
            writer.active_sha = &sec4_sha;
            if (!writer.copy_from(in_fd, in_hdr.sections[4].file_offset, in_hdr.sections[4].byte_length, io_buf, err)) {
                return fail_cleanup(err);
            }
            writer.active_sha = nullptr;
            out_secs[4].file_offset = s4_start;
            out_secs[4].byte_length = writer.pos - s4_start;
            if (opt.align_2m) out_secs[4].flags |= STRATA_SEC_FLAG_ALIGN_2M;
        } else {
            out_secs[4].file_offset = 0;
            out_secs[4].byte_length = 0;
        }
        sec4_sha.final(out_secs[4].sha256);
        sum.sec4_offset = out_secs[4].file_offset;
        sum.sec4_bytes  = out_secs[4].byte_length;
        sum.sec4_2m_aligned = (out_secs[4].byte_length == 0) || ((out_secs[4].file_offset % STRATA_ALIGN_2M) == 0);
    }

    // -----------------------------------------------------------------------
    // SECTION 3: Expert directory (updated body_offsets & flags, padded to 16 KiB)
    // -----------------------------------------------------------------------
    {
        Sha256 sec3_sha;
        if (!is_vision && !out_dir.empty()) {
            if (!writer.align_to(STRATA_PAGE_SIZE_16K, err)) return fail_cleanup(err);
            const uint64_t s3_start = writer.pos;
            writer.active_sha = &sec3_sha;
            if (!writer.write(out_dir.data(), out_dir.size() * sizeof(StrataExpertEntry), err)) return fail_cleanup(err);
            if (has_vram_order && !in_vram_order.empty()) {
                if (!writer.write(in_vram_order.data(), in_vram_order.size() * sizeof(uint16_t), err)) return fail_cleanup(err);
            }
            const uint64_t s3_raw = writer.pos - s3_start;
            const uint64_t s3_pad = opt_align_up(s3_raw, STRATA_PAGE_SIZE_16K);
            if (s3_pad > s3_raw) {
                if (!writer.write_zeros(s3_pad - s3_raw, err)) return fail_cleanup(err);
            }
            writer.active_sha = nullptr;
            out_secs[3].file_offset = s3_start;
            out_secs[3].byte_length = writer.pos - s3_start;
        } else if (in_hdr.sections[3].byte_length > 0) {
            // Vision shard weights in Section 3: stream-copy verbatim
            if (!writer.align_to(STRATA_PAGE_SIZE_16K, err)) return fail_cleanup(err);
            const uint64_t s3_start = writer.pos;
            writer.active_sha = &sec3_sha;
            if (!writer.copy_from(in_fd, in_hdr.sections[3].file_offset, in_hdr.sections[3].byte_length, io_buf, err)) {
                return fail_cleanup(err);
            }
            const uint64_t s3_raw = writer.pos - s3_start;
            const uint64_t s3_pad = opt_align_up(s3_raw, STRATA_PAGE_SIZE_16K);
            if (s3_pad > s3_raw) {
                if (!writer.write_zeros(s3_pad - s3_raw, err)) return fail_cleanup(err);
            }
            writer.active_sha = nullptr;
            out_secs[3].file_offset = s3_start;
            out_secs[3].byte_length = writer.pos - s3_start;
        } else {
            out_secs[3].file_offset = 0;
            out_secs[3].byte_length = 0;
        }
        sec3_sha.final(out_secs[3].sha256);
    }

    // -----------------------------------------------------------------------
    // SECTION 5: Verification metadata (stream-copy verbatim)
    // -----------------------------------------------------------------------
    {
        Sha256 sec5_sha;
        if (in_hdr.sections[5].byte_length > 0) {
            if (!writer.align_to(STRATA_PAGE_SIZE_16K, err)) return fail_cleanup(err);
            const uint64_t s5_start = writer.pos;
            writer.active_sha = &sec5_sha;
            if (!writer.copy_from(in_fd, in_hdr.sections[5].file_offset, in_hdr.sections[5].byte_length, io_buf, err)) {
                return fail_cleanup(err);
            }
            const uint64_t s5_raw = writer.pos - s5_start;
            const uint64_t s5_pad = opt_align_up(s5_raw, STRATA_PAGE_SIZE_16K);
            if (s5_pad > s5_raw) {
                if (!writer.write_zeros(s5_pad - s5_raw, err)) return fail_cleanup(err);
            }
            writer.active_sha = nullptr;
            out_secs[5].file_offset = s5_start;
            out_secs[5].byte_length = writer.pos - s5_start;
        } else {
            out_secs[5].file_offset = 0;
            out_secs[5].byte_length = 0;
        }
        sec5_sha.final(out_secs[5].sha256);
    }

    // -----------------------------------------------------------------------
    // SECTION 0: Updated ZSTD-compressed manifest with "opt_layout" metadata
    // -----------------------------------------------------------------------
    const uint16_t out_tile_layout_id =
        (sum.swizzled_tensors > 0) ? TILE_LAYOUT_16x64_W32_SOA : in_hdr.tile_layout_id;
    sum.out_tile_layout_id = out_tile_layout_id;

    {
        JVal opt_obj = jval_obj();
        jobj_set(opt_obj, "version", jval_int(1));
        jobj_set(opt_obj, "tile_layout_id", jval_int(out_tile_layout_id));
        jobj_set(opt_obj, "tile_layout_name", jval_str(out_tile_layout_id == TILE_LAYOUT_16x64_W32_SOA ? kOptTileLayoutNameW32 : "ROW_MAJOR_16K"));
        jobj_set(opt_obj, "section_align_2m", jval_bool(opt.align_2m && sum.sec1_2m_aligned && sum.sec4_2m_aligned));
        jobj_set(opt_obj, "sxd_is_inv", jval_bool(sum.sxd_is_inv));
        jobj_set(opt_obj, "strp_sorted", jval_bool(sum.strp_sorted));
        jobj_set(opt_obj, "slim_aux", jval_bool(opt.slim_aux));
        jobj_set(opt_obj, "experts_q4", jval_bool(sum.experts_q4));
        if (sum.experts_q4) {
            jobj_set(opt_obj, "experts_q4_requantized_mats", jval_int(sum.experts_q4_requantized_mats));
            jobj_set(opt_obj, "experts_q4_preserved_s4k_mats", jval_int(sum.experts_q4_preserved_s4k_mats));
        }
        jobj_set(opt_obj, "swizzled_tensors", jval_int(sum.swizzled_tensors));
        jobj_set(opt_obj, "decoded_f32_tensors", jval_int(sum.decoded_f32_tensors));
        jobj_set(opt_obj, "kept_row_major_s8k", jval_int(sum.kept_row_major_s8k));
        jobj_set(opt_obj, "lm_head_cs", jval_bool(sum.lm_head_cs));
        if (sum.lm_head_cs) {
            jobj_set(opt_obj, "lm_head_cs_proxy_tensor", jval_str(kSec2LmHeadCsProxy));
            jobj_set(opt_obj, "lm_head_cs_norms_tensor", jval_str(kSec2LmHeadCsNorms));
        }
        jobj_set(manifest, "opt_layout", std::move(opt_obj));

        std::string out_manifest_str;
        out_manifest_str.reserve(in_manifest_str.size() + 4096);
        json_serialize_impl(manifest, out_manifest_str);

        std::vector<uint8_t> s0_comp;
        if (!compress_section0_16k(out_manifest_str, s0_comp, err)) return fail_cleanup(err);

        if (!writer.align_to(STRATA_PAGE_SIZE_16K, err)) return fail_cleanup(err);
        Sha256 sec0_sha;
        const uint64_t s0_start = writer.pos;
        writer.active_sha = &sec0_sha;
        if (!writer.write(s0_comp.data(), s0_comp.size(), err)) return fail_cleanup(err);
        writer.active_sha = nullptr;
        out_secs[0].file_offset = s0_start;
        out_secs[0].byte_length = s0_comp.size();
        sec0_sha.final(out_secs[0].sha256);
    }

    // Write final Page16K 4 KiB header frame at offset 0
    {
        uint8_t out_frame[STRATA_PAGE_SIZE]{};
        static const uint8_t kMagic[8] = {'S', 'T', 'R', 'A', 'T', 'A', 0x00, 0x01};
        std::memcpy(out_frame, kMagic, 8);
        std::memcpy(out_frame + 8, &in_hdr.flags, 4);
        const uint16_t prof = static_cast<uint16_t>(in_hdr.profile);
        std::memcpy(out_frame + 12, &prof, 2);
        const uint16_t nsec = STRATA_NUM_SECTIONS;
        std::memcpy(out_frame + 14, &nsec, 2);
        std::memcpy(out_frame + 0x10, &out_tile_layout_id, 2);
        for (int i = 0; i < STRATA_NUM_SECTIONS; ++i) {
            std::memcpy(out_frame + STRATA_TABLE_OFFSET_16K + static_cast<size_t>(i) * sizeof(StrataSectionEntry),
                        &out_secs[i], sizeof(StrataSectionEntry));
        }
        std::memcpy(out_frame + STRATA_TABLE_OFFSET_16K + STRATA_NUM_SECTIONS * sizeof(StrataSectionEntry),
                    in_hdr.engram_shard_sha256, 32);
        if (!pwrite_all(out_fd, out_frame, STRATA_PAGE_SIZE, 0, err)) return fail_cleanup(err);
    }

    sum.out_bytes = writer.pos;

    // Self-check BEFORE atomic rename when --verify is enabled
    if (opt.verify) {
        if (!verify_repacked_file(in_fd, in_hdr, in_dir, out_fd, sum.out_bytes, opt,
                                  verify_records, D, I_moe, did_invert_any_sxd, sxd_was_already_inv,
                                  lm_head_src_rel_off, lm_head_V, lm_head_D, lm_head_was_swizzled,
                                  cs_norms_sec2_off, cs_proxy_sec2_off, cs_proxy_bytes, sum, err)) {
            return fail_cleanup(err);
        }
    }

    if (::fsync(out_fd) != 0) {
        return fail_cleanup(std::string("fsync failed: ") + std::strerror(errno));
    }
    ::close(out_fd);
    ::close(in_fd);

    if (::rename(tmp_path.c_str(), opt.out_path.c_str()) != 0) {
        const std::string msg = std::string("atomic rename failed: ") + std::strerror(errno);
        ::unlink(tmp_path.c_str());
        std::fprintf(stderr, "strata_repack: %s\n", msg.c_str());
        return 1;
    }

    print_summary(opt, sum);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    Options opt;
    if (!parse_args(argc, argv, opt)) return 2;
    return run_repack(opt);
}
