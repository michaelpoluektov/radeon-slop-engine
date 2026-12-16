// src/q4lite/q4_draft.cpp - see q4_draft.hpp.  The lookup, consensus rule, numeric progression drafter,
// and lazy JSON/diff ShadowSAM live in src/spec/suffix_drafter.cpp (shared with the GGUF engine).
#include "q4_draft.hpp"

#include "strata/spec/suffix_drafter.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <unordered_map>

namespace strata::q4lite {

namespace {

std::mutex g_shadow_codec_mu;
strata::spec::ShadowCodec g_shadow_codec{};
bool g_has_shadow_codec = false;

// ---- Minimal streaming JSON token helpers for HF tokenizer.json ("vocab" + "merges") ----

bool skip_ws(const std::string& s, size_t& i) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
    return i < s.size();
}

void append_utf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0x10FFFFu) {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

int hex_digit(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

bool parse_json_str(const std::string& s, size_t& i, std::string& out) {
    out.clear();
    if (!skip_ws(s, i) || s[i] != '"') return false;
    ++i;
    while (i < s.size()) {
        const char c = s[i++];
        if (c == '"') return true;
        if (c != '\\') {
            out.push_back(c);
            continue;
        }
        if (i >= s.size()) return false;
        const char e = s[i++];
        switch (e) {
        case '"': out.push_back('"'); break;
        case '\\': out.push_back('\\'); break;
        case '/': out.push_back('/'); break;
        case 'b': out.push_back('\b'); break;
        case 'f': out.push_back('\f'); break;
        case 'n': out.push_back('\n'); break;
        case 'r': out.push_back('\r'); break;
        case 't': out.push_back('\t'); break;
        case 'u': {
            if (i + 4 > s.size()) return false;
            uint32_t u = 0;
            for (int k = 0; k < 4; ++k) {
                const int d = hex_digit(s[i++]);
                if (d < 0) return false;
                u = (u << 4) | static_cast<uint32_t>(d);
            }
            if (u >= 0xD800u && u <= 0xDBFFu && i + 6 <= s.size() && s[i] == '\\' && s[i + 1] == 'u') {
                uint32_t lo = 0;
                bool ok = true;
                for (int k = 0; k < 4; ++k) {
                    const int d = hex_digit(s[i + 2 + k]);
                    if (d < 0) { ok = false; break; }
                    lo = (lo << 4) | static_cast<uint32_t>(d);
                }
                if (ok && lo >= 0xDC00u && lo <= 0xDFFFu) {
                    i += 6;
                    u = 0x10000u + (((u - 0xD800u) << 10) | (lo - 0xDC00u));
                }
            }
            append_utf8(out, u);
            break;
        }
        default: out.push_back(e); break;
        }
    }
    return false;
}

bool parse_json_int(const std::string& s, size_t& i, int& out) {
    if (!skip_ws(s, i)) return false;
    bool neg = false;
    if (s[i] == '-') { neg = true; ++i; }
    if (i >= s.size() || !std::isdigit(static_cast<unsigned char>(s[i]))) return false;
    int64_t v = 0;
    while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
        v = v * 10 + (s[i++] - '0');
    }
    out = static_cast<int>(neg ? -v : v);
    return true;
}

// GPT-2 / Qwen byte-level BPE mapping (bytes 0..255 <-> printable unicode codepoints).
void build_gpt2_byte_tables(std::string byte_to_u[256], std::unordered_map<uint32_t, uint8_t>& u_to_byte) {
    bool direct[256] = {};
    for (int b = '!'; b <= '~'; ++b) direct[b] = true;
    for (int b = 0xA1; b <= 0xAC; ++b) direct[b] = true;
    for (int b = 0xAE; b <= 0xFF; ++b) direct[b] = true;
    uint32_t next_cp = 256;
    for (int b = 0; b < 256; ++b) {
        const uint32_t cp = direct[b] ? static_cast<uint32_t>(b) : next_cp++;
        byte_to_u[b].clear();
        append_utf8(byte_to_u[b], cp);
        u_to_byte[cp] = static_cast<uint8_t>(b);
    }
}

bool decode_gpt2_piece(const std::string& tok, const std::unordered_map<uint32_t, uint8_t>& u_to_byte, std::string& out) {
    out.clear();
    size_t i = 0;
    while (i < tok.size()) {
        const uint8_t c0 = static_cast<uint8_t>(tok[i]);
        uint32_t cp = 0;
        size_t adv = 1;
        if ((c0 & 0x80u) == 0u) {
            cp = c0;
        } else if ((c0 & 0xE0u) == 0xC0u && i + 1 < tok.size()) {
            cp = ((c0 & 0x1Fu) << 6) | (static_cast<uint8_t>(tok[i + 1]) & 0x3Fu);
            adv = 2;
        } else if ((c0 & 0xF0u) == 0xE0u && i + 2 < tok.size()) {
            cp = ((c0 & 0x0Fu) << 12) | ((static_cast<uint8_t>(tok[i + 1]) & 0x3Fu) << 6) |
                 (static_cast<uint8_t>(tok[i + 2]) & 0x3Fu);
            adv = 3;
        } else if ((c0 & 0xF8u) == 0xF0u && i + 3 < tok.size()) {
            cp = ((c0 & 0x07u) << 18) | ((static_cast<uint8_t>(tok[i + 1]) & 0x3Fu) << 12) |
                 ((static_cast<uint8_t>(tok[i + 2]) & 0x3Fu) << 6) | (static_cast<uint8_t>(tok[i + 3]) & 0x3Fu);
            adv = 4;
        } else {
            return false;
        }
        auto it = u_to_byte.find(cp);
        if (it == u_to_byte.end()) {
            out.append(tok, i, adv);
        } else {
            out.push_back(static_cast<char>(it->second));
        }
        i += adv;
    }
    return true;
}

inline uint64_t pack_pair(int32_t a, int32_t b) noexcept {
    return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) | static_cast<uint32_t>(b);
}

// Fast ASCII/UTF-8 pre-tokenizer approximating Qwen4's regex split for ShadowSAM encoding.
void split_pretokens(const char* data, size_t len, std::vector<std::pair<size_t, size_t>>& spans) {
    spans.clear();
    size_t i = 0;
    auto is_letter = [](unsigned char c) { return std::isalpha(c) != 0 || c >= 0x80u; };
    while (i < len) {
        const size_t start = i;
        const unsigned char c = static_cast<unsigned char>(data[i]);
        if (c == '\r' || c == '\n') {
            while (i < len && (data[i] == '\r' || data[i] == '\n')) ++i;
            spans.emplace_back(start, i - start);
            continue;
        }
        if (std::isdigit(c)) {
            spans.emplace_back(start, 1);
            ++i;
            continue;
        }
        if (c == ' ') {
            if (i + 1 < len && is_letter(static_cast<unsigned char>(data[i + 1]))) {
                ++i;
                while (i < len && is_letter(static_cast<unsigned char>(data[i]))) ++i;
                spans.emplace_back(start, i - start);
                continue;
            }
            if (i + 1 < len && data[i + 1] != ' ' && data[i + 1] != '\t' && data[i + 1] != '\r' &&
                data[i + 1] != '\n' && !std::isdigit(static_cast<unsigned char>(data[i + 1]))) {
                ++i;
                while (i < len && data[i] != ' ' && data[i] != '\t' && data[i] != '\r' && data[i] != '\n' &&
                       !is_letter(static_cast<unsigned char>(data[i])) && !std::isdigit(static_cast<unsigned char>(data[i]))) {
                    ++i;
                }
                spans.emplace_back(start, i - start);
                continue;
            }
            while (i < len && data[i] == ' ') ++i;
            spans.emplace_back(start, i - start);
            continue;
        }
        if (c == '\t') {
            while (i < len && (data[i] == '\t' || data[i] == ' ')) ++i;
            spans.emplace_back(start, i - start);
            continue;
        }
        if (is_letter(c)) {
            while (i < len && is_letter(static_cast<unsigned char>(data[i]))) ++i;
            spans.emplace_back(start, i - start);
            continue;
        }
        while (i < len && data[i] != ' ' && data[i] != '\t' && data[i] != '\r' && data[i] != '\n' &&
               !is_letter(static_cast<unsigned char>(data[i])) && !std::isdigit(static_cast<unsigned char>(data[i]))) {
            ++i;
        }
        spans.emplace_back(start, i - start);
    }
}

}  // namespace

struct HostShadowTokenizer::Impl {
    bool loaded = false;
    int vocab_n = 0;
    std::string piece_arena;
    std::vector<uint32_t> piece_off;
    std::vector<uint32_t> piece_len;
    std::vector<uint8_t> piece_valid;
    int32_t byte_id[256];
    struct MergeVal {
        uint32_t rank = 0;
        int32_t merged = -1;
    };
    std::unordered_map<uint64_t, MergeVal> merges;
    mutable std::vector<std::pair<size_t, size_t>> spans_buf;
    mutable std::vector<int32_t> work_buf;

    Impl() {
        for (int b = 0; b < 256; ++b) byte_id[b] = -1;
        spans_buf.reserve(512);
        work_buf.reserve(256);
    }

    static bool cb_piece(void* ctx, int32_t id, const char** data, size_t* len) {
        const auto* self = static_cast<const Impl*>(ctx);
        if (!self || !self->loaded || id < 0 || id >= self->vocab_n || !self->piece_valid[static_cast<size_t>(id)]) {
            return false;
        }
        *data = self->piece_arena.data() + self->piece_off[static_cast<size_t>(id)];
        *len = self->piece_len[static_cast<size_t>(id)];
        return true;
    }

    static bool cb_decode(void* ctx, const int32_t* ids, size_t n, std::string& out) {
        const auto* self = static_cast<const Impl*>(ctx);
        if (!self || !self->loaded) return false;
        out.clear();
        for (size_t i = 0; i < n; ++i) {
            const int32_t id = ids[i];
            if (id < 0 || id >= self->vocab_n || !self->piece_valid[static_cast<size_t>(id)]) continue;
            out.append(self->piece_arena.data() + self->piece_off[static_cast<size_t>(id)],
                       self->piece_len[static_cast<size_t>(id)]);
        }
        return true;
    }

    static bool cb_encode(void* ctx, const char* data, size_t len, std::vector<int32_t>& out) {
        const auto* self = static_cast<const Impl*>(ctx);
        if (!self || !self->loaded || (!data && len > 0)) return false;
        out.clear();
        if (len == 0) return true;
        auto& spans = self->spans_buf;
        spans.clear();
        split_pretokens(data, len, spans);
        auto& work = self->work_buf;
        for (const auto& sp : spans) {
            work.clear();
            for (size_t k = 0; k < sp.second; ++k) {
                const uint8_t b = static_cast<uint8_t>(data[sp.first + k]);
                if (self->byte_id[b] < 0) return false;
                work.push_back(self->byte_id[b]);
            }
            while (work.size() >= 2) {
                uint32_t best_rank = std::numeric_limits<uint32_t>::max();
                int32_t best_merged = -1;
                size_t best_pos = 0;
                for (size_t j = 0; j + 1 < work.size(); ++j) {
                    auto it = self->merges.find(pack_pair(work[j], work[j + 1]));
                    if (it != self->merges.end() && it->second.rank < best_rank) {
                        best_rank = it->second.rank;
                        best_merged = it->second.merged;
                        best_pos = j;
                    }
                }
                if (best_merged < 0) break;
                const int32_t a = work[best_pos], b = work[best_pos + 1];
                size_t dst = 0;
                for (size_t j = 0; j < work.size();) {
                    if (j + 1 < work.size() && work[j] == a && work[j + 1] == b) {
                        work[dst++] = best_merged;
                        j += 2;
                    } else {
                        work[dst++] = work[j++];
                    }
                }
                work.resize(dst);
            }
            out.insert(out.end(), work.begin(), work.end());
        }
        return true;
    }
};

HostShadowTokenizer::HostShadowTokenizer() : p_(new Impl) {}
HostShadowTokenizer::~HostShadowTokenizer() = default;

void HostShadowTokenizer::clear() {
    p_.reset(new Impl);
}

bool HostShadowTokenizer::loaded() const { return p_ && p_->loaded; }
int HostShadowTokenizer::vocab_size() const { return p_ ? p_->vocab_n : 0; }

strata::spec::ShadowCodec HostShadowTokenizer::make_codec() {
    strata::spec::ShadowCodec c{};
    if (p_ && p_->loaded) {
        c.ctx = p_.get();
        c.piece = &Impl::cb_piece;
        c.decode = &Impl::cb_decode;
        c.encode = &Impl::cb_encode;
    }
    return c;
}

bool HostShadowTokenizer::load_file(const std::string& path, std::string& err) {
    clear();
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "HostShadowTokenizer: cannot open " + path;
        return false;
    }
    std::string raw((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (raw.empty()) {
        err = "HostShadowTokenizer: empty tokenizer file";
        return false;
    }

    // Locate `"vocab"` object inside `"model"`.
    const size_t model_pos = raw.find("\"model\"");
    const size_t vocab_key = raw.find("\"vocab\"", model_pos == std::string::npos ? 0 : model_pos);
    if (vocab_key == std::string::npos) {
        err = "HostShadowTokenizer: missing \"vocab\" section";
        return false;
    }
    size_t i = raw.find('{', vocab_key + 7);
    if (i == std::string::npos) {
        err = "HostShadowTokenizer: malformed \"vocab\" object";
        return false;
    }
    ++i;

    std::string byte_to_u[256];
    std::unordered_map<uint32_t, uint8_t> u_to_byte;
    build_gpt2_byte_tables(byte_to_u, u_to_byte);

    std::unordered_map<std::string, int32_t> str_to_id;
    str_to_id.reserve(262144);
    std::vector<std::pair<int32_t, std::string>> entries;
    entries.reserve(262144);
    int max_id = -1;
    std::string key;
    while (skip_ws(raw, i)) {
        if (raw[i] == '}') { ++i; break; }
        if (raw[i] == ',') { ++i; continue; }
        int id = -1;
        if (!parse_json_str(raw, i, key) || !skip_ws(raw, i) || raw[i] != ':') {
            err = "HostShadowTokenizer: malformed vocab key";
            return false;
        }
        ++i;
        if (!parse_json_int(raw, i, id) || id < 0) {
            err = "HostShadowTokenizer: malformed vocab id";
            return false;
        }
        str_to_id.emplace(key, static_cast<int32_t>(id));
        entries.emplace_back(static_cast<int32_t>(id), key);
        if (id > max_id) max_id = id;
    }
    if (max_id < 0) {
        err = "HostShadowTokenizer: empty vocab";
        return false;
    }

    Impl& I = *p_;
    I.vocab_n = max_id + 1;
    I.piece_off.assign(static_cast<size_t>(I.vocab_n), 0u);
    I.piece_len.assign(static_cast<size_t>(I.vocab_n), 0u);
    I.piece_valid.assign(static_cast<size_t>(I.vocab_n), 0u);
    I.piece_arena.reserve(static_cast<size_t>(I.vocab_n) * 6u);
    std::string decoded;
    for (const auto& kv : entries) {
        decode_gpt2_piece(kv.second, u_to_byte, decoded);
        const size_t id = static_cast<size_t>(kv.first);
        I.piece_off[id] = static_cast<uint32_t>(I.piece_arena.size());
        I.piece_len[id] = static_cast<uint32_t>(decoded.size());
        I.piece_valid[id] = 1u;
        I.piece_arena.append(decoded);
    }
    for (int b = 0; b < 256; ++b) {
        auto it = str_to_id.find(byte_to_u[b]);
        if (it != str_to_id.end()) I.byte_id[b] = it->second;
    }

    // Parse optional `"merges"` array (supports both legacy `"a b"` and newer `["a","b"]` HF formats).
    const size_t merges_key = raw.find("\"merges\"", i);
    if (merges_key != std::string::npos) {
        size_t m = raw.find('[', merges_key + 8);
        if (m != std::string::npos) {
            ++m;
            I.merges.reserve(262144);
            std::string a, b, ab;
            uint32_t rank = 0;
            while (skip_ws(raw, m)) {
                if (raw[m] == ']') { ++m; break; }
                if (raw[m] == ',') { ++m; continue; }
                a.clear();
                b.clear();
                if (raw[m] == '"') {
                    std::string pair_s;
                    if (!parse_json_str(raw, m, pair_s)) break;
                    const size_t sp = pair_s.find(' ');
                    if (sp == std::string::npos) { ++rank; continue; }
                    a.assign(pair_s, 0, sp);
                    b.assign(pair_s, sp + 1, std::string::npos);
                } else if (raw[m] == '[') {
                    ++m;
                    if (!parse_json_str(raw, m, a)) break;
                    if (skip_ws(raw, m) && raw[m] == ',') ++m;
                    if (!parse_json_str(raw, m, b)) break;
                    while (m < raw.size() && raw[m] != ']') ++m;
                    if (m < raw.size()) ++m;
                } else {
                    break;
                }
                auto ita = str_to_id.find(a);
                auto itb = str_to_id.find(b);
                if (ita != str_to_id.end() && itb != str_to_id.end()) {
                    ab.assign(a);
                    ab.append(b);
                    auto itab = str_to_id.find(ab);
                    if (itab != str_to_id.end()) {
                        I.merges.emplace(pack_pair(ita->second, itb->second), Impl::MergeVal{rank, itab->second});
                    }
                }
                ++rank;
            }
        }
    }

    I.loaded = true;
    return true;
}

int numeric_progression_draft(const std::vector<int>& hist, int digit0, int max_k, int* out) {
    return strata::spec::numeric_progression_draft(hist, digit0, max_k, reinterpret_cast<int32_t*>(out));
}

void HostDrafter::set_global_shadow_codec(const strata::spec::ShadowCodec& codec) {
    std::lock_guard<std::mutex> lk(g_shadow_codec_mu);
    g_shadow_codec = codec;
    g_has_shadow_codec = (codec.decode != nullptr && codec.encode != nullptr);
}

void HostDrafter::clear_global_shadow_codec() {
    std::lock_guard<std::mutex> lk(g_shadow_codec_mu);
    g_shadow_codec = strata::spec::ShadowCodec{};
    g_has_shadow_codec = false;
}

bool HostDrafter::has_global_shadow_codec() {
    std::lock_guard<std::mutex> lk(g_shadow_codec_mu);
    return g_has_shadow_codec;
}

HostDrafter::HostDrafter(const LookupCfg& cfg, size_t capacity_tokens) : cfg_(cfg), cap_(capacity_tokens) {
    sfx_.reset(new strata::spec::SuffixDrafter(std::max(3, cfg_.min_match > 0 ? cfg_.min_match : 3), 64, cap_));
    sfx_->set_consensus(cfg_.cons_single);
    sfx_->set_numeric(cfg_.digit0);
    std::lock_guard<std::mutex> lk(g_shadow_codec_mu);
    if (g_has_shadow_codec) {
        sfx_->set_shadow_codec(g_shadow_codec);
        has_shadow_codec_ = true;
    }
}

HostDrafter::~HostDrafter() = default;

void HostDrafter::set_shadow_codec(const strata::spec::ShadowCodec& codec) {
    sfx_->set_shadow_codec(codec);
    has_shadow_codec_ = (codec.decode != nullptr && codec.encode != nullptr);
}

void HostDrafter::set_prompt_len(size_t prompt_len) {
    if (has_shadow_codec_) sfx_->set_prompt_len(prompt_len);
}

void HostDrafter::observe(int proposed, int accepted) {
    if (has_shadow_codec_) sfx_->observe(proposed, accepted);
}

void HostDrafter::rebuild(const std::vector<int>& seq) {
    sfx_->reset();
    sfx_->append(reinterpret_cast<const int32_t*>(seq.data()), seq.size());
    // Mark prompt boundary at rebuild time (only when a ShadowCodec is bound, avoiding lazy ShadowState allocs).
    if (has_shadow_codec_) {
        sfx_->set_prompt_len(seq.size() > 0 ? seq.size() - 1 : 0);
    }
}

void HostDrafter::sync(const std::vector<int>& seq) {
    const size_t have = sfx_->size();
    if (seq.size() < have) { rebuild(seq); return; }
    if (seq.size() > have) sfx_->append(reinterpret_cast<const int32_t*>(seq.data()) + have, seq.size() - have);
}

int HostDrafter::propose(int max_k, int* out, int* src, int* match) {
    *src = kSrcMtp;
    *match = 0;
    if (max_k <= 0) return 0;
    max_k = std::min(max_k, 15);
    const int n = sfx_->propose(max_k, reinterpret_cast<int32_t*>(out));
    if (n < cfg_.min_len) return 0;
    const int s = sfx_->last_source();
    // the lookup is off (min_match 0): only a numeric proposal counts
    if ((s == 1 || s == 3 || s == 4) && cfg_.min_match <= 0) return 0;
    *src = (s == 2) ? kSrcNumeric : kSrcLookup;
    *match = sfx_->last_match();
    return n;
}

int HostDrafter::propose_after(const int* ext, int ext_len, int max_k, int* out, int* src, int* match) {
    *src = kSrcMtp;
    *match = 0;
    if (max_k <= 0 || cfg_.min_match <= 0) return 0;
    max_k = std::min(max_k, 15);
    const int n = sfx_->propose_after(reinterpret_cast<const int32_t*>(ext), ext_len, max_k, reinterpret_cast<int32_t*>(out));
    if (n < cfg_.min_len) return 0;
    const int s = sfx_->last_source();
    if ((s == 1 || s == 3 || s == 4) && cfg_.min_match <= 0) return 0;
    *src = (s == 2) ? kSrcNumeric : kSrcLookup;
    *match = sfx_->last_match();
    return n;
}

}  // namespace strata::q4lite
