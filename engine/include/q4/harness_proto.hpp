// engine/include/q4/harness_proto.hpp - Typed Engine <-> Harness IPC protocol parser
// matching docs/HARNESS_API.md, while keeping backward compatibility with legacy GEN/STOP/QUIT.
#pragma once

#include "q4/fixed_containers.hpp"

#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

namespace strata::q4lite {

enum class HarnessCmdKind {
    Invalid = 0,
    LegacyGen,     // GEN <max_new> [k=v ...] <id,id,...>
    Prefill,       // PREFILL <slot> [image=<path> ...] <id,id,...>
    Decode,        // DECODE <slot> <max_new> [temp=F top_p=F top_k=N min_p=F seed=N spec=0|1 stop=id,id post_temp=F think_start_id=N think_end_id=N in_think=0|1]
    Stop,          // STOP [<slot>]
    SlotReset,     // SLOT_RESET <slot>
    SlotTruncate,  // SLOT_TRUNCATE <slot> <new_pos>
    GdnSave,       // GDN_SAVE <slot> <path>
    GdnLoad,       // GDN_LOAD <slot> <path>
    KvSave,        // KV_SAVE <slot> <path> [from_page=<P>]
    KvLoad,        // KV_LOAD <slot> <path> [pages=<N>]
    SlotFork,      // SLOT_FORK <src_slot> <dst_slot>
    MemStats,      // MEM_STATS
    VisionStatus,  // VISION_STATUS
    Quit           // QUIT
};

struct HarnessCmd {
    HarnessCmdKind kind = HarnessCmdKind::Invalid;
    int slot = 0;
    int dst_slot = -1;
    int max_new = 0;
    int new_pos = 0;
    int from_page = 0;
    int pages = -1;  // -1 = load all pages in file
    int spec = -1;   // -1 = engine default, 0 = off, 1 = on
    float temperature = 0.0f;
    float top_p = 1.0f;
    float min_p = 0.0f;
    int top_k = 64;
    uint64_t seed = 0;
    float post_temp = -1.0f;    // < 0 disables phase-dependent temperature switching
    int think_start_id = -1;    // token ID that enters thinking phase (< 0 disables)
    int think_end_id = -1;      // token ID that exits thinking phase (< 0 disables)
    int in_think = 0;           // initial FSM state: 1 if prompt opened <think>, 0 otherwise
    std::string path;
    std::vector<std::string> images;
    std::vector<int> ids;
    std::vector<int> stop_ids;

    // Resets all fields while preserving pre-reserved heap capacities of path/ids/stop_ids/images.
    void reset() noexcept {
        kind = HarnessCmdKind::Invalid;
        slot = 0;
        dst_slot = -1;
        max_new = 0;
        new_pos = 0;
        from_page = 0;
        pages = -1;
        spec = -1;
        temperature = 0.0f;
        top_p = 1.0f;
        min_p = 0.0f;
        top_k = 64;
        seed = 0;
        post_temp = -1.0f;
        think_start_id = -1;
        think_end_id = -1;
        in_think = 0;
        path.clear();
        images.clear();
        ids.clear();
        stop_ids.clear();
    }
};

// Zero-alloc 2-state FSM tracking <think> vs post-</think> active sampling temperature.
// Disabled whenever post_temp < 0 (preserves 100% legacy single-temperature behavior).
struct PhaseTempFsm {
    float think_temp = 0.0f;
    float post_temp = -1.0f;
    int think_start_id = -1;
    int think_end_id = -1;
    bool in_think = false;

    bool enabled() const noexcept { return post_temp >= 0.0f; }

    float active_temp() const noexcept {
        if (!enabled()) return think_temp;
        return in_think ? think_temp : post_temp;
    }

    // Advance FSM on one committed token; returns true iff active_temp() changed.
    bool observe(int tok) noexcept {
        if (!enabled()) return false;
        const float before = active_temp();
        if (think_start_id >= 0 && tok == think_start_id) {
            in_think = true;
        } else if (think_end_id >= 0 && tok == think_end_id) {
            in_think = false;
        }
        return active_temp() != before;
    }

    // Advance FSM across a span of committed tokens; returns true iff active_temp() changed.
    bool observe_span(const int* toks, int n) noexcept {
        if (!enabled() || !toks || n <= 0) return false;
        const float before = active_temp();
        for (int i = 0; i < n; ++i) {
            const int tok = toks[i];
            if (think_start_id >= 0 && tok == think_start_id) {
                in_think = true;
            } else if (think_end_id >= 0 && tok == think_end_id) {
                in_think = false;
            }
        }
        return active_temp() != before;
    }
};

namespace harness_detail {

inline bool next_ws_tok(std::string_view& rest, std::string_view& tok) noexcept {
    size_t i = 0;
    while (i < rest.size() && (rest[i] == ' ' || rest[i] == '\t')) ++i;
    if (i >= rest.size()) {
        rest = std::string_view{};
        return false;
    }
    size_t j = i;
    while (j < rest.size() && rest[j] != ' ' && rest[j] != '\t') ++j;
    tok = rest.substr(i, j - i);
    rest.remove_prefix(j);
    return true;
}

inline bool parse_int_strict(std::string_view s, int& out) noexcept {
    if (s.empty()) return false;
    int v = 0;
    const char* p = s.data();
    const char* e = p + s.size();
    auto res = std::from_chars(p, e, v, 10);
    if (res.ec != std::errc{} || res.ptr != e) return false;
    out = v;
    return true;
}

inline bool parse_u64_strict(std::string_view s, uint64_t& out) noexcept {
    if (s.empty()) return false;
    uint64_t v = 0;
    const char* p = s.data();
    const char* e = p + s.size();
    auto res = std::from_chars(p, e, v, 10);
    if (res.ec != std::errc{} || res.ptr != e) return false;
    out = v;
    return true;
}

inline double parse_double_sv(std::string_view s) noexcept {
    char buf[64];
    const size_t n = s.size() < sizeof(buf) - 1 ? s.size() : sizeof(buf) - 1;
    std::memcpy(buf, s.data(), n);
    buf[n] = '\0';
    return std::atof(buf);
}

inline bool parse_float_strict(std::string_view s, float& out) noexcept {
    if (s.empty() || s.size() >= 64) return false;
    char buf[64];
    std::memcpy(buf, s.data(), s.size());
    buf[s.size()] = '\0';
    char* end = nullptr;
    const double v = std::strtod(buf, &end);
    if (end != buf + s.size() || !std::isfinite(v)) return false;
    out = static_cast<float>(v);
    return true;
}

inline int parse_int_loose(std::string_view s) noexcept {
    int v = 0;
    if (!s.empty()) {
        const char* p = s.data();
        const char* e = p + s.size();
        (void)std::from_chars(p, e, v, 10);
    }
    return v;
}

inline uint64_t parse_u64_loose(std::string_view s) noexcept {
    uint64_t v = 0;
    if (!s.empty()) {
        const char* p = s.data();
        const char* e = p + s.size();
        (void)std::from_chars(p, e, v, 10);
    }
    return v;
}

inline bool parse_id_csv(std::string_view s, std::vector<int>& out) {
    out.clear();
    const char* p = s.data();
    const char* e = p + s.size();
    while (p < e) {
        int v = 0;
        auto res = std::from_chars(p, e, v, 10);
        if (res.ec != std::errc{} || res.ptr == p) return false;
        out.push_back(v);
        p = res.ptr;
        if (p < e) {
            if (*p != ',') return false;
            ++p;
        }
    }
    return !out.empty();
}

inline int hex_val(char c) noexcept {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

inline void pct_decode_into(std::string_view s, std::string& o) {
    o.clear();
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '%' && i + 2 < s.size()) {
            const int hi = hex_val(s[i + 1]);
            const int lo = hex_val(s[i + 2]);
            if (hi >= 0 && lo >= 0) {
                o.push_back(static_cast<char>((hi << 4) | lo));
                i += 2;
                continue;
            }
        }
        o.push_back(s[i]);
    }
}

inline std::string pct_decode_path(std::string_view s) {
    std::string o;
    o.reserve(s.size());
    pct_decode_into(s, o);
    return o;
}

}  // namespace harness_detail

// Zero-copy parser for a single protocol line into `out` (reuses pre-reserved capacities of `out`).
// Returns false and sets `err` on syntax error.
inline bool parse_harness_cmd(std::string_view line, HarnessCmd& out, std::string& err) {
    using namespace harness_detail;
    out.reset();
    FixedVec<std::string_view, 64> w;
    std::string_view rest = line;
    std::string_view tok;
    while (next_ws_tok(rest, tok)) {
        if (!w.try_push_back(tok)) {
            err = "command has too many tokens";
            return false;
        }
    }
    if (w.empty()) { err = "empty command"; return false; }
    const std::string_view op = w[0];

    if (op == "QUIT") { out.kind = HarnessCmdKind::Quit; return true; }
    if (op == "MEM_STATS") { out.kind = HarnessCmdKind::MemStats; return true; }
    if (op == "VISION_STATUS") { out.kind = HarnessCmdKind::VisionStatus; return true; }
    if (op == "GEN") { out.kind = HarnessCmdKind::LegacyGen; return true; }

    if (op == "STOP") {
        out.kind = HarnessCmdKind::Stop;
        out.slot = -1;  // -1 = all slots / active slot
        if (w.size() > 2) { err = "expected: STOP [<slot>]"; return false; }
        if (w.size() == 2 && (!parse_int_strict(w[1], out.slot) || out.slot < 0)) { err = "STOP: bad slot"; return false; }
        return true;
    }
    if (op == "SLOT_RESET") {
        if (w.size() != 2 || !parse_int_strict(w[1], out.slot) || out.slot < 0) { err = "expected: SLOT_RESET <slot>"; return false; }
        out.kind = HarnessCmdKind::SlotReset;
        return true;
    }
    if (op == "SLOT_TRUNCATE") {
        if (w.size() != 3 || !parse_int_strict(w[1], out.slot) || out.slot < 0 || !parse_int_strict(w[2], out.new_pos) || out.new_pos < 0) {
            err = "expected: SLOT_TRUNCATE <slot> <new_pos>";
            return false;
        }
        out.kind = HarnessCmdKind::SlotTruncate;
        return true;
    }
    if (op == "SLOT_FORK") {
        if (w.size() != 3 || !parse_int_strict(w[1], out.slot) || out.slot < 0 || !parse_int_strict(w[2], out.dst_slot) || out.dst_slot < 0) {
            err = "expected: SLOT_FORK <src_slot> <dst_slot>";
            return false;
        }
        out.kind = HarnessCmdKind::SlotFork;
        return true;
    }
    if (op == "GDN_SAVE" || op == "GDN_LOAD") {
        if (w.size() != 3 || !parse_int_strict(w[1], out.slot) || out.slot < 0) {
            err = std::string("expected: ") + std::string(op) + " <slot> <path>";
            return false;
        }
        out.kind = (op == "GDN_SAVE") ? HarnessCmdKind::GdnSave : HarnessCmdKind::GdnLoad;
        pct_decode_into(w[2], out.path);
        return true;
    }
    if (op == "KV_SAVE") {
        if (w.size() < 3 || !parse_int_strict(w[1], out.slot) || out.slot < 0) {
            err = "expected: KV_SAVE <slot> <path> [from_page=<P>]";
            return false;
        }
        out.kind = HarnessCmdKind::KvSave;
        pct_decode_into(w[2], out.path);
        for (size_t k = 3; k < w.size(); ++k) {
            if (w[k].size() >= 10 && w[k].substr(0, 10) == "from_page=") {
                if (!parse_int_strict(w[k].substr(10), out.from_page) || out.from_page < 0) {
                    err = "KV_SAVE: bad from_page";
                    return false;
                }
            } else {
                err = std::string("KV_SAVE: unknown key ") + std::string(w[k]);
                return false;
            }
        }
        return true;
    }
    if (op == "KV_LOAD") {
        if (w.size() < 3 || !parse_int_strict(w[1], out.slot) || out.slot < 0) {
            err = "expected: KV_LOAD <slot> <path> [pages=<N>]";
            return false;
        }
        out.kind = HarnessCmdKind::KvLoad;
        pct_decode_into(w[2], out.path);
        for (size_t k = 3; k < w.size(); ++k) {
            if (w[k].size() >= 6 && w[k].substr(0, 6) == "pages=") {
                if (!parse_int_strict(w[k].substr(6), out.pages) || out.pages < 0) {
                    err = "KV_LOAD: bad pages";
                    return false;
                }
            } else {
                err = std::string("KV_LOAD: unknown key ") + std::string(w[k]);
                return false;
            }
        }
        return true;
    }
    if (op == "PREFILL") {
        if (w.size() < 3 || !parse_int_strict(w[1], out.slot) || out.slot < 0) {
            err = "expected: PREFILL <slot> [image=<path> ...] <id,id,...>";
            return false;
        }
        out.kind = HarnessCmdKind::Prefill;
        for (size_t k = 2; k + 1 < w.size(); ++k) {
            if (w[k].size() >= 6 && w[k].substr(0, 6) == "image=") {
                out.images.push_back(pct_decode_path(w[k].substr(6)));
            } else {
                err = std::string("PREFILL: unknown key ") + std::string(w[k]);
                return false;
            }
        }
        if (!parse_id_csv(w.back(), out.ids)) { err = "PREFILL: bad token id list"; return false; }
        return true;
    }
    if (op == "DECODE") {
        if (w.size() < 3 || !parse_int_strict(w[1], out.slot) || out.slot < 0 || !parse_int_strict(w[2], out.max_new) || out.max_new < 0) {
            err = "expected: DECODE <slot> <max_new> [temp=F top_p=F top_k=N min_p=F seed=N spec=0|1 stop=id,id post_temp=F think_start_id=N think_end_id=N in_think=0|1]";
            return false;
        }
        out.kind = HarnessCmdKind::Decode;
        for (size_t k = 3; k < w.size(); ++k) {
            const size_t eq = w[k].find('=');
            if (eq == std::string_view::npos) { err = std::string("DECODE: bad key ") + std::string(w[k]); return false; }
            const std::string_view key = w[k].substr(0, eq), val = w[k].substr(eq + 1);
            if (key == "temp" || key == "temperature") out.temperature = static_cast<float>(parse_double_sv(val));
            else if (key == "top_p") out.top_p = static_cast<float>(parse_double_sv(val));
            else if (key == "min_p") out.min_p = static_cast<float>(parse_double_sv(val));
            else if (key == "top_k") { const int tk = parse_int_loose(val); out.top_k = (tk <= 0 || tk > 64) ? 64 : tk; }
            else if (key == "seed") out.seed = parse_u64_loose(val);
            else if (key == "spec") out.spec = parse_int_loose(val) ? 1 : 0;
            else if (key == "post_temp") {
                if (!parse_float_strict(val, out.post_temp)) { err = "DECODE: bad post_temp"; return false; }
            } else if (key == "think_start_id") {
                if (!parse_int_strict(val, out.think_start_id) || out.think_start_id < -1) { err = "DECODE: bad think_start_id"; return false; }
            } else if (key == "think_end_id") {
                if (!parse_int_strict(val, out.think_end_id) || out.think_end_id < -1) { err = "DECODE: bad think_end_id"; return false; }
            } else if (key == "in_think") {
                int v = 0;
                if (!parse_int_strict(val, v) || (v != 0 && v != 1)) { err = "DECODE: bad in_think"; return false; }
                out.in_think = v;
            } else if (key == "stop") {
                if (!parse_id_csv(val, out.stop_ids)) { err = "DECODE: bad stop list"; return false; }
            } else {
                err = std::string("DECODE: unknown key ") + std::string(key);
                return false;
            }
        }
        return true;
    }

    err = std::string("unknown command: ") + std::string(op);
    return false;
}

}  // namespace strata::q4lite
