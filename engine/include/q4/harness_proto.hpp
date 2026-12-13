// engine/include/q4/harness_proto.hpp - Typed Engine <-> Harness IPC protocol parser
// matching docs/HARNESS_API.md, while keeping backward compatibility with legacy GEN/STOP/QUIT.
#pragma once

#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

namespace strata::q4lite {

enum class HarnessCmdKind {
    Invalid = 0,
    LegacyGen,     // GEN <max_new> [k=v ...] <id,id,...>
    Prefill,       // PREFILL <slot> [image=<path> ...] <id,id,...>
    Decode,        // DECODE <slot> <max_new> [temp=F top_p=F top_k=N min_p=F seed=N spec=0|1 stop=id,id]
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
    std::string path;
    std::vector<std::string> images;
    std::vector<int> ids;
    std::vector<int> stop_ids;
};

namespace harness_detail {

inline std::vector<std::string> split_ws(const std::string& line) {
    std::vector<std::string> w;
    size_t i = 0;
    while (i < line.size()) {
        while (i < line.size() && (line[i] == ' ' || line[i] == '\t')) ++i;
        size_t j = i;
        while (j < line.size() && line[j] != ' ' && line[j] != '\t') ++j;
        if (j > i) w.push_back(line.substr(i, j - i));
        i = j;
    }
    return w;
}

inline bool parse_int_strict(const std::string& s, int& out) {
    if (s.empty()) return false;
    char* e = nullptr;
    const long v = std::strtol(s.c_str(), &e, 10);
    if (*e != '\0') return false;
    out = static_cast<int>(v);
    return true;
}

inline bool parse_id_csv(const std::string& s, std::vector<int>& out) {
    out.clear();
    size_t p = 0;
    while (p < s.size()) {
        char* e = nullptr;
        const long v = std::strtol(s.c_str() + p, &e, 10);
        if (e == s.c_str() + p) return false;
        out.push_back(static_cast<int>(v));
        p = static_cast<size_t>(e - s.c_str());
        if (p < s.size()) {
            if (s[p] != ',') return false;
            ++p;
        }
    }
    return !out.empty();
}

inline std::string pct_decode_path(const std::string& s) {
    std::string o;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '%' && i + 2 < s.size() &&
            std::isxdigit(static_cast<unsigned char>(s[i + 1])) &&
            std::isxdigit(static_cast<unsigned char>(s[i + 2]))) {
            o += static_cast<char>(std::strtol(s.substr(i + 1, 2).c_str(), nullptr, 16));
            i += 2;
        } else {
            o += s[i];
        }
    }
    return o;
}

}  // namespace harness_detail

// Parses a single protocol line into `out`. Returns false and sets `err` on syntax error.
inline bool parse_harness_cmd(const std::string& line, HarnessCmd& out, std::string& err) {
    using namespace harness_detail;
    out = HarnessCmd{};
    const auto w = split_ws(line);
    if (w.empty()) { err = "empty command"; return false; }
    const std::string& op = w[0];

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
            err = "expected: " + op + " <slot> <path>";
            return false;
        }
        out.kind = (op == "GDN_SAVE") ? HarnessCmdKind::GdnSave : HarnessCmdKind::GdnLoad;
        out.path = pct_decode_path(w[2]);
        return true;
    }
    if (op == "KV_SAVE") {
        if (w.size() < 3 || !parse_int_strict(w[1], out.slot) || out.slot < 0) {
            err = "expected: KV_SAVE <slot> <path> [from_page=<P>]";
            return false;
        }
        out.kind = HarnessCmdKind::KvSave;
        out.path = pct_decode_path(w[2]);
        for (size_t k = 3; k < w.size(); ++k) {
            if (w[k].rfind("from_page=", 0) == 0) {
                if (!parse_int_strict(w[k].substr(10), out.from_page) || out.from_page < 0) {
                    err = "KV_SAVE: bad from_page";
                    return false;
                }
            } else {
                err = "KV_SAVE: unknown key " + w[k];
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
        out.path = pct_decode_path(w[2]);
        for (size_t k = 3; k < w.size(); ++k) {
            if (w[k].rfind("pages=", 0) == 0) {
                if (!parse_int_strict(w[k].substr(6), out.pages) || out.pages < 0) {
                    err = "KV_LOAD: bad pages";
                    return false;
                }
            } else {
                err = "KV_LOAD: unknown key " + w[k];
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
            if (w[k].rfind("image=", 0) == 0) {
                out.images.push_back(pct_decode_path(w[k].substr(6)));
            } else {
                err = "PREFILL: unknown key " + w[k];
                return false;
            }
        }
        if (!parse_id_csv(w.back(), out.ids)) { err = "PREFILL: bad token id list"; return false; }
        return true;
    }
    if (op == "DECODE") {
        if (w.size() < 3 || !parse_int_strict(w[1], out.slot) || out.slot < 0 || !parse_int_strict(w[2], out.max_new) || out.max_new < 0) {
            err = "expected: DECODE <slot> <max_new> [temp=F top_p=F top_k=N min_p=F seed=N spec=0|1 stop=id,id]";
            return false;
        }
        out.kind = HarnessCmdKind::Decode;
        for (size_t k = 3; k < w.size(); ++k) {
            const size_t eq = w[k].find('=');
            if (eq == std::string::npos) { err = "DECODE: bad key " + w[k]; return false; }
            const std::string key = w[k].substr(0, eq), val = w[k].substr(eq + 1);
            if (key == "temp" || key == "temperature") out.temperature = static_cast<float>(std::atof(val.c_str()));
            else if (key == "top_p") out.top_p = static_cast<float>(std::atof(val.c_str()));
            else if (key == "min_p") out.min_p = static_cast<float>(std::atof(val.c_str()));
            else if (key == "top_k") { const int tk = std::atoi(val.c_str()); out.top_k = (tk <= 0 || tk > 64) ? 64 : tk; }
            else if (key == "seed") out.seed = static_cast<uint64_t>(std::strtoull(val.c_str(), nullptr, 10));
            else if (key == "spec") out.spec = std::atoi(val.c_str()) ? 1 : 0;
            else if (key == "stop") {
                if (!parse_id_csv(val, out.stop_ids)) { err = "DECODE: bad stop list"; return false; }
            } else {
                err = "DECODE: unknown key " + key;
                return false;
            }
        }
        return true;
    }

    err = "unknown command: " + op;
    return false;
}

}  // namespace strata::q4lite
