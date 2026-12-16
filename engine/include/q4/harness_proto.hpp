// engine/include/q4/harness_proto.hpp - Typed Engine <-> Harness IPC protocol parser
// matching docs/HARNESS_API.md, while keeping backward compatibility with legacy GEN/STOP/QUIT.
#pragma once

#include "q4/fixed_containers.hpp"

#include <atomic>
#include <cctype>
#include <charconv>
#include <chrono>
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
    Stats,         // STATS (mean decode/prefill TPS + live currently-running TPS)
    SuffixSeed,    // SUFFIX_SEED <slot> <id,id,...>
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

// Zero-alloc, lock-free thread-safe tracker for Harness TPS telemetry:
//   - Mean decode TPS & mean prefill TPS across the session (cumulative tokens / cumulative ms)
//   - Currently running (live) decode/prefill TPS updated per prefill chunk & per decode step/window
//   - Safe to read asynchronously from LineInput while PREFILL or DECODE is running!
class HarnessTpsTracker {
public:
    enum Phase : int32_t {
        Idle = 0,
        Prefill = 1,
        Decode = 2,
    };

    void reset() noexcept {
        write_begin();
        phase_.store(Idle, std::memory_order_relaxed);
        active_slot_.store(-1, std::memory_order_relaxed);
        cur_toks_.store(0, std::memory_order_relaxed);
        cur_ms_x100_.store(0, std::memory_order_relaxed);
        cur_tps_x100_.store(0, std::memory_order_relaxed);
        cum_decode_toks_.store(0, std::memory_order_relaxed);
        cum_decode_ms_x100_.store(0, std::memory_order_relaxed);
        cum_prefill_toks_.store(0, std::memory_order_relaxed);
        cum_prefill_ms_x100_.store(0, std::memory_order_relaxed);
        last_decode_tps_x100_.store(0, std::memory_order_relaxed);
        last_prefill_tps_x100_.store(0, std::memory_order_relaxed);
        win_head_ = 0;
        win_count_ = 0;
        write_end();
    }

    void begin_prefill(int slot) noexcept {
        write_begin();
        active_slot_.store(slot, std::memory_order_relaxed);
        cur_toks_.store(0, std::memory_order_relaxed);
        cur_ms_x100_.store(0, std::memory_order_relaxed);
        cur_tps_x100_.store(0, std::memory_order_relaxed);
        phase_.store(Prefill, std::memory_order_relaxed);
        write_end();
    }

    // Called after each prefill chunk: updates live chunk TPS + in-flight prefill totals.
    void note_prefill_chunk(int slot, uint64_t done_toks, double total_ms, uint64_t chunk_toks, double chunk_ms) noexcept {
        const double live = (chunk_toks > 0 && chunk_ms > 0.0)
                                ? (static_cast<double>(chunk_toks) / (chunk_ms * 1e-3))
                                : (total_ms > 0.0 ? static_cast<double>(done_toks) / (total_ms * 1e-3) : 0.0);
        write_begin();
        active_slot_.store(slot, std::memory_order_relaxed);
        cur_toks_.store(done_toks, std::memory_order_relaxed);
        cur_ms_x100_.store(to_x100(total_ms), std::memory_order_relaxed);
        cur_tps_x100_.store(to_x100(live), std::memory_order_relaxed);
        phase_.store(Prefill, std::memory_order_relaxed);
        write_end();
    }

    void end_prefill(uint64_t total_toks, double total_ms) noexcept {
        write_begin();
        if (total_toks > 0 && total_ms > 0.0) {
            cum_prefill_toks_.store(cum_prefill_toks_.load(std::memory_order_relaxed) + total_toks,
                                    std::memory_order_relaxed);
            cum_prefill_ms_x100_.store(cum_prefill_ms_x100_.load(std::memory_order_relaxed) + to_x100(total_ms),
                                       std::memory_order_relaxed);
            last_prefill_tps_x100_.store(to_x100(static_cast<double>(total_toks) / (total_ms * 1e-3)),
                                         std::memory_order_relaxed);
        }
        cur_toks_.store(0, std::memory_order_relaxed);
        cur_ms_x100_.store(0, std::memory_order_relaxed);
        cur_tps_x100_.store(0, std::memory_order_relaxed);
        active_slot_.store(-1, std::memory_order_relaxed);
        phase_.store(Idle, std::memory_order_relaxed);
        write_end();
    }

    void begin_decode(int slot, double t_start_s, uint64_t base_toks = 0) noexcept {
        write_begin();
        win_head_ = 0;
        win_count_ = 1;
        win_tok_[0] = base_toks;
        win_t_[0] = t_start_s;
        active_slot_.store(slot, std::memory_order_relaxed);
        cur_toks_.store(base_toks, std::memory_order_relaxed);
        cur_ms_x100_.store(0, std::memory_order_relaxed);
        cur_tps_x100_.store(0, std::memory_order_relaxed);
        phase_.store(Decode, std::memory_order_relaxed);
        write_end();
    }

    // Called as decode tokens are emitted (per token or per spec round): computes rolling windowed
    // live decode TPS over the recent ~0.5 s (or last up to 31 observations) so speed changes show immediately.
    void note_decode_progress(int slot, uint64_t made_toks, double elapsed_ms, double now_s) noexcept {
        // Push sample into fixed 32-entry ring buffer (zero heap allocs).
        const uint32_t idx = (win_head_ + win_count_) & (kWinCap - 1u);
        win_tok_[idx] = made_toks;
        win_t_[idx] = now_s;
        if (win_count_ < kWinCap) {
            ++win_count_;
        } else {
            win_head_ = (win_head_ + 1u) & (kWinCap - 1u);
        }
        // Advance window tail so span stays >= 0.35 s when available (smooth yet responsive to burst/dip shifts).
        while (win_count_ > 2u) {
            const uint32_t next_head = (win_head_ + 1u) & (kWinCap - 1u);
            if ((now_s - win_t_[next_head]) >= 0.35) {
                win_head_ = next_head;
                --win_count_;
            } else {
                break;
            }
        }
        const double dt_win = now_s - win_t_[win_head_];
        const uint64_t dtok_win = made_toks >= win_tok_[win_head_] ? (made_toks - win_tok_[win_head_]) : 0u;
        double live = 0.0;
        if (dt_win >= 1e-4 && dtok_win > 0u) {
            live = static_cast<double>(dt_win > 0.0 ? dtok_win / dt_win : 0.0);
        } else if (elapsed_ms > 0.0 && made_toks > 0u) {
            live = static_cast<double>(made_toks) / (elapsed_ms * 1e-3);
        }
        write_begin();
        active_slot_.store(slot, std::memory_order_relaxed);
        cur_toks_.store(made_toks, std::memory_order_relaxed);
        cur_ms_x100_.store(to_x100(elapsed_ms), std::memory_order_relaxed);
        cur_tps_x100_.store(to_x100(live), std::memory_order_relaxed);
        phase_.store(Decode, std::memory_order_relaxed);
        write_end();
    }

    void end_decode(uint64_t total_toks, double total_ms) noexcept {
        write_begin();
        if (total_toks > 0 && total_ms > 0.0) {
            cum_decode_toks_.store(cum_decode_toks_.load(std::memory_order_relaxed) + total_toks,
                                   std::memory_order_relaxed);
            cum_decode_ms_x100_.store(cum_decode_ms_x100_.load(std::memory_order_relaxed) + to_x100(total_ms),
                                      std::memory_order_relaxed);
            last_decode_tps_x100_.store(to_x100(static_cast<double>(total_toks) / (total_ms * 1e-3)),
                                        std::memory_order_relaxed);
        }
        cur_toks_.store(0, std::memory_order_relaxed);
        cur_ms_x100_.store(0, std::memory_order_relaxed);
        cur_tps_x100_.store(0, std::memory_order_relaxed);
        active_slot_.store(-1, std::memory_order_relaxed);
        phase_.store(Idle, std::memory_order_relaxed);
        write_end();
    }

    // Add standalone completed batch/step decode stats without clobbering active phase (for multi-slot B>=2).
    void add_completed_decode(uint64_t toks, double ms) noexcept {
        if (toks > 0 && ms > 0.0) {
            write_begin();
            cum_decode_toks_.store(cum_decode_toks_.load(std::memory_order_relaxed) + toks,
                                   std::memory_order_relaxed);
            cum_decode_ms_x100_.store(cum_decode_ms_x100_.load(std::memory_order_relaxed) + to_x100(ms),
                                      std::memory_order_relaxed);
            last_decode_tps_x100_.store(to_x100(static_cast<double>(toks) / (ms * 1e-3)),
                                        std::memory_order_relaxed);
            write_end();
        }
    }

    void add_completed_prefill(uint64_t toks, double ms) noexcept {
        if (toks > 0 && ms > 0.0) {
            write_begin();
            cum_prefill_toks_.store(cum_prefill_toks_.load(std::memory_order_relaxed) + toks,
                                    std::memory_order_relaxed);
            cum_prefill_ms_x100_.store(cum_prefill_ms_x100_.load(std::memory_order_relaxed) + to_x100(ms),
                                       std::memory_order_relaxed);
            last_prefill_tps_x100_.store(to_x100(static_cast<double>(toks) / (ms * 1e-3)),
                                         std::memory_order_relaxed);
            write_end();
        }
    }

    struct Snapshot {
        Phase phase = Idle;
        int32_t slot = -1;
        double cur_tps = 0.0;
        double cur_decode_tps = 0.0;
        double cur_prefill_tps = 0.0;
        double mean_decode_tps = 0.0;
        double mean_prefill_tps = 0.0;
        double last_decode_tps = 0.0;
        double last_prefill_tps = 0.0;
        uint64_t cur_toks = 0;
        double cur_ms = 0.0;
        uint64_t decode_toks = 0;
        double decode_ms = 0.0;
        uint64_t prefill_toks = 0;
        double prefill_ms = 0.0;
    };

    Snapshot snapshot() const noexcept {
        Phase ph = Idle;
        int32_t slot = -1;
        uint64_t cur_toks = 0, cur_ms_x100 = 0, cur_tps_x100 = 0;
        uint64_t cum_d_toks = 0, cum_d_ms_x100 = 0, cum_p_toks = 0, cum_p_ms_x100 = 0;
        uint64_t last_d_x100 = 0, last_p_x100 = 0;
        for (;;) {
            const uint64_t s0 = seq_.load(std::memory_order_acquire);
            if ((s0 & 1u) != 0u) continue;
            ph = static_cast<Phase>(phase_.load(std::memory_order_relaxed));
            slot = active_slot_.load(std::memory_order_relaxed);
            cur_toks = cur_toks_.load(std::memory_order_relaxed);
            cur_ms_x100 = cur_ms_x100_.load(std::memory_order_relaxed);
            cur_tps_x100 = cur_tps_x100_.load(std::memory_order_relaxed);
            cum_d_toks = cum_decode_toks_.load(std::memory_order_relaxed);
            cum_d_ms_x100 = cum_decode_ms_x100_.load(std::memory_order_relaxed);
            cum_p_toks = cum_prefill_toks_.load(std::memory_order_relaxed);
            cum_p_ms_x100 = cum_prefill_ms_x100_.load(std::memory_order_relaxed);
            last_d_x100 = last_decode_tps_x100_.load(std::memory_order_relaxed);
            last_p_x100 = last_prefill_tps_x100_.load(std::memory_order_relaxed);
            std::atomic_thread_fence(std::memory_order_acquire);
            if (seq_.load(std::memory_order_relaxed) == s0) break;
        }
        Snapshot s{};
        s.phase = ph;
        s.slot = slot;
        s.cur_toks = cur_toks;
        s.cur_ms = static_cast<double>(cur_ms_x100) * 0.01;
        s.cur_tps = (ph == Idle) ? 0.0 : (static_cast<double>(cur_tps_x100) * 0.01);
        s.cur_decode_tps = (ph == Decode) ? s.cur_tps : 0.0;
        s.cur_prefill_tps = (ph == Prefill) ? s.cur_tps : 0.0;

        uint64_t d_toks = cum_d_toks;
        double d_ms = static_cast<double>(cum_d_ms_x100) * 0.01;
        uint64_t p_toks = cum_p_toks;
        double p_ms = static_cast<double>(cum_p_ms_x100) * 0.01;
        if (ph == Decode) {
            d_toks += s.cur_toks;
            d_ms += s.cur_ms;
        } else if (ph == Prefill) {
            p_toks += s.cur_toks;
            p_ms += s.cur_ms;
        }
        s.decode_toks = d_toks;
        s.decode_ms = d_ms;
        s.prefill_toks = p_toks;
        s.prefill_ms = p_ms;
        s.mean_decode_tps = (d_toks > 0 && d_ms > 0.0) ? (static_cast<double>(d_toks) / (d_ms * 1e-3)) : 0.0;
        s.mean_prefill_tps = (p_toks > 0 && p_ms > 0.0) ? (static_cast<double>(p_toks) / (p_ms * 1e-3)) : 0.0;
        s.last_decode_tps = static_cast<double>(last_d_x100) * 0.01;
        s.last_prefill_tps = static_cast<double>(last_p_x100) * 0.01;
        return s;
    }

    int format_stats(char* buf, size_t cap) const noexcept {
        const Snapshot s = snapshot();
        const char* pname = (s.phase == Prefill) ? "prefill" : ((s.phase == Decode) ? "decode" : "idle");
        return std::snprintf(
            buf, cap,
            "STATS phase=%s slot=%d cur_tps=%.2f cur_decode_tps=%.2f cur_prefill_tps=%.2f "
            "mean_decode_tps=%.2f mean_prefill_tps=%.2f last_decode_tps=%.2f last_prefill_tps=%.2f "
            "decode_toks=%llu decode_ms=%.1f prefill_toks=%llu prefill_ms=%.1f",
            pname, s.slot, s.cur_tps, s.cur_decode_tps, s.cur_prefill_tps,
            s.mean_decode_tps, s.mean_prefill_tps, s.last_decode_tps, s.last_prefill_tps,
            static_cast<unsigned long long>(s.decode_toks), s.decode_ms,
            static_cast<unsigned long long>(s.prefill_toks), s.prefill_ms);
    }

    int format_live(char* buf, size_t cap, int slot) const noexcept {
        const Snapshot s = snapshot();
        const char* pname = (s.phase == Prefill) ? "prefill" : "decode";
        return std::snprintf(
            buf, cap,
            "TPS_LIVE %d phase=%s cur_tps=%.2f mean_decode_tps=%.2f mean_prefill_tps=%.2f toks=%llu ms=%.1f",
            slot, pname, s.cur_tps, s.mean_decode_tps, s.mean_prefill_tps,
            static_cast<unsigned long long>(s.cur_toks), s.cur_ms);
    }

private:
    static uint64_t to_x100(double v) noexcept {
        if (!std::isfinite(v) || v <= 0.0) return 0u;
        const double scaled = v * 100.0;
        if (scaled >= 1e16) return 0xFFFFFFFFFFFFULL;
        return static_cast<uint64_t>(scaled + 0.5);
    }

    void write_begin() noexcept {
        const uint64_t s = seq_.load(std::memory_order_relaxed);
        seq_.store(s + 1u, std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_release);
    }

    void write_end() noexcept {
        const uint64_t s = seq_.load(std::memory_order_relaxed);
        seq_.store(s + 1u, std::memory_order_release);
    }

    static constexpr uint32_t kWinCap = 32u;
    std::atomic<uint64_t> seq_{0};
    std::atomic<int32_t> phase_{Idle};
    std::atomic<int32_t> active_slot_{-1};
    std::atomic<uint64_t> cur_toks_{0};
    std::atomic<uint64_t> cur_ms_x100_{0};
    std::atomic<uint64_t> cur_tps_x100_{0};
    std::atomic<uint64_t> cum_decode_toks_{0};
    std::atomic<uint64_t> cum_decode_ms_x100_{0};
    std::atomic<uint64_t> cum_prefill_toks_{0};
    std::atomic<uint64_t> cum_prefill_ms_x100_{0};
    std::atomic<uint64_t> last_decode_tps_x100_{0};
    std::atomic<uint64_t> last_prefill_tps_x100_{0};
    uint64_t win_tok_[kWinCap] = {};
    double win_t_[kWinCap] = {};
    uint32_t win_head_ = 0;
    uint32_t win_count_ = 0;
};

// Zero-alloc suffix token truncation for SLOT_TRUNCATE (safe when tok holds only the trailing 16K .tok window at pos > 16384).
inline void truncate_suffix_tokens(std::vector<int>& tok, int old_pos, int new_pos, int uncomm = 0) noexcept {
    const int drop = (old_pos > new_pos ? (old_pos - new_pos) : 0) + (uncomm > 0 ? uncomm : 0);
    if (drop <= 0) return;
    if (static_cast<size_t>(drop) >= tok.size()) tok.clear();
    else tok.resize(tok.size() - static_cast<size_t>(drop));
}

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
    if (op == "STATS") { out.kind = HarnessCmdKind::Stats; return true; }
    if (op == "GEN") { out.kind = HarnessCmdKind::LegacyGen; return true; }

    if (op == "SUFFIX_SEED") {
        if (w.size() != 3 || !parse_int_strict(w[1], out.slot) || out.slot < 0) {
            err = "expected: SUFFIX_SEED <slot> <id,id,...>";
            return false;
        }
        if (!parse_id_csv(w[2], out.ids)) {
            err = "SUFFIX_SEED: bad token id list";
            return false;
        }
        out.kind = HarnessCmdKind::SuffixSeed;
        return true;
    }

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
