// src/q4lite/q4_serve.hpp - `strata-q4-lite --serve`: Strata's engine line protocol over Q4Engine (the same protocol as ling32_serve.hpp / hy4_serve.hip.h).
//
// terminal/serve/server.py (StrataEngine) starts the engine as `strata-q4-lite --serve <args>` with text pipes and talks to it in lines; the tokenizer, the chat template,
// tool-call parsing and the HTTP APIs stay in Python (ids in, ids out): the engine has no tokenizer.
//
//   stdout, at start:      INFO engine=strata-q4-lite-serve-0 arch=qwen4exp_q4_lite backend=cuda model=... layers=40 vocab=248320 chunk=N session_reuse=1 tier=A|B|C
//                          vram_ranks=N host_ranks=N ... spec=off images=0 loop=0       then exactly one      READY <max_context> stop
//   stdin, per request:    GEN <max_new> [temperature=F top_p=F top_k=N min_p=F seed=N penalty_repeat=F penalty_freq=F penalty_present=F penalty_last_n=N pen_from=N] id,id,...
//                          (Ling's keys plus min_p / penalty_* / pen_from of the Flash-Next engine; `thinking`, pcie_frac, spec_min_p, prefill_pipe are accepted and ignored;
//                          image=<path> is refused with ERR image: the picture reader is not built yet.)
//   stdout, per request:   [RESUME n]  PP <done> <total> <ms> <tok/s> (per prefill chunk)  T <id> (per token)
//                          STAT prefetch_hit=0 h2d_mb_per_tok=<x> ssd_mb_per_tok=0 decode_tps=<x> prefill_tps=<x>
//                          DONE <made> <prompt_tokens> <prompt_ms> <decode_ms> <stop|length|cancel|nonfinite> 0 0 <reused> 0 0
//   stdin, any time:       STOP (end the running request at the next token / chunk boundary: DONE ... cancel)     QUIT (or EOF: free the GPU and exit)
//   errors:                ERR <text>   (a bad request line: the engine stays up; a failed forward: ERR forward: ... and exit 1)
//
// Only protocol lines go to stdout; everything else (the loader's reports, notes about ignored flags) goes to stderr.
//
// Prefix reuse (always on): the KV caches and the GDN / conv state stay between requests.  A prompt that extends the resident tokens (the previous prompt plus what it generated, minus the
// last token that was never fed) continues from there; anything else resets (the recurrent state cannot be rewound).  RESUME n says how many prompt tokens were not read again.
#pragma once

#include "q4_engine.hpp"
#include "q4_mtp.hpp"
#include "q4_vision.hpp"
#include "../harness/snapshot_io.hpp"
#include "q4/fixed_containers.hpp"
#include "q4/harness_proto.hpp"
#include "q4/mem_pool.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace strata::q4lite {

struct ServeCfg {
    int max_ctx = 8192, chunk = 256;
    std::string model_base, tier = "A", extra_info;   // extra_info: more key=value words for the INFO line
    int layers = 40, vocab = 248320;
    std::vector<int> eos = {248046, 248044};          // <|im_end|>, <|endoftext|> (generation_config.json)
    int vram_ranks = 0, host_ranks = 0;
    double h2d_mb_per_tok = 0.0;                      // expert bytes the kernels read from host memory per decoded token (tier B), reported in STAT
    Q4Mtp* mtp = nullptr;                             // the MTP drafter (--mtp): speculative decoding, `spec=mtp` in INFO
    int n_embd = 2048;                                // the model width (the picture rows must match it)
    int slots = 1;                                    // --parallel N: batch slots (q4_serve_batch.hpp); 1 = the single-request loop below
    LookupCfg lookup;                                 // host draft sources (--lookup / --num-draft); --lookup 4 default with --mtp
    DynamicMtpCfg dynamic_mtp;                        // dynamic cost-benefit variable depth / branching tree (--mtp-tree / --mtp-max-n)
    Q4Vision* vision = nullptr;                       // --vision: the picture reader (header checked, weights on the card at the first picture); null = pictures are off (ERR image)
    int64_t prefill_yield_tokens = 0;                 // STRATA_PREFILL_YIELD_TOKENS / --prefill-yield-tokens (q4_serve_batch.hpp): 0 = off (every pass reads `chunk` tokens)
    bool prefill_yield_exact = false;                 // STRATA_PREFILL_YIELD_TOKENS_EXACT: whole chunks only (prefill_yield.hpp)
    bool seal_on_ready = true;                        // seal global_pool() right before printing READY (after serve buffers are pre-allocated)
    std::string mtp_vocab_file;                       // optional Q4AVEMA2 path for throttled between-turn atomic saves
    std::function<std::string()> mem_stats_fn;        // optional MEM_STATS provider; leave null to use zero-alloc stack buffer Q4Engine::format_mem_stats()
    std::function<void(bool&, uint64_t&)> vision_status_fn;  // optional VISION_STATUS provider (loaded, bytes)
};

namespace serve_detail {

#ifndef _MSC_VER
inline void proto(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
#endif
inline FILE* g_out = nullptr;   // the protocol stream (a dup of the original stdout: every other printf of the process is moved to stderr in serve mode)
inline std::mutex& proto_mutex() {
    static std::mutex mu;
    return mu;
}
inline void proto(const char* fmt, ...) {
    char buf[2048];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    std::lock_guard<std::mutex> lk(proto_mutex());
    FILE* o = g_out ? g_out : stdout;
    fputs(buf, o);
    fputc('\n', o);
    fflush(o);
}

inline double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

inline bool harness_telemetry_enabled() noexcept {
    const char* e = std::getenv("STRATA_HARNESS_TELEMETRY");
    return e && e[0] && e[0] != '0' && e[0] != 'f' && e[0] != 'F' && e[0] != 'n' && e[0] != 'N';
}

inline void emit_tps_stats(const HarnessTpsTracker& tps) noexcept {
    char buf[512];
    tps.format_stats(buf, sizeof(buf));
    proto("%s", buf);
}

inline void emit_tps_live(const HarnessTpsTracker& tps, int slot) noexcept {
    char buf[256];
    tps.format_live(buf, sizeof(buf), slot);
    proto("%s", buf);
}

inline void emit_spec_stats(int slot, const SpecStats& sstats) noexcept {
    long tried_sum = 0, acc_sum = 0;
    for (int j = 0; j < 16; ++j) {
        tried_sum += sstats.tried[j];
        acc_sum += sstats.accepted[j];
    }
    const double avg_n = sstats.rounds > 0 ? static_cast<double>(sstats.width_sum) / static_cast<double>(sstats.rounds) : 0.0;
    const double acc_rate = tried_sum > 0 ? static_cast<double>(acc_sum) / static_cast<double>(tried_sum) : 0.0;
    proto("SPEC_STATS %d rounds=%ld emitted=%ld avg_n=%.2f accept_rate=%.4f lookup_rounds=%ld mtp_rounds=%ld plain_fb=%ld verify_ms=%.1f mtp_ms=%.1f",
          slot, sstats.rounds, sstats.emitted, avg_n, acc_rate,
          sstats.src_rounds[1], sstats.src_rounds[0], sstats.plain_fallback_rounds, sstats.verify_ms, sstats.mtp_ms);
}

// Zero-alloc helper: forwards deduplicated EOS + per-request stop IDs (up to 64) to SpecDecoder
// so drafts never expand past a stop token. Returns false if unique stop tokens exceed 64 (caller disables spec).
inline bool set_spec_stop_tokens(SpecDecoder* spec, const std::vector<int>& eos, const std::vector<int>& extra) noexcept {
    int stops[64];
    int n = 0;
    auto add = [&](int id) noexcept -> bool {
        if (id < 0) return true;
        for (int i = 0; i < n; ++i) {
            if (stops[i] == id) return true;
        }
        if (n >= 64) return false;
        stops[n++] = id;
        return true;
    };
    bool ok = true;
    for (int id : eos) if (!add(id)) ok = false;
    for (int id : extra) if (!add(id)) ok = false;
    if (spec) spec->set_stop_tokens(stops, n);
    return ok;
}

// Zero-alloc between-turn throttle for Q4AVEMA2 persistent adaptive draft-vocab saves.
struct VocabSaveThrottle {
    static constexpr uint64_t kMinDirtyTokens = 4096u;
    static constexpr double kMinIntervalS = 300.0;
    uint64_t dirty_tokens = 0;
    double last_save_s = 0.0;

    void init() noexcept {
        dirty_tokens = 0;
        last_save_s = now_s();
    }

    void note_tokens(int n) noexcept {
        if (n > 0) dirty_tokens += static_cast<uint64_t>(n);
    }

    // Strictly invoked between turns (after DONE is flushed); zero heap allocs when `verr` is pre-reserved.
    // Delegates dirty-token/interval/non-blocking-flock gating directly to AdaptiveDraftVocab::maybe_save_ema_file.
    void maybe_save(const ServeCfg& cfg, std::string& verr) noexcept {
        if (!cfg.mtp || cfg.mtp_vocab_file.empty() || !cfg.mtp->using_adaptive_vocab()) return;
        verr.clear();
        (void)cfg.mtp->maybe_save_vocab_file(cfg.mtp_vocab_file, /*on_exit=*/false, verr);
    }
};

// stdin on its own thread: STOP and STOP <slot> are seen while a request runs.
// Uses a fixed ring of pre-reserved line buffers swapped with the consumer (0 heap allocations after start()).
class LineInput {
    struct State {
        static constexpr size_t kCap = 8;
        std::atomic<bool> stop{false};
        std::atomic<uint64_t> stop_slots{0};
        bool stats_enabled = false;
        HarnessTpsTracker tps;
        std::mutex mutex;
        std::condition_variable ready;
        std::condition_variable space;
        std::string ring[kCap];
        size_t head = 0, tail = 0, count = 0;
        bool eof = false;
    };
    std::shared_ptr<State> state_ = std::make_shared<State>();

public:
    std::atomic<bool>& stop = state_->stop;
    std::atomic<uint64_t>& stop_slots = state_->stop_slots;
    HarnessTpsTracker& tps() noexcept { return state_->tps; }
    bool slot_stopped(int k) const {
        if (stop.load()) return true;
        return k >= 0 && k < 64 && ((stop_slots.load() & (1ULL << k)) != 0);
    }
    void clear_slot_stop(int k) {
        if (k >= 0 && k < 64) stop_slots.fetch_and(~(1ULL << k));
    }
    void start(size_t line_cap = 131072, bool enable_stats = true) {
        state_->stats_enabled = enable_stats;
        for (size_t i = 0; i < State::kCap; ++i) {
            state_->ring[i].reserve(line_cap);
        }
        std::string init_buf;
        init_buf.reserve(line_cap);
        std::thread([state = state_, line = std::move(init_buf)]() mutable {
            while (std::getline(std::cin, line)) {
                while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
                const std::string_view sv(line);
                if (sv == "STOP") {
                    state->stop.store(true);
                    continue;
                }
                if (sv.size() > 5 && sv.substr(0, 5) == "STOP ") {
                    int k = -1;
                    if (harness_detail::parse_int_strict(sv.substr(5), k) && k >= 0 && k < 64) {
                        state->stop_slots.fetch_or(1ULL << k);
                        continue;
                    }
                }
                if (sv == "STATS" && state->stats_enabled) {
                    emit_tps_stats(state->tps);
                    continue;
                }
                const bool quit = (sv == "QUIT");
                {
                    std::unique_lock<std::mutex> lk(state->mutex);
                    state->space.wait(lk, [&] { return state->count < State::kCap; });
                    state->ring[state->tail].swap(line);
                    line.clear();
                    state->tail = (state->tail + 1) % State::kCap;
                    ++state->count;
                }
                state->ready.notify_one();
                if (quit) break;
            }
            {
                std::lock_guard<std::mutex> lk(state->mutex);
                state->eof = true;
            }
            state->ready.notify_all();
        }).detach();
    }
    bool try_next(std::string& out) {   // a line if one is waiting (never blocks); swaps pre-reserved buffers
        {
            std::lock_guard<std::mutex> lk(state_->mutex);
            if (state_->count == 0) return false;
            out.swap(state_->ring[state_->head]);
            state_->ring[state_->head].clear();
            state_->head = (state_->head + 1) % State::kCap;
            --state_->count;
        }
        state_->space.notify_one();
        return true;
    }
    bool at_eof() {   // stdin is closed and every line was taken
        std::lock_guard<std::mutex> lk(state_->mutex);
        return state_->eof && state_->count == 0;
    }
    bool next(std::string& out) {   // false at EOF with nothing left; swaps pre-reserved buffers
        {
            std::unique_lock<std::mutex> lk(state_->mutex);
            state_->ready.wait(lk, [this] { return state_->count > 0 || state_->eof; });
            if (state_->count == 0) return false;
            out.swap(state_->ring[state_->head]);
            state_->ring[state_->head].clear();
            state_->head = (state_->head + 1) % State::kCap;
            --state_->count;
        }
        state_->space.notify_one();
        return true;
    }
};

struct GenReq {
    int max_new = 0;
    float temperature = 0.0f, top_p = 1.0f, min_p = 0.0f;
    int top_k = 64;
    uint64_t seed = 0;
    float pen_repeat = 1.0f, pen_freq = 0.0f, pen_present = 0.0f;
    int pen_last_n = 64, pen_from = -1;
    float post_temp = -1.0f;
    int think_start_id = -1;
    int think_end_id = -1;
    int in_think = 0;
    bool has_image = false;
    std::vector<std::string> images;   // image=<path> keys (percent-decoded), in prompt order
    std::vector<int> ids;
    bool has_penalty() const { return pen_repeat != 1.0f || pen_freq != 0.0f || pen_present != 0.0f; }
    void reset() noexcept {
        max_new = 0;
        temperature = 0.0f;
        top_p = 1.0f;
        min_p = 0.0f;
        top_k = 64;
        seed = 0;
        pen_repeat = 1.0f;
        pen_freq = 0.0f;
        pen_present = 0.0f;
        pen_last_n = 64;
        pen_from = -1;
        post_temp = -1.0f;
        think_start_id = -1;
        think_end_id = -1;
        in_think = 0;
        has_image = false;
        images.clear();
        ids.clear();
    }
};

// a picture path as the protocol writes it: %20 is a space, %25 a percent sign (any %XX is decoded)
inline std::string pct_decode(std::string_view s) {
    return harness_detail::pct_decode_path(s);
}

// Zero-copy "GEN <max_new> [k=v ...] <ids>" parser (preserves r.ids pre-reserved capacity).
inline bool parse_gen_sv(std::string_view line, bool implicit_gen_max1, bool skip_op, GenReq& r, std::string& err) {
    using namespace harness_detail;
    r.reset();
    FixedVec<std::string_view, 64> w;
    std::string_view rest = line;
    std::string_view tok;
    while (next_ws_tok(rest, tok)) {
        if (!w.try_push_back(tok)) {
            err = "too many tokens in GEN line";
            return false;
        }
    }
    size_t idx = 0;
    if (!skip_op) {
        if (w.size() < 3 || w[0] != "GEN") {
            err = "expected: GEN <max_new> [key=value ...] <ids>";
            return false;
        }
        idx = 1;
    }
    if (implicit_gen_max1) {
        if (idx >= w.size()) {
            err = "expected: BCO <slot> <ids>";
            return false;
        }
        r.max_new = 1;
    } else {
        if (w.size() < idx + 2) {
            err = "expected: GEN <max_new> [key=value ...] <ids>";
            return false;
        }
        int mn = -1;
        if (!parse_int_strict(w[idx], mn) || mn < 0) {
            err = "bad max_new";
            return false;
        }
        r.max_new = mn;
        ++idx;
    }
    for (size_t k = idx; k + 1 < w.size(); ++k) {
        const size_t eq = w[k].find('=');
        if (eq == std::string_view::npos) {
            err = std::string("bad key ") + std::string(w[k]);
            return false;
        }
        const std::string_view key = w[k].substr(0, eq), val = w[k].substr(eq + 1);
        if (key == "image") { r.has_image = true; r.images.push_back(pct_decode(val)); }
        else if (key == "temperature") r.temperature = static_cast<float>(parse_double_sv(val));
        else if (key == "top_p") r.top_p = static_cast<float>(parse_double_sv(val));
        else if (key == "top_k") { const int tk = static_cast<int>(parse_double_sv(val)); r.top_k = (tk <= 0 || tk > 64) ? 64 : tk; }
        else if (key == "min_p") r.min_p = static_cast<float>(parse_double_sv(val));
        else if (key == "seed") r.seed = parse_u64_loose(val);
        else if (key == "penalty_repeat") r.pen_repeat = static_cast<float>(parse_double_sv(val));
        else if (key == "penalty_freq") r.pen_freq = static_cast<float>(parse_double_sv(val));
        else if (key == "penalty_present") r.pen_present = static_cast<float>(parse_double_sv(val));
        else if (key == "penalty_last_n") r.pen_last_n = static_cast<int>(parse_double_sv(val));
        else if (key == "pen_from") r.pen_from = static_cast<int>(parse_double_sv(val));
        else if (key == "post_temp") { if (!parse_float_strict(val, r.post_temp)) { err = "bad post_temp"; return false; } }
        else if (key == "think_start_id") { if (!parse_int_strict(val, r.think_start_id) || r.think_start_id < -1) { err = "bad think_start_id"; return false; } }
        else if (key == "think_end_id") { if (!parse_int_strict(val, r.think_end_id) || r.think_end_id < -1) { err = "bad think_end_id"; return false; } }
        else if (key == "in_think") { int v = 0; if (!parse_int_strict(val, v) || (v != 0 && v != 1)) { err = "bad in_think"; return false; } r.in_think = v; }
        else if (key == "thinking" || key == "pcie_frac" || key == "spec_min_p" || key == "prefill_pipe") continue;   // not ours (the template is Python-side) / tuning keys of other engines
        else {
            err = std::string("unsupported key ") + std::string(key);
            return false;
        }
    }
    const std::string_view ids = w.back();
    const char* p = ids.data();
    const char* e = p + ids.size();
    while (p < e) {
        int v = 0;
        auto res = std::from_chars(p, e, v, 10);
        if (res.ec != std::errc{} || res.ptr == p) {
            err = "bad token id list";
            return false;
        }
        r.ids.push_back(v);
        p = res.ptr;
        if (p < e && *p == ',') ++p;
    }
    return true;
}

inline bool parse_gen(std::string_view line, GenReq& r, std::string& err) {
    return parse_gen_sv(line, false, false, r, err);
}

inline bool finite_row(const float* lg, int V) {
    for (int i = 0; i < V; i += 97)
        if (!std::isfinite(lg[i])) return false;
    return true;
}

// llama-style penalties over the window of the sequence so far (repeat: divide a positive / multiply a negative logit; then minus freq * count and minus present once)
inline void apply_penalties(float* lg, int V, const GenReq& q, const std::vector<int>& seq, std::vector<int>& cnt_scratch) {
    if (!q.has_penalty() || q.pen_last_n == 0) return;
    const int n = static_cast<int>(seq.size());
    int lo = q.pen_last_n < 0 ? 0 : std::max(0, n - q.pen_last_n);
    if (q.pen_from >= 0) lo = std::max(lo, std::min(q.pen_from, n));
    cnt_scratch.clear();
    for (int i = lo; i < n; ++i) if (seq[i] >= 0 && seq[i] < V) cnt_scratch.push_back(seq[i]);
    std::sort(cnt_scratch.begin(), cnt_scratch.end());
    for (size_t a = 0; a < cnt_scratch.size();) {
        size_t b = a;
        while (b < cnt_scratch.size() && cnt_scratch[b] == cnt_scratch[a]) ++b;
        float& x = lg[cnt_scratch[a]];
        if (q.pen_repeat != 1.0f) x = x > 0 ? x / q.pen_repeat : x * q.pen_repeat;
        x -= q.pen_freq * static_cast<float>(b - a) + q.pen_present;
        a = b;
    }
}

// greedy: the first index of the maximum.  Sampling: the top-k (<= 64, sorted by logit, ties by index), softmax(/T), the min_p and top-p cuts (the token that crosses is kept), renormalise, draw.
inline int pick(const float* lg, int V, const GenReq& q, std::mt19937_64& rng) {
    if (q.temperature <= 0.0f) {
        int best = 0;
        for (int i = 1; i < V; ++i) if (lg[i] > lg[best]) best = i;
        return best;
    }
    const int K = std::min(std::max(1, q.top_k), 64);
    int idx[64];
    float val[64];
    int n = 0;
    for (int i = 0; i < V; ++i) {   // insertion into a sorted list of the K best (descending value, ascending index on ties)
        const float x = lg[i];
        if (n == K && !(x > val[n - 1])) continue;
        int p = n < K ? n++ : n - 1;
        while (p > 0 && val[p - 1] < x) { val[p] = val[p - 1]; idx[p] = idx[p - 1]; --p; }
        val[p] = x;
        idx[p] = i;
    }
    double pr[64], z = 0;
    for (int i = 0; i < n; ++i) { pr[i] = std::exp((static_cast<double>(val[i]) - val[0]) / q.temperature); z += pr[i]; }
    int cut = n;
    if (q.min_p > 0.0f) {   // relative to the best candidate (pr[0] == 1)
        int c2 = 1;
        while (c2 < n && pr[c2] >= q.min_p) ++c2;
        cut = std::min(cut, c2);
    }
    double acc = 0;
    if (q.top_p < 1.0f) for (int i = 0; i < cut; ++i) { acc += pr[i] / z; if (acc >= q.top_p) { cut = i + 1; break; } }
    double zc = 0;
    for (int i = 0; i < cut; ++i) zc += pr[i];
    double r = std::uniform_real_distribution<double>(0, zc)(rng);
    for (int i = 0; i < cut; ++i) { r -= pr[i]; if (r <= 0) return idx[i]; }
    return idx[cut - 1];
}

// Pictures of a GEN request: one image=<path> key per <|image_pad|> placeholder (inside <|vision_start|> ... <|vision_end|>); the engine encodes them, expands the run and builds the M-RoPE table.
// Returns 1: a picture request (q.ids expanded, mp built, the IMG lines sent); 0: text; -1: an ERR line was sent and the request is over.
inline int pictures_prepare(const Q4Engine& E, const ServeCfg& cfg, GenReq& q, MmPrompt& mp) {
    const int img_tok = cfg.vision ? cfg.vision->cfg().image_token : 248056;
    if (!q.has_image && std::find(q.ids.begin(), q.ids.end(), img_tok) == q.ids.end()) return 0;
    if (!q.has_image) { proto("ERR image: 0 files for the image placeholders"); return -1; }
    if (!cfg.vision || !E.mm_enabled()) { proto("ERR image: this engine runs without its picture reader (start it with --vision Qwen4-35B-A3B-Vision.strata; pictures are off)"); return -1; }
    std::string ierr;
    if (!cfg.vision->build(q.ids, q.images, cfg.max_ctx, cfg.n_embd, mp, ierr)) { proto("ERR image: %s", ierr.c_str()); return -1; }
    for (size_t i = 0; i < mp.tokens.size(); ++i) proto("IMG %zu %d", i + 1, mp.tokens[i]);
    std::fprintf(stderr, "[vision] %zu picture(s), %zu picture rows, encoded in %.2f s (%s%s)\n", mp.tokens.size(), mp.emb.size() / static_cast<size_t>(mp.D), mp.encode_ms / 1000.0,
                 cfg.vision->backend().c_str(), mp.any_cpu ? ", CPU for at least one" : "");
    q.ids = mp.ids;
    return 1;
}

// The device M-RoPE table for this request: a picture request's own; a text request puts the identity back when the last one left a picture's (the resident cells were rotated by that picture's
// positions: the caller then starts from an empty context).  `dirty` follows the table.  Returns true when the table was changed back (the caller drops its resident conversation).
inline bool mm_table_for(Q4Engine& E, bool mm_req, const MmPrompt& mp, bool& dirty, std::string& err, bool& failed) {
    failed = false;
    if (mm_req) {
        if (!E.set_mm_positions(mp.table.data(), static_cast<int>(mp.table.size() / 3), err)) { failed = true; return false; }
        dirty = true;
        return false;
    }
    if (dirty) {
        if (!E.set_mm_positions(nullptr, 0, err)) { failed = true; return false; }
        dirty = false;
        return true;
    }
    return false;
}

// the picture rows of the prefill chunk done .. done+n go to the engine's next forward() (rows of text tokens stay null)
inline void chunk_rows(Q4Engine& E, const MmPrompt& mp, int done, int n, std::vector<const float*>& crow) {
    crow.assign(static_cast<size_t>(n), nullptr);
    bool any = false;
    for (int i = 0; i < n; ++i) { crow[static_cast<size_t>(i)] = mp.row[static_cast<size_t>(done + i)]; any = any || crow[static_cast<size_t>(i)] != nullptr; }
    E.set_embd_rows(any ? crow.data() : nullptr);
}

inline bool is_oom_kv_err(const std::string& e) {
    return e.find("OOM_KV_PAGES") != std::string::npos;
}

inline void emit_cmd_err(const char* cmd, const std::string& e) {
    if (is_oom_kv_err(e)) proto("ERR %s", e.c_str());
    else proto("ERR %s: %s", cmd, e.c_str());
}

inline void query_vision_status(const ServeCfg& cfg, bool& loaded, uint64_t& bytes) {
    loaded = false;
    bytes = 0;
    if (cfg.vision_status_fn) {
        cfg.vision_status_fn(loaded, bytes);
        return;
    }
    if (cfg.vision) {
        bytes = cfg.vision->gpu_stats().weight_bytes;
        loaded = bytes > 0;
    }
}

inline void emit_vision_status(const ServeCfg& cfg) {
    bool loaded = false;
    uint64_t bytes = 0;
    query_vision_status(cfg, loaded, bytes);
    proto("VISION loaded=%d bytes=%llu", loaded ? 1 : 0, static_cast<unsigned long long>(bytes));
}

inline void emit_mem_stats(const Q4Engine& E, const ServeCfg& cfg) {
    if (cfg.mem_stats_fn) {
        proto("%s", cfg.mem_stats_fn().c_str());
        return;
    }
    bool v_loaded = false;
    uint64_t v_bytes = 0;
    query_vision_status(cfg, v_loaded, v_bytes);
    char buf[512];
    E.format_mem_stats(buf, sizeof(buf), v_bytes);
    proto("%s", buf);
}

inline bool is_stop_tok(int t, const std::vector<int>& eos, const std::vector<int>& extra_stops) {
    if (std::find(eos.begin(), eos.end(), t) != eos.end()) return true;
    return !extra_stops.empty() && std::find(extra_stops.begin(), extra_stops.end(), t) != extra_stops.end();
}

}  // namespace serve_detail

// The serve loop; the engine is initialised (model loaded) and idle.  Returns the process exit code.
inline int q4_serve(Q4Engine& E, const ServeCfg& cfg) {
    using namespace serve_detail;
    struct UnsealOnExit {
        bool active;
        ~UnsealOnExit() { if (active && global_pool().active()) global_pool().unseal(); }
    } unseal_guard{cfg.seal_on_ready};
    const int V = cfg.vocab, max_ctx = cfg.max_ctx;
    const size_t line_cap = std::max<size_t>(131072u, static_cast<size_t>(max_ctx) * 8u + 4096u);
    std::string err, perr;
    std::unique_ptr<SpecDecoder> spec;
    if (cfg.mtp) {
        spec.reset(new SpecDecoder(E, *cfg.mtp));
        if (cfg.lookup.enabled()) {
            spec->set_lookup(cfg.lookup, static_cast<size_t>(max_ctx) + 4096);
            std::fprintf(stderr, "q4-lite: host drafts on (lookup min match %d, numeric digit0 %d)\n", cfg.lookup.min_match, cfg.lookup.digit0);
        }
        spec->set_dynamic(cfg.dynamic_mtp);
        std::fprintf(stderr, "q4-lite: dynamic MTP on (tree=%d, max_n=%d, expert_model=%s)\n",
                     cfg.dynamic_mtp.allow_branching ? 1 : 0, cfg.dynamic_mtp.max_n, cfg.dynamic_mtp.expert_model_mode.c_str());
    }

    // Pre-allocate all steady-state serve loop & IPC buffers BEFORE sealing global_pool() + printing READY.
    err.reserve(512);
    perr.reserve(256);
    std::string verr;
    verr.reserve(256);
    const bool telemetry_on = harness_telemetry_enabled();
    VocabSaveThrottle vocab_save;
    vocab_save.init();
    LineInput in;
    in.start(line_cap, true);
    HarnessTpsTracker& tps = in.tps();
    std::string line;
    line.reserve(line_cap);
    HarnessCmd cmd;
    cmd.ids.reserve(static_cast<size_t>(max_ctx) + 64);
    cmd.stop_ids.reserve(64);
    cmd.path.reserve(4096);
    GenReq q, pq;
    q.ids.reserve(static_cast<size_t>(max_ctx) + 64);
    pq.ids.reserve(static_cast<size_t>(max_ctx) + 64);
    std::vector<const float*> crow;
    crow.reserve(static_cast<size_t>(std::max(1, cfg.chunk)));
    std::random_device rd;
    bool mm_dirty = false;     // the device M-RoPE table holds a picture request's positions
    std::vector<int> tok;      // the tokens of the resident state (the last request's prompt and what it generated)
    tok.reserve(static_cast<size_t>(max_ctx) + 64);
    std::vector<int> snap_tok_buf(kMaxSuffixSnapTokens, 0);   // fixed pre-allocated scratch for .tok companion restore
    int tok_snap_pos = -1;     // pos associated with restored suffix tokens (prevents KV_LOAD from wiping GDN_LOAD tokens)
    int fed = 0;               // positions of tok whose KV / state is resident (== E.pos() when valid)
    bool has_lg = false;       // lg holds valid logits for the next token after fed
    bool has_pending_commit = false;  // deferred trailing end-of-DECODE token commit (folded into next PREFILL or auto-flushed)
    int pending_commit_tok = -1;
    bool spec_prefill_ready = false;   // E.streams_dev() holds prefill_last_ids at prefill_last_off for harness DECODE spec
    std::vector<int> prefill_last_ids;
    prefill_last_ids.reserve(static_cast<size_t>(std::max(1, cfg.chunk)));
    int prefill_last_off = 0;
    std::vector<float> lg;
    lg.reserve(static_cast<size_t>(V));
    std::vector<int> cnt;
    cnt.reserve(static_cast<size_t>(max_ctx) + 64);

    auto flush_pending_commit = [&](const char* op_name) -> int {
        // returns 0 ok, 1 recoverable cmd error (already emitted), 2 fatal
        if (!has_pending_commit) return 0;
        if (E.slot_pos(0) >= max_ctx) {
            has_pending_commit = false;
            pending_commit_tok = -1;
            has_lg = false;
            return 0;
        }
        if (!E.ensure_slot_kv(0, E.slot_pos(0), 1, err)) {
            emit_cmd_err(op_name, err);
            return 1;
        }
        if (!E.forward(&pending_commit_tok, 1, 1, &lg, err, nullptr)) {
            if (is_oom_kv_err(err)) { proto("ERR %s", err.c_str()); has_lg = false; return 1; }
            proto("ERR forward: %s", err.c_str());
            return 2;
        }
        const int ptok = pending_commit_tok;
        has_pending_commit = false;
        pending_commit_tok = -1;
        E.update_slot_prefix_hash(0, &ptok, 1);
        if (!E.save_slot_xlast(0, 0, err)) {
            proto("ERR xlast: %s", err.c_str());
            return 2;
        }
        fed = E.slot_pos(0);
        has_lg = true;
        return 0;
    };

    const Q4Engine::KvStats kvs0 = E.kv_stats();
    proto("INFO engine=qwen4-engine-serve-0 arch=qwen4exp_q4_lite backend=hip model=%s layers=%d vocab=%d chunk=%d session_reuse=1 tier=%s vram_ranks=%d host_ranks=%d spec=%s images=%d kv_pages=%u%s",
          cfg.model_base.c_str(), cfg.layers, V, cfg.chunk, cfg.tier.c_str(), cfg.vram_ranks, cfg.host_ranks,
          cfg.mtp ? "mtp" : "off",
          cfg.vision && E.mm_enabled() ? 1 : 0, kvs0.max_pages, cfg.extra_info.c_str());
    if (cfg.seal_on_ready && global_pool().active()) global_pool().seal();
    proto("READY %d stop", max_ctx);
    auto is_eos = [&](int t) { return std::find(cfg.eos.begin(), cfg.eos.end(), t) != cfg.eos.end(); };
    while (in.next(line)) {
        if (line == "QUIT") break;
        if (line.empty()) continue;

        // ---- Track 3 Harness IPC commands (non-GEN lines parsed via parse_harness_cmd)
        if (line.rfind("GEN ", 0) != 0) {
            perr.clear();
            if (!parse_harness_cmd(line, cmd, perr)) {
                proto("ERR %s", perr.c_str());
                continue;
            }
            if (cmd.kind == HarnessCmdKind::Quit) break;
            if (cmd.kind == HarnessCmdKind::MemStats) { emit_mem_stats(E, cfg); continue; }
            if (cmd.kind == HarnessCmdKind::VisionStatus) { emit_vision_status(cfg); continue; }
            if (cmd.kind == HarnessCmdKind::Stats) { emit_tps_stats(tps); continue; }
            if (cmd.kind == HarnessCmdKind::Stop) { continue; }
            if (cmd.kind == HarnessCmdKind::SlotFork) {
                proto("ERR SLOT_FORK: engine has only 1 slot (start with --parallel 2)");
                continue;
            }
            if (cmd.slot != 0) {
                proto("ERR slot %d out of range (slots=1)", cmd.slot);
                continue;
            }
            if (cmd.kind == HarnessCmdKind::SuffixSeed) {
                bool bad = false;
                for (int t : cmd.ids) bad = bad || t < 0 || t >= V;
                if (bad) { proto("ERR SUFFIX_SEED: token id out of range (vocab %d)", V); continue; }
                const size_t cap_n = static_cast<size_t>(max_ctx);
                const size_t take = std::min(cmd.ids.size(), cap_n);
                const size_t off = cmd.ids.size() - take;
                tok.assign(cmd.ids.begin() + static_cast<std::ptrdiff_t>(off), cmd.ids.end());
                tok_snap_pos = fed;
                if (!tok.empty()) {
                    if (spec) {
                        spec->reseed_suffix(tok.data(), static_cast<int>(tok.size()));
                    } else if (cfg.mtp && cfg.mtp->using_adaptive_vocab()) {
                        cfg.mtp->observe_vocab_tokens(tok.data(), static_cast<int>(tok.size()));
                    }
                    vocab_save.note_tokens(static_cast<int>(tok.size()));
                }
                proto("OK SUFFIX_SEED 0 %zu", take);
                continue;
            }
            if (cmd.kind == HarnessCmdKind::SlotReset) {
                E.reset_slot(0);
                tok.clear();
                tok_snap_pos = -1;
                fed = 0;
                lg.clear();
                has_lg = false;
                has_pending_commit = false;
                pending_commit_tok = -1;
                spec_prefill_ready = false;
                prefill_last_ids.clear();
                if (spec) spec->on_slot_reset();
                else if (cfg.mtp) cfg.mtp->on_slot_reset();
                proto("OK SLOT_RESET 0");
                continue;
            }
            if (cmd.kind == HarnessCmdKind::SlotTruncate) {
                int uncomm = 0;
                if (has_pending_commit) {
                    if (cmd.new_pos <= E.slot_pos(0)) {
                        has_pending_commit = false;
                        pending_commit_tok = -1;
                        uncomm = 1;
                    } else {
                        const int frc = flush_pending_commit("SLOT_TRUNCATE");
                        if (frc == 2) return 1;
                        if (frc == 1) continue;
                    }
                }
                const int old_fed = E.slot_pos(0);
                uint32_t freed = 0;
                if (!E.truncate_slot(0, cmd.new_pos, freed, err)) { emit_cmd_err("SLOT_TRUNCATE", err); continue; }
                fed = cmd.new_pos;
                truncate_suffix_tokens(tok, old_fed, cmd.new_pos, uncomm);
                tok_snap_pos = -1;
                has_lg = false;
                spec_prefill_ready = false;
                prefill_last_ids.clear();
                if (spec) spec->reset();
                proto("OK SLOT_TRUNCATE 0 %d %u", cmd.new_pos, freed);
                continue;
            }
            if (cmd.kind == HarnessCmdKind::GdnSave) {
                const int frc = flush_pending_commit("GDN_SAVE");
                if (frc == 2) return 1;
                if (frc == 1) continue;
                uint64_t bytes = 0;
                double ms = 0.0;
                if (!E.gdn_save(0, cmd.path, bytes, ms, err)) { emit_cmd_err("GDN_SAVE", err); continue; }
                if (!tok.empty()) {
                    verr.clear();
                    (void)write_suffix_tokens(cmd.path, tok.data(), tok.size(), E.slot_pos(0), verr);
                }
                proto("OK GDN_SAVE 0 %llu %.2f", static_cast<unsigned long long>(bytes), ms);
                continue;
            }
            if (cmd.kind == HarnessCmdKind::GdnLoad) {
                has_pending_commit = false;
                pending_commit_tok = -1;
                int pos = 0;
                uint64_t bytes = 0;
                double ms = 0.0;
                if (!E.gdn_load(0, cmd.path, pos, bytes, ms, err)) { emit_cmd_err("GDN_LOAD", err); continue; }
                fed = pos;
                size_t loaded_toks = 0;
                verr.clear();
                (void)read_suffix_tokens(cmd.path, pos, snap_tok_buf.data(), snap_tok_buf.size(), loaded_toks, verr);
                if (loaded_toks > 0) {
                    const size_t keep = std::min(loaded_toks, static_cast<size_t>(max_ctx));
                    tok.assign(snap_tok_buf.data() + (loaded_toks - keep), snap_tok_buf.data() + loaded_toks);
                    tok_snap_pos = pos;
                } else if (tok_snap_pos != pos) {
                    tok.clear();
                    tok_snap_pos = -1;
                }
                has_lg = false;
                spec_prefill_ready = false;
                prefill_last_ids.clear();
                if (spec) {
                    spec->reset();
                    if (!tok.empty()) spec->reseed_suffix(tok.data(), static_cast<int>(tok.size()));
                }
                proto("OK GDN_LOAD 0 %d %.2f", pos, ms);
                continue;
            }
            if (cmd.kind == HarnessCmdKind::KvSave) {
                const int frc = flush_pending_commit("KV_SAVE");
                if (frc == 2) return 1;
                if (frc == 1) continue;
                uint32_t written = 0, total = 0;
                uint64_t bytes = 0;
                double ms = 0.0;
                if (!E.kv_save(0, cmd.path, cmd.from_page, written, total, bytes, ms, err)) { emit_cmd_err("KV_SAVE", err); continue; }
                proto("OK KV_SAVE 0 %u %u %llu %.2f", written, total, static_cast<unsigned long long>(bytes), ms);
                continue;
            }
            if (cmd.kind == HarnessCmdKind::KvLoad) {
                has_pending_commit = false;
                pending_commit_tok = -1;
                uint32_t loaded = 0;
                int pos = 0;
                uint64_t bytes = 0;
                double ms = 0.0;
                if (!E.kv_load(0, cmd.path, cmd.pages, loaded, pos, bytes, ms, err)) { emit_cmd_err("KV_LOAD", err); continue; }
                fed = pos;
                if (tok_snap_pos != pos) {
                    tok.clear();
                    tok_snap_pos = -1;
                }
                has_lg = false;
                spec_prefill_ready = false;
                prefill_last_ids.clear();
                if (spec) spec->reset();
                proto("OK KV_LOAD 0 %u %d %.2f", loaded, pos, ms);
                continue;
            }
            if (cmd.kind == HarnessCmdKind::Prefill) {
                in.stop.store(false);
                in.clear_slot_stop(0);
                pq.reset();
                const int user_N = static_cast<int>(cmd.ids.size());
                if (user_N == 0) { proto("ERR PREFILL: empty prompt"); continue; }
                bool bad_id = false;
                for (int t : cmd.ids) bad_id = bad_id || t < 0 || t >= V;
                if (bad_id) { proto("ERR PREFILL: token id out of range (vocab %d)", V); continue; }
                const bool has_img = !cmd.images.empty();
                int prepended = 0;
                if (has_pending_commit) {
                    if (has_img) {
                        const int frc = flush_pending_commit("PREFILL");
                        if (frc == 2) return 1;
                        if (frc == 1) continue;
                    } else {
                        pq.ids.push_back(pending_commit_tok);
                        prepended = 1;
                    }
                }
                pq.ids.insert(pq.ids.end(), cmd.ids.begin(), cmd.ids.end());
                if (has_img) {
                    pq.images = cmd.images;
                    pq.has_image = true;
                }
                const double t_pic0 = now_s();
                MmPrompt mp;
                const int pr = pictures_prepare(E, cfg, pq, mp);
                if (pr < 0) continue;
                const bool mm_req = pr > 0;
                const int N = static_cast<int>(pq.ids.size());
                if (N == 0) { proto("ERR PREFILL: empty prompt"); continue; }
                { bool mf = false; if (mm_table_for(E, mm_req, mp, mm_dirty, err, mf)) { E.reset_slot(0); tok.clear(); tok_snap_pos = -1; fed = 0; has_lg = false; has_pending_commit = false; if (prepended) { pq.ids.erase(pq.ids.begin()); prepended = 0; } } if (mf) { proto("ERR image: %s", err.c_str()); return 1; } }
                const int eff_N = static_cast<int>(pq.ids.size());
                const int cur_pos = E.slot_pos(0);
                if (cur_pos + eff_N > max_ctx) { proto("ERR PREFILL: prompt exceeds context (%d + %d > %d)", cur_pos, eff_N, max_ctx); continue; }
                if (!E.ensure_slot_kv(0, cur_pos, eff_N, err)) { emit_cmd_err("PREFILL", err); continue; }
                tok_snap_pos = -1;
                spec_prefill_ready = false;
                prefill_last_ids.clear();
                if (spec) spec->resume_at(cur_pos);
                const double t0 = mm_req ? t_pic0 : now_s();
                tps.begin_prefill(0);
                crow.clear();
                int done = 0;
                bool cancelled = false;
                lg.clear();
                has_lg = false;
                while (done < eff_N) {
                    const int n = std::min(cfg.chunk, eff_N - done);
                    const bool last = done + n >= eff_N;
                    const double tc0 = now_s();
                    if (!last) E.hint_next(pq.ids.data() + done + n, std::min(cfg.chunk, eff_N - done - n));
                    if (mm_req) chunk_rows(E, mp, done, n, crow);
                    if (!E.forward(pq.ids.data() + done, n, last ? 1 : 0, last ? &lg : nullptr, err, nullptr)) {
                        tps.end_prefill(static_cast<uint64_t>(done), (now_s() - t0) * 1000.0);
                        if (done > 0) E.invalidate_slot_xlast(0);
                        if (is_oom_kv_err(err)) { proto("ERR %s", err.c_str()); cancelled = true; break; }
                        proto("ERR forward: %s", err.c_str());
                        return 1;
                    }
                    if (done == 0 && prepended > 0) {
                        has_pending_commit = false;
                        pending_commit_tok = -1;
                    }
                    E.update_slot_prefix_hash(0, pq.ids.data() + done, n);
                    // Avoid duplicating the prepended deferred commit token (when already at tok.back()).
                    const int tok_skip = (done == 0 && prepended > 0 && !tok.empty() && tok.back() == pq.ids[0]) ? prepended : 0;
                    if (n > tok_skip) {
                        tok.insert(tok.end(), pq.ids.begin() + done + tok_skip, pq.ids.begin() + done + n);
                    }
                    if (spec && !mm_req) {
                        if (last) {
                            prefill_last_ids.assign(pq.ids.begin() + done, pq.ids.begin() + done + n);
                            prefill_last_off = cur_pos + done;
                            spec_prefill_ready = true;
                        } else if (!spec->chunk(pq.ids.data() + done, n, cur_pos + done, pq.ids[done + n], err)) {
                            tps.end_prefill(static_cast<uint64_t>(done + n), (now_s() - t0) * 1000.0);
                            proto("ERR mtp: %s", err.c_str());
                            return 1;
                        }
                    }
                    if (last) {
                        if (!E.save_slot_xlast(0, 0, err)) { proto("ERR xlast: %s", err.c_str()); return 1; }
                        has_lg = true;
                    }
                    done += n;
                    fed = E.slot_pos(0);
                    const double now = now_s();
                    const double ms = (now - t0) * 1000.0;
                    const double chunk_ms = (now - tc0) * 1000.0;
                    tps.note_prefill_chunk(0, static_cast<uint64_t>(done), ms, static_cast<uint64_t>(n), chunk_ms);
                    const int done_u = std::max(0, done - prepended);
                    proto("PP %d %d %.0f %.1f", done_u, user_N, ms, done / std::max(1e-9, ms / 1000.0));
                    if (telemetry_on) emit_tps_live(tps, 0);
                    if (!last && in.slot_stopped(0)) { cancelled = true; break; }
                }
                const double total_ms = (now_s() - t0) * 1000.0;
                tps.end_prefill(static_cast<uint64_t>(done), total_ms);
                vocab_save.note_tokens(done);
                if (cancelled) {
                    if (done > 0) E.invalidate_slot_xlast(0);
                    spec_prefill_ready = false;
                    prefill_last_ids.clear();
                    proto("DONE 0 0 %.1f cancel", total_ms);
                } else {
                    proto("PREFILLED 0 %d %.1f %.1f", E.slot_pos(0), total_ms, eff_N / std::max(1e-9, total_ms / 1000.0));
                }
                continue;
            }
            if (cmd.kind == HarnessCmdKind::Decode) {
                in.stop.store(false);
                in.clear_slot_stop(0);
                if (has_pending_commit) {
                    const int frc = flush_pending_commit("DECODE");
                    if (frc == 2) return 1;
                    if (frc == 1) continue;
                }
                if (!has_lg) {
                    if (!E.slot_has_xlast(0)) { proto("ERR DECODE: slot 0 has no prefilled state"); continue; }
                    if (!E.eval_slot_head(0, &lg, nullptr, err)) { emit_cmd_err("DECODE", err); continue; }
                    has_lg = true;
                }
                GenReq dq;
                dq.max_new = cmd.max_new;
                PhaseTempFsm fsm{cmd.temperature, cmd.post_temp, cmd.think_start_id, cmd.think_end_id, cmd.in_think != 0};
                dq.temperature = fsm.active_temp();
                dq.top_p = cmd.top_p;
                dq.min_p = cmd.min_p;
                dq.top_k = cmd.top_k;
                dq.seed = cmd.seed;
                std::mt19937_64 rng(dq.seed ? dq.seed : static_cast<uint64_t>(rd()));
                const int room = std::max(0, max_ctx - E.slot_pos(0));
                const int limit = std::min(dq.max_new, room);
                auto want_dev_now = [&]() { return E.halo_mode() != 0 && fsm.active_temp() <= 0.0f && !dq.has_penalty(); };
                const bool stops_ok = !spec || set_spec_stop_tokens(spec.get(), cfg.eos, cmd.stop_ids);
                const bool use_spec = spec && !mm_dirty && (cmd.spec != 0) && (limit >= 3) && stops_ok;
                bool can_spec_start = use_spec && spec_prefill_ready && !prefill_last_ids.empty();
                spec_prefill_ready = false;
                bool spec_ran = false;
                SpecStats sstats;
                bool has_spec_seed = false;
                int spec_seed_tok = -1, spec_seed_pos = 0;
                bool have_dev_tok = false;
                int dev_tok = -1;
                bool need_save_xlast = false;
                int made = 0;
                const char* finish = "length";
                double spec_start_s = 0.0;
                const double t1 = now_s();
                double last_live_s = t1;
                tps.begin_decode(0, t1);
                while (made < limit) {
                    int next = -1;
                    if (have_dev_tok) {
                        if (dev_tok < 0 || dev_tok >= V || !E.last_argmax_finite()) { finish = "nonfinite"; break; }
                        next = dev_tok;
                        have_dev_tok = false;
                    } else {
                        if (lg.size() < static_cast<size_t>(V) || !finite_row(lg.data(), V)) { finish = "nonfinite"; break; }
                        next = pick(lg.data(), V, dq, rng);
                    }
                    tok.push_back(next);
                    ++made;
                    proto("T 0 %d", next);
                    {
                        const double now = now_s();
                        const double el_ms = std::max(0.0, (now - t1 - spec_start_s) * 1000.0);
                        tps.note_decode_progress(0, static_cast<uint64_t>(made), el_ms, now);
                        if (telemetry_on && (now - last_live_s) >= 0.25) {
                            emit_tps_live(tps, 0);
                            last_live_s = now;
                        }
                    }
                    fsm.observe(next);
                    dq.temperature = fsm.active_temp();
                    const bool stopped = is_stop_tok(next, cfg.eos, cmd.stop_ids);
                    const bool cancelled = in.slot_stopped(0);
                    const bool done_after = stopped || cancelled || made >= limit;
                    if (stopped) finish = "stop";
                    else if (cancelled) finish = "cancel";
                    if (!done_after && use_spec && !spec_ran && (can_spec_start || (has_spec_seed && (limit - made) >= 2))) {
                        spec_ran = true;
                        need_save_xlast = false;
                        const int* seed_ptr = can_spec_start ? prefill_last_ids.data() : &spec_seed_tok;
                        const int seed_n = can_spec_start ? static_cast<int>(prefill_last_ids.size()) : 1;
                        const int seed_off = can_spec_start ? prefill_last_off : spec_seed_pos;
                        can_spec_start = false;
                        has_spec_seed = false;
                        SpecSampling sp;
                        sp.temperature = fsm.think_temp; sp.top_p = dq.top_p; sp.min_p = dq.min_p; sp.top_k = dq.top_k; sp.seed = dq.seed;
                        sp.post_temp = fsm.post_temp; sp.think_start_id = fsm.think_start_id; sp.think_end_id = fsm.think_end_id; sp.in_think = fsm.in_think ? 1 : 0;
                        SpecDecoder::DecodeEnd end = SpecDecoder::DecodeEnd::Done;
                        const size_t fed_tok_idx = tok.size() - 1;
                        const int pos_base = E.pos();
                        const int made_before = made;
                        // Exclude spec->start() setup (vocab refresh + prompt-tail MTP catch-up) from decode_ms,
                        // matching CLI spec_generate_dynamic semantics.
                        (void)set_spec_stop_tokens(spec.get(), cfg.eos, cmd.stop_ids);
                        const double ts0 = now_s();
                        const bool start_ok = spec->start(seed_ptr, seed_n, seed_off, next, err);
                        const double ts1 = now_s();
                        spec_start_s += (ts1 - ts0);
                        tps.begin_decode(0, ts1, static_cast<uint64_t>(made));
                        if (!start_ok ||
                            !spec->decode(tok, made, limit, sp, rng,
                                          [&](int t) {
                                              fsm.observe(t);
                                              dq.temperature = fsm.active_temp();
                                              proto("T 0 %d", t);
                                              const double now = now_s();
                                              const double el_ms = std::max(0.0, (now - t1 - spec_start_s) * 1000.0);
                                              tps.note_decode_progress(0, static_cast<uint64_t>(made), el_ms, now);
                                              if (telemetry_on && (now - last_live_s) >= 0.25) {
                                                  emit_tps_live(tps, 0);
                                                  last_live_s = now;
                                              }
                                              if (is_stop_tok(t, cfg.eos, cmd.stop_ids)) { finish = "stop"; return false; }
                                              return true;
                                          },
                                          [&]() { if (in.slot_stopped(0)) { finish = "cancel"; return true; } return false; },
                                          &sstats, end, err)) {
                            const int committed_err = E.pos() - pos_base;
                            if (committed_err > 0 && fed_tok_idx + static_cast<size_t>(committed_err) <= tok.size()) {
                                E.update_slot_prefix_hash(0, tok.data() + fed_tok_idx, committed_err);
                            }
                            fed = E.slot_pos(0);
                            if (is_oom_kv_err(err)) { proto("ERR %s", err.c_str()); finish = "oom"; has_lg = false; break; }
                            tps.end_decode(static_cast<uint64_t>(made), std::max(0.0, (now_s() - t1 - spec_start_s) * 1000.0));
                            proto("ERR mtp: %s", err.c_str());
                            return 1;
                        }
                        const int committed = E.pos() - pos_base;
                        if (committed > 0 && fed_tok_idx + static_cast<size_t>(committed) <= tok.size()) {
                            E.update_slot_prefix_hash(0, tok.data() + fed_tok_idx, committed);
                        }
                        fed = E.slot_pos(0);
                        if (end == SpecDecoder::DecodeEnd::NeedPlain) {
                            if (E.slot_pos(0) < max_ctx) {
                                if (!E.ensure_slot_kv(0, E.slot_pos(0), 1, err)) {
                                    emit_cmd_err("DECODE", err);
                                    finish = "oom";
                                    has_lg = false;
                                    break;
                                }
                                dev_tok = -1;
                                const bool want_dev = want_dev_now() && (made < limit);
                                const int cs_k = (!want_dev && !dq.has_penalty() && dq.top_k >= 1 && dq.top_k <= 64) ? dq.top_k : 0;
                                E.set_lm_head_cs_topk(cs_k);
                                const bool fwd_ok = E.forward(&tok.back(), 1, 1, want_dev ? nullptr : &lg, err, want_dev ? &dev_tok : nullptr);
                                E.set_lm_head_cs_topk(0);
                                if (!fwd_ok) {
                                    if (is_oom_kv_err(err)) { proto("ERR %s", err.c_str()); finish = "oom"; has_lg = false; break; }
                                    proto("ERR forward: %s", err.c_str());
                                    return 1;
                                }
                                E.update_slot_prefix_hash(0, &tok.back(), 1);
                                fed = E.slot_pos(0);
                                need_save_xlast = true;
                                have_dev_tok = want_dev;
                                has_lg = !want_dev;
                                continue;
                            }
                            has_lg = false;
                            break;
                        }
                        // Defer the trailing 1-token E.forward commit (~45 ms) out of DECODE & decode_ms:
                        // folds into the next PREFILL (~0.5 ms), auto-flushes before GDN_SAVE/KV_SAVE/DECODE,
                        // or is discarded for free on SLOT_RESET.
                        if ((made - made_before) == committed && E.slot_pos(0) < max_ctx) {
                            has_pending_commit = true;
                            pending_commit_tok = tok.back();
                        } else if (committed > 0) {
                            if (!E.save_slot_xlast_from_spec(0, err)) { proto("ERR xlast: %s", err.c_str()); return 1; }
                        }
                        has_lg = false;
                        break;
                    }
                    if (done_after) {
                        if (E.slot_pos(0) < max_ctx) {
                            has_pending_commit = true;
                            pending_commit_tok = next;
                        }
                        has_lg = false;
                        break;
                    }
                    if (E.slot_pos(0) < max_ctx) {
                        if (!E.ensure_slot_kv(0, E.slot_pos(0), 1, err)) {
                            emit_cmd_err("DECODE", err);
                            finish = "oom";
                            has_lg = false;
                            break;
                        }
                        const int pos_before = E.slot_pos(0);
                        dev_tok = -1;
                        const bool want_dev = want_dev_now();
                        const int cs_k = (!want_dev && !dq.has_penalty() && dq.top_k >= 1 && dq.top_k <= 64) ? dq.top_k : 0;
                        E.set_lm_head_cs_topk(cs_k);
                        const bool fwd_ok = E.forward(&next, 1, 1, want_dev ? nullptr : &lg, err, want_dev ? &dev_tok : nullptr);
                        E.set_lm_head_cs_topk(0);
                        if (!fwd_ok) {
                            if (is_oom_kv_err(err)) { proto("ERR %s", err.c_str()); finish = "oom"; has_lg = false; break; }
                            proto("ERR forward: %s", err.c_str());
                            return 1;
                        }
                        E.update_slot_prefix_hash(0, &next, 1);
                        fed = E.slot_pos(0);
                        need_save_xlast = true;
                        have_dev_tok = want_dev;
                        has_lg = !want_dev;
                        if (use_spec && !spec_ran && !can_spec_start) {
                            spec_seed_tok = next;
                            spec_seed_pos = pos_before;
                            has_spec_seed = true;
                        }
                    } else {
                        has_lg = false;
                    }
                }
                const double decode_ms = std::max(0.0, (now_s() - t1 - spec_start_s) * 1000.0);
                if (need_save_xlast && std::strcmp(finish, "nonfinite") != 0 && std::strcmp(finish, "oom") != 0) {
                    if (!E.save_slot_xlast(0, 0, err)) { proto("ERR xlast: %s", err.c_str()); return 1; }
                }
                if (std::strcmp(finish, "nonfinite") == 0) {
                    tok.clear();
                    tok_snap_pos = -1;
                    fed = 0;
                    has_lg = false;
                    has_pending_commit = false;
                    pending_commit_tok = -1;
                    E.reset_slot(0);
                    if (spec) spec->reset();
                }
                tps.end_decode(static_cast<uint64_t>(made), decode_ms);
                if (telemetry_on && spec_ran && sstats.rounds > 0) {
                    emit_spec_stats(0, sstats);
                }
                proto("DONE 0 %d %.1f %s", made, decode_ms, finish);
                // Strictly between turns (after DONE is flushed): throttled atomic Q4AVEMA2 save.
                vocab_save.note_tokens(made);
                vocab_save.maybe_save(cfg, verr);
                continue;
            }
        }

        perr.clear();
        if (!parse_gen(line, q, perr)) {
            proto("ERR %s", perr.c_str());
            continue;
        }
        has_lg = false;
        has_pending_commit = false;
        pending_commit_tok = -1;
        spec_prefill_ready = false;
        prefill_last_ids.clear();
        in.stop.store(false);
        // ---- pictures: one image=<path> key per <|image_pad|> placeholder (inside <|vision_start|> ... <|vision_end|>); the engine encodes them, expands the run, builds the M-RoPE table.  No prefix reuse, no MTP for such a request.
        const double t_pic0 = now_s();
        MmPrompt mp;
        bool mm_req = false;
        {
            const int pr = pictures_prepare(E, cfg, q, mp);
            if (pr < 0) continue;
            mm_req = pr > 0;
        }
        const int T0 = static_cast<int>(q.ids.size());
        if (T0 == 0) { proto("ERR empty prompt"); continue; }
        if (T0 >= max_ctx) { proto("ERR prompt exceeds context (%d of %d)", T0, max_ctx); continue; }
        bool bad_id = false;
        for (int t : q.ids) bad_id = bad_id || t < 0 || t >= V;
        if (bad_id) { proto("ERR token id out of range (vocab %d)", V); continue; }
        std::mt19937_64 rng(q.seed ? q.seed : static_cast<uint64_t>(rd()));
        const int room = max_ctx - T0 - 1;
        const int limit = std::min(q.max_new, std::max(0, room));
        const double t_req = now_s();
        // ---- the M-RoPE table: a picture request has its own; the first text request after one puts the identity back and starts from an empty context (the resident cells were rotated by the picture's positions)
        { bool mf = false; if (mm_table_for(E, mm_req, mp, mm_dirty, err, mf)) { tok.clear(); fed = 0; } if (mf) { proto("ERR image: %s", err.c_str()); return 1; } }
        // ---- prefix reuse
        int common = 0;
        {
            const int m = std::min<int>(static_cast<int>(tok.size()), T0);
            while (common < m && tok[common] == q.ids[common]) ++common;
        }
        int start = 0;
        if (!mm_req && fed > 0 && E.pos() == fed && common >= fed && fed < T0) start = fed;   // the resident state is a prefix of this prompt (never for a picture request)
        if (start == 0) {
            E.reset();
            fed = 0;
        }
        if (spec) spec->resume_at(start);   // keeps the drafter only when it covers exactly the resident positions
        tok.assign(q.ids.begin(), q.ids.end());
        if (start > 0) proto("RESUME %d", start);

        // ---- prefill, in chunks
        const double t0 = mm_req ? t_pic0 : now_s();   // the prompt time of a picture request includes encoding the pictures
        PhaseTempFsm gen_fsm{q.temperature, q.post_temp, q.think_start_id, q.think_end_id, q.in_think != 0};
        q.temperature = gen_fsm.active_temp();
        auto gen_want_dev = [&]() { return E.halo_mode() != 0 && gen_fsm.active_temp() <= 0.0f && !q.has_penalty(); };
        // STRATA_HALO_Q4 (Strix Halo): a greedy request without penalties takes its tokens from the device argmax (the first index of the maximum, as pick) and the device's finite check
        // (every 97th logit, as finite_row) instead of copying the 248,320 logits of every token to the host
        bool have_dev_tok = gen_want_dev();
        int dev_tok = -1;
        crow.clear();
        int done = start;
        bool cancelled = false;
        int last_off = 0, last_n = 0;   // the last prefill chunk: the drafter's rows need it once the first token is known
        lg.clear();
        while (done < T0) {
            const int n = std::min(cfg.chunk, T0 - done);
            const bool last = done + n >= T0;
            if (!last) E.hint_next(q.ids.data() + done + n, std::min(cfg.chunk, T0 - done - n));   // the engine gathers the next chunk's PLE rows while the GPU runs this one
            if (mm_req) chunk_rows(E, mp, done, n, crow);   // the picture rows of this chunk replace the token embeddings
            if (!E.forward(q.ids.data() + done, n, last ? 1 : 0, (last && !have_dev_tok) ? &lg : nullptr, err, (last && have_dev_tok) ? &dev_tok : nullptr)) {
                proto("ERR forward: %s", err.c_str());
                return 1;
            }
            if (spec && !mm_req) {
                if (last) { last_off = done; last_n = n; }
                else if (!spec->chunk(q.ids.data() + done, n, done, q.ids[done + n], err)) {
                    proto("ERR mtp: %s", err.c_str());
                    return 1;
                }
            }
            done += n;
            fed = done;
            const double ms = (now_s() - t0) * 1000.0;
            proto("PP %d %d %.0f %.1f", done, T0, ms, (done - start) / std::max(1e-9, ms / 1000.0));
            if (!last && in.stop.load()) { cancelled = true; break; }
        }
        const double prompt_ms = (now_s() - t0) * 1000.0;
        if (cancelled) {
            proto("STAT prefetch_hit=0 h2d_mb_per_tok=0 ssd_mb_per_tok=0 decode_tps=0 prefill_tps=%.1f", (fed - start) / std::max(1e-9, prompt_ms / 1000.0));
            proto("DONE 0 %d %.1f 0.0 cancel 0 0 %d 0 0", T0, prompt_ms, start);
            continue;
        }

        // ---- decode
        int made = 0;
        long spec_offered = 0, spec_accepted = 0;
        SpecStats sstats;   // this request's rounds: DONE reports offered / accepted drafts, SPEC the window statistics
        bool have_stats = false;
        const char* finish = "length";
        const double t1 = now_s();
        while (made < limit) {
            int next = -1;
            if (have_dev_tok) {
                if (dev_tok < 0 || dev_tok >= V || !E.last_argmax_finite()) { finish = "nonfinite"; break; }
                next = dev_tok;
                have_dev_tok = false;
            } else {
                if (lg.size() < static_cast<size_t>(V) || !finite_row(lg.data(), V)) { finish = "nonfinite"; break; }
                apply_penalties(lg.data(), V, q, tok, cnt);
                next = pick(lg.data(), V, q, rng);
            }
            tok.push_back(next);
            ++made;
            proto("T %d", next);
            gen_fsm.observe(next);
            q.temperature = gen_fsm.active_temp();
            if (is_eos(next)) { finish = "stop"; break; }
            if (in.stop.load()) { finish = "cancel"; break; }
            if (made >= limit) break;
            if (spec && !mm_req && made == 1) {
                // speculative rounds for the rest of the request (the first token above came from the prefill logits through the normal sampler)
                SpecSampling sp;
                sp.temperature = gen_fsm.think_temp; sp.top_p = q.top_p; sp.min_p = q.min_p; sp.top_k = q.top_k; sp.seed = q.seed;
                sp.pen_repeat = q.pen_repeat; sp.pen_freq = q.pen_freq; sp.pen_present = q.pen_present; sp.pen_last_n = q.pen_last_n; sp.pen_from = q.pen_from;
                sp.post_temp = gen_fsm.post_temp; sp.think_start_id = gen_fsm.think_start_id; sp.think_end_id = gen_fsm.think_end_id; sp.in_think = gen_fsm.in_think ? 1 : 0;
                SpecDecoder::DecodeEnd end = SpecDecoder::DecodeEnd::Done;
                have_stats = true;
                if (set_spec_stop_tokens(spec.get(), cfg.eos, {})) {
                    if (!spec->start(q.ids.data() + last_off, last_n, last_off, next, err) ||
                        !spec->decode(tok, made, limit, sp, rng,
                                      [&](int t) {
                                          gen_fsm.observe(t);
                                          q.temperature = gen_fsm.active_temp();
                                          proto("T %d", t);
                                          if (is_eos(t)) { finish = "stop"; return false; }
                                          return true;
                                      },
                                      [&]() { if (in.stop.load()) { finish = "cancel"; return true; } return false; }, &sstats, end, err)) {
                        proto("ERR mtp: %s", err.c_str());
                        return 1;
                    }
                    for (int j = 0; j < 16; ++j) { spec_offered += sstats.tried[j]; spec_accepted += sstats.accepted[j]; }   // covers all rounds (MTP + lookup)
                    fed = E.pos();
                    if (end != SpecDecoder::DecodeEnd::NeedPlain) break;
                    // no room for another window: feed the pending token and finish one token at a time
                    dev_tok = -1;
                    const bool want_dev = gen_want_dev();
                    if (!E.forward(&tok.back(), 1, 1, want_dev ? nullptr : &lg, err, want_dev ? &dev_tok : nullptr)) {
                        proto("ERR forward: %s", err.c_str());
                        return 1;
                    }
                    have_dev_tok = want_dev;
                    fed = E.pos();
                    continue;
                }
            }
            dev_tok = -1;
            const bool want_dev = gen_want_dev();
            if (!E.forward(&next, 1, 1, want_dev ? nullptr : &lg, err, want_dev ? &dev_tok : nullptr)) {
                proto("ERR forward: %s", err.c_str());
                return 1;
            }
            have_dev_tok = want_dev;
            fed = E.pos();
        }
        const double decode_ms = (now_s() - t1) * 1000.0;
        if (std::strcmp(finish, "nonfinite") == 0) {
            tok.clear();
            fed = 0;
            E.reset();
            if (spec) spec->reset();
        }   // drop the cached state: the next request reads its prompt from the start
        if (have_stats && sstats.rounds > 0)   // spec rounds of this request: tokens kept, window widths, tokens that came from host drafts ("forced"), per source rounds / drafted / accepted
            proto("SPEC rounds=%ld tokens=%ld width=%ld forced=%ld ext_rounds=%ld ext_drafted=%ld mtp_rounds=%ld mtp_drafted=%ld mtp_accepted=%ld lk_rounds=%ld lk_drafted=%ld lk_accepted=%ld num_rounds=%ld num_drafted=%ld num_accepted=%ld verify_ms=%.1f mtp_ms=%.1f tree_rounds=%ld branches=%ld plain_fb=%ld max_n=%d em_tier=%d",
                  sstats.rounds, sstats.tokens, sstats.width_sum, sstats.ext_accepted, sstats.ext_rounds, sstats.ext_drafted, sstats.src_rounds[0], sstats.src_drafted[0], sstats.src_accepted[0],
                  sstats.src_rounds[1], sstats.src_drafted[1], sstats.src_accepted[1], sstats.src_rounds[2], sstats.src_drafted[2], sstats.src_accepted[2], sstats.verify_ms,
                  sstats.mtp_ms, sstats.tree_rounds, sstats.branch_taken_rounds, sstats.plain_fallback_rounds, sstats.max_n_seen, sstats.expert_model_tier);
        if (have_stats && sstats.rounds > 0 && sstats.src_rounds[0] > 0) {   // MTP chain: acceptance per depth (accepted/tried over the MTP rounds, comma separated)
            char dbuf[512];
            size_t doff = 0;
            dbuf[0] = '\0';
            for (int j = 0; j < 16 && sstats.tried[j] > 0; ++j) {
                const int w = std::snprintf(dbuf + doff, sizeof(dbuf) - doff, "%s%ld/%ld", j ? "," : "", sstats.accepted[j], sstats.tried[j]);
                if (w > 0 && doff + static_cast<size_t>(w) < sizeof(dbuf)) doff += static_cast<size_t>(w);
            }
            proto("SPEC2 depth=%s", dbuf);
        }
        proto("STAT prefetch_hit=0 h2d_mb_per_tok=%.2f ssd_mb_per_tok=0 decode_tps=%.2f prefill_tps=%.1f", cfg.h2d_mb_per_tok, made > 1 ? (made - 1) / std::max(1e-9, decode_ms / 1000.0) : 0.0,
              T0 - start > 0 ? (T0 - start) / std::max(1e-9, prompt_ms / 1000.0) : 0.0);
        proto("DONE %d %d %.1f %.1f %s %ld %ld %d 0 0", made, T0, prompt_ms, decode_ms, finish, spec_accepted, spec_offered, start);
        (void)t_req;
    }
    return 0;
}

}  // namespace strata::q4lite
