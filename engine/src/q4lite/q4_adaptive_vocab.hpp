// src/q4lite/q4_adaptive_vocab.hpp - Adaptive pinned-core + two-tier Global EMA / Session LFU-LRU
// active draft vocabulary manager for Q4Mtp (`tgt->head` sparse S8_K + `emb_dev`).
//
// Design:
//   - Default M = 24,576 active slots (configurable 16..65,536) at FIXED StaticPool::DeviceMutable
//     addresses (zero KFD AQL graph recaptures, zero head weight copy).
//   - Two-tier frequency state in a SINGLE 64B-aligned StaticPool::HostControl slab (zero post-init
//     heap allocations, passes Q4_TRAP_HOST_ALLOC=1):
//       1. `global_ema[V]` (uint16_t Q10.6, +64/hit, decays * 64132 >> 16 every 8,192 tokens ->
//          exact half-life H = 262,144 tokens): persists cross-session user/language/code vocabulary
//          and survives 32K file prefills without wipeout.
//       2. `freq[V]` (uint16_t session working set, halves every `aging_interval` tokens and
//          soft-halves on `on_slot_reset()`): admits current-prompt identifiers immediately.
//     Combined rank: `global_ema[v] + 256u * min(freq[v], 255u)` with tie-break `(last_seen, -id)`.
//   - Fixed M-independent on-disk format `Q4AVEMA2` (64B POD header + V * uint16_t = 496,704 B at
//     V = 248,320): portable across M=16K/24K/32K/64K, FNV-1a-64 checksummed, with non-blocking
//     `flock` + cross-process generation merge + `writev` + `fsync` + atomic `rename`, throttled
//     between turns (zero heap allocations on both load and save). Legacy v1 `"QADV"` files load
//     cleanly as a fallback and upgrade to `Q4AVEMA2` on next save.
//
// Pure CPU, header-only, C++17 & C++20 compatible, zero CUDA/HIP dependencies.
#pragma once

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <new>
#include <string>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>
#endif

namespace strata::q4lite {

// Single in-place slot replacement emitted by plan_promotions() / plan_idle_refresh() / load_ids().
// The GPU uploader updates d_head_ids[slot] = new_tok, emb_dev[slot], and d_emb_lut[old/new]
// in-place at fixed device addresses.
struct SlotUpdate {
    int32_t slot = -1;     // active slot index in [0, active_slots)
    int32_t new_tok = -1;  // promoted full-vocab token ID in [0, vocab_size)
    int32_t old_tok = -1;  // evicted full-vocab token ID in [0, vocab_size)
};

struct AdaptiveVocabConfig {
    int vocab_size = 248320;
    int active_slots = 24576;       // default 24K (configurable 16..65,536)
    int pinned_core_prefix = 2048;  // pins [0, pinned_core_prefix): bytes, ASCII, digits, whitespace, punct/code ops
    int aging_interval = 16384;     // right-shift session freq[v] >>= 1 every aging_interval observed tokens
    uint16_t min_promote_freq = 1;  // minimum session freq[t] (or equivalent global EMA) required for promotion
    uint64_t model_sig = 0;         // optional model signature written/checked in Q4AVEMA2 header (0 = wildcard)
    uint64_t save_min_dirty_tokens = 4096;      // between-turn throttle: minimum new tokens before saving
    double save_min_interval_s = 300.0;         // between-turn throttle: minimum seconds between saves
    uint64_t save_exit_min_dirty_tokens = 128;  // clean exit throttle: minimum new tokens to flush on shutdown
};

struct AdaptiveVocabStats {
    uint64_t total_observed = 0;
    uint64_t aging_epochs = 0;
    uint64_t ema_decay_epochs = 0;
    uint64_t total_promotions = 0;
    uint64_t dirty_tokens = 0;
    uint64_t generation = 0;
    int vocab_size = 0;
    int active_slots = 0;
    int pinned_slots = 0;
};

// Fixed 64-byte POD header for M-independent Q4AVEMA2 persistent global EMA state.
struct EmaFileHeader {
    char magic[8];             // "Q4AVEMA2"
    uint32_t version;          // 2
    uint32_t vocab_size;       // e.g. 248320
    uint64_t model_sig;        // model identity hash (0 = wildcard)
    uint64_t total_tokens;     // lifetime observed tokens
    uint32_t ema_half_life;    // 262144
    uint32_t ema_unit;         // 64 (Q10.6)
    uint64_t generation;       // monotonic save generation for cross-process merge
    uint64_t payload_fnv1a64;  // FNV-1a-64 checksum over raw global_ema[0..vocab_size-1]
    uint64_t reserved;         // 0
};
static_assert(sizeof(EmaFileHeader) == 64, "EmaFileHeader must be 64 bytes");

// Optional helper returning Qwen4's core chat/EOS/role/tool/thinking/vision special token IDs
// so callers can pass them as `extra_pinned` to AdaptiveDraftVocab::init().
// Verified against Qwen4-35B-A3B tokenizer.json (<= 32 entries so callers with int32_t[32] fit all).
inline int qwen4_default_special_pins(int vocab_size, int32_t* out, int cap) noexcept {
    static constexpr int32_t kQwen4Specials[] = {
        248044,  // <|endoftext|>
        248045,  // <|im_start|>
        248046,  // <|im_end|>
        248053,  // <|vision_start|>
        248054,  // <|vision_end|>
        248056,  // <|image_pad|>
        248058,  // <tool_call>
        248059,  // </tool_call>
        248060,  // <|fim_prefix|>
        248061,  // <|fim_middle|>
        248062,  // <|fim_suffix|>
        248063,  // <|fim_pad|>
        248064,  // <|repo_name|>
        248065,  // <|file_sep|>
        248066,  // <tool_response>
        248067,  // </tool_response>
        248068,  // <think>
        248069,  // </think>
        846,     // "user" (already in [0..2047], pinned explicitly even when core prefix < 847)
        5599,    // "role"
        8678,    // "system"
        13766,   // "tool"
        15704,   // "parameter"
        15889,   // "arguments"
        74455,   // "assistant" (used every turn; sits outside 0..65K!)
    };
    if (!out || cap <= 0) return 0;
    int n = 0;
    for (int32_t id : kQwen4Specials) {
        if (n >= cap) break;
        if (id >= 0 && id < vocab_size) out[n++] = id;
    }
    return n;
}

class AdaptiveDraftVocab {
public:
    static constexpr uint32_t kPersistMagic = 0x56444151u;  // legacy v1 "QADV" little-endian
    static constexpr uint32_t kPersistVersion = 1u;
    static constexpr char kEmaMagic[8] = {'Q', '4', 'A', 'V', 'E', 'M', 'A', '2'};
    static constexpr uint32_t kEmaVersion = 2u;
    static constexpr uint16_t kEmaUnit = 64u;              // Q10.6 fixed-point unit per token hit
    static constexpr int kEmaDecayInterval = 8192;         // tokens between global EMA decay sweeps
    static constexpr uint32_t kEmaDecayMult = 64132u;      // round(65536 * 2^(-8192/262144)) -> H = 262,144
    static constexpr uint32_t kEmaHalfLife = 262144u;
    static constexpr size_t kPathScratchCap = 4096u;
    static constexpr int kMinActiveSlots = 16;
    static constexpr int kMaxActiveSlots = 65536;

    AdaptiveDraftVocab() = default;
    ~AdaptiveDraftVocab() { destroy(); }
    AdaptiveDraftVocab(const AdaptiveDraftVocab&) = delete;
    AdaptiveDraftVocab& operator=(const AdaptiveDraftVocab&) = delete;

    // Exact 64-byte-aligned slab size for StaticPool::HostControl pre-allocation before pool.seal().
    // For V = 248,320 and M = 24,576, this is ~3.66 MiB (all two-tier EMA + LRU state, merge buffer,
    // path buffers, and zero-alloc planning scratch).
    static size_t required_slab_bytes(int vocab_size, int active_slots) noexcept {
        if (vocab_size <= 0 || active_slots <= 0) return 0;
        const size_t V = static_cast<size_t>(vocab_size);
        const size_t M = static_cast<size_t>(active_slots > vocab_size ? vocab_size : active_slots);
        const size_t bm_words = (V + 63u) / 64u;
        size_t tot = 0;
        tot += align64(V * sizeof(uint16_t));        // freq[V] (session working set)
        tot += align64(V * sizeof(uint16_t));        // global_ema[V] (persistent Q10.6 global EMA)
        tot += align64(V * sizeof(uint16_t));        // merge_scratch[V] (zero-alloc cross-process merge)
        tot += align64(V * sizeof(uint32_t));        // last_seen[V]
        tot += align64(V * sizeof(int32_t));         // tok_to_slot[V]
        tot += align64(M * sizeof(int32_t));         // slot_to_tok[M]
        tot += align64(M * sizeof(uint8_t));         // slot_pinned[M]
        tot += align64(bm_words * sizeof(uint64_t)); // cand_bitmap[(V+63)/64]
        tot += align64(M * sizeof(int32_t));         // cand_buf[M]
        tot += align64(M * sizeof(int32_t));         // evict_buf[M]
        tot += align64(3u * kPathScratchCap);        // lock/tmp/save fixed char[4096] buffers
        return tot;
    }

    static size_t required_slab_bytes(const AdaptiveVocabConfig& cfg) noexcept {
        return required_slab_bytes(cfg.vocab_size, cfg.active_slots);
    }

    // Initializes fixed tables inside caller-provided 64B-aligned `slab` (StaticPool::HostControl)
    // or one fixed 64B-aligned owned slab if `slab == nullptr`.
    bool init(const AdaptiveVocabConfig& cfg,
              void* slab = nullptr,
              size_t slab_bytes = 0,
              std::string* err = nullptr,
              const int32_t* extra_pinned = nullptr,
              int n_extra_pinned = 0,
              const int32_t* initial_ids = nullptr,
              int n_initial_ids = 0) {
        destroy();
        if (cfg.vocab_size < kMinActiveSlots) {
            set_err(err, "AdaptiveDraftVocab::init: invalid vocab_size");
            return false;
        }
        int eff_active = cfg.active_slots;
        if (eff_active > cfg.vocab_size) eff_active = cfg.vocab_size;
        if (eff_active < kMinActiveSlots || eff_active > kMaxActiveSlots) {
            set_err(err, "AdaptiveDraftVocab::init: active_slots out of range");
            return false;
        }

        const size_t need = required_slab_bytes(cfg.vocab_size, eff_active);
        if (slab != nullptr) {
            if (slab_bytes < need) {
                set_err(err, "AdaptiveDraftVocab::init: slab too small");
                return false;
            }
            if ((reinterpret_cast<uintptr_t>(slab) & 63u) != 0u) {
                set_err(err, "AdaptiveDraftVocab::init: slab must be 64-byte aligned");
                return false;
            }
            slab_ = static_cast<uint8_t*>(slab);
            slab_owned_ = false;
        } else {
            slab_ = static_cast<uint8_t*>(::operator new(need, std::align_val_t{64}, std::nothrow));
            if (!slab_) {
                set_err(err, "AdaptiveDraftVocab::init: slab allocation failed");
                return false;
            }
            slab_owned_ = true;
        }
        slab_bytes_ = need;
        std::memset(slab_, 0, need);

        vocab_ = cfg.vocab_size;
        active_ = eff_active;
        aging_interval_ = cfg.aging_interval > 0 ? cfg.aging_interval : 16384;
        min_promote_freq_ = cfg.min_promote_freq > 0 ? cfg.min_promote_freq : 1u;
        model_sig_ = cfg.model_sig;
        save_min_dirty_tokens_ = cfg.save_min_dirty_tokens;
        save_min_interval_s_ = cfg.save_min_interval_s;
        save_exit_min_dirty_tokens_ = cfg.save_exit_min_dirty_tokens;
        bitmap_words_ = (static_cast<size_t>(vocab_) + 63u) / 64u;

        uint8_t* p = slab_;
        auto take = [&](size_t bytes) -> uint8_t* {
            uint8_t* r = p;
            p += align64(bytes);
            return r;
        };

        const size_t V = static_cast<size_t>(vocab_);
        const size_t M = static_cast<size_t>(active_);
        freq_          = reinterpret_cast<uint16_t*>(take(V * sizeof(uint16_t)));
        global_ema_    = reinterpret_cast<uint16_t*>(take(V * sizeof(uint16_t)));
        merge_scratch_ = reinterpret_cast<uint16_t*>(take(V * sizeof(uint16_t)));
        last_seen_     = reinterpret_cast<uint32_t*>(take(V * sizeof(uint32_t)));
        tok_to_slot_   = reinterpret_cast<int32_t*>(take(V * sizeof(int32_t)));
        slot_to_tok_   = reinterpret_cast<int32_t*>(take(M * sizeof(int32_t)));
        slot_pinned_   = reinterpret_cast<uint8_t*>(take(M * sizeof(uint8_t)));
        cand_bitmap_   = reinterpret_cast<uint64_t*>(take(bitmap_words_ * sizeof(uint64_t)));
        cand_buf_      = reinterpret_cast<int32_t*>(take(M * sizeof(int32_t)));
        evict_buf_     = reinterpret_cast<int32_t*>(take(M * sizeof(int32_t)));
        path_scratch_  = reinterpret_cast<char*>(take(3u * kPathScratchCap));

        for (int i = 0; i < vocab_; ++i) tok_to_slot_[i] = -1;
        for (int s = 0; s < active_; ++s) {
            slot_to_tok_[s] = -1;
            slot_pinned_[s] = 0;
        }

        clock_ = 0;
        since_aging_ = 0;
        since_ema_decay_ = 0;
        total_observed_ = 0;
        aging_epochs_ = 0;
        ema_decay_epochs_ = 0;
        total_promotions_ = 0;
        dirty_tokens_ = 0;
        loaded_generation_ = 0;
        last_save_s_ = now_monotonic_s();
        pinned_ = 0;

        // 1. Place pinned core prefix [0, prefix_n).
        int next_slot = 0;
        int prefix_n = cfg.pinned_core_prefix;
        if (prefix_n < 0) prefix_n = 0;
        if (prefix_n > active_) prefix_n = active_;
        for (int32_t tok = 0; tok < prefix_n && next_slot < active_; ++tok) {
            assign_initial_slot(next_slot++, tok, /*pin=*/true);
        }

        // 2. Place extra pinned special/role/tool tokens (deduplicating against core prefix).
        if (extra_pinned && n_extra_pinned > 0) {
            for (int i = 0; i < n_extra_pinned && next_slot < active_; ++i) {
                const int32_t tok = extra_pinned[i];
                if (tok >= 0 && tok < vocab_ && tok_to_slot_[tok] < 0) {
                    assign_initial_slot(next_slot++, tok, /*pin=*/true);
                }
            }
        }
        pinned_ = next_slot;

        // 3. Populate evictable slots from optional `initial_ids` first.
        if (initial_ids && n_initial_ids > 0) {
            for (int i = 0; i < n_initial_ids && next_slot < active_; ++i) {
                const int32_t tok = initial_ids[i];
                if (tok >= 0 && tok < vocab_ && tok_to_slot_[tok] < 0) {
                    assign_initial_slot(next_slot++, tok, /*pin=*/false);
                }
            }
        }

        // 4. Fill remaining evictable slots with lowest unused BPE token IDs (English/code prior).
        for (int32_t tok = 0; tok < vocab_ && next_slot < active_; ++tok) {
            if (tok_to_slot_[tok] < 0) {
                assign_initial_slot(next_slot++, tok, /*pin=*/false);
            }
        }

        inited_ = (next_slot == active_);
        if (!inited_) {
            set_err(err, "AdaptiveDraftVocab::init: failed to fill all active slots");
            destroy();
            return false;
        }
        return true;
    }

    void destroy() noexcept {
        if (slab_ && slab_owned_) {
            ::operator delete(slab_, std::align_val_t{64});
        }
        slab_ = nullptr;
        slab_bytes_ = 0;
        slab_owned_ = false;
        freq_ = nullptr;
        global_ema_ = nullptr;
        merge_scratch_ = nullptr;
        last_seen_ = nullptr;
        tok_to_slot_ = nullptr;
        slot_to_tok_ = nullptr;
        slot_pinned_ = nullptr;
        cand_bitmap_ = nullptr;
        cand_buf_ = nullptr;
        evict_buf_ = nullptr;
        path_scratch_ = nullptr;
        vocab_ = 0;
        active_ = 0;
        pinned_ = 0;
        bitmap_words_ = 0;
        clock_ = 0;
        since_aging_ = 0;
        since_ema_decay_ = 0;
        total_observed_ = 0;
        aging_epochs_ = 0;
        ema_decay_epochs_ = 0;
        total_promotions_ = 0;
        dirty_tokens_ = 0;
        loaded_generation_ = 0;
        last_save_s_ = 0.0;
        inited_ = false;
    }

    void set_model_sig(uint64_t sig) noexcept { model_sig_ = sig; }

    void set_save_throttle(uint64_t min_dirty_tokens, double min_interval_s, uint64_t exit_min_dirty_tokens) noexcept {
        save_min_dirty_tokens_ = min_dirty_tokens;
        save_min_interval_s_ = min_interval_s;
        save_exit_min_dirty_tokens_ = exit_min_dirty_tokens;
    }

    // Hot-path token observation (~3 ns/tok, zero allocations).
    // Updates session LFU (`freq_`), persistent global EMA (`global_ema_`, Q10.6), LRU clock,
    // and triggers periodic aging (`aging_interval_`) and EMA decay (`kEmaDecayInterval = 8192`).
    void observe_tokens(const int32_t* ids, int n) noexcept {
        if (!inited_ || !ids || n <= 0) return;
        for (int i = 0; i < n; ++i) {
            const int32_t id = ids[i];
            if (id < 0 || id >= vocab_) continue;
            if (clock_ == 0xFFFFFFFFu) renormalize_clocks();
            const uint32_t clk = ++clock_;
            const uint16_t f = freq_[id];
            if (f < 0xFFFFu) freq_[id] = static_cast<uint16_t>(f + 1u);
            const uint32_t g = static_cast<uint32_t>(global_ema_[id]) + static_cast<uint32_t>(kEmaUnit);
            global_ema_[id] = g >= 0xFFFFu ? static_cast<uint16_t>(0xFFFFu) : static_cast<uint16_t>(g);
            last_seen_[id] = clk;
            ++total_observed_;
            ++dirty_tokens_;
            if (++since_aging_ >= aging_interval_) {
                since_aging_ = 0;
                age_frequencies();
            }
            if (++since_ema_decay_ >= kEmaDecayInterval) {
                since_ema_decay_ = 0;
                decay_global_ema();
            }
        }
    }

    // Explicitly decay all session frequency counts by half (aging LFU epoch).
    void age_frequencies() noexcept {
        if (!inited_) return;
        for (int i = 0; i < vocab_; ++i) {
            freq_[i] = static_cast<uint16_t>(freq_[i] >> 1);
        }
        ++aging_epochs_;
    }

    // Explicitly apply one global EMA decay block: v = (v * 64132) >> 16 (~0.04 ms for V = 248,320).
    // 32 blocks (262,144 tokens) = exact 0.5x half-life; single hit (64) expires cleanly to 0 by ~524K.
    void decay_global_ema() noexcept {
        if (!inited_) return;
        for (int i = 0; i < vocab_; ++i) {
            const uint32_t v = global_ema_[i];
            if (v != 0u) {
                global_ema_[i] = static_cast<uint16_t>((v * kEmaDecayMult) >> 16);
            }
        }
        ++ema_decay_epochs_;
    }

    // Called on SLOT_RESET / new conversation: soft-halves session working-set frequencies so the
    // new thread admits its local symbols immediately, WITHOUT wiping cross-session `global_ema_`.
    void on_slot_reset() noexcept {
        if (!inited_) return;
        for (int i = 0; i < vocab_; ++i) {
            freq_[i] = static_cast<uint16_t>(freq_[i] >> 1);
        }
    }

    // Plans up to `max_evict` in-place slot replacements considering candidate tokens `cand_ids[0..n-1]`.
    // Zero heap allocations. Returns the number of updates written to `out` (0..max_evict).
    int plan_promotions(const int32_t* cand_ids,
                        int n,
                        int max_evict,
                        SlotUpdate* out,
                        bool apply = true) noexcept {
        if (!inited_ || !cand_ids || n <= 0 || max_evict <= 0 || !out) return 0;

        const int n_evict = collect_evictable_slots();
        if (n_evict <= 0) return 0;

        const int k_cap = std::min(max_evict, n_evict);

        int n_cand = 0;
        bool overflowed = false;
        const auto min_heap_cmp = [this](int32_t a, int32_t b) noexcept {
            return is_hotter_tok(a, b);
        };

        for (int i = 0; i < n; ++i) {
            const int32_t id = cand_ids[i];
            if (id < 0 || id >= vocab_) continue;
            if (tok_to_slot_[id] >= 0) continue;
            if (!is_eligible_candidate(id)) continue;
            const size_t w = static_cast<size_t>(id) >> 6;
            const uint64_t mask = uint64_t{1} << (static_cast<unsigned>(id) & 63u);
            if ((cand_bitmap_[w] & mask) != 0u) continue;
            cand_bitmap_[w] |= mask;

            if (!overflowed) {
                if (n_cand < active_) {
                    cand_buf_[n_cand++] = id;
                } else {
                    std::partial_sort(cand_buf_, cand_buf_ + k_cap, cand_buf_ + n_cand,
                                      [this](int32_t a, int32_t b) noexcept { return is_hotter_tok(a, b); });
                    n_cand = k_cap;
                    std::make_heap(cand_buf_, cand_buf_ + n_cand, min_heap_cmp);
                    overflowed = true;
                    if (is_hotter_tok(id, cand_buf_[0])) {
                        std::pop_heap(cand_buf_, cand_buf_ + n_cand, min_heap_cmp);
                        cand_buf_[n_cand - 1] = id;
                        std::push_heap(cand_buf_, cand_buf_ + n_cand, min_heap_cmp);
                    }
                }
            } else {
                if (is_hotter_tok(id, cand_buf_[0])) {
                    std::pop_heap(cand_buf_, cand_buf_ + n_cand, min_heap_cmp);
                    cand_buf_[n_cand - 1] = id;
                    std::push_heap(cand_buf_, cand_buf_ + n_cand, min_heap_cmp);
                }
            }
        }

        if (overflowed) {
            std::memset(cand_bitmap_, 0, bitmap_words_ * sizeof(uint64_t));
        } else {
            for (int i = 0; i < n_cand; ++i) {
                cand_bitmap_[static_cast<size_t>(cand_buf_[i]) >> 6] = 0u;
            }
        }

        if (n_cand <= 0) return 0;
        return emit_best_pairs(n_cand, n_evict, k_cap, out, apply);
    }

    // Idle between-turn full-vocab sweep: scans [0, vocab_size) for the hottest inactive tokens
    // and pairs them against the coldest unpinned active slots (up to `max_evict`). Zero heap allocs.
    int plan_idle_refresh(int max_evict, SlotUpdate* out, bool apply = true) noexcept {
        if (!inited_ || max_evict <= 0 || !out) return 0;

        const int n_evict = collect_evictable_slots();
        if (n_evict <= 0) return 0;

        const int k_cap = std::min(max_evict, n_evict);
        int n_cand = 0;
        bool heap_mode = false;
        const auto min_heap_cmp = [this](int32_t a, int32_t b) noexcept {
            return is_hotter_tok(a, b);
        };

        for (int32_t id = 0; id < vocab_; ++id) {
            if (tok_to_slot_[id] >= 0) continue;
            if (!is_eligible_candidate(id)) continue;
            if (!heap_mode) {
                if (n_cand < active_) {
                    cand_buf_[n_cand++] = id;
                } else {
                    std::partial_sort(cand_buf_, cand_buf_ + k_cap, cand_buf_ + n_cand,
                                      [this](int32_t a, int32_t b) noexcept { return is_hotter_tok(a, b); });
                    n_cand = k_cap;
                    std::make_heap(cand_buf_, cand_buf_ + n_cand, min_heap_cmp);
                    heap_mode = true;
                    if (is_hotter_tok(id, cand_buf_[0])) {
                        std::pop_heap(cand_buf_, cand_buf_ + n_cand, min_heap_cmp);
                        cand_buf_[n_cand - 1] = id;
                        std::push_heap(cand_buf_, cand_buf_ + n_cand, min_heap_cmp);
                    }
                }
            } else {
                if (is_hotter_tok(id, cand_buf_[0])) {
                    std::pop_heap(cand_buf_, cand_buf_ + n_cand, min_heap_cmp);
                    cand_buf_[n_cand - 1] = id;
                    std::push_heap(cand_buf_, cand_buf_ + n_cand, min_heap_cmp);
                }
            }
        }

        if (n_cand <= 0) return 0;
        return emit_best_pairs(n_cand, n_evict, k_cap, out, apply);
    }

    // Applies previously planned SlotUpdate records (when plan_* was called with apply = false).
    void apply_updates(const SlotUpdate* updates, int count) noexcept {
        if (!inited_ || !updates || count <= 0) return;
        for (int i = 0; i < count; ++i) {
            const SlotUpdate& u = updates[i];
            if (u.slot < 0 || u.slot >= active_ || slot_pinned_[u.slot] != 0u) continue;
            if (u.new_tok < 0 || u.new_tok >= vocab_) continue;
            const int32_t cur_old = slot_to_tok_[u.slot];
            if (cur_old == u.new_tok) continue;
            if (tok_to_slot_[u.new_tok] >= 0) continue;
            if (cur_old >= 0 && cur_old < vocab_ && tok_to_slot_[cur_old] == u.slot) {
                tok_to_slot_[cur_old] = -1;
            }
            slot_to_tok_[u.slot] = u.new_tok;
            tok_to_slot_[u.new_tok] = u.slot;
            ++total_promotions_;
        }
    }

    // ---- In-memory active-ID export/import (backward-compatible) ----

    int save_ids(int32_t* out_ids, int cap) const noexcept {
        if (!inited_ || !out_ids || cap < active_) return -1;
        std::memcpy(out_ids, slot_to_tok_, static_cast<size_t>(active_) * sizeof(int32_t));
        return active_;
    }

    int load_ids(const int32_t* in_ids,
                 int n,
                 SlotUpdate* out_updates = nullptr,
                 int max_updates = 0,
                 uint16_t seed_freq = 2u) noexcept {
        if (!inited_ || !in_ids || n < 0) return -1;

        for (int s = 0; s < active_; ++s) {
            if (slot_pinned_[s] != 0u) {
                const int32_t tok = slot_to_tok_[s];
                cand_bitmap_[static_cast<size_t>(tok) >> 6] |= uint64_t{1} << (static_cast<unsigned>(tok) & 63u);
            }
        }

        const int need_unpinned = active_ - pinned_;
        int filled = 0;
        for (int i = 0; i < n && filled < need_unpinned; ++i) {
            const int32_t tok = in_ids[i];
            if (tok < 0 || tok >= vocab_) continue;
            const size_t w = static_cast<size_t>(tok) >> 6;
            const uint64_t mask = uint64_t{1} << (static_cast<unsigned>(tok) & 63u);
            if ((cand_bitmap_[w] & mask) != 0u) continue;
            cand_bitmap_[w] |= mask;
            evict_buf_[filled++] = tok;
        }
        for (int32_t tok = 0; tok < vocab_ && filled < need_unpinned; ++tok) {
            const size_t w = static_cast<size_t>(tok) >> 6;
            const uint64_t mask = uint64_t{1} << (static_cast<unsigned>(tok) & 63u);
            if ((cand_bitmap_[w] & mask) != 0u) continue;
            cand_bitmap_[w] |= mask;
            evict_buf_[filled++] = tok;
        }

        for (int s = 0; s < active_; ++s) {
            if (slot_pinned_[s] != 0u) {
                cand_bitmap_[static_cast<size_t>(slot_to_tok_[s]) >> 6] = 0u;
            }
        }
        for (int i = 0; i < filled; ++i) {
            cand_bitmap_[static_cast<size_t>(evict_buf_[i]) >> 6] = 0u;
        }

        int changed = 0;
        int idx = 0;
        for (int s = 0; s < active_; ++s) {
            if (slot_pinned_[s] != 0u) continue;
            const int32_t old_tok = slot_to_tok_[s];
            const int32_t new_tok = evict_buf_[idx++];
            if (old_tok != new_tok) {
                if (out_updates && changed < max_updates) {
                    out_updates[changed] = SlotUpdate{s, new_tok, old_tok};
                }
                ++changed;
            }
            if (old_tok >= 0 && old_tok < vocab_) tok_to_slot_[old_tok] = -1;
            slot_to_tok_[s] = new_tok;
        }
        if (clock_ == 0xFFFFFFFFu) renormalize_clocks();
        const uint32_t warm_clk = ++clock_;
        const uint16_t ema_floor = static_cast<uint16_t>(std::min<uint32_t>(0xFFFFu, static_cast<uint32_t>(seed_freq) * kEmaUnit));
        for (int s = 0; s < active_; ++s) {
            const int32_t tok = slot_to_tok_[s];
            tok_to_slot_[tok] = s;
            if (slot_pinned_[s] == 0u && seed_freq > 0u) {
                if (freq_[tok] < seed_freq) freq_[tok] = seed_freq;
                if (global_ema_[tok] < ema_floor) global_ema_[tok] = ema_floor;
                if (last_seen_[tok] == 0u) last_seen_[tok] = warm_clk;
            }
        }
        return changed;
    }

    // ---- Zero-alloc Q4AVEMA2 atomic persistence (fixed 496,704 B at V = 248,320, M-independent) ----

    // Throttled save for between-turn / shutdown persistence:
    //   - Between turns (`on_exit == false`): saves only when `dirty_tokens >= save_min_dirty_tokens`
    //     AND `elapsed >= save_min_interval_s` (default >= 4096 tok AND >= 300s).
    //   - Clean shutdown (`on_exit == true`): saves whenever `dirty_tokens >= save_exit_min_dirty_tokens` (default >= 128).
    // Zero heap allocations; non-blocking flock skips cleanly if another engine holds the lock.
    bool maybe_save_ema_file(const char* path,
                             bool on_exit,
                             std::string* err = nullptr,
                             bool* saved_out = nullptr) const noexcept {
        if (saved_out) *saved_out = false;
        if (!inited_ || !path || path[0] == '\0') return true;
        if (on_exit) {
            if (dirty_tokens_ < save_exit_min_dirty_tokens_) return true;
        } else {
            if (dirty_tokens_ < save_min_dirty_tokens_) return true;
            const double now = now_monotonic_s();
            if (save_min_interval_s_ > 0.0 && last_save_s_ > 0.0 && (now - last_save_s_) < save_min_interval_s_) {
                return true;
            }
        }
        return save_ema_file(path, err, /*skip_if_locked=*/!on_exit, saved_out);
    }

    // Atomic, lock-safe, zero-alloc save of Q4AVEMA2 global EMA table (`64 B` header + `V * uint16_t`).
    // Performs non-blocking flock on `<path>.lock`, merges with any newer on-disk generation into
    // `merge_scratch_[V]`, writes `<path>.tmp.<pid>` via writev + fsync, and atomically renames.
    bool save_ema_file(const char* path,
                       std::string* err = nullptr,
                       bool skip_if_locked = false,
                       bool* saved_out = nullptr) const noexcept {
        if (saved_out) *saved_out = false;
        if (!inited_ || !path || path[0] == '\0') {
            set_err(err, "AdaptiveDraftVocab::save_ema_file: invalid state or path");
            return false;
        }
        const size_t payload_bytes = static_cast<size_t>(vocab_) * sizeof(uint16_t);
#ifndef _WIN32
        char* lock_path = path_scratch_;
        char* tmp_path = path_scratch_ + kPathScratchCap;
        const int ln = std::snprintf(lock_path, kPathScratchCap, "%s.lock", path);
        const int tn = std::snprintf(tmp_path, kPathScratchCap, "%s.tmp.%ld", path, static_cast<long>(::getpid()));
        if (ln <= 0 || static_cast<size_t>(ln) >= kPathScratchCap ||
            tn <= 0 || static_cast<size_t>(tn) >= kPathScratchCap) {
            set_err(err, "AdaptiveDraftVocab::save_ema_file: path too long");
            return false;
        }

        const int lock_fd = ::open(lock_path, O_CREAT | O_RDWR, 0644);
        if (lock_fd < 0) {
            set_err(err, "AdaptiveDraftVocab::save_ema_file: failed to open lock file");
            return false;
        }
        if (::flock(lock_fd, LOCK_EX | LOCK_NB) != 0) {
            const int e = errno;
            ::close(lock_fd);
            if (skip_if_locked && (e == EWOULDBLOCK || e == EAGAIN)) {
                return true;
            }
            set_err(err, "AdaptiveDraftVocab::save_ema_file: lock busy");
            return false;
        }

        // Cross-process generation merge: if another instance persisted a newer generation,
        // fold it into global_ema_ (element-wise max) so neither process clobbers learned tokens.
        uint64_t next_gen = loaded_generation_ + 1u;
        uint64_t merged_total = total_observed_;
        {
            const int rfd = ::open(path, O_RDONLY);
            if (rfd >= 0) {
                EmaFileHeader disk_hdr{};
                if (read_exact_fd(rfd, &disk_hdr, sizeof(disk_hdr)) &&
                    std::memcmp(disk_hdr.magic, kEmaMagic, 8) == 0 &&
                    disk_hdr.version == kEmaVersion &&
                    disk_hdr.vocab_size == static_cast<uint32_t>(vocab_) &&
                    (model_sig_ == 0u || disk_hdr.model_sig == 0u || disk_hdr.model_sig == model_sig_) &&
                    disk_hdr.generation > loaded_generation_) {
                    if (read_exact_fd(rfd, merge_scratch_, payload_bytes)) {
                        const uint64_t ck = fnv1a_64(merge_scratch_, payload_bytes);
                        if (ck == disk_hdr.payload_fnv1a64) {
                            for (int i = 0; i < vocab_; ++i) {
                                if (merge_scratch_[i] > global_ema_[i]) {
                                    global_ema_[i] = merge_scratch_[i];
                                }
                            }
                            next_gen = disk_hdr.generation + 1u;
                            if (disk_hdr.total_tokens > merged_total) merged_total = disk_hdr.total_tokens;
                        }
                    }
                }
                ::close(rfd);
            }
        }

        EmaFileHeader hdr{};
        std::memcpy(hdr.magic, kEmaMagic, 8);
        hdr.version = kEmaVersion;
        hdr.vocab_size = static_cast<uint32_t>(vocab_);
        hdr.model_sig = model_sig_;
        hdr.total_tokens = merged_total;
        hdr.ema_half_life = kEmaHalfLife;
        hdr.ema_unit = kEmaUnit;
        hdr.generation = next_gen;
        hdr.payload_fnv1a64 = fnv1a_64(global_ema_, payload_bytes);
        hdr.reserved = 0u;

        const int fd = ::open(tmp_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd < 0) {
            ::flock(lock_fd, LOCK_UN);
            ::close(lock_fd);
            set_err(err, "AdaptiveDraftVocab::save_ema_file: failed to open temp file");
            return false;
        }
        const bool wok = writev_all_fd(fd, &hdr, sizeof(hdr), global_ema_, payload_bytes) && (::fsync(fd) == 0);
        const int crc = ::close(fd);
        if (!wok || crc != 0) {
            ::unlink(tmp_path);
            ::flock(lock_fd, LOCK_UN);
            ::close(lock_fd);
            set_err(err, "AdaptiveDraftVocab::save_ema_file: write/fsync failed");
            return false;
        }
        if (::rename(tmp_path, path) != 0) {
            ::unlink(tmp_path);
            ::flock(lock_fd, LOCK_UN);
            ::close(lock_fd);
            set_err(err, "AdaptiveDraftVocab::save_ema_file: atomic rename failed");
            return false;
        }
        ::flock(lock_fd, LOCK_UN);
        ::close(lock_fd);
        loaded_generation_ = next_gen;
        dirty_tokens_ = 0u;
        last_save_s_ = now_monotonic_s();
        if (saved_out) *saved_out = true;
        return true;
#else
        std::FILE* fp = std::fopen(path, "wb");
        if (!fp) {
            set_err(err, "AdaptiveDraftVocab::save_ema_file: failed to open file");
            return false;
        }
        EmaFileHeader hdr{};
        std::memcpy(hdr.magic, kEmaMagic, 8);
        hdr.version = kEmaVersion;
        hdr.vocab_size = static_cast<uint32_t>(vocab_);
        hdr.model_sig = model_sig_;
        hdr.total_tokens = total_observed_;
        hdr.ema_half_life = kEmaHalfLife;
        hdr.ema_unit = kEmaUnit;
        hdr.generation = loaded_generation_ + 1u;
        hdr.payload_fnv1a64 = fnv1a_64(global_ema_, payload_bytes);
        hdr.reserved = 0u;
        const bool ok = (std::fwrite(&hdr, sizeof(hdr), 1u, fp) == 1u) &&
                        (std::fwrite(global_ema_, 1u, payload_bytes, fp) == payload_bytes);
        const int rc = std::fclose(fp);
        if (!ok || rc != 0) {
            set_err(err, "AdaptiveDraftVocab::save_ema_file: write failed");
            return false;
        }
        loaded_generation_ = hdr.generation;
        dirty_tokens_ = 0u;
        last_save_s_ = now_monotonic_s();
        if (saved_out) *saved_out = true;
        return true;
#endif
    }

    // Zero-alloc loader for Q4AVEMA2 (M-independent global EMA) with backward-compatible fallback
    // for legacy v1 "QADV" active-ID snapshot files.
    bool load_ema_file(const char* path,
                       SlotUpdate* out_updates = nullptr,
                       int max_updates = 0,
                       int* changed_out = nullptr,
                       std::string* err = nullptr,
                       uint16_t seed_freq = 2u) noexcept {
        if (!inited_ || !path || path[0] == '\0') {
            set_err(err, "AdaptiveDraftVocab::load_ema_file: invalid state or path");
            return false;
        }
#ifndef _WIN32
        const int fd = ::open(path, O_RDONLY);
        if (fd < 0) {
            set_err(err, "AdaptiveDraftVocab::load_ema_file: failed to open file");
            return false;
        }
        uint8_t prefix[16] = {};
        if (!read_exact_fd(fd, prefix, sizeof(prefix))) {
            ::close(fd);
            set_err(err, "AdaptiveDraftVocab::load_ema_file: truncated header");
            return false;
        }
        if (std::memcmp(prefix, kEmaMagic, 8) == 0) {
            EmaFileHeader hdr{};
            std::memcpy(&hdr, prefix, sizeof(prefix));
            if (!read_exact_fd(fd, reinterpret_cast<uint8_t*>(&hdr) + sizeof(prefix), sizeof(hdr) - sizeof(prefix))) {
                ::close(fd);
                set_err(err, "AdaptiveDraftVocab::load_ema_file: truncated Q4AVEMA2 header");
                return false;
            }
            if (hdr.version != kEmaVersion || hdr.vocab_size != static_cast<uint32_t>(vocab_)) {
                ::close(fd);
                set_err(err, "AdaptiveDraftVocab::load_ema_file: Q4AVEMA2 version/vocab mismatch");
                return false;
            }
            if (model_sig_ != 0u && hdr.model_sig != 0u && hdr.model_sig != model_sig_) {
                ::close(fd);
                set_err(err, "AdaptiveDraftVocab::load_ema_file: Q4AVEMA2 model_sig mismatch");
                return false;
            }
            const size_t payload_bytes = static_cast<size_t>(vocab_) * sizeof(uint16_t);
            if (!read_exact_fd(fd, merge_scratch_, payload_bytes)) {
                ::close(fd);
                set_err(err, "AdaptiveDraftVocab::load_ema_file: truncated Q4AVEMA2 payload");
                return false;
            }
            ::close(fd);
            if (fnv1a_64(merge_scratch_, payload_bytes) != hdr.payload_fnv1a64) {
                set_err(err, "AdaptiveDraftVocab::load_ema_file: Q4AVEMA2 checksum mismatch");
                return false;
            }
            std::memcpy(global_ema_, merge_scratch_, payload_bytes);
            loaded_generation_ = hdr.generation;
            total_observed_ = hdr.total_tokens;
            dirty_tokens_ = 0u;
            last_save_s_ = now_monotonic_s();
            const int ch = rebuild_slots_from_global_ema(out_updates, max_updates);
            if (ch < 0) {
                set_err(err, "AdaptiveDraftVocab::load_ema_file: rebuild_slots failed");
                return false;
            }
            if (changed_out) *changed_out = ch;
            return true;
        }
        // Legacy v1 "QADV" fallback.
        uint32_t v1_hdr[4] = {};
        std::memcpy(v1_hdr, prefix, sizeof(v1_hdr));
        if (v1_hdr[0] != kPersistMagic || v1_hdr[1] != kPersistVersion) {
            ::close(fd);
            set_err(err, "AdaptiveDraftVocab::load_ema_file: bad magic or version");
            return false;
        }
        if (v1_hdr[2] != static_cast<uint32_t>(vocab_)) {
            ::close(fd);
            set_err(err, "AdaptiveDraftVocab::load_ema_file: vocab_size mismatch");
            return false;
        }
        const int file_m = static_cast<int>(v1_hdr[3]);
        if (file_m <= 0 || file_m > kMaxActiveSlots) {
            ::close(fd);
            set_err(err, "AdaptiveDraftVocab::load_ema_file: invalid active_slots in v1 header");
            return false;
        }
        const int to_read = std::min(file_m, active_);
        if (!read_exact_fd(fd, cand_buf_, static_cast<size_t>(to_read) * sizeof(int32_t))) {
            ::close(fd);
            set_err(err, "AdaptiveDraftVocab::load_ema_file: truncated v1 payload");
            return false;
        }
        ::close(fd);
        const int ch = load_ids(cand_buf_, to_read, out_updates, max_updates, seed_freq);
        if (ch < 0) {
            set_err(err, "AdaptiveDraftVocab::load_ema_file: load_ids failed");
            return false;
        }
        if (changed_out) *changed_out = ch;
        return true;
#else
        std::FILE* fp = std::fopen(path, "rb");
        if (!fp) {
            set_err(err, "AdaptiveDraftVocab::load_ema_file: failed to open file");
            return false;
        }
        uint8_t prefix[16] = {};
        if (std::fread(prefix, 1u, sizeof(prefix), fp) != sizeof(prefix)) {
            std::fclose(fp);
            set_err(err, "AdaptiveDraftVocab::load_ema_file: truncated header");
            return false;
        }
        if (std::memcmp(prefix, kEmaMagic, 8) == 0) {
            EmaFileHeader hdr{};
            std::memcpy(&hdr, prefix, sizeof(prefix));
            if (std::fread(reinterpret_cast<uint8_t*>(&hdr) + sizeof(prefix), 1u, sizeof(hdr) - sizeof(prefix), fp) !=
                sizeof(hdr) - sizeof(prefix)) {
                std::fclose(fp);
                set_err(err, "AdaptiveDraftVocab::load_ema_file: truncated Q4AVEMA2 header");
                return false;
            }
            if (hdr.version != kEmaVersion || hdr.vocab_size != static_cast<uint32_t>(vocab_)) {
                std::fclose(fp);
                set_err(err, "AdaptiveDraftVocab::load_ema_file: Q4AVEMA2 version/vocab mismatch");
                return false;
            }
            const size_t payload_bytes = static_cast<size_t>(vocab_) * sizeof(uint16_t);
            if (std::fread(merge_scratch_, 1u, payload_bytes, fp) != payload_bytes) {
                std::fclose(fp);
                set_err(err, "AdaptiveDraftVocab::load_ema_file: truncated Q4AVEMA2 payload");
                return false;
            }
            std::fclose(fp);
            if (fnv1a_64(merge_scratch_, payload_bytes) != hdr.payload_fnv1a64) {
                set_err(err, "AdaptiveDraftVocab::load_ema_file: Q4AVEMA2 checksum mismatch");
                return false;
            }
            std::memcpy(global_ema_, merge_scratch_, payload_bytes);
            loaded_generation_ = hdr.generation;
            total_observed_ = hdr.total_tokens;
            dirty_tokens_ = 0u;
            last_save_s_ = now_monotonic_s();
            const int ch = rebuild_slots_from_global_ema(out_updates, max_updates);
            if (changed_out) *changed_out = ch;
            return ch >= 0;
        }
        uint32_t v1_hdr[4] = {};
        std::memcpy(v1_hdr, prefix, sizeof(v1_hdr));
        if (v1_hdr[0] != kPersistMagic || v1_hdr[1] != kPersistVersion || v1_hdr[2] != static_cast<uint32_t>(vocab_)) {
            std::fclose(fp);
            set_err(err, "AdaptiveDraftVocab::load_ema_file: bad header");
            return false;
        }
        const int file_m = static_cast<int>(v1_hdr[3]);
        if (file_m <= 0 || file_m > kMaxActiveSlots) {
            std::fclose(fp);
            set_err(err, "AdaptiveDraftVocab::load_ema_file: bad active_slots");
            return false;
        }
        const int to_read = std::min(file_m, active_);
        if (std::fread(cand_buf_, sizeof(int32_t), static_cast<size_t>(to_read), fp) != static_cast<size_t>(to_read)) {
            std::fclose(fp);
            set_err(err, "AdaptiveDraftVocab::load_ema_file: truncated payload");
            return false;
        }
        std::fclose(fp);
        const int ch = load_ids(cand_buf_, to_read, out_updates, max_updates, seed_freq);
        if (changed_out) *changed_out = ch;
        return ch >= 0;
#endif
    }

    // Backward-compatible aliases (existing q4_mtp.cu callers automatically gain atomic Q4AVEMA2!).
    bool save_ids_file(const char* path, std::string* err = nullptr) const noexcept {
        return save_ema_file(path, err, /*skip_if_locked=*/false, nullptr);
    }

    bool load_ids_file(const char* path,
                       SlotUpdate* out_updates = nullptr,
                       int max_updates = 0,
                       int* changed_out = nullptr,
                       std::string* err = nullptr,
                       uint16_t seed_freq = 2u) noexcept {
        return load_ema_file(path, out_updates, max_updates, changed_out, err, seed_freq);
    }

    // ---- Read-only accessors & invariant verification ----

    bool initialized() const noexcept { return inited_; }
    int vocab_size() const noexcept { return vocab_; }
    int active_slots() const noexcept { return active_; }
    int pinned_slots() const noexcept { return pinned_; }
    size_t slab_bytes() const noexcept { return slab_bytes_; }
    uint64_t dirty_tokens() const noexcept { return dirty_tokens_; }
    uint64_t generation() const noexcept { return loaded_generation_; }

    const int32_t* slot_to_tok() const noexcept { return slot_to_tok_; }
    const int32_t* tok_to_slot() const noexcept { return tok_to_slot_; }
    const uint8_t* slot_pinned() const noexcept { return slot_pinned_; }
    const uint16_t* freq_table() const noexcept { return freq_; }
    const uint16_t* global_ema_table() const noexcept { return global_ema_; }
    const uint32_t* last_seen_table() const noexcept { return last_seen_; }

    bool is_active(int32_t tok) const noexcept {
        return inited_ && tok >= 0 && tok < vocab_ && tok_to_slot_[tok] >= 0;
    }
    int32_t slot_of(int32_t tok) const noexcept {
        return (inited_ && tok >= 0 && tok < vocab_) ? tok_to_slot_[tok] : -1;
    }
    bool is_pinned_slot(int slot) const noexcept {
        return inited_ && slot >= 0 && slot < active_ && slot_pinned_[slot] != 0u;
    }

    AdaptiveVocabStats stats() const noexcept {
        AdaptiveVocabStats st{};
        st.total_observed = total_observed_;
        st.aging_epochs = aging_epochs_;
        st.ema_decay_epochs = ema_decay_epochs_;
        st.total_promotions = total_promotions_;
        st.dirty_tokens = dirty_tokens_;
        st.generation = loaded_generation_;
        st.vocab_size = vocab_;
        st.active_slots = active_;
        st.pinned_slots = pinned_;
        return st;
    }

    // Full O(V + M) bijection & uniqueness invariant check (for unit tests / diagnostics).
    bool verify_invariants() const noexcept {
        if (!inited_ || vocab_ <= 0 || active_ <= 0 || pinned_ < 0 || pinned_ > active_) return false;
        int pinned_cnt = 0;
        for (int s = 0; s < active_; ++s) {
            const int32_t tok = slot_to_tok_[s];
            if (tok < 0 || tok >= vocab_) return false;
            if (tok_to_slot_[tok] != s) return false;
            if (slot_pinned_[s] != 0u) ++pinned_cnt;
        }
        if (pinned_cnt != pinned_) return false;
        int active_cnt = 0;
        for (int32_t tok = 0; tok < vocab_; ++tok) {
            const int32_t s = tok_to_slot_[tok];
            if (s == -1) continue;
            if (s < 0 || s >= active_) return false;
            if (slot_to_tok_[s] != tok) return false;
            ++active_cnt;
        }
        return active_cnt == active_;
    }

private:
    static constexpr size_t align64(size_t n) noexcept { return (n + 63u) & ~size_t(63u); }

    static double now_monotonic_s() noexcept {
        return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    static uint64_t fnv1a_64(const void* data, size_t bytes) noexcept {
        uint64_t h = 14695981039346656037ULL;
        const auto* p = static_cast<const uint8_t*>(data);
        for (size_t i = 0; i < bytes; ++i) {
            h ^= static_cast<uint64_t>(p[i]);
            h *= 1099511628211ULL;
        }
        return h;
    }

#ifndef _WIN32
    static bool read_exact_fd(int fd, void* dst, size_t bytes) noexcept {
        auto* p = static_cast<uint8_t*>(dst);
        size_t done = 0;
        while (done < bytes) {
            const ssize_t r = ::read(fd, p + done, bytes - done);
            if (r < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (r == 0) return false;
            done += static_cast<size_t>(r);
        }
        return true;
    }

    static bool writev_all_fd(int fd, const void* a, size_t na, const void* b, size_t nb) noexcept {
        const auto* pa = static_cast<const uint8_t*>(a);
        const auto* pb = static_cast<const uint8_t*>(b);
        size_t da = 0, db = 0;
        while (da < na || db < nb) {
            struct iovec iov[2];
            int cnt = 0;
            if (da < na) {
                iov[cnt].iov_base = const_cast<uint8_t*>(pa + da);
                iov[cnt].iov_len = na - da;
                ++cnt;
            }
            if (db < nb) {
                iov[cnt].iov_base = const_cast<uint8_t*>(pb + db);
                iov[cnt].iov_len = nb - db;
                ++cnt;
            }
            const ssize_t w = ::writev(fd, iov, cnt);
            if (w < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            size_t rem = static_cast<size_t>(w);
            if (da < na) {
                const size_t take_a = std::min(rem, na - da);
                da += take_a;
                rem -= take_a;
            }
            db += rem;
        }
        return true;
    }
#endif

    static void set_err(std::string* err, const char* msg) noexcept {
        if (!err) return;
        try {
            *err = msg;
        } catch (...) {
        }
    }

    void assign_initial_slot(int slot, int32_t tok, bool pin) noexcept {
        slot_to_tok_[slot] = tok;
        tok_to_slot_[tok] = slot;
        slot_pinned_[slot] = pin ? 1u : 0u;
    }

    // Two-tier combined priority rank (branch-free uint32_t):
    //   global_ema[v] (Q10.6 cross-session prior, 0..65535) + 256 * min(session_freq[v], 255)
    inline uint32_t combined_rank(int32_t tok) const noexcept {
        const uint32_t sf = freq_[tok] < 255u ? static_cast<uint32_t>(freq_[tok]) : 255u;
        return static_cast<uint32_t>(global_ema_[tok]) + (sf << 8);
    }

    inline bool is_eligible_candidate(int32_t id) const noexcept {
        if (freq_[id] >= min_promote_freq_) return true;
        const uint32_t ema_thresh = static_cast<uint32_t>(min_promote_freq_) * static_cast<uint32_t>(kEmaUnit);
        return static_cast<uint32_t>(global_ema_[id]) >= ema_thresh;
    }

    // Strict total order for candidate admission: higher combined rank wins, then fresher last_seen,
    // then lower BPE token ID.
    inline bool is_hotter_tok(int32_t a, int32_t b) const noexcept {
        const uint32_t ra = combined_rank(a), rb = combined_rank(b);
        if (ra != rb) return ra > rb;
        const uint32_t la = last_seen_[a], lb = last_seen_[b];
        if (la != lb) return la > lb;
        return a < b;
    }

    inline bool strictly_hotter_tok(int32_t cand, int32_t incumbent) const noexcept {
        const uint32_t rc = combined_rank(cand), ri = combined_rank(incumbent);
        if (rc != ri) return rc > ri;
        return last_seen_[cand] > last_seen_[incumbent];
    }

    inline bool is_colder_slot(int32_t sa, int32_t sb) const noexcept {
        const int32_t ta = slot_to_tok_[sa], tb = slot_to_tok_[sb];
        const uint32_t ra = combined_rank(ta), rb = combined_rank(tb);
        if (ra != rb) return ra < rb;
        const uint32_t la = last_seen_[ta], lb = last_seen_[tb];
        if (la != lb) return la < lb;
        return ta > tb;  // tie-break: evict higher token ID first so low-ID BPE tokens survive longest
    }

    // Rebuilds all unpinned slots from descending global_ema_[0..vocab-1], backfilling any remaining
    // slots with lowest unused BPE IDs. Zero heap allocations (uses slab evict_buf_ + cand_bitmap_).
    int rebuild_slots_from_global_ema(SlotUpdate* out_updates, int max_updates) noexcept {
        const int need_unpinned = active_ - pinned_;
        if (need_unpinned <= 0) return 0;

        for (int s = 0; s < active_; ++s) {
            if (slot_pinned_[s] != 0u) {
                const int32_t tok = slot_to_tok_[s];
                cand_bitmap_[static_cast<size_t>(tok) >> 6] |= uint64_t{1} << (static_cast<unsigned>(tok) & 63u);
            }
        }

        auto ema_hotter = [this](int32_t a, int32_t b) noexcept {
            const uint16_t ea = global_ema_[a], eb = global_ema_[b];
            if (ea != eb) return ea > eb;
            return a < b;
        };

        // Keep top `need_unpinned` non-pinned tokens with global_ema > 0 via min-heap in evict_buf_.
        int filled = 0;
        bool heap_mode = false;
        for (int32_t tok = 0; tok < vocab_; ++tok) {
            if (global_ema_[tok] == 0u) continue;
            const size_t w = static_cast<size_t>(tok) >> 6;
            const uint64_t mask = uint64_t{1} << (static_cast<unsigned>(tok) & 63u);
            if ((cand_bitmap_[w] & mask) != 0u) continue;  // pinned
            if (!heap_mode) {
                if (filled < need_unpinned) {
                    evict_buf_[filled++] = tok;
                } else {
                    std::make_heap(evict_buf_, evict_buf_ + filled, ema_hotter);
                    heap_mode = true;
                    if (ema_hotter(tok, evict_buf_[0])) {
                        std::pop_heap(evict_buf_, evict_buf_ + filled, ema_hotter);
                        evict_buf_[filled - 1] = tok;
                        std::push_heap(evict_buf_, evict_buf_ + filled, ema_hotter);
                    }
                }
            } else if (ema_hotter(tok, evict_buf_[0])) {
                std::pop_heap(evict_buf_, evict_buf_ + filled, ema_hotter);
                evict_buf_[filled - 1] = tok;
                std::push_heap(evict_buf_, evict_buf_ + filled, ema_hotter);
            }
        }

        std::sort(evict_buf_, evict_buf_ + filled, ema_hotter);
        for (int i = 0; i < filled; ++i) {
            const int32_t tok = evict_buf_[i];
            cand_bitmap_[static_cast<size_t>(tok) >> 6] |= uint64_t{1} << (static_cast<unsigned>(tok) & 63u);
        }
        // Backfill remaining unpinned slots with lowest unused BPE IDs.
        for (int32_t tok = 0; tok < vocab_ && filled < need_unpinned; ++tok) {
            const size_t w = static_cast<size_t>(tok) >> 6;
            const uint64_t mask = uint64_t{1} << (static_cast<unsigned>(tok) & 63u);
            if ((cand_bitmap_[w] & mask) != 0u) continue;
            cand_bitmap_[w] |= mask;
            evict_buf_[filled++] = tok;
        }

        // Clear bitmap cleanly.
        for (int s = 0; s < active_; ++s) {
            if (slot_pinned_[s] != 0u) {
                cand_bitmap_[static_cast<size_t>(slot_to_tok_[s]) >> 6] = 0u;
            }
        }
        for (int i = 0; i < filled; ++i) {
            cand_bitmap_[static_cast<size_t>(evict_buf_[i]) >> 6] = 0u;
        }

        int changed = 0;
        int idx = 0;
        for (int s = 0; s < active_; ++s) {
            if (slot_pinned_[s] != 0u) continue;
            const int32_t old_tok = slot_to_tok_[s];
            const int32_t new_tok = evict_buf_[idx++];
            if (old_tok != new_tok) {
                if (out_updates && changed < max_updates) {
                    out_updates[changed] = SlotUpdate{s, new_tok, old_tok};
                }
                ++changed;
            }
            if (old_tok >= 0 && old_tok < vocab_) tok_to_slot_[old_tok] = -1;
            slot_to_tok_[s] = new_tok;
        }
        for (int s = 0; s < active_; ++s) {
            tok_to_slot_[slot_to_tok_[s]] = s;
        }
        return changed;
    }

    int collect_evictable_slots() noexcept {
        int n_evict = 0;
        for (int s = 0; s < active_; ++s) {
            if (slot_pinned_[s] == 0u) evict_buf_[n_evict++] = s;
        }
        return n_evict;
    }

    int emit_best_pairs(int n_cand, int n_evict, int k_cap, SlotUpdate* out, bool apply) noexcept {
        const int k_lim = std::min(k_cap, std::min(n_cand, n_evict));
        if (k_lim <= 0) return 0;

        const auto hotter_cmp = [this](int32_t a, int32_t b) noexcept { return is_hotter_tok(a, b); };
        const auto colder_cmp = [this](int32_t a, int32_t b) noexcept { return is_colder_slot(a, b); };

        std::partial_sort(cand_buf_, cand_buf_ + k_lim, cand_buf_ + n_cand, hotter_cmp);

        // Fast path: untouched unpinned slots (freq == 0 && global_ema == 0 && last_seen == 0)
        // are strictly coldest; partition up to k_lim highest-ID zero slots to the front in O(n_evict).
        int zero_found = 0;
        int scan = n_evict - 1;
        while (scan >= zero_found && zero_found < k_lim) {
            const int32_t s = evict_buf_[scan];
            const int32_t t = slot_to_tok_[s];
            if (freq_[t] == 0u && global_ema_[t] == 0u && last_seen_[t] == 0u) {
                std::swap(evict_buf_[zero_found], evict_buf_[scan]);
                ++zero_found;
                --scan;
            } else {
                --scan;
            }
        }
        if (zero_found < k_lim) {
            std::partial_sort(evict_buf_ + zero_found, evict_buf_ + k_lim, evict_buf_ + n_evict, colder_cmp);
        }

        int emitted = 0;
        for (int i = 0; i < k_lim; ++i) {
            const int32_t cand = cand_buf_[i];
            const int32_t slot = evict_buf_[i];
            const int32_t old_tok = slot_to_tok_[slot];
            if (!strictly_hotter_tok(cand, old_tok)) break;
            out[emitted++] = SlotUpdate{slot, cand, old_tok};
        }

        if (apply && emitted > 0) {
            apply_updates(out, emitted);
        }
        return emitted;
    }

    void renormalize_clocks() noexcept {
        uint32_t max_c = 1u;
        for (int i = 0; i < vocab_; ++i) {
            const uint32_t v = last_seen_[i] >> 1;
            last_seen_[i] = v;
            if (v > max_c) max_c = v;
        }
        clock_ = max_c;
    }

    uint8_t* slab_ = nullptr;
    size_t slab_bytes_ = 0;
    bool slab_owned_ = false;
    bool inited_ = false;

    int vocab_ = 0;
    int active_ = 0;
    int pinned_ = 0;
    int aging_interval_ = 16384;
    uint16_t min_promote_freq_ = 1u;
    uint64_t model_sig_ = 0;
    uint64_t save_min_dirty_tokens_ = 4096;
    double save_min_interval_s_ = 300.0;
    uint64_t save_exit_min_dirty_tokens_ = 128;
    size_t bitmap_words_ = 0;

    uint16_t* freq_ = nullptr;
    uint16_t* global_ema_ = nullptr;
    uint16_t* merge_scratch_ = nullptr;
    uint32_t* last_seen_ = nullptr;
    int32_t* tok_to_slot_ = nullptr;
    int32_t* slot_to_tok_ = nullptr;
    uint8_t* slot_pinned_ = nullptr;
    uint64_t* cand_bitmap_ = nullptr;
    int32_t* cand_buf_ = nullptr;
    int32_t* evict_buf_ = nullptr;
    char* path_scratch_ = nullptr;

    uint32_t clock_ = 0;
    int since_aging_ = 0;
    int since_ema_decay_ = 0;
    uint64_t total_observed_ = 0;
    uint64_t aging_epochs_ = 0;
    uint64_t ema_decay_epochs_ = 0;
    uint64_t total_promotions_ = 0;
    mutable uint64_t dirty_tokens_ = 0;
    mutable uint64_t loaded_generation_ = 0;
    mutable double last_save_s_ = 0.0;
};

}  // namespace strata::q4lite
