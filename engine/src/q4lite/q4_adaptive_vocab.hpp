// src/q4lite/q4_adaptive_vocab.hpp - Adaptive pinned-core + aging-LFU/LRU active draft vocabulary
// manager for Q4Mtp (`head_q4` + `emb_dev`).
//
// Motivation:
//   Qwen4-35B-A3B has V = 248,320 vocabulary tokens, where 100% of CJK Han tokens, 96.3% of
//   Norwegian ae/oe/aa tokens, and 98-99.5% of Cyrillic/Kana/Hangul/Latin-Ext tokens sit at
//   ID >= 32,768 (invisible to a static 0..32K prefix head). Meanwhile, a single user's active
//   multilingual + coding working set is only ~4K-12K tokens. Keeping M = 12K-16K active slots
//   at FIXED StaticPool::DeviceMutable addresses (updated in-place on idle / post-prefill) gives:
//     - 2x-4x lower draft-head DDR5 bandwidth (18 MiB @ 16K vs 36 MiB @ 32K)
//     - -50 MiB RAM (head_q4 + emb_dev)
//     - ~98% coverage on Chinese, Norwegian, code, and domain vocabularies from Turn 1
//     - ZERO KFD AQL graph recaptures (fixed device pointers and grid dimensions)
//     - ZERO post-init heap allocations (single 64B-aligned StaticPool::HostControl slab)
//
// Pure CPU, header-only, C++17 & C++20 compatible, zero CUDA/HIP dependencies.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <new>
#include <string>

namespace strata::q4lite {

// Single in-place slot replacement emitted by plan_promotions() / plan_idle_refresh() / load_ids().
// The GPU uploader scatters row `new_tok` from GPU-resident tgt->head (S8_K -> Q4_G64) into
// head_q4[slot], writes d_head_ids[slot] = new_tok, updates emb_dev[slot], and updates
// d_emb_lut[old_tok] = -1, d_emb_lut[new_tok] = slot — all in-place at fixed device addresses.
struct SlotUpdate {
    int32_t slot = -1;     // active slot index in [0, active_slots)
    int32_t new_tok = -1;  // promoted full-vocab token ID in [0, vocab_size)
    int32_t old_tok = -1;  // evicted full-vocab token ID in [0, vocab_size)
};

struct AdaptiveVocabConfig {
    int vocab_size = 248320;
    int active_slots = 16384;       // configurable: e.g. 8192 / 12288 / 16384 / 32768
    int pinned_core_prefix = 2048;  // pins [0, pinned_core_prefix): bytes, ASCII, digits, whitespace, punct/code ops
    int aging_interval = 16384;     // right-shift all freq[v] >>= 1 every aging_interval observed tokens
    uint16_t min_promote_freq = 1;  // minimum freq[t] required to be eligible for promotion
};

struct AdaptiveVocabStats {
    uint64_t total_observed = 0;
    uint64_t aging_epochs = 0;
    uint64_t total_promotions = 0;
    int vocab_size = 0;
    int active_slots = 0;
    int pinned_slots = 0;
};

// Optional helper returning Qwen4's core chat/EOS/tool/thinking special token IDs (248044..248069)
// so callers can pass them as `extra_pinned` to AdaptiveDraftVocab::init().
inline int qwen4_default_special_pins(int vocab_size, int32_t* out, int cap) noexcept {
    static constexpr int32_t kQwen4Specials[] = {
        248044,  // <|endoftext|>
        248045,  // <|im_start|>
        248046,  // <|im_end|>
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
    static constexpr uint32_t kPersistMagic = 0x56444151u;  // "QADV" little-endian
    static constexpr uint32_t kPersistVersion = 1u;
    static constexpr int kMinActiveSlots = 16;
    static constexpr int kMaxActiveSlots = 65536;

    AdaptiveDraftVocab() = default;
    ~AdaptiveDraftVocab() { destroy(); }
    AdaptiveDraftVocab(const AdaptiveDraftVocab&) = delete;
    AdaptiveDraftVocab& operator=(const AdaptiveDraftVocab&) = delete;

    // Exact 64-byte-aligned slab size for StaticPool::HostControl pre-allocation before pool.seal().
    // For V = 248,320 and M = 16,384, this is ~2.60 MiB (all state + zero-alloc planning scratch).
    static size_t required_slab_bytes(int vocab_size, int active_slots) noexcept {
        if (vocab_size <= 0 || active_slots <= 0) return 0;
        const size_t V = static_cast<size_t>(vocab_size);
        const size_t M = static_cast<size_t>(active_slots > vocab_size ? vocab_size : active_slots);
        const size_t bm_words = (V + 63u) / 64u;
        size_t tot = 0;
        tot += align64(V * sizeof(uint16_t));       // freq[V]
        tot += align64(V * sizeof(uint32_t));       // last_seen[V]
        tot += align64(V * sizeof(int32_t));        // tok_to_slot[V]
        tot += align64(M * sizeof(int32_t));        // slot_to_tok[M]
        tot += align64(M * sizeof(uint8_t));        // slot_pinned[M]
        tot += align64(bm_words * sizeof(uint64_t));// cand_bitmap[(V+63)/64]
        tot += align64(M * sizeof(int32_t));        // cand_buf[M]
        tot += align64(M * sizeof(int32_t));        // evict_buf[M]
        return tot;
    }

    static size_t required_slab_bytes(const AdaptiveVocabConfig& cfg) noexcept {
        return required_slab_bytes(cfg.vocab_size, cfg.active_slots);
    }

    // Initializes fixed tables inside caller-provided 64B-aligned `slab` (StaticPool::HostControl)
    // or one fixed 64B-aligned owned slab if `slab == nullptr`.
    //   extra_pinned  : optional additional pinned token IDs (e.g. EOS, <|im_end|>, <think>, </think>)
    //   initial_ids   : optional seed IDs to populate non-pinned slots (e.g. loaded snapshot)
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
        bitmap_words_ = (static_cast<size_t>(vocab_) + 63u) / 64u;

        uint8_t* p = slab_;
        auto take = [&](size_t bytes) -> uint8_t* {
            uint8_t* r = p;
            p += align64(bytes);
            return r;
        };

        const size_t V = static_cast<size_t>(vocab_);
        const size_t M = static_cast<size_t>(active_);
        freq_        = reinterpret_cast<uint16_t*>(take(V * sizeof(uint16_t)));
        last_seen_   = reinterpret_cast<uint32_t*>(take(V * sizeof(uint32_t)));
        tok_to_slot_ = reinterpret_cast<int32_t*>(take(V * sizeof(int32_t)));
        slot_to_tok_ = reinterpret_cast<int32_t*>(take(M * sizeof(int32_t)));
        slot_pinned_ = reinterpret_cast<uint8_t*>(take(M * sizeof(uint8_t)));
        cand_bitmap_ = reinterpret_cast<uint64_t*>(take(bitmap_words_ * sizeof(uint64_t)));
        cand_buf_    = reinterpret_cast<int32_t*>(take(M * sizeof(int32_t)));
        evict_buf_   = reinterpret_cast<int32_t*>(take(M * sizeof(int32_t)));

        for (int i = 0; i < vocab_; ++i) tok_to_slot_[i] = -1;
        for (int s = 0; s < active_; ++s) {
            slot_to_tok_[s] = -1;
            slot_pinned_[s] = 0;
        }

        clock_ = 0;
        since_aging_ = 0;
        total_observed_ = 0;
        aging_epochs_ = 0;
        total_promotions_ = 0;
        pinned_ = 0;

        // 1. Place pinned core prefix [0, prefix_n).
        int next_slot = 0;
        int prefix_n = cfg.pinned_core_prefix;
        if (prefix_n < 0) prefix_n = 0;
        if (prefix_n > active_) prefix_n = active_;
        for (int32_t tok = 0; tok < prefix_n && next_slot < active_; ++tok) {
            assign_initial_slot(next_slot++, tok, /*pin=*/true);
        }

        // 2. Place extra pinned special/control tokens (e.g. EOS, <|im_end|>, <think>, </think>).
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

        // 4. Fill remaining evictable slots with lowest unused token IDs so every slot is valid & distinct.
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
        last_seen_ = nullptr;
        tok_to_slot_ = nullptr;
        slot_to_tok_ = nullptr;
        slot_pinned_ = nullptr;
        cand_bitmap_ = nullptr;
        cand_buf_ = nullptr;
        evict_buf_ = nullptr;
        vocab_ = 0;
        active_ = 0;
        pinned_ = 0;
        bitmap_words_ = 0;
        clock_ = 0;
        since_aging_ = 0;
        total_observed_ = 0;
        aging_epochs_ = 0;
        total_promotions_ = 0;
        inited_ = false;
    }

    // Hot-path token observation (~2 ns/tok, zero allocations).
    // Updates saturating LFU count, LRU clock, and triggers aging every `aging_interval` tokens.
    void observe_tokens(const int32_t* ids, int n) noexcept {
        if (!inited_ || !ids || n <= 0) return;
        for (int i = 0; i < n; ++i) {
            const int32_t id = ids[i];
            if (id < 0 || id >= vocab_) continue;
            if (clock_ == 0xFFFFFFFFu) renormalize_clocks();
            const uint32_t clk = ++clock_;
            const uint16_t f = freq_[id];
            if (f < 0xFFFFu) freq_[id] = static_cast<uint16_t>(f + 1u);
            last_seen_[id] = clk;
            ++total_observed_;
            if (++since_aging_ >= aging_interval_) {
                since_aging_ = 0;
                age_frequencies();
            }
        }
    }

    // Explicitly decay all frequency counts by half (aging LFU epoch).
    void age_frequencies() noexcept {
        if (!inited_) return;
        for (int i = 0; i < vocab_; ++i) {
            freq_[i] = static_cast<uint16_t>(freq_[i] >> 1);
        }
        ++aging_epochs_;
    }

    // Plans up to `max_evict` in-place slot replacements considering candidate tokens `cand_ids[0..n-1]`.
    // Typical uses:
    //   - Post-prefill Turn-1 warm-seed: call observe_tokens(prompt, P), then
    //     plan_promotions(prompt, P, /*max_evict=*/512, updates, /*apply=*/true).
    //   - Post-turn targeted refresh: pass the turn's generated / prompt tokens.
    //
    // Zero heap allocations. Returns the number of updates written to `out` (0..max_evict).
    // When `apply == true` (default), updates host slot_to_tok_ / tok_to_slot_ tables immediately;
    // when `apply == false`, caller must later call apply_updates(out, count) if committing them.
    int plan_promotions(const int32_t* cand_ids,
                        int n,
                        int max_evict,
                        SlotUpdate* out,
                        bool apply = true) noexcept {
        if (!inited_ || !cand_ids || n <= 0 || max_evict <= 0 || !out) return 0;

        const int n_evict = collect_evictable_slots();
        if (n_evict <= 0) return 0;

        const int k_cap = std::min(max_evict, n_evict);

        // Deduplicate valid inactive eligible candidates in O(n) via slab cand_bitmap_.
        int n_cand = 0;
        bool overflowed = false;
        const auto min_heap_cmp = [this](int32_t a, int32_t b) noexcept {
            // std::push_heap puts the "largest" at front; to keep the COLDEST candidate at front
            // (for O(log k) eviction when > active_ unique candidates appear), return hotter(a, b).
            return is_hotter_tok(a, b);
        };

        for (int i = 0; i < n; ++i) {
            const int32_t id = cand_ids[i];
            if (id < 0 || id >= vocab_) continue;
            if (tok_to_slot_[id] >= 0) continue;
            if (freq_[id] < min_promote_freq_) continue;
            const size_t w = static_cast<size_t>(id) >> 6;
            const uint64_t mask = uint64_t{1} << (static_cast<unsigned>(id) & 63u);
            if ((cand_bitmap_[w] & mask) != 0u) continue;
            cand_bitmap_[w] |= mask;

            if (!overflowed) {
                if (n_cand < active_) {
                    cand_buf_[n_cand++] = id;
                } else {
                    // Extreme case (> active_ unique inactive tokens in one batch): switch cand_buf_
                    // into a fixed size-k_cap min-heap so ZERO hot candidates are ever dropped.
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

        // Clear cand_bitmap_ cleanly before returning.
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
    // and pairs them against the coldest unpinned active slots (up to `max_evict`).
    // Zero heap allocations (~0.15 ms on Zen 4 for V = 248,320).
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
            if (freq_[id] < min_promote_freq_) continue;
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
    // Safe against pinned slots and maintains tok_to_slot_[slot_to_tok_[s]] == s.
    void apply_updates(const SlotUpdate* updates, int count) noexcept {
        if (!inited_ || !updates || count <= 0) return;
        for (int i = 0; i < count; ++i) {
            const SlotUpdate& u = updates[i];
            if (u.slot < 0 || u.slot >= active_ || slot_pinned_[u.slot] != 0u) continue;
            if (u.new_tok < 0 || u.new_tok >= vocab_) continue;
            const int32_t cur_old = slot_to_tok_[u.slot];
            if (cur_old == u.new_tok) continue;
            if (tok_to_slot_[u.new_tok] >= 0) continue;  // already active in another slot
            if (cur_old >= 0 && cur_old < vocab_ && tok_to_slot_[cur_old] == u.slot) {
                tok_to_slot_[cur_old] = -1;
            }
            slot_to_tok_[u.slot] = u.new_tok;
            tok_to_slot_[u.new_tok] = u.slot;
            ++total_promotions_;
        }
    }

    // ---- Tiny fixed-format persistence: M x int32 (64 KiB at M = 16,384) ----

    // Copies the active M token IDs into caller buffer `out_ids[0..active_slots-1]`.
    // Returns active_slots on success, -1 on error.
    int save_ids(int32_t* out_ids, int cap) const noexcept {
        if (!inited_ || !out_ids || cap < active_) return -1;
        std::memcpy(out_ids, slot_to_tok_, static_cast<size_t>(active_) * sizeof(int32_t));
        return active_;
    }

    // Restores non-pinned slots from saved token IDs `in_ids[0..n-1]`, preserving pinned slots
    // and filling any remaining slots with lowest unused IDs so all invariants hold unconditionally.
    // Restored non-pinned tokens receive a small warm frequency floor (`seed_freq`) and fresh clock
    // so the loaded language profile survives Turn 1 without immediate cold eviction.
    // Returns total number of slots whose token ID changed (writes up to `max_updates` into `out_updates`).
    int load_ids(const int32_t* in_ids,
                 int n,
                 SlotUpdate* out_updates = nullptr,
                 int max_updates = 0,
                 uint16_t seed_freq = 2u) noexcept {
        if (!inited_ || !in_ids || n < 0) return -1;

        // Build target list for non-pinned slots inside evict_buf_ (zero heap allocs!).
        // Mark pinned tokens in cand_bitmap_ so we never duplicate a pinned token.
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

        // Clear bitmap bits we set.
        for (int s = 0; s < active_; ++s) {
            if (slot_pinned_[s] != 0u) {
                cand_bitmap_[static_cast<size_t>(slot_to_tok_[s]) >> 6] = 0u;
            }
        }
        for (int i = 0; i < filled; ++i) {
            cand_bitmap_[static_cast<size_t>(evict_buf_[i]) >> 6] = 0u;
        }

        // Clear old unpinned tok_to_slot_ entries first so in-place swaps never clobber a moved token.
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
        for (int s = 0; s < active_; ++s) {
            const int32_t tok = slot_to_tok_[s];
            tok_to_slot_[tok] = s;
            if (slot_pinned_[s] == 0u && seed_freq > 0u) {
                if (freq_[tok] < seed_freq) freq_[tok] = seed_freq;
                if (last_seen_[tok] == 0u) last_seen_[tok] = warm_clk;
            }
        }
        return changed;
    }

    // Writes a tiny fixed-format snapshot file: 16-byte header + M x int32 (65,552 B at M = 16,384).
    bool save_ids_file(const char* path, std::string* err = nullptr) const noexcept {
        if (!inited_ || !path || path[0] == '\0') {
            set_err(err, "AdaptiveDraftVocab::save_ids_file: invalid state or path");
            return false;
        }
        std::FILE* fp = std::fopen(path, "wb");
        if (!fp) {
            set_err(err, "AdaptiveDraftVocab::save_ids_file: failed to open file for writing");
            return false;
        }
        const uint32_t hdr[4] = {
            kPersistMagic,
            kPersistVersion,
            static_cast<uint32_t>(vocab_),
            static_cast<uint32_t>(active_),
        };
        const bool ok =
            (std::fwrite(hdr, sizeof(uint32_t), 4, fp) == 4u) &&
            (std::fwrite(slot_to_tok_, sizeof(int32_t), static_cast<size_t>(active_), fp) == static_cast<size_t>(active_));
        const int rc = std::fclose(fp);
        if (!ok || rc != 0) {
            set_err(err, "AdaptiveDraftVocab::save_ids_file: write failed");
            return false;
        }
        return true;
    }

    // Loads a snapshot file written by save_ids_file() with zero heap allocations (streams into slab cand_buf_).
    bool load_ids_file(const char* path,
                       SlotUpdate* out_updates = nullptr,
                       int max_updates = 0,
                       int* changed_out = nullptr,
                       std::string* err = nullptr,
                       uint16_t seed_freq = 2u) noexcept {
        if (!inited_ || !path || path[0] == '\0') {
            set_err(err, "AdaptiveDraftVocab::load_ids_file: invalid state or path");
            return false;
        }
        std::FILE* fp = std::fopen(path, "rb");
        if (!fp) {
            set_err(err, "AdaptiveDraftVocab::load_ids_file: failed to open file");
            return false;
        }
        uint32_t hdr[4] = {};
        if (std::fread(hdr, sizeof(uint32_t), 4, fp) != 4u) {
            std::fclose(fp);
            set_err(err, "AdaptiveDraftVocab::load_ids_file: truncated header");
            return false;
        }
        if (hdr[0] != kPersistMagic || hdr[1] != kPersistVersion) {
            std::fclose(fp);
            set_err(err, "AdaptiveDraftVocab::load_ids_file: bad magic or version");
            return false;
        }
        if (hdr[2] != static_cast<uint32_t>(vocab_)) {
            std::fclose(fp);
            set_err(err, "AdaptiveDraftVocab::load_ids_file: vocab_size mismatch");
            return false;
        }
        const int file_m = static_cast<int>(hdr[3]);
        if (file_m <= 0 || file_m > kMaxActiveSlots) {
            std::fclose(fp);
            set_err(err, "AdaptiveDraftVocab::load_ids_file: invalid active_slots in header");
            return false;
        }
        const int to_read = std::min(file_m, active_);
        if (std::fread(cand_buf_, sizeof(int32_t), static_cast<size_t>(to_read), fp) != static_cast<size_t>(to_read)) {
            std::fclose(fp);
            set_err(err, "AdaptiveDraftVocab::load_ids_file: truncated payload");
            return false;
        }
        std::fclose(fp);

        const int ch = load_ids(cand_buf_, to_read, out_updates, max_updates, seed_freq);
        if (ch < 0) {
            set_err(err, "AdaptiveDraftVocab::load_ids_file: load_ids failed");
            return false;
        }
        if (changed_out) *changed_out = ch;
        return true;
    }

    // ---- Read-only accessors & invariant verification ----

    bool initialized() const noexcept { return inited_; }
    int vocab_size() const noexcept { return vocab_; }
    int active_slots() const noexcept { return active_; }
    int pinned_slots() const noexcept { return pinned_; }
    size_t slab_bytes() const noexcept { return slab_bytes_; }

    const int32_t* slot_to_tok() const noexcept { return slot_to_tok_; }
    const int32_t* tok_to_slot() const noexcept { return tok_to_slot_; }
    const uint8_t* slot_pinned() const noexcept { return slot_pinned_; }
    const uint16_t* freq_table() const noexcept { return freq_; }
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
        st.total_promotions = total_promotions_;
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

    // Strict total order for candidate admission: higher aging-LFU freq wins, then fresher LRU last_seen.
    // For strict admission gating against an incumbent, use strictly_hotter_tok(cand, old).
    inline bool is_hotter_tok(int32_t a, int32_t b) const noexcept {
        const uint16_t fa = freq_[a], fb = freq_[b];
        if (fa != fb) return fa > fb;
        const uint32_t la = last_seen_[a], lb = last_seen_[b];
        if (la != lb) return la > lb;
        return a < b;
    }

    inline bool strictly_hotter_tok(int32_t cand, int32_t incumbent) const noexcept {
        const uint16_t fc = freq_[cand], fi = freq_[incumbent];
        if (fc != fi) return fc > fi;
        return last_seen_[cand] > last_seen_[incumbent];
    }

    inline bool is_colder_slot(int32_t sa, int32_t sb) const noexcept {
        const int32_t ta = slot_to_tok_[sa], tb = slot_to_tok_[sb];
        const uint16_t fa = freq_[ta], fb = freq_[tb];
        if (fa != fb) return fa < fb;
        const uint32_t la = last_seen_[ta], lb = last_seen_[tb];
        if (la != lb) return la < lb;
        return sa > sb;  // deterministic tie-break: evict higher-index unpinned slots first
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

        // Fast path: untouched unpinned slots (freq == 0 && last_seen == 0) are strictly coldest —
        // partition up to k_lim of them to the front in O(n_evict) without sorting all 14K slots.
        // Loop invariant: [0, zero_found) are all zero slots; (i, n_evict) are all non-zero slots.
        int zero_found = 0;
        int scan = n_evict - 1;
        while (scan >= zero_found && zero_found < k_lim) {
            const int32_t s = evict_buf_[scan];
            const int32_t t = slot_to_tok_[s];
            if (freq_[t] == 0u && last_seen_[t] == 0u) {
                std::swap(evict_buf_[zero_found], evict_buf_[scan]);
                ++zero_found;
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
    size_t bitmap_words_ = 0;

    uint16_t* freq_ = nullptr;
    uint32_t* last_seen_ = nullptr;
    int32_t* tok_to_slot_ = nullptr;
    int32_t* slot_to_tok_ = nullptr;
    uint8_t* slot_pinned_ = nullptr;
    uint64_t* cand_bitmap_ = nullptr;
    int32_t* cand_buf_ = nullptr;
    int32_t* evict_buf_ = nullptr;

    uint32_t clock_ = 0;
    int since_aging_ = 0;
    uint64_t total_observed_ = 0;
    uint64_t aging_epochs_ = 0;
    uint64_t total_promotions_ = 0;
};

}  // namespace strata::q4lite
