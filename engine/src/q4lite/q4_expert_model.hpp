// src/q4lite/q4_expert_model.hpp - Zero-untracked-alloc predictive model of marginal new MoE experts
// (ΔE_new across 40 layers, max 320/tok) and exact Compact-v3 bytes (ΔB_new MB) for Qwen4-35B-A3B
// speculative verify windows and branching draft trees up to M=16.
//
// Pure CPU, header-only, zero CUDA/HIP dependencies (safe for pure-CPU unit tests linking only q4_core).
// Plugs directly into q4_spec_policy.hpp (DynamicMtpPolicy) with automatic 4-tier graceful fallback:
//   - TierC_Full_Lazy (19 feats): Sec 2 embed_lookahead_L0_L5_s8k + online GPU ridx ring/TokExpCache
//   - TierB_Lazy      (13 feats): Sec 2 embed_lookahead_L0_L5_s8k only (zero GPU ridx readback!)
//   - TierC0_RidxOnly (11 feats): online GPU ridx ring/TokExpCache only (checkpoints without Sec 2)
//   - TierA_ZeroDep   ( 7 feats): depth + tree topology + in-window repeat + freq rank (always available)
//
// Memory discipline: all storage lives inside ONE caller-provided StaticPool::HostControl slab (via
// required_slab_bytes + init(..., slab, slab_bytes)) or ONE fixed startup allocation when slab == nullptr.
// Zero dynamic memory allocations ever occur during prediction, window updates, or commit hooks.
#pragma once

#include "q4/storage_io.hpp"
#include "strata/q4lite/q4_file.hpp"
#include "strata/quant/sk_codecs.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <string>

namespace strata::q4lite {

// Fixed stack accumulator (~1.6 KiB) for incremental O(1) candidate scoring during N<=16 tree expansion.
struct ExpertWindowState {
    static constexpr int kMaxNodes = 16;
    static constexpr int kLayers = 40;
    static constexpr int kLookaheadLayers = 6;

    int n = 0;
    int32_t tok_ids[kMaxNodes] = {};
    int8_t parent[kMaxNodes] = {};
    int8_t depth[kMaxNodes] = {};

    // Cumulative L0..L5 Section 2 lookahead expert bitmask of nodes currently in the window.
    uint64_t la6_mask[kLookaheadLayers][4] = {};
    int la_hits = 0;

    // Cumulative 40-layer cached expert bitmask of nodes present in TokExpCache (for TierC).
    uint64_t tc_mask[kLayers][4] = {};
    int tc_hits = 0;

    void clear() noexcept {
        n = 0;
        la_hits = 0;
        tc_hits = 0;
        std::memset(la6_mask, 0, sizeof(la6_mask));
        std::memset(tc_mask, 0, sizeof(tc_mask));
    }
};

enum class ExpertModelTier : uint8_t {
    TierA_ZeroDep = 0,     // Depth + tree topology + in-window repeat + rank64k (7 feats)
    TierC0_RidxOnly = 1,   // TierA + online ridx ring & TokExpCache, no Sec 2 (11 feats)
    TierB_Lazy = 2,        // TierA + Sec 2 embed_lookahead_L0_L5_s8k lazy cache (13 feats, 0 GPU readback)
    TierC_Full_Lazy = 3,   // Full: Sec 2 lazy cache + online ridx ring & TokExpCache (19 feats)
};

struct ExpertCostModelConfig {
    int vocab_size = 0;               // 0 = auto from Q4File::cfg().V (falls back to 248320 if f == nullptr)
    bool load_sec2_lookahead = true;  // load 3.07 MiB Section 2 embed_lookahead_L0_L5_s8k if present
    int max_cold_misses_per_window = 0;  // 0 = unlimited; >0 caps cold ~383us Sec2 miss computes per begin_window()
};

class ExpertCostModel {
public:
    static constexpr int kLayers = 40;
    static constexpr int kExperts = 256;
    static constexpr int kTopK = 8;
    static constexpr int kExpertsPerTok = kLayers * kTopK;  // 320
    static constexpr int kLookaheadLayers = 6;
    static constexpr int kDim = 2048;
    static constexpr int kMaxWindow = 16;
    static constexpr size_t kEmbRowBytes = (kDim / 256) * 262;  // 2096 B (S8_K)
    static constexpr size_t kLaMatrixBytes = static_cast<size_t>(kLookaheadLayers) * kExperts * kEmbRowBytes;  // 3,219,456 B

    // Empirical sibling-to-sequential marginal expert ratios measured on Qwen4-35B-A3B (251 splits, 95 50/50):
    static constexpr float kSiblingRatioAll = 0.81f;
    static constexpr float kSiblingRatio5050 = 0.74f;
    static constexpr float kSubtreeCousinRatio = 0.72f;

    // Smooth domain-agnostic sequential prior curve μ(n) for current window size n in 1..15 (40L experts):
    // matches empirical curve [190.4, 160.0, 141.6, 127.4, 114.4, ..., 62.6].
    static inline float prior_seq_delta_experts(int current_window_n) noexcept {
        if (current_window_n <= 0) return static_cast<float>(kExpertsPerTok);
        const int n = current_window_n < 15 ? current_window_n : 15;
        return 190.0f * std::pow(1.0f + 0.22f * static_cast<float>(n - 1), -0.78f);
    }

    // Converts predicted marginal new experts (40L) to exact Compact-v3 raw DRAM megabytes (r = 0.9922).
    static inline float delta_experts_to_mb(float delta_experts, int current_window_n) noexcept {
        const int n = current_window_n < 1 ? 1 : (current_window_n > 15 ? 15 : current_window_n);
        return delta_experts * (1.292f - 0.0024f * static_cast<float>(n));
    }

    using Config = ExpertCostModelConfig;

    ExpertCostModel() = default;
    ~ExpertCostModel() { destroy(); }
    ExpertCostModel(const ExpertCostModel&) = delete;
    ExpertCostModel& operator=(const ExpertCostModel&) = delete;

    // Exact 64-byte-aligned slab bytes required for init(). Pass `f` to include Section 2 lookahead size
    // if present in the checkpoint. Caller can allocate this exact size from StaticPool::HostControl
    // before pool.seal() so untracked_allocs stays strictly 0.
    static size_t required_slab_bytes(const Q4File* f = nullptr, const Config& cfg = Config{}) noexcept {
        const int V = resolve_vocab(f, cfg);
        const bool has_la = cfg.load_sec2_lookahead && has_sec2_lookahead(f);
        size_t tot = 0;
        tot += align64(static_cast<size_t>(V) * sizeof(uint16_t));       // rank64k LUT (~485 KiB)
        tot += align64(sizeof(LaCacheSlot) * kLaCacheSlots);             // 4096 x 64 B = 256 KiB
        tot += align64(sizeof(TokExpSlot) * kTokExpSlots);               // 256 x 328 B = 84 KiB
        tot += align64(sizeof(RingState));                               // 16 x 320 B ring + EMA (~5.5 KiB)
        tot += align64(sizeof(MissScratch));                             // 1-token lazy compute scratch (~21 KiB)
        if (has_la) tot += align64(kLaMatrixBytes);                      // 3.07 MiB S8_K lookahead matrix
        return tot;
    }

    // Initializes fixed tables and (when available) loads Section 2 top64k_screen_ids_i32,
    // sq.expert_profile_strp, and embed_lookahead_L0_L5_s8k.
    //   f          : opened target Q4File (optional; nullptr -> TierA / TierC0 fallback).
    //                Lifetime: `f` must outlive ExpertCostModel if both `embed_disk` and `h_embed` are nullptr
    //                (fallback pread path on cold la_cache misses).
    //   embed_disk : optional pointer to GpuModel::embed_disk (must outlive ExpertCostModel if non-null)
    //   h_embed    : optional host pinned S8_K embed_tokens pointer (must outlive ExpertCostModel if non-null)
    //   slab       : optional caller-provided 64B-aligned buffer (e.g. StaticPool::HostControl);
    //                if nullptr, allocates one fixed 64B-aligned buffer owned by this instance.
    bool init(const Q4File* f,
              EmbedDiskStore* embed_disk,
              const uint8_t* h_embed,
              const Config& cfg,
              std::string& err,
              void* slab = nullptr,
              size_t slab_bytes = 0) {
        destroy();
        vocab_ = resolve_vocab(f, cfg);
        max_cold_misses_per_window_ = cfg.max_cold_misses_per_window;
        round_cold_misses_ = 0;
        file_ = f;
        embed_disk_ = embed_disk;
        h_embed_ = h_embed;
        embed_file_off_ = 0;
        has_embed_file_off_ = false;

        const bool want_la = cfg.load_sec2_lookahead && has_sec2_lookahead(f);
        Config eff_cfg = cfg;
        eff_cfg.vocab_size = vocab_;
        eff_cfg.load_sec2_lookahead = want_la;
        const size_t need = required_slab_bytes(f, eff_cfg);

        if (slab != nullptr) {
            if (slab_bytes < need) {
                err = "ExpertCostModel::init: slab too small (" + std::to_string(slab_bytes) + " < " + std::to_string(need) + ")";
                return false;
            }
            slab_ = static_cast<uint8_t*>(slab);
            slab_owned_ = false;
        } else {
            slab_ = static_cast<uint8_t*>(::operator new(need, std::align_val_t{64}, std::nothrow));
            if (!slab_) {
                err = "ExpertCostModel::init: failed to allocate " + std::to_string(need) + " B slab";
                return false;
            }
            slab_owned_ = true;
        }
        slab_bytes_ = need;
        std::memset(slab_, 0, need);

        uint8_t* p = slab_;
        auto take = [&](size_t bytes) -> uint8_t* {
            uint8_t* r = p;
            p += align64(bytes);
            return r;
        };

        rank_lut_ = reinterpret_cast<uint16_t*>(take(static_cast<size_t>(vocab_) * sizeof(uint16_t)));
        la_cache_ = reinterpret_cast<LaCacheSlot*>(take(sizeof(LaCacheSlot) * kLaCacheSlots));
        tok_cache_ = reinterpret_cast<TokExpSlot*>(take(sizeof(TokExpSlot) * kTokExpSlots));
        ring_ = reinterpret_cast<RingState*>(take(sizeof(RingState)));
        scratch_ = reinterpret_cast<MissScratch*>(take(sizeof(MissScratch)));
        la_mat_ = want_la ? take(kLaMatrixBytes) : nullptr;

        for (int i = 0; i < vocab_; ++i) rank_lut_[i] = 65535u;
        clear_la_cache();
        reset_sequence();

        // Default uniform STRP hotness prior in case sq.expert_profile_strp is absent.
        for (int il = 0; il < kLookaheadLayers; ++il)
            for (int e = 0; e < kExperts; ++e) strp_l05_phit_[il][e] = 8.0f / 256.0f;

        if (!f) {
            inited_ = true;
            return true;
        }

        // Load top64k_screen_ids_i32 -> rank_lut_ (no temporary large allocations: streamed in 4K chunks).
        if (const TensorInfo* ti = f->man().find2("top64k_screen_ids_i32")) {
            uint64_t off = 0;
            if (f->tensor_file_offset(*ti, 2, off, err)) {
                const uint64_t n_ids = ti->bytes / 4;
                int32_t buf[1024];
                for (uint64_t done = 0; done < n_ids; done += 1024) {
                    const size_t cnt = static_cast<size_t>(std::min<uint64_t>(1024, n_ids - done));
                    if (!f->reader().read_at(off + done * 4, buf, cnt * 4, err)) { err.clear(); break; }
                    for (size_t j = 0; j < cnt; ++j) {
                        const int32_t tid = buf[j];
                        if (tid >= 0 && tid < vocab_ && rank_lut_[tid] == 65535u) {
                            const uint64_t r = done + j;
                            rank_lut_[tid] = static_cast<uint16_t>(r < 65535u ? r : 65534u);
                        }
                    }
                }
            } else {
                err.clear();
            }
        }

        // Load sq.expert_profile_strp -> strp_l05_phit_[0..5][0..255] (streamed in 4 KiB stack chunks).
        if (const TensorInfo* ts = f->man().find("sq.expert_profile_strp")) {
            uint64_t off = 0;
            if (f->tensor_file_offset(*ts, 1, off, err) && ts->bytes >= 8) {
                uint8_t hdr[8];
                if (f->reader().read_at(off, hdr, 8, err)) {
                    uint32_t nrec = 0;
                    std::memcpy(&nrec, hdr + 4, 4);
                    uint8_t rbuf[256 * 16];
                    for (uint32_t done = 0; done < nrec; done += 256) {
                        const uint32_t cnt = std::min<uint32_t>(256, nrec - done);
                        if (!f->reader().read_at(off + 8 + static_cast<uint64_t>(done) * 16, rbuf, cnt * 16, err)) {
                            err.clear();
                            break;
                        }
                        for (uint32_t j = 0; j < cnt; ++j) {
                            uint16_t il = 0, eid = 0;
                            float ph = 0.0f;
                            std::memcpy(&il, rbuf + j * 16, 2);
                            std::memcpy(&eid, rbuf + j * 16 + 2, 2);
                            std::memcpy(&ph, rbuf + j * 16 + 4, 4);
                            if (il < kLookaheadLayers && eid < kExperts) strp_l05_phit_[il][eid] = ph;
                        }
                    }
                } else {
                    err.clear();
                }
            } else {
                err.clear();
            }
        }

        // Resolve embed_tokens file offset as fallback reader if neither embed_disk_ nor h_embed_ is supplied.
        if (const TensorInfo* te = f->man().find("model.language_model.embed_tokens.weight")) {
            if (te->bytes == static_cast<uint64_t>(vocab_) * kEmbRowBytes &&
                f->tensor_file_offset(*te, 1, embed_file_off_, err)) {
                has_embed_file_off_ = true;
            } else {
                err.clear();
            }
        }

        // Load Section 2 embed_lookahead_L0_L5_s8k directly into pre-allocated slab (3.07 MiB).
        if (want_la && la_mat_) {
            const TensorInfo* tla = f->man().find2("embed_lookahead_L0_L5_s8k");
            if (tla && tla->bytes == kLaMatrixBytes && f->read_tensor(*tla, 2, la_mat_, err)) {
                has_sec2_la_ = (embed_disk_ != nullptr || h_embed_ != nullptr || has_embed_file_off_);
            } else {
                err.clear();
                has_sec2_la_ = false;
            }
        }

        inited_ = true;
        return true;
    }

    void destroy() noexcept {
        if (slab_owned_ && slab_) {
            ::operator delete(slab_, std::align_val_t{64});
        }
        slab_ = nullptr;
        slab_bytes_ = 0;
        slab_owned_ = false;
        rank_lut_ = nullptr;
        la_cache_ = nullptr;
        tok_cache_ = nullptr;
        ring_ = nullptr;
        scratch_ = nullptr;
        la_mat_ = nullptr;
        file_ = nullptr;
        embed_disk_ = nullptr;
        h_embed_ = nullptr;
        has_sec2_la_ = false;
        inited_ = false;
        max_cold_misses_per_window_ = 0;
        round_cold_misses_ = 0;
        pending_la_n_ = 0;
        defer_cold_misses_ = false;
    }

    // Detaches the Q4File pointer once embed_disk or h_embed covers all cold misses so Q4File can be closed before seal().
    void detach_file() noexcept {
        file_ = nullptr;
        has_embed_file_off_ = false;
    }

    // Resets per-sequence online routing history (call on new request / slot reset).
    // Preserves static Section 2 weights and sequence-independent token lookahead cache.
    void reset_sequence() noexcept {
        if (ring_) {
            ring_->count = 0;
            ring_->head = 0;
            ring_->ema_rat = 1.0f;
            ring_->ema_1 = 0.59f;
            ring_->has_prev = false;
        }
        if (tok_cache_) {
            for (int i = 0; i < kTokExpSlots; ++i) {
                tok_cache_[i].tok_id = -1;
                tok_cache_[i].stamp = 0;
            }
            tok_stamp_ = 0;
        }
    }

    ExpertModelTier active_tier() const noexcept {
        const bool have_ridx = (ring_ != nullptr && ring_->has_prev);
        if (has_sec2_la_ && have_ridx) return ExpertModelTier::TierC_Full_Lazy;
        if (has_sec2_la_) return ExpertModelTier::TierB_Lazy;
        if (have_ridx) return ExpertModelTier::TierC0_RidxOnly;
        return ExpertModelTier::TierA_ZeroDep;
    }

    size_t slab_bytes() const noexcept { return slab_bytes_; }
    uint64_t la_cache_hits() const noexcept { return la_hits_; }
    uint64_t la_cache_misses() const noexcept { return la_misses_; }
    float local_ema_ratio() const noexcept { return ring_ ? ring_->ema_rat : 1.0f; }

    // Defer cold Section 2 lookahead misses off the synchronous draft-loop critical path into the GPU-busy verify window.
    void set_defer_cold_misses(bool on) noexcept { defer_cold_misses_ = on; }
    bool defer_cold_misses() const noexcept { return defer_cold_misses_; }
    int pending_la_count() const noexcept { return pending_la_n_; }
    void clear_pending_la() noexcept { pending_la_n_ = 0; }
    int flush_pending_la(int max_compute = 8) const noexcept {
        if (!has_sec2_la_ || !la_cache_ || pending_la_n_ <= 0 || max_compute <= 0) return 0;
        const bool prev_defer = defer_cold_misses_;
        defer_cold_misses_ = false;
        const int take = (pending_la_n_ < max_compute) ? pending_la_n_ : max_compute;
        int done = 0;
        for (int i = 0; i < take; ++i) {
            if (lookup_or_compute_la(pending_la_toks_[i], /*ignore_cap=*/true) != nullptr) ++done;
        }
        const int rem = pending_la_n_ - take;
        for (int i = 0; i < rem; ++i) pending_la_toks_[i] = pending_la_toks_[take + i];
        pending_la_n_ = rem;
        defer_cold_misses_ = prev_defer;
        return done;
    }

    // -------------------------------------------------------------------------
    // Online GPU routing feedback hook (Phase 2b; optional — zero-cost skip in Phase 2a).
    // committed_ridx : contiguous [keep][40 * 8] uint8_t expert IDs (0..255) of the accepted path.
    // committed_toks : [keep] int32_t token IDs corresponding to committed_ridx.
    // -------------------------------------------------------------------------
    void on_commit_ridx(const uint8_t* committed_ridx, const int32_t* committed_toks, int keep) noexcept {
        if (!ring_ || !tok_cache_ || !committed_ridx || !committed_toks || keep <= 0) return;
        for (int t = 0; t < keep; ++t) {
            const uint8_t* ri = committed_ridx + static_cast<size_t>(t) * kExpertsPerTok;
            const int32_t tid = committed_toks[t];

            if (ring_->count > 0) {
                uint64_t mask[kLayers][4];
                std::memset(mask, 0, sizeof(mask));
                double r_num = 0.0, r_den = 0.0;
                const int m = ring_->count < 8 ? ring_->count : 8;
                for (int k = 1; k <= m; ++k) {
                    const int idx = (ring_->head + kRingCap - k) & (kRingCap - 1);
                    add_ridx_to_mask(ring_->ridx[idx], mask);
                    const double obs = static_cast<double>(count_new_in_mask(ri, mask));
                    if (k == 1) {
                        ring_->ema_1 = 0.85f * ring_->ema_1 + 0.15f * static_cast<float>(obs / static_cast<double>(kExpertsPerTok));
                    }
                    r_num += obs;
                    r_den += static_cast<double>(prior_seq_delta_experts(k));
                }
                if (r_den > 1.0) {
                    const float obs_rat = static_cast<float>(r_num / r_den);
                    ring_->ema_rat = std::clamp(0.85f * ring_->ema_rat + 0.15f * obs_rat, 0.45f, 1.85f);
                }
            }

            std::memcpy(ring_->ridx[ring_->head], ri, kExpertsPerTok);
            ring_->prev_idx = ring_->head;
            ring_->head = (ring_->head + 1) & (kRingCap - 1);
            if (ring_->count < kRingCap) ++ring_->count;
            ring_->has_prev = true;

            insert_tok_exp_cache(tid, ri);
        }
    }

    // -------------------------------------------------------------------------
    // Incremental Tree / Verify-Window State Builders (stack ExpertWindowState, 0 allocs)
    // -------------------------------------------------------------------------
    void begin_window(ExpertWindowState& ws, int32_t root_tok) const noexcept {
        round_cold_misses_ = 0;
        ws.clear();
        add_node(ws, root_tok, -1);
    }

    void add_node(ExpertWindowState& ws, int32_t tok_id, int parent_idx) const noexcept {
        if (ws.n >= ExpertWindowState::kMaxNodes) return;
        const int idx = ws.n++;
        ws.tok_ids[idx] = tok_id;
        ws.parent[idx] = static_cast<int8_t>(parent_idx);
        ws.depth[idx] = (parent_idx >= 0 && parent_idx < idx) ? static_cast<int8_t>(ws.depth[parent_idx] + 1) : 0;

        if (has_sec2_la_) {
            if (const LaCacheSlot* sl = lookup_or_compute_la(tok_id)) {
                for (int il = 0; il < kLookaheadLayers; ++il)
                    for (int k = 0; k < kTopK; ++k) {
                        const uint8_t e = sl->e[il][k];
                        ws.la6_mask[il][e >> 6] |= (1ULL << (e & 63));
                    }
                ++ws.la_hits;
            }
        }
        if (tok_cache_) {
            if (const uint8_t* ri = lookup_tok_exp_cache(tok_id)) {
                add_ridx_to_mask(ri, ws.tc_mask);
                ++ws.tc_hits;
            }
        }
    }

    // Rebuilds window state from an arbitrary tree array (e.g. for bottom-up leaf pruning, skipping skip_idx).
    template <typename ParentInt>
    void rebuild_window(ExpertWindowState& ws, const int32_t* tok_ids, const ParentInt* parent_idx, int n,
                        int skip_idx = -1) const noexcept {
        ws.clear();
        int8_t remap[kMaxWindow];
        for (int i = 0; i < kMaxWindow; ++i) remap[i] = -1;
        const int lim = n < kMaxWindow ? n : kMaxWindow;
        for (int i = 0; i < lim; ++i) {
            if (i == skip_idx) continue;
            const int raw_p = parent_idx ? static_cast<int>(parent_idx[i]) : (i - 1);
            const int p = (raw_p >= 0 && raw_p < i) ? remap[raw_p] : -1;
            remap[i] = static_cast<int8_t>(ws.n);
            add_node(ws, tok_ids[i], p);
        }
    }

    // -------------------------------------------------------------------------
    // Main Prediction API (returns expected marginal new experts ΔE_new in [0, 320])
    //
    // Automatically detects sequential child vs direct sibling vs 2-level subtree cousin from `ws`!
    //   ws               : current verify window / tree state before adding candidate
    //   parent_idx       : index of candidate's parent in `ws` (0..ws.n-1)
    //   cand_tok         : candidate token ID
    //   cand_prob        : candidate's draft/target probability at parent (used for p_sib_ratio on splits)
    //   primary_sib_prob : primary (rank-1) sibling probability at parent (ignored for sequential children)
    // -------------------------------------------------------------------------
    float predict_delta_experts(const ExpertWindowState& ws,
                                int parent_idx,
                                int32_t cand_tok,
                                float cand_prob = 1.0f,
                                float primary_sib_prob = 1.0f) const noexcept {
        if (ws.n <= 0) return static_cast<float>(kExpertsPerTok);
        const int nb = ws.n < 15 ? ws.n : 15;
        const float mu = prior_seq_delta_experts(nb);
        const float log1p_n = std::log1p(static_cast<float>(nb));

        // Topology inspection: detect direct sibling (same parent_idx) or subtree cousin (same depth).
        const int cand_depth = (parent_idx >= 0 && parent_idx < ws.n) ? (ws.depth[parent_idx] + 1) : 1;
        int direct_sibs = 0;
        int first_sib_tok = -1;
        int first_cousin_tok = -1;
        bool in_win = false;
        for (int i = 0; i < ws.n; ++i) {
            if (ws.tok_ids[i] == cand_tok) in_win = true;
            if (parent_idx >= 0 && ws.parent[i] == parent_idx) {
                if (first_sib_tok < 0) first_sib_tok = ws.tok_ids[i];
                ++direct_sibs;
            } else if (ws.depth[i] == cand_depth && first_cousin_tok < 0) {
                first_cousin_tok = ws.tok_ids[i];
            }
        }
        const bool is_direct_sib = (direct_sibs > 0);
        const bool is_cousin = (!is_direct_sib && first_cousin_tok >= 0);
        const float is_sib = (is_direct_sib || is_cousin) ? 1.0f : 0.0f;
        const float sib_r2 = (direct_sibs >= 2) ? 1.0f : 0.0f;
        const float p_sib_rat = is_direct_sib
                                    ? std::clamp(cand_prob / std::max(1e-5f, primary_sib_prob), 0.0f, 1.0f)
                                    : (is_cousin ? 0.5f : 0.0f);
        const int32_t ref_tok = is_direct_sib
                                    ? first_sib_tok
                                    : (is_cousin ? first_cousin_tok
                                                 : ((parent_idx >= 0 && parent_idx < ws.n) ? ws.tok_ids[parent_idx]
                                                                                           : ws.tok_ids[ws.n - 1]));

        const float in_win_f = in_win ? 1.0f : 0.0f;
        const uint32_t rk = (rank_lut_ && cand_tok >= 0 && cand_tok < vocab_) ? rank_lut_[cand_tok] : 65535u;
        const float log_rank = std::log1p(static_cast<float>(rk)) * (1.0f / 11.0f);

        const ExpertModelTier tier = active_tier();

        // --- Tier A: Zero-dependency fallback (7 features, ~10 ns) ---
        if (tier == ExpertModelTier::TierA_ZeroDep) {
            const float pred = 88.667731f
                + 0.575683f * mu
                - 22.352916f * log1p_n
                - 0.108615f * (is_sib * mu)
                - 0.126745f * (sib_r2 * mu)
                - 0.312080f * (p_sib_rat * mu)
                - 0.180408f * (in_win_f * mu)
                + 0.035833f * (log_rank * mu);
            return std::clamp(pred, 0.0f, static_cast<float>(kExpertsPerTok));
        }

        // --- Online ridx features (used by TierC0 and TierC_Full) ---
        float d_emarat = 0.0f, d_ema1 = 0.0f, tc_nov = 0.0f, tc_prev = 0.0f;
        const uint8_t* prev_ri = nullptr;
        if (tier == ExpertModelTier::TierC0_RidxOnly || tier == ExpertModelTier::TierC_Full_Lazy) {
            const float er = ring_->ema_rat;
            const float e1 = ring_->ema_1;
            d_emarat = er - 1.0f;
            d_ema1 = e1 - 0.59f;
            prev_ri = ring_->ridx[ring_->prev_idx];
            if (const uint8_t* cand_ri = lookup_tok_exp_cache(cand_tok)) {
                uint64_t pm[kLayers][4];
                std::memset(pm, 0, sizeof(pm));
                add_ridx_to_mask(prev_ri, pm);
                tc_prev = (static_cast<float>(count_new_in_mask(cand_ri, pm)) / static_cast<float>(kExpertsPerTok)) - e1;
                if (ws.tc_hits > 0) {
                    const float obs = static_cast<float>(count_new_in_mask(cand_ri, ws.tc_mask));
                    const float denom = std::max(20.0f, prior_seq_delta_experts(ws.tc_hits < 15 ? ws.tc_hits : 15) * er);
                    tc_nov = (obs / denom) - 1.0f;
                }
            }
        }

        // --- Tier C0: Online ridx ring + TokExpCache without Section 2 lookahead (11 features) ---
        if (tier == ExpertModelTier::TierC0_RidxOnly) {
            const float pred = 86.916398f
                + 0.565978f * mu
                - 22.126740f * log1p_n
                - 0.089806f * (is_sib * mu)
                - 0.111311f * (sib_r2 * mu)
                - 0.247201f * (p_sib_rat * mu)
                - 0.013514f * (in_win_f * mu)
                + 0.041201f * (log_rank * mu)
                + 0.221838f * (d_emarat * mu)
                + 1.036520f * (d_ema1 * mu)
                + 0.217746f * (tc_nov * mu)
                + 0.158273f * (tc_prev * mu);
            return std::clamp(pred, 0.0f, static_cast<float>(kExpertsPerTok));
        }

        // --- Section 2 embed_lookahead_L0_L5_s8k features (used by TierB_Lazy and TierC_Full_Lazy) ---
        float la6_f = 0.55f, la6_hot = 0.08f, la6_anc = 0.50f, la01_wsim = 0.25f, la01_psim = 0.25f;
        if (const LaCacheSlot* lc = lookup_or_compute_la(cand_tok)) {
            la6_hot = lc->hot;
            if (ws.la_hits > 0) {
                int new6 = 0;
                for (int il = 0; il < kLookaheadLayers; ++il)
                    for (int k = 0; k < kTopK; ++k) {
                        const uint8_t e = lc->e[il][k];
                        new6 += !((ws.la6_mask[il][e >> 6] >> (e & 63)) & 1ULL);
                    }
                la6_f = static_cast<float>(new6) * (1.0f / 48.0f);

                if (prev_ri) {
                    uint64_t m6a[kLookaheadLayers][4];
                    std::memcpy(m6a, ws.la6_mask, sizeof(m6a));
                    for (int il = 0; il < kLookaheadLayers; ++il)
                        for (int k = 0; k < kTopK; ++k) {
                            const uint8_t e = prev_ri[il * kTopK + k];
                            m6a[il][e >> 6] |= (1ULL << (e & 63));
                        }
                    int new6a = 0;
                    for (int il = 0; il < kLookaheadLayers; ++il)
                        for (int k = 0; k < kTopK; ++k) {
                            const uint8_t e = lc->e[il][k];
                            new6a += !((m6a[il][e >> 6] >> (e & 63)) & 1ULL);
                        }
                    la6_anc = static_cast<float>(new6a) * (1.0f / 48.0f);
                } else {
                    la6_anc = la6_f;
                }

                // Learned L0..L1 pairwise lexical-cluster similarity (replaces tokenizer.json category!)
                uint64_t cm01[2][4] = {};
                for (int il = 0; il < 2; ++il)
                    for (int k = 0; k < kTopK; ++k) {
                        const uint8_t e = lc->e[il][k];
                        cm01[il][e >> 6] |= (1ULL << (e & 63));
                    }
                int sum_ov = 0, wcnt = 0;
                for (int i = 0; i < ws.n; ++i) {
                    if (const LaCacheSlot* lw = lookup_la_only(ws.tok_ids[i])) {
                        for (int il = 0; il < 2; ++il)
                            for (int k = 0; k < kTopK; ++k) {
                                const uint8_t e = lw->e[il][k];
                                sum_ov += static_cast<int>((cm01[il][e >> 6] >> (e & 63)) & 1ULL);
                            }
                        ++wcnt;
                    }
                }
                if (wcnt > 0) la01_wsim = static_cast<float>(sum_ov) / (16.0f * static_cast<float>(wcnt));
                if (const LaCacheSlot* lp = lookup_la_only(ref_tok)) {
                    int pov = 0;
                    for (int il = 0; il < 2; ++il)
                        for (int k = 0; k < kTopK; ++k) {
                            const uint8_t e = lp->e[il][k];
                            pov += static_cast<int>((cm01[il][e >> 6] >> (e & 63)) & 1ULL);
                        }
                    la01_psim = static_cast<float>(pov) * (1.0f / 16.0f);
                }
            }
        }

        const float la6_sib = (la6_f - 0.5f) * is_sib;

        // --- Tier B: Section 2 lazy lookahead without GPU ridx feedback (13 features, 0 GPU readback) ---
        if (tier == ExpertModelTier::TierB_Lazy) {
            const float pred = 53.337196f
                + 0.293960f * mu
                - 11.886466f * log1p_n
                - 0.101170f * (is_sib * mu)
                - 0.070388f * (sib_r2 * mu)
                - 0.269763f * (p_sib_rat * mu)
                + 0.186903f * (in_win_f * mu)
                - 0.032153f * (log_rank * mu)
                + 0.218867f * (la6_f * mu)
                + 2.672299f * (la6_hot * mu)
                + 0.219687f * (la6_sib * mu)
                + 41.460763f * la6_f
                - 0.123923f * (la01_wsim * mu)
                - 0.077388f * (la01_psim * mu);
            return std::clamp(pred, 0.0f, static_cast<float>(kExpertsPerTok));
        }

        // --- Tier C Full: Section 2 lazy lookahead + online ridx ring + TokExpCache (19 features) ---
        const float er = ring_->ema_rat;
        const float pred = 61.039215f
            + 0.310062f * mu
            - 13.790930f * log1p_n
            - 0.087883f * (is_sib * mu)
            - 0.057873f * (sib_r2 * mu)
            - 0.212494f * (p_sib_rat * mu)
            + 0.267411f * (in_win_f * mu)
            - 0.026797f * (log_rank * mu)
            + 0.129720f * (la6_f * mu)
            + 1.713015f * (la6_hot * mu)
            + 0.245289f * (la6_sib * mu)
            + 35.839760f * la6_f
            - 0.091752f * (la01_wsim * mu)
            - 0.106053f * (la01_psim * mu)
            + 0.224375f * (d_emarat * mu)
            + 0.863471f * (d_ema1 * mu)
            + 0.152959f * (tc_nov * mu)
            + 0.126740f * (tc_prev * mu)
            + 0.032454f * (la6_anc * mu)
            + 0.061438f * (er * la6_f * mu);
        return std::clamp(pred, 0.0f, static_cast<float>(kExpertsPerTok));
    }

    // Stateless convenience overload matching Tree16Host arrays (accepts int8_t or int32_t parent arrays).
    template <typename ParentInt>
    float predict_delta_experts(const int32_t* tree_toks,
                                const ParentInt* tree_parent,
                                int n,
                                int parent_idx,
                                int32_t cand_tok,
                                float cand_prob = 1.0f,
                                float primary_sib_prob = 1.0f) const noexcept {
        ExpertWindowState ws;
        const int lim = n < kMaxWindow ? n : kMaxWindow;
        for (int i = 0; i < lim; ++i) {
            const int p = tree_parent ? static_cast<int>(tree_parent[i]) : (i - 1);
            add_node(ws, tree_toks[i], p);
        }
        return predict_delta_experts(ws, parent_idx, cand_tok, cand_prob, primary_sib_prob);
    }

    // Exact marginal expert cost of keeping `leaf_idx` given the rest of the tree `T \ {leaf_idx}`.
    // Plugs directly into DynamicMtpPolicy bottom-up post-draft leaf pruning!
    template <typename ParentInt>
    float predict_leaf_removal_delta_experts(const int32_t* tree_toks,
                                             const ParentInt* tree_parent,
                                             int n,
                                             int leaf_idx,
                                             float leaf_prob = 1.0f,
                                             float primary_sib_prob = 1.0f) const noexcept {
        if (!tree_toks || n <= 1 || leaf_idx <= 0 || leaf_idx >= n) return static_cast<float>(kExpertsPerTok);
        ExpertWindowState ws;
        int8_t remap[kMaxWindow];
        for (int i = 0; i < kMaxWindow; ++i) remap[i] = -1;
        const int lim = n < kMaxWindow ? n : kMaxWindow;
        for (int i = 0; i < lim; ++i) {
            if (i == leaf_idx) continue;
            const int raw_p = tree_parent ? static_cast<int>(tree_parent[i]) : (i - 1);
            const int p = (raw_p >= 0 && raw_p < i) ? remap[raw_p] : -1;
            remap[i] = static_cast<int8_t>(ws.n);
            add_node(ws, tree_toks[i], p);
        }
        const int raw_lp = tree_parent ? static_cast<int>(tree_parent[leaf_idx]) : (leaf_idx - 1);
        const int new_lp = (raw_lp >= 0 && raw_lp < lim && raw_lp != leaf_idx) ? remap[raw_lp] : -1;
        return predict_delta_experts(ws, new_lp, tree_toks[leaf_idx], leaf_prob, primary_sib_prob);
    }

    // Lookahead predictor when candidate token ID is not yet drafted (e.g. frontier batch-width selection).
    // Combines empirical depth prior, online sequence diversity EMA (when ridx active), and sibling/cousin ratios.
    float predict_unseen_delta_experts(int current_window_n,
                                       bool is_sibling = false,
                                       bool is_cousin = false,
                                       float p_sib_ratio = 0.0f) const noexcept {
        const float mu = prior_seq_delta_experts(current_window_n);
        const float er = (ring_ && ring_->has_prev) ? ring_->ema_rat : 1.0f;
        const float scale = 1.0f + 0.55f * (er - 1.0f);
        float topo = 1.0f;
        if (is_sibling) {
            const float r = std::clamp(p_sib_ratio, 0.0f, 1.0f);
            topo = 0.88f - 0.14f * r;  // 0.81 at r=0.5 (all splits), 0.74 at r=1.0 (50/50 split)
        } else if (is_cousin) {
            topo = kSubtreeCousinRatio;
        }
        return std::clamp(mu * scale * topo, 0.0f, static_cast<float>(kExpertsPerTok));
    }

    // Convenience: returns both predicted ΔE_new (experts across 40L) and ΔB_new (exact Compact-v3 MB).
    void predict_delta(const ExpertWindowState& ws,
                       int parent_idx,
                       int32_t cand_tok,
                       float cand_prob,
                       float primary_sib_prob,
                       float& delta_experts_out,
                       float& delta_mb_out) const noexcept {
        delta_experts_out = predict_delta_experts(ws, parent_idx, cand_tok, cand_prob, primary_sib_prob);
        delta_mb_out = delta_experts_to_mb(delta_experts_out, ws.n);
    }

private:
    static constexpr int kLaCacheSets = 1024;
    static constexpr int kLaCacheWays = 4;
    static constexpr int kLaCacheSlots = kLaCacheSets * kLaCacheWays;  // 4096 slots x 64 B = 256 KiB

    static constexpr int kTokExpSets = 64;
    static constexpr int kTokExpWays = 4;
    static constexpr int kTokExpSlots = kTokExpSets * kTokExpWays;     // 256 slots x 328 B = 84 KiB

    static constexpr int kRingCap = 16;  // power of 2

    struct alignas(64) LaCacheSlot {
        int32_t tok_id;
        uint32_t stamp;
        float hot;
        uint8_t e[kLookaheadLayers][kTopK];
        uint8_t pad[4];
    };
    static_assert(sizeof(LaCacheSlot) == 64, "LaCacheSlot must be 1 cache line (64 B)");

    struct TokExpSlot {
        int32_t tok_id;
        uint32_t stamp;
        uint8_t ridx[kExpertsPerTok];
    };

    struct RingState {
        int count = 0;
        int head = 0;
        int prev_idx = 0;
        bool has_prev = false;
        float ema_rat = 1.0f;
        float ema_1 = 0.59f;
        uint8_t ridx[kRingCap][kExpertsPerTok];
    };

    struct alignas(64) MissScratch {
        uint8_t raw_emb[kEmbRowBytes];
        float ef[kDim];
        float et[kDim];
        strata::quant::sk::BlockQ8_1_G64 q8[kDim / 64];
    };

    static constexpr size_t align64(size_t n) noexcept { return (n + 63u) & ~size_t(63u); }

    static int resolve_vocab(const Q4File* f, const Config& cfg) noexcept {
        if (cfg.vocab_size > 0) return cfg.vocab_size;
        if (f && f->cfg().V > 0) return f->cfg().V;
        return 248320;
    }

    static bool is_compatible_model(const Q4File* f) noexcept {
        if (!f) return false;
        const auto& c = f->cfg();
        return c.n_layers == kLayers && c.n_exp == kExperts && c.top_k == kTopK && c.D == kDim;
    }

    static bool has_sec2_lookahead(const Q4File* f) noexcept {
        if (!is_compatible_model(f)) return false;
        const TensorInfo* tla = f->man().find2("embed_lookahead_L0_L5_s8k");
        return tla != nullptr && tla->bytes == kLaMatrixBytes;
    }

    static inline uint32_t hash_tok(int32_t tid) noexcept {
        uint32_t x = static_cast<uint32_t>(tid);
        x ^= x >> 16;
        x *= 0x7feb352du;
        x ^= x >> 15;
        x *= 0x846ca68bu;
        x ^= x >> 16;
        return x;
    }

    static inline void fwht128_vec(const float* in, float* out) noexcept {
        constexpr float inv_sqrt128 = 0.08838834764831845f;
        for (int base = 0; base < kDim; base += 128) {
            float a[128];
            std::memcpy(a, in + base, sizeof(a));
            for (int h = 1; h < 128; h <<= 1) {
                for (int i = 0; i < 128; i += (h << 1)) {
                    for (int j = i; j < i + h; ++j) {
                        const float u = a[j], v = a[j + h];
                        a[j] = u + v;
                        a[j + h] = u - v;
                    }
                }
            }
            for (int i = 0; i < 128; ++i) out[base + i] = a[i] * inv_sqrt128;
        }
    }

    static inline void add_ridx_to_mask(const uint8_t* ri, uint64_t mask[kLayers][4]) noexcept {
        for (int il = 0; il < kLayers; ++il) {
            const uint8_t* p = ri + il * kTopK;
            for (int k = 0; k < kTopK; ++k) {
                const uint8_t e = p[k];
                mask[il][e >> 6] |= (1ULL << (e & 63));
            }
        }
    }

    static inline int count_new_in_mask(const uint8_t* ri, const uint64_t mask[kLayers][4]) noexcept {
        int c = 0;
        for (int il = 0; il < kLayers; ++il) {
            const uint8_t* p = ri + il * kTopK;
            for (int k = 0; k < kTopK; ++k) {
                const uint8_t e = p[k];
                c += !((mask[il][e >> 6] >> (e & 63)) & 1ULL);
            }
        }
        return c;
    }

    void clear_la_cache() noexcept {
        if (!la_cache_) return;
        for (int i = 0; i < kLaCacheSlots; ++i) {
            la_cache_[i].tok_id = -1;
            la_cache_[i].stamp = 0;
        }
        la_stamp_ = 0;
        la_hits_ = 0;
        la_misses_ = 0;
    }

    const uint8_t* lookup_tok_exp_cache(int32_t tok_id) const noexcept {
        if (!tok_cache_ || tok_id < 0) return nullptr;
        const int base = static_cast<int>(hash_tok(tok_id) & (kTokExpSets - 1)) * kTokExpWays;
        for (int w = 0; w < kTokExpWays; ++w) {
            if (tok_cache_[base + w].tok_id == tok_id) {
                tok_cache_[base + w].stamp = ++tok_stamp_;
                return tok_cache_[base + w].ridx;
            }
        }
        return nullptr;
    }

    void insert_tok_exp_cache(int32_t tok_id, const uint8_t* ri) noexcept {
        if (!tok_cache_ || tok_id < 0) return;
        const int base = static_cast<int>(hash_tok(tok_id) & (kTokExpSets - 1)) * kTokExpWays;
        int victim = 0;
        uint32_t min_stamp = 0xFFFFFFFFu;
        for (int w = 0; w < kTokExpWays; ++w) {
            if (tok_cache_[base + w].tok_id == tok_id) { victim = w; break; }
            if (tok_cache_[base + w].tok_id < 0) { victim = w; min_stamp = 0; }
            else if (tok_cache_[base + w].stamp < min_stamp) { min_stamp = tok_cache_[base + w].stamp; victim = w; }
        }
        tok_cache_[base + victim].tok_id = tok_id;
        tok_cache_[base + victim].stamp = ++tok_stamp_;
        std::memcpy(tok_cache_[base + victim].ridx, ri, kExpertsPerTok);
    }

    const LaCacheSlot* lookup_la_only(int32_t tok_id) const noexcept {
        if (!la_cache_ || tok_id < 0) return nullptr;
        const int base = static_cast<int>(hash_tok(tok_id) & (kLaCacheSets - 1)) * kLaCacheWays;
        for (int w = 0; w < kLaCacheWays; ++w) {
            if (la_cache_[base + w].tok_id == tok_id) return &la_cache_[base + w];
        }
        return nullptr;
    }

    const LaCacheSlot* lookup_or_compute_la(int32_t tok_id, bool ignore_cap = false) const noexcept {
        if (!has_sec2_la_ || !la_cache_ || !la_mat_ || !scratch_ || tok_id < 0 || tok_id >= vocab_) return nullptr;
        const int base = static_cast<int>(hash_tok(tok_id) & (kLaCacheSets - 1)) * kLaCacheWays;
        int victim = 0;
        uint32_t min_stamp = 0xFFFFFFFFu;
        for (int w = 0; w < kLaCacheWays; ++w) {
            LaCacheSlot& sl = la_cache_[base + w];
            if (sl.tok_id == tok_id) {
                sl.stamp = ++la_stamp_;
                ++la_hits_;
                return &sl;
            }
            if (sl.tok_id < 0) { victim = w; min_stamp = 0; }
            else if (sl.stamp < min_stamp) { min_stamp = sl.stamp; victim = w; }
        }

        if (defer_cold_misses_) {
            // Queue unique cold-miss token for deferred compute while GPU runs 40-layer verify (zero draft-loop stall!).
            bool dup = false;
            for (int i = 0; i < pending_la_n_; ++i) {
                if (pending_la_toks_[i] == tok_id) { dup = true; break; }
            }
            if (!dup && pending_la_n_ < kPendingLaCap) pending_la_toks_[pending_la_n_++] = tok_id;
            return nullptr;
        }

        // Optional cold-miss cap per verify round (0 = unlimited; bounds cold-start warmup spikes).
        if (!ignore_cap && max_cold_misses_per_window_ > 0 && round_cold_misses_ >= max_cold_misses_per_window_) {
            return nullptr;
        }

        // Cache miss: fetch S8_K embed row (zero-alloc via embed_disk LRU / h_embed / Q4File) and compute L0..L5 top-8.
        const uint8_t* raw_ptr = nullptr;
        if (h_embed_) {
            raw_ptr = h_embed_ + static_cast<size_t>(tok_id) * kEmbRowBytes;
        } else if (embed_disk_ && embed_disk_->active()) {
            std::string dummy_err;
            int id1 = tok_id;
            if (embed_disk_->gather_rows(&id1, 1, scratch_->raw_emb, dummy_err)) raw_ptr = scratch_->raw_emb;
        } else if (file_ && has_embed_file_off_) {
            std::string dummy_err;
            if (file_->reader().read_at(embed_file_off_ + static_cast<uint64_t>(tok_id) * kEmbRowBytes,
                                        scratch_->raw_emb, kEmbRowBytes, dummy_err)) {
                raw_ptr = scratch_->raw_emb;
            }
        }
        if (!raw_ptr) return nullptr;

        namespace sk = strata::quant::sk;
        sk::dequant_sk_row(raw_ptr, sk::SkCode::S8_K, scratch_->ef, kDim);
        fwht128_vec(scratch_->ef, scratch_->et);
        sk::quantize_q8_1_g64(scratch_->et, scratch_->q8, kDim);

        LaCacheSlot& dst = la_cache_[base + victim];
        double hot_sum = 0.0;
        for (int il = 0; il < kLookaheadLayers; ++il) {
            float top_v[kTopK];
            uint8_t top_i[kTopK];
            for (int k = 0; k < kTopK; ++k) { top_v[k] = -1e30f; top_i[k] = 0; }
            const uint8_t* layer_base = la_mat_ + static_cast<size_t>(il) * kExperts * kEmbRowBytes;
            for (int e = 0; e < kExperts; ++e) {
                const float v = sk::dot_sk_q8_1_row(layer_base + static_cast<size_t>(e) * kEmbRowBytes,
                                                    sk::SkCode::S8_K, scratch_->q8, kDim);
                if (v <= top_v[kTopK - 1]) continue;
                int p = kTopK - 1;
                while (p > 0 && top_v[p - 1] < v) {
                    top_v[p] = top_v[p - 1];
                    top_i[p] = top_i[p - 1];
                    --p;
                }
                top_v[p] = v;
                top_i[p] = static_cast<uint8_t>(e);
            }
            for (int k = 0; k < kTopK; ++k) {
                dst.e[il][k] = top_i[k];
                hot_sum += static_cast<double>(strp_l05_phit_[il][top_i[k]]);
            }
        }
        dst.tok_id = tok_id;
        dst.stamp = ++la_stamp_;
        dst.hot = static_cast<float>(hot_sum * (1.0 / 48.0));
        ++la_misses_;
        ++round_cold_misses_;
        return &dst;
    }

    int vocab_ = 248320;
    int max_cold_misses_per_window_ = 0;
    bool inited_ = false;
    bool has_sec2_la_ = false;
    bool slab_owned_ = false;
    uint8_t* slab_ = nullptr;
    size_t slab_bytes_ = 0;

    uint16_t* rank_lut_ = nullptr;
    mutable LaCacheSlot* la_cache_ = nullptr;
    mutable TokExpSlot* tok_cache_ = nullptr;
    RingState* ring_ = nullptr;
    mutable MissScratch* scratch_ = nullptr;
    uint8_t* la_mat_ = nullptr;

    float strp_l05_phit_[kLookaheadLayers][kExperts] = {};
    const Q4File* file_ = nullptr;
    EmbedDiskStore* embed_disk_ = nullptr;
    const uint8_t* h_embed_ = nullptr;
    uint64_t embed_file_off_ = 0;
    bool has_embed_file_off_ = false;

    static constexpr int kPendingLaCap = 64;
    mutable uint32_t la_stamp_ = 0;
    mutable uint32_t tok_stamp_ = 0;
    mutable uint64_t la_hits_ = 0;
    mutable uint64_t la_misses_ = 0;
    mutable int round_cold_misses_ = 0;
    mutable int32_t pending_la_toks_[kPendingLaCap] = {};
    mutable int pending_la_n_ = 0;
    mutable bool defer_cold_misses_ = false;
};

}  // namespace strata::q4lite
