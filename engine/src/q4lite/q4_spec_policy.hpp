// src/q4lite/q4_spec_policy.hpp - Dynamic cost-benefit MTP policy (variable depth M <= 16),
// branching tree construction + Heavy-Child-Last DFS GDN checkpoint scheduler (R(T) <= 3),
// runtime-configurable VerifyCostModel, DraftCalibrator, and lossless k-ary tree verifier.
//
// Pure CPU, header-only, C++17 & C++20 compatible, zero CUDA/HIP dependencies, zero hot dynamic
// memory allocations (all state lives in fixed-size structs / stack buffers; StaticPool-safe).
//
// Wires directly against:
//   - engine/src/q4lite/q4_expert_model.hpp (ExpertCostModel & ExpertWindowState)
//   - VerifyCostModel initialized from empirical Qwen4-35B-A3B gfx1103 verify latency fits
//     (runtime-configurable so coefficients can be updated/overridden as verify kernels improve).
#pragma once

#include "q4_expert_model.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

namespace strata::q4lite {

// =============================================================================
// 1. Draft Head Output & Suffix/Numeric Proposal Containers (POD, zero alloc)
// =============================================================================

struct DraftTopK {
    static constexpr int kMaxK = 4;

    int32_t ids[kMaxK] = {-1, -1, -1, -1};
    float logits[kMaxK] = {0.0f, 0.0f, 0.0f, 0.0f};
    float probs[kMaxK] = {0.0f, 0.0f, 0.0f, 0.0f};  // draft softmax probabilities at T_draft = 1.0
    float entropy = 0.0f;                           // draft Shannon entropy H (nats, >= 0)
    float lse = 0.0f;                               // log-sum-exp of draft logits (optional)
    int count = 0;                                  // valid entries in [0, kMaxK]

    static DraftTopK from_probs(const int32_t* tok_ids, const float* p, int n, float H = -1.0f) noexcept {
        DraftTopK out;
        const int lim = n < kMaxK ? (n > 0 ? n : 0) : kMaxK;
        out.count = lim;
        float sum_p = 0.0f;
        float h_acc = 0.0f;
        for (int i = 0; i < lim; ++i) {
            out.ids[i] = tok_ids[i];
            const float pi = std::clamp(p[i], 0.0f, 1.0f);
            out.probs[i] = pi;
            out.logits[i] = pi > 1e-12f ? std::log(pi) : -28.0f;
            sum_p += pi;
            if (pi > 1e-12f) h_acc -= pi * std::log(pi);
        }
        if (H >= 0.0f) {
            out.entropy = H;
        } else {
            const float rem = std::max(0.0f, 1.0f - sum_p);
            // Conservative tail entropy estimate (spread across ~8 tail tokens if remainder exists)
            if (rem > 1e-6f) h_acc -= rem * std::log(rem * 0.125f);
            out.entropy = h_acc;
        }
        return out;
    }
};

struct SuffixProposal {
    static constexpr int kMaxLen = 15;

    int32_t toks[kMaxLen] = {};
    int count = 0;          // number of proposed continuation tokens (0..15)
    int match_len = 0;      // suffix n-gram match length (ignored if is_numeric)
    bool is_numeric = false;
};

// =============================================================================
// 2. Tree16Host & Heavy-Child-Last DFS Relabeler (Guaranteed R(T) <= 3)
// =============================================================================
//
// Layout matches existing GPU kernels directly:
//   - q4_attn.cu (`d_anc[t * 16 + d]`, `d_depth[t]`, `d_desc_mask[t]` for union-KV)
//   - q4_gdn_halo.cuh (`d_conv4_taps[t][4]`, `d_gdn_save[t]`, `d_gdn_load[t]` in {-1,0,1,2})
//   - q4_spec.cu (`d_parent[t]`, `d_ple_taps[t][4]` for K=4, dil=3 Qwen4 PLE conv)
//
// Theorem (Strahler / Heavy-Child-Last DFS):
//   For every rooted tree T with N <= 16 nodes, visiting each branch node's children in
//   ascending order of recursive stack requirement R(c) and popping the parent's checkpoint
//   slot immediately before entering the LAST (heaviest) child guarantees:
//       max_gdn_slots <= 3   (R = 4 requires >= 31 nodes).
//   Linear chains require 0 slots; comb/caterpillar trees require <= 1 slot.

struct Tree16Host {
    static constexpr int kMaxNodes = 16;
    static constexpr int kMaxGdnSlots = 3;
    static constexpr int kConv4Width = 4;
    static constexpr int kMaxPleConvK = 4;

    int n = 0;
    int max_depth = 0;
    int max_gdn_slots = 0;
    bool is_linear = true;
    bool has_branch = false;

    // Device-uploadable tree metadata (for Tree16Dev in Phase 2b)
    int32_t token_id[kMaxNodes] = {};
    int32_t parent[kMaxNodes] = {};
    int32_t depth[kMaxNodes] = {};
    uint16_t ancestor_mask[kMaxNodes] = {};
    uint16_t desc_mask[kMaxNodes] = {};
    int32_t anc[kMaxNodes][kMaxNodes] = {};
    int32_t conv4_taps[kMaxNodes][kConv4Width] = {};
    int32_t ple_taps[kMaxNodes][kMaxPleConvK] = {};
    int32_t gdn_save[kMaxNodes] = {};
    int32_t gdn_load[kMaxNodes] = {};

    // Host policy & telemetry metadata
    float reach_prob[kMaxNodes] = {};
    float cond_prob[kMaxNodes] = {};
    float raw_prob[kMaxNodes] = {};
    int8_t sib_rank[kMaxNodes] = {};   // 0 = primary child, 1+ = sibling branch
    int8_t src[kMaxNodes] = {};        // 0 = root/MTP, 1 = suffix/lookup, 2 = numeric
    int8_t orig_slot[kMaxNodes] = {};  // new_slot -> pre-relabel slot index
    int8_t new_slot[kMaxNodes] = {};   // pre-relabel slot index -> new_slot

    void clear() noexcept {
        n = 0;
        max_depth = 0;
        max_gdn_slots = 0;
        is_linear = true;
        has_branch = false;
        for (int i = 0; i < kMaxNodes; ++i) {
            token_id[i] = 0;
            parent[i] = -1;
            depth[i] = 0;
            ancestor_mask[i] = 0;
            desc_mask[i] = 0;
            gdn_save[i] = -1;
            gdn_load[i] = -1;
            reach_prob[i] = 0.0f;
            cond_prob[i] = 0.0f;
            raw_prob[i] = 0.0f;
            sib_rank[i] = 0;
            src[i] = 0;
            orig_slot[i] = static_cast<int8_t>(i);
            new_slot[i] = static_cast<int8_t>(i);
            for (int j = 0; j < kMaxNodes; ++j) anc[i][j] = -1;
            for (int j = 0; j < kConv4Width; ++j) conv4_taps[i][j] = -1;
            for (int j = 0; j < kMaxPleConvK; ++j) ple_taps[i][j] = -1;
        }
    }

    // Relabels slots 0..n-1 in Heavy-Child-Last DFS order (preserving slot 0 = root and
    // parent[s] < s for all s >= 1), assigns gdn_save[s]/gdn_load[s] in {-1, 0, 1, 2}, and
    // populates depth, ancestor_mask, desc_mask, anc, conv4_taps, ple_taps, is_linear.
    // Returns false only if the input parent graph is invalid (e.g. disconnected/cyclic).
    bool finalize_hld_dfs(int ple_conv_k = 4, int ple_conv_dil = 3) noexcept {
        if (n <= 0 || n > kMaxNodes) return false;
        if (ple_conv_k < 1) ple_conv_k = 1;
        if (ple_conv_k > kMaxPleConvK) ple_conv_k = kMaxPleConvK;
        if (ple_conv_dil < 1) ple_conv_dil = 1;

        // Snapshot pre-relabel node fields on the stack.
        int32_t old_tok[kMaxNodes];
        int32_t old_par[kMaxNodes];
        float old_reach[kMaxNodes];
        float old_cond[kMaxNodes];
        float old_raw[kMaxNodes];
        int8_t old_rank[kMaxNodes];
        int8_t old_src[kMaxNodes];
        for (int i = 0; i < n; ++i) {
            old_tok[i] = token_id[i];
            old_par[i] = (i == 0) ? -1 : parent[i];
            old_reach[i] = reach_prob[i];
            old_cond[i] = cond_prob[i];
            old_raw[i] = raw_prob[i];
            old_rank[i] = sib_rank[i];
            old_src[i] = src[i];
        }

        // Build adjacency lists (256 B stack array).
        int8_t ch[kMaxNodes][kMaxNodes];
        int8_t nch[kMaxNodes] = {};
        for (int i = 1; i < n; ++i) {
            const int p = old_par[i];
            if (p < 0 || p >= n || p == i) return false;
            ch[p][nch[p]++] = static_cast<int8_t>(i);
        }

        // Compute recursive stack requirement R(u) and subtree size sz(u) via iterative post-order
        // (avoids even tiny recursion and validates acyclicity + full connectivity from root 0).
        int8_t order[kMaxNodes];
        int8_t seen[kMaxNodes] = {};
        int ord_len = 0;
        {
            int8_t stk[kMaxNodes];
            int sp = 0;
            stk[sp++] = 0;
            seen[0] = 1;
            while (sp > 0) {
                const int u = stk[--sp];
                order[ord_len++] = static_cast<int8_t>(u);
                for (int j = 0; j < nch[u]; ++j) {
                    const int c = ch[u][j];
                    if (seen[c]) return false;  // cycle
                    seen[c] = 1;
                    stk[sp++] = static_cast<int8_t>(c);
                }
            }
        }
        if (ord_len != n) return false;  // disconnected node(s)

        int8_t req[kMaxNodes] = {};
        int8_t sub_sz[kMaxNodes] = {};
        for (int idx = ord_len - 1; idx >= 0; --idx) {
            const int u = order[idx];
            const int k = nch[u];
            sub_sz[u] = 1;
            for (int j = 0; j < k; ++j) sub_sz[u] = static_cast<int8_t>(sub_sz[u] + sub_sz[ch[u][j]]);
            if (k == 0) {
                req[u] = 0;
            } else if (k == 1) {
                req[u] = req[ch[u][0]];
            } else {
                // Sort children by ascending (req[c], sub_sz[c], -old_reach[c]) so the heaviest
                // stack child is LAST (reusing the parent's freed checkpoint slot!).
                for (int a = 0; a < k; ++a) {
                    for (int b = a + 1; b < k; ++b) {
                        const int ca = ch[u][a], cb = ch[u][b];
                        const bool swap_ab =
                            (req[cb] < req[ca]) ||
                            (req[cb] == req[ca] && sub_sz[cb] < sub_sz[ca]) ||
                            (req[cb] == req[ca] && sub_sz[cb] == sub_sz[ca] && old_reach[cb] > old_reach[ca]);
                        if (swap_ab) {
                            ch[u][a] = static_cast<int8_t>(cb);
                            ch[u][b] = static_cast<int8_t>(ca);
                        }
                    }
                }
                int r_u = req[ch[u][k - 1]];  // last child runs after parent slot is popped
                for (int j = 0; j < k - 1; ++j) {
                    const int r_j = 1 + req[ch[u][j]];
                    if (r_j > r_u) r_u = r_j;
                }
                req[u] = static_cast<int8_t>(r_u);
            }
        }

        // Emit Heavy-Child-Last DFS order & assign exact GDN checkpoint save/load slots.
        int out_n = 0;
        int stack_top = 0;
        int max_slots = 0;

        for (int i = 0; i < kMaxNodes; ++i) {
            gdn_save[i] = -1;
            gdn_load[i] = -1;
            new_slot[i] = -1;
            orig_slot[i] = -1;
        }

        // Explicit DFS frame stack (depth <= 16, zero heap allocations).
        struct Frame {
            int8_t old_u;
            int8_t next_child;
            int8_t saved_slot;
        };
        Frame fstk[kMaxNodes];
        int fsp = 0;

        auto emit_node = [&](int old_u, int new_parent, int load_slot) -> int {
            const int s = out_n++;
            orig_slot[s] = static_cast<int8_t>(old_u);
            new_slot[old_u] = static_cast<int8_t>(s);
            token_id[s] = old_tok[old_u];
            parent[s] = new_parent;
            reach_prob[s] = old_reach[old_u];
            cond_prob[s] = old_cond[old_u];
            raw_prob[s] = old_raw[old_u];
            sib_rank[s] = old_rank[old_u];
            src[s] = old_src[old_u];
            gdn_load[s] = load_slot;
            int8_t save_slot = -1;
            if (nch[old_u] >= 2) {
                save_slot = static_cast<int8_t>(stack_top++);
                gdn_save[s] = save_slot;
                if (stack_top > max_slots) max_slots = stack_top;
            }
            return save_slot;
        };

        {
            const int8_t root_save = static_cast<int8_t>(emit_node(0, -1, -1));
            fstk[fsp++] = Frame{0, 0, root_save};
            while (fsp > 0) {
                Frame& fr = fstk[fsp - 1];
                const int u = fr.old_u;
                const int k = nch[u];
                if (fr.next_child >= k) {
                    --fsp;
                    continue;
                }
                const int j = fr.next_child++;
                const int c = ch[u][j];
                const int new_p = new_slot[u];
                int load_slot = -1;
                if (k >= 2) {
                    if (j == 0) {
                        // First child runs immediately after parent u: registers already hold post-u!
                        load_slot = -1;
                    } else {
                        load_slot = fr.saved_slot;
                        if (j == k - 1) {
                            // Last child: pop parent checkpoint slot BEFORE entering c so c may
                            // safely reuse fr.saved_slot after loading it at step s_c!
                            --stack_top;
                        }
                    }
                }
                const int8_t c_save = static_cast<int8_t>(emit_node(c, new_p, load_slot));
                fstk[fsp++] = Frame{static_cast<int8_t>(c), 0, c_save};
            }
        }

        max_gdn_slots = max_slots;
        max_depth = 0;
        is_linear = true;
        for (int i = 0; i < kMaxNodes; ++i) {
            ancestor_mask[i] = 0;
            desc_mask[i] = 0;
            for (int j = 0; j < kMaxNodes; ++j) anc[i][j] = -1;
            for (int j = 0; j < kConv4Width; ++j) conv4_taps[i][j] = -1;
            for (int j = 0; j < kMaxPleConvK; ++j) ple_taps[i][j] = -1;
        }

        for (int i = 0; i < n; ++i) {
            if (i > 0 && parent[i] != i - 1) is_linear = false;
            int chain[kMaxNodes];
            int len = 0;
            for (int cur = i; cur >= 0 && len < kMaxNodes; cur = parent[cur]) {
                chain[len++] = cur;
            }
            depth[i] = len - 1;
            if (depth[i] > max_depth) max_depth = depth[i];

            uint16_t amask = 0;
            for (int d = 0; d < len; ++d) {
                const int node = chain[len - 1 - d];
                anc[i][d] = node;
                amask = static_cast<uint16_t>(amask | (1u << node));
                desc_mask[node] = static_cast<uint16_t>(desc_mask[node] | (1u << i));
            }
            ancestor_mask[i] = amask;

            // GDN causal conv1d (width 4): tap = 0..3 -> depth - 3 .. depth
            for (int tap = 0; tap < kConv4Width; ++tap) {
                const int pos = depth[i] - (kConv4Width - 1) + tap;
                conv4_taps[i][tap] = (pos >= 0) ? anc[i][pos] : pos;
            }
            // PLE dilated conv (default Qwen4 K=4, dil=3 -> H=9): tap = 0..K-1 -> depth - (K-1-tap)*dil
            for (int tap = 0; tap < ple_conv_k; ++tap) {
                const int pos = depth[i] - (ple_conv_k - 1 - tap) * ple_conv_dil;
                ple_taps[i][tap] = (pos >= 0) ? anc[i][pos] : pos;
            }
        }
        has_branch = !is_linear;
        return (out_n == n) && (max_gdn_slots <= kMaxGdnSlots) && (stack_top == 0);
    }

    // Helper: build directly from raw token_ids and parent indices (root = 0, parent[0] = -1)
    // and immediately finalize in Heavy-Child-Last DFS order.
    bool build_from_arrays(const int32_t* toks, const int32_t* pars, int count,
                           const float* reaches = nullptr, int ple_conv_k = 4, int ple_conv_dil = 3) noexcept {
        clear();
        if (!toks || !pars || count <= 0 || count > kMaxNodes) return false;
        n = count;
        for (int i = 0; i < n; ++i) {
            token_id[i] = toks[i];
            parent[i] = (i == 0) ? -1 : pars[i];
            reach_prob[i] = reaches ? reaches[i] : (i == 0 ? 1.0f : 0.5f);
            cond_prob[i] = reach_prob[i];
            raw_prob[i] = reach_prob[i];
        }
        return finalize_hld_dfs(ple_conv_k, ple_conv_dil);
    }
};

// =============================================================================
// 3. Runtime-Configurable VerifyCostModel (Initialized from @verify-perf #24)
// =============================================================================
//
// Models full speculative round timing on gfx1103 Qwen4-35B-A3B:
//   T_round(T) = T_draft(T) + T_verify(N, E_unique, L_ctx, is_branching) + T_refresh(E[keep]) + T_ovh
//
// All coefficients are plain mutable floats so Phase 2b can re-fit or override them at runtime
// (CLI/env or after @verify-perf's P1-P7 kernel optimizations smooth the N=7->8 cliff).

struct VerifyCostModel {
    enum class Mode : uint8_t {
        ThreeRegime = 0,  // R^2 = 0.9909, MAE = 1.73 ms (default, exact piecewise N=2..4 / 5..8 / 9..16)
        SixParam = 1,     // R^2 = 0.9890, MAE = 1.95 ms (clean 6-param global fit)
    };

    Mode mode = Mode::ThreeRegime;

    // N == 1 graphed single-token decode (ms) — post-9982c20 fit (#41, R^2=0.9890, MAE=1.30 ms)
    float base_n1_ms = 44.04f;
    float ctx_n1_per_1k_ms = 0.67f;

    // Shared verify terms (N >= 2)
    float ms_per_expert = 0.01209f;       // 12.09 us / unique expert across 40L (0.484 ms per +1 exp/L)
    float ctx_per_1k_ms = 2.39f;          // QSA context scaling per 1k tokens
    float ctx_cap_tokens = 2048.0f;       // QSA top-k selection budget cap
    float direct_ple_per_tok_ms = 0.00f;  // O_DIRECT PLE penalty (0.00 post-9982c20 + P4 prefetch)
    bool direct_ple = false;

    // ThreeRegime coefficients (N = 2..4, N = 5..8, N = 9..16) from post-9982c20 fit (#41)
    // updated for Commit 8 lm_head N=5..7 GEMV routing (-0.64 ms on N=5..7 vs N=8 WMMA step).
    float r1_base_ms = 44.76f;            // N in [2..4]: r1_base + r1_slope * (N - 2) + C
    float r1_slope_ms = 4.64f;
    float r2_base_ms = 54.41f;            // N in [5..8]: r2_base + r2_slope * (N - 5) + bump_n8 * I(N==8) + C
    float r2_slope_ms = 2.80f;
    float bump_n8_ms = 0.64f;             // Commit 8 lm_head GEMV->WMMA transition at N=8 (+0.64 ms; N=5..7 stay on GEMV)
    float r3_base_ms = 64.96f;            // N in [9..16]: r3_base + r3_slope * (N - 9) + C
    float r3_slope_ms = 2.02f;

    // SixParam coefficients (alternative smooth mode) from post-9982c20 fit (#41, R^2=0.9857, MAE=1.48 ms)
    float sp_base_ms = 40.33f;
    float sp_ms_per_expert = 0.01218f;
    float sp_slope_le8_ms = 2.913f;
    float sp_slope_gt8_ms = 1.884f;
    float sp_bump_n8_ms = 0.00f;
    float sp_ctx_per_1k_ms = 2.41f;
    float sp_direct_ple_ms = 0.00f;

    // Extra overhead for non-linear tree verify+commit (30L 2x-CTA GDN Cached-u_t + 10L QSA k/v save + 2nd kv_append_fmt):
    // Calibrated against #61 Burst 1 & post-fix bench_tree_window (+4.4/5.2/5.9 ms greedy, +4.9/5.6/6.4 ms sampled at N=4/6/8).
    float tree_overhead_ms = 2.90f;
    float tree_overhead_per_tok_ms = 0.38f;
    float tree_sampled_extra_ms = 0.45f;

    // Commit 8 zero-spill GPU radix sampler delta for N>=2 when T>0 (~0.25 ms O(1) in top_k) vs greedy argmax (~0.05 ms)
    float sampled_radix_extra_ms = 0.20f;

    // Extra N=1 plain-fallback costs relative to N>=2 fused refresh + GPU sampler:
    //   - N=1 fallback runs an un-fused draft_seed_root (+2.25 ms)
    //   - N=1 sampled fallback copies full [1, V] logits D2H + CPU make_dist (+2.50 ms) vs 0-D2H GPU sampler
    float n1_fallback_extra_ms = 2.25f;
    float n1_sampled_d2h_ms = 2.50f;

    // MTP draft & refresh & host scheduling costs (BENCHMARK.md §3.3 & §6.4)
    // Default = Q4_G64 trunk (STRATA_HALO_Q4_MTP_BITS=4) + 24K adaptive S8_K vocab (1.70 ms);
    // call set_adaptive_vocab(M, mtp_bits) or set_screen_head(use_screen, mtp_bits) to specialize.
    float draft_base_ms = 1.70f;          // 1 batched MTP draft call with b = 1 (#61 Q4_G64 + 24K S8_K: 1.702 ms)
    float draft_extra_branch_ms = 0.51f;  // marginal cost per extra parallel branch in batched MTP(b=2..4) (#61: +0.512 ms Q4)
    float refresh_base_ms = 1.70f;        // T_refresh(k) = refresh_base + refresh_per_tok * max(1, k)
    float refresh_per_tok_ms = 0.28f;     // matches #61 Q4 refresh_linear 2.14 / 2.68 / 3.22 / 3.56 ms (N=2..8)
    float round_overhead_ms = 0.65f;      // host scheduling + graph launch + sync

    // Online verify latency scale factor (auto-adapts to thermal/PPT or kernel optimizations)
    float latency_scale = 1.0f;

    static VerifyCostModel post_opt_v2(bool direct_ple_io = false) noexcept {
        VerifyCostModel m;
        m.mode = Mode::ThreeRegime;
        m.direct_ple = direct_ple_io;
        return m;
    }

    static VerifyCostModel post_opt_six_param(bool direct_ple_io = false) noexcept {
        VerifyCostModel m;
        m.mode = Mode::SixParam;
        m.direct_ple = direct_ple_io;
        return m;
    }

    // Legacy pre-9982c20 baseline fit (#24, includes N=7->8 cliff; useful for cliff-pruning tests)
    static VerifyCostModel baseline_v1(bool direct_ple_io = false) noexcept {
        VerifyCostModel m;
        m.mode = Mode::ThreeRegime;
        m.direct_ple = direct_ple_io;
        m.base_n1_ms = 45.20f;
        m.ctx_n1_per_1k_ms = 1.00f;
        m.ms_per_expert = 0.01569f;
        m.ctx_per_1k_ms = 3.19f;
        m.direct_ple_per_tok_ms = 0.752f;
        m.r1_base_ms = 45.10f;
        m.r1_slope_ms = 3.732f;
        m.r2_base_ms = 59.10f;
        m.r2_slope_ms = 4.260f;
        m.bump_n8_ms = 3.77f;
        m.r3_base_ms = 77.88f;
        m.r3_slope_ms = 1.777f;
        m.sp_base_ms = 33.87f;
        m.sp_ms_per_expert = 0.01565f;
        m.sp_slope_le8_ms = 5.017f;
        m.sp_slope_gt8_ms = 2.123f;
        m.sp_bump_n8_ms = 1.71f;
        m.sp_ctx_per_1k_ms = 3.17f;
        m.sp_direct_ple_ms = 0.747f;
        m.sampled_radix_extra_ms = 0.0f;
        return m;
    }

    static VerifyCostModel baseline_six_param(bool direct_ple_io = false) noexcept {
        VerifyCostModel m = baseline_v1(direct_ple_io);
        m.mode = Mode::SixParam;
        return m;
    }

    static VerifyCostModel optimized_p1_projected(bool direct_ple_io = false) noexcept {
        return post_opt_v2(direct_ple_io);
    }

    // Empirical MTP trunk latency delta relative to Q8_G64 (54.1 MiB) on gfx1103:
    // Q4_G64 (28.5 MiB) saves ~0.31 ms/draft step (#61 frontier b=1: 2.011 -> 1.702 ms).
    static constexpr float trunk_delta_ms(int mtp_bits) noexcept {
        if (mtp_bits == 4) return -0.31f;
        if (mtp_bits == 16) return 0.60f;
        if (mtp_bits == 32) return 1.85f;
        return 0.0f;  // Q8_G64 reference
    }

    void set_screen_head(bool use_screen, int mtp_bits = 4) noexcept {
        const float d_trunk = trunk_delta_ms(mtp_bits);
        draft_base_ms = std::clamp((use_screen ? 1.80f : 2.25f) + d_trunk, 1.10f, 6.00f);
        draft_extra_branch_ms = use_screen ? 0.35f : 0.38f;
        refresh_base_ms = draft_base_ms;
        refresh_per_tok_ms = use_screen ? 0.28f : 0.35f;
    }

    // Dynamically scales draft & refresh costs from active adaptive S8_K vocab size M and MTP trunk precision (4/8/16/32-bit).
    void set_adaptive_vocab(int active_rows, int mtp_bits = 4) noexcept {
        if (active_rows <= 0) return;
        const float m_ratio = static_cast<float>(active_rows) / 16384.0f;
        // #61 24K S8_K (m_ratio=1.5): Q8_G64 = 2.011 ms (1.28 + 0.491*1.5 = 2.017), Q4_G64 = 1.702 ms (0.97 + 0.491*1.5 = 1.707).
        draft_base_ms = std::clamp(1.28f + trunk_delta_ms(mtp_bits) + 0.491f * m_ratio, 1.10f, 6.00f);
        draft_extra_branch_ms = std::clamp(0.36f + 0.10f * m_ratio, 0.38f, 0.85f);
        // With n>=2 grouped MTP MoE + dead-row masking, refresh(k) runs 1 active-path body + 1 head_top4(1).
        refresh_base_ms = draft_base_ms;
        refresh_per_tok_ms = 0.28f;
    }

    // Graphed N=1 MTP step + GPU radix sampler removes 993 KiB D2H, CPU make_dist, and separate draft_seed_root.
    void set_n1_gpu_fused(bool on) noexcept {
        n1_fallback_extra_ms = on ? 0.35f : 2.25f;
        n1_sampled_d2h_ms = on ? sampled_radix_extra_ms : 2.50f;
    }

    float predict_tree_overhead_ms(int N, bool is_sampled = false) const noexcept {
        const int n_clamp = N < 2 ? 2 : (N > 16 ? 16 : N);
        return tree_overhead_ms + tree_overhead_per_tok_ms * static_cast<float>(n_clamp) +
               (is_sampled ? tree_sampled_extra_ms : 0.0f);
    }

    float predict_verify_ms_unscaled(int N, float E_unique_total, int ctx_pos,
                                     bool is_branching = false, bool is_sampled = false) const noexcept {
        const float L_k = std::min(static_cast<float>(std::max(0, ctx_pos)), ctx_cap_tokens) * 0.001f;
        if (N <= 1) {
            return base_n1_ms + ctx_n1_per_1k_ms * L_k;
        }
        const int n_clamp = N > 16 ? 16 : N;
        const float E = std::max(0.0f, E_unique_total);
        const float ple_extra = direct_ple ? static_cast<float>(std::max(0, n_clamp - 2)) : 0.0f;
        const float branch_extra = is_branching ? predict_tree_overhead_ms(n_clamp, is_sampled) : 0.0f;
        const float sample_extra = is_sampled ? sampled_radix_extra_ms : 0.0f;

        if (mode == Mode::SixParam) {
            const float n_le8 = static_cast<float>(n_clamp < 8 ? n_clamp : 8);
            const float n_gt8 = static_cast<float>(n_clamp > 8 ? (n_clamp - 8) : 0);
            const float b8 = (n_clamp == 8) ? sp_bump_n8_ms : 0.0f;
            return sp_base_ms + sp_ms_per_expert * E + sp_slope_le8_ms * n_le8 + sp_slope_gt8_ms * n_gt8 + b8 +
                   sp_ctx_per_1k_ms * L_k + sp_direct_ple_ms * ple_extra + branch_extra + sample_extra;
        }

        const float common = ms_per_expert * E + ctx_per_1k_ms * L_k + direct_ple_per_tok_ms * ple_extra + branch_extra + sample_extra;
        if (n_clamp <= 4) {
            return r1_base_ms + r1_slope_ms * static_cast<float>(n_clamp - 2) + common;
        }
        if (n_clamp <= 8) {
            const float b8 = (n_clamp == 8) ? bump_n8_ms : 0.0f;
            return r2_base_ms + r2_slope_ms * static_cast<float>(n_clamp - 5) + b8 + common;
        }
        return r3_base_ms + r3_slope_ms * static_cast<float>(n_clamp - 9) + common;
    }

    float predict_verify_ms(int N, float E_unique_total, int ctx_pos,
                            bool is_branching = false, bool is_sampled = false) const noexcept {
        return predict_verify_ms_unscaled(N, E_unique_total, ctx_pos, is_branching, is_sampled) * latency_scale;
    }

    float predict_draft_batch_ms(int batch_b) const noexcept {
        if (batch_b <= 0) return 0.0f;
        const int b = batch_b > 4 ? 4 : batch_b;
        return (draft_base_ms + draft_extra_branch_ms * static_cast<float>(b - 1)) * latency_scale;
    }

    float predict_refresh_ms(float expected_keep) const noexcept {
        const float k = expected_keep < 1.0f ? 1.0f : expected_keep;
        return (refresh_base_ms + refresh_per_tok_ms * k) * latency_scale;
    }

    float predict_round_ms(int N, float E_unique_total, int ctx_pos, bool is_branching,
                           float draft_ms_total, float expected_keep, bool is_sampled = false) const noexcept {
        return draft_ms_total + predict_verify_ms(N, E_unique_total, ctx_pos, is_branching, is_sampled) +
               predict_refresh_ms(expected_keep) + round_overhead_ms;
    }

    void update_latency_scale(float actual_verify_ms, float predicted_verify_unscaled_ms, float ema_alpha = 0.10f) noexcept {
        if (actual_verify_ms <= 5.0f || predicted_verify_unscaled_ms <= 5.0f) return;
        const float obs = std::clamp(actual_verify_ms / predicted_verify_unscaled_ms, 0.55f, 1.65f);
        latency_scale = std::clamp((1.0f - ema_alpha) * latency_scale + ema_alpha * obs, 0.65f, 1.50f);
    }
};

// =============================================================================
// 4. DraftCalibrator (MTP Top-K & Suffix/Numeric Probability Calibration)
// =============================================================================
//
// Calibrates raw MTP draft head softmax probabilities to expected target acceptance probability:
//   - At T = 1.0, Platt map sigmoid(0.65 * logit(p) - 0.62) matches BENCHMARK.md §3.2's
//     7,026-token coding-agent bins (0.985 -> 0.89, 0.935 -> 0.75, 0.80 -> 0.57,
//     0.60 -> 0.41, 0.375 -> 0.28, 0.15 -> 0.15).
//   - At T = 0 (greedy), shifts smoothly to steeper map (a_greedy = 0.82, b_greedy = 0.00).
//   - Tail cap prevents Platt inflation of tiny probabilities (p < 0.05) on sibling ranks.
//   - Online EMA eta_ema in [0.60, 1.35] adapts dynamically to sequence-specific drafter fidelity.

struct DraftCalibrator {
    // Platt parameters for greedy (T = 0) vs stochastic (T = 1.0, calibrated for top_p=0.95/top_k=20; eta_ema adapts to flatter tails)
    float platt_a_greedy = 0.82f;
    float platt_b_greedy = 0.00f;
    float platt_a_t1 = 0.72f;
    float platt_b_t1 = -0.35f;

    // Temperature-aware sibling rank attenuation:
    //   - At T = 0 (greedy), target is a point mass at argmax so non-primary ranks accept less often unless near-tied.
    //   - At T = 1.0 (stochastic), target genuinely samples rank-1/rank-2 mass proportional to draft softmax.
    float sib_rank_scale_greedy[DraftTopK::kMaxK] = {1.00f, 0.72f, 0.55f, 0.40f};
    float sib_rank_scale[DraftTopK::kMaxK] = {1.00f, 0.72f, 0.58f, 0.45f};
    float entropy_damp = 0.06f;      // mild damping when H > 2.0 nats
    float tail_cap_stoch = 0.95f;    // max p_hat / p_raw for stochastic or sibling ranks
    float tail_cap_greedy_r0 = 1.15f;// greedy rank-1 can accept slightly above raw draft softmax

    // Online sequence calibration multiplier
    float eta_ema = 1.00f;
    float eta_min = 0.60f;
    float eta_max = 1.35f;

    // Suffix / numeric calibration parameters
    float numeric_base_prob = 0.90f;
    float numeric_cont_prob = 0.93f;
    float numeric_step_decay = 0.985f;
    float suffix_step_decay = 0.985f;
    float eta_sfx_ema = 1.00f;

    void reset_sequence() noexcept {
        eta_ema = 1.00f;
        eta_sfx_ema = 1.00f;
    }

    // Calibrates truncated-softmax Platt bias when drafting over an M-row adaptive draft vocabulary (M < V).
    void set_adaptive_vocab(int active_rows, int full_vocab = 248320) noexcept {
        if (active_rows <= 0 || full_vocab <= 0 || active_rows >= full_vocab) {
            platt_b_greedy = 0.00f;
            platt_b_t1 = -0.35f;
            return;
        }
        const float ref_log = std::log(static_cast<float>(full_vocab) / 16384.0f);
        const float cur_log = std::log(static_cast<float>(full_vocab) / static_cast<float>(active_rows));
        const float scale = (ref_log > 1e-4f) ? std::clamp(cur_log / ref_log, 0.0f, 1.5f) : 0.0f;
        platt_b_greedy = -0.22f * scale;
        platt_b_t1 = -0.35f - 0.17f * scale;
    }

    static inline float sigmoidf_safe(float x) noexcept {
        if (x >= 16.0f) return 1.0f;
        if (x <= -16.0f) return 0.0f;
        return 1.0f / (1.0f + std::exp(-x));
    }

    static inline float temp_eff_weight(float target_temp) noexcept {
        if (target_temp <= 0.0f) return 0.0f;
        // Softmax sharpness saturates super-linearly as T -> 0: T^1.5 matches empirical Stage 2 acceptance
        // across T=0.0 (0.00), T=0.3 (0.164 -> ~84% greedy), T=0.7 (0.586), and T=1.0 (1.00) while preserving
        // exact calibrated endpoints at T=0.0 and T=1.0.
        if (target_temp <= 1.0f) return target_temp * std::sqrt(target_temp);
        return std::min(1.5f, target_temp);
    }

    // Calibrates raw draft top-K probabilities into expected target acceptance probabilities p_hat[0..count-1].
    void calibrate(const DraftTopK& dk, float target_temp, float p_hat_out[DraftTopK::kMaxK]) const noexcept {
        for (int r = 0; r < DraftTopK::kMaxK; ++r) p_hat_out[r] = 0.0f;
        const int cnt = std::clamp(dk.count, 0, DraftTopK::kMaxK);
        if (cnt <= 0) return;

        const float w_stoch = temp_eff_weight(target_temp);
        const float w_a = std::min(w_stoch, 1.0f);
        const float a = platt_a_greedy + (platt_a_t1 - platt_a_greedy) * w_a;
        const float b = platt_b_greedy + (platt_b_t1 - platt_b_greedy) * w_stoch;
        // Smoothly interpolate rank-0 tail cap across T in [0, 1] (eliminates jump discontinuity at T -> 0+).
        const float cap_r0 = tail_cap_greedy_r0 + (tail_cap_stoch - tail_cap_greedy_r0) * w_a;

        const float h_excess = std::max(0.0f, dk.entropy - 2.0f);
        const float h_factor = (h_excess > 0.0f && entropy_damp > 0.0f) ? std::exp(-entropy_damp * h_excess) : 1.0f;

        float sum_hat = 0.0f;
        for (int r = 0; r < cnt; ++r) {
            if (dk.ids[r] < 0) continue;
            const float pr = std::clamp(dk.probs[r], 0.0f, 1.0f);
            if (pr <= 1e-6f) continue;

            const float pc = std::clamp(pr, 1e-5f, 1.0f - 1e-5f);
            const float logit_p = std::log(pc / (1.0f - pc));
            const float p_platt = sigmoidf_safe(a * logit_p + b);
            const float cap = (r == 0) ? cap_r0 : tail_cap_stoch;
            float ph = std::min(p_platt, pr * cap);
            const float sib_sc = sib_rank_scale_greedy[r] + (sib_rank_scale[r] - sib_rank_scale_greedy[r]) * w_a;
            ph *= sib_sc * h_factor * eta_ema;
            ph = std::clamp(ph, 0.0f, 0.992f);
            p_hat_out[r] = ph;
            sum_hat += ph;
        }
        // Mutual exclusivity across distinct siblings of the same parent: sum <= 0.995
        if (sum_hat > 0.995f) {
            const float inv = 0.995f / sum_hat;
            for (int r = 0; r < cnt; ++r) p_hat_out[r] *= inv;
        }
    }

    // Calibrated conditional acceptance probability P(match_k | match_0..k-1) for step `step_idx`
    // (0-based) of a suffix/numeric chain. Because reach_prob multiplies these step-by-step,
    // conditioning on prior steps matching increases effective match length to m_eff = m + k,
    // bounded by natural span-termination hazard (~8%/tok, gentle taper after k >= 6).
    float suffix_step_prob(int match_len, int step_idx, bool is_numeric) const noexcept {
        const int k = step_idx > 0 ? step_idx : 0;
        float base = 0.0f;
        if (is_numeric) {
            base = (k == 0) ? numeric_base_prob : (numeric_cont_prob * std::pow(numeric_step_decay, static_cast<float>(k - 1)));
        } else {
            if (match_len < 3) return 0.0f;
            const int m_eff = match_len + k;
            if (m_eff == 3) base = 0.55f;
            else if (m_eff == 4) base = 0.72f;
            else if (m_eff == 5) base = 0.82f;
            else base = std::min(0.92f, 0.82f + 0.03f * static_cast<float>(m_eff - 5));
            if (k >= 6) base *= std::pow(suffix_step_decay, static_cast<float>(k - 5));
        }
        return std::clamp(base * eta_sfx_ema, 0.0f, 0.96f);
    }

    void update_eta(int actual_accepted_drafts, float predicted_expected_acc, float ema_alpha = 0.08f) noexcept {
        if (predicted_expected_acc < 0.25f) return;
        const float obs = std::clamp(static_cast<float>(actual_accepted_drafts) / predicted_expected_acc, 0.35f, 1.80f);
        eta_ema = std::clamp((1.0f - ema_alpha) * eta_ema + ema_alpha * obs, eta_min, eta_max);
    }
};

// =============================================================================
// 5. DynamicMtpPolicy (Dinkelbach Best-First Tree Expansion + Pruning)
// =============================================================================
//
// Zero-allocation per-round state machine maximizing steady-state throughput:
//     lambda* = max_T  (1 + sum_{v != 0} R(v)) / (T_draft(T) + T_verify(N, E_uniq, L) + T_refresh + T_ovh)
//
// Round workflow:
//   1. begin_round(root_tok, root_draft, em, ctx_pos, budget_n, temp, root_suffix)
//      - Initializes root 0, inserts root's 0-ms-draft MTP top-4 + optional root suffix chain,
//        and greedily admits positive-Dinkelbach-surplus children.
//   2. Loop:
//        int parents[4], b = 0;
//        if (!select_next_frontier_batch(em, ctx_pos, parents, b)) break;
//        // Execute ONE batched MTP(b) forward pass on GPU for parents[0..b-1] -> DraftTopK res[4]
//        int admitted[16], n_adm = 0;
//        apply_frontier_results(parents, res, b, em, ctx_pos, admitted, n_adm);
//        // Optional: for each newly admitted slot, probe SuffixDrafter::propose_after() and call
//        //           graft_suffix_chain(admitted[i], prop, em, ctx_pos) for 0-ms suffix extension!
//   3. finalize_and_prune(em, ctx_pos)
//      - Runs exact post-draft bottom-up leaf & subtree pruning (handles non-concave N=7->8 verify
//        cliff and reclaims tree_overhead_ms when pruning a weak branch returns to linear!),
//        then runs Heavy-Child-Last DFS relabeling guaranteeing max_gdn_slots <= 3.
//   4. After GPU verify + commit:
//        observe_round(keep, tree().n, actual_round_ms, actual_verify_ms)

struct DynamicMtpPolicyConfig {
    int max_n = 16;                  // hard tree node budget (1..16)
    int min_n = 1;                   // 1 = allow fallback to graphed B=1 decode on flat distributions
    int max_batch_width = 4;         // max parallel leaves in one batched MTP(b) call (1..4)
    int max_siblings_per_node = 3;   // max children per parent when allow_branching == true (1..4)
    int lookahead_steps = 3;         // multi-step lookahead to bridge non-concave cliffs (N=7->8)
    int ple_conv_k = 4;              // Qwen4 PLE dilated conv kernel width
    int ple_conv_dil = 3;            // Qwen4 PLE dilated conv dilation
    bool allow_branching = true;     // false => dynamic linear chain (M <= 16)
    bool allow_suffix_graft = true;  // allow 0-ms-draft suffix/numeric chains inside the tree
    bool uniform_expert_baseline = false;  // true => ignore token/sibling expert model (use uniform prior_seq_delta_experts for A/B)
    float min_cand_reach = 0.04f;    // floor on reach_prob to enter candidate pool
    float lambda_init = 0.036f;      // initial steady-state throughput estimate (36 tok/s)
    float lambda_min = 0.015f;       // clamp floor (15 tok/s)
    float lambda_max = 0.140f;       // clamp ceiling (140 tok/s)
    float ema_alpha_lambda = 0.06f;  // online EMA smoothing for lambda
    float alpha_prior_init = 0.72f;  // initial expected next-step acceptance of a drafted leaf
};

class DynamicMtpPolicy {
public:
    static constexpr int kMaxNodes = Tree16Host::kMaxNodes;
    static constexpr int kMaxCandidates = 64;
    static constexpr int kMaxBatch = 4;

    using Config = DynamicMtpPolicyConfig;

    struct RoundSummary {
        int final_n = 1;
        int mtp_batch_calls = 0;
        int mtp_rows_drafted = 0;
        int suffix_nodes_admitted = 0;
        int pruned_nodes = 0;
        bool is_linear = true;
        int max_gdn_slots = 0;
        float expected_acc = 0.0f;
        float est_e_unique = 320.0f;
        float est_draft_ms = 0.0f;
        float est_verify_ms = 0.0f;
        float est_verify_unscaled_ms = 0.0f;
        float est_round_ms = 0.0f;
    };

    DynamicMtpPolicy() = default;
    explicit DynamicMtpPolicy(const Config& cfg, const VerifyCostModel& cost = VerifyCostModel::post_opt_v2()) noexcept
        : cfg_(cfg), cost_(cost) {
        reset_sequence();
    }

    Config& config() noexcept { return cfg_; }
    const Config& config() const noexcept { return cfg_; }
    VerifyCostModel& cost_model() noexcept { return cost_; }
    const VerifyCostModel& cost_model() const noexcept { return cost_; }
    DraftCalibrator& calibrator() noexcept { return cal_; }
    const DraftCalibrator& calibrator() const noexcept { return cal_; }

    const Tree16Host& tree() const noexcept { return tree_; }
    const RoundSummary& last_summary() const noexcept { return summary_; }
    float lambda_tok_per_ms() const noexcept { return lambda_; }
    float alpha_prior() const noexcept { return alpha_prior_; }

    void set_lambda_tok_per_ms(float lam) noexcept {
        lambda_ = std::clamp(lam, cfg_.lambda_min, cfg_.lambda_max);
        custom_priors_ = true;
    }

    void set_alpha_prior(float a) noexcept {
        alpha_prior_ = std::clamp(a, 0.25f, 0.96f);
        custom_priors_ = true;
    }

    // Re-seeds temperature-dependent acceptance/throughput EMAs on a mid-generation temperature
    // switch (e.g. T=1.0 -> T=0.3 after </think>), while preserving hardware latency_scale.
    void on_temperature_change(float new_temp) noexcept {
        const float w = std::min(1.0f, DraftCalibrator::temp_eff_weight(new_temp));
        const float lam_prior = cfg_.lambda_init + 0.009f * (1.0f - w);
        const float alpha_prior = (cfg_.alpha_prior_init - 0.04f) + 0.10f * (1.0f - w);
        lambda_ = std::clamp(lam_prior, cfg_.lambda_min, cfg_.lambda_max);
        alpha_prior_ = std::clamp(alpha_prior, 0.35f, 0.92f);
        cal_.reset_sequence();
        last_observed_temp_ = new_temp;
        have_observed_temp_ = true;
        round_temp_ = new_temp;
        custom_priors_ = false;
    }

    void set_stop_tokens(const int* ids, int n) noexcept {
        n_stop_ = 0;
        if (!ids || n <= 0) return;
        for (int i = 0; i < n && n_stop_ < kMaxStopTokens; ++i) {
            if (ids[i] < 0) continue;
            bool dup = false;
            for (int j = 0; j < n_stop_; ++j) {
                if (stop_ids_[j] == ids[i]) { dup = true; break; }
            }
            if (!dup) stop_ids_[n_stop_++] = ids[i];
        }
    }

    bool is_stop_token(int32_t tok) const noexcept {
        for (int i = 0; i < n_stop_; ++i) {
            if (stop_ids_[i] == tok) return true;
        }
        return false;
    }

    void set_phase_boundary_tokens(int32_t a, int32_t b) noexcept {
        phase_toks_[0] = a;
        phase_toks_[1] = b;
    }

    bool is_leaf_only_token(int32_t tok) const noexcept {
        if (is_stop_token(tok)) return true;
        return tok >= 0 && (tok == phase_toks_[0] || tok == phase_toks_[1]);
    }

    void reset_sequence() noexcept {
        lambda_ = std::clamp(cfg_.lambda_init, cfg_.lambda_min, cfg_.lambda_max);
        alpha_prior_ = std::clamp(cfg_.alpha_prior_init, 0.25f, 0.96f);
        cal_.reset_sequence();
        tree_.clear();
        ws_.clear();
        summary_ = RoundSummary{};
        have_observed_temp_ = false;
        last_observed_temp_ = 0.0f;
        custom_priors_ = false;
    }

    // Soft turn boundary: preserves warm hardware latency_scale, temperature state, and ~85% of session EMAs
    // across multi-turn conversations instead of wiping to cold defaults on every turn.
    void on_new_turn() noexcept {
        cal_.eta_ema = std::clamp(0.85f * cal_.eta_ema + 0.15f * 1.00f, cal_.eta_min, cal_.eta_max);
        cal_.eta_sfx_ema = std::clamp(0.80f * cal_.eta_sfx_ema + 0.20f * 1.00f, 0.65f, 1.15f);
        lambda_ = std::clamp(0.90f * lambda_ + 0.10f * cfg_.lambda_init, cfg_.lambda_min, cfg_.lambda_max);
        alpha_prior_ = std::clamp(0.90f * alpha_prior_ + 0.10f * cfg_.alpha_prior_init, 0.25f, 0.96f);
        tree_.clear();
        ws_.clear();
        summary_ = RoundSummary{};
    }

    // -------------------------------------------------------------------------
    // Step 1: Begin a new speculative round from `root_tok` and its already-computed
    // refresh draft distribution `root_draft` (0 ms extra draft cost).
    // -------------------------------------------------------------------------
    void begin_round(int32_t root_tok,
                     const DraftTopK& root_draft,
                     const ExpertCostModel& em,
                     int ctx_pos,
                     int budget_n,
                     float target_temp,
                     const SuffixProposal* root_suffix = nullptr) noexcept {
        if (have_observed_temp_ && std::fabs(target_temp - last_observed_temp_) > 1e-4f) {
            on_temperature_change(target_temp);
        } else if (!have_observed_temp_) {
            if (!custom_priors_) {
                on_temperature_change(target_temp);
            } else {
                last_observed_temp_ = target_temp;
                have_observed_temp_ = true;
            }
        }
        tree_.clear();
        summary_ = RoundSummary{};
        cand_count_ = 0;
        for (int i = 0; i < kMaxNodes; ++i) {
            child_count_[i] = 0;
            primary_child_prob_[i] = 0.0f;
            mtp_done_[i] = false;
        }

        round_budget_ = std::clamp(budget_n, 1, std::clamp(cfg_.max_n, 1, kMaxNodes));
        round_min_n_ = std::clamp(cfg_.min_n, 1, round_budget_);
        round_temp_ = target_temp;
        round_ctx_pos_ = ctx_pos;
        round_draft_ms_ = 0.0f;
        round_has_branch_ = false;

        // Initialize root slot 0 (already evaluated by prior refresh!).
        tree_.n = 1;
        tree_.token_id[0] = root_tok;
        tree_.parent[0] = -1;
        tree_.depth[0] = 0;
        tree_.reach_prob[0] = 1.0f;
        tree_.cond_prob[0] = 1.0f;
        tree_.raw_prob[0] = 1.0f;
        tree_.sib_rank[0] = 0;
        tree_.src[0] = 0;
        mtp_done_[0] = true;

        em.begin_window(ws_, root_tok);
        est_e_tot_ = static_cast<float>(ExpertCostModel::kExpertsPerTok);

        // Push root's 0-ms-draft MTP top-K candidates into pool.
        push_mtp_candidates(0, root_draft);

        // Greedily admit profitable root children (and optional 0-ms root suffix chain).
        if (cfg_.allow_suffix_graft && root_suffix && root_suffix->count > 0) {
            graft_suffix_chain(0, *root_suffix, em, ctx_pos);
        }
        int dummy_adm[kMaxNodes];
        int dummy_n = 0;
        admit_profitable_from_pool(em, ctx_pos, dummy_adm, dummy_n);
    }

    // -------------------------------------------------------------------------
    // Graft a 0-ms-draft suffix or numeric continuation chain starting at `anchor_slot`.
    // May be called at root (done automatically in begin_round) or after admitting an MTP
    // node when SuffixDrafter::propose_after() hits.
    // Returns the number of newly added suffix/numeric nodes.
    // -------------------------------------------------------------------------
    int graft_suffix_chain(int anchor_slot,
                           const SuffixProposal& prop,
                           const ExpertCostModel& em,
                           int ctx_pos) noexcept {
        if (!cfg_.allow_suffix_graft || prop.count <= 0) return 0;
        if (anchor_slot < 0 || anchor_slot >= tree_.n) return 0;
        if (anchor_slot > 0 && is_leaf_only_token(tree_.token_id[anchor_slot])) return 0;

        int added = 0;
        int cur_parent = anchor_slot;
        const int max_steps = std::min(prop.count, SuffixProposal::kMaxLen);

        for (int step = 0; step < max_steps && tree_.n < round_budget_; ++step) {
            const int32_t tok = prop.toks[step];
            if (tok < 0) break;
            const float cp = cal_.suffix_step_prob(prop.match_len, step, prop.is_numeric);
            if (cp <= 1e-4f) break;

            // If this exact (cur_parent, tok) is already in the tree, boost its probability
            // via max(p_existing, p_sfx) and keep walking down the chain!
            const int existing = find_child_in_tree(cur_parent, tok);
            if (existing >= 0) {
                if (cp > tree_.cond_prob[existing]) {
                    tree_.cond_prob[existing] = cp;
                    tree_.reach_prob[existing] = tree_.reach_prob[cur_parent] * cp;
                    if (tree_.sib_rank[existing] == 0 && cp > primary_child_prob_[cur_parent]) {
                        primary_child_prob_[cur_parent] = cp;
                    }
                }
                cur_parent = existing;
                if (is_leaf_only_token(tok)) break;
                continue;
            }

            // Respect linear-only or sibling-cap rules.
            const int max_sibs = cfg_.allow_branching ? std::clamp(cfg_.max_siblings_per_node, 1, 4) : 1;
            if (child_count_[cur_parent] >= max_sibs) break;

            const float reach = tree_.reach_prob[cur_parent] * cp;
            if (reach < cfg_.min_cand_reach && tree_.n >= round_min_n_) break;

            const bool is_sib = (child_count_[cur_parent] > 0);
            const float p_prim = is_sib ? std::max(1e-4f, primary_child_prob_[cur_parent]) : cp;
            const float dE = eval_delta_experts(em, ws_, cur_parent, tok, cp, p_prim);
            const bool next_br = round_has_branch_ || is_sib;
            const float dt_ver =
                eff_verify_ms(tree_.n + 1, est_e_tot_ + dE, ctx_pos, next_br) -
                eff_verify_ms(tree_.n, est_e_tot_, ctx_pos, round_has_branch_);

            // Look ahead up to 2 more suffix steps to cross non-concave cliffs (e.g. N=7->8)
            // since suffix continuations also have 0 draft cost!
            float best_surplus = effective_gain(reach) - lambda_ * dt_ver;
            if (best_surplus <= 0.0f && step + 1 < max_steps && tree_.n + 2 <= round_budget_) {
                float cum_gain = effective_gain(reach);
                float sim_e = est_e_tot_ + dE;
                float sim_r = reach;
                int sim_n = tree_.n + 1;
                const int la_lim = std::min(max_steps - 1 - step, std::min(cfg_.lookahead_steps - 1, round_budget_ - sim_n));
                for (int h = 1; h <= la_lim; ++h) {
                    const float cp_h = cal_.suffix_step_prob(prop.match_len, step + h, prop.is_numeric);
                    sim_r *= cp_h;
                    cum_gain += effective_gain(sim_r);
                    sim_e += eval_unseen_delta_experts(em, sim_n, false, false, 0.0f);
                    ++sim_n;
                    const float cum_dt =
                        eff_verify_ms(sim_n, sim_e, ctx_pos, next_br) -
                        eff_verify_ms(tree_.n, est_e_tot_, ctx_pos, round_has_branch_);
                    const float s_h = cum_gain - lambda_ * cum_dt;
                    if (s_h > best_surplus) best_surplus = s_h;
                }
            }

            if (best_surplus <= 0.0f && tree_.n >= round_min_n_) break;

            const int8_t src_tag = prop.is_numeric ? int8_t(2) : int8_t(1);
            const int nid = append_tree_node(cur_parent, tok, cp, cp, reach, src_tag, em, dE);
            if (nid < 0) break;
            ++summary_.suffix_nodes_admitted;
            ++added;
            cur_parent = nid;
            if (is_leaf_only_token(tok)) break;
        }
        return added;
    }

    // -------------------------------------------------------------------------
    // Step 2a: Choose the next frontier batch of leaves (b in 1..4) to expand via ONE
    // batched MTP(b) call. Returns false when stopping drafting is throughput-optimal!
    // -------------------------------------------------------------------------
    bool select_next_frontier_batch(const ExpertCostModel& em,
                                    int ctx_pos,
                                    int out_parent_slots[kMaxBatch],
                                    int& out_b) const noexcept {
        out_b = 0;
        if (tree_.n >= round_budget_) return false;

        // Collect expandable frontier leaves:
        //   - not yet MTP-expanded (!mtp_done_[u])
        //   - parent was MTP-expanded (so d_Rtree[parent[u]] holds valid hidden state!)
        //   - has no children yet (don't waste MTP calls re-expanding suffix-covered internal nodes)
        //   - depth < round_budget_ - 1
        int frontier[kMaxNodes];
        int fn = 0;
        for (int u = 1; u < tree_.n; ++u) {
            if (mtp_done_[u]) continue;
            if (is_leaf_only_token(tree_.token_id[u])) continue;
            const int p = tree_.parent[u];
            if (p < 0 || !mtp_done_[p]) continue;
            if (child_count_[u] > 0) continue;
            if (tree_.depth[u] >= round_budget_ - 1) continue;
            frontier[fn++] = u;
        }
        if (fn == 0) return false;

        // Sort frontier by descending reach_prob.
        for (int i = 0; i < fn; ++i) {
            for (int j = i + 1; j < fn; ++j) {
                if (tree_.reach_prob[frontier[j]] > tree_.reach_prob[frontier[i]]) {
                    const int tmp = frontier[i];
                    frontier[i] = frontier[j];
                    frontier[j] = tmp;
                }
            }
        }

        const int max_b_cfg = cfg_.allow_branching ? std::clamp(cfg_.max_batch_width, 1, kMaxBatch) : 1;
        const int max_b = std::min(max_b_cfg, std::min(fn, round_budget_ - tree_.n));
        if (max_b <= 0) return false;

        int best_b = 0;
        float best_surplus = 0.0f;
        const bool is_sampled = (round_temp_ > 0.0f);
        const float cur_ver_ms = cost_.predict_verify_ms(tree_.n, est_e_tot_, ctx_pos, round_has_branch_, is_sampled);
        const int la_steps = std::clamp(cfg_.lookahead_steps, 1, 4);

        for (int b = 1; b <= max_b; ++b) {
            // Evaluate cumulative Dinkelbach surplus over h = 1..la_steps of expanding these `b` arms
            // in parallel (bridges non-concave verify steps like N=7->8!).
            float cum_gain = 0.0f;
            float cum_draft_ms = 0.0f;
            float sim_e = est_e_tot_;
            int sim_n = tree_.n;
            float arm_reach[kMaxBatch];
            for (int i = 0; i < b; ++i) arm_reach[i] = tree_.reach_prob[frontier[i]];

            float b_best_surplus = -1e30f;
            for (int h = 1; h <= la_steps; ++h) {
                // Count how many of the `b` arms can still step forward within remaining budget.
                int active_b = 0;
                for (int i = 0; i < b; ++i) {
                    if (sim_n + active_b >= round_budget_) break;
                    if (tree_.depth[frontier[i]] + h >= round_budget_) continue;
                    // On step h == 1 we MUST include all b requested leaves; on h >= 2 only include
                    // arms whose expected continuation is individually plausible.
                    if (h == 1 || arm_reach[i] * alpha_prior_ >= cfg_.min_cand_reach) {
                        ++active_b;
                    }
                }
                if (active_b <= 0) break;

                cum_draft_ms += cost_.predict_draft_batch_ms(active_b);
                int stepped = 0;
                for (int i = 0; i < b && stepped < active_b; ++i) {
                    if (tree_.depth[frontier[i]] + h >= round_budget_) continue;
                    if (h > 1 && arm_reach[i] * alpha_prior_ < cfg_.min_cand_reach) continue;
                    arm_reach[i] *= alpha_prior_;
                    cum_gain += effective_gain(arm_reach[i]);
                    // Parallel arm i >= 1 at the same depth is a subtree cousin (empirical ratio 0.72)!
                    const bool is_cousin = (stepped > 0);
                    sim_e += eval_unseen_delta_experts(em, sim_n, false, is_cousin, 0.0f);
                    ++sim_n;
                    ++stepped;
                }

                const float sim_ver_ms = cost_.predict_verify_ms(sim_n, sim_e, ctx_pos, round_has_branch_ || (b > 1), is_sampled);
                const float surplus_h = cum_gain - lambda_ * (cum_draft_ms + (sim_ver_ms - cur_ver_ms));
                if (surplus_h > b_best_surplus) b_best_surplus = surplus_h;
            }

            if (b_best_surplus > best_surplus) {
                best_surplus = b_best_surplus;
                best_b = b;
            }
        }

        if (best_b <= 0) return false;
        for (int i = 0; i < best_b; ++i) out_parent_slots[i] = frontier[i];
        out_b = best_b;
        return true;
    }

    // -------------------------------------------------------------------------
    // Step 2b: Apply the DraftTopK results of batched MTP(b) for `parent_slots[0..b-1]`,
    // push new children into candidate pool, and greedily admit positive-surplus nodes.
    // Returns the number of newly admitted nodes (written to `out_admitted[0..out_n_admitted-1]`).
    // -------------------------------------------------------------------------
    int apply_frontier_results(const int parent_slots[kMaxBatch],
                               const DraftTopK results[kMaxBatch],
                               int b,
                               const ExpertCostModel& em,
                               int ctx_pos,
                               int* out_admitted = nullptr,
                               int* out_n_admitted = nullptr) noexcept {
        if (out_n_admitted) *out_n_admitted = 0;
        if (b <= 0) return 0;
        const int nb = b > kMaxBatch ? kMaxBatch : b;

        round_draft_ms_ += cost_.predict_draft_batch_ms(nb);
        ++summary_.mtp_batch_calls;
        summary_.mtp_rows_drafted += nb;

        for (int i = 0; i < nb; ++i) {
            const int p = parent_slots[i];
            if (p < 0 || p >= tree_.n) continue;
            mtp_done_[p] = true;
            push_mtp_candidates(p, results[i]);
        }

        int local_adm[kMaxNodes];
        int local_n = 0;
        admit_profitable_from_pool(em, ctx_pos, local_adm, local_n);
        if (out_admitted && out_n_admitted) {
            for (int i = 0; i < local_n; ++i) out_admitted[i] = local_adm[i];
            *out_n_admitted = local_n;
        }
        return local_n;
    }

    // -------------------------------------------------------------------------
    // Step 3: Exact bottom-up post-draft leaf & subtree pruning + Heavy-Child-Last DFS
    // relabeling (guarantees max_gdn_slots <= 3 for all N <= 16 trees).
    // -------------------------------------------------------------------------
    const Tree16Host& finalize_and_prune(const ExpertCostModel& em, int ctx_pos) noexcept {
        const int n_before = tree_.n;
        uint16_t alive = static_cast<uint16_t>((1u << tree_.n) - 1u);
        int n_alive = tree_.n;

        // Recompute exact total experts & objective for current alive set.
        auto eval_alive_state = [&](uint16_t mask, float& out_e, float& out_e_acc, bool& out_branch, int& out_cnt) noexcept {
            ExpertWindowState ws_tmp;
            int8_t remap[kMaxNodes];
            for (int i = 0; i < kMaxNodes; ++i) remap[i] = -1;
            int8_t cc[kMaxNodes] = {};
            out_e = static_cast<float>(ExpertCostModel::kExpertsPerTok);
            out_e_acc = 0.0f;
            out_branch = false;
            out_cnt = 0;

            for (int i = 0; i < tree_.n; ++i) {
                if (!((mask >> i) & 1u)) continue;
                if (i == 0) {
                    em.begin_window(ws_tmp, tree_.token_id[0]);
                    remap[0] = 0;
                    out_cnt = 1;
                } else {
                    const int p_old = tree_.parent[i];
                    const int p_new = (p_old >= 0 && p_old < i) ? remap[p_old] : 0;
                    const float p_prim = std::max(1e-4f, primary_child_prob_[p_old]);
                    const float dE = eval_delta_experts(em, ws_tmp, p_new, tree_.token_id[i], tree_.cond_prob[i], p_prim);
                    out_e += dE;
                    remap[i] = static_cast<int8_t>(ws_tmp.n);
                    em.add_node(ws_tmp, tree_.token_id[i], p_new);
                    out_e_acc += tree_.reach_prob[i];
                    if (++cc[p_old] > 1) out_branch = true;
                    ++out_cnt;
                }
            }
        };

        auto objective_of = [&](int cnt, float e_tot, float e_acc, bool br) noexcept -> float {
            const float t_v = eff_verify_ms(cnt, e_tot, ctx_pos, br);
            const float t_r = cost_.predict_refresh_ms(1.0f + e_acc);
            return (1.0f + e_acc) - lambda_ * (t_v + t_r);
        };

        // Precompute subtree bitmasks for the current tree (parent[i] < i invariant holds during build).
        uint16_t sub_mask[kMaxNodes] = {};
        for (int i = tree_.n - 1; i >= 0; --i) {
            sub_mask[i] = static_cast<uint16_t>(sub_mask[i] | (1u << i));
            if (i > 0 && tree_.parent[i] >= 0) {
                sub_mask[tree_.parent[i]] = static_cast<uint16_t>(sub_mask[tree_.parent[i]] | sub_mask[i]);
            }
        }

        float cur_e = 0.0f, cur_acc = 0.0f;
        bool cur_br = false;
        int cur_cnt = 0;
        eval_alive_state(alive, cur_e, cur_acc, cur_br, cur_cnt);
        float cur_obj = objective_of(cur_cnt, cur_e, cur_acc, cur_br);

        // Iteratively drop the single leaf or multi-node subtree giving the largest positive
        // improvement in post-draft Dinkelbach objective J(A) (handles N=7->8 cliff & weak branches!).
        while (n_alive > round_min_n_) {
            int best_drop_u = -1;
            uint16_t best_new_mask = alive;
            float best_delta_obj = 1e-6f;

            // Compact alive arrays once per pass so single-leaf removals can call
            // ExpertCostModel::predict_leaf_removal_delta_experts() directly.
            int32_t alive_toks[kMaxNodes];
            int8_t alive_par[kMaxNodes];
            int8_t old_to_alive[kMaxNodes];
            int8_t alive_cc[kMaxNodes] = {};
            int an = 0;
            for (int i = 0; i < tree_.n; ++i) {
                old_to_alive[i] = -1;
                if (!((alive >> i) & 1u)) continue;
                old_to_alive[i] = static_cast<int8_t>(an);
                alive_toks[an] = tree_.token_id[i];
                alive_par[an] = (i == 0) ? int8_t(-1) : old_to_alive[tree_.parent[i]];
                if (i > 0) ++alive_cc[tree_.parent[i]];
                ++an;
            }

            for (int u = 1; u < tree_.n; ++u) {
                if (!((alive >> u) & 1u)) continue;
                const uint16_t drop_bits = static_cast<uint16_t>(alive & sub_mask[u]);
                const uint16_t cand_mask = static_cast<uint16_t>(alive & ~drop_bits);
                const int drop_cnt = popcount16(drop_bits);
                const int rem_cnt = n_alive - drop_cnt;
                if (rem_cnt < round_min_n_) continue;

                float cand_e = 0.0f, cand_acc = 0.0f;
                bool cand_br = false;
                if (drop_cnt == 1) {
                    // Single leaf: use ExpertCostModel's dedicated leaf-removal delta directly!
                    const int lp = tree_.parent[u];
                    const float p_prim = std::max(1e-4f, primary_child_prob_[lp]);
                    const float dE_leaf = eval_leaf_removal_delta_experts(
                        em, alive_toks, alive_par, an, old_to_alive[u], tree_.cond_prob[u], p_prim);
                    cand_e = std::max(static_cast<float>(ExpertCostModel::kExpertsPerTok), cur_e - dE_leaf);
                    cand_acc = std::max(0.0f, cur_acc - tree_.reach_prob[u]);
                    // Check if any remaining parent still has >= 2 alive children.
                    for (int i = 0; i < tree_.n; ++i) {
                        if (!((cand_mask >> i) & 1u)) continue;
                        const int c_rem = alive_cc[i] - (i == lp ? 1 : 0);
                        if (c_rem > 1) { cand_br = true; break; }
                    }
                } else {
                    int dummy_cnt = 0;
                    eval_alive_state(cand_mask, cand_e, cand_acc, cand_br, dummy_cnt);
                }

                const float cand_obj = objective_of(rem_cnt, cand_e, cand_acc, cand_br);
                const float gain = cand_obj - cur_obj;
                if (gain > best_delta_obj) {
                    best_delta_obj = gain;
                    best_drop_u = u;
                    best_new_mask = cand_mask;
                }
            }

            if (best_drop_u < 0) break;
            alive = best_new_mask;
            eval_alive_state(alive, cur_e, cur_acc, cur_br, cur_cnt);
            n_alive = cur_cnt;
            cur_obj = objective_of(cur_cnt, cur_e, cur_acc, cur_br);
        }

        // Exact zero-overhead linear-fallback check: single-subtree pruning cannot jump directly
        // from a >=2-split tree to a linear chain (reclaiming the full +4.4..6.4 ms tree verify tax).
        // Evaluate every root-to-node linear chain (<=15 candidates, <2 us CPU) with br = false and
        // collapse to the best linear chain unless branching strictly wins!
        if (cur_br) {
            uint16_t best_lin_mask = 0;
            float best_lin_obj = -1e30f;
            const int start_u = (round_min_n_ <= 1) ? 0 : 1;
            for (int u = start_u; u < tree_.n; ++u) {
                if (!((alive >> u) & 1u)) continue;
                uint16_t lin_mask = 0;
                int cur = u;
                while (cur >= 0) {
                    lin_mask = static_cast<uint16_t>(lin_mask | (1u << cur));
                    cur = tree_.parent[cur];
                }
                const int lin_cnt = popcount16(lin_mask);
                if (lin_cnt < round_min_n_) continue;
                float lin_e = 0.0f, lin_acc = 0.0f;
                bool lin_br = false;
                int dummy_cnt = 0;
                eval_alive_state(lin_mask, lin_e, lin_acc, lin_br, dummy_cnt);
                const float lin_obj = objective_of(lin_cnt, lin_e, lin_acc, false);
                if (lin_obj > best_lin_obj) {
                    best_lin_obj = lin_obj;
                    best_lin_mask = lin_mask;
                }
            }
            if (best_lin_mask != 0 && best_lin_obj >= cur_obj) {
                alive = best_lin_mask;
                eval_alive_state(alive, cur_e, cur_acc, cur_br, cur_cnt);
                n_alive = cur_cnt;
                cur_obj = best_lin_obj;
            }
        }

        // Compact surviving nodes in topological order before HLD-DFS relabeling.
        if (n_alive < n_before) {
            int8_t remap[kMaxNodes];
            for (int i = 0; i < kMaxNodes; ++i) remap[i] = -1;
            int dst = 0;
            for (int i = 0; i < n_before; ++i) {
                if (!((alive >> i) & 1u)) continue;
                remap[i] = static_cast<int8_t>(dst);
                if (dst != i) {
                    tree_.token_id[dst] = tree_.token_id[i];
                    tree_.parent[dst] = (i == 0) ? -1 : remap[tree_.parent[i]];
                    tree_.reach_prob[dst] = tree_.reach_prob[i];
                    tree_.cond_prob[dst] = tree_.cond_prob[i];
                    tree_.raw_prob[dst] = tree_.raw_prob[i];
                    tree_.sib_rank[dst] = tree_.sib_rank[i];
                    tree_.src[dst] = tree_.src[i];
                }
                ++dst;
            }
            tree_.n = dst;
        }

        // Finalize with Heavy-Child-Last DFS relabeler (guarantees max_gdn_slots <= 3).
        tree_.finalize_hld_dfs(cfg_.ple_conv_k, cfg_.ple_conv_dil);

        // Populate round summary (using exact post-pruning expected acc & verify time).
        summary_.final_n = tree_.n;
        summary_.pruned_nodes = n_before - tree_.n;
        summary_.is_linear = tree_.is_linear;
        summary_.max_gdn_slots = tree_.max_gdn_slots;
        summary_.expected_acc = cur_acc;
        summary_.est_e_unique = cur_e;
        summary_.est_draft_ms = round_draft_ms_;
        const bool is_sampled = (round_temp_ > 0.0f);
        summary_.est_verify_unscaled_ms = cost_.predict_verify_ms_unscaled(tree_.n, cur_e, ctx_pos, tree_.has_branch, is_sampled);
        summary_.est_verify_ms = cost_.predict_verify_ms(tree_.n, cur_e, ctx_pos, tree_.has_branch, is_sampled);
        summary_.est_round_ms =
            cost_.predict_round_ms(tree_.n, cur_e, ctx_pos, tree_.has_branch, round_draft_ms_, 1.0f + cur_acc, is_sampled);

        return tree_;
    }

    // -------------------------------------------------------------------------
    // Convenience 1-call driver (works for synchronous GPU batch calls and CPU tests):
    //   draft_batch_fn(const Tree16Host& cur_tree, const int parent_slots[4], int b, DraftTopK out[4]) -> void
    //   suffix_probe_fn(const Tree16Host& cur_tree, int anchor_slot, SuffixProposal& out) -> bool
    // -------------------------------------------------------------------------
    template <typename DraftBatchFn, typename SuffixProbeFn>
    const Tree16Host& build_tree(int32_t root_tok,
                                 const DraftTopK& root_draft,
                                 const ExpertCostModel& em,
                                 int ctx_pos,
                                 int budget_n,
                                 float target_temp,
                                 DraftBatchFn&& draft_batch_fn,
                                 SuffixProbeFn&& suffix_probe_fn) {
        SuffixProposal root_sfx;
        const bool has_root_sfx = cfg_.allow_suffix_graft && suffix_probe_fn(tree_, -1, root_sfx) && root_sfx.count > 0;
        begin_round(root_tok, root_draft, em, ctx_pos, budget_n, target_temp, has_root_sfx ? &root_sfx : nullptr);

        for (int iter = 0; iter < kMaxNodes; ++iter) {
            int parents[kMaxBatch];
            int b = 0;
            if (!select_next_frontier_batch(em, ctx_pos, parents, b)) break;

            DraftTopK res[kMaxBatch];
            draft_batch_fn(tree_, parents, b, res);

            int admitted[kMaxNodes];
            int n_adm = 0;
            apply_frontier_results(parents, res, b, em, ctx_pos, admitted, &n_adm);
            if (n_adm <= 0) break;

            if (cfg_.allow_suffix_graft) {
                for (int i = 0; i < n_adm && tree_.n < round_budget_; ++i) {
                    SuffixProposal sfx;
                    if (suffix_probe_fn(tree_, admitted[i], sfx) && sfx.count > 0) {
                        graft_suffix_chain(admitted[i], sfx, em, ctx_pos);
                    }
                }
            }
        }
        return finalize_and_prune(em, ctx_pos);
    }

    // Overload without suffix probe callback.
    template <typename DraftBatchFn>
    const Tree16Host& build_tree(int32_t root_tok,
                                 const DraftTopK& root_draft,
                                 const ExpertCostModel& em,
                                 int ctx_pos,
                                 int budget_n,
                                 float target_temp,
                                 DraftBatchFn&& draft_batch_fn) {
        auto no_suffix = [](const Tree16Host&, int, SuffixProposal&) noexcept { return false; };
        return build_tree(root_tok, root_draft, em, ctx_pos, budget_n, target_temp,
                          static_cast<DraftBatchFn&&>(draft_batch_fn), no_suffix);
    }

    // -------------------------------------------------------------------------
    // Step 4: Online Adaptation After Verification
    // -------------------------------------------------------------------------
    void observe_round(int keep,
                       int n_verified,
                       float actual_round_ms,
                       float actual_verify_ms = -1.0f) noexcept {
        if (keep < 1) keep = 1;
        if (actual_round_ms > 1.0f) {
            const float obs_lam = std::clamp(static_cast<float>(keep) / actual_round_ms, cfg_.lambda_min, cfg_.lambda_max);
            lambda_ = std::clamp((1.0f - cfg_.ema_alpha_lambda) * lambda_ + cfg_.ema_alpha_lambda * obs_lam,
                                 cfg_.lambda_min, cfg_.lambda_max);
        }
        if (n_verified >= 2 && summary_.expected_acc >= 0.25f) {
            cal_.update_eta(keep - 1, summary_.expected_acc);
        }
        const bool pure_suffix_round = (summary_.mtp_rows_drafted == 0 && summary_.suffix_nodes_admitted > 0);
        if (n_verified >= 2 && tree_.max_depth >= 1 && !pure_suffix_round) {
            const int denom = std::max(1, std::min(keep, tree_.max_depth));
            const float obs_alpha = std::clamp(static_cast<float>(keep - 1) / static_cast<float>(denom), 0.20f, 0.96f);
            alpha_prior_ = std::clamp(0.92f * alpha_prior_ + 0.08f * obs_alpha, 0.35f, 0.92f);
        }
        if (actual_verify_ms > 5.0f && summary_.est_verify_unscaled_ms > 5.0f) {
            cost_.update_latency_scale(actual_verify_ms, summary_.est_verify_unscaled_ms);
        }
    }

private:
    struct Candidate {
        int32_t tok_id = -1;
        int8_t parent = -1;
        int8_t depth = 0;
        int8_t rank = 0;
        int8_t src = 0;
        float raw_prob = 0.0f;
        float cond_prob = 0.0f;
        float reach_prob = 0.0f;
        float primary_sib_prob = 1.0f;
    };

    static inline int popcount16(uint16_t x) noexcept {
        int c = 0;
        while (x) {
            x = static_cast<uint16_t>(x & (x - 1u));
            ++c;
        }
        return c;
    }

    // Effective token gain accounting for the tiny marginal refresh cost per accepted token.
    inline float effective_gain(float reach) const noexcept {
        const float factor = std::max(0.50f, 1.0f - lambda_ * cost_.refresh_per_tok_ms * cost_.latency_scale);
        return reach * factor;
    }

    // Effective verify cost including un-fused N=1 fallback overheads (extra draft_seed_root + sampled D2H)
    // and Commit 8's zero-spill GPU radix sampler delta for N>=2 when T>0.
    inline float eff_verify_ms(int cnt, float e_tot, int ctx_pos, bool br) const noexcept {
        const bool is_sampled = (round_temp_ > 0.0f);
        if (cnt <= 1) {
            return cost_.predict_verify_ms(1, e_tot, ctx_pos, false, false) +
                   cost_.n1_fallback_extra_ms * cost_.latency_scale +
                   (is_sampled ? cost_.n1_sampled_d2h_ms : 0.0f);
        }
        return cost_.predict_verify_ms(cnt, e_tot, ctx_pos, br, is_sampled);
    }

    inline float eval_delta_experts(const ExpertCostModel& em, const ExpertWindowState& ws,
                                    int parent_idx, int32_t tok, float cond_p, float p_prim) const noexcept {
        if (cfg_.uniform_expert_baseline) {
            return ExpertCostModel::prior_seq_delta_experts(ws.n < 15 ? ws.n : 15);
        }
        return em.predict_delta_experts(ws, parent_idx, tok, cond_p, p_prim);
    }

    inline float eval_unseen_delta_experts(const ExpertCostModel& em, int cur_n,
                                           bool is_direct_sib, bool is_cousin, float p_sib_ratio) const noexcept {
        if (cfg_.uniform_expert_baseline) {
            return ExpertCostModel::prior_seq_delta_experts(cur_n < 15 ? cur_n : 15);
        }
        return em.predict_unseen_delta_experts(cur_n, is_direct_sib, is_cousin, p_sib_ratio);
    }

    inline float eval_leaf_removal_delta_experts(const ExpertCostModel& em, const int32_t* toks,
                                                 const int8_t* par, int n, int leaf_idx,
                                                 float cond_p, float p_prim) const noexcept {
        if (cfg_.uniform_expert_baseline) {
            const int prev_n = n > 1 ? (n - 1) : 1;
            return ExpertCostModel::prior_seq_delta_experts(prev_n < 15 ? prev_n : 15);
        }
        return em.predict_leaf_removal_delta_experts(toks, par, n, leaf_idx, cond_p, p_prim);
    }

    int find_child_in_tree(int parent_slot, int32_t tok_id) const noexcept {
        for (int i = parent_slot + 1; i < tree_.n; ++i) {
            if (tree_.parent[i] == parent_slot && tree_.token_id[i] == tok_id) return i;
        }
        return -1;
    }

    int append_tree_node(int parent_slot,
                         int32_t tok_id,
                         float raw_p,
                         float cond_p,
                         float reach_p,
                         int8_t src_tag,
                         const ExpertCostModel& em,
                         float dE) noexcept {
        if (tree_.n >= round_budget_ || parent_slot < 0 || parent_slot >= tree_.n) return -1;
        const int nid = tree_.n++;
        const int8_t rk = child_count_[parent_slot];
        ++child_count_[parent_slot];
        if (rk == 0) {
            primary_child_prob_[parent_slot] = cond_p;
        } else {
            round_has_branch_ = true;
        }

        tree_.token_id[nid] = tok_id;
        tree_.parent[nid] = parent_slot;
        tree_.depth[nid] = tree_.depth[parent_slot] + 1;
        tree_.reach_prob[nid] = reach_p;
        tree_.cond_prob[nid] = cond_p;
        tree_.raw_prob[nid] = raw_p;
        tree_.sib_rank[nid] = rk;
        tree_.src[nid] = src_tag;

        em.add_node(ws_, tok_id, parent_slot);
        est_e_tot_ += dE;
        return nid;
    }

    void push_mtp_candidates(int parent_slot, const DraftTopK& dk) noexcept {
        if (parent_slot < 0 || parent_slot >= tree_.n || dk.count <= 0) return;
        if (parent_slot > 0 && is_leaf_only_token(tree_.token_id[parent_slot])) return;
        const int next_dep = tree_.depth[parent_slot] + 1;
        if (next_dep >= round_budget_) return;

        float p_hat[DraftTopK::kMaxK];
        cal_.calibrate(dk, round_temp_, p_hat);
        const int max_r = cfg_.allow_branching ? std::min(dk.count, DraftTopK::kMaxK) : 1;
        const float p0 = std::max(1e-4f, p_hat[0]);

        for (int r = 0; r < max_r; ++r) {
            const int32_t tok = dk.ids[r];
            if (tok < 0) continue;
            const float cp = p_hat[r];
            const float rp = tree_.reach_prob[parent_slot] * cp;
            if (rp < cfg_.min_cand_reach && !(parent_slot == 0 && r == 0 && tree_.n < round_min_n_)) continue;

            // Deduplicate against already-admitted children (e.g. from root suffix graft).
            const int ex = find_child_in_tree(parent_slot, tok);
            if (ex >= 0) {
                if (cp > tree_.cond_prob[ex]) {
                    tree_.cond_prob[ex] = cp;
                    tree_.raw_prob[ex] = dk.probs[r];
                    tree_.reach_prob[ex] = rp;
                }
                continue;
            }
            upsert_candidate(parent_slot, tok, next_dep, static_cast<int8_t>(r), int8_t(0), dk.probs[r], cp, rp, p0);
        }
    }

    void upsert_candidate(int parent_slot,
                          int32_t tok_id,
                          int dep,
                          int8_t rank,
                          int8_t src_tag,
                          float raw_p,
                          float cond_p,
                          float reach_p,
                          float prim_p) noexcept {
        // Merge duplicate (parent, tok_id) already sitting in cand_pool_
        for (int i = 0; i < cand_count_; ++i) {
            if (cand_pool_[i].parent == parent_slot && cand_pool_[i].tok_id == tok_id) {
                if (cond_p > cand_pool_[i].cond_prob) {
                    cand_pool_[i].cond_prob = cond_p;
                    cand_pool_[i].raw_prob = raw_p;
                    cand_pool_[i].reach_prob = reach_p;
                }
                return;
            }
        }
        int slot = cand_count_;
        if (slot < kMaxCandidates) {
            ++cand_count_;
        } else {
            // Evict lowest-reach entry if new candidate beats it.
            int worst = 0;
            for (int i = 1; i < kMaxCandidates; ++i) {
                if (cand_pool_[i].reach_prob < cand_pool_[worst].reach_prob) worst = i;
            }
            if (reach_p <= cand_pool_[worst].reach_prob) return;
            slot = worst;
        }
        cand_pool_[slot] = Candidate{tok_id, static_cast<int8_t>(parent_slot), static_cast<int8_t>(dep),
                                     rank, src_tag, raw_p, cond_p, reach_p, prim_p};
    }

    void remove_candidate(int idx) noexcept {
        if (idx < 0 || idx >= cand_count_) return;
        cand_pool_[idx] = cand_pool_[--cand_count_];
    }

    void admit_profitable_from_pool(const ExpertCostModel& em,
                                    int ctx_pos,
                                    int out_admitted[kMaxNodes],
                                    int& out_n_admitted) noexcept {
        out_n_admitted = 0;
        const int max_sibs = cfg_.allow_branching ? std::clamp(cfg_.max_siblings_per_node, 1, 4) : 1;

        while (tree_.n < round_budget_ && cand_count_ > 0) {
            const float cur_ver_ms = eff_verify_ms(tree_.n, est_e_tot_, ctx_pos, round_has_branch_);
            int best_idx = -1;
            float best_score = 0.0f;
            float best_dE = 0.0f;

            // If we haven't met min_n yet, pick the single highest-score candidate even if negative.
            const bool force_one = (tree_.n < round_min_n_);
            if (force_one) best_score = -1e30f;

            for (int i = 0; i < cand_count_;) {
                const Candidate& c = cand_pool_[i];
                if (c.depth >= round_budget_ || child_count_[c.parent] >= max_sibs ||
                    find_child_in_tree(c.parent, c.tok_id) >= 0) {
                    remove_candidate(i);
                    continue;
                }

                const bool is_sib = (child_count_[c.parent] > 0);
                const bool next_br = round_has_branch_ || is_sib;
                // Optimistic dE=0 upper bound: skip expensive TierB/TierC cold lookups for hopeless low-prob candidates!
                if (!force_one) {
                    const float min_dt = eff_verify_ms(tree_.n + 1, est_e_tot_, ctx_pos, next_br) - cur_ver_ms;
                    const float max_g = effective_gain(c.reach_prob) * (1.0f + alpha_prior_ + alpha_prior_ * alpha_prior_);
                    if (max_g - lambda_ * std::max(0.0f, min_dt) <= best_score) {
                        ++i;
                        continue;
                    }
                }
                const float p_prim = is_sib ? std::max(1e-4f, primary_child_prob_[c.parent]) : c.cond_prob;
                const float dE = eval_delta_experts(em, ws_, c.parent, c.tok_id, c.cond_prob, p_prim);
                const float dt_ver =
                    eff_verify_ms(tree_.n + 1, est_e_tot_ + dE, ctx_pos, next_br) - cur_ver_ms;
                const float imm_surplus = effective_gain(c.reach_prob) - lambda_ * dt_ver;

                // Continuation lookahead (1..2 steps) for admitting a promising branch/node across
                // a verify step (e.g. N=1->2, N=4->5, N=7->8), accounting for batched draft cost!
                // Never grant free piggybacked sibling lookahead when the primary arm is a 0-ms SAM
                // suffix chain (which runs 0 MTP rows, so a sibling would pay full draft + tree tax).
                bool allow_lookahead = (tree_.n + 2 <= round_budget_ && c.depth + 1 < round_budget_);
                if (allow_lookahead && is_sib) {
                    if (c.parent == 0 && summary_.suffix_nodes_admitted >= 3) {
                        allow_lookahead = false;
                    } else {
                        for (int j = c.parent + 1; j < tree_.n; ++j) {
                            if (tree_.parent[j] == c.parent && tree_.sib_rank[j] == 0) {
                                if (tree_.src[j] != 0) allow_lookahead = false;
                                break;
                            }
                        }
                    }
                }
                float best_total = imm_surplus;
                if (allow_lookahead) {
                    // Opening a sibling arm amortizes into batched MTP(2) at +draft_extra_branch_ms!
                    const float step_draft_ms = is_sib
                                                    ? (cost_.draft_extra_branch_ms * cost_.latency_scale)
                                                    : cost_.predict_draft_batch_ms(1);
                    const float step_alpha = is_sib ? std::min(alpha_prior_, 0.65f) : alpha_prior_;
                    float cum_gain = effective_gain(c.reach_prob);
                    float cum_draft = 0.0f;
                    float sim_e = est_e_tot_ + dE;
                    float sim_r = c.reach_prob;
                    int sim_n = tree_.n + 1;
                    const int max_h = std::min(2, std::min(round_budget_ - sim_n, round_budget_ - 1 - c.depth));
                    for (int h = 1; h <= max_h; ++h) {
                        sim_r *= step_alpha;
                        cum_gain += effective_gain(sim_r);
                        cum_draft += step_draft_ms;
                        sim_e += eval_unseen_delta_experts(em, sim_n, false, is_sib, 0.0f);
                        ++sim_n;
                        const float cum_dt_ver =
                            eff_verify_ms(sim_n, sim_e, ctx_pos, next_br) - cur_ver_ms;
                        const float tot_h = cum_gain - lambda_ * (cum_draft + cum_dt_ver);
                        if (tot_h > best_total) best_total = tot_h;
                    }
                }

                if (best_total > best_score) {
                    best_score = best_total;
                    best_idx = i;
                    best_dE = dE;
                }
                ++i;
            }

            if (best_idx < 0 || (!force_one && best_score <= 0.0f)) break;

            const Candidate chosen = cand_pool_[best_idx];
            remove_candidate(best_idx);
            const int nid = append_tree_node(chosen.parent, chosen.tok_id, chosen.raw_prob, chosen.cond_prob,
                                             chosen.reach_prob, chosen.src, em, best_dE);
            if (nid >= 0 && out_n_admitted < kMaxNodes) {
                out_admitted[out_n_admitted++] = nid;
            }
        }
    }

    Config cfg_;
    VerifyCostModel cost_;
    DraftCalibrator cal_;

    Tree16Host tree_;
    ExpertWindowState ws_;
    RoundSummary summary_;

    float lambda_ = 0.036f;
    float alpha_prior_ = 0.72f;

    // Per-round working state (fixed arrays, zero heap allocations)
    Candidate cand_pool_[kMaxCandidates];
    int cand_count_ = 0;
    int8_t child_count_[kMaxNodes] = {};
    float primary_child_prob_[kMaxNodes] = {};
    bool mtp_done_[kMaxNodes] = {};
    int round_budget_ = 16;
    int round_min_n_ = 1;
    int round_ctx_pos_ = 0;
    float round_temp_ = 0.0f;
    float est_e_tot_ = 320.0f;
    float round_draft_ms_ = 0.0f;
    bool round_has_branch_ = false;
    bool have_observed_temp_ = false;
    float last_observed_temp_ = 0.0f;
    bool custom_priors_ = false;
    static constexpr int kMaxStopTokens = 64;
    int32_t stop_ids_[kMaxStopTokens] = {};
    int n_stop_ = 0;
    int32_t phase_toks_[2] = {-1, -1};
};

// =============================================================================
// 6. Unified Lossless k-ary Deterministic Tree Verifier (Host Reference & Fallback)
// =============================================================================
//
// Theorem (Deterministic-Tree Lossless Verification):
//   Because the sibling candidate set S_u = {d_1, ..., d_c} (distinct tokens per parent u) is
//   selected deterministically from prefix(u) independently of the target sampling RNG u_rand,
//   directly sampling X ~ p_u (after ancestor-exact repeat/freq/present penalties along
//   anc[u][1..depth[u]]) and transitioning to child v iff (parent[v] == u && token_id[v] == X)
//   is:
//     (1) 100% lossless: P(emit x | prefix(u)) == p_u(x) identically for all x in V, in both
//         greedy (T <= 0) and stochastic (T > 0, top_k, top_p, min_p) modes;
//     (2) Information-theoretically acceptance-optimal: P(accept at u) = sum_{d in S_u} p_u(d)
//         (achieving 100% vs 75% for stochastic SpecInfer on a 50/50 split!).
//
// Matches q4_spec_sample_gpu.cuh's tie-breaking, penalty math, min_p/top_p truncation, and
// zero-allocation discipline (stack-only buffers).

struct TreePenEntry {
    int32_t tok;
    int32_t count;
};

struct TreeVerifyParams {
    float temperature = 0.0f;  // <= 0.0f => greedy argmax
    int top_k = 20;            // <= 0 => full vocab (up to kStackMaxK = 256)
    float top_p = 1.0f;
    float min_p = 0.0f;
    float pen_repeat = 1.0f;
    float pen_freq = 0.0f;
    float pen_present = 0.0f;
    int pen_last_n = 0;        // 0 => penalties disabled
};

struct TreeVerifyResult {
    int keep = 1;
    int32_t win_slots[Tree16Host::kMaxNodes] = {};
    int32_t accepted_tokens[Tree16Host::kMaxNodes] = {};
    int32_t next_tok = -1;
    int accepted_depth = 0;
    bool took_branch = false;
};

namespace detail {

inline bool tree_spec_better(float av, int32_t ai, float bv, int32_t bi) noexcept {
    return av > bv || (av == bv && ai < bi);
}

inline float apply_tree_penalties(float x,
                                  int32_t tok,
                                  const Tree16Host& tree,
                                  int node_slot,
                                  const TreePenEntry* base_pen,
                                  int n_base_pen,
                                  const int32_t* drop_toks,
                                  int drop_old,
                                  const TreeVerifyParams& params) noexcept {
    int cnt = 0;
    if (base_pen && n_base_pen > 0) {
        int lo = 0, hi = n_base_pen - 1;
        while (lo <= hi) {
            const int mid = (lo + hi) >> 1;
            const int32_t mt = base_pen[mid].tok;
            if (mt == tok) {
                cnt = base_pen[mid].count;
                break;
            }
            if (mt < tok) lo = mid + 1;
            else hi = mid - 1;
        }
    }
    // Node `node_slot` at depth d sees its ancestor chain anc[node_slot][1..d] appended to seq,
    // and drops drop_toks[0..min(d, drop_old)-1] sliding out of the pen_last_n window.
    const int d = tree.depth[node_slot];
    for (int r = 1; r <= d; ++r) {
        const int anc_slot = tree.anc[node_slot][r];
        if (anc_slot >= 0 && tree.token_id[anc_slot] == tok) ++cnt;
    }
    const int n_drop = d < drop_old ? d : drop_old;
    if (drop_toks) {
        for (int r = 0; r < n_drop; ++r) {
            if (drop_toks[r] == tok) --cnt;
        }
    }
    if (cnt <= 0) return x;
    if (params.pen_repeat != 1.0f) {
        x = (x > 0.0f) ? (x / params.pen_repeat) : (x * params.pen_repeat);
    }
    x -= params.pen_freq * static_cast<float>(cnt) + params.pen_present;
    return x;
}

inline int32_t sample_tree_node_row(const float* row_logits,
                                    int V,
                                    const Tree16Host& tree,
                                    int node_slot,
                                    const TreeVerifyParams& params,
                                    double u_unit,
                                    const TreePenEntry* base_pen,
                                    int n_base_pen,
                                    const int32_t* drop_toks,
                                    int drop_old) noexcept {
    if (!row_logits || V <= 0) return 0;
    const bool use_pen = (params.pen_last_n != 0) &&
                         (params.pen_repeat != 1.0f || params.pen_freq != 0.0f || params.pen_present != 0.0f);

    // Greedy fast path: O(V) exact argmax with deterministic tie-breaking (lowest id wins).
    if (params.temperature <= 0.0f || params.top_k == 1) {
        float bv = -std::numeric_limits<float>::max();
        int32_t bi = 0;
        for (int32_t tok = 0; tok < V; ++tok) {
            float x = row_logits[tok];
            if (use_pen) x = apply_tree_penalties(x, tok, tree, node_slot, base_pen, n_base_pen, drop_toks, drop_old, params);
            if (tok == 0 || tree_spec_better(x, tok, bv, bi)) {
                bv = x;
                bi = tok;
            }
        }
        return bi;
    }

    // Stochastic path: fixed stack top-K insertion heap (zero heap allocations).
    // Supports up to K <= 256 (matching SpecGpuSamplerWs::kMaxK = 64 for large V, plus full-vocab for small tests).
    static constexpr int kStackMaxK = 256;
    const int K = (params.top_k > 0) ? std::min(params.top_k, std::min(V, kStackMaxK)) : std::min(V, kStackMaxK);

    float top_val[kStackMaxK];
    int32_t top_idx[kStackMaxK];
    int filled = 0;

    for (int32_t tok = 0; tok < V; ++tok) {
        float x = row_logits[tok];
        if (use_pen) x = apply_tree_penalties(x, tok, tree, node_slot, base_pen, n_base_pen, drop_toks, drop_old, params);

        if (filled < K) {
            int pos = filled++;
            while (pos > 0 && tree_spec_better(x, tok, top_val[pos - 1], top_idx[pos - 1])) {
                top_val[pos] = top_val[pos - 1];
                top_idx[pos] = top_idx[pos - 1];
                --pos;
            }
            top_val[pos] = x;
            top_idx[pos] = tok;
        } else if (tree_spec_better(x, tok, top_val[K - 1], top_idx[K - 1])) {
            int pos = K - 1;
            while (pos > 0 && tree_spec_better(x, tok, top_val[pos - 1], top_idx[pos - 1])) {
                top_val[pos] = top_val[pos - 1];
                top_idx[pos] = top_idx[pos - 1];
                --pos;
            }
            top_val[pos] = x;
            top_idx[pos] = tok;
        }
    }

    if (filled <= 1) return filled == 1 ? top_idx[0] : 0;

    // Exact softmax + min_p + top_p truncation matching q4_spec_sample_gpu.cuh lines 294-316.
    double pr[kStackMaxK];
    double z = 0.0;
    const double inv_t = 1.0 / static_cast<double>(params.temperature);
    for (int i = 0; i < filled; ++i) {
        pr[i] = std::exp((static_cast<double>(top_val[i]) - static_cast<double>(top_val[0])) * inv_t);
        z += pr[i];
    }

    int cut = filled;
    if (params.min_p > 0.0f) {
        int c2 = 1;
        while (c2 < filled && pr[c2] >= static_cast<double>(params.min_p)) ++c2;
        if (c2 < cut) cut = c2;
    }
    if (params.top_p < 1.0f && z > 0.0) {
        double acc = 0.0;
        for (int i = 0; i < cut; ++i) {
            acc += pr[i] / z;
            if (acc >= static_cast<double>(params.top_p)) {
                cut = i + 1;
                break;
            }
        }
    }

    double zc = 0.0;
    for (int i = 0; i < cut; ++i) zc += pr[i];
    if (zc <= 0.0) return top_idx[0];

    const double u_clamped = std::clamp(u_unit, 0.0, 0.9999999999999999);
    double r = u_clamped * zc;
    for (int i = 0; i < cut; ++i) {
        r -= pr[i];
        if (r <= 0.0) return top_idx[i];
    }
    return top_idx[cut - 1];
}

}  // namespace detail

// Runs unified lossless k-ary deterministic tree verification on host logits `[tree.n][V]`.
// `u_rand[step]` (uniform in [0, 1)) is consumed at depth step = 0..keep-1 (ignored when temp <= 0).
inline TreeVerifyResult verify_tree_host(const Tree16Host& tree,
                                         const float* logits,
                                         int V,
                                         const TreeVerifyParams& params,
                                         const double u_rand[Tree16Host::kMaxNodes],
                                         const TreePenEntry* base_pen = nullptr,
                                         int n_base_pen = 0,
                                         const int32_t* drop_toks = nullptr,
                                         int drop_old = 0) noexcept {
    TreeVerifyResult res;
    if (tree.n <= 0 || !logits || V <= 0) return res;

    int cur = 0;
    res.keep = 1;
    res.win_slots[0] = 0;
    res.accepted_tokens[0] = tree.token_id[0];
    res.accepted_depth = 0;
    res.took_branch = false;

    while (res.keep <= tree.n) {
        const double u = u_rand ? u_rand[res.keep - 1] : 0.0;
        const int32_t drawn = detail::sample_tree_node_row(
            logits + static_cast<size_t>(cur) * static_cast<size_t>(V), V, tree, cur, params, u,
            base_pen, n_base_pen, drop_toks, drop_old);

        int matched_child = -1;
        for (int v = cur + 1; v < tree.n; ++v) {
            if (tree.parent[v] == cur && tree.token_id[v] == drawn) {
                matched_child = v;
                break;
            }
        }
        if (matched_child >= 0 && res.keep < Tree16Host::kMaxNodes) {
            cur = matched_child;
            res.win_slots[res.keep] = cur;
            res.accepted_tokens[res.keep] = drawn;
            ++res.keep;
            res.accepted_depth = res.keep - 1;
            if (tree.sib_rank[cur] > 0) res.took_branch = true;
            continue;
        }
        res.next_tok = drawn;
        break;
    }
    return res;
}

}  // namespace strata::q4lite
