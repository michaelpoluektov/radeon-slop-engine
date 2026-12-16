// Lean CPU unit test for DynamicMtpPolicy, HLD-DFS 3-slot GDN scheduling, PleHash::rows_tree,
// ExpertCostModel zero-alloc hot path, and lossless k-ary tree rejection sampling (< 0.05s).
#include "q4_spec_policy.hpp"
#include "strata/q4lite/q4_ple.hpp"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <random>

namespace {
std::atomic<bool> g_count_allocs{false};
std::atomic<size_t> g_hot_allocs{0};
}  // namespace

void* operator new(std::size_t sz) {
    if (g_count_allocs.load(std::memory_order_relaxed)) g_hot_allocs.fetch_add(1, std::memory_order_relaxed);
    void* p = std::malloc(sz ? sz : 1);
    if (!p) throw std::bad_alloc();
    return p;
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

using namespace strata::q4lite;

#define CHK(cond, msg) do { if (!(cond)) { std::fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, __LINE__, msg); return 1; } } while (0)

int main() {
    // 1. HLD-DFS max_gdn_slots <= 3 + 0-ULP GDN checkpoint replay across 2000 random & adversarial N<=16 trees
    {
        std::mt19937 rng(42);
        for (int trial = 0; trial < 2000; ++trial) {
            Tree16Host tr;
            tr.clear();
            const int n = (trial == 0) ? 15 : (trial == 1 ? 16 : (2 + static_cast<int>(rng() % 15)));
            tr.n = n;
            tr.token_id[0] = 100;
            tr.parent[0] = -1;
            for (int i = 1; i < n; ++i) {
                tr.token_id[i] = 200 + i;
                if (trial == 0 || trial == 1) tr.parent[i] = (i - 1) / 2;   // complete binary tree
                else tr.parent[i] = static_cast<int>(rng() % static_cast<unsigned>(i));
            }
            tr.finalize_hld_dfs(4, 3);
            CHK(tr.max_gdn_slots <= 3, "HLD-DFS exceeded 3 GDN slots");

            // Exact scalar recurrence replay: state[u] = 0.75 * state[parent[u]] + tok[u]
            double ref[16] = {};
            double sim[16] = {};
            double ckpt[3] = {};
            double cur = 1.25;
            for (int i = 0; i < n; ++i) {
                const double prev = (i == 0) ? 1.25 : ref[tr.parent[i]];
                ref[i] = 0.75 * prev + static_cast<double>(tr.token_id[i]);
                if (tr.gdn_load[i] >= 0) cur = ckpt[tr.gdn_load[i]];
                cur = 0.75 * cur + static_cast<double>(tr.token_id[i]);
                sim[i] = cur;
                if (tr.gdn_save[i] >= 0) ckpt[tr.gdn_save[i]] = cur;
                CHK(sim[i] == ref[i], "GDN 3-slot checkpoint replay mismatch");
            }
        }
    }

    // 2. PleHash::rows_tree linear parity + branch isolation
    {
        PleHash ph;
        ph.init(3, 8, 250000, 248320, 42, 1, 248046);
        const int32_t ctx[2] = {11, 22};
        const int32_t lin_ids[6] = {33, 44, 55, 66, 77, 88};
        const int32_t lin_par[6] = {-1, 0, 1, 2, 3, 4};
        uint32_t r_lin[6 * 16] = {}, r_tree[6 * 16] = {};
        ph.rows(lin_ids, 6, ctx, r_lin);
        ph.rows_tree(lin_ids, lin_par, 6, ctx, r_tree);
        CHK(std::memcmp(r_lin, r_tree, sizeof(r_lin)) == 0, "PleHash::rows_tree linear parity failed");

        // Branching tree: 0 -> 1 -> 2, 0 -> 3 -> 4 (verify branch 0->3->4 matches standalone linear [0,3,4])
        const int32_t br_ids[5] = {33, 44, 55, 99, 101};
        const int32_t br_par[5] = {-1, 0, 1, 0, 3};
        uint32_t r_br[5 * 16] = {}, r_arm2[3 * 16] = {}, r_one[16] = {};
        ph.rows_tree(br_ids, br_par, 5, ctx, r_br);
        const int32_t arm2[3] = {33, 99, 101};
        ph.rows(arm2, 3, ctx, r_arm2);
        CHK(std::memcmp(r_br + 3 * 16, r_arm2 + 1 * 16, 16 * sizeof(uint32_t)) == 0, "PleHash branch node 3 mismatch");
        CHK(std::memcmp(r_br + 4 * 16, r_arm2 + 2 * 16, 16 * sizeof(uint32_t)) == 0, "PleHash branch node 4 mismatch");
        ph.rows_tree_one(br_ids, br_par, 4, ctx, r_one);
        CHK(std::memcmp(r_one, r_arm2 + 2 * 16, 16 * sizeof(uint32_t)) == 0, "PleHash::rows_tree_one mismatch");
    }

    // 3. DynamicMtpPolicy + ExpertCostModel zero hot allocations & branching / fallback decisions
    {
        ExpertCostModel em;
        ExpertCostModel::Config ecfg{};
        ecfg.load_sec2_lookahead = false;
        std::string err;
        CHK(em.init(nullptr, nullptr, nullptr, ecfg, err), "ExpertCostModel TierA init failed");

        DynamicMtpPolicy::Config pcfg{};
        pcfg.max_n = 16;
        pcfg.allow_branching = true;
        DynamicMtpPolicy pol(pcfg, VerifyCostModel::post_opt_v2());

        g_hot_allocs.store(0, std::memory_order_relaxed);
        g_count_allocs.store(true, std::memory_order_relaxed);

        // 3a. 50/50 split at root must produce a branching tree (has_branch == true)
        DraftTopK split_root{};
        split_root.count = 2;
        split_root.ids[0] = 500; split_root.probs[0] = 0.49f;
        split_root.ids[1] = 501; split_root.probs[1] = 0.48f;
        split_root.entropy = 0.75f;
        auto high_cont = [](const Tree16Host& t, const int parents[4], int b, DraftTopK out[4]) noexcept {
            for (int i = 0; i < b; ++i) {
                out[i] = DraftTopK{};
                out[i].count = 1;
                out[i].ids[0] = t.token_id[parents[i]] + 100;
                out[i].probs[0] = 0.94f;
                out[i].entropy = 0.2f;
            }
        };
        const Tree16Host& t_split = pol.build_tree(42, split_root, em, 256, 16, 0.0f, high_cont);
        CHK(t_split.has_branch && t_split.n >= 6 && t_split.max_gdn_slots <= 3, "50/50 split should branch");

        // 3b. High-confidence chain should extend beyond static MTP3 (N >= 6)
        DraftTopK hi_root{};
        hi_root.count = 1; hi_root.ids[0] = 600; hi_root.probs[0] = 0.97f; hi_root.entropy = 0.1f;
        const Tree16Host& t_deep = pol.build_tree(42, hi_root, em, 256, 16, 0.0f, high_cont);
        CHK(t_deep.is_linear && t_deep.n >= 6, "high-conf linear chain should extend >= 6");

        // 3c. Flat distribution should stay tiny / fall back to N=1
        DraftTopK flat_root{};
        flat_root.count = 4;
        for (int k = 0; k < 4; ++k) { flat_root.ids[k] = 700 + k; flat_root.probs[k] = 0.04f; }
        flat_root.entropy = 5.0f;
        const Tree16Host& t_flat = pol.build_tree(42, flat_root, em, 256, 16, 1.0f, high_cont);
        CHK(t_flat.n == 1, "flat distribution should fall back to N=1");

        // 3c2. Weak sibling or multi-split tree at T=1.0 must collapse to zero-overhead linear chain (is_linear == true)
        pol.reset_sequence();
        DraftTopK weak_sib{};
        weak_sib.count = 2;
        weak_sib.ids[0] = 900; weak_sib.probs[0] = 0.55f;
        weak_sib.ids[1] = 901; weak_sib.probs[1] = 0.20f;
        weak_sib.entropy = 1.6f;
        auto mod_sib_cont = [](const Tree16Host& t, const int parents[4], int b, DraftTopK out[4]) noexcept {
            for (int i = 0; i < b; ++i) {
                out[i] = DraftTopK{};
                out[i].count = 2;
                out[i].ids[0] = t.token_id[parents[i]] + 10; out[i].probs[0] = 0.65f;
                out[i].ids[1] = t.token_id[parents[i]] + 20; out[i].probs[1] = 0.18f;
                out[i].entropy = 1.4f;
            }
        };
        const Tree16Host& t_weak_lin = pol.build_tree(42, weak_sib, em, 256, 16, 1.0f, mod_sib_cont);
        CHK(t_weak_lin.is_linear && !t_weak_lin.has_branch, "weak T=1.0 sibling must collapse to linear (0 ms tree tax)");

        // 3c3. Root suffix chain (>=3 SAM tokens) must not graft a junk MTP sibling
        pol.reset_sequence();
        SuffixProposal root_sfx{};
        root_sfx.count = 6;
        root_sfx.match_len = 8;
        for (int k = 0; k < 6; ++k) root_sfx.toks[k] = 1200 + k;
        DraftTopK sfx_root_dk{};
        sfx_root_dk.count = 2;
        sfx_root_dk.ids[0] = 1200; sfx_root_dk.probs[0] = 0.52f;
        sfx_root_dk.ids[1] = 1299; sfx_root_dk.probs[1] = 0.30f;
        sfx_root_dk.entropy = 1.2f;
        pol.begin_round(42, sfx_root_dk, em, 256, 16, 1.0f, &root_sfx);
        const Tree16Host& t_sfx = pol.finalize_and_prune(em, 256);
        CHK(t_sfx.is_linear && !t_sfx.has_branch && t_sfx.n >= 5, "root SAM suffix chain must stay linear without junk sibling");

        // 3c4. Tree overhead scales with N and adds sampled delta
        const VerifyCostModel cm_tr = VerifyCostModel::post_opt_v2();
        const float ovh4_g = cm_tr.predict_tree_overhead_ms(4, false);
        const float ovh8_g = cm_tr.predict_tree_overhead_ms(8, false);
        const float ovh8_s = cm_tr.predict_tree_overhead_ms(8, true);
        CHK(ovh4_g > 4.0f && ovh8_g > ovh4_g + 1.0f && ovh8_s > ovh8_g,
            "tree overhead must scale with N and include sampled delta");

        // 3d. Online ridx update (Tier C0) zero-alloc check
        uint8_t fake_ridx[320] = {};
        for (int i = 0; i < 320; ++i) fake_ridx[i] = static_cast<uint8_t>((i * 13) & 255);
        const int32_t ctoks[1] = {42};
        em.on_commit_ridx(fake_ridx, ctoks, 1);
        pol.observe_round(4, 6, 65.0f, 60.0f);

        // 3e. VerifyCostModel Commit 8 radix sampler (+0.20 ms at T>0) & lm_head N=5..7 GEMV discount
        const VerifyCostModel cm = VerifyCostModel::post_opt_v2();
        const float v_n6_greedy = cm.predict_verify_ms_unscaled(6, 500.0f, 256, false, false);
        const float v_n6_sampled = cm.predict_verify_ms_unscaled(6, 500.0f, 256, false, true);
        CHK(std::fabs((v_n6_sampled - v_n6_greedy) - cm.sampled_radix_extra_ms) < 1e-4f, "radix sampler delta mismatch");
        const float v_n7 = cm.predict_verify_ms_unscaled(7, 500.0f, 256, false, false);
        const float v_n8 = cm.predict_verify_ms_unscaled(8, 500.0f, 256, false, false);
        CHK(std::fabs((v_n8 - v_n7) - (cm.r2_slope_ms + cm.bump_n8_ms)) < 1e-4f && cm.bump_n8_ms > 0.5f,
            "Commit 8 lm_head N=5..7 GEMV -> N=8 WMMA step mismatch");
        VerifyCostModel cm_q4 = cm, cm_q8 = cm;
        cm_q4.set_adaptive_vocab(24576, 4);
        cm_q8.set_adaptive_vocab(24576, 8);
        CHK(std::fabs(cm_q4.draft_base_ms - 1.7065f) < 0.02f && std::fabs((cm_q8.draft_base_ms - cm_q4.draft_base_ms) - 0.31f) < 1e-3f,
            "Q4 vs Q8 trunk draft_base_ms delta mismatch");

        // 3f. DraftCalibrator smooth monotonicity across T in [0.0, 1.3] (no T->0+ jump discontinuity)
        DraftCalibrator cal;
        DraftTopK mid_dk{};
        mid_dk.count = 2;
        mid_dk.ids[0] = 10; mid_dk.probs[0] = 0.40f;
        mid_dk.ids[1] = 11; mid_dk.probs[1] = 0.25f;
        mid_dk.entropy = 1.4f;
        float ph0[4], ph_eps[4], ph03[4], ph07[4], ph10[4], ph13[4];
        cal.calibrate(mid_dk, 0.0f, ph0);
        cal.calibrate(mid_dk, 0.001f, ph_eps);
        cal.calibrate(mid_dk, 0.3f, ph03);
        cal.calibrate(mid_dk, 0.7f, ph07);
        cal.calibrate(mid_dk, 1.0f, ph10);
        cal.calibrate(mid_dk, 1.3f, ph13);
        CHK(std::fabs(ph0[0] - ph_eps[0]) < 0.005f, "DraftCalibrator discontinuity at T -> 0+");
        CHK(ph0[0] > ph03[0] && ph03[0] > ph07[0] && ph07[0] > ph10[0] && ph10[0] > ph13[0],
            "DraftCalibrator rank-0 p_hat must decrease smoothly with temperature");
        CHK((ph03[0] - ph10[0]) > 0.70f * (ph0[0] - ph10[0]),
            "T=0.3 calibration should reflect near-greedy acceptance saturation");

        // 3g. DynamicMtpPolicy auto-depth across T=0.0/0.3/0.7/1.0 + mid-gen T=1.0->T=0.3 EMA reset (preserving latency_scale)
        DynamicMtpPolicy::Config lcfg{};
        lcfg.max_n = 16;
        lcfg.allow_branching = false;
        DynamicMtpPolicy tpol(lcfg, VerifyCostModel::post_opt_v2());
        DraftTopK mod_root{};
        mod_root.count = 1; mod_root.ids[0] = 800; mod_root.probs[0] = 0.92f; mod_root.entropy = 0.4f;
        auto mod_cont = [](const Tree16Host& t, const int parents[4], int b, DraftTopK out[4]) noexcept {
            for (int i = 0; i < b; ++i) {
                out[i] = DraftTopK{};
                out[i].count = 1;
                out[i].ids[0] = t.token_id[parents[i]] + 1;
                out[i].probs[0] = 0.92f;
                out[i].entropy = 0.4f;
            }
        };
        const int n_t0 = tpol.build_tree(42, mod_root, em, 256, 16, 0.0f, mod_cont).n;
        tpol.reset_sequence();
        const int n_t03 = tpol.build_tree(42, mod_root, em, 256, 16, 0.3f, mod_cont).n;
        tpol.reset_sequence();
        const int n_t07 = tpol.build_tree(42, mod_root, em, 256, 16, 0.7f, mod_cont).n;
        tpol.reset_sequence();
        const int n_t10 = tpol.build_tree(42, mod_root, em, 256, 16, 1.0f, mod_cont).n;
        CHK(n_t0 >= n_t03 && n_t03 >= n_t07 && n_t07 >= n_t10 && n_t10 >= 4 && n_t03 > n_t10,
            "DynamicMtpPolicy should auto-adjust verify depth across T=0.0/0.3/0.7/1.0");

        // Mid-generation T=1.0 -> T=0.3 transition: stale T=1.0 eta/lambda/alpha must NOT leak into T=0.3,
        // while hardware thermal latency_scale MUST be preserved.
        tpol.calibrator().eta_ema = 0.68f;
        tpol.set_lambda_tok_per_ms(0.025f);
        tpol.set_alpha_prior(0.45f);
        tpol.cost_model().latency_scale = 1.18f;
        const int n_after_switch = tpol.build_tree(42, mod_root, em, 256, 16, 0.3f, mod_cont).n;
        CHK(std::fabs(tpol.calibrator().eta_ema - 1.0f) < 1e-5f, "stale T=1.0 eta_ema leaked into T=0.3");
        CHK(tpol.lambda_tok_per_ms() > 0.040f && tpol.alpha_prior() > 0.74f, "T=0.3 priors not re-seeded on switch");
        CHK(std::fabs(tpol.cost_model().latency_scale - 1.18f) < 1e-5f, "hardware latency_scale was clobbered on temp switch");
        CHK(n_after_switch >= n_t10, "depth failed to recover after T=1.0 -> T=0.3 switch");

        // 3h. Stop/EOS leaf invariant: stop tokens may be drafted as leaves, never expanded as parents
        // (neither by MTP frontier expansion nor by mid-tree/root suffix grafting), zero heap allocs.
        const int stop_ids[2] = {802, 899};
        tpol.reset_sequence();
        tpol.set_stop_tokens(stop_ids, 2);
        SuffixProposal eos_sfx{};
        eos_sfx.count = 4; eos_sfx.match_len = 8;
        eos_sfx.toks[0] = 801; eos_sfx.toks[1] = 802; eos_sfx.toks[2] = 803; eos_sfx.toks[3] = 804;
        tpol.begin_round(800, mod_root, em, 256, 16, 0.0f, &eos_sfx);
        const Tree16Host& tsfx = tpol.finalize_and_prune(em, 256);
        CHK(tsfx.n == 3 && tsfx.token_id[1] == 801 && tsfx.token_id[2] == 802,
            "suffix graft must stop at stop-token leaf 802 and never draft 803/804");
        tpol.reset_sequence();
        tpol.set_stop_tokens(stop_ids, 2);
        const Tree16Host& tmtp = tpol.build_tree(799, mod_root, em, 256, 16, 0.0f, mod_cont);
        for (int u = 1; u < tmtp.n; ++u) {
            CHK(tmtp.token_id[tmtp.parent[u]] != 802 && tmtp.token_id[tmtp.parent[u]] != 899,
                "MTP frontier must never expand past a stop-token leaf");
        }
        CHK(tmtp.n == 4 && tmtp.token_id[tmtp.n - 1] == 802,
            "MTP tree should keep stop-token 802 as leaf (799->800->801->802) and halt");
        tpol.set_stop_tokens(nullptr, 0);

        g_count_allocs.store(false, std::memory_order_relaxed);
        CHK(g_hot_allocs.load(std::memory_order_relaxed) == 0, "hot dynamic policy path allocated heap memory!");
    }

    // 4. Lossless k-ary tree verifier: exact stochastic distribution match (50K draws)
    {
        Tree16Host tr;
        tr.clear();
        tr.n = 3;
        tr.token_id[0] = 0; tr.parent[0] = -1;
        tr.token_id[1] = 1; tr.parent[1] = 0;   // child 1
        tr.token_id[2] = 2; tr.parent[2] = 0;   // child 2
        tr.finalize_hld_dfs(4, 3);

        constexpr int V = 4;
        const float lg_root[V] = {0.2f, 1.1f, 0.9f, -0.4f};
        const float lg_leaf[V] = {0.0f, 0.0f, 0.0f, 0.0f};
        float all_lg[3 * V];
        std::memcpy(all_lg + 0 * V, lg_root, sizeof(lg_root));
        std::memcpy(all_lg + 1 * V, lg_leaf, sizeof(lg_leaf));
        std::memcpy(all_lg + 2 * V, lg_leaf, sizeof(lg_leaf));

        double ref_p[V] = {}, z = 0.0;
        for (int i = 0; i < V; ++i) { ref_p[i] = std::exp(static_cast<double>(lg_root[i])); z += ref_p[i]; }
        for (int i = 0; i < V; ++i) ref_p[i] /= z;

        TreeVerifyParams sp{};
        sp.temperature = 1.0f; sp.top_k = V; sp.top_p = 1.0f;
        std::mt19937_64 rng(12345);
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        int hist[V] = {};
        constexpr int kDraws = 50000;
        for (int d = 0; d < kDraws; ++d) {
            double u[16];
            for (int i = 0; i < 16; ++i) u[i] = u01(rng);
            const TreeVerifyResult res = verify_tree_host(tr, all_lg, V, sp, u);
            const int tok1 = (res.keep >= 2) ? tr.token_id[res.win_slots[1]] : res.next_tok;
            CHK(tok1 >= 0 && tok1 < V, "verifier emitted OOB token");
            ++hist[tok1];
        }
        double max_err = 0.0;
        for (int i = 0; i < V; ++i) {
            max_err = std::max(max_err, std::fabs(static_cast<double>(hist[i]) / kDraws - ref_p[i]));
        }
        CHK(max_err < 0.008, "k-ary tree rejection sampling deviated from exact target distribution");
    }

    std::printf("q4_spec_policy_test: PASS\n");
    return 0;
}
