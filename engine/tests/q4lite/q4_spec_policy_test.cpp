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

        // 3d. Online ridx update (Tier C0) zero-alloc check
        uint8_t fake_ridx[320] = {};
        for (int i = 0; i < 320; ++i) fake_ridx[i] = static_cast<uint8_t>((i * 13) & 255);
        const int32_t ctoks[1] = {42};
        em.on_commit_ridx(fake_ridx, ctoks, 1);
        pol.observe_round(4, 6, 65.0f, 60.0f);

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
