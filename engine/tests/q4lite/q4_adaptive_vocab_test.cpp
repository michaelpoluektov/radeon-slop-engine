// Lean unit test for AdaptiveDraftVocab (zero hot allocations, pinned core + specials,
// multilingual CJK/Norwegian promotion, aging-LFU flood resistance, snapshot persistence).
#include "q4_adaptive_vocab.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>
#include <vector>

namespace {
std::atomic<bool> g_track_alloc{false};
std::atomic<int> g_hot_allocs{0};
}  // namespace

void* operator new(std::size_t n) {
    if (g_track_alloc.load(std::memory_order_relaxed)) g_hot_allocs.fetch_add(1, std::memory_order_relaxed);
    void* p = std::malloc(n ? n : 1);
    if (!p) throw std::bad_alloc();
    return p;
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

using namespace strata::q4lite;

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #cond); return 1; } } while (0)

static bool check_invariants(const AdaptiveDraftVocab& av) {
    const int V = av.vocab_size();
    const int M = av.active_slots();
    const int32_t* s2t = av.slot_to_tok();
    const int32_t* t2s = av.tok_to_slot();
    int active_cnt = 0;
    for (int s = 0; s < M; ++s) {
        const int32_t t = s2t[s];
        if (t < 0 || t >= V) return false;
        if (t2s[t] != s) return false;
    }
    for (int t = 0; t < V; ++t) {
        if (t2s[t] >= 0) {
            if (t2s[t] >= M || s2t[t2s[t]] != t) return false;
            ++active_cnt;
        }
    }
    return active_cnt == M;
}

int main() {
    AdaptiveVocabConfig cfg{};
    cfg.vocab_size = 248320;
    cfg.active_slots = 16384;
    cfg.pinned_core_prefix = 2048;
    cfg.aging_interval = 4096;

    const size_t slab_b = AdaptiveDraftVocab::required_slab_bytes(cfg);
    CHECK(slab_b > 2000000 && slab_b < 4000000);
    void* slab = ::operator new(slab_b, std::align_val_t{64});

    int32_t specials[32] = {};
    const int n_spec = qwen4_default_special_pins(cfg.vocab_size, specials, 32);
    CHECK(n_spec == 15);

    AdaptiveDraftVocab av;
    std::string err;
    CHECK(av.init(cfg, slab, slab_b, &err, specials, n_spec));
    CHECK(av.pinned_slots() == 2048 + n_spec);
    CHECK(check_invariants(av));
    for (int i = 0; i < n_spec; ++i) CHECK(av.is_active(specials[i]));

    // Zero-alloc hot path verification: CJK + Norwegian tokens (> 32768) warm-seed & idle refresh.
    std::vector<int32_t> cjk_prompt;
    for (int i = 0; i < 600; ++i) cjk_prompt.push_back(100000 + (i % 300));
    std::vector<int32_t> flood;
    for (int i = 0; i < 2000; ++i) flood.push_back(150000 + i);
    SlotUpdate upd[512];

    g_hot_allocs.store(0);
    g_track_alloc.store(true);

    av.observe_tokens(cjk_prompt.data(), static_cast<int>(cjk_prompt.size()));
    const int n1 = av.plan_promotions(cjk_prompt.data(), static_cast<int>(cjk_prompt.size()), 512, upd, true);
    CHECK(n1 == 300);
    for (int i = 0; i < 300; ++i) CHECK(av.is_active(100000 + i));

    // Pinned core & specials must never be evicted even under a 2000-token unseen flood.
    av.observe_tokens(flood.data(), static_cast<int>(flood.size()));
    const int n2 = av.plan_idle_refresh(512, upd, true);
    CHECK(n2 == 512);
    for (int t = 0; t < 2048; ++t) CHECK(av.is_active(t));
    for (int i = 0; i < n_spec; ++i) CHECK(av.is_active(specials[i]));
    // Hot freq=2 CJK tokens survive a freq=1 flood!
    for (int i = 0; i < 300; ++i) CHECK(av.is_active(100000 + i));

    g_track_alloc.store(false);
    CHECK(g_hot_allocs.load() == 0);
    CHECK(check_invariants(av));

    // Snapshot persistence round-trip (64 KiB file).
    const std::string path = "/tmp/q4_adaptive_vocab_test_snap.bin";
    CHECK(av.save_ids_file(path.c_str(), &err));

    AdaptiveDraftVocab av2;
    void* slab2 = ::operator new(slab_b, std::align_val_t{64});
    CHECK(av2.init(cfg, slab2, slab_b, &err, specials, n_spec));
    int changed = 0;
    CHECK(av2.load_ids_file(path.c_str(), nullptr, 0, &changed, &err));
    CHECK(changed > 0);
    CHECK(check_invariants(av2));
    for (int i = 0; i < 300; ++i) CHECK(av2.is_active(100000 + i));
    std::remove(path.c_str());

    av2.destroy();
    av.destroy();
    ::operator delete(slab2, std::align_val_t{64});
    ::operator delete(slab, std::align_val_t{64});
    std::printf("q4_adaptive_vocab_test: PASS (slab=%.2f MiB, n1=%d, n2=%d, changed=%d, hot_allocs=0)\n",
                slab_b / 1048576.0, n1, n2, changed);
    return 0;
}
