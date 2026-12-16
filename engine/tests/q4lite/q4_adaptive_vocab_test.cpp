// Lean unit test for AdaptiveDraftVocab (24K default, zero hot allocations, pinned core + specials,
// two-tier Global EMA Q10.6 decay + session LRU, on_slot_reset, Q4AVEMA2 M-portable persistence,
// legacy v1 fallback, throttle gate, flock contention skip, cross-process generation merge).
#include "q4_adaptive_vocab.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <new>
#include <string>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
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
    if (!av.verify_invariants()) return false;
    const int V = av.vocab_size();
    const int M = av.active_slots();
    const int32_t* s2t = av.slot_to_tok();
    const int32_t* t2s = av.tok_to_slot();
    int active_cnt = 0;
    for (int s = 0; s < M; ++s) {
        const int32_t t = s2t[s];
        if (t < 0 || t >= V || t2s[t] != s) return false;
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
    CHECK(cfg.active_slots == 24576);
    cfg.vocab_size = 248320;
    cfg.pinned_core_prefix = 2048;
    cfg.aging_interval = 4096;
    cfg.model_sig = 0x5157343335420001ULL;

    const size_t slab_b = AdaptiveDraftVocab::required_slab_bytes(cfg);
    CHECK(slab_b > 3000000 && slab_b < 4500000);
    void* slab = ::operator new(slab_b, std::align_val_t{64});

    int32_t specials[32] = {};
    const int n_spec = qwen4_default_special_pins(cfg.vocab_size, specials, 32);
    CHECK(n_spec >= 20 && n_spec <= 32);

    AdaptiveDraftVocab av;
    std::string err;
    err.reserve(256);
    CHECK(av.init(cfg, slab, slab_b, &err, specials, n_spec));
    CHECK(av.active_slots() == 24576);
    CHECK(av.is_active(74455));   // "assistant"
    CHECK(av.is_active(846));     // "user"
    CHECK(av.is_active(8678));    // "system"
    CHECK(av.is_active(248058));  // <tool_call>
    CHECK(av.is_active(248068));  // <think>
    CHECK(check_invariants(av));
    for (int i = 0; i < n_spec; ++i) CHECK(av.is_active(specials[i]));

    // 1. Two-tier hot path zero-alloc verification: high-ID non-ASCII / OOV tokens (> 32768), flood, on_slot_reset.
    std::vector<int32_t> high_id_prompt;
    for (int i = 0; i < 600; ++i) high_id_prompt.push_back(100000 + (i % 300));  // 2 hits each -> ema=128, freq=2
    std::vector<int32_t> flood;
    for (int i = 0; i < 2000; ++i) flood.push_back(150000 + i);              // 1 hit each -> ema=64, freq=1
    SlotUpdate upd[512];

    const std::string base = "/tmp/q4_av_test_" + std::to_string(::getpid());
    const std::string ema_path = base + ".bin";
    const std::string lock_path = ema_path + ".lock";
    const std::string v1_path = base + "_v1.bin";

    g_hot_allocs.store(0);
    g_track_alloc.store(true);

    av.observe_tokens(high_id_prompt.data(), static_cast<int>(high_id_prompt.size()));
    const int n1 = av.plan_promotions(high_id_prompt.data(), static_cast<int>(high_id_prompt.size()), 512, upd, true);
    CHECK(n1 == 300);
    // Tail-slot eviction order: cold untouched evictions must drain highest-ID tail slots (24575..), never low-ID BPE (2048..).
    CHECK(upd[0].slot > upd[1].slot && upd[299].slot >= 24000);
    for (int i = 1; i < n1; ++i) CHECK(upd[i - 1].slot > upd[i].slot);
    for (int t = 2048; t < 2560; ++t) CHECK(av.is_active(t));
    for (int i = 0; i < 300; ++i) {
        CHECK(av.is_active(100000 + i));
        CHECK(av.global_ema_table()[100000 + i] == 128u);
    }

    // Flood + idle refresh: pinned tokens & hotter high-ID tokens survive.
    av.observe_tokens(flood.data(), static_cast<int>(flood.size()));
    const int n2 = av.plan_idle_refresh(512, upd, true);
    CHECK(n2 == 512);
    for (int t = 0; t < 2048; ++t) CHECK(av.is_active(t));
    for (int i = 0; i < n_spec; ++i) CHECK(av.is_active(specials[i]));
    for (int i = 0; i < 300; ++i) CHECK(av.is_active(100000 + i));

    // on_slot_reset() soft-halves session freq while keeping global_ema 100% intact.
    const uint16_t ema_before = av.global_ema_table()[100000];
    const uint16_t sf_before = av.freq_table()[100000];
    av.on_slot_reset();
    CHECK(av.global_ema_table()[100000] == ema_before);
    CHECK(av.freq_table()[100000] == static_cast<uint16_t>(sf_before >> 1));

    // 2. Q10.6 EMA decay math: 32 blocks (262,144 tokens) = exact ~0.5x half-life; 1 hit expires cleanly.
    const int32_t tok_hi = 210000, tok_lo = 210001;
    for (int i = 0; i < 16; ++i) av.observe_tokens(&tok_hi, 1);  // 16 * 64 = 1024
    av.observe_tokens(&tok_lo, 1);                               // 1 * 64 = 64
    CHECK(av.global_ema_table()[tok_hi] == 1024u);
    CHECK(av.global_ema_table()[tok_lo] == 64u);
    for (int b = 0; b < 32; ++b) av.decay_global_ema();
    CHECK(av.global_ema_table()[tok_hi] >= 490u && av.global_ema_table()[tok_hi] <= 515u);  // ~501
    CHECK(av.global_ema_table()[tok_lo] > 0u && av.global_ema_table()[tok_lo] < 32u);       // ~23
    for (int b = 0; b < 32; ++b) av.decay_global_ema();
    CHECK(av.global_ema_table()[tok_lo] == 0u);  // cleanly reaches 0 by 524K tokens (no zombie)

    // 3. Throttle gate + zero-alloc atomic Q4AVEMA2 save.
    bool saved = false;
    av.set_save_throttle(/*min_dirty=*/5000, /*min_interval_s=*/300.0, /*exit_min_dirty=*/128);
    CHECK(av.maybe_save_ema_file(ema_path.c_str(), /*on_exit=*/false, &err, &saved));
    CHECK(!saved);  // throttled (dirty < 5000 and elapsed < 300s)

    av.set_save_throttle(/*min_dirty=*/100, /*min_interval_s=*/0.0, /*exit_min_dirty=*/128);
    CHECK(av.maybe_save_ema_file(ema_path.c_str(), /*on_exit=*/false, &err, &saved));
    CHECK(saved);
    CHECK(av.dirty_tokens() == 0u);
    CHECK(av.generation() == 1u);

    // Exit throttle skips when dirty < 128, saves when >= 128.
    CHECK(av.maybe_save_ema_file(ema_path.c_str(), /*on_exit=*/true, &err, &saved));
    CHECK(!saved);
    for (int i = 0; i < 130; ++i) av.observe_tokens(&tok_hi, 1);
    CHECK(av.maybe_save_ema_file(ema_path.c_str(), /*on_exit=*/true, &err, &saved));
    CHECK(saved);
    CHECK(av.generation() == 2u);

    g_track_alloc.store(false);
    CHECK(g_hot_allocs.load() == 0);
    CHECK(check_invariants(av));

    // Verify exact fixed 496,704 B on-disk file size (64 B header + 248320 * 2 B).
    struct stat st{};
    CHECK(::stat(ema_path.c_str(), &st) == 0);
    CHECK(static_cast<size_t>(st.st_size) == sizeof(EmaFileHeader) + 248320u * sizeof(uint16_t));

    // 4. M-portability: saved at 24K -> load cleanly at 16K and 32K with ZERO hot allocs!
    for (int target_m : {16384, 32768}) {
        AdaptiveVocabConfig cfg2 = cfg;
        cfg2.active_slots = target_m;
        const size_t sb2 = AdaptiveDraftVocab::required_slab_bytes(cfg2);
        void* slab2 = ::operator new(sb2, std::align_val_t{64});
        AdaptiveDraftVocab av2;
        CHECK(av2.init(cfg2, slab2, sb2, &err, specials, n_spec));

        g_hot_allocs.store(0);
        g_track_alloc.store(true);
        int changed = 0;
        CHECK(av2.load_ema_file(ema_path.c_str(), nullptr, 0, &changed, &err));
        g_track_alloc.store(false);
        CHECK(g_hot_allocs.load() == 0);
        CHECK(changed > 0);
        CHECK(av2.generation() == 2u);
        CHECK(check_invariants(av2));
        CHECK(av2.is_active(tok_hi));
        for (int i = 0; i < 300; ++i) CHECK(av2.is_active(100000 + i));

        av2.destroy();
        ::operator delete(slab2, std::align_val_t{64});
    }

    // 5. Cross-process generation merge + non-blocking flock contention skip.
    {
        AdaptiveVocabConfig cfg_b = cfg;
        const size_t sb_b = AdaptiveDraftVocab::required_slab_bytes(cfg_b);
        void* slab_b = ::operator new(sb_b, std::align_val_t{64});
        AdaptiveDraftVocab av_b;
        CHECK(av_b.init(cfg_b, slab_b, sb_b, &err, specials, n_spec));
        CHECK(av_b.load_ema_file(ema_path.c_str(), nullptr, 0, nullptr, &err));

        // Process A writes a new token (220000 -> gen 3).
        const int32_t tok_a = 220000, tok_b = 220001;
        for (int i = 0; i < 10; ++i) av.observe_tokens(&tok_a, 1);
        CHECK(av.save_ema_file(ema_path.c_str(), &err));
        CHECK(av.generation() == 3u);

        // Hold external flock: non-blocking maybe_save from B skips cleanly without failing.
        const int ext_lfd = ::open(lock_path.c_str(), O_CREAT | O_RDWR, 0644);
        CHECK(ext_lfd >= 0 && ::flock(ext_lfd, LOCK_EX | LOCK_NB) == 0);
        for (int i = 0; i < 10; ++i) av_b.observe_tokens(&tok_b, 1);
        av_b.set_save_throttle(1, 0.0, 1);
        saved = true;
        g_hot_allocs.store(0);
        g_track_alloc.store(true);
        CHECK(av_b.maybe_save_ema_file(ema_path.c_str(), /*on_exit=*/false, &err, &saved));
        g_track_alloc.store(false);
        CHECK(!saved && g_hot_allocs.load() == 0);
        ::flock(ext_lfd, LOCK_UN);
        ::close(ext_lfd);

        // Release lock: B saves and merges A's tok_a + B's tok_b -> gen 4!
        g_hot_allocs.store(0);
        g_track_alloc.store(true);
        CHECK(av_b.maybe_save_ema_file(ema_path.c_str(), /*on_exit=*/false, &err, &saved));
        g_track_alloc.store(false);
        CHECK(saved && g_hot_allocs.load() == 0 && av_b.generation() == 4u);
        CHECK(av_b.global_ema_table()[tok_a] >= 640u && av_b.global_ema_table()[tok_b] >= 640u);

        av_b.destroy();
        ::operator delete(slab_b, std::align_val_t{64});
    }

    // 6. Legacy v1 "QADV" fallback load + checksum corruption rejection.
    {
        std::vector<int32_t> v1_ids(16384);
        for (int i = 0; i < 16384; ++i) v1_ids[i] = i;
        v1_ids[3000] = 230000;
        const uint32_t hdr[4] = {AdaptiveDraftVocab::kPersistMagic, AdaptiveDraftVocab::kPersistVersion, 248320u, 16384u};
        FILE* fp = std::fopen(v1_path.c_str(), "wb");
        CHECK(fp != nullptr);
        CHECK(std::fwrite(hdr, sizeof(uint32_t), 4, fp) == 4u);
        CHECK(std::fwrite(v1_ids.data(), sizeof(int32_t), v1_ids.size(), fp) == v1_ids.size());
        std::fclose(fp);

        AdaptiveDraftVocab av_v1;
        void* slab_v1 = ::operator new(slab_b, std::align_val_t{64});
        CHECK(av_v1.init(cfg, slab_v1, slab_b, &err, specials, n_spec));
        CHECK(av_v1.load_ids_file(v1_path.c_str(), nullptr, 0, nullptr, &err));
        CHECK(av_v1.is_active(230000) && av_v1.global_ema_table()[230000] > 0u);
        CHECK(check_invariants(av_v1));

        // Corrupt 1 byte in Q4AVEMA2 payload -> must reject cleanly.
        const int cfd = ::open(ema_path.c_str(), O_RDWR);
        CHECK(cfd >= 0);
        uint8_t b = 0;
        CHECK(::pread(cfd, &b, 1, sizeof(EmaFileHeader) + 123) == 1);
        b ^= 0xFFu;
        CHECK(::pwrite(cfd, &b, 1, sizeof(EmaFileHeader) + 123) == 1);
        ::close(cfd);
        CHECK(!av_v1.load_ema_file(ema_path.c_str(), nullptr, 0, nullptr, &err));

        av_v1.destroy();
        ::operator delete(slab_v1, std::align_val_t{64});
    }

    std::remove(ema_path.c_str());
    std::remove(lock_path.c_str());
    std::remove(v1_path.c_str());
    av.destroy();
    ::operator delete(slab, std::align_val_t{64});
    std::printf("q4_adaptive_vocab_test: PASS (M=24576, slab=%.2f MiB, Q4AVEMA2=496704B, hot_allocs=0)\n",
                slab_b / 1048576.0);
    return 0;
}
