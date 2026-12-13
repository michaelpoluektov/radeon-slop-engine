// q4_mem_pool_test: lean unit test for StaticPool hard-bounded UMA cap, NonCoherent weights,
// exact per-arena accounting, VisionTransient reset, seal() guard, and MEM_STATS format.
#include "q4/mem_pool.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace strata::q4lite;

static int g_bad = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++g_bad; } } while (0)

int main() {
    constexpr size_t kMiB = 1ULL << 20;
    constexpr size_t kCap = 64 * kMiB;

    StaticPool pool;
    PoolAllocOptions opt;
    opt.cap_bytes = kCap;
    opt.device = 0;
    opt.strict_seal = false;
    opt.use_noncoherent_weights = true;

    std::string err;
    CHECK(pool.init(opt, err));
    CHECK(pool.active());
    CHECK(pool.cap_bytes() == kCap);
    CHECK(pool.remaining_bytes() == kCap);

    // 1. WeightsNonCoherent: CPU direct write -> GPU D2D -> D2H readback verification
    void* w_host = nullptr;
    void* w_dev = pool.alloc(ArenaKind::WeightsNonCoherent, 16 * kMiB, 256, "test_weights", err, &w_host);
    CHECK(w_dev != nullptr);
    CHECK(w_host != nullptr);  // Expect mapped NonCoherent on gfx1103 UMA
    CHECK((reinterpret_cast<uintptr_t>(w_dev) & 255) == 0);

    void* dm_dev = pool.alloc(ArenaKind::DeviceMutable, 4 * kMiB, 256, "test_dev_mut", err);
    CHECK(dm_dev != nullptr);

    if (w_dev && w_host && dm_dev) {
        constexpr size_t kCheckN = 65536;
        auto* hw = static_cast<uint8_t*>(w_host);
        for (size_t i = 0; i < kCheckN; ++i) hw[i] = static_cast<uint8_t>((i * 131 + 17) & 0xFF);
        CHECK(cudaMemcpy(dm_dev, w_dev, kCheckN, cudaMemcpyDeviceToDevice) == cudaSuccess);
        std::vector<uint8_t> rb(kCheckN, 0);
        CHECK(cudaMemcpy(rb.data(), dm_dev, kCheckN, cudaMemcpyDeviceToHost) == cudaSuccess);
        CHECK(std::memcmp(rb.data(), hw, kCheckN) == 0);
    }

    // 2. Exact accounting across arenas + KV page counts
    void* kv_p = pool.alloc(ArenaKind::KvPages, 8 * kMiB, 256, "test_kv", err);
    void* gdn_p = pool.alloc(ArenaKind::GdnSlots, 4 * kMiB, 256, "test_gdn", err);
    void* scr_p = pool.alloc(ArenaKind::Scratch, 8 * kMiB, 256, "test_scratch", err);
    void* hc_p = pool.alloc(ArenaKind::HostControl, 4 * kMiB, 4096, "test_host_ctrl", err);
    CHECK(kv_p && gdn_p && scr_p && hc_p);
    CHECK((reinterpret_cast<uintptr_t>(hc_p) & 4095) == 0);
    pool.set_kv_page_counts(12, 52);

    // Total used so far: 16 + 4 + 8 + 4 + 8 + 4 = 44 MiB (remaining = 20 MiB)
    PoolStats st = pool.stats();
    CHECK(st.used_bytes == 44 * kMiB);
    CHECK(st.peak_bytes == 44 * kMiB);
    CHECK(pool.remaining_bytes() == 20 * kMiB);
    CHECK(st.arena_used[static_cast<int>(ArenaKind::WeightsNonCoherent)] == 16 * kMiB);
    CHECK(st.arena_used[static_cast<int>(ArenaKind::DeviceMutable)] == 4 * kMiB);
    CHECK(st.arena_used[static_cast<int>(ArenaKind::KvPages)] == 8 * kMiB);
    CHECK(st.arena_used[static_cast<int>(ArenaKind::GdnSlots)] == 4 * kMiB);
    CHECK(st.arena_used[static_cast<int>(ArenaKind::Scratch)] == 8 * kMiB);
    CHECK(st.arena_used[static_cast<int>(ArenaKind::HostControl)] == 4 * kMiB);

    // 3. Hard cap OOM rejection (request 24 MiB when only 20 MiB remain)
    err.clear();
    void* oom_p = pool.alloc(ArenaKind::Scratch, 24 * kMiB, 256, "too_big", err);
    CHECK(oom_p == nullptr);
    CHECK(err.rfind("OOM_POOL: ", 0) == 0);
    CHECK(pool.stats().used_bytes == 44 * kMiB);

    // 4. VisionTransient alloc + reset_arena back to 0
    void* vis1 = pool.alloc(ArenaKind::VisionTransient, 6 * kMiB, 256, "vis_w", err);
    void* vis2 = pool.alloc(ArenaKind::VisionTransient, 4 * kMiB, 256, "vis_ws", err);
    CHECK(vis1 != nullptr && vis2 != nullptr);
    CHECK(pool.stats().arena_used[static_cast<int>(ArenaKind::VisionTransient)] == 10 * kMiB);
    CHECK(pool.stats().used_bytes == 54 * kMiB);
    CHECK(pool.stats().peak_bytes == 54 * kMiB);

    pool.reset_arena(ArenaKind::VisionTransient);
    CHECK(pool.stats().arena_used[static_cast<int>(ArenaKind::VisionTransient)] == 0);
    CHECK(pool.stats().used_bytes == 44 * kMiB);
    CHECK(pool.remaining_bytes() == 20 * kMiB);

    // 5. format_mem_stats exact format check
    const std::string line = pool.format_mem_stats();
    const std::string expected =
        "MEM total_mib=64 used_mib=44 weights_mib=16 kv_used_pages=12 kv_free_pages=52 "
        "gdn_mib=4 scratch_mib=8 vision_mib=0 untracked_allocs=0";
    if (line != expected) {
        std::printf("FAIL format_mem_stats:\n  got:  %s\n  want: %s\n", line.c_str(), expected.c_str());
        ++g_bad;
    }

    // 6. Non-strict seal(): VisionTransient allowed without incrementing untracked_allocs; others increment
    pool.seal();
    CHECK(pool.sealed());
    void* vis3 = pool.alloc(ArenaKind::VisionTransient, 2 * kMiB, 256, "vis_sealed", err);
    CHECK(vis3 != nullptr);
    CHECK(pool.stats().untracked_allocs == 0);
    pool.reset_arena(ArenaKind::VisionTransient);

    void* late_s = pool.alloc(ArenaKind::Scratch, 1 * kMiB, 256, "late_scratch", err);
    CHECK(late_s != nullptr);
    CHECK(pool.stats().untracked_allocs == 1);
    pool.free_slice(ArenaKind::Scratch, late_s);
    pool.record_untracked_alloc();
    CHECK(pool.stats().untracked_allocs == 2);

    // 7. Strict seal(): rejects non-VisionTransient with "ERR OOM_POOL: pool is sealed"
    pool.destroy();
    CHECK(!pool.active());
    opt.strict_seal = true;
    CHECK(pool.init(opt, err));
    pool.seal();
    err.clear();
    void* rej = pool.alloc(ArenaKind::DeviceMutable, 1 * kMiB, 256, "sealed_dm", err);
    CHECK(rej == nullptr);
    CHECK(err == "ERR OOM_POOL: pool is sealed");
    CHECK(pool.stats().untracked_allocs == 1);
    void* vis_ok = pool.alloc(ArenaKind::VisionTransient, 2 * kMiB, 256, "vis_strict", err);
    CHECK(vis_ok != nullptr);
    CHECK(pool.stats().untracked_allocs == 1);
    pool.reset_arena(ArenaKind::VisionTransient);
    CHECK(pool.stats().used_bytes == 0);
    pool.unseal();
    CHECK(!pool.sealed());
    void* ok_after = pool.alloc(ArenaKind::DeviceMutable, 1 * kMiB, 256, "unsealed_dm", err);
    CHECK(ok_after != nullptr);
    pool.free_slice(ArenaKind::DeviceMutable, ok_after);
    CHECK(pool.stats().used_bytes == 0);

    pool.destroy();
    if (g_bad == 0) std::printf("q4_mem_pool_test: ok (%s)\n", line.c_str());
    return g_bad == 0 ? 0 : 1;
}
