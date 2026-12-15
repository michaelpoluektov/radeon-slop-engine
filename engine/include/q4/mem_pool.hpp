// engine/include/q4/mem_pool.hpp - Hard-bounded static memory pool and allocation guard.
//
// Guarantees OOM is structurally impossible on the 24 GiB unified-memory Radeon 780M iGPU:
//   - All weight, KV, GDN, scratch, and transient vision allocations come from a single
//     budgeted StaticPool capped at <= pool_cap_bytes (default configurable via --pool-mib).
//   - Read-only weights use hipHostMallocMapped | hipHostMallocNonCoherent (79.3 GB/s iGPU
//     read bandwidth measured on this ThinkPad P14s DDR5-5600 UMA vs 70.7-73.4 GB/s GTT).
//   - Once seal() is called after engine init(), unexpected dynamic allocations increment
//     untracked_alloc_count and can be rejected cleanly with an error instead of crashing.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>

extern "C" {
void q4_host_alloc_allow_push() noexcept;
void q4_host_alloc_allow_pop() noexcept;
}

namespace strata::q4lite {

enum class ArenaKind : int {
    WeightsNonCoherent = 0,  // Read-only trunk + resident experts (hipHostMallocNonCoherent)
    DeviceMutable = 1,       // Small device tables, router/MTP weights, misc device state
    KvPages = 2,             // Bounded StrixRadixPagedArena 64-token KV macro-pages
    GdnSlots = 3,            // 1..2 active slots' GDN S + conv1d + PLE conv state
    Scratch = 4,             // Prefill/decode/verify activation scratch
    VisionTransient = 5,     // On-demand Vision weights + patch workspace (0 when idle)
    HostControl = 6,         // Pinned staging, embed LRU, direct-IO bounce buffers
    Count = 7
};

const char* arena_kind_name(ArenaKind k);

struct PoolStats {
    uint64_t cap_bytes = 0;
    uint64_t used_bytes = 0;
    uint64_t peak_bytes = 0;
    uint64_t arena_used[static_cast<int>(ArenaKind::Count)] = {};
    int kv_used_pages = 0;
    int kv_free_pages = 0;
    uint64_t untracked_allocs = 0;
    uint64_t host_untracked_allocs = 0;
    bool sealed = false;
};

struct PoolAllocOptions {
    size_t cap_bytes = 24ULL << 30;        // Hard unified RAM cap (<= 24 GiB)
    int device = 0;
    bool strict_seal = false;              // Fail allocs when sealed (except VisionTransient)
    bool use_noncoherent_weights = true;   // hipHostMallocMapped | hipHostMallocNonCoherent
};

class StaticPool {
public:
    StaticPool() = default;
    ~StaticPool();
    StaticPool(const StaticPool&) = delete;
    StaticPool& operator=(const StaticPool&) = delete;

    bool init(const PoolAllocOptions& opt, std::string& err);
    void destroy();
    bool active() const;

    // Allocates `bytes` (aligned to `align`, power of 2 >= 256) in `kind`.
    // Returns nullptr and sets `err` (e.g. "OOM_POOL: ...") if cap_bytes would be exceeded.
    // For WeightsNonCoherent, returns a device-accessible pointer (same pointer on UMA/mapped).
    // If host_ptr_out is non-null, writes the CPU-accessible pointer (equal to return value
    // for mapped/host arenas, nullptr for pure device allocations).
    void* alloc(ArenaKind kind, size_t bytes, size_t align, const char* tag, std::string& err,
                void** host_ptr_out = nullptr);

    // Releases a previously allocated slice (primarily VisionTransient or teardown).
    void free_slice(ArenaKind kind, void* ptr);

    // Releases all slices in a specific arena (e.g. VisionTransient after image encoding).
    void reset_arena(ArenaKind kind);

    // Seals steady-state arenas after init(). Allocations in sealed state increment
    // untracked_allocs (except VisionTransient which is explicitly budgeted on-demand).
    void seal();
    void unseal();
    bool sealed() const;

    void set_kv_page_counts(int used_pages, int free_pages);
    void record_untracked_alloc();

    uint64_t cap_bytes() const;
    uint64_t remaining_bytes() const;
    PoolStats stats() const;

    // Formats the exact HARNESS_API.md MEM_STATS response line:
    //   MEM total_mib=... used_mib=... weights_mib=... kv_used_pages=... kv_free_pages=...
    //       gdn_mib=... scratch_mib=... vision_mib=... untracked_allocs=... host_untracked_allocs=...
    size_t format_mem_stats(char* buf, size_t cap) const noexcept;
    std::string format_mem_stats() const;

private:
    struct Impl;
    Impl* p_ = nullptr;
};

// RAII scope allowing intentional cold/transient host allocations (e.g. VisionTransient,
// first-time KFD graph capture) while the global host allocation guard is sealed.
class ScopedAllowHostAlloc {
public:
    ScopedAllowHostAlloc() noexcept { q4_host_alloc_allow_push(); }
    ~ScopedAllowHostAlloc() noexcept { q4_host_alloc_allow_pop(); }
    ScopedAllowHostAlloc(const ScopedAllowHostAlloc&) = delete;
    ScopedAllowHostAlloc& operator=(const ScopedAllowHostAlloc&) = delete;
};

uint64_t host_untracked_allocs() noexcept;
uint64_t host_untracked_bytes() noexcept;
void reset_host_untracked_allocs() noexcept;
void host_alloc_guard_set_sealed(bool sealed) noexcept;
bool host_alloc_guard_sealed() noexcept;

// Process-wide engine static pool (initialized by main() / tests before model load).
StaticPool& global_pool();

}  // namespace strata::q4lite
