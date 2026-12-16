// engine/src/pool/mem_pool.cpp - Hard-bounded static memory pool and allocation guard.
#include "q4/mem_pool.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <new>

#ifdef __linux__
#include <execinfo.h>
#include <unistd.h>
#endif

namespace {

alignas(64) std::atomic<bool> g_host_alloc_sealed{false};
alignas(64) std::atomic<uint64_t> g_host_untracked_allocs{0};
alignas(64) std::atomic<uint64_t> g_host_untracked_bytes{0};
std::atomic<int> g_host_alloc_trap_mode{0};   // 0 = count only, 1 = abort+backtrace, 2 = log first 32
std::atomic<uint32_t> g_host_alloc_log_count{0};

thread_local int t_host_alloc_allow_depth = 0;
thread_local bool t_host_alloc_in_hook = false;

int parse_trap_host_alloc_env() noexcept {
    const char* e = std::getenv("Q4_TRAP_HOST_ALLOC");
    if (!e || !e[0] || e[0] == '0') return 0;
    if (std::strcmp(e, "log") == 0 || std::strcmp(e, "warn") == 0 || std::strcmp(e, "2") == 0) return 2;
    if (std::strcmp(e, "off") == 0 || std::strcmp(e, "false") == 0 || std::strcmp(e, "no") == 0) return 0;
    return 1;
}

void on_host_alloc_post_seal(size_t size) noexcept {
    if (t_host_alloc_allow_depth > 0 || t_host_alloc_in_hook) return;
    t_host_alloc_in_hook = true;
    const uint64_t seq = g_host_untracked_allocs.fetch_add(1, std::memory_order_relaxed) + 1;
    g_host_untracked_bytes.fetch_add(static_cast<uint64_t>(size), std::memory_order_relaxed);
    const int mode = g_host_alloc_trap_mode.load(std::memory_order_relaxed);
    if (mode != 0) {
        const bool should_log = (mode == 1) || (g_host_alloc_log_count.fetch_add(1, std::memory_order_relaxed) < 32u);
        if (should_log) {
            char msg[192];
            const int n = std::snprintf(
                msg, sizeof(msg),
                "[q4_host_alloc_guard] UNTRACKED post-seal operator new #%llu (%zu bytes)%s\n",
                static_cast<unsigned long long>(seq), size,
                mode == 1 ? " [Q4_TRAP_HOST_ALLOC=1 -> ABORT]" : "");
#ifdef __linux__
            if (n > 0) {
                const ssize_t ignored = ::write(STDERR_FILENO, msg, static_cast<size_t>(n < static_cast<int>(sizeof(msg)) ? n : static_cast<int>(sizeof(msg)) - 1));
                (void)ignored;
            }
            void* frames[24];
            const int nf = ::backtrace(frames, 24);
            if (nf > 0) ::backtrace_symbols_fd(frames, nf, STDERR_FILENO);
#else
            if (n > 0) std::fputs(msg, stderr);
#endif
        }
        if (mode == 1) std::abort();
    }
    t_host_alloc_in_hook = false;
}

inline void* guarded_host_alloc(size_t size, size_t align) noexcept {
    if (g_host_alloc_sealed.load(std::memory_order_acquire)) {
        on_host_alloc_post_seal(size);
    }
    const size_t req = (size == 0) ? 1u : size;
    if (align <= alignof(std::max_align_t)) {
        return std::malloc(req);
    }
    const size_t eff_align = std::max<size_t>(align, sizeof(void*));
    void* p = nullptr;
    if (posix_memalign(&p, eff_align, req) != 0) return nullptr;
    return p;
}

inline void* guarded_host_alloc_throw(size_t size, size_t align) {
    for (;;) {
        if (void* p = guarded_host_alloc(size, align)) return p;
        std::new_handler nh = std::get_new_handler();
        if (!nh) throw std::bad_alloc();
        nh();
    }
}

}  // namespace

extern "C" {

void q4_host_alloc_allow_push() noexcept {
    ++t_host_alloc_allow_depth;
}

void q4_host_alloc_allow_pop() noexcept {
    if (t_host_alloc_allow_depth > 0) --t_host_alloc_allow_depth;
}

int q4_host_alloc_is_sealed() noexcept {
    return g_host_alloc_sealed.load(std::memory_order_acquire) ? 1 : 0;
}

}  // extern "C"

void* operator new(std::size_t size) {
    return guarded_host_alloc_throw(size, alignof(std::max_align_t));
}
void* operator new[](std::size_t size) {
    return guarded_host_alloc_throw(size, alignof(std::max_align_t));
}
void* operator new(std::size_t size, const std::nothrow_t&) noexcept {
    return guarded_host_alloc(size, alignof(std::max_align_t));
}
void* operator new[](std::size_t size, const std::nothrow_t&) noexcept {
    return guarded_host_alloc(size, alignof(std::max_align_t));
}
void operator delete(void* ptr) noexcept { std::free(ptr); }
void operator delete[](void* ptr) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::size_t) noexcept { std::free(ptr); }
void operator delete[](void* ptr, std::size_t) noexcept { std::free(ptr); }
void operator delete(void* ptr, const std::nothrow_t&) noexcept { std::free(ptr); }
void operator delete[](void* ptr, const std::nothrow_t&) noexcept { std::free(ptr); }

#if defined(__cpp_aligned_new) && __cpp_aligned_new >= 201606L
void* operator new(std::size_t size, std::align_val_t al) {
    return guarded_host_alloc_throw(size, static_cast<size_t>(al));
}
void* operator new[](std::size_t size, std::align_val_t al) {
    return guarded_host_alloc_throw(size, static_cast<size_t>(al));
}
void* operator new(std::size_t size, std::align_val_t al, const std::nothrow_t&) noexcept {
    return guarded_host_alloc(size, static_cast<size_t>(al));
}
void* operator new[](std::size_t size, std::align_val_t al, const std::nothrow_t&) noexcept {
    return guarded_host_alloc(size, static_cast<size_t>(al));
}
void operator delete(void* ptr, std::align_val_t) noexcept { std::free(ptr); }
void operator delete[](void* ptr, std::align_val_t) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::size_t, std::align_val_t) noexcept { std::free(ptr); }
void operator delete[](void* ptr, std::size_t, std::align_val_t) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::align_val_t, const std::nothrow_t&) noexcept { std::free(ptr); }
void operator delete[](void* ptr, std::align_val_t, const std::nothrow_t&) noexcept { std::free(ptr); }
#endif

namespace strata::q4lite {

namespace {

constexpr size_t kMinAlign = 256;
constexpr size_t kHipGuaranteedAlign = 4096;
constexpr size_t kMaxSlices = 4096;

inline bool is_pow2(size_t x) noexcept { return x != 0 && (x & (x - 1)) == 0; }

inline bool align_up_checked(size_t n, size_t a, size_t& out) noexcept {
    if (n > SIZE_MAX - (a - 1)) return false;
    out = (n + a - 1) & ~(a - 1);
    return true;
}

inline uint64_t bytes_to_mib_ceil(uint64_t b) noexcept {
    return b == 0 ? 0 : ((b + (1ULL << 20) - 1) >> 20);
}

enum class Backing : uint8_t {
    None = 0,
    HipDevice = 1,
    HipHostMapped = 2,
    HostAligned = 3,
};

struct SliceEntry {
    bool used = false;
    ArenaKind kind = ArenaKind::DeviceMutable;
    Backing backing = Backing::None;
    void* raw_ptr = nullptr;
    void* dev_ptr = nullptr;
    void* host_ptr = nullptr;
    size_t alloc_bytes = 0;
    char tag[48] = {};
};

void release_backing(Backing backing, void* raw_ptr) noexcept {
    if (!raw_ptr) return;
    switch (backing) {
        case Backing::HipDevice:
            (void)cudaFree(raw_ptr);
            break;
        case Backing::HipHostMapped:
            (void)cudaFreeHost(raw_ptr);
            break;
        case Backing::HostAligned:
            std::free(raw_ptr);
            break;
        case Backing::None:
            break;
    }
}

bool ptr_aligned(const void* p, size_t align) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & (align - 1)) == 0;
}

}  // namespace

const char* arena_kind_name(ArenaKind k) {
    switch (k) {
        case ArenaKind::WeightsNonCoherent: return "WeightsNonCoherent";
        case ArenaKind::DeviceMutable: return "DeviceMutable";
        case ArenaKind::KvPages: return "KvPages";
        case ArenaKind::GdnSlots: return "GdnSlots";
        case ArenaKind::Scratch: return "Scratch";
        case ArenaKind::VisionTransient: return "VisionTransient";
        case ArenaKind::HostControl: return "HostControl";
        default: return "Unknown";
    }
}

struct StaticPool::Impl {
    mutable std::mutex mu;
    PoolAllocOptions opt;
    uint64_t cap_bytes = 0;
    uint64_t used_bytes = 0;
    uint64_t peak_bytes = 0;
    uint64_t arena_used[static_cast<int>(ArenaKind::Count)] = {};
    int kv_used_pages = 0;
    int kv_free_pages = 0;
    uint64_t untracked_allocs = 0;
    bool sealed = false;
    size_t live_slices = 0;
    SliceEntry slices[kMaxSlices];
};

StaticPool::~StaticPool() { destroy(); }

bool StaticPool::init(const PoolAllocOptions& opt, std::string& err) {
    destroy();
    if (opt.cap_bytes == 0) {
        err = "OOM_POOL: cap_bytes must be > 0";
        return false;
    }
    const cudaError_t e = cudaSetDevice(opt.device);
    if (e != cudaSuccess) {
        (void)cudaGetLastError();
        err = std::string("OOM_POOL: cudaSetDevice failed: ") + cudaGetErrorString(e);
        return false;
    }
    Impl* impl = new Impl();
    impl->opt = opt;
    impl->cap_bytes = static_cast<uint64_t>(opt.cap_bytes);
    p_ = impl;
    return true;
}

void StaticPool::destroy() {
    if (this == &global_pool()) host_alloc_guard_set_sealed(false);
    Impl* impl = p_;
    if (!impl) return;
    {
        std::lock_guard<std::mutex> lk(impl->mu);
        for (size_t i = 0; i < kMaxSlices; ++i) {
            SliceEntry& s = impl->slices[i];
            if (!s.used) continue;
            release_backing(s.backing, s.raw_ptr);
            s = SliceEntry{};
        }
        impl->live_slices = 0;
        impl->used_bytes = 0;
        for (int k = 0; k < static_cast<int>(ArenaKind::Count); ++k) impl->arena_used[k] = 0;
        impl->kv_used_pages = 0;
        impl->kv_free_pages = 0;
        impl->sealed = false;
    }
    p_ = nullptr;
    delete impl;
}

bool StaticPool::active() const { return p_ != nullptr; }

void* StaticPool::alloc(ArenaKind kind, size_t bytes, size_t align, const char* tag, std::string& err,
                        void** host_ptr_out) {
    if (host_ptr_out) *host_ptr_out = nullptr;
    Impl* impl = p_;
    if (!impl) {
        err = "OOM_POOL: pool is not initialized";
        return nullptr;
    }
    const int ki = static_cast<int>(kind);
    if (ki < 0 || ki >= static_cast<int>(ArenaKind::Count)) {
        err = "OOM_POOL: invalid arena kind";
        return nullptr;
    }
    if (bytes == 0) {
        err = "OOM_POOL: zero-byte allocation";
        return nullptr;
    }
    if (align < kMinAlign) align = kMinAlign;
    if (!is_pow2(align)) {
        err = "OOM_POOL: alignment must be a power of 2";
        return nullptr;
    }

    size_t base_bytes = 0;
    if (!align_up_checked(bytes, kMinAlign, base_bytes)) {
        err = "OOM_POOL: allocation size overflow";
        return nullptr;
    }

    std::lock_guard<std::mutex> lk(impl->mu);

    if (impl->sealed && kind != ArenaKind::VisionTransient) {
        ++impl->untracked_allocs;
        if (impl->opt.strict_seal) {
            err = "ERR OOM_POOL: pool is sealed";
            return nullptr;
        }
    }

    // Reserve extra alignment slack only if caller requires alignment > guaranteed allocator alignment.
#if defined(Q4_USE_KFD)
    const size_t guaranteed_align = (base_bytes >= (2ULL << 20)) ? (2ULL << 20) : kHipGuaranteedAlign;
#else
    const size_t guaranteed_align = kHipGuaranteedAlign;
#endif
    const bool hip_pad = (kind != ArenaKind::HostControl) && (align > guaranteed_align);
    size_t charge_bytes = base_bytes;
    if (hip_pad) {
        if (base_bytes > SIZE_MAX - align) {
            err = "OOM_POOL: allocation size overflow";
            return nullptr;
        }
        charge_bytes = base_bytes + align;
    }

    const uint64_t rem = impl->cap_bytes > impl->used_bytes ? impl->cap_bytes - impl->used_bytes : 0;
    if (static_cast<uint64_t>(charge_bytes) > rem) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "OOM_POOL: %s (%s) requested %zu bytes (%zu MiB), remaining %llu bytes (%llu MiB) of cap %llu MiB",
                      tag ? tag : "unnamed", arena_kind_name(kind), charge_bytes, charge_bytes >> 20,
                      static_cast<unsigned long long>(rem), static_cast<unsigned long long>(rem >> 20),
                      static_cast<unsigned long long>(impl->cap_bytes >> 20));
        err = buf;
        return nullptr;
    }

    // Locate a free fixed-table slot before touching HIP/OS allocators (zero dynamic heap growth).
    size_t slot_idx = kMaxSlices;
    for (size_t i = 0; i < kMaxSlices; ++i) {
        if (!impl->slices[i].used) {
            slot_idx = i;
            break;
        }
    }
    if (slot_idx == kMaxSlices) {
        err = "OOM_POOL: slice table exhausted";
        return nullptr;
    }

    void* raw = nullptr;
    void* dev_p = nullptr;
    void* host_p = nullptr;
    Backing backing = Backing::None;

    if (kind == ArenaKind::HostControl) {
        bool host_ok = false;
        if (align <= kHipGuaranteedAlign) {
            (void)cudaSetDevice(impl->opt.device);
#if defined(STRATA_USE_HIP)
            const hipError_t he = hipHostMalloc(&raw, charge_bytes, hipHostMallocPortable | hipHostMallocMapped);
            if (he == hipSuccess && raw != nullptr && ptr_aligned(raw, align)) {
                void* mapped_dev = nullptr;
                if (hipHostGetDevicePointer(&mapped_dev, raw, 0) == hipSuccess && mapped_dev != nullptr) {
                    dev_p = mapped_dev;
                } else {
                    (void)hipGetLastError();
                    dev_p = raw;
                }
                host_p = raw;
                backing = Backing::HipHostMapped;
                host_ok = true;
            } else {
                (void)hipGetLastError();
                if (raw) {
                    (void)cudaFreeHost(raw);
                    raw = nullptr;
                }
            }
#else
            const cudaError_t ce = cudaHostAlloc(&raw, charge_bytes, cudaHostAllocPortable | cudaHostAllocMapped);
            if (ce == cudaSuccess && raw != nullptr && ptr_aligned(raw, align)) {
                void* mapped_dev = nullptr;
                if (cudaHostGetDevicePointer(&mapped_dev, raw, 0) == cudaSuccess && mapped_dev != nullptr) {
                    dev_p = mapped_dev;
                } else {
                    (void)cudaGetLastError();
                    dev_p = raw;
                }
                host_p = raw;
                backing = Backing::HipHostMapped;
                host_ok = true;
            } else {
                (void)cudaGetLastError();
                if (raw) {
                    (void)cudaFreeHost(raw);
                    raw = nullptr;
                }
            }
#endif
        }
        if (!host_ok) {
            if (posix_memalign(&raw, align, charge_bytes) != 0 || raw == nullptr) {
                char buf[256];
                std::snprintf(buf, sizeof(buf), "OOM_POOL: posix_memalign failed for %s (%zu MiB)",
                              tag ? tag : "unnamed", charge_bytes >> 20);
                err = buf;
                return nullptr;
            }
            dev_p = raw;
            host_p = raw;
            backing = Backing::HostAligned;
        }
    } else {
        const cudaError_t se = cudaSetDevice(impl->opt.device);
        if (se != cudaSuccess) {
            (void)cudaGetLastError();
            err = std::string("OOM_POOL: cudaSetDevice failed: ") + cudaGetErrorString(se);
            return nullptr;
        }

        auto try_noncoherent_host = [&]() -> bool {
#if defined(STRATA_USE_HIP)
            unsigned int flags = hipHostMallocMapped;
#ifdef hipHostMallocNonCoherent
            flags |= hipHostMallocNonCoherent;
#endif
            hipError_t he = hipHostMalloc(&raw, charge_bytes, flags);
            if (he == hipSuccess && raw != nullptr) {
                he = hipHostGetDevicePointer(&dev_p, raw, 0);
                if (he == hipSuccess && dev_p != nullptr) {
                    host_p = raw;
                    backing = Backing::HipHostMapped;
                    return true;
                }
                (void)hipGetLastError();
                (void)cudaFreeHost(raw);
                raw = nullptr;
                dev_p = nullptr;
            } else {
                (void)hipGetLastError();
                raw = nullptr;
            }
#endif
            return false;
        };

        // Allocate CPU-mapped USERPTR non-coherent memory only when the caller requests a host pointer.
        // Device-only WeightsNonCoherent allocations (host_ptr_out == nullptr, e.g. 11.34 GiB Section 4
        // experts) prefer cudaMalloc (non-coherent GTT on UMA), avoiding synchronous THP compaction stalls
        // in madvise(MADV_POPULATE_WRITE) while preserving full GPU bandwidth.
        if (kind == ArenaKind::WeightsNonCoherent && impl->opt.use_noncoherent_weights && host_ptr_out != nullptr) {
            (void)try_noncoherent_host();
        }

        if (backing == Backing::None) {
            const cudaError_t ce = cudaMalloc(&raw, charge_bytes);
            if (ce == cudaSuccess && raw != nullptr) {
                dev_p = raw;
                host_p = nullptr;
                backing = Backing::HipDevice;
            } else {
                (void)cudaGetLastError();
                raw = nullptr;
                if (kind == ArenaKind::WeightsNonCoherent && impl->opt.use_noncoherent_weights &&
                    host_ptr_out == nullptr && try_noncoherent_host()) {
                    // Fallback succeeded via non-coherent USERPTR if device/GTT allocation was refused.
                } else {
                    char buf[256];
                    std::snprintf(buf, sizeof(buf), "OOM_POOL: cudaMalloc failed for %s (%zu MiB): %s",
                                  tag ? tag : "unnamed", charge_bytes >> 20, cudaGetErrorString(ce));
                    err = buf;
                    return nullptr;
                }
            }
        }

        // Apply alignment adjustment if driver alignment < requested align.
        if (!ptr_aligned(dev_p, align)) {
            if (!hip_pad) {
                // Unexpected sub-page alignment from driver: retry with explicit padding if cap permits.
                release_backing(backing, raw);
                raw = dev_p = host_p = nullptr;
                backing = Backing::None;
                if (base_bytes > SIZE_MAX - align || static_cast<uint64_t>(base_bytes + align) > rem) {
                    err = "OOM_POOL: insufficient cap for alignment padding";
                    return nullptr;
                }
                charge_bytes = base_bytes + align;
                if (kind == ArenaKind::WeightsNonCoherent && impl->opt.use_noncoherent_weights &&
                    host_ptr_out != nullptr && try_noncoherent_host()) {
                    // Retried successfully via padded non-coherent USERPTR.
                } else {
                    const cudaError_t ce = cudaMalloc(&raw, charge_bytes);
                    if (ce != cudaSuccess || raw == nullptr) {
                        (void)cudaGetLastError();
                        err = std::string("OOM_POOL: cudaMalloc retry failed: ") + cudaGetErrorString(ce);
                        return nullptr;
                    }
                    dev_p = raw;
                    backing = Backing::HipDevice;
                }
            }
            const uintptr_t addr = reinterpret_cast<uintptr_t>(dev_p);
            const size_t off = (align - (addr & (align - 1))) & (align - 1);
            dev_p = static_cast<uint8_t*>(dev_p) + off;
            if (host_p) host_p = static_cast<uint8_t*>(host_p) + off;
        }
    }

    SliceEntry& s = impl->slices[slot_idx];
    s.used = true;
    s.kind = kind;
    s.backing = backing;
    s.raw_ptr = raw;
    s.dev_ptr = dev_p;
    s.host_ptr = host_p;
    s.alloc_bytes = charge_bytes;
    std::snprintf(s.tag, sizeof(s.tag), "%s", tag ? tag : "");

    ++impl->live_slices;
    impl->used_bytes += charge_bytes;
    if (impl->used_bytes > impl->peak_bytes) impl->peak_bytes = impl->used_bytes;
    impl->arena_used[ki] += charge_bytes;

    if (host_ptr_out) *host_ptr_out = host_p;
    return (kind == ArenaKind::HostControl) ? host_p : dev_p;
}

void StaticPool::free_slice(ArenaKind kind, void* ptr) {
    Impl* impl = p_;
    if (!impl || !ptr) return;
    const int ki = static_cast<int>(kind);
    if (ki < 0 || ki >= static_cast<int>(ArenaKind::Count)) return;

    std::lock_guard<std::mutex> lk(impl->mu);
    for (size_t i = 0; i < kMaxSlices; ++i) {
        SliceEntry& s = impl->slices[i];
        if (!s.used || s.kind != kind) continue;
        if (s.dev_ptr == ptr || s.host_ptr == ptr || s.raw_ptr == ptr) {
            release_backing(s.backing, s.raw_ptr);
            impl->used_bytes = impl->used_bytes >= s.alloc_bytes ? impl->used_bytes - s.alloc_bytes : 0;
            impl->arena_used[ki] = impl->arena_used[ki] >= s.alloc_bytes ? impl->arena_used[ki] - s.alloc_bytes : 0;
            s = SliceEntry{};
            if (impl->live_slices > 0) --impl->live_slices;
            return;
        }
    }
}

void StaticPool::reset_arena(ArenaKind kind) {
    Impl* impl = p_;
    if (!impl) return;
    const int ki = static_cast<int>(kind);
    if (ki < 0 || ki >= static_cast<int>(ArenaKind::Count)) return;

    std::lock_guard<std::mutex> lk(impl->mu);
    for (size_t i = 0; i < kMaxSlices; ++i) {
        SliceEntry& s = impl->slices[i];
        if (!s.used || s.kind != kind) continue;
        release_backing(s.backing, s.raw_ptr);
        impl->used_bytes = impl->used_bytes >= s.alloc_bytes ? impl->used_bytes - s.alloc_bytes : 0;
        s = SliceEntry{};
        if (impl->live_slices > 0) --impl->live_slices;
    }
    impl->arena_used[ki] = 0;
    if (kind == ArenaKind::KvPages) {
        impl->kv_used_pages = 0;
        impl->kv_free_pages = 0;
    }
}

void StaticPool::seal() {
    Impl* impl = p_;
    if (!impl) return;
    {
        std::lock_guard<std::mutex> lk(impl->mu);
        impl->sealed = true;
    }
    if (this == &global_pool()) host_alloc_guard_set_sealed(true);
}

void StaticPool::unseal() {
    if (this == &global_pool()) host_alloc_guard_set_sealed(false);
    Impl* impl = p_;
    if (!impl) return;
    std::lock_guard<std::mutex> lk(impl->mu);
    impl->sealed = false;
}

bool StaticPool::sealed() const {
    Impl* impl = p_;
    if (!impl) return false;
    std::lock_guard<std::mutex> lk(impl->mu);
    return impl->sealed;
}

void StaticPool::set_kv_page_counts(int used_pages, int free_pages) {
    Impl* impl = p_;
    if (!impl) return;
    std::lock_guard<std::mutex> lk(impl->mu);
    impl->kv_used_pages = used_pages;
    impl->kv_free_pages = free_pages;
}

void StaticPool::record_untracked_alloc() {
    Impl* impl = p_;
    if (!impl) return;
    std::lock_guard<std::mutex> lk(impl->mu);
    ++impl->untracked_allocs;
}

uint64_t StaticPool::cap_bytes() const {
    Impl* impl = p_;
    if (!impl) return 0;
    std::lock_guard<std::mutex> lk(impl->mu);
    return impl->cap_bytes;
}

uint64_t StaticPool::remaining_bytes() const {
    Impl* impl = p_;
    if (!impl) return 0;
    std::lock_guard<std::mutex> lk(impl->mu);
    return impl->cap_bytes > impl->used_bytes ? impl->cap_bytes - impl->used_bytes : 0;
}

PoolStats StaticPool::stats() const {
    PoolStats out;
    Impl* impl = p_;
    if (!impl) return out;
    std::lock_guard<std::mutex> lk(impl->mu);
    out.cap_bytes = impl->cap_bytes;
    out.used_bytes = impl->used_bytes;
    out.peak_bytes = impl->peak_bytes;
    for (int k = 0; k < static_cast<int>(ArenaKind::Count); ++k) out.arena_used[k] = impl->arena_used[k];
    out.kv_used_pages = impl->kv_used_pages;
    out.kv_free_pages = impl->kv_free_pages;
    out.untracked_allocs = impl->untracked_allocs;
    out.host_untracked_allocs = host_untracked_allocs();
    out.sealed = impl->sealed;
    return out;
}

size_t StaticPool::format_mem_stats(char* buf, size_t cap) const noexcept {
    if (!buf || cap == 0) return 0;
    const PoolStats s = stats();
    const int n = std::snprintf(
        buf, cap,
        "MEM total_mib=%llu used_mib=%llu weights_mib=%llu kv_used_pages=%d kv_free_pages=%d "
        "gdn_mib=%llu scratch_mib=%llu vision_mib=%llu untracked_allocs=%llu host_untracked_allocs=%llu",
        static_cast<unsigned long long>(s.cap_bytes >> 20),
        static_cast<unsigned long long>(bytes_to_mib_ceil(s.used_bytes)),
        static_cast<unsigned long long>(bytes_to_mib_ceil(s.arena_used[static_cast<int>(ArenaKind::WeightsNonCoherent)])),
        s.kv_used_pages,
        s.kv_free_pages,
        static_cast<unsigned long long>(bytes_to_mib_ceil(s.arena_used[static_cast<int>(ArenaKind::GdnSlots)])),
        static_cast<unsigned long long>(bytes_to_mib_ceil(s.arena_used[static_cast<int>(ArenaKind::Scratch)])),
        static_cast<unsigned long long>(bytes_to_mib_ceil(s.arena_used[static_cast<int>(ArenaKind::VisionTransient)])),
        static_cast<unsigned long long>(s.untracked_allocs),
        static_cast<unsigned long long>(s.host_untracked_allocs));
    if (n <= 0) { buf[0] = '\0'; return 0; }
    return static_cast<size_t>(n) >= cap ? cap - 1 : static_cast<size_t>(n);
}

std::string StaticPool::format_mem_stats() const {
    char buf[384];
    format_mem_stats(buf, sizeof(buf));
    return std::string(buf);
}

uint64_t host_untracked_allocs() noexcept {
    return g_host_untracked_allocs.load(std::memory_order_relaxed);
}

uint64_t host_untracked_bytes() noexcept {
    return g_host_untracked_bytes.load(std::memory_order_relaxed);
}

void reset_host_untracked_allocs() noexcept {
    g_host_untracked_allocs.store(0, std::memory_order_relaxed);
    g_host_untracked_bytes.store(0, std::memory_order_relaxed);
    g_host_alloc_log_count.store(0, std::memory_order_relaxed);
}

void host_alloc_guard_set_sealed(bool sealed) noexcept {
    if (sealed) {
        const int mode = parse_trap_host_alloc_env();
        g_host_alloc_trap_mode.store(mode, std::memory_order_relaxed);
        g_host_alloc_log_count.store(0, std::memory_order_relaxed);
#ifdef __linux__
        if (mode != 0) {
            // Warm up libgcc_s dlopen inside glibc backtrace() BEFORE arming the guard.
            void* dummy[2];
            (void)::backtrace(dummy, 2);
        }
#endif
        g_host_alloc_sealed.store(true, std::memory_order_release);
    } else {
        g_host_alloc_sealed.store(false, std::memory_order_release);
    }
}

bool host_alloc_guard_sealed() noexcept {
    return g_host_alloc_sealed.load(std::memory_order_acquire);
}

StaticPool& global_pool() {
    static StaticPool pool;
    return pool;
}

}  // namespace strata::q4lite
