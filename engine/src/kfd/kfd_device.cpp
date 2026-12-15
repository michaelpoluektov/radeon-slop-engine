// engine/src/kfd/kfd_device.cpp - KFD/DRM device lifecycle, topology discovery, 2 MiB memory allocator, and VA range index.
#include "kfd_internal.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <fstream>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <thread>
#include <time.h>
#include <unistd.h>

#ifndef MADV_POPULATE_WRITE
#define MADV_POPULATE_WRITE 23
#endif

namespace q4kfd {

namespace {

bool read_sysfs_u64(const std::string& path, const char* key, uint64_t& out) {
    std::ifstream f(path);
    if (!f) return false;
    std::string k;
    uint64_t v = 0;
    while (f >> k >> v) {
        if (k == key) {
            out = v;
            return true;
        }
    }
    return false;
}

void* mmap_aligned(size_t size, int prot, size_t align) {
    if (align <= 4096u) {
        void* p = mmap(nullptr, size, prot, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        return (p == MAP_FAILED) ? nullptr : p;
    }
    const size_t pad = size + align;
    void* raw = mmap(nullptr, pad, prot, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw == MAP_FAILED) return nullptr;
    const uintptr_t base = reinterpret_cast<uintptr_t>(raw);
    const uintptr_t aligned = (base + align - 1u) & ~(align - 1u);
    const size_t lead = aligned - base;
    if (lead > 0) munmap(raw, lead);
    const size_t trail = pad - lead - size;
    if (trail > 0) munmap(reinterpret_cast<void*>(aligned + size), trail);
    return reinterpret_cast<void*>(aligned);
}

void populate_userptr_pages(void* va, size_t size) {
    if (size >= (2u << 20)) {
        (void)madvise(va, size, MADV_HUGEPAGE);
    }
    if (madvise(va, size, MADV_POPULATE_WRITE) == 0) {
        return;
    }
    // Fallback if kernel lacks MADV_POPULATE_WRITE: touch 1 byte per 4 KiB page.
    auto* p = static_cast<volatile uint8_t*>(va);
    for (size_t off = 0; off < size; off += 4096u) {
        p[off] = 0;
    }
}

}  // namespace

Runtime& Runtime::get() {
    static Runtime rt;
    return rt;
}

Runtime::~Runtime() {
    std::lock_guard<std::mutex> lk(mu);
    destroyed = true;
    if (!initialized) return;

    // 1. Destroy all active AQL queues cleanly before freeing BOs.
    std::vector<Stream*> streams_copy = live_streams;
    live_streams.clear();
    default_stream = nullptr;
    for (Stream* s : streams_copy) {
        if (!s) continue;
        if (s->queue_id != 0xffffffffu) {
            struct kfd_ioctl_destroy_queue_args dq{s->queue_id, 0};
            (void)ioctl(kfd_fd, AMDKFD_IOC_DESTROY_QUEUE, &dq);
            s->queue_id = 0xffffffffu;
        }
        destroy_kfd_event(s->sync_event_id);
        s->sync_event_id = 0;
        kfd_free(s->scratch_mem);
        kfd_free(s->stage_mem);
        kfd_free(s->kernarg_mem);
        kfd_free(s->cwsr_mem);
        kfd_free(s->eop_mem);
        kfd_free(s->ring_mem);
        kfd_free(s->queue_mem);
        delete s;
    }

    // 2. Free loaded code object GPU images.
    for (FatbinModule* mod : modules) {
        if (mod && mod->loaded) {
            kfd_free(mod->gpu_image);
            mod->loaded = false;
        }
    }

    // 3. Free any leaked user allocations.
    for (const auto& kv : user_allocs) {
        kfd_free(kv.second);
    }
    user_allocs.clear();
    va_ranges.clear();

    // 4. Free shared signal/event pools and unmap doorbell page.
    kfd_free(signal_pool);
    if (event_page_ready) kfd_free(event_page);
    if (doorbell_page) {
        munmap(doorbell_page, 0x2000);
        doorbell_page = nullptr;
    }
    if (drm_fd >= 0) {
        close(drm_fd);
        drm_fd = -1;
    }
    if (kfd_fd >= 0) {
        close(kfd_fd);
        kfd_fd = -1;
    }
    initialized = false;
}

bool Runtime::discover_gpu() {
    DIR* d = opendir("/sys/class/kfd/kfd/topology/nodes");
    if (!d) return false;
    struct dirent* ent = nullptr;
    while ((ent = readdir(d)) != nullptr) {
        if (ent->d_name[0] == '.') continue;
        const std::string dir = std::string("/sys/class/kfd/kfd/topology/nodes/") + ent->d_name;
        std::ifstream gf(dir + "/gpu_id");
        uint32_t gid = 0;
        if (!(gf >> gid) || gid == 0) continue;

        const std::string props = dir + "/properties";
        uint64_t simd = 0, simd_per_cu = 2, minor = 128, v = 0;
        read_sysfs_u64(props, "simd_count", simd);
        read_sysfs_u64(props, "simd_per_cu", simd_per_cu);
        read_sysfs_u64(props, "drm_render_minor", minor);
        if (simd == 0) continue;

        gpu_id = gid;
        cu_count = static_cast<uint32_t>(simd / (simd_per_cu ? simd_per_cu : 2));
        wgp_count = (cu_count >= 2) ? (cu_count / 2) : cu_count;
        if (read_sysfs_u64(props, "max_slots_scratch_cu", v) && v > 0) max_slots_scratch_cu = static_cast<uint32_t>(v);
        if (read_sysfs_u64(props, "cwsr_size", v) && v > 0) cwsr_size = static_cast<uint32_t>(v);
        if (read_sysfs_u64(props, "ctl_stack_size", v) && v > 0) ctl_stack_size = static_cast<uint32_t>(v);
        if (read_sysfs_u64(props, "lds_size_in_kb", v) && v > 0) lds_size_kb = static_cast<uint32_t>(v);
        if (read_sysfs_u64(props, "max_engine_clk_fcompute", v) && v > 0) max_engine_clk_mhz = static_cast<uint32_t>(v);
        if (read_sysfs_u64(props, "gfx_target_version", v) && v > 0) {
            const uint32_t maj = static_cast<uint32_t>(v / 10000u);
            const uint32_t min = static_cast<uint32_t>((v / 100u) % 100u);
            const uint32_t step = static_cast<uint32_t>(v % 100u);
            std::snprintf(gcn_arch_name, sizeof(gcn_arch_name), "gfx%u%x%x", maj, min, step);
        }
        const std::string bank0 = dir + "/mem_banks/0/properties";
        if (read_sysfs_u64(bank0, "size_in_bytes", v) && v > 0) total_global_mem = v;
        if (read_sysfs_u64(bank0, "width", v) && v > 0) mem_bus_width = static_cast<uint32_t>(v);
        if (read_sysfs_u64(bank0, "mem_clk_max", v) && v > 0) mem_clk_mhz = static_cast<uint32_t>(v);

        char drm_path[64];
        std::snprintf(drm_path, sizeof(drm_path), "/dev/dri/renderD%llu", static_cast<unsigned long long>(minor));
        drm_fd = open(drm_path, O_RDWR | O_CLOEXEC);
        closedir(d);
        return drm_fd >= 0;
    }
    closedir(d);
    return false;
}

bool Runtime::ensure_init() {
    if (initialized) return true;
    if (destroyed) return false;

    kfd_fd = open("/dev/kfd", O_RDWR | O_CLOEXEC);
    if (kfd_fd < 0) {
        std::fprintf(stderr, "[q4kfd] open(/dev/kfd) failed: errno=%d\n", errno);
        return false;
    }
    struct kfd_ioctl_get_version_args ver{};
    if (ioctl(kfd_fd, AMDKFD_IOC_GET_VERSION, &ver) != 0) {
        std::fprintf(stderr, "[q4kfd] GET_VERSION failed: errno=%d\n", errno);
        return false;
    }
    if (!discover_gpu()) {
        std::fprintf(stderr, "[q4kfd] no AMD KFD GPU node found\n");
        return false;
    }

    // Two-step aperture query: first query exact node count (passing > actual fails with EINVAL on Linux 7.3.8).
    struct kfd_ioctl_get_process_apertures_new_args ap_args{};
    if (ioctl(kfd_fd, AMDKFD_IOC_GET_PROCESS_APERTURES_NEW, &ap_args) != 0 || ap_args.num_of_nodes == 0) {
        std::fprintf(stderr, "[q4kfd] GET_PROCESS_APERTURES_NEW(query) failed: errno=%d\n", errno);
        return false;
    }
    std::vector<kfd_process_device_apertures> aps(ap_args.num_of_nodes);
    ap_args.kfd_process_device_apertures_ptr = reinterpret_cast<uint64_t>(aps.data());
    if (ioctl(kfd_fd, AMDKFD_IOC_GET_PROCESS_APERTURES_NEW, &ap_args) != 0) {
        std::fprintf(stderr, "[q4kfd] GET_PROCESS_APERTURES_NEW(fill) failed: errno=%d\n", errno);
        return false;
    }
    for (uint32_t i = 0; i < ap_args.num_of_nodes; ++i) {
        if (aps[i].gpu_id == gpu_id) {
            lds_base = aps[i].lds_base;
            scratch_base = aps[i].scratch_base;
            gpuvm_base = aps[i].gpuvm_base;
            gpuvm_limit = aps[i].gpuvm_limit;
            break;
        }
    }

    struct kfd_ioctl_acquire_vm_args avm{};
    avm.drm_fd = static_cast<uint32_t>(drm_fd);
    avm.gpu_id = gpu_id;
    if (ioctl(kfd_fd, AMDKFD_IOC_ACQUIRE_VM, &avm) != 0) {
        std::fprintf(stderr, "[q4kfd] ACQUIRE_VM failed: errno=%d\n", errno);
        return false;
    }

    // Match ROCR gfx1103 cache policy: default NONCOHERENT, alternate aperture COHERENT.
    struct kfd_ioctl_set_memory_policy_args mp{};
    mp.gpu_id = gpu_id;
    mp.default_policy = KFD_IOC_CACHE_POLICY_NONCOHERENT;
    mp.alternate_policy = KFD_IOC_CACHE_POLICY_COHERENT;
    mp.alternate_aperture_base = 0x200000ULL;
    mp.alternate_aperture_size = 0x7fffffe00000ULL;
    (void)ioctl(kfd_fd, AMDKFD_IOC_SET_MEMORY_POLICY, &mp);

    if (ver.major_version > 1 || (ver.major_version == 1 && ver.minor_version >= 14)) {
        struct kfd_ioctl_runtime_enable_args re{};
        re.mode_mask = 0;
        (void)ioctl(kfd_fd, AMDKFD_IOC_RUNTIME_ENABLE, &re);
    }

    // GFX1103 GPU timestamp counter (amd_signal_t.start_ts/end_ts) runs at 100.0 MHz.
    gpu_clock_freq_hz = 100000000ULL;

    // Pre-allocate coherent uncached GTT signal pool (256 KiB = 4096 signals).
    const uint32_t sig_flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                               KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE | KFD_IOC_ALLOC_MEM_FLAGS_COHERENT |
                               KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED;
    if (!kfd_alloc(kMaxSignals * sizeof(AmdSignal), sig_flags, true, signal_pool)) {
        std::fprintf(stderr, "[q4kfd] signal pool alloc failed\n");
        return false;
    }

    // Optional kill-switch for AQL BARRIER=0 concurrent dispatch (default ON).
    if (const char* env_c = std::getenv("STRATA_KFD_CONCURRENT")) {
        concurrent_enabled = (env_c[0] != '0');
    }

    initialized = true;
    va_ranges.reserve(512);
    user_allocs.reserve(512);
    live_streams.reserve(32);
    default_stream = create_stream();
    return default_stream != nullptr;
}

bool Runtime::kfd_alloc(size_t size, uint32_t flags, bool map_cpu, KfdAlloc& out) {
    out = KfdAlloc{};
    size = (size + 4095u) & ~size_t(4095u);
    if (size == 0) size = 4096u;
    const bool userptr = (flags & KFD_IOC_ALLOC_MEM_FLAGS_USERPTR) != 0;
    // Align >= 2 MiB allocations to 2 MiB boundaries so GPU page tables use 2 MiB PDE/PTE huge entries (avoids 12.6% TLB loss).
    const size_t va_align = (size >= (2u << 20)) ? (2u << 20) : 4096u;
    void* va = mmap_aligned(size, userptr ? (PROT_READ | PROT_WRITE) : PROT_NONE, va_align);
    if (!va) return false;

    if (userptr) {
        populate_userptr_pages(va, size);
    }

    struct kfd_ioctl_alloc_memory_of_gpu_args a{};
    a.va_addr = reinterpret_cast<uint64_t>(va);
    a.size = size;
    a.gpu_id = gpu_id;
    a.flags = flags;
    if (userptr) a.mmap_offset = reinterpret_cast<uint64_t>(va);
    if (ioctl(kfd_fd, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &a) != 0) {
        munmap(va, size);
        return false;
    }

    uint32_t gids[1] = {gpu_id};
    struct kfd_ioctl_map_memory_to_gpu_args m{};
    m.handle = a.handle;
    m.device_ids_array_ptr = reinterpret_cast<uint64_t>(gids);
    m.n_devices = 1;
    if (ioctl(kfd_fd, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &m) != 0) {
        struct kfd_ioctl_free_memory_of_gpu_args fa{a.handle};
        (void)ioctl(kfd_fd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &fa);
        munmap(va, size);
        return false;
    }

    bool mapped = userptr;
    if (!userptr && map_cpu) {
        void* p = mmap(va, size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, drm_fd, static_cast<off_t>(a.mmap_offset));
        if (p == MAP_FAILED) {
            struct kfd_ioctl_unmap_memory_from_gpu_args um{};
            um.handle = a.handle;
            um.device_ids_array_ptr = reinterpret_cast<uint64_t>(gids);
            um.n_devices = 1;
            (void)ioctl(kfd_fd, AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &um);
            struct kfd_ioctl_free_memory_of_gpu_args fa{a.handle};
            (void)ioctl(kfd_fd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &fa);
            munmap(va, size);
            return false;
        }
        mapped = true;
    }

    out = KfdAlloc{va, size, a.handle, flags, userptr, mapped};
    return true;
}

void Runtime::kfd_free(const KfdAlloc& al) {
    if (!al.va || !al.handle) return;
    if (kfd_fd >= 0) {
        uint32_t gids[1] = {gpu_id};
        struct kfd_ioctl_unmap_memory_from_gpu_args um{};
        um.handle = al.handle;
        um.device_ids_array_ptr = reinterpret_cast<uint64_t>(gids);
        um.n_devices = 1;
        (void)ioctl(kfd_fd, AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &um);
        struct kfd_ioctl_free_memory_of_gpu_args fa{al.handle};
        (void)ioctl(kfd_fd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &fa);
    }
    munmap(al.va, al.size);
}

void Runtime::register_va_range(const KfdAlloc& al) {
    if (!al.va || al.size == 0) return;
    const uintptr_t s = reinterpret_cast<uintptr_t>(al.va);
    const VaRange r{s, s + al.size, al};
    auto it = std::lower_bound(va_ranges.begin(), va_ranges.end(), s,
                               [](const VaRange& e, uintptr_t v) { return e.start < v; });
    va_ranges.insert(it, r);
}

void Runtime::unregister_va_range(void* va) {
    const uintptr_t s = reinterpret_cast<uintptr_t>(va);
    auto it = std::lower_bound(va_ranges.begin(), va_ranges.end(), s,
                               [](const VaRange& e, uintptr_t v) { return e.start < v; });
    if (it != va_ranges.end() && it->start == s) {
        va_ranges.erase(it);
    }
}

bool Runtime::is_gpu_mapped_range(const void* ptr, size_t len) const {
    if (!ptr || va_ranges.empty()) return false;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    if (addr > UINTPTR_MAX - len) return false;
    auto it = std::upper_bound(va_ranges.begin(), va_ranges.end(), addr,
                               [](uintptr_t v, const VaRange& e) { return v < e.start; });
    if (it == va_ranges.begin()) return false;
    --it;
    return addr >= it->start && (addr + len) <= it->end;
}

AmdSignal* Runtime::alloc_signal() {
    const size_t idx = signal_next++ % kMaxSignals;
    auto* s = reinterpret_cast<AmdSignal*>(static_cast<uint8_t*>(signal_pool.va) + idx * sizeof(AmdSignal));
    std::memset(s, 0, sizeof(*s));
    s->kind = 1;  // AMD_SIGNAL_KIND_USER
    s->value = 1;
    return s;
}

bool Runtime::create_kfd_signal_event(AmdSignal* sig, uint32_t& out_event_id) {
    out_event_id = 0;
    if (!sig || kfd_fd < 0) return false;
    if (!event_page_ready) {
        const uint32_t ep_flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                                  KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE | KFD_IOC_ALLOC_MEM_FLAGS_COHERENT |
                                  KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED;
        const size_t ep_bytes = static_cast<size_t>(KFD_SIGNAL_EVENT_LIMIT) * sizeof(uint64_t);
        if (!kfd_alloc(ep_bytes, ep_flags, true, event_page)) {
            return false;
        }
        std::memset(event_page.va, 0, event_page.size);
        event_page_ready = true;
    }

    struct kfd_ioctl_create_event_args ce{};
    ce.event_page_offset = event_page_registered ? 0ULL : event_page.handle;
    ce.event_type = KFD_IOC_EVENT_SIGNAL;
    ce.auto_reset = 1;
    ce.node_id = gpu_id;
    if (ioctl(kfd_fd, AMDKFD_IOC_CREATE_EVENT, &ce) != 0) {
        return false;
    }
    event_page_registered = true;
    if (ce.event_slot_index >= KFD_SIGNAL_EVENT_LIMIT) {
        destroy_kfd_event(ce.event_id);
        return false;
    }
    sig->event_mailbox_ptr = reinterpret_cast<uint64_t>(event_page.va) +
                             static_cast<uint64_t>(ce.event_slot_index) * sizeof(uint64_t);
    sig->event_id = ce.event_trigger_data;
    out_event_id = ce.event_id;
    return true;
}

void Runtime::destroy_kfd_event(uint32_t event_id) {
    if (event_id == 0 || kfd_fd < 0) return;
    struct kfd_ioctl_destroy_event_args de{event_id, 0};
    (void)ioctl(kfd_fd, AMDKFD_IOC_DESTROY_EVENT, &de);
}

void Runtime::wait_signal(AmdSignal* sig, uint32_t event_id) {
    if (!sig) return;
    // Hybrid wait: short spin (~40-60 us on Zen 4) for tiny micro-kernels, then hardware-interrupt
    // AMDKFD_IOC_WAIT_EVENTS sleep (0% CPU, <15 us GPU-IRQ wakeup, immune to CPU-contention timer jitter).
    // Ordering guarantee: CP decrements sig->value to 0 BEFORE raising the IH interrupt, so consuming
    // any stale auto-reset event and re-checking sig->value in the loop is race-free.
    constexpr int kFastSpins = 4000;
    int spin = 0;
    while (__atomic_load_n(&sig->value, __ATOMIC_ACQUIRE) > 0) {
        if (spin < kFastSpins) {
            ++spin;
#if defined(__x86_64__)
            __builtin_ia32_pause();
#endif
        } else if (event_id != 0 && kfd_fd >= 0) {
            struct kfd_event_data ed{};
            ed.event_id = event_id;
            struct kfd_ioctl_wait_events_args wa{};
            wa.events_ptr = reinterpret_cast<uint64_t>(&ed);
            wa.num_events = 1;
            wa.wait_for_all = 1;
            wa.timeout = 50;  // 50 ms bounded safety cap; GPU IRQ wakes immediately
            const int r = ioctl(kfd_fd, AMDKFD_IOC_WAIT_EVENTS, &wa);
            if (r != 0) {
                if (errno == EINTR) continue;
                struct timespec ts{0, 50000};
                nanosleep(&ts, nullptr);
            } else if (wa.wait_result == KFD_IOC_WAIT_RESULT_FAIL) {
                struct timespec ts{0, 50000};
                nanosleep(&ts, nullptr);
            }
        } else {
            struct timespec ts{0, 50000};  // 50 us fallback when no KFD event is attached
            nanosleep(&ts, nullptr);
        }
    }
}

}  // namespace q4kfd
