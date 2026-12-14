// engine/src/kfd/kfd_queue.cpp - HSA AQL queue lifecycle, doorbell submission, gfx1103 on-demand scratch, and stream sync.
#include "kfd_internal.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <thread>

namespace q4kfd {

Stream* Runtime::create_stream() {
    auto* s = new Stream();
    live_streams.push_back(s);
    return s;
}

bool Runtime::ensure_queue(Stream* s) {
    if (!s) return false;
    if (s->q != nullptr) return true;

    const uint32_t gtt_cu = KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                            KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE | KFD_IOC_ALLOC_MEM_FLAGS_COHERENT |
                            KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED;
    const uint32_t ring_fl = KFD_IOC_ALLOC_MEM_FLAGS_USERPTR | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                             KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE | KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE |
                             KFD_IOC_ALLOC_MEM_FLAGS_COHERENT | KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED;
    const uint32_t eop_fl = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                            KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE | KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE;
    const uint32_t eop_gtt = KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                             KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE | KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE;
    const uint32_t cwsr_fl = KFD_IOC_ALLOC_MEM_FLAGS_USERPTR | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                             KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE;
    const uint32_t karg_fl = KFD_IOC_ALLOC_MEM_FLAGS_USERPTR | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                             KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE | KFD_IOC_ALLOC_MEM_FLAGS_COHERENT;

    const size_t ring_bytes = static_cast<size_t>(s->ring_packets) * 64u;
    bool ok = kfd_alloc(4096u, gtt_cu, true, s->queue_mem) &&
              kfd_alloc(ring_bytes, ring_fl, true, s->ring_mem) &&
              (kfd_alloc(4096u, eop_fl, false, s->eop_mem) || kfd_alloc(4096u, eop_gtt, false, s->eop_mem)) &&
              kfd_alloc(static_cast<size_t>(cwsr_size) + ctl_stack_size + 4096u, cwsr_fl, true, s->cwsr_mem) &&
              kfd_alloc(s->kernarg_size, karg_fl, true, s->kernarg_mem);
    if (!ok) {
        kfd_free(s->kernarg_mem); s->kernarg_mem = KfdAlloc{};
        kfd_free(s->cwsr_mem);    s->cwsr_mem = KfdAlloc{};
        kfd_free(s->eop_mem);     s->eop_mem = KfdAlloc{};
        kfd_free(s->ring_mem);    s->ring_mem = KfdAlloc{};
        kfd_free(s->queue_mem);   s->queue_mem = KfdAlloc{};
        return false;
    }

    s->q = reinterpret_cast<AmdQueue*>(s->queue_mem.va);
    s->ring = reinterpret_cast<uint8_t*>(s->ring_mem.va);
    std::memset(s->q, 0, sizeof(AmdQueue));
    for (uint32_t i = 0; i < s->ring_packets; ++i) {
        reinterpret_cast<uint16_t*>(s->ring + i * 64u)[0] = HSA_PKT_INVALID;
    }

    s->q->type = 0;       // HSA_QUEUE_TYPE_MULTI
    s->q->features = 1;   // HSA_QUEUE_FEATURE_KERNEL_DISPATCH
    s->q->base_address = reinterpret_cast<uint64_t>(s->ring);
    s->q->size = s->ring_packets;
    s->q->group_segment_aperture_base_hi = static_cast<uint32_t>(lds_base >> 32);
    s->q->private_segment_aperture_base_hi = static_cast<uint32_t>(scratch_base >> 32);
    s->q->max_cu_id = cu_count - 1u;
    s->q->max_wave_id = max_slots_scratch_cu - 1u;
    s->q->read_dispatch_id_field_base_byte_offset = offsetof(AmdQueue, read_dispatch_id);
    s->q->queue_properties = (1u << 1) | (1u << 3);  // IS_PTR64 | ENABLE_PROFILING (100 MHz timestamps)

    struct kfd_ioctl_create_queue_args cq{};
    cq.ring_base_address = reinterpret_cast<uint64_t>(s->ring);
    cq.write_pointer_address = reinterpret_cast<uint64_t>(&s->q->write_dispatch_id);
    cq.read_pointer_address = reinterpret_cast<uint64_t>(&s->q->read_dispatch_id);
    cq.ring_size = static_cast<uint32_t>(ring_bytes);
    cq.gpu_id = gpu_id;
    cq.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
    cq.queue_percentage = KFD_MAX_QUEUE_PERCENTAGE;
    cq.queue_priority = 7;
    cq.eop_buffer_address = reinterpret_cast<uint64_t>(s->eop_mem.va);
    cq.eop_buffer_size = 4096u;
    cq.ctx_save_restore_address = reinterpret_cast<uint64_t>(s->cwsr_mem.va);
    cq.ctx_save_restore_size = cwsr_size;
    cq.ctl_stack_size = ctl_stack_size;
    if (ioctl(kfd_fd, AMDKFD_IOC_CREATE_QUEUE, &cq) != 0) {
        std::fprintf(stderr, "[q4kfd] CREATE_QUEUE failed: errno=%d\n", errno);
        s->q = nullptr;
        s->ring = nullptr;
        kfd_free(s->kernarg_mem); s->kernarg_mem = KfdAlloc{};
        kfd_free(s->cwsr_mem);    s->cwsr_mem = KfdAlloc{};
        kfd_free(s->eop_mem);     s->eop_mem = KfdAlloc{};
        kfd_free(s->ring_mem);    s->ring_mem = KfdAlloc{};
        kfd_free(s->queue_mem);   s->queue_mem = KfdAlloc{};
        return false;
    }

    s->queue_id = cq.queue_id;
    s->q->id = cq.queue_id;

    const uint64_t page_off = cq.doorbell_offset & ~0x1fffULL;
    const uint64_t in_page = cq.doorbell_offset & 0x1fffULL;
    if (!doorbell_page) {
        void* db = mmap(nullptr, 0x2000u, PROT_READ | PROT_WRITE, MAP_SHARED, kfd_fd, static_cast<off_t>(page_off));
        if (db == MAP_FAILED) {
            std::fprintf(stderr, "[q4kfd] doorbell mmap failed: errno=%d\n", errno);
            struct kfd_ioctl_destroy_queue_args dq{s->queue_id, 0};
            (void)ioctl(kfd_fd, AMDKFD_IOC_DESTROY_QUEUE, &dq);
            s->queue_id = 0xffffffffu;
            s->q = nullptr;
            s->ring = nullptr;
            kfd_free(s->kernarg_mem); s->kernarg_mem = KfdAlloc{};
            kfd_free(s->cwsr_mem);    s->cwsr_mem = KfdAlloc{};
            kfd_free(s->eop_mem);     s->eop_mem = KfdAlloc{};
            kfd_free(s->ring_mem);    s->ring_mem = KfdAlloc{};
            kfd_free(s->queue_mem);   s->queue_mem = KfdAlloc{};
            return false;
        }
        doorbell_page = db;
        doorbell_mmap_off = page_off;
    }
    s->doorbell = reinterpret_cast<volatile uint64_t*>(static_cast<uint8_t*>(doorbell_page) + in_page);
    // Dedicated per-stream sync signal inside queue_mem (+512, coherent/uncached GTT) so
    // ephemeral hipEventRecord ring wraparound in signal_pool can never collide with sync_sig.
    s->sync_sig = reinterpret_cast<AmdSignal*>(static_cast<uint8_t*>(s->queue_mem.va) + 512u);
    std::memset(s->sync_sig, 0, sizeof(AmdSignal));
    s->sync_sig->kind = 1;
    s->sync_sig->value = 1;
    if (create_kfd_signal_event(s->sync_sig, s->sync_event_id)) {
        s->sync_event_mailbox = s->sync_sig->event_mailbox_ptr;
        s->sync_event_trigger = s->sync_sig->event_id;
    }
    return true;
}

void Runtime::destroy_stream(Stream* s) {
    if (!s) return;
    sync_stream(s);
    auto it = std::find(live_streams.begin(), live_streams.end(), s);
    if (it != live_streams.end()) live_streams.erase(it);
    if (s->queue_id != 0xffffffffu) {
        struct kfd_ioctl_destroy_queue_args dq{s->queue_id, 0};
        (void)ioctl(kfd_fd, AMDKFD_IOC_DESTROY_QUEUE, &dq);
        s->queue_id = 0xffffffffu;
    }
    destroy_kfd_event(s->sync_event_id);
    s->sync_event_id = 0;
    if (s->stage_mem.va) unregister_va_range(s->stage_mem.va);
    kfd_free(s->scratch_mem);
    kfd_free(s->stage_mem);
    kfd_free(s->kernarg_mem);
    kfd_free(s->cwsr_mem);
    kfd_free(s->eop_mem);
    kfd_free(s->ring_mem);
    kfd_free(s->queue_mem);
    delete s;
}

Stream* Runtime::resolve_stream(hipStream_t st) {
    if (!ensure_init()) return nullptr;
    return st ? reinterpret_cast<Stream*>(st) : default_stream;
}

bool Runtime::ensure_scratch(Stream* s, uint32_t priv_bytes_per_lane) {
    if (!ensure_queue(s)) return false;
    if (priv_bytes_per_lane <= s->scratch_priv_per_lane) return true;
    // Drain queue before swapping scratch backing allocation.
    sync_stream(s);

    // GFX1103 COMPUTE_TMPRING_SIZE encodes per-wave32 size in 256-byte units and total scratch waves in bits [11:0].
    const uint32_t wave32_bytes = (priv_bytes_per_lane * 32u + 255u) & ~255u;
    const uint32_t total_waves = cu_count * max_slots_scratch_cu;  // 12 * 32 = 384 (0x180) on gfx1103
    const size_t total_bytes = static_cast<size_t>(total_waves) * wave32_bytes;

    KfdAlloc new_sc;
    const uint32_t sc_vram = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                             KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE;
    const uint32_t sc_gtt = KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                            KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE;
    if (!kfd_alloc(total_bytes, sc_vram, false, new_sc) &&
        !kfd_alloc(total_bytes, sc_gtt, false, new_sc)) {
        std::fprintf(stderr, "[q4kfd] scratch alloc failed (%zu bytes for %u B/lane)\n", total_bytes, priv_bytes_per_lane);
        return false;
    }

    if (s->scratch_mem.va) kfd_free(s->scratch_mem);
    s->scratch_mem = new_sc;
    s->scratch_priv_per_lane = wave32_bytes / 32u;

    const uint64_t va = reinterpret_cast<uint64_t>(new_sc.va);
    s->q->scratch_backing_memory_location = va;
    s->q->scratch_backing_memory_byte_size = 0;  // Matches ROCR gfx1103
    s->q->scratch_wave64_lane_byte_size = wave32_bytes / 64u;
    s->q->compute_tmpring_size = (total_waves & 0xfffu) | ((wave32_bytes / 256u) << 12);
    s->q->scratch_resource_descriptor[0] = static_cast<uint32_t>(va & 0xffffffffu);
    s->q->scratch_resource_descriptor[1] = static_cast<uint32_t>(((va >> 32) & 0xffffu) | (1u << 30));
    s->q->scratch_resource_descriptor[2] = static_cast<uint32_t>(total_bytes);
    s->q->scratch_resource_descriptor[3] = 0x20814facu;  // Verified gfx1103 SQ_BUF_RSRC_WORD3
    std::atomic_thread_fence(std::memory_order_release);
    return true;
}

uint64_t Runtime::submit_raw_packet(Stream* s, const void* pkt64, uint16_t hdr, uint16_t setup, bool ring_db) {
    const uint64_t idx = s->q->write_dispatch_id;
    while (idx - __atomic_load_n(&s->q->read_dispatch_id, __ATOMIC_ACQUIRE) >= s->ring_packets - 1u) {
        if (s->concurrent_dirty_db && s->doorbell) {
            std::atomic_thread_fence(std::memory_order_release);
            *s->doorbell = s->concurrent_last_idx;
            s->concurrent_dirty_db = false;
        }
        std::this_thread::yield();
    }
    uint8_t* slot = s->ring + (idx & (s->ring_packets - 1u)) * 64u;
    std::memcpy(slot + 4, static_cast<const uint8_t*>(pkt64) + 4, 60u);
    s->q->write_dispatch_id = idx + 1u;
    const uint32_t full_hdr = static_cast<uint32_t>(hdr) | (static_cast<uint32_t>(setup) << 16);
    __atomic_store_n(reinterpret_cast<uint32_t*>(slot), full_hdr, __ATOMIC_RELEASE);
    if (ring_db) {
        s->concurrent_dirty_db = false;
        std::atomic_thread_fence(std::memory_order_release);
        *s->doorbell = idx;
    }
    return idx;
}

void Runtime::sync_stream(Stream* s) {
    if (!s || !s->q) return;
    if (s->concurrent_dirty_db && s->doorbell) {
        std::atomic_thread_fence(std::memory_order_release);
        *s->doorbell = s->concurrent_last_idx;
        s->concurrent_dirty_db = false;
    }
    AmdSignal* sig = s->sync_sig ? s->sync_sig : alloc_signal();
    sig->kind = 1;
    sig->event_mailbox_ptr = s->sync_event_mailbox;
    sig->event_id = s->sync_event_trigger;
    __atomic_store_n(&sig->value, 1, __ATOMIC_RELEASE);

    HsaBarrierAndPkt bp{};
    bp.completion_signal = reinterpret_cast<uint64_t>(sig);
    const uint16_t hdr = make_aql_header(HSA_PKT_BARRIER_AND, true, HSA_FENCE_SYSTEM, HSA_FENCE_SYSTEM);
    submit_raw_packet(s, &bp, hdr, 0, true);
    wait_signal(sig, s->sync_event_id);

    // Queue is idle: safe to reclaim per-stream kernarg & H2D staging rings and mark system acquire for next host-visible write.
    ++s->sync_epoch;
    s->kernarg_cursor = 0;
    s->stage_cursor = 0;
    s->need_sys_acquire = true;
    s->concurrent_first = true;
}

void Runtime::sync_all_streams() {
    for (Stream* s : live_streams) {
        if (s) sync_stream(s);
    }
}

void* Runtime::alloc_stage(Stream* s, size_t bytes) {
    if (!s || bytes == 0) return nullptr;
    constexpr size_t kMinStage = 256u << 10;  // 256 KiB initial lazy staging ring
    constexpr size_t kMaxStage = 4u << 20;    // 4 MiB cap (covers 1024-tok unpinned PLE H2D)
    const size_t sz = (bytes + 63u) & ~size_t(63u);
    if (sz > kMaxStage) return nullptr;
    if (!s->stage_mem.va || sz > s->stage_size) {
        if (s->stage_mem.va) {
            sync_stream(s);
            unregister_va_range(s->stage_mem.va);
            kfd_free(s->stage_mem);
            s->stage_mem = KfdAlloc{};
            s->stage_size = 0;
        }
        const size_t want = std::min(kMaxStage, std::max(kMinStage, (sz + 65535u) & ~size_t(65535u)));
        const uint32_t karg_fl = KFD_IOC_ALLOC_MEM_FLAGS_USERPTR | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                                 KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE | KFD_IOC_ALLOC_MEM_FLAGS_COHERENT;
        if (!kfd_alloc(want, karg_fl, true, s->stage_mem)) return nullptr;
        s->stage_size = want;
        s->stage_cursor = 0;
        register_va_range(s->stage_mem);
    }
    if (s->stage_cursor + sz > s->stage_size) {
        sync_stream(s);
    }
    void* p = static_cast<uint8_t*>(s->stage_mem.va) + s->stage_cursor;
    s->stage_cursor += sz;
    return p;
}

}  // namespace q4kfd
