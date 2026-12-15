// engine/src/kfd/kfd_hip_api.cpp - Complete 45-symbol HIP compiler ABI & runtime API backed by direct /dev/kfd + AQL.
#include "kfd_internal.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <sys/ioctl.h>

namespace q4kfd {

namespace {

struct CallCfg {
    dim3 grid;
    dim3 block;
    size_t shmem;
    hipStream_t stream;
};

struct CallStack {
    static constexpr int kCap = 32;
    CallCfg items[kCap];
    int top = 0;
};

thread_local CallStack g_call_stack;
thread_local hipError_t g_tls_err = hipSuccess;

}  // namespace

hipError_t& tls_last_error() noexcept { return g_tls_err; }

}  // namespace q4kfd

extern "C" {

// ==================== 1. Clang HIP Compiler Registration & Launch ABI (7) ====================

void** __hipRegisterFatBinary(const void* data) {
    auto& rt = q4kfd::Runtime::get();
    std::lock_guard<std::mutex> lk(rt.mu);
    auto* mod = new q4kfd::FatbinModule();
    mod->raw_wrapper = data;
    rt.modules.push_back(mod);
    return reinterpret_cast<void**>(mod);
}

void __hipUnregisterFatBinary(void** modules) {
    auto* mod = reinterpret_cast<q4kfd::FatbinModule*>(modules);
    if (!mod) return;
    auto& rt = q4kfd::Runtime::get();
    std::lock_guard<std::mutex> lk(rt.mu);
    if (!rt.destroyed) {
        auto it = std::find(rt.modules.begin(), rt.modules.end(), mod);
        if (it != rt.modules.end()) rt.modules.erase(it);
        if (mod->loaded && rt.initialized) {
            rt.unregister_va_range(mod->gpu_image.va);
            rt.kfd_free(mod->gpu_image);
            mod->loaded = false;
        }
    }
    delete mod;
}

void __hipRegisterFunction(void** modules, const void* hostFunction, char*, const char* deviceName,
                           unsigned int, uint3*, uint3*, dim3*, dim3*, int*) {
    auto& rt = q4kfd::Runtime::get();
    std::lock_guard<std::mutex> lk(rt.mu);
    rt.func_map[hostFunction] = {reinterpret_cast<q4kfd::FatbinModule*>(modules), deviceName ? deviceName : ""};
}

void __hipRegisterVar(void** modules, void* var, char*, char* deviceVar, int, size_t, int, int) {
    auto& rt = q4kfd::Runtime::get();
    std::lock_guard<std::mutex> lk(rt.mu);
    rt.var_map[var] = {reinterpret_cast<q4kfd::FatbinModule*>(modules), deviceVar ? deviceVar : ""};
}

hipError_t __hipPushCallConfiguration(dim3 gridDim, dim3 blockDim, size_t sharedMem, hipStream_t stream) {
    auto& st = q4kfd::g_call_stack;
    if (st.top >= q4kfd::CallStack::kCap) return q4kfd::set_error(hipErrorInvalidValue);
    st.items[st.top++] = {gridDim, blockDim, sharedMem, stream};
    return hipSuccess;
}

hipError_t __hipPopCallConfiguration(dim3* gridDim, dim3* blockDim, size_t* sharedMem, hipStream_t* stream) {
    auto& st = q4kfd::g_call_stack;
    if (st.top <= 0) return q4kfd::set_error(hipErrorInvalidValue);
    const auto& c = st.items[--st.top];
    *gridDim = c.grid;
    *blockDim = c.block;
    *sharedMem = c.shmem;
    *stream = c.stream;
    return hipSuccess;
}

hipError_t hipLaunchKernel(const void* func, dim3 gridDim, dim3 blockDim, void** args,
                           size_t sharedMemBytes, hipStream_t stream) {
    if (gridDim.x == 0 || gridDim.y == 0 || gridDim.z == 0 ||
        blockDim.x == 0 || blockDim.y == 0 || blockDim.z == 0) {
        return q4kfd::set_error(hipErrorInvalidValue);
    }
    auto& rt = q4kfd::Runtime::get();
    std::lock_guard<std::mutex> lk(rt.mu);
    if (!rt.ensure_init()) return q4kfd::set_error(hipErrorInvalidDevice);
    const q4kfd::KernelInfo* ki = rt.resolve_kernel(func);
    if (!ki || ki->kernel_object == 0) return q4kfd::set_error(hipErrorInvalidDeviceFunction);
    q4kfd::Stream* s = rt.resolve_stream(stream);
    if (!s) return q4kfd::set_error(hipErrorInvalidValue);

    const bool in_conc = rt.concurrent_enabled && (s->concurrent_depth > 0);
    if (s->capture_graph) {
        q4kfd::KfdAllowHostAlloc allow_guard;
        q4kfd::GraphNode nd;
        nd.kind = q4kfd::GraphNode::Kernel;
        nd.kinfo = ki;
        nd.grid = gridDim;
        nd.block = blockDim;
        nd.shmem = sharedMemBytes;
        nd.no_barrier = in_conc && !s->concurrent_first;
        if (in_conc) s->concurrent_first = false;
        nd.kernarg_bytes.resize(ki->kernarg_size);
        if (ki->kernarg_size > 0) {
            q4kfd::Runtime::pack_kernargs(*ki, gridDim, blockDim, args, sharedMemBytes, nd.kernarg_bytes.data());
        }
        rt.append_graph_node(s, std::move(nd));
        return hipSuccess;
    }

    if (!rt.ensure_queue(s)) return q4kfd::set_error(hipErrorOutOfMemory);
    if (ki->private_fixed > 0 && !rt.ensure_scratch(s, ki->private_fixed)) {
        return q4kfd::set_error(hipErrorOutOfMemory);
    }

    const size_t align = std::max<size_t>(ki->kernarg_align, 64u);
    const size_t ksz = (ki->kernarg_size + align - 1u) & ~(align - 1u);
    if (s->kernarg_cursor + ksz > s->kernarg_size) {
        rt.sync_stream(s);
    }
    uint8_t* ka = static_cast<uint8_t*>(s->kernarg_mem.va) + s->kernarg_cursor;
    s->kernarg_cursor += ksz;
    if (ki->kernarg_size > 0) {
        q4kfd::Runtime::pack_kernargs(*ki, gridDim, blockDim, args, sharedMemBytes, ka);
    }

    const auto pkt = q4kfd::Runtime::make_dispatch_pkt(*ki, gridDim, blockDim, sharedMemBytes,
                                                       reinterpret_cast<uint64_t>(ka));
    const uint16_t dims = (gridDim.z > 1 || blockDim.z > 1) ? 3u : ((gridDim.y > 1 || blockDim.y > 1) ? 2u : 1u);
    const bool no_barrier = in_conc && !s->concurrent_first;
    if (in_conc) s->concurrent_first = false;
    const uint16_t acq = no_barrier ? q4kfd::HSA_FENCE_NONE
                                    : (s->need_sys_acquire ? q4kfd::HSA_FENCE_SYSTEM : q4kfd::HSA_FENCE_AGENT);
    if (!no_barrier) s->need_sys_acquire = false;
    const uint16_t hdr = q4kfd::make_aql_header(q4kfd::HSA_PKT_KERNEL_DISPATCH, !no_barrier, acq, q4kfd::HSA_FENCE_AGENT);
    if (in_conc) {
        s->concurrent_last_idx = rt.submit_raw_packet(s, &pkt, hdr, dims, false);
        s->concurrent_dirty_db = true;
    } else {
        rt.submit_raw_packet(s, &pkt, hdr, dims, true);
    }
    return hipSuccess;
}

// ==================== 2. Device & Error Queries (7) ====================

hipError_t hipSetDevice(int dev) {
    if (dev != 0) return q4kfd::set_error(hipErrorInvalidDevice);
    auto& rt = q4kfd::Runtime::get();
    std::lock_guard<std::mutex> lk(rt.mu);
    return rt.ensure_init() ? hipSuccess : q4kfd::set_error(hipErrorInvalidDevice);
}

hipError_t hipGetDevice(int* dev) {
    if (!dev) return q4kfd::set_error(hipErrorInvalidValue);
    *dev = 0;
    return hipSuccess;
}

hipError_t hipGetLastError() {
    const hipError_t e = q4kfd::tls_last_error();
    q4kfd::tls_last_error() = hipSuccess;
    return e;
}

const char* hipGetErrorString(hipError_t e) {
    switch (e) {
        case hipSuccess: return "no error";
        case hipErrorInvalidValue: return "invalid argument";
        case hipErrorOutOfMemory: return "out of memory";
        case hipErrorInvalidSymbol: return "invalid device symbol";
        case hipErrorInvalidDeviceFunction: return "invalid device function";
        case hipErrorInvalidDevice: return "invalid device ordinal";
        case hipErrorNotReady: return "device not ready";
        case hipErrorNotSupported: return "operation not supported";
        case hipErrorStreamCaptureUnsupported: return "stream capture unsupported";
        case hipErrorStreamCaptureUnmatched: return "stream capture unmatched";
        default: return "kfd runtime error";
    }
}

hipError_t hipDeviceGetAttribute(int* pi, hipDeviceAttribute_t attr, int dev) {
    if (!pi || dev != 0) return q4kfd::set_error(hipErrorInvalidValue);
    auto& rt = q4kfd::Runtime::get();
    std::lock_guard<std::mutex> lk(rt.mu);
    if (!rt.ensure_init()) return q4kfd::set_error(hipErrorInvalidDevice);
    switch (attr) {
        case hipDeviceAttributeIntegrated: *pi = 1; break;
        case hipDeviceAttributeMultiprocessorCount: *pi = static_cast<int>(rt.wgp_count); break;
        case hipDeviceAttributeMaxSharedMemoryPerBlock: *pi = static_cast<int>(rt.lds_size_kb * 1024u); break;
        case hipDeviceAttributeComputeCapabilityMajor: *pi = 11; break;
        case hipDeviceAttributeComputeCapabilityMinor: *pi = 0; break;
        case hipDeviceAttributeClockRate: *pi = static_cast<int>(rt.max_engine_clk_mhz * 1000u); break;
        case hipDeviceAttributeMemoryClockRate: *pi = static_cast<int>(rt.mem_clk_mhz * 1000u); break;
        case hipDeviceAttributeMemoryBusWidth: *pi = static_cast<int>(rt.mem_bus_width); break;
        default: *pi = 0; break;
    }
    return hipSuccess;
}

hipError_t hipGetDevicePropertiesR0600(hipDeviceProp_tR0600* prop, int dev) {
    if (!prop || dev != 0) return q4kfd::set_error(hipErrorInvalidValue);
    auto& rt = q4kfd::Runtime::get();
    std::lock_guard<std::mutex> lk(rt.mu);
    if (!rt.ensure_init()) return q4kfd::set_error(hipErrorInvalidDevice);
    std::memset(prop, 0, sizeof(*prop));
    std::snprintf(prop->name, sizeof(prop->name), "AMD Radeon 780M Graphics");
    std::snprintf(prop->gcnArchName, sizeof(prop->gcnArchName), "%s", rt.gcn_arch_name);
    prop->multiProcessorCount = static_cast<int>(rt.wgp_count);  // 6 WGPs (matches ROCm 7.2.4)
    prop->warpSize = 32;
    prop->integrated = 1;
    prop->major = 11;
    prop->minor = 0;
    prop->sharedMemPerBlock = static_cast<size_t>(rt.lds_size_kb) * 1024u;
    prop->totalGlobalMem = static_cast<size_t>(rt.total_global_mem);
    prop->clockRate = static_cast<int>(rt.max_engine_clk_mhz * 1000u);
    prop->memoryClockRate = static_cast<int>(rt.mem_clk_mhz * 1000u);
    prop->memoryBusWidth = static_cast<int>(rt.mem_bus_width);
    prop->maxThreadsPerBlock = 1024;
    prop->maxThreadsDim[0] = 1024;
    prop->maxThreadsDim[1] = 1024;
    prop->maxThreadsDim[2] = 1024;
    prop->maxGridSize[0] = 2147483647;
    prop->maxGridSize[1] = 65535;
    prop->maxGridSize[2] = 65535;
    return hipSuccess;
}

hipError_t hipDeviceSynchronize() {
    auto& rt = q4kfd::Runtime::get();
    std::lock_guard<std::mutex> lk(rt.mu);
    if (!rt.initialized) return hipSuccess;
    rt.sync_all_streams();
    return hipSuccess;
}

// ==================== 3. Memory Allocation (6) ====================

hipError_t hipMalloc(void** ptr, size_t size) {
    if (!ptr) return q4kfd::set_error(hipErrorInvalidValue);
    *ptr = nullptr;
    if (size == 0) return hipSuccess;
    auto& rt = q4kfd::Runtime::get();
    std::lock_guard<std::mutex> lk(rt.mu);
    if (!rt.ensure_init()) return q4kfd::set_error(hipErrorOutOfMemory);

    // Prefer PUBLIC VRAM (4 GiB full-BAR carveout, 76.4 GB/s) and overflow cleanly into 24 GiB non-coherent GTT (76.4 GB/s, zero RLIMIT_MEMLOCK).
    q4kfd::KfdAlloc al;
    const uint32_t vram_fl = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                             KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC | KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE;
    const uint32_t gtt_fl = KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                            KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE;
    if (!rt.kfd_alloc(size, vram_fl, true, al) &&
        !rt.kfd_alloc(size, gtt_fl, true, al)) {
        return q4kfd::set_error(hipErrorOutOfMemory);
    }
    {
        q4kfd::KfdAllowHostAlloc allow_guard;
        rt.user_allocs[al.va] = al;
        rt.register_va_range(al);
    }
    *ptr = al.va;
    return hipSuccess;
}

hipError_t hipFree(void* ptr) {
    if (!ptr) return hipSuccess;
    auto& rt = q4kfd::Runtime::get();
    std::lock_guard<std::mutex> lk(rt.mu);
    auto it = rt.user_allocs.find(ptr);
    if (it != rt.user_allocs.end()) {
        // Ensure no pending GPU packets still reference this buffer before unmapping.
        rt.sync_all_streams();
        rt.unregister_va_range(it->second.va);
        rt.kfd_free(it->second);
        rt.user_allocs.erase(it);
    }
    return hipSuccess;
}

hipError_t hipHostMalloc(void** ptr, size_t size, unsigned int flags) {
    if (!ptr) return q4kfd::set_error(hipErrorInvalidValue);
    *ptr = nullptr;
    if (size == 0) return hipSuccess;
    auto& rt = q4kfd::Runtime::get();
    std::lock_guard<std::mutex> lk(rt.mu);
    if (!rt.ensure_init()) return q4kfd::set_error(hipErrorOutOfMemory);

    // USERPTR (2 MiB aligned + MADV_HUGEPAGE + MADV_POPULATE_WRITE) supports O_DIRECT pread AND full 76 GB/s GPU read!
    uint32_t kfl = KFD_IOC_ALLOC_MEM_FLAGS_USERPTR | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                   KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE;
    if ((flags & hipHostMallocNonCoherent) == 0u) {
        kfl |= KFD_IOC_ALLOC_MEM_FLAGS_COHERENT;
    }
    q4kfd::KfdAlloc al;
    if (!rt.kfd_alloc(size, kfl, true, al)) {
        // Fallback to TTM GTT if RLIMIT_MEMLOCK / userptr pinning is exhausted.
        uint32_t gfl = KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                       KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE;
        if ((flags & hipHostMallocNonCoherent) == 0u) gfl |= KFD_IOC_ALLOC_MEM_FLAGS_COHERENT;
        if (!rt.kfd_alloc(size, gfl, true, al)) {
            return q4kfd::set_error(hipErrorOutOfMemory);
        }
    }
    {
        q4kfd::KfdAllowHostAlloc allow_guard;
        rt.user_allocs[al.va] = al;
        rt.register_va_range(al);
    }
    *ptr = al.va;
    return hipSuccess;
}

hipError_t hipFreeHost(void* ptr) { return hipFree(ptr); }

hipError_t hipHostGetDevicePointer(void** devPtr, void* hstPtr, unsigned int) {
    if (!devPtr) return q4kfd::set_error(hipErrorInvalidValue);
    *devPtr = hstPtr;
    return hipSuccess;
}

hipError_t hipMemGetInfo(size_t* free_bytes, size_t* total_bytes) {
    auto& rt = q4kfd::Runtime::get();
    std::lock_guard<std::mutex> lk(rt.mu);
    if (!rt.ensure_init()) return q4kfd::set_error(hipErrorInvalidDevice);
    struct kfd_ioctl_get_available_memory_args av{};
    av.gpu_id = rt.gpu_id;
    uint64_t avail = rt.total_global_mem;
    if (ioctl(rt.kfd_fd, AMDKFD_IOC_AVAILABLE_MEMORY, &av) == 0) {
        avail = av.available;
    }
    if (free_bytes) *free_bytes = static_cast<size_t>(avail);
    if (total_bytes) *total_bytes = static_cast<size_t>(rt.total_global_mem);
    return hipSuccess;
}

// ==================== 4. Transfers & Fills (4) ====================

hipError_t hipMemcpyAsync(void* dst, const void* src, size_t size, hipMemcpyKind kind, hipStream_t stream) {
    if (size == 0 || dst == src) return hipSuccess;
    if (!dst || !src) return q4kfd::set_error(hipErrorInvalidValue);

    bool use_gpu_blit = false;
    void* staged_src = nullptr;
    {
        auto& rt = q4kfd::Runtime::get();
        std::lock_guard<std::mutex> lk(rt.mu);
        q4kfd::Stream* s = rt.resolve_stream(stream);
        if (!s) return q4kfd::set_error(hipErrorInvalidValue);

        const bool dst_gpu = (kind == hipMemcpyHostToDevice || kind == hipMemcpyDeviceToDevice)
                                 ? true
                                 : rt.is_gpu_mapped_range(dst, size);
        const bool src_gpu = (kind == hipMemcpyDeviceToHost || kind == hipMemcpyDeviceToDevice)
                                 ? true
                                 : rt.is_gpu_mapped_range(src, size);

        if (dst_gpu && src_gpu) {
            // Both endpoints GPU-mapped (D2D or pinned/mapped H2D/D2H): async GPU blit kernel (also captures cleanly into hipGraph!).
            use_gpu_blit = true;
        } else if (s->capture_graph) {
            // Unpinned host copy inside stream capture: record hybrid HostCopy node.
            q4kfd::KfdAllowHostAlloc allow_guard;
            q4kfd::GraphNode nd;
            nd.kind = q4kfd::GraphNode::HostCopy;
            nd.dst = dst;
            nd.src = src;
            nd.bytes = size;
            rt.append_graph_node(s, std::move(nd));
            return hipSuccess;
        } else if (dst_gpu && !src_gpu && size <= (256u << 10)) {
            // Small unpinned H2D (token IDs, PLE rows, decode positions): copy into coherent staging ring & async GPU blit!
            staged_src = rt.alloc_stage(s, size);
            if (staged_src) {
                std::memcpy(staged_src, src, size);
                s->need_sys_acquire = true;
                use_gpu_blit = true;
            } else {
                rt.sync_stream(s);
                std::memcpy(dst, src, size);
                s->need_sys_acquire = true;
                return hipSuccess;
            }
        } else {
            // Large unpinned H2D or unpinned D2H: sync stream (with SYSTEM release) + direct CPU memcpy on UMA.
            rt.sync_stream(s);
            std::memcpy(dst, src, size);
            if (dst_gpu) s->need_sys_acquire = true;
            return hipSuccess;
        }
    }

    if (use_gpu_blit) {
        q4kfd::launch_blit_memcpy(dst, staged_src ? staged_src : src, size, stream);
    }
    return hipSuccess;
}

hipError_t hipMemcpy(void* dst, const void* src, size_t size, hipMemcpyKind kind) {
    if (size == 0 || dst == src) return hipSuccess;
    if (!dst || !src) return q4kfd::set_error(hipErrorInvalidValue);

    bool use_gpu_blit = false;
    {
        auto& rt = q4kfd::Runtime::get();
        std::lock_guard<std::mutex> lk(rt.mu);
        if (!rt.ensure_init()) return q4kfd::set_error(hipErrorInvalidDevice);
        rt.sync_all_streams();
        const bool both_gpu = (kind == hipMemcpyDeviceToDevice) ||
                              (rt.is_gpu_mapped_range(dst, size) && rt.is_gpu_mapped_range(src, size));
        if (both_gpu && size >= 65536u) {
            use_gpu_blit = true;
        } else {
            std::memcpy(dst, src, size);
            for (q4kfd::Stream* s : rt.live_streams) {
                if (s) s->need_sys_acquire = true;
            }
            return hipSuccess;
        }
    }

    if (use_gpu_blit) {
        q4kfd::launch_blit_memcpy(dst, src, size, nullptr);
        return hipStreamSynchronize(nullptr);
    }
    return hipSuccess;
}

hipError_t hipMemsetAsync(void* dst, int value, size_t size, hipStream_t stream) {
    if (size == 0) return hipSuccess;
    if (!dst) return q4kfd::set_error(hipErrorInvalidValue);
    q4kfd::launch_blit_memset(dst, value, size, stream);
    return hipSuccess;
}

hipError_t hipMemset(void* dst, int value, size_t size) {
    if (size == 0) return hipSuccess;
    if (!dst) return q4kfd::set_error(hipErrorInvalidValue);
    if (size < 65536u) {
        auto& rt = q4kfd::Runtime::get();
        std::lock_guard<std::mutex> lk(rt.mu);
        if (!rt.ensure_init()) return q4kfd::set_error(hipErrorInvalidDevice);
        rt.sync_all_streams();
        std::memset(dst, value, size);
        for (q4kfd::Stream* s : rt.live_streams) {
            if (s) s->need_sys_acquire = true;
        }
        return hipSuccess;
    }
    q4kfd::launch_blit_memset(dst, value, size, nullptr);
    return hipStreamSynchronize(nullptr);
}

// ==================== 5. Device Symbols & Kernel Attributes (3) ====================

hipError_t hipGetSymbolAddress(void** devPtr, const void* symbol) {
    if (!devPtr || !symbol) return q4kfd::set_error(hipErrorInvalidValue);
    auto& rt = q4kfd::Runtime::get();
    std::lock_guard<std::mutex> lk(rt.mu);
    auto it = rt.var_map.find(symbol);
    if (it == rt.var_map.end()) return q4kfd::set_error(hipErrorInvalidSymbol);
    if (!rt.load_module(it->second.first)) return q4kfd::set_error(hipErrorInvalidSymbol);
    auto git = it->second.first->globals.find(it->second.second);
    if (git == it->second.first->globals.end()) return q4kfd::set_error(hipErrorInvalidSymbol);
    *devPtr = git->second.first;
    return hipSuccess;
}

hipError_t hipMemcpyToSymbol(const void* symbol, const void* src, size_t sizeBytes, size_t offset, hipMemcpyKind) {
    void* addr = nullptr;
    const hipError_t e = hipGetSymbolAddress(&addr, symbol);
    if (e != hipSuccess) return e;
    if (sizeBytes > 0) {
        auto& rt = q4kfd::Runtime::get();
        std::lock_guard<std::mutex> lk(rt.mu);
        rt.sync_all_streams();
        std::memcpy(static_cast<uint8_t*>(addr) + offset, src, sizeBytes);
        for (q4kfd::Stream* s : rt.live_streams) {
            if (s) s->need_sys_acquire = true;
        }
    }
    return hipSuccess;
}

hipError_t hipFuncSetAttribute(const void*, hipFuncAttribute attr, int value) {
    if (attr == hipFuncAttributeMaxDynamicSharedMemorySize && value > 65536) {
        return q4kfd::set_error(hipErrorInvalidValue);
    }
    return hipSuccess;
}

// ==================== 6. Streams (6) ====================

hipError_t hipStreamCreateWithFlags(hipStream_t* st, unsigned int) {
    if (!st) return q4kfd::set_error(hipErrorInvalidValue);
    auto& rt = q4kfd::Runtime::get();
    std::lock_guard<std::mutex> lk(rt.mu);
    if (!rt.ensure_init()) return q4kfd::set_error(hipErrorInvalidDevice);
    q4kfd::Stream* s = rt.create_stream();
    if (!s) return q4kfd::set_error(hipErrorOutOfMemory);
    *st = reinterpret_cast<hipStream_t>(s);
    return hipSuccess;
}

hipError_t hipStreamCreate(hipStream_t* st) { return hipStreamCreateWithFlags(st, 0); }

hipError_t hipStreamDestroy(hipStream_t st) {
    if (!st) return hipSuccess;
    auto& rt = q4kfd::Runtime::get();
    std::lock_guard<std::mutex> lk(rt.mu);
    rt.destroy_stream(reinterpret_cast<q4kfd::Stream*>(st));
    return hipSuccess;
}

hipError_t hipStreamSynchronize(hipStream_t st) {
    auto& rt = q4kfd::Runtime::get();
    std::lock_guard<std::mutex> lk(rt.mu);
    q4kfd::Stream* s = rt.resolve_stream(st);
    if (!s) return q4kfd::set_error(hipErrorInvalidValue);
    rt.sync_stream(s);
    return hipSuccess;
}

hipError_t hipStreamQuery(hipStream_t st) {
    auto& rt = q4kfd::Runtime::get();
    std::lock_guard<std::mutex> lk(rt.mu);
    q4kfd::Stream* s = rt.resolve_stream(st);
    if (!s || !s->q) return q4kfd::set_error(hipErrorInvalidValue);
    const uint64_t rptr = __atomic_load_n(&s->q->read_dispatch_id, __ATOMIC_ACQUIRE);
    const uint64_t wptr = s->q->write_dispatch_id;
    return (rptr >= wptr) ? hipSuccess : hipErrorNotReady;
}

hipError_t hipStreamWaitEvent(hipStream_t stream, hipEvent_t ev_h, unsigned int) {
    auto& rt = q4kfd::Runtime::get();
    std::lock_guard<std::mutex> lk(rt.mu);
    auto* ev = reinterpret_cast<q4kfd::Event*>(ev_h);
    q4kfd::Stream* s = rt.resolve_stream(stream);
    if (!s || !ev) return q4kfd::set_error(hipErrorInvalidValue);

    // Fork-join graph capture propagation (e.g., I.s -> ev_fork -> I.s2 -> ev_join -> I.s in q4_engine.cu).
    if (ev->capture_graph != nullptr) {
        q4kfd::KfdAllowHostAlloc allow_guard;
        q4kfd::Graph* g = ev->capture_graph;
        if (s->capture_graph == nullptr) {
            s->capture_graph = g;
            g->captured_streams.push_back(s);
            if (g->last_node_on_stream.find(s) == g->last_node_on_stream.end()) {
                g->last_node_on_stream[s] = -1;
            }
        }
        if (ev->capture_node_id >= 0) {
            g->pending_deps_on_stream[s].push_back(ev->capture_node_id);
        }
        return hipSuccess;
    }

    if (s->capture_graph != nullptr) {
        // Waiting on an already-recorded eager event while capturing is a no-op dependency.
        return hipSuccess;
    }

    if (!ev->recorded || !ev->sig) return hipSuccess;
    if (!rt.ensure_queue(s)) return q4kfd::set_error(hipErrorOutOfMemory);
    q4kfd::HsaBarrierAndPkt bp{};
    bp.dep_signal[0] = reinterpret_cast<uint64_t>(ev->sig);
    const uint16_t hdr = q4kfd::make_aql_header(q4kfd::HSA_PKT_BARRIER_AND, true,
                                                q4kfd::HSA_FENCE_SYSTEM, q4kfd::HSA_FENCE_AGENT);
    rt.submit_raw_packet(s, &bp, hdr, 0, true);
    return hipSuccess;
}

// ==================== 7. Events (6) ====================

hipError_t hipEventCreateWithFlags(hipEvent_t* ev, unsigned int) {
    if (!ev) return q4kfd::set_error(hipErrorInvalidValue);
    *ev = reinterpret_cast<hipEvent_t>(new q4kfd::Event());
    return hipSuccess;
}

hipError_t hipEventCreate(hipEvent_t* ev) { return hipEventCreateWithFlags(ev, 0); }

hipError_t hipEventDestroy(hipEvent_t ev) {
    delete reinterpret_cast<q4kfd::Event*>(ev);
    return hipSuccess;
}

hipError_t hipEventRecord(hipEvent_t ev_h, hipStream_t stream) {
    auto& rt = q4kfd::Runtime::get();
    std::lock_guard<std::mutex> lk(rt.mu);
    auto* ev = reinterpret_cast<q4kfd::Event*>(ev_h);
    q4kfd::Stream* s = rt.resolve_stream(stream);
    if (!ev || !s) return q4kfd::set_error(hipErrorInvalidValue);

    if (s->capture_graph != nullptr) {
        q4kfd::KfdAllowHostAlloc allow_guard;
        q4kfd::Graph* g = s->capture_graph;
        ev->capture_graph = g;
        ev->capture_stream = s;
        auto it = g->last_node_on_stream.find(s);
        ev->capture_node_id = (it != g->last_node_on_stream.end()) ? it->second : -1;
        g->captured_events.push_back(ev);
        return hipSuccess;
    }

    ev->capture_graph = nullptr;
    ev->capture_node_id = -1;
    ev->capture_stream = nullptr;
    if (!rt.ensure_queue(s)) return q4kfd::set_error(hipErrorOutOfMemory);
    ev->sig = rt.alloc_signal();
    ev->recorded = true;
    q4kfd::HsaBarrierAndPkt bp{};
    bp.completion_signal = reinterpret_cast<uint64_t>(ev->sig);
    const uint16_t hdr = q4kfd::make_aql_header(q4kfd::HSA_PKT_BARRIER_AND, true,
                                                q4kfd::HSA_FENCE_SYSTEM, q4kfd::HSA_FENCE_SYSTEM);
    rt.submit_raw_packet(s, &bp, hdr, 0, true);
    return hipSuccess;
}

hipError_t hipEventSynchronize(hipEvent_t ev_h) {
    auto* ev = reinterpret_cast<q4kfd::Event*>(ev_h);
    if (!ev || !ev->recorded || !ev->sig) return hipSuccess;
    q4kfd::Runtime::get().wait_signal(ev->sig);
    return hipSuccess;
}

hipError_t hipEventElapsedTime(float* ms, hipEvent_t start_h, hipEvent_t stop_h) {
    auto* a = reinterpret_cast<q4kfd::Event*>(start_h);
    auto* b = reinterpret_cast<q4kfd::Event*>(stop_h);
    if (!ms || !a || !b || !a->sig || !b->sig) return q4kfd::set_error(hipErrorInvalidValue);
    const uint64_t t0 = a->sig->end_ts;
    const uint64_t t1 = b->sig->end_ts;
    const uint64_t dt = (t1 > t0) ? (t1 - t0) : 0ULL;
    *ms = static_cast<float>(static_cast<double>(dt) * 1000.0 /
                             static_cast<double>(q4kfd::Runtime::get().gpu_clock_freq_hz));
    return hipSuccess;
}

// ==================== 8. Graphs (6) ====================

hipError_t hipStreamBeginCapture(hipStream_t stream, hipStreamCaptureMode) {
    auto& rt = q4kfd::Runtime::get();
    std::lock_guard<std::mutex> lk(rt.mu);
    q4kfd::Stream* s = rt.resolve_stream(stream);
    if (!s) return q4kfd::set_error(hipErrorInvalidValue);
    return q4kfd::set_error(rt.begin_capture(s));
}

hipError_t hipStreamEndCapture(hipStream_t stream, hipGraph_t* pGraph) {
    if (!pGraph) return q4kfd::set_error(hipErrorInvalidValue);
    auto& rt = q4kfd::Runtime::get();
    std::lock_guard<std::mutex> lk(rt.mu);
    q4kfd::Stream* s = rt.resolve_stream(stream);
    if (!s) return q4kfd::set_error(hipErrorInvalidValue);
    q4kfd::Graph* g = nullptr;
    const hipError_t e = rt.end_capture(s, &g);
    if (e != hipSuccess) return q4kfd::set_error(e);
    *pGraph = reinterpret_cast<hipGraph_t>(g);
    return hipSuccess;
}

hipError_t hipGraphInstantiateWithFlags(hipGraphExec_t* pGraphExec, hipGraph_t graph, unsigned long long) {
    if (!pGraphExec || !graph) return q4kfd::set_error(hipErrorInvalidValue);
    auto& rt = q4kfd::Runtime::get();
    std::lock_guard<std::mutex> lk(rt.mu);
    q4kfd::GraphExec* ge = nullptr;
    const hipError_t e = rt.instantiate_graph(reinterpret_cast<q4kfd::Graph*>(graph), &ge);
    if (e != hipSuccess) return q4kfd::set_error(e);
    *pGraphExec = reinterpret_cast<hipGraphExec_t>(ge);
    return hipSuccess;
}

hipError_t hipGraphInstantiate(hipGraphExec_t* pGraphExec, hipGraph_t graph, hipGraphNode_t*, char*, size_t) {
    return hipGraphInstantiateWithFlags(pGraphExec, graph, 0ULL);
}

hipError_t hipGraphLaunch(hipGraphExec_t graphExec, hipStream_t stream) {
    if (!graphExec) return q4kfd::set_error(hipErrorInvalidValue);
    auto& rt = q4kfd::Runtime::get();
    std::lock_guard<std::mutex> lk(rt.mu);
    q4kfd::Stream* s = rt.resolve_stream(stream);
    if (!s) return q4kfd::set_error(hipErrorInvalidValue);
    return q4kfd::set_error(rt.launch_graph(reinterpret_cast<q4kfd::GraphExec*>(graphExec), s));
}

hipError_t hipGraphDestroy(hipGraph_t g) {
    delete reinterpret_cast<q4kfd::Graph*>(g);
    return hipSuccess;
}

hipError_t hipGraphExecDestroy(hipGraphExec_t ge) {
    if (!ge) return hipSuccess;
    auto& rt = q4kfd::Runtime::get();
    std::lock_guard<std::mutex> lk(rt.mu);
    rt.destroy_graph_exec(reinterpret_cast<q4kfd::GraphExec*>(ge));
    return hipSuccess;
}

}  // extern "C"
