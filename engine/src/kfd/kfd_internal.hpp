// engine/src/kfd/kfd_internal.hpp - Direct /dev/kfd + HSA AQL + .hsaco runtime internals (gfx1103 RDNA3).
#pragma once

#include <hip/hip_runtime_api.h>
#include <linux/kfd_ioctl.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace q4kfd {

// --- HSA 1.2 / AMD GFX1103 AQL Hardware Structures ---

enum : uint16_t {
    HSA_PKT_VENDOR_SPECIFIC = 0,
    HSA_PKT_INVALID = 1,
    HSA_PKT_KERNEL_DISPATCH = 2,
    HSA_PKT_BARRIER_AND = 3,
    HSA_PKT_AGENT_DISPATCH = 4,
    HSA_PKT_BARRIER_OR = 5,
};

enum : uint16_t {
    HSA_FENCE_NONE = 0,
    HSA_FENCE_AGENT = 1,
    HSA_FENCE_SYSTEM = 2,
};

inline uint16_t make_aql_header(uint16_t type, bool barrier, uint16_t acq, uint16_t rel) noexcept {
    return static_cast<uint16_t>((type & 0xffu) | ((barrier ? 1u : 0u) << 8) | ((acq & 3u) << 9) | ((rel & 3u) << 11));
}

struct alignas(64) HsaKernelDispatchPkt {
    uint16_t header;
    uint16_t setup;
    uint16_t workgroup_size_x;
    uint16_t workgroup_size_y;
    uint16_t workgroup_size_z;
    uint16_t reserved0;
    uint32_t grid_size_x;
    uint32_t grid_size_y;
    uint32_t grid_size_z;
    uint32_t private_segment_size;
    uint32_t group_segment_size;
    uint64_t kernel_object;
    uint64_t kernarg_address;
    uint64_t reserved2;
    uint64_t completion_signal;
};
static_assert(sizeof(HsaKernelDispatchPkt) == 64, "AQL kernel dispatch packet must be 64 bytes");

struct alignas(64) HsaBarrierAndPkt {
    uint16_t header;
    uint16_t reserved0;
    uint32_t reserved1;
    uint64_t dep_signal[5];
    uint64_t reserved2;
    uint64_t completion_signal;
};
static_assert(sizeof(HsaBarrierAndPkt) == 64, "AQL barrier packet must be 64 bytes");

struct alignas(64) AmdSignal {
    int64_t kind;  // 1 = USER, -1 = DOORBELL
    union {
        volatile int64_t value;
        volatile uint64_t* hardware_doorbell_ptr;
    };
    uint64_t event_mailbox_ptr;
    uint32_t event_id;
    uint32_t reserved1;
    uint64_t start_ts;
    uint64_t end_ts;
    uint64_t queue_ptr;
    uint32_t reserved3[2];
};
static_assert(sizeof(AmdSignal) == 64, "AmdSignal must be 64 bytes");

struct alignas(64) AmdQueue {
    // Standard hsa_queue_t (40 bytes)
    uint32_t type;       // 0 = MULTI, 1 = SINGLE
    uint32_t features;   // 1 = KERNEL_DISPATCH
    uint64_t base_address;
    uint64_t doorbell_signal;
    uint32_t size;       // power-of-2 packet count
    uint32_t reserved0;
    uint64_t id;
    // AMD AQL queue extension (offset 0x28)
    uint32_t caps;
    uint32_t reserved1[3];
    volatile uint64_t write_dispatch_id;              // offset 0x38
    uint32_t group_segment_aperture_base_hi;          // offset 0x40
    uint32_t private_segment_aperture_base_hi;        // offset 0x44
    uint32_t max_cu_id;                               // offset 0x48
    uint32_t max_wave_id;                             // offset 0x4c
    volatile uint64_t max_legacy_doorbell_id;         // offset 0x50
    volatile uint32_t legacy_doorbell_lock;           // offset 0x58
    uint32_t reserved2[9];                            // offset 0x5c..0x7f
    volatile uint64_t read_dispatch_id;               // offset 0x80
    uint32_t read_dispatch_id_field_base_byte_offset; // offset 0x88
    uint32_t compute_tmpring_size;                    // offset 0x8c
    uint32_t scratch_resource_descriptor[4];          // offset 0x90..0x9f
    uint64_t scratch_backing_memory_location;         // offset 0xa0
    uint64_t scratch_backing_memory_byte_size;        // offset 0xa8
    uint32_t scratch_wave64_lane_byte_size;           // offset 0xb0
    uint32_t queue_properties;                        // offset 0xb4
    uint64_t scratch_max_use_index;                   // offset 0xb8
    uint64_t queue_inactive_signal;                   // offset 0xc0
    uint32_t reserved5[14];
};
static_assert(offsetof(AmdQueue, write_dispatch_id) == 0x38, "AmdQueue::write_dispatch_id offset must be 0x38");
static_assert(offsetof(AmdQueue, read_dispatch_id) == 0x80, "AmdQueue::read_dispatch_id offset must be 0x80");
static_assert(offsetof(AmdQueue, scratch_backing_memory_location) == 0xa0, "AmdQueue::scratch_loc offset must be 0xa0");

// --- Memory Allocation & Range Tracking ---

struct KfdAlloc {
    void* va = nullptr;
    size_t size = 0;
    uint64_t handle = 0;
    uint32_t flags = 0;
    bool is_userptr = false;
    bool cpu_mapped = false;
};

struct VaRange {
    uintptr_t start = 0;
    uintptr_t end = 0;
    KfdAlloc alloc;
};

// --- ELF / Fatbin / Kernel Metadata ---

struct ArgDesc {
    uint32_t offset = 0;
    uint32_t size = 0;
    enum Kind : uint8_t {
        Explicit = 0,
        HiddenBlockCountX,
        HiddenBlockCountY,
        HiddenBlockCountZ,
        HiddenGroupSizeX,
        HiddenGroupSizeY,
        HiddenGroupSizeZ,
        HiddenRemainderX,
        HiddenRemainderY,
        HiddenRemainderZ,
        HiddenGlobalOffsetX,
        HiddenGlobalOffsetY,
        HiddenGlobalOffsetZ,
        HiddenGridDims,
        HiddenDynamicLdsSize,
        HiddenZero64,
    } kind = Explicit;
};

struct KernelInfo {
    std::string name;
    uint64_t kernel_object = 0;
    uint32_t kernarg_size = 0;
    uint32_t kernarg_align = 16;
    uint32_t group_fixed = 0;
    uint32_t private_fixed = 0;
    std::vector<ArgDesc> explicit_args;
    std::vector<ArgDesc> hidden_args;
};

struct FatbinModule {
    const void* raw_wrapper = nullptr;
    bool loaded = false;
    KfdAlloc gpu_image;
    std::unordered_map<std::string, KernelInfo> kernels;
    std::unordered_map<std::string, std::pair<void*, size_t>> globals;
};

// --- Streams, Events, and Graph / AQL Replay Plans ---

struct Stream;
struct Graph;

struct Event {
    AmdSignal* sig = nullptr;
    bool recorded = false;
    // Capture-time DAG metadata (non-null only while recorded during stream capture)
    Graph* capture_graph = nullptr;
    int32_t capture_node_id = -1;
    Stream* capture_stream = nullptr;
};

struct GraphNode {
    enum Kind : uint8_t { Kernel = 0, HostCopy = 1, HostSet = 2 } kind = Kernel;
    Stream* origin_stream = nullptr;
    std::vector<int32_t> deps;
    // Kernel node payload
    const KernelInfo* kinfo = nullptr;
    dim3 grid{};
    dim3 block{};
    size_t shmem = 0;
    bool no_barrier = false;
    std::vector<uint8_t> kernarg_bytes;
    // Fallback unpinned host copy/set payload (only if unpinned memory was captured)
    void* dst = nullptr;
    const void* src = nullptr;
    size_t bytes = 0;
    int memset_val = 0;
};

struct Graph {
    Stream* root_stream = nullptr;
    std::vector<Stream*> captured_streams;
    std::vector<Event*> captured_events;
    std::unordered_map<Stream*, int32_t> last_node_on_stream;
    std::unordered_map<Stream*, std::vector<int32_t>> pending_deps_on_stream;
    std::vector<GraphNode> nodes;
};

// Clean pre-baked AQL packet-ring replay plan (extensible for future parameterized B=2 kernarg patching).
struct AqlReplaySegment {
    enum Kind : uint8_t { AqlBatch = 0, HostCopy = 1, HostSet = 2 } kind = AqlBatch;
    // For AqlBatch: slice [pkt_offset, pkt_offset + pkt_count) in GraphExec::pkts
    size_t pkt_offset = 0;
    size_t pkt_count = 0;
    // For HostCopy / HostSet
    void* dst = nullptr;
    const void* src = nullptr;
    size_t bytes = 0;
    int memset_val = 0;
};

struct PatchSite {
    uint32_t slab_offset = 0;
    uint64_t delta = 0;
};

struct PatchBinding {
    uint32_t value_bytes = 0;
    bool is_ptr_range = false;
    std::vector<PatchSite> sites;
};

struct GraphExec {
    std::vector<HsaKernelDispatchPkt> pkts;
    std::vector<uint32_t> pkt_kernarg_offsets;  // byte offset of each packet's kernargs inside kernarg_slab
    std::vector<const KernelInfo*> pkt_kernels;
    std::vector<uint8_t> pkt_enabled;
    std::vector<AqlReplaySegment> segments;
    std::vector<PatchBinding> bindings;
    KfdAlloc kernarg_slab;
    uint32_t max_private_fixed = 0;
    Stream* last_stream = nullptr;
    uint64_t last_launch_epoch = 0;
    bool launched_once = false;
};

struct Stream {
    KfdAlloc queue_mem;
    KfdAlloc ring_mem;
    KfdAlloc eop_mem;
    KfdAlloc cwsr_mem;
    KfdAlloc scratch_mem;
    KfdAlloc kernarg_mem;
    KfdAlloc stage_mem;
    AmdQueue* q = nullptr;
    uint8_t* ring = nullptr;
    uint32_t ring_packets = 4096;
    uint32_t queue_id = 0xffffffffu;
    volatile uint64_t* doorbell = nullptr;
    uint32_t scratch_priv_per_lane = 0;
    size_t kernarg_cursor = 0;
    size_t kernarg_size = 256u << 10;  // 256 KiB ring (~1000-2000 eager launches before auto-sync)
    size_t stage_cursor = 0;
    size_t stage_size = 0;             // lazily allocated (256 KiB..4 MiB) on first unpinned async H2D
    bool need_sys_acquire = true;
    // Dedicated sync signal + KFD interrupt event for hybrid spin/wait_events blocking
    AmdSignal* sync_sig = nullptr;
    uint64_t sync_event_mailbox = 0;
    uint32_t sync_event_trigger = 0;
    uint32_t sync_event_id = 0;
    uint64_t sync_epoch = 0;
    // Graph capture state
    Graph* capture_graph = nullptr;
    // Barrier-free concurrent AQL dispatch scope state
    int concurrent_depth = 0;
    bool concurrent_first = true;
    bool concurrent_dirty_db = false;
    uint64_t concurrent_last_idx = 0;
};

// --- Singleton KFD Runtime ---

struct Runtime {
    std::mutex mu;
    bool initialized = false;
    bool destroyed = false;
    bool concurrent_enabled = true;
    int kfd_fd = -1;
    int drm_fd = -1;
    uint32_t gpu_id = 0;
    uint32_t cu_count = 12;
    uint32_t wgp_count = 6;
    uint32_t max_slots_scratch_cu = 32;
    uint32_t cwsr_size = 4186112;
    uint32_t ctl_stack_size = 8192;
    uint32_t lds_size_kb = 64;
    uint32_t max_engine_clk_mhz = 2700;
    uint32_t mem_clk_mhz = 2800;
    uint32_t mem_bus_width = 128;
    uint64_t total_global_mem = 25769803776ULL;
    uint64_t gpu_clock_freq_hz = 100000000ULL;
    uint64_t lds_base = 0;
    uint64_t scratch_base = 0;
    uint64_t gpuvm_base = 0;
    uint64_t gpuvm_limit = 0;
    char gcn_arch_name[64] = "gfx1103";

    void* doorbell_page = nullptr;
    uint64_t doorbell_mmap_off = 0;

    KfdAlloc signal_pool;
    size_t signal_next = 0;
    static constexpr size_t kMaxSignals = 4096;

    // KFD interrupt event page (4096 x uint64_t = 32 KiB) for AMDKFD_IOC_WAIT_EVENTS
    KfdAlloc event_page;
    bool event_page_ready = false;
    bool event_page_registered = false;

    Stream* default_stream = nullptr;
    std::vector<Stream*> live_streams;

    // Sorted VA ranges for fast O(log N) GPU pointer membership checks + exact free lookup
    std::vector<VaRange> va_ranges;
    std::unordered_map<void*, KfdAlloc> user_allocs;

    // Registered HIP modules, kernels, and device globals
    std::vector<FatbinModule*> modules;
    std::unordered_map<const void*, std::pair<FatbinModule*, std::string>> func_map;
    std::unordered_map<const void*, const KernelInfo*> resolved_kernels;
    std::unordered_map<const void*, std::pair<FatbinModule*, std::string>> var_map;

    static Runtime& get();
    ~Runtime();

    // kfd_device.cpp
    bool discover_gpu();
    bool ensure_init();
    bool kfd_alloc(size_t size, uint32_t flags, bool map_cpu, KfdAlloc& out);
    void kfd_free(const KfdAlloc& al);
    void register_va_range(const KfdAlloc& al);
    void unregister_va_range(void* va);
    bool is_gpu_mapped_range(const void* ptr, size_t len) const;
    AmdSignal* alloc_signal();
    bool create_kfd_signal_event(AmdSignal* sig, uint32_t& out_event_id);
    void destroy_kfd_event(uint32_t event_id);
    void wait_signal(AmdSignal* sig, uint32_t event_id = 0);

    // kfd_queue.cpp
    Stream* create_stream();
    bool ensure_queue(Stream* s);
    void destroy_stream(Stream* s);
    Stream* resolve_stream(hipStream_t st);
    bool ensure_scratch(Stream* s, uint32_t priv_bytes_per_lane);
    uint64_t submit_raw_packet(Stream* s, const void* pkt64, uint16_t hdr, uint16_t setup, bool ring_db);
    void sync_stream(Stream* s);
    void sync_all_streams();
    void* alloc_stage(Stream* s, size_t bytes);

    // kfd_elf.cpp
    bool load_module(FatbinModule* mod);
    void preload_all_modules();
    const KernelInfo* resolve_kernel(const void* host_func);
    static void pack_kernargs(const KernelInfo& ki, dim3 grid, dim3 block, void** args, size_t shmem, uint8_t* dst);
    static HsaKernelDispatchPkt make_dispatch_pkt(const KernelInfo& ki, dim3 grid, dim3 block, size_t shmem, uint64_t karg_va);

    // kfd_graph.cpp
    int32_t append_graph_node(Stream* s, GraphNode&& node);
    hipError_t begin_capture(Stream* s);
    hipError_t end_capture(Stream* s, Graph** out_graph);
    hipError_t instantiate_graph(Graph* g, GraphExec** out_exec);
    hipError_t launch_graph(GraphExec* ge, Stream* s);
    void quiesce_graph_for_patch(GraphExec* ge);
    void destroy_graph_exec(GraphExec* ge);
};

// Thread-local error state & <<<...>>> call configuration stack (zero heap allocs)
hipError_t& tls_last_error() noexcept;
inline hipError_t set_error(hipError_t e) noexcept {
    if (e != hipSuccess) tls_last_error() = e;
    return e;
}

// Built-in AOT blit kernels (kfd_blit.cu)
void launch_blit_memcpy(void* dst, const void* src, size_t bytes, hipStream_t stream);
void launch_blit_memset(void* dst, int value, size_t bytes, hipStream_t stream);

// Weak hooks into libq4_pool's post-seal host allocation guard (no-op when libq4_pool is not linked).
extern "C" void q4_host_alloc_allow_push() noexcept __attribute__((weak));
extern "C" void q4_host_alloc_allow_pop() noexcept __attribute__((weak));

struct KfdAllowHostAlloc {
    KfdAllowHostAlloc() noexcept { if (q4_host_alloc_allow_push) q4_host_alloc_allow_push(); }
    ~KfdAllowHostAlloc() noexcept { if (q4_host_alloc_allow_pop) q4_host_alloc_allow_pop(); }
    KfdAllowHostAlloc(const KfdAllowHostAlloc&) = delete;
    KfdAllowHostAlloc& operator=(const KfdAllowHostAlloc&) = delete;
};

}  // namespace q4kfd
