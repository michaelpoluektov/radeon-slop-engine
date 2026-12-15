// engine/include/q4/kfd_replay.hpp - Parameterized AQL graph replay extension for libq4_kfd.a.
//
// Lets callers capture a standard hipGraph_t -> hipGraphExec_t once, bind dynamic
// kernarg fields (by captured value, base-pointer range with per-layer offsets, or
// explicit kernel/argument index), and patch kernargs, grid dimensions, or node
// enable masks in-place in nanoseconds before a single-doorbell hipGraphLaunch —
// with zero heap allocations on the replay hot path.
//
// When built without Q4_USE_KFD (ROCm fallback), q4_kfd_replay_available() returns
// false and every entry point compiles cleanly as a no-op/unsupported inline stub.
#pragma once

#include <cstddef>
#include <cstdint>
#include <hip/hip_runtime_api.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(Q4_USE_KFD) && Q4_USE_KFD

// Returns 1 when running on the direct /dev/kfd + HSA AQL backend, 0 otherwise.
int q4_kfd_replay_available(void);

// Inspection helpers over the linearized kernel dispatch packets of an instantiated graph.
size_t q4_kfd_graph_kernel_count(hipGraphExec_t exec);
const char* q4_kfd_graph_kernel_name(hipGraphExec_t exec, size_t pkt_idx);

// Bind all explicit kernel arguments across the graph whose captured bytes match
// [orig_value, orig_value + value_bytes). Stores a binding handle in *out_binding_id
// (owned by `exec`, freed automatically by hipGraphExecDestroy) and optionally writes
// the number of matched argument sites to *out_match_count.
hipError_t q4_kfd_graph_bind_bytes(hipGraphExec_t exec, const void* orig_value, size_t value_bytes,
                                   int32_t* out_binding_id, size_t* out_match_count);

// Convenience wrappers for exact 32-bit, 64-bit, and pointer value bindings.
hipError_t q4_kfd_graph_bind_u32(hipGraphExec_t exec, uint32_t orig_value,
                                 int32_t* out_binding_id, size_t* out_match_count);
hipError_t q4_kfd_graph_bind_u64(hipGraphExec_t exec, uint64_t orig_value,
                                 int32_t* out_binding_id, size_t* out_match_count);
hipError_t q4_kfd_graph_bind_ptr(hipGraphExec_t exec, const void* orig_ptr,
                                 int32_t* out_binding_id, size_t* out_match_count);

// Bind all explicit 64-bit pointer arguments whose captured address falls inside
// [orig_base_ptr, orig_base_ptr + byte_len), preserving each site's per-layer byte
// offset (delta = captured_ptr - orig_base_ptr). Patching with q4_kfd_graph_patch_ptr_base
// rewrites every matched site to (new_base_ptr + delta).
hipError_t q4_kfd_graph_bind_ptr_range(hipGraphExec_t exec, const void* orig_base_ptr, size_t byte_len,
                                       int32_t* out_binding_id, size_t* out_match_count);

// Bind a single explicit user argument by linearized kernel packet index and 0-based
// user argument index (excluding COV5 hidden kernel arguments).
hipError_t q4_kfd_graph_bind_kernel_arg(hipGraphExec_t exec, size_t pkt_idx, uint32_t user_arg_idx,
                                        int32_t* out_binding_id);

// Bind (or append to an existing *inout_binding_id >= 0) a byte subrange
// [sub_offset, sub_offset + sub_bytes) inside a by-value struct kernel argument.
// Enables patching e.g. per-step pos[0..B-1] subfields across all full-attention
// layers in a single q4_kfd_graph_patch_bytes call with zero kernel modifications.
hipError_t q4_kfd_graph_bind_subarg(hipGraphExec_t exec, int32_t* inout_binding_id,
                                    size_t pkt_idx, uint32_t user_arg_idx,
                                    uint32_t sub_offset, uint32_t sub_bytes);

// Hot-path in-place patching (zero heap allocations; automatically synchronizes only if
// the prior launch of `exec` has not yet been synced).
hipError_t q4_kfd_graph_patch_bytes(hipGraphExec_t exec, int32_t binding_id,
                                    const void* new_value, size_t value_bytes);
hipError_t q4_kfd_graph_patch_u32(hipGraphExec_t exec, int32_t binding_id, uint32_t new_value);
hipError_t q4_kfd_graph_patch_u64(hipGraphExec_t exec, int32_t binding_id, uint64_t new_value);
hipError_t q4_kfd_graph_patch_ptr(hipGraphExec_t exec, int32_t binding_id, const void* new_ptr);
hipError_t q4_kfd_graph_patch_ptr_base(hipGraphExec_t exec, int32_t binding_id, const void* new_base_ptr);

// Patch a kernel packet's block grid dimensions (updates both the pre-baked AQL dispatch
// packet grid_size/setup and COV5 hidden_block_count_{x,y,z} / hidden_grid_dims kernargs).
hipError_t q4_kfd_graph_patch_kernel_grid(hipGraphExec_t exec, size_t pkt_idx,
                                          uint32_t grid_x, uint32_t grid_y, uint32_t grid_z);

// Enable or disable a kernel packet within the template (disabled packets are skipped
// during replay without re-capturing the graph).
hipError_t q4_kfd_graph_set_kernel_enabled(hipGraphExec_t exec, size_t pkt_idx, int enabled);

// Mark a group of independent kernel launches on `stream` for barrier-free concurrent
// HSA AQL execution (packets 2..K emit BARRIER=0, acq=NONE; works in both eager and
// captured AQL graph replay, with a single batched doorbell ring on end).
void q4_kfd_stream_begin_concurrent(hipStream_t stream);
void q4_kfd_stream_end_concurrent(hipStream_t stream);

// Eagerly decompress & load all registered .hip_fatbin modules and populate the
// kernel lookup cache so post-seal dispatches perform zero lazy ELF/ZSTD host allocations.
void q4_kfd_preload_all_modules(void);

#else  // !Q4_USE_KFD (ROCm fallback stubs)

static inline int q4_kfd_replay_available(void) { return 0; }
static inline size_t q4_kfd_graph_kernel_count(hipGraphExec_t) { return 0; }
static inline const char* q4_kfd_graph_kernel_name(hipGraphExec_t, size_t) { return ""; }
static inline hipError_t q4_kfd_graph_bind_bytes(hipGraphExec_t, const void*, size_t, int32_t*, size_t*) {
    return hipErrorNotSupported;
}
static inline hipError_t q4_kfd_graph_bind_u32(hipGraphExec_t, uint32_t, int32_t*, size_t*) {
    return hipErrorNotSupported;
}
static inline hipError_t q4_kfd_graph_bind_u64(hipGraphExec_t, uint64_t, int32_t*, size_t*) {
    return hipErrorNotSupported;
}
static inline hipError_t q4_kfd_graph_bind_ptr(hipGraphExec_t, const void*, int32_t*, size_t*) {
    return hipErrorNotSupported;
}
static inline hipError_t q4_kfd_graph_bind_ptr_range(hipGraphExec_t, const void*, size_t, int32_t*, size_t*) {
    return hipErrorNotSupported;
}
static inline hipError_t q4_kfd_graph_bind_kernel_arg(hipGraphExec_t, size_t, uint32_t, int32_t*) {
    return hipErrorNotSupported;
}
static inline hipError_t q4_kfd_graph_bind_subarg(hipGraphExec_t, int32_t*, size_t, uint32_t, uint32_t, uint32_t) {
    return hipErrorNotSupported;
}
static inline hipError_t q4_kfd_graph_patch_bytes(hipGraphExec_t, int32_t, const void*, size_t) {
    return hipErrorNotSupported;
}
static inline hipError_t q4_kfd_graph_patch_u32(hipGraphExec_t, int32_t, uint32_t) {
    return hipErrorNotSupported;
}
static inline hipError_t q4_kfd_graph_patch_u64(hipGraphExec_t, int32_t, uint64_t) {
    return hipErrorNotSupported;
}
static inline hipError_t q4_kfd_graph_patch_ptr(hipGraphExec_t, int32_t, const void*) {
    return hipErrorNotSupported;
}
static inline hipError_t q4_kfd_graph_patch_ptr_base(hipGraphExec_t, int32_t, const void*) {
    return hipErrorNotSupported;
}
static inline hipError_t q4_kfd_graph_patch_kernel_grid(hipGraphExec_t, size_t, uint32_t, uint32_t, uint32_t) {
    return hipErrorNotSupported;
}
static inline hipError_t q4_kfd_graph_set_kernel_enabled(hipGraphExec_t, size_t, int) {
    return hipErrorNotSupported;
}
static inline void q4_kfd_stream_begin_concurrent(hipStream_t) {}
static inline void q4_kfd_stream_end_concurrent(hipStream_t) {}
static inline void q4_kfd_preload_all_modules(void) {}

#endif  // Q4_USE_KFD

#ifdef __cplusplus
}

namespace q4kfd {
struct ConcurrentScope {
    hipStream_t s;
    bool active;
    explicit ConcurrentScope(hipStream_t stream, bool enable = true) : s(stream), active(enable) {
        if (active) q4_kfd_stream_begin_concurrent(s);
    }
    ~ConcurrentScope() {
        if (active) q4_kfd_stream_end_concurrent(s);
    }
    ConcurrentScope(const ConcurrentScope&) = delete;
    ConcurrentScope& operator=(const ConcurrentScope&) = delete;
};
}  // namespace q4kfd
#endif
