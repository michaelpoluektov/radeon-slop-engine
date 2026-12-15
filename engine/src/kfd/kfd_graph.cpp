// engine/src/kfd/kfd_graph.cpp - Multi-stream fork-join graph capture, DAG linearization, single-doorbell AQL replay, and parameterized kernarg patching.
#include "kfd_internal.hpp"
#ifndef Q4_USE_KFD
#define Q4_USE_KFD 1
#endif
#include "q4/kfd_replay.hpp"

#include <algorithm>
#include <cstring>
#include <queue>

namespace q4kfd {

int32_t Runtime::append_graph_node(Stream* s, GraphNode&& node) {
    KfdAllowHostAlloc allow_guard;
    Graph* g = s->capture_graph;
    node.origin_stream = s;
    auto lit = g->last_node_on_stream.find(s);
    if (lit != g->last_node_on_stream.end() && lit->second >= 0) {
        node.deps.push_back(lit->second);
    }
    auto pit = g->pending_deps_on_stream.find(s);
    if (pit != g->pending_deps_on_stream.end()) {
        for (int32_t d : pit->second) {
            if (d >= 0) node.deps.push_back(d);
        }
        pit->second.clear();
    }
    const int32_t id = static_cast<int32_t>(g->nodes.size());
    g->nodes.push_back(std::move(node));
    g->last_node_on_stream[s] = id;
    return id;
}

hipError_t Runtime::begin_capture(Stream* s) {
    if (!s) return hipErrorInvalidValue;
    if (s->capture_graph) return hipErrorStreamCaptureUnsupported;
    KfdAllowHostAlloc allow_guard;
    auto* g = new Graph();
    g->root_stream = s;
    g->captured_streams.push_back(s);
    g->last_node_on_stream[s] = -1;
    s->capture_graph = g;
    return hipSuccess;
}

hipError_t Runtime::end_capture(Stream* s, Graph** out_graph) {
    if (!s || !out_graph) return hipErrorInvalidValue;
    Graph* g = s->capture_graph;
    if (!g) return hipErrorStreamCaptureUnmatched;
    for (Stream* cs : g->captured_streams) {
        if (cs && cs->capture_graph == g) {
            cs->capture_graph = nullptr;
        }
    }
    for (Event* ev : g->captured_events) {
        if (ev && ev->capture_graph == g) {
            ev->capture_graph = nullptr;
            ev->capture_node_id = -1;
            ev->capture_stream = nullptr;
        }
    }
    g->captured_events.clear();
    *out_graph = g;
    return hipSuccess;
}

hipError_t Runtime::instantiate_graph(Graph* g, GraphExec** out_exec) {
    if (!g || !out_exec) return hipErrorInvalidValue;
    KfdAllowHostAlloc allow_guard;
    const size_t n = g->nodes.size();
    auto* ge = new GraphExec();

    // Kahn's topological sort using min-heap of node index to preserve exact capture order on ties.
    std::vector<std::vector<int32_t>> adj(n);
    std::vector<int> indeg(n, 0);
    for (size_t i = 0; i < n; ++i) {
        std::vector<int32_t> uniq = g->nodes[i].deps;
        std::sort(uniq.begin(), uniq.end());
        uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
        for (int32_t d : uniq) {
            if (d >= 0 && static_cast<size_t>(d) < n && static_cast<size_t>(d) != i) {
                adj[static_cast<size_t>(d)].push_back(static_cast<int32_t>(i));
                ++indeg[i];
            }
        }
    }

    std::priority_queue<int32_t, std::vector<int32_t>, std::greater<int32_t>> ready;
    for (size_t i = 0; i < n; ++i) {
        if (indeg[i] == 0) ready.push(static_cast<int32_t>(i));
    }
    std::vector<int32_t> order;
    order.reserve(n);
    while (!ready.empty()) {
        const int32_t u = ready.top();
        ready.pop();
        order.push_back(u);
        for (int32_t v : adj[static_cast<size_t>(u)]) {
            if (--indeg[static_cast<size_t>(v)] == 0) ready.push(v);
        }
    }
    if (order.size() != n) {
        // Fallback: capture order (should never happen for acyclic fork-join graphs).
        order.clear();
        for (size_t i = 0; i < n; ++i) order.push_back(static_cast<int32_t>(i));
    }

    // First pass: compute contiguous kernarg slab size and max scratch requirement.
    size_t total_ka = 0;
    size_t kernel_count = 0;
    for (int32_t id : order) {
        const GraphNode& nd = g->nodes[static_cast<size_t>(id)];
        if (nd.kind == GraphNode::Kernel && nd.kinfo) {
            ++kernel_count;
            const size_t align = std::max<size_t>(nd.kinfo->kernarg_align, 64u);
            total_ka = (total_ka + align - 1u) & ~(align - 1u);
            total_ka += nd.kernarg_bytes.size();
            if (nd.kinfo->private_fixed > ge->max_private_fixed) {
                ge->max_private_fixed = nd.kinfo->private_fixed;
            }
        }
    }

    if (kernel_count > 0) {
        const uint32_t karg_fl = KFD_IOC_ALLOC_MEM_FLAGS_USERPTR | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                                 KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE | KFD_IOC_ALLOC_MEM_FLAGS_COHERENT;
        if (!kfd_alloc(std::max<size_t>(total_ka, 4096u), karg_fl, true, ge->kernarg_slab)) {
            delete ge;
            return hipErrorOutOfMemory;
        }
    }

    ge->pkts.reserve(kernel_count);
    ge->pkt_kernarg_offsets.reserve(kernel_count);
    ge->pkt_kernels.reserve(kernel_count);
    ge->pkt_enabled.reserve(kernel_count);

    // Second pass: pre-bake 64-byte AQL packets and group contiguous kernel runs into AqlBatch segments.
    size_t ka_off = 0;
    for (int32_t id : order) {
        const GraphNode& nd = g->nodes[static_cast<size_t>(id)];
        if (nd.kind == GraphNode::Kernel && nd.kinfo) {
            const size_t align = std::max<size_t>(nd.kinfo->kernarg_align, 64u);
            ka_off = (ka_off + align - 1u) & ~(align - 1u);
            uint8_t* dst = static_cast<uint8_t*>(ge->kernarg_slab.va) + ka_off;
            if (!nd.kernarg_bytes.empty()) {
                std::memcpy(dst, nd.kernarg_bytes.data(), nd.kernarg_bytes.size());
            }

            if (ge->segments.empty() || ge->segments.back().kind != AqlReplaySegment::AqlBatch) {
                AqlReplaySegment seg;
                seg.kind = AqlReplaySegment::AqlBatch;
                seg.pkt_offset = ge->pkts.size();
                seg.pkt_count = 0;
                ge->segments.push_back(seg);
            }
            const bool is_batch_first = (ge->segments.back().pkt_count == 0);
            HsaKernelDispatchPkt pkt = make_dispatch_pkt(*nd.kinfo, nd.grid, nd.block, nd.shmem,
                                                         reinterpret_cast<uint64_t>(dst));
            const uint16_t dims = (nd.grid.z > 1 || nd.block.z > 1) ? 3u : ((nd.grid.y > 1 || nd.block.y > 1) ? 2u : 1u);
            pkt.setup = dims;
            // First packet of each AQL batch acquires at SYSTEM scope (sees host writes); subsequent packets keep 2 MiB GL2 warm at AGENT scope
            // (or BARRIER=0 / ACQ=NONE inside a concurrent dispatch group).
            const bool no_bar = (!is_batch_first) && nd.no_barrier;
            pkt.header = make_aql_header(HSA_PKT_KERNEL_DISPATCH, !no_bar,
                                         is_batch_first ? HSA_FENCE_SYSTEM : (no_bar ? HSA_FENCE_NONE : HSA_FENCE_AGENT),
                                         HSA_FENCE_AGENT);
            ge->pkts.push_back(pkt);
            ge->pkt_kernarg_offsets.push_back(static_cast<uint32_t>(ka_off));
            ge->pkt_kernels.push_back(nd.kinfo);
            ge->pkt_enabled.push_back(1u);
            ge->segments.back().pkt_count += 1;
            ka_off += nd.kernarg_bytes.size();
        } else if (nd.kind == GraphNode::HostCopy) {
            AqlReplaySegment seg;
            seg.kind = AqlReplaySegment::HostCopy;
            seg.dst = nd.dst;
            seg.src = nd.src;
            seg.bytes = nd.bytes;
            ge->segments.push_back(seg);
        } else if (nd.kind == GraphNode::HostSet) {
            AqlReplaySegment seg;
            seg.kind = AqlReplaySegment::HostSet;
            seg.dst = nd.dst;
            seg.memset_val = nd.memset_val;
            seg.bytes = nd.bytes;
            ge->segments.push_back(seg);
        }
    }

    *out_exec = ge;
    return hipSuccess;
}

hipError_t Runtime::launch_graph(GraphExec* ge, Stream* s) {
    if (!ge || !s) return hipErrorInvalidValue;
    if (!ensure_queue(s)) return hipErrorOutOfMemory;
    if (ge->max_private_fixed > 0 && !ensure_scratch(s, ge->max_private_fixed)) {
        return hipErrorOutOfMemory;
    }

    const size_t max_chunk = (s->ring_packets > 2u) ? (s->ring_packets - 2u) : 1u;
    for (const AqlReplaySegment& seg : ge->segments) {
        if (seg.kind == AqlReplaySegment::AqlBatch) {
            size_t done = 0;
            bool first_emitted = true;
            bool promote_barrier = false;
            while (done < seg.pkt_count) {
                const size_t chunk = std::min(seg.pkt_count - done, max_chunk);
                uint64_t last_idx = 0;
                size_t emitted = 0;
                for (size_t i = 0; i < chunk; ++i) {
                    const size_t pidx = seg.pkt_offset + done + i;
                    const HsaKernelDispatchPkt& pkt = ge->pkts[pidx];
                    if (pidx < ge->pkt_enabled.size() && !ge->pkt_enabled[pidx]) {
                        if (pkt.header & (1u << 8)) promote_barrier = true;
                        continue;
                    }
                    uint16_t hdr = pkt.header;
                    if (first_emitted) {
                        hdr = make_aql_header(HSA_PKT_KERNEL_DISPATCH, true, HSA_FENCE_SYSTEM, HSA_FENCE_AGENT);
                        s->need_sys_acquire = false;
                        first_emitted = false;
                        promote_barrier = false;
                    } else if (promote_barrier) {
                        hdr = make_aql_header(HSA_PKT_KERNEL_DISPATCH, true, HSA_FENCE_AGENT, HSA_FENCE_AGENT);
                        promote_barrier = false;
                    }
                    last_idx = submit_raw_packet(s, &pkt, hdr, pkt.setup, false);
                    ++emitted;
                }
                if (emitted > 0) {
                    std::atomic_thread_fence(std::memory_order_release);
                    *s->doorbell = last_idx;
                }
                done += chunk;
            }
        } else if (seg.kind == AqlReplaySegment::HostCopy) {
            sync_stream(s);
            if (seg.bytes > 0) std::memcpy(seg.dst, seg.src, seg.bytes);
            s->need_sys_acquire = true;
        } else if (seg.kind == AqlReplaySegment::HostSet) {
            sync_stream(s);
            if (seg.bytes > 0) std::memset(seg.dst, seg.memset_val, seg.bytes);
            s->need_sys_acquire = true;
        }
    }
    ge->last_stream = s;
    ge->last_launch_epoch = s->sync_epoch;
    ge->launched_once = true;
    return hipSuccess;
}

void Runtime::quiesce_graph_for_patch(GraphExec* ge) {
    if (!ge || !ge->launched_once || !ge->last_stream) return;
    auto it = std::find(live_streams.begin(), live_streams.end(), ge->last_stream);
    if (it != live_streams.end() && ge->last_stream->sync_epoch == ge->last_launch_epoch) {
        sync_stream(ge->last_stream);
    }
}

void Runtime::destroy_graph_exec(GraphExec* ge) {
    if (!ge) return;
    if (ge->kernarg_slab.va) {
        // Ensure no in-flight stream is still reading this graph's kernarg slab.
        sync_all_streams();
        kfd_free(ge->kernarg_slab);
    }
    delete ge;
}

}  // namespace q4kfd

// ==================== Parameterized AQL Replay C API ====================

extern "C" {

int q4_kfd_replay_available(void) { return 1; }

size_t q4_kfd_graph_kernel_count(hipGraphExec_t exec) {
    auto* ge = reinterpret_cast<q4kfd::GraphExec*>(exec);
    return ge ? ge->pkts.size() : 0u;
}

const char* q4_kfd_graph_kernel_name(hipGraphExec_t exec, size_t pkt_idx) {
    auto* ge = reinterpret_cast<q4kfd::GraphExec*>(exec);
    if (!ge || pkt_idx >= ge->pkt_kernels.size() || !ge->pkt_kernels[pkt_idx]) return "";
    return ge->pkt_kernels[pkt_idx]->name.c_str();
}

hipError_t q4_kfd_graph_bind_bytes(hipGraphExec_t exec, const void* orig_value, size_t value_bytes,
                                   int32_t* out_binding_id, size_t* out_match_count) {
    auto* ge = reinterpret_cast<q4kfd::GraphExec*>(exec);
    if (!ge || !orig_value || value_bytes == 0 || !out_binding_id) {
        return q4kfd::set_error(hipErrorInvalidValue);
    }
    auto& rt = q4kfd::Runtime::get();
    std::lock_guard<std::mutex> lk(rt.mu);
    q4kfd::KfdAllowHostAlloc allow_guard;

    q4kfd::PatchBinding b;
    b.value_bytes = static_cast<uint32_t>(value_bytes);
    b.is_ptr_range = false;
    const auto* slab = static_cast<const uint8_t*>(ge->kernarg_slab.va);
    if (slab) {
        for (size_t i = 0; i < ge->pkts.size(); ++i) {
            const q4kfd::KernelInfo* ki = ge->pkt_kernels[i];
            if (!ki) continue;
            const uint32_t base_off = ge->pkt_kernarg_offsets[i];
            for (const q4kfd::ArgDesc& a : ki->explicit_args) {
                if (a.size == value_bytes && std::memcmp(slab + base_off + a.offset, orig_value, value_bytes) == 0) {
                    b.sites.push_back(q4kfd::PatchSite{base_off + a.offset, 0ULL});
                }
            }
        }
    }
    const int32_t id = static_cast<int32_t>(ge->bindings.size());
    const size_t n = b.sites.size();
    ge->bindings.push_back(std::move(b));
    *out_binding_id = id;
    if (out_match_count) *out_match_count = n;
    return hipSuccess;
}

hipError_t q4_kfd_graph_bind_u32(hipGraphExec_t exec, uint32_t orig_value,
                                 int32_t* out_binding_id, size_t* out_match_count) {
    return q4_kfd_graph_bind_bytes(exec, &orig_value, sizeof(orig_value), out_binding_id, out_match_count);
}

hipError_t q4_kfd_graph_bind_u64(hipGraphExec_t exec, uint64_t orig_value,
                                 int32_t* out_binding_id, size_t* out_match_count) {
    return q4_kfd_graph_bind_bytes(exec, &orig_value, sizeof(orig_value), out_binding_id, out_match_count);
}

hipError_t q4_kfd_graph_bind_ptr(hipGraphExec_t exec, const void* orig_ptr,
                                 int32_t* out_binding_id, size_t* out_match_count) {
    const uint64_t v = reinterpret_cast<uint64_t>(orig_ptr);
    return q4_kfd_graph_bind_bytes(exec, &v, sizeof(v), out_binding_id, out_match_count);
}

hipError_t q4_kfd_graph_bind_ptr_range(hipGraphExec_t exec, const void* orig_base_ptr, size_t byte_len,
                                       int32_t* out_binding_id, size_t* out_match_count) {
    auto* ge = reinterpret_cast<q4kfd::GraphExec*>(exec);
    if (!ge || byte_len == 0 || !out_binding_id) {
        return q4kfd::set_error(hipErrorInvalidValue);
    }
    const uint64_t base = reinterpret_cast<uint64_t>(orig_base_ptr);
    if (base > UINT64_MAX - byte_len) {
        return q4kfd::set_error(hipErrorInvalidValue);
    }
    const uint64_t end = base + byte_len;

    auto& rt = q4kfd::Runtime::get();
    std::lock_guard<std::mutex> lk(rt.mu);
    q4kfd::KfdAllowHostAlloc allow_guard;

    q4kfd::PatchBinding b;
    b.value_bytes = sizeof(uint64_t);
    b.is_ptr_range = true;
    const auto* slab = static_cast<const uint8_t*>(ge->kernarg_slab.va);
    if (slab) {
        for (size_t i = 0; i < ge->pkts.size(); ++i) {
            const q4kfd::KernelInfo* ki = ge->pkt_kernels[i];
            if (!ki) continue;
            const uint32_t base_off = ge->pkt_kernarg_offsets[i];
            for (const q4kfd::ArgDesc& a : ki->explicit_args) {
                if (a.size != sizeof(uint64_t)) continue;
                uint64_t v = 0;
                std::memcpy(&v, slab + base_off + a.offset, sizeof(uint64_t));
                if (v >= base && v < end) {
                    b.sites.push_back(q4kfd::PatchSite{base_off + a.offset, v - base});
                }
            }
        }
    }
    const int32_t id = static_cast<int32_t>(ge->bindings.size());
    const size_t n = b.sites.size();
    ge->bindings.push_back(std::move(b));
    *out_binding_id = id;
    if (out_match_count) *out_match_count = n;
    return hipSuccess;
}

hipError_t q4_kfd_graph_bind_kernel_arg(hipGraphExec_t exec, size_t pkt_idx, uint32_t user_arg_idx,
                                        int32_t* out_binding_id) {
    auto* ge = reinterpret_cast<q4kfd::GraphExec*>(exec);
    if (!ge || !out_binding_id || pkt_idx >= ge->pkt_kernels.size() || !ge->pkt_kernels[pkt_idx]) {
        return q4kfd::set_error(hipErrorInvalidValue);
    }
    const q4kfd::KernelInfo* ki = ge->pkt_kernels[pkt_idx];
    if (user_arg_idx >= ki->explicit_args.size()) {
        return q4kfd::set_error(hipErrorInvalidValue);
    }

    auto& rt = q4kfd::Runtime::get();
    std::lock_guard<std::mutex> lk(rt.mu);
    q4kfd::KfdAllowHostAlloc allow_guard;

    const q4kfd::ArgDesc& a = ki->explicit_args[user_arg_idx];
    q4kfd::PatchBinding b;
    b.value_bytes = a.size;
    b.is_ptr_range = false;
    b.sites.push_back(q4kfd::PatchSite{ge->pkt_kernarg_offsets[pkt_idx] + a.offset, 0ULL});
    const int32_t id = static_cast<int32_t>(ge->bindings.size());
    ge->bindings.push_back(std::move(b));
    *out_binding_id = id;
    return hipSuccess;
}

hipError_t q4_kfd_graph_bind_subarg(hipGraphExec_t exec, int32_t* inout_binding_id,
                                    size_t pkt_idx, uint32_t user_arg_idx,
                                    uint32_t sub_offset, uint32_t sub_bytes) {
    auto* ge = reinterpret_cast<q4kfd::GraphExec*>(exec);
    if (!ge || !inout_binding_id || sub_bytes == 0 ||
        pkt_idx >= ge->pkt_kernels.size() || !ge->pkt_kernels[pkt_idx]) {
        return q4kfd::set_error(hipErrorInvalidValue);
    }
    const q4kfd::KernelInfo* ki = ge->pkt_kernels[pkt_idx];
    if (user_arg_idx >= ki->explicit_args.size()) {
        return q4kfd::set_error(hipErrorInvalidValue);
    }
    const q4kfd::ArgDesc& a = ki->explicit_args[user_arg_idx];
    if (sub_offset > a.size || sub_bytes > a.size - sub_offset) {
        return q4kfd::set_error(hipErrorInvalidValue);
    }

    auto& rt = q4kfd::Runtime::get();
    std::lock_guard<std::mutex> lk(rt.mu);
    q4kfd::KfdAllowHostAlloc allow_guard;

    const q4kfd::PatchSite site{ge->pkt_kernarg_offsets[pkt_idx] + a.offset + sub_offset, 0ULL};
    if (*inout_binding_id < 0) {
        q4kfd::PatchBinding b;
        b.value_bytes = sub_bytes;
        b.is_ptr_range = false;
        b.sites.push_back(site);
        const int32_t id = static_cast<int32_t>(ge->bindings.size());
        ge->bindings.push_back(std::move(b));
        *inout_binding_id = id;
        return hipSuccess;
    }
    const size_t bid = static_cast<size_t>(*inout_binding_id);
    if (bid >= ge->bindings.size() || ge->bindings[bid].is_ptr_range || ge->bindings[bid].value_bytes != sub_bytes) {
        return q4kfd::set_error(hipErrorInvalidValue);
    }
    ge->bindings[bid].sites.push_back(site);
    return hipSuccess;
}

hipError_t q4_kfd_graph_patch_bytes(hipGraphExec_t exec, int32_t binding_id,
                                    const void* new_value, size_t value_bytes) {
    auto* ge = reinterpret_cast<q4kfd::GraphExec*>(exec);
    if (!ge || !new_value || binding_id < 0 || static_cast<size_t>(binding_id) >= ge->bindings.size()) {
        return q4kfd::set_error(hipErrorInvalidValue);
    }
    auto& rt = q4kfd::Runtime::get();
    std::lock_guard<std::mutex> lk(rt.mu);
    const q4kfd::PatchBinding& b = ge->bindings[static_cast<size_t>(binding_id)];
    if (b.is_ptr_range || value_bytes != b.value_bytes) {
        return q4kfd::set_error(hipErrorInvalidValue);
    }
    if (b.sites.empty()) return hipSuccess;
    rt.quiesce_graph_for_patch(ge);
    auto* slab = static_cast<uint8_t*>(ge->kernarg_slab.va);
    for (const q4kfd::PatchSite& s : b.sites) {
        std::memcpy(slab + s.slab_offset, new_value, value_bytes);
    }
    return hipSuccess;
}

hipError_t q4_kfd_graph_patch_u32(hipGraphExec_t exec, int32_t binding_id, uint32_t new_value) {
    return q4_kfd_graph_patch_bytes(exec, binding_id, &new_value, sizeof(new_value));
}

hipError_t q4_kfd_graph_patch_u64(hipGraphExec_t exec, int32_t binding_id, uint64_t new_value) {
    return q4_kfd_graph_patch_bytes(exec, binding_id, &new_value, sizeof(new_value));
}

hipError_t q4_kfd_graph_patch_ptr(hipGraphExec_t exec, int32_t binding_id, const void* new_ptr) {
    const uint64_t v = reinterpret_cast<uint64_t>(new_ptr);
    return q4_kfd_graph_patch_bytes(exec, binding_id, &v, sizeof(v));
}

hipError_t q4_kfd_graph_patch_ptr_base(hipGraphExec_t exec, int32_t binding_id, const void* new_base_ptr) {
    auto* ge = reinterpret_cast<q4kfd::GraphExec*>(exec);
    if (!ge || binding_id < 0 || static_cast<size_t>(binding_id) >= ge->bindings.size()) {
        return q4kfd::set_error(hipErrorInvalidValue);
    }
    auto& rt = q4kfd::Runtime::get();
    std::lock_guard<std::mutex> lk(rt.mu);
    const q4kfd::PatchBinding& b = ge->bindings[static_cast<size_t>(binding_id)];
    if (!b.is_ptr_range) {
        return q4kfd::set_error(hipErrorInvalidValue);
    }
    if (b.sites.empty()) return hipSuccess;
    rt.quiesce_graph_for_patch(ge);
    const uint64_t base = reinterpret_cast<uint64_t>(new_base_ptr);
    auto* slab = static_cast<uint8_t*>(ge->kernarg_slab.va);
    for (const q4kfd::PatchSite& s : b.sites) {
        const uint64_t v = base + s.delta;
        std::memcpy(slab + s.slab_offset, &v, sizeof(uint64_t));
    }
    return hipSuccess;
}

hipError_t q4_kfd_graph_patch_kernel_grid(hipGraphExec_t exec, size_t pkt_idx,
                                          uint32_t grid_x, uint32_t grid_y, uint32_t grid_z) {
    auto* ge = reinterpret_cast<q4kfd::GraphExec*>(exec);
    if (!ge || pkt_idx >= ge->pkts.size() || grid_x == 0 || grid_y == 0 || grid_z == 0) {
        return q4kfd::set_error(hipErrorInvalidValue);
    }
    auto& rt = q4kfd::Runtime::get();
    std::lock_guard<std::mutex> lk(rt.mu);
    rt.quiesce_graph_for_patch(ge);

    q4kfd::HsaKernelDispatchPkt& pkt = ge->pkts[pkt_idx];
    pkt.grid_size_x = grid_x * pkt.workgroup_size_x;
    pkt.grid_size_y = grid_y * pkt.workgroup_size_y;
    pkt.grid_size_z = grid_z * pkt.workgroup_size_z;
    const uint16_t dims = (grid_z > 1 || pkt.workgroup_size_z > 1) ? 3u
                        : ((grid_y > 1 || pkt.workgroup_size_y > 1) ? 2u : 1u);
    pkt.setup = dims;

    if (const q4kfd::KernelInfo* ki = ge->pkt_kernels[pkt_idx]) {
        uint8_t* dst = static_cast<uint8_t*>(ge->kernarg_slab.va) + ge->pkt_kernarg_offsets[pkt_idx];
        for (const q4kfd::ArgDesc& h : ki->hidden_args) {
            switch (h.kind) {
                case q4kfd::ArgDesc::HiddenBlockCountX: std::memcpy(dst + h.offset, &grid_x, 4); break;
                case q4kfd::ArgDesc::HiddenBlockCountY: std::memcpy(dst + h.offset, &grid_y, 4); break;
                case q4kfd::ArgDesc::HiddenBlockCountZ: std::memcpy(dst + h.offset, &grid_z, 4); break;
                case q4kfd::ArgDesc::HiddenGridDims: std::memcpy(dst + h.offset, &dims, 2); break;
                default: break;
            }
        }
    }
    return hipSuccess;
}

hipError_t q4_kfd_graph_set_kernel_enabled(hipGraphExec_t exec, size_t pkt_idx, int enabled) {
    auto* ge = reinterpret_cast<q4kfd::GraphExec*>(exec);
    if (!ge || pkt_idx >= ge->pkt_enabled.size()) {
        return q4kfd::set_error(hipErrorInvalidValue);
    }
    auto& rt = q4kfd::Runtime::get();
    std::lock_guard<std::mutex> lk(rt.mu);
    ge->pkt_enabled[pkt_idx] = enabled ? 1u : 0u;
    return hipSuccess;
}

void q4_kfd_stream_begin_concurrent(hipStream_t stream) {
    auto& rt = q4kfd::Runtime::get();
    std::lock_guard<std::mutex> lk(rt.mu);
    q4kfd::Stream* s = rt.resolve_stream(stream);
    if (!s) return;
    if (s->concurrent_depth == 0) {
        s->concurrent_first = true;
        s->concurrent_dirty_db = false;
    }
    ++s->concurrent_depth;
}

void q4_kfd_stream_end_concurrent(hipStream_t stream) {
    auto& rt = q4kfd::Runtime::get();
    std::lock_guard<std::mutex> lk(rt.mu);
    q4kfd::Stream* s = rt.resolve_stream(stream);
    if (!s || s->concurrent_depth <= 0) return;
    --s->concurrent_depth;
    if (s->concurrent_depth == 0) {
        if (s->concurrent_dirty_db && s->doorbell) {
            std::atomic_thread_fence(std::memory_order_release);
            *s->doorbell = s->concurrent_last_idx;
            s->concurrent_dirty_db = false;
        }
        s->concurrent_first = true;
    }
}

}  // extern "C"
