// engine/src/kfd/kfd_graph.cpp - Multi-stream fork-join graph capture, DAG linearization, and single-doorbell AQL replay.
#include "kfd_internal.hpp"

#include <algorithm>
#include <cstring>
#include <queue>

namespace q4kfd {

int32_t Runtime::append_graph_node(Stream* s, GraphNode&& node) {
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
            // First packet of each AQL batch acquires at SYSTEM scope (sees host writes); subsequent packets keep 2 MiB GL2 warm at AGENT scope.
            pkt.header = make_aql_header(HSA_PKT_KERNEL_DISPATCH, true,
                                         is_batch_first ? HSA_FENCE_SYSTEM : HSA_FENCE_AGENT,
                                         HSA_FENCE_AGENT);
            ge->pkts.push_back(pkt);
            ge->pkt_kernarg_offsets.push_back(static_cast<uint32_t>(ka_off));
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
    if (ge->max_private_fixed > 0 && !ensure_scratch(s, ge->max_private_fixed)) {
        return hipErrorOutOfMemory;
    }

    const size_t max_chunk = (s->ring_packets > 2u) ? (s->ring_packets - 2u) : 1u;
    for (const AqlReplaySegment& seg : ge->segments) {
        if (seg.kind == AqlReplaySegment::AqlBatch) {
            size_t done = 0;
            while (done < seg.pkt_count) {
                const size_t chunk = std::min(seg.pkt_count - done, max_chunk);
                uint64_t last_idx = 0;
                for (size_t i = 0; i < chunk; ++i) {
                    const HsaKernelDispatchPkt& pkt = ge->pkts[seg.pkt_offset + done + i];
                    uint16_t hdr = pkt.header;
                    if (done == 0 && i == 0 && s->need_sys_acquire) {
                        hdr = make_aql_header(HSA_PKT_KERNEL_DISPATCH, true, HSA_FENCE_SYSTEM, HSA_FENCE_AGENT);
                        s->need_sys_acquire = false;
                    }
                    last_idx = submit_raw_packet(s, &pkt, hdr, pkt.setup, false);
                }
                std::atomic_thread_fence(std::memory_order_release);
                *s->doorbell = last_idx;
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
    return hipSuccess;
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
