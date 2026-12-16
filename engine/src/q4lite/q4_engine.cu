// src/q4lite/q4_engine.cu - see q4_engine.hpp
#include "q4_engine.hpp"
#include "q4_arch_switches.hpp"

#include "q4_glue.hpp"
#include "q4_mixers.hpp"
#include "q4_hc.hpp"
#include "q4_moe.hpp"
#include "q4_router.hpp"
#include "q4_spec.hpp"
#include "q4_spec_policy.hpp"
#include "q4_halo.hpp"
#include "q4/fixed_containers.hpp"
#include "q4/kfd_replay.hpp"
#include "q4/mem_pool.hpp"
#include "q4/runtime_config.hpp"
#include "../harness/snapshot_io.hpp"
#include "ling32_kernels.hpp"
#include "strata/core/q4_arch_switch.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/qsa_select.hpp"

#include <cuda_fp16.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>

namespace strata::q4lite {

namespace gpu {
bool hc_inject_read_prefill_halo_f32_i8(float* h, const float* y_prev, const float* raw_prev, const float* norm_w,
                                        const uint8_t* w_down, const uint8_t* w_up, const uint8_t* w_inj,
                                        int hc, int D, int rank, float eps, int N, float* rot_scratch,
                                        float* u_scratch, float* t, float* trot_scratch, float* raw, float* x, float* xr_out, cudaStream_t s,
                                        int8_t* xr_i8_out, float* xr_xs_out);
}

namespace L = strata::ling32::gpu;

namespace {
bool cu_ok(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}
template <class T>
bool dalloc(T** p, size_t n, const char* what, std::string& err) {
    if (global_pool().active()) {
        void* q = global_pool().alloc(ArenaKind::Scratch, n * sizeof(T), 256, what, err);
        if (!q) return false;
        *p = static_cast<T*>(q);
        return true;
    }
    return cu_ok(cudaMalloc(reinterpret_cast<void**>(p), n * sizeof(T)), what, err);
}
inline void dfree_scratch(void* p, bool from_pool) {
    if (!p) return;
    if (from_pool) {
        if (global_pool().active()) global_pool().free_slice(ArenaKind::Scratch, p);
    } else {
        cudaFree(p);
    }
}

// the routed-expert math of one layer (KEXP's kernels: per-expert codes 1..8; xr is the FWHT-128 rotated input)
struct MoeScratch {
    gpu::GroupWork gw;
    int* ctr = nullptr;
    bool tc = false;          // tensor-core grouped kernels for batches of >= tc_min_n tokens
    int tc_min_n = 64, tc_mode = 0;
    unsigned tc_mask = 0;     // the expert codes of the model
    // Per-layer exact GU/DN code masks & per-code expert counts (host-only, populated once experts are loaded)
    static constexpr int kMaxMoeLayers = 64;
    unsigned layer_gu_mask[kMaxMoeLayers] = {};
    unsigned layer_dn_mask[kMaxMoeLayers] = {};
    int layer_gu_cnt[kMaxMoeLayers][9] = {};
    int layer_dn_cnt[kMaxMoeLayers][9] = {};
    int layer_codes_n = 0;
    // STRATA_HALO_Q4 fast form (STRATA_HALO_Q4_ACTQ8, default on there): the per-pair kernels of 1..q8_max tokens run on Q8_1 activations (v_dot4: xr and the expert activations quantised)
    gpu::Q8Blk* q8x = nullptr;   // [q8_max][D / 64]
    gpu::Q8Blk* q8a = nullptr;   // [q8_max * top_k][I_moe / 64]
    int q8_max = 0;
};
// the codes of the loaded experts: the tensor-core kernels have codes 1 and 3..8 (code 2, or no experts loaded yet: the scalar grouped kernels)
bool tc_codes_ok(const GpuModel& m, MoeScratch& ms) {
    unsigned mask = 0;
    for (int code = 0; code < 16; ++code) if (m.has_code[code]) mask |= 1u << code;
    ms.tc_mask = mask;
    if (mask != 0 && ms.layer_codes_n == 0 && !m.experts.empty()) {
        const int nl = m.cfg.n_layers, ne = m.cfg.n_exp;
        if (nl > 0 && nl <= MoeScratch::kMaxMoeLayers && static_cast<int>(m.experts.size()) >= nl * ne) {
            std::memset(ms.layer_gu_mask, 0, sizeof(ms.layer_gu_mask));
            std::memset(ms.layer_dn_mask, 0, sizeof(ms.layer_dn_mask));
            std::memset(ms.layer_gu_cnt, 0, sizeof(ms.layer_gu_cnt));
            std::memset(ms.layer_dn_cnt, 0, sizeof(ms.layer_dn_cnt));
            for (int il = 0; il < nl; ++il) {
                for (int e = 0; e < ne; ++e) {
                    const auto& d = m.experts[static_cast<size_t>(il) * ne + e];
                    if (d.gu_code >= 1 && d.gu_code <= 8) {
                        ms.layer_gu_mask[il] |= (1u << d.gu_code);
                        ms.layer_gu_cnt[il][d.gu_code] += 1;
                    }
                    if (d.dn_code >= 1 && d.dn_code <= 8) {
                        ms.layer_dn_mask[il] |= (1u << d.dn_code);
                        ms.layer_dn_cnt[il][d.dn_code] += 1;
                    }
                }
            }
            ms.layer_codes_n = nl;
        }
    }
    return mask != 0 && (mask & ~((1u << 1) | (1u << 3) | (1u << 4) | (1u << 5) | (1u << 6) | (1u << 7) | (1u << 8))) == 0;
}
void moe_routed(const GpuModel& m, MoeScratch& ms, int grouped_min_n, int il, int N, const int* d_idx, const float* d_xr, float* d_gu, float* d_act, float* d_ye, cudaStream_t s,
                const uint8_t* const* slab_override = nullptr, gpu::Q8Blk* d_xr_q8 = nullptr, gpu::Q8Blk* d_act_q8 = nullptr, bool xr_q8_ready = false) {
    const Q4Cfg& c = m.cfg;
    const int lb = il * c.n_exp;
    const int P = N * c.top_k;
    const uint8_t* const* slabs = slab_override ? slab_override : m.d_slab_ptrs;
    static const bool use_fused = std::getenv("STRATA_Q4_FUSED") != nullptr;   // the three-kernel chain is faster at N = 1 (KEXP: 33-43 us vs 52-58 us)
    if (use_fused && N == 1 && gpu::moe_experts_fused_ok(c.top_k, c.D, c.I_moe)) {
        // When d_gu aliases d_ye in scratch_union, use d_act (>= 2*I_moe*top_k floats for M>=2) as fused gu temp.
        float* const fused_gu = (d_gu == d_ye && d_act != nullptr) ? d_act : d_gu;
        gpu::moe_experts_fused(m.d_sec4, m.d_experts, lb, d_idx, c.top_k, c.D, c.I_moe, d_xr, 0.0f, false, fused_gu, d_ye, ms.ctr, slabs, s);
    } else if (grouped_min_n > 0 && ms.tc && N >= ms.tc_min_n && ms.gw.perm && tc_codes_ok(m, ms)) {
#ifdef Q4_MOE_HAS_DENSE_RESERVE
        gpu::grouped_tc_route_rdna23(ms.gw, d_idx, m.d_experts, lb, slabs, P, s);
#else
        gpu::grouped_tc_route(ms.gw, d_idx, P, s);
#endif
        gpu::grouped_tc_gu(ms.gw, m.d_sec4, m.d_experts, lb, slabs, P, c.top_k, c.D, c.I_moe, d_xr, d_gu, ms.tc_mode, ms.tc_mask, s);
        gpu::moe_act(m.d_sec4, m.d_experts, lb, d_idx, d_gu, N, c.top_k, c.I_moe, 0.0f, false, d_act, false, s, slabs);
        gpu::grouped_tc_dn(ms.gw, m.d_sec4, m.d_experts, lb, slabs, P, c.top_k, c.D, c.I_moe, d_act, d_ye, ms.tc_mode, ms.tc_mask, s);
    } else if (grouped_min_n > 0 && N >= grouped_min_n && ms.gw.perm) {
        gpu::grouped_route(ms.gw, d_idx, P, s);
        if (d_xr_q8 && d_act_q8) {
            if (!xr_q8_ready) gpu::quant_q8(d_xr, d_xr_q8, N, c.D, false, s);
            gpu::grouped_gu_q8(ms.gw, m.d_sec4, m.d_experts, lb, slabs, P, c.top_k, c.D, c.I_moe, d_xr_q8, d_gu, s);
            gpu::moe_act(m.d_sec4, m.d_experts, lb, d_idx, d_gu, N, c.top_k, c.I_moe, 0.0f, false, d_act_q8, true, s, slabs);
            gpu::grouped_dn_q8(ms.gw, m.d_sec4, m.d_experts, lb, slabs, P, c.top_k, c.D, c.I_moe, d_act_q8, d_ye, s);
        } else {
            gpu::grouped_gu(ms.gw, m.d_sec4, m.d_experts, lb, slabs, P, c.top_k, c.D, c.I_moe, d_xr, d_gu, s);
            gpu::moe_act(m.d_sec4, m.d_experts, lb, d_idx, d_gu, N, c.top_k, c.I_moe, 0.0f, false, d_act, false, s, slabs);
            gpu::grouped_dn(ms.gw, m.d_sec4, m.d_experts, lb, slabs, P, c.top_k, c.D, c.I_moe, d_act, d_ye, s);
        }
    } else if (d_xr_q8 && d_act_q8) {
        // Q8_1 v_dot4 / __dp4a path for routed MoE decode
        if (!xr_q8_ready) gpu::quant_q8(d_xr, d_xr_q8, N, c.D, false, s);
        gpu::moe_gu(m.d_sec4, m.d_experts, lb, d_idx, N, c.top_k, c.n_exp, c.D, c.I_moe, d_xr_q8, true, d_gu, s, slabs);
        gpu::moe_act(m.d_sec4, m.d_experts, lb, d_idx, d_gu, N, c.top_k, c.I_moe, 0.0f, false, d_act_q8, true, s, slabs);
        gpu::moe_dn(m.d_sec4, m.d_experts, lb, d_idx, N, c.top_k, c.n_exp, c.D, c.I_moe, d_act_q8, true, d_ye, s, slabs);
    } else if (ms.q8_max > 0 && N <= ms.q8_max) {
        // STRATA_HALO_Q4 fast form (lossy, listed in HANDOFF.md): the rotated input and the expert activations as Q8_1 blocks, the dot products on v_dot4 (q4_moe.cu's Q8 = true kernels)
        if (!xr_q8_ready) gpu::quant_q8(d_xr, ms.q8x, N, c.D, false, s);   // xr is already in the FWHT-128 domain
        gpu::moe_gu(m.d_sec4, m.d_experts, lb, d_idx, N, c.top_k, c.n_exp, c.D, c.I_moe, ms.q8x, true, d_gu, s, slabs);
        gpu::moe_act(m.d_sec4, m.d_experts, lb, d_idx, d_gu, N, c.top_k, c.I_moe, 0.0f, false, ms.q8a, true, s, slabs);
        gpu::moe_dn(m.d_sec4, m.d_experts, lb, d_idx, N, c.top_k, c.n_exp, c.D, c.I_moe, ms.q8a, true, d_ye, s, slabs);
    } else {
        gpu::moe_gu(m.d_sec4, m.d_experts, lb, d_idx, N, c.top_k, c.n_exp, c.D, c.I_moe, d_xr, false, d_gu, s, slabs);
        gpu::moe_act(m.d_sec4, m.d_experts, lb, d_idx, d_gu, N, c.top_k, c.I_moe, 0.0f, false, d_act, false, s, slabs);
        gpu::moe_dn(m.d_sec4, m.d_experts, lb, d_idx, N, c.top_k, c.n_exp, c.D, c.I_moe, d_act, false, d_ye, s, slabs);
    }
}

// STRATA_Q4_TIMING=1: the host time of the PLE gather of single-token forwards (printed when the engine is destroyed)
double g_ple_ms = 0;
long g_ple_calls = 0;

int env_int(const char* name, int dflt) {
    const char* e = std::getenv(name);
    return e && e[0] ? std::atoi(e) : dflt;
}

// STRATA_HALO_Q4: the serve loop's finite_row check (every 97th logit) on the device, for the rows whose argmax is returned without the logits.  flag must be 0 before; grid rows, block 256.
__global__ void k_halo_finite97(const float* __restrict__ lg, int V, int* __restrict__ flag) {
    const float* r = lg + static_cast<size_t>(blockIdx.x) * V;
    for (int i = threadIdx.x * 97; i < V; i += blockDim.x * 97)
        if (!isfinite(r[i])) flag[0] = 1;
}

// STRATA_HALO_Q4 fast form: dequant Q8_0 PLE hot-seed rows on GPU directly into ple_emb (one block per head slot; seed_idx[b] < 0 leaves the host-gathered miss slot intact).
__global__ void k_halo_ple_seed_dequant(const uint8_t* __restrict__ q8_rows, int row_bytes, int head_dim, const int* __restrict__ seed_idx, float* __restrict__ ple_emb) {
    const int idx = seed_idx[blockIdx.x];
    if (idx < 0) return;
    const int d = threadIdx.x;
    if (d >= head_dim) return;
    const int b = d >> 5;
    const int l = d & 31;
    const uint8_t* bp = q8_rows + static_cast<size_t>(idx) * row_bytes + b * 34;
    const unsigned short dh = static_cast<unsigned short>(bp[0]) | (static_cast<unsigned short>(bp[1]) << 8);
    const float sc = __half2float(__ushort_as_half(dh));
    ple_emb[static_cast<size_t>(blockIdx.x) * head_dim + d] = sc * static_cast<float>(reinterpret_cast<const int8_t*>(bp + 2)[l]);
}

// GPU IQ4_NL dequant for async batch/window PLE gather: 7.1x smaller H2D (raw 90 B/head vs 640 B/head fp32) and zero CPU dequant loop.
// Bit-identical to strata::kernels::iq4nl_dequant_row (split-halves nibble layout, 16-entry signed LUT packed in immediate uint64_t literals).
__global__ void k_ple_iq4nl_dequant(const uint8_t* __restrict__ raw, int row_bytes, int head_dim, float* __restrict__ out) {
    const int d = threadIdx.x;
    if (d >= head_dim) return;
    const int b = d >> 5;
    const int off = d & 31;
    const int j = off & 15;
    const int hi = off >> 4;
    const uint8_t* blk = raw + static_cast<size_t>(blockIdx.x) * row_bytes + b * 18;
    const unsigned short dbits = static_cast<unsigned short>(blk[0]) | (static_cast<unsigned short>(blk[1]) << 8);
    const float sc = __half2float(__ushort_as_half(dbits));
    const uint8_t byte = blk[2 + j];
    const int q = hi ? (byte >> 4) : (byte & 0x0F);
    const uint64_t lut = (q < 8) ? 0xF6EADDCFBFAD9881ull : 0x7159453526190D01ull;
    const int8_t v = static_cast<int8_t>((lut >> ((q & 7) << 3)) & 0xFFu);
    out[static_cast<size_t>(blockIdx.x) * head_dim + d] = sc * static_cast<float>(v);
}

}  // namespace

struct Q4Engine::Impl {
    cudaStream_t s = nullptr, s2 = nullptr;   // s2: the shared expert runs beside the router and the routed experts
    cudaEvent_t ev_fork = nullptr, ev_join = nullptr;
    std::unique_ptr<Mixers> mix;
    strata::kernels::PleTable* ple = nullptr;
    PleHash hash;
    int32_t ple_ctx[2];
    // device buffers
    int* d_ids = nullptr;
    float *h = nullptr, *hn = nullptr, *u = nullptr, *x = nullptr, *y = nullptr, *t = nullptr, *raw = nullptr;
    uint16_t* h_bf16 = nullptr;        // dedicated [M][hc*D] BF16 residual stream when scratch_aliased (16 MiB vs 32 MiB F32 hn)
    float *xr = nullptr, *rlog = nullptr, *rw = nullptr, *sh_a = nullptr, *sh_y = nullptr, *sg = nullptr, *gu = nullptr, *act = nullptr, *ye = nullptr;
    int* ridx = nullptr;
    float *ple_emb = nullptr, *ple_key = nullptr, *ple_kn = nullptr, *ple_qn = nullptr, *ple_val = nullptr, *ple_gv = nullptr, *ple_gvn = nullptr, *ple_gvn_pf = nullptr, *ple_hist = nullptr, *ple_tmp = nullptr;
    // Phase 2 PR 2.4 + R3 + Commit 5: Lifetime-aliased PLE/MoE/HC/Mixers/MTP/dense_ws transient scratch union slab (STRATA_Q4_SCRATCH_ALIAS)
    uint8_t* scratch_union = nullptr;
    size_t scratch_union_bytes = 0;
    size_t dense_ws_offset = 0;        // fixed high offset inside scratch_union for dense_ws[0]; [0, dense_ws_offset) safe for Q4Mtp
    bool scratch_aliased = false;
    float *lg = nullptr, *xlast = nullptr;
    int* d_argmax = nullptr;
    float* ple_snap = nullptr;         // speculative window: PLE conv history before the window
    int32_t ple_ctx_save[2] = {0, 0};
    int spec_pos0 = 0, spec_n = 0;
    bool spec_open = false;
    FixedVec<int, 64> spec_ids;
    // graph-based speculative windows (spec_launch): one verify graph and one commit graph per window size n = 2..64
    int* d_keep = nullptr;             // device: the accepted count of the last window
    int* d_p0 = nullptr;               // device: the position of the window's first token
    int h_p0 = 0;
    bool win_req = false, win_mode = false;
    bool win_precapture_only = false;
    bool last_spec_was_cold = false;
    int win_state[65] = {0}, win_state_split[65] = {0};   // per n: 0 fresh, 1 warmed up (one eager window), 2 graphs captured
    cudaGraphExec_t gwin[65] = {nullptr}, gcom[65] = {nullptr}, gwin_fused[65] = {nullptr};
    cudaGraphExec_t gwin_pre[65] = {nullptr}, gwin_post[65] = {nullptr};   // split verify graphs hiding PLE batch I/O behind embed + L0..ple_layer-1
    int ple_layer = -1, ple_layer_count = 0;
    std::vector<uint8_t> ple_raw_host;   // pre-allocated raw IQ4_NL staging for verify-window / batch async PLE gather (N <= 16)
    uint8_t* d_ple_raw = nullptr;        // device raw IQ4_NL staging for GPU k_ple_iq4nl_dequant (<= 16 * 16 * 90 B = 22.5 KiB)
    int win_start_ctx[2] = {0, 0};
    // sampling windows (host or GPU accept): the verify graph without the accept kernel, the commit launched later with keep
    bool win_sample = false;
    int win_n = 0;
    int win_stateS[65] = {0}, win_stateS_split[65] = {0}, win_stateCS[65] = {0};
    cudaGraphExec_t gwinS[65] = {nullptr}, gwinS_pre[65] = {nullptr}, gwinS_post[65] = {nullptr}, gcomS[65] = {nullptr};
    // Dynamic Tree16 (M <= 16) verify & commit graphs + pooled metadata + optional 5 KiB ridx readback for ExpertCostModel TierC
    struct Tree16MetaPod {
        int32_t parent[16];
        int32_t depth[16];
        int32_t gdn_save[16];
        int32_t gdn_load[16];
        int32_t anc[256];
    };
    Tree16MetaPod* d_tree_meta = nullptr;
    Tree16MetaPod* h_tree_meta = nullptr;
    bool h_tree_meta_from_pool = false;
    int32_t* d_win_slots = nullptr;
    int32_t* d_bonus_tok = nullptr;
    uint8_t* d_win_ridx = nullptr;
    uint8_t* d_commit_ridx = nullptr;
    uint8_t* h_commit_ridx = nullptr;
    bool h_commit_ridx_from_pool = false;
    bool capture_win_ridx = false;
    bool win_tree_req = false, win_tree_mode = false;
    int32_t win_tree_parent_host[16] = {};
    int win_tree_state[17] = {0}, win_tree_state_split[17] = {0};
    int win_tree_stateS[17] = {0}, win_tree_stateS_split[17] = {0}, win_tree_stateCS[17] = {0};
    cudaGraphExec_t gwin_tree[17] = {nullptr}, gwin_tree_pre[17] = {nullptr}, gwin_tree_post[17] = {nullptr};
    cudaGraphExec_t gwinS_tree[17] = {nullptr}, gwinS_tree_pre[17] = {nullptr}, gwinS_tree_post[17] = {nullptr}, gcom_tree[17] = {nullptr};
    float *rot = nullptr, *trot = nullptr, *shr = nullptr, *ple_embr = nullptr;   // FWHT-128 domain copies (all dense S_K weights live in that domain)
    // embed_tokens on the host or disk: the S8_K rows of the N tokens are copied to d_embrows, embed_s8k then reads them with the ids 0..N-1 (d_iota)
    uint8_t *d_embrows = nullptr, *h_embstage = nullptr, *h_embstage_pre = nullptr;
    int* d_iota = nullptr;
    size_t embrow_bytes = 0;
    MoeScratch moe;
    int32_t* d_mrope = nullptr;                 // --vision: the device table [max_ctx][3] of M-RoPE (t, h, w) per cell (mrope.hpp)
    std::vector<int32_t> h_mrope;               // pre-allocated host staging for set_mm_positions()
    const float* const* embd_rows = nullptr;    // set_embd_rows: picture rows of the next forward() (null entries = the token's own embedding)
    unsigned int* rctr = nullptr;   // the fused router's ticket counter
    bool graphs = true, graph_ready = false, gdn_pos_dirty = false, has_ple = false;
    FixedVec<cudaGraphExec_t, 32> gexec;   // decode graphs: one per segment between two eager points (slot 0; the graphs capture the slot's state pointers, so every slot has its own set)
    // PR 3.2 (STRATA_QSA_LSA_SCAN): 1.125 * 2^e active-block bucketed decode graphs (zero overhead when off)
    struct GexecBucket {
        int64_t key = -1;
        FixedVec<cudaGraphExec_t, 32> segs;
    };
    FixedVec<GexecBucket, 32> gexec_buckets;
    // --parallel: batch slots.  Slot 0's state lives in pos_ / ple_ctx / ple_hist; select_slot swaps the current slot's values into slots[cur] and loads the new one's.
    struct SlotSt {
        int pos = 0;
        int32_t ctx[2] = {0, 0};
        float* hist = nullptr;
        FixedVec<cudaGraphExec_t, 32> gexec;
        FixedVec<GexecBucket, 32> gexec_buckets;
        std::vector<float> xlast;
        bool has_xlast = false;
        uint64_t prefix_hash = kFnv1aOffsetBasis;
        bool has_gdn_pos = false;
        int gdn_pos = 0;
    };
    void destroy_window_graphs() {
        for (int n = 0; n < 65; ++n) {
            if (gwin[n]) { cudaGraphExecDestroy(gwin[n]); gwin[n] = nullptr; }
            if (gcom[n]) { cudaGraphExecDestroy(gcom[n]); gcom[n] = nullptr; }
            if (gwin_fused[n]) { cudaGraphExecDestroy(gwin_fused[n]); gwin_fused[n] = nullptr; }
            if (gwin_pre[n]) { cudaGraphExecDestroy(gwin_pre[n]); gwin_pre[n] = nullptr; }
            if (gwin_post[n]) { cudaGraphExecDestroy(gwin_post[n]); gwin_post[n] = nullptr; }
            if (gwinS[n]) { cudaGraphExecDestroy(gwinS[n]); gwinS[n] = nullptr; }
            if (gwinS_pre[n]) { cudaGraphExecDestroy(gwinS_pre[n]); gwinS_pre[n] = nullptr; }
            if (gwinS_post[n]) { cudaGraphExecDestroy(gwinS_post[n]); gwinS_post[n] = nullptr; }
            if (gcomS[n]) { cudaGraphExecDestroy(gcomS[n]); gcomS[n] = nullptr; }
            win_state[n] = win_state_split[n] = win_stateS[n] = win_stateS_split[n] = win_stateCS[n] = 0;
        }
        for (int n = 0; n <= 16; ++n) {
            if (gwin_tree[n]) { cudaGraphExecDestroy(gwin_tree[n]); gwin_tree[n] = nullptr; }
            if (gwin_tree_pre[n]) { cudaGraphExecDestroy(gwin_tree_pre[n]); gwin_tree_pre[n] = nullptr; }
            if (gwin_tree_post[n]) { cudaGraphExecDestroy(gwin_tree_post[n]); gwin_tree_post[n] = nullptr; }
            if (gwinS_tree[n]) { cudaGraphExecDestroy(gwinS_tree[n]); gwinS_tree[n] = nullptr; }
            if (gwinS_tree_pre[n]) { cudaGraphExecDestroy(gwinS_tree_pre[n]); gwinS_tree_pre[n] = nullptr; }
            if (gwinS_tree_post[n]) { cudaGraphExecDestroy(gwinS_tree_post[n]); gwinS_tree_post[n] = nullptr; }
            if (gcom_tree[n]) { cudaGraphExecDestroy(gcom_tree[n]); gcom_tree[n] = nullptr; }
            win_tree_state[n] = win_tree_state_split[n] = win_tree_stateS[n] = win_tree_stateS_split[n] = win_tree_stateCS[n] = 0;
        }
    }
    int nslots = 1, cur = 0;
    int last_spec_win_row = -1;
    std::vector<SlotSt> slots;
    AlignedBuffer snap_buf;
    FixedVec<cudaGraphExec_t, 32>& gx() { return cur == 0 ? gexec : slots[cur].gexec; }
    FixedVec<cudaGraphExec_t, 32>& gx_bucket(int64_t b) {
        auto& buckets = (cur == 0) ? gexec_buckets : slots[cur].gexec_buckets;
        for (size_t i = 0; i < buckets.size(); ++i) {
            if (buckets[i].key == b) return buckets[i].segs;
        }
        if (buckets.full()) {
            // Evict oldest bucket (destroy its graphs) to stay within fixed capacity.
            for (cudaGraphExec_t g : buckets[0].segs) if (g) cudaGraphExecDestroy(g);
            for (size_t i = 1; i < buckets.size(); ++i) buckets[i - 1] = buckets[i];
            buckets.pop_back();
        }
        buckets.push_back(GexecBucket{b, {}});
        return buckets.back().segs;
    }
    // forward_batch: one token per row, row r = slot bslot[r] at position bpos[r]
    bool batch = false;
    FixedVec<int, 256> bslot, bpos;
    // Direct /dev/kfd parameterized AQL batch-graph cache (B=2..16): captures once per slot tuple / regime,
    // patches the 30 attn pos[0..B-1] subfields in-place (~150 ns), and replays with 1 doorbell per segment.
    struct BatchGraphKey {
        int B = 0;
        int cur = 0;
        int topk_regime = 0;
        uint8_t flags = 0;  // bit0: want_argmax, bit1: want_fin, bit2: split_ple
        int16_t slots[16] = {};
        bool operator==(const BatchGraphKey& o) const {
            if (B != o.B || cur != o.cur || topk_regime != o.topk_regime || flags != o.flags) return false;
            for (int i = 0; i < B; ++i) if (slots[i] != o.slots[i]) return false;
            return true;
        }
    };
    struct BatchGraphEntry {
        BatchGraphKey key{};
        int state = 0;  // 0 = warmup eager, 1 = capture+bind, 2 = replay ready, -1 = eager fallback
        cudaGraphExec_t pre_exec = nullptr;
        cudaGraphExec_t post_exec = nullptr;
        int32_t pre_pos_bid = -1;
        int32_t post_pos_bid = -1;
    };
    FixedVec<BatchGraphEntry, 8> batch_graphs;
    // forward_segments: the joint read of several prompts; segment j = n[j] consecutive tokens of slot sg_slot[j] from position sg_pos[j], starting at row sg_row0[j].  sg_lrow = the rows whose logits are wanted
    bool seg = false;
    FixedVec<int, 256> sg_slot, sg_row0, sg_n, sg_pos, sg_lrow;
    std::vector<float> ple_host;
    std::vector<uint32_t> ple_rows;
    // the PLE & embed_tokens rows of the NEXT prefill chunk, gathered on the host while the GPU runs this one (hint_next)
    std::vector<int32_t> hint, pre_ids, emb_pre_ids;
    std::vector<float> pre_host;
    std::vector<uint32_t> pre_rows;
    int32_t pre_ctx[2] = {0, 0};
    bool pre_valid = false;
    bool emb_pre_valid = false;
    int V = 0;
    // STRATA_HALO_Q4 (q4_halo.hpp): 0 off (every path below is the stock one), 1 exact form, 2 fast form
    int halo = 0;
    int* d_fin = nullptr;     // halo: the non-finite flag of the argmax rows (k_halo_finite97)
    int h_fin = 0;
    int* d_ple_seed_idx = nullptr;   // halo fast: device hot-seed lookup indices [M * n_heads] (-1 = miss)
    std::vector<int> h_ple_seed_idx;
    gpu::LmHeadCsWs cs_ws;           // pre-allocated lossless Cauchy-Schwarz lm_head scratch (0 bytes when metadata absent)
    int cs_topk = 0;                 // 0 = greedy-only CS; 1..64 = also enable CS for N=1 top_k <= 64 sampling
    const int32_t* cs_seed_ids = nullptr;
    int cs_seed_n = 0;
    float* ext_s1_val = nullptr;     // external SpecGpuSamplerWs blk_val/blk_idx for fused Stage-1 Top-K
    int32_t* ext_s1_idx = nullptr;
    int ext_s1_topk = 0;
    bool last_lm_head_fused = false;
    bool scratch_from_pool = false;
    bool embstage_from_pool = false;
    bool embstage_pre_from_pool = false;
    bool mrope_from_pool = false;
};

Q4Engine::Q4Engine() : p_(new Impl) {}
Q4Engine::~Q4Engine() { destroy(); }

bool Q4Engine::init(GpuModel& model, const EngineOptions& o, strata::kernels::PleTable* ple, std::string& err) {
    destroy();
    m_ = &model;
    opt = o;
    if (opt.logits_rows <= 0) opt.logits_rows = opt.max_tokens;
    const auto& rcfg = Q4RuntimeConfig::get();
    Q4RuntimeConfig::log_overrides_once();
    auto env_int = [](const char* name, int dflt) { return Q4RuntimeConfig::env_int(name, dflt); };
#if defined(STRATA_USE_HIP)
    constexpr int kTcDefault = 0;   // the HIP tensor-core paths are Ling's (gemv_sk g_tc_min_n), not these kernels
#else
    constexpr int kTcDefault = 1;   // CUDA sm_70+: tensor-core prefill is the default (STRATA_Q4_TC_MIN_N=0 / STRATA_Q4_MOE_TC=0 turn it off)
#endif
    if (opt.tc_min_n < 0) opt.tc_min_n = kTcDefault ? env_int("STRATA_Q4_TC_MIN_N", 32) : 0;
    if (opt.tc_mode < 0) opt.tc_mode = env_int("STRATA_Q4_TC_MODE", 0);
#if defined(STRATA_USE_HIP)
    if (opt.moe_tc < 0) opt.moe_tc = env_int("STRATA_Q4_MOE_TC", 1);   // HIP: the WMMA grouped experts are on by default (gfx11 / gfx12, golden unchanged); STRATA_Q4_MOE_TC=0 turns them off
#else
    if (opt.moe_tc < 0) opt.moe_tc = env_int("STRATA_Q4_MOE_TC", kTcDefault);
#endif
    gpu::g_dense_tc_min_n = opt.tc_min_n;   // process-wide switch of the dense projections (q4_model.hpp gemv_dense): batches with N >= tc_min_n go to the tensor-core GEMM
    gpu::g_dense_tc_mode = opt.tc_mode;
    {   // STRATA_Q4_PF_I8 (0.2.27): prompt batches on the int8 tensor cores (CUDA sm_80+; the experts and the dense projections have their own overrides).  0 = off, 1 = two int8 activation slices, 2 = one.
        const auto slices = [](int v) { return v == 1 ? 2 : v == 2 ? 1 : 0; };
        int pf_default = 0;   // default ON for CUDA sm_80+ (0.2.27) and HIP gfx11 / gfx12 WMMA cards (faster on every card measured, golden in band); sm_70 / sm_75 / Pascal and RDNA2 and older stay as they were.  Kill switch: STRATA_Q4_PF_I8=0
#if !defined(STRATA_USE_HIP)
        {
            int maj = 0;
            if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, opt.device) == cudaSuccess && maj >= 8) pf_default = 1;
        }
#else
        {
            cudaDeviceProp dp{};
            if (cudaGetDeviceProperties(&dp, opt.device) == cudaSuccess && (std::strncmp(dp.gcnArchName, "gfx11", 5) == 0 || std::strncmp(dp.gcnArchName, "gfx12", 5) == 0)) pf_default = 1;
        }
#endif
        const int all = rcfg.pf_i8_all >= 0 ? rcfg.pf_i8_all : pf_default;
        gpu::g_pf_i8_moe = slices(rcfg.pf_i8_moe >= 0 ? rcfg.pf_i8_moe : all);
        gpu::g_pf_i8_dense = slices(rcfg.pf_i8_dense >= 0 ? rcfg.pf_i8_dense : all);
#if defined(STRATA_USE_HIP)
        if (gpu::g_pf_i8_dense > 0 && gpu::g_dense_tc_min_n == 0 && rcfg.pf_i8_trunk) gpu::g_dense_tc_min_n = d_wmma_min_n();
#endif
    }
    const Q4Cfg& c = model.cfg;
    if (!cu_ok(cudaSetDevice(opt.device), "cudaSetDevice", err)) return false;
    Impl& I = *p_;
    I.scratch_from_pool = global_pool().active();
    I.V = c.V;
    I.ple = ple;
    I.halo = halo_q4_mode(opt.device);   // 0 unless STRATA_HALO_Q4=1 on a real Strix Halo (gfx1151, 40 CUs, integrated)
    if (!cu_ok(cudaStreamCreateWithFlags(&I.s, cudaStreamNonBlocking), "stream", err)) return false;
    if (!cu_ok(cudaStreamCreateWithFlags(&I.s2, cudaStreamNonBlocking), "stream 2", err) || !cu_ok(cudaEventCreateWithFlags(&I.ev_fork, cudaEventDisableTiming), "event", err) ||
        !cu_ok(cudaEventCreateWithFlags(&I.ev_join, cudaEventDisableTiming), "event", err))
        return false;
    const size_t M = opt.max_tokens, D = c.D, HD = c.hcD();
    bool has_ple_early = false;
    for (const Layer& l : model.layers) has_ple_early = has_ple_early || l.ple.present;
    const bool has_emb_stage = (model.h_embed != nullptr || model.embed_disk.active());
    const size_t embrow_bytes_early = has_emb_stage ? (static_cast<size_t>(D / 256) * sk_bytes(model.embed.code ? model.embed.code : 8)) : 0;
    const bool use_alias = arch::scratch_alias_on();
    I.scratch_aliased = use_alias;
    auto al256 = [](size_t b) { return (b + 255u) & ~size_t(255u); };
    const size_t pe_early = static_cast<size_t>(c.ple_dim);
    const size_t lg_need_f = static_cast<size_t>(opt.logits_rows) * c.V;
    // F5: I.lg is 100% dead from forward() entry through L39 -> alias I.ple_emb (8M) + I.d_embrows (2.05M) inside I.lg (15.16M at logits_rows=16).
    const size_t emb_alias_bytes = use_alias
        ? ((has_ple_early ? al256(M * pe_early * sizeof(float)) : 0) + (has_emb_stage ? al256(M * embrow_bytes_early) : 0))
        : 0;
    const size_t lg_alloc_f = std::max(lg_need_f, (emb_alias_bytes + sizeof(float) - 1) / sizeof(float));
    bool ok = dalloc(&I.d_ids, M, "ids", err) && dalloc(&I.h, M * HD, "h", err) &&
              dalloc(&I.x, M * D, "x", err) && dalloc(&I.y, M * D, "y", err) && dalloc(&I.raw, M * c.hc, "raw", err) &&
              dalloc(&I.rw, M * c.top_k, "rw", err) && dalloc(&I.ridx, M * c.top_k, "ridx", err) && dalloc(&I.sg, M, "sg", err) &&
              dalloc(&I.lg, lg_alloc_f, "logits", err) && dalloc(&I.xlast, static_cast<size_t>(std::max(opt.logits_rows, 1)) * D, "xlast", err);
    if (!ok) return false;
    void* gw_ext_ptr = nullptr;
    size_t gw_ext_bytes = 0;
    void* dense_ext_ptr = nullptr;
    size_t dense_ext_bytes = 0;
    if (use_alias) {
        // F3: dedicated 16 MiB BF16 residual stream (F32 I.hn aliases scratch_union+64M inside HC view).
        if (!dalloc(&I.h_bf16, M * HD, "h_bf16", err)) return false;
        // F6: I.xr and I.y have strictly disjoint live ranges across every kernel/stream (HC Pass 1 vs Pass 4, mixers Step 1 vs Step 3, MoE pre-join vs merge).
        I.xr = I.y;
        // Unified single-stream transient scratch union slab (zero overlap across all phases & ConcurrentScope blocks):
        //   HC view [0..98M):     u [0..32) | rot [32..64) | hn_f32 [64..96) | t [96..97) | trot [97..98)
        //   PLE view [0..72M):    ple_val [0..8) | ple_key==ple_kn==ple_gv [8..40) | ple_embr [40..48) -> ple_qn==ple_gvn_pf [40..72)
        //   MoE view [0..97.5M):  ye==gu [0..64) | act [64..80) | sh_y [80..88) | sh_a [88..90) | shr [90..92) | rlog [92..93) | gw.act_slab/q8_buf [93..97.5)
        //   dense_ws[0] [98..108.5M): fixed high offset disjoint from HC/PLE/MoE & mixer Step 1 (<=48.25M) & Step 3 (<=74.25M)
        //   Mixers view [0..111.23M): GDN [0..108.5M) or QSA Attn [0..111.23M) (dense_ws dead during Step 2 recurrence/attn)
        //   MTP view [0..dense_ws_offset): handed to Q4Mtp::init via shared_transient_buf/bytes
        const size_t sz_gu  = al256(M * c.top_k * 2 * c.I_moe * sizeof(float));
        const size_t sz_act = al256(M * c.top_k * c.I_moe * sizeof(float));
        const size_t sz_ye  = al256(M * c.top_k * D * sizeof(float));
        const size_t sz_gu_ye = std::max(sz_gu, sz_ye);
        const size_t sz_pe = al256(M * pe_early * sizeof(float));
        const size_t sz_hd = al256(M * HD * sizeof(float));
        const size_t sz_d  = al256(M * D * sizeof(float));
        const size_t sz_t  = al256(M * c.hc_rank * sizeof(float));
        const size_t sz_sh = al256(M * c.I_shared * sizeof(float));
        const size_t sz_rl = al256(M * c.n_exp * sizeof(float));
        const size_t max_moe_x_early = std::max<size_t>(M * D, M * static_cast<size_t>(c.top_k) * static_cast<size_t>(c.I_moe));
        const size_t sz_gw_aq = al256(gpu::grouped_act_q8_bytes(max_moe_x_early));
        const size_t moe_body = sz_gu_ye + sz_act + sz_d + 2 * sz_sh + sz_rl + sz_gw_aq;
        const size_t hc_body  = 3 * sz_hd + 2 * sz_t;
        const size_t ple_body = has_ple_early ? (sz_d + sz_hd + std::max(sz_pe, sz_hd)) : 0;
        const size_t max_dense_x_early = std::max<size_t>(M * HD, std::max<size_t>(M * static_cast<size_t>(c.val_dim()), M * static_cast<size_t>(c.q_dim())));
        const size_t sz_dense_ws = al256(gpu::dense_ws_bytes(max_dense_x_early, 0));
        // Guarantee dense_ws_offset is strictly above HC, PLE, MoE, and mixer Step 1/Step 3 live prefixes!
        const size_t gdn_live_step3 = al256(M * c.conv_dim() * 4) + al256(M * c.val_dim() * 4) + 2 * al256(M * c.gdn_vheads * 4) +
                                      al256(M * c.val_dim() * 4) + al256(((M + 15u) / 16u) * c.gdn_vheads * 512u * 2u) + al256(M * c.val_dim() * 2u);
        const size_t attn_live_step3 = al256(M * 2 * c.q_dim() * 4) + 2 * al256(M * c.kv_dim() * 4) +
                                       al256(M * (c.ix_heads + 1) * c.ix_dim * 4) + al256(M * c.q_dim() * 4);
        const size_t dense_off = std::max(std::max(hc_body, moe_body), std::max(ple_body, std::max(gdn_live_step3, attn_live_step3)));
        const size_t mix_tot = mixers_transient_bytes(model, opt);
        const size_t union_bytes = std::max(dense_off + sz_dense_ws, mix_tot);
        if (!dalloc(&I.scratch_union, union_bytes, "scratch_union", err)) return false;
        I.scratch_union_bytes = union_bytes;
        I.dense_ws_offset = dense_off;
        // MoE view pointers
        uint8_t* pm = I.scratch_union;
        I.ye   = reinterpret_cast<float*>(pm);
        I.gu   = reinterpret_cast<float*>(pm); pm += sz_gu_ye;
        I.act  = reinterpret_cast<float*>(pm); pm += sz_act;
        I.sh_y = reinterpret_cast<float*>(pm); pm += sz_d;
        I.sh_a = reinterpret_cast<float*>(pm); pm += sz_sh;
        I.shr  = reinterpret_cast<float*>(pm); pm += sz_sh;
        I.rlog = reinterpret_cast<float*>(pm); pm += sz_rl;
        gw_ext_ptr = pm;
        gw_ext_bytes = sz_gw_aq;
        // HC view pointers
        uint8_t* ph = I.scratch_union;
        I.u    = reinterpret_cast<float*>(ph); ph += sz_hd;
        I.rot  = reinterpret_cast<float*>(ph); ph += sz_hd;
        I.hn   = reinterpret_cast<float*>(ph); ph += sz_hd;
        I.t    = reinterpret_cast<float*>(ph); ph += sz_t;
        I.trot = reinterpret_cast<float*>(ph);
        // PLE view pointers (in-place hc_norm & ple_gate)
        if (has_ple_early) {
            uint8_t* pp = I.scratch_union;
            I.ple_val    = reinterpret_cast<float*>(pp); pp += sz_d;
            I.ple_key    = reinterpret_cast<float*>(pp);
            I.ple_kn     = reinterpret_cast<float*>(pp);
            I.ple_gv     = reinterpret_cast<float*>(pp); pp += sz_hd;
            I.ple_embr   = reinterpret_cast<float*>(pp);
            I.ple_qn     = reinterpret_cast<float*>(pp);
            I.ple_gvn_pf = reinterpret_cast<float*>(pp);
        }
        // High-offset dense_ws[0] external slice
        dense_ext_ptr = I.scratch_union + dense_off;
        dense_ext_bytes = sz_dense_ws;
    } else {
        ok = dalloc(&I.hn, M * HD, "hn", err) && dalloc(&I.t, M * c.hc_rank, "t", err) && dalloc(&I.xr, M * D, "xr", err) &&
             dalloc(&I.rlog, M * c.n_exp, "rlog", err) && dalloc(&I.sh_a, M * c.I_shared, "sh_a", err) && dalloc(&I.sh_y, M * D, "sh_y", err) &&
             dalloc(&I.trot, M * c.hc_rank, "trot", err) && dalloc(&I.shr, M * c.I_shared, "shr", err) &&
             dalloc(&I.u, M * HD, "u", err) && dalloc(&I.rot, M * HD, "rot", err) &&
             dalloc(&I.gu, M * c.top_k * 2 * c.I_moe, "gu", err) && dalloc(&I.act, M * c.top_k * c.I_moe, "act", err) && dalloc(&I.ye, M * c.top_k * D, "ye", err);
        if (!ok) return false;
    }
    if (!cu_ok(cudaMemset(I.gu, 0, M * c.top_k * 2 * c.I_moe * sizeof(float)), "zero gu", err) ||
        !cu_ok(cudaMemset(I.act, 0, M * c.top_k * c.I_moe * sizeof(float)), "zero act", err))
        return false;
    if (model.h_embed || model.embed_disk.active()) {
        I.embrow_bytes = static_cast<size_t>(D / 256) * sk_bytes(model.embed.code ? model.embed.code : 8);
        std::vector<int> iota(M);
        for (size_t i = 0; i < M; ++i) iota[i] = static_cast<int>(i);
        bool stage_ok = false;
        if (global_pool().active()) {
            void* hs = global_pool().alloc(ArenaKind::HostControl, M * I.embrow_bytes, 256, "embed stage", err);
            I.h_embstage = static_cast<uint8_t*>(hs);
            I.embstage_from_pool = (hs != nullptr);
            stage_ok = (hs != nullptr);
        } else {
            stage_ok = cu_ok(cudaMallocHost(reinterpret_cast<void**>(&I.h_embstage), M * I.embrow_bytes), "embed stage", err);
            I.embstage_from_pool = false;
        }
        if (I.scratch_aliased) {
            // F5: d_embrows aliases I.lg after ple_emb (dead after f_embed, long before f_final writes I.lg).
            const size_t emb_off = has_ple_early ? al256(M * pe_early * sizeof(float)) : 0;
            I.d_embrows = reinterpret_cast<uint8_t*>(I.lg) + emb_off;
            ok = stage_ok && dalloc(&I.d_iota, M, "iota", err) && cu_ok(cudaMemcpy(I.d_iota, iota.data(), M * sizeof(int), cudaMemcpyHostToDevice), "iota H2D", err);
        } else {
            ok = stage_ok && dalloc(&I.d_embrows, M * I.embrow_bytes, "embed rows", err) &&
                 dalloc(&I.d_iota, M, "iota", err) && cu_ok(cudaMemcpy(I.d_iota, iota.data(), M * sizeof(int), cudaMemcpyHostToDevice), "iota H2D", err);
        }
        if (!ok) return false;
        if (model.embed_disk.active()) {
            bool pre_ok = false;
            if (global_pool().active()) {
                void* hs2 = global_pool().alloc(ArenaKind::HostControl, M * I.embrow_bytes, 256, "embed prefetch stage", err);
                I.h_embstage_pre = static_cast<uint8_t*>(hs2);
                I.embstage_pre_from_pool = (hs2 != nullptr);
                pre_ok = (hs2 != nullptr);
            } else {
                pre_ok = cu_ok(cudaMallocHost(reinterpret_cast<void**>(&I.h_embstage_pre), M * I.embrow_bytes), "embed prefetch stage", err);
                I.embstage_pre_from_pool = false;
            }
            if (!pre_ok) return false;
            I.emb_pre_ids.reserve(M);
            I.hint.reserve(M);
        }
    }
    bool has_ple = false;
    I.ple_layer = -1;
    I.ple_layer_count = 0;
    for (int il = 0; il < c.n_layers; ++il) {
        if (model.layers[il].ple.present) {
            has_ple = true;
            if (I.ple_layer < 0) I.ple_layer = il;
            ++I.ple_layer_count;
        }
    }
    I.has_ple = has_ple;
#if defined(STRATA_USE_HIP)
    if (rcfg.graphs_env >= 0) I.graphs = (rcfg.graphs_env == 1);
    else I.graphs = I.halo != 0 && rcfg.halo_graph;
#else
    I.graphs = (rcfg.graphs_env != 0);
#endif
    if (has_ple) {
        const size_t pe = static_cast<size_t>(c.ple_dim);
        if (I.scratch_aliased) {
            // F5: ple_emb aliases I.lg[0..sz_pe) (dead after L1 f_ple, long before f_final writes I.lg).
            // ple_embr..ple_gv & ple_gvn_pf (N>16) are aliased into I.scratch_union; dedicated ple_gvn only needs <=16 rows for verify commit!
            I.ple_emb = I.lg;
            const size_t gvn_rows = std::min<size_t>(M, 16);
            ok = dalloc(&I.ple_gvn, gvn_rows * HD, "ple_gvn", err) &&
                 dalloc(&I.ple_hist, HD * (c.ple_conv_k - 1) * c.ngram, "ple_hist", err) && dalloc(&I.ple_tmp, HD * (c.ple_conv_k - 1) * c.ngram, "ple_tmp", err) &&
                 dalloc(&I.ple_snap, HD * (c.ple_conv_k - 1) * c.ngram, "ple_snap", err);
        } else {
            ok = dalloc(&I.ple_emb, M * pe, "ple_emb", err) && dalloc(&I.ple_embr, M * pe, "ple_embr", err) && dalloc(&I.ple_key, M * HD, "ple_key", err) && dalloc(&I.ple_kn, M * HD, "ple_kn", err) && dalloc(&I.ple_qn, M * HD, "ple_qn", err) &&
                 dalloc(&I.ple_val, M * D, "ple_val", err) && dalloc(&I.ple_gv, M * HD, "ple_gv", err) && dalloc(&I.ple_gvn, M * HD, "ple_gvn", err) &&
                 dalloc(&I.ple_hist, HD * (c.ple_conv_k - 1) * c.ngram, "ple_hist", err) && dalloc(&I.ple_tmp, HD * (c.ple_conv_k - 1) * c.ngram, "ple_tmp", err) &&
                 dalloc(&I.ple_snap, HD * (c.ple_conv_k - 1) * c.ngram, "ple_snap", err);
        }
        if (!ok) return false;
        I.ple_host.resize(M * pe);
        I.pre_host.resize(M * pe);
        I.ple_rows.resize(M * c.ngram_heads * (c.ngram - 1));
        I.pre_rows.resize(I.ple_rows.size());
        I.hint.reserve(M);
        I.pre_ids.reserve(M);
#if defined(STRATA_Q4_PLE_BATCH_BUILD)
        if (I.ple && I.ple->is_iq4nl() && I.ple->row_bytes() > 0) {
            const size_t raw_bytes = static_cast<size_t>(16) * static_cast<size_t>(c.ngram_heads) * static_cast<size_t>(c.ngram - 1) * I.ple->row_bytes();
            I.ple_raw_host.resize(raw_bytes);
            if (!dalloc(&I.d_ple_raw, raw_bytes, "ple raw", err)) return false;
        }
#endif
        I.hash.init(c.ngram, c.ngram_heads, c.ngram_vocab_base, c.V, c.ngram_seed, 0, c.eos_id);
    }
    if (!dalloc(&I.d_argmax, static_cast<size_t>(std::max(opt.logits_rows, 16)), "argmax", err) || !dalloc(&I.d_keep, 8, "keep", err) || !dalloc(&I.d_p0, 8, "p0", err)) return false;
    if (m_->lm_head_cs_ready() && gpu::lm_head_cs_enabled()) {
        if (!gpu::lm_head_cs_alloc(I.cs_ws, c.V, err)) return false;
    }
    // Pooled Tree16 metadata (1.28 KiB) + winning-slot/bonus buffers + 5 KiB ridx readback for ExpertCostModel TierC
    {
        const size_t ridx_bytes = static_cast<size_t>(16) * static_cast<size_t>(c.n_layers) * static_cast<size_t>(c.top_k);
        if (!dalloc(&I.d_tree_meta, 1, "tree16 meta", err) ||
            !dalloc(&I.d_win_slots, 16, "tree16 win_slots", err) ||
            !dalloc(&I.d_bonus_tok, 4, "tree16 bonus_tok", err) ||
            !dalloc(&I.d_win_ridx, ridx_bytes, "win ridx u8", err) ||
            !dalloc(&I.d_commit_ridx, ridx_bytes, "commit ridx u8", err)) return false;
        if (global_pool().active()) {
            void* hm = global_pool().alloc(ArenaKind::HostControl, sizeof(Impl::Tree16MetaPod), 64, "tree16 meta host", err);
            void* hr = global_pool().alloc(ArenaKind::HostControl, ridx_bytes, 64, "commit ridx host", err);
            if (!hm || !hr) return false;
            I.h_tree_meta = static_cast<Impl::Tree16MetaPod*>(hm);
            I.h_tree_meta_from_pool = true;
            I.h_commit_ridx = static_cast<uint8_t*>(hr);
            I.h_commit_ridx_from_pool = true;
        } else {
            if (!cu_ok(cudaMallocHost(reinterpret_cast<void**>(&I.h_tree_meta), sizeof(Impl::Tree16MetaPod)), "tree16 meta host", err) ||
                !cu_ok(cudaMallocHost(reinterpret_cast<void**>(&I.h_commit_ridx), ridx_bytes), "commit ridx host", err))
                return false;
            I.h_tree_meta_from_pool = false;
            I.h_commit_ridx_from_pool = false;
        }
        std::memset(I.h_tree_meta, 0, sizeof(Impl::Tree16MetaPod));
        std::memset(I.h_commit_ridx, 0, ridx_bytes);
        I.spec_ids.clear();
        I.hint.reserve(M);
        I.pre_ids.reserve(M);
        I.emb_pre_ids.reserve(M);
    }
    if (I.halo) {
        if (!dalloc(&I.d_fin, 8, "halo finite flag", err)) return false;
        // fast form: Q8_1 activations for the per-pair routed experts of 1..16 tokens (decode and verify windows); STRATA_HALO_Q4_ACTQ8=0 keeps them float
        if (I.halo == 2 && halo_q4_env_sub("STRATA_HALO_Q4_ACTQ8", true)) {
            const int qm = static_cast<int>(std::min<size_t>(M, 16));
            if (!dalloc(&I.moe.q8x, static_cast<size_t>(qm) * (D / 64), "halo q8 x", err) || !dalloc(&I.moe.q8a, static_cast<size_t>(qm) * c.top_k * (c.I_moe / 64), "halo q8 act", err)) return false;
            I.moe.q8_max = qm;
        }
        if (I.halo == 2) {
            const bool dq8 = halo_q4_env_sub("STRATA_HALO_Q4_DENSE_Q8", true);
            const bool s6q8 = halo_q4_env_sub("STRATA_HALO_Q4_S6_Q8", true);
            if (dq8 || s6q8) gpu::halo_dense_q8_init(16, std::max<int>(c.hcD(), 8192));
            g_halo_dense_q8 = dq8 && gpu::halo_dense_q8_ready();
            g_halo_s6_q8 = s6q8 && gpu::halo_dense_q8_ready();
        }
        if (I.halo == 2 && has_ple && model.ple_seed_rows > 0) {
            const size_t nh = M * static_cast<size_t>(c.ngram_heads) * static_cast<size_t>(c.ngram - 1);
            if (!dalloc(&I.d_ple_seed_idx, nh, "halo ple seed idx", err)) return false;
            I.h_ple_seed_idx.resize(nh);
        }
    }
    if (!gpu::moe_init(opt.device)) { err = "moe_init failed"; return false; }
    if (!dalloc(&I.moe.ctr, 32, "moe ctr", err)) return false;
    cudaMemset(I.moe.ctr, 0, 32 * sizeof(int));
    const size_t rctr_n = I.halo ? 256 : 32;
    if (!dalloc(&I.rctr, rctr_n, "router ctr", err)) return false;
    cudaMemset(I.rctr, 0, rctr_n * sizeof(unsigned int));
#ifdef Q4_MOE_HAS_DENSE_RESERVE
    const size_t max_dense_x = std::max<size_t>(M * HD, std::max<size_t>(M * static_cast<size_t>(c.val_dim()), M * static_cast<size_t>(c.q_dim())));
    const bool one_stream_init = (I.halo != 0 && rcfg.halo_graph) || rcfg.one_stream;
    if (!gpu::dense_reserve(max_dense_x, 0, one_stream_init ? 1 : (I.s2 ? 2 : 1), dense_ext_ptr, dense_ext_bytes)) { err = "dense_reserve failed"; return false; }
    const size_t max_moe_x = std::max<size_t>(M * D, M * static_cast<size_t>(c.top_k) * static_cast<size_t>(c.I_moe));
    if (!gpu::grouped_alloc(I.moe.gw, static_cast<int>(M) * c.top_k, c.n_exp, max_moe_x, gw_ext_ptr, gw_ext_bytes)) { err = "grouped_alloc failed"; return false; }
#else
    if (!gpu::grouped_alloc(I.moe.gw, static_cast<int>(M) * c.top_k, c.n_exp)) { err = "grouped_alloc failed"; return false; }
#endif
    if (const char* gm = std::getenv("STRATA_Q4_D_GRP")) opt.moe_tc_min_n = std::atoi(gm);   // routed experts of windows with at least this many tokens: the grouped kernels (each selected expert read once for all its tokens); default 16
    if (opt.moe_tc_min_tokens < 0) opt.moe_tc_min_tokens = env_int("STRATA_Q4_MOE_TC_MIN_N", 9);
    if (opt.moe_tc_mode < 0) opt.moe_tc_mode = env_int("STRATA_Q4_MOE_TC_MODE", 0);
    I.moe.tc_min_n = opt.moe_tc_min_tokens;
    I.moe.tc_mode = opt.moe_tc_mode;
    I.moe.tc = opt.moe_tc > 0 && gpu::grouped_tc_available(opt.device);   // the expert codes are read per call (the experts may be loaded after init)
    I.mix = make_mixers();
    if (!I.mix || !I.mix->init(model, opt, err, I.scratch_aliased ? I.scratch_union : nullptr, I.scratch_aliased ? I.scratch_union_bytes : 0, I.s)) {
        if (err.empty()) err = "the token mixers failed to initialise";
        return false;
    }
    I.nslots = std::max(1, I.mix->slots());
    I.cur = 0;
    I.slots.assign(I.nslots, {});
    for (int k = 0; k < I.nslots; ++k) I.slots[k].xlast.assign(static_cast<size_t>(c.D), 0.0f);
    for (int k = 1; k < I.nslots; ++k)
        if (I.ple_hist && !dalloc(&I.slots[k].hist, HD * (c.ple_conv_k - 1) * c.ngram, "ple_hist (slot)", err)) return false;
    I.slots[0].hist = I.ple_hist;
    if (I.nslots > 1 && opt.logits_rows < I.nslots) {
        err = "--parallel: logits_rows (" + std::to_string(opt.logits_rows) + ") < slots (" + std::to_string(I.nslots) + ")";
        return false;
    }
    for (int k = 0; k < I.nslots; ++k) {   // every slot starts empty
        select_slot(k);
        reset();
    }
    select_slot(0);
    if (!I.snap_buf.init_fixed(kSnapChunkBytes, err)) return false;
    return true;
}

int Q4Engine::slots() const { return p_ ? p_->nslots : 1; }
size_t Q4Engine::state_bytes() const { return p_ && p_->mix ? p_->mix->state_bytes() : 0; }
int Q4Engine::slot() const { return p_ ? p_->cur : 0; }
int Q4Engine::slot_pos(int k) const { return !p_ || k < 0 || k >= p_->nslots ? 0 : (k == p_->cur ? pos_ : p_->slots[k].pos); }

// the engine's per-sequence values (position, PLE context, PLE conv history, decode graphs) follow the slot; the mixers switch their state
bool Q4Engine::select_slot(int k) {
    Impl& I = *p_;
    if (k < 0 || k >= I.nslots) return false;
    if (k == I.cur) return true;
    if (I.spec_open) return false;   // a speculative window belongs to its slot until it is committed
    Impl::SlotSt& a = I.slots[I.cur];
    a.pos = pos_;
    a.ctx[0] = I.ple_ctx[0];
    a.ctx[1] = I.ple_ctx[1];
    a.hist = I.ple_hist;
    I.cur = k;
    const Impl::SlotSt& b = I.slots[k];
    pos_ = b.pos;
    I.ple_ctx[0] = b.ctx[0];
    I.ple_ctx[1] = b.ctx[1];
    I.ple_hist = b.hist;
    I.mix->set_slot(k);
    I.gdn_pos_dirty = true;   // the new slot's GDN host trackers are re-synced before its next graph decode
    I.pre_valid = false;
    I.emb_pre_valid = false;
    I.hint.clear();
    return true;
}

void Q4Engine::destroy() {
    if (!p_) return;
    Impl& I = *p_;
    if (g_ple_calls > 0 && std::getenv("STRATA_Q4_TIMING")) { std::fprintf(stderr, "q4lite timing: PLE gather (host) %.1f us per single-token forward over %ld calls\n", 1000.0 * g_ple_ms / g_ple_calls, g_ple_calls); g_ple_calls = 0; g_ple_ms = 0; }
    for (cudaGraphExec_t g : I.gexec) if (g) cudaGraphExecDestroy(g);
    I.gexec.clear();
    for (auto& bk : I.gexec_buckets) for (cudaGraphExec_t g : bk.segs) if (g) cudaGraphExecDestroy(g);
    I.gexec_buckets.clear();
    for (auto& bg : I.batch_graphs) {
        if (bg.pre_exec) cudaGraphExecDestroy(bg.pre_exec);
        if (bg.post_exec) cudaGraphExecDestroy(bg.post_exec);
    }
    I.batch_graphs.clear();
    for (size_t k = 1; k < I.slots.size(); ++k) {
        for (cudaGraphExec_t g : I.slots[k].gexec) if (g) cudaGraphExecDestroy(g);
        I.slots[k].gexec.clear();
        for (auto& bk : I.slots[k].gexec_buckets) for (cudaGraphExec_t g : bk.segs) if (g) cudaGraphExecDestroy(g);
        I.slots[k].gexec_buckets.clear();
        if (I.slots[k].hist && I.slots[k].hist != I.ple_hist) dfree_scratch(I.slots[k].hist, I.scratch_from_pool);
    }
    I.slots.clear();
    I.snap_buf.release();
    I.nslots = 1;
    I.cur = 0;
    I.destroy_window_graphs();
    I.ple_raw_host.clear();
    I.ple_layer = -1;
    I.ple_layer_count = 0;
    const bool fp_pool = I.scratch_from_pool;
    if (I.d_tree_meta) { dfree_scratch(I.d_tree_meta, fp_pool); I.d_tree_meta = nullptr; }
    if (I.d_win_slots) { dfree_scratch(I.d_win_slots, fp_pool); I.d_win_slots = nullptr; }
    if (I.d_bonus_tok) { dfree_scratch(I.d_bonus_tok, fp_pool); I.d_bonus_tok = nullptr; }
    if (I.d_win_ridx) { dfree_scratch(I.d_win_ridx, fp_pool); I.d_win_ridx = nullptr; }
    if (I.d_commit_ridx) { dfree_scratch(I.d_commit_ridx, fp_pool); I.d_commit_ridx = nullptr; }
    if (I.h_tree_meta) {
        if (I.h_tree_meta_from_pool) { if (global_pool().active()) global_pool().free_slice(ArenaKind::HostControl, I.h_tree_meta); }
        else cudaFreeHost(I.h_tree_meta);
        I.h_tree_meta = nullptr;
        I.h_tree_meta_from_pool = false;
    }
    if (I.h_commit_ridx) {
        if (I.h_commit_ridx_from_pool) { if (global_pool().active()) global_pool().free_slice(ArenaKind::HostControl, I.h_commit_ridx); }
        else cudaFreeHost(I.h_commit_ridx);
        I.h_commit_ridx = nullptr;
        I.h_commit_ridx_from_pool = false;
    }
    if (I.d_ple_raw) { dfree_scratch(I.d_ple_raw, fp_pool); I.d_ple_raw = nullptr; }
    if (I.d_keep) { dfree_scratch(I.d_keep, fp_pool); I.d_keep = nullptr; }
    if (I.d_p0) { dfree_scratch(I.d_p0, fp_pool); I.d_p0 = nullptr; }
    I.graph_ready = false;
    if (I.mix) { I.mix->destroy(); I.mix.reset(); }
    gpu::grouped_free(I.moe.gw);
    gpu::dense_release();
    if (I.moe.ctr) { dfree_scratch(I.moe.ctr, fp_pool); I.moe.ctr = nullptr; }
    if (I.moe.q8x) { dfree_scratch(I.moe.q8x, fp_pool); I.moe.q8x = nullptr; }
    if (I.moe.q8a) { dfree_scratch(I.moe.q8a, fp_pool); I.moe.q8a = nullptr; }
    I.moe.q8_max = 0;
    I.moe.layer_codes_n = 0;
    I.h_mrope.clear();
    if (I.d_fin) { dfree_scratch(I.d_fin, fp_pool); I.d_fin = nullptr; }
    if (I.d_ple_seed_idx) { dfree_scratch(I.d_ple_seed_idx, fp_pool); I.d_ple_seed_idx = nullptr; }
    I.h_ple_seed_idx.clear();
    if (I.halo == 2) {
        g_halo_dense_q8 = false;
        g_halo_s6_q8 = false;
        gpu::halo_dense_q8_free();
    }
    I.halo = 0;
    if (I.rctr) { dfree_scratch(I.rctr, fp_pool); I.rctr = nullptr; }
    if (I.scratch_aliased) {
        I.hn = I.t = I.trot = I.xr = I.sh_y = I.sh_a = I.shr = I.rlog = nullptr;
        I.u = I.rot = I.gu = I.act = I.ye = nullptr;
        I.ple_emb = I.ple_embr = I.ple_key = I.ple_kn = I.ple_qn = I.ple_val = I.ple_gv = I.ple_gvn_pf = nullptr;
        I.d_embrows = nullptr;
        if (I.h_bf16) { dfree_scratch(I.h_bf16, fp_pool); I.h_bf16 = nullptr; }
        if (I.scratch_union) { dfree_scratch(I.scratch_union, fp_pool); I.scratch_union = nullptr; }
        I.scratch_union_bytes = 0;
        I.dense_ws_offset = 0;
        I.scratch_aliased = false;
    }
    float** fp[] = {&I.h, &I.hn, &I.u, &I.x, &I.y, &I.t, &I.raw, &I.xr, &I.rlog, &I.rw, &I.sh_a, &I.sh_y, &I.sg, &I.gu, &I.act, &I.ye, &I.ple_emb, &I.ple_key, &I.ple_kn, &I.ple_qn, &I.ple_val,
                    &I.ple_gv, &I.ple_gvn, &I.ple_hist, &I.ple_tmp, &I.lg, &I.xlast, &I.rot, &I.trot, &I.shr, &I.ple_embr, &I.ple_snap};
    for (float** p : fp) if (*p) { dfree_scratch(*p, fp_pool); *p = nullptr; }
    if (I.d_ids) { dfree_scratch(I.d_ids, fp_pool); I.d_ids = nullptr; }
    if (I.d_embrows) { dfree_scratch(I.d_embrows, fp_pool); I.d_embrows = nullptr; }
    if (I.d_mrope) { strata::kernels::mrope_table_set(nullptr); dfree_scratch(I.d_mrope, I.mrope_from_pool); I.d_mrope = nullptr; I.mrope_from_pool = false; }
    if (I.d_iota) { dfree_scratch(I.d_iota, fp_pool); I.d_iota = nullptr; }
    if (I.h_embstage) {
        if (I.embstage_from_pool) { if (global_pool().active()) global_pool().free_slice(ArenaKind::HostControl, I.h_embstage); }
        else cudaFreeHost(I.h_embstage);
        I.h_embstage = nullptr;
        I.embstage_from_pool = false;
    }
    if (I.h_embstage_pre) {
        if (I.embstage_pre_from_pool) { if (global_pool().active()) global_pool().free_slice(ArenaKind::HostControl, I.h_embstage_pre); }
        else cudaFreeHost(I.h_embstage_pre);
        I.h_embstage_pre = nullptr;
        I.embstage_pre_from_pool = false;
    }
    I.emb_pre_valid = false;
    I.emb_pre_ids.clear();
    if (I.d_argmax) { dfree_scratch(I.d_argmax, fp_pool); I.d_argmax = nullptr; }
    gpu::lm_head_cs_free(I.cs_ws);
    I.cs_topk = 0;
    I.cs_seed_ids = nullptr;
    I.cs_seed_n = 0;
    I.ext_s1_val = nullptr;
    I.ext_s1_idx = nullptr;
    I.ext_s1_topk = 0;
    I.last_lm_head_fused = false;
    I.spec_open = false;
    if (I.ridx) { dfree_scratch(I.ridx, fp_pool); I.ridx = nullptr; }
    I.scratch_from_pool = false;
    if (I.s) { cudaStreamDestroy(I.s); I.s = nullptr; }
    if (I.s2) { cudaStreamDestroy(I.s2); I.s2 = nullptr; }
    if (I.ev_fork) { cudaEventDestroy(I.ev_fork); I.ev_fork = nullptr; }
    if (I.ev_join) { cudaEventDestroy(I.ev_join); I.ev_join = nullptr; }
    m_ = nullptr;
}

void Q4Engine::set_graphs(bool on) { if (p_) p_->graphs = on && p_->graphs; }

void Q4Engine::reset() {
    Impl& I = *p_;
    pos_ = 0;
    I.ple_ctx[0] = I.ple_ctx[1] = m_ ? m_->cfg.eos_id : 248044;
    I.pre_valid = false;
    I.emb_pre_valid = false;
    I.hint.clear();
    if (I.cur >= 0 && I.cur < static_cast<int>(I.slots.size())) {
        I.slots[I.cur].has_xlast = false;
        I.slots[I.cur].prefix_hash = kFnv1aOffsetBasis;
        I.slots[I.cur].has_gdn_pos = false;
        I.slots[I.cur].gdn_pos = 0;
    }
    if (I.ple_hist) cudaMemsetAsync(I.ple_hist, 0, sizeof(float) * m_->cfg.hcD() * (m_->cfg.ple_conv_k - 1) * m_->cfg.ngram, I.s);
    // Drain async work (e.g. spec_commit_keep / spec_commit_tree_dev) on I.s before stream-0 mixer state reset.
    cudaStreamSynchronize(I.s);
    if (I.mix) { if (I.nslots > 1) I.mix->reset_slot(I.cur); else I.mix->reset(); }   // with batch slots: the current slot only
    cudaStreamSynchronize(I.s);
}

bool Q4Engine::mm_enabled() const { return p_ && p_->d_mrope != nullptr; }

bool Q4Engine::enable_mm(std::string& err) {
    if (!p_ || !m_) { err = "enable_mm: engine not initialised"; return false; }
    Impl& I = *p_;
    if (I.d_mrope) return true;
    if (!cu_ok(cudaSetDevice(opt.device), "cudaSetDevice", err)) return false;
    const size_t n = static_cast<size_t>(opt.max_ctx) * 3;
    I.h_mrope.resize(n);
    I.mrope_from_pool = global_pool().active();
    if (!dalloc(&I.d_mrope, n, "mrope table", err)) { I.d_mrope = nullptr; I.mrope_from_pool = false; return false; }
    if (!set_mm_positions(nullptr, 0, err)) { dfree_scratch(I.d_mrope, I.mrope_from_pool); I.d_mrope = nullptr; I.mrope_from_pool = false; return false; }
    strata::kernels::mrope_table_set(I.d_mrope);
    return true;
}

bool Q4Engine::set_mm_positions(const int32_t* tab, int cells, std::string& err) {
    if (!p_ || !p_->d_mrope) { err = "pictures are not enabled"; return false; }
    Impl& I = *p_;
    const int total = opt.max_ctx;
    if (cells < 0 || cells > total) { err = "set_mm_positions: too many cells"; return false; }
    const size_t n = static_cast<size_t>(total) * 3;
    if (I.h_mrope.size() < n) I.h_mrope.resize(n);
    int32_t* h = I.h_mrope.data();
    for (int c = 0; c < total; ++c) {
        for (int a = 0; a < 3; ++a) h[static_cast<size_t>(c) * 3 + a] = (tab && c < cells) ? tab[static_cast<size_t>(c) * 3 + a] : c;   // cells past the table: text (identity)
    }
    if (!cu_ok(cudaStreamSynchronize(I.s), "mrope sync", err)) return false;
    return cu_ok(cudaMemcpy(I.d_mrope, h, n * sizeof(int32_t), cudaMemcpyHostToDevice), "mrope upload", err);
}

void Q4Engine::set_embd_rows(const float* const* rows) { if (p_) p_->embd_rows = rows; }

void Q4Engine::hint_next(const int* ids, int n) {
    if (!p_) return;
    if (ids && n > 0) p_->hint.assign(ids, ids + n);
    else p_->hint.clear();
}

std::string Q4Engine::profile_report(bool reset) {
    std::string r;
    double tot = 0;
    for (auto& kv : prof_ms_) tot += kv.second;
    char b[160];
    for (auto& kv : prof_ms_) {
        std::snprintf(b, sizeof b, "  %-18s %8.3f ms/call  %5.1f %%\n", kv.first.c_str(), kv.second / std::max(1, prof_calls_), tot > 0 ? 100.0 * kv.second / tot : 0.0);
        r += b;
    }
    std::snprintf(b, sizeof b, "  total %.3f ms/call over %d calls\n", tot / std::max(1, prof_calls_), prof_calls_);
    r += b;
    if (reset) { prof_ms_.clear(); prof_calls_ = 0; }
    return r;
}

bool Q4Engine::last_streams(std::vector<float>& out, int rows, std::string& err) {
    const size_t HD = m_->cfg.hcD();
    out.resize(static_cast<size_t>(rows) * HD);
    return cu_ok(cudaMemcpy(out.data(), p_->h, out.size() * sizeof(float), cudaMemcpyDeviceToHost), "streams D2H", err);
}

bool Q4Engine::forward(const int* ids, int N, int n_logits, std::vector<float>* logits, std::string& err, int* argmax_out) {
    Impl& I = *p_;
    const Q4Cfg& c = m_->cfg;
    I.last_lm_head_fused = false;
    if (N < 1 || N > opt.max_tokens) { err = "forward: N must be 1.." + std::to_string(opt.max_tokens); return false; }
    if (!I.batch && !I.win_precapture_only && pos_ + N > opt.max_ctx) { err = "forward: context full (" + std::to_string(opt.max_ctx) + ")"; return false; }   // (a batched step checks every slot's position in forward_batch / forward_segments)
    if (n_logits > N || n_logits > opt.logits_rows) { err = "forward: n_logits too large"; return false; }
    const auto t0 = std::chrono::steady_clock::now();
    const int D = c.D, HD = c.hcD();
    cudaStream_t s = I.s;
    cap_.clear();
    auto capture = [&](int il, const char* tag, const float* d, int width) {
        if (!opt.capture) return;
        cudaStreamSynchronize(s);
        std::vector<float> v(static_cast<size_t>(N) * width);
        cudaMemcpy(v.data(), d, v.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cap_["L" + std::to_string(il) + "." + tag] = std::move(v);
    };
    auto tprev = std::chrono::steady_clock::now();
    auto sec = [&](const char* name) {
        if (!opt.profile) return;
        cudaStreamSynchronize(s);
        const auto t = std::chrono::steady_clock::now();
        prof_ms_[name] += std::chrono::duration<double, std::milli>(t - tprev).count();
        tprev = std::chrono::steady_clock::now();
    };
    if (!I.win_precapture_only) ++prof_calls_;
    if (!m_->embed.p && !m_->h_embed && !m_->embed_disk.active()) { err = "embed_tokens is neither on the device, host, nor disk"; return false; }
    bool emb_async_pending = false;
    struct EmbAsyncCleanup {
        EmbedDiskStore* store;
        bool& pending;
        ~EmbAsyncCleanup() {
            if (pending && store) { std::string drop_err; (void) store->gather_rows_wait(drop_err); pending = false; }
        }
    } emb_async_cleanup{&m_->embed_disk, emb_async_pending};
    if (ids != nullptr) {
        if (!cu_ok(cudaMemcpyAsync(I.d_ids, ids, N * sizeof(int), cudaMemcpyHostToDevice, s), "ids H2D", err)) return false;
        if (!m_->embed.p) {   // host- or disk-resident embedding table: gather the rows of the N tokens
            if (m_->embed_disk.active()) {
                const bool emb_hit = I.emb_pre_valid && I.h_embstage_pre &&
                                     static_cast<int>(I.emb_pre_ids.size()) == N &&
                                     std::equal(I.emb_pre_ids.begin(), I.emb_pre_ids.end(), ids);
                I.emb_pre_valid = false;
                if (emb_hit) {
                    std::swap(I.h_embstage, I.h_embstage_pre);
                    std::swap(I.embstage_from_pool, I.embstage_pre_from_pool);
                    if (!cu_ok(cudaMemcpyAsync(I.d_embrows, I.h_embstage, static_cast<size_t>(N) * I.embrow_bytes, cudaMemcpyHostToDevice, s), "embed rows H2D", err)) return false;
                } else if (N >= 16 && I.ple && I.has_ple && !I.pre_valid && !opt.profile && !I.win_req && !I.batch && !I.seg) {
                    // Overlap chunk-0 embed_tokens O_DIRECT gather concurrently with PLE gather below.
                    if (!m_->embed_disk.gather_rows_async(ids, N, I.h_embstage, err)) return false;
                    emb_async_pending = true;
                } else {
                    if (!m_->embed_disk.gather_rows(ids, N, I.h_embstage, err)) return false;
                    if (!cu_ok(cudaMemcpyAsync(I.d_embrows, I.h_embstage, static_cast<size_t>(N) * I.embrow_bytes, cudaMemcpyHostToDevice, s), "embed rows H2D", err)) return false;
                }
            } else {
                for (int i = 0; i < N; ++i) {
                    if (ids[i] < 0 || ids[i] >= c.V) { err = "forward: token id out of range"; return false; }
                    std::memcpy(I.h_embstage + static_cast<size_t>(i) * I.embrow_bytes, m_->h_embed + static_cast<size_t>(ids[i]) * I.embrow_bytes, I.embrow_bytes);
                }
                if (!cu_ok(cudaMemcpyAsync(I.d_embrows, I.h_embstage, static_cast<size_t>(N) * I.embrow_bytes, cudaMemcpyHostToDevice, s), "embed rows H2D", err)) return false;
            }
        }
    }

    const float* const* embd_in = I.embd_rows;   // pictures: consumed by this call (set_embd_rows)
    I.embd_rows = nullptr;
    bool embd_fail = false;
    if (embd_in) {
        bool any = false;
        for (int i = 0; i < N && !any; ++i) any = embd_in[i] != nullptr;
        if (!any) embd_in = nullptr;
    }
    // ---- the pieces of a forward pass: every one is plain kernel launches (no host work, no sync), so a run of them can be captured into a graph
    const auto& rcfg = Q4RuntimeConfig::get();
    const bool no_fuse = rcfg.no_fuse;
    auto f_embed = [&](cudaStream_t st) {
        if (!embd_in && !opt.capture && !no_fuse && m_->embed.code == 8 && (D & 255) == 0) {
            if (m_->embed.p) gpu::embed_fwht_hc_s8k(m_->embed.p, D, I.d_ids, N, c.hc, I.h, st);
            else gpu::embed_fwht_hc_s8k(I.d_embrows, D, I.d_iota, N, c.hc, I.h, st);
            return;
        }
        if (m_->embed.p) L::embed_s8k(m_->embed.p, D, I.d_ids, N, I.x, st);
        else L::embed_s8k(I.d_embrows, D, I.d_iota, N, I.x, st);
        L::fwht128(I.x, I.xr, N, D, st);   // the embedding rows are stored in the FWHT-128 domain
        if (embd_in) {   // pictures: the encoder's rows are in the true domain already: they replace the rotated rows (eager path only: the decode graphs never see this)
            for (int i = 0; i < N;) {
                if (!embd_in[i]) { ++i; continue; }
                int j = i + 1;
                while (j < N && embd_in[j] == embd_in[j - 1] + D) ++j;   // consecutive rows of one picture are one copy
                if (cudaMemcpyAsync(I.xr + static_cast<size_t>(i) * D, embd_in[i], static_cast<size_t>(j - i) * D * sizeof(float), cudaMemcpyHostToDevice, st) != cudaSuccess) embd_fail = true;
                i = j;
            }
        }
        gpu::hc_repeat(I.xr, N, c.hc, D, I.h, st);
    };
    // hyper-connection read: h -> x (the mixed input of the sub-layer) and raw (the inject weights); optionally xr = fwht128(x)
    auto f_hc_read = [&](const HcWeights& hw, bool want_xr, cudaStream_t st) {
        const bool halo_hc_pf = rcfg.halo_hc_pf;
        static const bool halo_hc_q8 = halo_q4_env_sub("STRATA_HALO_Q4_HC_Q8", true);
        const bool hc_t16 = (hw.down.p != nullptr && hw.up.p != nullptr &&
                             hw.down.code == ling32::kCodeS8KT16 && hw.up.code == ling32::kCodeS8KT16);
        bool xr_fused = false;
        if (I.halo == 2 && !no_fuse && halo_hc_pf && N >= d_wmma_min_n() && hc_t16 &&
            gpu::hc_read_prefill_halo(I.h, hw.norm, hw.down.p, hw.up.p, hw.inject, c.hc, D, c.hc_rank, c.eps, N, I.rot, I.u, I.t, I.trot, I.raw, I.x, st, want_xr ? I.xr : nullptr)) {
            xr_fused = want_xr;
        } else if (I.halo && !no_fuse && hc_t16 && gpu::hc_fused_ok_halo(c.hc, D, c.hc_rank, HD, N) &&
            (N <= 64 || I.win_mode || (I.batch && !I.seg))) {
            if (I.halo == 2 && halo_hc_q8)
                gpu::hc_read_fused_fn_q8(I.h, hw.norm, hw.down.p, hw.up.p, hw.inject, c.hc, D, c.hc_rank, c.eps, N, I.hn, I.rot, I.t, I.raw, I.x, st);
            else
                gpu::hc_read_fused_fn_halo(I.h, hw.norm, hw.down.p, hw.up.p, hw.inject, c.hc, D, c.hc_rank, c.eps, N, I.hn, I.rot, I.t, I.raw, I.x, st);
        } else {
            gpu::hc_norm(I.h, hw.norm, N, c.hc, D, c.eps, I.hn, st);
            L::fwht128(I.hn, I.rot, N, HD, st);
            gemv_dense(hw.down, I.rot, N, I.t, c.hc_rank, st);
            gpu::hc_down_act(I.t, N, c.hc_rank, c.hc, st);
            L::fwht128(I.t, I.trot, N, c.hc_rank, st);
            gemv_dense(hw.up, I.trot, N, I.u, HD, st);
            gpu::hc_mix(I.u, I.hn, N, c.hc, D, I.x, st);
            if (hw.inject) L::gemv_f32(hw.inject, c.hc, HD, I.rot, N, I.raw, st);
        }
        if (want_xr && !xr_fused) L::fwht128(I.x, I.xr, N, D, st);
    };
    auto f_inject = [&](cudaStream_t st) { gpu::hc_inject(I.h, I.y, I.raw, N, c.hc, D, st); };
    auto f_inject_hc_read = [&](const HcWeights& hw, bool want_xr, cudaStream_t st) {
#ifdef Q4_HC_HAS_FUSED_INJECT_READ
        const bool halo_hc_pf = rcfg.halo_hc_pf;
        static const bool halo_hc_q8 = halo_q4_env_sub("STRATA_HALO_Q4_HC_Q8", true);
        const bool hc_t16 = (hw.down.p != nullptr && hw.up.p != nullptr &&
                             hw.down.code == ling32::kCodeS8KT16 && hw.up.code == ling32::kCodeS8KT16);
        if (I.halo == 2 && !no_fuse && halo_hc_pf && N >= d_wmma_min_n() && hc_t16 &&
            gpu::hc_inject_read_prefill_halo(I.h, I.y, I.raw, hw.norm, hw.down.p, hw.up.p, hw.inject, c.hc, D, c.hc_rank, c.eps, N, I.rot, I.u, I.t, I.trot, I.raw, I.x, st, want_xr ? I.xr : nullptr)) {
            return;
        }
        if (I.halo && !no_fuse && hc_t16 && gpu::hc_fused_ok_halo(c.hc, D, c.hc_rank, HD, N) &&
            (N <= 64 || I.win_mode || (I.batch && !I.seg))) {
            if (I.halo == 2 && halo_hc_q8)
                gpu::hc_inject_read_fused_fn_q8(I.h, I.y, I.raw, hw.norm, hw.down.p, hw.up.p, hw.inject, c.hc, D, c.hc_rank, c.eps, N, I.hn, I.rot, I.t, I.raw, I.x, st);
            else
                gpu::hc_inject_read_fused_fn_halo(I.h, I.y, I.raw, hw.norm, hw.down.p, hw.up.p, hw.inject, c.hc, D, c.hc_rank, c.eps, N, I.hn, I.rot, I.t, I.raw, I.x, st);
            if (want_xr) L::fwht128(I.x, I.xr, N, D, st);
            return;
        }
#endif
        f_inject(st);
        f_hc_read(hw, want_xr, st);
    };
    std::string stage_err;   // the SSD tier's failure (f_moe cannot return one)
    auto f_moe = [&](int il, cudaStream_t st, bool fuse_inject = false, bool xr_ready = false, bool xr_i8_ready = false) {
        const MoeLayer& e = m_->layers[il].moe;
        if (!xr_ready && !xr_i8_ready) L::fwht128(I.x, I.xr, N, D, st);   // x in the FWHT-128 domain: the shared expert's dense weights and the routed experts read it
        // the shared expert on a second stream (fork / join with events: on HIP with STRATA_HIP_GRAPH_1STREAM=1 or Halo, single-stream)
        const bool halo_one_stream = I.halo != 0 && rcfg.halo_graph;
        const bool hip_in_graph = strata::core::q4_arch_env_on("STRATA_HIP_GRAPH_1STREAM") &&
            (I.win_mode || (I.graphs && !embd_in && !I.batch && N == 1 && n_logits <= 1 && !opt.capture && !opt.profile && !m_->stager));
        const bool two = !opt.profile && I.s2 && !hip_in_graph && !rcfg.one_stream && !halo_one_stream;
        cudaStream_t s2 = two ? I.s2 : st;
        if (two) { cudaEventRecord(I.ev_fork, st); cudaStreamWaitEvent(s2, I.ev_fork, 0); }
        const bool sh_min = (gpu::g_pf_i8_dense > 0 && gpu::g_dense_tc_min_n > 0 && N >= gpu::g_dense_tc_min_n);
        const bool fused_router = !no_fuse &&
                                  ((gpu::router_fused_ok(c.n_exp, D, c.top_k, N) && (N <= 4 || (I.win_mode && N <= 16))) ||
                                   (I.halo == 2 && !I.seg && (N < 32 || I.batch) && gpu::router_fused_ok_halo(c.n_exp, D, c.top_k, N)));
        bool router_done = false;
        auto run_fused_router = [&]() {
            if (e.gate_bf16) {
                gpu::router_fused_bf16(e.gate_bf16, I.x, e.sh_gate_w, c.n_exp, D, c.top_k, c.norm_topk, N, I.rlog, I.sg, I.ridx, I.rw, I.rctr, st);
            } else {
                gpu::router_fused(e.gate, I.x, e.sh_gate_w, c.n_exp, D, c.top_k, c.norm_topk, N, I.rlog, I.sg, I.ridx, I.rw, I.rctr, st);
            }
            router_done = true;
        };
        bool sh_gate_ok = false;
        if (N > 1 && sh_min) {
            if (xr_i8_ready && !two) {
                sh_gate_ok = gpu::dense_gemm_reuse(e.sh_gate.p, e.sh_gate.code, e.sh_gate.rows, e.sh_gate.cols, e.sh_gate.qp, e.sh_gate.ep, nullptr, N, I.sh_a, c.I_shared, s2);
            } else {
                sh_gate_ok = gpu::dense_gemm(e.sh_gate.p, e.sh_gate.code, e.sh_gate.rows, e.sh_gate.cols, e.sh_gate.qp, e.sh_gate.ep, I.xr, N, I.sh_a, c.I_shared, s2);
            }
        }
        const bool sh_tc = sh_gate_ok &&
                           gpu::dense_gemm_reuse(e.sh_up.p, e.sh_up.code, e.sh_up.rows, e.sh_up.cols, e.sh_up.qp, e.sh_up.ep, xr_i8_ready ? nullptr : I.xr, N, I.shr, c.I_shared, s2);
        bool xr_q8_ready = false;
        if (sh_tc) {
            if (fused_router && !router_done && !two) {
                q4kfd::ConcurrentScope conc(st);
                gpu::swiglu_mul(I.sh_a, I.shr, I.sh_a, static_cast<size_t>(N) * c.I_shared, s2);
                run_fused_router();
            } else {
                gpu::swiglu_mul(I.sh_a, I.shr, I.sh_a, static_cast<size_t>(N) * c.I_shared, s2);   // prefill batches: tensor-core GEMMs + SwiGLU
            }
        } else if (I.halo == 2 && !two && g_halo_dense_q8 && I.moe.q8_max > 0 && N <= I.moe.q8_max &&
                   e.sh_gate.p && e.sh_up.p &&
                   e.sh_gate.code == ling32::kCodeS8KT16 && e.sh_up.code == ling32::kCodeS8KT16) {
            gpu::quant_q8(I.xr, I.moe.q8x, N, D, false, st);
            xr_q8_ready = true;
            {
                q4kfd::ConcurrentScope conc(st, fused_router);
                gpu::gemv2_swiglu_s8t16_q8_halo(e.sh_gate.p, e.sh_up.p, c.I_shared, D, I.moe.q8x, N, I.sh_a, c.I_shared, st);
                if (fused_router) run_fused_router();
            }
        } else {
            gemv_dense(e.sh_gate, I.xr, N, I.sh_a, c.I_shared, s2);
            gemv_dense(e.sh_up, I.xr, N, I.shr, c.I_shared, s2);
            gpu::swiglu_mul(I.sh_a, I.shr, I.sh_a, static_cast<size_t>(N) * c.I_shared, s2);
        }
        const bool halo_moe_v3 = rcfg.halo_moe_v3;
        int eff_grp_min = (I.win_mode && N <= 16) ? 0 : opt.moe_tc_min_n;
        static const int halo_win_grp = halo_q4_env_sub_int("STRATA_HALO_Q4_WIN_GRP", 2);
        if (I.halo && N <= 16 && halo_win_grp > 0) eff_grp_min = halo_win_grp;
        static const int moe_v3_min_n = halo_q4_env_sub_int("STRATA_HALO_Q4_MOE_V3_MIN_N", 4);
        const bool try_moe_v3 = halo_moe_v3 && I.halo == 2 && !no_fuse && !opt.capture && N >= moe_v3_min_n &&
                                eff_grp_min > 0 && I.moe.tc && I.moe.gw.perm && tc_codes_ok(*m_, I.moe);
        const bool defer_sh_dn = sh_tc && !two && try_moe_v3;
        if (!defer_sh_dn) {
            if (!(sh_tc && gpu::dense_gemm_fwht(e.sh_down.p, e.sh_down.code, e.sh_down.rows, e.sh_down.cols, e.sh_down.qp, e.sh_down.ep, I.sh_a, N, I.sh_y, D, s2))) {
                L::fwht128(I.sh_a, I.shr, N, c.I_shared, s2);
                gemv_dense(e.sh_down, I.shr, N, I.sh_y, D, s2);
            }
        }
        const bool prefill_fused_router = !fused_router && !no_fuse && I.halo == 2 && e.gate_bf16 != nullptr &&
                                          gpu::router_prefill_bf16_wmma_ok(c.n_exp, D, c.top_k, N);
        if (!fused_router && !prefill_fused_router) L::gemv_f32(e.sh_gate_w, 1, D, I.x, N, I.sg, s2);   // BF16 tensors are plain (unrotated x)
        if (two) cudaEventRecord(I.ev_join, s2);
        if (fused_router) {
            if (!router_done) run_fused_router();
        } else if (prefill_fused_router) {
            gpu::router_prefill_bf16_wmma(e.gate_bf16, I.x, e.sh_gate_w, c.n_exp, D, c.top_k, c.norm_topk, N, I.sg, I.ridx, I.rw, st);
        } else {
            if (e.gate_bf16) gpu::gemv_bf16(e.gate_bf16, c.n_exp, D, I.x, N, I.rlog, st);
            else L::gemv_f32(e.gate, c.n_exp, D, I.x, N, I.rlog, st);
            gpu::route_topk(I.rlog, N, c.n_exp, c.top_k, c.norm_topk, I.ridx, I.rw, st);
        }
        if (opt.profile) sec("router_shared");
        if (I.win_mode && I.capture_win_ridx && I.d_win_ridx && N <= 16) {
            gpu::pack_layer_ridx_u8(I.ridx, I.d_win_ridx, N, c.top_k, il, c.n_layers, st);
        }
        if (m_->stager && !m_->stager->stage(il, N * c.top_k, I.ridx, st, stage_err) && stage_err.empty()) stage_err = "expert staging failed";
        bool used_moe_v3_bf16 = false;
        {
            if (try_moe_v3) {
                const int lb = il * c.n_exp;
                const bool have_layer_codes = I.moe.layer_codes_n > il;
                const unsigned gu_m = have_layer_codes ? I.moe.layer_gu_mask[il] : I.moe.tc_mask;
                const unsigned dn_m = have_layer_codes ? I.moe.layer_dn_mask[il] : I.moe.tc_mask;
                const int* gu_cnt = have_layer_codes ? I.moe.layer_gu_cnt[il] : nullptr;
                const int* dn_cnt = have_layer_codes ? I.moe.layer_dn_cnt[il] : nullptr;
                used_moe_v3_bf16 = gpu::grouped_tc_moe_v3_bf16(
                    I.moe.gw, m_->d_sec4, m_->d_experts, lb, m_->d_slab_ptrs,
                    I.ridx, N, c.top_k, D, c.I_moe, I.xr,
                    reinterpret_cast<uint16_t*>(I.act), reinterpret_cast<uint16_t*>(I.ye),
                    gu_m, dn_m, st, gu_cnt, dn_cnt, defer_sh_dn);
            }
            if (!used_moe_v3_bf16) {
                if (xr_i8_ready && !xr_ready) L::fwht128(I.x, I.xr, N, D, st);
                const bool use_moe_q8 = (I.halo == 2 && I.moe.q8_max > 0 && N <= I.moe.q8_max);
                moe_routed(*m_, I.moe, eff_grp_min, il, N, I.ridx, I.xr, I.gu, I.act, I.ye, st, nullptr,
                           use_moe_q8 ? I.moe.q8x : nullptr, use_moe_q8 ? I.moe.q8a : nullptr, xr_q8_ready);
            }
        }
        if (defer_sh_dn) {
            if (!gpu::dense_gemm_fwht(e.sh_down.p, e.sh_down.code, e.sh_down.rows, e.sh_down.cols, e.sh_down.qp, e.sh_down.ep, I.sh_a, N, I.sh_y, D, st)) {
                L::fwht128(I.sh_a, I.shr, N, c.I_shared, st);
                gemv_dense(e.sh_down, I.shr, N, I.sh_y, D, st);
            }
        }
        if (opt.profile) sec("moe_routed");
        if (two) cudaStreamWaitEvent(st, I.ev_join, 0);
        if (used_moe_v3_bf16) {
            if (fuse_inject) gpu::moe_merge_inject_bf16(reinterpret_cast<const uint16_t*>(I.ye), I.rw, I.sh_y, I.sg, I.raw, N, c.top_k, D, c.hc, I.h, st);
            else gpu::moe_merge_bf16(reinterpret_cast<const uint16_t*>(I.ye), I.rw, I.sh_y, I.sg, N, c.top_k, D, I.y, st);
        } else if (fuse_inject) gpu::moe_merge_inject_n(I.ye, I.rw, I.sh_y, I.sg, I.raw, N, c.top_k, D, c.hc, I.h, st);   // fused moe_merge + hc_inject
        else gpu::moe_merge(I.ye, I.rw, I.sh_y, I.sg, N, c.top_k, D, I.y, st);
    };
    const bool cs_active_ready = m_->lm_head_cs_ready() && I.cs_ws.slab != nullptr && gpu::lm_head_cs_enabled();
    const bool fused_lm_ok = gpu::lm_head_fused_enabled() && m_->head.p != nullptr &&
                             m_->head.code == ling32::kCodeS8KT16 && (m_->head.rows & 15) == 0 &&
                             (m_->head.cols & 255) == 0 && !opt.capture;
    const bool lg_fits_s1 = (I.lg != nullptr) &&
                            (static_cast<size_t>(std::max(opt.logits_rows, 1)) * static_cast<size_t>(c.V) >= 131072u);
    const bool lm_use_q8 = (I.halo == 2 && g_halo_dense_q8 && gpu::halo_dense_q8_ready());
    bool fused_argmax_done = false;
    auto run_lm_head_n1_xlast = [&](cudaStream_t st) {
        if (logits == nullptr && argmax_out != nullptr && fused_lm_ok) {
            const bool want_fin = (I.halo != 0 && I.d_fin != nullptr);
            if (want_fin) cudaMemsetAsync(I.d_fin, 0, sizeof(int), st);
            if (cs_active_ready &&
                gpu::lm_head_cs_fused_stage1(I.cs_ws, m_->head.p, m_->head.code, c.V, D,
                                             m_->d_lm_head_cs_proxy, m_->lm_head_cs_scales_off, m_->lm_head_cs_weights_off,
                                             m_->d_lm_head_cs_norms, I.xlast, 1,
                                             I.cs_seed_ids, I.cs_seed_n,
                                             nullptr, nullptr, I.d_argmax, want_fin ? I.d_fin : nullptr,
                                             st, m_->head.rows)) {
                fused_argmax_done = true;
                return;
            }
            if (lg_fits_s1 &&
                gpu::lm_head_s8t16_fused_stage1(m_->head.p, m_->head.rows, c.V, D,
                                                I.xlast, 1, 1,
                                                I.lg, reinterpret_cast<int32_t*>(I.lg + 65536),
                                                I.d_argmax, want_fin ? I.d_fin : nullptr,
                                                lm_use_q8, st, m_->head.rows)) {
                fused_argmax_done = true;
                return;
            }
        }
        if (logits == nullptr && argmax_out == nullptr && fused_lm_ok &&
            I.ext_s1_val != nullptr && I.ext_s1_idx != nullptr &&
            I.ext_s1_topk >= 1 && I.ext_s1_topk <= gpu::kLmHeadFusedMaxK) {
            if (cs_active_ready &&
                gpu::lm_head_cs_fused_stage1(I.cs_ws, m_->head.p, m_->head.code, c.V, D,
                                             m_->d_lm_head_cs_proxy, m_->lm_head_cs_scales_off, m_->lm_head_cs_weights_off,
                                             m_->d_lm_head_cs_norms, I.xlast, I.ext_s1_topk,
                                             I.cs_seed_ids, I.cs_seed_n,
                                             I.ext_s1_val, I.ext_s1_idx, nullptr, nullptr,
                                             st, m_->head.rows)) {
                I.last_lm_head_fused = true;
                return;
            }
            if (gpu::lm_head_s8t16_fused_stage1(m_->head.p, m_->head.rows, c.V, D,
                                                I.xlast, 1, I.ext_s1_topk,
                                                I.ext_s1_val, I.ext_s1_idx,
                                                nullptr, nullptr,
                                                lm_use_q8, st, m_->head.rows)) {
                I.last_lm_head_fused = true;
                return;
            }
        }
        const int cs_k = (logits == nullptr && argmax_out != nullptr)
                             ? 1
                             : ((I.cs_topk >= 1 && I.cs_topk <= 64) ? I.cs_topk : 0);
        if (cs_active_ready && cs_k > 0) {
            gpu::lm_head_cs_forward(I.cs_ws, m_->head.p, m_->head.code, c.V, D,
                                    m_->d_lm_head_cs_proxy, m_->lm_head_cs_scales_off, m_->lm_head_cs_weights_off,
                                    m_->d_lm_head_cs_norms, I.xlast, cs_k,
                                    I.cs_seed_ids, I.cs_seed_n, I.lg, st);
            return;
        }
        if (m_->head.code == ling32::kCodeS8KT16 && m_->head.p) {
            if (lm_use_q8) {
                gpu::gemv_s8t16_q8_halo(m_->head.p, m_->head.rows, m_->head.cols, I.xlast, 1, I.lg, c.V, st);
            } else {
                gpu::gemv_s8t16_f32(m_->head.p, m_->head.rows, m_->head.cols, I.xlast, 1, I.lg, c.V, st);
            }
        } else {
            gemv_dense(m_->head, I.xlast, 1, I.lg, c.V, st);
        }
    };
    auto run_lm_head_win_sampled_xlast = [&](cudaStream_t st) {
        if (I.ext_s1_val != nullptr && I.ext_s1_idx != nullptr &&
            I.ext_s1_topk >= 1 && I.ext_s1_topk <= gpu::kLmHeadFusedMaxK &&
            gpu::lm_head_s8t16_fused_stage1(m_->head.p, m_->head.rows, c.V, D,
                                            I.xlast, N, I.ext_s1_topk,
                                            I.ext_s1_val, I.ext_s1_idx,
                                            nullptr, nullptr,
                                            lm_use_q8, st, m_->head.rows)) {
            I.last_lm_head_fused = true;
            return;
        }
        const int head_gemv_nmax = (I.halo == 2) ? halo_q4_env_sub_int("STRATA_HALO_Q4_HEAD_GEMV_NMAX", 7) : d_gemv_nmax();
        if (lm_use_q8 && N <= head_gemv_nmax && m_->head.code == ling32::kCodeS8KT16 && m_->head.p) {
            gpu::gemv_s8t16_q8_halo(m_->head.p, m_->head.rows, m_->head.cols, I.xlast, N, I.lg, c.V, st);
        } else if (!(I.halo == 2 && N > d_gemv_nmax() && gpu::g_dense_tc_min_n > 0 && N >= gpu::g_dense_tc_min_n &&
                     gpu::dense_gemm(m_->head.p, m_->head.code, m_->head.rows, m_->head.cols, nullptr, nullptr, I.xlast, N, I.lg, c.V, st))) {
            gemv_dense(m_->head, I.xlast, N, I.lg, c.V, st);
        }
    };
    auto f_final = [&](cudaStream_t st) {
        f_hc_read(m_->mixer, false, st);
        if (n_logits > 0 && I.seg) {   // the last row of each segment that wants logits
            for (int j = 0; j < n_logits; ++j) cudaMemcpyAsync(I.xr + static_cast<size_t>(j) * D, I.x + static_cast<size_t>(I.sg_lrow[j]) * D, static_cast<size_t>(D) * sizeof(float), cudaMemcpyDeviceToDevice, st);
            L::fwht128(I.xr, I.xlast, n_logits, D, st);
            gemv_dense(m_->head, I.xlast, n_logits, I.lg, c.V, st);
        } else if (n_logits == 1 && (cs_active_ready || fused_lm_ok)) {
            const float* xl = I.x + static_cast<size_t>(N - 1) * D;
            L::fwht128(xl, I.xlast, 1, D, st);
            run_lm_head_n1_xlast(st);
        } else if (n_logits > 0) {
            const float* xl = I.x + static_cast<size_t>(N - n_logits) * D;
            const int head_gemv_nmax = (I.halo == 2) ? halo_q4_env_sub_int("STRATA_HALO_Q4_HEAD_GEMV_NMAX", 7) : d_gemv_nmax();
            if (lm_use_q8 && n_logits <= head_gemv_nmax &&
                m_->head.p && m_->head.code == ling32::kCodeS8KT16 && (m_->head.cols & 255) == 0) {
                L::fwht128(xl, I.xlast, n_logits, D, st);
                gpu::gemv_s8t16_q8_halo(m_->head.p, m_->head.rows, m_->head.cols, I.xlast, n_logits, I.lg, c.V, st);
            } else if (!(I.halo == 2 && n_logits > d_gemv_nmax() && gpu::g_dense_tc_min_n > 0 && n_logits >= gpu::g_dense_tc_min_n &&
                         gpu::dense_gemm_fwht(m_->head.p, m_->head.code, m_->head.rows, m_->head.cols, nullptr, nullptr, xl, n_logits, I.lg, c.V, st))) {
                L::fwht128(xl, I.xlast, n_logits, D, st);
                gemv_dense(m_->head, I.xlast, n_logits, I.lg, c.V, st);
            } else if (I.batch) {
                // Keep I.xlast populated for --parallel >= 8 save_slot_xlast(k, r) when dense_gemm_fwht bypasses I.xlast.
                L::fwht128(xl, I.xlast, n_logits, D, st);
            }
        }
    };
    // PLE: host hash + SSD gather + upload (eager), then kernels
    auto e_ple_gather = [&](bool& ok) {
        if (I.pre_valid && static_cast<int>(I.pre_ids.size()) == N && std::equal(I.pre_ids.begin(), I.pre_ids.end(), ids) && I.pre_ctx[0] == I.ple_ctx[0] && I.pre_ctx[1] == I.ple_ctx[1]) {
            I.ple_host.swap(I.pre_host);   // gathered during the previous chunk
        } else {
            if (I.seg) {   // consecutive tokens of several sequences: each segment hashes with the context of its slot
                const size_t stride = static_cast<size_t>(c.ngram_heads) * (c.ngram - 1);
                for (size_t j = 0; j < I.sg_slot.size(); ++j) {
                    const int k = I.sg_slot[j];
                    const int32_t* cx = k == I.cur ? I.ple_ctx : I.slots[k].ctx;
                    I.hash.rows(ids + I.sg_row0[j], I.sg_n[j], cx, I.ple_rows.data() + static_cast<size_t>(I.sg_row0[j]) * stride);
                }
            } else if (I.batch) {   // one token of each of N sequences: every row has the context of its own slot
                const size_t stride = static_cast<size_t>(c.ngram_heads) * (c.ngram - 1);
                for (int i = 0; i < N; ++i) {
                    const int k = I.bslot[i];
                    const int32_t* cx = k == I.cur ? I.ple_ctx : I.slots[k].ctx;
                    I.hash.rows(ids + i, 1, cx, I.ple_rows.data() + i * stride);
                }
            } else if (I.win_tree_req) {
                I.hash.rows_tree(ids, I.win_tree_parent_host, N, I.ple_ctx, I.ple_rows.data());
            } else {
                I.hash.rows(ids, N, I.ple_ctx, I.ple_rows.data());
            }
            if (I.halo == 2 && N <= 16 && m_->ple_seed_rows > 0 && I.d_ple_seed_idx) {
                const size_t n_heads = static_cast<size_t>(c.ngram_heads) * static_cast<size_t>(c.ngram - 1);
                const size_t total_h = static_cast<size_t>(N) * n_heads;
                const auto& sids = m_->ple_seed_ids;
                const auto& sord = m_->ple_seed_order;
                size_t hits = 0;
                for (size_t i = 0; i < total_h; ++i) {
                    const uint32_t row = I.ple_rows[i];
                    auto it = std::lower_bound(sord.begin(), sord.end(), row, [&](uint32_t ord_idx, uint32_t target) { return sids[ord_idx] < target; });
                    if (it != sord.end() && sids[*it] == row) { I.h_ple_seed_idx[i] = static_cast<int>(*it); ++hits; }
                    else I.h_ple_seed_idx[i] = -1;
                }
                I.pre_valid = false;
                if (hits == total_h) {
                    if (!cu_ok(cudaMemcpyAsync(I.d_ple_seed_idx, I.h_ple_seed_idx.data(), total_h * sizeof(int), cudaMemcpyHostToDevice, s), "ple seed idx H2D", err)) { ok = false; return; }
                    k_halo_ple_seed_dequant<<<static_cast<unsigned>(total_h), static_cast<unsigned>(m_->ple_seed_head_dim), 0, s>>>(m_->d_ple_seed_q8, m_->ple_seed_row_bytes, m_->ple_seed_head_dim, I.d_ple_seed_idx, I.ple_emb);
                    return;
                }
                if (hits > 0) {
                    const int hd = m_->ple_seed_head_dim;
                    for (size_t i = 0; i < total_h; ++i)
                        if (I.h_ple_seed_idx[i] < 0) I.ple->read_row(I.ple_rows[i], I.ple_host.data() + i * static_cast<size_t>(hd));
                    if (!cu_ok(cudaMemcpyAsync(I.ple_emb, I.ple_host.data(), static_cast<size_t>(N) * c.ple_dim * sizeof(float), cudaMemcpyHostToDevice, s), "ple H2D", err) ||
                        !cu_ok(cudaMemcpyAsync(I.d_ple_seed_idx, I.h_ple_seed_idx.data(), total_h * sizeof(int), cudaMemcpyHostToDevice, s), "ple seed idx H2D", err)) { ok = false; return; }
                    k_halo_ple_seed_dequant<<<static_cast<unsigned>(total_h), static_cast<unsigned>(hd), 0, s>>>(m_->d_ple_seed_q8, m_->ple_seed_row_bytes, hd, I.d_ple_seed_idx, I.ple_emb);
                    return;
                }
            }
            I.ple->wait_prefetches();
            if (!I.ple->gather_batch(I.ple_rows.data(), static_cast<size_t>(N), I.ple_host.data(), err)) { err = "PLE gather: " + err; ok = false; return; }
        }
        I.pre_valid = false;
        if (!cu_ok(cudaMemcpyAsync(I.ple_emb, I.ple_host.data(), static_cast<size_t>(N) * c.ple_dim * sizeof(float), cudaMemcpyHostToDevice, s), "ple H2D", err)) { ok = false; return; }
    };
    auto f_ple = [&](int il, cudaStream_t st) {
        const Layer& Ly = m_->layers[il];
        L::fwht128(I.ple_emb, I.ple_embr, N, c.ple_dim, st);
        gemv_dense(Ly.ple.key, I.ple_embr, N, I.ple_key, HD, st);
        gpu::hc_norm(I.ple_key, Ly.ple.norm_key, N, c.hc, D, c.eps, I.ple_kn, st);
        gemv_dense(Ly.ple.value, I.ple_embr, N, I.ple_val, D, st);
        gpu::hc_norm(I.h, Ly.ple.norm_query, N, c.hc, D, c.eps, I.ple_qn, st);
        gpu::ple_gate(I.ple_kn, I.ple_qn, I.ple_val, N, c.hc, D, I.ple_gv, st);
        float* const ple_gvn_cur = (I.scratch_aliased && N > 16) ? I.ple_gvn_pf : I.ple_gvn;
        gpu::hc_norm(I.ple_gv, Ly.ple.norm_conv, N, c.hc, D, c.eps, ple_gvn_cur, st);
        if (I.seg) {   // the conv history is per sequence: one call per segment on its slot's history
            for (size_t j = 0; j < I.sg_slot.size(); ++j) {
                const int k = I.sg_slot[j];
                const size_t r0 = static_cast<size_t>(I.sg_row0[j]) * HD;
                gpu::ple_conv_add(I.h + r0, I.ple_gv + r0, ple_gvn_cur + r0, Ly.ple.conv, k == I.cur ? I.ple_hist : I.slots[k].hist, I.ple_tmp, I.sg_n[j], HD, c.ple_conv_k, c.ngram, st);
            }
        } else if (I.batch) {   // the conv history is per sequence: one call per row on its slot's history
            for (int i = 0; i < N; ++i) {
                const int k = I.bslot[i];
                gpu::ple_conv_add(I.h + static_cast<size_t>(i) * HD, I.ple_gv + static_cast<size_t>(i) * HD, ple_gvn_cur + static_cast<size_t>(i) * HD, Ly.ple.conv,
                                  k == I.cur ? I.ple_hist : I.slots[k].hist, I.ple_tmp, 1, HD, c.ple_conv_k, c.ngram, st);
            }
        } else if (I.win_mode && I.win_tree_mode) gpu::ple_conv_only_tree(I.h, I.ple_gv, ple_gvn_cur, Ly.ple.conv, I.ple_hist, I.d_tree_meta->parent, N, HD, c.ple_conv_k, c.ngram, st);
        else if (I.win_mode) gpu::ple_conv_only(I.h, I.ple_gv, ple_gvn_cur, Ly.ple.conv, I.ple_hist, N, HD, c.ple_conv_k, c.ngram, st);   // a verify window leaves the history to ple_hist_commit
        else gpu::ple_conv_add(I.h, I.ple_gv, ple_gvn_cur, Ly.ple.conv, I.ple_hist, I.ple_tmp, N, HD, c.ple_conv_k, c.ngram, st);
    };

    // STRATA_Q4_D_PLE (default on, =0 off) (decode graph, one token): the PLE rows are only ISSUED here (the SSD reads run on the reader's thread) and collected just before the segment that holds the PLE layer, so the
    // GPU runs embed + the layers before it meanwhile (PleTable::issue / collect; the rows and their decode are the ones gather_batch returns)
    const bool ple_overlap = rcfg.d_ple;
    const bool ple_split = ple_overlap && !(I.halo == 2 && m_->ple_seed_rows > 0) && I.ple && I.has_ple && N == 1 && n_logits == 1 && !embd_in && I.graphs && !I.batch && !I.seg && !opt.capture && !opt.profile && !m_->stager && !I.win_req;
    bool ple_collected = !ple_split;
    bool win_ple_split = false;
    bool batch_ple_split = false;
#if defined(STRATA_Q4_PLE_BATCH_BUILD)
    win_ple_split = ple_overlap && !(I.halo == 2 && m_->ple_seed_rows > 0) && I.win_req && I.halo && I.graphs && !opt.profile && !m_->stager &&
                    I.ple && I.has_ple && I.ple->is_iq4nl() && I.ple_layer > 0 && I.ple_layer_count == 1 && !I.ple_raw_host.empty() &&
                    N >= 2 && N <= 16 && n_logits == N && I.mix->window_graph_ok(N) &&
                    c.ngram_heads * (c.ngram - 1) == strata::kernels::PLE_N_HEADS &&
                    c.ple_dim == strata::kernels::PLE_N_HEADS * strata::kernels::PLE_HEAD_DIM;
    batch_ple_split = ple_overlap && !(I.halo == 2 && m_->ple_seed_rows > 0) && I.batch && !I.seg && !I.win_req &&
                      !opt.capture && !opt.profile && !m_->stager &&
                      I.ple && I.has_ple && I.ple->is_iq4nl() && I.ple_layer > 0 && I.ple_layer_count == 1 &&
                      !I.ple_raw_host.empty() && I.d_ple_raw != nullptr &&
                      N >= 2 && N <= 16 &&
                      c.ngram_heads * (c.ngram - 1) == strata::kernels::PLE_N_HEADS &&
                      c.ple_dim == strata::kernels::PLE_N_HEADS * strata::kernels::PLE_HEAD_DIM;
#endif
    bool win_ple_pending = false;
    struct WinPleCleanup {
        strata::kernels::PleTable* ple;
        bool& pending;
        ~WinPleCleanup() {
#if defined(STRATA_Q4_PLE_BATCH_BUILD)
            if (pending && ple) { std::string drop_err; (void) ple->collect_batch_raw(drop_err); pending = false; }
#else
            (void) ple; (void) pending;
#endif
        }
    } win_ple_cleanup{I.ple, win_ple_pending};
    if (I.ple && I.has_ple && !I.win_precapture_only) {
        bool pok = true;
        const auto tg0 = std::chrono::steady_clock::now();
        if (ple_split) {
            I.hash.rows(ids, 1, I.ple_ctx, I.ple_rows.data());
            I.pre_valid = false;
            if (!I.ple->issue(I.ple_rows.data())) { err = "PLE issue failed"; return false; }
#if defined(STRATA_Q4_PLE_BATCH_BUILD)
        } else if (win_ple_split) {
            // Defer wait_prefetches() + issue_batch_raw() until AFTER gwin_pre[N] launches so GPU runs layers 0..ple_layer-1
            // concurrently with PLE NVMe completion (zero pre-launch CPU stall!).
            if (I.win_tree_req) I.hash.rows_tree(ids, I.win_tree_parent_host, N, I.ple_ctx, I.ple_rows.data());
            else I.hash.rows(ids, N, I.ple_ctx, I.ple_rows.data());
            I.pre_valid = false;
        } else if (batch_ple_split) {
            const size_t stride = static_cast<size_t>(c.ngram_heads) * (c.ngram - 1);
            for (int i = 0; i < N; ++i) {
                const int k = I.bslot[i];
                const int32_t* cx = k == I.cur ? I.ple_ctx : I.slots[k].ctx;
                I.hash.rows(ids + i, 1, cx, I.ple_rows.data() + static_cast<size_t>(i) * stride);
            }
            I.pre_valid = false;
            if (I.ple->issue_batch_raw(I.ple_rows.data(), static_cast<size_t>(N), I.ple_raw_host.data())) {
                win_ple_pending = true;
            } else {
                batch_ple_split = false;
                e_ple_gather(pok);
            }
#endif
        } else {
            e_ple_gather(pok);
        }
        if (N == 1) { g_ple_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tg0).count(); ++g_ple_calls; }
        if (!pok) return false;
    }
    if (emb_async_pending) {
        emb_async_pending = false;
        if (!m_->embed_disk.gather_rows_wait(err)) return false;
        if (!cu_ok(cudaMemcpyAsync(I.d_embrows, I.h_embstage, static_cast<size_t>(N) * I.embrow_bytes, cudaMemcpyHostToDevice, s), "embed rows H2D", err)) return false;
    }
    if (I.win_req) {
        // ---- graph-based verify window (spec_launch / spec_launch_tree): embed -> layers (window mixers: state untouched) -> head -> argmax -> accept -> commit.
        // The first window of each size runs eagerly (kernel warm-up), the second one captures the graphs, later ones replay them. No host sync here.
        const bool is_tree = I.win_tree_req;
        const bool precap_only = I.win_precapture_only;
        I.win_req = false;
        I.win_tree_req = false;
        if (!I.mix->window_graph_ok(N)) { err = "window graphs are not available for N = " + std::to_string(N); return false; }
        if (N < 2 || N > 16 || n_logits != N || (I.win_sample && N > opt.logits_rows)) { err = "window: N must be 2..16 with logits for every row"; return false; }
        if (!precap_only) {
            I.last_spec_was_cold = false;
            I.h_p0 = pos_;
            if (!cu_ok(cudaMemcpyAsync(I.d_p0, &I.h_p0, sizeof(int), cudaMemcpyHostToDevice, s), "p0 H2D", err)) return false;
            if (is_tree) {
                if (!cu_ok(cudaMemcpyAsync(I.d_tree_meta, I.h_tree_meta, sizeof(Impl::Tree16MetaPod), cudaMemcpyHostToDevice, s), "tree16 meta H2D", err)) return false;
                if (!I.mix->set_window_tree_dev(I.d_p0, I.d_tree_meta->depth, N, s, err, pos_)) return false;
            } else {
                if (!I.mix->set_window_pos(pos_, N, s, err)) return false;
            }
        }
        I.win_mode = true; I.win_tree_mode = is_tree; g_win_gemv = true; g_win_dev = opt.device;
        const bool mi_win = rcfg.d_mi;
        // Keep verify-window residual stream I.h in full FP32 (<= 512 KiB fits in L2 -> zero BF16 drift!)
        // while using the fast 4-pass INT8 WMMA HC kernels + fused xr_i8 pre-quantization reuse for N >= d_wmma_min_n().
        bool use_win_hc_pf = I.halo == 2 && !no_fuse && rcfg.halo_hc_pf &&
                             N >= d_wmma_min_n() && !opt.capture &&
                             D == 2048 && c.hc == 4 && c.hc_rank == 256 &&
                             I.rot != nullptr && I.u != nullptr && I.trot != nullptr;
        if (use_win_hc_pf) {
            for (int il = 0; il < c.n_layers && use_win_hc_pf; ++il) {
                const auto& ha = m_->layers[il].hc_attn;
                const auto& hm = m_->layers[il].hc_mlp;
                if (!ha.down.p || !ha.up.p || ha.down.code != ling32::kCodeS8KT16 || ha.up.code != ling32::kCodeS8KT16 ||
                    !hm.down.p || !hm.up.p || hm.down.code != ling32::kCodeS8KT16 || hm.up.code != ling32::kCodeS8KT16)
                    use_win_hc_pf = false;
            }
        }
        auto run_win_layer = [&](int il, cudaStream_t st) -> bool {
            const Layer& Ly = m_->layers[il];
            if (Ly.ple.present && I.ple) {
                f_ple(il, st);
                if (opt.profile) sec("ple");
            }
            bool attn_xr_i8 = false;
            if (use_win_hc_pf) {
                int8_t* xr_i8 = nullptr;
                float* xr_xs = nullptr;
                auto dense_i8_mat_ok = [](const DevMat& t) {
                    return t.p != nullptr && t.rows > 8 &&
                           (t.code == 3 || t.code == 4 || t.code == 5 || t.code == 6 ||
                            (t.code == ling32::kCodeS8KT16 && (t.rows & 15) == 0));
                };
                const bool can_i8 = N > d_gemv_nmax() && gpu::g_dense_tc_min_n > 0 && N >= gpu::g_dense_tc_min_n &&
                                    rcfg.halo_pf_i8_ns == 1 &&
                                    (Ly.is_full ? (dense_i8_mat_ok(Ly.attn.q) && dense_i8_mat_ok(Ly.attn.k) &&
                                                   dense_i8_mat_ok(Ly.attn.v) && dense_i8_mat_ok(Ly.attn.ix_qk))
                                                : (dense_i8_mat_ok(Ly.gdn.qkv) && dense_i8_mat_ok(Ly.gdn.z))) &&
                                    gpu::dense_ws_prepare_i8(static_cast<size_t>(N) * static_cast<size_t>(D), st, xr_i8, xr_xs);
                float* attn_x_out = Ly.is_full ? nullptr : I.x;
                gpu::hc_inject_read_prefill_halo_f32_i8(I.h, nullptr, nullptr,
                                                        Ly.hc_attn.norm, Ly.hc_attn.down.p, Ly.hc_attn.up.p, Ly.hc_attn.inject,
                                                        c.hc, D, c.hc_rank, c.eps, N, I.rot, I.u, I.t, I.trot, I.raw,
                                                        attn_x_out, can_i8 ? nullptr : I.xr, st, xr_i8, xr_xs);
                attn_xr_i8 = can_i8;
            } else {
                f_hc_read(Ly.hc_attn, true, st);
            }
            if (opt.profile) sec("hc_pre");
            const float* mix_xr = attn_xr_i8 ? nullptr : I.xr;
            if (is_tree) {
                if (Ly.is_full ? !I.mix->attn_window_tree(il, I.x, mix_xr, N, I.d_tree_meta->anc, I.y, st, err)
                               : !I.mix->gdn_window_tree(il, I.x, mix_xr, N, I.d_tree_meta->parent, I.d_tree_meta->gdn_save, I.d_tree_meta->gdn_load, I.y, st, err))
                    return false;
            } else {
                if (Ly.is_full ? !I.mix->attn_window(il, I.x, mix_xr, N, I.y, st, err) : !I.mix->gdn_window(il, I.x, mix_xr, N, I.y, st, err)) return false;
            }
            if (opt.profile) sec(Ly.is_full ? "attn" : "gdn");
            bool mlp_xr_ready = false;
            bool mlp_xr_i8 = false;
            if (use_win_hc_pf) {
                int8_t* xr_i8 = nullptr;
                float* xr_xs = nullptr;
                static const int halo_win_grp_i8 = halo_q4_env_sub_int("STRATA_HALO_Q4_WIN_GRP", 2);
                const bool can_mlp_i8 = rcfg.halo_moe_v3 && rcfg.halo_graph && rcfg.halo_pf_i8_ns == 1 &&
                                        halo_win_grp_i8 > 0 && N >= std::max(4, d_wmma_min_n()) &&
                                        gpu::g_dense_tc_min_n > 0 && N >= gpu::g_dense_tc_min_n && gpu::g_pf_i8_dense > 0 &&
                                        Ly.moe.sh_gate.p && Ly.moe.sh_up.p &&
                                        Ly.moe.sh_gate.code == ling32::kCodeS8KT16 &&
                                        Ly.moe.sh_up.code == ling32::kCodeS8KT16 &&
                                        c.I_moe == 512 && c.n_exp <= 256 &&
                                        I.moe.tc && I.moe.gw.perm && tc_codes_ok(*m_, I.moe) &&
                                        ((18 * I.moe.gw.code_stride) / 40 >= std::max(c.n_exp, (N * c.top_k) / 65 + 1)) &&
                                        static_cast<size_t>(N) * static_cast<size_t>(c.top_k) * static_cast<size_t>(c.I_moe) <= I.moe.gw.x_cap &&
                                        gpu::dense_ws_prepare_i8(static_cast<size_t>(N) * static_cast<size_t>(D), st, xr_i8, xr_xs);
                gpu::hc_inject_read_prefill_halo_f32_i8(I.h, I.y, I.raw,
                                                        Ly.hc_mlp.norm, Ly.hc_mlp.down.p, Ly.hc_mlp.up.p, Ly.hc_mlp.inject,
                                                        c.hc, D, c.hc_rank, c.eps, N, I.rot, I.u, I.t, I.trot, I.raw,
                                                        I.x, can_mlp_i8 ? nullptr : I.xr, st, xr_i8, xr_xs);
                mlp_xr_ready = !can_mlp_i8;
                mlp_xr_i8 = can_mlp_i8;
            } else {
                f_inject_hc_read(Ly.hc_mlp, false, st);
            }
            if (opt.profile) sec("hc_pre");
            const bool fuse_moe_inj = mi_win && (Ly.hc_mlp.inject != nullptr);
            f_moe(il, st, fuse_moe_inj, mlp_xr_ready, mlp_xr_i8);
            if (!stage_err.empty()) { err = stage_err; return false; }
            if (!fuse_moe_inj) f_inject(st);
            return true;
        };
        auto f_win_final = [&](cudaStream_t st) {
            if (!I.win_sample) {
                if (fused_lm_ok && lg_fits_s1) {
                    f_hc_read(m_->mixer, false, st);
                    L::fwht128(I.x, I.xlast, N, D, st);
                    if (!gpu::lm_head_s8t16_fused_stage1(m_->head.p, m_->head.rows, c.V, D,
                                                         I.xlast, N, 1,
                                                         I.lg, reinterpret_cast<int32_t*>(I.lg + 65536),
                                                         I.d_argmax, nullptr, lm_use_q8, st, m_->head.rows)) {
                        gemv_dense(m_->head, I.xlast, N, I.lg, c.V, st);
                        gpu::argmax_rows_q4(I.lg, N, c.V, I.d_argmax, 0, st);
                    }
                } else {
                    f_final(st);
                    gpu::argmax_rows_q4(I.lg, N, c.V, I.d_argmax, 0, st);
                }
                if (is_tree) gpu::spec_accept_tree_kary(I.d_argmax, I.d_ids, I.d_tree_meta->parent, N, I.d_win_slots, I.d_keep, I.d_bonus_tok, st);
                else gpu::spec_accept(I.d_argmax, I.d_ids, N, I.d_keep, st);
            } else if (fused_lm_ok) {
                // Keep mixer + fwht128 inside the captured sampled verify graph; run lm_head right after
                // so live top_k<=64 fused Stage-1 vs penalty/full-logits fallback never stales a graph!
                f_hc_read(m_->mixer, false, st);
                L::fwht128(I.x, I.xlast, N, D, st);
            } else {
                f_final(st);
            }
        };
        auto body_verify = [&](cudaStream_t st) -> bool {
            f_embed(st);
            if (opt.profile) sec("embed");
            for (int il = 0; il < c.n_layers; ++il) {
                if (!run_win_layer(il, st)) return false;
            }
            f_win_final(st);
            if (opt.profile) sec("final_head");
            return true;
        };
        auto body_commit = [&](cudaStream_t st) -> bool {
            if (is_tree) {
                if (!I.mix->commit_window_tree(N, I.d_win_slots, I.d_keep, st, err)) return false;
                if (I.ple && I.has_ple) gpu::ple_hist_commit_tree(I.ple_gvn, I.ple_hist, I.ple_tmp, I.d_win_slots, I.d_keep, HD, c.ple_conv_k, c.ngram, st);
            } else {
                if (!I.mix->commit_window(N, I.d_keep, st, err)) return false;
                if (I.ple && I.has_ple) gpu::ple_hist_commit(I.ple_gvn, I.ple_hist, I.ple_tmp, I.d_keep, HD, c.ple_conv_k, c.ngram, st);
            }
            if (I.capture_win_ridx && I.d_win_ridx && I.d_commit_ridx) {
                gpu::gather_commit_ridx_u8(I.d_win_ridx, is_tree ? I.d_win_slots : nullptr, I.d_keep, N, c.n_layers * c.top_k, I.d_commit_ridx, st);
            }
            return true;
        };
        auto capture_graph = [&](cudaGraphExec_t& ge, auto&& body) -> bool {
            if (!cu_ok(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "window graph begin", err)) return false;
            const bool bok = body(s);
            cudaGraph_t g = nullptr;
            cudaError_t e = cudaStreamEndCapture(s, &g);
            if (!bok || e != cudaSuccess) { if (g) cudaGraphDestroy(g); if (e != cudaSuccess) err = std::string("window graph end: ") + cudaGetErrorString(e); return false; }
            e = cudaGraphInstantiate(&ge, g, 0);
            cudaGraphDestroy(g);
            if (e != cudaSuccess) { err = std::string("window graph instantiate: ") + cudaGetErrorString(e); return false; }
            return true;
        };
        const bool use_win_graphs = I.graphs && !opt.profile;
        const bool kfd_direct_cap = (q4_kfd_replay_available() != 0);
        bool ok = true;
#if defined(STRATA_Q4_PLE_BATCH_BUILD)
        if (win_ple_split) {
            // Split verify graph at ple_layer: GPU runs embed + L0..L(ple_layer-1) while CPU drains PLE prefetches + NVMe batch raw reads.
            auto body_pre = [&](cudaStream_t st) -> bool {
                f_embed(st);
                for (int il = 0; il < I.ple_layer; ++il) {
                    if (!run_win_layer(il, st)) return false;
                }
                return true;
            };
            auto body_post = [&](cudaStream_t st) -> bool {
                for (int il = I.ple_layer; il < c.n_layers; ++il) {
                    if (!run_win_layer(il, st)) return false;
                }
                f_win_final(st);
                if (!I.win_sample) {
                    return body_commit(st);
                }
                return true;
            };
            auto collect_win_ple = [&]() -> bool {
                // Executed AFTER gpre launch so GPU runs layers 0..ple_layer-1 concurrently with wait_prefetches + NVMe reads!
                if (I.ple->issue_batch_raw(I.ple_rows.data(), static_cast<size_t>(N), I.ple_raw_host.data())) {
                    win_ple_pending = false;
                    if (!I.ple->collect_batch_raw(err)) { err = "PLE collect_batch_raw: " + err; return false; }
                    const size_t total_rows = static_cast<size_t>(N) * strata::kernels::PLE_N_HEADS;
                    const size_t rb = I.ple->row_bytes();
                    if (I.d_ple_raw) {
                        if (!cu_ok(cudaMemcpyAsync(I.d_ple_raw, I.ple_raw_host.data(), total_rows * rb, cudaMemcpyHostToDevice, s), "ple raw H2D", err)) return false;
                        const unsigned tpb = static_cast<unsigned>((strata::kernels::PLE_HEAD_DIM + 31) & ~31);
                        k_ple_iq4nl_dequant<<<static_cast<unsigned>(total_rows), tpb, 0, s>>>(
                            I.d_ple_raw, static_cast<int>(rb), strata::kernels::PLE_HEAD_DIM, I.ple_emb);
                        return true;
                    }
                    const uint8_t* raw = I.ple_raw_host.data();
                    float* dst = I.ple_host.data();
                    for (size_t r = 0; r < total_rows; ++r) {
                        strata::kernels::iq4nl_dequant_row(raw + r * rb, dst + r * strata::kernels::PLE_HEAD_DIM);
                    }
                    return cu_ok(cudaMemcpyAsync(I.ple_emb, I.ple_host.data(), static_cast<size_t>(N) * c.ple_dim * sizeof(float), cudaMemcpyHostToDevice, s), "ple H2D", err);
                }
                bool pok = true;
                e_ple_gather(pok);
                return pok;
            };
            int& wstate = is_tree ? (I.win_sample ? I.win_tree_stateS_split[N] : I.win_tree_state_split[N])
                                  : (I.win_sample ? I.win_stateS_split[N] : I.win_state_split[N]);
            cudaGraphExec_t& gpre = is_tree ? (I.win_sample ? I.gwinS_tree_pre[N] : I.gwin_tree_pre[N])
                                            : (I.win_sample ? I.gwinS_pre[N] : I.gwin_pre[N]);
            cudaGraphExec_t& gpost = is_tree ? (I.win_sample ? I.gwinS_tree_post[N] : I.gwin_tree_post[N])
                                             : (I.win_sample ? I.gwinS_post[N] : I.gwin_post[N]);
            if (precap_only) {
                if (use_win_graphs && wstate != 2) {
                    ok = capture_graph(gpre, body_pre) && capture_graph(gpost, body_post);
                    if (ok) wstate = 2;
                }
            } else if (!use_win_graphs || (!kfd_direct_cap && wstate == 0)) {
                I.last_spec_was_cold = true;
                ok = body_pre(s) && collect_win_ple() && body_post(s);
                if (ok && use_win_graphs) wstate = 1;
            } else if (wstate != 2) {
                I.last_spec_was_cold = true;
                ok = capture_graph(gpre, body_pre) &&
                     cu_ok(cudaGraphLaunch(gpre, s), "window pre graph launch", err) &&
                     collect_win_ple() &&
                     capture_graph(gpost, body_post) &&
                     cu_ok(cudaGraphLaunch(gpost, s), "window post graph launch", err);
                if (ok) wstate = 2;
            } else {
                ok = cu_ok(cudaGraphLaunch(gpre, s), "window pre graph launch", err) &&
                     collect_win_ple() &&
                     cu_ok(cudaGraphLaunch(gpost, s), "window post graph launch", err);
            }
        } else
#endif
        if (I.win_sample) {
            int& ws = is_tree ? I.win_tree_stateS[N] : I.win_stateS[N];
            cudaGraphExec_t& gw = is_tree ? I.gwinS_tree[N] : I.gwinS[N];
            if (precap_only) {
                if (use_win_graphs && ws != 2) {
                    ok = capture_graph(gw, body_verify);
                    if (ok) ws = 2;
                }
            } else if (!use_win_graphs || (!kfd_direct_cap && ws == 0)) {
                I.last_spec_was_cold = true;
                ok = body_verify(s);
                if (ok && use_win_graphs) ws = 1;
            } else {
                if (ws != 2) {
                    I.last_spec_was_cold = true;
                    ok = capture_graph(gw, body_verify);
                    if (ok) ws = 2;
                }
                ok = ok && cu_ok(cudaGraphLaunch(gw, s), "window graph launch", err);
            }
        } else if (I.halo || is_tree) {
            // STRATA_HALO_Q4 / Tree16: fuse verify + commit into 1 hipGraph per window size N
            int& ws = is_tree ? I.win_tree_state[N] : I.win_state[N];
            cudaGraphExec_t& gw = is_tree ? I.gwin_tree[N] : I.gwin_fused[N];
            if (precap_only) {
                if (use_win_graphs && ws != 2) {
                    ok = capture_graph(gw, [&](cudaStream_t st) { return body_verify(st) && body_commit(st); });
                    if (ok) ws = 2;
                }
            } else if (!use_win_graphs || (!kfd_direct_cap && ws == 0)) {
                I.last_spec_was_cold = true;
                ok = body_verify(s) && body_commit(s);
                if (ok && use_win_graphs) ws = 1;
            } else {
                if (ws != 2) {
                    I.last_spec_was_cold = true;
                    ok = capture_graph(gw, [&](cudaStream_t st) { return body_verify(st) && body_commit(st); });
                    if (ok) ws = 2;
                }
                ok = ok && cu_ok(cudaGraphLaunch(gw, s), "window graph launch", err);
            }
        } else {
            if (precap_only) {
                if (use_win_graphs && I.win_state[N] != 2) {
                    ok = capture_graph(I.gwin[N], body_verify) && capture_graph(I.gcom[N], body_commit);
                    if (ok) I.win_state[N] = 2;
                }
            } else if (!use_win_graphs || (!kfd_direct_cap && I.win_state[N] == 0)) {
                I.last_spec_was_cold = true;
                ok = body_verify(s) && body_commit(s);
                if (ok && use_win_graphs) I.win_state[N] = 1;
            } else {
                if (I.win_state[N] != 2) {
                    I.last_spec_was_cold = true;
                    ok = capture_graph(I.gwin[N], body_verify) && capture_graph(I.gcom[N], body_commit);
                    if (ok) I.win_state[N] = 2;
                }
                ok = ok && cu_ok(cudaGraphLaunch(I.gwin[N], s), "window graph launch", err) && cu_ok(cudaGraphLaunch(I.gcom[N], s), "commit graph launch", err);
            }
        }
        if (ok && !precap_only && I.win_sample && fused_lm_ok) {
            run_lm_head_win_sampled_xlast(s);
        }
        if (ok && !precap_only && !I.win_sample && I.capture_win_ridx && I.d_commit_ridx && I.h_commit_ridx) {
            ok = cu_ok(cudaMemcpyAsync(I.h_commit_ridx, I.d_commit_ridx, static_cast<size_t>(N) * c.n_layers * c.top_k, cudaMemcpyDeviceToHost, s), "commit ridx D2H", err);
        }
        I.win_mode = false; I.win_tree_mode = false; g_win_gemv = false; g_win_dev = -1;
        return ok;
    }
    const bool graphs = I.graphs && !embd_in && !I.batch && N == 1 && n_logits == 1 && !opt.capture && !opt.profile && !m_->stager;   // the SSD tier syncs the stream at every MoE layer
    if (graphs) {
        // ---- decode with CUDA graphs: the GDN / MoE / hyper-connection work between two eager points (the PLE gather, an attention mixer) is one captured graph
        if (I.gdn_pos_dirty || !I.graph_ready) { I.mix->sync_gdn_pos(pos_); I.gdn_pos_dirty = false; }
        // attention layers inside the graph (device-side position, constant-grid kernels) when the mixers support it: the only eager point left is the PLE gather.
        // STRATA_HALO_Q4: on in both exact and fast forms (attn_decode_dev runs the same kernels as attn_run at N=1); STRATA_HALO_Q4_ATTN_GRAPH=0 keeps attention eager
        const bool attn_in_graph = I.mix->decode_graph_ok() && !rcfg.attn_eager && (!I.halo || rcfg.halo_attn_graph);
        const bool use_lsa_buckets = attn_in_graph && strata::kernels::qsa_lsa_scan_enabled();
        const int64_t lsa_bucket_blocks = use_lsa_buckets
            ? strata::kernels::qsa_lsa_bucket_blocks(static_cast<int64_t>(pos_) + 1, static_cast<int64_t>(opt.max_ctx) / 4 + 2)
            : -1;
        I.mix->set_decode_active_blocks(lsa_bucket_blocks);
        if (attn_in_graph && !I.mix->set_decode_pos(pos_, s, err)) return false;
        int seg = 0;
        bool ok = true;
        auto run_seg = [&](auto&& body) -> bool {
            FixedVec<cudaGraphExec_t, 32>& gxv = use_lsa_buckets ? I.gx_bucket(lsa_bucket_blocks) : I.gx();
            if (static_cast<int>(gxv.size()) <= seg) gxv.resize(seg + 1, nullptr);
            if (!gxv[seg]) {
                if (!cu_ok(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "graph begin", err)) return false;
                const bool bok = body(s);
                cudaGraph_t g = nullptr;
                cudaError_t e = cudaStreamEndCapture(s, &g);
                if (!bok || e != cudaSuccess) { if (g) cudaGraphDestroy(g); if (e != cudaSuccess) err = std::string("graph end: ") + cudaGetErrorString(e); return false; }
                e = cudaGraphInstantiate(&gxv[seg], g, 0);
                cudaGraphDestroy(g);
                if (e != cudaSuccess) { err = std::string("graph instantiate: ") + cudaGetErrorString(e); return false; }
            }
            ++seg;
            return cu_ok(cudaGraphLaunch(gxv[seg - 1], s), "graph launch", err);
        };
        // the sequence of segments is the same for every token: each begins where the previous eager point ended
        bool first = true;   // the first segment starts with the embedding
        int il = 0;
        bool carry_sub1 = false;   // layer il's attention mixer has just run eagerly: its inject and the mlp half come first in the next segment
        while (il < c.n_layers && ok) {
            const bool is_ple = m_->layers[il].ple.present && I.ple;
            if (is_ple && !ple_collected) {   // the rows issued at the top of forward: wait for them now (the GPU is busy with the segments launched so far), upload, go on
                const auto tg1 = std::chrono::steady_clock::now();
                if (!I.ple->collect(I.ple_host.data(), err)) { err = "PLE collect: " + err; return false; }
                if (!cu_ok(cudaMemcpyAsync(I.ple_emb, I.ple_host.data(), static_cast<size_t>(c.ple_dim) * sizeof(float), cudaMemcpyHostToDevice, s), "ple H2D", err)) return false;
                g_ple_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tg1).count();
                ple_collected = true;
            }
            // one segment: [embed] [ple] ... layers ... up to (and including) the hc read of the next attention layer, or the end
            const int il0 = il;
            const bool carry = carry_sub1;
            const bool first_here = first;
            int stop_attn = -1;   // the attention layer that ends this segment
            FixedVec<int, 128> layers_here;
            for (int l = il; l < c.n_layers; ++l) {
                layers_here.push_back(l);
                if (!attn_in_graph && m_->layers[l].is_full && !(l == il && carry)) { stop_attn = l; break; }
                if (l + 1 < c.n_layers && m_->layers[l + 1].ple.present && I.ple) break;   // the next layer needs a PLE gather first
            }
            const int n_layers_here = static_cast<int>(layers_here.size());
            ok = run_seg([&](cudaStream_t st) -> bool {
                if (first_here) f_embed(st);
                if (is_ple) f_ple(il0, st);
                for (int k = 0; k < n_layers_here; ++k) {
                    const int l = layers_here[k];
                    const Layer& Ly = m_->layers[l];
                    if (!(k == 0 && carry)) {
                        f_hc_read(Ly.hc_attn, true, st);
                        if (Ly.is_full) {
                            if (!attn_in_graph) break;   // the segment ends before the attention mixer
                            if (!I.mix->attn_decode(l, I.x, I.xr, I.y, st, err)) return false;
                        } else if (!I.mix->gdn(l, I.x, I.xr, N, pos_, I.y, st, err)) {
                            return false;
                        }
                    }
                    f_inject_hc_read(Ly.hc_mlp, false, st);
                    const bool mi = rcfg.d_mi;
                    if (mi && Ly.hc_mlp.inject != nullptr) {   // moe_merge + hc_inject in one launch
                        f_moe(l, st, true);
                    } else {
                        f_moe(l, st);
                        f_inject(st);
                    }
                }
                if (stop_attn < 0 && layers_here[n_layers_here - 1] + 1 == c.n_layers) {
                    if (cs_active_ready || fused_lm_ok) {
                        // Keep mixer + fwht128 inside the captured N=1 graph; dispatch lm_head right after
                        // so live greedy/fused-Stage1/CS/full-logits modes never stale a graph!
                        f_hc_read(m_->mixer, false, st);
                        L::fwht128(I.x, I.xlast, 1, D, st);
                    } else {
                        f_final(st);
                    }
                }
                return true;
            });
            first = false;
            if (!ok) return false;
            if (stop_attn >= 0) {
                // eager attention mixer (position-dependent host arguments), then the next segment carries on with its inject
                if (!I.mix->attn(stop_attn, I.x, I.xr, N, pos_, I.y, s, err)) return false;
                carry_sub1 = true;
                il = stop_attn;
            } else {
                carry_sub1 = false;
                il = layers_here[n_layers_here - 1] + 1;
            }
        }
        if (!ok) return false;
        if ((cs_active_ready || fused_lm_ok) && n_logits == 1) {
            run_lm_head_n1_xlast(s);
        }
        if (n_logits > 0 && logits) {
            logits->resize(static_cast<size_t>(n_logits) * c.V);
            if (!cu_ok(cudaMemcpyAsync(logits->data(), I.lg, logits->size() * sizeof(float), cudaMemcpyDeviceToHost, s), "logits D2H", err)) return false;
        }
        if (n_logits > 0 && argmax_out) {
            if (!fused_argmax_done) {
                gpu::argmax_rows_q4(I.lg, n_logits, c.V, I.d_argmax, 0, s);
            }
            if (!cu_ok(cudaMemcpyAsync(argmax_out, I.d_argmax, n_logits * sizeof(int), cudaMemcpyDeviceToHost, s), "argmax D2H", err)) return false;
            if (I.halo && I.d_fin) {   // STRATA_HALO_Q4: the serve loop's finite check of the rows, without their logits D2H
                I.h_fin = 0;
                if (!fused_argmax_done) {
                    cudaMemsetAsync(I.d_fin, 0, sizeof(int), s);
                    k_halo_finite97<<<n_logits, 256, 0, s>>>(I.lg, c.V, I.d_fin);
                }
                if (!cu_ok(cudaMemcpyAsync(&I.h_fin, I.d_fin, sizeof(int), cudaMemcpyDeviceToHost, s), "finite flag D2H", err)) return false;
            }
        }
        if (!cu_ok(cudaStreamSynchronize(s), "forward", err)) return false;
        I.graph_ready = true;
        I.gdn_pos_dirty = true;
        for (int i = 0; i < N; ++i) { I.ple_ctx[0] = I.ple_ctx[1]; I.ple_ctx[1] = ids[i]; }
        pos_ += N;
        last_forward_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return true;
    }

    // ---- generic path (prefill, verify batches, capture, profile)
    if (I.gdn_pos_dirty) { I.mix->sync_gdn_pos(pos_); I.gdn_pos_dirty = false; }
    const bool batch_graph_env = rcfg.batch_graph;
    const bool batch_kfd_graphs = batch_graph_env && q4_kfd_replay_available() && I.graphs && I.batch && !I.seg && !embd_in &&
                                  N >= 2 && N <= 16 && n_logits == N && !opt.capture && !opt.profile && !m_->stager &&
                                  I.mix->batch_kfd_replay_ok();
    if (batch_kfd_graphs) {
        const bool want_argmax = (argmax_out != nullptr);
        const bool want_fin = want_argmax && I.halo && I.d_fin != nullptr;
        const bool batch_fused_argmax = want_argmax && (logits == nullptr) && fused_lm_ok && lg_fits_s1;
#if defined(STRATA_Q4_PLE_BATCH_BUILD)
        const bool split_ple = batch_ple_split && win_ple_pending && I.ple_layer > 0;
#else
        const bool split_ple = false;
#endif
        Impl::BatchGraphKey bkey{};
        bkey.B = N;
        bkey.cur = I.cur;
        bkey.topk_regime = I.mix->batch_topk_regime(N, I.bpos.data());
        bkey.flags = static_cast<uint8_t>((want_argmax ? 1u : 0u) | (want_fin ? 2u : 0u) |
                                          (split_ple ? 4u : 0u) | (batch_fused_argmax ? 8u : 0u));
        for (int i = 0; i < N; ++i) bkey.slots[i] = static_cast<int16_t>(I.bslot[i]);

        Impl::BatchGraphEntry* ent = nullptr;
        for (auto& e : I.batch_graphs) {
            if (e.key == bkey) { ent = &e; break; }
        }
        if (!ent) {
            if (I.batch_graphs.full()) {
                auto& old = I.batch_graphs.front();
                if (old.pre_exec) cudaGraphExecDestroy(old.pre_exec);
                if (old.post_exec) cudaGraphExecDestroy(old.post_exec);
                for (size_t i = 1; i < I.batch_graphs.size(); ++i) I.batch_graphs[i - 1] = I.batch_graphs[i];
                I.batch_graphs.pop_back();
            }
            I.batch_graphs.push_back(Impl::BatchGraphEntry{bkey, 0, nullptr, nullptr, -1, -1});
            ent = &I.batch_graphs.back();
        }

        if (ent->state == 0) {
            // First step for this (B, slot_tuple, cur, topk_regime) runs eagerly to warm up modules & scratch.
            ent->state = 1;
        } else if (ent->state == 1 || ent->state == 2) {
            if (!I.mix->prepare_batch_kfd(N, I.bslot.data(), I.bpos.data(), s, err)) return false;

            auto collect_batch_ple_h2d = [&]() -> bool {
#if defined(STRATA_Q4_PLE_BATCH_BUILD)
                win_ple_pending = false;
                if (!I.ple->collect_batch_raw(err)) { err = "PLE collect_batch_raw: " + err; return false; }
                const size_t total_rows = static_cast<size_t>(N) * strata::kernels::PLE_N_HEADS;
                const size_t rb = I.ple->row_bytes();
                return cu_ok(cudaMemcpyAsync(I.d_ple_raw, I.ple_raw_host.data(), total_rows * rb, cudaMemcpyHostToDevice, s), "ple raw H2D", err);
#else
                return true;
#endif
            };

            if (ent->state == 1) {
                const bool mi_gen_b = rcfg.d_mi;
                auto run_batch_layer = [&](int il, cudaStream_t st) -> bool {
                    const Layer& Ly = m_->layers[il];
                    if (Ly.ple.present && I.ple) f_ple(il, st);
                    f_hc_read(Ly.hc_attn, true, st);
                    const bool okm = Ly.is_full
                        ? I.mix->attn_batch(il, I.x, I.xr, N, I.bslot.data(), I.bpos.data(), I.y, st, err)
                        : I.mix->gdn_batch(il, I.x, I.xr, N, I.bslot.data(), I.bpos.data(), I.y, st, err);
                    if (!okm) return false;
                    f_inject_hc_read(Ly.hc_mlp, false, st);
                    const bool fuse_moe_inj = mi_gen_b && (Ly.hc_mlp.inject != nullptr);
                    f_moe(il, st, fuse_moe_inj, false, false);
                    if (!stage_err.empty()) { err = stage_err; return false; }
                    if (!fuse_moe_inj) f_inject(st);
                    return true;
                };
                auto capture_bgraph = [&](cudaGraphExec_t& ge, auto&& body) -> bool {
                    if (!cu_ok(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "batch graph begin", err)) return false;
                    const bool bok = body(s);
                    cudaGraph_t g = nullptr;
                    cudaError_t ce = cudaStreamEndCapture(s, &g);
                    if (!bok || ce != cudaSuccess) {
                        if (g) cudaGraphDestroy(g);
                        if (ce != cudaSuccess) err = std::string("batch graph end: ") + cudaGetErrorString(ce);
                        return false;
                    }
                    ce = cudaGraphInstantiate(&ge, g, 0);
                    cudaGraphDestroy(g);
                    if (ce != cudaSuccess) { err = std::string("batch graph instantiate: ") + cudaGetErrorString(ce); return false; }
                    return true;
                };
                auto bind_pos_subargs = [&](cudaGraphExec_t ge, int32_t& bid, size_t& pos_steps_hits) -> bool {
                    bid = -1;
                    pos_steps_hits = 0;
                    if (!ge) return true;
                    const uint32_t pbytes = static_cast<uint32_t>(N) * sizeof(int32_t);
                    const size_t npkts = q4_kfd_graph_kernel_count(ge);
                    for (size_t i = 0; i < npkts; ++i) {
                        const char* nm = q4_kfd_graph_kernel_name(ge, i);
                        if (!nm) continue;
                        if (std::strstr(nm, "k_halo_batch_pos_steps")) {
                            if (q4_kfd_graph_bind_subarg(ge, &bid, i, 0, 0u, pbytes) != hipSuccess) return false;
                            ++pos_steps_hits;
                        } else if (std::strstr(nm, "k_halo_kv_append_i8_slots")) {
                            if (q4_kfd_graph_bind_subarg(ge, &bid, i, 0, 640u, pbytes) != hipSuccess) return false;
                        } else if (std::strstr(nm, "k_halo_kv_append_fp16_slots")) {
                            if (q4_kfd_graph_bind_subarg(ge, &bid, i, 0, 384u, pbytes) != hipSuccess) return false;
                        } else if (std::strstr(nm, "k_halo_batch_ix_append")) {
                            if (q4_kfd_graph_bind_subarg(ge, &bid, i, 0, 768u, pbytes) != hipSuccess) return false;
                        }
                    }
                    return true;
                };
                auto body_pre = [&](cudaStream_t st) -> bool {
                    f_embed(st);
                    for (int il = 0; il < I.ple_layer; ++il) {
                        if (!run_batch_layer(il, st)) return false;
                    }
                    return true;
                };
                auto body_post = [&](cudaStream_t st) -> bool {
                    if (split_ple) {
#if defined(STRATA_Q4_PLE_BATCH_BUILD)
                        const size_t total_rows = static_cast<size_t>(N) * strata::kernels::PLE_N_HEADS;
                        const size_t rb = I.ple->row_bytes();
                        const unsigned tpb = static_cast<unsigned>((strata::kernels::PLE_HEAD_DIM + 31) & ~31);
                        k_ple_iq4nl_dequant<<<static_cast<unsigned>(total_rows), tpb, 0, st>>>(
                            I.d_ple_raw, static_cast<int>(rb), strata::kernels::PLE_HEAD_DIM, I.ple_emb);
#endif
                    } else {
                        f_embed(st);
                    }
                    for (int il = split_ple ? I.ple_layer : 0; il < c.n_layers; ++il) {
                        if (!run_batch_layer(il, st)) return false;
                    }
                    if (batch_fused_argmax) {
                        f_hc_read(m_->mixer, false, st);
                        L::fwht128(I.x, I.xlast, N, D, st);
                        if (want_fin) cudaMemsetAsync(I.d_fin, 0, sizeof(int), st);
                        if (!gpu::lm_head_s8t16_fused_stage1(m_->head.p, m_->head.rows, c.V, D,
                                                             I.xlast, N, 1,
                                                             I.lg, reinterpret_cast<int32_t*>(I.lg + 65536),
                                                             I.d_argmax, want_fin ? I.d_fin : nullptr,
                                                             lm_use_q8, st, m_->head.rows)) {
                            gemv_dense(m_->head, I.xlast, N, I.lg, c.V, st);
                            gpu::argmax_rows_q4(I.lg, N, c.V, I.d_argmax, 0, st);
                            if (want_fin) k_halo_finite97<<<N, 256, 0, st>>>(I.lg, c.V, I.d_fin);
                        }
                    } else {
                        f_final(st);
                        if (want_argmax) {
                            gpu::argmax_rows_q4(I.lg, N, c.V, I.d_argmax, 0, st);
                            if (want_fin) {
                                cudaMemsetAsync(I.d_fin, 0, sizeof(int), st);
                                k_halo_finite97<<<N, 256, 0, st>>>(I.lg, c.V, I.d_fin);
                            }
                        }
                    }
                    return true;
                };

                bool ok = true;
                if (split_ple) {
                    ok = capture_bgraph(ent->pre_exec, body_pre) &&
                         cu_ok(cudaGraphLaunch(ent->pre_exec, s), "batch pre graph launch", err) &&
                         collect_batch_ple_h2d() &&
                         capture_bgraph(ent->post_exec, body_post) &&
                         cu_ok(cudaGraphLaunch(ent->post_exec, s), "batch post graph launch", err);
                } else {
                    ok = capture_bgraph(ent->post_exec, body_post) &&
                         cu_ok(cudaGraphLaunch(ent->post_exec, s), "batch graph launch", err);
                }
                if (!ok) {
                    if (ent->pre_exec) { cudaGraphExecDestroy(ent->pre_exec); ent->pre_exec = nullptr; }
                    if (ent->post_exec) { cudaGraphExecDestroy(ent->post_exec); ent->post_exec = nullptr; }
                    ent->state = -1;
                    return false;
                }
                size_t n_attn = 0;
                for (int il = 0; il < c.n_layers; ++il) if (m_->layers[il].is_full) ++n_attn;
                size_t pre_hits = 0, post_hits = 0;
                if (bind_pos_subargs(ent->pre_exec, ent->pre_pos_bid, pre_hits) &&
                    bind_pos_subargs(ent->post_exec, ent->post_pos_bid, post_hits) &&
                    (pre_hits + post_hits) == n_attn) {
                    ent->state = 2;
                } else {
                    if (ent->pre_exec) { cudaGraphExecDestroy(ent->pre_exec); ent->pre_exec = nullptr; }
                    if (ent->post_exec) { cudaGraphExecDestroy(ent->post_exec); ent->post_exec = nullptr; }
                    ent->pre_pos_bid = ent->post_pos_bid = -1;
                    ent->state = -1;
                }
            } else {
                // Steady-state parameterized AQL replay: ~1-3 us in-place pos patch + single-doorbell launch!
                const size_t pbytes = static_cast<size_t>(N) * sizeof(int32_t);
                if (ent->pre_pos_bid >= 0 &&
                    !cu_ok(q4_kfd_graph_patch_bytes(ent->pre_exec, ent->pre_pos_bid, I.bpos.data(), pbytes), "batch pre pos patch", err)) {
                    return false;
                }
                if (ent->post_pos_bid >= 0 &&
                    !cu_ok(q4_kfd_graph_patch_bytes(ent->post_exec, ent->post_pos_bid, I.bpos.data(), pbytes), "batch post pos patch", err)) {
                    return false;
                }
                if (split_ple) {
                    if (!cu_ok(cudaGraphLaunch(ent->pre_exec, s), "batch pre graph launch", err)) return false;
                    if (!collect_batch_ple_h2d()) return false;
                    if (!cu_ok(cudaGraphLaunch(ent->post_exec, s), "batch post graph launch", err)) return false;
                } else {
                    if (!cu_ok(cudaGraphLaunch(ent->post_exec, s), "batch graph launch", err)) return false;
                }
                I.mix->batch_committed(I.bslot.data(), I.bpos.data(), N);
            }

            if (logits) {
                logits->resize(static_cast<size_t>(N) * c.V);
                if (!cu_ok(cudaMemcpyAsync(logits->data(), I.lg, logits->size() * sizeof(float), cudaMemcpyDeviceToHost, s), "logits D2H", err)) return false;
            }
            if (want_argmax) {
                if (!cu_ok(cudaMemcpyAsync(argmax_out, I.d_argmax, static_cast<size_t>(N) * sizeof(int), cudaMemcpyDeviceToHost, s), "argmax D2H", err)) return false;
                if (want_fin) {
                    I.h_fin = 0;
                    if (!cu_ok(cudaMemcpyAsync(&I.h_fin, I.d_fin, sizeof(int), cudaMemcpyDeviceToHost, s), "finite flag D2H", err)) return false;
                }
            }
            if (!cu_ok(cudaStreamSynchronize(s), "forward_batch graph", err)) return false;
            for (int i = 0; i < N; ++i) {
                const int k = I.bslot[i];
                int32_t* cx = k == I.cur ? I.ple_ctx : I.slots[k].ctx;
                cx[0] = cx[1];
                cx[1] = ids[i];
                if (k == I.cur) ++pos_; else ++I.slots[k].pos;
            }
            last_forward_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return true;
        }
    }
    f_embed(s);
    if (embd_fail) { err = "forward: the picture rows upload failed"; return false; }
    capture(-1, "embed", I.x, D);
    sec("embed");
    const bool halo_hc_pf_en = rcfg.halo_hc_pf;
    const bool halo_hc_bf16_en = rcfg.halo_hc_bf16;
    bool use_halo_hc_bf16 = I.halo == 2 && !no_fuse && halo_hc_pf_en && halo_hc_bf16_en &&
                            N >= d_wmma_min_n() && !opt.capture && !I.win_mode && !I.batch && !I.seg &&
                            D == 2048 && c.hc == 4 && c.hc_rank == 256 && (I.h_bf16 != nullptr || I.hn != nullptr) &&
                            I.rot != nullptr && I.u != nullptr && I.trot != nullptr;
    if (use_halo_hc_bf16) {
        for (int il = 0; il < c.n_layers && use_halo_hc_bf16; ++il) {
            const auto& ha = m_->layers[il].hc_attn;
            const auto& hm = m_->layers[il].hc_mlp;
            if (!ha.down.p || !ha.up.p || ha.down.code != ling32::kCodeS8KT16 || ha.up.code != ling32::kCodeS8KT16 ||
                !hm.down.p || !hm.up.p || hm.down.code != ling32::kCodeS8KT16 || hm.up.code != ling32::kCodeS8KT16)
                use_halo_hc_bf16 = false;
        }
    }
    uint16_t* halo_h_bf16 = use_halo_hc_bf16 ? (I.h_bf16 ? I.h_bf16 : reinterpret_cast<uint16_t*>(I.hn)) : nullptr;
    if (use_halo_hc_bf16) {
        gpu::hc_f32_to_bf16_halo(I.h, halo_h_bf16, static_cast<size_t>(N) * HD, s);
    }
    bool bf16_pending_scatter = false;
    const bool mi_gen = rcfg.d_mi;
    auto run_layer = [&](int il) -> bool {
        const Layer& Ly = m_->layers[il];
        if (opt.capture) capture(il, "h_in", I.h, HD);
        if (Ly.ple.present && I.ple) {
#if defined(STRATA_Q4_PLE_BATCH_BUILD)
            if (batch_ple_split && win_ple_pending) {
                win_ple_pending = false;
                if (!I.ple->collect_batch_raw(err)) { err = "PLE collect_batch_raw: " + err; return false; }
                const size_t total_rows = static_cast<size_t>(N) * strata::kernels::PLE_N_HEADS;
                const size_t rb = I.ple->row_bytes();
                if (!cu_ok(cudaMemcpyAsync(I.d_ple_raw, I.ple_raw_host.data(), total_rows * rb, cudaMemcpyHostToDevice, s), "ple raw H2D", err)) return false;
                const unsigned tpb = static_cast<unsigned>((strata::kernels::PLE_HEAD_DIM + 31) & ~31);
                k_ple_iq4nl_dequant<<<static_cast<unsigned>(total_rows), tpb, 0, s>>>(
                    I.d_ple_raw, static_cast<int>(rb), strata::kernels::PLE_HEAD_DIM, I.ple_emb);
            }
#endif
            if (use_halo_hc_bf16) {
                if (bf16_pending_scatter) { gpu::hc_inject_bf16_halo(halo_h_bf16, I.y, I.raw, c.hc, D, N, s); bf16_pending_scatter = false; }
                gpu::hc_bf16_to_f32_halo(halo_h_bf16, I.h, static_cast<size_t>(N) * HD, s);
            }
            f_ple(il, s);
            if (use_halo_hc_bf16) {
                gpu::hc_f32_to_bf16_halo(I.h, halo_h_bf16, static_cast<size_t>(N) * HD, s);
            }
            capture(il, "after_ple", I.h, HD);
            sec("ple");
        }
        bool attn_xr_i8 = false;
        if (use_halo_hc_bf16) {
            int8_t* xr_i8 = nullptr;
            float* xr_xs = nullptr;
            auto dense_i8_mat_ok = [](const DevMat& t) {
                return t.p != nullptr && t.rows > 8 &&
                       (t.code == 3 || t.code == 4 || t.code == 5 || t.code == 6 ||
                        (t.code == ling32::kCodeS8KT16 && (t.rows & 15) == 0));
            };
            const bool can_i8 = !I.seg && !I.batch && !opt.capture && N > d_gemv_nmax() &&
                                gpu::g_dense_tc_min_n > 0 && N >= gpu::g_dense_tc_min_n && rcfg.halo_pf_i8_ns == 1 &&
                                (Ly.is_full ? (dense_i8_mat_ok(Ly.attn.q) && dense_i8_mat_ok(Ly.attn.k) &&
                                               dense_i8_mat_ok(Ly.attn.v) && dense_i8_mat_ok(Ly.attn.ix_qk))
                                            : (dense_i8_mat_ok(Ly.gdn.qkv) && dense_i8_mat_ok(Ly.gdn.z))) &&
                                gpu::dense_ws_prepare_i8(static_cast<size_t>(N) * static_cast<size_t>(D), s, xr_i8, xr_xs);
            // Attention mixer never reads unrotated I.x; skipping I.x write on full-attn layers saves 8.4 MB/layer!
            float* attn_x_out = (Ly.is_full && !I.seg && !I.batch && !opt.capture) ? nullptr : I.x;
            gpu::hc_inject_read_prefill_halo_bf16(halo_h_bf16, bf16_pending_scatter ? I.y : nullptr, bf16_pending_scatter ? I.raw : nullptr,
                                                  Ly.hc_attn.norm, Ly.hc_attn.down.p, Ly.hc_attn.up.p, Ly.hc_attn.inject,
                                                  c.hc, D, c.hc_rank, c.eps, N, I.rot, I.u, I.t, I.trot, I.raw,
                                                  attn_x_out, can_i8 ? nullptr : I.xr, s, xr_i8, xr_xs);
            attn_xr_i8 = can_i8;
            bf16_pending_scatter = false;
        } else {
            f_hc_read(Ly.hc_attn, true, s);
        }
        sec("hc_pre");
        capture(il, "attn_x", I.x, D);
        const float* mix_xr = attn_xr_i8 ? nullptr : I.xr;
        const bool okm = I.seg ? (Ly.is_full ? I.mix->attn_seg(il, I.x, I.xr, N, static_cast<int>(I.sg_slot.size()), I.sg_slot.data(), I.sg_row0.data(), I.sg_n.data(), I.sg_pos.data(), I.y, s, err)
                                              : I.mix->gdn_seg(il, I.x, I.xr, N, static_cast<int>(I.sg_slot.size()), I.sg_slot.data(), I.sg_row0.data(), I.sg_n.data(), I.sg_pos.data(), I.y, s, err))
                         : I.batch ? (Ly.is_full ? I.mix->attn_batch(il, I.x, I.xr, N, I.bslot.data(), I.bpos.data(), I.y, s, err) : I.mix->gdn_batch(il, I.x, I.xr, N, I.bslot.data(), I.bpos.data(), I.y, s, err))
                                 : (Ly.is_full ? I.mix->attn(il, I.x, mix_xr, N, pos_, I.y, s, err) : I.mix->gdn(il, I.x, mix_xr, N, pos_, I.y, s, err));
        if (!okm) return false;
        capture(il, "mixer_y", I.y, D);
        sec(Ly.is_full ? "attn" : "gdn");
        bool mlp_xr_ready = false;
        bool mlp_xr_i8 = false;
        if (use_halo_hc_bf16) {
            const bool halo_moe_v3_chk = rcfg.halo_moe_v3;
            const bool halo_1s_chk = rcfg.halo_graph;
            int8_t* xr_i8 = nullptr;
            float* xr_xs = nullptr;
            const bool can_mlp_i8 = halo_moe_v3_chk && halo_1s_chk && rcfg.halo_pf_i8_ns == 1 && !I.seg && !I.batch && !opt.capture &&
                                    N >= std::max(4, d_wmma_min_n()) && gpu::g_dense_tc_min_n > 0 && N >= gpu::g_dense_tc_min_n &&
                                    Ly.moe.sh_gate.p && Ly.moe.sh_up.p &&
                                    Ly.moe.sh_gate.code == ling32::kCodeS8KT16 &&
                                    Ly.moe.sh_up.code == ling32::kCodeS8KT16 &&
                                    c.I_moe == 512 && c.n_exp <= 256 &&
                                    opt.moe_tc_min_n > 0 && I.moe.tc && I.moe.gw.perm && tc_codes_ok(*m_, I.moe) &&
                                    ((18 * I.moe.gw.code_stride) / 40 >= std::max(c.n_exp, (N * c.top_k) / 65 + 1)) &&
                                    static_cast<size_t>(N) * static_cast<size_t>(c.top_k) * static_cast<size_t>(c.I_moe) <= I.moe.gw.x_cap &&
                                    gpu::dense_ws_prepare_i8(static_cast<size_t>(N) * static_cast<size_t>(D), s, xr_i8, xr_xs);
            gpu::hc_inject_read_prefill_halo_bf16(halo_h_bf16, I.y, I.raw,
                                                  Ly.hc_mlp.norm, Ly.hc_mlp.down.p, Ly.hc_mlp.up.p, Ly.hc_mlp.inject,
                                                  c.hc, D, c.hc_rank, c.eps, N, I.rot, I.u, I.t, I.trot, I.raw,
                                                  I.x, can_mlp_i8 ? nullptr : I.xr, s, xr_i8, xr_xs);
            mlp_xr_ready = !can_mlp_i8;
            mlp_xr_i8 = can_mlp_i8;
        } else if (!opt.capture) {
            const bool fuse_mlp_xr = (I.halo == 2 && !no_fuse && halo_hc_pf_en && N >= d_wmma_min_n() &&
                                      Ly.hc_mlp.down.p && Ly.hc_mlp.up.p &&
                                      Ly.hc_mlp.down.code == ling32::kCodeS8KT16 && Ly.hc_mlp.up.code == ling32::kCodeS8KT16 &&
                                      D == 2048 && c.hc == 4 && c.hc_rank == 256);
            f_inject_hc_read(Ly.hc_mlp, fuse_mlp_xr, s);
            mlp_xr_ready = fuse_mlp_xr;
        } else {
            f_inject(s);
            capture(il, "h_attn", I.h, HD);
            f_hc_read(Ly.hc_mlp, false, s);
        }
        sec("hc_pre");
        capture(il, "mlp_x", I.x, D);
        const bool fuse_moe_inj = !opt.capture && !use_halo_hc_bf16 && mi_gen && (Ly.hc_mlp.inject != nullptr);
        f_moe(il, s, fuse_moe_inj, mlp_xr_ready, mlp_xr_i8);
        if (!stage_err.empty()) { err = stage_err; return false; }
        if (opt.capture) {
            capture(il, "moe_y", I.y, D);
            cudaStreamSynchronize(s);
            std::vector<int> ri(static_cast<size_t>(N) * c.top_k);
            std::vector<float> rwv(ri.size());
            cudaMemcpy(ri.data(), I.ridx, ri.size() * sizeof(int), cudaMemcpyDeviceToHost);
            cudaMemcpy(rwv.data(), I.rw, rwv.size() * sizeof(float), cudaMemcpyDeviceToHost);
            std::vector<float> rf(ri.begin(), ri.end());
            cap_["L" + std::to_string(il) + ".route_idx"] = std::move(rf);
            cap_["L" + std::to_string(il) + ".route_w"] = std::move(rwv);
        }
        if (use_halo_hc_bf16) {
            bf16_pending_scatter = true;
        } else if (!fuse_moe_inj) {
            f_inject(s);
        }
        capture(il, "h_out", I.h, HD);
        return true;
    };
    for (int il = 0; il < c.n_layers; ++il) {
        if (!run_layer(il)) return false;
    }
    if (use_halo_hc_bf16) {
        if (bf16_pending_scatter) { gpu::hc_inject_bf16_halo(halo_h_bf16, I.y, I.raw, c.hc, D, N, s); bf16_pending_scatter = false; }
        gpu::hc_bf16_to_f32_halo(halo_h_bf16, I.h, static_cast<size_t>(N) * HD, s);
    }
    if (!I.seg && n_logits >= 2 && n_logits <= gpu::kLmHeadFusedMaxN &&
        logits == nullptr && argmax_out != nullptr && fused_lm_ok && lg_fits_s1) {
        f_hc_read(m_->mixer, false, s);
        L::fwht128(I.x + static_cast<size_t>(N - n_logits) * D, I.xlast, n_logits, D, s);
        const bool want_fin = (I.halo != 0 && I.d_fin != nullptr);
        if (want_fin) cudaMemsetAsync(I.d_fin, 0, sizeof(int), s);
        if (gpu::lm_head_s8t16_fused_stage1(m_->head.p, m_->head.rows, c.V, D,
                                            I.xlast, n_logits, 1,
                                            I.lg, reinterpret_cast<int32_t*>(I.lg + 65536),
                                            I.d_argmax, want_fin ? I.d_fin : nullptr,
                                            lm_use_q8, s, m_->head.rows)) {
            fused_argmax_done = true;
        } else {
            gemv_dense(m_->head, I.xlast, n_logits, I.lg, c.V, s);
        }
    } else {
        f_final(s);
    }
    if (!I.hint.empty() && !opt.profile) {
        // The whole chunk is queued: kick GPU submission now and overlap next chunk's embed_tokens + PLE I/O while the GPU executes chunk k.
        (void) cudaStreamQuery(s);
        const int n2 = static_cast<int>(I.hint.size());
        if (n2 > 0 && n2 <= opt.max_tokens) {
            bool emb_started = false;
            std::string eerr;
            if (m_->embed_disk.active() && I.h_embstage_pre) {
                emb_started = m_->embed_disk.gather_rows_async(I.hint.data(), n2, I.h_embstage_pre, eerr);
            }
            if (I.ple && I.has_ple) {
                int32_t ctx[2] = {N >= 2 ? ids[N - 2] : I.ple_ctx[1], ids[N - 1]};
                I.pre_host.resize(I.ple_host.size());
                I.hash.rows(I.hint.data(), n2, ctx, I.pre_rows.data());
                std::string gerr;
                I.pre_valid = I.ple->gather_batch(I.pre_rows.data(), static_cast<size_t>(n2), I.pre_host.data(), gerr);
                I.pre_ids = I.hint;
                I.pre_ctx[0] = ctx[0];
                I.pre_ctx[1] = ctx[1];
            }
            if (emb_started) {
                I.emb_pre_valid = m_->embed_disk.gather_rows_wait(eerr);
                if (I.emb_pre_valid) I.emb_pre_ids = I.hint;
            }
        }
        I.hint.clear();
    }
    capture(c.n_layers, "mixer_out", I.x, D);
    sec("hc_final");
    if (n_logits > 0 && logits) {
        logits->resize(static_cast<size_t>(n_logits) * c.V);
        if (!cu_ok(cudaMemcpyAsync(logits->data(), I.lg, logits->size() * sizeof(float), cudaMemcpyDeviceToHost, s), "logits D2H", err)) return false;
    }
    if (n_logits > 0 && argmax_out) {
        if (!fused_argmax_done) {
            gpu::argmax_rows_q4(I.lg, n_logits, c.V, I.d_argmax, 0, s);
        }
        if (!cu_ok(cudaMemcpyAsync(argmax_out, I.d_argmax, n_logits * sizeof(int), cudaMemcpyDeviceToHost, s), "argmax D2H", err)) return false;
        if (I.halo && I.d_fin) {   // STRATA_HALO_Q4: the serve loop's finite check of the rows, without their logits D2H
            I.h_fin = 0;
            if (!fused_argmax_done) {
                cudaMemsetAsync(I.d_fin, 0, sizeof(int), s);
                k_halo_finite97<<<n_logits, 256, 0, s>>>(I.lg, c.V, I.d_fin);
            }
            if (!cu_ok(cudaMemcpyAsync(&I.h_fin, I.d_fin, sizeof(int), cudaMemcpyDeviceToHost, s), "finite flag D2H", err)) return false;
        }
    }
    if (!cu_ok(cudaStreamSynchronize(s), "forward", err)) return false;
    sec("head_sync");
    // PLE context: the last ngram - 1 tokens of the sequence
    if (I.seg) {   // n consecutive tokens of each segment's slot
        for (size_t j = 0; j < I.sg_slot.size(); ++j) {
            const int k = I.sg_slot[j];
            int32_t* cx = k == I.cur ? I.ple_ctx : I.slots[k].ctx;
            for (int i = 0; i < I.sg_n[j]; ++i) { cx[0] = cx[1]; cx[1] = ids[I.sg_row0[j] + i]; }
            if (k == I.cur) pos_ += I.sg_n[j]; else I.slots[k].pos += I.sg_n[j];
        }
    } else if (I.batch) {   // one token of each slot: that slot's context and position advance
        for (int i = 0; i < N; ++i) {
            const int k = I.bslot[i];
            int32_t* cx = k == I.cur ? I.ple_ctx : I.slots[k].ctx;
            cx[0] = cx[1];
            cx[1] = ids[i];
            if (k == I.cur) ++pos_; else ++I.slots[k].pos;
        }
    } else {
        for (int i = 0; i < N; ++i) { I.ple_ctx[0] = I.ple_ctx[1]; I.ple_ctx[1] = ids[i]; }
        pos_ += N;
    }
    last_forward_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

// ---- --parallel: one decode step of B sequences.  Row r runs ids[r] in slot slots[r] (distinct slots) at that slot's next position; the dense, hyper-connection, router and expert work
// is one batch over the B rows, the GDN / attention recurrences run per slot.  Returns the logits of every row (logits [B][V]) and / or the greedy token of every row.
bool Q4Engine::forward_batch(const int* slots, const int* ids, int B, std::vector<float>* logits, std::string& err, int* argmax_out) {
    Impl& I = *p_;
    if (I.nslots < 2) { err = "forward_batch: the engine has one slot (--parallel N)"; return false; }
    if (B < 1 || B > I.nslots || B > opt.max_tokens || B > opt.logits_rows) { err = "forward_batch: B must be 1.." + std::to_string(std::min(I.nslots, std::min(opt.max_tokens, opt.logits_rows))); return false; }
    if (I.spec_open) { err = "forward_batch: a speculative window is open"; return false; }
    I.bslot.assign(slots, slots + B);
    I.bpos.resize(B);
    for (int i = 0; i < B; ++i) {
        const int k = slots[i];
        if (k < 0 || k >= I.nslots) { err = "forward_batch: slot out of range"; return false; }
        for (int j = 0; j < i; ++j) if (slots[j] == k) { err = "forward_batch: a slot twice"; return false; }
        I.bpos[i] = slot_pos(k);
        if (I.bpos[i] + 1 > opt.max_ctx) { err = "forward_batch: context full in slot " + std::to_string(k); return false; }
    }
    I.pre_valid = false;
    I.emb_pre_valid = false;
    I.hint.clear();
    // the routed experts of a batched step: the tensor-core grouped kernels from 8 rows (the scalar grouped ones are slow for 16..63 rows: 16 slots 141 -> 206 tok/s, 32 slots 226 -> 380);
    // an explicit STRATA_Q4_MOE_TC_MIN_N keeps the user's value
    static const bool tc_env = std::getenv("STRATA_Q4_MOE_TC_MIN_N") != nullptr;
    const int tc_saved = I.moe.tc_min_n;
    if (!tc_env && B >= 8) I.moe.tc_min_n = std::min(tc_saved, 8);
    I.batch = true;
    const bool ok = forward(ids, B, B, logits, err, argmax_out);
    I.batch = false;
    I.moe.tc_min_n = tc_saved;
    return ok;
}

// ---- --parallel: the joint read of several prompts (BCO).  Segment j = lens[j] consecutive tokens of slot slots[j] (distinct) from that slot's position; ids holds the segments one after the other.
// The dense, hyper-connection, router and expert work is one pass over all the rows (each routed expert is read once for every prompt); the recurrences / attention run per segment on the slot's state.
// logits [n][V] = the logits of the last token of each segment with want[j] != 0, in segment order.
bool Q4Engine::forward_segments(const int* slots, const int* lens, const int* want, int nseg, const int* ids, std::vector<float>* logits, std::string& err) {
    Impl& I = *p_;
    if (I.nslots < 2) { err = "forward_segments: the engine has one slot (--parallel N)"; return false; }
    if (I.spec_open) { err = "forward_segments: a speculative window is open"; return false; }
    if (nseg < 1) { err = "forward_segments: no segment"; return false; }
    int N = 0, nl = 0;
    I.sg_slot.assign(slots, slots + nseg);
    I.sg_n.assign(lens, lens + nseg);
    I.sg_row0.resize(nseg);
    I.sg_pos.resize(nseg);
    I.sg_lrow.clear();
    for (int j = 0; j < nseg; ++j) {
        const int k = slots[j];
        if (k < 0 || k >= I.nslots) { err = "forward_segments: slot out of range"; return false; }
        for (int i = 0; i < j; ++i) if (slots[i] == k) { err = "forward_segments: a slot twice"; return false; }
        if (lens[j] < 1) { err = "forward_segments: an empty segment"; return false; }
        I.sg_row0[j] = N;
        I.sg_pos[j] = slot_pos(k);
        N += lens[j];
        if (I.sg_pos[j] + lens[j] > opt.max_ctx) { err = "forward_segments: context full in slot " + std::to_string(k); return false; }
        if (want[j]) I.sg_lrow.push_back(N - 1);
    }
    nl = static_cast<int>(I.sg_lrow.size());
    if (N > opt.max_tokens) { err = "forward_segments: " + std::to_string(N) + " tokens in one pass (at most " + std::to_string(opt.max_tokens) + ")"; return false; }
    if (nl > opt.logits_rows) { err = "forward_segments: too many logits rows"; return false; }
    I.pre_valid = false;
    I.emb_pre_valid = false;
    I.hint.clear();
    I.batch = true;
    I.seg = true;
    const bool ok = forward(ids, N, nl, nl > 0 ? logits : nullptr, err, nullptr);
    I.seg = false;
    I.batch = false;
    return ok;
}

bool Q4Engine::window_ok(int N) const {
    if (!m_ || !p_->mix || p_->cur != 0 || !p_->graphs || N < 2 || N > 16 || N > opt.max_tokens || !p_->mix->window_graph_ok(N)) return false;
    return N <= opt.logits_rows;
}

int Q4Engine::wide_window_max() const {
    return window_ok(16) ? 16 : 0;
}

bool Q4Engine::spec_launch(const int* ids, int N, std::string& err, bool sample) {
    Impl& I = *p_;
    if (!window_ok(N) || (sample && N > opt.logits_rows)) { err = "spec_launch: no window graphs for N = " + std::to_string(N); return false; }
    if (I.spec_open) { err = "spec_launch: the eager window was not committed"; return false; }
    I.spec_pos0 = pos_;
    I.spec_ids.assign(ids, ids + N);
    I.win_req = true;
    I.win_sample = sample;
    const bool ok = forward(ids, N, N, nullptr, err, nullptr);
    I.win_sample = false;
    I.win_n = N;
    return ok;
}

bool Q4Engine::spec_logits(float* host, int N, std::string& err) {
    Impl& I = *p_;
    return cu_ok(cudaMemcpyAsync(host, I.lg, static_cast<size_t>(N) * m_->cfg.V * sizeof(float), cudaMemcpyDeviceToHost, I.s), "window logits D2H", err) && cu_ok(cudaStreamSynchronize(I.s), "window logits", err);
}

// the commit of a sampling window with the host's accepted count: d_keep and the token that follows the kept rows (the drafter's refresh reads it from the argmax slots) go in
bool Q4Engine::spec_commit_keep(int keep, int next_tok, std::string& err) {
    Impl& I = *p_;
    const int N = I.win_n;
    if (keep < 1 || keep > N) { err = "spec_commit_keep: keep out of range"; return false; }
    cudaStream_t s = I.s;
    if (!cu_ok(cudaMemcpyAsync(I.d_keep, &keep, sizeof(int), cudaMemcpyHostToDevice, s), "keep H2D", err) ||
        !cu_ok(cudaMemcpyAsync(I.d_argmax + (keep - 1), &next_tok, sizeof(int), cudaMemcpyHostToDevice, s), "next token H2D", err))
        return false;
    return spec_commit_dev(err);
}

bool Q4Engine::spec_commit_dev(std::string& err) {
    Impl& I = *p_;
    const int N = I.win_n;
    const Q4Cfg& c = m_->cfg;
    cudaStream_t s = I.s;
    auto body = [&](cudaStream_t st) -> bool {
        if (!I.mix->commit_window(N, I.d_keep, st, err)) return false;
        if (I.ple && I.has_ple) gpu::ple_hist_commit(I.ple_gvn, I.ple_hist, I.ple_tmp, I.d_keep, c.hcD(), c.ple_conv_k, c.ngram, st);
        if (I.capture_win_ridx && I.d_win_ridx && I.d_commit_ridx) {
            gpu::gather_commit_ridx_u8(I.d_win_ridx, nullptr, I.d_keep, N, c.n_layers * c.top_k, I.d_commit_ridx, st);
        }
        return true;
    };
    bool ok = true;
    const bool precap_only = I.win_precapture_only;
    const bool kfd_direct_cap = (q4_kfd_replay_available() != 0);
    if (precap_only) {
        if (I.graphs && I.win_stateCS[N] != 2) {
            if (!cu_ok(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "commit graph begin", err)) return false;
            const bool bok = body(s);
            cudaGraph_t g = nullptr;
            cudaError_t e = cudaStreamEndCapture(s, &g);
            if (!bok || e != cudaSuccess) { if (g) cudaGraphDestroy(g); if (e != cudaSuccess) err = std::string("commit graph end: ") + cudaGetErrorString(e); return false; }
            e = cudaGraphInstantiate(&I.gcomS[N], g, 0);
            cudaGraphDestroy(g);
            if (e != cudaSuccess) { err = std::string("commit graph instantiate: ") + cudaGetErrorString(e); return false; }
            I.win_stateCS[N] = 2;
        }
        return true;
    }
    if (!I.graphs || (!kfd_direct_cap && I.win_stateCS[N] == 0)) {
        I.last_spec_was_cold = true;
        ok = body(s);
        if (ok && I.graphs) I.win_stateCS[N] = 1;
    } else {
        if (I.win_stateCS[N] != 2) {
            I.last_spec_was_cold = true;
            if (!cu_ok(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "commit graph begin", err)) return false;
            const bool bok = body(s);
            cudaGraph_t g = nullptr;
            cudaError_t e = cudaStreamEndCapture(s, &g);
            if (!bok || e != cudaSuccess) { if (g) cudaGraphDestroy(g); if (e != cudaSuccess) err = std::string("commit graph end: ") + cudaGetErrorString(e); return false; }
            e = cudaGraphInstantiate(&I.gcomS[N], g, 0);
            cudaGraphDestroy(g);
            if (e != cudaSuccess) { err = std::string("commit graph instantiate: ") + cudaGetErrorString(e); return false; }
            I.win_stateCS[N] = 2;
        }
        ok = cu_ok(cudaGraphLaunch(I.gcomS[N], s), "commit graph launch", err);
    }
    if (ok && I.capture_win_ridx && I.d_commit_ridx && I.h_commit_ridx) {
        ok = cu_ok(cudaMemcpyAsync(I.h_commit_ridx, I.d_commit_ridx, static_cast<size_t>(N) * c.n_layers * c.top_k, cudaMemcpyDeviceToHost, s), "commit ridx D2H", err);
    }
    return ok;
}

bool Q4Engine::spec_launch_tree(const int* ids, const int* parent, const int* depth,
                                const int* gdn_save, const int* gdn_load, const int* anc256,
                                int N, std::string& err, bool sample) {
    Impl& I = *p_;
    if (!window_ok(N) || N < 2 || N > 16 || (sample && N > opt.logits_rows)) {
        err = "spec_launch_tree: no window graphs for N = " + std::to_string(N);
        return false;
    }
    if (I.spec_open) { err = "spec_launch_tree: an eager window is open"; return false; }
    I.spec_pos0 = pos_;
    I.spec_ids.assign(ids, ids + N);
    std::memset(I.h_tree_meta, 0, sizeof(Impl::Tree16MetaPod));
    for (int i = 0; i < 16; ++i) {
        I.h_tree_meta->parent[i] = (i < N) ? parent[i] : -1;
        I.h_tree_meta->depth[i] = (i < N) ? depth[i] : 0;
        I.h_tree_meta->gdn_save[i] = (i < N) ? gdn_save[i] : -1;
        I.h_tree_meta->gdn_load[i] = (i < N) ? gdn_load[i] : -1;
        I.win_tree_parent_host[i] = (i < N) ? parent[i] : -1;
    }
    std::memcpy(I.h_tree_meta->anc, anc256, 256 * sizeof(int32_t));
    I.win_req = true;
    I.win_tree_req = true;
    I.win_sample = sample;
    const bool ok = forward(ids, N, N, nullptr, err, nullptr);
    I.win_sample = false;
    I.win_tree_req = false;
    I.win_n = N;
    return ok;
}

bool Q4Engine::spec_commit_tree_dev(std::string& err) {
    Impl& I = *p_;
    const int N = I.win_n;
    const Q4Cfg& c = m_->cfg;
    cudaStream_t s = I.s;
    auto body = [&](cudaStream_t st) -> bool {
        if (!I.mix->commit_window_tree(N, I.d_win_slots, I.d_keep, st, err)) return false;
        if (I.ple && I.has_ple) gpu::ple_hist_commit_tree(I.ple_gvn, I.ple_hist, I.ple_tmp, I.d_win_slots, I.d_keep, c.hcD(), c.ple_conv_k, c.ngram, st);
        if (I.capture_win_ridx && I.d_win_ridx && I.d_commit_ridx) {
            gpu::gather_commit_ridx_u8(I.d_win_ridx, I.d_win_slots, I.d_keep, N, c.n_layers * c.top_k, I.d_commit_ridx, st);
        }
        return true;
    };
    bool ok = true;
    const bool precap_only = I.win_precapture_only;
    const bool kfd_direct_cap = (q4_kfd_replay_available() != 0);
    if (precap_only) {
        if (I.graphs && I.win_tree_stateCS[N] != 2) {
            if (!cu_ok(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "commit tree graph begin", err)) return false;
            const bool bok = body(s);
            cudaGraph_t g = nullptr;
            cudaError_t e = cudaStreamEndCapture(s, &g);
            if (!bok || e != cudaSuccess) { if (g) cudaGraphDestroy(g); if (e != cudaSuccess) err = std::string("commit tree graph end: ") + cudaGetErrorString(e); return false; }
            e = cudaGraphInstantiate(&I.gcom_tree[N], g, 0);
            cudaGraphDestroy(g);
            if (e != cudaSuccess) { err = std::string("commit tree graph instantiate: ") + cudaGetErrorString(e); return false; }
            I.win_tree_stateCS[N] = 2;
        }
        return true;
    }
    if (!I.graphs || (!kfd_direct_cap && I.win_tree_stateCS[N] == 0)) {
        I.last_spec_was_cold = true;
        ok = body(s);
        if (ok && I.graphs) I.win_tree_stateCS[N] = 1;
    } else {
        if (I.win_tree_stateCS[N] != 2) {
            I.last_spec_was_cold = true;
            if (!cu_ok(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "commit tree graph begin", err)) return false;
            const bool bok = body(s);
            cudaGraph_t g = nullptr;
            cudaError_t e = cudaStreamEndCapture(s, &g);
            if (!bok || e != cudaSuccess) { if (g) cudaGraphDestroy(g); if (e != cudaSuccess) err = std::string("commit tree graph end: ") + cudaGetErrorString(e); return false; }
            e = cudaGraphInstantiate(&I.gcom_tree[N], g, 0);
            cudaGraphDestroy(g);
            if (e != cudaSuccess) { err = std::string("commit tree graph instantiate: ") + cudaGetErrorString(e); return false; }
            I.win_tree_stateCS[N] = 2;
        }
        ok = cu_ok(cudaGraphLaunch(I.gcom_tree[N], s), "commit tree graph launch", err);
    }
    if (ok && I.capture_win_ridx && I.d_commit_ridx && I.h_commit_ridx) {
        ok = cu_ok(cudaMemcpyAsync(I.h_commit_ridx, I.d_commit_ridx, static_cast<size_t>(N) * c.n_layers * c.top_k, cudaMemcpyDeviceToHost, s), "commit tree ridx D2H", err);
    }
    return ok;
}

void Q4Engine::spec_finish_tree(const int* win_slots, int keep) {
    Impl& I = *p_;
    const int n_ids = static_cast<int>(I.spec_ids.size());
    for (int i = 0; i < keep; ++i) {
        const int slot = win_slots ? win_slots[i] : i;
        if (slot >= 0 && slot < n_ids) {
            I.ple_ctx[0] = I.ple_ctx[1];
            I.ple_ctx[1] = I.spec_ids[slot];
        }
    }
    I.mix->window_committed(I.spec_pos0, keep);
    pos_ = I.spec_pos0 + keep;
    I.gdn_pos_dirty = false;
    if (I.cur >= 0 && I.cur < I.nslots) I.slots[I.cur].has_xlast = false;
    I.last_spec_win_row = (keep > 0) ? (win_slots ? win_slots[keep - 1] : (keep - 1)) : -1;
}

Q4Engine::TreeDev Q4Engine::tree_dev() const {
    if (!p_ || !p_->d_tree_meta) return TreeDev{nullptr, nullptr, nullptr, nullptr, nullptr};
    return TreeDev{p_->d_tree_meta->parent, p_->d_tree_meta->depth, p_->d_tree_meta->anc, p_->d_win_slots, p_->d_bonus_tok};
}

void Q4Engine::set_capture_win_ridx(bool on) {
    if (!p_) return;
    if (p_->capture_win_ridx != on) {
        p_->capture_win_ridx = on;
        p_->destroy_window_graphs();
    }
}
bool Q4Engine::capture_win_ridx() const { return p_ && p_->capture_win_ridx; }
const uint8_t* Q4Engine::commit_ridx_host() const { return p_ ? p_->h_commit_ridx : nullptr; }

bool Q4Engine::spec_last_was_cold() const { return p_ && p_->last_spec_was_cold; }

bool Q4Engine::precapture_window_graphs(const int* ns, int count, bool include_sampled, bool include_tree, std::string& err) {
    if (!p_ || !m_ || !ns || count <= 0) return true;
    Impl& I = *p_;
    if (!I.graphs || opt.profile || m_->stager || !q4_kfd_replay_available()) return true;
    struct Guard {
        Impl& I;
        ~Guard() { I.win_precapture_only = false; I.win_req = false; I.win_tree_req = false; I.win_sample = false; }
    } guard{I};
    for (int i = 0; i < count; ++i) {
        const int n = ns[i];
        if (!window_ok(n)) continue;
        // Greedy linear verify + commit
        I.win_precapture_only = true;
        I.win_req = true;
        I.win_tree_req = false;
        I.win_sample = false;
        if (!forward(nullptr, n, n, nullptr, err, nullptr)) return false;
        // Sampled linear verify + commit
        if (include_sampled && n <= opt.logits_rows) {
            I.win_precapture_only = true;
            I.win_req = true;
            I.win_tree_req = false;
            I.win_sample = true;
            if (!forward(nullptr, n, n, nullptr, err, nullptr)) return false;
            I.win_n = n;
            I.win_precapture_only = true;
            if (!spec_commit_dev(err)) return false;
        }
        // Optional tree verify + commit
        if (include_tree && n <= 16) {
            I.win_precapture_only = true;
            I.win_req = true;
            I.win_tree_req = true;
            I.win_sample = false;
            if (!forward(nullptr, n, n, nullptr, err, nullptr)) return false;
            if (include_sampled && n <= opt.logits_rows) {
                I.win_precapture_only = true;
                I.win_req = true;
                I.win_tree_req = true;
                I.win_sample = true;
                if (!forward(nullptr, n, n, nullptr, err, nullptr)) return false;
                I.win_n = n;
                I.win_precapture_only = true;
                if (!spec_commit_tree_dev(err)) return false;
            }
        }
    }
    return true;
}

namespace {
void calc_bench_stats(std::vector<double>& samples, double& mean_out, double& med_out, double& iqr_out) {
    if (samples.empty()) { mean_out = med_out = iqr_out = 0.0; return; }
    double sum = 0.0;
    for (double v : samples) sum += v;
    mean_out = sum / static_cast<double>(samples.size());
    std::sort(samples.begin(), samples.end());
    auto pct = [&](double q) -> double {
        const double idx = q * static_cast<double>(samples.size() - 1);
        const size_t lo = static_cast<size_t>(idx);
        const size_t hi = std::min(samples.size() - 1, lo + 1);
        const double f = idx - static_cast<double>(lo);
        return samples[lo] * (1.0 - f) + samples[hi] * f;
    };
    med_out = pct(0.50);
    iqr_out = pct(0.75) - pct(0.25);
}

bool prefill_to_pos(Q4Engine& eng, const int* prompt, int prompt_len, int target_pos, int& cur_tok, std::string& err) {
    eng.reset();
    if (!prompt || prompt_len <= 0) { err = "bench: empty prompt"; return false; }
    const int want_total = std::max(prompt_len, target_pos);
    if (want_total + 32 >= eng.opt.max_ctx) { err = "bench: pos0 exceeds max_ctx"; return false; }
    std::vector<int> chunk_buf(static_cast<size_t>(std::max(1, eng.opt.max_tokens)));
    int done = 0;
    while (done < want_total) {
        const int n = std::min(eng.opt.max_tokens, want_total - done);
        for (int i = 0; i < n; ++i) chunk_buf[i] = prompt[(done + i) % prompt_len];
        const bool last = (done + n == want_total);
        if (!eng.forward(chunk_buf.data(), n, last ? 1 : 0, nullptr, err, last ? &cur_tok : nullptr)) return false;
        done += n;
    }
    return true;
}
}  // namespace

bool Q4Engine::bench_window(const int* prompt, int prompt_len, const int* ns, int n_count,
                            int pos0, int reps, bool sample, std::string& report_out, std::string& err) {
    if (!p_ || !m_ || !prompt || prompt_len <= 0 || !ns || n_count <= 0) { err = "bench_window: invalid args"; return false; }
    const int eff_reps = std::max(1, reps);
    const int eff_pos0 = std::max(prompt_len, pos0);
    int maxn = 2;
    for (int i = 0; i < n_count; ++i) maxn = std::max(maxn, ns[i]);
    const int G = (eff_reps + 3) * maxn + 8;

    int cur = -1;
    if (!prefill_to_pos(*this, prompt, prompt_len, eff_pos0, cur, err)) return false;
    std::vector<int> g;
    g.reserve(static_cast<size_t>(G));
    g.push_back(cur);
    for (int i = 1; i < G; ++i) {
        int nxt = -1;
        if (!forward(&cur, 1, 1, nullptr, err, &nxt)) return false;
        cur = nxt;
        g.push_back(cur);
    }
    char line[256];
    {
        if (!prefill_to_pos(*this, prompt, prompt_len, eff_pos0, cur, err)) return false;
        const auto t0 = std::chrono::steady_clock::now();
        int nxt = -1;
        for (int i = 0; i < 64; ++i) {
            if (!forward(&cur, 1, 1, nullptr, err, &nxt)) return false;
            cur = nxt;
        }
        const double plain_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 64.0;
        std::snprintf(line, sizeof line, "bench: plain decode step %.3f ms (pos=%d)\n", plain_ms, eff_pos0);
        report_out += line;
    }
    const char* mode_str = sample ? "sampled" : "greedy";
    for (int ni = 0; ni < n_count; ++ni) {
        const int n = ns[ni];
        if (n < 2 || n > 16 || !window_ok(n)) {
            std::snprintf(line, sizeof line, "bench: window N=%d not available\n", n);
            report_out += line;
            continue;
        }
        if (!prefill_to_pos(*this, prompt, prompt_len, eff_pos0, cur, err)) return false;
        size_t at = 0;
        int full = 0;
        std::vector<double> times;
        times.reserve(static_cast<size_t>(eff_reps));
        for (int r = 0; r < eff_reps + 2; ++r) {
            if (at + static_cast<size_t>(n) >= g.size()) break;
            const auto t0 = std::chrono::steady_clock::now();
            if (!spec_launch(g.data() + at, n, err, sample)) return false;
            if (sample) {
                const int next_tok = g[at + static_cast<size_t>(n)];
                if (!spec_commit_keep(n, next_tok, err)) return false;
            }
            if (!cu_ok(cudaStreamSynchronize(stream()), "bench_window sync", err)) return false;
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            int keep = n;
            if (!sample) {
                if (!cu_ok(cudaMemcpy(&keep, spec_dev().keep, sizeof(int), cudaMemcpyDeviceToHost), "bench_window keep", err)) return false;
            }
            spec_finish(keep);
            at += static_cast<size_t>(std::max(1, keep));
            if (r >= 2) {
                times.push_back(ms);
                full += (keep == n);
            }
        }
        double mean_ms = 0.0, med_ms = 0.0, iqr_ms = 0.0;
        calc_bench_stats(times, mean_ms, med_ms, iqr_ms);
        std::snprintf(line, sizeof line,
                      "bench: window N=%d: %.3f ms per window over %d windows (%d fully accepted) pos=%d mode=%s median_ms=%.3f iqr_ms=%.3f\n",
                      n, mean_ms, static_cast<int>(times.size()), full, eff_pos0, mode_str, med_ms, iqr_ms);
        report_out += line;
    }
    return true;
}

bool Q4Engine::bench_tree_window(const int* prompt, int prompt_len, const int* ns, int n_count,
                                 int pos0, int reps, bool sample, std::string& report_out, std::string& err) {
    if (!p_ || !m_ || !prompt || prompt_len <= 0 || !ns || n_count <= 0) { err = "bench_tree_window: invalid args"; return false; }
    const int eff_reps = std::max(1, reps);
    const int eff_pos0 = std::max(prompt_len, pos0);
    const int V = vocab();
    int maxn = 2;
    for (int i = 0; i < n_count; ++i) maxn = std::max(maxn, ns[i]);
    const int G = (eff_reps + 3) * maxn + 8;

    int cur = -1;
    if (!prefill_to_pos(*this, prompt, prompt_len, eff_pos0, cur, err)) return false;
    std::vector<int> g;
    g.reserve(static_cast<size_t>(G));
    g.push_back(cur);
    for (int i = 1; i < G; ++i) {
        int nxt = -1;
        if (!forward(&cur, 1, 1, nullptr, err, &nxt)) return false;
        cur = nxt;
        g.push_back(cur);
    }

    char line[256];
    const char* mode_str = sample ? "sampled" : "greedy";
    for (int ni = 0; ni < n_count; ++ni) {
        const int n = ns[ni];
        if (n < 2 || n > 16 || !window_ok(n)) {
            std::snprintf(line, sizeof line, "bench: tree_window N=%d not available\n", n);
            report_out += line;
            continue;
        }
        const char* shape_str = (n == 4) ? "2x2" : ((n == 6) ? "3x2" : ((n == 8) ? "4x2" : ((n == 2) ? "1x1" : "2-arm")));
        const int arm_a = (n == 2) ? 1 : ((n + 1) / 2);   // nodes in arm A excluding root 0 (e.g. N=4->2, N=6->3, N=8->4)
        const int arm_b = n - 1 - arm_a;                  // nodes in arm B excluding root 0 (e.g. N=4->1, N=6->2, N=8->3)

        if (!prefill_to_pos(*this, prompt, prompt_len, eff_pos0, cur, err)) return false;
        size_t at = 0;
        std::vector<double> times;
        times.reserve(static_cast<size_t>(eff_reps));
        for (int r = 0; r < eff_reps + 2; ++r) {
            if (at + static_cast<size_t>(arm_a + 2) >= g.size()) break;
            Tree16Host tr;
            tr.clear();
            tr.n = n;
            tr.token_id[0] = g[at];
            tr.parent[0] = -1;
            int idx = 1;
            for (int k = 1; k <= arm_a; ++k) {
                tr.token_id[idx] = g[at + static_cast<size_t>(k)];
                tr.parent[idx] = (k == 1) ? 0 : (idx - 1);
                ++idx;
            }
            for (int k = 1; k <= arm_b; ++k) {
                tr.token_id[idx] = (g[at + static_cast<size_t>(k)] + 17 + k) % std::min(V, 30000);
                tr.parent[idx] = (k == 1) ? 0 : (idx - 1);
                ++idx;
            }
            tr.finalize_hld_dfs(m_->cfg.ple_conv_k, m_->cfg.ngram);

            const auto t0 = std::chrono::steady_clock::now();
            if (!spec_launch_tree(tr.token_id, tr.parent, tr.depth, tr.gdn_save, tr.gdn_load, &tr.anc[0][0], n, err, sample)) return false;
            int keep = 1;
            int win_slots[16] = {};
            if (sample) {
                // Commit root-only path on sampled micro-bench so tree commit kernel is included in window timing.
                const TreeDev td = tree_dev();
                const int bonus = g[at + 1];
                if (!cu_ok(cudaMemcpyAsync(keep_dev(), &keep, sizeof(int), cudaMemcpyHostToDevice, stream()), "bench_tree keep H2D", err) ||
                    !cu_ok(cudaMemcpyAsync(td.win_slots, win_slots, sizeof(win_slots), cudaMemcpyHostToDevice, stream()), "bench_tree slots H2D", err) ||
                    !cu_ok(cudaMemcpyAsync(td.bonus_tok, &bonus, sizeof(int), cudaMemcpyHostToDevice, stream()), "bench_tree bonus H2D", err) ||
                    !spec_commit_tree_dev(err)) return false;
            }
            if (!cu_ok(cudaStreamSynchronize(stream()), "bench_tree sync", err)) return false;
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (!sample) {
                const TreeDev td = tree_dev();
                if (!cu_ok(cudaMemcpy(&keep, spec_dev().keep, sizeof(int), cudaMemcpyDeviceToHost), "bench_tree keep D2H", err) ||
                    !cu_ok(cudaMemcpy(win_slots, td.win_slots, sizeof(win_slots), cudaMemcpyDeviceToHost), "bench_tree slots D2H", err)) return false;
            }
            spec_finish_tree(win_slots, keep);
            at += static_cast<size_t>(std::max(1, keep));
            if (r >= 2) times.push_back(ms);
        }
        double mean_ms = 0.0, med_ms = 0.0, iqr_ms = 0.0;
        calc_bench_stats(times, mean_ms, med_ms, iqr_ms);
        std::snprintf(line, sizeof line,
                      "bench: tree_window N=%d shape=%s: %.3f ms per window over %d windows pos=%d mode=%s median_ms=%.3f iqr_ms=%.3f\n",
                      n, shape_str, mean_ms, static_cast<int>(times.size()), eff_pos0, mode_str, med_ms, iqr_ms);
        report_out += line;
    }
    return true;
}

void Q4Engine::prefetch_ple_node(const int32_t* tree_toks, const int32_t* tree_parent, int slot_idx) {
    Impl& I = *p_;
    if (!I.ple || !I.has_ple || !tree_toks || slot_idx < 0) return;
    if (I.halo == 2 && m_ && m_->ple_seed_rows > 0) return;
    uint32_t rows16[32];
    if (I.hash.n_heads <= 32) {
        I.hash.rows_tree_one(tree_toks, tree_parent, slot_idx, I.ple_ctx, rows16);
        I.ple->prefetch_rows(rows16);
    }
}

void Q4Engine::wait_ple_prefetches() {
    if (p_ && p_->ple) p_->ple->wait_prefetches();
}

const float* Q4Engine::logits_dev() const { return p_->lg; }
int* Q4Engine::keep_dev() { return p_->d_keep; }
int* Q4Engine::argmax_dev() { return p_->d_argmax; }

void Q4Engine::spec_finish(int keep) {
    Impl& I = *p_;
    for (int i = 0; i < keep && i < static_cast<int>(I.spec_ids.size()); ++i) { I.ple_ctx[0] = I.ple_ctx[1]; I.ple_ctx[1] = I.spec_ids[i]; }
    I.mix->window_committed(I.spec_pos0, keep);
    pos_ = I.spec_pos0 + keep;
    I.gdn_pos_dirty = false;
    if (I.cur >= 0 && I.cur < I.nslots) I.slots[I.cur].has_xlast = false;
    I.last_spec_win_row = (keep > 0) ? (keep - 1) : -1;
}

Q4Engine::SpecDev Q4Engine::spec_dev() const { return SpecDev{p_->d_ids, p_->d_argmax, p_->d_keep, p_->d_p0, p_->h}; }

bool Q4Engine::has_ple() const { return p_ && p_->ple != nullptr && p_->has_ple; }

const float* Q4Engine::streams_dev() const { return p_->h; }
cudaStream_t Q4Engine::stream() const { return p_->s; }
void* Q4Engine::shared_transient_buf() const { return (p_ && p_->scratch_aliased) ? p_->scratch_union : nullptr; }
size_t Q4Engine::shared_transient_bytes() const { return (p_ && p_->scratch_aliased) ? p_->dense_ws_offset : 0; }
void* Q4Engine::vision_transient_buf() const { return (p_ && p_->scratch_aliased) ? p_->scratch_union : nullptr; }
size_t Q4Engine::vision_transient_bytes() const { return (p_ && p_->scratch_aliased) ? p_->scratch_union_bytes : 0; }
int Q4Engine::halo_mode() const { return p_ ? p_->halo : 0; }
bool Q4Engine::last_argmax_finite() const { return !p_ || p_->h_fin == 0; }
void Q4Engine::set_lm_head_cs_topk(int top_k) { if (p_) p_->cs_topk = (top_k >= 1 && top_k <= 64) ? top_k : 0; }
void Q4Engine::set_lm_head_cs_seed_ids(const int32_t* d_ids, int n) {
    if (!p_) return;
    p_->cs_seed_ids = d_ids;
    p_->cs_seed_n = (d_ids && n > 0) ? n : 0;
}
void Q4Engine::set_lm_head_stage1(float* blk_val, int32_t* blk_idx, int top_k) {
    if (!p_) return;
    if (blk_val && blk_idx && top_k >= 1 && top_k <= gpu::kLmHeadFusedMaxK) {
        p_->ext_s1_val = blk_val;
        p_->ext_s1_idx = blk_idx;
        p_->ext_s1_topk = top_k;
    } else {
        p_->ext_s1_val = nullptr;
        p_->ext_s1_idx = nullptr;
        p_->ext_s1_topk = 0;
    }
}
bool Q4Engine::last_lm_head_fused() const { return p_ && p_->last_lm_head_fused; }

bool Q4Engine::eager_spec_ok(int N) const {
    return m_ && p_->mix && p_->cur == 0 && !p_->graphs && N >= 2 && N <= 16 && N <= opt.max_tokens && N <= opt.logits_rows;
}

bool Q4Engine::forward_spec(const int* ids, int N, int* argmax_out, std::string& err) {
    return forward_spec_logits(ids, N, nullptr, argmax_out, err);
}

bool Q4Engine::forward_spec_logits(const int* ids, int N, std::vector<float>* logits, int* argmax_out, std::string& err) {
    Impl& I = *p_;
    if (N < 2 || N > 16 || N > opt.max_tokens || N > opt.logits_rows) { err = "forward_spec: N must be 2..16 and within max_tokens / logits_rows"; return false; }
    if (I.spec_open) { err = "forward_spec: the previous window was not committed"; return false; }
    if (I.cur != 0) { err = "forward_spec: speculative windows run in slot 0 only"; return false; }
    I.spec_pos0 = pos_;
    I.spec_n = N;
    I.spec_ids.assign(ids, ids + N);
    I.ple_ctx_save[0] = I.ple_ctx[0];
    I.ple_ctx_save[1] = I.ple_ctx[1];
    const size_t hist_bytes = I.ple_hist ? sizeof(float) * static_cast<size_t>(m_->cfg.hcD()) * (m_->cfg.ple_conv_k - 1) * m_->cfg.ngram : 0;
    if (hist_bytes && !cu_ok(cudaMemcpyAsync(I.ple_snap, I.ple_hist, hist_bytes, cudaMemcpyDeviceToDevice, I.s), "ple snapshot", err)) return false;
    I.mix->checkpoint();
    const bool ok = forward(ids, N, N, logits, err, argmax_out);
    if (!ok) return false;
    I.spec_open = true;
    return true;
}

bool Q4Engine::spec_commit(int n_keep, std::string& err) {
    Impl& I = *p_;
    const Q4Cfg& c = m_->cfg;
    if (!I.spec_open) { err = "spec_commit: no open window"; return false; }
    if (n_keep < 1 || n_keep > I.spec_n) { err = "spec_commit: n_keep out of range"; return false; }
    I.spec_open = false;
    if (!I.mix->rollback(I.spec_pos0, n_keep, err)) return false;
    if (n_keep < I.spec_n) {
        // PLE: the conv history back to before the window, then advanced by the kept tokens' normed gates (still in ple_gvn from the window); the context = the last two tokens
        if (I.ple_hist) {
            const size_t hist_bytes = sizeof(float) * static_cast<size_t>(c.hcD()) * (c.ple_conv_k - 1) * c.ngram;
            if (!cu_ok(cudaMemcpyAsync(I.ple_hist, I.ple_snap, hist_bytes, cudaMemcpyDeviceToDevice, I.s), "ple restore", err)) return false;
            for (const Layer& Ly : m_->layers)
                if (Ly.ple.present) {
                    gpu::ple_conv_add(I.hn, I.ple_gvn, I.ple_gvn, Ly.ple.conv, I.ple_hist, I.ple_tmp, n_keep, c.hcD(), c.ple_conv_k, c.ngram, I.s);   // h = scratch (hn), gv dummy: only ple_hist matters
                    break;
                }
            if (!cu_ok(cudaStreamSynchronize(I.s), "spec_commit", err)) return false;
        }
        I.ple_ctx[0] = I.ple_ctx_save[0];
        I.ple_ctx[1] = I.ple_ctx_save[1];
        for (int i = 0; i < n_keep; ++i) { I.ple_ctx[0] = I.ple_ctx[1]; I.ple_ctx[1] = I.spec_ids[i]; }
    }
    pos_ = I.spec_pos0 + n_keep;
    I.gdn_pos_dirty = true;   // the next graph decode re-syncs the mixers' host position counters
    return true;
}

int env_int(const char* name, int dflt) {
    const char* e = std::getenv(name);
    return e && e[0] ? std::atoi(e) : dflt;
}

namespace {

uint64_t compute_geom_hash64(const Q4Cfg& c) {
    uint64_t h = kFnv1aOffsetBasis;
    const int vals[] = {
        c.n_layers, c.D, c.V, c.n_head, c.n_kv, c.head_dim, c.rope_dim,
        c.gdn_kheads, c.gdn_vheads, c.gdn_kdim, c.gdn_vdim, c.conv_k,
        c.hc, c.hc_rank, c.ix_heads, c.ix_kv_heads, c.ix_dim, c.ix_budget, c.ix_group,
        c.ngram, c.ngram_heads, c.ple_dim, c.ple_conv_k
    };
    h = fnv1a_64_update(h, vals, sizeof(vals));
    if (!c.is_full.empty()) h = fnv1a_64_update(h, c.is_full.data(), c.is_full.size());
    return h;
}

uint64_t compute_model_hash64(const GpuModel& m) {
    uint64_t h = compute_geom_hash64(m.cfg);
    h = fnv1a_64_update(h, &m.trunk_bytes, sizeof(m.trunk_bytes));
    h = fnv1a_64_update(h, &m.expert_bytes, sizeof(m.expert_bytes));
    h = fnv1a_64_update(h, &m.min_code, sizeof(m.min_code));
    h = fnv1a_64_update(h, m.has_code, sizeof(m.has_code));
    return h;
}

}  // namespace

void Q4Engine::reset_slot(int slot) {
    if (!p_ || !m_ || slot < 0 || slot >= p_->nslots) return;
    Impl& I = *p_;
    if (slot == I.cur) {
        reset();
        return;
    }
    Impl::SlotSt& st = I.slots[slot];
    st.pos = 0;
    st.ctx[0] = st.ctx[1] = m_->cfg.eos_id;
    st.has_xlast = false;
    st.prefix_hash = kFnv1aOffsetBasis;
    st.has_gdn_pos = false;
    st.gdn_pos = 0;
    if (st.hist) {
        cudaMemsetAsync(st.hist, 0, sizeof(float) * m_->cfg.hcD() * (m_->cfg.ple_conv_k - 1) * m_->cfg.ngram, I.s);
    }
    cudaStreamSynchronize(I.s);
    if (I.mix) I.mix->reset_slot(slot);
    cudaStreamSynchronize(I.s);
}

bool Q4Engine::truncate_slot(int slot, int new_pos, uint32_t& freed_pages, std::string& err) {
    freed_pages = 0;
    if (!p_ || !m_ || !p_->mix) { err = "truncate_slot: engine not initialised"; return false; }
    Impl& I = *p_;
    if (slot < 0 || slot >= I.nslots) { err = "truncate_slot: invalid slot"; return false; }
    if (new_pos < 0 || new_pos > opt.max_ctx) { err = "truncate_slot: new_pos out of range"; return false; }
    if (I.spec_open) { err = "truncate_slot: speculative window open"; return false; }
    if (!I.mix->truncate_slot(slot, new_pos, I.s, freed_pages, err)) return false;
    if (slot == I.cur) pos_ = new_pos;
    else I.slots[slot].pos = new_pos;
    I.slots[slot].has_xlast = false;
    I.slots[slot].has_gdn_pos = false;
    I.slots[slot].gdn_pos = 0;
    if (new_pos == 0) {
        int32_t* cx = (slot == I.cur) ? I.ple_ctx : I.slots[slot].ctx;
        cx[0] = cx[1] = m_->cfg.eos_id;
        float* ph = (slot == I.cur) ? I.ple_hist : I.slots[slot].hist;
        if (ph) cudaMemsetAsync(ph, 0, sizeof(float) * m_->cfg.hcD() * (m_->cfg.ple_conv_k - 1) * m_->cfg.ngram, I.s);
        I.slots[slot].prefix_hash = kFnv1aOffsetBasis;
    }
    I.pre_valid = false;
    I.emb_pre_valid = false;
    I.hint.clear();
    I.gdn_pos_dirty = true;
    return cu_ok(cudaStreamSynchronize(I.s), "truncate_slot", err);
}

bool Q4Engine::fork_slot(int src_slot, int dst_slot, uint32_t& shared_pages, std::string& err) {
    shared_pages = 0;
    if (!p_ || !m_ || !p_->mix) { err = "fork_slot: engine not initialised"; return false; }
    Impl& I = *p_;
    if (src_slot < 0 || src_slot >= I.nslots || dst_slot < 0 || dst_slot >= I.nslots || src_slot == dst_slot) {
        err = "fork_slot: invalid src/dst slot";
        return false;
    }
    if (I.spec_open) { err = "fork_slot: speculative window open"; return false; }
    const int src_pos = slot_pos(src_slot);
    if (!I.mix->fork_slot(src_slot, dst_slot, src_pos, I.s, shared_pages, err)) return false;
    const Q4Cfg& c = m_->cfg;
    const float* sh = (src_slot == I.cur) ? I.ple_hist : I.slots[src_slot].hist;
    float* dh = (dst_slot == I.cur) ? I.ple_hist : I.slots[dst_slot].hist;
    if (sh && dh) {
        const size_t ple_hb = sizeof(float) * static_cast<size_t>(c.hcD()) * (c.ple_conv_k - 1) * c.ngram;
        if (!cu_ok(cudaMemcpyAsync(dh, sh, ple_hb, cudaMemcpyDeviceToDevice, I.s), "fork ple_hist D2D", err)) return false;
    }
    const int32_t* scx = (src_slot == I.cur) ? I.ple_ctx : I.slots[src_slot].ctx;
    int32_t* dcx = (dst_slot == I.cur) ? I.ple_ctx : I.slots[dst_slot].ctx;
    dcx[0] = scx[0];
    dcx[1] = scx[1];
    if (dst_slot == I.cur) pos_ = src_pos;
    else I.slots[dst_slot].pos = src_pos;
    I.slots[dst_slot].xlast = I.slots[src_slot].xlast;
    I.slots[dst_slot].has_xlast = I.slots[src_slot].has_xlast;
    I.slots[dst_slot].prefix_hash = I.slots[src_slot].prefix_hash;
    I.slots[dst_slot].has_gdn_pos = I.slots[src_slot].has_gdn_pos;
    I.slots[dst_slot].gdn_pos = I.slots[src_slot].gdn_pos;
    I.pre_valid = false;
    I.emb_pre_valid = false;
    I.hint.clear();
    I.gdn_pos_dirty = true;
    return cu_ok(cudaStreamSynchronize(I.s), "fork_slot", err);
}

bool Q4Engine::ensure_slot_kv(int slot, int pos0, int n, std::string& err) {
    if (!p_ || !m_ || !p_->mix) { err = "ensure_slot_kv: engine not initialised"; return false; }
    if (slot < 0 || slot >= p_->nslots) { err = "ensure_slot_kv: invalid slot"; return false; }
    if (pos0 + n > opt.max_ctx) {
        err = "OOM_KV_PAGES pos=" + std::to_string(pos0 + n) + " exceeds max_ctx=" + std::to_string(opt.max_ctx);
        return false;
    }
    return p_->mix->ensure_slot_writable(slot, pos0, n, p_->s, err);
}

bool Q4Engine::save_slot_xlast(int slot, int row, std::string& err) {
    if (!p_ || !m_) { err = "save_slot_xlast: engine not initialised"; return false; }
    Impl& I = *p_;
    if (slot < 0 || slot >= I.nslots) { err = "save_slot_xlast: invalid slot"; return false; }
    if (row < 0 || row >= std::max(opt.logits_rows, 1)) { err = "save_slot_xlast: row out of range"; return false; }
    const size_t D = static_cast<size_t>(m_->cfg.D);
    if (I.slots[slot].xlast.size() != D) I.slots[slot].xlast.resize(D);
    if (!cu_ok(cudaMemcpy(I.slots[slot].xlast.data(), I.xlast + static_cast<size_t>(row) * D,
                          D * sizeof(float), cudaMemcpyDeviceToHost), "xlast D2H", err)) {
        return false;
    }
    I.slots[slot].has_xlast = true;
    return true;
}

bool Q4Engine::save_slot_xlast_from_spec(int slot, std::string& err) {
    if (!p_ || !m_) { err = "save_slot_xlast_from_spec: engine not initialised"; return false; }
    Impl& I = *p_;
    if (slot < 0 || slot >= I.nslots) { err = "save_slot_xlast_from_spec: invalid slot"; return false; }
    const int row = I.last_spec_win_row;
    if (row < 0 || row >= I.win_n) return true;
    const int D = m_->cfg.D;
    L::fwht128(I.x + static_cast<size_t>(row) * D, I.xlast, 1, D, I.s);
    if (I.slots[slot].xlast.size() != static_cast<size_t>(D)) I.slots[slot].xlast.resize(static_cast<size_t>(D));
    if (!cu_ok(cudaMemcpyAsync(I.slots[slot].xlast.data(), I.xlast, static_cast<size_t>(D) * sizeof(float),
                               cudaMemcpyDeviceToHost, I.s), "spec xlast D2H", err) ||
        !cu_ok(cudaStreamSynchronize(I.s), "spec xlast sync", err)) {
        return false;
    }
    I.slots[slot].has_xlast = true;
    return true;
}

void Q4Engine::invalidate_slot_xlast(int slot) {
    if (!p_ || slot < 0 || slot >= p_->nslots) return;
    p_->slots[slot].has_xlast = false;
}

bool Q4Engine::slot_has_xlast(int slot) const {
    if (!p_ || slot < 0 || slot >= p_->nslots) return false;
    return p_->slots[slot].has_xlast;
}

bool Q4Engine::eval_slot_head(int slot, std::vector<float>* logits, int* argmax_out, std::string& err) {
    if (!p_ || !m_) { err = "eval_slot_head: engine not initialised"; return false; }
    Impl& I = *p_;
    if (slot < 0 || slot >= I.nslots) { err = "eval_slot_head: invalid slot"; return false; }
    if (!I.slots[slot].has_xlast) { err = "eval_slot_head: slot has no saved hidden state"; return false; }
    const Q4Cfg& c = m_->cfg;
    const size_t D = static_cast<size_t>(c.D);
    if (!cu_ok(cudaMemcpyAsync(I.xlast, I.slots[slot].xlast.data(), D * sizeof(float), cudaMemcpyHostToDevice, I.s), "xlast H2D", err)) {
        return false;
    }
    gemv_dense(m_->head, I.xlast, 1, I.lg, c.V, I.s);
    if (logits) {
        logits->resize(static_cast<size_t>(c.V));
        if (!cu_ok(cudaMemcpyAsync(logits->data(), I.lg, static_cast<size_t>(c.V) * sizeof(float), cudaMemcpyDeviceToHost, I.s), "head logits D2H", err)) {
            return false;
        }
    }
    if (argmax_out) {
        gpu::argmax_rows_q4(I.lg, 1, c.V, I.d_argmax, 0, I.s);
        if (!cu_ok(cudaMemcpyAsync(argmax_out, I.d_argmax, sizeof(int), cudaMemcpyDeviceToHost, I.s), "head argmax D2H", err)) {
            return false;
        }
    }
    return cu_ok(cudaStreamSynchronize(I.s), "eval_slot_head", err);
}

void Q4Engine::update_slot_prefix_hash(int slot, const int* ids, int n) {
    if (!p_ || slot < 0 || slot >= p_->nslots || !ids || n <= 0) return;
    p_->slots[slot].prefix_hash = fnv1a_64_update(p_->slots[slot].prefix_hash, ids, static_cast<size_t>(n) * sizeof(int));
    p_->slots[slot].has_gdn_pos = false;
}

uint64_t Q4Engine::slot_prefix_hash(int slot) const {
    if (!p_ || slot < 0 || slot >= p_->nslots) return kFnv1aOffsetBasis;
    return p_->slots[slot].prefix_hash;
}

namespace {

constexpr uint8_t kSnapSliceDev = 0;
constexpr uint8_t kSnapSliceHost = 1;
constexpr uint8_t kSnapSliceZero = 2;

struct SnapSlice {
    void* ptr = nullptr;
    uint64_t bytes = 0;
    uint8_t kind = kSnapSliceZero;
};

struct SnapSliceCursor {
    const SnapSlice* segs = nullptr;
    size_t n_segs = 0;
    size_t idx = 0;
    uint64_t seg_off = 0;
    uint64_t cur_off = 0;

    bool seek(uint64_t target) noexcept {
        if (target == cur_off) return true;
        idx = 0;
        seg_off = 0;
        cur_off = 0;
        while (idx < n_segs && cur_off + segs[idx].bytes <= target) {
            cur_off += segs[idx].bytes;
            ++idx;
        }
        if (target == cur_off) return true;
        if (idx >= n_segs) return false;
        seg_off = target - cur_off;
        cur_off = target;
        return true;
    }
};

bool stream_snap_slices(SnapSliceCursor& cur, uint64_t off, size_t len, void* host_buf, bool d2h,
                        cudaStream_t stream, const char* tag, std::string& err) {
    if (!cur.seek(off)) {
        err.assign("GDN snapshot: chunk offset out of range");
        return false;
    }
    auto* hptr = static_cast<uint8_t*>(host_buf);
    size_t pos = 0;
    bool any_gpu = false;
    bool ok = true;
    while (pos < len) {
        while (cur.idx < cur.n_segs && cur.seg_off >= cur.segs[cur.idx].bytes) {
            ++cur.idx;
            cur.seg_off = 0;
        }
        if (cur.idx >= cur.n_segs) {
            err.assign("GDN snapshot: chunk length exceeds segment layout");
            ok = false;
            break;
        }
        const SnapSlice& s = cur.segs[cur.idx];
        const size_t take = static_cast<size_t>(std::min<uint64_t>(len - pos, s.bytes - cur.seg_off));
        if (s.kind == kSnapSliceDev) {
            auto* dptr = static_cast<uint8_t*>(s.ptr) + cur.seg_off;
            const cudaError_t ce = d2h
                ? cudaMemcpyAsync(hptr + pos, dptr, take, cudaMemcpyDeviceToHost, stream)
                : cudaMemcpyAsync(dptr, hptr + pos, take, cudaMemcpyHostToDevice, stream);
            if (!cu_ok(ce, tag, err)) {
                ok = false;
                break;
            }
            any_gpu = true;
        } else if (s.kind == kSnapSliceHost) {
            auto* bptr = static_cast<uint8_t*>(s.ptr) + cur.seg_off;
            if (d2h) std::memcpy(hptr + pos, bptr, take);
            else std::memcpy(bptr, hptr + pos, take);
        } else if (d2h) {
            std::memset(hptr + pos, 0, take);
        }
        pos += take;
        cur.seg_off += take;
        cur.cur_off += take;
        if (cur.seg_off == s.bytes) {
            ++cur.idx;
            cur.seg_off = 0;
        }
    }
    if (any_gpu) {
        const cudaError_t se = cudaStreamSynchronize(stream);
        if (ok && !cu_ok(se, tag, err)) ok = false;
    }
    return ok;
}

}  // namespace

bool Q4Engine::gdn_save(int slot, const std::string& path, uint64_t& bytes_out, double& ms_out, std::string& err) {
    bytes_out = 0;
    ms_out = 0.0;
    if (!p_ || !m_ || !p_->mix) { err.assign("GDN_SAVE: engine not initialised"); return false; }
    Impl& I = *p_;
    if (slot < 0 || slot >= I.nslots) { err.assign("GDN_SAVE: invalid slot"); return false; }
    const auto t0 = std::chrono::steady_clock::now();
    const Q4Cfg& c = m_->cfg;
    const Mixers::GdnSlotLayout lay = I.mix->gdn_slot_layout();
    float* ph = (slot == I.cur) ? I.ple_hist : I.slots[slot].hist;
    const uint64_t ple_hb = (I.has_ple && ph) ? (sizeof(float) * static_cast<uint64_t>(c.hcD()) * (c.ple_conv_k - 1) * c.ngram) : 0ull;
    const uint64_t xlast_b = static_cast<uint64_t>(c.D) * sizeof(float);

    GdnSnapshotHeader hdr{};
    hdr.flags = I.slots[slot].has_xlast ? kGdnFlagHasXlast : 0u;
    hdr.model_hash64 = compute_model_hash64(*m_);
    hdr.geom_hash64 = compute_geom_hash64(c);
    hdr.gdn_dtype = lay.gdn_dtype;
    hdr.n_gdn_layers = lay.n_gdn_layers;
    hdr.n_attn_layers = lay.n_attn_layers;
    hdr.pos = slot_pos(slot);
    const int32_t* cx = (slot == I.cur) ? I.ple_ctx : I.slots[slot].ctx;
    hdr.ple_ctx[0] = cx[0];
    hdr.ple_ctx[1] = cx[1];
    hdr.gdn_state_bytes = lay.gdn_state_bytes;
    hdr.gdn_hist_bytes = lay.gdn_hist_bytes;
    hdr.ple_hist_bytes = ple_hb;
    hdr.ix_tail_bytes = lay.ix_tail_bytes;
    hdr.token_prefix_hash = I.slots[slot].prefix_hash;

    const uint64_t gdn_total = static_cast<uint64_t>(lay.n_gdn_layers) * (lay.gdn_state_bytes + lay.gdn_hist_bytes);
    const uint64_t ix_total = static_cast<uint64_t>(lay.n_attn_layers) * lay.ix_tail_bytes;
    const uint64_t raw_payload = gdn_total + ple_hb + ix_total + ((hdr.flags & kGdnFlagHasXlast) ? xlast_b : 0ull);
    const uint64_t payload_bytes = align_up_4k(raw_payload);

    Mixers::GdnSlotSpan gdn_spans[256];
    Mixers::GdnSlotSpan ix_spans[256];
    size_t gdn_n = 0, ix_n = 0;
    if (!I.mix->gdn_slot_spans(slot, gdn_spans, 256, gdn_n, ix_spans, 256, ix_n, err)) return false;

    SnapSlice segs[512];
    size_t n_segs = 0;
    uint64_t seg_total = 0;
    auto push_seg = [&](void* ptr, uint64_t bytes, uint8_t kind) -> bool {
        if (bytes == 0) return true;
        if (n_segs >= 512) { err.assign("GDN_SAVE: segment table overflow"); return false; }
        segs[n_segs++] = SnapSlice{ptr, bytes, kind};
        seg_total += bytes;
        return true;
    };
    for (size_t i = 0; i < gdn_n; ++i) {
        if (!push_seg(gdn_spans[i].ptr, gdn_spans[i].bytes, gdn_spans[i].ptr ? kSnapSliceDev : kSnapSliceZero)) return false;
    }
    if (ple_hb > 0 && !push_seg(ph, ple_hb, kSnapSliceDev)) return false;
    for (size_t i = 0; i < ix_n; ++i) {
        if (!push_seg(ix_spans[i].ptr, ix_spans[i].bytes, ix_spans[i].ptr ? kSnapSliceDev : kSnapSliceZero)) return false;
    }
    if ((hdr.flags & kGdnFlagHasXlast) != 0) {
        if (!push_seg(I.slots[slot].xlast.data(), xlast_b, kSnapSliceHost)) return false;
    }
    if (payload_bytes > raw_payload) {
        if (!push_seg(nullptr, payload_bytes - raw_payload, kSnapSliceZero)) return false;
    }
    if (seg_total != payload_bytes) {
        err.assign("GDN_SAVE: segment layout size mismatch");
        return false;
    }

    SnapSliceCursor cur{segs, n_segs, 0, 0, 0};
    if (!write_gdn_snapshot(
            path, hdr, payload_bytes, I.snap_buf,
            [&](uint64_t off, size_t len, void* dst, std::string& e) {
                return stream_snap_slices(cur, off, len, dst, /*d2h=*/true, I.s, "GDN_SAVE D2H", e);
            },
            snapshot_checksum_env(), kDefaultIoThreads, err)) {
        return false;
    }
    bytes_out = sizeof(GdnSnapshotHeader) + payload_bytes;
    ms_out = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

bool Q4Engine::gdn_load(int slot, const std::string& path, int& pos_out, uint64_t& bytes_out, double& ms_out, std::string& err) {
    pos_out = 0;
    bytes_out = 0;
    ms_out = 0.0;
    if (!p_ || !m_ || !p_->mix) { err.assign("GDN_LOAD: engine not initialised"); return false; }
    Impl& I = *p_;
    if (slot < 0 || slot >= I.nslots) { err.assign("GDN_LOAD: invalid slot"); return false; }
    if (I.spec_open) { err.assign("GDN_LOAD: speculative window open"); return false; }
    const auto t0 = std::chrono::steady_clock::now();
    const Q4Cfg& c = m_->cfg;
    const Mixers::GdnSlotLayout lay = I.mix->gdn_slot_layout();
    float* ph = (slot == I.cur) ? I.ple_hist : I.slots[slot].hist;
    const uint64_t ple_hb = (I.has_ple && ph) ? (sizeof(float) * static_cast<uint64_t>(c.hcD()) * (c.ple_conv_k - 1) * c.ngram) : 0ull;
    const uint64_t xlast_b = static_cast<uint64_t>(c.D) * sizeof(float);

    GdnSnapshotExpect exp{};
    exp.model_hash64 = compute_model_hash64(*m_);
    exp.geom_hash64 = compute_geom_hash64(c);
    exp.gdn_dtype = lay.gdn_dtype;
    exp.n_gdn_layers = lay.n_gdn_layers;
    exp.n_attn_layers = lay.n_attn_layers;
    exp.gdn_state_bytes = lay.gdn_state_bytes;
    exp.gdn_hist_bytes = lay.gdn_hist_bytes;
    exp.ple_hist_bytes = ple_hb;
    exp.ix_tail_bytes = lay.ix_tail_bytes;
    exp.xlast_bytes = xlast_b;
    exp.max_ctx = opt.max_ctx;

    Mixers::GdnSlotSpan gdn_spans[256];
    Mixers::GdnSlotSpan ix_spans[256];
    size_t gdn_n = 0, ix_n = 0;
    if (!I.mix->gdn_slot_spans(slot, gdn_spans, 256, gdn_n, ix_spans, 256, ix_n, err)) return false;

    SnapSlice segs[512];
    size_t n_segs = 0;
    uint64_t base_bytes = 0;
    auto push_seg = [&](void* ptr, uint64_t bytes, uint8_t kind) -> bool {
        if (bytes == 0) return true;
        if (n_segs >= 512) { err.assign("GDN_LOAD: segment table overflow"); return false; }
        segs[n_segs++] = SnapSlice{ptr, bytes, kind};
        base_bytes += bytes;
        return true;
    };
    for (size_t i = 0; i < gdn_n; ++i) {
        if (!push_seg(gdn_spans[i].ptr, gdn_spans[i].bytes, gdn_spans[i].ptr ? kSnapSliceDev : kSnapSliceZero)) return false;
    }
    if (ple_hb > 0 && !push_seg(ph, ple_hb, kSnapSliceDev)) return false;
    for (size_t i = 0; i < ix_n; ++i) {
        if (!push_seg(ix_spans[i].ptr, ix_spans[i].bytes, ix_spans[i].ptr ? kSnapSliceDev : kSnapSliceZero)) return false;
    }

    SnapSliceCursor cur{segs, n_segs, 0, 0, 0};
    bool segs_finalized = false;
    GdnSnapshotHeader hdr{};
    if (!read_gdn_snapshot(
            path, exp, hdr, I.snap_buf,
            [&](const GdnSnapshotHeader& h, uint64_t off, size_t len, const void* src, std::string& e) -> bool {
                if (!segs_finalized) {
                    segs_finalized = true;
                    uint64_t total_b = base_bytes;
                    if ((h.flags & kGdnFlagHasXlast) != 0) {
                        if (I.slots[slot].xlast.size() < static_cast<size_t>(c.D)) {
                            e.assign("GDN_LOAD: slot xlast buffer not pre-allocated");
                            return false;
                        }
                        if (n_segs >= 512) { e.assign("GDN_LOAD: segment table overflow"); return false; }
                        segs[n_segs++] = SnapSlice{I.slots[slot].xlast.data(), xlast_b, kSnapSliceHost};
                        total_b += xlast_b;
                    }
                    if (h.payload_bytes > total_b) {
                        if (n_segs >= 512) { e.assign("GDN_LOAD: segment table overflow"); return false; }
                        segs[n_segs++] = SnapSlice{nullptr, h.payload_bytes - total_b, kSnapSliceZero};
                        total_b = h.payload_bytes;
                    }
                    if (total_b != h.payload_bytes) {
                        e.assign("GDN_LOAD: segment layout size mismatch");
                        return false;
                    }
                    cur.n_segs = n_segs;
                }
                return stream_snap_slices(cur, off, len, const_cast<void*>(src), /*d2h=*/false, I.s, "GDN_LOAD H2D", e);
            },
            kDefaultIoThreads, err)) {
        return false;
    }

    I.mix->set_slot_pos(slot, hdr.pos);
    // Restore ix_pooled[pos / 4] = ix_dead so rewinding to an earlier GDN checkpoint over a superset KV file is exact.
    if (!I.mix->refresh_ix_after_load(slot, hdr.pos, true, I.s, err)) return false;

    int32_t* cx = (slot == I.cur) ? I.ple_ctx : I.slots[slot].ctx;
    cx[0] = hdr.ple_ctx[0];
    cx[1] = hdr.ple_ctx[1];
    if (slot == I.cur) pos_ = hdr.pos;
    else I.slots[slot].pos = hdr.pos;
    I.slots[slot].prefix_hash = hdr.token_prefix_hash;
    I.slots[slot].has_gdn_pos = true;
    I.slots[slot].gdn_pos = hdr.pos;
    I.slots[slot].has_xlast = ((hdr.flags & kGdnFlagHasXlast) != 0);
    I.pre_valid = false;
    I.emb_pre_valid = false;
    I.hint.clear();
    I.gdn_pos_dirty = true;

    pos_out = hdr.pos;
    bytes_out = sizeof(GdnSnapshotHeader) + hdr.payload_bytes;
    ms_out = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

bool Q4Engine::kv_save(int slot, const std::string& path, int from_page, uint32_t& pages_written_out, uint32_t& total_pages_out,
                       uint64_t& bytes_out, double& ms_out, std::string& err) {
    pages_written_out = 0;
    total_pages_out = 0;
    bytes_out = 0;
    ms_out = 0.0;
    if (!p_ || !m_ || !p_->mix) { err.assign("KV_SAVE: engine not initialised"); return false; }
    Impl& I = *p_;
    if (slot < 0 || slot >= I.nslots) { err.assign("KV_SAVE: invalid slot"); return false; }
    if (from_page < 0) { err.assign("KV_SAVE: negative from_page"); return false; }
    const auto t0 = std::chrono::steady_clock::now();
    const Mixers::KvSlotLayout lay = I.mix->kv_slot_layout();
    const int cur_pos = slot_pos(slot);
    const uint32_t need_pages = static_cast<uint32_t>((std::max(cur_pos, 0) + static_cast<int>(lay.page_tokens) - 1) / static_cast<int>(lay.page_tokens));
    const uint32_t cur_pages = std::min<uint32_t>(I.mix->slot_kv_pages(slot), need_pages);

    KvSnapshotHeader hdr{};
    hdr.model_hash64 = compute_model_hash64(*m_);
    hdr.geom_hash64 = compute_geom_hash64(m_->cfg);
    hdr.kv_fmt = static_cast<uint32_t>(lay.kv_fmt);
    hdr.n_attn_layers = lay.n_attn_layers;
    hdr.page_tokens = lay.page_tokens;
    hdr.pos = cur_pos;
    hdr.n_pages = cur_pages;
    hdr.kv_page_bytes = lay.kv_page_bytes;
    hdr.ix_page_bytes = lay.ix_page_bytes;
    hdr.record_stride = lay.record_stride;
    hdr.token_prefix_hash = I.slots[slot].prefix_hash;

    const uint32_t kv_batch_pages = (lay.record_stride > 0 && lay.record_stride <= I.snap_buf.capacity())
                                        ? std::max<uint32_t>(1, static_cast<uint32_t>(I.snap_buf.capacity() / lay.record_stride))
                                        : 1u;
    if (!write_kv_snapshot(
            path, hdr, static_cast<uint32_t>(from_page), kv_batch_pages, I.snap_buf,
            [&](uint32_t p0, uint32_t cnt, void* dst, std::string& e) {
                return I.mix->export_kv_pages(slot, p0, cnt, dst, lay.record_stride, I.s, e);
            },
            snapshot_checksum_env(), kDefaultIoThreads, pages_written_out, bytes_out, err)) {
        return false;
    }
    total_pages_out = cur_pages;
    ms_out = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

bool Q4Engine::kv_load(int slot, const std::string& path, int req_pages, uint32_t& pages_loaded_out, int& pos_out,
                       uint64_t& bytes_out, double& ms_out, std::string& err) {
    pages_loaded_out = 0;
    pos_out = 0;
    bytes_out = 0;
    ms_out = 0.0;
    if (!p_ || !m_ || !p_->mix) { err.assign("KV_LOAD: engine not initialised"); return false; }
    Impl& I = *p_;
    if (slot < 0 || slot >= I.nslots) { err.assign("KV_LOAD: invalid slot"); return false; }
    if (I.spec_open) { err.assign("KV_LOAD: speculative window open"); return false; }
    const auto t0 = std::chrono::steady_clock::now();
    const Mixers::KvSlotLayout lay = I.mix->kv_slot_layout();

    KvSnapshotExpect exp{};
    exp.model_hash64 = compute_model_hash64(*m_);
    exp.geom_hash64 = compute_geom_hash64(m_->cfg);
    exp.kv_fmt = static_cast<uint32_t>(lay.kv_fmt);
    exp.n_attn_layers = lay.n_attn_layers;
    exp.page_tokens = lay.page_tokens;
    exp.kv_page_bytes = lay.kv_page_bytes;
    exp.ix_page_bytes = lay.ix_page_bytes;
    exp.record_stride = lay.record_stride;
    exp.max_ctx = opt.max_ctx;

    const uint32_t kv_batch_pages = (lay.record_stride > 0 && lay.record_stride <= I.snap_buf.capacity())
                                        ? std::max<uint32_t>(1, static_cast<uint32_t>(I.snap_buf.capacity() / lay.record_stride))
                                        : 1u;
    KvSnapshotHeader hdr{};
    bool allocated = false;
    const bool ok = read_kv_snapshot(
        path, exp, req_pages, kv_batch_pages, I.snap_buf,
        [&](uint32_t n_pages, const KvSnapshotHeader&, std::string& e) {
            if (!I.mix->alloc_kv_slot_pages(slot, n_pages, I.s, e)) return false;
            allocated = true;
            return true;
        },
        [&](uint32_t p0, uint32_t cnt, const void* src, std::string& e) {
            return I.mix->import_kv_pages(slot, p0, cnt, src, lay.record_stride, I.s, e);
        },
        kDefaultIoThreads, hdr, pages_loaded_out, bytes_out, err);
    if (!ok) {
        if (allocated) {
            uint32_t dummy_freed = 0;
            std::string dummy_err;
            I.mix->truncate_slot(slot, 0, I.s, dummy_freed, dummy_err);
        }
        return false;
    }

    const int max_kv_pos = static_cast<int>(pages_loaded_out * lay.page_tokens);
    int final_pos = std::min(hdr.pos, max_kv_pos);
    bool restore_dead = false;
    if (I.slots[slot].has_gdn_pos && I.slots[slot].gdn_pos <= max_kv_pos) {
        // GDN_LOAD ran before KV_LOAD: keep GDN's exact position and restore ix_pooled[pos / 4] = ix_dead.
        final_pos = I.slots[slot].gdn_pos;
        restore_dead = true;
    } else {
        I.slots[slot].prefix_hash = hdr.token_prefix_hash;
    }
    if (slot == I.cur) pos_ = final_pos;
    else I.slots[slot].pos = final_pos;
    I.mix->set_slot_pos(slot, final_pos);
    if (restore_dead && !I.mix->refresh_ix_after_load(slot, final_pos, true, I.s, err)) return false;
    I.pre_valid = false;
    I.emb_pre_valid = false;
    I.hint.clear();
    I.gdn_pos_dirty = true;

    pos_out = final_pos;
    ms_out = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

Q4Engine::KvStats Q4Engine::kv_stats() const {
    KvStats out;
    if (!p_ || !p_->mix) return out;
    const Mixers::KvArenaStats ks = p_->mix->kv_arena_stats();
    out.paged = ks.paged;
    out.kv_fmt = ks.kv_fmt;
    out.used_pages = ks.used_pages;
    out.free_pages = ks.free_pages;
    out.max_pages = ks.max_pages;
    out.kv_pool_bytes = ks.kv_pool_bytes;
    out.gdn_state_bytes = ks.gdn_state_bytes;
    out.scratch_bytes = ks.scratch_bytes;
    return out;
}

size_t Q4Engine::format_mem_stats(char* buf, size_t cap, uint64_t vision_bytes) const {
    if (!buf || cap == 0) return 0;
    const KvStats ks = kv_stats();
    if (global_pool().active()) {
        global_pool().set_kv_page_counts(static_cast<int>(ks.used_pages), static_cast<int>(ks.free_pages));
        return global_pool().format_mem_stats(buf, cap);
    }
    uint64_t weights_b = 0;
    if (m_) {
        weights_b = m_->trunk_bytes + m_->expert_vram_bytes + m_->expert_host_bytes;
    }
    uint64_t ple_hist_b = 0;
    if (p_ && m_ && p_->has_ple && p_->ple_hist) {
        ple_hist_b = static_cast<uint64_t>(p_->nslots) * sizeof(float) * static_cast<uint64_t>(m_->cfg.hcD()) *
                     (m_->cfg.ple_conv_k - 1) * m_->cfg.ngram;
    }
    const uint64_t gdn_b = ks.gdn_state_bytes + ple_hist_b;
    const uint64_t scratch_b = ks.scratch_bytes;
    const uint64_t used_b = weights_b + ks.kv_pool_bytes + gdn_b + scratch_b + vision_bytes;
    size_t fr = 0, tot = 0;
    uint64_t total_b = used_b;
    if (cudaMemGetInfo(&fr, &tot) == cudaSuccess) {
        total_b = std::max<uint64_t>(total_b, static_cast<uint64_t>(tot));
    } else {
        (void) cudaGetLastError();
    }
#ifdef __linux__
    if (FILE* f = std::fopen("/sys/class/drm/card1/device/mem_info_gtt_total", "r")) {
        unsigned long long gtt = 0;
        if (std::fscanf(f, "%llu", &gtt) == 1 && gtt > 0) {
            total_b = std::max<uint64_t>(total_b, static_cast<uint64_t>(gtt));
        }
        std::fclose(f);
    }
#endif
    const int n = std::snprintf(
        buf, cap,
        "MEM total_mib=%llu used_mib=%llu weights_mib=%llu kv_used_pages=%u kv_free_pages=%u "
        "gdn_mib=%llu scratch_mib=%llu vision_mib=%llu untracked_allocs=0 host_untracked_allocs=%llu",
        static_cast<unsigned long long>(total_b >> 20),
        static_cast<unsigned long long>(used_b >> 20),
        static_cast<unsigned long long>(weights_b >> 20),
        ks.used_pages,
        ks.free_pages,
        static_cast<unsigned long long>(gdn_b >> 20),
        static_cast<unsigned long long>(scratch_b >> 20),
        static_cast<unsigned long long>(vision_bytes >> 20),
        static_cast<unsigned long long>(host_untracked_allocs()));
    if (n <= 0) { buf[0] = '\0'; return 0; }
    return static_cast<size_t>(n) >= cap ? cap - 1 : static_cast<size_t>(n);
}

std::string Q4Engine::format_mem_stats(uint64_t vision_bytes) const {
    char buf[512];
    format_mem_stats(buf, sizeof(buf), vision_bytes);
    return std::string(buf);
}

}  // namespace strata::q4lite
