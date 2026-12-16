// src/q4lite/q4_model.hpp - the Qwen4-35B-A3B weights on the GPU (Mode A: every weight resident) and the layer table.
//
// Section 1 (the trunk) is uploaded tensor by tensor into one arena; the routed experts (Section 4) go as one block, addressed through the
// Section 3 directory.  Dense S_K matrices stay in their file form (row-contiguous 256-weight superblocks, code 6 or 8) and are read by
// Ling's S_K GEMV (strata::ling32::gpu::gemv_sk); the small BF16 matrices (router, GDN a/b, shared-expert gate) are widened to fp32.
// The structure mirrors strata::ling32::GpuModel on purpose (the Metal / HIP ports follow Ling's).
#pragma once

#include "ling32_model.hpp"
#include "q4_gemv.hpp"          // DevMat, ExpertDesc
#include "q4_hc.hpp"            // STRATA_HALO_Q4 fast dense Q8_1 + v_dot4 launchers
#include "q4_opt_layout.hpp"    // TILE_16x64_W32_SOA (S8_K_T16) & Cauchy-Schwarz lm_head consumers
#include "q4_prefill.hpp"       // dense_gemm: the tensor-core path of prefill batches
#include "q4/storage_io.hpp"
#include "strata/q4lite/q4_file.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <functional>
#include <string>
#include <unordered_set>
#include <vector>

namespace strata::q4lite {

using ling32::DevMat;
using ling32::ExpertDesc;

// "This matrix has data on the device".  ling32::DevMat's own conversion to bool is `p != nullptr` (the Ling engine's meaning, untouched); a Qwen4
// stream-packed matrix (STRATA_Q4_PACK_S8) keeps only the packed copy (qp, ep) and no p, so every Qwen4 test for "is there such a matrix"
// asks this instead.
inline bool has_data(const DevMat& m) { return m.p != nullptr || m.qp != nullptr; }

// GatedResidual (hyper-connection) of one sub-layer: hc_norm weight is the RAW checkpoint weight (the kernels apply 1 + w).
struct HcWeights {
    const float* norm = nullptr;     // F32 [hc * D]
    DevMat down;                     // S8_K [hc_rank, hc*D]
    DevMat up;                       // S8_K [hc*D, hc_rank]
    DevMat inject;                   // S8_K [hc, hc*D]   (no inject on the final mixer)
};

struct GdnLayer {
    DevMat qkv, z, out;              // S6_K [conv_dim, D], S6_K [val_dim, D], S8_K [D, val_dim]
    const float *a = nullptr, *b = nullptr;          // fp32 [vheads, D] (0.2.29 default)
    const uint16_t *a_bf16 = nullptr, *b_bf16 = nullptr; // native BF16 [vheads, D] (when STRATA_Q4_BF16_GATES / STRATA_Q4_ARCH=1)
    const float *conv = nullptr;                  // fp32 [conv_dim, conv_k]  (HF conv1d.weight [conv_dim,1,k])
    const float *A_log = nullptr, *dt_bias = nullptr, *norm = nullptr;   // [vheads], [vheads], [vdim]
};

struct AttnLayer {
    DevMat q, k, v, o;               // q [n_head * 2 * head_dim, D] (per head: query | gate), k/v [kv_dim, D], o [D, q_dim]
    const float *q_norm = nullptr, *k_norm = nullptr;     // F32 [head_dim] raw weights (1 + w applied by the kernel)
    DevMat ix_qk;                    // S8_K [(ix_heads + ix_kv_heads) * ix_dim, D]
    const float *ix_q_ln = nullptr, *ix_k_ln = nullptr;   // F32 [ix_dim]
};

struct MoeLayer {
    const float* gate = nullptr;         // fp32 [n_exp, D] (0.2.29 default)
    const uint16_t* gate_bf16 = nullptr; // native BF16 [n_exp, D] (when STRATA_Q4_BF16_GATES / STRATA_Q4_ARCH=1)
    DevMat sh_gate, sh_up, sh_down;  // S8_K [I_shared, D] x2, [D, I_shared]
    const float* sh_gate_w = nullptr;   // fp32 [D] (BF16 [1, D] on file): sigmoid(w . x) scales the shared expert
};

struct PleLayer {
    bool present = false;
    const float *conv = nullptr;     // fp32 [hc*D, conv_k]
    DevMat key, value;               // S8_K [hc*D, ple_dim], S8_K [D, ple_dim]
    const float *norm_key = nullptr, *norm_query = nullptr, *norm_conv = nullptr;   // F32 [hc*D] raw weights
};

struct Layer {
    bool is_full = false;
    HcWeights hc_attn, hc_mlp;
    GdnLayer gdn;
    AttnLayer attn;
    MoeLayer moe;
    PleLayer ple;
};

// out[t][r] = W_row(r) . x_t for an S_K matrix.  N == 1 reads the packed copy of an S8_K matrix when the model built one (Ling's gemv_s8p1: aligned wide loads, bit-identical to gemv_sk).
std::unordered_set<const uint8_t*>& s8f_skip();   // q4_model.cu
// STRATA_Q4_D_S8F (default on, 0 = off): the decode GEMVs read the file form of the S8_K matrices (no packed copy needed; q4_gemv.cu gemv_s8f)
inline bool d_s8f_on() { static const bool on = [] { const char* e = std::getenv("STRATA_Q4_D_S8F"); return !(e && e[0] == '0'); }(); return on; }   // default ON (STRATA_Q4_D_S8F=0 off): only matrices without a packed copy use it
// STRATA_Q4_D_WIN=1: windows of 5..16 tokens (a speculative verify of K up to 15 drafts) run on the same GEMV as 1..4 (the per-token arithmetic is identical for every N) instead of Ling's generic gemv_sk
inline bool g_win_gemv = false;   // set by the engine while it builds / runs a verify window (STRATA_Q4_D_WIN=0 keeps Ling's generic GEMV for windows of 5..16)
inline int g_win_dev = -1;        // active CUDA device during verify window (used by Blackwell m16n8k32 verify dispatch)
inline int d_wmma_min_n() {
    static const int v = [] {
        if (const char* e = std::getenv("STRATA_Q4_WMMA_MIN_N")) {
            const int n = std::atoi(e);
            if (n >= 2 && n <= 17) return n;
        }
        return 5;
    }();
    return v;
}
inline int d_gemv_nmax() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_Q4_D_WIN");
        if (e && e[0] == '0') return 4;
        if (e && e[0] == '1') return 16;
        return std::max(1, d_wmma_min_n() - 1);
    }();
    return v;
}
// STRATA_HALO_Q4 fast form: barrier-free WPR=1 Q8_1 + v_dot4 dense S8_K / S4_K..S6_K decode & verify GEMVs (default false; set by Q4Engine::init only under halo == 2).
inline bool g_halo_dense_q8 = false;
inline bool g_halo_s6_q8 = false;
inline bool gemv_dense_can_pre_q8(const DevMat& m, int N) {
    if (!m.p || m.qp || (m.cols & 255) != 0 || N < 1 || N > d_gemv_nmax()) return false;
    if (m.code == ling32::kCodeS8KT16) return g_halo_dense_q8 && (m.rows & 15) == 0;
    if (m.code == 8) return g_halo_dense_q8 && d_s8f_on() && !(N <= 4 && s8f_skip().count(m.p));
    if (m.code == 4 || m.code == 5 || m.code == 6) return g_halo_s6_q8;
    return false;
}
inline void gemv_dense(const DevMat& m, const float* x, int N, float* out, int out_stride, cudaStream_t s) {
    if (m.code == ling32::kCodeS8KT16 && m.p) {
        if (N <= d_gemv_nmax()) {
            if (g_halo_dense_q8 && gpu::halo_dense_q8_ready()) {
                gpu::gemv_s8t16_q8_halo(m.p, m.rows, m.cols, x, N, out, out_stride, s);
            } else {
                gpu::gemv_s8t16_f32(m.p, m.rows, m.cols, x, N, out, out_stride, s);
            }
            return;
        }
        if (N > 1 && gpu::g_dense_tc_min_n > 0 && N >= gpu::g_dense_tc_min_n &&
            gpu::dense_gemm(m.p, m.code, m.rows, m.cols, nullptr, nullptr, x, N, out, out_stride, s)) return;
        gpu::gemv_s8t16_f32(m.p, m.rows, m.cols, x, N, out, out_stride, s);
        return;
    }
    if (!m.p && m.qp && m.ep) {
        if (N <= d_gemv_nmax()) { gpu::gemv_s8_split(m.qp, m.ep, m.rows, m.cols, x, N, out, out_stride, s); return; }
        if (N > 1 && gpu::g_dense_tc_min_n > 0 && N >= gpu::g_dense_tc_min_n &&
            gpu::dense_gemm(m.p, m.code, m.rows, m.cols, m.qp, m.ep, x, N, out, out_stride, s)) return;
        gpu::gemv_s8_split(m.qp, m.ep, m.rows, m.cols, x, N, out, out_stride, s);
        return;
    }
    if (N <= d_gemv_nmax() && m.qp && m.ep) gpu::gemv_s8_split(m.qp, m.ep, m.rows, m.cols, x, N, out, out_stride, s);
    else if (g_halo_dense_q8 && d_s8f_on() && N <= d_gemv_nmax() && m.code == 8 && m.p && (m.cols & 255) == 0 && !(N <= 4 && s8f_skip().count(m.p))) gpu::gemv_s8f_q8_halo(m.p, m.rows, m.cols, x, N, out, out_stride, s);
    else if (d_s8f_on() && N <= d_gemv_nmax() && m.code == 8 && m.p && (m.cols & 255) == 0 && !(N <= 4 && s8f_skip().count(m.p))) gpu::gemv_s8f(m.p, m.rows, m.cols, x, N, out, out_stride, s);
    else if (g_halo_s6_q8 && N <= d_gemv_nmax() && (m.code == 4 || m.code == 5 || m.code == 6) && m.p && (m.cols & 255) == 0 && gpu::halo_dense_q8_ready()) {
#ifdef Q4_HC_HAS_SKF_Q8
        gpu::gemv_skf_q8_halo(m.p, m.code, m.rows, m.cols, x, N, out, out_stride, s);
#else
        ling32::gpu::quant_q8(x, gpu::halo_dense_q8_buf(), N, m.cols, false, s);
        ling32::gpu::gemv_sk(m.p, m.code, m.rows, m.cols, gpu::halo_dense_q8_buf(), true, N, out, out_stride, false, s);
#endif
    }
    else if (N > 1 && gpu::g_dense_tc_min_n > 0 && N >= gpu::g_dense_tc_min_n && gpu::dense_gemm(m.p, m.code, m.rows, m.cols, m.qp, m.ep, x, N, out, out_stride, s)) return;   // prefill batches: tensor cores (q4_prefill.hpp)
    else ling32::gpu::gemv_sk(m.p, m.code, m.rows, m.cols, x, false, N, out, out_stride, false, s);
}
// Variant that reuses caller-quantized Q8_1 activations `q8x` across projections sharing the same input `x`.
inline void gemv_dense_pre_q8(const DevMat& m, const float* x, const ling32::gpu::Q8Blk* q8x, int N, float* out, int out_stride, cudaStream_t s) {
    if (q8x && gemv_dense_can_pre_q8(m, N)) {
        if (m.code == ling32::kCodeS8KT16) {
            gpu::gemv_s8t16_q8_pre_halo(m.p, m.rows, m.cols, q8x, N, out, out_stride, s);
            return;
        }
        if (m.code == 8) {
            gpu::gemv_s8f_q8_pre_halo(m.p, m.rows, m.cols, q8x, N, out, out_stride, s);
            return;
        }
#ifdef Q4_HC_HAS_SKF_Q8
        gpu::gemv_skf_q8_pre_halo(m.p, m.code, m.rows, m.cols, q8x, N, out, out_stride, s);
#else
        ling32::gpu::gemv_sk(m.p, m.code, m.rows, m.cols, q8x, true, N, out, out_stride, false, s);
#endif
        return;
    }
    gemv_dense(m, x, N, out, out_stride, s);
}

struct LoadOptions {
    bool load_experts = true;        // false: trunk only (tests on a small card)
    bool verify_upload = false;      // compare every uploaded tensor with the file's bytes (slow)
    int device = 0;
    uint64_t reserve_bytes = 0;      // VRAM to leave free (activations, KV, state)
    bool embed_on_host = false;      // keep embed_tokens in pinned host memory (12 GB cards; the lookup copies N rows)
    bool embed_on_disk = false;      // offload embed_tokens to NVMe O_DIRECT + bounded LRU (~33 MiB at 16K rows, saves ~490 MiB RAM)
    int embed_cache_rows = 16384;    // LRU row capacity when embed_on_disk == true (pre-allocated once before seal())
    std::function<void(uint64_t)> on_progress;   // optional cumulative loaded trunk-byte callback (null outside --serve)
};

// Which routed experts live in VRAM (GpuModel::load_experts, q4_tier.cu).  The rest are read in place from pinned host memory through the slab_ptrs table.
struct ExpertPlan {
    uint64_t vram_budget = ~0ull;      // bytes of the VRAM pool for expert slabs (all of them when it is large enough)
    double vram_frac = -1.0;           // >= 0: instead, this fraction of the expert BYTES goes to VRAM (measurements)
    std::vector<uint32_t> order;       // (layer * n_exp + expert), hottest first; empty = expert id order
    std::function<void(uint64_t)> on_progress;   // optional cumulative loaded expert-byte callback (null outside --serve)
};

// An expert tier that has experts which are in neither the card nor pinned RAM (the SSD tier): before the routed experts of layer il run, the engine calls stage() with the
// routing of the layer (d_ridx, n_pairs = N * top_k, on the device); the tier makes every selected expert addressable through the slab table (reads it from the drive into a pinned
// ring), then returns.  It synchronises the stream, so the decode graphs are not used while a stager is set.
struct ExpertStager {
    virtual ~ExpertStager() = default;
    virtual bool stage(int il, int n_pairs, const int* d_ridx, cudaStream_t s, std::string& err) = 0;
};

// Runtime expert usage tracking (the elastic tier, q4_elastic.hpp): the engine counts the experts every MoE layer routed into d_usage (device, [layer * n_exp + expert], one atomic add per pick, inside
// the captured graphs too) and calls tick() at the start of every forward().  Once in a while tick() synchronises the stream, reads and clears the counts and swaps a hot expert of the RAM tier with a
// cold one of the card between two forward() calls.  Placement only: the arithmetic never depends on where a slab is.
struct ExpertTracker {
    virtual ~ExpertTracker() = default;
    virtual bool tick(int n_tokens, cudaStream_t s, std::string& err) = 0;
};

class GpuModel {
public:
    GpuModel() = default;
    ~GpuModel() { release(); }
    GpuModel(const GpuModel&) = delete;
    GpuModel& operator=(const GpuModel&) = delete;

    bool load(const Q4File& f, const LoadOptions& opt, std::string& err);
    // After load() with load_experts = false: the routed experts, hottest first into a VRAM pool, the rest into pinned host memory (all in VRAM when the budget allows)
    bool load_experts(const Q4File& f, const ExpertPlan& plan, std::string& err);
    uint64_t expert_vram_bytes = 0, expert_host_bytes = 0;
    int experts_vram = 0, experts_host = 0;
    ExpertTracker* tracker = nullptr;      // set by the elastic tier when the usage tracking is on
    float* d_usage = nullptr;              // the routed-expert counts since the last tick
    ExpertStager* stager = nullptr;        // set by the elastic tier when some experts live on the drive
    std::vector<uint8_t> expert_in_vram;   // [il * n_exp + eid]
    // packed copies (int8 codes + fp32 group scales) of every S8_K trunk matrix for the single-token GEMV (gemv_dense); skipped (returns true, nothing built)
    // when less than keep_free bytes of device memory would remain
    bool build_packed_s8(uint64_t keep_free, std::string& err);
    uint64_t packed_bytes = 0;
    // STRATA_HALO_Q4 fast form: optional Section-2 GPU hot-seed PLE (ple_hot_seed_ids_u32 + ple_hot_seed_q8_0, ~35.65 MB); returns true with ple_seed_rows == 0 if absent
    bool load_ple_hot_seed(const Q4File& f, std::string& err);
    const uint8_t* d_ple_seed_q8 = nullptr;
    int ple_seed_rows = 0;
    int ple_seed_row_bytes = 0;
    int ple_seed_head_dim = 0;
    std::vector<uint32_t> ple_seed_ids;     // [ple_seed_rows]
    std::vector<uint32_t> ple_seed_order;   // sorted index into ple_seed_ids for O(log N) lookup
    void release();

    Q4Cfg cfg;
    std::vector<Layer> layers;
    DevMat embed, head;              // S8_K [V, D]
    const uint8_t* h_embed = nullptr;   // embed_on_host: pinned S8_K bytes
    mutable EmbedDiskStore embed_disk;  // embed_on_disk: O_DIRECT NVMe reader + fixed LRU cache
    HcWeights mixer;                 // final hyper_connection_mixer (no inject)
    const uint8_t* d_sec4 = nullptr;
    std::vector<ExpertDesc> experts; // host copy, [il * n_exp + eid]
    ExpertDesc* d_experts = nullptr;
    const uint8_t* const* d_slab_ptrs = nullptr;
    int min_code = 8;                // smallest code among the experts
    bool has_code[16] = {false};     // which expert codes occur (gu or dn)
    bool sxd_is_inv = false;         // STRATA_SEC4_FLAG_INV_SXD: expert slab prefix holds fp16(1/S_xd)
    bool has_2m_aligned_weights = false;  // Section 1 / 4 packed at 2 MiB alignment
    uint16_t tile_layout_id = 1;     // header.tile_layout_id (1 = row-major, 2 = TILE_16x64_W32_SOA)

    // Optional Section 2 lossless Cauchy-Schwarz lm_head pruning metadata (lm_head_cs_q4_proxy + lm_head_cs_err_norms_fp16)
    const uint8_t* d_lm_head_cs_proxy = nullptr;
    const uint16_t* d_lm_head_cs_norms = nullptr;
    uint32_t lm_head_cs_scales_off = 0;
    uint32_t lm_head_cs_weights_off = 0;
    uint64_t lm_head_cs_bytes = 0;
    bool lm_head_cs_ready() const noexcept { return d_lm_head_cs_proxy != nullptr && d_lm_head_cs_norms != nullptr; }

    uint64_t trunk_bytes = 0, expert_bytes = 0;
    double load_seconds = 0;
    std::string report() const;

private:
    uint8_t* arena_ = nullptr;
    uint8_t* arena_host_ = nullptr;    // CPU-writable mapped pointer for arena_ (WeightsNonCoherent)
    size_t arena_size_ = 0;
    uint8_t* sec4_ = nullptr;
    uint8_t* sec4_host_ = nullptr;     // CPU-writable mapped pointer for sec4_ (WeightsNonCoherent)
    uint8_t* h_embed_buf_ = nullptr;
    uint8_t* h_sec4_ = nullptr;        // pinned host block of the experts that do not fit the card (load_experts)
    uint8_t* ple_seed_buf_ = nullptr;  // STRATA_HALO_Q4: device Q8_0 hot-seed PLE buffer
    uint8_t* lm_head_cs_buf_ = nullptr; // Sec 2 lossless Cauchy-Schwarz lm_head proxy + FP16 err norms
    int device_ = 0;
    std::vector<void*> packed_bufs_;
    const uint8_t** slab_tab_ = nullptr;
    bool arena_from_pool_ = false;
    bool sec4_from_pool_ = false;
    bool d_experts_from_pool_ = false;
    bool slab_tab_from_pool_ = false;
    bool h_embed_from_pool_ = false;
    bool h_sec4_from_pool_ = false;
    bool ple_seed_from_pool_ = false;
    bool lm_head_cs_from_pool_ = false;
    bool packed_from_pool_ = false;
    friend struct LoaderImpl;
};

}  // namespace strata::q4lite
