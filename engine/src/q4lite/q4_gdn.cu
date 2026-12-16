// src/q4lite/q4_gdn.cu - Unified PM-driven GDN orchestration (P5).
// Delegates all GPU compute to strata::kernels::pm (gdn_engine.cuh) with analytical
// decode / direct-recurrence / fused-WMMA+tail dispatch across all N (pow2 & non-pow2).
#include "q4_gdn.hpp"
#include "q4_arch_switches.hpp"
#include "q4_gdn_tc.hpp"
#include "q4_halo.hpp"
#include "q4_gdn_halo.cuh"
#include "q4/runtime_config.hpp"

#include "strata/core/geometry.hpp"
#include "strata/core/q4_arch_switch.hpp"
#include "strata/kernels/fused_gdn.hpp"
#include "strata/kernels/gdn_pairing.hpp"
#include "strata/kernels/pm/gdn_engine.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::q4lite {
namespace {

namespace pm = strata::kernels::pm;
constexpr int S = pm::GdnArchSpec::kStateDim;
constexpr float kEps = 1e-6f;

__global__ void ssm_a_kernel(const float* __restrict__ A_log, float* __restrict__ out, int n) {
    const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = -expf(A_log[i]);
}

bool fail(std::string& err, const char* what) {
    err = what;
    return false;
}
bool launch_ok(std::string& err, const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}
bool shape_ok(const GdnShape& s, std::string& err) {
    const auto& g = strata::core::kCompiledGeometry;
    if (s.S != g.ssm_state_size || s.hk != g.ssm_k_heads || s.hv != g.ssm_v_heads || s.conv_k != 4 || s.S != S) {
        err = "gdn: the shape differs from the compiled geometry (core/geometry.hpp)";
        return false;
    }
    return true;
}
inline size_t al16(size_t x) { return (x + 15u) & ~size_t(15); }

inline size_t gdn_oc_bytes(const GdnShape& s, int max_n) {
    // Fused-prep WMMA eliminates tp global scratch; sc.oc holds y16 directly [max_n, val_dim].
    return al16(static_cast<size_t>(std::max(1, max_n)) * static_cast<size_t>(s.val_dim()) * sizeof(uint16_t));
}

inline void launch_recurrence(const GdnShape& s, const GdnWeights& w, const GdnState& st,
                              const float* h_f32, const _Float16* h_f16,
                              const float* gate, const float* beta, const float* z,
                              float* y_f32, uint16_t* y_f16, int N, cudaStream_t stream) {
    if (N <= 0) return;
    const int C = s.conv_dim();
    if (st.S_bf16) {
        pm::k_gdn_recurrence_advance<pm::GdnStateFmt::Bf16x2>
            <<<static_cast<unsigned>(s.hv), dim3(S / 2, pm::GdnArchSpec::kRG), 0, stream>>>(
                st.S_bf16, h_f32, h_f16, gate, beta, z, w.norm, kEps, y_f32, y_f16, N, C, s.hk, s.hv);
    } else {
        pm::k_gdn_recurrence_advance<pm::GdnStateFmt::Fp32>
            <<<static_cast<unsigned>(s.hv), dim3(S, pm::GdnArchSpec::kRG), 0, stream>>>(
                st.S, h_f32, h_f16, gate, beta, z, w.norm, kEps, y_f32, y_f16, N, C, s.hk, s.hv);
    }
}

}  // namespace

bool gdn_bf16_enabled() {
    static const bool sub = halo_q4_env_sub("STRATA_HALO_Q4_GDN_BF16", true);
    return sub && halo_q4_fast();
}

size_t gdn_state_bytes_for(const GdnShape& s, bool bf16) {
    return static_cast<size_t>(s.hv) * s.S * s.S * (bf16 ? sizeof(uint16_t) : sizeof(float));
}
size_t gdn_state_bytes(const GdnShape& s) {
    return static_cast<size_t>(s.hv) * s.S * s.S * sizeof(float);
}
size_t gdn_state_bytes_bf16(const GdnShape& s) {
    return static_cast<size_t>(s.hv) * s.S * s.S * sizeof(uint16_t);
}
size_t gdn_hist_bytes(const GdnShape& s) {
    return static_cast<size_t>(s.conv_dim()) * (s.conv_k - 1) * sizeof(float);
}

size_t gdn_scratch_bytes(const GdnShape& s, int max_n) {
    return gdn_oc_bytes(s, max_n) + al16(static_cast<size_t>(max_n) * s.conv_dim() * 4) +
           2 * al16(static_cast<size_t>(max_n) * s.hv * 4) + 16;
}
bool gdn_scratch_assign(const GdnShape& s, int max_n, void* base, GdnScratch& o) {
    if (!base) return false;
    uint8_t* p = static_cast<uint8_t*>(base);
    o.max_n = max_n;
    // Place o.oc FIRST so y16 remains at the low end of scratch_union during Step 3 out_proj.
    o.oc = reinterpret_cast<float*>(p);   p += gdn_oc_bytes(s, max_n);
    o.h = reinterpret_cast<float*>(p);    p += al16(static_cast<size_t>(max_n) * s.conv_dim() * 4);
    o.gate = reinterpret_cast<float*>(p); p += al16(static_cast<size_t>(max_n) * s.hv * 4);
    o.beta = reinterpret_cast<float*>(p); p += al16(static_cast<size_t>(max_n) * s.hv * 4);
    o.S_tmp = nullptr;   // Unified BF16/FP32 WMMA + recurrence never needs S_tmp conversion!
    o.keep = reinterpret_cast<int32_t*>(p);
    return true;
}

size_t gdn_verify_bytes(const GdnShape& s, int max_n) {
    const size_t n = static_cast<size_t>(std::max(kGdnVerifyMax, max_n));
    const size_t k_dim = static_cast<size_t>(s.hk) * s.S;
    const size_t v_dim = static_cast<size_t>(s.hv) * s.S;
    return al16(n * s.conv_dim() * 4) + al16(n * k_dim * 4) + al16(n * v_dim * 4) + al16(n * s.hv * 4);
}
bool gdn_verify_assign(const GdnShape& s, void* base, GdnVerifyBuf& o, int max_n) {
    if (!base) return false;
    const int cap = std::max(kGdnVerifyMax, max_n);
    const size_t n = static_cast<size_t>(cap);
    const size_t k_dim = static_cast<size_t>(s.hk) * s.S;
    const size_t v_dim = static_cast<size_t>(s.hv) * s.S;
    uint8_t* p = static_cast<uint8_t*>(base);
    o.qkv  = reinterpret_cast<float*>(p); p += al16(n * s.conv_dim() * 4);
    o.k    = reinterpret_cast<float*>(p); p += al16(n * k_dim * 4);
    o.u    = reinterpret_cast<float*>(p); p += al16(n * v_dim * 4);
    o.gate = reinterpret_cast<float*>(p);
    o.n = 0;
    o.cap = cap;
    return true;
}

void gdn_ssm_a_from_alog(const float* A_log, float* ssm_a, int hv, cudaStream_t st) {
    ssm_a_kernel<<<(hv + 127) / 128, 128, 0, st>>>(A_log, ssm_a, hv);
}

void gdn_state_reset(const GdnShape& s, const GdnState& st, cudaStream_t stream) {
    if (st.S_bf16) cudaMemsetAsync(st.S_bf16, 0, gdn_state_bytes_bf16(s), stream);
    else if (st.S) cudaMemsetAsync(st.S, 0, gdn_state_bytes(s), stream);
    cudaMemsetAsync(st.hist, 0, gdn_hist_bytes(s), stream);
}

bool gdn_run_batch(const GdnShape& s, const GdnWeights& w, const GdnState* const* sts, int B, GdnScratch& sc,
                   const float* qkv, const float* z, const float* a, const float* b, float* y,
                   cudaStream_t stream, std::string& err) {
    if (!shape_ok(s, err)) return false;
    if (B < 1 || B > sc.max_n) return fail(err, "gdn_run_batch: B out of range of the scratch");
    const int C = s.conv_dim(), qk_heads = 2 * s.hk;
    const bool bf16 = sts[0]->S_bf16 != nullptr;
    for (int off = 0; off < B; off += pm::GdnArchSpec::kMaxBatch) {
        const int nb = std::min(pm::GdnArchSpec::kMaxBatch, B - off);
        pm::GdnBatchPtrs ptrs{};
        for (int i = 0; i < nb; ++i) {
            const GdnState* st = sts[off + i];
            ptrs.state[i] = bf16 ? static_cast<void*>(st->S_bf16) : static_cast<void*>(st->S);
            ptrs.hist[i] = st->hist;
        }
        const float* qkv_p = qkv + static_cast<size_t>(off) * C;
        const float* z_p   = z   + static_cast<size_t>(off) * s.val_dim();
        const float* a_p   = a   + static_cast<size_t>(off) * s.hv;
        const float* b_p   = b   + static_cast<size_t>(off) * s.hv;
        float* h_p         = sc.h    + static_cast<size_t>(off) * C;
        float* g_p         = sc.gate + static_cast<size_t>(off) * s.hv;
        float* bt_p        = sc.beta + static_cast<size_t>(off) * s.hv;
        float* y_p         = y       + static_cast<size_t>(off) * s.val_dim();
        pm::k_gdn_gates_conv_batch<<<dim3(static_cast<unsigned>(C / S), static_cast<unsigned>(nb)), S, 0, stream>>>(
            ptrs, qkv_p, w.conv, a_p, b_p, w.dt_bias, w.ssm_a, h_p, g_p, bt_p, C, qk_heads, s.hv, kEps);
        if (bf16) {
            pm::k_gdn_step_norm_batch<pm::GdnStateFmt::Bf16x2>
                <<<dim3(static_cast<unsigned>(s.hv), static_cast<unsigned>(nb)), dim3(S / 2, pm::GdnArchSpec::kRG), 0, stream>>>(
                    ptrs, h_p, g_p, bt_p, z_p, w.norm, kEps, y_p, C, s.hk, s.hv);
        } else {
            pm::k_gdn_step_norm_batch<pm::GdnStateFmt::Fp32>
                <<<dim3(static_cast<unsigned>(s.hv), static_cast<unsigned>(nb)), dim3(S, pm::GdnArchSpec::kRG), 0, stream>>>(
                    ptrs, h_p, g_p, bt_p, z_p, w.norm, kEps, y_p, C, s.hk, s.hv);
        }
    }
    return launch_ok(err, "gdn_run_batch");
}

bool gdn_run(const GdnShape& s, const GdnWeights& w, const GdnState& st, GdnScratch& sc,
             const float* qkv, const float* z, const float* a, const float* b,
             int N, float* y, cudaStream_t stream, std::string& err) {
    if (!shape_ok(s, err)) return false;
    if (N < 1 || N > sc.max_n) return fail(err, "gdn_run: N out of range of the scratch");
    if (N == 1) {
        const GdnState* stp = &st;
        return gdn_run_batch(s, w, &stp, 1, sc, qkv, z, a, b, y, stream, err);
    }

    const int C = s.conv_dim(), qk_heads = 2 * s.hk;
#if defined(STRATA_USE_HIP)
    static const bool no_chunk = std::getenv("STRATA_Q4_HIP_NO_CHUNK") != nullptr;
#else
    static const bool no_chunk = std::getenv("STRATA_Q4_NO_CHUNK") != nullptr;
#endif
    const bool allow_wmma = !no_chunk && Q4RuntimeConfig::get().pf_gdn_tc;
    const pm::GdnDispatchPlan plan = pm::select_gdn_plan(N, s.hv, st.S_bf16 != nullptr, allow_wmma);

    const dim3 cgrid(static_cast<unsigned>((N + 63) / 64), static_cast<unsigned>(C / S));
    const bool use_h16_bf16 = (st.S_bf16 != nullptr) && (plan.kind == pm::GdnDispatchKind::WmmaBulkPlusTail);

    if (use_h16_bf16) {
#if defined(STRATA_USE_HIP)
        _Float16* h16 = reinterpret_cast<_Float16*>(sc.h);
        pm::k_gdn_prefill_gates_conv<true><<<cgrid, S, 0, stream>>>(
            st.hist, qkv, w.conv, a, b, w.dt_bias, w.ssm_a, h16, sc.gate, sc.beta, N, C, qk_heads, s.hv, kEps);
        pm::k_gdn_conv_hist_unified<<<(C + 127) / 128, 128, 0, stream>>>(st.hist, qkv, C, nullptr, nullptr, N);
        constexpr int kHK = strata::core::kCompiledGeometry.ssm_k_heads;
        constexpr int kHV = strata::core::kCompiledGeometry.ssm_v_heads;
        constexpr int kC  = strata::core::kCompiledGeometry.ssm_conv_channels;
        pm::k_gdn_wmma_scan_fused<kHK, kHV, kC, true, true><<<kHV, 512, 0, stream>>>(
            st.S_bf16, h16, sc.gate, sc.beta, z, w.norm, kEps, y, nullptr, plan.wmma_tokens, static_cast<int64_t>(s.val_dim()));
        if (plan.tail_tokens > 0) {
            const int t0 = plan.wmma_tokens;
            launch_recurrence(s, w, st, nullptr, h16 + static_cast<size_t>(t0) * C,
                              sc.gate + static_cast<size_t>(t0) * s.hv, sc.beta + static_cast<size_t>(t0) * s.hv,
                              z + static_cast<size_t>(t0) * s.val_dim(), y + static_cast<size_t>(t0) * s.val_dim(),
                              nullptr, plan.tail_tokens, stream);
        }
        return launch_ok(err, "gdn_run(bf16_hybrid)");
#endif
    }

    pm::k_gdn_prefill_gates_conv<false><<<cgrid, S, 0, stream>>>(
        st.hist, qkv, w.conv, a, b, w.dt_bias, w.ssm_a, sc.h, sc.gate, sc.beta, N, C, qk_heads, s.hv, kEps);
    pm::k_gdn_conv_hist_unified<<<(C + 127) / 128, 128, 0, stream>>>(st.hist, qkv, C, nullptr, nullptr, N);

    int t_done = 0;
    if (plan.kind == pm::GdnDispatchKind::WmmaBulkPlusTail && !st.S_bf16) {
        if (gdn_wmma_scan(st.S, sc.h, sc.gate, sc.beta, z, w.norm, kEps, sc.oc, plan.wmma_tokens, y, stream)) {
            t_done = plan.wmma_tokens;
        }
    }
    if (t_done < N) {
        launch_recurrence(s, w, st, sc.h + static_cast<size_t>(t_done) * C, nullptr,
                          sc.gate + static_cast<size_t>(t_done) * s.hv, sc.beta + static_cast<size_t>(t_done) * s.hv,
                          z + static_cast<size_t>(t_done) * s.val_dim(), y + static_cast<size_t>(t_done) * s.val_dim(),
                          nullptr, N - t_done, stream);
    }
    return launch_ok(err, "gdn_run");
}

bool gdn_run_prefill_y16(const GdnShape& s, const GdnWeights& w, const GdnState& st, GdnScratch& sc, const float* qkv,
                         const float* z, const float* a, const float* b, int N, const uint16_t*& y16_out,
                         cudaStream_t stream, std::string& err) {
    y16_out = nullptr;
#if defined(STRATA_USE_HIP)
    const bool h16_on = Q4RuntimeConfig::get().halo_gdn_h16;
    const bool tc_scan = Q4RuntimeConfig::get().pf_gdn_tc;
    if (!h16_on || !tc_scan || !halo_q4_fast() || N < 2 || N > sc.max_n) return false;
    constexpr int kHK = strata::core::kCompiledGeometry.ssm_k_heads;
    constexpr int kHV = strata::core::kCompiledGeometry.ssm_v_heads;
    constexpr int kC  = strata::core::kCompiledGeometry.ssm_conv_channels;
    if (s.hk != kHK || s.hv != kHV || s.S != S || s.conv_k != 4) return false;
    if (!shape_ok(s, err)) return false;

    const int qk_heads = 2 * kHK;
    _Float16* h16 = reinterpret_cast<_Float16*>(sc.h);
    uint16_t* y16 = reinterpret_cast<uint16_t*>(sc.oc);   // zero tp offset!
    const dim3 cgrid(static_cast<unsigned>((N + 63) / 64), static_cast<unsigned>(kC / S));
    pm::k_gdn_prefill_gates_conv<true><<<cgrid, S, 0, stream>>>(
        st.hist, qkv, w.conv, a, b, w.dt_bias, w.ssm_a, h16, sc.gate, sc.beta, N, kC, qk_heads, kHV, kEps);
    pm::k_gdn_conv_hist_unified<<<(kC + 127) / 128, 128, 0, stream>>>(st.hist, qkv, kC, nullptr, nullptr, N);

    const pm::GdnDispatchPlan plan = pm::select_gdn_plan(N, kHV, st.S_bf16 != nullptr, tc_scan);
    int t_done = 0;
    if (plan.kind == pm::GdnDispatchKind::WmmaBulkPlusTail && plan.wmma_tokens > 0) {
        if (st.S_bf16) {
            pm::k_gdn_wmma_scan_fused<kHK, kHV, kC, true, true><<<kHV, 512, 0, stream>>>(
                st.S_bf16, h16, sc.gate, sc.beta, z, w.norm, kEps, nullptr, y16,
                plan.wmma_tokens, static_cast<int64_t>(kHV * S));
        } else {
            pm::k_gdn_wmma_scan_fused<kHK, kHV, kC, true, false><<<kHV, 512, 0, stream>>>(
                st.S, h16, sc.gate, sc.beta, z, w.norm, kEps, nullptr, y16,
                plan.wmma_tokens, static_cast<int64_t>(kHV * S));
        }
        t_done = plan.wmma_tokens;
    }
    if (t_done < N) {
        // Zero-padding direct recurrence for short N (<32) or non-pow2 WMMA tails (N % 16)!
        launch_recurrence(s, w, st, nullptr, h16 + static_cast<size_t>(t_done) * kC,
                          sc.gate + static_cast<size_t>(t_done) * kHV, sc.beta + static_cast<size_t>(t_done) * kHV,
                          z + static_cast<size_t>(t_done) * (kHV * S), nullptr,
                          y16 + static_cast<size_t>(t_done) * (kHV * S), N - t_done, stream);
    }
    if (!launch_ok(err, "gdn_run_prefill_y16")) return false;
    y16_out = y16;
    return true;
#else
    (void) s; (void) w; (void) st; (void) sc; (void) qkv; (void) z; (void) a; (void) b; (void) N; (void) stream; (void) err;
    return false;
#endif
}

bool gdn_verify(const GdnShape& s, const GdnWeights& w, const GdnState& st, GdnScratch& sc, GdnVerifyBuf& vb,
                const float* qkv, const float* z, const float* a, const float* b, int N, float* y,
                cudaStream_t stream, std::string& err) {
    if (!shape_ok(s, err)) return false;
    if (N < 1 || N > kGdnVerifyMax || N > vb.cap || N > sc.max_n) return fail(err, "gdn_verify: N out of range");
    const int C = s.conv_dim(), qk_heads = 2 * s.hk;
    pm::k_gdn_verify_gates_conv<pm::GdnTopo::Linear><<<static_cast<unsigned>(C / S), S, 0, stream>>>(
        st.hist, qkv, w.conv, a, b, w.dt_bias, w.ssm_a, nullptr, vb.qkv, sc.h, vb.k, vb.u, vb.gate, sc.beta,
        N, C, qk_heads, s.hv, kEps);
    if (st.S_bf16) {
        pm::k_gdn_verify_cached_u<pm::GdnStateFmt::Bf16x2, pm::GdnTopo::Linear>
            <<<dim3(static_cast<unsigned>(s.hv), 2u), dim3(32, pm::GdnArchSpec::kRG), 0, stream>>>(
                st.S_bf16, sc.h, vb.k, vb.u, vb.gate, sc.beta, nullptr, nullptr, y, N, s.hk, s.hv);
    } else {
        pm::k_gdn_verify_cached_u<pm::GdnStateFmt::Fp32, pm::GdnTopo::Linear>
            <<<dim3(static_cast<unsigned>(s.hv), 4u), dim3(32, pm::GdnArchSpec::kRG), 0, stream>>>(
                st.S, sc.h, vb.k, vb.u, vb.gate, sc.beta, nullptr, nullptr, y, N, s.hk, s.hv);
    }
    pm::k_gdn_out_norm<<<static_cast<unsigned>(N * s.hv), S, 0, stream>>>(y, z, w.norm, y, kEps);
    vb.n = N;
    return launch_ok(err, "gdn_verify");
}

bool gdn_commit_dev(const GdnShape& s, const GdnWeights& w, const GdnState& st, GdnScratch& sc, const GdnVerifyBuf& vb,
                    int n, const int32_t* keep_dev, cudaStream_t stream, std::string& err) {
    if (!shape_ok(s, err)) return false;
    if (n < 1 || n > kGdnVerifyMax || n > vb.cap) return fail(err, "gdn_commit_dev: n out of range");
    (void) w; (void) sc;
    const int C = s.conv_dim();
    pm::k_gdn_conv_hist_unified<<<(C + 127) / 128, 128, 0, stream>>>(st.hist, vb.qkv, C, nullptr, keep_dev, 0);
    if (st.S_bf16) {
        pm::k_gdn_commit_u<pm::GdnStateFmt::Bf16x2>
            <<<dim3(static_cast<unsigned>(s.hv), 2u), dim3(32, pm::GdnArchSpec::kRG), 0, stream>>>(
                st.S_bf16, vb.k, vb.u, vb.gate, s.hk, s.hv, nullptr, keep_dev, 0);
    } else {
        pm::k_gdn_commit_u<pm::GdnStateFmt::Fp32>
            <<<dim3(static_cast<unsigned>(s.hv), 4u), dim3(32, pm::GdnArchSpec::kRG), 0, stream>>>(
                st.S, vb.k, vb.u, vb.gate, s.hk, s.hv, nullptr, keep_dev, 0);
    }
    return launch_ok(err, "gdn_commit_dev");
}

bool gdn_commit(const GdnShape& s, const GdnWeights& w, const GdnState& st, GdnScratch& sc, GdnVerifyBuf& vb,
                int n_keep, cudaStream_t stream, std::string& err) {
    if (!shape_ok(s, err)) return false;
    if (n_keep < 0 || n_keep > vb.n || n_keep > kGdnVerifyMax) return fail(err, "gdn_commit: n_keep out of range");
    if (n_keep == 0) { vb.n = 0; return true; }
    (void) w; (void) sc;
    const int C = s.conv_dim();
    pm::k_gdn_conv_hist_unified<<<(C + 127) / 128, 128, 0, stream>>>(st.hist, vb.qkv, C, nullptr, nullptr, n_keep);
    if (st.S_bf16) {
        pm::k_gdn_commit_u<pm::GdnStateFmt::Bf16x2>
            <<<dim3(static_cast<unsigned>(s.hv), 2u), dim3(32, pm::GdnArchSpec::kRG), 0, stream>>>(
                st.S_bf16, vb.k, vb.u, vb.gate, s.hk, s.hv, nullptr, nullptr, n_keep);
    } else {
        pm::k_gdn_commit_u<pm::GdnStateFmt::Fp32>
            <<<dim3(static_cast<unsigned>(s.hv), 4u), dim3(32, pm::GdnArchSpec::kRG), 0, stream>>>(
                st.S, vb.k, vb.u, vb.gate, s.hk, s.hv, nullptr, nullptr, n_keep);
    }
    vb.n = 0;
    return launch_ok(err, "gdn_commit");
}

bool gdn_verify_tree(const GdnShape& s, const GdnWeights& w, const GdnState& st, GdnScratch& sc, GdnVerifyBuf& vb,
                     const float* qkv, const float* z, const float* a, const float* b, int N,
                     const int32_t* d_parent, const int32_t* d_gdn_save, const int32_t* d_gdn_load,
                     float* y, cudaStream_t stream, std::string& err) {
    if (!shape_ok(s, err)) return false;
    if (N < 1 || N > kGdnVerifyMax || N > vb.cap || N > sc.max_n) return fail(err, "gdn_verify_tree: N out of range");
    const int C = s.conv_dim(), qk_heads = 2 * s.hk;
    pm::k_gdn_verify_gates_conv<pm::GdnTopo::Tree><<<static_cast<unsigned>(C / S), S, 0, stream>>>(
        st.hist, qkv, w.conv, a, b, w.dt_bias, w.ssm_a, d_parent, vb.qkv, sc.h, vb.k, vb.u, vb.gate, sc.beta,
        N, C, qk_heads, s.hv, kEps);
    if (st.S_bf16) {
        pm::k_gdn_verify_cached_u<pm::GdnStateFmt::Bf16x2, pm::GdnTopo::Tree>
            <<<dim3(static_cast<unsigned>(s.hv), 4u), dim3(16, pm::GdnArchSpec::kRG), 0, stream>>>(
                st.S_bf16, sc.h, vb.k, vb.u, vb.gate, sc.beta, d_gdn_save, d_gdn_load, y, N, s.hk, s.hv);
    } else {
        pm::k_gdn_verify_cached_u<pm::GdnStateFmt::Fp32, pm::GdnTopo::Tree>
            <<<dim3(static_cast<unsigned>(s.hv), 8u), dim3(16, pm::GdnArchSpec::kRG), 0, stream>>>(
                st.S, sc.h, vb.k, vb.u, vb.gate, sc.beta, d_gdn_save, d_gdn_load, y, N, s.hk, s.hv);
    }
    pm::k_gdn_out_norm<<<static_cast<unsigned>(N * s.hv), S, 0, stream>>>(y, z, w.norm, y, kEps);
    vb.n = N;
    return launch_ok(err, "gdn_verify_tree");
}

bool gdn_commit_tree_dev(const GdnShape& s, const GdnWeights& w, const GdnState& st, GdnScratch& sc, const GdnVerifyBuf& vb,
                         int n, const int32_t* d_win_slots, const int32_t* keep_dev, cudaStream_t stream, std::string& err) {
    if (!shape_ok(s, err)) return false;
    if (n < 1 || n > kGdnVerifyMax || n > vb.cap) return fail(err, "gdn_commit_tree_dev: n out of range");
    (void) w; (void) sc;
    const int C = s.conv_dim();
    pm::k_gdn_conv_hist_unified<<<(C + 127) / 128, 128, 0, stream>>>(st.hist, vb.qkv, C, d_win_slots, keep_dev, 0);
    if (st.S_bf16) {
        pm::k_gdn_commit_u<pm::GdnStateFmt::Bf16x2>
            <<<dim3(static_cast<unsigned>(s.hv), 2u), dim3(32, pm::GdnArchSpec::kRG), 0, stream>>>(
                st.S_bf16, vb.k, vb.u, vb.gate, s.hk, s.hv, d_win_slots, keep_dev, 0);
    } else {
        pm::k_gdn_commit_u<pm::GdnStateFmt::Fp32>
            <<<dim3(static_cast<unsigned>(s.hv), 4u), dim3(32, pm::GdnArchSpec::kRG), 0, stream>>>(
                st.S, vb.k, vb.u, vb.gate, s.hk, s.hv, d_win_slots, keep_dev, 0);
    }
    return launch_ok(err, "gdn_commit_tree_dev");
}

}  // namespace strata::q4lite
