// src/q4lite/q4_gdn.cu - see q4_gdn.hpp.  The recurrence kernels are Flash-Next's (fused_gdn.cu, verify_kernels.cu, prefill/gdn_chunk.cu) compiled at the
// q4_lite geometry with STRATA_GDN_PAIR_GROUPED; this file adds the small glue kernels whose contract differs from the GGUF engine's (gates from raw projections,
// a prefill-form conv + silu + l2 kernel, the gated norm of the chunk path).  Plain CUDA: no tensor cores, no PTX, warp size 32 only in the reductions.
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
#include "strata/kernels/verify_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::q4lite {
namespace {

constexpr int S = 128;       // head dim == the kernels' compile-time state size
constexpr int kWarp = 32;    // reduction width (the kernels below only need a power of two <= 32)
constexpr float kEps = 1e-6f;

// ssm_a = -exp(A_log)
__global__ void ssm_a_kernel(const float* __restrict__ A_log, float* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = -expf(A_log[i]);
}

// gate = ssm_a * softplus(a + dt_bias)  (ssm_a = -exp(A_log)),  beta = sigmoid(b);  F.softplus: x > 20 ? x : log1p(exp(x))
__global__ void gates_kernel(const float* __restrict__ a, const float* __restrict__ b, const float* __restrict__ dt,
                             const float* __restrict__ ssm_a, float* __restrict__ gate, float* __restrict__ beta, int hv, int total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int h = i % hv;
    const float v = a[i] + dt[h];
    const float sp = v > 20.0f ? v : log1pf(expf(v));
    gate[i] = sp * ssm_a[h];
    beta[i] = 1.0f / (1.0f + expf(-b[i]));
}

// Prefill-form conv: for token t and channel c, out = silu(sum_k w[c][k] * x[t - 3 + k]) with x = [hist(3) | qkv_0 .. qkv_{N-1}] (tap 0 = oldest);
// the first qk_heads 128-channel blocks (q then k) are then l2-normalised (x / sqrt(sum + eps), eps 1e-6).  Grid (N, conv_dim / 128), block 128.
// History is read, NOT written (conv_hist_kernel does that after every block has read it).
__global__ void __launch_bounds__(S) conv_l2_kernel(const float* __restrict__ hist, const float* __restrict__ qkv, const float* __restrict__ w,
                                                    float* __restrict__ h, int C, int qk_heads, float eps) {
    __shared__ float part[S / kWarp];
    const int t = blockIdx.x;
    const int c = blockIdx.y * S + threadIdx.x;
    float x[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int j = t - 3 + k;   // index into the new inputs; negative: the history (j + 3 is its slot)
        x[k] = j >= 0 ? qkv[(size_t) j * C + c] : hist[(size_t) c * 3 + (j + 3)];
    }
    const float sum = x[0] * w[(size_t) c * 4] + x[1] * w[(size_t) c * 4 + 1] + x[2] * w[(size_t) c * 4 + 2] + x[3] * w[(size_t) c * 4 + 3];
    float y = sum / (1.0f + expf(-sum));
    if ((int) blockIdx.y < qk_heads) {
        float sq = y * y;
        for (int o = kWarp / 2; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        if ((threadIdx.x & (kWarp - 1)) == 0) part[threadIdx.x / kWarp] = sq;
        __syncthreads();
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < S / kWarp; ++i) ss += part[i];
        y *= rsqrtf(ss + eps);
    }
    h[(size_t) t * C + c] = y;
}

// hist <- the last 3 entries of [hist | qkv_0 .. qkv_{N-1}] (each thread owns one channel, in place)
__global__ void conv_hist_kernel(float* __restrict__ hist, const float* __restrict__ qkv, int N, int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float nh[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = N + j;   // index in [hist(3) | inputs]
        nh[j] = i < 3 ? hist[(size_t) c * 3 + i] : qkv[(size_t) (i - 3) * C + c];
    }
#pragma unroll
    for (int j = 0; j < 3; ++j) hist[(size_t) c * 3 + j] = nh[j];
}

// y[r] = oc[r] * rsqrt(mean(oc[r]^2) + eps) * gamma * sigmoid(z[r]) for rows of S (one block of S threads per row; supports in-place oc == y)
__global__ void __launch_bounds__(S) out_norm_kernel(const float* oc, const float* __restrict__ z, const float* __restrict__ gamma,
                                                     float* y, float eps) {
    __shared__ float part[S / kWarp];
    const size_t row = blockIdx.x;
    const float o = oc[row * S + threadIdx.x];
    float sq = o * o;
    for (int k = kWarp / 2; k > 0; k >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, k);
    if ((threadIdx.x & (kWarp - 1)) == 0) part[threadIdx.x / kWarp] = sq;
    __syncthreads();
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < S / kWarp; ++i) ss += part[i];
    const float zz = z[row * S + threadIdx.x];
    y[row * S + threadIdx.x] = o * rsqrtf(ss / (float) S + eps) * gamma[threadIdx.x] * (1.0f / (1.0f + expf(-zz)));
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
inline size_t al16(size_t x) { return (x + 15) & ~size_t(15); }

void gates(const GdnShape& s, const GdnWeights& w, const float* a, const float* b, float* gate, float* beta, int N, cudaStream_t st) {
    const int total = N * s.hv;
    gates_kernel<<<(total + 127) / 128, 128, 0, st>>>(a, b, w.dt_bias, w.ssm_a, gate, beta, s.hv, total);
}

__global__ void set_keep_kernel(int32_t* keep, int n) { keep[0] = n; }
void set_keep(GdnScratch& sc, int n, cudaStream_t st) { set_keep_kernel<<<1, 1, 0, st>>>(sc.keep, n); }   // no host copy: nothing synchronises the stream

// Device-count linear conv history commit (0-ULP identical to conv_hist_kernel).
__global__ void k_bw_gdn_conv_commit_lin(float* __restrict__ hist, const float* __restrict__ qkv,
                                         int C, const int32_t* __restrict__ n_keep) {
    const int c = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int n = *n_keep;
    if (n <= 0) return;
    float nh[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = n + j;
        nh[j] = (i < 3) ? hist[static_cast<size_t>(c) * 3 + i] : qkv[static_cast<size_t>(i - 3) * C + c];
    }
#pragma unroll
    for (int j = 0; j < 3; ++j) hist[static_cast<size_t>(c) * 3 + j] = nh[j];
}

// Device-count tree conv history commit along d_win_slots[0..*n_keep-1].
__global__ void k_bw_gdn_conv_commit_tree(float* __restrict__ hist, const float* __restrict__ qkv,
                                          int C, const int32_t* __restrict__ d_win_slots,
                                          const int32_t* __restrict__ n_keep) {
    const int c = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int n = *n_keep;
    if (n <= 0) return;
    float nh[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = n + j;
        if (i < 3) {
            nh[j] = hist[static_cast<size_t>(c) * 3 + i];
        } else {
            const int slot = d_win_slots[i - 3];
            nh[j] = qkv[static_cast<size_t>(slot) * C + c];
        }
    }
#pragma unroll
    for (int j = 0; j < 3; ++j) hist[static_cast<size_t>(c) * 3 + j] = nh[j];
}

}  // namespace

bool gdn_bf16_enabled() {
    static const bool sub = halo_q4_env_sub("STRATA_HALO_Q4_GDN_BF16", true);
    return sub && halo_q4_fast();
}

size_t gdn_state_bytes_for(const GdnShape& s, bool bf16) {
    return (size_t) s.hv * s.S * s.S * (bf16 ? sizeof(uint16_t) : sizeof(float));
}
size_t gdn_state_bytes(const GdnShape& s) {
    return (size_t) s.hv * s.S * s.S * sizeof(float);
}
size_t gdn_state_bytes_bf16(const GdnShape& s) {
    return (size_t) s.hv * s.S * s.S * sizeof(uint16_t);
}
size_t gdn_hist_bytes(const GdnShape& s) { return (size_t) s.conv_dim() * (s.conv_k - 1) * sizeof(float); }

namespace {
inline size_t gdn_oc_tp_bytes(const GdnShape& s, int n) {
    // WMMA chunk prep stores T & P (2 * 16 * 16 FP16 = 1 KiB per (chunk, hv)): 2.00 MiB at n=1024, hv=32.
    const size_t nch = (static_cast<size_t>(std::max(1, n)) + 15u) / 16u;
    return al16(nch * static_cast<size_t>(s.hv) * 512u * sizeof(uint16_t));
}
inline size_t gdn_oc_bytes(const GdnShape& s, int max_n) {
    // Pack tp [0..tp_bytes) + y16 [tp_bytes..tp_bytes + max_n * val_dim * 2): 10.00 MiB vs 16.00 MiB at max_n=1024.
    return gdn_oc_tp_bytes(s, max_n) + al16(static_cast<size_t>(max_n) * static_cast<size_t>(s.val_dim()) * sizeof(uint16_t));
}
}  // namespace

size_t gdn_scratch_bytes(const GdnShape& s, int max_n) {
    const size_t stmp = (max_n >= 2 && gdn_bf16_enabled()) ? al16((size_t) s.hv * s.S * s.S * sizeof(float)) : 0;
    return gdn_oc_bytes(s, max_n) + al16((size_t) max_n * s.conv_dim() * 4) + 2 * al16((size_t) max_n * s.hv * 4) + stmp + 16;
}
bool gdn_scratch_assign(const GdnShape& s, int max_n, void* base, GdnScratch& o) {
    if (!base) return false;
    uint8_t* p = (uint8_t*) base;
    o.max_n = max_n;
    // Place o.oc FIRST so y16 output remains at the low end of scratch_union during Step 3 out_proj (disjoint from high-offset dense_ws).
    o.oc = (float*) p;   p += gdn_oc_bytes(s, max_n);
    o.h = (float*) p;    p += al16((size_t) max_n * s.conv_dim() * 4);
    o.gate = (float*) p; p += al16((size_t) max_n * s.hv * 4);
    o.beta = (float*) p; p += al16((size_t) max_n * s.hv * 4);
    if (max_n >= 2 && gdn_bf16_enabled()) {
        o.S_tmp = (float*) p; p += al16((size_t) s.hv * s.S * s.S * sizeof(float));
    } else {
        o.S_tmp = nullptr;
    }
    o.keep = (int32_t*) p;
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
    uint8_t* p = (uint8_t*) base;
    o.qkv  = (float*) p; p += al16(n * s.conv_dim() * 4);
    o.k    = (float*) p; p += al16(n * k_dim * 4);
    o.u    = (float*) p; p += al16(n * v_dim * 4);
    o.gate = (float*) p;
    o.n = 0;
    o.cap = cap;
    return true;
}

void gdn_ssm_a_from_alog(const float* A_log, float* ssm_a, int hv, cudaStream_t st) { ssm_a_kernel<<<(hv + 127) / 128, 128, 0, st>>>(A_log, ssm_a, hv); }

void gdn_state_reset(const GdnShape& s, const GdnState& st, cudaStream_t stream) {
    if (st.S_bf16) cudaMemsetAsync(st.S_bf16, 0, (size_t) s.hv * s.S * s.S * sizeof(uint16_t), stream);
    else if (st.S) cudaMemsetAsync(st.S, 0, (size_t) s.hv * s.S * s.S * sizeof(float), stream);
    cudaMemsetAsync(st.hist, 0, gdn_hist_bytes(s), stream);
}

bool gdn_run_batch(const GdnShape& s, const GdnWeights& w, const GdnState* const* sts, int B, GdnScratch& sc, const float* qkv, const float* z, const float* a,
                   const float* b, float* y, cudaStream_t stream, std::string& err) {
    if (!shape_ok(s, err)) return false;
    if (B < 1 || B > sc.max_n) return fail(err, "gdn_run_batch: B out of range of the scratch");
    const int C = s.conv_dim(), qk_heads = 2 * s.hk;
    const bool bf16 = sts[0]->S_bf16 != nullptr;
    for (int off = 0; off < B; off += halo_gdn::kMaxBatch) {
        const int nb = std::min(halo_gdn::kMaxBatch, B - off);
        halo_gdn::BatchPtrs ptrs{};
        for (int i = 0; i < nb; ++i) {
            const GdnState* st = sts[off + i];
            ptrs.state[i] = bf16 ? static_cast<void*>(st->S_bf16) : static_cast<void*>(st->S);
            ptrs.hist[i] = st->hist;
        }
        const float* qkv_p = qkv + (size_t) off * C;
        const float* z_p = z + (size_t) off * s.val_dim();
        const float* a_p = a + (size_t) off * s.hv;
        const float* b_p = b + (size_t) off * s.hv;
        float* h_p = sc.h + (size_t) off * C;
        float* g_p = sc.gate + (size_t) off * s.hv;
        float* bt_p = sc.beta + (size_t) off * s.hv;
        float* y_p = y + (size_t) off * s.val_dim();
        halo_gdn::k_halo_gdn_gates_conv_batch<<<dim3(static_cast<unsigned>(C / S), static_cast<unsigned>(nb)), S, 0, stream>>>(
            ptrs, qkv_p, w.conv, a_p, b_p, w.dt_bias, w.ssm_a, h_p, g_p, bt_p, C, qk_heads, s.hv, kEps);
        if (bf16) {
            halo_gdn::k_halo_gdn_step_norm_bf16x2<<<dim3(static_cast<unsigned>(s.hv), static_cast<unsigned>(nb)), dim3(S / 2, halo_gdn::kRG), 0, stream>>>(
                ptrs, h_p, g_p, bt_p, z_p, w.norm, kEps, y_p, C, s.hk, s.hv);
        } else {
            halo_gdn::k_halo_gdn_step_norm_batch<false><<<dim3(static_cast<unsigned>(s.hv), static_cast<unsigned>(nb)), dim3(S, halo_gdn::kRG), 0, stream>>>(
                ptrs, h_p, g_p, bt_p, z_p, w.norm, kEps, y_p, C, s.hk, s.hv);
        }
    }
    return launch_ok(err, "gdn_run_batch");
}

bool gdn_run(const GdnShape& s, const GdnWeights& w, const GdnState& st, GdnScratch& sc, const float* qkv, const float* z, const float* a, const float* b,
             int N, float* y, cudaStream_t stream, std::string& err) {
    if (!shape_ok(s, err)) return false;
    if (N < 1 || N > sc.max_n) return fail(err, "gdn_run: N out of range of the scratch");
    if (N == 1 && (st.S_bf16 || halo_q4_on())) {
        const GdnState* stp = &st;
        return gdn_run_batch(s, w, &stp, 1, sc, qkv, z, a, b, y, stream, err);
    }
    const int C = s.conv_dim(), qk_heads = 2 * s.hk;
    if (st.S_bf16 && N < 64) {
        // Direct BF16x2 multi-token advance (zero S_tmp round-trip, bit-identical to N sequential B=1 decodes).
        halo_gdn::k_halo_gdn_verify_gates_conv<<<static_cast<unsigned>(C / S), S, 0, stream>>>(
            st.hist, qkv, w.conv, a, b, w.dt_bias, w.ssm_a, nullptr, sc.h, nullptr, nullptr, sc.gate, sc.beta, N, C, qk_heads, s.hv, kEps);
        conv_hist_kernel<<<(C + 127) / 128, 128, 0, stream>>>(st.hist, qkv, N, C);
        halo_gdn::k_halo_gdn_verify_bf16x2<true><<<static_cast<unsigned>(s.hv), dim3(S / 2, halo_gdn::kRG), 0, stream>>>(
            st.S_bf16, sc.h, sc.gate, sc.beta, z, w.norm, kEps, y, N, C, s.hk, s.hv);
        return launch_ok(err, "gdn_run(bf16_short)");
    }
    float* state_f32 = st.S;
    const size_t n_state = (size_t) s.hv * s.S * s.S;
    if (st.S_bf16) {
        if (!sc.S_tmp) return fail(err, "gdn_run: BF16 state requires S_tmp scratch");
        halo_gdn::k_halo_gdn_bf16_to_f32<<<static_cast<unsigned>((n_state / 4 + 255) / 256), 256, 0, stream>>>(st.S_bf16, sc.S_tmp, n_state);
        state_f32 = sc.S_tmp;
    }
    namespace K = strata::kernels;
    gates(s, w, a, b, sc.gate, sc.beta, N, stream);
    if (N == 1) {   // decode: the fused Flash-Next kernels
        K::fused_gdn_conv_l2(st.hist, qkv, w.conv, sc.h, C, qk_heads, kEps, stream);
        K::fused_gdn_step_norm(state_f32, sc.h, sc.h + (size_t) s.hk * S, sc.h + (size_t) 2 * s.hk * S, sc.gate, sc.beta, z, w.norm, kEps, y, s.hk, s.hv, stream);
        return launch_ok(err, "gdn_run(decode)");
    }
    conv_l2_kernel<<<dim3(N, C / S), S, 0, stream>>>(st.hist, qkv, w.conv, sc.h, C, qk_heads, kEps);
    conv_hist_kernel<<<(C + 127) / 128, 128, 0, stream>>>(st.hist, qkv, N, C);
    if (!launch_ok(err, "gdn_run(conv)")) return false;
    // 64-token chunks via gfx11/gfx12 WMMA chunk scan (q4_gdn_wmma.cu); remainder (or full batch when disabled) via exact window kernels
#if defined(STRATA_USE_HIP)
    static const bool no_chunk = std::getenv("STRATA_Q4_HIP_NO_CHUNK") != nullptr;
#else
    static const bool no_chunk = std::getenv("STRATA_Q4_NO_CHUNK") != nullptr;
#endif
    const int T64 = no_chunk ? 0 : (N / 64) * 64;
    int t_done = 0;
    if (T64 > 0) {
        const bool tc_scan = Q4RuntimeConfig::get().pf_gdn_tc;
        if (tc_scan && gdn_wmma_scan(state_f32, sc.h, sc.gate, sc.beta, z, w.norm, kEps, sc.oc, T64, y, stream)) {
            if (!launch_ok(err, "gdn_run(wmma chunk)")) return false;
            t_done = T64;
        }
    }
    static const bool single_tail = strata::core::q4_arch_flag("STRATA_Q4_M_NORM_FUSE");
    for (int t0 = t_done; t0 < N; t0 += kGdnVerifyMax) {
        const int n = std::min(kGdnVerifyMax, N - t0);
        set_keep(sc, n, stream);
        int gdn_dev = 0;
        const bool fuse_tail = single_tail || ((cudaGetDevice(&gdn_dev) == cudaSuccess) && arch::gdn_fuse_in_on(gdn_dev));
        if (fuse_tail) {
            // Single launch with t_out_begin = 0: computes y for all n tail tokens AND commits st.S in one pass (halves 6 MiB/layer state traffic).
            K::gdn_step_norm_multi(state_f32, sc.h + (size_t) t0 * C, C, sc.gate + (size_t) t0 * s.hv, sc.beta + (size_t) t0 * s.hv, z + (size_t) t0 * s.val_dim(), w.norm,
                                   kEps, y + (size_t) t0 * s.val_dim(), s.hk, s.hv, n, sc.keep, stream, 0);
        } else {
            K::gdn_step_norm_multi(state_f32, sc.h + (size_t) t0 * C, C, sc.gate + (size_t) t0 * s.hv, sc.beta + (size_t) t0 * s.hv, z + (size_t) t0 * s.val_dim(), w.norm,
                                   kEps, y + (size_t) t0 * s.val_dim(), s.hk, s.hv, n, nullptr, stream);       // outputs, state untouched
            K::gdn_step_norm_multi(state_f32, sc.h + (size_t) t0 * C, C, sc.gate + (size_t) t0 * s.hv, sc.beta + (size_t) t0 * s.hv, z + (size_t) t0 * s.val_dim(), w.norm,
                                   kEps, y + (size_t) t0 * s.val_dim(), s.hk, s.hv, n, sc.keep, stream);       // commit: state advances n tokens
        }
    }
    if (st.S_bf16) {
        halo_gdn::k_halo_gdn_f32_to_bf16<<<static_cast<unsigned>((n_state / 4 + 255) / 256), 256, 0, stream>>>(state_f32, st.S_bf16, n_state);
    }
    return launch_ok(err, "gdn_run(tail)");
}

bool gdn_run_prefill_y16(const GdnShape& s, const GdnWeights& w, const GdnState& st, GdnScratch& sc, const float* qkv,
                         const float* z, const float* a, const float* b, int N, const uint16_t*& y16_out,
                         cudaStream_t stream, std::string& err) {
    y16_out = nullptr;
#if defined(STRATA_USE_HIP)
    const bool h16_on = Q4RuntimeConfig::get().halo_gdn_h16;
    const bool tc_scan = Q4RuntimeConfig::get().pf_gdn_tc;
    if (!h16_on || !tc_scan || !halo_q4_fast() || N < 9 || N > sc.max_n) return false;
    if (s.hk != 16 || s.hv != 32 || s.S != 128 || s.conv_k != 4) return false;
    if (!shape_ok(s, err)) return false;
    constexpr int kHK = 16, kHV = 32, kC = 8192;
    const int qk_heads = 2 * kHK;
    gates(s, w, a, b, sc.gate, sc.beta, N, stream);
    _Float16* h16 = reinterpret_cast<_Float16*>(sc.h);
    const dim3 cgrid(static_cast<unsigned>((N + 63) / 64), static_cast<unsigned>(kC / S));
    halo_gdn::k_halo_gdn_conv_l2_h16<<<cgrid, S, 0, stream>>>(st.hist, qkv, w.conv, h16, N, kC, qk_heads, kEps);
    conv_hist_kernel<<<(kC + 127) / 128, 128, 0, stream>>>(st.hist, qkv, N, kC);
    unsigned char* base = reinterpret_cast<unsigned char*>(sc.oc);
    const int64_t nch = (N + halo_gdn::kGwCk - 1) / halo_gdn::kGwCk;
    const size_t tp_bytes = al16(static_cast<size_t>(nch) * static_cast<size_t>(kHV) * (2u * halo_gdn::kGwCk * halo_gdn::kGwCk) * sizeof(_Float16));
    _Float16* tp = reinterpret_cast<_Float16*>(base);
    uint16_t* y16 = reinterpret_cast<uint16_t*>(base + tp_bytes);
    halo_gdn::k_halo_gdn_wmma_prep_h16<kHK, kHV, kC><<<dim3(kHK, static_cast<unsigned>(nch)), 32 * (kHV / kHK), 0, stream>>>(
        h16, sc.gate, sc.beta, tp, N);
    if (st.S_bf16) {
        halo_gdn::k_halo_gdn_wmma_scan_h16<kHK, kHV, kC, true><<<kHV, halo_gdn::kGwNw * 32, 0, stream>>>(
            st.S_bf16, h16, sc.gate, sc.beta, z, w.norm, reinterpret_cast<const unsigned*>(tp), kEps, y16, N, static_cast<int64_t>(kHV * S));
    } else {
        halo_gdn::k_halo_gdn_wmma_scan_h16<kHK, kHV, kC, false><<<kHV, halo_gdn::kGwNw * 32, 0, stream>>>(
            st.S, h16, sc.gate, sc.beta, z, w.norm, reinterpret_cast<const unsigned*>(tp), kEps, y16, N, static_cast<int64_t>(kHV * S));
    }
    if (!launch_ok(err, "gdn_run_prefill_y16")) return false;
    y16_out = y16;
    return true;
#else
    (void) s; (void) w; (void) st; (void) sc; (void) qkv; (void) z; (void) a; (void) b; (void) N; (void) stream; (void) err;
    return false;
#endif
}

bool gdn_verify(const GdnShape& s, const GdnWeights& w, const GdnState& st, GdnScratch& sc, GdnVerifyBuf& vb, const float* qkv, const float* z, const float* a,
                const float* b, int N, float* y, cudaStream_t stream, std::string& err) {
    if (!shape_ok(s, err)) return false;
    if (N < 1 || N > kGdnVerifyMax || N > vb.cap || N > sc.max_n) return fail(err, "gdn_verify: N out of range");
    const int C = s.conv_dim(), qk_heads = 2 * s.hk;
    // Fused gates + vb.qkv copy + sliding-window conv1d + SiLU + L2 -> split (sc.h [q], vb.k [k], vb.u [v], vb.gate, sc.beta).
    halo_gdn::k_halo_gdn_verify_gates_conv<<<static_cast<unsigned>(C / S), S, 0, stream>>>(
        st.hist, qkv, w.conv, a, b, w.dt_bias, w.ssm_a, vb.qkv, sc.h, vb.k, vb.u, vb.gate, sc.beta, N, C, qk_heads, s.hv, kEps);
    if (st.S_bf16) {
        halo_gdn::k_halo_gdn_verify_bf16x2_c64<<<dim3(static_cast<unsigned>(s.hv), 2u), dim3(32, halo_gdn::kRG), 0, stream>>>(
            st.S_bf16, sc.h, vb.k, vb.u, vb.gate, sc.beta, y, N, s.hk, s.hv);
        out_norm_kernel<<<static_cast<unsigned>(N * s.hv), S, 0, stream>>>(y, z, w.norm, y, kEps);
        vb.n = N;
        return launch_ok(err, "gdn_verify(bf16x2_c64)");
    }
    halo_gdn::k_halo_gdn_verify_f32_c128<<<dim3(static_cast<unsigned>(s.hv), 4u), dim3(32, halo_gdn::kRG), 0, stream>>>(
        st.S, sc.h, vb.k, vb.u, vb.gate, sc.beta, y, N, s.hk, s.hv);
    out_norm_kernel<<<static_cast<unsigned>(N * s.hv), S, 0, stream>>>(y, z, w.norm, y, kEps);
    vb.n = N;
    return launch_ok(err, "gdn_verify(f32_c128)");
}

// graph form of the commit: the window size n is a constant of the graph, the accepted count is read from DEVICE memory (0 .. n leaves nothing to do for 0)
bool gdn_commit_dev(const GdnShape& s, const GdnWeights& w, const GdnState& st, GdnScratch& sc, const GdnVerifyBuf& vb, int n, const int32_t* keep_dev, cudaStream_t stream,
                    std::string& err) {
    if (!shape_ok(s, err)) return false;
    if (n < 1 || n > kGdnVerifyMax || n > vb.cap) return fail(err, "gdn_commit_dev: n out of range");
    (void) w;
    (void) sc;
    const int C = s.conv_dim();
    k_bw_gdn_conv_commit_lin<<<(C + 127) / 128, 128, 0, stream>>>(st.hist, vb.qkv, C, keep_dev);
    if (st.S_bf16) {
        halo_gdn::k_halo_gdn_commit_u_bf16x2<false><<<dim3(static_cast<unsigned>(s.hv), 2u), dim3(32, halo_gdn::kRG), 0, stream>>>(
            st.S_bf16, vb.k, vb.u, vb.gate, s.hk, s.hv, nullptr, keep_dev, 0);
        return launch_ok(err, "gdn_commit_dev(u_bf16x2)");
    }
    halo_gdn::k_halo_gdn_commit_u_f32<false><<<dim3(static_cast<unsigned>(s.hv), 4u), dim3(32, halo_gdn::kRG), 0, stream>>>(
        st.S, vb.k, vb.u, vb.gate, s.hk, s.hv, nullptr, keep_dev, 0);
    return launch_ok(err, "gdn_commit_dev(u_f32)");
}

bool gdn_commit(const GdnShape& s, const GdnWeights& w, const GdnState& st, GdnScratch& sc, GdnVerifyBuf& vb, int n_keep, cudaStream_t stream, std::string& err) {
    if (!shape_ok(s, err)) return false;
    if (n_keep < 0 || n_keep > vb.n || n_keep > kGdnVerifyMax) return fail(err, "gdn_commit: n_keep out of range");
    if (n_keep == 0) { vb.n = 0; return true; }
    (void) w;
    (void) sc;
    const int C = s.conv_dim();
    conv_hist_kernel<<<(C + 127) / 128, 128, 0, stream>>>(st.hist, vb.qkv, n_keep, C);
    if (st.S_bf16) {
        halo_gdn::k_halo_gdn_commit_u_bf16x2<false><<<dim3(static_cast<unsigned>(s.hv), 2u), dim3(32, halo_gdn::kRG), 0, stream>>>(
            st.S_bf16, vb.k, vb.u, vb.gate, s.hk, s.hv, nullptr, nullptr, n_keep);
        vb.n = 0;
        return launch_ok(err, "gdn_commit(u_bf16x2)");
    }
    halo_gdn::k_halo_gdn_commit_u_f32<false><<<dim3(static_cast<unsigned>(s.hv), 4u), dim3(32, halo_gdn::kRG), 0, stream>>>(
        st.S, vb.k, vb.u, vb.gate, s.hk, s.hv, nullptr, nullptr, n_keep);
    vb.n = 0;
    return launch_ok(err, "gdn_commit(u_f32)");
}

bool gdn_verify_tree(const GdnShape& s, const GdnWeights& w, const GdnState& st, GdnScratch& sc, GdnVerifyBuf& vb,
                     const float* qkv, const float* z, const float* a, const float* b, int N,
                     const int32_t* d_parent, const int32_t* d_gdn_save, const int32_t* d_gdn_load,
                     float* y, cudaStream_t stream, std::string& err) {
    if (!shape_ok(s, err)) return false;
    if (N < 1 || N > kGdnVerifyMax || N > vb.cap || N > sc.max_n) return fail(err, "gdn_verify_tree: N out of range");
    const int C = s.conv_dim(), qk_heads = 2 * s.hk;
    halo_gdn::k_halo_gdn_verify_gates_conv_tree<<<static_cast<unsigned>(C / S), S, 0, stream>>>(
        st.hist, qkv, w.conv, a, b, w.dt_bias, w.ssm_a, d_parent, vb.qkv, sc.h, vb.k, vb.u, vb.gate, sc.beta, N, C, qk_heads, s.hv, kEps);
    if (st.S_bf16) {
        halo_gdn::k_halo_gdn_verify_tree_bf16x2<<<dim3(static_cast<unsigned>(s.hv), 4u), dim3(16, halo_gdn::kRG), 0, stream>>>(
            st.S_bf16, sc.h, vb.k, vb.u, vb.gate, sc.beta, d_gdn_save, d_gdn_load, y, N, s.hk, s.hv);
    } else {
        halo_gdn::k_halo_gdn_verify_tree_f32<<<dim3(static_cast<unsigned>(s.hv), 8u), dim3(16, halo_gdn::kRG), 0, stream>>>(
            st.S, sc.h, vb.k, vb.u, vb.gate, sc.beta, d_gdn_save, d_gdn_load, y, N, s.hk, s.hv);
    }
    out_norm_kernel<<<static_cast<unsigned>(N * s.hv), S, 0, stream>>>(y, z, w.norm, y, kEps);
    vb.n = N;
    return launch_ok(err, "gdn_verify_tree");
}

bool gdn_commit_tree_dev(const GdnShape& s, const GdnWeights& w, const GdnState& st, GdnScratch& sc, const GdnVerifyBuf& vb,
                         int n, const int32_t* d_win_slots, const int32_t* keep_dev, cudaStream_t stream, std::string& err) {
    if (!shape_ok(s, err)) return false;
    if (n < 1 || n > kGdnVerifyMax || n > vb.cap) return fail(err, "gdn_commit_tree_dev: n out of range");
    (void) w;
    (void) sc;
    const int C = s.conv_dim();
    k_bw_gdn_conv_commit_tree<<<(C + 127) / 128, 128, 0, stream>>>(st.hist, vb.qkv, C, d_win_slots, keep_dev);
    if (st.S_bf16) {
        halo_gdn::k_halo_gdn_commit_u_bf16x2<true><<<dim3(static_cast<unsigned>(s.hv), 2u), dim3(32, halo_gdn::kRG), 0, stream>>>(
            st.S_bf16, vb.k, vb.u, vb.gate, s.hk, s.hv, d_win_slots, keep_dev, 0);
        return launch_ok(err, "gdn_commit_tree_dev(u_bf16x2)");
    }
    halo_gdn::k_halo_gdn_commit_u_f32<true><<<dim3(static_cast<unsigned>(s.hv), 4u), dim3(32, halo_gdn::kRG), 0, stream>>>(
        st.S, vb.k, vb.u, vb.gate, s.hk, s.hv, d_win_slots, keep_dev, 0);
    return launch_ok(err, "gdn_commit_tree_dev(u_f32)");
}

}  // namespace strata::q4lite
