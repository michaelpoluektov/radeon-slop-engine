// src/q4lite/q4_mtp.cu - see q4_mtp.hpp.  The MTP layer on plain fp32 weights (BF16 on file, widened at load), the routed experts through KEXP's kernels (the sidecar's own
// Section 3 / 4, layer_base 0), the attention through q4_attn (own KV cache and indexer state), and the greedy speculative loop.
#include "q4_mtp.hpp"

#include "q4_attn.hpp"
#include "q4_glue.hpp"
#include "q4_moe.hpp"
#include "q4_spec.hpp"
#include "q4_spec_sample_gpu.cuh"
#include "q4_halo.hpp"
#include "q4_adaptive_vocab.hpp"
#include "q4_mtp_q4head.cuh"
#include "q4_mtp_q4math.hpp"
#include "q4/kfd_replay.hpp"
#include "q4/mem_pool.hpp"
#include "q4/runtime_config.hpp"
#include "ling32_kernels.hpp"
#include "strata/core/q4_arch_switch.hpp"
#include "strata/spec/suffix_drafter.hpp"

#include <cuda_fp16.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <random>

namespace strata::q4lite {

namespace L = strata::ling32::gpu;

namespace {

bool cu_ok(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}

bool mtp_gfx11_opt(int device) {
#if defined(STRATA_USE_HIP)
    static const int env = []() {
        const char* e = std::getenv("STRATA_Q4_MTP_GFX11");
        if (e && e[0] == '0') return 0;
        if (e && e[0] == '1') return 1;
        return -1;
    }();
    if (env >= 0) return env != 0;
    cudaDeviceProp dp{};
    if (cudaGetDeviceProperties(&dp, device < 0 ? 0 : device) == cudaSuccess &&
        std::strncmp(dp.gcnArchName, "gfx11", 5) == 0) {
        return true;
    }
#else
    (void) device;
#endif
    return false;
}

int mtp_env_int(const char* name, int def) {
    const char* e = std::getenv(name);
    return (e && e[0]) ? std::atoi(e) : def;
}

bool mtp_env_bool(const char* name, bool def) {
    const char* e = std::getenv(name);
    if (!e || !e[0]) return def;
    return e[0] != '0' && e[0] != 'f' && e[0] != 'F' && e[0] != 'n' && e[0] != 'N';
}

int mtp_prompt_tail_limit() {
    static const int lim = []() {
        const char* e = std::getenv("STRATA_Q4_MTP_PROMPT_TAIL");
        if (e && e[0]) return std::max(0, std::atoi(e));
        return 64;
    }();
    return lim;
}

// ---- small kernels
// out[r][i] = x[r][i] * rsqrt(mean_i x[r][i]^2 + eps) * w[i]   (w = 1 + raw weight; one block per row, any dim)
__global__ void rms_rows_kernel(const float* __restrict__ x, const float* __restrict__ w, int dim, float eps, float* __restrict__ out) {
    __shared__ float sh[32];
    const float* xr = x + static_cast<size_t>(blockIdx.x) * dim;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) acc += xr[i] * xr[i];
    for (int o = 16; o >= 1; o >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, o);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = acc;
    __syncthreads();
    float tot = 0.0f;
    for (int i = 0; i < (blockDim.x >> 5); ++i) tot += sh[i];
    const float inv = rsqrtf(tot / static_cast<float>(dim) + eps);
    float* o = out + static_cast<size_t>(blockIdx.x) * dim;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) o[i] = xr[i] * inv * w[i];
}
// R[t][c][d] = h2[t][c][d] + e2[t][d]      grid (ceil(hc*D/256), n)
__global__ void add_bcast_kernel(const float* __restrict__ h2, const float* __restrict__ e2, int hc, int D, float* __restrict__ R) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (i >= hc * D) return;
    const size_t at = static_cast<size_t>(t) * hc * D + i;
    R[at] = h2[at] + e2[static_cast<size_t>(t) * D + (i % D)];
}
__global__ void map_emb_ids_kernel(const int* __restrict__ ids, const int32_t* __restrict__ lut, int V, int limit, int n, int* __restrict__ out) {
    // Route any OOV token to the dedicated zero-filled sentinel row at index `limit` instead of clamping to slot 0 ("!").
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const int id = ids[i];
        if (lut) {
            const int32_t m = (id >= 0 && id < V) ? lut[id] : -1;
            out[i] = (m >= 0 && m < limit) ? static_cast<int>(m) : limit;
        } else {
            out[i] = (id >= 0 && id < limit) ? id : limit;
        }
    }
}
// Masks dead rejected rows [keep .. n-1] in MTP refresh so their top-k router indices mirror row (keep - 1).
// Combined with grouped_route deduplication (n >= 2), rejected rows load ZERO extra unique MTP experts from DRAM
// while kept rows [0 .. keep-1] remain bit-identical (select_row discards rows >= keep).
__global__ void mask_dead_ridx_kernel(int* __restrict__ ridx, const int* __restrict__ keep_dev, int n, int top_k) {
    const int k_raw = *keep_dev;
    const int k = (k_raw < 1) ? 1 : (k_raw > n ? n : k_raw);
    if (k >= n) return;
    const int src_row = k - 1;
    const int total = (n - k) * top_k;
    for (int idx = threadIdx.x; idx < total; idx += blockDim.x) {
        const int t = k + (idx / top_k);
        const int j = idx % top_k;
        ridx[t * top_k + j] = ridx[src_row * top_k + j];
    }
}
__global__ void gather_token_kernel(const int* __restrict__ ids, const int* __restrict__ idx, int* __restrict__ out) {
    if (threadIdx.x == 0) *out = ids[*idx];
}
__global__ void pack_lin_report_kernel(const int* __restrict__ keep, const int* __restrict__ am, int* __restrict__ out) {
    const int t = threadIdx.x;
    if (t == 0) out[0] = *keep;
    if (t < 16) out[1 + t] = am[t];
}
__global__ void pack_tree_report_kernel(const int* __restrict__ keep, const int* __restrict__ bonus_tok,
                                        const int* __restrict__ win_slots, int* __restrict__ out) {
    const int t = threadIdx.x;
    if (t == 0) out[0] = *keep;
    if (t == 1) out[1] = *bonus_tok;
    if (t < 16) out[2 + t] = win_slots[t];
}
__global__ void swiglu_kernel(const float* __restrict__ g, const float* __restrict__ u, int n, float* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { const float a = g[i]; out[i] = a / (1.0f + expf(-a)) * u[i]; }
}

// ---- STRATA_HALO_Q4 Stage 2+3: 32 MB MALL-resident Q4_G64 / Q8_G64 MTP trunk & draft-head weights + Wave32 WPR=1 Q8_1 v_dot4 GEMV
// Every 2D MTP matrix has K % 256 == 0.  Q4_G64 packs 8 signed 4-bit nibbles (bias +8, values [1..15]) into one uint32_t per lane:
// low nibbles of bytes 0..3 hold q[0..3]+8, high nibbles of bytes 0..3 hold q[4..7]+8 (2-op borrow-free unpack for __dp4a!).
struct MtpMat {
    const float* f32 = nullptr;
    const uint16_t* bf16 = nullptr;
    const uint32_t* q4 = nullptr;
    const int8_t* q8 = nullptr;
    const float* sc = nullptr;
    int rows = 0, cols = 0, bits = 32;
};

inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

// Coalesced BF16 GEMV (K % 256 == 0, 128-bit uint4 = 8 BF16 weights per lane), halving MTP trunk weight VRAM and bandwidth.
template <int WPR>
__global__ void __launch_bounds__(128) k_mtp_gemv_bf16(const uint16_t* __restrict__ W, int rows, int K, const float* __restrict__ x, int N, float* __restrict__ out) {
    constexpr int RPB = 4 / WPR;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row_in_blk = warp / WPR, part = warp % WPR;
    const int row = blockIdx.x * RPB + row_in_blk, tok = blockIdx.y;
    const int n8 = K >> 3;
    float acc = 0.0f;
    if (row < rows) {
        const uint4* wr = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * K);
        const float4* xr = reinterpret_cast<const float4*>(x + static_cast<size_t>(tok) * K);
        for (int i = part * 32 + lane; i < n8; i += WPR * 32) {
            const uint4 w4 = wr[i];
            const float4 x0 = xr[2 * i], x1 = xr[2 * i + 1];
            const uint32_t u[4] = {w4.x, w4.y, w4.z, w4.w};
            const float xs[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc = fmaf(__uint_as_float(u[j] << 16), xs[2 * j], acc);
                acc = fmaf(__uint_as_float(u[j] & 0xFFFF0000u), xs[2 * j + 1], acc);
            }
        }
    }
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, o);
    if (WPR == 1) {
        if (lane == 0 && row < rows) out[static_cast<size_t>(tok) * rows + row] = acc;
    } else {
        __shared__ float ps[4];
        if (lane == 0) ps[warp] = acc;
        __syncthreads();
        if (lane == 0 && part == 0 && row < rows) {
            float s = ps[warp];
#pragma unroll
            for (int p = 1; p < WPR; ++p) s += ps[warp + p];
            out[static_cast<size_t>(tok) * rows + row] = s;
        }
    }
}

__device__ __forceinline__ int mtp_dp4a(int a, int b, int c) {
#if defined(STRATA_USE_HIP) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610)
    return __dp4a(a, b, c);
#else
    int r = c;
    r += static_cast<int>(static_cast<int8_t>(a)) * static_cast<int>(static_cast<int8_t>(b));
    r += static_cast<int>(static_cast<int8_t>(a >> 8)) * static_cast<int>(static_cast<int8_t>(b >> 8));
    r += static_cast<int>(static_cast<int8_t>(a >> 16)) * static_cast<int>(static_cast<int8_t>(b >> 16));
    r += static_cast<int>(static_cast<int8_t>(a >> 24)) * static_cast<int>(static_cast<int8_t>(b >> 24));
    return r;
#endif
}

// In-place GPU update for AdaptiveDraftVocab (0 KFD graph recaptures: fixed d_head_ids & d_emb_lut pointers).
// Two-phase clear-then-set inside one CTA avoids any race when a token moves between slots.
__global__ void __launch_bounds__(256) k_av_update_meta(const SlotUpdate* __restrict__ upd, int n, int V, int active_rows,
                                                        int32_t* __restrict__ d_head_ids, int32_t* __restrict__ d_emb_lut) {
    const int i = threadIdx.x;
    if (i < n) {
        const SlotUpdate u = upd[i];
        if (u.slot >= 0 && u.slot < active_rows) d_head_ids[u.slot] = u.new_tok;
        if (d_emb_lut && u.old_tok >= 0 && u.old_tok < V) d_emb_lut[u.old_tok] = -1;
    }
    __syncthreads();
    if (i < n && d_emb_lut) {
        const SlotUpdate u = upd[i];
        if (u.slot >= 0 && u.slot < active_rows && u.new_tok >= 0 && u.new_tok < V) {
            d_emb_lut[u.new_tok] = u.slot;
        }
    }
}

// Scatters n staged S8_K embedding rows from src_stage[i * row_bytes] into emb_dev[upd[i].slot * row_bytes].
__global__ void __launch_bounds__(256) k_av_scatter_emb_rows(const uint8_t* __restrict__ src_stage, const SlotUpdate* __restrict__ upd,
                                                             int n, int active_rows, size_t row_bytes, uint8_t* __restrict__ emb_dev) {
    const int i = blockIdx.x;
    if (i >= n) return;
    const int slot = upd[i].slot;
    if (slot < 0 || slot >= active_rows) return;
    const uint8_t* src = src_stage + static_cast<size_t>(i) * row_bytes;
    uint8_t* dst = emb_dev + static_cast<size_t>(slot) * row_bytes;
    const size_t n16 = row_bytes >> 4;
    const uint4* s4 = reinterpret_cast<const uint4*>(src);
    uint4* d4 = reinterpret_cast<uint4*>(dst);
    for (size_t k = threadIdx.x; k < n16; k += blockDim.x) d4[k] = s4[k];
    for (size_t b = (n16 << 4) + threadIdx.x; b < row_bytes; b += blockDim.x) dst[b] = src[b];
}

void quantize_mtp_q4_host(const float* src, int rows, int K, uint32_t* q4_out, float* sc_out) {
    const int ngr = K >> 6;
    for (int r = 0; r < rows; ++r) {
        const float* sr = src + static_cast<size_t>(r) * K;
        uint32_t* qr = q4_out + static_cast<size_t>(r) * (K >> 3);
        float* er = sc_out + static_cast<size_t>(r) * ngr;
        for (int g = 0; g < ngr; ++g) {
            const float* xg = sr + g * 64;
            float am = 0.0f;
            for (int i = 0; i < 64; ++i) { const float a = std::fabs(xg[i]); if (a > am) am = a; }
            const float d = am / 7.0f;
            const float inv = am > 0.0f ? 7.0f / am : 0.0f;
            er[g] = d;
            for (int w = 0; w < 8; ++w) {
                uint32_t pack = 0;
                for (int j = 0; j < 4; ++j) {
                    int qa = static_cast<int>(std::nearbyintf(xg[w * 8 + j] * inv));
                    int qb = static_cast<int>(std::nearbyintf(xg[w * 8 + j + 4] * inv));
                    if (qa < -7) qa = -7; else if (qa > 7) qa = 7;
                    if (qb < -7) qb = -7; else if (qb > 7) qb = 7;
                    pack |= (static_cast<uint32_t>(qa + 8) | (static_cast<uint32_t>(qb + 8) << 4)) << (8 * j);
                }
                qr[g * 8 + w] = pack;
            }
        }
    }
}

void quantize_mtp_q8_host(const float* src, int rows, int K, int8_t* q8_out, float* sc_out) {
    const int ngr = K >> 6;
    for (int r = 0; r < rows; ++r) {
        const float* sr = src + static_cast<size_t>(r) * K;
        int8_t* qr = q8_out + static_cast<size_t>(r) * K;
        float* er = sc_out + static_cast<size_t>(r) * ngr;
        for (int g = 0; g < ngr; ++g) {
            const float* xg = sr + g * 64;
            float am = 0.0f;
            for (int i = 0; i < 64; ++i) { const float a = std::fabs(xg[i]); if (a > am) am = a; }
            const float d = am / 127.0f;
            const float inv = am > 0.0f ? 127.0f / am : 0.0f;
            er[g] = d;
            for (int i = 0; i < 64; ++i) {
                int q = static_cast<int>(std::nearbyintf(xg[i] * inv));
                if (q < -127) q = -127;
                if (q > 127) q = 127;
                qr[g * 64 + i] = static_cast<int8_t>(q);
            }
        }
    }
}

template <int WPR, int NT>
__global__ void __launch_bounds__(128) k_mtp_q4_gemv(const uint32_t* __restrict__ q4, const float* __restrict__ sc, int rows, int K, const float* __restrict__ x, int N, float* __restrict__ out) {
    constexpr int RPB = 4 / WPR;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * RPB + (warp / WPR), part = warp % WPR;
    const int t0 = static_cast<int>(blockIdx.y) * NT;
    const int nt = (N - t0) < NT ? (N - t0) : NT;
    const int nsb = K >> 8;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    if (row < rows) {
        const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
        const uint32_t* qr = q4 + static_cast<size_t>(row) * (K >> 3);
        const float* er = sc + static_cast<size_t>(row) * (K >> 6);
        for (int sb = part; sb < nsb; sb += WPR) {
            const uint32_t w = qr[sb * 32 + lane];
            const float eff = er[sb * 4 + g];
            float wv[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                wv[j] = static_cast<float>(static_cast<int>((w >> (8 * j)) & 0xFu) - 8);
                wv[j + 4] = static_cast<float>(static_cast<int>((w >> (8 * j + 4)) & 0xFu) - 8);
            }
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (NT > 1 && t >= nt) break;
                const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(t0 + t) * K + sb * 256 + idx0);
                const float4 xa = xp[0], xb = xp[1];
                const float s = (wv[0] * xa.x + wv[1] * xa.y + wv[2] * xa.z + wv[3] * xa.w) +
                                (wv[4] * xb.x + wv[5] * xb.y + wv[6] * xb.z + wv[7] * xb.w);
                acc[t] += eff * s;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) acc[t] += __shfl_xor_sync(0xFFFFFFFFu, acc[t], off);
    if constexpr (WPR == 1) {
        if (lane == 0 && row < rows)
#pragma unroll
            for (int t = 0; t < NT; ++t) if (NT == 1 || t < nt) out[static_cast<size_t>(t0 + t) * rows + row] = acc[t];
    } else {
        __shared__ float part_sum[4][NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) if (lane == 0) part_sum[warp][t] = acc[t];
        __syncthreads();
        if (lane == 0 && part == 0 && row < rows) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (NT > 1 && t >= nt) break;
                float r = part_sum[warp][t];
#pragma unroll
                for (int p = 1; p < WPR; ++p) r += part_sum[warp + p][t];
                out[static_cast<size_t>(t0 + t) * rows + row] = r;
            }
        }
    }
}

template <int WPR, int NT>
__global__ void __launch_bounds__(128) k_mtp_q4_gemv_q8(const uint32_t* __restrict__ q4, const float* __restrict__ sc, int rows, int K,
                                                        const gpu::Q8Blk* __restrict__ xq, int N, float* __restrict__ out) {
    constexpr int RPB = 4 / WPR;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * RPB + (warp / WPR), part = warp % WPR;
    const int t0 = static_cast<int>(blockIdx.y) * NT;
    const int nt = (N - t0) < NT ? (N - t0) : NT;
    const int nsb = K >> 8, ngr = K >> 6, g = lane >> 3, l8 = (lane & 7) * 8;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    if (row < rows) {
        const uint32_t* qr = q4 + static_cast<size_t>(row) * (K >> 3);
        const float* er = sc + static_cast<size_t>(row) * ngr;
#pragma unroll 4
        for (int sb = part; sb < nsb; sb += WPR) {
            const uint32_t w = qr[sb * 32 + lane];
            const float eff = er[sb * 4 + g];
            const uint32_t u0 = w & 0x0F0F0F0Fu;
            const uint32_t u1 = (w >> 4) & 0x0F0F0F0Fu;
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (NT > 1 && t >= nt) break;
                const gpu::Q8Blk& xb = xq[static_cast<size_t>(t0 + t) * ngr + sb * 4 + g];
                const int x0 = *reinterpret_cast<const int*>(xb.qs + l8);
                const int x1 = *reinterpret_cast<const int*>(xb.qs + l8 + 4);
                int isum = mtp_dp4a(static_cast<int>(u0), x0, 0);
                isum = mtp_dp4a(static_cast<int>(u1), x1, isum);
                acc[t] = fmaf(eff, mtp_q4_lane_dot(xb.d, isum, xb.s), acc[t]);   // q4_mtp_q4math.hpp: 8 lanes x (-s) = the group's -8 * s
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) acc[t] += __shfl_xor_sync(0xFFFFFFFFu, acc[t], off);
    if constexpr (WPR == 1) {
        if (lane == 0 && row < rows)
#pragma unroll
            for (int t = 0; t < NT; ++t) if (NT == 1 || t < nt) out[static_cast<size_t>(t0 + t) * rows + row] = acc[t];
    } else {
        __shared__ float part_sum[4][NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) if (lane == 0) part_sum[warp][t] = acc[t];
        __syncthreads();
        if (lane == 0 && part == 0 && row < rows) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (NT > 1 && t >= nt) break;
                float r = part_sum[warp][t];
#pragma unroll
                for (int p = 1; p < WPR; ++p) r += part_sum[warp + p][t];
                out[static_cast<size_t>(t0 + t) * rows + row] = r;
            }
        }
    }
}

template <int WPR, int NT>
__global__ void __launch_bounds__(128) k_mtp_q8_gemv_q8(const int8_t* __restrict__ q8, const float* __restrict__ sc, int rows, int K,
                                                        const gpu::Q8Blk* __restrict__ xq, int N, float* __restrict__ out) {
    constexpr int RPB = 4 / WPR;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * RPB + (warp / WPR), part = warp % WPR;
    const int t0 = static_cast<int>(blockIdx.y) * NT;
    const int nt = (N - t0) < NT ? (N - t0) : NT;
    const int nsb = K >> 8, ngr = K >> 6, g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8, l8 = (lane & 7) * 8;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    if (row < rows) {
        const int8_t* qr = q8 + static_cast<size_t>(row) * K;
        const float* er = sc + static_cast<size_t>(row) * ngr;
#pragma unroll 4
        for (int sb = part; sb < nsb; sb += WPR) {
            const uint2 w = *reinterpret_cast<const uint2*>(qr + sb * 256 + idx0);
            const float eff = er[sb * 4 + g];
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (NT > 1 && t >= nt) break;
                const gpu::Q8Blk& xb = xq[static_cast<size_t>(t0 + t) * ngr + sb * 4 + g];
                const int x0 = *reinterpret_cast<const int*>(xb.qs + l8);
                const int x1 = *reinterpret_cast<const int*>(xb.qs + l8 + 4);
                int isum = mtp_dp4a(static_cast<int>(w.x), x0, 0);
                isum = mtp_dp4a(static_cast<int>(w.y), x1, isum);
                acc[t] = fmaf(eff * xb.d, static_cast<float>(isum), acc[t]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) acc[t] += __shfl_xor_sync(0xFFFFFFFFu, acc[t], off);
    if constexpr (WPR == 1) {
        if (lane == 0 && row < rows)
#pragma unroll
            for (int t = 0; t < NT; ++t) if (NT == 1 || t < nt) out[static_cast<size_t>(t0 + t) * rows + row] = acc[t];
    } else {
        __shared__ float part_sum[4][NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) if (lane == 0) part_sum[warp][t] = acc[t];
        __syncthreads();
        if (lane == 0 && part == 0 && row < rows) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (NT > 1 && t >= nt) break;
                float r = part_sum[warp][t];
#pragma unroll
                for (int p = 1; p < WPR; ++p) r += part_sum[warp + p][t];
                out[static_cast<size_t>(t0 + t) * rows + row] = r;
            }
        }
    }
}

template <int WPR, int NT>
__global__ void __launch_bounds__(128) k_mtp_q8_gemv(const int8_t* __restrict__ q8, const float* __restrict__ sc, int rows, int K, const float* __restrict__ x, int N, float* __restrict__ out) {
    constexpr int RPB = 4 / WPR;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * RPB + (warp / WPR), part = warp % WPR;
    const int t0 = static_cast<int>(blockIdx.y) * NT;
    const int nt = (N - t0) < NT ? (N - t0) : NT;
    const int nsb = K >> 8;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    if (row < rows) {
        const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
        const int8_t* qr = q8 + static_cast<size_t>(row) * K;
        const float* er = sc + static_cast<size_t>(row) * (K >> 6);
        for (int sb = part; sb < nsb; sb += WPR) {
            const uint2 w = *reinterpret_cast<const uint2*>(qr + sb * 256 + idx0);
            const uint32_t ww[2] = {w.x, w.y};
            const float eff = er[sb * 4 + g];
            float wv[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) wv[j] = static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu));
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (NT > 1 && t >= nt) break;
                const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(t0 + t) * K + sb * 256 + idx0);
                const float4 xa = xp[0], xb = xp[1];
                const float s = (wv[0] * xa.x + wv[1] * xa.y + wv[2] * xa.z + wv[3] * xa.w) +
                                (wv[4] * xb.x + wv[5] * xb.y + wv[6] * xb.z + wv[7] * xb.w);
                acc[t] += eff * s;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) acc[t] += __shfl_xor_sync(0xFFFFFFFFu, acc[t], off);
    if constexpr (WPR == 1) {
        if (lane == 0 && row < rows)
#pragma unroll
            for (int t = 0; t < NT; ++t) if (NT == 1 || t < nt) out[static_cast<size_t>(t0 + t) * rows + row] = acc[t];
    } else {
        __shared__ float part_sum[4][NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) if (lane == 0) part_sum[warp][t] = acc[t];
        __syncthreads();
        if (lane == 0 && part == 0 && row < rows) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (NT > 1 && t >= nt) break;
                float r = part_sum[warp][t];
#pragma unroll
                for (int p = 1; p < WPR; ++p) r += part_sum[warp + p][t];
                out[static_cast<size_t>(t0 + t) * rows + row] = r;
            }
        }
    }
}

template <int NT>
void launch_mtp_q4(const uint32_t* q4, const float* sc, int rows, int K, const float* x, int N, float* out, cudaStream_t s) {
    const int nsb = K >> 8;
    const int gy = (N + NT - 1) / NT;
    if (nsb >= 16) k_mtp_q4_gemv<4, NT><<<dim3(rows, gy), 128, 0, s>>>(q4, sc, rows, K, x, N, out);
    else if (nsb > 8) k_mtp_q4_gemv<2, NT><<<dim3((rows + 1) / 2, gy), 128, 0, s>>>(q4, sc, rows, K, x, N, out);
    else k_mtp_q4_gemv<1, NT><<<dim3((rows + 3) / 4, gy), 128, 0, s>>>(q4, sc, rows, K, x, N, out);
}

template <int NT>
void launch_mtp_q8(const int8_t* q8, const float* sc, int rows, int K, const float* x, int N, float* out, cudaStream_t s) {
    const int nsb = K >> 8;
    const int gy = (N + NT - 1) / NT;
    if (nsb >= 16) k_mtp_q8_gemv<4, NT><<<dim3(rows, gy), 128, 0, s>>>(q8, sc, rows, K, x, N, out);
    else if (nsb > 8) k_mtp_q8_gemv<2, NT><<<dim3((rows + 1) / 2, gy), 128, 0, s>>>(q8, sc, rows, K, x, N, out);
    else k_mtp_q8_gemv<1, NT><<<dim3((rows + 3) / 4, gy), 128, 0, s>>>(q8, sc, rows, K, x, N, out);
}

template <int NT>
void launch_mtp_q4_q8(const uint32_t* q4, const float* sc, int rows, int K, const gpu::Q8Blk* xq, int N, float* out, cudaStream_t s) {
    const int nsb = K >> 8;
    const int gy = (N + NT - 1) / NT;
    if (nsb >= 16) k_mtp_q4_gemv_q8<4, NT><<<dim3(rows, gy), 128, 0, s>>>(q4, sc, rows, K, xq, N, out);
    else if (nsb > 8) k_mtp_q4_gemv_q8<2, NT><<<dim3((rows + 1) / 2, gy), 128, 0, s>>>(q4, sc, rows, K, xq, N, out);
    else k_mtp_q4_gemv_q8<1, NT><<<dim3((rows + 3) / 4, gy), 128, 0, s>>>(q4, sc, rows, K, xq, N, out);
}

template <int NT>
void launch_mtp_q8_q8(const int8_t* q8, const float* sc, int rows, int K, const gpu::Q8Blk* xq, int N, float* out, cudaStream_t s) {
    const int nsb = K >> 8;
    const int gy = (N + NT - 1) / NT;
    if (nsb >= 16) k_mtp_q8_gemv_q8<4, NT><<<dim3(rows, gy), 128, 0, s>>>(q8, sc, rows, K, xq, N, out);
    else if (nsb > 8) k_mtp_q8_gemv_q8<2, NT><<<dim3((rows + 1) / 2, gy), 128, 0, s>>>(q8, sc, rows, K, xq, N, out);
    else k_mtp_q8_gemv_q8<1, NT><<<dim3((rows + 3) / 4, gy), 128, 0, s>>>(q8, sc, rows, K, xq, N, out);
}

void gemv_mtp(const MtpMat& m, int rows, int K, const float* x, int N, float* out, cudaStream_t s, gpu::Q8Blk* q8tmp = nullptr, bool reuse_q8 = false) {
    if (q8tmp && N >= 1 && N <= 16 && (K & 255) == 0 && (m.bits == 4 || m.bits == 8)) {
        if (!reuse_q8) gpu::quant_q8(x, q8tmp, N, K, false, s);
        if (m.bits == 4 && m.q4 && m.sc) {
            if (N == 1) launch_mtp_q4_q8<1>(m.q4, m.sc, rows, K, q8tmp, N, out, s);
            else if (N <= 4) launch_mtp_q4_q8<4>(m.q4, m.sc, rows, K, q8tmp, N, out, s);
            else if (N <= 8) launch_mtp_q4_q8<8>(m.q4, m.sc, rows, K, q8tmp, N, out, s);
            else launch_mtp_q4_q8<16>(m.q4, m.sc, rows, K, q8tmp, N, out, s);
            return;
        }
        if (m.bits == 8 && m.q8 && m.sc) {
            if (N == 1) launch_mtp_q8_q8<1>(m.q8, m.sc, rows, K, q8tmp, N, out, s);
            else if (N <= 4) launch_mtp_q8_q8<4>(m.q8, m.sc, rows, K, q8tmp, N, out, s);
            else if (N <= 8) launch_mtp_q8_q8<8>(m.q8, m.sc, rows, K, q8tmp, N, out, s);
            else launch_mtp_q8_q8<16>(m.q8, m.sc, rows, K, q8tmp, N, out, s);
            return;
        }
    }
    if (m.bits == 4 && m.q4 && m.sc) {
        if (N == 1) launch_mtp_q4<1>(m.q4, m.sc, rows, K, x, N, out, s);
        else if (N <= 4) launch_mtp_q4<4>(m.q4, m.sc, rows, K, x, N, out, s);
        else if (N <= 8) launch_mtp_q4<8>(m.q4, m.sc, rows, K, x, N, out, s);
        else launch_mtp_q4<16>(m.q4, m.sc, rows, K, x, N, out, s);
        return;
    }
    if (m.bits == 8 && m.q8 && m.sc) {
        if (N == 1) launch_mtp_q8<1>(m.q8, m.sc, rows, K, x, N, out, s);
        else if (N <= 4) launch_mtp_q8<4>(m.q8, m.sc, rows, K, x, N, out, s);
        else if (N <= 8) launch_mtp_q8<8>(m.q8, m.sc, rows, K, x, N, out, s);
        else launch_mtp_q8<16>(m.q8, m.sc, rows, K, x, N, out, s);
        return;
    }
    if (m.bits == 16 && m.bf16 && (K & 255) == 0) {
        if (K >= 4096) k_mtp_gemv_bf16<4><<<dim3(rows, N), 128, 0, s>>>(m.bf16, rows, K, x, N, out);
        else if (rows >= 256) k_mtp_gemv_bf16<1><<<dim3((rows + 3) / 4, N), 128, 0, s>>>(m.bf16, rows, K, x, N, out);
        else k_mtp_gemv_bf16<4><<<dim3(rows, N), 128, 0, s>>>(m.bf16, rows, K, x, N, out);
        return;
    }
    L::gemv_f32(m.f32, rows, K, x, N, out, s);
}

}  // namespace

// --mtp-q4-selftest (REVIEW-STRIX M1): the Q4_G64 GEMV with Q8_1 activations (launch_mtp_q4_q8, the draft head's kernel) against the float-activation kernel (launch_mtp_q4) and a host reference over the
// dequantized weights.  The Q8_1 activations are ~0.4 % off in the last place of the int8 grid, so the comparison is relative to the norm of the output row set; a wrong bias term (7 * eff * s per group) is
// several 100 % off.  No weights file: random weights and activations, N = 1, 3, 8, 16, rows 192, K = 512 and 2048 (nsb 2 and 8: WPR 1), 3072 (WPR 2) and 4096 (WPR 4).
bool mtp_q4_selftest(int device, std::string& report) {
    if (cudaSetDevice(device) != cudaSuccess) { report = "cudaSetDevice failed"; return false; }
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    bool all_ok = true;
    char buf[256];
    const int Ks[] = {512, 2048, 3072, 4096}, Ns[] = {1, 3, 8, 16};
    const int rows = 192;
    for (int K : Ks)
        for (int N : Ns) {
            std::vector<float> w(static_cast<size_t>(rows) * K), x(static_cast<size_t>(N) * K);
            for (float& v : w) v = nd(rng) * 0.05f;
            for (float& v : x) v = nd(rng);
            std::vector<uint32_t> q4(static_cast<size_t>(rows) * (K >> 3));
            std::vector<float> sc(static_cast<size_t>(rows) * (K >> 6));
            quantize_mtp_q4_host(w.data(), rows, K, q4.data(), sc.data());
            std::vector<double> ref(static_cast<size_t>(N) * rows, 0.0);   // dot over the dequantized weights
            for (int n = 0; n < N; ++n)
                for (int r = 0; r < rows; ++r) {
                    double a = 0;
                    for (int g = 0; g < (K >> 6); ++g) {
                        double gs = 0;
                        for (int i = 0; i < 64; ++i) {
                            const int widx = g * 64 + i, wd = widx / 8, wj = widx % 8;
                            const uint32_t wv = q4[static_cast<size_t>(r) * (K >> 3) + (widx >> 3)];
                            const int nib = static_cast<int>((wj < 4 ? (wv >> (8 * wj)) : (wv >> (8 * (wj - 4) + 4))) & 0xFu) - 8;
                            (void) wd;
                            gs += static_cast<double>(nib) * x[static_cast<size_t>(n) * K + widx];
                        }
                        a += gs * sc[static_cast<size_t>(r) * (K >> 6) + g];
                    }
                    ref[static_cast<size_t>(n) * rows + r] = a;
                }
            uint32_t* dq4 = nullptr; float *dsc = nullptr, *dx = nullptr, *do_f = nullptr, *do_q = nullptr; gpu::Q8Blk* dq8 = nullptr;
            const bool alloc = cudaMalloc(&dq4, q4.size() * 4) == cudaSuccess && cudaMalloc(&dsc, sc.size() * 4) == cudaSuccess && cudaMalloc(&dx, x.size() * 4) == cudaSuccess &&
                               cudaMalloc(&do_f, ref.size() * 4) == cudaSuccess && cudaMalloc(&do_q, ref.size() * 4) == cudaSuccess &&
                               cudaMalloc(&dq8, static_cast<size_t>(N) * (K >> 6) * sizeof(gpu::Q8Blk)) == cudaSuccess;
            if (!alloc) { report = "cudaMalloc failed"; return false; }
            cudaMemcpy(dq4, q4.data(), q4.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(dsc, sc.data(), sc.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
            gpu::quant_q8(dx, dq8, N, K, false, nullptr);
            if (N == 1) { launch_mtp_q4<1>(dq4, dsc, rows, K, dx, N, do_f, nullptr); launch_mtp_q4_q8<1>(dq4, dsc, rows, K, dq8, N, do_q, nullptr); }
            else if (N <= 4) { launch_mtp_q4<4>(dq4, dsc, rows, K, dx, N, do_f, nullptr); launch_mtp_q4_q8<4>(dq4, dsc, rows, K, dq8, N, do_q, nullptr); }
            else if (N <= 8) { launch_mtp_q4<8>(dq4, dsc, rows, K, dx, N, do_f, nullptr); launch_mtp_q4_q8<8>(dq4, dsc, rows, K, dq8, N, do_q, nullptr); }
            else { launch_mtp_q4<16>(dq4, dsc, rows, K, dx, N, do_f, nullptr); launch_mtp_q4_q8<16>(dq4, dsc, rows, K, dq8, N, do_q, nullptr); }
            std::vector<float> of(ref.size()), oq(ref.size());
            const bool ran = cudaDeviceSynchronize() == cudaSuccess;
            cudaMemcpy(of.data(), do_f, of.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(oq.data(), do_q, oq.size() * 4, cudaMemcpyDeviceToHost);
            cudaFree(dq4); cudaFree(dsc); cudaFree(dx); cudaFree(do_f); cudaFree(do_q); cudaFree(dq8);
            double nrm = 0, ef = 0, eq = 0;
            for (size_t i = 0; i < ref.size(); ++i) { nrm += ref[i] * ref[i]; ef += (of[i] - ref[i]) * (of[i] - ref[i]); eq += (oq[i] - ref[i]) * (oq[i] - ref[i]); }
            nrm = std::sqrt(nrm / ref.size()) + 1e-12;
            const double rf = std::sqrt(ef / ref.size()) / nrm, rq = std::sqrt(eq / ref.size()) / nrm;
            const bool ok = ran && rf < 1e-4 && rq < 0.02;
            all_ok = all_ok && ok;
            std::snprintf(buf, sizeof buf, "K=%d N=%d float-act rms rel err %.3g, Q8_1-act %.3g -> %s\n", K, N, rf, rq, ok ? "ok" : "FAIL");
            report += buf;
        }
    return all_ok;
}

struct Q4Mtp::Impl {
    struct Hc { const float* norm = nullptr; MtpMat down, up, inject; };
    Q4Cfg c;
    int device = 0;
    int halo = 0;
    bool fast_mtp = false;      // Strix Halo or gfx11 quantized MTP trunk + Q4 draft head + 1-graph round
    int mtp_bits = 32;          // 32 = stock fp32, 4 = Q4_G64 (~28.5 MiB MALL), 8 = Q8_G64 (~54 MiB)
    // weights (fp32 + optional STRATA_HALO_Q4 quantized MALL arena)
    float* warena = nullptr;
    size_t warena_bytes = 0;
    uint8_t* qarena = nullptr;
    size_t qarena_bytes = 0;
    const float *emb_n1 = nullptr, *hid_n1 = nullptr;
    MtpMat fc_emb, fc_hid;
    Hc ahc, mhc, fhc;
    MtpMat wq, wk, wv, wo, w_ix;
    MtpMat router, sh_g, sh_u, sh_d;
    const float* sh_gate = nullptr;
    float* gamma = nullptr;     // q_g | k_g | ixq_g | ixk_g (1 + w)
    AttnWeights aw;
    // experts
    uint8_t* sec4 = nullptr;
    ExpertDesc* d_experts = nullptr;
    const uint8_t** slab_tab = nullptr;
    uint64_t expert_bytes = 0;
    // runtime
    const GpuModel* tgt = nullptr;
    cudaStream_t s = nullptr;
    int M = 0, max_ctx = 0;
    int last_n = 0;
    AttnShape as;
    AttnState ast;
    AttnScratch asc;
    AttnOptions aopt;
    void* arena = nullptr;      // scratch + KV
    size_t arena_bytes = 0;
    int* d_ids = nullptr;
    int* d_arg = nullptr;
    float *E = nullptr, *Ex = nullptr, *en = nullptr, *e2 = nullptr, *HN = nullptr, *H2 = nullptr, *Rm = nullptr, *hn = nullptr, *u = nullptr, *t = nullptr, *raw = nullptr, *x = nullptr,
          *y = nullptr, *xr = nullptr, *pq = nullptr, *pk = nullptr, *pv = nullptr, *pix = nullptr, *po = nullptr, *rlog = nullptr, *rw = nullptr, *shg = nullptr, *shu = nullptr,
          *sha = nullptr, *shy = nullptr, *sg = nullptr, *gu = nullptr, *act = nullptr, *ye = nullptr, *lg = nullptr, *xlast = nullptr;
    int* ridx = nullptr;
    gpu::GroupWork gw;
    bool have_gw = false;
    double load_seconds = 0;
    std::map<std::string, double> prof;
    long prof_calls = 0;
    // graph-based speculative cycle
    AttnWinDev win;
    AttnVerifyBuf vb;
    bool use_graphs = true;
    bool from_pool = false;
    bool h_report_from_pool = false;
    bool screen_from_pool = false;
    int head_rows = 0;              // 0: the full vocabulary
    // embed_tokens on the host or disk: the drafter keeps its own device copy of emb_rows S8_K rows; when d_emb_lut != nullptr
    // the rows are frequency-sorted matching screen_ids[0..emb_rows-1] and d_emb_lut[tok] maps full-vocab token IDs (incl. >= 32768) -> row index.
    uint8_t* emb_dev = nullptr;
    int emb_rows = 0;
    int* d_embids = nullptr;
    int32_t* d_emb_lut = nullptr;
    bool emb_lut_from_pool = false;
    gpu::SpecGpuSamplerWs spec_gpu_ws;
    void* h_spec_stage = nullptr;
    bool h_spec_stage_from_pool = false;
    DevMat screen;                  // the owner's 64K screen head (S4_K [65536, 2048], Section 2 of the target file) + its token ids
    int* d_screen_ids = nullptr;
    void* screen_buf = nullptr;
    int* d_screen_idx = nullptr;
    int screen_rows = 0;
    bool use_screen = false;
    float* Rsel = nullptr;          // [hc*D] the drafter's residual streams of the selected row (input of the next draft step)
    int *d_pn = nullptr, *d_report = nullptr;
    int pos_off = 0;                // logical -> MTP KV offset for bounded prompt-tail catch-up
    int *d_pos_off = nullptr, *d_mtp_p0 = nullptr;   // device scalars in arena ip (graph-safe across prompts)
    int* h_report = nullptr;        // pinned
    gpu::Q8Blk *q8x = nullptr, *q8a = nullptr, *q8tmp = nullptr;   // STRATA_HALO_Q4: Q8_1 routed-expert & trunk/head activations (1..16 rows)
    bool q8_shared = false;
    int q8_max = 0;
    // Adaptive 16K sparse-indexed S8_K draft vocab (reads tgt->head directly via fixed d_head_ids[M]; 0 weight copy, 0 graph recaptures)
    static constexpr int kAvMaxPlan = 512;
    static constexpr int kAvMaxBatch = 256;
    AdaptiveDraftVocab av;
    void* av_slab = nullptr;
    bool av_slab_from_pool = false;
    int32_t* d_head_ids = nullptr;
    bool d_head_ids_from_pool = false;
    int* d_head_idx = nullptr;      // single int in arena (ip + 80) for body() argmax gather
    int* d_n1_keep = nullptr;       // single int in arena (ip + 84) holding constant 1 for graphed N=1 step
    SlotUpdate* h_av_plan = nullptr;
    SlotUpdate* d_av_upd = nullptr;
    uint8_t* h_av_emb_stage = nullptr;
    bool av_stage_from_pool = false;
    int adaptive_rows = 0;
    bool use_adaptive = false;
    mutable uint32_t av_save_ticks = 0;
    // In-place GPU-maintained Q4_G64 adaptive draft head shadow in StaticPool::WeightsNonCoherent (1,088 B/row: -48% draft BW)
    void* av_q4_slab = nullptr;
    uint32_t* av_head_q4 = nullptr;
    uint16_t* av_head_sc = nullptr;
    size_t av_q4_bytes = 0;
    bool av_q4_from_pool = false;
    bool use_adaptive_q4 = false;
    // Dedicated KFD hardware AQL queue + events for Top Win #3 (spec_commit_dev || refresh_and_sync_linear overlap)
    cudaStream_t s_ovl = nullptr;
    cudaEvent_t ev_ovl_fork = nullptr;
    cudaEvent_t ev_ovl_join = nullptr;
    bool overlap_commit_mtp = false;

    // Dynamic batched tree drafting (b = 1..4) + winning-path refresh
    struct MtpBatchMetaPod {
        int32_t ids[4];
        int32_t parent_slots[4];
        int32_t dst_slots[4];
        int32_t depth[4];
        int32_t kv_slot[4];
        int32_t anc[64];
    };
    int lg_cap = 0;                 // max(c.V, 4 * 65536) floats for batched draft head
    float* d_Rtree = nullptr;       // [16][hc*D] residual stream pool for tree frontier drafting (512 KiB)
    float* d_Rbatch = nullptr;      // [4][hc*D]  gathered frontier batch residuals (128 KiB)
    MtpBatchMetaPod* d_batch_meta = nullptr;
    gpu::MtpDraftTop4Dev* d_top4 = nullptr;   // [4]
    gpu::MtpDraftTop4Dev* h_top4 = nullptr;   // [4] pinned HostControl
    bool h_top4_from_pool = false;
    cudaGraphExec_t g_mtp_batch[5] = {nullptr};
    int gstate_mtp_batch[5] = {0};
    cudaGraphExec_t g_dyn_ref_lin[17] = {nullptr};
    int gstate_dyn_ref_lin[17] = {0};
    cudaGraphExec_t g_dyn_ref_tree[17] = {nullptr};
    int gstate_dyn_ref_tree[17] = {0};
    cudaGraphExec_t g_mtp_n1 = nullptr;
    int gstate_mtp_n1 = 0;
    const float* g_n1_R = nullptr;
    const int* g_n1_tok = nullptr;
    bool last_graph_was_cold = false;
    void destroy_graphs() {
        for (cudaGraphExec_t& g : g_mtp_batch) if (g) { cudaGraphExecDestroy(g); g = nullptr; }
        for (cudaGraphExec_t& g : g_dyn_ref_lin) if (g) { cudaGraphExecDestroy(g); g = nullptr; }
        for (cudaGraphExec_t& g : g_dyn_ref_tree) if (g) { cudaGraphExecDestroy(g); g = nullptr; }
        if (g_mtp_n1) { cudaGraphExecDestroy(g_mtp_n1); g_mtp_n1 = nullptr; }
        for (int& v : gstate_mtp_batch) v = 0;
        for (int& v : gstate_dyn_ref_lin) v = 0;
        for (int& v : gstate_dyn_ref_tree) v = 0;
        gstate_mtp_n1 = 0;
        g_n1_R = nullptr;
        g_n1_tok = nullptr;
    }
    // ExpertCostModel (owned here so its slab lives in StaticPool::HostControl before global_pool().seal())
    ExpertCostModel expert_model;
    void* em_slab = nullptr;
    bool em_slab_from_pool = false;
    std::string em_mode = "auto";
    bool em_want_ridx = false;
    bool em_uniform = false;

    template <class SecFn>
    bool body(int n, const float* d_R, const int* ids_dev, int mode, int pos0, const int* keep_dev, int* d_tok_out,
              SecFn&& sec, std::string& err,
              const int32_t* d_anc_in = nullptr, const int32_t* d_kv_slot_in = nullptr);
    void head_top4(int b, const float* R_rows, gpu::MtpDraftTop4Dev* out_top4, cudaStream_t st);
    template <class BodyFn>
    bool run_graph(cudaGraphExec_t& ge, int& state, BodyFn&& body_fn, std::string& err, bool capture_only = false);
    bool run_refresh_linear_graph(const Q4Engine::SpecDev& sd, int N, cudaStream_t run_s, std::string& err);
    bool apply_vocab_updates_gpu(const SlotUpdate* upd, int n, std::string& err);

    void hc_read(const Hc& w, const float* R, int n, bool inject, float* xout) {
        gpu::hc_norm(R, w.norm, n, c.hc, c.D, c.eps, hn, s);
        if (inject) {
            const bool pre_q8 = q8tmp && n >= 1 && n <= 16 && (c.hcD() & 255) == 0 &&
                                (w.down.bits == 4 || w.down.bits == 8) && (w.inject.bits == 4 || w.inject.bits == 8);
            if (pre_q8) gpu::quant_q8(hn, q8tmp, n, c.hcD(), false, s);
            const bool conc_ok = pre_q8 || ((w.down.bits != 4 && w.down.bits != 8) && (w.inject.bits != 4 && w.inject.bits != 8));
            {
                q4kfd::ConcurrentScope conc(s, conc_ok);
                gemv_mtp(w.down, c.hc_rank, c.hcD(), hn, n, t, s, pre_q8 ? q8tmp : (conc_ok ? nullptr : q8tmp), pre_q8);
                gemv_mtp(w.inject, c.hc, c.hcD(), hn, n, raw, s, pre_q8 ? q8tmp : (conc_ok ? nullptr : q8tmp), pre_q8);
            }
        } else {
            gemv_mtp(w.down, c.hc_rank, c.hcD(), hn, n, t, s, q8tmp, false);
        }
        gpu::hc_down_act(t, n, c.hc_rank, c.hc, s);
        gemv_mtp(w.up, c.hcD(), c.hc_rank, t, n, u, s, q8tmp, false);
        gpu::hc_mix(u, hn, n, c.hc, c.D, xout, s);
    }
    void moe_routed(int n, bool xr_q8_ready = false) {
        const int P = n * c.top_k;
        // Enable grouped MoE expert deduplication for n >= 2 (covers linear refresh N=2..15 & tree frontier b=2..4; zero extra pool bytes).
        if (n >= 2 && have_gw) {
            gpu::grouped_route(gw, ridx, P, s);
            if (q8_max > 0 && n <= q8_max) {
                if (!xr_q8_ready) gpu::quant_q8(xr, q8x, n, c.D, false, s);
                gpu::grouped_gu_q8(gw, sec4, d_experts, 0, slab_tab, P, c.top_k, c.D, c.I_moe, q8x, gu, s);
                gpu::moe_act(sec4, d_experts, 0, ridx, gu, n, c.top_k, c.I_moe, 0.0f, false, q8a, true, s, slab_tab);
                gpu::grouped_dn_q8(gw, sec4, d_experts, 0, slab_tab, P, c.top_k, c.D, c.I_moe, q8a, ye, s);
            } else {
                gpu::grouped_gu(gw, sec4, d_experts, 0, slab_tab, P, c.top_k, c.D, c.I_moe, xr, gu, s);
                gpu::moe_act(sec4, d_experts, 0, ridx, gu, n, c.top_k, c.I_moe, 0.0f, false, act, false, s, slab_tab);
                gpu::grouped_dn(gw, sec4, d_experts, 0, slab_tab, P, c.top_k, c.D, c.I_moe, act, ye, s);
            }
        } else if (q8_max > 0 && n <= q8_max) {
            if (!xr_q8_ready) gpu::quant_q8(xr, q8x, n, c.D, false, s);
            gpu::moe_gu(sec4, d_experts, 0, ridx, n, c.top_k, c.n_exp, c.D, c.I_moe, q8x, true, gu, s, slab_tab);
            gpu::moe_act(sec4, d_experts, 0, ridx, gu, n, c.top_k, c.I_moe, 0.0f, false, q8a, true, s, slab_tab);
            gpu::moe_dn(sec4, d_experts, 0, ridx, n, c.top_k, c.n_exp, c.D, c.I_moe, q8a, true, ye, s, slab_tab);
        } else {
            gpu::moe_gu(sec4, d_experts, 0, ridx, n, c.top_k, c.n_exp, c.D, c.I_moe, xr, false, gu, s, slab_tab);
            gpu::moe_act(sec4, d_experts, 0, ridx, gu, n, c.top_k, c.I_moe, 0.0f, false, act, false, s, slab_tab);
            gpu::moe_dn(sec4, d_experts, 0, ridx, n, c.top_k, c.n_exp, c.D, c.I_moe, act, false, ye, s, slab_tab);
        }
    }
};

Q4Mtp::Q4Mtp() : p_(new Impl) {}
Q4Mtp::~Q4Mtp() { destroy(); }

namespace {
// reads a Section 1 tensor as fp32 (BF16 / F32), optionally + 1 (norm weights stored raw)
bool read_vec(const Q4File& f, const std::string& name, int64_t numel, float add, std::vector<float>& v, std::string& err) {
    const TensorInfo* t = f.man().find(name);
    if (!t) { err = "the MTP file has no tensor " + name; return false; }
    if (t->numel() != numel) { err = "tensor " + name + " has " + std::to_string(t->numel()) + " elements, expected " + std::to_string(numel); return false; }
    if (!f.read_float(*t, 1, v, err)) return false;
    if (add != 0.0f) for (float& x : v) x += add;
    return true;
}
}  // namespace

bool Q4Mtp::load(const Q4File& f, int device, std::string& err) {
    destroy();
    Impl& I = *p_;
    const auto t0 = std::chrono::steady_clock::now();
    I.c = f.cfg();
    I.device = device;
    I.halo = halo_q4_mode(device);
    I.fast_mtp = (I.halo != 0) || mtp_gfx11_opt(device);
    I.mtp_bits = 32;
    if (I.halo) {
        const int req = halo_q4_env_sub_int("STRATA_HALO_Q4_MTP_BITS", 4);
        I.mtp_bits = (req == 8) ? 8 : (req == 32 ? 32 : 4);
    } else if (I.fast_mtp) {
        const int req = mtp_env_int("STRATA_Q4_MTP_BITS", 8);
        I.mtp_bits = (req == 4) ? 4 : (req == 16 ? 16 : (req == 32 ? 32 : 8));
    } else {
        const bool force_f32 = strata::core::q4_arch_env_on("STRATA_Q4_MTP_F32");
        if (!force_f32 && strata::core::q4_arch_flag("STRATA_Q4_MTP_BF16")) I.mtp_bits = 16;
    }
    const Q4Cfg& c = I.c;
    if (!cu_ok(cudaSetDevice(device), "cudaSetDevice", err)) return false;
    if (f.man().shard_role.rfind("mtp", 0) != 0) { err = "not an MTP sidecar (shard_role '" + f.man().shard_role + "')"; return false; }
    // ---- trunk: 1D vectors in warena (fp32); 2D matrices in warena (fp32 when switch off) or compact qarena (Q4_G64 ~28.5 MiB MALL / Q8_G64 ~54 MiB when STRATA_HALO_Q4=1)
    struct VecItem { std::string name; int64_t numel; float add; const float** dst; };
    struct MatItem { std::string name; int rows; int cols; MtpMat* dst; };
    const std::string a = "mtp.layers.0.attn_hyper_connection.", m = "mtp.layers.0.mlp_hyper_connection.", fh = "mtp.hyper_connection_mixer.", sa = "mtp.layers.0.self_attn.", ml = "mtp.layers.0.mlp.";
    const int D = c.D, HD = c.hcD(), R = c.hc_rank;
    std::vector<VecItem> vitems = {
        {"mtp.pre_fc_norm_embedding.weight", D, 1.0f, &I.emb_n1},
        {"mtp.pre_fc_norm_hidden.weight", HD, 1.0f, &I.hid_n1},
        {a + "hc_norm.weight", HD, 0.0f, &I.ahc.norm},
        {m + "hc_norm.weight", HD, 0.0f, &I.mhc.norm},
        {fh + "hc_norm.weight", HD, 0.0f, &I.fhc.norm},
        {ml + "shared_expert_gate.weight", D, 0.0f, &I.sh_gate},
    };
    std::vector<MatItem> mitems = {
        {"mtp.fc_embedding.weight", D, D, &I.fc_emb},
        {"mtp.fc_hidden.weight", D, D, &I.fc_hid},
        {a + "input_mix_weight_down.weight", R, HD, &I.ahc.down},
        {a + "input_mix_weight_up.weight", HD, R, &I.ahc.up},
        {a + "block_inject_weight.weight", c.hc, HD, &I.ahc.inject},
        {m + "input_mix_weight_down.weight", R, HD, &I.mhc.down},
        {m + "input_mix_weight_up.weight", HD, R, &I.mhc.up},
        {m + "block_inject_weight.weight", c.hc, HD, &I.mhc.inject},
        {fh + "input_mix_weight_down.weight", R, HD, &I.fhc.down},
        {fh + "input_mix_weight_up.weight", HD, R, &I.fhc.up},
        {sa + "q_proj.weight", c.n_head * 2 * c.head_dim, D, &I.wq},
        {sa + "k_proj.weight", c.kv_dim(), D, &I.wk},
        {sa + "v_proj.weight", c.kv_dim(), D, &I.wv},
        {sa + "o_proj.weight", D, c.q_dim(), &I.wo},
        {sa + "indexer.index_qk_proj.weight", (c.ix_heads + c.ix_kv_heads) * c.ix_dim, D, &I.w_ix},
        {ml + "gate.weight", c.n_exp, D, &I.router},
        {ml + "shared_expert.gate_proj.weight", c.I_shared, D, &I.sh_g},
        {ml + "shared_expert.up_proj.weight", c.I_shared, D, &I.sh_u},
        {ml + "shared_expert.down_proj.weight", D, c.I_shared, &I.sh_d},
    };
    auto al = [](size_t x) { return (x + 255) & ~size_t(255); };
    auto mat_bits = [&](const MatItem& it) { return (I.mtp_bits != 32 && (it.cols & 255) == 0) ? I.mtp_bits : 32; };
    size_t total_f32 = 0, total_q = 0;
    for (const VecItem& it : vitems) total_f32 += al(static_cast<size_t>(it.numel) * 4);
    for (const MatItem& it : mitems) {
        const int b = mat_bits(it);
        const size_t numel = static_cast<size_t>(it.rows) * static_cast<size_t>(it.cols);
        if (b == 4) total_q += al((numel >> 3) * 4) + al((numel >> 6) * 4);
        else if (b == 8) total_q += al(numel) + al((numel >> 6) * 4);
        else if (b == 16) total_f32 += al(numel * 2);
        else total_f32 += al(numel * 4);
    }
    const size_t gam_n = 2 * c.head_dim + 2 * c.ix_dim;
    total_f32 += al(gam_n * 4);
    I.from_pool = global_pool().active();
    auto mtp_alloc = [&](void** ptr, size_t bytes, ArenaKind kind, const char* tag) -> bool {
        if (I.from_pool) {
            *ptr = global_pool().alloc(kind, bytes, 256, tag, err);
            return *ptr != nullptr;
        }
        return cu_ok(cudaMalloc(ptr, bytes), tag, err);
    };
    if (!mtp_alloc(reinterpret_cast<void**>(&I.warena), total_f32, ArenaKind::DeviceMutable, "MTP weights")) return false;
    I.warena_bytes = total_f32;
    if (total_q > 0) {
        if (!mtp_alloc(reinterpret_cast<void**>(&I.qarena), total_q, ArenaKind::DeviceMutable, "MTP quant weights")) return false;
        I.qarena_bytes = total_q;
    }
    size_t at = 0, qat = 0;
    std::vector<float> v;
    for (const VecItem& it : vitems) {
        if (!read_vec(f, it.name, it.numel, it.add, v, err)) return false;
        if (!cu_ok(cudaMemcpy(reinterpret_cast<uint8_t*>(I.warena) + at, v.data(), v.size() * 4, cudaMemcpyHostToDevice), "MTP weights H2D", err)) return false;
        *it.dst = reinterpret_cast<const float*>(reinterpret_cast<uint8_t*>(I.warena) + at);
        at += al(v.size() * 4);
    }
    std::vector<uint16_t> hbf16;
    std::vector<uint32_t> hq4;
    std::vector<int8_t> hq8;
    std::vector<float> hsc;
    for (const MatItem& it : mitems) {
        const int64_t numel = static_cast<int64_t>(it.rows) * it.cols;
        if (!read_vec(f, it.name, numel, 0.0f, v, err)) return false;
        const int b = mat_bits(it);
        MtpMat& dm = *it.dst;
        dm = MtpMat{};
        dm.rows = it.rows;
        dm.cols = it.cols;
        dm.bits = b;
        if (b == 4) {
            const size_t nq = static_cast<size_t>(numel) >> 3, ns = static_cast<size_t>(numel) >> 6;
            hq4.resize(nq);
            hsc.resize(ns);
            quantize_mtp_q4_host(v.data(), it.rows, it.cols, hq4.data(), hsc.data());
            uint8_t* qp = I.qarena + qat;
            if (!cu_ok(cudaMemcpy(qp, hq4.data(), nq * 4, cudaMemcpyHostToDevice), "MTP Q4 H2D", err)) return false;
            qat += al(nq * 4);
            uint8_t* sp = I.qarena + qat;
            if (!cu_ok(cudaMemcpy(sp, hsc.data(), ns * 4, cudaMemcpyHostToDevice), "MTP Q4 scale H2D", err)) return false;
            qat += al(ns * 4);
            dm.q4 = reinterpret_cast<const uint32_t*>(qp);
            dm.sc = reinterpret_cast<const float*>(sp);
        } else if (b == 8) {
            const size_t nq = static_cast<size_t>(numel), ns = static_cast<size_t>(numel) >> 6;
            hq8.resize(nq);
            hsc.resize(ns);
            quantize_mtp_q8_host(v.data(), it.rows, it.cols, hq8.data(), hsc.data());
            uint8_t* qp = I.qarena + qat;
            if (!cu_ok(cudaMemcpy(qp, hq8.data(), nq, cudaMemcpyHostToDevice), "MTP Q8 H2D", err)) return false;
            qat += al(nq);
            uint8_t* sp = I.qarena + qat;
            if (!cu_ok(cudaMemcpy(sp, hsc.data(), ns * 4, cudaMemcpyHostToDevice), "MTP Q8 scale H2D", err)) return false;
            qat += al(ns * 4);
            dm.q8 = reinterpret_cast<const int8_t*>(qp);
            dm.sc = reinterpret_cast<const float*>(sp);
        } else if (b == 16) {
            hbf16.resize(v.size());
            for (size_t i = 0; i < v.size(); ++i) hbf16[i] = f32_to_bf16_rne(v[i]);
            const size_t nb = v.size() * 2;
            if (!cu_ok(cudaMemcpy(reinterpret_cast<uint8_t*>(I.warena) + at, hbf16.data(), nb, cudaMemcpyHostToDevice), "MTP BF16 H2D", err)) return false;
            dm.bf16 = reinterpret_cast<const uint16_t*>(reinterpret_cast<uint8_t*>(I.warena) + at);
            at += al(nb);
        } else {
            if (!cu_ok(cudaMemcpy(reinterpret_cast<uint8_t*>(I.warena) + at, v.data(), v.size() * 4, cudaMemcpyHostToDevice), "MTP weights H2D", err)) return false;
            dm.f32 = reinterpret_cast<const float*>(reinterpret_cast<uint8_t*>(I.warena) + at);
            at += al(v.size() * 4);
        }
    }
    {   // attention gammas: 1 + w  (q_norm / k_norm [head_dim], indexer q / k layernorm [ix_dim])
        std::vector<float> g;
        const char* names[4] = {"q_norm.weight", "k_norm.weight", "indexer.q_layernorm.weight", "indexer.k_layernorm.weight"};
        const int64_t lens[4] = {c.head_dim, c.head_dim, c.ix_dim, c.ix_dim};
        for (int i = 0; i < 4; ++i) {
            if (!read_vec(f, sa + names[i], lens[i], 1.0f, v, err)) return false;
            g.insert(g.end(), v.begin(), v.end());
        }
        I.gamma = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(I.warena) + at);
        if (!cu_ok(cudaMemcpy(I.gamma, g.data(), g.size() * 4, cudaMemcpyHostToDevice), "MTP gammas H2D", err)) return false;
        I.aw = AttnWeights{I.gamma, I.gamma + c.head_dim, I.gamma + 2 * c.head_dim, I.gamma + 2 * c.head_dim + c.ix_dim};
    }
    // ---- experts: Section 4 as one block, the Section 3 directory (layer 0 only)
    {
        // The sidecar's slabs are [W_gu][pad to 256][W_dn] with NO S_xd prefix (02b_cotrain_mtp.py: the gate-up / down codes were encoded from the FWHT-128-rotated true weights,
        // no activation scale).  The kernels expect fp16 S_xd[I] first and read it as a divisor, so the experts are repacked at load into [S_xd = 1.0 x I][W_gu][pad][W_dn].
        // T2: stream Section 4 in <=16 MiB batches directly into I.sec4 instead of allocating raw(254M) + packed(254M) host buffers simultaneously (-492 MiB peak RAM).
        const uint64_t tot = f.section_bytes(4), base = f.section_offset(4);
        const size_t sx = static_cast<size_t>(c.I_moe) * 2;
        std::vector<ExpertDesc> desc(c.n_exp);
        std::vector<size_t> at(c.n_exp);
        std::vector<size_t> copy_len(c.n_exp);
        size_t cur = 0;
        for (int e = 0; e < c.n_exp; ++e) {
            const auto& en = f.expert(0, e);
            const size_t gu_b = static_cast<size_t>(2) * c.I_moe * c.D / 256 * sk_bytes(en.gu_code_id), dn_b = static_cast<size_t>(c.D) * c.I_moe / 256 * sk_bytes(en.dn_code_id);
            if (!sk_bytes(en.gu_code_id) || !sk_bytes(en.dn_code_id) || en.expert_id != static_cast<uint32_t>(e) || en.dn_offset < gu_b || en.dn_offset + dn_b > en.body_bytes ||
                en.body_offset + en.body_bytes > tot) {
                err = "MTP expert " + std::to_string(e) + ": unexpected directory entry";
                return false;
            }
            ExpertDesc d;
            d.gu_code = en.gu_code_id;
            d.dn_code = en.dn_code_id;
            d.dn_off = static_cast<int>(sx + en.dn_offset);
            d.body_bytes = static_cast<int>((sx + en.dn_offset + dn_b + 255) / 256 * 256);
            d.off = cur;
            at[e] = cur;
            copy_len[e] = static_cast<size_t>(en.dn_offset) + dn_b;
            cur += static_cast<size_t>(d.body_bytes);
            desc[e] = d;
        }
        if (!mtp_alloc(reinterpret_cast<void**>(&I.sec4), cur, ArenaKind::DeviceMutable, "MTP experts")) return false;
        constexpr size_t kStreamChunk = 16ull << 20;
        std::vector<uint8_t> raw_chunk;
        std::vector<uint8_t> pack_chunk;
        for (int e0 = 0; e0 < c.n_exp;) {
            uint64_t raw_lo = f.expert(0, e0).body_offset;
            uint64_t raw_hi = raw_lo + copy_len[e0];
            size_t pack_bytes = static_cast<size_t>(desc[e0].body_bytes);
            int e1 = e0 + 1;
            while (e1 < c.n_exp) {
                const auto& en = f.expert(0, e1);
                const uint64_t nlo = std::min(raw_lo, static_cast<uint64_t>(en.body_offset));
                const uint64_t nhi = std::max(raw_hi, static_cast<uint64_t>(en.body_offset) + copy_len[e1]);
                const size_t npk = pack_bytes + static_cast<size_t>(desc[e1].body_bytes);
                if (nhi - nlo > kStreamChunk || npk > kStreamChunk) break;
                raw_lo = nlo;
                raw_hi = nhi;
                pack_bytes = npk;
                ++e1;
            }
            const size_t raw_span = static_cast<size_t>(raw_hi - raw_lo);
            if (raw_chunk.size() < raw_span) raw_chunk.resize(raw_span);
            if (pack_chunk.size() < pack_bytes) pack_chunk.resize(pack_bytes);
            if (!f.reader().read_at(base + raw_lo, raw_chunk.data(), raw_span, err)) return false;
            std::memset(pack_chunk.data(), 0, pack_bytes);
            const size_t dst_base = at[e0];
            for (int e = e0; e < e1; ++e) {
                const auto& en = f.expert(0, e);
                const size_t loff = at[e] - dst_base;
                uint16_t* sxd = reinterpret_cast<uint16_t*>(pack_chunk.data() + loff);
                for (int i = 0; i < c.I_moe; ++i) sxd[i] = 0x3C00;   // fp16 1.0
                std::memcpy(pack_chunk.data() + loff + sx, raw_chunk.data() + (static_cast<uint64_t>(en.body_offset) - raw_lo), copy_len[e]);
            }
            if (!cu_ok(cudaMemcpy(I.sec4 + dst_base, pack_chunk.data(), pack_bytes, cudaMemcpyHostToDevice), "MTP experts H2D", err))
                return false;
            e0 = e1;
        }
        I.expert_bytes = cur;
        std::vector<const uint8_t*> slabs(c.n_exp);
        for (int e = 0; e < c.n_exp; ++e) slabs[e] = I.sec4 + desc[e].off;
        if (!mtp_alloc(reinterpret_cast<void**>(&I.d_experts), desc.size() * sizeof(ExpertDesc), ArenaKind::DeviceMutable, "MTP expert table") ||
            !cu_ok(cudaMemcpy(I.d_experts, desc.data(), desc.size() * sizeof(ExpertDesc), cudaMemcpyHostToDevice), "MTP expert table H2D", err) ||
            !mtp_alloc(reinterpret_cast<void**>(&I.slab_tab), slabs.size() * sizeof(void*), ArenaKind::DeviceMutable, "MTP slab table") ||
            !cu_ok(cudaMemcpy(I.slab_tab, slabs.data(), slabs.size() * sizeof(void*), cudaMemcpyHostToDevice), "MTP slab table H2D", err))
            return false;
    }
    cudaDeviceSynchronize();
    I.load_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

bool Q4Mtp::init(const GpuModel& target, const EngineOptions& eo, cudaStream_t stream, std::string& err,
                 void* shared_transient, size_t shared_transient_bytes, bool defer_emb_dev) {
    Impl& I = *p_;
    const Q4Cfg& c = I.c;
    if (!I.warena) { err = "Q4Mtp::init before load"; return false; }
    if (!target.embed.p && !target.h_embed && !target.embed_disk.active()) { err = "MTP: the target has no embed_tokens"; return false; }
    if (!cu_ok(cudaSetDevice(eo.device), "cudaSetDevice", err)) return false;
    auto mtp_init_alloc = [&](void** ptr, size_t bytes, ArenaKind kind, const char* tag) -> bool {
        if (I.from_pool && global_pool().active()) {
            *ptr = global_pool().alloc(kind, bytes, 256, tag, err);
            return *ptr != nullptr;
        }
        return cu_ok(cudaMalloc(ptr, bytes), tag, err);
    };
    I.tgt = &target;
    I.s = stream;
    // Cap MTP scratch batch width to max(64, prompt_tail_limit): saves ~550 MiB at chunk=1024; step() chunks n > I.M transparently.
    const int mtp_cap = std::max(64, mtp_prompt_tail_limit());
    I.M = std::min(std::max(eo.max_tokens, 16), mtp_cap);
    I.max_ctx = (eo.max_ctx + 3) / 4 * 4;
    I.as.nh = c.n_head; I.as.nkv = c.n_kv; I.as.hd = c.head_dim; I.as.n_rot = c.rope_dim;
    I.as.ixh = c.ix_heads; I.as.ixd = c.ix_dim; I.as.ixb = c.ix_group; I.as.ix_budget = c.ix_budget;
    const size_t M = I.M, D = c.D, HD = c.hcD();
    auto al = [](size_t x) { return (x + 255) & ~size_t(255); };
    // R3 + F8: strictly transient MTP buffers (live only when target Q4Engine::forward is idle, disjoint from dense_ws at engine's high offset):
    //   fl_t + asc_b + lg + spec_gpu_ws + d_Rtree + d_Rbatch + d_Rtail + q8x/q8a/q8tmp + gw.act_slab/q8_buf
    const size_t fl_t[] = {M * D, M * D, M * D, M * D, M * HD, M * HD, M * HD, M * HD, M * HD, M * c.hc_rank, M * c.hc, M * D, M * D, M * D,
                           M * 2 * c.q_dim(), M * c.kv_dim(), M * c.kv_dim(), M * I.as.ix_width(), M * c.q_dim(), M * c.n_exp, M * c.top_k, M * c.I_shared, M * c.I_shared, M * c.I_shared,
                           M * D, M, M * c.top_k * 2 * c.I_moe, M * c.top_k * c.I_moe, M * c.top_k * D};
    float** fp_t[] = {&I.E, &I.Ex, &I.en, &I.e2, &I.HN, &I.H2, &I.Rm, &I.hn, &I.u, &I.t, &I.raw, &I.x, &I.y, &I.xr, &I.pq, &I.pk, &I.pv, &I.pix, &I.po, &I.rlog, &I.rw, &I.shg, &I.shu, &I.sha,
                      &I.shy, &I.sg, &I.gu, &I.act, &I.ye};
    static_assert(sizeof(fl_t) / sizeof(fl_t[0]) == sizeof(fp_t) / sizeof(fp_t[0]), "transient scratch table");
    const size_t asc_b = al(attn_scratch_bytes(I.as, I.M, I.max_ctx));
    const size_t sg_b = al(gpu::SpecGpuSamplerWs::slab_bytes());
    I.lg_cap = std::max<int>(c.V, 4 * 65536);
    const size_t lg_b = al(static_cast<size_t>(I.lg_cap) * 4);
    const size_t rtree_b = al(16 * HD * 4);
    const size_t rbatch_b = al(4 * HD * 4);
    const bool want_actq8 = (I.halo == 2 && halo_q4_env_sub("STRATA_HALO_Q4_ACTQ8", true)) ||
                            (!I.halo && I.fast_mtp && mtp_env_bool("STRATA_Q4_MTP_ACTQ8", true));
    const int qm_cfg = std::min<int>(I.M, 16);
    const size_t q8x_b = want_actq8 ? al(static_cast<size_t>(qm_cfg) * (D / 64) * sizeof(gpu::Q8Blk)) : 0;
    const size_t q8a_b = want_actq8 ? al(static_cast<size_t>(qm_cfg) * c.top_k * (c.I_moe / 64) * sizeof(gpu::Q8Blk)) : 0;
    const bool want_q8tmp = (I.halo && halo_q4_env_sub("STRATA_HALO_Q4_MTP_Q8", true)) ||
                            (!I.halo && I.fast_mtp && mtp_env_bool("STRATA_Q4_MTP_Q8", true));
    const size_t max_k_q8 = static_cast<size_t>(std::max<int>(c.hcD(), 8192));
    const size_t q8tmp_b = want_q8tmp ? al(static_cast<size_t>(16) * (max_k_q8 / 64) * sizeof(gpu::Q8Blk)) : 0;
    const size_t mtp_max_x = std::max<size_t>(M * static_cast<size_t>(c.D), M * static_cast<size_t>(c.top_k) * static_cast<size_t>(c.I_moe));
    const size_t gw_aq_b = al(gpu::grouped_act_q8_bytes(mtp_max_x));

    size_t trans_core = asc_b;
    for (size_t n : fl_t) trans_core += al(n * 4);
    const size_t trans_extra = lg_b + sg_b + rtree_b + rbatch_b + q8x_b + q8a_b + q8tmp_b + gw_aq_b;
    const bool use_shared = Q4RuntimeConfig::get().scratch_alias && shared_transient != nullptr && shared_transient_bytes >= trans_core;
    const bool use_shared_extra = use_shared && shared_transient_bytes >= (trans_core + trans_extra);

    const size_t ast_b = al(attn_state_bytes(I.as, I.max_ctx));
    const size_t win_b = al(attn_win_dev_bytes(I.as)), vb_b = al(attn_verify_bytes(I.as));
    size_t total = al(M * 4) * 2 + al(M * c.top_k * 4) + al(4 * D * 4) +
                   ast_b + win_b + vb_b + al(HD * 4) + al(128 * 4) +
                   al(sizeof(Impl::MtpBatchMetaPod)) + al(4 * sizeof(gpu::MtpDraftTop4Dev));
    if (!use_shared) total += trans_core;
    if (!use_shared_extra) total += lg_b + sg_b + rtree_b + rbatch_b;
    if (!mtp_init_alloc(&I.arena, total, ArenaKind::Scratch, "MTP scratch + KV")) return false;
    I.arena_bytes = total;
    uint8_t* p = static_cast<uint8_t*>(I.arena);
    auto take = [&](size_t b) { uint8_t* r = p; p += al(b); return static_cast<void*>(r); };
    uint8_t* pt = use_shared ? static_cast<uint8_t*>(shared_transient) : nullptr;
    auto take_t = [&](size_t b) {
        if (!use_shared) return take(b);
        uint8_t* r = pt; pt += al(b); return static_cast<void*>(r);
    };
    auto take_te = [&](size_t b) {
        if (!use_shared_extra) return take(b);
        uint8_t* r = pt; pt += al(b); return static_cast<void*>(r);
    };
    I.d_ids = static_cast<int*>(take(M * 4));
    I.d_arg = static_cast<int*>(take(M * 4));
    I.ridx = static_cast<int*>(take(M * c.top_k * 4));
    for (size_t i = 0; i < sizeof(fl_t) / sizeof(fl_t[0]); ++i) *fp_t[i] = static_cast<float*>(take_t(fl_t[i] * 4));
    I.lg = static_cast<float*>(take_te(lg_b));
    I.xlast = static_cast<float*>(take(4 * D * 4));
    if (!attn_scratch_assign(I.as, I.M, I.max_ctx, take_t(asc_b), I.asc)) { err = "MTP attn scratch"; return false; }
    if (!attn_state_assign(I.as, I.max_ctx, take(ast_b), I.ast)) { err = "MTP attn state"; return false; }
    if (!attn_win_dev_assign(I.as, take(win_b), I.win) || !attn_verify_assign(I.as, take(vb_b), I.vb)) { err = "MTP attn window buffers"; return false; }
    I.Rsel = static_cast<float*>(take(HD * 4));
    {
        int* ip = static_cast<int*>(take(128 * 4));
        I.d_pn = ip; I.d_report = ip + 8; I.d_pos_off = ip + 64; I.d_mtp_p0 = ip + 72; I.d_head_idx = ip + 80; I.d_n1_keep = ip + 84;
        const int one = 1;
        if (!cu_ok(cudaMemcpy(I.d_n1_keep, &one, sizeof(int), cudaMemcpyHostToDevice), "MTP d_n1_keep", err)) return false;
    }
    if (!I.spec_gpu_ws.bind_slab(take_te(sg_b), sg_b)) { err = "MTP spec GPU sampler ws"; return false; }
    I.d_Rtree = static_cast<float*>(take_te(rtree_b));
    I.d_Rbatch = static_cast<float*>(take_te(rbatch_b));
    I.d_batch_meta = static_cast<Impl::MtpBatchMetaPod*>(take(sizeof(Impl::MtpBatchMetaPod)));
    I.d_top4 = static_cast<gpu::MtpDraftTop4Dev*>(take(4 * sizeof(gpu::MtpDraftTop4Dev)));
    void* mtp_gw_ext = nullptr;
    size_t mtp_gw_ext_b = 0;
    if (use_shared_extra) {
        if (want_actq8) {
            I.q8x = static_cast<gpu::Q8Blk*>(take_te(q8x_b));
            I.q8a = static_cast<gpu::Q8Blk*>(take_te(q8a_b));
            I.q8_max = qm_cfg;
        }
        if (want_q8tmp) I.q8tmp = static_cast<gpu::Q8Blk*>(take_te(q8tmp_b));
        I.q8_shared = true;
        mtp_gw_ext = take_te(gw_aq_b);
        mtp_gw_ext_b = gw_aq_b;
    } else {
        I.q8_shared = false;
        if (want_actq8) {
            if (!mtp_init_alloc(reinterpret_cast<void**>(&I.q8x), static_cast<size_t>(qm_cfg) * (D / 64) * sizeof(gpu::Q8Blk), ArenaKind::Scratch, "MTP q8x") ||
                !mtp_init_alloc(reinterpret_cast<void**>(&I.q8a), static_cast<size_t>(qm_cfg) * c.top_k * (c.I_moe / 64) * sizeof(gpu::Q8Blk), ArenaKind::Scratch, "MTP q8a"))
                return false;
            I.q8_max = qm_cfg;
        }
        if (want_q8tmp) {
            if (!mtp_init_alloc(reinterpret_cast<void**>(&I.q8tmp), static_cast<size_t>(16) * (max_k_q8 / 64) * sizeof(gpu::Q8Blk), ArenaKind::Scratch, "MTP q8tmp")) return false;
        }
    }
    if (!I.h_report) {
        if (I.from_pool && global_pool().active()) {
            void* hr = global_pool().alloc(ArenaKind::HostControl, 40 * sizeof(int), 64, "MTP pinned report", err);
            if (!hr) return false;
            I.h_report = static_cast<int*>(hr);
            I.h_report_from_pool = true;
        } else {
            if (!cu_ok(cudaMallocHost(reinterpret_cast<void**>(&I.h_report), 40 * sizeof(int)), "MTP pinned report", err)) return false;
            I.h_report_from_pool = false;
        }
    }
    if (!I.h_top4) {
        const size_t t4b = 4 * sizeof(gpu::MtpDraftTop4Dev);
        if (I.from_pool && global_pool().active()) {
            void* ht = global_pool().alloc(ArenaKind::HostControl, t4b, 64, "MTP pinned top4", err);
            if (!ht) return false;
            I.h_top4 = static_cast<gpu::MtpDraftTop4Dev*>(ht);
            I.h_top4_from_pool = true;
        } else {
            if (!cu_ok(cudaMallocHost(reinterpret_cast<void**>(&I.h_top4), t4b), "MTP pinned top4", err)) return false;
            I.h_top4_from_pool = false;
        }
    }
    if (!I.h_spec_stage) {
        const size_t ssb = gpu::SpecGpuSamplerWs::host_stage_bytes();
        if (I.from_pool && global_pool().active()) {
            void* hs = global_pool().alloc(ArenaKind::HostControl, ssb, 64, "MTP spec sampler host stage", err);
            if (!hs) return false;
            I.h_spec_stage = hs;
            I.h_spec_stage_from_pool = true;
        } else {
            if (!cu_ok(cudaMallocHost(&I.h_spec_stage, ssb), "MTP spec sampler host stage", err)) return false;
            I.h_spec_stage_from_pool = false;
        }
        I.spec_gpu_ws.bind_host_stage(I.h_spec_stage, ssb);
    }
    if (!target.embed.p) {
        if (!mtp_init_alloc(reinterpret_cast<void**>(&I.d_embids), static_cast<size_t>(I.M) * sizeof(int), ArenaKind::Scratch, "MTP ids"))
            return false;
        if (!defer_emb_dev) {
            const int rows = std::min(c.V, target.embed_disk.active() ? 32768 : 65536);
            const size_t rb = static_cast<size_t>(c.D / 256) * sk_bytes(target.embed.code ? target.embed.code : 8);
            // Allocate +1 zero sentinel row at index `rows` so any OOV token embeds as exact 0.0 instead of token 0 ("!").
            if (!mtp_init_alloc(reinterpret_cast<void**>(&I.emb_dev), static_cast<size_t>(rows + 1) * rb, ArenaKind::DeviceMutable, "MTP embedding rows"))
                return false;
            if (!cu_ok(cudaMemset(I.emb_dev + static_cast<size_t>(rows) * rb, 0, rb), "MTP embedding OOV zero row", err)) return false;
            if (target.embed_disk.active()) {
                // T4: stream emb_dev H2D in 4 MiB chunks instead of allocating a 65.5 MiB temporary host vector.
                constexpr int kEmbChunkRows = 2048;
                std::vector<uint8_t> hbuf(static_cast<size_t>(std::min(rows, kEmbChunkRows)) * rb);
                for (int r0 = 0; r0 < rows; r0 += kEmbChunkRows) {
                    const int cnt = std::min(kEmbChunkRows, rows - r0);
                    const size_t bytes = static_cast<size_t>(cnt) * rb;
                    if (!target.embed_disk.read_contiguous(r0, cnt, hbuf.data(), err)) return false;
                    if (!cu_ok(cudaMemcpy(I.emb_dev + static_cast<size_t>(r0) * rb, hbuf.data(), bytes, cudaMemcpyHostToDevice), "MTP embedding rows H2D", err)) return false;
                }
            } else {
                if (!cu_ok(cudaMemcpy(I.emb_dev, target.h_embed, static_cast<size_t>(rows) * rb, cudaMemcpyHostToDevice), "MTP embedding rows H2D", err)) return false;
            }
            I.emb_rows = rows;
        }
    }
    if (!gpu::moe_init(eo.device)) { err = "moe_init failed (MTP)"; return false; }
#ifdef Q4_MOE_HAS_DENSE_RESERVE
    if (!gpu::grouped_alloc(I.gw, static_cast<int>(M) * c.top_k, c.n_exp, mtp_max_x, mtp_gw_ext, mtp_gw_ext_b)) { err = "grouped_alloc failed (MTP)"; return false; }
#else
    if (!gpu::grouped_alloc(I.gw, static_cast<int>(M) * c.top_k, c.n_exp)) { err = "grouped_alloc failed (MTP)"; return false; }
#endif
    I.have_gw = true;
    // Top Win #3: create & pre-warm dedicated hardware AQL queue BEFORE global_pool().seal() for zero post-seal allocs.
    const bool kfd_conc_env = mtp_env_bool("STRATA_KFD_CONCURRENT", true);
    I.overlap_commit_mtp = halo_q4_env_sub("STRATA_HALO_Q4_OVERLAP_COMMIT_MTP", true) && kfd_conc_env;
    if (I.overlap_commit_mtp) {
        if (!cu_ok(cudaStreamCreateWithFlags(&I.s_ovl, cudaStreamNonBlocking), "MTP overlap stream", err) ||
            !cu_ok(cudaEventCreateWithFlags(&I.ev_ovl_fork, cudaEventDisableTiming), "MTP overlap fork ev", err) ||
            !cu_ok(cudaEventCreateWithFlags(&I.ev_ovl_join, cudaEventDisableTiming), "MTP overlap join ev", err)) {
            return false;
        }
        if (!cu_ok(cudaEventRecord(I.ev_ovl_fork, I.s_ovl), "MTP overlap warm ev", err) ||
            !cu_ok(cudaStreamSynchronize(I.s_ovl), "MTP overlap warm sync", err)) {
            return false;
        }
    }
    reset();
    return cu_ok(cudaDeviceSynchronize(), "MTP init", err);
}

void Q4Mtp::destroy() {
    if (!p_) return;
    Impl& I = *p_;
    cudaDeviceSynchronize();
    if (I.have_gw) { gpu::grouped_free(I.gw); I.have_gw = false; }
    I.destroy_graphs();
    auto mtp_free = [&](void* ptr, ArenaKind kind) {
        if (!ptr) return;
        if (I.from_pool) {
            if (global_pool().active()) global_pool().free_slice(kind, ptr);
        } else {
            cudaFree(ptr);
        }
    };
    I.av.destroy();
    if (I.av_slab) {
        if (I.av_slab_from_pool && global_pool().active()) global_pool().free_slice(ArenaKind::HostControl, I.av_slab);
        I.av_slab = nullptr;
        I.av_slab_from_pool = false;
    }
    if (I.d_head_ids) {
        if (I.d_head_ids_from_pool) { if (global_pool().active()) global_pool().free_slice(ArenaKind::DeviceMutable, I.d_head_ids); }
        else cudaFree(I.d_head_ids);
        I.d_head_ids = nullptr;
        I.d_head_ids_from_pool = false;
    }
    if (I.h_av_plan) {
        if (I.av_stage_from_pool) { if (global_pool().active()) global_pool().free_slice(ArenaKind::HostControl, I.h_av_plan); }
        else cudaFreeHost(I.h_av_plan);
        I.h_av_plan = nullptr;
    }
    if (I.h_av_emb_stage) {
        if (I.av_stage_from_pool) { if (global_pool().active()) global_pool().free_slice(ArenaKind::HostControl, I.h_av_emb_stage); }
        else cudaFreeHost(I.h_av_emb_stage);
        I.h_av_emb_stage = nullptr;
    }
    if (I.d_av_upd) {
        if (I.av_stage_from_pool) { if (global_pool().active()) global_pool().free_slice(ArenaKind::DeviceMutable, I.d_av_upd); }
        else cudaFree(I.d_av_upd);
        I.d_av_upd = nullptr;
    }
    I.av_stage_from_pool = false;
    if (I.av_q4_slab) {
        if (I.av_q4_from_pool) { if (global_pool().active()) global_pool().free_slice(ArenaKind::WeightsNonCoherent, I.av_q4_slab); }
        else cudaFree(I.av_q4_slab);
        I.av_q4_slab = nullptr;
    }
    I.av_head_q4 = nullptr;
    I.av_head_sc = nullptr;
    I.av_q4_bytes = 0;
    I.av_q4_from_pool = false;
    I.use_adaptive_q4 = false;
    I.adaptive_rows = 0;
    I.use_adaptive = false;
    if (I.ev_ovl_fork) { cudaEventDestroy(I.ev_ovl_fork); I.ev_ovl_fork = nullptr; }
    if (I.ev_ovl_join) { cudaEventDestroy(I.ev_ovl_join); I.ev_ovl_join = nullptr; }
    if (I.s_ovl) { cudaStreamDestroy(I.s_ovl); I.s_ovl = nullptr; }
    I.overlap_commit_mtp = false;
    if (I.h_report) {
        if (I.h_report_from_pool) { if (global_pool().active()) global_pool().free_slice(ArenaKind::HostControl, I.h_report); }
        else cudaFreeHost(I.h_report);
        I.h_report = nullptr;
        I.h_report_from_pool = false;
    }
    if (I.h_top4) {
        if (I.h_top4_from_pool) { if (global_pool().active()) global_pool().free_slice(ArenaKind::HostControl, I.h_top4); }
        else cudaFreeHost(I.h_top4);
        I.h_top4 = nullptr;
        I.h_top4_from_pool = false;
    }
    I.expert_model.destroy();
    if (I.em_slab) {
        if (I.em_slab_from_pool) { if (global_pool().active()) global_pool().free_slice(ArenaKind::HostControl, I.em_slab); }
        I.em_slab = nullptr;
        I.em_slab_from_pool = false;
    }
    if (I.screen_buf) {
        if (I.screen_from_pool) { if (global_pool().active()) global_pool().free_slice(ArenaKind::DeviceMutable, I.screen_buf); }
        else cudaFree(I.screen_buf);
        I.screen_buf = nullptr;
    }
    if (I.emb_dev) { mtp_free(I.emb_dev, ArenaKind::DeviceMutable); I.emb_dev = nullptr; }
    if (I.d_emb_lut) {
        if (I.emb_lut_from_pool) { if (global_pool().active()) global_pool().free_slice(ArenaKind::DeviceMutable, I.d_emb_lut); }
        else cudaFree(I.d_emb_lut);
        I.d_emb_lut = nullptr;
        I.emb_lut_from_pool = false;
    }
    if (I.d_embids) { mtp_free(I.d_embids, ArenaKind::Scratch); I.d_embids = nullptr; }
    I.emb_rows = 0;
    I.spec_gpu_ws.release();
    if (I.h_spec_stage) {
        if (I.h_spec_stage_from_pool) { if (global_pool().active()) global_pool().free_slice(ArenaKind::HostControl, I.h_spec_stage); }
        else cudaFreeHost(I.h_spec_stage);
        I.h_spec_stage = nullptr;
        I.h_spec_stage_from_pool = false;
    }
    if (I.d_screen_ids) {
        if (I.screen_from_pool) { if (global_pool().active()) global_pool().free_slice(ArenaKind::DeviceMutable, I.d_screen_ids); }
        else cudaFree(I.d_screen_ids);
        I.d_screen_ids = nullptr;
    }
    if (I.d_screen_idx) {
        if (I.screen_from_pool) { if (global_pool().active()) global_pool().free_slice(ArenaKind::Scratch, I.d_screen_idx); }
        else cudaFree(I.d_screen_idx);
        I.d_screen_idx = nullptr;
    }
    I.screen_from_pool = false;
    I.use_screen = false;
    I.screen_rows = 0;
    if (I.arena) { mtp_free(I.arena, ArenaKind::Scratch); I.arena = nullptr; }
    if (I.warena) { mtp_free(I.warena, ArenaKind::DeviceMutable); I.warena = nullptr; }
    if (I.qarena) { mtp_free(I.qarena, ArenaKind::DeviceMutable); I.qarena = nullptr; I.qarena_bytes = 0; }
    if (!I.q8_shared) {
        if (I.q8x) mtp_free(I.q8x, ArenaKind::Scratch);
        if (I.q8a) mtp_free(I.q8a, ArenaKind::Scratch);
        if (I.q8tmp) mtp_free(I.q8tmp, ArenaKind::Scratch);
    }
    I.q8x = I.q8a = I.q8tmp = nullptr;
    I.q8_shared = false;
    I.q8_max = 0;
    if (I.sec4) { mtp_free(I.sec4, ArenaKind::DeviceMutable); I.sec4 = nullptr; }
    if (I.d_experts) { mtp_free(I.d_experts, ArenaKind::DeviceMutable); I.d_experts = nullptr; }
    if (I.slab_tab) { mtp_free(I.slab_tab, ArenaKind::DeviceMutable); I.slab_tab = nullptr; }
    I.from_pool = false;
    I.last_n = 0;
}

void Q4Mtp::set_pos_offset(int off) {
    Impl& I = *p_;
    I.pos_off = off > 0 ? off : 0;
    if (I.d_pos_off && I.s) gpu::scalar_set(I.d_pos_off, I.pos_off, I.s);
}
int Q4Mtp::pos_offset() const { return p_->pos_off; }
int Q4Mtp::max_ctx() const { return p_->max_ctx; }
int Q4Mtp::stream_width() const { return p_->c.hcD(); }
bool Q4Mtp::using_screen() const { return p_ && p_->screen_buf != nullptr; }
gpu::SpecGpuSamplerWs* Q4Mtp::spec_gpu_ws() const { return (p_ && p_->spec_gpu_ws.blk_val) ? &p_->spec_gpu_ws : nullptr; }

bool Q4Mtp::init_expert_model(const Q4File* target_file, EmbedDiskStore* embed_disk, const uint8_t* h_embed,
                              const std::string& mode, std::string& err) {
    Impl& I = *p_;
    I.expert_model.destroy();
    if (I.em_slab) {
        if (I.em_slab_from_pool && global_pool().active()) global_pool().free_slice(ArenaKind::HostControl, I.em_slab);
        I.em_slab = nullptr;
        I.em_slab_from_pool = false;
    }
    std::string m = mode.empty() ? "auto" : mode;
    for (char& ch : m) if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
    I.em_mode = m;
    I.em_uniform = (m == "uniform");
    const bool want_tiera = (m == "tiera" || m == "uniform");
    const bool want_sec2 = !want_tiera;
    I.em_want_ridx = (m == "auto" || m == "tierc");

    ExpertCostModel::Config ecfg{};
    ecfg.vocab_size = I.c.V > 0 ? I.c.V : 248320;
    ecfg.load_sec2_lookahead = want_sec2;
    ecfg.max_cold_misses_per_window = want_sec2 ? 4 : 0;
    const Q4File* f_use = want_sec2 ? target_file : nullptr;
    const size_t need = ExpertCostModel::required_slab_bytes(f_use, ecfg);
    void* slab = nullptr;
    if (I.from_pool && global_pool().active()) {
        slab = global_pool().alloc(ArenaKind::HostControl, need, 64, "MTP ExpertCostModel slab", err);
        if (!slab) return false;
        I.em_slab = slab;
        I.em_slab_from_pool = true;
    }
    if (!I.expert_model.init(f_use, want_sec2 ? embed_disk : nullptr, want_sec2 ? h_embed : nullptr, ecfg, err, slab, slab ? need : 0)) {
        return false;
    }
    return true;
}

ExpertCostModel& Q4Mtp::expert_model() { return p_->expert_model; }
const ExpertCostModel& Q4Mtp::expert_model() const { return p_->expert_model; }
bool Q4Mtp::expert_model_want_ridx() const { return p_->em_want_ridx; }
bool Q4Mtp::expert_model_uniform() const { return p_->em_uniform; }
const std::string& Q4Mtp::expert_model_mode() const { return p_->em_mode; }

void Q4Mtp::reset() {
    Impl& I = *p_;
    if (!I.arena) return;
    attn_state_reset(I.as, I.ast, I.s);
    set_pos_offset(0);
    I.expert_model.reset_sequence();
    cudaStreamSynchronize(I.s);
    I.last_n = 0;
}

uint64_t Q4Mtp::bytes() const { return p_->warena_bytes + p_->qarena_bytes + p_->expert_bytes + p_->arena_bytes + p_->av_q4_bytes; }
std::string Q4Mtp::report() const {
    char b[320];
    const double w_mib = (p_->warena_bytes + p_->qarena_bytes) / 1048576.0;
    const char* fmt = p_->qarena_bytes == 0 ? (p_->mtp_bits == 16 ? "bf16" : "fp32") : (p_->mtp_bits == 4 ? "Q4-MALL" : "Q8");
    char hbuf[96] = "";
    if (p_->use_screen) std::snprintf(hbuf, sizeof hbuf, ", screen head S4_K (%dK)", p_->screen_rows / 1024);
    else if (p_->use_adaptive && p_->adaptive_rows > 0)
        std::snprintf(hbuf, sizeof hbuf, ", adaptive head %s (%dK)", p_->use_adaptive_q4 ? "Q4_G64" : "S8_K", p_->adaptive_rows / 1024);
    else if (p_->head_rows > 0 && p_->head_rows < p_->c.V) std::snprintf(hbuf, sizeof hbuf, ", prefix head S8_K (%dK)", p_->head_rows / 1024);
    std::snprintf(b, sizeof b, "MTP: weights %.1f MiB (%s), experts %.0f MiB, scratch + KV %.0f MiB%s, load %.1f s", w_mib, fmt, p_->expert_bytes / 1048576.0, p_->arena_bytes / 1048576.0,
                  hbuf, p_->load_seconds);
    return b;
}

std::string Q4Mtp::profile_report(bool reset) {
    Impl& I = *p_;
    std::string r;
    double tot = 0;
    for (auto& kv : I.prof) tot += kv.second;
    char b[160];
    for (auto& kv : I.prof) {
        std::snprintf(b, sizeof b, "  %-16s %8.3f ms/call  %5.1f %%\n", kv.first.c_str(), kv.second / std::max(1L, I.prof_calls), tot > 0 ? 100.0 * kv.second / tot : 0.0);
        r += b;
    }
    std::snprintf(b, sizeof b, "  total %.3f ms/call over %ld calls\n", tot / std::max(1L, I.prof_calls), I.prof_calls);
    r += b;
    if (reset) { I.prof.clear(); I.prof_calls = 0; }
    return r;
}

const float* Q4Mtp::streams() const { return p_->Rm; }
const float* Q4Mtp::last_stream() const { return p_->last_n > 0 ? p_->Rsel : nullptr; }

// One drafter pass over n rows, launch-only (no host sync, capturable) except the attention call of mode 0.
//   ids_dev  : device token ids of the n rows (the token at position p + 1 of row p)
//   d_R      : device streams [n][hc*D] of the rows (may be Rsel: it is consumed before Rm is written)
//   mode 0   : attn_run at the host position pos0 (prefill chunks; advances the indexer state)
//   mode 1   : attn_window_dev at the device positions set by the caller
//   mode 2   : mode 1 + the commit with *keep_dev rows (the refresh window of a speculative round)
//   mode 3   : provisional tree attention (attn_window_tree_dev, never mutating ix_tail/ix_pooled; d_anc_in & d_kv_slot_in set by caller)
//   afterwards Rsel = row (keep_dev ? *keep_dev - 1 : n - 1) of the drafter's streams; head: its greedy token -> d_tok_out (device int)
template <class SecFn>
bool Q4Mtp::Impl::body(int n, const float* d_R, const int* ids_dev, int mode, int pos0, const int* keep_dev, int* d_tok_out,
                       SecFn&& sec, std::string& err,
                       const int32_t* d_anc_in, const int32_t* d_kv_slot_in) {
    const Q4Cfg& c = this->c;
    cudaStream_t s = this->s;
    const int D = c.D, HD = c.hcD();
    // e2 = fc_embedding @ rmsnorm(embed[t])   (the embedding rows are stored in the FWHT-128 domain: rotate back)
    if (emb_dev) {
        map_emb_ids_kernel<<<1, 256, 0, s>>>(ids_dev, d_emb_lut, c.V, emb_rows, n, d_embids);
        L::embed_s8k(emb_dev, D, d_embids, n, E, s);
    } else {
        L::embed_s8k(tgt->embed.p, D, ids_dev, n, E, s);
    }
    L::fwht128(E, Ex, n, D, s);
    {
        q4kfd::ConcurrentScope conc(s);
        rms_rows_kernel<<<n, 256, 0, s>>>(Ex, emb_n1, D, c.eps, en);
        rms_rows_kernel<<<n, 256, 0, s>>>(d_R, hid_n1, HD, c.eps, HN);
    }
    const int nh = n * c.hc;
    const bool emb_q8 = (q8x && n >= 1 && n <= q8_max && (D & 255) == 0 && (fc_emb.bits == 4 || fc_emb.bits == 8));
    const bool hid_q8 = (q8tmp && nh >= 1 && nh <= 16 && (D & 255) == 0 && (fc_hid.bits == 4 || fc_hid.bits == 8));
    if (emb_q8 || hid_q8) {
        q4kfd::ConcurrentScope conc(s, emb_q8 && hid_q8);
        if (emb_q8) gpu::quant_q8(en, q8x, n, D, false, s);
        if (hid_q8) gpu::quant_q8(HN, q8tmp, nh, D, false, s);
    }
    {
        const bool fc_conc = (emb_q8 || (fc_emb.bits != 4 && fc_emb.bits != 8)) &&
                             (hid_q8 || nh > 16 || (fc_hid.bits != 4 && fc_hid.bits != 8));
        q4kfd::ConcurrentScope conc(s, fc_conc);
        gemv_mtp(fc_emb, D, D, en, n, e2, s, emb_q8 ? q8x : (fc_conc ? nullptr : q8tmp), emb_q8);
        gemv_mtp(fc_hid, D, D, HN, nh, H2, s, hid_q8 ? q8tmp : nullptr, hid_q8);
    }
    sec("embed_fc_emb");
    add_bcast_kernel<<<dim3((HD + 255) / 256, n), 256, 0, s>>>(H2, e2, c.hc, D, Rm);
    // attention half
    sec("fc_hid");
    hc_read(ahc, Rm, n, true, x);
    sec("hc_attn");
    {
        const bool qkv_q8 = q8tmp && n >= 1 && n <= 16 && (D & 255) == 0 &&
                            (wq.bits == 4 || wq.bits == 8) && (wk.bits == 4 || wk.bits == 8) &&
                            (wv.bits == 4 || wv.bits == 8) && (w_ix.bits == 4 || w_ix.bits == 8);
        if (qkv_q8) gpu::quant_q8(x, q8tmp, n, D, false, s);
        const bool qkv_conc = qkv_q8 || ((wq.bits != 4 && wq.bits != 8) && (wk.bits != 4 && wk.bits != 8) &&
                                         (wv.bits != 4 && wv.bits != 8) && (w_ix.bits != 4 && w_ix.bits != 8));
        q4kfd::ConcurrentScope conc(s, qkv_conc);
        gemv_mtp(wq, 2 * c.q_dim(), D, x, n, pq, s, qkv_q8 ? q8tmp : (qkv_conc ? nullptr : q8tmp), qkv_q8);
        gemv_mtp(wk, c.kv_dim(), D, x, n, pk, s, qkv_q8 ? q8tmp : (qkv_conc ? nullptr : q8tmp), qkv_q8);
        gemv_mtp(wv, c.kv_dim(), D, x, n, pv, s, qkv_q8 ? q8tmp : (qkv_conc ? nullptr : q8tmp), qkv_q8);
        gemv_mtp(w_ix, as.ix_width(), D, x, n, pix, s, qkv_q8 ? q8tmp : (qkv_conc ? nullptr : q8tmp), qkv_q8);
    }
    sec("qkv_gemv");
    if (mode == 0) {
        if (!attn_run(as, aw, ast, asc, pq, pk, pv, pix, n, pos0, po, s, err, aopt, nullptr)) return false;
    } else if (mode == 3) {
        if (!attn_window_tree_dev(as, aw, ast, asc, win, vb, n, d_anc_in, pq, pk, pv, pix, po, s, err, d_kv_slot_in, false)) return false;
    } else {
        if (!attn_window_dev(as, aw, ast, asc, win, vb, n, pq, pk, pv, pix, po, s, err)) return false;
        if (mode == 2 && !attn_window_commit_dev(as, aw, ast, win, vb, n, keep_dev, s, err)) return false;
    }
    sec("attn_run");
    gemv_mtp(wo, D, c.q_dim(), po, n, y, s, q8tmp);
    gpu::hc_inject(Rm, y, raw, n, c.hc, D, s);
    // MoE half
    sec("o_inject");
    hc_read(mhc, Rm, n, true, x);
    sec("hc_mlp");
    {
        const bool rsh_q8 = q8tmp && n >= 1 && n <= 16 && (D & 255) == 0 &&
                            (router.bits == 4 || router.bits == 8) && (sh_g.bits == 4 || sh_g.bits == 8) &&
                            (sh_u.bits == 4 || sh_u.bits == 8);
        if (rsh_q8) gpu::quant_q8(x, q8tmp, n, D, false, s);
        const bool rsh_conc = rsh_q8 || ((router.bits != 4 && router.bits != 8) && (sh_g.bits != 4 && sh_g.bits != 8) &&
                                         (sh_u.bits != 4 && sh_u.bits != 8));
        q4kfd::ConcurrentScope conc(s, rsh_conc);
        gemv_mtp(router, c.n_exp, D, x, n, rlog, s, rsh_q8 ? q8tmp : (rsh_conc ? nullptr : q8tmp), rsh_q8);
        gemv_mtp(sh_g, c.I_shared, D, x, n, shg, s, rsh_q8 ? q8tmp : (rsh_conc ? nullptr : q8tmp), rsh_q8);
        gemv_mtp(sh_u, c.I_shared, D, x, n, shu, s, rsh_q8 ? q8tmp : (rsh_conc ? nullptr : q8tmp), rsh_q8);
        L::gemv_f32(sh_gate, 1, D, x, n, sg, s);
        L::fwht128(x, xr, n, D, s);
    }
    {
        q4kfd::ConcurrentScope conc(s);
        gpu::route_topk(rlog, n, c.n_exp, c.top_k, c.norm_topk, ridx, rw, s);
        swiglu_kernel<<<(n * c.I_shared + 255) / 256, 256, 0, s>>>(shg, shu, n * c.I_shared, sha);
    }
    const bool mask_dead = (keep_dev != nullptr && n >= 2 && have_gw);
    const bool shd_q8 = q8tmp && n >= 1 && n <= 16 && (c.I_shared & 255) == 0 && (sh_d.bits == 4 || sh_d.bits == 8);
    if (mask_dead || shd_q8) {
        q4kfd::ConcurrentScope conc(s, mask_dead && shd_q8);
        if (mask_dead) mask_dead_ridx_kernel<<<1, 128, 0, s>>>(ridx, keep_dev, n, c.top_k);
        if (shd_q8) gpu::quant_q8(sha, q8tmp, n, c.I_shared, false, s);
    }
    const bool pre_xr_q8 = (q8_max > 0 && n <= q8_max);
    {
        const bool shd_conc = pre_xr_q8 && (shd_q8 || (sh_d.bits != 4 && sh_d.bits != 8));
        q4kfd::ConcurrentScope conc(s, shd_conc);
        gemv_mtp(sh_d, D, c.I_shared, sha, n, shy, s, shd_q8 ? q8tmp : (shd_conc ? nullptr : q8tmp), shd_q8);
        if (pre_xr_q8) gpu::quant_q8(xr, q8x, n, D, false, s);
    }
    sec("router_shared");
    moe_routed(n, pre_xr_q8);
    sec("moe_routed");
    gpu::moe_merge(ye, rw, shy, sg, n, c.top_k, D, y, s);
    gpu::hc_inject(Rm, y, raw, n, c.hc, D, s);
    sec("merge_inject");
    gpu::select_row(Rm, keep_dev, n, HD, Rsel, s);
    if (d_tok_out) {
        // final hyper-connection mixer + the target's lm_head on the selected row
        hc_read(fhc, Rsel, 1, false, x);
        L::fwht128(x, xlast, 1, D, s);
        if (use_screen && screen_rows > 0) {
            gemv_dense(screen, xlast, 1, lg, screen_rows, s);
            gpu::argmax_rows_q4(lg, 1, screen_rows, d_screen_idx, 2048, s);
            gather_token_kernel<<<1, 32, 0, s>>>(d_screen_ids, d_screen_idx, d_tok_out);
        } else if (use_adaptive && d_head_ids && adaptive_rows > 0 && use_adaptive_q4 && av_head_q4 && av_head_sc && q8tmp) {
            // Contiguous in-place Q4_G64 adaptive draft head shadow (-48% DRAM BW/step, zero indirect row gathers)
            gpu::quant_q8(xlast, q8tmp, 1, tgt->head.cols, false, s);
            mtp_q4head::launch_q4head_gemv_q8(av_head_q4, av_head_sc, adaptive_rows, tgt->head.cols, q8tmp, 1, lg, s);
            gpu::argmax_rows_q4(lg, 1, adaptive_rows, d_head_idx, 2048, s);
            gather_token_kernel<<<1, 32, 0, s>>>(d_head_ids, d_head_idx, d_tok_out);
        } else if (use_adaptive && d_head_ids && adaptive_rows > 0 && tgt->head.p &&
                   (tgt->head.code == 8 || tgt->head.code == ling32::kCodeS8KT16) && (tgt->head.cols & 255) == 0) {
            // Adaptive sparse-indexed S8_K / S8_K_T16 draft head directly on tgt->head (0 duplicate head weights, 0 graph recaptures)
            if (tgt->head.code == ling32::kCodeS8KT16) {
                gpu::gemv_s8t16_q8_idx_halo(tgt->head.p, d_head_ids, adaptive_rows, tgt->head.rows, tgt->head.cols, xlast, 1, lg, adaptive_rows, s, q8tmp);
            } else {
                gpu::gemv_s8f_q8_idx_halo(tgt->head.p, d_head_ids, adaptive_rows, tgt->head.cols, xlast, 1, lg, adaptive_rows, s, q8tmp);
            }
            gpu::argmax_rows_q4(lg, 1, adaptive_rows, d_head_idx, 2048, s);
            gather_token_kernel<<<1, 32, 0, s>>>(d_head_ids, d_head_idx, d_tok_out);
        } else if (head_rows > 0 && head_rows < c.V && tgt->head.qp && tgt->head.ep) {
            gpu::gemv_s8_split(tgt->head.qp, tgt->head.ep, head_rows, tgt->head.cols, xlast, 1, lg, head_rows, s);
            gpu::argmax_rows_q4(lg, 1, head_rows, d_tok_out, 2048, s);
        } else if (head_rows > 0 && head_rows < c.V && tgt->head.p &&
                   (tgt->head.code == 8 || (tgt->head.code == ling32::kCodeS8KT16 && (head_rows & 15) == 0)) &&
                   (tgt->head.cols & 255) == 0) {
            // draft head over the first head_rows token ids straight from S8_K or S8_K_T16
            if (tgt->head.code == ling32::kCodeS8KT16) {
                if (g_halo_dense_q8 && q8tmp) {
                    L::quant_q8(xlast, q8tmp, 1, tgt->head.cols, false, s);
                    gpu::gemv_s8t16_q8_pre_halo(tgt->head.p, head_rows, tgt->head.cols, q8tmp, 1, lg, head_rows, s, tgt->head.rows);
                } else {
                    gpu::gemv_s8t16_f32(tgt->head.p, head_rows, tgt->head.cols, xlast, 1, lg, head_rows, s, tgt->head.rows);
                }
            } else if (g_halo_dense_q8 && d_s8f_on() && q8tmp) {
                L::quant_q8(xlast, q8tmp, 1, tgt->head.cols, false, s);
                gpu::gemv_s8f_q8_pre_halo(tgt->head.p, head_rows, tgt->head.cols, q8tmp, 1, lg, head_rows, s);
            } else {
                gpu::gemv_s8f(tgt->head.p, head_rows, tgt->head.cols, xlast, 1, lg, head_rows, s);
            }
            gpu::argmax_rows_q4(lg, 1, head_rows, d_tok_out, 2048, s);
        } else {
            gemv_dense(tgt->head, xlast, 1, lg, c.V, s);
            gpu::argmax_rows_q4(lg, 1, c.V, d_tok_out, 2048, s);
        }
    }
    return true;
}

void Q4Mtp::Impl::head_top4(int b, const float* R_rows, gpu::MtpDraftTop4Dev* out_top4, cudaStream_t st) {
    const int D = c.D;
    hc_read(fhc, R_rows, b, false, x);
    L::fwht128(x, xlast, b, D, st);
    auto run_head_mat = [&](const auto& mat_fn, int Vh, const int* map_ids, bool mask_nul) {
        if (static_cast<int64_t>(b) * Vh <= lg_cap) {
            mat_fn(xlast, b, lg);
            gpu::mtp_top4_prob_entropy(lg, map_ids, b, Vh, out_top4, st, mask_nul);
        } else {
            for (int r = 0; r < b; ++r) {
                mat_fn(xlast + static_cast<size_t>(r) * D, 1, lg);
                gpu::mtp_top4_prob_entropy(lg, map_ids, 1, Vh, out_top4 + r, st, mask_nul);
            }
        }
    };
    if (use_screen && screen_rows > 0) {
        run_head_mat([&](const float* xin, int nb, float* out) { gemv_dense(screen, xin, nb, out, screen_rows, st); }, screen_rows, d_screen_ids, true);
    } else if (use_adaptive && d_head_ids && adaptive_rows > 0 && use_adaptive_q4 && av_head_q4 && av_head_sc && q8tmp) {
        run_head_mat([&](const float* xin, int nb, float* out) {
            gpu::quant_q8(xin, q8tmp, nb, tgt->head.cols, false, st);
            mtp_q4head::launch_q4head_gemv_q8(av_head_q4, av_head_sc, adaptive_rows, tgt->head.cols, q8tmp, nb, out, st);
        }, adaptive_rows, d_head_ids, false);
    } else if (use_adaptive && d_head_ids && adaptive_rows > 0 && tgt->head.p &&
               (tgt->head.code == 8 || tgt->head.code == ling32::kCodeS8KT16) && (tgt->head.cols & 255) == 0) {
        if (tgt->head.code == ling32::kCodeS8KT16) {
            run_head_mat([&](const float* xin, int nb, float* out) {
                gpu::gemv_s8t16_q8_idx_halo(tgt->head.p, d_head_ids, adaptive_rows, tgt->head.rows, tgt->head.cols, xin, nb, out, adaptive_rows, st, q8tmp);
            }, adaptive_rows, d_head_ids, false);
        } else {
            run_head_mat([&](const float* xin, int nb, float* out) {
                gpu::gemv_s8f_q8_idx_halo(tgt->head.p, d_head_ids, adaptive_rows, tgt->head.cols, xin, nb, out, adaptive_rows, st, q8tmp);
            }, adaptive_rows, d_head_ids, false);
        }
    } else if (head_rows > 0 && head_rows < c.V && tgt->head.qp && tgt->head.ep) {
        run_head_mat([&](const float* xin, int nb, float* out) { gpu::gemv_s8_split(tgt->head.qp, tgt->head.ep, head_rows, tgt->head.cols, xin, nb, out, head_rows, st); }, head_rows, nullptr, false);
    } else if (head_rows > 0 && head_rows < c.V && tgt->head.p &&
               (tgt->head.code == 8 || (tgt->head.code == ling32::kCodeS8KT16 && (head_rows & 15) == 0)) &&
               (tgt->head.cols & 255) == 0) {
        if (tgt->head.code == ling32::kCodeS8KT16) {
            if (g_halo_dense_q8 && q8tmp) {
                run_head_mat([&](const float* xin, int nb, float* out) {
                    L::quant_q8(xin, q8tmp, nb, tgt->head.cols, false, st);
                    gpu::gemv_s8t16_q8_pre_halo(tgt->head.p, head_rows, tgt->head.cols, q8tmp, nb, out, head_rows, st, tgt->head.rows);
                }, head_rows, nullptr, false);
            } else {
                run_head_mat([&](const float* xin, int nb, float* out) { gpu::gemv_s8t16_f32(tgt->head.p, head_rows, tgt->head.cols, xin, nb, out, head_rows, st, tgt->head.rows); }, head_rows, nullptr, false);
            }
        } else if (g_halo_dense_q8 && d_s8f_on() && q8tmp) {
            run_head_mat([&](const float* xin, int nb, float* out) {
                L::quant_q8(xin, q8tmp, nb, tgt->head.cols, false, st);
                gpu::gemv_s8f_q8_pre_halo(tgt->head.p, head_rows, tgt->head.cols, q8tmp, nb, out, head_rows, st);
            }, head_rows, nullptr, false);
        } else {
            run_head_mat([&](const float* xin, int nb, float* out) { gpu::gemv_s8f(tgt->head.p, head_rows, tgt->head.cols, xin, nb, out, head_rows, st); }, head_rows, nullptr, false);
        }
    } else {
        run_head_mat([&](const float* xin, int nb, float* out) { gemv_dense(tgt->head, xin, nb, out, c.V, st); }, c.V, nullptr, false);
    }
}

bool Q4Mtp::step(const float* d_R, const int* toks, int n, int pos0, int* next_tok, std::string& err) {
    Impl& I = *p_;
    if (!I.arena) { err = "Q4Mtp::step before init"; return false; }
    if (n < 1) { err = "MTP step: n out of range"; return false; }
    if (pos0 < 0 || pos0 + n > I.max_ctx) { err = "MTP step: context full"; return false; }
    if (n > I.M) {
        const size_t hd = static_cast<size_t>(I.c.hcD());
        for (int off = 0; off < n; off += I.M) {
            const int nb = std::min(I.M, n - off);
            const bool last = (off + nb == n);
            if (!step(d_R + static_cast<size_t>(off) * hd, toks + off, nb, pos0 + off, last ? next_tok : nullptr, err))
                return false;
        }
        return true;
    }
    cudaStream_t s = I.s;
    auto tprev = std::chrono::steady_clock::now();
    auto sec = [&](const char* name) {
        if (!profile) return;
        cudaStreamSynchronize(s);
        const auto t = std::chrono::steady_clock::now();
        I.prof[name] += std::chrono::duration<double, std::milli>(t - tprev).count();
        tprev = std::chrono::steady_clock::now();
    };
    ++I.prof_calls;
    if (!cu_ok(cudaMemcpyAsync(I.d_ids, toks, n * sizeof(int), cudaMemcpyHostToDevice, s), "MTP ids H2D", err)) return false;
    if (!I.body(n, d_R, I.d_ids, 0, pos0, nullptr, next_tok ? I.d_arg : nullptr, sec, err)) return false;
    I.last_n = n;
    if (next_tok && !cu_ok(cudaMemcpyAsync(next_tok, I.d_arg, sizeof(int), cudaMemcpyDeviceToHost, s), "MTP argmax D2H", err)) return false;
    const bool okf = cu_ok(cudaStreamSynchronize(s), "MTP step", err);
    sec("head_sync");
    return okf;
}

// ------------------------------------------------------------------------------------------------ graph-based speculative cycle
bool Q4Mtp::Impl::apply_vocab_updates_gpu(const SlotUpdate* upd, int n, std::string& err) {
    if (!use_adaptive || !d_head_ids || !upd || n <= 0) return true;
    const size_t emb_rb = (emb_dev && tgt) ? static_cast<size_t>(c.D / 256) * sk_bytes(tgt->embed.code ? tgt->embed.code : 8) : 0;
    int max_b = kAvMaxBatch;
    if (emb_dev && emb_rb > 0) {
        const int lg_rows = static_cast<int>((static_cast<size_t>(lg_cap) * sizeof(float)) / emb_rb);
        if (lg_rows < max_b) max_b = std::max(1, lg_rows);
    }
    for (int off = 0; off < n; off += max_b) {
        const int cnt = std::min(max_b, n - off);
        std::memcpy(h_av_plan, upd + off, static_cast<size_t>(cnt) * sizeof(SlotUpdate));
        if (!cu_ok(cudaMemcpyAsync(d_av_upd, h_av_plan, static_cast<size_t>(cnt) * sizeof(SlotUpdate), cudaMemcpyHostToDevice, s), "av upd H2D", err))
            return false;
        {
            const bool sync_q4 = use_adaptive_q4 && av_head_q4 && av_head_sc && tgt && tgt->head.p;
            q4kfd::ConcurrentScope conc(s, sync_q4);
            k_av_update_meta<<<1, 256, 0, s>>>(d_av_upd, cnt, c.V, adaptive_rows, d_head_ids, d_emb_lut);
            if (sync_q4) {
                mtp_q4head::launch_sync_q4head_from_s8k(tgt->head.p, tgt->head.code, tgt->head.rows, tgt->head.cols,
                                                        d_av_upd, nullptr, cnt, adaptive_rows, av_head_q4, av_head_sc, s);
            }
        }
        if (emb_dev && emb_rb > 0 && h_av_emb_stage) {
            if (tgt->embed_disk.active()) {
                int toks_tmp[kAvMaxBatch];
                for (int i = 0; i < cnt; ++i) toks_tmp[i] = upd[off + i].new_tok;
                if (!tgt->embed_disk.gather_rows(toks_tmp, cnt, h_av_emb_stage, err)) return false;
            } else if (tgt->h_embed) {
                for (int i = 0; i < cnt; ++i) {
                    std::memcpy(h_av_emb_stage + static_cast<size_t>(i) * emb_rb,
                                tgt->h_embed + static_cast<size_t>(upd[off + i].new_tok) * emb_rb, emb_rb);
                }
            }
            uint8_t* d_stage = reinterpret_cast<uint8_t*>(lg);
            if (!cu_ok(cudaMemcpyAsync(d_stage, h_av_emb_stage, static_cast<size_t>(cnt) * emb_rb, cudaMemcpyHostToDevice, s), "av emb stage H2D", err))
                return false;
            k_av_scatter_emb_rows<<<static_cast<unsigned>(cnt), 256, 0, s>>>(d_stage, d_av_upd, cnt, adaptive_rows, emb_rb, emb_dev);
        }
        if (!cu_ok(cudaStreamSynchronize(s), "av update sync", err)) return false;
    }
    return true;
}

bool Q4Mtp::init_adaptive_vocab(int active_slots, const std::string& vocab_file, std::string& err) {
    Impl& I = *p_;
    if (!I.arena || !I.tgt) { err = "init_adaptive_vocab: MTP not initialized"; return false; }
    if (!I.tgt->head.p || (I.tgt->head.code != 8 && I.tgt->head.code != ling32::kCodeS8KT16) || (I.tgt->head.cols & 255) != 0) {
        err = "init_adaptive_vocab: target head must be file-form S8_K or S8_K_T16";
        return false;
    }
    const int max_m = std::min<int>(I.c.V, AdaptiveDraftVocab::kMaxActiveSlots);
    const int eff_m = std::clamp(active_slots > 0 ? active_slots : 16384, AdaptiveDraftVocab::kMinActiveSlots, max_m);
    const bool use_pool = I.from_pool && global_pool().active();
    auto salloc = [&](void** ptr, size_t bytes, ArenaKind kind, const char* tag) -> bool {
        if (use_pool) {
            void* p = global_pool().alloc(kind, bytes, 256, tag, err);
            if (!p) return false;
            *ptr = p;
            return true;
        }
        if (kind == ArenaKind::HostControl) return cu_ok(cudaMallocHost(ptr, bytes), tag, err);
        return cu_ok(cudaMalloc(ptr, bytes), tag, err);
    };
    auto sfree = [&](void* ptr, ArenaKind kind, bool from_pool_flag) {
        if (!ptr) return;
        if (from_pool_flag) { if (global_pool().active()) global_pool().free_slice(kind, ptr); }
        else if (kind == ArenaKind::HostControl) cudaFreeHost(ptr);
        else cudaFree(ptr);
    };

    // Release any previous adaptive vocab or eager emb_dev before allocating fixed slabs.
    I.av.destroy();
    if (I.av_slab) { sfree(I.av_slab, ArenaKind::HostControl, I.av_slab_from_pool); I.av_slab = nullptr; I.av_slab_from_pool = false; }
    if (I.d_head_ids) { sfree(I.d_head_ids, ArenaKind::DeviceMutable, I.d_head_ids_from_pool); I.d_head_ids = nullptr; I.d_head_ids_from_pool = false; }
    if (I.h_av_plan) { sfree(I.h_av_plan, ArenaKind::HostControl, I.av_stage_from_pool); I.h_av_plan = nullptr; }
    if (I.h_av_emb_stage) { sfree(I.h_av_emb_stage, ArenaKind::HostControl, I.av_stage_from_pool); I.h_av_emb_stage = nullptr; }
    if (I.d_av_upd) { sfree(I.d_av_upd, ArenaKind::DeviceMutable, I.av_stage_from_pool); I.d_av_upd = nullptr; }
    I.av_stage_from_pool = false;
    if (I.av_q4_slab) { sfree(I.av_q4_slab, ArenaKind::WeightsNonCoherent, I.av_q4_from_pool); I.av_q4_slab = nullptr; }
    I.av_head_q4 = nullptr;
    I.av_head_sc = nullptr;
    I.av_q4_bytes = 0;
    I.av_q4_from_pool = false;
    I.use_adaptive_q4 = false;
    I.adaptive_rows = 0;
    I.use_adaptive = false;

    AdaptiveVocabConfig cfg{};
    cfg.vocab_size = I.c.V;
    cfg.active_slots = eff_m;
    cfg.pinned_core_prefix = std::min(2048, eff_m / 4);
    cfg.aging_interval = 16384;
    cfg.min_promote_freq = 1;

    const size_t slab_b = AdaptiveDraftVocab::required_slab_bytes(cfg);
    if (use_pool) {
        I.av_slab = global_pool().alloc(ArenaKind::HostControl, slab_b, 64, "MTP AdaptiveVocab slab", err);
        if (!I.av_slab) return false;
        I.av_slab_from_pool = true;
    }
    int32_t specials[32] = {};
    const int n_spec = qwen4_default_special_pins(I.c.V, specials, 32);
    if (!I.av.init(cfg, I.av_slab, I.av_slab ? slab_b : 0, &err, specials, n_spec)) return false;

    bool loaded_file = false;
    if (!vocab_file.empty()) {
        int changed = 0;
        std::string lerr;
        if (I.av.load_ids_file(vocab_file.c_str(), nullptr, 0, &changed, &lerr)) {
            loaded_file = true;
        }
    }

    I.d_head_ids_from_pool = use_pool;
    if (!salloc(reinterpret_cast<void**>(&I.d_head_ids), static_cast<size_t>(eff_m) * sizeof(int32_t), ArenaKind::DeviceMutable, "MTP adaptive head_ids") ||
        !cu_ok(cudaMemcpy(I.d_head_ids, I.av.slot_to_tok(), static_cast<size_t>(eff_m) * sizeof(int32_t), cudaMemcpyHostToDevice), "MTP head_ids H2D", err))
        return false;

    // Top Win #1: In-place GPU-maintained Q4_G64 shadow draft head inside StaticPool::WeightsNonCoherent (1,088 B/row:
    // 25.50 MiB at 24K vs 49.12 MiB S8_K read/step -> -48% draft-head BW, contiguous coalesced reads; STRATA_HALO_Q4_MTP_HEAD_Q4=0 disables).
    const bool want_q4_head = (I.q8tmp != nullptr) && halo_q4_env_sub("STRATA_HALO_Q4_MTP_HEAD_Q4", true);
    if (want_q4_head) {
        const size_t q4_tot = mtp_q4head::q4_total_bytes(eff_m, I.tgt->head.cols);
        const bool pool_room_ok = !use_pool || (global_pool().remaining_bytes() >= q4_tot);
        if (pool_room_ok) {
            std::string qerr;
            void* qslab = nullptr;
            bool qok = false;
            if (use_pool) {
                qslab = global_pool().alloc(ArenaKind::WeightsNonCoherent, q4_tot, 256, "MTP adaptive Q4 head", qerr);
                qok = (qslab != nullptr);
            } else {
                qok = cu_ok(cudaMalloc(&qslab, q4_tot), "MTP adaptive Q4 head", qerr);
            }
            if (qok && qslab) {
                I.av_q4_slab = qslab;
                I.av_q4_from_pool = use_pool;
                I.av_q4_bytes = q4_tot;
                I.av_head_q4 = reinterpret_cast<uint32_t*>(qslab);
                I.av_head_sc = reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(qslab) + mtp_q4head::q4_data_bytes(eff_m, I.tgt->head.cols));
                I.use_adaptive_q4 = true;
                mtp_q4head::launch_sync_q4head_from_s8k(I.tgt->head.p, I.tgt->head.code, I.tgt->head.rows, I.tgt->head.cols,
                                                        nullptr, I.d_head_ids, eff_m, eff_m, I.av_head_q4, I.av_head_sc, I.s);
                if (!cu_ok(cudaStreamSynchronize(I.s), "MTP adaptive Q4 head init sync", err)) return false;
            } else {
                std::fprintf(stderr, "MTP adaptive Q4 head alloc skipped (%s); falling back to indexed S8_K\n", qerr.c_str());
            }
        } else {
            std::fprintf(stderr, "MTP adaptive Q4 head skipped (pool remaining < %.2f MiB); falling back to indexed S8_K\n",
                         q4_tot / 1048576.0);
        }
    }

    I.av_stage_from_pool = use_pool;
    if (!salloc(reinterpret_cast<void**>(&I.h_av_plan), static_cast<size_t>(Impl::kAvMaxPlan) * sizeof(SlotUpdate), ArenaKind::HostControl, "MTP av plan") ||
        !salloc(reinterpret_cast<void**>(&I.d_av_upd), static_cast<size_t>(Impl::kAvMaxBatch) * sizeof(SlotUpdate), ArenaKind::DeviceMutable, "MTP av upd"))
        return false;

    const bool rebuild_emb = !I.tgt->embed.p && (I.tgt->embed_disk.active() || I.tgt->h_embed != nullptr);
    const size_t emb_rb = rebuild_emb ? static_cast<size_t>(I.c.D / 256) * sk_bytes(I.tgt->embed.code ? I.tgt->embed.code : 8) : 0;
    if (rebuild_emb) {
        if (I.emb_dev) { sfree(I.emb_dev, ArenaKind::DeviceMutable, I.from_pool); I.emb_dev = nullptr; }
        if (I.d_emb_lut) { sfree(I.d_emb_lut, ArenaKind::DeviceMutable, I.emb_lut_from_pool); I.d_emb_lut = nullptr; I.emb_lut_from_pool = false; }
        I.emb_rows = 0;

        I.emb_lut_from_pool = use_pool;
        // Allocate +1 zero sentinel row at index `eff_m` so any residual OOV token embeds as exact 0.0 instead of slot 0 ("!").
        if (!salloc(reinterpret_cast<void**>(&I.h_av_emb_stage), static_cast<size_t>(Impl::kAvMaxBatch) * emb_rb, ArenaKind::HostControl, "MTP av emb stage") ||
            !salloc(reinterpret_cast<void**>(&I.emb_dev), static_cast<size_t>(eff_m + 1) * emb_rb, ArenaKind::DeviceMutable, "MTP adaptive emb") ||
            !cu_ok(cudaMemset(I.emb_dev + static_cast<size_t>(eff_m) * emb_rb, 0, emb_rb), "MTP adaptive emb OOV zero row", err) ||
            !salloc(reinterpret_cast<void**>(&I.d_emb_lut), static_cast<size_t>(I.c.V) * sizeof(int32_t), ArenaKind::DeviceMutable, "MTP adaptive emb LUT") ||
            !cu_ok(cudaMemcpy(I.d_emb_lut, I.av.tok_to_slot(), static_cast<size_t>(I.c.V) * sizeof(int32_t), cudaMemcpyHostToDevice), "MTP adaptive LUT H2D", err))
            return false;

        const int32_t* s2t = I.av.slot_to_tok();
        if (I.tgt->h_embed) {
            for (int r0 = 0; r0 < eff_m; r0 += Impl::kAvMaxBatch) {
                const int cnt = std::min(Impl::kAvMaxBatch, eff_m - r0);
                for (int i = 0; i < cnt; ++i) {
                    std::memcpy(I.h_av_emb_stage + static_cast<size_t>(i) * emb_rb,
                                I.tgt->h_embed + static_cast<size_t>(s2t[r0 + i]) * emb_rb, emb_rb);
                }
                if (!cu_ok(cudaMemcpy(I.emb_dev + static_cast<size_t>(r0) * emb_rb, I.h_av_emb_stage,
                                      static_cast<size_t>(cnt) * emb_rb, cudaMemcpyHostToDevice), "MTP adaptive emb H2D", err))
                    return false;
            }
        } else if (!loaded_file) {
            // Contiguous fast path: [0..prefix), specials [prefix..pinned), contiguous [prefix..prefix+unpinned).
            constexpr int kChunk = 2048;
            std::vector<uint8_t> hbuf(static_cast<size_t>(std::min(eff_m, kChunk)) * emb_rb);
            int s0 = 0;
            while (s0 < eff_m) {
                int s1 = s0 + 1;
                while (s1 < eff_m && s1 - s0 < kChunk && s2t[s1] == s2t[s1 - 1] + 1) ++s1;
                const int cnt = s1 - s0;
                if (cnt >= 4) {
                    if (!I.tgt->embed_disk.read_contiguous(s2t[s0], cnt, hbuf.data(), err)) return false;
                    if (!cu_ok(cudaMemcpy(I.emb_dev + static_cast<size_t>(s0) * emb_rb, hbuf.data(),
                                          static_cast<size_t>(cnt) * emb_rb, cudaMemcpyHostToDevice), "MTP adaptive emb H2D", err))
                        return false;
                    s0 = s1;
                } else {
                    const int gcnt = std::min(Impl::kAvMaxBatch, eff_m - s0);
                    int g_end = s0;
                    int toks_tmp[Impl::kAvMaxBatch];
                    while (g_end < s0 + gcnt) {
                        if (g_end > s0 && g_end + 3 < eff_m &&
                            s2t[g_end + 1] == s2t[g_end] + 1 && s2t[g_end + 2] == s2t[g_end] + 2 && s2t[g_end + 3] == s2t[g_end] + 3)
                            break;
                        toks_tmp[g_end - s0] = s2t[g_end];
                        ++g_end;
                    }
                    const int gn = g_end - s0;
                    if (!I.tgt->embed_disk.gather_rows(toks_tmp, gn, I.h_av_emb_stage, err)) return false;
                    if (!cu_ok(cudaMemcpy(I.emb_dev + static_cast<size_t>(s0) * emb_rb, I.h_av_emb_stage,
                                          static_cast<size_t>(gn) * emb_rb, cudaMemcpyHostToDevice), "MTP adaptive emb H2D", err))
                        return false;
                    s0 = g_end;
                }
            }
        } else {
            // Snapshot loaded with arbitrary token IDs across [0, V): sweep in 4K sequential chunks skipping empty spans.
            const int32_t* t2s = I.av.tok_to_slot();
            std::vector<uint8_t> h_emb(static_cast<size_t>(eff_m) * emb_rb, 0);
            constexpr int kChunk = 4096;
            std::vector<uint8_t> tmp(static_cast<size_t>(kChunk) * emb_rb);
            for (int r0 = 0; r0 < I.c.V; r0 += kChunk) {
                const int cnt = std::min(kChunk, I.c.V - r0);
                bool any = false;
                for (int j = 0; j < cnt; ++j) { if (t2s[r0 + j] >= 0) { any = true; break; } }
                if (!any) continue;
                if (!I.tgt->embed_disk.read_contiguous(r0, cnt, tmp.data(), err)) return false;
                for (int j = 0; j < cnt; ++j) {
                    const int slot = t2s[r0 + j];
                    if (slot >= 0 && slot < eff_m) {
                        std::memcpy(h_emb.data() + static_cast<size_t>(slot) * emb_rb,
                                    tmp.data() + static_cast<size_t>(j) * emb_rb, emb_rb);
                    }
                }
            }
            if (!cu_ok(cudaMemcpy(I.emb_dev, h_emb.data(), h_emb.size(), cudaMemcpyHostToDevice), "MTP adaptive emb H2D", err))
                return false;
        }
        I.emb_rows = eff_m;
    }

    I.adaptive_rows = eff_m;
    I.use_adaptive = true;
    I.head_rows = eff_m;
    I.destroy_graphs();
    if (I.halo) {
        if (I.use_adaptive_q4) {
            std::printf("MTP adaptive vocab: %d active Q4_G64 rows (%.2f MiB shadow in Weights, %.2f MiB head BW/step%s%s)\n",
                        eff_m, I.av_q4_bytes / 1048576.0, I.av_q4_bytes / 1048576.0,
                        rebuild_emb ? ", adaptive emb matched" : "",
                        loaded_file ? ", restored snapshot" : "");
        } else {
            std::printf("MTP adaptive vocab: %d active S8_K rows (0 MiB head copy, %.2f MiB head BW/step%s%s)\n",
                        eff_m, (static_cast<double>(eff_m) * (I.c.D / 256) * sk_bytes(8)) / 1048576.0,
                        rebuild_emb ? ", adaptive emb matched" : "",
                        loaded_file ? ", restored snapshot" : "");
        }
    }
    return true;
}

bool Q4Mtp::using_adaptive_vocab() const { return p_ && p_->use_adaptive && p_->d_head_ids != nullptr; }
bool Q4Mtp::using_q4_adaptive_head() const {
    return p_ && p_->use_adaptive && p_->use_adaptive_q4 && p_->av_head_q4 != nullptr && p_->av_head_sc != nullptr;
}
int Q4Mtp::adaptive_vocab_rows() const { return p_ ? p_->adaptive_rows : 0; }
int Q4Mtp::trunk_bits() const { return p_ ? p_->mtp_bits : 32; }
const int32_t* Q4Mtp::adaptive_vocab_ids_dev() const { return (p_ && p_->use_adaptive) ? p_->d_head_ids : nullptr; }

void Q4Mtp::observe_vocab_tokens(const int* ids, int n) {
    if (!p_ || !p_->use_adaptive || !ids || n <= 0) return;
    p_->av.observe_tokens(ids, n);
}

bool Q4Mtp::is_vocab_token_active(int id) const {
    return p_ && p_->use_adaptive && p_->av.is_active(id);
}

bool Q4Mtp::warm_seed_vocab(const int* ids, int n, int extra_tok, int max_evict, std::string& err) {
    Impl& I = *p_;
    if (!I.use_adaptive || !I.h_av_plan || max_evict <= 0) return true;
    const int cap = std::min(max_evict, Impl::kAvMaxPlan);
    int n_upd = (ids && n > 0) ? I.av.plan_promotions(ids, n, cap, I.h_av_plan, /*apply=*/true) : 0;
    if (extra_tok >= 0 && extra_tok < I.c.V && n_upd < cap && !I.av.is_active(extra_tok)) {
        const int32_t et = extra_tok;
        n_upd += I.av.plan_promotions(&et, 1, cap - n_upd, I.h_av_plan + n_upd, /*apply=*/true);
    }
    if (n_upd <= 0) return true;
    // Copy planned updates onto stack/temp before apply_vocab_updates_gpu reuses h_av_plan as pinned H2D staging.
    SlotUpdate planned[Impl::kAvMaxPlan];
    std::memcpy(planned, I.h_av_plan, static_cast<size_t>(n_upd) * sizeof(SlotUpdate));
    return I.apply_vocab_updates_gpu(planned, n_upd, err);
}

bool Q4Mtp::refresh_vocab_idle(int max_evict, std::string& err) {
    Impl& I = *p_;
    if (!I.use_adaptive || !I.h_av_plan || max_evict <= 0) return true;
    const int cap = std::min(max_evict, Impl::kAvMaxPlan);
    const int n_upd = I.av.plan_idle_refresh(cap, I.h_av_plan, /*apply=*/true);
    if (n_upd <= 0) return true;
    SlotUpdate planned[Impl::kAvMaxPlan];
    std::memcpy(planned, I.h_av_plan, static_cast<size_t>(n_upd) * sizeof(SlotUpdate));
    return I.apply_vocab_updates_gpu(planned, n_upd, err);
}

bool Q4Mtp::save_vocab_file(const std::string& path, std::string& err) const {
    if (!p_ || !p_->use_adaptive || path.empty()) return true;
    return p_->av.save_ids_file(path.c_str(), &err);
}

bool Q4Mtp::maybe_save_vocab_file(const std::string& path, bool on_exit, std::string& err) const {
    if (!p_ || !p_->use_adaptive || path.empty()) return true;
    return p_->av.maybe_save_ema_file(path.c_str(), on_exit, &err);
}

void Q4Mtp::on_slot_reset() {
    if (!p_) return;
    reset();
    p_->last_graph_was_cold = false;
    if (p_->use_adaptive) p_->av.on_slot_reset();
}

bool Q4Mtp::last_graph_was_cold() const {
    return p_ && p_->last_graph_was_cold;
}

void Q4Mtp::set_head_rows(int n) {
    if (p_->head_rows != n) {
        p_->head_rows = n;
        p_->destroy_graphs();
    }
}

bool Q4Mtp::load_screen(const Q4File& f, std::string& err) {
    Impl& I = *p_;
    const TensorInfo* ti = f.man().find2("top64k_screen_ids_i32");
    const TensorInfo* th = f.man().find2("dfly_screen_head_s4k");
    if (!ti || !th) { err = "the target file has no Section 2 screen head (top64k_screen_ids_i32 / dfly_screen_head_s4k)"; return false; }
    const int full_rows = static_cast<int>(ti->bytes / 4);
    const size_t row_bytes = static_cast<size_t>(I.c.D / 256) * sk_bytes(4);
    if (static_cast<uint64_t>(full_rows) * row_bytes != th->bytes) { err = "screen head: byte count does not match [rows, D] S4_K"; return false; }
    int rows = full_rows;
    if (I.halo) {
        // STRATA_HALO_Q4: slice top-K rows (default 16384 = 16.75 MiB inside 32 MB MALL; 0 or 65536 = full 64K)
        const int cap_rows = halo_q4_env_sub_int("STRATA_HALO_Q4_SCREEN_ROWS", 16384);
        if (cap_rows > 0 && cap_rows < rows) rows = cap_rows;
    }
    const size_t id_bytes = static_cast<size_t>(rows) * 4;
    const size_t head_bytes = static_cast<size_t>(rows) * row_bytes;
    if (ti->bytes < id_bytes || th->bytes < head_bytes) { err = "screen head: truncated tensor"; return false; }
    // T4: read ONLY the sliced top-`rows` bytes instead of the full 64K (67 MiB) screen tensor (-50.25 MiB peak host spike at 16K).
    std::vector<uint8_t> raw_ids(id_bytes), raw_head(head_bytes);
    const uint64_t sec2_off = f.section_offset(2);
    if (!f.reader().read_at(sec2_off + ti->off, raw_ids.data(), id_bytes, err)) return false;
    if (!f.reader().read_at(sec2_off + th->off, raw_head.data(), head_bytes, err)) return false;

    // If embed_tokens lives on disk or host (not full GPU), rebuild I.emb_dev with the frequency-sorted top-`rows` tokens
    // + a full-vocab device LUT so token IDs >= 32768 get real embeddings instead of clamping to token 0 (and shrink emb_dev 65.5 -> 32.75 MiB).
    const bool rebuild_emb = (I.tgt != nullptr) && !I.tgt->embed.p && (I.tgt->embed_disk.active() || I.tgt->h_embed != nullptr);
    const size_t emb_rb = rebuild_emb ? static_cast<size_t>(I.c.D / 256) * sk_bytes(I.tgt->embed.code ? I.tgt->embed.code : 8) : 0;
    std::vector<int32_t> h_lut;
    std::vector<uint8_t> h_emb;
    if (rebuild_emb) {
        const int V = I.c.V;
        h_lut.assign(static_cast<size_t>(V), -1);
        const int32_t* sids = reinterpret_cast<const int32_t*>(raw_ids.data());
        int min_tok = V, max_tok = -1;
        for (int i = 0; i < rows; ++i) {
            const int tok = sids[i];
            if (tok >= 0 && tok < V) {
                if (h_lut[tok] < 0) h_lut[tok] = i;
                if (tok < min_tok) min_tok = tok;
                if (tok > max_tok) max_tok = tok;
            }
        }
        // Allocate +1 zero sentinel row at index `rows` so any OOV token embeds as exact 0.0 instead of slot 0.
        h_emb.assign(static_cast<size_t>(rows + 1) * emb_rb, 0);
        if (min_tok <= max_tok) {
            if (I.tgt->embed_disk.active()) {
                constexpr int kChunk = 4096;
                std::vector<uint8_t> tmp(static_cast<size_t>(kChunk) * emb_rb);
                for (int r0 = min_tok; r0 <= max_tok; r0 += kChunk) {
                    const int cnt = std::min(kChunk, max_tok + 1 - r0);
                    bool any = false;
                    for (int j = 0; j < cnt; ++j) {
                        if (h_lut[r0 + j] >= 0) { any = true; break; }
                    }
                    if (!any) continue;
                    if (!I.tgt->embed_disk.read_contiguous(r0, cnt, tmp.data(), err)) return false;
                    for (int i = 0; i < rows; ++i) {
                        const int tok = sids[i];
                        if (tok >= r0 && tok < r0 + cnt) {
                            std::memcpy(h_emb.data() + static_cast<size_t>(i) * emb_rb,
                                        tmp.data() + static_cast<size_t>(tok - r0) * emb_rb, emb_rb);
                        }
                    }
                }
            } else {
                for (int i = 0; i < rows; ++i) {
                    const int tok = sids[i];
                    if (tok >= 0 && tok < V) {
                        std::memcpy(h_emb.data() + static_cast<size_t>(i) * emb_rb,
                                    I.tgt->h_embed + static_cast<size_t>(tok) * emb_rb, emb_rb);
                    }
                }
            }
        }
    }

    const bool use_pool = I.from_pool && global_pool().active();
    auto salloc = [&](void** ptr, size_t bytes, ArenaKind kind, const char* tag) -> bool {
        if (use_pool) {
            void* p = global_pool().alloc(kind, bytes, 256, tag, err);
            if (!p) return false;
            *ptr = p;
            return true;
        }
        return cu_ok(cudaMalloc(ptr, bytes), tag, err);
    };
    auto sfree = [&](void* ptr, ArenaKind kind, bool from_pool_flag) {
        if (!ptr) return;
        if (from_pool_flag) { if (global_pool().active()) global_pool().free_slice(kind, ptr); }
        else cudaFree(ptr);
    };
    // Free previous screen / naive emb_dev BEFORE allocating the smaller screen + freq-sorted emb_dev (zero peak RAM spike).
    if (I.screen_buf) { sfree(I.screen_buf, ArenaKind::DeviceMutable, I.screen_from_pool); I.screen_buf = nullptr; }
    if (I.d_screen_ids) { sfree(I.d_screen_ids, ArenaKind::DeviceMutable, I.screen_from_pool); I.d_screen_ids = nullptr; }
    if (I.d_screen_idx) { sfree(I.d_screen_idx, ArenaKind::Scratch, I.screen_from_pool); I.d_screen_idx = nullptr; }
    if (rebuild_emb) {
        if (I.emb_dev) { sfree(I.emb_dev, ArenaKind::DeviceMutable, I.from_pool); I.emb_dev = nullptr; }
        if (I.d_emb_lut) { sfree(I.d_emb_lut, ArenaKind::DeviceMutable, I.emb_lut_from_pool); I.d_emb_lut = nullptr; I.emb_lut_from_pool = false; }
        I.emb_rows = 0;
    }

    I.screen_from_pool = use_pool;
    if (!salloc(reinterpret_cast<void**>(&I.d_screen_ids), id_bytes, ArenaKind::DeviceMutable, "screen ids") ||
        !cu_ok(cudaMemcpy(I.d_screen_ids, raw_ids.data(), id_bytes, cudaMemcpyHostToDevice), "screen ids H2D", err) ||
        !salloc(reinterpret_cast<void**>(&I.d_screen_idx), 8, ArenaKind::Scratch, "screen idx"))
        return false;
    if (!salloc(&I.screen_buf, head_bytes, ArenaKind::DeviceMutable, "screen head") ||
        !cu_ok(cudaMemcpy(I.screen_buf, raw_head.data(), head_bytes, cudaMemcpyHostToDevice), "screen head H2D", err))
        return false;
    if (rebuild_emb) {
        I.emb_lut_from_pool = use_pool;
        if (!salloc(reinterpret_cast<void**>(&I.emb_dev), h_emb.size(), ArenaKind::DeviceMutable, "MTP freq-sorted emb") ||
            !cu_ok(cudaMemcpy(I.emb_dev, h_emb.data(), h_emb.size(), cudaMemcpyHostToDevice), "MTP freq-sorted emb H2D", err) ||
            !salloc(reinterpret_cast<void**>(&I.d_emb_lut), h_lut.size() * sizeof(int32_t), ArenaKind::DeviceMutable, "MTP emb LUT") ||
            !cu_ok(cudaMemcpy(I.d_emb_lut, h_lut.data(), h_lut.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "MTP emb LUT H2D", err))
            return false;
        I.emb_rows = rows;
    }
    I.screen.p = static_cast<const uint8_t*>(I.screen_buf);
    I.screen.code = 4;
    I.screen.rows = rows;
    I.screen.cols = I.c.D;
    I.screen_rows = rows;
    I.use_screen = true;
    I.destroy_graphs();
    if (I.halo) {
        if (rebuild_emb)
            std::printf("MTP screen head: %d / %d rows S4_K (%.2f MiB), freq-sorted emb %d rows (%.2f MiB)\n",
                        rows, full_rows, head_bytes / 1048576.0, rows, h_emb.size() / 1048576.0);
        else
            std::printf("MTP screen head: %d / %d rows S4_K (%.2f MiB)\n", rows, full_rows, head_bytes / 1048576.0);
    }
    return true;
}

template <class BodyFn>
bool Q4Mtp::Impl::run_graph(cudaGraphExec_t& ge, int& state, BodyFn&& body_fn, std::string& err, bool capture_only) {
    const bool kfd_direct_cap = (q4_kfd_replay_available() != 0);
    if (capture_only) {
        if (!use_graphs || state == 2) return true;
        if (!cu_ok(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "MTP graph begin", err)) return false;
        const bool bok = body_fn(s);
        cudaGraph_t g = nullptr;
        cudaError_t e = cudaStreamEndCapture(s, &g);
        if (!bok || e != cudaSuccess) { if (g) cudaGraphDestroy(g); if (e != cudaSuccess) err = std::string("MTP graph end: ") + cudaGetErrorString(e); return false; }
        e = cudaGraphInstantiate(&ge, g, 0);
        cudaGraphDestroy(g);
        if (e != cudaSuccess) { err = std::string("MTP graph instantiate: ") + cudaGetErrorString(e); return false; }
        state = 2;
        return true;
    }
    if (!use_graphs || (!kfd_direct_cap && state == 0)) {   // first call on non-KFD: eagerly (kernel warm-up)
        last_graph_was_cold = true;
        const bool ok = body_fn(s);
        if (ok && use_graphs) state = 1;
        return ok;
    }
    if (state != 2) {
        last_graph_was_cold = true;
        if (!cu_ok(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "MTP graph begin", err)) return false;
        const bool bok = body_fn(s);
        cudaGraph_t g = nullptr;
        cudaError_t e = cudaStreamEndCapture(s, &g);
        if (!bok || e != cudaSuccess) { if (g) cudaGraphDestroy(g); if (e != cudaSuccess) err = std::string("MTP graph end: ") + cudaGetErrorString(e); return false; }
        e = cudaGraphInstantiate(&ge, g, 0);
        cudaGraphDestroy(g);
        if (e != cudaSuccess) { err = std::string("MTP graph instantiate: ") + cudaGetErrorString(e); return false; }
        state = 2;
    } else {
        last_graph_was_cold = false;
    }
    return cu_ok(cudaGraphLaunch(ge, s), "MTP graph launch", err);
}

namespace {
inline void unpack_top4_dev(const gpu::MtpDraftTop4Dev& src, DraftTopK& dst) noexcept {
    dst = DraftTopK{};
    int cnt = 0;
    for (int k = 0; k < 4; ++k) {
        if (src.ids[k] >= 0 && src.probs[k] > 0.0f) {
            dst.ids[cnt] = src.ids[k];
            dst.logits[cnt] = src.logits[k];
            dst.probs[cnt] = src.probs[k];
            ++cnt;
        }
    }
    dst.count = cnt;
    dst.entropy = src.entropy;
}
}  // namespace

bool Q4Mtp::draft_seed_root(int pn, DraftTopK& root_out, std::string& err) {
    Impl& I = *p_;
    if (!I.arena || !I.d_Rtree || !I.d_top4 || !I.h_top4) { err = "draft_seed_root: MTP not initialized"; return false; }
    cudaStream_t s = I.s;
    const int mtp_pn = std::max(0, pn - I.pos_off);
    if (!cu_ok(cudaMemcpyAsync(I.d_pn, &mtp_pn, sizeof(int), cudaMemcpyHostToDevice, s), "seed pn H2D", err)) return false;
    if (!cu_ok(cudaMemcpyAsync(I.d_Rtree, I.Rsel, static_cast<size_t>(I.c.hcD()) * sizeof(float), cudaMemcpyDeviceToDevice, s), "seed Rtree0 D2D", err)) return false;
    I.head_top4(1, I.d_Rtree, I.d_top4, s);
    if (!cu_ok(cudaMemcpyAsync(I.h_top4, I.d_top4, sizeof(gpu::MtpDraftTop4Dev), cudaMemcpyDeviceToHost, s), "seed top4 D2H", err) ||
        !cu_ok(cudaStreamSynchronize(s), "draft_seed_root", err)) return false;
    unpack_top4_dev(I.h_top4[0], root_out);
    return true;
}

bool Q4Mtp::draft_frontier_batch(const int parent_slots[4], const int dst_slots[4], const int toks[4],
                                 const int mtp_depths[4], const int anc64[64], int b, DraftTopK out[4], std::string& err) {
    Impl& I = *p_;
    if (!I.arena || !I.d_Rtree || !I.d_Rbatch || !I.d_batch_meta || !I.d_top4 || !I.h_top4) {
        err = "draft_frontier_batch: MTP not initialized";
        return false;
    }
    if (b < 1 || b > 4) { err = "draft_frontier_batch: b out of range (1..4)"; return false; }
    cudaStream_t s = I.s;
    Impl::MtpBatchMetaPod hm{};
    for (int i = 0; i < b; ++i) {
        hm.ids[i] = toks[i];
        hm.parent_slots[i] = parent_slots[i];
        hm.dst_slots[i] = dst_slots[i];
        hm.depth[i] = mtp_depths[i];
        hm.kv_slot[i] = dst_slots[i] - 1;
    }
    std::memcpy(hm.anc, anc64, 64 * sizeof(int32_t));
    if (!cu_ok(cudaMemcpyAsync(I.d_batch_meta, &hm, sizeof(hm), cudaMemcpyHostToDevice, s), "MTP batch meta H2D", err)) return false;
    auto fn = [&](cudaStream_t st) -> bool {
        const int HD = I.c.hcD();
        gpu::gather_batch_rows(I.d_Rtree, I.d_batch_meta->parent_slots, b, HD, I.d_Rbatch, st);
        attn_win_set_tree_slots_dev(I.as, I.win, I.d_pn, I.d_batch_meta->depth, I.d_batch_meta->kv_slot, b, st);
        auto nosec = [](const char*) {};
        if (!I.body(b, I.d_Rbatch, I.d_batch_meta->ids, 3, 0, nullptr, nullptr, nosec, err,
                    I.d_batch_meta->anc, I.d_batch_meta->kv_slot))
            return false;
        gpu::scatter_batch_rows(I.Rm, I.d_batch_meta->dst_slots, b, HD, I.d_Rtree, st);
        I.head_top4(b, I.Rm, I.d_top4, st);
        return true;
    };
    if (!I.run_graph(I.g_mtp_batch[b], I.gstate_mtp_batch[b], fn, err)) return false;
    if (!cu_ok(cudaMemcpyAsync(I.h_top4, I.d_top4, static_cast<size_t>(b) * sizeof(gpu::MtpDraftTop4Dev), cudaMemcpyDeviceToHost, s), "MTP batch top4 D2H", err) ||
        !cu_ok(cudaStreamSynchronize(s), "draft_frontier_batch", err)) return false;
    for (int i = 0; i < b; ++i) unpack_top4_dev(I.h_top4[i], out[i]);
    return true;
}

bool Q4Mtp::Impl::run_refresh_linear_graph(const Q4Engine::SpecDev& sd, int N, cudaStream_t run_s, std::string& err) {
    cudaStream_t prev_s = s;
    struct StreamRestore { Q4Mtp::Impl& impl; cudaStream_t prev; ~StreamRestore() { impl.s = prev; } } restore{*this, prev_s};
    s = run_s;
    auto fn = [&](cudaStream_t st) -> bool {
        const int HD = c.hcD();
        {
            q4kfd::ConcurrentScope conc(st);
            gpu::build_refresh_ids(sd.ids, sd.am, sd.keep, N, d_ids, st);
            gpu::scalar_sub(d_mtp_p0, sd.p0, d_pos_off, st);
        }
        attn_win_set_pos_dev(as, win, d_mtp_p0, 0, N, st);
        auto nosec = [](const char*) {};
        if (!body(N, sd.R, d_ids, 2, 0, sd.keep, nullptr, nosec, err)) return false;
        {
            q4kfd::ConcurrentScope conc(st);
            gpu::scalar_sum(d_pn, d_mtp_p0, sd.keep, 0, st);
            if (!cu_ok(cudaMemcpyAsync(d_Rtree, Rsel, static_cast<size_t>(HD) * sizeof(float), cudaMemcpyDeviceToDevice, st), "Rtree0 D2D", err)) return false;
            pack_lin_report_kernel<<<1, 32, 0, st>>>(sd.keep, sd.am, d_report);
        }
        head_top4(1, Rsel, d_top4, st);
        return true;
    };
    return run_graph(g_dyn_ref_lin[N], gstate_dyn_ref_lin[N], fn, err);
}

bool Q4Mtp::refresh_and_sync_linear(const Q4Engine::SpecDev& sd, int N, int& keep_out, int& next_tok_out,
                                    DraftTopK& next_root_out, std::string& err) {
    Impl& I = *p_;
    if (N < 2 || N > 16) { err = "refresh_and_sync_linear: N out of range (2..16)"; return false; }
    cudaStream_t s = I.s;
    if (!I.run_refresh_linear_graph(sd, N, s, err)) return false;
    if (!cu_ok(cudaMemcpyAsync(I.h_report, I.d_report, 17 * sizeof(int), cudaMemcpyDeviceToHost, s), "dyn lin report D2H", err) ||
        !cu_ok(cudaMemcpyAsync(I.h_top4, I.d_top4, sizeof(gpu::MtpDraftTop4Dev), cudaMemcpyDeviceToHost, s), "dyn lin top4 D2H", err) ||
        !cu_ok(cudaStreamSynchronize(s), "refresh_and_sync_linear", err)) return false;
    keep_out = I.h_report[0];
    if (keep_out < 1 || keep_out > N) { err = "refresh_and_sync_linear: bad keep " + std::to_string(keep_out); return false; }
    next_tok_out = I.h_report[keep_out];
    unpack_top4_dev(I.h_top4[0], next_root_out);
    return true;
}

bool Q4Mtp::overlap_commit_enabled() const {
    return p_ && p_->overlap_commit_mtp && p_->s_ovl != nullptr && p_->ev_ovl_fork != nullptr && p_->ev_ovl_join != nullptr;
}

bool Q4Mtp::commit_and_refresh_linear(Q4Engine& eng, int N, int& keep_out, int& next_tok_out,
                                      DraftTopK& next_root_out, std::string& err) {
    Impl& I = *p_;
    if (N < 2 || N > 16) { err = "commit_and_refresh_linear: N out of range (2..16)"; return false; }
    cudaStream_t eng_s = eng.stream();
    const Q4Engine::SpecDev sd = eng.spec_dev();
    const bool can_ovl = overlap_commit_enabled() && (I.s_ovl != eng_s);
    if (!can_ovl) {
        if (!eng.spec_commit_dev(err)) return false;
        return refresh_and_sync_linear(sd, N, keep_out, next_tok_out, next_root_out, err);
    }
    // Buffer-hazard invariant (verified against q4_engine.cu, q4_mixers_fn.cu, q4_gdn.cu, q4_attn.cu):
    //   - eng.spec_commit_dev() ONLY reads sd.keep (const) + GdnSlots verify bufs + dedicated ple_gvn/d_win_ridx and
    //     ONLY writes GdnSlots recurrent/conv/indexer state + dedicated ple_hist/ple_tmp/d_commit_ridx/h_commit_ridx.
    //     It NEVER touches scratch_union (shared_transient), sd.R, sd.ids, sd.am, or sd.p0.
    //   - Linear MTP refresh ONLY reads sd.{R, ids, am, keep, p0} + read-only weights and ONLY writes Q4Mtp::arena +
    //     shared_transient. Therefore gcomS[N] (Queue 1: eng_s) || g_dyn_ref_lin[N] (Queue 2: I.s_ovl) has ZERO RAW/WAR/WAW hazards!
    if (!cu_ok(cudaEventRecord(I.ev_ovl_fork, eng_s), "ovl fork record", err) ||
        !cu_ok(cudaStreamWaitEvent(I.s_ovl, I.ev_ovl_fork, 0), "ovl fork wait", err)) {
        return false;
    }
    if (!eng.spec_commit_dev(err)) return false;
    if (!cu_ok(cudaEventRecord(I.ev_ovl_join, eng_s), "ovl join record", err)) return false;
    if (!I.run_refresh_linear_graph(sd, N, I.s_ovl, err)) return false;
    if (!cu_ok(cudaMemcpyAsync(I.h_report, I.d_report, 17 * sizeof(int), cudaMemcpyDeviceToHost, I.s_ovl), "dyn lin report D2H", err) ||
        !cu_ok(cudaMemcpyAsync(I.h_top4, I.d_top4, sizeof(gpu::MtpDraftTop4Dev), cudaMemcpyDeviceToHost, I.s_ovl), "dyn lin top4 D2H", err) ||
        !cu_ok(cudaStreamWaitEvent(I.s_ovl, I.ev_ovl_join, 0), "ovl join wait", err) ||
        !cu_ok(cudaStreamSynchronize(I.s_ovl), "commit_and_refresh_linear", err)) {
        return false;
    }
    keep_out = I.h_report[0];
    if (keep_out < 1 || keep_out > N) { err = "commit_and_refresh_linear: bad keep " + std::to_string(keep_out); return false; }
    next_tok_out = I.h_report[keep_out];
    unpack_top4_dev(I.h_top4[0], next_root_out);
    return true;
}

bool Q4Mtp::refresh_and_sync_tree(const Q4Engine::SpecDev& sd, const Q4Engine::TreeDev& td, int N, int& keep_out,
                                  int win_slots_out[16], int& next_tok_out, DraftTopK& next_root_out, std::string& err) {
    Impl& I = *p_;
    if (N < 2 || N > 16) { err = "refresh_and_sync_tree: N out of range (2..16)"; return false; }
    cudaStream_t s = I.s;
    auto fn = [&](cudaStream_t st) -> bool {
        const int HD = I.c.hcD();
        gpu::build_refresh_tree_ids(sd.ids, td.bonus_tok, td.win_slots, sd.keep, N, I.d_ids, st);
        gpu::gather_rows_by_slots(sd.R, td.win_slots, sd.keep, N, HD, I.d_Rtree, st);
        gpu::scalar_sub(I.d_mtp_p0, sd.p0, I.d_pos_off, st);
        attn_win_set_pos_dev(I.as, I.win, I.d_mtp_p0, 0, N, st);
        auto nosec = [](const char*) {};
        if (!I.body(N, I.d_Rtree, I.d_ids, 2, 0, sd.keep, nullptr, nosec, err)) return false;
        gpu::scalar_sum(I.d_pn, I.d_mtp_p0, sd.keep, 0, st);
        if (!cu_ok(cudaMemcpyAsync(I.d_Rtree, I.Rsel, static_cast<size_t>(HD) * sizeof(float), cudaMemcpyDeviceToDevice, st), "Rtree0 D2D", err)) return false;
        I.head_top4(1, I.Rsel, I.d_top4, st);
        pack_tree_report_kernel<<<1, 32, 0, st>>>(sd.keep, td.bonus_tok, td.win_slots, I.d_report);
        return true;
    };
    if (!I.run_graph(I.g_dyn_ref_tree[N], I.gstate_dyn_ref_tree[N], fn, err)) return false;
    if (!cu_ok(cudaMemcpyAsync(I.h_report, I.d_report, 18 * sizeof(int), cudaMemcpyDeviceToHost, s), "dyn tree report D2H", err) ||
        !cu_ok(cudaMemcpyAsync(I.h_top4, I.d_top4, sizeof(gpu::MtpDraftTop4Dev), cudaMemcpyDeviceToHost, s), "dyn tree top4 D2H", err) ||
        !cu_ok(cudaStreamSynchronize(s), "refresh_and_sync_tree", err)) return false;
    keep_out = I.h_report[0];
    if (keep_out < 1 || keep_out > N) { err = "refresh_and_sync_tree: bad keep " + std::to_string(keep_out); return false; }
    next_tok_out = I.h_report[1];
    for (int i = 0; i < 16; ++i) win_slots_out[i] = I.h_report[2 + i];
    unpack_top4_dev(I.h_top4[0], next_root_out);
    return true;
}

bool Q4Mtp::step_single_and_seed_dev(const float* d_R, const int* d_tok_in, int pos0,
                                     int& next_tok_out, DraftTopK& next_root_out, std::string& err) {
    Impl& I = *p_;
    if (!I.arena || !I.d_Rtree || !I.d_top4 || !I.h_top4 || !I.h_report || !I.d_n1_keep) {
        err = "step_single_and_seed_dev: MTP not initialized";
        return false;
    }
    const int mtp_p0 = std::max(0, pos0 - I.pos_off);
    if (mtp_p0 >= I.max_ctx) { err = "step_single_and_seed_dev: context full"; return false; }
    cudaStream_t s = I.s;
    if (I.g_mtp_n1 && (I.g_n1_R != d_R || I.g_n1_tok != d_tok_in)) {
        cudaGraphExecDestroy(I.g_mtp_n1);
        I.g_mtp_n1 = nullptr;
        I.gstate_mtp_n1 = 0;
    }
    I.g_n1_R = d_R;
    I.g_n1_tok = d_tok_in;
    I.h_report[32] = mtp_p0;
    if (!cu_ok(cudaMemcpyAsync(I.d_mtp_p0, &I.h_report[32], sizeof(int), cudaMemcpyHostToDevice, s), "n1 p0 H2D", err)) return false;
    auto fn = [&](cudaStream_t st) -> bool {
        const int HD = I.c.hcD();
        attn_win_set_pos_dev(I.as, I.win, I.d_mtp_p0, 0, 1, st);
        auto nosec = [](const char*) {};
        if (!I.body(1, d_R, d_tok_in, 2, 0, I.d_n1_keep, nullptr, nosec, err)) return false;
        gpu::scalar_sum(I.d_pn, I.d_mtp_p0, I.d_n1_keep, 0, st);
        if (!cu_ok(cudaMemcpyAsync(I.d_Rtree, I.Rsel, static_cast<size_t>(HD) * sizeof(float), cudaMemcpyDeviceToDevice, st), "n1 Rtree0 D2D", err)) return false;
        I.head_top4(1, I.Rsel, I.d_top4, st);
        return true;
    };
    if (!I.run_graph(I.g_mtp_n1, I.gstate_mtp_n1, fn, err)) return false;
    I.last_n = 1;
    if (!cu_ok(cudaMemcpyAsync(I.h_report, d_tok_in, sizeof(int), cudaMemcpyDeviceToHost, s), "n1 tok D2H", err) ||
        !cu_ok(cudaMemcpyAsync(I.h_top4, I.d_top4, sizeof(gpu::MtpDraftTop4Dev), cudaMemcpyDeviceToHost, s), "n1 top4 D2H", err) ||
        !cu_ok(cudaStreamSynchronize(s), "step_single_and_seed_dev", err)) return false;
    next_tok_out = I.h_report[0];
    unpack_top4_dev(I.h_top4[0], next_root_out);
    return true;
}

bool Q4Mtp::precapture_graphs(const Q4Engine::SpecDev& sd, const int* ns, int count, bool include_tree_batch, std::string& err,
                              const Q4Engine::TreeDev* td) {
    Impl& I = *p_;
    if (!I.arena || !I.use_graphs || !q4_kfd_replay_available()) return true;
    const int HD = I.c.hcD();
    // 1. Frontier batch graph b=1 (always hot for linear drafting) and optionally b=2..4 for branching trees.
    const int max_b = include_tree_batch ? 4 : 1;
    for (int b = 1; b <= max_b; ++b) {
        if (I.gstate_mtp_batch[b] == 2) continue;
        auto fn = [&](cudaStream_t st) -> bool {
            gpu::gather_batch_rows(I.d_Rtree, I.d_batch_meta->parent_slots, b, HD, I.d_Rbatch, st);
            attn_win_set_tree_slots_dev(I.as, I.win, I.d_pn, I.d_batch_meta->depth, I.d_batch_meta->kv_slot, b, st);
            auto nosec = [](const char*) {};
            if (!I.body(b, I.d_Rbatch, I.d_batch_meta->ids, 3, 0, nullptr, nullptr, nosec, err,
                        I.d_batch_meta->anc, I.d_batch_meta->kv_slot))
                return false;
            gpu::scatter_batch_rows(I.Rm, I.d_batch_meta->dst_slots, b, HD, I.d_Rtree, st);
            I.head_top4(b, I.Rm, I.d_top4, st);
            return true;
        };
        if (!I.run_graph(I.g_mtp_batch[b], I.gstate_mtp_batch[b], fn, err, /*capture_only=*/true)) return false;
    }
    // 2. Linear refresh graphs for hot window sizes N.
    if (sd.R && sd.ids && sd.am && sd.keep && sd.p0 && ns && count > 0) {
        for (int i = 0; i < count; ++i) {
            const int N = ns[i];
            if (N < 2 || N > 16 || I.gstate_dyn_ref_lin[N] == 2) continue;
            auto fn = [&](cudaStream_t st) -> bool {
                gpu::build_refresh_ids(sd.ids, sd.am, sd.keep, N, I.d_ids, st);
                gpu::scalar_sub(I.d_mtp_p0, sd.p0, I.d_pos_off, st);
                attn_win_set_pos_dev(I.as, I.win, I.d_mtp_p0, 0, N, st);
                auto nosec = [](const char*) {};
                if (!I.body(N, sd.R, I.d_ids, 2, 0, sd.keep, nullptr, nosec, err)) return false;
                gpu::scalar_sum(I.d_pn, I.d_mtp_p0, sd.keep, 0, st);
                if (!cu_ok(cudaMemcpyAsync(I.d_Rtree, I.Rsel, static_cast<size_t>(HD) * sizeof(float), cudaMemcpyDeviceToDevice, st), "Rtree0 D2D", err)) return false;
                I.head_top4(1, I.Rsel, I.d_top4, st);
                pack_lin_report_kernel<<<1, 32, 0, st>>>(sd.keep, sd.am, I.d_report);
                return true;
            };
            if (!I.run_graph(I.g_dyn_ref_lin[N], I.gstate_dyn_ref_lin[N], fn, err, /*capture_only=*/true)) return false;
        }
    }
    // 2b. Tree refresh graphs for hot window sizes N when branching tree mode is active.
    if (include_tree_batch && td && td->bonus_tok && td->win_slots &&
        sd.R && sd.ids && sd.keep && sd.p0 && ns && count > 0) {
        for (int i = 0; i < count; ++i) {
            const int N = ns[i];
            if (N < 2 || N > 16 || I.gstate_dyn_ref_tree[N] == 2) continue;
            auto fn = [&](cudaStream_t st) -> bool {
                gpu::build_refresh_tree_ids(sd.ids, td->bonus_tok, td->win_slots, sd.keep, N, I.d_ids, st);
                gpu::gather_rows_by_slots(sd.R, td->win_slots, sd.keep, N, HD, I.d_Rtree, st);
                gpu::scalar_sub(I.d_mtp_p0, sd.p0, I.d_pos_off, st);
                attn_win_set_pos_dev(I.as, I.win, I.d_mtp_p0, 0, N, st);
                auto nosec = [](const char*) {};
                if (!I.body(N, I.d_Rtree, I.d_ids, 2, 0, sd.keep, nullptr, nosec, err)) return false;
                gpu::scalar_sum(I.d_pn, I.d_mtp_p0, sd.keep, 0, st);
                if (!cu_ok(cudaMemcpyAsync(I.d_Rtree, I.Rsel, static_cast<size_t>(HD) * sizeof(float), cudaMemcpyDeviceToDevice, st), "Rtree0 D2D", err)) return false;
                I.head_top4(1, I.Rsel, I.d_top4, st);
                pack_tree_report_kernel<<<1, 32, 0, st>>>(sd.keep, td->bonus_tok, td->win_slots, I.d_report);
                return true;
            };
            if (!I.run_graph(I.g_dyn_ref_tree[N], I.gstate_dyn_ref_tree[N], fn, err, /*capture_only=*/true)) return false;
        }
    }
    // 3. Graphed N=1 fallback step + root top-4 seed.
    if (sd.R && sd.am && I.d_n1_keep && I.gstate_mtp_n1 != 2) {
        I.g_n1_R = sd.R;
        I.g_n1_tok = sd.am;
        auto fn = [&](cudaStream_t st) -> bool {
            attn_win_set_pos_dev(I.as, I.win, I.d_mtp_p0, 0, 1, st);
            auto nosec = [](const char*) {};
            if (!I.body(1, sd.R, sd.am, 2, 0, I.d_n1_keep, nullptr, nosec, err)) return false;
            gpu::scalar_sum(I.d_pn, I.d_mtp_p0, I.d_n1_keep, 0, st);
            if (!cu_ok(cudaMemcpyAsync(I.d_Rtree, I.Rsel, static_cast<size_t>(HD) * sizeof(float), cudaMemcpyDeviceToDevice, st), "n1 Rtree0 D2D", err)) return false;
            I.head_top4(1, I.Rsel, I.d_top4, st);
            return true;
        };
        if (!I.run_graph(I.g_mtp_n1, I.gstate_mtp_n1, fn, err, /*capture_only=*/true)) return false;
    }
    return true;
}

bool Q4Mtp::bench_draft(Q4Engine& eng, int reps, std::string& report_out, std::string& err) {
    Impl& I = *p_;
    if (!I.arena) { err = "bench_draft: MTP not initialized"; return false; }
    const int eff_reps = std::max(1, reps);
    const int V = std::max(1, eng.vocab());
    const int active_vocab = I.use_adaptive ? I.adaptive_rows : (I.use_screen ? I.screen_rows : (I.head_rows > 0 ? I.head_rows : I.c.V));
    const char* mode_str = I.use_adaptive ? (I.use_adaptive_q4 ? "adaptive_q4" : "adaptive") : (I.use_screen ? "screen" : "prefix");

    auto emit_stats = [&](const char* op, int b, int n, std::vector<double>& times) {
        double sum = 0.0;
        for (double v : times) sum += v;
        const double mean_ms = times.empty() ? 0.0 : (sum / static_cast<double>(times.size()));
        std::sort(times.begin(), times.end());
        auto pct = [&](double q) -> double {
            if (times.empty()) return 0.0;
            const double idx = q * static_cast<double>(times.size() - 1);
            const size_t lo = static_cast<size_t>(idx);
            const size_t hi = std::min(times.size() - 1, lo + 1);
            const double f = idx - static_cast<double>(lo);
            return times[lo] * (1.0 - f) + times[hi] * f;
        };
        const double med_ms = pct(0.50);
        const double iqr_ms = pct(0.75) - pct(0.25);
        char line[256];
        std::snprintf(line, sizeof line,
                      "bench: draft op=%s b=%d n=%d ms=%.3f median_ms=%.3f iqr_ms=%.3f vocab=%d mode=%s\n",
                      op, b, n, mean_ms, med_ms, iqr_ms, active_vocab, mode_str);
        report_out += line;
    };

    const int seed_prompt[8] = {151644 % V, 8948 % V, 198 % V, 2610 % V, 525 % V, 264 % V, 100 % V, 200 % V};
    int cur = -1;
    auto reset_seed = [&]() -> bool {
        eng.reset();
        reset();
        if (!eng.forward(seed_prompt, 8, 1, nullptr, err, &cur)) return false;
        int nt[8];
        for (int i = 0; i < 7; ++i) nt[i] = seed_prompt[i + 1];
        nt[7] = cur;
        return step(eng.streams_dev(), nt, 8, 0, nullptr, err);
    };

    using clk = std::chrono::steady_clock;
    // 1. seed_root
    if (!reset_seed()) return false;
    {
        std::vector<double> times;
        times.reserve(static_cast<size_t>(eff_reps));
        DraftTopK dk{};
        for (int r = 0; r < eff_reps + 2; ++r) {
            const auto t0 = clk::now();
            if (!draft_seed_root(eng.pos(), dk, err)) return false;
            const double ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
            if (r >= 2) times.push_back(ms);
        }
        emit_stats("seed_root", 1, 1, times);
    }
    // 2. frontier b=1..4
    for (int b = 1; b <= 4; ++b) {
        if (!reset_seed()) return false;
        DraftTopK root_dk{};
        if (!draft_seed_root(eng.pos(), root_dk, err)) return false;
        int p_slots[4] = {0, 0, 0, 0};
        int dst_slots[4] = {1, 2, 3, 4};
        int toks[4] = {};
        int deps[4] = {0, 0, 0, 0};
        int anc64[64] = {};
        for (int i = 0; i < b; ++i) {
            toks[i] = (i < root_dk.count && root_dk.ids[i] >= 0) ? root_dk.ids[i] : ((100 + i * 7) % V);
            anc64[i * 16 + 0] = i;
        }
        std::vector<double> times;
        times.reserve(static_cast<size_t>(eff_reps));
        DraftTopK out[4];
        for (int r = 0; r < eff_reps + 2; ++r) {
            const auto t0 = clk::now();
            if (!draft_frontier_batch(p_slots, dst_slots, toks, deps, anc64, b, out, err)) return false;
            const double ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
            if (r >= 2) times.push_back(ms);
        }
        emit_stats("frontier", b, b, times);
    }
    // 3. refresh_linear N=2,4,6,8
    const int lin_ns[4] = {2, 4, 6, 8};
    for (int n : lin_ns) {
        if (!eng.window_ok(n)) continue;
        if (!reset_seed()) return false;
        std::vector<int> seq(static_cast<size_t>(n + 4), cur);
        for (int i = 1; i < n + 4; ++i) seq[i] = (cur + i * 13) % V;
        std::vector<double> times;
        times.reserve(static_cast<size_t>(eff_reps));
        for (int r = 0; r < eff_reps + 2; ++r) {
            if (eng.pos() + n + 8 >= eng.opt.max_ctx) { if (!reset_seed()) return false; }
            if (!eng.spec_launch(seq.data(), n, err, false)) return false;
            if (!cu_ok(cudaStreamSynchronize(eng.stream()), "bench_draft lin sync", err)) return false;
            int keep = 1, next_tok = -1;
            DraftTopK dk{};
            const auto t0 = clk::now();
            if (!refresh_and_sync_linear(eng.spec_dev(), n, keep, next_tok, dk, err)) return false;
            const double ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
            eng.spec_finish(keep);
            seq[0] = next_tok;
            if (r >= 2) times.push_back(ms);
        }
        emit_stats("refresh_linear", 1, n, times);
    }
    // 4. refresh_tree N=4,6,8
    const int tree_ns[3] = {4, 6, 8};
    for (int n : tree_ns) {
        if (!eng.window_ok(n)) continue;
        if (!reset_seed()) return false;
        const int arm_a = (n + 1) / 2;
        const int arm_b = n - 1 - arm_a;
        std::vector<double> times;
        times.reserve(static_cast<size_t>(eff_reps));
        int root_tok = cur;
        for (int r = 0; r < eff_reps + 2; ++r) {
            if (eng.pos() + n + 8 >= eng.opt.max_ctx) { if (!reset_seed()) return false; root_tok = cur; }
            Tree16Host tr;
            tr.clear();
            tr.n = n;
            tr.token_id[0] = root_tok;
            tr.parent[0] = -1;
            int idx = 1;
            for (int k = 1; k <= arm_a; ++k) { tr.token_id[idx] = (root_tok + k * 7) % V; tr.parent[idx] = (k == 1) ? 0 : (idx - 1); ++idx; }
            for (int k = 1; k <= arm_b; ++k) { tr.token_id[idx] = (root_tok + 100 + k * 11) % V; tr.parent[idx] = (k == 1) ? 0 : (idx - 1); ++idx; }
            tr.finalize_hld_dfs(4, 3);
            if (!eng.spec_launch_tree(tr.token_id, tr.parent, tr.depth, tr.gdn_save, tr.gdn_load, &tr.anc[0][0], n, err, false)) return false;
            if (!cu_ok(cudaStreamSynchronize(eng.stream()), "bench_draft tree sync", err)) return false;
            int keep = 1, next_tok = -1, ws[16] = {};
            DraftTopK dk{};
            const auto t0 = clk::now();
            if (!refresh_and_sync_tree(eng.spec_dev(), eng.tree_dev(), n, keep, ws, next_tok, dk, err)) return false;
            const double ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
            eng.spec_finish_tree(ws, keep);
            root_tok = next_tok;
            if (r >= 2) times.push_back(ms);
        }
        emit_stats("refresh_tree", 1, n, times);
    }
    eng.reset();
    reset();
    return true;
}

// ------------------------------------------------------------------------------------------------ speculative SAMPLING helpers
namespace {
struct Dist {
    int n = 0;
    int idx[64];
    double pr[64];   // normalised after the cuts
    double prob_of(int t) const { for (int i = 0; i < n; ++i) if (idx[i] == t) return pr[i]; return 0.0; }
    int draw(std::mt19937_64& rng, int skip = -1) const {   // sample, optionally with token `skip` removed (the residual after a rejected draft)
        double z = 0;
        for (int i = 0; i < n; ++i) if (idx[i] != skip) z += pr[i];
        if (z <= 0) return idx[0];
        double r = std::uniform_real_distribution<double>(0, z)(rng);
        int last = idx[0];
        for (int i = 0; i < n; ++i) {
            if (idx[i] == skip) continue;
            last = idx[i];
            r -= pr[i];
            if (r <= 0) return idx[i];
        }
        return last;
    }
};

void apply_pen(float* lg, int V, const SpecSampling& q, const std::vector<int>& seq, std::vector<int>& scratch) {
    if (q.pen_last_n == 0 || (q.pen_repeat == 1.0f && q.pen_freq == 0.0f && q.pen_present == 0.0f)) return;
    const int n = static_cast<int>(seq.size());
    int lo = q.pen_last_n < 0 ? 0 : std::max(0, n - q.pen_last_n);
    if (q.pen_from >= 0) lo = std::max(lo, std::min(q.pen_from, n));
    scratch.clear();
    for (int i = lo; i < n; ++i) if (seq[i] >= 0 && seq[i] < V) scratch.push_back(seq[i]);
    std::sort(scratch.begin(), scratch.end());
    for (size_t a = 0; a < scratch.size();) {
        size_t b = a;
        while (b < scratch.size() && scratch[b] == scratch[a]) ++b;
        float& x = lg[scratch[a]];
        if (q.pen_repeat != 1.0f) x = x > 0 ? x / q.pen_repeat : x * q.pen_repeat;
        x -= q.pen_freq * static_cast<float>(b - a) + q.pen_present;
        a = b;
    }
}

// the candidate distribution the serve's pick() draws from (same tie rules, same cuts); greedy: a point mass on the first maximum.  lg_in is not modified (penalties work on a copy).
void make_dist(const float* lg_in, int V, const SpecSampling& q, const std::vector<int>& seq, std::vector<float>& copy, std::vector<int>& scratch, Dist& d) {
    const float* lg = lg_in;
    if (q.has_penalty() && q.pen_last_n != 0) {
        copy.assign(lg_in, lg_in + V);
        apply_pen(copy.data(), V, q, seq, scratch);
        lg = copy.data();
    }
    if (q.temperature <= 0.0f) {
        int best = 0;
        for (int i = 1; i < V; ++i) if (lg[i] > lg[best]) best = i;
        d.n = 1; d.idx[0] = best; d.pr[0] = 1.0;
        return;
    }
    const int K = std::min(std::max(1, q.top_k), 64);
    float val[64];
    int n = 0;
    for (int i = 0; i < V; ++i) {
        const float x = lg[i];
        if (n == K && !(x > val[n - 1])) continue;
        int p = n < K ? n++ : n - 1;
        while (p > 0 && val[p - 1] < x) { val[p] = val[p - 1]; d.idx[p] = d.idx[p - 1]; --p; }
        val[p] = x;
        d.idx[p] = i;
    }
    double z = 0;
    for (int i = 0; i < n; ++i) { d.pr[i] = std::exp((static_cast<double>(val[i]) - val[0]) / q.temperature); z += d.pr[i]; }
    int cut = n;
    if (q.min_p > 0.0f) {
        int c2 = 1;
        while (c2 < n && d.pr[c2] >= q.min_p) ++c2;
        cut = std::min(cut, c2);
    }
    double acc = 0;
    if (q.top_p < 1.0f) for (int i = 0; i < cut; ++i) { acc += d.pr[i] / z; if (acc >= q.top_p) { cut = i + 1; break; } }
    double zc = 0;
    for (int i = 0; i < cut; ++i) zc += d.pr[i];
    for (int i = 0; i < cut; ++i) d.pr[i] /= zc;
    d.n = cut;
}
}  // namespace

void spec_accept_sampled_host(const float* win_lg, int N, int V, const int* win, const SpecSampling& sp,
                              const std::vector<int>& seq, std::mt19937_64& rng,
                              std::vector<float>& copy, std::vector<int>& scratch, std::vector<int>& hist,
                              int& keep_out, int& next_tok_out) {
    const int nd = N - 1;
    int keep = 1, next_tok = -1;
    Dist dist;
    hist = seq;
    for (int j = 0; j < nd; ++j) {
        make_dist(win_lg + static_cast<size_t>(j) * V, V, sp, hist, copy, scratch, dist);
        const int d = win[1 + j];
        const double u = std::uniform_real_distribution<double>(0, 1)(rng);
        if (u < dist.prob_of(d)) {
            ++keep;
            hist.push_back(d);
            continue;
        }
        next_tok = dist.draw(rng, d);
        break;
    }
    if (next_tok < 0) {
        make_dist(win_lg + static_cast<size_t>(nd) * V, V, sp, hist, copy, scratch, dist);
        next_tok = dist.draw(rng);
    }
    keep_out = keep;
    next_tok_out = next_tok;
}


// ------------------------------------------------------------------------------------------------ the decoder (CLI and serve)
struct SpecDecoder::Scratch {
    std::vector<int> nt_buf;
    std::vector<float> win_lg;
    std::vector<float> copy;
    std::vector<float> lg_single;
    std::vector<int> scratch;
    std::vector<int> hist;
    std::vector<gpu::SpecPenEntry> pen_host;
};

SpecDecoder::SpecDecoder(Q4Engine& e, Q4Mtp& m) : eng_(e), mtp_(m), sc_(new Scratch()) {
    sc_->nt_buf.resize(static_cast<size_t>(std::max<int>(eng_.opt.max_tokens, 64)));
    const size_t ctx_cap = static_cast<size_t>(std::max<int>(eng_.opt.max_ctx, 256)) + 64;
    sc_->scratch.reserve(ctx_cap);
    sc_->pen_host.reserve(ctx_cap);
    sc_->hist.reserve(ctx_cap);
    const size_t V = static_cast<size_t>(std::max<int>(eng_.vocab(), 0));
    if (V > 0) {
        sc_->lg_single.reserve(V);
        sc_->copy.reserve(V);
        if (strata::core::q4_arch_env_set("STRATA_Q4_SPEC_GPU") && !strata::core::q4_arch_env_on("STRATA_Q4_SPEC_GPU")) {
            sc_->win_lg.reserve(static_cast<size_t>(16) * V);
        }
    }
}
SpecDecoder::~SpecDecoder() = default;

void SpecDecoder::reset() {
    mtp_.reset();
    mtp_pos_ = 0;
    policy_.reset_sequence();
    have_root_draft_ = false;
}

void SpecDecoder::on_slot_reset() {
    mtp_.on_slot_reset();
    mtp_pos_ = 0;
    policy_.reset_sequence();
    have_root_draft_ = false;
}

void SpecDecoder::reseed_suffix(const int* ids, int n) {
    if (!ids || n <= 0) return;
    mtp_.observe_vocab_tokens(ids, n);
    if (!hd_) return;
    // Reuse pre-allocated sc_->hist (reserved to max_ctx + 64 before seal) for zero post-seal heap allocations.
    const size_t cap = sc_->hist.capacity();
    const int use_n = (cap > 0 && static_cast<size_t>(n) > cap) ? static_cast<int>(cap) : n;
    const int skip = n - use_n;
    sc_->hist.assign(ids + skip, ids + n);
    hd_->rebuild(sc_->hist);
}

void SpecDecoder::resume_at(int start) {
    if (start == 0) {
        reset();
    } else if (start != mtp_pos_ || start < mtp_.pos_offset()) {
        reset();
        mtp_pos_ = -1;
    } else {
        policy_.on_new_turn();
        have_root_draft_ = false;
    }
}

bool SpecDecoder::chunk(const int* ids, int n, int done, int next_tok, std::string& err) {
    mtp_.observe_vocab_tokens(ids, n);
    if (mtp_.using_adaptive_vocab() && ids && n > 0) {
        // Promote OOV tokens across ALL prefill chunks while EmbedDiskStore LRU is 100% hot from Q4Engine::forward.
        if (!mtp_.warm_seed_vocab(ids, n, -1, 512, err)) return false;
    }
    if (mtp_prompt_tail_limit() > 0) {
        // Bounded prompt-tail catch-up runs only on the last chunk in start(), avoiding multi-second full-prompt MTP prefill stalls.
        return true;
    }
    if (static_cast<int>(sc_->nt_buf.size()) < n) sc_->nt_buf.resize(static_cast<size_t>(n));
    int* nt = sc_->nt_buf.data();
    for (int i = 0; i + 1 < n; ++i) nt[i] = ids[i + 1];
    nt[n - 1] = next_tok;
    if (!mtp_.step(eng_.streams_dev(), nt, n, done, nullptr, err)) return false;
    mtp_pos_ = done + n;
    return true;
}

bool SpecDecoder::start(const int* ids, int n, int done, int first_tok, std::string& err) {
    mtp_.observe_vocab_tokens(ids, n);
    mtp_.observe_vocab_tokens(&first_tok, 1);
    if (mtp_.using_adaptive_vocab()) {
        // Warm-seed the final prefill chunk AND first_tok before mtp_.step() so MTP KV sees zero OOV tokens.
        if (!mtp_.warm_seed_vocab(ids, n, first_tok, 512, err)) return false;
        if (done > 0) {
            if (!mtp_.refresh_vocab_idle(256, err)) return false;
        }
    }
    if (static_cast<int>(sc_->nt_buf.size()) < n) sc_->nt_buf.resize(static_cast<size_t>(n));
    int* nt = sc_->nt_buf.data();
    for (int i = 0; i + 1 < n; ++i) nt[i] = ids[i + 1];
    nt[n - 1] = first_tok;
    const int lim = mtp_prompt_tail_limit();
    if (lim <= 0) {
        if (done != mtp_pos_ || done < mtp_.pos_offset()) {
            mtp_.reset();
            mtp_.set_pos_offset(done);
        }
        const int pos0 = std::max(0, done - mtp_.pos_offset());
        if (!mtp_.step(eng_.streams_dev(), nt, n, pos0, nullptr, err)) return false;
    } else {
        const bool can_continue = (done == mtp_pos_) && (done >= mtp_.pos_offset()) && (n <= lim) &&
                                  ((done - mtp_.pos_offset()) + n <= eng_.opt.max_ctx);
        if (can_continue) {
            const int pos0 = done - mtp_.pos_offset();
            if (!mtp_.step(eng_.streams_dev(), nt, n, pos0, nullptr, err)) return false;
        } else {
            const int keep_n = std::min(n, lim);
            const int skip = n - keep_n;
            mtp_.reset();
            mtp_.set_pos_offset(done + skip);
            const size_t hd = static_cast<size_t>(mtp_.stream_width());
            if (!mtp_.step(eng_.streams_dev() + static_cast<size_t>(skip) * hd, nt + skip, keep_n, 0, nullptr, err)) return false;
        }
    }
    mtp_pos_ = done + n;
    // Preserve warm calibrator / lambda / latency_scale across multi-turn conversations.
    policy_.on_new_turn();
    // One-time capture-only pre-capture of hot window graphs (N=2..8) & MTP graphs under KFD (zero GPU execution!).
    if (!precaptured_ && q4_kfd_replay_available()) {
        int hot_ns[7];
        int hot_cnt = 0;
        const int hi = std::min(8, std::clamp(dcfg_.max_n, 2, 16));
        for (int w = 2; w <= hi; ++w) {
            if (eng_.window_ok(w)) hot_ns[hot_cnt++] = w;
        }
        if (hot_cnt > 0) {
            if (!eng_.precapture_window_graphs(hot_ns, hot_cnt, /*include_sampled=*/true, dcfg_.allow_branching, err)) return false;
            const Q4Engine::TreeDev td = eng_.tree_dev();
            if (!mtp_.precapture_graphs(eng_.spec_dev(), hot_ns, hot_cnt, dcfg_.allow_branching, err,
                                        dcfg_.allow_branching ? &td : nullptr)) return false;
        }
        precaptured_ = true;
    }
    if (!mtp_.draft_seed_root(eng_.pos(), root_draft_, err)) return false;
    have_root_draft_ = true;
    return true;
}

void SpecDecoder::set_dynamic(const DynamicMtpCfg& cfg) {
    dcfg_ = cfg;
    DynamicMtpPolicy::Config pcfg{};
    pcfg.max_n = std::clamp(cfg.max_n, 2, 16);
    pcfg.allow_branching = cfg.allow_branching;
    pcfg.allow_suffix_graft = true;
    pcfg.uniform_expert_baseline = mtp_.expert_model_uniform();
    VerifyCostModel cost = VerifyCostModel::post_opt_v2();
    cost.direct_ple_per_tok_ms = 0.0f;   // P4 incremental prefetch hides PleIo::Direct latency during drafting
    if (mtp_.using_adaptive_vocab()) {
        cost.set_adaptive_vocab(mtp_.adaptive_vocab_rows(), mtp_.trunk_bits());
        if (mtp_.using_q4_adaptive_head()) {
            // Contiguous Q4_G64 shadow head cuts draft-head DRAM read by ~48% (49.1 -> 25.5 MiB at 24K,
            // ~0.74 -> ~0.37 ms/step), saving ~0.236 ms per 16K active rows (~0.354 ms at 24K).
            const float m_ratio = static_cast<float>(mtp_.adaptive_vocab_rows()) / 16384.0f;
            cost.draft_base_ms = std::clamp(cost.draft_base_ms - 0.236f * m_ratio, 0.90f, 6.00f);
            cost.refresh_base_ms = cost.draft_base_ms;
        }
    } else {
        cost.set_screen_head(mtp_.using_screen(), mtp_.trunk_bits());
    }
    cost.set_n1_gpu_fused(true);
    policy_ = DynamicMtpPolicy(pcfg, cost);
    if (mtp_.using_adaptive_vocab()) {
        policy_.calibrator().set_adaptive_vocab(mtp_.adaptive_vocab_rows(), eng_.vocab());
    } else if (mtp_.using_screen()) {
        // 16K S4_K screen head omits tail vocab mass from softmax denominator; gently adjust Platt bias.
        policy_.calibrator().platt_b_greedy = -0.25f;
        policy_.calibrator().platt_b_t1 = -0.55f;
    }
    have_root_draft_ = false;
    precaptured_ = false;
}

void SpecDecoder::set_lookup(const LookupCfg& cfg, size_t capacity) {
    lk_ = cfg;
    hd_.reset(lk_.enabled() ? new HostDrafter(lk_, capacity) : nullptr);
}

void SpecDecoder::set_stop_tokens(const int* ids, int n) {
    policy_.set_stop_tokens(ids, n);
}

bool SpecDecoder::decode(std::vector<int>& seq, int& made, int limit, const SpecSampling& sp, std::mt19937_64& rng,
                         EmitRef emit, CancelRef cancelled,
                         SpecStats* st, DecodeEnd& end, std::string& err) {
    using clk = std::chrono::steady_clock;
    const int V = eng_.vocab();
    PhaseTempFsm phase_fsm{sp.temperature, sp.post_temp, sp.think_start_id, sp.think_end_id, sp.in_think != 0};
    const bool any_sampled = force_host || sp.temperature > 0.0f || sp.post_temp > 0.0f || sp.has_penalty();
    end = DecodeEnd::Done;
    if (!eng_.window_ok(2)) { end = DecodeEnd::NeedPlain; return true; }
    if (!have_root_draft_) {
        if (!mtp_.draft_seed_root(eng_.pos(), root_draft_, err)) return false;
        have_root_draft_ = true;
    }

    const int max_n_cfg = std::clamp(dcfg_.max_n, 2, 16);
    static const bool gpu_sample_on = strata::core::q4_arch_env_set("STRATA_Q4_SPEC_GPU")
                                          ? strata::core::q4_arch_env_on("STRATA_Q4_SPEC_GPU")
                                          : true;
    gpu::SpecGpuSamplerWs* pooled_ws = mtp_.spec_gpu_ws();
    const bool use_gpu_sample = any_sampled && !force_host && gpu_sample_on &&
                                max_n_cfg <= gpu::SpecGpuSamplerWs::kMaxN &&
                                (pooled_ws != nullptr || !global_pool().sealed());

    // Reuse pre-allocated SpecDecoder::Scratch buffers (zero per-request heap allocations after seal!).
    const size_t seq_need = seq.size() + static_cast<size_t>(std::max(0, limit - made)) + 32;
    if (seq.capacity() < seq_need) seq.reserve(seq_need);
    std::vector<float>& win_lg = sc_->win_lg;
    std::vector<float>& copy = sc_->copy;
    std::vector<float>& lg_single = sc_->lg_single;
    std::vector<int>& scratch = sc_->scratch;
    std::vector<int>& hist = sc_->hist;
    std::vector<gpu::SpecPenEntry>& pen_host = sc_->pen_host;
    scratch.clear();
    hist.clear();
    pen_host.clear();
    if (any_sampled && !use_gpu_sample) {
        const size_t wneed = static_cast<size_t>(max_n_cfg) * V;
        if (win_lg.size() < wneed) win_lg.resize(wneed);
        if (copy.capacity() < static_cast<size_t>(V)) copy.reserve(static_cast<size_t>(V));
        if (hist.capacity() < seq.capacity()) hist.reserve(seq.capacity());
    }
    if (any_sampled && lg_single.capacity() < static_cast<size_t>(V)) lg_single.reserve(static_cast<size_t>(V));

    gpu::SpecGpuSamplerWs local_gpu_ws;
    struct WsGuard { gpu::SpecGpuSamplerWs& w; ~WsGuard() { w.release(); } } ws_guard{local_gpu_ws};
    gpu::SpecGpuSamplerWs& gpu_ws = pooled_ws ? *pooled_ws : local_gpu_ws;
    Dist dist;

    const bool host_src = (hd_ != nullptr);
    if (host_src) hd_->rebuild(seq);
    ExpertCostModel& em = mtp_.expert_model();
    struct EmDeferGuard {
        ExpertCostModel& em;
        ~EmDeferGuard() { em.set_defer_cold_misses(false); }
    } em_defer_guard{em};
    const bool capture_ridx = eng_.capture_win_ridx();
    int oov_buf[64] = {};
    int oov_n = 0;
    bool turn_had_oov = false;
    auto finish_vocab_turn = [&]() {
        if (mtp_.using_adaptive_vocab() && turn_had_oov) {
            std::string rerr;
            if (oov_n > 0) {
                (void)mtp_.warm_seed_vocab(oov_buf, oov_n, -1, 64, rerr);
                oov_n = 0;
            } else {
                (void)mtp_.refresh_vocab_idle(64, rerr);
            }
        }
    };

    const bool has_phase_switch = (sp.post_temp >= 0.0f && std::fabs(sp.post_temp - sp.temperature) > 1e-4f);
    policy_.set_phase_boundary_tokens(has_phase_switch ? sp.think_start_id : -1,
                                      has_phase_switch ? sp.think_end_id : -1);
    struct PhaseTokGuard {
        DynamicMtpPolicy& pol;
        ~PhaseTokGuard() { pol.set_phase_boundary_tokens(-1, -1); }
    } phase_tok_guard{policy_};

    while (made < limit) {
        if (cancelled && cancelled()) { finish_vocab_turn(); end = DecodeEnd::Cancel; return true; }
        const int pos0 = eng_.pos();
        const int mtp_room = mtp_.max_ctx() - std::max(0, pos0 - mtp_.pos_offset());
        const int room = std::min<int>(std::min<int>(max_n_cfg, limit - made),
                                       std::min<int>(eng_.opt.max_ctx - pos0, mtp_room));
        if (room < 2) { finish_vocab_turn(); end = DecodeEnd::NeedPlain; return true; }

        const auto t_round0 = clk::now();
        const int root_tok = seq.back();
        SpecSampling round_sp = sp;
        round_sp.temperature = phase_fsm.active_temp();
        const bool round_sampled = force_host || round_sp.temperature > 0.0f || round_sp.has_penalty();

        // 1. Optional root 0-ms suffix/numeric proposal
        SuffixProposal root_sfx{};
        if (host_src) {
            hd_->sync(seq);
            int stmp[16], ssrc = kSrcMtp, smatch = 0;
            const int nd_sfx = hd_->propose(room - 1, stmp, &ssrc, &smatch);
            if (nd_sfx > 0) {
                root_sfx.count = std::min(nd_sfx, SuffixProposal::kMaxLen);
                root_sfx.match_len = smatch;
                root_sfx.is_numeric = (ssrc == kSrcNumeric);
                for (int j = 0; j < root_sfx.count; ++j) root_sfx.toks[j] = stmp[j];
            }
        }

        // 2. Begin round & P4 incremental PLE prefetch for admitted root / suffix nodes.
        // Defer cold Section 2 lookahead misses off the synchronous draft loop into the GPU-busy verify window!
        em.set_defer_cold_misses(true);
        policy_.begin_round(root_tok, root_draft_, em, pos0, room, round_sp.temperature,
                            root_sfx.count > 0 ? &root_sfx : nullptr);
        int prefetched_n = 0;
        auto prefetch_new_nodes = [&]() {
            const Tree16Host& tcur = policy_.tree();
            for (; prefetched_n < tcur.n; ++prefetched_n) {
                eng_.prefetch_ple_node(tcur.token_id, tcur.parent, prefetched_n);
            }
        };
        prefetch_new_nodes();

        // 3. Dynamic Dinkelbach frontier expansion (batched MTP(b=1..4) + mid-tree suffix graft + P4 PLE prefetch)
        const auto t_draft0 = clk::now();
        int parents[4] = {};
        int b = 0;
        while (policy_.select_next_frontier_batch(em, pos0, parents, b)) {
            int p_slots[4] = {}, dst_slots[4] = {}, toks[4] = {}, mtp_deps[4] = {};
            int anc64[64] = {};
            const Tree16Host& tcur = policy_.tree();
            for (int i = 0; i < b; ++i) {
                const int u = parents[i];
                p_slots[i] = tcur.parent[u];
                dst_slots[i] = u;
                toks[i] = tcur.token_id[u];
                mtp_deps[i] = tcur.depth[u] - 1;
                int cur = u;
                while (cur > 0) {
                    const int d_m = tcur.depth[cur] - 1;
                    if (d_m >= 0 && d_m < 16) anc64[i * 16 + d_m] = cur - 1;
                    cur = tcur.parent[cur];
                }
            }
            DraftTopK res[4];
            if (!mtp_.draft_frontier_batch(p_slots, dst_slots, toks, mtp_deps, anc64, b, res, err)) return false;
            int admitted[16] = {};
            int n_adm = 0;
            policy_.apply_frontier_results(parents, res, b, em, pos0, admitted, &n_adm);
            prefetch_new_nodes();
            if (host_src && lk_.min_match > 0 && policy_.tree().n < room) {
                for (int ai = 0; ai < n_adm && policy_.tree().n < room; ++ai) {
                    const int slot = admitted[ai];
                    const Tree16Host& t2 = policy_.tree();
                    int ext[16], ext_len = 0;
                    int cur = slot;
                    while (cur > 0 && ext_len < 16) { ext[ext_len++] = t2.token_id[cur]; cur = t2.parent[cur]; }
                    for (int l = 0, r = ext_len - 1; l < r; ++l, --r) std::swap(ext[l], ext[r]);
                    int stmp[16], ssrc = kSrcMtp, smatch = 0;
                    const int ng = hd_->propose_after(ext, ext_len, room - t2.n, stmp, &ssrc, &smatch);
                    if (ng > 0) {
                        SuffixProposal sp_mid{};
                        sp_mid.count = std::min(ng, SuffixProposal::kMaxLen);
                        sp_mid.match_len = smatch;
                        sp_mid.is_numeric = (ssrc == kSrcNumeric);
                        for (int j = 0; j < sp_mid.count; ++j) sp_mid.toks[j] = stmp[j];
                        policy_.graft_suffix_chain(slot, sp_mid, em, pos0);
                        prefetch_new_nodes();
                    }
                }
            }
            if (n_adm <= 0) break;
        }
        const double draft_ms = std::chrono::duration<double, std::milli>(clk::now() - t_draft0).count();

        // 4. Post-draft exact pruning + HLD-DFS relabeling (guarantees max_gdn_slots <= 3)
        const Tree16Host& tr = policy_.finalize_and_prune(em, pos0);
        em.set_defer_cold_misses(false);
        const DynamicMtpPolicy::RoundSummary& sum = policy_.last_summary();
        const int N = tr.n;

        const auto t_ver0 = clk::now();
        int keep = 1;
        int next_tok = -1;
        int win_slots[16] = {};
        int committed_toks[16] = {};
        int produced[17] = {};
        int np = 0;
        bool is_tree_round = false;
        bool round_was_cold = false;

        if (N <= 1 || !eng_.window_ok(N)) {
            // Flat distribution fallback: graphed single-token decode + GPU radix sampler + graphed MTP N=1 step+seed!
            if (!round_sampled) {
                if (!eng_.forward(&root_tok, 1, 1, nullptr, err, &next_tok)) return false;
                if (!mtp_.step_single_and_seed_dev(eng_.streams_dev(), eng_.argmax_dev(), pos0, next_tok, root_draft_, err)) return false;
                round_was_cold = mtp_.last_graph_was_cold();
            } else if (use_gpu_sample) {
                // Zero 993 KiB D2H + zero CPU make_dist: compute logits on GPU, sample N=1 on GPU, run graphed MTP step+seed!
                const int cs_k = (!round_sp.has_penalty() && round_sp.top_k >= 1 && round_sp.top_k <= 64) ? round_sp.top_k : 0;
                eng_.set_lm_head_cs_topk(cs_k);
                const bool fwd_ok = eng_.forward(&root_tok, 1, 1, nullptr, err, nullptr);
                eng_.set_lm_head_cs_topk(0);
                if (!fwd_ok) return false;
                double u_rand[32] = {};
                std::uniform_real_distribution<double> udist(0.0, 1.0);
                u_rand[gpu::SpecGpuSamplerWs::kMaxN] = udist(rng);
                if (gpu::spec_sample_window_gpu(gpu_ws, eng_.logits_dev(), V, 1, &root_tok,
                                                round_sp.temperature, round_sp.top_k, round_sp.top_p, round_sp.min_p,
                                                round_sp.has_penalty(), round_sp.pen_repeat, round_sp.pen_freq, round_sp.pen_present,
                                                round_sp.pen_last_n, round_sp.pen_from, seq, scratch, pen_host, u_rand,
                                                eng_.keep_dev(), eng_.argmax_dev(), eng_.stream())) {
                    if (!mtp_.step_single_and_seed_dev(eng_.streams_dev(), eng_.argmax_dev(), pos0, next_tok, root_draft_, err)) return false;
                    round_was_cold = mtp_.last_graph_was_cold();
                } else {
                    if (lg_single.size() < static_cast<size_t>(V)) lg_single.resize(static_cast<size_t>(V));
                    if (!eng_.spec_logits(lg_single.data(), 1, err)) return false;
                    make_dist(lg_single.data(), V, round_sp, seq, copy, scratch, dist);
                    next_tok = dist.draw(rng);
                    if (!mtp_.step(eng_.streams_dev(), &next_tok, 1, std::max(0, pos0 - mtp_.pos_offset()), nullptr, err)) return false;
                    if (!mtp_.draft_seed_root(eng_.pos(), root_draft_, err)) return false;
                    round_was_cold = true;
                }
            } else {
                const int cs_k = (!round_sp.has_penalty() && round_sp.top_k >= 1 && round_sp.top_k <= 64) ? round_sp.top_k : 0;
                eng_.set_lm_head_cs_topk(cs_k);
                const bool fwd_ok = eng_.forward(&root_tok, 1, 1, &lg_single, err, nullptr);
                eng_.set_lm_head_cs_topk(0);
                if (!fwd_ok) return false;
                make_dist(lg_single.data(), V, round_sp, seq, copy, scratch, dist);
                next_tok = dist.draw(rng);
                if (!mtp_.step(eng_.streams_dev(), &next_tok, 1, std::max(0, pos0 - mtp_.pos_offset()), nullptr, err)) return false;
                if (!mtp_.draft_seed_root(eng_.pos(), root_draft_, err)) return false;
                round_was_cold = true;
            }
            em.flush_pending_la(4);
            mtp_pos_ = eng_.pos();
            keep = 1;
            win_slots[0] = 0;
            committed_toks[0] = root_tok;
            produced[np++] = next_tok;
            if (st) st->plain_fallback_rounds++;
        } else if (tr.is_linear) {
            // Linear verify path (fast graphed linear window + winning-path refresh)
            if (!round_sampled) {
                if (!eng_.spec_launch(tr.token_id, N, err, false)) return false;
                // GPU is busy running 40-layer verify (~55-75 ms): flush deferred cold Sec2 misses on CPU for free!
                em.flush_pending_la(8);
                if (!mtp_.refresh_and_sync_linear(eng_.spec_dev(), N, keep, next_tok, root_draft_, err)) return false;
            } else {
                if (!eng_.spec_launch(tr.token_id, N, err, true)) return false;
                em.flush_pending_la(8);
                bool gpu_done = false;
                if (use_gpu_sample) {
                    double u_rand[32] = {};
                    std::uniform_real_distribution<double> udist(0.0, 1.0);
                    for (int j = 0; j < N - 1; ++j) u_rand[j] = udist(rng);
                    for (int j = 0; j < N; ++j) u_rand[gpu::SpecGpuSamplerWs::kMaxN + j] = udist(rng);
                    if (gpu::spec_sample_window_gpu(gpu_ws, eng_.logits_dev(), V, N, tr.token_id,
                                                    round_sp.temperature, round_sp.top_k, round_sp.top_p, round_sp.min_p,
                                                    round_sp.has_penalty(), round_sp.pen_repeat, round_sp.pen_freq, round_sp.pen_present,
                                                    round_sp.pen_last_n, round_sp.pen_from, seq, scratch, pen_host, u_rand,
                                                    eng_.keep_dev(), eng_.argmax_dev(), eng_.stream())) {
                        if (!mtp_.commit_and_refresh_linear(eng_, N, keep, next_tok, root_draft_, err)) return false;
                        gpu_done = true;
                    }
                }
                if (!gpu_done) {
                    if (win_lg.size() < static_cast<size_t>(N) * V) win_lg.resize(static_cast<size_t>(N) * V);
                    if (!eng_.spec_logits(win_lg.data(), N, err)) return false;
                    spec_accept_sampled_host(win_lg.data(), N, V, tr.token_id, round_sp, seq, rng, copy, scratch, hist, keep, next_tok);
                    if (!eng_.spec_commit_keep(keep, next_tok, err)) return false;
                    int k_d = 0, nt_d = -1;
                    if (!mtp_.refresh_and_sync_linear(eng_.spec_dev(), N, k_d, nt_d, root_draft_, err)) return false;
                }
            }
            round_was_cold = eng_.spec_last_was_cold() || mtp_.last_graph_was_cold();
            eng_.spec_finish(keep);
            mtp_pos_ = eng_.pos();
            for (int i = 0; i < keep; ++i) {
                win_slots[i] = i;
                committed_toks[i] = tr.token_id[i];
            }
            for (int j = 0; j < keep - 1; ++j) produced[np++] = tr.token_id[1 + j];
            produced[np++] = next_tok;
            if (capture_ridx && eng_.commit_ridx_host()) {
                em.on_commit_ridx(eng_.commit_ridx_host(), committed_toks, keep);
            }
        } else {
            // Branching tree verify path (3-slot LDS GDN + union-KV QSA + k-ary lossless rejection + winning-path refresh)
            is_tree_round = true;
            const Q4Engine::TreeDev td = eng_.tree_dev();
            if (!round_sampled) {
                if (!eng_.spec_launch_tree(tr.token_id, tr.parent, tr.depth, tr.gdn_save, tr.gdn_load, &tr.anc[0][0], N, err, false)) return false;
                em.flush_pending_la(8);
                if (!mtp_.refresh_and_sync_tree(eng_.spec_dev(), td, N, keep, win_slots, next_tok, root_draft_, err)) return false;
            } else {
                if (!eng_.spec_launch_tree(tr.token_id, tr.parent, tr.depth, tr.gdn_save, tr.gdn_load, &tr.anc[0][0], N, err, true)) return false;
                em.flush_pending_la(8);
                bool gpu_done = false;
                if (use_gpu_sample) {
                    double u_rand[16] = {};
                    std::uniform_real_distribution<double> udist(0.0, 1.0);
                    for (int j = 0; j < 16; ++j) u_rand[j] = udist(rng);
                    if (gpu::spec_sample_tree_gpu(gpu_ws, eng_.logits_dev(), V, N, tr.token_id,
                                                  td.parent, td.anc, td.depth,
                                                  round_sp.temperature, round_sp.top_k, round_sp.top_p, round_sp.min_p,
                                                  round_sp.has_penalty(), round_sp.pen_repeat, round_sp.pen_freq, round_sp.pen_present,
                                                  round_sp.pen_last_n, round_sp.pen_from, seq, scratch, pen_host, u_rand,
                                                  td.win_slots, eng_.keep_dev(), eng_.argmax_dev(), td.bonus_tok, eng_.stream())) {
                        if (!eng_.spec_commit_tree_dev(err)) return false;
                        if (!mtp_.refresh_and_sync_tree(eng_.spec_dev(), td, N, keep, win_slots, next_tok, root_draft_, err)) return false;
                        gpu_done = true;
                    }
                }
                if (!gpu_done) {
                    if (win_lg.size() < static_cast<size_t>(N) * V) win_lg.resize(static_cast<size_t>(N) * V);
                    if (!eng_.spec_logits(win_lg.data(), N, err)) return false;
                    hist = seq;
                    int cur = 0;
                    keep = 0;
                    next_tok = -1;
                    win_slots[keep++] = 0;
                    for (int step = 0; step < N; ++step) {
                        int ch[4], nc = 0;
                        for (int u = 1; u < N && nc < 4; ++u) if (tr.parent[u] == cur) ch[nc++] = u;
                        make_dist(win_lg.data() + static_cast<size_t>(cur) * V, V, round_sp, hist, copy, scratch, dist);
                        if (nc == 0) { next_tok = dist.draw(rng); break; }
                        double rem = 1.0;
                        int acc_u = -1;
                        for (int ci = 0; ci < nc; ++ci) {
                            const double pc = dist.prob_of(tr.token_id[ch[ci]]);
                            const double p_cond = (rem > 1e-12) ? std::min(1.0, pc / rem) : 0.0;
                            const double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
                            if (u < p_cond) { acc_u = ch[ci]; break; }
                            rem -= pc;
                        }
                        if (acc_u >= 0) {
                            cur = acc_u;
                            win_slots[keep++] = cur;
                            hist.push_back(tr.token_id[cur]);
                        } else {
                            double z = 0.0;
                            for (int i = 0; i < dist.n; ++i) {
                                bool skip = false;
                                for (int ci = 0; ci < nc; ++ci) if (dist.idx[i] == tr.token_id[ch[ci]]) skip = true;
                                if (!skip) z += dist.pr[i];
                            }
                            if (z <= 0.0) {
                                next_tok = dist.idx[0];
                            } else {
                                double r = std::uniform_real_distribution<double>(0.0, z)(rng);
                                int last = dist.idx[0];
                                for (int i = 0; i < dist.n; ++i) {
                                    bool skip = false;
                                    for (int ci = 0; ci < nc; ++ci) if (dist.idx[i] == tr.token_id[ch[ci]]) skip = true;
                                    if (skip) continue;
                                    last = dist.idx[i];
                                    r -= dist.pr[i];
                                    if (r <= 0.0) break;
                                }
                                next_tok = last;
                            }
                            break;
                        }
                    }
                    for (int i = keep; i < 16; ++i) win_slots[i] = 0;
                    if (!cu_ok(cudaMemcpyAsync(eng_.keep_dev(), &keep, sizeof(int), cudaMemcpyHostToDevice, eng_.stream()), "tree keep H2D", err) ||
                        !cu_ok(cudaMemcpyAsync(td.win_slots, win_slots, 16 * sizeof(int), cudaMemcpyHostToDevice, eng_.stream()), "tree slots H2D", err) ||
                        !cu_ok(cudaMemcpyAsync(td.bonus_tok, &next_tok, sizeof(int), cudaMemcpyHostToDevice, eng_.stream()), "tree bonus H2D", err))
                        return false;
                    if (!eng_.spec_commit_tree_dev(err)) return false;
                    int k_d = 0, nt_d = -1, ws_d[16] = {};
                    if (!mtp_.refresh_and_sync_tree(eng_.spec_dev(), td, N, k_d, ws_d, nt_d, root_draft_, err)) return false;
                }
            }
            round_was_cold = eng_.spec_last_was_cold() || mtp_.last_graph_was_cold();
            eng_.spec_finish_tree(win_slots, keep);
            mtp_pos_ = eng_.pos();
            for (int i = 0; i < keep; ++i) committed_toks[i] = tr.token_id[win_slots[i]];
            for (int j = 0; j < keep - 1; ++j) produced[np++] = tr.token_id[win_slots[1 + j]];
            produced[np++] = next_tok;
            if (capture_ridx && eng_.commit_ridx_host()) {
                em.on_commit_ridx(eng_.commit_ridx_host(), committed_toks, keep);
            }
        }

        const double ver_plus_ref_ms = std::chrono::duration<double, std::milli>(clk::now() - t_ver0).count();
        const double round_ms = std::chrono::duration<double, std::milli>(clk::now() - t_round0).count();
        const float est_ref_ms = policy_.cost_model().predict_refresh_ms(static_cast<float>(keep));
        // Never let cold non-graphed / capture rounds pollute VerifyCostModel::latency_scale or lambda!
        const float obs_round_ms = round_was_cold ? -1.0f : static_cast<float>(round_ms);
        const float obs_ver_ms = (!round_was_cold && N >= 2 && ver_plus_ref_ms > est_ref_ms + 5.0f)
                                     ? static_cast<float>(ver_plus_ref_ms - est_ref_ms)
                                     : -1.0f;
        policy_.observe_round(keep, N, obs_round_ms, obs_ver_ms);

        if (st) {
            ++st->rounds;
            st->verify_ms += ver_plus_ref_ms;
            st->mtp_ms += draft_ms;
            st->tokens += keep;
            st->width_sum += N;
            st->max_n_seen = std::max(st->max_n_seen, N);
            st->mtp_batch_calls += sum.mtp_batch_calls;
            st->mtp_rows_drafted += sum.mtp_rows_drafted;
            st->pruned_nodes += sum.pruned_nodes;
            st->expert_model_tier = static_cast<int>(em.active_tier());
            if (is_tree_round) {
                ++st->tree_rounds;
                bool took_branch = false;
                for (int i = 1; i < keep; ++i) {
                    if (tr.sib_rank[win_slots[i]] > 0) { took_branch = true; break; }
                }
                if (took_branch) ++st->branch_taken_rounds;
            }
            if (N >= 2) {
                for (int j = 0; j < keep - 1 && j < 16; ++j) {
                    st->accepted[j]++;
                    st->tried[j]++;
                }
                const int leaf = win_slots[keep - 1];
                bool had_child = false;
                for (int u = 1; u < N; ++u) if (tr.parent[u] == leaf) { had_child = true; break; }
                if (had_child && keep - 1 < 16) st->tried[keep - 1]++;
            }
            const int src = (sum.suffix_nodes_admitted > 0 && sum.mtp_rows_drafted == 0) ? kSrcLookup : kSrcMtp;
            st->src_rounds[src]++;
            st->src_drafted[src] += std::max(0, N - 1);
            st->src_accepted[src] += keep - 1;
            if (src != kSrcMtp) { st->ext_rounds++; st->ext_drafted += std::max(0, N - 1); st->ext_accepted += keep - 1; }
        }

        const float temp_before = phase_fsm.active_temp();
        bool stop = false;
        int emitted_now = 0;
        for (int i = 0; i < np; ++i) {
            if (!stop && made < limit) {
                ++made;
                ++emitted_now;
                if (st) ++st->emitted;
                seq.push_back(produced[i]);
                phase_fsm.observe(produced[i]);
                if (!emit(produced[i])) stop = true;
            }
        }
        if (mtp_.using_adaptive_vocab() && emitted_now > 0) {
            // Track OOV tokens from committed_toks[0..keep-1] + emitted bonus token and promote promptly (threshold 4).
            for (int i = 0; i < keep; ++i) {
                const int ct = committed_toks[i];
                if (!mtp_.is_vocab_token_active(ct)) {
                    turn_had_oov = true;
                    if (oov_n < 64) oov_buf[oov_n++] = ct;
                }
            }
            if (emitted_now == np && next_tok >= 0 && !mtp_.is_vocab_token_active(next_tok)) {
                turn_had_oov = true;
                if (oov_n < 64) oov_buf[oov_n++] = next_tok;
            }
            mtp_.observe_vocab_tokens(produced, emitted_now);
            if (oov_n >= 4) {
                if (!mtp_.warm_seed_vocab(oov_buf, oov_n, -1, 32, err)) return false;
                oov_n = 0;
            }
        }
        if (stop) {
            // If emit() stopped on a drafted EOS leaf (discarding post-EOS bonus next_tok), invalidate MTP KV sync
            // so the next multi-turn PREFILL cleanly catches up without the discarded post-EOS token in MTP KV.
            if (emitted_now < np) {
                mtp_pos_ = -1;
                have_root_draft_ = false;
            }
            finish_vocab_turn();
            end = DecodeEnd::Stopped;
            return true;
        }
        if (phase_fsm.active_temp() != temp_before) {
            policy_.on_temperature_change(phase_fsm.active_temp());
        }
    }
    finish_vocab_turn();
    return true;
}

// ------------------------------------------------------------------------------------------------ CLI loop
bool spec_generate_dynamic(Q4Engine& eng, Q4Mtp& mtp, const int* prompt, int P, int gen,
                           const DynamicMtpCfg& dcfg, const LookupCfg& lk, const SpecSampling& sp,
                           std::vector<int>& out, SpecStats& st, std::string& err, bool force_host) {
    using clk = std::chrono::steady_clock;
    auto ms = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    if (P < 1) { err = "spec_generate_dynamic: P >= 1"; return false; }
    st = SpecStats();
    st.K = std::clamp(dcfg.max_n - 1, 1, 15);
    out.clear();
    eng.reset();
    mtp.reset();
    const int V = eng.vocab(), maxt = eng.opt.max_tokens;
    PhaseTempFsm fsm{sp.temperature, sp.post_temp, sp.think_start_id, sp.think_end_id, sp.in_think != 0};
    SpecSampling first_sp = sp;
    first_sp.temperature = fsm.active_temp();
    const bool first_sampled = force_host || first_sp.temperature > 0.0f || first_sp.has_penalty();
    std::mt19937_64 rng(sp.seed ? sp.seed : 1);
    std::vector<float> lg, copy;
    std::vector<int> scratch;
    std::vector<int> seq(prompt, prompt + P);
    SpecDecoder dec(eng, mtp);
    dec.force_host = force_host;
    if (lk.enabled()) dec.set_lookup(lk, static_cast<size_t>(eng.opt.max_ctx) + 4096);
    dec.set_dynamic(dcfg);
    int cur = -1;
    Dist dist;
    for (int done = 0; done < P;) {
        const int n = std::min(maxt, P - done);
        const bool last = done + n == P;
        if (!last) eng.hint_next(prompt + done + n, std::min(maxt, P - done - n));
        int am0 = -1;
        if (!eng.forward(prompt + done, n, last ? 1 : 0, (last && first_sampled) ? &lg : nullptr, err, (last && !first_sampled) ? &am0 : nullptr)) return false;
        if (last) {
            if (first_sampled) {
                make_dist(lg.data(), V, first_sp, seq, copy, scratch, dist);
                cur = dist.draw(rng);
            } else {
                cur = am0;
            }
            if (!dec.start(prompt + done, n, done, cur, err)) return false;
        } else if (!dec.chunk(prompt + done, n, done, prompt[done + n], err)) {
            return false;
        }
        done += n;
    }
    const auto t_start = clk::now();
    seq.push_back(cur);
    out.push_back(cur);
    fsm.observe(cur);
    int made = 1;
    SpecSampling dec_sp = sp;
    dec_sp.in_think = fsm.in_think ? 1 : 0;
    SpecDecoder::DecodeEnd end = SpecDecoder::DecodeEnd::Done;
    if (!dec.decode(seq, made, gen, dec_sp, rng, [&](int t) { fsm.observe(t); out.push_back(t); return true; }, nullptr, &st, end, err)) return false;
    while (end == SpecDecoder::DecodeEnd::NeedPlain && made < gen) {
        if (eng.pos() + 1 > eng.opt.max_ctx) { err = "spec_generate_dynamic: context full"; return false; }
        SpecSampling plain_sp = sp;
        plain_sp.temperature = fsm.active_temp();
        const bool plain_sampled = force_host || plain_sp.temperature > 0.0f || plain_sp.has_penalty();
        int nxt = -1;
        if (!plain_sampled) {
            if (!eng.forward(&seq.back(), 1, 1, nullptr, err, &nxt)) return false;
        } else {
            if (!eng.forward(&seq.back(), 1, 1, &lg, err)) return false;
            make_dist(lg.data(), V, plain_sp, seq, copy, scratch, dist);
            nxt = dist.draw(rng);
        }
        seq.push_back(nxt);
        out.push_back(nxt);
        fsm.observe(nxt);
        ++made;
    }
    st.emitted = static_cast<long>(out.size());
    st.total_ms = ms(t_start, clk::now());
    return true;
}

bool tree_verify_selftest(Q4Engine& eng, std::string& report) {
    std::string err;
    report.clear();
    if (!eng.window_ok(12)) {
        report = "tree-selftest: window_ok(12) is false (enable graph mode)\n";
        return false;
    }
    const int V = eng.vocab();
    const int prompt[6] = {151644, 8948, 198, 2610, 525, 264};
    auto prefill6 = [&](int& root_tok) -> bool {
        eng.reset();
        return eng.forward(prompt, 6, 1, nullptr, err, &root_tok);
    };

    int root_tok = -1;
    if (!prefill6(root_tok)) { report = "tree-selftest prefill: " + err + "\n"; return false; }
    // Collect 5 greedy steps from root_tok so Arm A is the exact greedy winning branch.
    int gt[6] = {root_tok, 0, 0, 0, 0, 0};
    for (int i = 0; i < 5; ++i) {
        int nxt = -1;
        if (!eng.forward(&gt[i], 1, 1, nullptr, err, &nxt)) { report = "tree-selftest gt: " + err + "\n"; return false; }
        gt[i + 1] = nxt;
    }

    // Build a 12-node 4-arm branching tree:
    //   0 (root) -> 1 (a1=gt[1]) -> 2 (a2=gt[2]) -> 3 (a3=gt[3]) -> 4 (a4=gt[4])  [Arm A, greedy]
    //            -> 5 (b1)       -> 6 (b2)       -> 7 (b3)                       [Arm B, root split]
    //                                            -> 11 (d3)                      [Arm D, split at b2]
    //            (from 1)        -> 8 (c2)       -> 9 (c3)       -> 10 (c4)      [Arm C, depth-1 split]
    Tree16Host tr;
    tr.clear();
    tr.n = 12;
    const int toks_raw[12] = {
        root_tok,
        gt[1], gt[2], gt[3], gt[4],
        (gt[1] + 17) % 30000, 1234, 5678,
        (gt[2] + 29) % 30000, 4321, 8765,
        9999
    };
    const int par_raw[12] = {-1, 0, 1, 2, 3, 0, 5, 6, 1, 8, 9, 6};
    for (int i = 0; i < 12; ++i) {
        tr.token_id[i] = toks_raw[i];
        tr.parent[i] = par_raw[i];
    }
    tr.finalize_hld_dfs(4, 3);

    // Map original node index -> HLD-DFS relabeled slot (tokens are unique unless unlikely collision, match via parent+tok).
    int orig_to_slot[12];
    for (int i = 0; i < 12; ++i) orig_to_slot[i] = -1;
    orig_to_slot[0] = 0;
    for (int i = 1; i < 12; ++i) {
        const int p_slot = orig_to_slot[par_raw[i]];
        for (int s = 1; s < 12; ++s) {
            if (tr.parent[s] == p_slot && tr.token_id[s] == toks_raw[i]) { orig_to_slot[i] = s; break; }
        }
    }

    // Run sequential N=1 reference along Arm A, Arm B, and Arm C
    auto run_seq_arm = [&](const int* orig_path, int len, std::vector<std::vector<float>>& lgs, std::vector<int>& ams,
                           int& post_am, std::vector<float>& post_lg) -> bool {
        int r0 = -1;
        if (!prefill6(r0)) return false;
        {
            ScopedAllowHostAlloc allow_test_ref;
            lgs.resize(static_cast<size_t>(len));
            for (int k = 0; k < len; ++k) lgs[k].reserve(static_cast<size_t>(V));
            ams.resize(static_cast<size_t>(len));
            post_lg.reserve(static_cast<size_t>(V));
        }
        for (int k = 0; k < len; ++k) {
            const int tk = toks_raw[orig_path[k]];
            if (!eng.forward(&tk, 1, 1, &lgs[k], err, &ams[k])) return false;
        }
        const int bonus = ams[len - 1];
        if (!eng.forward(&bonus, 1, 1, &post_lg, err, &post_am)) return false;
        return true;
    };

    const int armA[5] = {0, 1, 2, 3, 4};
    const int armB[4] = {0, 5, 6, 7};
    const int armC[5] = {0, 1, 8, 9, 10};
    std::vector<std::vector<float>> ref_lgA, ref_lgB, ref_lgC;
    std::vector<int> ref_amA, ref_amB, ref_amC;
    int ref_postA = -1, ref_postB = -1, ref_postC = -1;
    std::vector<float> ref_post_lgA, ref_post_lgB, ref_post_lgC;
    if (!run_seq_arm(armA, 5, ref_lgA, ref_amA, ref_postA, ref_post_lgA) ||
        !run_seq_arm(armB, 4, ref_lgB, ref_amB, ref_postB, ref_post_lgB) ||
        !run_seq_arm(armC, 5, ref_lgC, ref_amC, ref_postC, ref_post_lgC)) {
        report = "tree-selftest seq ref: " + err + "\n";
        return false;
    }

    auto max_diff_and_am = [&](const float* a, const float* b, float& max_abs, double& cos_sim, int& am_a) {
        max_abs = 0.0f;
        am_a = 0;
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (int i = 0; i < V; ++i) {
            if (a[i] > a[am_a]) am_a = i;
            const float d = std::fabs(a[i] - b[i]);
            if (d > max_abs) max_abs = d;
            dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
            na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
            nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
        }
        cos_sim = (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 0.0;
    };

    const bool exact_mode = (eng.halo_mode() != 2);
    bool all_ok = (tr.max_gdn_slots <= 3);
    char buf[256];
    auto append_report = [&](const char* s) { ScopedAllowHostAlloc allow_rep; report += s; };
    std::snprintf(buf, sizeof buf, "tree-selftest (%s): N=12 max_gdn_slots=%d (limit 3) %s\n",
                  exact_mode ? "exact" : "fast", tr.max_gdn_slots, tr.max_gdn_slots <= 3 ? "ok" : "FAIL");
    append_report(buf);

    // 0. Linear-Tree (N=12) vs Linear spec_launch(N=12): verifies 0-drift parity of tree kernels vs linear kernels in BOTH fast & exact modes!
    // Run BEFORE the branching tree launch so the branching tree remains the active pending window for Arm B commit below!
    {
        Tree16Host lin_tr;
        lin_tr.clear();
        lin_tr.n = 12;
        for (int i = 0; i < 12; ++i) {
            lin_tr.token_id[i] = (i < 5) ? toks_raw[i] : (2000 + 37 * i);
            lin_tr.parent[i] = i - 1;
        }
        lin_tr.finalize_hld_dfs(4, 3);
        std::vector<float> lg_lin, lg_ltr;
        {
            ScopedAllowHostAlloc allow_test_ref;
            lg_lin.resize(static_cast<size_t>(12) * V);
            lg_ltr.resize(static_cast<size_t>(12) * V);
        }
        if (!prefill6(root_tok) || !eng.spec_launch(lin_tr.token_id, 12, err, true) || !eng.spec_logits(lg_lin.data(), 12, err) ||
            !eng.spec_commit_keep(1, lin_tr.token_id[1], err)) {
            ScopedAllowHostAlloc allow_rep;
            report += "tree-selftest linear ref failed: " + err + "\n";
            return false;
        }
        eng.spec_finish(1);
        if (!prefill6(root_tok) ||
            !eng.spec_launch_tree(lin_tr.token_id, lin_tr.parent, lin_tr.depth, lin_tr.gdn_save, lin_tr.gdn_load, &lin_tr.anc[0][0], 12, err, true) ||
            !eng.spec_logits(lg_ltr.data(), 12, err)) {
            ScopedAllowHostAlloc allow_rep;
            report += "tree-selftest linear-tree failed: " + err + "\n";
            return false;
        }
        float worst_lt = 0.0f;
        double min_cos_lt = 1.0;
        int am_lt = 0;
        for (int r = 0; r < 12; ++r) {
            float md = 0.0f; double cs = 0.0; int am1 = -1, am2 = 0;
            max_diff_and_am(lg_ltr.data() + static_cast<size_t>(r) * V, lg_lin.data() + static_cast<size_t>(r) * V, md, cs, am1);
            for (int i = 1; i < V; ++i) if (lg_lin[static_cast<size_t>(r) * V + i] > lg_lin[static_cast<size_t>(r) * V + am2]) am2 = i;
            if (md > worst_lt) worst_lt = md;
            if (cs < min_cos_lt) min_cos_lt = cs;
            if (am1 == am2) ++am_lt;
        }
        // Fast mode: tree & linear share identical BF16x2 GDN + WMMA kernels -> bit-exact (<1e-4).
        // Exact mode: tree uses 4-way FP32 tree reduction vs gdn_step_norm_multi -> 12/12 argmax & cos > 0.9999.
        const bool ok_lt = (am_lt == 12) && (exact_mode ? (min_cos_lt > 0.9999) : (worst_lt < 1e-4f));
        all_ok = all_ok && ok_lt;
        std::snprintf(buf, sizeof buf, "  linear-tree vs spec_launch (N=12): argmax %d/12, max_logit_diff=%.6f, min_cos=%.6f -> %s\n",
                      am_lt, worst_lt, min_cos_lt, ok_lt ? "ok" : "FAIL");
        append_report(buf);
    }

    // Run tree verify in sampled mode (all 12 logits rows) and compare every arm node vs N=1 reference!
    if (!prefill6(root_tok)) { ScopedAllowHostAlloc a; report = "tree-selftest prefill2: " + err + "\n"; return false; }
    if (!eng.spec_launch_tree(tr.token_id, tr.parent, tr.depth, tr.gdn_save, tr.gdn_load, &tr.anc[0][0], 12, err, true)) {
        ScopedAllowHostAlloc a;
        report = "tree-selftest spec_launch_tree(sample): " + err + "\n";
        return false;
    }
    std::vector<float> tree_lg;
    { ScopedAllowHostAlloc allow_test_ref; tree_lg.resize(static_cast<size_t>(12) * V); }
    if (!eng.spec_logits(tree_lg.data(), 12, err)) { ScopedAllowHostAlloc a; report = "tree-selftest spec_logits: " + err + "\n"; return false; }

    auto check_arm = [&](const char* name, const int* orig_path, int len,
                         const std::vector<std::vector<float>>& ref_lgs, const std::vector<int>& ref_ams) {
        float worst = 0.0f;
        double min_cos = 1.0;
        int am_ok = 0;
        for (int k = 0; k < len; ++k) {
            const int s = orig_to_slot[orig_path[k]];
            float md = 0.0f;
            double cs = 0.0;
            int am = -1;
            max_diff_and_am(tree_lg.data() + static_cast<size_t>(s) * V, ref_lgs[k].data(), md, cs, am);
            if (md > worst) worst = md;
            if (cs < min_cos) min_cos = cs;
            if (am == ref_ams[k]) ++am_ok;
        }
        const bool ok = exact_mode ? ((am_ok == len) && (worst < 0.05f)) : (min_cos > 0.99);
        all_ok = all_ok && ok;
        std::snprintf(buf, sizeof buf, "  arm %s (%d nodes): argmax %d/%d, max_logit_diff=%.5f, min_cos=%.6f -> %s\n",
                      name, len, am_ok, len, worst, min_cos, ok ? "ok" : "FAIL");
        append_report(buf);
    };
    check_arm("A (greedy)", armA, 5, ref_lgA, ref_amA);
    check_arm("B (root-split)", armB, 4, ref_lgB, ref_amB);
    check_arm("C (depth1-split)", armC, 5, ref_lgC, ref_amC);

    // Commit NON-PRIMARY sibling Arm B via spec_commit_tree_dev + spec_finish_tree and check post-commit N=1 parity!
    int b_slots[16] = {};
    for (int k = 0; k < 4; ++k) b_slots[k] = orig_to_slot[armB[k]];
    const int keep_b = 4;
    const int bonus_b = ref_amB[3];
    const Q4Engine::TreeDev td = eng.tree_dev();
    if (!cu_ok(cudaMemcpyAsync(eng.keep_dev(), &keep_b, sizeof(int), cudaMemcpyHostToDevice, eng.stream()), "selftest keepB H2D", err) ||
        !cu_ok(cudaMemcpyAsync(td.win_slots, b_slots, sizeof(b_slots), cudaMemcpyHostToDevice, eng.stream()), "selftest slotsB H2D", err) ||
        !cu_ok(cudaMemcpyAsync(td.bonus_tok, &bonus_b, sizeof(int), cudaMemcpyHostToDevice, eng.stream()), "selftest bonusB H2D", err) ||
        !eng.spec_commit_tree_dev(err)) {
        ScopedAllowHostAlloc a;
        report += "tree-selftest commit Arm B failed: " + err + "\n";
        return false;
    }
    eng.spec_finish_tree(b_slots, keep_b);
    std::vector<float> post_lgB;
    { ScopedAllowHostAlloc a; post_lgB.reserve(static_cast<size_t>(V)); }
    int post_amB = -1;
    if (!eng.forward(&bonus_b, 1, 1, &post_lgB, err, &post_amB)) {
        ScopedAllowHostAlloc a;
        report += "tree-selftest post-commit B forward failed: " + err + "\n";
        return false;
    }
    float post_mdB = 0.0f;
    double post_cosB = 0.0;
    int post_am_chk = -1;
    max_diff_and_am(post_lgB.data(), ref_post_lgB.data(), post_mdB, post_cosB, post_am_chk);
    const bool okB = exact_mode ? ((post_amB == ref_postB) && (post_mdB < 0.05f)) : ((post_amB == ref_postB) && (post_cosB > 0.99));
    all_ok = all_ok && okB;
    std::snprintf(buf, sizeof buf, "  commit Arm B (sibling branch) + next N=1: argmax %d==%d, max_logit_diff=%.5f, cos=%.6f -> %s\n",
                  post_amB, ref_postB, post_mdB, post_cosB, okB ? "ok" : "FAIL");
    append_report(buf);

    // Test greedy auto-accept + commit (spec_launch_tree sample=false): run 3 times (eager, capture, replay) and assert exact determinism!
    std::vector<float> eager_post_lgA, post_lgA;
    { ScopedAllowHostAlloc a; eager_post_lgA.reserve(static_cast<size_t>(V)); post_lgA.reserve(static_cast<size_t>(V)); }
    int eager_keep = 0, eager_bonus = -1, eager_post = -1;
    for (int pass = 0; pass < 3; ++pass) {
        if (!prefill6(root_tok)) { ScopedAllowHostAlloc a; report += "tree-selftest prefill3: " + err + "\n"; return false; }
        if (!eng.spec_launch_tree(tr.token_id, tr.parent, tr.depth, tr.gdn_save, tr.gdn_load, &tr.anc[0][0], 12, err, false)) {
            ScopedAllowHostAlloc a;
            report += "tree-selftest greedy pass " + std::to_string(pass) + ": " + err + "\n";
            return false;
        }
        int g_keep = 0, g_bonus = -1, g_slots[16] = {};
        if (!cu_ok(cudaMemcpyAsync(&g_keep, eng.keep_dev(), sizeof(int), cudaMemcpyDeviceToHost, eng.stream()), "selftest g_keep", err) ||
            !cu_ok(cudaMemcpyAsync(&g_bonus, td.bonus_tok, sizeof(int), cudaMemcpyDeviceToHost, eng.stream()), "selftest g_bonus", err) ||
            !cu_ok(cudaMemcpyAsync(g_slots, td.win_slots, sizeof(g_slots), cudaMemcpyDeviceToHost, eng.stream()), "selftest g_slots", err) ||
            !cu_ok(cudaStreamSynchronize(eng.stream()), "selftest sync", err)) {
            ScopedAllowHostAlloc a;
            report += "tree-selftest greedy D2H: " + err + "\n";
            return false;
        }
        eng.spec_finish_tree(g_slots, g_keep);
        post_lgA.clear();
        int post_amA = -1;
        if (!eng.forward(&g_bonus, 1, 1, &post_lgA, err, &post_amA)) {
            ScopedAllowHostAlloc a;
            report += "tree-selftest post-commit A forward: " + err + "\n";
            return false;
        }
        float post_mdA = 0.0f, det_diff = 0.0f;
        double post_cosA = 0.0, det_cos = 1.0;
        int dummy_am = -1;
        max_diff_and_am(post_lgA.data(), ref_post_lgA.data(), post_mdA, post_cosA, dummy_am);
        if (pass == 0) {
            eager_post_lgA.assign(post_lgA.begin(), post_lgA.end());
            eager_keep = g_keep;
            eager_bonus = g_bonus;
            eager_post = post_amA;
        } else {
            max_diff_and_am(post_lgA.data(), eager_post_lgA.data(), det_diff, det_cos, dummy_am);
        }
        bool slots_ok = (g_keep == 5);
        for (int k = 0; k < 5 && slots_ok; ++k) if (g_slots[k] != orig_to_slot[armA[k]]) slots_ok = false;
        const bool det_ok = (pass == 0) || (g_keep == eager_keep && g_bonus == eager_bonus && post_amA == eager_post && det_diff < 1e-4f);
        const bool okA = exact_mode
                             ? (slots_ok && g_bonus == ref_amA[4] && post_amA == ref_postA && post_mdA < 0.05f && det_ok)
                             : (slots_ok && post_amA == ref_postA && det_ok);
        all_ok = all_ok && okA;
        std::snprintf(buf, sizeof buf, "  greedy auto-accept pass %d (%s): keep=%d/5 bonus=%d post=%d==%d cos=%.6f det_diff=%.6f -> %s\n",
                      pass, pass == 0 ? "eager" : (pass == 1 ? "capture" : "replay"),
                      g_keep, g_bonus, post_amA, ref_postA, post_cosA, det_diff, okA ? "ok" : "FAIL");
        append_report(buf);
    }
    eng.reset();
    return all_ok;
}

}  // namespace strata::q4lite
