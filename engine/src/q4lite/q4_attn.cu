// src/q4lite/q4_attn.cu - QSA attention for Qwen4-35B-A3B on gfx1103 HIP (tiled FP16 WMMA FlashAttention for prefill,
// WMMA QSA block scorer, exact-union shared-KV verify attention, graph-capturable decode/window/tree paths).
#include "q4_attn.hpp"
#include "q4_halo.hpp"
#include "q4/runtime_config.hpp"
#include "q4_qsa_two_pass.cuh"
#include "q4/kfd_replay.hpp"
#include "q4/mem_pool.hpp"

#include "strata/core/geometry.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/kv_fp8.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/rope.hpp"
#include "strata/kernels/rope_scaling.hpp"

#include <cuda_fp16.h>

#include <algorithm>
#include <cfloat>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace strata::q4lite {
namespace K = strata::kernels;
namespace {

constexpr float kEps = 1e-6f;
constexpr int kTail = 3;   // ixb - 1

inline size_t al16(size_t x) { return (x + 15) & ~size_t(15); }

float* g_cos = nullptr;
float* g_sin = nullptr;
bool g_rope_from_pool = false;

bool shape_ok(const AttnShape& s, std::string& err) {
    const auto& g = strata::core::kCompiledGeometry;
    if (s.nh != g.n_head || s.nkv != g.n_head_kv || s.hd != g.head_dim || s.n_rot != g.n_rot || s.ixh != g.idx_q_heads || s.ixd != g.idx_key_dim ||
        s.ixb != g.idx_block || s.ix_budget != g.idx_top_k) {
        err = "attn: the shape differs from the compiled geometry (core/geometry.hpp)";
        return false;
    }
    return true;
}
bool launch_ok(std::string& err, const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}

K::QsaShapes qshapes(const AttnShape& s) {
    K::QsaShapes q = K::qsa_real_shapes();   // page_size 4
    q.n_head = s.nh; q.n_head_kv = s.nkv; q.head_dim = s.hd; q.n_rot = s.n_rot;
    q.idx_n_head = s.ixh; q.idx_dim = s.ixd; q.idx_block = s.ixb; q.idx_top_k = s.ix_budget;
    return q;
}

// The prompt path's decode-kernel attention runs in batches of this many queries (the scratch holds that many queries'
// partials).  Default 32 (saves ~116 MiB per engine/MTP arena since prefill uses zero-scratch pf_fa_wmma;
// STRATA_HALO_Q4_ATTN_BATCH overrides, 32..1024).
int attn_batch_of(int max_n) {
    const int want = std::max(32, std::min(1024, halo_q4_env_sub_int("STRATA_HALO_Q4_ATTN_BATCH", 32)));
    return std::max(32, std::min(want, max_n));
}

#if defined(__HIPCC__)
// Single-pass exact FP32+DPP prefill INT8-KV attention + fused sigmoid output gate for gfx11 (G = 8, HD = 256).
// Eliminates split-K scratch partials (part_acc DRAM traffic), attn_merge_v2_kernel, 32x Q reload, 64-launch batch loop,
// and the separate gate_apply read/write round-trip, while preserving exact FP32 q.k and p.v arithmetic.
template <int M>
__device__ __forceinline__ float pf_shfl_x(float v) {
    const int x = __float_as_int(v);
    if constexpr (M == 16) return __int_as_float(__builtin_amdgcn_permlanex16(x, x, 0x76543210, 0xfedcba98, false, false));
    else return __int_as_float(__builtin_amdgcn_mov_dpp(x, 0x160 | M, 0xF, 0xF, false));
}
__device__ __forceinline__ float pf_warp_max(float v) {
    v = fmaxf(v, pf_shfl_x<16>(v)); v = fmaxf(v, pf_shfl_x<8>(v)); v = fmaxf(v, pf_shfl_x<4>(v));
    v = fmaxf(v, pf_shfl_x<2>(v));  v = fmaxf(v, pf_shfl_x<1>(v));
    return v;
}
__device__ __forceinline__ float pf_warp_sum(float v) {
    v += pf_shfl_x<16>(v); v += pf_shfl_x<8>(v); v += pf_shfl_x<4>(v);
    v += pf_shfl_x<2>(v);  v += pf_shfl_x<1>(v);
    return v;
}
// Exact reduce-scatter of 8 heads (G = 8) with pairing order xor 16, 8, 4, 2, 1 (bit-identical to reduce12).
// After reduction, lane (2 * h) for h = 0..7 holds the exact dot product of head h.
__device__ __forceinline__ float pf_reduce8(const float (&part)[8], int lane) {
    float r8[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) r8[i] = part[i] + pf_shfl_x<16>(part[i]);
    const bool b8 = (lane & 8) != 0;
    float r4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) r4[i] = (b8 ? r8[i + 4] : r8[i]) + pf_shfl_x<8>(b8 ? r8[i] : r8[i + 4]);
    const bool b4 = (lane & 4) != 0;
    float r2[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) r2[i] = (b4 ? r4[i + 2] : r4[i]) + pf_shfl_x<4>(b4 ? r4[i] : r4[i + 2]);
    const bool b2 = (lane & 2) != 0;
    const float r1 = (b2 ? r2[1] : r2[0]) + pf_shfl_x<2>(b2 ? r2[0] : r2[1]);
    return r1 + pf_shfl_x<1>(r1);
}
__device__ __forceinline__ void pf_load8_k_i8(const K::QsaAttnPools& p, long long row, int lane, float (&k8)[8]) {
    const float sc = __half2float(__ushort_as_half(__ldg(p.k_scale + row * 4 + (lane >> 3))));
    const uint2 pk = *reinterpret_cast<const uint2*>(p.k_q + row * 256 + lane * 8);
    k8[0] = static_cast<float>(static_cast<int8_t>(pk.x)) * sc;
    k8[1] = static_cast<float>(static_cast<int8_t>(pk.x >> 8)) * sc;
    k8[2] = static_cast<float>(static_cast<int8_t>(pk.x >> 16)) * sc;
    k8[3] = static_cast<float>(static_cast<int8_t>(pk.x >> 24)) * sc;
    k8[4] = static_cast<float>(static_cast<int8_t>(pk.y)) * sc;
    k8[5] = static_cast<float>(static_cast<int8_t>(pk.y >> 8)) * sc;
    k8[6] = static_cast<float>(static_cast<int8_t>(pk.y >> 16)) * sc;
    k8[7] = static_cast<float>(static_cast<int8_t>(pk.y >> 24)) * sc;
}
__device__ __forceinline__ float pf_load1_v_i8(const K::QsaAttnPools& p, long long row, int d) {
    const float sc = __half2float(__ushort_as_half(__ldg(p.v_scale + row * 4 + (d >> 6))));
    return static_cast<float>(__ldg(p.v_q + row * 256 + d)) * sc;
}

template <int NC>
__global__ void __launch_bounds__(256) k_q4_prefill_attn_i8(const float* __restrict__ q, K::QsaAttnPools p,
                                                            const int32_t* __restrict__ ids, const int32_t* __restrict__ steps,
                                                            const float* __restrict__ q_proj, float* __restrict__ part_acc,
                                                            float* __restrict__ out,
                                                            int n_kv_heads, int page_size, int cap, int max_chunks,
                                                            long long scratch_stride) {
    constexpr int G = 8;
    constexpr int HD = 256;
    constexpr int CHUNK = 64;
    constexpr int WARPS = 8;
    constexpr int MAX_CHUNKS = 36;
    constexpr float kScale = 0.0625f;   // 1 / sqrt(256)
    __shared__ __align__(16) float sq[G][HD];
    __shared__ float sp[G][CHUNK];
    __shared__ __align__(16) float spt[CHUNK][G];
    __shared__ long long srow[CHUNK];
    __shared__ float sm_c[G][MAX_CHUNKS];
    __shared__ float sl_c[G][MAX_CHUNKS];

    const int qi = static_cast<int>(blockIdx.x);
    const int kvh = static_cast<int>(blockIdx.y);
    const int t = static_cast<int>(threadIdx.x);
    const int lane = t & 31, warp = t >> 5;
    const int n_head = n_kv_heads * G;
    const int n_ids = __ldg(steps + static_cast<size_t>(qi) * K::kStepCount + K::kStepWidth);

    const size_t q_base = (static_cast<size_t>(qi) * n_head + static_cast<size_t>(kvh) * G) * (2 * HD);
    const size_t o_base = (static_cast<size_t>(qi) * n_head + static_cast<size_t>(kvh) * G) * HD;
    if (n_ids <= 0) {
#pragma unroll
        for (int h = 0; h < G; ++h) out[o_base + static_cast<size_t>(h) * HD + t] = 0.0f;
        return;
    }

    const float* qr = q + (static_cast<size_t>(qi) * n_head + static_cast<size_t>(kvh) * G) * HD;
    const int32_t* idr = ids + static_cast<size_t>(qi) * cap;
    float* pa_base = part_acc + static_cast<size_t>(qi) * static_cast<size_t>(scratch_stride) +
                     static_cast<size_t>(kvh) * static_cast<size_t>(max_chunks) * G * HD;

    for (int i = t; i < G * HD; i += 256) sq[i >> 8][i & 255] = qr[i];
    __syncthreads();

    const int hd = lane >> 1;   // lane 2*h holds head h for h = 0..7
    const int n_chunks = min(max_chunks, (n_ids + CHUNK - 1) / CHUNK);
    float cacc[G];
    for (int ci = 0; ci < n_chunks; ++ci) {
        const int c0 = ci * CHUNK;
        const int n_here = min(CHUNK, n_ids - c0);
        if (t < CHUNK) {
            long long r = -1;
            if (t < n_here) {
                const int cell = __ldg(idr + c0 + t);
                const long long page = static_cast<long long>(__ldg(p.page_table + cell / page_size));
                if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
            }
            srow[t] = r;
        }
        __syncthreads();

        // Scores: 8 warps x (CHUNK/WARPS / NC passes of NC cells) = 64 cells
#pragma unroll
        for (int i = 0; i < CHUNK / WARPS; i += NC) {
            int cc[NC];
            bool all_ok = true;
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                cc[j] = warp + WARPS * (i + j);
                all_ok = all_ok && cc[j] < n_here && srow[cc[j]] >= 0;
            }
            if (all_ok) {
                float kk[NC][8];
#pragma unroll
                for (int j = 0; j < NC; ++j) pf_load8_k_i8(p, srow[cc[j]], lane, kk[j]);
                float pp[NC][G];
#pragma unroll
                for (int h = 0; h < G; ++h) {
                    const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
                    const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
#pragma unroll
                    for (int j = 0; j < NC; ++j)
                        pp[j][h] = kk[j][0] * qa.x + kk[j][1] * qa.y + kk[j][2] * qa.z + kk[j][3] * qa.w +
                                   kk[j][4] * qb.x + kk[j][5] * qb.y + kk[j][6] * qb.z + kk[j][7] * qb.w;
                }
#pragma unroll
                for (int j = 0; j < NC; ++j) {
                    const float sj = pf_reduce8(pp[j], lane);
                    if (lane < 16 && (lane & 1) == 0) sp[hd][cc[j]] = sj * kScale;
                }
            } else {
                for (int j = 0; j < NC; ++j) {
                    const int c = cc[j];
                    if (c >= n_here || srow[c] < 0) {
                        if (lane < G) sp[lane][c] = -FLT_MAX;
                        continue;
                    }
                    float k8[8];
                    pf_load8_k_i8(p, srow[c], lane, k8);
                    float part[G];
#pragma unroll
                    for (int h = 0; h < G; ++h) {
                        const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
                        const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
                        part[h] = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                                  k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                    }
                    const float sj = pf_reduce8(part, lane);
                    if (lane < 16 && (lane & 1) == 0) sp[hd][c] = sj * kScale;
                }
            }
        }
        __syncthreads();

        // Chunk softmax: exact m_c and l_c stored in LDS (1 warp per head)
        {
            const int h = warp;
            const float a = sp[h][lane], b = sp[h][lane + 32];
            const float mc = pf_warp_max(fmaxf(a, b));
            const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - mc) : 0.0f;
            const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - mc) : 0.0f;
            spt[lane][h] = ea;
            spt[lane + 32][h] = eb;
            const float lc = pf_warp_sum(ea + eb);
            if (lane == 0) {
                sm_c[h][ci] = mc;
                sl_c[h][ci] = lc;
            }
        }
        __syncthreads();

        // Values: thread t owns dim t for all G = 8 heads (ascending cell order, bit-identical to attn_chunk_kernel)
#pragma unroll
        for (int h = 0; h < G; ++h) cacc[h] = 0.0f;
        auto fold = [&](int c, float v) {
            const float4 pa = *reinterpret_cast<const float4*>(&spt[c][0]);
            const float4 pb = *reinterpret_cast<const float4*>(&spt[c][4]);
            cacc[0] = fmaf(pa.x, v, cacc[0]); cacc[1] = fmaf(pa.y, v, cacc[1]);
            cacc[2] = fmaf(pa.z, v, cacc[2]); cacc[3] = fmaf(pa.w, v, cacc[3]);
            cacc[4] = fmaf(pb.x, v, cacc[4]); cacc[5] = fmaf(pb.y, v, cacc[5]);
            cacc[6] = fmaf(pb.z, v, cacc[6]); cacc[7] = fmaf(pb.w, v, cacc[7]);
        };
        int c = 0;
        for (; c + 4 <= n_here; c += 4) {
            const long long r0 = srow[c], r1 = srow[c + 1], r2 = srow[c + 2], r3 = srow[c + 3];
            if ((r0 | r1 | r2 | r3) < 0) break;
            const float v0 = pf_load1_v_i8(p, r0, t), v1 = pf_load1_v_i8(p, r1, t);
            const float v2 = pf_load1_v_i8(p, r2, t), v3 = pf_load1_v_i8(p, r3, t);
            fold(c, v0); fold(c + 1, v1); fold(c + 2, v2); fold(c + 3, v3);
        }
        for (; c < n_here; ++c) {
            if (srow[c] < 0) continue;
            fold(c, pf_load1_v_i8(p, srow[c], t));
        }
        if (ci + 1 < n_chunks) {
#pragma unroll
            for (int h = 0; h < G; ++h) pa_base[(static_cast<size_t>(ci) * G + h) * HD + t] = cacc[h];
            __syncthreads();
        }
    }

    // Exact 2-pass global-max merge (0.0 ULP bit-identical to attn_merge_kernel) + fused sigmoid output gate
    if (n_chunks == 1) {
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const float L = (sm_c[h][0] == -FLT_MAX) ? 0.0f : sl_c[h][0];
            const float a = L > 0.0f ? (cacc[h] / L) : 0.0f;
            const float raw = q_proj[q_base + static_cast<size_t>(h) * (2 * HD) + HD + t];
            out[o_base + static_cast<size_t>(h) * HD + t] = a * (1.0f / (1.0f + expf(-raw)));
        }
        return;
    }

    float M[G], L[G], acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) {
        float m = -FLT_MAX;
        for (int ci = 0; ci < n_chunks; ++ci) m = fmaxf(m, sm_c[h][ci]);
        M[h] = m;
        L[h] = 0.0f;
        acc[h] = 0.0f;
    }
    for (int ci = 0; ci < n_chunks; ++ci) {
        const bool last = (ci + 1 == n_chunks);
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const float mc = sm_c[h][ci];
            if (mc == -FLT_MAX) continue;
            const float w = __expf(mc - M[h]);
            L[h] = fmaf(sl_c[h][ci], w, L[h]);
            const float pv = last ? cacc[h] : pa_base[(static_cast<size_t>(ci) * G + h) * HD + t];
            acc[h] = fmaf(pv, w, acc[h]);
        }
    }
#pragma unroll
    for (int h = 0; h < G; ++h) {
        const float a = L[h] > 0.0f ? (acc[h] / L[h]) : 0.0f;
        const float raw = q_proj[q_base + static_cast<size_t>(h) * (2 * HD) + HD + t];
        out[o_base + static_cast<size_t>(h) * HD + t] = a * (1.0f / (1.0f + expf(-raw)));
    }
}

// ---- gfx11 Wave32 FP16 WMMA Tiled QSA Prefill FlashAttention + WMMA QSA Block Scorer ----
// Geometry: G = 8 query heads / KV head, HD = 256, ixb = 4 (4-token KV pages).
// Each WMMA wave owns 2 consecutive query tokens x 8 heads = 16 query rows (100% M=16 utilization, zero padding)
// and HD/2 = 128 dims (2 dim-halves per 2-token query group). Both Q and O stay 100% in registers (64+64 VGPRs);
// K (row-major) and V (transposed, zero-bank-conflict ds_read_b128) are shared across all BQ = 8 queries (64 rows)
// in LDS -> 8x KV DRAM bandwidth reduction (124 FLOPs/byte for int8 KV, right at the gfx1103 WMMA roofline knee).
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
#define STRATA_Q4_ATTN_WMMA_G11 1
#else
#define STRATA_Q4_ATTN_WMMA_G11 0
#endif

typedef _Float16 fa_h16 __attribute__((ext_vector_type(16)));
typedef _Float16 fa_h2  __attribute__((ext_vector_type(2)));
typedef float    fa_f8  __attribute__((ext_vector_type(8)));

__device__ __forceinline__ fa_f8 fa_wmma(fa_h16 a, fa_h16 b, fa_f8 c) {
#if STRATA_Q4_ATTN_WMMA_G11
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    (void) a; (void) b;
    __builtin_trap();
    return c;
#endif
}

__device__ __forceinline__ void fa_lds_barrier() {
#if STRATA_Q4_ATTN_WMMA_G11
    __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ fa_h16 fa_ld_h16(const _Float16* p) {
    const uint4 a = *reinterpret_cast<const uint4*>(p);
    const uint4 b = *reinterpret_cast<const uint4*>(p + 8);
    const uint4 ab[2] = {a, b};
    return __builtin_bit_cast(fa_h16, ab);
}

__device__ __forceinline__ void fa_st_h16(_Float16* dst, fa_h16 v) {
    uint4 ab[2];
    __builtin_memcpy(ab, &v, 32);
    *reinterpret_cast<uint4*>(dst) = ab[0];
    *reinterpret_cast<uint4*>(dst + 8) = ab[1];
}

// Raw per-cell 16-element global fetch buffer (loaded before LDS barrier so DRAM latency hides behind WMMA)
template <int KV_MODE, bool IS_V>
struct FaKvRaw {
    uint4 p0, p1;
    uint16_t sc;
};

template <int KV_MODE, bool IS_V>
__device__ __forceinline__ void fa_prefetch_16(const K::QsaAttnPools& p, long long row, int g_d,
                                               FaKvRaw<KV_MODE, IS_V>& out) {
    constexpr bool is_fp16 = (KV_MODE == 0);
    constexpr bool is_i8 = (KV_MODE == 1) || (KV_MODE == 3 && !IS_V);
    if (row < 0) {
        out.p0 = make_uint4(0, 0, 0, 0);
        out.p1 = make_uint4(0, 0, 0, 0);
        out.sc = 0;
        return;
    }
    if constexpr (is_fp16) {
        const uint16_t* base = (IS_V ? p.v_pool : p.k_pool) + row * 256 + g_d * 16;
        const uint4* src = reinterpret_cast<const uint4*>(base);
        out.p0 = __ldg(src);
        out.p1 = __ldg(src + 1);
        out.sc = 0;
    } else if constexpr (is_i8) {
        const int8_t* qbase = (IS_V ? p.v_q : p.k_q) + row * 256 + g_d * 16;
        const uint16_t* sbase = (IS_V ? p.v_scale : p.k_scale) + row * 4 + (g_d >> 2);
        out.p0 = __ldg(reinterpret_cast<const uint4*>(qbase));
        out.sc = __ldg(sbase);
    } else {
        // q4_0 (KV_MODE == 2) or V of k8v4 (KV_MODE == 3 && IS_V): 8 x 18-byte blocks = 144 B/row
        const int blk = g_d >> 1;
        const uint8_t* bp = (IS_V ? p.v_q4 : p.k_q4) + row * 144 + blk * 18;
        out.sc = static_cast<uint16_t>(__ldg(bp)) | (static_cast<uint16_t>(__ldg(bp + 1)) << 8);
        uint8_t bytes[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) bytes[i] = __ldg(bp + 2 + i);
        __builtin_memcpy(&out.p0, bytes, 16);
    }
}

template <int KV_MODE, bool IS_V>
__device__ __forceinline__ fa_h16 fa_decode_16(const FaKvRaw<KV_MODE, IS_V>& raw, int g_d) {
    constexpr bool is_fp16 = (KV_MODE == 0);
    constexpr bool is_i8 = (KV_MODE == 1) || (KV_MODE == 3 && !IS_V);
    fa_h16 out;
    if constexpr (is_fp16) {
        const uint4 ab[2] = {raw.p0, raw.p1};
        out = __builtin_bit_cast(fa_h16, ab);
    } else if constexpr (is_i8) {
        const _Float16 sc = __builtin_bit_cast(_Float16, raw.sc);
        const fa_h2 sc2 = {sc, sc};
        const uint32_t w[4] = {raw.p0.x, raw.p0.y, raw.p0.z, raw.p0.w};
        fa_h2 out2[8];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const fa_h2 a = {static_cast<_Float16>(static_cast<int8_t>(w[k]      )),
                             static_cast<_Float16>(static_cast<int8_t>(w[k] >>  8))};
            const fa_h2 b = {static_cast<_Float16>(static_cast<int8_t>(w[k] >> 16)),
                             static_cast<_Float16>(static_cast<int8_t>(w[k] >> 24))};
            out2[2 * k + 0] = a * sc2;
            out2[2 * k + 1] = b * sc2;
        }
        out = __builtin_bit_cast(fa_h16, out2);
    } else {
        const _Float16 sc = __builtin_bit_cast(_Float16, raw.sc);
        const int hi = g_d & 1;
        uint8_t bytes[16];
        __builtin_memcpy(bytes, &raw.p0, 16);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int nib = hi ? static_cast<int>(bytes[i] >> 4) : static_cast<int>(bytes[i] & 0x0Fu);
            out[i] = static_cast<_Float16>(nib - 8) * sc;
        }
    }
    return out;
}

struct alignas(16) FaSmem {
    static constexpr int NQG = 4;
    alignas(16) _Float16 sk[32][264];             // 16,896 B (K row-major, 0 bank conflict on ds_read_b128)
    alignas(16) _Float16 sv_t[16][16 * 40 + 8];   // 20,736 B (V transposed in 16-dim blocks, 0 bank conflict on ds_read_b128)
    alignas(16) float    part[NQG][16][32];       //  8,192 B (dim-half reduction, 0 bank conflict)
    alignas(16) _Float16 p[NQG][16][40];          //  5,120 B (softmax weights, 0 bank conflict on ds_read_b128)
    float     alpha[NQG][16];
    float     lsum[NQG][16];
    long long row[2][32];
    uint32_t  qmask[2][32];
    int       has_more[2];
};

// Tiled gfx11 Wave32 FP16 WMMA QSA Prefill FlashAttention (BQ = 8 query tokens = 64 rows, 256 threads = 8 waves,
// online softmax, zero DRAM scratch, optional fused sigmoid gate, 51 KiB LDS, 0 VGPR spills).
//   KV_MODE: 0=fp16, 1=int8, 2=q4_0, 3=k8v4
//   CAUSAL:  true -> contiguous prefix 0..pos (pos <= 2050); false -> exact multi-query union merge over sorted sel_ids
//   GATE:    true -> fuse sigmoid(q_proj gate) directly to float* out; false -> write raw attention to float* out
template <int KV_MODE, bool CAUSAL, bool GATE>
__global__ void __launch_bounds__(256)
k_q4_prefill_fa_wmma(const float* __restrict__ q, K::QsaAttnPools p,
                     const int32_t* __restrict__ ids, const int32_t* __restrict__ steps,
                     const float* __restrict__ q_proj, float* __restrict__ out,
                     int N, int pos0, int n_kv_heads, int cap) {
#if STRATA_Q4_ATTN_WMMA_G11
    constexpr int G = 8;
    constexpr int HD = 256;
    constexpr int BQ = 8;
    constexpr float kScaleLog2 = 1.4426950408889634f * 0.0625f;   // log2(e) / sqrt(256)
    constexpr float kPScale = 1024.0f;

    __shared__ FaSmem S;

    const int q_tile_base = static_cast<int>(blockIdx.x) * BQ;
    const int kvh = static_cast<int>(blockIdx.y);
    const int n_head = n_kv_heads * G;
    const int t = static_cast<int>(threadIdx.x);
    const int warp = t >> 5;
    const int lane = t & 31;
    const int col = lane & 15;
    const int half = lane >> 4;
    const int qg = warp >> 1;      // 0..NQG-1 (each qg owns 2 query tokens = 16 rows)
    const int dh = warp & 1;       // 0..1     (each dh owns 128 dims)
    const int dim0 = dh * 128;

    // 1. Load Q [16 x 128] FP16 into registers (persists for entire tile; 64 VGPRs)
    fa_h16 qr[8];
    {
        const int qt = q_tile_base + qg * 2 + (col >> 3);
        const int h = col & 7;
        if (qt < N) {
            const float* qsrc = q + (static_cast<size_t>(qt) * n_head + static_cast<size_t>(kvh) * G + h) * HD + dim0;
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                const float4 a0 = *reinterpret_cast<const float4*>(qsrc + kk * 16 + 0);
                const float4 a1 = *reinterpret_cast<const float4*>(qsrc + kk * 16 + 4);
                const float4 a2 = *reinterpret_cast<const float4*>(qsrc + kk * 16 + 8);
                const float4 a3 = *reinterpret_cast<const float4*>(qsrc + kk * 16 + 12);
                fa_h16 tmp;
                tmp[0]  = static_cast<_Float16>(a0.x); tmp[1]  = static_cast<_Float16>(a0.y);
                tmp[2]  = static_cast<_Float16>(a0.z); tmp[3]  = static_cast<_Float16>(a0.w);
                tmp[4]  = static_cast<_Float16>(a1.x); tmp[5]  = static_cast<_Float16>(a1.y);
                tmp[6]  = static_cast<_Float16>(a1.z); tmp[7]  = static_cast<_Float16>(a1.w);
                tmp[8]  = static_cast<_Float16>(a2.x); tmp[9]  = static_cast<_Float16>(a2.y);
                tmp[10] = static_cast<_Float16>(a2.z); tmp[11] = static_cast<_Float16>(a2.w);
                tmp[12] = static_cast<_Float16>(a3.x); tmp[13] = static_cast<_Float16>(a3.y);
                tmp[14] = static_cast<_Float16>(a3.z); tmp[15] = static_cast<_Float16>(a3.w);
                qr[kk] = tmp;
            }
        } else {
            const fa_h16 z = {};
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) qr[kk] = z;
        }
    }

    // 2. Initialize O [16 x 128] FP32 accumulators (pre-scaled by kPScale) and softmax state
    fa_f8 acc[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = fa_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    float m_row[8], l_row[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        m_row[i] = -INFINITY;
        l_row[i] = 0.0f;
    }

    // 3. Initialize cell producer in warp 1 (dh == 1, qg == 0; overlaps with softmax in every iteration)
    const int n_q_here = min(BQ, N - q_tile_base);
    const int max_pos_tile = pos0 + q_tile_base + n_q_here - 1;
    int m_ptr = 0, m_nfull = 0, m_ntot = 0;
    uint32_t m_tail_mask = 0;
    const int32_t* m_ids = nullptr;
    int m_cur_bid = INT_MAX;
    uint32_t m_cur_cmask = 0;
    if constexpr (!CAUSAL) {
        if (warp == 1 && lane < n_q_here) {
            const int qt = q_tile_base + lane;
            const int n_ids = __ldg(steps + static_cast<size_t>(qt) * K::kStepCount + K::kStepWidth);
            m_nfull = n_ids >> 2;
            const int tail = n_ids & 3;
            m_ntot = m_nfull + (tail > 0 ? 1 : 0);
            m_tail_mask = (1u << tail) - 1u;
            m_ids = ids + static_cast<size_t>(qt) * cap;
            if (m_ntot > 0) {
                m_cur_bid = __ldg(m_ids) >> 2;
                m_cur_cmask = (m_nfull > 0) ? 0xFu : m_tail_mask;
            }
        }
    }

    auto produce_chunk = [&](int buf_idx, int next_c0) {
        if (warp != 1) return;
        if constexpr (CAUSAL) {
            const bool more = (next_c0 <= max_pos_tile);
            long long rr = -1;
            if (more && next_c0 + lane <= max_pos_tile) {
                const int cell = next_c0 + lane;
                const long long pg = static_cast<long long>(__ldg(p.page_table + (cell >> 2)));
                if (pg >= 0) rr = (pg * n_kv_heads + kvh) * 4 + (cell & 3);
            }
            S.row[buf_idx][lane] = rr;
            if (lane == 0) S.has_more[buf_idx] = more ? 1 : 0;
        } else {
            long long out_row = -1;
            uint32_t out_qm = 0u;
            int any_valid = 0;
            constexpr uint32_t kLaneMask = (1u << BQ) - 1u;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                int mb = m_cur_bid;
                if constexpr (BQ > 4) mb = min(mb, __shfl_xor(mb, 4));
                mb = min(mb, __shfl_xor(mb, 2));
                mb = min(mb, __shfl_xor(mb, 1));
                mb = __shfl(mb, 0);
                if (mb == INT_MAX) break;
                any_valid = 1;
                const bool hit = (lane < BQ) && (m_cur_bid == mb);
                const uint32_t cm = hit ? m_cur_cmask : 0u;
                const uint32_t qm0 = static_cast<uint32_t>(__ballot((cm & 1u) != 0u)) & kLaneMask;
                const uint32_t qm1 = static_cast<uint32_t>(__ballot((cm & 2u) != 0u)) & kLaneMask;
                const uint32_t qm2 = static_cast<uint32_t>(__ballot((cm & 4u) != 0u)) & kLaneMask;
                const uint32_t qm3 = static_cast<uint32_t>(__ballot((cm & 8u) != 0u)) & kLaneMask;
                if ((lane >> 2) == u) {
                    const int sub = lane & 3;
                    const uint32_t mq = (sub == 0) ? qm0 : ((sub == 1) ? qm1 : ((sub == 2) ? qm2 : qm3));
                    out_qm = mq;
                    if (mq != 0u) {
                        const long long pg = static_cast<long long>(__ldg(p.page_table + mb));
                        if (pg >= 0) out_row = (pg * n_kv_heads + kvh) * 4 + sub;
                    }
                }
                if (hit) {
                    ++m_ptr;
                    if (m_ptr < m_ntot) {
                        m_cur_bid = __ldg(m_ids + m_ptr * 4) >> 2;
                        m_cur_cmask = (m_ptr < m_nfull) ? 0xFu : m_tail_mask;
                    } else {
                        m_cur_bid = INT_MAX;
                        m_cur_cmask = 0u;
                    }
                }
            }
            S.row[buf_idx][lane] = out_row;
            S.qmask[buf_idx][lane] = out_qm;
            if (lane == 0) S.has_more[buf_idx] = any_valid;
        }
    };

    produce_chunk(0, 0);
    fa_lds_barrier();

    // Bank-conflict-free index pair for S.part[qg][r][0..31]
    const int c_a = (half << 4) + col;
    const int c_b = ((half ^ 1) << 4) + col;
    const int g_c = t >> 4;
    const int g_d = t & 15;
    const int cell0 = 2 * g_c;
    const int cell1 = cell0 + 1;

    // 4. Mainloop over 32-cell KV chunks (3 LDS barriers per iteration; V DRAM load overlaps Q@K^T; next-chunk merge overlaps softmax)
    for (int it = 0;; ++it) {
        const int buf = it & 1;
        const int nbuf = buf ^ 1;
        if (!S.has_more[buf]) break;
        const int c0 = it * 32;

        // 4a. Load K[32][256] -> dequant FP16 -> S.sk; overlap V[32][256] global prefetch in registers
        const long long r0 = S.row[buf][cell0];
        const long long r1 = S.row[buf][cell1];
        FaKvRaw<KV_MODE, false> kr0, kr1;
        FaKvRaw<KV_MODE, true> vraw0, vraw1;
        fa_prefetch_16<KV_MODE, false>(p, r0, g_d, kr0);
        fa_prefetch_16<KV_MODE, false>(p, r1, g_d, kr1);
        fa_prefetch_16<KV_MODE, true>(p, r0, g_d, vraw0);
        fa_prefetch_16<KV_MODE, true>(p, r1, g_d, vraw1);
        fa_st_h16(&S.sk[cell0][g_d * 16], fa_decode_16<KV_MODE, false>(kr0, g_d));
        fa_st_h16(&S.sk[cell1][g_d * 16], fa_decode_16<KV_MODE, false>(kr1, g_d));

        // Barrier A: S.sk ready (V global loads stay in flight during Q@K^T!); prev iter P@V finished so sv_t/p/alpha are free
        fa_lds_barrier();

        // 4b. S = Q @ K^T (16 WMMAs per wave: 8 k-steps x 2 n-tiles)
        fa_f8 s0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        fa_f8 s1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            const fa_h16 ka = qr[kk];
            s0 = fa_wmma(ka, fa_ld_h16(&S.sk[col     ][dim0 + kk * 16]), s0);
            s1 = fa_wmma(ka, fa_ld_h16(&S.sk[16 + col][dim0 + kk * 16]), s1);
        }
        if (dh == 1) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = 2 * i + half;
                S.part[qg][r][c_a] = half ? s1[i] : s0[i];
                S.part[qg][r][c_b] = half ? s0[i] : s1[i];
            }
        }

        // Barrier B: S.part ready; S.sk now free for next iteration
        fa_lds_barrier();

        // 4c. Stage transposed V into S.sv_t (all threads; global loads already landed during Q@K^T)
        const fa_h16 vh0 = fa_decode_16<KV_MODE, true>(vraw0, g_d);
        const fa_h16 vh1 = fa_decode_16<KV_MODE, true>(vraw1, g_d);
#pragma unroll
        for (int dr = 0; dr < 16; ++dr) {
            const fa_h2 pair = {vh0[dr], vh1[dr]};
            *reinterpret_cast<uint32_t*>(&S.sv_t[g_d][dr * 40 + cell0]) = __builtin_bit_cast(uint32_t, pair);
        }

        // 4d. Online softmax in dh == 0 waves (half-wave XOR shuffles, zero bank conflicts)
        if (dh == 0) {
            const bool r0_ok = S.row[buf][col] >= 0;
            const bool r1_ok = S.row[buf][16 + col] >= 0;
            const uint32_t qm0 = CAUSAL ? 0u : S.qmask[buf][col];
            const uint32_t qm1 = CAUSAL ? 0u : S.qmask[buf][16 + col];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = 2 * i + half;
                const int my_r = qg * 2 + (r >> 3);
                const float pa = S.part[qg][r][c_a];
                const float pb = S.part[qg][r][c_b];
                const float sum0 = s0[i] + (half ? pb : pa);
                const float sum1 = s1[i] + (half ? pa : pb);
                bool ok0, ok1;
                if constexpr (CAUSAL) {
                    const int my_pos = pos0 + q_tile_base + my_r;
                    const bool in_n = (q_tile_base + my_r) < N;
                    ok0 = in_n && r0_ok && (c0 + col <= my_pos);
                    ok1 = in_n && r1_ok && (c0 + 16 + col <= my_pos);
                } else {
                    ok0 = r0_ok && (((qm0 >> my_r) & 1u) != 0u);
                    ok1 = r1_ok && (((qm1 >> my_r) & 1u) != 0u);
                }
                const float v0 = ok0 ? (sum0 * kScaleLog2) : -INFINITY;
                const float v1 = ok1 ? (sum1 * kScaleLog2) : -INFINITY;
                float mx = fmaxf(v0, v1);
                mx = fmaxf(mx, __shfl_xor(mx, 8));
                mx = fmaxf(mx, __shfl_xor(mx, 4));
                mx = fmaxf(mx, __shfl_xor(mx, 2));
                mx = fmaxf(mx, __shfl_xor(mx, 1));
                const float m_old = m_row[i];
                const float m_new = fmaxf(m_old, mx);
                const float alpha = (m_old == -INFINITY) ? 0.0f : exp2f(m_old - m_new);
                const float e0 = (v0 == -INFINITY) ? 0.0f : exp2f(v0 - m_new);
                const float e1 = (v1 == -INFINITY) ? 0.0f : exp2f(v1 - m_new);
                float lc = e0 + e1;
                lc += __shfl_xor(lc, 8);
                lc += __shfl_xor(lc, 4);
                lc += __shfl_xor(lc, 2);
                lc += __shfl_xor(lc, 1);
                m_row[i] = m_new;
                l_row[i] = fmaf(l_row[i], alpha, lc);
                if (col == 0) S.alpha[qg][r] = alpha;
                S.p[qg][r][col     ] = static_cast<_Float16>(e0 * kPScale);
                S.p[qg][r][16 + col] = static_cast<_Float16>(e1 * kPScale);
            }
        }

        // 4e. Overlap next-chunk cell producer in warp 1 (dh == 1, qg == 0) while dh == 0 waves run softmax
        produce_chunk(nbuf, c0 + 32);

        // Barrier C: S.sv_t, S.p, S.alpha ready (and S.row[nbuf]/qmask[nbuf]/has_more[nbuf] ready for next iter!)
        fa_lds_barrier();

        // 4f. Rescale O by alpha and accumulate P @ V (16 WMMAs per wave: 2 k-steps x 8 dim-tiles)
        float al[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) al[i] = S.alpha[qg][2 * i + half];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[j][i] *= al[i];
        }
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const fa_h16 pa = fa_ld_h16(&S.p[qg][col][ks * 16]);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const fa_h16 vb = fa_ld_h16(&S.sv_t[dh * 8 + j][col * 40 + ks * 16]);
                acc[j] = fa_wmma(pa, vb, acc[j]);
            }
        }
    }

    // 5. Epilogue: broadcast l_row from dh == 0 to dh == 1, normalize, and fuse sigmoid output gate
    if (dh == 0 && col == 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) S.lsum[qg][2 * i + half] = l_row[i];
    }
    fa_lds_barrier();

    float inv_l[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float lv = S.lsum[qg][2 * i + half];
        inv_l[i] = (lv > 0.0f) ? (1.0f / (kPScale * lv)) : 0.0f;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r = 2 * i + half;
        const int qt = q_tile_base + qg * 2 + (r >> 3);
        if (qt >= N) continue;
        const int h = kvh * G + (r & 7);
        const size_t o_row = (static_cast<size_t>(qt) * n_head + h) * HD;
        const size_t g_row = (static_cast<size_t>(qt) * n_head + h) * (2 * HD) + HD;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int d = dim0 + j * 16 + col;
            const float a = acc[j][i] * inv_l[i];
            if constexpr (GATE) {
                const float raw = q_proj[g_row + d];
                out[o_row + d] = a * (1.0f / (1.0f + expf(-raw)));
            } else {
                out[o_row + d] = a;
            }
        }
    }
#else
    (void) q; (void) p; (void) ids; (void) steps; (void) q_proj; (void) out;
    (void) N; (void) pos0; (void) n_kv_heads; (void) cap;
    __builtin_trap();
#endif
}

// Fast gfx11 3xFP16 (hi+lo split -> 22-bit FP32-level precision!) WMMA QSA indexer block scorer:
// 16 queries x 32 blocks per CTA (4 waves, 128 threads, 27 KiB LDS -> 2 blocks/CU, 0 VGPR spills),
// 16x less ix_pooled DRAM traffic than scalar qsa_block_scores. Scores complete blocks b < n_bid;
// tail block b == n_bid is handled by k_q4_qsa_block_scores_tail (exact FP32 dead-key score + 1e9 bonus).
__global__ void __launch_bounds__(128, 2)
k_q4_qsa_block_scores_wmma(const float* __restrict__ ix_pooled, const float* __restrict__ qi,
                           const int32_t* __restrict__ steps, int nb, int max_blocks, int active_blocks,
                           float* __restrict__ scores) {
#if STRATA_Q4_ATTN_WMMA_G11
    constexpr int D = 128;
    constexpr int H = 4;
    constexpr int KS = 72;   // 64 + 8 halfs = 36 dwords -> 16-byte aligned, 0 bank conflicts on ds_read_b128
    constexpr float kLoScale = 1024.0f;
    constexpr float kLoInv = 1.0f / 1024.0f;
    __shared__ alignas(16) _Float16 sk_hi[32][KS];   //  4,608 B
    __shared__ alignas(16) _Float16 sk_lo[32][KS];   //  4,608 B
    __shared__ alignas(16) _Float16 sq_hi[64][KS];   //  9,216 B
    __shared__ alignas(16) _Float16 sq_lo[64][KS];   //  9,216 B  -> total 27,648 B

    const int b_base = static_cast<int>(blockIdx.x) * 32;
    const int q_tile = static_cast<int>(blockIdx.y) * 16;
    const int t = static_cast<int>(threadIdx.x);
    const int warp = t >> 5;
    const int lane = t & 31;
    const int col = lane & 15;
    const int half = lane >> 4;
    const int q_base = q_tile + warp * 4;

    int max_nbid = 0;
#pragma unroll
    for (int dq = 0; dq < 16; ++dq) {
        const int qid = q_tile + dq;
        if (qid < nb) {
            const int nb_q = __ldg(steps + static_cast<size_t>(qid) * K::kStepCount + K::kStepNBid);
            if (nb_q > max_nbid) max_nbid = nb_q;
        }
    }
    if (b_base >= max_nbid) return;

    const int b_lim = min(active_blocks, max_nbid);
    fa_f8 acc_hi[2] = {{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}};
    fa_f8 acc_lo[2] = {{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}};

    auto split16 = [&](const float* src, _Float16* d_hi, _Float16* d_lo) {
        const float4 a0 = *reinterpret_cast<const float4*>(src + 0);
        const float4 a1 = *reinterpret_cast<const float4*>(src + 4);
        const float4 a2 = *reinterpret_cast<const float4*>(src + 8);
        const float4 a3 = *reinterpret_cast<const float4*>(src + 12);
        const float f[16] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w,
                             a2.x, a2.y, a2.z, a2.w, a3.x, a3.y, a3.z, a3.w};
        fa_h16 hi, lo;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const _Float16 h = static_cast<_Float16>(f[i]);
            hi[i] = h;
            lo[i] = static_cast<_Float16>((f[i] - static_cast<float>(h)) * kLoScale);
        }
        fa_st_h16(d_hi, hi);
        fa_st_h16(d_lo, lo);
    };

    const fa_h16 zero_h = {};
#pragma unroll 1
    for (int kc = 0; kc < 2; ++kc) {
        const int d_off = kc * 64;
        // Stage 32 x 64 K blocks (128 threads -> 16 floats/thread)
        {
            const int rk = t >> 2;          // 0..31
            const int dk = (t & 3) * 16;    // 0, 16, 32, 48
            const int b_glob = b_base + rk;
            if (b_glob < b_lim) {
                split16(ix_pooled + static_cast<size_t>(b_glob) * D + d_off + dk,
                        &sk_hi[rk][dk], &sk_lo[rk][dk]);
            } else {
                fa_st_h16(&sk_hi[rk][dk], zero_h);
                fa_st_h16(&sk_lo[rk][dk], zero_h);
            }
        }
        // Stage 64 x 64 Q rows (128 threads -> 2 x 16 floats/thread)
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int tid = t + p * 128;
            const int rq = tid >> 2;        // 0..63
            const int dq = (tid & 3) * 16;  // 0, 16, 32, 48
            const int qi_id = q_tile + (rq >> 2);
            const int qh = rq & 3;
            if (qi_id < nb) {
                split16(qi + (static_cast<size_t>(qi_id) * H + qh) * D + d_off + dq,
                        &sq_hi[rq][dq], &sq_lo[rq][dq]);
            } else {
                fa_st_h16(&sq_hi[rq][dq], zero_h);
                fa_st_h16(&sq_lo[rq][dq], zero_h);
            }
        }
        fa_lds_barrier();

        const int qrow = warp * 16 + col;
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const fa_h16 qa_hi = fa_ld_h16(&sq_hi[qrow][kk * 16]);
            const fa_h16 qa_lo = fa_ld_h16(&sq_lo[qrow][kk * 16]);
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const fa_h16 kb_hi = fa_ld_h16(&sk_hi[nt * 16 + col][kk * 16]);
                const fa_h16 kb_lo = fa_ld_h16(&sk_lo[nt * 16 + col][kk * 16]);
                acc_hi[nt] = fa_wmma(qa_hi, kb_hi, acc_hi[nt]);
                acc_lo[nt] = fa_wmma(qa_hi, kb_lo, acc_lo[nt]);
                acc_lo[nt] = fa_wmma(qa_lo, kb_hi, acc_lo[nt]);
            }
        }
        if (kc == 0) fa_lds_barrier();
    }

    int q_nbid[4];
#pragma unroll
    for (int ql = 0; ql < 4; ++ql) {
        const int qi_id = q_base + ql;
        q_nbid[ql] = (qi_id < nb) ? __ldg(steps + static_cast<size_t>(qi_id) * K::kStepCount + K::kStepNBid) : 0;
    }

    // ReLU per head and sum across the 4 heads: half=0 holds h=0,2; half=1 holds h=1,3 -> 1 xor-16 shuffle!
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int b = b_base + nt * 16 + col;
#pragma unroll
        for (int ql = 0; ql < 4; ++ql) {
            const float d0 = fmaf(acc_lo[nt][2 * ql], kLoInv, acc_hi[nt][2 * ql]);
            const float d1 = fmaf(acc_lo[nt][2 * ql + 1], kLoInv, acc_hi[nt][2 * ql + 1]);
            float s = fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f);
            s += __shfl_xor(s, 16);
            if (half == 0 && b < q_nbid[ql] && b < max_blocks) {
                scores[static_cast<size_t>(q_base + ql) * max_blocks + b] = s;
            }
        }
    }
#else
    (void) ix_pooled; (void) qi; (void) steps; (void) nb; (void) max_blocks; (void) active_blocks; (void) scores;
    __builtin_trap();
#endif
}

__global__ void __launch_bounds__(32)
k_q4_qsa_block_scores_tail(const float* __restrict__ ix_dead, const float* __restrict__ qi,
                           const int32_t* __restrict__ steps, int max_blocks, float* __restrict__ scores) {
    const int qid = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    const int n_kv = __ldg(steps + static_cast<size_t>(qid) * K::kStepCount + K::kStepNKv);
    const int n_bid = __ldg(steps + static_cast<size_t>(qid) * K::kStepCount + K::kStepNBid);
    if (n_bid >= max_blocks) return;
    const float4 k4 = *reinterpret_cast<const float4*>(ix_dead + lane * 4);
    const float* q = qi + static_cast<size_t>(qid) * 4 * 128 + lane * 4;
    float score = 0.0f;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        const float4 q4 = *reinterpret_cast<const float4*>(q + h * 128);
        float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
        d = pf_warp_sum(d);
        score += d > 0.0f ? d : 0.0f;
    }
    if (lane == 0) {
        if ((n_kv & 3) != 0) score += 1e9f;
        scores[static_cast<size_t>(qid) * max_blocks + n_bid] = score;
    }
}

// ---- Exact-Union Shared-KV Verify Attention for Speculative Windows (N = 2..16, graph-capturable) ----
// Builds the exact union of per-row sorted sel_ids with a per-cell N-bit query membership mask (zero approximation ->
// preserves greedy_exact=True at 1K-32K+ context), then reads each KV cell ONCE across all verify rows in MGRP with
// exact FP32 arithmetic, online softmax per split, and fused sigmoid output gate.
constexpr int kVerifyUnionSplits = 16;

// Tree16 exact-union builder for provisional physical KV cells pos0 + 0..n-1 (pos0 <= 32K).
// Computes per-cell N-bit query membership mask from remapped sel_ids (sparse path) or d_anc (causal prefix).
__global__ void __launch_bounds__(256)
k_q4_tree_verify_union_build(const int32_t* __restrict__ sel_ids, const int32_t* __restrict__ steps,
                             const int32_t* __restrict__ pos0p, const int32_t* __restrict__ d_anc,
                             int n, int cap, int32_t* __restrict__ union_ids, uint32_t* __restrict__ union_mask,
                             int32_t* __restrict__ d_union_n) {
    constexpr int kFastMaxBlocks = 8192;
    __shared__ uint32_t s_bmask[kFastMaxBlocks];
    __shared__ uint32_t s_tail_cmask[32];
    __shared__ uint32_t s_desc_mask[16];
    __shared__ int s_wcnt[8];
    __shared__ int s_woff[8];
    __shared__ int s_total;

    const int t = static_cast<int>(threadIdx.x);
    const int warp = t >> 5;
    const int lane = t & 31;
    const int p0 = __ldg(pos0p);
    const uint32_t all_mask = (n >= 32) ? 0xffffffffu : ((1u << n) - 1u);

    // Check whether ALL n tree nodes lie inside the contiguous causal prefix (n_kv <= width).
    bool all_causal = true;
    for (int m = 0; m < n; ++m) {
        const int nkv_m = __ldg(steps + static_cast<size_t>(m) * K::kStepCount + K::kStepNKv);
        const int w_m = __ldg(steps + static_cast<size_t>(m) * K::kStepCount + K::kStepWidth);
        if (nkv_m > w_m) { all_causal = false; break; }
    }

    // Fast path 1: contiguous causal prefix -> committed [0, p0) seen by all; provisional p0+j seen by desc_mask[j]
    if (all_causal) {
        if (t < 16) s_desc_mask[t] = 0u;
        __syncthreads();
        if (t < n) {
            const int dep = __ldg(steps + static_cast<size_t>(t) * K::kStepCount + K::kStepPos) - p0;
            const int32_t* anc_row = d_anc + t * 16;
            const uint32_t bit = 1u << t;
            for (int d = 0; d <= dep && d < 16; ++d) {
                const int node = __ldg(anc_row + d);
                if (node >= 0 && node < 16) atomicOr(&s_desc_mask[node], bit);
            }
        }
        __syncthreads();
        const int total = p0 + n;
        for (int c = t; c < total; c += 256) {
            union_ids[c] = c;
            union_mask[c] = (c < p0) ? all_mask : s_desc_mask[c - p0];
        }
        if (t == 0) *d_union_n = total;
        return;
    }

    // Fast path 2: 256-thread parallel LDS bitmask compaction for pos0 <= 32K (tail_blk0 <= 8192).
    // Committed blocks < tail_blk0 stay 4-aligned contiguous; any block >= tail_blk0 has its 4 cells
    // inserted individually into s_tail_cmask (exact for non-contiguous remapped tree cells!).
    const int tail_blk0 = p0 >> 2;
    const int tail_cell0 = tail_blk0 << 2;
    const int tail_span = (p0 + n) - tail_cell0;   // <= n + 3 <= 19 < 32
    for (int b = t; b < tail_blk0; b += 256) s_bmask[b] = 0u;
    if (t < 32) s_tail_cmask[t] = 0u;
    if (t == 0) s_total = 0;
    __syncthreads();

    for (int m = 0; m < n; ++m) {
        const int n_ids = __ldg(steps + static_cast<size_t>(m) * K::kStepCount + K::kStepWidth);
        const int n_full = n_ids >> 2;
        const int tail = n_ids & 3;
        const int32_t* ids_m = sel_ids + static_cast<size_t>(m) * cap;
        const uint32_t bit = 1u << m;
        for (int k = t; k < n_full; k += 256) {
            const int c0 = __ldg(ids_m + k * 4);
            const int bid = c0 >> 2;
            if (bid < tail_blk0) {
                atomicOr(&s_bmask[bid], bit);
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int cell = __ldg(ids_m + k * 4 + j);
                    const int off = cell - tail_cell0;
                    if (off >= 0 && off < 32) atomicOr(&s_tail_cmask[off], bit);
                }
            }
        }
        if (t < tail) {
            const int cell = __ldg(ids_m + n_full * 4 + t);
            const int off = cell - tail_cell0;
            if (off >= 0 && off < 32) atomicOr(&s_tail_cmask[off], bit);
        }
    }
    __syncthreads();

    for (int b0 = 0; b0 < tail_blk0; b0 += 256) {
        const int b = b0 + t;
        const uint32_t bm = (b < tail_blk0) ? s_bmask[b] : 0u;
        const uint64_t bal = __ballot(bm != 0u);
        const int r_in_w = __popcll(bal & ((1ULL << lane) - 1ULL));
        if (lane == 0) s_wcnt[warp] = __popcll(bal);
        __syncthreads();
        if (t == 0) {
            int acc = s_total;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                s_woff[w] = acc;
                acc += s_wcnt[w];
            }
            s_total = acc;
        }
        __syncthreads();
        if (bm != 0u) {
            const int dst = (s_woff[warp] + r_in_w) * 4;
            union_ids[dst + 0] = b * 4 + 0; union_mask[dst + 0] = bm;
            union_ids[dst + 1] = b * 4 + 1; union_mask[dst + 1] = bm;
            union_ids[dst + 2] = b * 4 + 2; union_mask[dst + 2] = bm;
            union_ids[dst + 3] = b * 4 + 3; union_mask[dst + 3] = bm;
        }
        __syncthreads();
    }

    if (t == 0) {
        int u_cnt = s_total * 4;
        for (int off = 0; off < tail_span; ++off) {
            const uint32_t cm = s_tail_cmask[off];
            if (cm != 0u) {
                union_ids[u_cnt] = tail_cell0 + off;
                union_mask[u_cnt] = cm;
                ++u_cnt;
            }
        }
        *d_union_n = u_cnt;
    }
}

__global__ void __launch_bounds__(256)
k_q4_verify_union_build(const int32_t* __restrict__ sel_ids, const int32_t* __restrict__ steps,
                        int n, int cap, int32_t* __restrict__ union_ids, uint32_t* __restrict__ union_mask,
                        int32_t* __restrict__ d_union_n) {
    constexpr int kFastMaxBlocks = 8192;   // 32K context parallel LDS bitmask compaction (~1 us)
    __shared__ uint32_t s_bmask[kFastMaxBlocks];
    __shared__ uint32_t s_tail_cmask[32];
    __shared__ int s_wcnt[8];
    __shared__ int s_woff[8];
    __shared__ int s_total;

    const int t = static_cast<int>(threadIdx.x);
    const int warp = t >> 5;
    const int lane = t & 31;
    const int p0 = __ldg(steps + K::kStepPos);
    const int last_nkv = __ldg(steps + static_cast<size_t>(n - 1) * K::kStepCount + K::kStepNKv);
    const int last_w = __ldg(steps + static_cast<size_t>(n - 1) * K::kStepCount + K::kStepWidth);
    const uint32_t all_mask = (n >= 32) ? 0xffffffffu : ((1u << n) - 1u);

    // Fast path 1: all n tokens lie inside the contiguous causal prefix (pos0 + n <= 2051)
    if (last_nkv <= last_w) {
        const int total = p0 + n;
        for (int c = t; c < total; c += 256) {
            union_ids[c] = c;
            const uint32_t m = (c <= p0) ? all_mask : (all_mask & ~((1u << (c - p0)) - 1u));
            union_mask[c] = m;
        }
        if (t == 0) *d_union_n = total;
        return;
    }

    // Fast path 2: 256-thread parallel LDS bitmask compaction for pos0 < 32K (tail_blk0 <= 8192)
    const int tail_blk0 = p0 >> 2;
    const int tail_cell0 = tail_blk0 << 2;
    const int tail_span = (p0 + n) - tail_cell0;   // <= n + 3 <= 19 < 32
    if (tail_blk0 <= kFastMaxBlocks && tail_span <= 32) {
        for (int b = t; b < tail_blk0; b += 256) s_bmask[b] = 0u;
        if (t < 32) s_tail_cmask[t] = 0u;
        if (t == 0) s_total = 0;
        __syncthreads();

        for (int m = 0; m < n; ++m) {
            const int n_ids = __ldg(steps + static_cast<size_t>(m) * K::kStepCount + K::kStepWidth);
            const int n_full = n_ids >> 2;
            const int tail = n_ids & 3;
            const int32_t* ids_m = sel_ids + static_cast<size_t>(m) * cap;
            const uint32_t bit = 1u << m;
            for (int k = t; k < n_full; k += 256) {
                const int bid = __ldg(ids_m + k * 4) >> 2;
                if (bid < tail_blk0) {
                    atomicOr(&s_bmask[bid], bit);
                } else {
                    const int off = (bid << 2) - tail_cell0;
                    if (off >= 0 && off + 3 < 32) {
                        atomicOr(&s_tail_cmask[off + 0], bit);
                        atomicOr(&s_tail_cmask[off + 1], bit);
                        atomicOr(&s_tail_cmask[off + 2], bit);
                        atomicOr(&s_tail_cmask[off + 3], bit);
                    }
                }
            }
            if (t < tail) {
                const int cell = __ldg(ids_m + n_full * 4 + t);
                const int off = cell - tail_cell0;
                if (off >= 0 && off < 32) atomicOr(&s_tail_cmask[off], bit);
            }
        }
        __syncthreads();

        for (int b0 = 0; b0 < tail_blk0; b0 += 256) {
            const int b = b0 + t;
            const uint32_t bm = (b < tail_blk0) ? s_bmask[b] : 0u;
            const uint64_t bal = __ballot(bm != 0u);
            const int r_in_w = __popcll(bal & ((1ULL << lane) - 1ULL));
            if (lane == 0) s_wcnt[warp] = __popcll(bal);
            __syncthreads();
            if (t == 0) {
                int acc = s_total;
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    s_woff[w] = acc;
                    acc += s_wcnt[w];
                }
                s_total = acc;
            }
            __syncthreads();
            if (bm != 0u) {
                const int dst = (s_woff[warp] + r_in_w) * 4;
                union_ids[dst + 0] = b * 4 + 0; union_mask[dst + 0] = bm;
                union_ids[dst + 1] = b * 4 + 1; union_mask[dst + 1] = bm;
                union_ids[dst + 2] = b * 4 + 2; union_mask[dst + 2] = bm;
                union_ids[dst + 3] = b * 4 + 3; union_mask[dst + 3] = bm;
            }
            __syncthreads();
        }

        if (t == 0) {
            int u_cnt = s_total * 4;
            for (int off = 0; off < tail_span; ++off) {
                const uint32_t cm = s_tail_cmask[off];
                if (cm != 0u) {
                    union_ids[u_cnt] = tail_cell0 + off;
                    union_mask[u_cnt] = cm;
                    ++u_cnt;
                }
            }
            *d_union_n = u_cnt;
        }
        return;
    }

    // General fallback (>32K context): warp 0 merges n <= 16 sorted block-aligned sel_ids lists in ascending order
    if (t >= 32) return;
    int m_ptr = 0, m_nfull = 0, m_ntot = 0;
    uint32_t m_tail_mask = 0u;
    const int32_t* m_ids = nullptr;
    int m_cur_bid = INT_MAX;
    uint32_t m_cur_cmask = 0u;
    if (lane < n) {
        const int n_ids = __ldg(steps + static_cast<size_t>(lane) * K::kStepCount + K::kStepWidth);
        m_nfull = n_ids >> 2;
        const int tail = n_ids & 3;
        m_ntot = m_nfull + (tail > 0 ? 1 : 0);
        m_tail_mask = (1u << tail) - 1u;
        m_ids = sel_ids + static_cast<size_t>(lane) * cap;
        if (m_ntot > 0) {
            m_cur_bid = __ldg(m_ids) >> 2;
            m_cur_cmask = (m_nfull > 0) ? 0xFu : m_tail_mask;
        }
    }

    int u_cnt = 0;
    for (;;) {
        int mb = m_cur_bid;
        mb = min(mb, __shfl_xor(mb, 8));
        mb = min(mb, __shfl_xor(mb, 4));
        mb = min(mb, __shfl_xor(mb, 2));
        mb = min(mb, __shfl_xor(mb, 1));
        mb = __shfl(mb, 0);
        if (mb == INT_MAX) break;
        const bool hit = (lane < n) && (m_cur_bid == mb);
        const uint32_t cm = hit ? m_cur_cmask : 0u;
        const uint32_t qm0 = static_cast<uint32_t>(__ballot((cm & 1u) != 0u)) & all_mask;
        const uint32_t qm1 = static_cast<uint32_t>(__ballot((cm & 2u) != 0u)) & all_mask;
        const uint32_t qm2 = static_cast<uint32_t>(__ballot((cm & 4u) != 0u)) & all_mask;
        const uint32_t qm3 = static_cast<uint32_t>(__ballot((cm & 8u) != 0u)) & all_mask;
        if (lane == 0) {
            if (qm0) { union_ids[u_cnt] = mb * 4 + 0; union_mask[u_cnt] = qm0; ++u_cnt; }
            if (qm1) { union_ids[u_cnt] = mb * 4 + 1; union_mask[u_cnt] = qm1; ++u_cnt; }
            if (qm2) { union_ids[u_cnt] = mb * 4 + 2; union_mask[u_cnt] = qm2; ++u_cnt; }
            if (qm3) { union_ids[u_cnt] = mb * 4 + 3; union_mask[u_cnt] = qm3; ++u_cnt; }
        }
        if (hit) {
            ++m_ptr;
            if (m_ptr < m_ntot) {
                m_cur_bid = __ldg(m_ids + m_ptr * 4) >> 2;
                m_cur_cmask = (m_ptr < m_nfull) ? 0xFu : m_tail_mask;
            } else {
                m_cur_bid = INT_MAX;
                m_cur_cmask = 0u;
            }
        }
    }
    if (lane == 0) *d_union_n = u_cnt;
}

template <int KV_MODE>
__device__ __forceinline__ void vu_load8_k(const K::QsaAttnPools& p, long long row, int lane, float (&k8)[8]) {
    if constexpr (KV_MODE == 1) {
        pf_load8_k_i8(p, row, lane, k8);
    } else {
        const uint4 pk = __ldg(reinterpret_cast<const uint4*>(p.k_pool + row * 256 + lane * 8));
        uint16_t hs[8];
        __builtin_memcpy(hs, &pk, 16);
#pragma unroll
        for (int i = 0; i < 8; ++i) k8[i] = __half2float(__ushort_as_half(hs[i]));
    }
}

template <int KV_MODE>
__device__ __forceinline__ float vu_load1_v(const K::QsaAttnPools& p, long long row, int d) {
    if constexpr (KV_MODE == 1) {
        return pf_load1_v_i8(p, row, d);
    } else {
        return __half2float(__ushort_as_half(__ldg(p.v_pool + row * 256 + d)));
    }
}

template <int KV_MODE, int MGRP>
__global__ void __launch_bounds__(256)
k_q4_verify_union_split(const float* __restrict__ q, K::QsaAttnPools p,
                        const int32_t* __restrict__ union_ids, const uint32_t* __restrict__ union_mask,
                        const int32_t* __restrict__ d_union_n,
                        float* __restrict__ part_acc, float* __restrict__ part_m, float* __restrict__ part_l,
                        int n_kv_heads, int page_size, int n_q) {
    constexpr int G = 8;
    constexpr int HD = 256;
    constexpr int CHUNK = 32;
    constexpr int WARPS = 8;
    constexpr float kScale = 0.0625f;

    const int sp = static_cast<int>(blockIdx.x);
    const int kvh = static_cast<int>(blockIdx.y);
    const int m0 = static_cast<int>(blockIdx.z) * MGRP;
    const int nm = min(MGRP, n_q - m0);
    if (nm <= 0) return;

    const int t = static_cast<int>(threadIdx.x);
    const int lane = t & 31;
    const int warp = t >> 5;
    const int n_head = n_kv_heads * G;

    const int u_n = __ldg(d_union_n);
    const int n_chunks = (u_n + CHUNK - 1) / CHUNK;
    const int per_sp = (n_chunks + kVerifyUnionSplits - 1) / kVerifyUnionSplits;
    const int ch_beg = sp * per_sp;
    const int ch_end = min(n_chunks, ch_beg + per_sp);

    if (ch_beg >= ch_end) {
        if (t < G) {
            for (int mi = 0; mi < nm; ++mi) {
                const size_t idx = (static_cast<size_t>(m0 + mi) * kVerifyUnionSplits + sp) * n_head + kvh * G + t;
                part_m[idx] = -FLT_MAX;
                part_l[idx] = 0.0f;
            }
        }
        return;
    }

    __shared__ alignas(16) float sq[MGRP][G][HD];
    __shared__ float sp_s[MGRP][G][CHUNK];
    __shared__ alignas(16) float spt[MGRP][CHUNK][G];
    __shared__ float sm_run[MGRP][G];
    __shared__ float sl_run[MGRP][G];
    __shared__ float s_alpha[MGRP][G];
    __shared__ long long srow[CHUNK];
    __shared__ uint32_t smask[CHUNK];

    for (int mi = 0; mi < nm; ++mi) {
        const float* qm = q + (static_cast<size_t>(m0 + mi) * n_head + static_cast<size_t>(kvh) * G) * HD;
        for (int i = t; i < G * HD; i += 256) sq[mi][i >> 8][i & 255] = qm[i];
        if (t < G) {
            sm_run[mi][t] = -FLT_MAX;
            sl_run[mi][t] = 0.0f;
            s_alpha[mi][t] = 0.0f;
        }
    }
    __syncthreads();

    float acc[MGRP][G];
#pragma unroll
    for (int mi = 0; mi < MGRP; ++mi) {
#pragma unroll
        for (int h = 0; h < G; ++h) acc[mi][h] = 0.0f;
    }

    const int hd = lane >> 1;
    for (int ch = ch_beg; ch < ch_end; ++ch) {
        const int c0 = ch * CHUNK;
        const int n_here = min(CHUNK, u_n - c0);
        if (t < CHUNK) {
            long long r = -1;
            uint32_t qm = 0u;
            if (t < n_here) {
                const int cell = __ldg(union_ids + c0 + t);
                qm = __ldg(union_mask + c0 + t);
                const long long page = static_cast<long long>(__ldg(p.page_table + cell / page_size));
                if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
            }
            srow[t] = r;
            smask[t] = qm;
        }
        __syncthreads();

        // Score pass: 8 warps x 4 cells/warp = 32 cells; load each K cell ONCE across all nm rows
#pragma unroll
        for (int i = 0; i < CHUNK / WARPS; ++i) {
            const int c = warp + WARPS * i;
            if (c >= n_here || srow[c] < 0) {
                if (lane < G) {
                    for (int mi = 0; mi < nm; ++mi) sp_s[mi][lane][c] = -FLT_MAX;
                }
                continue;
            }
            float k8[8];
            vu_load8_k<KV_MODE>(p, srow[c], lane, k8);
            const uint32_t qm = smask[c];
            for (int mi = 0; mi < nm; ++mi) {
                if (((qm >> (m0 + mi)) & 1u) == 0u) {
                    if (lane < G) sp_s[mi][lane][c] = -FLT_MAX;
                    continue;
                }
                float part[G];
#pragma unroll
                for (int h = 0; h < G; ++h) {
                    const float4 qa = *reinterpret_cast<const float4*>(&sq[mi][h][lane * 8]);
                    const float4 qb = *reinterpret_cast<const float4*>(&sq[mi][h][lane * 8 + 4]);
                    part[h] = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                              k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                }
                const float sj = pf_reduce8(part, lane);
                if (lane < 16 && (lane & 1) == 0) sp_s[mi][hd][c] = sj * kScale;
            }
        }
        __syncthreads();

        // Online softmax per (mi, h) across the 32 cells (1 warp per row; 1 cell per lane!)
        const int total_mh = nm * G;
        for (int mh = warp; mh < total_mh; mh += WARPS) {
            const int mi = mh / G;
            const int h = mh % G;
            const float a = sp_s[mi][h][lane];
            const float mc = pf_warp_max(a);
            const bool valid = (lane < n_here) && (srow[lane] >= 0) && (((smask[lane] >> (m0 + mi)) & 1u) != 0u) && (a > -FLT_MAX * 0.5f);
            const float ea = valid ? __expf(a - mc) : 0.0f;
            const float lc = pf_warp_sum(ea);
            const float m_old = sm_run[mi][h];
            const float m_new = fmaxf(m_old, mc);
            const float alpha = (m_old == -FLT_MAX) ? 0.0f : __expf(m_old - m_new);
            const float beta = (mc == -FLT_MAX || lc <= 0.0f) ? 0.0f : __expf(mc - m_new);
            spt[mi][lane][h] = ea * beta;
            if (lane == 0) {
                s_alpha[mi][h] = alpha;
                sm_run[mi][h] = m_new;
                sl_run[mi][h] = fmaf(sl_run[mi][h], alpha, lc * beta);
            }
        }
        __syncthreads();

        // Rescale running O by alpha (skip on first chunk) and accumulate V loaded ONCE across all nm rows
        if (ch > ch_beg) {
#pragma unroll
            for (int mi = 0; mi < MGRP; ++mi) {
                if (mi >= nm) break;
#pragma unroll
                for (int h = 0; h < G; ++h) acc[mi][h] *= s_alpha[mi][h];
            }
        }
        auto fold_row = [&](int mi, int c, float v) {
            const float4 pa = *reinterpret_cast<const float4*>(&spt[mi][c][0]);
            const float4 pb = *reinterpret_cast<const float4*>(&spt[mi][c][4]);
            acc[mi][0] = fmaf(pa.x, v, acc[mi][0]); acc[mi][1] = fmaf(pa.y, v, acc[mi][1]);
            acc[mi][2] = fmaf(pa.z, v, acc[mi][2]); acc[mi][3] = fmaf(pa.w, v, acc[mi][3]);
            acc[mi][4] = fmaf(pb.x, v, acc[mi][4]); acc[mi][5] = fmaf(pb.y, v, acc[mi][5]);
            acc[mi][6] = fmaf(pb.z, v, acc[mi][6]); acc[mi][7] = fmaf(pb.w, v, acc[mi][7]);
        };
        int c = 0;
        for (; c + 4 <= n_here; c += 4) {
            const long long r0 = srow[c], r1 = srow[c + 1], r2 = srow[c + 2], r3 = srow[c + 3];
            if ((r0 | r1 | r2 | r3) < 0) break;
            const float v0 = vu_load1_v<KV_MODE>(p, r0, t);
            const float v1 = vu_load1_v<KV_MODE>(p, r1, t);
            const float v2 = vu_load1_v<KV_MODE>(p, r2, t);
            const float v3 = vu_load1_v<KV_MODE>(p, r3, t);
#pragma unroll
            for (int mi = 0; mi < MGRP; ++mi) {
                if (mi >= nm) break;
                fold_row(mi, c + 0, v0);
                fold_row(mi, c + 1, v1);
                fold_row(mi, c + 2, v2);
                fold_row(mi, c + 3, v3);
            }
        }
        for (; c < n_here; ++c) {
            if (srow[c] < 0) continue;
            const float v = vu_load1_v<KV_MODE>(p, srow[c], t);
#pragma unroll
            for (int mi = 0; mi < MGRP; ++mi) {
                if (mi >= nm) break;
                fold_row(mi, c, v);
            }
        }
        if (ch + 1 < ch_end) __syncthreads();
    }

    // Write final split partials
#pragma unroll
    for (int mi = 0; mi < MGRP; ++mi) {
        if (mi >= nm) break;
        const size_t base = (static_cast<size_t>(m0 + mi) * kVerifyUnionSplits + sp) * n_head + static_cast<size_t>(kvh) * G;
#pragma unroll
        for (int h = 0; h < G; ++h) part_acc[(base + h) * HD + t] = acc[mi][h];
        if (t < G) {
            part_m[base + t] = (sl_run[mi][t] > 0.0f) ? sm_run[mi][t] : -FLT_MAX;
            part_l[base + t] = sl_run[mi][t];
        }
    }
}

// Split-K gfx11 Wave32 FP16 WMMA Verify-Union Attention (N = 2..16, graph-capturable):
// Reads each selected KV cell ONCE across up to 8 verify tokens (N=2..8: 1-pass KV, N=9..16: 2-pass L2-cached),
// applying exact per-row QSA membership masks from union_mask, online softmax per split, and emitting split partials
// directly for k_q4_verify_union_merge_gated.
template <int KV_MODE>
__global__ void __launch_bounds__(256)
k_q4_verify_union_wmma(const float* __restrict__ q, K::QsaAttnPools p,
                       const int32_t* __restrict__ union_ids, const uint32_t* __restrict__ union_mask,
                       const int32_t* __restrict__ d_union_n,
                       float* __restrict__ part_acc, float* __restrict__ part_m, float* __restrict__ part_l,
                       int n_kv_heads, int page_size, int n_q) {
#if STRATA_Q4_ATTN_WMMA_G11
    constexpr int G = 8;
    constexpr int HD = 256;
    constexpr int CHUNK = 32;
    constexpr float kScaleLog2 = 1.4426950408889634f * 0.0625f;
    constexpr float kLn2 = 0.6931471805599453f;
    constexpr float kPScale = 1024.0f;
    constexpr float kPInvScale = 1.0f / 1024.0f;

    const int sp = static_cast<int>(blockIdx.x);
    const int kvh = static_cast<int>(blockIdx.y);
    const int m0 = static_cast<int>(blockIdx.z) * 8;
    const int nm = min(8, n_q - m0);
    if (nm <= 0) return;

    const int t = static_cast<int>(threadIdx.x);
    const int warp = t >> 5;
    const int lane = t & 31;
    const int col = lane & 15;
    const int half = lane >> 4;
    const int qg = warp >> 1;
    const int dh = warp & 1;
    const int dim0 = dh * 128;
    const int n_head = n_kv_heads * G;

    const int u_n = __ldg(d_union_n);
    const int n_chunks = (u_n + CHUNK - 1) / CHUNK;
    const int per_sp = (n_chunks + kVerifyUnionSplits - 1) / kVerifyUnionSplits;
    const int ch_beg = sp * per_sp;
    const int ch_end = min(n_chunks, ch_beg + per_sp);

    if (ch_beg >= ch_end) {
        if (t < G) {
            for (int mi = 0; mi < nm; ++mi) {
                const size_t idx = (static_cast<size_t>(m0 + mi) * kVerifyUnionSplits + sp) * n_head + kvh * G + t;
                part_m[idx] = -FLT_MAX;
                part_l[idx] = 0.0f;
            }
        }
        return;
    }

    __shared__ FaSmem S;

    const bool qg_active = (qg * 2 < nm);
    fa_h16 qr[8];
    if (qg_active) {
        const int qt = m0 + qg * 2 + (col >> 3);
        const int h = col & 7;
        if (qt < n_q) {
            const float* qsrc = q + (static_cast<size_t>(qt) * n_head + static_cast<size_t>(kvh) * G + h) * HD + dim0;
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                const float4 a0 = *reinterpret_cast<const float4*>(qsrc + kk * 16 + 0);
                const float4 a1 = *reinterpret_cast<const float4*>(qsrc + kk * 16 + 4);
                const float4 a2 = *reinterpret_cast<const float4*>(qsrc + kk * 16 + 8);
                const float4 a3 = *reinterpret_cast<const float4*>(qsrc + kk * 16 + 12);
                fa_h16 tmp;
                tmp[0]  = static_cast<_Float16>(a0.x); tmp[1]  = static_cast<_Float16>(a0.y);
                tmp[2]  = static_cast<_Float16>(a0.z); tmp[3]  = static_cast<_Float16>(a0.w);
                tmp[4]  = static_cast<_Float16>(a1.x); tmp[5]  = static_cast<_Float16>(a1.y);
                tmp[6]  = static_cast<_Float16>(a1.z); tmp[7]  = static_cast<_Float16>(a1.w);
                tmp[8]  = static_cast<_Float16>(a2.x); tmp[9]  = static_cast<_Float16>(a2.y);
                tmp[10] = static_cast<_Float16>(a2.z); tmp[11] = static_cast<_Float16>(a2.w);
                tmp[12] = static_cast<_Float16>(a3.x); tmp[13] = static_cast<_Float16>(a3.y);
                tmp[14] = static_cast<_Float16>(a3.z); tmp[15] = static_cast<_Float16>(a3.w);
                qr[kk] = tmp;
            }
        } else {
            const fa_h16 z = {};
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) qr[kk] = z;
        }
    }

    fa_f8 acc[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = fa_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    float m_row[8], l_row[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        m_row[i] = -INFINITY;
        l_row[i] = 0.0f;
    }

    auto fill_meta = [&](int buf_idx, int ch) {
        if (warp != 1) return;
        const int c0 = ch * CHUNK;
        long long rr = -1;
        uint32_t qm = 0u;
        if (ch < ch_end && c0 + lane < u_n) {
            const int cell = __ldg(union_ids + c0 + lane);
            qm = (__ldg(union_mask + c0 + lane) >> m0) & 0xFFu;
            if (qm != 0u) {
                const long long pg = static_cast<long long>(__ldg(p.page_table + cell / page_size));
                if (pg >= 0) rr = (pg * n_kv_heads + kvh) * page_size + (cell % page_size);
            }
        }
        S.row[buf_idx][lane] = rr;
        S.qmask[buf_idx][lane] = qm;
    };

    fill_meta(0, ch_beg);
    fa_lds_barrier();

    const int c_a = (half << 4) + col;
    const int c_b = ((half ^ 1) << 4) + col;
    const int g_c = t >> 4;
    const int g_d = t & 15;
    const int cell0 = 2 * g_c;
    const int cell1 = cell0 + 1;

    for (int ch = ch_beg; ch < ch_end; ++ch) {
        const int buf = (ch - ch_beg) & 1;
        const int nbuf = buf ^ 1;
        const long long r0 = S.row[buf][cell0];
        const long long r1 = S.row[buf][cell1];
        FaKvRaw<KV_MODE, false> kr0, kr1;
        FaKvRaw<KV_MODE, true> vraw0, vraw1;
        fa_prefetch_16<KV_MODE, false>(p, r0, g_d, kr0);
        fa_prefetch_16<KV_MODE, false>(p, r1, g_d, kr1);
        fa_prefetch_16<KV_MODE, true>(p, r0, g_d, vraw0);
        fa_prefetch_16<KV_MODE, true>(p, r1, g_d, vraw1);
        fa_st_h16(&S.sk[cell0][g_d * 16], fa_decode_16<KV_MODE, false>(kr0, g_d));
        fa_st_h16(&S.sk[cell1][g_d * 16], fa_decode_16<KV_MODE, false>(kr1, g_d));

        fa_lds_barrier();

        fa_f8 s0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        fa_f8 s1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        if (qg_active) {
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                const fa_h16 ka = qr[kk];
                s0 = fa_wmma(ka, fa_ld_h16(&S.sk[col     ][dim0 + kk * 16]), s0);
                s1 = fa_wmma(ka, fa_ld_h16(&S.sk[16 + col][dim0 + kk * 16]), s1);
            }
            if (dh == 1) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int r = 2 * i + half;
                    S.part[qg][r][c_a] = half ? s1[i] : s0[i];
                    S.part[qg][r][c_b] = half ? s0[i] : s1[i];
                }
            }
        }

        fa_lds_barrier();

        const fa_h16 vh0 = fa_decode_16<KV_MODE, true>(vraw0, g_d);
        const fa_h16 vh1 = fa_decode_16<KV_MODE, true>(vraw1, g_d);
#pragma unroll
        for (int dr = 0; dr < 16; ++dr) {
            const fa_h2 pair = {vh0[dr], vh1[dr]};
            *reinterpret_cast<uint32_t*>(&S.sv_t[g_d][dr * 40 + cell0]) = __builtin_bit_cast(uint32_t, pair);
        }

        if (qg_active && dh == 0) {
            const bool r0_ok = S.row[buf][col] >= 0;
            const bool r1_ok = S.row[buf][16 + col] >= 0;
            const uint32_t qm0 = S.qmask[buf][col];
            const uint32_t qm1 = S.qmask[buf][16 + col];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = 2 * i + half;
                const int my_r = qg * 2 + (r >> 3);
                const float pa = S.part[qg][r][c_a];
                const float pb = S.part[qg][r][c_b];
                const float sum0 = s0[i] + (half ? pb : pa);
                const float sum1 = s1[i] + (half ? pa : pb);
                const bool ok0 = r0_ok && (((qm0 >> my_r) & 1u) != 0u);
                const bool ok1 = r1_ok && (((qm1 >> my_r) & 1u) != 0u);
                const float v0 = ok0 ? (sum0 * kScaleLog2) : -INFINITY;
                const float v1 = ok1 ? (sum1 * kScaleLog2) : -INFINITY;
                float mx = fmaxf(v0, v1);
                mx = fmaxf(mx, __shfl_xor(mx, 8));
                mx = fmaxf(mx, __shfl_xor(mx, 4));
                mx = fmaxf(mx, __shfl_xor(mx, 2));
                mx = fmaxf(mx, __shfl_xor(mx, 1));
                const float m_old = m_row[i];
                const float m_new = fmaxf(m_old, mx);
                const float alpha = (m_old == -INFINITY) ? 0.0f : exp2f(m_old - m_new);
                const float e0 = (v0 == -INFINITY) ? 0.0f : exp2f(v0 - m_new);
                const float e1 = (v1 == -INFINITY) ? 0.0f : exp2f(v1 - m_new);
                float lc = e0 + e1;
                lc += __shfl_xor(lc, 8);
                lc += __shfl_xor(lc, 4);
                lc += __shfl_xor(lc, 2);
                lc += __shfl_xor(lc, 1);
                m_row[i] = m_new;
                l_row[i] = fmaf(l_row[i], alpha, lc);
                if (col == 0) S.alpha[qg][r] = alpha;
                S.p[qg][r][col     ] = static_cast<_Float16>(e0 * kPScale);
                S.p[qg][r][16 + col] = static_cast<_Float16>(e1 * kPScale);
            }
        }

        if (ch + 1 < ch_end) fill_meta(nbuf, ch + 1);
        fa_lds_barrier();

        if (qg_active) {
            float al[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) al[i] = S.alpha[qg][2 * i + half];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[j][i] *= al[i];
            }
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const fa_h16 pa = fa_ld_h16(&S.p[qg][col][ks * 16]);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const fa_h16 vb = fa_ld_h16(&S.sv_t[dh * 8 + j][col * 40 + ks * 16]);
                    acc[j] = fa_wmma(pa, vb, acc[j]);
                }
            }
        }
    }

    if (qg_active) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = 2 * i + half;
            const int qt = m0 + qg * 2 + (r >> 3);
            if (qt >= n_q) continue;
            const int h = kvh * G + (r & 7);
            const size_t base = (static_cast<size_t>(qt) * kVerifyUnionSplits + sp) * n_head + h;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                part_acc[base * HD + dim0 + j * 16 + col] = acc[j][i] * kPInvScale;
            }
            if (dh == 0 && col == 0) {
                part_m[base] = (l_row[i] > 0.0f) ? (m_row[i] * kLn2) : -FLT_MAX;
                part_l[base] = l_row[i];
            }
        }
    }
#else
    (void) q; (void) p; (void) union_ids; (void) union_mask; (void) d_union_n;
    (void) part_acc; (void) part_m; (void) part_l; (void) n_kv_heads; (void) page_size; (void) n_q;
    __builtin_trap();
#endif
}

__global__ void __launch_bounds__(256)
k_q4_verify_union_merge_gated(const float* __restrict__ part_acc, const float* __restrict__ part_m,
                              const float* __restrict__ part_l, const float* __restrict__ q_proj,
                              float* __restrict__ out, int n_head) {
    constexpr int HD = 256;
    const int head = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x);

    float M = -FLT_MAX;
#pragma unroll
    for (int sp = 0; sp < kVerifyUnionSplits; ++sp) {
        const size_t idx = (static_cast<size_t>(m) * kVerifyUnionSplits + sp) * n_head + head;
        M = fmaxf(M, part_m[idx]);
    }
    float L = 0.0f;
    float acc = 0.0f;
    if (M > -FLT_MAX * 0.5f) {
#pragma unroll
        for (int sp = 0; sp < kVerifyUnionSplits; ++sp) {
            const size_t idx = (static_cast<size_t>(m) * kVerifyUnionSplits + sp) * n_head + head;
            const float mc = part_m[idx];
            const float lc = part_l[idx];
            if (lc > 0.0f && mc > -FLT_MAX * 0.5f) {
                const float w = __expf(mc - M);
                L = fmaf(lc, w, L);
                acc = fmaf(part_acc[idx * HD + d], w, acc);
            }
        }
    }
    const float a = L > 0.0f ? (acc / L) : 0.0f;
    const size_t o_idx = (static_cast<size_t>(m) * n_head + head) * HD + d;
    const size_t g_idx = (static_cast<size_t>(m) * n_head + head) * (2 * HD) + HD + d;
    const float raw = q_proj[g_idx];
    out[o_idx] = a * (1.0f / (1.0f + expf(-raw)));
}

inline bool pf_fa_wmma_enabled() {
#if STRATA_WMMA_GFX11
    return Q4RuntimeConfig::get().pf_attn_wmma;
#else
    return false;
#endif
}

inline bool pf_score_wmma_enabled() {
#if STRATA_WMMA_GFX11
    return Q4RuntimeConfig::get().score_wmma;
#else
    return false;
#endif
}

inline bool verify_union_enabled() {
    return Q4RuntimeConfig::get().verify_union;
}

inline bool verify_union_wmma_enabled() {
#if STRATA_WMMA_GFX11
    return Q4RuntimeConfig::get().verify_wmma;
#else
    return false;
#endif
}

template <int KV_MODE, bool CAUSAL, bool GATE>
inline void launch_prefill_fa_wmma(const float* q, const K::QsaAttnPools& pools, const int32_t* ids,
                                   const int32_t* steps, const float* q_proj, float* out,
                                   int N, int pos0, int nkv, int cap, cudaStream_t stream) {
    if (N <= 0) return;
    const dim3 grid(static_cast<unsigned>((N + 7) / 8), static_cast<unsigned>(nkv));
    k_q4_prefill_fa_wmma<KV_MODE, CAUSAL, GATE><<<grid, 256, 0, stream>>>(
        q, pools, ids, steps, q_proj, out, N, pos0, nkv, cap);
}

inline bool launch_verify_union_attn(const AttnShape& s, const AttnState& st, AttnScratch& sc,
                                     const K::QsaAttnPools& pools, const int32_t* steps,
                                     const float* q_proj, float* out, int n, const K::QsaShapes& q,
                                     bool exact_mode, cudaStream_t stream,
                                     const int32_t* d_tree_anc = nullptr, const int32_t* d_tree_pos0 = nullptr) {
    if (!verify_union_enabled() || n < 2 || n > kAttnVerifyMax || s.hd != 256 || s.nh != s.nkv * 8) return false;
    if (d_tree_anc && st.max_ctx > 32768) return false;
    if (st.kv_fmt != kKvInt8 && st.kv_fmt != kKvFp16) return false;
    if (st.kv_fmt == kKvInt8 && (!pools.k_q || !pools.v_q || !pools.k_scale || !pools.v_scale)) return false;
    if (st.kv_fmt == kKvFp16 && (!pools.k_pool || !pools.v_pool)) return false;

    const size_t avail_floats = static_cast<size_t>(sc.attn_batch) * static_cast<size_t>(K::qsa_decode_attn_scratch_floats(sc.cap, q));
    const size_t max_u = static_cast<size_t>(n) * static_cast<size_t>(sc.cap);
    const size_t al4 = (max_u + 3u) & ~size_t(3);
    const size_t part_acc_f = static_cast<size_t>(n) * kVerifyUnionSplits * s.nh * s.hd;
    const size_t part_ml_f = (static_cast<size_t>(n) * kVerifyUnionSplits * s.nh + 3u) & ~size_t(3);
    const size_t need_floats = 4u + 2u * al4 + part_acc_f + 2u * part_ml_f;
    if (need_floats > avail_floats) return false;

    float* base = sc.attn_scratch;
    int32_t* d_union_n = reinterpret_cast<int32_t*>(base); base += 4;
    int32_t* union_ids = reinterpret_cast<int32_t*>(base); base += al4;
    uint32_t* union_mask = reinterpret_cast<uint32_t*>(base); base += al4;
    float* part_acc = base; base += part_acc_f;
    float* part_m = base; base += part_ml_f;
    float* part_l = base;

    if (d_tree_anc && d_tree_pos0) {
        k_q4_tree_verify_union_build<<<1, 256, 0, stream>>>(
            sc.sel_ids, steps, d_tree_pos0, d_tree_anc, n, sc.cap, union_ids, union_mask, d_union_n);
    } else {
        k_q4_verify_union_build<<<1, 256, 0, stream>>>(sc.sel_ids, steps, n, sc.cap, union_ids, union_mask, d_union_n);
    }

    // For N <= 4 on gfx1103, k_q4_verify_union_wmma (230 VGPR, 52 KiB LDS = 4 waves/SIMD) underperforms
    // k_q4_verify_union_split<KM, 2/3/4> (10 waves/SIMD) by 2.3-5.8 ms at 4K ctx; gate WMMA to N >= 5.
    if (!exact_mode && n >= 5 && verify_union_wmma_enabled()) {
        const unsigned mg = static_cast<unsigned>((n + 7) / 8);
        const dim3 grid(static_cast<unsigned>(kVerifyUnionSplits), static_cast<unsigned>(s.nkv), mg);
        if (st.kv_fmt == kKvInt8) {
            k_q4_verify_union_wmma<1><<<grid, 256, 0, stream>>>(
                sc.q, pools, union_ids, union_mask, d_union_n, part_acc, part_m, part_l,
                s.nkv, static_cast<int>(q.page_size), n);
        } else {
            k_q4_verify_union_wmma<0><<<grid, 256, 0, stream>>>(
                sc.q, pools, union_ids, union_mask, d_union_n, part_acc, part_m, part_l,
                s.nkv, static_cast<int>(q.page_size), n);
        }
    } else {
        auto launch_kv = [&](auto kv_tag) {
            constexpr int KM = decltype(kv_tag)::value;
            auto go = [&](auto m_tag) {
                constexpr int MG = decltype(m_tag)::value;
                const unsigned mg = static_cast<unsigned>((n + MG - 1) / MG);
                const dim3 grid(static_cast<unsigned>(kVerifyUnionSplits), static_cast<unsigned>(s.nkv), mg);
                k_q4_verify_union_split<KM, MG><<<grid, 256, 0, stream>>>(
                    sc.q, pools, union_ids, union_mask, d_union_n, part_acc, part_m, part_l,
                    s.nkv, static_cast<int>(q.page_size), n);
            };
            if (n == 2) go(std::integral_constant<int, 2>{});
            else if (n == 3 || n == 6) go(std::integral_constant<int, 3>{});
            else go(std::integral_constant<int, 4>{});
        };
        if (st.kv_fmt == kKvInt8) launch_kv(std::integral_constant<int, 1>{});
        else launch_kv(std::integral_constant<int, 0>{});
    }

    k_q4_verify_union_merge_gated<<<dim3(static_cast<unsigned>(s.nh), static_cast<unsigned>(n)), 256, 0, stream>>>(
        part_acc, part_m, part_l, q_proj, out, s.nh);
    return true;
}
#endif

bool halo_two_pass_on() {
    static const bool sub = halo_q4_env_sub("STRATA_HALO_Q4_TWO_PASS", true);
    return sub && halo_q4_fast();
}
int halo_two_pass_sb() {
    static const int sb = halo_q4_env_sub_int("STRATA_HALO_Q4_TWO_PASS_SB", halo_qsa::kCandSbDefault);
    return sb;
}
size_t halo_ix_extra_bytes(size_t pages) {
    if (!halo_two_pass_on()) return 0;
    const size_t n_sb = (pages + halo_qsa::kSbBlocks) / halo_qsa::kSbBlocks + 1;
    return al16((pages + 1) * sizeof(halo_qsa::HaloIxBlockI8)) + al16(n_sb * sizeof(halo_qsa::HaloIxSuperEnvI8));
}
size_t ward_ix_extra_bytes(int max_ctx) {
    return K::qsa_ward_lsa_enabled() ? al16((size_t) K::qsa_ward_state_bytes(max_ctx)) : 0;
}

// positions of the rows of a [N][per] row-major block: pos0 + row / per
__global__ void fill_pos_kernel(int32_t* pos, int rows, int per, int pos0) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows) pos[i] = pos0 + i / per;
}

__global__ void fill_iota_kernel(int32_t* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = i;
}

// index_qk_proj [N][(ixh+1)*ixd] -> qi [N][ixh*ixd], raw [N][ixd], and optional raw_save [N][ixd]
__global__ void split_idx_kernel(const float* __restrict__ idx, float* __restrict__ qi, float* __restrict__ raw, int N, int qw, int kw, float* __restrict__ raw_save = nullptr) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t) N * (qw + kw);
    if (i >= total) return;
    const size_t t = i / (qw + kw);
    const int c = (int) (i % (qw + kw));
    const float v = idx[i];
    if (c < qw) {
        qi[t * qw + c] = v;
    } else {
        const size_t ro = t * kw + (c - qw);
        raw[ro] = v;
        if (raw_save) raw_save[ro] = v;
    }
}

// fp16 KV append of N cells at pos0..: pool layout [page][kv_head][4][hd], identity page table
__global__ void kv_append_batch_kernel(uint16_t* __restrict__ kp, uint16_t* __restrict__ vp, const float* __restrict__ k, const float* __restrict__ v, int N,
                                       int pos0, int nkv, int hd) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t) N * nkv * hd;
    if (i >= total) return;
    const size_t t = i / ((size_t) nkv * hd);
    const int r = (int) (i % ((size_t) nkv * hd));
    const int h = r / hd, d = r % hd;
    const size_t cell = (size_t) pos0 + t;
    const size_t row = ((cell / 4) * nkv + h) * 4 + (cell % 4);
    kp[row * hd + d] = K::f16_from_f32(k[i]);
    vp[row * hd + d] = K::f16_from_f32(v[i]);
}

// STRATA_HALO_Q4: paged fp16 KV append reading physical page index from page_table[cell / 4]
__global__ void kv_append_batch_paged_kernel(uint16_t* __restrict__ kp, uint16_t* __restrict__ vp,
                                             const int32_t* __restrict__ page_table, const float* __restrict__ k,
                                             const float* __restrict__ v, int N, int pos0, int nkv, int hd) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t) N * nkv * hd;
    if (i >= total) return;
    const size_t t = i / ((size_t) nkv * hd);
    const int r = (int) (i % ((size_t) nkv * hd));
    const int h = r / hd, d = r % hd;
    const size_t cell = (size_t) pos0 + t;
    const int32_t page = page_table[cell / 4];
    if (page < 0) return;
    const size_t row = ((size_t) page * nkv + h) * 4 + (cell % 4);
    kp[row * hd + d] = K::f16_from_f32(k[i]);
    vp[row * hd + d] = K::f16_from_f32(v[i]);
}

__global__ void gamma_kernel(const float* __restrict__ w, float* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = 1.0f + w[i];
}

__global__ void fill_ones_kernel(int32_t* p, int n, int v) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = v;
}

// step records {pos, n_kv, n_bid, width} of N queries, written on the device (no host copy: nothing synchronises the stream).
// HF width: 512 complete groups + the unfinished group's tokens (NOT the GGUF engine's min(n_kv, budget + r - 1) cells).
__global__ void steps_kernel(int32_t* steps, int N, int pos0, int budget, int ixb) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= N) return;
    const int n_kv = pos0 + t + 1;
    int32_t* r = steps + (size_t) t * K::kStepCount;
    r[K::kStepPos] = pos0 + t;
    r[K::kStepNKv] = n_kv;
    r[K::kStepNBid] = n_kv / ixb;
    r[K::kStepWidth] = min(n_kv, budget + n_kv % ixb);
}
void upload_steps(const AttnShape& s, AttnScratch& sc, int N, int pos0, cudaStream_t st) {
    steps_kernel<<<(N + 127) / 128, 128, 0, st>>>(sc.steps, N, pos0, s.ix_budget, s.ixb);
}

// native_qsa_rms_norm_rope launches one block per row and refuses more than 65535 rows: long prefill chunks (N * 16 query rows) go in slices
void norm_rope_rows(const float* x, int in_stride, const float* gamma, float* out, int rows, int head_dim, int n_rot, float eps, const K::RopeScaling& sc, const int32_t* pos,
                    cudaStream_t stream) {
    constexpr int kMaxRows = 65535;
    for (int r0 = 0; r0 < rows; r0 += kMaxRows) {
        const int nr = std::min(kMaxRows, rows - r0);
        K::native_qsa_rms_norm_rope(x + (size_t) r0 * in_stride, in_stride, gamma, out + (size_t) r0 * head_dim, nr, head_dim, n_rot, eps, sc, pos + r0, stream);
    }
}

K::QsaAttnPools pools_of(const AttnState& st) {
    K::QsaAttnPools p;
    p.k_pool = st.k_pool;
    p.v_pool = st.v_pool;
    p.page_table = st.page_table;
    if (st.kv_fmt != kKvFp16) {   // --kv int8 | fp8 | k8v4 (p.fp8 took the process-wide switch when p was built)
        p.k_q = st.k_q;
        p.v_q = st.v_q;
        p.k_scale = st.k_scale;
        p.v_scale = st.v_scale;
        p.v_q4 = st.v_q4;
        p.k_q4 = st.k_q4;
    }
    return p;
}

int g_kv_fmt = kKvFp16;

// bytes of the K/V pools of `pages` pages (4 cells each) per format; fp16 is the 2 x al16 it always was
size_t kv_pool_bytes(const AttnShape& s, size_t pages, int fmt) {
    const size_t cells = pages * s.nkv * 4;
    if (fmt == kKvInt8 || fmt == kKvFp8) return 2 * al16(cells * s.hd) + 2 * al16(cells * (s.hd / 64) * 2);
    if (fmt == kKvQ4) return 2 * al16(cells * K::kv_q4_bytes_per_head(s.hd));
    if (fmt == kKvK8V4) return al16(cells * s.hd) + al16(cells * (s.hd / 64) * 2) + al16(cells * K::kv_q4_bytes_per_head(s.hd));
    return 2 * al16(cells * s.hd * 2);
}

// KV append of N tokens whose step records (kStepCount ints each, position in kStepPos, on the device) are `steps`: N == 1 is the decode token (the *_step kernels), N > 1 a
// batch / speculative window (the *_steps kernels).  Quantized formats only (fp16 has its own append kernels at the call sites).
void kv_append_fmt(const AttnShape& s, const AttnState& st, AttnScratch& sc, const float* k, const float* v, int N, const int32_t* steps, cudaStream_t stream) {
    const K::QsaShapes q = qshapes(s);
    const bool one = N == 1;
    const int32_t* d_steps = steps;
    if (st.kv_fmt == kKvInt8 || st.kv_fmt == kKvFp8) {
        if (one) K::kv_append_q8_step(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, d_steps, k, v, q, stream);
        else K::kv_append_q8_steps(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, steps, K::kStepCount, k, v, s.kv_width(), N, q, stream, nullptr);
    } else if (st.kv_fmt == kKvQ4) {   // q4_0: K and V rotated (K in place in sc.k, V into sc.v_rot), the queries are rotated by the caller
        K::fwht256_cuda(k, sc.k, (int64_t) (one ? 1 : N) * s.nkv, stream);
        K::fwht256_cuda(v, sc.v_rot, (int64_t) (one ? 1 : N) * s.nkv, stream);
        if (one) K::kv_append_q4_step(st.k_q4, st.v_q4, st.page_table, d_steps, sc.k, sc.v_rot, q, stream);
        else K::kv_append_q4_steps(st.k_q4, st.v_q4, st.page_table, steps, K::kStepCount, N, sc.k, sc.v_rot, q, stream);
    } else {   // k8v4: int8 K (unrotated, so the scores stay exact; both halves of the call write K's array) + rotated q4_0 V
        if (one) {
            K::kv_append_q8_step(st.k_q, st.k_q, st.k_scale, st.k_scale, st.page_table, d_steps, k, k, q, stream);
            K::fwht256_cuda(v, sc.v_rot, (int64_t) s.nkv, stream);
            K::kv_append_q4_step(st.v_q4, st.v_q4, st.page_table, d_steps, sc.v_rot, sc.v_rot, q, stream);
        } else {
            K::kv_append_q8_steps(st.k_q, st.k_q, st.k_scale, st.k_scale, st.page_table, steps, K::kStepCount, k, k, s.kv_width(), N, q, stream, nullptr);
            K::fwht256_cuda(v, sc.v_rot, (int64_t) N * s.nkv, stream);
            K::kv_append_q4_steps(st.v_q4, st.v_q4, st.page_table, steps, K::kStepCount, N, sc.v_rot, sc.v_rot, q, stream);
        }
    }
}

// the indexer append of N raw keys at p0 (steps already uploaded for these positions when !native)
void indexer_append(const AttnShape& s, const AttnWeights& w, const AttnState& st, AttnScratch& sc, const float* raw, int N, int p0, const AttnOptions& opt,
                    cudaStream_t stream, bool* steps_uploaded = nullptr) {
    const K::QsaShapes q = qshapes(s);
    const K::QsaIndexerBuffers ib{st.ix_tail, st.ix_dead, st.ix_pooled, st.ix_block_pos};
    if (opt.ix_native) {
        K::native_qsa_indexer_append_batch(raw, N, p0, 0, w.ixk_g, kEps, ib, q, st.max_ctx, K::rope_scaling(), stream);
    } else {
        if (!steps_uploaded || !*steps_uploaded) {
            upload_steps(s, sc, N, p0, stream);
            if (steps_uploaded) *steps_uploaded = true;
        }
        for (int t = 0; t < N; ++t)
            K::indexer_key_append(raw + (size_t) t * s.ixd, sc.steps + (size_t) t * K::kStepCount + K::kStepPos, 0, w.ixk_g, kEps, ib, q, g_cos, g_sin, stream);
    }
    if (st.ix_i8 && st.ix_env) {
        halo_qsa::halo_ix_update_range(st.ix_pooled, p0, N, static_cast<halo_qsa::HaloIxBlockI8*>(st.ix_i8),
                                       static_cast<halo_qsa::HaloIxSuperEnvI8*>(st.ix_env), stream);
    }
    if (st.ward.centroids && K::qsa_ward_lsa_enabled()) {
        K::qsa_ward_cluster_range(st.ix_pooled, (p0 + N) / s.ixb, st.ward, stream);
    }
}

// PR 3.1 (STRATA_QSA_VERIFY_SHARE): mean/anchor indexer query across M=2..9 verify rows + tail block union
__global__ void k_qsa_verify_mean_qi(const float* __restrict__ qi, float* __restrict__ out, int n, int qw, bool anchor_only) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= qw) return;
    if (anchor_only || n <= 1) {
        out[i] = qi[i];
        return;
    }
    float acc = 0.0f;
    for (int m = 0; m < n; ++m) acc += qi[(size_t) m * qw + i];
    out[i] = acc * (1.0f / (float) n);
}

// Union row 0's selected cells (< tail_lo) with all tail blocks covering [p - 4 .. p + n - 1].
// Writes shared_ids in place into sel_ids[0..shared_n-1] and stores shared_n in *d_shared_n (CUDA-Graph capturable).
__global__ void __launch_bounds__(256)
k_qsa_verify_union_tail(int32_t* __restrict__ sel_ids, const int32_t* __restrict__ steps, int n, int max_out,
                        int32_t* __restrict__ d_shared_n) {
    __shared__ int32_t s_ids[2080];
    __shared__ int32_t s_cnt;
    const int t = threadIdx.x;
    const int32_t p0 = steps[K::kStepPos];
    const int32_t w0 = steps[K::kStepWidth];
    const int32_t tail_lo = (p0 >= 4) ? ((p0 - 4) & ~3) : 0;
    const int32_t tail_hi = p0 + n - 1;
    if (t == 0) {
        int32_t cnt = 0;
        const int32_t lim = w0 < 2064 ? w0 : 2064;
        for (int32_t i = 0; i < lim; ++i) {
            const int32_t c = sel_ids[i];
            if (c < tail_lo && cnt < 2080) s_ids[cnt++] = c;
        }
        for (int32_t c = tail_lo; c <= tail_hi; ++c) {
            if (cnt < max_out && cnt < 2080) s_ids[cnt++] = c;
        }
        s_cnt = cnt;
        *d_shared_n = cnt;
    }
    __syncthreads();
    const int32_t cnt = s_cnt;
    for (int32_t i = t; i < cnt; i += blockDim.x) sel_ids[i] = s_ids[i];
}

inline bool env_truthy_local(const char* name) {
    const char* v = std::getenv(name);
    return v && v[0] && v[0] != '0' && v[0] != 'f' && v[0] != 'F' && v[0] != 'n' && v[0] != 'N';
}

bool qsa_verify_share_anchor_only() {
    return env_truthy_local("STRATA_QSA_VERIFY_SHARE_ANCHOR");
}

}  // namespace

bool qsa_verify_share_enabled() {
    if (env_truthy_local("STRATA_EXACT") || env_truthy_local("STRATA_Q4_ARCH_EXACT") ||
        env_truthy_local("STRATA_QSA_VERIFY_SHARE_EXACT")) {
        return false;
    }
    const char* v = std::getenv("STRATA_QSA_VERIFY_SHARE");
    if (v && v[0]) return env_truthy_local("STRATA_QSA_VERIFY_SHARE");
    return env_truthy_local("STRATA_Q4_ARCH");
}

bool attn_set_kv_format(int fmt) {
    if (fmt < kKvFp16 || fmt > kKvQ4 || (fmt == kKvFp8 && !K::kKvFp8Built)) return false;
    g_kv_fmt = fmt;
    K::kv_set_fp8(fmt == kKvFp8);
    return true;
}
int attn_kv_format() { return g_kv_fmt; }
bool attn_parse_kv_format(const char* name, int& fmt) {
    const std::string n = name ? name : "";
    if (n == "fp16") fmt = kKvFp16;
    else if (n == "int8") fmt = kKvInt8;
    else if (n == "fp8") fmt = kKvFp8;
    else if (n == "k8v4") fmt = kKvK8V4;
    else if (n == "q4_0" || n == "q4") fmt = kKvQ4;
    else return false;
    return true;
}
const char* attn_kv_format_name(int fmt) {
    return fmt == kKvInt8 ? "int8" : fmt == kKvFp8 ? "fp8" : fmt == kKvK8V4 ? "k8v4" :
           fmt == kKvQ4 ? "q4_0" : "fp16";
}
size_t attn_state_bytes(const AttnShape& s, int max_ctx) {
    const size_t pages = (size_t) max_ctx / 4;
    return kv_pool_bytes(s, pages, g_kv_fmt) + al16(pages * 4) + al16((size_t) kTail * s.ixd * 4) + al16((size_t) s.ixd * 4) + al16((pages + 1) * s.ixd * 4) + 16 +
           halo_ix_extra_bytes(pages) + ward_ix_extra_bytes(max_ctx);
}

bool attn_state_assign(const AttnShape& s, int max_ctx, void* base, AttnState& o) {
    if (!base || max_ctx % 4 != 0 || max_ctx < 8) return false;
    const size_t pages = (size_t) max_ctx / 4;
    uint8_t* p = (uint8_t*) base;
    o.max_ctx = max_ctx;
    o.kv_fmt = g_kv_fmt;
    {
        const size_t cells = pages * s.nkv * 4;
        if (g_kv_fmt == kKvFp16) {
            o.k_pool = (uint16_t*) p; p += al16(cells * s.hd * 2);
            o.v_pool = (uint16_t*) p; p += al16(cells * s.hd * 2);
        } else if (g_kv_fmt == kKvInt8 || g_kv_fmt == kKvFp8) {
            o.k_q = (int8_t*) p;      p += al16(cells * s.hd);
            o.v_q = (int8_t*) p;      p += al16(cells * s.hd);
            o.k_scale = (uint16_t*) p; p += al16(cells * (s.hd / 64) * 2);
            o.v_scale = (uint16_t*) p; p += al16(cells * (s.hd / 64) * 2);
        } else if (g_kv_fmt == kKvQ4) {
            o.k_q4 = (uint8_t*) p;    p += al16(cells * K::kv_q4_bytes_per_head(s.hd));
            o.v_q4 = (uint8_t*) p;    p += al16(cells * K::kv_q4_bytes_per_head(s.hd));
        } else {
            o.k_q = (int8_t*) p;      p += al16(cells * s.hd);
            o.k_scale = (uint16_t*) p; p += al16(cells * (s.hd / 64) * 2);
            o.v_q4 = (uint8_t*) p;    p += al16(cells * K::kv_q4_bytes_per_head(s.hd));
        }
    }
    o.page_table = (int32_t*) p; p += al16(pages * 4);
    o.ix_tail = (float*) p;   p += al16((size_t) kTail * s.ixd * 4);
    o.ix_dead = (float*) p;   p += al16((size_t) s.ixd * 4);
    o.ix_pooled = (float*) p; p += al16((pages + 1) * s.ixd * 4);
    o.ix_block_pos = (int32_t*) p; p += 16;
    if (halo_two_pass_on()) {
        const size_t n_sb = (pages + halo_qsa::kSbBlocks) / halo_qsa::kSbBlocks + 1;
        o.ix_i8 = p; p += al16((pages + 1) * sizeof(halo_qsa::HaloIxBlockI8));
        o.ix_env = p; p += al16(n_sb * sizeof(halo_qsa::HaloIxSuperEnvI8));
    } else {
        o.ix_i8 = nullptr;
        o.ix_env = nullptr;
    }
    if (K::qsa_ward_lsa_enabled()) {
        K::qsa_ward_state_assign(max_ctx, p, o.ward);
        p += ward_ix_extra_bytes(max_ctx);
    } else {
        o.ward = K::QsaWardState{};
    }
    fill_iota_kernel<<<static_cast<unsigned>((pages + 255) / 256), 256>>>(o.page_table, static_cast<int>(pages));
    return cudaStreamSynchronize(nullptr) == cudaSuccess;
}

int attn_kv_pool_specs(const AttnShape& s, int max_ctx, KvPoolSpec out[4]) {
    const uint64_t pos = (uint64_t) max_ctx;
    const uint64_t nkv = (uint64_t) s.nkv, hd = (uint64_t) s.hd;
    auto put = [&](int i, uint64_t per_cell) { out[i].per_cell = per_cell; out[i].full = per_cell * pos; };
    const uint64_t scale = nkv * (hd / 64) * 2, q4 = nkv * (uint64_t) K::kv_q4_bytes_per_head(s.hd);
    if (g_kv_fmt == kKvFp16) { put(0, nkv * hd * 2); put(1, nkv * hd * 2); return 2; }
    if (g_kv_fmt == kKvInt8 || g_kv_fmt == kKvFp8) { put(0, nkv * hd); put(1, nkv * hd); put(2, scale); put(3, scale); return 4; }
    if (g_kv_fmt == kKvQ4) { put(0, q4); put(1, q4); return 2; }
    put(0, nkv * hd); put(1, scale); put(2, q4); return 3;   // k8v4: K int8 + its scales, V q4_0
}

size_t attn_state_bytes_paged_meta(const AttnShape& s, int max_ctx) {
    const size_t pages = (size_t) max_ctx / 4;
    return al16((size_t) kTail * s.ixd * 4) + al16((size_t) s.ixd * 4) + al16((pages + 1) * s.ixd * 4) + 16 + halo_ix_extra_bytes(pages) + ward_ix_extra_bytes(max_ctx);
}

bool attn_state_assign_paged(const AttnShape& s, int max_ctx, void* meta_base, uint8_t* const* pools, int n_pools,
                             int32_t* ext_page_table, AttnState& o) {
    KvPoolSpec sp[4];
    if (!meta_base || !pools || !ext_page_table || max_ctx % 4 != 0 || max_ctx < 8 || n_pools != attn_kv_pool_specs(s, max_ctx, sp)) return false;
    const size_t pg = (size_t) max_ctx / 4;
    uint8_t* p = (uint8_t*) meta_base;
    o = AttnState{};
    o.max_ctx = max_ctx;
    o.kv_fmt = g_kv_fmt;
    o.paged = true;
    if (g_kv_fmt == kKvFp16) {
        o.k_pool = (uint16_t*) pools[0]; o.v_pool = (uint16_t*) pools[1];
    } else if (g_kv_fmt == kKvInt8 || g_kv_fmt == kKvFp8) {
        o.k_q = (int8_t*) pools[0]; o.v_q = (int8_t*) pools[1]; o.k_scale = (uint16_t*) pools[2]; o.v_scale = (uint16_t*) pools[3];
    } else if (g_kv_fmt == kKvQ4) {
        o.k_q4 = pools[0]; o.v_q4 = pools[1];
    } else {
        o.k_q = (int8_t*) pools[0]; o.k_scale = (uint16_t*) pools[1]; o.v_q4 = pools[2];
    }
    o.page_table = ext_page_table;
    o.ix_tail = (float*) p;   p += al16((size_t) kTail * s.ixd * 4);
    o.ix_dead = (float*) p;   p += al16((size_t) s.ixd * 4);
    o.ix_pooled = (float*) p; p += al16((pg + 1) * s.ixd * 4);
    o.ix_block_pos = (int32_t*) p; p += 16;
    if (halo_two_pass_on()) {
        const size_t n_sb = (pg + halo_qsa::kSbBlocks) / halo_qsa::kSbBlocks + 1;
        o.ix_i8 = p; p += al16((pg + 1) * sizeof(halo_qsa::HaloIxBlockI8));
        o.ix_env = p; p += al16(n_sb * sizeof(halo_qsa::HaloIxSuperEnvI8));
    }
    if (K::qsa_ward_lsa_enabled()) {
        K::qsa_ward_state_assign(max_ctx, p, o.ward);
        p += ward_ix_extra_bytes(max_ctx);
    }
    return true;
}

void attn_state_reset(const AttnShape& s, const AttnState& st, cudaStream_t stream) {
    const size_t pages = (size_t) st.max_ctx / 4;
    cudaMemsetAsync(st.ix_tail, 0, (size_t) kTail * s.ixd * 4, stream);
    cudaMemsetAsync(st.ix_dead, 0, (size_t) s.ixd * 4, stream);
    cudaMemsetAsync(st.ix_pooled, 0, (pages + 1) * s.ixd * 4, stream);
    cudaMemsetAsync(st.ix_block_pos, 0, 4, stream);
    if (st.ix_i8 && st.ix_env) {
        const size_t n_sb = (pages + halo_qsa::kSbBlocks) / halo_qsa::kSbBlocks + 1;
        cudaMemsetAsync(st.ix_i8, 0, (pages + 1) * sizeof(halo_qsa::HaloIxBlockI8), stream);
        cudaMemsetAsync(st.ix_env, 0, n_sb * sizeof(halo_qsa::HaloIxSuperEnvI8), stream);
    }
    if (st.ward.clustered_wins) K::qsa_ward_state_reset(st.ward, stream);
    // the KV pools need no clearing: cells are read only after they are written
}

size_t attn_scratch_bytes(const AttnShape& s, int max_n, int max_ctx) {
    const K::QsaShapes q = qshapes(s);
    const int cap = (int) K::qsa_selection_width(K::kTopkMaxCells, q);
    const int max_blocks = max_ctx / 4 + 2;
    const int sel_batch = std::min(256, std::max(1, max_n));
    const size_t attn_scr = (size_t) attn_batch_of(max_n) * K::qsa_decode_attn_scratch_floats(cap, q) * 4;
    const size_t tp_extra = (max_n >= 16 && halo_two_pass_on()) ? al16(halo_qsa::two_pass_scratch_bytes(sel_batch, max_ctx)) : 0;
    // Persistent across Phase 1 (norm+rope+append) -> Phase 2 (block select) -> Phase 3 (attention):
    const size_t fixed = al16((size_t) max_n * s.q_width() * 4) +
                         al16((size_t) max_n * s.nh * 4) +
                         al16((size_t) max_n * K::kStepCount * 4) +
                         al16((size_t) max_n * cap * 4);
    // Phase 1+2 only (strictly dead once sel_ids is written, before Phase 3 attention starts; sel_scores and tp_buf are mutually exclusive):
    const size_t v_rot_b = (g_kv_fmt == kKvK8V4 || g_kv_fmt == kKvQ4) ? al16((size_t) max_n * s.kv_width() * 4) : 0;
    const size_t sel_b = std::max(al16((size_t) sel_batch * max_blocks * 4), tp_extra);
    const size_t phase12 = al16((size_t) max_n * s.kv_width() * 4) +
                           al16((size_t) max_n * s.ixh * s.ixd * 4) +
                           al16((size_t) max_n * s.ixd * 4) +
                           v_rot_b + sel_b;
    // Phase 3 only (untouched until sel_ids is complete):
    const size_t phase3 = al16((size_t) max_n * s.q_width() * 4) + al16(attn_scr);
    return fixed + std::max(phase12, phase3) + 64;
}

bool attn_scratch_assign(const AttnShape& s, int max_n, int max_ctx, void* base, AttnScratch& o) {
    if (!base) return false;
    const K::QsaShapes q = qshapes(s);
    o.max_n = max_n;
    o.cap = (int) K::qsa_selection_width(K::kTopkMaxCells, q);
    o.max_blocks = max_ctx / 4 + 2;
    o.sel_batch = std::min(256, std::max(1, max_n));
    o.attn_batch = attn_batch_of(max_n);
    uint8_t* p = (uint8_t*) base;
    o.q       = (float*) p;   p += al16((size_t) max_n * s.q_width() * 4);
    o.pos     = (int32_t*) p; p += al16((size_t) max_n * s.nh * 4);
    o.steps   = (int32_t*) p; p += al16((size_t) max_n * K::kStepCount * 4);
    o.sel_ids = (int32_t*) p; p += al16((size_t) max_n * o.cap * 4);
    // Intra-aliased Phase 1+2 vs Phase 3 region (both start at `p`):
    uint8_t* p12 = p;
    o.k   = (float*) p12; p12 += al16((size_t) max_n * s.kv_width() * 4);
    o.qi  = (float*) p12; p12 += al16((size_t) max_n * s.ixh * s.ixd * 4);
    o.raw = (float*) p12; p12 += al16((size_t) max_n * s.ixd * 4);
    if (g_kv_fmt == kKvK8V4 || g_kv_fmt == kKvQ4) { o.v_rot = (float*) p12; p12 += al16((size_t) max_n * s.kv_width() * 4); }
    else o.v_rot = nullptr;
    o.sel_scores = (float*) p12;
    o.tp_buf = (max_n >= 16 && halo_two_pass_on()) ? (void*) p12 : nullptr;
    uint8_t* p3 = p;
    o.attn = (float*) p3; p3 += al16((size_t) max_n * s.q_width() * 4);
    o.attn_scratch = (float*) p3;
    return true;
}

void attn_gamma_1pw(const float* w, float* out, int n, cudaStream_t st) { gamma_kernel<<<(n + 127) / 128, 128, 0, st>>>(w, out, n); }

bool attn_global_init(const AttnShape& s, int max_pos, std::string& err) {
    if (!shape_ok(s, err)) return false;
    setenv("STRATA_ROPE_TABLE", "1", 1);
    if (std::getenv("STRATA_ATTN_DAILY") == nullptr) {
        setenv("STRATA_ATTN_DAILY", "1", 1);
    }
    if (g_cos) attn_global_release();
    const int pairs = s.n_rot / 2;
    const size_t n_elems = static_cast<size_t>(max_pos) * static_cast<size_t>(pairs);
    const size_t bytes = n_elems * sizeof(float);
    std::vector<float> hc(n_elems), hs(n_elems);
    K::build_rope_table(s.n_rot, K::rope_scaling(), max_pos, hc.data(), hs.data());
    if (global_pool().active()) {
        g_cos = static_cast<float*>(global_pool().alloc(ArenaKind::DeviceMutable, bytes, 256, "attn_rope_cos", err));
        if (!g_cos) return false;
        g_sin = static_cast<float*>(global_pool().alloc(ArenaKind::DeviceMutable, bytes, 256, "attn_rope_sin", err));
        if (!g_sin) {
            global_pool().free_slice(ArenaKind::DeviceMutable, g_cos);
            g_cos = nullptr;
            return false;
        }
        g_rope_from_pool = true;
    } else {
        if (cudaMalloc((void**) &g_cos, bytes) != cudaSuccess || cudaMalloc((void**) &g_sin, bytes) != cudaSuccess) {
            cudaFree(g_cos);
            cudaFree(g_sin);
            g_cos = g_sin = nullptr;
            err = "attn_global_init: cudaMalloc failed";
            return false;
        }
        g_rope_from_pool = false;
    }
    cudaMemcpy(g_cos, hc.data(), bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(g_sin, hs.data(), bytes, cudaMemcpyHostToDevice);
    K::rope_table_set(g_cos, g_sin, max_pos, K::rope_scaling());
    return true;
}

void attn_global_release() {
    if (g_cos) K::rope_table_release(g_cos);
    if (g_rope_from_pool) {
        if (g_cos) global_pool().free_slice(ArenaKind::DeviceMutable, g_cos);
        if (g_sin) global_pool().free_slice(ArenaKind::DeviceMutable, g_sin);
    } else {
        cudaFree(g_cos);
        cudaFree(g_sin);
    }
    g_cos = g_sin = nullptr;
    g_rope_from_pool = false;
}

size_t attn_verify_bytes(const AttnShape& s, int max_n) {
    const size_t n = static_cast<size_t>(std::max(kAttnVerifyMax, max_n));
    return al16((size_t) kTail * s.ixd * 4)
         + al16(n * s.ixd * 4)
         + 2 * al16((size_t) kAttnVerifyMax * s.kv_width() * 4);
}
bool attn_verify_assign(const AttnShape& s, void* base, AttnVerifyBuf& o, int max_n) {
    if (!base) return false;
    const int cap = std::max(kAttnVerifyMax, max_n);
    const size_t n = static_cast<size_t>(cap);
    uint8_t* p = (uint8_t*) base;
    o.tail_save = (float*) p; p += al16((size_t) kTail * s.ixd * 4);
    o.raw       = (float*) p; p += al16(n * s.ixd * 4);
    o.k_save    = (float*) p; p += al16((size_t) kAttnVerifyMax * s.kv_width() * 4);
    o.v_save    = (float*) p;
    o.n = 0;
    o.cap = cap;
    return true;
}

bool attn_run(const AttnShape& s, const AttnWeights& w, const AttnState& st, AttnScratch& sc, const float* q_proj, const float* k_proj, const float* v_proj,
              const float* idx_qk, int N, int pos0, float* out, cudaStream_t stream, std::string& err, const AttnOptions& opt, AttnVerifyBuf* vb) {
    if (!shape_ok(s, err)) return false;
    if (N < 1 || N > sc.max_n) { err = "attn_run: N out of range of the scratch"; return false; }
    if (pos0 < 0 || pos0 + N > st.max_ctx) { err = "attn_run: context exceeds max_ctx"; return false; }
    if (vb && N > kAttnVerifyMax) { err = "attn_run: a verify window holds at most 16 tokens"; return false; }
    const K::QsaShapes q = qshapes(s);
    const int qw = s.ixh * s.ixd;
    try {
        // 1. q / k norm + rope (q rows are the per-head [query | gate] rows of q_proj: stride 2*hd, the gate half is skipped), index split
        fill_pos_kernel<<<(N * s.nh + 255) / 256, 256, 0, stream>>>(sc.pos, N * s.nh, s.nh, pos0);
        norm_rope_rows(q_proj, 2 * s.hd, w.q_g, sc.q, N * s.nh, s.hd, s.n_rot, kEps, K::rope_scaling(), sc.pos, stream);
        fill_pos_kernel<<<(N * s.nkv + 255) / 256, 256, 0, stream>>>(sc.pos, N * s.nkv, s.nkv, pos0);
        norm_rope_rows(k_proj, s.hd, w.k_g, sc.k, N * s.nkv, s.hd, s.n_rot, kEps, K::rope_scaling(), sc.pos, stream);
        split_idx_kernel<<<(unsigned) (((size_t) N * (qw + s.ixd) + 255) / 256), 256, 0, stream>>>(idx_qk, sc.qi, sc.raw, N, qw, s.ixd);
        fill_pos_kernel<<<(N * s.ixh + 255) / 256, 256, 0, stream>>>(sc.pos, N * s.ixh, s.ixh, pos0);
        norm_rope_rows(sc.qi, s.ixd, w.ixq_g, sc.qi, N * s.ixh, s.ixd, s.n_rot, kEps, K::rope_scaling(), sc.pos, stream);
        // 2. KV append
        bool steps_uploaded = false;
        if (st.kv_fmt == kKvFp16) {
            const unsigned grid = (unsigned) (((size_t) N * s.kv_width() + 255) / 256);
            if (st.paged)
                kv_append_batch_paged_kernel<<<grid, 256, 0, stream>>>(st.k_pool, st.v_pool, st.page_table, sc.k, v_proj, N, pos0, s.nkv, s.hd);
            else
                kv_append_batch_kernel<<<grid, 256, 0, stream>>>(st.k_pool, st.v_pool, sc.k, v_proj, N, pos0, s.nkv, s.hd);
        } else {
            upload_steps(s, sc, N, pos0, stream);
            steps_uploaded = true;
            kv_append_fmt(s, st, sc, sc.k, v_proj, N, sc.steps, stream);
        }
        // 3. indexer append (a window keeps what it needs to be undone)
        if (vb) {
            cudaMemcpyAsync(vb->tail_save, st.ix_tail, (size_t) kTail * s.ixd * 4, cudaMemcpyDeviceToDevice, stream);
            cudaMemcpyAsync(vb->raw, sc.raw, (size_t) N * s.ixd * 4, cudaMemcpyDeviceToDevice, stream);
            vb->n = N;
            vb->pos0 = pos0;
        }
        indexer_append(s, w, st, sc, sc.raw, N, pos0, opt, stream, &steps_uploaded);
        // 4. selection: scores + top-k per query (HF widths in the step records)
        if (!steps_uploaded) {
            upload_steps(s, sc, N, pos0, stream);
            steps_uploaded = true;
        }
        const bool verify_share_ctx_ok = std::getenv("STRATA_QSA_VERIFY_SHARE") != nullptr || pos0 >= 4096;
        const bool use_verify_share = (vb != nullptr) && (N >= 2 && N <= 9) &&
                                      qsa_verify_share_enabled() && verify_share_ctx_ok &&
                                      ((uint64_t) N * K::qsa_decode_attn_scratch_floats(sc.cap + 16, q) <=
                                       (uint64_t) sc.attn_batch * K::qsa_decode_attn_scratch_floats(sc.cap, q));
        if (use_verify_share) {
            const int64_t active0 = (int64_t) ((pos0 + 1) / s.ixb) + 1;
            // sc.k is dead after Phase 1 KV append and disjoint from sc.qi & sc.sel_scores.
            k_qsa_verify_mean_qi<<<(qw + 255) / 256, 256, 0, stream>>>(sc.qi, sc.k, N, qw, qsa_verify_share_anchor_only());
            K::qsa_block_scores(st.ix_pooled, st.ix_dead, sc.k, sc.steps, 1, sc.max_blocks, q, sc.sel_scores, stream, active0);
            K::qsa_block_topk(sc.sel_scores, sc.steps, 1, sc.max_blocks, sc.cap, q, sc.sel_ids, stream, active0);
            int32_t* d_shared_n = sc.sel_ids + (size_t) N * sc.cap - 1;
            k_qsa_verify_union_tail<<<1, 256, 0, stream>>>(sc.sel_ids, sc.steps, N, sc.cap + 16, d_shared_n);
            if (st.kv_fmt == kKvQ4) K::fwht256_inplace_cuda(sc.q, (int64_t) N * s.nh, stream);
            const K::QsaAttnPools pools = pools_of(st);
            K::qsa_decode_attn_verify_shared(sc.q, pools, sc.sel_ids, d_shared_n, sc.steps, sc.cap, q, sc.attn_scratch, sc.attn, N, stream);
            if (st.kv_fmt == kKvK8V4 || st.kv_fmt == kKvQ4) K::fwht256_inplace_cuda(sc.attn, (int64_t) N * s.nh, stream);
            K::native_qsa_gate_apply(sc.attn, q_proj, out, N * s.nh, s.hd, stream);
            return launch_ok(err, "attn_run");
        }
        const K::QsaAttnPools pools = pools_of(st);
        const bool exact_mode = halo_q4_exact() || env_truthy_local("STRATA_EXACT");
#if defined(__HIPCC__)
        constexpr int fa_bq = 8;
        const bool fa_kv_ok = !K::qsa_pools_fp8(pools) &&
                              ((st.kv_fmt == kKvInt8 && pools.k_q && pools.v_q && pools.k_scale && pools.v_scale) ||
                               (st.kv_fmt == kKvFp16 && pools.k_pool && pools.v_pool) ||
                               (st.kv_fmt == kKvQ4 && pools.k_q4 && pools.v_q4) ||
                               (st.kv_fmt == kKvK8V4 && pools.k_q && pools.k_scale && pools.v_q4));
        const bool use_fa_wmma = (vb == nullptr) && opt.prompt_tc && !exact_mode && N > kAttnVerifyMax &&
                                 s.hd == 256 && s.nh == s.nkv * 8 && q.page_size == 4 &&
                                 fa_kv_ok && pf_fa_wmma_enabled();
        const int dense_limit = s.ix_budget + s.ixb - 1;   // n_kv <= width for pos <= 2050 (pos + 1 <= 2051)
        const int n_causal_raw = std::max(0, std::min(N, dense_limit - pos0));
        const int n_causal_aligned = use_fa_wmma ? ((n_causal_raw == N) ? N : ((n_causal_raw / fa_bq) * fa_bq)) : 0;
#else
        const bool use_fa_wmma = false;
        const int n_causal_aligned = 0;
#endif
        for (int t0 = 0; t0 < N; t0 += sc.sel_batch) {
            const int nb = std::min(sc.sel_batch, N - t0);
            if (use_fa_wmma && !opt.dump_sel && (t0 + nb <= n_causal_aligned)) continue;
            const int32_t* steps0 = sc.steps + (size_t) t0 * K::kStepCount;
            const int64_t active = (int64_t) ((pos0 + t0 + nb) / s.ixb) + 1;
            const float* qi0 = sc.qi + (size_t) t0 * qw;
            bool tp_done = false;
            if (st.ix_i8 && st.ix_env && sc.tp_buf && N >= 2) {   // STRATA_HALO_Q4 fast form: the two-pass int8 scorer selects by itself
                halo_qsa::TwoPassScratch tp;
                halo_qsa::two_pass_scratch_assign(sc.sel_batch, st.max_ctx, sc.tp_buf, tp);
                tp_done = halo_qsa::halo_qsa_two_pass_select(
                    static_cast<const halo_qsa::HaloIxBlockI8*>(st.ix_i8),
                    static_cast<const halo_qsa::HaloIxSuperEnvI8*>(st.ix_env),
                    qi0, steps0, nb, static_cast<int>(active), sc.cap, halo_two_pass_sb(), tp,
                    sc.sel_ids + (size_t) t0 * sc.cap, stream);
            }
            if (!tp_done && st.ward.centroids && K::qsa_ward_lsa_enabled()) {
                tp_done = K::qsa_block_select_ward_lsa(
                    st.ward, st.ix_pooled, st.ix_dead, qi0, steps0, nb, sc.max_blocks, sc.cap, q,
                    sc.sel_ids + (size_t) t0 * sc.cap, stream, active,
                    sc.sel_scores, (uint64_t) sc.sel_batch * (uint64_t) sc.max_blocks * sizeof(float));
            }
            if (!tp_done && K::qsa_lsa_scan_enabled() && active >= K::qsa_lsa_min_blocks()) {
                tp_done = K::qsa_block_select_lsa(
                    st.ix_pooled, st.ix_dead, qi0, steps0, nb, sc.max_blocks, sc.cap, q,
                    sc.sel_ids + (size_t) t0 * sc.cap, stream, active,
                    sc.sel_scores, (uint64_t) sc.sel_batch * (uint64_t) sc.max_blocks * sizeof(float));
            }
            if (!tp_done) {
                bool scored = false;
#if defined(__HIPCC__)
                if (opt.score_tc && !exact_mode && nb >= 4 && active >= 1 && s.ixh == 4 && s.ixd == 128 && s.ixb == 4 &&
                    pf_score_wmma_enabled()) {
                    const dim3 sgrid(static_cast<unsigned>((active + 31) / 32), static_cast<unsigned>((nb + 15) / 16));
                    k_q4_qsa_block_scores_wmma<<<sgrid, 128, 0, stream>>>(
                        st.ix_pooled, qi0, steps0, nb, sc.max_blocks, static_cast<int>(active), sc.sel_scores);
                    k_q4_qsa_block_scores_tail<<<static_cast<unsigned>(nb), 32, 0, stream>>>(
                        st.ix_dead, qi0, steps0, sc.max_blocks, sc.sel_scores);
                    scored = true;
                }
#endif
                if (!scored && !(opt.score_tc && K::qsa_block_scores_tc(st.ix_pooled, st.ix_dead, qi0, steps0, nb, sc.max_blocks, q, sc.sel_scores, stream, active)))
                    K::qsa_block_scores(st.ix_pooled, st.ix_dead, qi0, steps0, nb, sc.max_blocks, q, sc.sel_scores, stream, active);
                K::qsa_block_topk(sc.sel_scores, steps0, nb, sc.max_blocks, sc.cap, q, sc.sel_ids + (size_t) t0 * sc.cap, stream, active);
            }
        }
        // 5. attention over the selected tokens
        if (st.kv_fmt == kKvQ4) K::fwht256_inplace_cuda(sc.q, (int64_t) N * s.nh, stream);   // <Hq, Hk> = <q, k>
        bool done = false;
        bool gate_done = false;
#if defined(__HIPCC__)
        if (N >= 2 && N <= kAttnVerifyMax) {
            if (launch_verify_union_attn(s, st, sc, pools, sc.steps, q_proj, out, N, q, exact_mode, stream)) {
                done = true;
                gate_done = true;
            }
        }
        if (!done && use_fa_wmma) {
            auto run_fa = [&](auto kv_tag, auto gate_tag) {
                constexpr int KM = decltype(kv_tag)::value;
                constexpr bool GT = decltype(gate_tag)::value;
                float* dst = GT ? out : sc.attn;
                if (n_causal_aligned > 0) {
                    launch_prefill_fa_wmma<KM, true, GT>(
                        sc.q, pools, sc.sel_ids, sc.steps, q_proj, dst,
                        n_causal_aligned, pos0, s.nkv, sc.cap, stream);
                }
                if (n_causal_aligned < N) {
                    const int n_sp = N - n_causal_aligned;
                    launch_prefill_fa_wmma<KM, false, GT>(
                        sc.q + static_cast<size_t>(n_causal_aligned) * s.q_width(), pools,
                        sc.sel_ids + static_cast<size_t>(n_causal_aligned) * sc.cap,
                        sc.steps + static_cast<size_t>(n_causal_aligned) * K::kStepCount,
                        q_proj + static_cast<size_t>(n_causal_aligned) * 2 * s.q_width(),
                        dst + static_cast<size_t>(n_causal_aligned) * s.q_width(),
                        n_sp, pos0 + n_causal_aligned, s.nkv, sc.cap, stream);
                }
            };
            if (st.kv_fmt == kKvInt8) {
                run_fa(std::integral_constant<int, 1>{}, std::true_type{});
                done = true; gate_done = true;
            } else if (st.kv_fmt == kKvFp16) {
                run_fa(std::integral_constant<int, 0>{}, std::true_type{});
                done = true; gate_done = true;
            } else if (st.kv_fmt == kKvQ4) {
                run_fa(std::integral_constant<int, 2>{}, std::false_type{});
                done = true; gate_done = false;
            } else if (st.kv_fmt == kKvK8V4) {
                run_fa(std::integral_constant<int, 3>{}, std::false_type{});
                done = true; gate_done = false;
            }
        }
#endif
#if defined(__HIPCC__)
        const int max_chunks_pf = (sc.cap + 63) / 64;
        if (!done && st.kv_fmt == kKvInt8 && N >= 16 && s.hd == 256 && s.nh == s.nkv * 8 &&
            max_chunks_pf <= 36 && pools.k_q && pools.v_q && pools.k_scale && pools.v_scale) {
            static const bool pf_1pass = []() {
                const char* e = std::getenv("STRATA_Q4_PF_ATTN_1PASS");
                return !(e && e[0] == '0');
            }();
            static const int pf_nc = []() {
                const char* e = std::getenv("STRATA_Q4_PF_ATTN_NC");
                return (e && std::atoi(e) == 4) ? 4 : 8;
            }();
            if (pf_1pass) {
                const long long stride = static_cast<long long>(K::qsa_decode_attn_scratch_floats(sc.cap, q));
                for (int q0 = 0; q0 < N; q0 += sc.attn_batch) {
                    const int nb = std::min(sc.attn_batch, N - q0);
                    const dim3 grid(static_cast<unsigned>(nb), static_cast<unsigned>(s.nkv));
                    if (pf_nc == 4) {
                        k_q4_prefill_attn_i8<4><<<grid, 256, 0, stream>>>(
                            sc.q + static_cast<size_t>(q0) * s.q_width(), pools,
                            sc.sel_ids + static_cast<size_t>(q0) * sc.cap,
                            sc.steps + static_cast<size_t>(q0) * K::kStepCount,
                            q_proj + static_cast<size_t>(q0) * 2 * s.q_width(),
                            sc.attn_scratch,
                            out + static_cast<size_t>(q0) * s.q_width(),
                            s.nkv, static_cast<int>(q.page_size), sc.cap, max_chunks_pf, stride);
                    } else {
                        k_q4_prefill_attn_i8<8><<<grid, 256, 0, stream>>>(
                            sc.q + static_cast<size_t>(q0) * s.q_width(), pools,
                            sc.sel_ids + static_cast<size_t>(q0) * sc.cap,
                            sc.steps + static_cast<size_t>(q0) * K::kStepCount,
                            q_proj + static_cast<size_t>(q0) * 2 * s.q_width(),
                            sc.attn_scratch,
                            out + static_cast<size_t>(q0) * s.q_width(),
                            s.nkv, static_cast<int>(q.page_size), sc.cap, max_chunks_pf, stride);
                    }
                }
                done = true;
                gate_done = true;
            }
        }
#endif
        if (!done) {
            for (int t0 = 0; t0 < N; t0 += sc.attn_batch) {
                const int nb = std::min(sc.attn_batch, N - t0);
                K::qsa_decode_attn_batch(sc.q + (size_t) t0 * s.q_width(), pools, sc.sel_ids + (size_t) t0 * sc.cap, sc.steps + (size_t) t0 * K::kStepCount, sc.cap,
                                         q, sc.attn_scratch, sc.attn + (size_t) t0 * s.q_width(), nb, stream);
            }
        }
        if (st.kv_fmt == kKvK8V4 || st.kv_fmt == kKvQ4) K::fwht256_inplace_cuda(sc.attn, (int64_t) N * s.nh, stream);   // the values are stored rotated: rotate the mix back
        // 6. sigmoid output gate (second half of each q_proj head row)
        if (!gate_done) K::native_qsa_gate_apply(sc.attn, q_proj, out, N * s.nh, s.hd, stream);
    } catch (const std::exception& e) {
        err = std::string("attn_run: ") + e.what();
        return false;
    }
    return launch_ok(err, "attn_run");
}

// ---- graph-capturable decode
namespace {
__global__ void decode_pos_kernel(int32_t* pos, int32_t* steps, int p, int budget, int ixb) {
    const int i = threadIdx.x;
    if (i < 16) pos[i] = p;
    if (i == 0) {
        const int n_kv = p + 1;
        steps[K::kStepPos] = p;
        steps[K::kStepNKv] = n_kv;
        steps[K::kStepNBid] = n_kv / ixb;
        steps[K::kStepWidth] = min(n_kv, budget + n_kv % ixb);
    }
}
}  // namespace

size_t attn_decode_dev_bytes() { return 128; }
bool attn_decode_dev_assign(void* base, AttnDecodeDev& o) {
    if (!base) return false;
    o.pos = (int32_t*) base;
    o.steps = (int32_t*) ((uint8_t*) base + 64);
    return true;
}
void attn_decode_set_pos(const AttnShape& s, const AttnDecodeDev& d, int pos, cudaStream_t stream) {
    decode_pos_kernel<<<1, 32, 0, stream>>>(d.pos, d.steps, pos, s.ix_budget, s.ixb);
}

bool attn_decode_dev(const AttnShape& s, const AttnWeights& w, const AttnState& st, AttnScratch& sc, const AttnDecodeDev& d, const float* q_proj, const float* k_proj,
                     const float* v_proj, const float* idx_qk, float* out, cudaStream_t stream, std::string& err,
                     int64_t active_blocks_cap) {
    if (!shape_ok(s, err)) return false;
    if (s.nh > 16 || s.nkv > 16 || s.ixh > 16) { err = "attn_decode_dev: more than 16 rows per token"; return false; }
    const K::QsaShapes q = qshapes(s);
    const int qw = s.ixh * s.ixd;
    try {
        K::native_qsa_rms_norm_rope(q_proj, 2 * s.hd, w.q_g, sc.q, s.nh, s.hd, s.n_rot, kEps, K::rope_scaling(), d.pos, stream);
        K::native_qsa_rms_norm_rope(k_proj, s.hd, w.k_g, sc.k, s.nkv, s.hd, s.n_rot, kEps, K::rope_scaling(), d.pos, stream);
        split_idx_kernel<<<(unsigned) ((qw + s.ixd + 255) / 256), 256, 0, stream>>>(idx_qk, sc.qi, sc.raw, 1, qw, s.ixd);
        K::native_qsa_rms_norm_rope(sc.qi, s.ixd, w.ixq_g, sc.qi, s.ixh, s.ixd, s.n_rot, kEps, K::rope_scaling(), d.pos, stream);
        if (st.kv_fmt == kKvFp16) K::kv_append_step(st.k_pool, st.v_pool, st.page_table, d.steps, sc.k, v_proj, q, stream);
        else kv_append_fmt(s, st, sc, sc.k, v_proj, 1, d.steps, stream);
        const K::QsaIndexerBuffers ib{st.ix_tail, st.ix_dead, st.ix_pooled, st.ix_block_pos};
        K::native_qsa_indexer_append(sc.raw, d.steps + K::kStepPos, 0, w.ixk_g, kEps, ib, q, st.max_ctx, K::rope_scaling(), stream);
        if (st.ix_i8 && st.ix_env) {
            halo_qsa::k_halo_ix_sync_dev_step<<<1, 128, 0, stream>>>(
                st.ix_pooled, d.steps + K::kStepNKv, static_cast<halo_qsa::HaloIxBlockI8*>(st.ix_i8),
                static_cast<halo_qsa::HaloIxSuperEnvI8*>(st.ix_env));
        }
        bool ward_sel_done = false;
        if (st.ward.centroids && K::qsa_ward_lsa_enabled()) {
            K::qsa_ward_cluster_dev_step(st.ix_pooled, d.steps, st.ward, stream);
            ward_sel_done = K::qsa_block_select_ward_lsa(
                st.ward, st.ix_pooled, st.ix_dead, sc.qi, d.steps, 1, sc.max_blocks, sc.cap, q,
                sc.sel_ids, stream, active_blocks_cap,
                sc.sel_scores, (uint64_t) sc.sel_batch * (uint64_t) sc.max_blocks * sizeof(float));
        }
        if (!ward_sel_done) {
            K::qsa_block_scores(st.ix_pooled, st.ix_dead, sc.qi, d.steps, 1, sc.max_blocks, q, sc.sel_scores, stream, active_blocks_cap);
            K::qsa_block_topk(sc.sel_scores, d.steps, 1, sc.max_blocks, sc.cap, q, sc.sel_ids, stream, active_blocks_cap);
        }
        if (st.kv_fmt == kKvQ4) K::fwht256_inplace_cuda(sc.q, (int64_t) s.nh, stream);
        K::qsa_decode_attn_batch(sc.q, pools_of(st), sc.sel_ids, d.steps, sc.cap, q, sc.attn_scratch, sc.attn, 1, stream);
        if (st.kv_fmt == kKvK8V4 || st.kv_fmt == kKvQ4) K::fwht256_inplace_cuda(sc.attn, (int64_t) s.nh, stream);
        K::native_qsa_gate_apply(sc.attn, q_proj, out, s.nh, s.hd, stream);
    } catch (const std::exception& e) {
        char dbg[512];
        std::snprintf(dbg, sizeof dbg, " [q=%p qg=%p out=%p pos=%p stream=%p nh=%d nkv=%d hd=%d ixd=%d rot=%d scaling.type=%d base=%g]", (const void*) q_proj, (const void*) w.q_g,
                      (const void*) sc.q, (const void*) d.pos, (void*) stream, s.nh, s.nkv, s.hd, s.ixd, s.n_rot, (int) K::rope_scaling().type, K::rope_scaling().freq_base);
        err = std::string("attn_decode_dev: ") + e.what() + dbg;
        return false;
    }
    return launch_ok(err, "attn_decode_dev");
}

// ---- graph-capturable windows
namespace {
__global__ void win_pos_kernel(const AttnShape s, int32_t* pos_q, int32_t* pos_k, int32_t* pos_i, int32_t* steps, int pos0, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < kAttnVerifyWideMax * 16) pos_q[i] = pos0 + min(i / s.nh, n - 1);
    if (i < kAttnVerifyWideMax * 16) pos_k[i] = pos0 + min(i / s.nkv, n - 1);
    if (i < kAttnVerifyWideMax * 16) pos_i[i] = pos0 + min(i / s.ixh, n - 1);
    if (i < n) {
        const int n_kv = pos0 + i + 1;
        int32_t* r = steps + (size_t) i * K::kStepCount;
        r[K::kStepPos] = pos0 + i;
        r[K::kStepNKv] = n_kv;
        r[K::kStepNBid] = n_kv / s.ixb;
        r[K::kStepWidth] = min(n_kv, s.ix_budget + n_kv % s.ixb);
    }
}
// fp16 KV append of n cells at the positions of the step records
__global__ void kv_append_win_kernel(uint16_t* __restrict__ kp, uint16_t* __restrict__ vp, const float* __restrict__ k, const float* __restrict__ v, int n, int nkv, int hd,
                                     const int32_t* __restrict__ steps) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t) n * nkv * hd;
    if (i >= total) return;
    const size_t t = i / ((size_t) nkv * hd);
    const int r = (int) (i % ((size_t) nkv * hd));
    const int h = r / hd, dd = r % hd;
    const size_t cell = (size_t) steps[t * K::kStepCount + K::kStepPos];
    const size_t row = ((cell / 4) * nkv + h) * 4 + (cell % 4);
    kp[row * hd + dd] = K::f16_from_f32(k[i]);
    vp[row * hd + dd] = K::f16_from_f32(v[i]);
}
__global__ void kv_append_win_paged_kernel(uint16_t* __restrict__ kp, uint16_t* __restrict__ vp, const int32_t* __restrict__ page_table,
                                           const float* __restrict__ k, const float* __restrict__ v, int n, int nkv, int hd,
                                           const int32_t* __restrict__ steps) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t) n * nkv * hd;
    if (i >= total) return;
    const size_t t = i / ((size_t) nkv * hd);
    const int r = (int) (i % ((size_t) nkv * hd));
    const int h = r / hd, dd = r % hd;
    const size_t cell = (size_t) steps[t * K::kStepCount + K::kStepPos];
    const int32_t page = page_table[cell / 4];
    if (page < 0) return;
    const size_t row = ((size_t) page * nkv + h) * 4 + (cell % 4);
    kp[row * hd + dd] = K::f16_from_f32(k[i]);
    vp[row * hd + dd] = K::f16_from_f32(v[i]);
}
// positions of the commit's re-append: the first *keep tokens keep their position, the others become -1 (the append skips out-of-range positions)
__global__ void commit_pos_kernel(int32_t* posc, const int32_t* steps, const int32_t* keep, int n) {
    const int t = threadIdx.x;
    if (t < n) posc[t] = t < *keep ? steps[t * K::kStepCount + K::kStepPos] : -1;
}
// Fused tail restore (vb.tail_save -> st.ix_tail) + commit_pos_kernel: eliminates 10 D2D blit launches + 10 barriers per verify commit!
__global__ void commit_prep_kernel(float* __restrict__ ix_tail, const float* __restrict__ tail_save, int tail_floats,
                                   int32_t* __restrict__ posc, const int32_t* __restrict__ steps, const int32_t* __restrict__ keep, int n) {
    const int tid = static_cast<int>(threadIdx.x);
    for (int i = tid; i < tail_floats; i += static_cast<int>(blockDim.x)) ix_tail[i] = tail_save[i];
    if (tid < n) posc[tid] = tid < *keep ? steps[tid * K::kStepCount + K::kStepPos] : -1;
}
}  // namespace

size_t attn_win_dev_bytes(const AttnShape&) { return 32768; }
bool attn_win_dev_assign(const AttnShape&, void* base, AttnWinDev& o) {
    if (!base) return false;
    uint8_t* p = (uint8_t*) base;
    o.pos_q     = (int32_t*) p; p += 4096;
    o.pos_k     = (int32_t*) p; p += 4096;
    o.pos_i     = (int32_t*) p; p += 4096;
    o.steps     = (int32_t*) p; p += 2048;
    o.posc      = (int32_t*) p; p += 2048;
    o.steps_kv  = (int32_t*) p; p += 2048;
    o.steps_win = (int32_t*) p; p += 2048;
    o.pos0_save = (int32_t*) p;
    return true;
}
void attn_win_set_pos(const AttnShape& s, const AttnWinDev& d, int pos0, int n, cudaStream_t stream) {
    win_pos_kernel<<<4, 256, 0, stream>>>(s, d.pos_q, d.pos_k, d.pos_i, d.steps, pos0, n);
}
// the same with the first position in DEVICE memory: *pos0_dev + add (MTP drafter: the position depends on the accepted count of the window before)
namespace {
__global__ void win_pos_dev_kernel(const AttnShape s, int32_t* pos_q, int32_t* pos_k, int32_t* pos_i, int32_t* steps, const int32_t* pos0p, int add, int n) {
    const int pos0 = *pos0p + add;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < kAttnVerifyWideMax * 16) pos_q[i] = pos0 + min(i / s.nh, n - 1);
    if (i < kAttnVerifyWideMax * 16) pos_k[i] = pos0 + min(i / s.nkv, n - 1);
    if (i < kAttnVerifyWideMax * 16) pos_i[i] = pos0 + min(i / s.ixh, n - 1);
    if (i < n) {
        const int n_kv = pos0 + i + 1;
        int32_t* r = steps + (size_t) i * K::kStepCount;
        r[K::kStepPos] = pos0 + i;
        r[K::kStepNKv] = n_kv;
        r[K::kStepNBid] = n_kv / s.ixb;
        r[K::kStepWidth] = min(n_kv, s.ix_budget + n_kv % s.ixb);
    }
}
}  // namespace
void attn_win_set_pos_dev(const AttnShape& s, const AttnWinDev& d, const int32_t* pos0_dev, int add, int n, cudaStream_t stream) {
    win_pos_dev_kernel<<<4, 256, 0, stream>>>(s, d.pos_q, d.pos_k, d.pos_i, d.steps, pos0_dev, add, n);
}

bool attn_window_dev(const AttnShape& s, const AttnWeights& w, const AttnState& st, AttnScratch& sc, const AttnWinDev& d, const AttnVerifyBuf& vb, int n, const float* q_proj,
                     const float* k_proj, const float* v_proj, const float* idx_qk, float* out, cudaStream_t stream, std::string& err) {
    if (!shape_ok(s, err)) return false;
    if (n < 1 || n > vb.cap || n > sc.max_n || s.nh > 16 || s.nkv > 16 || s.ixh > 16) { err = "attn_window_dev: n out of range"; return false; }
    const K::QsaShapes q = qshapes(s);
    const int qw = s.ixh * s.ixd;
    try {
        // Pass 1 (all 4 kernels/copies read/write strictly disjoint buffers; vb.raw copy fused into split_idx_kernel!)
        {
            q4kfd::ConcurrentScope conc(stream);
            K::native_qsa_rms_norm_rope(q_proj, 2 * s.hd, w.q_g, sc.q, n * s.nh, s.hd, s.n_rot, kEps, K::rope_scaling(), d.pos_q, stream);
            K::native_qsa_rms_norm_rope(k_proj, s.hd, w.k_g, sc.k, n * s.nkv, s.hd, s.n_rot, kEps, K::rope_scaling(), d.pos_k, stream);
            split_idx_kernel<<<(unsigned) (((size_t) n * (qw + s.ixd) + 255) / 256), 256, 0, stream>>>(idx_qk, sc.qi, sc.raw, n, qw, s.ixd, vb.raw);
            cudaMemcpyAsync(vb.tail_save, st.ix_tail, (size_t) kTail * s.ixd * 4, cudaMemcpyDeviceToDevice, stream);
        }
        // Pass 2 (kv_append on sc.k/v_proj, qi norm+rope on sc.qi, and indexer append on sc.raw -> st.ix_* are 100% disjoint;
        // guard ConcurrentScope to single-kernel kv_append formats since Q4/K8V4 run fwht256 -> kv_append_q4 sequentially!)
        const K::QsaIndexerBuffers ib{st.ix_tail, st.ix_dead, st.ix_pooled, st.ix_block_pos};
        const bool kv_one_kernel = (st.kv_fmt == kKvFp16 || st.kv_fmt == kKvInt8 || st.kv_fmt == kKvFp8);
        {
            q4kfd::ConcurrentScope conc(stream, kv_one_kernel);
            if (st.kv_fmt == kKvFp16) {
                const unsigned grid = (unsigned) (((size_t) n * s.kv_width() + 255) / 256);
                if (st.paged)
                    kv_append_win_paged_kernel<<<grid, 256, 0, stream>>>(st.k_pool, st.v_pool, st.page_table, sc.k, v_proj, n, s.nkv, s.hd, d.steps);
                else
                    kv_append_win_kernel<<<grid, 256, 0, stream>>>(st.k_pool, st.v_pool, sc.k, v_proj, n, s.nkv, s.hd, d.steps);
            } else kv_append_fmt(s, st, sc, sc.k, v_proj, n, d.steps, stream);   // --kv int8 | fp8 | k8v4 | q4_0: the window's cells go through the format's own append (device step records)
            if (st.kv_fmt == kKvQ4) K::fwht256_inplace_cuda(sc.q, (int64_t) n * s.nh, stream);   // <Hq, Hk> = <q, k>
            K::native_qsa_rms_norm_rope(sc.qi, s.ixd, w.ixq_g, sc.qi, n * s.ixh, s.ixd, s.n_rot, kEps, K::rope_scaling(), d.pos_i, stream);
            K::native_qsa_indexer_append_steps(sc.raw, d.steps + K::kStepPos, K::kStepCount, n, 0, w.ixk_g, kEps, ib, q, st.max_ctx, K::rope_scaling(), stream);
        }
        const bool verify_share_ctx_ok = std::getenv("STRATA_QSA_VERIFY_SHARE") != nullptr || st.max_ctx >= 4096;
        const bool use_verify_share = (n >= 2 && n <= 9) && qsa_verify_share_enabled() &&
                                      verify_share_ctx_ok &&
                                      ((uint64_t) n * K::qsa_decode_attn_scratch_floats(sc.cap + 16, q) <=
                                       (uint64_t) sc.attn_batch * K::qsa_decode_attn_scratch_floats(sc.cap, q));
        if (use_verify_share) {
            // sc.k is dead after Pass 2 KV append and disjoint from sc.qi & sc.sel_scores.
            k_qsa_verify_mean_qi<<<(qw + 255) / 256, 256, 0, stream>>>(sc.qi, sc.k, n, qw, qsa_verify_share_anchor_only());
            K::qsa_block_scores(st.ix_pooled, st.ix_dead, sc.k, d.steps, 1, sc.max_blocks, q, sc.sel_scores, stream);
            K::qsa_block_topk(sc.sel_scores, d.steps, 1, sc.max_blocks, sc.cap, q, sc.sel_ids, stream);
            int32_t* d_shared_n = sc.sel_ids + (size_t) n * sc.cap - 1;
            k_qsa_verify_union_tail<<<1, 256, 0, stream>>>(sc.sel_ids, d.steps, n, sc.cap + 16, d_shared_n);
            const K::QsaAttnPools pools = pools_of(st);
            K::qsa_decode_attn_verify_shared(sc.q, pools, sc.sel_ids, d_shared_n, d.steps, sc.cap, q, sc.attn_scratch, sc.attn, n, stream);
            if (st.kv_fmt == kKvK8V4 || st.kv_fmt == kKvQ4) K::fwht256_inplace_cuda(sc.attn, (int64_t) n * s.nh, stream);
            K::native_qsa_gate_apply(sc.attn, q_proj, out, n * s.nh, s.hd, stream);
            return launch_ok(err, "attn_window_dev");
        }
        bool tp_done = false;
        if (st.max_ctx > 8192 && st.ix_i8 && st.ix_env && sc.tp_buf && n >= 2) {
            halo_qsa::TwoPassScratch tp;
            halo_qsa::two_pass_scratch_assign(sc.sel_batch, st.max_ctx, sc.tp_buf, tp);
            tp_done = halo_qsa::halo_qsa_two_pass_select(
                static_cast<const halo_qsa::HaloIxBlockI8*>(st.ix_i8),
                static_cast<const halo_qsa::HaloIxSuperEnvI8*>(st.ix_env),
                sc.qi, d.steps, n, sc.max_blocks, sc.cap, halo_two_pass_sb(), tp, sc.sel_ids, stream);
        }
        if (!tp_done) {
            K::qsa_block_scores(st.ix_pooled, st.ix_dead, sc.qi, d.steps, n, sc.max_blocks, q, sc.sel_scores, stream);             // capacity grid (active = -1)
            K::qsa_block_topk(sc.sel_scores, d.steps, n, sc.max_blocks, sc.cap, q, sc.sel_ids, stream);
        }
        const K::QsaAttnPools pools = pools_of(st);
#if defined(__HIPCC__)
        const bool exact_mode = halo_q4_exact() || env_truthy_local("STRATA_EXACT");
        if (n >= 2 && n <= kAttnVerifyMax && launch_verify_union_attn(s, st, sc, pools, d.steps, q_proj, out, n, q, exact_mode, stream)) {
            return launch_ok(err, "attn_window_dev");
        }
#endif
        for (int t0 = 0; t0 < n; t0 += sc.attn_batch) {
            const int nb = std::min(sc.attn_batch, n - t0);
            K::qsa_decode_attn_batch(sc.q + (size_t) t0 * s.q_width(), pools, sc.sel_ids + (size_t) t0 * sc.cap,
                                     d.steps + (size_t) t0 * K::kStepCount, sc.cap, q, sc.attn_scratch,
                                     sc.attn + (size_t) t0 * s.q_width(), nb, stream);
        }
        if (st.kv_fmt == kKvK8V4 || st.kv_fmt == kKvQ4) K::fwht256_inplace_cuda(sc.attn, (int64_t) n * s.nh, stream);   // the values are stored rotated: rotate the mix back
        K::native_qsa_gate_apply(sc.attn, q_proj, out, n * s.nh, s.hd, stream);
    } catch (const std::exception& e) {
        err = std::string("attn_window_dev: ") + e.what();
        return false;
    }
    return launch_ok(err, "attn_window_dev");
}

bool attn_window_commit_dev(const AttnShape& s, const AttnWeights& w, const AttnState& st, const AttnWinDev& d, const AttnVerifyBuf& vb, int n, const int32_t* keep_dev,
                            cudaStream_t stream, std::string& err) {
    if (n < 1 || n > vb.cap) { err = "attn_window_commit_dev: n out of range"; return false; }
    const K::QsaShapes q = qshapes(s);
    try {
        commit_prep_kernel<<<1, 256, 0, stream>>>(st.ix_tail, vb.tail_save, kTail * s.ixd, d.posc, d.steps, keep_dev, n);
        const K::QsaIndexerBuffers ib{st.ix_tail, st.ix_dead, st.ix_pooled, st.ix_block_pos};
        K::native_qsa_indexer_append_steps(vb.raw, d.posc, 1, n, 0, w.ixk_g, kEps, ib, q, st.max_ctx, K::rope_scaling(), stream);
        if (st.ix_i8 && st.ix_env) {
            halo_qsa::k_halo_ix_sync_dev_win<<<1, 128, 0, stream>>>(
                st.ix_pooled, d.steps + K::kStepPos, keep_dev, static_cast<halo_qsa::HaloIxBlockI8*>(st.ix_i8),
                static_cast<halo_qsa::HaloIxSuperEnvI8*>(st.ix_env));
        }
    } catch (const std::exception& e) {
        err = std::string("attn_window_commit_dev: ") + e.what();
        return false;
    }
    return launch_ok(err, "attn_window_commit_dev");
}

// ---- Blackwell Stage 9: graph-capturable m<=16 tree verify + commit (100% greedy bit-identical to T=1)
namespace {

__global__ void win_tree_pos_dev_kernel(const AttnShape s,
                                        int32_t* __restrict__ pos_q,
                                        int32_t* __restrict__ pos_k,
                                        int32_t* __restrict__ pos_i,
                                        int32_t* __restrict__ steps,
                                        int32_t* __restrict__ steps_kv,
                                        int32_t* __restrict__ pos0_save,
                                        const int32_t* __restrict__ pos0p,
                                        const int32_t* __restrict__ d_depth,
                                        const int32_t* __restrict__ d_kv_slot,
                                        int n) {
    const int pos0 = *pos0p;
    const int i = threadIdx.x;
    if (i == 0) *pos0_save = pos0;
    if (i < 16 * 16) {
        const int tq = min(i / s.nh, n - 1);
        const int tk = min(i / s.nkv, n - 1);
        const int ti = min(i / s.ixh, n - 1);
        pos_q[i] = pos0 + d_depth[tq];
        pos_k[i] = pos0 + d_depth[tk];
        pos_i[i] = pos0 + d_depth[ti];
    }
    if (i < n) {
        const int dep = d_depth[i];
        const int lpos = pos0 + dep;
        const int n_kv = lpos + 1;
        int32_t* r = steps + (size_t) i * K::kStepCount;
        r[K::kStepPos]   = lpos;
        r[K::kStepNKv]   = n_kv;
        r[K::kStepNBid]  = n_kv / s.ixb;
        r[K::kStepWidth] = min(n_kv, s.ix_budget + n_kv % s.ixb);

        // Provisional KV write places node i into unique cell pos0 + kv_slot (zero sibling/step collision)
        const int kv_slot = d_kv_slot ? d_kv_slot[i] : i;
        int32_t* rk = steps_kv + (size_t) i * K::kStepCount;
        rk[K::kStepPos]   = pos0 + kv_slot;
        rk[K::kStepNKv]   = pos0 + kv_slot + 1;
        rk[K::kStepNBid]  = (pos0 + kv_slot + 1) / s.ixb;
        rk[K::kStepWidth] = min(pos0 + kv_slot + 1, s.ix_budget + (pos0 + kv_slot + 1) % s.ixb);
    }
}

__global__ void scatter_raw_slots_kernel(const float* __restrict__ src,
                                         float* __restrict__ dst,
                                         const int32_t* __restrict__ slots,
                                         int n, int ixd) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * ixd) return;
    const int r = idx / ixd;
    const int c = idx - r * ixd;
    const int s = slots[r];
    if (s >= 0 && s < kAttnVerifyMax) dst[(size_t) s * ixd + c] = src[idx];
}

// Exact per-node intra-window indexer block score for completed 4-token blocks b in [pos0/4, n_bid[t]).
// Matches native_qsa_indexer.cu bit-for-bit without mutating st.ix_tail or st.ix_pooled.
// Grid: (n, 5), Block: 128 (4 warps = ixd=128 dims).
__global__ void __launch_bounds__(128)
k_tree_intra_block_scores(const float* __restrict__ ix_tail,
                          const float* __restrict__ raw_win,
                          const float* __restrict__ ixk_g,
                          const float* __restrict__ qi,
                          const int32_t* __restrict__ steps,
                          const int32_t* __restrict__ pos0p,
                          const int32_t* __restrict__ d_anc,
                          const float* __restrict__ cos_tab,
                          const float* __restrict__ sin_tab,
                          int max_blocks,
                          float* __restrict__ sel_scores) {
    const int t = blockIdx.x;
    const int b_off = blockIdx.y;
    const int d = threadIdx.x;   // 0..127
    const int pos0 = *pos0p;
    const int b0 = pos0 / 4;
    const int n_bid = steps[t * K::kStepCount + K::kStepNBid];
    const int b = b0 + b_off;
    if (b >= n_bid || b >= max_blocks) return;

    __shared__ float s_val[128];
    __shared__ float s_part[4];

    // Gather 4 F16-rounded raw keys for logical positions 4*b + j (j=0..3)
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int p = b * 4 + j;
        float v = 0.0f;
        if (p < pos0) {
            v = ix_tail[(p & 3) * 128 + d];
        } else {
            const int anc_node = d_anc[t * 16 + (p - pos0)];
            v = __half2float(__float2half_rn(raw_win[(size_t) anc_node * 128 + d]));
        }
        sum = (j == 0) ? v : __fadd_rn(sum, v);
    }
    const float mean = __fmaf_rn(0.25f, sum, 0.0f);

    float sq = mean * mean;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    if ((d & 31) == 0) s_part[d >> 5] = sq;
    __syncthreads();
    const float tot_sq = s_part[0] + s_part[1] + s_part[2] + s_part[3];
    const float inv = rsqrtf(tot_sq * (1.0f / 128.0f) + kEps);
    s_val[d] = inv * mean * ixk_g[d];
    __syncthreads();

    float ky = s_val[d];
    if (d < 64) {
        const int pair = d & 31;
        const int rope_pos = b * 4;
        const float c = cos_tab[(size_t) rope_pos * 32 + pair];
        const float s = sin_tab[(size_t) rope_pos * 32 + pair];
        const float a = s_val[pair];
        const float z = s_val[pair + 32];
        ky = (d < 32) ? (a * c - z * s) : (a * s + z * c);
    }

    float score = 0.0f;
    const float* qt = qi + (size_t) t * 4 * 128;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        float dot = ky * qt[h * 128 + d];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
        if ((d & 31) == 0) s_part[d >> 5] = dot;
        __syncthreads();
        if (d == 0) {
            const float hd_sum = s_part[0] + s_part[1] + s_part[2] + s_part[3];
            if (hd_sum > 0.0f) score += hd_sum;
        }
        __syncthreads();
    }
    if (d == 0) sel_scores[(size_t) t * max_blocks + b] = score;
}

// Remap selected logical cells >= pos0 to their provisional physical KV cells pos0 + anc[t][cell - pos0].
// Grid: (n, 1), Block: 256.
__global__ void __launch_bounds__(256)
k_remap_tree_sel_ids(int32_t* __restrict__ sel_ids,
                     const int32_t* __restrict__ steps,
                     const int32_t* __restrict__ pos0p,
                     const int32_t* __restrict__ d_anc,
                     int cap) {
    const int t = blockIdx.x;
    const int pos0 = *pos0p;
    const int width = steps[t * K::kStepCount + K::kStepWidth];
    int32_t* row = sel_ids + (size_t) t * cap;
    const int32_t* anc = d_anc + t * 16;
    for (int j = threadIdx.x; j < width; j += blockDim.x) {
        const int cell = row[j];
        if (cell >= pos0) {
            const int d = cell - pos0;
            if (d < 16) row[j] = pos0 + anc[d];
        }
    }
}

__global__ void k_tree_commit_meta(int32_t* __restrict__ posc,
                                   int32_t* __restrict__ steps_win,
                                   const int32_t* __restrict__ pos0p,
                                   const int32_t* __restrict__ keep_dev,
                                   int n, int budget, int ixb) {
    const int t = threadIdx.x;
    if (t >= n) return;
    const int pos0 = *pos0p;
    const int keep = max(1, min(*keep_dev, n));
    const bool active = (t < keep);
    posc[t] = active ? (pos0 + t) : -1;
    const int cpos = active ? (pos0 + t) : -1;
    const int nkv = active ? (pos0 + t + 1) : 0;
    int32_t* r = steps_win + (size_t) t * K::kStepCount;
    r[K::kStepPos]   = cpos;
    r[K::kStepNKv]   = nkv;
    r[K::kStepNBid]  = nkv / ixb;
    r[K::kStepWidth] = min(nkv, budget + nkv % ixb);
}

__global__ void __launch_bounds__(256)
k_tree_gather_commit(const float* __restrict__ k_save,
                     const float* __restrict__ v_save,
                     const float* __restrict__ raw_save,
                     float* __restrict__ k_win,
                     float* __restrict__ v_win,
                     float* __restrict__ raw_win,
                     const int32_t* __restrict__ win_slots,
                     const int32_t* __restrict__ keep_dev,
                     int n, int kv_w, int ixd) {
    const int keep = max(1, min(*keep_dev, n));
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int tot_kv = n * kv_w;
    if (i < tot_kv) {
        const int t = i / kv_w;
        const int c = i - t * kv_w;
        const int slot = win_slots[min(t, keep - 1)];
        k_win[i] = k_save[(size_t) slot * kv_w + c];
        v_win[i] = v_save[(size_t) slot * kv_w + c];
    }
    const int tot_raw = n * ixd;
    if (i < tot_raw) {
        const int t = i / ixd;
        const int c = i - t * ixd;
        const int slot = win_slots[min(t, keep - 1)];
        raw_win[i] = raw_save[(size_t) slot * ixd + c];
    }
}

__global__ void __launch_bounds__(256)
k_tree_commit_kv_fp16(uint16_t* __restrict__ kp,
                      uint16_t* __restrict__ vp,
                      const int32_t* __restrict__ page_table,
                      const float* __restrict__ k_win,
                      const float* __restrict__ v_win,
                      const int32_t* __restrict__ pos0p,
                      const int32_t* __restrict__ keep_dev,
                      int n, int nkv, int hd) {
    const int keep = max(0, min(*keep_dev, n));
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t w = (size_t) nkv * hd;
    if (i >= (size_t) keep * w) return;
    const size_t t = i / w;
    const int r = (int) (i - t * w);
    const int h = r / hd, dd = r - h * hd;
    const size_t cell = (size_t) (*pos0p) + t;
    const int32_t page = page_table ? page_table[cell / 4] : static_cast<int32_t>(cell / 4);
    if (page < 0) return;
    const size_t row = ((size_t) page * nkv + h) * 4 + (cell % 4);
    kp[row * hd + dd] = K::f16_from_f32(k_win[i]);
    vp[row * hd + dd] = K::f16_from_f32(v_win[i]);
}

}  // namespace

void attn_win_set_tree_dev(const AttnShape& s, const AttnWinDev& d, const int32_t* pos0_dev, const int32_t* d_depth, int n, cudaStream_t stream) {
    win_tree_pos_dev_kernel<<<1, 256, 0, stream>>>(s, d.pos_q, d.pos_k, d.pos_i, d.steps, d.steps_kv, d.pos0_save, pos0_dev, d_depth, nullptr, n);
}

void attn_win_set_tree_slots_dev(const AttnShape& s, const AttnWinDev& d, const int32_t* pos0_dev, const int32_t* d_depth, const int32_t* d_kv_slot, int n, cudaStream_t stream) {
    win_tree_pos_dev_kernel<<<1, 256, 0, stream>>>(s, d.pos_q, d.pos_k, d.pos_i, d.steps, d.steps_kv, d.pos0_save, pos0_dev, d_depth, d_kv_slot, n);
}

bool attn_window_tree_dev(const AttnShape& s, const AttnWeights& w, const AttnState& st, AttnScratch& sc, const AttnWinDev& d, const AttnVerifyBuf& vb, int n,
                          const int32_t* d_anc, const float* q_proj, const float* k_proj, const float* v_proj, const float* idx_qk, float* out,
                          cudaStream_t stream, std::string& err, const int32_t* d_kv_slot, bool allow_union) {
    if (!shape_ok(s, err)) return false;
    if (n < 1 || n > kAttnVerifyMax || n > sc.max_n || s.nh > 16 || s.nkv > 16 || s.ixh > 16) {
        err = "attn_window_tree_dev: n out of range";
        return false;
    }
    const K::QsaShapes q = qshapes(s);
    const int qw = s.ixh * s.ixd;
    const bool provisional_slots = (d_kv_slot != nullptr);
    try {
        // 1. Q/K RMSNorm + RoPE at logical depth positions pos0 + depth[t], split idx_qk, save raw V (target commit path only)
        {
            q4kfd::ConcurrentScope conc(stream);
            K::native_qsa_rms_norm_rope(q_proj, 2 * s.hd, w.q_g, sc.q, n * s.nh, s.hd, s.n_rot, kEps, K::rope_scaling(), d.pos_q, stream);
            K::native_qsa_rms_norm_rope(k_proj, s.hd, w.k_g, sc.k, n * s.nkv, s.hd, s.n_rot, kEps, K::rope_scaling(), d.pos_k, stream);
            split_idx_kernel<<<(unsigned) (((size_t) n * (qw + s.ixd) + 255) / 256), 256, 0, stream>>>(
                idx_qk, sc.qi, sc.raw, n, qw, s.ixd, provisional_slots ? nullptr : vb.raw);
            if (!provisional_slots)
                cudaMemcpyAsync(vb.v_save, v_proj, (size_t) n * s.kv_width() * 4, cudaMemcpyDeviceToDevice, stream);
        }

        // 2. Save unrotated K (target commit path), scatter raw indexer keys (MTP slot path), provisional KV write, IXQ norm+rope
        // Guard ConcurrentScope to single-kernel read-only-on-sc.k formats (Q4 rotates sc.k in-place!).
        const bool kv_one_kernel = (st.kv_fmt == kKvFp16 || st.kv_fmt == kKvInt8 || st.kv_fmt == kKvFp8);
        {
            q4kfd::ConcurrentScope conc(stream, kv_one_kernel);
            if (provisional_slots) {
                scatter_raw_slots_kernel<<<(unsigned) (((size_t) n * s.ixd + 255) / 256), 256, 0, stream>>>(
                    sc.raw, vb.raw, d_kv_slot, n, s.ixd);
            } else {
                cudaMemcpyAsync(vb.k_save, sc.k, (size_t) n * s.kv_width() * 4, cudaMemcpyDeviceToDevice, stream);
            }
            if (st.kv_fmt == kKvFp16) {
                const unsigned grid = (unsigned) (((size_t) n * s.kv_width() + 255) / 256);
                if (st.paged)
                    kv_append_win_paged_kernel<<<grid, 256, 0, stream>>>(
                        st.k_pool, st.v_pool, st.page_table, sc.k, v_proj, n, s.nkv, s.hd, d.steps_kv);
                else
                    kv_append_win_kernel<<<grid, 256, 0, stream>>>(
                        st.k_pool, st.v_pool, sc.k, v_proj, n, s.nkv, s.hd, d.steps_kv);
            } else {
                kv_append_fmt(s, st, sc, sc.k, v_proj, n, d.steps_kv, stream);
            }
            if (st.kv_fmt == kKvQ4) K::fwht256_inplace_cuda(sc.q, (int64_t) n * s.nh, stream);
            K::native_qsa_rms_norm_rope(sc.qi, s.ixd, w.ixq_g, sc.qi, n * s.ixh, s.ixd, s.n_rot, kEps, K::rope_scaling(), d.pos_i, stream);
        }

        // 3. Indexer block scores WITHOUT mutating st.ix_tail / st.ix_pooled:
        //    - committed blocks b < pos0/4 are already exact in st.ix_pooled
        //    - intra-window blocks pos0/4 <= b < n_bid[t] are overwritten per-node along d_anc[t] (using vb.raw)
        K::qsa_block_scores(st.ix_pooled, st.ix_dead, sc.qi, d.steps, n, sc.max_blocks, q, sc.sel_scores, stream);
        if (g_cos && g_sin) {
            k_tree_intra_block_scores<<<dim3(n, 5), 128, 0, stream>>>(
                st.ix_tail, vb.raw, w.ixk_g, sc.qi, d.steps, d.pos0_save, d_anc, g_cos, g_sin, sc.max_blocks, sc.sel_scores);
        }
        K::qsa_block_topk(sc.sel_scores, d.steps, n, sc.max_blocks, sc.cap, q, sc.sel_ids, stream);

        // 4. Remap logical cells >= pos0 to provisional physical cells pos0 + d_anc[t][cell - pos0]
        k_remap_tree_sel_ids<<<n, 256, 0, stream>>>(sc.sel_ids, d.steps, d.pos0_save, d_anc, sc.cap);

        // 5. Shared-KV exact-union tree attention (preserves n >= 5 WMMA guard!) with exact fallback
        const K::QsaAttnPools pools = pools_of(st);
#if defined(__HIPCC__)
        const bool exact_mode = halo_q4_exact() || env_truthy_local("STRATA_EXACT");
        if (allow_union && n >= 2 && n <= kAttnVerifyMax &&
            launch_verify_union_attn(s, st, sc, pools, d.steps, q_proj, out, n, q, exact_mode, stream, d_anc, d.pos0_save)) {
            return launch_ok(err, "attn_window_tree_dev");
        }
#endif
        K::qsa_decode_attn_batch(sc.q, pools, sc.sel_ids, d.steps, sc.cap, q, sc.attn_scratch, sc.attn, n, stream);
        if (st.kv_fmt == kKvK8V4 || st.kv_fmt == kKvQ4) K::fwht256_inplace_cuda(sc.attn, (int64_t) n * s.nh, stream);
        K::native_qsa_gate_apply(sc.attn, q_proj, out, n * s.nh, s.hd, stream);
    } catch (const std::exception& e) {
        err = std::string("attn_window_tree_dev: ") + e.what();
        return false;
    }
    return launch_ok(err, "attn_window_tree_dev");
}

bool attn_window_commit_tree_dev(const AttnShape& s, const AttnWeights& w, const AttnState& st, AttnScratch& sc, const AttnWinDev& d, const AttnVerifyBuf& vb, int n,
                                 const int32_t* d_win_slots, const int32_t* keep_dev, cudaStream_t stream, std::string& err) {
    if (n < 1 || n > kAttnVerifyMax) { err = "attn_window_commit_tree_dev: n out of range"; return false; }
    // Single-layer transient gather buffers live in sc.q (dead during commit, disjoint from sc.k & sc.v_rot used by kv_append_fmt).
    const size_t kv_win_b = al16((size_t) kAttnVerifyMax * s.kv_width() * 4);
    const size_t raw_win_b = al16((size_t) kAttnVerifyMax * s.ixd * 4);
    const size_t q_bytes = (size_t) sc.max_n * s.q_width() * 4;
    if (!sc.q || q_bytes < 2 * kv_win_b + raw_win_b) { err = "attn_window_commit_tree_dev: scratch too small for commit gather"; return false; }
    uint8_t* wp = reinterpret_cast<uint8_t*>(sc.q);
    float* k_win = reinterpret_cast<float*>(wp); wp += kv_win_b;
    float* v_win = reinterpret_cast<float*>(wp); wp += kv_win_b;
    float* raw_win = reinterpret_cast<float*>(wp);
    const K::QsaShapes q = qshapes(s);
    try {
        k_tree_commit_meta<<<1, 32, 0, stream>>>(d.posc, d.steps_win, d.pos0_save, keep_dev, n, s.ix_budget, s.ixb);
        const int max_el = std::max(n * s.kv_width(), n * s.ixd);
        k_tree_gather_commit<<<(max_el + 255) / 256, 256, 0, stream>>>(
            vb.k_save, vb.v_save, vb.raw, k_win, v_win, raw_win, d_win_slots, keep_dev, n, s.kv_width(), s.ixd);
        // Write winning KV cells into contiguous positions pos0 .. pos0 + keep - 1 (t >= keep skipped cleanly via pos < 0!)
        if (st.kv_fmt == kKvFp16) {
            k_tree_commit_kv_fp16<<<(unsigned) (((size_t) n * s.kv_width() + 255) / 256), 256, 0, stream>>>(
                st.k_pool, st.v_pool, st.paged ? st.page_table : nullptr, k_win, v_win, d.pos0_save, keep_dev, n, s.nkv, s.hd);
        } else {
            kv_append_fmt(s, st, sc, k_win, v_win, n, d.steps_win, stream);
        }
        // Append winning raw indexer keys at pos0 .. pos0 + keep - 1 (st.ix_tail was untouched during verify!)
        const K::QsaIndexerBuffers ib{st.ix_tail, st.ix_dead, st.ix_pooled, st.ix_block_pos};
        K::native_qsa_indexer_append_steps(raw_win, d.posc, 1, n, 0, w.ixk_g, kEps, ib, q, st.max_ctx, K::rope_scaling(), stream);
        // Bug #3 fix: sync INT8 two-pass indexer blocks & super-envelopes for newly committed blocks!
        if (st.ix_i8 && st.ix_env) {
            halo_qsa::k_halo_ix_sync_dev_win<<<1, 128, 0, stream>>>(
                st.ix_pooled, d.pos0_save, keep_dev,
                static_cast<halo_qsa::HaloIxBlockI8*>(st.ix_i8),
                static_cast<halo_qsa::HaloIxSuperEnvI8*>(st.ix_env));
        }
    } catch (const std::exception& e) {
        err = std::string("attn_window_commit_tree_dev: ") + e.what();
        return false;
    }
    return launch_ok(err, "attn_window_commit_tree_dev");
}

bool attn_rollback(const AttnShape& s, const AttnWeights& w, const AttnState& st, AttnScratch& sc, AttnVerifyBuf& vb, int n_keep, cudaStream_t stream, std::string& err,
                   const AttnOptions& opt) {
    if (n_keep < 0 || n_keep > vb.n) { err = "attn_rollback: n_keep out of range"; return false; }
    try {
        cudaMemcpyAsync(st.ix_tail, vb.tail_save, (size_t) kTail * s.ixd * 4, cudaMemcpyDeviceToDevice, stream);
        if (n_keep > 0) indexer_append(s, w, st, sc, vb.raw, n_keep, vb.pos0, opt, stream);
    } catch (const std::exception& e) {
        err = std::string("attn_rollback: ") + e.what();
        return false;
    }
    vb.n = 0;
    return launch_ok(err, "attn_rollback");
}

// ---- STRATA_HALO_Q4: Single-Stream Batched QSA Decode across B independent slots ----
namespace {

constexpr int kHaloBatchChunk = 16;

struct HaloBatchPosChunk {
    int32_t pos[64];
};

__global__ void __launch_bounds__(256) k_halo_batch_pos_steps(HaloBatchPosChunk bp, int n, int r0, int budget, int ixb,
                                                              int nh, int nkv, int ixh,
                                                              int32_t* __restrict__ steps,
                                                              int32_t* __restrict__ pos_q,
                                                              int32_t* __restrict__ pos_k,
                                                              int32_t* __restrict__ pos_i) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        const int p = bp.pos[tid];
        const int n_kv = p + 1;
        int32_t* r = steps + (size_t) (r0 + tid) * K::kStepCount;
        r[K::kStepPos] = p;
        r[K::kStepNKv] = n_kv;
        r[K::kStepNBid] = n_kv / ixb;
        r[K::kStepWidth] = min(n_kv, budget + n_kv % ixb);
    }
    const int total_q = n * nh;
    for (int i = tid; i < total_q; i += blockDim.x * gridDim.x) {
        pos_q[(size_t) r0 * nh + i] = bp.pos[i / nh];
    }
    if (pos_k) {
        const int total_k = n * nkv;
        for (int i = tid; i < total_k; i += blockDim.x * gridDim.x) {
            pos_k[(size_t) r0 * nkv + i] = bp.pos[i / nkv];
        }
    }
    if (pos_i) {
        const int total_i = n * ixh;
        for (int i = tid; i < total_i; i += blockDim.x * gridDim.x) {
            pos_i[(size_t) r0 * ixh + i] = bp.pos[i / ixh];
        }
    }
}

__global__ void __launch_bounds__(256) k_halo_batch_pos_expand(const int32_t* __restrict__ steps, int B, int per,
                                                               int32_t* __restrict__ out_pos) {
    const int total = B * per;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += blockDim.x * gridDim.x) {
        out_pos[i] = steps[(size_t) (i / per) * K::kStepCount + K::kStepPos];
    }
}

struct HaloKvFp16Slots {
    uint16_t* kp[kHaloBatchChunk];
    uint16_t* vp[kHaloBatchChunk];
    const int32_t* pt[kHaloBatchChunk];
    int32_t pos[kHaloBatchChunk];
};

__global__ void __launch_bounds__(256) k_halo_kv_append_fp16_slots(HaloKvFp16Slots a, const float* __restrict__ k,
                                                                   const float* __restrict__ v, int nkv, int hd) {
    const int r = blockIdx.y;
    const int h = blockIdx.x;
    const int d = threadIdx.x;
    if (d >= hd) return;
    const int cell = a.pos[r];
    const int32_t page = a.pt[r][cell >> 2];
    if (page < 0) return;
    const size_t row = ((size_t) page * nkv + h) * 4 + (cell & 3);
    const size_t src = ((size_t) r * nkv + h) * hd + d;
    a.kp[r][row * hd + d] = K::f16_from_f32(k[src]);
    a.vp[r][row * hd + d] = K::f16_from_f32(v[src]);
}

struct HaloKvI8Slots {
    int8_t* kq[kHaloBatchChunk];
    int8_t* vq[kHaloBatchChunk];
    uint16_t* ks[kHaloBatchChunk];
    uint16_t* vs[kHaloBatchChunk];
    const int32_t* pt[kHaloBatchChunk];
    int32_t pos[kHaloBatchChunk];
};

// Exact same arithmetic as strata::kernels::kv_append_q8_kernel (non-FP8 int8) for up to 16 slots in 1 launch.
__global__ void __launch_bounds__(64) k_halo_kv_append_i8_slots(HaloKvI8Slots a, const float* __restrict__ kcur,
                                                                const float* __restrict__ vcur, int nkv, int hd) {
    const int r = blockIdx.z >> 1;
    const bool is_v = (blockIdx.z & 1) == 1;
    const int h = blockIdx.x;
    const int g = blockIdx.y;
    const int t = threadIdx.x;   // 0..63
    const int groups = hd >> 6;
    const size_t src = ((size_t) r * nkv + h) * hd + g * 64 + t;
    const float x = (is_v ? vcur : kcur)[src];
    float am = fabsf(x);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    __shared__ float wmax[2];
    if ((t & 31) == 0) wmax[t >> 5] = am;
    __syncthreads();
    const float amax = fmaxf(wmax[0], wmax[1]);
    const uint16_t sbits = K::f16_from_f32(amax / 127.0f);
    const float sf = K::f32_from_f16(sbits);
    int q = 0;
    if (sf > 0.0f) {
        q = __float2int_rn(x / sf);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
    }
    const int cell = a.pos[r];
    const int32_t page = a.pt[r][cell >> 2];
    if (page >= 0) {
        const size_t row = ((size_t) page * nkv + h) * 4 + (cell & 3);
        (is_v ? a.vq[r] : a.kq[r])[row * hd + g * 64 + t] = (int8_t) q;
        if (t == 0) (is_v ? a.vs[r] : a.ks[r])[row * groups + g] = sbits;
    }
}

struct HaloIxAppendSlots {
    float* tail[kHaloBatchChunk];
    float* dead[kHaloBatchChunk];
    float* pooled[kHaloBatchChunk];
    int32_t* block_pos[kHaloBatchChunk];
    halo_qsa::HaloIxBlockI8* ix_i8[kHaloBatchChunk];
    halo_qsa::HaloIxSuperEnvI8* ix_env[kHaloBatchChunk];
    int32_t pos[kHaloBatchChunk];
};

// Invariants relied upon by parameterized KFD AQL batch-graph pos subfield patching (q4_engine.cu).
static_assert(offsetof(HaloBatchPosChunk, pos) == 0u, "HaloBatchPosChunk::pos offset changed");
static_assert(offsetof(HaloKvFp16Slots, pos) == 384u, "HaloKvFp16Slots::pos offset changed");
static_assert(offsetof(HaloKvI8Slots, pos) == 640u, "HaloKvI8Slots::pos offset changed");
static_assert(offsetof(HaloIxAppendSlots, pos) == 768u, "HaloIxAppendSlots::pos offset changed");

// Bit-identical batched form of native_qsa_indexer_append (with g_cos/g_sin table) + inline two-pass INT8 sync.
__global__ void __launch_bounds__(256) k_halo_batch_ix_append(HaloIxAppendSlots a, const float* __restrict__ raw,
                                                              const float* __restrict__ gamma, const float* __restrict__ cos_tab,
                                                              const float* __restrict__ sin_tab, int max_cells) {
    constexpr int D = 128, R = 4, ROT = 64;
    __shared__ float values[D];
    __shared__ float partials[8];
    const int r = blockIdx.x;
    const int d = threadIdx.x;
    const int pos = a.pos[r];
    if (pos < 0 || pos >= max_cells) return;
    const float* raw_step = raw + (size_t) r * D;
    float* tail = a.tail[r];
    float* dead = a.dead[r];
    float* pooled = a.pooled[r];
    const int slot = pos & 3;
    float incoming = 0.0f;
    if (d < D) {
        incoming = __half2float(__float2half_rn(raw_step[d]));
        if (slot < R - 1) tail[slot * D + d] = incoming;
    }
    if (pos == 0 || slot == R - 1) {
        float mean = 0.0f;
        if (d < D) {
            float sum = (pos == 0) ? incoming : tail[d];
#pragma unroll
            for (int j = 1; j < R; ++j)
                sum = __fadd_rn(sum, (pos == 0 || j == R - 1) ? incoming : tail[j * D + d]);
            mean = __fmaf_rn(0.25f, sum, 0.0f);
        }
        float sq = (d < D) ? mean * mean : 0.0f;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        const int lane = d & 31;
        if (lane == 0) partials[d >> 5] = sq;
        __syncthreads();
        sq = (lane < 8) ? partials[lane] : 0.0f;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        const float scale = rsqrtf(sq / (float) D + kEps);
        if (d < D) values[d] = scale * mean * gamma[d];
        __syncthreads();
        const int b = pos >> 2;
        const int rope_pos = (pos == 0) ? 0 : (R * b);
        float y = 0.0f;
        if (d < D) {
            y = values[d];
            if (d < ROT) {
                const int pair = d & 31;
                const float c = cos_tab[(size_t) rope_pos * (ROT / 2) + pair];
                const float s = sin_tab[(size_t) rope_pos * (ROT / 2) + pair];
                const float av = values[pair], zv = values[pair + ROT / 2];
                y = (d < ROT / 2) ? (av * c - zv * s) : (av * s + zv * c);
            }
            pooled[(size_t) b * D + d] = y;
            if (pos == 0) dead[d] = y;
            else pooled[(size_t) (b + 1) * D + d] = dead[d];
            if (d == 0 && pos != 0) *a.block_pos[r] = rope_pos;
        }
        // Keep fast-mode Two-Pass INT8 indexer blocks & envelopes synchronized
        if (pos != 0 && a.ix_i8[r] && a.ix_env[r]) {
            __syncthreads();
            if (d < D) {
                float am = fabsf(y);
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                if (lane == 0) partials[d >> 5] = am;
            }
            __syncthreads();
            if (d < D) {
                const float am = fmaxf(fmaxf(partials[0], partials[1]), fmaxf(partials[2], partials[3]));
                const float inv = am > 0.0f ? 127.0f / am : 0.0f;
                int q = (int) rintf(y * inv);
                q = q < -127 ? -127 : (q > 127 ? 127 : q);
                a.ix_i8[r][b].k[d] = (int8_t) q;
                if (d == 0) a.ix_i8[r][b].scale = am / 127.0f;
            }
            const int n_valid = b + 1;
            const int sb = b >> 4;
            const int b_lo = sb * halo_qsa::kSbBlocks;
            const int b_hi = min(b_lo + halo_qsa::kSbBlocks, n_valid);
            float lo = 1e30f, hi = -1e30f;
            if (d < D) {
                for (int bi = b_lo; bi < b_hi; ++bi) {
                    const float v = pooled[(size_t) bi * D + d];
                    lo = fminf(lo, v);
                    hi = fmaxf(hi, v);
                }
                float am = fmaxf(fabsf(lo), fabsf(hi));
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                if (lane == 0) partials[d >> 5] = am;
            }
            __syncthreads();
            if (d < D) {
                const float am = fmaxf(fmaxf(partials[0], partials[1]), fmaxf(partials[2], partials[3]));
                const float sc_e = am > 0.0f ? am / 127.0f : 0.0f;
                const float inv = am > 0.0f ? 127.0f / am : 0.0f;
                int qhi = am > 0.0f ? (int) ceilf(hi * inv) : 0;
                int qlo = am > 0.0f ? (int) floorf(lo * inv) : 0;
                qhi = qhi < -127 ? -127 : (qhi > 127 ? 127 : qhi);
                qlo = qlo < -127 ? -127 : (qlo > 127 ? 127 : qlo);
                a.ix_env[r][sb].k_max[d] = (int8_t) qhi;
                a.ix_env[r][sb].k_min[d] = (int8_t) qlo;
                if (d == 0) a.ix_env[r][sb].scale = sc_e;
            }
        }
    }
}

}  // namespace

bool attn_decode_batch_slots(const AttnShape& s, const AttnWeights& w, const AttnState* const* sts, AttnScratch& sc,
                             const float* q_proj, const float* k_proj, const float* v_proj, const float* idx_qk,
                             int B, const int* pos_of, float* out, cudaStream_t stream, std::string& err) {
    if (!shape_ok(s, err)) return false;
    if (B < 1 || B > sc.max_n || B > sc.sel_batch) { err = "attn_decode_batch_slots: B out of range"; return false; }
    const K::QsaShapes q = qshapes(s);
    const int qw = s.ixh * s.ixd;
    const int kv_fmt = sts[0]->kv_fmt;
    int max_active = 1;
    for (int r = 0; r < B; ++r) {
        if (pos_of[r] < 0 || pos_of[r] >= sts[r]->max_ctx) { err = "attn_decode_batch_slots: position out of range"; return false; }
        const int act = (pos_of[r] + 1) / s.ixb + 1;
        if (act > max_active) max_active = act;
    }
    try {
        const bool packed_pos = static_cast<size_t>(B) * static_cast<size_t>(s.nh + s.nkv + s.ixh) <=
                                static_cast<size_t>(sc.max_n) * static_cast<size_t>(s.nh);
        int32_t* const pos_q = sc.pos;
        int32_t* const pos_k = packed_pos ? (sc.pos + static_cast<size_t>(B) * s.nh) : sc.pos;
        int32_t* const pos_i = packed_pos ? (sc.pos + static_cast<size_t>(B) * (s.nh + s.nkv)) : sc.pos;
        // 1. Build steps [B][4] and pos_q / pos_k / pos_i on GPU without host sync (1 launch when packed_pos fits in sc.pos)
        for (int r0 = 0; r0 < B; r0 += 64) {
            const int nb = std::min(64, B - r0);
            HaloBatchPosChunk bp{};
            for (int i = 0; i < nb; ++i) bp.pos[i] = pos_of[r0 + i];
            k_halo_batch_pos_steps<<<1, 256, 0, stream>>>(
                bp, nb, r0, s.ix_budget, s.ixb, s.nh, s.nkv, s.ixh, sc.steps,
                pos_q, packed_pos ? pos_k : nullptr, packed_pos ? pos_i : nullptr);
        }
        // 2. Q / K / index_qk norm + RoPE (1 launch each across all B slots)
        norm_rope_rows(q_proj, 2 * s.hd, w.q_g, sc.q, B * s.nh, s.hd, s.n_rot, kEps, K::rope_scaling(), pos_q, stream);
        if (!packed_pos) k_halo_batch_pos_expand<<<(B * s.nkv + 255) / 256, 256, 0, stream>>>(sc.steps, B, s.nkv, pos_k);
        norm_rope_rows(k_proj, s.hd, w.k_g, sc.k, B * s.nkv, s.hd, s.n_rot, kEps, K::rope_scaling(), pos_k, stream);
        split_idx_kernel<<<(unsigned) (((size_t) B * (qw + s.ixd) + 255) / 256), 256, 0, stream>>>(idx_qk, sc.qi, sc.raw, B, qw, s.ixd);
        if (!packed_pos) k_halo_batch_pos_expand<<<(B * s.ixh + 255) / 256, 256, 0, stream>>>(sc.steps, B, s.ixh, pos_i);
        norm_rope_rows(sc.qi, s.ixd, w.ixq_g, sc.qi, B * s.ixh, s.ixd, s.n_rot, kEps, K::rope_scaling(), pos_i, stream);

        // 3. Batched KV append across B slots
        if (kv_fmt == kKvFp16) {
            for (int r0 = 0; r0 < B; r0 += kHaloBatchChunk) {
                const int nb = std::min(kHaloBatchChunk, B - r0);
                HaloKvFp16Slots a{};
                for (int i = 0; i < nb; ++i) {
                    a.kp[i] = sts[r0 + i]->k_pool;
                    a.vp[i] = sts[r0 + i]->v_pool;
                    a.pt[i] = sts[r0 + i]->page_table;
                    a.pos[i] = pos_of[r0 + i];
                }
                k_halo_kv_append_fp16_slots<<<dim3((unsigned) s.nkv, (unsigned) nb), (unsigned) s.hd, 0, stream>>>(
                    a, sc.k + (size_t) r0 * s.kv_width(), v_proj + (size_t) r0 * s.kv_width(), s.nkv, s.hd);
            }
        } else if (kv_fmt == kKvInt8) {
            for (int r0 = 0; r0 < B; r0 += kHaloBatchChunk) {
                const int nb = std::min(kHaloBatchChunk, B - r0);
                HaloKvI8Slots a{};
                for (int i = 0; i < nb; ++i) {
                    a.kq[i] = sts[r0 + i]->k_q;
                    a.vq[i] = sts[r0 + i]->v_q;
                    a.ks[i] = sts[r0 + i]->k_scale;
                    a.vs[i] = sts[r0 + i]->v_scale;
                    a.pt[i] = sts[r0 + i]->page_table;
                    a.pos[i] = pos_of[r0 + i];
                }
                k_halo_kv_append_i8_slots<<<dim3((unsigned) s.nkv, (unsigned) (s.hd / 64), (unsigned) (2 * nb)), 64, 0, stream>>>(
                    a, sc.k + (size_t) r0 * s.kv_width(), v_proj + (size_t) r0 * s.kv_width(), s.nkv, s.hd);
            }
        } else {
            // fp8 / q4_0 / k8v4: reuse existing format-specific append per slot (still single-stream, 0 OS threads)
            for (int r = 0; r < B; ++r) {
                kv_append_fmt(s, *sts[r], sc, sc.k + (size_t) r * s.kv_width(), v_proj + (size_t) r * s.kv_width(),
                              1, sc.steps + (size_t) r * K::kStepCount, stream);
            }
        }

        // 4. Batched indexer append across B slots (1..4 launches instead of B)
        if (g_cos && g_sin) {
            for (int r0 = 0; r0 < B; r0 += kHaloBatchChunk) {
                const int nb = std::min(kHaloBatchChunk, B - r0);
                HaloIxAppendSlots a{};
                for (int i = 0; i < nb; ++i) {
                    a.tail[i] = sts[r0 + i]->ix_tail;
                    a.dead[i] = sts[r0 + i]->ix_dead;
                    a.pooled[i] = sts[r0 + i]->ix_pooled;
                    a.block_pos[i] = sts[r0 + i]->ix_block_pos;
                    a.ix_i8[i] = static_cast<halo_qsa::HaloIxBlockI8*>(sts[r0 + i]->ix_i8);
                    a.ix_env[i] = static_cast<halo_qsa::HaloIxSuperEnvI8*>(sts[r0 + i]->ix_env);
                    a.pos[i] = pos_of[r0 + i];
                }
                k_halo_batch_ix_append<<<(unsigned) nb, 256, 0, stream>>>(
                    a, sc.raw + (size_t) r0 * s.ixd, w.ixk_g, g_cos, g_sin, sts[0]->max_ctx);
            }
        } else {
            for (int r = 0; r < B; ++r) {
                const K::QsaIndexerBuffers ib{sts[r]->ix_tail, sts[r]->ix_dead, sts[r]->ix_pooled, sts[r]->ix_block_pos};
                K::native_qsa_indexer_append(sc.raw + (size_t) r * s.ixd, sc.steps + (size_t) r * K::kStepCount + K::kStepPos,
                                             0, w.ixk_g, kEps, ib, q, sts[r]->max_ctx, K::rope_scaling(), stream);
            }
        }

        // 5. Batched QSA block scores (chunks of 8 slots per launch) + single-launch top-k across all B slots
        for (int r0 = 0; r0 < B; r0 += 8) {
            const int nb = std::min(8, B - r0);
            K::QsaScoreRows sr{};
            sr.n = nb;
            for (int i = 0; i < nb; ++i) {
                sr.pooled[i] = sts[r0 + i]->ix_pooled;
                sr.dead[i] = sts[r0 + i]->ix_dead;
            }
            K::qsa_block_scores_rows(sr, sc.qi + (size_t) r0 * qw, sc.steps + (size_t) r0 * K::kStepCount,
                                     nb, sc.max_blocks, q, sc.sel_scores + (size_t) r0 * sc.max_blocks, stream);
        }
        K::qsa_block_topk(sc.sel_scores, sc.steps, B, sc.max_blocks, sc.cap, q, sc.sel_ids, stream, max_active);

        // 6. Batched QSA decode attention (chunks of 8 slots per launch; sc.attn_batch >= 32 >= 8)
        if (kv_fmt == kKvQ4) K::fwht256_inplace_cuda(sc.q, (int64_t) B * s.nh, stream);
        for (int r0 = 0; r0 < B; r0 += K::kAttnRowsMax) {
            const int nb = std::min(K::kAttnRowsMax, B - r0);
            K::QsaAttnPoolsRows rows{};
            rows.n = nb;
            for (int i = 0; i < nb; ++i) rows.p[i] = pools_of(*sts[r0 + i]);
            K::qsa_decode_attn_batch_rows(sc.q + (size_t) r0 * s.q_width(), rows, sc.sel_ids + (size_t) r0 * sc.cap,
                                          sc.steps + (size_t) r0 * K::kStepCount, sc.cap, q, sc.attn_scratch,
                                          sc.attn + (size_t) r0 * s.q_width(), nb, stream);
        }
        if (kv_fmt == kKvK8V4 || kv_fmt == kKvQ4) K::fwht256_inplace_cuda(sc.attn, (int64_t) B * s.nh, stream);

        // 7. Sigmoid output gate across all B slots in 1 launch
        K::native_qsa_gate_apply(sc.attn, q_proj, out, B * s.nh, s.hd, stream);
    } catch (const std::exception& e) {
        err = std::string("attn_decode_batch_slots: ") + e.what();
        return false;
    }
    return launch_ok(err, "attn_decode_batch_slots");
}

}  // namespace strata::q4lite
