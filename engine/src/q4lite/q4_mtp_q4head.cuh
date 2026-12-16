// src/q4lite/q4_mtp_q4head.cuh - In-place GPU-maintained Q4_G64 adaptive draft head shadow for Q4Mtp.
//
// Layout per row (M rows x D cols, D % 256 == 0):
//   - dst_q4     : M * (D / 8) uint32_t (1,024 B/row at D=2048) — 8 signed 4-bit nibbles (bias +8, q in [-7, +7])
//                  per uint32_t: low nibbles hold q[0..3]+8, high nibbles hold q[4..7]+8 (matches k_mtp_q4_gemv_q8).
//   - dst_sc_f16 : M * (D / 64) uint16_t (64 B/row at D=2048)   — IEEE-754 fp16 per-64-group scale.
//   Total: 1,088 B/row (25.50 MiB at M=24,576 vs 49.125 MiB S8_K -> -48.1% draft-head DRAM bandwidth/step,
//   contiguous coalesced reads with zero indirect d_head_ids gathers).
//
// Zero spills, <= 48 VGPR, zero LDS, supports BOTH row-major S8_K (code 8) and TILE_16x64_W32_SOA S8_K_T16 (code 16).
#pragma once

#include "q4_adaptive_vocab.hpp"
#include "q4_mtp_q4math.hpp"
#include "ling32_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace strata::q4lite::mtp_q4head {

constexpr size_t align256(size_t x) noexcept { return (x + 255u) & ~size_t(255u); }

inline size_t q4_data_bytes(int rows, int K) noexcept {
    return align256(static_cast<size_t>(rows) * static_cast<size_t>(K >> 3) * sizeof(uint32_t));
}

inline size_t q4_scale_bytes(int rows, int K) noexcept {
    return align256(static_cast<size_t>(rows) * static_cast<size_t>(K >> 6) * sizeof(uint16_t));
}

inline size_t q4_total_bytes(int rows, int K) noexcept {
    return q4_data_bytes(rows, K) + q4_scale_bytes(rows, K);
}

__device__ __forceinline__ int dp4a_i8(int a, int b, int c) {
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

// On-GPU quantizer/updater: reads `count` rows from target lm_head (row-major S8_K or swizzled S8_K_T16)
// and writes Q4_G64 nibbles + fp16 per-64 scales in-place into dst_q4 / dst_sc_f16.
//   - Incremental update mode (upd != nullptr): slot = upd[i].slot, src_row = upd[i].new_tok
//   - Full init mode          (upd == nullptr): slot = i,           src_row = head_ids[i]
// Grid: dim3(count), Block: 128 (4 warps; each warp quantizes superblocks sb = warp, warp+4, ...).
template <bool IS_T16>
__global__ void __launch_bounds__(128)
k_mtp_sync_q4head_from_s8k(const uint8_t* __restrict__ src_head,
                           int src_total_rows,
                           int K,
                           const SlotUpdate* __restrict__ upd,
                           const int32_t* __restrict__ head_ids,
                           int count,
                           int active_rows,
                           uint32_t* __restrict__ dst_q4,
                           uint16_t* __restrict__ dst_sc_f16) {
    const int idx = static_cast<int>(blockIdx.x);
    if (idx >= count) return;
    const int slot = upd ? upd[idx].slot : idx;
    const int src_row = upd ? upd[idx].new_tok : head_ids[idx];
    if (slot < 0 || slot >= active_rows || src_row < 0 || src_row >= src_total_rows) return;

    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int g = lane >> 3;    // 0..3 (64-weight group within 256-weight superblock)
    const int w8 = lane & 7;    // 0..7 (8-weight chunk within 64-weight group)
    const int nsb = K >> 8;
    const int ngr = K >> 6;

    uint32_t* qr_dst = dst_q4 + static_cast<size_t>(slot) * static_cast<size_t>(K >> 3);
    uint16_t* sc_dst = dst_sc_f16 + static_cast<size_t>(slot) * static_cast<size_t>(ngr);

    const uint16_t* t16_scales = nullptr;
    const uint8_t* t16_weights = nullptr;
    const uint8_t* s8_row = nullptr;
    const int tm = src_row >> 4;
    const int r = src_row & 15;
    const int s_sub = w8 >> 1;  // 0..3 (16-weight sub-tile within 16x64 tile)
    const int h8 = w8 & 1;      // 0..1 (lower/upper 8 bytes of 16-byte sub-tile row)

    if constexpr (IS_T16) {
        t16_scales = reinterpret_cast<const uint16_t*>(src_head);
        const size_t scales_bytes = static_cast<size_t>(src_total_rows) * static_cast<size_t>(ngr) * sizeof(uint16_t);
        t16_weights = src_head + ((scales_bytes + 127u) & ~size_t(127u));
    } else {
        s8_row = src_head + static_cast<size_t>(src_row) * static_cast<size_t>(nsb) * 262u;
    }

#pragma unroll 1
    for (int sb = warp; sb < nsb; sb += 4) {
        float eff_s8 = 0.0f;
        uint32_t w0 = 0u, w1 = 0u;
        if constexpr (IS_T16) {
            const int tk = sb * 4 + g;
            const size_t tidx = static_cast<size_t>(tm) * static_cast<size_t>(ngr) + static_cast<size_t>(tk);
            eff_s8 = __half2float(__ushort_as_half(t16_scales[tidx * 16u + static_cast<size_t>(r)]));
            const uint2 w01 = *reinterpret_cast<const uint2*>(
                t16_weights + tidx * 1024u + static_cast<size_t>(s_sub) * 256u +
                static_cast<size_t>(r) * 16u + static_cast<size_t>(h8) * 8u);
            w0 = w01.x;
            w1 = w01.y;
        } else {
            using u16_a2 = uint16_t __attribute__((aligned(2)));
            using u32_a2 = uint32_t __attribute__((aligned(2)));
            const uint8_t* sbp = s8_row + static_cast<size_t>(sb) * 262u;
            const uint16_t d16 = *reinterpret_cast<const u16_a2*>(sbp);
            eff_s8 = __half2float(__ushort_as_half(d16)) * (static_cast<float>(sbp[2 + g]) * (1.0f / 255.0f));
            const uint8_t* pl = sbp + 6 + lane * 8;
            w0 = *reinterpret_cast<const u32_a2*>(pl);
            w1 = *reinterpret_cast<const u32_a2*>(pl + 4);
        }

        int v[8];
        v[0] = static_cast<int>(static_cast<int8_t>(w0 & 0xFFu));
        v[1] = static_cast<int>(static_cast<int8_t>((w0 >> 8) & 0xFFu));
        v[2] = static_cast<int>(static_cast<int8_t>((w0 >> 16) & 0xFFu));
        v[3] = static_cast<int>(static_cast<int8_t>((w0 >> 24) & 0xFFu));
        v[4] = static_cast<int>(static_cast<int8_t>(w1 & 0xFFu));
        v[5] = static_cast<int>(static_cast<int8_t>((w1 >> 8) & 0xFFu));
        v[6] = static_cast<int>(static_cast<int8_t>((w1 >> 16) & 0xFFu));
        v[7] = static_cast<int>(static_cast<int8_t>((w1 >> 24) & 0xFFu));

        int am = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int av = v[j] < 0 ? -v[j] : v[j];
            if (av > am) am = av;
        }
        // 8-lane sub-warp absmax reduction strictly inside group g (xor masks 1, 2, 4 preserve g = lane >> 3).
        am = max(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
        am = max(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
        am = max(am, __shfl_xor_sync(0xFFFFFFFFu, am, 4));

        uint32_t pack = 0x88888888u;
        uint16_t sc_h = 0u;
        if (am > 0 && eff_s8 != 0.0f) {
            const float sc_f = eff_s8 * (static_cast<float>(am) * (1.0f / 7.0f));
            const __half hval = __float2half_rn(sc_f);
            sc_h = __half_as_ushort(hval);
            if ((sc_h & 0x7FFFu) != 0u) {
                const float inv = 7.0f / static_cast<float>(am);
                pack = 0u;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int qa = __float2int_rn(static_cast<float>(v[j]) * inv);
                    int qb = __float2int_rn(static_cast<float>(v[j + 4]) * inv);
                    qa = qa < -7 ? -7 : (qa > 7 ? 7 : qa);
                    qb = qb < -7 ? -7 : (qb > 7 ? 7 : qb);
                    pack |= (static_cast<uint32_t>(qa + 8) | (static_cast<uint32_t>(qb + 8) << 4)) << (8 * j);
                }
            } else {
                sc_h = 0u;
            }
        }
        qr_dst[sb * 32 + lane] = pack;
        if (w8 == 0) sc_dst[sb * 4 + g] = sc_h;
    }
}

// Fast contiguous Wave32 WPR=1 Q4_G64 (fp16 scale) x Q8_1 v_dot4 GEMV for the adaptive draft head.
// Zero LDS, zero __syncthreads(), <= 48 VGPR, 0 spills, 100% coalesced 128B row reads.
template <int NT>
__global__ void __launch_bounds__(128)
k_mtp_q4head_gemv_q8(const uint32_t* __restrict__ q4,
                     const uint16_t* __restrict__ sc_f16,
                     int rows,
                     int K,
                     const strata::ling32::gpu::Q8Blk* __restrict__ xq,
                     int N,
                     float* __restrict__ out) {
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int row = static_cast<int>(blockIdx.x) * 4 + warp;
    const int t0 = static_cast<int>(blockIdx.y) * NT;
    const int nt = (N - t0) < NT ? (N - t0) : NT;
    if (row >= rows || nt <= 0) return;

    const int nsb = K >> 8;
    const int ngr = K >> 6;
    const int g = lane >> 3;
    const int l8 = (lane & 7) * 8;

    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    const uint32_t* qr = q4 + static_cast<size_t>(row) * static_cast<size_t>(K >> 3);
    const uint16_t* er = sc_f16 + static_cast<size_t>(row) * static_cast<size_t>(ngr);

    constexpr int kUnroll = (NT == 1) ? 4 : 1;
#pragma unroll kUnroll
    for (int sb = 0; sb < nsb; ++sb) {
        const uint32_t w = qr[sb * 32 + lane];
        const float eff = __half2float(__ushort_as_half(er[sb * 4 + g]));
        const uint32_t u0 = w & 0x0F0F0F0Fu;
        const uint32_t u1 = (w >> 4) & 0x0F0F0F0Fu;
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (NT > 1 && t >= nt) break;
            const strata::ling32::gpu::Q8Blk& xb = xq[static_cast<size_t>(t0 + t) * static_cast<size_t>(ngr) + sb * 4 + g];
            const int x0 = *reinterpret_cast<const int*>(xb.qs + l8);
            const int x1 = *reinterpret_cast<const int*>(xb.qs + l8 + 4);
            int isum = dp4a_i8(static_cast<int>(u0), x0, 0);
            isum = dp4a_i8(static_cast<int>(u1), x1, isum);
            acc[t] = fmaf(eff, mtp_q4_lane_dot(xb.d, isum, xb.s), acc[t]);
        }
    }

#pragma unroll
    for (int t = 0; t < NT; ++t) {
        if (NT > 1 && t >= nt) break;
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) acc[t] += __shfl_xor_sync(0xFFFFFFFFu, acc[t], off);
        if (lane == 0) out[static_cast<size_t>(t0 + t) * static_cast<size_t>(rows) + row] = acc[t];
    }
}

inline void launch_sync_q4head_from_s8k(const uint8_t* src_head,
                                        int head_code,
                                        int src_total_rows,
                                        int K,
                                        const SlotUpdate* upd,
                                        const int32_t* head_ids,
                                        int count,
                                        int active_rows,
                                        uint32_t* dst_q4,
                                        uint16_t* dst_sc_f16,
                                        cudaStream_t s) {
    if (count <= 0 || !src_head || !dst_q4 || !dst_sc_f16) return;
    if (head_code == strata::ling32::kCodeS8KT16) {
        k_mtp_sync_q4head_from_s8k<true><<<static_cast<unsigned>(count), 128, 0, s>>>(
            src_head, src_total_rows, K, upd, head_ids, count, active_rows, dst_q4, dst_sc_f16);
    } else {
        k_mtp_sync_q4head_from_s8k<false><<<static_cast<unsigned>(count), 128, 0, s>>>(
            src_head, src_total_rows, K, upd, head_ids, count, active_rows, dst_q4, dst_sc_f16);
    }
}

inline void launch_q4head_gemv_q8(const uint32_t* q4,
                                  const uint16_t* sc_f16,
                                  int rows,
                                  int K,
                                  const strata::ling32::gpu::Q8Blk* xq,
                                  int N,
                                  float* out,
                                  cudaStream_t s) {
    if (rows <= 0 || N <= 0) return;
    const unsigned gx = static_cast<unsigned>((rows + 3) / 4);
    if (N == 1) {
        k_mtp_q4head_gemv_q8<1><<<dim3(gx, 1u), 128, 0, s>>>(q4, sc_f16, rows, K, xq, 1, out);
    } else {
        const unsigned gy = static_cast<unsigned>((N + 3) / 4);
        k_mtp_q4head_gemv_q8<4><<<dim3(gx, gy), 128, 0, s>>>(q4, sc_f16, rows, K, xq, N, out);
    }
}

}  // namespace strata::q4lite::mtp_q4head
