// src/q4lite/q4_moe.hpp - CUDA routed-expert kernels of the Qwen4-35B-A3B engine (hidden D = 2048, expert ff I = 512, 256 experts, top-8).
//
// Same call shapes as Ling's moe_gu / moe_act / moe_dn / moe_experts_fused / moe_tc_* (src/ling32/ling32_kernels.hpp), same ExpertDesc and slab layout, but every expert may carry
// its own gu_code / dn_code from {1 S1.5, 2 S2_K, 3 S3_K, 4 S4_K, 5 S5_K, 6 S6_K, 7 S2_E8P, 8 S8_K} (codes are dispatched per pair, so Compact's mix of
// (1,1) (7,7) (4,4) (3,4) experts in one layer is fine, as are Balanced / Ultra's (5,6) (6,8) (4,5) (3,4) (6,6) (8,8)).  q4_codec.hpp documents the byte layouts.
//
// Slab layout (Section 4 body, 16 KiB aligned):  fp16 S_xd[I] | W_gu [2I, D] (gate rows 0..I-1, then up rows) | at dn_off: W_dn [D, I].  ExpertDesc{off, gu_code, dn_code, dn_off, body_bytes}:
// `desc` is the device array of the whole directory indexed by layer_base + expert id (layer_base = layer * 256 for the Compact / Balanced / Ultra files), `off` is relative to `sec4`.
// slab_ptrs (optional, device table indexed like desc): the slab's address wherever it lives (VRAM pool, pinned host memory, mapped file); a null entry skips the expert (another pass of the layer).
//
// Pipeline for N <= 16 decode tokens (pair p = token * top_k + slot; idx[p] = the expert id of pair p, device int):
//     fwht128(x -> xr [N, D])                              (float activations: the exact path, default)   or   quant_q8(x -> q [N, D/64], fwht = true)   (Q8_1 + dp4a)
//     moe_gu (xr -> gu [P, 2I])      moe_act (gu -> a [P, I], float or Q8; swiglu / S_xd / FWHT-128)      moe_dn (a -> ye [P, D])
//     (the router weights multiply ye in the caller's combine step, as in Ling's moe_combine)
// or, for ONE token, moe_experts_fused (all three stages in a single persistent kernel, bit-identical to moe_gu + moe_act + moe_dn with float activations).
// Prefill / verify batches: grouped_route -> grouped_gu -> moe_act -> grouped_dn (weights read once per tile of 16 pairs of an expert; float activations only; bit-identical to the per-pair kernels).
//
// Exactness: on the float path every result equals the CPU reference of q4_moe_cpu.hpp bit for bit (same lane order, explicit fma, own expf), and for codes 3..6, 8 it equals
// Ling's moe_gu / moe_dn bit for bit (tests/q4lite).  No tensor cores, no asm, no cp.async: sm_60 .. sm_121 (dp4a below sm_61 is plain integer arithmetic), and HIP wave32 through the hip_compat shim.
//
// Call moe_init() once per device (after cudaSetDevice, before any CUDA graph capture): it uploads the E8P codebook.  The launchers call it lazily when not capturing.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "ling32_kernels.hpp"
#include "q4_codec.hpp"

namespace strata::q4lite {
using ExpertDesc = strata::ling32::ExpertDesc;
}

namespace strata::q4lite::gpu {

using Q8Blk = strata::ling32::gpu::Q8Blk;   // 64-wide Q8_1 block: int8 qs[64], float d, float s (72 B)

bool moe_init(int device = -1);
// Replace the built-in E8P codebook by the file's sq.e8p_tables (2048 bytes on the host) for the current device; the two are identical in the shipped files.
bool moe_set_e8p_table(const uint8_t* host_2048);
// Device pointer to the 2048-byte (512 x u32) E8P codebook on `device` (initialises lazily if needed).
const uint32_t* moe_e8p_table_dev(int device = -1);

// y = x @ H128 per 128-block (the float-activation form of the experts' input).  x, y: [M, K] float, K % 128 == 0.
void fwht128(const float* x, float* y, int M, int K, cudaStream_t s);
// Q8_1(x) per 64-block, with an FWHT-128 first when `fwht` (K % 128 == 0).  out: [M, K/64] blocks.
void quant_q8(const float* x, Q8Blk* out, int M, int K, bool fwht, cudaStream_t s);

// gu[p][r] = W_gu(row r) . act[token(p)], r < 2I.  act: float [N, D] or Q8Blk [N, D/64] (act_q8).
void moe_gu(const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const int* idx, int N, int top_k, int E, int D, int I, const void* act, bool act_q8, float* gu, cudaStream_t s,
            const uint8_t* const* slab_ptrs = nullptr);
// a[p] = FWHT-128( swiglu(gu[p][e], gu[p][I+e]) / S_xd[e] ), out float [P, I] or Q8Blk [P, I/64] (out_q8).  lim <= 0: plain silu(g) * u (Qwen4); lim > 0: Ling's clamped forms.
// When sxd_is_inv == true (STRATA_SEC4_FLAG_INV_SXD), slab prefix stores fp16(1/S_xd[e]) and the kernel multiplies instead of dividing.
void moe_act(const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const int* idx, const float* gu, int N, int top_k, int I, float lim, bool post_silu, void* out, bool out_q8,
             cudaStream_t s, const uint8_t* const* slab_ptrs = nullptr, bool sxd_is_inv = false);
// ye[p][r] = W_dn(row r) . act[p], r < D.
void moe_dn(const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const int* idx, int N, int top_k, int E, int D, int I, const void* act, bool act_q8, float* ye, cudaStream_t s,
            const uint8_t* const* slab_ptrs = nullptr);

// One token, top_k == 8, I == 512 (or 128 * k up to 1024), D % 256 == 0: the three stages in one persistent kernel.  gu: scratch [top_k][2I] floats, ye: [top_k][D], ctr: 32 zeroed ints (self-resetting).
bool moe_experts_fused_ok(int top_k, int D, int I);
void moe_experts_fused(const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const int* idx, int top_k, int D, int I, const float* act_in, float lim, bool post_silu, float* gu, float* ye, int* ctr,
                       const uint8_t* const* slab_ptrs, cudaStream_t s);

// ---- grouped by expert (prefill, verify batches of any size).  Pairs are sorted by expert; each slab row block is read once per tile of pairs.
struct GroupWork {
    int *perm = nullptr, *tile_e = nullptr, *tile_j = nullptr, *exp_start = nullptr, *exp_cnt = nullptr, *ntiles = nullptr;
    int max_tiles = 0, n_exp = 0, max_pairs = 0;
    int tn = 0;   // pairs per tile of the last grouped_tc_route
    // pre-split activations of the tensor-core kernels (pre-allocated by grouped_alloc via StaticPool::Scratch):
    // int8 slices (xh, xl) or fp16 terms (xh, xl, xm) and group scales (xs)
    __half *xh = nullptr, *xl = nullptr, *xm = nullptr;
    float* xs = nullptr;
    size_t x_cap = 0;     // elements per term
    size_t x_bytes = 0;   // byte capacity allocated per xh/xl slice
    // Per-code compacted tile lists for prefill WMMA (gu: 0..8, dn: 9..17) + work-stealing cursors
    int *code_tile_e = nullptr, *code_tile_j = nullptr, *code_ntiles = nullptr, *code_cursor = nullptr;
    int code_stride = 0;
    bool use_code_lists = false;
    int h_code_ntiles[18] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
    // LPT-sorted small-cnt bucketed tiles for gfx1103 Q8 grouped verify (tn = 8; buckets 5..8, 3..4, 2, 1)
    int *q8_tile_e = nullptr, *q8_tile_off = nullptr, *q8_tile_cnt = nullptr, *q8_ntiles = nullptr;
    // Pre-allocated Q8_1 scratch buffer (zero-untracked-alloc replacement for halo_q8_quant)
    Q8Blk* q8_buf = nullptr;
    size_t q8_cap = 0;    // capacity in Q8Blk count
    // Backing slabs + StaticPool ownership flags
    void* route_slab = nullptr;
    bool route_from_pool = false;
    void* act_slab = nullptr;
    bool act_from_pool = false;
    bool act_owned = true;
    bool q8_from_pool = false;
    bool q8_owned = true;
};
size_t grouped_act_q8_bytes(size_t max_x_elems);
bool grouped_alloc(GroupWork& w, int max_pairs, int n_exp, size_t max_x_elems = 0,
                   void* ext_act_q8 = nullptr, size_t ext_act_q8_bytes = 0);
void grouped_free(GroupWork& w);
void grouped_route(const GroupWork& w, const int* idx, int P, cudaStream_t s);   // idx[p] in [0, n_exp)
void grouped_gu(const GroupWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int D, int I, const float* x, float* gu,
                cudaStream_t s);
void grouped_dn(const GroupWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int D, int I, const float* act, float* ye,
                cudaStream_t s);
void grouped_gu_q8(const GroupWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int D, int I, const Q8Blk* x, float* gu,
                   cudaStream_t s);
void grouped_dn_q8(const GroupWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int D, int I, const Q8Blk* act, float* ye,
                   cudaStream_t s);

// Compacted per-code routing for prefill WMMA (gu: 0..8, dn: 9..17; pre-allocated via grouped_alloc)
void grouped_tc_route_rdna23(GroupWork& w, const int* idx, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, cudaStream_t s);

// Pre-allocate dense INT8 WMMA prefill workspace(s) from StaticPool::Scratch before pool.seal().
// Calling this in Q4Engine::init() guarantees zero untracked runtime allocations for custom models of any (D, hcD, val_dim, ple_dim).
#define Q4_MOE_HAS_DENSE_RESERVE 1
size_t dense_ws_bytes(size_t max_elems, size_t max_part_floats = 0);
bool dense_reserve(size_t max_elems, size_t max_part_floats = 0, int max_streams = 1,
                   void* ext_slot0 = nullptr, size_t ext_slot0_bytes = 0);

// ---- grouped by expert on the tensor cores (prefill batches): weights decoded to exact int8 / fp16 integers, float activations split per 64-group.
// All codes 1..8 are supported.  code_mask: bit c set = some expert of the layer has gate/up (down) code c.
bool grouped_tc_available(int device);
bool grouped_tc_code_ok(int code);
void grouped_tc_route(GroupWork& w, const int* idx, int P, cudaStream_t s);   // like grouped_route, tile width by the batch (stores w.tn)
bool grouped_tc_gu(GroupWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int D, int I, const float* x, float* gu, int mode,
                   unsigned code_mask, cudaStream_t s);
bool grouped_tc_dn(GroupWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int D, int I, const float* act, float* ye, int mode,
                   unsigned code_mask, cudaStream_t s);

// Wave 3 (HIP gfx1103): Zero-split 4-bucket ({128, 64, 32, 16}) routed MoE + fused Gate+Up SwiGLU -> BF16 + fused FWHT-128 split_i8 -> W_dn -> BF16 ye_bf16.
bool grouped_tc_moe_v3_bf16(GroupWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs,
                            const int* d_idx, int N, int top_k, int D, int I, const float* d_xr, uint16_t* d_act_bf16, uint16_t* d_ye_bf16,
                            unsigned gu_mask, unsigned dn_mask, cudaStream_t s,
                            const int* gu_code_cnt = nullptr, const int* dn_code_cnt = nullptr, bool reuse_dense_xr = false,
                            bool sxd_is_inv = false);

// ---- test hooks
namespace debug {
// out[u] = the kernels' u / 255 (u = 0..255), to be compared with the true division
void div255_all(float* out256, cudaStream_t s);
// out[sb * 256 + i] = decoded weight (q * eff, float32) of superblock sb (n_sb superblocks at blocks)
void decode_sb(int code, const uint8_t* blocks, int n_sb, float* out, cudaStream_t s);
// out[r] = dot(W_row r, x) for W [rows, K] of `code`: the plain kernel's row dot (float activations; q8 != nullptr: Q8_1 blocks of x instead)
void dot_rows(int code, const uint8_t* W, int rows, int K, const float* x, const Q8Blk* q8, float* out, cudaStream_t s);
}  // namespace debug

}  // namespace strata::q4lite::gpu
