// src/q4lite/q4_moe_internal.cuh - Internal cross-TU launcher contract between q4_moe_host.cu and
// the 4 sharded kernel TUs (pm_wmma_lowbit.cu, pm_wmma_midbit.cu, pm_wmma_s8_bf16.cu, pm_gemv_moe.cu).
#pragma once

#include "q4_moe.hpp"

#include <cuda_runtime.h>
#include <cstdint>

namespace strata::q4lite::gpu::detail {

// Device pointer to static 2048-byte trit LUT (0 cudaMalloc, hosted in q4_moe_host.cu).
const uint32_t* moe_trit_table_dev(int device = -1);

// Dense WMMA shard launchers (bn in {16, 32, 64, 128}, NS=1).
void pm_launch_dense_wmma_lowbit(int code, int bn, const uint8_t* W, int rows, int K, int N,
                                 const int8_t* x1, const float* xs, float* out, int out_stride,
                                 size_t zstride, int nz, int panel_x, cudaStream_t s);
void pm_launch_dense_wmma_midbit(int code, int bn, const uint8_t* W, int rows, int K, int N,
                                 const int8_t* x1, const float* xs, float* out, int out_stride,
                                 size_t zstride, int nz, int panel_x, cudaStream_t s);
void pm_launch_dense_wmma_s8(int bn, const uint8_t* W, int rows, int K, int N,
                             const int8_t* x1, const float* xs, float* out, int out_stride,
                             size_t zstride, int nz, int panel_x, cudaStream_t s);
void pm_launch_dense_wmma_s8t16(int bn, const uint8_t* W, int rows, int K, int N,
                                const int8_t* x1, const float* xs, float* out, int out_stride,
                                size_t zstride, int nz, int panel_x, cudaStream_t s);

// MoE WMMA shard launchers (bn in {16, 32, 64, 128}, NS=1).
struct MoeWmmaArgs {
    const uint8_t* sec4;
    const ExpertDesc* desc;
    int layer_base;
    const uint8_t* const* slab_ptrs;
    const int* perm;
    const int* b_te;
    const int* b_toff;
    const int* b_ntiles;
    int slot;
    unsigned gx;
    unsigned max_tiles;
    int top_k;
    int rows;
    int K;
    int I;
    const int8_t* x1;
    const float* xs;
    uint16_t* out_bf16;
    const uint32_t* e8p_tab;
    const uint32_t* trit_tab;
    int sxd_is_inv;
};

void pm_launch_moe_wmma_lowbit(int code, bool dn, bool fused_gu, int bn, const MoeWmmaArgs& a, cudaStream_t s);
void pm_launch_moe_wmma_midbit(int code, bool dn, bool fused_gu, int bn, const MoeWmmaArgs& a, cudaStream_t s);
void pm_launch_moe_wmma_s8(bool dn, bool fused_gu, int bn, const MoeWmmaArgs& a, cudaStream_t s);

// Activation split, split-K reduction, and SwiGLU utilities (hosted in pm_wmma_s8_bf16.cu).
void pm_launch_split_act_i8(const float* x, size_t n_groups, int8_t* q1, float* sc_out, cudaStream_t s);
void pm_launch_fwht_split_i8(const void* x_in, bool from_h16, size_t n128, int8_t* q1, float* sc_out, cudaStream_t s);
void pm_launch_fwht128_split_i8_bf16(const uint16_t* act_b, int P, int I, int8_t* xh, float* xs, cudaStream_t s);
void pm_launch_sum_z(const float* part, int nz, size_t zstride, int N, int rows, float* out, int out_stride, cudaStream_t s);
void pm_launch_swiglu_mul(const float* g, const float* u, float* out, size_t n, cudaStream_t s);

// GEMV / v_dot4 shard launchers (hosted in pm_gemv_moe.cu).
void pm_launch_moe_dot4_code(int code, bool dn, bool fused_gu, const MoeWmmaArgs& a, unsigned grid_x, cudaStream_t s);
void pm_launch_dense_dot4_i8(int code, const uint8_t* W, int rows, int K,
                             const int8_t* x1, const float* xs, int N,
                             float* out, int out_stride, bool nt_loads, cudaStream_t s);
void pm_launch_halo_s8_rows_tok(const uint8_t* W, int rows, int K, int N, const float* x, float* out, int out_stride, cudaStream_t s);

void pm_launch_moe_ch4(bool dn, bool act_q8, const uint8_t* sec4, const ExpertDesc* desc, int layer_base,
                       const int* idx, int N, int top_k, int rows, int K, int I,
                       const void* act, float* out, const uint8_t* const* slab_ptrs,
                       const uint32_t* e8p_tab, const uint32_t* trit_tab, cudaStream_t s);
void pm_launch_moe_act(bool out_q8, const uint8_t* sec4, const ExpertDesc* desc, int layer_base,
                       const int* idx, const float* gu, int N, int top_k, int I, float lim, bool post_silu,
                       void* out, const uint8_t* const* slab_ptrs, cudaStream_t s, bool sxd_is_inv = false);
void pm_launch_moe_grouped_f32(bool dn, const GroupWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base,
                               const uint8_t* const* slab_ptrs, int P, int top_k, int rows, int K, int I,
                               const float* act, float* out, const uint32_t* e8p_tab, const uint32_t* trit_tab, cudaStream_t s);
void pm_launch_moe_grouped_q8(bool dn, const GroupWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base,
                              const uint8_t* const* slab_ptrs, int P, int top_k, int rows, int K, int I,
                              const Q8Blk* act_q8, float* out, const uint32_t* e8p_tab, const uint32_t* trit_tab, cudaStream_t s);

}  // namespace strata::q4lite::gpu::detail
