// src/q4lite/q4_gdn_halo.cuh - STRATA_HALO_Q4 (Strix Halo gfx1151):
//   1. Single-stream hipGraph-capturable batched GDN decode kernels for B = 1..64 slots:
//        - k_halo_gdn_gates_conv_batch: computes gate/beta + conv1d + SiLU + L2-norm + hist shift for all B slots in 1 launch.
//        - k_halo_gdn_step_norm_batch<false> (FP32 state, EXACT & FAST): bit-identical to fused_gdn_step_norm, 1 launch for all B slots.
//        - k_halo_gdn_step_norm_batch<true>  (BF16 state, FAST only): 30 MiB/slot (2x smaller state & 2x less DRAM R+W at C32/C64),
//          1 launch for all B slots (collapses 192 multi-stream launches + 7-thread OS barrier into 2 single-stream launches!).
//   2. Fast coalesced BF16 <-> FP32 state conversion kernels for prefill/verify interop with gdn_wmma_scan.
//
// Included by q4_gdn.cu only. Never executed when STRATA_HALO_Q4 is off.
#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

namespace strata::q4lite::halo_gdn {

inline constexpr int kS = 128;
inline constexpr int kRG = 4;
inline constexpr int kRPG = kS / kRG;   // 32 rows per thread
inline constexpr int kMaxBatch = 64;

struct BatchPtrs {
    void* state[kMaxBatch];   // float* (FP32) or uint16_t* (BF16) per row
    float* hist[kMaxBatch];   // [conv_dim][3] per row
};

__device__ __forceinline__ uint16_t f32_to_bf16_rn(float f) {
    uint32_t bits = __float_as_uint(f);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
    bits += 0x7FFFu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>(bits >> 16);
}

__device__ __forceinline__ float bf16_to_f32_fast(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint32_t pack_bf16x2_rn(float a, float b) {
    return static_cast<uint32_t>(f32_to_bf16_rn(a)) | (static_cast<uint32_t>(f32_to_bf16_rn(b)) << 16);
}

__device__ __forceinline__ float unpack_bf16_lo(uint32_t p) {
    return __uint_as_float((p & 0xFFFFu) << 16);
}

__device__ __forceinline__ float unpack_bf16_hi(uint32_t p) {
    return __uint_as_float(p & 0xFFFF0000u);
}

__global__ void __launch_bounds__(256) k_halo_gdn_bf16_to_f32(const uint16_t* __restrict__ src, float* __restrict__ dst, size_t n) {
    const size_t i = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
    if (i + 3 < n) {
        const uint2 v = *reinterpret_cast<const uint2*>(src + i);
        float4 o;
        o.x = __uint_as_float((v.x & 0xFFFFu) << 16);
        o.y = __uint_as_float(v.x & 0xFFFF0000u);
        o.z = __uint_as_float((v.y & 0xFFFFu) << 16);
        o.w = __uint_as_float(v.y & 0xFFFF0000u);
        *reinterpret_cast<float4*>(dst + i) = o;
    } else {
        for (size_t k = i; k < n && k < i + 4; ++k) dst[k] = bf16_to_f32_fast(src[k]);
    }
}

__global__ void __launch_bounds__(256) k_halo_gdn_f32_to_bf16(const float* __restrict__ src, uint16_t* __restrict__ dst, size_t n) {
    const size_t i = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
    if (i + 3 < n) {
        const float4 v = *reinterpret_cast<const float4*>(src + i);
        const uint32_t a = static_cast<uint32_t>(f32_to_bf16_rn(v.x)) | (static_cast<uint32_t>(f32_to_bf16_rn(v.y)) << 16);
        const uint32_t b = static_cast<uint32_t>(f32_to_bf16_rn(v.z)) | (static_cast<uint32_t>(f32_to_bf16_rn(v.w)) << 16);
        *reinterpret_cast<uint2*>(dst + i) = make_uint2(a, b);
    } else {
        for (size_t k = i; k < n && k < i + 4; ++k) dst[k] = f32_to_bf16_rn(src[k]);
    }
}

// Single-launch batched gates + conv1d + SiLU + L2-norm + in-place hist update for B slots
// Grid: dim3(C / 128, B), Block: 128 threads
__global__ void __launch_bounds__(kS) k_halo_gdn_gates_conv_batch(BatchPtrs ptrs,
                                                                  const float* __restrict__ qkv,
                                                                  const float* __restrict__ conv_w,
                                                                  const float* __restrict__ a_in,
                                                                  const float* __restrict__ b_in,
                                                                  const float* __restrict__ dt_bias,
                                                                  const float* __restrict__ ssm_a,
                                                                  float* __restrict__ h_out,
                                                                  float* __restrict__ gate_out,
                                                                  float* __restrict__ beta_out,
                                                                  int C, int qk_heads, int hv, float eps) {
    __shared__ float part[kS / 32];
    const int hb = static_cast<int>(blockIdx.x);   // 0 .. C/128 - 1
    const int r = static_cast<int>(blockIdx.y);    // 0 .. B - 1
    const int tid = threadIdx.x;                   // 0 .. 127
    if (hb == 0 && tid < hv) {
        const size_t gi = static_cast<size_t>(r) * hv + tid;
        const float v = a_in[gi] + dt_bias[tid];
        const float sp = v > 20.0f ? v : log1pf(expf(v));
        gate_out[gi] = sp * ssm_a[tid];
        beta_out[gi] = 1.0f / (1.0f + expf(-b_in[gi]));
    }
    const int c = hb * kS + tid;
    float* hist = ptrs.hist[r];
    const float v0 = hist[static_cast<size_t>(c) * 3];
    const float v1 = hist[static_cast<size_t>(c) * 3 + 1];
    const float v2 = hist[static_cast<size_t>(c) * 3 + 2];
    const float x = qkv[static_cast<size_t>(r) * C + c];
    const float sum = fmaf(x, conv_w[static_cast<size_t>(c) * 4 + 3],
                      fmaf(v2, conv_w[static_cast<size_t>(c) * 4 + 2],
                      fmaf(v1, conv_w[static_cast<size_t>(c) * 4 + 1],
                           v0 * conv_w[static_cast<size_t>(c) * 4])));
    hist[static_cast<size_t>(c) * 3] = v1;
    hist[static_cast<size_t>(c) * 3 + 1] = v2;
    hist[static_cast<size_t>(c) * 3 + 2] = x;
    float y = sum / (1.0f + __expf(-sum));
    if (hb < qk_heads) {
        float sq = y * y;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        if ((tid & 31) == 0) part[tid >> 5] = sq;
        __syncthreads();
        const float ss = part[0] + part[1] + part[2] + part[3];
        y *= rsqrtf(ss + eps);
    }
    h_out[static_cast<size_t>(r) * C + c] = y;
}

// Single-launch batched GDN step + gated RMSNorm for B slots (BF16=false: exact bit-identical FP32; BF16=true: 2x less DRAM R+W)
// Grid: dim3(hv, B), Block: dim3(128, 4) = 512 threads (exact same reduction tree as fused_gdn_step_norm!)
template <bool BF16>
__global__ void __launch_bounds__(kS * kRG) k_halo_gdn_step_norm_batch(BatchPtrs ptrs,
                                                                       const float* __restrict__ h_in,
                                                                       const float* __restrict__ gate,
                                                                       const float* __restrict__ beta,
                                                                       const float* __restrict__ z_in,
                                                                       const float* __restrict__ gamma,
                                                                       float eps,
                                                                       float* __restrict__ y_out,
                                                                       int C, int h_k, int h_v) {
    __shared__ float sk[kS], sq[kS];
    __shared__ float red_kv[kRG][kS];
    __shared__ float red_o[kRG][kS];
    __shared__ float wsum[kS * kRG / 32];

    const int head = static_cast<int>(blockIdx.x);   // 0..hv-1
    const int row = static_cast<int>(blockIdx.y);    // 0..B-1
    const int col = threadIdx.x;                     // 0..127
    const int rg = threadIdx.y;                      // 0..3
    const int tid = rg * kS + col;
    // Qwen4 grouped head pairing (STRATA_GDN_PAIR_GROUPED=1): qh = head / (h_v / h_k)
    const int qh = head / (h_v / h_k);

    const float* hrow = h_in + static_cast<size_t>(row) * C;
    const float* q = hrow;
    const float* k = hrow + static_cast<size_t>(h_k) * kS;
    const float* v = hrow + static_cast<size_t>(2 * h_k) * kS;
    const float* z = z_in + static_cast<size_t>(row) * (static_cast<size_t>(h_v) * kS);
    float* y = y_out + static_cast<size_t>(row) * (static_cast<size_t>(h_v) * kS);

    if (tid < kS) {
        sk[tid] = k[qh * kS + tid];
        sq[tid] = q[qh * kS + tid];
    }

    float s[kRPG];
    const size_t row_stride = static_cast<size_t>(h_v) * kS;
    const size_t off0 = (static_cast<size_t>(rg * kRPG) * h_v + head) * kS + col;
    if constexpr (BF16) {
        uint16_t* p = static_cast<uint16_t*>(ptrs.state[row]) + off0;
#pragma unroll 4
        for (int r = 0; r < kRPG; ++r, p += row_stride) s[r] = bf16_to_f32_fast(*p);
    } else {
        float* p = static_cast<float*>(ptrs.state[row]) + off0;
#pragma unroll 4
        for (int r = 0; r < kRPG; ++r, p += row_stride) s[r] = *p;
    }
    __syncthreads();

    const float g = __expf(gate[static_cast<size_t>(row) * h_v + head]);
    float kv = 0.0f;
#pragma unroll 4
    for (int r = 0; r < kRPG; ++r) kv = fmaf(s[r], sk[rg * kRPG + r], kv);
    red_kv[rg][col] = kv;
    __syncthreads();

    const float kv_col = red_kv[0][col] + red_kv[1][col] + red_kv[2][col] + red_kv[3][col];
    const float delta = (v[head * kS + col] - g * kv_col) * beta[static_cast<size_t>(row) * h_v + head];
    float o = 0.0f;
    if constexpr (BF16) {
        uint16_t* p = static_cast<uint16_t*>(ptrs.state[row]) + off0;
#pragma unroll 4
        for (int r = 0; r < kRPG; ++r, p += row_stride) {
            s[r] = fmaf(g, s[r], sk[rg * kRPG + r] * delta);
            o = fmaf(s[r], sq[rg * kRPG + r], o);
            *p = f32_to_bf16_rn(s[r]);
        }
    } else {
        float* p = static_cast<float*>(ptrs.state[row]) + off0;
#pragma unroll 4
        for (int r = 0; r < kRPG; ++r, p += row_stride) {
            s[r] = fmaf(g, s[r], sk[rg * kRPG + r] * delta);
            o = fmaf(s[r], sq[rg * kRPG + r], o);
            *p = s[r];
        }
    }
    red_o[rg][col] = o;
    __syncthreads();

    float oc = 0.0f, sq_part = 0.0f;
    if (rg == 0) {
        oc = (red_o[0][col] + red_o[1][col] + red_o[2][col] + red_o[3][col]) * rsqrtf(static_cast<float>(kS));
        sq_part = oc * oc;
    }
#pragma unroll
    for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
    if ((tid & 31) == 0) wsum[tid >> 5] = sq_part;
    __syncthreads();
    if (rg == 0) {
        const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
        const float scale = rsqrtf(ss / static_cast<float>(kS) + eps);
        const float zz = z[head * kS + col];
        y[head * kS + col] = oc * scale * gamma[col] * (1.0f / (1.0f + __expf(-zz)));
    }
}

// Vectorized 256-thread zero-spill BF16x2 GDN step+norm (dim3(hv, B), dim3(64, 4)):
// 32-bit coalesced BF16x2 loads/stores, 32 VGPRs for 64 state elements (SCR=0!), zero LDS bank conflicts.
__global__ void __launch_bounds__((kS / 2) * kRG) k_halo_gdn_step_norm_bf16x2(BatchPtrs ptrs,
                                                                              const float* __restrict__ h_in,
                                                                              const float* __restrict__ gate,
                                                                              const float* __restrict__ beta,
                                                                              const float* __restrict__ z_in,
                                                                              const float* __restrict__ gamma,
                                                                              float eps,
                                                                              float* __restrict__ y_out,
                                                                              int C, int h_k, int h_v) {
    __shared__ float sk[kS], sq[kS];
    __shared__ float red[kRG][2][kS / 2];
    __shared__ float wsum[2];

    const int head = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int col2 = threadIdx.x;   // 0..63 (handles columns 2*col2, 2*col2+1)
    const int rg = threadIdx.y;     // 0..3
    const int tid = rg * 64 + col2;
    const int qh = head / (h_v / h_k);

    const float* hrow = h_in + static_cast<size_t>(row) * C;
    const float* q = hrow;
    const float* k = hrow + static_cast<size_t>(h_k) * kS;
    const float* v = hrow + static_cast<size_t>(2 * h_k) * kS;
    const float* z = z_in + static_cast<size_t>(row) * (static_cast<size_t>(h_v) * kS);
    float* y = y_out + static_cast<size_t>(row) * (static_cast<size_t>(h_v) * kS);

    if (tid < kS) {
        sk[tid] = k[qh * kS + tid];
        sq[tid] = q[qh * kS + tid];
    }

    uint32_t sb[kRPG];
    const size_t row_stride2 = static_cast<size_t>(h_v) * (kS / 2);
    uint32_t* base2 = reinterpret_cast<uint32_t*>(
        static_cast<uint16_t*>(ptrs.state[row]) + (static_cast<size_t>(rg * kRPG) * h_v + head) * kS) + col2;
    {
        uint32_t* p = base2;
#pragma unroll 4
        for (int r = 0; r < kRPG; ++r, p += row_stride2) sb[r] = *p;
    }
    __syncthreads();

    const float g = __expf(gate[static_cast<size_t>(row) * h_v + head]);
    float kv0 = 0.0f, kv1 = 0.0f;
#pragma unroll 4
    for (int r = 0; r < kRPG; ++r) {
        const float kr = sk[rg * kRPG + r];
        kv0 = fmaf(unpack_bf16_lo(sb[r]), kr, kv0);
        kv1 = fmaf(unpack_bf16_hi(sb[r]), kr, kv1);
    }
    red[rg][0][col2] = kv0;
    red[rg][1][col2] = kv1;
    __syncthreads();

    const float kv_c0 = ((red[0][0][col2] + red[1][0][col2]) + red[2][0][col2]) + red[3][0][col2];
    const float kv_c1 = ((red[0][1][col2] + red[1][1][col2]) + red[2][1][col2]) + red[3][1][col2];
    const float2 vv = reinterpret_cast<const float2*>(v + head * kS)[col2];
    const float bt = beta[static_cast<size_t>(row) * h_v + head];
    const float d0 = (vv.x - g * kv_c0) * bt;
    const float d1 = (vv.y - g * kv_c1) * bt;

    float o0 = 0.0f, o1 = 0.0f;
    {
        uint32_t* p = base2;
#pragma unroll 4
        for (int r = 0; r < kRPG; ++r, p += row_stride2) {
            const float kr = sk[rg * kRPG + r];
            const float qr = sq[rg * kRPG + r];
            const float s0 = fmaf(g, unpack_bf16_lo(sb[r]), kr * d0);
            const float s1 = fmaf(g, unpack_bf16_hi(sb[r]), kr * d1);
            o0 = fmaf(s0, qr, o0);
            o1 = fmaf(s1, qr, o1);
            *p = pack_bf16x2_rn(s0, s1);
        }
    }
    __syncthreads();
    red[rg][0][col2] = o0;
    red[rg][1][col2] = o1;
    __syncthreads();

    if (rg == 0) {
        const float inv_rt = rsqrtf(static_cast<float>(kS));
        const float oc0 = (((red[0][0][col2] + red[1][0][col2]) + red[2][0][col2]) + red[3][0][col2]) * inv_rt;
        const float oc1 = (((red[0][1][col2] + red[1][1][col2]) + red[2][1][col2]) + red[3][1][col2]) * inv_rt;
        float sq_part = oc0 * oc0 + oc1 * oc1;
#pragma unroll
        for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
        if ((col2 & 31) == 0) wsum[col2 >> 5] = sq_part;
        __syncthreads();
        const float ss = wsum[0] + wsum[1];
        const float scale = rsqrtf(ss / static_cast<float>(kS) + eps);
        const float2 zz = reinterpret_cast<const float2*>(z + head * kS)[col2];
        const float2 gm = reinterpret_cast<const float2*>(gamma)[col2];
        reinterpret_cast<float2*>(y + head * kS)[col2] = make_float2(
            oc0 * scale * gm.x * (1.0f / (1.0f + __expf(-zz.x))),
            oc1 * scale * gm.y * (1.0f / (1.0f + __expf(-zz.y))));
    } else {
        __syncthreads();
    }
}

// Single-launch verify prelude: gates + vb.qkv copy + sliding-window conv1d + SiLU + L2 (hist untouched!).
// When k_out != nullptr (RecoverSSM verify): writes q -> q_or_h_out [N][hk*S], k -> k_out [N][hk*S], v -> v_out [N][hv*S].
// When k_out == nullptr (gdn_run bf16_short): writes contiguous [q|k|v] -> q_or_h_out [N][C].
// Grid: C / 128 blocks, Block: 128 threads.
__global__ void __launch_bounds__(kS) k_halo_gdn_verify_gates_conv(const float* __restrict__ hist,
                                                                   const float* __restrict__ qkv,
                                                                   const float* __restrict__ conv_w,
                                                                   const float* __restrict__ a_in,
                                                                   const float* __restrict__ b_in,
                                                                   const float* __restrict__ dt_bias,
                                                                   const float* __restrict__ ssm_a,
                                                                   float* __restrict__ qkv_save,
                                                                   float* __restrict__ q_or_h_out,
                                                                   float* __restrict__ k_out,
                                                                   float* __restrict__ v_out,
                                                                   float* __restrict__ gate_out,
                                                                   float* __restrict__ beta_out,
                                                                   int N, int C, int qk_heads, int hv, float eps) {
    __shared__ float part[kS / 32];
    const int hb = static_cast<int>(blockIdx.x);
    const int tid = threadIdx.x;
    if (hb == 0 && tid < hv) {
        const float dt = dt_bias[tid];
        const float sa = ssm_a[tid];
        for (int t = 0; t < N; ++t) {
            const size_t gi = static_cast<size_t>(t) * hv + tid;
            const float v = a_in[gi] + dt;
            const float sp = v > 20.0f ? v : log1pf(expf(v));
            gate_out[gi] = sp * sa;
            beta_out[gi] = 1.0f / (1.0f + expf(-b_in[gi]));
        }
    }
    const int c = hb * kS + tid;
    const float w0 = conv_w[static_cast<size_t>(c) * 4 + 0];
    const float w1 = conv_w[static_cast<size_t>(c) * 4 + 1];
    const float w2 = conv_w[static_cast<size_t>(c) * 4 + 2];
    const float w3 = conv_w[static_cast<size_t>(c) * 4 + 3];
    float v0 = hist[static_cast<size_t>(c) * 3 + 0];
    float v1 = hist[static_cast<size_t>(c) * 3 + 1];
    float v2 = hist[static_cast<size_t>(c) * 3 + 2];
    const bool is_qk = hb < qk_heads;
    const int lane = tid & 31, warp = tid >> 5;
    const int hk_heads = qk_heads >> 1;
    const int qk_dim = hk_heads * kS;
    const int val_dim = C - 2 * qk_dim;
    float* dst_base;
    size_t dst_stride;
    int dst_c;
    if (k_out) {
        if (hb < hk_heads) {
            dst_base = q_or_h_out; dst_stride = static_cast<size_t>(qk_dim); dst_c = c;
        } else if (hb < qk_heads) {
            dst_base = k_out; dst_stride = static_cast<size_t>(qk_dim); dst_c = c - qk_dim;
        } else {
            dst_base = v_out; dst_stride = static_cast<size_t>(val_dim); dst_c = c - 2 * qk_dim;
        }
    } else {
        dst_base = q_or_h_out; dst_stride = static_cast<size_t>(C); dst_c = c;
    }
#pragma unroll 1
    for (int t = 0; t < N; ++t) {
        const size_t off = static_cast<size_t>(t) * C + c;
        const float x = qkv[off];
        if (qkv_save) qkv_save[off] = x;
        const float sum = fmaf(x, w3, fmaf(v2, w2, fmaf(v1, w1, v0 * w0)));
        float y = sum / (1.0f + __expf(-sum));
        if (is_qk) {
            float sq = y * y;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
            if (lane == 0) part[warp] = sq;
            __syncthreads();
            const float ss = part[0] + part[1] + part[2] + part[3];
            y *= rsqrtf(ss + eps);
            if (t + 1 < N) __syncthreads();
        }
        dst_base[static_cast<size_t>(t) * dst_stride + dst_c] = y;
        v0 = v1; v1 = v2; v2 = x;
    }
}

// Direct zero-spill BF16x2 multi-token verify (WRITE_STATE=false) or tail advance (WRITE_STATE=true):
// Zero S_tmp round-trip, SCR=0 (32 VGPRs for sb[32]), reads st.S_bf16 once, rounds to BF16 between steps
// -> 100% bit-identical to sequential B=1 BF16x2 decode!
// Grid: hv blocks, Block: dim3(64, 4) = 256 threads.
template <bool WRITE_STATE>
__global__ void __launch_bounds__((kS / 2) * kRG) k_halo_gdn_verify_bf16x2(uint16_t* __restrict__ state_bf16,
                                                                           const float* __restrict__ h_in,
                                                                           const float* __restrict__ gate,
                                                                           const float* __restrict__ beta,
                                                                           const float* __restrict__ z_in,
                                                                           const float* __restrict__ gamma,
                                                                           float eps,
                                                                           float* __restrict__ y_out,
                                                                           int N, int C, int h_k, int h_v) {
    __shared__ float sk[2][kS], sq[2][kS];
    __shared__ float red_kv[kRG][2][kS / 2];
    __shared__ float red_o[kRG][2][kS / 2];
    __shared__ float wsum[2];

    const int head = static_cast<int>(blockIdx.x);
    const int col2 = threadIdx.x;   // 0..63
    const int rg = threadIdx.y;     // 0..3
    const int tid = rg * 64 + col2; // 0..255
    const int qh = head / (h_v / h_k);
    const int qk = h_k * kS;
    const int value_dim = h_v * kS;

    if (N <= 0) return;
    if (tid < kS) {
        sk[0][tid] = h_in[qk + qh * kS + tid];
        sq[0][tid] = h_in[qh * kS + tid];
    }

    const float2 gm = (rg == 0) ? reinterpret_cast<const float2*>(gamma)[col2] : make_float2(0.f, 0.f);
    const float inv_rt = rsqrtf(static_cast<float>(kS));

    uint32_t sb[kRPG];
    const size_t row_stride2 = static_cast<size_t>(h_v) * (kS / 2);
    uint32_t* base2 = reinterpret_cast<uint32_t*>(
        state_bf16 + (static_cast<size_t>(rg * kRPG) * h_v + head) * kS) + col2;
    {
        uint32_t* p = base2;
#pragma unroll 4
        for (int r = 0; r < kRPG; ++r, p += row_stride2) sb[r] = *p;
    }
    __syncthreads();

    for (int t = 0; t < N; ++t) {
        const int cur = t & 1, nxt = cur ^ 1;
        const float* ht = h_in + static_cast<size_t>(t) * C;
        const float g = __expf(gate[static_cast<size_t>(t) * h_v + head]);
        float kv0 = 0.0f, kv1 = 0.0f;
#pragma unroll 4
        for (int r = 0; r < kRPG; ++r) {
            const float kr = sk[cur][rg * kRPG + r];
            kv0 = fmaf(unpack_bf16_lo(sb[r]), kr, kv0);
            kv1 = fmaf(unpack_bf16_hi(sb[r]), kr, kv1);
        }
        red_kv[rg][0][col2] = kv0;
        red_kv[rg][1][col2] = kv1;
        __syncthreads();

        const float kv_c0 = ((red_kv[0][0][col2] + red_kv[1][0][col2]) + red_kv[2][0][col2]) + red_kv[3][0][col2];
        const float kv_c1 = ((red_kv[0][1][col2] + red_kv[1][1][col2]) + red_kv[2][1][col2]) + red_kv[3][1][col2];
        const float2 vv = reinterpret_cast<const float2*>(ht + 2 * qk + head * kS)[col2];
        const float bt = beta[static_cast<size_t>(t) * h_v + head];
        const float d0 = (vv.x - g * kv_c0) * bt;
        const float d1 = (vv.y - g * kv_c1) * bt;

        const bool keep_state = WRITE_STATE || (t + 1 < N);
        float o0 = 0.0f, o1 = 0.0f;
#pragma unroll 4
        for (int r = 0; r < kRPG; ++r) {
            const float kr = sk[cur][rg * kRPG + r];
            const float qr = sq[cur][rg * kRPG + r];
            const float s0 = fmaf(g, unpack_bf16_lo(sb[r]), kr * d0);
            const float s1 = fmaf(g, unpack_bf16_hi(sb[r]), kr * d1);
            o0 = fmaf(s0, qr, o0);
            o1 = fmaf(s1, qr, o1);
            if (keep_state) sb[r] = pack_bf16x2_rn(s0, s1);
        }
        red_o[rg][0][col2] = o0;
        red_o[rg][1][col2] = o1;
        if (t + 1 < N && tid < kS) {
            const float* ht_next = ht + C;
            sk[nxt][tid] = ht_next[qk + qh * kS + tid];
            sq[nxt][tid] = ht_next[qh * kS + tid];
        }
        __syncthreads();

        if (rg == 0) {
            const float oc0 = (((red_o[0][0][col2] + red_o[1][0][col2]) + red_o[2][0][col2]) + red_o[3][0][col2]) * inv_rt;
            const float oc1 = (((red_o[0][1][col2] + red_o[1][1][col2]) + red_o[2][1][col2]) + red_o[3][1][col2]) * inv_rt;
            float sq_part = oc0 * oc0 + oc1 * oc1;
#pragma unroll
            for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
            if ((col2 & 31) == 0) wsum[col2 >> 5] = sq_part;
            __syncthreads();
            const float ss = wsum[0] + wsum[1];
            const float scale = rsqrtf(ss / static_cast<float>(kS) + eps);
            const size_t yoff = static_cast<size_t>(t) * value_dim + head * kS;
            const float2 zz = reinterpret_cast<const float2*>(z_in + yoff)[col2];
            reinterpret_cast<float2*>(y_out + yoff)[col2] = make_float2(
                oc0 * scale * gm.x * (1.0f / (1.0f + __expf(-zz.x))),
                oc1 * scale * gm.y * (1.0f / (1.0f + __expf(-zz.y))));
        } else {
            __syncthreads();
        }
    }

    if constexpr (WRITE_STATE) {
        uint32_t* p = base2;
#pragma unroll 4
        for (int r = 0; r < kRPG; ++r, p += row_stride2) *p = sb[r];
    }
}

// Column-split 64-block BF16x2 multi-token verify (WRITE_STATE=false, RecoverSSM cached-u_t):
// Grid: dim3(hv, 2) = 64 blocks (eliminates 4-CU wave-3 tail on 12-CU gfx1103!), Block: dim3(32, 4) = 128 threads, 4 KiB LDS.
// Only 2 __syncthreads() per token (hoists RMSNorm + z-gate out of the inner t loop to in-place out_norm_kernel).
// Overwrites u_io[t] in-place (after barrier, rg==0 -> race-free) with u_t = beta_t * (v_t - g_t * S_{t-1}^T k_t).
__global__ void __launch_bounds__(32 * kRG) k_halo_gdn_verify_bf16x2_c64(const uint16_t* __restrict__ state_bf16,
                                                                         const float* __restrict__ q_in,
                                                                         const float* __restrict__ k_in,
                                                                         float* __restrict__ u_io,
                                                                         const float* __restrict__ gate,
                                                                         const float* __restrict__ beta,
                                                                         float* __restrict__ oc_out,
                                                                         int N, int h_k, int h_v) {
    __shared__ float sk[2][kS], sq[2][kS];
    __shared__ float red_kv[kRG][2][32];
    __shared__ float red_o[kRG][2][32];

    const int head = static_cast<int>(blockIdx.x);
    const int ch = static_cast<int>(blockIdx.y);  // 0..1 (64 BF16 cols = 32 uint32_t per block)
    const int col2 = threadIdx.x;                 // 0..31
    const int rg = threadIdx.y;                   // 0..3
    const int tid = rg * 32 + col2;               // 0..127 == kS
    const int qh = head / (h_v / h_k);
    const int qk = h_k * kS;
    const int value_dim = h_v * kS;
    const int c2_global = ch * 32 + col2;         // 0..63

    if (N <= 0) return;
    sk[0][tid] = k_in[qh * kS + tid];
    sq[0][tid] = q_in[qh * kS + tid];

    const float inv_rt = rsqrtf(static_cast<float>(kS));
    uint32_t sb[kRPG];
    const size_t row_stride2 = static_cast<size_t>(h_v) * (kS / 2);
    const uint32_t* base2 = reinterpret_cast<const uint32_t*>(
        state_bf16 + (static_cast<size_t>(rg * kRPG) * h_v + head) * kS) + c2_global;
    {
        const uint32_t* p = base2;
#pragma unroll 4
        for (int r = 0; r < kRPG; ++r, p += row_stride2) sb[r] = *p;
    }
    __syncthreads();

    for (int t = 0; t < N; ++t) {
        const int cur = t & 1, nxt = cur ^ 1;
        const size_t yoff = static_cast<size_t>(t) * value_dim + head * kS;
        const float g = __expf(gate[static_cast<size_t>(t) * h_v + head]);
        float kv0 = 0.0f, kv1 = 0.0f;
#pragma unroll 4
        for (int r = 0; r < kRPG; ++r) {
            const float kr = sk[cur][rg * kRPG + r];
            kv0 = fmaf(unpack_bf16_lo(sb[r]), kr, kv0);
            kv1 = fmaf(unpack_bf16_hi(sb[r]), kr, kv1);
        }
        red_kv[rg][0][col2] = kv0;
        red_kv[rg][1][col2] = kv1;
        __syncthreads();

        const float kv_c0 = ((red_kv[0][0][col2] + red_kv[1][0][col2]) + red_kv[2][0][col2]) + red_kv[3][0][col2];
        const float kv_c1 = ((red_kv[0][1][col2] + red_kv[1][1][col2]) + red_kv[2][1][col2]) + red_kv[3][1][col2];
        const float2 vv = reinterpret_cast<const float2*>(u_io + yoff)[c2_global];
        const float bt = beta[static_cast<size_t>(t) * h_v + head];
        const float d0 = (vv.x - g * kv_c0) * bt;
        const float d1 = (vv.y - g * kv_c1) * bt;

        const bool keep_state = (t + 1 < N);
        float o0 = 0.0f, o1 = 0.0f;
#pragma unroll 4
        for (int r = 0; r < kRPG; ++r) {
            const float kr = sk[cur][rg * kRPG + r];
            const float qr = sq[cur][rg * kRPG + r];
            const float s0 = fmaf(g, unpack_bf16_lo(sb[r]), kr * d0);
            const float s1 = fmaf(g, unpack_bf16_hi(sb[r]), kr * d1);
            o0 = fmaf(s0, qr, o0);
            o1 = fmaf(s1, qr, o1);
            if (keep_state) sb[r] = pack_bf16x2_rn(s0, s1);
        }
        red_o[rg][0][col2] = o0;
        red_o[rg][1][col2] = o1;
        if (keep_state) {
            const size_t qk_next = static_cast<size_t>(t + 1) * qk + qh * kS;
            sk[nxt][tid] = k_in[qk_next + tid];
            sq[nxt][tid] = q_in[qk_next + tid];
        }
        __syncthreads();

        if (rg == 0) {
            reinterpret_cast<float2*>(u_io + yoff)[c2_global] = make_float2(d0, d1);
            const float oc0 = (((red_o[0][0][col2] + red_o[1][0][col2]) + red_o[2][0][col2]) + red_o[3][0][col2]) * inv_rt;
            const float oc1 = (((red_o[0][1][col2] + red_o[1][1][col2]) + red_o[2][1][col2]) + red_o[3][1][col2]) * inv_rt;
            reinterpret_cast<float2*>(oc_out + yoff)[c2_global] = make_float2(oc0, oc1);
        }
    }
}

// Column-split 128-block FP32 multi-token verify (STRATA_HALO_Q4_EXACT=1, RecoverSSM cached-u_t):
// Grid: dim3(hv, 4) = 128 blocks (32 FP32 cols = 128B coalesced), Block: dim3(32, 4) = 128 threads, 3 KiB LDS.
// Overwrites u_io[t] in-place (after barrier, rg==0 -> race-free) with u_t = beta_t * (v_t - g_t * S_{t-1}^T k_t).
__global__ void __launch_bounds__(32 * kRG) k_halo_gdn_verify_f32_c128(const float* __restrict__ state_f32,
                                                                       const float* __restrict__ q_in,
                                                                       const float* __restrict__ k_in,
                                                                       float* __restrict__ u_io,
                                                                       const float* __restrict__ gate,
                                                                       const float* __restrict__ beta,
                                                                       float* __restrict__ oc_out,
                                                                       int N, int h_k, int h_v) {
    __shared__ float sk[2][kS], sq[2][kS];
    __shared__ float red_kv[kRG][32];
    __shared__ float red_o[kRG][32];

    const int head = static_cast<int>(blockIdx.x);
    const int lc = threadIdx.x;                       // 0..31
    const int col = static_cast<int>(blockIdx.y) * 32 + lc;  // 0..127
    const int rg = threadIdx.y;                       // 0..3
    const int tid = rg * 32 + lc;                     // 0..127 == kS
    const int qh = head / (h_v / h_k);
    const int qk = h_k * kS;
    const int value_dim = h_v * kS;

    if (N <= 0) return;
    sk[0][tid] = k_in[qh * kS + tid];
    sq[0][tid] = q_in[qh * kS + tid];

    const float inv_rt = rsqrtf(static_cast<float>(kS));
    float s[kRPG];
    const size_t row_stride = static_cast<size_t>(h_v) * kS;
    const float* base = state_f32 + (static_cast<size_t>(rg * kRPG) * h_v + head) * kS + col;
    {
        const float* p = base;
#pragma unroll 4
        for (int r = 0; r < kRPG; ++r, p += row_stride) s[r] = *p;
    }
    __syncthreads();

    for (int t = 0; t < N; ++t) {
        const int cur = t & 1, nxt = cur ^ 1;
        const size_t yoff = static_cast<size_t>(t) * value_dim + head * kS;
        const float g = expf(gate[static_cast<size_t>(t) * h_v + head]);
        float kv = 0.0f;
#pragma unroll 4
        for (int r = 0; r < kRPG; ++r) kv = fmaf(s[r], sk[cur][rg * kRPG + r], kv);
        red_kv[rg][lc] = kv;
        __syncthreads();

        const float kv_col = ((red_kv[0][lc] + red_kv[1][lc]) + red_kv[2][lc]) + red_kv[3][lc];
        const float delta = (u_io[yoff + col] - g * kv_col) * beta[static_cast<size_t>(t) * h_v + head];

        const bool keep_state = (t + 1 < N);
        float oc = 0.0f;
#pragma unroll 4
        for (int r = 0; r < kRPG; ++r) {
            const float kr = sk[cur][rg * kRPG + r];
            const float qr = sq[cur][rg * kRPG + r];
            const float ns = fmaf(g, s[r], kr * delta);
            oc = fmaf(ns, qr, oc);
            if (keep_state) s[r] = ns;
        }
        red_o[rg][lc] = oc;
        if (keep_state) {
            const size_t qk_next = static_cast<size_t>(t + 1) * qk + qh * kS;
            sk[nxt][tid] = k_in[qk_next + tid];
            sq[nxt][tid] = q_in[qk_next + tid];
        }
        __syncthreads();

        if (rg == 0) {
            u_io[yoff + col] = delta;
            const float o_val = (((red_o[0][lc] + red_o[1][lc]) + red_o[2][lc]) + red_o[3][lc]) * inv_rt;
            oc_out[yoff + col] = o_val;
        }
    }
}

// RecoverSSM cached-u_t BF16x2 commit (linear & tree, single-pass FP32 rank-n outer product, n <= 16):
// Uses pre-computed u_t = beta_t * (v_t - g_t * S_{t-1}^T k_t) saved by verify in vb.u.
// S_new = exp(sum_{j=0}^{n-1} g_j) * S_old + sum_{t=0}^{n-1} k_t * (exp(sum_{j=t+1}^{n-1} g_j) * u_t)^T
// Eliminates sequential kv dot-product, 2*n barriers -> 2 barriers total, and per-step BF16 pack/unpack.
// Grid: dim3(hv, 2) = 64 blocks (64 BF16 cols = 128B coalesced), Block: dim3(32, 4) = 128 threads, 12.1 KiB LDS.
template <bool IS_TREE>
__global__ void __launch_bounds__(32 * kRG) k_halo_gdn_commit_u_bf16x2(uint16_t* __restrict__ state_bf16,
                                                                       const float* __restrict__ k_in,
                                                                       const float* __restrict__ u_in,
                                                                       const float* __restrict__ gate,
                                                                       int h_k, int h_v,
                                                                       const int32_t* __restrict__ d_win_slots,
                                                                       const int32_t* __restrict__ keep_dev,
                                                                       int n_imm) {
    const int n = keep_dev ? *keep_dev : n_imm;
    if (n <= 0) return;

    __shared__ float s_k[16][kS];        // 8 KiB
    __shared__ float s_u0[16][32];       // 2 KiB
    __shared__ float s_u1[16][32];       // 2 KiB
    __shared__ float s_w[16];            // 64 B
    __shared__ float s_gtot;             // 4 B
    __shared__ int32_t s_slots[16];      // 64 B

    const int head = static_cast<int>(blockIdx.x);
    const int half = static_cast<int>(blockIdx.y);   // 0 or 1 (32 BF16x2 pairs = 64 cols/block)
    const int lc = threadIdx.x;                      // 0..31
    const int col2 = half * 32 + lc;                 // 0..63
    const int rg = threadIdx.y;                      // 0..3
    const int tid = rg * 32 + lc;                    // 0..127
    const int qh = head / (h_v / h_k);
    const int qk = h_k * kS;
    const int value_dim = h_v * kS;

    // Issue state loads first to overlap DDR5 latency with suffix-decay & LDS setup.
    uint32_t sb[kRPG];
    const size_t row_stride2 = static_cast<size_t>(h_v) * (kS / 2);
    uint32_t* base2 = reinterpret_cast<uint32_t*>(
        state_bf16 + (static_cast<size_t>(rg * kRPG) * h_v + head) * kS) + col2;
    {
        uint32_t* p = base2;
#pragma unroll 4
        for (int r = 0; r < kRPG; ++r, p += row_stride2) sb[r] = *p;
    }

    if constexpr (!IS_TREE) {
        for (int t = 0; t < n; ++t) {
            s_k[t][tid] = k_in[static_cast<size_t>(t) * qk + qh * kS + tid];
        }
    }
    if (tid == 0) {
        float g_arr[16];
        for (int t = 0; t < n; ++t) {
            const int s = IS_TREE ? d_win_slots[t] : t;
            if constexpr (IS_TREE) s_slots[t] = s;
            g_arr[t] = gate[static_cast<size_t>(s) * h_v + head];
        }
        float suf = 0.0f;
        for (int t = n - 1; t >= 0; --t) {
            s_w[t] = __expf(suf);
            suf += g_arr[t];
        }
        s_gtot = __expf(suf);
    }
    __syncthreads();

    if constexpr (IS_TREE) {
        for (int t = 0; t < n; ++t) {
            const int slot = s_slots[t];
            s_k[t][tid] = k_in[static_cast<size_t>(slot) * qk + qh * kS + tid];
        }
    }
    for (int t = rg; t < n; t += kRG) {
        const int slot = IS_TREE ? s_slots[t] : t;
        const float w = s_w[t];
        const float2 uu = reinterpret_cast<const float2*>(u_in + static_cast<size_t>(slot) * value_dim + head * kS)[col2];
        s_u0[t][lc] = w * uu.x;
        s_u1[t][lc] = w * uu.y;
    }
    __syncthreads();

    const float gamma_tot = s_gtot;
    const int r_base = rg * kRPG;
    uint32_t* p = base2;
    for (int r = 0; r < kRPG; r += 4) {
        float s0_0 = gamma_tot * unpack_bf16_lo(sb[r + 0]), s1_0 = gamma_tot * unpack_bf16_hi(sb[r + 0]);
        float s0_1 = gamma_tot * unpack_bf16_lo(sb[r + 1]), s1_1 = gamma_tot * unpack_bf16_hi(sb[r + 1]);
        float s0_2 = gamma_tot * unpack_bf16_lo(sb[r + 2]), s1_2 = gamma_tot * unpack_bf16_hi(sb[r + 2]);
        float s0_3 = gamma_tot * unpack_bf16_lo(sb[r + 3]), s1_3 = gamma_tot * unpack_bf16_hi(sb[r + 3]);
        const int r0 = r_base + r;
        for (int t = 0; t < n; ++t) {
            const float u0 = s_u0[t][lc];
            const float u1 = s_u1[t][lc];
            const float k0 = s_k[t][r0 + 0];
            const float k1 = s_k[t][r0 + 1];
            const float k2 = s_k[t][r0 + 2];
            const float k3 = s_k[t][r0 + 3];
            s0_0 = fmaf(k0, u0, s0_0); s1_0 = fmaf(k0, u1, s1_0);
            s0_1 = fmaf(k1, u0, s0_1); s1_1 = fmaf(k1, u1, s1_1);
            s0_2 = fmaf(k2, u0, s0_2); s1_2 = fmaf(k2, u1, s1_2);
            s0_3 = fmaf(k3, u0, s0_3); s1_3 = fmaf(k3, u1, s1_3);
        }
        *p = pack_bf16x2_rn(s0_0, s1_0); p += row_stride2;
        *p = pack_bf16x2_rn(s0_1, s1_1); p += row_stride2;
        *p = pack_bf16x2_rn(s0_2, s1_2); p += row_stride2;
        *p = pack_bf16x2_rn(s0_3, s1_3); p += row_stride2;
    }
}

// RecoverSSM cached-u_t FP32 commit (STRATA_HALO_Q4_EXACT=1, linear & tree, single-pass rank-n outer product, n <= 16):
// Mathematically identical to sequential FP32 replay (zero BF16 rounding; uses exact expf).
// Grid: dim3(hv, 4) = 128 blocks (32 FP32 cols = 128B coalesced), Block: dim3(32, 4) = 128 threads, 10.1 KiB LDS.
template <bool IS_TREE>
__global__ void __launch_bounds__(32 * kRG) k_halo_gdn_commit_u_f32(float* __restrict__ state_f32,
                                                                    const float* __restrict__ k_in,
                                                                    const float* __restrict__ u_in,
                                                                    const float* __restrict__ gate,
                                                                    int h_k, int h_v,
                                                                    const int32_t* __restrict__ d_win_slots,
                                                                    const int32_t* __restrict__ keep_dev,
                                                                    int n_imm) {
    const int n = keep_dev ? *keep_dev : n_imm;
    if (n <= 0) return;

    __shared__ float s_k[16][kS];        // 8 KiB
    __shared__ float s_u[16][32];        // 2 KiB
    __shared__ float s_w[16];            // 64 B
    __shared__ float s_gtot;             // 4 B
    __shared__ int32_t s_slots[16];      // 64 B

    const int head = static_cast<int>(blockIdx.x);
    const int lc = threadIdx.x;                       // 0..31
    const int col = static_cast<int>(blockIdx.y) * 32 + lc;  // 0..127
    const int rg = threadIdx.y;                       // 0..3
    const int tid = rg * 32 + lc;                     // 0..127
    const int qh = head / (h_v / h_k);
    const int qk = h_k * kS;
    const int value_dim = h_v * kS;

    float s[kRPG];
    const size_t row_stride = static_cast<size_t>(h_v) * kS;
    float* base = state_f32 + (static_cast<size_t>(rg * kRPG) * h_v + head) * kS + col;
    {
        float* p = base;
#pragma unroll 4
        for (int r = 0; r < kRPG; ++r, p += row_stride) s[r] = *p;
    }

    if constexpr (!IS_TREE) {
        for (int t = 0; t < n; ++t) {
            s_k[t][tid] = k_in[static_cast<size_t>(t) * qk + qh * kS + tid];
        }
    }
    if (tid == 0) {
        float g_arr[16];
        for (int t = 0; t < n; ++t) {
            const int sl = IS_TREE ? d_win_slots[t] : t;
            if constexpr (IS_TREE) s_slots[t] = sl;
            g_arr[t] = gate[static_cast<size_t>(sl) * h_v + head];
        }
        float suf = 0.0f;
        for (int t = n - 1; t >= 0; --t) {
            s_w[t] = expf(suf);
            suf += g_arr[t];
        }
        s_gtot = expf(suf);
    }
    __syncthreads();

    if constexpr (IS_TREE) {
        for (int t = 0; t < n; ++t) {
            const int slot = s_slots[t];
            s_k[t][tid] = k_in[static_cast<size_t>(slot) * qk + qh * kS + tid];
        }
    }
    for (int t = rg; t < n; t += kRG) {
        const int slot = IS_TREE ? s_slots[t] : t;
        s_u[t][lc] = s_w[t] * u_in[static_cast<size_t>(slot) * value_dim + head * kS + col];
    }
    __syncthreads();

    const float gamma_tot = s_gtot;
    const int r_base = rg * kRPG;
    float* p = base;
    for (int r = 0; r < kRPG; r += 4) {
        float a0 = gamma_tot * s[r + 0];
        float a1 = gamma_tot * s[r + 1];
        float a2 = gamma_tot * s[r + 2];
        float a3 = gamma_tot * s[r + 3];
        const int r0 = r_base + r;
        for (int t = 0; t < n; ++t) {
            const float u = s_u[t][lc];
            a0 = fmaf(s_k[t][r0 + 0], u, a0);
            a1 = fmaf(s_k[t][r0 + 1], u, a1);
            a2 = fmaf(s_k[t][r0 + 2], u, a2);
            a3 = fmaf(s_k[t][r0 + 3], u, a3);
        }
        *p = a0; p += row_stride;
        *p = a1; p += row_stride;
        *p = a2; p += row_stride;
        *p = a3; p += row_stride;
    }
}

// ---- Tree16 GDN Verify Kernels (100% on-chip LDS 3-slot ckpt, 0 spills, 0 extra StaticPool bytes, RecoverSSM cached-u_t) ----

// Fused tree gates + vb.qkv save + exact ancestor conv1d (width 4) + SiLU + Q/K L2 norm -> split (q_out, k_out, v_out).
// Grid: C / kS (=64) blocks, Block: kS (=128) threads.
__global__ void __launch_bounds__(kS) k_halo_gdn_verify_gates_conv_tree(const float* __restrict__ hist,
                                                                        const float* __restrict__ qkv,
                                                                        const float* __restrict__ conv_w,
                                                                        const float* __restrict__ a_in,
                                                                        const float* __restrict__ b_in,
                                                                        const float* __restrict__ dt_bias,
                                                                        const float* __restrict__ ssm_a,
                                                                        const int32_t* __restrict__ d_parent,
                                                                        float* __restrict__ qkv_save,
                                                                        float* __restrict__ q_out,
                                                                        float* __restrict__ k_out,
                                                                        float* __restrict__ v_out,
                                                                        float* __restrict__ gate_out,
                                                                        float* __restrict__ beta_out,
                                                                        int N, int C, int qk_heads, int hv, float eps) {
    __shared__ float part[kS / 32];
    __shared__ int32_t s_par[16];
    const int hb = static_cast<int>(blockIdx.x);
    const int tid = threadIdx.x;
    if (tid < 16) s_par[tid] = (tid < N) ? d_parent[tid] : -1;
    __syncthreads();

    if (hb == 0 && tid < hv) {
        const float dt = dt_bias[tid];
        const float sa = ssm_a[tid];
        for (int t = 0; t < N; ++t) {
            const size_t gi = static_cast<size_t>(t) * hv + tid;
            const float v = a_in[gi] + dt;
            const float sp = v > 20.0f ? v : log1pf(expf(v));
            gate_out[gi] = sp * sa;
            beta_out[gi] = 1.0f / (1.0f + expf(-b_in[gi]));
        }
    }

    const int c = hb * kS + tid;
    const float w0 = conv_w[static_cast<size_t>(c) * 4 + 0];
    const float w1 = conv_w[static_cast<size_t>(c) * 4 + 1];
    const float w2 = conv_w[static_cast<size_t>(c) * 4 + 2];
    const float w3 = conv_w[static_cast<size_t>(c) * 4 + 3];
    const float h0 = hist[static_cast<size_t>(c) * 3 + 0];
    const float h1 = hist[static_cast<size_t>(c) * 3 + 1];
    const float h2 = hist[static_cast<size_t>(c) * 3 + 2];
    const bool is_qk = hb < qk_heads;
    const int lane = tid & 31, warp = tid >> 5;
    const int hk_heads = qk_heads >> 1;
    const int qk_dim = hk_heads * kS;
    const int val_dim = C - 2 * qk_dim;
    float* dst_base;
    size_t dst_stride;
    int dst_c;
    if (hb < hk_heads) {
        dst_base = q_out; dst_stride = static_cast<size_t>(qk_dim); dst_c = c;
    } else if (hb < qk_heads) {
        dst_base = k_out; dst_stride = static_cast<size_t>(qk_dim); dst_c = c - qk_dim;
    } else {
        dst_base = v_out; dst_stride = static_cast<size_t>(val_dim); dst_c = c - 2 * qk_dim;
    }
    float q_local[16];
#pragma unroll 1
    for (int t = 0; t < N; ++t) {
        const size_t off = static_cast<size_t>(t) * C + c;
        const float x = qkv[off];
        q_local[t] = x;
        if (qkv_save) qkv_save[off] = x;

        const int p1 = s_par[t];
        const int p2 = (p1 >= 0) ? s_par[p1] : -1;
        const int p3 = (p2 >= 0) ? s_par[p2] : -1;
        float v0, v1, v2;
        if (p1 < 0) {
            v0 = h0; v1 = h1; v2 = h2;
        } else if (p2 < 0) {
            v0 = h1; v1 = h2; v2 = q_local[p1];
        } else if (p3 < 0) {
            v0 = h2; v1 = q_local[p2]; v2 = q_local[p1];
        } else {
            v0 = q_local[p3]; v1 = q_local[p2]; v2 = q_local[p1];
        }

        const float sum = fmaf(x, w3, fmaf(v2, w2, fmaf(v1, w1, v0 * w0)));
        float y = sum / (1.0f + __expf(-sum));
        if (is_qk) {
            float sq = y * y;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
            if (lane == 0) part[warp] = sq;
            __syncthreads();
            const float ss = part[0] + part[1] + part[2] + part[3];
            y *= rsqrtf(ss + eps);
            if (t + 1 < N) __syncthreads();
        }
        dst_base[static_cast<size_t>(t) * dst_stride + dst_c] = y;
    }
}

// Column-split 128-block BF16x2 Tree16 verify (0 global scratch, 27.1 KiB LDS -> 2 CTAs/CU on gfx1103, 0 spills):
// Grid: dim3(hv=32, 4) = 128 blocks (16 BF16x2 pairs = 32 cols = 64B coalesced per block).
// Block: dim3(16, 4) = 64 threads (2 Wave32). Heavy-Child-Last DFS schedule guarantees gdn_save/gdn_load in {-1,0,1,2}.
// Overwrites u_io[t] in-place (after barrier, rg==0 -> race-free) with u_t = beta_t * (v_t - g_t * S_{parent(t)}^T k_t).
__global__ void __launch_bounds__(16 * kRG) k_halo_gdn_verify_tree_bf16x2(const uint16_t* __restrict__ state_bf16,
                                                                          const float* __restrict__ q_in,
                                                                          const float* __restrict__ k_in,
                                                                          float* __restrict__ u_io,
                                                                          const float* __restrict__ gate,
                                                                          const float* __restrict__ beta,
                                                                          const int32_t* __restrict__ d_gdn_save,
                                                                          const int32_t* __restrict__ d_gdn_load,
                                                                          float* __restrict__ oc_out,
                                                                          int N, int h_k, int h_v) {
    __shared__ uint32_t s_ckpt[3][kRPG][64];   // 24 KiB, 100% bank-conflict-free (each tid owns its own lane)
    __shared__ float sk[2][kS], sq[2][kS];     // 2 KiB
    __shared__ float red_kv[kRG][2][16];       // 0.5 KiB
    __shared__ float red_o[kRG][2][16];        // 0.5 KiB
    __shared__ int32_t s_save[16], s_load[16]; // 128 B

    const int head = static_cast<int>(blockIdx.x);
    const int qtr = static_cast<int>(blockIdx.y);  // 0..3 (16 BF16x2 pairs = 32 cols/block)
    const int col2 = threadIdx.x;                  // 0..15
    const int rg = threadIdx.y;                    // 0..3
    const int tid = rg * 16 + col2;                // 0..63
    const int c2_global = qtr * 16 + col2;         // 0..63
    const int qh = head / (h_v / h_k);
    const int qk = h_k * kS;
    const int value_dim = h_v * kS;

    if (N <= 0) return;
    if (tid < 16) {
        s_save[tid] = (tid < N) ? d_gdn_save[tid] : -1;
        s_load[tid] = (tid < N) ? d_gdn_load[tid] : -1;
    }
    sk[0][tid]      = k_in[qh * kS + tid];
    sk[0][tid + 64] = k_in[qh * kS + tid + 64];
    sq[0][tid]      = q_in[qh * kS + tid];
    sq[0][tid + 64] = q_in[qh * kS + tid + 64];

    const float inv_rt = rsqrtf(static_cast<float>(kS));
    uint32_t sb[kRPG];
    const size_t row_stride2 = static_cast<size_t>(h_v) * (kS / 2);
    const uint32_t* base2 = reinterpret_cast<const uint32_t*>(
        state_bf16 + (static_cast<size_t>(rg * kRPG) * h_v + head) * kS) + c2_global;
    {
        const uint32_t* p = base2;
#pragma unroll 4
        for (int r = 0; r < kRPG; ++r, p += row_stride2) sb[r] = *p;
    }
    __syncthreads();

    for (int t = 0; t < N; ++t) {
        const int cur = t & 1, nxt = cur ^ 1;
        const int ld = s_load[t];
        if (ld >= 0) {
#pragma unroll 4
            for (int r = 0; r < kRPG; ++r) sb[r] = s_ckpt[ld][r][tid];
        }

        const size_t yoff = static_cast<size_t>(t) * value_dim + head * kS;
        const float g = __expf(gate[static_cast<size_t>(t) * h_v + head]);
        float kv0 = 0.0f, kv1 = 0.0f;
#pragma unroll 4
        for (int r = 0; r < kRPG; ++r) {
            const float kr = sk[cur][rg * kRPG + r];
            kv0 = fmaf(unpack_bf16_lo(sb[r]), kr, kv0);
            kv1 = fmaf(unpack_bf16_hi(sb[r]), kr, kv1);
        }
        red_kv[rg][0][col2] = kv0;
        red_kv[rg][1][col2] = kv1;
        __syncthreads();

        const float kv_c0 = ((red_kv[0][0][col2] + red_kv[1][0][col2]) + red_kv[2][0][col2]) + red_kv[3][0][col2];
        const float kv_c1 = ((red_kv[0][1][col2] + red_kv[1][1][col2]) + red_kv[2][1][col2]) + red_kv[3][1][col2];
        const float2 vv = reinterpret_cast<const float2*>(u_io + yoff)[c2_global];
        const float bt = beta[static_cast<size_t>(t) * h_v + head];
        const float d0 = (vv.x - g * kv_c0) * bt;
        const float d1 = (vv.y - g * kv_c1) * bt;

        const bool keep_state = (t + 1 < N);
        float o0 = 0.0f, o1 = 0.0f;
#pragma unroll 4
        for (int r = 0; r < kRPG; ++r) {
            const float kr = sk[cur][rg * kRPG + r];
            const float qr = sq[cur][rg * kRPG + r];
            const float s0 = fmaf(g, unpack_bf16_lo(sb[r]), kr * d0);
            const float s1 = fmaf(g, unpack_bf16_hi(sb[r]), kr * d1);
            o0 = fmaf(s0, qr, o0);
            o1 = fmaf(s1, qr, o1);
            if (keep_state) sb[r] = pack_bf16x2_rn(s0, s1);
        }
        const int sv = s_save[t];
        if (keep_state && sv >= 0) {
#pragma unroll 4
            for (int r = 0; r < kRPG; ++r) s_ckpt[sv][r][tid] = sb[r];
        }
        red_o[rg][0][col2] = o0;
        red_o[rg][1][col2] = o1;
        if (keep_state) {
            const size_t qk_next = static_cast<size_t>(t + 1) * qk + qh * kS;
            sk[nxt][tid]      = k_in[qk_next + tid];
            sk[nxt][tid + 64] = k_in[qk_next + tid + 64];
            sq[nxt][tid]      = q_in[qk_next + tid];
            sq[nxt][tid + 64] = q_in[qk_next + tid + 64];
        }
        __syncthreads();

        if (rg == 0) {
            reinterpret_cast<float2*>(u_io + yoff)[c2_global] = make_float2(d0, d1);
            const float oc0 = (((red_o[0][0][col2] + red_o[1][0][col2]) + red_o[2][0][col2]) + red_o[3][0][col2]) * inv_rt;
            const float oc1 = (((red_o[0][1][col2] + red_o[1][1][col2]) + red_o[2][1][col2]) + red_o[3][1][col2]) * inv_rt;
            reinterpret_cast<float2*>(oc_out + yoff)[c2_global] = make_float2(oc0, oc1);
        }
    }
}

// Column-split 256-block FP32 Tree16 verify (STRATA_EXACT=1 exact mode; 26.6 KiB LDS -> 2 CTAs/CU, 0 spills):
// Grid: dim3(hv=32, 8) = 256 blocks (16 FP32 cols = 64B coalesced per block), Block: dim3(16, 4) = 64 threads.
// Overwrites u_io[t] in-place (after barrier, rg==0 -> race-free) with u_t = beta_t * (v_t - g_t * S_{parent(t)}^T k_t).
__global__ void __launch_bounds__(16 * kRG) k_halo_gdn_verify_tree_f32(const float* __restrict__ state_f32,
                                                                       const float* __restrict__ q_in,
                                                                       const float* __restrict__ k_in,
                                                                       float* __restrict__ u_io,
                                                                       const float* __restrict__ gate,
                                                                       const float* __restrict__ beta,
                                                                       const int32_t* __restrict__ d_gdn_save,
                                                                       const int32_t* __restrict__ d_gdn_load,
                                                                       float* __restrict__ oc_out,
                                                                       int N, int h_k, int h_v) {
    __shared__ float s_ckpt[3][kRPG][64];      // 24 KiB, bank-conflict-free
    __shared__ float sk[2][kS], sq[2][kS];     // 2 KiB
    __shared__ float red_kv[kRG][16];          // 256 B
    __shared__ float red_o[kRG][16];           // 256 B
    __shared__ int32_t s_save[16], s_load[16]; // 128 B

    const int head = static_cast<int>(blockIdx.x);
    const int oct = static_cast<int>(blockIdx.y);  // 0..7 (16 FP32 cols/block)
    const int lc = threadIdx.x;                    // 0..15
    const int col = oct * 16 + lc;                 // 0..127
    const int rg = threadIdx.y;                    // 0..3
    const int tid = rg * 16 + lc;                  // 0..63
    const int qh = head / (h_v / h_k);
    const int qk = h_k * kS;
    const int value_dim = h_v * kS;

    if (N <= 0) return;
    if (tid < 16) {
        s_save[tid] = (tid < N) ? d_gdn_save[tid] : -1;
        s_load[tid] = (tid < N) ? d_gdn_load[tid] : -1;
    }
    sk[0][tid]      = k_in[qh * kS + tid];
    sk[0][tid + 64] = k_in[qh * kS + tid + 64];
    sq[0][tid]      = q_in[qh * kS + tid];
    sq[0][tid + 64] = q_in[qh * kS + tid + 64];

    const float inv_rt = rsqrtf(static_cast<float>(kS));
    float s[kRPG];
    const size_t row_stride = static_cast<size_t>(h_v) * kS;
    const float* base = state_f32 + (static_cast<size_t>(rg * kRPG) * h_v + head) * kS + col;
    {
        const float* p = base;
#pragma unroll 4
        for (int r = 0; r < kRPG; ++r, p += row_stride) s[r] = *p;
    }
    __syncthreads();

    for (int t = 0; t < N; ++t) {
        const int cur = t & 1, nxt = cur ^ 1;
        const int ld = s_load[t];
        if (ld >= 0) {
#pragma unroll 4
            for (int r = 0; r < kRPG; ++r) s[r] = s_ckpt[ld][r][tid];
        }

        const size_t yoff = static_cast<size_t>(t) * value_dim + head * kS;
        const float g = expf(gate[static_cast<size_t>(t) * h_v + head]);
        float kv = 0.0f;
#pragma unroll 4
        for (int r = 0; r < kRPG; ++r) kv = fmaf(s[r], sk[cur][rg * kRPG + r], kv);
        red_kv[rg][lc] = kv;
        __syncthreads();

        const float kv_col = ((red_kv[0][lc] + red_kv[1][lc]) + red_kv[2][lc]) + red_kv[3][lc];
        const float delta = (u_io[yoff + col] - g * kv_col) * beta[static_cast<size_t>(t) * h_v + head];

        const bool keep_state = (t + 1 < N);
        float oc = 0.0f;
#pragma unroll 4
        for (int r = 0; r < kRPG; ++r) {
            const float kr = sk[cur][rg * kRPG + r];
            const float qr = sq[cur][rg * kRPG + r];
            const float ns = fmaf(g, s[r], kr * delta);
            oc = fmaf(ns, qr, oc);
            if (keep_state) s[r] = ns;
        }
        const int sv = s_save[t];
        if (keep_state && sv >= 0) {
#pragma unroll 4
            for (int r = 0; r < kRPG; ++r) s_ckpt[sv][r][tid] = s[r];
        }
        red_o[rg][lc] = oc;
        if (keep_state) {
            const size_t qk_next = static_cast<size_t>(t + 1) * qk + qh * kS;
            sk[nxt][tid]      = k_in[qk_next + tid];
            sk[nxt][tid + 64] = k_in[qk_next + tid + 64];
            sq[nxt][tid]      = q_in[qk_next + tid];
            sq[nxt][tid + 64] = q_in[qk_next + tid + 64];
        }
        __syncthreads();

        if (rg == 0) {
            u_io[yoff + col] = delta;
            const float o_val = (((red_o[0][lc] + red_o[1][lc]) + red_o[2][lc]) + red_o[3][lc]) * inv_rt;
            oc_out[yoff + col] = o_val;
        }
    }
}

// ---- STRATA_HALO_Q4 (fast form): Zero-spill FP16-h GDN WMMA prefill (16-tok tiled conv_l2 -> h16 -> prep/scan -> y16) ----
#if defined(STRATA_USE_HIP)
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
#define HALO_GDN_WMMA11 1
#endif

constexpr int kGwCk = 16;
constexpr int kGwNw = kS / 16;   // 8
constexpr int kGwKp = kS + 8;    // 136
constexpr int kGwAhead = 3;

typedef _Float16 hgw_h16 __attribute__((ext_vector_type(16)));
typedef _Float16 hgw_h8 __attribute__((ext_vector_type(8)));
typedef _Float16 hgw_h2 __attribute__((ext_vector_type(2)));
typedef float hgw_f8 __attribute__((ext_vector_type(8)));
typedef float hgw_f4 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ hgw_f8 hgw_mma(hgw_h16 a, hgw_h16 b, hgw_f8 c) {
#if defined(HALO_GDN_WMMA11)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    (void) a; (void) b; (void) c;
    __builtin_trap();
#endif
}
struct HgwSel { unsigned even, odd; };
__device__ __forceinline__ HgwSel hgw_sel(int hi) { return hi ? HgwSel{0x01000504u, 0x03020706u} : HgwSel{0x05040100u, 0x07060302u}; }
__device__ __forceinline__ hgw_h16 hgw_acc_to_b(hgw_f8 x, HgwSel ps) {
    unsigned wd[8];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const hgw_h2 p = {(_Float16) x[2 * m], (_Float16) x[2 * m + 1]};
        const unsigned own = __builtin_bit_cast(unsigned, p);
#if defined(HALO_GDN_WMMA11)
        const unsigned other = __builtin_amdgcn_permlanex16(own, own, 0x76543210u, 0xfedcba98u, false, false);
#else
        const unsigned other = own;
#endif
        wd[2 * m] = __builtin_amdgcn_perm(other, own, ps.even);
        wd[2 * m + 1] = __builtin_amdgcn_perm(other, own, ps.odd);
    }
    return __builtin_bit_cast(hgw_h16, wd);
}
__device__ __forceinline__ hgw_h16 hgw_ld(const _Float16* p) {
    const uint4 a = *reinterpret_cast<const uint4*>(p), b = *reinterpret_cast<const uint4*>(p + 8);
    const uint4 ab[2] = {a, b};
    return __builtin_bit_cast(hgw_h16, ab);
}
__device__ __forceinline__ void hgw_lds_wait() {
#if defined(HALO_GDN_WMMA11)
    __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#endif
}
__device__ __forceinline__ void hgw_lds_barrier() {
#if defined(HALO_GDN_WMMA11)
    __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
    __syncthreads();
#endif
}

// 64-token sliding-window conv1d + SiLU + L2 norm -> FP16 h16 [N, C].
// Ping-pong part[2][4] halves barriers (1/tok instead of 2), 64-tok tile cuts boundary overlap to 4.7%.
__global__ void __launch_bounds__(kS) k_halo_gdn_conv_l2_h16(const float* __restrict__ hist, const float* __restrict__ qkv,
                                                             const float* __restrict__ w, _Float16* __restrict__ h16,
                                                             int N, int C, int qk_heads, float eps) {
    __shared__ float part[2][4];
    const int t0 = static_cast<int>(blockIdx.x) * 64;
    const int head = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x;
    const int c = head * kS + tid;
    const float4 wv = *reinterpret_cast<const float4*>(w + static_cast<size_t>(c) * 4);
    const float w0 = wv.x, w1 = wv.y, w2 = wv.z, w3 = wv.w;
    auto rd = [&](int j) -> float {
        return j >= 0 ? qkv[static_cast<size_t>(j) * C + c] : hist[static_cast<size_t>(c) * 3 + (j + 3)];
    };
    float x0 = rd(t0 - 3), x1 = rd(t0 - 2), x2 = rd(t0 - 1);
    const int t1 = min(t0 + 64, N);
    const bool is_qk = head < qk_heads;
    const int lane = tid & 31, warp = tid >> 5;
#pragma unroll 1
    for (int t = t0; t < t1; ++t) {
        const float x3 = qkv[static_cast<size_t>(t) * C + c];
        const float sum = fmaf(x3, w3, fmaf(x2, w2, fmaf(x1, w1, x0 * w0)));
        float y = sum / (1.0f + __expf(-sum));
        if (is_qk) {
            const int pb = t & 1;
            float sq = y * y;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
            if (lane == 0) part[pb][warp] = sq;
            __syncthreads();
            const float ss = (part[pb][0] + part[pb][1]) + (part[pb][2] + part[pb][3]);
            y *= rsqrtf(ss + eps);
        }
        h16[static_cast<size_t>(t) * C + c] = (_Float16) y;
        x0 = x1; x1 = x2; x2 = x3;
    }
}

// Prep kernel reading FP16 h16 directly via uint4 (2x less DRAM, 2x fewer loads, 0 FP32->FP16 casts).
template <int HK, int HV, int C>
__global__ void __launch_bounds__(32 * (HV / HK)) k_halo_gdn_wmma_prep_h16(const _Float16* __restrict__ h16,
                                                                           const float* __restrict__ gate,
                                                                           const float* __restrict__ beta,
                                                                           _Float16* __restrict__ tp, int64_t T) {
    constexpr int VPK = HV / HK;
    __shared__ float sa[VPK][kGwCk * kGwCk], sg[VPK][kGwCk], sb[VPK][kGwCk];
    const int qh = blockIdx.x, ch = blockIdx.y, w = threadIdx.x >> 5, l = threadIdx.x & 31, c = l & 15, hi = l >> 4;
    const int vh = qh * VPK + w;
    const int64_t t0 = static_cast<int64_t>(ch) * kGwCk;
    hgw_f8 kk = {}, qk = {};
    {
        const bool ok = t0 + c < T;
        const _Float16* ht = h16 + (ok ? t0 + c : 0) * C;
#pragma unroll
        for (int j = 0; j < kS / 16; ++j) {
            uint4 ku[2] = {}, qu[2] = {};
            if (ok) {
                ku[0] = *reinterpret_cast<const uint4*>(ht + HK * kS + qh * kS + 16 * j);
                ku[1] = *reinterpret_cast<const uint4*>(ht + HK * kS + qh * kS + 16 * j + 8);
                qu[0] = *reinterpret_cast<const uint4*>(ht + qh * kS + 16 * j);
                qu[1] = *reinterpret_cast<const uint4*>(ht + qh * kS + 16 * j + 8);
            }
            const hgw_h16 ka = __builtin_bit_cast(hgw_h16, ku);
            const hgw_h16 qa = __builtin_bit_cast(hgw_h16, qu);
            kk = hgw_mma(ka, ka, kk);
            qk = hgw_mma(qa, ka, qk);
        }
    }
    if (l < kGwCk) {
        const bool ok = t0 + l < T;
        float g = ok ? gate[(t0 + l) * HV + vh] : 0.0f;
#pragma unroll
        for (int o = 1; o < kGwCk; o <<= 1) {
            const float u = __shfl_up(g, o, kGwCk);
            if (l >= o) g += u;
        }
        sg[w][l] = g;
        sb[w][l] = ok ? beta[(t0 + l) * HV + vh] : 0.0f;
    }
    hgw_lds_wait();
    _Float16* out = tp + (static_cast<int64_t>(ch) * HV + vh) * (2 * kGwCk * kGwCk);
#pragma unroll
    for (int v = 0; v < 8; ++v) {
        const int t = 2 * v + hi;
        sa[w][t * kGwCk + c] = c < t ? sb[w][t] * __expf(sg[w][t] - sg[w][c]) * kk[v] : 0.0f;
        out[kGwCk * kGwCk + t * kGwCk + c] = (_Float16) (c <= t ? __expf(sg[w][t] - sg[w][c]) * qk[v] : 0.0f);
    }
    hgw_lds_wait();
    if (l < kGwCk) {
        float tc[kGwCk];
#pragma unroll
        for (int t = 0; t < kGwCk; ++t) {
            float v = t == c ? 1.0f : 0.0f;
#pragma unroll
            for (int k = 0; k < t; ++k) v = fmaf(-sa[w][t * kGwCk + k], tc[k], v);
            tc[t] = v;
            out[t * kGwCk + c] = (_Float16) v;
        }
    }
}

struct HgwChunkH16 {
    uint4 k, q, v;   // 12 VGPRs instead of 24 VGPRs -> 0 B spill!
    float g, b;
    unsigned tp;
};
template <int HK, int HV, int C>
__device__ __forceinline__ void hgw_load_h16(HgwChunkH16& in, const _Float16* __restrict__ h16,
                                             const float* __restrict__ gate, const float* __restrict__ beta,
                                             const unsigned* __restrict__ tp, int64_t t0, int64_t T, int vh, int qh) {
    const int t = threadIdx.x >> 4, r = (threadIdx.x & 15) * 8;
    const _Float16* ht = h16 + min(t0 + t, T - 1) * C;
    in.tp = tp[((t0 / kGwCk) * HV + vh) * (kGwCk * kGwCk) + threadIdx.x];
    in.k = *reinterpret_cast<const uint4*>(ht + HK * kS + qh * kS + r);
    in.q = *reinterpret_cast<const uint4*>(ht + qh * kS + r);
    in.v = *reinterpret_cast<const uint4*>(ht + 2 * HK * kS + vh * kS + r);
    if (threadIdx.x < kGwCk) {
        const int64_t tl = min(t0 + threadIdx.x, T - 1);
        in.g = gate[tl * HV + vh];
        in.b = beta[tl * HV + vh];
    }
}
template <int HK, int HV, int C>
__device__ __forceinline__ unsigned hgw_touch_h16(const _Float16* __restrict__ h16, const float* __restrict__ z,
                                                  int64_t t0, int64_t T, int vh, int qh) {
    const int t = threadIdx.x >> 4, part = threadIdx.x & 15, kind = part >> 2;
    if (t0 + t >= T) return 0u;
    if (kind == 3) return __float_as_uint(z[(t0 + t) * HV * kS + vh * kS + 32 * (part & 3)]);
    const _Float16* p = kind == 0 ? h16 + (t0 + t) * C + HK * kS + qh * kS
                      : kind == 1 ? h16 + (t0 + t) * C + qh * kS
                                  : h16 + (t0 + t) * C + 2 * HK * kS + vh * kS;
    return static_cast<unsigned>(*reinterpret_cast<const uint16_t*>(p + 32 * (part & 3)));
}

// Zero-spill WMMA scan reading FP16 h16 directly and writing y16 directly (consumed by dense_gemm_fwht_h16).
// When BF16_STATE=true, loads/stores st.S_bf16 directly with zero S_tmp round-trip!
template <int HK, int HV, int C, bool BF16_STATE = false>
__global__ void __launch_bounds__(kGwNw * 32) k_halo_gdn_wmma_scan_h16(void* __restrict__ state_v,
                                                                       const _Float16* __restrict__ h16,
                                                                       const float* __restrict__ gate,
                                                                       const float* __restrict__ beta,
                                                                       const float* __restrict__ z,
                                                                       const float* __restrict__ gamma,
                                                                       const unsigned* __restrict__ tp, float eps,
                                                                       uint16_t* __restrict__ y16, int64_t T, int64_t ld16) {
    constexpr int VPK = HV / HK;
    __shared__ __attribute__((aligned(16))) _Float16 sk[kGwCk * kGwKp], sq[kGwCk * kGwKp], skt[kS * kGwCk],
        stp[2 * kGwCk * kGwCk];
    __shared__ __attribute__((aligned(16))) float sv[kGwCk * kS], so[kGwCk * kS], sn[kGwCk * kGwNw];
    __shared__ float sg[kGwCk], sb[kGwCk], sgam[kS];
    const _Float16 *st_ = stp, *sp_ = stp + kGwCk * kGwCk;
    const int vh = blockIdx.x, qh = vh / VPK, w = threadIdx.x >> 5, l = threadIdx.x & 31, c = l & 15, hi = l >> 4;
    const int col = 16 * w + c;
    const int st = threadIdx.x >> 4, sr = (threadIdx.x & 15) * 8;
    const size_t rs = static_cast<size_t>(HV) * kS;
    const HgwSel ps = hgw_sel(hi);
    hgw_f8 s[kS / 16];
    if constexpr (BF16_STATE) {
        const uint16_t* state16 = static_cast<const uint16_t*>(state_v);
#pragma unroll
        for (int j = 0; j < kS / 16; ++j)
#pragma unroll
            for (int v = 0; v < 8; ++v) s[j][v] = bf16_to_f32_fast(state16[static_cast<size_t>(16 * j + 2 * v + hi) * rs + static_cast<size_t>(vh) * kS + col]);
    } else {
        const float* state32 = static_cast<const float*>(state_v);
#pragma unroll
        for (int j = 0; j < kS / 16; ++j)
#pragma unroll
            for (int v = 0; v < 8; ++v) s[j][v] = state32[static_cast<size_t>(16 * j + 2 * v + hi) * rs + static_cast<size_t>(vh) * kS + col];
    }
    if (threadIdx.x < kS) sgam[threadIdx.x] = gamma[threadIdx.x];
    const float out_scale = rsqrtf(static_cast<float>(kS));
    HgwChunkH16 cur;
    hgw_load_h16<HK, HV, C>(cur, h16, gate, beta, tp, 0, T, vh, qh);
    unsigned touched = 0;
    hgw_f4 z0 = {}, z1 = {};
    auto store_rows = [&](int64_t c0) {
        if (c0 + st >= T) return;
        const float* o = &so[st * kS + sr];
        hgw_h8 r;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float zv = i < 4 ? z0[i] : z1[i - 4];
            r[i] = (_Float16) (o[i] * (1.0f / (1.0f + __expf(-zv))));
        }
        *reinterpret_cast<uint4*>(y16 + (c0 + st) * ld16 + vh * kS + sr) = __builtin_bit_cast(uint4, r);
    };
    for (int64_t t0 = 0; t0 < T; t0 += kGwCk) {
        {
            const hgw_h8 kh = __builtin_bit_cast(hgw_h8, cur.k);
            const hgw_h8 vh8 = __builtin_bit_cast(hgw_h8, cur.v);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                skt[(sr + i) * kGwCk + st] = kh[i];
                sv[st * kS + sr + i] = static_cast<float>(vh8[i]);
            }
            *reinterpret_cast<uint4*>(&sk[st * kGwKp + sr]) = cur.k;
            *reinterpret_cast<uint4*>(&sq[st * kGwKp + sr]) = cur.q;
            reinterpret_cast<unsigned*>(stp)[threadIdx.x] = cur.tp;
            if (threadIdx.x < kGwCk) {
                const bool ok = t0 + l < T;
                float g = ok ? cur.g : 0.0f;
#pragma unroll
                for (int o = 1; o < kGwCk; o <<= 1) {
                    const float u = __shfl_up(g, o, kGwCk);
                    if (l >= o) g += u;
                }
                sg[l] = g;
                sb[l] = ok ? cur.b : 0.0f;
            }
        }
        if (t0 + kGwCk < T) hgw_load_h16<HK, HV, C>(cur, h16, gate, beta, tp, t0 + kGwCk, T, vh, qh);
        const unsigned touch_now = hgw_touch_h16<HK, HV, C>(h16, z, t0 + kGwAhead * kGwCk, T, vh, qh);
        hgw_lds_barrier();
        if (t0 > 0) store_rows(t0 - kGwCk);
        __asm__ volatile("" ::"v"(touched));
        touched = touch_now;
        {
            const int64_t tz = min(t0 + st, T - 1);
            z0 = *reinterpret_cast<const hgw_f4*>(z + tz * HV * kS + vh * kS + sr);
            z1 = *reinterpret_cast<const hgw_f4*>(z + tz * HV * kS + vh * kS + sr + 4);
        }
        hgw_f8 x = {}, qs = {};
#pragma unroll
        for (int j = 0; j < kS / 16; ++j) {
            const hgw_h16 b = hgw_acc_to_b(s[j], ps);
            x = hgw_mma(hgw_ld(sk + c * kGwKp + 16 * j), b, x);
            qs = hgw_mma(hgw_ld(sq + c * kGwKp + 16 * j), b, qs);
        }
        hgw_f8 y;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int t = 2 * v + hi;
            y[v] = sb[t] * (sv[t * kS + col] - __expf(sg[t]) * x[v]);
        }
        const hgw_f8 d = hgw_mma(hgw_ld(st_ + c * kGwCk), hgw_acc_to_b(y, ps), hgw_f8{});
        hgw_f8 o;
#pragma unroll
        for (int v = 0; v < 8; ++v) o[v] = __expf(sg[2 * v + hi]) * qs[v];
        o = hgw_mma(hgw_ld(sp_ + c * kGwCk), hgw_acc_to_b(d, ps), o);
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            o[v] *= out_scale;
            float p = o[v] * o[v];
#pragma unroll
            for (int m = 1; m < 16; m <<= 1) p += __shfl_xor(p, m);
            if (c == 0) sn[(2 * v + hi) * kGwNw + w] = p;
        }
        const float gl = sg[kGwCk - 1];
        hgw_f8 dd;
#pragma unroll
        for (int v = 0; v < 8; ++v) dd[v] = __expf(gl - sg[2 * v + hi]) * d[v];
        const hgw_h16 db = hgw_acc_to_b(dd, ps);
        const float eg = __expf(gl);
#pragma unroll
        for (int j = 0; j < kS / 16; ++j) s[j] = hgw_mma(hgw_ld(skt + (16 * j + c) * kGwCk), db, s[j] * eg);
        hgw_lds_barrier();
        const float g_col = sgam[col];
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int t = 2 * v + hi;
            const hgw_f4 n0 = *reinterpret_cast<const hgw_f4*>(&sn[t * kGwNw]), n1 = *reinterpret_cast<const hgw_f4*>(&sn[t * kGwNw + 4]);
            const float ss = n0[0] + n0[1] + n0[2] + n0[3] + n1[0] + n1[1] + n1[2] + n1[3];
            so[t * kS + col] = o[v] * rsqrtf(ss * (1.0f / kS) + eps) * g_col;
        }
    }
    __asm__ volatile("" ::"v"(touched));
    hgw_lds_barrier();
    store_rows((T - 1) / kGwCk * kGwCk);
    __asm__ volatile("" : "+s"(state_v));
    if constexpr (BF16_STATE) {
        uint16_t* state16 = static_cast<uint16_t*>(state_v);
#pragma unroll
        for (int j = 0; j < kS / 16; ++j)
#pragma unroll
            for (int v = 0; v < 8; ++v) state16[static_cast<size_t>(16 * j + 2 * v + hi) * rs + static_cast<size_t>(vh) * kS + col] = f32_to_bf16_rn(s[j][v]);
    } else {
        float* state32 = static_cast<float*>(state_v);
#pragma unroll
        for (int j = 0; j < kS / 16; ++j)
#pragma unroll
            for (int v = 0; v < 8; ++v) state32[static_cast<size_t>(16 * j + 2 * v + hi) * rs + static_cast<size_t>(vh) * kS + col] = s[j][v];
    }
}
#endif   // STRATA_USE_HIP

}  // namespace strata::q4lite::halo_gdn
