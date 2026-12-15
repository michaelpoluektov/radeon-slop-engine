// src/q4lite/q4_gdn_wmma.cu - the chunked GDN prompt scan on the HIP matrix cores (gfx11 WMMA and gfx12 WMMA), for the Qwen4 pairing.  The kernels are src/prefill/kernels.cu's gfx11 chunked-GDN kernels
// (q4_gdn_wmma_g11.inc) and src/prefill/gdn_wmma12.inc (q4_gdn_wmma_g12.inc), copied with the key-head pairing vh / VPK; FP16 operands, FP32 accumulation and state, the output norm and the z gate fused,
// the result written as FP16 (y16) and widened to the FP32 y that the output projection reads.  HIP only: the CUDA build gets the stub.
#include "q4_gdn_tc.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>

#if defined(__HIPCC__) || defined(STRATA_USE_HIP)
#include <cuda_fp16.h>

#include "strata/core/geometry.hpp"

namespace strata::q4lite {
namespace {

constexpr int S = strata::core::kCompiledGeometry.ssm_state_size, HK = strata::core::kCompiledGeometry.ssm_k_heads, HV = strata::core::kCompiledGeometry.ssm_v_heads,
              C = strata::core::kCompiledGeometry.ssm_conv_channels;
constexpr int64_t CONV_TILE = 64;   // (only the fused-conv kernel of the gfx12 include uses it; not launched here)
#define Q4_GDN_VH(qh, j) ((qh) * (HV / HK) + (j))   // Qwen4 (HF order): the value heads of key head qh are qh * VPK .. qh * VPK + VPK - 1
#define Q4_GDN_QH(vh) ((vh) / (HV / HK))
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }   // as src/prefill/kernels.cu
#include "q4_gdn_wmma_g11.inc"

__global__ void __launch_bounds__(256) k_h16_to_f32_v8(const uint16_t* __restrict__ y16, float* __restrict__ y, size_t n8) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n8) return;
    const uint4 h8 = reinterpret_cast<const uint4*>(y16)[i];
    const float4 a = make_float4(
        __half2float(__ushort_as_half(static_cast<unsigned short>(h8.x & 0xFFFFu))),
        __half2float(__ushort_as_half(static_cast<unsigned short>(h8.x >> 16))),
        __half2float(__ushort_as_half(static_cast<unsigned short>(h8.y & 0xFFFFu))),
        __half2float(__ushort_as_half(static_cast<unsigned short>(h8.y >> 16))));
    const float4 b = make_float4(
        __half2float(__ushort_as_half(static_cast<unsigned short>(h8.z & 0xFFFFu))),
        __half2float(__ushort_as_half(static_cast<unsigned short>(h8.z >> 16))),
        __half2float(__ushort_as_half(static_cast<unsigned short>(h8.w & 0xFFFFu))),
        __half2float(__ushort_as_half(static_cast<unsigned short>(h8.w >> 16))));
    float4* dst = reinterpret_cast<float4*>(y) + i * 2;
    dst[0] = a;
    dst[1] = b;
}

}  // namespace

bool gdn_wmma_scan(float* state, const float* h, const float* gate, const float* beta, const float* z, const float* gamma, float eps, void* scratch, int64_t T, float* y, cudaStream_t s) {
    constexpr int64_t kMinT = 64;
    constexpr size_t kVal = static_cast<size_t>(HV) * S;   // value_dim; the y16 rows are kVal halves (a multiple of 8)
    if (T < kMinT) return false;
    // scratch (the caller's packed oc buffer): T and P of every 16-tok chunk at the start (nch * HV * 1 KiB), FP16 output right after
    unsigned char* base = static_cast<unsigned char*>(scratch);
    const int64_t nch = (T + GW_CK - 1) / GW_CK;
    const size_t tp_bytes = (static_cast<size_t>(nch) * static_cast<size_t>(HV) * (2u * GW_CK * GW_CK) * sizeof(_Float16) + 15u) & ~size_t(15u);
    _Float16* tp = reinterpret_cast<_Float16*>(base);
    uint16_t* y16 = reinterpret_cast<uint16_t*>(base + tp_bytes);
    const int64_t ld16 = static_cast<int64_t>(kVal);
    gdn_wmma_prep_kernel<<<dim3(HK, static_cast<unsigned>(nch)), 32 * GW_VPK, 0, s>>>(h, gate, beta, tp, T);
    gdn_wmma_scan_kernel<<<HV, GW_NW * 32, 0, s>>>(state, h, gate, beta, z, gamma, reinterpret_cast<const unsigned*>(tp), eps, y16, T, ld16);
    const size_t n8 = (static_cast<size_t>(T) * kVal) >> 3;
    k_h16_to_f32_v8<<<static_cast<unsigned>((n8 + 255) / 256), 256, 0, s>>>(y16, y, n8);
    return true;
}

}  // namespace strata::q4lite
#else
namespace strata::q4lite {
bool gdn_wmma_scan(float*, const float*, const float*, const float*, const float*, const float*, float, void*, int64_t, float*, cudaStream_t) { return false; }
}  // namespace strata::q4lite
#endif
