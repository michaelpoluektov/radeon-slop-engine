// src/q4lite/q4_gdn_wmma.cu - Unified zero-spill gfx11 WMMA chunked GDN scan (P0 + P5).
// Legacy spilling q4_gdn_wmma_g11.inc deleted; delegates to strata::kernels::pm::k_gdn_wmma_scan_fused.
#include "q4_gdn_tc.hpp"

#include <cuda_runtime.h>
#include <cstdint>

#if defined(__HIPCC__) || defined(STRATA_USE_HIP)
#include "strata/core/geometry.hpp"
#include "strata/kernels/pm/gdn_engine.cuh"

namespace strata::q4lite {

bool gdn_wmma_scan(float* state, const float* h, const float* gate, const float* beta,
                   const float* z, const float* gamma, float eps, void* scratch,
                   int64_t T, float* y, cudaStream_t s) {
    (void) scratch;
    constexpr int S  = strata::core::kCompiledGeometry.ssm_state_size;
    constexpr int HK = strata::core::kCompiledGeometry.ssm_k_heads;
    constexpr int HV = strata::core::kCompiledGeometry.ssm_v_heads;
    constexpr int C  = strata::core::kCompiledGeometry.ssm_conv_channels;
    static_assert(S == strata::kernels::pm::GdnArchSpec::kStateDim, "gdn_wmma_scan geometry mismatch");
    if (T < strata::kernels::pm::GdnArchSpec::kWmmaMinAlign) return false;

    const int64_t ld_out = static_cast<int64_t>(HV) * S;
    strata::kernels::pm::k_gdn_wmma_scan_fused<HK, HV, C, false, false><<<HV, 512, 0, s>>>(
        state, h, gate, beta, z, gamma, eps, y, nullptr, T, ld_out);
    return true;
}

}  // namespace strata::q4lite
#else
namespace strata::q4lite {
bool gdn_wmma_scan(float*, const float*, const float*, const float*, const float*, const float*,
                   float, void*, int64_t, float*, cudaStream_t) {
    return false;
}
}  // namespace strata::q4lite
#endif
