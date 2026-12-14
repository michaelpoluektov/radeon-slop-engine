// src/q4lite/q4_gdn_tc.hpp - HIP (gfx11 / gfx12) WMMA chunked GDN scan (q4_gdn_wmma.cu).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace strata::q4lite {

// HIP (gfx11 / gfx12, q4_gdn_wmma.cu): the chunked scan on the WMMA matrix cores with the output norm and the z gate fused: y [T][value_dim] FP32 = rmsnorm(o) * gamma * sigmoid(z), FP16-rounded.
// scratch: at least T * value_dim * 4 bytes (the caller's oc buffer). Returns false, having launched nothing, on unsupported devices or for T < 64.
bool gdn_wmma_scan(float* state, const float* h, const float* gate, const float* beta, const float* z, const float* gamma, float eps, void* scratch, int64_t T, float* y, cudaStream_t stream);

}  // namespace strata::q4lite
