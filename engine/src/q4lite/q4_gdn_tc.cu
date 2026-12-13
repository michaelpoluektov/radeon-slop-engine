// src/q4lite/q4_gdn_tc.cu - HIP build uses gdn_wmma_scan (q4_gdn_wmma.cu); CUDA TC path stripped.
#include "q4_gdn_tc.hpp"
namespace strata::q4lite {
bool gdn_tc_scan(float*, const float*, const float*, const float*, float*, int64_t, cudaStream_t,
                 const float*, const float*, float, float*, bool* norm_done) {
    if (norm_done) *norm_done = false;
    return false;
}
}  // namespace strata::q4lite
