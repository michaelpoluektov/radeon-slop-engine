// src/q4lite/q4_gdn_halo.cuh - Compatibility bridge to unified strata/kernels/pm/gdn_engine.cuh (P5).
// All GDN recurrence, RecoverSSM cached-u verify/commit, and fused-prep WMMA scan kernels live in
// engine/include/strata/kernels/pm/gdn_engine.cuh.
#pragma once

#include "strata/kernels/pm/gdn_engine.cuh"

namespace strata::q4lite::halo_gdn {

inline constexpr int kS = strata::kernels::pm::GdnArchSpec::kStateDim;
inline constexpr int kRG = strata::kernels::pm::GdnArchSpec::kRG;
inline constexpr int kRPG = strata::kernels::pm::GdnArchSpec::kRPG;
inline constexpr int kMaxBatch = strata::kernels::pm::GdnArchSpec::kMaxBatch;
inline constexpr int kGwCk = strata::kernels::pm::GdnArchSpec::kWmmaChunk;

using BatchPtrs = strata::kernels::pm::GdnBatchPtrs;

}  // namespace strata::q4lite::halo_gdn
