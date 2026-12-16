// engine/include/strata/kernels/pm/pm_calibrated_gfx1103.hpp
// Calibrated hardware efficiency parameters and Pareto-optimal crossover boundaries for Radeon 780M (gfx1103).
// Updated by the validate-and-update roofline sweep (zero heap allocation; all constexpr).
#pragma once

namespace strata::kernels::pm {

struct CalibratedGfx1103 {
    // Effective memory bandwidth fraction (vs 76.4 GB/s aligned GTT peak)
    static constexpr double kEtaBwDot4 = 0.88;     // Q8_1 v_dot4 with NT loads (<=56 VGPR)
    static constexpr double kEtaBwWmma16 = 0.80;   // WMMA BN=16
    static constexpr double kEtaBwWmma64 = 0.85;   // WMMA BN>=64
    static constexpr double kEtaBwBf16 = 0.84;     // BF16 router/vision GEMM

    // Effective compute throughput fraction (vs 40W PPT sustained peak)
    static constexpr double kEtaDot4Tile1 = 0.72;  // NT_tile=1..4 (<=56 VGPR, zero cliff)
    static constexpr double kEtaDot4Tile4 = 0.68;
    static constexpr double kEtaWmma16 = 0.50;
    static constexpr double kEtaWmma32 = 0.65;
    static constexpr double kEtaWmma64 = 0.75;
    static constexpr double kEtaWmma128 = 0.78;

    // Extra fixed overhead (seconds) for WMMA activation quant/split launch + sync
    static constexpr double kWmmaSplitOverheadS = 14.0e-6;
    static constexpr double kDispAqlS = 4.0e-6;

    // Model-derived regime boundaries (calibrated against gfx1103 verify & roofline sweeps):
    //   - Dense S8_K & S4_K..S6_K stay DRAM-bound on 1-pass v_dot4 (gy=1, NT_TILE=8) through N=8;
    //     at N>=9 dot4 launches >=2 Y-blocks (2x weight reads), so 1-slice WMMA takes over at N >= 9.
    //   - Routed MoE v_dot4 ceiling kMoeDot4MaxC=4 guarantees 1-pass <=60 VGPR dot4 (zero 2nd-pass weight
    //     re-reads); c>=5 switches to 1-pass 64x16 WMMA.
    //   - Non-temporal weight loads (NT_LOAD) disabled on non-64B-aligned S_K superblocks (58..262 B):
    //     adjacent superblocks & 6B headers share L0/GL2 cache lines across lanes/waves on unified DDR5.
    static constexpr int kDenseS8WmmaMinN = 9;
    static constexpr int kDenseSkWmmaMinN = 9;
    static constexpr int kMoeDot4MaxC = 4;
    static constexpr int kNtLoadMaxN = 0;
    static constexpr double kHybridTailWasteThr = 0.15;
};

}  // namespace strata::kernels::pm
