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

    // Model-derived regime boundaries (calibrated against #61 29-point roofline sweep on gfx1103):
    //   - Dense S8_K stays DRAM-bound on strip-mined Q8_1 v_dot4 (NT_tile=4, <=56 VGPR) up to N=16;
    //     at N>=17 dot4 launches >=3 Y-blocks (weight re-reads), so 1-slice WMMA takes over at N >= 17.
    //   - Dense S4_K..S6_K (0.52..0.77 B/w) crosses over to 1-slice WMMA at N >= 16.
    //   - Routed MoE v_dot4 ceiling raised from c<=4 to c<=8 (eliminating 2..3.2x BN=16 WMMA padding waste).
    //   - Hybrid WMMA + v_dot4 tail evaluates all candidate WMMA BN tiles when non-pow2 remainder is in 1..8.
    static constexpr int kDenseS8WmmaMinN = 17;
    static constexpr int kDenseSkWmmaMinN = 16;
    static constexpr int kMoeDot4MaxC = 8;
    static constexpr int kNtLoadMaxN = 8;          // Use RDNA3 SLC non-temporal weight loads for N <= 8 (#8 A2)
    static constexpr double kHybridTailWasteThr = 0.15;
};

}  // namespace strata::kernels::pm
