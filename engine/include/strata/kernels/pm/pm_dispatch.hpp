// engine/include/strata/kernels/pm/pm_dispatch.hpp
// Performance-model-driven dispatch registry (zero heap allocation, O(1) Pareto evaluation).
// Replaces ad-hoc scattered N-threshold branch forests across dense GEMV/WMMA, MoE, and router paths.
// Supports STRATA_PM_FORCE_<OP> env overrides for A/B sweeps and honors legacy STRATA_Q4_WMMA_MIN_N when set.
#pragma once

#include "pm_cost_model.hpp"
#include <cstdlib>
#include <cstring>

namespace strata::kernels::pm {

// ---- Dense quantized GEMM/GEMV Pareto config IDs ----
enum class DenseConfigId : uint8_t {
    Dot4Nt1 = 0,     // NT_tile=1, NT streaming loads (N=1)
    Dot4Nt2 = 1,     // NT_tile=2, NT streaming loads (N=2)
    Dot4Nt4 = 2,     // NT_tile=4 strip-mined (N=3..24, <=56 VGPR, NT loads for N<=8)
    Wmma64x16 = 3,   // 64x16 low-VGPR WMMA (<=128 VGPR, <=32 KiB LDS)
    Wmma64x32 = 4,   // 64x32 low-VGPR WMMA (<=128 VGPR, <=32 KiB LDS)
    Wmma64x64 = 5,   // 64x64 low-VGPR WMMA (<=128 VGPR, <=32 KiB LDS)
    Wmma64x128 = 6,  // 64x128 LDS-shared WMMA (<=128 VGPR, <=32 KiB LDS)
};

inline constexpr KernelConfigDesc kDensePareto[] = {
    {static_cast<uint8_t>(DenseConfigId::Dot4Nt1),    KernelFamily::DenseGemvDot4, 4,   1, 256, 128,  40,    0, 1, true,  false},
    {static_cast<uint8_t>(DenseConfigId::Dot4Nt2),    KernelFamily::DenseGemvDot4, 4,   2, 256, 128,  46,    0, 1, true,  false},
    {static_cast<uint8_t>(DenseConfigId::Dot4Nt4),    KernelFamily::DenseGemvDot4, 4,   4, 256, 128,  54,     0, 1, false, false},
    {static_cast<uint8_t>(DenseConfigId::Wmma64x16),  KernelFamily::DenseWmma,    64,  16,  64, 128, 112, 10880, 1, false, true},
    {static_cast<uint8_t>(DenseConfigId::Wmma64x32),  KernelFamily::DenseWmma,    64,  32,  64, 128, 120, 13056, 1, false, true},
    {static_cast<uint8_t>(DenseConfigId::Wmma64x64),  KernelFamily::DenseWmma,    64,  64,  64, 256, 118, 17408, 1, false, true},
    {static_cast<uint8_t>(DenseConfigId::Wmma64x128), KernelFamily::DenseWmma,    64, 128,  64, 256, 116, 26112, 1, false, true},
};

struct DenseDispatchPlan {
    DenseConfigId main_cfg;
    int wmma_bulk_n;      // tokens handled by WMMA (0 if all dot4)
    int tail_dot4_n;      // residual non-pow2 tail handled by dot4 (0 if none)
    int split_k;          // split-K factor for low-row-count dense WMMA
    bool use_nt_loads;    // true when N <= 8 for streaming weight GL2 bypass (#8 A2)
};

// Respect explicit user STRATA_Q4_WMMA_MIN_N override when set; otherwise use model-calibrated crossover.
inline int env_wmma_min_n_override() {
    static const int v = [] {
        if (const char* e = std::getenv("STRATA_Q4_WMMA_MIN_N")) {
            const int n = std::atoi(e);
            if (n >= 2 && n <= 128) return n;
        }
        return -1; // unset -> use quantitative performance model
    }();
    return v;
}

inline int env_pm_force_dense() {
    static const int v = [] {
        if (const char* e = std::getenv("STRATA_PM_FORCE_DENSE")) {
            if (std::strcmp(e, "dot4") == 0) return 0;
            if (std::strcmp(e, "wmma16") == 0) return 3;
            if (std::strcmp(e, "wmma32") == 0) return 4;
            if (std::strcmp(e, "wmma64") == 0) return 5;
            if (std::strcmp(e, "wmma128") == 0) return 6;
        }
        return -1;
    }();
    return v;
}

inline DenseDispatchPlan select_dense_plan(int rows, int K, int N, int code, int slices, bool allow_wmma, bool graph_aql = true) {
    DenseDispatchPlan plan{};
    plan.use_nt_loads = (N <= CalibratedGfx1103::kNtLoadMaxN);
    plan.split_k = 1;

    auto pick_dot4 = [&](int n) -> DenseConfigId {
        if (n <= 1) return DenseConfigId::Dot4Nt1;
        if (n == 2) return DenseConfigId::Dot4Nt2;
        return DenseConfigId::Dot4Nt4;
    };

    const int forced = env_pm_force_dense();
    if (forced == 0 || !allow_wmma || N <= 1 || rows < 16) {
        plan.main_cfg = pick_dot4(N);
        plan.wmma_bulk_n = 0;
        plan.tail_dot4_n = N;
        return plan;
    }
    if (forced >= 3) {
        plan.main_cfg = static_cast<DenseConfigId>(forced);
        plan.wmma_bulk_n = N;
        plan.tail_dot4_n = 0;
        return plan;
    }

    // Honor explicit legacy STRATA_Q4_WMMA_MIN_N env var if the user set it; otherwise evaluate the cost model.
    const int user_min = env_wmma_min_n_override();
    const int model_min = (code == 8 || code == kCodeS8KT16) ? CalibratedGfx1103::kDenseS8WmmaMinN : CalibratedGfx1103::kDenseSkWmmaMinN;
    const int eff_min = (user_min > 0) ? user_min : model_min;

    if (N < eff_min) {
        plan.main_cfg = pick_dot4(N);
        plan.wmma_bulk_n = 0;
        plan.tail_dot4_n = N;
        return plan;
    }

    // Evaluate all valid WMMA Pareto configs via analytical cost model
    const GemmShape shape{rows, K, N, code, slices > 0 ? slices : 1, graph_aql};
    DenseConfigId best_id = pick_dot4(N);
    double best_t = (user_min > 0) ? 1e9 : predict_gemm_time_s(shape, kDensePareto[static_cast<int>(best_id)]);

    // Pick best WMMA tile among {64x16, 64x32, 64x64, 64x128}
    for (int i = 3; i <= 6; ++i) {
        const auto& cfg = kDensePareto[i];
        // Avoid wide N tiles on small N where padding dominates unless N approaches tile width
        if (cfg.bn == 128 && N < 48) continue;
        if (cfg.bn == 64 && N < 24) continue;
        if (cfg.bn == 32 && N < 17) continue;
        const double t = predict_gemm_time_s(shape, cfg);
        if (t < best_t) {
            best_t = t;
            best_id = static_cast<DenseConfigId>(cfg.id);
        }
    }

    if (static_cast<int>(best_id) < 3) {
        plan.main_cfg = best_id;
        plan.wmma_bulk_n = 0;
        plan.tail_dot4_n = N;
        return plan;
    }

    plan.main_cfg = best_id;
    plan.wmma_bulk_n = N;
    plan.tail_dot4_n = 0;

    // Hybrid WMMA bulk + dot4 tail for non-power-of-2 N: evaluate across ALL candidate WMMA tiles
    // (64*k + rem / 128*k + rem for rem in 1..8) so e.g. N=129 picks 64x128(128)+dot4(1) and N=193 picks 64x64(192)+dot4(1)
    // instead of committing to a padded narrower WMMA tile.
    if (code == 8 || code == kCodeS8KT16 || code == 6 || code == 5 || code == 4) {
        double best_hyb_t = best_t * 0.98;
        for (int i = 3; i <= 6; ++i) {
            const auto& cfg = kDensePareto[i];
            const int bn = cfg.bn;
            if (N <= bn) continue;
            const int rem = N % bn;
            if (rem < 1 || rem > 8) continue;
            const int bulk = N - rem;
            const double pad_waste = static_cast<double>(bn - rem) / static_cast<double>(N);
            if (!(pad_waste > CalibratedGfx1103::kHybridTailWasteThr || (bn >= 64 && rem <= 8 && N <= 512))) continue;
            const double t_hybrid =
                predict_gemm_time_s(GemmShape{rows, K, bulk, code, shape.slices, graph_aql}, cfg) +
                predict_gemm_time_s(GemmShape{rows, K, rem, code, 1, graph_aql}, kDensePareto[static_cast<int>(pick_dot4(rem))]);
            if (t_hybrid < best_hyb_t) {
                best_hyb_t = t_hybrid;
                plan.main_cfg = static_cast<DenseConfigId>(cfg.id);
                plan.wmma_bulk_n = bulk;
                plan.tail_dot4_n = rem;
            }
        }
    }

    // Split-K for low-row-count dense matrices (e.g. QKV/K/V 512 rows, HC down 256 rows) to saturate 12 CUs
    const int tile_n = kDensePareto[static_cast<int>(plan.main_cfg)].bn;
    const int m_blocks = ceil_div(rows, 64);
    const int n_blocks = ceil_div(plan.wmma_bulk_n, tile_n);
    const int base_ctas = m_blocks * n_blocks;
    const int nsb = K / 256;
    if (base_ctas < 24 && nsb >= 4) {
        int sk = 24 / (base_ctas > 0 ? base_ctas : 1);
        if (sk > 4) sk = 4;
        if (sk > nsb / 2) sk = nsb / 2;
        while (sk > 1 && (nsb % sk) != 0) --sk;
        if (sk >= 2) plan.split_k = sk;
    }
    return plan;
}

// ---- Routed MoE bucket thresholds (model-driven, replaces hardcoded c<=4 cutoff) ----
enum class MoeBucketId : uint8_t {
    Dot4Small = 0,   // c in [1, kMoeDot4MaxC] -> unified strip-mined v_dot4 (1 kernel per codec!)
    Wmma16 = 1,      // c in [9, 16]  -> 64x16 WMMA
    Wmma32 = 2,      // c in [17, 32] -> 64x32 WMMA
    Wmma64 = 3,      // c in [33, 64] -> 64x64 WMMA
    Wmma128 = 4,     // c >= 65       -> 64x128 WMMA
};

inline int moe_dot4_max_c() {
    static const int v = [] {
        if (const char* e = std::getenv("STRATA_PM_MOE_DOT4_MAX_C")) {
            const int c = std::atoi(e);
            if (c >= 0 && c <= 16) return c;
        }
        return CalibratedGfx1103::kMoeDot4MaxC; // 8 (eliminates 2..3.2x BN=16 padding waste for c=5..8)
    }();
    return v;
}

constexpr int moe_bucket_for_count(int c, int dot4_max = CalibratedGfx1103::kMoeDot4MaxC) {
    if (c <= 0) return -1;
    if (c <= dot4_max) return static_cast<int>(MoeBucketId::Dot4Small);
    if (c <= 16) return static_cast<int>(MoeBucketId::Wmma16);
    if (c <= 32) return static_cast<int>(MoeBucketId::Wmma32);
    if (c <= 64) return static_cast<int>(MoeBucketId::Wmma64);
    return static_cast<int>(MoeBucketId::Wmma128);
}

// ---- Router BF16 GEMV vs WMMA crossover ----
inline bool select_router_wmma(int E, int D, int N) {
    if (E != 256 || D < 256 || (D & 255) != 0 || N < 16) return false;
    static const int force = [] {
        if (const char* e = std::getenv("STRATA_PM_FORCE_ROUTER")) {
            if (std::strcmp(e, "gemv") == 0) return 0;
            if (std::strcmp(e, "wmma") == 0) return 1;
        }
        return -1;
    }();
    if (force >= 0) return force == 1;
    // BF16 weights [256, 2048] = 1 MiB (fits in 2 MiB GL2!). WMMA 64x16 beats scalar BF16 GEMV once N >= 16.
    return N >= 16;
}

}  // namespace strata::kernels::pm
