// engine/include/strata/kernels/pm/pm_cost_model.hpp
// Quantitative gfx1103 hardware performance model (pure constexpr, zero dynamic memory allocation).
// Evaluates T(op, shape, cfg) = (1 / eta_wave) * max(T_mem, T_cmp) + T_red + T_disp.
#pragma once

#include "arch_gfx1103.cuh"
#include "codec_traits.cuh"
#include "pm_calibrated_gfx1103.hpp"
#include <cstdint>

namespace strata::kernels::pm {

enum class KernelFamily : uint8_t {
    DenseGemvDot4 = 0,
    DenseWmma = 1,
    MoeDot4 = 2,
    MoeWmma = 3,
    RouterGemv = 4,
    RouterWmma = 5,
    VisionWmma = 6,
};

struct GemmShape {
    int rows;       // M_out (weight rows)
    int K;          // reduction dim
    int N;          // batch / token count (or expert token count c)
    int code;       // S_K code (1,3..8) or 0 for BF16
    int slices;     // 1 = 1-slice I8 WMMA, 2 = 2-slice I8 WMMA (exact)
    bool graph_aql; // true = AQL graph dispatch (~4us), false = eager (~10us)
};

struct KernelConfigDesc {
    uint8_t id;
    KernelFamily family;
    int bm;          // weight-row tile (or rows/CTA)
    int bn;          // token tile (NT_tile for dot4; 16/32/64/128 for WMMA)
    int bk;          // K step per iteration
    int threads;
    int est_vgpr;    // static/HSACO-audited VGPR count
    int est_lds;     // static LDS bytes
    int split_k;     // 1 = no split-K, >1 = split-K factor
    bool use_nt;     // RDNA3 non-temporal weight loads
    bool is_wmma;
};

constexpr double cmax(double a, double b) { return a > b ? a : b; }
constexpr int ceil_div(int a, int b) { return (a + b - 1) / b; }

constexpr double predict_gemm_time_s(const GemmShape& s, const KernelConfigDesc& c) {
    if (s.rows <= 0 || s.K <= 0 || s.N <= 0 || c.bm <= 0 || c.bn <= 0) return 1e9;

    const double bpw = codec_bpw_rt(s.code);
    const double w_bytes = static_cast<double>(s.rows) * static_cast<double>(s.K) * bpw;
    const double act_in_b = static_cast<double>(s.N) * static_cast<double>(s.K) * (c.is_wmma ? 1.0625 * s.slices : 1.125);
    const double act_out_b = static_cast<double>(s.N) * static_cast<double>(s.rows) * 4.0;
    // Grid CTA count & wave quantization efficiency on 12 CUs.
    // Non-WMMA dense dot4 launches ceil(N / 8) Y-blocks (pm_gemv_moe.cu:375), re-reading weights per 8-token
    // slice with partial GL2 reuse on subsequent passes (small matrices fitting in 2 MiB GL2 stay mostly warm).
    const int n_tiles_m = ceil_div(s.rows, c.bm);
    const int n_tiles_n = c.is_wmma ? ceil_div(s.N, c.bn)
                                    : ((c.family == KernelFamily::DenseGemvDot4) ? ceil_div(s.N, 8) : 1);
    const bool fits_l2 = (w_bytes <= static_cast<double>(Gfx1103::kL2Bytes) * 0.75);
    const double w_reread = (c.family == KernelFamily::DenseGemvDot4 && n_tiles_n > 1)
                                ? (1.0 + static_cast<double>(n_tiles_n - 1) * (fits_l2 ? 0.15 : 0.65))
                                : 1.0;
    const double q_dram = w_bytes * w_reread + act_in_b + act_out_b;
    const int total_ctas = n_tiles_m * n_tiles_n * c.split_k;

    const int w_simd = Gfx1103::waves_per_simd(c.est_vgpr);
    const int ctas_cu = Gfx1103::ctas_per_cu(c.est_vgpr, c.est_lds, c.threads);
    // Tail wave quantization across 12 CUs: CTAs dispatch in CU-wide rounds (not requiring max ctas_cu resident).
    const int cu_rounds = ceil_div(total_ctas, Gfx1103::kCuCount);
    const double eta_wave = static_cast<double>(total_ctas) / static_cast<double>(cu_rounds * Gfx1103::kCuCount);

    // Occupancy latency-hiding factor (bounded by both static residency and launched CTAs/CU)
    const double w_sat = c.is_wmma ? 6.0 : 8.0;
    const int eff_ctas_cu = (cu_rounds < ctas_cu) ? cu_rounds : ctas_cu;
    const double active_w_simd = static_cast<double>(eff_ctas_cu * (c.threads / 32)) * 0.5;
    const double occ_factor = active_w_simd >= w_sat ? 1.0 : (0.55 + 0.45 * (active_w_simd / w_sat));
    (void) w_simd;

    // Effective bandwidth (L2 warmth bonus when weights fit in 2 MiB GL2)
    const double bw_base = (w_bytes <= static_cast<double>(Gfx1103::kL2Bytes) * 0.75)
                               ? (Gfx1103::kBwGttGbs * 1.15)
                               : Gfx1103::kBwGttGbs;
    const double eta_bw = c.is_wmma
                              ? (c.bn >= 64 ? CalibratedGfx1103::kEtaBwWmma64 : CalibratedGfx1103::kEtaBwWmma16)
                              : CalibratedGfx1103::kEtaBwDot4;
    const double bw_eff = bw_base * 1e9 * eta_bw * occ_factor;
    const double t_mem = q_dram / bw_eff;

    // Compute time with tile padding waste and slice multiplier
    const int n_eff = c.is_wmma ? (ceil_div(s.N, c.bn) * c.bn) : s.N;
    const int m_eff = ceil_div(s.rows, c.bm) * c.bm;
    const double slice_mul = c.is_wmma ? static_cast<double>(s.slices > 0 ? s.slices : 1) : 1.0;
    const double ops = 2.0 * static_cast<double>(m_eff) * static_cast<double>(n_eff) * static_cast<double>(s.K) * slice_mul;

    double r_unit = 0.0;
    if (c.is_wmma) {
        const double eta_w = c.bn >= 128 ? CalibratedGfx1103::kEtaWmma128
                           : c.bn >= 64  ? CalibratedGfx1103::kEtaWmma64
                           : c.bn >= 32  ? CalibratedGfx1103::kEtaWmma32
                                         : CalibratedGfx1103::kEtaWmma16;
        const double peak = (s.code == 0) ? Gfx1103::kWmmaFp16TflopsPpt : Gfx1103::kWmmaI8TopsPpt;
        r_unit = peak * 1e12 * eta_w * occ_factor;
    } else {
        const double eta_d = (c.bn <= 1) ? CalibratedGfx1103::kEtaDot4Tile1 : CalibratedGfx1103::kEtaDot4Tile4;
        // Penalize any GEMV config that exceeds the 64-VGPR RDNA3 scheduler cliff
        const double cliff = (c.est_vgpr > Gfx1103::kVgprCliff) ? 0.65 : 1.0;
        r_unit = Gfx1103::kDot4TopsPpt * 1e12 * eta_d * cliff * occ_factor;
    }
    const double t_cmp = ops / r_unit;

    // Split-K reduction + activation quantization/dispatch overhead
    const double t_disp = s.graph_aql ? (Gfx1103::kDispAqlUs * 1e-6) : (Gfx1103::kDispEagerUs * 1e-6);
    const double t_red = (c.split_k > 1)
                             ? (2.0 * static_cast<double>(c.split_k) * act_out_b / (Gfx1103::kBwCopyGbs * 1e9) + t_disp)
                             : 0.0;
    const double t_prep = c.is_wmma ? CalibratedGfx1103::kWmmaSplitOverheadS : 0.0;

    return (cmax(t_mem, t_cmp) / eta_wave) + t_red + t_prep + t_disp;
}

}  // namespace strata::kernels::pm
