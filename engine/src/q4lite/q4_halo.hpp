// src/q4lite/q4_halo.hpp - STRATA_HALO_Q4: integrated RDNA 3 / 3.5 UMA fast-decode switch of strata-q4-lite
// (Strix Halo gfx1151, 40 CUs; Radeon 780M / Phoenix / Hawk Point gfx1103, 12 CUs; Strix Point gfx1150).
//
//   STRATA_HALO_Q4=0                         force OFF (keeps the stock pre-Halo path unchanged)
//   STRATA_HALO_Q4=1                         fast form (Q8_1 v_dot4 decode, fused HC, 1-stream hipGraph)
//   STRATA_HALO_Q4_EXACT=1                   exact form (greedy output identical to switch off)
//   STRATA_HALO_Q4_<SUB>=0|1                 per-feature sub-switches (halo_q4_env_sub), only read while the master switch is on
//
// Default: ON (fast form) on integrated gfx1103 (Radeon 780M), OFF on other parts unless STRATA_HALO_Q4=1.
// Any unsupported card (discrete gfx1100, gfx1201, CUDA, non-integrated) refuses cleanly and runs the standard path.
#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

#include <cuda_runtime.h>   // HIP builds: the hip_compat shim of the same name
#if defined(STRATA_USE_HIP)
#include "strata/kernels/gfx_arch.hpp"
#endif
#include "strata/core/halo_env.hpp"

namespace strata::q4lite {

namespace halo_detail {
// a switch value: the rule shared with strata/core/halo_q4.hpp (halo_env.hpp)
inline bool truthy(const char* e) { return strata::core::halo_env_truthy(e); }

struct DevInfo {
    int st = 0;         // 0 unknown, 1 supported, 2 unsupported
    int mp_count = 0;   // multiProcessorCount (CUs on Linux ROCm, WGPs on Windows HIP)
    bool is_1103 = false;
    bool logged = false;
};

inline DevInfo& dev_info_locked(int dev) {
    static DevInfo info[64];
    DevInfo& d = info[dev];
    if (d.st == 0) {
#if defined(STRATA_USE_HIP)
        cudaDeviceProp p{};
        int integ = 0;
        const bool got = cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
                         cudaDeviceGetAttribute(&integ, cudaDevAttrIntegrated, dev) == cudaSuccess;
        (void) cudaGetLastError();
        const bool is_1151 = got && strata::kernels::gfx_arch_is_gfx1151(p.gcnArchName) &&
                             (p.multiProcessorCount == 20 || p.multiProcessorCount == 40) && integ == 1;
        const bool is_1103 = got && strata::kernels::gfx_arch_is(p.gcnArchName, "gfx1103") && integ == 1;
        const bool is_1150 = got && strata::kernels::gfx_arch_is(p.gcnArchName, "gfx1150") && integ == 1;
        const bool ok = is_1151 || is_1103 || is_1150;
        d.st = ok ? 1 : 2;
        d.mp_count = got ? p.multiProcessorCount : 0;
        d.is_1103 = is_1103;
#else
        d.st = 2;
#endif
    }
    return d;
}

// -2 unset (auto: default fast=2 on gfx1103, off on others), -1 explicit off, 1 exact, 2 fast
inline int env_mode_raw() {
    static const int m = [] {
        const char* e = std::getenv("STRATA_HALO_Q4");
        const char* ex = std::getenv("STRATA_HALO_Q4_EXACT");
        if (e != nullptr && e[0] != '\0') {
            if (!truthy(e)) return -1;
            return truthy(ex) ? 1 : 2;
        }
        if (ex != nullptr && ex[0] != '\0' && truthy(ex)) return 1;
        return -2;
    }();
    return m;
}

inline int resolve_mode(int dev) {
    const int raw = env_mode_raw();
    if (raw == -1) return 0;
    if (dev < 0 || dev >= 64) return 0;
    static std::mutex mu;
    std::lock_guard<std::mutex> lk(mu);
    DevInfo& d = dev_info_locked(dev);
    const int mode = (raw == -2) ? (d.is_1103 ? 2 : 0) : raw;
    if (mode == 0) return 0;
    if (!d.logged) {
        d.logged = true;
#if defined(STRATA_USE_HIP)
        cudaDeviceProp p{};
        int integ = 0;
        const bool got = cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
                         cudaDeviceGetAttribute(&integ, cudaDevAttrIntegrated, dev) == cudaSuccess;
        (void) cudaGetLastError();
        if (d.st == 1)
            std::fprintf(stderr, "q4lite: STRATA_HALO_Q4 on (%s form) for device %d (%s, %s, %d MPs, integrated)\n",
                         mode == 1 ? "exact" : "fast", dev, got ? p.name : "?", got ? p.gcnArchName : "?", d.mp_count);
        else
            std::fprintf(stderr, "q4lite: STRATA_HALO_Q4 refused for device %d (%s, %s, %d MPs, integrated %d): integrated gfx1103/gfx1150/gfx1151 only; the standard path runs\n",
                         dev, got ? p.name : "?", got ? p.gcnArchName : "?", d.mp_count, integ);
#else
        std::fprintf(stderr, "q4lite: STRATA_HALO_Q4 refused for device %d (a CUDA build): integrated gfx11 HIP only; the standard path runs\n", dev);
#endif
    }
    return d.st == 1 ? mode : 0;
}

inline bool card_ok(int dev) {
    if (dev < 0 || dev >= 64) return false;
    static std::mutex mu;
    std::lock_guard<std::mutex> lk(mu);
    return dev_info_locked(dev).st == 1;
}

inline int mp_count(int dev) {
    if (dev < 0 || dev >= 64) return 0;
    static std::mutex mu;
    std::lock_guard<std::mutex> lk(mu);
    return dev_info_locked(dev).mp_count;
}

inline bool is_gfx1103_dev(int dev) {
    if (dev < 0 || dev >= 64) return false;
    static std::mutex mu;
    std::lock_guard<std::mutex> lk(mu);
    return dev_info_locked(dev).is_1103;
}
}  // namespace halo_detail

/// 0 off, 1 the exact form, 2 the fast form - for device `dev`.
inline int halo_q4_mode(int dev) { return halo_detail::resolve_mode(dev); }
/// The same for the current device (cudaGetDevice).
inline int halo_q4_mode() {
    if (halo_detail::env_mode_raw() == -1) return 0;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return 0; }
    return halo_q4_mode(dev);
}
inline bool halo_q4_on(int dev) { return halo_q4_mode(dev) != 0; }
inline bool halo_q4_exact(int dev) { return halo_q4_mode(dev) == 1; }
inline bool halo_q4_fast(int dev) { return halo_q4_mode(dev) == 2; }
inline bool halo_q4_on() { return halo_q4_mode() != 0; }
inline bool halo_q4_exact() { return halo_q4_mode() == 1; }
inline bool halo_q4_fast() { return halo_q4_mode() == 2; }

inline int halo_q4_mp_count(int dev = -1) {
    if (dev < 0) {
        if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return 0; }
    }
    return halo_detail::mp_count(dev);
}
inline bool halo_q4_is_gfx1103(int dev = -1) {
    if (dev < 0) {
        if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    }
    return halo_detail::is_gfx1103_dev(dev);
}

/// A sub-switch of the Halo switch: `name` is the FULL variable name, a string literal ("STRATA_HALO_Q4_PACK"), so that tools/settings_register.py finds
/// the read by the `_env` in this function's name (REVIEW-STRIX M6).  Unset / empty: `dflt`; "0" / "false" / "off" / "no": false; anything else: true.
/// Read on every call (callers keep the result in a static).  Only meaningful while halo_q4_on(): callers must test the master switch first.
inline bool halo_q4_env_sub(const char* name, bool dflt) {
    const char* e = std::getenv(name);
    if (e == nullptr || e[0] == '\0') {
        // On 12-CU / 24 GiB gfx1103, default fast mode keeps all fast decode paths ON (Q8_1 v_dot4 MoE/dense/HC,
        // 1-stream hipGraph, batched mixers, BF16 GDN for S>=2) while keeping prefill exact (2-slice INT8 WMMA,
        // 1024-tok chunk) so teacher-forced prefill matches stock tf_golden and avoids +2.5 GiB chunk-4K scratch.
        // Every sub-switch remains explicitly overridable via its STRATA_HALO_Q4_<SUB> env var.
        if (dflt && name && halo_q4_is_gfx1103()) {
            if (std::strcmp(name, "STRATA_HALO_Q4_CHUNK4K") == 0 ||
                std::strcmp(name, "STRATA_HALO_Q4_HC_PF") == 0 ||
                std::strcmp(name, "STRATA_HALO_Q4_GDN_H16") == 0 ||
                std::strcmp(name, "STRATA_HALO_Q4_TWO_PASS") == 0 ||
                std::strcmp(name, "STRATA_HALO_Q4_BUCKET_MOE") == 0) {
                return false;
            }
        }
        return dflt;
    }
    return halo_detail::truthy(e);
}
/// The integer form of a sub-switch (unset / empty: `dflt`).
inline int halo_q4_env_sub_int(const char* name, int dflt) {
    const char* e = std::getenv(name);
    if (e == nullptr || e[0] == '\0') {
        if (name && std::strcmp(name, "STRATA_HALO_Q4_PF_I8_NS") == 0 && halo_q4_is_gfx1103()) return 2;
        return dflt;
    }
    return std::atoi(e);
}

}  // namespace strata::q4lite
