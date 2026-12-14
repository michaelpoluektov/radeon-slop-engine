// include/q4/runtime_config.hpp - Consolidated, read-once runtime configuration for qwen4-engine.
//
// Preserves all existing STRATA_* / STRATA_HALO_Q4_* environment variable names and defaults
// while replacing scattered per-site std::getenv() parsers across engine TUs with one struct.
#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "strata/core/halo_env.hpp"

namespace strata::q4lite {

struct Q4RuntimeConfig {
    // Env parsing helpers (tristate: -1 unset/empty, 0 falsy, 1 truthy)
    static inline int env_tri(const char* name) {
        const char* e = std::getenv(name);
        if (!e || !e[0]) return -1;
        return strata::core::halo_env_truthy(e) ? 1 : 0;
    }
    static inline bool env_bool(const char* name, bool dflt) {
        const int t = env_tri(name);
        return t < 0 ? dflt : (t == 1);
    }
    static inline int env_int(const char* name, int dflt) {
        const char* e = std::getenv(name);
        return (e && e[0]) ? std::atoi(e) : dflt;
    }
    static inline bool env_present(const char* name) {
        return std::getenv(name) != nullptr;
    }

    // Precision / exactness guards
    bool exact = false;          // STRATA_EXACT || STRATA_Q4_ARCH_EXACT

    // Graph / stream / fusion execution controls
    int graphs_env = -1;         // STRATA_Q4_GRAPH (-1 = auto: halo_graph on HIP, true on CUDA)
    bool batch_graph = true;     // STRATA_Q4_BATCH_GRAPH (default ON)
    bool one_stream = false;     // STRATA_Q4_ONE_STREAM
    bool no_fuse = false;        // STRATA_Q4_NOFUSE
    bool d_mi = true;            // STRATA_Q4_D_MI (fused moe_merge + hc_inject)
    bool d_ple = true;           // STRATA_Q4_D_PLE (async PLE gather overlap)
    bool attn_eager = false;     // STRATA_Q4_ATTN_EAGER
    bool scratch_alias = true;   // STRATA_Q4_SCRATCH_ALIAS
    bool timing = false;         // STRATA_Q4_TIMING

    // Prefill INT8 WMMA & mixer paths
    int pf_i8_all = -1;          // STRATA_Q4_PF_I8 (-1 = auto by GPU arch)
    int pf_i8_moe = -1;          // STRATA_Q4_PF_I8_MOE (-1 = inherit pf_i8_all)
    int pf_i8_dense = -1;        // STRATA_Q4_PF_I8_DENSE (-1 = inherit pf_i8_all)
    bool pf_i8_trunk = true;     // STRATA_Q4_PF_I8_TRUNK
    bool pf_gdn_tc = true;       // STRATA_Q4_PF_GDN_TC
    bool pf_attn_wmma = true;    // STRATA_Q4_PF_ATTN_WMMA
    bool score_wmma = true;      // STRATA_Q4_SCORE_WMMA
    bool verify_union = true;    // STRATA_Q4_VERIFY_UNION
    bool verify_wmma = true;     // STRATA_Q4_VERIFY_WMMA
    bool moe_compact = true;     // STRATA_Q4_MOE_COMPACT
    bool dir_wire = true;        // STRATA_Q4_DIR_WIRE
    bool pf_i8_128 = true;       // STRATA_Q4_PF_I8_128

    // Halo sub-switches (evaluated when halo_q4_on() is active)
    bool halo_graph = true;      // STRATA_HALO_Q4_GRAPH
    bool halo_attn_graph = true; // STRATA_HALO_Q4_ATTN_GRAPH
    bool halo_hc_pf = true;      // STRATA_HALO_Q4_HC_PF
    bool halo_hc_bf16 = true;    // STRATA_HALO_Q4_HC_BF16
    bool halo_moe_v3 = true;     // STRATA_HALO_Q4_MOE_V3
    bool halo_gdn_h16 = true;    // STRATA_HALO_Q4_GDN_H16
    bool halo_bucket_moe = true; // STRATA_HALO_Q4_BUCKET_MOE
    int halo_pf_i8_ns = 1;       // STRATA_HALO_Q4_PF_I8_NS

    static const Q4RuntimeConfig& get() {
        static const Q4RuntimeConfig cfg = load_from_env();
        return cfg;
    }

    static Q4RuntimeConfig load_from_env() {
        Q4RuntimeConfig c;
        c.exact = (env_tri("STRATA_EXACT") == 1) || (env_tri("STRATA_Q4_ARCH_EXACT") == 1);
        c.graphs_env = env_tri("STRATA_Q4_GRAPH");
        c.batch_graph = env_bool("STRATA_Q4_BATCH_GRAPH", true);
        c.one_stream = env_present("STRATA_Q4_ONE_STREAM");
        c.no_fuse = env_present("STRATA_Q4_NOFUSE");
        c.d_mi = env_bool("STRATA_Q4_D_MI", true);
        c.d_ple = env_bool("STRATA_Q4_D_PLE", true);
        c.attn_eager = env_present("STRATA_Q4_ATTN_EAGER");
        c.scratch_alias = (env_tri("STRATA_Q4_SCRATCH_ALIAS_EXACT") == 1) || env_bool("STRATA_Q4_SCRATCH_ALIAS", true);
        c.timing = env_present("STRATA_Q4_TIMING");

        c.pf_i8_all = env_int("STRATA_Q4_PF_I8", -1);
        c.pf_i8_moe = env_int("STRATA_Q4_PF_I8_MOE", -1);
        c.pf_i8_dense = env_int("STRATA_Q4_PF_I8_DENSE", -1);
        c.pf_i8_trunk = env_int("STRATA_Q4_PF_I8_TRUNK", 1) != 0;
        c.pf_gdn_tc = env_int("STRATA_Q4_PF_GDN_TC", 1) != 0;
        c.pf_attn_wmma = env_bool("STRATA_Q4_PF_ATTN_WMMA", true);
        c.score_wmma = env_bool("STRATA_Q4_SCORE_WMMA", true);
        c.verify_union = env_bool("STRATA_Q4_VERIFY_UNION", true);
        c.verify_wmma = env_bool("STRATA_Q4_VERIFY_WMMA", true);
        c.moe_compact = env_bool("STRATA_Q4_MOE_COMPACT", true);
        c.dir_wire = env_bool("STRATA_Q4_DIR_WIRE", true);
        c.pf_i8_128 = env_bool("STRATA_Q4_PF_I8_128", true);

        c.halo_graph = env_bool("STRATA_HALO_Q4_GRAPH", true);
        c.halo_attn_graph = env_bool("STRATA_HALO_Q4_ATTN_GRAPH", true);
        c.halo_hc_pf = env_bool("STRATA_HALO_Q4_HC_PF", true);
        c.halo_hc_bf16 = env_bool("STRATA_HALO_Q4_HC_BF16", true);
        c.halo_moe_v3 = env_bool("STRATA_HALO_Q4_MOE_V3", true);
        c.halo_gdn_h16 = env_bool("STRATA_HALO_Q4_GDN_H16", true);
        c.halo_bucket_moe = env_bool("STRATA_HALO_Q4_BUCKET_MOE", true);
        c.halo_pf_i8_ns = env_int("STRATA_HALO_Q4_PF_I8_NS", 1);
        return c;
    }

    static void log_overrides_once() {
        static bool logged = false;
        if (logged) return;
        logged = true;
        const Q4RuntimeConfig& c = get();
        if (c.exact || c.graphs_env >= 0 || !c.batch_graph || c.one_stream || c.no_fuse || !c.d_mi || !c.d_ple ||
            c.attn_eager || !c.scratch_alias || c.pf_i8_all >= 0 || !c.pf_gdn_tc || !c.pf_attn_wmma ||
            !c.halo_hc_pf || !c.halo_hc_bf16 || !c.halo_moe_v3 || !c.halo_gdn_h16 || !c.halo_bucket_moe ||
            c.halo_pf_i8_ns != 1) {
            std::fprintf(stderr,
                         "q4lite: config overrides exact=%d graphs_env=%d batch_graph=%d one_stream=%d no_fuse=%d "
                         "d_mi=%d d_ple=%d attn_eager=%d pf_i8=%d gdn_tc=%d attn_wmma=%d hc_pf=%d hc_bf16=%d "
                         "moe_v3=%d gdn_h16=%d bucket_moe=%d i8_ns=%d\n",
                         int(c.exact), c.graphs_env, int(c.batch_graph), int(c.one_stream), int(c.no_fuse),
                         int(c.d_mi), int(c.d_ple), int(c.attn_eager), c.pf_i8_all, int(c.pf_gdn_tc),
                         int(c.pf_attn_wmma), int(c.halo_hc_pf), int(c.halo_hc_bf16), int(c.halo_moe_v3),
                         int(c.halo_gdn_h16), int(c.halo_bucket_moe), c.halo_pf_i8_ns);
        }
    }
};

}  // namespace strata::q4lite
