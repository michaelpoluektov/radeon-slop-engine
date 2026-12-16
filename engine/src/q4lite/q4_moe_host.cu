// src/q4lite/q4_moe_host.cu - Host orchestration, routing/bucketing kernels, StaticPool workspace
// management, and performance-model-driven dense/MoE dispatch (P1 + P2 + P3).
//
// Kernel shards compile in parallel:
//   - pm_wmma_lowbit.cu  (S1.5, S3_K, S2_E8P WMMA)
//   - pm_wmma_midbit.cu  (S4_K, S5_K, S6_K WMMA)
//   - pm_wmma_s8_bf16.cu (S8_K WMMA + split_act_i8 / fwht_split / sum_z / swiglu)
//   - pm_gemv_moe.cu     (unified MoE v_dot4 c<=8, dense dot4 crossover/tails, decode/grouped MoE)
#include "q4_moe.hpp"
#include "q4_moe_internal.cuh"
#include "q4_opt_layout.hpp"
#include "q4_halo.hpp"
#include "q4_prefill.hpp"
#include "q4/kfd_replay.hpp"
#include "q4/mem_pool.hpp"
#include "q4/runtime_config.hpp"

#include "strata/kernels/pm/codec_traits.cuh"
#include "strata/kernels/pm/pm_dispatch.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>

namespace strata::q4lite::gpu {

namespace pm = strata::kernels::pm;

namespace {

constexpr unsigned kFull = 0xFFFFFFFFu;
constexpr int kGNT = 8;

// ------------------------------------------------------------------------------------------------
// StaticPool::Scratch helpers (zero post-seal dynamic allocations)
// ------------------------------------------------------------------------------------------------
constexpr size_t moe_align256(size_t n) noexcept { return (n + 255u) & ~size_t(255u); }

inline void* moe_scratch_alloc(size_t bytes, const char* tag, bool& from_pool) {
    from_pool = false;
    if (bytes == 0) return nullptr;
    if (global_pool().active()) {
        if (global_pool().sealed()) {
            std::fprintf(stderr, "q4_moe: refusing post-seal scratch alloc (%s, %zu B)\n", tag, bytes);
            return nullptr;
        }
        std::string err;
        void* p = global_pool().alloc(ArenaKind::Scratch, bytes, 256, tag, err);
        if (!p) {
            std::fprintf(stderr, "q4_moe: %s\n", err.c_str());
            return nullptr;
        }
        from_pool = true;
        return p;
    }
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
    return p;
}

inline void moe_scratch_free(void* p, bool from_pool) {
    if (!p) return;
    if (from_pool) {
        if (global_pool().active()) global_pool().free_slice(ArenaKind::Scratch, p);
    } else {
        cudaFree(p);
    }
}

inline bool moe_default_need_x2() {
    int dev = 0;
    cudaGetDevice(&dev);
    const int halo_m = halo_q4_mode(dev);
    const int halo_ns = Q4RuntimeConfig::get().halo_pf_i8_ns;
    return !(halo_m == 2 && halo_ns == 1);
}

inline size_t moe_default_part_floats() {
    int dev = 0;
    cudaGetDevice(&dev);
    if (halo_q4_is_gfx1103(dev)) return 512ULL << 10;
    if (halo_q4_mode(dev) == 2) return 1536ULL << 10;
    return 4ULL << 20;
}

static bool dense_slot0_ready();

inline bool group_alloc_act(GroupWork& w, size_t elems, bool fp16, bool want_mid, bool need_xl = true) {
    const size_t cap = std::max(elems, w.x_cap);
    const size_t elem_bytes = fp16 ? 2u : 1u;
    const bool alloc_xl = fp16 || need_xl;
    const size_t slice_bytes = moe_align256(cap * elem_bytes);
    const size_t mid_bytes = (fp16 && want_mid) ? slice_bytes : 0u;
    const size_t xs_bytes = moe_align256((cap / 64) * sizeof(float));
    const size_t n_slices = alloc_xl ? 2u : 1u;
    const size_t total = slice_bytes * n_slices + mid_bytes + xs_bytes;

    if (w.act_slab && elems <= w.x_cap && elems * elem_bytes <= w.x_bytes && (!alloc_xl || w.xl != nullptr) && (!want_mid || w.xm != nullptr)) {
        return true;
    }
    if (global_pool().active() && global_pool().sealed()) {
        std::fprintf(stderr, "q4_moe: GroupWork act scratch undersized after pool.seal() (need %zu elems, have %zu)\n", elems, w.x_cap);
        return false;
    }
    if (w.act_owned) moe_scratch_free(w.act_slab, w.act_from_pool);
    w.act_slab = nullptr; w.act_from_pool = false; w.act_owned = true;
    w.xh = w.xl = w.xm = nullptr; w.xs = nullptr; w.x_cap = 0; w.x_bytes = 0;

    bool fp = false;
    uint8_t* base = static_cast<uint8_t*>(moe_scratch_alloc(total, "moe_group_act", fp));
    if (!base) return false;
    w.act_slab = base; w.act_from_pool = fp; w.act_owned = true;
    w.xh = reinterpret_cast<__half*>(base);
    w.xl = alloc_xl ? reinterpret_cast<__half*>(base + slice_bytes) : nullptr;
    w.xm = (mid_bytes > 0) ? reinterpret_cast<__half*>(base + slice_bytes * 2u) : nullptr;
    w.xs = reinterpret_cast<float*>(base + slice_bytes * n_slices + mid_bytes);
    w.x_cap = cap;
    w.x_bytes = slice_bytes;
    return true;
}

// ------------------------------------------------------------------------------------------------
// Static device LUTs (0 cudaMalloc, shared across all shards via device pointers)
// ------------------------------------------------------------------------------------------------
__device__ __align__(16) uint32_t g_e8p_tab[512];
__device__ __align__(16) uint32_t g_trit_tab[512];

std::mutex g_mu;
const uint32_t* g_e8p_dev[64] = {};
const uint32_t* g_trit_dev[64] = {};

const uint32_t* e8p_dev() {
    int dev = 0;
    cudaGetDevice(&dev);
    const uint32_t* p = g_e8p_dev[dev & 63];
    if (!p) { moe_init(dev); p = g_e8p_dev[dev & 63]; }
    return p;
}

const uint32_t* trit_dev() {
    int dev = 0;
    cudaGetDevice(&dev);
    const uint32_t* p = g_trit_dev[dev & 63];
    if (!p) { moe_init(dev); p = g_trit_dev[dev & 63]; }
    return p;
}

// ------------------------------------------------------------------------------------------------
// Parallel routing & unified 5-bucket MoE partition kernels
// ------------------------------------------------------------------------------------------------
__device__ __forceinline__ int scan256_excl(int val, int* wsum, int& total_out) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int inc = val;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int n = __shfl_up_sync(kFull, inc, d);
        if (lane >= d) inc += n;
    }
    if (lane == 31) wsum[warp] = inc;
    __syncthreads();
    if (warp == 0) {
        int w = (lane < 8) ? wsum[lane] : 0;
#pragma unroll
        for (int d = 1; d < 8; d <<= 1) {
            const int n = __shfl_up_sync(kFull, w, d);
            if (lane >= d) w += n;
        }
        if (lane < 8) wsum[lane] = w;
    }
    __syncthreads();
    const int base = (warp > 0) ? wsum[warp - 1] : 0;
    total_out = wsum[7];
    __syncthreads();
    return base + inc - val;
}

__global__ void __launch_bounds__(1024)
k_route(const int* __restrict__ idx, int P, int E, int* perm, int* tile_e, int* tile_j, int* exp_start, int* exp_cnt, int* ntiles, int tn,
        int* q8_tile_e, int* q8_tile_off, int* q8_tile_cnt, int* q8_ntiles) {
    extern __shared__ int sm[];
    int* cnt = sm;
    int* cur = sm + E;
    for (int e = threadIdx.x; e < 2 * E; e += blockDim.x) sm[e] = 0;
    __syncthreads();
    for (int p = threadIdx.x; p < P; p += blockDim.x) atomicAdd(&cnt[idx[p]], 1);
    __syncthreads();
    if (threadIdx.x == 0) {
        int run = 0, nt = 0;
        int t3 = 0, t2 = 0, t1 = 0, t0 = 0;
        for (int e = 0; e < E; ++e) {
            const int c = cnt[e];
            exp_start[e] = run;
            exp_cnt[e] = c;
            run += c;
            for (int j = 0; j * tn < c; ++j) {
                tile_e[nt] = e; tile_j[nt] = j; ++nt;
            }
            if (q8_ntiles && c > 0) {
                const int nf = c >> 3, rem = c & 7;
                t3 += nf + (rem >= 5 ? 1 : 0);
                t2 += (rem >= 3 && rem <= 4) ? 1 : 0;
                t1 += (rem == 2) ? 1 : 0;
                t0 += (rem == 1) ? 1 : 0;
            }
        }
        ntiles[0] = nt;
        if (q8_ntiles) {
            q8_ntiles[0] = t3 + t2 + t1 + t0;
            q8_ntiles[1] = t0; q8_ntiles[2] = t1; q8_ntiles[3] = t2; q8_ntiles[4] = t3;
            int p3 = 0, p2 = t3, p1 = t3 + t2, p0 = t3 + t2 + t1;
            for (int e = 0; e < E; ++e) {
                const int c = cnt[e];
                if (c <= 0) continue;
                const int st = exp_start[e];
                const int nf = c >> 3, rem = c & 7;
                for (int j = 0; j < nf; ++j) { q8_tile_e[p3] = e; q8_tile_off[p3] = st + j * 8; q8_tile_cnt[p3] = 8; ++p3; }
                if (rem >= 5) { q8_tile_e[p3] = e; q8_tile_off[p3] = st + nf * 8; q8_tile_cnt[p3] = rem; ++p3; }
                else if (rem >= 3) { q8_tile_e[p2] = e; q8_tile_off[p2] = st + nf * 8; q8_tile_cnt[p2] = rem; ++p2; }
                else if (rem == 2) { q8_tile_e[p1] = e; q8_tile_off[p1] = st + nf * 8; q8_tile_cnt[p1] = 2; ++p1; }
                else if (rem == 1) { q8_tile_e[p0] = e; q8_tile_off[p0] = st + nf * 8; q8_tile_cnt[p0] = 1; ++p0; }
            }
        }
    }
    __syncthreads();
    // Deterministic strictly-ascending scatter (reuses cur[0..E-1] as LDS chunk buffer, 0 atomics -> 100% repeatable perm[]).
    int* s_idx = cur;
    const int ch_sz = (E < 256) ? E : 256;
    for (int e_base = 0; e_base < E; e_base += static_cast<int>(blockDim.x)) {
        const int e = e_base + static_cast<int>(threadIdx.x);
        int out_pos = (e < E) ? exp_start[e] : 0;
        const int my_cnt = (e < E) ? cnt[e] : 0;
        for (int base = 0; base < P; base += ch_sz) {
            const int n_ch = min(ch_sz, P - base);
            if (static_cast<int>(threadIdx.x) < n_ch) s_idx[threadIdx.x] = idx[base + threadIdx.x];
            __syncthreads();
            if (e < E && my_cnt > 0) {
                for (int j = 0; j < n_ch; ++j) {
                    if (s_idx[j] == e) perm[out_pos++] = base + j;
                }
            }
            __syncthreads();
        }
    }
}

__global__ void __launch_bounds__(256)
k_route_grouped(const int* __restrict__ idx, int P, int E, int* perm,
                int* tile_e, int* tile_j, int* exp_start, int* exp_cnt, int* ntiles,
                int* q8_tile_e, int* q8_tile_off, int* q8_tile_cnt, int* q8_ntiles) {
    __shared__ int cnt[256];
    __shared__ int cur[256];
    __shared__ int wsum[8];
    const int tid = threadIdx.x;
    cnt[tid] = 0; cur[tid] = 0;
    __syncthreads();
    for (int p = tid; p < P; p += 256) atomicAdd(&cnt[idx[p]], 1);
    __syncthreads();

    const int my_cnt = (tid < E) ? cnt[tid] : 0;
    int dummy_tot = 0;
    const int my_start = scan256_excl(my_cnt, wsum, dummy_tot);
    if (tid < E) { exp_start[tid] = my_start; exp_cnt[tid] = my_cnt; }

    if (tile_e && tile_j && ntiles) {
        const int my_tiles = (my_cnt > 0) ? (my_cnt + kGNT - 1) / kGNT : 0;
        int tot = 0;
        const int my_toff = scan256_excl(my_tiles, wsum, tot);
        if (tid == 0) ntiles[0] = tot;
        for (int j = 0; j < my_tiles; ++j) {
            tile_e[my_toff + j] = tid;
            tile_j[my_toff + j] = j;
        }
    }

    if (q8_ntiles) {
        const int nf = my_cnt >> 3, rem = my_cnt & 7;
        const int c3 = nf + (rem >= 5 ? 1 : 0);
        const int c2 = (rem >= 3 && rem <= 4) ? 1 : 0;
        const int c1 = (rem == 2) ? 1 : 0;
        const int c0 = (rem == 1) ? 1 : 0;
        int tot3 = 0, tot2 = 0, tot1 = 0, tot0 = 0;
        const int off3 = scan256_excl(c3, wsum, tot3);
        const int off2 = scan256_excl(c2, wsum, tot2);
        const int off1 = scan256_excl(c1, wsum, tot1);
        const int off0 = scan256_excl(c0, wsum, tot0);
        if (tid == 0) {
            q8_ntiles[0] = tot3 + tot2 + tot1 + tot0;
            q8_ntiles[1] = tot0; q8_ntiles[2] = tot1; q8_ntiles[3] = tot2; q8_ntiles[4] = tot3;
        }
        for (int j = 0; j < nf; ++j) {
            const int dst = off3 + j;
            q8_tile_e[dst] = tid; q8_tile_off[dst] = my_start + j * 8; q8_tile_cnt[dst] = 8;
        }
        if (rem >= 5) {
            const int dst = off3 + nf;
            q8_tile_e[dst] = tid; q8_tile_off[dst] = my_start + nf * 8; q8_tile_cnt[dst] = rem;
        } else if (c2) {
            const int dst = tot3 + off2;
            q8_tile_e[dst] = tid; q8_tile_off[dst] = my_start + nf * 8; q8_tile_cnt[dst] = rem;
        } else if (c1) {
            const int dst = tot3 + tot2 + off1;
            q8_tile_e[dst] = tid; q8_tile_off[dst] = my_start + nf * 8; q8_tile_cnt[dst] = 2;
        } else if (c0) {
            const int dst = tot3 + tot2 + tot1 + off0;
            q8_tile_e[dst] = tid; q8_tile_off[dst] = my_start + nf * 8; q8_tile_cnt[dst] = 1;
        }
    }
    __syncthreads();
    // Deterministic strictly-ascending scatter (reuses cur[256] as LDS chunk buffer, 0 atomics -> 100% repeatable perm[]).
    int* s_idx = cur;
    int out_pos = my_start;
    for (int base = 0; base < P; base += 256) {
        const int n_ch = min(256, P - base);
        if (tid < n_ch) s_idx[tid] = idx[base + tid];
        __syncthreads();
        if (tid < E && my_cnt > 0) {
            for (int j = 0; j < n_ch; ++j) {
                if (s_idx[j] == tid) perm[out_pos++] = base + j;
            }
        }
        __syncthreads();
    }
}

// Unified 5-bucket per-codec MoE partition kernel driven by pm::moe_dot4_max_c() (default 8):
//   slot 0: c in [1 .. dot4_max]       -> unified strip-mined v_dot4 (zero BN=16 padding waste!)
//   slot 1: c in [dot4_max+1 .. 16]    -> 64x16 WMMA
//   slot 2: c in [17 .. 32]            -> 64x32 WMMA
//   slot 3: c in [33 .. 64]            -> 64x64 WMMA
//   slot 4: c >= 65 (128-tok tiles)    -> 64x128 WMMA (remainder routed to matching slot 0..3!)
template <bool DN>
__global__ void __launch_bounds__(256)
k_build_moe_buckets(const int* __restrict__ exp_start, const int* __restrict__ exp_cnt, int E,
                    const ExpertDesc* __restrict__ desc, int layer_base,
                    const uint8_t* const* __restrict__ slab_ptrs,
                    int* __restrict__ b_te, int* __restrict__ b_toff, int sub_stride,
                    int* __restrict__ b_ntiles, unsigned mask, int dot4_max) {
    __shared__ int wsum[8];
    const int tid = static_cast<int>(threadIdx.x);
    const int my_cnt = (tid < E) ? exp_cnt[tid] : 0;
    const bool active = (my_cnt > 0) && (!slab_ptrs || slab_ptrs[layer_base + tid] != nullptr);
    const int my_code = active ? (DN ? desc[layer_base + tid].dn_code : desc[layer_base + tid].gu_code) : 0;
    const int my_start = active ? exp_start[tid] : 0;

    int nd4 = 0, n16 = 0, n32 = 0, n64 = 0, n128 = 0;
    if (active) {
        int r = my_cnt;
        while (r > 64) { ++n128; r -= min(128, r); }
        if (r > 32) n64 = 1;
        else if (r > 16) n32 = 1;
        else if (r > dot4_max) n16 = 1;
        else if (r > 0) nd4 = 1;
    }

    for (int c = 1; c <= 8; ++c) {
        const int base_slot = (c - 1) * 5;
        if (c == 2 || (mask & (1u << c)) == 0u) {
            if (tid == 0) {
                for (int b = 0; b < 5; ++b) b_ntiles[base_slot + b] = 0;
            }
            continue;
        }
        const bool match = (my_code == c);
        int tot0 = 0, tot1 = 0, tot2 = 0, tot3 = 0, tot4 = 0;
        const int o0 = scan256_excl(match ? nd4 : 0, wsum, tot0);
        const int o1 = scan256_excl(match ? n16 : 0, wsum, tot1);
        const int o2 = scan256_excl(match ? n32 : 0, wsum, tot2);
        const int o3 = scan256_excl(match ? n64 : 0, wsum, tot3);
        const int o4 = scan256_excl(match ? n128 : 0, wsum, tot4);
        if (tid == 0) {
            b_ntiles[base_slot + 0] = tot0;
            b_ntiles[base_slot + 1] = tot1;
            b_ntiles[base_slot + 2] = tot2;
            b_ntiles[base_slot + 3] = tot3;
            b_ntiles[base_slot + 4] = tot4;
        }
        if (match) {
            int r = my_cnt, pos = my_start;
            for (int k = 0; k < n128; ++k) {
                const int cnt = min(128, r);
                const int idx = (base_slot + 4) * sub_stride + o4 + k;
                b_te[idx] = (tid & 0xFFFF) | (cnt << 16);
                b_toff[idx] = pos;
                pos += cnt;
                r -= cnt;
            }
            if (n64) {
                const int idx = (base_slot + 3) * sub_stride + o3;
                b_te[idx] = (tid & 0xFFFF) | (r << 16);
                b_toff[idx] = pos;
            } else if (n32) {
                const int idx = (base_slot + 2) * sub_stride + o2;
                b_te[idx] = (tid & 0xFFFF) | (r << 16);
                b_toff[idx] = pos;
            } else if (n16) {
                const int idx = (base_slot + 1) * sub_stride + o1;
                b_te[idx] = (tid & 0xFFFF) | (r << 16);
                b_toff[idx] = pos;
            } else if (nd4) {
                const int idx = (base_slot + 0) * sub_stride + o0;
                b_te[idx] = (tid & 0xFFFF) | (r << 16);
                b_toff[idx] = pos;
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------
// Dense workspace management (zero std::map heap allocs, zero post-seal cudaMalloc)
// ------------------------------------------------------------------------------------------------
constexpr int kMaxDenseStreams = 4;
struct DenseWsH {
    cudaStream_t stream = nullptr;
    bool in_use = false;
    void* slab = nullptr;
    bool from_pool = false;
    bool owned = true;
    int8_t *x1 = nullptr, *x2 = nullptr;
    float *xs = nullptr, *part = nullptr;
    size_t x_cap = 0, part_cap = 0;
};

std::mutex g_dw_mu;
DenseWsH g_dense_ws[kMaxDenseStreams];

static bool dense_slot0_ready() {
    std::lock_guard<std::mutex> lk(g_dw_mu);
    return g_dense_ws[0].slab != nullptr;
}

bool dense_ws_alloc_locked(DenseWsH& ws, size_t x_elems, size_t part_floats, bool need_x2) {
    const size_t new_x = std::max(x_elems, ws.x_cap);
    const size_t new_p = std::max(part_floats, ws.part_cap);
    const bool have_x2 = ws.x2 != nullptr;
    if (ws.slab && new_x <= ws.x_cap && new_p <= ws.part_cap && (!need_x2 || have_x2)) return true;
    if (global_pool().active() && global_pool().sealed()) return false;

    const bool alloc_x2 = need_x2 || have_x2;
    const size_t sz_x = moe_align256(new_x);
    const size_t sz_xs = moe_align256((new_x / 64u) * sizeof(float));
    const size_t sz_part = moe_align256(new_p * sizeof(float));
    const size_t x_total = alloc_x2 ? (sz_x * 2u) : sz_x;
    const size_t total = x_total + sz_xs + sz_part;

    if (ws.owned) moe_scratch_free(ws.slab, ws.from_pool);
    ws.slab = nullptr; ws.from_pool = false; ws.owned = true;
    ws.x1 = ws.x2 = nullptr; ws.xs = ws.part = nullptr; ws.x_cap = ws.part_cap = 0;

    bool fp = false;
    uint8_t* base = static_cast<uint8_t*>(moe_scratch_alloc(total, "moe_dense_ws", fp));
    if (!base) return false;
    ws.slab = base; ws.from_pool = fp; ws.owned = true;
    ws.x1 = reinterpret_cast<int8_t*>(base);
    ws.x2 = alloc_x2 ? reinterpret_cast<int8_t*>(base + sz_x) : nullptr;
    ws.xs = reinterpret_cast<float*>(base + x_total);
    ws.part = (sz_part > 0) ? reinterpret_cast<float*>(base + x_total + sz_xs) : nullptr;
    ws.x_cap = new_x;
    ws.part_cap = new_p;
    return true;
}

DenseWsH* dense_ws_for_stream(cudaStream_t s) {
    std::lock_guard<std::mutex> lk(g_dw_mu);
    for (int i = 0; i < kMaxDenseStreams; ++i)
        if (g_dense_ws[i].in_use && g_dense_ws[i].stream == s) return &g_dense_ws[i];
    for (int i = 0; i < kMaxDenseStreams; ++i) {
        if (!g_dense_ws[i].in_use && g_dense_ws[i].slab != nullptr) {
            g_dense_ws[i].in_use = true; g_dense_ws[i].stream = s; return &g_dense_ws[i];
        }
    }
    for (int i = 0; i < kMaxDenseStreams; ++i) {
        if (!g_dense_ws[i].in_use) {
            g_dense_ws[i].in_use = true; g_dense_ws[i].stream = s; return &g_dense_ws[i];
        }
    }
    return &g_dense_ws[0];
}

// ------------------------------------------------------------------------------------------------
// Shard routing helpers (dense & MoE)
// ------------------------------------------------------------------------------------------------
int dense_panel_x(int code, int rows, int K, int N, int bn) {
    static const int swiz_kb = []() {
        const char* e = std::getenv("STRATA_Q4_DIR_SWIZZLE");
        return (!e || !e[0]) ? 1024 : std::atoi(e);
    }();
    const int gx = (rows + 63) / 64;
    const int gy = (N + bn - 1) / bn;
    if (swiz_kb <= 0 || gx <= 1 || gy <= 1) return 0;
    const int rb_kb = std::max(1, static_cast<int>((static_cast<size_t>(64) * (K >> 8) * pm::sb_bytes_rt(code)) >> 10));
    return std::max(1, std::min(gx, swiz_kb / rb_kb));
}

void launch_dense_wmma_shard(int code, int bn, const uint8_t* W, int rows, int K, int N,
                             const int8_t* x1, const float* xs, float* out, int out_stride,
                             size_t zstride, int nz, cudaStream_t s) {
    const int px = dense_panel_x(code, rows, K, N, bn);
    if (code == pm::kCodeS8KT16) detail::pm_launch_dense_wmma_s8t16(bn, W, rows, K, N, x1, xs, out, out_stride, zstride, nz, px, s);
    else if (code == 8) detail::pm_launch_dense_wmma_s8(bn, W, rows, K, N, x1, xs, out, out_stride, zstride, nz, px, s);
    else if (code == 3) detail::pm_launch_dense_wmma_lowbit(code, bn, W, rows, K, N, x1, xs, out, out_stride, zstride, nz, px, s);
    else detail::pm_launch_dense_wmma_midbit(code, bn, W, rows, K, N, x1, xs, out, out_stride, zstride, nz, px, s);
}

void launch_moe_wmma_shard(int code, bool dn, bool fused_gu, int bn, const detail::MoeWmmaArgs& a, cudaStream_t s) {
    if (code == 8) detail::pm_launch_moe_wmma_s8(dn, fused_gu, bn, a, s);
    else if (code == 1 || code == 3 || code == 7) detail::pm_launch_moe_wmma_lowbit(code, dn, fused_gu, bn, a, s);
    else detail::pm_launch_moe_wmma_midbit(code, dn, fused_gu, bn, a, s);
}

int bn_from_dense_cfg(pm::DenseConfigId id) {
    switch (id) {
    case pm::DenseConfigId::Wmma64x128: return 128;
    case pm::DenseConfigId::Wmma64x64:  return 64;
    case pm::DenseConfigId::Wmma64x32:  return 32;
    default: return 16;
    }
}

void tc8_v3_launch_phase(const GroupWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base,
                         const uint8_t* const* slab_ptrs, int P, int top_k, int rows, int K, int I,
                         int sub_stride, unsigned mask, const int* code_cnt,
                         const int8_t* x1, const float* xs, uint16_t* out_b,
                         bool dn, bool fused_gu, int dot4_max, cudaStream_t s, bool sxd_is_inv = false) {
    q4kfd::ConcurrentScope conc(s);
    const int max_hits = P / std::max(1, top_k);
    const unsigned gx_wmma = static_cast<unsigned>(fused_gu ? (I / 32) : ((rows + 63) / 64));
    const unsigned gx_d4 = static_cast<unsigned>(fused_gu ? (I / 16) : ((rows + 31) / 32));
    static const unsigned max_p_d4 = static_cast<unsigned>(std::max(48, halo_q4_mp_count() * 6));
    const uint32_t* e8p = e8p_dev();
    const uint32_t* trit = trit_dev();

    constexpr int kActiveCodes[7] = {1, 3, 4, 5, 6, 7, 8};
    for (int ci = 0; ci < 7; ++ci) {
        const int c = kActiveCodes[ci];
        const int cnt_c = code_cnt ? code_cnt[c] : w.n_exp;
        if (!(mask & (1u << c)) || cnt_c <= 0) continue;

        const int base_slot = (c - 1) * 5;
        detail::MoeWmmaArgs a{};
        a.sec4 = sec4; a.desc = desc; a.layer_base = layer_base; a.slab_ptrs = slab_ptrs;
        a.perm = w.perm; a.b_ntiles = w.code_ntiles;
        a.top_k = top_k; a.rows = rows; a.K = K; a.I = I;
        a.x1 = x1; a.xs = xs; a.out_bf16 = out_b;
        a.e8p_tab = e8p; a.trit_tab = trit;
        a.sxd_is_inv = sxd_is_inv ? 1 : 0;

        // Slot 0: c in [1..dot4_max] -> unified strip-mined v_dot4
        if (dot4_max > 0) {
            a.slot = base_slot + 0;
            a.b_te = w.code_tile_e + a.slot * sub_stride;
            a.b_toff = w.code_tile_j + a.slot * sub_stride;
            a.gx = gx_d4;
            const unsigned g0 = std::min(gx_d4 * static_cast<unsigned>(std::min(sub_stride, std::min(cnt_c, P))), max_p_d4);
            detail::pm_launch_moe_dot4_code(c, dn, fused_gu, a, g0, s);
        }

        // Slots 1..4: WMMA {16, 32, 64, 128}
        a.gx = gx_wmma;
        if (max_hits > dot4_max) {
            a.slot = base_slot + 1;
            a.b_te = w.code_tile_e + a.slot * sub_stride;
            a.b_toff = w.code_tile_j + a.slot * sub_stride;
            a.max_tiles = static_cast<unsigned>(std::min(sub_stride, std::min(cnt_c, std::max(1, P / std::max(1, dot4_max + 1)))));
            launch_moe_wmma_shard(c, dn, fused_gu, 16, a, s);
        }
        if (max_hits > 16) {
            a.slot = base_slot + 2;
            a.b_te = w.code_tile_e + a.slot * sub_stride;
            a.b_toff = w.code_tile_j + a.slot * sub_stride;
            a.max_tiles = static_cast<unsigned>(std::min(sub_stride, std::min(cnt_c, std::max(1, P / 17))));
            launch_moe_wmma_shard(c, dn, fused_gu, 32, a, s);
        }
        if (max_hits > 32) {
            a.slot = base_slot + 3;
            a.b_te = w.code_tile_e + a.slot * sub_stride;
            a.b_toff = w.code_tile_j + a.slot * sub_stride;
            a.max_tiles = static_cast<unsigned>(std::min(sub_stride, std::min(cnt_c, std::max(1, P / 33))));
            launch_moe_wmma_shard(c, dn, fused_gu, 64, a, s);
        }
        if (max_hits > 64) {
            a.slot = base_slot + 4;
            a.b_te = w.code_tile_e + a.slot * sub_stride;
            a.b_toff = w.code_tile_j + a.slot * sub_stride;
            a.max_tiles = static_cast<unsigned>(std::min(sub_stride, std::max(1, P / 65)));
            launch_moe_wmma_shard(c, dn, fused_gu, 128, a, s);
        }
    }
}

bool dense_gemm_hip_impl(const uint8_t* W, int code, int rows, int K, const int8_t* qp, const float* ep,
                         const void* x_in, int N, float* out, int out_stride, cudaStream_t s, int split_mode) {
    (void)qp; (void)ep;
    if (!W || (K & 255) || N < 1 || rows < 1) return false;
    int dev = 0;
    cudaGetDevice(&dev);
    if (g_pf_i8_dense <= 0) return false;
    const int halo_m = halo_q4_mode(dev);

    if (rows <= 8) {
        if (split_mode == 0 && halo_m >= 1 && code == 8 && N >= 9) {
            detail::pm_launch_halo_s8_rows_tok(W, rows, K, N, static_cast<const float*>(x_in), out, out_stride, s);
            return true;
        }
        return false;
    }
    if (code != 3 && code != 4 && code != 5 && code != 6 && code != 8 && code != pm::kCodeS8KT16) return false;
    if (code == pm::kCodeS8KT16 && (rows & 15) != 0) return false;
    if (!grouped_tc_available(dev)) return false;
    if (split_mode >= 2 && halo_m == 0) return false;

    const auto& rcfg = Q4RuntimeConfig::get();
    const int i8 = (halo_m == 2 && (rcfg.halo_pf_i8_ns == 1 || rcfg.halo_pf_i8_ns == 2))
        ? rcfg.halo_pf_i8_ns : (g_pf_i8_dense == 1 ? 1 : 2);
    if (i8 != 1 || !rcfg.dir_wire) return false;

    DenseWsH* ws = dense_ws_for_stream(s);
    const size_t elems = static_cast<size_t>(N) * static_cast<size_t>(K);
    if (elems > ws->x_cap || !ws->x1 || !ws->xs) {
        std::lock_guard<std::mutex> lk(g_dw_mu);
        if (!dense_ws_alloc_locked(*ws, elems, ws->part_cap ? ws->part_cap : moe_default_part_floats(), false)) return false;
    }

    if (split_mode == 1) {
        if (halo_m == 0) detail::pm_launch_split_act_i8(static_cast<const float*>(x_in), elems / 64, ws->x1, ws->xs, s);
    } else if (split_mode == 2 || split_mode == 3) {
        detail::pm_launch_fwht_split_i8(x_in, split_mode == 3, elems / 128, ws->x1, ws->xs, s);
    } else {
        detail::pm_launch_split_act_i8(static_cast<const float*>(x_in), elems / 64, ws->x1, ws->xs, s);
    }

    static const int use_dir = Q4RuntimeConfig::env_int("STRATA_Q4_PF_I8_DIR", 1);
    if (!use_dir) return false;

    // Performance-model-driven dense dispatch (P2 crossover + P3 Pareto WMMA + non-pow2 hybrid tail!)
    const pm::DenseDispatchPlan plan = pm::select_dense_plan(rows, K, N, code, 1, /*allow_wmma=*/(N >= 2), /*graph_aql=*/true);

    if (plan.wmma_bulk_n == 0) {
        if (code == pm::kCodeS8KT16) {
            detail::pm_launch_dense_dot4_s8t16(W, rows, K, ws->x1, ws->xs, N, out, out_stride, plan.use_nt_loads, s);
        } else {
            detail::pm_launch_dense_dot4_i8(code, W, rows, K, ws->x1, ws->xs, N, out, out_stride, plan.use_nt_loads, s);
        }
        return true;
    }

    const int nsb_d = K >> 8;
    auto run_wmma_slice = [&](int n_off, int n_len, int bn_s) {
        const int blocks_s = ((rows + 63) / 64) * ((n_len + bn_s - 1) / bn_s);
        const int z_target = halo_q4_is_gfx1103(dev) ? (bn_s >= 64 ? 24 : 32) : (halo_m == 2 ? 80 : 192);
        int z_s = 1;
        while (blocks_s * z_s < z_target && z_s < 8 && nsb_d % (z_s * 2) == 0 && nsb_d / (z_s * 2) >= 2) z_s *= 2;

        float* out_s = out + static_cast<size_t>(n_off) * out_stride;
        float* dst_s = out_s;
        int stride_s = out_stride;
        size_t zstride_s = 0;
        if (z_s > 1) {
            const size_t need = static_cast<size_t>(z_s) * n_len * rows;
            if (need > ws->part_cap) {
                std::lock_guard<std::mutex> lk(g_dw_mu);
                if (!dense_ws_alloc_locked(*ws, ws->x_cap, need, false)) {
                    while (z_s > 1 && static_cast<size_t>(z_s) * n_len * rows > ws->part_cap) z_s >>= 1;
                }
            }
            if (z_s > 1) {
                dst_s = ws->part;
                stride_s = rows;
                zstride_s = static_cast<size_t>(n_len) * rows;
            }
        }
        const int8_t* x1_s = ws->x1 + static_cast<size_t>(n_off) * K;
        const float* xs_s = ws->xs + static_cast<size_t>(n_off) * (K >> 6);
        launch_dense_wmma_shard(code, bn_s, W, rows, K, n_len, x1_s, xs_s, dst_s, stride_s, zstride_s, z_s, s);
        if (z_s > 1) detail::pm_launch_sum_z(ws->part, z_s, zstride_s, n_len, rows, out_s, out_stride, s);
    };

    const int main_bn = bn_from_dense_cfg(plan.main_cfg);
    if (plan.tail_dot4_n > 0) {
        // Hybrid non-pow2 execution: WMMA bulk + zero-padding v_dot4 tail
        run_wmma_slice(0, plan.wmma_bulk_n, main_bn);
        const int8_t* x1_t = ws->x1 + static_cast<size_t>(plan.wmma_bulk_n) * K;
        const float* xs_t = ws->xs + static_cast<size_t>(plan.wmma_bulk_n) * (K >> 6);
        float* out_t = out + static_cast<size_t>(plan.wmma_bulk_n) * out_stride;
        if (code == pm::kCodeS8KT16) {
            detail::pm_launch_dense_dot4_s8t16(W, rows, K, x1_t, xs_t, plan.tail_dot4_n, out_t, out_stride,
                                               plan.tail_dot4_n <= pm::CalibratedGfx1103::kNtLoadMaxN, s);
        } else {
            detail::pm_launch_dense_dot4_i8(code, W, rows, K, x1_t, xs_t, plan.tail_dot4_n, out_t, out_stride,
                                            plan.tail_dot4_n <= pm::CalibratedGfx1103::kNtLoadMaxN, s);
        }
    } else if (main_bn == 128 && N > 128 && (N & 127) > 0 && (N & 127) <= 64) {
        // Split 128-tile bulk + tighter WMMA tile for medium non-pow2 remainder (9..64)
        const int n_rem = N & 127;
        const int n_main = N - n_rem;
        const int rem_bn = (n_rem > 32) ? 64 : (n_rem > 16) ? 32 : 16;
        run_wmma_slice(0, n_main, 128);
        run_wmma_slice(n_main, n_rem, rem_bn);
    } else {
        run_wmma_slice(0, N, main_bn);
    }
    return true;
}

}  // namespace

namespace detail {
const uint32_t* moe_trit_table_dev(int device) {
    int dev = device;
    if (dev < 0 && cudaGetDevice(&dev) != cudaSuccess) return nullptr;
    const uint32_t* p = g_trit_dev[dev & 63];
    if (!p) { moe_init(dev); p = g_trit_dev[dev & 63]; }
    return p;
}
}  // namespace detail

// ------------------------------------------------------------------------------------------------
// Public API (100% ABI-compatible with q4_moe.hpp & q4_prefill.hpp)
// ------------------------------------------------------------------------------------------------
int g_dense_tc_min_n = 0;
int g_dense_tc_mode = 0;
int g_pf_i8_moe = 0;
int g_pf_i8_dense = 0;
int g_moe_unified_override = -1;

bool moe_set_e8p_table(const uint8_t* host_2048) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    std::lock_guard<std::mutex> lk(g_mu);
    void* sym_e8p = nullptr;
    void* sym_trit = nullptr;
    if (hipGetSymbolAddress(&sym_e8p, HIP_SYMBOL(g_e8p_tab)) != hipSuccess || !sym_e8p) return false;
    if (hipGetSymbolAddress(&sym_trit, HIP_SYMBOL(g_trit_tab)) != hipSuccess || !sym_trit) return false;
    uint32_t trit_host[512] = {};
    for (int b = 0; b < 243; ++b) {
        int x = b;
        uint32_t lo = 0;
        for (int j = 0; j < 4; ++j) {
            lo |= static_cast<uint32_t>((x % 3 - 1) & 0xFF) << (8 * j);
            x /= 3;
        }
        trit_host[2 * b] = lo;
        trit_host[2 * b + 1] = static_cast<uint32_t>((x % 3 - 1) & 0xFF);
    }
    const bool ok = cudaMemcpyToSymbol(g_e8p_tab, host_2048, 2048) == cudaSuccess &&
                    cudaMemcpyToSymbol(g_trit_tab, trit_host, 2048) == cudaSuccess;
    if (ok) {
        g_e8p_dev[dev & 63] = static_cast<const uint32_t*>(sym_e8p);
        g_trit_dev[dev & 63] = static_cast<const uint32_t*>(sym_trit);
    }
    return ok;
}

bool moe_init(int device) {
    int cur = 0;
    if (cudaGetDevice(&cur) != cudaSuccess) return false;
    if (device >= 0 && device != cur && cudaSetDevice(device) != cudaSuccess) return false;
    uint8_t tab[2048];
    build_e8p_codebook(tab);
    bool ok = true;
    int dev = 0;
    cudaGetDevice(&dev);
    {
        std::lock_guard<std::mutex> lk(g_mu);
        ok = (g_e8p_dev[dev & 63] != nullptr) && (g_trit_dev[dev & 63] != nullptr);
    }
    if (!ok) ok = moe_set_e8p_table(tab);
    if (device >= 0 && device != cur) cudaSetDevice(cur);
    return ok;
}

const uint32_t* moe_e8p_table_dev(int device) {
    int dev = device;
    if (dev < 0 && cudaGetDevice(&dev) != cudaSuccess) return nullptr;
    const uint32_t* p = g_e8p_dev[dev & 63];
    if (!p) { moe_init(dev); p = g_e8p_dev[dev & 63]; }
    return p;
}

// Single-source FWHT-128 & Q8_1 quantizer (delegates to ling32_kernels.cu, eliminating 3 duplicate kernels!)
void fwht128(const float* x, float* y, int M, int K, cudaStream_t s) {
    strata::ling32::gpu::fwht128(x, y, M, K, s);
}

void quant_q8(const float* x, Q8Blk* out, int M, int K, bool fwht, cudaStream_t s) {
    strata::ling32::gpu::quant_q8(x, out, M, K, fwht, s);
}

void moe_gu(const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const int* idx, int N, int top_k, int E, int D, int I,
            const void* act, bool act_q8, float* gu, cudaStream_t s, const uint8_t* const* slab_ptrs) {
    (void)E;
    detail::pm_launch_moe_ch4(false, act_q8, sec4, desc, layer_base, idx, N, top_k, 2 * I, D, I, act, gu, slab_ptrs, e8p_dev(), trit_dev(), s);
}

void moe_act(const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const int* idx, const float* gu, int N, int top_k, int I,
             float lim, bool post_silu, void* out, bool out_q8, cudaStream_t s, const uint8_t* const* slab_ptrs, bool sxd_is_inv) {
    detail::pm_launch_moe_act(out_q8, sec4, desc, layer_base, idx, gu, N, top_k, I, lim, post_silu, out, slab_ptrs, s, sxd_is_inv);
}

void moe_dn(const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const int* idx, int N, int top_k, int E, int D, int I,
            const void* act, bool act_q8, float* ye, cudaStream_t s, const uint8_t* const* slab_ptrs) {
    (void)E;
    detail::pm_launch_moe_ch4(true, act_q8, sec4, desc, layer_base, idx, N, top_k, D, I, I, act, ye, slab_ptrs, e8p_dev(), trit_dev(), s);
}

bool moe_experts_fused_ok(int top_k, int D, int I) { (void)top_k; (void)D; (void)I; return false; }

void moe_experts_fused(const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const int* idx, int top_k, int D, int I,
                       const float* act_in, float lim, bool post_silu, float* gu, float* ye, int* ctr,
                       const uint8_t* const* slab_ptrs, cudaStream_t s) {
    (void)sec4; (void)desc; (void)layer_base; (void)idx; (void)top_k; (void)D; (void)I;
    (void)act_in; (void)lim; (void)post_silu; (void)gu; (void)ye; (void)ctr; (void)slab_ptrs; (void)s;
    std::abort();
}

size_t grouped_act_q8_bytes(size_t max_x_elems) {
    if (max_x_elems == 0) return 0;
    const bool need_xl = moe_default_need_x2();
    const size_t slice_bytes = moe_align256(max_x_elems);
    const size_t xs_bytes = moe_align256((max_x_elems / 64u) * sizeof(float));
    const size_t act_bytes = slice_bytes * (need_xl ? 2u : 1u) + xs_bytes;
    const size_t q8_bytes = moe_align256((max_x_elems / 64u) * sizeof(Q8Blk));
    return std::max(act_bytes, q8_bytes);
}

bool grouped_alloc(GroupWork& w, int max_pairs, int n_exp, size_t max_x_elems,
                   void* ext_act_q8, size_t ext_act_q8_bytes) {
    grouped_free(w);
    w.max_pairs = max_pairs;
    w.n_exp = n_exp;
    w.max_tiles = max_pairs / 8 + n_exp + 1;
    // Guarantee enough room for 40 slots (8 codes x 5 buckets) with >= max(n_exp, max_pairs/65 + 1) entries each
    const int min_sub = std::max(n_exp, max_pairs / 65 + 1);
    w.code_stride = std::max(w.max_tiles, (40 * min_sub + 17) / 18);

    const size_t sz_perm = moe_align256(static_cast<size_t>(max_pairs) * sizeof(int));
    const size_t sz_tile = moe_align256(static_cast<size_t>(w.max_tiles) * sizeof(int));
    const size_t sz_exp  = moe_align256(static_cast<size_t>(n_exp) * sizeof(int));
    const size_t sz_hdr  = 512u;   // ntiles[16], code_ntiles[40], code_cursor[18], q8_ntiles[8]
    const size_t sz_ct   = moe_align256(static_cast<size_t>(18) * w.code_stride * sizeof(int));
    const size_t route_total = sz_perm + sz_tile * 5u + sz_exp * 2u + sz_hdr + sz_ct * 2u;

    bool route_fp = false;
    uint8_t* rbase = static_cast<uint8_t*>(moe_scratch_alloc(route_total, "moe_group_route", route_fp));
    if (!rbase) return false;
    w.route_slab = rbase;
    w.route_from_pool = route_fp;

    size_t off = 0;
    auto take_i = [&](size_t bytes) -> int* {
        int* p = reinterpret_cast<int*>(rbase + off);
        off += bytes;
        return p;
    };
    w.perm        = take_i(sz_perm);
    w.tile_e      = take_i(sz_tile);
    w.tile_j      = take_i(sz_tile);
    w.q8_tile_e   = take_i(sz_tile);
    w.q8_tile_off = take_i(sz_tile);
    w.q8_tile_cnt = take_i(sz_tile);
    w.exp_start   = take_i(sz_exp);
    w.exp_cnt     = take_i(sz_exp);
    w.code_tile_e = take_i(sz_ct);
    w.code_tile_j = take_i(sz_ct);
    int* hdr      = take_i(sz_hdr);
    w.ntiles      = hdr;
    w.code_ntiles = hdr + 16;
    w.code_cursor = hdr + 56;
    w.q8_ntiles   = hdr + 74;

    const size_t eff_x_elems = (max_x_elems > 0) ? max_x_elems : static_cast<size_t>(max_pairs) * 512u;
    const bool need_xl = moe_default_need_x2();
    const size_t q8_blks = eff_x_elems / 64u;
    const size_t need_ext = grouped_act_q8_bytes(eff_x_elems);
    if (eff_x_elems > 0 && ext_act_q8 != nullptr && ext_act_q8_bytes >= need_ext) {
        uint8_t* base = static_cast<uint8_t*>(ext_act_q8);
        const size_t slice_bytes = moe_align256(eff_x_elems);
        w.act_slab = base; w.act_from_pool = false; w.act_owned = false;
        w.xh = reinterpret_cast<__half*>(base);
        w.xl = need_xl ? reinterpret_cast<__half*>(base + slice_bytes) : nullptr;
        w.xm = nullptr;
        w.xs = reinterpret_cast<float*>(base + slice_bytes * (need_xl ? 2u : 1u));
        w.x_cap = eff_x_elems; w.x_bytes = slice_bytes;
        w.q8_buf = reinterpret_cast<Q8Blk*>(base);
        w.q8_cap = q8_blks; w.q8_from_pool = false; w.q8_owned = false;
    } else {
        if (eff_x_elems > 0 && !group_alloc_act(w, eff_x_elems, false, false, need_xl)) {
            grouped_free(w); return false;
        }
        if (q8_blks > 0) {
            bool q8_fp = false;
            w.q8_buf = static_cast<Q8Blk*>(moe_scratch_alloc(q8_blks * sizeof(Q8Blk), "moe_group_q8", q8_fp));
            if (!w.q8_buf) { grouped_free(w); return false; }
            w.q8_cap = q8_blks; w.q8_from_pool = q8_fp; w.q8_owned = true;
        }
    }

    if ((!global_pool().active() || !global_pool().sealed()) && !dense_slot0_ready()) {
        const size_t auto_dense_elems = std::max(eff_x_elems * 2u, static_cast<size_t>(max_pairs) * 1024u);
        (void)dense_reserve(auto_dense_elems, 0, 1);
    }
    return true;
}

void grouped_free(GroupWork& w) {
    moe_scratch_free(w.route_slab, w.route_from_pool);
    if (w.act_owned) moe_scratch_free(w.act_slab, w.act_from_pool);
    if (w.q8_owned) moe_scratch_free(w.q8_buf, w.q8_from_pool);
    w = GroupWork{};
}

void grouped_route(const GroupWork& w, const int* idx, int P, cudaStream_t s) {
    if (w.n_exp <= 256) {
        k_route_grouped<<<1, 256, 0, s>>>(idx, P, w.n_exp, w.perm, w.tile_e, w.tile_j, w.exp_start, w.exp_cnt, w.ntiles,
                                          w.q8_tile_e, w.q8_tile_off, w.q8_tile_cnt, w.q8_ntiles);
    } else {
        k_route<<<1, 1024, sizeof(int) * 2 * w.n_exp, s>>>(idx, P, w.n_exp, w.perm, w.tile_e, w.tile_j, w.exp_start, w.exp_cnt, w.ntiles, kGNT,
                                                           w.q8_tile_e, w.q8_tile_off, w.q8_tile_cnt, w.q8_ntiles);
    }
}

void grouped_gu(const GroupWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs,
                int P, int top_k, int D, int I, const float* x, float* gu, cudaStream_t s) {
    const bool bucket_moe = Q4RuntimeConfig::get().halo_bucket_moe;
    const size_t n_rows = static_cast<size_t>(P / top_k);
    const size_t q8_need = n_rows * static_cast<size_t>(D >> 6);
    if (bucket_moe && halo_q4_fast() && w.q8_buf && q8_need <= w.q8_cap && w.q8_tile_e) {
        strata::q4lite::gpu::quant_q8(x, w.q8_buf, static_cast<int>(n_rows), D, false, s);
        detail::pm_launch_moe_grouped_q8(false, w, sec4, desc, layer_base, slab_ptrs, P, top_k, 2 * I, D, I, w.q8_buf, gu, e8p_dev(), trit_dev(), s);
        return;
    }
    detail::pm_launch_moe_grouped_f32(false, w, sec4, desc, layer_base, slab_ptrs, P, top_k, 2 * I, D, I, x, gu, e8p_dev(), trit_dev(), s);
}

void grouped_dn(const GroupWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs,
                int P, int top_k, int D, int I, const float* act, float* ye, cudaStream_t s) {
    const bool bucket_moe = Q4RuntimeConfig::get().halo_bucket_moe;
    const size_t q8_need = static_cast<size_t>(P) * static_cast<size_t>(I >> 6);
    if (bucket_moe && halo_q4_fast() && w.q8_buf && q8_need <= w.q8_cap && w.q8_tile_e) {
        strata::q4lite::gpu::quant_q8(act, w.q8_buf, P, I, false, s);
        detail::pm_launch_moe_grouped_q8(true, w, sec4, desc, layer_base, slab_ptrs, P, top_k, D, I, I, w.q8_buf, ye, e8p_dev(), trit_dev(), s);
        return;
    }
    detail::pm_launch_moe_grouped_f32(true, w, sec4, desc, layer_base, slab_ptrs, P, top_k, D, I, I, act, ye, e8p_dev(), trit_dev(), s);
}

void grouped_gu_q8(const GroupWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs,
                   int P, int top_k, int D, int I, const Q8Blk* x, float* gu, cudaStream_t s) {
    if (w.q8_tile_e && w.q8_ntiles) {
        detail::pm_launch_moe_grouped_q8(false, w, sec4, desc, layer_base, slab_ptrs, P, top_k, 2 * I, D, I, x, gu, e8p_dev(), trit_dev(), s);
        return;
    }
    std::abort();
}

void grouped_dn_q8(const GroupWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs,
                   int P, int top_k, int D, int I, const Q8Blk* act, float* ye, cudaStream_t s) {
    if (w.q8_tile_e && w.q8_ntiles) {
        detail::pm_launch_moe_grouped_q8(true, w, sec4, desc, layer_base, slab_ptrs, P, top_k, D, I, I, act, ye, e8p_dev(), trit_dev(), s);
        return;
    }
    std::abort();
}

bool grouped_tc_available(int device) {
    cudaDeviceProp dp{};
    return cudaGetDeviceProperties(&dp, device < 0 ? 0 : device) == cudaSuccess &&
           (std::strncmp(dp.gcnArchName, "gfx11", 5) == 0 || std::strncmp(dp.gcnArchName, "gfx12", 5) == 0);
}

bool grouped_tc_code_ok(int code) { return code >= 1 && code <= 8 && code != 2; }

void grouped_tc_route(GroupWork& w, const int* idx, int P, cudaStream_t s) {
    w.tn = kGNT;
    w.use_code_lists = false;
    for (int i = 0; i < 18; ++i) w.h_code_ntiles[i] = -1;
    grouped_route(w, idx, P, s);
}

void grouped_tc_route_rdna23(GroupWork& w, const int* idx, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, cudaStream_t s) {
    (void)desc; (void)layer_base; (void)slab_ptrs;
    grouped_tc_route(w, idx, P, s);
}

bool grouped_tc_gu(GroupWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs,
                   int P, int top_k, int D, int I, const float* x, float* gu, int mode, unsigned code_mask, cudaStream_t s) {
    (void)mode; (void)code_mask;
    grouped_gu(w, sec4, desc, layer_base, slab_ptrs, P, top_k, D, I, x, gu, s);
    return true;
}

bool grouped_tc_dn(GroupWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs,
                   int P, int top_k, int D, int I, const float* act, float* ye, int mode, unsigned code_mask, cudaStream_t s) {
    (void)mode; (void)code_mask;
    grouped_dn(w, sec4, desc, layer_base, slab_ptrs, P, top_k, D, I, act, ye, s);
    return true;
}

bool grouped_tc_moe_v3_bf16(GroupWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs,
                            const int* d_idx, int N, int top_k, int D, int I, const float* d_xr, uint16_t* d_act_bf16, uint16_t* d_ye_bf16,
                            unsigned gu_mask, unsigned dn_mask, cudaStream_t s,
                            const int* gu_code_cnt, const int* dn_code_cnt, bool reuse_dense_xr, bool sxd_is_inv) {
#if defined(STRATA_USE_HIP)
    if (!halo_q4_is_gfx1103() || !halo_q4_fast() || w.n_exp > 256 || !desc || !w.code_tile_e || !w.code_tile_j || !w.code_ntiles)
        return false;
    if ((D & 255) != 0 || (I & 127) != 0 || (I & 31) != 0 || I != 512) return false;
    const int P = N * top_k;
    const int sub_stride = (18 * w.code_stride) / 40;
    if (sub_stride < std::max(w.n_exp, P / 65 + 1)) return false;
    if (static_cast<size_t>(P) * static_cast<size_t>(I) > w.x_cap || static_cast<size_t>(N) * static_cast<size_t>(D) > w.x_cap)
        return false;

    const int8_t* gu_x1 = nullptr;
    const float* gu_xs = nullptr;
    if (reuse_dense_xr) {
        const int halo_ns = Q4RuntimeConfig::get().halo_pf_i8_ns;
        DenseWsH* ws = dense_ws_for_stream(s);
        if (halo_ns == 1 && ws && ws->x1 && ws->xs && ws->x_cap >= static_cast<size_t>(N) * static_cast<size_t>(D)) {
            gu_x1 = ws->x1;
            gu_xs = ws->xs;
        }
    }

    // Performance-model-driven v_dot4 ceiling (default c <= 8, overridable via STRATA_PM_MOE_DOT4_MAX_C / STRATA_HALO_Q4_MOE_HYB=0)
    static const int moe_hyb = Q4RuntimeConfig::env_int("STRATA_HALO_Q4_MOE_HYB", 1);
    const int dot4_max = (moe_hyb != 0) ? pm::moe_dot4_max_c() : 0;

    // 1+2) Route pairs by expert concurrently with d_xr INT8 quant when not reusing dense workspace.
    {
        q4kfd::ConcurrentScope conc(s, (!gu_x1 || !gu_xs));
        k_route_grouped<<<1, 256, 0, s>>>(d_idx, P, w.n_exp, w.perm, nullptr, nullptr, w.exp_start, w.exp_cnt, nullptr,
                                          nullptr, nullptr, nullptr, nullptr);
        if (!gu_x1 || !gu_xs) {
            const size_t elems = static_cast<size_t>(N) * static_cast<size_t>(D);
            if (elems > w.x_cap || !w.xh || !w.xs) {
                if (!group_alloc_act(w, elems, false, false, false)) return false;
            }
            detail::pm_launch_split_act_i8(d_xr, elems / 64, reinterpret_cast<int8_t*>(w.xh), w.xs, s);
            gu_x1 = reinterpret_cast<const int8_t*>(w.xh);
            gu_xs = w.xs;
        }
    }

    // 3) Build unified 5-bucket lists for W_gu + launch fused Gate+Up SwiGLU -> d_act_bf16 [P, I]
    k_build_moe_buckets<false><<<1, 256, 0, s>>>(w.exp_start, w.exp_cnt, w.n_exp, desc, layer_base, slab_ptrs,
                                                 w.code_tile_e, w.code_tile_j, sub_stride, w.code_ntiles, gu_mask, dot4_max);
    tc8_v3_launch_phase(w, sec4, desc, layer_base, slab_ptrs, P, top_k, 2 * I, D, I, sub_stride, gu_mask, gu_code_cnt,
                        gu_x1, gu_xs, d_act_bf16, false, true, dot4_max, s, sxd_is_inv);

    // 4) Fused FWHT-128 + 1-slice INT8 quant: d_act_bf16 [P, I] -> w.xh [P, I] + w.xs [P, I/64]
    detail::pm_launch_fwht128_split_i8_bf16(d_act_bf16, P, I, reinterpret_cast<int8_t*>(w.xh), w.xs, s);

    // 5) Build unified 5-bucket lists for W_dn + launch W_dn -> d_ye_bf16 [P, D]
    k_build_moe_buckets<true><<<1, 256, 0, s>>>(w.exp_start, w.exp_cnt, w.n_exp, desc, layer_base, slab_ptrs,
                                                w.code_tile_e, w.code_tile_j, sub_stride, w.code_ntiles, dn_mask, dot4_max);
    tc8_v3_launch_phase(w, sec4, desc, layer_base, slab_ptrs, P, top_k, D, I, I, sub_stride, dn_mask, dn_code_cnt,
                        reinterpret_cast<const int8_t*>(w.xh), w.xs, d_ye_bf16, true, false, dot4_max, s);
    return true;
#else
    (void)w; (void)sec4; (void)desc; (void)layer_base; (void)slab_ptrs; (void)d_idx; (void)N; (void)top_k; (void)D; (void)I;
    (void)d_xr; (void)d_act_bf16; (void)d_ye_bf16; (void)gu_mask; (void)dn_mask; (void)s;
    (void)gu_code_cnt; (void)dn_code_cnt; (void)reuse_dense_xr; (void)sxd_is_inv;
    return false;
#endif
}

size_t dense_ws_bytes(size_t max_elems, size_t max_part_floats) {
    if (max_elems == 0) return 0;
    const size_t eff_part = (max_part_floats > 0) ? max_part_floats : moe_default_part_floats();
    const bool need_x2 = moe_default_need_x2();
    const size_t sz_x = moe_align256(max_elems);
    const size_t sz_xs = moe_align256((max_elems / 64u) * sizeof(float));
    const size_t sz_part = moe_align256(eff_part * sizeof(float));
    return (need_x2 ? sz_x * 2u : sz_x) + sz_xs + sz_part;
}

bool dense_reserve(size_t max_elems, size_t max_part_floats, int max_streams,
                   void* ext_slot0, size_t ext_slot0_bytes) {
    if (max_elems == 0) return true;
    const size_t eff_part = (max_part_floats > 0) ? max_part_floats : moe_default_part_floats();
    const int nst = std::max(1, std::min(max_streams, kMaxDenseStreams));
    const bool need_x2 = moe_default_need_x2();
    std::lock_guard<std::mutex> lk(g_dw_mu);
    for (int i = 0; i < nst; ++i) {
        const size_t slot_elems = (i == 0) ? max_elems : std::max<size_t>(max_elems / 2u, 1ULL << 20);
        const size_t slot_part = (i == 0) ? eff_part : (eff_part / 2u);
        if (i == 0 && ext_slot0 != nullptr && ext_slot0_bytes >= dense_ws_bytes(slot_elems, slot_part)) {
            DenseWsH& ws = g_dense_ws[0];
            if (ws.owned) moe_scratch_free(ws.slab, ws.from_pool);
            const size_t sz_x = moe_align256(slot_elems);
            const size_t sz_xs = moe_align256((slot_elems / 64u) * sizeof(float));
            const size_t sz_part = moe_align256(slot_part * sizeof(float));
            const size_t x_total = need_x2 ? (sz_x * 2u) : sz_x;
            uint8_t* base = static_cast<uint8_t*>(ext_slot0);
            ws.slab = base; ws.from_pool = false; ws.owned = false; ws.in_use = false; ws.stream = nullptr;
            ws.x1 = reinterpret_cast<int8_t*>(base);
            ws.x2 = need_x2 ? reinterpret_cast<int8_t*>(base + sz_x) : nullptr;
            ws.xs = reinterpret_cast<float*>(base + x_total);
            ws.part = (sz_part > 0) ? reinterpret_cast<float*>(base + x_total + sz_xs) : nullptr;
            ws.x_cap = slot_elems; ws.part_cap = slot_part;
            continue;
        }
        if (!dense_ws_alloc_locked(g_dense_ws[i], slot_elems, slot_part, need_x2)) return false;
    }
    return true;
}

bool dense_gemm(const uint8_t* W, int code, int rows, int K, const int8_t* qp, const float* ep, const float* x, int N, float* out, int out_stride, cudaStream_t s) {
    return dense_gemm_hip_impl(W, code, rows, K, qp, ep, x, N, out, out_stride, s, 0);
}
bool dense_gemm_reuse(const uint8_t* W, int code, int rows, int K, const int8_t* qp, const float* ep, const float* x, int N, float* out, int out_stride, cudaStream_t s) {
    return dense_gemm_hip_impl(W, code, rows, K, qp, ep, x, N, out, out_stride, s, 1);
}
bool dense_gemm_fwht(const uint8_t* W, int code, int rows, int K, const int8_t* qp, const float* ep, const float* x, int N, float* out, int out_stride, cudaStream_t s) {
    return dense_gemm_hip_impl(W, code, rows, K, qp, ep, x, N, out, out_stride, s, 2);
}
bool dense_gemm_fwht_h16(const uint8_t* W, int code, int rows, int K, const uint16_t* y16, int N, float* out, int out_stride, cudaStream_t s) {
    return dense_gemm_hip_impl(W, code, rows, K, nullptr, nullptr, y16, N, out, out_stride, s, 3);
}

bool dense_ws_prepare_i8(size_t elems, cudaStream_t s, int8_t*& x1_out, float*& xs_out) {
    x1_out = nullptr; xs_out = nullptr;
    if (g_pf_i8_dense <= 0 || elems == 0 || (elems & 63u) != 0) return false;
    int dev = 0;
    cudaGetDevice(&dev);
    if (halo_q4_mode(dev) != 2 || !grouped_tc_available(dev)) return false;
    const auto& rcfg = Q4RuntimeConfig::get();
    static const int use_dir = Q4RuntimeConfig::env_int("STRATA_Q4_PF_I8_DIR", 1);
    if (rcfg.halo_pf_i8_ns != 1 || !rcfg.dir_wire || !use_dir) return false;
    DenseWsH* ws = dense_ws_for_stream(s);
    if (!ws) return false;
    if (elems > ws->x_cap || !ws->x1 || !ws->xs) {
        std::lock_guard<std::mutex> lk(g_dw_mu);
        if (!dense_ws_alloc_locked(*ws, elems, ws->part_cap ? ws->part_cap : moe_default_part_floats(), false)) return false;
    }
    x1_out = ws->x1;
    xs_out = ws->xs;
    return true;
}

void swiglu_mul(const float* g, const float* u, float* out, size_t n, cudaStream_t s) {
    detail::pm_launch_swiglu_mul(g, u, out, n, s);
}

bool dense_gemm_gdn_in_fused(const uint8_t*, int, int, const uint8_t*, int, int, const float*, const float*, int, int,
                             const float*, const float*, int, float*, float*, float*, float*, bool, cudaStream_t) {
    return false;
}

void dense_release() {
    std::lock_guard<std::mutex> lk(g_dw_mu);
    for (int i = 0; i < kMaxDenseStreams; ++i) {
        if (g_dense_ws[i].owned) moe_scratch_free(g_dense_ws[i].slab, g_dense_ws[i].from_pool);
        g_dense_ws[i] = DenseWsH{};
    }
}

namespace debug {
void div255_all(float* out256, cudaStream_t s) { (void)out256; (void)s; }
void decode_sb(int code, const uint8_t* blocks, int n_sb, float* out, cudaStream_t s) { (void)code; (void)blocks; (void)n_sb; (void)out; (void)s; }
void dot_rows(int code, const uint8_t* W, int rows, int K, const float* x, const Q8Blk* q8, float* out, cudaStream_t s) { (void)code; (void)W; (void)rows; (void)K; (void)x; (void)q8; (void)out; (void)s; }
}  // namespace debug

}  // namespace strata::q4lite::gpu
