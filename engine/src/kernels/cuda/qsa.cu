// src/kernels/cuda/qsa.cu - Active QSA kernels used by qwen4-engine (kv_append_step, indexer_key_append).
// Dead legacy single-step / gather / attend / gate / host-wrapper kernels removed for gfx1103 build slimming.
#include "strata/kernels/qsa.hpp"

#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/rope.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

constexpr int THREADS = 128;

void fail(const char* what) {
    std::fprintf(stderr, "qsa: %s\n", what);
    std::exit(1);
}

void check_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa: %s launch: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

void check_sync(const char* what) {
    const cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa: %s (synchronise): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

void validate(const QsaShapes& s, const char* who) {
    if (s.n_head <= 0 || s.n_head_kv <= 0 || s.head_dim <= 0 || s.idx_dim <= 0 || s.idx_n_head <= 0 ||
        s.idx_block < 2 || s.page_size < 1) {
        std::fprintf(stderr, "qsa: %s: geometry is not set up\n", who);
        std::exit(1);
    }
    if (s.n_head % s.n_head_kv != 0) {
        std::fprintf(stderr, "qsa: %s: n_head %lld is not a multiple of n_head_kv %lld\n", who,
                     (long long) s.n_head, (long long) s.n_head_kv);
        std::exit(1);
    }
    if (s.head_dim % 4 != 0) {
        std::fprintf(stderr, "qsa: %s: head_dim %lld must be a multiple of 4 (the gather copies uint2)\n", who,
                     (long long) s.head_dim);
        std::exit(1);
    }
    if (s.n_rot <= 0 || s.n_rot % 2 != 0 || s.n_rot > s.head_dim || s.n_rot > s.idx_dim) {
        std::fprintf(stderr, "qsa: %s: n_rot %lld must be even and <= head_dim %lld and idx_dim %lld\n", who,
                     (long long) s.n_rot, (long long) s.head_dim, (long long) s.idx_dim);
        std::exit(1);
    }
    if (s.idx_n_head > 32) {
        std::fprintf(stderr, "qsa: %s: idx_n_head %lld > 32 (one warp per indexer head)\n", who,
                     (long long) s.idx_n_head);
        std::exit(1);
    }
}

// ================= 1. kv_append =================

__global__ void kv_append_kernel(uint16_t* __restrict__ k_pool, uint16_t* __restrict__ v_pool,
                                 const int32_t* __restrict__ table, const int32_t* __restrict__ step,
                                 const float* __restrict__ kcur, const float* __restrict__ vcur, int kv_heads,
                                 int head_dim, int page_size, KvHostPools host) {
    const long long pos = (long long) __ldg(step + kStepPos);
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= kv_heads * head_dim) return;
    const int h = i / head_dim, d = i - h * head_dim;
    const long long page = (long long) table[pos / page_size];
    if (page >= 0) {
        const long long row = (page * kv_heads + h) * page_size + (pos % page_size);
        k_pool[row * head_dim + d] = f16_from_f32(kcur[i]);
        v_pool[row * head_dim + d] = f16_from_f32(vcur[i]);
    }
    if (host.k_pool != nullptr) {
        const long long row = ((pos / page_size) * kv_heads + h) * page_size + (pos % page_size);
        host.k_pool[row * head_dim + d] = f16_from_f32(kcur[i]);
        host.v_pool[row * head_dim + d] = f16_from_f32(vcur[i]);
    }
}

// ================= 2. indexer_key_append =================

__global__ void indexer_key_append_kernel(const float* __restrict__ raw, const int32_t* __restrict__ pos_dev,
                                          int pos_base, const float* __restrict__ w_k_norm, float eps,
                                          float* __restrict__ tail, float* __restrict__ dead,
                                          float* __restrict__ pooled, int32_t* __restrict__ block_pos,
                                          int idx_dim, int r, int n_rot, const float* __restrict__ cos_tab,
                                          const float* __restrict__ sin_tab, const int32_t* __restrict__ mtab) {
    extern __shared__ double s_mean[];   // idx_dim doubles
    const int d = threadIdx.x;
    const int pos = (int) __ldg(pos_dev);
    const int slot = pos % r;

    if (slot < r - 1) tail[(size_t) slot * idx_dim + d] = raw[d];

    if (pos == 0) {
        double p = (double) raw[d];
        double ss = 0.0;
        for (int i = 0; i < idx_dim; ++i) {
            const double v = (double) raw[i];
            ss = __dadd_rn(ss, __dmul_rn(v, v));
        }
        const double inv = __ddiv_rn(1.0, __dsqrt_rn(ss / (double) idx_dim + (double) eps));
        float y = (float) (p * inv * (double) w_k_norm[d]);
        if (d < n_rot) y *= cos_tab[d % (n_rot / 2)];
        dead[d] = y;
        pooled[d] = y;
    }

    if (slot != r - 1) return;
    __syncthreads();

    double m = 0.0;
    for (int j = 0; j < r - 1; ++j) m = __dadd_rn(m, (double) tail[(size_t) j * idx_dim + d]);
    m = __dadd_rn(m, (double) raw[d]);
    m = m / (double) r;
    s_mean[d] = m;
    __syncthreads();

    double ss = 0.0;
    for (int i = 0; i < idx_dim; ++i) ss = __dadd_rn(ss, __dmul_rn(s_mean[i], s_mean[i]));
    const double inv = __ddiv_rn(1.0, __dsqrt_rn(ss / (double) idx_dim + (double) eps));

    const int b = pos / r;
    pooled[(size_t) b * idx_dim + d] = (float) (m * inv * (double) w_k_norm[d]);
    pooled[(size_t) (b + 1) * idx_dim + d] = dead[d];
    if (d == 0) *block_pos = (int32_t) (pos_base + b * r);
    __syncthreads();

    const int half = n_rot / 2;
    if (d < half) {
        float* row = pooled + (size_t) b * idx_dim;
        const size_t toff = (size_t) mrope_pos(mtab, pos_base + b * r, d) * half;
        rope_neox_pair(row[d], row[half + d], cos_tab[toff + d], sin_tab[toff + d], row[d], row[half + d]);
    }
}

inline unsigned grid_for(long long n, int threads) {
    return (unsigned) ((n + threads - 1) / threads);
}

}  // namespace

void kv_append_step(uint16_t* k_pool, uint16_t* v_pool, const int32_t* page_table, const int32_t* step,
                    const float* kcur, const float* vcur, const QsaShapes& s, void* stream, const KvHostPools* host) {
    validate(s, "kv_append");
    if (step == nullptr) fail("kv_append: step is null");
    const long long n = s.n_head_kv * s.head_dim;
    kv_append_kernel<<<grid_for(n, THREADS), THREADS, 0, (cudaStream_t) stream>>>(
        k_pool, v_pool, page_table, step, kcur, vcur, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size,
        host ? *host : KvHostPools{});
    check_launch("kv_append");
    if (stream == nullptr) check_sync("kv_append");
}

void indexer_key_append(const float* raw, const int32_t* pos_dev, int32_t pos_base, const float* w_k_norm,
                        float eps, const QsaIndexerBuffers& b, const QsaShapes& s, const float* cos_tab,
                        const float* sin_tab, void* stream) {
    validate(s, "indexer_key_append");
    if (pos_dev == nullptr) fail("indexer_key_append: pos_dev is null");
    if (b.tail == nullptr || b.dead == nullptr || b.pooled == nullptr || b.block_pos == nullptr)
        fail("indexer_key_append: the indexer buffers are not all set (tail/dead/pooled/block_pos)");
    const int threads = (int) s.idx_dim;
    const size_t smem = (size_t) s.idx_dim * sizeof(double);
    indexer_key_append_kernel<<<1, threads, smem, (cudaStream_t) stream>>>(
        raw, pos_dev, (int) pos_base, w_k_norm, eps, b.tail, b.dead, b.pooled, b.block_pos, (int) s.idx_dim,
        (int) s.idx_block, (int) s.n_rot, cos_tab, sin_tab, mrope_table());
    check_launch("indexer_key_append");
    if (stream == nullptr) check_sync("indexer_key_append");
}

}  // namespace strata::kernels
