// src/ling32/ling32_vision_gpu.cu - see ling32_vision_gpu.hpp.  float32 kernels: tiled SGEMM (BF16 or float weights), LayerNorm, 2-D rope, an online-softmax attention (no S x S matrix),
// GELU, the position-grid interpolation.  Written for this encoder from the model's definition (nothing taken from other engines).
#include "ling32_vision_gpu.hpp"

#include "q4/mem_pool.hpp"
#include "strata/artifact/strata_reader.hpp"
#include "strata/ling32/ling32_json.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>

namespace strata::ling32 {

namespace {

bool cuok(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}

__device__ __forceinline__ float bf2f(uint16_t v) { return __uint_as_float(static_cast<uint32_t>(v) << 16); }

// ---------------------------------------------------------------------------------------------------------------- SGEMM
// C[m, n] = (add ? C : 0) + bias[n] + sum_k A[m, k] * W[n, k];  A float [M, lda], W BF16 or float [N, ldw]; K % 4 == 0, lda and ldw multiples of 4.
// 64 x 64 tile, 16 deep, 256 threads, 4 x 4 per thread, plain fp32 FMA (the arithmetic is the reference's, up to summation order).
constexpr int BM = 64, BN = 64, BK = 16;
template <bool WBF16>
__global__ void __launch_bounds__(256) sgemm_kernel(int M, int N, int K, const float* __restrict__ A, int lda, const void* __restrict__ Wp, int ldw, const float* __restrict__ bias, float* __restrict__ C,
                                                     int ldc, int add) {
    __shared__ float As[BK][BM + 4];
    __shared__ float Bs[BK][BN + 4];
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const int lrow = tid >> 2, lk = (tid & 3) * 4;     // loader: row 0..63, k offset 0 / 4 / 8 / 12
    float acc[4][4] = {};
    for (int k0 = 0; k0 < K; k0 += BK) {
        float4 a = make_float4(0.f, 0.f, 0.f, 0.f), b = make_float4(0.f, 0.f, 0.f, 0.f);
        if (m0 + lrow < M && k0 + lk < K) a = *reinterpret_cast<const float4*>(A + static_cast<size_t>(m0 + lrow) * lda + k0 + lk);
        if (n0 + lrow < N && k0 + lk < K) {
            if (WBF16) {
                const uint2 u = *reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(Wp) + static_cast<size_t>(n0 + lrow) * ldw + k0 + lk);
                b = make_float4(__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xffff0000u), __uint_as_float(u.y << 16), __uint_as_float(u.y & 0xffff0000u));
            } else {
                b = *reinterpret_cast<const float4*>(static_cast<const float*>(Wp) + static_cast<size_t>(n0 + lrow) * ldw + k0 + lk);
            }
        }
        As[lk + 0][lrow] = a.x; As[lk + 1][lrow] = a.y; As[lk + 2][lrow] = a.z; As[lk + 3][lrow] = a.w;
        Bs[lk + 0][lrow] = b.x; Bs[lk + 1][lrow] = b.y; Bs[lk + 2][lrow] = b.z; Bs[lk + 3][lrow] = b.w;
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            const float4 av = *reinterpret_cast<const float4*>(&As[kk][ty * 4]);
            const float4 bv = *reinterpret_cast<const float4*>(&Bs[kk][tx * 4]);
            const float ar[4] = {av.x, av.y, av.z, av.w}, br[4] = {bv.x, bv.y, bv.z, bv.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(ar[i], br[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int m = m0 + ty * 4 + i;
        if (m >= M) continue;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n = n0 + tx * 4 + j;
            if (n >= N) continue;
            float v = acc[i][j] + (bias ? bias[n] : 0.0f);
            float* c = C + static_cast<size_t>(m) * ldc + n;
            *c = add ? *c + v : v;
        }
    }
}

void gemm(int M, int N, int K, const float* A, int lda, const void* W, bool bf16, int ldw, const float* bias, float* C, int ldc, bool add, cudaStream_t s) {
    const dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
    if (bf16) sgemm_kernel<true><<<grid, 256, 0, s>>>(M, N, K, A, lda, W, ldw, bias, C, ldc, add ? 1 : 0);
    else sgemm_kernel<false><<<grid, 256, 0, s>>>(M, N, K, A, lda, W, ldw, bias, C, ldc, add ? 1 : 0);
}

// ---------------------------------------------------------------------------------------------------------------- small kernels
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// LayerNorm over D per row; one warp per row (D = 1152: 36 values per lane); two passes, float accumulation in a fixed order
__global__ void layernorm_kernel(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b, float* __restrict__ y, int rows, int D, float eps) {
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (row >= rows) return;
    const float* xr = x + static_cast<size_t>(row) * D;
    float s = 0;
    for (int i = lane; i < D; i += 32) s += xr[i];
    const float mu = warp_sum(s) / D;
    float v = 0;
    for (int i = lane; i < D; i += 32) { const float d = xr[i] - mu; v += d * d; }
    const float inv = rsqrtf(warp_sum(v) / D + eps);
    float* yr = y + static_cast<size_t>(row) * D;
    for (int i = lane; i < D; i += 32) yr[i] = (xr[i] - mu) * inv * w[i] + b[i];
}

__global__ void gelu_tanh_kernel(float* __restrict__ x, size_t n) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const float v = x[i];
        x[i] = 0.5f * v * (1.0f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v)));
    }
}
__global__ void gelu_erf_kernel(float* __restrict__ x, size_t n) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const float v = x[i];
        x[i] = 0.5f * v * (1.0f + erff(v * 0.7071067811865476f));
    }
}

// position grid: x[patch] += bilinear(pos grid at (row, col)); patches are in merge-block order.  One block per patch.
__global__ void pos_embed_kernel(float* __restrict__ x, const uint16_t* __restrict__ pos, int gh, int gw, int side, int D, int M2) {
    const int p = blockIdx.x;
    const int dx = p % M2, dy = (p / M2) % M2, bc = (p / (M2 * M2)) % (gw / M2), br = p / (M2 * M2 * (gw / M2));
    const int row = br * M2 + dy, col = bc * M2 + dx;
    const double hi = gh > 1 ? row * (static_cast<double>(side - 1) / (gh - 1)) : 0.0, wi = gw > 1 ? col * (static_cast<double>(side - 1) / (gw - 1)) : 0.0;
    const int hf = static_cast<int>(hi), wf = static_cast<int>(wi), hc = min(hf + 1, side - 1), wc = min(wf + 1, side - 1);
    const double dh = hi - hf, dw = wi - wf;
    const float w11 = static_cast<float>(dh * dw), w10 = static_cast<float>(dh - dh * dw), w01 = static_cast<float>(dw - dh * dw), w00 = static_cast<float>(1 - dh - (dw - dh * dw));
    const uint16_t *p00 = pos + (static_cast<size_t>(hf) * side + wf) * D, *p01 = pos + (static_cast<size_t>(hf) * side + wc) * D, *p10 = pos + (static_cast<size_t>(hc) * side + wf) * D,
                   *p11 = pos + (static_cast<size_t>(hc) * side + wc) * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) x[static_cast<size_t>(p) * D + i] += bf2f(p00[i]) * w00 + bf2f(p01[i]) * w01 + bf2f(p10[i]) * w10 + bf2f(p11[i]) * w11;
}

// 2-D rope on q and k inside qkv [S, 3D]: head dims 0..17 use the row angle, 18..35 the column angle (dim j pairs with j + 36).  grid S, block 128: (part, head, j)
__global__ void rope_kernel(float* __restrict__ qkv, const int* __restrict__ prow, const int* __restrict__ pcol, int H, int hd, int D) {
    const int s = blockIdx.x, half = hd / 2, nf = half / 2;
    for (int idx = threadIdx.x; idx < 2 * H * half; idx += blockDim.x) {
        const int part = idx / (H * half), hh = (idx / half) % H, j = idx % half;
        const int pos = j < nf ? prow[s] : pcol[s];
        const int f = j % nf;
        const double inv = 1.0 / pow(10000.0, static_cast<double>(2 * f) / half);
        float si, co;
        sincosf(static_cast<float>(pos * inv), &si, &co);
        float* v = qkv + static_cast<size_t>(s) * 3 * D + part * D + hh * hd;
        const float a = v[j], b = v[j + half];
        v[j] = a * co - b * si;
        v[j + half] = b * co + a * si;
    }
}

// full attention inside the picture, online softmax; one warp per query row, 8 queries and 64 keys per tile.  hd must be 72 (3 values per lane: dims lane, lane + 32, lane + 64 < 72).
constexpr int AQ = 8, AK = 64, AHD = 72;
__global__ void __launch_bounds__(256) attention_kernel(const float* __restrict__ qkv, float* __restrict__ out, int S, int H, int D, float scale) {
    __shared__ float qs[AQ][AHD];
    __shared__ float Ks[AK][AHD + 1];
    __shared__ float Vs[AK][AHD];
    __shared__ float ps[AQ][AK];
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, hh = blockIdx.y, q = blockIdx.x * AQ + w;
    const size_t rs = static_cast<size_t>(3) * D;
    if (q < S)
        for (int d = lane; d < AHD; d += 32) qs[w][d] = qkv[q * rs + hh * AHD + d];
    float o[3] = {0.f, 0.f, 0.f}, m = -INFINITY, l = 0.f;
    for (int j0 = 0; j0 < S; j0 += AK) {
        __syncthreads();
        for (int i = threadIdx.x; i < AK * AHD; i += blockDim.x) {
            const int j = i / AHD, d = i % AHD;
            const bool ok = j0 + j < S;
            Ks[j][d] = ok ? qkv[(j0 + j) * rs + D + hh * AHD + d] : 0.f;
            Vs[j][d] = ok ? qkv[(j0 + j) * rs + 2 * D + hh * AHD + d] : 0.f;
        }
        __syncthreads();
        if (q < S) {
            float s0 = 0.f, s1 = 0.f;
#pragma unroll 8
            for (int d = 0; d < AHD; ++d) {
                const float qd = qs[w][d];
                s0 = fmaf(qd, Ks[lane][d], s0);
                s1 = fmaf(qd, Ks[lane + 32][d], s1);
            }
            s0 = (j0 + lane < S) ? s0 * scale : -INFINITY;
            s1 = (j0 + lane + 32 < S) ? s1 * scale : -INFINITY;
            const float mn = fmaxf(m, warp_max(fmaxf(s0, s1)));
            const float corr = __expf(m - mn);   // exp(-inf) = 0 on the first tile
            const float p0 = expf(s0 - mn), p1 = expf(s1 - mn);
            l = l * corr + warp_sum(p0 + p1);
            m = mn;
            ps[w][lane] = p0;
            ps[w][lane + 32] = p1;
            __syncwarp();
            o[0] *= corr; o[1] *= corr; o[2] *= corr;
#pragma unroll 8
            for (int j = 0; j < AK; ++j) {
                const float p = ps[w][j];
                o[0] = fmaf(p, Vs[j][lane], o[0]);
                o[1] = fmaf(p, Vs[j][lane + 32], o[1]);
                if (lane < AHD - 64) o[2] = fmaf(p, Vs[j][lane + 64], o[2]);
            }
            __syncwarp();
        }
    }
    if (q < S) {
        const float inv = 1.0f / l;
        float* op = out + static_cast<size_t>(q) * D + hh * AHD;
        op[lane] = o[0] * inv;
        op[lane + 32] = o[1] * inv;
        if (lane < AHD - 64) op[lane + 64] = o[2] * inv;
    }
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------- the encoder object
struct VisionGpu::Dev {
    uint8_t* arena = nullptr;
    bool arena_from_pool = false;
    uint64_t bytes = 0;
    uint16_t *patch_w = nullptr, *pos = nullptr, *lp0_w = nullptr, *lp2_w = nullptr;
    float *patch_b = nullptr, *merger_w = nullptr, *merger_b = nullptr, *lp0_b = nullptr, *lp2_b = nullptr;
    struct Blk {
        float *n1w, *n1b, *n2w, *n2b, *qkv_b, *proj_b, *fc1_b, *fc2_b;
        uint16_t *qkv_w, *proj_w, *fc1_w, *fc2_w;
    };
    std::vector<Blk> blk;
};

uint64_t vision_gpu_total_bytes(int device) {
    size_t f = 0, t = 0;
    int cur = 0;
    cudaGetDevice(&cur);
    if (cudaSetDevice(device) != cudaSuccess) return 0;
    if (cudaMemGetInfo(&f, &t) != cudaSuccess) t = 0;
    cudaSetDevice(cur);
    return t;
}

VisionGpu::VisionGpu(const std::string& vision_file, int device, double idle_seconds) : file_(vision_file), device_(device), idle_(idle_seconds) {
    last_use_ = std::chrono::steady_clock::now();
    if (idle_ > 0.0) th_ = std::thread([this] { idle_loop(); });
}

VisionGpu::~VisionGpu() {
    {
        std::lock_guard<std::mutex> g(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    if (th_.joinable()) th_.join();
    std::lock_guard<std::mutex> g(mu_);
    unload_locked();
}

bool VisionGpu::loaded() const {
    std::lock_guard<std::mutex> g(mu_);
    return d_ != nullptr;
}
uint64_t VisionGpu::device_bytes() const {
    std::lock_guard<std::mutex> g(mu_);
    return d_ ? d_->bytes : 0;
}
void VisionGpu::set_idle_seconds(double s) {
    bool spawn = false;
    {
        std::lock_guard<std::mutex> g(mu_);
        idle_ = s;
        spawn = (idle_ > 0.0 && !stop_ && !th_.joinable());
    }
    if (spawn) th_ = std::thread([this] { idle_loop(); });
    cv_.notify_all();
}
void VisionGpu::unload() {
    std::lock_guard<std::mutex> g(mu_);
    unload_locked();
}

void VisionGpu::unload_locked() {
    if (!d_) return;
    cudaSetDevice(device_);
    cudaDeviceSynchronize();
    if (d_->arena_from_pool) {
        if (strata::q4lite::global_pool().active())
            strata::q4lite::global_pool().free_slice(strata::q4lite::ArenaKind::VisionTransient, d_->arena);
    } else {
        cudaFree(d_->arena);
    }
    delete d_;
    d_ = nullptr;
    ++unloads_;
    if (on_unload_) on_unload_();
}

void VisionGpu::idle_loop() {
    std::unique_lock<std::mutex> lk(mu_);
    while (!stop_) {
        if (!d_ || idle_ <= 0) {
            cv_.wait(lk);
            continue;
        }
        const auto deadline = last_use_ + std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(idle_));
        if (std::chrono::steady_clock::now() >= deadline) {
            if (!busy_) unload_locked();
            else cv_.wait_for(lk, std::chrono::milliseconds(200));
            continue;
        }
        cv_.wait_until(lk, deadline);
    }
}

bool VisionGpu::load_locked(std::string& err) {
    if (d_) return true;

    // Fast path for Qwen4 Vision shards: validate header + manifest (<1 ms), read Section 3 in one
    // contiguous 4T O_DIRECT transfer (~260 ms for 852 MiB), widen small BF16 biases/norms (~600 KiB),
    // and upload in two bulk H2D transfers.
    {
        VisionWeights probe;
        if (!probe.load(file_, err, /*header_only=*/true)) return false;
        if (probe.c.qwen) {
            artifact::StrataFileReader rd;
            if (rd.open(file_, err)) {
                const auto& sec = rd.header().sections[3];
                struct Span { uint64_t off = 0, bytes = 0; };
                std::map<std::string, Span> spans;
                bool manifest_ok = sec.byte_length > 0;
                if (manifest_ok) {
                    try {
                        const json::JVal m = json::json_parse(rd.manifest_json());
                        const json::JVal& ts = m.at("tensors");
                        for (size_t i = 0; i < ts.size(); ++i) {
                            const json::JVal& t = ts[i];
                            Span sp;
                            sp.off = static_cast<uint64_t>(t.at("offset").i());
                            sp.bytes = static_cast<uint64_t>((t.get("bytes") ? t.at("bytes") : t.at("nbytes")).i());
                            spans[t.at("name").str()] = sp;
                        }
                    } catch (...) {
                        manifest_ok = false;
                    }
                }
                auto get_w = [&](const std::string& name, uint64_t& off_out) -> bool {
                    auto it = spans.find(name);
                    if (it == spans.end() || (it->second.off & 7ull) != 0 ||
                        it->second.off > sec.byte_length || it->second.bytes > sec.byte_length - it->second.off)
                        return false;
                    off_out = it->second.off;
                    return true;
                };
                auto get_b = [&](const std::string& name, Span& sp_out) -> bool {
                    auto it = spans.find(name);
                    if (it == spans.end() || (it->second.bytes & 1ull) != 0 ||
                        it->second.off > sec.byte_length || it->second.bytes > sec.byte_length - it->second.off)
                        return false;
                    sp_out = it->second;
                    return true;
                };
                uint64_t o_patch_w = 0, o_pos = 0, o_lp0_w = 0, o_lp2_w = 0;
                Span s_patch_b, s_mw, s_mb, s_lp0_b, s_lp2_b;
                struct BlkMeta {
                    uint64_t qkv_w = 0, proj_w = 0, fc1_w = 0, fc2_w = 0;
                    Span n1w, n1b, n2w, n2b, qkv_b, proj_b, fc1_b, fc2_b;
                };
                std::vector<BlkMeta> bmeta(static_cast<size_t>(probe.c.depth));
                bool layout_ok = manifest_ok &&
                                 get_w("model.visual.patch_embed.proj.weight", o_patch_w) &&
                                 get_b("model.visual.patch_embed.proj.bias", s_patch_b) &&
                                 get_w("model.visual.pos_embed.weight", o_pos) &&
                                 get_b("model.visual.merger.norm.weight", s_mw) &&
                                 get_b("model.visual.merger.norm.bias", s_mb) &&
                                 get_w("model.visual.merger.linear_fc1.weight", o_lp0_w) &&
                                 get_b("model.visual.merger.linear_fc1.bias", s_lp0_b) &&
                                 get_w("model.visual.merger.linear_fc2.weight", o_lp2_w) &&
                                 get_b("model.visual.merger.linear_fc2.bias", s_lp2_b);
                for (int i = 0; layout_ok && i < probe.c.depth; ++i) {
                    const std::string p = "model.visual.blocks." + std::to_string(i) + ".";
                    BlkMeta& bm = bmeta[static_cast<size_t>(i)];
                    layout_ok = get_b(p + "norm1.weight", bm.n1w) && get_b(p + "norm1.bias", bm.n1b) &&
                                get_b(p + "norm2.weight", bm.n2w) && get_b(p + "norm2.bias", bm.n2b) &&
                                get_w(p + "attn.qkv.weight", bm.qkv_w) && get_b(p + "attn.qkv.bias", bm.qkv_b) &&
                                get_w(p + "attn.proj.weight", bm.proj_w) && get_b(p + "attn.proj.bias", bm.proj_b) &&
                                get_w(p + "mlp.linear_fc1.weight", bm.fc1_w) && get_b(p + "mlp.linear_fc1.bias", bm.fc1_b) &&
                                get_w(p + "mlp.linear_fc2.weight", bm.fc2_w) && get_b(p + "mlp.linear_fc2.bias", bm.fc2_b);
                }
                if (layout_ok) {
                    // T1: Stream Section 1 in 32 MiB chunks directly to GPU arena while widening overlapping BF16 bias/norm spans
                    // instead of holding an 852 MiB host copy simultaneously with the 854 MiB GPU arena (-820 MiB peak Vision RAM).
                    struct WidenJob { uint64_t off, bytes; size_t dst_idx; };
                    std::vector<WidenJob> wjobs;
                    wjobs.reserve(5 + static_cast<size_t>(probe.c.depth) * 8);
                    size_t f32_count = 0;
                    auto plan_widen = [&](const Span& sp) -> size_t {
                        const size_t at = f32_count;
                        const size_t n = static_cast<size_t>(sp.bytes / 2);
                        const size_t pad = (n + 63) & ~size_t(63);
                        wjobs.push_back({sp.off, sp.bytes, at});
                        f32_count += pad;
                        return at;
                    };
                    const size_t f_patch_b = plan_widen(s_patch_b), f_mw = plan_widen(s_mw), f_mb = plan_widen(s_mb),
                                 f_lp0_b = plan_widen(s_lp0_b), f_lp2_b = plan_widen(s_lp2_b);
                    struct BlkF32 { size_t n1w, n1b, n2w, n2b, qkv_b, proj_b, fc1_b, fc2_b; };
                    std::vector<BlkF32> bf(static_cast<size_t>(probe.c.depth));
                    for (int i = 0; i < probe.c.depth; ++i) {
                        const BlkMeta& bm = bmeta[static_cast<size_t>(i)];
                        bf[static_cast<size_t>(i)] = {plan_widen(bm.n1w), plan_widen(bm.n1b), plan_widen(bm.n2w), plan_widen(bm.n2b),
                                                      plan_widen(bm.qkv_b), plan_widen(bm.proj_b), plan_widen(bm.fc1_b), plan_widen(bm.fc2_b)};
                    }

                    cfg_ = probe.c;
                    if (!cuok(cudaSetDevice(device_), "cudaSetDevice", err)) return false;
                    const uint64_t sec_aligned = (sec.byte_length + 255ull) & ~255ull;
                    const uint64_t f32_bytes = static_cast<uint64_t>(f32_count) * sizeof(float);
                    const uint64_t total = sec_aligned + f32_bytes;
                    uint8_t* arena = nullptr;
                    bool arena_from_pool = false;
                    if (strata::q4lite::global_pool().active()) {
                        arena = static_cast<uint8_t*>(strata::q4lite::global_pool().alloc(
                            strata::q4lite::ArenaKind::VisionTransient, static_cast<size_t>(total), 256, "vision_weights", err));
                        if (!arena) return false;
                        arena_from_pool = true;
                    } else {
                        if (!cuok(cudaMalloc(reinterpret_cast<void**>(&arena), total), "cudaMalloc (vision weights)", err)) return false;
                    }
                    auto free_arena = [&]() {
                        if (arena_from_pool) {
                            if (strata::q4lite::global_pool().active())
                                strata::q4lite::global_pool().free_slice(strata::q4lite::ArenaKind::VisionTransient, arena);
                        } else {
                            cudaFree(arena);
                        }
                    };

                    const size_t sec_sz = static_cast<size_t>(sec.byte_length);
                    constexpr size_t kChunkMax = 32ull << 20;
                    const size_t chunk_cap = (std::min(sec_sz, kChunkMax) + 4095ull) & ~size_t(4095);
                    void* raw_chunk = nullptr;
                    if (posix_memalign(&raw_chunk, 4096, chunk_cap) != 0 || !raw_chunk) {
                        free_arena();
                        err = "vision gpu: failed to allocate aligned 32 MiB streaming buffer";
                        return false;
                    }
                    std::unique_ptr<uint8_t, decltype(&std::free)> chunk_buf(static_cast<uint8_t*>(raw_chunk), &std::free);
                    std::vector<float> f32_host(f32_count, 0.0f);

                    for (uint64_t off = 0; off < sec.byte_length; off += kChunkMax) {
                        const size_t n = static_cast<size_t>(std::min<uint64_t>(kChunkMax, sec.byte_length - off));
                        if (!rd.read_at(sec.file_offset + off, chunk_buf.get(), n, err)) {
                            free_arena();
                            return false;
                        }
                        if (!cuok(cudaMemcpy(arena + off, chunk_buf.get(), n, cudaMemcpyHostToDevice), "cudaMemcpy (vision section chunk)", err)) {
                            free_arena();
                            return false;
                        }
                        const uint64_t c_end = off + n;
                        for (const WidenJob& wj : wjobs) {
                            const uint64_t lo = std::max<uint64_t>(wj.off, off);
                            const uint64_t hi = std::min<uint64_t>(wj.off + wj.bytes, c_end);
                            if (lo >= hi) continue;
                            const size_t elem0 = static_cast<size_t>((lo - wj.off) / 2);
                            const size_t cnt = static_cast<size_t>((hi - lo) / 2);
                            const uint8_t* src = chunk_buf.get() + static_cast<size_t>(lo - off);
                            float* dst = f32_host.data() + wj.dst_idx + elem0;
                            for (size_t k = 0; k < cnt; ++k) {
                                uint16_t b = 0;
                                std::memcpy(&b, src + 2 * k, 2);
                                const uint32_t u = static_cast<uint32_t>(b) << 16;
                                std::memcpy(dst + k, &u, 4);
                            }
                        }
                    }
                    chunk_buf.reset();  // Release 32 MiB host streaming buffer immediately after H2D copy
                    if (f32_bytes > 0 &&
                        !cuok(cudaMemcpy(arena + sec_aligned, f32_host.data(), static_cast<size_t>(f32_bytes), cudaMemcpyHostToDevice),
                              "cudaMemcpy (vision biases)", err)) {
                        free_arena();
                        return false;
                    }
                    Dev* d = new Dev;
                    d->arena = arena;
                    d->arena_from_pool = arena_from_pool;
                    d->bytes = total;
                    auto W16 = [&](uint64_t off) { return reinterpret_cast<uint16_t*>(arena + off); };
                    auto F32 = [&](size_t idx) { return reinterpret_cast<float*>(arena + sec_aligned) + idx; };
                    d->patch_w = W16(o_patch_w);
                    d->patch_b = F32(f_patch_b);
                    d->pos = W16(o_pos);
                    d->merger_w = F32(f_mw);
                    d->merger_b = F32(f_mb);
                    d->lp0_w = W16(o_lp0_w);
                    d->lp0_b = F32(f_lp0_b);
                    d->lp2_w = W16(o_lp2_w);
                    d->lp2_b = F32(f_lp2_b);
                    d->blk.reserve(static_cast<size_t>(probe.c.depth));
                    for (int i = 0; i < probe.c.depth; ++i) {
                        const BlkMeta& bm = bmeta[static_cast<size_t>(i)];
                        const BlkF32& f = bf[static_cast<size_t>(i)];
                        d->blk.push_back({F32(f.n1w), F32(f.n1b), F32(f.n2w), F32(f.n2b),
                                          F32(f.qkv_b), F32(f.proj_b), F32(f.fc1_b), F32(f.fc2_b),
                                          W16(bm.qkv_w), W16(bm.proj_w), W16(bm.fc1_w), W16(bm.fc2_w)});
                    }
                    d_ = d;
                    return true;
                }
            }
        }
    }

    VisionWeights W;   // host copy, released at the end of this function
    if (!W.load(file_, err)) return false;
    cfg_ = W.c;
    if (!cuok(cudaSetDevice(device_), "cudaSetDevice", err)) return false;
    auto up = [](uint64_t& total, size_t n) { const uint64_t o = total; total += (n + 255) & ~size_t(255); return o; };
    // sizes
    uint64_t total = 0;
    struct Item { const void* src; size_t bytes; uint64_t off; };
    std::vector<Item> items;
    auto add = [&](const void* p, size_t n) { items.push_back({p, n, up(total, n)}); return items.size() - 1; };
    const size_t i_patch_w = add(W.patch_w.data(), W.patch_w.size() * 2), i_patch_b = add(W.patch_b.data(), W.patch_b.size() * 4), i_pos = add(W.pos.data(), W.pos.size() * 2),
                 i_mw = add(W.merger_w.data(), W.merger_w.size() * 4), i_mb = add(W.merger_b.data(), W.merger_b.size() * 4), i_l0w = add(W.lp0_w.data(), W.lp0_w.size() * 2),
                 i_l0b = add(W.lp0_b.data(), W.lp0_b.size() * 4), i_l2w = add(W.lp2_w.data(), W.lp2_w.size() * 2), i_l2b = add(W.lp2_b.data(), W.lp2_b.size() * 4);
    struct BI { size_t n1w, n1b, n2w, n2b, qkv_b, proj_b, fc1_b, fc2_b, qkv_w, proj_w, fc1_w, fc2_w; };
    std::vector<BI> bi;
    for (const auto& b : W.blk)
        bi.push_back({add(b.n1w.data(), b.n1w.size() * 4), add(b.n1b.data(), b.n1b.size() * 4), add(b.n2w.data(), b.n2w.size() * 4), add(b.n2b.data(), b.n2b.size() * 4),
                      add(b.qkv_b.data(), b.qkv_b.size() * 4), add(b.proj_b.data(), b.proj_b.size() * 4), add(b.fc1_b.data(), b.fc1_b.size() * 4), add(b.fc2_b.data(), b.fc2_b.size() * 4),
                      add(b.qkv_w.data(), b.qkv_w.size() * 2), add(b.proj_w.data(), b.proj_w.size() * 2), add(b.fc1_w.data(), b.fc1_w.size() * 2), add(b.fc2_w.data(), b.fc2_w.size() * 2)});
    uint8_t* arena = nullptr;
    bool arena_from_pool = false;
    if (strata::q4lite::global_pool().active()) {
        arena = static_cast<uint8_t*>(strata::q4lite::global_pool().alloc(
            strata::q4lite::ArenaKind::VisionTransient, static_cast<size_t>(total), 256, "vision_weights", err));
        if (!arena) return false;
        arena_from_pool = true;
    } else {
        if (!cuok(cudaMalloc(reinterpret_cast<void**>(&arena), total), "cudaMalloc (vision weights)", err)) return false;
    }
    for (const Item& it : items)
        if (!cuok(cudaMemcpy(arena + it.off, it.src, it.bytes, cudaMemcpyHostToDevice), "cudaMemcpy (vision weights)", err)) {
            if (arena_from_pool) {
                if (strata::q4lite::global_pool().active())
                    strata::q4lite::global_pool().free_slice(strata::q4lite::ArenaKind::VisionTransient, arena);
            } else {
                cudaFree(arena);
            }
            return false;
        }
    Dev* d = new Dev;
    d->arena = arena;
    d->arena_from_pool = arena_from_pool;
    d->bytes = total;
    auto P = [&](size_t i) { return arena + items[i].off; };
    d->patch_w = reinterpret_cast<uint16_t*>(P(i_patch_w));
    d->patch_b = reinterpret_cast<float*>(P(i_patch_b));
    d->pos = reinterpret_cast<uint16_t*>(P(i_pos));
    d->merger_w = reinterpret_cast<float*>(P(i_mw));
    d->merger_b = reinterpret_cast<float*>(P(i_mb));
    d->lp0_w = reinterpret_cast<uint16_t*>(P(i_l0w));
    d->lp0_b = reinterpret_cast<float*>(P(i_l0b));
    d->lp2_w = reinterpret_cast<uint16_t*>(P(i_l2w));
    d->lp2_b = reinterpret_cast<float*>(P(i_l2b));
    for (const BI& b : bi)
        d->blk.push_back({reinterpret_cast<float*>(P(b.n1w)), reinterpret_cast<float*>(P(b.n1b)), reinterpret_cast<float*>(P(b.n2w)), reinterpret_cast<float*>(P(b.n2b)),
                          reinterpret_cast<float*>(P(b.qkv_b)), reinterpret_cast<float*>(P(b.proj_b)), reinterpret_cast<float*>(P(b.fc1_b)), reinterpret_cast<float*>(P(b.fc2_b)),
                          reinterpret_cast<uint16_t*>(P(b.qkv_w)), reinterpret_cast<uint16_t*>(P(b.proj_w)), reinterpret_cast<uint16_t*>(P(b.fc1_w)), reinterpret_cast<uint16_t*>(P(b.fc2_w))});
    d_ = d;
    return true;
}

bool VisionGpu::encode(const PreparedImage& img, std::vector<float>& out, std::string& err, VisionCheckpoints* ck, VisionGpuStats* st) {
    std::unique_lock<std::mutex> lk(mu_);
    const auto t0 = std::chrono::steady_clock::now();
    const bool was_loaded = d_ != nullptr;
    if (!load_locked(err)) return false;
    const auto t1 = std::chrono::steady_clock::now();
    busy_ = true;
    struct Done { VisionGpu* g; ~Done() { g->busy_ = false; g->last_use_ = std::chrono::steady_clock::now(); g->cv_.notify_all(); } } done{this};
    const VisionCfg& c = cfg_;
    if (c.head_dim() != AHD || c.hidden % 4 || c.ffn % 4 || img.gh % c.merge || img.gw % c.merge || img.pix.empty()) { err = "vision gpu: unsupported geometry"; return false; }
    if (!cuok(cudaSetDevice(device_), "cudaSetDevice", err)) return false;
    const int S = img.gh * img.gw, D = c.hidden, F = c.ffn, H = c.heads, PV = c.patch_vals(), T = S / (c.merge * c.merge), MD = c.merged_dim(), O = c.out_dim, MID = c.mid();
    // T3: Lifetime-aliased activations for this picture (225.25 -> 103.25 MiB at S=4096):
    //   Slot 0 [0, n_x_out):   x (live blocks 0..depth-1), reused by dout after final layernorm
    //   Slot 1 [n_x_out, +n_x): h (layernorm out; dead before attention), reused by att
    //   Slot 2 [+n_x, +n_tmp): pix (patch_embed only) == qkv (attn only) == mlp (MLP only) == p0 (merger only)
    const size_t n_x = static_cast<size_t>(S) * D, n_qkv = static_cast<size_t>(S) * 3 * D, n_mlp = static_cast<size_t>(S) * F,
                 n_pix = static_cast<size_t>(S) * PV, n_p0 = static_cast<size_t>(T) * MID, n_out = static_cast<size_t>(T) * O;
    const size_t n_x_out = std::max(n_x, n_out);
    const size_t n_tmp = std::max(std::max(n_pix, n_qkv), std::max(n_mlp, n_p0));
    const size_t total_f = n_x_out + n_x + n_tmp;
    const size_t act_bytes = (total_f * sizeof(float) + 255u) & ~size_t(255u);
    const size_t pos_bytes = (static_cast<size_t>(S) * 2 * sizeof(int) + 255u) & ~size_t(255u);
    float* buf = nullptr;
    int* ipos = nullptr;
    const bool use_shared = (shared_scratch_ != nullptr && shared_scratch_bytes_ >= act_bytes + pos_bytes);
    const bool use_pool = !use_shared && strata::q4lite::global_pool().active();
    if (use_shared) {
        uint8_t* sb = static_cast<uint8_t*>(shared_scratch_);
        buf = reinterpret_cast<float*>(sb);
        ipos = reinterpret_cast<int*>(sb + act_bytes);
    } else if (use_pool) {
        buf = static_cast<float*>(strata::q4lite::global_pool().alloc(
            strata::q4lite::ArenaKind::VisionTransient, act_bytes, 256, "vision_act", err));
        if (!buf) return false;
        ipos = static_cast<int*>(strata::q4lite::global_pool().alloc(
            strata::q4lite::ArenaKind::VisionTransient, pos_bytes, 256, "vision_pos", err));
        if (!ipos) {
            strata::q4lite::global_pool().free_slice(strata::q4lite::ArenaKind::VisionTransient, buf);
            return false;
        }
    } else {
        if (!cuok(cudaMalloc(reinterpret_cast<void**>(&buf), act_bytes), "cudaMalloc (vision activations)", err)) return false;
        if (!cuok(cudaMalloc(reinterpret_cast<void**>(&ipos), pos_bytes), "cudaMalloc", err)) { cudaFree(buf); return false; }
    }
    struct Free {
        float* b; int* i; bool shared; bool pool;
        ~Free() {
            if (shared) return;
            if (pool) {
                if (strata::q4lite::global_pool().active()) {
                    strata::q4lite::global_pool().free_slice(strata::q4lite::ArenaKind::VisionTransient, i);
                    strata::q4lite::global_pool().free_slice(strata::q4lite::ArenaKind::VisionTransient, b);
                }
            } else {
                cudaFree(b);
                cudaFree(i);
            }
        }
    } fr{buf, ipos, use_shared, use_pool};
    float *x = buf, *dout = buf, *h = buf + n_x_out, *att = buf + n_x_out;
    float *tmp_slot = buf + n_x_out + n_x;
    float *pix = tmp_slot, *qkv = tmp_slot, *mlp = tmp_slot, *p0 = tmp_slot;
    int *prow = ipos, *pcol = ipos + S;
    {
        std::vector<int> hr(static_cast<size_t>(S)), hc(static_cast<size_t>(S));
        const int M2 = c.merge, gh = img.gh, gw = img.gw;
        for (int br = 0; br < gh / M2; ++br)
            for (int bc = 0; bc < gw / M2; ++bc)
                for (int dy = 0; dy < M2; ++dy)
                    for (int dx = 0; dx < M2; ++dx) {
                        const size_t i = ((static_cast<size_t>(br) * (gw / M2) + bc) * M2 + dy) * M2 + dx;
                        hr[i] = br * M2 + dy;
                        hc[i] = bc * M2 + dx;
                    }
        cudaMemcpy(prow, hr.data(), static_cast<size_t>(S) * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(pcol, hc.data(), static_cast<size_t>(S) * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(pix, img.pix.data(), n_pix * 4, cudaMemcpyHostToDevice);
    }
    cudaStream_t s = 0;
    const Dev& W = *d_;
    auto fetch = [&](std::vector<float>& v, const float* dp, size_t n) { v.resize(n); cudaMemcpy(v.data(), dp, n * 4, cudaMemcpyDeviceToHost); };
    gemm(S, D, PV, pix, PV, W.patch_w, true, PV, W.patch_b, x, D, false, s);
    pos_embed_kernel<<<S, 128, 0, s>>>(x, W.pos, img.gh, img.gw, c.pos_side, D, c.merge);
    if (ck) fetch(ck->embed, x, n_x);
    const int ln_blocks = (S + 7) / 8;
    const float scale = 1.0f / std::sqrt(static_cast<float>(AHD));
    for (int il = 0; il < c.depth; ++il) {
        const Dev::Blk& B = W.blk[static_cast<size_t>(il)];
        layernorm_kernel<<<ln_blocks, 256, 0, s>>>(x, B.n1w, B.n1b, h, S, D, c.eps);
        gemm(S, 3 * D, D, h, D, B.qkv_w, true, D, B.qkv_b, qkv, 3 * D, false, s);
        rope_kernel<<<S, 128, 0, s>>>(qkv, prow, pcol, H, AHD, D);
        attention_kernel<<<dim3((S + AQ - 1) / AQ, H), 256, 0, s>>>(qkv, att, S, H, D, scale);
        gemm(S, D, D, att, D, B.proj_w, true, D, B.proj_b, x, D, true, s);
        layernorm_kernel<<<ln_blocks, 256, 0, s>>>(x, B.n2w, B.n2b, h, S, D, c.eps);
        gemm(S, F, D, h, D, B.fc1_w, true, D, B.fc1_b, mlp, F, false, s);
        gelu_tanh_kernel<<<1024, 256, 0, s>>>(mlp, n_mlp);
        gemm(S, D, F, mlp, F, B.fc2_w, true, F, B.fc2_b, x, D, true, s);
        if (ck && (il == 0 || il == 13 || il == 26)) fetch(il == 0 ? ck->blk0 : il == 13 ? ck->blk13 : ck->blk26, x, n_x);
    }
    layernorm_kernel<<<ln_blocks, 256, 0, s>>>(x, W.merger_w, W.merger_b, h, S, D, c.eps);
    if (ck) fetch(ck->merged, h, n_x);
    gemm(T, MID, MD, h, MD, W.lp0_w, true, MD, W.lp0_b, p0, MID, false, s);
    gelu_erf_kernel<<<1024, 256, 0, s>>>(p0, n_p0);
    gemm(T, O, MID, p0, MID, W.lp2_w, true, MID, W.lp2_b, dout, O, false, s);
    out.resize(n_out);
    cudaMemcpy(out.data(), dout, n_out * 4, cudaMemcpyDeviceToHost);
    const cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) { err = std::string("vision gpu: ") + cudaGetErrorString(e); return false; }
    if (const cudaError_t e2 = cudaGetLastError(); e2 != cudaSuccess) { err = std::string("vision gpu: ") + cudaGetErrorString(e2); return false; }
    if (st) {
        const auto t2 = std::chrono::steady_clock::now();
        st->upload_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        st->encode_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
        st->weight_bytes = d_->bytes;
        st->scratch_bytes = use_shared ? 0 : (act_bytes + pos_bytes);
        st->uploaded_now = !was_loaded;
    }
    return true;
}

}  // namespace strata::ling32
