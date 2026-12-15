// src/q4lite/q4_spec.cu - see q4_spec.hpp.  Plain float32 / int32 kernels, no tensor cores, no PTX.
#include "q4_spec.hpp"

#include <algorithm>
#include <vector>

namespace strata::q4lite::gpu {

namespace {
__global__ void accept_kernel(const int* __restrict__ am, const int* __restrict__ ids, int N, int* __restrict__ keep) {
    if (threadIdx.x != 0) return;
    int k = 1;
    while (k < N && am[k - 1] == ids[k]) ++k;
    *keep = k;
}
__device__ __forceinline__ float siluf2(float x) { return x / (1.0f + expf(-x)); }

// grid (ceil(ch/256), N): element (t, ch); identical to ple_conv_kernel of q4_glue.cu
__global__ void ple_conv_only_kernel(float* __restrict__ h, const float* __restrict__ gv, const float* __restrict__ gvn, const float* __restrict__ w, const float* __restrict__ hist,
                                     int N, int ch, int K, int dil) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (c >= ch) return;
    const int H = (K - 1) * dil;
    float acc = 0.0f;
    for (int j = 0; j < K; ++j) {
        const int src = t - (K - 1 - j) * dil;
        const float x = src >= 0 ? gvn[static_cast<size_t>(src) * ch + c] : hist[static_cast<size_t>(c) * H + (H + src)];
        acc += w[static_cast<size_t>(c) * K + j] * x;
    }
    const size_t at = static_cast<size_t>(t) * ch + c;
    h[at] += gv[at] + siluf2(acc);
}
__global__ void ple_hist_keep_kernel(const float* __restrict__ gvn, const float* __restrict__ hist, float* __restrict__ out, const int* __restrict__ keep, int ch, int H) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ch * H) return;
    const int c = i / H, k = i % H;
    const int p = *keep + k - H;
    out[i] = p >= 0 ? gvn[static_cast<size_t>(p) * ch + c] : hist[static_cast<size_t>(c) * H + (H + p)];
}
// Bit-exact in-place shift for H <= 16 (Qwen4: H = 9): eliminates scratch write + 295 KiB D2D memcpy.
__global__ void ple_hist_keep_inplace_kernel(const float* __restrict__ gvn, float* __restrict__ hist, const int* __restrict__ keep, int ch, int H) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    const int kp = *keep;
    float* hc = hist + static_cast<size_t>(c) * H;
    float nh[16];
    for (int k = 0; k < H; ++k) {
        const int p = kp + k - H;
        nh[k] = p >= 0 ? gvn[static_cast<size_t>(p) * ch + c] : hc[H + p];
    }
    for (int k = 0; k < H; ++k) hc[k] = nh[k];
}
__global__ void ple_conv_only_tree_kernel(float* __restrict__ h, const float* __restrict__ gv, const float* __restrict__ gvn, const float* __restrict__ w,
                                          const float* __restrict__ hist, const int* __restrict__ d_parent, int N, int ch, int K, int dil) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (c >= ch || t >= N) return;
    const int H = (K - 1) * dil;
    float acc = 0.0f;
    for (int j = 0; j < K; ++j) {
        const int steps = (K - 1 - j) * dil;
        int cur = t;
        int d = 0;
        while (d < steps && cur >= 0) {
            cur = d_parent[cur];
            ++d;
        }
        float x;
        if (cur >= 0) {
            x = gvn[static_cast<size_t>(cur) * ch + c];
        } else {
            const int neg = -(steps - d + 1);
            x = (H + neg >= 0) ? hist[static_cast<size_t>(c) * H + (H + neg)] : 0.0f;
        }
        acc += w[static_cast<size_t>(c) * K + j] * x;
    }
    const size_t at = static_cast<size_t>(t) * ch + c;
    h[at] += gv[at] + siluf2(acc);
}
__global__ void ple_hist_keep_tree_kernel(const float* __restrict__ gvn, const float* __restrict__ hist, float* __restrict__ out,
                                          const int* __restrict__ d_win_slots, const int* __restrict__ keep, int ch, int H) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ch * H) return;
    const int c = i / H, k = i % H;
    const int p = *keep + k - H;
    out[i] = p >= 0 ? gvn[static_cast<size_t>(d_win_slots[p]) * ch + c] : hist[static_cast<size_t>(c) * H + (H + p)];
}
__global__ void df2_capture_tap_kernel(const float* __restrict__ x, float* __restrict__ taps_out, int N, int D, int n_taps, int tap_slot) {
    const int row = blockIdx.y;
    if (row >= N) return;
    const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int d4 = D >> 2;
    if (i4 >= d4) return;
    const float4 v = reinterpret_cast<const float4*>(x + static_cast<size_t>(row) * D)[i4];
    float4* dst = reinterpret_cast<float4*>(taps_out + (static_cast<size_t>(row) * n_taps + tap_slot) * D);
    dst[i4] = v;
}
__global__ void refresh_ids_kernel(const int* __restrict__ win, const int* __restrict__ am, const int* __restrict__ keep, int n, int* __restrict__ out) {
    const int i = threadIdx.x;
    if (i >= n) return;
    const int k = *keep;
    out[i] = i < k - 1 ? win[i + 1] : (i == k - 1 ? am[k - 1] : 0);
}
__global__ void select_row_kernel(const float* __restrict__ R, const int* __restrict__ keep, int n, int HD, float* __restrict__ out) {
    const int row = keep ? *keep - 1 : n - 1;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < HD; i += gridDim.x * blockDim.x) out[i] = R[static_cast<size_t>(row) * HD + i];
}
__global__ void scalar_sum_kernel(int* dst, const int* a, const int* b, int add) {
    if (threadIdx.x == 0) *dst = *a + (b ? *b : 0) + add;
}
__global__ void scalar_sub_kernel(int* dst, const int* a, const int* b) {
    if (threadIdx.x == 0) {
        const int v = *a - (b ? *b : 0);
        *dst = v > 0 ? v : 0;
    }
}
__global__ void scalar_set_kernel(int* dst, int val) {
    if (threadIdx.x == 0) *dst = val;
}
__global__ void pack_report_kernel(const int* keep, const int* am, const int* dr, const float* conf, int* report) {
    const int i = threadIdx.x;
    if (i == 0) report[0] = *keep;
    if (i < 16) report[1 + i] = am[i];
    if (i < 8) report[17 + i] = dr[i];
    if (i < 8) report[25 + i] = __float_as_int(conf[i]);
}
// out = the largest softmax probability of one logits row of n values (the draft head's confidence in its argmax); one block of 1024 threads
__global__ void top1_prob_kernel(const float* __restrict__ lg, int n, float* __restrict__ out) {
    __shared__ float sh[32];
    float mx = -3.0e38f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) mx = fmaxf(mx, lg[i]);
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = mx;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = threadIdx.x < (blockDim.x >> 5) ? sh[threadIdx.x] : -3.0e38f;
        for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
        if (threadIdx.x == 0) sh[0] = v;
    }
    __syncthreads();
    mx = sh[0];
    __syncthreads();
    float sum = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) sum += __expf(lg[i] - mx);
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) t += sh[w];
        *out = 1.0f / t;
    }
}
// the drafter's tail refresh: of the `*keep` kept rows of an N-row window only the last T are fed to the drafter (--mtp-tail).  grid (ceil(HD / 256), T).
// s = max(0, keep - T); row i of the tail is window row s + i (clamped for the padding rows past keep); ids as build_refresh_ids; aux[0] = p0 + s, aux[1] = keep - s
__global__ void tail_prep_kernel(const int* __restrict__ win, const int* __restrict__ am, const int* __restrict__ keep, const float* __restrict__ R, int N, int T, int HD,
                                 const int* __restrict__ p0, int* __restrict__ ids_out, float* __restrict__ R_out, int* __restrict__ aux) {
    const int k = *keep;
    const int s = k > T ? k - T : 0;
    const int i = blockIdx.y;
    const int r = s + i < N - 1 ? s + i : N - 1;
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < HD; c += gridDim.x * blockDim.x) R_out[static_cast<size_t>(i) * HD + c] = R[static_cast<size_t>(r) * HD + c];
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const int rr = s + i;
        ids_out[i] = rr < k - 1 ? win[rr + 1] : (rr == k - 1 ? am[k - 1] : 0);
        if (i == 0) { aux[0] = *p0 + s; aux[1] = k - s; }
    }
}

// ---- STRATA_HALO_Q4 Stage 2: single-launch Wave32 screen-head Top-1 + Top-2 + min_p confidence gate (0 CPU syncs)
__global__ void __launch_bounds__(256) k_halo_screen_top2_minp_gate(
    const float* __restrict__ screen_logits, const int* __restrict__ screen_ids, int n_screen, float min_p_thresh,
    int* __restrict__ out_top1_id, int* __restrict__ out_top2_id, float* __restrict__ out_top1_prob, int* __restrict__ out_continue) {
    __shared__ float s_val1[8], s_val2[8], s_max_logit, s_exp_sum[8];
    __shared__ int s_id1[8], s_id2[8];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    const bool mask_nul = screen_ids != nullptr;
    float best1 = -3.0e38f, best2 = -3.0e38f;
    int id1 = 0, id2 = 0;
    for (int r = tid; r < n_screen; r += 256) {
        const int tok = screen_ids ? screen_ids[r] : r;
        if (mask_nul && tok == 188) continue;   // mask Qwen4 raw NUL byte token 188 on screen head
        const float v = screen_logits[r];
        if (v > best1 || (v == best1 && tok < id1)) {
            best2 = best1; id2 = id1;
            best1 = v; id1 = tok;
        } else if (v > best2 || (v == best2 && tok < id2)) {
            best2 = v; id2 = tok;
        }
    }
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        const float o_v1 = __shfl_xor_sync(0xFFFFFFFFu, best1, off);
        const int o_i1 = __shfl_xor_sync(0xFFFFFFFFu, id1, off);
        const float o_v2 = __shfl_xor_sync(0xFFFFFFFFu, best2, off);
        const int o_i2 = __shfl_xor_sync(0xFFFFFFFFu, id2, off);
        if (o_i1 != id1) {
            if (o_v1 > best1 || (o_v1 == best1 && o_i1 < id1)) {
                if (best1 > best2 || (best1 == best2 && id1 < id2)) { best2 = best1; id2 = id1; }
                best1 = o_v1; id1 = o_i1;
                if (o_i2 != id1 && (o_v2 > best2 || (o_v2 == best2 && o_i2 < id2))) { best2 = o_v2; id2 = o_i2; }
            } else if (o_v1 > best2 || (o_v1 == best2 && o_i1 < id2)) {
                best2 = o_v1; id2 = o_i1;
            }
        } else if (o_i2 != id1 && (o_v2 > best2 || (o_v2 == best2 && o_i2 < id2))) {
            best2 = o_v2; id2 = o_i2;
        }
    }
    if (lane == 0) { s_val1[warp] = best1; s_id1[warp] = id1; s_val2[warp] = best2; s_id2[warp] = id2; }
    __syncthreads();
    if (tid == 0) {
        float g1 = -3.0e38f, g2 = -3.0e38f;
        int gi1 = 0, gi2 = 0;
        for (int w = 0; w < 8; ++w) {
            const float wv1 = s_val1[w], wv2 = s_val2[w];
            const int wi1 = s_id1[w], wi2 = s_id2[w];
            if (wv1 > g1 || (wv1 == g1 && wi1 < gi1)) {
                if (g1 > g2 || (g1 == g2 && gi1 < gi2)) { g2 = g1; gi2 = gi1; }
                g1 = wv1; gi1 = wi1;
                if (wi2 != gi1 && (wv2 > g2 || (wv2 == g2 && wi2 < gi2))) { g2 = wv2; gi2 = wi2; }
            } else if (wi1 != gi1 && (wv1 > g2 || (wv1 == g2 && wi1 < gi2))) {
                g2 = wv1; gi2 = wi1;
            }
            if (wi2 != gi1 && (wv2 > g2 || (wv2 == g2 && wi2 < gi2))) { g2 = wv2; gi2 = wi2; }
        }
        *out_top1_id = gi1;
        if (out_top2_id) *out_top2_id = gi2;
        s_max_logit = g1;
    }
    if (!out_top1_prob && !out_continue) return;
    __syncthreads();
    const float mval = s_max_logit;
    float esum = 0.0f;
    for (int r = tid; r < n_screen; r += 256) {
        const int tok = screen_ids ? screen_ids[r] : r;
        if (mask_nul && tok == 188) continue;
        esum += __expf(screen_logits[r] - mval);
    }
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) esum += __shfl_xor_sync(0xFFFFFFFFu, esum, off);
    if (lane == 0) s_exp_sum[warp] = esum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_exp_sum[w];
        const float p1 = tot > 0.0f ? (1.0f / tot) : 0.0f;
        if (out_top1_prob) *out_top1_prob = p1;
        if (out_continue) *out_continue = p1 >= min_p_thresh ? 1 : 0;
    }
}

// ---- STRATA_HALO_Q4 Stage 2: 0.0-ULP Eagle-2 tree PLE conv, history commit and on-GPU tree accept
__global__ void ple_conv_tree_only_kernel(float* __restrict__ h, const float* __restrict__ gv, const float* __restrict__ gvn, const float* __restrict__ w, const float* __restrict__ hist,
                                          const int* __restrict__ ple_taps, int N, int ch, int K, int dil) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (c >= ch || t >= N) return;
    const int H = (K - 1) * dil;
    float acc = 0.0f;
    for (int j = 0; j < K; ++j) {
        const int src = ple_taps[t * K + j];
        const float x = src >= 0 ? gvn[static_cast<size_t>(src) * ch + c] : hist[static_cast<size_t>(c) * H + (H + src)];
        acc += w[static_cast<size_t>(c) * K + j] * x;
    }
    const size_t at = static_cast<size_t>(t) * ch + c;
    h[at] += gv[at] + siluf2(acc);
}

__global__ void ple_hist_tree_commit_kernel(const float* __restrict__ gvn, const float* __restrict__ hist, float* __restrict__ out, const int* __restrict__ path_slots, const int* __restrict__ keep,
                                            int ch, int H) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ch * H) return;
    const int c = i / H, k = i % H;
    const int p = *keep + k - H;
    out[i] = p >= 0 ? gvn[static_cast<size_t>(path_slots[p]) * ch + c] : hist[static_cast<size_t>(c) * H + (H + p)];
}

__global__ void accept_tree_kernel(const int* __restrict__ am, const int* __restrict__ ids, const int* __restrict__ primary, const int* __restrict__ secondary, int N, int* __restrict__ path_slots,
                                   int* __restrict__ keep, int* __restrict__ bonus_tok) {
    if (threadIdx.x != 0) return;
    int cur = 0, k = 1;
    path_slots[0] = 0;
    while (k < N) {
        const int pred = am[cur];
        const int c1 = primary[cur];
        if (c1 >= 0 && c1 < N && ids[c1] == pred) {
            cur = c1;
            path_slots[k++] = cur;
            continue;
        }
        const int c2 = secondary[cur];
        if (c2 >= 0 && c2 < N && ids[c2] == pred) {
            cur = c2;
            path_slots[k++] = cur;
            continue;
        }
        break;
    }
    *keep = k;
    if (bonus_tok) *bonus_tok = am[cur];
}
__global__ void ple_hist_keep_tree_inplace_kernel(const float* __restrict__ gvn, float* __restrict__ hist,
                                                  const int* __restrict__ d_win_slots, const int* __restrict__ keep, int ch, int H) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    const int kp = *keep;
    float* hc = hist + static_cast<size_t>(c) * H;
    float nh[16];
    for (int k = 0; k < H; ++k) {
        const int p = kp + k - H;
        nh[k] = p >= 0 ? gvn[static_cast<size_t>(d_win_slots[p]) * ch + c] : hc[H + p];
    }
    for (int k = 0; k < H; ++k) hc[k] = nh[k];
}

__global__ void accept_tree_kary_kernel(const int* __restrict__ am, const int* __restrict__ ids,
                                        const int* __restrict__ d_parent, int N,
                                        int* __restrict__ win_slots, int* __restrict__ keep, int* __restrict__ bonus_tok) {
    if (threadIdx.x != 0) return;
    int cur = 0, k = 1;
    win_slots[0] = 0;
    while (k < N) {
        const int pred = am[cur];
        int match = -1;
        for (int v = cur + 1; v < N; ++v) {
            if (d_parent[v] == cur && ids[v] == pred) { match = v; break; }
        }
        if (match < 0) break;
        cur = match;
        win_slots[k++] = cur;
    }
    *keep = k;
    if (bonus_tok) *bonus_tok = am[cur];
}

__global__ void build_refresh_tree_ids_kernel(const int* __restrict__ win_ids, const int* __restrict__ bonus_tok,
                                              const int* __restrict__ win_slots, const int* __restrict__ keep,
                                              int n, int* __restrict__ out_ids) {
    const int i = threadIdx.x;
    if (i >= n) return;
    const int k = *keep;
    if (i + 1 < k) out_ids[i] = win_ids[win_slots[i + 1]];
    else if (i + 1 == k) out_ids[i] = *bonus_tok;
    else out_ids[i] = 0;
}

__global__ void gather_rows_by_slots_kernel(const float* __restrict__ src, const int* __restrict__ win_slots,
                                            const int* __restrict__ keep, int n, int width, float* __restrict__ dst) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y;
    if (i >= width || row >= n) return;
    const int k = max(1, min(*keep, n));
    const int s = win_slots[min(row, k - 1)];
    dst[static_cast<size_t>(row) * width + i] = src[static_cast<size_t>(s) * width + i];
}

__global__ void select_slot_row_kernel(const float* __restrict__ src, const int* __restrict__ win_slots,
                                       const int* __restrict__ keep, int n, int width, float* __restrict__ dst) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width) return;
    const int k = max(1, min(*keep, n));
    const int s = win_slots[k - 1];
    dst[i] = src[static_cast<size_t>(s) * width + i];
}

__global__ void gather_batch_rows_kernel(const float* __restrict__ src, const int* __restrict__ slots,
                                         int B, int width, float* __restrict__ dst) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (i >= width || b >= B) return;
    const int s = slots[b];
    dst[static_cast<size_t>(b) * width + i] = src[static_cast<size_t>(s) * width + i];
}

__global__ void scatter_batch_rows_kernel(const float* __restrict__ src, const int* __restrict__ slots,
                                          int B, int width, float* __restrict__ dst) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (i >= width || b >= B) return;
    const int s = slots[b];
    dst[static_cast<size_t>(s) * width + i] = src[static_cast<size_t>(b) * width + i];
}

__device__ __forceinline__ bool top4_better(float av, int ai, float bv, int bi) {
    return av > bv || (av == bv && ai < bi);
}

__device__ __forceinline__ void top4_insert(float v[4], int id[4], float x, int ix) {
    if (ix < 0) return;
    // Skip duplicate ids when merging across lanes
#pragma unroll
    for (int k = 0; k < 4; ++k) if (id[k] == ix) return;
    if (!top4_better(x, ix, v[3], id[3])) return;
    int pos = 3;
    while (pos > 0 && top4_better(x, ix, v[pos - 1], id[pos - 1])) {
        v[pos] = v[pos - 1];
        id[pos] = id[pos - 1];
        --pos;
    }
    v[pos] = x;
    id[pos] = ix;
}

__global__ void __launch_bounds__(256)
k_mtp_top4_prob_entropy(const float* __restrict__ logits, const int* __restrict__ screen_ids,
                        int V, MtpDraftTop4Dev* __restrict__ out) {
    __shared__ float s_v[8][4];
    __shared__ int s_id[8][4];
    __shared__ float s_esum[8];
    __shared__ float s_xsum[8];
    __shared__ float s_max;

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const bool mask_nul = (screen_ids != nullptr);
    const float* lg = logits + static_cast<size_t>(row) * V;

    float tv[4] = {-3.0e38f, -3.0e38f, -3.0e38f, -3.0e38f};
    int ti[4] = {-1, -1, -1, -1};
    for (int r = tid; r < V; r += 256) {
        const int tok = screen_ids ? screen_ids[r] : r;
        if (mask_nul && tok == 188) continue;
        const float x = lg[r];
        if (top4_better(x, tok, tv[3], ti[3])) {
            int pos = 3;
            while (pos > 0 && top4_better(x, tok, tv[pos - 1], ti[pos - 1])) {
                tv[pos] = tv[pos - 1];
                ti[pos] = ti[pos - 1];
                --pos;
            }
            tv[pos] = x;
            ti[pos] = tok;
        }
    }
    // Warp merge of top-4
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float ov = __shfl_xor_sync(0xffffffffu, tv[k], off);
            const int oi = __shfl_xor_sync(0xffffffffu, ti[k], off);
            top4_insert(tv, ti, ov, oi);
        }
    }
    if (lane == 0) {
#pragma unroll
        for (int k = 0; k < 4; ++k) { s_v[warp][k] = tv[k]; s_id[warp][k] = ti[k]; }
    }
    __syncthreads();
    if (tid == 0) {
        float gv[4] = {-3.0e38f, -3.0e38f, -3.0e38f, -3.0e38f};
        int gi[4] = {-1, -1, -1, -1};
        for (int w = 0; w < 8; ++w) {
#pragma unroll
            for (int k = 0; k < 4; ++k) top4_insert(gv, gi, s_v[w][k], s_id[w][k]);
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) { s_v[0][k] = gv[k]; s_id[0][k] = gi[k]; }
        s_max = gv[0];
    }
    __syncthreads();

    const float mval = s_max;
    float es = 0.0f, xs = 0.0f;
    for (int r = tid; r < V; r += 256) {
        const int tok = screen_ids ? screen_ids[r] : r;
        if (mask_nul && tok == 188) continue;
        const float dx = lg[r] - mval;
        const float ex = __expf(dx);
        es += ex;
        xs += dx * ex;
    }
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        es += __shfl_xor_sync(0xffffffffu, es, off);
        xs += __shfl_xor_sync(0xffffffffu, xs, off);
    }
    if (lane == 0) { s_esum[warp] = es; s_xsum[warp] = xs; }
    __syncthreads();

    if (tid == 0) {
        float tot_e = 0.0f, tot_x = 0.0f;
        for (int w = 0; w < 8; ++w) { tot_e += s_esum[w]; tot_x += s_xsum[w]; }
        MtpDraftTop4Dev res{};
        const float inv_e = tot_e > 0.0f ? (1.0f / tot_e) : 0.0f;
        int cnt = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            res.ids[k] = s_id[0][k];
            res.logits[k] = s_v[0][k];
            if (s_id[0][k] >= 0) {
                res.probs[k] = __expf(s_v[0][k] - mval) * inv_e;
                ++cnt;
            } else {
                res.probs[k] = 0.0f;
            }
        }
        const float log_e = tot_e > 0.0f ? logf(tot_e) : 0.0f;
        res.entropy = fmaxf(0.0f, log_e - tot_x * inv_e);
        res.lse = mval + log_e;
        res.count = cnt;
        res.pad = 0;
        out[row] = res;
    }
}

__global__ void pack_layer_ridx_u8_kernel(const int32_t* __restrict__ ridx, uint8_t* __restrict__ dst,
                                          int N, int top_k, int il, int n_layers) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int tot = N * top_k;
    if (i >= tot) return;
    const int t = i / top_k;
    const int k = i - t * top_k;
    dst[(t * n_layers + il) * top_k + k] = static_cast<uint8_t>(ridx[i] & 255);
}

__global__ void gather_commit_ridx_u8_kernel(const uint8_t* __restrict__ src, const int32_t* __restrict__ win_slots,
                                             const int32_t* __restrict__ keep, int max_n, int stride_bytes,
                                             uint8_t* __restrict__ dst) {
    const int k = max(0, min(*keep, max_n));
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= k * stride_bytes) return;
    const int t = i / stride_bytes;
    const int b = i - t * stride_bytes;
    const int slot = win_slots ? win_slots[t] : t;
    dst[i] = src[slot * stride_bytes + b];
}

}  // namespace

void tail_prep(const int* win, const int* am, const int* keep, const float* R, int N, int T, int HD, const int* p0, int* ids_out, float* R_out, int* aux, cudaStream_t s) {
    tail_prep_kernel<<<dim3((HD + 255) / 256, T), 256, 0, s>>>(win, am, keep, R, N, T, HD, p0, ids_out, R_out, aux);
}

void spec_accept(const int* am, const int* ids, int N, int* keep, cudaStream_t s) { accept_kernel<<<1, 32, 0, s>>>(am, ids, N, keep); }
void ple_conv_only(float* h, const float* gv, const float* gvn, const float* w, const float* hist, int N, int ch, int K, int dil, cudaStream_t s) {
    ple_conv_only_kernel<<<dim3((ch + 255) / 256, N), 256, 0, s>>>(h, gv, gvn, w, hist, N, ch, K, dil);
}
void ple_hist_commit(const float* gvn, float* hist, float* scratch, const int* keep, int ch, int K, int dil, cudaStream_t s) {
    const int H = (K - 1) * dil;
    if (H > 0 && H <= 16) {
        ple_hist_keep_inplace_kernel<<<(ch + 255) / 256, 256, 0, s>>>(gvn, hist, keep, ch, H);
        return;
    }
    ple_hist_keep_kernel<<<(ch * H + 255) / 256, 256, 0, s>>>(gvn, hist, scratch, keep, ch, H);
    cudaMemcpyAsync(hist, scratch, static_cast<size_t>(ch) * H * sizeof(float), cudaMemcpyDeviceToDevice, s);
}
void ple_conv_only_tree(float* h, const float* gv, const float* gvn, const float* w, const float* hist, const int* d_parent, int N, int ch, int K, int dil, cudaStream_t s) {
    ple_conv_only_tree_kernel<<<dim3((ch + 255) / 256, N), 256, 0, s>>>(h, gv, gvn, w, hist, d_parent, N, ch, K, dil);
}
void ple_hist_commit_tree(const float* gvn, float* hist, float* scratch, const int* d_win_slots, const int* keep, int ch, int K, int dil, cudaStream_t s) {
    const int H = (K - 1) * dil;
    if (H > 0 && H <= 16) {
        ple_hist_keep_tree_inplace_kernel<<<(ch + 255) / 256, 256, 0, s>>>(gvn, hist, d_win_slots, keep, ch, H);
        return;
    }
    ple_hist_keep_tree_kernel<<<(ch * H + 255) / 256, 256, 0, s>>>(gvn, hist, scratch, d_win_slots, keep, ch, H);
    cudaMemcpyAsync(hist, scratch, static_cast<size_t>(ch) * H * sizeof(float), cudaMemcpyDeviceToDevice, s);
}
void df2_capture_tap(const float* x, float* taps_out, int N, int D, int n_taps, int tap_slot, cudaStream_t s) {
    const int d4 = D >> 2;
    df2_capture_tap_kernel<<<dim3((d4 + 255) / 256, N), 256, 0, s>>>(x, taps_out, N, D, n_taps, tap_slot);
}
void build_refresh_ids(const int* win, const int* am, const int* keep, int n, int* out, cudaStream_t s) { refresh_ids_kernel<<<1, 32, 0, s>>>(win, am, keep, n, out); }
void select_row(const float* R, const int* keep, int n, int HD, float* out, cudaStream_t s) { select_row_kernel<<<(HD + 255) / 256, 256, 0, s>>>(R, keep, n, HD, out); }
void scalar_sum(int* dst, const int* a, const int* b, int add, cudaStream_t s) { scalar_sum_kernel<<<1, 32, 0, s>>>(dst, a, b, add); }
void scalar_sub(int* dst, const int* a, const int* b, cudaStream_t s) { scalar_sub_kernel<<<1, 32, 0, s>>>(dst, a, b); }
void scalar_set(int* dst, int val, cudaStream_t s) { scalar_set_kernel<<<1, 32, 0, s>>>(dst, val); }
void pack_report(const int* keep, const int* am, const int* dr, const float* conf, int* report, cudaStream_t s) { pack_report_kernel<<<1, 32, 0, s>>>(keep, am, dr, conf, report); }
void top1_prob(const float* lg, int n, float* out, cudaStream_t s) { top1_prob_kernel<<<1, 1024, 0, s>>>(lg, n, out); }

void screen_top2_minp_gate(const float* logits, const int* screen_ids, int n_screen, float min_p_thresh, int* out_top1_id, int* out_top2_id, float* out_top1_prob, int* out_continue, cudaStream_t s) {
    k_halo_screen_top2_minp_gate<<<1, 256, 0, s>>>(logits, screen_ids, n_screen, min_p_thresh, out_top1_id, out_top2_id, out_top1_prob, out_continue);
}

void build_strix_16node_eagle2_tree(const int32_t* slot_tokens, const int32_t* parents, int N, TreeMetaHost& out) {
    static constexpr int32_t kDefaultParents[16] = {-1, 0, 0, 1, 1, 3, 3, 5, 5, 7, 7, 9, 9, 11, 11, 13};
    out = TreeMetaHost{};
    if (N < 1) N = 1;
    if (N > 16) N = 16;
    for (int i = 0; i < N; ++i) {
        out.token_id[i] = slot_tokens ? slot_tokens[i] : 0;
        out.parent[i] = parents ? parents[i] : kDefaultParents[i];
        out.primary_child[i] = -1;
        out.secondary_child[i] = -1;
    }
    for (int i = 1; i < N; ++i) {
        const int p = out.parent[i];
        if (p < 0 || p >= N) continue;
        if (out.primary_child[p] < 0) out.primary_child[p] = i;
        else if (out.secondary_child[p] < 0) out.secondary_child[p] = i;
    }
    std::vector<int> chain;
    chain.reserve(16);
    for (int i = 0; i < N; ++i) {
        chain.clear();
        for (int cur = i; cur >= 0 && cur < N && static_cast<int>(chain.size()) < 16; cur = out.parent[cur]) chain.push_back(cur);
        std::reverse(chain.begin(), chain.end());
        uint16_t mask = 0;
        for (int anc : chain) mask |= static_cast<uint16_t>(1u << anc);
        out.ancestor_mask[i] = mask;
        const int L = static_cast<int>(chain.size());
        out.depth[i] = L - 1;
        for (int tap = 0; tap < 4; ++tap) {
            const int pos = L - 4 + tap;
            out.conv4_taps[i][tap] = pos >= 0 ? chain[static_cast<size_t>(pos)] : pos;
        }
        for (int tap = 0; tap < 3; ++tap) {
            const int pos = (L - 1) - (2 - tap) * 3;
            out.ple_taps[i][tap] = pos >= 0 ? chain[static_cast<size_t>(pos)] : pos;
        }
    }
}

void ple_conv_tree_only(float* h, const float* gv, const float* gvn, const float* w, const float* hist, const int* d_ple_taps, int N, int ch, int K, int dil, cudaStream_t s) {
    ple_conv_tree_only_kernel<<<dim3((ch + 255) / 256, N), 256, 0, s>>>(h, gv, gvn, w, hist, d_ple_taps, N, ch, K, dil);
}

void ple_hist_tree_commit(const float* gvn, float* hist, float* scratch, const int* d_path_slots, const int* d_keep, int ch, int K, int dil, cudaStream_t s) {
    const int H = (K - 1) * dil;
    ple_hist_tree_commit_kernel<<<(ch * H + 255) / 256, 256, 0, s>>>(gvn, hist, scratch, d_path_slots, d_keep, ch, H);
    cudaMemcpyAsync(hist, scratch, static_cast<size_t>(ch) * H * sizeof(float), cudaMemcpyDeviceToDevice, s);
}

void spec_accept_tree(const int* am, const int* ids, const int* d_primary, const int* d_secondary, int N, int* d_path_slots, int* d_keep, int* d_bonus_tok, cudaStream_t s) {
    accept_tree_kernel<<<1, 32, 0, s>>>(am, ids, d_primary, d_secondary, N, d_path_slots, d_keep, d_bonus_tok);
}

void spec_accept_tree_kary(const int* am, const int* ids, const int* d_parent, int N, int* d_win_slots, int* d_keep, int* d_bonus_tok, cudaStream_t s) {
    accept_tree_kary_kernel<<<1, 32, 0, s>>>(am, ids, d_parent, N, d_win_slots, d_keep, d_bonus_tok);
}

void build_refresh_tree_ids(const int* win_ids, const int* d_bonus_tok, const int* d_win_slots, const int* keep, int n, int* out_ids, cudaStream_t s) {
    build_refresh_tree_ids_kernel<<<1, 32, 0, s>>>(win_ids, d_bonus_tok, d_win_slots, keep, n, out_ids);
}

void gather_rows_by_slots(const float* src, const int* d_win_slots, const int* keep, int n, int width, float* dst, cudaStream_t s) {
    gather_rows_by_slots_kernel<<<dim3((width + 255) / 256, n), 256, 0, s>>>(src, d_win_slots, keep, n, width, dst);
}

void select_slot_row(const float* src, const int* d_win_slots, const int* keep, int n, int width, float* dst, cudaStream_t s) {
    select_slot_row_kernel<<<(width + 255) / 256, 256, 0, s>>>(src, d_win_slots, keep, n, width, dst);
}

void gather_batch_rows(const float* src, const int* d_parent_slots, int B, int width, float* dst, cudaStream_t s) {
    gather_batch_rows_kernel<<<dim3((width + 255) / 256, B), 256, 0, s>>>(src, d_parent_slots, B, width, dst);
}

void scatter_batch_rows(const float* src, const int* d_dst_slots, int B, int width, float* dst, cudaStream_t s) {
    scatter_batch_rows_kernel<<<dim3((width + 255) / 256, B), 256, 0, s>>>(src, d_dst_slots, B, width, dst);
}

void mtp_top4_prob_entropy(const float* logits, const int* screen_ids, int B, int V, MtpDraftTop4Dev* out, cudaStream_t s) {
    k_mtp_top4_prob_entropy<<<static_cast<unsigned>(B), 256, 0, s>>>(logits, screen_ids, V, out);
}

void pack_layer_ridx_u8(const int32_t* ridx, uint8_t* dst, int N, int top_k, int il, int n_layers, cudaStream_t s) {
    const int tot = N * top_k;
    pack_layer_ridx_u8_kernel<<<(tot + 127) / 128, 128, 0, s>>>(ridx, dst, N, top_k, il, n_layers);
}

void gather_commit_ridx_u8(const uint8_t* src, const int32_t* d_win_slots, const int32_t* keep, int max_n, int stride_bytes, uint8_t* dst, cudaStream_t s) {
    const int tot = max_n * stride_bytes;
    gather_commit_ridx_u8_kernel<<<(tot + 255) / 256, 256, 0, s>>>(src, d_win_slots, keep, max_n, stride_bytes, dst);
}

}  // namespace strata::q4lite::gpu
