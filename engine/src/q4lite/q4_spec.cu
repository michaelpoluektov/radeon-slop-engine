// src/q4lite/q4_spec.cu - see q4_spec.hpp.
// P0: Eliminates 80B private-memory spill in k_mtp_top4_prob_entropy via register-only Top4Reg + direct stores.
// P6: Consolidates 7 PLE conv/hist kernels into unified pm::k_ple_conv_engine & pm::k_ple_hist_engine.
#include "q4_spec.hpp"
#include "strata/kernels/pm/norm_rope_router_engine.cuh"

#include <algorithm>
#include <vector>

namespace strata::q4lite::gpu {

namespace pm = strata::kernels::pm;

namespace {

__global__ void accept_kernel(const int* __restrict__ am, const int* __restrict__ ids, int N, int* __restrict__ keep) {
    if (threadIdx.x != 0) return;
    int k = 1;
    while (k < N && am[k - 1] == ids[k]) ++k;
    *keep = k;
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

// Spill-free single-pass batched draft-head top-4 + Shannon entropy (0B private stack, down from 80B spill!)
__global__ void __launch_bounds__(256)
k_mtp_top4_prob_entropy(const float* __restrict__ logits, const int* __restrict__ screen_ids,
                        int V, bool mask_nul, MtpDraftTop4Dev* __restrict__ out) {
    __shared__ float s_v[8][4];
    __shared__ int s_id[8][4];
    __shared__ float s_esum[8];
    __shared__ float s_xsum[8];
    __shared__ float s_max;

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float* lg = logits + static_cast<size_t>(row) * V;

    pm::Top4Reg top = pm::Top4Reg::init();
    for (int r = tid; r < V; r += 256) {
        const int tok = screen_ids ? screen_ids[r] : r;
        if (mask_nul && tok == 188) continue;
        top.insert(lg[r], tok);
    }

    // Warp merge of top-4 in pure scalar registers (zero local array indexing!)
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        const float ov0 = __shfl_xor_sync(pm::kFullMask, top.v0, off);
        const int   oi0 = __shfl_xor_sync(pm::kFullMask, top.i0, off);
        const float ov1 = __shfl_xor_sync(pm::kFullMask, top.v1, off);
        const int   oi1 = __shfl_xor_sync(pm::kFullMask, top.i1, off);
        const float ov2 = __shfl_xor_sync(pm::kFullMask, top.v2, off);
        const int   oi2 = __shfl_xor_sync(pm::kFullMask, top.i2, off);
        const float ov3 = __shfl_xor_sync(pm::kFullMask, top.v3, off);
        const int   oi3 = __shfl_xor_sync(pm::kFullMask, top.i3, off);
        top.insert(ov0, oi0);
        top.insert(ov1, oi1);
        top.insert(ov2, oi2);
        top.insert(ov3, oi3);
    }
    if (lane == 0) {
        s_v[warp][0] = top.v0; s_id[warp][0] = top.i0;
        s_v[warp][1] = top.v1; s_id[warp][1] = top.i1;
        s_v[warp][2] = top.v2; s_id[warp][2] = top.i2;
        s_v[warp][3] = top.v3; s_id[warp][3] = top.i3;
    }
    __syncthreads();
    if (tid == 0) {
        pm::Top4Reg g = pm::Top4Reg::init();
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            g.insert(s_v[w][0], s_id[w][0]);
            g.insert(s_v[w][1], s_id[w][1]);
            g.insert(s_v[w][2], s_id[w][2]);
            g.insert(s_v[w][3], s_id[w][3]);
        }
        s_v[0][0] = g.v0; s_id[0][0] = g.i0;
        s_v[0][1] = g.v1; s_id[0][1] = g.i1;
        s_v[0][2] = g.v2; s_id[0][2] = g.i2;
        s_v[0][3] = g.v3; s_id[0][3] = g.i3;
        s_max = g.v0;
    }
    __syncthreads();

    const float mval = s_max;
    float es = 0.0f, xs = 0.0f;
    for (int r = tid; r < V; r += 256) {
        const int tok = screen_ids ? screen_ids[r] : r;
        if (mask_nul && tok == 188) continue;
        const float dx = lg[r] - mval;
        const float ex = __expf(dx);
        if (ex > 0.0f) {
            es += ex;
            xs += dx * ex;
        }
    }
    es = pm::warp_sum_f32(es);
    xs = pm::warp_sum_f32(xs);
    if (lane == 0) { s_esum[warp] = es; s_xsum[warp] = xs; }
    __syncthreads();

    if (tid == 0) {
        float tot_e = 0.0f, tot_x = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) { tot_e += s_esum[w]; tot_x += s_xsum[w]; }
        const float inv_e = tot_e > 0.0f ? (1.0f / tot_e) : 0.0f;
        int cnt = 0;
        MtpDraftTop4Dev& dst = out[row];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int id_k = s_id[0][k];
            const float v_k = s_v[0][k];
            dst.ids[k] = id_k;
            dst.logits[k] = v_k;
            if (id_k >= 0) {
                dst.probs[k] = __expf(v_k - mval) * inv_e;
                ++cnt;
            } else {
                dst.probs[k] = 0.0f;
            }
        }
        const float log_e = tot_e > 0.0f ? logf(tot_e) : 0.0f;
        dst.entropy = fmaxf(0.0f, log_e - tot_x * inv_e);
        dst.lse = mval + log_e;
        dst.count = cnt;
        dst.pad = 0;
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

void launch_ple_hist(const float* gvn, float* hist, float* scratch, const int* slots,
                     const int* keep_ptr, int keep_val, int ch, int H, cudaStream_t s) {
    if (H <= 0 || ch <= 0) return;
    if (H <= 16) {
        pm::k_ple_hist_engine<true><<<(ch + 255) / 256, 256, 0, s>>>(gvn, hist, nullptr, slots, keep_ptr, keep_val, ch, H);
        return;
    }
    pm::k_ple_hist_engine<false><<<(ch * H + 255) / 256, 256, 0, s>>>(gvn, hist, scratch, slots, keep_ptr, keep_val, ch, H);
    cudaMemcpyAsync(hist, scratch, static_cast<size_t>(ch) * H * sizeof(float), cudaMemcpyDeviceToDevice, s);
}

}  // namespace

void spec_accept(const int* am, const int* ids, int N, int* keep, cudaStream_t s) { accept_kernel<<<1, 32, 0, s>>>(am, ids, N, keep); }
void ple_conv_only(float* h, const float* gv, const float* gvn, const float* w, const float* hist, int N, int ch, int K, int dil, cudaStream_t s) {
    pm::k_ple_conv_engine<0><<<dim3((ch + 255) / 256, N), 256, 0, s>>>(h, gv, gvn, w, hist, nullptr, N, ch, K, dil);
}
void ple_hist_commit(const float* gvn, float* hist, float* scratch, const int* keep, int ch, int K, int dil, cudaStream_t s) {
    launch_ple_hist(gvn, hist, scratch, nullptr, keep, 0, ch, (K - 1) * dil, s);
}
void ple_conv_only_tree(float* h, const float* gv, const float* gvn, const float* w, const float* hist, const int* d_parent, int N, int ch, int K, int dil, cudaStream_t s) {
    pm::k_ple_conv_engine<1><<<dim3((ch + 255) / 256, N), 256, 0, s>>>(h, gv, gvn, w, hist, d_parent, N, ch, K, dil);
}
void ple_hist_commit_tree(const float* gvn, float* hist, float* scratch, const int* d_win_slots, const int* keep, int ch, int K, int dil, cudaStream_t s) {
    launch_ple_hist(gvn, hist, scratch, d_win_slots, keep, 0, ch, (K - 1) * dil, s);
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
    int chain[16];
    for (int i = 0; i < N; ++i) {
        int L = 0;
        for (int cur = i; cur >= 0 && cur < N && L < 16; cur = out.parent[cur]) chain[L++] = cur;
        for (int a = 0, b = L - 1; a < b; ++a, --b) std::swap(chain[a], chain[b]);
        uint16_t mask = 0;
        for (int k = 0; k < L; ++k) mask |= static_cast<uint16_t>(1u << chain[k]);
        out.ancestor_mask[i] = mask;
        out.depth[i] = L - 1;
        for (int tap = 0; tap < 4; ++tap) {
            const int pos = L - 4 + tap;
            out.conv4_taps[i][tap] = pos >= 0 ? chain[pos] : pos;
        }
        for (int tap = 0; tap < 3; ++tap) {
            const int pos = (L - 1) - (2 - tap) * 3;
            out.ple_taps[i][tap] = pos >= 0 ? chain[pos] : pos;
        }
    }
}

void ple_conv_tree_only(float* h, const float* gv, const float* gvn, const float* w, const float* hist, const int* d_ple_taps, int N, int ch, int K, int dil, cudaStream_t s) {
    pm::k_ple_conv_engine<2><<<dim3((ch + 255) / 256, N), 256, 0, s>>>(h, gv, gvn, w, hist, d_ple_taps, N, ch, K, dil);
}

void ple_hist_tree_commit(const float* gvn, float* hist, float* scratch, const int* d_path_slots, const int* d_keep, int ch, int K, int dil, cudaStream_t s) {
    launch_ple_hist(gvn, hist, scratch, d_path_slots, d_keep, 0, ch, (K - 1) * dil, s);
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

void mtp_top4_prob_entropy(const float* logits, const int* screen_ids, int B, int V, MtpDraftTop4Dev* out, cudaStream_t s, bool mask_nul) {
    k_mtp_top4_prob_entropy<<<static_cast<unsigned>(B), 256, 0, s>>>(logits, screen_ids, V, mask_nul, out);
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
