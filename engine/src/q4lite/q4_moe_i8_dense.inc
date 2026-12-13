// src/q4lite/q4_moe_i8_dense.inc - HIP fallback launchers of the LDS INT8 WMMA dense GEMM (STRATA_Q4_PF_I8_DIR=0).
// Included by q4_moe.cu inside the anonymous namespace of the HIP dense GEMM host code, after k_sum_z.
template <int C, int NS, int TN>
void dense8_run(const uint8_t* W, int rows, int K, int N, const int8_t* x1, const int8_t* x2, const float* xs, float* out, int out_stride, size_t zstride, int nz, cudaStream_t s) {
    const size_t smem = tc8_smem_bytes<C>(NS, TN);
    const dim3 grid((rows + kTcM - 1) / kTcM, (N + TN - 1) / TN, nz);
    k_tc8_dense<C, NS, TN><<<grid, 128, smem, s>>>(W, rows, K, N, x1, x2, xs, out, out_stride, zstride, e8p_dev());
}
template <int C, int NS>
void dense8_tn(int tn, const uint8_t* W, int rows, int K, int N, const int8_t* x1, const int8_t* x2, const float* xs, float* out, int out_stride, size_t zstride, int nz, cudaStream_t s) {
    if (tn == 64) dense8_run<C, NS, 64>(W, rows, K, N, x1, x2, xs, out, out_stride, zstride, nz, s);
    else if (tn == 32) dense8_run<C, NS, 32>(W, rows, K, N, x1, x2, xs, out, out_stride, zstride, nz, s);
    else dense8_run<C, NS, 16>(W, rows, K, N, x1, x2, xs, out, out_stride, zstride, nz, s);
}
template <int C>
void dense8_ns(int ns, int tn, const uint8_t* W, int rows, int K, int N, const int8_t* x1, const int8_t* x2, const float* xs, float* out, int out_stride, size_t zstride, int nz, cudaStream_t s) {
    if (ns >= 2) dense8_tn<C, 2>(tn, W, rows, K, N, x1, x2, xs, out, out_stride, zstride, nz, s);
    else dense8_tn<C, 1>(tn, W, rows, K, N, x1, x2, xs, out, out_stride, zstride, nz, s);
}
