#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

__global__ void bw_read_k(const uint4* __restrict__ data, uint4* __restrict__ sink, size_t n) {
    size_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = gridDim.x * blockDim.x;
    uint4 a0{0,0,0,0}, a1{0,0,0,0}, a2{0,0,0,0}, a3{0,0,0,0};
    for (size_t i = gid; i + 3 * tot < n; i += 4 * tot) {
        uint4 v0 = data[i], v1 = data[i + tot], v2 = data[i + 2 * tot], v3 = data[i + 3 * tot];
        a0.x ^= v0.x; a0.y ^= v0.y; a0.z ^= v0.z; a0.w ^= v0.w;
        a1.x ^= v1.x; a1.y ^= v1.y; a1.z ^= v1.z; a1.w ^= v1.w;
        a2.x ^= v2.x; a2.y ^= v2.y; a2.z ^= v2.z; a2.w ^= v2.w;
        a3.x ^= v3.x; a3.y ^= v3.y; a3.z ^= v3.z; a3.w ^= v3.w;
    }
    uint4 a{a0.x^a1.x^a2.x^a3.x, a0.y^a1.y^a2.y^a3.y, a0.z^a1.z^a2.z^a3.z, a0.w^a1.w^a2.w^a3.w};
    if (a.x == 0xDEADBEEFu && a.y == 0xCAFEBABEu) sink[gid & 255] = a;
}

static double bench_ptr(const uint4* ptr, uint4* sink, size_t bytes) {
    size_t n = bytes / 16;
    hipEvent_t e0, e1;
    (void)hipEventCreate(&e0); (void)hipEventCreate(&e1);
    for (int i = 0; i < 3; ++i) hipLaunchKernelGGL(bw_read_k, dim3(4096), dim3(256), 0, 0, ptr, sink, n);
    (void)hipDeviceSynchronize();
    std::vector<double> dts;
    for (int i = 0; i < 9; ++i) {
        (void)hipEventRecord(e0, 0);
        hipLaunchKernelGGL(bw_read_k, dim3(4096), dim3(256), 0, 0, ptr, sink, n);
        (void)hipEventRecord(e1, 0);
        (void)hipEventSynchronize(e1);
        float ms = 0;
        (void)hipEventElapsedTime(&ms, e0, e1);
        dts.push_back(ms * 1e-3);
    }
    (void)hipEventDestroy(e0); (void)hipEventDestroy(e1);
    std::sort(dts.begin(), dts.end());
    return (bytes / dts[dts.size() / 2]) / 1e9;
}

int main() {
    constexpr size_t kBytes = 256ull << 20;
    uint4 *d = nullptr, *h = nullptr, *hm = nullptr, *sink = nullptr;
    (void)hipMalloc(&sink, 4096);
    if (hipMalloc(&d, kBytes) == hipSuccess) {
        (void)hipMemset(d, 0x33, kBytes);
        std::printf("hipMalloc_read_256m         : %6.2f GB/s\n", bench_ptr(d, sink, kBytes));
        (void)hipFree(d);
    }
    if (hipHostMalloc(&h, kBytes, hipHostMallocMapped) == hipSuccess) {
        std::memset(h, 0x44, kBytes);
        uint4* dp = nullptr;
        (void)hipHostGetDevicePointer((void**)&dp, h, 0);
        std::printf("hipHostMalloc_mapped_256m   : %6.2f GB/s\n", bench_ptr(dp, sink, kBytes));
        (void)hipHostFree(h);
    }
    if (hipMallocManaged(&hm, kBytes) == hipSuccess) {
        std::memset(hm, 0x55, kBytes);
        std::printf("hipMallocManaged_256m       : %6.2f GB/s\n", bench_ptr(hm, sink, kBytes));
        (void)hipFree(hm);
    }
    (void)hipFree(sink);
    return 0;
}
