// engine/src/kfd/kfd_blit.cu - AOT gfx1103 vectorized blit kernels for async D2D/H2D/D2H memcpy & memset.
// Compiled through standard Clang HIP frontend so calls automatically participate in AQL streams and hipGraph capture.
#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>

namespace q4kfd {

namespace {

__global__ void k_blit_memcpy_u4(uint4* __restrict__ dst, const uint4* __restrict__ src, uint64_t nvec) {
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = tid; i < nvec; i += stride) {
        dst[i] = src[i];
    }
}

__global__ void k_blit_memcpy_u1(uint8_t* __restrict__ dst, const uint8_t* __restrict__ src, uint64_t nbytes) {
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = tid; i < nbytes; i += stride) {
        dst[i] = src[i];
    }
}

__global__ void k_blit_memcpy_mixed(uint8_t* __restrict__ dst, const uint8_t* __restrict__ src, uint64_t nbytes) {
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    // Fast 16-byte path when both pointers are 16-byte aligned, plus tail bytes
    if (((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 15u) == 0u) {
        const uint64_t nvec = nbytes >> 4;
        auto* d4 = reinterpret_cast<uint4*>(dst);
        const auto* s4 = reinterpret_cast<const uint4*>(src);
        for (uint64_t i = tid; i < nvec; i += stride) d4[i] = s4[i];
        const uint64_t tail_off = nvec << 4;
        for (uint64_t i = tail_off + tid; i < nbytes; i += stride) dst[i] = src[i];
        return;
    }
    if (((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 3u) == 0u) {
        const uint64_t n4 = nbytes >> 2;
        auto* d1 = reinterpret_cast<uint32_t*>(dst);
        const auto* s1 = reinterpret_cast<const uint32_t*>(src);
        for (uint64_t i = tid; i < n4; i += stride) d1[i] = s1[i];
        const uint64_t tail_off = n4 << 2;
        for (uint64_t i = tail_off + tid; i < nbytes; i += stride) dst[i] = src[i];
        return;
    }
    for (uint64_t i = tid; i < nbytes; i += stride) dst[i] = src[i];
}

__global__ void k_blit_memset_mixed(uint8_t* __restrict__ dst, uint32_t byte_val, uint64_t nbytes) {
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    const uint8_t b = static_cast<uint8_t>(byte_val & 0xffu);
    const uint32_t w = static_cast<uint32_t>(b) * 0x01010101u;
    const uint4 v4 = make_uint4(w, w, w, w);

    const uintptr_t addr = reinterpret_cast<uintptr_t>(dst);
    const uint64_t head = (16u - (addr & 15u)) & 15u;
    if (nbytes < head + 16u) {
        for (uint64_t i = tid; i < nbytes; i += stride) dst[i] = b;
        return;
    }
    if (tid < head) dst[tid] = b;
    const uint64_t rem = nbytes - head;
    const uint64_t nvec = rem >> 4;
    auto* d4 = reinterpret_cast<uint4*>(dst + head);
    for (uint64_t i = tid; i < nvec; i += stride) d4[i] = v4;
    const uint64_t tail_off = head + (nvec << 4);
    for (uint64_t i = tail_off + tid; i < nbytes; i += stride) dst[i] = b;
}

inline uint32_t blit_blocks(uint64_t items) {
    uint64_t b = (items + 255u) / 256u;
    if (b == 0) b = 1;
    if (b > 256u) b = 256u;  // 256 blocks x 256 threads saturates 12-CU gfx1103 DDR5 bandwidth
    return static_cast<uint32_t>(b);
}

}  // namespace

void launch_blit_memcpy(void* dst, const void* src, size_t bytes, hipStream_t stream) {
    if (bytes == 0 || dst == src) return;
    const uintptr_t align_bits = reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src);
    if ((align_bits & 15u) == 0u && (bytes & 15u) == 0u) {
        const uint64_t nvec = bytes >> 4;
        k_blit_memcpy_u4<<<blit_blocks(nvec), 256, 0, stream>>>(
            static_cast<uint4*>(dst), static_cast<const uint4*>(src), nvec);
        return;
    }
    if (bytes < 256u && (align_bits & 3u) != 0u) {
        k_blit_memcpy_u1<<<1, 256, 0, stream>>>(
            static_cast<uint8_t*>(dst), static_cast<const uint8_t*>(src), bytes);
        return;
    }
    const uint64_t work = ((align_bits & 15u) == 0u) ? ((bytes + 15u) >> 4)
                                                     : (((align_bits & 3u) == 0u) ? ((bytes + 3u) >> 2) : bytes);
    k_blit_memcpy_mixed<<<blit_blocks(work), 256, 0, stream>>>(
        static_cast<uint8_t*>(dst), static_cast<const uint8_t*>(src), bytes);
}

void launch_blit_memset(void* dst, int value, size_t bytes, hipStream_t stream) {
    if (bytes == 0) return;
    const uint64_t work = (bytes >= 32u) ? ((bytes + 15u) >> 4) : bytes;
    k_blit_memset_mixed<<<blit_blocks(work), 256, 0, stream>>>(
        static_cast<uint8_t*>(dst), static_cast<uint32_t>(value & 0xff), bytes);
}

}  // namespace q4kfd
