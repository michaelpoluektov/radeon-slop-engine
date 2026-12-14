// q4_kfd_replay_test: lean GPU unit test for AMDKFD_IOC_WAIT_EVENTS hybrid interrupt
// synchronization and parameterized AQL graph replay (ptr, ptr_range+delta, u32,
// explicit arg, COV5 grid patching, conditional node enable, and auto-quiesce).
#include "q4/kfd_replay.hpp"

#include <hip/hip_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static int g_bad = 0;
#define CHECK(c)                                                                       \
    do {                                                                               \
        if (!(c)) {                                                                    \
            std::printf("FAIL line %d: %s\n", __LINE__, #c);                           \
            ++g_bad;                                                                   \
        }                                                                              \
    } while (0)

__global__ void k_spin_delay(uint32_t* out, uint64_t ticks) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const uint64_t t0 = wall_clock64();
        while ((wall_clock64() - t0) < ticks) {}
        *out = 0x12345678u;
    }
}

__global__ void k_scale_add_grid(const float* in, float* out, uint32_t scale, uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = in[i] * static_cast<float>(scale) + static_cast<float>(gridDim.x);
    }
}

__global__ void k_add_bias(float* buf, uint32_t bias, uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        buf[i] += static_cast<float>(bias);
    }
}

int main() {
    CHECK(q4_kfd_replay_available() == 1);

    hipStream_t s = nullptr;
    CHECK(hipStreamCreate(&s) == hipSuccess);

    // 1. Hybrid spin + AMDKFD_IOC_WAIT_EVENTS interrupt wakeup verification:
    //    500,000 ticks @ 100 MHz = 5.0 ms (far past the ~50 us fast-spin window,
    //    well below the 50 ms safety timeout -> proves genuine GPU IRQ wakeup).
    uint32_t* d_flag = nullptr;
    CHECK(hipMalloc(&d_flag, sizeof(uint32_t)) == hipSuccess);
    CHECK(hipMemset(d_flag, 0, sizeof(uint32_t)) == hipSuccess);
    auto t0 = std::chrono::steady_clock::now();
    k_spin_delay<<<1, 64, 0, s>>>(d_flag, 500000ULL);
    CHECK(hipStreamSynchronize(s) == hipSuccess);
    const double wait_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    uint32_t h_flag = 0;
    CHECK(hipMemcpy(&h_flag, d_flag, sizeof(uint32_t), hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(h_flag == 0x12345678u);
    CHECK(wait_ms >= 3.5 && wait_ms < 40.0);
    std::printf("kfd_wait_events: 5ms GPU kernel woke in %.2f ms\n", wait_ms);

    // 2. Parameterized AQL graph replay: capture once, patch ptr/ptr_range/u32/explicit/grid/enabled.
    constexpr uint32_t kN = 128;
    constexpr uint32_t kSlotStride = 256;  // 256 floats per slot; test non-zero offset delta (+64 floats)
    constexpr uint32_t kOffset = 64;
    float* d_in_a = nullptr;
    float* d_in_b = nullptr;
    float* d_arena = nullptr;  // 2 slots * kSlotStride floats
    CHECK(hipMalloc(&d_in_a, kN * sizeof(float)) == hipSuccess);
    CHECK(hipMalloc(&d_in_b, kN * sizeof(float)) == hipSuccess);
    CHECK(hipMalloc(&d_arena, 2 * kSlotStride * sizeof(float)) == hipSuccess);

    std::vector<float> h_a(kN), h_b(kN), h_out(kN);
    for (uint32_t i = 0; i < kN; ++i) {
        h_a[i] = static_cast<float>(i + 1);
        h_b[i] = static_cast<float>(100 + i);
    }
    CHECK(hipMemcpy(d_in_a, h_a.data(), kN * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMemcpy(d_in_b, h_b.data(), kN * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMemset(d_arena, 0, 2 * kSlotStride * sizeof(float)) == hipSuccess);

    float* slot0_base = d_arena;
    float* slot1_base = d_arena + kSlotStride;
    float* slot0_sub = slot0_base + kOffset;
    float* slot1_sub = slot1_base + kOffset;

    constexpr uint32_t kScaleSentinel = 0x00000003u;
    constexpr uint32_t kBiasInit = 7u;

    hipGraph_t graph = nullptr;
    hipGraphExec_t exec = nullptr;
    CHECK(hipStreamBeginCapture(s, hipStreamCaptureModeGlobal) == hipSuccess);
    k_scale_add_grid<<<2, 64, 0, s>>>(d_in_a, slot0_sub, kScaleSentinel, kN);
    k_add_bias<<<2, 64, 0, s>>>(slot0_sub, kBiasInit, kN);
    CHECK(hipStreamEndCapture(s, &graph) == hipSuccess);
    CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == hipSuccess);
    CHECK(hipGraphDestroy(graph) == hipSuccess);

    CHECK(q4_kfd_graph_kernel_count(exec) == 2);
    CHECK(std::strstr(q4_kfd_graph_kernel_name(exec, 0), "k_scale_add_grid") != nullptr);
    CHECK(std::strstr(q4_kfd_graph_kernel_name(exec, 1), "k_add_bias") != nullptr);

    int32_t b_in = -1, b_slot = -1, b_scale = -1, b_bias = -1;
    size_t n_in = 0, n_slot = 0, n_scale = 0;
    CHECK(q4_kfd_graph_bind_ptr(exec, d_in_a, &b_in, &n_in) == hipSuccess && n_in == 1);
    CHECK(q4_kfd_graph_bind_ptr_range(exec, slot0_base, kSlotStride * sizeof(float), &b_slot, &n_slot) == hipSuccess && n_slot == 2);
    CHECK(q4_kfd_graph_bind_u32(exec, kScaleSentinel, &b_scale, &n_scale) == hipSuccess && n_scale == 1);
    CHECK(q4_kfd_graph_bind_kernel_arg(exec, 1, 1, &b_bias) == hipSuccess);

    // Replay A: baseline captured args -> out[i] = h_a[i]*3 + gridDim(2) + bias(7)
    CHECK(hipGraphLaunch(exec, s) == hipSuccess);
    CHECK(hipStreamSynchronize(s) == hipSuccess);
    CHECK(hipMemcpy(h_out.data(), slot0_sub, kN * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
    for (uint32_t i = 0; i < kN; ++i) CHECK(std::fabs(h_out[i] - (h_a[i] * 3.0f + 2.0f + 7.0f)) < 1e-4f);

    // Replay B: patch input ptr -> d_in_b, slot base -> slot1_base (preserving +kOffset delta!),
    //           scale -> 5, bias -> 11, grid -> 4 blocks (test COV5 gridDim.x update).
    //           Launch Replay B and immediately patch for Replay C without manual sync (tests auto-quiesce!).
    CHECK(q4_kfd_graph_patch_ptr(exec, b_in, d_in_b) == hipSuccess);
    CHECK(q4_kfd_graph_patch_ptr_base(exec, b_slot, slot1_base) == hipSuccess);
    CHECK(q4_kfd_graph_patch_u32(exec, b_scale, 5u) == hipSuccess);
    CHECK(q4_kfd_graph_patch_u32(exec, b_bias, 11u) == hipSuccess);
    CHECK(q4_kfd_graph_patch_kernel_grid(exec, 0, 4, 1, 1) == hipSuccess);
    CHECK(hipGraphLaunch(exec, s) == hipSuccess);

    // Replay C (without explicit sync after Replay B): disable kernel 1 (k_add_bias) and write back to slot0!
    CHECK(q4_kfd_graph_patch_ptr_base(exec, b_slot, slot0_base) == hipSuccess);
    CHECK(q4_kfd_graph_patch_u32(exec, b_scale, 2u) == hipSuccess);
    CHECK(q4_kfd_graph_set_kernel_enabled(exec, 1, 0) == hipSuccess);
    CHECK(hipGraphLaunch(exec, s) == hipSuccess);
    CHECK(hipStreamSynchronize(s) == hipSuccess);

    // Verify Replay B output in slot1_sub was NOT corrupted by Replay C's immediate patch!
    CHECK(hipMemcpy(h_out.data(), slot1_sub, kN * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
    for (uint32_t i = 0; i < kN; ++i) CHECK(std::fabs(h_out[i] - (h_b[i] * 5.0f + 4.0f + 11.0f)) < 1e-4f);

    // Verify Replay C output in slot0_sub skipped k_add_bias and used gridDim(4) + scale(2).
    CHECK(hipMemcpy(h_out.data(), slot0_sub, kN * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
    for (uint32_t i = 0; i < kN; ++i) CHECK(std::fabs(h_out[i] - (h_b[i] * 2.0f + 4.0f)) < 1e-4f);

    CHECK(hipGraphExecDestroy(exec) == hipSuccess);
    CHECK(hipFree(d_arena) == hipSuccess);
    CHECK(hipFree(d_in_b) == hipSuccess);
    CHECK(hipFree(d_in_a) == hipSuccess);
    CHECK(hipFree(d_flag) == hipSuccess);
    CHECK(hipStreamDestroy(s) == hipSuccess);

    std::printf("q4_kfd_replay_test: %s (%d failures)\n", g_bad == 0 ? "PASS" : "FAIL", g_bad);
    return g_bad == 0 ? 0 : 1;
}
