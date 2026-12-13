// bench/hw/vk_roofline.cpp - Radeon 780M (gfx1103) Vulkan/RADV bandwidth, ALU/WMMA compute, and CPU+iGPU UMA contention bench.
#include <vulkan/vulkan.h>
#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

namespace {

#define VK_CHECK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { \
    std::fprintf(stderr, "Vulkan error %d at %s:%d\n", int(r_), __FILE__, __LINE__); std::exit(1); } } while(0)

std::vector<uint32_t> load_spv(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { std::fprintf(stderr, "Cannot open %s\n", path.c_str()); std::exit(1); }
    size_t sz = static_cast<size_t>(f.tellg());
    f.seekg(0);
    std::vector<uint32_t> code(sz / 4);
    f.read(reinterpret_cast<char*>(code.data()), static_cast<std::streamsize>(sz));
    return code;
}

struct VkCtx {
    VkInstance inst{};
    VkPhysicalDevice phys{};
    VkPhysicalDeviceProperties props{};
    VkPhysicalDeviceMemoryProperties mem_props{};
    VkDevice dev{};
    VkQueue queue{};
    uint32_t qfam = 0;
    VkCommandPool cmd_pool{};
    VkDescriptorPool desc_pool{};
    VkQueryPool qpool{};
    bool has_coop_mat = false;
};

struct Buf {
    VkBuffer buf{};
    VkDeviceMemory mem{};
    VkDeviceSize size = 0;
    uint32_t mem_type = 0;
};

int find_mem_type(const VkPhysicalDeviceMemoryProperties& mp, uint32_t bits,
                  VkMemoryPropertyFlags req, VkMemoryPropertyFlags forbid = 0) {
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if (!(bits & (1u << i))) continue;
        auto f = mp.memoryTypes[i].propertyFlags;
        if ((f & req) == req && (f & forbid) == 0) return static_cast<int>(i);
    }
    return -1;
}

Buf make_buf(VkCtx& c, VkDeviceSize sz, int mem_type) {
    Buf b{};
    b.size = sz;
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = sz;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VK_CHECK(vkCreateBuffer(c.dev, &bi, nullptr, &b.buf));
    VkMemoryRequirements mr{};
    vkGetBufferMemoryRequirements(c.dev, b.buf, &mr);
    if (mem_type < 0 || !(mr.memoryTypeBits & (1u << mem_type))) {
        std::fprintf(stderr, "Requested mem_type %d incompatible with buffer bits 0x%x\n", mem_type, mr.memoryTypeBits);
        std::exit(1);
    }
    b.mem_type = static_cast<uint32_t>(mem_type);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = mr.size;
    ai.memoryTypeIndex = b.mem_type;
    VK_CHECK(vkAllocateMemory(c.dev, &ai, nullptr, &b.mem));
    VK_CHECK(vkBindBufferMemory(c.dev, b.buf, b.mem, 0));
    return b;
}

void free_buf(VkCtx& c, Buf& b) {
    if (b.buf) vkDestroyBuffer(c.dev, b.buf, nullptr);
    if (b.mem) vkFreeMemory(c.dev, b.mem, nullptr);
    b = {};
}

struct Pipe {
    VkDescriptorSetLayout dsl{};
    VkPipelineLayout pl{};
    VkPipeline pipe{};
    VkDescriptorSet ds{};
};

Pipe make_pipe(VkCtx& c, const std::string& spv_path, int n_bufs, bool force_wave32) {
    Pipe p{};
    std::vector<VkDescriptorSetLayoutBinding> binds(n_bufs);
    for (int i = 0; i < n_bufs; ++i) {
        binds[i].binding = static_cast<uint32_t>(i);
        binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        binds[i].descriptorCount = 1;
        binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dsli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dsli.bindingCount = static_cast<uint32_t>(n_bufs);
    dsli.pBindings = binds.data();
    VK_CHECK(vkCreateDescriptorSetLayout(c.dev, &dsli, nullptr, &p.dsl));

    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 8};
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &p.dsl;
    pli.pushConstantRangeCount = 1;
    pli.pPushConstantRanges = &pcr;
    VK_CHECK(vkCreatePipelineLayout(c.dev, &pli, nullptr, &p.pl));

    auto code = load_spv(spv_path);
    VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smi.codeSize = code.size() * 4;
    smi.pCode = code.data();
    VkShaderModule sm{};
    VK_CHECK(vkCreateShaderModule(c.dev, &smi, nullptr, &sm));

    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rss{
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
    rss.requiredSubgroupSize = 32;

    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = sm;
    cpci.stage.pName = "main";
    if (force_wave32) {
        cpci.stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
        cpci.stage.pNext = &rss;
    }
    cpci.layout = p.pl;
    VK_CHECK(vkCreateComputePipelines(c.dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &p.pipe));
    vkDestroyShaderModule(c.dev, sm, nullptr);

    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = c.desc_pool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &p.dsl;
    VK_CHECK(vkAllocateDescriptorSets(c.dev, &dsai, &p.ds));
    return p;
}

void bind_bufs(VkCtx& c, Pipe& p, const std::vector<Buf*>& bufs) {
    std::vector<VkDescriptorBufferInfo> infos(bufs.size());
    std::vector<VkWriteDescriptorSet> writes(bufs.size());
    for (size_t i = 0; i < bufs.size(); ++i) {
        infos[i] = {bufs[i]->buf, 0, bufs[i]->size};
        writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        writes[i].dstSet = p.ds;
        writes[i].dstBinding = static_cast<uint32_t>(i);
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &infos[i];
    }
    vkUpdateDescriptorSets(c.dev, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
}

// Returns median GPU timestamp duration in seconds across `reps` dispatches (after 2 warmups)
double time_dispatch(VkCtx& c, Pipe& p, uint32_t gx, uint32_t pc0, uint32_t pc1, int reps) {
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = c.cmd_pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cmd{};
    VK_CHECK(vkAllocateCommandBuffers(c.dev, &cbai, &cmd));

    auto run_one = [&]() -> double {
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
        vkCmdResetQueryPool(cmd, c.qpool, 0, 2);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pl, 0, 1, &p.ds, 0, nullptr);
        uint32_t pc[2] = {pc0, pc1};
        vkCmdPushConstants(cmd, p.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, pc);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, c.qpool, 0);
        vkCmdDispatch(cmd, gx, 1, 1);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, c.qpool, 1);
        VK_CHECK(vkEndCommandBuffer(cmd));

        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        VK_CHECK(vkQueueSubmit(c.queue, 1, &si, VK_NULL_HANDLE));
        VK_CHECK(vkQueueWaitIdle(c.queue));

        uint64_t ts[2] = {};
        VK_CHECK(vkGetQueryPoolResults(c.dev, c.qpool, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                                       VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        return static_cast<double>(ts[1] - ts[0]) * static_cast<double>(c.props.limits.timestampPeriod) * 1e-9;
    };

    run_one(); run_one(); // warmup
    std::vector<double> dts;
    dts.reserve(reps);
    for (int i = 0; i < reps; ++i) dts.push_back(run_one());
    vkFreeCommandBuffers(c.dev, c.cmd_pool, 1, &cmd);
    std::sort(dts.begin(), dts.end());
    return dts[dts.size() / 2];
}

const char* ctype_name(VkComponentTypeKHR t) {
    switch (t) {
        case VK_COMPONENT_TYPE_FLOAT16_KHR: return "f16";
        case VK_COMPONENT_TYPE_FLOAT32_KHR: return "f32";
        case VK_COMPONENT_TYPE_SINT8_KHR: return "i8";
        case VK_COMPONENT_TYPE_SINT32_KHR: return "i32";
        case VK_COMPONENT_TYPE_UINT8_KHR: return "u8";
        case VK_COMPONENT_TYPE_UINT32_KHR: return "u32";
        case VK_COMPONENT_TYPE_BFLOAT16_KHR: return "bf16";
        default: return "?";
    }
}

} // namespace

int main(int argc, char** argv) {
    const std::string spv_dir = (argc > 1) ? argv[1] : "/workspace/build/hw";
    VkCtx c{};

    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    ai.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &ai;
    VK_CHECK(vkCreateInstance(&ici, nullptr, &c.inst));

    uint32_t ndev = 0;
    VK_CHECK(vkEnumeratePhysicalDevices(c.inst, &ndev, nullptr));
    std::vector<VkPhysicalDevice> devs(ndev);
    VK_CHECK(vkEnumeratePhysicalDevices(c.inst, &ndev, devs.data()));
    for (auto d : devs) {
        VkPhysicalDeviceProperties p{};
        vkGetPhysicalDeviceProperties(d, &p);
        if (p.vendorID == 0x1002) { c.phys = d; c.props = p; break; }
    }
    if (!c.phys) { std::fprintf(stderr, "No AMD Vulkan device found\n"); return 1; }
    vkGetPhysicalDeviceMemoryProperties(c.phys, &c.mem_props);
    std::printf("=== Vulkan iGPU Roofline: %s ===\n", c.props.deviceName);
    for (uint32_t i = 0; i < c.mem_props.memoryHeapCount; ++i) {
        std::printf("  heap[%u]: %.2f GiB flags=0x%x\n", i,
                    c.mem_props.memoryHeaps[i].size / (1024.0 * 1024.0 * 1024.0),
                    c.mem_props.memoryHeaps[i].flags);
    }

    // Enumerate cooperative matrix modes
    auto pfn_cm = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
        vkGetInstanceProcAddr(c.inst, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
    if (pfn_cm) {
        uint32_t ncm = 0;
        if (pfn_cm(c.phys, &ncm, nullptr) == VK_SUCCESS && ncm > 0) {
            c.has_coop_mat = true;
            std::vector<VkCooperativeMatrixPropertiesKHR> cms(ncm, {VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR});
            pfn_cm(c.phys, &ncm, cms.data());
            std::printf("  WMMA modes (%u):", ncm);
            for (const auto& m : cms) {
                std::printf(" [%ux%ux%u %s*%s->%s]", m.MSize, m.NSize, m.KSize,
                            ctype_name(m.AType), ctype_name(m.BType), ctype_name(m.ResultType));
            }
            std::printf("\n");
        }
    }

    uint32_t nqf = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(c.phys, &nqf, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(nqf);
    vkGetPhysicalDeviceQueueFamilyProperties(c.phys, &nqf, qfs.data());
    for (uint32_t i = 0; i < nqf; ++i) {
        if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { c.qfam = i; break; }
    }

    float qprio = 1.0f;
    VkDeviceQueueCreateInfo dqci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    dqci.queueFamilyIndex = c.qfam;
    dqci.queueCount = 1;
    dqci.pQueuePriorities = &qprio;

    std::vector<const char*> exts = {
        VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME,
    };
    if (c.has_coop_mat) exts.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);

    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cmf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
    cmf.cooperativeMatrix = c.has_coop_mat ? VK_TRUE : VK_FALSE;

    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    f13.subgroupSizeControl = VK_TRUE;
    f13.computeFullSubgroups = VK_TRUE;
    f13.shaderIntegerDotProduct = VK_TRUE;
    f13.pNext = c.has_coop_mat ? &cmf : nullptr;

    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    f12.shaderFloat16 = VK_TRUE;
    f12.shaderInt8 = VK_TRUE;
    f12.storageBuffer8BitAccess = VK_TRUE;
    f12.scalarBlockLayout = VK_TRUE;
    f12.vulkanMemoryModel = VK_TRUE;
    f12.vulkanMemoryModelDeviceScope = VK_TRUE;
    f12.pNext = &f13;

    VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    f11.storageBuffer16BitAccess = VK_TRUE;
    f11.pNext = &f12;

    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &f11;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &dqci;
    dci.enabledExtensionCount = static_cast<uint32_t>(exts.size());
    dci.ppEnabledExtensionNames = exts.data();
    VK_CHECK(vkCreateDevice(c.phys, &dci, nullptr, &c.dev));
    vkGetDeviceQueue(c.dev, c.qfam, 0, &c.queue);

    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = c.qfam;
    VK_CHECK(vkCreateCommandPool(c.dev, &cpci, nullptr, &c.cmd_pool));

    VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 32};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = 16;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &dps;
    VK_CHECK(vkCreateDescriptorPool(c.dev, &dpci, nullptr, &c.desc_pool));

    VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpci.queryCount = 2;
    VK_CHECK(vkCreateQueryPool(c.dev, &qpci, nullptr, &c.qpool));

    // ---- 1. Memory Bandwidth across Heap 1 (DEVICE_LOCAL / VRAM+GTT) vs Heap 0 (HOST_CACHED GTT) ----
    constexpr VkDeviceSize kBwBytes = 256ull << 20; // 256 MiB
    constexpr uint32_t kVec4 = static_cast<uint32_t>(kBwBytes / 16);
    auto probe_bits = [&]() {
        VkBuffer tmp{};
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.size = kBwBytes;
        bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        VK_CHECK(vkCreateBuffer(c.dev, &bi, nullptr, &tmp));
        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(c.dev, tmp, &mr);
        vkDestroyBuffer(c.dev, tmp, nullptr);
        return mr.memoryTypeBits;
    }();

    int mt_dev_only = find_mem_type(c.mem_props, probe_bits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
    int mt_dev_vis  = find_mem_type(c.mem_props, probe_bits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    int mt_host_gtt = find_mem_type(c.mem_props, probe_bits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

    Pipe p_read = make_pipe(c, spv_dir + "/bw_read.spv", 2, true);
    Pipe p_copy = make_pipe(c, spv_dir + "/bw_copy.spv", 2, true);
    Buf sink = make_buf(c, 4096, mt_dev_vis);

    struct MemCase { const char* name; int mt; };
    std::vector<MemCase> cases = {
        {"igpu_bw_device_local", mt_dev_only},
        {"igpu_bw_dev_host_vis", mt_dev_vis},
        {"igpu_bw_host_cached ", mt_host_gtt},
    };
    for (auto& mc : cases) {
        if (mc.mt < 0) continue;
        Buf a = make_buf(c, kBwBytes, mc.mt);
        Buf b = make_buf(c, kBwBytes, mc.mt);
        // Touch pages so OS commits backing RAM before timing
        if (c.mem_props.memoryTypes[mc.mt].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
            void* p = nullptr;
            VK_CHECK(vkMapMemory(c.dev, a.mem, 0, kBwBytes, 0, &p));
            std::memset(p, 0x33, kBwBytes);
            vkUnmapMemory(c.dev, a.mem);
            VK_CHECK(vkMapMemory(c.dev, b.mem, 0, kBwBytes, 0, &p));
            std::memset(p, 0x44, kBwBytes);
            vkUnmapMemory(c.dev, b.mem);
        } else {
            // Fill via copy from a host buffer or just run copy warmup
            bind_bufs(c, p_copy, {&a, &b});
            time_dispatch(c, p_copy, 4096, kVec4, 0, 1);
        }
        bind_bufs(c, p_read, {&a, &sink});
        double dt_r = time_dispatch(c, p_read, 4096, kVec4, 0, 9);
        bind_bufs(c, p_copy, {&a, &b});
        double dt_c = time_dispatch(c, p_copy, 4096, kVec4, 0, 9);
        std::printf("%-26s  : read=%6.2f GB/s | copy=%6.2f GB/s (mt=%d heap=%u)\n",
                    mc.name, (kBwBytes / dt_r) / 1e9, (2.0 * kBwBytes / dt_c) / 1e9,
                    mc.mt, c.mem_props.memoryTypes[mc.mt].heapIndex);
        free_buf(c, a);
        free_buf(c, b);
    }

    // ---- 2. Simultaneous CPU + iGPU UMA Bandwidth Contention Test ----
    {
        Buf a = make_buf(c, kBwBytes, mt_dev_only >= 0 ? mt_dev_only : mt_dev_vis);
        bind_bufs(c, p_read, {&a, &sink});
        // Warm GPU
        (void)time_dispatch(c, p_read, 4096, kVec4, 0, 3);

        void* cpu_ptr = nullptr;
        if (posix_memalign(&cpu_ptr, 2ull << 20, kBwBytes) == 0) {
            std::memset(cpu_ptr, 0x77, kBwBytes);
            std::atomic<bool> stop{false};
            std::atomic<uint64_t> cpu_bytes{0};
            std::atomic<uint64_t> cpu_sink{0};
            constexpr int kCpuT = 8;
            const size_t chunk = (kBwBytes / kCpuT) & ~size_t(255);
            const auto t0 = std::chrono::steady_clock::now();
            std::vector<std::thread> ts;
            for (int t = 0; t < kCpuT; ++t) {
                ts.emplace_back([&, t]() {
                    const uint8_t* base = static_cast<const uint8_t*>(cpu_ptr) + t * chunk;
                    while (!stop.load(std::memory_order_relaxed)) {
                        __m512i v0 = _mm512_setzero_si512(), v1 = _mm512_setzero_si512();
                        for (size_t off = 0; off < chunk; off += 128) {
                            v0 = _mm512_xor_si512(v0, _mm512_load_si512(base + off));
                            v1 = _mm512_xor_si512(v1, _mm512_load_si512(base + off + 64));
                        }
                        alignas(64) uint64_t tmp[8];
                        _mm512_store_si512(tmp, _mm512_xor_si512(v0, v1));
                        cpu_sink.fetch_xor(tmp[0], std::memory_order_relaxed);
                        cpu_bytes.fetch_add(chunk, std::memory_order_relaxed);
                    }
                });
            }
            // Let CPU spin up for 30ms, then measure GPU read over 15 dispatches while CPU reads
            std::this_thread::sleep_for(std::chrono::milliseconds(30));
            const auto g0 = std::chrono::steady_clock::now();
            uint64_t cb0 = cpu_bytes.load(std::memory_order_relaxed);
            double dt_gpu_med = time_dispatch(c, p_read, 4096, kVec4, 0, 15);
            uint64_t cb1 = cpu_bytes.load(std::memory_order_relaxed);
            double wall_g = std::chrono::duration<double>(std::chrono::steady_clock::now() - g0).count();
            stop.store(true, std::memory_order_relaxed);
            for (auto& th : ts) th.join();
            double gpu_gbps = (kBwBytes / dt_gpu_med) / 1e9;
            double cpu_gbps = static_cast<double>(cb1 - cb0) / wall_g / 1e9;
            std::printf("uma_simultaneous_cpu8+igpu  : igpu=%6.2f GB/s + cpu8=%6.2f GB/s => sum=%6.2f GB/s\n",
                        gpu_gbps, cpu_gbps, gpu_gbps + cpu_gbps);
            std::free(cpu_ptr);
        }
        free_buf(c, a);
    }

    // ---- 3. Compute Roofline (ALU FP32, FP16, INT8 dp4a, WMMA FP16, WMMA INT8) ----
    Buf cout = make_buf(c, 65536, mt_dev_vis);
    {
        constexpr uint32_t kGroups = 1024; // 1024 * 256 = 262,144 threads (21,845 threads/CU -> full occupancy)
        constexpr uint32_t kIters = 2048;
        const double total_ops = static_cast<double>(kGroups) * 256.0 * kIters * 256.0;

        Pipe p_fp32 = make_pipe(c, spv_dir + "/alu_fp32.spv", 1, true);
        bind_bufs(c, p_fp32, {&cout});
        double dt32 = time_dispatch(c, p_fp32, kGroups, kIters, 0, 5);
        std::printf("igpu_alu_fp32_fma           : %6.2f TFLOPS (%.2f ms)\n", total_ops / dt32 / 1e12, dt32 * 1e3);

        Pipe p_fp16 = make_pipe(c, spv_dir + "/alu_fp16.spv", 1, true);
        bind_bufs(c, p_fp16, {&cout});
        double dt16 = time_dispatch(c, p_fp16, kGroups, kIters, 0, 5);
        std::printf("igpu_alu_fp16_fma           : %6.2f TFLOPS (%.2f ms)\n", total_ops / dt16 / 1e12, dt16 * 1e3);

        Pipe p_dp4a = make_pipe(c, spv_dir + "/alu_int8_dp4a.spv", 1, true);
        bind_bufs(c, p_dp4a, {&cout});
        double dtdp = time_dispatch(c, p_dp4a, kGroups, kIters, 0, 5);
        std::printf("igpu_alu_int8_dp4a          : %6.2f TOPS   (%.2f ms)\n", total_ops / dtdp / 1e12, dtdp * 1e3);
    }

    if (c.has_coop_mat) {
        constexpr uint32_t kGroups = 4096; // 4096 wave32 subgroups
        constexpr uint32_t kIters = 1024;
        const double total_ops = static_cast<double>(kGroups) * kIters * 16.0 * 8192.0;

        Pipe p_wf16 = make_pipe(c, spv_dir + "/wmma_fp16.spv", 1, true);
        bind_bufs(c, p_wf16, {&cout});
        double dtw16 = time_dispatch(c, p_wf16, kGroups, kIters, 0, 5);
        std::printf("igpu_wmma_fp16_16x16x16     : %6.2f TFLOPS (%.2f ms)\n", total_ops / dtw16 / 1e12, dtw16 * 1e3);

        Pipe p_wi8 = make_pipe(c, spv_dir + "/wmma_int8.spv", 1, true);
        bind_bufs(c, p_wi8, {&cout});
        double dtwi8 = time_dispatch(c, p_wi8, kGroups, kIters, 0, 5);
        std::printf("igpu_wmma_int8_16x16x16     : %6.2f TOPS   (%.2f ms)\n", total_ops / dtwi8 / 1e12, dtwi8 * 1e3);
    }

    free_buf(c, cout);
    free_buf(c, sink);
    return 0;
}
