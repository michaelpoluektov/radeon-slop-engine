// src/q4lite/q4_tier.cu - GpuModel::load_experts: the routed experts split between a VRAM pool and pinned host memory (see q4_tier.hpp)
#include "q4_model.hpp"
#include "q4_tier.hpp"
#include "q4_halo.hpp"
#include "q4/mem_pool.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>

namespace strata::q4lite {

namespace {
constexpr size_t kAlign = 256;
constexpr size_t kStage = 64ull << 20;
inline uint64_t align_up(uint64_t n, uint64_t a = kAlign) { return (n + a - 1) / a * a; }
std::string cuda_err(cudaError_t e, const std::string& what) { return what + ": " + cudaGetErrorString(e); }
}  // namespace

#ifdef __linux__
// MemAvailable of /proc/meminfo in bytes (0 when it cannot be read)
static uint64_t q4_linux_mem_available_bytes() {
    uint64_t r = 0;
    if (FILE* f = std::fopen("/proc/meminfo", "r")) {
        char line[256];
        unsigned long long kb = 0;
        while (std::fgets(line, sizeof line, f))
            if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) break;
        std::fclose(f);
        r = kb * 1024ull;
    }
    return r;
}
#endif

uint64_t q4_free_device_bytes(int device, uint64_t* total_bytes, bool* integrated) {
    cudaSetDevice(device);
    int integ = 0;
    cudaDeviceGetAttribute(&integ, cudaDevAttrIntegrated, device);
    if (integrated) *integrated = integ != 0;
    if (global_pool().active()) {
        if (total_bytes) *total_bytes = global_pool().cap_bytes();
        return global_pool().remaining_bytes();
    }
    size_t fr = 0, tot = 0;
    cudaMemGetInfo(&fr, &tot);
    if (total_bytes) *total_bytes = tot;
#ifdef __linux__
    // unified memory: the page cache of the model file is reclaimable but cudaMemGetInfo counts it as used
    // STRATA_HALO_Q4 on a Strix Halo with a small BIOS carve-out: hipMemGetInfo is the carve-out only, so the expert pool is sized from it and the rest goes to zero-copy GTT
    // (load_experts, which checks that rest against MemAvailable and falls back to the stock pinned allocation); every other integrated card keeps the MemAvailable rule below.
    if (integ && !halo_q4_on(device)) {
        const uint64_t avail = q4_linux_mem_available_bytes();
        if (avail) {
            const uint64_t os = 6ull << 30;
            if (total_bytes) *total_bytes = std::max<uint64_t>(*total_bytes, avail);
            return avail > os ? avail - os : 0;
        }
    }
#endif
    return fr;
}

bool GpuModel::load_experts(const Q4File& f, const ExpertPlan& plan, std::string& err) {
    if (cudaSetDevice(device_) != cudaSuccess) { err = "cudaSetDevice failed"; return false; }
    const auto t0 = std::chrono::steady_clock::now();
    std::string d_err;
    if (!f.validate_directory(d_err)) { err = "expert directory: " + d_err; return false; }
    sxd_is_inv = f.reader().sxd_is_inv();
    if (!sxd_is_inv || !f.reader().is_section_2m_aligned(4)) {
        err = "Section 4 experts are not repacked g11opt (requires inv_sxd and 2 MiB alignment). "
              "Repack once with: python3 scripts/fetch_checkpoint.py --from-local <dir> --out-dir <dir> --pack compact-v3 --out-suffix g11opt --verify";
        return false;
    }
    has_2m_aligned_weights = true;
    constexpr size_t sec4_align = static_cast<size_t>(artifact::STRATA_ALIGN_2M);
    const size_t n = static_cast<size_t>(cfg.n_layers) * cfg.n_exp;
    experts.assign(n, ExpertDesc{});
    std::vector<uint64_t> file_off(n);   // offset inside Section 4
    uint64_t total = 0;
    for (int il = 0; il < cfg.n_layers; ++il)
        for (int eid = 0; eid < cfg.n_exp; ++eid) {
            const auto& en = f.expert(il, eid);
            ExpertDesc d;
            d.off = en.body_offset;
            d.gu_code = en.gu_code_id;
            d.dn_code = en.dn_code_id;
            d.dn_off = static_cast<int>(en.dn_offset);
            d.body_bytes = static_cast<int>(en.body_bytes);
            const size_t k = static_cast<size_t>(il) * cfg.n_exp + eid;
            experts[k] = d;
            file_off[k] = en.body_offset;
            total += en.body_bytes;
            min_code = std::min({min_code, d.gu_code, d.dn_code});
            has_code[d.gu_code & 15] = has_code[d.dn_code & 15] = true;
        }
    if (total != f.section_bytes(4)) { err = "expert bytes do not add up to Section 4"; return false; }

    // ---- which experts go to the card: the hottest ones that fit the budget
    // On UMA with StaticPool active, WeightsNonCoherent (vram) and HostControl (host) draw from the SAME hard pool cap:
    // splitting experts across both saves zero StaticPool bytes while demoting tail experts to slower coherent HostControl.
    // Keep 100% of experts in WeightsNonCoherent (unless plan.vram_frac >= 0 explicitly requests a split for testing),
    // or fail cleanly with OOM_POOL if all experts + descriptor tables exceed remaining_bytes().
    const bool use_pool = global_pool().active();
    uint64_t budget = plan.vram_frac >= 0.0
                          ? static_cast<uint64_t>(plan.vram_frac * static_cast<double>(total))
                          : (use_pool ? total : plan.vram_budget);
    if (budget > total) budget = total;
    std::vector<uint32_t> order = plan.order;
    if (order.size() != n) { order.resize(n); std::iota(order.begin(), order.end(), 0u); }
    expert_in_vram.assign(n, 0);
    uint64_t vram_bytes = 0;
    if (budget >= total) {
        std::fill(expert_in_vram.begin(), expert_in_vram.end(), 1);
        vram_bytes = total;
    } else {
        for (uint32_t k : order) {
            const uint64_t b = experts[k].body_bytes;
            if (vram_bytes + b > budget) break;
            expert_in_vram[k] = 1;
            vram_bytes += b;
        }
    }
    const uint64_t host_bytes = total - vram_bytes;

    // ---- pool and pinned block; placement in file order so that neighbouring slabs of one kind are contiguous in the pool
    std::vector<uint32_t> by_file(n);
    std::iota(by_file.begin(), by_file.end(), 0u);
    std::sort(by_file.begin(), by_file.end(), [&](uint32_t a, uint32_t b) { return file_off[a] < file_off[b]; });
    std::vector<uint64_t> pos(n);   // offset inside the pool (VRAM or host) the slab goes to
    {
        uint64_t pv = 0, ph = 0;
        for (uint32_t k : by_file) {
            if (expert_in_vram[k]) { pos[k] = pv; pv += experts[k].body_bytes; }
            else { pos[k] = ph; ph += experts[k].body_bytes; }
        }
    }
    cudaError_t e = cudaSuccess;
    uint8_t* h_dev = nullptr;   // the device-side address of the pinned block
    if (use_pool) {
        const uint64_t need_sec4 = vram_bytes ? align_up(vram_bytes) : 0;
        const uint64_t need_host = host_bytes ? align_up(host_bytes) : 0;
        const uint64_t need_tabs = align_up(static_cast<uint64_t>(n) * sizeof(ExpertDesc)) +
                                   align_up(static_cast<uint64_t>(n) * sizeof(void*));
        const uint64_t need_all = need_sec4 + need_host + need_tabs;
        const uint64_t rem = global_pool().remaining_bytes();
        if (need_all > rem) {
            err = "OOM_POOL: experts require " + std::to_string(need_all >> 20) +
                  " MiB (vram " + std::to_string(need_sec4 >> 20) + " + host " +
                  std::to_string(need_host >> 20) + " + tables), remaining " +
                  std::to_string(rem >> 20) + " MiB of cap " +
                  std::to_string(global_pool().cap_bytes() >> 20) + " MiB";
            return false;
        }
    }
    if (vram_bytes) {
        if (use_pool) {
            // Default device-only WeightsNonCoherent (non-coherent GTT on UMA) avoids the multi-second
            // synchronous THP compaction stall in madvise(MADV_POPULATE_WRITE) for 11.34 GiB Section 4.
            // STRATA_Q4_EXPERTS_USERPTR=1 restores legacy CPU-mapped USERPTR allocation for A/B checks.
            const char* eu = std::getenv("STRATA_Q4_EXPERTS_USERPTR");
            const bool want_host_map = (eu && eu[0] == '1');
            void* sh = nullptr;
            void* sd = global_pool().alloc(ArenaKind::WeightsNonCoherent, static_cast<size_t>(vram_bytes), sec4_align,
                                           "q4_experts", err, want_host_map ? &sh : nullptr);
            if (!sd) return false;
            sec4_ = static_cast<uint8_t*>(sd);
            sec4_host_ = want_host_map ? static_cast<uint8_t*>(sh) : nullptr;
            sec4_from_pool_ = true;
        } else {
            e = cudaMalloc(reinterpret_cast<void**>(&sec4_), static_cast<size_t>(vram_bytes));
            if (e != cudaSuccess) { err = cuda_err(e, "cudaMalloc (expert pool, " + std::to_string(vram_bytes >> 20) + " MiB)"); return false; }
            sec4_host_ = nullptr;
            sec4_from_pool_ = false;
        }
    }
    if (host_bytes) {
        void* hp = nullptr;
        if (use_pool) {
            hp = global_pool().alloc(ArenaKind::HostControl, static_cast<size_t>(host_bytes), kAlign,
                                     "q4_experts_host", err);
            if (!hp) return false;
            h_sec4_ = static_cast<uint8_t*>(hp);
            h_sec4_from_pool_ = true;
            void* dp = nullptr;
            e = cudaHostGetDevicePointer(&dp, hp, 0);
            if (e != cudaSuccess) { err = cuda_err(e, "cudaHostGetDevicePointer"); return false; }
            h_dev = static_cast<uint8_t*>(dp);
        } else {
#if defined(STRATA_USE_HIP)
            // STRATA_HALO_Q4 (Strix Halo): the experts that do not fit the carve-out go to zero-copy coherent host memory (GTT).  That memory is the machine's RAM: on Linux the request is
            // checked against MemAvailable first (6 GiB stay free for the system; hipMemGetInfo said nothing about it), and a start never ends here: when the zero-copy allocation is
            // refused by the check or by the driver, the stock pinned allocation (cudaHostAlloc) is tried, which is what the switch off does.
            bool zc = halo_q4_on(device_);
#ifdef __linux__
            if (zc) {
                const uint64_t avail = q4_linux_mem_available_bytes();
                if (avail != 0 && host_bytes + (6ull << 30) > avail) {
                    std::fprintf(stderr, "strata-q4-lite: STRATA_HALO_Q4: %llu MiB of experts for host memory but MemAvailable is %llu MiB (6 GiB stay free): no zero-copy GTT allocation, the stock pinned allocation is used\n",
                                 static_cast<unsigned long long>(host_bytes >> 20), static_cast<unsigned long long>(avail >> 20));
                    zc = false;
                }
            }
#endif
            e = cudaErrorMemoryAllocation;   // "not allocated yet" for the fallback below
            if (zc) {
                unsigned int flags = hipHostMallocPortable | hipHostMallocMapped;
#ifdef hipHostMallocCoherent
                flags |= hipHostMallocCoherent;
#endif
                e = hipHostMalloc(&hp, static_cast<size_t>(host_bytes), flags);
                if (e != cudaSuccess) {
                    std::fprintf(stderr, "strata-q4-lite: STRATA_HALO_Q4: zero-copy host allocation of %llu MiB failed (%s): the stock pinned allocation is used\n",
                                 static_cast<unsigned long long>(host_bytes >> 20), cudaGetErrorString(e));
                    (void) cudaGetLastError();
                    hp = nullptr;
                }
            }
            if (e != cudaSuccess) e = cudaHostAlloc(&hp, static_cast<size_t>(host_bytes), cudaHostAllocPortable | cudaHostAllocMapped);
#else
            e = cudaHostAlloc(&hp, static_cast<size_t>(host_bytes), cudaHostAllocPortable | cudaHostAllocMapped);
#endif
            if (e != cudaSuccess) { err = cuda_err(e, "cudaHostAlloc (pinned experts, " + std::to_string(host_bytes >> 20) + " MiB)"); return false; }
            h_sec4_ = static_cast<uint8_t*>(hp);
            h_sec4_from_pool_ = false;
            void* dp = nullptr;
            e = cudaHostGetDevicePointer(&dp, hp, 0);
            if (e != cudaSuccess) { err = cuda_err(e, "cudaHostGetDevicePointer"); return false; }
            h_dev = static_cast<uint8_t*>(dp);
        }
    }

    // ---- read Section 4 in file order: directly into mapped WeightsNonCoherent (zero H2D bounce), or through a 64 MiB double-buffered staging window
    const uint64_t base = f.section_offset(4);
    const uint64_t prog_step = 128ull << 20;   // smooth ~40-50 ms progress ticks across 11.34 GiB Section 4
    uint64_t loaded_exp = 0, last_reported = 0;
    auto tick_progress = [&](uint64_t added) {
        if (!plan.on_progress) return;
        loaded_exp += added;
        if (loaded_exp - last_reported >= prog_step || loaded_exp >= total) {
            last_reported = loaded_exp;
            plan.on_progress(std::min(loaded_exp, total));
        }
    };
    bool ok = true;
    if (host_bytes == 0 && sec4_host_ != nullptr) {
        size_t i = 0;
        while (i < n && ok) {
            const uint64_t w0 = file_off[by_file[i]];
            const uint64_t p0 = pos[by_file[i]];
            size_t j = i;
            uint64_t w1 = w0, p1 = p0;
            while (j < n && file_off[by_file[j]] == w1 && pos[by_file[j]] == p1 &&
                   w1 + experts[by_file[j]].body_bytes - w0 <= kStage) {
                const uint64_t b = experts[by_file[j]].body_bytes;
                w1 += b;
                p1 += b;
                ++j;
            }
            if (j == i) {
                const uint64_t b = experts[by_file[i]].body_bytes;
                if (!f.reader().read_at(base + w0, sec4_host_ + p0, static_cast<size_t>(b), err)) { ok = false; break; }
                tick_progress(b);
                ++i;
                continue;
            }
            if (!f.reader().read_at(base + w0, sec4_host_ + p0, static_cast<size_t>(w1 - w0), err)) { ok = false; break; }
            tick_progress(w1 - w0);
            i = j;
        }
    } else {
        void* st = nullptr;
        bool stage_from_pool = false;
        size_t stage_bytes = kStage;
        if (use_pool) {
            const uint64_t rem = global_pool().remaining_bytes();
            if (rem < stage_bytes) {
                stage_bytes = static_cast<size_t>(rem & ~uint64_t(4095));
                if (stage_bytes < (4ull << 20)) stage_bytes = kStage;
            }
            st = global_pool().alloc(ArenaKind::HostControl, stage_bytes, 4096, "q4_exp_stage", err);
            if (!st) return false;
            stage_from_pool = true;
        } else {
            e = cudaMallocHost(&st, stage_bytes);
            if (e != cudaSuccess) { err = cuda_err(e, "cudaMallocHost (stage)"); return false; }
        }
        uint8_t* stage = static_cast<uint8_t*>(st);
        const bool want_async = (!sec4_host_ && vram_bytes > 0 && stage_bytes >= (8ull << 20));
        cudaEvent_t ev[2] = {nullptr, nullptr};
        bool ev_armed[2] = {false, false};
        if (want_async) {
            if (cudaEventCreateWithFlags(&ev[0], cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&ev[1], cudaEventDisableTiming) != cudaSuccess) {
                if (ev[0]) (void) cudaEventDestroy(ev[0]);
                if (ev[1]) (void) cudaEventDestroy(ev[1]);
                ev[0] = ev[1] = nullptr;
            }
        }
        const bool use_async = want_async && ev[0] != nullptr && ev[1] != nullptr;
        const size_t half_bytes = (stage_bytes / 2) & ~size_t(4095);
        uint8_t* bufs[2] = {stage, use_async ? (stage + half_bytes) : stage};
        const size_t win_cap = use_async ? half_bytes : stage_bytes;
        int cur = 0;
        size_t i = 0;
        while (i < n && ok) {
            if (use_async && ev_armed[cur]) {
                e = cudaEventSynchronize(ev[cur]);
                if (e != cudaSuccess) { err = cuda_err(e, "cudaEventSynchronize (experts)"); ok = false; break; }
                ev_armed[cur] = false;
            }
            uint8_t* cur_buf = use_async ? bufs[cur] : stage;
            const uint64_t w0 = file_off[by_file[i]];
            size_t j = i;
            uint64_t w1 = w0;
            while (j < n && file_off[by_file[j]] == w1 && w1 + experts[by_file[j]].body_bytes - w0 <= win_cap) {
                w1 += experts[by_file[j]].body_bytes;
                ++j;
            }
            bool full_stage_fallback = false;
            if (j == i && use_async && experts[by_file[i]].body_bytes <= stage_bytes) {
                // Single slab larger than half_bytes but <= stage_bytes: drain both halves and use full stage.
                e = cudaStreamSynchronize(nullptr);
                if (e != cudaSuccess) { err = cuda_err(e, "cudaStreamSynchronize (experts)"); ok = false; break; }
                ev_armed[0] = ev_armed[1] = false;
                cur_buf = stage;
                w1 = w0 + experts[by_file[i]].body_bytes;
                j = i + 1;
                full_stage_fallback = true;
            }
            if (j == i) { err = "slab larger than the staging window"; ok = false; break; }
            if (!f.reader().read_at(base + w0, cur_buf, static_cast<size_t>(w1 - w0), err)) { ok = false; break; }
            // consecutive VRAM slabs of the window are one contiguous copy
            bool issued_async = false;
            size_t a = i;
            while (a < j) {
                const uint32_t k = by_file[a];
                if (expert_in_vram[k]) {
                    size_t b = a + 1;
                    uint64_t len = experts[k].body_bytes;
                    while (b < j && expert_in_vram[by_file[b]]) { len += experts[by_file[b]].body_bytes; ++b; }
                    if (sec4_host_) {
                        std::memcpy(sec4_host_ + pos[k], cur_buf + (file_off[k] - w0), static_cast<size_t>(len));
                    } else if (use_async && !full_stage_fallback) {
                        e = cudaMemcpyAsync(sec4_ + pos[k], cur_buf + (file_off[k] - w0), static_cast<size_t>(len),
                                            cudaMemcpyHostToDevice, nullptr);
                        if (e != cudaSuccess) { err = cuda_err(e, "cudaMemcpyAsync H2D (experts)"); ok = false; break; }
                        issued_async = true;
                    } else {
                        e = cudaMemcpy(sec4_ + pos[k], cur_buf + (file_off[k] - w0), static_cast<size_t>(len),
                                       cudaMemcpyHostToDevice);
                        if (e != cudaSuccess) { err = cuda_err(e, "cudaMemcpy H2D (experts)"); ok = false; break; }
                    }
                    a = b;
                } else {
                    std::memcpy(h_sec4_ + pos[k], cur_buf + (file_off[k] - w0), experts[k].body_bytes);
                    ++a;
                }
            }
            if (!ok) break;
            if (use_async && issued_async) {
                e = cudaEventRecord(ev[cur], nullptr);
                if (e != cudaSuccess) { err = cuda_err(e, "cudaEventRecord (experts)"); ok = false; break; }
                ev_armed[cur] = true;
                cur ^= 1;
            }
            tick_progress(w1 - w0);
            i = j;
        }
        if (use_async) {
            const cudaError_t se = cudaStreamSynchronize(nullptr);
            if (ok && se != cudaSuccess) { err = cuda_err(se, "cudaStreamSynchronize (experts)"); ok = false; }
            (void) cudaEventDestroy(ev[0]);
            (void) cudaEventDestroy(ev[1]);
        }
        if (stage_from_pool) {
            if (global_pool().active()) global_pool().free_slice(ArenaKind::HostControl, st);
        } else {
            cudaFreeHost(st);
        }
    }
    if (!ok) return false;

    // ---- tables
    std::vector<const uint8_t*> slabs(n);
    for (size_t k = 0; k < n; ++k) {
        slabs[k] = expert_in_vram[k] ? sec4_ + pos[k] : h_dev + pos[k];
    }
    if (use_pool) {
        void* de = global_pool().alloc(ArenaKind::DeviceMutable, n * sizeof(ExpertDesc), kAlign, "q4_expert_desc", err);
        if (!de) return false;
        d_experts = static_cast<ExpertDesc*>(de);
        d_experts_from_pool_ = true;
        e = cudaMemcpy(d_experts, experts.data(), n * sizeof(ExpertDesc), cudaMemcpyHostToDevice);
        if (e != cudaSuccess) { err = cuda_err(e, "expert tables"); return false; }
        void* st_tab = global_pool().alloc(ArenaKind::DeviceMutable, n * sizeof(void*), kAlign, "q4_slab_tab", err);
        if (!st_tab) return false;
        slab_tab_ = static_cast<const uint8_t**>(st_tab);
        slab_tab_from_pool_ = true;
        e = cudaMemcpy(slab_tab_, slabs.data(), n * sizeof(void*), cudaMemcpyHostToDevice);
        if (e != cudaSuccess) { err = cuda_err(e, "expert tables"); return false; }
    } else {
        e = cudaMalloc(reinterpret_cast<void**>(&d_experts), n * sizeof(ExpertDesc));
        if (e == cudaSuccess) e = cudaMemcpy(d_experts, experts.data(), n * sizeof(ExpertDesc), cudaMemcpyHostToDevice);
        if (e == cudaSuccess) e = cudaMalloc(reinterpret_cast<void**>(&slab_tab_), n * sizeof(void*));
        if (e == cudaSuccess) e = cudaMemcpy(slab_tab_, slabs.data(), n * sizeof(void*), cudaMemcpyHostToDevice);
        if (e != cudaSuccess) { err = cuda_err(e, "expert tables"); return false; }
    }
    d_slab_ptrs = slab_tab_;
    d_sec4 = sec4_ ? sec4_ : h_dev;   // kernels address slabs through slab_ptrs; this only has to be non-null
    expert_bytes = total;
    expert_vram_bytes = vram_bytes;
    expert_host_bytes = host_bytes;
    experts_vram = static_cast<int>(std::count(expert_in_vram.begin(), expert_in_vram.end(), 1));
    experts_host = static_cast<int>(n) - experts_vram;
    cudaDeviceSynchronize();
    load_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

}  // namespace strata::q4lite

#if defined(STRATA_USE_HIP) && defined(_WIN32)
// the HIP shim routes cudaMemGetInfo through the main engine's WDDM-budget helper (src/core/device.cu); this standalone engine uses the runtime's own numbers (as src/ling32 does)
namespace strata::hip_compat {
hipError_t mem_get_info(size_t* free_bytes, size_t* total_bytes) { return hipMemGetInfo(free_bytes, total_bytes); }
}  // namespace strata::hip_compat
#endif
