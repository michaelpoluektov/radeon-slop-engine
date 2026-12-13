// src/q4lite/q4_radix_arena.hpp - STRATA_HALO_Q4 (Strix Halo gfx1151):
//   #7884-Safe Internal-Freelist 64-Token Copy-on-Write Radix Paged KV Arena.
//
//   Why: On integrated GPUs (Strix Halo), Q4Mixers::init sets el_mode = 0 and eagerly cudaMallocs S * max_ctx dense KV
//   upfront (94.6 GiB at C32x256K int8, 189.1 GiB at C64x256K int8 -> immediate OOM!).  Meanwhile ROCm WDDM VM unmap
//   (#7884) faults if hipMemUnmap/hipMemMap cycles chunks.
//
//   Design:
//     - Allocates ONE shared physical KV pool per attention layer ONCE via plain cudaMalloc (ZERO hipMemUnmap calls!).
//     - Divides each layer's pool into `max_macro_pages` physical macro-pages of 64 tokens (= 16 contiguous 4-token QSA
//       pages, matching page_table[cell / 4] natively across ALL existing QSA KV append / decode / prompt-attn kernels!).
//     - All attention layers of slot k share the same logical->physical macro-page map, so slot k owns ONE page_table.
//     - Demand-paged growth (ensure_slot_cells) grabs free 64-token pages from an internal O(1) freelist; release_slot
//       decrements ref_counts and returns freed pages to the internal freelist (zero GPU unmaps, zero memory leak!).
//     - 64-bit FNV-1a radix cache deduplicates identical 64-token prompt prefixes across concurrent C32/C64 slots (CoW).
//     - In FAST mode (EXACT unset), automatically steps KV format down (fp16 -> int8 -> q4_0) when S * max_ctx > 10M
//       tokens or upfront KV exceeds free UMA budget so C32/C64 x 128K/256K never OOMs.
#pragma once

#include "q4_attn.hpp"
#include "q4_halo.hpp"
#include "q4/mem_pool.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

#define Q4_RADIX_HAS_BUDGET_HELPERS 1

namespace strata::q4lite {

class StrixRadixPagedArena {
public:
    static constexpr uint32_t kTokensPerPage = 64;     // 16 contiguous 4-token QSA pages
    static constexpr uint32_t kQsaPagesPerMacro = 16;  // kTokensPerPage / 4

    struct PageEntry {
        uint32_t ref_count = 0;
        uint64_t prefix_hash = 0;
    };

    ~StrixRadixPagedArena() { destroy(); }

    // Compute a safe KV arena budget when Q4Engine::init() runs BEFORE GpuModel::load_experts()
    // inside a fixed StaticPool (prevents large --max-ctx from starving 18-21 GiB custom-pack experts).
    static uint64_t compute_kv_budget_bytes(uint64_t pool_rem_bytes, uint64_t future_experts_bytes,
                                            uint64_t future_reserve_bytes) {
        const uint64_t need_after = future_experts_bytes + future_reserve_bytes;
        return pool_rem_bytes > need_after ? (pool_rem_bytes - need_after) : 0;
    }

    // Choose KV format when STRATA_HALO_Q4 fast mode is active and S * max_ctx would exceed UMA memory.
    // Exact mode (EXACT=1) and switch-off NEVER alter the requested kv_format.
    static int pick_kv_format_for_budget(const AttnShape& as, int n_attn, int S, int max_ctx, int req_fmt, int dev) {
        if (!halo_q4_fast(dev) || !halo_q4_env_sub("STRATA_HALO_Q4_KV_AUTO", true) || S < 2) return req_fmt;
        uint64_t budget = 0;
        if (global_pool().active()) {
            const uint64_t rem = global_pool().remaining_bytes();
            const uint64_t keep = std::min<uint64_t>(2ull << 30, rem / 4);
            budget = rem > keep ? (rem - keep) : (rem * 3 / 4);
        } else {
            size_t fr = 0, tot = 0;
            if (cudaMemGetInfo(&fr, &tot) != cudaSuccess) { (void) cudaGetLastError(); return req_fmt; }
            const uint64_t headroom = std::max<uint64_t>(8ull << 30, tot / 6);
            budget = fr > headroom ? fr - headroom : (fr * 3 / 4);
        }
        const uint64_t total_tok = static_cast<uint64_t>(S) * static_cast<uint64_t>(max_ctx);
        auto bytes_per_tok = [&](int fmt) -> uint64_t {
            const uint64_t nkv = as.nkv, hd = as.hd;
            uint64_t per_layer = 0;
            if (fmt == kKvFp16) per_layer = 2 * nkv * hd * 2;
            else if (fmt == kKvInt8 || fmt == kKvFp8) per_layer = 2 * nkv * hd + 2 * nkv * (hd / 64) * 2;
            else if (fmt == kKvK8V4) per_layer = nkv * hd + nkv * (hd / 64) * 2 + nkv * (hd / 32) * 18;
            else per_layer = 2 * nkv * (hd / 32) * 18;   // q4_0
            return per_layer * static_cast<uint64_t>(n_attn);
        };
        const uint64_t need_req = total_tok * bytes_per_tok(req_fmt);
        if (need_req <= budget && total_tok <= 10000000ull) return req_fmt;
        // Step down fp16 -> int8 -> q4_0 until it fits budget (never step UP in precision!)
        int chosen = req_fmt;
        if (chosen == kKvFp16 && total_tok * bytes_per_tok(kKvFp16) > budget) chosen = kKvInt8;
        if ((chosen == kKvInt8 || chosen == kKvFp8 || chosen == kKvK8V4) &&
            (total_tok > 10000000ull || total_tok * bytes_per_tok(chosen) > budget)) {
            chosen = kKvQ4;
        }
        if (chosen != req_fmt) {
            std::fprintf(stderr, "q4lite halo radix: stepping KV format %s -> %s for %d slots x %d ctx (%.2f GiB budget)\n",
                         attn_kv_format_name(req_fmt), attn_kv_format_name(chosen), S, max_ctx, budget / 1073741824.0);
        }
        return chosen;
    }

    static uint64_t read_linux_mem_available() {
#ifdef __linux__
        if (FILE* f = std::fopen("/proc/meminfo", "r")) {
            char line[256];
            unsigned long long kb = 0;
            while (std::fgets(line, sizeof line, f)) {
                if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) break;
            }
            std::fclose(f);
            return kb * 1024ull;
        }
#endif
        return 0;
    }

    bool init(const AttnShape& as, int n_attn, int n_slots, int max_ctx, int kv_fmt, uint64_t non_kv_bytes,
              std::string& err, uint64_t kv_budget_bytes = 0, int device = 0) {
        destroy();
        as_ = as;
        n_attn_ = n_attn;
        n_slots_ = n_slots;
        max_ctx_ = (max_ctx + 63) / 64 * 64;
        kv_fmt_ = kv_fmt;
        n_pools_per_layer_ = attn_kv_pool_specs(as_, max_ctx_, specs_);

        // Total bytes per 64-token macro-page across ALL attention layers
        uint64_t macro_bytes_all = 0;
        for (int j = 0; j < n_pools_per_layer_; ++j) {
            macro_bytes_all += specs_[j].per_cell * kTokensPerPage * static_cast<uint64_t>(n_attn_);
        }
        // Compute max physical macro-pages cleanly from kv_budget_bytes / StaticPool / free UMA memory
        auto al256 = [](size_t x) { return (x + 255) & ~size_t(255); };
        const size_t pt_entries_per_slot = static_cast<size_t>(max_ctx_) / 4;
        const uint64_t pt_bytes = al256(static_cast<size_t>(n_slots_) * pt_entries_per_slot * sizeof(int32_t));
        const uint64_t align_overhead = static_cast<uint64_t>(n_attn_) * static_cast<uint64_t>(n_pools_per_layer_) * 256ull;

        uint64_t avail = 0;
        if (kv_budget_bytes > 0) {
            avail = kv_budget_bytes;
        } else {
            const int env_mib = halo_q4_env_sub_int("Q4_KV_BUDGET_MIB", 0);
            if (env_mib > 0) {
                avail = static_cast<uint64_t>(env_mib) << 20;
            } else if (global_pool().active()) {
                const uint64_t rem = global_pool().remaining_bytes();
                const uint64_t keep = std::min<uint64_t>(2ull << 30, rem / 4);
                avail = (rem > non_kv_bytes + keep) ? (rem - non_kv_bytes - keep)
                                                    : (rem > non_kv_bytes ? (rem - non_kv_bytes) * 3 / 4 : 0);
            } else {
                size_t fr = 0, tot = 0;
                if (cudaMemGetInfo(&fr, &tot) != cudaSuccess) {
                    (void) cudaGetLastError();
                    err = "StrixRadixPagedArena: cudaMemGetInfo failed";
                    return false;
                }
                int integ = 0;
                cudaDeviceGetAttribute(&integ, cudaDevAttrIntegrated, device);
                (void) cudaGetLastError();
                uint64_t mem_free = fr;
                if (integ) {
                    const uint64_t linux_avail = read_linux_mem_available();
                    if (linux_avail > 0) {
                        const uint64_t os_keep = 4ull << 30;
                        const uint64_t uma_avail = linux_avail > os_keep ? (linux_avail - os_keep) : (linux_avail / 2);
                        mem_free = std::max(mem_free, uma_avail);
                    }
                }
                const uint64_t keep = integ ? (2ull << 30) : std::max<uint64_t>(4ull << 30, tot / 10);
                avail = (mem_free > non_kv_bytes + keep)
                            ? (mem_free - non_kv_bytes - keep)
                            : (mem_free > non_kv_bytes ? (mem_free - non_kv_bytes) * 3 / 4 : 0);
            }
        }
        if (global_pool().active()) {
            const uint64_t rem = global_pool().remaining_bytes();
            const uint64_t pool_cap = rem > non_kv_bytes ? (rem - non_kv_bytes) : 0;
            if (avail > pool_cap) avail = pool_cap;
        }
        const uint64_t fixed_overhead = pt_bytes + align_overhead;
        const uint64_t page_avail = avail > fixed_overhead ? (avail - fixed_overhead) : 0;
        const uint64_t max_logical_mp = static_cast<uint64_t>(n_slots_) * (static_cast<uint64_t>(max_ctx_) / kTokensPerPage);
        uint64_t phys_mp = macro_bytes_all > 0 ? (page_avail / macro_bytes_all) : 0;
        const int env_cap1 = halo_q4_env_sub_int("Q4_KV_MAX_PAGES", 0);
        const int env_cap2 = halo_q4_env_sub_int("STRATA_HALO_Q4_RADIX_MAX_MP", 0);
        const uint64_t cap_mp = env_cap1 > 0 ? static_cast<uint64_t>(env_cap1)
                                             : (env_cap2 > 0 ? static_cast<uint64_t>(env_cap2) : 0);
        if (cap_mp > 0 && phys_mp > cap_mp) phys_mp = cap_mp;
        phys_mp = std::min(max_logical_mp, phys_mp);
        const uint64_t min_mp = 1;
        if (phys_mp < min_mp) {
            err = "StrixRadixPagedArena: insufficient UMA memory for paged KV pool";
            return false;
        }
        max_macro_pages_ = static_cast<uint32_t>(phys_mp);
        max_qsa_pages_ = max_macro_pages_ * kQsaPagesPerMacro;

        size_t total_bytes = 0;
        for (int a = 0; a < n_attn_; ++a) {
            for (int j = 0; j < n_pools_per_layer_; ++j) {
                total_bytes += al256(static_cast<size_t>(specs_[j].per_cell) * max_macro_pages_ * kTokensPerPage);
            }
        }
        total_bytes += pt_bytes;

        if (global_pool().active()) {
            base_ = global_pool().alloc(ArenaKind::KvPages, total_bytes, 256, "kv_paged_arena", err);
            if (!base_) return false;
            base_from_pool_ = true;
        } else {
            cudaError_t ce = cudaMalloc(&base_, total_bytes);
            if (ce != cudaSuccess) {
                max_macro_pages_ = std::max<uint32_t>(static_cast<uint32_t>(min_mp), max_macro_pages_ * 4 / 5);
                max_qsa_pages_ = max_macro_pages_ * kQsaPagesPerMacro;
                total_bytes = 0;
                for (int a = 0; a < n_attn_; ++a)
                    for (int j = 0; j < n_pools_per_layer_; ++j)
                        total_bytes += al256(static_cast<size_t>(specs_[j].per_cell) * max_macro_pages_ * kTokensPerPage);
                total_bytes += al256(static_cast<size_t>(n_slots_) * pt_entries_per_slot * sizeof(int32_t));
                ce = cudaMalloc(&base_, total_bytes);
                if (ce != cudaSuccess) {
                    err = std::string("StrixRadixPagedArena: cudaMalloc failed: ") + cudaGetErrorString(ce);
                    return false;
                }
            }
            base_from_pool_ = false;
        }
        pool_bytes_ = total_bytes;

        uint8_t* p = static_cast<uint8_t*>(base_);
        layer_pools_.assign(static_cast<size_t>(n_attn_) * 4, nullptr);
        for (int a = 0; a < n_attn_; ++a) {
            for (int j = 0; j < n_pools_per_layer_; ++j) {
                layer_pools_[static_cast<size_t>(a) * 4 + j] = p;
                p += al256(static_cast<size_t>(specs_[j].per_cell) * max_macro_pages_ * kTokensPerPage);
            }
        }
        pt_dev_base_ = reinterpret_cast<int32_t*>(p);
        pt_stride_ = pt_entries_per_slot;
        cudaMemset(pt_dev_base_, 0xFF, static_cast<size_t>(n_slots_) * pt_stride_ * sizeof(int32_t));   // all -1 (unmapped)

        pages_.assign(max_macro_pages_, {});
        free_list_.clear();
        free_list_.reserve(max_macro_pages_);
        for (uint32_t i = 0; i < max_macro_pages_; ++i) free_list_.push_back(max_macro_pages_ - 1 - i);
        slot_pages_.assign(static_cast<size_t>(n_slots_), {});
        const size_t mp_per_slot = static_cast<size_t>(max_ctx_) / kTokensPerPage;
        for (auto& sp : slot_pages_) sp.reserve(mp_per_slot);
        pt_stage_.assign(pt_stride_, -1);
        radix_cache_.clear();
        sync_pool_kv_counts();

        std::fprintf(stderr,
                     "q4lite paged KV arena ready: %.2f GiB (%u x 64-tok pages = %llu physical tokens, "
                     "%d slots x %d ctx, fmt=%s, 0 hipMemUnmap)\n",
                     pool_bytes_ / 1073741824.0, max_macro_pages_,
                     static_cast<unsigned long long>(max_macro_pages_) * kTokensPerPage,
                     n_slots_, max_ctx_, attn_kv_format_name(kv_fmt_));
        return true;
    }

    void destroy() {
        if (base_) {
            cudaDeviceSynchronize();
            if (base_from_pool_) {
                if (global_pool().active()) global_pool().free_slice(ArenaKind::KvPages, base_);
            } else {
                cudaFree(base_);
            }
            base_ = nullptr;
        }
        base_from_pool_ = false;
        if (global_pool().active()) global_pool().set_kv_page_counts(0, 0);
        pool_bytes_ = 0;
        max_macro_pages_ = 0;
        max_qsa_pages_ = 0;
        layer_pools_.clear();
        pages_.clear();
        free_list_.clear();
        slot_pages_.clear();
        pt_stage_.clear();
        radix_cache_.clear();
        pt_dev_base_ = nullptr;
    }

    bool active() const { return base_ != nullptr; }
    uint64_t pool_bytes() const { return pool_bytes_; }
    uint32_t max_macro_pages() const { return max_macro_pages_; }
    uint32_t free_macro_pages() const { return static_cast<uint32_t>(free_list_.size()); }
    uint32_t max_pages() const { return max_macro_pages_; }
    uint32_t free_pages() const { return static_cast<uint32_t>(free_list_.size()); }
    uint32_t used_pages() const { return max_macro_pages_ - static_cast<uint32_t>(free_list_.size()); }
    uint32_t slot_pages(int slot) const {
        if (!active() || slot < 0 || slot >= n_slots_) return 0;
        return static_cast<uint32_t>(slot_pages_[static_cast<size_t>(slot)].size());
    }
    const std::vector<uint32_t>& page_table_host(int slot) const {
        static const std::vector<uint32_t> kEmpty;
        if (!active() || slot < 0 || slot >= n_slots_) return kEmpty;
        return slot_pages_[static_cast<size_t>(slot)];
    }
    int kv_fmt() const { return kv_fmt_; }
    int n_attn() const { return n_attn_; }
    int max_ctx() const { return max_ctx_; }
    int n_pools_per_layer() const { return n_pools_per_layer_; }
    const KvPoolSpec& pool_spec(int j) const { return specs_[j]; }
    uint8_t* const* layer_pools(int attn_idx) const { return layer_pools_.data() + static_cast<size_t>(attn_idx) * 4; }
    int32_t* slot_page_table(int slot) const { return pt_dev_base_ + static_cast<size_t>(slot) * pt_stride_; }

    // Ensure slot has physical macro-pages mapped for [0, cells). Zero dynamic allocations in steady state.
    bool ensure_slot_cells(int slot, int cells, cudaStream_t stream, std::string& err) {
        if (!active() || slot < 0 || slot >= n_slots_) return true;
        const uint32_t need_mp = static_cast<uint32_t>((std::max(cells, 0) + static_cast<int>(kTokensPerPage) - 1) / static_cast<int>(kTokensPerPage));
        auto& sp = slot_pages_[static_cast<size_t>(slot)];
        if (need_mp <= sp.size()) return true;
        if (static_cast<size_t>(need_mp) * kQsaPagesPerMacro > pt_stride_) {
            err = "OOM_KV_PAGES pos=" + std::to_string(cells) + " exceeds max_ctx=" + std::to_string(max_ctx_);
            return false;
        }
        const uint32_t old_mp = static_cast<uint32_t>(sp.size());
        const uint32_t delta = need_mp - old_mp;
        if (delta > free_list_.size()) {
            err = "OOM_KV_PAGES need=" + std::to_string(delta) + " free=" + std::to_string(free_list_.size()) +
                  " max=" + std::to_string(max_macro_pages_);
            return false;
        }
        const size_t patch_n = static_cast<size_t>(delta) * kQsaPagesPerMacro;
        for (uint32_t i = 0; i < delta; ++i) {
            const uint32_t pid = free_list_.back();
            free_list_.pop_back();
            pages_[pid].ref_count = 1;
            pages_[pid].prefix_hash = 0;
            sp.push_back(pid);
            const int32_t base_qsa = static_cast<int32_t>(pid * kQsaPagesPerMacro);
            for (uint32_t j = 0; j < kQsaPagesPerMacro; ++j) {
                pt_stage_[static_cast<size_t>(i) * kQsaPagesPerMacro + j] = base_qsa + static_cast<int32_t>(j);
            }
        }
        cudaError_t ce = cudaMemcpyAsync(slot_page_table(slot) + static_cast<size_t>(old_mp) * kQsaPagesPerMacro,
                                         pt_stage_.data(), patch_n * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
        if (ce == cudaSuccess) ce = cudaStreamSynchronize(stream);
        if (ce != cudaSuccess) {
            err = std::string("StrixRadixPagedArena: page_table H2D failed: ") + cudaGetErrorString(ce);
            return false;
        }
        sync_pool_kv_counts();
        return true;
    }

    // Ensure slot has private writable macro-pages covering writes to cells [pos0, pos0 + n).
    // Performs upfront atomic OOM check so either all needed pages + CoW copies succeed or zero pages are mutated.
    bool ensure_slot_writable_range(int slot, int pos0, int n, cudaStream_t stream, std::string& err) {
        if (!active() || slot < 0 || slot >= n_slots_ || n <= 0) return true;
        if (pos0 < 0) { err = "StrixRadixPagedArena: negative pos0"; return false; }
        const int end_cells = pos0 + n;
        const uint32_t need_mp = static_cast<uint32_t>((end_cells + static_cast<int>(kTokensPerPage) - 1) / static_cast<int>(kTokensPerPage));
        if (static_cast<size_t>(need_mp) * kQsaPagesPerMacro > pt_stride_) {
            err = "OOM_KV_PAGES pos=" + std::to_string(end_cells) + " exceeds max_ctx=" + std::to_string(max_ctx_);
            return false;
        }
        const auto& sp = slot_pages_[static_cast<size_t>(slot)];
        const uint32_t delta_new = need_mp > sp.size() ? (need_mp - static_cast<uint32_t>(sp.size())) : 0;
        const uint32_t mp_lo = static_cast<uint32_t>(pos0) / kTokensPerPage;
        const uint32_t mp_hi = static_cast<uint32_t>(end_cells - 1) / kTokensPerPage;
        uint32_t delta_cow = 0;
        for (uint32_t mp = mp_lo; mp <= mp_hi && mp < sp.size(); ++mp) {
            if (pages_[sp[mp]].ref_count > 1) ++delta_cow;
        }
        const uint32_t total_need = delta_new + delta_cow;
        if (total_need > free_list_.size()) {
            err = "OOM_KV_PAGES need=" + std::to_string(total_need) + " free=" + std::to_string(free_list_.size()) +
                  " max=" + std::to_string(max_macro_pages_);
            return false;
        }
        if (delta_new > 0 && !ensure_slot_cells(slot, end_cells, stream, err)) return false;
        for (uint32_t mp = mp_lo; mp <= mp_hi && mp < slot_pages_[static_cast<size_t>(slot)].size(); ++mp) {
            if (!ensure_writable_page(slot, mp, stream, err)) return false;
        }
        return true;
    }

    // Atomically allocate exactly `n_pages` fresh physical macro-pages for `slot` (used by KV_LOAD).
    // Fails cleanly with OOM_KV_PAGES without mutating `slot` if free + reclaimable < n_pages.
    bool alloc_slot_pages(int slot, uint32_t n_pages, cudaStream_t stream, std::string& err) {
        if (!active() || slot < 0 || slot >= n_slots_) {
            err = "StrixRadixPagedArena: invalid slot";
            return false;
        }
        if (static_cast<size_t>(n_pages) * kQsaPagesPerMacro > pt_stride_) {
            err = "OOM_KV_PAGES pages=" + std::to_string(n_pages) + " exceeds max_ctx=" + std::to_string(max_ctx_);
            return false;
        }
        uint32_t reclaimable = 0;
        for (uint32_t pid : slot_pages_[static_cast<size_t>(slot)]) {
            if (pages_[pid].ref_count == 1) ++reclaimable;
        }
        if (n_pages > free_list_.size() + reclaimable) {
            err = "OOM_KV_PAGES need=" + std::to_string(n_pages) +
                  " free=" + std::to_string(free_list_.size() + reclaimable) +
                  " max=" + std::to_string(max_macro_pages_);
            return false;
        }
        cudaStreamSynchronize(stream);
        release_slot(slot, stream);
        if (n_pages == 0) {
            cudaStreamSynchronize(stream);
            return true;
        }
        return ensure_slot_cells(slot, static_cast<int>(n_pages * kTokensPerPage), stream, err);
    }

    // Release all macro-pages of a slot back to the internal UMA freelist (0 hipMemUnmap calls!)
    void release_slot(int slot, cudaStream_t stream) {
        if (!active() || slot < 0 || slot >= n_slots_) return;
        auto& sp = slot_pages_[static_cast<size_t>(slot)];
        const size_t n_old = sp.size();
        for (uint32_t pid : sp) {
            if (pages_[pid].ref_count == 0) continue;
            pages_[pid].ref_count -= 1;
            if (pages_[pid].ref_count == 0) {
                if (pages_[pid].prefix_hash != 0) {
                    auto it = radix_cache_.find(pages_[pid].prefix_hash);
                    if (it != radix_cache_.end() && it->second == pid) radix_cache_.erase(it);
                    pages_[pid].prefix_hash = 0;
                }
                free_list_.push_back(pid);
            }
        }
        sp.clear();
        if (n_old > 0) {
            cudaMemsetAsync(slot_page_table(slot), 0xFF, n_old * kQsaPagesPerMacro * sizeof(int32_t), stream);
        }
        sync_pool_kv_counts();
    }

    // Free macro-pages strictly past ceil(new_pos / 64) back to the O(1) freelist, respecting CoW refcounts.
    bool truncate_slot(int slot, int new_pos, cudaStream_t stream, std::string& err, uint32_t* freed_out = nullptr) {
        if (freed_out) *freed_out = 0;
        if (!active() || slot < 0 || slot >= n_slots_) {
            err = "StrixRadixPagedArena: invalid slot";
            return false;
        }
        if (new_pos < 0 || new_pos > max_ctx_) {
            err = "StrixRadixPagedArena: new_pos out of range";
            return false;
        }
        auto& sp = slot_pages_[static_cast<size_t>(slot)];
        const uint32_t keep_mp = static_cast<uint32_t>((new_pos + static_cast<int>(kTokensPerPage) - 1) / static_cast<int>(kTokensPerPage));
        const uint32_t old_mp = static_cast<uint32_t>(sp.size());
        if (keep_mp < old_mp) {
            cudaStreamSynchronize(stream);
            uint32_t freed = 0;
            for (uint32_t mp = keep_mp; mp < old_mp; ++mp) {
                const uint32_t pid = sp[mp];
                if (pages_[pid].ref_count == 0) continue;
                pages_[pid].ref_count -= 1;
                if (pages_[pid].ref_count == 0) {
                    if (pages_[pid].prefix_hash != 0) {
                        auto it = radix_cache_.find(pages_[pid].prefix_hash);
                        if (it != radix_cache_.end() && it->second == pid) radix_cache_.erase(it);
                        pages_[pid].prefix_hash = 0;
                    }
                    free_list_.push_back(pid);
                    ++freed;
                }
            }
            sp.resize(keep_mp);
            const size_t clear_n = static_cast<size_t>(old_mp - keep_mp) * kQsaPagesPerMacro;
            cudaError_t ce = cudaMemsetAsync(slot_page_table(slot) + static_cast<size_t>(keep_mp) * kQsaPagesPerMacro,
                                             0xFF, clear_n * sizeof(int32_t), stream);
            if (ce == cudaSuccess) ce = cudaStreamSynchronize(stream);
            if (ce != cudaSuccess) {
                err = std::string("StrixRadixPagedArena: truncate page_table clear failed: ") + cudaGetErrorString(ce);
                return false;
            }
            if (freed_out) *freed_out = freed;
        }
        // If new_pos leaves the final retained page partial and unshared, drop any stale radix_cache entry for it.
        if (keep_mp > 0 && (new_pos % static_cast<int>(kTokensPerPage)) != 0 && keep_mp <= sp.size()) {
            const uint32_t tail_pid = sp[keep_mp - 1];
            if (pages_[tail_pid].ref_count == 1 && pages_[tail_pid].prefix_hash != 0) {
                auto it = radix_cache_.find(pages_[tail_pid].prefix_hash);
                if (it != radix_cache_.end() && it->second == tail_pid) radix_cache_.erase(it);
                pages_[tail_pid].prefix_hash = 0;
            }
        }
        sync_pool_kv_counts();
        return true;
    }

    // CoW-fork all mapped macro-pages from `src_slot` into `dst_slot` (zero KV copy; increments ref_count).
    bool fork_slot(int src_slot, int dst_slot, cudaStream_t stream, std::string& err, uint32_t* shared_out = nullptr) {
        if (shared_out) *shared_out = 0;
        if (!active() || src_slot < 0 || src_slot >= n_slots_ || dst_slot < 0 || dst_slot >= n_slots_ || src_slot == dst_slot) {
            err = "StrixRadixPagedArena: invalid fork slots";
            return false;
        }
        cudaStreamSynchronize(stream);
        release_slot(dst_slot, stream);
        const auto& src_sp = slot_pages_[static_cast<size_t>(src_slot)];
        auto& dst_sp = slot_pages_[static_cast<size_t>(dst_slot)];
        dst_sp.assign(src_sp.begin(), src_sp.end());
        for (uint32_t pid : dst_sp) {
            pages_[pid].ref_count += 1;
        }
        if (!dst_sp.empty()) {
            const size_t copy_bytes = dst_sp.size() * kQsaPagesPerMacro * sizeof(int32_t);
            cudaError_t ce = cudaMemcpyAsync(slot_page_table(dst_slot), slot_page_table(src_slot),
                                             copy_bytes, cudaMemcpyDeviceToDevice, stream);
            if (ce != cudaSuccess) {
                err = std::string("StrixRadixPagedArena: fork page_table D2D failed: ") + cudaGetErrorString(ce);
                return false;
            }
        }
        cudaError_t se = cudaStreamSynchronize(stream);
        if (se != cudaSuccess) {
            err = std::string("StrixRadixPagedArena: fork sync failed: ") + cudaGetErrorString(se);
            return false;
        }
        if (shared_out) *shared_out = static_cast<uint32_t>(dst_sp.size());
        return true;
    }

    // Register full 64-token prefix pages of `slot` into the CoW radix cache (called after prompt prefill completes)
    void register_prefix(int slot, const int32_t* token_ids, int n_tokens) {
        if (!active() || slot < 0 || slot >= n_slots_ || !token_ids || n_tokens < static_cast<int>(kTokensPerPage)) return;
        auto& sp = slot_pages_[static_cast<size_t>(slot)];
        const uint32_t full_mp = std::min<uint32_t>(static_cast<uint32_t>(sp.size()), static_cast<uint32_t>(n_tokens) / kTokensPerPage);
        uint64_t h = 1469598103934665603ULL;
        for (uint32_t mp = 0; mp < full_mp; ++mp) {
            for (uint32_t t = 0; t < kTokensPerPage; ++t) {
                h ^= static_cast<uint64_t>(static_cast<uint32_t>(token_ids[mp * kTokensPerPage + t])) + 0x9E3779B97F4A7C15ULL;
                h *= 1099511628211ULL;
            }
            const uint32_t pid = sp[mp];
            if (pages_[pid].prefix_hash == 0 && radix_cache_.find(h) == radix_cache_.end()) {
                pages_[pid].prefix_hash = h;
                radix_cache_[h] = pid;
            }
        }
    }

    // Copy-on-Write detach if slot is about to overwrite a shared macro-page (ref_count > 1)
    bool ensure_writable_page(int slot, uint32_t logical_mp, cudaStream_t stream, std::string& err) {
        if (!active() || slot < 0 || slot >= n_slots_) return true;
        auto& sp = slot_pages_[static_cast<size_t>(slot)];
        if (logical_mp >= sp.size()) return true;
        const uint32_t old_pid = sp[logical_mp];
        if (pages_[old_pid].ref_count <= 1) {
            if (pages_[old_pid].prefix_hash != 0) {
                auto it = radix_cache_.find(pages_[old_pid].prefix_hash);
                if (it != radix_cache_.end() && it->second == old_pid) radix_cache_.erase(it);
                pages_[old_pid].prefix_hash = 0;
            }
            return true;
        }
        if (free_list_.empty()) {
            err = "OOM_KV_PAGES need=1 free=0 max=" + std::to_string(max_macro_pages_) + " (CoW)";
            return false;
        }
        const uint32_t new_pid = free_list_.back();
        free_list_.pop_back();
        pages_[old_pid].ref_count -= 1;
        pages_[new_pid].ref_count = 1;
        pages_[new_pid].prefix_hash = 0;
        sp[logical_mp] = new_pid;
        for (int a = 0; a < n_attn_; ++a) {
            for (int j = 0; j < n_pools_per_layer_; ++j) {
                const size_t chunk = static_cast<size_t>(specs_[j].per_cell) * kTokensPerPage;
                uint8_t* base = layer_pools_[static_cast<size_t>(a) * 4 + j];
                cudaMemcpyAsync(base + static_cast<size_t>(new_pid) * chunk,
                                base + static_cast<size_t>(old_pid) * chunk, chunk, cudaMemcpyDeviceToDevice, stream);
            }
        }
        const int32_t base_qsa = static_cast<int32_t>(new_pid * kQsaPagesPerMacro);
        for (uint32_t j = 0; j < kQsaPagesPerMacro; ++j) pt_stage_[j] = base_qsa + static_cast<int32_t>(j);
        cudaError_t ce = cudaMemcpyAsync(slot_page_table(slot) + static_cast<size_t>(logical_mp) * kQsaPagesPerMacro,
                                         pt_stage_.data(), kQsaPagesPerMacro * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
        if (ce == cudaSuccess) ce = cudaStreamSynchronize(stream);
        if (ce != cudaSuccess) {
            err = std::string("StrixRadixPagedArena: CoW page_table H2D failed: ") + cudaGetErrorString(ce);
            return false;
        }
        sync_pool_kv_counts();
        return true;
    }

private:
    void sync_pool_kv_counts() const {
        if (base_from_pool_ && global_pool().active()) {
            global_pool().set_kv_page_counts(used_pages(), max_macro_pages_);
        }
    }

    AttnShape as_{};
    int n_attn_ = 0, n_slots_ = 0, max_ctx_ = 0, kv_fmt_ = 0, n_pools_per_layer_ = 0;
    KvPoolSpec specs_[4]{};
    void* base_ = nullptr;
    bool base_from_pool_ = false;
    uint64_t pool_bytes_ = 0;
    uint32_t max_macro_pages_ = 0, max_qsa_pages_ = 0;
    std::vector<uint8_t*> layer_pools_;
    int32_t* pt_dev_base_ = nullptr;
    size_t pt_stride_ = 0;
    std::vector<PageEntry> pages_;
    std::vector<uint32_t> free_list_;
    std::vector<std::vector<uint32_t>> slot_pages_;
    std::vector<int32_t> pt_stage_;
    std::unordered_map<uint64_t, uint32_t> radix_cache_;
};

}  // namespace strata::q4lite
