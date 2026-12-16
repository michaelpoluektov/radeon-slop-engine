# Hardware Characterization & Roofline — ThinkPad P14s AMD Gen 5

Measured directly on this machine (`AMD Ryzen 7 PRO 8840HS w/ Radeon 780M Graphics`, Linux 7.3.8, dual-channel DDR5-5600, LUKS2/ext4 NVMe) using [bench/hw/cpu_nvme_bench.cpp](../bench/hw/cpu_nvme_bench.cpp) and [bench/hw/vk_roofline.cpp](../bench/hw/vk_roofline.cpp).

---

## 1. Measured Memory & Compute Roofline

### CPU (Zen 4, 8C/16T, AVX-512, 16 MiB L3)
| Benchmark | Measured | Notes |
| --- | ---: | --- |
| DDR5-5600 read (1 / 2 / 4 / 8 / 16T) | 44.8 / 54.3 / 56.4 / **56.5** / 55.7 GB/s | Capped by Zen 4 single-CCD Infinity Fabric read link (~63% of 89.6 GB/s) |
| DDR5-5600 non-temporal copy (2T peak) | **60.7 GB/s** | 56.6 GB/s at 8T |
| Random DRAM latency (128 MiB pointer chase) | **111.9 ns** | 64 B stride, Sattolo cycle |
| AVX-512 FP32 FMA (8T / 16T) | **1.12** / 1.06 TFLOPS | Matches 8 cores × 32 FLOPs/cyc × ~4.35 GHz |
| AVX-512 INT8 VNNI `vpdpbusd` (8T / 16T) | **4.64** / 4.49 TOPS | Matches 8 cores × 128 ops/cyc × ~4.53 GHz |

### iGPU (AMD Radeon 780M, `gfx1103`, RDNA 3, 12 CUs / 6 WGPs, 2.70 GHz SCLK, 2.80 GHz MCLK)
| Benchmark | Measured | Notes |
| --- | ---: | --- |
| `DEVICE_LOCAL` read / copy (256 MiB, heap 1) | **80.0** / **70.9 GB/s** | **89.3%** of 89.6 GB/s theoretical dual-channel DDR5-5600 |
| `DEVICE_LOCAL \| HOST_VISIBLE` read / copy (heap 1) | **79.7** / **70.9 GB/s** | **99.6%** of device-local; zero-copy UMA has negligible penalty |
| `HOST_VISIBLE \| HOST_CACHED` GTT read / copy (heap 0) | **76.6** / **67.2 GB/s** | ~4% lower than device-local |
| **Simultaneous CPU (8T) + iGPU read** | **55.0 (iGPU) + 23.3 (CPU) = 78.3 GB/s** | **Critical UMA result:** aggregate bandwidth does NOT beat iGPU-alone (80.0 GB/s) |
| FP32 ALU FMA | **3.07 TFLOPS** | Single-issue baseline |
| FP16 packed ALU FMA | **6.11 TFLOPS** | 2× FP32 |
| INT8 `dot4` (`v_dot4_i32_iu8`) | **6.92 TOPS** | Used by Strata quantized decode GEMV |
| **FP16 WMMA (`16×16×16` -> FP32)** | **16.09 TFLOPS** | **97%** of 16.6 TFLOPS theoretical peak at 2.7 GHz |
| **INT8 WMMA (`16×16×16` -> INT32)** | **15.58 TOPS** | On RDNA 3, INT8 WMMA has the same 16-cycle rate as FP16 WMMA |

* **Roofline knee (WMMA):** `16,090 GFLOPS / 80.0 GB/s` = **201 FLOPs/byte**.
* **Roofline knee (INT8 `dot4`):** `6,920 GOPS / 80.0 GB/s` = **86.5 ops/byte**.

---

## 2. Measured NVMe SSD I/O (LUKS2 + ext4, `O_DIRECT`)

| Workload | Throughput / IOPS | Latency | Direct Engine Implication |
| --- | ---: | ---: | --- |
| Seq write `1 MiB` `O_DIRECT` (1T / **4T**) | 1,824 / **3,486 MB/s** | — | **4-thread parallel I/O nearly doubles LUKS2 `dm-crypt` throughput.** Saving a 63 MiB FP32 GDN snapshot takes **~18 ms** (FP16 33 MiB: **~9.5 ms**); saving a 320 MiB 32K INT8 KV cache takes **~92 ms**. |
| Seq read `1 MiB` `O_DIRECT` (1T / **4T**) | 1,387 / **3,465 MB/s** | — | **2.5× speedup from 4 threads on LUKS2.** Cold-loading Vision (`893 MB`) from disk takes **~257 ms**; restoring 32K INT8 KV takes **~92 ms** (128K INT8 = 1.29 GiB: **~370 ms**). |
| Random `4 KiB` `O_DIRECT` QD=1 | 11,399 IOPS (46.7 MB/s) | p50 **85.7 µs** · p95 102.7 µs · p99 165.8 µs | Cold `embed_tokens` lookup (1 row ≈ 2.1 KiB) takes **~86 µs** (<0.3% of a decode step) -> disk offload is essentially free. |
| Random `4 KiB` `O_DIRECT` QD=8 | 114,575 IOPS (469 MB/s) | p50 **67.5 µs** · p95 84.0 µs | — |
| Random `4 KiB` `O_DIRECT` QD=16 | **226,727 IOPS** (929 MB/s) | p50 **66.5 µs** · p95 88.3 µs · p99 107.1 µs | 16 PLE rows/token in parallel finishes in **~90–110 µs**. |
| Random `4 KiB` `O_DIRECT` QD=32 | **379,781 IOPS** (1,556 MB/s) | p50 **76.9 µs** · p95 116.2 µs · p99 154.2 µs | 64 PLE rows (4-token MTP verify window) finishes in **~170 µs**. |
| Random `1.5 MiB` `O_DIRECT` QD=1 | **1,882 MB/s** | p50 **791 µs** · p95 1,031 µs | `Balanced-v3` cold expert slab (~1.5 MiB) costs ~0.79 ms at QD=1 (~0.43 ms at QD=4). |
| Random `4 KiB` page-cache QD=1 | 984,607 IOPS | avg **1.02 µs** | Reference baseline when OS page cache hits. |

---

## 3. Theoretical Performance Ceilings for Qwen4-35B-A3B on Radeon 780M

### Decode (100% Memory-Bandwidth Bound @ 80.0 GB/s)
Exact active bytes read per token at short context (measured directly from `Qwen4-35B-A3B-Compact-v3.strata` & `Qwen4-35B-A3B-MTP.strata` manifests):
* **Active dense trunk (`2,400.8 MB` total, excl. `embed_tokens` 520.5 MB single-row lookup):**
  * 30× GDN dense projections: **1,042.1 MB**
  * `lm_head` (`248,320 × 2048`, S8_K): **520.5 MB**
  * 10× QSA attention + indexer projections: **465.5 MB**
  * 40× Hyper-connections (`attn` + `mlp`): **180.2 MB**
  * 40× Shared experts: **128.9 MB**
  * 40× MoE routers: **41.9 MB**
  * Layer-2 PLE projections: **21.7 MB**
* **Active routed experts** (`40 × 8` slabs; uniform avg 1.189 MB = 380.4 MB, hot-weighted ~**420 MB** in `Compact-v3`).
* **State traffic:** 30× GDN recurrent state R+W (**126 MB** FP32 / **63 MB** BF16) + QSA KV/indexer (~20 MB @ short ctx).
* **Total per single decode token (`B=1`, no MTP):** **~2.97 GB/token** empirically (`426.8 MB` hot-weighted experts; vs `6.70 GFLOPs/tok` short ctx / `7.03 GFLOPs/tok` @ 4K incl. `1.02 GFLOPs` `lm_head` -> `AI ≈ 2.25–2.36 FLOPs/byte`, **~36×–85× memory-bandwidth bound**).
* **MTP overhead (`K` drafts, `N = K + 1` verify):**
  * Draft step (current engine with `Q4_G64` trunk default `STRATA_HALO_Q4_MTP_BITS=4` + adaptive sparse `S8_K` draft head): **`28.5 MiB`** Q4 MTP trunk (`54.1 MiB` with `STRATA_HALO_Q4_MTP_BITS=8`) + **`~8.4 MiB`** active routed experts + **`32.75 MiB`** (`M=16,384`) or **`49.12 MiB`** (`M=24,576` default) sparse `S8_K` draft head ≈ **`~73 MB/draft`** (`16K`) / **`~90 MB/draft`** (`24K`) — down from `~252 MB/draft` on the old BF16 trunk + 64K head (and `~114 MB/draft` with Q8 trunk).
  * Verify step: dense trunk (2.40 GB) + GDN state (0.06–0.13 GB) read **once**, while unique routed experts grow sub-linearly (~2.5× at `N=4` → 1.07 GB, ~3.2× at `N=6` → 1.38 GB, ~3.8× at `N=8` → 1.64 GB; see [BENCHMARK.md](BENCHMARK.md#31-empirical-routed-expert-activations--exact-compact-v3-byte-scaling)).

| Regime | Traffic / Accepted Tok | 80.0 GB/s Ceiling | Realistic Target (~75% BW eff.) |
| --- | ---: | ---: | ---: |
| `Compact-v3` Decode `B=1` (no MTP) | **~2.95 GB** | **~27.1 tok/s** | **~20–23 tok/s** |
| `Compact-v3` Decode `B=1` + MTP `K=3` ($\alpha=0.70$ / $0.85$) | **1.79 / 1.42 GB** | **44.6 / 56.3 tok/s** | **~34–42 tok/s** |
| `Compact-v3` Decode `B=1` + Suffix Lookup `K=5` (code edit, 0 draft bytes, $\alpha=0.90$) | **~0.91 GB** | **~87.6 tok/s** | **~60–65 tok/s** |
| `Compact-v3` Decode `B=2` (no MTP; 2.40 GB dense+head shared) | **~1.70 GB** | **~47.1 tok/s agg** | **~35–38 tok/s agg** |

### Prefill (Compute-Bound on 13.86–16.09 TFLOPS WMMA at Large Chunks)
* Active compute per prompt token (excl. `lm_head`, which runs once): `5.584 GFLOPs` active matmuls (`2 × 2.792B` active params) + `0.094 GFLOPs` GDN state update + `0.336 GFLOPs` QSA sparse attention (`2K` top-k budget) = **`6.01 GFLOPs/token`** (`5.68 GFLOPs/tok` at short ctx; with `1.017 GFLOPs` `lm_head`, decode/verify is **`6.70–7.03 GFLOPs/tok`**).
* **Theoretical WMMA ceiling:** `16,090 / 6.01` = **`2,677 tok/s`** at 2.70 GHz boost (`13,860 / 6.01` = **`2,306 tok/s`** at sustained `40 W` PPT `2.33 GHz` SCLK).
* **Chunk-size effect on MoE:** With 256 routed experts (top-8), average hits/expert is `N / 32`. At `N = 256` (8 hits/expert, ~42 FLOPs/byte) MoE is **memory-bound**; at `N = 1024..2048` (32–64 hits/expert, ~131–260+ FLOPs/byte) MoE approaches and crosses the **`173 FLOPs/byte` (40W PPT) / `201 FLOPs/byte` (boost) WMMA knee** into compute-bound territory.
* **Realistic prefill target:** **~700–1,000+ tok/s** at `chunk = 1024..2048` with `gfx11` WMMA kernels (current Strata `S_K`: `821–867 tok/s`; custom `Q4_T16`/`Q8_T16` pre-swizzled checkpoint projects `1,050–1,200+ tok/s` — see [CUSTOM_QUANT_DESIGN.md](CUSTOM_QUANT_DESIGN.md)).

---

## 4. Direct Architectural Takeaways

1. **Do NOT use hybrid CPU+iGPU MoE for decode on UMA:** Solo iGPU hits 80.0 GB/s vs CPU+iGPU combined 78.3 GB/s. Keeping all decode compute on the iGPU avoids bus contention and sync overhead (save the CPU cores for async `O_DIRECT` PLE/embed/KV/GDN I/O and harness logic!).
2. **Always use multi-threaded (4T) `O_DIRECT` for KV/GDN/Vision disk I/O:** LUKS2 encryption scales from 1.4–1.8 GB/s (1T) to **3.47–3.49 GB/s (4T)**, making turn-boundary GDN snapshots (~10–18 ms) and lazy Vision loads (~257 ms) nearly instant.
3. **Zero-copy `HOST_VISIBLE | DEVICE_LOCAL` (GTT) runs at 99.6% of `DEVICE_LOCAL` bandwidth (79.7 vs 80.0 GB/s):** Avoids duplicate host/device copies across our unified memory pool (`29.02 GiB` OS RAM + `2.00 GiB` BIOS UMA VRAM carveout, `20.00 GiB` TTM GTT ceiling via `ttm.pages_limit=5242880`).
4. **Verified under direct `/dev/kfd` + HSA AQL (`libq4_kfd`):** KFD non-coherent GTT (`0x90000002`, 2 MiB TTM pages) matches VRAM and ROCm 7.2.4 at `76.4 GB/s` (`100%` parity; see [KFD_AQL_DESIGN.md](KFD_AQL_DESIGN.md#empirically-verified-results-on-this-radeon-780m-gfx1103)). *(Note: legacy `bench/hw/hip_bw_check.cpp` calls `hipMallocManaged`, which is intentionally outside `libq4_kfd`'s 45-symbol surface.)*
