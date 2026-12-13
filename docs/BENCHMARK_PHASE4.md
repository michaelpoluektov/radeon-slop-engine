# Phase 4 Integrated Benchmark — `qwen4-engine` on Radeon 780M (`gfx1103`)

**Date:** 2026-12-13  
**Binary:** `/workspace/build/engine/qwen4-engine` (Tracks 1–5 merged + cross-track integration wiring, ROCm 7.2.4 / Clang 22.0.0, `-DQ4LITE_HIP=ON -DQ4LITE_HIP_ARCH=gfx1103`).  
**Model:** `Qwen4-35B-A3B-Compact-v3.strata` (15.26 GB) + `PLE-Q4.gguf` (11.52 GB, `--ple-io direct`) + `MTP.strata` (358 MiB) + `embed_tokens` on NVMe (`--embed-io disk`, 4096-row / 8.2 MiB zero-alloc LRU) + Vision offloaded to disk (`0 B` while idle).  
**Memory Budget:** `--pool-mib 24576` (24 GiB hard-bounded `StaticPool`, sealed before serving, **`untracked_allocs=0`**).  
**Artifacts:** [bench/e2e/results/phase4_integrated/](../bench/e2e/results/phase4_integrated/) vs [bench/e2e/results/phase2_stock/](../bench/e2e/results/phase2_stock/).

---

## 1. End-to-End Scorecard (Phase 2 Stock vs Phase 4 Integrated)

| Workload (`--kv int8 --chunk 1024`) | Prefill (tok/s) | TTFT | Decode (tok/s) | Speedup (pp / dec) | Tracked Pool / OS Peak | Accuracy / Parity |
| --- | ---: | ---: | ---: | :---: | :---: | --- |
| **Cold startup to `READY`** | — | **6.11 s** *(was 43.06 s)* | — | **7.05×** *(5.7 s load)* | — | 4T `O_DIRECT` + `NonCoherent` direct load |
| **Plain `B=1` (`short_code`, 128 tok)** | **170.5** *(99.4)* | **0.42 s** *(0.73 s)* | **17.96** *(13.25)* | **1.71× / 1.36×** | `15,130 MiB` / 16.37 GiB *(was 17.65)* | `ok=True`, `untracked_allocs=0` |
| **Plain `B=1` (`short_math`, 128 tok)** | **129.1** *(49.5)* | **0.55 s** *(1.44 s)* | **18.97** *(9.20)* | **2.61× / 2.06×** | `15,130 MiB` / 16.37 GiB | `ok=True` |
| **Plain `B=1` (`code_edit`, 1,173 tok)** | **300.1** *(190.7)* | **3.91 s** *(6.15 s)* | **20.77** *(15.61)* | **1.57× / 1.33×** | `15,130 MiB` / 16.37 GiB | Matches stock |
| **Plain `B=1` (`prefill_1k`, 1,024 tok)** | **339.3** *(166.9)* | **3.02 s** *(6.14 s)* | **20.81** *(10.38)* | **2.03× / 2.01×** | `15,130 MiB` / 16.37 GiB | `ok=True`, `greedy_exact=True` |
| **Plain `B=1` (`prefill_4k`, 4,096 tok)** | **317.1** *(180.1)* | **12.92 s** *(22.75 s)* | **20.45** *(14.23)* | **1.76× / 1.44×** | `15,130 MiB` / 16.37 GiB | `ok=True`, `greedy_exact=True` |
| **Plain `B=1` (`cached_turn2`, 4,108 reused)** | **221.1** *(123.8)* | **1.05 s** *(1.87 s)* | **20.51** *(14.16)* | **1.79× / 1.45×** | `15,130 MiB` / 16.37 GiB | 94.7% prefix reused |
| **Plain `B=1` (`prefill_16k`, 16,384 tok)** | **275.3** *(178.7)* | **59.52 s** *(91.68 s)* | **20.34** *(13.91)* | **1.54× / 1.46×** | `15,130 MiB` / 16.37 GiB | `ok=True`, `greedy_exact=True` |
| **MTP `B=1` (`short_code`, `--spec 2 --lookup 4`)** | **171.1** *(106.4)* | **0.42 s** *(0.68 s)* | **27.79** *(17.49 / 13.25)* | **1.61× / 2.10× vs plain** | `15,987 MiB` / 17.24 GiB *(was 18.40)* | `ok=True`, `greedy_exact=True` |
| **MTP `B=1` (`short_math`)** | **178.8** *(114.0)* | **0.40 s** *(0.63 s)* | **26.28** *(15.93 / 9.20)* | **1.57× / 2.86× vs plain** | `15,987 MiB` / 17.24 GiB | `ok=True` |
| **MTP `B=1` (`code_edit`)** | **315.2** *(185.3)* | **3.72 s** *(6.33 s)* | **23.38** *(10.48 / 15.61)* | **1.70× / 2.23× vs stock MTP** | `15,987 MiB` / 17.24 GiB | Matches stock |
| **MTP `B=1` (`prefill_1k`)** | **338.7** *(237.1)* | **3.02 s** *(4.32 s)* | **22.22** *(9.38 / 10.38)* | **1.43× / 2.37× vs stock MTP** | `15,987 MiB` / 17.24 GiB | `ok=True`, `greedy_exact=True` |
| **MTP `B=1` (`prefill_4k`)** | **317.6** *(160.8)* | **12.90 s** *(25.47 s)* | **26.57** *(6.78 / 14.23)* | **1.97× / 3.92× vs stock MTP** | `15,987 MiB` / 17.24 GiB | `ok=True`, `greedy_exact=True` |
| **MTP `B=1` (`cached_turn2`)** | **223.1** *(122.2)* | **1.04 s** *(1.89 s)* | **19.97** *(10.85 / 14.16)* | **1.83× / 1.84× vs stock MTP** | `15,987 MiB` / 17.24 GiB | 94.7% prefix reused |
| **Parallel `B=2` (`--parallel 2`, 2×8K)** | — | **6.36 s** load *(34.23 s)* | **30.78 agg** *(22.95)* | **1.34× agg** | `15,084 MiB` / 16.26 GiB *(was 17.23)* | `slot0=128, slot1=96` (`~34–35 tok/s` during `B=2` overlap) |

*Note on memory reporting:* `StaticPool` allocates `WeightsNonCoherent` (13,946 MiB) via `hipHostMallocNonCoherent`, which Linux accounts under host RSS rather than GTT; total tracked footprint is `14.78 GiB` plain / `15.61 GiB` MTP / `14.73 GiB` parallel-2 inside the `24 GiB` cap (**8.4–9.3 GiB headroom**, **-1.0 to -1.3 GiB lower OS peak** than stock, and 100% deterministic `10,240/10,240` expert residency across runs).

---

## 2. Per-Component Decode Profile (`--profile`, eager, 1K prompt + 32 tok)

`total = 50.681 ms/token` (**19.71 tok/s** eager; **20.4–21.1 tok/s** with 1-stream `hipGraph` enabled) vs `65.768 ms/token` (**15.20 tok/s**) stock (**1.30×** eager, **1.35×–2.06×** with graphs):

| Section | Phase 2 Stock (ms/call) | Phase 4 Integrated (ms/call) | Delta | Notes |
| --- | ---: | ---: | ---: | --- |
| `gdn` (30 layers) | 19.108 | **17.094** | **-2.01 ms (-10.5%)** | Halo Q8_1 `v_dot4` dense GEMV + fused GDN projection |
| `moe_routed` (40 layers) | 11.827 | **7.783** | **-4.04 ms (-34.2%)** | Halo Q8_1 MoE decode kernel (`q4_moe_halo.inc`) + `NonCoherent` weights |
| `hc_pre` (80× HC) | 10.393 | **7.157** | **-3.24 ms (-31.1%)** | Fused `hc_pre.inject` + Halo HC kernels |
| `hc_final` (final HC + `lm_head`) | 10.572 | **6.900** | **-3.67 ms (-34.7%)** | Halo barrier-free `gemv_s8f_q8_halo` |
| `attn` (10 QSA layers) | 6.936 | **5.480** | **-1.46 ms (-21.0%)** | Halo Q8_1 attention projections |
| `router_shared` (40 layers) | 4.351 | **4.207** | -0.14 ms (-3.3%) | BF16 gates + Halo shared expert |
| `ple` (layer 2) | 1.146 | **1.095** | -0.05 ms (-4.5%) | `O_DIRECT` async split prefetch |
| `embed` (1 row) | 1.393 | **0.902** | **-0.49 ms (-35.2%)** | Disk `O_DIRECT` + 4096-row LRU (**-520 MiB RAM** AND faster!) |
| `head_sync` | 0.042 | 0.064 | +0.02 ms | Device argmax sync |
| **Total (eager)** | **65.768 ms** (`15.20 tok/s`) | **50.681 ms** (`19.71 tok/s`) | **-15.09 ms (-22.9%)** | **20.4–21.1 tok/s** with 1-stream `hipGraph` |

---

## 3. Correctness, Harness & Memory Safety Verification

| Check | Result |
| --- | --- |
| `ctest --test-dir /workspace/build/engine` | **6/6 passed in 0.49 s** (`q4_vision_prompt_test`, `q4_mtp_reserve_test`, `q4_mtp_q4math_test`, `q4_storage_io_test`, `q4_harness_proto_test`, `q4_mem_pool_test`) |
| `--mtp-q4-selftest` | **16/16 PASS** |
| Teacher-forced KL vs `phase2_stock/tf_golden` (`192` rows × top-256) | **`top1_match=1.0`, `mean_kl=0.0`, `max_kl=0.0`** |
| `engine/tests/harness_roundtrip_test.py` (`--pool-mib 24576`) | **PASS** — `32/32` bit-identical GDN+KV save/load, `16/16` CoW `SLOT_FORK` + `SLOT_RESET` + `SLOT_TRUNCATE`, `8/8` reverse load order; `GDN_SAVE` 34.74 MB in `36.45 ms` (953 MB/s), `GDN_LOAD` in `17.32 ms` (2,006 MB/s), `KV_SAVE` 4p in `9.36 ms`, `KV_LOAD` 5p in `4.67 ms`; `kv_used_pages=0`, `untracked_allocs=0` |
| Vision disk offload + sealed pool (`--serve` live 64×64 BMP) | **PASS** — `VISION loaded=0 bytes=0`, `vision_mib=0`, `untracked_allocs=0` both before and after multimodal `PREFILL` + `DECODE` |
