# Phase 2 Baseline — Unmodified Stock `strata-q4-lite` on Radeon 780M (`gfx1103`)

**Date:** 2026-12-13  
**Binary:** Unmodified `refs/Strata/engine/src/q4lite` (v0.2.30 / `0.1.79`, commit `68d642d`), compiled with ROCm 7.2.4 / Clang 22.0.0 (`-DQ4LITE_HIP=ON -DQ4LITE_HIP_ARCH=gfx1103`).  
**Model:** `Qwen4-35B-A3B-Compact-v3.strata` (15.26 GB) + `PLE-Q4.gguf` (11.52 GB, `--ple-io direct`) + `MTP.strata` (358 MiB).  
**Unit tests:** `ctest` **6/6 passed** in `1.98 s`.  
**Artifacts:** [bench/e2e/results/phase2_stock/](../bench/e2e/results/phase2_stock/) (`plain.json`, `mtp_spec2.json`, `parallel2.json`, `tf_golden/*.tf.bin`, `profile_1k_32.log`).

---

## 1. End-to-End Throughput & Memory

| Workload (`--kv int8 --chunk 1024`) | Prefill (tok/s) | TTFT | Decode (tok/s) | Peak Memory (GPU + Host RSS) | Accuracy / Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| **Plain `B=1` (`short_code`, 128 tok)** | 99.4 | 0.73 s | **13.25** | 12.0 + 5.2 = **17.2 GiB** | Clean C++20 `SpscRing`, `ok=True` |
| **Plain `B=1` (`short_math`, 128 tok)** | 49.5 | 1.44 s | **9.20** | 11.9 + 5.2 = **17.1 GiB** | Exact `27.12 tok/s` & `6.2933 s`, `ok=True` |
| **Plain `B=1` (`prefill_1k`, 1,024 tok)** | **166.9** *(232 engine)* | 6.14 s | **15.20** *(profile run)* | 12.0 + 5.2 = **17.2 GiB** | Exact `47.825 watts` needle, `ok=True` |
| **Plain `B=1` (`prefill_4k`, 4,096 tok)** | **180.1** *(213 engine)* | 22.75 s | **14.23** | 12.0 + 5.2 = **17.2 GiB** | Exact `ORBITAL-QUARTZ-7319` needle, `ok=True` |
| **Plain `B=1` (`cached_turn2`, 4,108 reused + 231 new)** | **123.8** | **1.87 s** | **14.16** | 12.0 + 5.2 = **17.2 GiB** | **94.7% prefix reused** (12× faster TTFT vs cold 4K) |
| **Plain `B=1` (`prefill_16k`, 16,384 tok)** | **178.7** | 91.68 s | **13.91** | 12.4 + 5.2 = **17.6 GiB** | Exact `COPPER-FALCON-9042` needle at 16K, `ok=True` |
| **MTP `B=1` (`--spec 2 --lookup 4`, `short_code`)** | 106.4 | 0.68 s | **17.49** (`1.32×`) | 16.9 + 1.4 = **18.2 GiB** | First diff at token 47 (verify batch rounding) |
| **MTP `B=1` (`--spec 2 --lookup 4`, `short_math`)** | 114.0 | 0.63 s | **15.93** (`1.73×`) | 16.9 + 1.4 = **18.2 GiB** | `greedy_exact=True` |
| **MTP `B=1` (`prefill_1k` / `prefill_4k`)** | **237.1** / 160.8 | 4.32 / 25.5 s | 9.38 / 6.78 | 16.9 + 1.4 = **18.3 GiB** | Short 13–20 tok gen penalized by full-prompt MTP catch-up |
| **Parallel `B=2` (`--parallel 2`, 128+128 tok)** | — | — | **22.95 agg** (`1.73×`) | 16.6 + 0.6 = **17.2 GiB** | ~11.5 tok/s per stream concurrently |
| **Model Cold Load Time** | — | **30–43 s** | — | — | Single-thread buffered read + `hipMemcpy` (~330–470 MB/s) |

* **Teacher-forced KL golden saved:** `bench/e2e/results/phase2_stock/tf_golden/` (`prefill_1k`, `code_edit`, `prefill_4k`, 64 rows × top-256 logits each, `nan=false`).

---

## 2. Per-Component Decode Profile (`--profile`, 1K prompt + 32 decode tokens)

`total = 65.77 ms/token` (**15.20 tok/s**, **44.9 GB/s** effective = **56%** of measured 80.0 GB/s DDR5-5600 ceiling):

| Section | ms/tok | % Time | Active Traffic | Effective BW | @ 80 GB/s | Key Bottleneck / Optimization Lever |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `gdn` (30 layers) | **19.11** | 29.1% | 1,168 MB | 61.1 GB/s | 14.6 ms | Unlock Halo Q8_1 `v_dot4` dense GEMV + BF16 GDN state (saves 63 MB) + 1-stream `hipGraph` |
| `moe_routed` (40 layers) | **11.83** | 18.0% | ~420 MB | **35.5 GB/s** (44%) | 5.25 ms | Unlock Halo Q8_1 MoE kernel (`q4_moe_halo.inc`) + `NonCoherent` weights + `hipGraph` |
| `hc_final` (final HC + `lm_head`) | **10.57** | 16.1% | 524 MB | 49.6 GB/s | 6.55 ms | Unlock Halo barrier-free `gemv_s8f_q8_halo` |
| `hc_pre` (80× HC attn+mlp) | **10.39** | 15.8% | **180 MB** | **17.3 GB/s (22%!)** | **2.25 ms** | **Biggest surprise!** 80 tiny un-fused HC sublayers without `hipGraph` or Halo fused HC |
| `attn` (10 QSA layers) | **6.94** | 10.5% | 481 MB | **69.3 GB/s** (87%) | 6.0 ms | Already near bus speed |
| `router_shared` (40 layers) | **4.35** | 6.6% | 171 MB | **39.3 GB/s** (49%) | 2.14 ms | BF16 routers (`STRATA_Q4_BF16_GATES`) + fused shared-expert + `hipGraph` |
| `embed` (1 row!) | **1.39** | 2.1% | 2.1 KiB | 0.0015 GB/s | <0.05 ms | Sync/launch stall — disk `O_DIRECT` + 4K LRU cache saves **520 MiB RAM** AND runs faster! |
| `ple` (layer 2) | **1.15** | 1.7% | 21.7 MB + 16 SSD rows | 18.9 GB/s | 0.37 ms | Async prefetch + fused projection |

---

## 3. Non-Deterministic Allocation Issue Observed in Stock `q4lite`

Across consecutive runs on the same machine, stock `q4_tier.cu` split experts unpredictably based on fluctuating Linux `MemAvailable - 6 GiB`:
* Run 1 (`plain.json`): `4,946 VRAM (6.41 GiB) / 5,294 pinned host (4.93 GiB)`
* Run 2 (`mtp_spec2.json`): `9,007 VRAM (10.29 GiB) / 1,233 pinned host (1.04 GiB)`
* Run 3 (`profile`): `10,237 VRAM (11.33 GiB) / 3 pinned host (0.00 GiB)`

Replacing this with our **hard-bounded, upfront-allocated 24 GiB (configurable) unified memory pool** in Phase 4 eliminates this variance completely and makes OOM structurally impossible.
