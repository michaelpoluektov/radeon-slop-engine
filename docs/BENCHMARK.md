# Current Benchmark, Trace-Driven MTP Study & Verification (`qwen4-engine`)

**Measured Release:** Phase-2 unified engine on `main` (`b892bb0` 5-burst benchmark pass + post-sweep performance-model calibration): zero-ROCm direct `/dev/kfd` + HSA AQL runtime (`3.64 MiB` binary, `506` GPU kernels, `755.0 KiB` `.hip_fatbin`, `0` spills, max VGPR `128`, max TU `7.28 s`), performance-model-driven unified GPU kernels (`QuantGemvEngine`, `QuantWmmaEngine`, `QsaAttnEngine`, `GdnEngine`, `QsaSelectEngine`), `M=24,576` `Q4AVEMA2` persistent Global EMA adaptive draft vocab, lossless checkpoint repacker & engine consumers (`S8_K_T16`, `inv_sxd`, Cauchy-Schwarz `lm_head`), ShadowSAM + `.tok` suffix persistence, lock-free `STATS`/`TPS_LIVE` telemetry, and zero post-`READY` allocations (`Q4_TRAP_HOST_ALLOC=1` across `--chunk 1024/2048`, `B=2`, and `4K` snapshots). See [§6](#6-phase-2-post-merge-re-benchmark-scorecard) for the full 5-burst scorecard; §§2–5 retain the `1e9bd4f` historical study & trace baselines for comparison.  
**Hardware:** ThinkPad P14s AMD Gen 5 — Ryzen 7 PRO 8840HS + Radeon 780M (`gfx1103`, 12 CUs / 6 WGPs, Wave32, 64 KiB LDS/CU, 2 MiB L2, 80.0 GB/s DDR5-5600 UMA, 40 W Performance PPT / ~28–31 W long-session STAPM, `29.02 GiB` OS `MemTotal`, `2.00 GiB` BIOS UMA VRAM carveout, `20.00 GiB` TTM GTT ceiling via `ttm.pages_limit=5242880`, Linux 7.3.8, plugged in, KDE `Performance` power profile)  
**Model:** `Qwen4-35B-A3B-Compact-v3.strata` (15.26 GB) + `PLE-Q4.gguf` (11.52 GB, `--ple-io auto -> direct`) + `MTP.strata` (358 MiB) + `--embed-io auto -> disk` (`496.4 MiB` on disk) + Vision offloaded (`vision_mib=0` idle), built-in engine defaults (`--kv int8 --chunk 1024 --max-ctx 32768 --pool-mib 18432`, bare `--mtp` enables dynamic linear `M<=16` + `--lookup 4` + adaptive sparse `S8_K` draft vocab `M=24,576` + `Q4AVEMA2` Global EMA, `STRATA_HALO_Q4_MTP_BITS=4` `Q4_G64` trunk default — promoted after winning the §6.4 A/B over `=8`).

---

## 1. Binary, Linkage & Unit Verification

| Check | Result |
| --- | --- |
| Release binary size (`qwen4-engine`, Phase-2) | **`3.64 MiB`** (`3,819,328 B`; `.hip_fatbin`: **`755.0 KiB`** / `773,103 B`, **`-29.8%`** vs `1e9bd4f`; **`506`** GPU kernels across 34 TUs; `2,050.2 KiB` GPU `.text`, `-34.7%`) |
| Dynamic linkage (`readelf -d`) | Strictly **5 `DT_NEEDED` libs**: `libzstd.so.1`, `libstdc++.so.6`, `libm.so.6`, `libgcc_s.so.1`, `libc.so.6` (**0 ROCm**) |
| `ctest --test-dir build/engine` | **10/10 PASS** (`0.61–0.69 s`: `8` CPU unit tests incl. `q4_harness_proto_test`, `q4_spec_policy_test`, `q4_adaptive_vocab_test`, `test_strata_repack` + `2` GPU tests `q4_mem_pool_test` & `q4_kfd_replay_test`) |
| `--mtp-q4-selftest` | **16/16 PASS** (`float-act rms rel err <= 1.03e-7`, `Q4_TRAP_HOST_ALLOC=1`) |
| `--tree-selftest` (fast & `STRATA_HALO_Q4_EXACT=1`) | **PASS** — `12/12` linear-tree + 3 tree arms + non-primary sibling commit + replay (`det_diff=0.000000`, `untracked_allocs=0 host_untracked_allocs=0`) |
| `engine/tests/harness_roundtrip_test.py --snap-dir /tmp` | **PASS** — `32/32` KV+GDN roundtrip, `16/16` CoW fork/reset/truncate, `8/8` reverse load bit-identical, `.tok` + `SUFFIX_SEED` + `STATS` verified (`untracked_allocs=0 host_untracked_allocs=0` under `Q4_TRAP_HOST_ALLOC=1`) |
| HSACO spill / VGPR / TU audit (`tools/audit_hsaco.py`) | **`0` VGPR spills**, **`0` private-scratch spills**, **max VGPR `128`**, **max TU compile `7.28 s`** (total `70.87 s` across 34 TUs / 506 kernels; down from `672` kernels / `4` spilling in `1e9bd4f`) |

---

## 2. Per-Process Memory Footprint, Cold Load & `Performance` Telemetry (`Q4_TRAP_HOST_ALLOC=1`)

Measured per-process true OS RAM = `/proc/<pid>/smaps_rollup` (`Pss + SwapPss`) + deduplicated `/proc/<pid>/fdinfo/*` (`drm-resident-vram + drm-resident-gtt`), with `F1–F8` scratch aliasing (`-130 MiB`), adaptive `16K` sparse `S8_K` draft vocab (`-65 MiB`, `0 MiB` head copy), RecoverSSM Cached-`u_t` (`-3.8 MiB`), non-coherent GTT expert allocation + `2×32 MiB` async GPU blit + persistent `DirectIoThreadPool`, and post-`READY` `operator new` guard (`untracked_allocs=0 host_untracked_allocs=0` everywhere):

| Mode | Cold Load to `READY` | Peak True OS RAM | `StaticPool` (`used / cap`: `weights / scratch`) | Notes |
| --- | ---: | ---: | --- | --- |
| **`plain` (`1×8K`)** | **`5.20–5.56 s`** | **`14.04 GiB`** (`14,373 MiB`) | `14,225 / 18,432 MiB` (`13,898 / 193`) | `-126 MiB` pool vs pre-C5; `gpu_u=0 host_u=0` |
| **`parallel2` (`2×8K`)** | `~5.4 s` | **`14.16 GiB`** (`14,500 MiB`) | `14,354 / 18,432 MiB` (`13,898 / 193`) | `-125 MiB` pool vs pre-C5; `agg=36.08 tok/s` |
| **`mtp` (`1×8K`, bare `--mtp`)** | `~6.0 s` | **`14.41 GiB`** (`~14,756 MiB`) | `14,607–14,611 / 18,432 MiB` (`13,898 / 203`) | **`-198 MiB`** pool vs old `14,805 MiB` static baseline (`-130M` scratch, `-65M` adaptive S8_K vocab, `-3.8M` Cached-`u_t`) |
| **`mtp` (`1×32K`, engine default)** | **`6.07–6.13 s`** | **`14.75–14.76 GiB`** (`15,109–15,115 MiB`) | `14,932 / 18,432 MiB` (`13,898 / 203`) | Zero tuning flags (`--max-ctx 32768 --kv int8`); `gpu_u=0 host_u=0` |

- **Cold-load stall elimination (Commit 1, `d551870`):** Moving the `11.34 GiB` Section 4 routed-expert allocation from `USERPTR` + synchronous `madvise(MADV_POPULATE_WRITE)` to non-coherent TTM GTT (`cudaMalloc` -> `KFD_IOC_ALLOC_MEM_FLAGS_GTT | NO_SUBSTITUTE`) + `2×32 MiB` double-buffered `cudaMemcpyAsync` GPU blit + persistent 3-worker `DirectIoThreadPool` cut the `16.1%` stall from **`6.4–12.5 s` → `0.52 s`** and total cold load from **`12.4–20.4 s` → `5.2–6.1 s`** (`94` monotonic `LOAD_PROGRESS` ticks, zero decode bandwidth regression).
- **Transient peak reductions (`T1–T5`, `480e983` & `1e9bd4f`):** Vision Sec1 `32 MiB` chunked streaming drops host peak RSS **`882.9 → 41.1 MiB` (`-841.7 MiB`**, GPU vs CPU `cos=1.000000`); intra-aliased `vision_act` (`225 → 103 MiB`) reuses engine `vision_transient_buf()` (`0 MiB` extra GPU scratch for `S<=4096`); MTP Sec4 `<=16 MiB` chunked streaming saves **`-492 MiB`** load peak; Commit `1e9bd4f` replaced the old per-snapshot `33–44 MiB` `SnapGuard` with a single pre-allocated **`4 MiB` (`kSnapChunkBytes`)** streaming `AlignedBuffer` (`snap_buf`) initialized before `seal()` (`-29..40 MiB` peak transient during KV/GDN save/load, zero post-`READY` `posix_memalign`/free).

### Live 100 ms `hwmon` Sustained Power & SCLK (`Performance` Profile)

Sampled at 100 ms from `/sys/class/drm/card1/device/hwmon/hwmon1/{power1_average,freq1_input}` and `gpu_busy_percent` strictly during steady-state active execution (`gpu_busy >= 75%`, trimmed endpoints):

| Workload | Steady Power | Mean SCLK (Median) | Thermal Regime | Sustained Compute / Efficiency |
| --- | ---: | ---: | --- | --- |
| **Decode `B=1`** (`short_code`, 300 tok) | **`38.2 W`** | **`2,663 MHz`** (`2,700 MHz`) | Fresh `40 W` PPT | `22.5–22.7 tok/s` (`~0.59 tok/J`; `21.2–22.0 tok/s` at `28–32 W` STAPM) |
| **Decode `B=2`** (real `3K×2K`, 98% busy) | **`36.1 W`** | **`2,470 MHz`** (`2,479 MHz`) | Fresh `40 W` PPT | `35.08 tok/s agg` (`0.97 tok/J`; `39.0 W / 2611 MHz` on short `72×71` @ `36.63 tok/s`) |
| **Decode `MTP`** (bare `--mtp`, `32K` ctx, `T=1.0`) | **`28.3–29.0 W`** | **`~2,200–2,373 MHz`** | Steady STAPM | **`45.9–46.9 tok/s` agg** (**`~1.5–1.65 tok/J`**, `>2×` vs plain; `36.2 W` cool PPT reaches `49.2` greedy / `46.3` `T=1.0`) |
| **Prefill `4K`** (`4,096` tok, `chunk=1024`) | **`40.2 W`** | **`2,326 MHz`** (`2,320 MHz`) | `40 W` PPT cap | **`13.86 TFLOPS`** sustained WMMA ceiling (`ridge = 173 FLOPs/B`); `815–826 tok/s` (`20.3 tok/J`) |
| **Prefill `16K`** (`16,384` tok, `chunk=1024`) | **`36.5 W`** | **`2,178 MHz`** (`2,240 MHz`) | `40 W → STAPM` | **`13.35 TFLOPS`** median WMMA ceiling; `727.2 tok/s` cold (`22.53 s`), `625.5 tok/s` back-to-back |

---

## 3. Trace-Driven Empirical MTP & `B=1`/`B=2` Optimization Study

Instead of tuning speculative parameters on short 128-token greedy synthetic fixtures, we captured two full realistic multi-turn coding-agent sessions via `chardx` (`pi 1.8.0` prompt & tools: `read`, `bash`, `edit`, `write`) on an isolated scratch copy of `/nixos-config` at **default production sampling (`temperature=1.0, top_p=0.95, top_k=20`, `--thinking high`)**:

- **Task 1 (Repository Technical Summary):** 8 multi-turn tool-use rounds inspecting hosts, modules, home-manager, and `pkgs/cdsb`, ending in a thorough technical summary — `37,076` final context tokens, **`6,349` generated tokens** (`750` `<think>`, `1,737` `<tool_call>`, `3,862` prose/markdown).
- **Task 2 (Targeted Nix Edit + Verification):** 5 multi-turn rounds (`read` `home/michael/programs/zsh.nix` → alphabetical `edit` adding `gs` and `la` → `read` verify → `bash` syntax check → explanation) — `2,266` final context tokens, **`677` generated tokens** (`78` `<think>`, `307` `<tool_call>`, `292` prose).
- **Combined real corpus:** **`7,026` generated tokens** across 13 real agent turns (`828` `<think>`, `2,044` `<tool_call>`, `4,154` assistant text).

### 3.1 Empirical Routed Expert Activations & Exact `Compact-v3` Byte Scaling

Using teacher-forced forward passes over the complete Task 1 + Task 2 sequences (verified against single-token `N=1` decode routing on 256 tokens × 40 layers: unique-expert-count delta `< 0.04` experts/layer = `< 0.12%`), we joined every routed expert ID `ridx[40][T][8]` with the exact Section 3 `Compact-v3` slab manifest (`10,240` experts, uniform mean `1.1815 MB` raw / `1.1887 MB` 16 KiB-aligned body).

**Hotness skew in `Compact-v3`:** Because `Compact-v3` allocates higher precision to hotter experts (`(S4_K, S5_K)` is `6.88%` of inventory yet `14.16%` of real activations = **`2.06×`** hotness ratio, whereas `(S2_E8P, S2_E8P)` is `15.00%` of inventory yet only `4.68%` of activations = **`0.31×`**), empirical `N=1` routed expert traffic is **`426.84 MB/tok`** raw (`+12.9%` above the `378.08 MB` uniform average; `<think>`: `448.97 MB`, prose: `428.71 MB`, `<tool_call>`: `414.09 MB`), placing empirical `B=1` total traffic at **`2.974 GB/tok`** (`26.90 tok/s` SOL at `80.0 GB/s`).

#### Intra-Sequence Window Sharing (`B=1` Verify Windows, `N = 1..16`, 7,026 Real Agent Tokens)

| Window $N$ | Empirical Unique / Layer | Uniform Coupon-Collector | Sharing vs Uniform | Exact Unique Expert Raw (MB) | 16K Body (MB) | Ratio vs $N=1$ | Mean Slab (MB/exp) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1` | `8.000` | `8.000` | `0.00%` | `426.84` | `429.14` | `1.000×` | `1.3339` |
| `2` | `12.835` | `15.750` | **`-18.51%`** | `680.68` | `684.36` | `1.595×` | `1.3259` |
| `3` | `16.836` | `23.258` | **`-27.61%`** | `889.72` | `894.55` | `2.084×` | `1.3211` |
| `4` | `20.343` | `30.531` | **`-33.37%`** | `1,072.12` | `1,077.96` | `2.512×` | `1.3175` |
| `5` | `23.481` | `37.577` | **`-37.51%`** | `1,234.57` | `1,241.30` | `2.892×` | `1.3145` |
| `6` | `26.340` | `44.403` | **`-40.68%`** | `1,382.05` | `1,389.60` | `3.238×` | `1.3117` |
| `7` | `28.967` | `51.015` | **`-43.22%`** | `1,517.03` | `1,525.33` | `3.554×` | `1.3093` |
| `8` | `31.400` | `57.421` | **`-45.32%`** | `1,641.64` | `1,650.64` | `3.846×` | `1.3070` |
| `10` | `35.794` | `69.638` | **`-48.60%`** | `1,865.82` | `1,876.08` | `4.371×` | `1.3032` |
| `12` | `39.705` | `81.104` | **`-51.04%`** | `2,064.34` | `2,075.73` | `4.836×` | `1.2998` |
| `16` | `46.491` | `101.962` | **`-54.40%`** | `2,406.69` | `2,420.02` | `5.638×` | `1.2942` |

#### Cross-Sequence `B=2` Expert Union (Task 1 × Task 2 Paired Across 8 Phase Offsets)

| $N_{\text{slot}}$ | Total $N_{\text{tot}}$ | `B=2` Unique / Layer | Uniform Coupon-Collector | Sharing vs Uniform | Exact Raw (MB) | Penalty vs Intra-Seq $N_{\text{tot}}$ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1` (plain `B=2`) | `2` | **`15.088`** | `15.750` | `-4.20%` | **`802.98`** | **`+17.56%`** |
| `2` (`K=1`) | `4` | `23.924` | `30.531` | `-21.64%` | `1,263.68` | `+17.60%` |
| `3` (`K=2`) | `6` | `30.928` | `44.403` | `-30.35%` | `1,625.41` | `+17.42%` |
| `4` (`K=3`) | `8` | `36.956` | `57.421` | `-35.64%` | `1,934.77` | `+17.69%` |
| `5` (`K=4`) | `10` | `42.238` | `69.638` | `-39.35%` | `2,204.33` | `+18.00%` |
| `6` (`K=5`) | `12` | `46.975` | `81.104` | `-42.08%` | `2,444.93` | `+18.31%` |

**Key physical finding:** Independent `B=2` sequences lack intra-sequence temporal locality, consistently requiring **`+17.4%–18.3%`** more unique experts than an intra-sequence verify window of the same total token count (`802.98 MB` for plain `B=2` → `3.496 GB / 2 tok = 1.748 GB/tok` → **`45.64 tok/s agg`** empirical DDR5-5600 SOL).

---

### 3.2 Empirical MTP Acceptance Curves (`K=8` Historical Trace Study, `T=1.0, top_p=0.95, top_k=20`)

In the original `54c4397` trace study, we ran fixed 8-step MTP drafting (`seed=42`) over 9 real multi-turn prompts spanning `1.1K` to `33.0K` context (`task1_t0, t1, t2, t7` + `task2_t0..t4`) for both **pure MTP (`--lookup 0`: 1,236 rounds, 2,829 tok)** and **MTP + suffix lookup (`--lookup 4`: 1,231 rounds, 3,063 tok, 147 lookup hits = 11.9%)**, logging exact per-round draft confidence, draft source, and accepted count:

| Trace | $p_1$ | $p_2$ | $p_3$ | $p_4$ | $p_5$ | $p_6$ | $p_7$ | $p_8$ | Survival $S_1 / S_2 / S_3 / S_4$ | $\mathbb{E}[A \mid K=8]$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| **Pure MTP (`--lookup 0`)** | `0.520` | `0.627` | `0.581` | `0.560` | `0.626` | `0.585` | `0.708` | `0.529` | `0.520 / 0.326 / 0.189 / 0.106` | `2.289` |
| **MTP rounds (`--lookup 4`)** | `0.511` | `0.614` | `0.591` | `0.532` | `0.579` | `0.597` | `0.541` | `0.550` | `0.511 / 0.314 / 0.185 / 0.099` | `2.229` |

- **By token region (`--lookup 4`):**
  - **`<tool_call>`** (`186` rounds, `720` tok): `28.0%` suffix-lookup hit rate averaging **`5.29` tok/round**; MTP rounds average **`3.32` tok/round** (`p1=0.657, p2=0.852, p3=0.680`).
  - **`<think>`** (`51` rounds, `121` tok): MTP rounds average **`2.27` tok/round** (`p1=0.571`).
  - **Assistant prose/markdown** (`994` rounds, `2,222` tok): `9.4%` suffix-lookup hit rate averaging **`3.89` tok/round**; MTP rounds average **`2.06` tok/round** (`p1=0.486, p2=0.578`).
- **Draft-head confidence calibration (`dconf` top-1 softmax prob vs actual acceptance at `T=1.0`):**
  - `[0.00, 0.20)`: `4.1%` · `[0.20, 0.40)`: `12.5%` · `[0.40, 0.60)`: `24.2%` · `[0.60, 0.75)`: `32.3%` · `[0.75, 0.85)`: `42.2%` · `[0.85, 0.92)`: `43.5%` · `[0.92, 0.97)`: `59.5%` · **`[0.97, 1.00]`: `89.0%`** (`41.9%` of all drafts!).
  - This empirical calibration now feeds `DraftCalibrator` (smooth `T^1.5` Platt interpolation across `T ∈ [0, 1.5]` + continuous rank-0 tail cap) and `DynamicMtpPolicy` (Dinkelbach cost-benefit frontier expansion + `TierC` `ExpertCostModel` over `M <= 16`), which superseded the legacy static `K=3` confidence cutoff in Commits 3, 7, and 10.

---

### 3.3 Verify Window & MTP Kernel Scaling (`M = 1..16`, Commits 2, 4, 8, 9)

Measured via `--bench-window` (`--reps 10`, `--ple-io direct`, `untracked_allocs=0`) after Commit 2 (`9982c20`: `STRATA_Q4_WMMA_MIN_N=5`, hybrid persistent routed MoE `k_moe_v3_i8_dot4` + `k_moe_v3_64xsmall`, `xr_i8` reuse, `k_halo_gdn_verify_bf16x2_c64`, `verify_union_wmma` `N>=5`, `ConcurrentScope` overlap) and Commit 4 (`fd80538`: RecoverSSM Cached-`u_t` single-pass GDN commit):

| Window $N$ | `1` (plain) | `2` | `4` | `5` | `6` | `7` | `8` | `9` | `12` | `16` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`short_code` verify (ms)** | **`43.83`** | `50.86` | `61.25` | `64.43` | **`68.39`** | `71.63` | **`74.12`** | `78.30` | `84.91` | **`93.93`** |
| **`code_edit` verify (ms)** | `44.25` | — | — | — | `74.58` | `78.74` | **`82.27`** | `86.50` | — | **`106.43`** |
| **`prefill_4k` (`4K` ctx) verify (ms)** | `45.13` | **`53.13`** | `68.08` | — | **`73.39`** | — | **`81.65`** | — | `96.74` | `108.15` |
| **vs pre-Commit-2 (`54c4397`)** | `-4.0%` | `-5.7%` | `-7.1%` | `-9.9%` | **`-10.8%`** | `-12.1%` | **`-18.0%`** *(4K: **`-24.5%`**, `+32.4%` speed)* | `-19.9%` | `-20.8%` | **`-20.9%`** |

- **Additional Commit 8 & 9 per-round wins:**
  - **Adaptive `16K` sparse `S8_K` draft head (`k_s8f_q8_halo_idx`, Commit 8):** Reads `tgt->head[d_head_ids[r]]` directly (`0 MiB` head copy, `32.75 MiB` read/step): **`0.491 ms` (`69.9 GB/s`)** at `b=1`, **`0.535 ms` (`64.2 GB/s`)** at `b=4`, eliminating the old `36 MiB` `head_q4` copy (`-65 MiB` total pool RAM with shrunken `emb_dev`).
  - **Target `lm_head` `N=5..7` GEMV (`STRATA_HALO_Q4_HEAD_GEMV_NMAX=7`, Commit 8):** Saves **`-0.64 ms`** at `N=5`, **`-0.50 ms`** at `N=6`, **`-0.32 ms`** at `N=7` (`7.02 / 7.18 / 7.40 ms` vs WMMA `7.66–7.72 ms`), while keeping `N>=8` on WMMA.
  - **Zero-spill exact radix GPU sampler (`k_spec_block_topk_radix` + 2-warp k-way merge, Commit 8):** **`0.115 ms`** (`K=1`), **`0.254 ms`** (`K=20`), **`0.260 ms`** (`K=64`) at `V=248,320, N=6` — **O(1) in `top_k`**, `~11×` faster at `top_k=64`, `priv=0 spill=0` (down from `592 B / 528 B` VGPR spills).
  - **Commit 9 occupancy & QSA LDS wins:** Non-persistent 2D `k_moe_v3_64xsmall` (`+25%` occupancy `8->10 w/S` on `C=5,6 NQ=2`, `+1.6–2.6%` prefill); single-read LDS-cached `block_topk_lds_kernel` (`<=33.8K` ctx, `31 VGPR`, `0` spills: **`-1.62%`** `4K->8K` prefill / **`-2.15%`** `8K` decode).
  - **`TierC` `ExpertCostModel` (Commit 3):** LODO-CV across 6 held-out domains achieves **`24.5` MAE (`R²=0.616`)** sequential and **`24.3` MAE (`R²=0.590`)** on 50/50 splits (vs `148.2` uniform coupon-collector), leveraging Section 2 `embed_lookahead_L0_L5_s8k` (`50.8%` L0 top-8 recall) + `5 KiB` committed `ridx` feedback.

---

### 3.4 Default Dynamic MTP, Multilingual Adaptive Vocab & Phase-Dependent Sampling

#### A. Bare `--mtp` (`32K` Default Ctx, Zero Tuning Flags, `Q4_TRAP_HOST_ALLOC=1`, `gpu_u=0 host_u=0`)

4-prompt suite (`short_code`, `short_math`, `code_edit`, `prefill_4k`, `gen=128/32`) on Commits 8–9 (`14,932 / 18,432 MiB` pool, `14.75–14.76 GiB` peak true OS RAM):

| Mode / Thermal Envelope | `short_code` | `short_math` | `code_edit` | `prefill_4k` | **Agg / Geomean** |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Greedy (`T=0`)** — C8 (`36.2 W` PPT) / C9 (`28.9 W` STAPM) | `36.00` *(C8 `40.43`)* | `40.44` | **`115.48–122.47`** | **`53.57`** | **`49.17 / 54.78`** *(C9 STAPM: **`46.84 / 50.56`**)* |
| **`T=1.0, top_p=0.95, top_k=20`** — C8 PPT / C9 STAPM | **`42.08`** | `35.60` | **`101.05`** | `27.29` | **`45.89 / 45.08`** *(C9 STAPM: `44.47 / 43.85`)* |
| **`T=1.0, top_p=0.95, top_k=64`** — C8 PPT / C9 STAPM | `39.49` | `36.92` | **`100.74`** | **`31.58`** | **`46.30–46.85 / 46.41–46.51`** *(O(1) in `K`!)* |

*(Compared against the pre-Commit-8 dynamic baseline on the identical 4-prompt suite: Commit 8's adaptive `16K` S8_K draft vocab + `lm_head` `N=5..7` GEMV + zero-spill radix sampler lifted `T=1.0 K=20` by **`+19.6%` agg / `+27.1%` gm** and `T=1.0 K=64` by **`+24.0%` agg / `+34.9%` gm** while saving `-65 MiB` pool RAM. Opt-in `--mtp-tree` at `8K` ctx hits `14,611 MiB` pool / `14.41 GiB` true OS RAM and up to `119.59 tok/s` greedy `code_edit`.)*

#### B. High-OOV / Multilingual Adaptive `16K` S8_K Draft Vocab (`--mtp-vocab-file` Snapshot, Commit 8)

Tokens `>= 32,768` were completely blind to the old naive `0..32767` Q4 draft head (`78%` OOV on high-ID non-ASCII corpora, `35%` OOV on moderate-OOV multilingual corpora). With Commit 8's sparse `16K` adaptive `S8_K` vocab (Turn-1 post-prefill warm-seed + committed-LRU OOV promotion + persisted snapshot):

| Workload | Pre-Commit-8 (32K Q4) | Commit 8 Adaptive 16K S8_K | Delta |
| --- | ---: | ---: | ---: |
| **High-OOV non-ASCII `T=0`** (Turn 1 → Turn 2 → Snapshot Turn 1) | `21.68` / `28.05` / `21.68` | **`23.85`** / **`29.29`** / **`28.94`** | **`+10.0%`** / `+4.4%` / **`+33.5%`** |
| **High-OOV non-ASCII `T=1.0, K=64`** (Turn 1 → Turn 2) | `20.52` / `24.33` | **`23.70`** / **`32.42`** | **`+15.5%`** / **`+33.3%`** |
| **Multilingual domain shift `T=0`** (Turn 2) | `24.78` | **`29.66`** | **`+19.7%`** |
| **Multilingual domain shift `T=1.0, K=64`** (Turn 1 → Turn 2) | `20.98` / `24.38` | **`21.69`** / **`27.48`** | `+3.4%` / **`+12.7%`** |

#### C. Phase-Dependent Temperature Switching (`T=1.0 / 0.3 / 0.7`, Commit 10)

Empirical 156-run study (`29.0 W / 72–73°C` steady STAPM) establishing why `<think>` stays at `T=1.0` (only `T=1.0` passed `4/4` math logic without arithmetic traps or `8×–10×` overthinking blowups, and `presence_penalty=1.5` incurred a `-11.4% to -15.7%` MTP draft-target rejection tax) while dropping to `T=0.3` outside `<think>` accelerates every post-`</think>` phase with `100%` pass rate and `0` loops/language drift:

| Phase / Mode | Active Sampling (`DECODE`) | Measured Throughput (`29 W` STAPM ABBA) | Gain vs Uniform `T=1.0` |
| --- | --- | ---: | ---: |
| **`<think>...</think>`** | `temp=1.0, top_p=0.95, top_k=20` | Baseline (`4/4` exact math, `0` overthinking) | Preserves CoT quality |
| **`<tool_call>` (`edit` / `write`)** | `post_temp=0.3` | `49.62 → 52.36` *(edit)* · `45.30 → 52.00` *(p=0.80)* · `37.81 → 39.14` *(write)* | **`+3.5%` to `+14.8%`** (`12/12` valid) |
| **Post-`</think>` Final Code** | `post_temp=0.3` | `70.85 → 90.91` *(sketch)* · `62.56 → 68.90` *(600-tok, `12/12` unit PASS)* | **`+10.1%` to `+28.3%`** |
| **Post-`</think>` Final Prose** | `post_temp=0.3` | `27.04 → 29.16` (`E[acc] 1.79 → 2.01`, `rep8=0.000`) | **`+7.8%`** |
| **Weighted 13-Turn `chardx` Mix** | `1.0` in-think / `0.3` post-think | `35.16 →` **`37.74 tok/s`** *(post-`</think>` only: `+8.4–8.8%`)* | **`+7.4%` E2E** |
| **Non-Thinking (`effort=off`)** | `temp=0.7, top_p=0.80, top_k=20` | Matches official Qwen4 non-thinking card; `DynamicMtpPolicy` auto-adapts | Zero manual flags |

---

### 3.5 `B=2` Measured Performance & Projected `B=2 + MTP` Analysis

Combining measured `B=2` parameterized AQL replay (`36.63 tok/s agg` short `72×71`; `35.08 tok/s agg` real `3K×2K` Task 1 × Task 2) with the `+17.5%` cross-sequence expert union penalty (`§3.1`) and `54c4397`'s faster `T_verify(4..8)` scaling (`T=1.0`, `3K` ctx):

| Configuration | Status | $N_{\text{tot}}$ | Cross-Slot $B_{\text{exp}}$ (MB) | Verify + MTP (ms) | $\mathbb{E}[A_{\text{agg}}]$ | Aggregate Throughput | DDR5-5600 SOL |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `B=2` plain (short `72×71`) | **Measured** | `2` | `~803` | `54.60 + 0.00` | `2.000` | **`36.63 tok/s agg`** | `45.64 tok/s` (`80%`) |
| `B=2` plain (real `3K×2K`) | **Measured** | `2` | `802.98` | `57.01 + 0.00` | `2.000` | **`35.08 tok/s agg`** | `45.64 tok/s` (`77%`) |
| `B=2 + MTP K=1` (fixed) | *Projected* | `4` | `1,263.68` | `72.07 + 4.80` | `3.043` | **`~39.6 tok/s agg`** | `59.71 tok/s` |
| `B=2 + MTP K=2` (fixed) | *Projected* | `6` | `1,625.41` | `83.92 + 7.96` | `3.695` | **`~40.2 tok/s agg`** | `64.97 tok/s` |
| `B=2 + MTP K=3` (fixed) | *Projected* | `8` | `1,934.77` | `98.64 + 11.11` | `4.073` | `~37.1 tok/s agg` | `65.56 tok/s` |
| `B=2 + MTP K=2, τ=0.60` (per-slot gated) | *Projected* | `4.99` avg | `~1,440` | `~79.0 + 7.2` | `3.576` | **`~41.5 tok/s agg`** | `~64.0 tok/s` |

With `N=6` verify cut by `-7.5 ms` and `N=8` cut by `-16.6 ms` at `54c4397` (and cut even further by Commits 2/4/Phase-2 — e.g. `short_code N=6/8` down to `68.4 / 74.1 ms` at C4), the table above is a conservative historical `54c4397` projection; fixed `B=2 + MTP K=2` (`~40.2+ tok/s agg`) overtakes `K=1` (`~39.6 tok/s`), and per-slot confidence-gated `K=2, τ=0.60` projects **`~41.5+ tok/s agg`** (`+18%` over real `3K×2K` plain `B=2`).

---

### 3.6 Cached Delta Prefill Scaling (`pos0 = 4096`, `N = 1..1024`)

Measured via `SLOT_FORK 0 1` + `PREFILL 1 <N tokens>` + `SLOT_RESET 1` over a cached `4,096`-token KV/GDN prefix (`5` timed reps + `1` warmup per `N`, quiet `Performance` profile, `54c4397`):

#### Roofline Trajectory (`N = 16, 32, 64, 128, 256, 512, 1024` at `pos0 = 4096`)

| Delta $N$ | Median (ms) | Min (ms) | Throughput | Empirical U/L (est. $N>16$) | Active Bytes $B_{\text{tot}}$ | AI (FLOPs/B) | Compute (GFLOP/s) | Eff. BW (GB/s) | % Ceiling |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`16`** | **`116.7`** | `114.6` | **`137.1 tok/s`** | `46.5` *(emp.)* | `4.89 GB` | `19.8` | **`831`** | `41.9` | `52.4%` BW |
| **`32`** | **`157.2`** | `156.4` | **`203.6 tok/s`** | `69.1` | `6.04 GB` | `31.9` | **`1,228`** | `38.4` | `48.0%` BW |
| **`64`** | **`214.9`** | `211.5` | **`297.8 tok/s`** | `99.8` | `7.53 GB` | `51.1` | **`1,792`** | `35.0` | `43.8%` BW |
| **`128`** | **`292.3`** | `290.5` | **`437.9 tok/s`** | `138.2` | `9.33 GB` | `82.5` | **`2,631`** | `31.9` | `39.9%` BW |
| **`256`** | **`459.2`** | `457.4` | **`557.5 tok/s`** | `180.3` | `11.23 GB` | `136.9` | **`3,347`** | `24.5` | `30.6%` BW |
| **`512`** | **`755.4`** | `752.8` | **`677.8 tok/s`** | `218.2` | `12.90 GB` | `238.1` | **`4,068`** | `17.1` | `29.4%` PPT |
| `1024` | `1,335.5` | `1,334.9` | `766.8 tok/s` | `243.3` | `14.01 GB` | `438.5` | `4,601` | `10.5` | `33.2%` PPT |

#### Small & Non-Power-of-2 Cliff Verification (`pos0 = 4096`, Strictly Monotonic Across All Sizes)

| Delta $N$ | `1` | `2` | `4` | `5` | `6` | `8` | `9` | `15` | `24` | `48` | `63` | `65` | `100` | `127` | `129` | `243` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Median (ms)** | `47.1` | `53.3` | `61.7` | `67.4` | `73.4` | `86.0` | `94.9` | `113.9` | `139.8` | `193.7` | `205.4` | `224.5` | `266.0` | `290.7` | `322.8` | `447.7` |
| **Throughput (tok/s)** | `21.2` | `37.5` | `64.8` | `74.2` | `81.7` | `93.0` | `94.8` | `131.7` | `171.7` | `247.8` | `306.7` | `289.5` | `375.9` | `436.9` | `399.6` | `542.8` |

All non-power-of-2 cliffs present prior to `eff266f`/`54c4397` (such as `N=15` at `235 ms`, `N=63` at `452 ms`, and `N=127` at `521 ms` — `2.06×–2.20×` slower than current) were eliminated via: (1) grouped Q8 MoE dedup for `N = 2..4` and BF16/INT8 WMMA MoE from `N >= 5`, (2) lowering `run_hc_prefill_halo_impl` and `dense_gemm` WMMA to `d_wmma_min_n() = 5` (with `gdn_run_prefill_y16` and `k_halo_s8_rows_tok` at `N >= 9`, zero `(N & 63)` restrictions; in Phase-2 `pm_dispatch.hpp`, unified `QuantGemvEngine` raises the dense `S8_K` WMMA crossover analytically to `N >= 25` to eliminate `N=5..16` WMMA padding waste), (3) `64×128` head + small-`NQ` tail slicing for `N > 128` with `1..64` remainders, (4) `launch_verify_union_attn` for `N = 2..16`, and (5) barrier-free KFD AQL concurrent dispatch. Prefill compute column uses `6.01 GFLOPs/tok` (`2K` sparse QSA; decode/verify incl. `lm_head` is `6.70–7.03 GFLOPs/tok`). The remaining `+30.5 ms` step from `N=128 → 129` reflects the physical second pass over `~1.88 GB` of dense weights at `~62 GB/s`. *(Extended `N=16..2048` sweep incl. non-pow2 `17, 31, 33, 63, 65, 127, 129, 192, 193, 1000, 1025, 1200, 1536, 2000` is automated by `bench/e2e/bench_roofline.py` in §6.)*

---

## 4. Quiet `Performance` Fixture Scorecard (`bench_qwen4.py`)

### `plain` (`1×8K`/`1×20K`, AQL graph replay)

| Case | Prompt Tokens | Prefill (tok/s) | TTFT | Decode (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| `short_code` | 72 | **`325.5`** | **`0.22 s`** | **`22.5–22.6`** |
| `short_math` | 71 | **`334.1`** | **`0.22 s`** | **`22.5–22.6`** |
| `code_edit` | 1,172 | **`732.5`** | **`1.60 s`** | **`22.5–22.7`** |
| `prefill_1k` | 1,024 | **`821.2`** | **`1.25 s`** | **`22.1`** |
| `prefill_4k` | 4,096 | **`826.1–866.9`** | **`4.7–4.96 s`** | `21.7` |
| `cached_turn2` | `231` (+`4,108` reused) | **`485.1`** | **`0.48 s`** | `21.6` |
| `prefill_16k` | 16,384 | **`720.6`** | **`22.74 s`** | `21.3` |

### `mtp` Controlled 4-Arm A/B (`1×8K`, Commit 3) & Current Bare `--mtp` (`1×32K`, Commits 8–9)

| Configuration | `short_code` | `short_math` | `code_edit` | `prefill_4k` | **Agg / Geomean** | Pool / Peak OS RAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Historical static MTP3 (`1×8K`, `T=0`, Commit 2) | `37.93` | `41.82` | `78.73` | `35.97` | `41.98 / 40.71` | `14,806M / 14.63 GiB` |
| Dynamic linear (`1×8K`, `T=0`, Commit 3) | `39.79` | `44.53` | `116.98` | `44.13` | `45.51 / 46.61` | `14,809M / 14.64 GiB` |
| Opt-in `--mtp-tree` (`1×8K`, `T=0`, Commit 8) | **`41.34`** | `43.03` | **`119.59`** | `44.71` | `46.19 / 47.46` | **`14,611M / 14.41 GiB`** |
| **Current bare `--mtp` (`1×32K`, `T=0`, C8 PPT / C9 STAPM)** | `36.00–40.43` | `40.44` | **`115.48–122.47`** | **`53.57`** | **`46.84–49.17 / 50.56–54.78`** | **`14,932M / 14.75 GiB`** |
| **Current bare `--mtp` (`1×32K`, `T=1.0 K=20/64`, C8/C9)** | **`39.49–42.08`** | `35.60–36.92` | **`100.74–101.05`** | `27.29–31.58` | **`45.89–46.85 / 45.08–46.51`** | **`14,932M / 14.75 GiB`** |

*(Note: in default fast-form `STRATA_HALO_Q4=2` mode, `N >= 2` grouped Q8_1 / BF16 WMMA MoE uses a slightly different reduction order than `N=1`, causing occasional 1-ULP tie breaks on near-tied greedy logits; lossless zero-spill GPU radix rejection sampling holds under all temperatures, and `STRATA_HALO_Q4_EXACT=1` / `STRATA_EXACT=1` enforces strict bit-identity across plain, linear MTP, and `--mtp-tree`.)*

---

## 5. Accuracy & Live `chardx` E2E Verification

- **Teacher-forced logits (`bench/e2e/tf_jobs.jsonl`, 192 positions across `code_edit`, `prefill_1k`, `prefill_4k`, `--chunk 1024 --kv int8`):**
  - `avg_nll = 3.7541–3.7556`, perplexity `42.70–42.76`, **`mean_kl = 0.1879–0.2025`**, **`top1_match = 88.02–88.54%`**, `any_nan = false`.
  - **Bit-exact refactor parity:** Commit 5 (`ALIAS=1` vs `ALIAS=0`) and Commit 9 (`d8a2f7b` vs `480e983`) are **192/192 top-1 bit-identical** (`mean_kl = 0.0`, `max_kl = 0.0`, `R39 max_abs_diff = 0.00000000`, `any_nan = false`).
  - `STRATA_KFD_CONCURRENT=1` vs `STRATA_KFD_CONCURRENT=0` and `MOE_HYB=1` vs `0` (`chunk=8`): **100% bit-identical** (`mean_kl = 0.0`).
- **Live phase-dependent `--serve` & `chardx` E2E (`Q4_TRAP_HOST_ALLOC=1`, `gpu_u=0 host_u=0`):**
  - Idle `chardx` daemon footprint: `12.5–13.2 MiB` RSS / `8.1–9.4 MiB` PSS (`1.84 MiB` anon PSS, lazy tokenizer).
  - Cold load + `/v1/engine/progress` SSE: **`~6.1 s`** wall (zero 16.1% stall; `94` monotonic updates across `idle → init → trunk → engine → experts → mtp → ready`), live engine RAM **`14.75 GiB`** at 32K default ctx, with `POST /v1/engine/unload` immediately reclaiming **`~14.75 GiB`**.
  - Commit 10 live `--mtp --serve` smoke: `T=1.0 → 0.3` phase transition (`</think>` mid-run, `41.92 tok/s`), `T=1.0 → 0.0` `32/32` bit-identical to greedy post-window, non-MTP `spec=0` `28/28` exact in-think + `20/20` bit-identical greedy post-`</think>`, and non-thinking `T=0.7 / top_p=0.80` (`28.17 tok/s`), all with `untracked_allocs=0 host_untracked_allocs=0`.

---

## 6. Phase-2 Post-Merge Re-Benchmark Scorecard

Measured in a single thermally-gated 5-burst pass on `main @ b892bb0` (`bench/e2e/bench_roofline.py` + `bench/e2e/bench_harness.py`, serialized via `scripts/with_gpu_lock.sh`, `hwmon1` cooldown gates `<= 58 °C / <= 8 W`, `Q4_TRAP_HOST_ALLOC=1` enforced throughout with `untracked_allocs=0 host_untracked_allocs=0`). Regenerated publication SVGs are committed at [`assets/roofline.svg`](../assets/roofline.svg) and [`assets/hardware_usage.svg`](../assets/hardware_usage.svg).

### 6.1 HSACO Build, Determinism & Parity Gate

- **Build / HSACO (`tools/audit_hsaco.py`):** **34 TUs, 506 GPU kernels, `2,050.2 KiB` GPU `.text`, `755.0 KiB` `.hip_fatbin` (`-29.8%`), `3.64 MiB` (`3,819,328 B`) binary, `0` VGPR/private spills, max VGPR `128`, max TU `7.28 s` (total `70.87 s`).**
- **Tests & Parity:** `ctest` **10/10 PASS (0.69 s)** (`8` CPU + `2` GPU); `prefill_1k` (`N=1024`) repeat determinism **`R39 max_abs=0.0, cos=1.00000000`**; `short_code` / `prefill_1k` / `after_len_delta` **100% `Plain == Linear == Tree`** greedy identity; multi-turn EOS `pos=1115` exact across all 3 modes; `harness_roundtrip_test.py` **PASS** (`32/32`, `16/16`, `8/8`, `.tok`, `SUFFIX_SEED`, `STATS`, `0/0` allocs).

### 6.2 Burst 1 — Verify Windows `M=1..8` (40 W PPT, Median ms / IQR ms)

| Mode / Regime | M=1 | M=2 | M=3 | M=4 | M=5 | M=6 | M=7 | M=8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pos0=128` Lin Greedy (`43.7 W, 2700 MHz`) | `44.56` | `56.49` *(0.91)* | `63.38` *(1.49)* | `69.03` *(0.99)* | **`65.53`** *(0.55)* | `70.58` *(0.61)* | `74.33` *(1.18)* | `78.61` *(1.62)* |
| `pos0=128` Tree Greedy (`2×2 / 3×2 / 4×2`) | — | — | — | `73.49` *(+4.46)* | — | `75.00` *(+4.42)* | — | `85.23` *(+6.62)* |
| `pos0=128` Lin Sampled `T=1 K=20` (`36.6 W, 2555 MHz`) | `44.90` | — | — | `72.81` | — | `74.07` | — | `84.15` |
| `pos0=128` Tree Sampled `T=1 K=20` | — | — | — | `77.76` | — | `79.10` | — | `90.54` |
| `pos0=4096` Lin Greedy (`37.3 W, 2220 MHz`) | `45.98` | `58.26` | `68.23` | `73.08` | **`69.25`** | `74.49` | `79.15` | `84.38` |
| `pos0=4096` Tree Greedy | — | — | — | `77.14` *(+4.06)* | — | `78.74` *(+4.25)* | — | `90.35` *(+5.97)* |

### 6.3 Burst 2 — 29-Point Cached Delta Prefill `N=16..2048` at `pos0=4096`

- **`--chunk 1024`** (`4K` base `5275.3 ms = 776.5 tok/s`, `trueOS = 14.191 GiB`, `used = 14,354 / scratch = 193 MiB`, `allocs = 0/0`):

| `N` (`*` = pow2) | `ms` | `tok/s` | `N` (`*` = pow2) | `ms` | `tok/s` | `N` (`*` = pow2) | `ms` | `tok/s` |
| --- | ---: | ---: | --- | ---: | ---: | --- | ---: | ---: |
| `16*` | `133.6` | `119.8` | `96` | `281.1` | `341.5` | `512*` | `876.8` | `583.9` |
| `17` | `156.5` | `108.6` | `100` | `298.2` | `335.3` | `768` | `1085.8` | `707.3` |
| `24` | `175.7` | `136.6` | `127` | `338.4` | `375.3` | `1000` | `1375.7` | `726.9` |
| `31` | `213.9` | `144.9` | `128*` | `337.0` | `379.8` | **`1024*`** | **`1399.2`** | **`731.8`** |
| `32*` | `215.7` | `148.4` | `129` | `362.4` | `356.0` | `1025` | `1525.8` | `671.8` |
| `33` | `237.6` | `138.9` | `192` | `440.7` | `435.7` | `1200` | `1954.9` | `613.8` |
| **`48`** | **`204.5`** | **`234.7`** | `193` | `461.6` | `418.1` | `1536` | `2377.5` | `646.1` |
| `63` | `232.0` | `271.6` | `243` | `519.7` | `467.6` | `2000` | `2981.7` | `670.8` |
| `64*` | `234.9` | `272.5` | `256*` | `530.1` | `482.9` | `2048*` | `3029.5` | `676.0` |
| `65` | `245.2` | `265.1` | `384` | `706.2` | `543.8` | | | |

- **`--chunk 2048`** (`4K` base `5217.4 ms = 785.1 tok/s`, `trueOS = 14.378 GiB`, `used = 14,531 / scratch = 366 MiB`, `allocs = 0/0`):
  - `N=1025`: **`1432.3 ms` (`715.6 tok/s`, `+6.5%`)** | `N=1536`: **`2167.7 ms` (`708.6 tok/s`, `+9.7%`)** | `N=2048`: **`2838.0 ms` (`721.6 tok/s`, `+6.7%`)**.

### 6.4 Bursts 3 & 4 — Drafting Scaling (`--bench-draft`), `MTP_BITS=8` vs `4` A/B & Linear vs Tree E2E (`gen=128`)

| Drafting Op (`46.2 W ~2640 MHz`, `24K` adaptive S8_K) | `MTP_BITS=8` (`Q8_G64`) | **`MTP_BITS=4` (`Q4_G64`, default)** | Delta |
| --- | ---: | ---: | ---: |
| `seed_root` | `0.930 ms` | `0.957 ms` | `+2.9%` |
| `frontier b=1 / b=2 / b=3 / b=4` | `2.011 / 2.561 / 2.845 / 3.075 ms` | **`1.702 / 2.214 / 2.790 / 2.881 ms`** | **`-15.4% / -13.5% / -1.9% / -6.3%`** |
| `refresh_linear N=2 / 4 / 6 / 8` | `2.458 / 2.840 / 3.358 / 3.811 ms` | **`2.138 / 2.684 / 3.218 / 3.560 ms`** | **`-13.0% / -5.5% / -4.2% / -6.6%`** |
| `refresh_tree N=4 / 6 / 8` | `2.893 / 3.433 / 3.816 ms` | **`2.758 / 3.270 / 3.572 ms`** | **`-4.7% / -4.7% / -6.4%`** |

| E2E Arm (`gen=128`, `8K` ctx) | `trueOS` | Greedy `T=0` (`non-edit gm` / `all` / `code_edit`) | Sampled `T=1.0 K=20` (`non-edit gm` / `all` / `code_edit`) | Phase `1.0 → 0.3` (`agent_think_tool`) |
| --- | ---: | --- | --- | ---: |
| `plain_b1` (`41.3 W, 2700 MHz`) | `14.06 GiB` | `22.40` / `22.42` / `22.46` | — | — |
| `linear_q8` (`MTP_BITS=8`) | `14.47 GiB` | `40.14` (`1.79×`) / `49.73` / `76.33` | `37.78` (`1.69×`) / `51.09` / `93.39` | **`41.39`** (`1.85×`, `avg_n=7.67`, `acc=0.8348`) |
| `tree_q8` (`--mtp-tree`, `MTP_BITS=8`) | `14.48 GiB` | `39.77` / `49.40` / — | `35.69` / `48.50` / — | `41.40` (`avg_n=7.67`, `acc=0.8348`) |
| **`linear_q4_ab` (`MTP_BITS=4`, default)** | **`14.45 GiB`** | **`40.26` (`+0.3%`)** / `49.54` / — | **`38.55` (`+2.0%`)** / **`51.38`** *(math `37.70` vs `35.25`)* | — |

- **A/B Verdict:** `STRATA_HALO_Q4_MTP_BITS=4` (`Q4_G64`) wins drafting (`-4.2%..-15.4%`) and E2E (`+0.3%` T=0, `+2.0%` T=1.0 non-edit) with ~26–33 MiB lower footprint and zero acceptance drop — **promoted to default (`4`) on `main`** (with `VerifyCostModel` trunk latency updated for Q4 vs Q8: `1.702` vs `2.011 ms` `frontier b=1`; pass `STRATA_HALO_Q4_MTP_BITS=8` to opt into Q8). Linear MTP (`--no-mtp-tree`) beats `--mtp-tree` on `T=1.0 K=20` (`37.78` vs `35.69`) due to `+4.1–6.6 ms` tree verify overhead and ties on `phase_1_03` (`41.39` vs `41.40`), confirming `--no-mtp-tree` as default.

### 6.5 Burst 5 — Real Harness IPC (`bench_harness.py`, `--max-ctx 32768`, `Q4_TRAP_HOST_ALLOC=1`)

- **Telemetry & Footprint:** `38.05 W` mean (`40W_PPT`), `2313 MHz` median SCLK, `79 °C` median / `85 °C` max; cold load **`6.16 s`** (`93` monotonic `LOAD_PROGRESS` ticks); `trueOS = 14.78 → 14.80 GiB` (`used=14,950 MiB`, `weights=13,898`, `gdn=112`, `scratch=231`, `alloc_gate_ok=True`).
- **Headline & Live `STATS`:** **Agent Weighted = `30.08 tok/s`**, **Non-Edit Geomean = `29.90 tok/s`**; Session `STATS`: **`mean_decode_tps=28.68`**, **`mean_prefill_tps=657.27`**; Live mid-`DECODE` `STATS` verified at token 16 (`phase=decode, cur_tps=36.06, mean_decode_tps=38.44, mean_prefill_tps=426.16`).

| Harness Case | Prefill (`tok/s`) | Decode (`tok/s`) | Notes |
| --- | ---: | ---: | --- |
| `agent_turn1_think_phase` | `426.2` | **`36.58`** | Phase `1.0 → 0.3`, `avg_n=7.33`, `acc=0.7982`, coherent `<think>` |
| Cached tool deltas (`128 / 512 / 1536`) | `385.5 / 678.7 / 727.9` | `27.50 / 24.36 / 28.04` | Multi-turn cached prefix continuation |
| `short_tool_call` (48 tok) | `437.0` | **`44.80`** | `avg_n=6.36`, `acc=0.8140` |
| `ctx4k_snapshot_and_decode` | `716.3` | `25.70` | `GDN_SAVE 34.74 MB / 54.16 ms` (`.tok=True`), `GDN_LOAD 5.91 ms`; `KV_SAVE 64p 48.50 MB / 67.68 ms`, `KV_LOAD 26.75 ms` |
| `ctx16k_decode_128` | `654.8` *(25.02 s)* | **`27.02`** | `acc=0.6042` at 16K context |
| `oov_domain_shift` (`Q4AVEMA2` `496,704 B`) | — | `29.47 → 25.28 → 28.71` | Valid `Q4AVEMA2` magic; warm restart cut `plain_fb` `4 → 1` |
| `parallel2_slot_fork` (`--parallel 2`, `14.59 GiB`) | `772.7` *(base 3K)* | **`32.69` (`B=2`) / `41.42` (solo `spec=1`)** | CoW `SLOT_FORK` `48` shared pages; solo `avg_n=6.0`, `acc=0.7816`, `alloc_ok=True` |

### 6.6 Post-Sweep Performance-Model Calibration Updates (Landed on `main`)

The 29-point Burst 1–2 sweep exposed three model-vs-hardware discrepancies immediately calibrated into `pm_cost_model.hpp`, `pm_calibrated_gfx1103.hpp`, `pm_dispatch.hpp`, and `q4_engine.cu`:
1. **Dense `Dot4Nt4` weight re-reads (`N=17..33` cliff, `237.6 → 204.5 ms` at `N=48`):** Modeled `ceil(N / 8)` Y-block weight re-reads with GL2 reuse discount in `pm_cost_model.hpp`, lowered `kDenseS8WmmaMinN` (`25 → 17`), and synced `kDensePareto` `est_lds` to actual `quant_wmma_engine.cuh` sizes (`10.6 / 12.8 / 17.0 / 25.5 KiB`).
2. **Non-pow2 hybrid tail selection (`N=129: +25.4 ms`, `N=193: +20.9 ms`):** Updated `select_dense_plan` to evaluate hybrid `bulk + dot4` tails across all candidate WMMA `bn` tiles (`64*k + rem` / `128*k + rem`, `rem in 1..8`) instead of only the padded winner.
3. **`M=4` vs `M=5` verify inversion (`69.03` vs `65.53 ms` at `pos0=128`; `73.08` vs `69.25 ms` at `pos0=4096`):** Lowered `try_moe_v3` verify threshold in `q4_engine.cu` from `N >= 5` to `N >= 4`.

---

## 7. Reproducing

```bash
# CPU & GPU unit tests + HSACO spill/kernel gate
ctest --test-dir build/engine --output-on-failure
python3 tools/audit_hsaco.py
Q4_TRAP_HOST_ALLOC=1 ./build/engine/qwen4-engine --mtp-q4-selftest
Q4_TRAP_HOST_ALLOC=1 ./build/engine/qwen4-engine --model /path/to/Compact-v3.strata --ple-gguf /path/to/PLE-Q4.gguf --tree-selftest
Q4_TRAP_HOST_ALLOC=1 python3 engine/tests/harness_roundtrip_test.py --snap-dir /tmp

# Thermally-gated roofline + drafting + harness benchmark pass & SVG regeneration
./scripts/with_gpu_lock.sh python3 bench/e2e/bench_roofline.py --out bench/e2e/results/roofline.json
./scripts/with_gpu_lock.sh python3 bench/e2e/bench_harness.py --out bench/e2e/results/harness.json
python3 bench/e2e/plot_roofline.py \
  --roofline-json bench/e2e/results/roofline.json \
  --harness-json bench/e2e/results/harness.json \
  --roofline-svg assets/roofline.svg \
  --hw-svg assets/hardware_usage.svg
```

---

## 8. Historical Reference (Git Commits Only)

Prior phase measurements and pre-KFD ROCm baselines are not retained in the working tree; inspect them directly in git history if needed:

| Commit | Milestone |
| --- | --- |
| `59f1f00` | Pre-KFD ROCm 7.2.4 baseline (includes historical `phase2_stock` / `phase4_integrated` / `phase5_opt` / `phase5b_prefill` artifacts and phase benchmark docs) |
| `923b452` | Per-process `smaps_rollup`, `fdinfo` DRM, and `MEM_STATS` benchmark profiler |
| `6b46835` | `LOAD_PROGRESS` IPC and R1/R2 zero-perf-loss `StaticPool` RAM reduction |
| `f94bd3a` / `68607fa` / `3e39aff` | Direct `/dev/kfd` + HSA AQL zero-ROCm runtime, `Q4_USE_KFD=ON` default + IRQ wait + zero-ROCm Nix closure, lazy queues + `B=2..16` parameterized AQL replay |
| `b3ecea5` | `N=7..8` verify cliff fix, opt-in Section 2 screen head + LUT (`--mtp-screen`), sampled `win_ple_split`, pooled GPU spec sampler, `B=2` grouped MoE & `batch_ple_split` |
| `898c6b8` | C1/C2 dead-code/spill-kernel pruning (`-3,761` LOC, `-49.4%` fatbin), `Q4RuntimeConfig` consolidation, and R3 cross-module unified transient scratch |
| `37f701f` | Zero-ROCm Nix HIP compiler ID probe (`-no-hip-rt`) |
| `7f35f3c` | Trace-driven empirical MTP & `B=1`/`B=2` study and quiet `Performance` plots |
| `eff266f` | Small/non-power-of-2 cached prefill cliff elimination (`2.0×` at `N=15/63`), `N >= 5` BF16 WMMA MoE + fused `moe_merge_inject_bf16`, `N >= 9` partial-chunk `y16` GDN & head+tail dense slicing, `N = 2..16` union attention |
| `54c4397` | Barrier-free KFD AQL concurrent dispatch (`BARRIER=0`, `q4kfd::ConcurrentScope`) for MoE codecs/buckets, GDN/QSA projections, and 30× GDN verify commits |
| `d551870` *(C1)* | Eliminate 16.1% load stall (`6.4–12.5 s → 0.52 s`; cold load `5.2–6.1 s`) via non-coherent GTT experts, `2×32 MiB` async GPU blit, and persistent `DirectIoThreadPool` |
| `9982c20` *(C2)* | `M=1..16` verify bandwidth optimization (P1–P3, P5–P7): `STRATA_Q4_WMMA_MIN_N=5`, hybrid persistent routed MoE, small-N HC & `xr_i8` reuse, `c64` GDN verify (`N=8` `74.8 ms`, `4K N=8` `81.7 ms`) |
| `eb59d66` *(C3)* | Dynamic cost-benefit MTP (`M<=16`), opt-in branching tree verify (`--mtp-tree`), `TierC` `ExpertCostModel` (Section 2 `embed_lookahead_L0_L5_s8k`), P4 PLE prefetch, `--tree-selftest` |
| `fd80538` *(C4)* | RecoverSSM Cached-`u_t` single-pass GDN commit (`-3.8 MiB`, `N=6/8/16`: `68.4 / 74.1 / 93.9 ms`) |
| `480e983` *(C5)* | Zero-perf-cost scratch aliasing (`F1–F8`, `-126..130 MiB` pool) & transient peak streaming (`T1–T5`: Vision host peak `883 → 41 MiB`, MTP Sec4 `-492 MiB`, initial `SnapGuard`) |
| `58da849` *(C6)* | Zero post-`READY` host heap allocs (`FixedVec`/`FixedRing`, zero-copy IPC, persistent snapshot workers) + global `operator new` guard (`host_untracked_allocs=0`, `Q4_TRAP_HOST_ALLOC=1`) |
| `fa95556` *(C7)* | Engine-dictated defaults (`--kv int8`, `--pool-mib 18432`, `--max-ctx 32768`, `--chunk 1024`, bare `--mtp` -> dynamic linear + `--lookup 4`) & removal of legacy `--spec`/`--mtp-conf`/`--lookup-max-t`/18 stub flags (`-905` LOC) |
| `ee02367` *(C8)* | Adaptive `16K` sparse `S8_K` draft vocab (`0 MiB` head copy, `-65 MiB` pool, `--mtp-vocab-file`, `+19.7%` to `+33.5%` on high-OOV / multilingual workloads), target `lm_head` `N=5..7` GEMV, zero-spill O(1)-in-`K` radix GPU sampler |
| `d8a2f7b` *(C9)* | Lossless occupancy/spill fixes & dead/EXACT-only kernel pruning (`-1,358` LOC, `1,075 KiB` `.hip_fatbin`, `672` kernels, `1` VGPR-spilling / `4` private-scratch kernels, LDS-cached `block_topk_lds_kernel`) |
| `c8e9f8a` *(C10)* | Phase-dependent `DECODE` temperature FSM (`post_temp`, `think_start_id`, `think_end_id`, `in_think`) & automatic temperature-optimal `DynamicMtpPolicy` (`VerifyCostModel` C8 terms, smooth `T^1.5` `DraftCalibrator`) |
| `1e9bd4f` *(C11)* | Pre-allocate fixed `4 MiB` (`kSnapChunkBytes`) streaming snapshot buffer before `seal()` (replacing `33–44 MiB` `SnapGuard`; `3.96 MiB` binary, zero post-`READY` snapshot allocs) |
| `ef886cd` .. `b892bb0` | Phase-2 integration & hardening: unified PM kernels (`506` kernels, `0` spills, `755.0 KiB` `.hip_fatbin`, `3.64 MiB` binary, max TU `7.28 s`), `M=24,576` `Q4AVEMA2` Global EMA, `strata_repack` + `S8_K_T16`/`inv_sxd`/Cauchy-Schwarz `lm_head`, deterministic `k_route_grouped`, speculative EOS leaf invariant, `--chunk <= 4096` zero-alloc PLE, and full 5-burst measured scorecard (§6) |
