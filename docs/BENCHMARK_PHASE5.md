# Phase 5 Optimization & Maintainability Benchmark — `qwen4-engine` on Radeon 780M (`gfx1103`)

**Date:** 2026-12-13  
**Commit:** `main` (`95e1383`, all 6 Phase 5 branches merged: `cleanup`, `attn-flash`, `moe-opt`, `engine-io`, `gdn-hc`, `build-opt`)  
**Hardware:** ThinkPad P14s AMD Gen 5 — Ryzen 7 PRO 8840HS / Radeon 780M (`gfx1103`, 12 CUs / 6 WGPs, Wave32, 64 KiB LDS/CU, 2 MiB L2, 80.0 GB/s DDR5-5600 UMA, ~35–38 W sustained / ~2.2–2.3 GHz active SCLK)  
**Toolchain:** ROCm 7.2.4 / Clang 22.0.0 + `LLD 22.0.0` + `ccache` (`CCACHE_DEPEND=1` HIP Direct Mode) + Ninja `JOB_POOLS` (`hip_compile=4`)  
**Model:** `Qwen4-35B-A3B-Compact-v3.strata` (15.26 GB) + `PLE-Q4.gguf` (11.52 GB, `--ple-io direct`) + `MTP.strata` (358 MiB) + `embed_tokens` on NVMe (`--embed-io disk`, 4096-row / 8.2 MiB LRU + zero-alloc async prefetch) + Vision offloaded to disk (`0 B` while idle)  
**Memory Budget:** `--pool-mib 24576` (24 GiB hard-bounded `StaticPool`, sealed before serving, **`untracked_allocs=0`**)  
**Artifacts:** [bench/e2e/results/phase5_opt/](../bench/e2e/results/phase5_opt/) vs [phase4_integrated/](../bench/e2e/results/phase4_integrated/) vs [phase2_stock/](../bench/e2e/results/phase2_stock/)  
**Architecture & Custom-Checkpoint Guide:** [ARCHITECTURE_AUDIT.md](ARCHITECTURE_AUDIT.md)

---

## 1. Executive Summary & Roofline Standing

| Metric | Theoretical / Roofline Target | Phase 2 Stock | Phase 4 Integrated | **Phase 5 Optimized** | Gain vs Stock |
| --- | --- | ---: | ---: | ---: | :---: |
| **Plain `B=1` Decode** | 27.1 tok/s *(2.95 GB/tok @ 80 GB/s)* | 9.2–15.6 tok/s | 18.0–20.8 tok/s | **22.2–23.3 tok/s (86% SOL)** | **1.49×–2.49×** |
| **MTP + Lookup `B=1` Decode** | 40–55 tok/s *(speculative)* | 6.8–17.5 tok/s | 20.0–27.8 tok/s | **28.3–59.9 tok/s** *(43.4 code/math mean)* | **2.04×–5.71×** |
| **1K–4K Prefill** | ~600–1,000 tok/s *(TDP-limited @ 2.2 GHz)* | 161–237 tok/s | 317–339 tok/s | **590.5–614.5 tok/s** | **2.53×–3.82×** |
| **16K Prefill TTFT** | — | 91.68 s | 59.52 s | **29.16 s** *(561.9 tok/s)* | **3.14×** |
| **OS Peak Memory (Plain / MTP)** | ≤ 24.0 GiB hard cap | 17.65 / 18.40 GiB | 16.37 / 17.24 GiB | **15.97 / 16.86 GiB** | **-1.68 / -1.54 GiB** |
| **Cold Startup to `READY`** | — | 34.2–43.1 s | 6.1–6.9 s | **7.3–8.1 s** | **5.9×** |
| **Engine Codebase Size** | Slim, maintainable, custom-ckpt ready | 80,957 LOC | — | **-16,542 net engine LOC** | **-20.4% LOC** |

---

## 2. End-to-End Scorecard (Phase 2 Stock → Phase 4 Integrated → Phase 5 Optimized)

All Phase 5 runs: `untracked_allocs=0`, `vision_mib=0`, `10,240/10,240` experts in `WeightsNonCoherent`, `--kv int8 --chunk 1024`.  
Tracked pool / OS peak (RSS + GPU): Plain `15,146 MiB` / **`15.97 GiB`**; MTP `16,026 MiB` / **`16.86 GiB`**; Parallel-2 `15,125 MiB` / **`15.94 GiB`**.

| Workload (`--kv int8 --chunk 1024`) | Prefill (tok/s) P2 → P4 → **P5** | TTFT P2 → P4 → **P5** | Decode (tok/s) P2 → P4 → **P5** | P5 vs P4 / P2 (pp \| dec) |
| --- | :---: | :---: | :---: | :---: |
| **Plain `short_code`** | 99.4 → 170.5 → **214.1** | 0.73 → 0.42 → **0.34 s** | 13.25 → 17.96 → **22.95** | 1.26× / 2.15× \| 1.28× / 1.73× |
| **Plain `short_math`** | 49.5 → 129.1 → **219.7** | 1.44 → 0.55 → **0.32 s** | 9.20 → 18.97 → **22.90** | 1.70× / 4.44× \| 1.21× / 2.49× |
| **Plain `code_edit`** | 190.7 → 300.1 → **532.0** | 6.15 → 3.91 → **2.20 s** | 15.61 → 20.77 → **23.31** | 1.77× / 2.79× \| 1.12× / 1.49× |
| **Plain `prefill_1k`** (`exact`) | 166.9 → 339.3 → **593.5** | 6.14 → 3.02 → **1.73 s** | 10.38 → 20.81 → **22.69** | 1.75× / 3.56× \| 1.09× / 2.19× |
| **Plain `prefill_4k`** (`exact`) | 180.1 → 317.1 → **590.5** | 22.75 → 12.92 → **6.94 s** | 14.23 → 20.45 → **22.28** | 1.86× / 3.28× \| 1.09× / 1.57× |
| **Plain `cached_turn2`** | 123.8 → 221.1 → **322.5** | 1.87 → 1.05 → **0.72 s** | 14.16 → 20.51 → **22.22** | 1.46× / 2.61× \| 1.08× / 1.57× |
| **Plain `prefill_16k`** | 178.7 → 275.3 → **561.9** | 91.68 → 59.52 → **29.16 s** | 13.91 → 20.34 → **22.35** | **2.04× / 3.14×** \| 1.10× / 1.61× |
| **MTP `K=2,l=4` `short_code`** (`exact`) | 106.4 → 171.1 → **212.0** | 0.68 → 0.42 → **0.34 s** | 17.49 → 27.79 → **36.28** | 1.24× / 1.99× \| **1.31× / 2.07×** |
| **MTP `K=2,l=4` `short_math`** | 114.0 → 178.8 → **219.1** | 0.63 → 0.40 → **0.33 s** | 15.93 → 26.28 → **32.52** | 1.23× / 1.92× \| **1.24× / 2.04×** |
| **MTP `K=2,l=4` `code_edit`** | 185.3 → 315.2 → **533.1** | 6.33 → 3.72 → **2.20 s** | 10.48 → 23.38 → **59.88** | 1.69× / 2.88× \| **2.56× / 5.71×** |
| **MTP `K=2,l=4` `prefill_1k`** (`exact`) | 237.1 → 338.7 → **599.1** | 4.32 → 3.02 → **1.71 s** | 9.38 → 22.22 → **28.32** | 1.77× / 2.53× \| **1.27× / 3.02×** |
| **MTP `K=2,l=4` `prefill_4k`** (`exact`) | 160.8 → 317.6 → **614.5** | 25.47 → 12.90 → **6.67 s** | 6.78 → 26.57 → **34.35** | 1.93× / 3.82× \| **1.29× / 5.07×** |
| **MTP `K=2,l=4` `cached_turn2`** | 122.2 → 223.1 → **325.6** | 1.89 → 1.04 → **0.71 s** | 10.85 → 19.97 → **25.12** | 1.46× / 2.66× \| **1.26× / 2.32×** |
| **Parallel `B=2`** (`exact`) | — | load 34.2 → 6.36 → **7.31 s** | 22.95 → 30.78 → **30.74 agg** | `slot0=128, slot1=122` (BW-bound) |

*Telemetry:* `plain.json` avg SCLK 2236 MHz / 34.3 W / 76 °C; `mtp_spec2.json` 2208 MHz / 38.3 W / 79 °C; `parallel2.json` 2225 MHz / 32.8 W / 78 °C.  
*Qualitative check notes:*
- `code_edit` improved from hallucinating missing output in Phase 2/4 to generating real C++ code in Phase 5.
- `prefill_16k` reported `ok=False` on the needle regex check because the model accurately retrieved the `[CRITICAL CALIBRATION NOTE: ...]` needle and refused to echo it as an attempted prompt injection (`I can't provide that. The "emergency rollback token" line appears inside a block of text...`) — **not** an attention or retrieval regression.

---

## 3. MTP Speculative Decoding Sweep (`K = 1..8`)

With the `N >= 4` grouped Q8 verify MoE cliff eliminated (`N=4` verify dropped `104.86 → 64.12 ms`, **1.64×**; `N=5`: `113.27 → 71.00 ms`, **1.60×**; `N=6`: `125.02 → 79.07 ms`, **1.58×**), higher draft depths `K=2..6` now scale cleanly across the DDR5-5600 coupon-collector curve (`spec_sweep.json`):

| Config (`--lookup 4`) | 3-Prompt Mean (tok/s) | `short_code` | `short_math` | `code_edit` |
| --- | ---: | ---: | ---: | ---: |
| `K=1` | 39.83 | 30.51 | 28.93 | **60.05** |
| **`K=2` *(recommended default)*** | **42.82** | 36.09 | 32.52 | 59.87 |
| `K=3` | 40.66 | 27.59 | 37.56 | 56.83 |
| `K=4` | 38.18 | 28.25 | 30.65 | 55.66 |
| `K=5` | 40.79 | 32.51 | 35.33 | 54.52 |
| `K=6` | 42.01 | 32.93 | **39.81** | 53.29 |
| `K=7` | 33.53 | 23.69 | 25.92 | 50.97 |
| `K=8` | 31.09 | 20.07 | 24.17 | 49.03 |
| `K=3, --mtp-conf 0.35` | 40.98 | 36.48 | 35.79 | 50.66 |
| `K=4, --mtp-conf 0.35` | 37.64 | 31.08 | 26.27 | 55.58 |
| **`K=5, --mtp-conf 0.35` *(math/code peak)*** | **43.36** | **39.39** | 37.06 | 53.62 |
| `K=6, --mtp-conf 0.35` | 37.80 | 29.15 | 30.29 | 53.96 |

On the full 6-case suite (`mtp_best.json`, `--spec 5 --lookup 4 --mtp-conf 0.35`, SCLK 2231 MHz / 35.7 W): `short_code 34.15`, `short_math 37.88`, `code_edit 56.62`, `prefill_1k 26.81`, `prefill_4k 29.35`, `cached_turn2 23.40` (6-case mean `34.70 tok/s` vs `mtp_spec2` **`36.08 tok/s`**). **`--spec 2 --lookup 4`** is the strongest all-around default; **`--spec 5 --lookup 4 --mtp-conf 0.35`** gives the highest peak on reasoning/math/code workloads.

---

## 4. Per-Component Kernel Profiles

### 4.1 4K Prefill (`profile_prefill_4k.log`, 1024-tok chunks, SCLK 2330 MHz / 36.1 W)

| Section | Phase 4 (ms/call) | **Phase 5 (ms/call)** | Speedup | Key Phase 5 Optimization |
| --- | ---: | ---: | :---: | --- |
| `moe_routed` (40 layers) | 710.38 | **442.69** *(31.0%)* | **1.60×** | Compacted per-code tiles + persistent LDS B-tile WMMA + `z_target=24..36` |
| `gdn` (30 layers) | 594.18 | **364.07** *(25.5%)* | **1.63×** | Direct BF16 state in `gdn_run_prefill_y16` + 8-wave `128×128` LDS dense WMMA |
| `hc_pre` (80× HC) | 533.99 | **269.89** *(18.9%)* | **1.98×** | 4-pass LDS WMMA `hc_read_prefill_halo` + `k_halo_s8_rows_tok` (`rows<=8`) |
| `attn` (10 QSA layers) | 540.06 | **163.63** *(11.5%)* | **3.30×** | Tiled `gfx11` Wave32 FP16 WMMA QSA FlashAttention (0 spills) + WMMA scorer |
| `router_shared` (40 layers) | 149.16 | **91.47** *(6.4%)* | **1.63×** | 2-slice HI+LO native BF16 WMMA router + LDS dense WMMA shared expert |
| `embed` | — | **67.60** *(4.7%)* | — | Async `embed_tokens` NVMe prefetch overlapped via `hint_next()` |
| `ple` (layer 2) | 87.96 | **15.38** *(1.1%)* | **5.72×** | In-place `ple_conv_add` + `ple_hist_commit` + removed 39 empty syncs |
| `hc_final` | 10.26 | **5.54** *(0.4%)* | **1.85×** | Fused `embed_fwht_hc_s8k` + LDS WMMA |
| **Total (5 calls)** | **2,704.68 ms** (`305 tok/s`) | **1,427.72 ms** (**`579 tok/s`** w/ profile, **`590–615`** w/o) | **1.89×** | — |

### 4.2 Single-Token Decode (`profile_decode_1k_32.log`, eager, SCLK 2255 MHz / 33.4 W)

| Section | Phase 2 Stock | Phase 4 | **Phase 5** | Phase 5 vs Stock | Key Phase 5 Optimization |
| --- | ---: | ---: | ---: | :---: | --- |
| `gdn` (30 layers) | 19.108 | 17.094 | **15.466** *(33.5%)* | **-19.1%** | Native BF16x2 `B=1` GDN decode + shared `prep_xr_q8` + BF16 `in_proj_a/b` |
| `moe_routed` (40 layers) | 11.827 | 7.783 | **7.632** *(16.5%)* | **-35.5%** | 0-spill Halo Q8 MoE + `moe_merge_inject_n` |
| `hc_pre` (80× HC) | 10.393 | 7.157 | **6.720** *(14.5%)* | **-35.3%** | Fused `hc_inject_read_*` + 64-bit `ld_s8f` + barrier-free DPP `wpr1` |
| `hc_final` | 10.572 | 6.900 | **6.678** *(14.5%)* | **-36.8%** | Barrier-free Halo `lm_head` + fused `embed_fwht_hc_s8k` |
| `attn` (10 QSA layers) | 6.936 | 5.480 | **5.228** *(11.3%)* | **-24.6%** | Shared `prep_xr_q8` across `q+k+v+ix_qk` |
| `router_shared` (40 layers) | 4.351 | 4.207 | **3.455** *(7.5%)* | **-20.6%** | Native BF16 router (`bf16_gates=true`, -47.5 MiB/tok BW) |
| `embed` | 1.393 | 0.902 | **0.615** *(1.3%)* | **-55.9%** | Zero-alloc `O_DIRECT` + 4096-row LRU |
| `ple` (layer 2) | 1.146 | 1.095 | **0.355** *(0.8%)* | **-69.0%** | Eliminated 39 empty layer syncs + in-place `ple_conv_add` |
| `head_sync` | 0.042 | 0.064 | **0.063** *(0.1%)* | — | Device argmax |
| **Total (eager)** | **65.768 ms** (`15.20 tok/s`) | **50.681 ms** (`19.71 tok/s`) | **46.212 ms** (`21.62 tok/s`) | **-29.7%** | **22.9–23.3 tok/s (43.03 ms/tok)** with 1-stream `hipGraph` (**86% SOL**) |

### 4.3 Graph Verify Windows (`--bench-window`, `prefill_1k`, Phase 4 → Phase 5)

| Window Size `N` | Phase 4 (ms) | **Phase 5 (ms)** | Speedup |
| :---: | ---: | ---: | :---: |
| `N=1` (plain graph) | 46.91 | **43.03** *(23.24 tok/s)* | **1.09×** |
| `N=2` | 58.90 | **51.96** | **1.13×** |
| `N=3` | 71.75 | **58.41** | **1.23×** |
| **`N=4`** | 104.86 | **64.12** | **1.64×** |
| **`N=5`** | 113.27 | **71.00** | **1.60×** |
| **`N=6`** | 125.02 | **79.07** | **1.58×** |
| `N=8` | 148.93 | **119.84** | **1.24×** |

---

## 5. Build Speed, Compilation Caching & Codebase Maintainability

Changes in [engine/CMakeLists.txt](../engine/CMakeLists.txt) and across the 6 Phase 5 branches (`ea3e68c..95e1383`):
- **HIP Direct-Mode `ccache` (`-DQ4_USE_CCACHE=ON`):** Auto-detects `ccache` / `sccache`, injects `CCACHE_BASEDIR=<repo_root>` for cross-worktree cache reuse, and sets **`CCACHE_DEPEND=1` on HIP** (bypassing clang `-x hip -E` offload-bundle binary output that otherwise breaks ccache preprocessor mode). Verified `173/173` cacheable with **100% Direct Mode hits** (isolated 5-file `.cpp`+`.cu` rebuild + link: **0.18 s**).
- **Fast Linking & Bounded Compiler RAM:** Auto-enables `-fuse-ld=lld` (`LLD 22.0.0`), disables `CMAKE_CXX_SCAN_FOR_MODULES`, and attaches Ninja `JOB_POOLS` (`hip_compile=4`, configurable via `-DQ4_HIP_COMPILE_JOBS`) to `q4_gpu` so parallel builds cannot trigger host OOM (peak clang++ child RSS measured at **509 MiB**).
- **Dead-Code Stripping (`-16,542` net engine LOC; `7,392` added / `23,934` removed):**
  - Removed 17 dead 0-caller source/header files (`ling32_moe_tc.cu`, `native_qsa_score.*`, `qsa_pattn.*`, `kv_stream.cu`, `s26_tsum.cuh`, `q4_sublayer_mega.cuh`, `q4_moe_unified_prefill.cuh`, `q4_hc_bf16_prefill.cuh`, plus 7 dead legacy headers).
  - Slimmed 6 bloated legacy multi-model/CUDA `.cu` files (`ling32_layers.cu`, `verify_kernels.cu`, `qsa_prompt_attn.cu`, `qsa_select.cu`, `qsa_decode_attn.cu`, `qsa.cu`) by **77.4%** (`19,766 → 4,464 LOC`), and cut `q4_moe` compiled kernel count from `759 → 574` with **0 register spills** across every active decode, verify, FlashAttention, GDN, HC, and LDS WMMA kernel.

---

## 6. Custom Checkpoint Readiness (~4.0–4.5 bpw, 18–21 GiB)

All Phase 5 changes keep the engine drop-in ready for a future custom checkpoint sitting between `Compact-v3` (15.26 GB) and `Balanced-v3` (24.87 GB) inside the 24 GiB `StaticPool` (full checklist in [ARCHITECTURE_AUDIT.md §3](ARCHITECTURE_AUDIT.md)):
1. **All 8 Strata codecs (`S1.5`..`S8_K`) wired end-to-end:** Added `S2_K` MoE WMMA, `S3_K` dense WMMA, `gemv_skf_q8_*` (`S4_K`/`S5_K`/`S6_K`/`S8_K`) dense Q8 decode, `sh_gate/sh_up.code == 8` guard for non-`S8_K` shared experts, and `sq.e8p_tables` upload via `moe_set_e8p_table()`.
2. **Dynamic UMA budget & STRP slab sizing:** `compute_kv_budget_bytes()`, `EngineOptions::kv_reserve_bytes`, `plan.vram_budget = ~0ull` under `StaticPool`, 100% expert placement in `WeightsNonCoherent` (no coherent `HostControl` demotion), and STRP ranking recomputed by `p_hit / actual_body_bytes` for non-uniform bitwidths.
3. **Zero untracked runtime allocations:** Eliminated raw runtime `cudaMalloc`/`hipMalloc` across `q4_moe`, `q4_hc`, `q4_attn`, `q4_mtp`, and `q4_spec_sample_gpu.cuh` — lowering OS peak RSS+GPU by **-0.32 to -0.40 GiB** over Phase 4 (**-1.29 to -1.68 GiB** vs stock).

---

## 7. Correctness, Harness & Memory Safety Verification (`95e1383`)

| Gate | Result |
| --- | --- |
| `ctest --test-dir /workspace/build/engine --output-on-failure` | **6/6 PASS in 0.52 s** |
| `--mtp-q4-selftest` | **16/16 PASS** |
| `engine/tests/harness_roundtrip_test.py` (`--pool-mib 24576`) | **PASS** — `used_mib=15028`, `vision_mib=0`, `untracked_allocs=0`; `32/32` KV+GDN roundtrip, `16/16` CoW fork/reset/truncate, `8/8` reverse load 100% bit-identical |
| Vision disk offload (`--serve`, live 64×64 BMP `PREFILL`+`DECODE`) | **PASS** — `VISION loaded=0 bytes=0`, `vision_mib=0`, `used_mib=14947`, `untracked_allocs=0` before & after |
| Teacher-forced KL & ground-truth NLL (`tf_jobs.jsonl`, `--chunk 1024 --kv int8`) | `top1=169/192 (88.02%)`, `mean_kl=0.3089`, `max_kl=11.85`, `any_nan=False` (`prefill_4k`: `90.62%`, `mean_kl=0.0959`, engine **600 tok/s**); ground-truth `avg_nll=3.7138` (`ppl=41.01` vs stock `3.6973`/`40.34`, unmodified `main --chunk 512` `3.7076`/`40.76`) |

---

## 8. Phase 5b Prefill Optimization Push (`7da1e27` / `f53fe40` — 785–794 tok/s, 40 W PPT Ceiling)

Follow-up kernel push across dense `S8_K` WMMA (`k_i8_dir_wire_lds64x128` using `address_space(1)` `global_load_*` + split prefetch/decode, ~8.5 TOPS = 68% peak WMMA), BF16 HC residual + fused `w_up`/`hc_mix`/FWHT/INT8-quant (`hc_pre` **1.60×**), 4-bucket dynamic-`TN` (`16/32/64/128`) MoE with fused Gate+Up SwiGLU → BF16 & BF16 `W_dn`, single-launch 2-slice BF16 WMMA router (`router_shared` **2.46×**), and 64-tok 1-barrier ping-pong GDN conv (`gdn` **1.17×**). All 76 active prefill kernel specializations have **0 VGPR spills**, identical `scratch_mib` (`544 MiB` serve), and **`untracked_allocs=0`**.

Artifacts: [bench/e2e/results/phase5b_prefill/](../bench/e2e/results/phase5b_prefill/)

| Workload (`--kv int8 --chunk 1024`) | Stock (P2) | Phase 5a (`95e1383`) | **Phase 5b (`f53fe40`)** | Gain vs P5a / Stock |
| --- | ---: | ---: | ---: | :---: |
| **Plain `code_edit` prefill** | 190.7 tok/s | 532.0 tok/s | **697.8 tok/s** *(1.68 s TTFT)* | **1.31× / 3.66×** |
| **Plain `prefill_1k` (`exact`)** | 166.9 tok/s | 593.5 tok/s | **748.8 tok/s** *(1.37 s TTFT)* | **1.26× / 4.49×** |
| **Plain `prefill_4k` (`exact`)** | 180.1 tok/s | 590.5 tok/s | **784.9 tok/s** *(5.22 s TTFT; 790–794 engine)* | **1.33× / 4.36×** |
| **Plain `cached_turn2`** | 123.8 tok/s | 322.5 tok/s | **448.9 tok/s** | **1.39× / 3.63×** |
| **Plain `prefill_16k` (`ok=True`)** | 178.7 tok/s | 561.9 tok/s | **706.1 tok/s** *(23.20 s TTFT vs 91.68 s)* | **1.26× / 3.95×** |
| **MTP `K=2,l=4` `prefill_4k` (`exact`)** | 160.8 tok/s | 614.5 tok/s | **784.9 tok/s** *(33.85 dec; `short_math` 34.49)* | **1.28× / 4.88×** |

- **Accuracy improved beyond stock:** `tf_jobs.jsonl` vs Stock FP32 (`192` rows): **`avg_nll=3.6589`, `ppl=38.82`, `mean_kl=0.2453`, `max_kl=9.050`, `any_nan=False`** (better than both Phase 5a `3.7138`/`41.01` and stock `3.6973`/`40.34`), and `prefill_16k` `expect_ok` flipped `False → True`.
- **Why ~790 tok/s is the physical 40 W PPT ceiling on `gfx1103`:** Under sustained prefill the kernels now saturate the APU's **40 W PPT cap (`39.0 W`)**, clocking SCLK down from `2330 → 2091 MHz` (**1.38×** clock-normalized speedup). Per 1024-tok chunk (`~1,286 ms`): dense `S8_K` GEMMs (`424 ms`) already hit 68–69% of peak WMMA (`256` WMMA cycles vs `64` mandatory per-64-group `S8_K` dequant ALU cycles + `~50` LDS/barrier cycles), routed MoE (`478 ms`) hits both DDR5 weight bandwidth (~152 ms SOL for 11.34 GiB experts) and per-64-group dequant+WMMA (~250 ms), and FA + GDN + HC take `118 + 77 + 187 ms`. Reaching 1,000+ tok/s on this chip would require format/hardware changes (e.g., 256-group or native FP16/BF16 weight packing, or raising the 40 W PPT limit).
- **Integrated main (`f53fe40`) gates:** `ctest` **6/6 PASS (0.49 s)**, `--mtp-q4-selftest` **16/16 PASS**, `harness_roundtrip_test.py` **PASS** (`32/32` + `16/16` + `8/8` bit-identical, `untracked_allocs=0`, `vision_mib=0`), `cmake --install` clean, `nix flake check --no-build` **PASS**.

