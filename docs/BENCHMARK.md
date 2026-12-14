# Current Benchmark & Verification Summary (`qwen4-engine`)

**Commit:** `898c6b8` (`-DQ4_USE_KFD=ON` default, zero-ROCm direct `/dev/kfd` + HSA AQL runtime)  
**Hardware:** ThinkPad P14s AMD Gen 5 — Ryzen 7 PRO 8840HS + Radeon 780M (`gfx1103`, 12 CUs / 6 WGPs, Wave32, 64 KiB LDS/CU, 2 MiB L2, 80.0 GB/s DDR5-5600 UMA, 40 W PPT, 27.05 GiB OS RAM, Linux 7.3.8)  
**Model:** `Qwen4-35B-A3B-Compact-v3.strata` (15.26 GB) + `PLE-Q4.gguf` (11.52 GB, `--ple-io direct`) + `MTP.strata` (358 MiB) + `--embed-io disk` (4096-row LRU) + Vision offloaded (`vision_mib=0` idle), `--kv int8 --chunk 1024 --pool-mib 24576`.

---

## 1. Binary, Linkage & Unit Verification

| Check | Result |
| --- | --- |
| Release binary size (`qwen4-engine`) | **`4.6 MB`** (`.hip_fatbin`: `1,567,727 B`) |
| Dynamic linkage (`readelf -d`) | Strictly **5 `DT_NEEDED` libs**: `libzstd.so.1`, `libstdc++.so.6`, `libm.so.6`, `libgcc_s.so.1`, `libc.so.6` (**0 ROCm**) |
| `ctest --test-dir build/engine` | **7/7 PASS** (`0.29 s`, incl. `q4_mem_pool_test` & `q4_kfd_replay_test`) |
| `--mtp-q4-selftest` | **16/16 PASS** (`float-act rms rel err <= 1.03e-7`) |
| `engine/tests/harness_roundtrip_test.py` | **PASS** — `32/32` KV+GDN roundtrip, `16/16` CoW fork/reset/truncate, `8/8` reverse load bit-identical (`used_mib=14382`, `vision_mib=0`, `untracked_allocs=0`) |
| ELF VGPR / spill audit (`llvm-readobj --notes`) | **0 spills** across all active hot kernels (`q4_hc`, `q4_attn`, `q4_gdn`, `q4_engine`, `q4_glue`, `q4_gemv`, `q4_router`, `q4_spec`) |

---

## 2. Per-Process Memory Footprint (Idle PPT, `untracked_allocs=0`)

Measured per-process true OS RAM = `/proc/<pid>/smaps_rollup` (`Pss + SwapPss`) + deduplicated `/proc/<pid>/fdinfo/*` (`drm-resident-vram + drm-resident-gtt`), unified across `Q4Engine`, `Q4Mixers`, and `Q4Mtp` single-stream `StaticPool` scratch:

| Mode | Cold Load | True OS RAM (Ready / Peak) | Breakdown (`PSS / VRAM / GTT`) | `StaticPool` (`used`: `weights / gdn / scratch`) |
| --- | ---: | ---: | --- | --- |
| **`plain` (`1×20K`)** | `9.67 s` | **`14.30 GiB`** (`14,640.0` / `14,652.0 MiB`) | `14,028.7 / 5.3 / 606.0 MiB` | `14,500 MiB` (`13,898 / 66 / 322`) |
| **`parallel2` (`2×8K`)** | `10.11 s` | **`14.28 GiB`** (`14,619.4` / `14,630.1 MiB`) | `14,028.9 / 5.2 / 585.3 MiB` | `14,479 MiB` (`13,898 / 92 / 319`) |
| **`mtp_spec2` (`1×8K`)** | `10.41 s` | **`14.61 GiB`** (`14,957.6` / `14,963.1 MiB`) | `14,036.2 / 5.9 / 915.6 MiB` | `14,805 MiB` (`13,898 / 78 / 331`; MTP scratch+KV `11 MiB`) |

---

## 3. Clean Idle-PPT Throughput & Latency

### `plain` (`1×20K`, AQL graph replay, 7/7 greedy exact)

| Case | Prompt Tokens | Prefill (tok/s) | TTFT | Decode (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| `short_code` | 72 | `213.0` | `0.34 s` | **`22.50`** |
| `short_math` | 71 | `223.6` | `0.32 s` | **`22.46`** |
| `code_edit` | 1,172 | `716.6` | `1.64 s` | **`22.49`** |
| `prefill_1k` | 1,024 | **`797.9`** | `1.29 s` | `22.22` |
| `prefill_4k` | 4,096 | **`815.5`** | `5.03 s` | `21.60` |
| `cached_turn2` | `231` (+`4,108` reused) | `427.6` | `0.54 s` | `21.65` |
| `prefill_16k` | 16,384 | **`707.3`** | `23.17 s` | `21.41` |

### `mtp_spec2` (`1×8K`, `--spec 2 --lookup 4`, Section 2 screen head + pooled GPU sampler, 6/6 greedy exact)

| Case | Prefill (tok/s) | TTFT | Decode (tok/s) |
| --- | ---: | ---: | ---: |
| `short_code` | — | `0.34 s` | **`36.83`** |
| `short_math` | — | `0.35 s` | **`34.31`** |
| `code_edit` | — | `1.74 s` | **`61.61`** |
| `prefill_1k` | `767.3` | `1.34 s` | `30.87` |
| `prefill_4k` | `784.7` | `5.22 s` | **`35.63`** |
| `cached_turn2` | `426.7` | `0.54 s` | `25.29` |

*Sampled MTP verification (`--temp 0.6 --top-k 20 --top-p 0.95 --seed 42`, pooled `SpecGpuSamplerWs` + sampled `win_ple_split`, `untracked_allocs=0`): deterministic, finite, `short_code 35.29 / short_math 34.17 / code_edit 60.94 tok/s`.*

### `parallel2` (`2×8K`, parameterized `B=2` AQL graph replay, 2/2 greedy exact)

- Aggregate decode throughput: **`36.15 tok/s`** (`slot0=128`, `slot1=128`; `77%` of `47.1 tok/s` DDR5-5600 SOL).

### Verify Window Scaling (`--bench-window 2..8 --reps 10`, `load 9.4 s`, `used_mib=14382`, `u=0`)

| Window $N$ | Plain (`N=1`) | `N=2` | `N=3` | `N=4` | `N=5` | `N=6` | `N=7` | `N=8` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Step latency (ms) | `44.37` | `52.66` | `58.42` | `63.83` | `72.88` | `82.34` | `89.15` | `101.98` |

---

## 4. Accuracy & Live `chardx` E2E Verification

- **Teacher-forced logits (`bench/e2e/tf_jobs.jsonl`, 192 positions across `code_edit`, `prefill_1k`, `prefill_4k`, `--chunk 1024 --kv int8`):**
  - `avg_nll = 3.6589`, perplexity `38.82`, `mean_kl = 0.2453`, `max_kl = 9.050`, `top1_match = 85.94%`, `any_nan = false`.
- **Live `chardx`-on-KFD E2E (`chardx daemon` + `qwen4-engine --serve` `--spec 2 --lookup 4`):**
  - Idle daemon footprint: `12.5–13.2 MiB` RSS / `8.1–9.4 MiB` PSS (`1.84 MiB` anon PSS, lazy tokenizer).
  - Lease load + `/v1/engine/progress` SSE: `10.30 s` wall, 99 frames (98 loading samples), 100% monotonic `0 -> 14,947,901,440 B` (peak `1.70 GiB/s`, stages `idle → init → trunk → engine → experts → mtp → ready`), live engine RAM `14.60 GiB`.
  - Stateful `/v1/responses`: Turn 2 `previous_response_id` achieved `254 / 283` cached tokens (`89.8%` hit) with live `chardx.metrics` (`decode_tps=36.3`, `live_tps=33.92`); headless `chardx -p --tools read` PASS; `POST /v1/engine/unload` immediately reclaimed `+14.77 GiB` (`+15,126.6 MiB`).

---

## 5. Reproducing

```bash
ctest --test-dir build/engine --output-on-failure
./build/engine/qwen4-engine --mtp-q4-selftest
python3 engine/tests/harness_roundtrip_test.py --pool-mib 24576
python3 bench/e2e/bench_qwen4.py --help
```

---

## 6. Historical Reference (Git Commits Only)

Prior phase measurements and pre-KFD ROCm baselines are not retained in the working tree; inspect them directly in git history if needed:

| Commit | Milestone |
| --- | --- |
| `59f1f00` | Pre-KFD ROCm 7.2.4 baseline (includes historical `phase2_stock` / `phase4_integrated` / `phase5_opt` / `phase5b_prefill` artifacts and phase benchmark docs) |
| `923b452` | Per-process `smaps_rollup`, `fdinfo` DRM, and `MEM_STATS` benchmark profiler |
| `6b46835` | `LOAD_PROGRESS` IPC and R1/R2 zero-perf-loss `StaticPool` RAM reduction |
| `f94bd3a` / `68607fa` / `3e39aff` | Direct `/dev/kfd` + HSA AQL zero-ROCm runtime, `Q4_USE_KFD=ON` default + IRQ wait + zero-ROCm Nix closure, lazy queues + `B=2..16` parameterized AQL replay |
| `b3ecea5` | `N=7..8` verify cliff fix, Section 2 screen head + LUT, sampled `win_ple_split`, pooled GPU spec sampler, `B=2` grouped MoE & `batch_ple_split` |
| `898c6b8` | C1/C2 dead-code/spill-kernel pruning (`-3,761` LOC, `-49.4%` fatbin), `Q4RuntimeConfig` consolidation, and R3 cross-module unified transient scratch |
