# Current Benchmark, Trace-Driven MTP Study & Verification (`qwen4-engine`)

**Commit:** `54c4397` (`-DQ4_USE_KFD=ON` default, zero-ROCm direct `/dev/kfd` + HSA AQL runtime with barrier-free concurrent AQL dispatch, zero-cliff cached prefill, and `N >= 5` BF16 WMMA MoE)  
**Hardware:** ThinkPad P14s AMD Gen 5 — Ryzen 7 PRO 8840HS + Radeon 780M (`gfx1103`, 12 CUs / 6 WGPs, Wave32, 64 KiB LDS/CU, 2 MiB L2, 80.0 GB/s DDR5-5600 UMA, 40 W Performance PPT / ~31 W long-session STAPM, 27.05 GiB OS RAM, Linux 7.3.8, plugged in, KDE `Performance` power profile)  
**Model:** `Qwen4-35B-A3B-Compact-v3.strata` (15.26 GB) + `PLE-Q4.gguf` (11.52 GB, `--ple-io direct`) + `MTP.strata` (358 MiB) + `--embed-io disk` (4096-row LRU) + Vision offloaded (`vision_mib=0` idle), `--kv int8 --chunk 1024 --pool-mib 24576`.

---

## 1. Binary, Linkage & Unit Verification

| Check | Result |
| --- | --- |
| Release binary size (`qwen4-engine`) | **`4.6 MB`** (`.hip_fatbin`: `1,567,727 B`) |
| Dynamic linkage (`readelf -d`) | Strictly **5 `DT_NEEDED` libs**: `libzstd.so.1`, `libstdc++.so.6`, `libm.so.6`, `libgcc_s.so.1`, `libc.so.6` (**0 ROCm**) |
| `ctest --test-dir build/engine` | **7/7 PASS** (`0.31 s`, incl. `q4_mem_pool_test` & `q4_kfd_replay_test` with eager+graph `ConcurrentScope`) |
| `--mtp-q4-selftest` | **16/16 PASS** (`float-act rms rel err <= 1.03e-7`) |
| `engine/tests/harness_roundtrip_test.py` | **PASS** — `32/32` KV+GDN roundtrip, `16/16` CoW fork/reset/truncate, `8/8` reverse load bit-identical (`used_mib=14382`, `vision_mib=0`, `untracked_allocs=0`) |
| ELF VGPR / spill audit (`llvm-readobj --notes`) | **0 spills** across all active hot kernels (`q4_hc`, `q4_attn`, `q4_gdn`, `q4_engine`, `q4_glue`, `q4_gemv`, `q4_router`, `q4_spec`, incl. `k_moe_merge_inject_bf16_v4`: 21 VGPRs, 24 SGPRs, 0 spills) |

---

## 2. Per-Process Memory Footprint & Quiet `Performance` Telemetry (`untracked_allocs=0`)

Measured per-process true OS RAM = `/proc/<pid>/smaps_rollup` (`Pss + SwapPss`) + deduplicated `/proc/<pid>/fdinfo/*` (`drm-resident-vram + drm-resident-gtt`), unified across `Q4Engine`, `Q4Mixers`, and `Q4Mtp` single-stream `StaticPool` scratch:

| Mode | Cold Load | True OS RAM (Ready / Peak) | Breakdown (`PSS / VRAM / GTT`) | `StaticPool` (`used`: `weights / gdn / scratch`) |
| --- | ---: | ---: | --- | --- |
| **`plain` (`1×20K`)** | `8.78 s` | **`14.30 GiB`** (`14,635.1` / `14,647.9 MiB`) | `14,025.4 / 3.7 / 606.0 MiB` | `14,500 MiB` (`13,898 / 66 / 322`) |
| **`parallel2` (`2×8K`)** | `8.64 s` | **`14.28 GiB`** (`14,618.5` / `14,629.2 MiB`) | `14,029.7 / 3.5 / 585.3 MiB` | `14,479 MiB` (`13,898 / 92 / 319`) |
| **`mtp` (`1×8K`, `K=3, τ=0.50, l=4, M=6`)** | `9.34 s` | **`14.61 GiB`** (`14,955.5` / `14,961.2 MiB`) | `14,035.5 / 4.0 / 916.0 MiB` | `14,805 MiB` (`13,898 / 78 / 331`; MTP scratch+KV `11 MiB`) |

### Live 100 ms `hwmon` Sustained Power & SCLK (`Performance` Profile)

Sampled at 100 ms from `/sys/class/drm/card1/device/hwmon/hwmon1/{power1_average,freq1_input}` and `gpu_busy_percent` strictly during steady-state active execution (`gpu_busy >= 75%`, trimmed endpoints):

| Workload | Steady Power | Mean SCLK (Median) | Thermal Regime | Sustained Compute / Efficiency |
| --- | ---: | ---: | --- | --- |
| **Decode `B=1`** (`short_code`, 300 tok) | **`38.2 W`** | **`2,663 MHz`** (`2,700 MHz`) | Fresh `40 W` PPT | `21.77 tok/s` (`0.57 tok/J`; `21.20 tok/s` at `32.3 W / 2532 MHz` STAPM) |
| **Decode `B=2`** (real `3K×2K`, 98% busy) | **`36.1 W`** | **`2,470 MHz`** (`2,479 MHz`) | Fresh `40 W` PPT | `35.08 tok/s agg` (`0.97 tok/J`; `39.0 W / 2611 MHz` on short `72×71` @ `36.63 tok/s`) |
| **Decode `MTP`** (`K=3, τ=0.50, l=4, M=6`, `T=1.0`) | **`30.8 W`** | **`2,258 MHz`** (`2,246 MHz`) | Long-run STAPM (`~31 W`) | `35.93 tok/s` `short_code` / `43.03 tok/s` `3K` (**`1.17–1.45 tok/J`**, `~1.8×` vs plain) |
| **Prefill `4K`** (`4,096` tok, `chunk=1024`) | **`40.2 W`** | **`2,326 MHz`** (`2,320 MHz`) | `40 W` PPT cap | **`13.86 TFLOPS`** sustained WMMA ceiling (`ridge = 173 FLOPs/B`); `815–821 tok/s` (`20.3 tok/J`) |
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

### 3.2 Empirical MTP Acceptance Curves (`K=8`, Default Sampling `T=1.0, top_p=0.95, top_k=20`)

We ran `K=8` (`--spec 8`, `seed=42`) over 9 real multi-turn prompts spanning `1.1K` to `33.0K` context (`task1_t0, t1, t2, t7` + `task2_t0..t4`) for both **pure MTP (`--lookup 0`: 1,236 rounds, 2,829 tok)** and **MTP + suffix lookup (`--lookup 4`: 1,231 rounds, 3,063 tok, 147 lookup hits = 11.9%)**, logging exact per-round `dconf[0..7]`, draft source, and accepted count:

| Trace | $p_1$ | $p_2$ | $p_3$ | $p_4$ | $p_5$ | $p_6$ | $p_7$ | $p_8$ | Survival $S_1 / S_2 / S_3 / S_4$ | $\mathbb{E}[A \mid K=8]$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| **Pure MTP (`--lookup 0`)** | `0.520` | `0.627` | `0.581` | `0.560` | `0.626` | `0.585` | `0.708` | `0.529` | `0.520 / 0.326 / 0.189 / 0.106` | `2.289` |
| **MTP rounds (`--lookup 4`)** | `0.511` | `0.614` | `0.591` | `0.532` | `0.579` | `0.597` | `0.541` | `0.550` | `0.511 / 0.314 / 0.185 / 0.099` | `2.229` |

- **By token region (`--lookup 4`):**
  - **`<tool_call>`** (`186` rounds, `720` tok): `28.0%` suffix-lookup hit rate averaging **`5.29` tok/round**; MTP rounds average **`3.32` tok/round** (`p1=0.657, p2=0.852, p3=0.680`).
  - **`<think>`** (`51` rounds, `121` tok): MTP rounds average **`2.27` tok/round** (`p1=0.571`).
  - **Assistant prose/markdown** (`994` rounds, `2,222` tok): `9.4%` suffix-lookup hit rate averaging **`3.89` tok/round**; MTP rounds average **`2.06` tok/round** (`p1=0.486, p2=0.578`).
- **Draft-head confidence calibration (`dconf` top-1 softmax prob over 32K Q4 head vs actual acceptance at `T=1.0`):**
  - `[0.00, 0.20)`: `4.1%` · `[0.20, 0.40)`: `12.5%` · `[0.40, 0.60)`: `24.2%` · `[0.60, 0.75)`: `32.3%` · `[0.75, 0.85)`: `42.2%` · `[0.85, 0.92)`: `43.5%` · `[0.92, 0.97)`: `59.5%` · **`[0.97, 1.00]`: `89.0%`** (`41.9%` of all drafts!).
  - Because `dconf` is sharper than `temp=1.0` target entropy yet strongly monotonic, cumulative confidence gating (`--mtp-conf 0.40–0.50`) cleanly isolates low-entropy deterministic runs (`~89%` acceptance) from high-entropy branches without wasting wide verify windows.

---

### 3.3 Quiet `Performance` Verify Window & MTP Kernel Scaling (`3,094`-Token Real Context)

Measured on the `54c4397` production binary (`--bench-window 2..9,12,16 --reps 20` on `3,094`-token context) joined with empirical `B_exp(N)`:

| Window $N$ | `1` (plain) | `2` | `3` | `4` | `5` | `6` (`M=6`) | `7` | `8` (`M=8`) | `9` | `12` | `16` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Verify latency $T_{\text{verify}}(N)$ (ms)** | **`45.66`** | `53.94` | `59.97` | `65.90` | `71.52` | **`76.71`** | `81.48` | **`90.44`** | **`97.76`** | `107.19` | `118.70` |
| **Total active bytes $B_{\text{tot}}(N)$ (GB)** | `2.979` | `3.233` | `3.442` | `3.624` | `3.787` | `3.934` | `4.069` | `4.194` | `4.31` | `4.62` | `4.96` |
| **Effective DDR5 bandwidth (GB/s)** | **`65.24`** | `59.94` | `57.40` | `54.99` | `52.95` | **`51.28`** | `49.94` | **`46.37`** | `44.1` | `43.1` | `41.8` |
| **Active compute (GFLOP/s @ 6.0 GF/tok)** | `131.4` | `222.5` | `300.2` | `364.2` | `419.5` | **`469.3`** | `515.5` | **`530.7`** | `552.4` | `671.7` | `808.8` |
| **Lookup-round throughput at `--lookup-max-t N`** | `—` | `—` | `36.28` | `40.37` | `43.46` | **`45.14`** | **`46.40`** | **`44.59`** | `44.01` | `—` | `—` |

- **Why `N = 5..16` scales cleanly now:** Lowering `tc8_v3_moe_bf16` (fused Gate+Up SwiGLU → BF16 + fused `moe_merge_inject_bf16`) to `N >= 5`, aligning `d_gemv_nmax` at `8` (using WMMA dense GEMM reuse for `N >= 9`), and dispatching independent MoE codecs/buckets, GDN/QSA projections, and 30× GDN window commits with `BARRIER=0` on the KFD AQL queue cut `N=6` verify by **`-8.9%`** (`84.18 → 76.71 ms`, `64%` BW SOL), `N=8` verify by **`-15.5%`** (`107.04 → 90.44 ms`, `58%` BW SOL), and completely eliminated the `N=9` dispatch cliff (`144.42 → 97.76 ms`, **`-32.3%`**).
- **MTP round overhead fit (residuals `<= 1.9 ms` across `K = 1..8`):** $T_{\text{round}}(K, N) = T_{\text{verify}}(N) + T_{\text{refresh}}(\min(N, 4)) + (K - 1)\,T_{\text{draft}} + T_{\text{ovh}}$, with $T_{\text{refresh}}(1..4) = 2.60 / 3.00 / 3.30 / 3.60\text{ ms}$, $T_{\text{draft}} = 2.25\text{ ms/step}$ (32K Q4 draft head), and $T_{\text{ovh}} = 0.65\text{ ms}$ (pooled GPU sampler + sync).
- **Engine implementation nuance:** `Q4Mtp::spec_enqueue_wait` runs all $K - 1$ draft steps unconditionally inside a single fused AQL graph (`--mtp-conf` prunes the target verify window $N = \text{use} + 1$, not the draft chain). Stopping the draft chain on-GPU once $\prod c_j < \tau$ is projected to unlock an additional **`+0.6–1.3 tok/s`** at `K = 4..6, τ = 0.80–0.85`.

---

### 3.4 Realistic-Routing `M=6` vs `M=8` Decode (`B=1`, `T=1.0, top_p=0.95, top_k=20`)

Re-evaluating the empirical 7,026-token coding-agent model (`§3.1`–`§3.2`) with `54c4397`'s faster `N = 5..8` verify windows and validating live on 256-token default-sampling (`T=1.0, top_p=0.95, top_k=20, seed=42`) fixture completions:

| Config (`T=1.0, top_p=0.95, top_k=20`) | Real Agent Model (`1K–8K`) | Live Suite Agg (`6` cases, `744–987` tok) | `short_code` | `short_math` | `code_edit` | `prefill_4k` | `cached_turn2` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Plain `B=1`** (no MTP) | `21.9 tok/s` | `21.84 tok/s` | `21.25` | `22.42` | `22.09` | `21.62` | `21.76` |
| **`M=6` (`K=3, τ=0.50, l=4, M=6`)** | **`36.83 tok/s`** | `35.43 tok/s` | `33.06` | `35.95` | `49.12` | `27.88` | `28.65` |
| **`M=8` (`K=3, τ=0.50, l=4, M=8`)** | **`36.99 tok/s`** | **`36.79 tok/s`** | `32.38` | `37.30` | **`61.81`** | `30.79` | `23.39` |
| `M=8` (`K=2, τ=0.00, l=4, M=8`) | `33.8 tok/s` | **`38.99 tok/s`** *(edit-heavy)* | `34.23` | `35.59` | **`67.55`** | `26.54` | `27.25` |

- **Key shift from `7f35f3c` → `54c4397`:** Before the `N >= 5` BF16 WMMA MoE + AQL concurrent-dispatch optimizations, `M=8` suffered a `+22.9 ms` penalty over `M=6` (`107.0` vs `84.2 ms`), making `M=6` strictly faster on lookup rounds (`41.3` vs `37.9 tok/s`). Now the `M=8` gap is only `+13.7 ms` (`90.4` vs `76.7 ms`), lifting lookup-round throughput to `45.1 tok/s` (`M=6`) and `44.6 tok/s` (`M=8`) — virtually tied on general prose (`36.8` vs `37.0 tok/s`) while **`M=8` delivers `+25.8%` on realistic `T=1.0` `code_edit`** (`61.81` vs `49.12 tok/s`).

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

With `N=6` verify cut by `-7.5 ms` and `N=8` cut by `-16.6 ms`, fixed `B=2 + MTP K=2` (`~40.2 tok/s agg`) now overtakes `K=1` (`~39.6 tok/s`), and per-slot confidence-gated `K=2, τ=0.60` projects **`~41.5 tok/s agg`** (`+18%` over real `3K×2K` plain `B=2`).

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

All non-power-of-2 cliffs present prior to `eff266f`/`54c4397` (such as `N=15` at `235 ms`, `N=63` at `452 ms`, and `N=127` at `521 ms` — `2.06×–2.20×` slower than current) are eliminated via: (1) grouped Q8 MoE dedup for `N = 2..4` and BF16 WMMA MoE (`tc8_v3_moe_bf16`) from `N >= 5`, (2) lowering `gdn_run_prefill_y16`, `run_hc_prefill_halo_impl`, and `dense_gemm` WMMA to `N >= 9` without `(N & 63)` restrictions, (3) `64×128` head + small-`NQ` tail slicing for `N > 128` with `1..64` remainders, (4) `launch_verify_union_attn` for `N = 2..16`, and (5) barrier-free KFD AQL concurrent dispatch. The remaining `+30.5 ms` step from `N=128 → 129` reflects the physical second pass over `~1.88 GB` of dense weights at `~62 GB/s`.

---

## 4. Quiet `Performance` Fixture Scorecard (`bench_qwen4.py`, `54c4397`)

### `plain` (`1×20K`, AQL graph replay)

| Case | Prompt Tokens | Prefill (tok/s) | TTFT | Decode (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| `short_code` | 72 | **`325.5`** | **`0.22 s`** | **`21.94`** |
| `short_math` | 71 | **`334.1`** | **`0.22 s`** | **`21.76`** |
| `code_edit` | 1,172 | **`732.5`** | **`1.60 s`** | **`22.35`** |
| `prefill_1k` | 1,024 | **`821.2`** | **`1.25 s`** | **`22.08`** |
| `prefill_4k` | 4,096 | **`826.1`** | **`4.96 s`** | `21.64` |
| `cached_turn2` | `231` (+`4,108` reused) | **`485.1`** | **`0.48 s`** | `21.42` |
| `prefill_16k` | 16,384 | **`720.6`** | **`22.74 s`** | `21.31` |

### `mtp` Greedy Fixtures (`1×8K`, `N >= 5` BF16 WMMA MoE + barrier-free AQL dispatch + 32K Q4 head + pooled GPU sampler, opt-in Sec 2 head via `--mtp-screen`)

| Case | `M=6` (`--spec 3 --mtp-conf 0.50 --lookup 4 --lookup-max-t 6`) | `M=8` (`--spec 3 --mtp-conf 0.50 --lookup 4 --lookup-max-t 8`) | `M=8` (`--spec 2 --lookup 4 --lookup-max-t 8`) |
| --- | ---: | ---: | ---: |
| `short_code` | `29.39 tok/s` *(T=1.0: `33.06`)* | `27.71 tok/s` *(T=1.0: `32.38`)* | **`36.13 tok/s`** |
| `short_math` | **`41.88 tok/s`** | `34.91 tok/s` | `36.50 tok/s` |
| `code_edit` | **`64.41 tok/s`** | **`73.25 tok/s`** | **`72.04 tok/s`** |
| `prefill_1k` | **`34.19 tok/s`** | `32.18 tok/s` | `32.19 tok/s` |
| `prefill_4k` | **`38.38 tok/s`** | `36.46 tok/s` | `36.75 tok/s` |
| `cached_turn2` | **`24.66 tok/s`** (`pp=486 tok/s`, `0.48 s`) | `22.18 tok/s` | `24.22 tok/s` (`pp=481 tok/s`) |

*(Note: in default fast-form `STRATA_HALO_Q4=2` mode, `N >= 2` grouped Q8_1 / BF16 WMMA MoE uses a slightly different reduction order than `N=1`, causing occasional 1-ULP tie breaks on near-tied greedy logits; lossless speculative rejection sampling holds under all temperatures, and `STRATA_EXACT=1` enforces strict bit-identity.)*

---

## 5. Accuracy & Live `chardx` E2E Verification

- **Teacher-forced logits (`bench/e2e/tf_jobs.jsonl`, 192 positions across `code_edit`, `prefill_1k`, `prefill_4k`, `--chunk 1024 --kv int8`):**
  - `avg_nll = 3.7541`, perplexity `42.70`, **`mean_kl = 0.1879`** (`-23.4%` vs `37f701f`), `max_kl = 8.085`, **`top1_match = 88.02%`**, `any_nan = false`.
  - Non-power-of-2 chunk check (`--chunk 263`): `avg_nll = 3.6593`, `mean_kl = 0.2487`, `top1_match = 89.58%`, `any_nan = false`.
  - `STRATA_KFD_CONCURRENT=1` vs `STRATA_KFD_CONCURRENT=0`: **100% bit-identical** across all 192 teacher-forced positions.
- **Live `chardx`-on-KFD E2E (`chardx daemon` + `qwen4-engine --serve`):**
  - Idle daemon footprint: `12.5–13.2 MiB` RSS / `8.1–9.4 MiB` PSS (`1.84 MiB` anon PSS, lazy tokenizer).
  - Lease load + `/v1/engine/progress` SSE: `10.2–10.3 s` wall, 100% monotonic `0 -> 14,947,901,440 B` (peak `1.70 GiB/s`, stages `idle → init → trunk → engine → experts → mtp → ready`), live engine RAM `14.60 GiB`.
  - Multi-turn coding-agent tasks (`Task 1`: 8-turn 37K-context repo summary, `Task 2`: 5-turn Nix file read/edit/verify at `T=1.0, top_p=0.95, top_k=20`) completed cleanly end-to-end with `POST /v1/engine/unload` immediately reclaiming `+14.77 GiB`.

---

## 6. Reproducing

```bash
ctest --test-dir build/engine --output-on-failure
./build/engine/qwen4-engine --mtp-q4-selftest
python3 engine/tests/harness_roundtrip_test.py --pool-mib 24576
python3 bench/e2e/bench_qwen4.py --help
```

---

## 7. Historical Reference (Git Commits Only)

Prior phase measurements and pre-KFD ROCm baselines are not retained in the working tree; inspect them directly in git history if needed:

| Commit | Milestone |
| --- | --- |
| `59f1f00` | Pre-KFD ROCm 7.2.4 baseline (includes historical `phase2_stock` / `phase4_integrated` / `phase5_opt` / `phase5b_prefill` artifacts and phase benchmark docs) |
| `923b452` | Per-process `smaps_rollup`, `fdinfo` DRM, and `MEM_STATS` benchmark profiler |
| `6b46835` | `LOAD_PROGRESS` IPC and R1/R2 zero-perf-loss `StaticPool` RAM reduction |
| `f94bd3a` / `68607fa` / `3e39aff` | Direct `/dev/kfd` + HSA AQL zero-ROCm runtime, `Q4_USE_KFD=ON` default + IRQ wait + zero-ROCm Nix closure, lazy queues + `B=2..16` parameterized AQL replay |
| `b3ecea5` | `N=7..8` verify cliff fix, opt-in Section 2 screen head + LUT (`--mtp-screen` / `STRATA_HALO_Q4_SCREEN=1`), sampled `win_ple_split`, pooled GPU spec sampler, `B=2` grouped MoE & `batch_ple_split` |
| `898c6b8` | C1/C2 dead-code/spill-kernel pruning (`-3,761` LOC, `-49.4%` fatbin), `Q4RuntimeConfig` consolidation, and R3 cross-module unified transient scratch |
| `37f701f` | Zero-ROCm Nix HIP compiler ID probe (`-no-hip-rt`) |
| `7f35f3c` | Trace-driven empirical MTP & `B=1`/`B=2` study and quiet `Performance` plots (pre-cached-prefill & pre-concurrent-AQL baseline) |
| `eff266f` | Small/non-power-of-2 cached prefill cliff elimination (`2.0×` at `N=15/63`), `N >= 5` BF16 WMMA MoE + fused `moe_merge_inject_bf16`, `N >= 9` partial-chunk `y16` GDN & head+tail dense slicing, `N = 2..16` union attention |
| `54c4397` | Barrier-free KFD AQL concurrent dispatch (`BARRIER=0`, `q4kfd::ConcurrentScope`) for MoE codecs/buckets, GDN/QSA projections, and 30× GDN verify commits, plus `N = 9..16` verify dense reuse |
