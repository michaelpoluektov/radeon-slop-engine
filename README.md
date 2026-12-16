# radeon-slop-engine

This is a slop inference engine targeting `Qwen4-35B-A3B` on the laptop that I happen to own (ThinkPad P14s AMD Gen 5). The only thing authored and reviewed by a human in this project is this here line of text. Everything following it is wholly LLM generated.

## Overview

Zero-ROCm direct `/dev/kfd` + HSA AQL (`gfx1103`) inference engine for Qwen4-35B-A3B (`Compact-v3-g11opt`, Strata v1.2 repacked format), derived from `strata-q4-lite`. Compiles AOT `gfx1103` kernels at build time via Clang/LLD + `rocm-device-libs` + header-only HIP headers (**`3.7 MiB`** release binary, **`474`** GPU kernels across 33 TUs, **`787.0 KiB`** `.hip_fatbin`, **`2,130.9 KiB`** GPU `.text`, **`0` VGPR/LDS spills**, max VGPR `128`, max TU compile `7.99 s` — verified by `tools/audit_hsaco.py`; see [docs/BENCHMARK.md](docs/BENCHMARK.md)) and links **zero ROCm runtime libraries** — strictly 5 `DT_NEEDED` shared libraries (`libzstd`, `libstdc++`, `libm`, `libgcc_s`, `libc`). Supports 1–2 concurrent streams (parameterized AQL graph replay), performance-model-driven unified GPU kernels (`QuantGemvEngine`, `QuantWmmaEngine`, `QsaAttnEngine`, `GdnEngine`, `QsaSelectEngine`), dynamic cost-benefit speculative decoding (linear/opt-in tree MTP up to `M=16` with in-place GPU `Q4_G64` adaptive draft head — default `M=24,576` with zero-alloc `Q4AVEMA2` persistent Global EMA — `TierC` `ExpertCostModel`, RecoverSSM Cached-`u_t` GDN commit, multi-queue `I.s_ovl` `commit || refresh` overlap, suffix lookup + ShadowSAM, fused `lm_head` Stage-1 Top-K + exact Cauchy-Schwarz norm pruning, zero-spill O(1)-in-`K` radix GPU sampler, and phase-dependent temperature switching), lossless checkpoint downloader/repacker (`scripts/fetch_checkpoint.py` `--pack compact-v3` / `--pack balanced-q4` + `tools/strata_repack`: `S8_K_T16` pre-swizzle, `inv_sxd`, `F32` HC inject, lossless Cauchy-Schwarz `lm_head` pruning, 2 MiB superpage alignment), hard-bounded unified-memory allocation (`StaticPool`, `untracked_allocs=0` and `host_untracked_allocs=0` enforced via `Q4_TRAP_HOST_ALLOC=1`), NVMe offload of PLE / `embed_tokens` / idle Vision weights, and line-oriented stdin/stdout IPC (`--serve`) with `LOAD_PROGRESS`, lock-free mean & live TPS telemetry (`STATS`/`TPS_LIVE`), and KV/GDN state persistence (`4 MiB` fixed streaming snapshot buffer).

---

## Hardware

Target and measurement platform: **ThinkPad P14s AMD Gen 5** (Linux 7.3.8, direct `/dev/kfd` + HSA AQL runtime; built with Clang 22.0.0 / LLD + `rocm-device-libs`, KDE `Performance` power profile on AC).

| Subsystem | Specification / Measured Baseline |
| --- | --- |
| APU | AMD Ryzen 7 PRO 8840HS (8C/16T Zen 4, AVX-512) + Radeon 780M (`gfx1103`, RDNA 3, 12 CUs / 6 WGPs, 64 KiB LDS/CU, 2 MiB L2) |
| Memory | 32.0 GiB dual-channel DDR5-5600 UMA (`29.02 GiB` OS `MemTotal`, `2.00 GiB` BIOS UMA VRAM carveout, `20.00 GiB` TTM GTT ceiling via `ttm.pages_limit=5242880` / `LimitMEMLOCK=20G`, `~0.98 GiB` firmware/kernel reserved) |
| iGPU Bandwidth | `80.0 GB/s` `DEVICE_LOCAL` read, `79.7 GB/s` `HOST_VISIBLE \| DEVICE_LOCAL` read, `70.9 GB/s` copy (`89.3%` of 89.6 GB/s DDR5-5600 peak) |
| iGPU Compute (2.70 GHz boost) | `16.09 TFLOPS` FP16 WMMA, `15.58 TOPS` INT8 WMMA, `6.92 TOPS` INT8 `v_dot4`, `3.07 TFLOPS` FP32 FMA |
| Power Envelope | `40 W` Performance APU PPT (`2.33–2.70 GHz` active SCLK; `~31 W` STAPM long-session sustained) |
| Storage | Internal LUKS2/ext4 NVMe: `3.47 GB/s` seq read (4T `O_DIRECT`), `3.49 GB/s` seq write (4T `O_DIRECT`), `85.7 µs` p50 random 4 KiB `O_DIRECT` (QD=1), `380k IOPS` at QD=32 |

---

## Hardware Usage & Roofline

![Radeon 780M Roofline](assets/roofline.svg)

![Memory Allocation and Sustained Power](assets/hardware_usage.svg)

- **Per-process RAM (`Pss + SwapPss + resident DRM`, `--kv int8 --chunk 2048` default, `Compact-v3-g11opt` 15.39 GB, `untracked_allocs=0 host_untracked_allocs=0` under `Q4_TRAP_HOST_ALLOC=1`):**
  - **`plain` (`1×8K`):** **`14.51 GiB`** (`14,675 MiB` inside `StaticPool`: `14,169 MiB` weights incl. `246.3 MiB` CS `lm_head` proxy, `368 MiB` scratch at `--chunk 2048`; `14.45 GiB` / `195 MiB` scratch at `--chunk 1024`).
  - **`parallel2` (`2×8K` w/ `--mtp`):** **`15.06 GiB`** (`15,208 MiB` inside `StaticPool`: `14,195 MiB` weights, `119 MiB` GDN, `378 MiB` scratch).
  - **`mtp` (`1×8K`, bare `--mtp`, `24K Q4_G64` draft head):** **`14.93 GiB`** (`Q4_G64` trunk default `STRATA_HALO_Q4_MTP_BITS=4`, `15,079 MiB` inside `StaticPool`; `14.96 GiB` with `=8` Q8 trunk).
  - **`mtp` (`1×32K`, built-in default `--max-ctx 32768 --chunk 2048 --pool-mib 18432`):** **`15.24–15.26 GiB`** (`15,400 MiB` inside `StaticPool`: `14,195 MiB` weights, `112 MiB` GDN, `406 MiB` scratch; `0` leaks across full harness suite).
  - **Breakdown:** `13.86 GiB` (`14,195 MiB`) `WeightsNonCoherent` (`2.26 GiB` `S8_K_T16`+`F32` dense trunk + `11.34 GiB` routed experts + `246.3 MiB` exact Cauchy-Schwarz `lm_head` Q4_G256 proxy + `25.5 MiB` in-place GPU `Q4_G64` `24K` draft head in 2 MiB-aligned non-coherent GTT), aliased single-stream `StaticPool` transient scratch (`368–406 MiB` at default `--chunk 2048`; `195 MiB` at `--chunk 1024`) + fixed `4 MiB` pre-allocated streaming snapshot buffer (`kSnapChunkBytes`) + persistent GDN/indexer (`-3.8 MiB` via RecoverSSM Cached-`u_t`) + paged INT8 KV + MTP drafter (`Q4AVEMA2` persistent Global EMA), and `~0.14–0.17 GiB` non-pool OS/KFD process overhead (zero ROCm runtime libraries).
  - **NVMe-only (`0 B` RAM idle):** `PLE-Q4.gguf` (`11.52 GB`, `--ple-io direct`), `embed_tokens` (`496.4 MiB` / `520.48 MB`, `--embed-io disk` with fixed pre-allocated LRU), and `Vision.strata` (`852 MiB` / `893 MB`, streamed in `32 MiB` chunks into transient pool during image encode — host peak RSS `883 → 41 MiB`, `0 MiB` extra GPU scratch for `S<=4096` — and freed immediately after; `vision_mib=0` idle).
  - Built-in default `--pool-mib` ceiling for `Compact-v3-g11opt` (MTP + 32K–64K KV + 2 slots + transient Vision): `18432` (`18 GiB`, safely inside both the `20.00 GiB` TTM GTT / systemd `memoryMax` ceiling and `75%` of `29.02 GiB` OS RAM = `21.76 GiB`).
- **Power & compute limits (quiet `Performance` profile, Stage-2 `-g11opt` 5-burst measured pass on `5a78c1a`):**
  - Plain `B=1` decode reads `2.97 GB/tok` empirically (`426.8 MB` hot-weighted experts; exact lossless Cauchy-Schwarz `lm_head` pruning skips `>95%` of `512 MB` exact head rows in `~4.2 ms`), achieving **`25.91–26.01 tok/s`** (`38.71 ms/step` @ `pos=128`, `41.25 ms` @ `pos=4096`, `37.9–40.7 W / 2700 MHz` `40 W` PPT — **`+15.6%`** over Phase-2 `22.42 tok/s`).
  - Under realistic expert routing, linear greedy verify windows run in **`50.03 ms` (`M=2`)**, **`59.73 ms` (`M=4`)**, **`64.50 ms` (`M=5`)**, **`67.37 ms` (`M=6`)**, and **`75.27 ms` (`M=8`)** at `pos0=128` (`51.87 / 59.94 / 65.63 / 68.50 / 75.94 ms` at `pos0=4096`), with `24K Q4_G64` draft head (`seed_root 0.585 ms`, `frontier b=1 1.405 ms`, `refresh_linear N=4 2.332 ms`) + `I.s_ovl` `commit || refresh` overlap. Default dynamic linear MTP (`--no-mtp-tree`, `STRATA_HALO_Q4_MTP_BITS=4`, `gen=128`) reaches **`47.60 tok/s` non-edit gm (`64.93` all, `code_edit 120.85`)** greedy (`T=0`), **`42.05 tok/s` non-edit gm (`50.26` all)** at `T=1.0 K=20` (with opt-in `--mtp-tree` reaching **`43.13 tok/s` non-edit gm / `51.46` all** — non-regressive over linear!), and **`61.39 tok/s`** (`2.37×` vs plain!) on `agent_think_tool` phase-temp `1.0 → 0.3`.
  - Cached delta prefill (`pos0 = 4096`, 29-point pow2 + non-pow2 sweep) climbs from **`151.4 tok/s` (`N=16`)** and **`313.3 tok/s` (`N=64`)** to **`406.1 tok/s` (`N=128`)**, **`579.9 tok/s` (`N=512`)**, and **`690.1 tok/s` (`N=1000`)** (`--chunk 1024`: `4K base 747.6 tok/s`), while default `--chunk 2048` lifts `N=1025..2048` by **`+3.5%..+11.6%`** (`4K base 769.6 tok/s`, `N=1536: 697.8 tok/s`, `N=2048: 683.4 tok/s`, `0/0` untracked allocs).
  - Real multi-turn Harness IPC (`bench_harness.py`, `32K` ctx, default `--chunk 2048`, `37.9 W / 2448 MHz`) achieves **`44.15 tok/s` Agent Weighted** (**`+46.8%`** vs Phase-2 `30.08 tok/s`!) and **`39.47 tok/s` Non-Edit GM** (`agent_turn1 56.44`, `short_tool_call 51.91`, `ctx16k dec128 30.04 tok/s`, session `STATS mean_decode_tps=36.21 / mean_prefill_tps=671.90`, `--parallel 2` **`B=2 agg 37.63 tok/s`** and solo **`spec=1 46.70 tok/s`**).

---

## Performance

Measured on a quiet `Performance`-profile `40 W` PPT envelope (`5a78c1a`) with `Qwen4-35B-A3B-Compact-v3-g11opt.strata`, `PLE-Q4.gguf` (`--ple-io direct`), `MTP-g11opt.strata`, `--embed-io disk`, `--kv int8 --chunk 2048` (engine default), `-DQ4_USE_KFD=ON`, `Q4_TRAP_HOST_ALLOC=1` (`untracked_allocs=0 host_untracked_allocs=0`).

### Throughput

| Workload | Measured | Physical Limit | Notes |
| --- | ---: | ---: | --- |
| Plain `B=1` decode (`short_code` / `short_math` / `code_edit`, `gen=128`) | **25.91 / 25.91 / 26.20 tok/s** | 26.9 tok/s *(pre-CS)* | Single-doorbell AQL graph replay + fused exact Cauchy-Schwarz `lm_head` + 8-row/4-row `S8_K_T16` GEMV (`38.71 ms/step`, `14.51 GiB`) |
| **Default dynamic MTP (`bare --mtp`, `T=1.0 K=20`, `gen=128`)** | **42.05 tok/s non-edit gm** *(Tree `--mtp-tree`: **43.13**; gm all **50.26 / 51.46**)* | — | Dynamic linear `M<=16` + `--lookup 4` + `Q4_G64` trunk + in-place GPU `24K Q4_G64` draft head (`1.405 ms` `b=1`) + fused `lm_head` Stage-1 + `I.s_ovl` overlap + zero-spill radix sampler; `phase 1.0 → 0.3` `agent_think_tool` **`61.39 tok/s`** (`2.37×`) |
| **Default dynamic MTP (`bare --mtp`, greedy `T=0`, `gen=128`)** | **47.60 tok/s non-edit gm** *(gm all **64.93**, `code_edit` **120.85**)* | — | `Q4_G64` trunk (`MTP_BITS=4` default; `=8`: `47.67` non-edit / `66.16` all / `127.39` edit); verify `M=4/5/6/8`: **`59.73 / 64.50 / 67.37 / 75.27 ms`** (`4K`: **`59.94 / 65.63 / 68.50 / 75.94 ms`**) |
| **Real Harness IPC (`bench_harness.py`, `32K` ctx, `Q4_TRAP_HOST_ALLOC=1`)** | **44.15 tok/s Agent Weighted** *(Non-Edit gm **39.47**)* | — | Session `STATS`: `mean_decode_tps=36.21`, `mean_prefill_tps=671.90`; `agent_turn1` **`56.44 tok/s`**, `short_tool_call` **`51.91 tok/s`**, `ctx16k dec128` **`30.04 tok/s`**, `15.24–15.26 GiB` true OS RAM (`37.9 W / 2448 MHz`) |
| Parallel `--parallel 2` (`SLOT_FORK` 3K prefix, `B=2` / solo `spec=1`) | **37.63 / 46.70 tok/s** | 45.6 tok/s agg (`B=2`) | Parameterized `B=2` AQL graph replay + CoW `SLOT_FORK` (`48` shared pages) + solo slot-0 speculative fast path (`15.06 GiB` true OS RAM) |
| **Cached delta prefill (`pos0 = 4096`, `N = 16 / 64 / 128 / 512 / 1000`)** | **151.4 / 313.3 / 406.1 / 579.9 / 690.1 tok/s** | `80 GB/s` → `13.86 TFLOPS` | `105.7 / 204.3 / 315.2 / 882.9 / 1449.0 ms` (`--chunk 1024`); default `--chunk 2048` lifts `N=1025..2048` by `+3.5%..+11.6%` (`1536`: **`697.8`**, `2048`: **`683.4 tok/s`**) |
| Full prefill `4K` (`chunk=2048` default / `1024`) / `16K` | **769.6 / 747.6 / 664.2 tok/s** | ~2,306 tok/s @ 40W PPT *(~2,677 boost)* | `6.01 GFLOPs/tok` active (`2K` QSA sparse); `4K` TTFT `5.32 s` / `5.48 s`, `16K` `24.67 s` (`37.9–40.7 W` PPT) |
| **Cold load to `READY`** | **6.10 s** *(plain `5.47–5.58 s`)* | ~4.4 s NVMe read | Non-coherent 2 MiB-aligned GTT expert alloc + `2×32 MiB` double-buffered async GPU blit + persistent `DirectIoThreadPool` + `93` monotonic `LOAD_PROGRESS` ticks |

*(Measured in the Stage-2 thermally-gated 5-burst pass on `5a78c1a` (`-g11opt.strata`) via `bench/e2e/bench_roofline.py`, `bench/e2e/bench_harness.py`, and `bench/e2e/plot_roofline.py` — see [docs/BENCHMARK.md §6](docs/BENCHMARK.md#6-stage-2-g11opt-re-benchmark-scorecard) for full 29-point roofline, drafting, `MTP_BITS=4` vs `8` A/B, and harness tables.)*

**Built-in engine defaults (`B=1`):** `qwen4-engine` requires lossless repacked `-g11opt.strata` checkpoints (`tile_layout_id=2` `S8_K_T16`, `inv_sxd`, `F32` HC inject, 2 MiB Sec 1/4 alignment — produced via `python3 scripts/fetch_checkpoint.py --from-local <dir> --out-dir <dir> --pack compact-v3 --out-suffix g11opt --verify`) and dictates its own runtime defaults (`--pool-mib 18432 --kv int8 --max-ctx 32768 --chunk 2048 --ple-io auto` (`direct`) `--embed-io auto` (`disk`)), so callers (`services.qwen4-engine`, `chardx`) only need to supply model paths unless overriding a flag. Passing bare `--mtp Qwen4-35B-A3B-MTP-g11opt.strata` automatically enables dynamic cost-benefit linear MTP (`--no-mtp-tree --mtp-max-n 16 --mtp-expert-model auto` [`TierC`], `STRATA_HALO_Q4_MTP_BITS=4` `Q4_G64` trunk default — pass `STRATA_HALO_Q4_MTP_BITS=8` for Q8) with the in-place GPU `Q4_G64` adaptive draft head (`--mtp-vocab 24576`, `Q4AVEMA2` persistent Global EMA via `--mtp-vocab-file PATH`, auto-defaulting to `$STATE_DIRECTORY/mtp_vocab_ema.bin` under systemd and wired by default in `nix/module.nix` via `StateDirectory = "qwen4-engine"`) and suffix lookup (`--lookup 4`; pass `--lookup 0` to disable), adapting automatically across any target temperature (`T=0.0`, `0.3`, `0.7`, `1.0`) and phase-dependent `DECODE` temperature transitions (`post_temp`, `think_start_id`, `think_end_id`, `in_think`). Legacy pre-repack runtime paths, static MTP flags (`--spec`, `--mtp-conf`, `--lookup-max-t`), and the legacy Section 2 `--mtp-screen` head have been removed; pass `--mtp-tree` for opt-in branching tree speculative verification (see [docs/BENCHMARK.md](docs/BENCHMARK.md) for full metrics).

### Accuracy

Teacher-forced evaluation on 192 positions (`code_edit`, `prefill_1k`, `prefill_4k`, `--chunk 1024 --kv int8`) against FP32 reference logits:

| Build | `avg_nll` | Perplexity | Mean KL | Max KL | Top-1 Match | NaN |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| `qwen4-engine` (`--chunk 1024 --kv int8`) | **`3.7541`** | **`42.70`** | **`0.1879`** | **`8.085`** | **`88.02%`** | `false` |

Repeat determinism on `prefill_1k` (`N=1024`, default `HALO=2`) is **`R39 max_abs=0.0000000000, cos=1.00000000`**; `Plain(CS=1,FUSED=1) == Plain(CS=0,FUSED=0)` is **64/64 bit-identical** (`T=0` & `T=1.0 K=20`) and `Linear(FUSED=1,Q4HEAD=1,OVL=1) == Linear(FUSED=0) == Linear(OVL=0)` is **64/64 bit-identical** (`T=0` & `T=1.0 K=20`; `64/64` across all modes under `STRATA_HALO_Q4_EXACT=1`), with exact multi-turn EOS `Plain == Linear == Tree` (`20/20 + 32/32`); lossless zero-spill GPU radix rejection sampling runs on all speculative windows; **`10/10 ctest` (`0.69 s`)** (`8` CPU + `2` GPU) and `harness_roundtrip_test.py` (KV/GDN `32/32`, CoW `SLOT_FORK`/`SLOT_TRUNCATE` `16/16`, reverse load `8/8`, `.tok` + `SUFFIX_SEED` + `STATS`) pass under `Q4_TRAP_HOST_ALLOC=1` (`untracked_allocs=0 host_untracked_allocs=0`).

### Checkpoints (`scripts/fetch_checkpoint.py`)

Download and losslessly repack upstream `.strata` checkpoints to `gfx1103`-optimized `-g11opt.strata` (`S8_K_T16` pre-swizzle, `inv_sxd`, `F32` HC inject, lossless Cauchy-Schwarz `lm_head` proxy, 2 MiB Sec 1/4 alignment) in one step:

```bash
# Compact-v3 (~15.39 GB) + MTP (~378 MB) + PLE + tokenizer (or pass --from-local <dir>)
python3 scripts/fetch_checkpoint.py --pack compact-v3 --out-dir /path/to/models --out-suffix g11opt --verify

# Optional ~18.5-19.5 GiB Balanced-Q4 target (fits 20 GiB GTT ceiling)
python3 scripts/fetch_checkpoint.py --pack balanced-q4 --out-dir /path/to/models --out-suffix g11opt --verify
```

---

## Build & Installation

### Nix Flake

Default `useKfd = true` (`-DQ4_USE_KFD=ON`) uses Clang/LLD, `rocm-device-libs`, and header-only HIP includes strictly at build time; the resulting runtime closure contains **zero ROCm, LLVM, X11, or OpenGL libraries** (only `zstd`, `glibc`, `libstdc++`, `libgcc_s`).

```bash
# Build zero-ROCm qwen4-engine (defaults to gfx1103)
nix build

# Override HIP architecture or compile concurrency
nix build --impure --expr '
  (builtins.getFlake (toString ./.)).packages.x86_64-linux.qwen4-engine.override {
    hipArch = "gfx1103";
    hipCompileJobs = 2;
  }
'

# Development shell (cmake, ninja, ccache, build-time AOT HIP toolchain, zstd)
nix develop
```

To consume from a NixOS flake (`nixos-config/flake.nix`):

```nix
inputs.qwen4-780m = {
  url = "github:michaelpoluektov/radeon-slop-engine";
  inputs.nixpkgs.follows = "nixpkgs";
};
```

Expose the binary via `inputs.qwen4-780m.packages.${pkgs.stdenv.hostPlatform.system}.qwen4-engine` or import `inputs.qwen4-780m.nixosModules.default` and configure `services.qwen4-engine`.

### CMake / Ninja

Requires Clang/LLD with AMDGPU support, `rocm-device-libs`, header-only HIP includes (`HIP_PATH` / `ROCM_PATH`) at build time, CMake ≥ 3.24, Ninja, and `libzstd`. `-DQ4_USE_KFD=ON` is the default (pass `-DQ4_USE_KFD=OFF` for legacy `libamdhip64`). `ccache` (`CCACHE_DEPEND=1` HIP direct mode) and `ld.lld` are detected automatically.

```bash
cmake -S engine -B build/engine -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/engine -j2
ctest --test-dir build/engine --output-on-failure
cmake --install build/engine --prefix /usr/local
```

---

## Documentation

- [docs/SPEC.md](docs/SPEC.md) — Concise clean-room engine specification & non-obvious `gfx1103` discoveries for a future custom-checkpoint rewrite
- [docs/BENCHMARK.md](docs/BENCHMARK.md) — Quiet `Performance`-profile scorecard (`-g11opt` Stage-2 5-burst pass + trace-driven MTP study & verification gates)
- [docs/HARNESS_API.md](docs/HARNESS_API.md) — Engine ↔ Harness stdin/stdout IPC (`LOAD_PROGRESS`, KV/GDN snapshots, `MEM_STATS`)
- [docs/KFD_AQL_DESIGN.md](docs/KFD_AQL_DESIGN.md) — Direct `/dev/kfd` + HSA AQL + AOT `.hsaco` runtime design
- [docs/NIX_PACKAGING.md](docs/NIX_PACKAGING.md) — Nix flake, zero-ROCm runtime closure, and NixOS module guide
- [docs/HARDWARE.md](docs/HARDWARE.md) — Measured DDR5-5600 / Radeon 780M / NVMe roofline characterization
- [docs/STRATA_CHECKPOINTS.md](docs/STRATA_CHECKPOINTS.md) — Strata v1.2 checkpoint format and quantization provenance
- [docs/ARCHITECTURE_AUDIT.md](docs/ARCHITECTURE_AUDIT.md) — Engine architecture audit & Strata-compatible ~18–20 GiB pack checklist
- [docs/CUSTOM_QUANT_DESIGN.md](docs/CUSTOM_QUANT_DESIGN.md) — Future custom `gfx1103` INT8-WMMA-native checkpoint & 2-codec quantization scheme (`Q4_T16`/`Q8_T16`, `TILE_16x64_W32`)
- [docs/PERF_RESEARCH.md](docs/PERF_RESEARCH.md) — Performance research notes and ranked optimization roadmap (A1–A9)
