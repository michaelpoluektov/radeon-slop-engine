# radeon-slop-engine

This is a slop inference engine targeting `Qwen4-35B-A3B` on the laptop that I happen to own (ThinkPad P14s AMD Gen 5). The only thing authored and reviewed by a human in this project is this here line of text. Everything following it is wholly LLM generated.

## Overview

Zero-ROCm direct `/dev/kfd` + HSA AQL (`gfx1103`) inference engine for Qwen4-35B-A3B (`Compact-v3`, Strata v1.2 format), derived from `strata-q4-lite`. Compiles AOT `gfx1103` kernels at build time via Clang/LLD + `rocm-device-libs` + header-only HIP headers (`1e9bd4f` baseline: `3.96 MiB` binary, `672` kernels, `1,075 KiB` `.hip_fatbin`; Phase-2 performance-model kernel unification targets `0` spills and `<=210` kernels — see [docs/BENCHMARK.md](docs/BENCHMARK.md)) and links **zero ROCm runtime libraries** — strictly 5 `DT_NEEDED` shared libraries (`libzstd`, `libstdc++`, `libm`, `libgcc_s`, `libc`). Supports 1–2 concurrent streams (parameterized AQL graph replay), dynamic cost-benefit speculative decoding (linear/opt-in tree MTP up to `M=16` with adaptive sparse `S8_K` draft vocab — Phase-2 default `M=24,576` with zero-alloc `Q4AVEMA2` persistent Global EMA — `TierC` `ExpertCostModel`, RecoverSSM Cached-`u_t` GDN commit, suffix lookup + ShadowSAM, zero-spill O(1)-in-`K` radix GPU sampler, and phase-dependent temperature switching), hard-bounded unified-memory allocation (`StaticPool`, `untracked_allocs=0` and `host_untracked_allocs=0` enforced via `Q4_TRAP_HOST_ALLOC=1`), NVMe offload of PLE / `embed_tokens` / idle Vision weights, and line-oriented stdin/stdout IPC (`--serve`) with `LOAD_PROGRESS`, mean & live TPS telemetry, and KV/GDN state persistence (`4 MiB` fixed streaming snapshot buffer).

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

- **Per-process RAM (`Pss + SwapPss + resident DRM`, `--kv int8 --chunk 1024`, `Compact-v3` 15.26 GB, `untracked_allocs=0 host_untracked_allocs=0` under `Q4_TRAP_HOST_ALLOC=1`):**
  - **`plain` (`1×8K`):** **`14.04 GiB`** (`14,373 MiB` peak true OS RAM; `14,225 MiB` inside `StaticPool`, `193 MiB` scratch).
  - **`parallel2` (`2×8K`):** **`14.16 GiB`** (`14,500 MiB` peak true OS RAM; `14,354 MiB` inside `StaticPool`, `193 MiB` scratch).
  - **`mtp` (`1×8K`, bare `--mtp`):** **`14.41 GiB`** (`~14,756 MiB` peak true OS RAM; `14,607–14,611 MiB` inside `StaticPool`, `-198 MiB` vs historical `14,805 MiB` static baseline).
  - **`mtp` (`1×32K`, built-in default `--max-ctx 32768 --pool-mib 18432`):** **`14.75–14.76 GiB`** (`15,109–15,115 MiB` peak true OS RAM; `14,932 MiB` inside `StaticPool`).
  - **Breakdown:** `13.57 GiB` (`13,898 MiB`) `WeightsNonCoherent` (`2.24 GiB` dense trunk + `11.34 GiB` routed experts in non-coherent GTT), aliased single-stream `StaticPool` transient scratch (`193–203 MiB`, `-130 MiB` via `F1–F8` scratch aliasing) + fixed `4 MiB` pre-allocated streaming snapshot buffer (`kSnapChunkBytes`, Commit `1e9bd4f`) + persistent GDN/indexer (`-3.8 MiB` via RecoverSSM Cached-`u_t`) + paged INT8 KV + MTP drafter with adaptive sparse `S8_K` draft vocab (`0 MiB` head copy; Phase-2 default `M=24,576` adds `+16.5 MiB` `emb_dev`/`HostControl` slab vs `16K`, plus `Q4AVEMA2` persistent Global EMA), and `~0.14–0.17 GiB` non-pool OS/KFD process overhead (zero ROCm runtime libraries).
  - **NVMe-only (`0 B` RAM idle):** `PLE-Q4.gguf` (`11.52 GB`, `--ple-io direct`), `embed_tokens` (`496.4 MiB` / `520.48 MB`, `--embed-io disk` with fixed pre-allocated LRU), and `Vision.strata` (`852 MiB` / `893 MB`, streamed in `32 MiB` chunks into transient pool during image encode — host peak RSS `883 → 41 MiB`, `0 MiB` extra GPU scratch for `S<=4096` — and freed immediately after; `vision_mib=0` idle).
  - Built-in default `--pool-mib` ceiling for Compact-v3 (MTP + 32K–64K KV + 2 slots + transient Vision): `18432` (`18 GiB`, safely inside both the `20.00 GiB` TTM GTT / systemd `memoryMax` ceiling and `75%` of `29.02 GiB` OS RAM = `21.76 GiB`).
- **Power & compute limits (quiet `Performance` profile):**
  - Plain `B=1` decode reads `2.97 GB/tok` empirically (`426.8 MB` hot-weighted experts vs `378.1 MB` uniform; `6.70 GFLOPs/tok` short ctx / `7.03 GFLOPs/tok` @ 4K incl. `1.02 GFLOPs` `lm_head` → `AI ≈ 2.25–2.36 FLOPs/B`), sustaining `~82–84%` of the `80.0 GB/s` DDR5-5600 read ceiling (`38.2 W / 2663 MHz` cool PPT; `32.3 W / 2532 MHz` long-run STAPM).
  - Under realistic expert routing (`26.3` / `31.4` / `46.5` unique experts/layer), `M=6`, `M=8`, and `M=16` speculative verify windows run in **`68.4 ms`**, **`74.1 ms`** (`~68%` BW SOL; `81.7 ms` at `4K` ctx, `+32.4%` vs pre-opt), and **`93.9 ms`** (`N>=5` hybrid persistent MoE + RecoverSSM Cached-`u_t` + `lm_head` `N=5..7` GEMV + zero-spill radix sampler `0.25–0.26 ms` O(1) in `top_k`). Default dynamic linear MTP (`M<=16`, adaptive `16K` S8_K vocab, `TierC` `ExpertCostModel`) reaches **`46.8–49.2 tok/s` agg (`50.6–54.8 gm`)** greedy (`code_edit` **`115–123 tok/s`**) and **`45.9–46.9 tok/s` agg (`45.1–46.5 gm`)** at `T=1.0 K=20/64` (`~1.5–1.8 tok/J`, >2× energy efficiency vs plain decode), with phase-dependent sampling (`T=1.0` in `<think>`, `T=0.3` outside) adding another **`+7.4%`** E2E (`+8.4–8.8%` post-`</think>`).
  - Cached delta prefill (`pos0 = 4096`) climbs monotonically across the bandwidth-to-compute knee from `137 tok/s` at `N=16` (`0.83 TFLOPS`, `52%` BW) to `438 tok/s` at `N=128` (`2.63 TFLOPS`) and `678 tok/s` at `N=512` (`4.07 TFLOPS`), with zero power-of-2 dispatch cliffs (Commit 9 unified `k_moe_v3_64xsmall` + LDS-cached `block_topk_lds_kernel` adds a further `1.6–2.6%` prefill / `2.15%` 8K QSA gain).
  - Full prefill (`chunk = 1024`) saturates the `40 W` APU PPT cap (`40.2 W`), settling SCLK from `2700 MHz` to `2326 MHz` (`13.86 TFLOPS` sustained WMMA ceiling, ridge `173 FLOPs/B`; `2240 MHz` median on `16K` prefill). Dense `S8_K` WMMA kernels reach `8.50 TOPS` (`61%` of sustained PPT peak; remaining cycles are per-64-element scale dequant ALU and LDS barriers). Routed MoE (`32 tok/expert` avg, `AI ≈ 131 FLOPs/B`) is split between the `~152 ms/chunk` DDR5 weight-read floor (`12.18 GB / 80 GB/s`) and per-64-group dequant+WMMA.

---

## Performance

Measured on a quiet `Performance`-profile `40 W` PPT (and steady `28–31 W` STAPM) envelope with `Qwen4-35B-A3B-Compact-v3.strata`, `PLE-Q4.gguf` (`--ple-io direct`), `MTP.strata`, `--embed-io disk`, `--kv int8 --chunk 1024`, `-DQ4_USE_KFD=ON`, `Q4_TRAP_HOST_ALLOC=1` (`untracked_allocs=0 host_untracked_allocs=0`).

### Throughput

| Workload | Measured | Physical Limit | Notes |
| --- | ---: | ---: | --- |
| Plain `B=1` decode (`short_code` / `short_math` / `code_edit`) | **22.5 / 22.6 / 22.7 tok/s** | 26.9 tok/s | Single-doorbell AQL graph replay + concurrent projection dispatch; ~84% DDR5-5600 SOL (`44.5 ms/step`) |
| **Default dynamic MTP (`bare --mtp`, `32K` ctx, `T=1.0`, `top_k=20 / 64`)** | **45.9 / 46.9 tok/s agg** *(gm **45.1 / 46.5**)* | — | Dynamic linear `M<=16` + `--lookup 4` + adaptive `16K` S8_K vocab (`0 MiB` head copy) + `TierC` `ExpertCostModel` + zero-spill O(1)-in-`K` radix sampler (`code_edit` **`~101 tok/s`** at `T=1.0`; phase-temp `1.0 → 0.3` adds **`+7.4%`** E2E) |
| **Default dynamic MTP (`bare --mtp`, `32K` ctx, greedy `T=0`)** | **46.8–49.2 tok/s agg** *(gm **50.6–54.8**)* | — | `code_edit` **`115–123 tok/s`**, `prefill_4k` up to **`53.6 tok/s`**; verify `N=6/8/16`: **`68.4 / 74.1 / 93.9 ms`** (`4K N=8`: **`81.7 ms`**); adaptive vocab multilingual speedups: Chinese **`+33.5%`**, Norwegian **`+19.7%`** |
| Parallel `B=2` decode (`2×8K`, short / real `3K×2K`) | **36.6 / 35.1 tok/s agg** | 45.6 tok/s agg | Parameterized `B=2` AQL graph replay + grouped Q8 MoE dedup (`77%–80%` SOL; `14.16 GiB` true OS RAM) |
| **Cached delta prefill (`pos0 = 4096`, `N = 16 / 32 / 64 / 128 / 256 / 512`)** | **137 / 204 / 298 / 438 / 558 / 678 tok/s** | `80 GB/s` → `13.86 TFLOPS` | `116.7 / 157.2 / 214.9 / 292.3 / 459.2 / 755.4 ms`; 100% strictly monotonic across arbitrary non-pow2 sizes (`cached_turn2` `231` new tok: **`485 tok/s`**, `0.48 s` TTFT) |
| Full prefill `1K` / `4K` / `16K` | **821 / 826 / 721 tok/s** | ~2,306 tok/s @ 40W PPT *(~2,677 boost)* | `6.01 GFLOPs/tok` active (`2K` QSA sparse); TTFT: `1.25 s` / `4.96 s` / `22.74 s` (`short_code` `72` tok: **`326 tok/s`**, `0.22 s` TTFT; `40.2 W` PPT, `2326 MHz` SCLK) |
| **Cold load to `READY`** | **5.2–6.1 s** | ~4.4 s NVMe read | Non-coherent GTT expert alloc + `2×32 MiB` double-buffered async GPU blit + persistent `DirectIoThreadPool` (eliminated `6.4–12.5 s → 0.52 s` 16.1% stall) + monotonic `LOAD_PROGRESS` IPC |

*(Table above reflects the `1e9bd4f` / Commits 1–10 baseline; post-merge Phase-2 thermally-safe 5-burst re-benchmark & regenerated roofline SVGs are tracked via `bench/e2e/bench_roofline.py`, `bench/e2e/bench_harness.py`, and `bench/e2e/plot_roofline.py`.)*

**Built-in engine defaults (`B=1`):** `qwen4-engine` dictates its own runtime defaults (`--pool-mib 18432 --kv int8 --max-ctx 32768 --chunk 1024 --ple-io auto` (`direct`) `--embed-io auto` (`disk`)), so callers (`services.qwen4-engine`, `chardx`) only need to supply model paths unless overriding a flag. Passing bare `--mtp Qwen4-35B-A3B-MTP.strata` automatically enables dynamic cost-benefit linear MTP (`--no-mtp-tree --mtp-max-n 16 --mtp-expert-model auto` [`TierC`], `STRATA_HALO_Q4_MTP_BITS=8` default pending Q4 trunk A/B) with the adaptive sparse `S8_K` draft vocab (`--mtp-vocab 24576`, `Q4AVEMA2` persistent Global EMA via `--mtp-vocab-file PATH`, auto-defaulting to `$STATE_DIRECTORY/mtp_vocab_ema.bin` under systemd and wired by default in `nix/module.nix` via `StateDirectory = "qwen4-engine"`) and suffix lookup (`--lookup 4`; pass `--lookup 0` to disable), adapting automatically across any target temperature (`T=0.0`, `0.3`, `0.7`, `1.0`) and phase-dependent `DECODE` temperature transitions (`post_temp`, `think_start_id`, `think_end_id`, `in_think`). Legacy static MTP flags (`--spec`, `--mtp-conf`, `--lookup-max-t`) and 18 ignored stub flags have been removed; pass `--mtp-tree` for opt-in branching tree speculative verification or `--mtp-screen` for the opt-in Section 2 screen head (see [docs/BENCHMARK.md](docs/BENCHMARK.md) for full metrics).

### Accuracy

Teacher-forced evaluation on 192 positions (`code_edit`, `prefill_1k`, `prefill_4k`, `--chunk 1024 --kv int8`) against FP32 reference logits:

| Build | `avg_nll` | Perplexity | Mean KL | Max KL | Top-1 Match | NaN |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| `qwen4-engine` (`--chunk 1024 --kv int8`) | **`3.7541`** | **`42.70`** | **`0.1879`** | **`8.085`** | **`88.02%`** | `false` |

All Commits 5–9 scratch/kernel refactors are **192/192 bit-exact** (`mean_kl=0.0`, `R39 max_abs_diff=0.00000000`); `prefill_16k` needle retrieval passes (`expect_ok=true`); lossless zero-spill GPU radix rejection sampling runs on all speculative windows; `--tree-selftest` (fast & `EXACT=1`) passes with `0.000000` diff; KV/GDN save/load roundtrip (`32/32`), CoW `SLOT_FORK` / `SLOT_TRUNCATE` (`16/16`), and reverse load (`8/8`) are 100% bit-identical under `Q4_TRAP_HOST_ALLOC=1` (`untracked_allocs=0 host_untracked_allocs=0`).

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

- [docs/BENCHMARK.md](docs/BENCHMARK.md) — Quiet `Performance`-profile scorecard, trace-driven empirical MTP & `B=1`/`B=2` optimization study, and verification gates
- [docs/HARNESS_API.md](docs/HARNESS_API.md) — Engine ↔ Harness stdin/stdout IPC (`LOAD_PROGRESS`, KV/GDN snapshots, `MEM_STATS`)
- [docs/KFD_AQL_DESIGN.md](docs/KFD_AQL_DESIGN.md) — Direct `/dev/kfd` + HSA AQL + AOT `.hsaco` runtime design
- [docs/NIX_PACKAGING.md](docs/NIX_PACKAGING.md) — Nix flake, zero-ROCm runtime closure, and NixOS module guide
- [docs/HARDWARE.md](docs/HARDWARE.md) — Measured DDR5-5600 / Radeon 780M / NVMe roofline characterization
- [docs/STRATA_CHECKPOINTS.md](docs/STRATA_CHECKPOINTS.md) — Strata v1.2 checkpoint format and quantization provenance
- [docs/ARCHITECTURE_AUDIT.md](docs/ARCHITECTURE_AUDIT.md) — Engine architecture audit & Strata-compatible ~18–20 GiB pack checklist
- [docs/CUSTOM_QUANT_DESIGN.md](docs/CUSTOM_QUANT_DESIGN.md) — Future custom `gfx1103` INT8-WMMA-native checkpoint & 2-codec quantization scheme (`Q4_T16`/`Q8_T16`, `TILE_16x64_W32`)
- [docs/PERF_RESEARCH.md](docs/PERF_RESEARCH.md) — Performance research notes and ranked optimization roadmap (A1–A9)
