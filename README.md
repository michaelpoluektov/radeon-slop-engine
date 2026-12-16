# radeon-slop-engine

This is a slop inference engine targeting `Qwen4-35B-A3B` on the laptop that I happen to own (ThinkPad P14s AMD Gen 5). The only thing authored and reviewed by a human in this project is this here line of text. Everything following it is wholly LLM generated.

## Overview

Zero-ROCm direct `/dev/kfd` + HSA AQL (`gfx1103`) inference engine for Qwen4-35B-A3B (`Compact-v3`, Strata v1.2 format), derived from `strata-q4-lite`. Compiles AOT `gfx1103` kernels at build time via Clang/LLD + `rocm-device-libs` + header-only HIP headers (**`3.64 MiB`** release binary, **`506`** GPU kernels across 34 TUs, **`755.0 KiB`** `.hip_fatbin` [`-29.8%` vs `1e9bd4f`], **`0` VGPR/LDS spills**, max VGPR `128`, max TU compile `7.28 s` — verified by `tools/audit_hsaco.py`; see [docs/BENCHMARK.md](docs/BENCHMARK.md)) and links **zero ROCm runtime libraries** — strictly 5 `DT_NEEDED` shared libraries (`libzstd`, `libstdc++`, `libm`, `libgcc_s`, `libc`). Supports 1–2 concurrent streams (parameterized AQL graph replay), performance-model-driven unified GPU kernels (`QuantGemvEngine`, `QuantWmmaEngine`, `QsaAttnEngine`, `GdnEngine`, `QsaSelectEngine`), dynamic cost-benefit speculative decoding (linear/opt-in tree MTP up to `M=16` with adaptive sparse `S8_K` draft vocab — default `M=24,576` with zero-alloc `Q4AVEMA2` persistent Global EMA — `TierC` `ExpertCostModel`, RecoverSSM Cached-`u_t` GDN commit, suffix lookup + ShadowSAM, zero-spill O(1)-in-`K` radix GPU sampler, and phase-dependent temperature switching), lossless checkpoint repacker & engine consumers (`tools/strata_repack`: `S8_K_T16` pre-swizzle, `inv_sxd`, lossless Cauchy-Schwarz `lm_head` pruning, 2 MiB alignment), hard-bounded unified-memory allocation (`StaticPool`, `untracked_allocs=0` and `host_untracked_allocs=0` enforced via `Q4_TRAP_HOST_ALLOC=1`), NVMe offload of PLE / `embed_tokens` / idle Vision weights, and line-oriented stdin/stdout IPC (`--serve`) with `LOAD_PROGRESS`, lock-free mean & live TPS telemetry (`STATS`/`TPS_LIVE`), and KV/GDN state persistence (`4 MiB` fixed streaming snapshot buffer).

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
  - **`plain` (`1×8K`):** **`14.06 GiB`** (`14,398 MiB` peak true OS RAM; `14,225 MiB` inside `StaticPool`, `193 MiB` scratch).
  - **`parallel2` (`2×8K`):** **`14.19 GiB`** (`14,354 MiB` inside `StaticPool`, `193 MiB` scratch; `14.59 GiB` with `--mtp --parallel 2`).
  - **`mtp` (`1×8K`, bare `--mtp`, `M=24,576`):** **`14.45 GiB`** (`Q4_G64` trunk default, `STRATA_HALO_Q4_MTP_BITS=4`; `14.47 GiB` with `=8` Q8 trunk).
  - **`mtp` (`1×32K`, built-in default `--max-ctx 32768 --pool-mib 18432`):** **`14.78–14.80 GiB`** (`14,950 MiB` inside `StaticPool`: `13,898 MiB` weights, `112 MiB` GDN, `231 MiB` scratch; `0` leaks across full harness suite).
  - **Breakdown:** `13.57 GiB` (`13,898 MiB`) `WeightsNonCoherent` (`2.24 GiB` dense trunk + `11.34 GiB` routed experts in non-coherent GTT), aliased single-stream `StaticPool` transient scratch (`193–231 MiB` at `--chunk 1024`; `366 MiB` at `--chunk 2048`) + fixed `4 MiB` pre-allocated streaming snapshot buffer (`kSnapChunkBytes`) + persistent GDN/indexer (`-3.8 MiB` via RecoverSSM Cached-`u_t`) + paged INT8 KV + MTP drafter with adaptive sparse `S8_K` draft vocab (`0 MiB` head copy; default `M=24,576` + zero-alloc `Q4AVEMA2` persistent Global EMA), and `~0.14–0.17 GiB` non-pool OS/KFD process overhead (zero ROCm runtime libraries).
  - **NVMe-only (`0 B` RAM idle):** `PLE-Q4.gguf` (`11.52 GB`, `--ple-io direct`), `embed_tokens` (`496.4 MiB` / `520.48 MB`, `--embed-io disk` with fixed pre-allocated LRU), and `Vision.strata` (`852 MiB` / `893 MB`, streamed in `32 MiB` chunks into transient pool during image encode — host peak RSS `883 → 41 MiB`, `0 MiB` extra GPU scratch for `S<=4096` — and freed immediately after; `vision_mib=0` idle).
  - Built-in default `--pool-mib` ceiling for Compact-v3 (MTP + 32K–64K KV + 2 slots + transient Vision): `18432` (`18 GiB`, safely inside both the `20.00 GiB` TTM GTT / systemd `memoryMax` ceiling and `75%` of `29.02 GiB` OS RAM = `21.76 GiB`).
- **Power & compute limits (quiet `Performance` profile, Phase-2 5-burst measured pass):**
  - Plain `B=1` decode reads `2.97 GB/tok` empirically (`426.8 MB` hot-weighted experts vs `378.1 MB` uniform; `6.70 GFLOPs/tok` short ctx / `7.03 GFLOPs/tok` @ 4K incl. `1.02 GFLOPs` `lm_head` → `AI ≈ 2.25–2.36 FLOPs/B`), sustaining `~82–84%` of the `80.0 GB/s` DDR5-5600 read ceiling (`41.3 W / 2700 MHz` fresh 40 W PPT; `22.42 tok/s` geomean, `44.56 ms/step`).
  - Under realistic expert routing (`26.3` / `31.4` unique experts/layer), linear greedy verify windows run in **`65.53 ms` (`M=5`)**, **`70.58 ms` (`M=6`)**, and **`78.61 ms` (`M=8`)** at `pos0=128` (`69.25 / 74.49 / 84.38 ms` at `pos0=4096`; branching tree adds `+4.1–6.6 ms`). Default dynamic linear MTP (`--no-mtp-tree`, `M=24,576` adaptive S8_K vocab, `TierC` `ExpertCostModel`, `STRATA_HALO_Q4_MTP_BITS=4` `Q4_G64` trunk, `gen=128`) reaches **`40.26 tok/s` non-edit gm (`49.54` all)** greedy (`T=0`) and **`38.55 tok/s` non-edit gm (`51.38` all)** at `T=1.0 K=20` (`-4.2%..-15.4%` faster drafting vs `=8` Q8 trunk: `40.14` T=0 / `37.78` T=1.0 non-edit gm, `code_edit 76.33 / 93.39`, and **`41.39 tok/s`** on `agent_think_tool` phase-temp `1.0 → 0.3`).
  - Cached delta prefill (`pos0 = 4096`, 29-point pow2 + non-pow2 sweep) climbs from **`119.8 tok/s` (`N=16`)** and **`272.5 tok/s` (`N=64`)** to **`379.8 tok/s` (`N=128`)**, **`583.9 tok/s` (`N=512`)**, and **`731.8 tok/s` (`N=1024`)** with `--chunk 1024` (`4K base 776.5 tok/s`), while `--chunk 2048` lifts `N=1025..2048` by **`+6.5%..+9.7%`** (`4K base 785.1 tok/s`, `N=2048: 721.6 tok/s`, `0/0` untracked allocs).
  - Full prefill saturates the `40 W` APU PPT cap (`38–40 W`), settling SCLK from `2700 MHz` to `2240–2326 MHz` (`13.86 TFLOPS` sustained WMMA ceiling, ridge `173 FLOPs/B`). Real multi-turn Harness IPC (`bench_harness.py`, `32K` ctx, `38.05 W / 2313 MHz`) achieves **`30.08 tok/s` Agent Weighted** (`29.90 tok/s` Non-Edit gm, `short_tool_call 44.80 tok/s`, `ctx16k dec128 27.02 tok/s`, session `STATS mean_decode_tps=28.68 / mean_prefill_tps=657.27`, `--parallel 2` `B=2 agg 32.69 tok/s` and solo `spec=1 41.42 tok/s`).

---

## Performance

Measured on a quiet `Performance`-profile `40 W` PPT (and steady `28–31 W` STAPM) envelope with `Qwen4-35B-A3B-Compact-v3.strata`, `PLE-Q4.gguf` (`--ple-io direct`), `MTP.strata`, `--embed-io disk`, `--kv int8 --chunk 1024`, `-DQ4_USE_KFD=ON`, `Q4_TRAP_HOST_ALLOC=1` (`untracked_allocs=0 host_untracked_allocs=0`).

### Throughput

| Workload | Measured | Physical Limit | Notes |
| --- | ---: | ---: | --- |
| Plain `B=1` decode (`short_code` / `short_math` / `code_edit`, `gen=128`) | **22.42 / 22.39 / 22.46 tok/s** | 26.9 tok/s | Single-doorbell AQL graph replay + concurrent projection dispatch; ~84% DDR5-5600 SOL (`44.56 ms/step`, `14.06 GiB`) |
| **Default dynamic MTP (`bare --mtp`, `T=1.0 K=20`, `gen=128`)** | **38.55 tok/s non-edit gm** *(gm all **51.38**)* | — | Dynamic linear `M<=16` + `--lookup 4` + `Q4_G64` trunk (`STRATA_HALO_Q4_MTP_BITS=4` default) + adaptive `24K` S8_K vocab (`0 MiB` head copy) + `TierC` `ExpertCostModel` + zero-spill radix sampler (`MTP_BITS=8`: `37.78` non-edit gm / `51.09` all, `code_edit` **`93.39 tok/s`**, phase-temp `1.0 → 0.3` `agent_think_tool` **`41.39 tok/s`**) |
| **Default dynamic MTP (`bare --mtp`, greedy `T=0`, `gen=128`)** | **40.26 tok/s non-edit gm** *(gm all **49.54**)* | — | `Q4_G64` trunk (`MTP_BITS=4` default; `=8`: `40.14` non-edit gm / `49.73` all, `code_edit` **`76.33 tok/s`**); verify `M=5/6/8`: **`65.53 / 70.58 / 78.61 ms`** (`4K`: **`69.25 / 74.49 / 84.38 ms`**) |
| **Real Harness IPC (`bench_harness.py`, `32K` ctx, `Q4_TRAP_HOST_ALLOC=1`)** | **30.08 tok/s Agent Weighted** *(Non-Edit gm **29.90**)* | — | Session `STATS`: `mean_decode_tps=28.68`, `mean_prefill_tps=657.27`; `short_tool_call` **`44.80 tok/s`**, `agent_turn1_think` **`36.58 tok/s`**, `ctx16k dec128` **`27.02 tok/s`**, `14.78–14.80 GiB` true OS RAM (`38.05 W / 2313 MHz`) |
| Parallel `--parallel 2` (`SLOT_FORK` 3K prefix, `B=2` / solo `spec=1`) | **32.69 / 41.42 tok/s** | 45.6 tok/s agg (`B=2`) | Parameterized `B=2` AQL graph replay + CoW `SLOT_FORK` (`48` shared pages) + solo slot-0 speculative fast path (`14.59 GiB` true OS RAM) |
| **Cached delta prefill (`pos0 = 4096`, `N = 16 / 64 / 128 / 512 / 1024`)** | **119.8 / 272.5 / 379.8 / 583.9 / 731.8 tok/s** | `80 GB/s` → `13.86 TFLOPS` | `133.6 / 234.9 / 337.0 / 876.8 / 1399.2 ms` (`--chunk 1024`); `--chunk 2048` lifts `N=1025..2048` by `+6.5%..+9.7%` (`2048`: **`721.6 tok/s`**) |
| Full prefill `4K` (`chunk=1024` / `2048`) / `16K` | **776.5 / 785.1 / 654.8 tok/s** | ~2,306 tok/s @ 40W PPT *(~2,677 boost)* | `6.01 GFLOPs/tok` active (`2K` QSA sparse); `4K` TTFT `5.28 s` / `5.22 s`, `16K` `25.02 s` (`38–40 W` PPT, `2240–2326 MHz` SCLK) |
| **Cold load to `READY`** | **6.16 s** *(plain `5.2–5.6 s`)* | ~4.4 s NVMe read | Non-coherent GTT expert alloc + `2×32 MiB` double-buffered async GPU blit + persistent `DirectIoThreadPool` + `93` monotonic `LOAD_PROGRESS` ticks |

*(Measured in the Phase-2 thermally-gated 5-burst pass on `b892bb0` via `bench/e2e/bench_roofline.py`, `bench/e2e/bench_harness.py`, and `bench/e2e/plot_roofline.py` — see [docs/BENCHMARK.md §6](docs/BENCHMARK.md#6-phase-2-post-merge-re-benchmark-scorecard) for full 29-point roofline, drafting, `MTP_BITS=8` vs `4` A/B, and harness tables.)*

**Built-in engine defaults (`B=1`):** `qwen4-engine` dictates its own runtime defaults (`--pool-mib 18432 --kv int8 --max-ctx 32768 --chunk 1024 --ple-io auto` (`direct`) `--embed-io auto` (`disk`)), so callers (`services.qwen4-engine`, `chardx`) only need to supply model paths unless overriding a flag. Passing bare `--mtp Qwen4-35B-A3B-MTP.strata` automatically enables dynamic cost-benefit linear MTP (`--no-mtp-tree --mtp-max-n 16 --mtp-expert-model auto` [`TierC`], `STRATA_HALO_Q4_MTP_BITS=4` `Q4_G64` trunk default — promoted after winning the §6.4 A/B by `-4.2%..-15.4%` draft / `+0.3..2.0%` E2E over `=8`; pass `STRATA_HALO_Q4_MTP_BITS=8` for Q8 — see [docs/BENCHMARK.md §6](docs/BENCHMARK.md#6-phase-2-post-merge-re-benchmark-scorecard)) with the adaptive sparse `S8_K` draft vocab (`--mtp-vocab 24576`, `Q4AVEMA2` persistent Global EMA via `--mtp-vocab-file PATH`, auto-defaulting to `$STATE_DIRECTORY/mtp_vocab_ema.bin` under systemd and wired by default in `nix/module.nix` via `StateDirectory = "qwen4-engine"`) and suffix lookup (`--lookup 4`; pass `--lookup 0` to disable), adapting automatically across any target temperature (`T=0.0`, `0.3`, `0.7`, `1.0`) and phase-dependent `DECODE` temperature transitions (`post_temp`, `think_start_id`, `think_end_id`, `in_think`). Legacy static MTP flags (`--spec`, `--mtp-conf`, `--lookup-max-t`) and 18 ignored stub flags have been removed; pass `--mtp-tree` for opt-in branching tree speculative verification or `--mtp-screen` for the opt-in Section 2 screen head (see [docs/BENCHMARK.md](docs/BENCHMARK.md) for full metrics).

### Accuracy

Teacher-forced evaluation on 192 positions (`code_edit`, `prefill_1k`, `prefill_4k`, `--chunk 1024 --kv int8`) against FP32 reference logits:

| Build | `avg_nll` | Perplexity | Mean KL | Max KL | Top-1 Match | NaN |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| `qwen4-engine` (`--chunk 1024 --kv int8`) | **`3.7541`** | **`42.70`** | **`0.1879`** | **`8.085`** | **`88.02%`** | `false` |

Repeat determinism on `prefill_1k` (`N=1024`, default `HALO=2`) is **`R39 max_abs=0.0, cos=1.00000000`**; `Plain == Linear MTP == Tree MTP` greedy token identity holds on `short_code`, `prefill_1k`, and `after_len_delta`, with exact multi-turn EOS `pos=1115`; `prefill_16k` needle retrieval passes (`expect_ok=true`); lossless zero-spill GPU radix rejection sampling runs on all speculative windows; `--tree-selftest` passes; **`10/10 ctest`** (`8` CPU + `2` GPU) and `harness_roundtrip_test.py` (KV/GDN `32/32`, CoW `SLOT_FORK`/`SLOT_TRUNCATE` `16/16`, reverse load `8/8`, `.tok` + `SUFFIX_SEED` + `STATS`) pass under `Q4_TRAP_HOST_ALLOC=1` (`untracked_allocs=0 host_untracked_allocs=0`).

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
