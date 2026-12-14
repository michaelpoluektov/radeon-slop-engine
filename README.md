# radeon-slop-engine

This is a slop inference engine targeting `Qwen4-35B-A3B` on the laptop that I happen to own (ThinkPad P14s AMD Gen 5). The only thing authored and reviewed by a human in this project is this here line of text. Everything following it is wholly LLM generated.

## Overview

Zero-ROCm direct `/dev/kfd` + HSA AQL (`gfx1103`) inference engine for Qwen4-35B-A3B (`Compact-v3`, Strata v1.2 format), derived from `strata-q4-lite`. Compiles AOT `gfx1103` kernels at build time (Clang/LLD + `rocm-device-libs` + header-only HIP headers) and links **zero ROCm runtime libraries** — strictly 5 `DT_NEEDED` shared libraries (`libzstd`, `libstdc++`, `libm`, `libgcc_s`, `libc`) in a `4.6 MB` binary. Supports 1–2 concurrent streams (parameterized AQL graph replay), speculative decoding (MTP + Section 2 frequency-sorted screen head + suffix lookup + pooled GPU sampler), hard-bounded unified-memory allocation (`StaticPool`, `untracked_allocs=0`), NVMe offload of PLE / `embed_tokens` / idle Vision weights, and line-oriented stdin/stdout IPC (`--serve`) with `LOAD_PROGRESS` reporting and KV/GDN state persistence.

---

## Hardware

Target and measurement platform: **ThinkPad P14s AMD Gen 5** (Linux 7.3.8, direct `/dev/kfd` + HSA AQL runtime; built with Clang 22.0.0 / LLD + `rocm-device-libs`).

| Subsystem | Specification / Measured Baseline |
| --- | --- |
| APU | AMD Ryzen 7 PRO 8840HS (8C/16T Zen 4, AVX-512) + Radeon 780M (`gfx1103`, RDNA 3, 12 CUs / 6 WGPs, 64 KiB LDS/CU, 2 MiB L2) |
| Memory | 32.0 GiB dual-channel DDR5-5600 UMA (`27.05 GiB` OS `MemTotal`, `4.00 GiB` BIOS UMA VRAM carveout, `~0.95 GiB` firmware/kernel reserved) |
| iGPU Bandwidth | `80.0 GB/s` `DEVICE_LOCAL` read, `79.7 GB/s` `HOST_VISIBLE \| DEVICE_LOCAL` read, `70.9 GB/s` copy (`89.3%` of 89.6 GB/s DDR5-5600 peak) |
| iGPU Compute (2.70 GHz boost) | `16.09 TFLOPS` FP16 WMMA, `15.58 TOPS` INT8 WMMA, `6.92 TOPS` INT8 `v_dot4`, `3.07 TFLOPS` FP32 FMA |
| Power Envelope | `40 W` sustained APU PPT (`2.09–2.33 GHz` active SCLK under load) |
| Storage | Internal LUKS2/ext4 NVMe: `3.47 GB/s` seq read (4T `O_DIRECT`), `3.49 GB/s` seq write (4T `O_DIRECT`), `85.7 µs` p50 random 4 KiB `O_DIRECT` (QD=1), `380k IOPS` at QD=32 |

---

## Hardware Usage & Roofline

![Radeon 780M Roofline](assets/roofline.svg)

![Memory Allocation and Sustained Power](assets/hardware_usage.svg)

- **Per-process RAM (`Pss + SwapPss + resident DRM`, `--kv int8 --chunk 1024`, `Compact-v3` 15.26 GB, `untracked_allocs=0`):**
  - **`plain` (`1×20K`):** **`14.30 GiB`** (`14,640 MiB` ready / `14,652 MiB` peak; `14,500 MiB` inside `StaticPool`).
  - **`parallel2` (`2×8K`):** **`14.28 GiB`** (`14,619 MiB` ready / `14,630 MiB` peak; `14,479 MiB` inside `StaticPool`).
  - **`mtp_spec2` (`1×8K`, `--spec 2 --lookup 4`):** **`14.61 GiB`** (`14,958 MiB` ready / `14,963 MiB` peak; `14,805 MiB` inside `StaticPool`).
  - **Breakdown:** `13.57 GiB` (`13,898 MiB`) `WeightsNonCoherent` (`2.24 GiB` dense trunk + `11.34 GiB` for all 10,240 routed experts), unified single-stream `StaticPool` transient scratch shared across `Q4Engine`, `Q4Mixers`, and `Q4Mtp` (`319–331 MiB` scratch + `66–92 MiB` persistent GDN/indexer + `83–206 MiB` paged INT8 KV; `+305 MiB` total for MTP weights/screen head/scratch+KV), and `~0.14–0.15 GiB` non-pool OS/KFD process overhead (zero ROCm runtime libraries).
  - **NVMe-only (`0 B` RAM idle):** `PLE-Q4.gguf` (`11.52 GB`, `--ple-io direct`), `embed_tokens` (`520 MiB`, `--embed-io disk` with fixed `8.2 MiB` 4096-row LRU), and `Vision.strata` (`893 MB`, loaded into transient pool during image encode and freed immediately after; `vision_mib=0` idle).
  - Recommended `--pool-mib` ceiling for Compact-v3 (MTP + up to 64K KV + 2 slots + transient Vision): `18432` (`18 GiB`, within 75% of `27.05 GiB` OS RAM).
- **Power & compute limits:**
  - Plain `B=1` decode reads `~2.95 GB/tok` (`AI ≈ 2.03 FLOPs/B`), sustaining `~83%` of the `80.0 GB/s` DDR5-5600 read ceiling (`34.3 W / 2236 MHz`).
  - Prefill (`chunk = 1024`) saturates the `40 W` APU PPT cap (`39.0 W`), throttling SCLK from `2700 MHz` to `2091 MHz` (`12.46 TFLOPS` sustained WMMA ceiling). Dense `S8_K` WMMA kernels reach `8.50 TOPS` (`68%` of sustained PPT peak; remaining cycles are per-64-element scale dequant ALU and LDS barriers). Routed MoE (`32 tok/expert` avg, `AI ≈ 131 FLOPs/B`) is split between the `~152 ms/chunk` DDR5 weight-read floor (`12.18 GB / 80 GB/s`) and per-64-group dequant+WMMA.

---

## Performance

Measured on an idle 40 W PPT envelope with `Qwen4-35B-A3B-Compact-v3.strata`, `PLE-Q4.gguf` (`--ple-io direct`), `MTP.strata`, `--embed-io disk`, `--kv int8 --chunk 1024`, `-DQ4_USE_KFD=ON`, `untracked_allocs=0`.

### Throughput

| Workload | Measured | Physical Limit | Notes |
| --- | ---: | ---: | --- |
| Plain `B=1` decode (`short_code` / `code_edit` / `4K`) | **22.5 / 22.5 / 21.6 tok/s** | 27.1 tok/s | Single-doorbell AQL graph replay; ~83% DDR5-5600 SOL |
| MTP `K=2, l=4` decode (`short_code` / `short_math` / `code_edit` / `4K`) | **36.8 / 34.3 / 61.6 / 35.6 tok/s** | — | Default speculative config (Sec 2 screen head + pooled GPU sampler + sampled `win_ple_split`) |
| Parallel `B=2` decode (`2×8K`) | **36.2 tok/s agg** | 47.1 tok/s agg | Parameterized `B=2` AQL graph replay + grouped Q8 MoE dedup (`77%` SOL) |
| Prefill `1K` / `4K` / `16K` | **798 / 816 / 707 tok/s** | ~2,250 tok/s raw WMMA | TTFT: `1.29 s` / `5.03 s` / `23.17 s` (40 W PPT cap) |
| Cached turn-2 prefill (`4,108` reused) | **427.6 tok/s** | — | Prefix KV reuse + delta prefill (`0.54 s` TTFT) |
| Cold load to `READY` | **9.7–10.4 s** | ~4.4 s NVMe read | 4T `O_DIRECT` into `WeightsNonCoherent` + monotonic `LOAD_PROGRESS` IPC |

### Accuracy

Teacher-forced evaluation on 192 positions (`code_edit`, `prefill_1k`, `prefill_4k`, `--chunk 1024 --kv int8`) against FP32 reference logits:

| Build | `avg_nll` | Perplexity | Mean KL | Max KL | Top-1 Match | NaN |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| `qwen4-engine` (`--chunk 1024 --kv int8`) | **`3.6589`** | **`38.82`** | `0.2453` | `9.050` | `85.94%` | `false` |

Greedy end-to-end exact match holds across all suites (`plain` 7/7, `mtp_spec2` 6/6, `parallel2` 2/2); `prefill_16k` needle retrieval passes (`expect_ok=true`); KV/GDN save/load roundtrip (`32/32`), CoW `SLOT_FORK` / `SLOT_TRUNCATE` (`16/16`), and reverse load (`8/8`) are 100% bit-identical.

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

- [docs/BENCHMARK.md](docs/BENCHMARK.md) — Current clean idle-PPT scorecard, verification gates, and historical commit pointers
- [docs/HARNESS_API.md](docs/HARNESS_API.md) — Engine ↔ Harness stdin/stdout IPC (`LOAD_PROGRESS`, KV/GDN snapshots, `MEM_STATS`)
- [docs/KFD_AQL_DESIGN.md](docs/KFD_AQL_DESIGN.md) — Direct `/dev/kfd` + HSA AQL + AOT `.hsaco` runtime design
- [docs/NIX_PACKAGING.md](docs/NIX_PACKAGING.md) — Nix flake, zero-ROCm runtime closure, and NixOS module guide
- [docs/HARDWARE.md](docs/HARDWARE.md) — Measured DDR5-5600 / Radeon 780M / NVMe roofline characterization
- [docs/STRATA_CHECKPOINTS.md](docs/STRATA_CHECKPOINTS.md) — Strata v1.2 checkpoint format and quantization provenance
- [docs/ARCHITECTURE_AUDIT.md](docs/ARCHITECTURE_AUDIT.md) — Custom ~18–21 GiB checkpoint compatibility guide
- [docs/PERF_RESEARCH.md](docs/PERF_RESEARCH.md) — Performance research notes and remaining roadmap
