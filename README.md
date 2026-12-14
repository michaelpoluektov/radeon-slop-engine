# radeon-slop-engine

This is a slop inference engine targeting `Qwen4-35B-A3B` on the laptop that I happen to own (ThinkPad P14s AMD Gen 5). The only thing authored and reviewed by a human in this project is this here line of text. Everything following it is wholly LLM generated.

## Overview

HIP (`gfx1103`) inference engine for Qwen4-35B-A3B (`Compact-v3`, Strata v1.2 format), derived from `strata-q4-lite`. Supports 1–2 streams, speculative decoding (MTP + suffix lookup), bounded unified-memory allocation (`StaticPool`), NVMe offload of PLE / `embed_tokens` / idle Vision weights, and line-oriented stdin/stdout IPC (`--serve`) with KV/GDN state persistence.

---

## Hardware

Target and measurement platform: **ThinkPad P14s AMD Gen 5** (Linux 7.3.8, ROCm 7.2.4 / Clang 22.0.0).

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

- **Memory allocation (`--kv int8 --chunk 1024`, `Compact-v3` 15.26 GB):**
  - `WeightsNonCoherent`: `13,898 MiB` (`13.57 GiB` = `2.24 GiB` dense trunk + `11.34 GiB` for all 10,240 routed experts).
  - Non-weight engine state & scratch inside `StaticPool`: `1.22 GiB` (Plain `1×20K` / Parallel `2×8K`; `206 MiB` KV @ 20K, `489–513 MiB` mixers arena where per-slot GDN BF16 state is `~46 MiB/slot`, `544 MiB` scratch) or `2.08 GiB` with MTP (`+619 MiB` MTP weights/scratch/KV).
  - OS/ROCm runtime overhead outside `StaticPool`: `~1.18–1.21 GiB`, yielding OS peaks of **`15.97 GiB`** (Plain), **`15.94 GiB`** (Parallel `B=2`), and **`16.86 GiB`** (MTP).
  - NVMe-only (`0 B` RAM idle): `PLE-Q4.gguf` (`11.52 GB`, `--ple-io direct`), `embed_tokens` (`520 MiB`, `--embed-io disk` with fixed `8.2 MiB` 4096-row LRU), and `Vision.strata` (`893 MB`, loaded into transient pool during image encode and freed immediately after; `vision_mib=0` idle).
  - Recommended `--pool-mib` ceiling for Compact-v3 (MTP + 64K KV + 2 slots + transient Vision): `18432` (`18 GiB`, within 75% of `27.05 GiB` OS RAM).
- **Power & compute limits:**
  - Plain `B=1` decode reads `~2.95 GB/tok` (`AI ≈ 2.03 FLOPs/B`), reaching `68.7 GB/s` (`86%` of `80.0 GB/s` read ceiling) at `34.3 W / 2236 MHz`.
  - Prefill (`chunk = 1024`) saturates the `40 W` APU PPT cap (`39.0 W`), throttling SCLK from `2700 MHz` to `2091 MHz` (`12.46 TFLOPS` sustained WMMA ceiling). Dense `S8_K` WMMA kernels reach `8.50 TOPS` (`68%` of sustained PPT peak; remaining cycles are per-64-element scale dequant ALU and LDS barriers). Routed MoE (`32 tok/expert` avg, `AI ≈ 131 FLOPs/B`) is split between the `~152 ms/chunk` DDR5 weight-read floor (`12.18 GB / 80 GB/s`) and per-64-group dequant+WMMA.

---

## Performance

Measured with `Qwen4-35B-A3B-Compact-v3.strata`, `PLE-Q4.gguf` (`--ple-io direct`), `MTP.strata`, `--embed-io disk`, `--kv int8 --chunk 1024`, `untracked_allocs=0`.

### Throughput

| Workload | Stock Baseline | Current | Physical Limit | Notes |
| --- | ---: | ---: | ---: | --- |
| Plain `B=1` decode (`short_code` / `code_edit` / `4K`) | 13.3 / 15.6 / 14.2 tok/s | **22.4 / 23.1 / 22.3 tok/s** | 27.1 tok/s | `hipGraph` 1-stream; 82–86% DDR5-5600 SOL |
| MTP `K=2, l=4` decode (`short_code` / `short_math` / `code_edit` / `4K`) | 17.5 / 15.9 / 10.5 / 6.8 tok/s | **35.3 / 34.5 / 55.8 / 33.9 tok/s** | — | Default speculative config; `K=5, conf=0.35` reaches 43.4 tok/s code/math mean |
| Parallel `B=2` decode (`2×8K`) | 23.0 tok/s agg | **30.7 tok/s agg** | 47.1 tok/s agg | Eager batched path (no `hipGraph`) |
| Prefill `1K` / `4K` / `16K` | 167 / 180 / 179 tok/s | **749 / 785 / 706 tok/s** | ~2,250 tok/s raw WMMA | TTFT: `1.37 s` / `5.22 s` / `23.20 s` (`794 tok/s` engine @ `chunk=2048`) |
| Cached turn-2 prefill (`4,108` reused) | 123.8 tok/s | **448.9 tok/s** | — | Prefix KV reuse + delta prefill |
| Cold load to `READY` | 34.2–43.1 s | **7.3–8.0 s** | ~4.4 s NVMe read | 4T `O_DIRECT` direct into `WeightsNonCoherent` |

### Accuracy

Teacher-forced evaluation on 192 positions (`code_edit`, `prefill_1k`, `prefill_4k`, `--chunk 1024 --kv int8`) against stock FP32 golden logits:

| Build | `avg_nll` | Perplexity | Mean KL vs Stock | Max KL | Top-1 Match | NaN |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| Stock FP32 (`--chunk 512`) | `3.6973` | `40.34` | `0.0000` | `0.000` | `100.0%` | `false` |
| Current (`--chunk 1024`) | **`3.6589`** | **`38.82`** | `0.2453` | `9.050` | `85.94%` | `false` |

Greedy end-to-end exact match holds on `prefill_1k` and `prefill_4k`; `prefill_16k` needle retrieval passes (`ok=true`); KV/GDN save/load roundtrip, CoW `SLOT_FORK`, and `SLOT_TRUNCATE` are 100% bit-identical across all test vectors.

---

## Build & Installation

### Nix Flake

```bash
# Build qwen4-engine (defaults to gfx1103)
nix build

# Override HIP architecture or compile concurrency
nix build --impure --expr '
  (builtins.getFlake (toString ./.)).packages.x86_64-linux.qwen4-engine.override {
    hipArch = "gfx1103";
    hipCompileJobs = 4;
  }
'

# Development shell (cmake, ninja, ccache, ROCm toolkit, zstd)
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

Requires ROCm 7.x (`clr`, `rocm-comgr`, `rocm-device-libs`, `llvm.clang`, `llvm.lld`), CMake >= 3.24, Ninja, and `libzstd`. `ccache` (with `CCACHE_DEPEND=1` for HIP direct mode) and `ld.lld` are detected automatically.

```bash
cmake -S engine -B build/engine -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/engine -j2
ctest --test-dir build/engine --output-on-failure
cmake --install build/engine --prefix /usr/local
```
