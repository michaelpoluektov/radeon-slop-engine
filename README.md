# qwen4-780m

A stripped, hard-memory-bounded AMD HIP (`gfx1103`) inference engine for **Qwen4-35B-A3B (`Compact-v3`)**, derived from [Strata](https://github.com/strata-engine) (`strata-q4-lite`). Built to run 1–2 interactive streams smoothly on a 32 GiB unified-memory laptop without ever triggering OS OOM.

**Target hardware:** ThinkPad P14s AMD Gen 5 — Ryzen 7 PRO 8840HS + Radeon 780M (`gfx1103`, 12 CUs / 6 WGPs, **80.0 GB/s** DDR5-5600 UMA, **16.09 TFLOPS** FP16 / **15.58 TOPS** INT8 WMMA @ 2.70 GHz boost, **40 W** sustained APU PPT, LUKS2 NVMe @ **3.47 GB/s** 4T `O_DIRECT`).

### Design Highlights
- **Bounded memory (`StaticPool`):** Strict `--pool-mib` cap (recommended **18 GiB** for Compact-v3 + MTP + 64K KV + transient Vision), sealed before serving, **`untracked_allocs=0`**.
- **Aggressive NVMe offload:** `PLE-Q4.gguf` (11.52 GB) and `embed_tokens` (520 MiB, 4096-row / 8.2 MiB LRU + async prefetch) stay on SSD via `O_DIRECT`; Vision weights (~893 MB) load on demand and free immediately after encoding (**`vision_mib=0`** idle).
- **Harness-owned state:** Thin line-IPC `--serve` loop with 4T `O_DIRECT` `GDN_SAVE`/`GDN_LOAD` (~14 ms), incremental append-only `KV_SAVE`/`KV_LOAD`, and zero-copy CoW `SLOT_FORK` (see [docs/HARNESS_API.md](docs/HARNESS_API.md)).

---

## Performance & Laptop Roofline

Measured on `Qwen4-35B-A3B-Compact-v3.strata` (15.26 GB, `--kv int8 --chunk 1024`, all 10,240 experts resident in `WeightsNonCoherent`):

| Regime | Stock (P2) | **Current (`main`)** | Physical Laptop Limit | Efficiency / Limiting Factor |
| --- | ---: | ---: | ---: | --- |
| **Plain `B=1` Decode** | 9.2–15.6 tok/s | **22.3–23.3 tok/s** | **27.1 tok/s** *(2.95 GB/tok ÷ 80 GB/s)* | **86% DDR5-5600 SOL** (remaining gap: 70.9 GB/s R+W ceiling, random expert banks, 40-layer tail) |
| **MTP + Lookup `B=1`** (`K=2,l=4`) | 6.8–17.5 tok/s | **28.3–59.9 tok/s** *(43.4 code/math mean @ `K=5, conf=0.35`)* | ~45–65 tok/s *(speculative)* | Breaks the 27.1 tok/s BW wall by amortizing dense trunk across verified draft tokens |
| **Parallel `B=2` Decode** | 23.0 tok/s agg | **30.7 tok/s agg** | **47.1 tok/s agg** *(1.70 GB/tok ÷ 80 GB/s)* | **65% SOL** (eager path; not yet `hipGraph`-captured) |
| **Prefill (`4K` / `16K`)** | 180 / 179 tok/s | **785 / 706 tok/s** *(5.22 s / 23.2 s TTFT; 794 engine @ 2K chunk)* | **~2,250 tok/s** raw WMMA @ 2.25 GHz *(~2,700 @ 2.7 GHz)* | **40 W PPT-capped (39.0 W → 2.09 GHz)**; dense `S8_K` hits **68–69% peak WMMA** (rest is mandatory per-64-group dequant ALU + LDS barriers), MoE hits both 152 ms/chunk DDR5 weight floor + dequant/WMMA |
| **Cold Startup (`READY`)** | 34–43 s | **7.3–8.0 s** | ~4.4 s *(15.3 GB ÷ 3.47 GB/s)* | 4T `O_DIRECT` direct-to-`NonCoherent` load + HIP graph/init |
| **Footprint (Plain / MTP)** | 17.7 / 18.4 GiB | **16.0 / 16.9 GiB** OS peak | 27.05 GiB OS RAM *(4 GiB BIOS VRAM)* | `14.8 / 15.7 GiB` tracked in `StaticPool` + `~1.2 GiB` ROCm runtime; `vision_mib=0`, `untracked_allocs=0` |

- **Accuracy (`tf_jobs.jsonl`, 192 rows vs Stock FP32):** `avg_nll = 3.6589`, `ppl = 38.82`, `mean_kl = 0.2453`, `any_nan = False` (slightly better than Stock FP32 `3.6973 / 40.34`).

---

## Build & Nix

```bash
# Nix package / dev shell (defaults to gfx1103)
nix build
nix develop

# Incremental local build (auto-enables ccache HIP direct mode + ld.lld + Ninja hip_compile pool)
cmake -S engine -B build/engine -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/engine -j2
ctest --test-dir build/engine --output-on-failure
```

## Documentation
- [docs/BENCHMARK_PHASE5.md](docs/BENCHMARK_PHASE5.md) — Full Phase 2 → 4 → 5a → 5b scorecard, `K=1..8` MTP sweep, and kernel profiles
- [docs/HARDWARE.md](docs/HARDWARE.md) — Measured ThinkPad P14s CPU/iGPU/NVMe roofline
- [docs/HARNESS_API.md](docs/HARNESS_API.md) — Engine ↔ Harness IPC protocol & KV/GDN binary snapshot spec
- [docs/NIX_PACKAGING.md](docs/NIX_PACKAGING.md) — Standalone Nix flake & `nixos-config` wiring
- [docs/ARCHITECTURE_AUDIT.md](docs/ARCHITECTURE_AUDIT.md) — Kernel audit & custom ~4.0–4.5 bpw checkpoint guide
