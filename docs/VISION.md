# Qwen4-35B-A3B Local Inference Engine — Vision & Requirements

## 1. Goal

Build a lean, stripped-down, high-performance **Qwen4-35B-A3B** inference engine targeting this laptop's **AMD Ryzen 7 PRO 8840HS + Radeon 780M (`gfx1103`, RDNA 3 iGPU)** within a hard **24 GiB unified memory budget**, serving **1–2 parallel decode streams** inside a custom harness.

We start from **Project Strata's standalone `strata-q4-lite`** engine (`refs/Strata/engine/src/q4lite`, v0.2.30, HIP backend), strip all non-target models/backends/bloat, enforce strict memory tracking and disk offloading, expose an explicit Engine↔Harness state-persistence API, and optimize end-to-end for `gfx1103` + Zen 4 UMA.

---

## 2. Target Hardware & Model Envelope

### Target Machine (ThinkPad P14s AMD Gen 5)
| Resource | Spec | Notes |
| --- | --- | --- |
| CPU | AMD Ryzen 7 PRO 8840HS | 8C/16T Zen 4, up to 5.13 GHz, AVX-512 (F/BW/DQ/VL/VNNI/BF16), 16 MiB L3 |
| iGPU | AMD Radeon 780M (`gfx1103`) | RDNA 3, 12 CUs (6 WGPs), wave32, 64 KiB LDS/CU, up to 2.70 GHz |
| Theoretical Compute | ~4.15 / 8.3 TFLOPS FP32 · ~16.6 TFLOPS FP16/BF16 WMMA · ~33.2 TOPS INT8 WMMA | Measured roofline recorded in `docs/HARDWARE.md` |
| Unified Memory | 32 GiB DDR5-5600 dual-channel (89.6 GB/s peak) | 4 GiB BIOS UMA carve-out + 24 GiB GTT (`ttm.pages_limit=6291456`), `iommu=pt`, 24 GiB `memlock` |
| Storage | Internal LUKS2/ext4 NVMe SSD | Used for PLE (`O_DIRECT`), `embed_tokens`, idle Vision weights, and persisted KV/GDN snapshots |

> **UMA Implication:** GPU memory and host RAM share the same 32 GiB physical DDR5 pool. "Host RAM offload" saves zero memory and double-buffering wastes capacity; only **disk offload** and **compact quantization** reduce total RAM footprint.

### Model: `Qwen/Qwen4-35B-A3B`
* **Backbone:** 40 layers = 10 × (3 Gated DeltaNet + 1 Qwen Sparse Attention), `hidden_size = 2048`, `hc_count = 4`, `hc_lowrank = 256`, `vocab_size = 248,320` (untied `embed_tokens` and `lm_head`), native 1M context.
* **MoE:** 256 routed experts (top-8, `intermediate = 512`) + 1 shared expert (`intermediate = 512`) -> ~3B active params/token.
* **Per-slot state size:**
  * **GDN / Mamba state (30 layers):** `30 × 32 × 128 × 128` = **60 MiB** (FP32) or **30 MiB** (FP16) + **~2.8 MiB** conv1d history -> **~33–63 MiB** per slot snapshot.
  * **QSA KV cache (10 layers, 2 KV heads × 256):** **10.3 KiB/tok** (INT8, ~320 MiB @ 32K, ~1.29 GiB @ 128K), **8.0 KiB/tok** (K8V4), or **5.6 KiB/tok** (Q4_0).
* **Target Quant Packs (`strata-engine/Qwen4-35B-A3B-Strata`):**
  * **Phase 1–4 Target:** `Qwen4-35B-A3B-Compact-v3.strata` (**15.26 GB / 14.21 GiB**, QAT v3) — 100% resident weights in RAM with ~9.8 GiB headroom inside 24 GiB.
  * **Phase 5 Stretch Target:** `Qwen4-35B-A3B-Balanced-v3.strata` (**24.87 GB / 23.16 GiB**, QAT v3) — requires cold-expert NVMe spill + tight disk offloading of `embed_tokens`/PLE/Vision to fit inside 24 GiB.
  * **Sidecars:** `PLE-Q4.gguf` (11.52 GB, disk-only), `MTP-ptq-e45bb9529f2e.strata` (0.38 GB), `Vision.strata` (0.89 GB, disk-offloaded until needed).

---

## 3. Core Architectural Requirements

1. **Hard-Bounded, Fully Tracked Memory Pool (`<= 24 GiB`, configurable)**
   * Single upfront pool budget split cleanly into explicit sub-arenas (model trunk + experts, KV cache pages, GDN state slots, prefill/decode scratch, MTP drafter, transient vision workspace, small host control buffers).
   * **Zero untracked dynamic allocation** in steady-state inference; all allocations go through tracked pool allocators with explicit rejection/eviction fallback so OOM is structurally impossible.
   * Pool size configurable (e.g., `--pool-mib 20480` on a busy desktop, up to `24576` dedicated).
2. **Aggressive Disk Offloading**
   * **PLE / n-gram table (`11.52 GB`):** Strictly on NVMe via `O_DIRECT` with async prefetch (`hint_next` / speculative batch prefetch), never resident in RAM.
   * **`embed_tokens` (`~540 MiB` S8_K):** Disk-backed row lookup with a tiny bounded hot-token cache (configurable; `lm_head` stays resident).
   * **Vision encoder (`0.89 GB`):** Zero RAM while idle; loaded from disk on demand into bounded scratch/evictable pool when images arrive, encoded, and immediately released back to disk.
3. **Harness-Coordinated KV & GDN/Mamba Persistence API**
   * No HTTP server or tokenizer inside the C++ engine; clean typed IPC protocol (extending Strata's stdin/stdout or Unix-socket protocol) between the C++ engine and the Python/custom harness.
   * Only active threads (1–2 concurrent decode streams) hold KV cache and GDN state in RAM.
   * Explicit harness commands to:
     * Allocate / bind / evict KV + GDN slots (`SLOT_ALLOC`, `SLOT_FREE`).
     * Take / restore lightweight GDN+conv+PLE-history snapshots at **user-turn boundaries** (and serialize/deserialize them to/from disk in ~10–20 ms).
     * Save / load paged QSA KV caches to/from disk for inactive threads.
     * Query exact pool usage & telemetry (`MEM_STATS`).
4. **Speed & Feature Completeness**
   * Fast **prefill**, **cached prefill** (resuming from harness-restored KV + GDN snapshots), **1-stream and 2-stream decode**.
   * **MTP speculative decoding** (+ prompt-lookup drafting) enabled and tuned for `gfx1103` (including `hipGraph` capture where profitable).
   * Evaluate and keep only mechanisms that measurably win on a 12-CU UMA iGPU (e.g., test 1-stream `hipGraph` vs 2-stream overlap scheduling, hybrid Zen 4 AVX-512 CPU MoE vs pure iGPU MoE).
5. **Lean Codebase & Lean Verification**
   * Strip non-Qwen4 models, CUDA/Blackwell/SYCL/Metal/Windows/multi-GPU code from `strata-q4-lite`.
   * Keep test suite LOC and execution time small and fast (fast unit gates + reproducible end-to-end throughput & KL/greedy-parity benchmarks).

---

## 4. Development Phases

| Phase | Scope | Exit Gate |
| --- | --- | --- |
| **0. Foundations** | `docs/VISION.md`, Qwen4 metadata/tokenizer refs in `refs/`. | Docs & refs committed/ready. |
| **1. Hardware Roofline** | Microbenchmarks for DDR5 bandwidth (CPU vs iGPU VRAM/GTT), iGPU FP32/FP16/INT8 compute, NVMe `O_DIRECT` random (PLE/embed) & seq (GDN/KV) I/O. | `docs/HARDWARE.md` with measured numbers & theoretical tok/s ceilings. |
| **2. Stock Baseline** | Pull `Compact-v3` + sidecars; build & run stock `refs/Strata/engine/src/q4lite` on `gfx1103`; write reproducible E2E speed + accuracy harness. | Reproducible baseline JSON (prefill/cached-prefill/decode/MTP/vision + greedy/KL parity). |
| **3. Carve-Out & Cleanup** | Fork minimal `q4lite` subset into `engine/`; remove CUDA/Blackwell/SYCL/Windows/multi-GPU/unused switches. | Clean build, <50% LOC, 100% parity with Phase 2 baseline. |
| **4. Pool, Offloads & Harness API** | Hard-bounded tracked allocator (zero untracked runtime allocs), Engine↔Harness KV/GDN snapshot & disk persistence API, `embed_tokens` & zero-idle Vision offload. | OOM-proof stress test + round-trip disk save/resume bitwise parity + vision idle RAM = 0. |
| **5. `gfx1103` + UMA Optimization** | Unlock & tune Halo UMA kernels for 12-CU `gfx1103`, `hipGraph` decode/verify, chunk/KV-dtype/MTP tuning, CPU+iGPU hybrid MoE A/B, and `Balanced-v3` cold-expert spill path. | Measured speedups on every phase with KL/parity gate passing. |
