# Qwen4-35B-A3B Inference Engine — Clean-Room Rewrite Specification

> **Purpose:** Clean-room handoff specification for rewriting this `Qwen4-35B-A3B` inference engine around our own `gfx1103`-native custom checkpoint format instead of Strata.  
> **Provenance:** Part 1 synthesizes every human requirement across 8 repo sessions (136 user prompts) and `AGENTS.md`. Part 2 distills non-obvious hardware, runtime, algorithmic, and checkpoint-design discoveries that transfer to a clean-room rewrite (Strata-specific quirks and backward-compat workarounds omitted).

---

## Part 1 — Engine Requirements & Design Principles (User Spec)

### 1. Target Hardware, Memory & Thermal Envelope
Target machine: **ThinkPad P14s AMD Gen 5** — AMD Ryzen 7 PRO 8840HS (8C/16T Zen 4, AVX-512) + Radeon 780M (`gfx1103`, RDNA 3, 12 CUs / 6 WGPs, Wave32, 64 KiB LDS/CU, 2 MiB GL2).

| Resource | Verified Envelope / Measured Ceiling | Engine Constraint |
| :--- | :--- | :--- |
| **Unified Memory** | `32.0 GiB` DDR5-5600 = `29.02 GiB` OS `MemTotal` + `2.00 GiB` BIOS UMA VRAM *(shrinkable to `512 MiB–1 GiB`)* + `20.00 GiB` TTM GTT / `LimitMEMLOCK` / `memoryMax` (`ttm.pages_limit=5242880`, `iommu=pt`) | Keep pool `<= 75%` of OS RAM (`18 GiB` default pool, `<= 20 GiB` GTT cap, `512 MiB` pre-load free-RAM floor) |
| **iGPU Bandwidth** | `80.0 GB/s` VRAM read · `79.7 GB/s` zero-copy UMA read · `70.9 GB/s` copy | Decode & verify are strictly bandwidth-bound |
| **iGPU Compute** | `16.09 TFLOPS` FP16 WMMA · `15.58 TOPS` INT8 WMMA · `6.92 TOPS` INT8 `v_dot4` · `3.07 TFLOPS` FP32 (`13.86 TFLOPS` sustained @ `40 W`) | Prefill (`chunk >= 1024`) crosses into 40 W PPT compute/ALU ceiling |
| **Power / Thermal** | `40 W` AC `Performance` PPT (`2.33–2.70 GHz` SCLK) · `~29–31 W` sustained STAPM | Benchmark only on AC `Performance` with cooldown gates |
| **NVMe (LUKS2/ext4)** | `3.47–3.49 GB/s` 4T `O_DIRECT` seq R/W (`1.4–1.8 GB/s` 1T) · `85.7 µs` p50 random 4 KiB QD=1 · `380k IOPS` QD=32 | Offload PLE, `embed_tokens`, idle Vision, and inactive KV/GDN snapshots |

### 2. Model Scope, Batching & Defaults
- **Single-Target Model:** `Qwen4-35B-A3B` only — 40 layers = 10 × (3 GDN + 1 QSA), `D=2048`, 4-stream HC (`hc_lowrank=256`), 256 routed experts top-8 + 1 shared expert (`I=512`), `V=248,320` untied `embed_tokens`/`lm_head`, layer-2 PLE, 1-layer MTP drafter, 27-block transient Vision encoder. Strip all other models, CUDA/SYCL/Metal/Windows paths, and multi-GPU code.
- **Batch `B=1` & `B=2`:** Optimize for 1–2 parallel decode streams: fast prefill (default `--chunk 2048`), cached delta prefill, `B=1` speculative decode (MTP + suffix lookup), and `B=2` concurrent decode (`SLOT_FORK` shared-prefix branching + automatic `B=1` speculative fast-path when only 1 slot is active; `B=2` + speculation as optional extension).
- **Engine-Dictated Defaults:** Engine owns all optimal runtime parameters (pool, KV dtype, chunk size, dynamic MTP, adaptive vocab, suffix lookup). Callers (harness, NixOS service) supply only model paths unless explicitly overriding; zero legacy/stub CLI flags.

### 3. Zero-ROCm Direct Runtime & Minimal Dependencies
- **Direct `/dev/kfd` + HSA AQL:** Implement the minimal GPU runtime directly over `/dev/kfd` + `/dev/dri/renderD128` `ioctl`/`mmap`, HSA AQL compute queues, and an in-process AOT `.hsaco` ELF64 + MsgPack loader.
- **Minimal Closure:** Use Clang/LLD + `rocm-device-libs` + minimal headers strictly at **build time**. Ship **zero ROCm, LLVM, X11, or OpenGL runtime libraries** (`DT_NEEDED` strictly `libc`, `libstdc++`, `libm`, `libgcc_s`, plus `libzstd` only if compressed bundles/sections are used).
- **Sandbox Safety:** `--version`, `--features`, and CPU unit tests must never touch `/dev/kfd` (must pass in pure Nix sandboxes).

### 4. Strict Memory Accounting & Disk Offloading
- **Zero Untracked Dynamic Allocations (`StaticPool`):** Embedded-style single upfront pool divided into explicit arenas (weights, paged KV, persistent per-slot GDN/mixers, single-stream aliased transient scratch, MTP, fixed pre-allocated **`4 MiB`** streaming snapshot buffer, fixed-capacity host rings/I/O tables pre-sized for max `--chunk <= 4096`).
- **Hard Enforcement:** Arm a global post-`READY` `operator new` trap (`untracked_allocs=0 host_untracked_allocs=0`). Never crash or trigger OS OOM: return typed errors (`ERR OOM_KV_PAGES`, `OOM_POOL`) and check free RAM before weight load *and* before on-demand Vision load (`512 MiB` safety floor) so the harness can prompt, evict, or retry.
- **OS Memory Policy:** Support systemd cgroup slices (`memoryLow`/`memoryHigh`/`memoryMax`/`oomScoreAdjust`) so active inference gets priority over regular apps without starving the desktop; support eager load on harness session start and clean unload when idle.
- **Mandatory Disk Offloads (`0 B` Idle RAM):**
  - **`PLE` table:** Strictly on NVMe via multi-threaded `O_DIRECT` + async prefetch (prefer higher-precision 8-bit PLE when accuracy improves, as disk BW is abundant).
  - **`embed_tokens`:** Strictly disk-backed (`O_DIRECT`) with a fixed pre-allocated hot-token LRU; share the highest-precision disk table across quant packs.
  - **Vision encoder:** `0 B` RAM while idle; check free RAM before loading, stream weights in bounded chunks (`<=32 MiB` host staging) into transient scratch, encode, and unload immediately (`vision_mib=0` idle).

### 5. Performance-Model-Driven Compile-Time Metaprogramming
- **Core Kernel Principle:** No duplicated, manually specialized, hardcoded-shape kernel blobs. For every kernel family, enforce the closed loop:
  1. **Model:** Encode hardware physics (DDR5 BW, WMMA/`v_dot4` throughput, VGPR/LDS occupancy, CU-round quantization, cache reuse) in a `constexpr` compile-time performance model.
  2. **Specialize:** Generate unified metaprogrammed kernel engines approaching roofline across all shapes (including non-power-of-2 sizes).
  3. **Measure & Calibrate:** Validate on hardware; whenever measured timing diverges from the model, fix the model rather than adding ad-hoc overrides.
- **Codegen, Build & Test Budgets:** Runtime performance takes priority over compile time within reason, guarded by an automated `.hsaco` audit: **`0` VGPR/private/LDS spills**, **`<= 128` VGPR**, parallel balanced TU sharding (`<= 10 s` max TU compile), `ccache`/`lld` support, compact binary/`.hip_fatbin`, and lean/fast tests (`ctest < 1 s`, low test LOC). Verify every optimization independently against accuracy/parity gates to prevent reward-hacking.

### 6. Engine ↔ Harness IPC, State Persistence & Phase-Temp Sampling
- **Strict Separation:** Engine owns **no HTTP server, no tokenizer, no implicit prefix-matching, and no conversation policy**. A lean native Rust harness (`chardx`) talks to `--serve` over line-oriented stdin/stdout IPC (stateful responses only — no stateless `/chat/completions`; batch parallel tool calls into one delta `PREFILL`; support warmed system/tool prefixes and session resume).
- **Required IPC Surface:**

| Group | Commands | Key Semantics |
| :--- | :--- | :--- |
| **Lifecycle** | `LOAD_PROGRESS` → `INFO` → `READY`, `QUIT` | Monotonic byte-accurate progress for harness loading bar; clean EMA flush on `QUIT` |
| **Execution** | `PREFILL`, `DECODE`, `STOP` | Strict-append `PREFILL` (+ `image=`); `DECODE` zero-alloc 2-state **phase-temperature FSM** (`T=1.0` in `<think>`, `T=0.3` outside `<think>`, `T=0.7` non-thinking) auto-updating dynamic MTP policy |
| **Persistence** | `SLOT_RESET`, `SLOT_TRUNCATE`, `SLOT_FORK`, `KV_SAVE`/`KV_LOAD`, `GDN_SAVE`/`GDN_LOAD`, `SUFFIX_SEED` | Only active slots occupy RAM; CoW 64-tok KV page sharing on `SLOT_FORK`; 4T `O_DIRECT` incremental append-only KV + turn-boundary GDN snapshots (FNV-1a-64 + prefix hash) + atomic `.tok` suffix companion |
| **Telemetry** | `STATS`, `MEM_STATS`, `VISION_STATUS`, opt-in `TPS_LIVE`/`SPEC_STATS` | Lock-free `STATS` callable **idle or mid-turn** reporting **live** and **session-mean** decode & prefill TPS; exact per-arena RAM & `0/0` alloc counters |

### 7. Adaptive Draft Vocab & Persistent Global EMA
- **Cost-Benefit Speculation:** Online speculative policy weighing predicted acceptance probability against marginal MoE unique-expert verify cost (supporting linear chains and multi-branch splits when profitable), fused with suffix/ShadowSAM lookup.
- **Persistent Adaptive Vocab:** Domain-agnostic online adaptive draft vocabulary (`24,576` active tokens default) backed by a fixed-size, `M`-independent, zero-alloc **global EMA** over full `V=248,320` (`uint16_t` Q10.6 fixed-point). Persist strictly **between turns** (never during `DECODE`), throttled (e.g., `>=4096` dirty tokens & `>=300 s`, or `>=128` on exit) via non-blocking `flock` + cross-process merge + single `writev`/`fsync`/atomic `rename` (auto-wired to `$STATE_DIRECTORY` under systemd to minimize SSD writes).

### 8. Benchmarking, Packaging & Custom Checkpoint Goals
- **Thermally-Safe Benchmarking:** Serialize via GPU lock on quiet AC `Performance` profile (never battery), enforce temperature/watt cooldown gates between bursts, avoid unneeded SSD writes. Primary `B=1` roofline covers: **verify `M=1..8`** (+ `16`), **cached delta prefills `N=16..2048` (pow2 & non-pow2)**, **drafting & multi-branch scaling**, and **real multi-turn agent traces** (empirical expert activations & acceptance). Keep README objective and technical with roofline + hardware-usage SVGs (historical results via git hashes only).
- **NixOS Packaging:** Reproducible Nix flake (`lib.fileset` source scoping, zero-ROCm `installCheckPhase`, NixOS module with systemd slice & `StateDirectory`, user-owned weights in `~/.local/share/qwen4` without `sudo`).
- **Custom Checkpoint Goal:** Build a **`gfx1103`-co-designed ~18.5–20.0 GiB (~4.35–4.55 bpw) checkpoint** fitting 100% resident inside `20.00 GiB` GTT (zero sub-4-bit experts, faster prefill *and* decode than 3-bit-expert baselines) via a **retraining-free** local fetch/quantize/repack pipeline (offline rotations + local PTQ/repack, optional scale-only KL distillation).

---

## Part 2 — Non-Obvious Engineering Discoveries & Improvements

### 1. RDNA3 (`gfx1103`) & UMA Silicon Physics
- **2 MiB superpages are mandatory for full GTT BW:** Non-coherent TTM GTT matches VRAM (`76.4–79.7` vs `80.0 GB/s`), whereas 4 KiB-aligned `USERPTR` drops **-12.6%** (`66.8 GB/s`) from GPU L2 TLB misses. Back multi-MiB weight arenas with 2 MiB TTM GTT (or 2 MiB `MADV_HUGEPAGE`) and 2 MiB-align checkpoint weight sections.
- **Never use hybrid CPU+iGPU MoE decode on UMA:** Simultaneous 8T CPU + iGPU reads yield `55.0 + 23.3 = 78.3 GB/s` — *worse* than solo iGPU (`80.0 GB/s`) due to shared DDR5 memory controllers. Keep 100% of compute on iGPU and dedicate CPU cores to 4T `O_DIRECT` I/O (`2.5×` LUKS2 NVMe scaling).
- **`NT_LOAD` (`SLC` bypass) hurts `N<=8` verify GEMV:** Bypassing the 2 MiB GL2 on `N=1..8` weights degrades cross-wave/CU reuse (`+1–6 ms`). Keep GL2-cached weight loads, `UNR=2` on `N=1`, strip-mined `t0+=4` SGPR row pointers (`90 → 75 VGPR`), and a `cnt==1` 2-row ILP fast path.
- **Exact `v_dot4` vs INT8 WMMA crossovers on 12 CUs:**
  - Dense GEMM: **`v_dot4` beats WMMA through `N=8`** (`-5.7 ms` at `N=8`); 1-pass WMMA wins from **`N>=9`** (`-20 ms` at `N=9..16`).
  - Routed MoE: **`v_dot4` wins for per-expert hit count `c<=4`**; WMMA wins at **`c>=5`** (eliminating 2-pass weight reads at `c=5..8`).
  - Non-pow2 prefills (`N>128`): evaluate hybrid `WMMA bulk + dot4 tail` across *all* candidate `BN` tiles (`64k+rem`, `128k+rem`) — evaluating only the padded winner causes `+20–25 ms` cliffs at `N=129, 193`.
  - Model `eta_wave` with CU-round quantization (`ceil(CTAs / 12)`) rather than max-residency batches, and model `ceil(N / 8)` Y-block weight re-reads in `v_dot4`.
- **Occupancy cliffs (`<=32 KiB` LDS, `<=128` VGPR) & `16×16` GQA packing:**
  - Exceeding `32 KiB` LDS (64 KiB/CU) or `128` VGPR halves occupancy (`2→1` CTA/CU, `8→4` waves/SIMD); under `40 W` PPT, 256-thread 0-spill kernels consistently beat 512-thread variants.
  - For QSA attention (`G=8`, `HD=256`), split `HD` across 4 dim-quarters (64 dims/wave) and union disjoint `K`/`V` LDS tiles to stay `<=31.8 KiB` LDS / `<=122` VGPR (`2×` occupancy).
  - Packing **`BQ=2` tokens × `G=8` heads = 16 WMMA M-rows** yields **0% WMMA padding at `N=2`** (`24.5 KiB` LDS).
- **`40 W` PPT power coupling:** DDR5 PHY transfers (~15–20 pJ/bit) and dequant VALU cycles directly throttle SCLK (`2.70 → 2.09–2.33 GHz`). Eliminating intermediate DRAM traffic (BF16 HC `I.y`/`I.x`, fused `W_dn` scatter, fused GDN WY) and scale ALU increases *both* BW headroom and sustained clock.

### 2. Direct `/dev/kfd` + HSA AQL Runtime & Cold Loading
- **Eliminate `madvise` cold-load stalls:** `madvise(MADV_POPULATE_WRITE)` on multi-GiB `USERPTR` stalls `6–12 s` in Linux THP direct compaction. Allocating experts as device-only non-coherent TTM GTT + `2×32 MiB` double-buffered async GPU blit + persistent 3-worker `DirectIoThreadPool` cuts stall to `~0.5 s` (`~5–6 s` cold load) at identical RAM and BW.
- **AQL fence scopes & parameterized single-doorbell replay:** Use `HSA_FENCE_AGENT` intra-pass to keep the 2 MiB GL2 warm across ~500 kernels, and `HSA_FENCE_SYSTEM` only on host-dirty entry and sync exit. Parameterized 64 B AQL packet rings (`<256 KiB`) replace `hipGraph` for `B=2` (~200 ns pointer/pos patch + 1 doorbell → saves `3.5–5 ms/step`, zero graph explosion). A coherent `GLC/SLC` epoch word for tiny 64 B draft results avoids full-GL2 flushes during drafting.
- **Single-queue `BARRIER=1` vs dedicated 2nd hardware AQL queue:**
  - `BARRIER=0` overlaps independent sibling kernels within one queue, **but** any `BARRIER=1` packet (including graph packet 0) drains all prior work on that queue.
  - True graph-level overlap (30-layer GDN `spec_commit` || MTP linear refresh) requires a **dedicated second pre-warmed hardware AQL queue** with fork/join events plus a strict scratch-aliasing audit (sampled linear commit touches only `GdnSlots`/dedicated PLE bufs and overlaps cleanly; branching-tree QSA commit aliases `scratch_union` and must stay sequential).
- **KFD mechanics to preserve:** Call `AMDKFD_IOC_GET_PROCESS_APERTURES_NEW` in two steps (oversized count returns `EINVAL`); `multiProcessorCount` reports WGPs (`6`), not CUs (`12`); spin `~200 µs` then sleep on `AMDKFD_IOC_WAIT_EVENTS` (0% idle CPU); leverage `gfx1103`'s unused SDMA engine (6 queues) for CU-free async PLE/snapshot/embed copies.

### 3. Hybrid GDN + QSA + Sparse-MoE Execution
- **Deterministic LDS-chunked MoE scatter:** Random `atomicAdd` token scatter in grouped MoE shuffles tokens across hybrid WMMA/`v_dot4` buckets, amplifying non-determinism across 40 sparse-MoE + 30 recurrent GDN layers. Strictly-ascending **LDS-chunked scatter** uses 0 extra LDS and 0 atomics while guaranteeing bitwise repeat determinism (`max_abs=0.0`, `cos=1.0`).
- **RecoverSSM Cached-`u_t` GDN commit & 3-slot LDS tree GDN:** Overwriting the per-step verify buffer in-place with $u_t = \beta_t(v_t - g_t S_{\text{prev}}^T k_t)$ collapses multi-step GDN commit into one FP32 rank-$n$ pass with reverse-suffix log-decays (dropping saved `q`/`beta` bufs). For branching tree verify (`N<=16`), **Heavy-Child-Last (Strahler) DFS relabeling** bounds on-chip LDS recurrent state checkpoints to **`<=3` slots** for any tree topology.
- **GDN WY Neumann fusion & arbitrary-`N` partial chunks:** Computing $T=(I+A)^{-1}=(I-A)(I+A^2)(I+A^4)(I+A^8)$ via 3 WMMA products inside `scan` removes intermediate `tp` DRAM round-trips (`180–480 MB/chunk`). Handling arbitrary `N>=9` (not just `N%64==0`) directly on `S_bf16` eliminates non-pow2 cached-prefill cliffs (`2×` speedup at `N=15/63`).
- **Per-row INT8 GDN state, `k8v4` verify & live-`pos` gating:** GDN's delta-rule overwrite washes out state quantization noise over long contexts, enabling per-row INT8 GDN state (`-50%` GDN BW/RAM/snapshot); `k8v4` in verify-union attention cuts KV BW/RAM `-25%`. Gate two-pass QSA block selection on live `pos` (never `--max-ctx`) to avoid launching dozens of empty kernels at short contexts.
- **Cross-module scratch aliasing, persistent MoE & `B=2` locality:**
  - PLE, HC, GDN, QSA, MoE, and MTP transient buffers have disjoint single-stream lifetimes — aliasing them into one `TransientArena` + capping MTP `M=64` and `attn_batch=32` saves `>1 GiB` RAM at 0% perf cost.
  - A single persistent work-stealing MoE kernel (`N=1..16`) eliminates cross-bucket tail imbalance and graph cache blowup.
  - For `B=2`, independent streams lack temporal locality (`+17–18%` more unique experts than same-`N` verify), making grouped MoE dedup (`cnt>=2`), `batch_ple_split`, and graphed `B=1` tail fallback essential.

### 4. Bandwidth-Bound MoE Speculative Decoding & Sampling
- **MoE-aware online Dinkelbach scheduler:** On 80 GB/s DDR5 with 256 experts (top-8), each extra verify token activates new unique experts (`~4.1–4.5 ms/node`, 8–10× steeper than dense GPUs). Predicting marginal unique experts (`3 MiB` L0–L5 embedding lookahead + live routing ring: `24.3` vs `148.2` uniform MAE) inside an online Dinkelbach frontier beats fixed `K` across all regimes.
- **Why Linear beats Tree on 80 GB/s MoE unless properly modeled:**
  - Tree verify adds `+4.1–6.6 ms` N-scaling kernel overhead (GDN tree + QSA `k_save/v_save` + 2nd KV commit), and stochastic sibling probabilities (`p<=0.5`) overestimate acceptance unless rank-damped (`~{1.0, 0.72, 0.58, 0.45}`). Tree only beats linear on genuine near-50/50 high-entropy splits (`p2 >= 0.24` calibrated, ~8–15% of `T=1.0` `<think>` rounds).
  - Greedy single-subtree pruning gets trapped when `>=2` splits exist and misses the linear-fallback bonus — always run a **root-to-leaf linear-chain collapse gate** dispatching 1-branch trees to the 0-ms linear path.
  - Suppress `alpha_prior` updates and phantom sibling lookahead on 0-ms SAM suffix rounds, and pre-capture both linear and tree graphs.
- **Speculative stop-token leaf invariant & no mid-emit `CANCEL`:** Permit stop/EOS tokens only as leaves (never expand as parents in MTP or suffix grafting) and never `CANCEL` mid-round emit — otherwise post-EOS children corrupt irreversible GDN state and desync multi-turn `pos`.
- **Deferred trailing commit, `.tok` suffix persistence & ShadowSAM:** Deferring the end-of-turn commit forward pass (`~45 ms/turn` saved; auto-folded into next `PREFILL` or flushed before `GDN_SAVE`/`KV_SAVE`/`SLOT_FORK`, discarded on `SLOT_RESET`) and persisting trailing tokens in `.tok` alongside `GDN_SAVE` + ShadowSAM (JSON/diff normalization) preserves `50–120+ tok/s` edit/tool hits across thread switches.
- **In-place GPU `Q4_G64` adaptive draft head, fused `lm_head` Top-K & exact Cauchy-Schwarz pruning:**
  - `Q4_G64` 1-layer MTP trunk beats `Q8` (`-4%..-15%` draft, `+0.3%..+2.0%` E2E, zero acceptance drop); enable `n>=2` MTP MoE dedup + rejected-row masking.
  - Maintain a contiguous `24K Q4_G64` adaptive draft-head shadow (`25.5 MiB`) directly on GPU from `tgt->head` via an 8-lane sub-warp shuffle sync kernel overlapped with metadata updates (`-48%` draft-head BW, contiguous loads, zero host syncs, zero graph recaptures).
  - Fuse Stage-1 block Top-K/argmax (`48` CTAs = `4/CU`, 0% CU tail) directly into `lm_head`'s epilogue (eliminating `6–16 MiB` logit round-trips & `I.lg` scratch), feeding an O(1)-in-`K` zero-spill radix GPU rejection sampler (also routing `N=1` sampled fallback on GPU).
  - Bundle `485 KiB` FP16 residual L2 row norms $e_i = \|w_i - \hat{w}_i\|_2$ for **100% lossless Cauchy-Schwarz `lm_head` pruning** (seed $\tau_K$ on the active `24K` vocab, screen the tail with a coarse proxy, skip exact rows whenever $\langle \hat{w}_i, x\rangle + e_i\|x\|_2 < \tau_K$ → `>80–90%` skip on sharp `T=0`/`T=0.3` steps).
  - Always overlap async `O_DIRECT` PLE fetches behind Layer 0 (`win_ple_split`) + GPU raw dequant for *both* greedy and sampled verify.

### 5. Clean-Room Custom Checkpoint Co-Design (`gfx1103` INT8 WMMA Native)
- **`TILE_16x64_W32` pre-swizzled SoA layout:**
  - Pack weights offline to match `gfx1103` Wave32 `v_wmma_i32_16x16x16_iu8` A-fragments (`[M/16, K/64, 16×64]` = exact `1024 B` Q8 / `512 B` Q4 multiples of 128 B cache lines) with 64 B-aligned SoA scales at slab head.
  - Coalesced `global_load_b128`/`b64` loads directly into WMMA VGPRs — **eliminating `s_A` LDS staging (`-16–20 KiB` LDS/CTA)** and bank-conflict XORs (`<=18.4 KiB` LDS, `<=123` VGPR, 0 spills).
  - Store tiny `M % 16 != 0` dense tensors directly in `F32`/`BF16` (zero un-swizzled dense fallback kernels); tag every tensor with `layout_id` for future `gfx12`/CDNA targets.
- **2-codec `Q4_T16` / `Q8_T16` (skip `MXFP4` on `gfx1103`):** `gfx1103` delivers `15.58 TOPS` INT8 WMMA and **has no native FP4/MXFP4 WMMA** (per-32 `E8M0` doubles scale ALU). Build exclusively on two native codecs:
  - **`Q4_T16` (`4.10 bpw`):** `G=256` FP16 super-scale + 1 byte holding four 2-bit shift exponents `s_g ∈ {0..3}` so the entire `K=256` WMMA loop stays in pure `int32` via `c << (3 - s_g)` — **4× less scale ALU/power**, lifting 40 W PPT SCLK toward **`1,050–1,200+ tok/s` prefill** (keep 4-VGPR `IQ4_KS` non-linear LUT as fallback if uniform INT4 KL > 0.025).
  - **`Q8_T16` (`8.00–8.06 bpw`):** Per-channel or `G=256` INT8 with **0 dequant ALU in the K-loop**.
  - Achieve continuous `4.35–4.55 bpw` (`~16.7–17.1 GiB` experts, zero sub-4-bit weights, `4×` fewer MoE kernels) with just 3 slab pairs: cold ~70% `(Q4,Q4)`, warm/boundary ~25% `(Q4, Q8 W_dn)`, top-5% super-experts `(Q8,Q8)`. Apply `FWHT-128` + offline-folded SpinQuant $R_2$ + direct `fp16` reciprocal smoothing scales (zero runtime divisions).
- **Slim, high-ROI container layout:** 2 MiB-align dense & expert sections; globally sort expert slabs by empirical hotness (`STRP`) so any future `>20 GiB` cold-tail NVMe spill keeps hot slabs contiguous; bundle **only** proven low-RAM metadata (`embed_lookahead_L0_L5` `3 MiB`, `STRP` `160 KiB`, `lm_head` FP16 residual norms `485 KiB`, domain-balanced `top64k_freq_ids` `256 KiB`).
- **Bandwidth-balanced precision (why upgrading experts alone hurts `Verify M=6..8`):** At `N=1`, routed experts are only `14.4%` of DRAM (`85.6%` is dense trunk + `lm_head`), so raising experts to uniform `Q4` or hot `Q8` looks cheap (`+3%`) — **but at `Verify M=6..8`**, unique experts grow to `35–39%` of DRAM (`49%` at `N=16`), causing an **`+8–12%` verify slowdown** unless dense traffic is compressed in tandem. Quantizing `30× GDN` dense projections to `Q4_T16` (`-485 MB/tok`, exploiting GDN's flat 4-bit error plateau) + **hybrid `lm_head`** (`Q8` top-32K + `Q4` tail-216K, `-225 MB/tok`) cuts `-710 MB/tok`, making an `~18.5–19.1 GiB` zero-sub-4-bit checkpoint **strictly faster at every `N=1..16`** (`60–75+ tok/s` MTP) *and* higher quality:

| Verify Regime (Empirical Unique Exp/L) | 3-bit-Exp Baseline | Uniform `Q4_T16` Exp **Alone** | + Hybrid `lm_head` (`-225 MB`) | + Hybrid `lm_head` & `Q4` GDN (`-710 MB`) |
| :--- | ---: | ---: | ---: | ---: |
| **`N=1`** (`8.0` exp, 14.4% share) | `2,974 MB` | `3,063 MB` (**`+3.0%`**) | `2,838 MB` (`-4.6%`) | **`2,353 MB` (`-20.9%` → `34.0 tok/s` SOL)** |
| **`N=6`** (`26.3` exp, 35.2% share) | `3,929 MB` | `4,247 MB` (**`+8.1%`**) | `4,022 MB` (`+2.4%`) | **`3,537 MB` (`-10.0%`)** |
| **`N=8`** (`31.4` exp, 39.2% share) | `4,189 MB` | `4,573 MB` (**`+9.2%`**) | `4,348 MB` (`+3.8%`) | **`3,863 MB` (`-7.8%`)** |
| **`N=16`** (`46.5` exp, 48.6% share) | `4,954 MB` | `5,547 MB` (**`+12.0%`**) | `5,322 MB` (`+7.4%`) | **`4,837 MB` (`-2.4%`)** |
