# Engine Performance, Memory-Reduction & Simplification Research Notes (`radeon-slop-engine`)

**Target Platform:** ThinkPad P14s AMD Gen 5 — Ryzen 7 PRO 8840HS + Radeon 780M (`gfx1103` RDNA3, 12 CUs / 6 WGPs, Wave32, 64 KiB LDS/CU, 2 MiB GL2, 80.0 GB/s DDR5-5600 UMA, 40 W PPT / ~28–31 W STAPM, 16.09 TFLOPS FP16 / 15.58 TOPS INT8 WMMA, 6.92 TOPS INT8 `v_dot4`, `29.02 GiB` OS `MemTotal`, `2.00 GiB` BIOS UMA VRAM carveout, `20.00 GiB` TTM GTT ceiling via `ttm.pages_limit=5242880`, `18 GiB` default `StaticPool`).  
**Target Model:** `Qwen4-35B-A3B-Compact-v3-g11opt.strata` (15.39 GB repacked lossless `S8_K_T16` + `inv_sxd` + `F32` HC inject + CS `lm_head` proxy + 2 MiB Sec 1/4 alignment; `14,195 MiB` GPU weights incl. CS proxy & `24K Q4_G64` draft head) + `PLE-Q4.gguf` (11.52 GB IQ4_NL, `--ple-io auto -> direct`) + `MTP-g11opt.strata` (377.6 MB) + `--embed-io auto -> disk` (`496.4 MiB` on disk).  
**Current Measurements & Commit Pointers:** See [BENCHMARK.md](BENCHMARK.md) for current Stage-2 `-g11opt` 5-burst measured results (`5a78c1a`, §6) and `1e9bd4f` historical study baselines, [SPEC.md](SPEC.md) for the clean-room rewrite handoff spec, and [CUSTOM_QUANT_DESIGN.md](CUSTOM_QUANT_DESIGN.md) for the future `gfx1103`-native custom checkpoint specification. Historical baselines are archived in git history only: `59f1f00` (pre-KFD ROCm baseline), `923b452` (per-process RAM profiler), `6b46835` (R1/R2 + `LOAD_PROGRESS`), `f94bd3a`/`68607fa`/`3e39aff` (direct `/dev/kfd` + HSA AQL + `B=2` parameterized AQL replay), `b3ecea5` (Batch 2 decode + `N=7..8` cliff fix), `898c6b8` (Batch 3 C1/C2 cleanup + R3 unified transient scratch), `eff266f`/`54c4397` (cached prefill cliff fix + concurrent AQL), Commits 1–11 (`d551870`..`1e9bd4f`), and Phase-2 (`ef886cd`..`b892bb0`).

---

## Implementation Status & Ranked Optimization Roadmap

### Completed Milestones (Commits 1–11 + Phase-2 Wave 1/2)

| ID | Proposal | Area | Status | Commit / Notes |
| :---: | :--- | :---: | :---: | :--- |
| **R1** | Cap MTP `I.M=64` + `attn_batch=32` (engine & MTP) | RAM | **Done** | `6b46835` |
| **R2** | Enable `scratch_alias` default + opt-in verify bufs + drop dead `s2`/`x2` + shrink `ple_gvn` | RAM | **Done** | `6b46835` |
| **R3** | Cross-module single-stream transient scratch unification (Engine + Mixers + MTP) | RAM | **Done** | `898c6b8` |
| **R4** | `F1–F8` steady scratch aliasing (`-130 MiB`), `T1–T5` transient streaming (Vision `883→41 MiB`, MTP Sec4 `-492 MiB`, fixed `4 MiB` `kSnapChunkBytes` streaming snapshot buf), RecoverSSM `-3.8 MiB`, adaptive sparse `S8_K` vocab `-65 MiB`, post-`READY` host-alloc guard (`Q4_TRAP_HOST_ALLOC=1`) | RAM | **Done** | `fd80538`, `480e983`, `58da849`, `ee02367`, `1e9bd4f` (`14.04` plain 8K / `14.16` `B=2` 8K / `14.41` MTP 8K / `14.75 GiB` MTP 32K; `gpu_u=0 host_u=0`) |
| **L1** | Eliminate 16.1% cold-load stall (`6.4–12.5 s → 0.52 s`; total `5.2–6.1 s`) via non-coherent GTT experts + `2×32 MiB` async GPU blit + persistent `DirectIoThreadPool` | Load | **Done** | `d551870` |
| **B1** | Grouped Q8 MoE dedup (`eff_grp_min=2`) + `B=1` tail routing + hoist `ensure_slot_writable_range` | B=2 | **Done** | `b3ecea5` |
| **B2** | Direct `/dev/kfd` + HSA AQL runtime + `B=2..16` parameterized AQL replay + concurrent `BARRIER=0` AQL | B=2 / RAM | **Done** | `f94bd3a`, `68607fa`, `3e39aff`, `54c4397` (5 `DT_NEEDED` libs, zero ROCm) |
| **B3** | `batch_ple_split` + packed `k_halo_batch_pos_steps` (`attn_decode_batch_slots` fusion open) | B=2 | **Partial** | `b3ecea5` (core done; shared-prefix union-KV optional) |
| **S1** | **In-place GPU `24K Q4_G64` adaptive draft head** (`25.5 MiB` shadow in `WeightsNonCoherent`, `-48%` head BW/step, `0.585 ms` `seed_root`, `1.405 ms` `frontier b=1`, zero-alloc `Q4AVEMA2` persistent Global EMA + `$STATE_DIRECTORY` auto-wiring; legacy Section 2 `--mtp-screen` removed) | Spec | **Done** | `ee02367` + Stage-2 `5a78c1a` (`-38.9%` `seed_root` vs `S8_K`, `+19.7%` to `+33.5%` on high-OOV / multilingual workloads, eliminates Turn-1 cold-start & 32K aging collapse) |
| **S2** | Sampled `win_ple_split` + GPU IQ4_NL dequant + **zero-spill O(1)-in-`K` radix GPU sampler** + **fused `lm_head` Stage-1 Top-K/argmax** + **exact Cauchy-Schwarz `lm_head` pruning** | Spec | **Done** | `b3ecea5`, `ee02367`, Stage-2 `5a78c1a` (`M=1` `38.71 ms` / `25.91 tok/s`, zero `I.lg` traffic, `priv=0 spill=0`) |
| **S3** | Bandwidth-aware dynamic MTP (`M<=16`, Dinkelbach frontier, non-regressive opt-in `--mtp-tree` with linear-collapse fast path, `TierC` `ExpertCostModel`, mid-tree SAM↔MTP `graft_suffix_chain`), `M=1..16` hybrid MoE verify, RecoverSSM Cached-`u_t`, multi-queue `I.s_ovl` `commit \|\| refresh` overlap, phase-dependent `DECODE` temperature, ShadowSAM + `.tok` suffix persistence | Spec | **Done** | `9982c20`..`c8e9f8a` + Stage-2 `5a78c1a` (`M=4/6/8`: `59.73/67.37/75.27 ms`, `47.60` greedy / `42.05–43.13` `T=1.0` / `61.39` phase `1.0->0.3`, Real Harness **`44.15 tok/s`**) |
| **C1–C3** | Dead-code, legacy CLI, spill/dead-kernel & full pre-repack legacy GPU runtime removal + `Q4RuntimeConfig` + LDS-cached `block_topk_lds_kernel` + Phase-2/Stage-2 performance-model kernel unification (`QuantGemvEngine`, `QuantWmmaEngine`, `QsaAttnEngine`, `GdnEngine`, `QsaSelectEngine`, `tools/audit_hsaco.py`) | Cleanup / Perf | **Done** | `898c6b8`..`5a78c1a` (`3.7 MiB` binary, `787.0 KiB` `.hip_fatbin`, **`474` kernels across 33 TUs**, `2,130.9 KiB` `.text`, **`0` spills**, max VGPR `128`, max TU `7.99 s`) |
| **P1/P2** | 512-thread HC / `NDH=4` / 4-barrier `29.3 KiB` LDS FA prefill rewrites | Prefill | **Dropped** | Isolated A-B-A GPU microbenchmarks on `gfx1103` proved zero-spill 256-th HC (`167.9 ms/chunk`) and 256-th `NDH=2` 3-barrier FA (`4.24 / 13.57 ms/layer`) beat 512-th HC (`175.7–178.4 ms`), 512-th `NDH=4` FA (`4.35 / 13.86 ms`), and 4-barrier FA (`4.58 / 16.43 ms`). |

### Ranked Net-New Strata-Compatible Proposals (A1–A9, Ordered by ROI × Cleanliness)

| Rank | ID | Area | Optimization | Expected Gain | Cleanliness | Status | Exact Files |
| :---: | :---: | :--- | :--- | :--- | :---: | :---: | :--- |
| **1** | **A1** | MTP / Draft Head | `ConcurrentScope` in `Q4Mtp::Impl::body` + `n>=2` MTP MoE dedup + dead-row masking + `STRATA_HALO_Q4_MTP_BITS=4` default (`Q4_G64` trunk) + in-place GPU-maintained `24K Q4_G64` adaptive draft head | **-40% draft step**, **+4–7% E2E MTP tok/s** | Very High | **LANDED (`5a78c1a`)** *(`seed_root 0.957 → 0.585 ms` [`-38.9%`], `frontier b=1 1.702 → 1.405 ms` [`-17.4%`], `refresh_linear N=4 2.332 ms`, `25.5 MiB` shadow in `WeightsNonCoherent`)* | `q4_mtp_q4head.cuh`, `q4_mtp.cu` |
| **2** | **A2** | KFD / APU Cache | RDNA3 non-temporal weight loads (`__builtin_nontemporal_load`) A/B + non-GL2-flushing coherent micro-sync for MTP draft steps | Measure & calibrate `kNtLoadMaxN` on unified DDR5 | Very High | **Calibrated (`1be2b90`/`5a78c1a`)** *(Empirical A/B proved `NT_LOAD=false` [`kNtLoadMaxN=0`] beats `NT_LOAD=true` on unified DDR5 2 MiB GL2 across `N=1..8`; coherent micro-sync optional)* | `pm_calibrated_gfx1103.hpp`, `quant_gemv_engine.cuh`, `kfd_queue.cpp` |
| **3** | **A3** | LM-Head / Sampler | GPU `N=1` plain-fallback sampling + fused `lm_head` Stage-1 Top-K/argmax epilogue (`0` `I.lg` R+W) + exact lossless Cauchy-Schwarz pruned `lm_head` (`CFHead`) | **-0.4–0.6 ms/round** (fused Top-K) + **-3.5 ms/step** (`N=1` CS) | High | **LANDED (`5a78c1a`)** *(`M=1` `44.56 → 38.71 ms` [`25.91 tok/s`, `+15.6%`], zero `I.lg` writes/reads for greedy & `top_k<=64` sampled, 64/64 bit-exact parity)* | `q4_lmhead_fused.cuh`, `pm_opt_layout.cu`, `q4_spec_sample_gpu.cuh`, `q4_engine.cu`, `q4_mtp.cu` |
| **4** | **A4** | Spec / Overlap | Multi-queue `I.s_ovl` overlap running `spec_commit_dev` (30L GDN commit) concurrently with `mtp_.refresh_and_sync_linear` (+ optional GPU-autonomous `K_burst=2..3` drafting) | **-1.0–1.5 ms/round** commit overlap | High | **LANDED (`5a78c1a`)** *(Dedicated second KFD AQL queue `I.s_ovl` + `ev_ovl_fork`/`ev_ovl_join` in `commit_and_refresh_linear`, zero hazards, 64/64 bit-identical vs `OVERLAP=0`; `K_burst` optional)* | `q4_mtp.cu`, `q4_engine.cu` |
| **5** | **A5** | MoE Fusion | Direct weighted `W_dn` FP32 `atomicAdd` into pre-initialized `I.y` (eliminating `d_ye_bf16` `2.56 GB/chunk` R+W & `moe_merge_bf16`) + 128-row `W_gu` epilogue fusing `SwiGLU + /S_xd + FWHT-128 + INT8` (eliminating `d_act_bf16` & 40 launches) | **-25–40 ms/chunk prefill** (`+2–4%`, `-1.5 W` DDR5 → higher 40 W SCLK), **`-48–80 MiB` scratch** | High *(gate off under `STRATA_EXACT=1`)* | **Open** | `quant_wmma_engine.cuh`, `q4_moe_host.cu`, `q4_engine.cu:1260` |
| **6** | **A6** | GDN + KV Cache | Fuse `k_halo_gdn_wmma_prep_h16` into `scan_h16` (16×16 WY via 3-WMMA Neumann series) + enable `k8v4` in `launch_verify_union_attn` + LeapQuant/DAMP per-row INT8 GDN state | **-10–15 ms/chunk prefill** (`-180 MB/chunk`, `-8 MiB`), **-0.4 ms/step** decode, **-50% GDN / -25% KV RAM & snapshot time** | High | **Partial (Phase-2)** *(`k8v4` verify + GDN Neumann fusion in `GdnEngine`; INT8 GDN state open)* | `gdn_engine.cuh`, `q4_attn.cu:1843` |
| **7** | **A7** | MoE Dispatch | Single persistent work-stealing MoE kernel for `N=1..16` (FlashMoE/Mirage MPK pattern) replacing per-(codec,bucket) launches + single parameterized AQL verify graph (`kfd_graph.cpp`) | **-0.5–1.5 ms/verify**, eliminates cross-codec tail imbalance, slashes graph capture cache | Very High *(replaces specialization)* | **Open** | `quant_wmma_engine.cuh`, `kfd_graph.cpp`, `q4_engine.cu` |
| **8** | **A8** | HC Prefill + KFD/APU | Prefill HC `I.y`/`I.x` in BF16 (`-1.2 GB/chunk`) + `k_hc_p2_down_sk_pf` L2 `bx`-inner swizzle + `global_load_lds` for aligned `x1` B-tiles + KFD SDMA queue for async snapshots/PLE + optional BIOS VRAM `2 GiB → 512 MiB` | **-20–30 ms/chunk prefill** (`+2–3%`), **+1.5 GiB** extra OS RAM if shrinking BIOS carveout further, zero CU contention on async copies | High | **Open** | `q4_hc.cu`, `q4_engine.cu:1262`, `kfd_queue.cpp` |
| **9** | **A9** | B=2 + Spec / QSA FA | `B=2 + MTP` (`N_slot=3`, `N_tot=6` joint verify, confidence-gated `K=2`) + unified `<32 KiB LDS` GQA-packed QSA WMMA + Token Recycling for zero-MTP mode | **`~41.5+ tok/s agg`** `B=2` (`+18%`; `55–75` w/ SAM), **2–3× faster QSA verify** (`N=2..16`) | High | **Partial (Phase-2)** *(`QsaAttnEngine` `<32 KiB LDS` landed; `B=2 + MTP` & Token Recycling open)* | `q4_serve_batch.hpp`, `q4_mtp.cu`, `qsa_attn_engine.cuh` |
| — | **P3** | Custom Quant | Clean-break `gfx1103`-native 2-codec `Q4_T16`/`Q8_T16` + `TILE_16x64_W32` pre-swizzled ~18.5–20.0 GiB checkpoint | **`1,050–1,200+ tok/s` prefill**, **`~34 tok/s` plain / `60–75+ tok/s` MTP** | Dedicated Spec | **Spec Ready** | See [CUSTOM_QUANT_DESIGN.md](CUSTOM_QUANT_DESIGN.md) |

---

## 0. `.strata` Binary Manifest Inventory

Inspecting the actual binary sections (`StrataSectionEntry`, [strata_reader.hpp:32-40](../engine/include/strata/artifact/strata_reader.hpp#L32-L40)) of both model files establishes exact ground truth for quantization codecs and Section 2 preknowing tensors:

| File | Section 0 (Manifest) | Section 1 (Trunk) | Section 2 (Preknowing) | Section 3 (Index) | Section 4 (Experts) | Actual Codec Distribution |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`Compact-v3.strata`** | 0.02 MiB | 2,785.95 MiB (894 tensors: dense `S8_K`, routers/GDN `a,b` `BF16`, norms/conv `F32`; `embed_tokens` disk-offloaded → 2,289.6 MiB resident) | **161.22 MiB (9 tensors)** — see below | 0.31 MiB (10,240 experts, avg `1.134 MiB`) | 11,608.00 MiB (`11.34 GiB`) | **`W_gu`**: `{C3: 3424, C4: 1472, C7: 5344}`<br>**`W_dn`**: `{C3: 5824, C4: 2176, C5: 704, C7: 1536}`<br>*(ZERO code 1, 2, 6, 8 in Compact-v3; keep 1..8 decoder paths ONLY for custom checkpoint readiness, prune unused prefill fallback families!)* |
| **`MTP.strata`** | 0.005 MiB | 101.77 MiB (29 BF16/F32 tensors → 28.5 MiB `Q4_G64` default / 54.1 MiB Q8 on load) | 0 | 0.008 MiB (256 experts, avg `1.000 MiB`) | 256.00 MiB (`254 MiB` Q8) | **`W_gu`**: `{C3: 48, C7: 208}`<br>**`W_dn`**: `{C3: 256}` |

**Section 2 Preknowing Assets Bundled Inside `Compact-v3.strata`:**
- `embed_lookahead_L0_L5_s8k` (`3.07 MiB`, **USED BY DEFAULT** by Commit 3's `TierC` `ExpertCostModel` for `50.8%` L0 top-8 expert recall!)
- `top64k_screen_ids_i32` (`256 KiB`, 65,536 token IDs — **note:** empirically `65.2%` high-ID `[131K..248K)` non-ASCII skew, hitting only `78.3–81.0%` on code/technical prompts; do **not** seed general adaptive vocab cold-start from this table; use only for opt-in `--mtp-screen`)
- `dfly_screen_head_s4k` (`67.0 MiB` total for 65,536 rows of `S4_K` [1,072 B/row]: opt-in via `--mtp-screen`)
- `ple_hot_seed_ids_u32` (`1.00 MiB`, 262,144 hot PLE row IDs) + `ple_hot_seed_q8_0` (`34.0 MiB` Q8_0 pre-quantized PLE rows; kept off by default due to `win_ple_split` overlap & exactness)
- Plus unused lookahead/prefetch hint tables (`~59 MiB` on disk, never loaded into RAM).

---

## Area 1: RAM Reduction (Zero Performance Loss)

### 1.1 Exact Memory Anatomy (`Plain` vs `MTP` vs `Parallel-2`)

Essential resident data for `plain` (20K ctx) is **only `14,136.7 MiB` (`13.81 GiB`)**:
- Model weights (`WeightsNonCoherent`): `13,897.6 MiB` (`2,289.6` trunk + `11,608.0` experts)
- Paged INT8 KV arena (`KvPages`, 20K ctx = 320 pages): `206.3 MiB` (`82.5 MiB` at 8K ctx)
- Persistent GDN recurrent + conv1d state (`30L × 1 slot`): **`32.8 MiB`** (only `+32.8 MiB` per extra parallel slot!)

With R1/R2 (`6b46835`), direct `/dev/kfd` (`f94bd3a`/`68607fa`/`3e39aff`), R3 (`898c6b8`), RecoverSSM (`fd80538`), `F1–F8`/`T1–T5` (`480e983`), post-`READY` host guard (`58da849`), and adaptive `16K` sparse `S8_K` draft vocab (`ee02367`) landed, current per-process OS RAM is **`14.04 GiB` (plain 8K)**, **`14.16 GiB` (parallel2 2×8K)**, **`14.41 GiB` (MTP 8K)**, and **`14.75 GiB` (MTP 32K default)** (`untracked_allocs=0 host_untracked_allocs=0`; see [BENCHMARK.md](BENCHMARK.md) for current breakdowns and `59f1f00` for the pre-KFD ROCm baseline).

```mermaid
flowchart LR
    subgraph Engine["Single Stream I.s Execution Timeline (M=1024) — Disjoint Lifetimes"]
        direction LR
        P1["Stage 1: PLE (Layer 1 only)<br/>144 MiB temps + 32 MiB ple_gvn"]
        P2["Stage 2: HC Pre/Read<br/>rot 32 + hn 32 + u 32 (or 10.5 MiB BF16)"]
        P3["Stage 3a: GDN Layer (30L)<br/>pj 80 + gsc 50 + dense_ws 8.3 = 139 MiB"]
        P4["Stage 3b: QSA Layer (10L)<br/>pj 71 + asc_cap32 83 = 154 MiB"]
        P5["Stage 4: MoE Layer (40L)<br/>gu 32 + act 16 + ye 64 + gw 9 + dws 8.3 = 130 MiB"]
        P6["Stage 5: MTP Drafter (post-engine)<br/>M=64: acts 25 + asc 18 + gw 1 = 44 MiB"]
        P1 --> P2 --> P3
        P2 --> P4
        P3 --> P5
        P4 --> P5
        P5 --> P6
    end
    subgraph Union["Unified Transient Scratch Slab (Peak = max = 154–176 MiB!)"]
        U["Single StaticPool::Scratch Region<br/>Replaces 966 MiB (plain) / 1,565 MiB (MTP) of disjoint slabs!"]
    end
    P1 -.-> U
    P3 -.-> U
    P4 -.-> U
    P5 -.-> U
    P6 -.-> U
```

### 1.2 Prioritized Zero-Perf-Loss RAM Reduction Proposals

#### Proposal R1: Cap `MTP I.M = 64` and `attn_batch = 32` — **Saves `670 MiB` (MTP) / `117 MiB` (Plain)**
- **Exact Locations:**
  - [q4_mtp.cu:1051-1068](../engine/src/q4lite/q4_mtp.cu#L1051-L1068): `I.M = std::max(eo.max_tokens, 16);` allocates 31 `M`-sized activation vectors (`399.54 MiB` at `M=1024`), `attn_scratch_bytes(I.as, 1024, max_ctx)` (`196.44 MiB`), and `grouped_alloc(1024*8, 256, ...)` (`12.95 MiB`) = **`608.9 MiB`**, even though `mtp_prompt_tail_limit()` ([q4_mtp.cu:71-78, 1786, 1803-1819](../engine/src/q4lite/q4_mtp.cu#L71-L78)) defaults to **`64`** and decode only ever passes `n <= 16`!
  - [q4_attn.cu:2176-2185](../engine/src/q4lite/q4_attn.cu#L2176-L2185): `attn_scratch_bytes` computes `attn_batch_of(1024) = 256` and allocates `256 × qsa_decode_attn_scratch_floats(2051) = 133.09 MiB` of split-K partials in **both** `Q4Mixers` (`GdnSlots`) and `Q4Mtp` (`Scratch`)! Yet prefill (`N >= 16`) executes zero-scratch `k_q4_prefill_fa_wmma` ([q4_attn.cu:2447-2505](../engine/src/q4lite/q4_attn.cu#L2447-L2505)); `attn_scratch` is ONLY used by `N=1` decode, `N <= 16` verify (`launch_verify_union_attn` needs only `<= 8 MiB`), `B <= 16` parallel decode, or rare fallback loops (`t0 += sc.attn_batch`).
- **Math:**
  - Setting `I.M = std::min(std::max(eo.max_tokens, 16), 64)` (and chunking `mtp_feed` in 64-tok slices if a user overrides `STRATA_Q4_MTP_PROMPT_TAIL=0`) shrinks MTP activation vectors `399.54 → 24.97 MiB` (`-374.6 MiB`) and MTP `GroupWork` `12.95 → 0.90 MiB` (`-12.1 MiB`).
  - Capping `attn_batch_of(N)` to `std::min(N, std::max(32, slots))` (or `16` for MTP) shrinks `attn_scr` from `133.09 → 16.64 MiB` (`-116.5 MiB` in `Q4Mixers`, and `-178.4 MiB` in `Q4Mtp` combined with `M=64`!).
  - **Total R1 win:** **`-116.5 MiB` (Plain & Parallel-2)**, **`-681.5 MiB` (MTP)** — **literally 0% perf change**.
- **Risk:** Very low (check `STRATA_QSA_PREFILL_FA=0` fallback still loops `t0 += 32` cleanly — already handled by the `for (t0 = 0; t0 < N; t0 += sc.attn_batch)` loop at [q4_attn.cu:2507](../engine/src/q4lite/q4_attn.cu#L2507)!).
- **Verification:** `ctest`, `harness_roundtrip_test.py`, `bench_qwen4.py --cases plain,mtp_spec2` comparing `MEM_STATS` (`gdn_mib`, `scratch_mib`) and `greedy_exact=true`.

#### Proposal R2: Enable Default Intra-Module Aliasing + Drop Dead `s2`/`x2` + Opt-In Verify Buffers + Shrink `ple_gvn` — **Saves `265 MiB` (Plain/Par2) / `226 MiB` (MTP)**
- **Exact Locations & Exact Savings:**
  1. **Turn `arch::scratch_alias_on()` ON by default** ([q4_arch_switches.hpp:123](../engine/src/q4lite/q4_arch_switches.hpp#L123)): Both aliasing unions are *already implemented*:
     - [q4_engine.cu:367-406](../engine/src/q4lite/q4_engine.cu#L367-L406): Aliases `ple_embr..ple_gv` (`144.0 MiB`) with `gu+act+ye` (`112.0 MiB`) → **`-112.0 MiB`**.
     - [q4_mixers_fn.cu:88-149](../engine/src/q4lite/q4_mixers_fn.cu#L88-L149): Aliases GDN projections+scratch (`130.5 MiB`) with QSA projections+scratch (`71 + 83 = 154 MiB` post-R1) → **`-130.5 MiB`** (verified disjoint: `pj_r_` sits at offset `16,448*M*4`, past `pj_o_` end `13,952*M*4`, and `asc` is dead before `fwht128(pj_o_, pj_r_)`).
     - *(Note: After R1, `q4_mixers_fn.cu:85-91` saves `-130.5 MiB` instead of `-54.5 MiB` because GDN `pj` + `gsc` is fully absorbed inside QSA's union!)*
  2. **Drop unused Stream-2 `DenseWsH[1]` and unused `NS=2` `x2` buffer** ([q4_engine.cu:523](../engine/src/q4lite/q4_engine.cu#L523), [q4_moe.cu:1536,1594-1605](../engine/src/q4lite/q4_moe.cu#L1536)):
     - On `gfx1103`, `halo_one_stream` is ALWAYS true (`two = false` at [q4_engine.cu:921](../engine/src/q4lite/q4_engine.cu#L921)), yet `I.s2` is still created (`:361`), causing `dense_reserve(max_dense_x, 0, I.s2 ? 2 : 1)` to allocate **2 workspaces** (`48.75 MiB` total). And `dense_ws_alloc_locked` allocates `sz_x * 2u` (`x1` + `x2`) even though `halo_ns == 1` (`NS=1` single-slice INT8) never touches `x2`!
     - Reserving 1 stream and `NS=1` only shrinks `moe_dense_ws` from `48.75 → ~8.5 MiB` (**`-40.2 MiB`**), plus removing unused `w.xl` in `GroupWork` when `NS=1` saves another **`-4.0 MiB`**.
  3. **Opt-in Verify Buffers + Remove Dead Tree-Verify / `vb.z` Fields** ([q4_mixers_fn.cu:96-99](../engine/src/q4lite/q4_mixers_fn.cu#L96-L99), [q4_gdn.cu:191-194](../engine/src/q4lite/q4_gdn.cu#L191-L194), [q4_attn.cu:2265-2271](../engine/src/q4lite/q4_attn.cu#L2265-L2271)):
     - `37.62 MiB` GDN verify buffers + `1.42 MiB` QSA verify buffers (`39.04 MiB`) are allocated even without `--mtp`/`--lookup`/`--bench-window`. Making them opt-in (`opt.spec_enabled`) saves **`-39.0 MiB`** on `plain` and `parallel2`.
     - Even *with* MTP active: `vb.z` (`7.5 MiB` across 30 layers) is never written ([q4_gdn.cu:393](../engine/src/q4lite/q4_gdn.cu#L393): *"skips unused vb.z copy"*), and `k_save/v_save/k_win/v_win` (`1.25 MiB`) are for unsupported tree-verify ([q4_gdn.cu:455](../engine/src/q4lite/q4_gdn.cu#L455)) → **`-8.75 MiB`** on MTP.
  4. **Shrink dedicated `ple_gvn` from `M=1024` (`32 MiB`) to `16` rows (`0.5 MiB`)** ([q4_engine.cu:468](../engine/src/q4lite/q4_engine.cu#L468)):
     - During prefill (`N > 16`), `ple_gvn` is consumed immediately inside `f_ple(il==1)` and can live in `scratch_union`; only speculative commit (`N <= 16`) reads `ple_gvn` after layer 1! Saves **`-31.5 MiB`**.
  - *(Avoid double-counting across R2 items: `112.0 + 130.5 + 40.2 + 4.0 + 39.0 + 31.5 =` **`357.2 MiB` plain/par2**, **`326.9 MiB` MTP** on top of R1!)*
- **Risk:** Low. Verify `STRATA_Q4_TWO_STREAM` / `NS=2` exactness flag stays functional if explicitly requested by keeping a size parameter on `dense_reserve`.
- **Verification:** `ctest`, `harness_roundtrip_test.py`, `tf_jobs.jsonl` KL/NLL parity, and `bench_qwen4.py` greedy exactness.

#### Proposal R3: Cross-Module Single-Stream Transient Scratch Unification — **Saves an Additional `~250–320 MiB` (Plain) / `~310–380 MiB` (MTP)**
- **Root Cause:** On single stream `I.s`, `Q4Engine` (`scratch_union` 144 MiB + `hn` 32 + `u` 32 + `rot` 32 + `moe_dense_ws` 8.5 + `GroupWork` 9), `Q4Mixers` transient prefill scratch (`154 MiB` post-R1/R2), and `Q4Mtp` transient scratch (`44 MiB` post-R1) **never overlap in time**:
  - `Q4Engine::init` and `Q4Mixers::init` currently carve separate slabs from `ArenaKind::Scratch` and `ArenaKind::GdnSlots`!
  - Furthermore, under `use_halo_hc_bf16` (default on `gfx1103` prefill), `I.hn` (32 MiB) is reused as `halo_h_bf16` (16 MiB), leaving `I.h` (32 MiB) idle during layers `1..39`, and `I.u` (32 MiB) only uses `2 MiB` (`nz * N * 256 * 4`)!
- **Design:** Allocate **one** `TransientArena` (`~160–176 MiB` at `M=1024`) inside `StaticPool::Scratch`, passed by pointer/size to `Q4Engine`, `Q4Mixers`, `dense_reserve`, `GroupWork` activation scratch, and `Q4Mtp`. Separate `GdnSlots` into **strictly persistent per-slot state** (`32.8 MiB` GDN + `12.9 MiB` @8K / `32.3 MiB` @20K QSA indexer metadata = `45.7 MiB/slot @8K`!).
- **Also Fix `--jobs` / `--profile` `logits_rows` Explosion:** [q4_engine.cu:296](../engine/src/q4lite/q4_engine.cu#L296) defaults `opt.logits_rows = opt.max_tokens = 1024` in non-serve modes, allocating **`970 MiB`** (`1024 × 248320 × 4`) in `I.lg`! Capping `logits_rows = 16` unless `--tf` / `--logits-all` is requested reclaims **`955 MiB`** during profiling/benchmarking.
- **Custom ~4.35–4.55 bpw Checkpoint Headroom (`20.00 GiB` TTM GTT ceiling, `29.02 GiB` OS RAM):** With R1+R2+R3+R4 + direct `/dev/kfd` landed (`~0.5 GiB` non-weight overhead in plain, `~0.9–1.0 GiB` with MTP+KV), an **18.5–19.4 GiB custom model checkpoint** (`~4.35–4.55 bpw` average on the 35B MoE; see [CUSTOM_QUANT_DESIGN.md](CUSTOM_QUANT_DESIGN.md)) fits cleanly inside the host's **`20.00 GiB` TTM GTT / systemd `memoryMax`** ceiling while leaving **~9 GiB** of the `29.02 GiB` OS RAM free for Linux + desktop apps (zero swap!).

---

## Area 2: B=1 Speculative Decode

### 2.1 DDR5-5600 MoE Roofline & Coupon-Collector Math

On a **dense** LLM, verifying $N = K+1$ tokens costs nearly the same memory bandwidth as $N=1$ (weights read once). On a **256-expert top-8 MoE** on an **80.0 GB/s DDR5-5600 UMA**, each added draft token activates additional unique experts via the coupon-collector process:

$$E[U(N)] = \sum_{e=1}^{256} \left(1 - (1 - p_e)^N\right) \quad \Big(\text{uniform upper bound: } 256\big(1 - (248/256)^N\big)\Big)$$

With Zipf-skewed routing on real code/text (empirical overlap ~15–25% higher than uniform):

| Verify Window $N$ ($K=N-1$) | Uniform $E[U(N)]$ | Realistic Zipf $U(N)$ | Trunk + Experts DRAM (GB) | SOL Time @ 80 GB/s |
| :---: | :---: | :---: | :---: | :---: |
| $N=1$ ($K=0$) | 8.0 | 8.0 | 2.86 GB | 35.8 ms |
| $N=2$ ($K=1$) | 15.8 | 13.8 | 3.14 GB | 39.2 ms |
| $N=3$ ($K=2$) | 23.3 | 19.5 | 3.41 GB | 42.6 ms |
| $N=4$ ($K=3$) | 30.5 | 24.8 | 3.66 GB | 45.8 ms |
| $N=5$ ($K=4$) | 37.6 | 29.8 | 3.90 GB | 48.8 ms |
| $N=6$ ($K=5$) | 44.4 | 34.5 | 4.13 GB | 51.6 ms |
| $N=8$ ($K=7$) | 57.4 | 43.2 | 4.54 GB | 56.8 ms |

*(See [BENCHMARK.md](BENCHMARK.md) for current cliff-free `--bench-window 2..8` measurements after the `b3ecea5` `N=7..8` fix; pre-fix measurements are archived at commit `59f1f00`.)*

**Key Roofline Law for 80 GB/s MoE Speculation:**  
Expected throughput for draft length $K$ with per-step acceptance $\alpha$ and MTP draft time $t_d \approx 2.1\text{ ms/tok}$ (current 32K head) is:

$$\text{TPS}(K) = \frac{1 + \sum_{j=1}^{K} \alpha^j}{K \cdot t_d + T_{\text{verify}}(K+1) + t_{\text{ple}} + t_{\text{sample}}}$$

Because $T_{\text{verify}}(N)$ grows by **`+6–8 ms` per extra token** (unlike dense GPUs where $\Delta T \approx 0.2\text{ ms}$), **wide static trees ($N \ge 12$) lose badly** unless effective acceptance $\alpha \ge 0.85$! Winning on an 80 GB/s MoE APU requires:
1. **Slashing $t_d$, $t_{\text{ple}}$, $t_{\text{sample}}$, and fixing the $N=7..8$ verify cliff**, AND
2. **Only paying verify DRAM for tokens with high expected acceptance** (dynamic stopping + suffix/MTP grafting).

### 2.2 Proposal S1: Adaptive `16K` Sparse `S8_K` Draft Vocab & Opt-In Section 2 Screen Head *(Superseded & Shipped in `b3ecea5` + `ee02367`)*

- **Historical Problem (Fixed):**
  - Previously, default MTP allocated a duplicate `36 MiB` `Q4_G64` head covering only naive token IDs `0..32767` (blind to high-ID code/JSON/non-English/domain-specific tokens) and clamped `I.emb_dev` IDs `>= 32768` to `0`.
- **Shipped Resolution (`b3ecea5` + `ee02367`):**
  - Opt-in `--mtp-screen` loads Section 2 `dfly_screen_head_s4k` + `top64k_screen_ids_i32` with `d_emb_lut` high-ID mapping (`b3ecea5`).
  - Default bare `--mtp` now uses Commit 8's **adaptive sparse-indexed `S8_K` draft vocabulary** (`q4_adaptive_vocab.hpp` + `k_s8f_q8_halo_idx`): reads `tgt->head[d_head_ids[r]]` directly (**`0 MiB` extra head copy**, removing the duplicate `36 MiB` `Q4_G64` head completely and saving **`-65 MiB`** pool RAM alongside shrunken `emb_dev`), warm-seeds after prefill, promotes committed-LRU OOV tokens with zero NVMe stalls, supports persistence via `--mtp-vocab-file`, and accelerates high-OOV / multilingual workloads by **`+19.7%` to `+33.5%`**.

### 2.3 Proposal S2: Complete `ple_split` NVMe Overlap for Sampled Verify + GPU IQ4_NL Dequant + Pooled GPU Spec Sampler + Hybrid `ple_hot_seed`

- **Three Concrete Gaps Found in Current Verify Path:**
  1. **Sampled decode (`temp > 0`) disables `win_ple_split` ([q4_engine.cu:1139](../engine/src/q4lite/q4_engine.cu#L1139)):**
     - `STRATA_Q4_PLE_BATCH_BUILD=1` is ON ([CMakeLists.txt:77](../engine/CMakeLists.txt#L77)), so greedy verify hides $N \times 16$ NVMe `O_DIRECT` reads behind Layer 0 (~2.5 ms).
     - Real interactive chat uses sampling (`I.win_sample == true`), which hits `!I.win_sample` and **blocks synchronously** on `N*16` random 4 KiB NVMe reads (`~1.0–2.5 ms/round`) before launching Layer 0!
     - **Fix:** Add `gwinS_pre[N]` / `gwinS_post[N]` (or, under Direct AQL, simply split the AQL dispatch template at `ple_layer == 1` — zero extra graphs!).
  2. **Serial main-thread CPU IQ4_NL dequant ([q4_engine.cu:1288-1290](../engine/src/q4lite/q4_engine.cu#L1288-L1290)):**
     - `collect_win_ple()` runs `iq4nl_dequant_row()` serially on the CPU for `N*16` rows (`N=6`: 96 rows), then H2D copies `96 × 128 × 4 = 49 KiB` floats.
     - **Fix:** H2D copy raw IQ4_NL (`N * 16 * 70 B = 6.7 KiB`, **7.3× smaller!**) and fuse IQ4_NL lookup-table dequant directly into a 1-microsecond GPU kernel (or the start of `f_ple`)! Eliminates CPU dequant serialization completely.
  3. **`STRATA_Q4_SPEC_GPU` disabled under `StaticPool` ([q4_mtp.cu:1874-1875](../engine/src/q4lite/q4_mtp.cu#L1874-L1875), [q4_spec_sample_gpu.cuh:37-48](../engine/src/q4lite/q4_spec_sample_gpu.cuh#L37-L48)):**
     - `SpecGpuSamplerWs::ensure()` calls raw `cudaMalloc`, so it is gated OFF whenever `global_pool().sealed()` is true! Every sampled verify round therefore copies **`N × 248,320 × 4 = 3–6 MiB` of FP32 logits D2H** and runs CPU softmax/rejection sampling (`~1.5–3.0 ms/round`).
     - **Fix:** Pre-allocate `SpecGpuSamplerWs` (~512 KiB) inside `StaticPool::Scratch` during `Q4Mtp::init` and enable `STRATA_Q4_SPEC_GPU=1` by default.
  4. **Hybrid `ple_hot_seed` + `ple_split` ([q4_model.cu:594-672](../engine/src/q4lite/q4_model.cu#L594-L672), [q4_engine.cu:1135,1139](../engine/src/q4lite/q4_engine.cu#L1135)):**
     - Section 2's `ple_hot_seed_q8_0` (`35 MiB`, 262,144 hot rows) is gated OFF (`STRATA_HALO_Q4_PLE_SEED=false`), and enabling it currently disables `ple_split` (`!(I.halo == 2 && m_->ple_seed_rows > 0)`), hurting tail latency on misses!
     - **Fix:** Allow `ple_split` to issue async NVMe reads *only for the miss subset* while `k_halo_ple_seed_dequant` resolves hits on GPU (typically 60–80% hit rate on English/code!). Note: weigh the `35 MiB` RAM cost against custom checkpoint budget (keep toggleable; high value on Compact-v3 where RAM is plentiful!).
- **Combined S2 Gain:** **`+2–5 tok/s`** on sampled (`T > 0`) interactive chat; ~`+0.5–1.0 tok/s` on greedy verify; `untracked_allocs=0`.

### 2.4 Exact Root Cause of the `N=7..8` Verify Cliff (`79.07 ms @ N=6 → 119.84 ms @ N=8`)

Direct disassembly of compiled AMDGPU `.note` msgpack metadata from `/workspace/build/engine/.../q4_hc.cu.o` and `q4_moe.cu.o`, combined with code inspection, pinpoints **four compounding causes** of the `+40.8 ms` jump (`N=6 → N=8`) and `K=7` sweep drop (`42.01 → 33.53 tok/s`):

1. **HC `split2f` Kernel Regresses Sharply at `NT >= 7` ([q4_hc.cu:1391-1395](../engine/src/q4lite/q4_hc.cu#L1391-L1395)):**
   - `NT = 1..6`: launches barrier-free `k_s8_split2f_q8_wpr1<NT>` (**20–51 VGPRs, 0 LDS, 4 rows/CTA** → 16 waves/SIMD).
   - `NT = 7..8`: switches to `k_s8_split2f_q8_wpr2_rb2<NT>` (**89–98 VGPRs, 256 B LDS + `__syncthreads()`, 2 warps/row** → occupancy drops **50%** from 16 → 8 waves/SIMD across 80 HC calls/step!).
   - *Fix:* Keep `wpr1` for `NT=7,8` by splitting the 8-token inner loop into two 4-token register tiles (keeps VGPRs `<= 44`, 0 LDS, 0 barriers — notice `k_s8f_q8_halo<1,8,1>` already achieves **39 VGPRs, 0 LDS**!).
2. **Grouped MoE Switches from 2-Row/Warp to 1-Row/Warp at `cnt >= 5` ([q4_moe_halo.inc:130-154, 283-285](../engine/src/q4lite/q4_moe_halo.inc#L130-L154)):**
   - At `N=6`, almost all experts have `cnt <= 4` (`row_dot_q8_grp`, 2 weight rows/warp = 2× `act_q8` reuse). At `N=8` (`P=64` pairs), hot experts cross `cnt = 5..8` and drop to `row_dot_q8_grp1` (1 weight row/warp, doubling `act_q8` traffic and halving inner-loop ILP) while `k_grp_q8_unified` holds `83 VGPRs` and `7,428 B LDS`.
   - *Fix:* Tile `cnt = 5..8` as two 4-token passes inside 2-row `row_dot_q8_grp` OR introduce a Wave32 `16×16×16` INT8 WMMA micro-tile for `cnt >= 6` (on `N=8`, hot experts with `cnt = 6..8` reach `AI >= 6` ops/byte!).
3. **Coupon-Collector MoE DRAM Expansion:** Moving `N=6 → N=8` adds ~9–12 unique experts/layer × 40 layers × 1.134 MiB = **`+410–540 MiB` DRAM** (`+6–8 ms` irreducible physics on 80 GB/s DDR5).
4. **40 W PPT / Thermal Drift in Multi-Config Sweeps:** Multi-config sweeps can suffer temporary PPT/thermal clock dips if run back-to-back without cooldown; always verify with fixed cooldown and SCLK/PPT logging (`bench_qwen4.py`). *(The `N=7..8` HC/MoE cliff analyzed above was fixed in commit `b3ecea5`; see [BENCHMARK.md](BENCHMARK.md) for current cliff-free `--bench-window 2..8` timings.)*

### 2.5 Literature & OSS Survey: What Actually Beats Linear `K=2..5` MTP on an 80 GB/s 256-Expert MoE APU?

Synthesizing recent speculative decoding papers and production engines (vLLM, SGLang, llama.cpp):

| Method | Mechanism | Fit on 80 GB/s, 256-Expert MoE APU | Verdict |
| :--- | :--- | :--- | :---: |
| **EAGLE-2 / EAGLE-3** (dynamic draft trees, tri-layer fusion, $N=16..64$) | Expands branching tree of $16..64$ candidates; target verifies in 1 pass. | **Poor for wide trees ($N \ge 12$):** Different tree branches activate disjoint experts (`U(16) ≈ 103`, `U(32) ≈ 162` experts/layer → `4.7–7.3 GB` DRAM/round = **85–130 ms!**), destroying speedup unless $\alpha > 0.9$. Also requires re-training tri-layer draft weights. | **Skip wide trees.** *(Tiny depth-3/4 binary branch $N \le 6$ at top-2 ambiguity points is viable ONLY if GDN/QSA tree-mask verify is added.)* |
| **Medusa-2** | Parallel MLP heads predicting $t+1..t+k$ independently. | Lower acceptance $\alpha$ than autoregressive MTP (which sees prior draft tokens & hidden state), and still pays MoE tree-width DRAM penalty. | **Skip** — native `MTP.strata` already dominates Medusa. |
| **AdaEDL / SVIP** *(NeurIPS / arXiv 2025)* | **Training-free entropy/cost-based dynamic draft length:** stops drafting immediately when marginal expected accepted tokens fall below hardware marginal verify cost. | **SHIPPED (Commits 3, 7, 10):** Replaced the legacy static confidence cutoff with `DynamicMtpPolicy` (Dinkelbach best-first frontier + bottom-up pruning up to `M=16`, `TierC` `ExpertCostModel` backed by Section 2 `embed_lookahead_L0_L5_s8k`, and smooth `T^1.5` `DraftCalibrator` across `T ∈ [0, 1.5]`) — **default on bare `--mtp`, zero accuracy loss!** | **DONE (S3)** |
| **SAM-Decoding + MTP Grafting** *(arXiv 2024/2025)* | $O(1)$/step Suffix Automaton (SAM) finds longest exact match in prompt/history; grafts onto neural drafter when match length $m < K$. | **SHIPPED (`graft_suffix_chain`):** `q4_mtp.cu:2566-2586` + `q4_spec_policy.hpp:881,894,1326` ALREADY perform mid-tree `hd_->propose_after()` + `policy_.graft_suffix_chain()` (0-ms suffix extensions anchored onto MTP draft slots!). Phase-2 also wires `ShadowCodec` (`q4_draft.cpp`) for JSON-escape/diff ShadowSAM and persists trailing token IDs (`.tok` companion + `SUFFIX_SEED`) across `GDN_LOAD`/`KV_LOAD` restores. | **DONE (S3 + Phase-2)** |
| **Token Recycling** *(ACL 2025)* | Maintains lightweight top-$k$ next-token adjacency matrix from previous target steps; zero neural draft cost. | **Good zero-cost complement** when `--mtp` is OFF (e.g., 21 GiB custom checkpoint with tight RAM) or as fallback on low-confidence steps where running MTP (`2 ms`) isn't worth it. | **Medium (optional no-MTP mode)** |
| **MoE-Spec / EVICT / MoESD** *(arXiv 2025/2026)* | **EVICT** prunes low-confidence tree suffixes *before* verify to cap unique experts (lossless). **MoE-Spec** caps active experts/layer to budget $B$ during verify by aggregate routing weight (lossy/approximate). | **EVICT** = lossless confidence truncation (directly reinforces AdaEDL!). **MoE-Spec** violates exact target distribution (changes KL/greedy parity — risky for coding/math exactness), though worth offline ablation *only* if paired with exact fallback on disagreement. | **Adopt EVICT (lossless); skip lossy MoE-Spec by default** |

#### Proposal S3: Bandwidth-Aware Dynamic Cost-Benefit Stopping (`M<=16`), `TierC` `ExpertCostModel` & Opt-In Tree Verify *(Shipped in `eb59d66`, `fa95556`, `c8e9f8a`)*
- **Shipped Architecture:**
  1. Replaced the legacy fixed scalar confidence cutoff (and removed `--spec`/`--mtp-conf`/`--lookup-max-t` in `fa95556`) with `DynamicMtpPolicy` (`q4_spec_policy.hpp`) + `ExpertCostModel` (`q4_expert_model.hpp`): Dinkelbach best-first frontier expansion up to `M=16` with bottom-up pruning, smooth `T^1.5` `DraftCalibrator` interpolation across `T ∈ [0, 1.5]`, `VerifyCostModel` tuned for Commit 8's zero-spill radix sampler and `lm_head` `N=5..7` GEMV, and automatic re-seeding on phase-dependent `DECODE` temperature switches (`c8e9f8a`).
  2. Enabled opt-in branching tree speculative drafting & verification (`--mtp-tree`: Heavy-Child-Last 3-slot LDS GDN + provisional-slot QSA + lossless k-ary GPU rejection sampling).
  3. Combined with Commit 2 (`9982c20`) `M=1..16` hybrid persistent MoE verify, Commit 4 (`fd80538`) RecoverSSM Cached-`u_t`, Commit 8 (`ee02367`) adaptive sparse `S8_K` vocab + radix sampler, and mid-tree `graft_suffix_chain()` (`q4_mtp.cu:2582`), default bare `--mtp` reaches **`46.8–49.2` agg (`50.6–54.8` gm)** greedy (`code_edit` `115–123 tok/s`) and **`45.9–46.9` agg (`45.1–46.5` gm)** at `T=1.0 K=20/64` (**100% lossless**). Phase-2 expands the default adaptive vocab to `M=24,576` with zero-alloc `Q4AVEMA2` persistent Global EMA, fixes the `map_emb_ids_kernel` OOV token-0 clamping bug, enables `n>=2` MTP MoE dedup + dead-row masking, and wires `ShadowCodec` + `.tok` suffix persistence.

---

## Area 3: B=2 Parallel Decode & The Compilation / Direct-AQL Question

### 3.1 `B=2` Physical Roofline Analysis

- **Physical Roofline (`B=2`, short ctx):** Trunk (`2.401 GB`, read once!) + GDN BF16 state (`2 slots × 30L × 2 MiB R+W = 0.126 GB`) + ~13.8–15.0 unique experts/layer × 40 × 1.134 MiB (`0.65–0.71 GB`) + KV/activations (`~0.08 GB`) = **`3.26–3.32 GB/step`**.
  - Ideal 80.0 GB/s SOL: **`41.0–42.5 ms/step` (`47.1–48.8 tok/s agg`)**.
  - Realistic 86% DDR5 efficiency (matching `B=1` achieved efficiency of `68.8 GB/s`): **`47.5–48.3 ms/step` (`41.4–42.1 tok/s agg`)**, and with shared-domain expert overlap (`~12.5` unique experts): **`~45.5 ms/step` (`44.0 tok/s agg`)**.
- **Current status:** `B1` (`eff_grp_min=2`, `B=1` tail routing, hoisted page ensure), `batch_ple_split` / packed batch pos (`b3ecea5`), and `B=2..16` parameterized AQL graph replay (`3e39aff`) have landed; see [BENCHMARK.md](BENCHMARK.md) for current `parallel2` throughput and host CPU numbers.

### 3.2 Exact Bottlenecks Audited Across `q4_serve_batch.hpp`, `q4_engine.cu`, `q4_mixers_fn.cu`, `q4_moe.cu`, `q4_attn.cu`

*(Correction to stale note in [ARCHITECTURE_AUDIT.md:32](ARCHITECTURE_AUDIT.md#L32): Direct inspection of [q4_engine.cu:901](../engine/src/q4lite/q4_engine.cu#L901) and [q4_engine.cu:1603](../engine/src/q4lite/q4_engine.cu#L1603) confirms that `f_inject_hc_read` and `fuse_moe_inj` (`moe_merge_inject_n`) **DO** fire for `I.batch` on HEAD `923b452`, and `halo_one_stream` IS active! The **actual** remaining bottlenecks causing the `~6.5–9.0 ms/step` gap are the 5 items below.)*

| # | Bottleneck | Exact `file:line` | Mechanism & Measured/Roofline Cost | Fix (Proposal) |
| :---: | :--- | :--- | :--- | :---: |
| **1** | **Eager HIP dispatch (NO `hipGraph` for `I.batch`)** | [q4_engine.cu:1329](../engine/src/q4lite/q4_engine.cu#L1329)<br>`!I.batch && N == 1` | Dispatches **~1,100 kernels/step eagerly** through `libamdhip64` + HSA queues (`~3.0–4.5 µs` CPU+barrier overhead/launch) = **`+3.3–5.0 ms/step`**! | **B2 (Direct AQL Template Ring)** |
| **2** | **NO Grouped Q8 MoE Deduplication for `B=2`** | [q4_engine.cu:948-950](../engine/src/q4lite/q4_engine.cu#L948-L950)<br>`eff_grp_min = (I.win_mode && N <= 16) ? 0 : 16` | Because `I.win_mode == false` in `forward_batch`, `B=2` runs per-pair `k_gemv_ch4` (16 pairs/layer), streaming overlapping hot experts **TWICE** (`~1.5–3.5` overlaps/layer × 40 × 1.134 MiB = `68–160 MiB` wasted DRAM) = **`+1.0–2.3 ms/step`**! | **B1 (`eff_grp_min = 2` for `I.batch && N>=2 && N<=16`)** |
| **3** | **Unfused 14-Kernel `attn_decode_batch_slots` + 10× Page Ensure + No Shared-Prefix KV Reuse** | [q4_attn.cu:3320-3445](../engine/src/q4lite/q4_attn.cu#L3320-L3445)<br>[q4_mixers_fn.cu:395-399](../engine/src/q4lite/q4_mixers_fn.cu#L395-L399) | Launches **140 tiny kernels/step** across 10 QSA layers, calls `radix_arena_.ensure_slot_writable_range` **10×/step mid-forward** (can sync on page growth!), and reads shared-prefix KV (e.g., `pi` system prompt via `SLOT_FORK`) **twice**! Cost: **`+1.0–1.8 ms/step`** (short ctx), **`+4–7 ms/step`** (long ctx). | **B1 (hoist ensure) + B3 (fuse + union-KV for shared prefix)** |
| **4** | **Synchronous PLE NVMe Gather + Per-Slot `ple_conv_add` Loop** | [q4_engine.cu:1122-1127, 1135](../engine/src/q4lite/q4_engine.cu#L1122-L1135) | `!I.batch` disables `ple_split` overlap → blocks synchronously on `2 × 16 = 32` random 4 KiB NVMe reads + CPU dequant + H2D before Layer 0 (`+0.5–1.0 ms/step`), and loops `ple_conv_add` once per slot. | **B3 (`batch_ple_split` + batched `ple_conv_add`)** |
| **5** | **`B=1` Tail Degrades to Eager `forward_batch(..., B=1)`** | [q4_serve_batch.hpp:739](../engine/src/q4lite/q4_serve_batch.hpp#L739) | When 1 of 2 slots finishes early (e.g., `slot1=122, slot0=128`), remaining tokens stay in `forward_batch` (eager, no graph, no `ple_split`) instead of `select_slot(k)` + graphed `forward(..., N=1)` → **`+4–6 ms/step`** on every tail token! | **B1 (10-line dispatch to graphed `N=1` when `active==1`)** |

### 3.3 Definitive Answer: *"There was an obvious compilation thing for B=2 — is it still applicable if we're refactoring to a direct AQL runtime?"*

Let's separate the two senses of "compilation" with complete clarity:

1. **Kernel C++/HIP Template Compilation (Already Done!):** Every `N=2` kernel specialization (`k_s8f_q8_halo<1,2,1>`, `k_s8_split2f_q8_wpr1<2>`, `k_hc_up_mix_q8_n<32,2>`, `k_gemv2_swiglu_s8_q8<2>`, `k_router_bf16<2>`, `k_gemv_bf16_pair<2>`, `k_grp_q8_unified`) is **already compiled** into `qwen4-engine` and invoked at `B=2`. Nothing is missing at the HIP compiler level.
2. **Command-Buffer / Graph Compilation (`hipGraph` Capture & Instantiation — THE "Obvious Thing"):**
   - **Why `B=2` skipped it under HIP/ROCm:** `Q4Engine` compiles `B=1` and verify windows into `hipGraphExec_t` objects (`hipGraphBeginCapture` + `hipGraphInstantiate`), eliminating ~3.5–5 ms/step of HIP launch overhead. `B=2` skips this (`!I.batch` at [q4_engine.cu:1329](../engine/src/q4lite/q4_engine.cu#L1329)) because:
     - `attn_decode_batch_slots` ([q4_attn.cu:3320](../engine/src/q4lite/q4_attn.cu#L3320)) passes `HaloBatchPosChunk` (`pos_of[0..B-1]`) and `max_active` **by value on the host**, and `gdn_run_batch` passes `BatchPtrs` (slot pointers) by value — both change every step or every slot-set change, breaking static `hipGraph` capture.
     - `hipGraph` cannot cheaply patch scalar kernel arguments across 1,100 nodes without calling `hipGraphExecKernelNodeSetParams` (which in ROCm is slow and forces per-slot-bitmask graph explosions + ~100 MiB driver metadata).
   - **Does it still apply under `@research-kfd`'s Direct `/dev/kfd` + HSA AQL Packet-Ring Runtime?**
     - **NO for `hipGraph` itself — AQL makes `B=2` *strictly simpler and faster*!**
       - In a direct AQL backend, a forward pass is just a **flat array of 64-byte `hsa_kernel_dispatch_packet_t` structs** (`~1,100 × 64 B = 70 KiB`!) backed by a contiguous host-visible `kernarg` slab (`~128 KiB`).
       - To replay `B=2` for **any** slot combination and **any** per-slot positions `pos_of[0..1]`, the CPU simply **patches the ~40 mutable scalar fields** (or writes `d_batch_pos` / `d_slot_ptrs` once in a 256 B device struct — **~200 ns!**), `memcpy`s the pre-built AQL packet template into the hardware ring buffer, flips packet headers atomically, and rings **ONE 64-bit KFD doorbell** (`~5–15 µs` total CPU overhead vs `3.5–5.0 ms` eager HIP!).
       - **Zero `hipGraph` capture**, **zero `hipGraphInstantiate`**, **zero combinatorial graph explosion per active slot mask**, and **<256 KiB total memory** vs ~180 MiB of ROCm/HIP runtime BOs!
     - **YES — 100% still applicable for ALL non-graph `B=2` fixes!**
       - **Recommendation: Do NOT waste time writing `hipGraph` capture for `B=2` under ROCm if direct AQL is landing next.** Instead, land the **AQL-agnostic kernel/runtime fixes immediately** (`B1` + `B3`: grouped Q8 MoE dedup, `B=1` tail routing, hoist `ensure_slot_writable_range`, `batch_ple_split`, fused/shared-prefix QSA batch attention), which recover **`~3.0–5.0 ms/step` today AND under AQL**, and let Direct AQL's Packet-Ring Template Replay automatically absorb the remaining **`~3.5–5.0 ms/step`** dispatch gap!
- **Projected `B=2` Performance:** `54.4 ms` (`36.76 tok/s`) → **`~49.5 ms` (`40.4 tok/s`)** with `B1+B3` on HIP → **`~45.5–47.5 ms` (`42.1–44.0 tok/s agg = 89–93% SOL`)** with Direct AQL!

### 3.4 Proposal B4: `B=2` + Speculative Decoding (`→ 60–75+ tok/s agg`)
Currently `parallel2` forces `spec=off`. Following **SGLang's Adaptive Speculative Decoding**, at `B=2` with `K=2` (`N=3` per slot → `6` total tokens verified jointly in ONE forward pass!):
- **Roofline Math:** At `6` total tokens across 2 slots (`P=48` pairs), verify cost is **`~76–79 ms`** (already measured via `--bench-window N=6 = 79.07 ms`!).
- Even at conservative `K=2` acceptance (`2.3` tok/slot → **`4.6` tokens accepted/round**) + `2 × 2.5 ms` batched MTP draft (`5.0 ms`, shared MTP weights read once for both slots!):
  $$\text{TPS}_{\text{agg}}(B=2, K=2) = \frac{4.6 \text{ tok}}{79.1 + 5.0 \text{ ms}} = \mathbf{54.7\text{ tok/s agg}}$$
- On agentic code/tool editing (with SAM lookup hitting `~5.4` tok/round): **`~64–75 tok/s agg`**! Requires only `+39 MiB` verify buffers for slot 1 and batched 2-slot MTP (`N=2` MTP already supported!).

---

## Area 4: Prefill (`40 W PPT` / `tok/J`) & Codebase/Build Simplification

### 4.1 40 W PPT Physics & Prefill Energy Budget

At ~790–800 tok/s (~1,286 ms per 1024-token chunk), the Ryzen 7 PRO 8840HS + Radeon 780M hits **`39.0 W` / `40.0 W` PPT**, throttling `SCLK` from `2330 → 2091 MHz`:
- **Current Energy Efficiency:** `790 tok/s / 39.0 W` = **`20.3 tok/J`** (`49.4 mJ/tok`) — already **2.5–3× higher `tok/J`** than typical 8B dense models on 40 W APUs (which lack FlashInfer/custom WMMA on `gfx1103`).
- **Per-Chunk Breakdown (`1,286 ms`, `1024` tokens):**

| Component | Time (ms/chunk) | % Chunk | Primary Bottleneck | Key OSS / Paper Insight | Realistic Gain on Compact-v3 |
| :--- | ---: | ---: | :--- | :--- | :--- |
| **Routed MoE** (40L) | 478 ms | 37.2% | 11.34 GiB weight BW (~152 ms SOL) + 64-group dequant ALU + INT8 WMMA (`~250 ms`) | `ik_llama.cpp`/MLC-LLM fused dequant+WMMA; `W_dn` → `hc_inject` fusion; custom 256-group quant | `-25–40 ms` (Compact-v3); `-150+ ms` (custom 256-grp quant) |
| **Dense `S8_K` GEMM** (40L) | 424 ms | 33.0% | 68–69% peak INT8 WMMA (`256` WMMA vs `64` mandatory per-64-group scale ALU + `50` LDS cycles) | RDNA3 `v_pk_mul_f32` / coalesced LDS scale broadcast; 256-group quant cuts scale ALU 4× | `-15–25 ms` (Compact-v3); `-110+ ms` (custom quant) |
| **Hyper-Connections** (80×) | **187 ms** | **14.5%** | **~7.8–8.8 GB/chunk DRAM!** (`h_bf16` R+W in P1 + R in P4 = 3.84 GB; `rot_i8` 4× read in P2; FP32 `y_prev`/`x_out`) | **DeepSeek mHC**: norm-reordering & SRAM-resident fusion (keeping 4-stream HC overhead to ~6.7%!) | **`-45–65 ms`** (**highest Compact-v3 prefill ROI!**) |
| **QSA FlashAttention** (10L) | **118 ms** | **9.2%** | `k_q4_prefill_fa_wmma`: **`lds=52,240 B`, `vgpr=218..232` → ONLY 1 CTA/CU (1 wave/SIMD!)**, zero cross-block latency hiding! | FlashAttention-2/3 Wave32 tiling: shrink LDS `< 32 KiB` (2 CTAs/CU) + drop redundant `q_proj` gate reload | **`-25–40 ms`** |
| **GDN Chunked Scan** (30L) | 77 ms | 6.0% | `k_halo_gdn_wmma_prep_h16` + `scan_h16` (`C=64` WY scan) + FP32 `z` gate read | **Qwen FlashQLA (TileLang)**: algebraic WY reformulation fusing prep+scan & eliminating intermediate `tp` (`8 MiB × 30L = 240 MiB`) DRAM round-trip | `-15–20 ms` |
| **Total** | **1,286 ms** (`796 tok/s`) | 100% | **40 W PPT cap** (`DDR5 PHY` + `WMMA` + `VALU`) | Reducing DRAM bytes lowers DDR5 PHY watts (~15–20 pJ/bit!), letting SCLK boost `2091 → ~2220 MHz`! | **`~1,120–1,160 ms` (`880–915 tok/s`, `+12–15%`)** |

### 4.2 Concrete Prefill Optimization Proposals

#### Proposal P1: Cut Hyper-Connections Prefill DRAM by ~40% (`187 ms → ~125–140 ms`, **+35–55 tok/s**)
Inspecting `k_hc_p1_pf`..`k_hc_p4_up_mix_swiz4_pf` ([q4_hc.cu:1502-2026](../engine/src/q4lite/q4_hc.cu#L1502-L2026)) and its call sites ([q4_engine.cu:1550-1588](../engine/src/q4lite/q4_engine.cu#L1550-L1588)) reveals **three direct DRAM wastes** across 80 HC calls/chunk:
1. **Unnecessary FP32 `I.y` (`y_prev`) between MoE/Mixers and HC Pass 1:** `moe_merge_bf16` ([q4_engine.cu:1012](../engine/src/q4lite/q4_engine.cu#L1012)) and `gdn`/`attn` `o_proj` write `I.y` in **FP32 (`8 MiB`)**, which `k_hc_p1_pf` immediately injects into **BF16 `h_bf16`**! Emitting `I.y` in **BF16 (`4 MiB`)** cuts `4 MiB × 2 (W+R) × 80 =` **`640 MiB/chunk`** (`~9 ms` + ~1.5 W DDR5 power!).
2. **Unnecessary `rot_i8` L2 thrashing in Pass 2 (`k_hc_p2_down_sk_pf`, [q4_hc.cu:1618-1741](../engine/src/q4lite/q4_hc.cu#L1618-L1741)):** Grid `dim3(bx=4, by=8, bz=2)` launches 3 concurrent `by` tiles (12 CUs) × `512 KiB` `rot_i8` + `1.07 MiB` `w_down` = `2.6 MiB > 2.0 MiB` L2, causing redundant DDR5 fetches of `8 MiB` `rot_i8` across `bx=0..3` (`~1.0–1.5 GB/chunk` wasted!). Changing to a **128×64 tile (`bx=2`, `by=16`, `bz=2`, `256` rows covered by just 2 CTAs)** or swizzling `bx` inner with `K`-slab tiling keeps `rot_i8` resident in L2 (`-1.0 GB/chunk`, `~14 ms` saved!).
3. **Pass 4 (`k_hc_p4_up_mix_swiz4_pf`, [q4_hc.cu:1779](../engine/src/q4lite/q4_hc.cu#L1779)):**
   - Still writes FP32 `I.x` (`8 MiB × 70 calls = 560 MiB/chunk`!) on GDN & MoE layers *solely* for the tiny BF16 `a/b` or `router` projections (`[32, 2048]` / `[256, 2048]`) — emitting `I.x` in **BF16 (`4 MiB`)** (since `k_router_prefill_bf16_wmma` and `k_gemm_bf16_wmma_hilo` convert `x` to BF16 anyway!) saves **`560 MiB/chunk`** (`~8 ms`) AND eliminates FP32→BF16 conversion inside the router/GDN gates!
   - Furthermore, following **DeepSeek mHC**, increasing Pass 4 token tile from `32 → 64` (2× WMMA N-reuse of `w_up`) halves `w_up` LDS loads and cuts barrier count from `18 → 10`/CTA (`~12–18 ms` saved!).
- **Verification:** `tf_jobs.jsonl` KL/NLL parity (`avg_nll <= 3.66`) + `bench_qwen4.py --cases prefill_4k,prefill_16k` with SCLK/PPT telemetry.

#### Proposal P2: QSA FlashAttention Occupancy Doubling (`118 ms → ~80–90 ms`, **+25–40 tok/s**) + MoE/GDN Fusion (`+15–30 tok/s`)
1. **QSA FlashAttention (`k_q4_prefill_fa_wmma`, [q4_attn.cu:1480-1718](../engine/src/q4lite/q4_attn.cu#L1480-L1718)):**
   - Binary `.note` audit proved `k_q4_prefill_fa_wmma` uses **`lds = 52,240 B`** (out of 65,536 B/CU) and **`218–232 VGPRs`**, capping occupancy to **1 CTA/CU (4 waves/CU = 1 wave/SIMD!)**. On RDNA3, 1 wave/SIMD stalls completely on every `v_wmma` and global KV load!
   - **Fix:** Shrink Q/K/V staging in LDS from `52,240 B → <= 32,768 B` (single-buffered K/V tile or half-block `B_c = 32` with register prefetch of next block's K scale/data, matching `llama.cpp` RDNA3 `rocWMMA` FlashAttention tiling) and cap VGPRs `<= 128` (via recomputing or streaming `O` partial tiles) → **doubles occupancy to 2 CTAs/CU (2 waves/SIMD)**, hiding KV dequant + DDR5 latency for **`-25–35 ms/chunk`**!
2. **GDN WY Prep+Scan Fusion (FlashQLA-inspired, [q4_gdn.cu:365-377](../engine/src/q4lite/q4_gdn.cu#L365-L377)):**
   - `k_halo_gdn_wmma_prep_h16` writes `tp` (`N × 4096 × 2 = 8 MiB`) to DDR5, immediately read back by `k_halo_gdn_wmma_scan_h16` (`480 MiB/chunk` round-trip across 30 layers!). Fusing chunk-64 WY inversion directly inside `scan_h16`'s prologue (using LDS) eliminates `tp` DRAM traffic (**`-10–15 ms/chunk`**) and shrinks `gdn_scratch` by `8 MiB`.
3. **MoE `W_dn` + `moe_merge_bf16` Atomic/Direct Epilogue (`q4_moe_i8_direct.inc`):**
   - Today `W_dn` writes `I.ye` (`32 MiB` BF16 × 40L = `1.28 GB/chunk`), then `moe_merge_bf16` reads `I.ye` (`1.28 GB`) + `sh_y` (`320 MiB`) and writes `I.y` (`320 MiB`) = `3.2 GB/chunk`! Accumulating weighted expert outputs directly into `I.y` (or fusing `sh_y` init + `atomicAdd` FP32/packed-BF16 into `I.y` when `top_k=8` has low contention across 2048 columns) saves **`~2.5 GB/chunk` DRAM (~20–30 ms + ~2 W DDR5 power!)** AND removes `I.ye` (`64 MiB`) from `StaticPool`! *(Note: non-deterministic atomic FP32 order must be gated off under `STRATA_EXACT=1`, or kept deterministic via 2-pass small-tile reduction in L2.)*

#### Proposal P3: Custom Checkpoint Quantization Format for Prefill (`TODO.md`: *"Investigate quant scheme that works better for prefill?"*)
`S8_K`/`S3_K..S7_K` on `gfx1103` hit a hard ALU+power wall around ~800 tok/s because **every 64-element sub-group has its own FP16×U8 scale**, forcing **64 VALU `v_fma`/`v_cvt` cycles per 256 WMMA cycles** (25% ALU + register-file power overhead!). For a future **18–21 GiB (~4.3–4.6 bpw) custom checkpoint**:
- **Use 256-element group scaling (1 scale per superblock, matching `K=256` WMMA outer step!)** or **native `Q4_0`/`MXFP4` E8M0 power-of-two exponent scaling** on dense trunk (`S8_K` → `S8_256` or `BF16`/`FP8` for dense trunk = only `2.3 GiB`!) and routed experts (`S4_256` / `S5_256`):
  - Cuts scale-application VALU ops by **4×** (`64 → 16` cycles per `K=256` tile!), drops dense/MoE WMMA per-chunk time by **~20–28%**, AND lowers VALU dynamic power so 40 W PPT SCLK climbs back to `2250+ MHz` → **`1,050–1,200+ tok/s` prefill** on the exact same 780M silicon!
  - Even better: **BF16/INT8 uniform per-channel (or per-256) dense trunk** (`2.29 GiB` in `S8_K` stays `2.25 GiB` in per-channel `INT8` — **zero extra RAM**, **-2.5% smaller**, and **eliminates ALL per-64-group dequant ALU** in dense `S8_K` GEMMs, cutting `424 ms → ~310 ms` immediately!).

---

### 4.3 Dead-Code, Legacy CLI & Kernel Template Bloat Cleanup (Completed in `898c6b8`, `fa95556`, `d8a2f7b`)

- **`898c6b8` (C1 + C2):** Deleted 10 dead CUDA/legacy files and ~580 dead/spill kernel instantiations while preserving all 8 Strata codecs (`S1.5`..`S8_K`), `STRATA_EXACT=1`, `STRATA_HALO_Q4=0`, vision, and MTP; consolidated scattered `std::getenv()` switches into [`engine/include/q4/runtime_config.hpp`](../engine/include/q4/runtime_config.hpp) (`-3,761` LOC).
- **`fa95556` (Commit 7):** Removed legacy static MTP CLI flags/paths (`--spec`, `--mtp-conf`, `--lookup-max-t`, etc.), duplicate aliases, and 18 ignored stub flags (`-905` net LOC) while promoting engine-dictated optimal defaults.
- **`d8a2f7b` / `1e9bd4f` → Phase-2 (Unified Engines):** Pruned superseded/HIP-unreachable kernels (`k_i8_dirx_lds_c`, `NS=2` wire, `LANE_CELL=true` `2,060 B` spill, `block_scores_*`, EXACT-only `T1-1`, `ling32` `T1-4`), replaced `SnapGuard` with a fixed `4 MiB` streaming snapshot buffer, and consolidated active GPU kernels into unified performance-model engines (`QuantGemvEngine`, `QuantWmmaEngine`, `QsaAttnEngine`, `GdnEngine`, `QsaSelectEngine`) enforced by `tools/audit_hsaco.py`. Current result: **`3.64 MiB`** binary, **`755.0 KiB`** `.hip_fatbin` (`-29.8%` vs `1e9bd4f`), **`506`** GPU kernels across 34 TUs, **`0`** VGPR/private spills, max VGPR **`128`**, max TU **`7.28 s`**.

---

## Area 5: Net-New Strata-Compatible Optimizations (`A1–A9`, 2025–2026 Audit)

The ranked proposals in the top table (**A1–A9**) capture clean architectural and hardware-physics wins applicable directly on Strata v1.2 checkpoints without ad-hoc kernel explosion:

1. **A1 — MTP Drafter Efficiency (`q4_mtp.cu:819,869,1491-1619,1656`):**
   - `Q4Mtp::Impl::body()` launches ~28 small GEMVs sequentially; wrapping independent projections (`fc_emb||fc_hid`, `wq||wk||wv||w_ix`, `router||sh_g||sh_u||sh_gate`, `sh_d||moe_routed`) in `q4kfd::ConcurrentScope` removes ~10 GPU drains/draft *(Phase-2)*.
   - Lowering MTP MoE dedup from `n >= 16` to `n >= 2` + masking rejected rows `keep..N-1` cuts linear refresh and multi-branch frontier (`b=2..4`) MTP MoE reads by 30–60% *(Phase-2)*.
   - `STRATA_HALO_Q4_MTP_BITS` defaults to **`4`** (`28.5 MiB` `Q4_G64` trunk; `=8` retains `54.1 MiB` Q8 opt-in); Phase-2 A/B confirmed `Q4_G64` wins drafting by **`-4.2%..-15.4%`** (`frontier b=1`: `2.011 → 1.702 ms`) and E2E non-edit geomean by **`+0.3%` (`T=0`) / `+2.0%` (`T=1.0`)** with ~26–33 MiB lower footprint and zero acceptance drop, and `VerifyCostModel` tracks Q4 vs Q8 trunk latency directly.
   - Future follow-up: GPU-maintained `16K/24K Q4_G64` adaptive draft-head shadow updated directly from `tgt->head` inside `apply_vocab_updates_gpu` (halves draft-head BW from `0.49–0.74 ms → ~0.25–0.37 ms`; echoes **FR-Spec** `arXiv:2502.14856`, **VocabTrim** `arXiv:2506.22694`, **SpecVocab** `arXiv:2602.13836`).
2. **A2 — RDNA3 `gfx1103` GL2 Protection & Coherent Micro-Sync:**
   - On a **2 MiB GL2** APU, streaming `2.97 GB` of one-shot weights per decode step evicts activations, GDN state, E8P tables, and QSA KV blocks. Marking weight pointers non-temporal (`__builtin_nontemporal_load` / `SLC` bypass) strictly inside `N<=8` GEMV (`QuantGemvEngine`) preserves GL2 for working sets.
   - `kfd_queue.cpp:241` emits `HSA_FENCE_SYSTEM` on every `sync_stream()`, flushing the entire 2 MiB GL2 on every MTP draft step; a coherent `GLC/SLC` store + host-polled epoch word for 64 B `MtpDraftTop4Dev` avoids repeated GL2 flushes during drafting.
3. **A3 — Fused `lm_head` Top-K & Exact Coarse-Fine Pruning (`CFHead`):**
   - Routing `N=1` sampled fallback through GPU `spec_sample_window_gpu(..., N=1)` removes `993 KiB` D2H + CPU `make_dist` *(Phase-2)*.
   - Fusing Stage-1 block Top-K/argmax into `lm_head`'s epilogue eliminates `N × 248,320 × 4 B` (`6–16 MiB`) `I.lg` round-trips (`-0.25–0.45 ms/round`, `-15 MiB` scratch).
   - Optional 100%-lossless **Cauchy-Schwarz branch-and-bound `lm_head`** (`CFHead`): evaluate exact `S8_K` on the active `24K` adaptive vocab to get exact $K$-th logit lower bound $\tau_K$, then screen the remaining `224K` rows via a compact coarse proxy + precomputed residual norms $e_i = \|w_i - \hat{w}_i\|_2$ (`485 KiB` FP16), skipping exact `S8_K` whenever $\langle \hat{w}_i, x\rangle + e_i\|x\|_2 < \tau_K$ (`>80–90%` skip on greedy / `T=0.3` steps!).
4. **A4 — Commit/Refresh Overlap & Autonomous GPU Draft Burst:**
   - Overlap 30L `spec_commit_dev` concurrently with `mtp_.refresh_and_sync_linear` via `ConcurrentScope`, and chain `K_burst=2..3` linear draft steps inside one graph when `p1 > 0.92` to cut CPU-GPU sync roundtrips 2–3×.
5. **A5 — MoE Intermediate Buffer Elimination:**
   - Direct weighted `W_dn` FP32 `atomicAdd` into pre-initialized `I.y` (using `gfx1103` GL2 `global_atomic_add_f32`, gated off for `STRATA_EXACT=1`) removes `d_ye_bf16` (`2.56 GB/chunk` R+W) and `moe_merge_bf16`; matching `W_gu` 128-row tiles to `FWHT-128` fuses `SwiGLU + /S_xd + FWHT-128 + INT8` in-epilogue (`-25–40 ms/chunk`, `-48–80 MiB` scratch).
6. **A6 — GDN Neumann Fusion, `k8v4` Verify & LeapQuant INT8 GDN State:**
   - Fusing `16×16` WY inverse $T=(I+A)^{-1} = (I-A)(I+A^2)(I+A^4)(I+A^8)$ via 3 WMMA products inside `scan_h16` eliminates `prep_h16` and `180 MB/chunk` `tp` round-trips; enabling `k8v4` (`KV_MODE=3`) in `launch_verify_union_attn` cuts KV RAM/BW `-25%` *(Phase-2)*.
   - **2026 Linear-Attention Result:** `arXiv:2609.04098` & **LeapQuant** (`arXiv:2609.38166`) prove GDN's delta-rule overwrite washes out state quantization noise over 32K–64K contexts; per-row INT8 GDN state (`130 B` vs `256 B` BF16) halves GDN BW (`60 → 30.5 MiB/step`), RAM (`32.8 → 16.8 MiB/slot`), and snapshot size.
7. **A7 — Single Persistent Work-Stealing MoE (`N=1..16`) + Parameterized AQL Verify Graph:**
   - Replaces per-(codec, bucket) launch loops with a single 12-CU persistent workqueue (**FlashMoE** `arXiv:2506.04667` / **Mirage MPK** `arXiv:2512.18949`) + parameterized AQL verify graph (`kfd_graph.cpp`).
8. **A8 — HC BF16, `global_load_lds` & Unused KFD SDMA Engine:**
   - Emit prefill HC `I.y`/`I.x` in BF16 (`-1.2 GB/chunk`), use `@llvm.amdgcn.global.load.lds` for 16B-aligned `x1` B-tiles (`-8..16` VGPRs), and offload async PLE/snapshot/embed copies onto `gfx1103`'s unused KFD SDMA engine (`1 SDMA engine / 6 queues`, `KFD_AQL_DESIGN.md:95`) to avoid CU contention with `kfd_blit_memcpy`.
9. **A9 — `B=2 + MTP`, `<32 KiB LDS` GQA-Packed QSA & Token Recycling:**
   - `QsaAttnEngine` (`GqaWmmaSplitKv`, `<32 KiB LDS`, `<=128 VGPR`) saturates all 12 CUs across `N=2..2048` *(Phase-2)*; `B=2 + MTP` (`N_slot=3, N_tot=6`) and ACL 2025 **Token Recycling** (zero-MTP fallback) remain clean follow-ups.

*(For clean-break custom checkpoints beyond Strata `S_K`, see [CUSTOM_QUANT_DESIGN.md](CUSTOM_QUANT_DESIGN.md).)*

---

## Appendix: Verification & Profiling Checklist

To keep test complexity lean (`AGENTS.md`) while guaranteeing zero regressions across future proposals:

1. **Unit & Memory Gate (`< 1 s`, zero 15 GB load):**
   ```bash
   ctest --test-dir /workspace/build/engine --output-on-failure
   Q4_TRAP_HOST_ALLOC=1 /workspace/build/engine/qwen4-engine --mtp-q4-selftest
   ```
2. **Tree Parity, State Integrity & Zero-Alloc Pool Accounting Gate:**
   ```bash
   Q4_TRAP_HOST_ALLOC=1 /workspace/build/engine/qwen4-engine --model /path/to/Compact-v3.strata --ple-gguf /path/to/PLE-Q4.gguf --tree-selftest
   Q4_TRAP_HOST_ALLOC=1 python3 /workspace/engine/tests/harness_roundtrip_test.py --snap-dir /tmp
   ```
   *Pass criteria:* `untracked_allocs=0 host_untracked_allocs=0`, `vision_mib=0`, `--tree-selftest` `0.000000` diff (fast & `STRATA_HALO_Q4_EXACT=1`), `32/32` KV+GDN bit-identical, `16/16` CoW fork/reset/truncate bit-identical, `8/8` reverse-load bit-identical.
3. **E2E Throughput, Greedy Parity & Per-Process RAM Gate:**
   ```bash
   python3 /workspace/bench/e2e/bench_qwen4.py --help
   ```
   *Pass criteria:* `smaps_rollup` + `fdinfo` DRM true total matches [BENCHMARK.md](BENCHMARK.md), `untracked_allocs=0 host_untracked_allocs=0`, and `--bench-window 2,4,6,8,12,16` stays cliff-free.
4. **Accuracy Gate (for prefill kernel or quant changes):**
   - Run `tf_jobs.jsonl` teacher-forced check: `avg_nll <= 3.76`, `mean_kl <= 0.25`, `any_nan=False`.
5. **Reusable Literature Notes:** Concise summary of OSS/paper references saved in `refs/perf_literature_notes.md`.
