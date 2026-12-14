# Engine Performance, Memory-Reduction & Simplification Research Plan (`radeon-slop-engine`)

**Target Platform:** ThinkPad P14s AMD Gen 5 — Ryzen 7 PRO 8840HS + Radeon 780M (`gfx1103` RDNA3, 12 CUs / 6 WGPs, Wave32, 64 KiB LDS/CU, 2 MiB L2, 80.0 GB/s DDR5-5600 UMA, 40 W PPT, 16.09 TFLOPS FP16 / 15.58 TOPS INT8 WMMA, 6.92 TOPS INT8 `v_dot4`, 27.05 GiB OS RAM, 24 GiB `StaticPool`).  
**Target Model:** `Qwen4-35B-A3B-Compact-v3.strata` (14.21 GiB file / 13.57 GiB GPU weights) + `PLE-Q4.gguf` (11.52 GB IQ4_NL, `--ple-io direct`) + `MTP.strata` (358 MiB) + `--embed-io disk` (4096-row LRU).  
**Audited Revision:** `HEAD 923b452` (Phase 5b prefill + pre-KFD baseline instrumentation); synchronized with [baseline_pre_kfd/BASELINE_REPORT.md](file:///workspace/bench/e2e/results/baseline_pre_kfd/BASELINE_REPORT.md).

---

## Executive Summary & Master Prioritized Roadmap

The engine already runs plain `B=1` decode at **86% of DDR5-5600 SOL** (`22.9–23.3 tok/s` vs `27.1 tok/s` SOL) and 4K prefill at the **40 W PPT thermal/power ceiling** (`785–794 tok/s`, `20.3 tok/J`). However, deep code, binary, and `.strata` manifest auditing reveals **four high-leverage engineering wins** that require zero architectural compromise:

1. **Zero-Perf-Loss RAM Reduction (`-0.70 GiB` plain / `-1.33 GiB` MTP inside `StaticPool`; `-1.75 GiB` combined with direct `/dev/kfd`):**
   - Plain `StaticPool` holds `1,009 MiB` of non-weight/non-KV/non-GDN overhead; MTP adds another `+619 MiB` of scratch+KV (allocating 31 buffers at `M=1024` even though `mtp_prompt_tail_limit` defaults to `64`!) plus `101.5 MiB` of naive 32K `emb_dev`+`head_q4`.
   - Enabling existing intra-module aliasing, capping `attn_batch` (`256 → 32`), shrinking MTP `I.M` (`1024 → 64`), removing dead Stream-2/`x2` workspaces, making verify buffers opt-in, and unifying the single-stream transient arena cuts `StaticPool` usage from **`15,146 → ~14,440 MiB` (plain)** and **`16,026 → ~14,695 MiB` (MTP)** — opening **~19.5–21.0 GiB** of raw weight headroom inside 24 GiB for a custom ~4.3–4.6 bpw checkpoint.
2. **B=1 Speculative Decode (`34–36 tok/s → ~45–52 tok/s` general, `60 → ~70 tok/s` code edits):**
   - Compact-v3 already ships a frequency-sorted Section 2 `dfly_screen_head_s4k` (16K rows = **16.75 MiB** vs 36.0 MiB naive 32K Q4) and `ple_hot_seed` (262K Q8_0 rows = 35 MiB), both gated OFF. **Critical bug found:** turning on `dfly_screen_head_s4k` today silently corrupts MTP embeddings to token 0 for any ID `>= 32768` (`q4_mtp.cu:1116,1278`). Fixing `I.emb_dev` to be frequency-sorted unlocks both **2.15× faster draft head** and higher acceptance on code/symbols while saving **52 MiB**.
   - Enabling `win_ple_split` for **sampled** decode (`!I.win_sample`), pooling `SpecGpuSamplerWs` inside `StaticPool` (eliminating 5–16 MiB D2H logits copy per round), replacing linear fixed `K` with **AdaEDL/SVIP entropy stopping + SAM-Decoding/MTP grafting**, and fixing the **`N=7..8` HC/MoE kernel regression** pushes general speculative throughput past 45 tok/s without blowing the 80 GB/s MoE coupon-collector budget.
3. **B=2 Parallel Decode (`36.76 tok/s` on HEAD `923b452` [up from `30.74 tok/s` in Phase 5a] → `~42–44 tok/s` plain = `89–93% SOL`, `60–75+ tok/s` with spec):**
   - **Direct Answer to the B=2 Compilation / Direct-AQL Question:** The "obvious compilation thing" for `B=2` is **graph/command-buffer compilation (`hipGraphBeginCapture` / `hipGraphInstantiate`)**, which `B=2` currently skips (`!I.batch` at `q4_engine.cu:1329`) due to host-by-value `pos_of` arguments in `attn_decode_batch_slots` and `gdn_run_batch` (all `N=2` C++/HIP kernel templates are *already* compiled and invoked).
   - **Under Direct `/dev/kfd` HSA AQL Packet-Ring Replay:** `hipGraph` compilation becomes **obsolete** — an AQL Dispatch Template Ring replays `B=2` for *any* `(slots_of, pos_of)` via ~200 ns in-place scalar `kernarg` patching + 1 doorbell (~10 µs vs 3.5–5.0 ms eager HIP dispatch), with zero graph explosion and zero driver metadata RAM. **However, all algorithmic/kernel fixes remain 100% applicable under AQL**: grouped Q8 MoE deduplication (`eff_grp_min=2`), `ple_split` NVMe overlap, hoisting `ensure_slot_writable_range`, fusing/prefix-sharing `attn_decode_batch_slots`, and routing `B=1` tail steps to the 1-slot path (`~5–7 ms/step` saved independent of HIP vs AQL).
4. **Prefill (`785–794 tok/s` @ 40 W PPT → `~870–930 tok/s` on Compact-v3; `1,000+ tok/s` via custom quant format) & Codebase/Build Simplification:**
   - At 40 W PPT, **speed = energy efficiency (`tok/J`)**. Cutting redundant DRAM traffic in HC (`187 ms/chunk`, currently moving **~7.8–8.8 GB/chunk**!), raising QSA FlashAttention occupancy (`lds=52,240 B` → `<=32 KiB`, doubling blocks/CU from `1 → 2`), and fusing MoE/GDN passes lowers DDR5 PHY watts so SCLK boosts back from `2091 → ~2220 MHz`.
   - **~70% kernel stub pruning** (`~1,350 → ~350` stubs, `.hip_fatbin` `3.09 MB → ~1.0 MB`), deleting 4 still-present dead CUDA/legacy files (`~2,620 LOC`), and consolidating **5 scattered env-switch systems (`133` `getenv()` calls)** into a single immutable `Q4RuntimeConfig` slashes clean build time **~2.5–3×** and dramatically simplifies AOT `.hsaco` loading for direct `/dev/kfd`.

### Master Priority Table (Ranked by ROI)

| Rank | ID | Proposal | Area | RAM Win | Perf Win | LOC / Build Win | Risk | Effort | AQL Synergy |
| :---: | :---: | :--- | :---: | ---: | :--- | :--- | :---: | :---: | :---: |
| **1** | **R1** | Cap MTP `I.M=64` + `attn_batch=32` (engine & MTP) | RAM | **-670 MiB** (MTP)<br>**-117 MiB** (plain) | 0% (zero loss) | ~40 LOC | Very Low | S | Identical |
| **2** | **R2** | Enable `scratch_alias` default + opt-in verify bufs + drop dead `s2`/`x2` + shrink `ple_gvn` | RAM | **-265 MiB** (plain/par2)<br>**-226 MiB** (MTP) | 0% (zero loss) | -150 LOC | Low | S | Identical |
| **3** | **B1** | Enable grouped Q8 MoE dedup (`eff_grp_min=2`) + `B=1` tail routing + hoist `ensure_slot_writable_range` | B=2 | 0 | **+2.5–4.5 tok/s** agg (`B=2`) | ~40 LOC | Very Low | S | **100% needed** |
| **4** | **S1** | Fix `I.emb_dev` freq-sorting bug + enable Sec2 `dfly_screen_head_s4k` (16K) | Spec | **-52 MiB** (MTP) | **+3–6 tok/s** (`K=2..5`), higher code/CJK $\alpha$ | ~120 LOC | Low | M | Identical |
| **5** | **S2** | Enable `win_ple_split` for sampled verify + GPU IQ4_NL dequant + pool `SpecGpuSamplerWs` | Spec | +0.5 MiB pooled (0 untracked) | **+2–5 tok/s** sampled (`T>0`); -100% logits D2H | ~150 LOC | Low | M | Identical |
| **6** | **R3** | Cross-module single-stream transient arena unification (Engine + Mixers + MTP) | RAM | **-320 MiB** (plain)<br>**-380 MiB** (MTP) | 0% (zero loss) | Clean ownership | Med | M | Identical |
| **7** | **B2** | Direct AQL Template Ring w/ in-place kernarg patch (replaces `hipGraph` for `B=1,2,win`) | B=2 / RAM | **-400–450 MiB** (ROCm/XDNA/BOs) | **+3–4 tok/s** (`B=2`), **+0.5–1 tok/s** (`B=1`) | Eliminates `hipGraph` | Med | L (`@research-kfd`) | **Core AQL win** |
| **8** | **C1** | Prune dead CUDA/legacy files & obsolete kernel template families (`~1,350 → ~350` stubs) | Cleanup | **-2 MiB** binary / faster load | 0% (faster cold startup) | **-4,000+ LOC**, **2.5–3× build**, `.hip_fatbin` -67% | Low | M | **Huge AOT `.hsaco` win** |
| **9** | **S3** | Adaptive entropy stopping (AdaEDL/SVIP) + SAM/MTP hybrid grafting + fix `N=7..8` cliff | Spec | 0 | **+4–8 tok/s** general (`~44–50 tok/s`) | ~250 LOC | Low–Med | M | Identical |
| **10** | **B3** | Fuse `attn_decode_batch_slots` + shared-prefix KV reuse (`SLOT_FORK`) + `B=2` `ple_split` | B=2 | 0 | **+2–3 tok/s** short ctx, **+5–8 tok/s** long shared ctx | ~300 LOC | Med | M | **100% needed** |
| **11** | **P1** | Prefill HC DRAM cut: skip unneeded `I.x` write, BF16 `I.y`, tile P2 `rot_i8` in L2 | Prefill | -16 MiB | **+35–55 tok/s** (`790 → ~835 tok/s`), **+1.2 tok/J** | ~180 LOC | Med | M | Identical |
| **12** | **P2** | Prefill QSA FA Wave32 LDS cut (`52 KiB → <=32 KiB`, 2 CTAs/CU) + MoE `W_dn` epilogue fusion | Prefill | 0 | **+35–60 tok/s** (`~835 → ~890 tok/s`), **+1.5 tok/J** | ~250 LOC | Med–High | L | Identical |
| **13** | **C2** | Consolidate 5 env-switch systems (`133` `getenv()`) into single `Q4RuntimeConfig` | Cleanup | 0 | 0% | -600 LOC, zero hidden flags | Low | M | Simplifies KFD backend |
| **14** | **B4** | `B=2` + Speculative Decode (SGLang EMA-controlled `K=2` or Lookup/SAM) | B=2 | +39 MiB (slot 1 verify) | **+20–35 tok/s agg** (`~42 → 62–75 tok/s agg`) | ~400 LOC | Med–High | L | Easy w/ AQL ring |
| **15** | **P3** | Custom checkpoint quant format (`S4_K`/`S6_K` 256-group or MXFP4/Q8_0) for 18–21 GiB budget | Model/Prefill | Fits 24 GiB w/ R1–R3 | **1,000+ tok/s prefill** (eliminates 64-group ALU tax) | Model quant tool | Med | L | Same kernels |

---

## 0. Ground-Truth Baseline & `.strata` Format Inventory

### 0.1 Fresh Pre-KFD Baseline (`HEAD 923b452`, `--kv int8 --chunk 1024 --ple-io direct`)

| Mode / Workload | Idle Phase 5b (`f53fe40`) | Pre-KFD Baseline (`923b452`)* | Roofline SOL | % SOL | `StaticPool` Used | True OS Total (`PSS + Swap + procDRM`) |
| :--- | :---: | :---: | :---: | :---: | ---: | ---: |
| **Plain `B=1` decode** (`short_code`/`code_edit`) | **22.95–23.31 tok/s** (43.0 ms) | 21.87–22.31 tok/s | 27.1 tok/s (36.9 ms) | **86%** | 15,146 MiB (20K) | **15,679 MiB (15.31 GiB)** |
| **MTP `K=2,l=4` decode** (6-case mean / `code_edit`) | **36.08 / 59.88 tok/s** | 34.49 / 53.76 tok/s | ~55–65 tok/s (K=2..5) | — | 16,026 MiB (8K) | **16,621 MiB (16.23 GiB)** |
| **MTP `K=5,l=4,c=0.35`** (3-prompt mean) | **43.36 tok/s** (peak) | — | — | — | 16,026 MiB (8K) | ~16.23 GiB |
| **Parallel `B=2` decode** (`2×8K`, `spec=off`) | 30.74 tok/s *(Phase 5a `95e1383`)* | **36.76 tok/s** (54.4 ms/step) | 47.1 tok/s (42.5 ms) | **78%** *(was 65%)* | 15,125 MiB (2×8K) | **15,678 MiB (15.31 GiB)** |
| **Prefill 4K** (`prefill_4k`, 1024-tok chunks) | **784.9 tok/s** (794 eng, 39.0 W) | 768.1–784.5 tok/s | **40 W PPT cap** | **98% PPT** | 15,146 MiB | **15.31 GiB** |
| **Prefill 16K** (`prefill_16k`) | **706.1 tok/s** (23.2 s TTFT) | 694.0 tok/s | 40 W PPT cap | 97% PPT | 15,146 MiB | **15.31 GiB** |

*\*Note: `923b452` baseline in [BASELINE_REPORT.md](file:///workspace/bench/e2e/results/baseline_pre_kfd/BASELINE_REPORT.md) was captured while concurrent `cargo build` (`loadavg ~3.2`) shared the 40 W PPT budget, costing ~2–3% on idle decode; `parallel2` still jumped from `30.74 → 36.76 tok/s` due to `7da1e27` kernel upgrades (`fa_h2` packed FP16, zero-spill dense/HC) + zero `B=1` tail steps.*

### 0.2 Direct `.strata` Binary Manifest Audit

Inspecting the actual binary sections (`StrataSectionEntry`, [strata_reader.hpp:32-40](file:///workspace/engine/include/strata/io/strata_reader.hpp#L32-L40)) of both model files establishes exact ground truth for quantization codecs and Section 2 preknowing tensors:

| File | Section 0 (Manifest) | Section 1 (Trunk) | Section 2 (Preknowing) | Section 3 (Index) | Section 4 (Experts) | Actual Codec Distribution |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`Compact-v3.strata`** | 0.02 MiB | 2,785.95 MiB (894 tensors: dense `S8_K`, routers/GDN `a,b` `BF16`, norms/conv `F32`; `embed_tokens` disk-offloaded → 2,289.6 MiB resident) | **161.22 MiB (9 tensors)** — see below | 0.31 MiB (10,240 experts, avg `1.134 MiB`) | 11,608.00 MiB (`11.34 GiB`) | **`W_gu`**: `{C3: 3424, C4: 1472, C7: 5344}`<br>**`W_dn`**: `{C3: 5824, C4: 2176, C5: 704, C7: 1536}`<br>*(ZERO code 1, 2, 6, 8 in Compact-v3; keep 1..8 decoder paths ONLY for custom checkpoint readiness, prune unused prefill fallback families!)* |
| **`MTP.strata`** | 0.005 MiB | 101.77 MiB (29 BF16/F32 tensors → 54.1 MiB Q8 on load) | 0 | 0.008 MiB (256 experts, avg `1.000 MiB`) | 256.00 MiB (`254 MiB` Q8) | **`W_gu`**: `{C3: 48, C7: 208}`<br>**`W_dn`**: `{C3: 256}` |

**Section 2 Preknowing Assets Already Bundled Inside `Compact-v3.strata` (Currently UNUSED by Default!):**
- `top64k_screen_ids_i32` (`256 KiB`, 65,536 frequency-ranked token IDs)
- `dfly_screen_head_s4k` (`67.0 MiB` total for 65,536 rows of `S4_K` [1,072 B/row]: **16.75 MiB** for top-16K, **33.50 MiB** for top-32K!)
- `ple_hot_seed_ids_u32` (`1.00 MiB`, 262,144 hot PLE row IDs) + `ple_hot_seed_q8_0` (`34.0 MiB` Q8_0 pre-quantized PLE rows)
- Plus unused lookahead/prefetch hint tables (`~59 MiB` on disk, never loaded into RAM).

---

## Area 1: RAM Reduction (Zero Performance Loss)

### 1.1 Exact Memory Anatomy (`Plain` vs `MTP` vs `Parallel-2`)

From `smaps_rollup` + `fdinfo` DRM + `StaticPool` audit ([BASELINE_REPORT.md §4](file:///workspace/bench/e2e/results/baseline_pre_kfd/BASELINE_REPORT.md#L75-L124)), essential resident data for `plain` (20K ctx) is **only `14,136.7 MiB` (`13.81 GiB`)**:
- Model weights (`WeightsNonCoherent`): `13,897.6 MiB` (`2,289.6` trunk + `11,608.0` experts)
- Paged INT8 KV arena (`KvPages`, 20K ctx = 320 pages): `206.3 MiB` (`82.5 MiB` at 8K ctx)
- Persistent GDN recurrent + conv1d state (`30L × 1 slot`): **`32.8 MiB`** (only `+32.8 MiB` per extra parallel slot!)

Everything else is **`1,518.1 MiB` (`1.48 GiB`)** of overhead in `plain` and **`2,566 MiB` (`2.51 GiB`)** in `mtp_spec2` (`1,009 MiB` inside `StaticPool` for `plain`, **`+1,029 MiB` inside `StaticPool` for MTP**, and **`508.7 MiB` outside `StaticPool`** from ROCm/HSA/LLVM/XDNA/host staging).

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
  - [q4_mtp.cu:1051-1068](file:///workspace/engine/src/q4lite/q4_mtp.cu#L1051-L1068): `I.M = std::max(eo.max_tokens, 16);` allocates 31 `M`-sized activation vectors (`399.54 MiB` at `M=1024`), `attn_scratch_bytes(I.as, 1024, max_ctx)` (`196.44 MiB`), and `grouped_alloc(1024*8, 256, ...)` (`12.95 MiB`) = **`608.9 MiB`**, even though `mtp_prompt_tail_limit()` ([q4_mtp.cu:71-78, 1786, 1803-1819](file:///workspace/engine/src/q4lite/q4_mtp.cu#L71-L78)) defaults to **`64`** and decode only ever passes `n <= 16`!
  - [q4_attn.cu:2176-2185](file:///workspace/engine/src/q4lite/q4_attn.cu#L2176-L2185): `attn_scratch_bytes` computes `attn_batch_of(1024) = 256` and allocates `256 × qsa_decode_attn_scratch_floats(2051) = 133.09 MiB` of split-K partials in **both** `Q4Mixers` (`GdnSlots`) and `Q4Mtp` (`Scratch`)! Yet prefill (`N >= 16`) executes zero-scratch `k_q4_prefill_fa_wmma` ([q4_attn.cu:2447-2505](file:///workspace/engine/src/q4lite/q4_attn.cu#L2447-L2505)); `attn_scratch` is ONLY used by `N=1` decode, `N <= 16` verify (`launch_verify_union_attn` needs only `<= 8 MiB`), `B <= 16` parallel decode, or rare fallback loops (`t0 += sc.attn_batch`).
- **Math:**
  - Setting `I.M = std::min(std::max(eo.max_tokens, 16), 64)` (and chunking `mtp_feed` in 64-tok slices if a user overrides `STRATA_Q4_MTP_PROMPT_TAIL=0`) shrinks MTP activation vectors `399.54 → 24.97 MiB` (`-374.6 MiB`) and MTP `GroupWork` `12.95 → 0.90 MiB` (`-12.1 MiB`).
  - Capping `attn_batch_of(N)` to `std::min(N, std::max(32, slots))` (or `16` for MTP) shrinks `attn_scr` from `133.09 → 16.64 MiB` (`-116.5 MiB` in `Q4Mixers`, and `-178.4 MiB` in `Q4Mtp` combined with `M=64`!).
  - **Total R1 win:** **`-116.5 MiB` (Plain & Parallel-2)**, **`-681.5 MiB` (MTP)** — **literally 0% perf change**.
- **Risk:** Very low (check `STRATA_QSA_PREFILL_FA=0` fallback still loops `t0 += 32` cleanly — already handled by the `for (t0 = 0; t0 < N; t0 += sc.attn_batch)` loop at [q4_attn.cu:2507](file:///workspace/engine/src/q4lite/q4_attn.cu#L2507)!).
- **Verification:** `ctest`, `harness_roundtrip_test.py`, `bench_qwen4.py --cases plain,mtp_spec2` comparing `MEM_STATS` (`gdn_mib`, `scratch_mib`) and `greedy_exact=true`.

#### Proposal R2: Enable Default Intra-Module Aliasing + Drop Dead `s2`/`x2` + Opt-In Verify Buffers + Shrink `ple_gvn` — **Saves `265 MiB` (Plain/Par2) / `226 MiB` (MTP)**
- **Exact Locations & Exact Savings:**
  1. **Turn `arch::scratch_alias_on()` ON by default** ([q4_arch_switches.hpp:123](file:///workspace/engine/src/q4lite/q4_arch_switches.hpp#L123)): Both aliasing unions are *already implemented*:
     - [q4_engine.cu:367-406](file:///workspace/engine/src/q4lite/q4_engine.cu#L367-L406): Aliases `ple_embr..ple_gv` (`144.0 MiB`) with `gu+act+ye` (`112.0 MiB`) → **`-112.0 MiB`**.
     - [q4_mixers_fn.cu:88-149](file:///workspace/engine/src/q4lite/q4_mixers_fn.cu#L88-L149): Aliases GDN projections+scratch (`130.5 MiB`) with QSA projections+scratch (`71 + 83 = 154 MiB` post-R1) → **`-130.5 MiB`** (verified disjoint: `pj_r_` sits at offset `16,448*M*4`, past `pj_o_` end `13,952*M*4`, and `asc` is dead before `fwht128(pj_o_, pj_r_)`).
     - *(Note: After R1, `q4_mixers_fn.cu:85-91` saves `-130.5 MiB` instead of `-54.5 MiB` because GDN `pj` + `gsc` is fully absorbed inside QSA's union!)*
  2. **Drop unused Stream-2 `DenseWsH[1]` and unused `NS=2` `x2` buffer** ([q4_engine.cu:523](file:///workspace/engine/src/q4lite/q4_engine.cu#L523), [q4_moe.cu:1536,1594-1605](file:///workspace/engine/src/q4lite/q4_moe.cu#L1536)):
     - On `gfx1103`, `halo_one_stream` is ALWAYS true (`two = false` at [q4_engine.cu:921](file:///workspace/engine/src/q4lite/q4_engine.cu#L921)), yet `I.s2` is still created (`:361`), causing `dense_reserve(max_dense_x, 0, I.s2 ? 2 : 1)` to allocate **2 workspaces** (`48.75 MiB` total). And `dense_ws_alloc_locked` allocates `sz_x * 2u` (`x1` + `x2`) even though `halo_ns == 1` (`NS=1` single-slice INT8) never touches `x2`!
     - Reserving 1 stream and `NS=1` only shrinks `moe_dense_ws` from `48.75 → ~8.5 MiB` (**`-40.2 MiB`**), plus removing unused `w.xl` in `GroupWork` when `NS=1` saves another **`-4.0 MiB`**.
  3. **Opt-in Verify Buffers + Remove Dead Tree-Verify / `vb.z` Fields** ([q4_mixers_fn.cu:96-99](file:///workspace/engine/src/q4lite/q4_mixers_fn.cu#L96-L99), [q4_gdn.cu:191-194](file:///workspace/engine/src/q4lite/q4_gdn.cu#L191-L194), [q4_attn.cu:2265-2271](file:///workspace/engine/src/q4lite/q4_attn.cu#L2265-L2271)):
     - `37.62 MiB` GDN verify buffers + `1.42 MiB` QSA verify buffers (`39.04 MiB`) are allocated even without `--mtp`/`--lookup`/`--bench-window`. Making them opt-in (`opt.spec_enabled`) saves **`-39.0 MiB`** on `plain` and `parallel2`.
     - Even *with* MTP active: `vb.z` (`7.5 MiB` across 30 layers) is never written ([q4_gdn.cu:393](file:///workspace/engine/src/q4lite/q4_gdn.cu#L393): *"skips unused vb.z copy"*), and `k_save/v_save/k_win/v_win` (`1.25 MiB`) are for unsupported tree-verify ([q4_gdn.cu:455](file:///workspace/engine/src/q4lite/q4_gdn.cu#L455)) → **`-8.75 MiB`** on MTP.
  4. **Shrink dedicated `ple_gvn` from `M=1024` (`32 MiB`) to `16` rows (`0.5 MiB`)** ([q4_engine.cu:468](file:///workspace/engine/src/q4lite/q4_engine.cu#L468)):
     - During prefill (`N > 16`), `ple_gvn` is consumed immediately inside `f_ple(il==1)` and can live in `scratch_union`; only speculative commit (`N <= 16`) reads `ple_gvn` after layer 1! Saves **`-31.5 MiB`**.
  - *(Avoid double-counting across R2 items: `112.0 + 130.5 + 40.2 + 4.0 + 39.0 + 31.5 =` **`357.2 MiB` plain/par2**, **`326.9 MiB` MTP** on top of R1!)*
- **Risk:** Low. Verify `STRATA_Q4_TWO_STREAM` / `NS=2` exactness flag stays functional if explicitly requested by keeping a size parameter on `dense_reserve`.
- **Verification:** `ctest`, `harness_roundtrip_test.py`, `tf_jobs.jsonl` KL/NLL parity, and `bench_qwen4.py` greedy exactness.

#### Proposal R3: Cross-Module Single-Stream Transient Scratch Unification — **Saves an Additional `~250–320 MiB` (Plain) / `~310–380 MiB` (MTP)**
- **Root Cause:** On single stream `I.s`, `Q4Engine` (`scratch_union` 144 MiB + `hn` 32 + `u` 32 + `rot` 32 + `moe_dense_ws` 8.5 + `GroupWork` 9), `Q4Mixers` transient prefill scratch (`154 MiB` post-R1/R2), and `Q4Mtp` transient scratch (`44 MiB` post-R1) **never overlap in time**:
  - `Q4Engine::init` and `Q4Mixers::init` currently carve separate slabs from `ArenaKind::Scratch` and `ArenaKind::GdnSlots`!
  - Furthermore, under `use_halo_hc_bf16` (default on `gfx1103` prefill), `I.hn` (32 MiB) is reused as `halo_h_bf16` (16 MiB), leaving `I.h` (32 MiB) idle during layers `1..39`, and `I.u` (32 MiB) only uses `2 MiB` (`nz * N * 256 * 4`)!
- **Design:** Allocate **one** `TransientArena` (`~160–176 MiB` at `M=1024`) inside `StaticPool::Scratch`, passed by pointer/size to `Q4Engine`, `Q4Mixers`, `dense_reserve`, `GroupWork` activation scratch, and `Q4Mtp`. Separate `GdnSlots` into **strictly persistent per-slot state** (`32.8 MiB` GDN + `12.9 MiB` @8K / `32.3 MiB` @20K QSA indexer metadata = `45.7 MiB/slot @8K`!).
- **Also Fix `--jobs` / `--profile` `logits_rows` Explosion:** [q4_engine.cu:296](file:///workspace/engine/src/q4lite/q4_engine.cu#L296) defaults `opt.logits_rows = opt.max_tokens = 1024` in non-serve modes, allocating **`970 MiB`** (`1024 × 248320 × 4`) in `I.lg`! Capping `logits_rows = 16` unless `--tf` / `--logits-all` is requested reclaims **`955 MiB`** during profiling/benchmarking.
- **Total Combined RAM Trajectory (StaticPool + Direct `/dev/kfd`):**

| Configuration | Today (`923b452`)<br>Pool / True OS | After R1+R2 (Low Effort)<br>Pool / True OS | After R1+R2+R3+S1 (Full Pool)<br>Pool / True OS | + Direct `/dev/kfd` (`@research-kfd`, ~420 MiB)<br>**Final True OS Footprint** |
| :--- | :---: | :---: | :---: | :---: |
| **Plain (`20K` ctx, `S=1`)** | 15,146 / **15.31 GiB** | 14,672 / **14.85 GiB** (`-474 MiB`) | 14,420 / **14.60 GiB** (`-726 MiB`) | **~14.19 GiB** (`-1.12 GiB` total; only ~380 MiB over raw weights+KV+GDN!) |
| **MTP (`8K` ctx, `S=1`)** | 16,026 / **16.23 GiB** | 15,018 / **15.25 GiB** (`-1,008 MiB`) | 14,695 / **14.93 GiB** (`-1,331 MiB`) | **~14.52 GiB** (`-1.71 GiB` total!) |
| **Parallel-2 (`2×8K`, `S=2`)** | 15,125 / **15.31 GiB** | 14,651 / **14.85 GiB** (`-474 MiB`) | 14,400 / **14.60 GiB** (`-725 MiB`) | **~14.19 GiB** (`-1.12 GiB` total; each extra 8K slot adds only **+128 MiB** total incl. KV!) |

- **Custom ~4.3–4.6 bpw Checkpoint Headroom (24 GiB `StaticPool`, 27.05 GiB OS RAM):** With `~400 MiB` non-weight overhead + `165 MiB` KV (16K ctx) + `350 MiB` MTP weights = `~0.92 GiB`, a **20.5–21.5 GiB custom model checkpoint** (`~4.6–4.8 bpw` average on the 35B MoE!) fits comfortably inside the 24 GiB budget with **~4.5 GiB** left for Linux + compositor + desktop apps (zero swap!).

---

## Area 2: B=1 Speculative Decode

### 2.1 DDR5-5600 MoE Roofline & Coupon-Collector Math

On a **dense** LLM, verifying $N = K+1$ tokens costs nearly the same memory bandwidth as $N=1$ (weights read once). On a **256-expert top-8 MoE** on an **80.0 GB/s DDR5-5600 UMA**, each added draft token activates additional unique experts via the coupon-collector process:

$$E[U(N)] = \sum_{e=1}^{256} \left(1 - (1 - p_e)^N\right) \quad \Big(\text{uniform upper bound: } 256\big(1 - (248/256)^N\big)\Big)$$

With Zipf-skewed routing on real code/text (empirical overlap ~15–25% higher than uniform):

| Verify Window $N$ ($K=N-1$) | Uniform $E[U(N)]$ | Realistic Zipf $U(N)$ | Trunk + Experts DRAM (GB) | SOL Time @ 80 GB/s | Measured `--bench-window` (ms) | Efficiency vs SOL | Marginal Cost $\Delta t$ (ms/tok) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $N=1$ ($K=0$) | 8.0 | 8.0 | 2.86 GB | 35.8 ms | **43.03 ms** | **83%** | — |
| $N=2$ ($K=1$) | 15.8 | 13.8 | 3.14 GB | 39.2 ms | **51.96 ms** | 75% | +8.9 ms |
| $N=3$ ($K=2$) | 23.3 | 19.5 | 3.41 GB | 42.6 ms | **58.41 ms** | 73% | +6.5 ms |
| $N=4$ ($K=3$) | 30.5 | 24.8 | 3.66 GB | 45.8 ms | **64.12 ms** | 71% | +5.7 ms |
| $N=5$ ($K=4$) | 37.6 | 29.8 | 3.90 GB | 48.8 ms | **71.00 ms** | 69% | +6.9 ms |
| $N=6$ ($K=5$) | 44.4 | 34.5 | 4.13 GB | 51.6 ms | **79.07 ms** | 65% | +8.1 ms |
| **$N=8$ ($K=7$)** | 57.4 | 43.2 | 4.54 GB | 56.8 ms | **119.84 ms (CLIFF!)** | **47%** | **+20.4 ms/tok!** |

**Key Roofline Law for 80 GB/s MoE Speculation:**  
Expected throughput for draft length $K$ with per-step acceptance $\alpha$ and MTP draft time $t_d \approx 2.1\text{ ms/tok}$ (current 32K head) is:

$$\text{TPS}(K) = \frac{1 + \sum_{j=1}^{K} \alpha^j}{K \cdot t_d + T_{\text{verify}}(K+1) + t_{\text{ple}} + t_{\text{sample}}}$$

Because $T_{\text{verify}}(N)$ grows by **`+6–8 ms` per extra token** (unlike dense GPUs where $\Delta T \approx 0.2\text{ ms}$), **wide static trees ($N \ge 12$) lose badly** unless effective acceptance $\alpha \ge 0.85$! Winning on an 80 GB/s MoE APU requires:
1. **Slashing $t_d$, $t_{\text{ple}}$, $t_{\text{sample}}$, and fixing the $N=7..8$ verify cliff**, AND
2. **Only paying verify DRAM for tokens with high expected acceptance** (dynamic stopping + suffix/MTP grafting).

### 2.2 Proposal S1: Section 2 Frequency-Sorted `dfly_screen_head_s4k` + Critical `I.emb_dev` Bug Fix

- **Current State:**
  - `Compact-v3.strata` Section 2 contains `dfly_screen_head_s4k` (frequency-sorted by `top64k_screen_ids_i32`), already supported by `Q4Mtp::load_screen()` ([q4_mtp.cu:1455-1500](file:///workspace/engine/src/q4lite/q4_mtp.cu#L1455-L1500)) and `gemv_skf_q8_halo` (`S4_K` Q8_1 `v_dot4`), but **disabled by default** ([q4_main.cpp:519-526](file:///workspace/engine/src/q4lite/q4_main.cpp#L519-L526): `auto_screen = false`, `STRATA_HALO_Q4_SCREEN = false`).
  - Default instead builds `head_q4(32768)` = **`36.0 MiB`** covering only naive token IDs `0..32767` — completely blind to high-ID code/JSON/CJK/Unicode tokens (Qwen4 vocab = 248,320!).
- **CRITICAL BUG DISCOVERED ([q4_mtp.cu:1116,1278](file:///workspace/engine/src/q4lite/q4_mtp.cu#L1116)):**
  - Under `--embed-io disk` (the default!), `Q4Mtp::init` loads `I.emb_dev` (`65.5 MiB` S8_K) with **naive sequential IDs `0..32767`** and launches `clamp_ids_kernel` clamping every token ID `>= 32768` to **token ID `0`**!
  - If you simply enable `--mtp-screen` (`top64k_screen_ids_i32`), `dfly_screen_head_s4k` maps compact screen indices `0..16383` back to true vocabulary IDs up to `248,319`, and on the next draft step `clamp_ids_kernel` **silently corrupts any high-ID token's MTP embedding to token `0`**!
- **Exact Fix & Roofline Win:**
  1. When `top64k_screen_ids_i32` is present in Section 2, load `I.emb_dev` with the **top-$V_s$ frequency-sorted token embeddings** (`V_s = 16384` → `32.8 MiB` vs `65.5 MiB` = **`-32.7 MiB`**, or `V_s = 32768` → `65.5 MiB`), plus a tiny `248,320 × uint16_t` (`485 KiB`) direct device LUT `d_vocab_to_screen[tok_id]` (0xFFFF on miss → fallback to host LRU row upload or 1-row `d_embrows` copy).
  2. Default to `V_s = 16384` (configurable via `--mtp-vocab`) on `dfly_screen_head_s4k`: **`16.75 MiB`** vs `36.0 MiB` (**`-19.25 MiB`** RAM, **2.15× less DRAM per draft step**: `16.75 MiB / 70 GB/s = 0.24 ms` vs `0.51 ms` → saves `~0.27 ms/draft step` = **`1.35 ms/round` at K=5**), while capturing ~97–98% of code+English token mass including high-ID code/symbols (lifting $\alpha$ by `+0.03–0.06` on code/non-ASCII workloads!).
  3. **Combined S1 Gain:** **`-52 MiB` RAM** + **`+3–6 tok/s`** at `K=2..5` (zero accuracy risk — lossless target verification).
- **Verification:** `--mtp-q4-selftest` + unit test checking high-ID tokens (`> 65536`) round-trip through `d_vocab_to_screen` identically to full `embed_tokens` + `bench_qwen4.py --cases mtp_spec2` verifying `greedy_exact=true` and higher `avg_accepted`.

### 2.3 Proposal S2: Complete `ple_split` NVMe Overlap for Sampled Verify + GPU IQ4_NL Dequant + Pooled GPU Spec Sampler + Hybrid `ple_hot_seed`

- **Three Concrete Gaps Found in Current Verify Path:**
  1. **Sampled decode (`temp > 0`) disables `win_ple_split` ([q4_engine.cu:1139](file:///workspace/engine/src/q4lite/q4_engine.cu#L1139)):**
     - `STRATA_Q4_PLE_BATCH_BUILD=1` is ON ([CMakeLists.txt:77](file:///workspace/engine/CMakeLists.txt#L77)), so greedy verify hides $N \times 16$ NVMe `O_DIRECT` reads behind Layer 0 (~2.5 ms).
     - Real interactive chat uses sampling (`I.win_sample == true`), which hits `!I.win_sample` and **blocks synchronously** on `N*16` random 4 KiB NVMe reads (`~1.0–2.5 ms/round`) before launching Layer 0!
     - **Fix:** Add `gwinS_pre[N]` / `gwinS_post[N]` (or, under Direct AQL, simply split the AQL dispatch template at `ple_layer == 1` — zero extra graphs!).
  2. **Serial main-thread CPU IQ4_NL dequant ([q4_engine.cu:1288-1290](file:///workspace/engine/src/q4lite/q4_engine.cu#L1288-L1290)):**
     - `collect_win_ple()` runs `iq4nl_dequant_row()` serially on the CPU for `N*16` rows (`N=6`: 96 rows), then H2D copies `96 × 128 × 4 = 49 KiB` floats.
     - **Fix:** H2D copy raw IQ4_NL (`N * 16 * 70 B = 6.7 KiB`, **7.3× smaller!**) and fuse IQ4_NL lookup-table dequant directly into a 1-microsecond GPU kernel (or the start of `f_ple`)! Eliminates CPU dequant serialization completely.
  3. **`STRATA_Q4_SPEC_GPU` disabled under `StaticPool` ([q4_mtp.cu:1874-1875](file:///workspace/engine/src/q4lite/q4_mtp.cu#L1874-L1875), [q4_spec_sample_gpu.cuh:37-48](file:///workspace/engine/src/q4lite/q4_spec_sample_gpu.cuh#L37-L48)):**
     - `SpecGpuSamplerWs::ensure()` calls raw `cudaMalloc`, so it is gated OFF whenever `global_pool().sealed()` is true! Every sampled verify round therefore copies **`N × 248,320 × 4 = 3–6 MiB` of FP32 logits D2H** and runs CPU softmax/rejection sampling (`~1.5–3.0 ms/round`).
     - **Fix:** Pre-allocate `SpecGpuSamplerWs` (~512 KiB) inside `StaticPool::Scratch` during `Q4Mtp::init` and enable `STRATA_Q4_SPEC_GPU=1` by default.
  4. **Hybrid `ple_hot_seed` + `ple_split` ([q4_model.cu:594-672](file:///workspace/engine/src/q4lite/q4_model.cu#L594-L672), [q4_engine.cu:1135,1139](file:///workspace/engine/src/q4lite/q4_engine.cu#L1135)):**
     - Section 2's `ple_hot_seed_q8_0` (`35 MiB`, 262,144 hot rows) is gated OFF (`STRATA_HALO_Q4_PLE_SEED=false`), and enabling it currently disables `ple_split` (`!(I.halo == 2 && m_->ple_seed_rows > 0)`), hurting tail latency on misses!
     - **Fix:** Allow `ple_split` to issue async NVMe reads *only for the miss subset* while `k_halo_ple_seed_dequant` resolves hits on GPU (typically 60–80% hit rate on English/code!). Note: weigh the `35 MiB` RAM cost against custom checkpoint budget (keep toggleable; high value on Compact-v3 where RAM is plentiful!).
- **Combined S2 Gain:** **`+2–5 tok/s`** on sampled (`T > 0`) interactive chat; ~`+0.5–1.0 tok/s` on greedy verify; `untracked_allocs=0`.

### 2.4 Exact Root Cause of the `N=7..8` Verify Cliff (`79.07 ms @ N=6 → 119.84 ms @ N=8`)

Direct disassembly of compiled AMDGPU `.note` msgpack metadata from `/workspace/build/engine/.../q4_hc.cu.o` and `q4_moe.cu.o`, combined with code inspection, pinpoints **four compounding causes** of the `+40.8 ms` jump (`N=6 → N=8`) and `K=7` sweep drop (`42.01 → 33.53 tok/s`):

1. **HC `split2f` Kernel Regresses Sharply at `NT >= 7` ([q4_hc.cu:1391-1395](file:///workspace/engine/src/q4lite/q4_hc.cu#L1391-L1395)):**
   - `NT = 1..6`: launches barrier-free `k_s8_split2f_q8_wpr1<NT>` (**20–51 VGPRs, 0 LDS, 4 rows/CTA** → 16 waves/SIMD).
   - `NT = 7..8`: switches to `k_s8_split2f_q8_wpr2_rb2<NT>` (**89–98 VGPRs, 256 B LDS + `__syncthreads()`, 2 warps/row** → occupancy drops **50%** from 16 → 8 waves/SIMD across 80 HC calls/step!).
   - *Fix:* Keep `wpr1` for `NT=7,8` by splitting the 8-token inner loop into two 4-token register tiles (keeps VGPRs `<= 44`, 0 LDS, 0 barriers — notice `k_s8f_q8_halo<1,8,1>` already achieves **39 VGPRs, 0 LDS**!).
2. **Grouped MoE Switches from 2-Row/Warp to 1-Row/Warp at `cnt >= 5` ([q4_moe_halo.inc:130-154, 283-285](file:///workspace/engine/src/q4lite/q4_moe_halo.inc#L130-L154)):**
   - At `N=6`, almost all experts have `cnt <= 4` (`row_dot_q8_grp`, 2 weight rows/warp = 2× `act_q8` reuse). At `N=8` (`P=64` pairs), hot experts cross `cnt = 5..8` and drop to `row_dot_q8_grp1` (1 weight row/warp, doubling `act_q8` traffic and halving inner-loop ILP) while `k_grp_q8_unified` holds `83 VGPRs` and `7,428 B LDS`.
   - *Fix:* Tile `cnt = 5..8` as two 4-token passes inside 2-row `row_dot_q8_grp` OR introduce a Wave32 `16×16×16` INT8 WMMA micro-tile for `cnt >= 6` (on `N=8`, hot experts with `cnt = 6..8` reach `AI >= 6` ops/byte!).
3. **Coupon-Collector MoE DRAM Expansion:** Moving `N=6 → N=8` adds ~9–12 unique experts/layer × 40 layers × 1.134 MiB = **`+410–540 MiB` DRAM** (`+6–8 ms` irreducible physics on 80 GB/s DDR5).
4. **40 W PPT / Thermal Drift in Multi-Config Sweeps:** Note in [spec_sweep.json](file:///workspace/bench/e2e/results/phase5_opt/spec_sweep.json) that `K=4` (`prefill 156.9 tok/s`) and `K=6` (`141.4 tok/s`) suffered temporary PPT/thermal clock dips vs `K=5` (`204.5 tok/s`); always verify with fixed cooldown and SCLK/PPT logging (`bench_qwen4.py`).

### 2.5 Literature & OSS Survey: What Actually Beats Linear `K=2..5` MTP on an 80 GB/s 256-Expert MoE APU?

Synthesizing recent speculative decoding papers and production engines (vLLM, SGLang, llama.cpp):

| Method | Mechanism | Fit on 80 GB/s, 256-Expert MoE APU | Verdict |
| :--- | :--- | :--- | :---: |
| **EAGLE-2 / EAGLE-3** (dynamic draft trees, tri-layer fusion, $N=16..64$) | Expands branching tree of $16..64$ candidates; target verifies in 1 pass. | **Poor for wide trees ($N \ge 12$):** Different tree branches activate disjoint experts (`U(16) ≈ 103`, `U(32) ≈ 162` experts/layer → `4.7–7.3 GB` DRAM/round = **85–130 ms!**), destroying speedup unless $\alpha > 0.9$. Also requires re-training tri-layer draft weights. | **Skip wide trees.** *(Tiny depth-3/4 binary branch $N \le 6$ at top-2 ambiguity points is viable ONLY if GDN/QSA tree-mask verify is added.)* |
| **Medusa-2** | Parallel MLP heads predicting $t+1..t+k$ independently. | Lower acceptance $\alpha$ than autoregressive MTP (which sees prior draft tokens & hidden state), and still pays MoE tree-width DRAM penalty. | **Skip** — native `MTP.strata` already dominates Medusa. |
| **AdaEDL / SVIP** *(NeurIPS / arXiv 2025)* | **Training-free entropy-based dynamic draft length:** computes Shannon entropy $H(p_t)$ of draft logits to lower-bound expected acceptance $\hat{\alpha}_t$; stops drafting immediately when cumulative expected gain $\Delta\text{TPS} < 0$. | **IDEAL FIT!** Today `--mtp-conf 0.35` checks only `max(p)` and uses a fixed threshold regardless of $K$ and DDR5 marginal cost (`+7 ms/tok`). An exact **bandwidth-aware stopping rule** stops at $K=1..2$ on creative/uncertain prose and stretches to $K=5..6$ on deterministic code/math — **zero extra weights, zero accuracy loss!** | **HIGH PRIORITY (S3)** |
| **SAM-Decoding + MTP Grafting** *(arXiv 2024/2025)* | $O(1)$/step Suffix Automaton (SAM) finds longest exact match in prompt/history; grafts onto neural drafter when match length $m < K$. | **IDEAL FIT!** Engine already has `SuffixDrafter` ([suffix_drafter.cpp](file:///workspace/engine/src/q4lite/suffix_drafter.cpp)) with ShadowSAM JSON/diff cues, but currently runs *either* lookup *or* MTP! Allowing **hybrid grafting** (if SAM matches $m \in [1,4]$ tokens, run MTP for $1..2$ bridge tokens or extend SAM suffix up to $K=6$; conversely, run 1 MTP step and check if that token triggers a SAM match!) unlocks high acceptance on agentic tool-calls/edits where 1-token punctuation breaks exact lookup. | **HIGH PRIORITY (S3)** |
| **Token Recycling** *(ACL 2025)* | Maintains lightweight top-$k$ next-token adjacency matrix from previous target steps; zero neural draft cost. | **Good zero-cost complement** when `--mtp` is OFF (e.g., 21 GiB custom checkpoint with tight RAM) or as fallback on low-confidence steps where running MTP (`2 ms`) isn't worth it. | **Medium (optional no-MTP mode)** |
| **MoE-Spec / EVICT / MoESD** *(arXiv 2025/2026)* | **EVICT** prunes low-confidence tree suffixes *before* verify to cap unique experts (lossless). **MoE-Spec** caps active experts/layer to budget $B$ during verify by aggregate routing weight (lossy/approximate). | **EVICT** = lossless confidence truncation (directly reinforces AdaEDL!). **MoE-Spec** violates exact target distribution (changes KL/greedy parity — risky for coding/math exactness), though worth offline ablation *only* if paired with exact fallback on disagreement. | **Adopt EVICT (lossless); skip lossy MoE-Spec by default** |

#### Proposal S3: Bandwidth-Aware Adaptive Stopping (AdaEDL/EVICT) + SAM/MTP Hybrid Grafting + Fix `N=7..8` Cliff
- **Exact Implementation:**
  1. Replace single-scalar `mtp_conf` check ([q4_mtp.cu:1770-1820](file:///workspace/engine/src/q4lite/q4_mtp.cu#L1770-L1820)) with a **cost-calibrated dynamic stopper**: compute draft token probability $p_k$ and top-8 entropy $H_k$ on device (inside argmax kernel — 0 extra launches!), maintain running cumulative acceptance probability $P_{\text{cum}} = \prod_{j=1}^k \hat{\alpha}(p_j, H_j)$, and halt drafting when marginal expected accepted tokens $P_{\text{cum}}$ falls below the hardware marginal-time ratio $\frac{t_d + \Delta T_{\text{verify}}(k+1)}{T_{\text{round}} / E[\text{acc}]}$ (~`0.16–0.22` on 80 GB/s DDR5!).
  2. Add **SAM ↔ MTP Hybrid Grafting** in `q4_serve.hpp` / `q4_draft.cpp`: when `SuffixDrafter` returns `1 <= m < K_max` tokens, optionally allow MTP to fill remaining slots (or when `m == 0`, check SAM again after MTP drafts token 1 to catch edits right after a modified identifier!).
  3. Fix `k_s8_split2f_q8_wpr1` for `NT=7,8` (`q4_hc.cu:1391`) and `row_dot_q8_grp` 2-row tiling for `cnt=5..8` (`q4_moe_halo.inc:130`), eliminating the `N=7..8` cliff so high-confidence runs (code edits, boilerplate, math steps) scale smoothly up to `K=6..7` (`N=7..8` in `~88–92 ms` instead of `119.8 ms`!).
- **Expected Gain:** General 6-case mean `36.1 → ~45–50 tok/s`; `code_edit` `59.9 → ~68–75 tok/s`; **100% lossless greedy/sampling parity**.

---

## Area 3: B=2 Parallel Decode & The Compilation / Direct-AQL Question

### 3.1 Reconciling Current `B=2` Performance & Roofline Gap

- **Phase 5a (`95e1383`)**: `30.74 tok/s agg` (`63.0 ms/step`, 65% of 47.1 tok/s SOL; `slot0=128, slot1=122` with 6 `B=1` tail steps).
- **Current HEAD (`923b452`, post-`7da1e27`)**: **`36.76 tok/s agg`** (`54.41 ms/step`, **78% of 47.1 tok/s SOL**, `slot0=128, slot1=128` — measured even under concurrent `cargo build` PPT contention!).
- **Comparison Points:**
  - `N=2` graphed verify window (`prefill_1k`): **`51.96 ms/step` (`38.5 tok/s agg`, 82% SOL)** — does identical dense/MoE math *plus* extra verify-save/commit work, yet runs **`2.45 ms/step` faster** than eager `B=2`!
  - **Physical Roofline (`B=2`, short ctx):** Trunk (`2.401 GB`, read once!) + GDN BF16 state (`2 slots × 30L × 2 MiB R+W = 0.126 GB`) + ~13.8–15.0 unique experts/layer × 40 × 1.134 MiB (`0.65–0.71 GB`) + KV/activations (`~0.08 GB`) = **`3.26–3.32 GB/step`**.
    - Ideal 80.0 GB/s SOL: **`41.0–42.5 ms/step` (`47.1–48.8 tok/s agg`)**.
    - Realistic 86% DDR5 efficiency (matching `B=1` achieved efficiency of `68.8 GB/s`): **`47.5–48.3 ms/step` (`41.4–42.1 tok/s agg`)**, and with shared-domain expert overlap (`~12.5` unique experts): **`~45.5 ms/step` (`44.0 tok/s agg`)**!

### 3.2 Exact Bottlenecks Audited Across `q4_serve_batch.hpp`, `q4_engine.cu`, `q4_mixers_fn.cu`, `q4_moe.cu`, `q4_attn.cu`

*(Correction to stale note in [ARCHITECTURE_AUDIT.md:32](file:///workspace/docs/ARCHITECTURE_AUDIT.md#L32): Direct inspection of [q4_engine.cu:901](file:///workspace/engine/src/q4lite/q4_engine.cu#L901) and [q4_engine.cu:1603](file:///workspace/engine/src/q4lite/q4_engine.cu#L1603) confirms that `f_inject_hc_read` and `fuse_moe_inj` (`moe_merge_inject_n`) **DO** fire for `I.batch` on HEAD `923b452`, and `halo_one_stream` IS active! The **actual** remaining bottlenecks causing the `~6.5–9.0 ms/step` gap are the 5 items below.)*

| # | Bottleneck | Exact `file:line` | Mechanism & Measured/Roofline Cost | Fix (Proposal) |
| :---: | :--- | :--- | :--- | :---: |
| **1** | **Eager HIP dispatch (NO `hipGraph` for `I.batch`)** | [q4_engine.cu:1329](file:///workspace/engine/src/q4lite/q4_engine.cu#L1329)<br>`!I.batch && N == 1` | Dispatches **~1,100 kernels/step eagerly** through `libamdhip64` + HSA queues (`~3.0–4.5 µs` CPU+barrier overhead/launch) = **`+3.3–5.0 ms/step`**! | **B2 (Direct AQL Template Ring)** |
| **2** | **NO Grouped Q8 MoE Deduplication for `B=2`** | [q4_engine.cu:948-950](file:///workspace/engine/src/q4lite/q4_engine.cu#L948-L950)<br>`eff_grp_min = (I.win_mode && N <= 16) ? 0 : 16` | Because `I.win_mode == false` in `forward_batch`, `B=2` runs per-pair `k_gemv_ch4` (16 pairs/layer), streaming overlapping hot experts **TWICE** (`~1.5–3.5` overlaps/layer × 40 × 1.134 MiB = `68–160 MiB` wasted DRAM) = **`+1.0–2.3 ms/step`**! | **B1 (`eff_grp_min = 2` for `I.batch && N>=2 && N<=16`)** |
| **3** | **Unfused 14-Kernel `attn_decode_batch_slots` + 10× Page Ensure + No Shared-Prefix KV Reuse** | [q4_attn.cu:3320-3445](file:///workspace/engine/src/q4lite/q4_attn.cu#L3320-L3445)<br>[q4_mixers_fn.cu:395-399](file:///workspace/engine/src/q4lite/q4_mixers_fn.cu#L395-L399) | Launches **140 tiny kernels/step** across 10 QSA layers, calls `radix_arena_.ensure_slot_writable_range` **10×/step mid-forward** (can sync on page growth!), and reads shared-prefix KV (e.g., `pi` system prompt via `SLOT_FORK`) **twice**! Cost: **`+1.0–1.8 ms/step`** (short ctx), **`+4–7 ms/step`** (long ctx). | **B1 (hoist ensure) + B3 (fuse + union-KV for shared prefix)** |
| **4** | **Synchronous PLE NVMe Gather + Per-Slot `ple_conv_add` Loop** | [q4_engine.cu:1122-1127, 1135](file:///workspace/engine/src/q4lite/q4_engine.cu#L1122-L1135) | `!I.batch` disables `ple_split` overlap → blocks synchronously on `2 × 16 = 32` random 4 KiB NVMe reads + CPU dequant + H2D before Layer 0 (`+0.5–1.0 ms/step`), and loops `ple_conv_add` once per slot. | **B3 (`batch_ple_split` + batched `ple_conv_add`)** |
| **5** | **`B=1` Tail Degrades to Eager `forward_batch(..., B=1)`** | [q4_serve_batch.hpp:739](file:///workspace/engine/src/q4lite/q4_serve_batch.hpp#L739) | When 1 of 2 slots finishes early (e.g., `slot1=122, slot0=128`), remaining tokens stay in `forward_batch` (eager, no graph, no `ple_split`) instead of `select_slot(k)` + graphed `forward(..., N=1)` → **`+4–6 ms/step`** on every tail token! | **B1 (10-line dispatch to graphed `N=1` when `active==1`)** |

### 3.3 Definitive Answer: *"There was an obvious compilation thing for B=2 — is it still applicable if we're refactoring to a direct AQL runtime?"*

Let's separate the two senses of "compilation" with complete clarity:

1. **Kernel C++/HIP Template Compilation (Already Done!):** Every `N=2` kernel specialization (`k_s8f_q8_halo<1,2,1>`, `k_s8_split2f_q8_wpr1<2>`, `k_hc_up_mix_q8_n<32,2>`, `k_gemv2_swiglu_s8_q8<2>`, `k_router_bf16<2>`, `k_gemv_bf16_pair<2>`, `k_grp_q8_unified`) is **already compiled** into `qwen4-engine` and invoked at `B=2`. Nothing is missing at the HIP compiler level.
2. **Command-Buffer / Graph Compilation (`hipGraph` Capture & Instantiation — THE "Obvious Thing"):**
   - **Why `B=2` skipped it under HIP/ROCm:** `Q4Engine` compiles `B=1` and verify windows into `hipGraphExec_t` objects (`hipGraphBeginCapture` + `hipGraphInstantiate`), eliminating ~3.5–5 ms/step of HIP launch overhead. `B=2` skips this (`!I.batch` at [q4_engine.cu:1329](file:///workspace/engine/src/q4lite/q4_engine.cu#L1329)) because:
     - `attn_decode_batch_slots` ([q4_attn.cu:3320](file:///workspace/engine/src/q4lite/q4_attn.cu#L3320)) passes `HaloBatchPosChunk` (`pos_of[0..B-1]`) and `max_active` **by value on the host**, and `gdn_run_batch` passes `BatchPtrs` (slot pointers) by value — both change every step or every slot-set change, breaking static `hipGraph` capture.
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

At `790 tok/s` (`1,286 ms` per 1024-token chunk, [BENCHMARK_PHASE5.md §8](file:///workspace/docs/BENCHMARK_PHASE5.md#L157-L175)), the Ryzen 7 PRO 8840HS + Radeon 780M hits **`39.0 W` / `40.0 W` PPT**, throttling `SCLK` from `2330 → 2091 MHz`:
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
Inspecting `k_hc_p1_pf`..`k_hc_p4_up_mix_swiz4_pf` ([q4_hc.cu:1502-2026](file:///workspace/engine/src/q4lite/q4_hc.cu#L1502-L2026)) and its call sites ([q4_engine.cu:1550-1588](file:///workspace/engine/src/q4lite/q4_engine.cu#L1550-L1588)) reveals **three direct DRAM wastes** across 80 HC calls/chunk:
1. **Unnecessary FP32 `I.y` (`y_prev`) between MoE/Mixers and HC Pass 1:** `moe_merge_bf16` ([q4_engine.cu:1012](file:///workspace/engine/src/q4lite/q4_engine.cu#L1012)) and `gdn`/`attn` `o_proj` write `I.y` in **FP32 (`8 MiB`)**, which `k_hc_p1_pf` immediately injects into **BF16 `h_bf16`**! Emitting `I.y` in **BF16 (`4 MiB`)** cuts `4 MiB × 2 (W+R) × 80 =` **`640 MiB/chunk`** (`~9 ms` + ~1.5 W DDR5 power!).
2. **Unnecessary `rot_i8` L2 thrashing in Pass 2 (`k_hc_p2_down_sk_pf`, [q4_hc.cu:1618-1741](file:///workspace/engine/src/q4lite/q4_hc.cu#L1618-L1741)):** Grid `dim3(bx=4, by=8, bz=2)` launches 3 concurrent `by` tiles (12 CUs) × `512 KiB` `rot_i8` + `1.07 MiB` `w_down` = `2.6 MiB > 2.0 MiB` L2, causing redundant DDR5 fetches of `8 MiB` `rot_i8` across `bx=0..3` (`~1.0–1.5 GB/chunk` wasted!). Changing to a **128×64 tile (`bx=2`, `by=16`, `bz=2`, `256` rows covered by just 2 CTAs)** or swizzling `bx` inner with `K`-slab tiling keeps `rot_i8` resident in L2 (`-1.0 GB/chunk`, `~14 ms` saved!).
3. **Pass 4 (`k_hc_p4_up_mix_swiz4_pf`, [q4_hc.cu:1779](file:///workspace/engine/src/q4lite/q4_hc.cu#L1779)):**
   - Still writes FP32 `I.x` (`8 MiB × 70 calls = 560 MiB/chunk`!) on GDN & MoE layers *solely* for the tiny BF16 `a/b` or `router` projections (`[32, 2048]` / `[256, 2048]`) — emitting `I.x` in **BF16 (`4 MiB`)** (since `k_router_prefill_bf16_wmma` and `k_gemm_bf16_wmma_hilo` convert `x` to BF16 anyway!) saves **`560 MiB/chunk`** (`~8 ms`) AND eliminates FP32→BF16 conversion inside the router/GDN gates!
   - Furthermore, following **DeepSeek mHC**, increasing Pass 4 token tile from `32 → 64` (2× WMMA N-reuse of `w_up`) halves `w_up` LDS loads and cuts barrier count from `18 → 10`/CTA (`~12–18 ms` saved!).
- **Verification:** `tf_jobs.jsonl` KL/NLL parity (`avg_nll <= 3.66`) + `bench_qwen4.py --cases prefill_4k,prefill_16k` with SCLK/PPT telemetry.

#### Proposal P2: QSA FlashAttention Occupancy Doubling (`118 ms → ~80–90 ms`, **+25–40 tok/s**) + MoE/GDN Fusion (`+15–30 tok/s`)
1. **QSA FlashAttention (`k_q4_prefill_fa_wmma`, [q4_attn.cu:1480-1718](file:///workspace/engine/src/q4lite/q4_attn.cu#L1480-L1718)):**
   - Binary `.note` audit proved `k_q4_prefill_fa_wmma` uses **`lds = 52,240 B`** (out of 65,536 B/CU) and **`218–232 VGPRs`**, capping occupancy to **1 CTA/CU (4 waves/CU = 1 wave/SIMD!)**. On RDNA3, 1 wave/SIMD stalls completely on every `v_wmma` and global KV load!
   - **Fix:** Shrink Q/K/V staging in LDS from `52,240 B → <= 32,768 B` (single-buffered K/V tile or half-block `B_c = 32` with register prefetch of next block's K scale/data, matching `llama.cpp` RDNA3 `rocWMMA` FlashAttention tiling) and cap VGPRs `<= 128` (via recomputing or streaming `O` partial tiles) → **doubles occupancy to 2 CTAs/CU (2 waves/SIMD)**, hiding KV dequant + DDR5 latency for **`-25–35 ms/chunk`**!
2. **GDN WY Prep+Scan Fusion (FlashQLA-inspired, [q4_gdn.cu:365-377](file:///workspace/engine/src/q4lite/q4_gdn.cu#L365-L377)):**
   - `k_halo_gdn_wmma_prep_h16` writes `tp` (`N × 4096 × 2 = 8 MiB`) to DDR5, immediately read back by `k_halo_gdn_wmma_scan_h16` (`480 MiB/chunk` round-trip across 30 layers!). Fusing chunk-64 WY inversion directly inside `scan_h16`'s prologue (using LDS) eliminates `tp` DRAM traffic (**`-10–15 ms/chunk`**) and shrinks `gdn_scratch` by `8 MiB`.
3. **MoE `W_dn` + `moe_merge_bf16` Atomic/Direct Epilogue (`q4_moe_i8_direct.inc`):**
   - Today `W_dn` writes `I.ye` (`32 MiB` BF16 × 40L = `1.28 GB/chunk`), then `moe_merge_bf16` reads `I.ye` (`1.28 GB`) + `sh_y` (`320 MiB`) and writes `I.y` (`320 MiB`) = `3.2 GB/chunk`! Accumulating weighted expert outputs directly into `I.y` (or fusing `sh_y` init + `atomicAdd` FP32/packed-BF16 into `I.y` when `top_k=8` has low contention across 2048 columns) saves **`~2.5 GB/chunk` DRAM (~20–30 ms + ~2 W DDR5 power!)** AND removes `I.ye` (`64 MiB`) from `StaticPool`! *(Note: non-deterministic atomic FP32 order must be gated off under `STRATA_EXACT=1`, or kept deterministic via 2-pass small-tile reduction in L2.)*

#### Proposal P3: Custom Checkpoint Quantization Format for Prefill (`TODO.md`: *"Investigate quant scheme that works better for prefill?"*)
As proven in [BENCHMARK_PHASE5.md §8](file:///workspace/docs/BENCHMARK_PHASE5.md#L157-L175), `S8_K`/`S3_K..S7_K` on `gfx1103` hit a hard ALU+power wall at ~790–900 tok/s because **every 64-element sub-group has its own FP16×U8 scale**, forcing **64 VALU `v_fma`/`v_cvt` cycles per 256 WMMA cycles** (25% ALU + register-file power overhead!). For a future **18–21 GiB (~4.3–4.6 bpw) custom checkpoint**:
- **Use 256-element group scaling (1 scale per superblock, matching `K=256` WMMA outer step!)** or **native `Q4_0`/`MXFP4` E8M0 power-of-two exponent scaling** on dense trunk (`S8_K` → `S8_256` or `BF16`/`FP8` for dense trunk = only `2.3 GiB`!) and routed experts (`S4_256` / `S5_256`):
  - Cuts scale-application VALU ops by **4×** (`64 → 16` cycles per `K=256` tile!), drops dense/MoE WMMA per-chunk time by **~20–28%**, AND lowers VALU dynamic power so 40 W PPT SCLK climbs back to `2250+ MHz` → **`1,050–1,200+ tok/s` prefill** on the exact same 780M silicon!
  - Even better: **BF16/INT8 uniform per-channel (or per-256) dense trunk** (`2.29 GiB` in `S8_K` stays `2.25 GiB` in per-channel `INT8` — **zero extra RAM**, **-2.5% smaller**, and **eliminates ALL per-64-group dequant ALU** in dense `S8_K` GEMMs, cutting `424 ms → ~310 ms` immediately!).

---

### 4.3 Dead-Code, Kernel Template Bloat & Build-Speed Audit (`HEAD 923b452`, `57,009` Engine LOC)

Binary inspection of `/workspace/build/engine/qwen4-engine` (`6.8 MB` total: **`.hip_fatbin = 3.09 MB`**, `.text = 2.71 MB`) and all `.cu.o` objects shows massive remaining bloat that slows clean builds, bloats `.hip_fatbin`, and complicates `@research-kfd`'s AOT `.hsaco` loading:

#### A. Dead / Legacy Files Still Present & Compiled on `HEAD 923b452`

| File | LOC | Status on `gfx1103` HIP | Action |
| :--- | ---: | :--- | :--- |
| [q4_sublayer_mega.cuh](file:///workspace/engine/src/q4lite/q4_sublayer_mega.cuh) | **705** | **100% dead on HIP** (`q4_sublayer_mega_enabled` returns `false`), yet **still `#include`d at [q4_engine.cu:13](file:///workspace/engine/src/q4lite/q4_engine.cu#L13)** compiling 4 dead kernel stubs! *(Note: `BENCHMARK_PHASE5.md:131` mistakenly listed this as already deleted!)* | **Delete file** + remove `#include` & call sites (`q4_engine.cu:1013,1407`) |
| [q4_hc_bf16_prefill.cuh](file:///workspace/engine/src/q4lite/q4_hc_bf16_prefill.cuh) | **192** | **100% dead on HIP** (`#if defined(__CUDACC__) && !defined(__HIPCC__)`) | **Delete file** |
| [ling32_wmma2.inc](file:///workspace/engine/src/q4lite/ling32_wmma2.inc) + unused half of [ling32_kernels.cu](file:///workspace/engine/src/q4lite/ling32_kernels.cu) | **~900** | `ling32_kernels.cu.o` is **462 KB / 100 stubs**! `q4lite` ONLY calls `quant_q8`, `fwht128`, `gemv_f32`, `repack_s8`, and `gemv_sk` fallback. `gemm_sk_w2_kernel` (32 stubs), `w2_pack_*`, `k_w2_s8_small_wmma` are **100% dead**! | **Delete `ling32_wmma2.inc`** + strip dead Ling32 WMMA2 stubs (`-80` stubs, `-350 KB`) |
| [gdn_chunk.cu](file:///workspace/engine/src/q4lite/gdn_chunk.cu) | **670** | Legacy Volta `sm_70` FP32 chunked GDN fallback (superseded by `q4_gdn_halo.cuh` + `q4_gdn_wmma_g11.inc`) | **Delete** (keep tiny 30-LOC reference loop if needed for tests) |
| [qsa_prompt_attn.cu](file:///workspace/engine/src/q4lite/qsa_prompt_attn.cu) | **421** | Legacy prefill QSA fallback (superseded by `k_q4_prefill_fa_wmma`) | **Delete** (or keep only under `#ifdef STRATA_LEGACY_FALLBACK`) |

#### B. Obsolete Kernel Template Specializations (`~1,350 → ~350` Stubs = **-74% GPU Stubs!**)

| Object File | Current Size / Stubs | Dead / Obsolete Specializations (NEVER Run on `gfx1103`) | Pruned Stubs | Est. Fatbin Cut |
| :--- | :---: | :--- | :---: | :---: |
| **`q4_moe.cu.o`** | **2.50 MB / 638 stubs**<br>*(38% of whole binary!)* | • **`144 k_tc`** (old FP16 WMMA fallback)<br>• **`96 k_tc8`** (old LDS fallback — **has 78 VGPR spills!**)<br>• **`96 k_i8_dirx_lds`** (`n_exp > 256` fallback — impossible on 256-expert Qwen4!)<br>• **`30 k_tc8_dense`** (old dense fallback)<br>• **`48 NS=2 k_i8_dirx_lds_c`** (2-slice fallback; `NS=1` is default)<br>→ **~414 dead stubs (65% of `q4_moe.cu.o`)!** | **~180–220** | **-1.6 MB** |
| **`q4_gemv.cu.o`** | **808 KB / 149 stubs** | • **`72 k_s8_nt`** + **`32 k_s8_dp4a_rb4`** + **`21 k_s8_swiglu2`** + **`12 k_s8_split`** = packed-S8 (`m.qp`) kernels that NEVER run on `gfx1103` (`STRATA_Q4_PACK_S8` forbidden)! | **~12–20** | **-650 KB** |
| **`q4_hc.cu.o`** | **722 KB / 223 stubs** | • **`81 k_skf_q8_halo`** (`WPR={1,2,4}` × 3 codes × 9 NTs; `rows >= 192` only needs `WPR=1` → 27 stubs, `-54` stubs)<br>• **`15 k_hc_up_mix_n`** + **`12 k_s8_split2_nt`** + **`8 k_hc_up_mix_mfn`** (packed/non-gfx1103 paths) | **~110** | **-300 KB** |
| **`ling32_kernels.cu.o`** | **462 KB / 100 stubs** | • **`32 gemm_sk_w2_kernel`** + `w2_pack_*` + `k_w2_s8_small_wmma` | **~20** | **-350 KB** |
| **Total Engine** | **~1,350 stubs / 3.09 MB fatbin** | **~950–1,000 dead/obsolete stubs** | **~330–370** | **~1.0 MB (-67%)** |

*Note on Custom Checkpoint Readiness:* Pruning dead `k_tc`/`k_tc8`/`k_s8_nt` fallback families preserves **100% of active codec `1..8` support** inside `k_i8_dirx_lds_c`, `k_grp_q8_unified`, `k_gemv_ch4`, and `k_skf_q8_halo`! Clean build time drops **~2.5–3×**, and `@research-kfd` loads **~350 clean 0-spill `.hsaco` kernels** instead of ~1,350 (eliminating the 78-spill dead `k_tc8` code objects completely!).

#### C. Proposal C2: Consolidate 5 Scattered Env-Switch Systems (`133` `getenv()` Calls) into Single `Q4RuntimeConfig`

Auditing `engine/` reveals **133 raw `getenv()` calls** split across **5 conflicting subsystems**:
1. `q4_halo.hpp` + `include/strata/core/halo_env.hpp` (`STRATA_HALO_Q4*`, 28 sub-flags)
2. `q4_arch_switches.hpp` + `include/strata/core/q4_arch_switch.hpp` (`STRATA_Q4_ARCH*`, `STRATA_Q4_SCRATCH_ALIAS`, `STRATA_HIP_GRAPH_1STREAM`)
3. `q4_sublayer_mega.cuh` (`mega_env_truthy`, dead CUDA flags)
4. `q4_mtp.cu` (`mtp_env_int`, `STRATA_Q4_MTP_*`, `STRATA_Q4_SPEC_GPU`)
5. Ad-hoc `std::getenv` scattered across 15+ TUs (`q4_engine.cu`, `q4_moe.cu`, `q4_hc.cu`, `q4_attn.cu`, `q4_router.cu`, `q4_model.hpp`, `qsa_select.cu`, `qsa_decode_attn.cu`, `suffix_drafter.cpp`).

**Design (`engine/include/q4/runtime_config.hpp`):**
- Define **one immutable `Q4RuntimeConfig` struct** (~25–30 genuine user/debug knobs; delete ~70 obsolete A/B experiment flags that are now permanently baked on for `gfx1103`), populated once via `Q4RuntimeConfig::from_env_and_cli(...)` at startup and passed by `const Q4RuntimeConfig&` into `Q4Engine`, `Q4Mixers`, `Q4Mtp`, and kernel dispatchers.
- Log non-default overrides in a single `INFO config ...` line on startup so benchmark runs can never silently drift from stale environment variables.
- **Win:** `-600 LOC`, eliminates `static const` first-call initialization races and hidden tuning drift, and gives the future direct-KFD runtime a clean config boundary.

---

## Appendix: Verification & Profiling Checklist

To keep test complexity lean (`AGENTS.md`) while guaranteeing zero regressions across every proposal:

1. **Unit & Memory Gate (`< 1 s`, zero 15 GB load):**
   ```bash
   ctest --test-dir /workspace/build/engine --output-on-failure
   /workspace/build/engine/qwen4-engine --mtp-q4-selftest
   ```
   *(Add a 15-LOC test to `q4_mem_pool_test` verifying `TransientArena` non-overlap and `d_vocab_to_screen` high-ID lookup.)*
2. **State Integrity & Pool Accounting Gate:**
   ```bash
   python3 /workspace/engine/tests/harness_roundtrip_test.py --pool-mib 24576
   ```
   *Pass criteria:* `untracked_allocs=0`, `vision_mib=0`, `32/32` KV+GDN bit-identical, `16/16` CoW fork/reset/truncate bit-identical, plus `MEM_STATS` confirming R1/R2/R3 MiB drops.
3. **E2E Throughput, Greedy Parity & Per-Process RAM Gate:**
   ```bash
   python3 /workspace/bench/e2e/bench_qwen4.py --compare /workspace/bench/e2e/results/baseline_pre_kfd/plain.json
   ```
   *Pass criteria:* `greedy_exact=true` across all cases, `smaps_rollup` + `fdinfo` DRM true total matches projected RAM table, and `--bench-window 2,3,4,5,6,7,8` verifies elimination of the `N=7..8` cliff.
4. **Accuracy Gate (for P1/P2/P3 prefill kernel changes):**
   - Run `tf_jobs.jsonl` teacher-forced check: `avg_nll <= 3.66`, `mean_kl <= 0.25`, `any_nan=False`.
5. **Reusable Literature Notes:** Concise summary of OSS/paper references saved in [refs/perf_literature_notes.md](file:///workspace/refs/perf_literature_notes.md).
