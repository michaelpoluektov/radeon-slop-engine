# Custom `gfx1103` Checkpoint & Quantization Scheme Design (`Q4_T16` / `Q8_T16`)

> **Scope:** Strictly separated future-checkpoint specification for moving beyond Strata v1.2 `S_K` packs when quantizing a dedicated **~18.5–20.0 GiB Qwen4-35B-A3B** checkpoint tailored directly to AMD Radeon 780M (`gfx1103` RDNA 3). For Strata v1.2 runtime optimizations see [PERF_RESEARCH.md](PERF_RESEARCH.md); for Strata-compatible ~18–20 GiB pack invariants see [ARCHITECTURE_AUDIT.md §3](ARCHITECTURE_AUDIT.md#3-custom-quantized-checkpoint-4045-bpw-1820-gib-strata-compatible-checklist) and [STRATA_CHECKPOINTS.md](STRATA_CHECKPOINTS.md).

**Target Platform (Verified Live Host):** ThinkPad P14s AMD Gen 5 — AMD Ryzen 7 PRO 8840HS + Radeon 780M (`gfx1103`, RDNA 3, 12 CUs / 6 WGPs, Wave32, 64 KiB LDS/CU, **2 MiB GL2**, `80.0 GB/s` DDR5-5600 UMA, `40 W` PPT / `~29 W` STAPM, `16.09 TFLOPS` FP16 WMMA / **`15.58 TOPS` INT8 WMMA** / **`6.92 TOPS` INT8 `v_dot4`**, `3.47 GB/s` 4T LUKS2 NVMe).  
**Host Memory Envelope:** `32.0 GiB` physical DDR5-5600 = **`29.02 GiB` OS `MemTotal`** + **`2.00 GiB` BIOS UMA VRAM carveout** + `~0.98 GiB` firmware/kernel reserved, with **`20.00 GiB` TTM GTT / systemd `memoryMax` ceiling** (`ttm.pages_limit=5242880`, `ttm.page_pool_size=5242880`, `LimitMEMLOCK="20G"`). *(Because GTT matches VRAM at `99.6–100%` BW, optionally lowering the BIOS carveout `2 GiB → 512 MiB` reclaims another `+1.5 GiB` OS RAM if raising TTM/cgroup caps beyond `20 GiB`.)*

---

## 1. Hardware-First Core Principle: Co-Design for `gfx1103` INT8 WMMA & `v_dot4`

**Critical Silicon Reality:** Radeon 780M (`gfx1103`, RDNA 3) delivers **`15.58 TOPS` INT8 WMMA (`v_wmma_i32_16x16x16_iu8`)** and **`6.92 TOPS` INT8 `v_dot4` (`v_dot4_i32_iu8`)**, and has **NO native FP4/MXFP4 WMMA** (native FP4/MXFP4 tensor instructions exist on CDNA 4 `gfx950`, RDNA 4 `gfx12`, and Blackwell).

### Why Strata v1.2 `S_K` Hits a Prefill Wall (~800–867 tok/s @ 40 W PPT) & Kernel Explosion
1. **Per-64 sub-group FP16×U8 scales:** `eff_scale = D_fp16 * (u_g / 255)` forces **64 FP32 scale VALU cycles per 256 WMMA cycles** (~25% ALU & register-file power tax under the 40 W PPT cap, dragging SCLK down to `~2,091–2,326 MHz`).
2. **Misaligned 6-byte headers (`262 B`, `134 B`, `102 B` superblocks):** Prevent 128-bit coalesced vector loads and `@llvm.amdgcn.global.load.lds`, forcing `aligned(2)` loads + `s_A` LDS staging + XOR bank-conflict swizzles.
3. **8 heterogeneous codecs (`S1.5..S8_K`):** Explode kernel template instantiations (`8 × 4` buckets), compile time, and require 2 KiB LDS E8P lookup tables.
4. **Bandwidth-inverted precision in `Compact-v3`:** Spends **84% of `B=1` decode BW (`2.40 GB`)** streaming `S8_K` dense trunk + `lm_head` while crushing 92% of model parameters (routed experts) to 2–3 bits (`3.00 bpw` avg).

---

## 2. Quantization Schemes & Rotations Evaluated for `gfx1103`

| Scheme | Math & Hardware Fit on `gfx1103` | Verdict |
| :--- | :--- | :---: |
| **FWHT-128 + SpinQuant ($R_2$) + `inv_sxd`** *(QuaRot `arXiv:2404.00456`, SpinQuant `2405.16406`, FlatQuant `2410.09426`)* | `FWHT-128` costs only 12 register ops (`fwht128_warp`); Cayley-optimized per-head **SpinQuant $R_2$** folds offline at **0% runtime cost**; **FlatQuant** Kronecker affine (`16×32` on `I_moe=512`) further flattens 4-bit distributions. Store **`inv_sxd` (FP16)** directly (or fold into `W_gu`/`W_dn` scales) to eliminate runtime `1.0f / sxd` divisions. | **ADOPT** |
| **Uniform Symmetric `Q4_T16` (`INT4`, `G=256` + 2-bit Power-of-2 Sub-Shifts)** *(inspired by QServe `arXiv:2405.04532`)* | Unpacks to `INT8` WMMA in **3 VALU ops** (`and`, `perm`, `add/xor`; zero LUT/LDS). **Key innovation:** 1 FP16 super-scale per 256 weights + **1 byte holding four 2-bit shift exponents** $s_g \in \{0..3\}$ (one per 64-weight sub-group). Inside the `K=256` WMMA loop, accumulate in **pure `int32`** via `c << (3 - s_g)` (1 integer op, **zero `v_cvt_f32_i32` or FP32 scale FMAs until `K=256`!**) — **4× less scale ALU & power**, lifting 40 W PPT SCLK `2,091 → 2,250+ MHz` (**`1,050–1,200+ tok/s` prefill**). | **PRIMARY 4-BIT CODEC** (`4.10 bpw`) |
| **Per-Channel / `G=256` `Q8_T16` (`INT8`)** | **0 dequant ALU inside the K-loop** (single epilogue scale multiply for per-channel INT8). Cuts dense trunk prefill GEMM `424 → ~295 ms` while being `-2.5%` smaller than `S8_K`. | **PRIMARY 8-BIT CODEC** (`8.00–8.06 bpw`) |
| **`IQ4_KS` / 16-Entry Non-Linear INT8 LUT** *(`ik_llama.cpp`)* | Maps 4-bit indices to 16 optimal Gaussian `int8` centroids held in 4 VGPRs (`v_perm` / DPP, 0 LDS). `~+0.3–0.5 bpw` quality over uniform INT4 while feeding INT8 WMMA/`v_dot4` directly. | **FALLBACK ALT** if uniform `Q4_T16` KL `> 0.025` |
| **`MXFP4` (`E2M1` + `E8M0` per-32)** | **Poor fit on `gfx1103`:** lacks native FP4 WMMA; per-32 `E8M0` doubles scale ALU vs Strata's per-64 groups. | **SKIP on `gfx1103`** *(reserve `codec_id` for `gfx12`/`gfx950`)* |
| **`QTIP` Trellis (`arXiv:2406.11235`) / `S2_E8P`** | QTIP beats E8P at 2–3 bits without 2 KiB LDS tables, but our `18.5–20.0 GiB` budget eliminates sub-4-bit experts completely. | **SKIP** |

### Cleanliness Masterstroke — 2-Codec MoE Architecture (`Q4_T16` + `Q8_T16` ONLY)
Instead of 8 codecs (`S1.5..S8_K`), achieve continuous `4.1–8.0 bpw` precision allocation using **just TWO hardware-native codecs**:
- **Cold/mid experts (~70%):** `(Q4_T16 W_gu, Q4_T16 W_dn)` = **`4.10 bpw`**
- **Warm / boundary-layer experts (`L0–L3`, `L28–L39`, ~25%):** `(Q4_T16 W_gu, Q8_T16 W_dn)` = **`5.40 bpw`** *(protects sensitive `W_dn`, which is only 1/3 of expert params)*
- **Top-5% "Super-Experts" (by GEMQ Hessian × STRP hit-mass):** `(Q8_T16 W_gu, Q8_T16 W_dn)` = **`8.06 bpw`**
- **Result:** **`4.35–4.55 bpw` average (`~16.7–18.3 GiB` experts)**, **ZERO sub-4-bit weights**, **4× fewer MoE kernels & compile time**, zero 3/5/6-bit bit-twiddling, zero E8P tables.

---

## 3. Weight Tile Pre-Swizzling for `gfx1103` Wave32 WMMA & `v_dot4`

Following **AMD AITER / Marlin / Machete / `ik_llama.cpp` `_R4`** patterns, pre-swizzle weights offline to match `gfx1103` Wave32 `v_wmma_i32_16x16x16_iu8` directly:
- **Exact `gfx1103` Wave32 WMMA A-Fragment Layout:** Lanes `0..15` (replicated on `16..31`) hold `A[lane % 16][0..15]` (`16` contiguous `int8` = `uint4`).
- **Offline Tile (`TILE_16x64_W32`):**
  - Pack weights offline as `[M / 16, K / 64, 16 rows × 64 K-elements]` = **`1,024 B` (`Q8_T16`)** / **`512 B` (`Q4_T16`)** per tile — exact multiples of **128 B** DDR5/GL2 cache lines.
  - Within each `16×64` tile, interleave `4` sub-tiles of `16×16` (`uint4`/lane for `Q8`, `uint2`/lane for `Q4` with even/odd nibbles pre-arranged for 2-op `v_perm` unpack).
  - **Separate Structure-of-Arrays (SoA) Scales:** Store contiguous `[M / 16, K / 256, 16]` FP16 super-scales + `[M / 16, K / 256, 16]` `uint8` 4×2-bit shift bytes in a 64 B-aligned header block at the start of each matrix/expert slab.
- **Dual-Regime Hardware Payoff:**
  1. **Prefill WMMA (`N >= 16`):** Lanes `0..15` issue **coalesced `global_load_b128` (`Q8`) / `b64` (`Q4`) directly into WMMA `A` VGPRs** — **eliminates the `s_A` LDS staging buffer completely (`-16–20 KiB` LDS/CTA → higher occupancy!)**, zero `s_A` bank-conflict XORs, zero unaligned loads.
  2. **Decode / Verify `v_dot4` (`N = 1..8`):** 1 Wave32 processes 4–16 rows with 100% coalesced 128 B cache-line reads across all 32 lanes.
  3. **Forward Compatibility:** Tag every tensor with `layout_id` (`ROW_MAJOR_SOA`, `TILE_16x64_W32_G11`, `TILE_16x64_W64_CDNA`) so an offline or load-time repacker targets future `gfx12` or CDNA MFMA cleanly.

---

## 4. Component-Wise Mixed-Precision Budget (Reconciled to Live `20.00 GiB` GTT Host)

Both profiles below fit **100% resident (zero expert spill)** inside the live host's **`20.00 GiB` TTM GTT / systemd `memoryMax="20G"`** envelope (`29.02 GiB` OS RAM, `2.00 GiB` BIOS UMA VRAM):

| Component (Params) | Current `Compact-v3` | **Profile 1: Max Quality + Prefill (~20.0 GiB)** | **Profile 2: Max Decode + Quality (~19.1 GiB)** | Rationale |
| :--- | ---: | :--- | :--- | :--- |
| **Norms, Conv, Routers, Gates** (~60M) | 60 MB (`F32`/`BF16`) | `F32`/`BF16` (**60 MB**) | `F32`/`BF16` (**60 MB**) | Router/gate precision is hyper-sensitive |
| **QSA Attn + HC + Shared Exp + PLE** (~0.80B) | 800 MB (`S8_K`) | Per-ch `Q8_T16` (**800 MB**) | Per-ch `Q8_T16` (**800 MB**) | Protects full-attn retrieval, 4-stream HC & shared exp |
| **30× GDN Dense `qkv/z/out`** (`1.02B`) | 1,042 MB (`S8_K`) | Per-ch `Q8_T16` (**1,020 MB**) | `Q4_T16` + SpinQuant (**535 MB**, `-485 MB/tok`!) | `arXiv:2609.04098` proves GDN survives 4-bit w/ flat error plateau |
| **`lm_head`** (`508.6M`) | 520.5 MB (`S8_K`) | Hybrid `Q8` top-32K + `Q4` tail-216K (**295 MB**) | Hybrid `Q8` top-32K + `Q4` tail-216K (**295 MB**) | **`-225 MB/tok` (`-2.8 ms/step`)**, 0% quality loss on 99% active vocab |
| **`embed_tokens`** (`508.6M`) | Disk (`S8_K`) | Disk `Q8_G256` (**0 MB RAM**) | Disk `Q8_G256` (**0 MB RAM**) | `86 µs` `O_DIRECT` random read; free disk offload |
| **10,240 Routed Experts** (`32.21B`) | 11.34 GiB (`3.00 bpw`) | 2-codec `Q4_T16`/`Q8_T16` avg **4.45 bpw (`17.1 GiB`)** | 2-codec `Q4_T16`/`Q8_T16` avg **4.35 bpw (`16.7 GiB`)** | **0** sub-4-bit experts; GEMQ×STRP protects boundary layers & `W_dn` |
| **MTP Sidecar** (1L + 256 exp) | 358 MiB (`BF16→Q8`) | Pre-swizzled `Q4_T16` trunk+exp (**165 MiB**) | Pre-swizzled `Q4_T16` trunk+exp (**165 MiB**) | `-193 MiB` RAM, instant load, faster drafting |
| **Total Resident Weights** | **13.92 GiB** | **~19.4 GiB** (+0.6 GiB KV/GDN/scratch = **20.0 GiB**) | **~18.5 GiB** (+0.6 GiB = **19.1 GiB**) | Fits inside live `20.00 GiB` GTT / `memoryMax="20G"` *(leaves ~9 GiB OS RAM free)* |
| **Projected `B=1` Traffic / SOL (80 GB/s)** | `2.97 GB` / `26.9 tok/s` | `~2.92 GB` / `27.4 tok/s` (**`1,050–1,200+ tok/s` prefill**) | **`~2.35 GB` / `34.0 tok/s`** (**`~60–75+ tok/s` MTP**) | **Higher quality AND faster than `Compact-v3`** |

*(If a future >20 GiB pack is desired on this 32 GiB laptop, raising `ttm.pages_limit` + `memoryMax` to `22G` — optionally reclaiming `+1.5 GiB` more OS RAM by shrinking BIOS UMA VRAM `2 GiB → 512 MiB` — gives headroom up to ~21.5 GiB without desktop swapping.)*

---

## 5. Container Layout, 2 MiB Alignment, Auxiliary Metadata & Quantization Pipeline

1. **2 MiB Superpage Section Alignment:** Align Section 1 (dense trunk) and Section 4 (routed experts) to **2 MiB** file offsets so `KFD_IOC_ALLOC_MEM_FLAGS_GTT` / `MADV_HUGEPAGE` / future zero-copy `mmap` achieve `0%` GPU L2 TLB miss penalty (`KFD_AQL_DESIGN.md:134` proved 4 KiB unaligned drops BW `-12.6%`).
2. **STRP-Sorted Expert Slabs (`4 KiB` / `16 KiB` aligned):** Sort all 10,240 slabs globally across all 40 layers by `STRP` hotness. If a `>20 GiB` pack ever spills its coldest 5–10% experts to NVMe (`<0.8%` of hits), the hot 90% forms one contiguous 2 MiB-aligned GTT mapping while cold tail pages stream via 4T `O_DIRECT`. Within each slab:
   `[64 B-aligned SoA scales + fp16 inv_sxd[512]] [128 B-aligned pre-swizzled W_gu] [128 B-aligned pre-swizzled W_dn]`.
3. **Slim High-ROI Auxiliary Section:** Retain ONLY proven low-RAM/high-ROI metadata:
   - `embed_lookahead_L0_L5` (`3.07 MiB`, feeds `TierC` `ExpertCostModel`),
   - `expert_profile_strp` (`160 KiB`, slab ordering & hotness),
   - `lm_head_row_norms_fp16` (`485 KiB`, enables exact Cauchy-Schwarz branch-and-bound `lm_head` pruning per `PERF_RESEARCH.md` A3),
   - Optional domain-balanced `top64k_freq_ids` (`256 KiB` — unlike `Compact-v3`'s high-ID `[131K..248K)` non-ASCII skewed `top64k_screen_ids_i32`, calibrate on balanced code/prose/multilingual traffic!).
   - Drop unused `~59 MiB` lookahead tables and `67 MiB` redundant `dfly_screen_head_s4k` copy.
4. **End-to-End Quantization Pipeline:**
   1. **Offline Rotations:** Apply **SpinQuant** Cayley-optimized per-head $R_2$ (folded offline at 0% runtime cost) + **FWHT-128** block Hadamard rotation + per-channel MACaQ smoothing (stored as `fp16 inv_sxd`).
   2. **PTQ:** Layer-wise **Block-LDL (GPTQ)** + Hessian flip refinement over multi-domain calibration splits (code, tool-calling JSON, math, English, multilingual).
   3. **Global Bit Allocation (`GEMQ`):** Solve the global LP over Hessian sensitivity $H \times \text{STRP}$ activation mass across the 3 allowed pairs `(Q4,Q4)`, `(Q4,Q8)`, `(Q8,Q8)` to hit exact `18.5–19.4 GiB` resident weight budget with zero sub-4-bit weights.
   4. **Scale-QAT KL Distillation:** Gradient-checkpointed KL distillation against BF16 teacher top-256 logits tuning ONLY FP32 RMSNorms, HC scales, and super-scales (preserving Strata's proven QAT anti-loop/anti-drift gain without full-weight drift).
