# Strata Qwen4-35B-A3B Checkpoints: Provenance, Quantization Scheme & QAT Analysis

**Date:** 2026-12-13  
**Sources inspected directly:**
- Local checkpoint binaries in `refs/models/qwen4-35b-a3b/` (`Compact-v3.strata`, `MTP.strata`, `Vision.strata`, `PLE-Q4.gguf`)
- Remote HTTP Range inspection of `strata-engine/Qwen4-35B-A3B-Strata` (`Compact`, `Balanced`, `Balanced-v3`, `Ultra`, `MTP`, `MTP-ptq-e45bb9529f2e`)
- Strata engine & quantizer sources: `engine/src/q4lite/q4_codec.hpp`, `engine/src/quant/sk_codecs.cpp`, `refs/Strata/tools/squant/{codecs.py,hbm_quant.py,pipeline.py,scale_qat_train.py,sq64_deep_polish.py}`, `refs/Strata/terminal/strata_control/qwen4_family.py`, and `refs/qwen4-35b-a3b/HF_STRATA_README.md`.

---

## 1. Executive Answers

1. **Where do the `.strata` checkpoints come from?**  
   They are custom mixed-precision packs built by the Strata project (`strata-engine/Qwen4-35B-A3B-Strata`, Niko Veit / `Niko1221`) from Alibaba's official BF16 base model **`Qwen/Qwen4-35B-A3B`** (specifically snapshot `Qwen/Qwen4-35B-A3B-1202` for the trunk/experts/vision, and HF revision `e45bb9529f2e6c3f4c2c91984926a3e1619f296d` for the updated 2026-12-07 MTP sidecar). The PLE n-gram lookup tables (`PLE-Q4.gguf` / `PLE-Q8_0.gguf`) are standard `IQ4_NL` / `Q8_0` GGUF tables of `per_layer_token_embd.weight` (`160,003,086` rows, 11.52 GB / 21.76 GB).

2. **Do they drop or prune any experts?**  
   **No — zero experts are dropped or pruned in any tier.** Direct inspection of Section 3 (`StrataExpertEntry[10240]`) across **all five packs** (`Compact`, `Compact-v3`, `Balanced`, `Balanced-v3`, `Ultra`) confirms all **10,240 experts** (`40 layers × 256 experts/layer`) are present with `zero_bytes = 0` and valid 16 KiB-aligned weight slabs in Section 4.  
   *(In `Compact-v3`'s embedded `sq.expert_profile_strp` activation profile, 24 of 10,240 experts had `p_hit = 0.0` on the calibration corpus, yet they are still retained in full—merely assigned to the lowest-precision codec band and lowest VRAM residency priority.)*

3. **Did the authors fine-tune via QAT?**  
   **Yes — lightweight distillation-based QAT (not base-model re-pretraining), combined with Hessian-aware PTQ.**  
   - **Confirmed directly in the binary manifests and Hugging Face history:**
     - v2 packs (`Compact`, `Balanced`, `Ultra`, 2026-12-04) record `optimization_version: "v2_mass_wsp_plus_gentle_dp4_qat"`.
     - v3 packs (`Compact-v3`, `Balanced-v3`, 2026-12-10) record `optimization_version: "v3_antiloop_langdrift_wsp_qat"` (commit log: `".strata v3, QAT"`).
     - The model card explicitly states: *"Trained, not only rounded. The packs were made with quantization-aware training: the model was trained to work with the reduced precision."*
   - **How Strata's QAT works** (from Strata's published SQuant pipeline in `refs/Strata/tools/squant/{pipeline.py,scale_qat_train.py,sq64_deep_polish.py}` — note: the public repo ships the Hy4-Flash SQuant scripts rather than the exact Qwen4 v3 driver, so the Qwen4 v3-specific `antiloop`/`langdrift`/`wsp` loss terms are inferred from manifest tags + the shipped SQuant codebase):
     - **Stage 1 (PTQ):** Layer-by-layer BF16 teacher forward over multi-domain calibration splits to collect exact Hessians $H = X^T X$ and router activation frequencies (`STRP`), fold per-channel MACaQ smoothing scales ($S_{xd}$) + block Walsh-Hadamard rotations (**FWHT-128** on Qwen4), quantize each expert via **Block-LDL (GPTQ) + analytical Hessian flip refinement**, and allocate per-expert bit-widths by layer position and hit frequency.
     - **Stage 2 (Scale-QAT / Distillation Polish):** End-to-end gradient-checkpointed KL-divergence distillation against exact **BF16 teacher top-256 + tail log-probs** on multi-domain + chat/code/tool sequences. Rather than rewriting the full 35B weights from scratch, Strata's Scale-QAT optimizes the continuous FP32/scale parameters (RMSNorms, hyper-connection stream scales/bases, quantization/output scales, and optionally router/head alignment) with an L2 anchor to original weights so the quantized model matches the BF16 teacher distribution without overfitting.
     - **Why v3 (`v3_antiloop_langdrift_wsp_qat`) replaced v2 on Compact & Balanced:** The manifest tag (`antiloop_langdrift_wsp_qat`) and the codec floor upgrades (dropping 1.81-bit `S1.5` entirely from `Compact-v3`, dropping 3-bit `S3_K` entirely from `Balanced-v3`) show v3 specifically fixed repetition/looping and language-drift failure modes seen in ultra-low-bit v2 packs via a higher bit-width floor + targeted anti-loop/language-drift QAT distillation.
   - **Exception — Updated MTP Sidecar is pure PTQ:** While the original 2026-12-04 `Qwen4-35B-A3B-MTP.strata` was co-trained (`optimization_version: "anchored_dpace_3step_ttt_seam_polished"`), the current 2026-12-07 `Qwen4-35B-A3B-MTP-ptq-e45bb9529f2e.strata` (which is pinned by Strata 0.2.29+ and installed locally as `Qwen4-35B-A3B-MTP.strata`) explicitly carries `tag: "ptq_only_mtp1207"` — pure PTQ from Qwen's updated draft layer.
   - **Vision shard (`Qwen4-35B-A3B-Vision.strata`)** is **unquantized BF16** (all 333 tensors stored verbatim in `BF16`, 893 MB).

---

## 2. Container Layout & Quantization Scheme (`strata_v1.2`, `q4_lite`)

### 2.1 Binary Format (`strata_v1.2`, 16 KiB Page Alignment)
Every `.strata` v1.2 file has 6 sections aligned to `16,384 B` (`tile_layout_id = 1`):

| Section | Contents | `Compact-v3` Size | `Balanced-v3` Size |
| ---: | --- | ---: | ---: |
| **Sec 0** | Zstd-compressed JSON manifest (model config, tensor table, preknowing index) | 16 KiB | 16 KiB |
| **Sec 1** | **Dense trunk** (894 tensors: GDN, QSA, HC, shared experts, routers, `embed_tokens`, `lm_head`, norms, `sq.*` metadata) | **2.921 GB** (2.721 GiB) | **2.921 GB** (2.721 GiB) |
| **Sec 2** | **Preknowing / auxiliary hints** (lookahead tables, 64K draft screen head `S4_K`, hot PLE Q8_0 seed) | **0.169 GB** (0.157 GiB) | **0.169 GB** (0.157 GiB) |
| **Sec 3** | **Expert directory** (`10,240 × 32 B` `StrataExpertEntry`: `gu_code_id`, `dn_code_id`, slab offset/size) | 320 KiB | 320 KiB |
| **Sec 4** | **Routed experts** (`10,240` slabs, 16 KiB aligned, ordered by `STRP_marginal_hit_per_byte`) | **12.172 GB** (11.336 GiB) | **21.779 GB** (20.283 GiB) |
| **Sec 5** | Self-check / verification metadata | 48 KiB | 48 KiB |
| **Total** | | **15.263 GB** | **24.870 GB** |

### 2.2 Pre-Quantization Transforms: FWHT-128 & MACaQ Smoothing (`S_xd`)
Before quantizing any `S_K` matrix, Strata suppresses activation/weight outliers using two runtime-exact transforms:
1. **128-wide Block Walsh-Hadamard Transform (`fwht_block: 128`, normalized by $1/\sqrt{128} \approx 0.08838835$):**  
   Weights of `embed_tokens`, `lm_head`, dense `S8_K` projections, and all routed experts (`W_gu`, `W_dn`) are stored pre-rotated in the FWHT-128 domain ($W' = W H_{128}$). At inference, activations are rotated on the fly (`fwht128`) before the dot product—spreading outlier channels across 128 coordinates so low-bit quantizers see near-Gaussian weights.
2. **Per-expert MACaQ intermediate smoothing (`fp16 S_xd[512]`):**  
   Each routed expert slab begins with a 512-element `fp16` diagonal smoothing vector `S_xd` (`1,024 B`) applied between SwiGLU and `W_dn` (verified non-trivial in `Compact-v3` expert 0: `min=0.7275, max=1.6426, mean=1.0106`).

### 2.3 The `S_K` Super-Block Codec Family (`engine/src/q4lite/q4_codec.hpp`)
Every quantized weight row is divided into **256-weight super-blocks**, each consisting of a **6-byte header** (`fp16 D` super-scale + `4 × uint8 u[0..3]` sub-scales, one per 64-weight sub-group) plus packed weight payload:

$$\text{eff\_scale}_g = D_{\text{fp16}} \cdot \frac{u_g}{255}, \qquad \hat{w}_i = q_i \cdot \text{eff\_scale}_{\lfloor i / 64 \rfloor}$$

| `code_id` | Name | Bytes / 256 w | Eff. bpw | Encoding Details |
| ---: | --- | ---: | ---: | --- |
| `1` | **`S1.5`** | 58 B | **1.8125** | Base-3 ternary ($q \in \{-1, 0, +1\}$), 5 trits packed per byte (243/256 states); **dropped in v3** |
| `2` | **`S2_K`** | 70 B | **2.1875** | Uniform 2-bit symmetric half-integer: $q = b - 1.5 \in \{-1.5, -0.5, +0.5, +1.5\}$ |
| `7` | **`S2_E8P`** | 70 B | **2.1875** | **8D E8P vector lattice codebook** (QuIP#-style): `32 × uint16` per 256 weights; each `uint16` packs an 8-bit index into a fixed `256 × 8` magnitude table (`sq.e8p_tables`, values in $\{0,1,2,3,4\}$) + an 8-bit sign mask (1 bit/weight) |
| `3` | **`S3_K`** | 102 B | **3.1875** | Uniform 3-bit symmetric half-integer: $q = b - 3.5$ |
| `4` | **`S4_K`** | 134 B | **4.1875** | Uniform 4-bit symmetric half-integer: $q = b - 7.5$ |
| `5` | **`S5_K`** | 166 B | **5.1875** | Uniform 5-bit symmetric half-integer: $q = b - 15.5$ |
| `6` | **`S6_K`** | 198 B | **6.1875** | Uniform 6-bit symmetric half-integer: $q = b - 31.5$ |
| `8` | **`S8_K`** | 262 B | **8.1875** | Symmetric signed `int8` ($q \in [-127, 127]$); used for **all dense trunk matrices** |

### 2.4 Dense Trunk Precision (`Section 1`, Identical Across Compact-v3 & Balanced-v3)
All critical dense paths are protected at **8-bit (`S8_K`), `BF16`, or `F32`** — compression is concentrated almost entirely in the 10,240 routed experts:

| Component | Tensors | Size (MB) | Formats |
| --- | ---: | ---: | --- |
| GDN mixers (30 layers) | 270 | 1,042.05 | `90 S8_K`, `60 BF16`, `120 F32` (conv/norms/A_log/dt_bias) |
| `lm_head.weight` | 1 | 520.48 | `S8_K` (GPU resident) |
| `embed_tokens.weight` | 1 | 520.48 | `S8_K` (manifest marks `residency: "host_ddr5_pinned"`; offloaded to NVMe in our engine) |
| Hyper-connections (81 blocks) | 323 | 353.04 | `242 S8_K`, `81 F32` norms |
| QSA attention (10 layers) | 90 | 292.46 | `50 S8_K`, `40 F32` |
| Shared experts (40 layers) | 160 | 128.94 | `120 S8_K` (`gate`/`up`/`down`), `40 BF16` (`shared_expert_gate`) |
| MoE routers (40 layers) | 40 | 41.94 | `40 BF16` |
| PLE projections (layer 2) | 6 | 21.69 | `2 S8_K`, `4 F32` |
| `sq.*` metadata (`e8p_tables`, `STRP`, `rank_map`) | 3 | 0.19 | `U8`, `BIN`, `I16` |

---

## 3. Exact Per-Pack Comparison (All 5 Published Packs)

Verified directly from Section 0 manifests and Section 3 (`StrataExpertEntry[10240]`) of each file on `strata-engine/Qwen4-35B-A3B-Strata`:

| Pack | File Size | `optimization_version` | Avg Expert bpw (unpadded) | Experts Present / Dropped | Exact `(gate_up / down)` Expert Codec Distribution (10,240 total) | Published BF16 Parity (v2 card)* |
| --- | ---: | --- | ---: | :---: | --- | --- |
| **`Compact` (v2)** | 11.49 GB | `v2_mass_wsp_plus_gentle_dp4_qat` | **2.114** | 10,240 / **0** | `S1.5/S1.5`: 6,560 (64.1%) · `S2_E8P/S2_E8P`: 2,576 (25.2%) · `S3_K/S4_K`: 784 (7.7%) · `S4_K/S4_K`: 320 (3.1%) | 89.29% top-1, KL 0.213 |
| **`Compact-v3`** *(current)* | **15.26 GB** | **`v3_antiloop_langdrift_wsp_qat`** | **3.005** | 10,240 / **0** | `S2_E8P/S2_E8P`: 1,536 (15.0%) · `S2_E8P/S3_K`: 3,808 (37.2%) · `S3_K/S3_K`: 2,016 (19.7%) · `S3_K/S4_K`: 1,408 (13.8%) · `S4_K/S4_K`: 768 (7.5%) · `S4_K/S5_K`: 704 (6.9%) | *(v3 improves on v2; card still lists v2 table)* |
| **`Balanced` (v2)** | 22.64 GB | `v2_mass_wsp_plus_gentle_dp4_qat` | **4.836** | 10,240 / **0** | `S3_K/S4_K`: 2,400 · `S4_K/S5_K`: 4,320 · `S5_K/S6_K`: 1,120 · `S6_K/S6_K`: 1,680 · `S6_K/S8_K`: 720 | 96.79% top-1, KL 0.0266 |
| **`Balanced-v3`** *(future)* | **24.87 GB** | **`v3_antiloop_langdrift_wsp_qat`** | **5.391** | 10,240 / **0** | `S4_K/S4_K`: 1,664 (16.3%) · `S4_K/S5_K`: 784 (7.7%) · `S5_K/S5_K`: 3,328 (32.5%) · `S5_K/S6_K`: 1,568 (15.3%) · `S6_K/S6_K`: 1,664 (16.3%) · `S6_K/S8_K`: 1,232 (12.0%) | *(higher than v2; no sub-4-bit experts)* |
| **`Ultra` (v2)** | 28.08 GB | `v2_mass_wsp_plus_gentle_dp4_qat` | **6.188** | 10,240 / **0** | `S4_K/S5_K`: 2,640 · `S5_K/S6_K`: 640 · `S6_K/S6_K`: 4,560 · `S8_K/S8_K`: 2,400 | 97.62% top-1, KL 0.0134 |
| **`MTP` (2026-12-04)** | 0.375 GB | `anchored_dpace_3step_ttt_seam_polished` | 2.648 | 256 / **0** | `S2_E8P/S3_K`: 208 · `S3_K/S3_K`: 48 (co-trained on old draft layer) | — |
| **`MTP-ptq` (2026-12-07)** *(local)* | 0.375 GB | `ptq_only_mtp1207` | 2.648 | 256 / **0** | `S2_E8P/S3_K`: 208 · `S3_K/S3_K`: 48 (PTQ of Qwen rev `e45bb952`) | — |

### Layer-Stratified & Frequency-Aware Bit Allocation in `Compact-v3`
`Compact-v3` applies a two-zone layer policy (protecting early and late layers + giving `down_proj` higher precision than `gate_up_proj`):
- **16 sensitive boundary layers (`L0–L3` and `L28–L39`):** ZERO 2-bit `down_proj` experts! Per layer:
  - 44 hottest experts → `S4_K / S5_K` (~4.52 bpw)
  - 88 mid experts → `S3_K / S4_K` (~3.52 bpw)
  - 124 cold experts → `S2_E8P / S3_K` (~2.52 bpw)
- **24 middle layers (`L4–L27`):** Per layer:
  - 32 hottest experts → `S4_K / S4_K` (~4.19 bpw)
  - 84 warm experts → `S3_K / S3_K` (~3.19 bpw)
  - 76 cool experts → `S2_E8P / S3_K` (~2.52 bpw)
  - 64 coldest experts → `S2_E8P / S2_E8P` (~2.19 bpw)

---

## 4. Relevance to Our 20 GiB GTT `qwen4-engine` Roadmap (`Balanced-v3` & Custom Packs)

The embedded `sq.expert_profile_strp` hit-mass curve in `Compact-v3` (ranked by `STRP_marginal_hit_per_byte`, `p_hit` ranging from `0.0` to `0.37824`, median `0.0202`):
- **50% of expert bytes** capture **80.16%** of all routed expert activations
- **70% of expert bytes** capture **93.07%** of activations
- **90% of expert bytes** capture **99.23%** of activations

For our future **20.00 GiB GTT ceiling** (`29.02 GiB` OS RAM, `2.00 GiB` BIOS UMA VRAM, `ttm.pages_limit=5242880` / `memoryMax="20G"`):
- Resident `Balanced-v3` trunk without `embed_tokens` (offloaded to NVMe) = `2.721 - 0.485` = **2.236 GiB**.
- All 10,240 `Balanced-v3` experts = **20.283 GiB**; holding **~80–85% (~16.2–17.2 GiB)** resident inside a `20.00 GiB` GTT / `StaticPool` cap leaves **~0.8–1.5 GiB** for KV pages + GDN slots + scratch + MTP, while **~96–98%** of routed expert hits stay in RAM and the coldest tail reads from our **3.47 GB/s NVMe** (~0.6 ms per rare cold expert slab). Alternatively, a custom `gfx1103`-native `4.35–4.45 bpw` pack (~18.5–19.4 GiB weights, 100% resident with zero spill) fits natively inside `20.00 GiB` — see [CUSTOM_QUANT_DESIGN.md](CUSTOM_QUANT_DESIGN.md).
