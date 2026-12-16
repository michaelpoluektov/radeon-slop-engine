# Qwen4-Engine Architecture, Optimization & Custom-Checkpoint Audit

> **Status:** Dead-code/kernel cleanups, Phase-2 performance-model kernel unification, and Stage-2 `-g11opt` integration + full pre-repack legacy GPU runtime removal (`5a78c1a`: **`3.7 MiB`** binary, **`787.0 KiB`** `.hip_fatbin`, **`474`** GPU kernels across `33` TUs, **`2,130.9 KiB`** `.text`, **`0` spills**, max VGPR **`128`**, max TU **`7.99 s`**), `Q4RuntimeConfig` consolidation, zero-untracked `StaticPool` aliased scratch + `4 MiB` fixed streaming snapshot buffer + post-`READY` host `operator new` guard (`Q4_TRAP_HOST_ALLOC=1`, `untracked_allocs=0 host_untracked_allocs=0`), 2 MiB-aligned GTT expert load, dynamic cost-benefit MTP (`M<=16`, non-regressive opt-in `--mtp-tree`, `TierC` `ExpertCostModel`, in-place GPU `24K Q4_G64` adaptive draft head + `Q4AVEMA2` Global EMA, fused `lm_head` Stage-1 Top-K + exact Cauchy-Schwarz pruning, multi-queue `I.s_ovl` `commit || refresh` overlap, zero-spill radix sampler, phase-dependent temperature), lossless `tools/strata_repack` / `scripts/fetch_checkpoint.py`, `B=2` parameterized AQL replay, and zero-ROCm direct `/dev/kfd` runtime have all landed. See [BENCHMARK.md](BENCHMARK.md) for current Stage-2 measurements (`5a78c1a`), [SPEC.md](SPEC.md) for the clean-room rewrite specification, Section 3 below for Strata-compatible ~18–20 GiB pack invariants, and [CUSTOM_QUANT_DESIGN.md](CUSTOM_QUANT_DESIGN.md) for the future `gfx1103`-native 2-codec custom checkpoint format (`Q4_T16`/`Q8_T16`, `TILE_16x64_W32`).

Target hardware: **ThinkPad P14s AMD Gen 5** — Ryzen 7 PRO 8840HS / Radeon 780M (`gfx1103`, 12 CUs / 6 WGPs, Wave32, 64 KiB LDS/CU, 2 MiB L2, 80.0 GB/s DDR5-5600 UMA, `29.02 GiB` OS RAM + `2.00 GiB` BIOS VRAM, `20.00 GiB` TTM GTT ceiling / `18.0 GiB` default `StaticPool`, `untracked_allocs=0`).
Baseline model: `Qwen4-35B-A3B-Compact-v3-g11opt.strata` (15.39 GB repacked lossless `S8_K_T16` + `inv_sxd` + `F32` HC inject + CS `lm_head` proxy + 2 MiB Sec 1/4 alignment; 40 layers: 30 GDN + 10 QSA, 256 experts top-8, PLE at layer 2 / `il=1`).
Future target: custom ~4.35–4.55 bpw quantized checkpoint (`18.5–20.0 GiB`, between Compact-v3 and Balanced-v3) inside the host's `20.00 GiB` GTT / cgroup cap.

---

## 1. Historical Optimization Audit & Resolution Status

### 1.1 Explicit Verdicts on Candidate Mechanisms

| Mechanism | Verdict on gfx1103 | Evidence & Resolution |
|---|---|---|
| `STRATA_Q4_PACK_S8` | **REMOVED** | Legacy host stream-packing (`build_packed_s8`, `q4_gemv.{cu,hpp}`, un-swizzled dense `S8_K`) was superseded by offline lossless `S8_K_T16` (`tile_layout_id=2`) repacking (`strata_repack`) and deleted from the runtime in Stage 2 (`3428b97`). |
| `STRATA_HALO_Q4_PLE_SEED` | **DO NOT ENABLE (`win_ple_split` LANDED)** | Compact-v3 Section 2 ships 256K hot rows (`34.0 MiB` `ple_hot_seed_q8_0`), whose partial misses fell back to serial QD=1 `ple->read_row(...)` and introduced Q8_0 vs `PLE-Q4.gguf` IQ4_NL drift. Instead, `win_ple_split` overlap during MTP verify was implemented and enabled by default (hiding NVMe PLE reads behind Layer 0). |
| Eagle-2 Tree Spec (`N=16` vs `N=6..8` + Suffix Graft) | **OPT-IN `--mtp-tree` + DYNAMIC `M<=16` LANDED** | Implemented in Commit 3 (`eb59d66`) via HLD-DFS branching trees (`--mtp-tree`) + `DynamicMtpPolicy` (Dinkelbach cost-benefit frontier expansion using `TierC` `ExpertCostModel`) + mid-tree suffix grafting (`graft_suffix_chain`). Bare `--mtp` defaults to dynamic linear (`--no-mtp-tree`) while `--mtp-tree` remains opt-in for high-entropy / branching workloads. |

### 1.2 Historical Speedup & Allocation Audit Items (All Landed)

1. **[LANDED] BF16 router & GDN gates:** Defaulted `bf16_gates=true` on HIP, saving **47.5 MiB/tok DRAM BW** (~0.6 ms/tok) and **47.5 MiB StaticPool RAM** at 0.0 ULP.
2. **[LANDED] Shared `Q8Blk*` input quantization (`xr_i8` reuse):** Eliminated 60 redundant `quant_q8` launches/step across GDN `qkv+z` (30L) and Attn `q+k+v+ix_qk` (10L).
3. **[REMOVED / SUPERSEDED BY IN-PLACE GPU `Q4_G64` ADAPTIVE HEAD] Section 2 MTP screen head:** Legacy `--mtp-screen` (`dfly_screen_head_s4k`) was superseded by the adaptive `M=24,576` draft vocab + `Q4AVEMA2` Global EMA + in-place GPU `24K Q4_G64` shadow head (`25.5 MiB`, `-48%` head BW/step) and deleted in Stage 2 (`3428b97`).
4. **[LANDED] Prefill split-K & small-row dispatch on 12-CU `gfx1103`:** Fixed `z_target` over-splitting and small-row `hc_pre.inject` dispatch, eliminating 16×-padded FP16 WMMA and untracked allocations (now governed analytically by `pm_dispatch.hpp` in Phase 2).
5. **[LANDED] Fused glue & graph trims:** Wired fused `embed_fwht_hc_s8k`, in-place `ple_conv_add` (`-295 KiB` D2D), removed redundant `sec("ple")` syncs, and folded `argmax_rows_q4` / radix sampler cleanly into verify execution.
6. **[LANDED] `B=2` parallel decode & serve loop overhead:** Deferred `save_slot_xlast`, added parameterized `B=2` AQL graph replay + fused `moe_merge_inject_n`, eliminated hot-path `std::vector` heap allocations (`FixedVec`/`FixedRing` + `Q4_TRAP_HOST_ALLOC=1`), and routed `B=1` `DECODE` under `--parallel 2` to honor `cmd.spec` in Phase 2.
7. **[LANDED] Untracked `cudaMalloc` & host allocation audit:** Migrated all legacy raw `cudaMalloc` sites (`q4_moe.cu`, `q4_hc.cu`, `q4_attn.cu`, `q4_mtp.cu`, `q4_spec_sample_gpu.cuh`, `qsa*.cu`, `gdn_chunk.cu`) into `StaticPool` and added the global post-`READY` `operator new` trap (`Q4_TRAP_HOST_ALLOC=1`), certifying `untracked_allocs=0 host_untracked_allocs=0` end-to-end.

---

## 2. Code Quality, Dead-Code Cleanup & Maintainability Plan

Total engine source before cleanup: **80,957 LOC** across 187 files, of which **~24,000+ LOC** are unreachable on `gfx1103` HIP.

### 2.1 Completed in Phase 5a (Strictly 0-Caller Removals)

Removed from `engine/CMakeLists.txt` and deleted (~1,600 LOC):
- `engine/src/ling32/ling32_moe_tc.cu` (380 LOC, 0 callers)
- `engine/src/kernels/cuda/native_qsa_score.cu` + `include/strata/kernels/native_qsa_score.hpp` (217+ LOC, 0 callers)
- `engine/src/kernels/cuda/qsa_pattn.cu` + `include/strata/kernels/qsa_pattn.hpp` (475+ LOC, 0 callers)
- `engine/src/kernels/cuda/kv_stream.cu` (385 LOC, 0 callers; `kv_stream.hpp` retained for shared `KvHostPools`/`KvFormat` types)
- `engine/src/kernels/cuda/s26_tsum.cuh` (72 LOC, never included)
- Dead NVIDIA DFlash2 reserve code + tests in `q4_mtp_reserve.hpp` & `q4_mtp_reserve_test.cpp` (~75 LOC)
- Fixed `q4_serve_batch.hpp:31` stale `engine=strata-q4-lite-serve-0 ... backend=cuda` → `engine=qwen4-engine-serve-0 ... backend=hip`.

### 2.2 Deferred Phase 5b Cleanup Inventory (Post-Merge)

These files/blocks are 100% dead on `gfx1103` HIP but still referenced by `#include` or active TUs across parallel branches — clean them after Phase 5 integration:
1. **HIP-dead headers (~1,375 LOC)**: `q4_sublayer_mega.cuh` (706 LOC, returns `false` on HIP), `q4_moe_unified_prefill.cuh` (466 LOC, `#if !STRATA_USE_HIP`), `q4_hc_bf16_prefill.cuh` (193 LOC, `#if !__HIPCC__`), `q4_gdn_tc.cu` (10 LOC stub once `q4_gdn.cu` drops `gdn_tc_scan`).
2. **Legacy multi-model / CUDA TU bloat (~18k+ LOC)**:
   - `src/ling32/ling32_layers.cu` (1,859 LOC): only **2 of 26** functions called (`argmax_rows`, `gemv2_swiglu_s8`); ~1,700 LOC are dead Ling-32B MLA/KDA/ALFLB/MoE kernels.
   - `src/kernels/cuda/verify_kernels.cu` (3,896 LOC): only **5 of 58** functions called (`argmax_rows`, `gather_rows`, `gdn_conv_commit`, `gdn_conv_l2_multi`, `gdn_step_norm_multi`).
   - `src/kernels/cuda/qsa_select.cu` (7,034 LOC, 17/33 unused + 103 CUDA/RDNA1-2-4 blocks), `qsa_prompt_attn.cu` (3,854 LOC, only `qsa_prompt_attn_batch` called + 101 SM/RDNA2/gfx12 blocks), `qsa_decode_attn.cu` (2,262 LOC incl. RX 6700 / Turing), `qsa.cu` (867 LOC, 4/17 called).
   - `q4_hc.cu` (~450 LOC Blackwell/RDNA2), `q4_moe.cu` + `q4_moe_i8_dev.inc` (~900 LOC CUDA/Volta/RDNA2 + dead `k_i8_dir_wire_halo`/`k_i8_dir_s8`), duplicate tree PLE kernels in `q4_spec.cu:40` vs `:240`.
3. **Non-target architecture headers (~1,150 LOC)**: `include/strata/core/{sm120_series,sm75_series,nv8211,bw_dense_defaults,gfx12_platform_defaults,amd_community,emulate,dispatch_stats,q4_opt}.hpp`, `include/strata/kernels/pdl.hpp`, `include/strata/hip_compat/dp4a_rdna1.hpp`.

### 2.3 Concrete Maintainability Wins (Zero Hot-Path / Test-LOC Regression)

- **Consolidate 5 env-switch systems** (`q4_halo.hpp`, `q4_arch_switches.hpp`, `strata/core/q4_arch_switch.hpp`, `strata/core/halo_env.hpp`, `strata/core/q4_opt.hpp`) into one immutable `Q4RuntimeConfig` parsed once at startup and passed by `const&` (eliminating scattered `std::getenv` + per-TU `static const` caches).
- **Extract live symbols from `ling32_layers.cu` (2 funcs) and `verify_kernels.cu` (5 funcs)** into lean `gfx1103` TUs — removes ~40% of HIP GPU compile workload while preserving hot-path inlining.
- **Add a debug/bench `hipMalloc` audit guard** (e.g., `LD_PRELOAD` or build-flag wrapper counting raw `hipMalloc`/`hipHostMalloc` outside `StaticPool`) so `untracked_allocs=0` truly certifies zero raw driver allocations.

---

## 3. Custom Quantized Checkpoint (~4.0–4.5 bpw, 18–20 GiB) Strata-Compatible Checklist

*(For a clean break from Strata `S_K` to a `gfx1103` INT8-WMMA-native 2-codec pre-swizzled format, see [CUSTOM_QUANT_DESIGN.md](CUSTOM_QUANT_DESIGN.md). The table below covers packs targeting the existing `.strata` v1.2 loader within the live host's **`20.00 GiB` TTM GTT / systemd `memoryMax`** cap.)*

### 3.1 `20.00 GiB` GTT `StaticPool` Memory Budget (~18.8 GiB Strata Pack, ~4.10 bpw)

| Component | Size (GiB) | Notes |
|---|---:|---|
| Dense trunk (`embed_tokens` on disk, BF16 gates) | ~2.19 | Offloading `496.4 MiB` (`520.48 MB`) `embed_tokens` via `O_DIRECT` LRU is mandatory |
| Routed experts (Section 4, ~4.10 bpw avg) | ~16.60 | 100% in `WeightsNonCoherent` (76.4–79.7 GB/s non-coherent GTT) |
| Engine activation & MoE scratch (`--chunk 1024`) | ~0.20 | Aliased `StaticPool` transient scratch (`193–203 MiB`) + `4 MiB` fixed streaming `snap_buf` |
| Mixers (1 slot, 16K–32K INT8 KV + 30 BF16 GDN states) | ~0.25–0.40 | Paged KV sized via `compute_kv_budget_bytes()` + Cached-`u_t` GDN |
| MTP drafter (`Q4_G64` trunk default + 256M exp + adaptive `24K` S8_K vocab + `Q4AVEMA2` slab) | ~0.37 | `0 MiB` head copy (`k_s8f_q8_halo_idx`); sized via `q4_mtp_reserve_mib_uma()` |
| **Total Resident Peak** | **~19.6–19.8** | Fits inside the host's **`20.00 GiB` TTM GTT / `memoryMax="20G"`** ceiling (raise `ttm.pages_limit` + `memoryMax` to `22G` if targeting `>20 GiB` packs; host has `29.02 GiB` OS RAM!) |

### 3.2 Critical Pool Fixes (Landed)

1. **UMA `StaticPool` expert placement (`q4_tier.cu`):** Under `global_pool().active()`, `load_experts()` keeps 100% of experts in `WeightsNonCoherent` (instead of demoting tail experts into coherent `HostControl`, which saved 0 bytes of `StaticPool` while losing ~12% BW) or fails cleanly with `OOM_POOL`.
2. **KV-before-experts sizing (`q4_radix_arena.hpp`, fixed in this branch + `q4_main.cpp`)**: `Q4Engine::init()` runs before `load_experts()`. `StrixRadixPagedArena::compute_kv_budget_bytes()` + strict page-table/alignment overhead accounting and `StaticPool` clamping prevent large `--max-ctx` from starving 18–21 GiB experts.
3. **MTP reserve over-estimation (`q4_mtp_reserve.hpp`, fixed in this branch)**: Lowered `kHaloLazyPerTokenMib` (`0.5 -> 0.15`) and added `q4_mtp_reserve_mib_uma()` so chunk 1024 reserves ~1.1–1.4 GiB instead of 1.9–4.9 GiB.

### 3.3 Custom Checkpoint Pack & Engine Compatibility Checklist

When authoring or loading a custom `.strata` checkpoint (~4.0–4.5 bpw), verify every invariant below:

- **Container & Slab Layout (`q4_file.cpp:33,109-125`)**:
  - [ ] Use `.strata` `Page16K` layout (section table at `0x20`, 16 KiB aligned sections).
  - [ ] Every expert slab in Section 4 must be 16 KiB aligned, padded by `< 16 KiB`, with zero gaps/overlaps (`sum(body_bytes) == section_bytes(4)`).
  - [ ] Every expert slab begins with `fp16 S_xd[I_moe]` MACaQ scaling header (`dn_offset == 2 * I_moe + sb_gu * sk_bytes(gu_code)`). If MACaQ is disabled, emit all-`1.0` fp16 values for `S_xd`.
- **Rotation (`q4_manifest.hpp`)**:
  - [ ] Engine assumes `FWHT-128` unconditionally on all `S_K` dense/expert weights and `embed_tokens`/`lm_head`, and unrotated domain on `BF16` weights (`mlp.gate`, `in_proj_a/b`, `shared_expert_gate`). Do not alter `fwht_block` from 128 without updating `q4_manifest.hpp` and `fwht128` call sites.
- **Expert Codecs (`q4_moe.cu`, `q4_engine.cu:77`)**:
  - [ ] Supported WMMA + Q8 decode/verify codes: `1 (S1.5)`, `3 (S3_K)`, `4 (S4_K)`, `5 (S5_K)`, `6 (S6_K)`, `7 (S2_E8P)`, `8 (S8_K)`.
  - [ ] **Trap**: `S2_K` (code 2) is excluded from `tc_codes_ok` (`q4_engine.cu:77`, `q4_moe.cu:1681`) — avoid `S2_K` (use `S2_E8P` code 7 instead), or add code 2 to `tc_codes` / `tc8_go` before shipping an `S2_K` pack.
  - [ ] **Trap**: If using a custom E8P codebook in Section 1 `sq.e8p_tables`, ensure `q4_model.cu` loads it via `gpu::moe_set_e8p_table()` (otherwise `q4_moe.cu:1434` falls back to default `build_e8p_codebook()`).
- **Dense Trunk Codecs (`q4_model.{hpp,cu}`, `q4_engine.cu`, `q4_mtp.cu`)**:
  - [ ] Repack once with `scripts/fetch_checkpoint.py --from-local <dir> --out-dir <dir> --pack compact-v3 --out-suffix g11opt --verify` (or `strata_repack`): `qwen4-engine` enforces `tile_layout_id == 2` (`S8_K_T16`), `sxd_is_inv == true`, `F32` HC `block_inject_weight`, and 2 MiB Section 1/4 alignment.
  - [ ] `embed_tokens` remains row-major `S8_K` (262 B/sb, disk-offloaded via `EmbedDiskStore` + `O_DIRECT` LRU).
  - [ ] `lm_head`: `S8_K_T16` (+ optional Section 2 lossless Cauchy-Schwarz `Q4_G256` proxy + FP16 error norms) feeds both fused target Stage-1 Top-K/argmax and the in-place GPU `24K Q4_G64` MTP draft head.
  - [ ] Other dense matrices (`q/k/v/o`, `ix_qk`, `qkv/z/out`, `sh_gate/up/down`): `S8_K_T16` (default) or `S4_K`/`S5_K`/`S6_K` via `dense_gemm` (prefill) and `gemv_s8t16_q8_pre_halo`/`gemv_skf_q8_halo` (decode/verify).
  - [ ] HC weights (`hc_attn`, `hc_mlp`, `mixer`): `S8_K_T16` (`w_down`/`w_up`) + exact `F32` (`w_inj`), running native direct-register `S8_K_T16` WMMA in prefill and 8-row/4-row Q8 `v_dot4` in decode/verify.
- **Section 1 Telemetry & Section 2 Auxiliaries (`q4_tier.cpp`, `q4_main.cpp`)**:
  - [ ] `sq.expert_profile_strp`: either regenerate for the new slab sizes, copy Compact-v3's `sq.expert_profile_strp` (`q4_tier.cpp` recomputes `p_hit / actual_body_bytes` automatically), or omit to fall back to `sq.rank_map` / expert-ID order.
  - [ ] Section 2 (`embed_lookahead_L0_L5_s8k`, `lm_head_cs_q4_proxy`, `lm_head_cs_err_norms_fp16`): optional; legacy `--mtp-screen` / `dfly_screen_head_s4k` has been removed.
