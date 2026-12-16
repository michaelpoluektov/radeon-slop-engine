# Qwen4-Engine Architecture, Optimization & Custom-Checkpoint Audit

> **Status:** The dead-code/kernel cleanups (`3.97 MiB` binary, `672` kernels, `4` spills), `Q4RuntimeConfig` consolidation, zero-untracked `StaticPool` aliased scratch + post-`READY` host `operator new` guard (`Q4_TRAP_HOST_ALLOC=1`, `untracked_allocs=0 host_untracked_allocs=0`), GTT expert load, dynamic cost-benefit MTP (`M<=16`, opt-in `--mtp-tree`, `TierC` `ExpertCostModel`, adaptive `16K` sparse `S8_K` draft vocab replacing `build_head_q4`, zero-spill radix sampler, phase-dependent temperature), `B=2` parameterized AQL replay, and zero-ROCm direct `/dev/kfd` runtime have all landed (commits `6b46835`..`c8e9f8a`). See [BENCHMARK.md](BENCHMARK.md) for current measurements and historical commit pointers; Section 3 below remains the live specification for building ~18–21 GiB custom checkpoints.

Target hardware: **ThinkPad P14s AMD Gen 5** — Ryzen 7 PRO 8840HS / Radeon 780M (`gfx1103`, 12 CUs / 6 WGPs, Wave32, 64 KiB LDS/CU, 2 MiB L2, 80.0 GB/s DDR5-5600 UMA, 24 GiB hard `StaticPool`, `untracked_allocs=0`).
Baseline model: `Qwen4-35B-A3B-Compact-v3.strata` (15.26 GB, 40 layers: 30 GDN + 10 QSA, 256 experts top-8, PLE at layer 2 / `il=1`).
Future target: custom ~4.0–4.5 bpw quantized checkpoint (18–21 GiB, between Compact-v3 and Balanced-v3) inside the same 24 GiB `StaticPool`.

---

## 1. Additional Optimization Discovery

### 1.1 Explicit Verdicts on Candidate Mechanisms

| Mechanism | Verdict on gfx1103 | Evidence & Rationale |
|---|---|---|
| `STRATA_Q4_PACK_S8` | **DO NOT ENABLE** | On `__GFX11__`, wire `S8_K` kernels (`q4_hc.cu:1776`, `q4_gemv.cu:222,317`, `q4_moe_i8_direct.inc:52`) already use native `__attribute__((aligned(2))) uint32_t` loads (zero alignbyte penalty). Stream-packing costs 272 vs 262 B/256w (+3.82% DRAM BW, +91 MiB RAM) and sets `m.p = nullptr`, silently disabling `gemv_s8f_q8_halo`, `hc_read_fused_fn_q8`, `gemv2_swiglu_s8_q8_halo`, MTP `build_head_q4` (`q4_mtp.cu:1356`), and `k_i8_dir_wire` 1 MiB L2 tile swizzle. |
| `STRATA_HALO_Q4_PLE_SEED` | **DO NOT ENABLE as-is; prefer verify `ple_split`** | Compact-v3 Section 2 ships 256K hot rows (34.0 MiB `ple_hot_seed_q8_0`). Currently partial hits fall back to serial QD=1 `ple->read_row(...)` per miss (`q4_engine.cu:905-906`), disabling `ple_split` overlap (`:946`), and Q8_0 vs `PLE-Q4.gguf` IQ4_NL introduces precision drift vs golden. Higher-ROI 0.0-ULP win: enable `ple_split` overlap during MTP verify (`I.win_req`) by splitting `gwin_fused[N]` at `il=1` (hiding 100% of N=5 NVMe reads behind Layer 0 ~2.5 ms). |
| Eagle-2 16-node Tree Spec (`N=16`) | **NEGATIVE ROI at N=16; consider N=6–8 or `PLD=1`** | *Porting cost is small (~480 LOC)*: `q4_attn.cu:1232-1533`, `q4_mixers_fn.cu:687-736`, and `q4_spec.cu:239-377` already compile on HIP; `q4_gdn.cu:293-515` only needs `#if !defined(STRATA_USE_HIP)` lifted + BF16 state (~60 LOC), plus `q4_engine.cu` (~120 LOC) and `q4_mtp.cu` tree draft (~300 LOC). *Why N=16 loses on 80 GB/s UMA*: With 256 experts (top-8, 1.16 MiB avg), coupon-collector expert reads jump from ~1.35 GiB at `N=5` to ~3.6 GiB at `N=16` (+28 ms DRAM floor + multi-branch MTP draft → ~43–49 tok/s vs ~58–69 tok/s linear `K=4`). Only a compact `N=6..8` binary-branch tree (top-2 at low-confidence step 1–2) or `STRATA_HALO_Q4_PLD=1` suffix graft has positive ROI. |

### 1.2 High-ROI Speedups & Allocation Leak Findings

1. **BF16 router & GDN gates (`q4_model.cu:400-403`, `q4_router.cu`)**: Compact-v3 stores `mlp.gate` (40 MiB) and `in_proj_a/b` (7.5 MiB) in BF16, but HIP previously defaulted `bf16_gates=false` (comment targeted 700+ GB/s dGPUs). Keeping them BF16 saves **47.5 MiB/tok DRAM BW** (~0.6 ms/tok on 80 GB/s DDR5) and **47.5 MiB StaticPool RAM** at 0.0 ULP.
2. **60 redundant `quant_q8` launches/step (`q4_hc.cu:2102-2121`, `q4_mixers_fn.cu`)**: `gemv_s8f_q8_halo` re-quantizes `xr` on every call; sharing one `Q8Blk*` via `gemv_s8f_q8_pre_halo` across GDN `qkv+z` (30 layers) and Attn `q+k+v+ix_qk` (10 layers) removes 60 launches/step.
3. **Frequency-sorted Section 2 MTP screen head (`q4_mtp.cu:1363-1365,1407-1438`)**: Default gfx1103 `head_q4` slices naive token IDs `0..32767` (37.75 MiB), missing high-ID code/CJK tokens. Compact-v3 Section 2 includes frequency-sorted `top64k_screen_ids_i32` + `dfly_screen_head_s4k` (17.6 MiB at default `STRATA_HALO_Q4_SCREEN_ROWS=16384`). Routing `load_screen` through `StaticPool` and dispatching `S4_K` via `gemv_skf_q8_halo` cuts MTP draft head traffic ~2× while improving acceptance rate.
4. **Prefill split-K & small-row bugs on 12-CU gfx1103 (`q4_moe.cu:2223,2285`)**: `z_target=192` over-splits K on 12 CUs (should be ~24–48), adding extra `k_sum_z` DRAM passes; `!halo_q4_is_gfx1103` excluded `hc_pre.inject` (`rows=4`) from `k_halo_s8_rows_tok`, triggering 16×-padded FP16 WMMA + untracked `cudaMalloc`.
5. **Fused glue & graph trims**:
   - `q4_glue.cu:80` already implements fused `embed_fwht_hc_s8k` (unused by `q4_engine.cu:720-732`).
   - `q4_glue.cu:210-215` `ple_conv_add` updated to in-place per-channel shift (`H <= 16`), eliminating the 295 KiB D2D memcpy (landed in this branch).
   - `q4_engine.cu:1225` `sec("ple")` calls `cudaStreamSynchronize` 40×/tok (39 empty no-ops), inflating profiled PLE time.
   - `q4_engine.cu:1170-1179` launches `argmax_rows_q4` + `k_halo_finite97` eagerly outside decode `hipGraph`.
6. **`B=2` parallel decode & serve loop overhead**:
   - `q4_serve_batch.hpp:746` deferred per-token synchronous `save_slot_xlast(k, r)` to `DONE`/context-full transitions (landed in this branch; same optimization applies to `q4_serve.hpp:616`).
   - `q4_engine.cu:1251,1267` eager/batch path skips fused `moe_merge_inject_n` (40 extra launches + HBM passes per `B=2` step) and has no `hipGraph` capture; `q4_serve_batch.hpp:739` calls `forward_batch(..., B=1)` even with 1 active slot.
   - Hot-path host heap allocations: `q4_ple.cpp:64,89` (fixed via stack buffer in this branch), `q4_attn.cu:889` (`nbid(N)`), `q4_mixers_fn.cu:355,400` (`sts(B)`), `q4_engine.cu:1099` (`layers_here`).
7. **Untracked `cudaMalloc` audit & `StaticPool` observability gap**:
   - `StaticPool::untracked_allocs` (`mem_pool.cpp:178`) only counts post-seal `StaticPool::alloc()` calls, **not** raw `hipMalloc`/`cudaMalloc` calls — explaining why Phase 4 saw `untracked_allocs=0` while OS peak (16.37 GiB) exceeded Tracked Pool (14.78 GiB) by ~1.6 GiB.
   - Raw `cudaMalloc` sites identified and handed off to owning tracks: `q4_moe.cu:1401,1545-1550,1728-1729,2258-2260,2297,2337,2344,2389,2455-2457`, `q4_moe_i8_host.inc:20-21`, `q4_moe_halo.inc:417`, `q4_hc.cu:2069`, `q4_attn.cu:786`, `q4_mtp.cu:1094,1424-1429,1511`, `q4_spec_sample_gpu.cuh:37-48` (per-turn alloc/free!), `qsa.cu:568`, `qsa_select.cu:6014,6893`, `gdn_chunk.cu:477-479`.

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

## 3. Custom Quantized Checkpoint (~4.0–4.5 bpw, 18–21 GiB) Guide & Checklist

### 3.1 24 GiB `StaticPool` Memory Budget (20.0 GiB Custom Pack, ~4.35 bpw)

| Component | Size (GiB) | Notes |
|---|---:|---|
| Dense trunk (`embed_tokens` on disk, BF16 gates) | ~2.19 | Offloading 520 MiB `embed_tokens` via O_DIRECT LRU is mandatory |
| Routed experts (Section 4, ~4.35 bpw avg) | ~17.76 | 100% in `WeightsNonCoherent` (79.3 GB/s) |
| Engine activation & MoE scratch (`--chunk 1024`) | ~0.20 | Aliased `StaticPool` transient scratch (`193–203 MiB`); do **not** auto-bump to `CHUNK4K` on 18–21 GiB packs |
| Mixers (1 slot, 8K INT8 KV + 30 BF16 GDN states) | ~0.20 | Paged KV sized via `compute_kv_budget_bytes()` + Cached-`u_t` GDN |
| MTP drafter (Q8 trunk + 256M exp + adaptive 16K S8_K vocab + scratch) | ~0.38 | `0 MiB` head copy (`k_s8f_q8_halo_idx`); sized via `q4_mtp_reserve_mib_uma()` |
| **Total Resident Peak** | **~20.73** | **~3.27 GiB headroom** for longer KV (32K+) or transient Vision (`0 MiB` extra GPU scratch for `S<=4096`) |

### 3.2 Critical Pool Fixes (Landed / Coordinated in Phase 5)

1. **UMA `StaticPool` expert placement (`q4_tier.cu`, fixed in this branch)**: Previously `plan.vram_budget = freeb - reserve` demoted tail experts into coherent `HostControl` (~12% slower) while saving **0 bytes** of `StaticPool` (both arenas share the same 24 GiB cap). Under `global_pool().active()`, `load_experts()` now keeps 100% of experts in `WeightsNonCoherent` (unless `plan.vram_frac >= 0` explicitly requests a split) or fails cleanly with `OOM_POOL`.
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
  - [ ] `embed_tokens` must remain `S8_K` (262 B/sb hardcoded in `q4_model.cu:253,285`, `q4_engine.cu:377`, `q4_mtp.cu:1097`).
  - [ ] `lm_head`: keep `S8_K` for default adaptive `16K` sparse-indexed `k_s8f_q8_halo_idx` MTP drafting (`0 MiB` head copy), or provide Section 2 `dfly_screen_head_s4k` for opt-in `--mtp-screen`.
  - [ ] Other dense matrices (`q/k/v/o`, `ix_qk`, `qkv/z/out`, `sh_gate/up/down`): `S4_K`/`S5_K`/`S6_K`/`S8_K` supported via `dense_gemm` (prefill) and `gemv_skf_q8_halo` (decode/verify). Ensure `q4_engine.cu:794` guards `sh_gate.code == 8 && sh_up.code == 8` before calling `gemv2_swiglu_s8` (prevents silent corruption on non-`S8_K` shared experts).
  - [ ] HC weights (`hc_attn`, `hc_mlp`, `mixer`): keep `S8_K` to stay on fused `hc_read_fused_fn_q8` / `hc_read_prefill_halo` / `k_halo_s8_rows_tok` (non-`S8_K` falls back safely to unfused 9-kernel path).
- **Section 1 Telemetry & Section 2 Auxiliaries (`q4_tier.cpp`, `q4_main.cpp`)**:
  - [ ] `sq.expert_profile_strp`: either regenerate for the new slab sizes, copy Compact-v3's `sq.expert_profile_strp` (`q4_tier.cpp` now recomputes `p_hit / actual_body_bytes` automatically!), or omit it to fall back to `sq.rank_map` / expert-ID order.
  - [ ] Section 2 (`ple_hot_seed_*`, `top64k_screen_ids_i32`/`dfly_screen_head_s4k`): safely optional by default; only `--mtp-screen` fails hard if absent (`q4_main.cpp:475`), and `dfly_screen_head_s4k` must be `S4_K` (`q4_mtp.cu:1413`).
