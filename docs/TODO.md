# Engine

- [x] Get rid of `ROCm` runtime (direct `/dev/kfd` + HSA AQL backend, **`3.64 MiB`** binary, **`755.0 KiB`** `.hip_fatbin`, **`506`** GPU kernels across 34 TUs, **`0` spills**, max VGPR `128`, max TU `7.28 s`, 5 `DT_NEEDED` libs, zero-ROCm Nix closure)
- [x] RAM usage reduction (`14.04 GiB` plain 8K / `14.16 GiB` `B=2` 8K / `14.41 GiB` MTP 8K / `14.75 GiB` MTP 32K default; `F1–F8` scratch aliasing `-130 MiB`, adaptive sparse `S8_K` draft vocab `-65 MiB`, fixed `4 MiB` streaming snapshot buffer `kSnapChunkBytes`, RecoverSSM Cached-`u_t` `-3.8 MiB`, Vision host peak `883 → 41 MiB`, MTP Sec4 `-492 MiB`, `untracked_allocs=0 host_untracked_allocs=0` via `Q4_TRAP_HOST_ALLOC=1`)
- [x] Eliminate 16.1% cold-load stall (`6.4–12.5 s → 0.52 s`; total cold load `5.2–6.1 s` via non-coherent GTT experts + `2×32 MiB` async GPU blit + persistent `DirectIoThreadPool`)
- [x] Wire in native Rust harness (`chardx`, `LOAD_PROGRESS` IPC, KV/GDN snapshots, engine-dictated defaults)
- [x] Prefix caching across turns (`previous_response_id` delta prefill + SQLite/KV/GDN state store)
- [x] `B=2` parallel decode optimization (parameterized AQL graph replay, grouped Q8 MoE dedup, `batch_ple_split`) + `M=1..16` verify bandwidth optimization (`N=6/8/16`: `68.4 / 74.1 / 93.9 ms`)
- [x] Dynamic cost-benefit speculative decoding (`M<=16`, opt-in `--mtp-tree`, `TierC` `ExpertCostModel`, adaptive sparse `S8_K` draft vocab — Phase-2 default `M=24,576` + zero-alloc `Q4AVEMA2` persistent Global EMA + `StateDirectory` — zero-spill O(1)-in-`K` radix GPU sampler, `lm_head` `N=5..7` GEMV, phase-dependent `DECODE` temperature FSM + temperature-optimal MTP policy, ShadowSAM + suffix preservation across snapshots)
- [x] Performance-model-driven kernel unification (`QuantGemvEngine`, `QuantWmmaEngine`, `QsaAttnEngine`, `GdnEngine`, `QsaSelectEngine`, `0` spills, balanced parallel TU builds) + Harness mean & live TPS telemetry
- [ ] `B=2` + speculative decoding (joint `B=2` verify over `4–6` tokens — see [PERF_RESEARCH.md](PERF_RESEARCH.md))
- [x] A/B test `STRATA_HALO_Q4_MTP_BITS=4` vs default `8` in the post-merge thermally-safe benchmark pass (`=4` wins drafting `-4.2%..-15.4%` & E2E `+0.3% T=0 / +2.0% T=1.0`, ~26–33 MiB lower RAM, zero acceptance drop — see [BENCHMARK.md §6.4](BENCHMARK.md#64-bursts-3--4--drafting-scaling---bench-draft-mtp_bits8-vs-4-ab--linear-vs-tree-e2e-gen128); default kept at `8` pending user sign-off)
- [ ] Steering vectors?

# Harness (`chardx`)

- [x] Native Rust daemon + coding-agent TUI (`chardx`, zero Python/Node deps, `13.0 MiB` idle RSS)
- [x] Pre-warmed system-prompt & tools KV/GDN prefix cache (`POST /v1/responses/warmup`, `prefixes/<hash>.{kv,gdn}`) + `chardx resume` session persistence
- [x] Write-approval gate + `bwrap` Copy-on-Write filesystem/network sandbox for speculative read-only `bash` auto-approval and exact mutation previews (fail-closed headless)
- [x] Context compaction (`/compact`)
- [x] Engine-dictated defaults & phase-dependent sampling (`T=1.0` in `<think>`, `T=0.3` outside `<think>`, `T=0.7 / top_p=0.80` when thinking is off)

# System

- [x] Reduce BIOS UMA VRAM carveout from `4 GiB` -> **`2 GiB`** (reclaimed `+2 GiB` OS RAM: now `29.02 GiB` OS `MemTotal` + `2.00 GiB` BIOS VRAM + `20.00 GiB` TTM GTT; further reduction to `512 MiB` optional if pursuing >20 GiB custom checkpoints)
- [ ] Further OS memory contention tuning (cgroup `memoryLow`/`memoryHigh` + `/proc/meminfo` HTTP 507 gate already active)

# Model

- [ ] Quantize custom ~4.35–4.55 bpw `gfx1103`-native checkpoint (~18.5–20.0 GiB) using 2-codec `Q4_T16`/`Q8_T16` + `TILE_16x64_W32` pre-swizzling (see [CUSTOM_QUANT_DESIGN.md](CUSTOM_QUANT_DESIGN.md) and [ARCHITECTURE_AUDIT.md](ARCHITECTURE_AUDIT.md#3-custom-quantized-checkpoint-4045-bpw-1820-gib-strata-compatible-checklist))
- [ ] Fine-tune to match harness
- [ ] Long-term research: "sleep"?
