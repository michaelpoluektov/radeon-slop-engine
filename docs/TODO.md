# Engine

- [x] Get rid of `ROCm` runtime (direct `/dev/kfd` + HSA AQL backend, **`3.7 MiB`** binary, **`787.0 KiB`** `.hip_fatbin`, **`474`** GPU kernels across 33 TUs, **`2,130.9 KiB`** `.text`, **`0` spills**, max VGPR `128`, max TU `7.99 s`, 5 `DT_NEEDED` libs, zero-ROCm Nix closure)
- [x] RAM usage reduction (`14.51 GiB` plain 8K / `14.93 GiB` MTP 8K / `15.06 GiB` `B=2` 8K / `15.24–15.26 GiB` MTP 32K default at `--chunk 2048` incl. `246.3 MiB` CS `lm_head` proxy + `25.5 MiB` `24K Q4_G64` draft head; `F1–F8` scratch aliasing `-130 MiB`, fixed `4 MiB` streaming snapshot buffer `kSnapChunkBytes`, RecoverSSM Cached-`u_t` `-3.8 MiB`, Vision host peak `883 → 41 MiB`, MTP Sec4 `-492 MiB`, `untracked_allocs=0 host_untracked_allocs=0` via `Q4_TRAP_HOST_ALLOC=1`)
- [x] Eliminate 16.1% cold-load stall (`6.4–12.5 s → 0.52 s`; total cold load `5.5–6.1 s` via non-coherent 2 MiB-aligned GTT experts + `2×32 MiB` async GPU blit + persistent `DirectIoThreadPool`)
- [x] Wire in native Rust harness (`chardx`, `LOAD_PROGRESS` IPC, KV/GDN snapshots, engine-dictated defaults)
- [x] Prefix caching across turns (`previous_response_id` delta prefill + SQLite/KV/GDN state store)
- [x] `B=2` parallel decode optimization (parameterized AQL graph replay, grouped Q8 MoE dedup, `batch_ple_split`, **`37.63 tok/s agg`**) + `M=1..8` verify bandwidth optimization (`M=1/2/4/5/6/8`: **`38.71 / 50.03 / 59.73 / 64.50 / 67.37 / 75.27 ms`** on `-g11opt.strata`)
- [x] Dynamic cost-benefit speculative decoding (`M<=16`, opt-in non-regressive `--mtp-tree` reaching `43.13 tok/s` `T=1.0 K=20`, `TierC` `ExpertCostModel`, in-place GPU `24K Q4_G64` adaptive draft head + `Q4AVEMA2` Global EMA + `StateDirectory`, fused `lm_head` Stage-1 Top-K + exact Cauchy-Schwarz pruning, multi-queue `I.s_ovl` `commit || refresh` overlap, RecoverSSM Cached-`u_t`, zero-spill O(1)-in-`K` radix GPU sampler, phase-dependent `DECODE` temperature FSM `61.39 tok/s`, ShadowSAM + `.tok` suffix persistence; Real Harness **`44.15 tok/s` Agent Weighted**)
- [x] Performance-model-driven kernel unification (`QuantGemvEngine`, `QuantWmmaEngine`, `QsaAttnEngine`, `GdnEngine`, `QsaSelectEngine`, `0` spills, balanced parallel TU builds) + lossless `-g11opt` repacker (`strata_repack` / `fetch_checkpoint.py`) & legacy pre-repack GPU runtime removal + Harness mean & live TPS telemetry
- [ ] `B=2` + speculative decoding (joint `B=2` verify over `4–6` tokens — see [PERF_RESEARCH.md](PERF_RESEARCH.md))
- [x] A/B test `STRATA_HALO_Q4_MTP_BITS=4` vs `8` and promote `4` (`Q4_G64`) to default (plus in-place GPU `24K Q4_G64` adaptive draft head: `seed_root 0.585 ms`, `frontier b=1 1.405 ms`, `refresh_linear N=4 2.332 ms` — see [BENCHMARK.md §6.4](BENCHMARK.md#64-bursts-3--4--drafting-scaling---bench-draft-mtp_bits4-vs-8-ab--linear-vs-tree-e2e-gen128))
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
