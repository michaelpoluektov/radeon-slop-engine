# Engine

- [x] Get rid of `ROCm` runtime (direct `/dev/kfd` + HSA AQL backend, `3.97 MiB` binary, `672` kernels, `4` spills engine-wide, 5 `DT_NEEDED` libs, zero-ROCm Nix closure)
- [x] RAM usage reduction (`14.04 GiB` plain 8K / `14.16 GiB` `B=2` 8K / `14.41 GiB` MTP 8K / `14.75 GiB` MTP 32K default; `F1–F8` scratch aliasing `-130 MiB`, adaptive 16K S8_K draft vocab `-65 MiB`, RecoverSSM Cached-`u_t` `-3.8 MiB`, Vision host peak `883 → 41 MiB`, MTP Sec4 `-492 MiB`, `untracked_allocs=0 host_untracked_allocs=0` via `Q4_TRAP_HOST_ALLOC=1`)
- [x] Eliminate 16.1% cold-load stall (`6.4–12.5 s → 0.52 s`; total cold load `5.2–6.1 s` via non-coherent GTT experts + `2×32 MiB` async GPU blit + persistent `DirectIoThreadPool`)
- [x] Wire in native Rust harness (`chardx`, `LOAD_PROGRESS` IPC, KV/GDN snapshots, engine-dictated defaults)
- [x] Prefix caching across turns (`previous_response_id` delta prefill + SQLite/KV/GDN state store)
- [x] `B=2` parallel decode optimization (parameterized AQL graph replay, grouped Q8 MoE dedup, `batch_ple_split`) + `M=1..16` verify bandwidth optimization (`N=6/8/16`: `68.4 / 74.1 / 93.9 ms`)
- [x] Dynamic cost-benefit speculative decoding (`M<=16`, opt-in `--mtp-tree`, `TierC` `ExpertCostModel`, adaptive `16K` sparse `S8_K` draft vocab + `--mtp-vocab-file`, zero-spill O(1)-in-`K` radix GPU sampler, `lm_head` `N=5..7` GEMV, phase-dependent `DECODE` temperature FSM + temperature-optimal MTP policy)
- [ ] `B=2` + speculative decoding (joint `B=2` verify over `4–6` tokens — see [PERF_RESEARCH.md](PERF_RESEARCH.md))
- [ ] Steering vectors?

# Harness (`chardx`)

- [x] Native Rust daemon + coding-agent TUI (`chardx`, zero Python/Node deps, `13.0 MiB` idle RSS)
- [x] Pre-warmed system-prompt & tools KV/GDN prefix cache (`POST /v1/responses/warmup`, `prefixes/<hash>.{kv,gdn}`) + `chardx resume` session persistence
- [x] Write-approval gate + `bwrap` Copy-on-Write filesystem/network sandbox for speculative read-only `bash` auto-approval and exact mutation previews (fail-closed headless)
- [x] Context compaction (`/compact`)
- [x] Engine-dictated defaults & phase-dependent sampling (`T=1.0` in `<think>`, `T=0.3` outside `<think>`, `T=0.7 / top_p=0.80` when thinking is off)

# System

- [ ] Reduce 4 GiB BIOS UMA VRAM carveout?
- [ ] Further OS memory contention tuning (cgroup `memoryLow`/`memoryHigh` + `/proc/meminfo` HTTP 507 gate already active)

# Model

- [ ] Quantize custom ~4.3–4.6 bpw checkpoint (~18–21 GiB) to fill out the 20 GiB budget (see [ARCHITECTURE_AUDIT.md](ARCHITECTURE_AUDIT.md#3-custom-quantized-checkpoint-4045-bpw-1821-gib-guide--checklist))
- [ ] Investigate prefill-friendly quantization scheme (256-group / per-channel INT8 dense trunk — see [PERF_RESEARCH.md](PERF_RESEARCH.md))
- [ ] Fine-tune to match harness
- [ ] Long-term research: "sleep"?
