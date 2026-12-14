# Engine

- [x] Get rid of `ROCm` runtime (direct `/dev/kfd` + HSA AQL backend, 5 `DT_NEEDED` libs, zero-ROCm Nix closure)
- [x] RAM usage reduction (`14.30 GiB` plain / `14.28 GiB` `B=2` / `14.61 GiB` MTP, unified `StaticPool` scratch, `untracked_allocs=0`)
- [x] Wire in native Rust harness (`chardx`, `LOAD_PROGRESS` IPC, KV/GDN snapshots)
- [x] Prefix caching across turns (`previous_response_id` delta prefill + SQLite/KV/GDN state store)
- [x] `B=2` parallel decode optimization (parameterized AQL graph replay, grouped Q8 MoE dedup, `batch_ple_split`) + `N=7..8` verify cliff fix
- [ ] Steering vectors?
- [ ] Fully explicit / manually pinned prompt prefix caching (e.g., pre-warmed `pi` system prompt & tools snapshot)
- [ ] Further speculative decode tuning (`B=2` + spec, bandwidth-aware AdaEDL/EVICT stopping + SAM/MTP hybrid grafting — see [PERF_RESEARCH.md](PERF_RESEARCH.md))

# Harness (`chardx`)

- [x] Native Rust daemon + coding-agent TUI (`chardx`, zero Python/Node deps, `13.0 MiB` idle RSS)
- [x] Write-approval gate (auto-approved read-only tools, interactive confirmation for `write`/`edit`/`bash`, fail-closed headless)
- [x] Context compaction (`/compact`)
- [ ] Optional OS-level filesystem/command sandbox (e.g., `bwrap` / Landlock) for approved `bash` execution

# System

- [ ] Reduce 4 GiB BIOS UMA VRAM carveout?
- [ ] Further OS memory contention tuning (cgroup `memoryLow`/`memoryHigh` + `/proc/meminfo` HTTP 507 gate already active)

# Model

- [ ] Quantize custom ~4.3–4.6 bpw checkpoint (~18–21 GiB) to fill out the 20 GiB budget (see [ARCHITECTURE_AUDIT.md](ARCHITECTURE_AUDIT.md#3-custom-quantized-checkpoint-4045-bpw-1821-gib-guide--checklist))
- [ ] Investigate prefill-friendly quantization scheme (256-group / per-channel INT8 dense trunk — see [PERF_RESEARCH.md](PERF_RESEARCH.md))
- [ ] Fine-tune to match harness
- [ ] Long-term research: "sleep"?
