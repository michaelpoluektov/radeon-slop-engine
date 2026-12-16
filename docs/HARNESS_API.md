# Engine ↔ Harness IPC Protocol & State Persistence API

The C++ inference engine (`qwen4-engine --serve`) owns **no HTTP server, no tokenizer, and no conversation history policy**. The native Rust harness (`chardx daemon` / `qwen4-harness`) spawns the engine subprocess and communicates over a line-oriented stdin/stdout control channel (diagnostics/logs go to stderr).

---

## 1. Design Principles

1. **Active-threads-only residency:** The engine allocates a fixed number of active execution slots (`--parallel 1` or `2`) inside its hard-bounded unified memory pool (`StaticPool`, `--pool-mib`, built-in default `18432` MiB inside the host's `20.00 GiB` TTM GTT / systemd `memoryMax` ceiling on `29.02 GiB` OS RAM + `2.00 GiB` BIOS UMA VRAM). Inactive conversation threads hold **zero** KV pages and **zero** GDN state in RAM.
2. **Harness owns caching policy:** The harness decides *when* to snapshot GDN state (e.g., at user-turn boundaries, before tool outputs, or before speculative branches), *when* to spill/evict a thread's KV + GDN state to disk, and *which* thread to restore into an active slot.
3. **Incremental KV persistence + turn-boundary GDN snapshots (`4 MiB` fixed streaming buffer):**
   * QSA KV cache is managed in **64-token macro-pages** (10 sparse-attention layers × 64 tokens ≈ **660 KiB/page** in INT8, **510 KiB** in K8V4, **360 KiB** in Q4_0) plus QSA indexer pooled keys (`80 KiB/page`).
   * Earlier KV macro-pages are immutable -> multi-turn persistence only **appends** new pages `[from_page, total_pages)`.
   * GDN recurrent state (30 linear layers) + conv1d history + PLE conv history is **~33 MiB** (BF16) or **~63 MiB** (FP32) per snapshot -> **~10–18 ms** via 4-thread `O_DIRECT` on NVMe (see [HARDWARE.md](HARDWARE.md)), streamed through a single pre-allocated **`4 MiB` (`kSnapChunkBytes`)** host buffer initialized before `seal()` (zero post-`READY` snapshot allocations).
4. **Zero untracked GPU & host allocations:** Every post-`READY` command executes strictly within the sealed `StaticPool` and pre-reserved host buffers (`untracked_allocs=0 host_untracked_allocs=0`; a global `operator new`/`delete` guard is armed right before `READY` and can abort/log on any unexpected host heap allocation via `Q4_TRAP_HOST_ALLOC=1|log`). If a slot needs more KV pages than are free, the engine returns `ERR OOM_KV_PAGES ...` cleanly so the harness can evict another slot or compact — never crash or trigger OS OOM.

---

## 2. Startup Handshake & `LOAD_PROGRESS`

While `--serve` loads model sections into `StaticPool`, the engine emits monotonic byte-accurate progress lines on stdout so the harness (`GET /v1/engine/progress` SSE in `chardx`) can render a real loading progress bar:

```text
LOAD_PROGRESS <stage> <done_bytes> <total_bytes>
```

* **`total_bytes`**: `resident_trunk_bytes + section4_expert_bytes + mtp_file_bytes` (excludes disk-offloaded `embed_tokens` when `--embed-io disk`).
* **`stage`** progresses monotonically through:
  1. `init` (`0`) — startup before trunk load
  2. `trunk` (`0 .. trunk_bytes`) — streamed updates during Section 1 dense trunk load
  3. `engine` (`trunk_bytes`) — `Q4Engine::init` (KV/mixers/scratch pool + `4 MiB` streaming snapshot buffer allocation & optional Vision metadata)
  4. `experts` (`trunk_bytes .. trunk_bytes + expert_bytes`) — emitted immediately on entry; streamed in `128 MiB` progress ticks via persistent `DirectIoThreadPool` + `2×32 MiB` double-buffered `cudaMemcpyAsync` GPU blit into non-coherent GTT (`WeightsNonCoherent`)
  5. `pack` *(optional, only if host S8 packing is enabled)*
  6. `mtp` (`trunk_bytes + expert_bytes .. total_bytes`) — MTP drafter (`<=16 MiB` chunked Sec4 streaming) & adaptive sparse `S8_K` draft vocab (default `M=24,576`, `0 MiB` head copy, `Q4AVEMA2` persistent Global EMA; optional Section 2 screen head when `--mtp-screen` is passed)
  7. `ready` (`total_bytes`) — emitted once all arenas are initialized and `StaticPool` is sealed

Once all weights and arenas are initialized and sealed, the engine emits its capability banner and ready marker on stdout:

```text
INFO engine=qwen4-engine-serve-0 arch=qwen4exp_q4_lite backend=hip model=<name> layers=40 vocab=248320 chunk=2048 session_reuse=1 tier=A vram_ranks=... host_ranks=... spec=<mtp|off> images=<0|1> [image_solo=1 loop=0 batch_slots=<S>] kv_pages=<N> ...
READY <max_ctx> stop
```

---

## 3. Command Set

### A. Inference & Continuous Batching (1–2 Streams)
| Command (Harness → Engine) | Responses (Engine → Harness) | Semantics |
| --- | --- | --- |
| `PREFILL <slot> [image=<path> ...] <id,id,...>` | `PP <done> <total> <ms> <tok_s>` ... `PREFILLED <slot> <pos> <ms> <tok_s>` | Strictly appends tokens to `<slot>` starting from current `pos` (no implicit prefix matching; the harness manages prefix reuse explicitly via `SLOT_FORK`, `KV_LOAD`/`GDN_LOAD`, and delta `PREFILL`). If `image=` is passed, Vision weights stream on demand from disk in `32 MiB` chunks, encode patches, and immediately unload after prefill. |
| `DECODE <slot> <max_new> [temp=F top_p=F top_k=N min_p=F seed=N spec=0\|1 stop=id,id post_temp=F think_start_id=N think_end_id=N in_think=0\|1]` | `T <slot> <id>` ... `DONE <slot> <made> <decode_ms> <reason>` | Enters active decode for `<slot>`. When 2 slots decode concurrently (`--parallel 2`), dense trunk + `lm_head` + grouped MoE are batched across both slots via parameterized AQL graph replay; single-active-slot `DECODE` (under both `--parallel 1` and `--parallel 2`) uses dynamic MTP + suffix/ShadowSAM drafting when `spec=1`. Reported `decode_ms` excludes `spec->start()` setup and defers/excludes trailing end-of-turn `E.forward` commit (auto-folded into next `PREFILL` or auto-flushed before `GDN_SAVE`/`KV_SAVE`/`SLOT_FORK`/`DECODE`, discarded on `SLOT_RESET`). Optional phase-temperature switching activates when `post_temp >= 0`: a zero-alloc 2-state FSM tracks `in_think` (`think_start_id` enters, `think_end_id` exits) and switches active temperature between `temp` (in-think) and `post_temp` (outside think) at verify-round / token boundaries, updating `DynamicMtpPolicy` automatically. |
| `STOP <slot>` | `DONE <slot> ... cancel` | Cancels active prefill/decode on `<slot>` at the next chunk/token boundary, preserving committed state up to last accepted token. |
| `QUIT` | *(exit 0)* | Cleanly flushes pending `Q4AVEMA2` vocab EMA (if dirty ≥ 128 tokens) and exits. |

### B. Harness-Managed Slot, KV, GDN & Suffix Persistence
| Command (Harness → Engine) | Responses (Engine → Harness) | Semantics |
| --- | --- | --- |
| `SLOT_RESET <slot>` | `OK SLOT_RESET <slot>` | Releases all physical 64-token KV macro-pages back to the freelist, zeroes GDN/conv/PLE-conv state, sets `pos = 0`, discards deferred end-of-turn commit, and soft-halves adaptive-vocab `session_freq` without erasing `global_ema`. |
| `SLOT_TRUNCATE <slot> <new_pos>` | `OK SLOT_TRUNCATE <slot> <new_pos> <freed_pages>` | Releases KV macro-pages strictly beyond `<new_pos>` and returns `<freed_pages>`. *(Requires a matching `GDN_LOAD` at `<new_pos>` because GDN recurrent state cannot be rewound without a snapshot.)* |
| `GDN_SAVE <slot> <path>` | `OK GDN_SAVE <slot> <bytes> <ms>` | Writes atomic snapshot of `<slot>`'s 30-layer GDN `S` + conv1d history + PLE conv history + last-2 token IDs + QSA indexer tail (`pos % 4`) + `pos` + token-prefix hash via 4T `O_DIRECT` (using the pre-allocated `4 MiB` streaming buffer). Also writes zero-alloc atomic companion `<path>.tok` (`"Q4TOK001"`, up to `16,384` trailing `int32_t` token IDs) so `SuffixDrafter` survives thread switches. |
| `GDN_LOAD <slot> <path>` | `OK GDN_LOAD <slot> <pos> <ms>` | Restores GDN + conv + PLE-conv + indexer tail from `<path>` into `<slot>`, and automatically restores `<path>.tok` into `SuffixDrafter` if present (missing `.tok` is gracefully ignored). |
| `KV_SAVE <slot> <path> [from_page=<P>]` | `OK KV_SAVE <slot> <pages_written> <total_pages> <bytes> <ms>` | Writes QSA KV + indexer pooled-key macro-pages `[from_page, total_pages)` of `<slot>` to `<path>` via 4T `O_DIRECT`. Passing `from_page=<prev_total_pages>` performs an incremental append-only save. |
| `KV_LOAD <slot> <path> [pages=<N>]` | `OK KV_LOAD <slot> <loaded_pages> <pos> <ms>` | Allocates `<N>` physical KV macro-pages from the bounded pool for `<slot>` and loads them from `<path>` via 4T `O_DIRECT`. Preserves slot `tok` history when restored `pos` matches. Fails cleanly with `ERR OOM_KV_PAGES` if insufficient free pages. |
| `SLOT_FORK <src_slot> <dst_slot>` | `OK SLOT_FORK <src_slot> <dst_slot> <shared_pages>` | CoW-shares all full 64-token KV macro-pages from `<src_slot>` into `<dst_slot>` (zero-copy via `StrixRadixPagedArena` refcounts, reporting `<shared_pages>`) and copies the ~33–63 MiB GDN state in RAM. Ideal for branching from a shared system/repo prefix across 2 parallel streams. |
| `SUFFIX_SEED <slot> <id,id,...>` | `OK SUFFIX_SEED <slot> <n>` | Explicitly seeds `<slot>`'s trailing token buffer and rebuilds `SuffixDrafter` / `ShadowCodec` (useful when restoring KV/GDN from older snapshots without a `.tok` companion). |

### C. Memory Pool & Live / Mean TPS Telemetry
| Command (Harness → Engine) | Responses (Engine → Harness) | Semantics |
| --- | --- | --- |
| `STATS` | `STATS phase=<idle\|prefill\|decode> slot=<S> cur_tps=<F> cur_decode_tps=<F> cur_prefill_tps=<F> mean_decode_tps=<F> mean_prefill_tps=<F> last_decode_tps=<F> last_prefill_tps=<F> decode_toks=<N> decode_ms=<F> prefill_toks=<N> prefill_ms=<F>` | Zero-alloc, thread-safe query accepted **both idle AND live mid-`PREFILL` / mid-`DECODE`**. Exposes currently running phase & live TPS (`cur_tps`, `cur_decode_tps`, `cur_prefill_tps`), session-wide cumulative averages (`mean_decode_tps`, `mean_prefill_tps`), last completed turn rates, and exact cumulative token/ms totals. |
| `MEM_STATS` | `MEM total_mib=... used_mib=... weights_mib=... kv_used_pages=... kv_free_pages=... gdn_mib=... scratch_mib=... vision_mib=0 untracked_allocs=0 host_untracked_allocs=0` | Exact byte-level accounting of every sub-arena inside the bounded pool, plus post-`READY` GPU (`untracked_allocs`) and host (`host_untracked_allocs`) allocation counters. |
| `VISION_STATUS` | `VISION loaded=0\|1 bytes=...` | Confirms Vision weights occupy 0 bytes while idle. |

**Opt-in Streaming Telemetry (`STRATA_HARNESS_TELEMETRY=1`, default OFF — 100% backward compatible):**
When `STRATA_HARNESS_TELEMETRY=1` is set in the engine environment, `--serve` additionally emits:
* `TPS_LIVE <slot> phase=<prefill|decode> cur_tps=<F> mean_decode_tps=<F> mean_prefill_tps=<F> toks=<N> ms=<F>` — periodic live TPS updates during active prefill chunks and decode steps.
* `SPEC_STATS <slot> rounds=<R> emitted=<E> avg_n=<F> accept_rate=<F> lookup_rounds=<L> mtp_rounds=<M> plain_fb=<P> verify_ms=<F> mtp_ms=<F>` — emitted immediately before `DONE` after speculative `DECODE` turns.

---

## 4. Typical Multi-Turn Harness Flow

```text
1. Thread A resumes (turn 5, 32K cached tokens):
   Harness -> SLOT_RESET 0
   Harness -> KV_LOAD 0 /cache/threadA.kv            (OK KV_LOAD 0 512 32768 92.1)
   Harness -> GDN_LOAD 0 /cache/threadA.turn4.gdn    (OK GDN_LOAD 0 32768 14.3; auto-loads .tok)
   Harness -> PREFILL 0 <new_user_turn_tokens>       (PREFILLED 0 33152 624.0 615.4)
   Harness -> GDN_SAVE 0 /cache/threadA.turn5.gdn    (OK GDN_SAVE 0 34406400 12.8; writes .tok)
   Harness -> KV_SAVE 0 /cache/threadA.kv from_page=512  (OK KV_SAVE 0 6 518 ... )
   Harness -> DECODE 0 2048 temp=1.0 top_p=0.95 top_k=20 spec=1 post_temp=0.3 think_start_id=248068 think_end_id=248069 in_think=1
   Harness -> STATS                                  (optional live poll mid-DECODE -> phase=decode cur_tps=...)

2. Thread A goes idle while Thread B + C run:
   Harness -> KV_SAVE 0 /cache/threadA.kv from_page=518
   Harness -> GDN_SAVE 0 /cache/threadA.turn5_end.gdn
   Harness -> SLOT_RESET 0                           (100% of Thread A KV/GDN RAM freed immediately)
```

---

## 5. Binary Persistence Formats (`Q4GDN001` / `Q4KV0001` / `Q4TOK001` / `Q4AVEMA2`)

1. **GDN & KV Snapshots (`Q4GDN001` / `Q4KV0001`, `engine/src/harness/snapshot_io.cpp`):**
   * 4 KiB-aligned header (for `O_DIRECT`) containing magic (`"Q4GDN001"` / `"Q4KV0001"`), model pack signature (64-bit), geometry hash, `kv_fmt` / `gdn_dtype`, `pos`, `n_pages`, rolling 64-bit FNV-1a `token_prefix_hash` (rejecting mismatched restores immediately), and **FNV-1a-64** payload checksum (`fnv1a_64_update`). Streamed via the fixed `4 MiB` (`kSnapChunkBytes`) pre-allocated `snap_buf`.
2. **Suffix Token Companion (`Q4TOK001`, `<gdn_path>.tok`):**
   * Written atomically alongside `GDN_SAVE` with up to `16,384` trailing `int32_t` token IDs, `pos`, and FNV-1a-64 checksum so `SuffixDrafter` + `ShadowCodec` immediately recover 50–120+ tok/s edit/tool-call suffix hits after `GDN_LOAD`.
3. **Persistent Global EMA Adaptive Draft Vocab (`Q4AVEMA2`, fixed `496,704 B`):**
   * Default `--mtp-vocab 24576` (`16K..64K` supported); on-disk format is **M-independent** so changing `--mtp-vocab` preserves the full `V=248,320` frequency distribution with zero migration:
     * `64 B` POD header: `magic[8]="Q4AVEMA2"`, `version=2`, `vocab_size=248320`, `model_sig_u64`, `total_tokens_u64`, `half_life=262144`, `unit_scale=64`, `generation_u64`, `payload_fnv1a64`, `reserved[8]`.
     * `496,640 B` payload: raw `uint16_t global_ema[248320]` (Q10.6 fixed-point, `+64`/hit, `* 64132 >> 16` every `8,192` tokens → exact half-life `262,144` tokens), combined with session frequency via `rank(v) = global_ema[v] + 256 * min(session_freq[v], 255)`.
   * **Zero-alloc atomic save protocol (strictly between turns after `DONE` flush, never inside `decode_ms`):** Throttled to `(dirty_tokens >= 4096 && elapsed_s >= 300s)` or `(on_exit && dirty_tokens >= 128)`; acquires non-blocking `flock(LOCK_EX | LOCK_NB)` on `<path>.lock`, blends newer cross-process generations via pre-allocated `merge_scratch[V]`, writes via single `writev` + `fsync` + atomic `rename`.
   * **Systemd auto-wiring:** `nix/module.nix` configures `StateDirectory = "qwen4-engine"` with default `mtpVocabFile = "/var/lib/qwen4-engine/mtp_vocab_ema.bin"`, and `q4_main.cpp` auto-defaults to `$STATE_DIRECTORY/mtp_vocab_ema.bin` whenever systemd sets `STATE_DIRECTORY` (pass `--mtp-vocab-file off` to disable).
