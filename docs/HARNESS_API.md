# Engine ↔ Harness IPC Protocol & State Persistence API

The C++ inference engine (`qwen4-engine --serve`) owns **no HTTP server, no tokenizer, and no conversation history policy**. The native Rust harness (`chardx daemon` / `qwen4-harness`) spawns the engine subprocess and communicates over a line-oriented stdin/stdout control channel (diagnostics/logs go to stderr).

---

## 1. Design Principles

1. **Active-threads-only residency:** The engine allocates a fixed number of active execution slots (`--parallel 1` or `2`) inside its hard-bounded unified memory pool (`StaticPool`, `--pool-mib`, built-in default `18432` MiB, tunable up to `24576` MiB). Inactive conversation threads hold **zero** KV pages and **zero** GDN state in RAM.
2. **Harness owns caching policy:** The harness decides *when* to snapshot GDN state (e.g., at user-turn boundaries, before tool outputs, or before speculative branches), *when* to spill/evict a thread's KV + GDN state to disk, and *which* thread to restore into an active slot.
3. **Incremental KV persistence + turn-boundary GDN snapshots:**
   * QSA KV cache is managed in **64-token macro-pages** (10 sparse-attention layers × 64 tokens ≈ **660 KiB/page** in INT8, **510 KiB** in K8V4, **360 KiB** in Q4_0) plus QSA indexer pooled keys (`80 KiB/page`).
   * Earlier KV macro-pages are immutable -> multi-turn persistence only **appends** new pages `[from_page, cur_page)`.
   * GDN recurrent state (30 linear layers) + conv1d history + PLE conv history is **~33 MiB** (BF16) or **~63 MiB** (FP32) per snapshot -> **~10–18 ms** via 4-thread `O_DIRECT` on NVMe (see [HARDWARE.md](HARDWARE.md)).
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
  3. `engine` (`trunk_bytes`) — `Q4Engine::init` (KV/mixers/scratch pool allocation & optional Vision metadata)
  4. `experts` (`trunk_bytes .. trunk_bytes + expert_bytes`) — emitted immediately on entry; streamed in `128 MiB` progress ticks via persistent `DirectIoThreadPool` + `2×32 MiB` double-buffered `cudaMemcpyAsync` GPU blit into non-coherent GTT (`WeightsNonCoherent`, eliminating the historical `6–12 s` `USERPTR` compaction stall)
  5. `pack` *(optional, only if host S8 packing is enabled)*
  6. `mtp` (`trunk_bytes + expert_bytes .. total_bytes`) — MTP drafter (`<=16 MiB` chunked Sec4 streaming) & adaptive `16K` sparse `S8_K` draft vocab (`0 MiB` head copy; optional Section 2 screen head when `--mtp-screen` is passed)

Once all weights and arenas are initialized and sealed, the engine emits its capability banner and ready marker on stdout:

```text
INFO engine=qwen4-engine-serve-0 arch=qwen4exp_q4_lite backend=hip model=<name> layers=40 vocab=248320 chunk=1024 session_reuse=1 tier=A vram_ranks=... host_ranks=... spec=<mtp|off> images=<0|1> [image_solo=1 loop=0 batch_slots=<S>] kv_pages=<N> ...
READY <max_ctx> stop
```

---

## 3. Command Set

### A. Inference & Continuous Batching (1–2 Streams)
| Command (Harness → Engine) | Responses (Engine → Harness) | Semantics |
| --- | --- | --- |
| `PREFILL <slot> [image=<path> ...] <id,id,...>` | `PP <done> <total> <ms> <tok_s>` ... `PREFILL_OK <slot> <pos> <reused> <ms>` | Appends tokens to `<slot>` starting from current `pos` (with prefix match if tokens overlap resident prefix). If `image=` is passed, Vision weights load on demand from disk, encode patches, and immediately unload after prefill. |
| `DECODE <slot> <max_new> [temp=F top_p=F top_k=N min_p=F seed=N spec=0\|1 stop=id,id post_temp=F think_start_id=N think_end_id=N in_think=0\|1]` | `T <slot> <id>` ... `DONE <slot> <made> <decode_ms> <reason>` | Enters active decode for `<slot>`. When 2 slots decode concurrently, dense trunk + `lm_head` + grouped MoE are batched across both slots via parameterized AQL graph replay; single-slot decode uses dynamic MTP + suffix drafting when `spec=1`. Optional phase-temperature switching activates when `post_temp >= 0`: a zero-alloc 2-state FSM tracks `in_think` (`think_start_id` enters, `think_end_id` exits) and switches active temperature between `temp` (in-think) and `post_temp` (outside think) at verify-round / token boundaries, updating `DynamicMtpPolicy` automatically. |
| `STOP <slot>` | `DONE <slot> ... cancel` | Cancels active prefill/decode on `<slot>` at the next chunk/token boundary, preserving committed state up to last accepted token. |
| `QUIT` | *(exit 0)* | Cleanly flushes and exits. |

### B. Harness-Managed Slot, KV & GDN Persistence
| Command (Harness → Engine) | Responses (Engine → Harness) | Semantics |
| --- | --- | --- |
| `SLOT_RESET <slot>` | `OK SLOT_RESET <slot>` | Releases all physical 64-token KV macro-pages back to the freelist, zeroes GDN/conv/PLE-conv state, sets `pos = 0`. |
| `SLOT_TRUNCATE <slot> <new_pos>` | `OK SLOT_TRUNCATE <slot> <new_pos>` | Releases KV macro-pages strictly beyond `<new_pos>`. *(Requires a matching `GDN_LOAD` at `<new_pos>` because GDN recurrent state cannot be rewound without a snapshot.)* |
| `GDN_SAVE <slot> <path>` | `OK GDN_SAVE <slot> <pos> <bytes> <ms>` | Writes atomic snapshot of `<slot>`'s 30-layer GDN `S` + conv1d history + PLE conv history + last-2 token IDs + QSA indexer tail (`pos % 4`) + `pos` + token-prefix hash via 4T `O_DIRECT`. Designed to be called at **user-turn boundaries**. |
| `GDN_LOAD <slot> <path>` | `OK GDN_LOAD <slot> <pos> <bytes> <ms>` | Restores GDN + conv + PLE-conv + indexer tail from `<path>` into `<slot>`. |
| `KV_SAVE <slot> <path> [from_page=<P>]` | `OK KV_SAVE <slot> <from_page> <to_page> <bytes> <ms>` | Writes QSA KV + indexer pooled-key macro-pages `[from_page, to_page)` of `<slot>` to `<path>` via 4T `O_DIRECT`. Passing `from_page=<prev_saved>` performs an incremental append-only save. |
| `KV_LOAD <slot> <path> [pages=<N>]` | `OK KV_LOAD <slot> <pages> <bytes> <ms>` | Allocates `<N>` physical KV macro-pages from the bounded pool for `<slot>` and loads them from `<path>` via 4T `O_DIRECT`. Fails cleanly with `ERR OOM_KV_PAGES` if insufficient free pages. |
| `SLOT_FORK <src_slot> <dst_slot>` | `OK SLOT_FORK <src_slot> <dst_slot> <pos>` | CoW-shares all full 64-token KV macro-pages from `<src_slot>` into `<dst_slot>` (zero-copy via `StrixRadixPagedArena` refcounts) and copies the ~33–63 MiB GDN state in RAM. Ideal for branching from a shared system/repo prefix across 2 parallel streams. |

### C. Memory Pool Telemetry & Control
| Command (Harness → Engine) | Responses (Engine → Harness) | Semantics |
| --- | --- | --- |
| `MEM_STATS` | `MEM total_mib=... used_mib=... weights_mib=... kv_used_pages=... kv_free_pages=... gdn_mib=... scratch_mib=... vision_mib=0 untracked_allocs=0 host_untracked_allocs=0` | Exact byte-level accounting of every sub-arena inside the bounded pool, plus post-`READY` GPU (`untracked_allocs`) and host (`host_untracked_allocs`) allocation counters. |
| `VISION_STATUS` | `VISION loaded=0|1 bytes=...` | Confirms Vision weights occupy 0 bytes while idle. |

---

## 4. Typical Multi-Turn Harness Flow

```text
1. Thread A resumes (turn 5, 32K cached tokens):
   Harness -> SLOT_RESET 0
   Harness -> KV_LOAD 0 /cache/threadA.kv          (~92 ms for 32K INT8)
   Harness -> GDN_LOAD 0 /cache/threadA.turn4.gdn  (~10-18 ms)
   Harness -> PREFILL 0 <new_user_turn_tokens>     (only new tokens!)
   Harness -> GDN_SAVE 0 /cache/threadA.turn5.gdn  (~10-18 ms, user-turn checkpoint)
   Harness -> KV_SAVE 0 /cache/threadA.kv from_page=512  (append only new pages!)
   Harness -> DECODE 0 2048 temp=1.0 top_p=0.95 top_k=20 spec=1 post_temp=0.3 think_start_id=248068 think_end_id=248069 in_think=1

2. Thread A goes idle while Thread B + C run:
   Harness -> KV_SAVE 0 /cache/threadA.kv from_page=...
   Harness -> GDN_SAVE 0 /cache/threadA.turn5_end.gdn
   Harness -> SLOT_RESET 0                         (100% of Thread A RAM freed immediately)
```

---

## 5. Binary Snapshot File Header (`Q4GDN001` / `Q4KV0001`)

Every on-disk `.gdn` and `.kv` file carries a 4 KiB-aligned header (for `O_DIRECT`) containing:
* Magic (`"Q4GDN001"` / `"Q4KV0001"`), model pack SHA-256 prefix (64-bit), geometry hash, `kv_fmt` / `gdn_dtype`, `pos`, `n_pages`, rolling 64-bit FNV-1a `token_prefix_hash` (so mismatched restores are rejected immediately), and CRC32C / xxHash64 payload checksum (optional verify flag).
