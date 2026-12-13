# Engine ↔ Harness IPC Protocol & State Persistence API (Draft v0.1)

The C++ inference engine owns **no HTTP server, no tokenizer, and no conversation history policy**. A custom harness spawns the engine subprocess and communicates over a clean line-oriented control channel (stdin/stdout or Unix domain socket; diagnostics/logs go to stderr), extending Strata's `q4_serve_batch` protocol ([refs/Strata/engine/src/q4lite/q4_serve_batch.hpp](../refs/Strata/engine/src/q4lite/q4_serve_batch.hpp)).

---

## 1. Design Principles

1. **Active-threads-only residency:** The engine allocates a fixed number of active execution slots (`N = 1` or `2`, configurable) inside its hard-bounded memory pool (`<= 24 GiB`). Inactive conversation threads hold **zero** KV pages and **zero** GDN/Mamba state in RAM.
2. **Harness owns caching policy:** The harness decides *when* to snapshot GDN state (e.g., at user-turn boundaries, before tool outputs, or before speculative branches), *when* to spill/evict a thread's KV + GDN state to disk, and *which* thread to restore into an active slot.
3. **Incremental KV persistence + turn-boundary GDN snapshots:**
   * QSA KV cache is managed in **64-token macro-pages** (10 sparse-attention layers × 64 tokens ≈ **660 KiB/page** in INT8, **510 KiB** in K8V4, **360 KiB** in Q4_0) plus QSA indexer pooled keys (`10 × 16 × 128 × 4 B = 80 KiB/page`).
   * Earlier KV macro-pages are immutable -> multi-turn persistence only **appends** new pages `[from_page, cur_page)`!
   * GDN/Mamba state (30 linear layers) + conv1d history + PLE conv history is **~33 MiB** (BF16) or **~63 MiB** (FP32) per snapshot -> **~10–18 ms** via 4-thread `O_DIRECT` on this laptop's NVMe (see [HARDWARE.md](HARDWARE.md)).
4. **Zero untracked allocations:** Every command executes strictly within the pre-allocated pool; if a slot needs more KV pages than are free, the engine returns `ERR OOM_KV_PAGES ...` cleanly so the harness can evict another slot or compact — never crash or trigger OS OOM.

---

## 2. Startup Handshake

Engine emits on stdout:
```text
INFO engine=qwen4-780m-0.1 model=Compact-v3 slots=2 pool_mib=24576 kv_fmt=int8 kv_pages=4096 gdn_dtype=fp32 mtp=1 vision=on_demand embed_offload=disk ple_io=direct
READY max_ctx=131072 slots=2
```

---

## 3. Command Set

### A. Inference & Continuous Batching (1–2 Streams)
| Command (Harness → Engine) | Responses (Engine → Harness) | Semantics |
| --- | --- | --- |
| `PREFILL <slot> [image=<path> ...] <id,id,...>` | `PP <done> <total> <ms> <tok_s>` ... `PREFILL_OK <slot> <pos> <reused> <ms>` | Appends tokens to `<slot>` starting from current `pos` (with prefix match if tokens overlap resident prefix). If `image=` is passed, Vision weights load on demand from disk, encode patches, and immediately unload after prefill. |
| `DECODE <slot> <max_new> [temp=F top_p=F top_k=N min_p=F seed=N spec=0\|1 stop=id,id]` | `T <slot> <id>` ... `DONE <slot> <made> <reason> <decode_ms> <accept_rate>` | Enters active decode for `<slot>`. When 2 slots decode concurrently, dense trunk + `lm_head` are batched across both slots; single-slot decode uses MTP + suffix drafting when `spec=1`. |
| `STOP <slot>` | `DONE <slot> ... cancel` | Cancels active prefill/decode on `<slot>` at the next chunk/token boundary, preserving committed state up to last accepted token. |
| `QUIT` | *(exit 0)* | Cleanly flushes and exits. |

### B. Harness-Managed Slot, KV & GDN/Mamba Persistence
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
| `MEM_STATS` | `MEM total_mib=... used_mib=... weights_mib=... kv_used_pages=... kv_free_pages=... gdn_mib=... scratch_mib=... vision_mib=0 untracked_allocs=0` | Exact byte-level accounting of every sub-arena inside the bounded pool. |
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
   Harness -> DECODE 0 2048 temp=1.0 top_p=0.95 top_k=20 spec=1

2. Thread A goes idle while Thread B + C run:
   Harness -> KV_SAVE 0 /cache/threadA.kv from_page=...
   Harness -> GDN_SAVE 0 /cache/threadA.turn5_end.gdn
   Harness -> SLOT_RESET 0                         (100% of Thread A RAM freed immediately)
```

---

## 5. Binary Snapshot File Header (`Q4SN` / `Q4KV`)

Every on-disk `.gdn` and `.kv` file carries a 4 KiB-aligned header (for `O_DIRECT`) containing:
* Magic (`"Q4GDN001"` / `"Q4KV0001"`), model pack SHA-256 prefix (64-bit), geometry hash, `kv_fmt` / `gdn_dtype`, `pos`, `n_pages`, rolling 64-bit FNV-1a `token_prefix_hash` (so mismatched restores are rejected immediately), and CRC32C / xxHash64 payload checksum (optional verify flag).
