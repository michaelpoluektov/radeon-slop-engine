// engine/include/q4/storage_io.hpp - 4-thread O_DIRECT parallel I/O, disk-offloaded
// embed_tokens with bounded LRU cache, and 4 KiB-aligned GDN/KV binary snapshot headers.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::q4lite {

inline constexpr size_t kDirectIoAlign = 4096;
inline constexpr int kDefaultIoThreads = 4;  // Optimal for LUKS2 dm-crypt on this NVMe (3.47 GB/s)

inline constexpr uint64_t kFnv1aOffsetBasis = 14695981039346656037ULL;
inline constexpr uint64_t kFnv1aPrime = 1099511628211ULL;

inline uint64_t fnv1a_64_update(uint64_t h, const void* data, size_t bytes) {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < bytes; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= kFnv1aPrime;
    }
    return h;
}

// -----------------------------------------------------------------------------
// 4-thread O_DIRECT parallel I/O helper
// -----------------------------------------------------------------------------
class DirectIO {
public:
    // Opens an existing file read-only with O_DIRECT (falls back to buffered if FS rejects O_DIRECT).
    static bool open_ro(const std::string& path, int& fd_out, bool& is_direct, std::string& err);

    // Creates/truncates a file read-write with O_DIRECT (for atomic write-then-rename snapshots).
    static bool open_rw_create(const std::string& path, int& fd_out, bool& is_direct, std::string& err);

    // Opens an existing file read-write (or creates it) for incremental KV page appends.
    static bool open_rw_existing(const std::string& path, int& fd_out, bool& is_direct, std::string& err);

    static void close_fd(int& fd);

    // Parallel pread across `n_threads` (default 4). Handles arbitrary file_offset / dst / bytes
    // cleanly (fast zero-copy O_DIRECT path when 4 KiB aligned; bounded per-thread aligned bounce
    // buffer otherwise).
    static bool read_parallel(int fd, bool is_direct, uint64_t file_offset, void* dst, size_t bytes,
                              int n_threads, std::string& err);

    // Parallel pwrite across `n_threads` (default 4).
    static bool write_parallel(int fd, bool is_direct, uint64_t file_offset, const void* src, size_t bytes,
                               int n_threads, std::string& err);

    // fsync + atomic rename(tmp_path, final_path).
    static bool commit_atomic(int fd, const std::string& tmp_path, const std::string& final_path, std::string& err);

    // Pre-spawns the persistent background I/O worker pool so post-seal snapshot I/O performs zero thread spawns.
    static void warm_pool(int n_threads = kDefaultIoThreads);
};

// -----------------------------------------------------------------------------
// Disk-offloaded embed_tokens reader with fixed-size bounded LRU cache.
// Saves ~520 MiB RAM while replacing 1.39 ms/tok GPU stall with ~0.09 ms O_DIRECT / ~0.001 ms LRU hit.
// Zero dynamic allocations after init().
// -----------------------------------------------------------------------------
class EmbedDiskStore {
public:
    EmbedDiskStore() = default;
    ~EmbedDiskStore();
    EmbedDiskStore(const EmbedDiskStore&) = delete;
    EmbedDiskStore& operator=(const EmbedDiskStore&) = delete;

    // Initializes O_DIRECT handle to `model_path` at `embed_file_offset`, with a fixed LRU
    // holding `cache_rows` rows (e.g. 4096 rows * 2096 B = ~8.2 MiB).
    bool init(const std::string& model_path, uint64_t embed_file_offset, int vocab_size,
              size_t row_bytes, int cache_rows, std::string& err);
    void close();
    bool active() const;

    // Gathers N S8_K rows for token `ids[0..N)` into `dst` (size >= N * row_bytes).
    bool gather_rows(const int* ids, int N, uint8_t* dst, std::string& err);

    // Zero-alloc async prefetch for prefill chunk overlap (up to 4096 rows): kicks off gather on a
    // persistent background coordinator thread (using the 4-thread O_DIRECT pool) and returns immediately.
    // Call gather_rows_wait() before consuming `dst`.
    bool gather_rows_async(const int* ids, int N, uint8_t* dst, std::string& err);
    bool gather_rows_wait(std::string& err);

    // Reads `count` contiguous rows starting at `start_row` via 4T O_DIRECT without polluting the LRU.
    bool read_contiguous(int start_row, int count, uint8_t* dst, std::string& err) const;

    size_t row_bytes() const;
    size_t cache_bytes() const;
    uint64_t cache_hits() const;
    uint64_t cache_misses() const;

private:
    struct Impl;
    Impl* p_ = nullptr;
};

// -----------------------------------------------------------------------------
// Binary snapshot headers (4 KiB aligned for O_DIRECT) matching docs/HARNESS_API.md
// -----------------------------------------------------------------------------
struct alignas(4096) GdnSnapshotHeader {
    char magic[8];               // "Q4GDN001"
    uint32_t version;            // 1
    uint32_t flags;              // bit 0: payload_checksum valid
    uint64_t model_hash64;       // Model pack identity hash
    uint64_t geom_hash64;        // Geometry hash (layers, heads, dims)
    uint32_t gdn_dtype;          // 0 = fp32, 1 = bf16
    uint32_t n_gdn_layers;       // 30 for Qwen4-35B-A3B
    uint32_t n_attn_layers;      // 10 for Qwen4-35B-A3B
    int32_t pos;                 // Sequence position at snapshot
    int32_t ple_ctx[2];          // Last 2 token IDs for PLE n-gram hashing
    uint64_t gdn_state_bytes;    // Per-layer GDN S bytes
    uint64_t gdn_hist_bytes;     // Per-layer GDN conv1d history bytes
    uint64_t ple_hist_bytes;     // PLE conv history bytes (0 if no PLE)
    uint64_t ix_tail_bytes;      // Per-attn-layer indexer tail + dead + block_pos bytes
    uint64_t payload_bytes;      // Total aligned payload bytes following header
    uint64_t token_prefix_hash;  // Rolling FNV-1a-64 hash of tokens [0..pos)
    uint64_t payload_checksum;   // Optional FNV-1a-64 checksum of payload
    uint8_t reserved[4096 - 128];
};
static_assert(sizeof(GdnSnapshotHeader) == 4096, "GdnSnapshotHeader must be 4 KiB aligned");

struct alignas(4096) KvSnapshotHeader {
    char magic[8];               // "Q4KV0001"
    uint32_t version;            // 1
    uint32_t flags;              // bit 0: payload_checksum valid
    uint64_t model_hash64;       // Model pack identity hash
    uint64_t geom_hash64;        // Geometry hash
    uint32_t kv_fmt;             // AttnKvFormat (0=fp16, 1=int8, 2=fp8, 3=k8v4, 4=q4_0)
    uint32_t n_attn_layers;      // 10 for Qwen4-35B-A3B
    uint32_t page_tokens;        // 64 tokens per macro-page
    int32_t pos;                 // Sequence position covered by this file
    uint32_t n_pages;            // Total 64-token macro-pages stored in file
    uint32_t kv_page_bytes;      // Aligned bytes per macro-page across all 10 layers (K+V+scales)
    uint32_t ix_page_bytes;      // Aligned bytes per macro-page of ix_pooled across all 10 layers
    uint32_t record_stride;      // Aligned stride (multiple of 4096) per macro-page on disk
    uint64_t token_prefix_hash;  // Rolling FNV-1a-64 hash of tokens [0..pos)
    uint64_t payload_checksum;   // Optional FNV-1a-64 checksum
    uint8_t reserved[4096 - 104];
};
static_assert(sizeof(KvSnapshotHeader) == 4096, "KvSnapshotHeader must be 4 KiB aligned");

}  // namespace strata::q4lite
