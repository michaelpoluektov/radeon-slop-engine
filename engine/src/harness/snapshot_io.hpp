// engine/src/harness/snapshot_io.hpp - 4 KiB-aligned 4T O_DIRECT GDN/KV snapshot persistence.
//
// Uses GdnSnapshotHeader / KvSnapshotHeader / fnv1a_64_update / kDirectIoAlign from q4/storage_io.hpp
// with a private snap_io 4-thread O_DIRECT implementation (zero symbol overlap with Track 2 DirectIO).
#pragma once

#include "q4/storage_io.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <type_traits>

namespace strata::q4lite {

inline constexpr uint32_t kSnapVersion = 1;
inline constexpr uint32_t kSnapFlagChecksum = 1u << 0;
inline constexpr uint32_t kGdnFlagHasXlast = 1u << 1;

inline constexpr char kGdnSnapMagic[8] = {'Q', '4', 'G', 'D', 'N', '0', '0', '1'};
inline constexpr char kKvSnapMagic[8]  = {'Q', '4', 'K', 'V', '0', '0', '0', '1'};
inline constexpr char kTokSnapMagic[8] = {'Q', '4', 'T', 'O', 'K', '0', '0', '1'};

// Maximum trailing token IDs persisted alongside a GDN snapshot for SuffixDrafter restoration (64 KiB).
inline constexpr size_t kMaxSuffixSnapTokens = 16384u;

struct SuffixTokensHeader {
    char magic[8];             // "Q4TOK001"
    uint32_t version;          // 1
    int32_t pos;               // Sequence position matching the paired GDN snapshot
    uint32_t count;            // Trailing token count (<= kMaxSuffixSnapTokens)
    uint32_t reserved;         // 0
    uint64_t payload_fnv1a64;  // FNV-1a-64 checksum over int32_t[count]
};
static_assert(sizeof(SuffixTokensHeader) == 32, "SuffixTokensHeader must be 32 bytes");

// Fixed 4 MiB streaming snapshot chunk size (4 KiB-aligned, zero post-READY reallocs).
inline constexpr size_t kSnapChunkBytes = 4u * 1024u * 1024u;

// Reusable 4 KiB-aligned host staging buffer.
// Once pre-allocated via init_fixed() (or seal()), never calls posix_memalign/realloc/free
// until release()/destructor and fails loudly if any caller requests > capacity().
class AlignedBuffer {
public:
    AlignedBuffer() = default;
    ~AlignedBuffer();
    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;
    AlignedBuffer(AlignedBuffer&& other) noexcept;
    AlignedBuffer& operator=(AlignedBuffer&& other) noexcept;

    bool init_fixed(size_t bytes, std::string& err);
    void seal() noexcept { fixed_ = true; }
    bool is_fixed() const noexcept { return fixed_; }

    bool reserve(size_t bytes, std::string& err);
    void release();

    void* data() { return ptr_; }
    const void* data() const { return ptr_; }
    uint8_t* bytes() { return static_cast<uint8_t*>(ptr_); }
    const uint8_t* bytes() const { return static_cast<const uint8_t*>(ptr_); }
    size_t capacity() const { return cap_; }

private:
    void* ptr_ = nullptr;
    size_t cap_ = 0;
    bool fixed_ = false;
};

struct GdnSnapshotExpect {
    uint64_t model_hash64 = 0;
    uint64_t geom_hash64 = 0;
    uint32_t gdn_dtype = 0;
    uint32_t n_gdn_layers = 0;
    uint32_t n_attn_layers = 0;
    uint64_t gdn_state_bytes = 0;
    uint64_t gdn_hist_bytes = 0;
    uint64_t ple_hist_bytes = 0;
    uint64_t ix_tail_bytes = 0;
    uint64_t xlast_bytes = 0;  // D * sizeof(float) when kGdnFlagHasXlast is set
    int32_t max_ctx = 0;
};

struct KvSnapshotExpect {
    uint64_t model_hash64 = 0;
    uint64_t geom_hash64 = 0;
    uint32_t kv_fmt = 0;
    uint32_t n_attn_layers = 0;
    uint32_t page_tokens = 64;
    uint32_t kv_page_bytes = 0;
    uint32_t ix_page_bytes = 0;
    uint32_t record_stride = 0;
    int32_t max_ctx = 0;
};

inline uint64_t align_up_4k(uint64_t n) {
    return (n + kDirectIoAlign - 1) & ~static_cast<uint64_t>(kDirectIoAlign - 1);
}

// Whether optional payload checksums should be emitted on save (env Q4_SNAPSHOT_CHECKSUM=1).
bool snapshot_checksum_env();

// Compute expected 4 KiB-aligned payload size for a GDN snapshot header.
uint64_t compute_gdn_payload_bytes(const GdnSnapshotHeader& hdr, uint64_t xlast_bytes);

// Strict header validation helpers (magic, version, model/geom/dtype/sizes/bounds).
bool validate_gdn_header(const GdnSnapshotHeader& hdr, const GdnSnapshotExpect& exp, std::string& err);
bool validate_kv_header(const KvSnapshotHeader& hdr, const KvSnapshotExpect& exp, std::string& err);

// Non-allocating callable views for streaming GDN snapshot chunks (<= stage.capacity(), 4 KiB aligned).
struct GdnFillChunkRef {
    bool (*fn)(void*, uint64_t, size_t, void*, std::string&) = nullptr;
    void* ctx = nullptr;
    template <class F, std::enable_if_t<!std::is_same_v<std::decay_t<F>, GdnFillChunkRef>, int> = 0>
    GdnFillChunkRef(F&& f) noexcept
        : fn([](void* p, uint64_t off, size_t len, void* dst, std::string& err) -> bool {
              return (*static_cast<std::remove_reference_t<F>*>(p))(off, len, dst, err);
          }),
          ctx(const_cast<void*>(static_cast<const void*>(std::addressof(f)))) {}
    bool operator()(uint64_t off, size_t len, void* dst, std::string& err) const {
        return fn(ctx, off, len, dst, err);
    }
};

struct GdnConsumeChunkRef {
    bool (*fn)(void*, const GdnSnapshotHeader&, uint64_t, size_t, const void*, std::string&) = nullptr;
    void* ctx = nullptr;
    template <class F, std::enable_if_t<!std::is_same_v<std::decay_t<F>, GdnConsumeChunkRef>, int> = 0>
    GdnConsumeChunkRef(F&& f) noexcept
        : fn([](void* p, const GdnSnapshotHeader& hdr, uint64_t off, size_t len, const void* src, std::string& err) -> bool {
              return (*static_cast<std::remove_reference_t<F>*>(p))(hdr, off, len, src, err);
          }),
          ctx(const_cast<void*>(static_cast<const void*>(std::addressof(f)))) {}
    bool operator()(const GdnSnapshotHeader& hdr, uint64_t off, size_t len, const void* src, std::string& err) const {
        return fn(ctx, hdr, off, len, src, err);
    }
};

// Atomic write (<path>.tmp + fsync + rename) of 4 KiB-aligned GDN header + aligned payload via 4T O_DIRECT.
bool write_gdn_snapshot(const std::string& path, GdnSnapshotHeader& hdr, const void* payload_aligned,
                        uint64_t payload_bytes, bool with_checksum, int n_threads, std::string& err);

// Streaming atomic write of GDN snapshot in <= 4 MiB chunks through a reusable 4 KiB-aligned stage buffer.
bool write_gdn_snapshot(const std::string& path, GdnSnapshotHeader& hdr, uint64_t payload_bytes,
                        AlignedBuffer& stage, GdnFillChunkRef fill_chunk,
                        bool with_checksum, int n_threads, std::string& err);

// Validated 4T O_DIRECT read of a GDN snapshot file (verifies header + optional FNV-1a-64 checksum).
bool read_gdn_snapshot(const std::string& path, const GdnSnapshotExpect& exp, GdnSnapshotHeader& hdr_out,
                       AlignedBuffer& payload_out, int n_threads, std::string& err);

// Streaming validated 4T O_DIRECT read of a GDN snapshot file in <= 4 MiB chunks through a reusable stage buffer.
bool read_gdn_snapshot(const std::string& path, const GdnSnapshotExpect& exp, GdnSnapshotHeader& hdr_out,
                       AlignedBuffer& stage, GdnConsumeChunkRef consume_chunk,
                       int n_threads, std::string& err);

// Non-allocating callable views for KV snapshot callbacks (zero std::function heap allocs).
struct KvFillBatchRef {
    bool (*fn)(void*, uint32_t, uint32_t, void*, std::string&) = nullptr;
    void* ctx = nullptr;
    template <class F, std::enable_if_t<!std::is_same_v<std::decay_t<F>, KvFillBatchRef>, int> = 0>
    KvFillBatchRef(F&& f) noexcept
        : fn([](void* p, uint32_t p0, uint32_t cnt, void* dst, std::string& err) -> bool {
              return (*static_cast<std::remove_reference_t<F>*>(p))(p0, cnt, dst, err);
          }),
          ctx(const_cast<void*>(static_cast<const void*>(std::addressof(f)))) {}
    bool operator()(uint32_t page0, uint32_t count, void* dst, std::string& err) const {
        return fn(ctx, page0, count, dst, err);
    }
};

struct KvAllocPagesRef {
    bool (*fn)(void*, uint32_t, const KvSnapshotHeader&, std::string&) = nullptr;
    void* ctx = nullptr;
    template <class F, std::enable_if_t<!std::is_same_v<std::decay_t<F>, KvAllocPagesRef>, int> = 0>
    KvAllocPagesRef(F&& f) noexcept
        : fn([](void* p, uint32_t n_pages, const KvSnapshotHeader& hdr, std::string& err) -> bool {
              return (*static_cast<std::remove_reference_t<F>*>(p))(n_pages, hdr, err);
          }),
          ctx(const_cast<void*>(static_cast<const void*>(std::addressof(f)))) {}
    bool operator()(uint32_t n_pages, const KvSnapshotHeader& hdr, std::string& err) const {
        return fn(ctx, n_pages, hdr, err);
    }
};

struct KvLoadBatchRef {
    bool (*fn)(void*, uint32_t, uint32_t, const void*, std::string&) = nullptr;
    void* ctx = nullptr;
    template <class F, std::enable_if_t<!std::is_same_v<std::decay_t<F>, KvLoadBatchRef>, int> = 0>
    KvLoadBatchRef(F&& f) noexcept
        : fn([](void* p, uint32_t p0, uint32_t cnt, const void* src, std::string& err) -> bool {
              return (*static_cast<std::remove_reference_t<F>*>(p))(p0, cnt, src, err);
          }),
          ctx(const_cast<void*>(static_cast<const void*>(std::addressof(f)))) {}
    bool operator()(uint32_t page0, uint32_t count, const void* src, std::string& err) const {
        return fn(ctx, page0, count, src, err);
    }
};

// Full atomic (from_page == 0) or incremental in-place append (from_page > 0) of KV macro-pages via 4T O_DIRECT.
bool write_kv_snapshot(const std::string& path, const KvSnapshotHeader& target_hdr, uint32_t from_page,
                       uint32_t batch_pages, AlignedBuffer& stage,
                       KvFillBatchRef fill_batch,
                       bool with_checksum, int n_threads, uint32_t& pages_written_out, uint64_t& bytes_written_out,
                       std::string& err);

// Validated 4T O_DIRECT load of KV macro-pages (invokes alloc_pages before reading payload so OOM fails cleanly).
bool read_kv_snapshot(const std::string& path, const KvSnapshotExpect& exp, int req_pages, uint32_t batch_pages,
                      AlignedBuffer& stage,
                      KvAllocPagesRef alloc_pages,
                      KvLoadBatchRef load_batch,
                      int n_threads, KvSnapshotHeader& hdr_out, uint32_t& pages_loaded_out, uint64_t& bytes_read_out,
                      std::string& err);

// Zero-alloc atomic companion file (<gdn_path>.tok) persisting up to kMaxSuffixSnapTokens trailing token IDs
// so GDN_LOAD / KV_LOAD restores do not blind SuffixDrafter.
bool write_suffix_tokens(const std::string& gdn_path, const int* toks, size_t n, int32_t pos, std::string& err);

// Zero-alloc reader for <gdn_path>.tok into a pre-reserved vector (never reallocates when sealed).
// Gracefully sets loaded_out=0 and returns true if no .tok sidecar exists or pos/checksum mismatches.
bool read_suffix_tokens(const std::string& gdn_path, int32_t expected_pos, int* dst, size_t dst_cap,
                        size_t& loaded_out, std::string& err);

}  // namespace strata::q4lite
