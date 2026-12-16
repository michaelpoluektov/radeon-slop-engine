// engine/src/harness/snapshot_io.cpp - 4 KiB-aligned 4-thread O_DIRECT GDN & KV snapshot persistence.
#include "snapshot_io.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <sys/stat.h>
#include <unistd.h>

extern "C" int q4_host_alloc_is_sealed() noexcept __attribute__((weak));

namespace strata::q4lite {

namespace {

inline bool host_alloc_is_sealed() noexcept {
    return q4_host_alloc_is_sealed != nullptr && q4_host_alloc_is_sealed() != 0;
}

inline size_t stage_chunk_budget(const AlignedBuffer& stage) noexcept {
    if (stage.capacity() >= kDirectIoAlign) {
        return std::min<size_t>(stage.capacity() & ~(kDirectIoAlign - 1), kSnapChunkBytes);
    }
    return kSnapChunkBytes;
}

// Private O_DIRECT file I/O helpers delegating parallel chunk I/O to DirectIO's persistent zero-alloc worker pool.
namespace snap_io {

void assign_fmt(std::string& dst, const char* fmt, ...) {
    char buf[256];
    va_list ap;
    va_start(ap, fmt);
    const int n = std::vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    if (n <= 0) {
        dst.clear();
        return;
    }
    const size_t len = static_cast<size_t>(n) < sizeof(buf) ? static_cast<size_t>(n) : (sizeof(buf) - 1);
    dst.assign(buf, len);
}

void set_sys_err(std::string& dst, const char* op, const char* path, int e) {
    assign_fmt(dst, "%s(%s): %s", op, path ? path : "", std::strerror(e));
}

bool open_with_direct_fallback(const char* path, int flags, mode_t mode, int& fd_out, bool& is_direct,
                               std::string& err) {
    fd_out = -1;
    is_direct = false;
#ifdef O_DIRECT
    int fd = ::open(path, flags | O_DIRECT, mode);
    if (fd >= 0) {
        fd_out = fd;
        is_direct = true;
        return true;
    }
    if (errno != EINVAL && errno != EOPNOTSUPP && errno != EPERM) {
        set_sys_err(err, "open", path, errno);
        return false;
    }
#endif
    int fd2 = ::open(path, flags, mode);
    if (fd2 < 0) {
        set_sys_err(err, "open", path, errno);
        return false;
    }
    fd_out = fd2;
    is_direct = false;
    return true;
}

bool open_ro(const char* path, int& fd_out, bool& is_direct, std::string& err) {
    return open_with_direct_fallback(path, O_RDONLY, 0, fd_out, is_direct, err);
}

bool open_rw_create(const char* path, int& fd_out, bool& is_direct, std::string& err) {
    return open_with_direct_fallback(path, O_RDWR | O_CREAT | O_TRUNC, 0644, fd_out, is_direct, err);
}

bool open_rw_existing(const char* path, int& fd_out, bool& is_direct, std::string& err) {
    return open_with_direct_fallback(path, O_RDWR, 0644, fd_out, is_direct, err);
}

void close_fd(int& fd) {
    if (fd >= 0) {
        ::close(fd);
        fd = -1;
    }
}

bool pread_all(int fd, void* dst, size_t bytes, uint64_t off, std::string& err) {
    auto* p = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < bytes) {
        const ssize_t r = ::pread(fd, p + done, bytes - done, static_cast<off_t>(off + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            assign_fmt(err, "pread failed: %s", std::strerror(errno));
            return false;
        }
        if (r == 0) {
            err.assign("pread: unexpected EOF");
            return false;
        }
        done += static_cast<size_t>(r);
    }
    return true;
}

bool pwrite_all(int fd, const void* src, size_t bytes, uint64_t off, std::string& err) {
    const auto* p = static_cast<const uint8_t*>(src);
    size_t done = 0;
    while (done < bytes) {
        const ssize_t w = ::pwrite(fd, p + done, bytes - done, static_cast<off_t>(off + done));
        if (w < 0) {
            if (errno == EINTR) continue;
            assign_fmt(err, "pwrite failed: %s", std::strerror(errno));
            return false;
        }
        done += static_cast<size_t>(w);
    }
    return true;
}

bool ftruncate_exact(int fd, uint64_t exact_size, const char* path, std::string& err) {
    for (;;) {
        if (::ftruncate(fd, static_cast<off_t>(exact_size)) == 0) return true;
        if (errno == EINTR) continue;
        set_sys_err(err, "ftruncate", path, errno);
        return false;
    }
}

bool read_parallel(int fd, bool is_direct, uint64_t file_offset, void* dst, size_t bytes, int n_threads,
                   std::string& err) {
    if (bytes == 0) return true;
    const int T = std::max(1, std::min(n_threads > 0 ? n_threads : kDefaultIoThreads, kDefaultIoThreads));
    if (T == 1 || bytes <= 256 * 1024) {
        return pread_all(fd, dst, bytes, file_offset, err);
    }
    return DirectIO::read_parallel(fd, is_direct, file_offset, dst, bytes, T, err);
}

bool write_parallel(int fd, bool is_direct, uint64_t file_offset, const void* src, size_t bytes, int n_threads,
                    std::string& err) {
    if (bytes == 0) return true;
    const int T = std::max(1, std::min(n_threads > 0 ? n_threads : kDefaultIoThreads, kDefaultIoThreads));
    if (T == 1 || bytes <= 256 * 1024) {
        return pwrite_all(fd, src, bytes, file_offset, err);
    }
    return DirectIO::write_parallel(fd, is_direct, file_offset, src, bytes, T, err);
}

bool make_tmp_path(const std::string& path, char* buf, size_t cap, std::string& err) {
    const int n = std::snprintf(buf, cap, "%s.tmp", path.c_str());
    if (n <= 0 || static_cast<size_t>(n) >= cap) {
        err.assign("snapshot path too long");
        return false;
    }
    return true;
}

bool commit_atomic(int& fd, const char* tmp_path, const char* final_path, std::string& err) {
    if (::fsync(fd) != 0) {
        set_sys_err(err, "fsync", tmp_path, errno);
        close_fd(fd);
        ::unlink(tmp_path);
        return false;
    }
    close_fd(fd);
    if (::rename(tmp_path, final_path) != 0) {
        set_sys_err(err, "rename", final_path, errno);
        ::unlink(tmp_path);
        return false;
    }
    return true;
}

}  // namespace snap_io

}  // namespace

AlignedBuffer::~AlignedBuffer() { release(); }

AlignedBuffer::AlignedBuffer(AlignedBuffer&& other) noexcept
    : ptr_(other.ptr_), cap_(other.cap_), fixed_(other.fixed_) {
    other.ptr_ = nullptr;
    other.cap_ = 0;
    other.fixed_ = false;
}

AlignedBuffer& AlignedBuffer::operator=(AlignedBuffer&& other) noexcept {
    if (this != &other) {
        release();
        ptr_ = other.ptr_;
        cap_ = other.cap_;
        fixed_ = other.fixed_;
        other.ptr_ = nullptr;
        other.cap_ = 0;
        other.fixed_ = false;
    }
    return *this;
}

bool AlignedBuffer::init_fixed(size_t bytes, std::string& err) {
    if (bytes == 0) {
        err.assign("AlignedBuffer::init_fixed: size must be > 0");
        return false;
    }
    if (!reserve(bytes, err)) return false;
    fixed_ = true;
    return true;
}

bool AlignedBuffer::reserve(size_t bytes, std::string& err) {
    if (bytes > (std::numeric_limits<size_t>::max() - kDirectIoAlign)) {
        err.assign("AlignedBuffer: size overflow");
        return false;
    }
    const size_t aligned = static_cast<size_t>(align_up_4k(std::max<size_t>(bytes, kDirectIoAlign)));
    if (ptr_ && cap_ >= aligned) return true;
    if (fixed_ || host_alloc_is_sealed()) {
        snap_io::assign_fmt(err, "AlignedBuffer: fixed/sealed capacity (%zu B) exceeded by request (%zu B)",
                            cap_, aligned);
        return false;
    }
    void* p = nullptr;
    const int rc = ::posix_memalign(&p, kDirectIoAlign, aligned);
    if (rc != 0 || !p) {
        snap_io::assign_fmt(err, "AlignedBuffer: posix_memalign failed: %s", std::strerror(rc));
        return false;
    }
    if (ptr_) std::free(ptr_);
    ptr_ = p;
    cap_ = aligned;
    return true;
}

void AlignedBuffer::release() {
    if (ptr_) {
        std::free(ptr_);
        ptr_ = nullptr;
    }
    cap_ = 0;
    fixed_ = false;
}

bool snapshot_checksum_env() {
    const char* e = std::getenv("Q4_SNAPSHOT_CHECKSUM");
    return e && e[0] && e[0] != '0' && e[0] != 'f' && e[0] != 'F' && e[0] != 'n' && e[0] != 'N';
}

uint64_t compute_gdn_payload_bytes(const GdnSnapshotHeader& hdr, uint64_t xlast_bytes) {
    const uint64_t raw = static_cast<uint64_t>(hdr.n_gdn_layers) * (hdr.gdn_state_bytes + hdr.gdn_hist_bytes) +
                         hdr.ple_hist_bytes +
                         static_cast<uint64_t>(hdr.n_attn_layers) * hdr.ix_tail_bytes +
                         ((hdr.flags & kGdnFlagHasXlast) ? xlast_bytes : 0ull);
    return align_up_4k(raw);
}

bool validate_gdn_header(const GdnSnapshotHeader& hdr, const GdnSnapshotExpect& exp, std::string& err) {
    if (std::memcmp(hdr.magic, kGdnSnapMagic, 8) != 0) {
        err.assign("GDN snapshot: bad magic");
        return false;
    }
    if (hdr.version != kSnapVersion) {
        snap_io::assign_fmt(err, "GDN snapshot: unsupported version %u", hdr.version);
        return false;
    }
    if (exp.model_hash64 != 0 && hdr.model_hash64 != exp.model_hash64) {
        err.assign("GDN snapshot: model_hash64 mismatch");
        return false;
    }
    if (exp.geom_hash64 != 0 && hdr.geom_hash64 != exp.geom_hash64) {
        err.assign("GDN snapshot: geom_hash64 mismatch");
        return false;
    }
    if (hdr.gdn_dtype != exp.gdn_dtype) {
        err.assign("GDN snapshot: gdn_dtype mismatch");
        return false;
    }
    if (hdr.n_gdn_layers != exp.n_gdn_layers || hdr.n_attn_layers != exp.n_attn_layers) {
        err.assign("GDN snapshot: layer count mismatch");
        return false;
    }
    if (hdr.gdn_state_bytes != exp.gdn_state_bytes || hdr.gdn_hist_bytes != exp.gdn_hist_bytes ||
        hdr.ple_hist_bytes != exp.ple_hist_bytes || hdr.ix_tail_bytes != exp.ix_tail_bytes) {
        err.assign("GDN snapshot: state buffer size mismatch");
        return false;
    }
    if (hdr.pos < 0 || (exp.max_ctx > 0 && hdr.pos > exp.max_ctx)) {
        snap_io::assign_fmt(err, "GDN snapshot: pos out of range (%d)", hdr.pos);
        return false;
    }
    const uint64_t expected_payload = compute_gdn_payload_bytes(hdr, exp.xlast_bytes);
    if (hdr.payload_bytes != expected_payload || (hdr.payload_bytes % kDirectIoAlign) != 0) {
        err.assign("GDN snapshot: payload_bytes mismatch");
        return false;
    }
    return true;
}

bool validate_kv_header(const KvSnapshotHeader& hdr, const KvSnapshotExpect& exp, std::string& err) {
    if (std::memcmp(hdr.magic, kKvSnapMagic, 8) != 0) {
        err.assign("KV snapshot: bad magic");
        return false;
    }
    if (hdr.version != kSnapVersion) {
        snap_io::assign_fmt(err, "KV snapshot: unsupported version %u", hdr.version);
        return false;
    }
    if (exp.model_hash64 != 0 && hdr.model_hash64 != exp.model_hash64) {
        err.assign("KV snapshot: model_hash64 mismatch");
        return false;
    }
    if (exp.geom_hash64 != 0 && hdr.geom_hash64 != exp.geom_hash64) {
        err.assign("KV snapshot: geom_hash64 mismatch");
        return false;
    }
    if (hdr.kv_fmt != exp.kv_fmt) {
        err.assign("KV snapshot: kv_fmt mismatch");
        return false;
    }
    if (hdr.n_attn_layers != exp.n_attn_layers || hdr.page_tokens != exp.page_tokens) {
        err.assign("KV snapshot: geometry/page_tokens mismatch");
        return false;
    }
    if (hdr.kv_page_bytes != exp.kv_page_bytes || hdr.ix_page_bytes != exp.ix_page_bytes ||
        hdr.record_stride != exp.record_stride || hdr.record_stride == 0 || (hdr.record_stride % kDirectIoAlign) != 0) {
        err.assign("KV snapshot: page layout/record_stride mismatch");
        return false;
    }
    if (hdr.pos < 0 || (exp.max_ctx > 0 && hdr.pos > exp.max_ctx)) {
        snap_io::assign_fmt(err, "KV snapshot: pos out of range (%d)", hdr.pos);
        return false;
    }
    if (exp.max_ctx > 0 && static_cast<uint64_t>(hdr.n_pages) * hdr.page_tokens > static_cast<uint64_t>(exp.max_ctx)) {
        err.assign("KV snapshot: n_pages exceeds max_ctx");
        return false;
    }
    return true;
}

bool write_gdn_snapshot(const std::string& path, GdnSnapshotHeader& hdr, const void* payload_aligned,
                        uint64_t payload_bytes, bool with_checksum, int n_threads, std::string& err) {
    if ((payload_bytes % kDirectIoAlign) != 0) {
        err.assign("GDN_SAVE: payload_bytes not 4 KiB aligned");
        return false;
    }
    if (payload_bytes > 0 && (!payload_aligned || (reinterpret_cast<uintptr_t>(payload_aligned) % kDirectIoAlign) != 0)) {
        err.assign("GDN_SAVE: payload buffer not 4 KiB aligned");
        return false;
    }
    std::memcpy(hdr.magic, kGdnSnapMagic, 8);
    hdr.version = kSnapVersion;
    hdr.payload_bytes = payload_bytes;
    std::memset(hdr.reserved, 0, sizeof(hdr.reserved));
    if (with_checksum) {
        hdr.flags |= kSnapFlagChecksum;
        hdr.payload_checksum = fnv1a_64_update(kFnv1aOffsetBasis, payload_aligned, static_cast<size_t>(payload_bytes));
    } else {
        hdr.flags &= ~kSnapFlagChecksum;
        hdr.payload_checksum = 0;
    }

    char tmp_path[4096];
    if (!snap_io::make_tmp_path(path, tmp_path, sizeof(tmp_path), err)) return false;
    int fd = -1;
    bool is_direct = false;
    if (!snap_io::open_rw_create(tmp_path, fd, is_direct, err)) return false;

    alignas(4096) GdnSnapshotHeader hdr_aligned = hdr;
    if (!snap_io::pwrite_all(fd, &hdr_aligned, sizeof(hdr_aligned), 0, err)) {
        snap_io::close_fd(fd);
        ::unlink(tmp_path);
        return false;
    }
    const auto* src = static_cast<const uint8_t*>(payload_aligned);
    for (uint64_t off = 0; off < payload_bytes;) {
        const size_t chunk_len = static_cast<size_t>(std::min<uint64_t>(kSnapChunkBytes, payload_bytes - off));
        if (!snap_io::write_parallel(fd, is_direct, sizeof(hdr_aligned) + off, src + off, chunk_len, n_threads, err)) {
            snap_io::close_fd(fd);
            ::unlink(tmp_path);
            return false;
        }
        off += chunk_len;
    }
    if (!snap_io::ftruncate_exact(fd, sizeof(hdr_aligned) + payload_bytes, tmp_path, err)) {
        snap_io::close_fd(fd);
        ::unlink(tmp_path);
        return false;
    }
    return snap_io::commit_atomic(fd, tmp_path, path.c_str(), err);
}

bool write_gdn_snapshot(const std::string& path, GdnSnapshotHeader& hdr, uint64_t payload_bytes,
                        AlignedBuffer& stage, GdnFillChunkRef fill_chunk,
                        bool with_checksum, int n_threads, std::string& err) {
    if ((payload_bytes % kDirectIoAlign) != 0) {
        err.assign("GDN_SAVE: payload_bytes not 4 KiB aligned");
        return false;
    }
    if (payload_bytes > 0 && !fill_chunk.fn) {
        err.assign("GDN_SAVE: missing fill_chunk callback");
        return false;
    }
    const size_t chunk_cap = stage_chunk_budget(stage);
    if (payload_bytes > 0) {
        const size_t need = static_cast<size_t>(std::min<uint64_t>(payload_bytes, chunk_cap));
        if (!stage.reserve(need, err)) return false;
        if (!stage.data() || (reinterpret_cast<uintptr_t>(stage.data()) % kDirectIoAlign) != 0) {
            err.assign("GDN_SAVE: stage buffer not 4 KiB aligned");
            return false;
        }
    }

    std::memcpy(hdr.magic, kGdnSnapMagic, 8);
    hdr.version = kSnapVersion;
    hdr.payload_bytes = payload_bytes;
    std::memset(hdr.reserved, 0, sizeof(hdr.reserved));
    hdr.flags &= ~kSnapFlagChecksum;
    hdr.payload_checksum = 0;

    char tmp_path[4096];
    if (!snap_io::make_tmp_path(path, tmp_path, sizeof(tmp_path), err)) return false;
    int fd = -1;
    bool is_direct = false;
    if (!snap_io::open_rw_create(tmp_path, fd, is_direct, err)) return false;

    alignas(4096) GdnSnapshotHeader hdr_aligned = hdr;
    if (!snap_io::pwrite_all(fd, &hdr_aligned, sizeof(hdr_aligned), 0, err)) {
        snap_io::close_fd(fd);
        ::unlink(tmp_path);
        return false;
    }

    uint64_t ck = kFnv1aOffsetBasis;
    for (uint64_t off = 0; off < payload_bytes;) {
        const size_t chunk_len = static_cast<size_t>(std::min<uint64_t>(chunk_cap, payload_bytes - off));
        if (!fill_chunk(off, chunk_len, stage.data(), err)) {
            snap_io::close_fd(fd);
            ::unlink(tmp_path);
            return false;
        }
        if (with_checksum) {
            ck = fnv1a_64_update(ck, stage.data(), chunk_len);
        }
        if (!snap_io::write_parallel(fd, is_direct, sizeof(hdr_aligned) + off, stage.data(), chunk_len, n_threads, err)) {
            snap_io::close_fd(fd);
            ::unlink(tmp_path);
            return false;
        }
        off += chunk_len;
    }

    if (with_checksum) {
        hdr.flags |= kSnapFlagChecksum;
        hdr.payload_checksum = ck;
        hdr_aligned = hdr;
        if (!snap_io::pwrite_all(fd, &hdr_aligned, sizeof(hdr_aligned), 0, err)) {
            snap_io::close_fd(fd);
            ::unlink(tmp_path);
            return false;
        }
    }
    if (!snap_io::ftruncate_exact(fd, sizeof(hdr_aligned) + payload_bytes, tmp_path, err)) {
        snap_io::close_fd(fd);
        ::unlink(tmp_path);
        return false;
    }
    return snap_io::commit_atomic(fd, tmp_path, path.c_str(), err);
}

bool read_gdn_snapshot(const std::string& path, const GdnSnapshotExpect& exp, GdnSnapshotHeader& hdr_out,
                       AlignedBuffer& payload_out, int n_threads, std::string& err) {
    int fd = -1;
    bool is_direct = false;
    if (!snap_io::open_ro(path.c_str(), fd, is_direct, err)) return false;

    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(GdnSnapshotHeader))) {
        err.assign("GDN_LOAD: file missing or truncated header");
        snap_io::close_fd(fd);
        return false;
    }
    alignas(4096) GdnSnapshotHeader hdr_aligned{};
    if (!snap_io::pread_all(fd, &hdr_aligned, sizeof(hdr_aligned), 0, err)) {
        snap_io::close_fd(fd);
        return false;
    }
    if (!validate_gdn_header(hdr_aligned, exp, err)) {
        snap_io::close_fd(fd);
        return false;
    }
    const uint64_t need_size = sizeof(GdnSnapshotHeader) + hdr_aligned.payload_bytes;
    if (static_cast<uint64_t>(st.st_size) < need_size) {
        snap_io::assign_fmt(err, "GDN_LOAD: file truncated (got %lld, need %llu)",
                            static_cast<long long>(st.st_size), static_cast<unsigned long long>(need_size));
        snap_io::close_fd(fd);
        return false;
    }
    if (!payload_out.reserve(static_cast<size_t>(hdr_aligned.payload_bytes), err)) {
        snap_io::close_fd(fd);
        return false;
    }
    if (!snap_io::read_parallel(fd, is_direct, sizeof(GdnSnapshotHeader), payload_out.data(),
                                static_cast<size_t>(hdr_aligned.payload_bytes), n_threads, err)) {
        snap_io::close_fd(fd);
        return false;
    }
    snap_io::close_fd(fd);
    if ((hdr_aligned.flags & kSnapFlagChecksum) != 0) {
        const uint64_t got = fnv1a_64_update(kFnv1aOffsetBasis, payload_out.data(), static_cast<size_t>(hdr_aligned.payload_bytes));
        if (got != hdr_aligned.payload_checksum) {
            err.assign("GDN_LOAD: payload checksum mismatch");
            return false;
        }
    }
    hdr_out = hdr_aligned;
    return true;
}

bool read_gdn_snapshot(const std::string& path, const GdnSnapshotExpect& exp, GdnSnapshotHeader& hdr_out,
                       AlignedBuffer& stage, GdnConsumeChunkRef consume_chunk,
                       int n_threads, std::string& err) {
    int fd = -1;
    bool is_direct = false;
    if (!snap_io::open_ro(path.c_str(), fd, is_direct, err)) return false;

    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(GdnSnapshotHeader))) {
        err.assign("GDN_LOAD: file missing or truncated header");
        snap_io::close_fd(fd);
        return false;
    }
    alignas(4096) GdnSnapshotHeader hdr_aligned{};
    if (!snap_io::pread_all(fd, &hdr_aligned, sizeof(hdr_aligned), 0, err)) {
        snap_io::close_fd(fd);
        return false;
    }
    if (!validate_gdn_header(hdr_aligned, exp, err)) {
        snap_io::close_fd(fd);
        return false;
    }
    const uint64_t need_size = sizeof(GdnSnapshotHeader) + hdr_aligned.payload_bytes;
    if (static_cast<uint64_t>(st.st_size) < need_size) {
        snap_io::assign_fmt(err, "GDN_LOAD: file truncated (got %lld, need %llu)",
                            static_cast<long long>(st.st_size), static_cast<unsigned long long>(need_size));
        snap_io::close_fd(fd);
        return false;
    }
    if (hdr_aligned.payload_bytes > 0 && !consume_chunk.fn) {
        err.assign("GDN_LOAD: missing consume_chunk callback");
        snap_io::close_fd(fd);
        return false;
    }

    const size_t chunk_cap = stage_chunk_budget(stage);
    if (hdr_aligned.payload_bytes > 0) {
        const size_t need = static_cast<size_t>(std::min<uint64_t>(hdr_aligned.payload_bytes, chunk_cap));
        if (!stage.reserve(need, err)) {
            snap_io::close_fd(fd);
            return false;
        }
        if (!stage.data() || (reinterpret_cast<uintptr_t>(stage.data()) % kDirectIoAlign) != 0) {
            err.assign("GDN_LOAD: stage buffer not 4 KiB aligned");
            snap_io::close_fd(fd);
            return false;
        }
    }

    const bool verify_ck = (hdr_aligned.flags & kSnapFlagChecksum) != 0;
    uint64_t ck = kFnv1aOffsetBasis;
    for (uint64_t off = 0; off < hdr_aligned.payload_bytes;) {
        const size_t chunk_len = static_cast<size_t>(std::min<uint64_t>(chunk_cap, hdr_aligned.payload_bytes - off));
        if (!snap_io::read_parallel(fd, is_direct, sizeof(GdnSnapshotHeader) + off, stage.data(), chunk_len, n_threads, err)) {
            snap_io::close_fd(fd);
            return false;
        }
        if (verify_ck) {
            ck = fnv1a_64_update(ck, stage.data(), chunk_len);
        }
        if (!consume_chunk(hdr_aligned, off, chunk_len, stage.data(), err)) {
            snap_io::close_fd(fd);
            return false;
        }
        off += chunk_len;
    }
    snap_io::close_fd(fd);
    if (verify_ck && ck != hdr_aligned.payload_checksum) {
        err.assign("GDN_LOAD: payload checksum mismatch");
        return false;
    }
    hdr_out = hdr_aligned;
    return true;
}

bool write_kv_snapshot(const std::string& path, const KvSnapshotHeader& target_hdr, uint32_t from_page,
                       uint32_t batch_pages, AlignedBuffer& stage,
                       KvFillBatchRef fill_batch,
                       bool with_checksum, int n_threads, uint32_t& pages_written_out, uint64_t& bytes_written_out,
                       std::string& err) {
    pages_written_out = 0;
    bytes_written_out = 0;
    if (target_hdr.record_stride == 0 || (target_hdr.record_stride % kDirectIoAlign) != 0) {
        err.assign("KV_SAVE: bad record_stride");
        return false;
    }
    if (from_page > target_hdr.n_pages) {
        snap_io::assign_fmt(err, "KV_SAVE: from_page (%u) exceeds slot pages (%u)", from_page, target_hdr.n_pages);
        return false;
    }
    const uint32_t to_write = target_hdr.n_pages - from_page;
    const uint64_t stride = target_hdr.record_stride;
    const size_t cap_budget = stage_chunk_budget(stage);
    if (to_write > 0 && stride > cap_budget) {
        snap_io::assign_fmt(err, "KV_SAVE: record_stride (%llu B) exceeds stage buffer (%zu B)",
                            static_cast<unsigned long long>(stride), cap_budget);
        return false;
    }
    const uint32_t max_step = (stride <= cap_budget) ? static_cast<uint32_t>(cap_budget / stride) : 1u;
    const uint32_t req_step = (batch_pages == 0) ? max_step : batch_pages;
    const uint32_t step = std::max<uint32_t>(1, std::min(req_step, max_step));

    alignas(4096) KvSnapshotHeader hdr = target_hdr;
    std::memcpy(hdr.magic, kKvSnapMagic, 8);
    hdr.version = kSnapVersion;
    std::memset(hdr.reserved, 0, sizeof(hdr.reserved));

    if (from_page == 0) {
        char tmp_path[4096];
        if (!snap_io::make_tmp_path(path, tmp_path, sizeof(tmp_path), err)) return false;
        int fd = -1;
        bool is_direct = false;
        if (!snap_io::open_rw_create(tmp_path, fd, is_direct, err)) return false;

        uint64_t ck = kFnv1aOffsetBasis;
        const uint32_t stage_pages = std::min(step, std::max<uint32_t>(1, to_write));
        if (to_write > 0 && !stage.reserve(static_cast<size_t>(stage_pages) * static_cast<size_t>(stride), err)) {
            snap_io::close_fd(fd);
            ::unlink(tmp_path);
            return false;
        }
        // Write header with checksum bit cleared first; overwrite after payload if checksum requested.
        hdr.flags &= ~kSnapFlagChecksum;
        hdr.payload_checksum = 0;
        if (!snap_io::pwrite_all(fd, &hdr, sizeof(hdr), 0, err)) {
            snap_io::close_fd(fd);
            ::unlink(tmp_path);
            return false;
        }
        for (uint32_t p = 0; p < to_write;) {
            const uint32_t cnt = std::min(step, to_write - p);
            const size_t chunk_bytes = static_cast<size_t>(cnt) * static_cast<size_t>(stride);
            if (!fill_batch(p, cnt, stage.data(), err)) {
                snap_io::close_fd(fd);
                ::unlink(tmp_path);
                return false;
            }
            if (with_checksum) {
                ck = fnv1a_64_update(ck, stage.data(), chunk_bytes);
            }
            if (!snap_io::write_parallel(fd, is_direct, sizeof(hdr) + static_cast<uint64_t>(p) * stride, stage.data(),
                                         chunk_bytes, n_threads, err)) {
                snap_io::close_fd(fd);
                ::unlink(tmp_path);
                return false;
            }
            p += cnt;
        }
        if (with_checksum) {
            hdr.flags |= kSnapFlagChecksum;
            hdr.payload_checksum = ck;
            if (!snap_io::pwrite_all(fd, &hdr, sizeof(hdr), 0, err)) {
                snap_io::close_fd(fd);
                ::unlink(tmp_path);
                return false;
            }
        } else {
            hdr.flags &= ~kSnapFlagChecksum;
            hdr.payload_checksum = 0;
        }
        const uint64_t exact_sz = sizeof(hdr) + static_cast<uint64_t>(to_write) * stride;
        if (!snap_io::ftruncate_exact(fd, exact_sz, tmp_path, err)) {
            snap_io::close_fd(fd);
            ::unlink(tmp_path);
            return false;
        }
        if (!snap_io::commit_atomic(fd, tmp_path, path.c_str(), err)) return false;
        pages_written_out = to_write;
        bytes_written_out = exact_sz;
        return true;
    }

    // Incremental append (from_page > 0): open existing file, verify header, write ONLY [from_page, n_pages), update header.
    int fd = -1;
    bool is_direct = false;
    if (!snap_io::open_rw_existing(path.c_str(), fd, is_direct, err)) return false;

    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(KvSnapshotHeader))) {
        err.assign("KV_SAVE: existing file missing or truncated header");
        snap_io::close_fd(fd);
        return false;
    }
    alignas(4096) KvSnapshotHeader existing{};
    if (!snap_io::pread_all(fd, &existing, sizeof(existing), 0, err)) {
        snap_io::close_fd(fd);
        return false;
    }
    KvSnapshotExpect exp;
    exp.model_hash64 = hdr.model_hash64;
    exp.geom_hash64 = hdr.geom_hash64;
    exp.kv_fmt = hdr.kv_fmt;
    exp.n_attn_layers = hdr.n_attn_layers;
    exp.page_tokens = hdr.page_tokens;
    exp.kv_page_bytes = hdr.kv_page_bytes;
    exp.ix_page_bytes = hdr.ix_page_bytes;
    exp.record_stride = hdr.record_stride;
    if (!validate_kv_header(existing, exp, err)) {
        snap_io::close_fd(fd);
        return false;
    }
    if (existing.n_pages < from_page) {
        snap_io::assign_fmt(err, "KV_SAVE: existing file has %u pages, cannot append from_page=%u",
                            existing.n_pages, from_page);
        snap_io::close_fd(fd);
        return false;
    }
    const uint64_t base_need = sizeof(hdr) + static_cast<uint64_t>(from_page) * stride;
    if (static_cast<uint64_t>(st.st_size) < base_need) {
        snap_io::assign_fmt(err, "KV_SAVE: existing file truncated before from_page=%u", from_page);
        snap_io::close_fd(fd);
        return false;
    }
    if (to_write > 0) {
        const uint32_t stage_pages = std::min(step, to_write);
        if (!stage.reserve(static_cast<size_t>(stage_pages) * static_cast<size_t>(stride), err)) {
            snap_io::close_fd(fd);
            return false;
        }
        for (uint32_t p = from_page; p < target_hdr.n_pages;) {
            const uint32_t cnt = std::min(step, target_hdr.n_pages - p);
            const size_t chunk_bytes = static_cast<size_t>(cnt) * static_cast<size_t>(stride);
            if (!fill_batch(p, cnt, stage.data(), err) ||
                !snap_io::write_parallel(fd, is_direct, sizeof(hdr) + static_cast<uint64_t>(p) * stride, stage.data(),
                                         chunk_bytes, n_threads, err)) {
                snap_io::close_fd(fd);
                return false;
            }
            p += cnt;
        }
    }
    const uint64_t new_sz = sizeof(hdr) + static_cast<uint64_t>(target_hdr.n_pages) * stride;
    if (existing.n_pages > target_hdr.n_pages || static_cast<uint64_t>(st.st_size) > new_sz) {
        if (!snap_io::ftruncate_exact(fd, new_sz, path.c_str(), err)) {
            snap_io::close_fd(fd);
            return false;
        }
    }
    // Partial append invalidates any whole-file checksum from an earlier full write.
    hdr.flags &= ~kSnapFlagChecksum;
    hdr.payload_checksum = 0;
    if (!snap_io::pwrite_all(fd, &hdr, sizeof(hdr), 0, err)) {
        snap_io::close_fd(fd);
        return false;
    }
    if (::fsync(fd) != 0) {
        snap_io::set_sys_err(err, "fsync", path.c_str(), errno);
        snap_io::close_fd(fd);
        return false;
    }
    snap_io::close_fd(fd);
    pages_written_out = to_write;
    bytes_written_out = sizeof(hdr) + static_cast<uint64_t>(to_write) * stride;
    return true;
}

bool read_kv_snapshot(const std::string& path, const KvSnapshotExpect& exp, int req_pages, uint32_t batch_pages,
                      AlignedBuffer& stage,
                      KvAllocPagesRef alloc_pages,
                      KvLoadBatchRef load_batch,
                      int n_threads, KvSnapshotHeader& hdr_out, uint32_t& pages_loaded_out, uint64_t& bytes_read_out,
                      std::string& err) {
    pages_loaded_out = 0;
    bytes_read_out = 0;
    int fd = -1;
    bool is_direct = false;
    if (!snap_io::open_ro(path.c_str(), fd, is_direct, err)) return false;

    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(KvSnapshotHeader))) {
        err.assign("KV_LOAD: file missing or truncated header");
        snap_io::close_fd(fd);
        return false;
    }
    alignas(4096) KvSnapshotHeader hdr{};
    if (!snap_io::pread_all(fd, &hdr, sizeof(hdr), 0, err)) {
        snap_io::close_fd(fd);
        return false;
    }
    if (!validate_kv_header(hdr, exp, err)) {
        snap_io::close_fd(fd);
        return false;
    }
    const uint64_t stride = hdr.record_stride;
    const uint64_t need_size = sizeof(hdr) + static_cast<uint64_t>(hdr.n_pages) * stride;
    if (static_cast<uint64_t>(st.st_size) < need_size) {
        snap_io::assign_fmt(err, "KV_LOAD: file truncated (got %lld, need %llu)",
                            static_cast<long long>(st.st_size), static_cast<unsigned long long>(need_size));
        snap_io::close_fd(fd);
        return false;
    }
    uint32_t to_load = hdr.n_pages;
    if (req_pages >= 0) {
        if (static_cast<uint32_t>(req_pages) > hdr.n_pages) {
            snap_io::assign_fmt(err, "KV_LOAD: requested pages (%d) exceeds file pages (%u)", req_pages, hdr.n_pages);
            snap_io::close_fd(fd);
            return false;
        }
        to_load = static_cast<uint32_t>(req_pages);
    }
    const size_t cap_budget = stage_chunk_budget(stage);
    if (to_load > 0 && stride > cap_budget) {
        snap_io::assign_fmt(err, "KV_LOAD: record_stride (%llu B) exceeds stage buffer (%zu B)",
                            static_cast<unsigned long long>(stride), cap_budget);
        snap_io::close_fd(fd);
        return false;
    }
    const uint32_t max_step = (stride <= cap_budget) ? static_cast<uint32_t>(cap_budget / stride) : 1u;
    const uint32_t req_step = (batch_pages == 0) ? max_step : batch_pages;
    const uint32_t step = std::max<uint32_t>(1, std::min(req_step, max_step));

    // Allocate physical pages upfront so OOM_KV_PAGES fails cleanly before reading disk payload.
    if (!alloc_pages(to_load, hdr, err)) {
        snap_io::close_fd(fd);
        return false;
    }
    const bool verify_ck = ((hdr.flags & kSnapFlagChecksum) != 0) && (to_load == hdr.n_pages);
    uint64_t ck = kFnv1aOffsetBasis;
    if (to_load > 0) {
        const uint32_t stage_pages = std::min(step, to_load);
        if (!stage.reserve(static_cast<size_t>(stage_pages) * static_cast<size_t>(stride), err)) {
            snap_io::close_fd(fd);
            return false;
        }
        for (uint32_t p = 0; p < to_load;) {
            const uint32_t cnt = std::min(step, to_load - p);
            const size_t chunk_bytes = static_cast<size_t>(cnt) * static_cast<size_t>(stride);
            if (!snap_io::read_parallel(fd, is_direct, sizeof(hdr) + static_cast<uint64_t>(p) * stride, stage.data(),
                                        chunk_bytes, n_threads, err)) {
                snap_io::close_fd(fd);
                return false;
            }
            if (verify_ck) ck = fnv1a_64_update(ck, stage.data(), chunk_bytes);
            if (!load_batch(p, cnt, stage.data(), err)) {
                snap_io::close_fd(fd);
                return false;
            }
            p += cnt;
        }
    }
    snap_io::close_fd(fd);
    if (verify_ck && ck != hdr.payload_checksum) {
        err.assign("KV_LOAD: payload checksum mismatch");
        return false;
    }
    hdr_out = hdr;
    pages_loaded_out = to_load;
    bytes_read_out = sizeof(hdr) + static_cast<uint64_t>(to_load) * stride;
    return true;
}

bool write_suffix_tokens(const std::string& gdn_path, const int* toks, size_t n, int32_t pos, std::string& err) {
    if (gdn_path.empty()) {
        err.assign("write_suffix_tokens: empty path");
        return false;
    }
    char tok_path[4096];
    char tmp_path[4096];
    const int n1 = std::snprintf(tok_path, sizeof(tok_path), "%s.tok", gdn_path.c_str());
    const int n2 = std::snprintf(tmp_path, sizeof(tmp_path), "%s.tok.tmp.%ld", gdn_path.c_str(), static_cast<long>(::getpid()));
    if (n1 <= 0 || static_cast<size_t>(n1) >= sizeof(tok_path) ||
        n2 <= 0 || static_cast<size_t>(n2) >= sizeof(tmp_path)) {
        err.assign("write_suffix_tokens: path too long");
        return false;
    }
    const size_t cnt = (toks && n > 0) ? std::min<size_t>(n, kMaxSuffixSnapTokens) : 0u;
    const int* tail = (cnt > 0) ? (toks + (n - cnt)) : nullptr;
    const size_t payload_bytes = cnt * sizeof(int32_t);

    SuffixTokensHeader hdr{};
    std::memcpy(hdr.magic, kTokSnapMagic, 8);
    hdr.version = kSnapVersion;
    hdr.pos = pos;
    hdr.count = static_cast<uint32_t>(cnt);
    hdr.reserved = 0u;
    hdr.payload_fnv1a64 = (payload_bytes > 0) ? fnv1a_64_update(kFnv1aOffsetBasis, tail, payload_bytes) : kFnv1aOffsetBasis;

    int fd = ::open(tmp_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        snap_io::set_sys_err(err, "open", tmp_path, errno);
        return false;
    }
    bool ok = snap_io::pwrite_all(fd, &hdr, sizeof(hdr), 0, err);
    if (ok && payload_bytes > 0) {
        ok = snap_io::pwrite_all(fd, tail, payload_bytes, sizeof(hdr), err);
    }
    if (!ok) {
        snap_io::close_fd(fd);
        ::unlink(tmp_path);
        return false;
    }
    return snap_io::commit_atomic(fd, tmp_path, tok_path, err);
}

bool read_suffix_tokens(const std::string& gdn_path, int32_t expected_pos, int* dst, size_t dst_cap,
                        size_t& loaded_out, std::string& err) {
    loaded_out = 0;
    if (gdn_path.empty() || !dst || dst_cap == 0) return true;
    char tok_path[4096];
    const int n1 = std::snprintf(tok_path, sizeof(tok_path), "%s.tok", gdn_path.c_str());
    if (n1 <= 0 || static_cast<size_t>(n1) >= sizeof(tok_path)) return true;

    int fd = ::open(tok_path, O_RDONLY);
    if (fd < 0) {
        // Companion .tok sidecar is optional (legacy .gdn snapshots have none).
        return true;
    }
    SuffixTokensHeader hdr{};
    std::string rerr;
    if (!snap_io::pread_all(fd, &hdr, sizeof(hdr), 0, rerr)) {
        snap_io::close_fd(fd);
        return true;
    }
    if (std::memcmp(hdr.magic, kTokSnapMagic, 8) != 0 ||
        hdr.version != kSnapVersion ||
        hdr.pos != expected_pos ||
        hdr.count > kMaxSuffixSnapTokens ||
        hdr.count > dst_cap) {
        snap_io::close_fd(fd);
        return true;
    }
    const size_t payload_bytes = static_cast<size_t>(hdr.count) * sizeof(int32_t);
    if (payload_bytes > 0) {
        if (!snap_io::pread_all(fd, dst, payload_bytes, sizeof(hdr), rerr)) {
            snap_io::close_fd(fd);
            return true;
        }
        const uint64_t ck = fnv1a_64_update(kFnv1aOffsetBasis, dst, payload_bytes);
        if (ck != hdr.payload_fnv1a64) {
            snap_io::close_fd(fd);
            return true;
        }
    }
    snap_io::close_fd(fd);
    loaded_out = static_cast<size_t>(hdr.count);
    (void)err;
    return true;
}

}  // namespace strata::q4lite
