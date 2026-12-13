// engine/src/harness/snapshot_io.cpp - 4 KiB-aligned 4-thread O_DIRECT GDN & KV snapshot persistence.
#include "snapshot_io.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace strata::q4lite {

namespace {

// Private 4-thread O_DIRECT file I/O helpers (kept strictly anonymous so zero symbol collision with DirectIO).
namespace snap_io {

std::string sys_err(const char* op, const std::string& path, int e) {
    return std::string(op) + "(" + path + "): " + std::strerror(e);
}

bool open_with_direct_fallback(const std::string& path, int flags, mode_t mode, int& fd_out, bool& is_direct,
                               std::string& err) {
    fd_out = -1;
    is_direct = false;
#ifdef O_DIRECT
    int fd = ::open(path.c_str(), flags | O_DIRECT, mode);
    if (fd >= 0) {
        fd_out = fd;
        is_direct = true;
        return true;
    }
    if (errno != EINVAL && errno != EOPNOTSUPP && errno != EPERM) {
        err = sys_err("open", path, errno);
        return false;
    }
#endif
    int fd2 = ::open(path.c_str(), flags, mode);
    if (fd2 < 0) {
        err = sys_err("open", path, errno);
        return false;
    }
    fd_out = fd2;
    is_direct = false;
    return true;
}

bool open_ro(const std::string& path, int& fd_out, bool& is_direct, std::string& err) {
    return open_with_direct_fallback(path, O_RDONLY, 0, fd_out, is_direct, err);
}

bool open_rw_create(const std::string& path, int& fd_out, bool& is_direct, std::string& err) {
    return open_with_direct_fallback(path, O_RDWR | O_CREAT | O_TRUNC, 0644, fd_out, is_direct, err);
}

bool open_rw_existing(const std::string& path, int& fd_out, bool& is_direct, std::string& err) {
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
            err = std::string("pread failed: ") + std::strerror(errno);
            return false;
        }
        if (r == 0) {
            err = "pread: unexpected EOF";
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
            err = std::string("pwrite failed: ") + std::strerror(errno);
            return false;
        }
        done += static_cast<size_t>(w);
    }
    return true;
}

bool read_parallel(int fd, uint64_t file_offset, void* dst, size_t bytes, int n_threads, std::string& err) {
    if (bytes == 0) return true;
    const int T = std::max(1, std::min(n_threads > 0 ? n_threads : kDefaultIoThreads, 8));
    if (T == 1 || bytes <= 256 * 1024) {
        return pread_all(fd, dst, bytes, file_offset, err);
    }
    const size_t total_blks = bytes / kDirectIoAlign;
    if (total_blks < static_cast<size_t>(T) || (bytes % kDirectIoAlign) != 0) {
        return pread_all(fd, dst, bytes, file_offset, err);
    }
    std::vector<std::string> errs(static_cast<size_t>(T));
    std::vector<char> ok(static_cast<size_t>(T), 1);
    auto worker = [&](int tid) {
        const size_t b0 = (total_blks * static_cast<size_t>(tid)) / static_cast<size_t>(T);
        const size_t b1 = (total_blks * static_cast<size_t>(tid + 1)) / static_cast<size_t>(T);
        if (b1 <= b0) return;
        const size_t rel = b0 * kDirectIoAlign;
        const size_t sz = (b1 - b0) * kDirectIoAlign;
        if (!pread_all(fd, static_cast<uint8_t*>(dst) + rel, sz, file_offset + rel, errs[static_cast<size_t>(tid)])) {
            ok[static_cast<size_t>(tid)] = 0;
        }
    };
    std::vector<std::thread> th;
    th.reserve(static_cast<size_t>(T - 1));
    for (int t = 1; t < T; ++t) th.emplace_back(worker, t);
    worker(0);
    for (auto& t : th) t.join();
    for (int t = 0; t < T; ++t) {
        if (!ok[static_cast<size_t>(t)]) {
            err = errs[static_cast<size_t>(t)];
            return false;
        }
    }
    return true;
}

bool write_parallel(int fd, uint64_t file_offset, const void* src, size_t bytes, int n_threads, std::string& err) {
    if (bytes == 0) return true;
    const int T = std::max(1, std::min(n_threads > 0 ? n_threads : kDefaultIoThreads, 8));
    if (T == 1 || bytes <= 256 * 1024) {
        return pwrite_all(fd, src, bytes, file_offset, err);
    }
    const size_t total_blks = bytes / kDirectIoAlign;
    if (total_blks < static_cast<size_t>(T) || (bytes % kDirectIoAlign) != 0) {
        return pwrite_all(fd, src, bytes, file_offset, err);
    }
    std::vector<std::string> errs(static_cast<size_t>(T));
    std::vector<char> ok(static_cast<size_t>(T), 1);
    auto worker = [&](int tid) {
        const size_t b0 = (total_blks * static_cast<size_t>(tid)) / static_cast<size_t>(T);
        const size_t b1 = (total_blks * static_cast<size_t>(tid + 1)) / static_cast<size_t>(T);
        if (b1 <= b0) return;
        const size_t rel = b0 * kDirectIoAlign;
        const size_t sz = (b1 - b0) * kDirectIoAlign;
        if (!pwrite_all(fd, static_cast<const uint8_t*>(src) + rel, sz, file_offset + rel, errs[static_cast<size_t>(tid)])) {
            ok[static_cast<size_t>(tid)] = 0;
        }
    };
    std::vector<std::thread> th;
    th.reserve(static_cast<size_t>(T - 1));
    for (int t = 1; t < T; ++t) th.emplace_back(worker, t);
    worker(0);
    for (auto& t : th) t.join();
    for (int t = 0; t < T; ++t) {
        if (!ok[static_cast<size_t>(t)]) {
            err = errs[static_cast<size_t>(t)];
            return false;
        }
    }
    return true;
}

bool commit_atomic(int& fd, const std::string& tmp_path, const std::string& final_path, std::string& err) {
    if (::fsync(fd) != 0) {
        err = sys_err("fsync", tmp_path, errno);
        close_fd(fd);
        ::unlink(tmp_path.c_str());
        return false;
    }
    close_fd(fd);
    if (::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
        err = sys_err("rename", final_path, errno);
        ::unlink(tmp_path.c_str());
        return false;
    }
    return true;
}

}  // namespace snap_io

}  // namespace

AlignedBuffer::~AlignedBuffer() { release(); }

AlignedBuffer::AlignedBuffer(AlignedBuffer&& other) noexcept : ptr_(other.ptr_), cap_(other.cap_) {
    other.ptr_ = nullptr;
    other.cap_ = 0;
}

AlignedBuffer& AlignedBuffer::operator=(AlignedBuffer&& other) noexcept {
    if (this != &other) {
        release();
        ptr_ = other.ptr_;
        cap_ = other.cap_;
        other.ptr_ = nullptr;
        other.cap_ = 0;
    }
    return *this;
}

bool AlignedBuffer::reserve(size_t bytes, std::string& err) {
    const size_t aligned = static_cast<size_t>(align_up_4k(std::max<size_t>(bytes, kDirectIoAlign)));
    if (ptr_ && cap_ >= aligned) return true;
    void* p = nullptr;
    const int rc = ::posix_memalign(&p, kDirectIoAlign, aligned);
    if (rc != 0 || !p) {
        err = std::string("AlignedBuffer: posix_memalign failed: ") + std::strerror(rc);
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
        err = "GDN snapshot: bad magic";
        return false;
    }
    if (hdr.version != kSnapVersion) {
        err = "GDN snapshot: unsupported version " + std::to_string(hdr.version);
        return false;
    }
    if (exp.model_hash64 != 0 && hdr.model_hash64 != exp.model_hash64) {
        err = "GDN snapshot: model_hash64 mismatch";
        return false;
    }
    if (exp.geom_hash64 != 0 && hdr.geom_hash64 != exp.geom_hash64) {
        err = "GDN snapshot: geom_hash64 mismatch";
        return false;
    }
    if (hdr.gdn_dtype != exp.gdn_dtype) {
        err = "GDN snapshot: gdn_dtype mismatch";
        return false;
    }
    if (hdr.n_gdn_layers != exp.n_gdn_layers || hdr.n_attn_layers != exp.n_attn_layers) {
        err = "GDN snapshot: layer count mismatch";
        return false;
    }
    if (hdr.gdn_state_bytes != exp.gdn_state_bytes || hdr.gdn_hist_bytes != exp.gdn_hist_bytes ||
        hdr.ple_hist_bytes != exp.ple_hist_bytes || hdr.ix_tail_bytes != exp.ix_tail_bytes) {
        err = "GDN snapshot: state buffer size mismatch";
        return false;
    }
    if (hdr.pos < 0 || (exp.max_ctx > 0 && hdr.pos > exp.max_ctx)) {
        err = "GDN snapshot: pos out of range (" + std::to_string(hdr.pos) + ")";
        return false;
    }
    const uint64_t expected_payload = compute_gdn_payload_bytes(hdr, exp.xlast_bytes);
    if (hdr.payload_bytes != expected_payload || (hdr.payload_bytes % kDirectIoAlign) != 0) {
        err = "GDN snapshot: payload_bytes mismatch";
        return false;
    }
    return true;
}

bool validate_kv_header(const KvSnapshotHeader& hdr, const KvSnapshotExpect& exp, std::string& err) {
    if (std::memcmp(hdr.magic, kKvSnapMagic, 8) != 0) {
        err = "KV snapshot: bad magic";
        return false;
    }
    if (hdr.version != kSnapVersion) {
        err = "KV snapshot: unsupported version " + std::to_string(hdr.version);
        return false;
    }
    if (exp.model_hash64 != 0 && hdr.model_hash64 != exp.model_hash64) {
        err = "KV snapshot: model_hash64 mismatch";
        return false;
    }
    if (exp.geom_hash64 != 0 && hdr.geom_hash64 != exp.geom_hash64) {
        err = "KV snapshot: geom_hash64 mismatch";
        return false;
    }
    if (hdr.kv_fmt != exp.kv_fmt) {
        err = "KV snapshot: kv_fmt mismatch";
        return false;
    }
    if (hdr.n_attn_layers != exp.n_attn_layers || hdr.page_tokens != exp.page_tokens) {
        err = "KV snapshot: geometry/page_tokens mismatch";
        return false;
    }
    if (hdr.kv_page_bytes != exp.kv_page_bytes || hdr.ix_page_bytes != exp.ix_page_bytes ||
        hdr.record_stride != exp.record_stride || hdr.record_stride == 0 || (hdr.record_stride % kDirectIoAlign) != 0) {
        err = "KV snapshot: page layout/record_stride mismatch";
        return false;
    }
    if (hdr.pos < 0 || (exp.max_ctx > 0 && hdr.pos > exp.max_ctx)) {
        err = "KV snapshot: pos out of range (" + std::to_string(hdr.pos) + ")";
        return false;
    }
    if (exp.max_ctx > 0 && static_cast<uint64_t>(hdr.n_pages) * hdr.page_tokens > static_cast<uint64_t>(exp.max_ctx)) {
        err = "KV snapshot: n_pages exceeds max_ctx";
        return false;
    }
    return true;
}

bool write_gdn_snapshot(const std::string& path, GdnSnapshotHeader& hdr, const void* payload_aligned,
                        uint64_t payload_bytes, bool with_checksum, int n_threads, std::string& err) {
    if ((payload_bytes % kDirectIoAlign) != 0) {
        err = "GDN_SAVE: payload_bytes not 4 KiB aligned";
        return false;
    }
    if (payload_bytes > 0 && (!payload_aligned || (reinterpret_cast<uintptr_t>(payload_aligned) % kDirectIoAlign) != 0)) {
        err = "GDN_SAVE: payload buffer not 4 KiB aligned";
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

    const std::string tmp_path = path + ".tmp";
    int fd = -1;
    bool is_direct = false;
    if (!snap_io::open_rw_create(tmp_path, fd, is_direct, err)) return false;

    alignas(4096) GdnSnapshotHeader hdr_aligned = hdr;
    if (!snap_io::pwrite_all(fd, &hdr_aligned, sizeof(hdr_aligned), 0, err) ||
        !snap_io::write_parallel(fd, sizeof(hdr_aligned), payload_aligned, static_cast<size_t>(payload_bytes), n_threads, err)) {
        snap_io::close_fd(fd);
        ::unlink(tmp_path.c_str());
        return false;
    }
    return snap_io::commit_atomic(fd, tmp_path, path, err);
}

bool read_gdn_snapshot(const std::string& path, const GdnSnapshotExpect& exp, GdnSnapshotHeader& hdr_out,
                       AlignedBuffer& payload_out, int n_threads, std::string& err) {
    int fd = -1;
    bool is_direct = false;
    if (!snap_io::open_ro(path, fd, is_direct, err)) return false;

    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(GdnSnapshotHeader))) {
        err = "GDN_LOAD: file missing or truncated header";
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
        err = "GDN_LOAD: file truncated (got " + std::to_string(st.st_size) + ", need " + std::to_string(need_size) + ")";
        snap_io::close_fd(fd);
        return false;
    }
    if (!payload_out.reserve(static_cast<size_t>(hdr_aligned.payload_bytes), err)) {
        snap_io::close_fd(fd);
        return false;
    }
    if (!snap_io::read_parallel(fd, sizeof(GdnSnapshotHeader), payload_out.data(),
                                static_cast<size_t>(hdr_aligned.payload_bytes), n_threads, err)) {
        snap_io::close_fd(fd);
        return false;
    }
    snap_io::close_fd(fd);
    if ((hdr_aligned.flags & kSnapFlagChecksum) != 0) {
        const uint64_t got = fnv1a_64_update(kFnv1aOffsetBasis, payload_out.data(), static_cast<size_t>(hdr_aligned.payload_bytes));
        if (got != hdr_aligned.payload_checksum) {
            err = "GDN_LOAD: payload checksum mismatch";
            return false;
        }
    }
    hdr_out = hdr_aligned;
    return true;
}

bool write_kv_snapshot(const std::string& path, const KvSnapshotHeader& target_hdr, uint32_t from_page,
                       uint32_t batch_pages, AlignedBuffer& stage,
                       const std::function<bool(uint32_t page0, uint32_t count, void* dst, std::string& err)>& fill_batch,
                       bool with_checksum, int n_threads, uint32_t& pages_written_out, uint64_t& bytes_written_out,
                       std::string& err) {
    pages_written_out = 0;
    bytes_written_out = 0;
    if (target_hdr.record_stride == 0 || (target_hdr.record_stride % kDirectIoAlign) != 0) {
        err = "KV_SAVE: bad record_stride";
        return false;
    }
    if (from_page > target_hdr.n_pages) {
        err = "KV_SAVE: from_page (" + std::to_string(from_page) + ") exceeds slot pages (" + std::to_string(target_hdr.n_pages) + ")";
        return false;
    }
    const uint32_t step = std::max<uint32_t>(1, batch_pages);
    const uint32_t to_write = target_hdr.n_pages - from_page;
    const uint64_t stride = target_hdr.record_stride;

    alignas(4096) KvSnapshotHeader hdr = target_hdr;
    std::memcpy(hdr.magic, kKvSnapMagic, 8);
    hdr.version = kSnapVersion;
    std::memset(hdr.reserved, 0, sizeof(hdr.reserved));

    if (from_page == 0) {
        const std::string tmp_path = path + ".tmp";
        int fd = -1;
        bool is_direct = false;
        if (!snap_io::open_rw_create(tmp_path, fd, is_direct, err)) return false;

        uint64_t ck = kFnv1aOffsetBasis;
        const uint32_t stage_pages = std::min(step, std::max<uint32_t>(1, to_write));
        if (to_write > 0 && !stage.reserve(static_cast<size_t>(stage_pages) * static_cast<size_t>(stride), err)) {
            snap_io::close_fd(fd);
            ::unlink(tmp_path.c_str());
            return false;
        }
        // Write header with checksum bit cleared first; overwrite after payload if checksum requested.
        hdr.flags &= ~kSnapFlagChecksum;
        hdr.payload_checksum = 0;
        if (!snap_io::pwrite_all(fd, &hdr, sizeof(hdr), 0, err)) {
            snap_io::close_fd(fd);
            ::unlink(tmp_path.c_str());
            return false;
        }
        for (uint32_t p = 0; p < to_write;) {
            const uint32_t cnt = std::min(step, to_write - p);
            const size_t chunk_bytes = static_cast<size_t>(cnt) * static_cast<size_t>(stride);
            if (!fill_batch(p, cnt, stage.data(), err)) {
                snap_io::close_fd(fd);
                ::unlink(tmp_path.c_str());
                return false;
            }
            if (with_checksum) {
                ck = fnv1a_64_update(ck, stage.data(), chunk_bytes);
            }
            if (!snap_io::write_parallel(fd, sizeof(hdr) + static_cast<uint64_t>(p) * stride, stage.data(),
                                         chunk_bytes, n_threads, err)) {
                snap_io::close_fd(fd);
                ::unlink(tmp_path.c_str());
                return false;
            }
            p += cnt;
        }
        if (with_checksum) {
            hdr.flags |= kSnapFlagChecksum;
            hdr.payload_checksum = ck;
            if (!snap_io::pwrite_all(fd, &hdr, sizeof(hdr), 0, err)) {
                snap_io::close_fd(fd);
                ::unlink(tmp_path.c_str());
                return false;
            }
        } else {
            hdr.flags &= ~kSnapFlagChecksum;
            hdr.payload_checksum = 0;
        }
        if (!snap_io::commit_atomic(fd, tmp_path, path, err)) return false;
        pages_written_out = to_write;
        bytes_written_out = sizeof(hdr) + static_cast<uint64_t>(to_write) * stride;
        return true;
    }

    // Incremental append (from_page > 0): open existing file, verify header, write ONLY [from_page, n_pages), update header.
    int fd = -1;
    bool is_direct = false;
    if (!snap_io::open_rw_existing(path, fd, is_direct, err)) return false;

    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(KvSnapshotHeader))) {
        err = "KV_SAVE: existing file missing or truncated header";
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
        err = "KV_SAVE: existing file has " + std::to_string(existing.n_pages) +
              " pages, cannot append from_page=" + std::to_string(from_page);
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
                !snap_io::write_parallel(fd, sizeof(hdr) + static_cast<uint64_t>(p) * stride, stage.data(),
                                         chunk_bytes, n_threads, err)) {
                snap_io::close_fd(fd);
                return false;
            }
            p += cnt;
        }
    }
    if (existing.n_pages > target_hdr.n_pages) {
        const off_t new_sz = static_cast<off_t>(sizeof(hdr) + static_cast<uint64_t>(target_hdr.n_pages) * stride);
        if (::ftruncate(fd, new_sz) != 0) {
            err = snap_io::sys_err("ftruncate", path, errno);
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
        err = snap_io::sys_err("fsync", path, errno);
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
                      const std::function<bool(uint32_t n_pages, const KvSnapshotHeader& hdr, std::string& err)>& alloc_pages,
                      const std::function<bool(uint32_t page0, uint32_t count, const void* src, std::string& err)>& load_batch,
                      int n_threads, KvSnapshotHeader& hdr_out, uint32_t& pages_loaded_out, uint64_t& bytes_read_out,
                      std::string& err) {
    pages_loaded_out = 0;
    bytes_read_out = 0;
    int fd = -1;
    bool is_direct = false;
    if (!snap_io::open_ro(path, fd, is_direct, err)) return false;

    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(KvSnapshotHeader))) {
        err = "KV_LOAD: file missing or truncated header";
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
        err = "KV_LOAD: file truncated (got " + std::to_string(st.st_size) + ", need " + std::to_string(need_size) + ")";
        snap_io::close_fd(fd);
        return false;
    }
    uint32_t to_load = hdr.n_pages;
    if (req_pages >= 0) {
        if (static_cast<uint32_t>(req_pages) > hdr.n_pages) {
            err = "KV_LOAD: requested pages (" + std::to_string(req_pages) + ") exceeds file pages (" + std::to_string(hdr.n_pages) + ")";
            snap_io::close_fd(fd);
            return false;
        }
        to_load = static_cast<uint32_t>(req_pages);
    }
    // Allocate physical pages upfront so OOM_KV_PAGES fails cleanly before reading disk payload.
    if (!alloc_pages(to_load, hdr, err)) {
        snap_io::close_fd(fd);
        return false;
    }
    const uint32_t step = std::max<uint32_t>(1, batch_pages);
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
            if (!snap_io::read_parallel(fd, sizeof(hdr) + static_cast<uint64_t>(p) * stride, stage.data(),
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
        err = "KV_LOAD: payload checksum mismatch";
        return false;
    }
    hdr_out = hdr;
    pages_loaded_out = to_load;
    bytes_read_out = sizeof(hdr) + static_cast<uint64_t>(to_load) * stride;
    return true;
}

}  // namespace strata::q4lite
