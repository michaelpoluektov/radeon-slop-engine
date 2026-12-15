// engine/src/io/storage_io.cpp - 4-thread O_DIRECT parallel I/O implementation.
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "q4/storage_io.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace strata::q4lite {
namespace {

constexpr size_t kParallelThreshold = 256ull << 10;  // 256 KiB
constexpr size_t kIoChunkBytes = 2ull << 20;         // 2 MiB per pread/pwrite call
constexpr size_t kStackBounceBytes = 16384;          // 16 KiB zero-heap stack bounce for tiny unaligned I/O
constexpr int kMaxIoThreads = 16;

struct AlignedBounce {
    uint8_t* ptr = nullptr;
    size_t bytes = 0;

    AlignedBounce() = default;
    ~AlignedBounce() { std::free(ptr); }
    AlignedBounce(const AlignedBounce&) = delete;
    AlignedBounce& operator=(const AlignedBounce&) = delete;

    bool alloc(size_t n) {
        if (n <= bytes && ptr != nullptr) return true;
        std::free(ptr);
        ptr = nullptr;
        bytes = 0;
        const size_t sz = (n + kDirectIoAlign - 1) & ~(kDirectIoAlign - 1);
        void* p = nullptr;
        if (posix_memalign(&p, kDirectIoAlign, sz) != 0 || !p) return false;
        ptr = static_cast<uint8_t*>(p);
        bytes = sz;
        return true;
    }
};

std::string sys_err(const char* op, int eno) {
    return std::string(op) + ": " + std::strerror(eno);
}

bool pread_full(int fd, void* buf, size_t len, uint64_t off, size_t& got_out, int& eno_out) {
    got_out = 0;
    eno_out = 0;
    auto* p = static_cast<uint8_t*>(buf);
    while (got_out < len) {
        const ssize_t r = ::pread(fd, p + got_out, len - got_out, static_cast<off_t>(off + got_out));
        if (r > 0) {
            got_out += static_cast<size_t>(r);
        } else if (r == 0) {
            return true;  // EOF reached
        } else {
            if (errno == EINTR) continue;
            eno_out = errno;
            return false;
        }
    }
    return true;
}

bool pwrite_full(int fd, const void* buf, size_t len, uint64_t off, int& eno_out) {
    eno_out = 0;
    const auto* p = static_cast<const uint8_t*>(buf);
    size_t done = 0;
    while (done < len) {
        const ssize_t w = ::pwrite(fd, p + done, len - done, static_cast<off_t>(off + done));
        if (w > 0) {
            done += static_cast<size_t>(w);
        } else if (w == 0) {
            eno_out = EIO;
            return false;
        } else {
            if (errno == EINTR) continue;
            eno_out = errno;
            return false;
        }
    }
    return true;
}

bool ftruncate_retry(int fd, uint64_t size, int& eno_out) {
    eno_out = 0;
    for (;;) {
        if (::ftruncate(fd, static_cast<off_t>(size)) == 0) return true;
        if (errno == EINTR) continue;
        eno_out = errno;
        return false;
    }
}

bool fsync_retry(int fd, int& eno_out) {
    eno_out = 0;
    for (;;) {
        if (::fsync(fd) == 0) return true;
        if (errno == EINTR) continue;
        eno_out = errno;
        return false;
    }
}

// Persistent 3-worker pool for the default 4-thread DirectIO path (caller = tid 0, workers = tid 1..3).
// Eliminates hundreds of per-chunk std::thread spawns and 16 MiB stack mmap/munmap pairs during weight load
// and KV/GDN checkpoint I/O with zero dynamic allocation per call.
class DirectIoThreadPool {
public:
    static constexpr int kMaxPoolThreads = kDefaultIoThreads;
    static constexpr int kBgWorkers = kMaxPoolThreads - 1;

    static DirectIoThreadPool& instance() {
        static DirectIoThreadPool pool;
        return pool;
    }

    bool try_run(int n_threads, void (*trampoline)(void*, int, int), void* ctx) {
        if (n_threads <= 1 || n_threads > kMaxPoolThreads) return false;
        std::unique_lock<std::mutex> run_lk(run_mu_, std::try_to_lock);
        if (!run_lk.owns_lock()) return false;

        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stopping_) return false;
            if (!started_) {
                started_ = true;
                for (int i = 0; i < kBgWorkers; ++i) {
                    workers_[i] = std::thread([this, tid = i + 1]() { worker_loop(tid); });
                }
            }
            cur_fn_ = trampoline;
            cur_ctx_ = ctx;
            cur_nt_ = n_threads;
            remaining_ = n_threads - 1;
            ++gen_;
        }
        cv_start_.notify_all();

        trampoline(ctx, 0, n_threads);

        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&]() { return remaining_ == 0; });
        cur_nt_ = 0;
        cur_fn_ = nullptr;
        cur_ctx_ = nullptr;
        return true;
    }

    ~DirectIoThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stopping_ = true;
            cur_nt_ = 0;
            ++gen_;
        }
        cv_start_.notify_all();
        for (int i = 0; i < kBgWorkers; ++i) {
            if (workers_[i].joinable()) workers_[i].join();
        }
    }

private:
    DirectIoThreadPool() = default;

    void worker_loop(int tid) {
        uint64_t seen = 0;
        for (;;) {
            void (*fn)(void*, int, int) = nullptr;
            void* ctx = nullptr;
            int nt = 0;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_start_.wait(lk, [&]() { return stopping_ || gen_ != seen; });
                if (stopping_) return;
                seen = gen_;
                if (tid >= cur_nt_) continue;
                fn = cur_fn_;
                ctx = cur_ctx_;
                nt = cur_nt_;
            }
            fn(ctx, tid, nt);
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (--remaining_ == 0) cv_done_.notify_one();
            }
        }
    }

    std::mutex run_mu_;
    std::mutex mu_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    std::thread workers_[kBgWorkers];
    bool started_ = false;
    bool stopping_ = false;
    uint64_t gen_ = 0;
    void (*cur_fn_)(void*, int, int) = nullptr;
    void* cur_ctx_ = nullptr;
    int cur_nt_ = 0;
    int remaining_ = 0;
};

template <typename Fn>
void run_workers(int n_threads, Fn&& fn) {
    if (n_threads <= 1) {
        fn(0, 1);
        return;
    }
    auto* fn_ptr = &fn;
    using FnPtr = decltype(fn_ptr);
    auto trampoline = [](void* ctx, int tid, int nt) { (*static_cast<FnPtr>(ctx))(tid, nt); };
    if (DirectIoThreadPool::instance().try_run(n_threads, trampoline, const_cast<void*>(static_cast<const void*>(fn_ptr)))) {
        return;
    }
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(n_threads - 1));
    for (int t = 1; t < n_threads; ++t) {
        workers.emplace_back([&, t]() { fn(t, n_threads); });
    }
    fn(0, n_threads);
    for (auto& th : workers) th.join();
}

bool open_with_direct_fallback(const std::string& path, int base_flags, mode_t mode,
                               int& fd_out, bool& is_direct, std::string& err, const char* tag) {
    fd_out = -1;
    is_direct = false;
    int fd = ::open(path.c_str(), base_flags | O_DIRECT | O_CLOEXEC, mode);
    if (fd >= 0) {
        fd_out = fd;
        is_direct = true;
        return true;
    }
    const int e1 = errno;
    if (e1 == EINVAL || e1 == EOPNOTSUPP || e1 == EPERM) {
        fd = ::open(path.c_str(), base_flags | O_CLOEXEC, mode);
        if (fd >= 0) {
            fd_out = fd;
            is_direct = false;
            return true;
        }
        err = std::string(tag) + "(" + path + "): " + std::strerror(errno);
        return false;
    }
    err = std::string(tag) + "(" + path + "): " + std::strerror(e1);
    return false;
}

bool write_aligned_pages(int fd, uint64_t aligned_file_off, const uint8_t* src, size_t aligned_len,
                         int n_threads, std::string& err) {
    if (aligned_len == 0) return true;
    const uint64_t n_pages = aligned_len / kDirectIoAlign;
    const int actual_t = (aligned_len >= kParallelThreshold && n_threads > 1)
                             ? static_cast<int>(std::min<uint64_t>(static_cast<uint64_t>(n_threads), n_pages))
                             : 1;
    const bool src_aligned = (reinterpret_cast<uintptr_t>(src) % kDirectIoAlign) == 0;

    std::atomic<bool> failed{false};
    std::mutex err_mu;
    auto set_err = [&](const std::string& msg) {
        if (!failed.exchange(true, std::memory_order_relaxed)) {
            std::lock_guard<std::mutex> lk(err_mu);
            err = msg;
        }
    };

    run_workers(actual_t, [&](int tid, int nt) {
        const uint64_t p0 = (n_pages * static_cast<uint64_t>(tid)) / static_cast<uint64_t>(nt);
        const uint64_t p1 = (n_pages * static_cast<uint64_t>(tid + 1)) / static_cast<uint64_t>(nt);
        const size_t b0 = static_cast<size_t>(p0 * kDirectIoAlign);
        const size_t b1 = static_cast<size_t>(p1 * kDirectIoAlign);
        if (b0 >= b1) return;

        bool use_bounce = !src_aligned;
        alignas(kDirectIoAlign) uint8_t stack_buf[kStackBounceBytes];
        AlignedBounce heap_bounce;

        size_t pos = b0;
        while (pos < b1 && !failed.load(std::memory_order_relaxed)) {
            const size_t c_len = std::min<size_t>(kIoChunkBytes, b1 - pos);
            int eno = 0;
            if (!use_bounce) {
                if (pwrite_full(fd, src + pos, c_len, aligned_file_off + pos, eno)) {
                    pos += c_len;
                    continue;
                }
                if (eno == EFAULT || eno == EINVAL) {
                    use_bounce = true;  // Fallback when src is GPU/pinned mapping rejected by O_DIRECT
                } else {
                    set_err(sys_err("DirectIO::write_parallel pwrite", eno));
                    return;
                }
            }
            uint8_t* bptr = nullptr;
            size_t cap = 0;
            if (b1 - pos <= kStackBounceBytes) {
                bptr = stack_buf;
                cap = kStackBounceBytes;
            } else {
                if (!heap_bounce.alloc(std::min<size_t>(kIoChunkBytes, b1 - pos))) {
                    set_err("DirectIO::write_parallel: failed to allocate aligned bounce buffer");
                    return;
                }
                bptr = heap_bounce.ptr;
                cap = heap_bounce.bytes;
            }
            const size_t step = std::min<size_t>(cap, b1 - pos);
            std::memcpy(bptr, src + pos, step);
            if (!pwrite_full(fd, bptr, step, aligned_file_off + pos, eno)) {
                set_err(sys_err("DirectIO::write_parallel pwrite(bounce)", eno));
                return;
            }
            pos += step;
        }
    });

    return !failed.load(std::memory_order_relaxed);
}

}  // namespace

bool DirectIO::open_ro(const std::string& path, int& fd_out, bool& is_direct, std::string& err) {
    return open_with_direct_fallback(path, O_RDONLY, 0, fd_out, is_direct, err, "DirectIO::open_ro");
}

bool DirectIO::open_rw_create(const std::string& path, int& fd_out, bool& is_direct, std::string& err) {
    return open_with_direct_fallback(path, O_RDWR | O_CREAT | O_TRUNC, 0644, fd_out, is_direct, err,
                                     "DirectIO::open_rw_create");
}

bool DirectIO::open_rw_existing(const std::string& path, int& fd_out, bool& is_direct, std::string& err) {
    return open_with_direct_fallback(path, O_RDWR | O_CREAT, 0644, fd_out, is_direct, err,
                                     "DirectIO::open_rw_existing");
}

void DirectIO::close_fd(int& fd) {
    if (fd >= 0) {
        ::close(fd);
        fd = -1;
    }
}

bool DirectIO::read_parallel(int fd, bool is_direct, uint64_t file_offset, void* dst, size_t bytes,
                             int n_threads, std::string& err) {
    if (bytes == 0) return true;
    if (fd < 0 || !dst) {
        err = "DirectIO::read_parallel: invalid fd or null dst";
        return false;
    }
    const int T = std::clamp(n_threads <= 0 ? kDefaultIoThreads : n_threads, 1, kMaxIoThreads);
    auto* dst_u8 = static_cast<uint8_t*>(dst);

    std::atomic<bool> failed{false};
    std::mutex err_mu;
    auto set_err = [&](const std::string& msg) {
        if (!failed.exchange(true, std::memory_order_relaxed)) {
            std::lock_guard<std::mutex> lk(err_mu);
            err = msg;
        }
    };

    if (!is_direct) {
        const int actual_t = (bytes >= kParallelThreshold && T > 1) ? T : 1;
        run_workers(actual_t, [&](int tid, int nt) {
            const size_t b0 = (bytes * static_cast<size_t>(tid)) / static_cast<size_t>(nt);
            const size_t b1 = (bytes * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nt);
            size_t pos = b0;
            while (pos < b1 && !failed.load(std::memory_order_relaxed)) {
                const size_t c_len = std::min<size_t>(kIoChunkBytes, b1 - pos);
                size_t got = 0;
                int eno = 0;
                if (!pread_full(fd, dst_u8 + pos, c_len, file_offset + pos, got, eno)) {
                    set_err(sys_err("DirectIO::read_parallel pread", eno));
                    return;
                }
                if (got < c_len) {
                    set_err("DirectIO::read_parallel: unexpected EOF at offset " +
                            std::to_string(file_offset + pos + got));
                    return;
                }
                pos += c_len;
            }
        });
        return !failed.load(std::memory_order_relaxed);
    }

    // O_DIRECT path: fast zero-copy when offset and dst are 4 KiB aligned.
    if ((file_offset % kDirectIoAlign) == 0 && (reinterpret_cast<uintptr_t>(dst_u8) % kDirectIoAlign) == 0) {
        const size_t aligned_bytes = bytes & ~(kDirectIoAlign - 1);
        const size_t tail_bytes = bytes - aligned_bytes;

        if (aligned_bytes > 0) {
            const uint64_t n_pages = aligned_bytes / kDirectIoAlign;
            const int actual_t = (aligned_bytes >= kParallelThreshold && T > 1)
                                     ? static_cast<int>(std::min<uint64_t>(static_cast<uint64_t>(T), n_pages))
                                     : 1;
            run_workers(actual_t, [&](int tid, int nt) {
                const uint64_t p0 = (n_pages * static_cast<uint64_t>(tid)) / static_cast<uint64_t>(nt);
                const uint64_t p1 = (n_pages * static_cast<uint64_t>(tid + 1)) / static_cast<uint64_t>(nt);
                const size_t b0 = static_cast<size_t>(p0 * kDirectIoAlign);
                const size_t b1 = static_cast<size_t>(p1 * kDirectIoAlign);
                if (b0 >= b1) return;

                bool use_bounce = false;
                AlignedBounce bounce;
                size_t pos = b0;
                while (pos < b1 && !failed.load(std::memory_order_relaxed)) {
                    const size_t c_len = std::min<size_t>(kIoChunkBytes, b1 - pos);
                    size_t got = 0;
                    int eno = 0;
                    if (!use_bounce) {
                        if (pread_full(fd, dst_u8 + pos, c_len, file_offset + pos, got, eno)) {
                            if (got < c_len) {
                                set_err("DirectIO::read_parallel: unexpected EOF at offset " +
                                        std::to_string(file_offset + pos + got));
                                return;
                            }
                            pos += c_len;
                            continue;
                        }
                        if (eno == EFAULT || eno == EINVAL) {
                            use_bounce = true;  // Fallback if dst is driver/pinned memory not eligible for O_DIRECT
                        } else {
                            set_err(sys_err("DirectIO::read_parallel pread", eno));
                            return;
                        }
                    }
                    if (!bounce.alloc(std::min<size_t>(kIoChunkBytes, b1 - pos))) {
                        set_err("DirectIO::read_parallel: failed to allocate bounce buffer");
                        return;
                    }
                    const size_t step = std::min<size_t>(bounce.bytes, b1 - pos);
                    if (!pread_full(fd, bounce.ptr, step, file_offset + pos, got, eno)) {
                        set_err(sys_err("DirectIO::read_parallel pread(bounce)", eno));
                        return;
                    }
                    if (got < step) {
                        set_err("DirectIO::read_parallel: unexpected EOF at offset " +
                                std::to_string(file_offset + pos + got));
                        return;
                    }
                    std::memcpy(dst_u8 + pos, bounce.ptr, step);
                    pos += step;
                }
            });
            if (failed.load(std::memory_order_relaxed)) return false;
        }

        if (tail_bytes > 0) {
            alignas(kDirectIoAlign) uint8_t tail_buf[kDirectIoAlign];
            size_t got = 0;
            int eno = 0;
            if (!pread_full(fd, tail_buf, kDirectIoAlign, file_offset + aligned_bytes, got, eno)) {
                err = sys_err("DirectIO::read_parallel tail pread", eno);
                return false;
            }
            if (got < tail_bytes) {
                err = "DirectIO::read_parallel: unexpected EOF in tail";
                return false;
            }
            std::memcpy(dst_u8 + aligned_bytes, tail_buf, tail_bytes);
        }
        return true;
    }

    // O_DIRECT arbitrary alignment path: 4 KiB-aligned parallel bounce reads.
    const uint64_t a_start = file_offset & ~static_cast<uint64_t>(kDirectIoAlign - 1);
    const uint64_t a_end = (file_offset + bytes + kDirectIoAlign - 1) & ~static_cast<uint64_t>(kDirectIoAlign - 1);
    const uint64_t a_total = a_end - a_start;

    if (a_total <= kStackBounceBytes) {
        alignas(kDirectIoAlign) uint8_t stack_buf[kStackBounceBytes];
        size_t got = 0;
        int eno = 0;
        if (!pread_full(fd, stack_buf, static_cast<size_t>(a_total), a_start, got, eno)) {
            err = sys_err("DirectIO::read_parallel pread(small)", eno);
            return false;
        }
        const size_t skip = static_cast<size_t>(file_offset - a_start);
        if (got < skip + bytes) {
            err = "DirectIO::read_parallel: unexpected EOF at offset " + std::to_string(a_start + got);
            return false;
        }
        std::memcpy(dst_u8, stack_buf + skip, bytes);
        return true;
    }

    const uint64_t n_pages = a_total / kDirectIoAlign;
    const int actual_t = (a_total >= kParallelThreshold && T > 1)
                             ? static_cast<int>(std::min<uint64_t>(static_cast<uint64_t>(T), n_pages))
                             : 1;

    run_workers(actual_t, [&](int tid, int nt) {
        const uint64_t p0 = (n_pages * static_cast<uint64_t>(tid)) / static_cast<uint64_t>(nt);
        const uint64_t p1 = (n_pages * static_cast<uint64_t>(tid + 1)) / static_cast<uint64_t>(nt);
        const uint64_t f0 = a_start + p0 * kDirectIoAlign;
        const uint64_t f1 = a_start + p1 * kDirectIoAlign;
        if (f0 >= f1) return;

        AlignedBounce bounce;
        if (!bounce.alloc(static_cast<size_t>(std::min<uint64_t>(kIoChunkBytes, f1 - f0)))) {
            set_err("DirectIO::read_parallel: failed to allocate bounce buffer");
            return;
        }

        uint64_t c_off = f0;
        while (c_off < f1 && !failed.load(std::memory_order_relaxed)) {
            const size_t c_len = static_cast<size_t>(std::min<uint64_t>(bounce.bytes, f1 - c_off));
            size_t got = 0;
            int eno = 0;
            if (!pread_full(fd, bounce.ptr, c_len, c_off, got, eno)) {
                set_err(sys_err("DirectIO::read_parallel pread(unaligned)", eno));
                return;
            }
            const uint64_t copy_start = std::max<uint64_t>(c_off, file_offset);
            const uint64_t copy_end = std::min<uint64_t>(c_off + c_len, file_offset + bytes);
            if (copy_end > copy_start) {
                const size_t need = static_cast<size_t>(copy_end - c_off);
                if (got < need) {
                    set_err("DirectIO::read_parallel: unexpected EOF at offset " + std::to_string(c_off + got));
                    return;
                }
                std::memcpy(dst_u8 + (copy_start - file_offset), bounce.ptr + (copy_start - c_off),
                            static_cast<size_t>(copy_end - copy_start));
            }
            c_off += c_len;
        }
    });

    return !failed.load(std::memory_order_relaxed);
}

bool DirectIO::write_parallel(int fd, bool is_direct, uint64_t file_offset, const void* src, size_t bytes,
                              int n_threads, std::string& err) {
    if (bytes == 0) return true;
    if (fd < 0 || !src) {
        err = "DirectIO::write_parallel: invalid fd or null src";
        return false;
    }
    const int T = std::clamp(n_threads <= 0 ? kDefaultIoThreads : n_threads, 1, kMaxIoThreads);
    const auto* src_u8 = static_cast<const uint8_t*>(src);

    if (!is_direct) {
        std::atomic<bool> failed{false};
        std::mutex err_mu;
        auto set_err = [&](const std::string& msg) {
            if (!failed.exchange(true, std::memory_order_relaxed)) {
                std::lock_guard<std::mutex> lk(err_mu);
                err = msg;
            }
        };
        const int actual_t = (bytes >= kParallelThreshold && T > 1) ? T : 1;
        run_workers(actual_t, [&](int tid, int nt) {
            const size_t b0 = (bytes * static_cast<size_t>(tid)) / static_cast<size_t>(nt);
            const size_t b1 = (bytes * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nt);
            size_t pos = b0;
            while (pos < b1 && !failed.load(std::memory_order_relaxed)) {
                const size_t c_len = std::min<size_t>(kIoChunkBytes, b1 - pos);
                int eno = 0;
                if (!pwrite_full(fd, src_u8 + pos, c_len, file_offset + pos, eno)) {
                    set_err(sys_err("DirectIO::write_parallel pwrite", eno));
                    return;
                }
                pos += c_len;
            }
        });
        return !failed.load(std::memory_order_relaxed);
    }

    // O_DIRECT fully page-aligned write fast path.
    if ((file_offset % kDirectIoAlign) == 0 && (bytes % kDirectIoAlign) == 0) {
        return write_aligned_pages(fd, file_offset, src_u8, bytes, T, err);
    }

    // O_DIRECT arbitrary offset/length write: RMW head/tail pages, 4T aligned write for middle pages,
    // and ftruncate to exact logical length if a padded 4 KiB write extended past target_size.
    struct stat st {};
    if (::fstat(fd, &st) != 0) {
        err = sys_err("DirectIO::write_parallel fstat", errno);
        return false;
    }
    const uint64_t orig_size = st.st_size > 0 ? static_cast<uint64_t>(st.st_size) : 0;
    const uint64_t target_size = std::max<uint64_t>(orig_size, file_offset + bytes);
    uint64_t max_written_end = 0;

    uint64_t cur_off = file_offset;
    size_t src_off = 0;
    size_t rem = bytes;

    // 1. Unaligned head partial page
    if ((cur_off % kDirectIoAlign) != 0) {
        const uint64_t page_off = cur_off & ~static_cast<uint64_t>(kDirectIoAlign - 1);
        const size_t in_page = static_cast<size_t>(cur_off - page_off);
        const size_t head_len = std::min<size_t>(kDirectIoAlign - in_page, rem);

        alignas(kDirectIoAlign) uint8_t page[kDirectIoAlign];
        std::memset(page, 0, sizeof(page));
        if (page_off < orig_size) {
            size_t got = 0;
            int eno = 0;
            if (!pread_full(fd, page, kDirectIoAlign, page_off, got, eno)) {
                err = sys_err("DirectIO::write_parallel head pread", eno);
                return false;
            }
        }
        std::memcpy(page + in_page, src_u8 + src_off, head_len);
        int eno = 0;
        if (!pwrite_full(fd, page, kDirectIoAlign, page_off, eno)) {
            err = sys_err("DirectIO::write_parallel head pwrite", eno);
            return false;
        }
        max_written_end = std::max(max_written_end, page_off + kDirectIoAlign);
        cur_off += head_len;
        src_off += head_len;
        rem -= head_len;
    }

    // 2. Full 4 KiB-aligned middle pages (4T O_DIRECT parallel)
    if (rem >= kDirectIoAlign) {
        const size_t mid_len = rem & ~(kDirectIoAlign - 1);
        if (!write_aligned_pages(fd, cur_off, src_u8 + src_off, mid_len, T, err)) return false;
        max_written_end = std::max(max_written_end, cur_off + mid_len);
        cur_off += mid_len;
        src_off += mid_len;
        rem -= mid_len;
    }

    // 3. Unaligned tail partial page
    if (rem > 0) {
        alignas(kDirectIoAlign) uint8_t page[kDirectIoAlign];
        std::memset(page, 0, sizeof(page));
        if (cur_off < orig_size) {
            size_t got = 0;
            int eno = 0;
            if (!pread_full(fd, page, kDirectIoAlign, cur_off, got, eno)) {
                err = sys_err("DirectIO::write_parallel tail pread", eno);
                return false;
            }
        }
        std::memcpy(page, src_u8 + src_off, rem);
        int eno = 0;
        if (!pwrite_full(fd, page, kDirectIoAlign, cur_off, eno)) {
            err = sys_err("DirectIO::write_parallel tail pwrite", eno);
            return false;
        }
        max_written_end = std::max(max_written_end, cur_off + kDirectIoAlign);
    }

    if (max_written_end > target_size) {
        int eno = 0;
        if (!ftruncate_retry(fd, target_size, eno)) {
            err = sys_err("DirectIO::write_parallel ftruncate", eno);
            return false;
        }
    }
    return true;
}

bool DirectIO::commit_atomic(int fd, const std::string& tmp_path, const std::string& final_path, std::string& err) {
    if (fd >= 0) {
        int eno = 0;
        const bool ok = fsync_retry(fd, eno);
        ::close(fd);
        if (!ok) {
            err = sys_err("DirectIO::commit_atomic fsync", eno);
            return false;
        }
    }
    if (::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
        err = sys_err("DirectIO::commit_atomic rename", errno);
        return false;
    }
    // Best-effort fsync of parent directory so the rename is durable.
    std::string dir = ".";
    const size_t slash = final_path.find_last_of('/');
    if (slash != std::string::npos) {
        dir = (slash == 0) ? "/" : final_path.substr(0, slash);
    }
    const int dfd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dfd >= 0) {
        int eno = 0;
        (void)fsync_retry(dfd, eno);
        ::close(dfd);
    }
    return true;
}

void DirectIO::warm_pool(int n_threads) {
    const int T = std::clamp(n_threads <= 0 ? kDefaultIoThreads : n_threads, 1, DirectIoThreadPool::kMaxPoolThreads);
    if (T <= 1) return;
    run_workers(T, [](int, int) {});
}

}  // namespace strata::q4lite
