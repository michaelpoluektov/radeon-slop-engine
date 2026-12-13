// engine/src/io/embed_disk.cpp - Disk-offloaded embed_tokens reader with fixed-size
// bounded LRU cache (open-addressing hash table + intrusive doubly-linked list + pre-allocated
// flat byte slab + persistent 4-thread O_DIRECT prefill gather). Zero heap allocs after init().
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "q4/storage_io.hpp"

#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace strata::q4lite {

namespace {

constexpr int kTotalWorkers = 4;               // Thread 0 = caller, threads 1..3 = persistent workers
constexpr int kBgWorkers = kTotalWorkers - 1;
constexpr int kPrefillParallelMinN = 16;       // Use dedup + parallel gather for batches N >= 16
constexpr int kPrefillParallelMinUnique = 4;   // Wake workers when at least 4 unique disk misses
constexpr int kTileCap = 2048;                 // Fixed tile size for zero-alloc dedup in gather_rows (1 pass for 2K chunks)
constexpr int kDedupCap = 4096;                // Power of 2 >= 2 * kTileCap
constexpr uint32_t kDedupMask = static_cast<uint32_t>(kDedupCap - 1);
constexpr int kAsyncMaxN = 4096;               // Max rows per zero-alloc async prefetch call

inline uint32_t mix_token_id(int32_t key) noexcept {
    uint32_t h = static_cast<uint32_t>(key) * 2654435761u;
    h ^= h >> 16;
    return h;
}

bool pread_some(int fd, void* buf, size_t len, uint64_t off, size_t& got_out, int& eno_out) {
    got_out = 0;
    eno_out = 0;
    auto* p = static_cast<uint8_t*>(buf);
    while (got_out < len) {
        const ssize_t r = ::pread(fd, p + got_out, len - got_out, static_cast<off_t>(off + got_out));
        if (r > 0) {
            got_out += static_cast<size_t>(r);
        } else if (r == 0) {
            return true;
        } else {
            if (errno == EINTR) continue;
            eno_out = errno;
            return false;
        }
    }
    return true;
}

}  // namespace

struct EmbedDiskStore::Impl {
    int fd = -1;
    bool is_direct = false;
    uint64_t embed_offset = 0;
    int vocab_size = 0;
    size_t row_bytes = 0;

    // Bounded LRU cache (allocated once in init(), zero dynamic allocations afterward)
    int cap = 0;
    int used = 0;
    int32_t head = -1;  // MRU
    int32_t tail = -1;  // LRU
    uint32_t ht_mask = 0;
    std::vector<int32_t> ht_key;
    std::vector<int32_t> ht_slot;
    std::vector<int32_t> prev;
    std::vector<int32_t> next;
    std::vector<int32_t> slot_key;
    std::vector<uint8_t> slab;

    // Pre-allocated 4 KiB-aligned bounce buffers (one per worker thread)
    uint8_t* io_bufs = nullptr;
    size_t io_stride = 0;

    // Pre-allocated prefill batch tile scratch (zero dynamic allocations in gather_rows)
    int miss_pos[kTileCap]{};
    int miss_to_unique[kTileCap]{};
    int unique_id[kTileCap]{};
    int unique_first_pos[kTileCap]{};
    int32_t dedup_key[kDedupCap]{};
    int32_t dedup_val[kDedupCap]{};
    uint32_t dedup_touched[kTileCap]{};

    // Counters
    uint64_t hits = 0;
    uint64_t misses = 0;

    // Persistent worker pool for parallel prefill reads (3 background threads + caller thread = 4)
    std::mutex api_mu;
    std::mutex work_mu;
    std::condition_variable cv_start;
    std::condition_variable cv_done;
    std::thread bg_threads[kBgWorkers];
    bool workers_started = false;
    bool stop = false;
    uint64_t job_gen = 0;
    int active_workers = 0;

    const int* job_uids = nullptr;
    const int* job_upos = nullptr;
    uint8_t* job_dst_base = nullptr;
    int job_count = 0;
    std::atomic<int> job_next{0};
    std::atomic<int> job_err_no{0};
    std::atomic<int> job_err_id{-1};
    std::atomic<bool> job_eof{false};

    // Persistent async prefetch thread (zero heap allocs after init())
    std::mutex async_mu;
    std::condition_variable cv_async_start;
    std::condition_variable cv_async_done;
    std::thread async_thread;
    bool async_started = false;
    bool async_stop = false;
    bool async_busy = false;
    bool async_done = false;
    bool async_ok = true;
    int async_n = 0;
    uint8_t* async_dst = nullptr;
    int async_ids[kAsyncMaxN]{};
    char async_err[256]{};

    ~Impl() { shutdown(); }

    void shutdown() {
        if (async_started) {
            {
                std::lock_guard<std::mutex> lk(async_mu);
                async_stop = true;
            }
            cv_async_start.notify_all();
            if (async_thread.joinable()) async_thread.join();
            async_started = false;
            async_stop = false;
            async_busy = false;
            async_done = false;
        }
        if (workers_started) {
            {
                std::lock_guard<std::mutex> lk(work_mu);
                stop = true;
            }
            cv_start.notify_all();
            for (int i = 0; i < kBgWorkers; ++i) {
                if (bg_threads[i].joinable()) bg_threads[i].join();
            }
            workers_started = false;
            stop = false;
        }
        DirectIO::close_fd(fd);
        is_direct = false;
        std::free(io_bufs);
        io_bufs = nullptr;
        io_stride = 0;
        ht_key.clear();
        ht_slot.clear();
        prev.clear();
        next.clear();
        slot_key.clear();
        slab.clear();
        cap = used = 0;
        head = tail = -1;
    }

    // ---- O(1) open-addressing hash table with tombstone-free backward-shift deletion ----
    inline int32_t ht_find(int32_t key) const noexcept {
        if (cap == 0) return -1;
        uint32_t idx = mix_token_id(key) & ht_mask;
        while (ht_key[idx] != -1) {
            if (ht_key[idx] == key) return ht_slot[idx];
            idx = (idx + 1u) & ht_mask;
        }
        return -1;
    }

    inline void ht_insert(int32_t key, int32_t slot) noexcept {
        uint32_t idx = mix_token_id(key) & ht_mask;
        while (ht_key[idx] != -1) idx = (idx + 1u) & ht_mask;
        ht_key[idx] = key;
        ht_slot[idx] = slot;
    }

    inline void ht_erase(int32_t key) noexcept {
        uint32_t idx = mix_token_id(key) & ht_mask;
        while (ht_key[idx] != -1 && ht_key[idx] != key) idx = (idx + 1u) & ht_mask;
        if (ht_key[idx] == -1) return;
        uint32_t hole = idx;
        uint32_t cur = (hole + 1u) & ht_mask;
        while (ht_key[cur] != -1) {
            const uint32_t ideal = mix_token_id(ht_key[cur]) & ht_mask;
            if (((hole - ideal) & ht_mask) < ((cur - ideal) & ht_mask)) {
                ht_key[hole] = ht_key[cur];
                ht_slot[hole] = ht_slot[cur];
                hole = cur;
            }
            cur = (cur + 1u) & ht_mask;
        }
        ht_key[hole] = -1;
        ht_slot[hole] = -1;
    }

    // ---- O(1) intrusive doubly-linked list LRU ----
    inline void move_to_front(int32_t s) noexcept {
        if (s == head) return;
        const int32_t p = prev[s];
        const int32_t n = next[s];
        if (p != -1) next[p] = n;
        if (n != -1) prev[n] = p;
        else tail = p;
        prev[s] = -1;
        next[s] = head;
        if (head != -1) prev[head] = s;
        else tail = s;
        head = s;
    }

    inline void lru_put(int32_t key, const uint8_t* data) noexcept {
        if (cap == 0) return;
        const int32_t existing = ht_find(key);
        if (existing != -1) {
            move_to_front(existing);
            return;
        }
        int32_t s = -1;
        if (used < cap) {
            s = used++;
            prev[s] = -1;
            next[s] = head;
            if (head != -1) prev[head] = s;
            else tail = s;
            head = s;
        } else {
            s = tail;
            ht_erase(slot_key[s]);
            move_to_front(s);
        }
        slot_key[s] = key;
        ht_insert(key, s);
        std::memcpy(slab.data() + static_cast<size_t>(s) * row_bytes, data, row_bytes);
    }

    // ---- Single-row O_DIRECT pread using thread `tid`'s pre-allocated aligned scratch ----
    bool read_row_disk(int tid, int token_id, uint8_t* out_row, int& eno, bool& eof) const noexcept {
        eno = 0;
        eof = false;
        const uint64_t row_off = embed_offset + static_cast<uint64_t>(token_id) * row_bytes;
        if (!is_direct) {
            size_t got = 0;
            if (!pread_some(fd, out_row, row_bytes, row_off, got, eno)) return false;
            if (got < row_bytes) {
                eof = true;
                return false;
            }
            return true;
        }
        const uint64_t a_off = row_off & ~static_cast<uint64_t>(kDirectIoAlign - 1);
        const size_t skip = static_cast<size_t>(row_off - a_off);
        const uint64_t a_end = (row_off + row_bytes + kDirectIoAlign - 1) & ~static_cast<uint64_t>(kDirectIoAlign - 1);
        const size_t a_len = static_cast<size_t>(a_end - a_off);
        uint8_t* buf = io_bufs + static_cast<size_t>(tid) * io_stride;
        size_t got = 0;
        if (!pread_some(fd, buf, a_len, a_off, got, eno)) return false;
        if (got < skip + row_bytes) {
            eof = true;
            return false;
        }
        std::memcpy(out_row, buf + skip, row_bytes);
        return true;
    }

    void run_job_slice(int tid) {
        for (;;) {
            if (job_err_id.load(std::memory_order_relaxed) != -1) return;
            const int u = job_next.fetch_add(1, std::memory_order_relaxed);
            if (u >= job_count) return;
            const int id = job_uids[u];
            uint8_t* dst = job_dst_base + static_cast<size_t>(job_upos[u]) * row_bytes;
            int eno = 0;
            bool eof = false;
            if (!read_row_disk(tid, id, dst, eno, eof)) {
                int expected = -1;
                if (job_err_id.compare_exchange_strong(expected, id, std::memory_order_relaxed)) {
                    job_err_no.store(eno, std::memory_order_relaxed);
                    job_eof.store(eof, std::memory_order_relaxed);
                }
                return;
            }
        }
    }

    void worker_loop(int tid) {
        uint64_t seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(work_mu);
                cv_start.wait(lk, [&] { return stop || job_gen != seen; });
                if (stop) return;
                seen = job_gen;
            }
            run_job_slice(tid);
            {
                std::lock_guard<std::mutex> lk(work_mu);
                if (--active_workers == 0) cv_done.notify_one();
            }
        }
    }

    bool dispatch_parallel(const int* uids, const int* upos, int count, uint8_t* dst_base, std::string& err) {
        {
            std::lock_guard<std::mutex> lk(work_mu);
            job_uids = uids;
            job_upos = upos;
            job_dst_base = dst_base;
            job_count = count;
            job_next.store(0, std::memory_order_relaxed);
            job_err_no.store(0, std::memory_order_relaxed);
            job_err_id.store(-1, std::memory_order_relaxed);
            job_eof.store(false, std::memory_order_relaxed);
            active_workers = kBgWorkers;
            ++job_gen;
        }
        cv_start.notify_all();
        run_job_slice(0);
        {
            std::unique_lock<std::mutex> lk(work_mu);
            cv_done.wait(lk, [&] { return active_workers == 0; });
        }
        const int failed_id = job_err_id.load(std::memory_order_relaxed);
        if (failed_id != -1) {
            if (job_eof.load(std::memory_order_relaxed)) {
                err = "EmbedDiskStore: unexpected EOF reading token " + std::to_string(failed_id);
            } else {
                err = "EmbedDiskStore: pread failed for token " + std::to_string(failed_id) + ": " +
                      std::strerror(job_err_no.load(std::memory_order_relaxed));
            }
            return false;
        }
        return true;
    }

    bool gather_rows_locked(const int* ids, int N, uint8_t* dst, std::string& err) {
        std::lock_guard<std::mutex> api_lk(api_mu);
        const size_t rb = row_bytes;

        // Fast path: single-token decode (N == 1) and small batches (N < 16) — zero worker wakeups, zero allocs.
        if (N < kPrefillParallelMinN) {
            for (int i = 0; i < N; ++i) {
                const int id = ids[i];
                if (id < 0 || id >= vocab_size) {
                    err = "EmbedDiskStore::gather_rows: token id " + std::to_string(id) + " out of range";
                    return false;
                }
                uint8_t* out_row = dst + static_cast<size_t>(i) * rb;
                const int32_t slot = ht_find(id);
                if (slot != -1) {
                    move_to_front(slot);
                    ++hits;
                    std::memcpy(out_row, slab.data() + static_cast<size_t>(slot) * rb, rb);
                } else {
                    ++misses;
                    int eno = 0;
                    bool eof = false;
                    if (!read_row_disk(0, id, out_row, eno, eof)) {
                        err = eof ? ("EmbedDiskStore: unexpected EOF reading token " + std::to_string(id))
                                  : ("EmbedDiskStore: pread failed for token " + std::to_string(id) + ": " +
                                     std::strerror(eno));
                        return false;
                    }
                    lru_put(id, out_row);
                }
            }
            return true;
        }

        // Prefill path (N >= 16): tiled cache probe + zero-alloc miss dedup + 4-thread parallel O_DIRECT gather.
        for (int base = 0; base < N; base += kTileCap) {
            const int tile_n = std::min(kTileCap, N - base);
            uint8_t* tile_dst = dst + static_cast<size_t>(base) * rb;
            int n_miss = 0;
            int n_unique = 0;

            for (int i = 0; i < tile_n; ++i) {
                const int id = ids[base + i];
                if (id < 0 || id >= vocab_size) {
                    for (int k = 0; k < n_unique; ++k) dedup_key[dedup_touched[k]] = -1;
                    err = "EmbedDiskStore::gather_rows: token id " + std::to_string(id) + " out of range";
                    return false;
                }
                const int32_t slot = ht_find(id);
                if (slot != -1) {
                    move_to_front(slot);
                    ++hits;
                    std::memcpy(tile_dst + static_cast<size_t>(i) * rb, slab.data() + static_cast<size_t>(slot) * rb, rb);
                    continue;
                }

                // Dedup miss within this tile using O(1) open-addressing table.
                uint32_t h = mix_token_id(id) & kDedupMask;
                while (dedup_key[h] != -1 && dedup_key[h] != id) h = (h + 1u) & kDedupMask;
                if (dedup_key[h] == id) {
                    ++hits;  // Coalesced with earlier miss in this same batch
                    miss_pos[n_miss] = i;
                    miss_to_unique[n_miss] = dedup_val[h];
                    ++n_miss;
                } else {
                    ++misses;
                    const int u = n_unique++;
                    dedup_key[h] = id;
                    dedup_val[h] = u;
                    dedup_touched[u] = h;
                    unique_id[u] = id;
                    unique_first_pos[u] = i;
                    miss_pos[n_miss] = i;
                    miss_to_unique[n_miss] = u;
                    ++n_miss;
                }
            }

            // Reset only the buckets touched in this tile (O(n_unique)).
            for (int k = 0; k < n_unique; ++k) dedup_key[dedup_touched[k]] = -1;

            if (n_unique == 0) continue;

            // Read all unique misses into their first-occurrence output row in tile_dst.
            if (n_unique >= kPrefillParallelMinUnique) {
                if (!dispatch_parallel(unique_id, unique_first_pos, n_unique, tile_dst, err)) return false;
            } else {
                for (int u = 0; u < n_unique; ++u) {
                    int eno = 0;
                    bool eof = false;
                    uint8_t* out_row = tile_dst + static_cast<size_t>(unique_first_pos[u]) * rb;
                    if (!read_row_disk(0, unique_id[u], out_row, eno, eof)) {
                        err = eof ? ("EmbedDiskStore: unexpected EOF reading token " + std::to_string(unique_id[u]))
                                  : ("EmbedDiskStore: pread failed for token " + std::to_string(unique_id[u]) + ": " +
                                     std::strerror(eno));
                        return false;
                    }
                }
            }

            // Populate LRU cache and scatter duplicate miss rows in-memory.
            for (int u = 0; u < n_unique; ++u) {
                const uint8_t* row_ptr = tile_dst + static_cast<size_t>(unique_first_pos[u]) * rb;
                lru_put(unique_id[u], row_ptr);
            }
            for (int m = 0; m < n_miss; ++m) {
                const int u = miss_to_unique[m];
                const int pos = miss_pos[m];
                if (pos != unique_first_pos[u]) {
                    std::memcpy(tile_dst + static_cast<size_t>(pos) * rb,
                                tile_dst + static_cast<size_t>(unique_first_pos[u]) * rb, rb);
                }
            }
        }
        return true;
    }

    void async_loop() {
        for (;;) {
            int n = 0;
            uint8_t* dst = nullptr;
            {
                std::unique_lock<std::mutex> lk(async_mu);
                cv_async_start.wait(lk, [&] { return async_stop || async_busy; });
                if (async_stop && !async_busy) return;
                n = async_n;
                dst = async_dst;
            }
            std::string lerr;
            const bool ok = gather_rows_locked(async_ids, n, dst, lerr);
            {
                std::lock_guard<std::mutex> lk(async_mu);
                async_ok = ok;
                if (!ok) {
                    const size_t copy_n = std::min(lerr.size(), sizeof(async_err) - 1);
                    std::memcpy(async_err, lerr.data(), copy_n);
                    async_err[copy_n] = '\0';
                } else {
                    async_err[0] = '\0';
                }
                async_busy = false;
                async_done = true;
            }
            cv_async_done.notify_all();
        }
    }

    bool wait_async_internal(std::string* err_out) {
        std::unique_lock<std::mutex> lk(async_mu);
        cv_async_done.wait(lk, [&] { return !async_busy; });
        if (!async_done) return true;
        async_done = false;
        if (!async_ok) {
            if (err_out) *err_out = async_err;
            return false;
        }
        return true;
    }
};

EmbedDiskStore::~EmbedDiskStore() { close(); }

bool EmbedDiskStore::init(const std::string& model_path, uint64_t embed_file_offset, int vocab_size,
                          size_t row_bytes, int cache_rows, std::string& err) {
    close();
    if (vocab_size <= 0 || row_bytes == 0 || cache_rows < 0) {
        err = "EmbedDiskStore::init: invalid vocab_size, row_bytes, or cache_rows";
        return false;
    }

    auto* impl = new Impl();
    if (!DirectIO::open_ro(model_path, impl->fd, impl->is_direct, err)) {
        delete impl;
        return false;
    }

    struct stat st {};
    if (::fstat(impl->fd, &st) != 0) {
        err = std::string("EmbedDiskStore::init fstat: ") + std::strerror(errno);
        delete impl;
        return false;
    }
    const uint64_t total_embed_bytes = static_cast<uint64_t>(vocab_size) * static_cast<uint64_t>(row_bytes);
    const uint64_t file_bytes = st.st_size > 0 ? static_cast<uint64_t>(st.st_size) : 0;
    if (embed_file_offset > file_bytes || total_embed_bytes > file_bytes - embed_file_offset) {
        err = "EmbedDiskStore::init: embed table exceeds file size";
        delete impl;
        return false;
    }

    impl->embed_offset = embed_file_offset;
    impl->vocab_size = vocab_size;
    impl->row_bytes = row_bytes;
    impl->cap = cache_rows;

    // Worst-case aligned O_DIRECT read span for one row (8 KiB for row_bytes = 2096).
    impl->io_stride = ((row_bytes + kDirectIoAlign - 1) & ~(kDirectIoAlign - 1)) + kDirectIoAlign;
    void* raw_io = nullptr;
    if (posix_memalign(&raw_io, kDirectIoAlign, impl->io_stride * static_cast<size_t>(kTotalWorkers)) != 0 || !raw_io) {
        err = "EmbedDiskStore::init: failed to allocate aligned I/O bounce buffers";
        delete impl;
        return false;
    }
    impl->io_bufs = static_cast<uint8_t*>(raw_io);

    if (cache_rows > 0) {
        uint32_t ht_cap = 16;
        const uint64_t want = static_cast<uint64_t>(cache_rows) * 2ull;
        while (ht_cap < want) ht_cap <<= 1;
        impl->ht_mask = ht_cap - 1u;
        impl->ht_key.assign(ht_cap, -1);
        impl->ht_slot.assign(ht_cap, -1);
        impl->prev.assign(static_cast<size_t>(cache_rows), -1);
        impl->next.assign(static_cast<size_t>(cache_rows), -1);
        impl->slot_key.assign(static_cast<size_t>(cache_rows), -1);
        impl->slab.resize(static_cast<size_t>(cache_rows) * row_bytes);
    }

    std::fill_n(impl->dedup_key, kDedupCap, -1);

    for (int i = 0; i < kBgWorkers; ++i) {
        impl->bg_threads[i] = std::thread([impl, tid = i + 1]() { impl->worker_loop(tid); });
    }
    impl->workers_started = true;
    impl->async_thread = std::thread([impl]() { impl->async_loop(); });
    impl->async_started = true;

    p_ = impl;
    return true;
}

void EmbedDiskStore::close() {
    if (p_) {
        delete p_;
        p_ = nullptr;
    }
}

bool EmbedDiskStore::active() const { return p_ != nullptr && p_->fd >= 0; }

bool EmbedDiskStore::gather_rows(const int* ids, int N, uint8_t* dst, std::string& err) {
    if (N <= 0) return true;
    if (!p_ || p_->fd < 0 || !ids || !dst) {
        err = "EmbedDiskStore::gather_rows: store not initialized or invalid args";
        return false;
    }
    (void) p_->wait_async_internal(nullptr);
    return p_->gather_rows_locked(ids, N, dst, err);
}

bool EmbedDiskStore::gather_rows_async(const int* ids, int N, uint8_t* dst, std::string& err) {
    if (N < 0 || N > kAsyncMaxN) {
        err = "EmbedDiskStore::gather_rows_async: N out of range";
        return false;
    }
    if (!p_ || p_->fd < 0) {
        err = "EmbedDiskStore::gather_rows_async: store not initialized";
        return false;
    }
    if (N == 0) return true;
    if (!ids || !dst) {
        err = "EmbedDiskStore::gather_rows_async: invalid ids or dst";
        return false;
    }
    (void) p_->wait_async_internal(nullptr);
    {
        std::lock_guard<std::mutex> lk(p_->async_mu);
        std::memcpy(p_->async_ids, ids, static_cast<size_t>(N) * sizeof(int));
        p_->async_dst = dst;
        p_->async_n = N;
        p_->async_ok = true;
        p_->async_err[0] = '\0';
        p_->async_done = false;
        p_->async_busy = true;
    }
    p_->cv_async_start.notify_one();
    return true;
}

bool EmbedDiskStore::gather_rows_wait(std::string& err) {
    if (!p_) return true;
    return p_->wait_async_internal(&err);
}

bool EmbedDiskStore::read_contiguous(int start_row, int count, uint8_t* dst, std::string& err) const {
    if (!p_ || p_->fd < 0) { err = "EmbedDiskStore::read_contiguous: not initialized"; return false; }
    if (count <= 0) return true;
    if (start_row < 0 || start_row + count > p_->vocab_size) {
        err = "EmbedDiskStore::read_contiguous: range out of bounds";
        return false;
    }
    const uint64_t off = p_->embed_offset + static_cast<uint64_t>(start_row) * p_->row_bytes;
    const size_t bytes = static_cast<size_t>(count) * p_->row_bytes;
    return DirectIO::read_parallel(p_->fd, p_->is_direct, off, dst, bytes, kDefaultIoThreads, err);
}

size_t EmbedDiskStore::row_bytes() const { return p_ ? p_->row_bytes : 0; }
size_t EmbedDiskStore::cache_bytes() const { return p_ ? p_->slab.size() : 0; }
uint64_t EmbedDiskStore::cache_hits() const { return p_ ? p_->hits : 0; }
uint64_t EmbedDiskStore::cache_misses() const { return p_ ? p_->misses : 0; }

}  // namespace strata::q4lite
