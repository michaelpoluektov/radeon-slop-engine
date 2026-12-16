// src/ngram/ple_reader.cpp - see include/strata/ngram/ple_reader.hpp.
#include "strata/ngram/ple_reader.hpp"
#include "strata/platform/aux_cpus.hpp"
#include "strata/core/progress.hpp"   // #4682: a completed table read is progress for the serve watchdog
#include "q4/fixed_containers.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <mutex>
#include <thread>

namespace strata::ngram {

using platform::Completion;
using platform::DirectFile;
using platform::now_us;

double ReaderStats::percentile(double q) const {
    if (read_us.empty()) return 0.0;
    std::vector<float> v(read_us);
    const size_t k = std::min(v.size() - 1, (size_t) (q * (double) (v.size() - 1) + 0.5));
    std::nth_element(v.begin(), v.begin() + (ptrdiff_t) k, v.end());
    return v[k];
}

namespace {

constexpr size_t LATENCY_RING = 65536;
constexpr uint32_t WAYS = 8;
constexpr uint32_t EMPTY = 0xFFFFFFFFu;

/// Set-associative row cache: 8 ways per set, round-robin replacement inside a set. Bounded by construction.
struct RowCache {
    uint64_t sets = 0;
    uint32_t rb = ROW_BYTES;        // bytes per row
    std::vector<uint32_t> keys;     // sets * WAYS
    std::vector<uint8_t> data;      // sets * WAYS * rb
    std::vector<uint8_t> next;      // per-set replacement pointer
    uint64_t used = 0;

    void init(uint64_t rows, uint32_t row_bytes = ROW_BYTES) {
        sets = rows / WAYS;
        rb = row_bytes;
        keys.assign(sets * WAYS, EMPTY);
        data.assign(sets * WAYS * rb, 0);
        next.assign(sets, 0);
        used = 0;
    }
    static uint64_t mix(uint32_t r) {
        uint64_t x = r * 0x9E3779B97F4A7C15ull;
        return x ^ (x >> 29);
    }
    const uint8_t* find(uint32_t row) const {
        if (sets == 0) return nullptr;
        const uint64_t s = mix(row) % sets;
        for (uint32_t w = 0; w < WAYS; ++w)
            if (keys[s * WAYS + w] == row) return &data[(s * WAYS + w) * rb];
        return nullptr;
    }
    void insert(uint32_t row, const uint8_t* bytes) {
        if (sets == 0 || find(row) != nullptr) return;
        const uint64_t s = mix(row) % sets;
        uint32_t w = next[s];
        next[s] = (uint8_t) ((w + 1) % WAYS);
        if (keys[s * WAYS + w] == EMPTY) ++used;
        keys[s * WAYS + w] = row;
        std::memcpy(&data[(s * WAYS + w) * rb], bytes, rb);
    }
};

constexpr uint32_t kNoUse = 0xFFFFFFFFu;
constexpr size_t kMaxTickets = 64;
constexpr size_t kQueueCap = 65536;
constexpr size_t kUsePoolInit = 65536;
constexpr size_t kDedupCap = 131072;  // power of 2; covers up to --chunk 4096 (65536 rows) with <=50% load and 0 post-seal allocs

struct Use {
    uint32_t row;
    uint32_t in_page;      // byte offset of the row inside the read buffer
    uint8_t* dst;
};

struct UseNode {
    Use u;
    uint32_t next = kNoUse;
};

struct Job {
    uint64_t offset = 0;   // aligned file offset
    uint32_t length = 0;   // PAGE or 2 * PAGE (a row that straddles a page boundary)
    uint32_t ticket = 0;
    uint32_t use_head = kNoUse;
    uint32_t use_tail = kNoUse;
    double issued_us = 0;
    bool keepalive = false;// no rows and no ticket: it only keeps the SSD awake (`set_keepalive`)
};

struct Miss {
    uint64_t first;
    uint32_t length;
    uint32_t row;
    uint32_t in_page;
    uint32_t order;
    uint8_t* dst;
};

struct TicketState {
    uint32_t id = 0;
    uint32_t pending = 0;  // jobs not yet completed
    bool in_use = false;
};

}  // namespace

// THREADING. With `io_thread` (the default) one worker thread owns every DirectFile call: it submits queued jobs
// and reaps completions, so `issue` on the caller's thread only builds jobs and wakes it (~11 us per ReadFile
// no longer lands on the host loop). `mu` guards everything below except `file`, which only the worker touches
// (plus `wake`, which is thread-safe). Without `io_thread` the caller does all of it, as before.
struct PleReader::Impl {
    DirectFile file;
    uint64_t table_offset = 0;
    uint64_t n_rows = 0;
    uint32_t row_bytes = ROW_BYTES;
    uint32_t max_inflight = 0;
    uint8_t* slab = nullptr;              // max_inflight slots of 2 pages
    std::vector<uint32_t> free_slots;
    std::vector<Job> inflight;            // indexed by slot
    std::vector<Completion> delayed;      // completed but held back by fault injection
    strata::q4lite::FixedRing<Job, kQueueCap> queue;  // not yet submitted (zero-heap ring)
    TicketState tickets[kMaxTickets] = {};
    uint32_t next_ticket = 1;
    // Intrusive zero-alloc pool of UseNodes (pre-allocated in open()).
    std::vector<UseNode> use_pool;
    uint32_t free_use_head = kNoUse;
    // Reusable prefill page-dedup scratch (pre-allocated in open()).
    std::vector<uint64_t> dedup_keys;
    std::vector<uint32_t> dedup_vals;
    std::vector<uint32_t> dedup_stamps;
    uint32_t dedup_gen = 0;
    std::vector<Job> prefill_jobs;
    RowCache cache;
    ReaderStats stats;
    size_t ring_pos = 0;
    double delay_us = 0;
    std::string error;
    // the keep-alive (`set_keepalive`), steady-clock microseconds; `keep_us` 0 = off
    double keep_us = 0;
    double keep_window_us = 0;
    double last_issue_us = 0;             // the last `issue`
    double last_read_us = 0;              // the last read that went out, rows or keep-alive
    uint64_t rng = 0x9E3779B97F4A7C15ull;

    bool threaded = false;
    bool stop = false;
    std::mutex mu;
    std::condition_variable cv_work;      // worker: there is something to submit
    std::condition_variable cv_done;      // collectors: a ticket may have completed
    std::thread worker;

    void init_use_pool(size_t cap) {
        use_pool.resize(cap);
        for (size_t i = 0; i + 1 < cap; ++i) use_pool[i].next = static_cast<uint32_t>(i + 1);
        use_pool[cap - 1].next = kNoUse;
        free_use_head = 0;
    }

    uint32_t alloc_use(const Use& u) {
        if (free_use_head == kNoUse) {
            const size_t old_n = use_pool.size();
            const size_t new_n = old_n ? old_n * 2 : kUsePoolInit;
            use_pool.resize(new_n);
            for (size_t i = old_n; i + 1 < new_n; ++i) use_pool[i].next = static_cast<uint32_t>(i + 1);
            use_pool[new_n - 1].next = kNoUse;
            free_use_head = static_cast<uint32_t>(old_n);
        }
        const uint32_t idx = free_use_head;
        free_use_head = use_pool[idx].next;
        use_pool[idx].u = u;
        use_pool[idx].next = kNoUse;
        return idx;
    }

    void append_use(Job& j, const Use& u) {
        const uint32_t idx = alloc_use(u);
        if (j.use_head == kNoUse) {
            j.use_head = j.use_tail = idx;
        } else {
            use_pool[j.use_tail].next = idx;
            j.use_tail = idx;
        }
    }

    void release_uses(Job& j) noexcept {
        if (j.use_head != kNoUse) {
            use_pool[j.use_tail].next = free_use_head;
            free_use_head = j.use_head;
            j.use_head = j.use_tail = kNoUse;
        }
    }

    TicketState* find_ticket(uint32_t id) noexcept {
        for (size_t i = 0; i < kMaxTickets; ++i) {
            if (tickets[i].in_use && tickets[i].id == id) return &tickets[i];
        }
        return nullptr;
    }

    TicketState* alloc_ticket(uint32_t id) noexcept {
        for (size_t i = 0; i < kMaxTickets; ++i) {
            if (!tickets[i].in_use) {
                tickets[i].id = id;
                tickets[i].pending = 0;
                tickets[i].in_use = true;
                return &tickets[i];
            }
        }
        return nullptr;
    }

    void erase_ticket(TicketState* ts) noexcept {
        if (!ts) return;
        ts->in_use = false;
        ts->id = 0;
        ts->pending = 0;
    }

    void clear_tickets() noexcept {
        for (size_t i = 0; i < kMaxTickets; ++i) tickets[i] = TicketState{};
    }

    void dec_ticket(uint32_t id) noexcept {
        if (TicketState* ts = find_ticket(id); ts && ts->pending > 0) --ts->pending;
    }

    uint8_t* slot_buf(uint32_t s) { return slab + (size_t) s * 2 * PAGE; }
    bool busy() const { return free_slots.size() < max_inflight || !delayed.empty(); }

    void cancel_queued() {
        while (!queue.empty()) {
            Job job = queue.front();
            queue.pop_front();
            dec_ticket(job.ticket);
            release_uses(job);
        }
    }

    void record_latency(double us) {
        stats.read_us_sum += us;
        if (stats.read_us.size() < LATENCY_RING) stats.read_us.push_back((float) us);
        else stats.read_us[ring_pos++ % LATENCY_RING] = (float) us;
    }

    bool pump() {
        while (!queue.empty() && !free_slots.empty()) {
            const uint32_t s = free_slots.back();
            free_slots.pop_back();
            inflight[s] = queue.front();
            queue.pop_front();
            Job& j = inflight[s];
            j.issued_us = now_us();
            std::string kerr;             // a keep-alive read that cannot go out must not fail the reader
            if (!file.submit(j.offset, slot_buf(s), j.length, s, j.keepalive ? kerr : error)) {
                if (j.keepalive) {                 // no more of them: the SSD may sleep as before
                    keep_us = 0;
                    j.keepalive = false;
                    free_slots.push_back(s);
                    continue;
                }
                release_uses(j);
                dec_ticket(j.ticket);
                free_slots.push_back(s);
                cancel_queued();
                return false;
            }
            last_read_us = j.issued_us;
            if (!j.keepalive) {                    // a keep-alive read counts when it completes (`finish`)
                stats.submit_us += now_us() - j.issued_us;
                ++stats.reads;
            }
        }
        return true;
    }

    /// When the next keep-alive read is due, or < 0 when none is: it is off, the reader failed, or no rows
    /// were asked for within the window (then the SSD may sleep; the next `issue` re-arms it).
    double keepalive_due(double now) const {
        if (keep_us <= 0 || !error.empty() || last_issue_us <= 0 || now - last_issue_us > keep_window_us) return -1;
        return last_read_us + keep_us;
    }

    /// One page of the table, a different one each time, so the SSD really reads (not its controller's buffer).
    void queue_keepalive() {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        const uint64_t first = table_offset / PAGE, end = (table_offset + n_rows * (uint64_t) row_bytes) / PAGE;
        Job j;
        j.offset = (first + (end > first ? rng % (end - first) : 0)) * PAGE;
        j.length = PAGE;
        j.keepalive = true;
        (void) queue.try_push_back(j);
    }

    bool finish(const Completion& c) {
        const uint32_t s = (uint32_t) c.tag;
        if (s >= inflight.size()) {
            error = "PleReader: invalid table-read completion";
            cancel_queued();
            return false;
        }
        Job& j = inflight[s];
        if (j.keepalive) {                         // no rows: it counts once it is done, with how long it took;
            if (c.ok) {                            // a failed one turns the keep-alive off, not the reader
                ++stats.keepalive_reads;
                stats.keepalive_us_max = std::max(stats.keepalive_us_max, now_us() - j.issued_us);
            } else {
                keep_us = 0;
            }
            j.keepalive = false;
            free_slots.push_back(s);
            return error.empty() ? pump() : true;
        }
        if (!c.ok) {
            error = "PleReader: a table read failed";
            cancel_queued();
            release_uses(j);
            dec_ticket(j.ticket);
            free_slots.push_back(s);
            return false;
        }
        strata::core::progress_beat();   // #4682: a slow drive that still returns rows is not a stopped engine (--ple-io direct: random 4 KiB reads, 16 a token)
        record_latency(now_us() - j.issued_us);
        stats.bytes += c.bytes;
        const uint8_t* buf = slot_buf(s);
        for (uint32_t ui = j.use_head; ui != kNoUse; ui = use_pool[ui].next) {
            const Use& u = use_pool[ui].u;
            if (u.in_page + row_bytes > c.bytes) {
                error = "PleReader: short read inside the table";
                cancel_queued();
                release_uses(j);
                dec_ticket(j.ticket);
                free_slots.push_back(s);
                return false;
            }
        }
        for (uint32_t ui = j.use_head; ui != kNoUse; ui = use_pool[ui].next) {
            const Use& u = use_pool[ui].u;
            std::memcpy(u.dst, buf + u.in_page, row_bytes);
            cache.insert(u.row, buf + u.in_page);
        }
        dec_ticket(j.ticket);
        release_uses(j);
        free_slots.push_back(s);
        return error.empty() ? pump() : true;
    }

    /// Completions (or wake packets) just returned by `file.wait`, applying fault injection.
    bool process(const Completion* got, int n) {
        bool ok = true;
        for (int i = 0; i < n; ++i) {
            if (got[i].tag == DirectFile::WAKE_TAG) continue;
            if (got[i].tag >= inflight.size()) {
                error = "PleReader: invalid table-read completion";
                cancel_queued();
                ok = false;
                continue;
            }
            if (delay_us > 0 && now_us() - inflight[(uint32_t) got[i].tag].issued_us < delay_us) {
                delayed.push_back(got[i]);
                ++stats.late_injected;
                continue;
            }
            if (!finish(got[i])) ok = false;   // drain the rest of this batch so no completed slot is stranded
        }
        return ok;
    }

    bool release_delayed() {
        const double now = now_us();
        for (size_t i = 0; i < delayed.size();) {
            if (now - inflight[(uint32_t) delayed[i].tag].issued_us >= delay_us) {
                const Completion c = delayed[i];
                delayed.erase(delayed.begin() + (ptrdiff_t) i);
                if (!finish(c)) return false;
            } else {
                ++i;
            }
        }
        return true;
    }

    /// Caller-thread mode: process whatever has completed; blocks up to `timeout_ms` for the first completion.
    bool drain(int timeout_ms) {
        Completion got[64];
        if (!delayed.empty()) {
            if (!release_delayed()) return false;
            timeout_ms = 0;                        // keep polling the held completions
        }
        const int n = file.wait(got, 64, timeout_ms);
        return process(got, n);
    }

    void worker_loop() {
        std::unique_lock<std::mutex> lk(mu);
        for (;;) {
            // Idle: wait for work. While rows are being asked for, the wait ends in time for a keep-alive read.
            while (!(stop || !queue.empty() || busy())) {
                const double now = now_us();
                const double due = keepalive_due(now);
                if (due < 0) cv_work.wait(lk);
                else if (now >= due) queue_keepalive();
                else cv_work.wait_for(lk, std::chrono::microseconds(std::max<int64_t>(1000, (int64_t) (due - now))));
            }
            if (stop && !busy()) break;
            if (error.empty() && !pump() && error.empty()) error = "PleReader: submit failed";
            if (!delayed.empty() && !release_delayed() && error.empty()) error = "PleReader: read failed";
            if (!error.empty()) {
                cv_done.notify_all();
                if (!busy()) { cv_work.wait(lk, [&] { return stop; }); break; }
            }
            if (!busy()) { cv_done.notify_all(); continue; }
            // Block in the port WITHOUT the lock, so `issue` can queue work; `issue` wakes us with a packet.
            const int timeout = delayed.empty() ? -1 : 0;
            lk.unlock();
            Completion got[64];
            const int n = file.wait(got, 64, timeout);
            lk.lock();
            if (!process(got, n) && error.empty()) error = "PleReader: read failed";
            cv_done.notify_all();
        }
    }
};

PleReader::PleReader() : impl_(new Impl) {}
PleReader::~PleReader() {
    close();
    delete impl_;
}

bool PleReader::open(const std::string& path, uint64_t table_offset, uint64_t n_rows, uint32_t max_inflight,
                     uint64_t cache_rows, std::string& err, bool io_thread, uint32_t row_bytes) {
    close();
    if (max_inflight == 0 || max_inflight > 1024) { err = "PleReader: max_inflight must be 1..1024"; return false; }
    if (row_bytes == 0 || row_bytes > PAGE) { err = "PleReader: row_bytes must be 1..4096"; return false; }
    if (!impl_->file.open(path, err)) return false;
    impl_->row_bytes = row_bytes;
    if (table_offset + n_rows * (uint64_t) row_bytes > impl_->file.size()) {
        err = "PleReader: the table extends past the end of " + path;
        close();
        return false;
    }
    impl_->table_offset = table_offset;
    impl_->n_rows = n_rows;
    impl_->max_inflight = max_inflight;
    impl_->slab = (uint8_t*) DirectFile::alloc_aligned((size_t) max_inflight * 2 * PAGE);
    if (impl_->slab == nullptr) { err = "PleReader: cannot allocate read buffers"; close(); return false; }
    impl_->inflight.assign(max_inflight, Job{});
    impl_->free_slots.clear();
    impl_->free_slots.reserve(max_inflight);
    for (uint32_t s = max_inflight; s-- > 0;) impl_->free_slots.push_back(s);
    impl_->delayed.clear();
    impl_->delayed.reserve(max_inflight);
    impl_->init_use_pool(kUsePoolInit);
    impl_->dedup_keys.assign(kDedupCap, 0);
    impl_->dedup_vals.assign(kDedupCap, 0);
    impl_->dedup_stamps.assign(kDedupCap, 0);
    impl_->dedup_gen = 0;
    impl_->prefill_jobs.clear();
    impl_->prefill_jobs.reserve(65536);
    impl_->stats.read_us.reserve(LATENCY_RING);
    impl_->clear_tickets();
    impl_->cache.init(cache_rows, row_bytes);
    impl_->error.clear();
    impl_->keep_us = 0;
    impl_->last_issue_us = impl_->last_read_us = 0;
    impl_->rng = 0x9E3779B97F4A7C15ull ^ (uint64_t) now_us();
    if (impl_->rng == 0) impl_->rng = 1;
    reset_stats();
    impl_->stop = false;
    impl_->threaded = io_thread;
    if (io_thread) {
        try {
            impl_->worker = std::thread([this] { strata::aux_cpus::pin_current_thread(); impl_->worker_loop(); });
        } catch (const std::exception& e) {
            err = std::string("PleReader: cannot create I/O worker: ") + e.what();
            close();
            return false;
        } catch (...) {
            err = "PleReader: cannot create I/O worker";
            close();
            return false;
        }
    }
    return true;
}

void PleReader::close() {
    Impl& m = *impl_;
    if (m.worker.joinable()) {
        {
            std::lock_guard<std::mutex> lk(m.mu);
            m.stop = true;
            m.queue.clear();                       // unsubmitted work is dropped; in-flight reads still drain
        }
        m.cv_work.notify_all();
        m.file.wake();
        m.worker.join();
    }
    // Outstanding reads must finish before their buffers are released (caller-thread mode, or a worker that
    // stopped on an error).
    if (m.file.is_open()) {
        while (m.free_slots.size() < m.max_inflight) {
            Completion c[64];
            const int n = m.file.wait(c, 64, -1);
            if (n == 0) break;
            for (int i = 0; i < n; ++i)
                if (c[i].tag != DirectFile::WAKE_TAG) m.free_slots.push_back((uint32_t) c[i].tag);
        }
    }
    m.file.close();
    DirectFile::free_aligned(m.slab);
    m.slab = nullptr;
    m.queue.clear();
    m.clear_tickets();
    m.delayed.clear();
    m.inflight.clear();
    m.free_slots.clear();
    m.use_pool.clear();
    m.free_use_head = kNoUse;
    m.dedup_keys.clear();
    m.dedup_vals.clear();
    m.dedup_stamps.clear();
    m.dedup_gen = 0;
    m.prefill_jobs.clear();
    m.cache.init(0);
    m.threaded = false;
    m.stop = false;
    m.keep_us = 0;
    m.last_issue_us = m.last_read_us = 0;
}

bool PleReader::is_open() const { return impl_->file.is_open(); }
uint32_t PleReader::row_bytes() const { return impl_->row_bytes; }

PleReader::Ticket PleReader::issue(const uint32_t* rows, size_t n, uint8_t* out_raw) {
    Impl& m = *impl_;
    std::unique_lock<std::mutex> lk(m.mu, std::defer_lock);
    if (m.threaded) lk.lock();
    const uint32_t id = m.next_ticket++;
    if (m.next_ticket == 0) m.next_ticket = 1;
    const double now = now_us();
    const bool rearm = m.keep_us > 0 && (m.last_issue_us <= 0 || now - m.last_issue_us > m.keep_window_us);
    m.last_issue_us = now;
    TicketState* ts_ptr = m.alloc_ticket(id);
    if (!ts_ptr) {
        m.error = "PleReader: ticket table exhausted";
        return Ticket{0};
    }
    TicketState& ts = *ts_ptr;
    // After a failed read the reader stays failed (`collect` reports `error` until the next `open`) and its worker has
    // parked (worker_loop). A ticket queued now would never be read and `collect` would wait for it for ever, so it
    // is not queued: it has no jobs, and `collect` returns the error at once.
    if (!m.error.empty()) {
        ts.pending = 0;
        return Ticket{id};
    }
    // The common batches -- a decode step's 1..16 rows, the prefetch of PLE_N_HEADS = 16 -- are folded in a fixed stack
    // buffer: no hash table, no temporary job vector, sorted by page offset and merged in one pass straight into the
    // queue.  A batch above kStackMisses (a prompt chunk's thousands of rows) takes the general path below: open-addressed
    // pre-allocated hash table by page, zero heap allocations.
    if (n > UINT32_MAX) {
        m.error = "PleReader: more than 2^32 rows in one issue";
        ts.pending = 0;
        return Ticket{id};
    }
#if defined(STRATA_Q4_PLE_BATCH_BUILD)
    // SpecMoEOff++: up to 16 * 16 = 256 speculative verify rows fold in the zero-alloc stack path (dedup + sort -> 1 QD64 Direct-IO scatter batch).
    // The q4_lite shape only (cmake/strata_geometry.cmake); every other build keeps the 64 below (Flash-Next, Hy4-Flash, ...).
    constexpr size_t kStackMisses = 256;
#else
    constexpr size_t kStackMisses = 64;
#endif
    uint32_t n_jobs = 0;
    if (n <= kStackMisses) {
        Miss misses[kStackMisses];
        size_t n_miss = 0;
        const uint32_t rb = m.row_bytes;
        for (size_t i = 0; i < n; ++i) {
            uint8_t* dst = out_raw + i * rb;
            ++m.stats.requests;
            if (rows[i] >= m.n_rows) {
                std::memset(dst, 0, rb);
                continue;
            }
            if (const uint8_t* hit = m.cache.find(rows[i])) {
                std::memcpy(dst, hit, rb);
                ++m.stats.cache_hits;
                continue;
            }
            const uint64_t at = m.table_offset + (uint64_t) rows[i] * rb;
            const uint64_t first = at / PAGE * PAGE;
            const uint32_t length = (uint32_t) ((at + rb - 1) / PAGE * PAGE - first + PAGE);
            misses[n_miss++] = Miss{first, length, rows[i], (uint32_t) (at - first), (uint32_t) i, dst};
        }
        // Sorted by offset: prefill chunks then read the SSD in near-sequential order, and equal pages sit adjacent.
        if (n_miss > 1) {
            std::sort(misses, misses + n_miss, [](const Miss& a, const Miss& b) {
                return a.first != b.first ? a.first < b.first : a.order < b.order;
            });
        }
        for (size_t k = 0; k < n_miss;) {
            const uint64_t first = misses[k].first;
            size_t end = k + 1;
            uint32_t length = misses[k].length;
            while (end < n_miss && misses[end].first == first) {
                length = std::max(length, misses[end].length);
                ++m.stats.dedup_rows;
                ++end;
            }
            Job j;
            j.offset = first;
            j.length = length;
            j.ticket = id;
            for (; k < end; ++k) m.append_use(j, Use{misses[k].row, misses[k].in_page, misses[k].dst});
            m.queue.push_back(j);
            ++n_jobs;
        }
    } else {
        // Ensure open-addressed dedup table has <50% load factor (never resizes for <=32K rows).
        if (m.dedup_keys.size() < n * 2) {
            size_t cap = kDedupCap;
            while (cap < n * 2) cap <<= 1;
            m.dedup_keys.assign(cap, 0);
            m.dedup_vals.assign(cap, 0);
            m.dedup_stamps.assign(cap, 0);
            m.dedup_gen = 0;
        }
        if (++m.dedup_gen == 0) {
            std::fill(m.dedup_stamps.begin(), m.dedup_stamps.end(), 0u);
            m.dedup_gen = 1;
        }
        const uint32_t gen = m.dedup_gen;
        const size_t mask = m.dedup_keys.size() - 1;
        m.prefill_jobs.clear();
        const uint32_t rb = m.row_bytes;
        for (size_t i = 0; i < n; ++i) {
            uint8_t* dst = out_raw + i * rb;
            ++m.stats.requests;
            if (rows[i] >= m.n_rows) {
                std::memset(dst, 0, rb);
                continue;
            }
            if (const uint8_t* hit = m.cache.find(rows[i])) {
                std::memcpy(dst, hit, rb);
                ++m.stats.cache_hits;
                continue;
            }
            const uint64_t at = m.table_offset + (uint64_t) rows[i] * rb;
            const uint64_t first = at / PAGE * PAGE;
            const uint32_t length = (uint32_t) ((at + rb - 1) / PAGE * PAGE - first + PAGE);
            const uint64_t page_id = first >> 12;
            size_t slot = static_cast<size_t>((page_id * 0x9E3779B97F4A7C15ull) >> 32) & mask;
            bool found = false;
            while (m.dedup_stamps[slot] == gen) {
                if (m.dedup_keys[slot] == first) {
                    Job& j = m.prefill_jobs[m.dedup_vals[slot]];
                    j.length = std::max(j.length, length);
                    m.append_use(j, Use{rows[i], (uint32_t) (at - first), dst});
                    ++m.stats.dedup_rows;
                    found = true;
                    break;
                }
                slot = (slot + 1) & mask;
            }
            if (!found) {
                const uint32_t ji = static_cast<uint32_t>(m.prefill_jobs.size());
                m.dedup_stamps[slot] = gen;
                m.dedup_keys[slot] = first;
                m.dedup_vals[slot] = ji;
                Job j;
                j.offset = first;
                j.length = length;
                j.ticket = id;
                m.append_use(j, Use{rows[i], (uint32_t) (at - first), dst});
                m.prefill_jobs.push_back(j);
            }
        }
        // Sorted by offset: prefill chunks then read the SSD in near-sequential order.
        std::sort(m.prefill_jobs.begin(), m.prefill_jobs.end(),
                  [](const Job& a, const Job& b) { return a.offset < b.offset; });
        n_jobs = (uint32_t) m.prefill_jobs.size();
        for (const Job& j : m.prefill_jobs) m.queue.push_back(j);
    }
    ts.pending = n_jobs;
    const bool has_jobs = ts.pending > 0;
    if (m.threaded) {
        lk.unlock();
        if (has_jobs) {
            m.cv_work.notify_one();
            m.file.wake();                         // in case the worker is blocked in the port
        } else if (rearm) {
            m.cv_work.notify_one();                // the keep-alive had lapsed: start it again
        }
    } else if (!m.pump() && m.error.empty()) {
        m.error = "PleReader: submit failed";
    }
    return Ticket{id};
}

bool PleReader::collect(Ticket t, std::string& err) {
    Impl& m = *impl_;
    const double start = now_us();
    if (m.threaded) {
        std::unique_lock<std::mutex> lk(m.mu);
        TicketState* ts = m.find_ticket(t.id);
        if (!ts) { err = "PleReader: unknown ticket"; return false; }
        m.cv_done.wait(lk, [&] {
            TicketState* cur = m.find_ticket(t.id);
            return cur == nullptr || cur->pending == 0;
        });
        ts = m.find_ticket(t.id);
        if (!ts) { err = "PleReader: unknown ticket"; return false; }
        if (!m.error.empty()) { err = m.error; m.erase_ticket(ts); return false; }
        m.stats.wait_us += now_us() - start;
        m.erase_ticket(ts);
        return true;
    }
    TicketState* ts = m.find_ticket(t.id);
    if (!ts) { err = "PleReader: unknown ticket"; return false; }
    while (ts->pending > 0) {
        const bool drained = m.drain(-1);
        if (!drained && m.error.empty()) m.error = "PleReader: read failed";
        ts = m.find_ticket(t.id);
        if (!ts) { err = "PleReader: unknown ticket"; return false; }
    }
    if (!m.error.empty()) { err = m.error; m.erase_ticket(ts); return false; }
    m.stats.wait_us += now_us() - start;
    m.erase_ticket(ts);
    return true;
}

void PleReader::set_keepalive(double period_ms, double window_s) {
    Impl& m = *impl_;
    {
        std::lock_guard<std::mutex> lk(m.mu);
        m.keep_us = m.threaded && period_ms > 0 ? period_ms * 1000.0 : 0.0;
        m.keep_window_us = window_s > 0 ? window_s * 1e6 : 0.0;
    }
    m.cv_work.notify_all();
}

void PleReader::set_injected_delay_us(double delay_us) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->delay_us = delay_us < 0 ? 0 : delay_us;
}
const ReaderStats& PleReader::stats() const { return impl_->stats; }
ReaderStats PleReader::snapshot() const {
    Impl& m = *impl_;
    std::unique_lock<std::mutex> lk(m.mu, std::defer_lock);
    if (m.threaded) lk.lock();
    return m.stats;
}
void PleReader::reset_stats() {
    Impl& m = *impl_;
    std::unique_lock<std::mutex> lk(m.mu, std::defer_lock);
    if (m.threaded) lk.lock();                     // the worker may be counting a keep-alive read
    // Preserve reserved capacity of read_us so record_latency() never allocates after open().
    auto saved = std::move(m.stats.read_us);
    saved.clear();
    m.stats = ReaderStats{};
    m.stats.read_us = std::move(saved);
    m.ring_pos = 0;
}
uint64_t PleReader::cache_capacity() const { return impl_->cache.sets * WAYS; }
uint64_t PleReader::cache_size() const { return impl_->cache.used; }

}  // namespace strata::ngram
