// tests/q4lite/q4_storage_io_test.cpp - DirectIO 4T O_DIRECT, EmbedDiskStore LRU, and StrataFileReader benchmark.
#include "q4/storage_io.hpp"
#include "strata/q4lite/q4_file.hpp"

#include <sys/stat.h>
#include <unistd.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace strata::q4lite;

static int g_fail = 0;
#define CHECK(cond, ...) do { if (!(cond)) { std::printf("  FAIL: " __VA_ARGS__); std::printf("\n"); ++g_fail; } } while (0)

static void fill_pattern(uint8_t* p, size_t n, uint64_t seed) {
    uint64_t x = seed;
    for (size_t i = 0; i < n; ++i) {
        x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
        p[i] = static_cast<uint8_t>((x * 2685821657736338717ULL) >> 56);
    }
}

static void test_direct_io() {
    const std::string tag = "q4_storage_io_test_" + std::to_string(::getpid());
    const std::string tmp = tag + ".tmp", fin = tag + ".bin";
    constexpr size_t kBulk = 1ull << 20, kTail = 12345, kTotal = kBulk + kTail;

    std::vector<uint8_t> expected(kTotal);
    fill_pattern(expected.data(), kTotal, 0x123456789ABCDEF0ULL);

    void* araw = nullptr;
    CHECK(posix_memalign(&araw, kDirectIoAlign, kBulk) == 0 && araw, "posix_memalign");
    std::unique_ptr<uint8_t, decltype(&std::free)> aligned(static_cast<uint8_t*>(araw), &std::free);
    std::memcpy(aligned.get(), expected.data(), kBulk);

    int fd = -1;
    bool is_dir = false;
    std::string err;
    CHECK(DirectIO::open_rw_create(tmp, fd, is_dir, err), "open_rw_create: %s", err.c_str());
    CHECK(DirectIO::write_parallel(fd, is_dir, 0, aligned.get(), kBulk, 4, err), "write aligned: %s", err.c_str());
    CHECK(DirectIO::write_parallel(fd, is_dir, kBulk, expected.data() + kBulk, kTail, 4, err), "write tail: %s", err.c_str());

    // Overwrite unaligned middle slice (tests head+middle+tail RMW without clobbering neighbors)
    std::vector<uint8_t> patch(9876);
    fill_pattern(patch.data(), patch.size(), 0xCAFEBABE00112233ULL);
    std::memcpy(expected.data() + 5003, patch.data(), patch.size());
    CHECK(DirectIO::write_parallel(fd, is_dir, 5003, patch.data(), patch.size(), 4, err), "write patch: %s", err.c_str());
    CHECK(DirectIO::commit_atomic(fd, tmp, fin, err), "commit_atomic: %s", err.c_str());

    struct stat st {};
    CHECK(::stat(fin.c_str(), &st) == 0 && static_cast<size_t>(st.st_size) == kTotal, "file size %zu", static_cast<size_t>(st.st_size));

    int rfd = -1;
    bool rdir = false;
    CHECK(DirectIO::open_ro(fin, rfd, rdir, err), "open_ro: %s", err.c_str());
    std::printf("DirectIO test: is_direct=%d\n", rdir ? 1 : 0);

    std::vector<uint8_t> uout(kTotal + 64, 0);
    CHECK(DirectIO::read_parallel(rfd, rdir, 0, uout.data() + 13, kTotal, 4, err), "read unaligned: %s", err.c_str());
    CHECK(std::memcmp(uout.data() + 13, expected.data(), kTotal) == 0, "unaligned match");

    std::memset(aligned.get(), 0, kBulk);
    CHECK(DirectIO::read_parallel(rfd, rdir, 0, aligned.get(), kBulk, 4, err), "read aligned: %s", err.c_str());
    CHECK(std::memcmp(aligned.get(), expected.data(), kBulk) == 0, "aligned match");

    uint8_t slice[2096]{}, tail37[37]{};
    CHECK(DirectIO::read_parallel(rfd, rdir, 4093, slice, sizeof(slice), 4, err) && std::memcmp(slice, expected.data() + 4093, sizeof(slice)) == 0, "cross-page");
    CHECK(DirectIO::read_parallel(rfd, rdir, kTotal - 37, tail37, 37, 4, err) && std::memcmp(tail37, expected.data() + kTotal - 37, 37) == 0, "tail37");

    DirectIO::close_fd(rfd);
    ::unlink(fin.c_str());
    ::unlink(tmp.c_str());
}

static void test_model_embed_and_throughput() {
    const std::string path = "/workspace/refs/models/qwen4-35b-a3b/Qwen4-35B-A3B-Compact-v3-g11opt.strata";
    struct stat st {};
    if (::stat(path.c_str(), &st) != 0) return;

    Q4File f;
    std::string err;
    CHECK(f.open(path, err), "Q4File::open: %s", err.c_str());
    if (g_fail) return;

    const TensorInfo* t = f.man().find("model.language_model.embed_tokens.weight");
    if (!t) t = f.man().find("model.embed_tokens.weight");
    CHECK(t != nullptr, "find embed_tokens");
    if (!t) return;

    uint64_t embed_off = 0;
    CHECK(f.tensor_file_offset(*t, 1, embed_off, err), "tensor_file_offset: %s", err.c_str());
    const int V = f.cfg().V;
    const size_t rb = static_cast<size_t>(t->bytes / static_cast<uint64_t>(V));
    CHECK(rb == 2096, "row_bytes=%zu", rb);

    EmbedDiskStore store;
    CHECK(store.init(path, embed_off, V, rb, 4096, err), "EmbedDiskStore::init: %s", err.c_str());
    CHECK(store.active() && store.row_bytes() == rb && store.cache_bytes() == 4096 * rb, "store metadata");

    const int base_ids[16] = {0, 1, 17, 255, 1024, 4095, 12345, V / 4, V / 2, V / 2 + 1, 180000, 200000, 240000, V - 3, V - 2, V - 1};
    std::vector<int> ids(base_ids, base_ids + 16);
    for (int i = 0; i < 32; ++i) ids.push_back((i * 7573 + 31) % V);
    for (int i = 0; i < 16; ++i) ids.push_back(base_ids[i]);  // Duplicates for LRU/coalesce hits

    std::vector<uint8_t> got(ids.size() * rb), ref(rb);
    CHECK(store.gather_rows(ids.data(), static_cast<int>(ids.size()), got.data(), err), "gather_rows(64): %s", err.c_str());

    int bad = 0;
    for (size_t i = 0; i < ids.size(); ++i) {
        CHECK(f.reader().read_at(embed_off + static_cast<uint64_t>(ids[i]) * rb, ref.data(), rb, err), "ref read");
        if (std::memcmp(got.data() + i * rb, ref.data(), rb) != 0) ++bad;
    }
    CHECK(bad == 0, "embed_tokens mismatches=%d", bad);

    // Single-token cold miss and warm LRU hit latency
    const int cold_tok = 98765;
    std::vector<uint8_t> one(rb);
    const auto tm0 = std::chrono::steady_clock::now();
    CHECK(store.gather_rows(&cold_tok, 1, one.data(), err), "single cold: %s", err.c_str());
    const double miss_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tm0).count();
    const auto th0 = std::chrono::steady_clock::now();
    for (int r = 0; r < 64; ++r) CHECK(store.gather_rows(&cold_tok, 1, one.data(), err), "single warm");
    const double hit_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - th0).count() / 64.0;
    CHECK(store.cache_hits() > 0 && store.cache_misses() > 0, "hits=%llu misses=%llu",
          static_cast<unsigned long long>(store.cache_hits()), static_cast<unsigned long long>(store.cache_misses()));
    CHECK(f.reader().read_at(embed_off + static_cast<uint64_t>(cold_tok) * rb, ref.data(), rb, err) && std::memcmp(one.data(), ref.data(), rb) == 0, "cold exact");
    std::printf("EmbedDiskStore: 64 rows exact match | hits=%llu misses=%llu | cold=%.1f us, warm=%.2f us\n",
                static_cast<unsigned long long>(store.cache_hits()), static_cast<unsigned long long>(store.cache_misses()), miss_us, hit_us);

    // Small-capacity LRU eviction + 1024-token prefill batch check
    EmbedDiskStore tiny;
    CHECK(tiny.init(path, embed_off, V, rb, 8, err), "tiny init");
    std::vector<int> ev_ids(20), pf_ids(1024);
    for (int i = 0; i < 20; ++i) ev_ids[i] = (i * 1013 + 7) % V;
    for (int i = 0; i < 1024; ++i) pf_ids[i] = ((i % 512) * 409 + 5000) % V;
    std::vector<uint8_t> ev_out(20 * rb), pf_out(1024 * rb);
    CHECK(tiny.gather_rows(ev_ids.data(), 20, ev_out.data(), err), "tiny gather");
    CHECK(f.reader().read_at(embed_off + static_cast<uint64_t>(ev_ids[19]) * rb, ref.data(), rb, err) &&
              std::memcmp(ev_out.data() + 19 * rb, ref.data(), rb) == 0, "tiny eviction exact");
    const auto tp0 = std::chrono::steady_clock::now();
    CHECK(store.gather_rows(pf_ids.data(), 1024, pf_out.data(), err), "prefill gather(1024): %s", err.c_str());
    const double pf_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
    CHECK(std::memcmp(pf_out.data(), pf_out.data() + 512 * rb, 512 * rb) == 0, "prefill dup match");
    std::printf("EmbedDiskStore prefill (1024 tok / 512 unique): %.2f ms\n", pf_ms);

    // 256 MiB 4T O_DIRECT throughput benchmark via StrataFileReader::read_at
    constexpr size_t kBenchBytes = 256ull << 20;
    void* braw = nullptr;
    CHECK(posix_memalign(&braw, kDirectIoAlign, kBenchBytes) == 0 && braw, "alloc 256 MiB");
    std::unique_ptr<uint8_t, decltype(&std::free)> bbuf(static_cast<uint8_t*>(braw), &std::free);
    std::memset(bbuf.get(), 0, kBenchBytes);
    const auto t0 = std::chrono::steady_clock::now();
    CHECK(f.reader().read_at(f.section_offset(4), bbuf.get(), kBenchBytes, err), "256 MiB read_at: %s", err.c_str());
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("StrataFileReader 4T O_DIRECT (256 MiB): %.2f GB/s (%.1f ms, direct=%d)\n",
                (kBenchBytes / 1e9) / dt, dt * 1e3, f.reader().has_direct_io() ? 1 : 0);
}

int main() {
    test_direct_io();
    test_model_embed_and_throughput();
    std::printf(g_fail ? "q4_storage_io_test: %d FAILED\n" : "q4_storage_io_test: all checks passed\n", g_fail);
    return g_fail ? 1 : 0;
}
