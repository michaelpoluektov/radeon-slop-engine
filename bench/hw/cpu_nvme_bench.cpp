// bench/hw/cpu_nvme_bench.cpp - CPU DDR5 bandwidth/latency/AVX-512 compute + NVMe O_DIRECT characterization.
// Build: clang++ -O3 -march=native -std=c++20 -pthread bench/hw/cpu_nvme_bench.cpp -o build/cpu_nvme_bench
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <immintrin.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
double sec_since(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

struct AlignedBuf {
    void* ptr = nullptr;
    size_t bytes = 0;
    bool alloc(size_t n, size_t align = 4096) {
        bytes = (n + align - 1) & ~(align - 1);
        if (posix_memalign(&ptr, align, bytes) != 0) { ptr = nullptr; bytes = 0; return false; }
        std::memset(ptr, 0x5A, bytes);
        return true;
    }
    ~AlignedBuf() { std::free(ptr); }
};

// ---------------- CPU DDR5 Bandwidth ----------------
double bench_cpu_read_gbps(const uint8_t* buf, size_t bytes, int nthreads, int iters) {
    const size_t chunk = (bytes / static_cast<size_t>(nthreads)) & ~size_t(255);
    std::atomic<uint64_t> sink{0};
    auto run_once = [&]() {
        std::vector<std::thread> ts;
        ts.reserve(nthreads);
        for (int t = 0; t < nthreads; ++t) {
            ts.emplace_back([&, t]() {
                const uint8_t* p = buf + static_cast<size_t>(t) * chunk;
                const uint8_t* end = p + chunk;
                __m512i a0 = _mm512_setzero_si512();
                __m512i a1 = _mm512_setzero_si512();
                __m512i a2 = _mm512_setzero_si512();
                __m512i a3 = _mm512_setzero_si512();
                for (; p < end; p += 256) {
                    a0 = _mm512_xor_si512(a0, _mm512_load_si512(p + 0));
                    a1 = _mm512_xor_si512(a1, _mm512_load_si512(p + 64));
                    a2 = _mm512_xor_si512(a2, _mm512_load_si512(p + 128));
                    a3 = _mm512_xor_si512(a3, _mm512_load_si512(p + 192));
                }
                __m512i acc = _mm512_xor_si512(_mm512_xor_si512(a0, a1), _mm512_xor_si512(a2, a3));
                alignas(64) uint64_t tmp[8];
                _mm512_store_si512(tmp, acc);
                sink.fetch_xor(tmp[0] ^ tmp[7], std::memory_order_relaxed);
            });
        }
        for (auto& th : ts) th.join();
    };
    run_once(); // warm up
    double best = 0.0;
    for (int i = 0; i < iters; ++i) {
        const auto t0 = Clock::now();
        run_once();
        const double dt = sec_since(t0);
        const double gbps = (static_cast<double>(chunk) * nthreads) / dt / 1e9;
        if (gbps > best) best = gbps;
    }
    if (sink.load() == 0xDEADBEEFCAFEBABEull) std::fprintf(stderr, "!");
    return best;
}

double bench_cpu_copy_gbps(uint8_t* dst, const uint8_t* src, size_t bytes, int nthreads, int iters) {
    const size_t chunk = (bytes / static_cast<size_t>(nthreads)) & ~size_t(255);
    auto run_once = [&]() {
        std::vector<std::thread> ts;
        ts.reserve(nthreads);
        for (int t = 0; t < nthreads; ++t) {
            ts.emplace_back([&, t]() {
                const uint8_t* s = src + static_cast<size_t>(t) * chunk;
                uint8_t* d = dst + static_cast<size_t>(t) * chunk;
                for (size_t off = 0; off < chunk; off += 256) {
                    _mm512_stream_si512(reinterpret_cast<__m512i*>(d + off + 0), _mm512_load_si512(s + off + 0));
                    _mm512_stream_si512(reinterpret_cast<__m512i*>(d + off + 64), _mm512_load_si512(s + off + 64));
                    _mm512_stream_si512(reinterpret_cast<__m512i*>(d + off + 128), _mm512_load_si512(s + off + 128));
                    _mm512_stream_si512(reinterpret_cast<__m512i*>(d + off + 192), _mm512_load_si512(s + off + 192));
                }
            });
        }
        for (auto& th : ts) th.join();
        _mm_sfence();
    };
    run_once();
    double best = 0.0;
    for (int i = 0; i < iters; ++i) {
        const auto t0 = Clock::now();
        run_once();
        const double dt = sec_since(t0);
        // 2x bytes (read + non-temporal write)
        const double gbps = (2.0 * static_cast<double>(chunk) * nthreads) / dt / 1e9;
        if (gbps > best) best = gbps;
    }
    return best;
}

// ---------------- CPU DRAM Pointer-Chase Latency ----------------
double bench_dram_latency_ns(size_t bytes) {
    constexpr size_t kStride = 64;
    const size_t n = bytes / kStride;
    AlignedBuf mem;
    if (!mem.alloc(bytes, 4096)) return -1.0;
    auto* arr = static_cast<uint64_t*>(mem.ptr);

    // Sattolo single-cycle permutation
    std::vector<uint32_t> perm(n);
    std::iota(perm.begin(), perm.end(), 0u);
    uint64_t rng = 0x9e3779b97f4a7c15ull;
    auto next_u64 = [&]() {
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        return rng * 0x2545F4914F6CDD1Dull;
    };
    for (size_t i = n - 1; i > 0; --i) {
        size_t j = next_u64() % i;
        std::swap(perm[i], perm[j]);
    }
    for (size_t i = 0; i < n; ++i) {
        arr[perm[i] * (kStride / sizeof(uint64_t))] = perm[(i + 1) % n] * (kStride / sizeof(uint64_t));
    }

    constexpr uint64_t kSteps = 8'000'000;
    uint64_t idx = 0;
    for (uint64_t i = 0; i < 200'000; ++i) idx = arr[idx]; // warm TLB/code
    const auto t0 = Clock::now();
    for (uint64_t i = 0; i < kSteps; ++i) idx = arr[idx];
    const double dt = sec_since(t0);
    if (idx == 0xFFFFFFFFFFFFFFFFull) std::fprintf(stderr, "!");
    return (dt * 1e9) / static_cast<double>(kSteps);
}

// ---------------- CPU AVX-512 Compute (FP32 FMA & INT8 VNNI) ----------------
double bench_cpu_fp32_gflops(int nthreads) {
    constexpr uint64_t kIters = 50'000'000ull; // per thread, 8 acc * 16 lanes * 2 FLOPs = 256 FLOPs/iter
    std::atomic<float> sink{0.0f};
    alignas(64) float init_v[16];
    for (int i = 0; i < 16; ++i) init_v[i] = 1.0f + 0.001f * i;
    const auto t0 = Clock::now();
    std::vector<std::thread> ts;
    for (int t = 0; t < nthreads; ++t) {
        ts.emplace_back([&, t]() {
            __m512 base = _mm512_load_ps(init_v);
            __m512 a0 = _mm512_add_ps(base, _mm512_set1_ps(0.0001f * t));
            __m512 a1 = _mm512_add_ps(base, _mm512_set1_ps(0.01f));
            __m512 a2 = _mm512_add_ps(base, _mm512_set1_ps(0.02f));
            __m512 a3 = _mm512_add_ps(base, _mm512_set1_ps(0.03f));
            __m512 a4 = _mm512_add_ps(base, _mm512_set1_ps(0.04f));
            __m512 a5 = _mm512_add_ps(base, _mm512_set1_ps(0.05f));
            __m512 a6 = _mm512_add_ps(base, _mm512_set1_ps(0.06f));
            __m512 a7 = _mm512_add_ps(base, _mm512_set1_ps(0.07f));
            const __m512 m = _mm512_set1_ps(0.999999f);
            const __m512 c = _mm512_set1_ps(1e-6f);
            for (uint64_t i = 0; i < kIters; ++i) {
                a0 = _mm512_fmadd_ps(a0, m, c);
                a1 = _mm512_fmadd_ps(a1, m, c);
                a2 = _mm512_fmadd_ps(a2, m, c);
                a3 = _mm512_fmadd_ps(a3, m, c);
                a4 = _mm512_fmadd_ps(a4, m, c);
                a5 = _mm512_fmadd_ps(a5, m, c);
                a6 = _mm512_fmadd_ps(a6, m, c);
                a7 = _mm512_fmadd_ps(a7, m, c);
                asm volatile("" : "+v"(a0), "+v"(a1), "+v"(a2), "+v"(a3), "+v"(a4), "+v"(a5), "+v"(a6), "+v"(a7));
            }
            __m512 s = _mm512_add_ps(_mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3)),
                                     _mm512_add_ps(_mm512_add_ps(a4, a5), _mm512_add_ps(a6, a7)));
            sink.store(_mm512_reduce_add_ps(s), std::memory_order_relaxed);
        });
    }
    for (auto& th : ts) th.join();
    const double dt = sec_since(t0);
    if (sink.load() == -12345.0f) std::fprintf(stderr, "!");
    return (static_cast<double>(nthreads) * kIters * 8.0 * 16.0 * 2.0) / dt / 1e9;
}

double bench_cpu_vnni_gops(int nthreads) {
    constexpr uint64_t kIters = 50'000'000ull; // 8 acc * 64 mac * 2 ops = 1024 ops/iter
    std::atomic<int> sink{0};
    const auto t0 = Clock::now();
    std::vector<std::thread> ts;
    for (int t = 0; t < nthreads; ++t) {
        ts.emplace_back([&, t]() {
            __m512i a0 = _mm512_set1_epi32(t + 1), a1 = _mm512_set1_epi32(2);
            __m512i a2 = _mm512_set1_epi32(3), a3 = _mm512_set1_epi32(4);
            __m512i a4 = _mm512_set1_epi32(5), a5 = _mm512_set1_epi32(6);
            __m512i a6 = _mm512_set1_epi32(7), a7 = _mm512_set1_epi32(8);
            const __m512i b = _mm512_set1_epi8(3);
            const __m512i c = _mm512_set1_epi8(5);
            for (uint64_t i = 0; i < kIters; ++i) {
                a0 = _mm512_dpbusd_epi32(a0, b, c);
                a1 = _mm512_dpbusd_epi32(a1, b, c);
                a2 = _mm512_dpbusd_epi32(a2, b, c);
                a3 = _mm512_dpbusd_epi32(a3, b, c);
                a4 = _mm512_dpbusd_epi32(a4, b, c);
                a5 = _mm512_dpbusd_epi32(a5, b, c);
                a6 = _mm512_dpbusd_epi32(a6, b, c);
                a7 = _mm512_dpbusd_epi32(a7, b, c);
                asm volatile("" : "+v"(a0), "+v"(a1), "+v"(a2), "+v"(a3), "+v"(a4), "+v"(a5), "+v"(a6), "+v"(a7));
            }
            __m512i s = _mm512_add_epi32(_mm512_add_epi32(_mm512_add_epi32(a0, a1), _mm512_add_epi32(a2, a3)),
                                         _mm512_add_epi32(_mm512_add_epi32(a4, a5), _mm512_add_epi32(a6, a7)));
            sink.store(_mm512_reduce_add_epi32(s), std::memory_order_relaxed);
        });
    }
    for (auto& th : ts) th.join();
    const double dt = sec_since(t0);
    if (sink.load() == -1234567) std::fprintf(stderr, "!");
    return (static_cast<double>(nthreads) * kIters * 8.0 * 64.0 * 2.0) / dt / 1e9;
}

// ---------------- NVMe O_DIRECT & Page-Cache I/O ----------------
void bench_nvme(const std::string& path) {
    constexpr size_t kFileBytes = 512ull << 20; // 512 MiB
    constexpr size_t kSeqBlk = 1ull << 20;      // 1 MiB
    constexpr size_t kRandBlk = 4096;           // 4 KiB (PLE row / embed row)

    AlignedBuf io;
    if (!io.alloc(kSeqBlk, 4096)) { std::fprintf(stderr, "nvme alloc failed\n"); return; }

    // 1. Sequential O_DIRECT write
    int fd = open(path.c_str(), O_CREAT | O_TRUNC | O_RDWR | O_DIRECT, 0600);
    if (fd < 0) { std::perror("open O_DIRECT write"); return; }
    {
        const auto t0 = Clock::now();
        for (size_t off = 0; off < kFileBytes; off += kSeqBlk) {
            if (pwrite(fd, io.ptr, kSeqBlk, static_cast<off_t>(off)) != static_cast<ssize_t>(kSeqBlk)) {
                std::perror("pwrite"); close(fd); unlink(path.c_str()); return;
            }
        }
        fsync(fd);
        const double dt = sec_since(t0);
        std::printf("nvme_seq_write_odirect_1m   : %7.2f MB/s  (%.3f s for 512 MiB)\n",
                    (kFileBytes / 1e6) / dt, dt);
    }

    // 2. Sequential O_DIRECT read (1 thread + 4 threads to parallelize LUKS2 dm-crypt)
    {
        const auto t0 = Clock::now();
        for (size_t off = 0; off < kFileBytes; off += kSeqBlk) {
            if (pread(fd, io.ptr, kSeqBlk, static_cast<off_t>(off)) != static_cast<ssize_t>(kSeqBlk)) {
                std::perror("pread seq"); break;
            }
        }
        const double dt = sec_since(t0);
        std::printf("nvme_seq_read_odirect_1m_1t : %7.2f MB/s  (%.3f s for 512 MiB)\n",
                    (kFileBytes / 1e6) / dt, dt);
    }
    {
        constexpr int kT = 4;
        const size_t part = kFileBytes / kT;
        const auto t0 = Clock::now();
        std::vector<std::thread> ts;
        for (int t = 0; t < kT; ++t) {
            ts.emplace_back([&, t]() {
                AlignedBuf b;
                b.alloc(kSeqBlk, 4096);
                for (size_t off = t * part; off < (t + 1) * part; off += kSeqBlk) {
                    (void)pwrite(fd, b.ptr, kSeqBlk, static_cast<off_t>(off));
                }
            });
        }
        for (auto& th : ts) th.join();
        fsync(fd);
        const double dt = sec_since(t0);
        std::printf("nvme_seq_write_odirect_1m_4t: %7.2f MB/s  (%.3f s for 512 MiB)\n",
                    (kFileBytes / 1e6) / dt, dt);
    }
    {
        constexpr int kT = 4;
        const size_t part = kFileBytes / kT;
        const auto t0 = Clock::now();
        std::vector<std::thread> ts;
        for (int t = 0; t < kT; ++t) {
            ts.emplace_back([&, t]() {
                AlignedBuf b;
                b.alloc(kSeqBlk, 4096);
                for (size_t off = t * part; off < (t + 1) * part; off += kSeqBlk) {
                    (void)pread(fd, b.ptr, kSeqBlk, static_cast<off_t>(off));
                }
            });
        }
        for (auto& th : ts) th.join();
        const double dt = sec_since(t0);
        std::printf("nvme_seq_read_odirect_1m_4t : %7.2f MB/s  (%.3f s for 512 MiB)\n",
                    (kFileBytes / 1e6) / dt, dt);
    }

    // 3. Random 4 KiB O_DIRECT read at QD = 1, 8, 16, 32 (PLE / embed_tokens profile)
    const size_t n_pages = kFileBytes / kRandBlk;
    for (int qd : {1, 8, 16, 32}) {
        const int ops_per_t = (qd == 1) ? 4000 : 2000;
        std::vector<std::vector<double>> lats(qd);
        const auto t0 = Clock::now();
        std::vector<std::thread> ts;
        ts.reserve(qd);
        for (int t = 0; t < qd; ++t) {
            ts.emplace_back([&, t]() {
                AlignedBuf b;
                b.alloc(kRandBlk, 4096);
                lats[t].reserve(ops_per_t);
                uint64_t rng = 0x123456789ABCDEF0ull ^ (static_cast<uint64_t>(t + 1) * 0x9E3779B97F4A7C15ull);
                for (int i = 0; i < ops_per_t; ++i) {
                    rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
                    const off_t off = static_cast<off_t>((rng % n_pages) * kRandBlk);
                    const auto r0 = Clock::now();
                    ssize_t r = pread(fd, b.ptr, kRandBlk, off);
                    const double us = std::chrono::duration<double, std::micro>(Clock::now() - r0).count();
                    if (r == static_cast<ssize_t>(kRandBlk)) lats[t].push_back(us);
                }
            });
        }
        for (auto& th : ts) th.join();
        const double dt = sec_since(t0);
        std::vector<double> all;
        all.reserve(static_cast<size_t>(qd) * ops_per_t);
        for (auto& v : lats) all.insert(all.end(), v.begin(), v.end());
        std::sort(all.begin(), all.end());
        auto pct = [&](double p) {
            return all.empty() ? 0.0 : all[std::min(all.size() - 1, static_cast<size_t>(p * all.size()))];
        };
        const double iops = static_cast<double>(all.size()) / dt;
        const double mbps = (static_cast<double>(all.size()) * kRandBlk) / dt / 1e6;
        // Simulated 16-row PLE token batch time = 16 / IOPS (ms) if parallelized, or p50 for single-thread
        std::printf("nvme_rand4k_odirect_qd%-2d    : %7.0f IOPS (%6.1f MB/s) | lat us p50=%5.1f p95=%5.1f p99=%6.1f\n",
                    qd, iops, mbps, pct(0.50), pct(0.95), pct(0.99));
    }

    // 4. Random 1.5 MiB O_DIRECT read (simulated cold expert slab from Balanced-v3)
    {
        constexpr size_t kSlabBlk = 1536 * 1024; // 1.5 MiB
        AlignedBuf slab;
        slab.alloc(kSlabBlk, 4096);
        const size_t n_slabs = kFileBytes / kSlabBlk;
        constexpr int kOps = 128;
        std::vector<double> lats;
        lats.reserve(kOps);
        uint64_t rng = 0xCAFEBABE12345678ull;
        const auto t0 = Clock::now();
        for (int i = 0; i < kOps; ++i) {
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            const off_t off = static_cast<off_t>((rng % n_slabs) * kSlabBlk);
            const auto r0 = Clock::now();
            (void)pread(fd, slab.ptr, kSlabBlk, off);
            lats.push_back(std::chrono::duration<double, std::micro>(Clock::now() - r0).count());
        }
        const double dt = sec_since(t0);
        std::sort(lats.begin(), lats.end());
        std::printf("nvme_rand1.5m_odirect_qd1   : %7.2f MB/s | lat us p50=%6.1f p95=%6.1f\n",
                    (static_cast<double>(kOps) * kSlabBlk) / dt / 1e6,
                    lats[kOps / 2], lats[kOps * 95 / 100]);
    }
    close(fd);

    // 5. Warm page-cache random 4 KiB read latency (baseline comparison)
    int bfd = open(path.c_str(), O_RDONLY);
    if (bfd >= 0) {
        for (size_t off = 0; off < kFileBytes; off += kSeqBlk) (void)pread(bfd, io.ptr, kSeqBlk, static_cast<off_t>(off));
        AlignedBuf b;
        b.alloc(kRandBlk, 4096);
        constexpr int kOps = 20000;
        uint64_t rng = 0xDEADBEEF01020304ull;
        const auto t0 = Clock::now();
        for (int i = 0; i < kOps; ++i) {
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            const off_t off = static_cast<off_t>((rng % n_pages) * kRandBlk);
            (void)pread(bfd, b.ptr, kRandBlk, off);
        }
        const double dt = sec_since(t0);
        std::printf("nvme_rand4k_pagecache_qd1   : %7.0f IOPS | avg lat = %.2f us\n",
                    kOps / dt, (dt * 1e6) / kOps);
        close(bfd);
    }

    unlink(path.c_str());
}

} // namespace

int main(int argc, char** argv) {
    const std::string nvme_path = (argc > 1) ? argv[1] : "/workspace/.bench_nvme_tmp.bin";
    constexpr size_t kMemBytes = 256ull << 20; // 256 MiB (16x L3)

    std::printf("=== CPU DDR5 & AVX-512 Roofline ===\n");
    AlignedBuf a, b;
    if (!a.alloc(kMemBytes, 2ull << 20) || !b.alloc(kMemBytes, 2ull << 20)) {
        std::fprintf(stderr, "Failed to allocate 256 MiB buffers\n");
        return 1;
    }

    for (int nt : {1, 2, 4, 8, 16}) {
        const double r = bench_cpu_read_gbps(static_cast<const uint8_t*>(a.ptr), kMemBytes, nt, 5);
        const double c = bench_cpu_copy_gbps(static_cast<uint8_t*>(b.ptr), static_cast<const uint8_t*>(a.ptr), kMemBytes, nt, 5);
        std::printf("cpu_ddr5_bw_%2dt             : read=%6.2f GB/s | nt_copy=%6.2f GB/s\n", nt, r, c);
    }

    const double lat_ns = bench_dram_latency_ns(128ull << 20);
    std::printf("cpu_dram_rand_latency_128m  : %6.2f ns\n", lat_ns);

    const double fp32_8t = bench_cpu_fp32_gflops(8);
    const double fp32_16t = bench_cpu_fp32_gflops(16);
    const double vnni_8t = bench_cpu_vnni_gops(8);
    const double vnni_16t = bench_cpu_vnni_gops(16);
    std::printf("cpu_avx512_fp32_fma         : 8t=%7.1f GFLOPS | 16t=%7.1f GFLOPS\n", fp32_8t, fp32_16t);
    std::printf("cpu_avx512_int8_vnni        : 8t=%7.1f GOPS   | 16t=%7.1f GOPS\n", vnni_8t, vnni_16t);

    std::printf("\n=== NVMe SSD Characterization (%s) ===\n", nvme_path.c_str());
    bench_nvme(nvme_path);
    return 0;
}
