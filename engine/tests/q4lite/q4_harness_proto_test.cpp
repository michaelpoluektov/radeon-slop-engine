// q4_harness_proto_test.cpp - Lean unit tests for Harness IPC parsing and GDN/KV snapshot headers & I/O.
#include "q4/harness_proto.hpp"
#include "q4/mem_pool.hpp"
#include "harness/snapshot_io.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <sys/stat.h>
#include <vector>
#include <unistd.h>

using namespace strata::q4lite;

static int g_bad = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++g_bad; } } while (0)

int main() {
    HarnessCmd c;
    std::string err;

    // 1. Parse every valid command
    CHECK(parse_harness_cmd("PREFILL 0 image=/a%20b.png 1,2,300", c, err));
    CHECK(c.kind == HarnessCmdKind::Prefill && c.slot == 0 && c.images.size() == 1 && c.images[0] == "/a b.png" &&
          c.ids.size() == 3 && c.ids[2] == 300);
    CHECK(parse_harness_cmd("DECODE 1 64 temp=0.7 top_p=0.9 top_k=20 min_p=0.05 seed=42 spec=1 stop=248046,248044", c, err));
    CHECK(c.kind == HarnessCmdKind::Decode && c.slot == 1 && c.max_new == 64 && c.top_k == 20 && c.seed == 42 &&
          c.spec == 1 && c.stop_ids.size() == 2 && c.stop_ids[0] == 248046 &&
          c.post_temp < 0.0f && c.think_start_id == -1 && c.think_end_id == -1 && c.in_think == 0);
    CHECK(parse_harness_cmd("DECODE 0 128 temp=1.0 top_p=0.95 top_k=20 post_temp=0.3 think_start_id=248068 think_end_id=248069 in_think=1", c, err));
    CHECK(c.kind == HarnessCmdKind::Decode && c.slot == 0 && c.max_new == 128 &&
          c.temperature > 0.99f && c.post_temp > 0.29f && c.post_temp < 0.31f &&
          c.think_start_id == 248068 && c.think_end_id == 248069 && c.in_think == 1);
    CHECK(parse_harness_cmd("DECODE 0 16 temp=1.0 post_temp=0.0 in_think=0", c, err));
    CHECK(c.post_temp == 0.0f && c.in_think == 0);
    CHECK(parse_harness_cmd("SLOT_RESET 0", c, err) && c.kind == HarnessCmdKind::SlotReset && c.slot == 0);
    CHECK(parse_harness_cmd("SLOT_TRUNCATE 0 128", c, err) && c.kind == HarnessCmdKind::SlotTruncate && c.new_pos == 128);
    CHECK(parse_harness_cmd("SLOT_FORK 0 1", c, err) && c.kind == HarnessCmdKind::SlotFork && c.slot == 0 && c.dst_slot == 1);
    CHECK(parse_harness_cmd("GDN_SAVE 0 /tmp/a%20b.gdn", c, err) && c.kind == HarnessCmdKind::GdnSave && c.path == "/tmp/a b.gdn");
    CHECK(parse_harness_cmd("GDN_LOAD 1 /tmp/s.gdn", c, err) && c.kind == HarnessCmdKind::GdnLoad && c.slot == 1);
    CHECK(parse_harness_cmd("KV_SAVE 0 /tmp/s.kv from_page=3", c, err) && c.kind == HarnessCmdKind::KvSave && c.from_page == 3);
    CHECK(parse_harness_cmd("KV_LOAD 0 /tmp/s.kv pages=4", c, err) && c.kind == HarnessCmdKind::KvLoad && c.pages == 4);
    CHECK(parse_harness_cmd("MEM_STATS", c, err) && c.kind == HarnessCmdKind::MemStats);
    CHECK(parse_harness_cmd("VISION_STATUS", c, err) && c.kind == HarnessCmdKind::VisionStatus);
    CHECK(parse_harness_cmd("STOP", c, err) && c.kind == HarnessCmdKind::Stop && c.slot == -1);
    CHECK(parse_harness_cmd("STOP 1", c, err) && c.kind == HarnessCmdKind::Stop && c.slot == 1);
    CHECK(parse_harness_cmd("QUIT", c, err) && c.kind == HarnessCmdKind::Quit);
    CHECK(parse_harness_cmd("GEN 16 1,2,3", c, err) && c.kind == HarnessCmdKind::LegacyGen);

    // 2. Malformed command rejection
    CHECK(!parse_harness_cmd("", c, err));
    CHECK(!parse_harness_cmd("BOGUS 0", c, err));
    CHECK(!parse_harness_cmd("SLOT_RESET -1", c, err));
    CHECK(!parse_harness_cmd("SLOT_TRUNCATE 0 -5", c, err));
    CHECK(!parse_harness_cmd("SLOT_FORK 0", c, err));
    CHECK(!parse_harness_cmd("PREFILL 0 1,bad,3", c, err));
    CHECK(!parse_harness_cmd("DECODE 0 10 unknown=1", c, err));
    CHECK(!parse_harness_cmd("DECODE 0 10 post_temp=abc", c, err));
    CHECK(!parse_harness_cmd("DECODE 0 10 think_start_id=-2", c, err));
    CHECK(!parse_harness_cmd("DECODE 0 10 think_end_id=bad", c, err));
    CHECK(!parse_harness_cmd("DECODE 0 10 in_think=2", c, err));
    CHECK(!parse_harness_cmd("KV_SAVE 0 /x.kv from_page=-1", c, err));
    CHECK(!parse_harness_cmd("KV_LOAD 0 /x.kv pages=abc", c, err));
    CHECK(!parse_harness_cmd("STOP -2", c, err));

    // 2b. Zero-alloc 2-state PhaseTempFsm transitions
    {
        PhaseTempFsm off{0.7f, -1.0f, 248068, 248069, true};
        CHECK(!off.enabled() && off.active_temp() == 0.7f && !off.observe(248069) && off.active_temp() == 0.7f);

        PhaseTempFsm fsm{1.0f, 0.3f, 248068, 248069, true};
        CHECK(fsm.enabled() && fsm.active_temp() == 1.0f);
        CHECK(!fsm.observe(100) && fsm.active_temp() == 1.0f);
        CHECK(fsm.observe(248069) && fsm.active_temp() == 0.3f);
        CHECK(!fsm.observe(248069) && fsm.active_temp() == 0.3f);
        CHECK(fsm.observe(248068) && fsm.active_temp() == 1.0f);
        const int span[3] = {42, 248069, 43};
        CHECK(fsm.observe_span(span, 3) && !fsm.in_think && fsm.active_temp() == 0.3f);

        PhaseTempFsm greedy_post{1.0f, 0.0f, 248068, 248069, true};
        CHECK(greedy_post.enabled() && greedy_post.active_temp() == 1.0f);
        CHECK(greedy_post.observe(248069) && greedy_post.active_temp() == 0.0f);
    }

    // 3. Header alignment + GDN snapshot roundtrip & checksum corruption detection
    static_assert(sizeof(GdnSnapshotHeader) == kDirectIoAlign && alignof(GdnSnapshotHeader) == kDirectIoAlign);
    static_assert(sizeof(KvSnapshotHeader) == kDirectIoAlign && alignof(KvSnapshotHeader) == kDirectIoAlign);
    const std::string dir = "/tmp/q4_harness_proto_test_" + std::to_string(::getpid());
    std::filesystem::create_directories(dir);
    const std::string gdn_path = dir + "/s0.gdn", kv_path = dir + "/s0.kv";

    GdnSnapshotHeader gh{};
    gh.flags = kGdnFlagHasXlast;
    gh.model_hash64 = 0x1122334455667788ULL; gh.geom_hash64 = 0xAABBCCDDEEFF0011ULL;
    gh.gdn_dtype = 0; gh.n_gdn_layers = 2; gh.n_attn_layers = 1; gh.pos = 199;
    gh.ple_ctx[0] = 10; gh.ple_ctx[1] = 20;
    gh.gdn_state_bytes = 256; gh.gdn_hist_bytes = 64; gh.ple_hist_bytes = 128; gh.ix_tail_bytes = 64;
    gh.token_prefix_hash = 0xCAFEBABEULL;
    const uint64_t gdn_pay_sz = compute_gdn_payload_bytes(gh, 64);
    CHECK(gdn_pay_sz == kDirectIoAlign);
    AlignedBuffer wbuf, rbuf, stage;
    CHECK(wbuf.reserve(gdn_pay_sz, err));
    for (size_t i = 0; i < gdn_pay_sz; ++i) wbuf.bytes()[i] = static_cast<uint8_t>((i * 37 + 11) & 0xFF);
    CHECK(write_gdn_snapshot(gdn_path, gh, wbuf.data(), gdn_pay_sz, true, 2, err));

    GdnSnapshotExpect gexp{gh.model_hash64, gh.geom_hash64, 0, 2, 1, 256, 64, 128, 64, 64, 4096};
    GdnSnapshotHeader gh_in{};
    CHECK(read_gdn_snapshot(gdn_path, gexp, gh_in, rbuf, 2, err));
    CHECK(gh_in.pos == 199 && gh_in.ple_ctx[0] == 10 && gh_in.ple_ctx[1] == 20 && (gh_in.flags & kSnapFlagChecksum));
    CHECK(std::memcmp(wbuf.data(), rbuf.data(), gdn_pay_sz) == 0);
    GdnSnapshotExpect bad_exp = gexp; bad_exp.geom_hash64 ^= 1ULL;
    CHECK(!validate_gdn_header(gh_in, bad_exp, err));
    {
        std::fstream f(gdn_path, std::ios::in | std::ios::out | std::ios::binary);
        f.seekp(static_cast<std::streamoff>(kDirectIoAlign + 17));
        char b = static_cast<char>(wbuf.bytes()[17] ^ 0xFF); f.write(&b, 1);
    }
    CHECK(!read_gdn_snapshot(gdn_path, gexp, gh_in, rbuf, 2, err));

    // 4. KV snapshot full write + incremental append from_page=2 + full load
    KvSnapshotHeader kh{};
    kh.model_hash64 = gh.model_hash64; kh.geom_hash64 = gh.geom_hash64;
    kh.kv_fmt = 1; kh.n_attn_layers = 10; kh.page_tokens = 64; kh.pos = 192; kh.n_pages = 3;
    kh.kv_page_bytes = 3072; kh.ix_page_bytes = 1024; kh.record_stride = 4096;
    auto page_fill = [](uint32_t p0, uint32_t cnt, void* dst, std::string&) {
        for (uint32_t i = 0; i < cnt; ++i) std::memset(static_cast<uint8_t*>(dst) + i * 4096, static_cast<int>(0x40 + p0 + i), 4096);
        return true;
    };
    uint32_t pw = 0, pl = 0; uint64_t bw = 0, br = 0;
    CHECK(write_kv_snapshot(kv_path, kh, 0, 2, stage, page_fill, true, 2, pw, bw, err) && pw == 3);
    kh.pos = 256; kh.n_pages = 4;
    CHECK(write_kv_snapshot(kv_path, kh, 2, 2, stage, page_fill, false, 2, pw, bw, err) && pw == 2);
    KvSnapshotExpect kexp{kh.model_hash64, kh.geom_hash64, 1, 10, 64, 3072, 1024, 4096, 4096};
    KvSnapshotHeader kh_in{};
    std::vector<uint8_t> loaded(4 * 4096, 0);
    CHECK(read_kv_snapshot(
        kv_path, kexp, -1, 2, stage,
        [](uint32_t np, const KvSnapshotHeader&, std::string&) { return np == 4; },
        [&](uint32_t p0, uint32_t cnt, const void* src, std::string&) { std::memcpy(loaded.data() + p0 * 4096, src, cnt * 4096); return true; },
        2, kh_in, pl, br, err));
    CHECK(pl == 4 && kh_in.pos == 256 && loaded[0] == 0x40 && loaded[3 * 4096] == 0x43);

    // 5. Fixed 4 MiB streaming multi-chunk (>12 MiB, >=4 chunks, non-4K tail, checksum, incremental append + ftruncate)
    //    under real Q4_TRAP_HOST_ALLOC=1 post-seal guard (0 operator new, 0 realloc/posix_memalign).
    {
        const std::string sdir = "q4_snap4m_test_" + std::to_string(::getpid());
        std::filesystem::create_directories(sdir);
        const std::string gdn_big = sdir + "/big.gdn";
        const std::string kv_big = sdir + "/big.kv";

        auto fill_seq = [](uint8_t* p, size_t n, uint64_t seed) {
            uint64_t x = seed;
            for (size_t i = 0; i < n; ++i) {
                x = x * 6364136223846793005ULL + 1442695040888963407ULL;
                p[i] = static_cast<uint8_t>(x >> 56);
            }
        };

        // GDN: 12.79 MiB raw (non-4K tail: +81 B past 4 KiB) -> 13,418,496 B aligned (4 chunks across 3 boundaries).
        GdnSnapshotHeader gh2{};
        gh2.flags = kGdnFlagHasXlast;
        gh2.model_hash64 = 0x5566778899AABBCCULL; gh2.geom_hash64 = 0x1020304050607080ULL;
        gh2.gdn_dtype = 1; gh2.n_gdn_layers = 12; gh2.n_attn_layers = 4; gh2.pos = 2048;
        gh2.ple_ctx[0] = 77; gh2.ple_ctx[1] = 88;
        gh2.gdn_state_bytes = 1048576; gh2.gdn_hist_bytes = 65536;
        gh2.ple_hist_bytes = 32768; gh2.ix_tail_bytes = 2064;
        constexpr uint64_t kXlastBytes = 4113;  // deliberately non-4K
        const uint64_t gdn_raw_sz = 12ull * (1048576ull + 65536ull) + 32768ull + 4ull * 2064ull + kXlastBytes;
        const uint64_t gdn_pay_sz2 = compute_gdn_payload_bytes(gh2, kXlastBytes);
        CHECK(gdn_raw_sz > 3ull * kSnapChunkBytes && (gdn_raw_sz % kDirectIoAlign) != 0);
        CHECK(gdn_pay_sz2 == align_up_4k(gdn_raw_sz) && gdn_pay_sz2 > gdn_raw_sz);
        std::vector<uint8_t> gsrc(static_cast<size_t>(gdn_raw_sz));
        std::vector<uint8_t> gdst(static_cast<size_t>(gdn_pay_sz2), 0xCC);
        fill_seq(gsrc.data(), gsrc.size(), 0xA1B2C3D4E5F60718ULL);
        uint64_t ref_gdn_ck = fnv1a_64_update(kFnv1aOffsetBasis, gsrc.data(), gsrc.size());
        const size_t gdn_pad = static_cast<size_t>(gdn_pay_sz2 - gdn_raw_sz);
        alignas(64) uint8_t zeros[kDirectIoAlign] = {};
        ref_gdn_ck = fnv1a_64_update(ref_gdn_ck, zeros, gdn_pad);

        // KV: 740 KiB stride (non-4K raw payload padded to 4K), 18 pages = 13.01 MiB (4 chunks of <=5 pages),
        //     incremental append 14->21 (+7 pages = 5.06 MiB, 2 chunks), then shrink-truncate to 19 pages.
        constexpr uint32_t kKvRaw = 674000, kIxRaw = 81920, kStride = 757760;
        static_assert((kKvRaw + kIxRaw) % kDirectIoAlign != 0 && kStride % kDirectIoAlign == 0);
        KvSnapshotHeader kh2{};
        kh2.model_hash64 = gh2.model_hash64; kh2.geom_hash64 = gh2.geom_hash64;
        kh2.kv_fmt = 1; kh2.n_attn_layers = 10; kh2.page_tokens = 64; kh2.pos = 18 * 64; kh2.n_pages = 18;
        kh2.kv_page_bytes = kKvRaw; kh2.ix_page_bytes = kIxRaw; kh2.record_stride = kStride;
        std::vector<uint8_t> ksrc(static_cast<size_t>(21) * kStride, 0);
        std::vector<uint8_t> kdst(static_cast<size_t>(21) * kStride, 0);
        for (uint32_t p = 0; p < 21; ++p) {
            fill_seq(ksrc.data() + static_cast<size_t>(p) * kStride, kKvRaw + kIxRaw, 0x990000ULL + p);
        }
        const uint64_t ref_kv_ck = fnv1a_64_update(kFnv1aOffsetBasis, ksrc.data(), static_cast<size_t>(18) * kStride);

        DirectIO::warm_pool(kDefaultIoThreads);
        AlignedBuffer fixed_buf;
        err.reserve(512);
        CHECK(fixed_buf.init_fixed(kSnapChunkBytes, err));
        const void* const orig_ptr = fixed_buf.data();
        CHECK(orig_ptr != nullptr && fixed_buf.capacity() == kSnapChunkBytes && fixed_buf.is_fixed());
        CHECK((reinterpret_cast<uintptr_t>(orig_ptr) % kDirectIoAlign) == 0);

        ::setenv("Q4_TRAP_HOST_ALLOC", "1", 1);
        reset_host_untracked_allocs();
        host_alloc_guard_set_sealed(true);

        // Fixed buffer must refuse >4 MiB loudly with zero reallocs or operator new.
        CHECK(!fixed_buf.reserve(kSnapChunkBytes + kDirectIoAlign, err));
        CHECK(fixed_buf.data() == orig_ptr && fixed_buf.capacity() == kSnapChunkBytes);

        // Multi-chunk streaming GDN write & read roundtrip
        int gdn_w_chunks = 0, gdn_r_chunks = 0;
        size_t gdn_max_w = 0, gdn_max_r = 0;
        CHECK(write_gdn_snapshot(
            gdn_big, gh2, gdn_pay_sz2, fixed_buf,
            [&](uint64_t off, size_t len, void* dst, std::string&) {
                ++gdn_w_chunks;
                if (len > gdn_max_w) gdn_max_w = len;
                auto* out = static_cast<uint8_t*>(dst);
                const uint64_t raw_rem = (off < gdn_raw_sz) ? (gdn_raw_sz - off) : 0ull;
                const size_t cp = static_cast<size_t>(std::min<uint64_t>(len, raw_rem));
                if (cp > 0) std::memcpy(out, gsrc.data() + off, cp);
                if (cp < len) std::memset(out + cp, 0, len - cp);
                return true;
            },
            true, kDefaultIoThreads, err));
        struct stat st_gdn{};
        CHECK(::stat(gdn_big.c_str(), &st_gdn) == 0 &&
              static_cast<uint64_t>(st_gdn.st_size) == sizeof(GdnSnapshotHeader) + gdn_pay_sz2);
        CHECK(gdn_w_chunks == 4 && gdn_max_w == kSnapChunkBytes && gh2.payload_checksum == ref_gdn_ck);

        GdnSnapshotExpect gexp2{gh2.model_hash64, gh2.geom_hash64, 1, 12, 4, 1048576, 65536, 32768, 2064, kXlastBytes, 8192};
        GdnSnapshotHeader gh2_in{};
        CHECK(read_gdn_snapshot(
            gdn_big, gexp2, gh2_in, fixed_buf,
            [&](const GdnSnapshotHeader&, uint64_t off, size_t len, const void* src, std::string&) {
                ++gdn_r_chunks;
                if (len > gdn_max_r) gdn_max_r = len;
                std::memcpy(gdst.data() + off, src, len);
                return true;
            },
            kDefaultIoThreads, err));
        CHECK(gdn_r_chunks == 4 && gdn_max_r == kSnapChunkBytes && gh2_in.pos == 2048);
        CHECK(std::memcmp(gdst.data(), gsrc.data(), gsrc.size()) == 0);
        bool pad_zero = true;
        for (size_t i = gsrc.size(); i < gdst.size(); ++i) pad_zero = pad_zero && (gdst[i] == 0);
        CHECK(pad_zero);

        // Multi-chunk streaming KV full write (18 pages >12 MiB, batch_pages=64 clamped to 5 <=4 MiB), load,
        // incremental append (14->21 across chunk boundary), load, and ftruncate shrink (19 pages).
        int kv_w_chunks = 0, kv_r_chunks = 0, kv_app_chunks = 0;
        size_t kv_max_chunk = 0;
        uint32_t pw2 = 0, pl2 = 0;
        uint64_t bw2 = 0, br2 = 0;
        CHECK(write_kv_snapshot(
            kv_big, kh2, 0, 64, fixed_buf,
            [&](uint32_t p0, uint32_t cnt, void* dst, std::string&) {
                ++kv_w_chunks;
                const size_t cb = static_cast<size_t>(cnt) * kStride;
                if (cb > kv_max_chunk) kv_max_chunk = cb;
                std::memcpy(dst, ksrc.data() + static_cast<size_t>(p0) * kStride, cb);
                return true;
            },
            true, kDefaultIoThreads, pw2, bw2, err));
        struct stat st_kv{};
        CHECK(pw2 == 18 && kv_w_chunks == 4 && kv_max_chunk <= kSnapChunkBytes);
        CHECK(::stat(kv_big.c_str(), &st_kv) == 0 &&
              static_cast<uint64_t>(st_kv.st_size) == sizeof(KvSnapshotHeader) + 18ull * kStride);

        KvSnapshotExpect kexp2{kh2.model_hash64, kh2.geom_hash64, 1, 10, 64, kKvRaw, kIxRaw, kStride, 8192};
        KvSnapshotHeader kh2_in{};
        CHECK(read_kv_snapshot(
            kv_big, kexp2, -1, 64, fixed_buf,
            [](uint32_t np, const KvSnapshotHeader&, std::string&) { return np == 18; },
            [&](uint32_t p0, uint32_t cnt, const void* src, std::string&) {
                ++kv_r_chunks;
                std::memcpy(kdst.data() + static_cast<size_t>(p0) * kStride, src, static_cast<size_t>(cnt) * kStride);
                return true;
            },
            kDefaultIoThreads, kh2_in, pl2, br2, err));
        CHECK(pl2 == 18 && kv_r_chunks == 4 && kh2_in.payload_checksum == ref_kv_ck);
        CHECK(std::memcmp(kdst.data(), ksrc.data(), static_cast<size_t>(18) * kStride) == 0);

        kh2.pos = 21 * 64; kh2.n_pages = 21;
        CHECK(write_kv_snapshot(
            kv_big, kh2, 14, 64, fixed_buf,
            [&](uint32_t p0, uint32_t cnt, void* dst, std::string&) {
                ++kv_app_chunks;
                std::memcpy(dst, ksrc.data() + static_cast<size_t>(p0) * kStride, static_cast<size_t>(cnt) * kStride);
                return true;
            },
            false, kDefaultIoThreads, pw2, bw2, err));
        CHECK(pw2 == 7 && kv_app_chunks == 2);
        CHECK(::stat(kv_big.c_str(), &st_kv) == 0 &&
              static_cast<uint64_t>(st_kv.st_size) == sizeof(KvSnapshotHeader) + 21ull * kStride);

        std::memset(kdst.data(), 0, kdst.size());
        CHECK(read_kv_snapshot(
            kv_big, kexp2, -1, 64, fixed_buf,
            [](uint32_t np, const KvSnapshotHeader&, std::string&) { return np == 21; },
            [&](uint32_t p0, uint32_t cnt, const void* src, std::string&) {
                std::memcpy(kdst.data() + static_cast<size_t>(p0) * kStride, src, static_cast<size_t>(cnt) * kStride);
                return true;
            },
            kDefaultIoThreads, kh2_in, pl2, br2, err));
        CHECK(pl2 == 21 && std::memcmp(kdst.data(), ksrc.data(), static_cast<size_t>(21) * kStride) == 0);

        // Shrink-truncate to 19 pages -> exact ftruncate file size
        kh2.pos = 19 * 64; kh2.n_pages = 19;
        CHECK(write_kv_snapshot(
            kv_big, kh2, 19, 64, fixed_buf,
            [](uint32_t, uint32_t, void*, std::string&) { return true; },
            false, kDefaultIoThreads, pw2, bw2, err));
        CHECK(pw2 == 0 && ::stat(kv_big.c_str(), &st_kv) == 0 &&
              static_cast<uint64_t>(st_kv.st_size) == sizeof(KvSnapshotHeader) + 19ull * kStride);

        // Record stride > 4 MiB fixed buffer must fail loudly with zero allocations.
        KvSnapshotHeader kh_huge = kh2;
        kh_huge.n_pages = 1;
        kh_huge.record_stride = static_cast<uint32_t>(kSnapChunkBytes + kDirectIoAlign);
        CHECK(!write_kv_snapshot(
            kv_big, kh_huge, 0, 1, fixed_buf,
            [](uint32_t, uint32_t, void*, std::string&) { return true; },
            false, kDefaultIoThreads, pw2, bw2, err));

        CHECK(fixed_buf.data() == orig_ptr);
        CHECK(fixed_buf.capacity() == kSnapChunkBytes);
        CHECK(fixed_buf.is_fixed());
        CHECK(host_untracked_allocs() == 0);
        host_alloc_guard_set_sealed(false);

        // Corrupt 1 byte in chunk 3 (>12 MiB offset) and verify streaming GDN checksum rejects it.
        {
            std::fstream f(gdn_big, std::ios::in | std::ios::out | std::ios::binary);
            const size_t cor_off = 3u * kSnapChunkBytes + 17u;
            f.seekp(static_cast<std::streamoff>(sizeof(GdnSnapshotHeader) + cor_off));
            char b = static_cast<char>(gsrc[cor_off] ^ 0xFF);
            f.write(&b, 1);
        }
        CHECK(!read_gdn_snapshot(
            gdn_big, gexp2, gh2_in, fixed_buf,
            [](const GdnSnapshotHeader&, uint64_t, size_t, const void*, std::string&) { return true; },
            kDefaultIoThreads, err));
        CHECK(fixed_buf.data() == orig_ptr && fixed_buf.capacity() == kSnapChunkBytes);

        std::filesystem::remove_all(sdir);
    }

    std::filesystem::remove_all(dir);
    if (g_bad == 0) std::printf("q4_harness_proto_test: ok\n");
    return g_bad == 0 ? 0 : 1;
}
