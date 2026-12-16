// q4_harness_proto_test.cpp - Lean unit tests for Harness IPC parsing and GDN/KV snapshot headers & I/O.
#include "q4/harness_proto.hpp"
#include "harness/snapshot_io.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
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

    std::filesystem::remove_all(dir);
    if (g_bad == 0) std::printf("q4_harness_proto_test: ok\n");
    return g_bad == 0 ? 0 : 1;
}
