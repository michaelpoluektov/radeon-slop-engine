// src/q4lite/q4_main.cpp - qwen4-engine: the Qwen4-35B-A3B .strata engine.
//
//   qwen4-engine --model Qwen4-35B-A3B-Compact-v3.strata --ple-gguf Qwen4-35B-A3B-PLE-Q4.gguf [options] MODE
//
// MODE:
//   --serve                             stdin/stdout line protocol for harness IPC
//   --ids 1,2,3 [--gen N]               greedy continuation of the token ids (prints ids)
//   --jobs jobs.jsonl --out DIR         teacher-forced golden run: one {"id","full_ids","cont_offset","rows"} per line; writes DIR/<id>.tf.bin
//                                       (int32 P, int32 K, ids[P,K], logits[P,K], lse[P]), DIR/<id>.R39.f32 (4 x 2048 streams after layer 39, last position)
//                                       and DIR/<id>.gen.json ({"nan": bool})
//   --info                              print the file's tiers / codes and exit
//   --mtp MTP.strata [--lookup N (4, 0=off)] [--mtp-tree] [--mtp-max-n N (16)] [--mtp-vocab N (24576 adaptive S8_K, 0=all)] [--mtp-vocab-file PATH]
//                                       dynamic cost-benefit speculative decoding (greedy output matches plain greedy)
//   --prompts FILE --gen N [--mtp ...]  one comma-separated id list per line: plain greedy, then (with --mtp) speculative, compared, with tok/s and acceptance per step
// Defaults: --kv int8 --chunk 1024 --max-ctx 32768 --pool-mib 18432 --ple-io auto(direct) --embed-io auto(disk) --device 0 --top 256
#include "strata/core/q4_arch_switch.hpp"
#include "strata/ling32/ling32_json.hpp"
#include "strata/q4lite/q4_file.hpp"

#include "q4_engine.hpp"
#include "q4_serve.hpp"
#include "q4_tier.hpp"
#include "q4_mtp.hpp"
#include "q4_vision.hpp"
#include "q4_batch.hpp"
#include "q4_serve_batch.hpp"
#include "strata/platform/memory.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/spec/suffix_drafter.hpp"
#include "q4_mtp_reserve.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "q4_halo.hpp"
#include "q4/kfd_replay.hpp"
#include "q4/mem_pool.hpp"

#ifdef __linux__
#include <malloc.h>
#endif

#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

#include <algorithm>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#ifndef Q4LITE_VERSION
#define Q4LITE_VERSION "dev"
#endif

using namespace strata::q4lite;

namespace {
struct Opts {
    std::string model, ple, ids_csv, ids_file, jobs, out, capture_dir, mtp, prompts;
    float temp = 0.0f, top_p = 1.0f; int top_k = 64; uint64_t seed = 0; int mtp_screen = -1;
    int mtp_vocab = -1;                 // -1 = auto (24576 adaptive S8_K), 0 = full vocab, >0 = explicit active slots
    std::string mtp_vocab_file;         // --mtp-vocab-file PATH (or STRATA_MTP_VOCAB_FILE / $STATE_DIRECTORY/mtp_vocab_ema.bin; "off" disables)
    std::string tokenizer_json;         // --tokenizer PATH (or STRATA_TOKENIZER_JSON): optional HF tokenizer.json for JSON/diff ShadowSAM drafting
    int lookup_cons = 0;                // --lookup-cons N: consensus lookup (needs --lookup), a single occurrence needs an N-token match
    int lookup = 0, num_digit0 = -1;    // --lookup N (suffix lookup min match; default 4 when --mtp is active, 0 = off), --num-draft DIGIT0 (numeric progression drafter)
    bool lookup_set = false;
    int mtp_tree = -1;                  // --mtp-tree / --no-mtp-tree (env STRATA_MTP_TREE; default OFF, opt-in)
    int mtp_max_n = -1;                 // --mtp-max-n N (2..16; default 16)
    std::string mtp_expert_model;       // --mtp-expert-model auto|tierc|tierb|tiera|uniform
    bool tree_selftest = false;         // --tree-selftest: GPU bit-exact 12-node tree verify + commit parity check
    // pictures (q4_vision.hpp): --vision Vision.strata; loaded on demand and released when idle
    std::string vision, vision_device = "auto", encode_image;
    long long vision_max_pixels = 0;    // --vision-max-pixels N (default budget 1024 picture tokens = 1,048,576 pixels)
    double vision_idle = 0.0;           // --vision-idle S: free the card's copy after S idle seconds (0: keep)
    long long vision_reserve_mib = -1;  // --vision-reserve-mib N: VRAM kept free of experts for the picture reader
    bool features = false;              // --features: one line of what this build can do
    int gen = 0, max_tokens = 1024, max_ctx = 32768, device = 0, top = 256, kv_format = 1;
    bool chunk_set = false;
    bool spec_host = false, info = false, version = false, capture = false, nan_check = true, profile = false, qsa_lsa = false;
    bool serve = false;
    std::string eos_csv, bench_win, bench_tree_win;
    int bench_win_pos = -1;
    bool bench_draft = false;
    int reps = 20;
    double vram_budget_gb = -1.0;       // --vram-budget GB: VRAM for the routed experts
    double expert_frac = -1.0;          // --expert-frac F: measurement, F of the expert bytes in VRAM
    uint64_t vram_reserve_mb = 640;     // --vram-reserve MB
    bool vram_reserve_set = false;
    int parallel = 1;                   // --parallel N: batch slots
    long long prefill_yield_tokens = -1;
    bool par_test = false;
    bool mtp_q4_selftest = false;
    std::string embed_io = "auto";      // --embed-io auto|disk|host|gpu (auto -> disk when pool_mib > 0)
    std::string expert_order = "strp";  // --expert-order strp|id
    std::string ple_io = "auto";        // --ple-io auto|direct|ram|mmap (auto -> direct when pool_mib > 0)
    long long ram_budget_mib = -1;      // --ram-budget-mib N
    long long pool_mib = 18432;         // --pool-mib N: hard unified static pool cap in MiB (0 = legacy unpooled)
};

// ids separated by commas and / or whitespace
std::vector<int> parse_ids(const std::string& s) {
    std::vector<int> v;
    size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && (s[i] == ',' || s[i] == ' ' || (s[i] >= 9 && s[i] <= 13))) ++i;
        if (i >= s.size()) break;
        char* e = nullptr;
        const long x = std::strtol(s.c_str() + i, &e, 10);
        if (e == s.c_str() + i) break;
        v.push_back(static_cast<int>(x));
        i = static_cast<size_t>(e - s.c_str());
    }
    return v;
}

// The RAM the engine may pin for experts and the PLE table: the physical RAM less what the system keeps.  The owner's rule (12-04) is RAM before the drive: the reserve is 2 GiB, or what the app asks for
// with --ram-reserve-mib (20 % of the RAM when the user picks "leave room for my work"); 0 (no limit) only when the RAM is unknown.
uint64_t g_ram_reserve_mib = 2048;
uint64_t auto_ram_budget(uint64_t phys) {
    if (phys == 0) return 0;
    const uint64_t reserve = g_ram_reserve_mib << 20;
    return phys > reserve + (1ull << 30) ? phys - reserve : (1ull << 30);
}

bool parse_args(int argc, char** argv, Opts& o) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char* { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "--model") o.model = next();
        else if (a == "--ple-gguf") o.ple = next();
        else if (a == "--serve") o.serve = true;
        else if (a == "--chunk") { o.max_tokens = std::atoi(next()); o.chunk_set = true; }
        else if (a == "--eos") o.eos_csv = next();
        else if (a == "--vram-budget") o.vram_budget_gb = std::atof(next());
        else if (a == "--expert-frac") o.expert_frac = std::atof(next());
        else if (a == "--vram-reserve") { o.vram_reserve_mb = static_cast<uint64_t>(std::atoll(next())); o.vram_reserve_set = true; }
        else if (a == "--embed-io") o.embed_io = next();
        else if (a == "--expert-order") o.expert_order = next();
        else if (a == "--ram-budget-mib") o.ram_budget_mib = std::atoll(next());
        else if (a == "--pool-mib") o.pool_mib = std::atoll(next());
        else if (a == "--ple-io") o.ple_io = next();
        else if (a == "--ram-reserve-mib") g_ram_reserve_mib = static_cast<uint64_t>(std::max<long long>(0, std::atoll(next())));
        else if (a == "--parallel") o.parallel = std::atoi(next());   // batch slots (continuous batching); 1 = one request at a time
        else if (a == "--prefill-yield-tokens") o.prefill_yield_tokens = std::max<long long>(0, std::atoll(next()));   // --parallel: a prompt pass beside decoding slots reads at most N tokens (prefill_yield.hpp)
        else if (a == "--par-test") o.par_test = true;   // --prompts FILE --gen N --parallel P: the prompts alone, then in batch slots together: per-slot ids compared, aggregate tok/s
        else if (a == "--ids") o.ids_csv = next();
        else if (a == "--ids-file") o.ids_file = next();
        else if (a == "--gen") o.gen = std::atoi(next());
        else if (a == "--bench-window") o.bench_win = next();
        else if (a == "--bench-window-pos") o.bench_win_pos = std::atoi(next());
        else if (a == "--bench-tree-window") o.bench_tree_win = next();
        else if (a == "--bench-draft") o.bench_draft = true;
        else if (a == "--reps") o.reps = std::atoi(next());
        else if (a == "--mtp") o.mtp = next();
        else if (a == "--spec-host") o.spec_host = true;   // the host-accept (sampling) cycle even for temperature 0: the test of the sampling path
        else if (a == "--mtp-vocab") o.mtp_vocab = std::atoi(next());
        else if (a == "--mtp-vocab-file") o.mtp_vocab_file = next();
        else if (a == "--tokenizer") o.tokenizer_json = next();
        else if (a == "--lookup-cons") o.lookup_cons = std::atoi(next());
        else if (a == "--lookup") { o.lookup = std::atoi(next()); o.lookup_set = true; }
        else if (a == "--num-draft") o.num_digit0 = std::atoi(next());
        else if (a == "--mtp-screen") o.mtp_screen = 1;
        else if (a == "--no-mtp-screen") o.mtp_screen = 0;
        else if (a == "--mtp-tree") o.mtp_tree = 1;
        else if (a == "--no-mtp-tree") o.mtp_tree = 0;
        else if (a == "--mtp-max-n") o.mtp_max_n = std::atoi(next());
        else if (a == "--mtp-expert-model") o.mtp_expert_model = next();
        else if (a == "--tree-selftest") o.tree_selftest = true;
        else if (a == "--temp") o.temp = static_cast<float>(std::atof(next()));
        else if (a == "--top-p") o.top_p = static_cast<float>(std::atof(next()));
        else if (a == "--top-k") o.top_k = std::atoi(next());
        else if (a == "--seed") o.seed = static_cast<uint64_t>(std::strtoull(next(), nullptr, 10));
        else if (a == "--prompts") o.prompts = next();
        else if (a == "--jobs") o.jobs = next();
        else if (a == "--out") o.out = next();
        else if (a == "--max-ctx") o.max_ctx = std::atoi(next());
        else if (a == "--device") o.device = std::atoi(next());
        else if (a == "--kv") {   // fp16 | int8 | fp8 | k8v4 | q4_0
            const std::string v = next();
            if (v == "fp16") o.kv_format = 0; else if (v == "int8") o.kv_format = 1; else if (v == "fp8") o.kv_format = 2; else if (v == "k8v4") o.kv_format = 3; else if (v == "q4_0" || v == "q4") o.kv_format = 4;
            else { std::fprintf(stderr, "--kv must be fp16, int8, fp8, k8v4 or q4_0\n"); return false; }
        }
        else if (a == "--top") o.top = std::atoi(next());
        else if (a == "--capture-dir") { o.capture_dir = next(); o.capture = true; }
        else if (a == "--info") o.info = true;
        else if (a == "--profile") o.profile = true;
        else if (a == "--qsa-lsa") o.qsa_lsa = true;
        else if (a == "--version") o.version = true;
        else if (a == "--features") o.features = true;
        else if (a == "--mtp-q4-selftest") o.mtp_q4_selftest = true;
        else if (a == "--vision") {
            const char* v = (i + 1 < argc && std::strncmp(argv[i + 1], "--", 2) != 0) ? next() : "";
            if (!v[0]) { std::fprintf(stderr, "qwen4-engine: --vision requires a file path\n"); return false; }
            o.vision = v;
        }
        else if (a == "--vision-device") o.vision_device = next();
        else if (a == "--vision-max-pixels") o.vision_max_pixels = std::atoll(next());
        else if (a == "--vision-idle") o.vision_idle = std::atof(next());
        else if (a == "--vision-reserve-mib") o.vision_reserve_mib = std::atoll(next());
        else if (a == "--encode-image") o.encode_image = next();
        else { std::fprintf(stderr, "qwen4-engine: unknown option %s\n", a.c_str()); return false; }
    }
    return true;
}

void write_f32(const std::string& path, const std::vector<float>& v) {
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(float)));
}

// top-K (descending) + logsumexp of one logits row
void topk_row(const float* lg, int V, int K, int* ids, float* vals, float& lse) {
    std::vector<int> idx(V);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), [&](int a, int b) { return lg[a] > lg[b] || (lg[a] == lg[b] && a < b); });
    for (int k = 0; k < K; ++k) { ids[k] = idx[k]; vals[k] = lg[idx[k]]; }
    const float m = vals[0];
    double s = 0.0;
    for (int i = 0; i < V; ++i) s += std::exp(static_cast<double>(lg[i]) - m);
    lse = static_cast<float>(m + std::log(s));
}
// --vision FILE --encode-image PICTURE --out FILE [--vision-device gpu|cpu]: the reader alone (no model, no engine): writes strata-vision's record (int32 'SVE1', n_tokens, nx, ny, n_embd, then
// float32 [n_tokens][n_embd]) so the output can be compared with `strata-vision --mmproj` on the same picture
int encode_image_mode(const Opts& o) {
    if (o.vision.empty() || o.out.empty()) { std::fprintf(stderr, "usage: strata-q4-lite --vision Vision.strata --encode-image PICTURE --out FILE [--vision-device gpu|cpu] [--vision-max-pixels N]\n"); return 2; }
    VisionOpts vo;
    vo.file = o.vision;
    vo.backend = o.vision_device;
    vo.device = o.device;
    vo.max_pixels = o.vision_max_pixels;
    Q4Vision v;
    std::string err;
    if (!v.init(vo, err)) { std::fprintf(stderr, "vision: %s\n", err.c_str()); return 1; }
    std::vector<float> rows;
    int gh = 0, gw = 0;
    const auto t0 = std::chrono::steady_clock::now();
    if (!v.encode_file(o.encode_image, rows, gh, gw, err)) { std::fprintf(stderr, "vision: %s\n", err.c_str()); return 1; }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const int32_t hdr[5] = {0x31455653, gh * gw, gw, gh, v.cfg().out_dim};   // nx = columns, ny = rows
    std::ofstream f(o.out, std::ios::binary);
    f.write(reinterpret_cast<const char*>(hdr), sizeof hdr);
    f.write(reinterpret_cast<const char*>(rows.data()), static_cast<std::streamsize>(rows.size() * sizeof(float)));
    std::printf("encoded %s: %d x %d tokens (%d), %.0f ms (%s; first call includes the weight upload)\n", o.encode_image.c_str(), gw, gh, gh * gw, ms, v.backend().c_str());
    return 0;
}
}  // namespace

int main(int argc, char** argv) {
    Opts o;
    if (!parse_args(argc, argv, o)) return 2;
    if (o.qsa_lsa) strata::kernels::qsa_ward_lsa_set(true);
    if (!o.mtp.empty() && o.vram_reserve_mb < 1000) o.vram_reserve_mb = 1000;
    if (!o.mtp.empty() || o.tree_selftest) {
        setenv("STRATA_Q4_GRAPH", "1", 0);
        if (!strata::core::q4_arch_enabled()) setenv("STRATA_Q4_ONE_STREAM", "1", 0);
    }
    if (o.version) { std::printf("qwen4-engine %s\n", Q4LITE_VERSION); return 0; }
    if (o.features) { std::printf("features vision=1 mtp=1 parallel=1 serve=1 version=%s\n", Q4LITE_VERSION); return 0; }
    if (o.mtp_q4_selftest) { std::string rep; const bool ok = mtp_q4_selftest(o.device, rep); std::printf("%smtp-q4-selftest: %s\n", rep.c_str(), ok ? "PASS" : "FAIL"); return ok ? 0 : 1; }
    if (!o.encode_image.empty()) return encode_image_mode(o);
    if (o.model.empty()) { std::fprintf(stderr, "usage: qwen4-engine --model FILE.strata [--ple-gguf PLE.gguf] (--ids ... | --jobs ... --out DIR | --serve | --info)\n"); return 2; }
    const int halo = halo_q4_mode(o.device);
    const bool halo_pack = halo && halo_q4_env_sub("STRATA_HALO_Q4_PACK", false);
    if (halo && halo_q4_env_sub("STRATA_HALO_Q4_GRAPH", true)) {
        setenv("STRATA_Q4_GRAPH", "1", 0);
        setenv("STRATA_Q4_ONE_STREAM", "1", 0);
    }
    if (halo) std::fprintf(stderr, "qwen4-engine: STRATA_HALO_Q4 on (%s form): one-stream decode graphs, %s, device argmax for greedy requests%s\n", halo == 1 ? "exact" : "fast",
                           halo_pack ? "packed S8_K copies kept" : "no packed S8_K copies (file-form kernels)", halo == 2 ? ", Q8_1 expert activations" : "");
    if (o.serve) {
        std::fflush(stdout);
        serve_detail::g_out = fdopen(dup(1), "w");
        dup2(2, 1);
    }
    if (!o.ids_file.empty()) {
        std::ifstream idf(o.ids_file);
        if (!idf) { std::fprintf(stderr, "cannot read %s\n", o.ids_file.c_str()); return 1; }
        std::stringstream buf;
        buf << idf.rdbuf();
        o.ids_csv = buf.str();
    }
    if (halo == 2 && !o.chunk_set) {
        if (halo_q4_env_sub("STRATA_HALO_Q4_CHUNK4K", true)) {
            o.max_tokens = 4096;
        } else if (halo_q4_is_gfx1103(o.device) && halo_q4_env_sub("STRATA_HALO_Q4_CHUNK2K", false)) {
            o.max_tokens = 2048;
        }
    }
    constexpr int kMaxChunk = 4096;
    if (o.max_tokens > kMaxChunk) {
        std::fprintf(stderr, "qwen4-engine: note: the prefill chunk (--chunk %d) is clamped to %d tokens (attention kernel limit); longer prompts are fed in several chunks\n", o.max_tokens, kMaxChunk);
        o.max_tokens = kMaxChunk;
    }
    std::string err;
    Q4File f;
    if (!f.open(o.model, err)) { std::fprintf(stderr, "open: %s\n", err.c_str()); return 1; }
    const Manifest& man = f.man();
    std::printf("model %s tier %s format %s geometry %s, %zu trunk tensors\n", man.model_name.c_str(), man.tier.c_str(), man.format.c_str(), man.geometry.c_str(), man.trunk.size());
    struct PoolGuard {
        bool owned = false;
        ~PoolGuard() { if (owned) global_pool().destroy(); }
    } pool_guard;
    if (!o.info && o.pool_mib > 0) {
        PoolAllocOptions popt;
        popt.cap_bytes = static_cast<size_t>(o.pool_mib) << 20;
        popt.device = o.device;
        popt.strict_seal = false;
        popt.use_noncoherent_weights = true;
        if (!global_pool().init(popt, err)) { std::fprintf(stderr, "pool init: %s\n", err.c_str()); return 1; }
        pool_guard.owned = true;
        // Keep chunk sizing pool-safe for larger custom checkpoints (~18-21 GiB) when --chunk was not explicitly specified.
        if (!o.chunk_set && o.max_tokens > 1024) {
            const uint64_t resident_est = f.section_bytes(1) + f.section_bytes(4);
            const uint64_t cap_b = static_cast<uint64_t>(o.pool_mib) << 20;
            if (cap_b < resident_est + (4ull << 30)) {
                std::fprintf(stderr, "qwen4-engine: note: default prefill chunk %d -> 1024 (keeps headroom in %lld MiB pool for %.2f GiB checkpoint)\n",
                             o.max_tokens, o.pool_mib, resident_est / 1073741824.0);
                o.max_tokens = 1024;
            }
        }
    }
    if (!o.mtp.empty()) {
        uint64_t tot_b = 0;
        const uint64_t free_b = global_pool().active() ? global_pool().remaining_bytes() : q4_free_device_bytes(o.device, &tot_b);
        std::error_code fec;
        uint64_t file_b = o.model.empty() ? 0 : static_cast<uint64_t>(std::filesystem::file_size(o.model, fec));
        if (fec) file_b = 0;
        // Disk-offloaded embed_tokens (~500 MiB) does not occupy StaticPool/VRAM.
        const bool will_embed_disk = (o.embed_io == "disk") || (o.embed_io == "auto" && o.pool_mib > 0);
        if (will_embed_disk) {
            if (const TensorInfo* et = f.man().find("model.language_model.embed_tokens.weight")) {
                file_b = file_b > et->bytes ? (file_b - et->bytes) : 0;
            }
        }
        std::string tier_lc = man.tier;
        for (char& ch : tier_lc) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        const double lazy_mib = (halo == 2 && !global_pool().active()) ? kHaloLazyPerTokenMib : 0.0;
        const Q4MtpPlan plan_m = q4_mtp_plan(free_b >> 20, file_b >> 20, o.max_tokens, o.chunk_set, o.max_ctx, std::max(1, o.parallel), o.vram_reserve_mb,
                                             tier_lc.find("ultra") != std::string::npos, lazy_mib);
        for (const std::string& n : plan_m.notes) std::fprintf(stderr, "qwen4-engine: note: %s\n", n.c_str());
        o.max_tokens = plan_m.chunk;
        if (o.parallel > plan_m.slots) o.parallel = plan_m.slots;
        if (plan_m.drop_mtp) {
            o.mtp.clear();
        } else {
#ifdef Q4_MTP_HAS_UMA_RESERVE
            if (global_pool().active()) {
                const uint64_t uma_res = q4_mtp_reserve_mib_uma(o.max_tokens, o.max_ctx, std::max(1, o.parallel), true);
                o.vram_reserve_mb = o.vram_reserve_set ? std::max<uint64_t>(o.vram_reserve_mb, uma_res) : uma_res;
            } else
#endif
            {
                o.vram_reserve_mb = plan_m.reserve_mib;
            }
        }
    }
    // Engine-dictated suffix lookup default: min_match=4 when MTP is active, unless explicitly overridden (--lookup 0 disables).
    if (!o.mtp.empty() && !o.lookup_set) o.lookup = 4;
    // ---- pictures: the file's header only (a missing / foreign / truncated file = one line, pictures off, the model runs text).  The card keeps the reader's weights + one picture free of experts.
    Q4Vision vision;
    bool vision_on = false;
    if (!o.vision.empty() && !o.info) {
        std::string verr;
        VisionOpts vo;
        vo.file = o.vision; vo.backend = o.vision_device; vo.idle_s = o.vision_idle; vo.device = o.device; vo.max_pixels = o.vision_max_pixels;
        if (!o.serve) std::fprintf(stderr, "[vision] pictures are served by --serve only; outside it --vision only sets the M-RoPE table (the golden and speed runs use it to show that text does not move)\n");
        if (!vision.init(vo, verr)) std::fprintf(stderr, "[vision] pictures are off: %s\n", verr.c_str());
        else {
            vision_on = true;
            const int toks = o.vision_max_pixels > 0 ? static_cast<int>(std::min<long long>(1024, std::max<long long>(1, o.vision_max_pixels / 1024))) : 1024;
            const long long need_mib = o.vision_device == "cpu" ? 0 : (o.vision_reserve_mib >= 0 ? o.vision_reserve_mib : static_cast<long long>((Q4Vision::device_need_bytes(vision.cfg(), toks) + (1ull << 20) - 1) >> 20));
            o.vram_reserve_mb += static_cast<uint64_t>(need_mib);
            std::printf("vision: %s (%d blocks, out %d), %lld MiB of the card kept free for it\n", o.vision.c_str(), vision.cfg().depth, vision.cfg().out_dim, need_mib);
        }
    }
    if (o.info) {
        std::string derr;
        const bool dok = f.validate_directory(derr);
        std::printf("expert directory: %s%s\n", dok ? "ok" : "BAD: ", dok ? "" : derr.c_str());
        std::printf("%s", describe_profile(f).c_str());
        std::printf("prefill chunk limit: %d tokens (--chunk above it is clamped; attention kernel limit)\n", kMaxChunk);
        return dok ? 0 : 1;
    }

    // ---- staged load: the trunk, then the engine's own buffers (KV, state, scratch), then the experts into what is left of the card (the hottest ones in a VRAM pool,
    // the rest in pinned host memory read in place by the kernels), then the packed S8 copies if everything still fits (q4_tier.hpp)
    GpuModel model;
    LoadOptions lo;
    lo.device = o.device;
    lo.load_experts = false;
    uint64_t free0 = 0, total0 = 0;
    (void) cudaSetDevice(o.device);
    bool integrated = false;
    free0 = q4_free_device_bytes(o.device, &total0, &integrated);
    (void)free0;
    (void)integrated;
    bool auto_embed_host = (total0 < (20ull << 30));
    if (o.embed_io == "disk" || (o.embed_io == "auto" && o.pool_mib > 0)) {
        lo.embed_on_disk = true;
        lo.embed_on_host = false;
    } else if (o.embed_io == "host" || (o.embed_io == "auto" && auto_embed_host)) {
        lo.embed_on_host = true;
    }
    if (o.pool_mib > 0 && o.ple_io == "auto") o.ple_io = "direct";
    uint64_t load_trunk_est = f.section_bytes(1);
    if (lo.embed_on_disk) {
        if (const TensorInfo* et = f.man().find("model.language_model.embed_tokens.weight")) {
            load_trunk_est = load_trunk_est > et->bytes ? (load_trunk_est - et->bytes) : 0;
        }
    }
    const uint64_t load_exp_est = f.section_bytes(4);
    uint64_t load_mtp_est = 0;
    if (!o.mtp.empty()) {
        std::error_code mfec;
        const uint64_t mfsz = static_cast<uint64_t>(std::filesystem::file_size(o.mtp, mfec));
        if (!mfec) load_mtp_est = mfsz;
    }
    const uint64_t load_total = load_trunk_est + load_exp_est + load_mtp_est;
    auto emit_load_progress = [&](const char* stage, uint64_t done_bytes) {
        if (!o.serve) return;
        const uint64_t clamped = std::min(done_bytes, load_total);
        serve_detail::proto("LOAD_PROGRESS %s %llu %llu", stage, static_cast<unsigned long long>(clamped), static_cast<unsigned long long>(load_total));
    };
    emit_load_progress("init", 0);
    if (o.serve) {
        lo.on_progress = [&](uint64_t tb) { emit_load_progress("trunk", std::min(tb, load_trunk_est)); };
    }
    if (!model.load(f, lo, err)) { std::fprintf(stderr, "load: %s\n", err.c_str()); return 1; }
    emit_load_progress("trunk", load_trunk_est);
    if (halo == 2 && halo_q4_env_sub("STRATA_HALO_Q4_PLE_SEED", false) && !model.load_ple_hot_seed(f, err)) {
        std::fprintf(stderr, "PLE hot seed: %s (continuing without GPU hot seed)\n", err.c_str());
        err.clear();
    }

    strata::kernels::PleTable ple;
    if (!o.ple.empty()) {
        strata::kernels::PleIoOptions io;
        if (const char* pm = std::getenv("STRATA_Q4_PLE_IO")) {   // test hook: ram = memory-mapped and locked in RAM, mmap = memory-mapped; default = direct SSD reads
            if (std::string(pm) == "ram") { io.mode = strata::kernels::PleIo::Mmap; io.lock = true; }
            else if (std::string(pm) == "mmap") io.mode = strata::kernels::PleIo::Mmap;
        }
        if (!ple.open(o.ple, err, io)) { std::fprintf(stderr, "PLE open: %s\n", err.c_str()); return 1; }
        std::printf("PLE table %s: %llu rows\n", ple.format(), static_cast<unsigned long long>(ple.rows()));
    }
    EngineOptions eo;
    eo.max_tokens = o.max_tokens;
    eo.max_ctx = o.max_ctx;
    eo.kv_format = o.kv_format;
    eo.device = o.device;
    eo.capture = o.capture;
    if (o.serve || (o.jobs.empty() && !o.capture)) eo.logits_rows = 16;   // the serve loop and the generation modes ask for 1 row (a window: <= 16); the teacher-forced jobs keep max_tokens rows
    int slots_asked = std::max(1, std::min(o.parallel, o.max_tokens));
    eo.slots = slots_asked;
    if (slots_asked > 1 && eo.logits_rows < slots_asked) eo.logits_rows = std::max(16, slots_asked);
    eo.profile = o.profile || std::getenv("STRATA_Q4_PROFILE") != nullptr;
    eo.enable_verify = !o.mtp.empty() || !o.bench_win.empty() || o.lookup > 0 || o.num_digit0 >= 0 || o.tree_selftest;
    {
        // Reserve deferred Section 4 experts + reserve_mb so StrixRadixPagedArena never starves resident experts on large custom checkpoints.
        uint64_t exp_res = f.section_bytes(4);
        if (!global_pool().active()) {
            if (o.expert_frac >= 0.0 && o.expert_frac < 1.0) exp_res = static_cast<uint64_t>(exp_res * o.expert_frac);
            if (o.vram_budget_gb >= 0.0) exp_res = std::min(exp_res, static_cast<uint64_t>(o.vram_budget_gb * 1073741824.0));
        }
        eo.kv_reserve_bytes = exp_res + o.vram_reserve_mb * (1ull << 20);
    }
    emit_load_progress("engine", load_trunk_est);
    Q4Engine eng;
    if (!eng.init(model, eo, o.ple.empty() ? nullptr : &ple, err)) { std::fprintf(stderr, "engine: %s\n", err.c_str()); return 1; }
    if (vision_on && !eng.enable_mm(err)) { std::fprintf(stderr, "[vision] pictures are off: %s\n", err.c_str()); vision_on = false; }   // before the first forward: the decode graphs capture the M-RoPE table's address
    if (vision_on) vision.set_shared_scratch(eng.vision_transient_buf(), eng.vision_transient_bytes());
    std::printf("q4lite: mixers state arena %.1f MiB for %d slot(s)\n", eng.state_bytes() / 1048576.0, eng.slots());
    {
        const uint64_t freeb = q4_free_device_bytes(o.device);
        const uint64_t reserve = o.vram_reserve_mb * (1ull << 20);
        ExpertPlan plan;
        // Under unified UMA StaticPool, WeightsNonCoherent and HostControl share the exact same cap;
        // keep 100% of experts in fast NonCoherent memory unless --vram-budget / --expert-frac overrides.
        plan.vram_budget = global_pool().active() ? ~0ull : (freeb > reserve ? freeb - reserve : 0);
        if (o.vram_budget_gb >= 0.0) plan.vram_budget = static_cast<uint64_t>(o.vram_budget_gb * 1073741824.0);
        plan.vram_frac = o.expert_frac;
        if (o.serve) {
            plan.on_progress = [&](uint64_t eb) { emit_load_progress("experts", load_trunk_est + std::min(eb, load_exp_est)); };
        }
        std::string how = "expert id order";
        if (o.expert_order != "id" && !expert_hot_order(f, plan.order, how)) { std::fprintf(stderr, "expert order: %s\n", how.c_str()); return 1; }
        emit_load_progress("experts", load_trunk_est);
        if (!model.load_experts(f, plan, err)) { std::fprintf(stderr, "load experts: %s\n", err.c_str()); return 1; }
        emit_load_progress("experts", load_trunk_est + load_exp_est);
        std::printf("experts: %d in VRAM (%.2f GiB), %d in pinned host memory (%.2f GiB), ranked by %s; card free before %.2f GiB\n", model.experts_vram, model.expert_vram_bytes / 1073741824.0,
                    model.experts_host, model.expert_host_bytes / 1073741824.0, how.c_str(), freeb / 1073741824.0);
        const bool allow_host_pack = strata::core::q4_arch_flag("STRATA_Q4_PACK_S8");
        if (!std::getenv("STRATA_Q4_NO_PACK") && !(halo && !halo_pack) && (allow_host_pack || model.experts_host == 0)) {
            emit_load_progress("pack", load_trunk_est + load_exp_est);
            if (!model.build_packed_s8(reserve, err)) { std::fprintf(stderr, "pack: %s\n", err.c_str()); return 1; }
        }
        const char* emb_where = model.embed_disk.active() ? ", embed_tokens on disk (O_DIRECT + 4096-row LRU)" : (model.h_embed ? ", embed_tokens on the host" : "");
        std::printf("%s, packed S8 %s %.2f GiB%s\n", model.report().c_str(), (model.packed_bytes > 0 && !model.head.p) ? "in-place" : "copies", model.packed_bytes / 1073741824.0, emb_where);
        if (global_pool().active()) std::fprintf(stderr, "%s\n", eng.format_mem_stats().c_str());
    }

    // ---- the PLE (engram) table: default O_DIRECT on disk unless explicitly --ple-io ram/mmap or fits spare RAM
    if (!o.ple.empty() && o.ple_io != "direct") {
        const uint64_t phys = strata::platform::total_physical_memory();
        const uint64_t cap = o.ram_budget_mib > 0 ? static_cast<uint64_t>(o.ram_budget_mib) << 20 : auto_ram_budget(phys);
        const uint64_t pinned = model.expert_host_bytes;
        const uint64_t room = cap > pinned ? cap - pinned : 0;
        const uint64_t need = ple.table_bytes();
        if (o.ple_io == "ram" || o.ple_io == "mmap" || (cap > 0 && need + (1ull << 30) <= room)) {
            strata::kernels::PleIoOptions rio;
            rio.mode = strata::kernels::PleIo::Mmap;
            rio.lock = (o.ple_io != "mmap");
            ple.close();
            std::string perr;
            if (ple.open(o.ple, perr, rio) && (ple.locked() || o.ple_io == "mmap")) {
                std::printf("PLE table: %s in RAM (%.1f GiB; RAM budget %.1f GiB, experts pinned %.1f GiB)\n", ple.locked() ? "locked" : "mapped", need / 1073741824.0, cap / 1073741824.0, pinned / 1073741824.0);
            } else {
                std::fprintf(stderr, "PLE table: the lock in RAM failed (%s): reading rows from the drive\n", perr.c_str());
                ple.close();
                strata::kernels::PleIoOptions dio;
                if (!ple.open(o.ple, err, dio)) { std::fprintf(stderr, "PLE open: %s\n", err.c_str()); return 1; }
            }
        } else {
            std::printf("PLE table: stays on the drive (%.1f GiB needs more than the %.1f GiB of the RAM budget left after the experts)\n", need / 1073741824.0, room / 1073741824.0);
        }
    }

    const int V = model.cfg.V;
    HostShadowTokenizer shadow_tok;
    std::string tok_path = o.tokenizer_json;
    if (tok_path.empty()) {
        if (const char* e = std::getenv("STRATA_TOKENIZER_JSON"); e && e[0]) tok_path = e;
    }
    if (!tok_path.empty()) {
        std::string terr;
        if (shadow_tok.load_file(tok_path, terr)) {
            HostDrafter::set_global_shadow_codec(shadow_tok.make_codec());
            std::fprintf(stderr, "ShadowSAM tokenizer loaded: %s (%d tokens)\n", tok_path.c_str(), shadow_tok.vocab_size());
        } else {
            std::fprintf(stderr, "ShadowSAM tokenizer (%s): %s (disabled)\n", tok_path.c_str(), terr.c_str());
        }
    }
    Q4Mtp mtp;
    const bool use_mtp = !o.mtp.empty();
    std::string mtp_vocab_file = o.mtp_vocab_file;
    auto is_disabled_path = [](const std::string& p) {
        return p == "off" || p == "none" || p == "0";
    };
    if (is_disabled_path(mtp_vocab_file)) {
        mtp_vocab_file.clear();
    } else if (mtp_vocab_file.empty()) {
        if (const char* e = std::getenv("STRATA_MTP_VOCAB_FILE"); e && e[0]) {
            if (!is_disabled_path(e)) mtp_vocab_file = e;
        } else if (const char* sd = std::getenv("STATE_DIRECTORY"); sd && sd[0]) {
            // Systemd StateDirectory integration (covers both services.qwen4-engine and external harnesses).
            std::string dir(sd);
            const size_t colon = dir.find(':');
            if (colon != std::string::npos) dir.resize(colon);
            while (!dir.empty() && dir.back() == '/') dir.pop_back();
            if (!dir.empty()) mtp_vocab_file = dir + "/mtp_vocab_ema.bin";
        }
    }
    auto save_mtp_vocab_if_set = [&]() {
        if (use_mtp && !mtp_vocab_file.empty() && mtp.using_adaptive_vocab()) {
            std::string verr;
            if (!mtp.save_vocab_file(mtp_vocab_file, verr)) {
                std::fprintf(stderr, "MTP vocab save (%s): %s\n", mtp_vocab_file.c_str(), verr.c_str());
            }
        }
    };
    if (use_mtp) {
        emit_load_progress("mtp", load_trunk_est + load_exp_est);
        Q4File mf;
        if (!mf.open(o.mtp, err)) { std::fprintf(stderr, "MTP open: %s\n", err.c_str()); return 1; }
        if (!mtp.load(mf, o.device, err)) { std::fprintf(stderr, "MTP load: %s\n", err.c_str()); return 1; }
        const bool has_screen = f.man().find2("top64k_screen_ids_i32") != nullptr && f.man().find2("dfly_screen_head_s4k") != nullptr;
        const bool no_screen_env = std::getenv("STRATA_Q4_NO_SCREEN") && std::getenv("STRATA_Q4_NO_SCREEN")[0] == '1';
        const bool auto_screen = strata::core::q4_arch_env_set("STRATA_Q4_SCREEN_AUTO")
                                     ? strata::core::q4_arch_env_on("STRATA_Q4_SCREEN_AUTO")
                                     : false;
        const bool want_screen = (o.mtp_screen == 1) || (o.mtp_screen < 0 && has_screen && auto_screen && !no_screen_env);
        const char* av_env = std::getenv("STRATA_Q4_ADAPTIVE_VOCAB");
        const bool av_enabled = !(av_env && (av_env[0] == '0' || av_env[0] == 'f' || av_env[0] == 'F' || av_env[0] == 'n' || av_env[0] == 'N'));
        int eff_mtp_vocab = o.mtp_vocab;
        if (eff_mtp_vocab < 0) {
            if (const char* e = std::getenv("STRATA_HALO_Q4_MTP_VOCAB"); e && e[0]) eff_mtp_vocab = std::atoi(e);
            else if (const char* e = std::getenv("STRATA_Q4_MTP_VOCAB"); e && e[0]) eff_mtp_vocab = std::atoi(e);
            else eff_mtp_vocab = av_enabled ? 24576 : 32768;
        }
        const bool want_adaptive = !want_screen && av_enabled &&
                                   model.head.p != nullptr && model.head.code == 8 && (model.head.cols & 255) == 0 &&
                                   eff_mtp_vocab > 0 && eff_mtp_vocab < model.cfg.V;
        if (!mtp.init(model, eo, eng.stream(), err, eng.shared_transient_buf(), eng.shared_transient_bytes(),
                      /*defer_emb_dev=*/want_screen || want_adaptive)) { std::fprintf(stderr, "MTP init: %s\n", err.c_str()); return 1; }
        mtp.profile = eo.profile;
        bool screen_loaded = false;
        if (want_screen) {
            if (!mtp.load_screen(f, err)) { std::fprintf(stderr, "MTP screen: %s\n", err.c_str()); return 1; }
            screen_loaded = true;
        } else if (o.mtp_screen != 0 && !no_screen_env && has_screen && halo && halo_q4_env_sub("STRATA_HALO_Q4_SCREEN", false)) {
            std::string serr;
            if (mtp.load_screen(f, serr)) screen_loaded = true;
            else std::fprintf(stderr, "MTP screen: %s (using adaptive/prefix head)\n", serr.c_str());
        }
        if (!screen_loaded) {
            if (want_adaptive) {
                if (!mtp.init_adaptive_vocab(eff_mtp_vocab, mtp_vocab_file, err)) {
                    std::fprintf(stderr, "MTP adaptive vocab: %s\n", err.c_str());
                    return 1;
                }
            } else {
                mtp.set_head_rows(eff_mtp_vocab);
            }
        }
        emit_load_progress("mtp", load_total);
        std::printf("%s\n", mtp.report().c_str());
        if (global_pool().active()) std::fprintf(stderr, "%s\n", eng.format_mem_stats().c_str());
    }
    auto env_flag = [](const char* k, bool def) -> bool {
        const char* v = std::getenv(k);
        if (!v || !v[0]) return def;
        return v[0] != '0' && v[0] != 'f' && v[0] != 'F' && v[0] != 'n' && v[0] != 'N';
    };
    DynamicMtpCfg dcfg;
    if (use_mtp) {
        dcfg.allow_branching = (o.mtp_tree >= 0) ? (o.mtp_tree != 0) : env_flag("STRATA_MTP_TREE", false);
        int max_n_env = 16;
        if (const char* e = std::getenv("STRATA_MTP_MAX_N"); e && e[0]) max_n_env = std::atoi(e);
        dcfg.max_n = std::clamp(o.mtp_max_n > 0 ? o.mtp_max_n : max_n_env, 2, 16);
        std::string em_m = o.mtp_expert_model;
        if (em_m.empty()) {
            if (const char* e = std::getenv("STRATA_MTP_EXPERT_MODEL"); e && e[0]) em_m = e;
            else em_m = "auto";
        }
        dcfg.expert_model_mode = em_m;
        dcfg.direct_ple = (o.ple_io == "direct");
        if (!mtp.init_expert_model(&f, model.embed_disk.active() ? &model.embed_disk : nullptr, model.h_embed, dcfg.expert_model_mode, err)) {
            std::fprintf(stderr, "MTP ExpertCostModel: %s\n", err.c_str());
            return 1;
        }
        eng.set_capture_win_ridx(mtp.expert_model_want_ridx());
        std::fprintf(stderr, "MTP dynamic policy: tree=%d max_n=%d expert_model=%s (tier=%d, capture_ridx=%d)\n",
                     dcfg.allow_branching ? 1 : 0, dcfg.max_n, dcfg.expert_model_mode.c_str(),
                     static_cast<int>(mtp.expert_model().active_tier()),
                     eng.capture_win_ridx() ? 1 : 0);
    }
    // Release startup-only Q4File manifest/directory heap metadata, preload all KFD fatbin modules into
    // GPU memory + kernel lookup cache, warm the persistent DirectIO worker pool, and trim glibc heap before seal().
    if (!use_mtp || model.embed_disk.active() || model.h_embed != nullptr) {
        if (use_mtp) mtp.expert_model().detach_file();
        f.close();
    } else {
        f.release_manifest();
    }
    q4_kfd_preload_all_modules();
    DirectIO::warm_pool();
#ifdef __linux__
    (void)malloc_trim(0);
#endif
    if (o.tree_selftest) {
        if (global_pool().active()) global_pool().seal();
        std::string rep;
        const bool ok = tree_verify_selftest(eng, rep);
        if (global_pool().active()) global_pool().unseal();
        std::printf("%stree-selftest: %s\n", rep.c_str(), ok ? "PASS" : "FAIL");
        if (global_pool().active()) std::fprintf(stderr, "%s\n", eng.format_mem_stats().c_str());
        return ok ? 0 : 1;
    }
    auto summarize_samples = [](std::vector<double> vals, double& mean_out, double& median_out, double& iqr_out) {
        if (vals.empty()) { mean_out = median_out = iqr_out = 0.0; return; }
        double sum = 0.0;
        for (double v : vals) sum += v;
        mean_out = sum / static_cast<double>(vals.size());
        std::sort(vals.begin(), vals.end());
        auto pct = [&](double p) -> double {
            const double idx = p * static_cast<double>(vals.size() - 1);
            const size_t lo = static_cast<size_t>(idx);
            const size_t hi = std::min(vals.size() - 1, lo + 1);
            const double frac = idx - static_cast<double>(lo);
            return vals[lo] * (1.0 - frac) + vals[hi] * frac;
        };
        median_out = pct(0.50);
        iqr_out = pct(0.75) - pct(0.25);
    };
    auto load_bench_prompt = [&](int target_pos, std::vector<int>& out_ids) -> bool {
        out_ids = parse_ids(o.ids_csv);
        if (out_ids.empty() && !o.prompts.empty()) {
            std::ifstream pf(o.prompts);
            std::string line;
            if (std::getline(pf, line)) out_ids = parse_ids(line);
        }
        if (out_ids.empty()) return false;
        if (target_pos > 0) {
            if (static_cast<int>(out_ids.size()) > target_pos) {
                out_ids.resize(static_cast<size_t>(target_pos));
            } else if (static_cast<int>(out_ids.size()) < target_pos) {
                const size_t base = out_ids.size();
                out_ids.reserve(static_cast<size_t>(target_pos));
                while (static_cast<int>(out_ids.size()) < target_pos) {
                    out_ids.push_back(out_ids[out_ids.size() % base]);
                }
            }
        }
        return true;
    };
    auto build_canonical_tree = [](int N, const int* gt, Tree16Host& tr, const char*& shape_label) {
        tr.clear();
        tr.n = std::clamp(N, 2, 16);
        if (tr.n == 4) shape_label = "2x2";
        else if (tr.n == 6) shape_label = "3x2";
        else if (tr.n == 8) shape_label = "4x2";
        else shape_label = "2arm";
        const int arm1 = std::max(1, (tr.n + 1) / 2);  // primary spine nodes 1..arm1 (depth 1..arm1)
        tr.token_id[0] = gt[0];
        tr.parent[0] = -1;
        for (int i = 1; i <= arm1 && i < tr.n; ++i) {
            tr.token_id[i] = gt[i];
            tr.parent[i] = i - 1;
        }
        for (int i = arm1 + 1; i < tr.n; ++i) {
            tr.token_id[i] = (gt[i - arm1] + 17 + i) % 16384;
            tr.parent[i] = (i == arm1 + 1) ? 0 : (i - 1);
        }
        tr.finalize_hld_dfs(4, 3);
    };
    if (!o.bench_win.empty() || !o.bench_tree_win.empty()) {
        std::vector<int> ids;
        if (!load_bench_prompt(o.bench_win_pos, ids)) {
            std::fprintf(stderr, "--bench-window / --bench-tree-window needs --ids or --prompts\n");
            return 2;
        }
        const int pos0 = static_cast<int>(ids.size());
        std::vector<int> ns = parse_ids(o.bench_win);
        std::vector<int> tns = parse_ids(o.bench_tree_win);
        const int reps = std::max(1, o.reps);
        const bool sampled_mode = (o.temp > 0.0f);
        const char* mode_s = sampled_mode ? "sampled" : "greedy";
        int maxn = 2;
        for (int n : ns) maxn = std::max(maxn, n);
        for (int n : tns) maxn = std::max(maxn, n);
        const int G = std::max(64, (reps + 4) * maxn + 16);
        auto prefill = [&](int& cur) -> bool {
            eng.reset();
            size_t done = 0;
            while (done < ids.size()) {
                const int n = static_cast<int>(std::min<size_t>(o.max_tokens, ids.size() - done));
                const bool last = done + n == ids.size();
                if (!last) eng.hint_next(ids.data() + done + n, static_cast<int>(std::min<size_t>(o.max_tokens, ids.size() - done - n)));
                if (!eng.forward(ids.data() + done, n, last ? 1 : 0, nullptr, err, last ? &cur : nullptr)) return false;
                done += n;
            }
            return true;
        };
        int cur = -1;
        if (!prefill(cur)) { std::fprintf(stderr, "bench prefill: %s\n", err.c_str()); return 1; }
        std::vector<int> g;
        g.reserve(static_cast<size_t>(G));
        g.push_back(cur);
        for (int i = 1; i < G; ++i) {
            int nxt = -1;
            if (!eng.forward(&cur, 1, 1, nullptr, err, &nxt)) { std::fprintf(stderr, "bench forward: %s\n", err.c_str()); return 1; }
            cur = nxt;
            g.push_back(cur);
        }
        if (!ns.empty()) {
            if (!prefill(cur)) return 1;
            const auto t0 = std::chrono::steady_clock::now();
            int nxt = -1;
            for (int i = 0; i < 64; ++i) { if (!eng.forward(&cur, 1, 1, nullptr, err, &nxt)) return 1; cur = nxt; }
            std::printf("bench: plain decode step %.3f ms (pos=%d)\n",
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 64.0, pos0);
        }
        for (int n : ns) {
            if (n < 2 || n > 64 || !eng.window_ok(n)) { std::printf("bench: window N=%d not available\n", n); continue; }
            if (!prefill(cur)) return 1;
            size_t at = 0;
            std::vector<double> samples;
            samples.reserve(static_cast<size_t>(reps));
            int full = 0;
            for (int r = 0; r < reps + 2; ++r) {
                if (at + static_cast<size_t>(n) >= g.size()) break;
                const auto t0 = std::chrono::steady_clock::now();
                if (!eng.spec_launch(g.data() + at, n, err, sampled_mode)) { std::fprintf(stderr, "bench window: %s\n", err.c_str()); return 1; }
                int keep = n;
                if (sampled_mode) {
                    if (!eng.spec_commit_keep(keep, g[at + static_cast<size_t>(n)], err)) { std::fprintf(stderr, "bench commit: %s\n", err.c_str()); return 1; }
                    (void) cudaStreamSynchronize(eng.stream());
                } else {
                    (void) cudaStreamSynchronize(eng.stream());
                    (void) cudaMemcpy(&keep, eng.spec_dev().keep, sizeof(int), cudaMemcpyDeviceToHost);
                }
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                eng.spec_finish(keep);
                at += static_cast<size_t>(std::max(1, keep));
                if (r >= 2) { samples.push_back(ms); full += (keep == n); }
            }
            double mean_ms = 0.0, med_ms = 0.0, iqr_ms = 0.0;
            summarize_samples(samples, mean_ms, med_ms, iqr_ms);
            std::printf("bench: window N=%d: %.3f ms per window over %zu windows (%d fully accepted) pos=%d mode=%s median_ms=%.3f iqr_ms=%.3f\n",
                        n, mean_ms, samples.size(), full, pos0, mode_s, med_ms, iqr_ms);
        }
        for (int n : tns) {
            if (n < 2 || n > 16 || !eng.window_ok(n)) { std::printf("bench: tree_window N=%d not available\n", n); continue; }
            if (!prefill(cur)) return 1;
            size_t at = 0;
            std::vector<double> samples;
            samples.reserve(static_cast<size_t>(reps));
            const char* shape_label = "2arm";
            for (int r = 0; r < reps + 2; ++r) {
                if (at + static_cast<size_t>(n) >= g.size()) break;
                Tree16Host tr;
                build_canonical_tree(n, g.data() + at, tr, shape_label);
                const auto t0 = std::chrono::steady_clock::now();
                if (!eng.spec_launch_tree(tr.token_id, tr.parent, tr.depth, tr.gdn_save, tr.gdn_load, &tr.anc[0][0],
                                          tr.n, err, sampled_mode)) {
                    std::fprintf(stderr, "bench tree_window: %s\n", err.c_str());
                    return 1;
                }
                int keep = 1;
                int win_slots[16] = {};
                if (sampled_mode) {
                    keep = std::max(1, (tr.n + 1) / 2);
                    for (int k = 0; k < keep; ++k) win_slots[k] = k;
                    (void) cudaMemcpyAsync(eng.tree_dev().win_slots, win_slots, sizeof(int) * static_cast<size_t>(keep), cudaMemcpyHostToDevice, eng.stream());
                    (void) cudaMemcpyAsync(eng.keep_dev(), &keep, sizeof(int), cudaMemcpyHostToDevice, eng.stream());
                    (void) cudaMemcpyAsync(eng.tree_dev().bonus_tok, &g[at + static_cast<size_t>(keep)], sizeof(int), cudaMemcpyHostToDevice, eng.stream());
                    if (!eng.spec_commit_tree_dev(err)) { std::fprintf(stderr, "bench tree commit: %s\n", err.c_str()); return 1; }
                    (void) cudaStreamSynchronize(eng.stream());
                } else {
                    (void) cudaStreamSynchronize(eng.stream());
                    (void) cudaMemcpy(&keep, eng.spec_dev().keep, sizeof(int), cudaMemcpyDeviceToHost);
                    (void) cudaMemcpy(win_slots, eng.tree_dev().win_slots, sizeof(int) * static_cast<size_t>(std::clamp(keep, 1, 16)), cudaMemcpyDeviceToHost);
                }
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                eng.spec_finish_tree(win_slots, keep);
                at += static_cast<size_t>(std::max(1, keep));
                if (r >= 2) samples.push_back(ms);
            }
            double mean_ms = 0.0, med_ms = 0.0, iqr_ms = 0.0;
            summarize_samples(samples, mean_ms, med_ms, iqr_ms);
            std::printf("bench: tree_window N=%d shape=%s: %.3f ms per window over %zu windows pos=%d mode=%s median_ms=%.3f iqr_ms=%.3f\n",
                        n, shape_label, mean_ms, samples.size(), pos0, mode_s, med_ms, iqr_ms);
        }
        if (!o.bench_draft) return 0;
    }
    if (o.bench_draft) {
        if (!use_mtp) { std::fprintf(stderr, "--bench-draft requires --mtp\n"); return 2; }
        std::vector<int> ids;
        if (!load_bench_prompt(o.bench_win_pos > 0 ? o.bench_win_pos : 64, ids)) {
            ids.assign({248045, 846, 198, 7734, 264, 16338, 351, 992, 17, 15, 3074, 198, 248046, 198, 248045, 74455, 198});
        }
        const int reps = std::max(1, o.reps);
        const char* vmode = mtp.using_screen() ? "screen" : (mtp.using_adaptive_vocab() ? "adaptive" : "prefix");
        const int vrows = mtp.using_adaptive_vocab() ? mtp.adaptive_vocab_rows() : (o.mtp_vocab > 0 ? o.mtp_vocab : V);
        auto prep_mtp = [&](std::vector<int>& gt) -> bool {
            eng.reset();
            mtp.reset();
            mtp.set_pos_offset(0);
            int cur = -1;
            size_t done = 0;
            while (done < ids.size()) {
                const int n = static_cast<int>(std::min<size_t>(o.max_tokens, ids.size() - done));
                const bool last = done + n == ids.size();
                if (!eng.forward(ids.data() + done, n, last ? 1 : 0, nullptr, err, last ? &cur : nullptr)) return false;
                done += n;
            }
            const int tail_n = std::min<int>(static_cast<int>(ids.size()), 32);
            std::vector<int> shifted(static_cast<size_t>(tail_n));
            const int base_off = static_cast<int>(ids.size()) - tail_n;
            for (int i = 0; i + 1 < tail_n; ++i) shifted[i] = ids[static_cast<size_t>(base_off + i + 1)];
            shifted[static_cast<size_t>(tail_n - 1)] = cur;
            mtp.set_pos_offset(base_off);
            if (!mtp.step(eng.streams_dev(), shifted.data(), tail_n, base_off, nullptr, err)) return false;
            gt.clear();
            gt.push_back(cur);
            for (int i = 1; i < 20; ++i) gt.push_back(ids[static_cast<size_t>(i % ids.size())]);
            return true;
        };
        std::vector<int> gt;
        if (!prep_mtp(gt)) { std::fprintf(stderr, "bench-draft init: %s\n", err.c_str()); return 1; }

        // 1. seed_root
        {
            std::vector<double> samples;
            samples.reserve(static_cast<size_t>(reps));
            DraftTopK root{};
            for (int r = 0; r < reps + 2; ++r) {
                const auto t0 = std::chrono::steady_clock::now();
                if (!mtp.draft_seed_root(1, root, err)) { std::fprintf(stderr, "bench-draft seed_root: %s\n", err.c_str()); return 1; }
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                if (r >= 2) samples.push_back(ms);
            }
            double mean_ms = 0.0, med_ms = 0.0, iqr_ms = 0.0;
            summarize_samples(samples, mean_ms, med_ms, iqr_ms);
            std::printf("bench: draft op=seed_root b=1 n=1 ms=%.3f median_ms=%.3f iqr_ms=%.3f vocab=%d mode=%s\n",
                        mean_ms, med_ms, iqr_ms, vrows, vmode);
        }
        // 2. frontier b=1..4
        for (int b = 1; b <= 4; ++b) {
            std::vector<double> samples;
            samples.reserve(static_cast<size_t>(reps));
            const int par[4] = {0, 0, 0, 0};
            const int dst[4] = {1, 2, 3, 4};
            const int toks[4] = {gt[1], gt[2], gt[3], gt[4]};
            const int depths[4] = {1, 1, 1, 1};
            int anc64[64];
            for (int i = 0; i < 64; ++i) anc64[i] = -1;
            for (int j = 0; j < 4; ++j) { anc64[j * 16 + 0] = 0; anc64[j * 16 + 1] = dst[j]; }
            DraftTopK out[4];
            for (int r = 0; r < reps + 2; ++r) {
                const auto t0 = std::chrono::steady_clock::now();
                if (!mtp.draft_frontier_batch(par, dst, toks, depths, anc64, b, out, err)) {
                    std::fprintf(stderr, "bench-draft frontier b=%d: %s\n", b, err.c_str());
                    return 1;
                }
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                if (r >= 2) samples.push_back(ms);
            }
            double mean_ms = 0.0, med_ms = 0.0, iqr_ms = 0.0;
            summarize_samples(samples, mean_ms, med_ms, iqr_ms);
            std::printf("bench: draft op=frontier b=%d n=%d ms=%.3f median_ms=%.3f iqr_ms=%.3f vocab=%d mode=%s\n",
                        b, b, mean_ms, med_ms, iqr_ms, vrows, vmode);
        }
        // 3. refresh_linear N=2,4,6,8
        for (int n : {2, 4, 6, 8}) {
            if (!eng.window_ok(n)) continue;
            if (!prep_mtp(gt)) return 1;
            std::vector<double> samples;
            samples.reserve(static_cast<size_t>(reps));
            for (int r = 0; r < reps + 2; ++r) {
                if (!eng.spec_launch(gt.data(), n, err, false)) { std::fprintf(stderr, "bench-draft ref_lin launch: %s\n", err.c_str()); return 1; }
                (void) cudaStreamSynchronize(eng.stream());
                int keep = 1, nxt = 0;
                DraftTopK root{};
                const auto t0 = std::chrono::steady_clock::now();
                if (!mtp.refresh_and_sync_linear(eng.spec_dev(), n, keep, nxt, root, err)) {
                    std::fprintf(stderr, "bench-draft refresh_linear N=%d: %s\n", n, err.c_str());
                    return 1;
                }
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                eng.spec_finish(keep);
                if (r >= 2) samples.push_back(ms);
            }
            double mean_ms = 0.0, med_ms = 0.0, iqr_ms = 0.0;
            summarize_samples(samples, mean_ms, med_ms, iqr_ms);
            std::printf("bench: draft op=refresh_linear b=1 n=%d ms=%.3f median_ms=%.3f iqr_ms=%.3f vocab=%d mode=%s\n",
                        n, mean_ms, med_ms, iqr_ms, vrows, vmode);
        }
        // 4. refresh_tree N=4,6,8
        for (int n : {4, 6, 8}) {
            if (!eng.window_ok(n)) continue;
            if (!prep_mtp(gt)) return 1;
            std::vector<double> samples;
            samples.reserve(static_cast<size_t>(reps));
            const char* shape_label = "2arm";
            for (int r = 0; r < reps + 2; ++r) {
                Tree16Host tr;
                build_canonical_tree(n, gt.data(), tr, shape_label);
                if (!eng.spec_launch_tree(tr.token_id, tr.parent, tr.depth, tr.gdn_save, tr.gdn_load, &tr.anc[0][0], tr.n, err, false)) {
                    std::fprintf(stderr, "bench-draft ref_tree launch: %s\n", err.c_str());
                    return 1;
                }
                (void) cudaStreamSynchronize(eng.stream());
                int keep = 1, nxt = 0;
                int win_slots[16] = {};
                DraftTopK root{};
                const auto t0 = std::chrono::steady_clock::now();
                if (!mtp.refresh_and_sync_tree(eng.spec_dev(), eng.tree_dev(), tr.n, keep, win_slots, nxt, root, err)) {
                    std::fprintf(stderr, "bench-draft refresh_tree N=%d: %s\n", n, err.c_str());
                    return 1;
                }
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                eng.spec_finish_tree(win_slots, keep);
                if (r >= 2) samples.push_back(ms);
            }
            double mean_ms = 0.0, med_ms = 0.0, iqr_ms = 0.0;
            summarize_samples(samples, mean_ms, med_ms, iqr_ms);
            std::printf("bench: draft op=refresh_tree b=1 n=%d ms=%.3f median_ms=%.3f iqr_ms=%.3f vocab=%d mode=%s\n",
                        n, mean_ms, med_ms, iqr_ms, vrows, vmode);
        }
        return 0;
    }
    if (o.serve) {
        ServeCfg sc;
        sc.max_ctx = o.max_ctx;
        sc.chunk = o.max_tokens;
        sc.layers = model.cfg.n_layers;
        sc.vocab = V;
        sc.vram_ranks = model.experts_vram / std::max(1, model.cfg.n_layers);   // per layer on average (Mode A: all 256)
        sc.host_ranks = model.experts_host / std::max(1, model.cfg.n_layers);
        sc.tier = model.experts_host ? "B" : "A";
        {   // expected expert bytes the kernels read from pinned host memory per decoded token: top_k experts x layers x (host share) x mean slab
            const double share = model.expert_bytes ? static_cast<double>(model.expert_host_bytes) / static_cast<double>(model.expert_bytes) : 0.0;
            const double mean_slab = model.expert_bytes ? static_cast<double>(model.expert_bytes) / (static_cast<double>(model.cfg.n_layers) * model.cfg.n_exp) : 0.0;
            sc.h2d_mb_per_tok = share * model.cfg.top_k * model.cfg.n_layers * mean_slab / 1048576.0;
            char xb[200];
            std::snprintf(xb, sizeof xb, " vram_experts=%d host_experts=%d embed_host=%d embed_disk=%d", model.experts_vram, model.experts_host, model.h_embed ? 1 : 0, model.embed_disk.active() ? 1 : 0);
            sc.extra_info = xb;
        }
        if (!o.eos_csv.empty()) sc.eos = parse_ids(o.eos_csv);
        sc.model_base = o.model;
        const size_t sl = sc.model_base.find_last_of("/\\");
        if (sl != std::string::npos) sc.model_base = sc.model_base.substr(sl + 1);
        for (char& ch : sc.model_base) if (ch == ' ') ch = '_';
        if (use_mtp) {
            sc.mtp = &mtp;
            sc.mtp_vocab_file = mtp_vocab_file;
            sc.lookup.min_match = o.lookup;
            sc.lookup.digit0 = o.num_digit0;
            sc.lookup.cons_single = o.lookup_cons;
            sc.dynamic_mtp = dcfg;
        }
        sc.slots = eng.slots();
        // STRATA_PREFILL_YIELD_TOKENS / --prefill-yield-tokens (opt-in; off = the passes read cfg.chunk tokens, as before)
        sc.prefill_yield_tokens = strata::program::prefill_yield::tokens_setting(o.prefill_yield_tokens, std::getenv("STRATA_PREFILL_YIELD_TOKENS"), std::getenv("STRATA_Q4_ARCH"));
        sc.prefill_yield_exact = strata::program::prefill_yield::exact_setting(std::getenv("STRATA_PREFILL_YIELD_TOKENS_EXACT"));
        if (sc.prefill_yield_tokens > 0 && sc.slots > 1)
            std::fprintf(stderr, "strata-q4-lite: prefill yield: a prompt pass beside decoding slots reads %d tokens (of %d)%s\n",
                         strata::program::prefill_yield::q4_pass_tokens(sc.chunk, sc.prefill_yield_tokens, sc.prefill_yield_exact, true), sc.chunk,
                         sc.prefill_yield_exact ? " (exact: whole chunks)" : "");
        sc.n_embd = model.cfg.D;
        if (vision_on && eng.mm_enabled()) sc.vision = &vision;
        sc.seal_on_ready = true;
        sc.vision_status_fn = [&](bool& loaded, uint64_t& bytes) {
            if (!vision_on) { loaded = false; bytes = 0; return; }
            const auto st = vision.status();
            loaded = st.loaded;
            bytes = st.device_bytes + st.host_bytes;
        };
        emit_load_progress("ready", load_total);
        // After an "ERR ..." line the serve loop returns 1, but the reader thread of LineInput is still blocked in getline(std::cin) on the Control's open pipe and holds the stdin lock; the libc exit() that
        // follows a return from main takes that lock and never returns (glibc: the process sits in futex_wait for ever, GPU idle, no exit code).  Leave at once instead; the OS frees the card.
        const int serve_rc = sc.slots > 1 ? q4_serve_batch(eng, sc) : q4_serve(eng, sc);   // --parallel N: continuous batching (q4_serve_batch.hpp)
        save_mtp_vocab_if_set();
        if (serve_rc != 0) {
            std::fflush(stdout);
            std::fflush(stderr);
            if (serve_detail::g_out) std::fflush(serve_detail::g_out);
            std::_Exit(serve_rc);
        }
        return serve_rc;
    }
    if (o.par_test && !o.prompts.empty()) {   // --parallel P --par-test --prompts FILE --gen N: lone runs against the batch slots
        std::vector<std::vector<int>> pl;
        std::ifstream pf(o.prompts);
        std::string ln;
        while (std::getline(pf, ln)) { std::vector<int> v = parse_ids(ln); if (!v.empty()) pl.push_back(std::move(v)); }
        return par_selftest(eng, pl, o.gen, o.max_tokens);
    }
    if (!o.ids_csv.empty() || !o.prompts.empty()) {
        std::vector<std::vector<int>> plist;
        if (!o.ids_csv.empty()) plist.push_back(parse_ids(o.ids_csv));
        if (!o.prompts.empty()) {
            std::ifstream pf(o.prompts);
            if (!pf) { std::fprintf(stderr, "cannot read %s\n", o.prompts.c_str()); return 1; }
            std::string line;
            while (std::getline(pf, line)) {
                std::vector<int> v = parse_ids(line);
                if (!v.empty()) plist.push_back(std::move(v));
            }
        }
        if (global_pool().active()) global_pool().seal();
        int n_same = 0, n_run = 0;
        double sum_plain_ms = 0, sum_spec_ms = 0;
        long plain_toks = 0, spec_toks = 0;
        SpecStats tot;
        for (size_t pi = 0; pi < plist.size(); ++pi) {
            const std::vector<int>& ids = plist[pi];
            std::vector<int> out, sout;
            // plain greedy (device argmax, CUDA-graph decode)
            eng.reset();
            auto t0 = std::chrono::steady_clock::now();
            int cur = -1;
            size_t done = 0;
            while (done < ids.size()) {
                const int n = static_cast<int>(std::min<size_t>(o.max_tokens, ids.size() - done));
                const bool last = done + n == ids.size();
                if (!last) eng.hint_next(ids.data() + done + n, static_cast<int>(std::min<size_t>(o.max_tokens, ids.size() - done - n)));
                if (!eng.forward(ids.data() + done, n, last ? 1 : 0, nullptr, err, last ? &cur : nullptr)) { std::fprintf(stderr, "forward: %s\n", err.c_str()); return 1; }
                done += n;
            }
            const double pf = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (eo.profile) eng.profile_report(true);
            auto t1 = std::chrono::steady_clock::now();
            for (int g = 0; g < o.gen; ++g) {
                out.push_back(cur);
                int nxt = -1;   // not &cur: forward() reads ids[] after it has written argmax_out
                if (g + 1 < o.gen && !eng.forward(&cur, 1, 1, nullptr, err, &nxt)) { std::fprintf(stderr, "forward: %s\n", err.c_str()); return 1; }
                cur = nxt;
            }
            const double dg = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
            std::printf("prompt %zu (%zu tokens): prefill %.2f s; plain decode %d tokens %.2f s (%.2f tok/s)\n", pi, ids.size(), pf, o.gen, dg, (o.gen - 1) / std::max(1e-9, dg));
            if (plist.size() == 1 && !use_mtp) {
                std::printf("ids:");
                for (int t : out) std::printf(" %d", t);
                std::printf("\n");
                if (eo.profile) std::printf("decode profile:\n%s", eng.profile_report(true).c_str());
            }
            if (!use_mtp) continue;
            SpecStats st;
            if (eo.profile) eng.profile_report(true);
            auto t2 = std::chrono::steady_clock::now();
            {
                SpecSampling sp;
                sp.temperature = o.temp; sp.top_p = o.top_p; sp.top_k = o.top_k; sp.seed = o.seed;
                LookupCfg lk;
                lk.min_match = o.lookup; lk.digit0 = o.num_digit0; lk.cons_single = o.lookup_cons;
                if (!spec_generate_dynamic(eng, mtp, ids.data(), static_cast<int>(ids.size()), o.gen, dcfg, lk, sp, sout, st, err, o.spec_host)) {
                    std::fprintf(stderr, "spec dynamic: %s\n", err.c_str());
                    return 1;
                }
            }
            const double sp = std::chrono::duration<double>(std::chrono::steady_clock::now() - t2).count() - st.total_ms / 1000.0;
            size_t first_diff = 0;
            while (first_diff < out.size() && first_diff < sout.size() && out[first_diff] == sout[first_diff]) ++first_diff;
            if (eo.profile) std::printf("MTP profile:\n%s", mtp.profile_report(true).c_str());
            if (eo.profile) std::printf("spec profile (prefill chunks + verify windows):\n%s", eng.profile_report(true).c_str());
            const bool same = out == sout;
            const int show_k = st.K > 0 ? st.K : dcfg.max_n;
            tot.K = std::max(tot.K, show_k);
            std::printf("  spec K=%d: %ld tokens, %ld rounds (%.2f tok/round), decode %.2f s (%.2f tok/s; verify %.1f ms/round, mtp %.1f ms/round, launch %.1f ms/round), prefill+mtp %.2f s -> %s",
                        show_k, st.emitted, st.rounds, st.rounds ? (st.emitted - 1.0) / st.rounds : 0.0, st.total_ms / 1000.0, (st.emitted - 1) / std::max(1e-9, st.total_ms / 1000.0),
                        st.rounds ? st.verify_ms / st.rounds : 0.0, st.rounds ? st.mtp_ms / st.rounds : 0.0, st.rounds ? st.launch_ms / st.rounds : 0.0, sp, same ? "IDENTICAL" : "DIFFERENT");
            if (!same) std::printf(" (first difference at token %zu: plain %d, spec %d)", first_diff, first_diff < out.size() ? out[first_diff] : -1, first_diff < sout.size() ? sout[first_diff] : -1);
            std::printf("\n  acceptance per step:");
            for (int j = 0; j < show_k && (j < 4 || st.tried[j] > 0); ++j) std::printf(" step%d %.3f (%ld/%ld)", j + 1, st.tried[j] ? double(st.accepted[j]) / st.tried[j] : 0.0, st.accepted[j], st.tried[j]);
            std::printf("\n  dynamic: avg_n=%.2f max_n=%d tree_rounds=%ld branches=%ld plain_fb=%ld batches=%ld rows=%ld pruned=%ld em_tier=%d\n",
                        st.rounds ? double(st.width_sum) / st.rounds : 0.0, st.max_n_seen, st.tree_rounds,
                        st.branch_taken_rounds, st.plain_fallback_rounds, st.mtp_batch_calls, st.mtp_rows_drafted,
                        st.pruned_nodes, st.expert_model_tier);
            if (plist.size() == 1) {
                std::printf("ids:");
                for (int t : sout) std::printf(" %d", t);
                std::printf("\n");
            }
            ++n_run;
            n_same += same;
            sum_plain_ms += dg * 1000.0;
            plain_toks += o.gen - 1;
            sum_spec_ms += st.total_ms;
            spec_toks += st.emitted - 1;
            for (int j = 0; j < 16; ++j) { tot.accepted[j] += st.accepted[j]; tot.tried[j] += st.tried[j]; }
            tot.rounds += st.rounds;
            tot.emitted += st.emitted - 1;
            std::fflush(stdout);
        }
        if (use_mtp) {
            const int show_k = tot.K > 0 ? tot.K : dcfg.max_n;
            std::printf("SUMMARY: %d / %d prompts identical; plain %.2f tok/s, spec K=%d %.2f tok/s (x%.2f); %.2f tokens/round; acceptance per step:", n_same, n_run, plain_toks / std::max(1e-9, sum_plain_ms / 1000.0),
                        show_k, spec_toks / std::max(1e-9, sum_spec_ms / 1000.0), (spec_toks / std::max(1e-9, sum_spec_ms)) / (plain_toks / std::max(1e-9, sum_plain_ms)),
                        tot.rounds ? double(tot.emitted) / tot.rounds : 0.0);
            for (int j = 0; j < show_k; ++j) std::printf(" step%d %.3f", j + 1, tot.tried[j] ? double(tot.accepted[j]) / tot.tried[j] : 0.0);
            std::printf("\n");
        }
        if (global_pool().active()) global_pool().unseal();
        save_mtp_vocab_if_set();
        return n_same == n_run ? 0 : 3;
    }

    if (!o.jobs.empty()) {
        std::ifstream jf(o.jobs);
        if (!jf) { std::fprintf(stderr, "cannot read %s\n", o.jobs.c_str()); return 1; }
        if (eng.slots() > 1) {   // --jobs with --parallel N: the same teacher-forced golden through the batch slots (N probes at a time: each probe's continuation is fed one token per batched decode step)
            struct JobB { std::string id; std::vector<int> ids; int co = 0, rows = 160; };
            std::vector<JobB> all;
            std::string ln;
            while (std::getline(jf, ln)) {
                if (ln.find_first_not_of(" \t\r\n") == std::string::npos) continue;
                strata::ling32::json::JVal j = strata::ling32::json::json_parse(ln);
                JobB jb;
                jb.id = j.at("id").str();
                for (const auto& v : j.at("full_ids").a) jb.ids.push_back(static_cast<int>(v.i()));
                jb.co = static_cast<int>(j.at("cont_offset").i());
                jb.rows = j.get("rows") ? static_cast<int>(j.at("rows").i()) : 160;
                if (jb.co + jb.rows > static_cast<int>(jb.ids.size()) - 1) { std::fprintf(stderr, "job %s: bad cont_offset / rows\n", jb.id.c_str()); return 1; }
                all.push_back(std::move(jb));
            }
            const int K = std::min(o.top, V), S = eng.slots();
            int n_jobs = 0;
            for (size_t g0 = 0; g0 < all.size(); g0 += S) {
                const size_t g1 = std::min(all.size(), g0 + static_cast<size_t>(S));
                const int G = static_cast<int>(g1 - g0);
                std::vector<std::vector<int32_t>> tid(G);
                std::vector<std::vector<float>> tlg(G), tlse(G);
                std::vector<char> nan(G, 0);
                int maxrows = 0;
                for (int i = 0; i < G; ++i) {
                    const JobB& jb = all[g0 + i];
                    tid[i].resize(static_cast<size_t>(jb.rows) * K);
                    tlg[i].resize(static_cast<size_t>(jb.rows) * K);
                    tlse[i].resize(jb.rows);
                    maxrows = std::max(maxrows, jb.rows);
                    eng.select_slot(i);
                    eng.reset();
                    for (int a = 0; a < jb.co;) {   // the prompt: ordinary prefill chunks
                        const int n = std::min(o.max_tokens, jb.co - a);
                        if (a + n < jb.co) eng.hint_next(jb.ids.data() + a + n, std::min(o.max_tokens, jb.co - (a + n)));
                        if (!eng.forward(jb.ids.data() + a, n, 0, nullptr, err)) { std::fprintf(stderr, "forward: %s\n", err.c_str()); return 1; }
                        a += n;
                    }
                }
                eng.select_slot(0);
                std::vector<int> slots_v, toks_v;
                std::vector<float> lgb;
                for (int r = 0; r < maxrows; ++r) {
                    slots_v.clear();
                    toks_v.clear();
                    for (int i = 0; i < G; ++i) if (r < all[g0 + i].rows) { slots_v.push_back(i); toks_v.push_back(all[g0 + i].ids[all[g0 + i].co + r]); }
                    if (!eng.forward_batch(slots_v.data(), toks_v.data(), static_cast<int>(slots_v.size()), &lgb, err)) { std::fprintf(stderr, "forward_batch: %s\n", err.c_str()); return 1; }
                    for (size_t q = 0; q < slots_v.size(); ++q) {
                        const int i = slots_v[q];
                        const float* l = lgb.data() + q * static_cast<size_t>(V);
                        for (int x = 0; x < V && !nan[i]; ++x) if (!std::isfinite(l[x])) nan[i] = 1;
                        topk_row(l, V, K, tid[i].data() + static_cast<size_t>(r) * K, tlg[i].data() + static_cast<size_t>(r) * K, tlse[i][r]);
                    }
                }
                for (int i = 0; i < G; ++i) {
                    const JobB& jb = all[g0 + i];
                    if (!o.out.empty()) {
                        const std::string base = o.out + "/" + jb.id;
                        std::ofstream b(base + ".tf.bin", std::ios::binary);
                        const int32_t hdr[2] = {jb.rows, K};
                        b.write(reinterpret_cast<const char*>(hdr), sizeof hdr);
                        b.write(reinterpret_cast<const char*>(tid[i].data()), tid[i].size() * 4);
                        b.write(reinterpret_cast<const char*>(tlg[i].data()), tlg[i].size() * 4);
                        b.write(reinterpret_cast<const char*>(tlse[i].data()), tlse[i].size() * 4);
                        std::ofstream gj(base + ".gen.json");
                        gj << "{\"nan\": " << (nan[i] ? "true" : "false") << "}\n";
                    }
                    ++n_jobs;
                }
                std::printf("jobs %zu..%zu done through %d batch slots\n", g0, g1 - 1, S);
                std::fflush(stdout);
            }
            std::printf("%d jobs done (batched)\n", n_jobs);
            return 0;
        }
        std::string line;
        int n_jobs = 0;
        while (std::getline(jf, line)) {
            if (line.find_first_not_of(" \t\r\n") == std::string::npos) continue;
            strata::ling32::json::JVal j = strata::ling32::json::json_parse(line);
            const std::string id = j.at("id").str();
            std::vector<int> ids;
            for (const auto& v : j.at("full_ids").a) ids.push_back(static_cast<int>(v.i()));
            const int co = static_cast<int>(j.at("cont_offset").i());
            const int rows = j.get("rows") ? static_cast<int>(j.at("rows").i()) : 160;
            const int P = static_cast<int>(ids.size());
            if (co + rows > P - 1 || rows > eo.max_tokens) { std::fprintf(stderr, "job %s: bad cont_offset / rows\n", id.c_str()); return 1; }
            const auto t0 = std::chrono::steady_clock::now();
            double fwd_ms = 0;   // engine time of the prefill chunks (without the host top-k of the logits)
            eng.reset();
            const int K = std::min(o.top, V);
            std::vector<int32_t> top_ids(static_cast<size_t>(rows) * K);
            std::vector<float> top_lg(static_cast<size_t>(rows) * K), lse(rows);
            std::vector<float> lg;
            bool nan = false;
            int a = 0;
            while (a < P - 1) {
                const int n = std::min(o.max_tokens, P - 1 - a);
                const int b = a + n;
                // rows needed inside [a, b): positions co .. co+rows-1
                const int lo_p = std::max(a, co), hi_p = std::min(b, co + rows);
                const int nl = hi_p > lo_p ? hi_p - lo_p : 0;
                if (nl && hi_p != b) { std::fprintf(stderr, "job %s: internal chunking error\n", id.c_str()); return 1; }
                if (b < P - 1) eng.hint_next(ids.data() + b, std::min(o.max_tokens, P - 1 - b));
                if (!eng.forward(ids.data() + a, n, nl, nl ? &lg : nullptr, err)) { std::fprintf(stderr, "forward: %s\n", err.c_str()); return 1; }
                fwd_ms += eng.last_forward_ms;
                for (int r = 0; r < nl; ++r) {
                    const int row = lo_p - co + r;
                    const float* l = lg.data() + static_cast<size_t>(r) * V;
                    for (int i = 0; i < V && !nan; ++i) if (!std::isfinite(l[i])) nan = true;
                    topk_row(l, V, K, top_ids.data() + static_cast<size_t>(row) * K, top_lg.data() + static_cast<size_t>(row) * K, lse[row]);
                }
                a = b;
            }
            // the last position alone (R39 streams)
            if (!eng.forward(ids.data() + (P - 1), 1, 0, nullptr, err)) { std::fprintf(stderr, "forward: %s\n", err.c_str()); return 1; }
            std::vector<float> r39;
            eng.last_streams(r39, 1, err);
            if (!o.out.empty()) {
                const std::string base = o.out + "/" + id;
                std::ofstream b(base + ".tf.bin", std::ios::binary);
                const int32_t hdr[2] = {rows, K};
                b.write(reinterpret_cast<const char*>(hdr), sizeof hdr);
                b.write(reinterpret_cast<const char*>(top_ids.data()), top_ids.size() * 4);
                b.write(reinterpret_cast<const char*>(top_lg.data()), top_lg.size() * 4);
                b.write(reinterpret_cast<const char*>(lse.data()), lse.size() * 4);
                write_f32(base + ".R39.f32", r39);
                std::ofstream g(base + ".gen.json");
                g << "{\"nan\": " << (nan ? "true" : "false") << "}\n";
            }
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::printf("job %s: %d tokens, %.1f s (%.0f tok/s), engine %.2f s (%.0f tok/s)%s\n", id.c_str(), P, s, P / std::max(1e-9, s), fwd_ms * 1e-3, P / std::max(1e-9, fwd_ms * 1e-3), nan ? " NAN" : "");
            if (eo.profile) std::printf("profile (ms per forward call, %d-token chunks):\n%s", eo.max_tokens, eng.profile_report(true).c_str());
            std::fflush(stdout);
            ++n_jobs;
        }
        std::printf("%d jobs done\n", n_jobs);
        return 0;
    }
    std::fprintf(stderr, "nothing to do: give --ids or --jobs\n");
    return 2;
}
