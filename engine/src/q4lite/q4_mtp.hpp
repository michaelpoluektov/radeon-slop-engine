// src/q4lite/q4_mtp.hpp - the MTP drafter of Qwen4-35B-A3B (Qwen4-35B-A3B-MTP.strata: ONE hybrid full-attention layer) and greedy speculative decoding on top of Q4Engine.
//
// The chain (owner's qwen4_engine.py mtp_forward / 02b_cotrain_mtp.py forward_mtp_step), for a pair (R = the 4 residual streams of the target AFTER layer 39 at position p,
// token t = the token at position p + 1), all weights plain (BF16 widened to fp32, NOT in the FWHT-128 domain; only the routed experts follow Ling's FWHT-128 convention):
//   en  = RMSNorm(embed[t]; 1 + pre_fc_norm_embedding)                   (2048)
//   e2  = fc_embedding @ en                                              (2048)
//   hn  = RMSNorm over the FLAT 8192 of R (1 + pre_fc_norm_hidden)       (one group, not 4)
//   h2  = fc_hidden @ hn_c for each of the 4 streams c                   (4 x 2048)
//   Rm  = h2 + e2 (broadcast over the 4 streams)
//   Rm += attention(attn_hc read(Rm))   (own KV cache, rope position p; the target's QSA layer without MTP-specific changes)
//   Rm += MoE(mlp_hc read(Rm))          (own router / 256 experts (7,3) x208 + (3,3) x48 / shared expert)
//   logits = lm_head(final hyper_connection_mixer(Rm))                    -> the token at p + 2 (lm_head and embedding are the target's)
// Step 2 feeds (Rm, the drafted token, p + 1) in again.
#pragma once

#include "q4_draft.hpp"
#include "q4_engine.hpp"
#include "q4_spec_policy.hpp"
#include "q4/harness_proto.hpp"
#include "strata/q4lite/q4_file.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <random>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

namespace strata::spec { class SuffixDrafter; }

namespace strata::q4lite {
namespace gpu { struct SpecGpuSamplerWs; }

struct SpecStats {
    int K = 0;
    long rounds = 0;
    long emitted = 0;                 // tokens produced (including the first one)
    long accepted[16] = {};           // accepted[j]: rounds in which draft depth j + 1 was accepted (all earlier ones too)
    long tried[16] = {};              // tried[j]: rounds in which draft depth j + 1 was compared (all earlier ones accepted)
    double verify_ms = 0, mtp_ms = 0, total_ms = 0, launch_ms = 0;   // graph mode: GPU time of the window + commit graphs (incl. the PLE gather idle), of the drafter graphs, host time of spec_launch
    // host draft sources (--lookup, LookupCfg): windows whose drafts did not come from the MTP chain
    long tokens = 0;                  // tokens kept over all rounds (accepted drafts + the target's own token of each round)
    long width_sum = 0;               // sum of the verify window widths N
    long ext_rounds = 0, ext_drafted = 0, ext_accepted = 0;   // rounds with an external window, its draft tokens, those accepted ("forced" tokens)
    long src_rounds[4] = {0, 0, 0, 0}, src_drafted[4] = {0, 0, 0, 0}, src_accepted[4] = {0, 0, 0, 0};   // per source: 0 = MTP chain, 1 = suffix lookup, 2 = numeric progression, 3 = grammar
    // Dynamic cost-benefit MTP & branching tree telemetry (--mtp-tree / --mtp-max-n)
    long tree_rounds = 0;             // rounds verified with a branching tree (N >= 2 && !is_linear)
    long branch_taken_rounds = 0;     // tree rounds where a non-primary sibling arm (sib_rank > 0) was accepted
    long plain_fallback_rounds = 0;   // dynamic rounds that fell back to graphed B=1 decode (N == 1)
    long mtp_batch_calls = 0;         // batched MTP(b) frontier calls across all dynamic rounds
    long mtp_rows_drafted = 0;        // total frontier rows evaluated by batched MTP(b)
    long pruned_nodes = 0;            // post-draft nodes pruned by finalize_and_prune()
    int max_n_seen = 0;               // widest verified window/tree N observed
    int expert_model_tier = 0;        // active ExpertModelTier enum value
};

struct DynamicMtpCfg {
    bool allow_branching = false;     // --mtp-tree / --no-mtp-tree: allow k-ary tree splits (opt-in)
    int max_n = 16;                   // --mtp-max-n N (2..16)
    std::string expert_model_mode = "auto";  // --mtp-expert-model auto|tierc|tierb|tiera|uniform
    bool direct_ple = false;          // true when PLE runs in PleIo::Direct mode (P4 prefetch active)
};

class Q4Mtp {
public:
    Q4Mtp();
    ~Q4Mtp();
    Q4Mtp(const Q4Mtp&) = delete;
    Q4Mtp& operator=(const Q4Mtp&) = delete;

    // reads MTP.strata (BF16 trunk widened to fp32, the 256 routed experts as one block) onto the current device
    bool load(const Q4File& f, int device, std::string& err);
    // scratch for up to eo.max_tokens rows, the KV cache of eo.max_ctx positions; uses the target's embedding and lm_head and its stream.
    // When `shared_transient` is non-null and large enough, transient activations & attn scratch alias Q4Engine's union slab.
    bool init(const GpuModel& target, const EngineOptions& eo, cudaStream_t stream, std::string& err,
              void* shared_transient = nullptr, size_t shared_transient_bytes = 0,
              bool defer_emb_dev = false);
    void destroy();
    void reset();                       // empty KV cache (the next call starts at position 0)

    // n rows of (R, token): d_R [n][hc*D] device (target streams after the last layer, or the previous step's last_stream()); toks[i] = the token at position
    // pos0 + i + 1; row i sits at position pos0 + i.  Writes the KV of those positions.  When next_tok != nullptr the head runs on the LAST row and *next_tok is
    // its greedy token (blocking).  The streams of the rows stay available in last_streams() until the next call.
    bool step(const float* d_R, const int* toks, int n, int pos0, int* next_tok, std::string& err);
    const float* streams() const;       // device [n][hc*D] of the last call (the drafter's own residual streams)
    const float* last_stream() const;   // the last row of streams(): the input of the next draft step

    bool load_screen(const Q4File& target, std::string& err);   // draft over the token ids of the target file's Section 2 screen head (S4_K)
    bool using_screen() const;                                  // true when Section 2 S4_K screen head is active
    // Adaptive draft vocabulary (default: in-place GPU-maintained Q4_G64 shadow in StaticPool::Weights, -48% draft-head BW;
    // set STRATA_HALO_Q4_MTP_HEAD_Q4=0 for 0 MiB indexed S8_K/S8_K_T16 direct reads on tgt->head; 0 graph recaptures).
    // Must be called after init(..., defer_emb_dev=true) and before global_pool().seal().
    bool init_adaptive_vocab(int active_slots, const std::string& vocab_file, std::string& err);
    bool using_adaptive_vocab() const;
    bool using_q4_adaptive_head() const;
    int adaptive_vocab_rows() const;
    int trunk_bits() const;             // active MTP trunk precision: 4 (Q4_G64 default), 8 (Q8_G64), 16 (BF16), 32 (FP32)
    const int32_t* adaptive_vocab_ids_dev() const;
    void observe_vocab_tokens(const int* ids, int n);
    bool is_vocab_token_active(int id) const;
    bool warm_seed_vocab(const int* ids, int n, int extra_tok, int max_evict, std::string& err);
    bool refresh_vocab_idle(int max_evict, std::string& err);
    bool save_vocab_file(const std::string& path, std::string& err) const;
    bool maybe_save_vocab_file(const std::string& path, bool on_exit, std::string& err) const;
    void on_slot_reset();
    bool last_graph_was_cold() const;
    void set_head_rows(int n);          // draft over the first n token ids only (0 = all): cheaper lm_head, the target still verifies every token
    void set_pos_offset(int off);       // logical -> MTP KV offset for bounded prompt-tail catch-up (keeps MTP KV cells contiguous at 0..)
    int pos_offset() const;
    int max_ctx() const;
    int stream_width() const;           // hc * D (floats per residual-stream row)
    gpu::SpecGpuSamplerWs* spec_gpu_ws() const;   // pre-allocated StaticPool::Scratch workspace for on-GPU sampled rejection (null before init)

    // Pre-seal initialization of ExpertCostModel slab in StaticPool::HostControl (zero untracked_allocs).
    bool init_expert_model(const Q4File* target_file, EmbedDiskStore* embed_disk, const uint8_t* h_embed,
                           const std::string& mode, std::string& err);
    ExpertCostModel& expert_model();
    const ExpertCostModel& expert_model() const;
    bool expert_model_want_ridx() const;
    bool expert_model_uniform() const;
    const std::string& expert_model_mode() const;

    // Dynamic batched tree drafting (b = 1..4) and winning-path refresh (linear & tree).
    bool draft_seed_root(int pn, DraftTopK& root_out, std::string& err);
    bool draft_frontier_batch(const int parent_slots[4], const int dst_slots[4], const int toks[4],
                              const int mtp_depths[4], const int anc64[64], int b, DraftTopK out[4], std::string& err);
    bool refresh_and_sync_linear(const Q4Engine::SpecDev& sd, int N, int& keep_out, int& next_tok_out,
                                 DraftTopK& next_root_out, std::string& err);
    // Overlaps target `eng.spec_commit_dev()` (on eng.stream()) concurrently with linear MTP refresh
    // (on Q4Mtp's dedicated KFD hardware AQL queue when STRATA_HALO_Q4_OVERLAP_COMMIT_MTP=1), using hardware
    // event fork/join and zero post-seal allocations; falls back cleanly to sequential execution when disabled.
    bool overlap_commit_enabled() const;
    bool commit_and_refresh_linear(Q4Engine& eng, int N, int& keep_out, int& next_tok_out,
                                   DraftTopK& next_root_out, std::string& err);
    bool refresh_and_sync_tree(const Q4Engine::SpecDev& sd, const Q4Engine::TreeDev& td, int N, int& keep_out,
                               int win_slots_out[16], int& next_tok_out, DraftTopK& next_root_out, std::string& err);
    // Graphed single-token MTP step + root top-4 seed for N=1 fallback (reads d_tok_in on device; 1 graph launch + 1 sync).
    bool step_single_and_seed_dev(const float* d_R, const int* d_tok_in, int pos0,
                                  int& next_tok_out, DraftTopK& next_root_out, std::string& err);
    // Capture-only pre-capture of hot MTP frontier & refresh graphs under KFD (zero GPU execution, zero KV mutation).
    bool precapture_graphs(const Q4Engine::SpecDev& sd, const int* ns, int count, bool include_tree_batch, std::string& err,
                           const Q4Engine::TreeDev* td = nullptr);
    // Built-in MTP drafting micro-benchmark (seed_root, frontier b=1..4, refresh_linear N=2,4,6,8, refresh_tree N=4,6,8).
    bool bench_draft(Q4Engine& eng, int reps, std::string& report_out, std::string& err);

    uint64_t bytes() const;             // device bytes held (weights, experts, scratch, KV)
    std::string report() const;
    bool profile = false;               // --profile: sync between the sections of step() and keep per-section times
    std::string profile_report(bool reset = true);

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

// Speculative sampling parameters (lossless rejection sampling; temperature <= 0 and no penalties gives greedy).
struct SpecSampling {
    float temperature = 0.0f, top_p = 1.0f, min_p = 0.0f;
    int top_k = 64;
    uint64_t seed = 0;
    float pen_repeat = 1.0f, pen_freq = 0.0f, pen_present = 0.0f;
    int pen_last_n = 64, pen_from = -1;
    // Phase-dependent temperature switching (post_temp < 0 disables).
    float post_temp = -1.0f;
    int think_start_id = -1;
    int think_end_id = -1;
    int in_think = 0;
    bool has_penalty() const { return pen_repeat != 1.0f || pen_freq != 0.0f || pen_present != 0.0f; }
};

// Host-side lossless rejection sampling of point-mass greedy drafts win[1..N-1] against N x V window logits win_lg.
void spec_accept_sampled_host(const float* win_lg, int N, int V, const int* win, const SpecSampling& sp,
                              const std::vector<int>& seq, std::mt19937_64& rng,
                              std::vector<float>& copy, std::vector<int>& scratch, std::vector<int>& hist,
                              int& keep_out, int& next_tok_out);


// Dynamic cost-benefit speculative decoder (CLI loops and --serve).  One per engine + drafter.
// Non-allocating callable views for SpecDecoder::decode() hot callbacks (zero std::function heap spills).
struct EmitRef {
    bool (*fn)(void*, int) = nullptr;
    void* ctx = nullptr;
    EmitRef() noexcept = default;
    EmitRef(std::nullptr_t) noexcept {}
    EmitRef(const std::function<bool(int)>& f) noexcept
        : fn(f ? +[](void* p, int t) -> bool { return (*static_cast<const std::function<bool(int)>*>(p))(t); } : nullptr),
          ctx(const_cast<void*>(static_cast<const void*>(std::addressof(f)))) {}
    template <class F, std::enable_if_t<!std::is_same_v<std::decay_t<F>, EmitRef> &&
                                        !std::is_same_v<std::decay_t<F>, std::function<bool(int)>> &&
                                        !std::is_same_v<std::decay_t<F>, std::nullptr_t>, int> = 0>
    EmitRef(F&& f) noexcept
        : fn([](void* p, int t) -> bool { return (*static_cast<std::remove_reference_t<F>*>(p))(t); }),
          ctx(const_cast<void*>(static_cast<const void*>(std::addressof(f)))) {}
    explicit operator bool() const noexcept { return fn != nullptr; }
    bool operator()(int tok) const { return fn(ctx, tok); }
};

struct CancelRef {
    bool (*fn)(void*) = nullptr;
    void* ctx = nullptr;
    CancelRef() noexcept = default;
    CancelRef(std::nullptr_t) noexcept {}
    CancelRef(const std::function<bool()>& f) noexcept
        : fn(f ? +[](void* p) -> bool { return (*static_cast<const std::function<bool()>*>(p))(); } : nullptr),
          ctx(const_cast<void*>(static_cast<const void*>(std::addressof(f)))) {}
    template <class F, std::enable_if_t<!std::is_same_v<std::decay_t<F>, CancelRef> &&
                                        !std::is_same_v<std::decay_t<F>, std::function<bool()>> &&
                                        !std::is_same_v<std::decay_t<F>, std::nullptr_t>, int> = 0>
    CancelRef(F&& f) noexcept
        : fn([](void* p) -> bool { return (*static_cast<std::remove_reference_t<F>*>(p))(); }),
          ctx(const_cast<void*>(static_cast<const void*>(std::addressof(f)))) {}
    explicit operator bool() const noexcept { return fn != nullptr; }
    bool operator()() const { return fn(ctx); }
};

class SpecDecoder {
public:
    enum class DecodeEnd { Done, Stopped, Cancel, NeedPlain };
    SpecDecoder(Q4Engine& e, Q4Mtp& m);
    ~SpecDecoder();
    bool force_host = false;               // the host-accept cycle even for greedy requests (tests)
    void reset();                          // the engine was reset: the drafter starts empty
    void on_slot_reset();                  // hard slot reset: resets MTP KV, calibrator/lambda priors, and adaptive slot state
    void reseed_suffix(const int* ids, int n);  // rebuilds HostDrafter suffix history & observes vocab tokens after snapshot restore / SUFFIX_SEED
    void resume_at(int start);             // a request resumes at position `start` of the resident state: keeps the drafter when it covers exactly that, else resets it
    bool chunk(const int* ids, int n, int done, int next_tok, std::string& err);
    bool start(const int* ids, int n, int done, int first_tok, std::string& err);
    bool decode(std::vector<int>& seq, int& made, int limit, const SpecSampling& sp, std::mt19937_64& rng, EmitRef emit,
                CancelRef cancelled, SpecStats* st, DecodeEnd& end, std::string& err);
    int drafter_pos() const { return mtp_pos_; }
    // host draft sources (q4_draft.hpp): default lookup=4 with --mtp (`--lookup 0` disables), `--num-draft`.
    void set_lookup(const LookupCfg& cfg, size_t capacity);
    const LookupCfg& lookup() const { return lk_; }
    void set_dynamic(const DynamicMtpCfg& cfg);
    const DynamicMtpCfg& dynamic_cfg() const { return dcfg_; }
    void set_stop_tokens(const int* ids, int n);  // stops drafting children past any stop/EOS token (prevents post-EOS GDN/KV over-commit)
private:
    struct Scratch;
    Q4Engine& eng_;
    Q4Mtp& mtp_;
    int mtp_pos_ = 0;
    LookupCfg lk_;
    DynamicMtpCfg dcfg_;
    DynamicMtpPolicy policy_;
    DraftTopK root_draft_;
    bool have_root_draft_ = false;
    bool precaptured_ = false;
    std::unique_ptr<HostDrafter> hd_;
    std::unique_ptr<Scratch> sc_;                             // pre-allocated reusable decode/prefill host scratch
};

// Dynamic variable-depth / branching tree speculative generation (CLI --ids / --prompts).
bool spec_generate_dynamic(Q4Engine& eng, Q4Mtp& mtp, const int* prompt, int P, int gen,
                           const DynamicMtpCfg& dcfg, const LookupCfg& lk, const SpecSampling& sp,
                           std::vector<int>& out, SpecStats& st, std::string& err, bool force_host = false);

// GPU bit-exact 12-node branching tree verify + commit parity self-test against sequential N=1 decode (--tree-selftest).
bool tree_verify_selftest(Q4Engine& eng, std::string& report);

// the Q4_G64 draft-head GEMV (Q8_1 activations) against the float-activation kernel and a host reference; random weights, no file (--mtp-q4-selftest)
bool mtp_q4_selftest(int device, std::string& report);

}  // namespace strata::q4lite
