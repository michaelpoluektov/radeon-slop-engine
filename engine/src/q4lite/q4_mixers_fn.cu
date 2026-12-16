// src/q4lite/q4_mixers_fn.cu - the production Mixers of strata-q4-lite: GatedDeltaNet (q4_gdn) and QSA attention (q4_attn) layers on the Flash-Next kernels at the q4_lite
// geometry.  The projections are Ling's S_K GEMVs (float activations) / fp32 GEMVs on the GpuModel weights; everything between them is q4_gdn.cu / q4_attn.cu.
//
// Speculative verify (checkpoint / rollback): after checkpoint() the next forward of N <= 16 tokens runs every GDN layer in verify mode (outputs only, the recurrent
// state and the conv history are NOT written; the inputs are kept) and every attention layer with an undo record for the indexer's raw tail.  rollback(pos0, n_keep)
// then commits the first n_keep tokens (n_keep = N accepts the whole window).  A window that is not followed by rollback() is committed in full by the next forward.
#include "q4_attn.hpp"
#include "q4_arch_switches.hpp"
#include "q4_gdn.hpp"
#include "q4_halo.hpp"
#include "q4_mixers.hpp"
#include "q4_radix_arena.hpp"
#include "q4_router.hpp"
#include "q4/kfd_replay.hpp"
#include "q4/mem_pool.hpp"

#include "ling32_kernels.hpp"

#include <algorithm>
#include <condition_variable>
#include <cstdio>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace strata::q4lite {
namespace {

#define MX_CK(x, err) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { (err) = std::string(#x) + ": " + cudaGetErrorString(e_); return false; } } while (0)

class Q4Mixers final : public Mixers {
public:
    ~Q4Mixers() override { destroy(); }

    bool init(const GpuModel& m, const EngineOptions& opt, std::string& err,
              void* shared_transient = nullptr, size_t shared_transient_bytes = 0,
              cudaStream_t engine_stream = nullptr) override {
        destroy();
        m_ = &m;
        const Q4Cfg& c = m.cfg;
        MX_CK(cudaSetDevice(opt.device), err);
        if (engine_stream) {
            own_ = engine_stream;
            own_stream_owned_ = false;
        } else {
            MX_CK(cudaStreamCreate(&own_), err);
            own_stream_owned_ = true;
        }
        gs_.hk = c.gdn_kheads; gs_.hv = c.gdn_vheads; gs_.S = c.gdn_kdim; gs_.conv_k = c.conv_k;
        as_.nh = c.n_head; as_.nkv = c.n_kv; as_.hd = c.head_dim; as_.n_rot = c.rope_dim;
        as_.ixh = c.ix_heads; as_.ixd = c.ix_dim; as_.ixb = c.ix_group; as_.ix_budget = c.ix_budget;
        maxn_ = std::max(opt.max_tokens, kGdnVerifyMax);
        D_ = c.D;
        const int nl = c.n_layers;
        // --parallel: S_ batch slots, each with its own GDN / conv / KV state (state index = il + slot * nl)
        T_ = 1;
        nl_ = nl;
        pass_ = 0;
        S_ = std::max(1, std::min(opt.slots, maxn_));
        slot_ = 0;
        base_ = 0;
        use_halo_ = halo_q4_on(opt.device);
        use_batched_ = use_halo_ && halo_q4_env_sub("STRATA_HALO_Q4_BATCH_MIXERS", true);
        use_gdn_bf16_ = gdn_bf16_enabled();
        const char* paged_env = std::getenv("Q4_PAGED_KV");
        const bool paged_env_ok = !(paged_env && (paged_env[0] == '0' || paged_env[0] == 'f' || paged_env[0] == 'F' || paged_env[0] == 'n' || paged_env[0] == 'N'));
        use_radix_ = (opt.use_paged_kv && paged_env_ok && S_ >= 1) ||
                     (use_halo_ && halo_q4_env_sub("STRATA_HALO_Q4_PAGED_KV", true) && S_ >= 2);
        max_ctx_ = use_radix_ ? ((opt.max_ctx + 63) / 64 * 64) : ((opt.max_ctx + 3) / 4 * 4);
        int n_g = 0, n_a = 0;
        gdn_layers_.clear();
        attn_layers_.clear();
        for (int il = 0; il < nl; ++il) {
            if (c.is_full[il]) { attn_layers_.push_back(il); ++n_a; }
            else { gdn_layers_.push_back(il); ++n_g; }
        }
        int kv_fmt = opt.kv_format;
        if (halo_q4_fast(opt.device) && S_ >= 2) {
            kv_fmt = StrixRadixPagedArena::pick_kv_format_for_budget(as_, n_a, S_, max_ctx_, kv_fmt, opt.device);
        }
        kv_fmt_ = kv_fmt;
        if (!attn_set_kv_format(kv_fmt)) { err = "unknown --kv format"; return false; }
        if (!attn_global_init(as_, max_ctx_, err)) return false;
        global_ = true;
        gdn_.assign(nl * S_, {});
        attn_.assign(nl * S_, {});
        pos_.assign(nl * S_, 0);
        pending_n_.assign(nl * S_, 0);
        // arena
        size_t total = 0;
        auto al = [](size_t x) { return (x + 255) & ~size_t(255); };
        const size_t M = (size_t) maxn_;
        // pj_r_ (M * val_dim * 4) is strictly used AFTER gdn_run/attn_run finishes -> aliases offset 0 (pj_qkv_ / pj_q_) in alias_mix!
        const size_t gdn_proj = al(M * c.conv_dim() * 4) + al(M * c.val_dim() * 4) + 2 * al(M * gs_.hv * 4) + al(M * c.val_dim() * 4);
        const size_t attn_proj = al(M * 2 * c.q_dim() * 4) + 2 * al(M * c.kv_dim() * 4) + al(M * as_.ix_width() * 4) + al(M * c.q_dim() * 4);
        const size_t gsc = al(gdn_scratch_bytes(gs_, maxn_)), asc = al(attn_scratch_bytes(as_, maxn_, max_ctx_));
        const bool alias_mix = arch::scratch_alias_on();
        const size_t mix_union = alias_mix ? std::max(gdn_proj + gsc, attn_proj + asc) : 0;
        const bool use_shared_mix = alias_mix && shared_transient != nullptr && shared_transient_bytes >= mix_union;
        const size_t proj = alias_mix ? 0 : (al(M * c.conv_dim() * 4) + al(M * c.val_dim() * 4) + 2 * al(M * gs_.hv * 4) + al(M * c.val_dim() * 4) + al(M * 2 * c.q_dim() * 4) + 2 * al(M * c.kv_dim() * 4) +
                            al(M * as_.ix_width() * 4) + al(M * c.q_dim() * 4) + al(M * c.val_dim() * 4));
        max_ver_n_ = opt.enable_verify ? kGdnVerifyMax : 0;
        const size_t gdn_ver_b = max_ver_n_ > 0 ? al(gdn_verify_bytes(gs_, max_ver_n_)) : 0;
        const size_t attn_ver_b = max_ver_n_ > 0 ? al(attn_verify_bytes(as_, max_ver_n_)) : 0;
        const size_t win_dev_b = max_ver_n_ > 0 ? al(attn_win_dev_bytes(as_)) : 0;
        if (max_ver_n_ == 0) { win_ok_ = false; win_wide_ok_ = false; }
        const size_t gdn_st_b = use_gdn_bf16_ ? gdn_state_bytes_bf16(gs_) : gdn_state_bytes(gs_);
        gdn_st_bytes_per_layer_ = gdn_st_b;
        gdn_arena_bytes_ = static_cast<size_t>(S_) * static_cast<size_t>(n_g) * (al(gdn_st_b) + al(gdn_hist_bytes(gs_)));
        size_t per_gdn = al(gdn_st_b) + al(gdn_hist_bytes(gs_)) + al((size_t) gs_.hv * 4) + gdn_ver_b;
        device_ = opt.device;
        const size_t attn_st_b = use_radix_ ? attn_state_bytes_paged_meta(as_, max_ctx_) : attn_state_bytes(as_, max_ctx_);
        size_t per_attn = al(attn_st_b) + al((size_t) (2 * as_.hd + 2 * as_.ixd) * 4) + attn_ver_b;
        // slots 1.. need neither verify buffers (MTP runs in slot 0 only) nor duplicate per-layer weight copies (shared with slot 0)
        const size_t per_gdn_nv = al(gdn_st_b) + al(gdn_hist_bytes(gs_));
        const size_t per_attn_nv = al(attn_st_b);
        KW_ = (S_ > 1 && !use_batched_) ? std::min(8, S_) : 0;   // worker streams of the batched recurrences (0 when STRATA_HALO_Q4 single-stream batched path is active)
        const size_t wscr = static_cast<size_t>(KW_) * (al(gdn_scratch_bytes(gs_, 1)) + al(attn_scratch_bytes(as_, 1, max_ctx_)) + al(attn_decode_dev_bytes()));
        total = (alias_mix ? (use_shared_mix ? 0 : mix_union) : (proj + gsc + asc)) + al(attn_decode_dev_bytes()) + win_dev_b + per_gdn * n_g + per_attn * n_a +
                static_cast<size_t>(S_ - 1) * (per_gdn_nv * n_g + per_attn_nv * n_a) + wscr;
        if (global_pool().active()) {
            arena_ = global_pool().alloc(ArenaKind::GdnSlots, total, 256, "q4_mixers_arena", err);
            if (!arena_) return false;
            arena_from_pool_ = true;
        } else {
            MX_CK(cudaMalloc(&arena_, total), err);
            arena_from_pool_ = false;
        }
        arena_bytes_ = total;
        if (use_radix_) {
            uint64_t kv_bud = opt.kv_budget_bytes;
#ifdef Q4_RADIX_HAS_BUDGET_HELPERS
            if (kv_bud == 0 && global_pool().active() && opt.kv_reserve_bytes > 0 && halo_q4_env_sub_int("Q4_KV_BUDGET_MIB", 0) <= 0) {
                kv_bud = StrixRadixPagedArena::compute_kv_budget_bytes(global_pool().remaining_bytes(), opt.kv_reserve_bytes, 0);
            }
#endif
            if (!radix_arena_.init(as_, n_a, S_, max_ctx_, kv_fmt, opt.kv_reserve_bytes, err, kv_bud, opt.device)) return false;
        }
        uint8_t* p = (uint8_t*) arena_;
        auto take = [&](size_t b) { uint8_t* r = p; p += al(b); return (void*) r; };
        if (alias_mix) {
            // Phase 2 PR 2.4 + R3: GDN and QSA layers have strictly disjoint lifetimes -> alias projections & scratch in one union slab
            // (shared with Q4Engine::scratch_union when provided, eliminating duplicate mixer transient scratch).
            uint8_t* ubase = use_shared_mix ? static_cast<uint8_t*>(shared_transient) : (uint8_t*) take(mix_union);
            uint8_t* pg = ubase;
            auto take_g = [&](size_t b) { uint8_t* r = pg; pg += al(b); return (void*) r; };
            pj_qkv_ = (float*) take_g((size_t) maxn_ * c.conv_dim() * 4);
            pj_z_   = (float*) take_g((size_t) maxn_ * c.val_dim() * 4);
            pj_a_   = (float*) take_g((size_t) maxn_ * gs_.hv * 4);
            pj_b_   = (float*) take_g((size_t) maxn_ * gs_.hv * 4);
            pj_y_   = (float*) take_g((size_t) maxn_ * c.val_dim() * 4);
            // pj_r_ is only written AFTER gdn_run/attn_run finishes (before out_proj/o_proj), when pj_qkv_ / pj_q_ are 100% dead.
            // Both conv_dim (8192) and 2*q_dim (8192) >= max(val_dim, q_dim) (4096), and disjoint from pj_y_ & pj_o_!
            pj_r_   = (float*) ubase;
            gdn_assign_scratch(take_g(gsc));
            uint8_t* pa = ubase;
            auto take_a = [&](size_t b) { uint8_t* r = pa; pa += al(b); return (void*) r; };
            pj_q_   = (float*) take_a((size_t) maxn_ * 2 * c.q_dim() * 4);
            pj_k_   = (float*) take_a((size_t) maxn_ * c.kv_dim() * 4);
            pj_v_   = (float*) take_a((size_t) maxn_ * c.kv_dim() * 4);
            pj_ix_  = (float*) take_a((size_t) maxn_ * as_.ix_width() * 4);
            pj_o_   = (float*) take_a((size_t) maxn_ * c.q_dim() * 4);
            if (!attn_scratch_assign(as_, maxn_, max_ctx_, take_a(asc), asc_)) { err = "attn scratch"; return false; }
        } else {
            pj_qkv_ = (float*) take((size_t) maxn_ * c.conv_dim() * 4);
            pj_z_ = (float*) take((size_t) maxn_ * c.val_dim() * 4);
            pj_a_ = (float*) take((size_t) maxn_ * gs_.hv * 4);
            pj_b_ = (float*) take((size_t) maxn_ * gs_.hv * 4);
            pj_y_ = (float*) take((size_t) maxn_ * c.val_dim() * 4);
            pj_q_ = (float*) take((size_t) maxn_ * 2 * c.q_dim() * 4);
            pj_k_ = (float*) take((size_t) maxn_ * c.kv_dim() * 4);
            pj_v_ = (float*) take((size_t) maxn_ * c.kv_dim() * 4);
            pj_ix_ = (float*) take((size_t) maxn_ * as_.ix_width() * 4);
            pj_o_ = (float*) take((size_t) maxn_ * c.q_dim() * 4);
            pj_r_ = (float*) take((size_t) maxn_ * c.val_dim() * 4);
            gdn_assign_scratch(take(gsc));
            if (!attn_scratch_assign(as_, maxn_, max_ctx_, take(asc), asc_)) { err = "attn scratch"; return false; }
        }
        if (!attn_decode_dev_assign(take(attn_decode_dev_bytes()), dec_)) { err = "attn decode buffers"; return false; }
        if (max_ver_n_ > 0) {
            if (!attn_win_dev_assign(as_, take(attn_win_dev_bytes(as_)), win_)) { err = "attn window buffers"; return false; }
        }
        wst_.assign(KW_, nullptr); wev_.assign(KW_, nullptr); wg_.assign(KW_, {}); wa_.assign(KW_, {}); wd_.assign(KW_, {});
        if (KW_ > 0) MX_CK(cudaEventCreateWithFlags(&ev_fork_, cudaEventDisableTiming), err);
        for (int k = 0; k < KW_; ++k) {
            MX_CK(cudaStreamCreateWithFlags(&wst_[k], cudaStreamNonBlocking), err);
            MX_CK(cudaEventCreateWithFlags(&wev_[k], cudaEventDisableTiming), err);
            if (!gdn_scratch_assign(gs_, 1, take(gdn_scratch_bytes(gs_, 1)), wg_[k])) { err = "gdn worker scratch"; return false; }
            if (!attn_scratch_assign(as_, 1, max_ctx_, take(attn_scratch_bytes(as_, 1, max_ctx_)), wa_[k])) { err = "attn worker scratch"; return false; }
            if (!attn_decode_dev_assign(take(attn_decode_dev_bytes()), wd_[k])) { err = "attn worker decode buffers"; return false; }
        }
        if (KW_ > 1) pool_start();
        auto assign_gdn_s = [&](GdnState& st) {
            if (use_gdn_bf16_) { st.S = nullptr; st.S_bf16 = (uint16_t*) take(gdn_st_b); }
            else { st.S = (float*) take(gdn_st_b); st.S_bf16 = nullptr; }
        };
        int n_attn_radix0 = 0;
        for (int il = 0; il < nl; ++il) {
            if (!c.is_full[il]) {
                G& g = gdn_[il];
                assign_gdn_s(g.st);
                g.st.hist = (float*) take(gdn_hist_bytes(gs_));
                float* ssm_a = (float*) take((size_t) gs_.hv * 4);
                const GdnLayer& L = m.layers[il].gdn;
                gdn_ssm_a_from_alog(L.A_log, ssm_a, gs_.hv, own_);
                g.w = GdnWeights{L.conv, ssm_a, L.dt_bias, L.norm};
                if (max_ver_n_ > 0) {
                    if (!gdn_verify_assign(gs_, take(gdn_verify_bytes(gs_, max_ver_n_)), g.vb, max_ver_n_)) { err = "gdn verify"; return false; }
                }
            } else {
                A& a = attn_[il];
                if (radix_arena_.active()) {
                    if (!attn_state_assign_paged(as_, max_ctx_, take(attn_state_bytes_paged_meta(as_, max_ctx_)),
                                                 radix_arena_.layer_pools(n_attn_radix0), radix_arena_.n_pools_per_layer(),
                                                 radix_arena_.slot_page_table(0), a.st)) { err = "attn state (paged)"; return false; }
                    ++n_attn_radix0;
                } else if (!attn_state_assign(as_, max_ctx_, take(attn_state_bytes(as_, max_ctx_)), a.st)) { err = "attn state"; return false; }
                float* gam = (float*) take((size_t) (2 * as_.hd + 2 * as_.ixd) * 4);
                const AttnLayer& L = m.layers[il].attn;
                attn_gamma_1pw(L.q_norm, gam, as_.hd, own_);
                attn_gamma_1pw(L.k_norm, gam + as_.hd, as_.hd, own_);
                attn_gamma_1pw(L.ix_q_ln, gam + 2 * as_.hd, as_.ixd, own_);
                attn_gamma_1pw(L.ix_k_ln, gam + 2 * as_.hd + as_.ixd, as_.ixd, own_);
                a.w = AttnWeights{gam, gam + as_.hd, gam + 2 * as_.hd, gam + 2 * as_.hd + as_.ixd};
                if (max_ver_n_ > 0) {
                    if (!attn_verify_assign(as_, take(attn_verify_bytes(as_, max_ver_n_)), a.vb, max_ver_n_)) { err = "attn verify"; return false; }
                }
            }
        }
        for (int k = 1; k < S_; ++k) {   // the batch slots 1..S-1: the same layers again, no verify buffers
            int n_seen = 0;
            for (int il = 0; il < nl; ++il) {
                const int sl = il + k * nl;
                if (!c.is_full[il]) {
                    G& g = gdn_[sl];
                    assign_gdn_s(g.st);
                    g.st.hist = (float*) take(gdn_hist_bytes(gs_));
                    g.w = gdn_[il].w;
                } else {
                    A& a = attn_[sl];
                    if (radix_arena_.active()) {
                        if (!attn_state_assign_paged(as_, max_ctx_, take(attn_state_bytes_paged_meta(as_, max_ctx_)),
                                                     radix_arena_.layer_pools(n_seen), radix_arena_.n_pools_per_layer(),
                                                     radix_arena_.slot_page_table(k), a.st)) { err = "attn state (slot paged)"; return false; }
                        ++n_seen;
                    } else if (!attn_state_assign(as_, max_ctx_, take(attn_state_bytes(as_, max_ctx_)), a.st)) { err = "attn state (slot)"; return false; }
                    a.w = attn_[il].w;
                }
            }
        }
        MX_CK(cudaDeviceSynchronize(), err);
        if (radix_arena_.active()) {
            if (!radix_arena_.ensure_slot_cells(0, 64, own_, err)) return false;
            MX_CK(cudaStreamSynchronize(own_), err);
        }
        // warm-up of the graph-capturable decode kernels (lazy attributes / statics must not first run inside a stream capture)
        {
            int first = -1;
            for (int il = 0; il < nl && first < 0; ++il) if (c.is_full[il]) first = il;
            if (first >= 0) {
                cudaMemset(pj_q_, 0, (size_t) 2 * c.q_dim() * 4); cudaMemset(pj_k_, 0, (size_t) c.kv_dim() * 4); cudaMemset(pj_v_, 0, (size_t) c.kv_dim() * 4);
                cudaMemset(pj_ix_, 0, (size_t) as_.ix_width() * 4);
                attn_decode_set_pos(as_, dec_, 0, own_);
                if (!attn_decode_dev(as_, attn_[first].w, attn_[first].st, asc_, dec_, pj_q_, pj_k_, pj_v_, pj_ix_, pj_o_, own_, err)) {
                    std::fprintf(stderr, "q4lite: graph-capturable attention decode unavailable (%s): attention layers stay eager\n", err.c_str());
                    err.clear();
                    cudaGetLastError();
                    dec_ok_ = false;
                } else {
                    MX_CK(cudaDeviceSynchronize(), err);
                }
                // the window kernels (n = 2..4, 8, 12, 16), eagerly once: verify + commit of one GDN and one attention layer
                if (max_ver_n_ > 0) {
                    int gfirst = -1;
                    for (int il = 0; il < nl && gfirst < 0; ++il) if (!c.is_full[il]) gfirst = il;
                    const int32_t one = 1;
                    cudaMemcpy(gsc_.keep, &one, 4, cudaMemcpyHostToDevice);
                    std::vector<int> warm_ns = {2, 3, 4};
                    for (int n : warm_ns) {
                        if (!win_ok_ || (n > 4 && !win_wide_ok_)) break;
                        std::string e2;
                        cudaMemsetAsync(pj_q_, 0, (size_t) n * 2 * c.q_dim() * 4, own_);
                        cudaMemsetAsync(pj_k_, 0, (size_t) n * c.kv_dim() * 4, own_);
                        cudaMemsetAsync(pj_v_, 0, (size_t) n * c.kv_dim() * 4, own_);
                        cudaMemsetAsync(pj_ix_, 0, (size_t) n * as_.ix_width() * 4, own_);
                        attn_win_set_pos(as_, win_, 8, n, own_);
                        bool ok = attn_window_dev(as_, attn_[first].w, attn_[first].st, asc_, win_, attn_[first].vb, n, pj_q_, pj_k_, pj_v_, pj_ix_, pj_o_, own_, e2);
                        if (ok && gfirst >= 0) {
                            cudaMemsetAsync(pj_qkv_, 0, (size_t) n * c.conv_dim() * 4, own_);
                            cudaMemsetAsync(pj_z_, 0, (size_t) n * c.val_dim() * 4, own_);
                            cudaMemsetAsync(pj_a_, 0, (size_t) n * gs_.hv * 4, own_);
                            cudaMemsetAsync(pj_b_, 0, (size_t) n * gs_.hv * 4, own_);
                            G& g = gdn_[gfirst];
                            ok = gdn_verify(gs_, g.w, g.st, gsc_, g.vb, pj_qkv_, pj_z_, pj_a_, pj_b_, n, pj_y_, own_, e2) &&
                                 gdn_commit_dev(gs_, g.w, g.st, gsc_, g.vb, n, gsc_.keep, own_, e2);
                        }
                        if (ok) ok = attn_window_commit_dev(as_, attn_[first].w, attn_[first].st, win_, attn_[first].vb, n, gsc_.keep, own_, e2);
                        cudaDeviceSynchronize();
                        if (!ok || cudaGetLastError() != cudaSuccess) {
                            if (n > 4) {
                                std::fprintf(stderr, "q4lite: graph-capturable verify windows above 4 tokens unavailable (n=%d: %s); 2..4 stay\n", n, e2.c_str());
                                win_wide_ok_ = false;
                            } else {
                                std::fprintf(stderr, "q4lite: graph-capturable verify windows unavailable (%s)\n", e2.c_str());
                                win_ok_ = false;
                            }
                        }
                    }
                }
            }
        }
        reset();
        MX_CK(cudaDeviceSynchronize(), err);
        return true;
    }

    bool dec_ok_ = true;   // the device-position decode attention passed its warm-up
    bool win_ok_ = true;   // the window kernels (n = 2..4) passed their warm-up
    bool win_wide_ok_ = true;   // the window kernels above 4 tokens passed theirs (warmed only with STRATA_NV_Q4 on)
    void destroy() override {
        radix_arena_.destroy();
        if (arena_) {
            cudaDeviceSynchronize();
            if (arena_from_pool_) {
                if (global_pool().active()) global_pool().free_slice(ArenaKind::GdnSlots, arena_);
            } else {
                cudaFree(arena_);
            }
            arena_ = nullptr;
        }
        arena_from_pool_ = false;
        pool_stop();
        if (own_) {
            if (own_stream_owned_) cudaStreamDestroy(own_);
            own_ = nullptr;
            own_stream_owned_ = false;
        }
        for (cudaStream_t& w : wst_) if (w) { cudaStreamDestroy(w); w = nullptr; }
        for (cudaEvent_t& e : wev_) if (e) { cudaEventDestroy(e); e = nullptr; }
        if (ev_fork_) { cudaEventDestroy(ev_fork_); ev_fork_ = nullptr; }
        if (global_) { attn_global_release(); global_ = false; }
    }

    void reset() override {
        if (!m_) return;
        for (size_t il = 0; il < gdn_.size(); ++il) {
            if (gdn_state_present(gdn_[il].st)) { gdn_state_reset(gs_, gdn_[il].st, own_); gdn_[il].pending = false; gdn_[il].vb.n = 0; }
            if (attn_state_present(attn_[il].st)) { attn_state_reset(as_, attn_[il].st, own_); attn_[il].vb.n = 0; }
            pos_[il] = 0;
        }
        if (radix_arena_.active()) {
            for (int k = 0; k < S_; ++k) radix_arena_.release_slot(k, own_);
        }
        cudaDeviceSynchronize();
        verify_mode_ = false;
    }

    // ---- batch slots (--parallel): every slot has its own recurrent state, conv history, KV and indexer state
    int slots() const override { return S_; }
    void set_slot(int k) override { slot_ = std::max(0, std::min(k, S_ - 1)); base_ = slot_ * nl_ * T_; }
    void reset_slot(int k) override {
        if (!m_ || k < 0 || k >= S_) return;
        const int lo = k * nl_ * T_, hi = lo + nl_ * T_;
        for (int i = lo; i < hi; ++i) {
            if (gdn_state_present(gdn_[i].st)) { gdn_state_reset(gs_, gdn_[i].st, own_); gdn_[i].pending = false; gdn_[i].vb.n = 0; }
            if (attn_state_present(attn_[i].st)) { attn_state_reset(as_, attn_[i].st, own_); attn_[i].vb.n = 0; }
            pos_[i] = 0;
        }
        if (radix_arena_.active()) radix_arena_.release_slot(k, own_);
        cudaDeviceSynchronize();
        if (k == 0) verify_mode_ = false;
    }

    // one decode token per row r of x [B][D]: row r belongs to slot slots[r] at position pos[r].  The projections run once over the B rows (the weights are read once);
    // only the recurrences / attention run per slot, on that slot's state (the kernels of the single-slot path, N = 1: the same arithmetic as a lone request)
    bool gdn_batch(int il, const float* x, const float* xr, int B, const int* slots_of, const int* pos_of, float* y, cudaStream_t s, std::string& err) override {
        namespace L = strata::ling32::gpu;
        if (B < 1 || B > maxn_) { err = "gdn_batch: B out of range"; return false; }
        const GdnLayer& W = m_->layers[il].gdn;
        const Q4Cfg& c = m_->cfg;
        const bool reuse_b = use_halo_ && B >= 9 && gpu::g_dense_tc_min_n > 0 && B >= gpu::g_dense_tc_min_n;
        const DevMat* const gmats[2] = {&W.qkv, &W.z};
        const auto* q8x = reuse_b ? nullptr : prep_xr_q8(xr, B, s, gmats, 2);
        {
            q4kfd::ConcurrentScope conc(s, !reuse_b && q8x != nullptr);
            gemv_dense_pre_q8(W.qkv, xr, q8x, B, pj_qkv_, c.conv_dim(), s);
            if (!(reuse_b && gpu::dense_gemm_reuse(W.z.p, W.z.code, W.z.rows, W.z.cols, W.z.qp, W.z.ep, xr, B, pj_z_, c.val_dim(), s)))
                gemv_dense_pre_q8(W.z, xr, q8x, B, pj_z_, c.val_dim(), s);
            if (W.a_bf16 && W.b_bf16) gpu::gemv_bf16_pair(W.a_bf16, W.b_bf16, gs_.hv, D_, x, B, pj_a_, pj_b_, s);
            else if (B <= 4) gpu::gemv_f32_pair(W.a, W.b, gs_.hv, D_, x, B, pj_a_, pj_b_, s);
            else { L::gemv_f32(W.a, gs_.hv, D_, x, B, pj_a_, s); L::gemv_f32(W.b, gs_.hv, D_, x, B, pj_b_, s); }
        }
        if (use_batched_ && B > 1) {
            const GdnState* sts_buf[64];
            std::vector<const GdnState*> sts_vec;
            const GdnState** sts = sts_buf;
            if (B > 64) { sts_vec.resize(static_cast<size_t>(B)); sts = sts_vec.data(); }
            for (int r = 0; r < B; ++r) {
                const int sl = il + slots_of[r] * nl_ * T_;
                G& g = gdn_[sl];
                if (!gdn_state_present(g.st)) { err = "gdn_batch: layer " + std::to_string(il) + " is not a GDN layer"; return false; }
                sts[r] = &g.st;
            }
            if (!gdn_run_batch(gs_, gdn_[il].w, sts, B, gsc_, pj_qkv_, pj_z_, pj_a_, pj_b_, pj_y_, s, err)) return false;
            for (int r = 0; r < B; ++r) pos_[il + slots_of[r] * nl_ * T_] = pos_of[r] + 1;
        } else if (!for_rows(B, s, err, [&](int r, int k, cudaStream_t st, std::string& e) {
                const int sl = il + slots_of[r] * nl_ * T_;
                G& g = gdn_[sl];
                if (!gdn_state_present(g.st)) { e = "gdn_batch: layer " + std::to_string(il) + " is not a GDN layer"; return false; }
                if (!gdn_run(gs_, g.w, g.st, k >= 0 ? wg_[k] : gsc_, pj_qkv_ + static_cast<size_t>(r) * c.conv_dim(), pj_z_ + static_cast<size_t>(r) * c.val_dim(), pj_a_ + static_cast<size_t>(r) * gs_.hv,
                             pj_b_ + static_cast<size_t>(r) * gs_.hv, 1, pj_y_ + static_cast<size_t>(r) * c.val_dim(), st, e)) return false;
                pos_[sl] = pos_of[r] + 1;
                return true;
            })) return false;
        if (!(use_halo_ && B >= 9 && gpu::g_dense_tc_min_n > 0 && B >= gpu::g_dense_tc_min_n &&
              gpu::dense_gemm_fwht(W.out.p, W.out.code, W.out.rows, W.out.cols, W.out.qp, W.out.ep, pj_y_, B, y, D_, s))) {
            L::fwht128(pj_y_, pj_r_, B, c.val_dim(), s);
            gemv_dense(W.out, pj_r_, B, y, D_, s);
        }
        return true;
    }
    bool attn_batch(int il, const float* x, const float* xr, int B, const int* slots_of, const int* pos_of, float* y, cudaStream_t s, std::string& err) override {
        namespace L = strata::ling32::gpu;
        (void) x;
        if (B < 1 || B > maxn_) { err = "attn_batch: B out of range"; return false; }
        if (radix_arena_.active() && !attn_layers_.empty() && il == attn_layers_.front()) {
            for (int r = 0; r < B; ++r) {
                if (!radix_arena_.ensure_slot_writable_range(slots_of[r], pos_of[r], 1, s, err)) return false;
            }
        }
        const AttnLayer& W = m_->layers[il].attn;
        const Q4Cfg& c = m_->cfg;
        const bool reuse_b = use_halo_ && B >= 9 && gpu::g_dense_tc_min_n > 0 && B >= gpu::g_dense_tc_min_n;
        const DevMat* const amats[4] = {&W.q, &W.k, &W.v, &W.ix_qk};
        const auto* q8x = reuse_b ? nullptr : prep_xr_q8(xr, B, s, amats, 4);
        {
            q4kfd::ConcurrentScope conc(s, !reuse_b && q8x != nullptr);
            gemv_dense_pre_q8(W.q, xr, q8x, B, pj_q_, 2 * c.q_dim(), s);
            if (!(reuse_b && gpu::dense_gemm_reuse(W.k.p, W.k.code, W.k.rows, W.k.cols, W.k.qp, W.k.ep, xr, B, pj_k_, c.kv_dim(), s)))
                gemv_dense_pre_q8(W.k, xr, q8x, B, pj_k_, c.kv_dim(), s);
            if (!(reuse_b && gpu::dense_gemm_reuse(W.v.p, W.v.code, W.v.rows, W.v.cols, W.v.qp, W.v.ep, xr, B, pj_v_, c.kv_dim(), s)))
                gemv_dense_pre_q8(W.v, xr, q8x, B, pj_v_, c.kv_dim(), s);
            if (!(reuse_b && gpu::dense_gemm_reuse(W.ix_qk.p, W.ix_qk.code, W.ix_qk.rows, W.ix_qk.cols, W.ix_qk.qp, W.ix_qk.ep, xr, B, pj_ix_, as_.ix_width(), s)))
                gemv_dense_pre_q8(W.ix_qk, xr, q8x, B, pj_ix_, as_.ix_width(), s);
        }
        if (use_batched_ && B > 1) {
            const AttnState* sts_buf[64];
            std::vector<const AttnState*> sts_vec;
            const AttnState** sts = sts_buf;
            if (B > 64) { sts_vec.resize(static_cast<size_t>(B)); sts = sts_vec.data(); }
            for (int r = 0; r < B; ++r) {
                const int sl = il + slots_of[r] * nl_ * T_;
                A& a = attn_[sl];
                if (!attn_state_present(a.st)) { err = "attn_batch: layer " + std::to_string(il) + " is not an attention layer"; return false; }
                if (pos_of[r] != pos_[sl]) { err = "attn_batch: slot " + std::to_string(slots_of[r]) + " position " + std::to_string(pos_of[r]) + " does not continue layer " + std::to_string(il) + " at " + std::to_string(pos_[sl]); return false; }
                sts[r] = &a.st;
            }
            if (!attn_decode_batch_slots(as_, attn_[il].w, sts, asc_, pj_q_, pj_k_, pj_v_, pj_ix_, B, pos_of, pj_o_, s, err)) return false;
            for (int r = 0; r < B; ++r) pos_[il + slots_of[r] * nl_ * T_] = pos_of[r] + 1;
        } else if (!for_rows(B, s, err, [&](int r, int k, cudaStream_t st, std::string& e) {
                const int sl = il + slots_of[r] * nl_ * T_;
                A& a = attn_[sl];
                if (!attn_state_present(a.st)) { e = "attn_batch: layer " + std::to_string(il) + " is not an attention layer"; return false; }
                if (pos_of[r] != pos_[sl]) { e = "attn_batch: slot " + std::to_string(slots_of[r]) + " position " + std::to_string(pos_of[r]) + " does not continue layer " + std::to_string(il) + " at " + std::to_string(pos_[sl]); return false; }
                const float* qp = pj_q_ + static_cast<size_t>(r) * 2 * c.q_dim();
                const float* kp = pj_k_ + static_cast<size_t>(r) * c.kv_dim();
                const float* vp = pj_v_ + static_cast<size_t>(r) * c.kv_dim();
                const float* ip = pj_ix_ + static_cast<size_t>(r) * as_.ix_width();
                float* op = pj_o_ + static_cast<size_t>(r) * c.q_dim();
                if (dec_ok_) {   // the same kernels as the single request's graph decode (device position record per worker)
                    const AttnDecodeDev& dd = k >= 0 ? wd_[k] : dec_;
                    attn_decode_set_pos(as_, dd, pos_of[r], st);
                    if (!attn_decode_dev(as_, a.w, a.st, k >= 0 ? wa_[k] : asc_, dd, qp, kp, vp, ip, op, st, e)) return false;
                } else if (!attn_run(as_, a.w, a.st, k >= 0 ? wa_[k] : asc_, qp, kp, vp, ip, 1, pos_of[r], op, st, e, opt_, nullptr)) {
                    return false;
                }
                pos_[sl] = pos_of[r] + 1;
                return true;
            })) return false;
        if (!(reuse_b && gpu::dense_gemm_fwht(W.o.p, W.o.code, W.o.rows, W.o.cols, W.o.qp, W.o.ep, pj_o_, B, y, D_, s))) {
            L::fwht128(pj_o_, pj_r_, B, c.q_dim(), s);
            gemv_dense(W.o, pj_r_, B, y, D_, s);
        }
        return true;
    }

    bool gdn_seg(int il, const float* x, const float* xr, int N, int nseg, const int* slots_of, const int* row0, const int* nn, const int* pos_of, float* y, cudaStream_t s, std::string& err) override {
        namespace L = strata::ling32::gpu;
        if (N < 1 || N > maxn_) { err = "gdn_seg: N out of range"; return false; }
        const GdnLayer& W = m_->layers[il].gdn;
        const Q4Cfg& c = m_->cfg;
        const bool reuse_s = use_halo_ && N >= 9 && gpu::g_dense_tc_min_n > 0 && N >= gpu::g_dense_tc_min_n;
        const DevMat* const gmats[2] = {&W.qkv, &W.z};
        const auto* q8x = reuse_s ? nullptr : prep_xr_q8(xr, N, s, gmats, 2);
        gemv_dense_pre_q8(W.qkv, xr, q8x, N, pj_qkv_, c.conv_dim(), s);
        if (!(reuse_s && gpu::dense_gemm_reuse(W.z.p, W.z.code, W.z.rows, W.z.cols, W.z.qp, W.z.ep, xr, N, pj_z_, c.val_dim(), s)))
            gemv_dense_pre_q8(W.z, xr, q8x, N, pj_z_, c.val_dim(), s);
        if (W.a_bf16 && W.b_bf16) gpu::gemv_bf16_pair(W.a_bf16, W.b_bf16, gs_.hv, D_, x, N, pj_a_, pj_b_, s);
        else if (N <= 4) gpu::gemv_f32_pair(W.a, W.b, gs_.hv, D_, x, N, pj_a_, pj_b_, s);
        else { L::gemv_f32(W.a, gs_.hv, D_, x, N, pj_a_, s); L::gemv_f32(W.b, gs_.hv, D_, x, N, pj_b_, s); }
        for (int j = 0; j < nseg; ++j) {
            const int sl = il + slots_of[j] * nl_ * T_;
            G& g = gdn_[sl];
            if (!gdn_state_present(g.st)) { err = "gdn_seg: layer " + std::to_string(il) + " is not a GDN layer"; return false; }
            if (g.pending) { err = "gdn_seg: a speculative window is open in slot " + std::to_string(slots_of[j]); return false; }
            const size_t r = static_cast<size_t>(row0[j]);
            if (!gdn_run(gs_, g.w, g.st, gsc_, pj_qkv_ + r * c.conv_dim(), pj_z_ + r * c.val_dim(), pj_a_ + r * gs_.hv, pj_b_ + r * gs_.hv, nn[j], pj_y_ + r * c.val_dim(), s, err)) return false;
            pos_[sl] = pos_of[j] + nn[j];
        }
        if (!(reuse_s && gpu::dense_gemm_fwht(W.out.p, W.out.code, W.out.rows, W.out.cols, W.out.qp, W.out.ep, pj_y_, N, y, D_, s))) {
            L::fwht128(pj_y_, pj_r_, N, c.val_dim(), s);
            gemv_dense(W.out, pj_r_, N, y, D_, s);
        }
        return true;
    }
    bool attn_seg(int il, const float* x, const float* xr, int N, int nseg, const int* slots_of, const int* row0, const int* nn, const int* pos_of, float* y, cudaStream_t s, std::string& err) override {
        namespace L = strata::ling32::gpu;
        (void) x;
        if (N < 1 || N > maxn_) { err = "attn_seg: N out of range"; return false; }
        if (radix_arena_.active() && !attn_layers_.empty() && il == attn_layers_.front()) {
            for (int j = 0; j < nseg; ++j) {
                if (!radix_arena_.ensure_slot_writable_range(slots_of[j], pos_of[j], nn[j], s, err)) return false;
            }
        }
        const AttnLayer& W = m_->layers[il].attn;
        const Q4Cfg& c = m_->cfg;
        const bool reuse_s = use_halo_ && N >= 9 && gpu::g_dense_tc_min_n > 0 && N >= gpu::g_dense_tc_min_n;
        const DevMat* const amats[4] = {&W.q, &W.k, &W.v, &W.ix_qk};
        const auto* q8x = reuse_s ? nullptr : prep_xr_q8(xr, N, s, amats, 4);
        gemv_dense_pre_q8(W.q, xr, q8x, N, pj_q_, 2 * c.q_dim(), s);
        if (!(reuse_s && gpu::dense_gemm_reuse(W.k.p, W.k.code, W.k.rows, W.k.cols, W.k.qp, W.k.ep, xr, N, pj_k_, c.kv_dim(), s)))
            gemv_dense_pre_q8(W.k, xr, q8x, N, pj_k_, c.kv_dim(), s);
        if (!(reuse_s && gpu::dense_gemm_reuse(W.v.p, W.v.code, W.v.rows, W.v.cols, W.v.qp, W.v.ep, xr, N, pj_v_, c.kv_dim(), s)))
            gemv_dense_pre_q8(W.v, xr, q8x, N, pj_v_, c.kv_dim(), s);
        if (!(reuse_s && gpu::dense_gemm_reuse(W.ix_qk.p, W.ix_qk.code, W.ix_qk.rows, W.ix_qk.cols, W.ix_qk.qp, W.ix_qk.ep, xr, N, pj_ix_, as_.ix_width(), s)))
            gemv_dense_pre_q8(W.ix_qk, xr, q8x, N, pj_ix_, as_.ix_width(), s);
        for (int j = 0; j < nseg; ++j) {
            const int sl = il + slots_of[j] * nl_ * T_;
            A& a = attn_[sl];
            if (!attn_state_present(a.st)) { err = "attn_seg: layer " + std::to_string(il) + " is not an attention layer"; return false; }
            if (a.pending) { err = "attn_seg: a speculative window is open in slot " + std::to_string(slots_of[j]); return false; }
            if (pos_of[j] != pos_[sl]) { err = "attn_seg: slot " + std::to_string(slots_of[j]) + " position " + std::to_string(pos_of[j]) + " does not continue layer " + std::to_string(il) + " at " + std::to_string(pos_[sl]); return false; }
            const size_t r = static_cast<size_t>(row0[j]);
            if (!attn_run(as_, a.w, a.st, asc_, pj_q_ + r * 2 * c.q_dim(), pj_k_ + r * c.kv_dim(), pj_v_ + r * c.kv_dim(), pj_ix_ + r * as_.ix_width(), nn[j], pos_of[j], pj_o_ + r * c.q_dim(), s, err, opt_, nullptr)) return false;
            pos_[sl] = pos_of[j] + nn[j];
        }
        if (!(reuse_s && gpu::dense_gemm_fwht(W.o.p, W.o.code, W.o.rows, W.o.cols, W.o.qp, W.o.ep, pj_o_, N, y, D_, s))) {
            L::fwht128(pj_o_, pj_r_, N, c.q_dim(), s);
            gemv_dense(W.o, pj_r_, N, y, D_, s);
        }
        return true;
    }

    bool gdn(int il, const float* x, const float* xr, int N, int pos0, float* y, cudaStream_t s, std::string& err) override {
        namespace L = strata::ling32::gpu;
        il += pass_ * nl_ + base_;   // the state slot of the current Loop pass (pass 0: the layer itself) and of the current batch slot
        G& g = gdn_[il];
        if (!gdn_state_present(g.st)) { err = "gdn: layer " + std::to_string(il) + " is not a GDN layer"; return false; }
        if (g.pending) {   // an earlier window that was not rolled back: all of it was accepted
            if (!gdn_commit(gs_, g.w, g.st, gsc_, g.vb, g.vb.n, s, err)) return false;
            pos_[il] += pending_n_[il];
            g.pending = false;
        }
        // (no position check for GDN layers: graph decode replays them without the host)
        if (N < 1 || N > maxn_) { err = "gdn: N out of range"; return false; }
        const GdnLayer& W = m_->layers[il % nl_].gdn;
        const Q4Cfg& c = m_->cfg;
        const bool reuse_n = use_halo_ && N > d_gemv_nmax() && gpu::g_dense_tc_min_n > 0 && N >= gpu::g_dense_tc_min_n;
        bool gdn_in_fused = false;
        if (!verify_mode_ && N >= 32 && arch::gdn_fuse_in_on(device_)) {
            gdn_in_fused = gpu::dense_gemm_gdn_in_fused(
                W.qkv.p, W.qkv.code, W.qkv.rows, W.z.p, W.z.code, W.z.rows,
                W.a, W.b, gs_.hv, D_, xr, x, N, pj_qkv_, pj_z_, pj_a_, pj_b_,
                arch::gdn_fuse_in_exact(), s);
        }
        if (!gdn_in_fused) {
            const DevMat* const gmats[2] = {&W.qkv, &W.z};
            const auto* q8x = (reuse_n || !xr) ? nullptr : prep_xr_q8(xr, N, s, gmats, 2);
            q4kfd::ConcurrentScope conc(s, !reuse_n && q8x != nullptr);
            if (!(reuse_n && !xr && gpu::dense_gemm_reuse(W.qkv.p, W.qkv.code, W.qkv.rows, W.qkv.cols, W.qkv.qp, W.qkv.ep, nullptr, N, pj_qkv_, c.conv_dim(), s)))
                gemv_dense_pre_q8(W.qkv, xr, q8x, N, pj_qkv_, c.conv_dim(), s);
            if (!(reuse_n && gpu::dense_gemm_reuse(W.z.p, W.z.code, W.z.rows, W.z.cols, W.z.qp, W.z.ep, xr, N, pj_z_, c.val_dim(), s)))
                gemv_dense_pre_q8(W.z, xr, q8x, N, pj_z_, c.val_dim(), s);
            if (W.a_bf16 && W.b_bf16) gpu::gemv_bf16_pair(W.a_bf16, W.b_bf16, gs_.hv, D_, x, N, pj_a_, pj_b_, s);
            else if (N <= 4) gpu::gemv_f32_pair(W.a, W.b, gs_.hv, D_, x, N, pj_a_, pj_b_, s);
            else {
                L::gemv_f32(W.a, gs_.hv, D_, x, N, pj_a_, s);
                L::gemv_f32(W.b, gs_.hv, D_, x, N, pj_b_, s);
            }
        }
        if (verify_mode_ && max_ver_n_ > 0 && N <= kGdnVerifyMax) {
            if (!gdn_verify(gs_, g.w, g.st, gsc_, g.vb, pj_qkv_, pj_z_, pj_a_, pj_b_, N, pj_y_, s, err)) return false;
            g.pending = true;
            pending_n_[il] = N;
        } else {
            if (verify_mode_) { err = max_ver_n_ == 0 ? "gdn: verify buffers disabled" : "gdn: a verify window holds at most 16 tokens"; return false; }
            const uint16_t* y16 = nullptr;
            if (!verify_mode_ && reuse_n && gpu::g_pf_i8_dense > 0 &&
                (W.out.code == 4 || W.out.code == 5 || W.out.code == 6 || W.out.code == ling32::kCodeS8KT16) &&
                gdn_run_prefill_y16(gs_, g.w, g.st, gsc_, pj_qkv_, pj_z_, pj_a_, pj_b_, N, y16, s, err)) {
                pos_[il] = pos0 + N;
                if (gpu::dense_gemm_fwht_h16(W.out.p, W.out.code, W.out.rows, W.out.cols, y16, N, y, D_, s)) {
                    return true;
                }
                err = "gdn: dense_gemm_fwht_h16 failed after gdn_run_prefill_y16";
                return false;
            }
            if (!gdn_run(gs_, g.w, g.st, gsc_, pj_qkv_, pj_z_, pj_a_, pj_b_, N, pj_y_, s, err)) return false;
            pos_[il] = pos0 + N;
        }
        if (!(reuse_n && gpu::dense_gemm_fwht(W.out.p, W.out.code, W.out.rows, W.out.cols, W.out.qp, W.out.ep, pj_y_, N, y, D_, s))) {
            L::fwht128(pj_y_, pj_r_, N, c.val_dim(), s);   // out_proj is stored in the FWHT-128 domain on K
            gemv_dense(W.out, pj_r_, N, y, D_, s);
        }
        return true;
    }

    bool attn(int il, const float* x, const float* xr, int N, int pos0, float* y, cudaStream_t s, std::string& err) override {
        namespace L = strata::ling32::gpu;
        il += pass_ * nl_ + base_;
        A& a = attn_[il];
        if (!attn_state_present(a.st)) { err = "attn: layer " + std::to_string(il) + " is not an attention layer"; return false; }
        if (a.pending) { a.pending = false; pos_[il] += pending_n_[il]; }   // previous window accepted in full
        if (pos0 != pos_[il]) { err = "attn: position " + std::to_string(pos0) + " does not continue layer " + std::to_string(il) + " at " + std::to_string(pos_[il]) + " (after graph decode steps call set_decode_pos for each token)"; return false; }
        if (N < 1 || N > maxn_) { err = "attn: N out of range"; return false; }
        if (radix_arena_.active() && !attn_layers_.empty() && (il % nl_) == attn_layers_.front()) {
            if (!radix_arena_.ensure_slot_writable_range(slot_, pos0, N, s, err)) return false;
        }
        const AttnLayer& W = m_->layers[il % nl_].attn;
        const Q4Cfg& c = m_->cfg;
        const bool reuse_n = use_halo_ && N > d_gemv_nmax() && gpu::g_dense_tc_min_n > 0 && N >= gpu::g_dense_tc_min_n;
        const DevMat* const amats[4] = {&W.q, &W.k, &W.v, &W.ix_qk};
        const auto* q8x = (reuse_n || !xr) ? nullptr : prep_xr_q8(xr, N, s, amats, 4);
        {
            q4kfd::ConcurrentScope conc(s, !reuse_n && q8x != nullptr);
            if (!(reuse_n && !xr && gpu::dense_gemm_reuse(W.q.p, W.q.code, W.q.rows, W.q.cols, W.q.qp, W.q.ep, nullptr, N, pj_q_, 2 * c.q_dim(), s)))
                gemv_dense_pre_q8(W.q, xr, q8x, N, pj_q_, 2 * c.q_dim(), s);
            if (!(reuse_n && gpu::dense_gemm_reuse(W.k.p, W.k.code, W.k.rows, W.k.cols, W.k.qp, W.k.ep, xr, N, pj_k_, c.kv_dim(), s)))
                gemv_dense_pre_q8(W.k, xr, q8x, N, pj_k_, c.kv_dim(), s);
            if (!(reuse_n && gpu::dense_gemm_reuse(W.v.p, W.v.code, W.v.rows, W.v.cols, W.v.qp, W.v.ep, xr, N, pj_v_, c.kv_dim(), s)))
                gemv_dense_pre_q8(W.v, xr, q8x, N, pj_v_, c.kv_dim(), s);
            if (!(reuse_n && gpu::dense_gemm_reuse(W.ix_qk.p, W.ix_qk.code, W.ix_qk.rows, W.ix_qk.cols, W.ix_qk.qp, W.ix_qk.ep, xr, N, pj_ix_, as_.ix_width(), s)))
                gemv_dense_pre_q8(W.ix_qk, xr, q8x, N, pj_ix_, as_.ix_width(), s);
        }
        const bool vm = verify_mode_ && max_ver_n_ > 0 && N <= kAttnVerifyMax;
        if (verify_mode_ && !vm) { err = max_ver_n_ == 0 ? "attn: verify buffers disabled" : "attn: a verify window holds at most 16 tokens"; return false; }
        if (!attn_run(as_, a.w, a.st, asc_, pj_q_, pj_k_, pj_v_, pj_ix_, N, pos0, pj_o_, s, err, opt_, vm ? &a.vb : nullptr)) return false;
        if (vm) { a.pending = true; pending_n_[il] = N; } else pos_[il] = pos0 + N;
        if (!(reuse_n && gpu::dense_gemm_fwht(W.o.p, W.o.code, W.o.rows, W.o.cols, W.o.qp, W.o.ep, pj_o_, N, y, D_, s))) {
            L::fwht128(pj_o_, pj_r_, N, c.q_dim(), s);
            gemv_dense(W.o, pj_r_, N, y, D_, s);
        }
        return true;
    }

    bool decode_graph_ok() const override { return m_ != nullptr && !verify_mode_ && dec_ok_; }
    void set_decode_active_blocks(int64_t active_blocks) override { decode_active_blocks_ = active_blocks; }

    // the position of the next decode token goes to the device (one 1-thread kernel); the host trackers move to the position after it
    bool set_decode_pos(int pos, cudaStream_t s, std::string& err) override {
        if (!m_ || pos < 0 || pos >= max_ctx_) { err = "set_decode_pos: position out of range (max_ctx " + std::to_string(max_ctx_) + ")"; return false; }
        if (radix_arena_.active()) {
            if (!radix_arena_.ensure_slot_writable_range(slot_, pos, 1, s, err)) return false;
        }
        attn_decode_set_pos(as_, dec_, pos, s);
        for (int il = base_; il < base_ + nl_ * T_; ++il) pos_[il] = pos + 1;
        return true;
    }

    // attn() for N = 1 at the device position: capturable (see q4_attn.hpp), the host position argument is gone
    bool attn_decode(int il, const float* x, const float* xr, float* y, cudaStream_t s, std::string& err) override {
        namespace L = strata::ling32::gpu;
        A& a = attn_[il + base_];
        if (!attn_state_present(a.st)) { err = "attn_decode: layer " + std::to_string(il) + " is not an attention layer"; return false; }
        const AttnLayer& W = m_->layers[il % nl_].attn;
        const Q4Cfg& c = m_->cfg;
        (void) x;
        const DevMat* const amats[4] = {&W.q, &W.k, &W.v, &W.ix_qk};
        const auto* q8x = prep_xr_q8(xr, 1, s, amats, 4);
        {
            q4kfd::ConcurrentScope conc(s, q8x != nullptr);
            gemv_dense_pre_q8(W.q, xr, q8x, 1, pj_q_, 2 * c.q_dim(), s);
            gemv_dense_pre_q8(W.k, xr, q8x, 1, pj_k_, c.kv_dim(), s);
            gemv_dense_pre_q8(W.v, xr, q8x, 1, pj_v_, c.kv_dim(), s);
            gemv_dense_pre_q8(W.ix_qk, xr, q8x, 1, pj_ix_, as_.ix_width(), s);
        }
        if (!attn_decode_dev(as_, a.w, a.st, asc_, dec_, pj_q_, pj_k_, pj_v_, pj_ix_, pj_o_, s, err, decode_active_blocks_)) return false;
        L::fwht128(pj_o_, pj_r_, 1, c.q_dim(), s);
        gemv_dense(W.o, pj_r_, 1, y, D_, s);
        return true;
    }

    void set_pass(int p) override { pass_ = p; }

    // ---- graph-capturable speculative windows (see q4_mixers.hpp)
    bool window_graph_ok(int n) const override { return m_ != nullptr && win_ok_ && n >= 1 && n <= max_ver_n_ && (n <= 4 || win_wide_ok_); }

    bool set_window_pos(int pos, int n, cudaStream_t s, std::string& err) override {
        if (!m_ || n < 1 || n > max_ver_n_ || pos < 0 || pos + n > max_ctx_) { err = "set_window_pos: out of range"; return false; }
        if (radix_arena_.active()) {
            if (!radix_arena_.ensure_slot_writable_range(slot_, pos, n, s, err)) return false;
        }
        attn_win_set_pos(as_, win_, pos, n, s);
        return true;
    }

    bool gdn_window(int il, const float* x, const float* xr, int n, float* y, cudaStream_t s, std::string& err) override {
        namespace L = strata::ling32::gpu;
        G& g = gdn_[il];
        if (!gdn_state_present(g.st)) { err = "gdn_window: layer " + std::to_string(il) + " is not a GDN layer"; return false; }
        const GdnLayer& W = m_->layers[il].gdn;
        const Q4Cfg& c = m_->cfg;
        const bool reuse_w = use_halo_ && n > d_gemv_nmax() && gpu::g_dense_tc_min_n > 0 && n >= gpu::g_dense_tc_min_n;
        const DevMat* const gmats[2] = {&W.qkv, &W.z};
        const auto* q8x = (reuse_w || !xr) ? nullptr : prep_xr_q8(xr, n, s, gmats, 2);
        // When reuse_w && !xr on gfx1103, ws->x1/xs is already pre-quantized by hc_inject_read_prefill_halo_bf16 AND both
        // W.qkv (64 blocks) & W.z (32 blocks >= z_target_s=32) run z_s=1 (single kernel, zero ws->part) -> 100% concurrent!
        const bool conc_wmma = reuse_w && !xr && halo_q4_is_gfx1103(device_) && (W.qkv.p != nullptr) && (W.z.p != nullptr) &&
                               (W.qkv.rows >= 4096) && (W.z.rows >= 4096);
        {
            q4kfd::ConcurrentScope conc(s, conc_wmma || (!reuse_w && q8x != nullptr));
            if (!(reuse_w && !xr && gpu::dense_gemm_reuse(W.qkv.p, W.qkv.code, W.qkv.rows, W.qkv.cols, W.qkv.qp, W.qkv.ep, nullptr, n, pj_qkv_, c.conv_dim(), s)))
                gemv_dense_pre_q8(W.qkv, xr, q8x, n, pj_qkv_, c.conv_dim(), s);
            if (!(reuse_w && gpu::dense_gemm_reuse(W.z.p, W.z.code, W.z.rows, W.z.cols, W.z.qp, W.z.ep, xr, n, pj_z_, c.val_dim(), s)))
                gemv_dense_pre_q8(W.z, xr, q8x, n, pj_z_, c.val_dim(), s);
            if (W.a_bf16 && W.b_bf16) {
                gpu::gemv_bf16_pair(W.a_bf16, W.b_bf16, gs_.hv, D_, x, n, pj_a_, pj_b_, s);
            } else if (n <= 16) {
                gpu::gemv_f32_pair(W.a, W.b, gs_.hv, D_, x, n, pj_a_, pj_b_, s);   // windows up to 16 rows: the same per-token arithmetic for every n
            } else {
                L::gemv_f32(W.a, gs_.hv, D_, x, n, pj_a_, s);
                L::gemv_f32(W.b, gs_.hv, D_, x, n, pj_b_, s);
            }
        }
        if (!gdn_verify(gs_, g.w, g.st, gsc_, g.vb, pj_qkv_, pj_z_, pj_a_, pj_b_, n, pj_y_, s, err)) return false;
        if (!(reuse_w && gpu::dense_gemm_fwht(W.out.p, W.out.code, W.out.rows, W.out.cols, W.out.qp, W.out.ep, pj_y_, n, y, D_, s))) {
            L::fwht128(pj_y_, pj_r_, n, c.val_dim(), s);
            gemv_dense(W.out, pj_r_, n, y, D_, s);
        }
        return true;
    }

    bool attn_window(int il, const float* x, const float* xr, int n, float* y, cudaStream_t s, std::string& err) override {
        namespace L = strata::ling32::gpu;
        A& a = attn_[il];
        if (!attn_state_present(a.st)) { err = "attn_window: layer " + std::to_string(il) + " is not an attention layer"; return false; }
        const AttnLayer& W = m_->layers[il].attn;
        const Q4Cfg& c = m_->cfg;
        (void) x;
        const bool reuse_w = use_halo_ && n > d_gemv_nmax() && gpu::g_dense_tc_min_n > 0 && n >= gpu::g_dense_tc_min_n;
        const DevMat* const amats[4] = {&W.q, &W.k, &W.v, &W.ix_qk};
        const auto* q8x = (reuse_w || !xr) ? nullptr : prep_xr_q8(xr, n, s, amats, 4);
        if (reuse_w && !xr) {
            // Note: W.k/W.v/W.ix_qk use z_s > 1 (2 dependent kernels: k_i8_dir_wire_lds -> k_sum_z via ws->part),
            // so never wrap split-K dense_gemm_reuse calls inside ConcurrentScope!
            if (!gpu::dense_gemm_reuse(W.q.p, W.q.code, W.q.rows, W.q.cols, W.q.qp, W.q.ep, nullptr, n, pj_q_, 2 * c.q_dim(), s))
                gemv_dense_pre_q8(W.q, xr, q8x, n, pj_q_, 2 * c.q_dim(), s);
            if (!gpu::dense_gemm_reuse(W.k.p, W.k.code, W.k.rows, W.k.cols, W.k.qp, W.k.ep, nullptr, n, pj_k_, c.kv_dim(), s))
                gemv_dense_pre_q8(W.k, xr, q8x, n, pj_k_, c.kv_dim(), s);
            if (!gpu::dense_gemm_reuse(W.v.p, W.v.code, W.v.rows, W.v.cols, W.v.qp, W.v.ep, nullptr, n, pj_v_, c.kv_dim(), s))
                gemv_dense_pre_q8(W.v, xr, q8x, n, pj_v_, c.kv_dim(), s);
            if (!gpu::dense_gemm_reuse(W.ix_qk.p, W.ix_qk.code, W.ix_qk.rows, W.ix_qk.cols, W.ix_qk.qp, W.ix_qk.ep, nullptr, n, pj_ix_, as_.ix_width(), s))
                gemv_dense_pre_q8(W.ix_qk, xr, q8x, n, pj_ix_, as_.ix_width(), s);
        } else {
            q4kfd::ConcurrentScope conc(s, !reuse_w && q8x != nullptr);
            gemv_dense_pre_q8(W.q, xr, q8x, n, pj_q_, 2 * c.q_dim(), s);
            if (!(reuse_w && gpu::dense_gemm_reuse(W.k.p, W.k.code, W.k.rows, W.k.cols, W.k.qp, W.k.ep, xr, n, pj_k_, c.kv_dim(), s)))
                gemv_dense_pre_q8(W.k, xr, q8x, n, pj_k_, c.kv_dim(), s);
            if (!(reuse_w && gpu::dense_gemm_reuse(W.v.p, W.v.code, W.v.rows, W.v.cols, W.v.qp, W.v.ep, xr, n, pj_v_, c.kv_dim(), s)))
                gemv_dense_pre_q8(W.v, xr, q8x, n, pj_v_, c.kv_dim(), s);
            if (!(reuse_w && gpu::dense_gemm_reuse(W.ix_qk.p, W.ix_qk.code, W.ix_qk.rows, W.ix_qk.cols, W.ix_qk.qp, W.ix_qk.ep, xr, n, pj_ix_, as_.ix_width(), s)))
                gemv_dense_pre_q8(W.ix_qk, xr, q8x, n, pj_ix_, as_.ix_width(), s);
        }
        if (!attn_window_dev(as_, a.w, a.st, asc_, win_, a.vb, n, pj_q_, pj_k_, pj_v_, pj_ix_, pj_o_, s, err)) return false;
        if (!(reuse_w && gpu::dense_gemm_fwht(W.o.p, W.o.code, W.o.rows, W.o.cols, W.o.qp, W.o.ep, pj_o_, n, y, D_, s))) {
            L::fwht128(pj_o_, pj_r_, n, c.q_dim(), s);
            gemv_dense(W.o, pj_r_, n, y, D_, s);
        }
        return true;
    }

    bool commit_window(int n, const int32_t* keep_dev, cudaStream_t s, std::string& err) override {   // slot 0 (and its Loop passes) only: the other slots have no verify buffers
        {
            q4kfd::ConcurrentScope conc(s);
            for (int il = 0; il < nl_ * T_; ++il) {
                if (gdn_state_present(gdn_[il].st)) {
                    if (!gdn_commit_dev(gs_, gdn_[il].w, gdn_[il].st, gsc_, gdn_[il].vb, n, keep_dev, s, err)) return false;
                }
            }
        }
        for (int il = 0; il < nl_ * T_; ++il) {
            if (attn_state_present(attn_[il].st)) {
                if (!attn_window_commit_dev(as_, attn_[il].w, attn_[il].st, win_, attn_[il].vb, n, keep_dev, s, err)) return false;
            }
        }
        return true;
    }

    void window_committed(int pos0, int n_keep) override {
        for (int il = 0; il < nl_ * T_; ++il) { pos_[il] = pos0 + n_keep; gdn_[il].pending = false; attn_[il].pending = false; }
    }

    bool set_window_tree_dev(const int32_t* pos0_dev, const int32_t* d_depth, int n, cudaStream_t s, std::string& err, int pos0_host = -1) override {
        if (!m_ || n < 1 || n > kGdnVerifyMax) { err = "set_window_tree_dev: out of range"; return false; }
        if (pos0_host >= 0) {
            if (pos0_host + n > max_ctx_) { err = "set_window_tree_dev: pos + n exceeds max_ctx"; return false; }
            if (radix_arena_.active()) {
                if (!radix_arena_.ensure_slot_writable_range(slot_, pos0_host, n, s, err)) return false;
            }
        }
        attn_win_set_tree_dev(as_, win_, pos0_dev, d_depth, n, s);
        return true;
    }

    bool gdn_window_tree(int il, const float* x, const float* xr, int n, const int32_t* d_parent, const int32_t* d_gdn_save, const int32_t* d_gdn_load, float* y, cudaStream_t s, std::string& err) override {
        namespace L = strata::ling32::gpu;
        G& g = gdn_[il];
        if (!gdn_state_present(g.st)) { err = "gdn_window_tree: layer " + std::to_string(il) + " is not a GDN layer"; return false; }
        const GdnLayer& W = m_->layers[il].gdn;
        const Q4Cfg& c = m_->cfg;
        const bool reuse_w = use_halo_ && n > d_gemv_nmax() && gpu::g_dense_tc_min_n > 0 && n >= gpu::g_dense_tc_min_n;
        const DevMat* const gmats[2] = {&W.qkv, &W.z};
        const auto* q8x = (reuse_w || !xr) ? nullptr : prep_xr_q8(xr, n, s, gmats, 2);
        const bool conc_wmma = reuse_w && !xr && halo_q4_is_gfx1103(device_) && (W.qkv.p != nullptr) && (W.z.p != nullptr) &&
                               (W.qkv.rows >= 4096) && (W.z.rows >= 4096);
        {
            q4kfd::ConcurrentScope conc(s, conc_wmma || (!reuse_w && q8x != nullptr));
            if (!(reuse_w && !xr && gpu::dense_gemm_reuse(W.qkv.p, W.qkv.code, W.qkv.rows, W.qkv.cols, W.qkv.qp, W.qkv.ep, nullptr, n, pj_qkv_, c.conv_dim(), s)))
                gemv_dense_pre_q8(W.qkv, xr, q8x, n, pj_qkv_, c.conv_dim(), s);
            if (!(reuse_w && gpu::dense_gemm_reuse(W.z.p, W.z.code, W.z.rows, W.z.cols, W.z.qp, W.z.ep, xr, n, pj_z_, c.val_dim(), s)))
                gemv_dense_pre_q8(W.z, xr, q8x, n, pj_z_, c.val_dim(), s);
            if (W.a_bf16 && W.b_bf16) gpu::gemv_bf16_pair(W.a_bf16, W.b_bf16, gs_.hv, D_, x, n, pj_a_, pj_b_, s);
            else if (n <= 16) gpu::gemv_f32_pair(W.a, W.b, gs_.hv, D_, x, n, pj_a_, pj_b_, s);
            else { L::gemv_f32(W.a, gs_.hv, D_, x, n, pj_a_, s); L::gemv_f32(W.b, gs_.hv, D_, x, n, pj_b_, s); }
        }
        if (!gdn_verify_tree(gs_, g.w, g.st, gsc_, g.vb, pj_qkv_, pj_z_, pj_a_, pj_b_, n, d_parent, d_gdn_save, d_gdn_load, pj_y_, s, err)) return false;
        if (!(reuse_w && gpu::dense_gemm_fwht(W.out.p, W.out.code, W.out.rows, W.out.cols, W.out.qp, W.out.ep, pj_y_, n, y, D_, s))) {
            L::fwht128(pj_y_, pj_r_, n, c.val_dim(), s);
            gemv_dense(W.out, pj_r_, n, y, D_, s);
        }
        return true;
    }

    bool attn_window_tree(int il, const float* x, const float* xr, int n, const int32_t* d_anc, float* y, cudaStream_t s, std::string& err) override {
        namespace L = strata::ling32::gpu;
        A& a = attn_[il];
        if (!attn_state_present(a.st)) { err = "attn_window_tree: layer " + std::to_string(il) + " is not an attention layer"; return false; }
        const AttnLayer& W = m_->layers[il].attn;
        const Q4Cfg& c = m_->cfg;
        (void) x;
        const bool reuse_w = use_halo_ && n > d_gemv_nmax() && gpu::g_dense_tc_min_n > 0 && n >= gpu::g_dense_tc_min_n;
        const DevMat* const amats[4] = {&W.q, &W.k, &W.v, &W.ix_qk};
        const auto* q8x = (reuse_w || !xr) ? nullptr : prep_xr_q8(xr, n, s, amats, 4);
        if (reuse_w && !xr) {
            if (!gpu::dense_gemm_reuse(W.q.p, W.q.code, W.q.rows, W.q.cols, W.q.qp, W.q.ep, nullptr, n, pj_q_, 2 * c.q_dim(), s))
                gemv_dense_pre_q8(W.q, xr, q8x, n, pj_q_, 2 * c.q_dim(), s);
            if (!gpu::dense_gemm_reuse(W.k.p, W.k.code, W.k.rows, W.k.cols, W.k.qp, W.k.ep, nullptr, n, pj_k_, c.kv_dim(), s))
                gemv_dense_pre_q8(W.k, xr, q8x, n, pj_k_, c.kv_dim(), s);
            if (!gpu::dense_gemm_reuse(W.v.p, W.v.code, W.v.rows, W.v.cols, W.v.qp, W.v.ep, nullptr, n, pj_v_, c.kv_dim(), s))
                gemv_dense_pre_q8(W.v, xr, q8x, n, pj_v_, c.kv_dim(), s);
            if (!gpu::dense_gemm_reuse(W.ix_qk.p, W.ix_qk.code, W.ix_qk.rows, W.ix_qk.cols, W.ix_qk.qp, W.ix_qk.ep, nullptr, n, pj_ix_, as_.ix_width(), s))
                gemv_dense_pre_q8(W.ix_qk, xr, q8x, n, pj_ix_, as_.ix_width(), s);
        } else {
            q4kfd::ConcurrentScope conc(s, !reuse_w && q8x != nullptr);
            gemv_dense_pre_q8(W.q, xr, q8x, n, pj_q_, 2 * c.q_dim(), s);
            if (!(reuse_w && gpu::dense_gemm_reuse(W.k.p, W.k.code, W.k.rows, W.k.cols, W.k.qp, W.k.ep, xr, n, pj_k_, c.kv_dim(), s)))
                gemv_dense_pre_q8(W.k, xr, q8x, n, pj_k_, c.kv_dim(), s);
            if (!(reuse_w && gpu::dense_gemm_reuse(W.v.p, W.v.code, W.v.rows, W.v.cols, W.v.qp, W.v.ep, xr, n, pj_v_, c.kv_dim(), s)))
                gemv_dense_pre_q8(W.v, xr, q8x, n, pj_v_, c.kv_dim(), s);
            if (!(reuse_w && gpu::dense_gemm_reuse(W.ix_qk.p, W.ix_qk.code, W.ix_qk.rows, W.ix_qk.cols, W.ix_qk.qp, W.ix_qk.ep, xr, n, pj_ix_, as_.ix_width(), s)))
                gemv_dense_pre_q8(W.ix_qk, xr, q8x, n, pj_ix_, as_.ix_width(), s);
        }
        if (!attn_window_tree_dev(as_, a.w, a.st, asc_, win_, a.vb, n, d_anc, pj_q_, pj_k_, pj_v_, pj_ix_, pj_o_, s, err)) return false;
        if (!(reuse_w && gpu::dense_gemm_fwht(W.o.p, W.o.code, W.o.rows, W.o.cols, W.o.qp, W.o.ep, pj_o_, n, y, D_, s))) {
            L::fwht128(pj_o_, pj_r_, n, c.q_dim(), s);
            gemv_dense(W.o, pj_r_, n, y, D_, s);
        }
        return true;
    }

    bool commit_window_tree(int n, const int32_t* d_win_slots, const int32_t* keep_dev, cudaStream_t s, std::string& err) override {
        {
            q4kfd::ConcurrentScope conc(s);
            for (int il = 0; il < nl_ * T_; ++il) {
                if (gdn_state_present(gdn_[il].st)) {
                    if (!gdn_commit_tree_dev(gs_, gdn_[il].w, gdn_[il].st, gsc_, gdn_[il].vb, n, d_win_slots, keep_dev, s, err)) return false;
                }
            }
        }
        for (int il = 0; il < nl_ * T_; ++il) {
            if (attn_state_present(attn_[il].st)) {
                if (!attn_window_commit_tree_dev(as_, attn_[il].w, attn_[il].st, asc_, win_, attn_[il].vb, n, d_win_slots, keep_dev, s, err)) return false;
            }
        }
        return true;
    }

    void sync_gdn_pos(int pos) override {
        for (int il = base_; il < base_ + nl_ * T_; ++il)
            if (gdn_state_present(gdn_[il].st)) { pos_[il] = pos; gdn_[il].pending = false; }
    }

    void checkpoint() override { verify_mode_ = true; }

    bool rollback(int pos0, int n_keep, std::string& err) override {
        cudaDeviceSynchronize();   // the engine's stream is not ours: order the commit after its work (rollback has no stream argument)
        for (int il = 0; il < nl_ * T_; ++il) {   // slot 0 only (MTP)
            G& g = gdn_[il];
            if (g.pending) {
                if (n_keep > g.vb.n) { err = "rollback: n_keep exceeds the window"; return false; }
                if (!gdn_commit(gs_, g.w, g.st, gsc_, g.vb, n_keep, own_, err)) return false;
                g.pending = false;
                pos_[il] = pos0 + n_keep;
            }
            A& a = attn_[il];
            if (a.pending) {
                if (n_keep > a.vb.n) { err = "rollback: n_keep exceeds the window"; return false; }
                if (!attn_rollback(as_, a.w, a.st, asc_, a.vb, n_keep, own_, err, opt_)) return false;
                a.pending = false;
                pos_[il] = pos0 + n_keep;
            }
        }
        cudaDeviceSynchronize();
        verify_mode_ = false;
        return true;
    }

    // STRATA_RDNA23: stream-ordered rollback on caller's non-null stream without cudaDeviceSynchronize()
    bool rollback_on_stream(int pos0, int n_keep, cudaStream_t s, std::string& err) override {
        for (int il = 0; il < nl_ * T_; ++il) {   // slot 0 only (MTP)
            G& g = gdn_[il];
            if (g.pending) {
                if (n_keep > g.vb.n) { err = "rollback: n_keep exceeds the window"; return false; }
                if (!gdn_commit(gs_, g.w, g.st, gsc_, g.vb, n_keep, s, err)) return false;
                g.pending = false;
                pos_[il] = pos0 + n_keep;
            }
            A& a = attn_[il];
            if (a.pending) {
                if (n_keep > a.vb.n) { err = "rollback: n_keep exceeds the window"; return false; }
                if (!attn_rollback(as_, a.w, a.st, asc_, a.vb, n_keep, s, err, opt_)) return false;
                a.pending = false;
                pos_[il] = pos0 + n_keep;
            }
        }
        verify_mode_ = false;
        return true;
    }

    size_t state_bytes() const override { return arena_bytes_ + static_cast<size_t>(radix_arena_.pool_bytes()); }
    bool ensure_ctx(int cells, std::string& err) override {
        if (radix_arena_.active()) {
            if (!radix_arena_.ensure_slot_cells(slot_, cells, own_, err)) return false;
        }
        return true;
    }

    KvArenaStats kv_arena_stats() const override {
        KvArenaStats st;
        st.paged = radix_arena_.active();
        st.kv_fmt = kv_fmt_;
        if (radix_arena_.active()) {
            st.used_pages = radix_arena_.used_pages();
            st.free_pages = radix_arena_.free_pages();
            st.max_pages = radix_arena_.max_pages();
            st.kv_pool_bytes = radix_arena_.pool_bytes();
        }
        st.gdn_state_bytes = gdn_arena_bytes_;
        st.scratch_bytes = arena_bytes_ > gdn_arena_bytes_ ? (arena_bytes_ - gdn_arena_bytes_) : 0;
        return st;
    }

    uint32_t slot_kv_pages(int k) const override {
        if (k < 0 || k >= S_) return 0;
        if (radix_arena_.active()) return radix_arena_.slot_pages(k);
        if (attn_layers_.empty()) return 0;
        const int p = pos_[attn_layers_[0] + k * nl_ * T_];
        return static_cast<uint32_t>((std::max(p, 0) + 63) / 64);
    }

    bool ensure_slot_writable(int k, int pos0, int n, cudaStream_t s, std::string& err) override {
        if (!radix_arena_.active()) return true;
        return radix_arena_.ensure_slot_writable_range(k, pos0, n, s, err);
    }

    bool batch_kfd_replay_ok() const override { return use_batched_; }

    bool prepare_batch_kfd(int B, const int* slots_of, const int* pos_of, cudaStream_t s, std::string& err) override {
        if (!use_batched_ || B < 1 || B > maxn_) { err = "prepare_batch_kfd: invalid B"; return false; }
        for (int r = 0; r < B; ++r) {
            const int k = slots_of[r];
            if (k < 0 || k >= S_) { err = "prepare_batch_kfd: invalid slot"; return false; }
            for (int il : attn_layers_) {
                const int sl = il + k * nl_ * T_;
                if (pos_of[r] != pos_[sl]) {
                    err = "prepare_batch_kfd: slot " + std::to_string(k) + " position " + std::to_string(pos_of[r]) +
                          " does not continue layer " + std::to_string(il) + " at " + std::to_string(pos_[sl]);
                    return false;
                }
            }
            if (radix_arena_.active() && !radix_arena_.ensure_slot_writable_range(k, pos_of[r], 1, s, err)) {
                return false;
            }
        }
        return true;
    }

    void batch_committed(const int* slots_of, const int* pos_of, int B) override {
        for (int r = 0; r < B; ++r) {
            const int base = slots_of[r] * nl_ * T_;
            const int next_p = pos_of[r] + 1;
            for (int il = 0; il < nl_; ++il) {
                pos_[base + il] = next_p;
            }
        }
    }

    int batch_topk_regime(int B, const int* pos_of) const override {
        static const bool old = std::getenv("STRATA_TOPK_OLD") != nullptr;
        static const bool stream_wide = [] {
            const char* v = std::getenv("STRATA_TOPK_STREAM");
            return v == nullptr || v[0] != '0';
        }();
        static const int64_t reg_min = [] {
            const char* v = std::getenv("STRATA_TOPK_REG_MIN_BLOCKS");
            return v != nullptr ? static_cast<int64_t>(std::atoll(v)) : static_cast<int64_t>(7168);
        }();
        int64_t max_active = 1;
        for (int r = 0; r < B; ++r) {
            const int64_t act = static_cast<int64_t>(pos_of[r] + 1) / as_.ixb + 1;
            if (act > max_active) max_active = act;
        }
        const int64_t reach = max_active < asc_.max_blocks ? max_active : static_cast<int64_t>(asc_.max_blocks);
        if (old || reach < reg_min) return 0;                  // block_topk_ref
        if (reach > 1024 * 66 || (stream_wide && reach > 22528)) return 1;  // block_topk_wide_kernel
        if (reach <= 1024 * 33) return 2;                      // block_topk_reg_kernel<33>
        return 3;                                              // block_topk_reg_kernel<66>
    }

    bool truncate_slot(int k, int new_pos, cudaStream_t s, uint32_t& freed_pages, std::string& err) override {
        freed_pages = 0;
        if (!m_ || k < 0 || k >= S_) { err = "truncate_slot: invalid slot"; return false; }
        if (new_pos < 0 || new_pos > max_ctx_) { err = "truncate_slot: new_pos out of range"; return false; }
        if (radix_arena_.active()) {
            if (!radix_arena_.truncate_slot(k, new_pos, s, err, &freed_pages)) return false;
        }
        const int lo = k * nl_ * T_, hi = lo + nl_ * T_;
        for (int i = lo; i < hi; ++i) {
            pos_[i] = new_pos;
            gdn_[i].pending = false;
            gdn_[i].vb.n = 0;
            attn_[i].pending = false;
            attn_[i].vb.n = 0;
            if (new_pos == 0) {
                if (gdn_state_present(gdn_[i].st)) gdn_state_reset(gs_, gdn_[i].st, s);
                if (attn_state_present(attn_[i].st)) attn_state_reset(as_, attn_[i].st, s);
            }
        }
        MX_CK(cudaStreamSynchronize(s), err);
        if (k == 0) verify_mode_ = false;
        return true;
    }

    static int attn_state_pool_ptrs(const AttnState& st, uint8_t* ptrs[4]) {
        if (st.kv_fmt == kKvFp16) {
            ptrs[0] = reinterpret_cast<uint8_t*>(st.k_pool);
            ptrs[1] = reinterpret_cast<uint8_t*>(st.v_pool);
            return 2;
        }
        if (st.kv_fmt == kKvInt8 || st.kv_fmt == kKvFp8) {
            ptrs[0] = reinterpret_cast<uint8_t*>(st.k_q);
            ptrs[1] = reinterpret_cast<uint8_t*>(st.v_q);
            ptrs[2] = reinterpret_cast<uint8_t*>(st.k_scale);
            ptrs[3] = reinterpret_cast<uint8_t*>(st.v_scale);
            return 4;
        }
        if (st.kv_fmt == kKvQ4) {
            ptrs[0] = st.k_q4;
            ptrs[1] = st.v_q4;
            return 2;
        }
        ptrs[0] = reinterpret_cast<uint8_t*>(st.k_q);
        ptrs[1] = reinterpret_cast<uint8_t*>(st.k_scale);
        ptrs[2] = st.v_q4;
        return 3;
    }

    bool fork_slot(int src, int dst, int src_pos, cudaStream_t s, uint32_t& shared_pages, std::string& err) override {
        shared_pages = 0;
        if (!m_ || src < 0 || src >= S_ || dst < 0 || dst >= S_ || src == dst) {
            err = "fork_slot: invalid src/dst slot";
            return false;
        }
        if (src_pos < 0 || src_pos > max_ctx_) {
            err = "fork_slot: src_pos out of range";
            return false;
        }
        if (radix_arena_.active()) {
            if (!radix_arena_.fork_slot(src, dst, s, err, &shared_pages)) return false;
        } else {
            shared_pages = static_cast<uint32_t>((src_pos + 63) / 64);
        }
        const size_t gdn_hb = gdn_hist_bytes(gs_);
        for (int il : gdn_layers_) {
            const int s_idx = il + src * nl_ * T_;
            const int d_idx = il + dst * nl_ * T_;
            const GdnState& sg = gdn_[s_idx].st;
            GdnState& dg = gdn_[d_idx].st;
            if (use_gdn_bf16_) {
                MX_CK(cudaMemcpyAsync(dg.S_bf16, sg.S_bf16, gdn_st_bytes_per_layer_, cudaMemcpyDeviceToDevice, s), err);
            } else {
                MX_CK(cudaMemcpyAsync(dg.S, sg.S, gdn_st_bytes_per_layer_, cudaMemcpyDeviceToDevice, s), err);
            }
            MX_CK(cudaMemcpyAsync(dg.hist, sg.hist, gdn_hb, cudaMemcpyDeviceToDevice, s), err);
            pos_[d_idx] = src_pos;
            gdn_[d_idx].pending = false;
            gdn_[d_idx].vb.n = 0;
        }
        const size_t max_blocks = static_cast<size_t>(max_ctx_) / 4;
        const size_t copy_blocks = src_pos > 0 ? std::min<size_t>(max_blocks + 1, static_cast<size_t>(src_pos / 4) + 2) : 0;
        KvPoolSpec sp[4];
        const int np = attn_kv_pool_specs(as_, max_ctx_, sp);
        for (int il : attn_layers_) {
            const int s_idx = il + src * nl_ * T_;
            const int d_idx = il + dst * nl_ * T_;
            const AttnState& sa = attn_[s_idx].st;
            AttnState& da = attn_[d_idx].st;
            if (src_pos == 0) {
                attn_state_reset(as_, da, s);
            } else {
                MX_CK(cudaMemcpyAsync(da.ix_tail, sa.ix_tail, static_cast<size_t>(3 * as_.ixd) * sizeof(float), cudaMemcpyDeviceToDevice, s), err);
                MX_CK(cudaMemcpyAsync(da.ix_dead, sa.ix_dead, static_cast<size_t>(as_.ixd) * sizeof(float), cudaMemcpyDeviceToDevice, s), err);
                MX_CK(cudaMemcpyAsync(da.ix_block_pos, sa.ix_block_pos, sizeof(int32_t), cudaMemcpyDeviceToDevice, s), err);
                MX_CK(cudaMemcpyAsync(da.ix_pooled, sa.ix_pooled, copy_blocks * static_cast<size_t>(as_.ixd) * sizeof(float), cudaMemcpyDeviceToDevice, s), err);
                if (sa.ix_i8 && da.ix_i8 && sa.ix_env && da.ix_env) {
                    const size_t n_sb = (max_blocks + 16) / 16 + 1;
                    MX_CK(cudaMemcpyAsync(da.ix_i8, sa.ix_i8, (max_blocks + 1) * 132u, cudaMemcpyDeviceToDevice, s), err);
                    MX_CK(cudaMemcpyAsync(da.ix_env, sa.ix_env, n_sb * 260u, cudaMemcpyDeviceToDevice, s), err);
                }
                if (!radix_arena_.active()) {
                    uint8_t *sp_ptrs[4] = {}, *dp_ptrs[4] = {};
                    attn_state_pool_ptrs(sa, sp_ptrs);
                    attn_state_pool_ptrs(da, dp_ptrs);
                    const uint64_t n_cells = static_cast<uint64_t>((src_pos + 63) / 64) * 64ull;
                    for (int j = 0; j < np; ++j) {
                        MX_CK(cudaMemcpyAsync(dp_ptrs[j], sp_ptrs[j], static_cast<size_t>(sp[j].per_cell * n_cells), cudaMemcpyDeviceToDevice, s), err);
                    }
                }
            }
            pos_[d_idx] = src_pos;
            attn_[d_idx].pending = false;
            attn_[d_idx].vb.n = 0;
        }
        MX_CK(cudaStreamSynchronize(s), err);
        if (dst == 0) verify_mode_ = false;
        return true;
    }

    void set_slot_pos(int k, int pos) override {
        if (!m_ || k < 0 || k >= S_) return;
        const int lo = k * nl_ * T_, hi = lo + nl_ * T_;
        for (int i = lo; i < hi; ++i) {
            pos_[i] = pos;
            gdn_[i].pending = false;
            gdn_[i].vb.n = 0;
            attn_[i].pending = false;
            attn_[i].vb.n = 0;
        }
        if (k == 0) verify_mode_ = false;
    }

    GdnSlotLayout gdn_slot_layout() const override {
        GdnSlotLayout l;
        l.gdn_dtype = use_gdn_bf16_ ? 1u : 0u;
        l.n_gdn_layers = static_cast<uint32_t>(gdn_layers_.size());
        l.n_attn_layers = static_cast<uint32_t>(attn_layers_.size());
        l.gdn_state_bytes = gdn_st_bytes_per_layer_;
        l.gdn_hist_bytes = gdn_hist_bytes(gs_);
        l.ix_tail_bytes = static_cast<uint64_t>(3 * as_.ixd + as_.ixd) * sizeof(float) + 16u;
        l.ixd = as_.ixd;
        return l;
    }

    bool gdn_slot_spans(int k, GdnSlotSpan* gdn_out, size_t gdn_cap, size_t& gdn_n,
                        GdnSlotSpan* ix_out, size_t ix_cap, size_t& ix_n, std::string& err) const override {
        gdn_n = 0;
        ix_n = 0;
        if (!m_ || k < 0 || k >= S_) { err.assign("gdn_slot_spans: invalid slot"); return false; }
        const size_t need_g = gdn_layers_.size() * 2u;
        const size_t need_i = attn_layers_.size() * 4u;
        if (need_g > gdn_cap || need_i > ix_cap || (need_g > 0 && !gdn_out) || (need_i > 0 && !ix_out)) {
            err.assign("gdn_slot_spans: output span buffer too small");
            return false;
        }
        const size_t hb = gdn_hist_bytes(gs_);
        for (int il : gdn_layers_) {
            const GdnState& st = gdn_[il + k * nl_ * T_].st;
            void* sptr = use_gdn_bf16_ ? static_cast<void*>(st.S_bf16) : static_cast<void*>(st.S);
            gdn_out[gdn_n++] = GdnSlotSpan{sptr, static_cast<uint64_t>(gdn_st_bytes_per_layer_)};
            gdn_out[gdn_n++] = GdnSlotSpan{st.hist, static_cast<uint64_t>(hb)};
        }
        const size_t tail_b = static_cast<size_t>(3 * as_.ixd) * sizeof(float);
        const size_t dead_b = static_cast<size_t>(as_.ixd) * sizeof(float);
        for (int il : attn_layers_) {
            const AttnState& st = attn_[il + k * nl_ * T_].st;
            ix_out[ix_n++] = GdnSlotSpan{st.ix_tail, static_cast<uint64_t>(tail_b)};
            ix_out[ix_n++] = GdnSlotSpan{st.ix_dead, static_cast<uint64_t>(dead_b)};
            ix_out[ix_n++] = GdnSlotSpan{st.ix_block_pos, static_cast<uint64_t>(sizeof(int32_t))};
            ix_out[ix_n++] = GdnSlotSpan{nullptr, static_cast<uint64_t>(16u - sizeof(int32_t))};
        }
        return true;
    }

    bool export_gdn_slot(int k, void* gdn_dst, void* ix_dst, cudaStream_t s, std::string& err) const override {
        if (!m_ || k < 0 || k >= S_) { err = "export_gdn_slot: invalid slot"; return false; }
        auto* gp = static_cast<uint8_t*>(gdn_dst);
        const size_t hb = gdn_hist_bytes(gs_);
        for (int il : gdn_layers_) {
            const GdnState& st = gdn_[il + k * nl_ * T_].st;
            const void* sptr = use_gdn_bf16_ ? static_cast<const void*>(st.S_bf16) : static_cast<const void*>(st.S);
            MX_CK(cudaMemcpyAsync(gp, sptr, gdn_st_bytes_per_layer_, cudaMemcpyDeviceToHost, s), err);
            gp += gdn_st_bytes_per_layer_;
            MX_CK(cudaMemcpyAsync(gp, st.hist, hb, cudaMemcpyDeviceToHost, s), err);
            gp += hb;
        }
        auto* ip = static_cast<uint8_t*>(ix_dst);
        const size_t tail_b = static_cast<size_t>(3 * as_.ixd) * sizeof(float);
        const size_t dead_b = static_cast<size_t>(as_.ixd) * sizeof(float);
        for (int il : attn_layers_) {
            const AttnState& st = attn_[il + k * nl_ * T_].st;
            MX_CK(cudaMemcpyAsync(ip, st.ix_tail, tail_b, cudaMemcpyDeviceToHost, s), err);
            ip += tail_b;
            MX_CK(cudaMemcpyAsync(ip, st.ix_dead, dead_b, cudaMemcpyDeviceToHost, s), err);
            ip += dead_b;
            std::memset(ip, 0, 16);
            MX_CK(cudaMemcpyAsync(ip, st.ix_block_pos, sizeof(int32_t), cudaMemcpyDeviceToHost, s), err);
            ip += 16;
        }
        MX_CK(cudaStreamSynchronize(s), err);
        return true;
    }

    bool import_gdn_slot(int k, const void* gdn_src, const void* ix_src, int pos, cudaStream_t s, std::string& err) override {
        if (!m_ || k < 0 || k >= S_) { err = "import_gdn_slot: invalid slot"; return false; }
        if (pos < 0 || pos > max_ctx_) { err = "import_gdn_slot: pos out of range"; return false; }
        const auto* gp = static_cast<const uint8_t*>(gdn_src);
        const size_t hb = gdn_hist_bytes(gs_);
        for (int il : gdn_layers_) {
            const int idx = il + k * nl_ * T_;
            GdnState& st = gdn_[idx].st;
            void* sptr = use_gdn_bf16_ ? static_cast<void*>(st.S_bf16) : static_cast<void*>(st.S);
            MX_CK(cudaMemcpyAsync(sptr, gp, gdn_st_bytes_per_layer_, cudaMemcpyHostToDevice, s), err);
            gp += gdn_st_bytes_per_layer_;
            MX_CK(cudaMemcpyAsync(st.hist, gp, hb, cudaMemcpyHostToDevice, s), err);
            gp += hb;
            pos_[idx] = pos;
            gdn_[idx].pending = false;
            gdn_[idx].vb.n = 0;
        }
        const auto* ip = static_cast<const uint8_t*>(ix_src);
        const size_t tail_b = static_cast<size_t>(3 * as_.ixd) * sizeof(float);
        const size_t dead_b = static_cast<size_t>(as_.ixd) * sizeof(float);
        for (int il : attn_layers_) {
            const int idx = il + k * nl_ * T_;
            AttnState& st = attn_[idx].st;
            MX_CK(cudaMemcpyAsync(st.ix_tail, ip, tail_b, cudaMemcpyHostToDevice, s), err);
            ip += tail_b;
            MX_CK(cudaMemcpyAsync(st.ix_dead, ip, dead_b, cudaMemcpyHostToDevice, s), err);
            ip += dead_b;
            MX_CK(cudaMemcpyAsync(st.ix_block_pos, ip, sizeof(int32_t), cudaMemcpyHostToDevice, s), err);
            ip += 16;
            pos_[idx] = pos;
            attn_[idx].pending = false;
            attn_[idx].vb.n = 0;
        }
        MX_CK(cudaStreamSynchronize(s), err);
        if (k == 0) verify_mode_ = false;
        return true;
    }

    KvSlotLayout kv_slot_layout() const override {
        KvSlotLayout l;
        l.kv_fmt = kv_fmt_;
        l.n_attn_layers = static_cast<uint32_t>(attn_layers_.size());
        l.page_tokens = StrixRadixPagedArena::kTokensPerPage;
        l.ixd = as_.ixd;
        l.paged = radix_arena_.active();
        KvPoolSpec sp[4];
        const int np = attn_kv_pool_specs(as_, max_ctx_, sp);
        l.n_pools_per_layer = static_cast<uint32_t>(np);
        uint64_t per_layer_kv = 0;
        for (int j = 0; j < np; ++j) {
            l.pool_macro_bytes[j] = sp[j].per_cell * l.page_tokens;
            per_layer_kv += l.pool_macro_bytes[j];
        }
        l.kv_page_bytes = static_cast<uint32_t>(per_layer_kv * l.n_attn_layers);
        l.ix_page_bytes = static_cast<uint32_t>(StrixRadixPagedArena::kQsaPagesPerMacro * static_cast<uint32_t>(as_.ixd) * sizeof(float) * l.n_attn_layers);
        const uint32_t raw = l.kv_page_bytes + l.ix_page_bytes;
        l.record_stride = (raw + 4095u) & ~4095u;
        return l;
    }

    bool export_kv_pages(int k, uint32_t from_page, uint32_t n_pages, void* host_records, uint32_t record_stride,
                         cudaStream_t s, std::string& err) const override {
        if (!m_ || k < 0 || k >= S_) { err = "export_kv_pages: invalid slot"; return false; }
        const KvSlotLayout lay = kv_slot_layout();
        if (record_stride < lay.kv_page_bytes + lay.ix_page_bytes) {
            err = "export_kv_pages: record_stride too small";
            return false;
        }
        const auto& pt_host = radix_arena_.page_table_host(k);
        if (radix_arena_.active() && from_page + n_pages > pt_host.size()) {
            err = "export_kv_pages: requested page range exceeds slot mapped pages";
            return false;
        }
        const size_t ix_chunk = static_cast<size_t>(StrixRadixPagedArena::kQsaPagesPerMacro) * static_cast<size_t>(as_.ixd) * sizeof(float);
        for (uint32_t idx = 0; idx < n_pages; ++idx) {
            const uint32_t logical_p = from_page + idx;
            const uint32_t pid = radix_arena_.active() ? pt_host[logical_p] : logical_p;
            auto* rec = static_cast<uint8_t*>(host_records) + static_cast<size_t>(idx) * record_stride;
            size_t off = 0;
            for (size_t a = 0; a < attn_layers_.size(); ++a) {
                if (radix_arena_.active()) {
                    uint8_t* const* pools = radix_arena_.layer_pools(static_cast<int>(a));
                    for (uint32_t j = 0; j < lay.n_pools_per_layer; ++j) {
                        const size_t chunk = static_cast<size_t>(lay.pool_macro_bytes[j]);
                        MX_CK(cudaMemcpyAsync(rec + off, pools[j] + static_cast<size_t>(pid) * chunk, chunk, cudaMemcpyDeviceToHost, s), err);
                        off += chunk;
                    }
                } else {
                    const AttnState& st = attn_[attn_layers_[a] + k * nl_ * T_].st;
                    uint8_t* ptrs[4] = {};
                    attn_state_pool_ptrs(st, ptrs);
                    for (uint32_t j = 0; j < lay.n_pools_per_layer; ++j) {
                        const size_t chunk = static_cast<size_t>(lay.pool_macro_bytes[j]);
                        MX_CK(cudaMemcpyAsync(rec + off, ptrs[j] + static_cast<size_t>(pid) * chunk, chunk, cudaMemcpyDeviceToHost, s), err);
                        off += chunk;
                    }
                }
            }
            for (size_t a = 0; a < attn_layers_.size(); ++a) {
                const AttnState& st = attn_[attn_layers_[a] + k * nl_ * T_].st;
                const float* ix_src = st.ix_pooled + static_cast<size_t>(logical_p) * StrixRadixPagedArena::kQsaPagesPerMacro * static_cast<size_t>(as_.ixd);
                MX_CK(cudaMemcpyAsync(rec + off, ix_src, ix_chunk, cudaMemcpyDeviceToHost, s), err);
                off += ix_chunk;
            }
            if (off < record_stride) std::memset(rec + off, 0, record_stride - off);
        }
        MX_CK(cudaStreamSynchronize(s), err);
        return true;
    }

    bool alloc_kv_slot_pages(int k, uint32_t n_pages, cudaStream_t s, std::string& err) override {
        if (!m_ || k < 0 || k >= S_) { err = "alloc_kv_slot_pages: invalid slot"; return false; }
        if (!radix_arena_.active()) {
            if (static_cast<int>(n_pages * StrixRadixPagedArena::kTokensPerPage) > max_ctx_) {
                err = "OOM_KV_PAGES pages exceeds max_ctx";
                return false;
            }
            return true;
        }
        return radix_arena_.alloc_slot_pages(k, n_pages, s, err);
    }

    bool import_kv_pages(int k, uint32_t from_page, uint32_t n_pages, const void* host_records, uint32_t record_stride,
                         cudaStream_t s, std::string& err) override {
        if (!m_ || k < 0 || k >= S_) { err = "import_kv_pages: invalid slot"; return false; }
        const KvSlotLayout lay = kv_slot_layout();
        if (record_stride < lay.kv_page_bytes + lay.ix_page_bytes) {
            err = "import_kv_pages: record_stride too small";
            return false;
        }
        const auto& pt_host = radix_arena_.page_table_host(k);
        if (radix_arena_.active() && from_page + n_pages > pt_host.size()) {
            err = "import_kv_pages: requested page range exceeds slot mapped pages";
            return false;
        }
        const size_t ix_chunk = static_cast<size_t>(StrixRadixPagedArena::kQsaPagesPerMacro) * static_cast<size_t>(as_.ixd) * sizeof(float);
        for (uint32_t idx = 0; idx < n_pages; ++idx) {
            const uint32_t logical_p = from_page + idx;
            const uint32_t pid = radix_arena_.active() ? pt_host[logical_p] : logical_p;
            const auto* rec = static_cast<const uint8_t*>(host_records) + static_cast<size_t>(idx) * record_stride;
            size_t off = 0;
            for (size_t a = 0; a < attn_layers_.size(); ++a) {
                if (radix_arena_.active()) {
                    uint8_t* const* pools = radix_arena_.layer_pools(static_cast<int>(a));
                    for (uint32_t j = 0; j < lay.n_pools_per_layer; ++j) {
                        const size_t chunk = static_cast<size_t>(lay.pool_macro_bytes[j]);
                        MX_CK(cudaMemcpyAsync(pools[j] + static_cast<size_t>(pid) * chunk, rec + off, chunk, cudaMemcpyHostToDevice, s), err);
                        off += chunk;
                    }
                } else {
                    AttnState& st = attn_[attn_layers_[a] + k * nl_ * T_].st;
                    uint8_t* ptrs[4] = {};
                    attn_state_pool_ptrs(st, ptrs);
                    for (uint32_t j = 0; j < lay.n_pools_per_layer; ++j) {
                        const size_t chunk = static_cast<size_t>(lay.pool_macro_bytes[j]);
                        MX_CK(cudaMemcpyAsync(ptrs[j] + static_cast<size_t>(pid) * chunk, rec + off, chunk, cudaMemcpyHostToDevice, s), err);
                        off += chunk;
                    }
                }
            }
            for (size_t a = 0; a < attn_layers_.size(); ++a) {
                AttnState& st = attn_[attn_layers_[a] + k * nl_ * T_].st;
                float* ix_dst = st.ix_pooled + static_cast<size_t>(logical_p) * StrixRadixPagedArena::kQsaPagesPerMacro * static_cast<size_t>(as_.ixd);
                MX_CK(cudaMemcpyAsync(ix_dst, rec + off, ix_chunk, cudaMemcpyHostToDevice, s), err);
                off += ix_chunk;
            }
        }
        MX_CK(cudaStreamSynchronize(s), err);
        return true;
    }

    bool refresh_ix_after_load(int k, int pos, bool restore_dead_slot, cudaStream_t s, std::string& err) override {
        if (!m_ || k < 0 || k >= S_) { err = "refresh_ix_after_load: invalid slot"; return false; }
        if (restore_dead_slot && pos > 0) {
            const size_t b = static_cast<size_t>(pos) / static_cast<size_t>(as_.ixb);
            if (b <= static_cast<size_t>(max_ctx_) / 4) {
                for (int il : attn_layers_) {
                    AttnState& st = attn_[il + k * nl_ * T_].st;
                    MX_CK(cudaMemcpyAsync(st.ix_pooled + b * static_cast<size_t>(as_.ixd), st.ix_dead,
                                          static_cast<size_t>(as_.ixd) * sizeof(float), cudaMemcpyDeviceToDevice, s), err);
                }
            }
        }
        MX_CK(cudaStreamSynchronize(s), err);
        return true;
    }

private:
    struct G { GdnWeights w; GdnState st; GdnVerifyBuf vb; bool pending = false; };
    struct A { AttnWeights w; AttnState st; AttnVerifyBuf vb; bool pending = false; };

    // Quantize xr [N, D_] into the shared Q8_1 scratch once when >= 2 projections share xr via Q8 v_dot4.
    const strata::ling32::gpu::Q8Blk* prep_xr_q8(const float* xr, int N, cudaStream_t s, const DevMat* const* mats, int nm) const {
        if (N < 1 || N > 16 || N > d_gemv_nmax() || (D_ & 255) != 0 || D_ > 8192 || !gpu::halo_dense_q8_ready()) return nullptr;
        int hits = 0;
        for (int i = 0; i < nm; ++i) {
            if (mats[i] && mats[i]->cols == D_ && gemv_dense_can_pre_q8(*mats[i], N)) ++hits;
        }
        if (hits < 2) return nullptr;
        auto* buf = gpu::halo_dense_q8_buf();
        strata::ling32::gpu::quant_q8(xr, buf, N, D_, false, s);
        return buf;
    }

    // a non-null stream for the commit / rollback kernels (the native indexer refuses the default stream); synchronised by rollback() itself
    cudaStream_t rb_stream() {
        if (!rb_stream_) cudaStreamCreateWithFlags(&rb_stream_, cudaStreamNonBlocking);
        return rb_stream_;
    }
    cudaStream_t rb_stream_ = nullptr;

    void gdn_assign_scratch(void* base) { gdn_scratch_assign(gs_, maxn_, base, gsc_); }

    const GpuModel* m_ = nullptr;
    GdnShape gs_;
    AttnShape as_;
    AttnOptions opt_;
    GdnScratch gsc_;
    AttnScratch asc_;
    AttnDecodeDev dec_;
    AttnWinDev win_;
    std::vector<G> gdn_;
    std::vector<A> attn_;
    std::vector<int> pos_;
    std::vector<int> pending_n_;
    int pass_ = 0, T_ = 1, nl_ = 40;
    int S_ = 1, slot_ = 0, base_ = 0;   // batch slots, the current slot, its first state index
    int KW_ = 0;                          // worker streams for the per-slot recurrences of a batched step (0: run them on the caller's stream)
    std::vector<cudaStream_t> wst_;
    std::vector<cudaEvent_t> wev_;
    cudaEvent_t ev_fork_ = nullptr;
    std::vector<GdnScratch> wg_;
    std::vector<AttnScratch> wa_;
    std::vector<AttnDecodeDev> wd_;   // one device position record per worker: a batched step runs the lone-request decode kernels (attn_decode_dev) of every slot, so the K/V formats give the same bits as a single request
    // the per-slot recurrences of a batched step: row r on worker k = r % K (its own stream, scratch and host thread: the launches of 64 slots x a few kernels are what limits a single thread)
    template <class F>
    bool for_rows(int B, cudaStream_t s, std::string& err, F&& fn) {   // fn(row, worker or -1, stream, error text) -> bool
        if (KW_ <= 1 || B <= 1) {
            for (int r = 0; r < B; ++r) if (!fn(r, -1, s, err)) return false;
            return true;
        }
        pool_start();
        const int K = std::min(KW_, B);
        fork_workers(B, s);
        for (int k = 0; k < K; ++k) { perrs_[k].clear(); pok_[k] = 1; }
        auto work = [&](int k) {
            for (int r = k; r < B; r += K)
                if (!fn(r, k, wst_[k], perrs_[k])) { pok_[k] = 0; return; }
        };
        pool_run(K, work);
        join_workers(B, s);
        for (int k = 0; k < K; ++k) if (!pok_[k]) { err = perrs_[k]; return false; }
        return true;
    }
    void pool_start() {
        if (pool_started_) return;
        pool_started_ = true;
        int dev = 0;
        cudaGetDevice(&dev);
        for (int k = 1; k < KW_; ++k)
            pool_th_.emplace_back([this, k, dev] {
                cudaSetDevice(dev);
                int seen = 0;
                for (;;) {
                    std::unique_lock<std::mutex> lk(pm_);
                    pcv_.wait(lk, [&] { return pstop_ || pgen_ != seen; });
                    if (pstop_) return;
                    seen = pgen_;
                    const int act = pact_;
                    void (*job_fn)(void*, int) = pjob_fn_;
                    void* job_ctx = pjob_ctx_;
                    lk.unlock();
                    if (k < act && job_fn) job_fn(job_ctx, k);
                    lk.lock();
                    if (k < act && --ppend_ == 0) pdone_.notify_all();
                }
            });
    }
    template <class F>
    void pool_run(int K, F&& f) {
        using Fn = std::remove_reference_t<F>;
        {
            std::lock_guard<std::mutex> lk(pm_);
            pjob_fn_ = [](void* ctx, int k) { (*static_cast<Fn*>(ctx))(k); };
            pjob_ctx_ = static_cast<void*>(std::addressof(f));
            pact_ = K;
            ppend_ = K - 1;
            ++pgen_;
        }
        pcv_.notify_all();
        f(0);
        std::unique_lock<std::mutex> lk(pm_);
        pdone_.wait(lk, [&] { return ppend_ == 0; });
    }
    void pool_stop() {
        {
            std::lock_guard<std::mutex> lk(pm_);
            pstop_ = true;
        }
        pcv_.notify_all();
        for (std::thread& t : pool_th_) if (t.joinable()) t.join();
        pool_th_.clear();
        pool_started_ = false;
        pstop_ = false;
    }
    std::vector<std::thread> pool_th_;
    std::mutex pm_;
    std::condition_variable pcv_, pdone_;
    void (*pjob_fn_)(void*, int) = nullptr;
    void* pjob_ctx_ = nullptr;
    std::string perrs_[8];
    char pok_[8] = {};
    int pgen_ = 0, pact_ = 0, ppend_ = 0;
    bool pstop_ = false, pool_started_ = false;
    // fork: the workers wait for everything queued on s so far; join: s waits for the workers
    void fork_workers(int B, cudaStream_t s) {
        cudaEventRecord(ev_fork_, s);
        for (int k = 0; k < std::min(KW_, B); ++k) cudaStreamWaitEvent(wst_[k], ev_fork_, 0);
    }
    void join_workers(int B, cudaStream_t s) {
        for (int k = 0; k < std::min(KW_, B); ++k) { cudaEventRecord(wev_[k], wst_[k]); cudaStreamWaitEvent(s, wev_[k], 0); }
    }
    int maxn_ = 0, max_ctx_ = 0, D_ = 0;
    int max_ver_n_ = kGdnVerifyMax;
    int device_ = 0;
    int kv_fmt_ = 0;
    size_t gdn_st_bytes_per_layer_ = 0;
    size_t gdn_arena_bytes_ = 0;
    std::vector<int> gdn_layers_, attn_layers_;
    int64_t decode_active_blocks_ = -1;
    bool verify_mode_ = false, global_ = false;
    bool use_halo_ = false, use_batched_ = false, use_gdn_bf16_ = false, use_radix_ = false;
    StrixRadixPagedArena radix_arena_;
    cudaStream_t own_ = nullptr;   // engine stream when provided, else owned non-blocking stream (avoids extra KFD queue)
    bool own_stream_owned_ = false;
    void* arena_ = nullptr;
    bool arena_from_pool_ = false;
    size_t arena_bytes_ = 0;
    float *pj_qkv_ = nullptr, *pj_z_ = nullptr, *pj_a_ = nullptr, *pj_b_ = nullptr, *pj_y_ = nullptr, *pj_q_ = nullptr, *pj_k_ = nullptr, *pj_v_ = nullptr, *pj_ix_ = nullptr,
          *pj_o_ = nullptr, *pj_r_ = nullptr;
};

}  // namespace

std::unique_ptr<Mixers> make_mixers() { return std::unique_ptr<Mixers>(new Q4Mixers()); }

size_t mixers_transient_bytes(const GpuModel& m, const EngineOptions& opt) {
    if (!arch::scratch_alias_on()) return 0;
    const Q4Cfg& c = m.cfg;
    GdnShape gs{};
    gs.hk = c.gdn_kheads; gs.hv = c.gdn_vheads; gs.S = c.gdn_kdim; gs.conv_k = c.conv_k;
    AttnShape as{};
    as.nh = c.n_head; as.nkv = c.n_kv; as.hd = c.head_dim; as.n_rot = c.rope_dim;
    as.ixh = c.ix_heads; as.ixd = c.ix_dim; as.ixb = c.ix_group; as.ix_budget = c.ix_budget;
    const int maxn = std::max(opt.max_tokens, kGdnVerifyMax);
    const int S = std::max(1, std::min(opt.slots, maxn));
    const bool use_halo = halo_q4_on(opt.device);
    const char* paged_env = std::getenv("Q4_PAGED_KV");
    const bool paged_env_ok = !(paged_env && (paged_env[0] == '0' || paged_env[0] == 'f' || paged_env[0] == 'F' || paged_env[0] == 'n' || paged_env[0] == 'N'));
    const bool use_radix = (opt.use_paged_kv && paged_env_ok && S >= 1) ||
                           (use_halo && halo_q4_env_sub("STRATA_HALO_Q4_PAGED_KV", true) && S >= 2);
    const int max_ctx = use_radix ? ((opt.max_ctx + 63) / 64 * 64) : ((opt.max_ctx + 3) / 4 * 4);
    int n_a = 0;
    for (int il = 0; il < c.n_layers; ++il) if (c.is_full[il]) ++n_a;
    int kv_fmt = opt.kv_format;
    if (halo_q4_fast(opt.device) && S >= 2) {
        kv_fmt = StrixRadixPagedArena::pick_kv_format_for_budget(as, n_a, S, max_ctx, kv_fmt, opt.device);
    }
    attn_set_kv_format(kv_fmt);
    auto al = [](size_t x) { return (x + 255) & ~size_t(255); };
    const size_t M = static_cast<size_t>(maxn);
    const size_t gdn_proj = al(M * c.conv_dim() * 4) + al(M * c.val_dim() * 4) + 2 * al(M * gs.hv * 4) + al(M * c.val_dim() * 4);
    const size_t attn_proj = al(M * 2 * c.q_dim() * 4) + 2 * al(M * c.kv_dim() * 4) + al(M * as.ix_width() * 4) + al(M * c.q_dim() * 4);
    const size_t gsc = al(gdn_scratch_bytes(gs, maxn));
    const size_t asc = al(attn_scratch_bytes(as, maxn, max_ctx));
    return std::max(gdn_proj + gsc, attn_proj + asc);
}

}  // namespace strata::q4lite
