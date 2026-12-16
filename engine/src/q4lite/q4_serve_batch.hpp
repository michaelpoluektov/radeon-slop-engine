// src/q4lite/q4_serve_batch.hpp - `strata-q4-lite --serve --parallel N`: continuous batching over the engine's batch slots (q4_engine.hpp select_slot / forward_batch).
//
// The protocol is the one the Python server already speaks to the other engines (docs/BATCHING.md), on top of the single-request lines of q4_serve.hpp:
//   INFO ... batch_slots=K           the slots the engine runs
//   BGEN <slot> <max_new> [keys] <ids>    read the prompt in <slot> (PP lines, [RESUME n]; the first token comes from the prompt's logits: T <id>, STAT, DONE), then BADM <slot> 1|0
//                                    (1 = the slot goes on decoding).  A free slot only (ERR BGEN: no such free slot).  The slot keeps its conversation: a later BGEN whose prompt extends it reads only the new tokens.
//   BCO <slot> <ids>                 read a prompt into a free slot ahead of its BGEN (the server's STRATA_COALESCE_PREFILL): all the BCO / BGEN prompts that arrived together are read in ONE pass over their rows;
//                                    BCOK <slot> <tokens> when the slot holds it (the logits of its last token are kept: the BGEN with the same prompt reads nothing: RESUME <tokens-1>)
//   BT <slot> <id>                   a token of a decoding slot, one per batched step
//   BDONE <slot> <generated> <stop|length|cancel|nonfinite> <ms>     (generated counts the admission's token)
//   BSTOP <slot>                     end that slot at its next step (BDONE ... cancel)
//   GEN ...                          the single request (slot 0; MTP when loaded) - only while no slot decodes (ERR GEN: batch slots busy)
//   STOP                             ends the request being read / the solo request at its next chunk / token
// One loop: new requests join between steps; each pass reads one prompt chunk (of the oldest admission, or of all the waiting ones together: one chunk of rows in all), then runs ONE decode step for every decoding slot (dense, hyper-connection,
// router and expert work batched over the slots' tokens; the recurrences per slot).  Greedy rows take the device argmax; sampled rows / penalties use the logits on the host.
// MTP (when loaded) runs for the single request only (the drafter holds one sequence); with the Loop on the engine has one slot and this loop is not used.
#pragma once

#include "q4_batch.hpp"
#include "q4_serve.hpp"
#include "../program/prefill_yield.hpp"   // STRATA_PREFILL_YIELD_TOKENS: the pass's tokens beside decoding slots

#include <functional>

namespace strata::q4lite {

inline int q4_serve_batch(Q4Engine& E, const ServeCfg& cfg) {
    using namespace serve_detail;
    struct UnsealOnExit {
        bool active;
        ~UnsealOnExit() { if (active && global_pool().active()) global_pool().unseal(); }
    } unseal_guard{cfg.seal_on_ready};
    const int V = cfg.vocab, max_ctx = cfg.max_ctx, S = E.slots();
    const size_t line_cap = std::max<size_t>(131072u, static_cast<size_t>(max_ctx) * 8u + 4096u);

    bool mm_dirty = false;   // the engine's M-RoPE table holds a picture request's positions (picture requests run alone, as the single request)
    enum class St { Idle, Prefill, Decode, HPrefill, HDecode };
    struct Sl {
        St st = St::Idle;
        GenReq q;
        PhaseTempFsm fsm;
        std::vector<int> tok;       // the slot's conversation: the prompt and what it generated (the last token is pending: not fed yet while decoding)
        int fed = 0;                // positions of tok that are resident (== E.slot_pos(k) when valid)
        int T0 = 0, start = 0, done = 0, made = 0, limit = 0, pending = -1, goal = 0;   // goal: where the read of the prompt ends (T0)
        std::mt19937_64 rng;
        double t_prompt0 = 0, t_dec0 = 0, prompt_ms = 0;
        std::vector<float> lg;      // the logits of the prompt's last token (the first token)
        bool has_lg = false;        // harness mode: lg holds valid next-token logits for current slot pos
        bool stop_req = false;
        bool co = false;            // BCO: the prompt is being read for a BGEN that comes later (no request yet)
        std::vector<float> colg;    // the logits of a BCO prompt's last token, kept for that BGEN (valid while the slot holds exactly that prompt: colg_ok)
        bool colg_ok = false;
        std::string held;           // a BGEN that arrived while the slot was still reading its BCO prompt
        std::vector<int> stop_ids;  // harness DECODE stop=... overrides
        bool final_commit = false;  // legacy path (unused when deferred commit is active)
        bool has_pending_commit = false;  // deferred trailing end-of-DECODE token commit
        int pending_commit_tok = -1;
        int tok_snap_pos = -1;
        int prefill_prepended = 0;
        int prefill_user_N = 0;
        bool spec_prefill_ready = false;
        std::vector<int> prefill_last_ids;
        int prefill_last_off = 0;
        double last_live_s = 0.0;
        const char* finish_reason = "length";
        MmPrompt h_mp;
        bool h_mm_req = false;
    };
    std::vector<Sl> sl(S);
    for (int k = 0; k < S; ++k) {
        sl[k].q.ids.reserve(static_cast<size_t>(max_ctx) + 64);
        sl[k].tok.reserve(static_cast<size_t>(max_ctx) + 64);
        sl[k].lg.reserve(static_cast<size_t>(V));
        sl[k].stop_ids.reserve(64);
        sl[k].prefill_last_ids.reserve(static_cast<size_t>(std::max(1, cfg.chunk)));
    }
    FixedVec<int, 64> adm;            // slots being read, oldest first (0 heap allocs)
    auto adm_erase = [&](int k) {
        for (size_t i = 0; i < adm.size(); ++i) {
            if (adm[i] == k) {
                for (size_t j = i + 1; j < adm.size(); ++j) adm[j - 1] = adm[j];
                adm.pop_back();
                return;
            }
        }
    };
    const bool telemetry_on = harness_telemetry_enabled();
    VocabSaveThrottle vocab_save;
    vocab_save.init();
    LineInput in;
    in.start(line_cap, true);
    HarnessTpsTracker& tps = in.tps();
    std::string line, err, perr, verr;
    line.reserve(line_cap);
    err.reserve(512);
    perr.reserve(256);
    verr.reserve(256);
    std::vector<int> snap_tok_buf(kMaxSuffixSnapTokens, 0);
    HarnessCmd cmd;
    cmd.ids.reserve(static_cast<size_t>(max_ctx) + 64);
    cmd.stop_ids.reserve(64);
    cmd.path.reserve(4096);
    GenReq scratch_q;
    scratch_q.ids.reserve(static_cast<size_t>(max_ctx) + 64);
    std::vector<int> cnt;
    cnt.reserve(static_cast<size_t>(max_ctx) + 64);
    std::vector<float> solo_lg;
    solo_lg.reserve(static_cast<size_t>(V));
    std::vector<const float*> solo_crow;
    solo_crow.reserve(static_cast<size_t>(std::max(1, cfg.chunk)));
    std::vector<int> rows, ids, am, jk, jn, jw, jids;
    rows.reserve(static_cast<size_t>(S));
    ids.reserve(static_cast<size_t>(S));
    am.reserve(static_cast<size_t>(S));
    jk.reserve(static_cast<size_t>(S));
    jn.reserve(static_cast<size_t>(S));
    jw.reserve(static_cast<size_t>(S));
    jids.reserve(static_cast<size_t>(std::max(1, cfg.chunk)) + 64);
    std::vector<float> lgall, jl;
    if (S <= 4) {
        lgall.reserve(static_cast<size_t>(S) * static_cast<size_t>(V));
        jl.reserve(static_cast<size_t>(S) * static_cast<size_t>(V));
    }
    std::vector<const float*> hcrow;
    hcrow.reserve(static_cast<size_t>(std::max(1, cfg.chunk)));
    std::random_device rd;
    std::unique_ptr<SpecDecoder> spec;
    if (cfg.mtp) {
        spec.reset(new SpecDecoder(E, *cfg.mtp));
        if (cfg.lookup.enabled()) {
            spec->set_lookup(cfg.lookup, static_cast<size_t>(max_ctx) + 4096);
            std::fprintf(stderr, "q4-lite: host drafts on (lookup min match %d, numeric digit0 %d)\n", cfg.lookup.min_match, cfg.lookup.digit0);
        }
        spec->set_dynamic(cfg.dynamic_mtp);
        std::fprintf(stderr, "q4-lite: dynamic MTP on (tree=%d, max_n=%d, expert_model=%s)\n",
                     cfg.dynamic_mtp.allow_branching ? 1 : 0, cfg.dynamic_mtp.max_n, cfg.dynamic_mtp.expert_model_mode.c_str());
    }
    auto is_eos = [&](int t) { return std::find(cfg.eos.begin(), cfg.eos.end(), t) != cfg.eos.end(); };
    auto any_decode = [&]() { for (const Sl& s : sl) if (s.st == St::Decode || s.st == St::HDecode) return true; return false; };
    auto any_busy = [&]() { for (const Sl& s : sl) if (s.st != St::Idle) return true; return false; };
    auto invalidate_slot0_spec_prefill = [&]() {
        sl[0].spec_prefill_ready = false;
        sl[0].prefill_last_ids.clear();
    };

    auto flush_slot_pending = [&](int k, const char* op_name) -> int {
        // returns 0 ok, 1 recoverable cmd error (already emitted), 2 fatal
        Sl& s = sl[k];
        if (!s.has_pending_commit) return 0;
        if (E.slot_pos(k) >= max_ctx) {
            s.has_pending_commit = false;
            s.pending_commit_tok = -1;
            s.has_lg = false;
            return 0;
        }
        if (!E.select_slot(k)) {
            proto("ERR %s: select_slot(%d) failed", op_name, k);
            return 2;
        }
        if (!E.ensure_slot_kv(k, E.slot_pos(k), 1, err)) {
            emit_cmd_err(op_name, err);
            return 1;
        }
        const int ptok = s.pending_commit_tok;
        if (!E.forward(&ptok, 1, 1, &s.lg, err, nullptr)) {
            if (is_oom_kv_err(err)) { proto("ERR %s", err.c_str()); s.has_lg = false; return 1; }
            proto("ERR forward: %s", err.c_str());
            return 2;
        }
        s.has_pending_commit = false;
        s.pending_commit_tok = -1;
        invalidate_slot0_spec_prefill();
        E.update_slot_prefix_hash(k, &ptok, 1);
        if (!E.save_slot_xlast(k, 0, err)) {
            proto("ERR xlast: %s", err.c_str());
            return 2;
        }
        s.fed = E.slot_pos(k);
        s.has_lg = true;
        if (k == 0 && spec) spec->reset();
        return 0;
    };

    // ---- the single request (GEN): slot 0, the engine's graph decode, MTP when loaded (the loop of q4_serve.hpp, on slot 0's conversation)
    auto solo = [&](const std::string& gline) -> int {
        perr.clear();
        in.stop.store(false);
        if (!parse_gen(gline, scratch_q, perr)) { proto("ERR %s", perr.c_str()); return 0; }
        GenReq& q = scratch_q;
        const double t_pic0 = now_s();
        MmPrompt mp;
        const int pr = pictures_prepare(E, cfg, q, mp);   // pictures: encoded here, the run expanded, the M-RoPE table built (a single request only: the table is the engine's one)
        if (pr < 0) return 0;
        const bool mm_req = pr > 0;
        const int T0 = static_cast<int>(q.ids.size());
        if (T0 == 0) { proto("ERR empty prompt"); return 0; }
        if (T0 >= max_ctx) { proto("ERR prompt exceeds context (%d of %d)", T0, max_ctx); return 0; }
        for (int t : q.ids) if (t < 0 || t >= V) { proto("ERR token id out of range (vocab %d)", V); return 0; }
        Sl& s = sl[0];
        E.select_slot(0);
        { bool mf = false; if (mm_table_for(E, mm_req, mp, mm_dirty, err, mf)) { s.tok.clear(); s.fed = 0; } if (mf) { proto("ERR image: %s", err.c_str()); return 1; } }
        std::mt19937_64 rng(q.seed ? q.seed : static_cast<uint64_t>(rd()));
        const int limit = std::min(q.max_new, std::max(0, max_ctx - T0 - 1));
        int common = 0;
        {
            const int m = std::min<int>(static_cast<int>(s.tok.size()), T0);
            while (common < m && s.tok[common] == q.ids[common]) ++common;
        }
        int start = 0;
        if (!mm_req && s.fed > 0 && E.pos() == s.fed && common >= s.fed && s.fed < T0) start = s.fed;
        if (start == 0) { E.reset(); s.fed = 0; }
        if (spec) spec->resume_at(start);
        s.tok.assign(q.ids.begin(), q.ids.end());
        if (start > 0) proto("RESUME %d", start);
        const double t0 = mm_req ? t_pic0 : now_s();   // the prompt time of a picture request includes encoding the pictures
        int done = start, last_off = 0, last_n = 0;
        bool cancelled = false;
        solo_lg.clear();
        solo_crow.clear();
        std::vector<float>& lg = solo_lg;
        std::vector<const float*>& crow = solo_crow;
        while (done < T0) {
            const int n = std::min(cfg.chunk, T0 - done);
            const bool last = done + n >= T0;
            if (mm_req) chunk_rows(E, mp, done, n, crow);
            if (!last) E.hint_next(q.ids.data() + done + n, std::min(cfg.chunk, T0 - done - n));
            if (!E.forward(q.ids.data() + done, n, last ? 1 : 0, last ? &lg : nullptr, err)) { proto("ERR forward: %s", err.c_str()); return 1; }
            if (spec && !mm_req) {
                if (last) { last_off = done; last_n = n; }
                else if (!spec->chunk(q.ids.data() + done, n, done, q.ids[done + n], err)) { proto("ERR mtp: %s", err.c_str()); return 1; }
            }
            done += n;
            s.fed = done;
            const double ms = (now_s() - t0) * 1000.0;
            proto("PP %d %d %.0f %.1f", done, T0, ms, (done - start) / std::max(1e-9, ms / 1000.0));
            if (!last && in.stop.load()) { cancelled = true; break; }
        }
        const double prompt_ms = (now_s() - t0) * 1000.0;
        if (cancelled) {
            proto("STAT prefetch_hit=0 h2d_mb_per_tok=0 ssd_mb_per_tok=0 decode_tps=0 prefill_tps=%.1f", (s.fed - start) / std::max(1e-9, prompt_ms / 1000.0));
            proto("DONE 0 %d %.1f 0.0 cancel 0 0 %d 0 0", T0, prompt_ms, start);
            return 0;
        }
        int made = 0;
        const char* finish = "length";
        const double t1 = now_s();
        PhaseTempFsm solo_fsm{q.temperature, q.post_temp, q.think_start_id, q.think_end_id, q.in_think != 0};
        q.temperature = solo_fsm.active_temp();
        while (made < limit) {
            if (lg.size() < static_cast<size_t>(V) || !finite_row(lg.data(), V)) { finish = "nonfinite"; break; }
            apply_penalties(lg.data(), V, q, s.tok, cnt);
            const int next = pick(lg.data(), V, q, rng);
            s.tok.push_back(next);
            ++made;
            proto("T %d", next);
            solo_fsm.observe(next);
            q.temperature = solo_fsm.active_temp();
            if (is_eos(next)) { finish = "stop"; break; }
            if (in.stop.load()) { finish = "cancel"; break; }
            if (made >= limit) break;
            if (spec && !mm_req && made == 1) {
                SpecSampling sp;
                sp.temperature = solo_fsm.think_temp; sp.top_p = q.top_p; sp.min_p = q.min_p; sp.top_k = q.top_k; sp.seed = q.seed;
                sp.pen_repeat = q.pen_repeat; sp.pen_freq = q.pen_freq; sp.pen_present = q.pen_present; sp.pen_last_n = q.pen_last_n; sp.pen_from = q.pen_from;
                sp.post_temp = solo_fsm.post_temp; sp.think_start_id = solo_fsm.think_start_id; sp.think_end_id = solo_fsm.think_end_id; sp.in_think = solo_fsm.in_think ? 1 : 0;
                SpecDecoder::DecodeEnd end = SpecDecoder::DecodeEnd::Done;
                if (set_spec_stop_tokens(spec.get(), cfg.eos, {})) {
                    if (!spec->start(q.ids.data() + last_off, last_n, last_off, next, err) ||
                        !spec->decode(s.tok, made, limit, sp, rng,
                                      [&](int t) {
                                          solo_fsm.observe(t);
                                          q.temperature = solo_fsm.active_temp();
                                          proto("T %d", t);
                                          if (is_eos(t)) { finish = "stop"; return false; }
                                          return true;
                                      },
                                      [&]() { if (in.stop.load()) { finish = "cancel"; return true; } return false; }, nullptr, end, err)) {
                        proto("ERR mtp: %s", err.c_str());
                        return 1;
                    }
                    s.fed = E.pos();
                    if (end != SpecDecoder::DecodeEnd::NeedPlain) break;
                    if (!E.forward(&s.tok.back(), 1, 1, &lg, err)) { proto("ERR forward: %s", err.c_str()); return 1; }
                    s.fed = E.pos();
                    continue;
                }
            }
            if (!E.forward(&next, 1, 1, &lg, err)) { proto("ERR forward: %s", err.c_str()); return 1; }
            s.fed = E.pos();
        }
        const double decode_ms = (now_s() - t1) * 1000.0;
        if (std::strcmp(finish, "nonfinite") == 0) { s.tok.clear(); s.fed = 0; E.reset(); if (spec) spec->reset(); }
        proto("STAT prefetch_hit=0 h2d_mb_per_tok=%.2f ssd_mb_per_tok=0 decode_tps=%.2f prefill_tps=%.1f", cfg.h2d_mb_per_tok, made > 1 ? (made - 1) / std::max(1e-9, decode_ms / 1000.0) : 0.0,
              T0 - start > 0 ? (T0 - start) / std::max(1e-9, prompt_ms / 1000.0) : 0.0);
        proto("DONE %d %d %.1f %.1f %s 0 0 %d 0 0", made, T0, prompt_ms, decode_ms, finish, start);
        return 0;
    };

    // ---- BGEN: take a free slot, set the request up (prefix reuse), queue it for its prompt chunks
    std::function<bool(int, bool)> finish_admission;   // (declared first: a BGEN whose prompt a BCO already read finishes at once)
    auto admit = [&](const std::string& bline, bool co) {
        const std::string_view bsv(bline);
        const size_t p1 = bsv.find(' ');
        const size_t p2 = p1 == std::string_view::npos ? p1 : bsv.find(' ', p1 + 1);
        if (p2 == std::string_view::npos) { proto(co ? "ERR expected: BCO <slot> <ids>" : "ERR expected: BGEN <slot> <max_new> [key=value ...] <ids>"); return; }
        const int k = harness_detail::parse_int_loose(bsv.substr(p1 + 1, p2 - p1 - 1));
        perr.clear();
        if (!parse_gen_sv(bsv.substr(p2 + 1), co, true, scratch_q, perr)) { proto("ERR %s", perr.c_str()); return; }
        const GenReq& q = scratch_q;
        if (k < 0 || k >= S || sl[k].st != St::Idle) { proto(co ? "ERR BCO: no such free slot" : "ERR BGEN: no such free slot"); return; }
        if (q.has_image) { proto("ERR image: a picture request runs as a single request (GEN) while no other request is running"); return; }
        if (mm_dirty) {   // the last single request was a picture: the identity table back, and slot 0 starts over (its cells were rotated by the picture's positions)
            std::string e2;
            bool mf = false;
            const MmPrompt none;
            mm_table_for(E, false, none, mm_dirty, e2, mf);
            if (mf) { proto("ERR image: %s", e2.c_str()); return; }
            sl[0].tok.clear(); sl[0].fed = 0; sl[0].colg_ok = false;
        }
        const int T0 = static_cast<int>(q.ids.size());
        if (T0 == 0) { proto("ERR empty prompt"); return; }
        if (T0 >= max_ctx) { proto("ERR prompt exceeds context (%d of %d)", T0, max_ctx); return; }
        for (int t : q.ids) if (t < 0 || t >= V) { proto("ERR token id out of range (vocab %d)", V); return; }
        if (!co) in.stop.store(false);   // a STOP that ended the single request just before this BGEN (the server stops the solo request and re-sends it as a slot) must not cancel this admission
        Sl& s = sl[k];
        int common = 0;
        {
            const int m = std::min<int>(static_cast<int>(s.tok.size()), T0);
            while (common < m && s.tok[common] == q.ids[common]) ++common;
        }
        // the slot already holds exactly this prompt (a BCO read it, the logits of its last token are kept)
        const bool same = s.colg_ok && s.fed == T0 && static_cast<int>(s.tok.size()) == T0 && common == T0 && E.slot_pos(k) == T0 && s.colg.size() >= static_cast<size_t>(V);
        if (co && same) { proto("BCOK %d %d", k, T0); return; }
        s.q.reset();
        s.q.max_new = q.max_new;
        s.q.temperature = q.temperature;
        s.q.top_p = q.top_p;
        s.q.min_p = q.min_p;
        s.q.top_k = q.top_k;
        s.q.seed = q.seed;
        s.q.pen_repeat = q.pen_repeat;
        s.q.pen_freq = q.pen_freq;
        s.q.pen_present = q.pen_present;
        s.q.pen_last_n = q.pen_last_n;
        s.q.pen_from = q.pen_from;
        s.q.post_temp = q.post_temp;
        s.q.think_start_id = q.think_start_id;
        s.q.think_end_id = q.think_end_id;
        s.q.in_think = q.in_think;
        s.fsm = PhaseTempFsm{q.temperature, q.post_temp, q.think_start_id, q.think_end_id, q.in_think != 0};
        s.q.temperature = s.fsm.active_temp();
        s.q.has_image = q.has_image;
        s.q.ids.assign(q.ids.begin(), q.ids.end());
        s.rng.seed(q.seed ? q.seed : static_cast<uint64_t>(rd()));
        s.T0 = T0;
        s.limit = std::min(q.max_new, std::max(0, max_ctx - T0 - 1));
        s.made = 0;
        s.stop_req = false;
        s.t_prompt0 = now_s();
        s.co = co;
        s.goal = T0;
        if (same) {   // nothing to read: the first token comes from the kept logits
            s.start = T0 - 1;
            s.done = T0;
            s.lg.assign(s.colg.begin(), s.colg.end());
            s.colg_ok = false;
            s.st = St::Prefill;
            adm.push_back(k);
            s.prompt_ms = (now_s() - s.t_prompt0) * 1000.0;
            proto("RESUME %d", s.start);
            proto("PP %d %d %.0f %.1f", T0, T0, s.prompt_ms, 0.0);
            finish_admission(k, false);
            return;
        }
        s.colg_ok = false;
        s.colg.clear();
        int start = 0;
        if (s.fed > 0 && E.slot_pos(k) == s.fed && common >= s.fed && s.fed < T0) start = s.fed;
        E.select_slot(k);
        if (start == 0) { E.reset(); s.fed = 0; }
        if (k == 0 && spec) spec->reset();   // slot 0 is about to move without the drafter
        s.tok.assign(q.ids.begin(), q.ids.end());
        s.start = start;
        s.done = start;
        s.lg.clear();
        s.st = St::Prefill;
        if (start > 0 && !co) proto("RESUME %d", start);
        adm.push_back(k);
    };

    // the end of an admission: the first token from the prompt's logits, then DONE and BADM
    finish_admission = [&](int k, bool cancelled) -> bool {
        Sl& s = sl[k];
        adm_erase(k);
        const char* finish = "length";
        int made = 0;
        if (cancelled) {
            proto("STAT prefetch_hit=0 h2d_mb_per_tok=0 ssd_mb_per_tok=0 decode_tps=0 prefill_tps=%.1f", (s.fed - s.start) / std::max(1e-9, s.prompt_ms / 1000.0));
            proto("DONE 0 %d %.1f 0.0 cancel 0 0 %d 0 0", s.T0, s.prompt_ms, s.start);
            proto("BADM %d 0", k);
            s.st = St::Idle;
            return true;
        }
        bool goes_on = false;
        if (s.limit < 1) {
            finish = "length";
        } else if (s.lg.size() < static_cast<size_t>(V) || !finite_row(s.lg.data(), V)) {
            finish = "nonfinite";
        } else {
            apply_penalties(s.lg.data(), V, s.q, s.tok, cnt);
            const int next = pick(s.lg.data(), V, s.q, s.rng);
            s.tok.push_back(next);
            made = 1;
            s.made = 1;
            proto("T %d", next);
            s.fsm.observe(next);
            s.q.temperature = s.fsm.active_temp();
            if (is_eos(next)) finish = "stop";
            else if (s.limit <= 1) finish = "length";
            else if (in.stop.load()) finish = "cancel";
            else { goes_on = true; s.pending = next; }
        }
        if (std::strcmp(finish, "nonfinite") == 0) { s.tok.clear(); s.fed = 0; E.select_slot(k); E.reset(); }
        proto("STAT prefetch_hit=0 h2d_mb_per_tok=%.2f ssd_mb_per_tok=0 decode_tps=0.00 prefill_tps=%.1f", cfg.h2d_mb_per_tok,
              s.T0 - s.start > 0 ? (s.T0 - s.start) / std::max(1e-9, s.prompt_ms / 1000.0) : 0.0);
        proto("DONE %d %d %.1f 0.0 %s 0 0 %d 0 0", made, s.T0, s.prompt_ms, finish, s.start);
        proto("BADM %d %d", k, goes_on ? 1 : 0);
        if (goes_on) { s.st = St::Decode; s.t_dec0 = now_s(); }
        else s.st = St::Idle;
        return true;
    };

    auto end_slot = [&](int k, const char* finish) {
        Sl& s = sl[k];
        proto("BDONE %d %d %s %.1f", k, s.made, finish, (now_s() - s.t_dec0) * 1000.0);
        if (std::strcmp(finish, "nonfinite") == 0) { s.tok.clear(); s.fed = 0; E.select_slot(k); E.reset(); }
        s.st = St::Idle;
    };

    auto handle = [&](const std::string& l) -> int {   // 0 go on, 1 quit, 2 fatal
        if (l == "QUIT") return 1;
        if (l.empty()) return 0;
        if (l.rfind("BGEN ", 0) == 0) {
            const int k = std::atoi(l.c_str() + 5);
            if (k >= 0 && k < S && sl[k].st == St::Prefill && sl[k].co) { sl[k].held = l; return 0; }   // the slot is still reading its BCO prompt: the BGEN follows it
            if (k >= 0 && k < S) {
                sl[k].has_lg = false;
                sl[k].has_pending_commit = false;
                sl[k].pending_commit_tok = -1;
                sl[k].spec_prefill_ready = false;
                sl[k].prefill_last_ids.clear();
                if (k == 0 && spec) spec->reset();
            }
            admit(l, false);
            return 0;
        }
        if (l.rfind("BCO ", 0) == 0) {
            const int k = std::atoi(l.c_str() + 4);
            if (k >= 0 && k < S) {
                sl[k].has_lg = false;
                sl[k].has_pending_commit = false;
                sl[k].pending_commit_tok = -1;
                sl[k].spec_prefill_ready = false;
                sl[k].prefill_last_ids.clear();
                if (k == 0 && spec) spec->reset();
            }
            admit(l, true);
            return 0;
        }
        if (l.rfind("BSTOP ", 0) == 0) {
            const int k = std::atoi(l.c_str() + 6);
            if (k >= 0 && k < S) sl[k].stop_req = true;
            return 0;
        }
        if (l.rfind("BYIELD ", 0) == 0) return 0;   // (a prompt being read does not give way: it finishes)
        if (l.rfind("GEN ", 0) == 0) {
            if (any_busy()) { proto("ERR GEN: batch slots busy"); return 0; }
            sl[0].has_lg = false;
            sl[0].has_pending_commit = false;
            sl[0].pending_commit_tok = -1;
            invalidate_slot0_spec_prefill();
            return solo(l) ? 2 : 0;
        }

        // ---- Track 3 Harness IPC protocol commands
        perr.clear();
        if (!parse_harness_cmd(l, cmd, perr)) {
            proto("ERR %s", perr.c_str());
            return 0;
        }
        if (cmd.kind == HarnessCmdKind::Quit) return 1;
        if (cmd.kind == HarnessCmdKind::MemStats) { emit_mem_stats(E, cfg); return 0; }
        if (cmd.kind == HarnessCmdKind::VisionStatus) { emit_vision_status(cfg); return 0; }
        if (cmd.kind == HarnessCmdKind::Stats) { emit_tps_stats(tps); return 0; }
        if (cmd.kind == HarnessCmdKind::Stop) {
            if (cmd.slot < 0) {
                for (Sl& s : sl) if (s.st != St::Idle) s.stop_req = true;
            } else if (cmd.slot < S) {
                sl[cmd.slot].stop_req = true;
            } else {
                proto("ERR STOP: slot %d out of range", cmd.slot);
            }
            return 0;
        }
        if (cmd.kind == HarnessCmdKind::SlotFork) {
            const int src = cmd.slot, dst = cmd.dst_slot;
            if (src < 0 || src >= S || dst < 0 || dst >= S || src == dst) {
                proto("ERR SLOT_FORK: invalid slots %d -> %d (slots=%d)", src, dst, S);
                return 0;
            }
            if (sl[src].st != St::Idle || sl[dst].st != St::Idle) {
                proto("ERR SLOT_FORK: slot busy");
                return 0;
            }
            if (sl[src].has_pending_commit) {
                const int frc = flush_slot_pending(src, "SLOT_FORK");
                if (frc == 2) return 2;
                if (frc == 1) return 0;
            }
            uint32_t shared = 0;
            std::string ferr;
            if (!E.fork_slot(src, dst, shared, ferr)) { emit_cmd_err("SLOT_FORK", ferr); return 0; }
            sl[dst].tok.assign(sl[src].tok.begin(), sl[src].tok.end());
            sl[dst].tok_snap_pos = sl[src].tok_snap_pos;
            sl[dst].fed = E.slot_pos(dst);
            sl[dst].lg.assign(sl[src].lg.begin(), sl[src].lg.end());
            sl[dst].has_lg = sl[src].has_lg;
            sl[dst].has_pending_commit = false;
            sl[dst].pending_commit_tok = -1;
            sl[dst].spec_prefill_ready = false;
            sl[dst].prefill_last_ids.clear();
            sl[dst].colg_ok = false;
            sl[dst].colg.clear();
            if (dst == 0 && spec) spec->reset();
            proto("OK SLOT_FORK %d %d %u", src, dst, shared);
            return 0;
        }
        const int k = cmd.slot;
        if (k < 0 || k >= S) {
            proto("ERR slot %d out of range (slots=%d)", k, S);
            return 0;
        }
        Sl& s = sl[k];
        if (s.st != St::Idle) {
            proto("ERR slot %d busy", k);
            return 0;
        }
        if (cmd.kind == HarnessCmdKind::SuffixSeed) {
            for (int t : cmd.ids) {
                if (t < 0 || t >= V) { proto("ERR SUFFIX_SEED: token id out of range (vocab %d)", V); return 0; }
            }
            const size_t cap_n = static_cast<size_t>(max_ctx);
            const size_t take = std::min(cmd.ids.size(), cap_n);
            const size_t off = cmd.ids.size() - take;
            s.tok.assign(cmd.ids.begin() + static_cast<std::ptrdiff_t>(off), cmd.ids.end());
            s.tok_snap_pos = s.fed;
            if (!s.tok.empty()) {
                if (k == 0 && spec) {
                    spec->reseed_suffix(s.tok.data(), static_cast<int>(s.tok.size()));
                } else if (cfg.mtp && cfg.mtp->using_adaptive_vocab()) {
                    cfg.mtp->observe_vocab_tokens(s.tok.data(), static_cast<int>(s.tok.size()));
                }
                vocab_save.note_tokens(static_cast<int>(s.tok.size()));
            }
            proto("OK SUFFIX_SEED %d %zu", k, take);
            return 0;
        }
        if (cmd.kind == HarnessCmdKind::SlotReset) {
            E.reset_slot(k);
            s.tok.clear();
            s.tok_snap_pos = -1;
            s.fed = 0;
            s.lg.clear();
            s.has_lg = false;
            s.has_pending_commit = false;
            s.pending_commit_tok = -1;
            s.spec_prefill_ready = false;
            s.prefill_last_ids.clear();
            s.colg_ok = false;
            s.colg.clear();
            if (k == 0) {
                if (spec) spec->on_slot_reset();
                else if (cfg.mtp) cfg.mtp->on_slot_reset();
            }
            proto("OK SLOT_RESET %d", k);
            return 0;
        }
        if (cmd.kind == HarnessCmdKind::SlotTruncate) {
            int uncomm = 0;
            if (s.has_pending_commit) {
                if (cmd.new_pos <= E.slot_pos(k)) {
                    s.has_pending_commit = false;
                    s.pending_commit_tok = -1;
                    uncomm = 1;
                } else {
                    const int frc = flush_slot_pending(k, "SLOT_TRUNCATE");
                    if (frc == 2) return 2;
                    if (frc == 1) return 0;
                }
            }
            const int old_fed = E.slot_pos(k);
            uint32_t freed = 0;
            std::string terr;
            if (!E.truncate_slot(k, cmd.new_pos, freed, terr)) { emit_cmd_err("SLOT_TRUNCATE", terr); return 0; }
            s.fed = cmd.new_pos;
            truncate_suffix_tokens(s.tok, old_fed, cmd.new_pos, uncomm);
            s.tok_snap_pos = -1;
            s.has_lg = false;
            s.spec_prefill_ready = false;
            s.prefill_last_ids.clear();
            s.colg_ok = false;
            if (k == 0 && spec) spec->reset();
            proto("OK SLOT_TRUNCATE %d %d %u", k, cmd.new_pos, freed);
            return 0;
        }
        if (cmd.kind == HarnessCmdKind::GdnSave) {
            const int frc = flush_slot_pending(k, "GDN_SAVE");
            if (frc == 2) return 2;
            if (frc == 1) return 0;
            uint64_t bytes = 0;
            double ms = 0.0;
            std::string serr;
            if (!E.gdn_save(k, cmd.path, bytes, ms, serr)) { emit_cmd_err("GDN_SAVE", serr); return 0; }
            if (!s.tok.empty()) {
                verr.clear();
                (void)write_suffix_tokens(cmd.path, s.tok.data(), s.tok.size(), E.slot_pos(k), verr);
            }
            proto("OK GDN_SAVE %d %llu %.2f", k, static_cast<unsigned long long>(bytes), ms);
            return 0;
        }
        if (cmd.kind == HarnessCmdKind::GdnLoad) {
            s.has_pending_commit = false;
            s.pending_commit_tok = -1;
            int pos = 0;
            uint64_t bytes = 0;
            double ms = 0.0;
            std::string lerr;
            if (!E.gdn_load(k, cmd.path, pos, bytes, ms, lerr)) { emit_cmd_err("GDN_LOAD", lerr); return 0; }
            s.fed = pos;
            size_t loaded_toks = 0;
            verr.clear();
            (void)read_suffix_tokens(cmd.path, pos, snap_tok_buf.data(), snap_tok_buf.size(), loaded_toks, verr);
            if (loaded_toks > 0) {
                const size_t keep = std::min(loaded_toks, static_cast<size_t>(max_ctx));
                s.tok.assign(snap_tok_buf.data() + (loaded_toks - keep), snap_tok_buf.data() + loaded_toks);
                s.tok_snap_pos = pos;
            } else if (s.tok_snap_pos != pos) {
                s.tok.clear();
                s.tok_snap_pos = -1;
            }
            s.has_lg = false;
            s.spec_prefill_ready = false;
            s.prefill_last_ids.clear();
            s.colg_ok = false;
            if (k == 0 && spec) {
                spec->reset();
                if (!s.tok.empty()) spec->reseed_suffix(s.tok.data(), static_cast<int>(s.tok.size()));
            }
            proto("OK GDN_LOAD %d %d %.2f", k, pos, ms);
            return 0;
        }
        if (cmd.kind == HarnessCmdKind::KvSave) {
            const int frc = flush_slot_pending(k, "KV_SAVE");
            if (frc == 2) return 2;
            if (frc == 1) return 0;
            uint32_t written = 0, total = 0;
            uint64_t bytes = 0;
            double ms = 0.0;
            std::string serr;
            if (!E.kv_save(k, cmd.path, cmd.from_page, written, total, bytes, ms, serr)) { emit_cmd_err("KV_SAVE", serr); return 0; }
            proto("OK KV_SAVE %d %u %u %llu %.2f", k, written, total, static_cast<unsigned long long>(bytes), ms);
            return 0;
        }
        if (cmd.kind == HarnessCmdKind::KvLoad) {
            s.has_pending_commit = false;
            s.pending_commit_tok = -1;
            uint32_t loaded = 0;
            int pos = 0;
            uint64_t bytes = 0;
            double ms = 0.0;
            std::string lerr;
            if (!E.kv_load(k, cmd.path, cmd.pages, loaded, pos, bytes, ms, lerr)) { emit_cmd_err("KV_LOAD", lerr); return 0; }
            s.fed = pos;
            if (s.tok_snap_pos != pos) {
                s.tok.clear();
                s.tok_snap_pos = -1;
            }
            s.has_lg = false;
            s.spec_prefill_ready = false;
            s.prefill_last_ids.clear();
            s.colg_ok = false;
            if (k == 0 && spec) spec->reset();
            proto("OK KV_LOAD %d %u %d %.2f", k, loaded, pos, ms);
            return 0;
        }
        if (cmd.kind == HarnessCmdKind::Prefill) {
            scratch_q.reset();
            const int user_N = static_cast<int>(cmd.ids.size());
            if (user_N == 0) { proto("ERR PREFILL: empty prompt"); return 0; }
            for (int t : cmd.ids) if (t < 0 || t >= V) { proto("ERR PREFILL: token id out of range (vocab %d)", V); return 0; }
            const bool has_img = !cmd.images.empty();
            if (has_img && any_busy()) { proto("ERR image: batch slots busy"); return 0; }
            int prepended = 0;
            if (s.has_pending_commit) {
                if (has_img) {
                    const int frc = flush_slot_pending(k, "PREFILL");
                    if (frc == 2) return 2;
                    if (frc == 1) return 0;
                } else {
                    scratch_q.ids.push_back(s.pending_commit_tok);
                    prepended = 1;
                }
            }
            scratch_q.ids.insert(scratch_q.ids.end(), cmd.ids.begin(), cmd.ids.end());
            if (has_img) {
                scratch_q.images = cmd.images;
                scratch_q.has_image = true;
            }
            const double t_pic0 = now_s();
            MmPrompt mp;
            const int pr = pictures_prepare(E, cfg, scratch_q, mp);
            if (pr < 0) return 0;
            const bool mm_req = pr > 0;
            if (mm_req) {
                std::string e2;
                bool mf = false;
                mm_table_for(E, true, mp, mm_dirty, e2, mf);
                if (mf) { proto("ERR image: %s", e2.c_str()); return 2; }
            } else if (mm_dirty) {
                std::string e2;
                bool mf = false;
                const MmPrompt none;
                mm_table_for(E, false, none, mm_dirty, e2, mf);
                if (mf) { proto("ERR image: %s", e2.c_str()); return 2; }
                E.reset_slot(0);
                sl[0].tok.clear(); sl[0].tok_snap_pos = -1; sl[0].fed = 0; sl[0].has_lg = false; sl[0].colg_ok = false;
                sl[0].has_pending_commit = false; sl[0].pending_commit_tok = -1;
                if (k == 0 && prepended) { scratch_q.ids.erase(scratch_q.ids.begin()); prepended = 0; }
            }
            const int N = static_cast<int>(scratch_q.ids.size());
            if (N == 0) { proto("ERR PREFILL: empty prompt"); return 0; }
            const int cur_pos = E.slot_pos(k);
            if (cur_pos + N > max_ctx) { proto("ERR PREFILL: prompt exceeds context (%d + %d > %d)", cur_pos, N, max_ctx); return 0; }
            std::string kerr;
            if (!E.ensure_slot_kv(k, cur_pos, N, kerr)) { emit_cmd_err("PREFILL", kerr); return 0; }
            in.clear_slot_stop(k);
            in.stop.store(false);
            s.q.reset();
            s.q.ids.assign(scratch_q.ids.begin(), scratch_q.ids.end());
            s.q.has_image = scratch_q.has_image;
            if (mm_req) s.q.images = std::move(scratch_q.images);
            s.T0 = N;
            s.goal = N;
            s.start = 0;
            s.done = 0;
            s.prefill_prepended = prepended;
            s.prefill_user_N = user_N;
            s.tok_snap_pos = -1;
            s.t_prompt0 = mm_req ? t_pic0 : now_s();
            s.stop_req = false;
            s.co = false;
            s.has_lg = false;
            s.spec_prefill_ready = false;
            s.prefill_last_ids.clear();
            s.colg_ok = false;
            s.h_mm_req = mm_req;
            if (mm_req) s.h_mp = std::move(mp);
            s.lg.clear();
            s.st = St::HPrefill;
            if (k == 0 && spec) {
                if (!any_decode() && adm.empty() && !mm_req) spec->resume_at(cur_pos);
                else spec->reset();
            }
            if (!any_decode()) tps.begin_prefill(k);
            adm.push_back(k);
            return 0;
        }
        if (cmd.kind == HarnessCmdKind::Decode) {
            if (s.has_pending_commit) {
                const int frc = flush_slot_pending(k, "DECODE");
                if (frc == 2) return 2;
                if (frc == 1) return 0;
            }
            if (!s.has_lg) {
                if (!E.slot_has_xlast(k)) { proto("ERR DECODE: slot %d has no prefilled state", k); return 0; }
                std::string herr;
                if (!E.eval_slot_head(k, &s.lg, nullptr, herr)) { emit_cmd_err("DECODE", herr); return 0; }
                s.has_lg = true;
            }
            in.clear_slot_stop(k);
            in.stop.store(false);
            s.q.reset();
            s.q.max_new = cmd.max_new;
            s.fsm = PhaseTempFsm{cmd.temperature, cmd.post_temp, cmd.think_start_id, cmd.think_end_id, cmd.in_think != 0};
            s.q.temperature = s.fsm.active_temp();
            s.q.top_p = cmd.top_p;
            s.q.min_p = cmd.min_p;
            s.q.top_k = cmd.top_k;
            s.q.seed = cmd.seed;
            s.q.post_temp = cmd.post_temp;
            s.q.think_start_id = cmd.think_start_id;
            s.q.think_end_id = cmd.think_end_id;
            s.q.in_think = cmd.in_think;
            s.rng.seed(cmd.seed ? cmd.seed : static_cast<uint64_t>(rd()));
            s.stop_ids.assign(cmd.stop_ids.begin(), cmd.stop_ids.end());
            s.stop_req = false;
            s.final_commit = false;
            s.finish_reason = "length";
            s.made = 0;
            const int room = std::max(0, max_ctx - E.slot_pos(k));
            s.limit = std::min(cmd.max_new, room);
            if (s.limit <= 0) {
                proto("DONE %d 0 0.0 length", k);
                return 0;
            }
            if (s.lg.size() < static_cast<size_t>(V) || !finite_row(s.lg.data(), V)) {
                s.tok.clear(); s.tok_snap_pos = -1; s.fed = 0; s.has_lg = false; E.reset_slot(k);
                proto("DONE %d 0 0.0 nonfinite", k);
                return 0;
            }

            // Solo slot-0 speculative DECODE fast path under --parallel >= 2 (honors cmd.spec != 0 when B == 1).
            const bool stops_ok = !spec || set_spec_stop_tokens(spec.get(), cfg.eos, s.stop_ids);
            const bool can_solo_spec = (k == 0) && !any_busy() && adm.empty() && spec && !mm_dirty &&
                                       (cmd.spec != 0) && (s.limit >= 3) && stops_ok;
            if (can_solo_spec) {
                if (!E.select_slot(0)) { proto("ERR DECODE: select_slot(0) failed"); return 2; }
                bool can_spec_start = s.spec_prefill_ready && !s.prefill_last_ids.empty();
                s.spec_prefill_ready = false;
                bool spec_ran = false;
                SpecStats sstats;
                bool has_spec_seed = false;
                int spec_seed_tok = -1, spec_seed_pos = 0;
                bool have_dev_tok = false;
                int dev_tok = -1;
                bool need_save_xlast = false;
                int made = 0;
                const char* finish = "length";
                double spec_start_s = 0.0;
                const double t1 = now_s();
                double last_live_s = t1;
                tps.begin_decode(0, t1);
                auto want_dev_now = [&]() { return E.halo_mode() != 0 && s.fsm.active_temp() <= 0.0f && !s.q.has_penalty(); };
                while (made < s.limit) {
                    int next = -1;
                    if (have_dev_tok) {
                        if (dev_tok < 0 || dev_tok >= V || !E.last_argmax_finite()) { finish = "nonfinite"; break; }
                        next = dev_tok;
                        have_dev_tok = false;
                    } else {
                        if (s.lg.size() < static_cast<size_t>(V) || !finite_row(s.lg.data(), V)) { finish = "nonfinite"; break; }
                        next = pick(s.lg.data(), V, s.q, s.rng);
                    }
                    s.tok.push_back(next);
                    ++made;
                    proto("T 0 %d", next);
                    {
                        const double now = now_s();
                        const double el_ms = std::max(0.0, (now - t1 - spec_start_s) * 1000.0);
                        tps.note_decode_progress(0, static_cast<uint64_t>(made), el_ms, now);
                        if (telemetry_on && (now - last_live_s) >= 0.25) { emit_tps_live(tps, 0); last_live_s = now; }
                    }
                    s.fsm.observe(next);
                    s.q.temperature = s.fsm.active_temp();
                    const bool stopped = is_stop_tok(next, cfg.eos, s.stop_ids);
                    const bool cancelled = in.slot_stopped(0);
                    const bool done_after = stopped || cancelled || made >= s.limit;
                    if (stopped) finish = "stop";
                    else if (cancelled) finish = "cancel";
                    if (!done_after && !spec_ran && (can_spec_start || (has_spec_seed && (s.limit - made) >= 2))) {
                        spec_ran = true;
                        need_save_xlast = false;
                        const int* seed_ptr = can_spec_start ? s.prefill_last_ids.data() : &spec_seed_tok;
                        const int seed_n = can_spec_start ? static_cast<int>(s.prefill_last_ids.size()) : 1;
                        const int seed_off = can_spec_start ? s.prefill_last_off : spec_seed_pos;
                        can_spec_start = false;
                        has_spec_seed = false;
                        SpecSampling sp;
                        sp.temperature = s.fsm.think_temp; sp.top_p = s.q.top_p; sp.min_p = s.q.min_p; sp.top_k = s.q.top_k; sp.seed = s.q.seed;
                        sp.post_temp = s.fsm.post_temp; sp.think_start_id = s.fsm.think_start_id; sp.think_end_id = s.fsm.think_end_id; sp.in_think = s.fsm.in_think ? 1 : 0;
                        SpecDecoder::DecodeEnd end = SpecDecoder::DecodeEnd::Done;
                        const size_t fed_tok_idx = s.tok.size() - 1;
                        const int pos_base = E.pos();
                        const int made_before = made;
                        (void)set_spec_stop_tokens(spec.get(), cfg.eos, s.stop_ids);
                        const double ts0 = now_s();
                        const bool start_ok = spec->start(seed_ptr, seed_n, seed_off, next, err);
                        const double ts1 = now_s();
                        spec_start_s += (ts1 - ts0);
                        tps.begin_decode(0, ts1, static_cast<uint64_t>(made));
                        if (!start_ok ||
                            !spec->decode(s.tok, made, s.limit, sp, s.rng,
                                          [&](int t) {
                                              s.fsm.observe(t);
                                              s.q.temperature = s.fsm.active_temp();
                                              proto("T 0 %d", t);
                                              const double now = now_s();
                                              const double el_ms = std::max(0.0, (now - t1 - spec_start_s) * 1000.0);
                                              tps.note_decode_progress(0, static_cast<uint64_t>(made), el_ms, now);
                                              if (telemetry_on && (now - last_live_s) >= 0.25) { emit_tps_live(tps, 0); last_live_s = now; }
                                              if (is_stop_tok(t, cfg.eos, s.stop_ids)) { finish = "stop"; return false; }
                                              return true;
                                          },
                                          [&]() { if (in.slot_stopped(0)) { finish = "cancel"; return true; } return false; },
                                          &sstats, end, err)) {
                            const int committed_err = E.pos() - pos_base;
                            if (committed_err > 0 && fed_tok_idx + static_cast<size_t>(committed_err) <= s.tok.size()) {
                                E.update_slot_prefix_hash(0, s.tok.data() + fed_tok_idx, committed_err);
                            }
                            s.fed = E.slot_pos(0);
                            if (is_oom_kv_err(err)) { proto("ERR %s", err.c_str()); finish = "oom"; s.has_lg = false; break; }
                            tps.end_decode(static_cast<uint64_t>(made), std::max(0.0, (now_s() - t1 - spec_start_s) * 1000.0));
                            proto("ERR mtp: %s", err.c_str());
                            return 2;
                        }
                        const int committed = E.pos() - pos_base;
                        if (committed > 0 && fed_tok_idx + static_cast<size_t>(committed) <= s.tok.size()) {
                            E.update_slot_prefix_hash(0, s.tok.data() + fed_tok_idx, committed);
                        }
                        s.fed = E.slot_pos(0);
                        if (end == SpecDecoder::DecodeEnd::NeedPlain) {
                            if (E.slot_pos(0) < max_ctx) {
                                if (!E.ensure_slot_kv(0, E.slot_pos(0), 1, err)) { emit_cmd_err("DECODE", err); finish = "oom"; s.has_lg = false; break; }
                                dev_tok = -1;
                                const bool want_dev = want_dev_now() && (made < s.limit);
                                const int cs_k = (!want_dev && !s.q.has_penalty() && s.q.top_k >= 1 && s.q.top_k <= 64) ? s.q.top_k : 0;
                                E.set_lm_head_cs_topk(cs_k);
                                const bool fwd_ok = E.forward(&s.tok.back(), 1, 1, want_dev ? nullptr : &s.lg, err, want_dev ? &dev_tok : nullptr);
                                E.set_lm_head_cs_topk(0);
                                if (!fwd_ok) {
                                    if (is_oom_kv_err(err)) { proto("ERR %s", err.c_str()); finish = "oom"; s.has_lg = false; break; }
                                    proto("ERR forward: %s", err.c_str());
                                    return 2;
                                }
                                E.update_slot_prefix_hash(0, &s.tok.back(), 1);
                                s.fed = E.slot_pos(0);
                                need_save_xlast = true;
                                have_dev_tok = want_dev;
                                s.has_lg = !want_dev;
                                continue;
                            }
                            s.has_lg = false;
                            break;
                        }
                        if ((made - made_before) == committed && E.slot_pos(0) < max_ctx) {
                            s.has_pending_commit = true;
                            s.pending_commit_tok = s.tok.back();
                        } else if (committed > 0) {
                            if (!E.save_slot_xlast_from_spec(0, err)) { proto("ERR xlast: %s", err.c_str()); return 2; }
                        }
                        s.has_lg = false;
                        break;
                    }
                    if (done_after) {
                        if (E.slot_pos(0) < max_ctx) {
                            s.has_pending_commit = true;
                            s.pending_commit_tok = next;
                        }
                        s.has_lg = false;
                        break;
                    }
                    if (E.slot_pos(0) < max_ctx) {
                        if (!E.ensure_slot_kv(0, E.slot_pos(0), 1, err)) { emit_cmd_err("DECODE", err); finish = "oom"; s.has_lg = false; break; }
                        const int pos_before = E.slot_pos(0);
                        dev_tok = -1;
                        const bool want_dev = want_dev_now();
                        const int cs_k = (!want_dev && !s.q.has_penalty() && s.q.top_k >= 1 && s.q.top_k <= 64) ? s.q.top_k : 0;
                        E.set_lm_head_cs_topk(cs_k);
                        const bool fwd_ok = E.forward(&next, 1, 1, want_dev ? nullptr : &s.lg, err, want_dev ? &dev_tok : nullptr);
                        E.set_lm_head_cs_topk(0);
                        if (!fwd_ok) {
                            if (is_oom_kv_err(err)) { proto("ERR %s", err.c_str()); finish = "oom"; s.has_lg = false; break; }
                            proto("ERR forward: %s", err.c_str());
                            return 2;
                        }
                        E.update_slot_prefix_hash(0, &next, 1);
                        s.fed = E.slot_pos(0);
                        need_save_xlast = true;
                        have_dev_tok = want_dev;
                        s.has_lg = !want_dev;
                        if (!spec_ran && !can_spec_start) {
                            spec_seed_tok = next;
                            spec_seed_pos = pos_before;
                            has_spec_seed = true;
                        }
                    } else {
                        s.has_lg = false;
                    }
                }
                const double decode_ms = std::max(0.0, (now_s() - t1 - spec_start_s) * 1000.0);
                if (need_save_xlast && std::strcmp(finish, "nonfinite") != 0 && std::strcmp(finish, "oom") != 0) {
                    if (!E.save_slot_xlast(0, 0, err)) { proto("ERR xlast: %s", err.c_str()); return 2; }
                }
                if (std::strcmp(finish, "nonfinite") == 0) {
                    s.tok.clear(); s.tok_snap_pos = -1; s.fed = 0; s.has_lg = false;
                    s.has_pending_commit = false; s.pending_commit_tok = -1;
                    E.reset_slot(0);
                    if (spec) spec->reset();
                }
                tps.end_decode(static_cast<uint64_t>(made), decode_ms);
                if (telemetry_on && spec_ran && sstats.rounds > 0) emit_spec_stats(0, sstats);
                proto("DONE 0 %d %.1f %s", made, decode_ms, finish);
                vocab_save.note_tokens(made);
                vocab_save.maybe_save(cfg, verr);
                return 0;
            }

            s.t_dec0 = now_s();
            s.last_live_s = s.t_dec0;
            if (!any_decode()) tps.begin_decode(k, s.t_dec0);
            const int next = pick(s.lg.data(), V, s.q, s.rng);
            s.tok.push_back(next);
            s.made = 1;
            proto("T %d %d", k, next);
            s.fsm.observe(next);
            s.q.temperature = s.fsm.active_temp();
            const bool stopped = is_stop_tok(next, cfg.eos, s.stop_ids);
            const bool cancelled = in.slot_stopped(k);
            const bool done_after = stopped || cancelled || s.made >= s.limit;
            s.has_lg = false;
            if (done_after) {
                s.finish_reason = stopped ? "stop" : (cancelled ? "cancel" : "length");
                const double dec_ms = (now_s() - s.t_dec0) * 1000.0;
                if (E.slot_pos(k) < max_ctx) {
                    s.has_pending_commit = true;
                    s.pending_commit_tok = next;
                }
                if (!any_decode()) tps.end_decode(static_cast<uint64_t>(s.made), dec_ms);
                else tps.add_completed_decode(static_cast<uint64_t>(s.made), dec_ms);
                proto("DONE %d %d %.1f %s", k, s.made, dec_ms, s.finish_reason);
                vocab_save.note_tokens(s.made);
                if (!any_busy()) vocab_save.maybe_save(cfg, verr);
            } else {
                s.pending = next;
                s.st = St::HDecode;
            }
            return 0;
        }
        proto("ERR unsupported command");
        return 0;
    };

    const Q4Engine::KvStats kvs0 = E.kv_stats();
    proto("INFO engine=qwen4-engine-serve-0 arch=qwen4exp_q4_lite backend=hip model=%s layers=%d vocab=%d chunk=%d session_reuse=1 tier=%s vram_ranks=%d host_ranks=%d spec=%s images=%d image_solo=1 loop=0 batch_slots=%d kv_pages=%u%s",
          cfg.model_base.c_str(), cfg.layers, V, cfg.chunk, cfg.tier.c_str(), cfg.vram_ranks, cfg.host_ranks, cfg.mtp ? "mtp" : "off", cfg.vision && E.mm_enabled() ? 1 : 0, S, kvs0.max_pages, cfg.extra_info.c_str());
    if (cfg.seal_on_ready && global_pool().active()) global_pool().seal();
    proto("READY %d stop", max_ctx);

    for (;;) {
        // ---- lines: block when there is nothing to run, otherwise take what has arrived
        if (!any_busy()) {
            if (!in.next(line)) break;
            const int h = handle(line);
            if (h == 1) break;
            if (h == 2) return 1;
            continue;
        }
        bool quit = false;
        while (in.try_next(line)) {
            const int h = handle(line);
            if (h == 1) { quit = true; break; }
            if (h == 2) return 1;
        }
        if (quit || (in.at_eof() && !any_busy())) break;

        // ---- one prompt chunk of the oldest admission
        // (STRATA_PREFILL_YIELD_TOKENS=N, opt-in: with a slot decoding the pass reads at most N tokens - prefill_yield.hpp; off, or with no slot
        // decoding, `pass` is cfg.chunk and nothing below changes - so the decode step below comes every N prompt tokens)
        const int pass = cfg.prefill_yield_tokens > 0 ? strata::program::prefill_yield::q4_pass_tokens(cfg.chunk, cfg.prefill_yield_tokens, cfg.prefill_yield_exact, any_decode())
                                                      : cfg.chunk;
        bool any_adm_mm = false;
        for (int ak : adm) if (sl[ak].h_mm_req) any_adm_mm = true;
        if (!any_adm_mm && (adm.size() > 1 || (adm.size() == 1 && sl[adm.front()].co))) {
            // several prompts at once (BGEN / BCO / PREFILL lines that arrived together): ONE pass over the rows of all of them, so every routed expert and dense weight is read once for all the prompts.
            // The pass holds at most one chunk of rows; the shortest remainders are served in full, the longer ones share what is left.
            FixedVec<int, 64> order;
            for (int ak : adm) order.push_back(ak);
            // Stable insertion sort (0 heap allocations vs std::stable_sort's temporary buffer).
            for (size_t i = 1; i < order.size(); ++i) {
                const int key = order[i];
                const int key_rem = sl[key].goal - sl[key].done;
                size_t j = i;
                while (j > 0 && (sl[order[j - 1]].goal - sl[order[j - 1]].done) > key_rem) {
                    order[j] = order[j - 1];
                    --j;
                }
                order[j] = key;
            }
            int left = pass, cnt_rem = static_cast<int>(order.size());
            jk.clear(); jn.clear(); jw.clear(); jids.clear();
            for (int k : order) {
                const Sl& s = sl[k];
                const int share = std::max(1, left / cnt_rem--);
                const int take = std::min(std::min(s.goal - s.done, share), left);
                if (take < 1) continue;
                left -= take;
                jk.push_back(k);
                jn.push_back(take);
                jw.push_back(s.done + take >= s.goal ? 1 : 0);
                jids.insert(jids.end(), s.q.ids.begin() + s.done, s.q.ids.begin() + s.done + take);
            }
            jl.clear();
            const double tseg0 = now_s();
            if (!E.forward_segments(jk.data(), jn.data(), jw.data(), static_cast<int>(jk.size()), jids.data(), &jl, err)) { proto("ERR forward: %s", err.c_str()); return 1; }
            invalidate_slot0_spec_prefill();
            if (spec) {
                for (int sk : jk) {
                    if (sk == 0) { spec->reset(); break; }
                }
            }
            int lr = 0;
            const double tnow = now_s();
            const double seg_ms = (tnow - tseg0) * 1000.0;
            bool stopped = false;
            for (size_t j = 0; j < jk.size(); ++j) {
                const int k = jk[j];
                Sl& s = sl[k];
                const int old_done = s.done;
                s.done += jn[j];
                s.fed = E.slot_pos(k);
                const int lr_idx = jw[j] ? lr++ : -1;
                const float* row = lr_idx >= 0 ? jl.data() + static_cast<size_t>(lr_idx) * V : nullptr;
                if (s.st == St::HPrefill) {
                    if (old_done == 0 && s.prefill_prepended > 0) {
                        s.has_pending_commit = false;
                        s.pending_commit_tok = -1;
                    }
                    E.update_slot_prefix_hash(k, s.q.ids.data() + old_done, jn[j]);
                    const int tok_skip = (old_done == 0 && s.prefill_prepended > 0 && !s.tok.empty() && s.tok.back() == s.q.ids[0]) ? s.prefill_prepended : 0;
                    if (jn[j] > tok_skip) {
                        s.tok.insert(s.tok.end(), s.q.ids.begin() + old_done + tok_skip, s.q.ids.begin() + s.done);
                    }
                    s.prompt_ms = (tnow - s.t_prompt0) * 1000.0;
                    if (!any_decode()) tps.note_prefill_chunk(k, static_cast<uint64_t>(s.done), s.prompt_ms, static_cast<uint64_t>(jn[j]), seg_ms);
                    const int done_u = std::max(0, s.done - s.prefill_prepended);
                    proto("PP %d %d %.0f %.1f", done_u, s.prefill_user_N > 0 ? s.prefill_user_N : s.T0, s.prompt_ms, s.done / std::max(1e-9, s.prompt_ms / 1000.0));
                    if (telemetry_on && !any_decode()) emit_tps_live(tps, k);
                    if (jw[j]) {
                        s.lg.assign(row, row + V);
                        if (!E.save_slot_xlast(k, lr_idx, err)) { proto("ERR xlast: %s", err.c_str()); return 1; }
                        s.has_lg = true;
                        s.st = St::Idle;
                        adm_erase(k);
                        if (adm.empty() && !any_decode()) tps.end_prefill(static_cast<uint64_t>(s.T0), s.prompt_ms);
                        else tps.add_completed_prefill(static_cast<uint64_t>(s.T0), s.prompt_ms);
                        vocab_save.note_tokens(s.T0);
                        proto("PREFILLED %d %d %.1f %.1f", k, s.fed, s.prompt_ms, s.T0 / std::max(1e-9, s.prompt_ms / 1000.0));
                        if (E.opt.profile) std::fprintf(stderr, "PROFILE slot=%d N=%d pos=%d:\n%s", k, s.T0, s.fed, E.profile_report(true).c_str());
                    } else if (s.stop_req || in.slot_stopped(k)) {
                        if (s.done > 0) E.invalidate_slot_xlast(k);
                        s.st = St::Idle;
                        adm_erase(k);
                        if (adm.empty() && !any_decode()) tps.end_prefill(static_cast<uint64_t>(s.done), s.prompt_ms);
                        proto("DONE %d 0 %.1f cancel", k, s.prompt_ms);
                    }
                    continue;
                }
                if (s.co) {
                    if (!jw[j]) continue;
                    s.colg.assign(row, row + V);
                    s.colg_ok = true;
                    s.co = false;
                    s.st = St::Idle;
                    adm_erase(k);
                    proto("BCOK %d %d", k, s.T0);
                    if (!s.held.empty()) { std::string h = std::move(s.held); s.held.clear(); admit(h, false); }
                    continue;
                }
                s.prompt_ms = (tnow - s.t_prompt0) * 1000.0;
                proto("PP %d %d %.0f %.1f", s.done, s.T0, s.prompt_ms, (s.done - s.start) / std::max(1e-9, s.prompt_ms / 1000.0));
                if (jw[j]) { s.lg.assign(row, row + V); finish_admission(k, false); }
                else if (s.stop_req) finish_admission(k, true);
                else if (in.stop.load() && !stopped) { stopped = true; finish_admission(k, true); }   // STOP ends the oldest prompt still being read
            }
            if (stopped) in.stop.store(false);
        } else if (!adm.empty()) {
            const int k = adm.front();
            Sl& s = sl[k];
            E.select_slot(k);
            const int n = std::min(pass, s.T0 - s.done);
            const bool last = s.done + n >= s.T0;
            const int chunk_pos0 = E.slot_pos(k);
            const double tc0 = now_s();
            if (!last) E.hint_next(s.q.ids.data() + s.done + n, std::min(pass, s.T0 - s.done - n));
            if (s.st == St::HPrefill && s.h_mm_req) chunk_rows(E, s.h_mp, s.done, n, hcrow);
            if (s.st == St::HPrefill && s.done == 0 && E.opt.profile) E.profile_report(true);
            s.lg.clear();
            if (!E.forward(s.q.ids.data() + s.done, n, last ? 1 : 0, last ? &s.lg : nullptr, err)) {
                invalidate_slot0_spec_prefill();
                if (s.st == St::HPrefill && is_oom_kv_err(err)) {
                    if (s.done > 0) E.invalidate_slot_xlast(k);
                    if (!any_decode()) tps.end_prefill(static_cast<uint64_t>(s.done), (now_s() - s.t_prompt0) * 1000.0);
                    proto("ERR %s", err.c_str());
                    s.st = St::Idle;
                    s.h_mm_req = false;
                    adm_erase(k);
                } else {
                    proto("ERR forward: %s", err.c_str());
                    return 1;
                }
            } else if (s.st == St::HPrefill) {
                if (k != 0) invalidate_slot0_spec_prefill();
                if (s.done == 0 && s.prefill_prepended > 0) {
                    s.has_pending_commit = false;
                    s.pending_commit_tok = -1;
                }
                E.update_slot_prefix_hash(k, s.q.ids.data() + s.done, n);
                const int tok_skip = (s.done == 0 && s.prefill_prepended > 0 && !s.tok.empty() && s.tok.back() == s.q.ids[0]) ? s.prefill_prepended : 0;
                if (n > tok_skip) {
                    s.tok.insert(s.tok.end(), s.q.ids.begin() + s.done + tok_skip, s.q.ids.begin() + s.done + n);
                }
                if (k == 0 && spec && !s.h_mm_req && !any_decode()) {
                    if (last) {
                        s.prefill_last_ids.assign(s.q.ids.begin() + s.done, s.q.ids.begin() + s.done + n);
                        s.prefill_last_off = chunk_pos0;
                        s.spec_prefill_ready = true;
                    } else if (!spec->chunk(s.q.ids.data() + s.done, n, chunk_pos0, s.q.ids[s.done + n], err)) {
                        proto("ERR mtp: %s", err.c_str());
                        return 1;
                    }
                }
                if (last) {
                    if (!E.save_slot_xlast(k, 0, err)) { proto("ERR xlast: %s", err.c_str()); return 1; }
                    s.has_lg = true;
                }
                s.done += n;
                s.fed = E.slot_pos(k);
                const double now = now_s();
                s.prompt_ms = (now - s.t_prompt0) * 1000.0;
                const double chunk_ms = (now - tc0) * 1000.0;
                if (!any_decode()) tps.note_prefill_chunk(k, static_cast<uint64_t>(s.done), s.prompt_ms, static_cast<uint64_t>(n), chunk_ms);
                const int done_u = std::max(0, s.done - s.prefill_prepended);
                proto("PP %d %d %.0f %.1f", done_u, s.prefill_user_N > 0 ? s.prefill_user_N : s.T0, s.prompt_ms, s.done / std::max(1e-9, s.prompt_ms / 1000.0));
                if (telemetry_on && !any_decode()) emit_tps_live(tps, k);
                if (last) {
                    s.st = St::Idle;
                    s.h_mm_req = false;
                    adm_erase(k);
                    if (adm.empty() && !any_decode()) tps.end_prefill(static_cast<uint64_t>(s.T0), s.prompt_ms);
                    else tps.add_completed_prefill(static_cast<uint64_t>(s.T0), s.prompt_ms);
                    vocab_save.note_tokens(s.T0);
                    proto("PREFILLED %d %d %.1f %.1f", k, s.fed, s.prompt_ms, s.T0 / std::max(1e-9, s.prompt_ms / 1000.0));
                    if (E.opt.profile) std::fprintf(stderr, "PROFILE slot=%d N=%d pos=%d:\n%s", k, s.T0, s.fed, E.profile_report(true).c_str());
                } else if (s.stop_req || in.slot_stopped(k)) {
                    if (s.done > 0) E.invalidate_slot_xlast(k);
                    in.stop.store(false);
                    s.st = St::Idle;
                    s.h_mm_req = false;
                    s.spec_prefill_ready = false;
                    s.prefill_last_ids.clear();
                    adm_erase(k);
                    if (adm.empty() && !any_decode()) tps.end_prefill(static_cast<uint64_t>(s.done), s.prompt_ms);
                    proto("DONE %d 0 %.1f cancel", k, s.prompt_ms);
                }
            } else {
                invalidate_slot0_spec_prefill();
                s.done += n;
                s.fed = s.done;
                s.prompt_ms = (now_s() - s.t_prompt0) * 1000.0;
                proto("PP %d %d %.0f %.1f", s.done, s.T0, s.prompt_ms, (s.done - s.start) / std::max(1e-9, s.prompt_ms / 1000.0));
                if (last) finish_admission(k, false);
                else if (in.stop.load() || s.stop_req) { in.stop.store(false); finish_admission(k, true); }
            }
        }

        // ---- one decode step for every decoding slot (both legacy BGEN and harness DECODE)
        rows.clear();
        ids.clear();
        bool need_lg = false;
        for (int k = 0; k < S; ++k) {
            Sl& s = sl[k];
            if (s.st != St::Decode && s.st != St::HDecode) continue;
            if (s.st == St::Decode) {
                if (s.stop_req) { end_slot(k, "cancel"); continue; }
                rows.push_back(k);
                ids.push_back(s.pending);
                need_lg = need_lg || s.q.temperature > 0.0f || s.q.has_penalty();
            } else {
                if (s.stop_req || in.slot_stopped(k)) {
                    const double dec_ms = (now_s() - s.t_dec0) * 1000.0;
                    if (E.slot_pos(k) < max_ctx) {
                        s.has_pending_commit = true;
                        s.pending_commit_tok = s.pending;
                    }
                    s.st = St::Idle;
                    s.final_commit = false;
                    s.has_lg = false;
                    if (!any_decode()) tps.end_decode(static_cast<uint64_t>(s.made), dec_ms);
                    else tps.add_completed_decode(static_cast<uint64_t>(s.made), dec_ms);
                    proto("DONE %d %d %.1f cancel", k, s.made, dec_ms);
                    vocab_save.note_tokens(s.made);
                    if (!any_busy()) vocab_save.maybe_save(cfg, verr);
                    continue;
                }
                std::string kerr;
                if (!E.ensure_slot_kv(k, E.slot_pos(k), 1, kerr)) {
                    emit_cmd_err("DECODE", kerr);
                    const double dec_ms = (now_s() - s.t_dec0) * 1000.0;
                    s.st = St::Idle;
                    s.final_commit = false;
                    if (!any_decode()) tps.end_decode(static_cast<uint64_t>(s.made), dec_ms);
                    else tps.add_completed_decode(static_cast<uint64_t>(s.made), dec_ms);
                    proto("DONE %d %d %.1f oom", k, s.made, dec_ms);
                    continue;
                }
                rows.push_back(k);
                ids.push_back(s.pending);
                need_lg = need_lg || (s.q.temperature > 0.0f || s.q.has_penalty());
            }
        }
        if (rows.empty()) continue;
        const int B = static_cast<int>(rows.size());
        am.assign(B, -1);
        bool fwd_ok = false;
        if (B == 1) {
            if (!E.select_slot(rows[0])) { proto("ERR forward: select_slot(%d) failed", rows[0]); return 1; }
            fwd_ok = E.forward(ids.data(), 1, 1, need_lg ? &lgall : nullptr, err, am.data());
        } else {
            fwd_ok = E.forward_batch(rows.data(), ids.data(), B, need_lg ? &lgall : nullptr, err, am.data());
        }
        if (!fwd_ok) { proto("ERR forward: %s", err.c_str()); return 1; }
        invalidate_slot0_spec_prefill();
        if (rows.front() == 0 && spec) spec->reset();
        const double step_now = now_s();
        int step_hdec_cnt = 0;
        int step_hdec_slot = -1;
        uint64_t step_agg_toks = 0;
        double step_agg_ms = 0.0;
        for (int r = 0; r < B; ++r) {
            const int k = rows[r];
            Sl& s = sl[k];
            s.fed = E.slot_pos(k);
            if (s.st == St::HDecode) {
                E.update_slot_prefix_hash(k, &ids[r], 1);
                if (s.final_commit) {
                    if (!E.save_slot_xlast(k, r, err)) { proto("ERR xlast: %s", err.c_str()); return 1; }
                    if (need_lg) {
                        float* row = lgall.data() + static_cast<size_t>(r) * V;
                        s.lg.assign(row, row + V);
                        s.has_lg = true;
                    } else {
                        s.has_lg = false;
                    }
                    proto("DONE %d %d %.1f %s", k, s.made, (step_now - s.t_dec0) * 1000.0, s.finish_reason);
                    s.st = St::Idle;
                    s.final_commit = false;
                    continue;
                }
                int next = am[r];
                if (need_lg && (s.q.temperature > 0.0f || s.q.has_penalty())) {
                    float* row = lgall.data() + static_cast<size_t>(r) * V;
                    if (!finite_row(row, V)) {
                        s.tok.clear(); s.fed = 0; s.has_lg = false; E.reset_slot(k);
                        proto("DONE %d %d %.1f nonfinite", k, s.made, (step_now - s.t_dec0) * 1000.0);
                        s.st = St::Idle;
                        continue;
                    }
                    apply_penalties(row, V, s.q, s.tok, cnt);
                    next = pick(row, V, s.q, s.rng);
                } else if (next < 0 || next >= V) {
                    s.tok.clear(); s.fed = 0; s.has_lg = false; E.reset_slot(k);
                    proto("DONE %d %d %.1f nonfinite", k, s.made, (step_now - s.t_dec0) * 1000.0);
                    s.st = St::Idle;
                    continue;
                }
                s.tok.push_back(next);
                ++s.made;
                proto("T %d %d", k, next);
                const double dec_ms = (step_now - s.t_dec0) * 1000.0;
                s.fsm.observe(next);
                s.q.temperature = s.fsm.active_temp();
                const bool stopped = is_stop_tok(next, cfg.eos, s.stop_ids);
                const bool cancelled = s.stop_req || in.slot_stopped(k);
                if (stopped || cancelled || s.made >= s.limit) {
                    s.finish_reason = stopped ? "stop" : (cancelled ? "cancel" : "length");
                    if (E.slot_pos(k) < max_ctx) {
                        s.has_pending_commit = true;
                        s.pending_commit_tok = next;
                    } else {
                        if (!E.save_slot_xlast(k, r, err)) { proto("ERR xlast: %s", err.c_str()); return 1; }
                    }
                    s.st = St::Idle;
                    s.final_commit = false;
                    s.has_lg = false;
                    if (!any_decode()) tps.end_decode(static_cast<uint64_t>(s.made), dec_ms);
                    else tps.add_completed_decode(static_cast<uint64_t>(s.made), dec_ms);
                    proto("DONE %d %d %.1f %s", k, s.made, dec_ms, s.finish_reason);
                    vocab_save.note_tokens(s.made);
                    if (!any_busy()) vocab_save.maybe_save(cfg, verr);
                } else {
                    s.pending = next;
                    ++step_hdec_cnt;
                    step_hdec_slot = k;
                    step_agg_toks += static_cast<uint64_t>(s.made);
                    step_agg_ms = std::max(step_agg_ms, dec_ms);
                }
                continue;
            }
            int next = am[r];
            if (need_lg && (s.q.temperature > 0.0f || s.q.has_penalty())) {
                float* row = lgall.data() + static_cast<size_t>(r) * V;
                if (!finite_row(row, V)) { end_slot(k, "nonfinite"); continue; }
                apply_penalties(row, V, s.q, s.tok, cnt);
                next = pick(row, V, s.q, s.rng);
            }
            s.tok.push_back(next);
            ++s.made;
            proto("BT %d %d", k, next);
            s.fsm.observe(next);
            s.q.temperature = s.fsm.active_temp();
            if (is_eos(next)) end_slot(k, "stop");
            else if (s.made >= s.limit) end_slot(k, "length");
            else s.pending = next;
        }
        if (step_hdec_cnt > 0) {
            const int live_slot = (step_hdec_cnt == 1) ? step_hdec_slot : -1;
            tps.note_decode_progress(live_slot, step_agg_toks, step_agg_ms, step_now);
            if (telemetry_on) {
                for (int r = 0; r < B; ++r) {
                    const int k = rows[r];
                    if (sl[k].st == St::HDecode && (step_now - sl[k].last_live_s) >= 0.25) {
                        emit_tps_live(tps, k);
                        sl[k].last_live_s = step_now;
                    }
                }
            }
        }
    }
    return 0;
}

}  // namespace strata::q4lite
