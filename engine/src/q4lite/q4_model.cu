// src/q4lite/q4_model.cu - see q4_model.hpp
#include "q4_model.hpp"
#include "q4_arch_switches.hpp"
#include "q4_moe.hpp"
#include "q4_tier.hpp"
#include "q4_halo.hpp"
#include "q4/mem_pool.hpp"
#include "strata/core/q4_arch_switch.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>

namespace strata::q4lite {

namespace {
constexpr size_t kAlign = 256;
constexpr size_t kStage = 64ull << 20;
inline size_t align_up(size_t n, size_t a = kAlign) { return (n + a - 1) / a * a; }
std::string cuda_err(cudaError_t e, const std::string& what) { return what + ": " + cudaGetErrorString(e); }
}  // namespace

struct LoaderImpl {
    GpuModel& m;
    const Q4File& f;
    const LoadOptions& opt;
    std::string& err;
    bool dry = true;
    bool stream_pack = false;
    bool bf16_gates = false;
    size_t cursor = 0;
    uint8_t* stage = nullptr;
    uint8_t* d_stage = nullptr;
    bool stage_from_pool = false;
    bool d_stage_from_pool = false;
    uint64_t verify_fail = 0;

    LoaderImpl(GpuModel& mm, const Q4File& ff, const LoadOptions& o, std::string& e) : m(mm), f(ff), opt(o), err(e) {}
    ~LoaderImpl() { release_stage(); }

    bool ensure_stage() {
        if (stage) return true;
        if (global_pool().active()) {
            void* st = global_pool().alloc(ArenaKind::HostControl, kStage, kAlign, "q4_load_stage", err);
            if (!st) return false;
            stage = static_cast<uint8_t*>(st);
            stage_from_pool = true;
            return true;
        }
        void* st = nullptr;
        cudaError_t e = cudaMallocHost(&st, kStage);
        if (e != cudaSuccess) { err = cuda_err(e, "cudaMallocHost (stage)"); return false; }
        stage = static_cast<uint8_t*>(st);
        stage_from_pool = false;
        return true;
    }

    void release_d_stage() {
        if (!d_stage) return;
        if (d_stage_from_pool) {
            if (global_pool().active()) global_pool().free_slice(ArenaKind::Scratch, d_stage);
        } else {
            cudaFree(d_stage);
        }
        d_stage = nullptr;
        d_stage_from_pool = false;
    }

    void release_stage() {
        release_d_stage();
        if (!stage) return;
        if (stage_from_pool) {
            if (global_pool().active()) global_pool().free_slice(ArenaKind::HostControl, stage);
        } else {
            cudaFreeHost(stage);
        }
        stage = nullptr;
        stage_from_pool = false;
    }

    size_t slot(size_t bytes) { const size_t at = cursor; cursor += align_up(bytes); return at; }
    const uint8_t* dev(size_t at) const { return dry ? nullptr : m.arena_ + at; }

    bool put_bytes(size_t at, const void* host, size_t n) {
        if (dry) return true;
        if (m.arena_host_) {
            std::memcpy(m.arena_host_ + at, host, n);
            return true;
        }
        cudaError_t e = cudaMemcpy(m.arena_ + at, host, n, cudaMemcpyHostToDevice);
        if (e != cudaSuccess) { err = cuda_err(e, "cudaMemcpy H2D"); return false; }
        return true;
    }

    bool upload_raw(const TensorInfo& t, int section, size_t at) {
        if (dry) return true;
        const uint64_t base = f.section_offset(section) + t.off;
        if (m.arena_host_) {
            for (uint64_t done = 0; done < t.bytes; done += kStage) {
                const size_t n = static_cast<size_t>(std::min<uint64_t>(kStage, t.bytes - done));
                if (!f.reader().read_at(base + done, m.arena_host_ + at + done, n, err)) return false;
                if (opt.verify_upload) {
                    std::vector<uint8_t> back(n);
                    cudaMemcpy(back.data(), m.arena_ + at + done, n, cudaMemcpyDeviceToHost);
                    if (std::memcmp(back.data(), m.arena_host_ + at + done, n) != 0) ++verify_fail;
                }
            }
            return true;
        }
        if (!ensure_stage()) return false;
        for (uint64_t done = 0; done < t.bytes; done += kStage) {
            const size_t n = static_cast<size_t>(std::min<uint64_t>(kStage, t.bytes - done));
            if (!f.reader().read_at(base + done, stage, n, err)) return false;
            cudaError_t e = cudaMemcpy(m.arena_ + at + done, stage, n, cudaMemcpyHostToDevice);
            if (e != cudaSuccess) { err = cuda_err(e, "cudaMemcpy H2D"); return false; }
            if (opt.verify_upload) {
                std::vector<uint8_t> back(n);
                cudaMemcpy(back.data(), m.arena_ + at + done, n, cudaMemcpyDeviceToHost);
                if (std::memcmp(back.data(), stage, n) != 0) ++verify_fail;
            }
        }
        return true;
    }

    const TensorInfo* find(const std::string& name, int section = 1) {
        const TensorInfo* t = section == 1 ? f.man().find(name) : f.man().find2(name);
        if (!t) err = "the file has no tensor " + name;
        return t;
    }

    bool shape_is(const TensorInfo& t, std::initializer_list<int64_t> want) {
        bool ok = t.shape.size() == want.size();
        size_t i = 0;
        for (auto w : want) ok = ok && i < t.shape.size() && t.shape[i++] == w;
        if (!ok) {
            std::string a, b;
            for (auto d : t.shape) a += std::to_string(d) + " ";
            for (auto d : want) b += std::to_string(d) + " ";
            err = "tensor " + t.name + " has shape [ " + a + "], expected [ " + b + "]";
        }
        return ok;
    }

    // S_K matrix [rows, cols] or pre-swizzled TILE_16x64_W32_SOA (S8_K_T16, code 16).
    // When stream_pack && pack_ok && code == 8 (row-major S8_K), stream-repacks directly into (qp, ep) inside arena_.
    bool mat(const std::string& name, int rows, int cols, DevMat& out, bool pack_ok = true) {
        const TensorInfo* t = find(name);
        if (!t || !shape_is(*t, {rows, cols})) return false;
        if (ling32::fmt_is_s8k_t16(t->fmt)) {
            if ((rows % 16) != 0 || (cols % 256) != 0) {
                err = "tensor " + name + ": S8_K_T16 requires rows%16==0 and cols%256==0";
                return false;
            }
            const auto info = artifact::opt_tile_layout_info(artifact::OptCodecTag::S8K_T16x64,
                                                             static_cast<uint32_t>(rows), static_cast<uint32_t>(cols));
            if (info.total_bytes == 0 || t->bytes != info.total_bytes) {
                err = "tensor " + name + ": S8_K_T16 byte count mismatch";
                return false;
            }
            const size_t at = slot(t->bytes);
            if (!upload_raw(*t, 1, at)) return false;
            out.p = dev(at);
            out.code = ling32::kCodeS8KT16;
            out.rows = rows;
            out.cols = cols;
            out.qp = nullptr;
            out.ep = nullptr;
            m.trunk_bytes += t->bytes;
            return true;
        }
        if (!ling32::fmt_is_sk(t->fmt)) { err = "tensor " + name + " is not an S_K matrix (" + t->fmt_str + ")"; return false; }
        if (cols % 256) { err = "tensor " + name + ": cols not a multiple of 256"; return false; }
        const int code = ling32::fmt_sk_code(t->fmt);
        if (t->bytes != static_cast<uint64_t>(rows) * (cols / 256) * sk_bytes(code)) { err = "tensor " + name + ": byte count"; return false; }
        if (stream_pack && pack_ok && code == 8) {
            const size_t qb = static_cast<size_t>(rows) * cols, eb = static_cast<size_t>(rows) * (cols / 64) * 4;
            const size_t q_at = slot(qb), e_at = slot(eb);
            out.p = nullptr;
            out.code = code;
            out.rows = rows;
            out.cols = cols;
            out.qp = dry ? nullptr : reinterpret_cast<const int8_t*>(dev(q_at));
            out.ep = dry ? nullptr : reinterpret_cast<const float*>(dev(e_at));
            m.trunk_bytes += qb + eb;
            if (!dry) {
                const size_t row_b = static_cast<size_t>(cols / 256) * sk_bytes(8);
                const int max_r = std::max(1, static_cast<int>(kStage / row_b));
                const uint64_t base = f.section_offset(1) + t->off;
                int8_t* qd = reinterpret_cast<int8_t*>(m.arena_ + q_at);
                float* ed = reinterpret_cast<float*>(m.arena_ + e_at);
                for (int r0 = 0; r0 < rows; r0 += max_r) {
                    const int nr = std::min(max_r, rows - r0);
                    const size_t nb = static_cast<size_t>(nr) * row_b;
                    if (!f.reader().read_at(base + static_cast<uint64_t>(r0) * row_b, stage, nb, err)) return false;
                    cudaError_t e = cudaMemcpy(d_stage, stage, nb, cudaMemcpyHostToDevice);
                    if (e != cudaSuccess) { err = cuda_err(e, "cudaMemcpy H2D (S8_K stage)"); return false; }
                    ling32::gpu::repack_s8(d_stage, nr, cols, qd + static_cast<size_t>(r0) * cols, ed + static_cast<size_t>(r0) * (cols / 64), 0);
                }
                cudaError_t se = cudaDeviceSynchronize();
                if (se != cudaSuccess) { err = cuda_err(se, "repack_s8 (inline)"); return false; }
                m.packed_bytes += qb + eb;
            }
            return true;
        }
        const size_t at = slot(t->bytes);
        if (!upload_raw(*t, 1, at)) return false;
        out.p = dev(at);
        out.code = code;
        out.rows = rows;
        out.cols = cols;
        m.trunk_bytes += t->bytes;
        return true;
    }

    // float32 vector / matrix on the device (F32 as is; BF16 / F16 / S_K widened on the host).  shape (optional): checked when non-empty.
    bool f32(const std::string& name, int64_t numel, const float*& out) {
        const TensorInfo* t = find(name);
        if (!t) return false;
        if (t->numel() != numel) { err = "tensor " + name + " has " + std::to_string(t->numel()) + " elements, expected " + std::to_string(numel); return false; }
        const size_t at = slot(static_cast<size_t>(numel) * 4);
        if (!dry) {
            std::vector<float> v;
            if (!f.read_float(*t, 1, v, err) || !put_bytes(at, v.data(), v.size() * 4)) return false;
        }
        out = reinterpret_cast<const float*>(dev(at));
        m.trunk_bytes += static_cast<uint64_t>(numel) * 4;
        return true;
    }

    // BF16 vector / matrix on the device (BF16 uploaded directly when stored as BF16 on file; F32 / F16 / S_K converted via RNE).
    bool bf16(const std::string& name, int64_t numel, const uint16_t*& out) {
        const TensorInfo* t = find(name);
        if (!t) return false;
        if (t->numel() != numel) { err = "tensor " + name + " has " + std::to_string(t->numel()) + " elements, expected " + std::to_string(numel); return false; }
        const size_t nb = static_cast<size_t>(numel) * 2;
        const size_t at = slot(nb);
        if (!dry) {
            if (t->fmt_str == "BF16" && t->bytes == nb) {
                if (!upload_raw(*t, 1, at)) return false;
            } else {
                std::vector<float> v;
                if (!f.read_float(*t, 1, v, err)) return false;
                std::vector<uint16_t> vb(v.size());
                for (size_t i = 0; i < v.size(); ++i) {
                    uint32_t u = 0;
                    std::memcpy(&u, &v[i], 4);
                    if ((u & 0x7FFFFFFFu) > 0x7F800000u) vb[i] = static_cast<uint16_t>((u >> 16) | 0x0040u);
                    else { u += 0x7FFFu + ((u >> 16) & 1u); vb[i] = static_cast<uint16_t>(u >> 16); }
                }
                if (!put_bytes(at, vb.data(), nb)) return false;
            }
        }
        out = reinterpret_cast<const uint16_t*>(dev(at));
        m.trunk_bytes += nb;
        return true;
    }

    bool hc(const std::string& p, HcWeights& h, bool inject) {
        const Q4Cfg& c = m.cfg;
        const int hd = c.hcD();
        if (!f32(p + ".hc_norm.weight", hd, h.norm) || !mat(p + ".input_mix_weight_down.weight", c.hc_rank, hd, h.down) ||
            !mat(p + ".input_mix_weight_up.weight", hd, c.hc_rank, h.up))
            return false;
        if (inject && !mat(p + ".block_inject_weight.weight", c.hc, hd, h.inject)) return false;
        return true;
    }

    bool trunk() {
        const Q4Cfg& c = m.cfg;
        const int D = c.D;
        const std::string lm = "model.language_model.";
        if (!mat("lm_head.weight", c.V, D, m.head)) return false;
        if (opt.embed_on_disk) {
            const TensorInfo* t = find(lm + "embed_tokens.weight");
            if (!t) return false;
            if (!ling32::fmt_is_sk(t->fmt) || ling32::fmt_sk_code(t->fmt) != 8) { err = "embed_tokens is not S8_K"; return false; }
            if (D % 256 != 0) { err = "embed_tokens: D not a multiple of 256"; return false; }
            const size_t row_bytes = static_cast<size_t>(D / 256) * sk_bytes(8);
            if (t->bytes != static_cast<uint64_t>(c.V) * row_bytes) { err = "embed_tokens: byte count"; return false; }
            if (!dry) {
                uint64_t off = 0;
                if (!f.tensor_file_offset(*t, 1, off, err)) return false;
                if (!m.embed_disk.init(f.path(), off, c.V, row_bytes, opt.embed_cache_rows, err)) return false;
            }
            m.embed.code = 8; m.embed.rows = c.V; m.embed.cols = D;
        } else if (opt.embed_on_host) {
            const TensorInfo* t = find(lm + "embed_tokens.weight");
            if (!t) return false;
            if (!ling32::fmt_is_sk(t->fmt) || ling32::fmt_sk_code(t->fmt) != 8) { err = "embed_tokens is not S8_K"; return false; }
            if (D % 256 != 0) { err = "embed_tokens: D not a multiple of 256"; return false; }
            const size_t row_bytes = static_cast<size_t>(D / 256) * sk_bytes(8);
            if (t->bytes != static_cast<uint64_t>(c.V) * row_bytes) { err = "embed_tokens: byte count"; return false; }
            if (!dry) {
                void* hp = nullptr;
                if (global_pool().active()) {
                    hp = global_pool().alloc(ArenaKind::HostControl, static_cast<size_t>(t->bytes), kAlign, "q4_embed_host", err);
                    if (!hp) return false;
                    m.h_embed_from_pool_ = true;
                } else {
                    cudaError_t e = cudaMallocHost(&hp, static_cast<size_t>(t->bytes));
                    if (e != cudaSuccess) { err = cuda_err(e, "cudaMallocHost (embed_tokens)"); return false; }
                    m.h_embed_from_pool_ = false;
                }
                m.h_embed_buf_ = static_cast<uint8_t*>(hp);
                if (!f.read_tensor(*t, 1, hp, err)) return false;
                m.h_embed = m.h_embed_buf_;
            }
            m.embed.code = 8; m.embed.rows = c.V; m.embed.cols = D;
        } else if (!mat(lm + "embed_tokens.weight", c.V, D, m.embed, false)) {
            return false;
        }
        if (m.embed.code != 8) { err = "embed_tokens is not S8_K"; return false; }
        if (!hc(lm + "hyper_connection_mixer", m.mixer, false)) return false;
        if (!dry && opt.on_progress) opt.on_progress(m.trunk_bytes);
        m.layers.assign(c.n_layers, Layer{});
        for (int il = 0; il < c.n_layers; ++il) {
            Layer& L = m.layers[il];
            const std::string p = lm + "layers." + std::to_string(il);
            L.is_full = c.is_full[il] != 0;
            if (!hc(p + ".attn_hyper_connection", L.hc_attn, true) || !hc(p + ".mlp_hyper_connection", L.hc_mlp, true)) return false;
            if (L.is_full) {
                AttnLayer& a = L.attn;
                const std::string pa = p + ".self_attn";
                if (!mat(pa + ".q_proj.weight", c.n_head * 2 * c.head_dim, D, a.q) || !mat(pa + ".k_proj.weight", c.kv_dim(), D, a.k) || !mat(pa + ".v_proj.weight", c.kv_dim(), D, a.v) ||
                    !mat(pa + ".o_proj.weight", D, c.q_dim(), a.o) || !f32(pa + ".q_norm.weight", c.head_dim, a.q_norm) || !f32(pa + ".k_norm.weight", c.head_dim, a.k_norm) ||
                    !mat(pa + ".indexer.index_qk_proj.weight", (c.ix_heads + c.ix_kv_heads) * c.ix_dim, D, a.ix_qk) ||
                    !f32(pa + ".indexer.q_layernorm.weight", c.ix_dim, a.ix_q_ln) || !f32(pa + ".indexer.k_layernorm.weight", c.ix_dim, a.ix_k_ln))
                    return false;
            } else {
                GdnLayer& g = L.gdn;
                const std::string pa = p + ".linear_attn";
                const bool ab_ok = bf16_gates
                    ? (bf16(pa + ".in_proj_a.weight", int64_t(c.gdn_vheads) * D, g.a_bf16) && bf16(pa + ".in_proj_b.weight", int64_t(c.gdn_vheads) * D, g.b_bf16))
                    : (f32(pa + ".in_proj_a.weight", int64_t(c.gdn_vheads) * D, g.a) && f32(pa + ".in_proj_b.weight", int64_t(c.gdn_vheads) * D, g.b));
                if (!mat(pa + ".in_proj_qkv.weight", c.conv_dim(), D, g.qkv) || !mat(pa + ".in_proj_z.weight", c.val_dim(), D, g.z) || !mat(pa + ".out_proj.weight", D, c.val_dim(), g.out) ||
                    !ab_ok ||
                    !f32(pa + ".conv1d.weight", int64_t(c.conv_dim()) * c.conv_k, g.conv) || !f32(pa + ".A_log", c.gdn_vheads, g.A_log) ||
                    !f32(pa + ".dt_bias", c.gdn_vheads, g.dt_bias) || !f32(pa + ".norm.weight", c.gdn_vdim, g.norm))
                    return false;
            }
            MoeLayer& e = L.moe;
            const std::string pm = p + ".mlp";
            const bool gate_ok = bf16_gates
                ? bf16(pm + ".gate.weight", int64_t(c.n_exp) * D, e.gate_bf16)
                : f32(pm + ".gate.weight", int64_t(c.n_exp) * D, e.gate);
            const bool pack_sh = true;
            if (!gate_ok || !mat(pm + ".shared_expert.gate_proj.weight", c.I_shared, D, e.sh_gate, pack_sh) ||
                !mat(pm + ".shared_expert.up_proj.weight", c.I_shared, D, e.sh_up, pack_sh) || !mat(pm + ".shared_expert.down_proj.weight", D, c.I_shared, e.sh_down, pack_sh) ||
                !f32(pm + ".shared_expert_gate.weight", D, e.sh_gate_w))
                return false;
            if (c.has_ple(il)) {
                PleLayer& pl = L.ple;
                const std::string pp = p + ".ple";
                pl.present = true;
                if (!f32(pp + ".conv1d.weight", int64_t(c.hcD()) * c.ple_conv_k, pl.conv) || !mat(pp + ".key_proj.weight", c.hcD(), c.ple_dim, pl.key) ||
                    !mat(pp + ".value_proj.weight", D, c.ple_dim, pl.value) || !f32(pp + ".norm_key.weight", c.hcD(), pl.norm_key) ||
                    !f32(pp + ".norm_query.weight", c.hcD(), pl.norm_query) || !f32(pp + ".norm_conv.weight", c.hcD(), pl.norm_conv))
                    return false;
            }
            if (!dry && opt.on_progress && (((il + 1) & 3) == 0 || il + 1 == c.n_layers)) opt.on_progress(m.trunk_bytes);
        }
        return true;
    }

    // Section 4 -> one device block (direct read into mapped WeightsNonCoherent when available, else staged H2D)
    bool experts() {
        const uint64_t total = f.section_bytes(4), base = f.section_offset(4);
        const size_t sec4_align = f.reader().is_section_2m_aligned(4) ? static_cast<size_t>(artifact::STRATA_ALIGN_2M) : kAlign;
        if (global_pool().active()) {
            void* sec4_h = nullptr;
            void* sec4_d = global_pool().alloc(ArenaKind::WeightsNonCoherent, static_cast<size_t>(total), sec4_align,
                                               "q4_experts", err, &sec4_h);
            if (!sec4_d) return false;
            m.sec4_ = static_cast<uint8_t*>(sec4_d);
            m.sec4_host_ = static_cast<uint8_t*>(sec4_h);
            m.sec4_from_pool_ = true;
        } else {
            cudaError_t e = cudaMalloc(reinterpret_cast<void**>(&m.sec4_), static_cast<size_t>(total));
            if (e != cudaSuccess) { err = cuda_err(e, "cudaMalloc (experts, " + std::to_string(total >> 20) + " MiB)"); return false; }
            m.sec4_host_ = nullptr;
            m.sec4_from_pool_ = false;
        }
        if (m.sec4_host_) {
            for (uint64_t done = 0; done < total; done += kStage) {
                const size_t n = static_cast<size_t>(std::min<uint64_t>(kStage, total - done));
                if (!f.reader().read_at(base + done, m.sec4_host_ + done, n, err)) return false;
            }
        } else {
            if (!ensure_stage()) return false;
            for (uint64_t done = 0; done < total; done += kStage) {
                const size_t n = static_cast<size_t>(std::min<uint64_t>(kStage, total - done));
                if (!f.reader().read_at(base + done, stage, n, err)) return false;
                cudaError_t e = cudaMemcpy(m.sec4_ + done, stage, n, cudaMemcpyHostToDevice);
                if (e != cudaSuccess) { err = cuda_err(e, "cudaMemcpy H2D (experts)"); return false; }
            }
        }
        m.d_sec4 = m.sec4_;
        m.expert_bytes = total;
        return true;
    }
};

std::unordered_set<const uint8_t*>& s8f_skip() { static std::unordered_set<const uint8_t*> s; return s; }

bool GpuModel::load(const Q4File& f, const LoadOptions& opt, std::string& err) {
    release();
    const auto t0 = std::chrono::steady_clock::now();
    cfg = f.cfg();
    sxd_is_inv = f.reader().sxd_is_inv();
    has_2m_aligned_weights = f.reader().has_2m_aligned_weights();
    tile_layout_id = f.reader().tile_layout_id();
    if (cudaSetDevice(opt.device) != cudaSuccess) { err = "cudaSetDevice failed"; return false; }
    device_ = opt.device;
    LoaderImpl L(*this, f, opt, err);
    {
        const bool pack_on = strata::core::q4_arch_flag("STRATA_Q4_PACK_S8");
        const char* np1 = std::getenv("STRATA_Q4_NO_PACKED");
        const char* np2 = std::getenv("STRATA_Q4_NO_PACK");
        const char* pf = std::getenv("STRATA_Q4_PF_I8");
        const char* pft = std::getenv("STRATA_Q4_PF_I8_TRUNK");
        bool ok = pack_on && !(np1 && np1[0] == '1') && !np2;
#if defined(STRATA_USE_HIP)
        // HIP: stream-pack inline when the register-direct int8 WMMA trunk path is active (gfx11 / gfx12 default); keep Strix Halo wire-direct unless STRATA_Q4_PACK_S8=1 explicitly
        cudaDeviceProp dp{};
        const bool wmma_card = cudaGetDeviceProperties(&dp, device_) == cudaSuccess && (std::strncmp(dp.gcnArchName, "gfx11", 5) == 0 || std::strncmp(dp.gcnArchName, "gfx12", 5) == 0);
        const bool halo_keep_raw = halo_q4_mode(device_) != 0 && !strata::core::q4_arch_env_set("STRATA_Q4_PACK_S8");
        ok = ok && wmma_card && !halo_keep_raw && !(pf && pf[0] == '0') && !(pft && pft[0] == '0');
#else
        (void) pf; (void) pft;
#endif
        L.stream_pack = ok;
#if defined(STRATA_USE_HIP)
        // On bandwidth-bound 80 GB/s DDR5 UMA (gfx1103), native BF16 routers & GDN a/b gates save ~47.5 MiB/tok
        // and ~47.5 MiB RAM with 0.0-ULP fidelity (checkpoints store these tensors in BF16).
        L.bf16_gates = strata::core::q4_arch_env_set("STRATA_Q4_BF16_GATES")
                           ? strata::core::q4_arch_flag("STRATA_Q4_BF16_GATES", /*lossy=*/true)
                           : halo_q4_is_gfx1103(device_);
#else
        L.bf16_gates = strata::core::q4_arch_flag("STRATA_Q4_BF16_GATES", /*lossy=*/true);
#endif
    }
    // pass 1: size
    L.dry = true;
    if (!L.trunk()) return false;
    arena_size_ = align_up(L.cursor);
    trunk_bytes = 0;
    layers.clear();
    size_t freeb = 0, totalb = 0;
    freeb = static_cast<size_t>(q4_free_device_bytes(device_, nullptr)); (void)totalb;
    const uint64_t need = arena_size_ + (opt.load_experts ? f.section_bytes(4) : 0) + opt.reserve_bytes;
    if (need > freeb) {
        err = std::string(global_pool().active() ? "OOM_POOL: " : "") +
              "not enough device memory: need " + std::to_string(need >> 20) + " MiB (trunk " + std::to_string(arena_size_ >> 20) + " + experts " +
              std::to_string((opt.load_experts ? f.section_bytes(4) : 0) >> 20) + " + reserve), free " + std::to_string(freeb >> 20) + " MiB";
        return false;
    }
    const size_t trunk_align = f.reader().is_section_2m_aligned(1) ? static_cast<size_t>(artifact::STRATA_ALIGN_2M) : kAlign;
    cudaError_t e = cudaSuccess;
    if (global_pool().active()) {
        void* arena_h = nullptr;
        void* arena_d = global_pool().alloc(ArenaKind::WeightsNonCoherent, arena_size_, trunk_align,
                                            "q4_trunk", err, &arena_h);
        if (!arena_d) return false;
        arena_ = static_cast<uint8_t*>(arena_d);
        arena_host_ = static_cast<uint8_t*>(arena_h);
        arena_from_pool_ = true;
    } else {
        e = cudaMalloc(reinterpret_cast<void**>(&arena_), arena_size_);
        if (e != cudaSuccess) { err = cuda_err(e, "cudaMalloc (trunk arena)"); return false; }
        arena_host_ = nullptr;
        arena_from_pool_ = false;
    }
    if (L.stream_pack) {
        if (!L.ensure_stage()) return false;
        if (global_pool().active()) {
            void* ds = global_pool().alloc(ArenaKind::Scratch, kStage, kAlign, "q4_repack_stage", err);
            if (!ds) return false;
            L.d_stage = static_cast<uint8_t*>(ds);
            L.d_stage_from_pool = true;
        } else {
            e = cudaMalloc(reinterpret_cast<void**>(&L.d_stage), kStage);
            if (e != cudaSuccess) { err = cuda_err(e, "cudaMalloc (S8_K repack stage)"); return false; }
            L.d_stage_from_pool = false;
        }
    }
    L.dry = false;
    L.cursor = 0;
    const bool trunk_ok = L.trunk();
    L.release_d_stage();
    if (!trunk_ok) return false;
    if (L.verify_fail) { err = std::to_string(L.verify_fail) + " tensor chunks differ after upload"; return false; }

    if (opt.load_experts) {
        std::string d_err;
        if (!f.validate_directory(d_err)) { err = "expert directory: " + d_err; return false; }
        if (!L.experts()) return false;
        const size_t n = static_cast<size_t>(cfg.n_layers) * cfg.n_exp;
        experts.resize(n);
        std::vector<const uint8_t*> slabs(n);
        for (int il = 0; il < cfg.n_layers; ++il)
            for (int eid = 0; eid < cfg.n_exp; ++eid) {
                const auto& en = f.expert(il, eid);
                ExpertDesc d;
                d.off = en.body_offset;
                d.gu_code = en.gu_code_id;
                d.dn_code = en.dn_code_id;
                d.dn_off = static_cast<int>(en.dn_offset);
                d.body_bytes = static_cast<int>(en.body_bytes);
                const size_t k = static_cast<size_t>(il) * cfg.n_exp + eid;
                experts[k] = d;
                slabs[k] = sec4_ + d.off;
                min_code = std::min({min_code, d.gu_code, d.dn_code});
                has_code[d.gu_code & 15] = has_code[d.dn_code & 15] = true;
            }
        if (global_pool().active()) {
            void* de = global_pool().alloc(ArenaKind::DeviceMutable, n * sizeof(ExpertDesc), kAlign, "q4_expert_desc", err);
            if (!de) return false;
            d_experts = static_cast<ExpertDesc*>(de);
            d_experts_from_pool_ = true;
            e = cudaMemcpy(d_experts, experts.data(), n * sizeof(ExpertDesc), cudaMemcpyHostToDevice);
            if (e != cudaSuccess) { err = cuda_err(e, "expert tables"); return false; }
            void* st_tab = global_pool().alloc(ArenaKind::DeviceMutable, n * sizeof(void*), kAlign, "q4_slab_tab", err);
            if (!st_tab) return false;
            slab_tab_ = static_cast<const uint8_t**>(st_tab);
            slab_tab_from_pool_ = true;
            e = cudaMemcpy(slab_tab_, slabs.data(), n * sizeof(void*), cudaMemcpyHostToDevice);
            if (e != cudaSuccess) { err = cuda_err(e, "expert tables"); return false; }
        } else {
            e = cudaMalloc(reinterpret_cast<void**>(&d_experts), n * sizeof(ExpertDesc));
            if (e == cudaSuccess) e = cudaMemcpy(d_experts, experts.data(), n * sizeof(ExpertDesc), cudaMemcpyHostToDevice);
            if (e == cudaSuccess) e = cudaMalloc(reinterpret_cast<void**>(&slab_tab_), n * sizeof(void*));
            if (e == cudaSuccess) e = cudaMemcpy(slab_tab_, slabs.data(), n * sizeof(void*), cudaMemcpyHostToDevice);
            if (e != cudaSuccess) { err = cuda_err(e, "expert tables"); return false; }
        }
        d_slab_ptrs = slab_tab_;
    }
    if (const TensorInfo* e8t = f.man().find("sq.e8p_tables")) {
        if (e8t->bytes == 2048) {
            std::vector<uint8_t> e8_raw;
            if (!f.read_tensor(*e8t, 1, e8_raw, err)) return false;
            if (!gpu::moe_set_e8p_table(e8_raw.data())) {
                err = "failed to upload checkpoint sq.e8p_tables";
                return false;
            }
        }
    }
    // Optional Section 2 lossless Cauchy-Schwarz lm_head pruning metadata (Q4_G256 proxy + FP16 ceil residual norms).
    // Loaded strictly when present, valid, enabled (STRATA_LM_HEAD_CS!=0), and comfortably within remaining pool budget.
    if (gpu::lm_head_cs_enabled() && (head.code == 8 || head.code == ling32::kCodeS8KT16) && (head.cols & 255) == 0) {
        const TensorInfo* tp = f.man().find2(artifact::kSec2LmHeadCsProxy);
        const TensorInfo* tn = f.man().find2(artifact::kSec2LmHeadCsNorms);
        if (tp && tn && tp->bytes >= sizeof(artifact::LmHeadCsProxyHeader) &&
            tn->bytes == static_cast<uint64_t>(cfg.V) * sizeof(uint16_t)) {
            uint64_t p_off = 0, n_off = 0;
            std::string cs_err;
            artifact::LmHeadCsProxyHeader hdr{};
            if (f.tensor_file_offset(*tp, 2, p_off, cs_err) &&
                f.tensor_file_offset(*tn, 2, n_off, cs_err) &&
                f.reader().read_at(p_off, &hdr, sizeof(hdr), cs_err) &&
                artifact::validate_lm_head_cs_header(hdr, tp->bytes) &&
                static_cast<int>(hdr.vocab_size) == cfg.V &&
                static_cast<int>(hdr.hidden_size) == cfg.D &&
                (((hdr.flags & artifact::LM_HEAD_CS_FLAG_FP16_EFF_SCALE) != 0) == (head.code == ling32::kCodeS8KT16))) {
                const size_t sz_proxy = align_up(static_cast<size_t>(tp->bytes));
                const size_t sz_norms = align_up(static_cast<size_t>(tn->bytes));
                const size_t sz_total = sz_proxy + sz_norms;
                const uint64_t rem = q4_free_device_bytes(device_, nullptr);
                if (sz_total + opt.reserve_bytes <= rem) {
                    const size_t cs_align = has_2m_aligned_weights ? static_cast<size_t>(artifact::STRATA_ALIGN_2M) : kAlign;
                    void* cs_h = nullptr;
                    void* cs_d = nullptr;
                    bool cs_ok = false;
                    if (global_pool().active()) {
                        cs_d = global_pool().alloc(ArenaKind::WeightsNonCoherent, sz_total, cs_align, "q4_lm_head_cs", cs_err, &cs_h);
                        if (cs_d) {
                            lm_head_cs_buf_ = static_cast<uint8_t*>(cs_d);
                            lm_head_cs_from_pool_ = true;
                            cs_ok = true;
                        }
                    } else {
                        if (cudaMalloc(&cs_d, sz_total) == cudaSuccess && cs_d) {
                            lm_head_cs_buf_ = static_cast<uint8_t*>(cs_d);
                            lm_head_cs_from_pool_ = false;
                            cs_ok = true;
                        }
                    }
                    if (cs_ok) {
                        auto upload_cs_blob = [&](uint64_t src_off, uint64_t bytes, size_t dst_off) -> bool {
                            if (cs_h) {
                                for (uint64_t done = 0; done < bytes; done += kStage) {
                                    const size_t n = static_cast<size_t>(std::min<uint64_t>(kStage, bytes - done));
                                    if (!f.reader().read_at(src_off + done, static_cast<uint8_t*>(cs_h) + dst_off + done, n, cs_err)) return false;
                                }
                                return true;
                            }
                            if (!L.ensure_stage()) return false;
                            for (uint64_t done = 0; done < bytes; done += kStage) {
                                const size_t n = static_cast<size_t>(std::min<uint64_t>(kStage, bytes - done));
                                if (!f.reader().read_at(src_off + done, L.stage, n, cs_err)) return false;
                                if (cudaMemcpy(lm_head_cs_buf_ + dst_off + done, L.stage, n, cudaMemcpyHostToDevice) != cudaSuccess) return false;
                            }
                            return true;
                        };
                        if (upload_cs_blob(p_off, tp->bytes, 0) && upload_cs_blob(n_off, tn->bytes, sz_proxy)) {
                            d_lm_head_cs_proxy = lm_head_cs_buf_;
                            d_lm_head_cs_norms = reinterpret_cast<const uint16_t*>(lm_head_cs_buf_ + sz_proxy);
                            lm_head_cs_scales_off = static_cast<uint32_t>(hdr.scales_offset);
                            lm_head_cs_weights_off = static_cast<uint32_t>(hdr.weights_offset);
                            lm_head_cs_bytes = sz_total;
                            std::fprintf(stderr, "lm_head Cauchy-Schwarz proxy loaded (%.1f MiB Q4_G256 + %.0f KiB FP16 norms)\n",
                                         tp->bytes / 1048576.0, tn->bytes / 1024.0);
                        } else {
                            if (lm_head_cs_from_pool_) {
                                if (global_pool().active()) global_pool().free_slice(ArenaKind::WeightsNonCoherent, lm_head_cs_buf_);
                            } else {
                                cudaFree(lm_head_cs_buf_);
                            }
                            lm_head_cs_buf_ = nullptr;
                            lm_head_cs_from_pool_ = false;
                        }
                    }
                }
            }
        }
    }
    const bool halo_s8f_gdn = halo_q4_fast(device_) && halo_q4_env_sub("STRATA_HALO_Q4_S8F_GDN", true);
    for (const Layer& Ly : layers) {
        if (!halo_s8f_gdn) {
            for (const DevMat* dm : {&Ly.gdn.qkv, &Ly.gdn.z, &Ly.moe.sh_gate, &Ly.moe.sh_up}) if (dm->p) s8f_skip().insert(dm->p);
        } else {
            for (const DevMat* dm : {&Ly.moe.sh_gate, &Ly.moe.sh_up}) if (dm->p) s8f_skip().insert(dm->p);
        }
    }
    L.release_stage();
    cudaDeviceSynchronize();
    load_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

bool GpuModel::build_packed_s8(uint64_t keep_free, std::string& err) {
    if (const char* np = std::getenv("STRATA_Q4_NO_PACKED")) if (np[0] == '1') return true;   // test switch: no packed copies (the file-form kernels run)
    std::vector<DevMat*> mats;
    auto add = [&](DevMat& m) { if (m.p && !m.qp && m.code == 8 && m.cols % 64 == 0) { mats.push_back(&m); } };
    add(head);
    add(mixer.down); add(mixer.up);
    for (Layer& L : layers) {
        add(L.hc_attn.down); add(L.hc_attn.up); add(L.hc_attn.inject);
        add(L.hc_mlp.down); add(L.hc_mlp.up); add(L.hc_mlp.inject);
        add(L.gdn.out);
        add(L.attn.q); add(L.attn.k); add(L.attn.v); add(L.attn.o); add(L.attn.ix_qk);
        add(L.moe.sh_down);
        add(L.ple.key); add(L.ple.value);
    }
    if (mats.empty()) return true;
    const bool use_pool = global_pool().active();
    uint64_t need = 0;
    for (DevMat* m : mats) {
        const size_t qb = static_cast<size_t>(m->rows) * m->cols;
        const size_t eb = static_cast<size_t>(m->rows) * (m->cols / 64) * 4;
        need += use_pool ? (align_up(qb) + align_up(eb)) : (qb + eb);
    }
    size_t freeb = 0, totalb = 0;
    freeb = static_cast<size_t>(q4_free_device_bytes(device_, nullptr)); (void)totalb;
    if (need + keep_free > freeb) return true;   // not enough room: the plain S8_K GEMV stays
    if (use_pool) {
        void* big = global_pool().alloc(ArenaKind::WeightsNonCoherent, static_cast<size_t>(need), kAlign, "q4_packed_s8", err);
        if (!big) return false;
        packed_bufs_.push_back(big);
        packed_from_pool_ = true;
        uint8_t* base = static_cast<uint8_t*>(big);
        size_t off = 0;
        for (DevMat* m : mats) {
            const size_t qb = static_cast<size_t>(m->rows) * m->cols, eb = static_cast<size_t>(m->rows) * (m->cols / 64) * 4;
            int8_t* q = reinterpret_cast<int8_t*>(base + off);
            off += align_up(qb);
            float* ep = reinterpret_cast<float*>(base + off);
            off += align_up(eb);
            ling32::gpu::repack_s8(m->p, m->rows, m->cols, q, ep, 0);
            m->qp = q;
            m->ep = ep;
            packed_bytes += qb + eb;
        }
    } else {
        for (DevMat* m : mats) {
            const size_t qb = static_cast<size_t>(m->rows) * m->cols, eb = static_cast<size_t>(m->rows) * (m->cols / 64) * 4;
            void* buf = nullptr;
            cudaError_t e = cudaMalloc(&buf, qb + eb);
            if (e != cudaSuccess) { err = cuda_err(e, "cudaMalloc (packed S8_K)"); return false; }
            packed_bufs_.push_back(buf);
            int8_t* q = static_cast<int8_t*>(buf);
            float* ep = reinterpret_cast<float*>(static_cast<uint8_t*>(buf) + qb);
            ling32::gpu::repack_s8(m->p, m->rows, m->cols, q, ep, 0);
            m->qp = q;
            m->ep = ep;
            packed_bytes += qb + eb;
        }
    }
    cudaDeviceSynchronize();
    return true;
}

bool GpuModel::load_ple_hot_seed(const Q4File& f, std::string& err) {
    if (ple_seed_buf_) {
        if (ple_seed_from_pool_) {
            if (global_pool().active()) global_pool().free_slice(ArenaKind::WeightsNonCoherent, ple_seed_buf_);
        } else {
            cudaFree(ple_seed_buf_);
        }
        ple_seed_buf_ = nullptr;
        ple_seed_from_pool_ = false;
    }
    d_ple_seed_q8 = nullptr;
    ple_seed_rows = 0;
    ple_seed_row_bytes = 0;
    ple_seed_head_dim = 0;
    ple_seed_ids.clear();
    ple_seed_order.clear();
    const TensorInfo* ti = f.man().find2("ple_hot_seed_ids_u32");
    const TensorInfo* tq = f.man().find2("ple_hot_seed_q8_0");
    if (!ti || !tq || ti->bytes == 0 || (ti->bytes & 3) != 0) return true;
    const int n_heads = (cfg.ngram - 1) * cfg.ngram_heads;
    if (n_heads <= 0 || cfg.ple_dim <= 0 || (cfg.ple_dim % n_heads) != 0) return true;
    const int head_dim = cfg.ple_dim / n_heads;
    if ((head_dim & 31) != 0) return true;
    const int row_bytes = (head_dim / 32) * 34;   // Q8_0: 34 bytes per 32-element block
    const uint64_t n_rows = ti->bytes / 4;
    if (n_rows == 0 || n_rows * static_cast<uint64_t>(row_bytes) != tq->bytes) return true;
    if (cudaSetDevice(device_) != cudaSuccess) { err = "cudaSetDevice (ple hot seed)"; return false; }
    std::vector<uint8_t> raw;
    if (!f.read_tensor(*ti, 2, raw, err)) return false;
    ple_seed_ids.resize(static_cast<size_t>(n_rows));
    std::memcpy(ple_seed_ids.data(), raw.data(), static_cast<size_t>(ti->bytes));
    ple_seed_order.resize(static_cast<size_t>(n_rows));
    for (uint32_t i = 0; i < static_cast<uint32_t>(n_rows); ++i) ple_seed_order[i] = i;
    std::sort(ple_seed_order.begin(), ple_seed_order.end(), [&](uint32_t a, uint32_t b) { return ple_seed_ids[a] < ple_seed_ids[b]; });
    if (!f.read_tensor(*tq, 2, raw, err)) { ple_seed_ids.clear(); ple_seed_order.clear(); return false; }
    if (global_pool().active()) {
        void* seed_host = nullptr;
        void* seed_dev = global_pool().alloc(ArenaKind::WeightsNonCoherent, raw.size(), kAlign,
                                             "q4_ple_hot_seed", err, &seed_host);
        if (!seed_dev) {
            ple_seed_ids.clear();
            ple_seed_order.clear();
            return false;
        }
        ple_seed_buf_ = static_cast<uint8_t*>(seed_dev);
        ple_seed_from_pool_ = true;
        if (seed_host) {
            std::memcpy(seed_host, raw.data(), raw.size());
        } else {
            cudaError_t e = cudaMemcpy(ple_seed_buf_, raw.data(), raw.size(), cudaMemcpyHostToDevice);
            if (e != cudaSuccess) {
                if (global_pool().active()) global_pool().free_slice(ArenaKind::WeightsNonCoherent, ple_seed_buf_);
                ple_seed_buf_ = nullptr;
                ple_seed_from_pool_ = false;
                ple_seed_ids.clear();
                ple_seed_order.clear();
                err = cuda_err(e, "PLE hot seed upload");
                return false;
            }
        }
    } else {
        cudaError_t e = cudaMalloc(reinterpret_cast<void**>(&ple_seed_buf_), raw.size());
        if (e == cudaSuccess) e = cudaMemcpy(ple_seed_buf_, raw.data(), raw.size(), cudaMemcpyHostToDevice);
        if (e != cudaSuccess) {
            if (ple_seed_buf_) { cudaFree(ple_seed_buf_); ple_seed_buf_ = nullptr; }
            ple_seed_ids.clear();
            ple_seed_order.clear();
            err = cuda_err(e, "PLE hot seed upload");
            return false;
        }
        ple_seed_from_pool_ = false;
    }
    d_ple_seed_q8 = ple_seed_buf_;
    ple_seed_rows = static_cast<int>(n_rows);
    ple_seed_row_bytes = row_bytes;
    ple_seed_head_dim = head_dim;
    std::printf("PLE hot seed: %d rows on GPU (%.2f MiB Q8_0)\n", ple_seed_rows, raw.size() / 1048576.0);
    return true;
}

void GpuModel::release() {
    s8f_skip().clear();
    const bool pool_on = global_pool().active();
    for (void* p : packed_bufs_) {
        if (packed_from_pool_) {
            if (pool_on) global_pool().free_slice(ArenaKind::WeightsNonCoherent, p);
        } else {
            cudaFree(p);
        }
    }
    packed_bufs_.clear();
    packed_from_pool_ = false;
    packed_bytes = 0;
    if (ple_seed_buf_) {
        if (ple_seed_from_pool_) {
            if (pool_on) global_pool().free_slice(ArenaKind::WeightsNonCoherent, ple_seed_buf_);
        } else {
            cudaFree(ple_seed_buf_);
        }
        ple_seed_buf_ = nullptr;
    }
    ple_seed_from_pool_ = false;
    if (lm_head_cs_buf_) {
        if (lm_head_cs_from_pool_) {
            if (pool_on) global_pool().free_slice(ArenaKind::WeightsNonCoherent, lm_head_cs_buf_);
        } else {
            cudaFree(lm_head_cs_buf_);
        }
        lm_head_cs_buf_ = nullptr;
    }
    lm_head_cs_from_pool_ = false;
    d_lm_head_cs_proxy = nullptr;
    d_lm_head_cs_norms = nullptr;
    lm_head_cs_scales_off = 0;
    lm_head_cs_weights_off = 0;
    lm_head_cs_bytes = 0;
    d_ple_seed_q8 = nullptr;
    ple_seed_rows = ple_seed_row_bytes = ple_seed_head_dim = 0;
    ple_seed_ids.clear();
    ple_seed_order.clear();
    if (arena_) {
        if (arena_from_pool_) {
            if (pool_on) global_pool().free_slice(ArenaKind::WeightsNonCoherent, arena_);
        } else {
            cudaFree(arena_);
        }
    }
    if (sec4_) {
        if (sec4_from_pool_) {
            if (pool_on) global_pool().free_slice(ArenaKind::WeightsNonCoherent, sec4_);
        } else {
            cudaFree(sec4_);
        }
    }
    if (d_experts) {
        if (d_experts_from_pool_) {
            if (pool_on) global_pool().free_slice(ArenaKind::DeviceMutable, d_experts);
        } else {
            cudaFree(d_experts);
        }
    }
    if (slab_tab_) {
        if (slab_tab_from_pool_) {
            if (pool_on) global_pool().free_slice(ArenaKind::DeviceMutable, const_cast<uint8_t**>(slab_tab_));
        } else {
            cudaFree(const_cast<uint8_t**>(slab_tab_));
        }
    }
    if (h_embed_buf_) {
        if (h_embed_from_pool_) {
            if (pool_on) global_pool().free_slice(ArenaKind::HostControl, h_embed_buf_);
        } else {
            cudaFreeHost(h_embed_buf_);
        }
    }
    if (h_sec4_) {
        if (h_sec4_from_pool_) {
            if (pool_on) global_pool().free_slice(ArenaKind::HostControl, h_sec4_);
        } else {
            cudaFreeHost(h_sec4_);
        }
    }
    arena_from_pool_ = sec4_from_pool_ = d_experts_from_pool_ = slab_tab_from_pool_ = false;
    h_embed_from_pool_ = h_sec4_from_pool_ = false;
    h_sec4_ = nullptr;
    expert_vram_bytes = expert_host_bytes = 0;
    experts_vram = experts_host = 0;
    expert_in_vram.clear();
    arena_ = arena_host_ = sec4_ = sec4_host_ = nullptr;
    d_experts = nullptr;
    slab_tab_ = nullptr;
    embed_disk.close();
    h_embed_buf_ = nullptr;
    h_embed = nullptr;
    d_sec4 = nullptr;
    d_slab_ptrs = nullptr;
    sxd_is_inv = false;
    has_2m_aligned_weights = false;
    tile_layout_id = 1;
    layers.clear();
    experts.clear();
}

std::string GpuModel::report() const {
    char b[256];
    std::snprintf(b, sizeof b, "q4lite: trunk %.2f GiB, experts %.2f GiB, %zu layers, load %.1f s", trunk_bytes / 1073741824.0, expert_bytes / 1073741824.0, layers.size(), load_seconds);
    return b;
}

}  // namespace strata::q4lite
