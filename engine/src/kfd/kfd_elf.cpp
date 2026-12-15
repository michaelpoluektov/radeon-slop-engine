// engine/src/kfd/kfd_elf.cpp - .hip_fatbin (CCOB v2/v3 zstd & uncompressed bundle) + .hsaco ELF64 + AMDHSA MsgPack v1.2 loader.
#include "kfd_internal.hpp"

#include <zstd.h>

#include <cstdio>
#include <cstring>
#include <elf.h>
#include <malloc.h>

namespace q4kfd {

namespace {

struct MpVal {
    enum Kind : uint8_t { Nil, Bool, Uint, Int, Str, Arr, Map } kind = Nil;
    uint64_t u = 0;
    int64_t i = 0;
    std::string s;
    std::vector<MpVal> arr;
    std::vector<std::pair<std::string, MpVal>> map;

    const MpVal* get(const char* key) const {
        if (kind != Map) return nullptr;
        for (const auto& kv : map) {
            if (kv.first == key) return &kv.second;
        }
        return nullptr;
    }

    uint64_t as_u64(uint64_t def = 0) const {
        if (kind == Uint) return u;
        if (kind == Int) return static_cast<uint64_t>(i);
        return def;
    }
};

inline uint16_t be16(const uint8_t* p) { return static_cast<uint16_t>((uint16_t(p[0]) << 8) | p[1]); }
inline uint32_t be32(const uint8_t* p) { return (uint32_t(be16(p)) << 16) | be16(p + 2); }
inline uint64_t be64(const uint8_t* p) { return (uint64_t(be32(p)) << 32) | be32(p + 4); }

bool mp_parse(const uint8_t* buf, size_t len, size_t& pos, MpVal& out) {
    if (pos >= len) return false;
    const uint8_t b = buf[pos++];
    if (b <= 0x7fu) { out.kind = MpVal::Uint; out.u = b; return true; }
    if (b >= 0xe0u) { out.kind = MpVal::Int; out.i = static_cast<int8_t>(b); return true; }
    if ((b & 0xf0u) == 0x80u) {
        const size_t n = b & 0x0fu;
        out.kind = MpVal::Map;
        out.map.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            MpVal k, v;
            if (!mp_parse(buf, len, pos, k) || !mp_parse(buf, len, pos, v)) return false;
            out.map.emplace_back(std::move(k.s), std::move(v));
        }
        return true;
    }
    if ((b & 0xf0u) == 0x90u) {
        const size_t n = b & 0x0fu;
        out.kind = MpVal::Arr;
        out.arr.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            MpVal v;
            if (!mp_parse(buf, len, pos, v)) return false;
            out.arr.push_back(std::move(v));
        }
        return true;
    }
    if ((b & 0xe0u) == 0xa0u) {
        const size_t n = b & 0x1fu;
        if (pos + n > len) return false;
        out.kind = MpVal::Str;
        out.s.assign(reinterpret_cast<const char*>(buf + pos), n);
        pos += n;
        return true;
    }
    switch (b) {
        case 0xc0: out.kind = MpVal::Nil; return true;
        case 0xc2: out.kind = MpVal::Bool; out.u = 0; return true;
        case 0xc3: out.kind = MpVal::Bool; out.u = 1; return true;
        case 0xcc: if (pos + 1 > len) return false; out.kind = MpVal::Uint; out.u = buf[pos++]; return true;
        case 0xcd: if (pos + 2 > len) return false; out.kind = MpVal::Uint; out.u = be16(buf + pos); pos += 2; return true;
        case 0xce: if (pos + 4 > len) return false; out.kind = MpVal::Uint; out.u = be32(buf + pos); pos += 4; return true;
        case 0xcf: if (pos + 8 > len) return false; out.kind = MpVal::Uint; out.u = be64(buf + pos); pos += 8; return true;
        case 0xd0: if (pos + 1 > len) return false; out.kind = MpVal::Int; out.i = static_cast<int8_t>(buf[pos++]); return true;
        case 0xd1: if (pos + 2 > len) return false; out.kind = MpVal::Int; out.i = static_cast<int16_t>(be16(buf + pos)); pos += 2; return true;
        case 0xd2: if (pos + 4 > len) return false; out.kind = MpVal::Int; out.i = static_cast<int32_t>(be32(buf + pos)); pos += 4; return true;
        case 0xd3: if (pos + 8 > len) return false; out.kind = MpVal::Int; out.i = static_cast<int64_t>(be64(buf + pos)); pos += 8; return true;
        case 0xd9: {
            if (pos + 1 > len) return false;
            const size_t n = buf[pos++];
            if (pos + n > len) return false;
            out.kind = MpVal::Str;
            out.s.assign(reinterpret_cast<const char*>(buf + pos), n);
            pos += n;
            return true;
        }
        case 0xda: {
            if (pos + 2 > len) return false;
            const size_t n = be16(buf + pos);
            pos += 2;
            if (pos + n > len) return false;
            out.kind = MpVal::Str;
            out.s.assign(reinterpret_cast<const char*>(buf + pos), n);
            pos += n;
            return true;
        }
        case 0xdb: {
            if (pos + 4 > len) return false;
            const size_t n = be32(buf + pos);
            pos += 4;
            if (pos + n > len) return false;
            out.kind = MpVal::Str;
            out.s.assign(reinterpret_cast<const char*>(buf + pos), n);
            pos += n;
            return true;
        }
        case 0xdc: {
            if (pos + 2 > len) return false;
            const size_t n = be16(buf + pos);
            pos += 2;
            out.kind = MpVal::Arr;
            out.arr.reserve(n);
            for (size_t i = 0; i < n; ++i) {
                MpVal v;
                if (!mp_parse(buf, len, pos, v)) return false;
                out.arr.push_back(std::move(v));
            }
            return true;
        }
        case 0xdd: {
            if (pos + 4 > len) return false;
            const size_t n = be32(buf + pos);
            pos += 4;
            out.kind = MpVal::Arr;
            out.arr.reserve(n);
            for (size_t i = 0; i < n; ++i) {
                MpVal v;
                if (!mp_parse(buf, len, pos, v)) return false;
                out.arr.push_back(std::move(v));
            }
            return true;
        }
        case 0xde: {
            if (pos + 2 > len) return false;
            const size_t n = be16(buf + pos);
            pos += 2;
            out.kind = MpVal::Map;
            out.map.reserve(n);
            for (size_t i = 0; i < n; ++i) {
                MpVal k, v;
                if (!mp_parse(buf, len, pos, k) || !mp_parse(buf, len, pos, v)) return false;
                out.map.emplace_back(std::move(k.s), std::move(v));
            }
            return true;
        }
        case 0xdf: {
            if (pos + 4 > len) return false;
            const size_t n = be32(buf + pos);
            pos += 4;
            out.kind = MpVal::Map;
            out.map.reserve(n);
            for (size_t i = 0; i < n; ++i) {
                MpVal k, v;
                if (!mp_parse(buf, len, pos, k) || !mp_parse(buf, len, pos, v)) return false;
                out.map.emplace_back(std::move(k.s), std::move(v));
            }
            return true;
        }
        default:
            return false;
    }
}

bool extract_hsaco(const uint8_t* bundle, size_t len, const char* target_arch, std::vector<uint8_t>& out_elf) {
    static constexpr char kMagic[] = "__CLANG_OFFLOAD_BUNDLE__";
    if (len < 32 || std::memcmp(bundle, kMagic, 24) != 0) return false;
    uint64_t nb = 0;
    std::memcpy(&nb, bundle + 24, 8);
    size_t pos = 32;
    uint64_t fallback_off = 0, fallback_sz = 0;

    for (uint64_t i = 0; i < nb; ++i) {
        if (pos + 24 > len) return false;
        uint64_t boff = 0, bsz = 0, tlen = 0;
        std::memcpy(&boff, bundle + pos, 8);
        std::memcpy(&bsz, bundle + pos + 8, 8);
        std::memcpy(&tlen, bundle + pos + 16, 8);
        pos += 24;
        if (pos + tlen > len) return false;
        const std::string triple(reinterpret_cast<const char*>(bundle + pos), tlen);
        pos += tlen;
        if (triple.find("amdgcn") != std::string::npos && bsz > 0) {
            if (boff + bsz > len) return false;
            if (target_arch && target_arch[0] && triple.find(target_arch) != std::string::npos) {
                out_elf.assign(bundle + boff, bundle + boff + bsz);
                return true;
            }
            if (fallback_sz == 0) {
                fallback_off = boff;
                fallback_sz = bsz;
            }
        }
    }
    if (fallback_sz > 0) {
        out_elf.assign(bundle + fallback_off, bundle + fallback_off + fallback_sz);
        return true;
    }
    return false;
}

}  // namespace

bool Runtime::load_module(FatbinModule* mod) {
    if (!mod) return false;
    if (mod->loaded) return true;
    if (!ensure_init()) return false;

    struct HipFatbinWrapper {
        uint32_t magic;
        uint32_t version;
        const uint8_t* binary;
        void* dummy;
    };
    const auto* w = reinterpret_cast<const HipFatbinWrapper*>(mod->raw_wrapper);
    if (!w || w->magic != 0x48495046u || !w->binary) return false;

    std::vector<uint8_t> uncompressed;
    const uint8_t* bundle_ptr = w->binary;
    size_t bundle_len = 0;

    if (std::memcmp(w->binary, "CCOB", 4) == 0) {
        uint16_t ver = 0, method = 0;
        uint64_t total_sz = 0, uncomp_sz = 0;
        std::memcpy(&ver, w->binary + 4, 2);
        std::memcpy(&method, w->binary + 6, 2);
        const size_t hdr_sz = (ver >= 3) ? 32u : 24u;
        if (ver >= 3) {
            std::memcpy(&total_sz, w->binary + 8, 8);
            std::memcpy(&uncomp_sz, w->binary + 16, 8);
        } else {
            uint32_t t32 = 0, u32 = 0;
            std::memcpy(&t32, w->binary + 8, 4);
            std::memcpy(&u32, w->binary + 12, 4);
            total_sz = t32;
            uncomp_sz = u32;
        }
        if (method != 1 || total_sz <= hdr_sz) {
            std::fprintf(stderr, "[q4kfd] unsupported CCOB header (ver=%u method=%u)\n", ver, method);
            return false;
        }
        uncompressed.resize(uncomp_sz);
        const size_t r = ZSTD_decompress(uncompressed.data(), uncomp_sz, w->binary + hdr_sz, total_sz - hdr_sz);
        if (ZSTD_isError(r)) {
            std::fprintf(stderr, "[q4kfd] ZSTD_decompress failed: %s\n", ZSTD_getErrorName(r));
            return false;
        }
        bundle_ptr = uncompressed.data();
        bundle_len = r;
    } else if (std::memcmp(w->binary, "__CLANG_OFFLOAD_BUNDLE__", 24) == 0) {
        uint64_t nb = 0;
        std::memcpy(&nb, w->binary + 24, 8);
        size_t pos = 32;
        bundle_len = 32;
        for (uint64_t i = 0; i < nb; ++i) {
            uint64_t boff = 0, bsz = 0, tlen = 0;
            std::memcpy(&boff, w->binary + pos, 8);
            std::memcpy(&bsz, w->binary + pos + 8, 8);
            std::memcpy(&tlen, w->binary + pos + 16, 8);
            pos += 24 + tlen;
            if (boff + bsz > bundle_len) bundle_len = boff + bsz;
        }
    } else {
        std::fprintf(stderr, "[q4kfd] unrecognized fatbin header\n");
        return false;
    }

    std::vector<uint8_t> elf;
    if (!extract_hsaco(bundle_ptr, bundle_len, gcn_arch_name, elf) || elf.size() < sizeof(Elf64_Ehdr)) {
        std::fprintf(stderr, "[q4kfd] no %s .hsaco found in fatbin\n", gcn_arch_name);
        return false;
    }

    const auto* eh = reinterpret_cast<const Elf64_Ehdr*>(elf.data());
    if (std::memcmp(eh->e_ident, ELFMAG, SELFMAG) != 0) return false;
    const auto* phs = reinterpret_cast<const Elf64_Phdr*>(elf.data() + eh->e_phoff);
    uint64_t lo = ~0ULL, hi = 0;
    for (int i = 0; i < eh->e_phnum; ++i) {
        if (phs[i].p_type != PT_LOAD) continue;
        const uint64_t s = phs[i].p_vaddr & ~0xfffULL;
        const uint64_t e = (phs[i].p_vaddr + phs[i].p_memsz + 0xfffULL) & ~0xfffULL;
        if (s < lo) lo = s;
        if (e > hi) hi = e;
    }
    if (hi <= lo) return false;
    const size_t img_sz = hi - lo;

    const uint32_t code_vram = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                               KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE | KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC |
                               KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE;
    const uint32_t code_gtt = KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                              KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE | KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE;
    if (!kfd_alloc(img_sz, code_vram, true, mod->gpu_image) &&
        !kfd_alloc(img_sz, code_gtt, true, mod->gpu_image)) {
        std::fprintf(stderr, "[q4kfd] failed to allocate %zu B for code object\n", img_sz);
        return false;
    }
    register_va_range(mod->gpu_image);

    auto* base = static_cast<uint8_t*>(mod->gpu_image.va);
    std::memset(base, 0, img_sz);
    for (int i = 0; i < eh->e_phnum; ++i) {
        if (phs[i].p_type != PT_LOAD) continue;
        if (phs[i].p_filesz > 0) {
            std::memcpy(base + (phs[i].p_vaddr - lo), elf.data() + phs[i].p_offset, phs[i].p_filesz);
        }
    }
    const uint64_t load_bias = reinterpret_cast<uint64_t>(base) - lo;

    const auto* shs = reinterpret_cast<const Elf64_Shdr*>(elf.data() + eh->e_shoff);
    const Elf64_Sym* dynsym = nullptr;
    size_t n_dynsym = 0;
    const char* dynstr = nullptr;
    std::unordered_map<std::string, uint64_t> sym_addrs;

    for (int i = 0; i < eh->e_shnum; ++i) {
        if (shs[i].sh_type == SHT_DYNSYM) {
            dynsym = reinterpret_cast<const Elf64_Sym*>(elf.data() + shs[i].sh_offset);
            n_dynsym = shs[i].sh_size / sizeof(Elf64_Sym);
            dynstr = reinterpret_cast<const char*>(elf.data() + shs[shs[i].sh_link].sh_offset);
            for (size_t j = 0; j < n_dynsym; ++j) {
                const char* nm = dynstr + dynsym[j].st_name;
                if (nm[0] && dynsym[j].st_shndx != SHN_UNDEF) {
                    const uint64_t addr = load_bias + dynsym[j].st_value;
                    sym_addrs[nm] = addr;
                    mod->globals[nm] = {reinterpret_cast<void*>(addr), dynsym[j].st_size};
                }
            }
        }
    }

    // Apply dynamic relocations (R_AMDGPU_ABS64=3, R_AMDGPU_RELATIVE64=11, R_AMDGPU_REL64=12).
    for (int i = 0; i < eh->e_shnum; ++i) {
        if (shs[i].sh_type == SHT_RELA && dynsym) {
            const auto* rels = reinterpret_cast<const Elf64_Rela*>(elf.data() + shs[i].sh_offset);
            const size_t nrel = shs[i].sh_size / sizeof(Elf64_Rela);
            for (size_t r = 0; r < nrel; ++r) {
                const uint32_t rtype = ELF64_R_TYPE(rels[r].r_info);
                const uint32_t rsym = ELF64_R_SYM(rels[r].r_info);
                if (rels[r].r_offset < lo || rels[r].r_offset + 8 > hi) continue;
                auto* target = reinterpret_cast<uint64_t*>(base + (rels[r].r_offset - lo));
                const uint64_t S = (rsym < n_dynsym) ? (load_bias + dynsym[rsym].st_value) : 0;
                if (rtype == 3 /* R_AMDGPU_ABS64 */) {
                    *target = S + rels[r].r_addend;
                } else if (rtype == 11 /* R_AMDGPU_RELATIVE64 */) {
                    *target = load_bias + rels[r].r_addend;
                } else if (rtype == 12 /* R_AMDGPU_REL64 */) {
                    *target = (S + rels[r].r_addend) - (load_bias + rels[r].r_offset);
                }
            }
        }
    }

    // Parse SHT_NOTE AMDGPU MsgPack v1.2 metadata.
    for (int i = 0; i < eh->e_shnum; ++i) {
        if (shs[i].sh_type != SHT_NOTE) continue;
        size_t np = shs[i].sh_offset;
        const size_t nend = np + shs[i].sh_size;
        while (np + 12 <= nend) {
            uint32_t namesz = 0, descsz = 0, ntype = 0;
            std::memcpy(&namesz, elf.data() + np, 4);
            std::memcpy(&descsz, elf.data() + np + 4, 4);
            std::memcpy(&ntype, elf.data() + np + 8, 4);
            np += 12;
            if (np + namesz > nend) break;
            const std::string nname(reinterpret_cast<const char*>(elf.data() + np), namesz > 0 ? namesz - 1 : 0);
            np = (np + namesz + 3u) & ~size_t(3u);
            if (np + descsz > nend) break;
            const uint8_t* desc = elf.data() + np;
            np = (np + descsz + 3u) & ~size_t(3u);

            if (nname == "AMDGPU" && ntype == 32) {
                MpVal root;
                size_t p = 0;
                if (mp_parse(desc, descsz, p, root)) {
                    const MpVal* ks = root.get("amdhsa.kernels");
                    if (ks && ks->kind == MpVal::Arr) {
                        for (const MpVal& kv : ks->arr) {
                            KernelInfo ki;
                            if (const auto* v = kv.get(".name")) ki.name = v->s;
                            std::string kd_sym = ki.name + ".kd";
                            if (const auto* v = kv.get(".symbol")) kd_sym = v->s;
                            auto it = sym_addrs.find(kd_sym);
                            if (it != sym_addrs.end()) ki.kernel_object = it->second;
                            if (const auto* v = kv.get(".kernarg_segment_size")) ki.kernarg_size = static_cast<uint32_t>(v->as_u64());
                            if (const auto* v = kv.get(".kernarg_segment_align")) ki.kernarg_align = static_cast<uint32_t>(v->as_u64(16));
                            if (const auto* v = kv.get(".group_segment_fixed_size")) ki.group_fixed = static_cast<uint32_t>(v->as_u64());
                            if (const auto* v = kv.get(".private_segment_fixed_size")) ki.private_fixed = static_cast<uint32_t>(v->as_u64());
                            if (const auto* args = kv.get(".args"); args && args->kind == MpVal::Arr) {
                                for (const MpVal& av : args->arr) {
                                    ArgDesc ad;
                                    if (const auto* v = av.get(".offset")) ad.offset = static_cast<uint32_t>(v->as_u64());
                                    if (const auto* v = av.get(".size")) ad.size = static_cast<uint32_t>(v->as_u64());
                                    std::string vk;
                                    if (const auto* v = av.get(".value_kind")) vk = v->s;
                                    if (vk == "by_value" || vk == "global_buffer") {
                                        ad.kind = ArgDesc::Explicit;
                                        ki.explicit_args.push_back(ad);
                                    } else {
                                        if (vk == "hidden_block_count_x") ad.kind = ArgDesc::HiddenBlockCountX;
                                        else if (vk == "hidden_block_count_y") ad.kind = ArgDesc::HiddenBlockCountY;
                                        else if (vk == "hidden_block_count_z") ad.kind = ArgDesc::HiddenBlockCountZ;
                                        else if (vk == "hidden_group_size_x") ad.kind = ArgDesc::HiddenGroupSizeX;
                                        else if (vk == "hidden_group_size_y") ad.kind = ArgDesc::HiddenGroupSizeY;
                                        else if (vk == "hidden_group_size_z") ad.kind = ArgDesc::HiddenGroupSizeZ;
                                        else if (vk == "hidden_remainder_x") ad.kind = ArgDesc::HiddenRemainderX;
                                        else if (vk == "hidden_remainder_y") ad.kind = ArgDesc::HiddenRemainderY;
                                        else if (vk == "hidden_remainder_z") ad.kind = ArgDesc::HiddenRemainderZ;
                                        else if (vk == "hidden_global_offset_x") ad.kind = ArgDesc::HiddenGlobalOffsetX;
                                        else if (vk == "hidden_global_offset_y") ad.kind = ArgDesc::HiddenGlobalOffsetY;
                                        else if (vk == "hidden_global_offset_z") ad.kind = ArgDesc::HiddenGlobalOffsetZ;
                                        else if (vk == "hidden_grid_dims") ad.kind = ArgDesc::HiddenGridDims;
                                        else if (vk == "hidden_dynamic_lds_size") ad.kind = ArgDesc::HiddenDynamicLdsSize;
                                        else ad.kind = ArgDesc::HiddenZero64;
                                        ki.hidden_args.push_back(ad);
                                    }
                                }
                            }
                            mod->kernels[ki.name] = std::move(ki);
                        }
                    }
                }
            }
        }
    }

    // Ensure GPU sees freshly copied code object & rodata on next dispatch.
    for (Stream* s : live_streams) {
        if (s) s->need_sys_acquire = true;
    }
    mod->loaded = true;
    // Release glibc heap pages temporarily grown by ZSTD CCOB decompression of large .hsaco bundles.
    (void)malloc_trim(0);
    return true;
}

void Runtime::preload_all_modules() {
    if (!ensure_init()) return;
    resolved_kernels.reserve(func_map.size() + 16);
    for (FatbinModule* mod : modules) {
        if (mod && !mod->loaded) {
            (void)load_module(mod);
        }
    }
    for (const auto& kv : func_map) {
        if (resolved_kernels.find(kv.first) != resolved_kernels.end()) continue;
        FatbinModule* mod = kv.second.first;
        if (!mod || !mod->loaded) continue;
        auto kit = mod->kernels.find(kv.second.second);
        if (kit != mod->kernels.end()) {
            resolved_kernels[kv.first] = &kit->second;
        }
    }
    (void)malloc_trim(0);
}

const KernelInfo* Runtime::resolve_kernel(const void* host_func) {
    auto cit = resolved_kernels.find(host_func);
    if (cit != resolved_kernels.end()) return cit->second;
    auto fit = func_map.find(host_func);
    if (fit == func_map.end()) return nullptr;
    FatbinModule* mod = fit->second.first;
    if (!load_module(mod)) return nullptr;
    auto kit = mod->kernels.find(fit->second.second);
    if (kit == mod->kernels.end()) return nullptr;
    const KernelInfo* ki = &kit->second;
    resolved_kernels[host_func] = ki;
    return ki;
}

void Runtime::pack_kernargs(const KernelInfo& ki, dim3 grid, dim3 block, void** args, size_t shmem, uint8_t* dst) {
    if (ki.kernarg_size == 0) return;
    std::memset(dst, 0, ki.kernarg_size);
    for (size_t i = 0; i < ki.explicit_args.size(); ++i) {
        const ArgDesc& a = ki.explicit_args[i];
        std::memcpy(dst + a.offset, args[i], a.size);
    }
    const uint16_t dims = (grid.z > 1 || block.z > 1) ? 3u : ((grid.y > 1 || block.y > 1) ? 2u : 1u);
    for (const ArgDesc& h : ki.hidden_args) {
        switch (h.kind) {
            case ArgDesc::HiddenBlockCountX: { const uint32_t v = grid.x; std::memcpy(dst + h.offset, &v, 4); break; }
            case ArgDesc::HiddenBlockCountY: { const uint32_t v = grid.y; std::memcpy(dst + h.offset, &v, 4); break; }
            case ArgDesc::HiddenBlockCountZ: { const uint32_t v = grid.z; std::memcpy(dst + h.offset, &v, 4); break; }
            case ArgDesc::HiddenGroupSizeX: { const uint16_t v = static_cast<uint16_t>(block.x); std::memcpy(dst + h.offset, &v, 2); break; }
            case ArgDesc::HiddenGroupSizeY: { const uint16_t v = static_cast<uint16_t>(block.y); std::memcpy(dst + h.offset, &v, 2); break; }
            case ArgDesc::HiddenGroupSizeZ: { const uint16_t v = static_cast<uint16_t>(block.z); std::memcpy(dst + h.offset, &v, 2); break; }
            case ArgDesc::HiddenGridDims: { std::memcpy(dst + h.offset, &dims, 2); break; }
            case ArgDesc::HiddenDynamicLdsSize: { const uint32_t v = static_cast<uint32_t>(shmem); std::memcpy(dst + h.offset, &v, 4); break; }
            default: break;  // remainders, global offsets, and hostcall buffer stay 0
        }
    }
}

HsaKernelDispatchPkt Runtime::make_dispatch_pkt(const KernelInfo& ki, dim3 grid, dim3 block, size_t shmem, uint64_t karg_va) {
    HsaKernelDispatchPkt pkt{};
    pkt.workgroup_size_x = static_cast<uint16_t>(block.x);
    pkt.workgroup_size_y = static_cast<uint16_t>(block.y);
    pkt.workgroup_size_z = static_cast<uint16_t>(block.z);
    pkt.grid_size_x = grid.x * block.x;
    pkt.grid_size_y = grid.y * block.y;
    pkt.grid_size_z = grid.z * block.z;
    pkt.private_segment_size = ki.private_fixed;
    pkt.group_segment_size = ki.group_fixed + static_cast<uint32_t>(shmem);
    pkt.kernel_object = ki.kernel_object;
    pkt.kernarg_address = karg_va;
    return pkt;
}

}  // namespace q4kfd

extern "C" void q4_kfd_preload_all_modules(void) {
    auto& rt = q4kfd::Runtime::get();
    std::lock_guard<std::mutex> lk(rt.mu);
    rt.preload_all_modules();
}
