#!/usr/bin/env python3
"""Audit AMDGPU HSACO kernel metadata (VGPR, SGPR, LDS, spills, .text) and Ninja compile times.

Parses Clang HIP `.hip_fatbin` sections (both compressed `CCOB` v2/v3 zstd/zlib and uncompressed
`__CLANG_OFFLOAD_BUNDLE__`) from `.o` files or linked binaries, decodes ELF64 `NT_AMDGPU_METADATA`
(MsgPack), and optionally joins with `.ninja_log` compile durations.

Zero external Python packages required (uses `zstd` CLI for CCOB method=1).
"""

import argparse
import json
import os
import re
import struct
import subprocess
import sys
import zlib
from pathlib import Path


def _decode_msgpack(buf: bytes, off: int = 0):
    b = buf[off]
    off += 1
    if b <= 0x7F:
        return b, off
    if b >= 0xE0:
        return b - 256, off
    if 0x80 <= b <= 0x8F:
        n = b & 0x0F
        d = {}
        for _ in range(n):
            k, off = _decode_msgpack(buf, off)
            v, off = _decode_msgpack(buf, off)
            d[k] = v
        return d, off
    if 0x90 <= b <= 0x9F:
        n = b & 0x0F
        a = []
        for _ in range(n):
            v, off = _decode_msgpack(buf, off)
            a.append(v)
        return a, off
    if 0xA0 <= b <= 0xBF:
        n = b & 0x1F
        return buf[off : off + n].decode("utf-8", "replace"), off + n
    if b == 0xC0:
        return None, off
    if b == 0xC2:
        return False, off
    if b == 0xC3:
        return True, off
    if b == 0xC4:
        n = buf[off]
        return buf[off + 1 : off + 1 + n], off + 1 + n
    if b == 0xC5:
        n = struct.unpack_from(">H", buf, off)[0]
        return buf[off + 2 : off + 2 + n], off + 2 + n
    if b == 0xC6:
        n = struct.unpack_from(">I", buf, off)[0]
        return buf[off + 4 : off + 4 + n], off + 4 + n
    if b == 0xCA:
        return struct.unpack_from(">f", buf, off)[0], off + 4
    if b == 0xCB:
        return struct.unpack_from(">d", buf, off)[0], off + 8
    if b == 0xCC:
        return buf[off], off + 1
    if b == 0xCD:
        return struct.unpack_from(">H", buf, off)[0], off + 2
    if b == 0xCE:
        return struct.unpack_from(">I", buf, off)[0], off + 4
    if b == 0xCF:
        return struct.unpack_from(">Q", buf, off)[0], off + 8
    if b == 0xD0:
        return struct.unpack_from(">b", buf, off)[0], off + 1
    if b == 0xD1:
        return struct.unpack_from(">h", buf, off)[0], off + 2
    if b == 0xD2:
        return struct.unpack_from(">i", buf, off)[0], off + 4
    if b == 0xD3:
        return struct.unpack_from(">q", buf, off)[0], off + 8
    if b == 0xD9:
        n = buf[off]
        return buf[off + 1 : off + 1 + n].decode("utf-8", "replace"), off + 1 + n
    if b == 0xDA:
        n = struct.unpack_from(">H", buf, off)[0]
        return buf[off + 2 : off + 2 + n].decode("utf-8", "replace"), off + 2 + n
    if b == 0xDB:
        n = struct.unpack_from(">I", buf, off)[0]
        return buf[off + 4 : off + 4 + n].decode("utf-8", "replace"), off + 4 + n
    if b == 0xDC:
        n = struct.unpack_from(">H", buf, off)[0]
        off += 2
        a = []
        for _ in range(n):
            v, off = _decode_msgpack(buf, off)
            a.append(v)
        return a, off
    if b == 0xDD:
        n = struct.unpack_from(">I", buf, off)[0]
        off += 4
        a = []
        for _ in range(n):
            v, off = _decode_msgpack(buf, off)
            a.append(v)
        return a, off
    if b == 0xDE:
        n = struct.unpack_from(">H", buf, off)[0]
        off += 2
        d = {}
        for _ in range(n):
            k, off = _decode_msgpack(buf, off)
            v, off = _decode_msgpack(buf, off)
            d[k] = v
        return d, off
    if b == 0xDF:
        n = struct.unpack_from(">I", buf, off)[0]
        off += 4
        d = {}
        for _ in range(n):
            k, off = _decode_msgpack(buf, off)
            v, off = _decode_msgpack(buf, off)
            d[k] = v
        return d, off
    raise ValueError(f"Unsupported msgpack tag 0x{b:02x} at {off - 1}")


def _elf_sections(data: bytes):
    if len(data) < 64 or data[:4] != b"\x7fELF" or data[4] != 2:
        return {}
    e_shoff = struct.unpack_from("<Q", data, 40)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", data, 58)
    if e_shoff == 0 or e_shnum == 0 or e_shstrndx >= e_shnum:
        return {}
    shstr_off = struct.unpack_from("<Q", data, e_shoff + e_shstrndx * e_shentsize + 24)[0]
    out = {}
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        sh_name, sh_type, sh_flags, sh_addr, sh_offset, sh_size = struct.unpack_from("<IIQQQQ", data, off)
        end = data.find(b"\x00", shstr_off + sh_name)
        name = data[shstr_off + sh_name : end].decode("ascii", "replace")
        out[name] = (sh_type, sh_offset, sh_size)
    return out


def _decompress_ccob(blob: bytes):
    """Yield uncompressed __CLANG_OFFLOAD_BUNDLE__ chunks from a .hip_fatbin section."""
    pos = 0
    n = len(blob)
    while pos + 24 <= n:
        if blob[pos : pos + 4] == b"CCOB":
            ver, method = struct.unpack_from("<HH", blob, pos + 4)
            if ver == 2:
                total_sz, uncomp_sz = struct.unpack_from("<II", blob, pos + 8)
                hdr_sz = 24
            elif ver == 3:
                total_sz, uncomp_sz = struct.unpack_from("<QQ", blob, pos + 8)
                hdr_sz = 32
            else:
                break
            comp = blob[pos + hdr_sz : pos + total_sz]
            if method == 0:
                yield zlib.decompress(comp)
            elif method == 1:
                p = subprocess.run(["zstd", "-dc"], input=comp, capture_output=True, check=True)
                yield p.stdout
            else:
                raise ValueError(f"Unknown CCOB compression method {method}")
            pos = (pos + total_sz + 7) & ~7
        elif blob[pos : pos + 24] == b"__CLANG_OFFLOAD_BUNDLE__":
            yield blob[pos:]
            break
        else:
            pos += 8


def _extract_hsaco_images(bundle: bytes):
    """Yield (triple, elf_bytes) from an uncompressed __CLANG_OFFLOAD_BUNDLE__."""
    magic = b"__CLANG_OFFLOAD_BUNDLE__"
    if not bundle.startswith(magic):
        return
    num = struct.unpack_from("<Q", bundle, 24)[0]
    off = 32
    for _ in range(num):
        boff, bsz, id_len = struct.unpack_from("<QQQ", bundle, off)
        off += 24
        triple = bundle[off : off + id_len].decode("ascii", "replace")
        off += id_len
        if bsz > 0 and "amdgcn" in triple:
            yield triple, bundle[boff : boff + bsz]


def _parse_hsaco_elf(elf: bytes):
    secs = _elf_sections(elf)
    text_bytes = secs[".text"][2] if ".text" in secs else 0
    kernels = []
    if ".note" in secs:
        _, noff, nsz = secs[".note"]
        p = noff
        end = noff + nsz
        while p + 12 <= end:
            namesz, descsz, ntype = struct.unpack_from("<III", elf, p)
            p += 12
            name = elf[p : p + namesz].rstrip(b"\x00")
            p = (p + namesz + 3) & ~3
            desc = elf[p : p + descsz]
            p = (p + descsz + 3) & ~3
            if name == b"AMDGPU" and ntype == 32:  # NT_AMDGPU_METADATA
                meta, _ = _decode_msgpack(desc, 0)
                for k in meta.get("amdhsa.kernels", []):
                    kernels.append(
                        {
                            "name": k.get(".name", ""),
                            "vgpr": int(k.get(".vgpr_count", 0)),
                            "sgpr": int(k.get(".sgpr_count", 0)),
                            "lds": int(k.get(".group_segment_fixed_size", 0)),
                            "priv": int(k.get(".private_segment_fixed_size", 0)),
                            "wave": int(k.get(".wavefront_size", 32)),
                            "vgpr_spill": int(k.get(".vgpr_spill_count", 0)),
                            "sgpr_spill": int(k.get(".sgpr_spill_count", 0)),
                        }
                    )
    return text_bytes, kernels


def _demangle_batch(names):
    if not names:
        return {}
    try:
        p = subprocess.run(["c++filt"], input="\n".join(names), text=True, capture_output=True, check=True)
        out = p.stdout.splitlines()
        if len(out) == len(names):
            return dict(zip(names, out))
    except Exception:
        pass
    return {n: n for n in names}


def _parse_ninja_log(log_path: Path):
    """Return {basename.cu.o: duration_sec} using the latest entry per target."""
    times = {}
    if not log_path.is_file():
        return times
    with log_path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line or line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 4:
                continue
            try:
                start_ms, end_ms = int(parts[0]), int(parts[1])
            except ValueError:
                continue
            target = parts[3]
            times[os.path.basename(target)] = max(0.0, (end_ms - start_ms) / 1000.0)
    return times


def audit_file(path: Path):
    data = path.read_bytes()
    secs = _elf_sections(data)
    if ".hip_fatbin" not in secs:
        return 0, []
    _, off, sz = secs[".hip_fatbin"]
    blob = data[off : off + sz]
    tot_text = 0
    all_kernels = []
    for bundle in _decompress_ccob(blob):
        for _triple, elf in _extract_hsaco_images(bundle):
            tb, ks = _parse_hsaco_elf(elf)
            tot_text += tb
            all_kernels.extend(ks)
    return tot_text, all_kernels


def main():
    ap = argparse.ArgumentParser(description="Audit HSACO kernel metadata and Ninja compile times.")
    ap.add_argument("target", nargs="?", default="build/engine", help="Build dir (with CMakeFiles/) or ELF binary/.o")
    ap.add_argument("--only-tu", default="", help="Regex matching TU basename (e.g. 'q4_moe|pm_|q4_hc')")
    ap.add_argument("--exclude-tu", default="", help="Regex excluding TU basename")
    ap.add_argument("--max-spills", type=int, default=-1, help="Fail if spilling kernel count exceeds this")
    ap.add_argument("--max-kernels", type=int, default=-1, help="Fail if total kernel count exceeds this")
    ap.add_argument("--max-vgpr", type=int, default=-1, help="Fail if max VGPR exceeds this (excluding --vgpr-allow)")
    ap.add_argument("--vgpr-allow", default="", help="Regex of kernel names exempt from --max-vgpr")
    ap.add_argument("--max-tu-sec", type=float, default=-1.0, help="Fail if slowest audited TU exceeds this (seconds)")
    ap.add_argument("--vgpr-warn", type=int, default=160, help="List kernels with VGPR > this")
    ap.add_argument("--json", action="store_true", help="Emit JSON summary")
    args = ap.parse_args()

    tpath = Path(args.target)
    only_re = re.compile(args.only_tu) if args.only_tu else None
    excl_re = re.compile(args.exclude_tu) if args.exclude_tu else None
    vgpr_allow_re = re.compile(args.vgpr_allow) if args.vgpr_allow else None

    obj_files = []
    ninja_times = {}
    if tpath.is_dir():
        ninja_times = _parse_ninja_log(tpath / ".ninja_log")
        for sub in ["CMakeFiles/q4_gpu.dir", "CMakeFiles/q4_kfd.dir"]:
            d = tpath / sub
            if d.is_dir():
                for p in sorted(d.rglob("*.cu.o")):
                    bn = p.name
                    if only_re and not only_re.search(bn):
                        continue
                    if excl_re and excl_re.search(bn):
                        continue
                    obj_files.append(p)
    else:
        obj_files = [tpath]

    tu_rows = []
    all_k = []
    for p in obj_files:
        tb, ks = audit_file(p)
        bn = p.name
        csec = ninja_times.get(bn, None)
        max_v = max((k["vgpr"] for k in ks), default=0)
        max_l = max((k["lds"] for k in ks), default=0)
        spills = [k for k in ks if k["priv"] > 0 or k["vgpr_spill"] > 0 or k["sgpr_spill"] > 0]
        tu_rows.append(
            {
                "tu": bn,
                "kernels": len(ks),
                "text_bytes": tb,
                "max_vgpr": max_v,
                "max_lds": max_l,
                "spills": len(spills),
                "compile_s": csec,
            }
        )
        for k in ks:
            k2 = dict(k)
            k2["tu"] = bn
            all_k.append(k2)

    dem = _demangle_batch([k["name"] for k in all_k])
    for k in all_k:
        k["pretty"] = dem.get(k["name"], k["name"])

    spilling = [k for k in all_k if k["priv"] > 0 or k["vgpr_spill"] > 0 or k["sgpr_spill"] > 0]
    high_vgpr = sorted([k for k in all_k if k["vgpr"] > args.vgpr_warn], key=lambda x: -x["vgpr"])
    tot_kernels = len(all_k)
    tot_text = sum(r["text_bytes"] for r in tu_rows)
    compiled_secs = [r["compile_s"] for r in tu_rows if r["compile_s"] is not None]
    max_tu_s = max(compiled_secs, default=0.0)
    sum_tu_s = sum(compiled_secs)

    if args.json:
        print(
            json.dumps(
                {
                    "total_kernels": tot_kernels,
                    "total_text_bytes": tot_text,
                    "spill_count": len(spilling),
                    "max_vgpr": max((k["vgpr"] for k in all_k), default=0),
                    "max_tu_sec": round(max_tu_s, 3),
                    "sum_tu_sec": round(sum_tu_s, 3),
                    "tus": tu_rows,
                    "spilling_kernels": spilling,
                },
                indent=2,
            )
        )
    else:
        print(f"=== HSACO Audit: {tpath} ({len(tu_rows)} TUs) ===")
        print(f"{'TU':34s} {'Kern':>5s} {'TextKiB':>8s} {'MaxVGPR':>7s} {'MaxLDS':>7s} {'Spill':>5s} {'CompS':>7s}")
        for r in sorted(tu_rows, key=lambda x: -(x["compile_s"] or 0.0)):
            cs = f"{r['compile_s']:6.2f}s" if r["compile_s"] is not None else "    n/a"
            print(
                f"{r['tu']:34s} {r['kernels']:5d} {r['text_bytes']/1024:8.1f} "
                f"{r['max_vgpr']:7d} {r['max_lds']:7d} {r['spills']:5d} {cs:>7s}"
            )
        print("-" * 79)
        print(
            f"{'TOTAL':34s} {tot_kernels:5d} {tot_text/1024:8.1f} "
            f"{max((k['vgpr'] for k in all_k), default=0):7d} "
            f"{max((k['lds'] for k in all_k), default=0):7d} {len(spilling):5d} "
            f"{sum_tu_s:6.2f}s (max {max_tu_s:.2f}s)"
        )
        if spilling:
            print(f"\nSpilling kernels ({len(spilling)}):")
            for k in spilling:
                print(
                    f"  [{k['tu']}] priv={k['priv']}B vspill={k['vgpr_spill']} sspill={k['sgpr_spill']} "
                    f"VGPR={k['vgpr']} LDS={k['lds']}  {k['pretty']}"
                )
        if high_vgpr:
            print(f"\nHigh-VGPR kernels (VGPR > {args.vgpr_warn}, showing top 20 of {len(high_vgpr)}):")
            for k in high_vgpr[:20]:
                print(f"  [{k['tu']}] VGPR={k['vgpr']:3d} LDS={k['lds']:5d} priv={k['priv']}B  {k['pretty']}")

    rc = 0
    if args.max_spills >= 0 and len(spilling) > args.max_spills:
        print(f"FAIL: spill_count={len(spilling)} > max_spills={args.max_spills}", file=sys.stderr)
        rc = 1
    if args.max_kernels >= 0 and tot_kernels > args.max_kernels:
        print(f"FAIL: total_kernels={tot_kernels} > max_kernels={args.max_kernels}", file=sys.stderr)
        rc = 1
    if args.max_vgpr >= 0:
        bad = [
            k
            for k in all_k
            if k["vgpr"] > args.max_vgpr and not (vgpr_allow_re and vgpr_allow_re.search(k["pretty"]))
        ]
        if bad:
            print(f"FAIL: {len(bad)} kernels exceed max_vgpr={args.max_vgpr} (worst={bad[0]['vgpr']})", file=sys.stderr)
            rc = 1
    if args.max_tu_sec >= 0.0 and max_tu_s > args.max_tu_sec:
        print(f"FAIL: max_tu_sec={max_tu_s:.2f}s > limit={args.max_tu_sec:.2f}s", file=sys.stderr)
        rc = 1
    sys.exit(rc)


if __name__ == "__main__":
    main()
