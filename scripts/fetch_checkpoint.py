#!/usr/bin/env python3
"""Download and losslessly optimize Qwen4-35B-A3B Strata checkpoints.

Stdlib-only Python 3 script (zero external pip dependencies):
  - Resumable HTTP Range downloads from Hugging Face with progress and SHA256/ETag checks
  - --from-local <dir> mode to optimize already-downloaded checkpoints (e.g. /qwen4) offline
  - Auto-builds tools/strata_repack (if missing or stale) and runs lossless transforms
    (2 MiB alignment, TILE_16x64_W32_SOA swizzle, inv_sxd, lm_head Cauchy-Schwarz norms/proxy,
     STRP global hotness sort, --slim-aux Sec 2 pruning, and --verify before atomic rename)
  - Prints a clean before/after summary table.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple


DEFAULT_HF_REPO = "strata-engine/Qwen4-35B-A3B-Strata"
DEFAULT_BASE_REPO = "Qwen/Qwen4-35B-A3B"

PACK_SPECS: Dict[str, Tuple[str, str, bool]] = {
    # pack_name: (remote_or_local_source_filename, local_output_filename, default_experts_q4)
    "compact-v3": ("Qwen4-35B-A3B-Compact-v3.strata", "Qwen4-35B-A3B-Compact-v3.strata", False),
    "balanced-v3": ("Qwen4-35B-A3B-Balanced-v3.strata", "Qwen4-35B-A3B-Balanced-v3.strata", False),
    "balanced-q4": ("Qwen4-35B-A3B-Balanced-v3.strata", "Qwen4-35B-A3B-Balanced-v3-Q4.strata", True),
    "compact": ("Qwen4-35B-A3B-Compact.strata", "Qwen4-35B-A3B-Compact.strata", False),
    "balanced": ("Qwen4-35B-A3B-Balanced.strata", "Qwen4-35B-A3B-Balanced.strata", False),
    "ultra": ("Qwen4-35B-A3B-Ultra.strata", "Qwen4-35B-A3B-Ultra.strata", False),
}

MTP_REMOTE_CANDIDATES = [
    "Qwen4-35B-A3B-MTP-ptq-e45bb9529f2e.strata",
    "Qwen4-35B-A3B-MTP.strata",
]
MTP_LOCAL_NAME = "Qwen4-35B-A3B-MTP.strata"

PLE_FILENAMES: Dict[str, str] = {
    "q4": "Qwen4-35B-A3B-PLE-Q4.gguf",
    "q8": "Qwen4-35B-A3B-PLE-Q8_0.gguf",
}
VISION_FILENAME = "Qwen4-35B-A3B-Vision.strata"

SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")


@dataclass
class FileSpec:
    role: str                    # "main", "mtp", "ple", "vision", "tokenizer", "config"
    local_name: str              # Destination filename inside --out-dir
    remote_candidates: List[Tuple[str, str]]  # [(hf_repo, remote_path), ...]
    repack: bool = False         # Run tools/strata_repack on this file
    optional: bool = False       # Warn instead of failing if absent


@dataclass
class OpResult:
    role: str
    name: str
    action: str
    in_bytes: int = 0
    out_bytes: int = 0
    repack_summary: Optional[Dict] = None


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def fmt_bytes(n: int) -> str:
    if n < 1024:
        return f"{n} B"
    if n < 1024 ** 2:
        return f"{n / 1024:.1f} KiB"
    if n < 1024 ** 3:
        return f"{n / (1024 ** 2):.2f} MiB"
    return f"{n / (1024 ** 3):.2f} GiB"


def fmt_delta(before: int, after: int) -> str:
    diff = after - before
    sign = "+" if diff >= 0 else "-"
    return f"{sign}{fmt_bytes(abs(diff))}"


def strip_etag(etag: Optional[str]) -> Optional[str]:
    if not etag:
        return None
    s = etag.strip()
    if s.startswith("W/"):
        s = s[2:].strip()
    return s.strip('"').strip()


def sha256_file(path: Path, chunk_size: int = 4 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def hf_resolve_url(repo_id: str, filename: str, revision: str) -> str:
    encoded = urllib.parse.quote(filename, safe="/")
    return f"https://huggingface.co/{repo_id}/resolve/{revision}/{encoded}"


def probe_hf_file(
    repo_id: str,
    filename: str,
    revision: str,
    token: Optional[str],
    timeout: float = 30.0,
) -> Optional[Tuple[str, Optional[int], Optional[str], Optional[str]]]:
    """Probe HF resolve endpoint without following redirect to capture X-Linked-Etag (LFS SHA256) & size.

    Returns (download_url, expected_size, expected_sha256, etag) or None if 404.
    """
    url = hf_resolve_url(repo_id, filename, revision)
    headers = {"User-Agent": "qwen4-780m-fetch-checkpoint/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    opener = urllib.request.build_opener(_NoRedirectHandler())
    req = urllib.request.Request(url, headers=headers, method="HEAD")
    try:
        with opener.open(req, timeout=timeout) as resp:
            hdrs = resp.headers
            size = int(hdrs["Content-Length"]) if hdrs.get("Content-Length") else None
            etag = strip_etag(hdrs.get("X-Linked-Etag") or hdrs.get("ETag"))
            sha = etag.lower() if (etag and SHA256_HEX_RE.match(etag)) else None
            return url, size, sha, etag
    except urllib.error.HTTPError as e:
        if e.code in (301, 302, 303, 307, 308):
            hdrs = e.headers
            loc = hdrs.get("Location")
            dl_url = urllib.parse.urljoin(url, loc) if loc else url
            size_str = hdrs.get("X-Linked-Size") or hdrs.get("Content-Length")
            size = int(size_str) if (size_str and size_str.isdigit()) else None
            etag = strip_etag(hdrs.get("X-Linked-Etag") or hdrs.get("ETag"))
            sha = etag.lower() if (etag and SHA256_HEX_RE.match(etag)) else None
            # If size wasn't on the 302 response, HEAD the redirect target
            if size is None and dl_url != url:
                try:
                    treq = urllib.request.Request(dl_url, headers={"User-Agent": headers["User-Agent"]}, method="HEAD")
                    with urllib.request.urlopen(treq, timeout=timeout) as tresp:
                        cl = tresp.headers.get("Content-Length")
                        if cl and cl.isdigit():
                            size = int(cl)
                        if not etag:
                            etag = strip_etag(tresp.headers.get("ETag"))
                            if etag and SHA256_HEX_RE.match(etag):
                                sha = etag.lower()
                except Exception:
                    pass
            return dl_url, size, sha, etag
        if e.code == 404:
            return None
        raise


def download_resumable(
    url: str,
    dst: Path,
    expected_size: Optional[int],
    expected_sha256: Optional[str],
    expected_etag: Optional[str],
    token: Optional[str],
    verify_sha: bool = True,
    timeout: float = 60.0,
) -> int:
    """Download URL to dst with HTTP Range resume, progress display, and SHA256/ETag check."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    etag_sidecar = dst.with_name(dst.name + ".etag")

    # Skip download if destination already exists and matches size + ETag/SHA256
    if dst.exists():
        cur_sz = dst.stat().st_size
        size_ok = (expected_size is None) or (cur_sz == expected_size)
        if size_ok:
            if expected_sha256 and verify_sha:
                if etag_sidecar.exists() and etag_sidecar.read_text().strip().lower() == expected_sha256.lower():
                    print(f"  [cached] {dst.name} ({fmt_bytes(cur_sz)}, sha256 cached)")
                    return cur_sz
                print(f"  [verify] {dst.name} existing file SHA256...")
                got_sha = sha256_file(dst)
                if got_sha == expected_sha256.lower():
                    etag_sidecar.write_text(got_sha + "\n")
                    print(f"  [cached] {dst.name} ({fmt_bytes(cur_sz)}, sha256 OK)")
                    return cur_sz
                print(f"  [mismatch] {dst.name} SHA256 mismatch (got {got_sha[:12]}...), re-downloading")
            elif expected_etag and etag_sidecar.exists() and etag_sidecar.read_text().strip() == expected_etag:
                print(f"  [cached] {dst.name} ({fmt_bytes(cur_sz)}, etag OK)")
                return cur_sz
            elif expected_size is not None:
                print(f"  [cached] {dst.name} ({fmt_bytes(cur_sz)})")
                return cur_sz

    part = dst.with_name(dst.name + ".part")
    existing = part.stat().st_size if part.exists() else 0
    if expected_size is not None and existing > expected_size:
        part.unlink()
        existing = 0

    headers = {"User-Agent": "qwen4-780m-fetch-checkpoint/1.0"}
    # Only send HF Authorization header to huggingface.co hosts (not signed S3/CDN URLs)
    parsed = urllib.parse.urlparse(url)
    if token and parsed.hostname and parsed.hostname.endswith("huggingface.co"):
        headers["Authorization"] = f"Bearer {token}"

    mode = "wb"
    if existing > 0:
        if expected_size is not None and existing == expected_size:
            pass  # Already fully downloaded into .part; jump straight to verification
        else:
            headers["Range"] = f"bytes={existing}-"
            mode = "ab"

    need_fetch = not (expected_size is not None and existing == expected_size)
    if need_fetch:
        req = urllib.request.Request(url, headers=headers)
        try:
            resp = urllib.request.urlopen(req, timeout=timeout)
        except urllib.error.HTTPError as e:
            if e.code == 416 and expected_size is not None and existing == expected_size:
                resp = None
            else:
                raise

        if resp is not None:
            with resp:
                status = getattr(resp, "status", 200)
                if mode == "ab" and status != 206:
                    # Server ignored Range header; restart cleanly from byte 0
                    existing = 0
                    mode = "wb"
                cl = resp.headers.get("Content-Length")
                if expected_size is None and cl and cl.isdigit():
                    expected_size = existing + int(cl) if status == 206 else int(cl)

                is_tty = sys.stdout.isatty()
                t0 = time.monotonic()
                last_print = t0
                downloaded_session = 0
                written = existing

                with part.open(mode) as f:
                    while True:
                        chunk = resp.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
                        written += len(chunk)
                        downloaded_session += len(chunk)
                        now = time.monotonic()
                        if now - last_print >= 0.3:
                            elapsed = max(now - t0, 1e-3)
                            rate = downloaded_session / elapsed
                            if expected_size and expected_size > 0:
                                pct = 100.0 * written / expected_size
                                eta = (expected_size - written) / max(rate, 1.0)
                                line = (
                                    f"  [dl] {dst.name}: {pct:5.1f}% "
                                    f"({fmt_bytes(written)} / {fmt_bytes(expected_size)}) "
                                    f"{rate / (1024**2):6.1f} MiB/s ETA {eta:5.0f}s"
                                )
                            else:
                                line = f"  [dl] {dst.name}: {fmt_bytes(written)} ({rate / (1024**2):.1f} MiB/s)"
                            if is_tty:
                                sys.stdout.write("\r" + line + "   ")
                                sys.stdout.flush()
                            else:
                                print(line, flush=True)
                            last_print = now

                if is_tty:
                    sys.stdout.write("\r" + " " * 96 + "\r")
                    sys.stdout.flush()
                elapsed = max(time.monotonic() - t0, 1e-3)
                print(
                    f"  [dl] {dst.name}: {fmt_bytes(written)} "
                    f"({downloaded_session / elapsed / (1024**2):.1f} MiB/s)"
                )

    final_size = part.stat().st_size
    if expected_size is not None and final_size != expected_size:
        raise RuntimeError(
            f"Size mismatch for {dst.name}: got {final_size} B, expected {expected_size} B "
            f"(partial file kept at {part} for resume)"
        )

    if expected_sha256 and verify_sha:
        print(f"  [sha256] verifying {dst.name}...")
        got_sha = sha256_file(part)
        if got_sha != expected_sha256.lower():
            raise RuntimeError(
                f"SHA256 verification failed for {dst.name}: expected {expected_sha256}, got {got_sha}"
            )
        etag_sidecar.write_text(got_sha + "\n")
    elif expected_etag:
        etag_sidecar.write_text(expected_etag + "\n")

    os.replace(part, dst)
    return final_size


def load_sha256_manifest(path: Optional[Path]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    if not path:
        return out
    for raw_line in path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 2 and SHA256_HEX_RE.match(parts[0]):
            out[Path(parts[1]).name] = parts[0].lower()
    return out


def ensure_repack_binary(repack_bin: Path, root: Path, dry_run: bool) -> Path:
    """Build tools/strata_repack if missing or older than its sources/headers."""
    src = root / "tools" / "strata_repack.cpp"
    deps = [
        src,
        root / "engine" / "include" / "strata" / "artifact" / "opt_layout.hpp",
        root / "engine" / "include" / "strata" / "artifact" / "strata_reader.hpp",
        root / "engine" / "include" / "strata" / "artifact" / "strata_layout.hpp",
        root / "engine" / "include" / "strata" / "ling32" / "ling32_json.hpp",
    ]
    if not src.exists():
        raise FileNotFoundError(f"Missing repacker source: {src}")

    needs_build = not repack_bin.exists()
    if not needs_build:
        bin_mtime = repack_bin.stat().st_mtime
        for dep in deps:
            if dep.exists() and dep.stat().st_mtime > bin_mtime:
                needs_build = True
                break

    if not needs_build:
        return repack_bin

    cxx = shutil.which("g++") or shutil.which("clang++")
    if not cxx:
        raise RuntimeError("No C++20 compiler (g++ or clang++) found in PATH to build tools/strata_repack")

    zstd_flags: List[str] = ["-lzstd"]
    pkg_cfg = shutil.which("pkg-config")
    if pkg_cfg:
        proc = subprocess.run(
            [pkg_cfg, "--cflags", "--libs", "libzstd"],
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            zstd_flags = shlex.split(proc.stdout.strip())

    cmd = [
        cxx,
        "-O3",
        "-std=c++20",
        "-pthread",
        f"-I{root / 'engine' / 'include'}",
        str(src),
        *zstd_flags,
        "-o",
        str(repack_bin),
    ]
    print(f"[build] {' '.join(shlex.quote(c) for c in cmd)}")
    if dry_run:
        return repack_bin

    repack_bin.parent.mkdir(parents=True, exist_ok=True)
    res = subprocess.run(cmd, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Failed to compile tools/strata_repack (exit {res.returncode})")
    return repack_bin


def build_repack_flags(args: argparse.Namespace, enable_experts_q4: bool = False) -> List[str]:
    flags: List[str] = []
    flags.append("--align-2m" if args.align_2m else "--no-align-2m")
    flags.append("--swizzle-g11" if args.swizzle_g11 else "--no-swizzle-g11")
    flags.append("--inv-sxd" if args.inv_sxd else "--no-inv-sxd")
    flags.append("--lm-head-norms" if args.lm_head_norms else "--no-lm-head-norms")
    flags.append("--strp-sort" if args.strp_sort else "--no-strp-sort")
    flags.append("--slim-aux" if args.slim_aux else "--no-slim-aux")
    if enable_experts_q4:
        flags.append("--experts-q4")
    flags.append("--verify" if args.verify else "--no-verify")
    if args.threads > 0:
        flags.extend(["--threads", str(args.threads)])
    flags.append("--json-summary")
    return flags


def run_repack(
    repack_bin: Path,
    src_path: Path,
    dst_path: Path,
    flags: List[str],
    dry_run: bool,
) -> Optional[Dict]:
    cmd = [str(repack_bin), "--in", str(src_path), "--out", str(dst_path), *flags]
    print(f"[repack] {' '.join(shlex.quote(c) for c in cmd)}")
    if dry_run:
        return None
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr)
        raise RuntimeError(f"strata_repack failed on {src_path.name} (exit {proc.returncode})")
    # Parse last JSON line emitted by --json-summary
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    if not lines:
        return None
    return json.loads(lines[-1])


def link_or_copy(src: Path, dst: Path, copy_files: bool, dry_run: bool) -> str:
    if src.resolve() == dst.resolve():
        return "in-place"
    action = "copy" if copy_files else "symlink"
    print(f"[{action}] {src} -> {dst}")
    if dry_run:
        return f"dry-run ({action})"
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if copy_files:
        tmp = dst.with_name(dst.name + f".tmp.{os.getpid()}")
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    else:
        os.symlink(src.resolve(), dst)
    return action


def apply_strata_suffix(filename: str, suffix: str) -> str:
    if not suffix or not filename.endswith(".strata"):
        return filename
    norm = suffix if suffix[0] in ("-", "_", ".") else ("-" + suffix)
    stem = filename[:-7]
    if stem.endswith(norm):
        return filename
    return stem + norm + ".strata"


def build_remote_specs(args: argparse.Namespace) -> List[FileSpec]:
    src_name, dst_name, _ = PACK_SPECS[args.pack]
    main_dst = dst_name if args.no_transform else apply_strata_suffix(dst_name, args.out_suffix)
    mtp_dst = MTP_LOCAL_NAME if args.no_transform else apply_strata_suffix(MTP_LOCAL_NAME, args.out_suffix)
    specs = [
        FileSpec(
            role="main",
            local_name=main_dst,
            remote_candidates=[(args.hf_repo, src_name)],
            repack=True,
            optional=False,
        )
    ]
    if not args.no_mtp:
        specs.append(
            FileSpec(
                role="mtp",
                local_name=mtp_dst,
                remote_candidates=[(args.hf_repo, c) for c in MTP_REMOTE_CANDIDATES],
                repack=True,
                optional=False,
            )
        )
    if not args.no_ple:
        ple_name = PLE_FILENAMES[args.ple]
        specs.append(
            FileSpec(
                role="ple",
                local_name=ple_name,
                remote_candidates=[(args.hf_repo, ple_name)],
                repack=False,
                optional=False,
            )
        )
    if not args.no_vision:
        specs.append(
            FileSpec(
                role="vision",
                local_name=VISION_FILENAME,
                remote_candidates=[(args.hf_repo, VISION_FILENAME)],
                repack=False,
                optional=True,
            )
        )
    specs.append(
        FileSpec(
            role="tokenizer",
            local_name="tokenizer.json",
            remote_candidates=[(args.hf_repo, "tokenizer.json"), (args.base_repo, "tokenizer.json")],
            repack=False,
            optional=False,
        )
    )
    specs.append(
        FileSpec(
            role="config",
            local_name="config.json",
            remote_candidates=[(args.hf_repo, "config.json"), (args.base_repo, "config.json")],
            repack=False,
            optional=True,
        )
    )
    return specs


def discover_local_files(local_dir: Path, args: argparse.Namespace) -> List[Tuple[str, Path, str, bool]]:
    """Return list of (role, src_path, dst_name, should_repack) from --from-local directory."""
    if not local_dir.is_dir():
        raise FileNotFoundError(f"--from-local directory does not exist: {local_dir}")

    found: List[Tuple[str, Path, str, bool]] = []
    src_name, dst_name, _ = PACK_SPECS[args.pack]
    sfx = "" if args.no_transform else args.out_suffix
    main_path = local_dir / src_name
    if main_path.exists():
        found.append(("main", main_path, apply_strata_suffix(dst_name, sfx), True))
    else:
        # Fallback for synthetic/custom local fixtures: pick non-MTP, non-Vision .strata files
        strata_files = sorted(
            p for p in local_dir.glob("*.strata")
            if "mtp" not in p.name.lower() and "vision" not in p.name.lower()
        )
        if strata_files:
            fallback_dst = dst_name if args.pack == "balanced-q4" else strata_files[0].name
            found.append(("main", strata_files[0], apply_strata_suffix(fallback_dst, sfx), True))
        else:
            raise FileNotFoundError(
                f"Expected {src_name} (or any model .strata file) in {local_dir}"
            )

    if not args.no_mtp:
        mtp_candidates = [local_dir / MTP_LOCAL_NAME] + [local_dir / c for c in MTP_REMOTE_CANDIDATES]
        mtp_candidates += sorted(p for p in local_dir.glob("*.strata") if "mtp" in p.name.lower())
        mtp_path = next((p for p in mtp_candidates if p.exists()), None)
        if mtp_path is not None:
            mtp_dst = MTP_LOCAL_NAME if "qwen4-35b-a3b" in mtp_path.name.lower() else mtp_path.name
            found.append(("mtp", mtp_path, apply_strata_suffix(mtp_dst, sfx), True))

    if not args.no_ple:
        ple_name = PLE_FILENAMES[args.ple]
        ple_path = local_dir / ple_name
        if ple_path.exists():
            found.append(("ple", ple_path, ple_name, False))

    if not args.no_vision:
        vis_path = local_dir / VISION_FILENAME
        if vis_path.exists():
            found.append(("vision", vis_path, VISION_FILENAME, False))

    for role, fname in (("tokenizer", "tokenizer.json"), ("config", "config.json")):
        p = local_dir / fname
        if p.exists():
            found.append((role, p, fname, False))

    return found


def print_summary_table(results: List[OpResult], out_dir: Path, dry_run: bool) -> None:
    print()
    print("=" * 94)
    title = "CHECKPOINT FETCH & OPTIMIZATION SUMMARY (DRY RUN)" if dry_run else "CHECKPOINT FETCH & OPTIMIZATION SUMMARY"
    print(f" {title}")
    print(f" Output directory: {out_dir}")
    print("=" * 94)
    print(f" {'Role':<10} {'File':<42} {'Action':<18} {'Before':>10} {'After':>10}")
    print("-" * 94)

    tot_in = 0
    tot_out = 0
    for r in results:
        tot_in += r.in_bytes
        tot_out += r.out_bytes
        b_str = fmt_bytes(r.in_bytes) if r.in_bytes else "-"
        a_str = fmt_bytes(r.out_bytes) if r.out_bytes else "-"
        print(f" {r.role:<10} {r.name:<42} {r.action:<18} {b_str:>10} {a_str:>10}")

    if tot_in or tot_out:
        print("-" * 94)
        if dry_run:
            print(f" {'TOTAL':<10} {'':<42} {'(dry-run)':<18} {fmt_bytes(tot_in):>10} {'-':>10}")
        else:
            print(
                f" {'TOTAL':<10} {'':<42} {fmt_delta(tot_in, tot_out):<18} "
                f"{fmt_bytes(tot_in):>10} {fmt_bytes(tot_out):>10}"
            )

    repacked = [r for r in results if r.repack_summary]
    if repacked:
        print()
        print(" Lossless Optimization Details:")
        for r in repacked:
            s = r.repack_summary
            assert s is not None
            sec1_ok = "2MiB" if s.get("sec1_2m_aligned") else "16KiB"
            sec4_ok = "2MiB" if s.get("sec4_2m_aligned") else "16KiB"
            print(f"   * {r.name}:")
            print(
                f"       size        : {fmt_bytes(s['in_bytes'])} -> {fmt_bytes(s['out_bytes'])} "
                f"({fmt_delta(s['in_bytes'], s['out_bytes'])})"
            )
            print(
                f"       alignment   : Sec1={sec1_ok} (off={s['sec1_offset']}), "
                f"Sec4={sec4_ok} (off={s['sec4_offset']})"
            )
            print(
                f"       swizzle     : tile_layout_id {s['in_tile_layout_id']} -> {s['out_tile_layout_id']} "
                f"({s['swizzled_tensors']} S8_K_T16 swizzled, {s.get('decoded_f32_tensors', 0)} M%16!=0->F32, "
                f"{s['kept_row_major_s8k']} row-major S8_K kept)"
            )
            print(
                f"       experts     : {s['total_experts']} total, {s['inv_sxd_experts']} inv_sxd "
                f"(active={s['sxd_is_inv']}), STRP sorted={s['strp_sorted']}"
            )
            if s.get("experts_q4"):
                print(
                    f"       experts_q4  : {s.get('experts_q4_requantized_mats', 0)} mats S5/S6/S8->S4_K, "
                    f"{s.get('experts_q4_preserved_s4k_mats', 0)} S4_K mats bit-exact"
                )
            print(
                f"       slimmed aux : dropped {s['slim_aux_dropped_count']} entries "
                f"(saved {fmt_bytes(s['slim_aux_saved_bytes'])}), "
                f"Sec2 {fmt_bytes(s['sec2_in_bytes'])} -> {fmt_bytes(s['sec2_out_bytes'])}"
            )
            if s.get("lm_head_cs"):
                print(
                    f"       lm_head CS  : norms={fmt_bytes(s['lm_head_cs_norms_bytes'])}, "
                    f"q4_proxy={fmt_bytes(s['lm_head_cs_proxy_bytes'])}"
                )
            if s.get("verified"):
                print(
                    f"       verify      : PASS ({s['verify_rows_checked']} rows, "
                    f"{s.get('verify_f32_tensors_checked', 0)} F32 tensors, "
                    f"{s['verify_experts_checked']} experts, "
                    f"{s['verify_cs_queries_checked']} CS queries, "
                    f"{s['verify_cs_false_prunes']} false prunes)"
                )
    print("=" * 94)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Download and losslessly optimize Qwen4-35B-A3B Strata checkpoints.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--pack",
        choices=sorted(PACK_SPECS.keys()),
        default="compact-v3",
        help="Target Strata quantization pack (balanced-q4 fetches Balanced-v3 and re-quantizes S5/S6/S8 experts to S4_K).",
    )
    p.add_argument(
        "--ple",
        choices=sorted(PLE_FILENAMES.keys()),
        default="q4",
        help="PLE GGUF precision to fetch.",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path("./checkpoints/qwen4-35b-a3b"),
        help="Destination directory for downloaded & optimized checkpoints.",
    )
    p.add_argument(
        "--out-suffix",
        default="",
        help="Optional suffix inserted before .strata for repacked outputs (e.g. g11opt or =-g11opt to keep originals untouched).",
    )
    p.add_argument(
        "--from-local",
        type=Path,
        default=None,
        help="Skip network download and optimize checkpoints from an existing local directory (e.g. /qwen4).",
    )
    p.add_argument("--hf-repo", default=DEFAULT_HF_REPO, help="Hugging Face repo for Strata packs.")
    p.add_argument("--base-repo", default=DEFAULT_BASE_REPO, help="Fallback HF repo for tokenizer/config.")
    p.add_argument("--revision", default="main", help="Hugging Face git revision.")
    p.add_argument(
        "--hf-token",
        default=os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"),
        help="Hugging Face Bearer token (defaults to HF_TOKEN env var).",
    )
    p.add_argument("--sha256-file", type=Path, default=None, help="Optional sha256sum file for extra checksum pinning.")
    p.add_argument("--skip-sha256", action="store_true", help="Skip SHA256 verification after HTTP download.")
    p.add_argument("--no-mtp", action="store_true", help="Skip MTP sidecar.")
    p.add_argument("--no-ple", action="store_true", help="Skip PLE GGUF table.")
    p.add_argument("--no-vision", action="store_true", help="Skip Vision shard.")
    p.add_argument(
        "--copy-unchanged",
        action="store_true",
        help="Copy unchanged files (PLE/Vision/tokenizer) instead of symlinking in --from-local mode.",
    )
    p.add_argument(
        "--keep-raw",
        action="store_true",
        help="In HF download mode, keep unmodified .raw.strata files after repacking.",
    )
    p.add_argument(
        "--repack-bin",
        type=Path,
        default=None,
        help="Path to strata_repack binary (defaults to <repo>/build/tools/strata_repack).",
    )
    p.add_argument("--threads", type=int, default=0, help="Worker threads passed to strata_repack (0 = auto).")
    p.add_argument("--dry-run", action="store_true", help="Print planned actions without writing files or downloading.")

    # Transform toggles (all strictly lossless; all enabled by default)
    p.add_argument("--no-transform", action="store_true", help="Escape hatch: skip all offline strata_repack transforms.")
    p.add_argument("--align-2m", action=argparse.BooleanOptionalAction, default=True, help="Align Sec 1 & Sec 4 to 2 MiB.")
    p.add_argument("--swizzle-g11", action=argparse.BooleanOptionalAction, default=True, help="Swizzle eligible S8_K -> TILE_16x64_W32_SOA.")
    p.add_argument("--inv-sxd", action=argparse.BooleanOptionalAction, default=True, help="Invert expert S_xd -> fp16(1/S_xd).")
    p.add_argument("--lm-head-norms", action=argparse.BooleanOptionalAction, default=True, help="Emit lossless lm_head Cauchy-Schwarz Q4 proxy + FP16 norms.")
    p.add_argument("--strp-sort", action=argparse.BooleanOptionalAction, default=True, help="Sort Sec 4 experts by global STRP hotness.")
    p.add_argument("--slim-aux", action=argparse.BooleanOptionalAction, default=True, help="Prune dead Sec 2 lookahead & 67 MiB redundant screen head.")
    p.add_argument(
        "--experts-q4",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Re-quantize S5_K/S6_K/S8_K expert matrices -> MSE-optimal S4_K (default: on for balanced-q4, off otherwise).",
    )
    p.add_argument("--verify", action=argparse.BooleanOptionalAction, default=True, help="Self-check random rows/experts/CS bounds before atomic rename.")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    root = repo_root()
    out_dir: Path = args.out_dir
    repack_bin: Path = args.repack_bin or (root / "build" / "tools" / "strata_repack")
    _, _, default_experts_q4 = PACK_SPECS[args.pack]
    main_experts_q4 = default_experts_q4 if args.experts_q4 is None else bool(args.experts_q4)
    main_repack_flags = build_repack_flags(args, enable_experts_q4=main_experts_q4)
    mtp_repack_flags = build_repack_flags(args, enable_experts_q4=False)

    if not args.no_transform:
        ensure_repack_binary(repack_bin, root, args.dry_run)

    results: List[OpResult] = []

    if args.from_local is not None:
        local_dir = args.from_local
        items = discover_local_files(local_dir, args)
        for role, src_path, dst_name, should_repack in items:
            dst_path = out_dir / dst_name
            in_sz = src_path.stat().st_size if src_path.exists() else 0
            if should_repack and not args.no_transform:
                flags = main_repack_flags if role == "main" else mtp_repack_flags
                summary = run_repack(repack_bin, src_path, dst_path, flags, args.dry_run)
                out_sz = summary["out_bytes"] if summary else (dst_path.stat().st_size if dst_path.exists() else 0)
                results.append(
                    OpResult(
                        role=role,
                        name=dst_name,
                        action="dry-run" if args.dry_run else "repacked",
                        in_bytes=in_sz,
                        out_bytes=out_sz,
                        repack_summary=summary,
                    )
                )
            else:
                act = link_or_copy(src_path, dst_path, args.copy_unchanged, args.dry_run)
                results.append(
                    OpResult(
                        role=role,
                        name=dst_name,
                        action=act,
                        in_bytes=in_sz,
                        out_bytes=in_sz,
                    )
                )
    else:
        pinned_sha = load_sha256_manifest(args.sha256_file)
        specs = build_remote_specs(args)
        for spec in specs:
            dst_path = out_dir / spec.local_name
            if args.dry_run:
                repo0, rpath0 = spec.remote_candidates[0]
                url0 = hf_resolve_url(repo0, rpath0, args.revision)
                print(f"[dry-run] GET {url0} -> {dst_path}")
                if spec.repack and not args.no_transform:
                    raw_path = dst_path.with_suffix(".raw.strata")
                    flags = main_repack_flags if spec.role == "main" else mtp_repack_flags
                    run_repack(repack_bin, raw_path, dst_path, flags, dry_run=True)
                    results.append(OpResult(role=spec.role, name=spec.local_name, action="dl+repack"))
                else:
                    results.append(OpResult(role=spec.role, name=spec.local_name, action="download"))
                continue

            resolved = None
            for repo_id, remote_name in spec.remote_candidates:
                probe = probe_hf_file(repo_id, remote_name, args.revision, args.hf_token)
                if probe is not None:
                    resolved = (repo_id, remote_name, *probe)
                    break

            if resolved is None:
                if spec.optional:
                    print(f"[skip] optional file {spec.local_name} not found on Hugging Face")
                    continue
                raise FileNotFoundError(
                    f"Required file {spec.local_name} not found in candidates: {spec.remote_candidates}"
                )

            repo_id, remote_name, dl_url, exp_size, exp_sha, exp_etag = resolved
            if spec.local_name in pinned_sha:
                exp_sha = pinned_sha[spec.local_name]
            elif remote_name in pinned_sha:
                exp_sha = pinned_sha[remote_name]

            print(f"[fetch] {repo_id}/{remote_name} -> {spec.local_name}")
            if spec.repack and not args.no_transform:
                raw_path = dst_path.with_suffix(".raw.strata")
                in_sz = download_resumable(
                    dl_url, raw_path, exp_size, exp_sha, exp_etag, args.hf_token, verify_sha=not args.skip_sha256
                )
                flags = main_repack_flags if spec.role == "main" else mtp_repack_flags
                summary = run_repack(repack_bin, raw_path, dst_path, flags, dry_run=False)
                out_sz = summary["out_bytes"] if summary else dst_path.stat().st_size
                if not args.keep_raw and raw_path.exists():
                    raw_path.unlink()
                results.append(
                    OpResult(
                        role=spec.role,
                        name=spec.local_name,
                        action="dl+repack",
                        in_bytes=in_sz,
                        out_bytes=out_sz,
                        repack_summary=summary,
                    )
                )
            else:
                dl_sz = download_resumable(
                    dl_url, dst_path, exp_size, exp_sha, exp_etag, args.hf_token, verify_sha=not args.skip_sha256
                )
                results.append(
                    OpResult(
                        role=spec.role,
                        name=spec.local_name,
                        action="downloaded",
                        in_bytes=dl_sz,
                        out_bytes=dl_sz,
                    )
                )

    print_summary_table(results, out_dir, args.dry_run)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        raise SystemExit(130)
    except Exception as exc:
        print(f"fetch_checkpoint.py: error: {exc}", file=sys.stderr)
        raise SystemExit(1)
