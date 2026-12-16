#!/usr/bin/env python3
"""Reproducible E2E throughput, memory, and accuracy/parity benchmark for Qwen4-35B-A3B.

Pure Python 3 stdlib (zero external runtime deps). Drives `qwen4-engine --serve`
over its stdin/stdout line protocol. For full roofline/drafting sweeps see
`bench_roofline.py`; for realistic multi-turn Harness IPC benchmarking see
`bench_harness.py`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


def _bytes_to_unicode() -> dict[str, int]:
    """Inverse of GPT-2 / Qwen byte-level BPE unicode mapping."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


class SimpleDecoder:
    def __init__(self, tok_json: Path) -> None:
        self.id2tok: dict[int, str] = {}
        self.special: set[int] = set()
        self.u2b = _bytes_to_unicode()
        if tok_json.exists():
            data = json.loads(tok_json.read_text(encoding="utf-8"))
            for k, v in data["model"]["vocab"].items():
                self.id2tok[int(v)] = k
            for a in data.get("added_tokens", []):
                self.id2tok[int(a["id"])] = a["content"]
                self.special.add(int(a["id"]))

    def decode(self, ids: list[int]) -> str:
        out = bytearray()
        parts: list[str] = []
        for tid in ids:
            s = self.id2tok.get(tid, f"<{tid}>")
            if tid in self.special:
                if out:
                    parts.append(out.decode("utf-8", errors="replace"))
                    out.clear()
                parts.append(s)
            else:
                for ch in s:
                    b = self.u2b.get(ch)
                    if b is not None:
                        out.append(b)
                    else:
                        if out:
                            parts.append(out.decode("utf-8", errors="replace"))
                            out.clear()
                        parts.append(ch)
        if out:
            parts.append(out.decode("utf-8", errors="replace"))
        return "".join(parts)


def read_sysfs_u64(path: str) -> int:
    try:
        return int(Path(path).read_text().strip())
    except OSError:
        return 0


def read_hwmon_telemetry() -> dict[str, Any]:
    """Read live Radeon 780M amdgpu hwmon temperature, power, SCLK, and GPU busy %."""
    base = Path("/sys/class/drm/card1/device")
    hwmon_dir = base / "hwmon" / "hwmon1"
    if not hwmon_dir.exists():
        cands = sorted((base / "hwmon").glob("hwmon*")) if (base / "hwmon").exists() else []
        if cands:
            hwmon_dir = cands[0]
    temp_mc = read_sysfs_u64(str(hwmon_dir / "temp1_input"))
    pwr_uw = read_sysfs_u64(str(hwmon_dir / "power1_average"))
    if pwr_uw == 0:
        pwr_uw = read_sysfs_u64(str(hwmon_dir / "power1_input"))
    freq_hz = read_sysfs_u64(str(hwmon_dir / "freq1_input"))
    busy = read_sysfs_u64(str(base / "gpu_busy_percent"))
    return {
        "temp_c": round(temp_mc / 1000.0, 1) if temp_mc else 0.0,
        "power_w": round(pwr_uw / 1_000_000.0, 2) if pwr_uw else 0.0,
        "sclk_mhz": round(freq_hz / 1_000_000.0, 1) if freq_hz else 0.0,
        "gpu_busy_pct": int(busy),
    }


def read_proc_mem_kb(pid: int) -> dict[str, int]:
    res: dict[str, int] = {}
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            for k in ("VmRSS:", "VmHWM:", "VmLck:"):
                if line.startswith(k):
                    res[k[:-1]] = int(line.split()[1])
    except OSError:
        pass
    return res


def read_smaps_rollup_kb(pid: int) -> dict[str, int]:
    """Read per-process memory breakdown from /proc/<pid>/smaps_rollup (KiB)."""
    want = (
        "Rss",
        "Pss",
        "Pss_Anon",
        "Pss_File",
        "Pss_Shmem",
        "Private_Dirty",
        "Swap",
        "SwapPss",
        "Locked",
    )
    res: dict[str, int] = {}
    try:
        for line in Path(f"/proc/{pid}/smaps_rollup").read_text().splitlines():
            if ":" not in line:
                continue
            k, rest = line.split(":", 1)
            k = k.strip()
            if k in want:
                parts = rest.split()
                if parts:
                    res[k] = int(parts[0])
    except OSError:
        pass
    return res


_DRM_SIZE_MULT = {
    "": 1,
    "b": 1,
    "kib": 1024,
    "kb": 1024,
    "mib": 1024 * 1024,
    "mb": 1024 * 1024,
    "gib": 1024 * 1024 * 1024,
    "gb": 1024 * 1024 * 1024,
}


def _parse_drm_bytes(val: str) -> int | None:
    parts = val.strip().split()
    if not parts:
        return None
    try:
        num = int(parts[0])
    except ValueError:
        return None
    unit = parts[1].lower() if len(parts) > 1 else ""
    mult = _DRM_SIZE_MULT.get(unit)
    if mult is None:
        return None
    return num * mult


def read_proc_drm_fdinfo_bytes(pid: int) -> dict[str, Any]:
    """Read per-process DRM memory from /proc/<pid>/fdinfo/*, deduplicated by drm-client-id."""
    clients: dict[str, dict[str, str]] = {}
    fdinfo_dir = Path(f"/proc/{pid}/fdinfo")
    try:
        entries = list(fdinfo_dir.iterdir())
    except OSError:
        entries = []
    for entry in entries:
        try:
            text = entry.read_text()
        except OSError:
            continue
        if "drm-client-id:" not in text:
            continue
        kv: dict[str, str] = {}
        for line in text.splitlines():
            if ":" not in line:
                continue
            k, v = line.split(":", 1)
            kv[k.strip()] = v.strip()
        cid = kv.get("drm-client-id")
        if cid and cid not in clients:
            clients[cid] = kv

    fields = (
        "drm-memory-vram",
        "drm-memory-gtt",
        "drm-resident-vram",
        "drm-resident-gtt",
        "drm-memory-cpu",
    )
    totals: dict[str, int] = {}
    for cid_kv in clients.values():
        for f in fields:
            if f in cid_kv:
                b = _parse_drm_bytes(cid_kv[f])
                if b is not None:
                    totals[f] = totals.get(f, 0) + b
    return {
        "client_ids": sorted(clients.keys()),
        "bytes": totals,
    }


def parse_mem_stats_line(line: str) -> dict[str, int]:
    """Parse engine `MEM total_mib=... used_mib=...` response line."""
    res: dict[str, int] = {}
    for tok in line.split()[1:]:
        if "=" not in tok:
            continue
        k, v = tok.split("=", 1)
        try:
            res[k] = int(v)
        except ValueError:
            pass
    return res


def sample_mem(pid: int, engine_mem_stats: dict[str, int] | None = None) -> dict[str, Any]:
    pm = read_proc_mem_kb(pid)
    vram = read_sysfs_u64("/sys/class/drm/card1/device/mem_info_vram_used")
    gtt = read_sysfs_u64("/sys/class/drm/card1/device/mem_info_gtt_used")
    smaps = read_smaps_rollup_kb(pid)
    drm = read_proc_drm_fdinfo_bytes(pid)
    drm_b: dict[str, int] = drm["bytes"]

    proc_drm: dict[str, Any] = {
        "client_ids": drm["client_ids"],
        "drm_memory_vram_mib": drm_b.get("drm-memory-vram", 0) / 1048576.0,
        "drm_memory_gtt_mib": drm_b.get("drm-memory-gtt", 0) / 1048576.0,
        "drm_resident_vram_mib": drm_b.get("drm-resident-vram", 0) / 1048576.0,
        "drm_resident_gtt_mib": drm_b.get("drm-resident-gtt", 0) / 1048576.0,
    }
    if "drm-memory-cpu" in drm_b:
        proc_drm["drm_memory_cpu_mib"] = drm_b["drm-memory-cpu"] / 1048576.0

    true_os_ram_mib = (
        smaps.get("Pss", 0) / 1024.0
        + smaps.get("SwapPss", 0) / 1024.0
        + proc_drm["drm_resident_vram_mib"]
        + proc_drm["drm_resident_gtt_mib"]
    )
    out: dict[str, Any] = {
        "rss_gib": pm.get("VmRSS", 0) / 1048576.0,
        "hwm_gib": pm.get("VmHWM", 0) / 1048576.0,
        "true_os_ram_mib": round(true_os_ram_mib, 1),
        "true_os_ram_gib": round(true_os_ram_mib / 1024.0, 3),
        "vram_gib": vram / 1073741824.0,
        "gtt_gib": gtt / 1073741824.0,
        "gpu_total_gib": (vram + gtt) / 1073741824.0,
        "hwmon": read_hwmon_telemetry(),
        "smaps_rollup": {
            "rss_mib": smaps.get("Rss", 0) / 1024.0,
            "pss_mib": smaps.get("Pss", 0) / 1024.0,
            "pss_anon_mib": smaps.get("Pss_Anon", 0) / 1024.0,
            "pss_file_mib": smaps.get("Pss_File", 0) / 1024.0,
            "pss_shmem_mib": smaps.get("Pss_Shmem", 0) / 1024.0,
            "private_dirty_mib": smaps.get("Private_Dirty", 0) / 1024.0,
            "swap_mib": smaps.get("Swap", 0) / 1024.0,
            "swap_pss_mib": smaps.get("SwapPss", 0) / 1024.0,
            "locked_mib": smaps.get("Locked", 0) / 1024.0,
        },
        "fdinfo_drm": proc_drm,
    }
    if engine_mem_stats is not None:
        out["engine_mem_stats"] = engine_mem_stats
    return out


class EngineClient:
    def __init__(self, cmd: list[str], env: dict[str, str], log_stderr: Path) -> None:
        self.stderr_f = log_stderr.open("w", encoding="utf-8")
        self.t_start = time.monotonic()
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.stderr_f,
            text=True,
            bufsize=1,
            env=env,
        )
        self.info_lines: list[str] = []
        self.load_progress_lines: list[str] = []
        self.ready_line = ""
        assert self.proc.stdout is not None
        while True:
            line = self.proc.stdout.readline()
            if not line:
                rc = self.proc.wait()
                raise RuntimeError(f"Engine exited early (rc={rc}); check {log_stderr}")
            line = line.strip()
            if line.startswith("INFO"):
                self.info_lines.append(line)
            elif line.startswith("LOAD_PROGRESS"):
                self.load_progress_lines.append(line)
            elif line.startswith("READY"):
                self.ready_line = line
                break
        self.load_s = time.monotonic() - self.t_start

    def send(self, line: str) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def query_mem_stats(self) -> dict[str, int] | None:
        assert self.proc.stdout is not None
        try:
            self.send("MEM_STATS")
        except OSError:
            return None
        while True:
            line = self.proc.stdout.readline()
            if not line:
                return None
            line = line.strip()
            if line.startswith("MEM "):
                return parse_mem_stats_line(line)
            if line.startswith("ERR "):
                return None

    def sample_mem(self) -> dict[str, Any]:
        return sample_mem(self.proc.pid, self.query_mem_stats())

    def gen_solo(
        self,
        ids: list[int],
        max_new: int,
        temp: float = 0.0,
        top_p: float | None = None,
        top_k: int | None = None,
        seed: int | None = None,
        post_temp: float | None = None,
        think_start_id: int | None = None,
        think_end_id: int | None = None,
        in_think: int | None = None,
    ) -> dict[str, Any]:
        assert self.proc.stdout is not None
        ids_csv = ",".join(str(x) for x in ids)
        opts = [f"temperature={temp}"]
        if top_p is not None:
            opts.append(f"top_p={top_p}")
        if top_k is not None:
            opts.append(f"top_k={top_k}")
        if seed is not None:
            opts.append(f"seed={seed}")
        if post_temp is not None:
            opts.append(f"post_temp={post_temp}")
        if think_start_id is not None:
            opts.append(f"think_start_id={think_start_id}")
        if think_end_id is not None:
            opts.append(f"think_end_id={think_end_id}")
        if in_think is not None:
            opts.append(f"in_think={in_think}")
        t0 = time.monotonic()
        self.send(f"GEN {max_new} {' '.join(opts)} {ids_csv}")
        toks: list[int] = []
        reused = 0
        pp_chunks: list[tuple[int, int, float, float]] = []
        t_first: float | None = None
        done_meta: dict[str, Any] = {}
        stat_line = ""
        spec_lines: list[str] = []
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("Engine EOF during GEN")
            line = line.strip()
            if line.startswith("RESUME "):
                reused = int(line.split()[1])
            elif line.startswith("PP "):
                parts = line.split()
                pp_chunks.append((int(parts[1]), int(parts[2]), float(parts[3]), float(parts[4])))
            elif line.startswith("T "):
                if t_first is None:
                    t_first = time.monotonic() - t0
                toks.append(int(line.split()[1]))
            elif line.startswith("STAT "):
                stat_line = line
            elif line.startswith(("SPEC ", "SPEC2 ", "SPEC_STATS ")):
                spec_lines.append(line)
            elif line.startswith("DONE "):
                parts = line.split()
                done_meta = {
                    "made": int(parts[1]),
                    "prompt_tokens": int(parts[2]),
                    "prompt_ms": float(parts[3]),
                    "decode_ms": float(parts[4]),
                    "reason": parts[5],
                    "reused": int(parts[8]) if len(parts) > 8 else reused,
                }
                break
            elif line.startswith("ERR "):
                raise RuntimeError(f"Engine error: {line}")
        wall_s = time.monotonic() - t0
        new_prompt = max(0, len(ids) - done_meta.get("reused", reused))
        pm = done_meta.get("prompt_ms", 0.0)
        dm = done_meta.get("decode_ms", 0.0)
        made = done_meta.get("made", len(toks))
        return {
            "prompt_tokens": len(ids),
            "reused_tokens": done_meta.get("reused", reused),
            "new_prompt_tokens": new_prompt,
            "generated_tokens": made,
            "ttft_ms": (t_first * 1000.0) if t_first is not None else pm,
            "prompt_ms": pm,
            "prefill_tps": (new_prompt / (pm / 1000.0)) if pm > 0 and new_prompt > 0 else 0.0,
            "decode_ms": dm,
            "decode_tps": ((max(0, made - 1)) / (dm / 1000.0)) if dm > 0 and made > 1 else 0.0,
            "wall_s": wall_s,
            "reason": done_meta.get("reason", ""),
            "stat": stat_line,
            "spec_lines": spec_lines,
            "ids": toks,
            "mem": self.sample_mem(),
        }

    def gen_parallel2(self, ids0: list[int], ids1: list[int], max_new: int) -> dict[str, Any]:
        assert self.proc.stdout is not None
        t0 = time.monotonic()
        self.send(f"BGEN 0 {max_new} temperature=0 {','.join(map(str, ids0))}")
        self.send(f"BGEN 1 {max_new} temperature=0 {','.join(map(str, ids1))}")
        toks: dict[int, list[int]] = {0: [], 1: []}
        done: dict[int, dict[str, Any]] = {}
        cur_adm = 0
        t_dec0: float | None = None
        while len(done) < 2:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("Engine EOF during BGEN")
            line = line.strip()
            if line.startswith("T "):
                toks[cur_adm].append(int(line.split()[1]))
            elif line.startswith("BADM "):
                parts = line.split()
                slot = int(parts[1])
                active = int(parts[2])
                if active == 0:
                    done[slot] = {"made": len(toks[slot]), "reason": "stop", "ms": 0.0}
                cur_adm = 1 - slot
                if t_dec0 is None and slot == 1:
                    t_dec0 = time.monotonic()
            elif line.startswith("BT "):
                parts = line.split()
                toks[int(parts[1])].append(int(parts[2]))
            elif line.startswith("BDONE "):
                parts = line.split()
                slot = int(parts[1])
                done[slot] = {"made": int(parts[2]), "reason": parts[3], "ms": float(parts[4])}
            elif line.startswith("ERR "):
                raise RuntimeError(f"Engine error in BGEN: {line}")
        wall_s = time.monotonic() - t0
        dec_s = (time.monotonic() - t_dec0) if t_dec0 is not None else wall_s
        tot_gen = done[0]["made"] + done[1]["made"]
        # Exclude first admission tokens from pure batched decode estimate
        batched_toks = max(0, tot_gen - 2)
        return {
            "slot0_made": done[0]["made"],
            "slot1_made": done[1]["made"],
            "slot0_ms": done[0]["ms"],
            "slot1_ms": done[1]["ms"],
            "batched_decode_s": dec_s,
            "agg_decode_tps": batched_toks / dec_s if dec_s > 0 else 0.0,
            "wall_s": wall_s,
            "slot0_ids": toks[0],
            "slot1_ids": toks[1],
            "mem": self.sample_mem(),
        }

    def close(self) -> None:
        try:
            self.send("QUIT")
        except Exception:
            pass
        try:
            self.proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self.stderr_f.close()


def read_tf_bin(path: Path) -> tuple[int, int, list[list[int]], list[list[float]], list[float]]:
    raw = path.read_bytes()
    P, K = struct.unpack_from("<ii", raw, 0)
    off = 8
    ids = [list(struct.unpack_from(f"<{K}i", raw, off + r * K * 4)) for r in range(P)]
    off += P * K * 4
    lgs = [list(struct.unpack_from(f"<{K}f", raw, off + r * K * 4)) for r in range(P)]
    off += P * K * 4
    lse = list(struct.unpack_from(f"<{P}f", raw, off))
    return P, K, ids, lgs, lse


def compare_tf_dirs(base_dir: Path, cand_dir: Path) -> dict[str, Any]:
    kls: list[float] = []
    top1_hits = 0
    total_rows = 0
    for bf in sorted(base_dir.glob("*.tf.bin")):
        cf = cand_dir / bf.name
        if not cf.exists():
            continue
        Pb, Kb, ib, lb, lseb = read_tf_bin(bf)
        Pc, Kc, ic, lc, lsec = read_tf_bin(cf)
        assert Pb == Pc
        for r in range(Pb):
            total_rows += 1
            if ib[r][0] == ic[r][0]:
                top1_hits += 1
            cmap = {tid: lg - lsec[r] for tid, lg in zip(ic[r], lc[r])}
            floor_lp = min(cmap.values()) - 2.0
            kl = 0.0
            for tid, lg in zip(ib[r], lb[r]):
                lp_b = lg - lseb[r]
                p_b = math.exp(lp_b)
                lp_c = cmap.get(tid, floor_lp)
                kl += p_b * (lp_b - lp_c)
            kls.append(max(0.0, kl))
    return {
        "rows": total_rows,
        "top1_match": top1_hits / total_rows if total_rows else 0.0,
        "mean_kl": sum(kls) / len(kls) if kls else 0.0,
        "max_kl": max(kls) if kls else 0.0,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", required=True)
    ap.add_argument("--model", default="/workspace/refs/models/qwen4-35b-a3b/Qwen4-35B-A3B-Compact-v3.strata")
    ap.add_argument("--ple", default="/workspace/refs/models/qwen4-35b-a3b/Qwen4-35B-A3B-PLE-Q4.gguf")
    ap.add_argument("--mtp", default="")
    ap.add_argument("--lookup", type=int, default=None)
    ap.add_argument("--kv", default="int8")
    ap.add_argument("--chunk", type=int, default=1024)
    ap.add_argument("--max-ctx", type=int, default=32768)
    ap.add_argument("--parallel", type=int, default=1)
    ap.add_argument("--gen", type=int, default=128)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--post-temp", type=float, default=None)
    ap.add_argument("--mtp-tree", action="store_true")
    ap.add_argument("--mtp-screen", action="store_true")
    ap.add_argument("--mtp-vocab", type=int, default=None)
    ap.add_argument("--mtp-vocab-file", default="")
    ap.add_argument("--trap-host-alloc", action="store_true")
    ap.add_argument("--fixtures", default="/workspace/bench/e2e/fixtures.json")
    ap.add_argument("--tokenizer", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--compare", default="")
    ap.add_argument("--skip-16k", action="store_true")
    ap.add_argument("--extra-arg", action="append", default=[])
    ap.add_argument("--env", action="append", default=[], help="KEY=VAL")
    args = ap.parse_args()

    fix = json.loads(Path(args.fixtures).read_text())
    if args.tokenizer:
        tok_path = Path(args.tokenizer)
    elif Path("/qwen4/tokenizer.json").exists():
        tok_path = Path("/qwen4/tokenizer.json")
    else:
        tok_path = Path("/workspace/refs/qwen4-35b-a3b/tokenizer.json")
    dec = SimpleDecoder(tok_path)
    eos_csv = ",".join(str(x) for x in fix["eos_ids"])

    cmd = [
        args.exe,
        "--model", args.model,
        "--ple-gguf", args.ple,
        "--ple-io", "direct",
        "--kv", args.kv,
        "--chunk", str(args.chunk),
        "--max-ctx", str(args.max_ctx),
        "--eos", eos_csv,
        "--serve",
    ]
    if args.parallel > 1:
        cmd += ["--parallel", str(args.parallel)]
    if args.mtp:
        cmd += ["--mtp", args.mtp]
    if args.mtp_tree:
        cmd += ["--mtp-tree"]
    if args.mtp_screen:
        cmd += ["--mtp-screen"]
    if args.mtp_vocab is not None:
        cmd += ["--mtp-vocab", str(args.mtp_vocab)]
    if args.mtp_vocab_file:
        cmd += ["--mtp-vocab-file", args.mtp_vocab_file]
    if args.lookup is not None:
        cmd += ["--lookup", str(args.lookup)]
    cmd += args.extra_arg

    env = os.environ.copy()
    if args.trap_host_alloc:
        env["Q4_TRAP_HOST_ALLOC"] = "1"
    for kv in args.env:
        k, v = kv.split("=", 1)
        env[k] = v

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stderr_log = out_path.with_suffix(".stderr.log")

    print(f"Launching: {' '.join(cmd)}", flush=True)
    eng = EngineClient(cmd, env, stderr_log)
    mem_loaded = eng.sample_mem()
    sm = mem_loaded.get("smaps_rollup", {})
    fd = mem_loaded.get("fdinfo_drm", {})
    em = mem_loaded.get("engine_mem_stats") or {}
    hw = mem_loaded.get("hwmon") or {}
    print(
        f"Ready in {eng.load_s:.2f}s ({len(eng.load_progress_lines)} LOAD_PROGRESS ticks) | {eng.ready_line} | "
        f"trueOS={mem_loaded['true_os_ram_gib']:.2f} GiB (PSS={sm.get('pss_mib', 0.0)/1024.0:.2f}G "
        f"procDRM={fd.get('drm_resident_vram_mib', 0.0):.0f}M+{fd.get('drm_resident_gtt_mib', 0.0):.0f}M) "
        f"pool={em.get('used_mib', 0)}M u=({em.get('untracked_allocs', 0)},{em.get('host_untracked_allocs', 0)}) "
        f"hwmon={hw.get('temp_c', 0):.1f}C/{hw.get('power_w', 0):.1f}W",
        flush=True,
    )

    results: dict[str, Any] = {
        "cmd": cmd,
        "env_overrides": args.env,
        "load_s": eng.load_s,
        "load_progress_count": len(eng.load_progress_lines),
        "info": eng.info_lines,
        "ready": eng.ready_line,
        "mem_after_load": mem_loaded,
        "cases": {},
    }

    try:
        if args.parallel > 1:
            p0 = fix["prompts"]["short_code"]
            p1 = fix["prompts"]["short_math"]
            r = eng.gen_parallel2(p0["ids"], p1["ids"], args.gen)
            r["slot0_text"] = dec.decode(r["slot0_ids"])[:240]
            r["slot1_text"] = dec.decode(r["slot1_ids"])[:240]
            results["cases"]["parallel_2"] = r
            print(f"  parallel_2 : agg={r['agg_decode_tps']:.2f} tok/s (s0={r['slot0_made']} s1={r['slot1_made']}) trueOS={r['mem']['true_os_ram_gib']:.2f} GiB", flush=True)
        else:
            # Warmup (short)
            _ = eng.gen_solo(fix["prompts"]["short_math"]["ids"], 8, temp=args.temp, top_p=args.top_p, top_k=args.top_k, seed=args.seed)

            plan = [
                ("short_code", args.gen),
                ("short_math", args.gen),
                ("code_edit", args.gen),
                ("prefill_1k", 32),
                ("prefill_4k", 32),
                ("cached_turn2", 64),
            ]
            if not args.skip_16k and args.max_ctx >= 17000:
                plan.append(("prefill_16k", 32))

            for name, max_new in plan:
                p = fix["prompts"][name]
                r = eng.gen_solo(
                    p["ids"],
                    max_new,
                    temp=args.temp,
                    top_p=args.top_p,
                    top_k=args.top_k,
                    seed=args.seed,
                    post_temp=args.post_temp,
                )
                txt = dec.decode(r["ids"])
                r["text_preview"] = txt[:300]
                exp = p.get("expect_substr", "")
                r["expect_ok"] = (exp in txt) if exp else True
                results["cases"][name] = r
                rhw = r["mem"].get("hwmon", {})
                print(
                    f"  {name:14s}: pp={r['prefill_tps']:7.1f} tok/s (new={r['new_prompt_tokens']:5d}, reused={r['reused_tokens']:4d}, ttft={r['ttft_ms']:7.1f}ms) | "
                    f"dec={r['decode_tps']:5.2f} tok/s ({r['generated_tokens']:3d} tok) | ok={r['expect_ok']} | "
                    f"trueOS={r['mem']['true_os_ram_gib']:.2f} GiB | {rhw.get('power_w', 0):.1f}W {rhw.get('sclk_mhz', 0):.0f}MHz",
                    flush=True,
                )
    finally:
        eng.close()

    if args.compare:
        base = json.loads(Path(args.compare).read_text())
        cmp_out: dict[str, Any] = {}
        print("\n=== Comparison vs baseline ===", flush=True)
        for name, r in results["cases"].items():
            if name not in base.get("cases", {}):
                continue
            b = base["cases"][name]
            exact = (r.get("ids") == b.get("ids"))
            pp_x = (r["prefill_tps"] / b["prefill_tps"]) if b.get("prefill_tps", 0) > 0 else 0.0
            dec_x = (r["decode_tps"] / b["decode_tps"]) if b.get("decode_tps", 0) > 0 else 0.0
            cmp_out[name] = {"greedy_exact": exact, "prefill_ratio": pp_x, "decode_ratio": dec_x}
            print(f"  {name:14s}: greedy_exact={exact} | pp={pp_x:.2f}x | dec={dec_x:.2f}x", flush=True)
        results["comparison"] = cmp_out

    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
