#!/usr/bin/env python3
"""Reproducible E2E throughput, memory, and accuracy/parity benchmark for Qwen4-35B-A3B.

Pure Python 3 stdlib (zero external runtime deps). Drives `strata-q4-lite --serve`
(and later our stripped engine) over its stdin/stdout line protocol.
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


def sample_mem(pid: int) -> dict[str, float]:
    pm = read_proc_mem_kb(pid)
    vram = read_sysfs_u64("/sys/class/drm/card1/device/mem_info_vram_used")
    gtt = read_sysfs_u64("/sys/class/drm/card1/device/mem_info_gtt_used")
    return {
        "rss_gib": pm.get("VmRSS", 0) / 1048576.0,
        "hwm_gib": pm.get("VmHWM", 0) / 1048576.0,
        "vram_gib": vram / 1073741824.0,
        "gtt_gib": gtt / 1073741824.0,
        "gpu_total_gib": (vram + gtt) / 1073741824.0,
    }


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
            elif line.startswith("READY"):
                self.ready_line = line
                break
        self.load_s = time.monotonic() - self.t_start

    def send(self, line: str) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def gen_solo(self, ids: list[int], max_new: int) -> dict[str, Any]:
        assert self.proc.stdout is not None
        ids_csv = ",".join(str(x) for x in ids)
        t0 = time.monotonic()
        self.send(f"GEN {max_new} temperature=0 {ids_csv}")
        toks: list[int] = []
        reused = 0
        pp_chunks: list[tuple[int, int, float, float]] = []
        t_first: float | None = None
        done_meta: dict[str, Any] = {}
        stat_line = ""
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
            "ids": toks,
            "mem": sample_mem(self.proc.pid),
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
            "mem": sample_mem(self.proc.pid),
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
    ap.add_argument("--spec", type=int, default=2)
    ap.add_argument("--lookup", type=int, default=0)
    ap.add_argument("--kv", default="int8")
    ap.add_argument("--chunk", type=int, default=1024)
    ap.add_argument("--max-ctx", type=int, default=20480)
    ap.add_argument("--parallel", type=int, default=1)
    ap.add_argument("--gen", type=int, default=128)
    ap.add_argument("--fixtures", default="/workspace/bench/e2e/fixtures.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--compare", default="")
    ap.add_argument("--skip-16k", action="store_true")
    ap.add_argument("--extra-arg", action="append", default=[])
    ap.add_argument("--env", action="append", default=[], help="KEY=VAL")
    args = ap.parse_args()

    fix = json.loads(Path(args.fixtures).read_text())
    dec = SimpleDecoder(Path("/workspace/refs/qwen4-35b-a3b/tokenizer.json"))
    eos_csv = ",".join(str(x) for x in fix["eos_ids"])

    cmd = [
        args.exe,
        "--model", args.model,
        "--ple-gguf", args.ple,
        "--ple-io", "direct",
        "--kv", args.kv,
        "--chunk", str(args.chunk),
        "--max-context", str(args.max_ctx),
        "--eos", eos_csv,
        "--serve",
    ]
    if args.parallel > 1:
        cmd += ["--parallel", str(args.parallel)]
    if args.mtp:
        cmd += ["--mtp", args.mtp, "--spec", str(args.spec)]
    if args.lookup > 0:
        cmd += ["--lookup", str(args.lookup)]
    cmd += args.extra_arg

    env = os.environ.copy()
    for kv in args.env:
        k, v = kv.split("=", 1)
        env[k] = v

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stderr_log = out_path.with_suffix(".stderr.log")

    print(f"Launching: {' '.join(cmd)}", flush=True)
    eng = EngineClient(cmd, env, stderr_log)
    mem_loaded = sample_mem(eng.proc.pid)
    print(f"Ready in {eng.load_s:.2f}s | {eng.ready_line} | RSS={mem_loaded['rss_gib']:.2f} GiB VRAM={mem_loaded['vram_gib']:.2f} GTT={mem_loaded['gtt_gib']:.2f}", flush=True)

    results: dict[str, Any] = {
        "cmd": cmd,
        "env_overrides": args.env,
        "load_s": eng.load_s,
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
            print(f"  parallel_2 : agg={r['agg_decode_tps']:.2f} tok/s (s0={r['slot0_made']} s1={r['slot1_made']}) GPU={r['mem']['gpu_total_gib']:.2f} GiB", flush=True)
        else:
            # Warmup (short)
            _ = eng.gen_solo(fix["prompts"]["short_math"]["ids"], 8)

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
                r = eng.gen_solo(p["ids"], max_new)
                txt = dec.decode(r["ids"])
                r["text_preview"] = txt[:300]
                exp = p.get("expect_substr", "")
                r["expect_ok"] = (exp in txt) if exp else True
                results["cases"][name] = r
                print(
                    f"  {name:14s}: pp={r['prefill_tps']:7.1f} tok/s (new={r['new_prompt_tokens']:5d}, reused={r['reused_tokens']:4d}, ttft={r['ttft_ms']:7.1f}ms) | "
                    f"dec={r['decode_tps']:5.2f} tok/s ({r['generated_tokens']:3d} tok) | ok={r['expect_ok']} | GPU={r['mem']['gpu_total_gib']:.2f} GiB",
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
