#!/usr/bin/env python3
"""Thermally-safe 4-burst roofline & drafting benchmark runner for qwen4-engine (Suites 1-3).

Designed to be run under `/workspace/scripts/with_gpu_lock.sh`:
  ./scripts/with_gpu_lock.sh python3 bench/e2e/bench_roofline.py --out bench/e2e/results/roofline.json

Covers:
  - Burst 1 (Suite 1): Verify windows M=1..8 at pos0=128 and pos0=4096 (linear),
    plus branching tree verify M=4,6,8 (greedy + sampled T=1.0 K=20).
  - Burst 2 (Suite 2): Cached delta prefill N=16..2048 at pos0=4096 across 29 sizes
    (8 pow2 + 21 non-pow2) using a single engine load + SLOT_FORK from one 4K slot,
    with a mid-sweep breather after N=512 and an optional --chunk 2048 spot-check.
  - Burst 3 (Suite 3a): Standalone MTP drafting microbench (--bench-draft) for
    STRATA_HALO_Q4_MTP_BITS=4 (default Q4_G64 trunk) vs =8 (Q8 trunk A/B) and optional --mtp-screen.
  - Burst 4 (Suite 3b): E2E speculative decode A/B (Plain B=1, Linear --no-mtp-tree,
    Tree --mtp-tree, and Q4 vs Q8 trunk A/B) across T=0, T=1.0 K=20, and Phase-Temp 1.0->0.3.

Strictly gates bursts on live amdgpu hwmon1 temperature (<= 58 C) and idle power (<= 8 W),
tags every result with 40W_PPT vs STAPM telemetry, and writes JSON consumable directly
by `bench/e2e/plot_roofline.py`. Pure Python 3 stdlib only.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

# Ensure sibling imports work regardless of CWD
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from bench_qwen4 import read_hwmon_telemetry, read_sysfs_u64, sample_mem, parse_mem_stats_line

# 29 cached prefill sizes: 8 pow2 + 21 non-pow2 spanning every kernel/tile/chunk boundary
PREFILL_SIZES_29 = [
    16, 17, 24, 31, 32, 33, 48, 63, 64, 65, 96, 100,
    127, 128, 129, 192, 193, 243, 256, 384, 512, 768,
    1000, 1024, 1025, 1200, 1536, 2000, 2048,
]
CHUNK2K_SPOT_SIZES = [1025, 1536, 2048]
VERIFY_WINDOWS_1_8 = [1, 2, 3, 4, 5, 6, 7, 8]
TREE_WINDOWS = [4, 6, 8]


# ---------------------------------------------------------------------------
# Thermal Gate & Background 100 ms Telemetry Sampler
# ---------------------------------------------------------------------------
class HwmonSampler:
    """Samples amdgpu hwmon1 every 100 ms during an active burst and computes steady metrics."""

    def __init__(self, interval_s: float = 0.1, warn_temp_c: float = 82.0) -> None:
        self.interval_s = interval_s
        self.warn_temp_c = warn_temp_c
        self.samples: list[dict[str, Any]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self.samples.clear()
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            self.samples.append(read_hwmon_telemetry())
            self._stop.wait(self.interval_s)

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        active = [s for s in self.samples if s.get("gpu_busy_pct", 0) >= 75]
        if len(active) > 4:
            active = active[1:-1]  # trim ramp-up / ramp-down endpoints
        pool = active if active else self.samples
        if not pool:
            return {"n_samples": 0, "regime": "unknown"}
        pwrs = [s["power_w"] for s in pool if s["power_w"] > 0]
        sclks = [s["sclk_mhz"] for s in pool if s["sclk_mhz"] > 0]
        temps = [s["temp_c"] for s in pool if s["temp_c"] > 0]
        mean_w = statistics.mean(pwrs) if pwrs else 0.0
        med_sclk = statistics.median(sclks) if sclks else 0.0
        mean_sclk = statistics.mean(sclks) if sclks else 0.0
        max_t = max(temps) if temps else 0.0
        med_t = statistics.median(temps) if temps else 0.0
        regime = "40W_PPT" if mean_w >= 34.0 else ("STAPM" if mean_w >= 20.0 else "light")
        return {
            "n_samples": len(self.samples),
            "n_active": len(active),
            "mean_power_w": round(mean_w, 2),
            "mean_sclk_mhz": round(mean_sclk, 1),
            "median_sclk_mhz": round(med_sclk, 1),
            "median_temp_c": round(med_t, 1),
            "max_temp_c": round(max_t, 1),
            "thermal_warn": bool(max_t >= self.warn_temp_c),
            "regime": regime,
        }


def wait_cooldown(
    label: str,
    max_temp_c: float = 58.0,
    max_power_w: float = 8.0,
    timeout_s: float = 90.0,
    enabled: bool = True,
) -> dict[str, Any]:
    """Wait passively until GPU cools below thresholds before starting a burst."""
    t0 = time.monotonic()
    hw = read_hwmon_telemetry()
    if not enabled or hw["temp_c"] == 0.0:
        return {"waited_s": 0.0, "start_hwmon": hw}
    while (hw["temp_c"] > max_temp_c or hw["power_w"] > max_power_w) and (time.monotonic() - t0) < timeout_s:
        print(
            f"  [cooldown {label}] temp={hw['temp_c']:.1f}C (<= {max_temp_c}C) "
            f"power={hw['power_w']:.1f}W (<= {max_power_w}W) ...",
            flush=True,
        )
        time.sleep(2.5)
        hw = read_hwmon_telemetry()
    waited = round(time.monotonic() - t0, 1)
    if waited > 0.1:
        print(
            f"  [cooldown {label}] ready after {waited:.1f}s "
            f"(temp={hw['temp_c']:.1f}C, power={hw['power_w']:.1f}W)",
            flush=True,
        )
    return {"waited_s": waited, "start_hwmon": hw}


def compute_median_iqr(vals: list[float]) -> tuple[float, float, float]:
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return 0.0, 0.0, 0.0
    med = statistics.median(s)
    mean = statistics.mean(s)
    if n < 4:
        iqr = s[-1] - s[0]
    else:
        q1 = statistics.median(s[: n // 2])
        q3 = statistics.median(s[(n + 1) // 2 :])
        iqr = q3 - q1
    return round(med, 3), round(iqr, 3), round(mean, 3)


def git_head_short() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL)
        return out.strip()
    except Exception:
        return "HEAD"


# ---------------------------------------------------------------------------
# Exact Parsers for Phase-2 CLI Bench Formats (#19 contract)
# ---------------------------------------------------------------------------
_RE_PLAIN_STEP = re.compile(r"bench:\s+plain decode step\s+([0-9.]+)\s+ms(?:\s+\(pos=(\d+)\))?")
_RE_WINDOW = re.compile(
    r"bench:\s+window\s+N=(\d+):\s+([0-9.]+)\s+ms per window over\s+(\d+)\s+windows\s+\((\d+)\s+fully accepted\)"
    r"(?:.*?\bpos=(\d+))?(?:.*?\bmode=(\w+))?(?:.*?\bmedian_ms=([0-9.]+))?(?:.*?\biqr_ms=([0-9.]+))?"
)
_RE_TREE_WINDOW = re.compile(
    r"bench:\s+tree_window\s+N=(\d+)(?:\s+shape=([^\s:]+))?:\s+([0-9.]+)\s+ms per window over\s+(\d+)\s+windows"
    r"(?:.*?\bpos=(\d+))?(?:.*?\bmode=(\w+))?(?:.*?\bmedian_ms=([0-9.]+))?(?:.*?\biqr_ms=([0-9.]+))?"
)
_RE_DRAFT = re.compile(
    r"bench:\s+draft\s+op=(\S+)\s+b=(\d+)\s+n=(\d+)\s+ms=([0-9.]+)"
    r"(?:\s+median_ms=([0-9.]+))?(?:\s+iqr_ms=([0-9.]+))?(?:\s+vocab=(\d+))?(?:\s+mode=(\S+))?"
)


def parse_window_output(text: str, default_pos: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    linear: list[dict[str, Any]] = []
    tree: list[dict[str, Any]] = []
    for line in text.splitlines():
        line = line.strip()
        m_p = _RE_PLAIN_STEP.search(line)
        if m_p:
            ms = float(m_p.group(1))
            pos = int(m_p.group(2)) if m_p.group(2) else default_pos
            linear.append({"n": 1, "ms": ms, "median_ms": ms, "iqr_ms": 0.0, "pos": pos, "mode": "greedy"})
            continue
        m_w = _RE_WINDOW.search(line)
        if m_w:
            n = int(m_w.group(1))
            mean_ms = float(m_w.group(2))
            reps = int(m_w.group(3))
            full = int(m_w.group(4))
            pos = int(m_w.group(5)) if m_w.group(5) else default_pos
            mode = m_w.group(6) or "greedy"
            med_ms = float(m_w.group(7)) if m_w.group(7) else mean_ms
            iqr_ms = float(m_w.group(8)) if m_w.group(8) else 0.0
            linear.append({
                "n": n, "ms": mean_ms, "median_ms": med_ms, "iqr_ms": iqr_ms,
                "reps": reps, "full_accepted": full, "pos": pos, "mode": mode,
            })
            continue
        m_t = _RE_TREE_WINDOW.search(line)
        if m_t:
            n = int(m_t.group(1))
            shape = m_t.group(2) or "2-arm"
            mean_ms = float(m_t.group(3))
            reps = int(m_t.group(4))
            pos = int(m_t.group(5)) if m_t.group(5) else default_pos
            mode = m_t.group(6) or "greedy"
            med_ms = float(m_t.group(7)) if m_t.group(7) else mean_ms
            iqr_ms = float(m_t.group(8)) if m_t.group(8) else 0.0
            tree.append({
                "n": n, "shape": shape, "ms": mean_ms, "median_ms": med_ms, "iqr_ms": iqr_ms,
                "reps": reps, "pos": pos, "mode": mode,
            })
    return linear, tree


def parse_draft_output(text: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in text.splitlines():
        m = _RE_DRAFT.search(line.strip())
        if not m:
            continue
        mean_ms = float(m.group(4))
        med_ms = float(m.group(5)) if m.group(5) else mean_ms
        iqr_ms = float(m.group(6)) if m.group(6) else 0.0
        rows.append({
            "op": m.group(1),
            "b": int(m.group(2)),
            "n": int(m.group(3)),
            "ms": mean_ms,
            "median_ms": med_ms,
            "iqr_ms": iqr_ms,
            "vocab": int(m.group(7)) if m.group(7) else 24576,
            "mode": m.group(8) or "adaptive",
        })
    return rows


def run_cli_cmd(cmd: list[str], env: dict[str, str], label: str) -> tuple[str, dict[str, Any]]:
    sampler = HwmonSampler()
    sampler.start()
    t0 = time.monotonic()
    proc = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    wall_s = round(time.monotonic() - t0, 2)
    tel = sampler.stop()
    tel["wall_s"] = wall_s
    if proc.returncode != 0:
        raise RuntimeError(f"[{label}] failed rc={proc.returncode}:\n{proc.stdout[-2000:]}")
    return proc.stdout, tel


# ---------------------------------------------------------------------------
# Burst 1: Suite 1 — Verify Window Sweep M=1..8 + Tree Verify M=4,6,8
# ---------------------------------------------------------------------------
def run_burst1_verify(args: argparse.Namespace, fix: dict[str, Any], base_env: dict[str, str]) -> dict[str, Any]:
    print("\n=== Burst 1: Verify Window Sweep M=1..8 (pos0=128 & 4096) + Tree Verify ===", flush=True)
    ids_short = ",".join(str(x) for x in fix["prompts"]["short_code"]["ids"])
    ids_4k = ",".join(str(x) for x in fix["harness_cases"]["cached_prefill_base_4096"]["ids"])
    win_csv = ",".join(str(x) for x in VERIFY_WINDOWS_1_8)
    tree_csv = ",".join(str(x) for x in TREE_WINDOWS)

    out: dict[str, Any] = {"telemetry": {}}

    # 1a. Short ctx (pos0=128) linear + tree greedy
    cd = wait_cooldown("burst1-short", args.cool_temp, args.cool_power, enabled=not args.no_cooldown)
    cmd = [
        args.exe, "--model", args.model, "--ple-gguf", args.ple,
        "--max-ctx", "8192", "--reps", str(args.verify_reps),
        "--bench-window", win_csv, "--bench-tree-window", tree_csv,
        "--bench-window-pos", "128", "--ids", ids_short,
    ]
    txt, tel = run_cli_cmd(cmd, base_env, "burst1_short_greedy")
    lin_s, tree_s = parse_window_output(txt, 128)
    out["verify_short"] = lin_s
    out["verify_tree_short"] = tree_s
    out["telemetry"]["short_greedy"] = {**tel, **cd}
    print(f"  short greedy: {len(lin_s)} linear, {len(tree_s)} tree ({tel['mean_power_w']}W, {tel['median_sclk_mhz']} MHz)", flush=True)

    # 1b. Short ctx sampled (T=1.0, K=20) on M=4,6,8 linear + tree
    cmd_samp = [
        args.exe, "--model", args.model, "--ple-gguf", args.ple,
        "--max-ctx", "8192", "--reps", str(args.verify_reps),
        "--bench-window", tree_csv, "--bench-tree-window", tree_csv,
        "--bench-window-pos", "128", "--temp", "1.0", "--top-k", "20", "--ids", ids_short,
    ]
    txt_sp, tel_sp = run_cli_cmd(cmd_samp, base_env, "burst1_short_sampled")
    lin_sp, tree_sp = parse_window_output(txt_sp, 128)
    out["verify_short_sampled"] = lin_sp
    out["verify_tree_short_sampled"] = tree_sp
    out["telemetry"]["short_sampled"] = tel_sp

    # 1c. 4K ctx (pos0=4096) linear + tree greedy
    cd2 = wait_cooldown("burst1-4k", args.cool_temp, args.cool_power, enabled=not args.no_cooldown)
    cmd_4k = [
        args.exe, "--model", args.model, "--ple-gguf", args.ple,
        "--max-ctx", "8192", "--reps", str(args.verify_reps),
        "--bench-window", win_csv, "--bench-tree-window", tree_csv,
        "--bench-window-pos", "4096", "--ids", ids_4k,
    ]
    txt_4k, tel_4k = run_cli_cmd(cmd_4k, base_env, "burst1_4k_greedy")
    lin_4k, tree_4k = parse_window_output(txt_4k, 4096)
    out["verify_4k"] = lin_4k
    out["verify_tree_4k"] = tree_4k
    out["telemetry"]["4k_greedy"] = {**tel_4k, **cd2}
    print(f"  4K greedy:    {len(lin_4k)} linear, {len(tree_4k)} tree ({tel_4k['mean_power_w']}W, {tel_4k['median_sclk_mhz']} MHz)", flush=True)
    return out


# ---------------------------------------------------------------------------
# Burst 2: Suite 2 — Cached Delta Prefill N=16..2048 (29 pow2 + non-pow2 sizes)
# ---------------------------------------------------------------------------
class ServeSession:
    """Minimal Harness IPC client for single-load batched sweeps."""

    def __init__(self, cmd: list[str], env: dict[str, str], stderr_path: Path) -> None:
        self.stderr_f = stderr_path.open("w", encoding="utf-8")
        self.t0 = time.monotonic()
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.stderr_f,
            text=True, bufsize=1, env=env,
        )
        assert self.proc.stdout is not None
        self.ready_line = ""
        while True:
            line = self.proc.stdout.readline()
            if not line:
                rc = self.proc.wait()
                raise RuntimeError(f"Engine exited early (rc={rc}); see {stderr_path}")
            s = line.strip()
            if s.startswith("READY"):
                self.ready_line = s
                break
        self.load_s = round(time.monotonic() - self.t0, 2)

    def send(self, line: str) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def expect_prefix(self, prefix: str) -> str:
        assert self.proc.stdout is not None
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError(f"EOF waiting for {prefix}")
            s = line.strip()
            if s.startswith("ERR "):
                raise RuntimeError(f"Engine error: {s}")
            if s.startswith(prefix):
                return s

    def prefill(self, slot: int, ids: list[int]) -> tuple[int, float, float]:
        self.send(f"PREFILL {slot} {','.join(str(x) for x in ids)}")
        line = self.expect_prefix("PREFILLED ")
        parts = line.split()
        return int(parts[2]), float(parts[3]), float(parts[4])

    def slot_fork(self, src: int, dst: int) -> None:
        self.send(f"SLOT_FORK {src} {dst}")
        self.expect_prefix("OK SLOT_FORK ")

    def slot_reset(self, slot: int) -> None:
        self.send(f"SLOT_RESET {slot}")
        self.expect_prefix("OK SLOT_RESET ")

    def mem_stats(self) -> dict[str, int]:
        self.send("MEM_STATS")
        line = self.expect_prefix("MEM ")
        return parse_mem_stats_line(line)

    def decode(
        self,
        slot: int,
        max_tokens: int,
        temp: float = 0.0,
        top_p: float = 0.95,
        top_k: int = 20,
        seed: int = 42,
        spec: int = 1,
        post_temp: float | None = None,
        think_start_id: int | None = None,
        think_end_id: int | None = None,
        in_think: int | None = None,
    ) -> dict[str, Any]:
        opts = [f"temp={temp}", f"top_p={top_p}", f"top_k={top_k}", f"seed={seed}", f"spec={spec}"]
        if post_temp is not None:
            opts.append(f"post_temp={post_temp}")
        if think_start_id is not None:
            opts.append(f"think_start_id={think_start_id}")
        if think_end_id is not None:
            opts.append(f"think_end_id={think_end_id}")
        if in_think is not None:
            opts.append(f"in_think={in_think}")
        self.send(f"DECODE {slot} {max_tokens} {' '.join(opts)}")
        assert self.proc.stdout is not None
        toks: list[int] = []
        spec_stats: dict[str, str] = {}
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("EOF during DECODE")
            s = line.strip()
            if s.startswith("ERR "):
                raise RuntimeError(f"Engine error: {s}")
            if s.startswith("T "):
                parts = s.split()
                toks.append(int(parts[2] if len(parts) >= 3 else parts[1]))
            elif s.startswith("SPEC_STATS "):
                for kv in s.split()[2:]:
                    if "=" in kv:
                        k, v = kv.split("=", 1)
                        spec_stats[k] = v
            elif s.startswith("DONE "):
                parts = s.split()
                made = int(parts[2])
                ms = float(parts[3])
                reason = parts[4] if len(parts) > 4 else ""
                tps = (made / (ms / 1000.0)) if ms > 0 and made > 0 else 0.0
                return {
                    "made": made, "decode_ms": ms, "decode_tps": round(tps, 2),
                    "finish": reason, "ids": toks, "spec_stats": spec_stats,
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


def _run_prefill_sweep_once(
    args: argparse.Namespace,
    fix: dict[str, Any],
    base_env: dict[str, str],
    sizes: list[int],
    chunk: int,
    log_path: Path,
    breather_after: int | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    base_4k = fix["harness_cases"]["cached_prefill_base_4096"]["ids"]
    delta_2k = fix["harness_cases"]["cached_prefill_delta_2048"]["ids"]
    eos_csv = ",".join(str(x) for x in fix["eos_ids"])

    cmd = [
        args.exe, "--model", args.model, "--ple-gguf", args.ple,
        "--kv", "int8", "--chunk", str(chunk), "--max-ctx", "8192",
        "--parallel", "2", "--eos", eos_csv, "--serve",
    ]
    sess = ServeSession(cmd, base_env, log_path)
    rows: list[dict[str, Any]] = []
    try:
        # Prefill 4K base ONCE into slot 0
        pos0, ms0, tps0 = sess.prefill(0, base_4k)
        print(f"  [chunk={chunk}] cached base slot 0: pos={pos0} in {ms0:.1f}ms ({tps0:.1f} tok/s)", flush=True)

        for n in sizes:
            if breather_after is not None and n > breather_after:
                breather_after = None
                if not args.no_cooldown:
                    print("  [breather] 20s thermal breather before N > 512 so 1K..2K stay in 40W PPT...", flush=True)
                    time.sleep(20.0)
            delta = delta_2k[:n]
            # 1 warmup
            sess.slot_fork(0, 1)
            sess.prefill(1, delta)
            sess.slot_reset(1)

            sampler = HwmonSampler()
            sampler.start()
            times_ms: list[float] = []
            for _ in range(args.prefill_reps):
                sess.slot_fork(0, 1)
                _, d_ms, _ = sess.prefill(1, delta)
                sess.slot_reset(1)
                times_ms.append(d_ms)
            tel = sampler.stop()
            med_ms, iqr_ms, mean_ms = compute_median_iqr(times_ms)
            tps = round(1000.0 * n / med_ms, 1) if med_ms > 0 else 0.0
            rows.append({
                "n": n,
                "is_pow2": bool(n > 0 and (n & (n - 1)) == 0),
                "chunk": chunk,
                "median_ms": med_ms,
                "iqr_ms": iqr_ms,
                "mean_ms": mean_ms,
                "tok_s": tps,
                "power_w": tel.get("mean_power_w", 0.0),
                "sclk_mhz": tel.get("median_sclk_mhz", 0.0),
                "temp_c": tel.get("max_temp_c", 0.0),
                "regime": tel.get("regime", "unknown"),
            })
            tag = "pow2" if (n & (n - 1)) == 0 else "non2"
            print(
                f"    N={n:4d} ({tag}): med={med_ms:7.1f}ms iqr={iqr_ms:5.1f}ms | "
                f"{tps:6.1f} tok/s | {tel.get('mean_power_w', 0):4.1f}W {tel.get('median_sclk_mhz', 0):4.0f}MHz",
                flush=True,
            )
        mem_end = sample_mem(sess.proc.pid, sess.mem_stats())
    finally:
        sess.close()
    return rows, {"load_s": sess.load_s, "mem": mem_end}


def run_burst2_prefill(args: argparse.Namespace, fix: dict[str, Any], base_env: dict[str, str], log_dir: Path) -> dict[str, Any]:
    print("\n=== Burst 2: Cached Delta Prefill Sweep N=16..2048 (29 pow2 + non-pow2 sizes, pos0=4096) ===", flush=True)
    cd = wait_cooldown("burst2-prefill", args.cool_temp, args.cool_power, enabled=not args.no_cooldown)
    rows_1k, meta_1k = _run_prefill_sweep_once(
        args, fix, base_env, PREFILL_SIZES_29, chunk=1024,
        log_path=log_dir / "burst2_prefill_1k.stderr.log", breather_after=512,
    )
    out: dict[str, Any] = {
        "prefill_cached": rows_1k,
        "meta_chunk1k": {**meta_1k, **cd},
        "prefill_chunk2k": [],
    }
    if not args.skip_chunk2k:
        cd2 = wait_cooldown("burst2-chunk2k", args.cool_temp, args.cool_power, enabled=not args.no_cooldown)
        rows_2k, meta_2k = _run_prefill_sweep_once(
            args, fix, base_env, CHUNK2K_SPOT_SIZES, chunk=2048,
            log_path=log_dir / "burst2_prefill_2k.stderr.log", breather_after=None,
        )
        out["prefill_chunk2k"] = rows_2k
        out["meta_chunk2k"] = {**meta_2k, **cd2}
    return out


# ---------------------------------------------------------------------------
# Burst 3: Suite 3a — General & Multi-Branch Drafting Microbench + Q4 vs Q8 A/B
# ---------------------------------------------------------------------------
def run_burst3_draft(args: argparse.Namespace, base_env: dict[str, str]) -> dict[str, Any]:
    print("\n=== Burst 3: MTP Drafting Microbench (--bench-draft, Q4 default vs Q8 trunk A/B) ===", flush=True)
    out: dict[str, Any] = {"draft_bench": {}, "telemetry": {}}

    configs = [
        ("q4_adaptive", {"STRATA_HALO_Q4_MTP_BITS": "4"}, []),
        ("q8_adaptive", {"STRATA_HALO_Q4_MTP_BITS": "8"}, []),
    ]
    if args.include_screen:
        configs.append(("q4_screen", {"STRATA_HALO_Q4_MTP_BITS": "4"}, ["--mtp-screen"]))

    for key, env_ov, extra in configs:
        cd = wait_cooldown(f"burst3-{key}", args.cool_temp, args.cool_power, enabled=not args.no_cooldown)
        env = dict(base_env)
        env.update(env_ov)
        cmd = [
            args.exe, "--model", args.model, "--ple-gguf", args.ple,
            "--mtp", args.mtp, "--max-ctx", "8192",
            "--bench-draft", "--reps", str(args.draft_reps), *extra,
        ]
        txt, tel = run_cli_cmd(cmd, env, f"burst3_{key}")
        rows = parse_draft_output(txt)
        out["draft_bench"][key] = rows
        out["telemetry"][key] = {**tel, **cd}
        print(f"  {key:12s}: {len(rows)} draft ops ({tel['mean_power_w']}W, {tel['median_sclk_mhz']} MHz)", flush=True)
    return out


# ---------------------------------------------------------------------------
# Burst 4: Suite 3b — E2E Speculative A/B (Plain, Linear MTP, Tree MTP, Q4 vs Q8 A/B)
# ---------------------------------------------------------------------------
def run_burst4_e2e_ab(args: argparse.Namespace, fix: dict[str, Any], base_env: dict[str, str], log_dir: Path) -> dict[str, Any]:
    print("\n=== Burst 4: E2E Speculative A/B (Plain vs Linear vs --mtp-tree & Q4 default vs Q8) ===", flush=True)
    eos_csv = ",".join(str(x) for x in fix["eos_ids"])
    sp = fix["special_ids"]
    prompts_std = [
        ("short_code", fix["prompts"]["short_code"]["ids"]),
        ("short_math", fix["prompts"]["short_math"]["ids"]),
        ("code_edit", fix["prompts"]["code_edit"]["ids"]),
    ]
    agent_p = fix["harness_cases"]["agent_think_tool_t1"]

    arms: list[tuple[str, list[str], dict[str, str], list[tuple[str, dict[str, Any]]]]] = [
        ("plain_b1", [], {}, [("greedy", {"temp": 0.0, "spec": 0})]),
        (
            "linear_q4",
            ["--mtp", args.mtp, "--no-mtp-tree"],
            {"STRATA_HALO_Q4_MTP_BITS": "4", "STRATA_HARNESS_TELEMETRY": "1"},
            [
                ("t0", {"temp": 0.0, "spec": 1}),
                ("t1_k20", {"temp": 1.0, "top_p": 0.95, "top_k": 20, "spec": 1}),
                ("phase_1_03", {
                    "temp": 1.0, "post_temp": 0.3, "top_p": 0.95, "top_k": 20, "spec": 1,
                    "think_start_id": sp["think_start"], "think_end_id": sp["think_end"], "in_think": 1,
                }),
            ],
        ),
        (
            "tree_q4",
            ["--mtp", args.mtp, "--mtp-tree"],
            {"STRATA_HALO_Q4_MTP_BITS": "4", "STRATA_HARNESS_TELEMETRY": "1"},
            [
                ("t0", {"temp": 0.0, "spec": 1}),
                ("t1_k20", {"temp": 1.0, "top_p": 0.95, "top_k": 20, "spec": 1}),
                ("phase_1_03", {
                    "temp": 1.0, "post_temp": 0.3, "top_p": 0.95, "top_k": 20, "spec": 1,
                    "think_start_id": sp["think_start"], "think_end_id": sp["think_end"], "in_think": 1,
                }),
            ],
        ),
        (
            "linear_q8_ab",
            ["--mtp", args.mtp, "--no-mtp-tree"],
            {"STRATA_HALO_Q4_MTP_BITS": "8", "STRATA_HARNESS_TELEMETRY": "1"},
            [
                ("t0", {"temp": 0.0, "spec": 1}),
                ("t1_k20", {"temp": 1.0, "top_p": 0.95, "top_k": 20, "spec": 1}),
            ],
        ),
    ]

    ab_results: dict[str, Any] = {}
    for arm_name, extra_cli, env_ov, modes in arms:
        cd = wait_cooldown(f"burst4-{arm_name}", args.cool_temp, args.cool_power, enabled=not args.no_cooldown)
        env = dict(base_env)
        env.update(env_ov)
        cmd = [
            args.exe, "--model", args.model, "--ple-gguf", args.ple,
            "--max-ctx", "8192", "--eos", eos_csv, "--serve", *extra_cli,
        ]
        sess = ServeSession(cmd, env, log_dir / f"burst4_{arm_name}.stderr.log")
        arm_out: dict[str, Any] = {"load_s": sess.load_s, "cooldown": cd, "modes": {}}
        try:
            for mode_name, dec_kw in modes:
                sampler = HwmonSampler()
                sampler.start()
                cases_res: dict[str, Any] = {}
                target_prompts = [("agent_think_tool", agent_p["ids"])] if mode_name == "phase_1_03" else prompts_std
                for pname, pids in target_prompts:
                    sess.slot_reset(0)
                    sess.prefill(0, pids)
                    r = sess.decode(0, args.e2e_gen, **dec_kw)
                    cases_res[pname] = {k: v for k, v in r.items() if k != "ids"}
                tel = sampler.stop()
                tps_vals = [c["decode_tps"] for c in cases_res.values() if c["decode_tps"] > 0]
                non_edit = [c["decode_tps"] for k, c in cases_res.items() if k != "code_edit" and c["decode_tps"] > 0]
                gm_all = round(math.exp(sum(math.log(v) for v in tps_vals) / len(tps_vals)), 2) if tps_vals else 0.0
                gm_non_edit = round(math.exp(sum(math.log(v) for v in non_edit) / len(non_edit)), 2) if non_edit else 0.0
                arm_out["modes"][mode_name] = {
                    "cases": cases_res,
                    "geomean_all": gm_all,
                    "geomean_non_edit": gm_non_edit,
                    "telemetry": tel,
                }
                print(
                    f"  {arm_name:12s} {mode_name:10s}: gm_non_edit={gm_non_edit:5.2f} gm_all={gm_all:5.2f} tok/s "
                    f"| {tel.get('mean_power_w', 0):4.1f}W ({tel.get('regime', '?')})",
                    flush=True,
                )
            arm_out["mem"] = sample_mem(sess.proc.pid, sess.mem_stats())
        finally:
            sess.close()
        ab_results[arm_name] = arm_out

    # Build clean e2e_decode summary bars for plot_roofline.py
    e2e_bars: list[dict[str, Any]] = []
    plain_tps = ab_results.get("plain_b1", {}).get("modes", {}).get("greedy", {}).get("geomean_non_edit", 0.0)
    if plain_tps > 0:
        e2e_bars.append({"label": "Plain B=1", "tok_s": plain_tps, "color": "#0969da", "note": f"{plain_tps:.1f} tok/s (1.00x)"})
    for arm, mode, lbl, col in [
        ("linear_q4", "t1_k20", "Linear MTP T=1.0", "#8250df"),
        ("tree_q4", "t1_k20", "Tree MTP T=1.0", "#a371f7"),
        ("linear_q4", "phase_1_03", "Phase 1.0->0.3", "#0e7490"),
        ("linear_q4", "t0", "Linear MTP T=0", "#6f42c1"),
        ("linear_q8_ab", "t1_k20", "Q8 Trunk T=1.0", "#1a7f37"),
    ]:
        v = ab_results.get(arm, {}).get("modes", {}).get(mode, {}).get("geomean_non_edit", 0.0)
        if v > 0:
            x = (v / plain_tps) if plain_tps > 0 else 1.0
            e2e_bars.append({"label": lbl, "tok_s": v, "color": col, "note": f"{v:.1f} tok/s ({x:.2f}x)"})
    ce_tps = ab_results.get("linear_q4", {}).get("modes", {}).get("t0", {}).get("cases", {}).get("code_edit", {}).get("decode_tps", 0.0)
    if ce_tps > 0:
        e2e_bars.append({"label": "code_edit lookup", "tok_s": ce_tps, "color": "#d97706", "note": f"{ce_tps:.1f} tok/s (SAM)"})

    return {"e2e_ab": ab_results, "e2e_decode": e2e_bars}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Thermally-safe 4-burst roofline & drafting benchmark runner (Suites 1-3)")
    ap.add_argument("--exe", default="/workspace/build/engine/qwen4-engine")
    ap.add_argument("--model", default="/workspace/refs/models/qwen4-35b-a3b/Qwen4-35B-A3B-Compact-v3.strata")
    ap.add_argument("--ple", default="/workspace/refs/models/qwen4-35b-a3b/Qwen4-35B-A3B-PLE-Q4.gguf")
    ap.add_argument("--mtp", default="/workspace/refs/models/qwen4-35b-a3b/Qwen4-35B-A3B-MTP.strata")
    ap.add_argument("--fixtures", default=str(_THIS_DIR / "fixtures.json"))
    ap.add_argument("--out", required=True, help="Output JSON path (directly consumable by plot_roofline.py)")
    ap.add_argument("--bursts", default="1,2,3,4", help="Comma-separated burst numbers to run (1..4)")
    ap.add_argument("--verify-reps", type=int, default=6)
    ap.add_argument("--prefill-reps", type=int, default=3)
    ap.add_argument("--draft-reps", type=int, default=10)
    ap.add_argument("--e2e-gen", type=int, default=128)
    ap.add_argument("--skip-chunk2k", action="store_true")
    ap.add_argument("--include-screen", action="store_true")
    ap.add_argument("--cool-temp", type=float, default=58.0, help="Cooldown target temp1_input (C)")
    ap.add_argument("--cool-power", type=float, default=8.0, help="Cooldown target idle power (W)")
    ap.add_argument("--no-cooldown", action="store_true")
    ap.add_argument("--trap-host-alloc", action="store_true", default=True)
    args = ap.parse_args(argv)

    fix = json.loads(Path(args.fixtures).read_text(encoding="utf-8"))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    log_dir = out_path.parent / (out_path.stem + "_logs")
    log_dir.mkdir(parents=True, exist_ok=True)

    bursts = {int(b.strip()) for b in args.bursts.split(",") if b.strip()}
    base_env = os.environ.copy()
    if args.trap_host_alloc:
        base_env["Q4_TRAP_HOST_ALLOC"] = "1"

    # Read live host memory topology for hardware_usage.svg
    vram_gib = round(read_sysfs_u64("/sys/class/drm/card1/device/mem_info_vram_total") / (1024**3), 2) or 2.00
    gtt_gib = round(read_sysfs_u64("/sys/class/drm/card1/device/mem_info_gtt_total") / (1024**3), 2) or 20.00
    os_gib = 29.02
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                os_gib = round(int(line.split()[1]) / (1024.0 * 1024.0), 2)
                break
    except OSError:
        pass

    result: dict[str, Any] = {
        "meta": {
            "commit": git_head_short(),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "chunk_size": 1024,
            "bursts": sorted(bursts),
            "exe": args.exe,
            "draft_footer": "Default: adaptive 24K S8_K vocab (0 MiB head copy), STRATA_HALO_Q4_MTP_BITS=4 (Q4_G64)",
        },
        "hardware": {
            "physical_gib": 32.0,
            "os_memtotal_gib": os_gib,
            "bios_vram_gib": vram_gib,
            "gtt_cap_gib": gtt_gib,
        },
    }

    if 1 in bursts:
        b1 = run_burst1_verify(args, fix, base_env)
        result.update(b1)
    if 2 in bursts:
        b2 = run_burst2_prefill(args, fix, base_env, log_dir)
        result.update(b2)
    if 3 in bursts:
        b3 = run_burst3_draft(args, base_env)
        result["draft_bench"] = b3["draft_bench"]
        result["draft_telemetry"] = b3["telemetry"]
    if 4 in bursts:
        b4 = run_burst4_e2e_ab(args, fix, base_env, log_dir)
        result.update(b4)

    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\nSaved roofline benchmark JSON to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
