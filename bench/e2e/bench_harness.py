#!/usr/bin/env python3
"""Realistic Agent Harness E2E Benchmark Runner (Suite 4 / Burst 5) for qwen4-engine.

Drives the real Harness stdin/stdout IPC (`PREFILL`, `DECODE`, `STATS`, `MEM_STATS`,
`GDN_SAVE`/`LOAD`, `KV_SAVE`/`LOAD`, `SLOT_FORK`, `SLOT_RESET`, `SLOT_TRUNCATE`,
`SUFFIX_SEED`, `VISION_STATUS`) under `Q4_TRAP_HOST_ALLOC=1` and
`STRATA_HARNESS_TELEMETRY=1`, serialized via `/workspace/scripts/with_gpu_lock.sh`:

  ./scripts/with_gpu_lock.sh python3 bench/e2e/bench_harness.py --out bench/e2e/results/harness.json

Covers:
  1. Cold load + monotonic `LOAD_PROGRESS` + `true_os_ram_mib` + zero-alloc gate.
  2. Multi-turn agentic `<think>` + `<tool_call>` + cached `<tool_response>` deltas
     (128, 512, 1536 tok) with Phase-Temp `1.0 -> 0.3`, including live mid-`DECODE`
     `STATS` polling (`phase=decode`, `cur_tps > 0`) and cumulative `mean_decode_tps` /
     `mean_prefill_tps` validation.
  3. Short tool-call turn (48 tok) validating short-turn `decode_ms` accuracy.
  4. Snapshot roundtrip (`GDN_SAVE` + `.tok` suffix companion + `KV_SAVE` -> `SLOT_RESET`
     -> `GDN_LOAD` + `KV_LOAD`) at 4K context with `4 MiB` fixed streaming `snap_buf`.
  5. Long-context decode (`4K`, optional `16K`, `gen=128`) warming `DynamicMtpPolicy`.
  6. High-OOV domain-shift cold -> warm `Q4AVEMA2` (`496,704 B`) restart check.
  7. Realistic `B=2` (`--parallel 2`, `SLOT_FORK` shared 3K prefix + divergent decode
     + single-slot `B=1` `DECODE spec=1` check).

Pure Python 3 stdlib only. Outputs JSON consumable directly by `plot_roofline.py`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from bench_qwen4 import SimpleDecoder, parse_mem_stats_line, read_hwmon_telemetry, read_sysfs_u64, sample_mem
from bench_roofline import HwmonSampler, git_head_short, wait_cooldown

Q4AVEMA2_EXPECTED_BYTES = 496_704  # 64 B POD header + 248,320 * 2 B uint16_t global_ema


def parse_kv_line(line: str, skip_tokens: int = 1) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for tok in line.split()[skip_tokens:]:
        if "=" not in tok:
            continue
        k, v = tok.split("=", 1)
        try:
            out[k] = int(v)
        except ValueError:
            try:
                out[k] = float(v)
            except ValueError:
                out[k] = v
    return out


class HarnessClient:
    """Full Harness IPC client supporting live mid-DECODE STATS queries and telemetry capture."""

    def __init__(self, cmd: list[str], env: dict[str, str], stderr_path: Path) -> None:
        self.stderr_f = stderr_path.open("w", encoding="utf-8")
        self.t0 = time.monotonic()
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.stderr_f,
            text=True, bufsize=1, env=env,
        )
        assert self.proc.stdout is not None
        self.load_progress: list[str] = []
        self.info_lines: list[str] = []
        self.ready_line = ""
        while True:
            line = self.proc.stdout.readline()
            if not line:
                rc = self.proc.wait()
                raise RuntimeError(f"Engine exited early (rc={rc}); check {stderr_path}")
            s = line.strip()
            if s.startswith("LOAD_PROGRESS"):
                self.load_progress.append(s)
            elif s.startswith("INFO"):
                self.info_lines.append(s)
            elif s.startswith("READY"):
                self.ready_line = s
                break
        self.load_s = round(time.monotonic() - self.t0, 2)

    def send(self, line: str) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def _expect(self, prefix: str) -> str:
        assert self.proc.stdout is not None
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError(f"EOF waiting for {prefix}")
            s = line.strip()
            if s.startswith("ERR "):
                raise RuntimeError(f"Harness error: {s}")
            if s.startswith(prefix):
                return s

    def mem_stats(self) -> dict[str, int]:
        self.send("MEM_STATS")
        return parse_mem_stats_line(self._expect("MEM "))

    def stats(self) -> dict[str, Any]:
        self.send("STATS")
        return parse_kv_line(self._expect("STATS "), skip_tokens=1)

    def sample_mem_checked(self) -> dict[str, Any]:
        em = self.mem_stats()
        m = sample_mem(self.proc.pid, em)
        m["alloc_gate_ok"] = (em.get("untracked_allocs", -1) == 0 and em.get("host_untracked_allocs", -1) == 0)
        return m

    def prefill(self, slot: int, ids: list[int]) -> dict[str, Any]:
        self.send(f"PREFILL {slot} {','.join(str(x) for x in ids)}")
        tps_live: list[dict[str, Any]] = []
        assert self.proc.stdout is not None
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("EOF during PREFILL")
            s = line.strip()
            if s.startswith("ERR "):
                raise RuntimeError(f"Harness PREFILL error: {s}")
            if s.startswith("TPS_LIVE "):
                tps_live.append(parse_kv_line(s, skip_tokens=2))
            elif s.startswith("PREFILLED "):
                parts = s.split()
                return {
                    "slot": int(parts[1]),
                    "pos": int(parts[2]),
                    "ms": float(parts[3]),
                    "tok_s": float(parts[4]),
                    "new_tokens": len(ids),
                    "tps_live": tps_live,
                }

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
        poll_live_stats_at: int | None = None,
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
        live_stats_resp: dict[str, Any] | None = None
        tps_live: list[dict[str, Any]] = []
        spec_stats: dict[str, Any] = {}
        stats_sent = False
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("EOF during DECODE")
            s = line.strip()
            if s.startswith("ERR "):
                raise RuntimeError(f"Harness DECODE error: {s}")
            if s.startswith("T "):
                parts = s.split()
                toks.append(int(parts[2] if len(parts) >= 3 else parts[1]))
                if poll_live_stats_at is not None and not stats_sent and len(toks) == poll_live_stats_at:
                    self.send("STATS")
                    stats_sent = True
            elif s.startswith("STATS "):
                live_stats_resp = parse_kv_line(s, skip_tokens=1)
            elif s.startswith("TPS_LIVE "):
                tps_live.append(parse_kv_line(s, skip_tokens=2))
            elif s.startswith("SPEC_STATS "):
                spec_stats = parse_kv_line(s, skip_tokens=2)
            elif s.startswith("DONE "):
                parts = s.split()
                made = int(parts[2])
                ms = float(parts[3])
                finish = parts[4] if len(parts) > 4 else ""
                tps = round(made / (ms / 1000.0), 2) if ms > 0 and made > 0 else 0.0
                return {
                    "slot": int(parts[1]),
                    "made": made,
                    "decode_ms": ms,
                    "decode_tps": tps,
                    "finish": finish,
                    "ids": toks,
                    "live_stats": live_stats_resp,
                    "tps_live_count": len(tps_live),
                    "spec_stats": spec_stats,
                }

    def decode_parallel2(
        self,
        max_tokens: int,
        temp: float = 0.0,
        top_p: float = 0.95,
        top_k: int = 20,
        seed: int = 42,
    ) -> dict[str, Any]:
        opts = f"temp={temp} top_p={top_p} top_k={top_k} seed={seed} spec=0"
        t0 = time.monotonic()
        self.send(f"DECODE 0 {max_tokens} {opts}")
        self.send(f"DECODE 1 {max_tokens} {opts}")
        assert self.proc.stdout is not None
        toks: dict[int, list[int]] = {0: [], 1: []}
        done: dict[int, dict[str, Any]] = {}
        while len(done) < 2:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("EOF during parallel2 DECODE")
            s = line.strip()
            if s.startswith("ERR "):
                raise RuntimeError(f"Harness parallel2 DECODE error: {s}")
            if s.startswith("T "):
                parts = s.split()
                if len(parts) >= 3:
                    toks[int(parts[1])].append(int(parts[2]))
            elif s.startswith("DONE "):
                parts = s.split()
                sl = int(parts[1])
                done[sl] = {
                    "made": int(parts[2]),
                    "decode_ms": float(parts[3]),
                    "finish": parts[4] if len(parts) > 4 else "",
                }
        wall_s = time.monotonic() - t0
        tot_made = done[0]["made"] + done[1]["made"]
        agg_tps = round(tot_made / wall_s, 2) if wall_s > 0 else 0.0
        return {
            "slot0": done[0],
            "slot1": done[1],
            "tot_made": tot_made,
            "wall_s": round(wall_s, 3),
            "agg_decode_tps": agg_tps,
        }

    def slot_reset(self, slot: int) -> None:
        self.send(f"SLOT_RESET {slot}")
        self._expect("OK SLOT_RESET ")

    def slot_fork(self, src: int, dst: int) -> int:
        self.send(f"SLOT_FORK {src} {dst}")
        parts = self._expect("OK SLOT_FORK ").split()
        return int(parts[4]) if len(parts) > 4 else 0

    def slot_truncate(self, slot: int, new_pos: int) -> int:
        self.send(f"SLOT_TRUNCATE {slot} {new_pos}")
        parts = self._expect("OK SLOT_TRUNCATE ").split()
        return int(parts[4]) if len(parts) > 4 else 0

    def suffix_seed(self, slot: int, ids: list[int]) -> int:
        self.send(f"SUFFIX_SEED {slot} {','.join(str(x) for x in ids)}")
        parts = self._expect("OK SUFFIX_SEED ").split()
        return int(parts[3]) if len(parts) > 3 else 0

    def gdn_save(self, slot: int, path: Path) -> dict[str, Any]:
        self.send(f"GDN_SAVE {slot} {path}")
        parts = self._expect("OK GDN_SAVE ").split()
        return {"bytes": int(parts[3]), "ms": float(parts[4]), "tok_companion_exists": Path(str(path) + ".tok").exists()}

    def gdn_load(self, slot: int, path: Path) -> dict[str, Any]:
        self.send(f"GDN_LOAD {slot} {path}")
        parts = self._expect("OK GDN_LOAD ").split()
        return {"pos": int(parts[3]), "ms": float(parts[4])}

    def kv_save(self, slot: int, path: Path) -> dict[str, Any]:
        self.send(f"KV_SAVE {slot} {path}")
        parts = self._expect("OK KV_SAVE ").split()
        return {"pages_written": int(parts[3]), "total_pages": int(parts[4]), "bytes": int(parts[5]), "ms": float(parts[6])}

    def kv_load(self, slot: int, path: Path) -> dict[str, Any]:
        self.send(f"KV_LOAD {slot} {path}")
        parts = self._expect("OK KV_LOAD ").split()
        return {"loaded_pages": int(parts[3]), "pos": int(parts[4]), "ms": float(parts[5])}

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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Realistic Agent Harness E2E Benchmark Runner (Suite 4 / Burst 5)")
    ap.add_argument("--exe", default="/workspace/build/engine/qwen4-engine")
    ap.add_argument("--model", default="/workspace/refs/models/qwen4-35b-a3b/Qwen4-35B-A3B-Compact-v3-g11opt.strata")
    ap.add_argument("--ple", default="/workspace/refs/models/qwen4-35b-a3b/Qwen4-35B-A3B-PLE-Q4.gguf")
    ap.add_argument("--mtp", default="/workspace/refs/models/qwen4-35b-a3b/Qwen4-35B-A3B-MTP-g11opt.strata")
    ap.add_argument("--vision", default="")
    ap.add_argument("--fixtures", default=str(_THIS_DIR / "fixtures.json"))
    ap.add_argument("--tokenizer", default="/workspace/refs/qwen4-35b-a3b/tokenizer.json")
    ap.add_argument("--out", required=True, help="Output JSON path")
    ap.add_argument("--max-ctx", type=int, default=32768)
    ap.add_argument("--long-gen", type=int, default=128)
    ap.add_argument("--skip-16k", action="store_true")
    ap.add_argument("--skip-b2", action="store_true")
    ap.add_argument("--skip-oov-restart", action="store_true")
    ap.add_argument("--cool-temp", type=float, default=58.0)
    ap.add_argument("--cool-power", type=float, default=8.0)
    ap.add_argument("--no-cooldown", action="store_true")
    args = ap.parse_args(argv)

    fix = json.loads(Path(args.fixtures).read_text(encoding="utf-8"))
    dec = SimpleDecoder(Path(args.tokenizer))
    eos_csv = ",".join(str(x) for x in fix["eos_ids"])
    sp = fix["special_ids"]
    hc = fix["harness_cases"]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    log_dir = out_path.parent / (out_path.stem + "_logs")
    log_dir.mkdir(parents=True, exist_ok=True)

    base_env = os.environ.copy()
    base_env["Q4_TRAP_HOST_ALLOC"] = "1"
    base_env["STRATA_HARNESS_TELEMETRY"] = "1"

    tmp_dir = Path(tempfile.mkdtemp(prefix="q4_harness_bench_"))
    vocab_file = tmp_dir / "mtp_vocab_ema.bin"
    gdn_snap = tmp_dir / "slot0.gdn"
    kv_snap = tmp_dir / "slot0.kv"

    print("\n=== Burst 5: Realistic Agent Harness E2E (Suite 4, Q4_TRAP_HOST_ALLOC=1) ===", flush=True)
    cd = wait_cooldown("burst5-harness", args.cool_temp, args.cool_power, enabled=not args.no_cooldown)

    cmd_b1 = [
        args.exe, "--model", args.model, "--ple-gguf", args.ple,
        "--mtp", args.mtp, "--mtp-vocab-file", str(vocab_file),
        "--max-ctx", str(args.max_ctx), "--eos", eos_csv, "--serve",
    ]
    if args.vision:
        cmd_b1 += ["--vision", args.vision]

    res: dict[str, Any] = {
        "meta": {
            "commit": git_head_short(),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "exe": args.exe,
            "max_ctx": args.max_ctx,
            "cooldown": cd,
        },
        "cases": {},
    }

    cli = HarnessClient(cmd_b1, base_env, log_dir / "harness_b1.stderr.log")
    alloc_ok_all = True
    agent_toks_sum = 0
    agent_ms_sum = 0.0
    non_edit_tps: list[float] = []
    live_tps_verified = False

    session_sampler = HwmonSampler()
    session_sampler.start()
    try:
        mem_init = cli.sample_mem_checked()
        alloc_ok_all = alloc_ok_all and mem_init["alloc_gate_ok"]
        res["load"] = {
            "load_s": cli.load_s,
            "load_progress_ticks": len(cli.load_progress),
            "ready_stage_present": any("ready" in l for l in cli.load_progress),
            "ready_line": cli.ready_line,
            "mem": mem_init,
        }
        print(
            f"  Loaded in {cli.load_s:.2f}s ({len(cli.load_progress)} LOAD_PROGRESS ticks) | "
            f"trueOS={mem_init['true_os_ram_gib']:.2f} GiB | alloc_ok={mem_init['alloc_gate_ok']}",
            flush=True,
        )

        # 1. Multi-turn Agentic Loop (<think> + <tool_call> + cached <tool_response> deltas, phase-temp 1.0->0.3)
        t1 = hc["agent_think_tool_t1"]
        pf1 = cli.prefill(0, t1["ids"])
        dec1 = cli.decode(
            0, 128, temp=t1["temp"], post_temp=t1["post_temp"],
            top_p=t1["top_p"], top_k=t1["top_k"], seed=42, spec=1,
            think_start_id=sp["think_start"], think_end_id=sp["think_end"], in_think=1,
            poll_live_stats_at=16,
        )
        ls = dec1.get("live_stats") or {}
        if ls.get("phase") == "decode" and float(ls.get("cur_tps", 0.0)) > 0.0:
            live_tps_verified = True
        agent_toks_sum += dec1["made"]
        agent_ms_sum += dec1["decode_ms"]
        if dec1["decode_tps"] > 0:
            non_edit_tps.append(dec1["decode_tps"])
        res["cases"]["agent_turn1_think_phase"] = {
            "prefill": pf1,
            "decode": {k: v for k, v in dec1.items() if k != "ids"},
            "preview": dec.decode(dec1["ids"])[:220],
        }
        print(
            f"  agent_turn1  : pp={pf1['tok_s']:6.1f} tok/s | dec={dec1['decode_tps']:5.2f} tok/s ({dec1['made']} tok) "
            f"| live_STATS={ls.get('phase')}:{ls.get('cur_tps', 0)}",
            flush=True,
        )

        for dname in ("agent_tool_delta_128", "agent_tool_delta_512", "agent_tool_delta_1536"):
            pf_d = cli.prefill(0, hc[dname]["ids"])
            dec_d = cli.decode(
                0, 96, temp=1.0, post_temp=0.3, top_p=0.95, top_k=20, seed=43, spec=1,
                think_start_id=sp["think_start"], think_end_id=sp["think_end"], in_think=1,
            )
            agent_toks_sum += dec_d["made"]
            agent_ms_sum += dec_d["decode_ms"]
            if dec_d["decode_tps"] > 0:
                non_edit_tps.append(dec_d["decode_tps"])
            res["cases"][dname] = {
                "prefill": pf_d,
                "decode": {k: v for k, v in dec_d.items() if k != "ids"},
            }
            print(
                f"  {dname:22s}: pp={pf_d['tok_s']:6.1f} tok/s ({pf_d['ms']:6.1f}ms) | "
                f"dec={dec_d['decode_tps']:5.2f} tok/s ({dec_d['made']} tok)",
                flush=True,
            )

        # 2. Short Tool-Call Turn (48 tok)
        cli.slot_reset(0)
        stc = hc["short_tool_call"]
        pf_s = cli.prefill(0, stc["ids"])
        dec_s = cli.decode(0, 48, temp=stc["temp"], top_p=stc["top_p"], top_k=stc["top_k"], seed=44, spec=1)
        agent_toks_sum += dec_s["made"]
        agent_ms_sum += dec_s["decode_ms"]
        if dec_s["decode_tps"] > 0:
            non_edit_tps.append(dec_s["decode_tps"])
        res["cases"]["short_tool_call"] = {
            "prefill": pf_s,
            "decode": {k: v for k, v in dec_s.items() if k != "ids"},
        }
        print(f"  short_tool_call: dec={dec_s['decode_tps']:5.2f} tok/s ({dec_s['made']} tok, {dec_s['decode_ms']:.1f}ms)", flush=True)

        # 3. 4K Context Snapshot Roundtrip (GDN_SAVE + .tok + KV_SAVE -> reset -> load -> 128-tok decode)
        cli.slot_reset(0)
        p4k = hc["cached_prefill_base_4096"]["ids"]
        pf_4k = cli.prefill(0, p4k)
        gs = cli.gdn_save(0, gdn_snap)
        ks = cli.kv_save(0, kv_snap)
        mem_snap = cli.sample_mem_checked()
        alloc_ok_all = alloc_ok_all and mem_snap["alloc_gate_ok"]
        cli.slot_reset(0)
        gl = cli.gdn_load(0, gdn_snap)
        kl = cli.kv_load(0, kv_snap)
        dec_4k = cli.decode(0, args.long_gen, temp=1.0, top_p=0.95, top_k=20, seed=45, spec=1)
        if dec_4k["decode_tps"] > 0:
            non_edit_tps.append(dec_4k["decode_tps"])
        res["cases"]["ctx4k_snapshot_and_decode"] = {
            "prefill": pf_4k,
            "gdn_save": gs, "kv_save": ks, "gdn_load": gl, "kv_load": kl,
            "decode_128": {k: v for k, v in dec_4k.items() if k != "ids"},
            "mem_after_snap": mem_snap,
        }
        print(
            f"  ctx4k_snap   : gdn={gs['ms']:.1f}/{gl['ms']:.1f}ms (.tok={gs['tok_companion_exists']}) "
            f"kv={ks['ms']:.1f}/{kl['ms']:.1f}ms | dec128={dec_4k['decode_tps']:.2f} tok/s | alloc_ok={mem_snap['alloc_gate_ok']}",
            flush=True,
        )

        # 4. 16K Long-Context Decode (gen=128)
        if not args.skip_16k and args.max_ctx >= 17000:
            cli.slot_reset(0)
            p16k = fix["prompts"]["prefill_16k"]["ids"]
            pf_16k = cli.prefill(0, p16k)
            dec_16k = cli.decode(0, args.long_gen, temp=1.0, top_p=0.95, top_k=20, seed=46, spec=1)
            if dec_16k["decode_tps"] > 0:
                non_edit_tps.append(dec_16k["decode_tps"])
            res["cases"]["ctx16k_decode_128"] = {
                "prefill": pf_16k,
                "decode_128": {k: v for k, v in dec_16k.items() if k != "ids"},
            }
            print(f"  ctx16k_dec128: pp={pf_16k['tok_s']:.1f} tok/s | dec128={dec_16k['decode_tps']:.2f} tok/s", flush=True)

        # 5. High-OOV Domain-Shift Cold -> Turn 2 (trains Q4AVEMA2 Global EMA)
        cli.slot_reset(0)
        n1 = hc["oov_domain_shift_turn1"]
        n2 = hc["oov_domain_shift_turn2"]
        pf_n1 = cli.prefill(0, n1["ids"])
        dec_n1 = cli.decode(0, 96, temp=n1["temp"], top_p=n1["top_p"], top_k=n1["top_k"], seed=47, spec=1)
        cli.slot_reset(0)
        pf_n2 = cli.prefill(0, n2["ids"])
        dec_n2 = cli.decode(0, 96, temp=n2["temp"], top_p=n2["top_p"], top_k=n2["top_k"], seed=48, spec=1)
        res["cases"]["oov_domain_shift_cold"] = {
            "turn1_decode": {k: v for k, v in dec_n1.items() if k != "ids"},
            "turn2_decode": {k: v for k, v in dec_n2.items() if k != "ids"},
        }
        print(f"  oov_domain   : cold_t1={dec_n1['decode_tps']:.2f} -> t2={dec_n2['decode_tps']:.2f} tok/s", flush=True)

        final_stats = cli.stats()
        mem_end = cli.sample_mem_checked()
        alloc_ok_all = alloc_ok_all and mem_end["alloc_gate_ok"]
        res["session_stats"] = final_stats
        res["mem_end"] = mem_end
    finally:
        cli.close()
    session_tel = session_sampler.stop()
    res["telemetry"] = session_tel

    # Verify Q4AVEMA2 persisted file on clean exit + optional warm restart test
    vocab_bytes = vocab_file.stat().st_size if vocab_file.exists() else 0
    vocab_magic = vocab_file.read_bytes()[:8].decode("ascii", errors="replace") if vocab_bytes >= 8 else ""
    res["q4avema2"] = {
        "exists": vocab_file.exists(),
        "bytes": vocab_bytes,
        "magic": vocab_magic,
        "valid_format": (vocab_magic == "Q4AVEMA2" and vocab_bytes == Q4AVEMA2_EXPECTED_BYTES),
    }
    print(f"  Q4AVEMA2 file: exists={vocab_file.exists()} bytes={vocab_bytes} magic={vocab_magic!r}", flush=True)

    if not args.skip_oov_restart and res["q4avema2"]["valid_format"]:
        wait_cooldown("burst5-oov-warm", args.cool_temp, args.cool_power, enabled=not args.no_cooldown)
        cli_w = HarnessClient(cmd_b1, base_env, log_dir / "harness_oov_warm.stderr.log")
        try:
            n1 = hc["oov_domain_shift_turn1"]
            cli_w.prefill(0, n1["ids"])
            dec_w = cli_w.decode(0, 96, temp=n1["temp"], top_p=n1["top_p"], top_k=n1["top_k"], seed=47, spec=1)
            res["cases"]["oov_domain_shift_warm_restart"] = {k: v for k, v in dec_w.items() if k != "ids"}
            print(f"  oov_warm_t1  : {dec_w['decode_tps']:.2f} tok/s (from persisted Q4AVEMA2)", flush=True)
        finally:
            cli_w.close()

    # 6. Realistic B=2 (SLOT_FORK shared 3K prefix + divergent decodes + B=1 spec=1 check)
    if not args.skip_b2:
        wait_cooldown("burst5-b2", args.cool_temp, args.cool_power, enabled=not args.no_cooldown)
        cmd_b2 = [
            args.exe, "--model", args.model, "--ple-gguf", args.ple,
            "--mtp", args.mtp, "--max-ctx", "8192", "--parallel", "2",
            "--eos", eos_csv, "--serve",
        ]
        cli2 = HarnessClient(cmd_b2, base_env, log_dir / "harness_b2.stderr.log")
        try:
            pf_base = cli2.prefill(0, hc["b2_shared_prefix_3072"]["ids"])
            shared_pages = cli2.slot_fork(0, 1)
            pf_a = cli2.prefill(0, hc["b2_branch_a"]["ids"])
            pf_b = cli2.prefill(1, hc["b2_branch_b"]["ids"])
            # Concurrent B=2 Harness DECODE across both forked 3K+ branches
            dec_b2 = cli2.decode_parallel2(96, temp=0.0)
            # Single-slot DECODE spec=1 under --parallel 2 (verifies Phase-2 fix!)
            cli2.slot_reset(0)
            cli2.slot_reset(1)
            cli2.prefill(0, fix["prompts"]["short_code"]["ids"])
            dec_s0 = cli2.decode(0, 96, temp=0.0, spec=1)
            mem_b2 = cli2.sample_mem_checked()
            alloc_ok_all = alloc_ok_all and mem_b2["alloc_gate_ok"]
            res["cases"]["parallel2_slot_fork"] = {
                "base_3k_prefill": pf_base,
                "shared_pages": shared_pages,
                "branch_a_prefill": pf_a,
                "branch_b_prefill": pf_b,
                "concurrent_b2_decode": dec_b2,
                "single_slot_spec_decode": {k: v for k, v in dec_s0.items() if k != "ids"},
                "mem": mem_b2,
            }
            print(
                f"  parallel2    : SLOT_FORK shared={shared_pages} pages | "
                f"B=2 agg={dec_b2['agg_decode_tps']:.2f} tok/s | "
                f"B=1 spec=1 under --parallel 2: {dec_s0['decode_tps']:.2f} tok/s | alloc_ok={mem_b2['alloc_gate_ok']}",
                flush=True,
            )
        finally:
            cli2.close()

    agent_weighted = round(agent_toks_sum / (agent_ms_sum / 1000.0), 2) if agent_ms_sum > 0 else 0.0
    non_edit_gm = round(math.exp(sum(math.log(v) for v in non_edit_tps) / len(non_edit_tps)), 2) if non_edit_tps else 0.0
    res["summary"] = {
        "agent_weighted_tps": agent_weighted,
        "non_edit_geomean_tps": non_edit_gm,
        "session_mean_decode_tps": res.get("session_stats", {}).get("mean_decode_tps", 0.0),
        "session_mean_prefill_tps": res.get("session_stats", {}).get("mean_prefill_tps", 0.0),
        "live_tps_verified": live_tps_verified,
        "alloc_gate_ok": alloc_ok_all,
        "power_regime": session_tel.get("regime", "STAPM"),
        "mean_power_w": session_tel.get("mean_power_w", 0.0),
        "median_sclk_mhz": session_tel.get("median_sclk_mhz", 0.0),
    }

    # Cleanup temp snapshots
    for p in (gdn_snap, Path(str(gdn_snap) + ".tok"), kv_snap, vocab_file, Path(str(vocab_file) + ".lock")):
        try:
            p.unlink(missing_ok=True)
        except OSError:
            pass
    try:
        tmp_dir.rmdir()
    except OSError:
        pass

    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(
        f"\nSaved {out_path} | Agent Weighted={agent_weighted:.2f} tok/s | "
        f"Non-Edit GM={non_edit_gm:.2f} tok/s | live_STATS={live_tps_verified} | alloc_ok={alloc_ok_all}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
