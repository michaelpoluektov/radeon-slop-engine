#!/usr/bin/env python3
"""E2E GPU roundtrip test for Track 3 Harness IPC, paged KV arena, CoW fork, and GDN/KV snapshots."""
from __future__ import annotations

import argparse, json, shutil, subprocess, tempfile
from pathlib import Path


class HarnessClient:
    def __init__(self, cmd: list[str], stderr_path: Path) -> None:
        self.stderr_f = stderr_path.open("w", encoding="utf-8")
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.stderr_f, text=True, bufsize=1
        )
        assert self.proc.stdout is not None
        for ln in self.proc.stdout:
            if ln.startswith("READY"):
                return
        raise RuntimeError(f"engine exited early rc={self.proc.wait()}; see {stderr_path}")

    def cmd(self, line: str) -> str:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(line + "\n"); self.proc.stdin.flush()
        for ln in self.proc.stdout:
            ln = ln.strip()
            if ln.startswith("ERR "):
                raise RuntimeError(f"engine error on '{line}': {ln}")
            if ln.startswith(("OK ", "MEM ", "VISION ", "PREFILLED ", "STATS ")):
                return ln
        raise RuntimeError(f"engine EOF waiting for: {line}")

    def decode(self, slot: int, max_new: int, extra: str = "temp=0") -> tuple[list[int], str]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(f"DECODE {slot} {max_new} {extra}\n"); self.proc.stdin.flush()
        toks: list[int] = []
        for ln in self.proc.stdout:
            ln = ln.strip()
            if ln.startswith("T "):
                p = ln.split(); assert int(p[1]) == slot; toks.append(int(p[2]))
            elif ln.startswith("DONE "):
                return toks, ln
            elif ln.startswith("ERR "):
                raise RuntimeError(f"engine error during DECODE: {ln}")
        raise RuntimeError("engine EOF during DECODE")

    def close(self) -> None:
        try:
            assert self.proc.stdin is not None
            self.proc.stdin.write("QUIT\n"); self.proc.stdin.flush()
            self.proc.wait(timeout=15)
        except Exception:
            self.proc.kill(); self.proc.wait()
        self.stderr_f.close()


def kv_map(line: str) -> dict[str, str]:
    return dict(tok.split("=", 1) for tok in line.split()[1:] if "=" in tok)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default="build/engine/qwen4-engine")
    ap.add_argument("--model", default="/workspace/refs/models/qwen4-35b-a3b/Qwen4-35B-A3B-Compact-v3-g11opt.strata")
    ap.add_argument("--ple", default="/workspace/refs/models/qwen4-35b-a3b/Qwen4-35B-A3B-PLE-Q4.gguf")
    ap.add_argument("--fixtures", default="/workspace/bench/e2e/fixtures.json")
    ap.add_argument("--snap-dir", default="")
    args = ap.parse_args()

    fix = json.loads(Path(args.fixtures).read_text())
    # 235 tokens w/ assistant prompt footer: 235%4==3 (non-empty ix_tail) & 235+32=267>256 (5 pages).
    prompt_ids = fix["prompts"]["prefill_1k"]["ids"][:166] + fix["prompts"]["short_code"]["ids"][3:]
    eos_csv = ",".join(str(x) for x in fix["eos_ids"])

    base_tmp = Path(args.snap_dir) if args.snap_dir else Path(args.exe).resolve().parent
    tmp_dir = Path(tempfile.mkdtemp(prefix="harness_rt_", dir=str(base_tmp)))
    gdn_path, kv_path, stderr_log = tmp_dir / "s0.gdn", tmp_dir / "s0.kv", tmp_dir / "engine.stderr.log"
    cmd = [
        args.exe, "--model", args.model, "--ple-gguf", args.ple, "--serve", "--parallel", "2",
        "--kv", "int8", "--ple-io", "direct", "--max-ctx", "4096", "--eos", eos_csv,
    ]
    eng = HarnessClient(cmd, stderr_log)
    try:
        vis = eng.cmd("VISION_STATUS")
        assert vis == "VISION loaded=0 bytes=0", vis
        m0 = eng.cmd("MEM_STATS")
        assert kv_map(m0)["kv_used_pages"] == "0", m0
        print(f"[init] {vis} | {m0}", flush=True)

        pf = eng.cmd(f"PREFILL 0 {','.join(map(str, prompt_ids))}")
        assert int(pf.split()[2]) == len(prompt_ids), pf

        gs = eng.cmd(f"GDN_SAVE 0 {gdn_path}").split()
        ks = eng.cmd(f"KV_SAVE 0 {kv_path}").split()
        assert Path(f"{gdn_path}.tok").exists(), "expected companion .tok suffix snapshot next to .gdn"
        gdn_b, gdn_s_ms = int(gs[3]), float(gs[4])
        kv_pw, kv_tot, kv_b, kv_s_ms = int(ks[3]), int(ks[4]), int(ks[5]), float(ks[6])
        print(f"[save] GDN {gdn_b/1e6:.2f} MB in {gdn_s_ms:.2f} ms ({gdn_b/1e3/gdn_s_ms:.1f} MB/s) | "
              f"KV {kv_pw}/{kv_tot}p {kv_b/1e6:.2f} MB in {kv_s_ms:.2f} ms ({kv_b/1e3/kv_s_ms:.1f} MB/s)", flush=True)

        toks_a, done_a = eng.decode(0, 32, "temp=0")
        assert len(toks_a) == 32, f"got {len(toks_a)} ({done_a})"

        ks_inc = eng.cmd(f"KV_SAVE 0 {kv_path} from_page=3").split()
        inc_pw, inc_tot, inc_b, inc_ms = int(ks_inc[3]), int(ks_inc[4]), int(ks_inc[5]), float(ks_inc[6])
        assert 0 < inc_pw < inc_tot, ks_inc
        print(f"[inc]  KV_SAVE from_page=3: {inc_pw}/{inc_tot} pages ({inc_b/1e6:.2f} MB in {inc_ms:.2f} ms)", flush=True)

        assert eng.cmd("SLOT_RESET 0") == "OK SLOT_RESET 0"
        m_rst = eng.cmd("MEM_STATS")
        assert kv_map(m_rst)["kv_used_pages"] == "0", m_rst
        print(f"[rst]  {m_rst}", flush=True)

        kl = eng.cmd(f"KV_LOAD 0 {kv_path}").split()
        gl = eng.cmd(f"GDN_LOAD 0 {gdn_path}").split()
        assert int(gl[3]) == len(prompt_ids), gl
        kv_fb, kv_l_ms, gdn_l_ms = kv_path.stat().st_size, float(kl[5]), float(gl[4])
        print(f"[load] KV {kl[3]}p {kv_fb/1e6:.2f} MB in {kv_l_ms:.2f} ms ({kv_fb/1e3/kv_l_ms:.1f} MB/s) | "
              f"GDN {gdn_b/1e6:.2f} MB in {gdn_l_ms:.2f} ms ({gdn_b/1e3/gdn_l_ms:.1f} MB/s)", flush=True)

        toks_b, _ = eng.decode(0, 32, "temp=0")
        assert toks_a == toks_b, f"MISMATCH:\nA={toks_a}\nB={toks_b}"
        print("[ok]   KV_LOAD + GDN_LOAD roundtrip 100% BIT-IDENTICAL (32/32)", flush=True)

        shared = int(eng.cmd("SLOT_FORK 0 1").split()[4])
        assert shared > 0
        fork_a, _ = eng.decode(0, 16, "temp=0")
        assert eng.cmd("SLOT_RESET 0") == "OK SLOT_RESET 0"
        assert int(kv_map(eng.cmd("MEM_STATS"))["kv_used_pages"]) == shared
        fork_b, _ = eng.decode(1, 16, "temp=0")
        assert fork_a == fork_b, f"FORK MISMATCH:\n0={fork_a}\n1={fork_b}"
        assert int(eng.cmd("SLOT_TRUNCATE 1 128").split()[4]) > 0
        assert eng.cmd("SLOT_RESET 1") == "OK SLOT_RESET 1"
        assert kv_map(eng.cmd("MEM_STATS"))["kv_used_pages"] == "0"
        print("[ok]   SLOT_FORK CoW + SLOT_RESET refcount + SLOT_TRUNCATE 100% BIT-IDENTICAL (16/16)", flush=True)

        eng.cmd(f"GDN_LOAD 0 {gdn_path}"); eng.cmd(f"KV_LOAD 0 {kv_path}")
        toks_rev, _ = eng.decode(0, 8, "temp=0")
        assert toks_rev == toks_a[:8], f"REV MISMATCH:\nrev={toks_rev}\nA8 ={toks_a[:8]}"
        seed_resp = eng.cmd("SUFFIX_SEED 0 1,2,3,4")
        assert seed_resp == "OK SUFFIX_SEED 0 4", seed_resp
        st = kv_map(eng.cmd("STATS"))
        assert st["phase"] == "idle", st
        assert float(st["mean_decode_tps"]) > 0.0 and float(st["mean_prefill_tps"]) > 0.0, st
        print(f"[tps]  mean_decode={st['mean_decode_tps']} mean_prefill={st['mean_prefill_tps']} last_decode={st['last_decode_tps']}", flush=True)
        assert eng.cmd("SLOT_RESET 0") == "OK SLOT_RESET 0"
        print("[ok]   Reverse load order (GDN_LOAD -> KV_LOAD) 100% BIT-IDENTICAL (8/8)", flush=True)
        print("harness_roundtrip_test: PASS", flush=True)
        return 0
    finally:
        eng.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
