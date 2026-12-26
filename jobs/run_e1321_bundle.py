#!/usr/bin/env python3
"""Packed GPU bundle runner for Priority 4 (Counterbalanced Pos x Src + Continual-Learning Rule Reversal)."""
import subprocess
import sys
from pathlib import Path

# Usage: python3 jobs/run_e1321_bundle.py <mode:pos_src|cl> <reader> <seed> [bank_tag]
mode = sys.argv[1]
reader = sys.argv[2]
seed = int(sys.argv[3])
bank_tag = sys.argv[4] if len(sys.argv) > 4 else "ms24"
root = Path("runs/oral/e1321_p4_bounds")

if mode == "pos_src":
    for gm in (0, 1):
        for arm in ("pos_only", "src_only", "aligned", "opposed"):
            rdir = root / f"ps_{reader}_{arm}_gm{gm}_s{seed}"
            if (rdir / "complete.json").exists() and (rdir / "scores.json").exists():
                print(f"=== P4 POS_SRC SKIP {reader} s={seed} gm={gm} arm={arm} ===", flush=True)
                continue
            cmd = [
                sys.executable,
                "src/exp1321_e24d_counterbalanced_and_cl.py",
                "pos-src",
                "--reader", reader,
                "--arm", arm,
                "--gen-map", str(gm),
                "--seed", str(seed),
                "--bank-tag", bank_tag,
            ]
            print(f"=== P4 POS_SRC BUNDLE {reader} s={seed} gm={gm} arm={arm} ===", flush=True)
            subprocess.run(cmd, check=True)
elif mode == "cl":
    for stream in ("mixed", "pure_tie"):
        for branch in ("no_switch_first", "switch_to_last", "switch_to_redraw"):
            rdir = root / f"cl_{reader}_{stream}_{branch}_s{seed}"
            if (rdir / "complete.json").exists() and (rdir / "scores.json").exists():
                print(f"=== P4 CL SKIP {reader} s={seed} {stream}/{branch} ===", flush=True)
                continue
            cmd = [
                sys.executable,
                "src/exp1321_e24d_counterbalanced_and_cl.py",
                "cl-stream",
                "--reader", reader,
                "--stream", stream,
                "--branch", branch,
                "--seed", str(seed),
                "--bank-tag", bank_tag,
            ]
            print(f"=== P4 CL BUNDLE {reader} s={seed} {stream}/{branch} ===", flush=True)
            subprocess.run(cmd, check=True)
else:
    raise SystemExit(f"Unknown mode: {mode}")

print(f"=== P4 BUNDLE DONE {mode} {reader} s={seed} ===", flush=True)
