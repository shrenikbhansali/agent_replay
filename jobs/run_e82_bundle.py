#!/usr/bin/env python3
"""Packed GPU bundle runner for E8.2 LiveCodeBench solver-upgrade experiments (DEV or confirmatory)."""
import subprocess
import sys
from pathlib import Path

# Usage: python3 jobs/run_e82_bundle.py <reader> <seed> <anchor> <incumbent> <replacement> <eval_split> [run_tag] [allow_sealed]
reader = sys.argv[1]
seed = int(sys.argv[2])
anchor = sys.argv[3]
incumbent = sys.argv[4]
replacement = sys.argv[5]
eval_split = sys.argv[6]
run_tag = sys.argv[7] if len(sys.argv) > 7 else "in_domain"
allow_sealed = (sys.argv[8] == "1") if len(sys.argv) > 8 else False

arms = ["first", "last", "equal", "logged", "redraw"]
if seed == 131701:
    arms = ["base"] + arms

for arm in arms:
    run_dir = Path("runs/oral/e82_lcb_upgrade") / f"lcb_{run_tag}_{reader}_{arm}_s{seed}__{eval_split}"
    if (run_dir / "complete.json").exists() and (run_dir / "scores.json").exists():
        print(f"=== E8.2 BUNDLE SKIP {reader} {eval_split} s={seed} arm={arm} (complete.json exists) ===", flush=True)
        continue
    cmd = [
        sys.executable,
        "src/exp1317_e82_lcb_upgrade.py",
        "train-eval",
        "--reader", reader,
        "--arm", arm,
        "--seed", str(seed),
        "--anchor", anchor,
        "--incumbent", incumbent,
        "--replacement", replacement,
        "--eval-split", eval_split,
        "--run-tag", run_tag,
    ]
    if allow_sealed:
        cmd.append("--allow-sealed-confirmatory")
    print(f"=== E8.2 BUNDLE {reader} {eval_split} s={seed} arm={arm} ===", flush=True)
    subprocess.run(cmd, check=True)
print(f"=== E8.2 BUNDLE DONE {reader} {eval_split} s={seed} ===", flush=True)
