#!/usr/bin/env python3
"""One-shot confirmatory sealed_target evaluator for E8.2 LiveCodeBench (Track A frozen LCB & Track B OOD BIRD SQL)."""
import subprocess
import sys
from pathlib import Path

# Usage:
#   Track A: python3 jobs/run_e82_sealed_bundle.py track_a <reader> <seed:131701..3> [arms_csv]
#   Track B: python3 jobs/run_e82_sealed_bundle.py track_b <reader> <seed_idx:1..3> [arms_csv]
track = sys.argv[1]
reader = sys.argv[2]
arg3 = int(sys.argv[3])
arms_override = [a.strip() for a in sys.argv[4].split(",") if a.strip()] if len(sys.argv) >= 5 and sys.argv[4] else None

root = Path("runs/oral/e82_lcb_upgrade")
anchor, incumbent, replacement = "phi14", "o37", "o332"

if track == "track_a":
    seed = arg3
    arms = arms_override if arms_override else ((["base"] if seed == 131701 else []) + ["first", "last", "equal", "logged", "redraw"])
    for arm in arms:
        rdir = root / f"lcb_in_domain_{reader}_{arm}_s{seed}__sealed_target"
        if (rdir / "complete.json").exists() and (rdir / "scores.json").exists():
            print(f"=== E8.2 SEALED TRACK_A SKIP {reader} s={seed} arm={arm} ===", flush=True)
            continue
        cmd = [
            sys.executable, "src/exp1317_e82_lcb_upgrade.py", "train-eval",
            "--reader", reader, "--arm", arm, "--seed", str(seed),
            "--anchor", anchor, "--incumbent", incumbent, "--replacement", replacement,
            "--eval-split", "sealed_target", "--run-tag", "in_domain",
            "--allow-sealed-confirmatory",
        ]
        print(f"=== E8.2 SEALED TRACK_A EVAL {reader} s={seed} arm={arm} ===", flush=True)
        subprocess.run(cmd, check=True)
elif track == "track_b":
    s_idx = arg3
    bird_seed = 132000 + s_idx
    lcb_seed = 131700 + s_idx
    default_arms = (["base"] if s_idx == 1 else []) + ["first", "last", "equal"]
    arms = arms_override if arms_override else default_arms
    for arm in arms:
        rdir = root / f"lcb_ood_bird_{reader}_{arm}_s{lcb_seed}__sealed_target"
        if (rdir / "complete.json").exists() and (rdir / "scores.json").exists():
            print(f"=== E8.2 SEALED TRACK_B SKIP {reader} s={lcb_seed} arm={arm} ===", flush=True)
            continue
        cmd = [
            sys.executable, "src/exp1317_e82_lcb_upgrade.py", "train-eval",
            "--reader", reader, "--arm", arm, "--seed", str(lcb_seed),
            "--anchor", anchor, "--incumbent", incumbent, "--replacement", replacement,
            "--eval-split", "sealed_target", "--run-tag", "ood_bird",
            "--allow-sealed-confirmatory",
        ]
        if arm != "base":
            adp = f"runs/oral/e81_bird_sameslot/k2_ms24_{reader}_{arm}_s{bird_seed}/adapter"
            cmd += ["--frozen-adapter", adp]
        print(f"=== E8.2 SEALED TRACK_B OOD EVAL {reader} s={lcb_seed} arm={arm} ===", flush=True)
        subprocess.run(cmd, check=True)
else:
    raise SystemExit(f"Unknown track: {track}")
print(f"=== E8.2 SEALED BUNDLE DONE {track} {reader} {arg3} ===", flush=True)
