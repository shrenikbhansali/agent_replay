#!/usr/bin/env python3
"""One-shot confirmatory sealed_test evaluator for E9.1v2 TabMWP Lockbox (Track A in-domain & Track B OOD BIRD transfer)."""
import subprocess
import sys
from pathlib import Path

# Usage:
#   Track A: python3 jobs/run_tabmwp_sealed_bundle.py track_a <reader> <seed:131901..3>
#   Track B: python3 jobs/run_tabmwp_sealed_bundle.py track_b <reader> <seed_idx:1..3>
track = sys.argv[1]
reader = sys.argv[2]
arg3 = int(sys.argv[3])
root = Path("runs/oral/e91_tabmwp_v2")

if track == "track_a":
    seed = arg3
    if len(sys.argv) >= 5 and sys.argv[4]:
        arms = [a.strip() for a in sys.argv[4].split(",") if a.strip()]
    else:
        arms = (["base"] if seed == 131901 else []) + [
            "logged_real", "m1_redraw_real", "logged_mix_real", "m2_redraw_mix_real", "m4b_veraux_tag_real",
            "logged_cap", "m1_redraw_cap", "logged_mix_cap", "m2_redraw_mix_cap", "m4b_veraux_tag_cap",
            "first_stress", "last_stress",
        ]
    for arm in arms:
        rdir = root / f"tabmwp_v2_phi14_gr8_{reader}_{arm}_s{seed}__sealed_test"
        if (rdir / "complete.json").exists() and (rdir / "scores.json").exists():
            print(f"=== TRACK_A SKIP {reader} s={seed} arm={arm} ===", flush=True)
            continue
        cmd = [
            sys.executable, "src/exp1319_e91_tabmwp_v2.py", "train-eval",
            "--model", reader, "--arm", arm, "--seed", str(seed),
            "--s1", "phi14", "--s2", "gr8", "--split", "sealed_test", "--run-tag", "v2",
            "--allow-sealed-confirmatory",
        ]
        print(f"=== TRACK_A EVAL {reader} s={seed} arm={arm} ===", flush=True)
        subprocess.run(cmd, check=True)
elif track == "track_b":
    # Simultaneous OOD transfer: frozen BIRD SQL K=2 readers (s132001..3) on unused TabMWP solver pair ms24 + gemma412!
    s_idx = arg3  # 1, 2, or 3
    bird_seed = 132000 + s_idx
    tab_seed = 131900 + s_idx
    jobs = []
    if s_idx == 1:
        jobs.append(("base", ""))
    for bird_arm, tab_arm in (("first", "first_stress"), ("last", "last_stress"), ("equal", "equal_stress")):
        adp = f"runs/oral/e81_bird_sameslot/k2_ms24_{reader}_{bird_arm}_s{bird_seed}/adapter"
        jobs.append((tab_arm, adp))
    for tab_arm, adp in jobs:
        rdir = root / f"tabmwp_ood_bird_ms24_gemma412_{reader}_{tab_arm}_s{tab_seed}__sealed_test"
        if (rdir / "complete.json").exists() and (rdir / "scores.json").exists():
            print(f"=== TRACK_B SKIP {reader} s={tab_seed} arm={tab_arm} ===", flush=True)
            continue
        cmd = [
            sys.executable, "src/exp1319_e91_tabmwp_v2.py", "train-eval",
            "--model", reader, "--arm", tab_arm, "--seed", str(tab_seed),
            "--s1", "ms24", "--s2", "gemma412", "--split", "sealed_test", "--run-tag", "ood_bird",
            "--allow-sealed-confirmatory",
        ]
        if adp:
            cmd += ["--frozen-adapter", adp]
        print(f"=== TRACK_B OOD EVAL {reader} s={tab_seed} arm={tab_arm} adp={adp or 'NONE'} ===", flush=True)
        subprocess.run(cmd, check=True)
else:
    raise SystemExit(f"Unknown track: {track}")
print(f"=== TABMWP SEALED BUNDLE DONE {track} {reader} {arg3} ===", flush=True)
