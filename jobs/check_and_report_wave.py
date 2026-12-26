#!/usr/bin/env python3
"""Batch Stage-2 CPU check + report for any v3 oral wave."""
import subprocess
import sys
from pathlib import Path

wave = sys.argv[1]

if wave == "e16":
    script = "src/exp1318_e16_genselect_perm.py"
    rdir = Path("runs/oral/e16_genselect_perm")
    rep_args = ["report", "--readers", "o37,qwen3", "--seeds", "131801,131802,131803"]
elif wave == "e91_dev":
    script = "src/exp1319_e91_tabmwp_v2.py"
    rdir = Path("runs/oral/e91_tabmwp_v2")
    rep_args = ["report", "--split", "dev", "--s1", "phi14", "--s2", "gr8", "--run-tag", "v2", "--seeds", "131901,131902,131903"]
elif wave == "e91_sealed_a":
    script = "src/exp1319_e91_tabmwp_v2.py"
    rdir = Path("runs/oral/e91_tabmwp_v2")
    rep_args = ["report", "--split", "sealed_test", "--s1", "phi14", "--s2", "gr8", "--run-tag", "v2", "--seeds", "131901,131902,131903", "--allow-sealed-confirmatory"]
elif wave == "e91_sealed_b":
    script = "src/exp1319_e91_tabmwp_v2.py"
    rdir = Path("runs/oral/e91_tabmwp_v2")
    rep_args = ["report", "--split", "sealed_test", "--s1", "ms24", "--s2", "gemma412", "--run-tag", "ood_bird", "--seeds", "131901,131902,131903", "--allow-sealed-confirmatory"]
elif wave == "e81_ms24":
    script = "src/exp1320_e81_bird_sameslot.py"
    rdir = Path("runs/oral/e81_bird_sameslot")
    rep_args = ["report", "--upg-solver", "ms24", "--seeds", "132001,132002,132003"]
elif wave == "e82_dev":
    script = "src/exp1317_e82_lcb_upgrade.py"
    rdir = Path("runs/oral/e82_lcb_upgrade")
    rep_args = ["report", "--eval-split", "dev", "--anchor", "phi14", "--incumbent", "o37", "--replacement", "o332", "--readers", "o37,qwen3", "--seeds", "131701,131702,131703", "--run-tag", "in_domain"]
elif wave == "e15":
    script = "src/exp1316_e15_zephyr_h4_dpo.py"
    rdir = Path("runs/oral/e15_zephyr_h4_dpo")
    rep_args = ["report"]
elif wave == "p4":
    script = "src/exp1321_e24d_counterbalanced_and_cl.py"
    rdir = Path("runs/oral/e1321_p4_bounds")
    rep_args = ["report", "--seeds", "132101,132102,132103"]
else:
    raise SystemExit(f"Unknown wave: {wave}")

runs = sorted(p.name for p in rdir.iterdir() if p.is_dir() and (p / "complete.json").exists() and (p / "scores.json").exists())
extra_chk = ["--allow-sealed-confirmatory"] if "sealed" in wave else []
if wave == "e91_sealed_a":
    runs = [r for r in runs if r.startswith("tabmwp_v2_phi14_gr8_") and r.endswith("__sealed_test")]
elif wave == "e91_sealed_b":
    runs = [r for r in runs if r.startswith("tabmwp_ood_bird_ms24_gemma412_") and r.endswith("__sealed_test")]
print(f"=== WAVE {wave}: checking {len(runs)} completed runs ===", flush=True)
for rid in runs:
    if (rdir / rid / "checked.json").exists():
        continue
    cmd = [sys.executable, script, "check", "--run-id", rid] + extra_chk
    subprocess.run(cmd, check=True)
print(f"=== WAVE {wave}: running report ===", flush=True)
subprocess.run([sys.executable, script] + rep_args, check=True)
print(f"=== WAVE {wave}: DONE ===", flush=True)
