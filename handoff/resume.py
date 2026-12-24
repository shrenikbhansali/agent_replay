"""Read live receipts and plan a small, explicitly chosen batch. Never submit or retry."""
import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "jobs"))
import checkin1 as launcher

def read(path):
    return json.loads(path.read_bytes())

def lines(path):
    return [json.loads(s) for s in path.read_bytes().splitlines()]

def inventory():
    directory = ROOT / "logs/checkin1"
    if not (directory / "bx437/receipts.jsonl").exists():
        sys.exit("Resume in the ICE workspace with original private receipts, not a public clone.")
    occupied, table = set(), []
    # Pending local plans also reserve an intent. Never silently queue the same row twice.
    manifests = {p.stem: p for p in Path("jobs").glob("*.json") if re.fullmatch("bx[0-9]+", p.stem)}
    submitted = {p.parent.name: p for p in directory.glob("*/receipts.jsonl")}
    live = launcher.live()
    active = {z[0]: z[2] for z in live}
    for tag, path in submitted.items():
        with path.open() as f:
            header = json.loads(next(f))
        occupied.update(tuple(r[3]) for r in header["manifest"])
        if re.fullmatch("bx[0-9]+", tag) and int(tag[2:]) >= 169 and tag not in manifests:
            sys.exit(f"Recover missing manifest for {tag} before proceeding")
    for tag in sorted(manifests, key=lambda x: int(x[2:])):
        rows = read(manifests[tag])
        occupied.update(tuple(r[3]) for r in rows)
        if int(tag[2:]) < 169:
            continue
        if tag not in submitted:
            print(f"Unsubmitted local plan {tag}. Reconcile and reuse that plan.", file=sys.stderr)
            continue
        evidence = lines(submitted[tag])
        if evidence[0]["manifest"] != rows or len(evidence) != 1 + 4*len(rows):
            sys.exit(f"Partial submission or changed manifest {tag}. Inspect receipts and sacct.")
        for i, row in enumerate(rows):
            fit = row[3]
            worker = Path(fit[0]).stem
            job, verify = (evidence[4*i+k]["accepted"] for k in [2, 4])
            card = ROOT / "results/program" / worker[-4:] / job / "checked.json"
            state = "inspect"
            if card.is_file():
                doc = read(card)
                if str(doc.get("job")) == job and str(doc.get("verifier")) == verify:
                    state = "checked"
                else:
                    state = "inspect-card"
            elif job in active:
                state = "gpu-" + active[job]
            elif verify in active:
                state = "cpu-" + active[verify]
            table.append((tag, worker, job, verify, state, *fit[2:]))
    return occupied, table, live, max(int(t[2:]) for t in manifests) + 1

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", help="Choose a group from the overview")
    parser.add_argument("--worker", help="Further restrict the manual preview to a worker stem")
    parser.add_argument("--take", type=int, default=2, choices=range(1, 9))
    parser.add_argument("--write", action="store_true", help="Exclusively create the next jobs/bxN.json for subsequent review")
    parser.add_argument("--tags", help="Print unique tags for a worker with all its rows checked")
    parser.add_argument("--tsv", action="store_true", help="Print record inventory since bx169")
    opt = parser.parse_args()
    occupied, rows, live, next_id = inventory()
    if opt.tsv:
        print("tag\tworker\tgpu_job\tcpu_verifier\tstatus\targuments")
        for r in rows:
            print(*r[:5], " ".join(r[5:]), sep="\t")
        return
    if opt.tags:
        groups = defaultdict(set)
        for t, w, j, v, s, *_ in rows:
            if opt.tags == w:
                groups[t].add(s)
        print(" ".join(k for k, v in groups.items() if v == {"checked"}))
        return
    plan = lines(Path("handoff/candidates.jsonl"))
    available = [(g, r) for g, r in plan if tuple(r[3]) not in occupied]
    gpu = sum("gpu" in p or "gpu" in b for _, _, _, p, b in live)
    free = max(0, min((50-len(live))//2, 25-gpu))
    print(f"All Slurm jobs {len(live)}, GPU jobs {gpu}, room for at most {free} pairs at 25 lanes")
    print("Next unused bx number", next_id)
    print("Receipt inventory since bx169", dict(Counter(r[4] for r in rows)))
    print("Unplanned candidates by group", dict(Counter(g for g, _ in available)))
    for r in rows:
        if r[4].startswith("inspect"):
            print(*r)
    if not opt.group:
        if opt.write or opt.worker:
            parser.error("--group is required")
        return
    chosen = [r for g, r in available if g == opt.group and
              (not opt.worker or Path(r[3][0]).stem == opt.worker)][:opt.take]
    if not chosen:
        sys.exit("No unplanned matches. See --tsv for failures and inspect prerequisites.")
    launcher.validate(chosen)
    print(json.dumps(chosen, indent=1))
    if opt.write:
        if len(chosen) > free:
            sys.exit("No room yet. Nothing written.")
        tag = f"bx{next_id:03d}"
        if (ROOT / "logs/checkin1" / tag).exists():
            sys.exit("Existing tag directory. Reconcile manually.")
        path = Path(f"jobs/{tag}.json")
        with path.open("x") as f:
            json.dump(chosen, f, indent=1)
            print(file=f)
        print("Preview with", f"python3 jobs/checkin1.py {tag} --manifest {path} --lanes 25")

if __name__ == "__main__":
    main()
