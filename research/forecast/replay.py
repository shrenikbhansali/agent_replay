"""Decode existing development fits with explicit greedy settings. Never retrain or edit prior files."""

from pathlib import Path
import os, json, sys, time, shutil, torch
from v4.choice import load_reader
from common import D, R, get, encode, infer, grade, read, write, sha, sources
from student import view

start = time.monotonic()
job = os.environ["SLURM_JOB_ID"]
old = sys.argv[1]
(path,) = D.glob(f"pilot_B_*_{old}.gz")
prefix = D / path.stem.replace(old, job)
z = read(path)
info = z["info"]
arm = info["arm"]
adapter = None if arm == "base" else D / (path.stem + "_adapter")
model, tok = load_reader("qwen3", adapter=adapter)
model.eval()
changes = {}
for k, records in z["result"].items():
    if k == "repeat":
        continue
    split, mode = k.split("_")
    rows = get("B", split)[: len(records)]
    pairs = [(r, encode(tok, "qwen3", "B", r, view("B", r, mode))) for r in rows]
    predictions = infer(model, tok, "B", pairs)
    changes[k] = 0
    for r, d, p in zip(rows, records, predictions, strict=True):
        assert r["id"] == d["id"]
        changes[k] += int(d["output"]["y"] != p["y"])
        d.update(output=p, passed=int(grade(r, p["y"])))
    if k == "pilot_native":
        q = infer(model, tok, "B", pairs[:16])
        z["result"]["repeat"] = q
        info["changed"] = sum(a["y"] != b["y"] for a, b in zip(q, predictions))
    print(k, len(rows), sum(d["passed"] for d in records))
info.update(
    job=job,
    original=old,
    wall_s=time.monotonic() - start,
    replay=sha(Path(__file__).read_bytes()),
    sources=sources("qwen3"),
    decoding="greedy-v2",
    changed_from_v1=changes,
)
write(str(prefix) + ".gz", z)
if adapter:
    shutil.copyfile(path.with_suffix(".training.gz"), str(prefix) + ".training.gz")
(R / (prefix.name + ".json")).write_text(
    json.dumps(info, sort_keys=True, indent=2) + "\n"
)
print(changes, "repeat disagreement", info["changed"])
