"""Initial learner calibration only. No reserve or OLMo fit here."""

from common import get, encode, grade, infer, write, D, R, sources
from v4.choice import load_reader
import os, time, json

t = time.monotonic()
m = "o37"
r = get("B", "cal")[:128]
model, tok = load_reader(m)
z = {}
for k, a in [("native", [0]), ("alternate", [1]), ("none", [])]:
    x = infer(model, tok, "B", [(d, encode(tok, m, "B", d, a)) for d in r])
    z[k] = [
        dict(id=d["id"], output=v, passed=int(grade(d, v["y"])))
        for d, v in zip(r, x, strict=True)
    ]
job = os.environ["SLURM_JOB_ID"]
write(D / f"calibration_B_{job}.gz", dict(z=z, model=m, identifiers=sources(m)))
print("cal", len(r), time.monotonic() - t)
