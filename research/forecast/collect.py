import sys, time, os, math
import torch
from v4.choice import load_reader
from common import D, get, draw, encode, infer, grade, write, sources, sha, prompt

start = time.monotonic()
w = sys.argv[1]
m = "ms24"
job = os.environ["SLURM_JOB_ID"]
prefix = D / f"collect_{w}_{job}"
rows = get(w, "train")[: 1024 if w == "A" else 2048]
config = dict(
    w=w, model=m, job=job, inputs=sources(m), code=sha(open(__file__, "rb").read())
)
model, tok = load_reader(m)
orders = [draw(w, r, "native") for r in rows]
inputs = [(r, encode(tok, m, w, r, a)) for r, a in zip(rows, orders)]
print(len(rows), max(len(t) for _, t in inputs), flush=True)
assert max(len(t) for _, t in inputs) <= 16384
logs = [
    dict(
        data=r,
        order=a,
        prompt=prompt(w, r, a),
        propensity=1 / (math.factorial(len(a)) if w == "A" else 2),
    )
    for r, a in zip(rows, orders)
]
write(str(prefix) + ".prefilter.gz", dict(config=config, logs=logs))
print("logged prefilter", time.monotonic() - start, flush=True)
for i in range(0, len(rows), 128):
    for d, p in zip(
        logs[i : i + 128], infer(model, tok, w, inputs[i : i + 128]), strict=True
    ):
        d["output"] = p
        d["target"] = d["order"][p["y"]] if w == "A" else p["y"]
        d["keep"] = (
            d["target"] in d["data"]["pass_ids"]
            if w == "A"
            else grade(d["data"], d["target"])
        )
    print(
        "done",
        i + 128,
        "accepted",
        sum(d.get("keep", 0) for d in logs),
        int(time.monotonic() - start),
        flush=True,
    )
rep = infer(model, tok, w, inputs[:16])
config.update(
    repeat=sum(d["output"]["y"] != y["y"] for d, y in zip(logs, rep)),
    seconds=time.monotonic() - start,
    gpu=torch.cuda.get_device_name(),
)
write(str(prefix) + ".gz", dict(config=config, logs=logs, repeat=rep))
print(config["seconds"], config["repeat"])
