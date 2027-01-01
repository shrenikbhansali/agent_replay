"""Unaided and frozen-reader comparators. Descriptive only. Never used in the lock."""

from common import *
from confirm import freeze
from evaluate import f1
import sys, time
from v4.choice import load_reader


def run(commit):
    z = freeze(commit)
    m = z["learner"]
    test = get("B", "reserve")[: z["n"]]
    start = time.monotonic()
    model, tok = load_reader(m)
    results = {}
    info = dict(
        lock=commit,
        job=os.environ["SLURM_JOB_ID"],
        model=sources(m),
        n=len(test),
        grades={},
    )
    for mode, a in [("unaided", []), ("native", [0]), ("alternate", [1])]:
        pairs = [(r, encode(tok, m, "B", r, a)) for r in test]
        res = infer(model, tok, "B", pairs)
        output = [
            dict(
                id=r["id"],
                group=r["group"],
                output=x,
                passed=int(grade(r, x["y"])),
                f1=f1(r, x["y"]),
                prompt=prompt("B", r, a),
            )
            for r, x in zip(test, res, strict=True)
        ]
        results[mode] = output
        info["grades"][mode] = {
            k: 100 * sum(x[k] for x in output) / len(output) for k in ["passed", "f1"]
        }
    info["seconds"] = time.monotonic() - start
    path = D / ("reference_" + info["job"] + ".gz")
    write(path, dict(info=info, result=results))
    info["sha256"] = sha(path.read_bytes())
    (R / "B1_reference.json").write_text(
        json.dumps(info, sort_keys=True, indent=2) + "\n"
    )


if __name__ == "__main__":
    run(sys.argv[1])
