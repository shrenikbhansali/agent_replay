"""Check all documents and join to rank only after scoring the three policies."""

import argparse
import numpy as np
from tiebench import load_json, save_json, sha256_file
from . import runner as b, runner_stats as st


def evaluate(precision, check):
    b.register()
    x, aux, rec = b.load()
    lengths = (np.diff(x["offset"]) - x["q"] - 1).reshape(-1, 4)
    vals, inputs = {}, {}
    for k in b.MODELS:
        z, r = b.f.load(k, b.NAME, precision, x)
        vals[k] = z.reshape(-1, 4, 2)
        inputs[k] = dict(
            job=r["job"],
            receipt=sha256_file(b.f.folders(k, b.NAME, precision) / "complete.json"),
            anchor=r["anchor_test"],
            fp32=r["float32_test"],
            seconds=r["seconds"],
        )
    results = st.analyze(aux, vals, lengths)
    for name, y in results["views"].items():
        out = y["ordered"]["BD"]["all"]
        print(
            name,
            out["n"],
            *[
                round(out[k]["BC"]["mean"], 4)
                for k in ("first", "second", "difference")
            ],
        )
    report = dict(
        protocol=b.PROTOCOL,
        source=sha256_file(b.LOCK),
        inputs=inputs,
        precision=precision,
        methods=[
            sha256_file(p) for p in (__file__, b.__file__, b.f.__file__, st.__file__)
        ],
        count=rec["summary"]["cells"],
        results=results,
    )
    path = b.OUT / (precision + ".json")
    if check or path.exists():
        assert load_json(path) == report
    else:
        print(save_json(path, report))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--precision", choices=b.f.PREC, default=b.f.PREC[0])
    p.add_argument("--check", action="store_true")
    evaluate(**vars(p.parse_args()))
