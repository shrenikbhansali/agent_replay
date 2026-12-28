"""Assess each policy's source-rating predictions and their signed difference."""

import argparse
import numpy as np
from tiebench import load_json, save_json, sha256_file
from . import rubric as b, rubric_stats as st


def evaluate(precision, check):
    b.register()
    x, aux, rec = b.load()
    l = (np.diff(x["offset"]) - x["q"] - 1).reshape(-1, 4)
    assert np.all(l > 0)
    vals = {}
    inputs = {}
    for m in b.MODELS:
        values, report = b.f.load(m, b.NAME, precision, x)
        vals[m] = values.reshape(-1, 4, 2)
        inputs[m] = dict(
            job=report["job"],
            receipt=sha256_file(b.f.folders(m, b.NAME, precision) / "complete.json"),
            anchor=report["anchor_test"],
            fp32=report["float32_test"],
            seconds=report["seconds"],
        )
    results = st.analyze(aux, vals, l)
    for k, r in results["panels"].items():
        full = r.get("pair", {}).get("views", {}).get("complete", {})
        print(
            k,
            r["n"],
            *[
                round(full[t]["mean"], 4)
                for t in ["contrast", "longer", "both", "margin"]
                if t in full
            ],
            flush=True,
        )
    out = dict(
        protocol=b.PROTOCOL,
        source=sha256_file(b.LOCK),
        inputs=inputs,
        precision=precision,
        sources=rec["summary"]["sources"],
        authors=rec["summary"]["authors"],
        methods=[
            sha256_file(f)
            for f in (__file__, st.__file__, b.__file__, b.r.__file__, b.f.__file__)
        ],
        results=results,
    )
    target = b.OUT / (precision + ".json")
    if check or target.is_file():
        assert load_json(target) == out
    else:
        save_json(target, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--precision", choices=b.f.PREC, default=b.f.PREC[0])
    p.add_argument("--check", action="store_true")
    evaluate(**vars(p.parse_args()))
