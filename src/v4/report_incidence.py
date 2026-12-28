"""Verify historical membership scores using common seeds, ordering and input guards."""

import argparse
import os
import numpy as np
from tiebench import load_json, save_json, sha256_file
from . import incidence_score as sc, incidence_stats as st

b = sc.b


def run(reader, n, check):
    a, x, z = b.load(reader, True)
    sizes = np.diff(a["offset"]) - a["q"]
    length = sizes.reshape(-1, 2)
    ref, base, stamp = sc.scores(reader, "ref", 0, len(sizes))
    scores = {}

    def describe(r, sig):
        assert r["device"]["job"] != os.environ.get("SLURM_JOB_ID")
        assert r["eval"]["layout"] == base["eval"]["layout"]
        return dict(
            digest=sig,
            stats=r["eval"],
            device=r["device"],
            parent=r["config"]["origin"],
        )

    inputs = {"reference": describe(base, stamp)}
    for k in b.SOURCES:
        items = []
        for j in range(1, n + 1):
            vals, record, sig = sc.scores(reader, k, j, len(sizes))
            items.append(vals.reshape(-1, 2))
            inputs[f"{k}{j}"] = describe(record, sig)
        scores[k] = np.stack(items)
    stats = st.table(scores, ref.reshape(-1, 2), length)
    results = st.analyze(stats, x, a["intact"], a["distinct"])
    for t, key in [
        ("original", "natural"),
        ("cross", "natural_minus_h4"),
        ("human", "votes"),
    ]:
        part = results[t]["main"]
        print(
            reader,
            t,
            [v["n"] for k, v in part.items() if k != "contrast"],
            part["contrast"][key]["gain"],
            flush=True,
        )
    value = dict(
        protocol=b.PROTO,
        n=n,
        complete=n == 3,
        reader=reader,
        inputs=inputs,
        sources=sha256_file(b.LOCK),
        results=results,
        analysis=[sha256_file(m) for m in [__file__, st.__file__, sc.__file__]],
    )
    path = b.PUBLIC / (reader + "_" + str(n) + ".json")
    if check or path.exists():
        assert load_json(path) == value
    else:
        print(save_json(path, value))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reader", choices=b.READERS)
    p.add_argument("--n", type=int, choices=(1, 3), default=3)
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
