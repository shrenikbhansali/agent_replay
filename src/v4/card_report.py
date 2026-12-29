"""Reconcile old and new training streams and labels before resampling."""

from collections import defaultdict
from argparse import ArgumentParser
import numpy as np
from tiebench import sha256_file, save_json, load_json
from . import (
    card_scores as fresh,
    card_data as data,
    card_metrics as stats,
    practice_scores as base,
    practice_report as source,
)
from .order_inputs import digest


def bundle(m, n):
    assert n in (1, 3) and m in data.WRITERS
    prior = "pilot" if n == 1 else "all"
    anchor = data.pr.OUT / f"{m}_{prior}.json"
    old, audit = source.bundle(m, prior)
    assert audit == load_json(anchor)["audit"]
    samples = defaultdict(list)
    same = {}
    used = {}
    details = {}
    markers = {}
    for ordinal, s in enumerate(data.SEEDS[:n]):
        reference = {}
        for h in stats.HISTORIES:
            reuse = h[:-1] in ("W", "SolveAll")
            raw = h.replace("SolveAll", "Bare")
            x, r, p = (base if reuse else fresh).load(m, raw, s)
            assert reference.setdefault("initial", r["initial"]) == r["initial"]
            assert r["reader"] == data.pr.bank.other(m)
            if reuse:
                assert p == audit["checks"][f"{m}_{raw}_{s}"]
            used[f"{s}_{h}"] = p
            for t in stats.PANELS[:-1]:
                assert r["panels"][t]["ids"] == audit["ids"][t]
                assert np.array_equal(
                    markers.setdefault(t, x[t + "_single_mask"]), x[t + "_single_mask"]
                )
                if reuse:
                    idx = source.pm.NAMES.index(raw)
                    assert np.array_equal(old[t][ordinal, idx], x[t])
                samples[t].append(x[t])
        details[str(s)] = sha256_file(data.paths(m, s)[1])
        same[str(s)] = reference["initial"]
    out = {
        k: np.stack(v).reshape(n, len(stats.HISTORIES), *v[0].shape)
        for k, v in samples.items()
    }
    out["tab_single"] = out["tab"][:, :, markers["tab"]]
    return out, dict(
        checks=used,
        inputs=details,
        initial=same,
        practice=sha256_file(anchor),
        digest=digest(out),
    )


def build(m, n, verify):
    stats.example()
    arrays, meta = bundle(m, n)
    estimates = stats.report(arrays, 10000)
    rec = dict(
        teacher=m,
        student=data.pr.bank.other(m),
        n=n,
        proof=meta,
        protocol=data.PLAN,
        source=sha256_file(__file__),
        estimator=sha256_file(stats.__file__),
        **estimates,
    )
    p = data.OUT / f"{m}_{n}.json"
    if not verify and not p.exists():
        save_json(p, rec)
    assert load_json(p) == rec
    print(m, n, rec["decision"])
    for t, r in rec["panels"].items():
        print(t, *[round(r["values"][k + "_direct_C"]["mean"], 2) for k in stats.SETS])


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("m", choices=data.WRITERS)
    p.add_argument("n", choices=(1, 3), type=int)
    p.add_argument("--verify", action="store_true")
    build(**vars(p.parse_args()))
