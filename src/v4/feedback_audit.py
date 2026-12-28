"""Cross-check one-bit effects on the original and expanded panels."""

import argparse
import numpy as np

from tiebench import sha256_file, load_json, save_json
from . import ROOT, reference_totals as ref, leader_transfer as sky
from . import report_refresh as older, edition_verify as edition
import feedback as law

DEST = ref.d.VISIBLE.parent / "feedback"
PROTOCOL = "13ad4fd1d16046f9bf652973b3d0185d087c6928291b90b6da2129a1aefb8ea4"
PANELS = ("expanded", "joint", "initial", "boundary", "scale")


def fresh(panel, t):
    columns = []
    seals = {}
    if panel == "initial":
        names = older.source.PRIMARY
        for k in names:
            v, ok, key = older.gpu.check(k, t)
            assert ok.all()
            columns.append(v)
            seals[k] = key
    else:
        names = edition.d.PAIRS[panel]
        for phase in ("earlier", "later"):
            v, key = edition.check(panel, phase, t)
            columns.append(v)
            seals[phase] = key
    return np.stack(columns, axis=4) * older.ORIENTATION[:, None], list(names), seals


def score(panel):
    assert sha256_file(ROOT / "prereg/v4_one_bit_law.md") == PROTOCOL
    evidence = {}
    public = load_json(DEST / "public.json")
    assert public["inputs"] == law.inputs()
    if panel == "expanded":
        extra = sky.scores()
        evidence["other"] = sha256_file(sky.PUBLIC / "ppe.json")
    if panel == "joint":
        grids, names, _, frozen = ref.grids.joint()
        evidence["joint"] = sha256_file(ref.d.VISIBLE / "joint.json")
        assert evidence["joint"] == ref.GRID
        assert frozen == load_json(ref.d.VISIBLE / "joint.json")["source"]
    tables = {}
    for t in law.ppe.TASKS:
        if panel == "expanded":
            rows, names, den = ref.cc.matrices(ref.d.d.PPE, t, "official", extra)
            assert den == 5 * len(rows)
            m = 5
        else:
            if panel == "joint":
                x = grids[t]
            else:
                x, names, evidence[t] = fresh(panel, t)
            d, _ = law.ppe.load(ref.d.d.PPE, t)
            rows = ref.j.pack(d, (1 + np.sign(x)) * 0.5)
            m = 20
        triples = [(a, b) for a, b, _ in rows]
        result = law.compute(t, triples, m, names, panel == "expanded")
        tables[t] = result
        # In the expanded panel an old model's outcomes on its own bit
        # and all 12 earlier peers must still be exactly reproducible.
        if panel == "expanded":
            a = public["tables"][t]
            assert a["names"] == result["names"][:13]
            assert a["decisions"] == result["decisions"][:13]
            np.testing.assert_allclose(
                np.array(result["expected"])[:, :13, :13],
                a["expected"],
                atol=1e-10,
                rtol=0,
            )
        print(
            panel,
            t,
            result["reversed"],
            result["positive"],
            result["average"],
            flush=True,
        )
    return dict(
        panel=panel,
        plan=PROTOCOL,
        inputs=law.inputs(),
        evidence=evidence,
        implementation=sha256_file(__file__),
        tables=tables,
        mean=law.aggregate(tables),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("panel", choices=PANELS)
    cli.add_argument("--check", action="store_true")
    a = cli.parse_args()
    v = score(a.panel)
    path = DEST / (a.panel + ".json")
    if a.check or path.exists():
        assert load_json(path) == v
    else:
        print(save_json(path, v))
    print("verified", a.panel, sha256_file(path))
