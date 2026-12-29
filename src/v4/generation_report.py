"""Reconcile the two training generations and their common test orders."""

from argparse import ArgumentParser
import numpy as np
from tiebench import load_json, save_json, sha256_file
from . import generations as g, generation_scores as gr, generation_metrics as metrics


def collect(m, n):
    assert n in (1, 3) and metrics.FIELDS == gr.NAMES and g.LAST == metrics.ARMS
    data = {t: [] for t in g.d.DOMAINS}
    receipts = {}
    original = {}
    for s in g.SEEDS[:n]:
        x = []
        for z in g.GEN:
            seeds = set()
            local = {}
            proof = load_json(g.files(m, z, s)[1])
            for a in g.arms(z):
                vals, ref, code = gr.load(m, z, s, a)
                local.setdefault(
                    proof["schedules"][str(s)][a]["label_order"], []
                ).append(a)
                for t in vals:
                    assert (
                        original.setdefault(t, ref["tasks"][t]["ids"])
                        == ref["tasks"][t]["ids"]
                    )
                x.append(vals)
                receipts[f"{m}_{z}_{a}_{s}"] = dict(
                    measured=code, bank=ref["bank"], source=ref["source"]
                )
                seeds.add(ref["initial"])
            assert len(seeds) == 1
            if z == "last":
                for a in g.FIRST:
                    assert (
                        receipts[f"{m}_middle_{a}_{s}"]["source"]
                        == proof["previous"][a]["receipt"]
                    )
        assert len(x) == 5
        for t in data:
            data[t].append(np.stack([z[t] for z in x]))
    return {k: np.stack(v) for k, v in data.items()}, receipts


def run(m, n, verify=False):
    pack, receipts = collect(m, n)
    panels = {
        t: metrics.summary(pack[t], 275511 + j) for j, t in enumerate(g.d.DOMAINS)
    }
    counts = {
        k: sum(
            int(panels[t]["tests"][k])
            for t in (g.d.PRIMARY if k == "work" else g.d.DOMAINS[3:])
        )
        for k in ("work", "direct", "missed")
    }
    doc = dict(
        study=g.PLAN,
        middle=m,
        last=g.bank.other(m),
        n=n,
        inputs=receipts,
        analysis=sha256_file(metrics.__file__),
        program=sha256_file(__file__),
        panels=panels,
        counts=counts,
    )
    path = g.OUT / "reports" / f"{m}_{n}.json"
    if not verify and not path.exists():
        save_json(path, doc)
    assert load_json(path) == doc
    print(m, n, counts)
    for t, u in panels.items():
        print(
            t,
            *[
                round(u["values"][g + "_" + z + "_C"]["mean"], 1)
                for g in metrics.GROUPS
                for z in metrics.MODES
            ],
        )


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("m", choices=g.MODELS)
    p.add_argument("n", type=int, choices=(1, 3))
    p.add_argument("--verify", action="store_true")
    run(**vars(p.parse_args()))
