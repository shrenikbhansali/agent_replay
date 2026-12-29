"""Cross-stage links reconciled for every independently accepted bank."""

from argparse import ArgumentParser
from collections import defaultdict
import numpy as np
from tiebench import load_json, save_json, sha256_file
from . import (
    logged_metrics as pm,
    practice_metrics,
    logged_scores as grade,
    logged_data as d,
    logged_bank as bank,
)
from .order_inputs import digest


def bundle(m, reader, n):
    assert reader in bank.students(m) and n in (1, 3)
    items = defaultdict(list)
    fixed = {}
    ids = {}
    cards = {}
    counts = []
    policies = d.TRAINERS if m in d.WRITERS else ("stock",)
    for s in d.SEEDS[:n]:
        for a in policies:
            source = bank.paths(m, a, s)[1]
            rec = load_json(source)
            assert rec["eligible"] and rec["pin"] == bank.pin()
            assert rec["origin"] == sha256_file(
                bank.writer.station(m, a, s)[0] / "complete.json"
            )
            counts.append(rec["n"])
            for order in d.SIDES:
                x, r, pointer = grade.load(m, a, s, reader, order)
                assert r["bank"] == sha256_file(source)
                assert fixed.setdefault(s, r["initial"]) == r["initial"]
                cards[f"{s}_{a}_{order}"] = pointer
                for t in pm.TASKS:
                    assert (
                        ids.setdefault(t, r["panels"][t]["ids"])
                        == r["panels"][t]["ids"]
                    )
                    items[t].append(x[t])
    panels = {
        t: np.stack(v).reshape(n, len(policies), len(d.SIDES), *v[0].shape)
        for t, v in items.items()
    }
    return panels, dict(ids=ids, checks=cards, counts=counts, digest=digest(panels))


def report(m, reader, n, verify):
    pm.example()
    panels, proof = bundle(m, reader, n)
    stats = pm.report(panels, 10000)
    result = dict(
        plan=d.PLAN,
        teacher=m,
        reader=reader,
        fits=n,
        program=sha256_file(__file__),
        estimator=sha256_file(pm.__file__),
        sampler=sha256_file(practice_metrics.__file__),
        proof=proof,
        **stats,
    )
    out = d.OUT / "results" / f"{m}_{reader}_{n}.json"
    if not verify and not out.exists():
        save_json(out, result)
    assert load_json(out) == result
    print(out.name, result["decision"], proof["counts"])
    for k, x in stats["panels"].items():
        print(k, [round(x["values"]["work_delta_" + z]["mean"], 3) for z in ("C", "E")])
    return result


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("m", choices=d.MODELS)
    cli.add_argument("reader", choices=d.WRITERS)
    cli.add_argument("n", type=int, choices=(1, 3))
    cli.add_argument("--verify", action="store_true")
    report(**vars(cli.parse_args()))
