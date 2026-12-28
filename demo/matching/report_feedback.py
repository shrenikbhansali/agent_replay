"""Print and cross-check the five-task scalar results directly from the two saved files."""

import json
from pathlib import Path
from itertools import combinations
import argparse

import numpy as np
import ppe


def summary(table, proof):
    assert set(proof) == set(table["tables"]) == set(ppe.TASKS)
    h = len(table["mean"]["names"])
    assert h == 13
    cases = [proof[t] for t in ppe.TASKS]
    for t in ppe.TASKS:
        x = table["tables"][t]
        a = proof[t]
        assert x["n"] == a["nrows"]
        print(t, x["names"][x["leader"]], "versus", x["names"][x["runner"]])
        for law in ("uniform", "win", "miss"):
            v = x["tails"][law]
            print(
                " ",
                law,
                v["runner"],
                "any strict loss in",
                [v["any_lower"], v["any_upper"]],
            )
        assert (
            a["ordinary"]["rows_negative"]
            == a["free"]["rows_negative"]
            == a["local"]["rows_negative"]
            == 0
        )
        for q in x["ordered"]:
            assert (
                abs(a["filtered"]["pp"][q["old"]][q["later"]] - q["contrast_pp"]) < 1e-9
            )
    print(
        "rows",
        sum(a["nrows"] for a in cases),
        "restricted",
        sum(a["restricted"] for a in cases),
        "with negative direction",
        sum(a["filtered"]["rows_negative"] for a in cases),
    )
    u = table["mean"]
    print(
        "ordered changes across tasks",
        sum(x["positive"] for x in table["tables"].values()),
        "positive of",
        sum(x["total"] for x in table["tables"].values()),
    )
    print(
        "mean shift pp",
        u["average"],
        "macro changes in strict order",
        u["reversed"],
        "of",
        u["total"],
    )
    values = np.mean([x["expected"] for x in table["tables"].values()], axis=0)
    delta = values[2] - values[1]
    own = -np.diag(delta).mean()
    shared = delta[~np.eye(h, dtype=bool)].mean()
    assert abs(own + shared - u["average"]) < 1e-10
    print("own", own, "shared", shared)
    diff = []
    for a in range(h):
        for b, c in combinations(range(h), 2):
            if a not in (b, c):
                diff.append([w[a, c] - w[a, b] for w in values[1:]])
    changes = abs(np.diff(diff, axis=1))
    print(
        "two outsiders",
        len(diff),
        "median",
        np.median(changes),
        "max",
        np.max(changes),
        "strict reversals",
        sum(min(x) < -1e-9 and max(x) > 1e-9 for x in diff),
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions.")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("table", type=Path)
    p.add_argument("proof", type=Path)
    a = p.parse_args()
    summary(json.loads(a.table.read_text()), json.loads(a.proof.read_text()))
