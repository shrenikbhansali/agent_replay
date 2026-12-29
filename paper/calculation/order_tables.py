"""Reconcile the letter-by-display comparison with its two earlier studies."""

from hashlib import sha256
import json
from zipfile import ZipFile

import numpy as np
from lead import REPORT, ROOT, STUDENTS, NAMES

BASE = "order_by_letters/"
DISPLAY = ("Shared", "Crossed", "Independent")
PRIMARY = ("S", "X", "interaction", "reduction", "half")


def compare(v, w):
    assert np.allclose(v["fits"], w["fits"], atol=1e-8, rtol=0)
    assert abs(v["mean"] - w["mean"]) < 1e-8


def grade_tables(g, official, table, fmt, ci):
    n = next(
        (k for k in (3, 1) if (REPORT / (BASE + f"release_{k}.json")).is_file()), 0
    )
    assert g.pilot or n == 3
    text = dict(orderFits=n)
    if n:
        ref = official.report(BASE + f"release_{n}")
        archive = (
            ROOT
            / "paper/calculation"
            / ("order.zip" if n == 3 else "build/order-first.zip")
        )
        assert ref["archive"] == sha256(archive.read_bytes()).hexdigest()
        assert (
            ref["generator"]
            == sha256(
                (ROOT / "demo/calculation/order_release.py").read_bytes()
            ).hexdigest()
        )
        with ZipFile(archive) as a:
            assert not a.testzip()
            assert len(a.namelist()) == len(set(a.namelist()))
            for key, digest in ref["utility"].items():
                directory = (
                    "demo/calculation"
                    if key in {"order_check.py", "pairing.py"}
                    else "src/v4"
                )
                assert (
                    digest
                    == sha256(a.read(key)).hexdigest()
                    == sha256((ROOT / directory / key).read_bytes()).hexdigest()
                )
            frozen = json.loads(a.read("forecasts.json"))
            assert frozen == official.report("letter_forecast/predictions")
        name = BASE + f"summary_{n}"
        doc = official.report(name)
        assert ref["source"] == official.files[name + ".json"]
        assert len(doc["manifest"]["checks"]) == n * 72
        result = doc["result"]
        assert result["draws"] == 10000 and result["fits"] == n
        new = {
            name: official.report(f"letter_forecast/reports/{name}_{n}")["result"][
                "panels"
            ]
            for name in ("original", "new")
        }
        groups = result["groups"]
        allrows = []
        for key, v in result["panel"].items():
            m, s, t = key.split("/")
            prior = new["new" if m in frozen["held"] else "original"][key]
            for e in ("value", "wrong"):
                compare(v["Shared"][e]["T"], prior[e]["H"])
            allrows.append(
                [m, s, t]
                + [
                    fmt(v[rule][e]["T"]["mean"])
                    for e in ("value", "wrong")
                    for rule in DISPLAY
                ]
                + [fmt(v["gain"][arm]["mean"]) for arm in ("AB", "BA")]
            )
        assert len(allrows) == 36
        rows = []
        for k, name in [
            ("panel", "All"),
            ("original", "Original"),
            ("further", "Additional"),
        ]:
            for s in ("both", *STUDENTS):
                group = groups[k + "/" + s]
                row = [name if s == "both" else "", NAMES.get(s, "Both")]
                for e in ("value", "wrong"):
                    row.extend(
                        fmt(group[e][z]["mean"])
                        for z in ("S", "X", "F", "abs_S", "abs_F")
                    )
                row.extend(fmt(group["gain"][h]["mean"]) for h in ("AB", "BA"))
                rows.append(row)
        table("orderviews", rows)
        core = groups["panel/both"]
        contrasts = []

        def show(record):
            return fmt(record["mean"]) + " " + ci(record, "joint")

        for e, name in [("value", "Accuracy"), ("wrong", "Error")]:
            a = core[e]
            assert a["n"] == 36
            for k in PRIMARY:
                compare(a[k], ref["panel"][e][k])
            contrasts.append([name] + [show(a[k]) for k in PRIMARY] + [a["worse"]])
            for j, t in (
                ("Same", "S"),
                ("Reverse", "X"),
                ("Fresh", "F"),
                ("AbsSame", "abs_S"),
                ("AbsFresh", "abs_F"),
            ):
                text["order" + name + j] = fmt(a[t]["mean"])
        for h in ("AB", "BA"):
            compare(core["gain"][h], ref["panel"]["gain"][h])
            text["orderCost" + h] = show(core["gain"][h])
        text["orderWorst"] = fmt(core["max_loss"], 2)
        for k, v in result["decision"].items():
            text["order" + k.title().replace("_", "")] = int(v)
        table("orderprimary", contrasts)
        table(
            "ordermae",
            [
                [name]
                + [
                    fmt(result["mae"][e][code]["mean"], 2)
                    for code in (
                        "reverse_scaled",
                        "reverse_mean",
                        "reverse_same",
                        "reverse_zero",
                        "fresh_zero",
                        "fresh_scaled",
                    )
                ]
                for name, e in (("Accuracy", "value"), ("Error", "wrong"))
            ],
        )
    table("ordernotes", [r"\newcommand{\%s}{%s}" % (k, v) for k, v in text.items()])
