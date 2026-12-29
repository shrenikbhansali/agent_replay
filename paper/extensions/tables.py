"""Render manuscript rows and check claims against practice.json."""

import argparse
from decimal import Decimal, ROUND_HALF_UP
from itertools import combinations
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--write", action="store_true")
write = parser.parse_args().write
data = json.loads((HERE / "practice.json").read_text())


def save(name, lines):
    body = "".join(" & ".join(map(str, fields)) + r"\\" + "\n" for fields in lines)
    path = HERE / name
    if write:
        path.write_text(body)
    elif path.read_text() != body:
        raise ValueError(f"stale table {name}")


def fmt(value, signed=False):
    rounded = Decimal(str(value)).quantize(Decimal(".01"), rounding=ROUND_HALF_UP)
    return ("$" + format(rounded, "+") + "$") if signed else str(rounded)


rates, fits = [], []
for key, writer in (("o37", "OLMo"), ("qwen3", "Qwen")):
    groups = data["genselect"][key]["released_order"]
    for group, label, n in zip(
        ("all", "two", "many", "rational"),
        ("All", "Two", "Longer", "Rational"),
        (640, 501, 139, 341),
    ):
        g = groups[group]
        assert g["n"] == n and len(g["per_fit"]) == 3
        assert abs(g["reflected"] - g["logged"] - g["change"]) < 1e-6
        if group != "rational":
            rates.append(
                [writer, label, *(fmt(g[k]) for k in ("base", "logged", "reflected"))]
            )
        bounds = ",".join(fmt(x) for x in g["nominal_95"])
        fits.append(
            [
                writer,
                label,
                n,
                *(fmt(x, True) for x in g["per_fit"]),
                fmt(g["change"], True),
                "$[" + bounds + "]$",
            ]
        )
save("training/observed.tex", rates)
save("training/observedfits.tex", fits)

ppe = data["ppe"]
assert len(ppe["models"]) == 13 and ppe["mc_checks"] == 1560
labels = {
    "gpqa": "GPQA",
    "ifeval": "IFEval",
    "math": "MATH",
    "mbpp_plus": "MBPP+",
    "mmlu_pro": "MMLU-Pro",
}
models = {
    1: "Athene 70B",
    4: "OffsetBias 8B",
    8: r"Starling 7B-$\alpha$",
    9: "InternLM2 1.8B",
    11: "InternLM2 7B",
    12: "Nemotron 340B",
}
laws = ("natural", "independent")
rows = []
assert labels.keys() == ppe["tasks"].keys()
for key, label in labels.items():
    task = ppe["tasks"][key]
    winner = task["released"].index(max(task["released"]))
    row = [label, task["n"], models[winner]]
    for law in laws:
        d = task[law]
        assert d["leaders"] == [winner] * 3
        assert d["clear"] == sum(p["clear"] for p in d["pairs"])
        row += [fmt(d["median_drop"]), len(d["pairs"]), d["clear"]]
    rows.append(row)
assert [sum(r[j] for r in rows) for j in (4, 5, 7, 8)] == [11, 10, 12, 10]
save("ranking/tasks.tex", rows)

task = ppe["tasks"]["mbpp_plus"]
subset = [i for i, k in enumerate(task["best_k"]) if k == 1]
assert subset == [8, 9, 11, 12] and len({task["fixed"][i] for i in subset}) == 1
for law in laws:
    d = task[law]
    resolved = {tuple(p["models"]) for p in d["pairs"] if p["clear"]}
    assert set(combinations(subset, 2)) <= resolved
d = task["natural"]
save(
    "ranking/quartet.tex",
    [
        [models[i], fmt(d["peak"][i]), fmt(task["fixed"][i]), fmt(d["fresh"][i])]
        for i in sorted(subset, key=d["peak"].__getitem__, reverse=True)
    ],
)

cross = json.loads((HERE / "crossfit.json").read_text())
assert cross["models"] == ppe["models"]
rows = []
for key, label in labels.items():
    record = cross["results"][key]
    fields = (
        "released",
        "redraw",
        "averaged",
        "auc",
        "direct",
        "switch",
        "different_grade",
    )
    rows.append(
        [label, cross["data"][key]["prompts"], *(fmt(record[f]) for f in fields)]
    )
save("ranking/heldout.tex", rows)
