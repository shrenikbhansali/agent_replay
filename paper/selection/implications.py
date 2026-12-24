"""Reconstruct practical consequences from anonymized, paired student decisions."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import json
import sys

import numpy as np

import generalization as g

SRC = Path(__file__).resolve().parents[2] / "src"
sys.path.insert(0, str(SRC))
import deploy1233
import stats1234
import score1241

SOURCES = [SRC / f"{name}.py" for name in ("deploy1233", "reversals1226", "stats1234",
           "forecast1234", "trace499", "score1241", "rescue1239", "intervals1168", "bxproof")]


def compare(record, stored, audit):
    """Check every cell, permitting floating point differences between BLAS installations."""
    if isinstance(record, dict):
        assert set(record) == set(stored), (set(record)-set(stored), set(stored)-set(record))
        for key, x in record.items():
            compare(x, stored[key], audit)
    elif isinstance(record, (list, tuple)):
        assert len(record) == len(stored)
        for x, y in zip(record, stored, strict=True):
            compare(x, y, audit)
    elif isinstance(record, (float, np.floating)):
        assert abs(record-stored) < 1e-7, (record, stored)
    else:
        assert record == stored, (record, stored)


def fixed(cards, audit, index):
    item = cards["deployment"]
    assert item["draws"] == 10000 and cards["lengthcheck"]["receipt"] == index["lengths"]["sha256"]
    for key in ("ties", "lengths", "lengthcheck"):
        assert item["sources"][index[key]["path"]] == index[key]["sha256"]
    for env in audit.SQL:
        for mode in ("primary", "strict"):
            observed = deploy1233.in_domain(env, cards["ties"], cards["lengths"]["data"][env],
                                            mode == "strict", 10000)
            compare(observed, item["results"][env][mode], audit)


def forecast(cards, audit, index):
    item = cards["forecasts"]
    assert item["forecast"] == index["commitment"]["sha256"]
    assert item["calibration"] == index["calibration"]["sha256"]
    for j, r in cards["calibration"]["runs"].items():
        assert cards["ties"]["runs"][j] == r
    assert set(item["cells"]) == set(cards["commitment"]["cells"])
    output = stats1234.report(cards["calibration"], cards["commitment"], item["runs"])
    compare(output, {k: item[k] for k in output}, audit)


def rescue(cards, audit, index):
    item = cards["repair"]
    for key, parent in (("enrollment", "triplebank"), ("parent", "calibration")):
        assert item[key] == index[parent]["path"]
        assert item["sources"][item[key]] == index[parent]["sha256"]
    output = score1241.evaluate(item)
    compare(output, {k: item[k] for k in output}, audit)


def words(cards, audit):
    """Compare answer strings with labels, including the unambiguous-option subset."""
    for kind, old in (("mapwords", "letters"), ("mapfree", "free")):
        if kind not in cards:
            continue
        item, original = cards[kind], cards[old]
        assert item["drafts"] == original["drafts"]
        free = old == "free"
        matched = {}
        for row in audit.runs(item):
            model, _, family, arm = row["args"]
            if family != "sql":
                continue
            before = original["runs"][row["parent"]["job"]]
            assert before["check"] == row["parent"]["check"]
            assert all(row[k] == before[k] for k in ("weights", "model", "seed", "inputs", "args"))
            key = model, arm, row["seed"]
            assert key not in matched
            matched[key] = row, before
        for env, n in zip(g.CHOICE, g.SIZES, strict=True):
            part = item["panels"][env]
            oldpanel = original["panels"][env]
            assert set(oldpanel)-set(part) <= {"changes", "same_proposals", "neither_AB"}
            assert set(part)-set(oldpanel) == {"conservative"}
            assert all(oldpanel[k] == part[k] for k in set(oldpanel) & set(part))
            sign = np.subtract(*np.asarray(part["correct"], int).T)
            assert len(sign) == n
            use = sign != 0
            units = np.asarray(part["groups"])
            keep = use & np.asarray(part["conservative"], bool)
            for model in audit.PAIR:
                cell = item["results"][f"{env}/{model}/sql"]
                assert use.sum() == cell["n"] and keep.sum() == cell["retained"]
                effects = []
                for i, label in enumerate(("text", "letter")):
                    sides = []
                    for arm in ("first", "last"):
                        ys = np.stack([g.unpack(matched[model, arm, s][i]["outcomes"][env], n, free)
                                       for s in cell["seeds"]])
                        diff = (ys[:, :, 0, 0]-ys[:, :, 1, 0])*sign
                        sides.append(diff)
                        stored = cell["arms"][label+"_"+arm]
                        audit.close(stored["conflict"]["D"]["mean"], diff[:, use].mean()*100)
                        audit.close(stored["all"]["success"]["mean"], ys[..., 0].mean()*100)
                    effects.append((sides[0]-sides[1])/2)
                for name, mask in (("conflict", use), ("conservative", keep)):
                    stats = [cell[name][k] for k in ("D", "parent", "change")]
                    values = [v[:, mask] for v in (*effects, effects[0]-effects[1])]
                    g.check_interval(stats, values, units[mask], audit)


def verify(cards, audit):
    index = json.loads(audit.INDEX.read_text())
    with redirect_stdout(StringIO()):
        fixed(cards, audit, index)
        forecast(cards, audit, index)
        rescue(cards, audit, index)
    words(cards, audit)


def tables(cards, writer):
    val, ci, pt = writer.value, writer.with_ci, writer.point
    display, repairs, complete, guesses, errors, text = [], [], [], [], [], []
    roles = ("base", "visible", "independent", "hidden")
    for env, title in writer.SQL.items():
        fixed = cards["deployment"]["results"][env]["primary"]
        for m in writer.PAIR:
            name = writer.MODEL[m]
            stats = fixed["results"][m]["robustness"]
            display.append([title, name, val(fixed["direct"]["fallback"]),
                            *[val(stats[k+".R"]["mean"]) for k in ("base", "first", "last", "equal")],
                            ci(stats["gain.R"]), ci(stats["gain.fewer_switches"])])
            data = cards["repair"]["results"][env+"/"+m]["estimates"]
            diff = data["hidden-visible"]
            repairs.append([title, name, *[val(data[k]["neither"]["accuracy"]["mean"]) for k in roles],
                            ci(diff["neither"]["accuracy"]), ci(diff["usable"]["accuracy"])])
            complete.append([title, name, *[val(data[k]["all"]["accuracy"]["mean"]) for k in roles],
                             ci(diff["all"]["accuracy"]), *[val(data[k]["all"]["copy"]["mean"]) for k in roles[1:]]])
        for partner in reversed(writer.PAIR):
            for m in writer.PAIR:
                key = "/".join((env, partner, m))
                card = cards["forecasts"]["cells"][key]
                f = card["routes"]["fixed"]
                v = card["comparisons"]["conflict"]
                guesses.append([title, writer.MODEL[partner], writer.MODEL[m], v["n"], ci(v["D"]),
                                val(f["predictions"]["copy"], sign=True),
                                val(f["predictions"]["gap"], sign=True), ci(f["observed"]["H"])])
    for rule, desc in (("fixed", "Fixed"), ("valid", "Executable"), ("shorter", "Shorter")):
        record = cards["forecasts"]["comparisons"][rule]
        errors.append([desc, val(record["mae"]["gap"]["mean"], 2) + r" \,[" +
                       ", ".join(val(t, 2) for t in record["mae"]["gap"]["interval"]) + "]",
                       *[val(record["mae"][k]["mean"], 2) for k in ("constant", "copy", "zero")]])
    for env, label in g.CHOICE.items():
        for m in writer.PAIR:
            p = cards["mapwords"]["results"][f"{env}/{m}/sql"]
            row = p["conflict"]
            text.append([label, writer.MODEL[m], p["n"], pt(row["parent"]), ci(row["D"]),
                         ci(row["change"]), p["retained"], ci(p["conservative"]["D"])])
    for label, rows in (("bothorders", display), ("repairs", repairs), ("allthree", complete),
                        ("forecast", guesses), ("errors", errors), ("optiontext", text)):
        writer.tex(label, rows)
