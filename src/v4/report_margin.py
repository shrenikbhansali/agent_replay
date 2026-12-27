"""Measure how much of a change of credit can be reproduced by an intercept."""

import argparse
import numpy as np
from tiebench import sha256_file, load_json, save_json
from . import ROOT, REPORT
from . import report_pair
from .report_dual import outcomes
from .banks import load_panel
from .dual import SUB, TASKS
from .crosswork import verify_fit, train_path
from .report_history import SCHEDULE, read
from .margin import bank, fit_offsets, decompose, forecast, policies, forecast_dose, response

PLAN = ROOT / "prereg/v4_margin.md"
OUT = REPORT / "margin"
AB = ("A", "B")


def format_banks(task, reader, seed):
    correct, picks, _, p, _, proof, names = report_pair.read("pilot", task, reader, seed, AB)
    raw = {
        a: load_json(report_pair.runpath("pilot", task, reader, a, seed) / "scores.json") for a in AB
    }
    result = {}

    def extract(a, t):
        return np.array(
            [[[r["probs"] for r in raw[a][f"{j}_{s}_{t}"]] for s in (0, 1)] for j in ("old", "new")]
        )

    for t in (0, 1):
        v = bank(
            p,
            (names[0], names[2], names[1]),
            {a: extract(a, t) for a in raw},
            {a: y[:, :, t] for a, y in picks.items()},
        )
        for a, k in v.scores.items():
            np.testing.assert_array_equal(v.scored(k), correct[a][:, :, t])
        result[str(t)] = v
    return result, proof


def dual_banks(reader, seed, section):
    if section == "dual":
        proof = {}
        raw = {}
        for a in AB:
            info, proof[a] = verify_fit(reader, a, seed)
            if a == "A":
                ref = info
            assert ref["fit"] == info["fit"] and ref["eval"] == info["eval"]
            assert all(ref["stats"][k] == info["stats"][k] for k in (*SCHEDULE, "init"))
            raw[a] = load_json(train_path(reader, a, seed) / "scores.json")
    else:
        raw, proof = read(reader, seed, section)
    result = {}
    for t in TASKS:
        x, z, y = SUB[t]
        p = load_panel(t, models=SUB[t])
        raw_p = {}
        pick = {}
        correct = {}
        for a, d in raw.items():
            correct[a], pick[a], _ = outcomes(d[t], p, t)
            raw_p[a] = np.array(
                [[[r["probs"] for r in d[t][f"{m}_{s}"]] for s in (0, 1)] for m in (x, z)]
            )
        v = bank(p, (x, y, z), raw_p, pick)
        for a, k in v.scores.items():
            np.testing.assert_array_equal(v.scored(k), correct[a])
        result[t] = v
    return result, proof


def offset_bank(records):
    assert len(records) == 2
    mapped = {}
    for j, (t, p) in enumerate(records.items()):
        pos, neg = AB[:: 1 - 2 * j]
        mapped[t] = fit_offsets(p.scores[neg], p.scores[pos])
    return mapped


def analysis(records, offsets=None):
    local = offset_bank(records)
    if offsets is None:
        offsets = local
    pooled_first = 0.0
    pooled_second = 0.0
    shared_shift = 0.0
    for j, t in enumerate(records):
        q = offsets[t]
        pooled_first += 0.5 * q["negative" if j else "positive"]
        pooled_second += 0.5 * q["positive" if j else "negative"]
        shared_shift += (0.5 - j) * q["delta"]
    result = {}
    for j, (t, p) in enumerate(records.items()):
        pos, neg = AB[:: 1 - 2 * j]
        offset = offsets[t]
        data = decompose(p, pos, neg, offset["delta"])
        transfer = forecast(p, pos, neg, offset, shared_shift * (1 - 2 * j))
        corrected = {
            a: policies(
                p, a, offset["positive" if a == pos else "negative"], (pooled_first, pooled_second)[k]
            )
            for k, a in enumerate(AB)
        }
        result[t] = dict(
            pos=pos, summary=data, forecasts=transfer, adjust=corrected, source=offset, local=local[t]
        )
        v = data["new"]
        print(
            t,
            pos,
            "offset, constant, even, C rank, symmetric",
            *[
                round(k, 3) if k is not None else None
                for k in (v["shift"], v["constant"], v["even"], v["content_rank"], v["fit_joint"])
            ],
            "predict",
            *[round(transfer[k]["constant"]["agree"], 1) for k in transfer],
            "gain",
            *[round(transfer[k]["improvement"], 1) for k in transfer],
        )
    return result


def doses(records, revealed=False):
    forecast_ = {}
    for j, (t, p) in enumerate(records.items()):
        pos, neg = AB[:: 1 - 2 * j]
        forecast_[t] = {}
        for amount in (6, 28):
            v = forecast_dose(p, pos, neg, amount)
            if revealed:
                after, before = ("p", "m")[:: 1 - 2 * j]
                high, low = (p.scores[q + str(amount)] for q in (after, before))
                v["observed"] = response(p, high, low)
            forecast_[t][str(amount)] = v
    return forecast_


def run(section, reader, seed):
    if section in ("bird", "lcb"):
        records, proof = format_banks(section, reader, seed)
    else:
        records, proof = dual_banks(reader, seed, section)
    path = OUT / f"{section}_{reader}_{seed}.json"
    report = dict(section=section, reader=reader, seed=seed, plan=sha256_file(PLAN), proof=proof)
    if section in ("anchors", "dose"):
        if section == "dose":
            lock = load_json(OUT / f"anchors_{reader}_{seed}.json")
            assert lock["plan"] == report["plan"]
            assert all(proof[k] == p for k, p in lock["proof"].items())
            assert doses(records) == lock["predictions"]
        report["predictions"] = doses(records, section == "dose")
        print(reader, seed, section, "weak predictions on new")
        for k, cols in report["predictions"].items():
            print(
                k,
                {
                    v: round(item["new_slot"], 2)
                    for v, item in cols["6"].items()
                    if isinstance(item, dict)
                },
            )
    else:
        report["cells"] = analysis(records)
    if path.exists() and section == "anchors":
        assert load_json(path) == report
    else:
        save_json(path, report, overwrite=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("section", choices=("bird", "lcb", "dual", "anchors", "dose"))
    ap.add_argument("reader", choices=("qwen3", "o37"))
    ap.add_argument("seed", type=int)
    run(**vars(ap.parse_args()))
