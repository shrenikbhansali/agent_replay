"""Independent descriptive check of the frozen predictions and outcomes.

Run 'python forecast_check.py sequences.zip out/forecast-new.json'. Use integer order contrasts
on binary question grades. Leave out one judge at a time without refitting
the four-judge common forecast or its competitors. This sensitivity analysis
was added after reading the first fit. It does not change the decision rule.
"""

import json
from io import BytesIO
from itertools import combinations
from pathlib import Path
from statistics import mean
from zipfile import ZipFile
import numpy as np

READERS = ("o37", "qwen3")
N = dict(gsm=247, svamp=181, tab=496)
CODES = ("scaled", "common", "observed", "zero", "full")
TARGETS = ("value", "wrong")


def outcomes(z, models):
    scores = {}
    for t, count in N.items():
        a = z[t]
        n = a.shape[1]
        assert n in (1, 3)
        assert a.shape == (count, n, 4, 2, 2, 2, 2) and np.isin(a, [0, 1]).all()
        total = a.sum(axis=(0, 1), dtype=np.int64)
        for j, m in enumerate(models):
            for r, s in enumerate(READERS):
                for i, k in enumerate(TARGETS):
                    ab, ba = total[j, r, :, i, :]
                    v = int(ab[0]) - int(ab[1]) - int(ba[0]) + int(ba[1])
                    scores[(m, s, t, k)] = (1 if i == 0 else -1) * 50 * v / (n * count)
    return scores


def compare(record, predictions, original=None):
    judges = predictions["held"]
    assert len(judges) == len(set(judges)) == 4
    scores = {}
    highest = {}
    for e in TARGETS:
        pairs = {}
        for m in judges:
            for r in READERS:
                for t in N:
                    key = "/".join((m, r, t))
                    p = predictions["forecasts"][key + "/" + e]
                    current = record["panels"][key][e]
                    assert current["expected"] == p
                    y = current["H"]["mean"]
                    if original is not None:
                        assert abs(original[m, r, t, e] - y) < 1e-9
                    pairs[m, r, t] = (y, p)
        worst = max(pairs, key=lambda x: abs(pairs[x][0] - pairs[x][1]["scaled"]))
        highest[e] = (*worst, pairs[worst][1]["scaled"], pairs[worst][0])
        for omit in (None, *judges):
            cells = [(y, p) for (m, _, _), (y, p) in pairs.items() if m != omit]
            errs = {c: mean(abs(y - p[c]) for y, p in cells) for c in CODES}
            votes = []
            for a, b in combinations([m for m in judges if m != omit], 2):
                for r in READERS:
                    for t in N:
                        va, ha = pairs[a, r, t]
                        vb, hb = pairs[b, r, t]
                        true = round(va - vb, 10)
                        pred = round(ha["scaled"] - hb["scaled"], 10)
                        votes.append(
                            0.5
                            if not true or not pred
                            else float((true > 0) == (pred > 0))
                        )
            assert len(cells) == (24 if omit is None else 18)
            assert len(votes) == (36 if omit is None else 18)
            if omit is None:
                expected = record["tests"][e]["results"]["combined"]
                for code, value in errs.items():
                    assert abs(value - expected[code]["mae"]["mean"]) < 1e-9
                assert abs(mean(votes) - expected["scaled"]["ranking"]["mean"]) < 1e-9
            scores[omit, e] = (errs["scaled"], errs["common"], 100 * mean(votes))
    return scores, highest


def verify(record, predictions, archive):
    with ZipFile(archive) as z:
        assert json.loads(z.read("forecasts.json")) == predictions
        with np.load(BytesIO(z.read("forecast-new.npz")), allow_pickle=False) as arr:
            assert arr["gsm"].shape[1] == record["fits"]
            return compare(record, predictions, outcomes(arr, predictions["held"]))


if __name__ == "__main__":
    from argparse import ArgumentParser

    ap = ArgumentParser(description=__doc__)
    ap.add_argument("archive", type=Path)
    ap.add_argument(
        "report",
        type=Path,
        help="forecast-new.json emitted by sequence_check.py --write",
    )
    args = ap.parse_args()
    with ZipFile(args.archive) as z:
        doc = json.loads(z.read("forecasts.json"))
    comparisons, worst = verify(json.loads(args.report.read_text()), doc, args.archive)
    print("Omit, outcome, MAE, common MAE, pairwise agreement (%)")
    for key, v in comparisons.items():
        print(*key, *[round(x, 3) for x in v])
    print("Largest absolute misses", worst)
