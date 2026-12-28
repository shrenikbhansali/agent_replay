"""Rebuild the single-coin example from the two unmodified PPE public files.

Deliberately independent of ppe.py, support routines, quota decoders, LP
search, switch estimators and Python pickles. No benchmark texts are printed.
"""

from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction as Q
from hashlib import sha256
from itertools import permutations
import json
from math import isfinite
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from second_probability import check

SOURCE = {
    "data.zip": "2eaafe748c193139675888f94a7e10537bb165b2b700c51f9521255163c2ed4d",
    "board.json": "ae28c2edf5bc9e0585cbc70ceabfca822bddc3b3de5cdd2f6ae4e8900160e43c",
}


def read(folder):
    for name, value in SOURCE.items():
        assert sha256((folder / name).read_bytes()).hexdigest() == value
    board = json.loads((folder / "board.json").read_text())["gpqa_best_of_k"]
    models = sorted(
        k for k in board if k.endswith(".json") and "NaiveVerbosityModel" not in k
    )
    assert len(models) == 13
    nick = [Path(name).stem for name in models]
    assert nick[10] == "internlm2-20b-reward" and nick[1] == "Athene-RM-70B"
    ref = None
    cols = []
    missing = []
    with ZipFile(folder / "data.zip") as files:
        for m, member in enumerate(models):
            objects = json.loads(files.read(member))
            table = sorted(objects, key=lambda o: (o["question_id"], o["model_name"]))
            assert (
                len(table)
                == len({(o["model_name"], o["question_id"]) for o in table})
                == 512
            )
            design = [
                (
                    o["model_name"],
                    o["question_id"],
                    o["scores"],
                    o["sampled_conflict_pairs"],
                )
                for o in table
            ]
            if ref is None:
                ref = design
            assert ref == design
            # Identify response columns by suffix. Response 1 is slot zero.
            raw = []
            for obj in table:
                keys = sorted(
                    (k for k in obj if k.startswith("score_") and k[6:].isdigit()),
                    key=lambda k: int(k[6:]),
                )
                assert keys == ["score_" + str(i) for i in range(1, 33)]
                raw.append([obj[k] for k in keys])
            seen = [a for row in raw for a in row if a != "$ERROR$"]
            assert all(type(a) in (int, float) and isfinite(a) for a in seen)
            fill = min(seen)
            for i, scores in enumerate(raw):
                for j, s in enumerate(scores):
                    if s == "$ERROR$":
                        shown = sum(j in pair for pair in design[i][3])
                        missing.append(
                            dict(
                                model=nick[m],
                                row=i,
                                slot=j,
                                shown=shown,
                                correct=design[i][2][j],
                                filled=fill,
                            )
                        )
                        scores[j] = fill
            cols.append(raw)
    assert len(missing) == 4
    published = [board[k]["all"]["accuracy"] for k in models]
    return nick, published, missing, ref, cols


def choices(truth, displayed):
    assert len(displayed) == 5 and len(truth) == 32
    assert all(type(x) is bool for x in truth)
    winner, loser, left = [], [], []
    for u, v in displayed:
        assert 0 <= u < 32 and 0 <= v < 32 and truth[u] != truth[v]
        left.append(truth[u])
        winner.append(u if truth[u] else v)
        loser.append(v if truth[u] else u)

    def features(options):
        repeats = Counter(zip(winner, options, strict=True))
        sides = Counter(zip(left, options, strict=True))
        return sorted(repeats.values()), sides

    reference = features(loser)
    allowed = sorted(z for z in set(permutations(loser)) if features(z) == reference)
    return winner, loser, left, allowed


def rebuild(folder):
    names, reference, errors, records, data = read(folder)
    rows, selected = [], []
    for r, (_, _, truth, displayed) in enumerate(records):
        best, old, side, allowed = choices(truth, displayed)
        slot = allowed.index(tuple(old))
        tab = []
        for perm in allowed:
            counts = []
            for model in data:
                column = model[r]
                count = 0
                for u, v, first in zip(best, perm, side, strict=True):
                    # A tied score always selects the right occurrence.
                    count += int(
                        column[u] > column[v] or (column[u] == column[v] and not first)
                    )
                counts.append(count)
            tab.append(counts)
        selected.append(slot)
        rows.append(np.asarray(tab, dtype=np.int64))
    totals = sum(v[k] for v, k in zip(rows, selected, strict=True))
    assert np.allclose(totals / 2560, reference, atol=1e-10, rtol=0)
    assert list(np.argsort(-totals)[:2]) == [1, 10]
    ids = np.array(selected, dtype=np.int64)
    assert len(rows) == 512 and sum(map(len, rows)) == 9550
    cert = dict(
        names=names,
        counts=totals.tolist(),
        errors=errors,
        rows=len(rows),
        options=sum(map(len, rows)),
    )
    return cert, rows, ids


def compare(path, rows, ids):
    with np.load(path, allow_pickle=False) as file:
        assert np.array_equal(file["sizes"], list(map(len, rows)))
        assert np.array_equal(file["options"], np.vstack(rows))
        assert np.array_equal(file["index"], ids)


def main():
    if not __debug__:
        raise SystemExit("Assertions must remain enabled.")
    p = ArgumentParser()
    p.add_argument("store", type=Path)
    p.add_argument("--verify-panel", type=Path)
    p.add_argument("--save", type=Path)
    args = p.parse_args()
    out, rows, ids = rebuild(args.store)
    if args.verify_panel:
        compare(args.verify_panel, rows, ids)
        print("The complete reference indices and anonymous credits match.")
    low, high = check(rows, 10)
    assert isinstance(low, Q) and isinstance(high, Q) and 0 < low <= high < 1
    out.update(
        interval=[int(low * 10**15), -((-high * 10**15) // 1)],
        scale=10**15,
        # Use binary integers to avoid Python's limit on decimal conversions.
        rational_hash=[
            sha256(("%x/%x" % (r.numerator, r.denominator)).encode()).hexdigest()
            for r in (low, high)
        ],
    )
    print(json.dumps(out, indent=2, sort_keys=True))
    if args.save:
        if not args.save.exists():
            args.save.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
        assert json.loads(args.save.read_text()) == out


if __name__ == "__main__":
    main()
