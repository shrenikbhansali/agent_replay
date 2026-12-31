"""Verify the sharp GPQA ordering guarantee with Python 3.10+ and two public files.

No optimizer or third-party package is used for verification. The optional
--encode mode requires NumPy to import a newly discovered local witness.
"""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import permutations, product
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

PINS = {
    "data.zip": (
        "https://huggingface.co/datasets/lmarena-ai/ppe-result-data/resolve/"
        "e12638f5e3751057068947cae94afa75a6511cbe/data.zip",
        "2eaafe748c193139675888f94a7e10537bb165b2b700c51f9521255163c2ed4d",
    ),
    "board.json": (
        "https://huggingface.co/spaces/lmarena-ai/preference-proxy-evaluations/resolve/"
        "ebb58d8d8e5927d6ca61e5a381d8ba8d9dcef9a8/results.json",
        "ae28c2edf5bc9e0585cbc70ceabfca822bddc3b3de5cdd2f6ae4e8900160e43c",
    ),
}
DEFAULT = Path(__file__).parent / "evidence/gpqa_certificate.json"
VERSION = "gpqa-credit-ordinals-v1"
MODELS, ROWS, PAIRS = 13, 512, 5
INITIAL = 139


class Invalid(ValueError):
    pass


def require(condition, reason):
    if not condition:
        raise Invalid(reason)


def digest(stream, target=None):
    h = sha256()
    for chunk in iter(lambda: stream.read(1 << 20), b""):
        h.update(chunk)
        if target is not None:
            target.write(chunk)
    return h.hexdigest()


def pinned(store, download=False):
    for filename, (url, expected) in PINS.items():
        path = store / filename
        if download and not path.exists():
            store.mkdir(parents=True, exist_ok=True, mode=0o700)
            with NamedTemporaryFile(dir=store) as temp:
                with urlopen(url, timeout=180) as stream:
                    require(digest(stream, temp) == expected, "download digest")
                temp.flush()
                os.link(temp.name, path)  # Do not clobber a file installed concurrently.
        with path.open("rb") as stream:
            require(digest(stream) == expected, "source digest for " + filename)


def public_panel(store, download=False):
    """Read only pinned GPQA JSON members. Compare row keys, labels and placements."""
    pinned(store, download)
    task = "gpqa_best_of_k"
    board = json.loads((store / "board.json").read_bytes())[task]
    files = sorted(k for k in board if k.endswith(".json")
                   and Path(k).stem != "NaiveVerbosityModel")
    require(len(files) == MODELS, "model coverage")
    design, columns, errors = None, [], 0
    with ZipFile(store / "data.zip") as archive:
        for member in files:
            records = json.loads(archive.read(member))
            records.sort(key=lambda r: (r["question_id"], r["model_name"]))
            current = [(r["question_id"], r["model_name"], r["scores"],
                        r["sampled_conflict_pairs"]) for r in records]
            require(len(current) == len({x[:2] for x in current}) == ROWS, "row keys")
            if design is None:
                design = current
            require(current == design, "cross-model alignment")
            column = [[r[f"score_{i}"] for i in range(1, 33)] for r in records]
            del records
            present = [a for v in column for a in v if a != "$ERROR$"]
            require(present and all(type(a) in (int, float) and math.isfinite(a)
                                    for a in present), "scalar score")
            fill = min(present)
            errors += 32 * ROWS - len(present)
            columns.append([[fill if a == "$ERROR$" else a for a in v] for v in column])
    require(errors == 4, "error handling")
    target = [board[k]["all"]["accuracy"] for k in files]
    return [(labels, pairs, scores) for (_, _, labels, pairs), scores
            in zip(design, zip(*columns, strict=True), strict=True)], target


def alternatives(labels, pairs):
    """Permute the two side groups separately. Collapse repeated slot labelings."""
    require(len(labels) == 32 and all(type(y) is bool for y in labels), "labels")
    require(len(pairs) == PAIRS, "pair count")
    good, bad, side = [], [], []
    for i, j in pairs:
        require(0 <= i < 32 and 0 <= j < 32 and labels[i] != labels[j], "pair")
        good.append(i if labels[i] else j)
        bad.append(j if labels[i] else i)
        side.append(labels[i])

    def profile(v):
        # Since good always passes, (good, bad) ignores display order.
        return sorted(Counter(zip(good, v, strict=True)).values())

    groups = [[i for i, left in enumerate(side) if left == s] for s in (False, True)]
    perms = [set(permutations(bad[i] for i in group)) for group in groups]
    before = profile(bad)
    legal = set()
    for pieces in product(*perms):
        vector = [None] * PAIRS
        for indices, perm in zip(groups, pieces, strict=True):
            for i, j in zip(indices, perm, strict=True):
                vector[i] = j
        if profile(vector) == before:
            legal.add(tuple(vector))
    require(tuple(bad) in legal, "released assignment")
    return good, tuple(bad), side, legal


def row_table(labels, pairs, scores):
    good, original, side, legal = alternatives(labels, pairs)

    def credits(bad):
        # A scalar tie selects the answer displayed on the right.
        return tuple(sum(col[i] > col[j] if first else col[i] >= col[j]
                         for i, j, first in zip(good, bad, side, strict=True))
                     for col in scores)

    return original, {option: credits(option) for option in legal}


def tables(panel, target):
    entries = [row_table(*row) for row in panel]
    require(len(entries) == ROWS and sum(len(d) for _, d in entries) == 9550,
            "assignment enumeration")
    totals = [sum(d[old][m] for old, d in entries) for m in range(MODELS)]
    require(all(abs(n / (ROWS * PAIRS) - p) < 1e-10
                for n, p in zip(totals, target, strict=True)), "released accuracies")
    return [table for _, table in entries]


def supports(tables):
    # An integer ordinal selects a vector of *joint* credits. Alternative
    # assignments with identical vectors are interchangeable for existence.
    return [tuple(sorted(set(d.values()))) for d in tables]


def owner(before, after):
    change = [b - a for a, b in zip(before, after, strict=True)]
    shift = min(change)
    require(change.count(shift) == MODELS - 1 and max(change) == shift + 1,
            "switch effect")
    return change.index(shift + 1)


def sum_rows(rows, ordinals):
    return list(map(sum, zip(*(r[i] for r, i in zip(rows, ordinals, strict=True)),
                             strict=True)))


def check_base(rows, leader, record):
    require(type(record) is dict and set(record) == {"base", "switch"}, "record fields")
    base, alt = record["base"], record["switch"]
    require(all(type(x) is list and len(x) == ROWS for x in [base, alt]), "record size")
    supply = [[] for _ in range(MODELS)]
    # One alternate per row makes double allocation impossible by construction.
    for i, (r, b, a) in enumerate(zip(rows, base, alt, strict=True)):
        require(type(b) is int and 0 <= b < len(r), "base ordinal")
        require(type(a) is int and -1 <= a < len(r), "switch ordinal")
        if a != -1:
            supply[owner(r[b], r[a])].append(i)
    totals = sum_rows(rows, base)
    for m in range(MODELS):
        require(totals[leader] - totals[m] == (0 if leader == m else INITIAL),
                "base gaps")
        require(len(supply[m]) == (0 if leader == m else MODELS - 2), "switch supply")
    return supply


def instantiate(rows, record, supply, order):
    """Choose actual row credits, sum them afresh and check all adjacent gaps."""
    selected = record["base"].copy()
    for k, m in enumerate(reversed(order[1:])):
        for i in supply[m][:k]:
            selected[i] = record["switch"][i]
    totals = sum_rows(rows, selected)
    gaps = [totals[a] - totals[b] for a, b in zip(order, order[1:])]
    require(gaps == [INITIAL - MODELS + 2] + [1] * (MODELS - 2), "instantiation")
    return gaps


def verify(rows, certificate, order=None):
    require(len(rows) == ROWS, "panel size")
    rows = sorted(rows)
    require(type(certificate) is dict and set(certificate) == {"format", "leaders"}
            and certificate["format"] == VERSION, "format")
    records = certificate["leaders"]
    require(type(records) is list and len(records) == MODELS, "leader coverage")
    if order is not None:
        require(all(type(x) is int for x in order) and sorted(order) == list(range(MODELS)),
                "permutation")
    shifted = 0
    for leader, record in enumerate(records):
        supply = check_base(rows, leader, record)
        # No beneficiary is the leader, so this coordinate measures the common shift.
        shifted += sum(a >= 0 and r[b][leader] != r[a][leader]
                       for r, b, a in zip(rows, record["base"], record["switch"], strict=True))
        cyclic = [(leader + i) % MODELS for i in range(MODELS)]
        instantiate(rows, record, supply, cyclic)
        if order is not None and leader == order[0]:
            instantiate(rows, record, supply, order)
    # For any requested first and last, the last must trail the runner-up
    # by at least 11 integer units. Find the tightest such ordered pair.
    limit = min(sum(max(v[a] - v[b] for v in r) for r in rows)
                for a, b in permutations(range(MODELS), 2))
    require(limit == INITIAL, "sharpness")
    return dict(rows=ROWS, decisions=PAIRS * ROWS, bases=MODELS,
                switches_per_base=(MODELS - 1) * (MODELS - 2),
                common_shift_switches=shifted, joint_credit_vectors=sum(map(len, rows)),
                strict_orders=math.factorial(MODELS), endpoint=limit,
                sharp_lead=INITIAL - MODELS + 2, requested_order_checked=order is not None)


def encode(tables, private):
    """Optional import of a local search result. Publish credit ordinals only."""
    import numpy as np

    rows = supports(tables)
    indices = sorted(range(ROWS), key=rows.__getitem__)
    with np.load(private, allow_pickle=False) as source:
        bases, changes = source["base"], source["switches"]
    require(bases.shape == (MODELS, ROWS, PAIRS) and changes.shape ==
            (MODELS, (MODELS - 1) * (MODELS - 2), PAIRS + 2), "private shapes")
    require(bases.dtype.kind == changes.dtype.kind == "i", "private types")
    records = []
    for base, switches in zip(bases.tolist(), changes.tolist(), strict=True):
        ordinals = [rows[i].index(tables[i][tuple(b)]) for i, b in enumerate(base)]
        alternate = [-1] * ROWS
        for i, m, *vector in switches:
            require(0 <= i < ROWS and alternate[i] == -1, "private row reuse")
            new = tables[i][tuple(vector)]
            require(owner(rows[i][ordinals[i]], new) == m, "private beneficiary")
            alternate[i] = rows[i].index(new)
        records.append(dict(base=[ordinals[i] for i in indices],
                            switch=[alternate[i] for i in indices]))
    certificate = dict(format=VERSION, leaders=records)
    verify(rows, certificate)
    return certificate


def distinct(pairs):
    data = dict(pairs)
    require(len(data) == len(pairs), "duplicate JSON key")
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("store", type=Path, help="directory containing data.zip and board.json")
    p.add_argument("--download", action="store_true", help="fetch missing pinned inputs")
    p.add_argument("--certificate", type=Path, default=DEFAULT)
    p.add_argument("--order", type=int, nargs=MODELS, metavar="INDEX")
    p.add_argument("--encode", type=Path, help="import a local witness to a NEW --certificate")
    args = p.parse_args()
    source = tables(*public_panel(args.store, args.download))
    if args.encode:
        cert = encode(source, args.encode)
        with args.certificate.open("x") as f:
            json.dump(cert, f, separators=(",", ":"))
            f.write("\n")
    cert = json.loads(args.certificate.read_bytes(), object_pairs_hook=distinct)
    result = verify(supports(source), cert, args.order)
    result["legal_assignments"] = sum(map(len, source))
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Verification failed. {exc}") from None
