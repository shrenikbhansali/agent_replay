"""Verify the joint-judge arithmetic, optionally against full private inputs.

The public records give totals over groups of 64 rows. They cannot establish
individual grades, legal row choices, or that every option was considered.
With two original credit grids and the private choices, this script also
enumerates every legal opponent vector and recomputes all the group records.
"""

import argparse
from copy import deepcopy
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
import numpy as np
from audit_gpqa import Invalid, prepare, require
import ppe

HERE = Path(__file__).resolve().parent
TARGETS = {"gpqa": {"all": 88, "lead": 458}, "ifeval": {"all": 12, "lead": 67}}
MODELS = ["o37", "qwen3", "q314", "ms24", "gr8", "o332"]
ORDERS = np.array(list(permutations(range(6))), dtype=np.int64)
N, BLOCK = 512, 64


def ints(x, shape, low, high):
    a = np.asarray(x)
    require(a.dtype.kind in "iu" and a.shape == shape, "integer array")
    require(int(a.min()) >= low and int(a.max()) <= high, "integer range")
    return a.astype(np.int64)


def tables(source, credit):
    """Build legal options directly from raw pairs and original A/B grades."""
    require(credit.shape == (N, 5, 5, 2, 6), "grid shape")
    require(np.isin(credit, [0, 0.5, 1]).all(), "credit values")
    real = np.rint(2 * credit).astype(np.int64)
    rows = prepare(source)
    require(len(rows) == N, "workload size")
    result = []
    release = []
    for i, (good, bad, _, scores) in enumerate(rows):
        vectors = sorted(scores)
        # Repeat occurrences are identified by original slot, without
        # replacing them by arbitrary other responses with identical text.
        columns = np.array([[bad.index(t) for t in z] for z in vectors])
        primary = real[i, np.arange(5), columns].sum(axis=(1, 2))
        ref = np.array([scores[z] for z in vectors])
        edit = (np.array(vectors) != np.array(bad)).sum(1)
        summary = np.column_stack((primary, ref, edit > 0, edit))
        k = vectors.index(bad)
        require(summary[k, -1] == 0, "released opponents")
        result.append(summary)
        release.append(summary[k])
    return result, np.asarray(release)


def blocks(a):
    """Aggregate independently within eight groups before checking totals."""
    return a.reshape(N // BLOCK, BLOCK, -1).sum(1, dtype=np.int64)


def grouped(table, v):
    """No item assignments are returned."""
    idx = ints(v, (N,), 0, 119)
    n = np.array([len(s) for s in table])
    require((idx < n).all(), "unavailable assignment")
    offsets = np.cumsum(n) - n
    return blocks(np.vstack(table)[offsets + idx])


def multipliers(dual):
    order = ints(dual["order"], (6,), 0, 5)
    require(sorted(order) == list(range(6)), "dual order")
    # These limits keep every row aggregate product well within int64.
    w = ints(dual["gaps"], (5,), 0, 10**11)
    z = ints(dual["controls"], (13,), -(10**11), 10**11)
    a = np.zeros(6, dtype=np.int64)
    a[order[:-1]] += w
    a[order[1:]] -= w
    return np.r_[a, z]


def support(table, release, dual):
    """Use every alternative, never the list of selected witnesses only."""
    coef = multipliers(dual)
    out = []
    for choices, old in zip(table, release, strict=True):
        delta = choices[:, :19].copy()
        delta[:, 6:] -= old[6:19]
        out.append(max(delta @ coef))
    return blocks(np.array(out)).ravel().tolist()


def read_choices(folder, task, rule):
    g = TARGETS[task][rule]
    docs = {}
    for j in range(6):
        file = folder / f"{task}_{rule}_{g}_6_{j}.npz"
        with np.load(file, allow_pickle=False) as data:
            for k in data.files:
                require(int(k) not in docs, "duplicate selection")
                docs[int(k)] = ints(data[k], (N,), 0, 119)
    require(set(docs) == set(range(720)), "missing selection")
    return np.stack([docs[i] for i in range(720)])


def recompute(table, chosen):
    n = np.array([len(z) for z in table])
    require((chosen < n).all() and (chosen >= 0).all(), "unavailable assignment")
    flat = np.vstack(table)
    offsets = np.cumsum(n) - n
    return np.stack([blocks(flat[offsets + u]) for u in chosen])


def reference(source, models):
    data, meta = source
    require(meta["models"][:13] == models, "reference panel")
    released = []
    for _, bad, _, scores in prepare(data):
        released.append(scores[bad])
    return blocks(np.array(released))


def verify(task, doc, private=None):
    require(task in TARGETS and doc["task"] == task, "task")
    require(doc["judges"] == MODELS, "judge order")
    require(len(set(doc["references"])) == 13, "scalar panel")
    origin = ints(doc["baseline"], (8, 21), 0, 20 * BLOCK)
    require(
        (origin[:, 6:19] <= 5 * BLOCK).all() and not origin[:, 19:].any(), "baseline"
    )
    require(origin.sum(0)[:19].tolist() == doc["original"], "original scores")
    if private is not None:
        table, release, folder = private
        require(np.array_equal(blocks(release), origin), "released rows")
    require(set(doc["cases"]) == set(TARGETS[task]), "both objectives")
    for rule, target in TARGETS[task].items():
        group = doc["cases"][rule]
        require(group["target"] == target, "target")
        p = group["bound"]
        multipliers(p)
        support_values = ints(p["maxima"], (8,), -(10**16), 10**16)
        w = p["gaps"]
        den = w[0] if rule == "lead" else sum(w)
        num = sum(map(int, support_values)) - (sum(w) - den)
        require(den > 0 and den == p["denominator"], "scaling")
        require(
            num == p["numerator"] and num // den == target == p["upper"], "upper bound"
        )
        records = group["records"]
        require(len(records) == 720, "permutation count")
        require([x["order"] for x in records] == ORDERS.tolist(), "order coverage")
        agg = ints([x["parts"] for x in records], (720, 8, 21), 0, 20 * BLOCK)
        require((agg[:, :, 6:19] <= 5 * BLOCK).all(), "scalar block")
        changed, edits = agg[:, :, 19], agg[:, :, 20]
        require(
            (changed <= BLOCK).all()
            and (edits <= 5 * changed).all()
            and (edits >= 2 * changed).all(),
            "edits",
        )
        totals = agg.sum(1)
        require((totals[:, 6:19] == origin.sum(0)[6:19]).all(), "reference totals")
        scores = totals[:, :6]
        requested = np.take_along_axis(scores, ORDERS, axis=1)
        gaps = -np.diff(requested, axis=1)
        require((gaps >= 1).all(), "strict order")
        objective = gaps[:, 0] if rule == "lead" else gaps.min(1)
        require(int(objective.min()) == target, "guaranteed gap")
        require(scores.tolist() == [x["points"] for x in records], "declared points")
        require(gaps.tolist() == [x["gaps"] for x in records], "declared gaps")
        require(
            totals[:, 19:].tolist() == [x["edits"] for x in records], "declared edits"
        )
        # A necessary compatibility check, not a proof of row feasibility.
        for other in doc["cases"].values():
            d = other["bound"]
            a = agg[:, :, :19].copy()
            a[:, :, 6:] -= origin[:, 6:19]
            require(
                (
                    (a @ multipliers(d)) <= ints(d["maxima"], (8,), -(10**16), 10**16)
                ).all(),
                "dual dominance",
            )
        if private is not None:
            require(support(table, release, p) == p["maxima"], "row maxima")
            choices = read_choices(folder, task, rule)
            for i, v in enumerate(choices):
                sig = sha256(v.astype("<i8").tobytes()).hexdigest()
                require(sig == records[i]["selection"], "selection fingerprint")
            require(np.array_equal(agg, recompute(table, choices)), "row choices")
    return 1440


def negative(doc):
    """A wrong score, calibration change, missing order or altered bound must fail."""
    task = doc["task"]
    rejected = []
    for change in ("points", "reference", "coverage", "maximum", "weight", "edit"):
        trial = deepcopy(doc)
        z = trial["cases"]["all"]
        first = z["records"][0]
        if change == "points":
            first["points"][0] += 1
        elif change == "coverage":
            z["records"][-1] = first
        elif change == "maximum":
            z["bound"]["maxima"][0] += 1
        elif change == "weight":
            z["bound"]["gaps"][0] = -1
        elif change == "edit":
            first["parts"][0][19] = 65
        else:
            first["parts"][0][8] += 1
        try:
            verify(task, trial)
        except Invalid as e:
            rejected.append(str(e))
        else:
            raise RuntimeError("Missed deliberate error: " + change)
    return rejected


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=HERE)
    p.add_argument("--cache", type=Path, help="Public PPE archive directory")
    p.add_argument("--grids", type=Path, help="Local six-judge credit arrays")
    p.add_argument("--selections", type=Path, help="Local exact witnesses")
    p.add_argument("--negative", action="store_true")
    p.add_argument("--download", action="store_true")
    args = p.parse_args()
    if not __debug__:
        p.error("Keep Python assertions enabled")
    if (
        bool(args.grids) != bool(args.selections)
        or (args.download or args.grids)
        and not args.cache
    ):
        p.error(
            "Use --cache for public data. For full reconstruction add --grids and --selections together."
        )
    if args.cache:
        ppe.cache(args.cache, tuple(TARGETS), args.download)
    total = 0
    for task in TARGETS:
        doc = json.loads((args.folder / f"{task}_records.json").read_bytes())
        private = None
        if args.cache:
            source = ppe.load(args.cache, task)
            expected = reference(source, doc["references"])
            require(
                np.array_equal(expected, np.asarray(doc["baseline"])[:, 6:19]),
                "original references",
            )
            if args.grids:
                credits = np.load(args.grids / (task + ".npy"), allow_pickle=False)
                private = (*tables(source[0], credits), args.selections)
        total += verify(task, doc, private)
        print(task, "checked", TARGETS[task], "units out of 10240")
        if args.negative:
            print("Rejected deliberate errors", negative(doc))
    print(
        total,
        "sets of scores and four upper bounds, conditional on supplied block records",
    )
    if args.cache:
        print("Recomputed all original reference totals from the public archive")
    if args.grids:
        print(
            "Verified selections against every legal option and the supplied score grids"
        )
    else:
        print("Individual selections and original judge grades were not checked.")


if __name__ == "__main__":
    main()
