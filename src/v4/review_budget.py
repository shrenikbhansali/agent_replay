"""Does a preference label audit survive the presence of unpaired responses?"""

import sys
import numpy as np
from tiebench import load_json, save_json, sha256_file
from . import ROOT, sibling_counts as sc

sys.path.insert(0, str(ROOT / "demo/preference"))
import review

PROTOCOL = "3f4a4d5be29136afe044a8e7182b28c900973b728d37a741f0f8013cbb560132"
RATES = (0.001, 0.01, 0.05, 0.1, 0.2, 0.5)


def select(panels):
    """Orient each labeled pair in *token index* order, then erase all orientation metadata."""
    truth = {}
    inactive = set()
    for key in ("conflict", "same"):
        for i, j in panels[key]:
            pair = min(i, j), max(i, j)
            assert pair not in truth
            y = int(i > j)
            truth[pair] = (y, 1 - y if key == "conflict" else y)
    pos = len(truth)
    for k, records in panels.items():
        if k in ("conflict", "same"):
            continue
        for x, y in records:
            pair = min(x, y), max(x, y)
            assert truth.setdefault(pair, None) is None
            if k.endswith("unused"):
                inactive.add(pair)
    keys = sorted(truth)
    pairs = np.array(keys, int)
    included = np.array([truth[k] is not None for k in keys])
    assert included.sum() == pos
    unused = np.array([k in inactive for k in keys])
    return pairs, included, unused, [truth[k] for k in keys]


def point_estimate(which, flip, groups, threshold):
    n = len(which)
    hits = int(flip[which].sum())
    found = int(which.sum())
    pos = int(flip.sum())
    tpr = hits / pos
    fpr = (found - hits) / (n - pos)
    assert pos > 0 and found > 0
    p = hits / found
    uniq, ix = np.unique(groups, return_inverse=True)
    influence = np.bincount(ix, weights=which * (flip.astype(float) - p))
    se = np.sqrt(np.dot(influence, influence) * len(uniq) / (len(uniq) - 1)) / found
    return dict(
        n=n,
        flagged=found,
        hits=hits,
        threshold=float(threshold),
        sensitivity=tpr,
        false_rate=fpr,
        precision=p,
        precision_se=float(se),
        prior_precision=[tpr * q / (tpr * q + fpr * (1 - q)) for q in RATES],
    )


def run():
    assert sha256_file(ROOT / "prereg/v4_review_budget.md") == PROTOCOL
    _, panels, values, q, _ = sc.inputs()
    pairs, both, unused, gold = select(panels)
    i, j = pairs.T
    assert np.array_equal(q[i], q[j])
    uq = q[i]
    u = {k: val[i] - val[j] for k, val in values.items()}
    known = np.array([False if v is None else v[0] != v[1] for v in gold])
    m, o = u["mean"], u["overall"]
    cut = np.sort(abs(m[both] - o[both]))[-1348]
    seq = {}
    for name, idx in [("shared", both), ("wide", np.ones(len(i), bool))]:
        n = int(idx.sum())
        k = np.flatnonzero(idx)
        goal = known[idx]
        counts = sorted({(n * x + 99) // 100 for x in (1, 5, 10, 20, 50, 100)} | {1348})
        result = {}
        for ref in ["difference", "base", "prm", "help", "raw"]:

            def records():
                for a in k:
                    z = dict(
                        id=str(a),
                        first=[float(x) for x in values["mean"][pairs[a]]],
                        second=[float(x) for x in values["overall"][pairs[a]]],
                    )
                    if ref in values:
                        z["reference"] = [float(x) for x in values[ref][pairs[a]]]
                    yield z

            ordered = review.rank(records(), "reference" if ref in values else ref)
            # An omitted probe can be absent from one or both releases. Only
            # opposite direct labels count as positives. No other target is inferred.
            truth = {str(a): gold[a] or (None, None) for a in k}
            stats = review.evaluate(ordered, truth, counts)
            if ref == "difference":
                z = np.abs(m - o)
                flags = z >= cut
                threshold = cut
                stats.pop("positive")
            else:
                x = u.get(ref, 0)
                z = -np.sign((m - x) * (o - x)) * np.minimum(abs(m - x), abs(o - x))
                flags = z > 0
                threshold = 0
            assert np.isfinite(z).all()
            delta = [abs(z[int(doc.id)] - doc.score) for doc in ordered]
            assert max(delta) < 1e-10
            pt = sc.detect(z[idx], goal)
            assert abs(pt["auc"] - stats["auc"]) < 1e-10
            close = stats["budgets"][str(pt["budget"])]
            assert abs(close["expected"] - pt["found"]) < 1e-8
            stats["operating"] = point_estimate(flags[idx], goal, uq[idx], threshold)
            if ref != "difference":
                assert stats["operating"]["hits"] == stats["positive"]["hits"]
                assert stats["operating"]["flagged"] == stats["positive"]["flagged"]
            stats["operating"]["extra_hits"] = int((flags & idx & ~both).sum())
            stats["operating"]["unused_hits"] = int((flags & idx & unused).sum())
            stats["operating"]["shared_false"] = int(
                (flags & idx & both & ~known).sum()
            )
            print(
                name,
                ref,
                "auc",
                round(pt["auc"], 4),
                "fixed",
                stats["budgets"]["1348"]["expected"],
                "precision",
                round(stats["operating"]["precision"], 4),
            )
            result[ref] = stats
        seq[name] = dict(
            views=result,
            pairs=n,
            prompts=len(set(uq[idx])),
            omissions=int((~both & idx).sum()),
            unused=int((unused & idx).sum()),
        )
    assert seq["shared"]["views"]["difference"]["budgets"]["1348"]["expected"] == 1330
    document = dict(
        protocol=PROTOCOL,
        inputs=sha256_file(sc.SOURCE),
        scoring=sha256_file(sc.__file__),
        code_sha=sha256_file(__file__),
        standalone=sha256_file(review.__file__),
        rates=list(RATES),
        count_before=sum(map(len, panels.values())),
        panels=seq,
    )
    path = sc.FOLDER / "review_budget.json"
    if path.exists():
        assert load_json(path) == document
    else:
        print(save_json(path, document))


if __name__ == "__main__":
    run()
