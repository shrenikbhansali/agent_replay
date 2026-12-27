"""Recount both public choices at once. Reads only audited score summaries and pair indices.

The first panel checks the original contrast against an independent midrank
calculation. Joint reconstruction with a reference and all sign-confidence
comparisons are exploratory. No fitted calibration or row-level release.
"""

import argparse
from math import ceil, sqrt

import numpy as np
from tiebench import load_json, save_json, sha256_file
from . import RUN, REPORT

FOLDER = REPORT / "fine/fp16"
SOURCE = FOLDER / "sibling_all.json"
BANK = REPORT / "sibling/enrollment.json"


def statistics(y, group):
    """Keep pair weights and cluster the standard error on question."""
    groups, ix = np.unique(group, return_inverse=True)
    n = len(groups)
    assert len(y) == len(group) and len(y) and np.isfinite(y).all()
    rate = float(np.mean(y))
    s = np.bincount(ix, weights=y - rate)
    err = sqrt(n / (n - 1) * s.dot(s)) / len(y) if n > 1 else None
    return dict(n=len(y), prompts=n, mean=rate, se=err)


def detect(value, conflict):
    """Midranks with ties and an integer review budget, split proportionally."""
    assert value.shape == conflict.shape and np.isfinite(value).all()
    assert conflict.dtype == bool and 0 < conflict.sum() < len(conflict)
    n, p = len(conflict), int(conflict.sum())
    v, ix, cnt = np.unique(value, return_inverse=True, return_counts=True)
    rank = np.cumsum(cnt) - (cnt - 1) * 0.5
    hits = float(rank[ix[conflict]].sum() - p * (p + 1) / 2)
    k = ceil(n / 10)
    extra = np.cumsum(cnt[::-1]) - k
    cut = v[::-1][extra >= 0][0]
    prior = value > cut
    left = k - int(prior.sum())
    found = float(conflict[prior].sum() + left * conflict[value == cut].mean())
    return dict(auc=hits / (p * (n - p)), budget=k, found=found, purity=found / k)


def joint(m, o, conflict, groups):
    """Both gaps aligned by the answer preferred by Mean. Crossings are antisymmetric."""
    assert len(m) == len(o) == len(groups) == len(conflict)
    assert np.isfinite(m).all() and np.isfinite(o).all() and conflict.dtype == bool
    s = np.where(conflict, -1, 1)
    a, b = (1.0 + np.sign(m)) / 2, (1.0 + s * np.sign(o)) / 2
    dual = a * b
    opposed = (1 - np.sign(m) * np.sign(o)) * 0.5
    confidence = -np.sign(m) * np.sign(o) * np.minimum(abs(m), abs(o))
    assert np.allclose(2 * confidence, abs(m - o) - abs(m + o))
    panels = {}
    for tag, idx in {
        "all": np.ones(len(m), bool),
        "opposed": conflict,
        "aligned": ~conflict,
    }.items():
        panels[tag] = dict(
            both=statistics(dual[idx], groups[idx]),
            neither=float(((1 - a[idx]) * (1 - b[idx])).sum()),
            count=float(dual[idx].sum()),
            mean=float(a[idx].sum()),
            overall=float(b[idx].sum()),
            predict_opposed=float(opposed[idx].sum()),
            any_ties=int(((m[idx] == 0) | (o[idx] == 0)).sum()),
        )
    return dict(panels=panels, threshold_free=detect(confidence, conflict))


def inputs():
    r = load_json(SOURCE)
    assert r["enrollment"] == sha256_file(BANK)
    b = load_json(BANK)

    def col(area, name):
        loc = RUN / "sibling/inputs" / (name + ".npy")
        assert b[area][name] == sha256_file(loc)
        return np.load(loc, allow_pickle=False)

    ids, qs = {}, col("arr", "query")
    for k in b["panels"]:
        p = col("panels", k)
        assert p.min() >= 0 and p.max() < len(qs) and p.shape[1] == 2
        i, j = p.T
        assert (i != j).all() and np.array_equal(qs[i], qs[j])
        ids[k] = p
    scores = {}
    for name, cfg in r["inputs"].items():
        root = RUN / "fine/fp16" / name / "sibling"
        path = root / "complete.json"
        obj = load_json(path)
        assert (
            sha256_file(path)
            == cfg["digest"]
            == load_json(root / "checked.json")["digest"]
        )
        assert (
            obj["config"]["bank"] == r["enrollment"]
            and obj["config"]["subject"] == name
        )
        assert all(obj[t + "_test"]["valid"] for t in ("anchor", "float32"))
        assert obj["digest"] == sha256_file(root / "scores.npy")
        a = np.load(root / "scores.npy", allow_pickle=False)
        assert (
            a.shape == (len(qs), 2) and a.dtype == np.float64 and np.isfinite(a).all()
        )
        scores[name] = a[:, 0] + a[:, 1]
    return r, ids, scores, qs, col("extra", "length")


def run():
    r, ids, scores, qs, ln = inputs()
    i, j = np.vstack([ids["conflict"], ids["same"]]).T
    flip = np.arange(len(i)) < len(ids["conflict"])
    g = qs[i]
    gap = {k: s[i] - s[j] for k, s in scores.items()}
    m, o = gap["mean"], gap["overall"]
    result = dict(program=sha256_file(__file__), source=sha256_file(SOURCE))
    delta = m - o
    out = detect(abs(delta), flip)
    assert (
        abs(out["auc"] - r["detection"]["total"]["results"]["absolute"]["auc"]) < 1e-11
    )
    result["detection"] = out
    a, b = ln.T
    direction = {}
    for tag, mask in dict(
        all=a > 0,
        near=abs(a - b) * 10 <= np.maximum(a, b),
        same=a == b,
        short=a < b,
        long=a > b,
    ).items():
        z = delta[flip][mask]
        v = r["panels"]["conflict"]["total"]["difference"][tag]["accuracy"]
        count = int((z > 0).sum())
        ties = int((z == 0).sum())
        assert len(z) == v["rows"] == v["prompts"]
        assert abs(v["mean"] * len(z) - count - ties / 2) < 1e-7
        direction[tag] = dict(n=len(z), correct=count, ties=ties)
    result["direction"] = direction
    result["joint"] = {
        tag: joint(m - ref, o - ref, flip, g)
        for tag, ref in [
            ("base", gap["base"]),
            ("native", 0.0),
            ("prm", gap["prm"]),
            ("help", gap["help"]),
        ]
    }
    other = {}
    for k, p in ids.items():
        if "_" not in k:
            continue
        _, side = k.split("_")
        i, j = p.T if side != "negative" else p[:, ::-1].T
        check = {}
        for name in scores:
            if name == "base":
                continue
            z = (scores[name][i] - scores[name][j]) - (
                scores["base"][i] - scores["base"][j]
            )
            w = int((z > 0).sum())
            ties = int((z == 0).sum())
            orig = r["panels"][k]["total"]["models"][name]["all"]["accuracy"]
            assert abs(orig["row_mean"] * len(i) - w - ties / 2) < 1e-7
            totals = {}
            for g0, gap0 in zip(qs[i], z, strict=True):
                totals.setdefault(int(g0), []).append((1 + np.sign(gap0)) / 2)
            macro = sum(sum(v) / len(v) for v in totals.values()) / len(totals)
            assert len(totals) == orig["prompts"] and abs(orig["mean"] - macro) < 1e-11
            check[name] = dict(n=len(i), correct=w, ties=ties)
        other[k] = check
    result["equal_grades"] = other
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = FOLDER / "joint_labels.json"
    value = run()
    if args.check or path.exists():
        assert value == load_json(path)
    else:
        save_json(path, value)
    for k, v in value["joint"].items():
        print(k, v["panels"]["all"]["count"], v["threshold_free"])
