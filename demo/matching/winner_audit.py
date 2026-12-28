"""Cross-check the legal supports, score tables and equality cases.

This path enumerates all 120 permutations rather than only within-side orders.
The quota decoder and the data parser are shared with the standalone checker.
"""

from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction as Q
from hashlib import sha256
from pathlib import Path
from math import lcm
import json

import numpy as np

import audit_gpqa
import match
import ppe
from balanced_files import columns
from dependence import compact, merge, expectation


def compare(data):
    controls = audit_gpqa.prepare(data)
    z = match.support(data["y"], data["original"])
    assert np.isfinite(data["scores"][:, :, :13]).all()
    tied = np.zeros(13, dtype=int)
    base = np.zeros(13, dtype=int)
    tables = []
    law = sha256()
    for i, (good, bad, left, points) in enumerate(controls):
        assert sorted(points) == z["main"][i]
        assert (
            good == tuple(z["correct"][i])
            and bad == tuple(z["wrong"][i])
            and left == tuple(z["left"][i])
        )
        scores = data["scores"][i, :, :13]
        gt = scores[np.array(good)]
        options = np.array(sorted(points))
        lt = scores[options]
        tied += (gt == scores[np.array(bad)]).sum(axis=0)
        calc = np.where(np.asarray(left)[None, :, None], gt > lt, lt <= gt).sum(axis=1)
        assert np.array_equal(calc, np.stack([points[tuple(o)] for o in options]))
        base += points[bad]
        tables.append(calc)
        law.update(
            json.dumps(
                [
                    i,
                    list(map(int, good)),
                    list(map(bool, left)),
                    options.tolist(),
                    calc.tolist(),
                ],
                separators=(",", ":"),
            ).encode()
        )
    order = np.argsort(-base)
    assert base[order[0]] > base[order[1]] > base[order[2]]
    return tables, base.tolist(), tied.tolist(), law.hexdigest()


def equality(z, champ, target, k, rec):
    p = Q(rec["p"])
    assert 0 <= p < 1 and target != champ
    d = lcm(
        p.denominator,
        *(len(row) for row in z),
        *(Q(s["mass"]).denominator for s in rec["schedules"]),
    )
    assert 0 < d < 2**50
    remaining = [np.full(len(row), d // len(row), dtype=np.int64) for row in z]
    delta = [r[:, target, None] - r for r in z]
    vals = [v[:, champ] for v in delta]
    thresholds = [int(np.sort(v)[::-1][int(p * len(v))]) for v in vals]
    assert sum(thresholds) < k
    gaps = sum(
        Q(sum(max(0, int(u) - c) for u in v), len(v))
        for v, c in zip(vals, thresholds, strict=True)
    )
    assert p * (k - sum(thresholds)) == gaps
    for s in rec["schedules"]:
        each = int(Q(s["mass"]) * d)
        assert each > 0 and Q(each, d) == Q(s["mass"])
        mat = columns(delta, [np.array(v, dtype=np.int64) for v in s["counts"]], champ)
        assert (
            mat.shape == (len(z), s["units"])
            and sha256(mat.tobytes()).hexdigest() == s["sha"]
        )
        totals = np.zeros((13, s["units"]), dtype=np.int32)
        for ix, chosen in enumerate(mat):
            r = delta[ix][chosen]
            assert r[:, champ].min() >= thresholds[ix]
            totals += r.T
            remaining[ix] -= each * np.bincount(chosen, minlength=len(z[ix]))
        assert np.all(totals[champ] == k)
        assert (
            np.all(totals[target] == 0) and np.delete(totals, target, axis=0).min() >= k
        )
    residual = {0: 1}
    normal = int((1 - p) * d)
    for v, r, c in zip(vals, remaining, thresholds, strict=True):
        assert r.min() >= 0 and r.sum() == normal
        assert v[r > 0].max() <= c
        by_score = Counter()
        for score, w in zip(v, r, strict=True):
            if w > 0:
                by_score[int(score)] += int(w)
        residual = merge(residual, compact(by_score))
    assert max(residual) <= sum(thresholds) < k
    mean = sum(Q(int(v.sum()), len(v)) for v in vals)
    losing = expectation(residual)
    assert p * k + (1 - p) * losing == mean
    return dict(
        probability=str(p),
        mean=str(mean),
        mean_rest=str(losing),
        ceiling_rest=sum(thresholds),
        under_product=[min(residual), max(residual)],
        residual_hist={
            str(x): float(Q(n, sum(residual.values()))) for x, n in residual.items()
        },
    )


def audit(root, task, cert, where):
    data, meta = ppe.load(root, task)
    z, totals, ties, fingerprint = compare(data)
    info = cert["info"]
    assert totals == info["decisions"] and info["names"] == meta["models"][:13]
    champion, runner = info["leader"], info["runner"]
    assert list(map(int, np.argsort(-np.array(totals))[:2])) == [champion, runner]
    cases = {}
    for key, check in cert["tests"].items():
        t, b, k = key.rsplit("_", 2)
        b, k = int(b), int(k)
        assert t == task
        f = where / (key + ".json")
        rec = json.loads(f.read_bytes())
        res = equality(z, champion, b, k, rec)
        assert check["probability"] == res["probability"]
        assert check["bound"]["denominator"] == k - res["ceiling_rest"]
        if b != runner or k != 1:
            del res["residual_hist"]
        cases[key] = dict(res, source=sha256(f.read_bytes()).hexdigest())
    return dict(
        law=fingerprint, tied=ties, rows=len(z), options=sum(map(len, z)), tests=cases
    )


if __name__ == "__main__":
    assert __debug__
    a = ArgumentParser(description=__doc__)
    a.add_argument("root", type=Path)
    a.add_argument("results", type=Path)
    a.add_argument("output", type=Path)
    a.add_argument("--folder", type=Path, default=Path(__file__).parent / "winners")
    args = a.parse_args()
    out = {}
    for name, cert in json.loads(args.results.read_bytes()).items():
        item = audit(args.root, name, cert, args.folder)
        out[name] = item
        print(
            "Agreement",
            name,
            item["options"],
            "options",
            len(item["tests"]),
            "certificates",
            flush=True,
        )
    if not args.output.exists():
        with args.output.open("x") as f:
            json.dump(out, f, sort_keys=True, indent=2)
            f.write("\n")
    assert out == json.loads(args.output.read_bytes())
