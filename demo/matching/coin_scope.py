"""Transfer and variance checks for a fixed two-thirds coin."""

from score_columns import signed
import argparse
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as Q
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

import single_switch as coin

P = coin.PRIMARY


def table(root, key):
    header = json.loads((root / "panels.json").read_text())[key]
    f = root / (key + ".npz")
    assert sha256(f.read_bytes()).hexdigest() == header["sha"]
    with np.load(f, allow_pickle=False) as data:
        return coin.read_rows(data, header), header


def tests(key, root, header):
    a, b = header["order"][:2]
    m = len(header["names"])
    for j in range(m):
        yield key, root, "own", j, j
    if key == "joint_gpqa":
        for group in ["repeat", "instruction"]:
            for j in range(m):
                yield key, root, group, j, j
    if key.endswith("_gpqa"):
        for j in range(m):
            if j != b:
                yield key, root, "proxy", b, j
        yield key, root, "binary", b, b
        for i in range(5):
            yield key, root, "position", b, i


def fits(grade, stat, b, a, den):
    grade = signed(grade)
    cut = [1, (den + 99) // 100, (den + 49) // 50]
    high, low = zip(*(coin.split(x, P) for x in stat), strict=True)
    m = grade[0].shape[1]
    pair = {}
    upfail = Q(0)
    for j in range(m):
        if j == b:
            continue
        x = [r[:, b] - r[:, j] for r in grade]
        mu, var, ok = coin.tails(x, high, cut)
        q, s, rest = coin.tails(x, low, cut)
        pair[j] = ok, rest
        means, variance = zip(*(coin.moment(k) for k in x), strict=True)
        assert P * mu + (1 - P) * q == sum(means)
        fail = var / (var + mu**2) if mu > 0 else Q(1)
        assert fail >= 1 - ok[0]
        upfail += fail
        if j == a:
            big = P * var + (1 - P) * s + P * (1 - P) * (mu - q) ** 2
            diff = dict(
                mean=str(sum(means)),
                high=str(mu),
                low=str(q),
                independent=str(sum(variance)),
                variance=str(big),
                conditional=str(var),
            )
    margins = {}
    for i, k in enumerate(cut):
        lower, h = Q(0), Q(0)
        for branch, w in [(0, P), (1, 1 - P)]:
            probs = [v[branch][i] for v in pair.values()]
            lower += w * max(Q(0), sum(probs) - len(probs) + 1)
            h += w * min(probs)
        v = P * pair[a][0][i] + (1 - P) * pair[a][1][i]
        assert lower <= h <= v
        margins[str(k)] = dict(
            all=coin.interval(lower, h),
            pair=coin.interval(v),
            majority="yes" if 2 * lower > 1 else "no" if 2 * h <= 1 else "open",
        )
    lower = P * max(Q(0), 1 - upfail)
    assert coin.interval(lower)[0] <= margins["1"]["all"][0]
    return dict(
        reference=a,
        margins=margins,
        moments=diff,
        sufficient=2 * lower > 1,
        elementary=coin.interval(lower),
    )


def run_one(test):
    key, root, group, b, j = test
    rows, head = table(root, key)
    a = next(i for i in head["order"] if i != b)
    grade = rows
    if group == "binary":
        z = [(x[:, b] * len(x) > x[:, b].sum()).astype(np.int64) for x in rows]
    elif group == "position":
        with np.load(root / "positions.npz", allow_pickle=False) as f:
            mat = f[key.split("_")[0]]
            assert mat.shape[1] == 5 and np.array_equal(
                mat.sum(1), np.concatenate(rows)[:, b]
            )
        z = np.split(mat[:, j], np.cumsum(list(map(len, rows)))[:-1])
    else:
        z = [x[:, j] for x in rows]
        if group in ("repeat", "instruction"):
            grade, later = table(root, group + "_gpqa")
            assert later["names"] == head["names"]
            assert later["denominator"] == head["denominator"]
            assert all(x.shape == y.shape for x, y in zip(rows, grade, strict=True))
    result = fits(grade, z, b, a, head["denominator"])
    return dict(condition=group, target=b, feature=j, **result)


def run(key, root, jobs):
    assert key.startswith(("joint_", "original_")) and "_rmb_" not in key
    _, header = table(root, key)
    tasks = list(tests(key, root, header))
    if jobs > 1:
        with ProcessPoolExecutor(max_workers=jobs) as executor:
            results = list(executor.map(run_one, tasks))
    else:
        results = list(map(run_one, tasks))
    return dict(
        key=key, scale=coin.SCALE, p=str(P), runner=header["order"][1], results=results
    )


def compare(obj, first):
    key = obj["key"]
    data = json.loads((first / (key + ".json")).read_text())
    lead = data["results"][0]
    assert lead["rule"] == "target" and lead["p"] == obj["p"]
    rows = obj["results"]
    # The runner-up and reference form the same pair as in the earlier analysis.
    i = next(
        t for t in rows if t["condition"] == "own" and t["target"] == obj["runner"]
    )
    for k, scores in i["margins"].items():
        assert all(lead["margins"][k][x] == y for x, y in scores.items())
    for x in ("high", "low", "variance"):
        assert i["moments"][x] == lead[x]


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Keep assertions enabled.")
    p = argparse.ArgumentParser()
    p.add_argument("key", nargs="+")
    p.add_argument("--root", type=Path, default=coin.ROOT)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--save", type=Path)
    p.add_argument("--first", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    for label in args.key:
        obj = run(label, args.root, args.jobs)
        if args.first:
            compare(obj, args.first)
        if args.save:
            args.save.mkdir(exist_ok=True, parents=True)
            dst = args.save / (label + ".json")
            if not args.check and not dst.exists():
                dst.write_text(json.dumps(obj, sort_keys=True, indent=2) + "\n")
            assert json.loads(dst.read_text()) == obj
        for r in obj["results"]:
            print(
                label,
                r["condition"],
                r["target"],
                r["feature"],
                r["margins"]["1"]["majority"],
                r["margins"]["1"]["all"],
                r["sufficient"],
                flush=True,
            )
