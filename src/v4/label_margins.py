"""Aggregate distributions and surplus margins. No individual ratings or model outputs."""

import argparse
import numpy as np
from tiebench import sha256_file, load_json, save_json
from . import sibling_counts as sc


def quantiles(x):
    return np.quantile(x, [0.1, 0.25, 0.5, 0.75, 0.9]).tolist()


def yield_curve(d, flip):
    order = np.argsort(-np.abs(d), kind="stable")
    values = []
    for r in (1, 2, 5, 10, 15, 20, 25, 50, 100):
        k = (len(order) * r + 99) // 100
        threshold = abs(d[order[k - 1]])
        mask = abs(d) > threshold
        eq = abs(d) == threshold
        found = flip[mask].sum() + (k - mask.sum()) * flip[eq].mean()
        values.append(
            dict(
                percent=r,
                review=k,
                expected_hits=float(found),
                precision=float(found / k),
                recall=float(found / flip.sum()),
            )
        )
    return values


def evaluate(m, o, flip):
    """Arrays are stated in the order of Mean's published comparison."""
    d = m - o
    a = m
    b = np.where(flip, -o, o)
    assert np.allclose(d, np.where(flip, a + b, a - b), atol=1e-10)
    assert np.allclose(
        -2 * np.sign(m * o) * np.minimum(abs(m), abs(o)), abs(d) - abs(m + o)
    )
    out = {}
    cuts = np.arange(151)
    for name, mask in [("conflict", flip), ("same", ~flip)]:
        x, y = a[mask], b[mask]
        z = abs(d[mask])
        out[name] = dict(
            n=len(z),
            absolute=quantiles(z),
            distance=quantiles(d[mask]),
            mean_winner=quantiles(x),
            overall_winner=quantiles(y),
            both=int(((x > 0) & (y > 0)).sum()),
            miss_one=int(((x > 0) ^ (y > 0)).sum()),
            both_wrong=int(((x <= 0) & (y <= 0)).sum()),
            zero=int(((x == 0) | (y == 0)).sum()),
            at_least=(len(z) - np.searchsorted(np.sort(z), cuts, side="left")).tolist(),
        )
    return dict(groups=out, cuts=cuts.tolist(), review=yield_curve(d, flip))


def run():
    report, panels, scores, _, _ = sc.inputs()
    flip = np.arange(len(panels["conflict"]) + len(panels["same"])) < len(
        panels["conflict"]
    )
    x, y = np.vstack((panels["conflict"], panels["same"])).T

    def m(name):
        return scores[name][x] - scores[name][y]

    out = evaluate(m("mean") - m("base"), m("overall") - m("base"), flip)
    independent = sc.FOLDER / "joint_labels.json"
    audit = load_json(independent)
    for k, j in (("conflict", "opposed"), ("same", "aligned")):
        z = out["groups"][k]
        c = audit["joint"]["base"]["panels"][j]
        assert (
            z["both"] == c["count"]
            and z["both_wrong"] == c["neither"]
            and z["zero"] == 0
        )
    assert out["review"][3]["expected_hits"] == audit["detection"]["found"]
    assert (
        abs(
            out["groups"]["conflict"]["distance"][2]
            - report["panels"]["conflict"]["total"]["difference"]["all"]["median"]
        )
        < 1e-7
    )
    return dict(
        results=out,
        scores=sha256_file(sc.SOURCE),
        checked=sha256_file(independent),
        script=sha256_file(__file__),
        counts=sha256_file(sc.__file__),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    v = run()
    dst = sc.FOLDER / "geometry.json"
    if p.parse_args().check or dst.exists():
        assert load_json(dst) == v
    else:
        save_json(dst, v)
    for k, m in v["results"]["groups"].items():
        print(k, m["absolute"])
    print(v["results"]["review"][3])
