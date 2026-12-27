"""Fix directed changes on calibration prompts and enumerate the Walsh contrasts."""

from itertools import combinations
import numpy as np

from tiebench import sha256_file, load_json, save_json, hx
from . import upgrade_data as d, upgrade_mt as mt

ENROLLMENT = "e9ea0f538354e1e72d33764fb9e6eb24ed85d09f32bf16e921b0400c212e1297"
ORIENTATION = d.PUBLIC / "replacements.json"
LABELS = ("G", "J")


def signs():
    key = np.array(d.d.CUTS[:7], dtype=int)
    np.testing.assert_array_equal(key.T @ key, 8 * np.eye(8) - 1)
    return np.stack([key, -key], axis=1).reshape(14, 8)


def plan(cal, width):
    """No held-out grades are inputs to this function."""
    assert cal.ndim == 2 and cal.shape[1] == 8 and width in (7, 8)
    assert np.isfinite(cal).all() and cal.min() >= 0 and cal.max() <= 100
    q = cal.mean(0)
    swaps = []
    omit = []
    for i, j in combinations(range(width), 2):
        if q[i] == q[j]:
            omit.append([i, j])
            continue
        if q[i] > q[j]:
            i, j = j, i
        swaps.append((float(q[j] - q[i]), i, j))
    swaps.sort()
    third = len(swaps) // 3
    members = []
    for r, (solo, i, j) in enumerate(swaps):
        band = "low" if r < third else "high" if r >= len(swaps) - third else "middle"
        for k in range(width):
            if k in (i, j):
                continue
            mid = float((q[i] + q[j]) / 2 - q[k])
            members.append(dict(i=i, j=j, k=k, gain=solo, midpoint=mid, band=band))
    return dict(
        names=list(d.d.G[:width]),
        calibrated=q[:width].tolist(),
        count=len(swaps),
        ties=omit,
        best=int(q[:width].argmax()),
        members=members,
    )


def roles(schedule):
    v = schedule["members"]
    return np.array([[r[c] for r in v] for c in ("i", "j", "k")], int)


def conditions(schedule, kind):
    assert kind in LABELS
    i, j, k = roles(schedule)
    c = signs()
    a, b, r = [c[:, t] for t in (i, j, k)]
    if kind == "G":
        positive = (a == 1) & (b == 1) & (r == -1)
        cardinal = 2
    else:
        positive = (a == -1) & (b == 1)
        cardinal = 4
        assert ((positive * r).sum(0) == 0).all()
    negative = positive.reshape(7, 2, -1)[:, ::-1, :].reshape(positive.shape)
    assert np.all(positive.sum(axis=0) == cardinal) and np.all(negative.sum(0) == cardinal)
    assert not np.any(positive & negative)
    p, m = positive / cardinal, negative / cardinal
    x, y = p - m, c / 4.0
    ri, rj = (np.sum(x * (y[:, t] - y[:, k]), axis=0) for t in (i, j))
    expected = (1.0, 1.0) if kind == "G" else (-0.5, 0.5)
    assert (ri == expected[0]).all() and (rj == expected[1]).all()
    return p, m


def preregistration():
    mt.verify()
    assert sha256_file(d.LOCK) == ENROLLMENT
    scores = np.asarray([v["utility"] for v in d.read("cal")])
    plans = {}
    stamps = {}
    for task, width in (("alpaca", 8), ("mt", 7)):
        table = plan(scores, width)
        assert table["count"] == width * (width - 1) // 2 - len(table["ties"])
        assert len(table["members"]) == table["count"] * (width - 2)
        plans[task] = table
        stamps[task] = {v: hx([a.tolist() for a in conditions(table, v)]) for v in LABELS}
    return dict(
        enrollment=ENROLLMENT,
        source=sha256_file(__file__),
        signs=signs().tolist(),
        protocol=mt.PLAN,
        scenarios=plans,
        coefficients=stamps,
    )


def verified():
    x = preregistration()
    assert x == load_json(ORIENTATION)
    return x["scenarios"]


def freeze():
    x = preregistration()
    if not ORIENTATION.exists():
        save_json(ORIENTATION, x)
    for key, table in verified().items():
        centers = np.array([t["midpoint"] for t in table["members"]])
        print(
            key,
            "replacements",
            table["count"],
            "triples",
            len(centers),
            "below",
            sum(centers > 0),
            "above",
            sum(centers < 0),
        )
        print(dict(zip(table["names"], np.round(table["calibrated"], 2))))
    print(sha256_file(ORIENTATION))


if __name__ == "__main__":
    freeze()
