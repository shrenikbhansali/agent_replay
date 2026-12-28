"""Check a claimed sharp range without the reserve-search implementation.

Use public_gpqa for the original rows or use the included integer tables.
An optional local score vector also reconstructs the four changes.
"""

from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction as Q
import json
from pathlib import Path

import numpy as np

from audit_question import A, B, OTHER, groups, verify, high_law


def check(fields, prior, counts, report):
    assert prior["priority"] is None and prior["k"] == 1
    verify(fields, prior)
    p = Q(prior["p"])
    assert Q(report["cap"]) == p and p > Q(2, 3)
    # Study the successful conditional measure in which cutoff ties
    # have identical weights. The loss spans below are unconditional.
    local = []
    weights = []
    fixed = []
    sensitive = set()
    for i, u in enumerate(fields):
        g = u[:, B, None] - u
        z, t, _ = high_law(g, p, None)
        local.append(z)
        if str(i) not in counts:
            continue
        sensitive.add(i)
        h = counts[str(i)]
        assert all(
            len(e) == 3
            and all(type(q) is int for q in e)
            and e[1] in (0, 1)
            and e[2] > 0
            for e in h
        )
        n = len(u)
        tally = Counter()
        for x, y, v in h:
            tally[x] += v
        assert tally == Counter(map(int, g[:, A]))
        # Use count of scores strictly above or below the cutoff; fill
        # the residual proportionally to occurrence multiplicity.
        above = sum(v for x, v in tally.items() if x > t)
        prob = (p * n - above) / tally[t]
        assert 0 < prob <= 1
        weights.append(
            sum(v * (1 if x > t else prob if x == t else 0) for x, y, v in h if y) / Q(n)
        )
        fixed.append(Q(sum(v for x, y, v in h if y and x > t), n))

    assert len(sensitive) == len(counts) == 4 and sum(weights) >= p
    assert max(fixed) == max(weights) == Q(1, 2)
    assert all(type(w) is Q for w in weights)
    assert list(map(Q, report["proportional"])) == weights
    assert Q(report["maximum"]) == Q(report["outer"]) == p - Q(1, 2)
    assert Q(report["minimum"]) == 0 and report["sharp"] is True

    # Reconstruct the modified width inequalities directly, allowing
    # arbitrary dependence within the four sensitive units.
    cert = report["cert"]
    reserved = set(cert["original_indices"])
    assert len(reserved) == len(cert["original_indices"]) > 0
    assert reserved.issubset(range(len(fields))) and not (reserved & sensitive)
    core = set(range(len(fields))) - reserved - sensitive
    order = [OTHER[i] for i in cert["order"]]
    assert sorted(order) == OTHER and order[0] == A
    assert sum(u["mean"][A] for u in local) == 1
    capacity = Q(0)
    for i in reserved:
        u = local[i]
        assert u["width"][A] == 1
        s = u["mean"][A] - u["lo"][A]
        assert 0 < s < 1
        capacity += min(s, 1 - s)
    assert Q(cert["capacity"]) == capacity
    slack = []
    for rank, j in enumerate(order, 1):
        together = sum(local[i]["width"][j] for i in sensitive)
        assert together == cert["width_bound"][OTHER.index(j)]
        spans = [local[i]["width"][j] for i in core] + [together]
        if j == A:
            assert max(spans) == cert["width"] <= capacity
            continue
        remain = sum(
            u["lo"][j] if i in reserved else u["mean"][j] for i, u in enumerate(local)
        )
        risk = sum(sorted(spans, reverse=True)[:rank])
        slack.append(remain - max(1, risk))
        assert slack[-1] == Q(cert["surplus"][str(OTHER.index(j))]) >= 0
    return [str(x) for x in (p, p - Q(1, 2), len(reserved), capacity, min(slack))]


def main():
    p = ArgumentParser()
    root = Path(__file__).parent
    p.add_argument("--root", type=Path, default=root)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--public", type=Path)
    p.add_argument("--scores", type=Path)
    p.add_argument("--counts", type=Path)
    a = p.parse_args()
    counts = json.loads((a.counts or a.root / "loss_counts.json").read_bytes())
    report = json.loads(a.results.read_bytes())
    prior = json.loads((a.root / "product.json").read_bytes())
    if a.public is None:
        assert a.scores is None
        with np.load(a.root / "original_gpqa.npz", allow_pickle=False) as f:
            old = np.split(f["options"].astype(np.int64), np.cumsum(f["sizes"])[:-1])
        labels = json.loads((a.root / "questions.json").read_bytes())["gpqa"]
        part = {}
        for i, k in enumerate(labels):
            part.setdefault(k, []).append(i)
        labels = list(part.values())
        fresh = None
    elif a.scores:
        from audit_loss import grades

        with np.load(a.scores, allow_pickle=False) as f:
            v = f["score"]
        assert v.shape == (4329,) and np.isfinite(v).all()
        old, fresh, labels, checks = grades(a.public, v)
        assert checks == dict(changes=40, unique=4, adverse=40, old_ties=0, new_ties=0)
    else:
        from audit_question import controls
        from public_gpqa import rebuild

        _, old, _ = rebuild(a.public)
        labels, _ = controls(a.public, old)
        fresh = None
    for key, tab in [("rows", old), ("questions", groups(old, labels))]:
        if fresh is not None:
            y = fresh if key == "rows" else groups(fresh, labels)
            expected = {}
            for i, (u, v) in enumerate(zip(tab, y, strict=True)):
                if np.array_equal(u, v):
                    continue
                diff = np.stack([u[:, B] - u[:, A], u[:, B] - v[:, B]], axis=1)
                x, m = np.unique(diff, axis=0, return_counts=True)
                expected[str(i)] = np.column_stack([x, m]).tolist()
            assert counts[key] == expected
        values = check(tab, prior[key][0], counts[key], report[key])
        print("verified", key, values, flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Please enable assertions.")
    main()
