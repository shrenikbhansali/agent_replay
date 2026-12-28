"""Fixed designs built with the PPE reference scores or response text alone.

No joint judge, classifier beyond the original thirteen, or other protected
evaluation input is accepted by this module. Returned indices refer to each
row's unique, lexicographically ordered list of legal opponent assignments.
"""

from hashlib import sha256
from itertools import product
import json
import warnings
import numpy as np
import match
import check_champion as independent

TASKS = ("gpqa", "ifeval")
RULES = ("disagreement", "agreement", "length", "overlap")
SCALE = 1000000


def shingles(s):
    w = s.casefold().split()
    return (
        {tuple(w)} if len(w) < 3 else {tuple(w[k : k + 3]) for k in range(len(w) - 2)}
    )


def sim(a, b):
    return round(1000 * len(a & b) / len(a | b))


def bank(task, data, texts):
    assert task in TASKS
    scores = data["scores"][:, :, :13]
    assert scores.shape[2] == 13 and np.isfinite(scores).all()
    design = match.support(data["y"], data["original"])
    out = []
    for i, ((_, all_text), (check, pos, changes)) in enumerate(
        zip(texts, independent.comparisons(data, scores, False), strict=True)
    ):
        left = design["left"][i]
        fixed = design["correct"][i]
        moving = design["wrong"][i]
        options = design["main"][i]
        assert options[pos] == tuple(moving) and options == sorted(options)
        alt = np.array(options)
        assert np.array_equal(changes, (alt != moving).sum(1))
        # The official tie rule gives the right-hand answer the point.
        margin = scores[i, fixed] - scores[i, alt]
        correct = np.where(left[:, None], margin > 0, margin >= 0)
        ref = correct.sum(1)
        assert np.array_equal(ref, check)
        k = correct.sum(2)
        disagreement = (k * (13 - k)).sum(1)
        length = np.array([len(a) for a in all_text])
        if "length" in data:
            assert np.array_equal(data["length"][i], length)
        distance = np.abs(length[fixed] - length[alt]).sum(1)
        parts = {j: shingles(all_text[j]) for j in set(fixed) | set(moving)}
        grid = {
            (a, b): sim(parts[a], parts[b]) for a, b in product(set(fixed), set(moving))
        }
        common = np.array(
            [sum(grid[a, b] for a, b in zip(fixed, y, strict=True)) for y in options]
        )
        out.append(
            dict(
                original=pos,
                ref=ref,
                edits=changes,
                options=options,
                disagreement=disagreement,
                agreement=-disagreement,
                length=-distance,
                overlap=common,
            )
        )
    return out


def key(task, rule, i, labels):
    return sha256(
        json.dumps(
            [task, rule, i, list(map(int, labels))], separators=(",", ":")
        ).encode()
    ).digest()


def priority(rows, task, rule):
    assert task in TASKS and rule in RULES
    groups = []
    for i, row in enumerate(rows):
        opts = row["options"]
        rank = sorted(
            range(len(opts)),
            key=lambda a: (-int(row[rule][a]), key(task, rule, i, opts[a])),
        )
        seen = set()
        kept = []
        for a in rank:
            ref = tuple(row["ref"][a])
            if ref not in seen:
                kept.append(a)
                seen.add(ref)
        groups.append(kept)
    return groups


def totals(rows, indices):
    def pick(k):
        return np.stack([z[k][a] for z, a in zip(rows, indices, strict=True)])

    assert all(
        type(a) is int and 0 <= a < len(z["ref"])
        for z, a in zip(rows, indices, strict=True)
    )
    return dict(
        ref=pick("ref").sum(0).tolist(),
        labels=sum(int(a != z["original"]) for z, a in zip(rows, indices, strict=True)),
        edits=int(pick("edits").sum()),
        **{k: int(pick(k).sum()) for k in RULES},
    )


def bound(rows, rule, y):
    """Exact integer upper bound on the calibrated objective for any signed y."""
    w = np.asarray(y, dtype=np.int64)
    assert w.shape == (rows[0]["ref"].shape[1],) and abs(w).max() < 10**11
    result = 0
    for z in rows:
        p = z["ref"]
        value = z[rule] * SCALE + (p - p[z["original"]]) @ w
        result += int(value.max())
    return min(result // SCALE, sum(int(z[rule].max()) for z in rows))


def solve(rows, rule, groups, limits=(180, 900)):
    from scipy.optimize import milp, linprog, Bounds, LinearConstraint
    from scipy.sparse import csc_matrix, vstack

    sizes = list(map(len, groups))
    r = np.repeat(np.arange(len(rows)), sizes)
    a = np.concatenate(groups)
    v = np.concatenate([z[rule][kk] for z, kk in zip(rows, groups, strict=True)])
    p = np.concatenate(
        [
            z["ref"][kk] - z["ref"][z["original"]]
            for z, kk in zip(rows, groups, strict=True)
        ]
    )
    m, n = len(rows), len(a)
    c = csc_matrix((np.ones(n), (r, np.arange(n))), shape=(m, n))
    mat = vstack([c, csc_matrix(p.T)], format="csc")
    b = np.r_[np.ones(m), np.zeros(p.shape[1])]
    # A continuous relaxation gives suggested multipliers. Verify using
    # integer arithmetic against every option, including the collapsed ones.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="(Unrecognized options detected|Unknown solver options).*"
        )
        lp = linprog(
            -v,
            A_eq=mat,
            b_eq=b,
            bounds=(0, None),
            method="highs",
            options={"threads": 1},
        )
        assert lp.success
        y = np.rint(lp.eqlin.marginals[m:] * SCALE).astype(np.int64).tolist()
        best = bound(rows, rule, y)
        tries = []
        pick = None
        for seconds in limits:
            res = milp(
                -v,
                integrality=np.ones(n),
                bounds=Bounds(0, 1),
                constraints=LinearConstraint(mat, b, b),
                options={
                    "time_limit": float(seconds),
                    "mip_rel_gap": 0.0,
                    "threads": 1,
                },
            )
            tries.append(dict(seconds=int(seconds), status=int(res.status)))
            if res.x is not None:
                rounded = np.rint(res.x).astype(int)
                assert np.max(np.abs(rounded - res.x)) < 1e-4 and np.array_equal(
                    mat @ rounded, b
                )
                idx = np.flatnonzero(rounded)
                assert np.array_equal(r[idx], np.arange(m))
                pick = a[idx].tolist()
                break
    if pick is None:
        pick = [z["original"] for z in rows]
    baseline = totals(rows, [z["original"] for z in rows])
    got = totals(rows, pick)
    assert got["ref"] == baseline["ref"] and got[rule] <= best
    return pick, dict(
        attempts=tries,
        weights=y,
        upper=best,
        shortfall=best - got[rule],
        retained=int(n),
        fallback=res.x is None,
    )


def build(rows, task, rule):
    groups = priority(rows, task, rule)
    plain = [g[0] for g in groups]
    calibrated, status = solve(rows, rule, groups)
    return dict(plain=plain, calibrated=calibrated, status=status)


def check(rows, task, rule, choices):
    unfiltered = choices["plain"]
    locked = choices["calibrated"]
    status = choices["status"]
    groups = priority(rows, task, rule)
    assert unfiltered == [g[0] for g in groups]
    assert sum(map(len, groups)) == status["retained"]
    start = [z["original"] for z in rows]
    if status["fallback"]:
        assert locked == start
    else:
        assert all(j in g for j, g in zip(locked, groups, strict=True))
    assert status["upper"] == bound(rows, rule, status["weights"])
    original = totals(rows, start)
    constrained = totals(rows, locked)
    normal = totals(rows, unfiltered)
    assert original["ref"] == constrained["ref"]
    assert status["shortfall"] == status["upper"] - constrained[rule] >= 0
    assert normal[rule] == sum(int(z[rule].max()) for z in rows)
    assert normal[rule] >= status["upper"]
    return dict(release=original, calibrated=constrained, plain=normal)
