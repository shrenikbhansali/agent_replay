"""Compare a fixed policy battery to matched, reference-preserving controls."""

from itertools import combinations
import numpy as np


def panel(rows, names, den, choices):
    counts = []
    options = []
    for z, i, e in rows:
        assert len(z) == len(e) and e[i] == 0 and z.shape[1] == len(names)
        assert z.dtype.kind in "iu"
        counts.append(len(z))
        options.append(z)
    entries = np.vstack(options)
    offsets = np.cumsum([0] + counts[:-1])
    ix = np.array(list(choices.values()))
    assert ix.shape == (len(choices), len(rows)) and ix.dtype.kind in "iu"
    assert (ix >= 0).all() and (ix < np.array(counts)).all()
    vectors = entries[offsets[None, :] + ix].sum(axis=1)
    assert not np.any((vectors < 0) | (vectors > den))
    return {k: v.tolist() for k, v in zip(choices, vectors, strict=True)}


def paired(x, y):
    return bool(x * y < 0)


def compare(a, b):
    """Signed movement from the first named assignment to the second."""
    assert len(a) == len(b)
    n = len(a)
    i, j = np.triu_indices(n, 1)
    x, y = np.array(a), np.array(b)
    left, right = x[i] - x[j], y[i] - y[j]
    switches = left * right < 0

    def leaders(q):
        return np.flatnonzero(q == q.max()).tolist()

    s, t = leaders(x), leaders(y)
    return dict(
        first=s,
        second=t,
        strict_change=len(s) == len(t) == 1 and s != t,
        reversals=int(switches.sum()),
        ties_to_strict=int(((left == 0) & (right != 0)).sum()),
        strict_to_ties=int(((left != 0) & (right == 0)).sum()),
        shift=(y - x).tolist(),
        max_change=int(np.max(abs(right - left))),
    )


def comparisons(vectors, names, den):
    return dict(
        models=list(names),
        den=den,
        counts=vectors,
        pairs={
            a + "__" + b: compare(vectors[a], vectors[b])
            for a, b in combinations(vectors, 2)
        },
    )


def signed(scores):
    assert len(scores) == 6
    phi, gem, a, b, c, d = scores
    assert 2 * phi == a + c and 2 * gem == b + d
    return [phi - gem, a - b, c - d]


def battery(gaps, release):
    """Maximum across all task-policy pairs within a battery. Units are pp."""
    best = None
    widest = None
    for task, z in gaps.items():
        assert set(z) == {"disagreement", "agreement", "length", "overlap"}
        for i, x in z.items():
            v = float(x - release[task])
            if widest is None or abs(v) > widest["movement"]:
                widest = dict(task=task, rule=i, change=v, movement=abs(v))
        for i, j in combinations(z, 2):
            v = float(z[j] - z[i])
            if best is None or abs(v) > best["movement"]:
                best = dict(
                    task=task,
                    first=i,
                    second=j,
                    change=v,
                    movement=abs(v),
                    strict=paired(z[i], z[j]),
                )
    return best, widest


def distribution(data, actual):
    assert len(data) == 199
    ranked = sorted(float(x) for x in data)
    assert np.isfinite(ranked).all()
    threshold = ranked[189]
    upper = sum(v >= actual for v in ranked)
    return dict(
        count=len(ranked),
        median=ranked[99],
        p95=threshold,
        largest=ranked[-1],
        actual=actual,
        at_least=upper,
        comparison=(1 + upper) / 200,
        exceeded=actual > threshold,
    )


def evaluate(main, controls, release):
    assert len(controls) == 199 and set(release) == set(main) == {"gpqa", "ifeval"}
    assert all(set(v) == set(release) for v in controls)
    between, against = battery(main, release)
    random = [battery(z, release) for z in controls]
    differences = [v["movement"] for v, _ in random]
    relative = [v["movement"] for _, v in random]
    targets = {}
    for task, z in main.items():
        a, b = z["disagreement"], z["agreement"]
        rank = distribution(differences, abs(b - a))
        targets[task] = dict(
            first=a,
            second=b,
            shift=b - a,
            reversal=paired(a, b),
            decisive=paired(a, b) and rank["exceeded"],
            battery=rank,
        )
    ranking = distribution(differences, between["movement"])
    return dict(
        primary=targets,
        maximum=dict(
            pair=between,
            comparison=ranking,
            decisive=between["strict"] and ranking["exceeded"],
        ),
        from_release=dict(
            choice=against, comparison=distribution(relative, against["movement"])
        ),
        sham_any_reversal=sum(
            any(min(z.values()) < 0 < max(z.values()) for z in b.values())
            for b in controls
        ),
        sham_named_reversal={
            k: sum(paired(b[k]["disagreement"], b[k]["agreement"]) for b in controls)
            for k in main
        },
    )
