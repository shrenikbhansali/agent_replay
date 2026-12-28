"""Visibility rules for a single-file audit. No scores or model tools here."""

from hashlib import sha256
from collections import Counter, defaultdict

import numpy as np

FILES = {"mean": "tulu-aspects", "overall": "tulu-overall"}
KINDS = (
    "absent",
    "degenerate",
    "multiple",
    "same",
    "reverse",
    "winner_retained",
    "loser_retained",
    "winner_demoted",
    "loser_promoted",
    "neither",
)


def exact(s):
    return sha256(s.encode("utf-8")).hexdigest()


def sample(q):
    return int(exact("one-file-v1\n" + " ".join(q.split())), 16) % 5 == 0


def lookup(ids):
    d = defaultdict(list)
    for q, w, l, *_ in ids:
        d[q].append((w, l))
    return dict(d)


def enroll(rows, ids, draw=sample):
    """Rows contain visible raw strings, ids contain only the SAME release's digests."""
    parts = Counter()
    visible = lookup(ids)
    out = {}
    for (q, w, l), rec in zip(rows, ids, strict=True):
        key = tuple(map(exact, (q, w, l)))
        assert key == tuple(rec[:3])
        u = key[0]
        if len(visible[u]) != 1:
            parts["nonunique"] += 1
        elif not all((q, w, l)):
            parts["empty"] += 1
        elif w == l:
            parts["identical"] += 1
        elif not draw(q):
            parts["outside"] += 1
        else:
            assert u not in out
            out[u] = (q, w, l)
            parts["sampled"] += 1
    assert sum(parts.values()) == len(ids)
    return out, dict(parts)


def classify(w, l, matches):
    """Exact, broad and strata. Never let an ambiguous record affect eligibility."""
    assert w != l
    clean = [(a, b) for a, b in matches if a != b]
    exact_flip = (l, w) in clean
    demoted = any(b == w for a, b in clean)
    assert not exact_flip or demoted
    if not matches:
        k = "absent"
    elif len(matches) != 1:
        k = "multiple"
    elif not clean:
        k = "degenerate"
    else:
        a, b = clean[0]
        if (a, b) == (w, l):
            k = "same"
        elif (a, b) == (l, w):
            k = "reverse"
        elif w == a:
            k = "winner_retained"
        elif l == b:
            k = "loser_retained"
        elif w == b:
            k = "winner_demoted"
        elif l == a:
            k = "loser_promoted"
        else:
            k = "neither"
    return [KINDS.index(k), int(exact_flip), int(demoted)]


def assess(entries, hidden):
    rows = []
    for q, w, l in entries:
        rows.append(classify(exact(w), exact(l), hidden.get(exact(q), ())))
    return np.array(rows, dtype=np.int8).reshape(-1, 3)


def count(flags):
    kind, flips, broad = flags.T
    assert (flips <= broad).all()
    assert kind.min() >= 0 and kind.max() < len(KINDS)
    return dict(
        n=len(kind),
        exact=int(flips.sum()),
        broad=int(broad.sum()),
        groups={k: int((kind == j).sum()) for j, k in enumerate(KINDS)},
    )
