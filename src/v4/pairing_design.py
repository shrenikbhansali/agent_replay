"""Balanced assignments for the two tests, independent of fitted scores."""

from collections import Counter
from hashlib import sha256

import numpy as np

from tiebench import hx, load_json, save_json, sha256_file
from . import ROOT, REPORT

PRE = "cb8345535985339b37f29e0da3be050e46c314af46810f8b4e43892ce58e220e"
SALT = "aa542068b62c858d0af33aff25d2f69151e76898192b089a1939b885b1183f0c"
KEYS = ROOT / "prereg/v4_pairing_salts.json"
SEEDS = (149301, 149302, 149303)
TASKS = ("uf", "hs")
READERS = ("qwen3", "o37")
ARMS = ("x", "y")
BATCH = 32
OUT = REPORT / "pairing"
PLUS = ((0, 2), (1, 3))
MINUS = ((0, 1), (2, 3))
PAIR = (1, 2)
EMPTY = (0, 3)


def path(task):
    return OUT / task / "design.json"


def keys(task):
    assert (
        sha256_file(ROOT / "prereg/v4_pairing.md") == PRE and sha256_file(KEYS) == SALT
    )
    return load_json(KEYS)[task]


def fingerprint(array):
    x = np.ascontiguousarray(array)
    return hx([str(x.dtype), list(x.shape), sha256(x.tobytes()).hexdigest()])


def link(ids, grade, salt):
    """Sort by descending-grade gaps, level and hash within equal tuples."""
    assert grade.ndim == 2 and grade.shape[1] == 4 and np.isfinite(grade).all()
    assert np.all(np.diff(grade, axis=1) < 0)
    gaps = -np.diff(grade, axis=1)
    order = sorted(
        map(int, ids),
        key=lambda j: (tuple(gaps[j]), tuple(grade[j]), hx([salt, j])),
    )
    pairs = np.array(order[: len(order) // 2 * 2], dtype=np.int64).reshape(-1, 2)
    same = np.all(gaps[pairs[:, 0]] == gaps[pairs[:, 1]], axis=1)
    return pairs, same


def sign(block, salt):
    return np.array(
        [1 if int(hx([salt, int(x), int(y)])[-1], 16) % 2 else -1 for x, y in block],
        dtype=np.int64,
    )


def planes(block, coin):
    assert np.all(np.abs(coin) == 1) and coin.shape == (len(block),)
    return np.column_stack((coin, -coin))


def tests(block, coin, grade):
    orientations = planes(block, coin)
    assert len(set(block.flatten())) == block.size
    # Reconstruct actual test edges. Each answer is used once per matching.
    plus, minus = map(np.asarray, (PLUS, MINUS))
    edges = [
        np.where((k * orientations)[..., None, None] > 0, plus, minus) for k in (1, -1)
    ]
    counts = {}
    for label, e in zip(("first", "second"), edges, strict=True):
        assert e.shape == (*block.shape, 2, 2)
        assert np.all(np.sort(e.reshape(*block.shape, 4), axis=-1) == np.arange(4))
        assert np.all(e[..., 0] < e[..., 1])
        c = Counter(map(tuple, e.reshape(-1, 2)))
        assert c == Counter({pair: len(block) for pair in (*PLUS, *MINUS)})
        assert PAIR not in c and EMPTY not in c
        for pair in c:
            assert len(set(pair) & set(PAIR)) == 1
        counts[label] = {"".join("ABCD"[j] for j in k): int(v) for k, v in c.items()}
    assert np.all(np.any(edges[0] != edges[1], axis=-1))
    g = grade[block]
    paired = np.all(np.diff(g[:, 0], axis=-1) == np.diff(g[:, 1], axis=-1), axis=1)
    gaps = []
    for e in edges:
        sides = np.take_along_axis(g[..., None, :], e, axis=-1)
        d = sides[..., 0] - sides[..., 1]
        assert np.all(d > 0)
        gaps.append(np.sort(d[paired].reshape(-1, 4), axis=1))
    assert np.array_equal(*gaps)
    return dict(
        counts=counts,
        blocks=len(block),
        identical_gaps=int(paired.sum()),
        assignments=fingerprint(orientations),
        panels=[fingerprint(e) for e in edges],
    )


def schedule(split, salt, seed):
    assert seed in SEEDS
    m = len(split)
    assert m > 0 and m % BATCH == 0
    visits = np.array(
        [
            sorted(range(m), key=lambda i: hx([salt, "pairing", seed, epoch, i]))
            for epoch in (1, 2)
        ],
        dtype=np.int64,
    )
    assert (np.sort(visits, axis=1) == np.arange(m)).all()
    return visits.reshape(2, -1, BATCH)


def design(task, stats, grade):
    salt = keys(task)
    n, h = (stats[k] for k in ("train", "held"))
    keep = n // (2 * BATCH) * (2 * BATCH)
    assert keep >= 1024 and len(grade) == n + h and h >= 2
    tr, same = link(range(keep), grade, salt["sorting"])
    valid, _ = link(range(n, n + h), grade, salt["sorting"])
    actual = sign(tr, salt["arm"])
    place = sign(tr, salt["placebo"])
    ext = sign(valid, salt["hold"])
    people = np.take_along_axis(
        tr, np.stack([actual < 0, actual > 0], axis=1).astype(int), axis=1
    )
    assert len(set(people[:, 0]) & set(people[:, 1])) == 0
    assert np.array_equal(np.sort(people.ravel()), np.arange(keep))
    assert not set(people.ravel()).intersection(valid.ravel())
    draws = {seed: schedule(tr, salt["order"], seed) for seed in SEEDS}
    proof = dict(
        design=sha256_file(__file__),
        protocol=PRE,
        salts=SALT,
        task=task,
        retained=keep,
        held=valid.size,
        unused=n + h - keep - valid.size,
        membership=fingerprint(people),
        blocks=fingerprint(tr),
        gaps=fingerprint(same),
        split=tests(tr, actual, grade),
        placebo=tests(tr, place, grade),
        external=tests(valid, ext, grade),
        steps={str(k): fingerprint(v) for k, v in draws.items()},
        columns=list(ARMS),
    )
    return dict(
        split=people,
        draws=draws,
        panels={
            "assigned": (tr, actual),
            "placebo": (tr, place),
            "external": (valid, ext),
            "exact_gaps": (tr[same], actual[same]),
        },
    ), proof


def inputs(task):
    from . import fallback_data as parent

    token_order = None
    for name in READERS:
        a, extra, c = parent.load(task, name, grades=True)
        if token_order is None:
            token_order = a["read"]
        else:
            assert np.array_equal(a["read"], token_order)
    assigned, card = design(task, c["stats"], extra["grade"])
    card.update(
        parent=sha256_file(parent.lock(task)), ordering=fingerprint(token_order)
    )
    return assigned, card


def run(task):
    _, proof = inputs(task)
    if path(task).exists():
        assert load_json(path(task)) == proof
    else:
        print(save_json(path(task), proof), flush=True)
    print(
        task,
        proof["retained"],
        proof["held"],
        proof["split"]["identical_gaps"],
        flush=True,
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=TASKS)
    run(**vars(p.parse_args()))
