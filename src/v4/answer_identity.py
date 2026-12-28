"""Map forced letters to answer identities without exposing the keys to a design."""

from contextlib import nullcontext
from itertools import permutations
from math import factorial
from argparse import ArgumentParser
from hashlib import sha256
import numpy as np
from tiebench import load_json, sha256_file
from . import (
    ROOT,
    order_bench as b,
    order_score as scorer,
    order_panels as panels,
    order_replication as alt,
)

PIN = "c8f91b079676b7a54484b4952e107d483c98116f9d373f4b41beeeec0828f3b4"


def unrank(n, k):
    slots = list(range(n))
    ans = []
    while slots:
        j, k = divmod(k, factorial(len(slots) - 1))
        ans.append(slots.pop(j))
    assert k == 0
    return ans


def identities(values, widths):
    # No labels or results from other models enter the computation.
    out = np.empty(len(widths), np.uint8)
    for n in [3, 4, 5]:
        rows = np.flatnonzero(widths == n)
        if not len(rows):
            continue
        pool = np.asarray(list(permutations(range(n))))
        assert np.array_equal(
            pool, np.array([unrank(n, k) for k in range(factorial(n))])
        )
        spans = rows.reshape(-1, len(pool))
        assert np.all(np.diff(spans, axis=1) == 1)
        winners = values[rows, :n].argmax(1)
        ids = pool[np.arange(len(rows)) % len(pool), winners]
        # Independently match maximum logits to original slots via their rank in this display.
        inverse = np.argsort(pool, axis=1)
        scores = np.take_along_axis(
            values[rows, :n].reshape(-1, len(pool), n), inverse[None, :, :], axis=2
        )
        earlier = np.where(
            scores == scores.max(2, keepdims=True), inverse[None, :, :], n
        )
        assert np.array_equal(ids, earlier.argmin(2).ravel())
        out[rows] = ids
    assert set(map(int, widths)).issubset({3, 4, 5}) and np.all(out < widths)
    return out


def run(tag, check):
    assert sha256_file(ROOT / "prereg/v4_without_keys.md") == PIN
    key, roster = tag.rsplit("_", 1)
    names = b.PRIMARY if roster == "six" else b.MODELS
    task = "mmlu" if key == "mmlu_all" else key
    info = panels.DEST / (tag + ".json")
    meta = load_json(info)
    assert meta["roster"] == list(names)
    all_ids = []
    all_keys = []
    counts = []
    match = []
    for part in panels.grouping(key):
        items = b.select(part)
        labels, starts = b.indices(items)
        sel = np.array([x[0] == task for x in items])
        span = np.repeat(sel, np.diff(np.r_[starts, len(labels)]))
        widths = labels[span, 0]
        counts.extend(
            [factorial(len(x[1])) for row, (_, _, x) in enumerate(items) if sel[row]]
        )
        all_ids.extend(i for name, i, x in items if name == task)
        all_keys.extend(x[2] for name, i, x in items if name == task)
        cols = []
        for name in names:
            assert meta["inputs"][name + "_" + part] == sha256_file(
                scorer.public(name, part)
            )
            doc = load_json(scorer.public(name, part))
            assert doc["source"] == sha256_file(scorer.done(name, part))
            cfg, y, _, _ = scorer.checked(name, part, True)
            assert doc["measurement"]["config"] == cfg
            cols.append(identities(y[span], widths))
        match.append(np.stack(cols, 1))
    m = np.concatenate(match)
    if key == "mmlu_all":
        o = np.argsort(all_ids)
        assert set(counts) == {24}
        m = m.reshape(-1, 24, len(names))[o].reshape(-1, len(names))
        all_keys = np.asarray(all_keys)[o].tolist()
    stamp = sha256(m.tobytes()).hexdigest()
    panel = panels.FILES / (tag + ".npz")
    assert sha256_file(panel) == meta["archive"]
    # Only after the answer identities are frozen, compare to every archived grade.
    with np.load(panel, allow_pickle=False) as grid:
        assert np.array_equal(grid["sizes"], counts)
        truth = np.repeat(all_keys, counts)
        assert np.array_equal(m == truth[:, None], grid["hit"])
    output = b.HIDDEN / "identities" / (tag + ".npy")
    if not check and not output.exists():
        output.parent.mkdir(parents=True, exist_ok=True)
        np.save(output, m, allow_pickle=False)
    assert np.array_equal(np.load(output, allow_pickle=False), m)
    receipt = dict(
        protocol=PIN,
        implementation=sha256_file(__file__),
        panel=sha256_file(info),
        roster=list(names),
        shape=list(m.shape),
        identities=stamp,
        stored=sha256_file(output),
        verified=True,
    )
    b.record(b.BASE / "identities" / (tag + ".json"), receipt, check)
    print("verified", tag, receipt["shape"], stamp, flush=True)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("tags", nargs="+")
    p.add_argument("--alternate", action="store_true")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    with alt.protocol() if a.alternate else nullcontext():
        for name in a.tags:
            run(name, a.check)
