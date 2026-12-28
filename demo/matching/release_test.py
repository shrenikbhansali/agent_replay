"""Percentile of the released gap for a fixed pair and the probability of ties."""

import argparse
from collections import Counter
from fractions import Fraction as Q
from hashlib import sha256
from itertools import permutations
from math import factorial, prod
from pathlib import Path
import json
import numpy as np

from paired_check import distribution, failure
from public_gpqa import choices
from binary_law import decimal


def test_weights(bits, display, n):
    good, bad, side, options = choices(bits, display)
    assert len(options) == n
    allowed = set(options)
    by_unit = Counter((y, s) for y, s in zip(bad, side, strict=True))
    many = prod(factorial(k) for k in by_unit.values())
    count = Counter()
    free = Counter()
    for vals in permutations(range(5)):
        key = tuple(bad[i] for i in vals)
        if key in allowed:
            free[key] += 1
            if all(side[i] == side[j] for i, j in enumerate(vals)):
                count[key] += 1
    assert set(count) == allowed == set(free)
    assert set(count.values()) == {many}
    assert set(free.values()) == {prod(factorial(k) for k in Counter(bad).values())}
    return many


def release(folder, name, raw):
    entry = json.loads((folder / "panels.json").read_bytes())[name]
    path = folder / (name + ".npz")
    assert sha256(path.read_bytes()).hexdigest() == entry["sha"]
    with np.load(path, allow_pickle=False) as data:
        rows = np.split(data["options"].astype(np.int64), np.cumsum(data["sizes"])[:-1])
        chosen = data["index"]
    means = [
        sum(Q(int(x[:, j].sum()), len(x)) for x in rows)
        for j in range(rows[0].shape[1])
    ]
    order = sorted(range(len(means)), key=lambda j: -means[j])
    # Keep the pair chosen by exact expectation. Other ranks can move.
    assert order[:2] == entry["order"][:2] and means[order[1]] > means[order[2]]
    a, b = order[:2]
    gap = [(x[:, a] - x[:, b]).tolist() for x in rows]
    mu = means[a] - means[b]
    obs = sum(r[v] for r, v in zip(gap, chosen, strict=True))
    assert obs == entry["reference"][a] - entry["reference"][b]
    law = distribution(gap)
    assert law.get(obs, 0) > 0 and prod(map(len, gap)) % sum(law.values()) == 0
    assert Q(sum(k * m for k, m in law.items()), sum(law.values())) == mu
    low = failure(law, obs)
    hi = failure(law, obs + 1)
    assert 0 <= low < hi <= 1
    var = sum(m * (k - mu) ** 2 for k, m in law.items()) / sum(law.values())
    item = dict(
        pair=[a, b],
        expected_order=order,
        released_order=entry["order"],
        names=[entry["names"][k] for k in [a, b]],
        n=len(rows),
        denominator=entry["denominator"],
        observed=obs,
        mean=str(mu),
        variance=str(var),
        spread=str(max(means) - min(means)),
        minimum=min(law),
        maximum=max(law),
        below=decimal(low),
        inclusive=decimal(hi),
        tie=decimal(hi - low),
        percentile=decimal((hi + low) / 2),
    )
    if raw and name.startswith("original_"):
        with np.load(raw / (name.split("_", 1)[1] + ".npz"), allow_pickle=False) as x:
            y = x["y"].tolist()
            pairs = x["original"].tolist()
        counts = Counter(
            test_weights(t, p, len(v)) for t, p, v in zip(y, pairs, rows, strict=True)
        )
        item["weights"] = {str(i): j for i, j in counts.items()}
    print(
        name,
        obs,
        str(mu),
        round(float(100 * low), 2),
        round(float(100 * hi), 2),
        flush=True,
    )
    return item


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Please enable assertions.")
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--save", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    results = {
        c + "_" + t: release(args.folder, c + "_" + t, args.cache)
        for c in ["original", "joint"]
        for t in ["gpqa", "ifeval", "mmlu_pro", "math", "mbpp_plus"]
    }
    if args.save:
        if not args.check and not args.save.exists():
            with args.save.open("x") as f:
                f.write(json.dumps(results, sort_keys=True, indent=1) + "\n")
        assert json.loads(args.save.read_bytes()) == results
        print("verified", args.save.name)
