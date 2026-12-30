"""Paired development contrasts for public question substitutions."""

import json
from pathlib import Path
import numpy as np
from tiebench import sha256_file, hx
from .recognition_inputs import PRIVATE
from . import recognition_public_score as s


def read(key, rows):
    results = {}
    files = {}
    for i in range(s.PARTS):
        tasks = s.tasks(i)
        path = s.HOME / key / f"{i}.json"
        block = json.loads(path.read_bytes())
        assert block["cfg"] == s.config(key, i, tasks)
        assert block["digest"] == hx(block["scores"])
        files[i] = sha256_file(path)
        for (u, j, x), ([a, k], _) in zip(block["scores"], tasks, strict=True):
            assert u == a and k == j and (u, j) not in results
            results[u, j] = x
    assert len(results) == 18 * len(rows)
    z = np.array([[results[r["id"], j] for j in range(18)] for r in rows])
    assert np.isfinite(z).all()
    return z, files


def wins(x):
    return (x > 0).astype(float) + 0.5 * (x == 0)


def decode(scores, pick, rows):
    sign = 1 - 2 * pick
    y = scores[:, :16].reshape(-1, 4, 2, 2)
    delta = (y[:, :, 0] - y[:, :, 1]) * sign[:, None, None] * np.array([1, -1])
    isolated = wins(delta.mean(-1))
    order = scores[:, 16:] * sign[:, None] * np.array([1, -1])
    correct = wins(order)
    lengths = np.array([[len(u) for u in r["solutions"]] for r in rows])
    bare = np.array([[len(u) for u in r["values"]] for r in rows])
    original, distractor, box, nullbox = isolated.T
    metrics = dict(
        full=original,
        distractor=distractor,
        boxed=box,
        boxed_distractor=nullbox,
        full_gap=original - distractor,
        boxed_gap=box - nullbox,
        interaction=(original - distractor) - (box - nullbox),
        pair_original=correct[:, 0],
        pair_reversed=correct[:, 1],
        pair_mean=correct.mean(1),
        strict_consistency=(order[:, 0] * order[:, 1] > 0).astype(float),
        order_tie=np.any(order == 0, axis=1).astype(float),
        isolated_tie=(original == 0.5).astype(float),
        shorter=wins((lengths[:, 1] - lengths[:, 0]) * sign),
        shorter_value=wins((bare[:, 1] - bare[:, 0]) * sign),
    )
    for j, name in enumerate(("full", "distractor", "boxed", "boxed_distractor")):
        for k in (0, 1):
            metrics[f"{name}_map{k}"] = wins(delta[:, j, k])
    conditional = {}
    for name, mask in [
        ("correct", original == 1),
        ("incorrect", original == 0),
        ("tie", original == 0.5),
    ]:
        conditional[name] = dict(
            n=int(mask.sum()),
            accuracy=float(correct[mask].mean()) if mask.any() else None,
            wrong_both=int(np.sum(mask & np.all(order < 0, axis=1))),
            wrong_one=int(np.sum(mask & (order[:, 0] * order[:, 1] < 0))),
        )
    return metrics, conditional


def report():
    rows = s.panel()
    keyfile = PRIVATE / "registry/public-keys.json"
    manifest = json.loads((s.WORK / "manifest.json").read_bytes())
    assert sha256_file(keyfile) == manifest["labels"]
    keys = json.loads(keyfile.read_bytes())
    pick = np.array([keys[r["id"]]["pick"] for r in rows])
    rng = np.random.default_rng(253001)
    n = len(rows)
    draws = 10000
    weights = rng.multinomial(n, np.ones(n) / n, size=draws).astype(float) / n
    # Additional sensitivity jointly resamples each reciprocal swap (or final triple).
    ix = {r["id"]: j for j, r in enumerate(rows)}
    clusters = s.match(rows)
    count = len(clusters)
    w = rng.multinomial(count, np.ones(count) / count, size=draws)
    grouped = np.zeros_like(weights)
    for j, g in enumerate(clusters):
        for u in g:
            grouped[:, ix[u]] = w[:, j]
    grouped /= grouped.sum(1, keepdims=True)
    results = {}
    for key in s.KEYS:
        scores, files = read(key, rows)
        data, subsets = decode(scores, pick, rows)
        x = np.stack(list(data.values()), 1)
        lo, hi = np.quantile(weights @ x, [0.05, 0.95], axis=0)
        lower, upper = np.quantile(grouped @ x, [0.05, 0.95], axis=0)
        estimates = {
            k: dict(
                mean=float(x[:, j].mean()),
                paired90=[lo[j], hi[j]],
                swap_cluster90=[lower[j], upper[j]],
            )
            for j, k in enumerate(data)
        }
        results[key] = dict(
            files=files, estimates=estimates, pair_given_isolated=subsets
        )
    return dict(
        script=sha256_file(Path(__file__)),
        panel=manifest,
        swap_clusters=count,
        original_first=int((pick == 0).sum()),
        models=results,
    )


if __name__ == "__main__":
    output = report()
    s.put(s.HOME / "aggregate.json", output)
    for k, v in output["models"].items():
        print(k, {a: round(b["mean"], 4) for a, b in v["estimates"].items()})
