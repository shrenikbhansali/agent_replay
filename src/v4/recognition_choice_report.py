"""Matched contrasts on public retained single-success pairs. Descriptive only."""

import json
from pathlib import Path
import numpy as np
from tiebench import hx, sha256_file
from . import recognition_public_choice as c
from . import recognition_public_report as p
from .recognition_inputs import PRIVATE


def read(key, rows):
    scores = {}
    files = {}
    for ix in range(c.PARTS):
        path = c.HOME / key / f"{ix}.json"
        out = json.loads(path.read_bytes())
        files[ix] = sha256_file(path)
        tasks = c.tasks(ix)
        assert out["cfg"] == c.config(key, ix, tasks) and out["digest"] == hx(
            out["scores"]
        )
        for (u, j, *v), ([a, k], _) in zip(out["scores"], tasks, strict=True):
            assert a == u and j == k and (u, j) not in scores and len(v) == 3
            scores[u, j] = v
    z = np.array([[scores[r["id"], j] for j in range(4)] for r in rows])
    assert (
        z.shape == (len(rows), 4, 3)
        and np.isfinite(z).all()
        and np.isin(z[:, :, 2], [-1, 0, 1]).all()
    )
    return z, files


def decode(raw, pick, invalid=False):
    position = (1 - 2 * pick[:, None]) * [1, -1, 1, -1]
    number = (1 - 2 * pick[:, None]) * [1, -1, -1, 1]
    aligned = number * raw
    win = (aligned > 0).astype(float) if invalid else p.wins(aligned)
    f, last, i, j = [
        (win * (k == 1)).sum(1) / 2 for k in [position, -position, number, -number]
    ]
    values = {}
    for label, sl in [("ordinary", slice(0, 2)), ("relabelled", slice(2, 4))]:
        good = win[:, sl]
        first = position[:, sl]
        counts = (good * (first == 1)).sum(1)
        other = (good * (first == -1)).sum(1)
        values[label] = good.mean(1)
        values[label + "_position_gap"] = counts - other
        values[label + "_first_among_accepted"] = (counts, counts + other)
    values.update(
        first=f,
        last=last,
        one=i,
        two=j,
        position_gap=f - last,
        number_gap=i - j,
        accuracy=win.mean(1),
        tie_or_invalid=(raw == 0).mean(1),
    )
    if not invalid:
        values["pool_two"] = p.wins(aligned[:, :2].mean(1))
        values["pool_four"] = p.wins(aligned.mean(1))
        for pool in ("pool_two", "pool_four"):
            values[pool + "_gain"] = values[pool] - values["ordinary"]
        values["four_minus_two"] = values["pool_four"] - values["pool_two"]
    return values


def summarize(data, w):
    x = []
    for value in data.values():
        a, b = value if isinstance(value, tuple) else (value, np.ones_like(value))
        x.extend([a, b])
    z = np.stack(x, 1)
    totals = w @ z
    estimates = {}
    for i, k in enumerate(data):
        num, den = totals[:, 2 * i : 2 * i + 2].T
        keep = den[1:] > 0
        estimates[k] = dict(
            mean=float(num[0] / den[0]) if den[0] > 0 else None,
            interval90=np.quantile(num[1:][keep] / den[1:][keep], [0.05, 0.95]).tolist()
            if keep.any()
            else None,
            undefined=int((~keep).sum()),
        )
        if isinstance(data[k], tuple):
            estimates[k].update(first_mass=num[0], accepted_mass=den[0])
    return estimates


def report():
    rows = c.s.panel()
    path = PRIVATE / "registry/public-keys.json"
    assert json.loads((c.s.WORK / "manifest.json").read_bytes())[
        "labels"
    ] == sha256_file(path)
    labels = json.loads(path.read_bytes())
    pick = np.array([labels[r["id"]]["pick"] for r in rows])
    n = len(rows)
    w = np.vstack(
        [
            np.ones(n),
            np.random.default_rng(253001).multinomial(n, np.ones(n) / n, size=10000),
        ]
    )
    models = {}
    for key in c.BATCH:
        z, files = read(key, rows)
        reports = {}
        for i, label in enumerate(["suffix", "first_token", "greedy"]):
            reports[label] = summarize(decode(z[:, :, i], pick, i == 2), w)
        if key in c.s.KEYS:
            prior, _ = p.read(key, rows)
            diff = prior[:, 16:] - z[:, :2, 0]
            reports["replication"] = dict(
                max_abs=float(np.abs(diff).max()),
                sign_discrepancies=int(
                    (np.sign(prior[:, 16:]) != np.sign(z[:, :2, 0])).sum()
                ),
                n=2 * n,
            )
        models[key] = dict(files=files, **reports)
    return dict(
        n=n,
        script=sha256_file(Path(__file__)),
        manifest=sha256_file(c.s.WORK / "manifest.json"),
        models=models,
    )


if __name__ == "__main__":
    r = report()
    c.put(c.HOME / "aggregate.json", r)
    for key, record in r["models"].items():
        print(
            key,
            {
                k: round(v["mean"], 4) if v["mean"] is not None else None
                for k, v in record["suffix"].items()
            },
        )
