"""Historical paired noise scenarios for a bounded development experiment."""

import json
from pathlib import Path
import os
import numpy as np
from tiebench import sha256_file
from . import ROOT, RUN, REPORT

KEYS = ("qwen3", "o37")
OUT = REPORT / "split-credit"
LOCK = ROOT / "prereg/v4_split_complement.md"
SEED = 257102
DRAWS = 10000


def resample(x):
    # Each replicate shares its sampled stems across the sampled seed pairs.
    k, n = x.shape
    rng = np.random.default_rng(SEED)
    w = rng.multinomial(n, np.full(n, 1 / n), size=DRAWS) / n
    s = rng.multinomial(k, np.full(k, 1 / k), size=DRAWS) / k
    return (s * (w @ x.T)).sum(1)


def power(key):
    prior = REPORT / f"public_order/{key}_3.json"
    path = RUN / f"public_order/{key}_3.npz"
    meta = json.loads(prior.read_bytes())
    assert meta["archive"] == sha256_file(path)
    with np.load(path, allow_pickle=False) as raw:
        mask = raw["two"] == 0
        delta = raw["Logged_pass"].astype(float) - raw["Reflect_pass"]
    x = 100 * (delta[:, mask, 0] - delta[:, mask, 1])
    assert x.shape == (3, 139)
    errors = resample(x) - x.mean()
    results = {}
    for multiplier in [1, 1.5]:
        eps = multiplier * errors
        lo = float(np.quantile(eps, 0.025))
        results[str(multiplier)] = dict(
            lower_error=lo,
            mde80=-lo - float(np.quantile(eps, 0.20)),
            detection={
                name: float(np.mean(value + eps + lo > 0))
                for name, value in [
                    ("null", 0),
                    ("small", 3),
                    ("half", x.mean() / 2),
                    ("whole", x.mean()),
                ]
            },
        )
    return dict(
        archive=meta["archive"],
        receipt=sha256_file(prior),
        baseline_pp=float(x.mean()),
        seeds=x.mean(1).tolist(),
        noise=results,
    )


def main():
    from .recognition_public_panel import save

    os.umask(0o077)
    models = {k: power(k) for k in KEYS}
    out = dict(
        plan=sha256_file(LOCK),
        source=sha256_file(Path(__file__)),
        models=models,
        seed=SEED,
        draws=DRAWS,
        passes=all(
            v["noise"]["1"]["detection"]["whole"] >= 0.8 for v in models.values()
        ),
    )
    print(out)
    OUT.mkdir(parents=True, exist_ok=True)
    save(OUT / "power.json", out)


if __name__ == "__main__":
    main()
