"""Design variance of five-pair sampling at fixed PPE prompts, outcomes and scalar scores."""

import argparse
from pathlib import Path

import numpy as np

from tiebench import load_json, save_json, sha256_file
from .style_data import PUBLIC, PPE, ppe
from . import leader_transfer

import variance as v


def run(check):
    sources = PUBLIC.parent
    plan = Path(v.__file__).resolve().parents[2] / "prereg/v4_pair_variance.md"
    assert sha256_file(plan) == v.PROTOCOL
    old = load_json(sources / "ppe.json")
    current = load_json(PUBLIC / "ppe.json")
    models = leader_transfer.scores()
    ref = {}
    results = {}
    rng = np.random.Generator(np.random.PCG64(v.SEED))
    names = old["models"][:-1] + models["names"]
    assert len(names) == 16
    for t in ppe.TASKS:
        x, meta = ppe.load(PPE, t)
        assert meta["models"] == old["models"]
        z = np.concatenate([x["scores"][:, :, :13], models[t]], axis=2)
        y = x["y"]
        mu, parts = v.moments(y, z)
        samples = v.redraw(y, z, rng)
        orig, side, observed = v.published(y, z, x["original"])
        previous = old["panels"][t]["values"]
        new = current["tables"][t]["accuracy"]

        def get(key):
            return np.r_[np.array(previous[key][:13]) / 100.0, new[key]]

        np.testing.assert_allclose(orig, get("released"), rtol=0, atol=1e-12)
        np.testing.assert_allclose(side, get("within_side"), rtol=0, atol=1e-12)
        np.testing.assert_allclose(mu, get("cross32"), rtol=0, atol=1e-12)
        best = z == z.max(1, keepdims=True)
        utility = ((best * y[:, :, None]).sum(1) / best.sum(1)).mean(0)
        np.testing.assert_allclose(utility, get("top32"), rtol=0, atol=1e-12)
        ref[t] = dict(
            n=len(y),
            released=orig,
            same_side=side,
            tight=get("uniform"),
            all_slots=mu,
            all_observed=observed,
            utility=utility,
            moments=parts,
            trials=samples,
        )
        print("prepared", t, flush=True)
    ref["macro"] = v.merge(list(ref.values()))
    for key, p in ref.items():
        data = v.describe(p)
        results[key] = data
        contrast = data["subsets"]["original"]
        print(
            key,
            [
                (
                    g,
                    round(q["sd_pp"]["typical"], 3),
                    round(q["reduction"]["typical"], 3),
                )
                for g, q in contrast["summary"].items()
            ],
            "errors",
            [
                (k, round(z["median_error"], 4), round(z["max_error"], 4))
                for k, z in data["methods"].items()
            ],
            flush=True,
        )
    report = dict(
        names=names,
        design=v.PROTOCOL,
        draws=v.REDRAW,
        seed=v.SEED,
        software=np.__version__,
        results=results,
        inputs=[
            sha256_file(k)
            for k in (
                sources / "ppe.json",
                PUBLIC / "ppe.json",
                leader_transfer.__file__,
                v.__file__,
                __file__,
            )
        ],
    )
    path = sources / "variance.json"
    if path.is_file() or check:
        assert load_json(path) == report
    else:
        print(save_json(path, report))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    run(**vars(cli.parse_args()))
