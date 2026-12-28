"""Post-review simple effects within the existing four-cell factorial.

The direction of each difference is F minus L. All effects are unscaled gap
differences, so a magnitude above 100 percentage points is possible.
"""

import argparse
import numpy as np
from tiebench import sha256_file, save_json, load_json
from . import report_opposition as old
from . import opposition as study
from .cross_metrics import intstats, sampler

ROOT = study.REPORT / study.REPORT_KEY
FIXED = {
    "suffix_first": ("allF", "oppL"),
    "suffix_last": ("oppF", "allL"),
    "root_first": ("allF", "oppF"),
    "root_last": ("oppL", "allL"),
}


def contrast(gaps):
    return {key: gaps[left] - gaps[right] for key, (left, right) in FIXED.items()}


def estimate(gaps, groups):
    # Pair all displayed orders, fits and questions. Match the original
    # 10,000 common bootstrap draws, including in the interaction contrast.
    ids, idx = np.unique(groups, return_inverse=True)
    m = len(ids)
    rng = np.random.default_rng(141901)
    weight = rng.multinomial(m, np.ones(m) / m, size=10000)
    seed = {k: rng.multinomial(k, np.ones(k) / k, size=10000) / k for k in (1, 2, 3)}
    value = contrast(gaps)
    result, draws = {}, {}
    general = sampler(groups)
    for name, raw in value.items():
        each, draw, leave = intstats(
            raw, (idx, np.ones(len(groups), int)), weight, seed[3]
        )
        z = general(raw)
        np.testing.assert_allclose(z["per_seed"], each)
        np.testing.assert_allclose(z["loco"], [leave.min(), leave.max()])
        np.testing.assert_allclose(z["ci95"], np.percentile(draw, [2.5, 97.5]))
        z["adjusted24"] = np.percentile(draw, [2.5 / 24, 100 - 2.5 / 24]).tolist()
        result[name] = z
        draws[name] = draw

    def relative(z):
        return np.minimum(z["suffix_first"], z["suffix_last"]) - np.maximum(
            np.abs(z["root_first"]), np.abs(z["root_last"])
        )

    # Exploratory separation between the smallest first-choice effect
    # and the largest absolute suffix effect within the same panel.
    q = relative(draws)
    pt = relative({k: v["point"] for k, v in result.items()})
    gap = dict(
        point=float(pt),
        per_seed=relative(
            {k: np.array(v["per_seed"]) for k, v in result.items()}
        ).tolist(),
        ci95=np.percentile(q, [2.5, 97.5]).tolist(),
    )
    return result, gap


def analyze(task, reader):
    mode = "python" if task == "apps" else "sql"
    path = ROOT / f"{task}_{reader}_3s_fork.json"
    previous = load_json(path)
    assert previous["program"] == sha256_file(old.__file__)
    assert previous["verified"] and previous["seeds"] == list(study.SEEDS)
    panel, _, _, indices = study.sample_bank(task)
    labels = [panel.ok[k][indices].astype(int) for k in study.PAIR[mode]]
    assert np.all(labels[0] + labels[1] == 1)
    item = {}
    for arm in study.ARMS[:4]:
        scores = []
        for seed in study.SEEDS:
            source = study if arm.startswith("opp") else study.t
            (grades, _), _, _, digest = old.read(
                panel, indices, task, mode, reader, arm, seed, source
            )
            assert digest == previous["receipts"][f"{arm}_{seed}"]["receipt"]
            key = "pass" if mode == "python" else "success"
            x, y = (
                np.array([z[key] for z in grades[v]], int) for v in ("plain0", "plain1")
            )
            scores.append((x - y) * (labels[0] - labels[1]))
        item[arm] = np.array(scores)
        np.testing.assert_allclose(
            100 * item[arm].mean(1), previous["service"][arm]["gap"]["per_seed"]
        )
    contrasts, spread = estimate(item, panel.cluster[indices])
    return dict(
        file=sha256_file(path),
        rows=len(indices),
        clusters=previous["groups"],
        effects=contrasts,
        spread=spread,
    )


def run(check):
    reports = {}
    for t in ("bird", "spider", "apps"):
        for r in study.PRIMARY:
            z = analyze(t, r)
            reports[t + "_" + r] = z
            print(
                t,
                r,
                [
                    (k, round(v["point"], 2), np.round(v["ci95"], 1).tolist())
                    for k, v in z["effects"].items()
                ],
            )
    out = dict(
        posthoc=True,
        script=sha256_file(__file__),
        directions={k: list(v) for k, v in FIXED.items()},
        study=study.PLAN,
        panels=reports,
    )
    path = ROOT / "fixed_credit.json"
    if not check and not path.exists():
        save_json(path, out)
    assert load_json(path) == out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
