"""Lock forecasts of generative-reader returns before replacement evaluation.

Uses v3 outcomes for the incumbent pair only, plus grades of solver proposals.
Never touches previous reserves or new reader outputs.
"""

import argparse
import itertools

import numpy as np
from tiebench import load_json, save_json, sha256_file, hx
from . import ARCHIVE, REPORT
from .banks import load_panel, SPECS

OLD = {"bird": ("qwen3", "o37"), "tab": ("gr8", "phi14")}
# Exclude Mistral on BIRD from prospective scores because v3 already evaluated it.
ALTS = {
    "bird": ("gemma412", "gr8", "o332", "phi14", "q257", "q314"),
    "tab": ("gemma412", "ms24", "o332", "o37", "q257", "q314", "qwen3"),
}
SEED = {"bird": 132001, "tab": 131901}
ARMS = {
    "bird": ("first", "last", "equal", "base"),
    "tab": (
        "first_stress",
        "last_stress",
        "logged_real",
        "m1_redraw_real",
        "logged_cap",
        "m1_redraw_cap",
        "base",
    ),
}
VIEWS = {"bird": ("orig_s1", "orig_s2"), "tab": ("ord_s2_first", "ord_s1_first")}
MODELS = ("qwen3", "o37")
LOCK = REPORT / "forecast_lock.json"


def prior_run(task, reader, arm, seed):
    root = ARCHIVE / "runs/oral" / SPECS[task][0]
    prefix = {"bird": "k2_ms24", "tab": "tabmwp_v2_phi14_gr8"}[task]
    run = f"{prefix}_{reader}_{arm}_s{seed}"
    return root / (run + ("__dev" if task == "tab" else "")), root / run / "adapter"


def prior_scores(panel, task, reader, arm, seed):
    directory, adir = prior_run(task, reader, arm, seed)
    info = load_json(directory / "checked.json")
    assert info["verified"] and info["run_id"] == directory.name
    meta = load_json(directory / "complete.json")
    assert meta["scores_sha256"] == info["scores_sha256"] == sha256_file(directory / "scores.json")
    assert meta["eval_bank_sha256"] in panel.hashes.values()
    ids = [r["id"] for r in panel.rows]
    scores = load_json(directory / "scores.json")
    vals = []
    for view in VIEWS[task]:
        series = scores[view]
        assert [x["id"] for x in series] == ids
        vals.append([int(x["correct"]) for x in series])
    return np.array(vals), dict(
        scores=info["scores_sha256"], bill=sha256_file(directory / "complete.json")
    )


def invariants(x, y, outcomes):
    conflict = x != y
    winner_first = np.where(x, outcomes[0], outcomes[1])[conflict]
    winner_last = np.where(x, outcomes[1], outcomes[0])[conflict]
    assert conflict.sum() > 0
    rates = [
        float(np.mean(outcomes[:, (x == j) & (y == j)])) if ((x == j) & (y == j)).any() else float(j)
        for j in [0, 1]
    ]
    return np.array([rates[0], winner_last.mean(), winner_first.mean(), rates[1]])


def forecast(x, y, z, outcomes):
    """x incumbent, y fixed, z replacement. First row has x first, second row x last."""
    rates = invariants(x, y, outcomes)
    delta = float((z - x).mean())
    union = float((np.maximum(z, y) - np.maximum(x, y)).mean())
    mu = (rates[1] + rates[2] - 1.0) * 0.5
    slope = rates[2] - rates[1]
    excess = float(np.mean(z != y) - np.mean(x != y))
    solo = np.repeat(delta, 2)
    sign = np.array([1.0, -1.0])
    simple = (solo + sign * slope * delta) * 0.5
    by_selection = simple + mu * excess
    full = (
        by_selection
        + rates[0] * (np.mean((y + z) == 0) - np.mean((y + x) == 0))
        + (rates[3] - 1) * (np.mean(y * z) - np.mean(y * x))
    )
    check = np.array(
        [(rates[2 * z + y] - rates[2 * x + y]).mean(), (rates[2 * y + z] - rates[2 * y + x]).mean()]
    )
    np.testing.assert_allclose(full, check, atol=1e-12)
    conditional = []
    for t in range(2):
        codes = 2 * x + y
        default = rates if t == 0 else rates[[0, 2, 1, 3]]
        # Anchor-specific stationary rates, back off to swapped cells for empty strata.
        beta = np.array(
            [outcomes[t, codes == j].mean() if (codes == j).any() else default[j] for j in range(4)]
        )
        conditional.append((beta[2 * z + y] - beta[codes]).mean())
    guesses = dict(
        zero=solo * 0,
        solo=solo,
        half=solo / 2,
        oracle_change=np.repeat(union, 2),
        position=simple,
        selection=by_selection,
        pooled=full,
        by_identity=np.array(conditional),
    )
    return {k: [round(float(f * 100), 5) for f in v] for k, v in guesses.items()}


def lock():
    result = {}
    for task in OLD:
        p = load_panel(task, models=list(OLD[task] + ALTS[task]))
        spec = dict(
            n=len(p.rows),
            hashes=p.hashes,
            incumbents=OLD[task],
            alternatives=ALTS[task],
            old_counts=[int(p.ok[m].sum()) for m in OLD[task]],
            readers={},
        )
        for reader, arm in itertools.product(MODELS, ARMS[task]):
            runs = {}
            for seed in range(SEED[task], SEED[task] + (1 if arm == "base" else 3)):
                outcomes, meta = prior_scores(p, task, reader, arm, seed)
                if arm != "base":
                    old_dir, adir = prior_run(task, reader, arm, seed)
                    meta["adapter"] = sha256_file(adir / "adapter_model.safetensors")
                    if task == "tab":
                        assert (
                            meta["adapter"]
                            == load_json(old_dir / "complete.json")["train_stats"]["adapter_sha256"]
                        )
                conditions = {}
                for q in range(2):
                    designated, anchor = OLD[task][q], OLD[task][1 - q]
                    x, y = p.ok[designated], p.ok[anchor]
                    scores = outcomes if q == 0 else outcomes[::-1]
                    conditions[designated] = {m: forecast(x, y, p.ok[m], scores) for m in ALTS[task]}
                runs[str(seed)] = dict(
                    meta=meta, prior_n_correct=outcomes.sum(axis=1).tolist(), changes=conditions
                )
            spec["readers"][reader + "_" + arm] = runs
            print(
                task,
                reader,
                arm,
                "old accuracies",
                np.round(outcomes.mean(axis=1) * 100, 2),
                "prediction for Gemma (pp)",
                conditions[OLD[task][0]]["gemma412"]["pooled"],
            )
        result[task] = spec
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = lock()
    if args.check:
        assert hx(result) == hx(load_json(LOCK))
    else:
        save_json(LOCK, result)
    print("lock", sha256_file(LOCK))
