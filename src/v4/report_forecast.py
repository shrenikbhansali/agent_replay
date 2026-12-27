"""Score the locked replacement matrix and its strongest cheap alternatives.

Use only CPU-regraded saved responses. Retaining either original order is a
candidate. Report both a deployed checkpoint and an action for an average policy.
"""

import argparse
import numpy as np
from tiebench import load_json, save_json, sha256_file
from . import RUN, REPORT
from .banks import load_panel
from .forecast import LOCK, OLD, ALTS, SEED, MODELS, ARMS, prior_scores, forecast
from .decision import action, gains, from_gains, scores, trial_scores, cluster_boot

STAMP = "ee270631410920f527ce1f818404d3d5a8e4e6f9cad86b01d8b56e3ed5c90104"
PRIMARY = {"bird": ["first", "last"], "tab": ["first_stress", "last_stress"]}


def read_cell(task, reader, arm, rep, role, p, lock):
    seed = SEED[task] + rep - 1
    spec = lock["readers"][reader + "_" + arm][str(seed)]
    old, meta = prior_scores(p, task, reader, arm, seed)
    assert meta == {k: v for k, v in spec["meta"].items() if k != "adapter"}
    assert old.sum(axis=1).tolist() == spec["prior_n_correct"]
    if role:
        old = old[::-1]
    path = RUN / "generative" / f"{task}_{reader}_{arm}_{seed}" / f"role{role}"
    check = load_json(path / "checked.json")
    assert check["verified"] and check["manifest"] == sha256_file(path / "complete.json")
    assert check["n"] == len(p.rows) and check["scores"] == sha256_file(path / "scores.json")
    assert check["columns"] == ["pass", "copy0", "copy1", "tokens", "truncated"]
    assert load_json(path / "complete.json")["locked"] == STAMP
    scored = load_json(path / "scores.json")
    history = OLD[task][role]
    fixed = OLD[task][1 - role]
    x, y = p.ok[history], p.ok[fixed]
    observed = [old]
    estimates = {}
    costs = {}
    details = {}
    for m in ALTS[task]:
        z = p.ok[m]
        guess = spec["changes"][history][m]
        assert guess == forecast(x, y, z, old)
        for k, v in guess.items():
            estimates.setdefault(k, []).append(v)
        arr = np.array([scored[f"{m}_{j}"] for j in (0, 1)])
        assert arr.shape == (2, len(x), 5) and np.isin(arr[:, :, :3], [0, 1]).all()
        current = arr[:, :, 0]
        observed.append(current)
        copied = np.any(arr[:, :, 1:3], axis=2)
        costs[m] = dict(
            calls=2 * len(x),
            tokens=int(arr[:, :, 3].sum()),
            truncated=int(arr[:, :, 4].sum()),
            capped=int((arr[:, :, 3] == (224 if task == "bird" else 256)).sum()),
        )
        masks = dict(
            new_only=(z > x),
            lost=(x > z),
            unchanged=(x == z),
            **{f"state{j}": 2 * z + y == j for j in range(4)},
        )
        details[m] = {}
        for label, mask in masks.items():
            details[m][label] = dict(
                n=int(mask.sum()),
                old=old[:, mask].sum(axis=1).tolist(),
                new=current[:, mask].sum(axis=1).tolist(),
                copied=copied[:, mask].sum(axis=1).tolist(),
                correct_copy=(current * copied)[:, mask].sum(axis=1).tolist(),
            )
    record = dict(
        seed=seed,
        receipt=sha256_file(path / "checked.json"),
        costs=costs,
        prior_support=np.bincount(2 * x + y, minlength=4).tolist(),
        details=details,
    )
    return np.array(observed, dtype=float) * 100, estimates, record


def forecast_report(items, estimates, names, groups, preferred, draws=5000, trials=2000):
    """Questions are the final axis, with all entries in percentage points."""
    truth = items.mean(-1)
    assert truth.ndim == 3 and truth.shape[1:] == (len(names), 2)
    assert all(x.shape == truth.shape for x in estimates.values())
    trial = trial_scores(items, estimates, names, draws=trials)
    boot, drawsets = cluster_boot(items, estimates, groups, draws=draws)
    summary = {}
    best = truth.mean(axis=0)
    for method, est in estimates.items():
        indiv = scores(est, truth)
        ensemble = scores(est.mean(axis=0), best)
        contrast = {}
        for bkey in ["gain_mae", "regret"]:
            diff = drawsets[method][bkey] - drawsets[preferred][bkey]
            contrast[bkey] = np.percentile(diff, [2.5, 97.5]).tolist()
        summary[method] = dict(
            point={k: float(v.mean()) for k, v in indiv.items()},
            by_seed={k: v.tolist() for k, v in indiv.items()},
            mean_policy={k: float(v) for k, v in ensemble.items()},
            decision=action(est.mean(axis=0), names),
            per_seed_action=[action(x, names) for x in est],
            interval=boot[method],
            vs_preferred_ci95=contrast,
            model_gain=gains(est).mean(0).tolist(),
        )
    return dict(
        optimum=action(best, names),
        best_per_seed=[action(x, names) for x in truth],
        actions=names,
        absolute=truth.tolist(),
        realized_gain=gains(truth).mean(0).tolist(),
        methods=summary,
        trials=trial,
        nboot=draws,
    )


def score(task, reader, arm, reps, role, draws=5000, trials=2000):
    lock = load_json(LOCK)[task]
    assert sha256_file(LOCK) == STAMP
    p = load_panel(task, models=OLD[task] + ALTS[task])
    assert p.hashes == lock["hashes"]
    names = [OLD[task][role], *ALTS[task]]
    cells = [read_cell(task, reader, arm, rep, role, p, lock) for rep in reps]
    items = np.stack([x[0] for x in cells])
    incumbent = items[:, 0].mean(axis=-1)
    estimates = {k: from_gains(incumbent, np.stack([x[1][k] for x in cells])) for k in cells[0][1]}
    study = forecast_report(items, estimates, names, p.cluster, "pooled", draws, trials)
    if task == "tab":
        seen = {r["question_hash"] for r in load_panel("tab", "train", ["gr8", "phi14"]).rows}
        novel = np.array([r["question_hash"] not in seen for r in p.rows])
        assert novel.sum() == 335
        study["no_question_reuse"] = {
            k: {
                name: float(w.mean()) for name, w in scores(est, items[:, :, :, novel].mean(-1)).items()
            }
            for k, est in estimates.items()
        }
    print(task, reader, arm, len(reps), "best", study["optimum"])
    for k, v in study["methods"].items():
        print(
            k,
            "mae",
            round(v["point"]["gain_mae"], 2),
            "regret",
            round(v["point"]["regret"], 2),
            "choose",
            v["decision"],
        )
    return dict(
        task=task,
        reader=reader,
        arm=arm,
        reps=reps,
        role=role,
        digest=STAMP,
        n=len(p.rows),
        input_receipts=[x[2] for x in cells],
        study=study,
    )


def aggregate(panels):
    def avg(data):
        return {k: float(np.mean([x[k] for x in data])) for k in data[0]}

    out = {}
    keys = panels[0]["study"]["methods"]
    for k in keys:
        out[k] = {
            t: avg([x["study"]["methods"][k][t] for x in panels]) for t in ["point", "mean_policy"]
        }
    for m in ["32", "64", "128"]:
        for k in ["paired_trial", "raw_trial", *keys]:
            a = [x["study"]["trials"][m]["metrics"][k] for x in panels]
            out.setdefault(k, {})[m] = {
                name: avg([v[name] for v in a]) for name in ["full", "disjoint"]
            }
    return out


def combine(task, reps, role, arms, tag):
    paths = [
        REPORT / "forecast" / f"{task}_{r}_{a}_r{role}_{len(reps)}s.json" for r in MODELS for a in arms
    ]
    panels = [load_json(path) for path in paths]
    assert all(
        x["digest"] == STAMP and x["reps"] == reps and x["task"] == task and x["role"] == role
        for x in panels
    )
    result = aggregate(panels)
    print(task, reps, arms)
    for k, v in result.items():
        x = v.get("point", v["128"]["full"])
        print(k, *[round(x[n], 3) for n in ["gain_mae", "regret", "fixed0", "fixed1"]])
    save_json(
        REPORT / "forecast" / f"{task}_{tag}_r{role}_{len(reps)}s.json",
        dict(
            inputs={f.name: sha256_file(f) for f in paths},
            arms=arms,
            reps=reps,
            role=role,
            macro=result,
        ),
        overwrite=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=OLD)
    p.add_argument("--reader", choices=MODELS)
    p.add_argument("--arm")
    p.add_argument("--reps", type=int, choices=[1, 2, 3], default=3)
    p.add_argument("--role", type=int, choices=[0, 1], default=0)
    p.add_argument("--combine", action="store_true")
    p.add_argument("--tag", default="primary")
    args = p.parse_args()
    reps = list(range(1, args.reps + 1))
    if args.combine:
        arms = args.arm.split(",") if args.arm else PRIMARY[args.task]
        combine(args.task, reps, args.role, arms, args.tag)
    else:
        assert args.reader and args.arm in ARMS[args.task] and (args.arm != "base" or args.reps == 1)
        d = score(args.task, args.reader, args.arm, reps, args.role)
        save_json(
            REPORT
            / "forecast"
            / f"{args.task}_{args.reader}_{args.arm}_r{args.role}_{args.reps}s.json",
            d,
            overwrite=True,
        )
