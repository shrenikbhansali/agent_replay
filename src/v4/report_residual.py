"""Finite-population reader trials on top of the locked replacement matrix."""

import argparse
from collections import defaultdict
import numpy as np
from tiebench import sha256_file, save_json, load_json
from . import REPORT
from .audit import Audit
from .decision import scores, trials, gains
from .forecast import ALTS, OLD, MODELS, LOCK
from .banks import load_panel
from .report_forecast import STAMP, PRIMARY, read_cell
from .published import panel as sql_bank
from .transport import PAIR
from .report_transport import checked as checked_sql

ARMS = {**PRIMARY, "public_bird": ["first", "last"], "spider": ["first", "last"]}
ROOT = REPORT / "residual"


def collect(task, reader, arm, reps):
    panels = []
    receipts = []
    if task in OLD:
        assert sha256_file(LOCK) == STAMP
        cfg = load_json(LOCK)[task]
        names = [OLD[task][0], *ALTS[task]]
        other = OLD[task][1]
        p = load_panel(task, models=[*names, other])
        assert p.hashes == cfg["hashes"]
        for j in reps:
            matrix, _, rec = read_cell(task, reader, arm, j, 0, p, cfg)
            panels.append(matrix / 100.0)
            receipts.append(rec["receipt"])
    else:
        tag = task.removeprefix("public_")
        p = sql_bank(tag)
        names = list(PAIR[:2])
        other = PAIR[-1]
        for j in reps:
            grades, _, meta = checked_sql(tag, reader, arm, j)
            panels.append(grades["success"])
            receipts.append(meta["receipt"])
    return p, names, other, np.stack(panels), receipts


def surrogates(p, names, partner, original):
    x = p.ok[names[0]]
    y = p.ok[partner]
    methods = defaultdict(list)
    for base in original:
        audit = Audit(x, y, base)
        panels = []
        for m in names[1:]:
            cand = audit.predict(p.ok[m], p.signal[m])
            np.testing.assert_allclose(
                audit.forecast(p.ok[m]), (cand["shifted"] - base).mean(axis=1), atol=1.0e-10
            )
            panels.append(cand)
        for k in panels[0]:
            methods[k].append(np.stack([r[k] for r in panels]))
    return {k: np.stack(v) for k, v in methods.items()}


def decompose(p, names, other, matrix):
    x = p.ok[names[0]]
    y = p.ok[other]
    decom = {}
    delta = gains(matrix.transpose(0, 3, 1, 2)).transpose(0, 2, 3, 1)
    for j, m in enumerate(names[1:]):
        z = p.ok[m]
        masks = dict(
            same=(x == z),
            both_fail=(x == z) & (z + y == 0),
            both_pass=(x == z) & (z + y == 2),
            same_conflict=(x == z) & (z != y),
            new_conflict=(x != z) & (z != y),
            removed_conflict=(x != z) & (z == y),
            changed=x != z,
        )
        assert np.array_equal(masks["new_conflict"] | masks["removed_conflict"], masks["changed"])
        decom[m] = {}
        for k, mask in masks.items():
            a = delta[:, j][:, :, mask]
            decom[m][k] = dict(
                n=int(mask.sum()),
                net=a.sum(-1).astype(int).tolist(),
                up=(a > 0).sum(-1).tolist(),
                down=(a < 0).sum(-1).tolist(),
            )
    return decom


def summarize_draws(outcomes, point, truth):
    metric = scores(100 * point, 100 * truth)
    means = {k: float(v.mean()) for k, v in metric.items()}
    if point.ndim == 4:
        means["trial_mae_p90"] = float(np.percentile(metric["gain_mae"], 90))
        means["perfect_action"] = float(np.mean(metric["regret"] < 1.0e-7))
        means["average_policy_regret"] = float(
            scores(100 * point.mean(1), 100 * truth.mean(0))["regret"].mean()
        )
    outcomes.update(means)


def residual_trial(matrix, proxy, sampler):
    s, a, t, n = matrix.shape
    assert t == 2 and proxy.shape == (s, a - 1, t, n)
    truth = matrix.mean(-1)
    extra = matrix[:, 1:]
    residual = extra - proxy
    flat = residual.reshape(-1, n)
    f = proxy.mean(-1)
    frozen = np.concatenate((truth[:, :1], f), axis=1)
    result = dict(variance=(1.0e4 * residual.var(-1, ddof=1)).tolist(), fixed={})
    summarize_draws(result["fixed"], frozen, truth)
    for m, weight in sampler:
        assert len(weight.shape) == 2 and weight.shape[1] == n
        avg = (weight @ flat.T).reshape((len(weight), s, a - 1, t))
        sq = (weight @ (flat**2).T).reshape(avg.shape)
        variance = np.maximum(0, sq - avg**2) * m / (m - 1)
        se = np.sqrt((1 - m / n) * variance / m)
        pred = avg + f
        miss = np.abs(pred - truth[:, 1:])
        exact = 100 * np.sqrt((1 - m / n) * residual.var(-1, ddof=1) / m)
        out = dict(
            n=m,
            calls=(a - 1) * 2 * m,
            rms=float(np.sqrt((miss**2).mean()) * 100),
            exact_rms=float(np.sqrt((exact**2).mean())),
            nominal_coverage=float(np.mean(miss <= 1.95996398454 * se + 1.0e-10)),
            zero_width=float(np.mean(se < 1.0e-9)),
            mean_width=float(np.mean(2 * 1.95996398454 * se) * 100),
            per_action_mae=(100 * miss.mean(axis=0)).tolist(),
            mean_bias=float((pred - truth[:, 1:]).mean() * 100),
        )
        fixed = np.broadcast_to(truth[:, :1], (len(weight), s, 1, t))
        full = np.concatenate((fixed, pred), axis=2)
        summarize_draws(out, full, truth)
        result[str(m)] = out
    return result


def evaluate(p, names, partner, matrix, *, sizes=(32, 64, 128), draws=2000):
    n = len(p.rows)
    assert matrix.shape[1:] == (len(names), 2, n) and np.isin(matrix, [0, 1]).all()
    proxy = surrogates(p, names, partner, matrix[:, 0])
    sampler = list(trials(n, sizes, draws, seed=140540))
    results = {}
    for key, m in proxy.items():
        results[key] = residual_trial(matrix, m, sampler)
    raw = {}
    for size, weight in sampler:
        z = (weight @ matrix.reshape(-1, n).T).reshape((draws, *matrix.shape[:-1]))
        raw[str(size)] = {}
        summarize_draws(raw[str(size)], z, matrix.mean(-1))
    return dict(
        names=names,
        partner=partner,
        n=n,
        draws=draws,
        methods=results,
        legacy_raw=raw,
        changes=decompose(p, names, partner, matrix),
    )


def merged(studies):
    keys = [
        "gain_mae",
        "regret",
        "fixed0",
        "fixed1",
        "exact_rms",
        "rms",
        "nominal_coverage",
        "zero_width",
        "mean_width",
        "perfect_action",
        "slot_mae",
        "direction",
        "ignored_upgrade",
    ]

    def summary(arr):
        return {k: float(np.mean([v[k] for v in arr])) for k in keys if k in arr[0]}

    out = {}
    for m in studies[0]["methods"]:
        out[m] = {
            k: summary([x["methods"][m][k] for x in studies]) for k in ("fixed", "32", "64", "128")
        }
        exact = {k: v["exact_rms"] for k, v in out[m].items() if k != "fixed"}
        assert all(x >= 0 for x in exact.values())
        for k in ("32", "64", "128"):
            rms = [x["methods"][m][k]["exact_rms"] for x in studies]
            out[m][k]["balanced_rms"] = float(np.sqrt(np.mean(np.square(rms))))
    out["legacy_raw"] = {k: summary([x["legacy_raw"][k] for x in studies]) for k in ("32", "64", "128")}
    return out


def panel(task, reps, arms, tag):
    out = {}
    sources = {}
    for reader in MODELS:
        for arm in arms:
            p, names, y, matrix, receipts = collect(task, reader, arm, list(range(1, reps + 1)))
            result = evaluate(p, names, y, matrix)
            result.update(
                receipts=receipts, hashes=p.hashes, reader=reader, arm=arm, reps=reps, task=task
            )
            file = ROOT / f"{task}_{reader}_{arm}_{reps}s.json"
            out[file.name] = result
            sources[file.name] = save_json(file, result, overwrite=True)
    agg = merged(list(out.values()))
    report = dict(inputs=sources, task=task, arms=arms, reps=reps, macro=agg)
    save_json(ROOT / f"{task}_{tag}_{reps}s.json", report, overwrite=True)
    for name, d in agg.items():
        print(
            name,
            [(round(d[k]["gain_mae"], 2), round(d[k]["regret"], 2)) for k in ["32", "64", "128"]],
            "coverage32",
            round(d["32"].get("nominal_coverage", -1), 3),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=ARMS)
    parser.add_argument("--reps", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--arms")
    parser.add_argument("--tag", default="primary")
    a = parser.parse_args()
    panel(a.task, a.reps, a.arms.split(",") if a.arms else ARMS[a.task], a.tag)
