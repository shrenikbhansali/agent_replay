"""Evaluate the six development predictions and the three conditional forecasts."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results/v4/recognition-2"
KEYS = ("ms24", "q314", "o332")
SIGNS = {"ms24": 1, "q314": 1, "o332": -1}


def summarize(ties, models, metric):
    detail = {}
    for k in KEYS:
        data = [
            v[k]["both_distinct_finished"]["crossed"] for v in ties["banks"].values()
        ]

        def signed(name):
            return sum(2 * r[name] - 1 for r in data) / len(data)

        ordinary = signed("ordinary_first")
        flipped = signed("renumbered_first")
        assert ordinary > 0 and SIGNS[k] * flipped > 0
        a = models[k][metric]["ordinary_position_gap"]
        b = models[k][metric]["relabelled_position_gap"]
        ratio = flipped / ordinary
        predictions = dict(
            scaled=a["mean"] * ratio, unchanged=a["mean"], negated=-a["mean"], zero=0.0
        )
        detail[k] = dict(
            ordinary_tie=ordinary,
            relabelled_tie=flipped,
            multiplier=ratio,
            ordinary_gap=a,
            relabelled_gap=b,
            ordinary_sign_correct=a["mean"] > 0,
            relabelled_sign_correct=b["mean"] * SIGNS[k] > 0,
            predicted=predictions,
            errors_pp={
                name: 100 * abs(b["mean"] - v) for name, v in predictions.items()
            },
        )
    ranked = [detail[k]["relabelled_gap"]["mean"] for k in KEYS]
    signs = sum(
        int(r[m])
        for r in detail.values()
        for m in ["ordinary_sign_correct", "relabelled_sign_correct"]
    )
    order = ranked[0] > ranked[1] > ranked[2]
    return dict(
        correct_signs=signs,
        correct_order=order,
        full_directional_success=signs == 6 and order,
        mean_absolute_error_pp={
            name: sum(v["errors_pp"][name] for v in detail.values()) / len(detail)
            for name in predictions
        },
        by_collector=detail,
    )


def main():
    inputs = [
        BASE / "ties.json",
        BASE / "choice.json",
        BASE / "apps.json",
        ROOT / "prereg/v4_recognition_transfer.md",
        ROOT / "prereg/v4_recognition_apps_transfer.md",
    ]
    ties, choice, apps = [json.loads(f.read_bytes()) for f in inputs[:3]]
    results = {
        m: summarize(ties, choice["models"], m)
        for m in ["suffix", "first_token", "greedy"]
    }
    results["apps"] = {
        m: summarize(
            ties, {k: {m: model[m]["single"]} for k, model in apps["models"].items()}, m
        )
        for m in ["suffix", "first_token", "greedy"]
    }
    results["sources"] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs
    }
    print(json.dumps(results, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
