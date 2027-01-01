"""Out-of-sample predictions using frozen prior contrasts and assignment counts only."""

from pathlib import Path
import json
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/v4/signed_advice"
PRIOR = ROOT / "results/v4/award"


def rates(assignment, arm):
    counts = [s[arm]["counts"] for s in assignment.values()]
    return [s["right_exposed"] / s["used"] for s in counts]


def predict():
    old = json.loads((PRIOR / "suggest-draws-o332.json").read_text())
    old_gap = mean(rates(old, "keep")) - mean(rates(old, "redraw"))
    book = json.loads((OUT / "enrollment.json").read_text())["packs"]
    pred = {}
    for r in ("o37", "qwen3"):
        src = json.loads((PRIOR / f"suggest-{r}-o332.json").read_text())
        delta = src["contrasts"]["main"]["primary"]["pp"]
        slope = delta / old_gap
        pred[r] = dict(prior_pp=delta, prior_gap=old_gap, slope=slope)
        for teacher in ("o332", "ms24"):
            sample = book[r][teacher]
            assert all(x == 0.5 for x in rates(sample, "redraw"))
            gap = [x - 0.5 for x in rates(sample, "keep")]
            pred[r][teacher] = dict(
                gap=mean(gap),
                predicted_pp=slope * mean(gap),
                by_seed_prediction_pp=[x * slope for x in gap],
            )
    return pred


if __name__ == "__main__":
    result = predict()
    path = OUT / "forecast.json"
    if not path.exists():
        assert not list((ROOT / "runs/v4/signed_advice/fits").glob("*/complete.json"))
        path.write_text(json.dumps(result, indent=2) + "\n")
    assert result == json.loads(path.read_text())
    for k, row in result.items():
        print(
            k,
            row["prior_gap"],
            row["o332"]["predicted_pp"],
            row["ms24"]["predicted_pp"],
        )
