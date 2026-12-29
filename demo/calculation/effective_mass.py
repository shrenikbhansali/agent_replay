"""Package the measured batch diagnostics and the portable auditing library."""

from hashlib import sha256
from pathlib import Path
import json
from io import StringIO
import csv

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def parts(root=ROOT):
    library = (root / "src/v4/credit_flow.py").read_bytes()
    inspect = sha256((root / "src/v4/prefix_mass.py").read_bytes()).hexdigest()
    panels = {}
    for m in ("o37", "qwen3"):
        p = root / "results/v4/prefix_mass" / (m + "_treatment.json")
        b = json.loads(p.read_bytes())
        assert (
            b["audit"] == inspect
            and b["source"]["v4.credit_flow"] == sha256(library).hexdigest()
        )
        panels[m] = {
            key: [
                {k: v for k, v in obs.items() if k != "contract"}
                for _, obs in sorted(group.items())
            ]
            for key, group in b["studies"].items()
        }
        assert all(len(xs) == 3 for xs in panels[m].values())
    out = StringIO()
    labels = sorted(set(panels["o37"]["first"][0]) - {"tokens"})
    rows = csv.writer(out, lineterminator="\n")
    rows.writerow(
        ["model", "experiment", "fit", "tokens_left", "tokens_right"] + labels
    )
    for m, setting in panels.items():
        for key, experiments in sorted(setting.items()):
            for i, x in enumerate(experiments, 1):
                assert set(x) == set(labels) | {"tokens"}
                rows.writerow([m, key, i, *x["tokens"], *[x[k] for k in labels]])
    return {
        "credit_flow.py": library,
        "check_credit.py": (HERE / "check_credit.py").read_bytes(),
        "credit_totals.csv": out.getvalue().encode(),
    }
