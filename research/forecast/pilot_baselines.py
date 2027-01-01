"""Retrospective, display-only baselines for A. Never accesses the A reserve."""

from common import R, get
from student import view
from collections import Counter
import numpy as np, json

rows = get("A", "pilot")[:256]
out = {}
for k in ["native", "early", "late"]:
    values = []
    for r in rows:
        order = view("A", r, k)
        boxes = [str(r["boxes"][i] or "").strip() for i in order]
        freq = Counter(x for x in boxes if x)
        # Select by exact boxed-text agreement. Empty boxes receive zero votes. Ties use earliest.
        plurality = order[max(range(len(order)), key=lambda j: freq[boxes[j]])]
        valid = set(r["pass_ids"])
        values.append(
            [
                order[0] in valid,
                plurality in valid,
                len(valid) / len(order),
                bool(valid),
                not valid,
                len(valid) > 1,
            ]
        )
    out[k] = dict(
        zip(
            [
                "first",
                "literal_plurality",
                "uniform",
                "oracle",
                "none_pass",
                "multiple_pass",
            ],
            (100 * np.mean(values, axis=0)).tolist(),
        )
    )
assert all(out[k]["oracle"] == out["native"]["oracle"] for k in out)
(R / "A_baselines.json").write_text(json.dumps(out, indent=2) + "\n")
print(out["native"])
