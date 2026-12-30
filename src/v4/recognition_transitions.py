"""Post hoc, isolate answer changes under ordinary numbering on single successes."""

from pathlib import Path
import json
import numpy as np

from tiebench import sha256_file
from . import recognition_apps_report as code
from . import recognition_choice_report as math
from .recognition_inputs import PRIVATE
from .recognition_proposals import HOME, put


def counts(z, y):
    sign = (1 - 2 * y[:, None]) * [1, -1]
    correct = sign * z
    first = correct[sign > 0]
    last = correct[sign < 0]
    # A tie has no strict decision. Keep its own category.
    paired = np.zeros((3, 3), dtype=int)
    np.add.at(
        paired, (1 + np.sign(first).astype(int), 1 + np.sign(last).astype(int)), 1
    )
    both = paired[2, 2]
    neither = paired[0, 0]
    first_only = paired[2, 0]
    last_only = paired[0, 2]
    n = len(first)
    tied = n - both - neither - first_only - last_only
    assert paired.sum() == n
    delta = np.sign(first) / 2 - np.sign(last) / 2
    return dict(
        n=n,
        both_correct=int(both),
        both_wrong=int(neither),
        first_only=int(first_only),
        last_only=int(last_only),
        any_score_tie=int(tied),
        signed=float(delta.mean()),
        strict_switch_rate=float((first_only + last_only) / n),
        strict_switches=int(first_only + last_only),
        table_rows_first_cols_last=paired.tolist(),
    )


def domain(which):
    apps = which == "apps"
    reader = code if apps else math
    worker = code.app if apps else math.c.s
    filename = "apps-reuse.json" if apps else "public-keys.json"
    path = PRIVATE / "registry" / filename
    manifest = json.loads((worker.WORK / "manifest.json").read_bytes())
    assert manifest["labels"] == sha256_file(path)
    rows = worker.panel()
    labels = json.loads(path.read_bytes())
    gold = [labels[r["id"]] for r in rows]
    file = (code.app.HOME if apps else math.c.HOME) / "aggregate.json"
    prev = json.loads(file.read_bytes())
    n = len(rows)
    if apps:
        grades = np.array([r["grade"] for r in gold])
        pick = grades.argmax(1) ^ np.array([r["swap"] for r in gold])
        mask = grades.sum(1) == 1
        groups = dict(
            single=mask,
            visible=mask & np.array([r["visible"] for r in gold]),
            executed=mask & np.array([r["executed"] for r in gold]),
            gr8=mask & (grades[:, 0] == 1),
            phi14=mask & (grades[:, 1] == 1),
        )
    else:
        pick = np.array([r["pick"] for r in gold])
        groups = dict(single=np.ones(n, dtype=bool))
    result = {}
    for k, d in prev["models"].items():
        scores, files = reader.read(k, rows)
        assert {str(i): v for i, v in files.items()} == d["files"]
        result[k] = {}
        for group, f in groups.items():
            z = scores[f, :2, 0]
            out = counts(z, pick[f])
            result[k][group] = out
            original = d["suffix"]
            if group in ("gr8", "phi14"):
                continue
            if apps:
                original = original[group]
            assert abs(out["signed"] - original["ordinary_position_gap"]["mean"]) < 1e-9
    return dict(parent=sha256_file(file), models=result)


if __name__ == "__main__":
    result = dict(
        source=sha256_file(Path(__file__)), public=domain("public"), apps=domain("apps")
    )
    put(HOME / "transitions.json", result)
    for key, groups in result["apps"]["models"].items():
        print(key, groups["single"])
