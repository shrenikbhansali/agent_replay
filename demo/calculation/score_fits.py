"""Estimate paired contrasts after an optional local training run."""

from argparse import ArgumentParser
from pathlib import Path
import json
import evaluate
import numpy as np


def load_group(files):
    group = {}
    common = None
    for path in files:
        record = json.loads(path.read_text())
        meta = record["protocol"]
        design = (
            meta["regime"],
            meta["reader"],
            record["labels"],
            record["prompts"]["hash"],
        )
        if common is None:
            common = design
        assert design == common
        fit = meta["fit"]
        arm = meta["arm"]
        assert arm in ("forkF", "forkL", "nextF", "nextL")
        assert arm not in group.setdefault(fit, {})
        group[fit][arm] = record
    names = sorted(group[min(group)])
    assert len(names) == 2 and names[0][:-1] == names[1][:-1]
    expected = None
    ans = []
    for fit, panel in sorted(group.items()):
        assert sorted(panel) == names
        x, y = [panel[k] for k in names]
        assert x["training"]["initial"] == y["training"]["initial"]
        assert x["training"]["contract"] == y["training"]["contract"]
        keys = sorted(x["grades"])
        assert keys == sorted(y["grades"])
        if expected is None:
            expected = keys
        assert expected == keys
        ans.append([x["grades"], y["grades"]])
    return ans, common[2], expected


def summarize(files, draws=0):
    fits, labels, keys = load_group(files)
    output = {}
    for t in ("asdiv", "singleop", "svamp"):
        questions = sorted({k.rsplit("_", 2)[0] for k in keys if k.startswith(t + "-")})

        def score(arm, prompt, field):
            j = labels.index(field)
            return np.array(
                [
                    [
                        [frame[arm][f"{uid}_{prompt}_{pos}"][j] for pos in (0, 1)]
                        for uid in questions
                    ]
                    for frame in fits
                ]
            )

        metrics = {}
        for mode in ("work", "direct", "show", "skip"):
            good, bad = [
                np.stack([score(a, mode, k) for a in (0, 1)])
                for k in ("correct", "wrong")
            ]
            table = evaluate.compare(good, bad)
            metrics.update(
                {mode + "_" + k: table[k] for k in ("C", "W", "F1", "F2", "L1", "L2")}
            )
        for k in ("C", "W"):
            metrics["difference_" + k] = metrics["work_" + k] - metrics["direct_" + k]
        output[t] = evaluate.estimates(metrics, replicates=draws)
    return output


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("files", type=Path, nargs="+")
    ap.add_argument("--draws", type=int, default=0)
    args = ap.parse_args()
    print(json.dumps(summarize(args.files, args.draws), indent=2, allow_nan=False))
