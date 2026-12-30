"""Aggregate transfer results on archived APPS function pairs, keeping problems paired."""

from pathlib import Path
import json
import numpy as np
from tiebench import hx, sha256_file
from . import recognition_apps_choice as app
from . import recognition_choice_report as reports
from .recognition_inputs import PRIVATE


def read(key, rows):
    scores = {}
    digests = {}
    for ix in range(app.PARTS):
        tasks = app.tasks(ix)
        f = app.HOME / key / f"{ix}.json"
        digests[ix] = sha256_file(f)
        block = json.loads(f.read_bytes())
        assert block["cfg"] == app.config(key, ix, tasks)
        assert block["digest"] == hx(block["scores"])
        for (u, j, *values), ([v, k], _) in zip(block["scores"], tasks, strict=True):
            assert (u, j) == (v, k) and (u, j) not in scores
            scores[u, j] = values
    z = np.array([[scores[row["id"], j] for j in range(4)] for row in rows])
    assert z.shape == (len(rows), 4, 3) and np.isfinite(z).all()
    return z, digests


def weights(mask):
    n = int(mask.sum())
    if n == 0:
        return None
    return np.vstack(
        [
            np.ones(n),
            np.random.default_rng(253001).multinomial(n, np.ones(n) / n, size=10000),
        ]
    )


def ties(x, invalid):
    out = {}
    for mode, text in enumerate(("ordinary", "relabelled")):
        y = (1 - 2 * mode) * x[:, 2 * mode : 2 * mode + 2]
        choose = (y > 0).astype(float) if invalid else reports.p.wins(y)
        out[text + "_first"] = choose.mean(1)
        out[text + "_tie_or_invalid"] = (y == 0).mean(1)
    return out


def main():
    rows = app.panel()
    path = PRIVATE / "registry/apps-reuse.json"
    manifest = json.loads((app.WORK / "manifest.json").read_bytes())
    assert sha256_file(path) == manifest["labels"]
    labels = json.loads(path.read_bytes())
    info = [labels[r["id"]] for r in rows]
    y = np.array([r["grade"] for r in info])
    assert set(np.unique(y)) == {0, 1}
    pick = y.argmax(1) ^ np.array([r["swap"] for r in info])
    both = y.sum(1) == 2
    single = y.sum(1) == 1
    visible = single & np.array([r["visible"] for r in info], bool)
    returns = single & np.array([r["executed"] for r in info], bool)
    subset = {
        "all": np.ones(len(y), bool),
        "both": both,
        "single": single,
        "visible": visible,
        "executed": returns,
    }
    w = {k: weights(v) for k, v in subset.items()}
    out = dict(
        panel=manifest,
        source=sha256_file(Path(__file__)),
        n={k: int(v.sum()) for k, v in subset.items()},
        neither=int((y.sum(1) == 0).sum()),
        correct_by_solver=dict(zip(["gr8", "phi14"], y.sum(0).tolist())),
        models={},
    )
    for key in app.TEACHERS:
        z, hashes = read(key, rows)
        current = {"files": hashes}
        for i, label in enumerate(["suffix", "first_token", "greedy"]):
            raw = z[:, :, i]
            effects = {}
            for k in ("single", "visible", "executed"):
                mask = subset[k]
                effects[k] = (
                    reports.summarize(
                        reports.decode(raw[mask], pick[mask], i == 2), w[k]
                    )
                    if mask.any()
                    else None
                )
            effects["both"] = (
                reports.summarize(ties(raw[both], i == 2), w["both"])
                if both.any()
                else None
            )
            # On a both-pass problem either legal output succeeds. Greedy invalids fail.
            sensitive = reports.decode(raw, pick, i == 2)
            all_grades = {}
            for name in ("ordinary", "relabelled", "pool_two", "pool_four"):
                if name not in sensitive:
                    continue
                acc = sensitive[name] * single
                if i == 2:
                    a = 0 if name == "ordinary" else 2
                    acc[both] = (raw[both, a : a + 2] != 0).mean(1)
                else:
                    acc[both] = 1
                all_grades[name] = acc
            for name in ("pool_two", "pool_four"):
                if name in all_grades:
                    all_grades[name + "_gain"] = (
                        all_grades[name] - all_grades["ordinary"]
                    )
            for j, k in enumerate(("gr8", "phi14")):
                all_grades["ordinary_minus_" + k] = all_grades["ordinary"] - y[:, j]
            effects["all"] = reports.summarize(all_grades, w["all"])
            current[label] = effects
        out["models"][key] = current
    app.c.put(app.HOME / "aggregate.json", out)
    print(out["n"])
    for k, m in out["models"].items():
        print(
            k,
            {
                name: round(val["mean"], 4)
                for name, val in m["suffix"]["single"].items()
                if val["mean"] is not None
            },
        )


if __name__ == "__main__":
    main()
