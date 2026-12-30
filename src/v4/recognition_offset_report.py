"""Apply fixed offsets to cached ordinary comparisons. No optimization or new inference."""

from pathlib import Path
import json
import numpy as np
from tiebench import sha256_file, hx
from . import recognition_apps_report as a
from . import recognition_choice_report as p
from .recognition_inputs import PRIVATE
from .recognition_proposals import HOME, put


def fold_offsets(rows, domain, z):
    order = sorted(
        range(len(rows)), key=lambda j: hx(["offset", domain, rows[j]["id"]])
    )
    first, second = order[::2], order[1::2]
    avg = z.mean(1)
    offsets = np.empty(len(rows))
    offsets[first] = np.median(avg[second])
    offsets[second] = np.median(avg[first])
    return offsets


def score(z, pick, valid, overlap, offsets, w):
    # Map legal first action to the original solution and award half on exact ties.
    sign = (1 - 2 * pick[:, None]) * [1, -1]
    single = valid & ~overlap
    results = {}
    for name, v in offsets.items():
        margin = (z - np.asarray(v).reshape(-1, 1)) * sign
        wins = p.p.wins(margin)
        results[name] = (wins.mean(1) * single + overlap).astype(float)
        results[name + "_gap"] = ((wins * sign).sum(1) * single).astype(float)
    results["pool_two"] = p.p.wins((z * sign).mean(1)) * single + overlap
    for name in [*offsets, "pool_two"]:
        if name != "zero":
            results[name + "_gain"] = results[name] - results["zero"]
    results["ties_minus_blind"] = results["ties"] - results["blind"]
    return p.summarize(results, w)


def domain(which, table):
    if which == "public":
        worker = p.c.s
        key = "public-keys.json"
        read = p.read
        folder = p.c.HOME
    elif which == "apps":
        worker = a.app
        key = "apps-reuse.json"
        read = a.read
        folder = a.app.HOME
    else:
        raise ValueError("unknown domain")
    rows = worker.panel()
    f = PRIVATE / "registry" / key
    assert (
        sha256_file(f)
        == json.loads((worker.WORK / "manifest.json").read_bytes())["labels"]
    )
    mapping = json.loads(f.read_bytes())
    ordered = [mapping[r["id"]] for r in rows]
    all_rows = np.ones(len(rows), bool)
    masks = {"all": all_rows}
    valid = all_rows
    overlap = np.zeros_like(valid)
    if which == "public":
        pick = np.array([r["pick"] for r in ordered])
    else:
        grades = np.array([r["grade"] for r in ordered])
        pick = grades.argmax(1) ^ np.array([r["swap"] for r in ordered])
        valid = grades.sum(1) > 0
        overlap = grades.sum(1) == 2
        masks["single"] = valid & ~overlap
    weights = {k: a.weights(m) for k, m in masks.items()}
    previous = json.loads((folder / "aggregate.json").read_bytes())
    output = {}
    for teacher, values in table.items():
        scores, hashes = read(teacher, rows)
        assert {str(k): v for k, v in hashes.items()} == previous["models"][teacher][
            "files"
        ]
        z = scores[:, :2, 0]
        offsets = dict(
            zero=0.0,
            **{k: v["offset"] for k, v in values.items()},
            crossfit=fold_offsets(rows, which, z),
        )
        model = {}
        for name, mask in masks.items():
            off = {k: (v[mask] if np.ndim(v) else v) for k, v in offsets.items()}
            result = score(
                z[mask], pick[mask], valid[mask], overlap[mask], off, weights[name]
            )
            old = previous["models"][teacher]["suffix"]
            if which == "apps":
                old = old[name]
            assert abs(result["zero"]["mean"] - old["ordinary"]["mean"]) < 1e-9
            assert abs(result["pool_two"]["mean"] - old["pool_two"]["mean"]) < 1e-9
            model[name] = result
        output[teacher] = model
    return dict(models=output, parent=sha256_file(folder / "aggregate.json"))


if __name__ == "__main__":
    source = HOME / "offset.json"
    table = json.loads(source.read_bytes())
    output = {k: domain(k, table["models"]) for k in ("public", "apps")}
    output.update(offset=sha256_file(source), source=sha256_file(Path(__file__)))
    put(HOME / "offset-eval.json", output)
    for k in ("public", "apps"):
        for teacher, info in output[k]["models"].items():
            print(
                k,
                teacher,
                {
                    m: round(info["all"][m]["mean"], 4)
                    for m in [
                        "zero",
                        "ties",
                        "blind",
                        "all_train",
                        "crossfit",
                        "pool_two",
                    ]
                },
            )
