"""Read directional preference gaps and detect conflicts between two public files."""

import argparse

import numpy as np
from tiebench import sha256_file, save_json, load_json
from . import sibling_data as d, sibling_score as score, sibling_stats as st
from . import report_tulu as t


def measures(out, groups, length, bands, options=None):
    delta = length[:, 0] - length[:, 1]
    masks, _ = t.stratify(length)
    slices = {"all": masks["all"]}
    if bands:
        slices.update({k: masks[k] for k in ("near", "same", "long", "short")})
    if options:
        slices.update(options)
    rc = {}
    for tag, mask in slices.items():
        z = out[mask]
        y = t.win(z)
        rc[tag] = dict(
            accuracy=t.interval(y, groups[mask]),
            balanced=st.macro_signs(y, delta[mask]),
            ties=int((z == 0).sum()),
            mean=float(z.mean()) if len(z) else None,
            median=float(np.median(z)) if len(z) else None,
        )
    return rc


def paired(a, b, g, near):
    diff = t.win(a) - t.win(b)
    return dict(all=t.interval(diff, g), near=t.interval(diff[near], g[near]))


def evaluate(kind, pair, lengths, query, aux, values):
    i, j = pair.T
    q = query[i]
    assert np.array_equal(q, query[j])
    lengths = lengths[pair]
    lens = lengths
    direction = -1 if kind.endswith("_negative") else 1
    sibling = kind in ("conflict", "same")
    target = "mean" if sibling else kind.split("_")[0]
    other = "overall" if target == "mean" else "mean"
    if kind == "conflict":
        lens = aux["length"]
    a, b = lens.T
    longer = (a - b) * direction
    masks, _ = t.stratify(lens)
    near = masks["near"]
    options = {}
    out = {}
    if not sibling:
        seen = aux["seen_" + kind]
        assert seen.shape == (len(i), 4)
        out["sibling_mentions"] = dict(
            zip(("left_yes", "left_no", "right_yes", "right_no"), map(int, seen.sum(0)), strict=True)
        )
        options["neither"] = seen.sum(1) == 0
    if kind == "conflict":
        alias, _ = t.stratify(lengths)
        options["context_near"] = alias["near"]
        options["context_equal"] = alias["same"]

    def show(z, all_slices=True, feature=False):
        return measures(z, q, lens, all_slices, options if not feature and all_slices else None)

    out["length"] = {"longer": show(longer), "shorter": show(-longer)}
    if kind == "conflict":
        trace = np.asarray(aux["trace"])
        trace = np.where(np.abs(trace) > 1e-12, trace, 0)
        out["trace"] = show(trace)
        out["trace_vs_length"] = paired(trace, longer, q, near)
    gaps = {}
    for metric in t.METRICS:
        main = metric == "total"
        m = {k: (z[metric][i] - z[metric][j]) * direction for k, z in values.items()}
        z = m[target] - m[other]
        gaps[metric] = z
        rec = dict(
            native={k: show(v, main) for k, v in m.items()},
            models={},
            difference=show(z, True),
            vs_longer=paired(z, longer, q, near),
        )
        if kind == "conflict":
            rec["vs_trace"] = paired(z, trace, q, near)
            rec["agree"] = t.interval(t.win(z) * t.win(trace) + t.win(-z) * t.win(-trace), q)
        if "base" in m:
            delta = {k: x - m["base"] for k, x in m.items() if k != "base"}
            rec["models"] = {k: show(v, main or k == target) for k, v in delta.items()}
            rec["paired"] = {
                k: paired(delta[target], v, q, near) for k, v in delta.items() if k != target
            }
            # For negative selections 'shorter' on the rejected candidate means a length preference.
            rec["target_vs_longer"] = paired(delta[target], longer, q, near)
        out[metric] = rec
    return out, gaps


def run(names, check=False):
    assert names[:2] == ["mean", "overall"] and len(set(names)) == len(names)
    data, groups, _, aux = d.load()
    q = data["query"]
    n = np.diff(data["offset"]) - data["q"]
    inputs = {}
    values = {}
    for name in names:
        z, r = score.load(name, data)
        inputs[name] = dict(receipt=sha256_file(d.LOCAL / name / "complete.json"), seconds=r["elapsed"])
        values[name] = t.convert(z.astype(float), n)
    results = {}
    gaps = {}
    for k, pair in groups.items():
        results[k], gaps[k] = evaluate(k, pair, n - 1, q, aux, values)
        row = results[k]["total"]
        print(
            k,
            "paired",
            row["difference"]["all"]["accuracy"].get("mean"),
            {m: round(o["all"]["accuracy"]["mean"], 5) for m, o in row["models"].items()},
        )
    p = np.concatenate([groups["conflict"], groups["same"]])
    label = np.arange(len(p)) < len(groups["conflict"])
    g = q[p[:, 0]]
    detection = {}
    for metric in t.METRICS:
        z = np.concatenate([gaps[k][metric] for k in ("conflict", "same")])
        detection[metric] = st.detect(z, label, g, (n - 1)[p])
    print("detection", detection["total"]["results"])
    report = dict(
        inputs=inputs,
        input_sha256=sha256_file(d.LOCK),
        program=sha256_file(__file__),
        stats=sha256_file(st.__file__),
        processor=sha256_file(t.__file__),
        panels=results,
        detection=detection,
    )
    path = d.OUT / ("direct_" + "_".join(names) + ".json")
    if check or path.is_file():
        assert load_json(path) == report
    else:
        save_json(path, report)
    return report


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("controls", nargs="*")
    a.add_argument("--check", action="store_true")
    args = a.parse_args()
    assert set(args.controls) <= set(d.MODELS)
    run(["mean", "overall", *args.controls], args.check)
