"""Paired, cluster-resampled contrasts for two independent public reannotations."""

import argparse
import os
import numpy as np

from tiebench import load_json, save_json, sha256_file
from . import relabel_data as bank, relabel_score as score

DRAWS = 10_000


def channels(a, arrays):
    """Model direction is the original choice in Orca and the labeled winner elsewhere."""
    lengths = np.diff(a["offset"]) - a["q"]
    assert set(arrays) == set(bank.MODELS)
    assert np.min(lengths) > 0
    rates = {}
    for name in ("neural", "distil"):
        delta = arrays[name] - arrays["original"]
        assert delta.shape == (len(lengths), 2) and np.isfinite(delta).all()
        rates[name] = {}
        for label, value in [
            ("total", delta[:, 0]),
            ("no_terminal", delta[:, 1]),
            ("per_token", delta[:, 0] / lengths),
        ]:
            one, two = value.reshape(-1, 2).T
            rates[name][label] = one - two
    return rates, lengths.reshape(-1, 2)


def summaries(d):
    left, right = (d[k] for k in ("neural", "distil"))
    scores = {}
    for label in left:
        a, b = left[label], right[label]
        x = 50 + 50 * np.sign(a)
        y = 50 + 50 * np.sign(b)
        scores[label] = dict(
            neural=x,
            distil=y,
            change=y - x,
            switched=abs(y - x),
            neural_margin=a,
            distil_margin=b,
            margin_change=b - a,
            shift_away_from_first=50 + 50 * np.sign(a - b),
        )
    return scores


def side(a, lengths, measures):
    flags, sets = {}, {}
    ok = ~a["clip"].reshape(-1, 2).any(1)
    match = 4 * lengths.max(1) <= 5 * lengths.min(1)
    diff = lengths[:, 0] - lengths[:, 1]
    for name in bank.PANELS:
        indices = a[name]
        sets[name] = {}
        for label, keep in (
            ("full", np.ones_like(ok)),
            ("uncut", ok),
            ("similar", match),
            ("both", ok & match),
        ):
            ix = indices[keep[indices]]
            if not len(ix):
                continue
            sets[name][label] = dict(
                n=len(ix),
                prompts=len(np.unique(a["group"][ix])),
                length_gap=float(diff[ix].mean()),
                shorter=float(np.mean(diff[ix] < 0)),
                results={
                    k: {t: float(u[ix].mean()) for t, u in v.items()}
                    for k, v in measures.items()
                },
            )
            if label == "full":
                flags[name] = ix
    return sets, flags


def bootstrap(groups, panels, z, draws=DRAWS):
    """Sufficient statistics for the full panels, all grouped by literal normalized question."""
    rows = np.unique(np.concatenate([panels[k] for k in panels]))
    _, loc = np.unique(groups[rows], return_inverse=True)
    loc = loc.reshape(-1)
    members = np.zeros(len(groups), int)
    members[rows] = loc
    g = 1 + int(loc.max())
    assert g > 1
    names = list(panels)
    stats = np.zeros((g, len(names), 2))
    for j, k in enumerate(names):
        ids = panels[k]
        np.add.at(stats[:, j, 0], members[ids], z[ids])
        np.add.at(stats[:, j, 1], members[ids], 1)
    full = stats.sum(0)
    est = full[:, 0] / full[:, 1]
    rng = np.random.default_rng(147612)
    replicates = np.zeros((draws, len(names)))
    for i in range(0, draws, 96):
        block = replicates[i : i + 96]
        w = rng.multinomial(g, np.full(g, 1 / g), size=len(block))
        v = (w @ stats.reshape(g, -1)).reshape(len(block), len(names), 2)
        with np.errstate(invalid="ignore", divide="ignore"):
            block[:] = v[:, :, 0] / v[:, :, 1]
    choices = {k: (est[i], replicates[:, i]) for i, k in enumerate(names)}
    x, y = choices["switch"], choices["keep"]
    choices["interaction"] = (x[0] - y[0], x[1] - y[1])
    result = {}
    for k, (point, arr) in choices.items():
        valid = arr[np.isfinite(arr)]
        assert len(valid) > 0
        q = np.percentile(valid, [1.25, 2.5, 97.5, 98.75])
        result[k] = dict(
            point=float(point),
            draws=len(valid),
            ci95=q[[1, 2]].tolist(),
            ci975=q[[0, 3]].tolist(),
        )
    return result


def analyze(a, arrays, draws=DRAWS):
    margins, lengths = channels(a, arrays)
    measurements = summaries(margins)
    table, indices = side(a, lengths, measurements)
    intervals = bootstrap(a["group"], indices, measurements["total"]["change"], draws)
    for name, record in table.items():
        assert np.isclose(
            intervals[name]["point"], record["full"]["results"]["total"]["change"]
        )
    success = all(
        intervals[k]["draws"] == draws and intervals[k]["ci975"][1] < 0
        for k in ("switch", "interaction")
    )
    return dict(conditions=table, intervals=intervals, both_below_zero=success)


def run(precision):
    a = bank.read()
    signals = {}
    links = {}
    for k in bank.MODELS:
        signals[k], links[k] = score.read(k, a, precision)
    outcome = analyze(a, signals)
    p = bank.OUTPUT / ("models_" + precision + ".json")
    measure = dict(
        protocol=bank.PROTOCOL,
        program=sha256_file(__file__),
        enrollment=sha256_file(bank.LOCK),
        source=bank.SHA,
        scoring=sha256_file(score.__file__),
        draws=DRAWS,
        precision=precision,
        links=links,
        results=outcome,
    )
    if p.exists():
        earlier = load_json(p)
        earlier.pop("verifier")
        assert measure == earlier
    else:
        save_json(p, dict(measure, verifier=os.environ["SLURM_JOB_ID"]))
    for k, v in outcome["intervals"].items():
        print(k, round(v["point"], 3), np.round(v["ci975"], 3))
    print("resolved", outcome["both_below_zero"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--precision", choices=score.PRECISIONS, default="fp16")
    run(parser.parse_args().precision)
