"""Public score contrasts with fixed eligibility and prompt-level uncertainty."""

import argparse
import numpy as np
from tiebench import load_json, save_json, sha256_file
from . import tulu_data as d
from . import tulu_score as score

METRICS = ("total", "mean", "body", "body_mean")
CONTROLS = tuple(m for m in d.MODELS if m not in ("base", "help"))


def win(x):
    return np.sign(x) * 0.5 + 0.5


def interval(x, g):
    if len(x) == 0:
        return dict(rows=0, prompts=0)
    keys, ix = np.unique(g, return_inverse=True)
    p = len(keys)
    z = np.bincount(ix, weights=x) / np.bincount(ix)
    mean = float(z.mean())
    se = float(z.std(ddof=1) / np.sqrt(p)) if p > 1 else None
    return dict(
        rows=len(g),
        prompts=p,
        mean=mean,
        se=se,
        ci95=[mean - 1.96 * se, mean + 1.96 * se] if p > 1 else None,
        median=float(np.median(z)),
        row_mean=float(np.mean(x)),
        row_median=float(np.median(x)),
    )


def aggregate(score, groups):
    return dict(
        orientation=interval(win(score), groups),
        gap=interval(score, groups),
        positive=int(np.sum(score > 0)),
        ties=int(np.sum(score == 0)),
    )


def stratify(sizes):
    a, b = sizes.T
    mx = np.maximum(a, b)
    diff = np.abs(a - b)
    assert np.all(mx > 0)
    ratio = mx / np.minimum(a, b)
    cuts = np.percentile(ratio, [25, 50, 75])
    # Never split a block of equal ratios to populate an empty group.
    group = np.searchsorted(cuts, ratio, side="left")
    return dict(
        all=np.ones(len(a), bool),
        near=diff * 10 <= mx,
        same=a == b,
        long=a > b,
        short=a < b,
        **{f"q{k+1}": group == k for k in range(4)},
    ), cuts.tolist()


def convert(p, length):
    assert p.shape == (len(length), 2) and np.all(length > 1)
    body = p[:, 0]
    total = p.sum(axis=1)
    return dict(total=total, mean=total / length, body=body, body_mean=body / (length - 1))


def analyze(data, pairs, models):
    # score columns are body and EOS sums. Length includes the EOS for total,
    # and excludes it in all matching and body-only comparisons.
    n = np.diff(data["offset"]) - data["q"]
    assert n.min() >= 2
    a, b = pairs.T
    g = data["query"][a]
    assert np.array_equal(g, data["query"][b])
    length = n[pairs] - 1
    slices, cuts = stratify(length)
    reference = models["base"].astype(float)
    residual = {m: convert(x.astype(float) - reference, n) for m, x in models.items() if m != "base"}
    raw = {m: convert(x.astype(float), n) for m, x in models.items()}
    out = {"length_ratio_cuts": cuts}
    for key, sel in slices.items():
        if not sel.any():
            continue
        i, j = a[sel], b[sel]
        panel = {}
        for metric in METRICS:
            gap = {m: x[metric][i] - x[metric][j] for m, x in residual.items()}
            sub = {m: aggregate(x, g[sel]) for m, x in gap.items()}
            paired = {
                m: interval(win(gap["help"]) - win(x), g[sel]) for m, x in gap.items() if m != "help"
            }
            likelihood = {m: interval(win(x[metric][i] - x[metric][j]), g[sel]) for m, x in raw.items()}
            panel[metric] = dict(relative=sub, paired_help_minus=paired, absolute=likelihood)
        out[key] = panel
    return out


def run(controls, check):
    assert len(controls) == len(set(controls)) and not set(controls) - set(CONTROLS)
    data, panels, manifest = d.load()
    scores = {}
    receipts = {}
    for name in ("base", "help", *controls):
        v, r = score.load(name, data)
        scores[name] = v
        x = np.asarray(r["checks"])
        receipts[name] = dict(
            digest=r["digest"],
            model=r["spec"]["model"],
            out=r["head"],
            source=sha256_file(d.LOCAL / name / "complete.json"),
            batches=r["spec"]["schedule"],
            anchors=len(x),
            max_body_per_token=float(x[:, 3].max()),
            max_eos=float(x[:, 4].max()),
            seconds=r["elapsed"],
            stage=r["staged"],
            device=r["device"],
        )
    assert len({r["batches"] for r in receipts.values()}) == 1
    result = {}
    for k, p in panels.items():
        result[k] = analyze(data, p, scores)
        stats = result[k]["all"]["total"]["relative"]["help"]["orientation"]
        assert stats["rows"] == manifest["stats"]["retained"][k]["eligible"]
        print(k, stats["prompts"], round(stats["mean"], 5), flush=True)
    out = dict(
        receipts=receipts, input_sha256=sha256_file(d.LOCK), script=sha256_file(__file__), panels=result
    )
    path = d.OUT / ("public_" + ("_".join(controls) or "main") + ".json")
    if check or path.exists():
        assert load_json(path) == out
    else:
        save_json(path, out)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("controls", nargs="*")
    p.add_argument("--check", action="store_true")
    cfg = p.parse_args()
    run(cfg.controls, cfg.check)
