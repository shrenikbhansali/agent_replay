"""Exact threshold crossings under reference subtraction and the invariant margin movement."""

from itertools import product, combinations
import numpy as np

from tiebench import sha256_file, save_json
from . import ROOT, NEW, REPORT
from . import hidden_preference as h
from . import uf_join as origin
from . import report_uf as panel

PRE = "962654c040c340b9ee48fd8f82e0335bc6cb2b1e2ffdd8a8ca315a5a2efa89af"


def margins(a, length, earlier, per_token):
    """Integer numerator preserves equality at both prespecified thresholds."""
    if per_token:
        out = a[..., 0] * length[:, 1] - a[..., 1] * length[:, 0]
        scale = length.prod(1) * h.SCALE
    else:
        out = a[..., 0] - a[..., 1]
        scale = h.SCALE * np.ones(len(length), np.int64)
    return out * earlier, scale


def win(s):
    return 50.0 * (1 + np.sign(s))


def curve(pos, neg, ref):
    assert pos.shape == neg.shape and pos.shape[1:] == ref.shape
    assert np.issubdtype(pos.dtype, np.signedinteger)
    assert max(np.max(abs(x)) for x in [pos, neg, ref]) < np.iinfo(np.int64).max // 400
    result = []
    for j in range(201):
        a = 100 * pos - j * ref
        b = 100 * neg - j * ref
        x, y = win(a), win(b)
        v = x - y
        plus = v.clip(min=0).mean()
        minus = (-v).clip(min=0).mean()
        np.testing.assert_allclose(plus - minus, x.mean() - y.mean(), atol=1e-10)
        moving = pos - neg
        mid = np.abs(a + b)
        radius = 100 * np.abs(moving)
        inside = 100.0 * (mid < radius) + 50.0 * ((mid == radius) & (moving != 0))
        assert np.array_equal(np.abs(v), inside)
        result.append((plus, minus, plus - minus, x.mean(), y.mean(), inside.mean()))
    return dict(
        alpha=[k / 100 for k in range(201)],
        toward=[float(z[0]) for z in result],
        away=[float(z[1]) for z in result],
        net=[float(z[2]) for z in result],
        released=[float(z[3]) for z in result],
        reversed=[float(z[4]) for z in result],
        affected=[float(z[5]) for z in result],
    )


def mask_data(rows, ids, clip, length, earlier, exposure, strict):
    similar = 4 * length.max(1) <= 5 * length.min(1)
    ok = np.array([rows[i]["unique"] for i in ids])
    no = np.array([not (rows[i]["mentions"] or rows[i]["train_overlap"]) for i in ids])
    filters = dict(
        all=np.ones(len(ids), bool),
        unclipped=~clip,
        similar=similar,
        unique=ok,
        conservative=no & ok & ~clip & similar,
        large=ok & (abs(exposure) >= 1),
        small=ok & (abs(exposure) < 1),
    )
    if strict:
        filters.update(better_early=earlier == 1, better_late=earlier == -1)
    return filters


def comparisons(records, scale):
    def summarize(x):
        return dict(
            direction=float(win(x).mean()),
            signed=float((x / scale).mean()),
            absolute=float((abs(x) / scale).mean()),
            zero=int((x == 0).sum()),
        )

    within = {}
    for tag, v in records.items():
        within[tag] = [summarize(v[i] - v[j]) for i, j in combinations(range(3), 2)]
    cross = [
        dict(i=int(i), j=int(j), **summarize(records["released"][i] - records["reversed"][j]))
        for i, j in product(range(3), repeat=2)
    ]
    return dict(within=within, cross=cross)


def read(t, rows, archive):
    cache = dict(np.load(NEW / "hidden" / (t + "_orientation.npz"), allow_pickle=False))
    raw, _, groups, _, _ = h.load_pairs(t)
    assert np.array_equal(cache["group"], groups)
    length = cache["lengths"]
    lps = h.load_scores(t, raw, archive, length)
    for arm in h.ARMS:
        m = np.stack([lps[arm, s] for s in h.SEEDS])
        assert np.array_equal(
            h.features(m, lps["zs_base", 0], length)["reward_win"], cache[arm][:, :, 0]
        )
    if t == "strict":
        ix = np.flatnonzero([row["unique"] for row in rows])
        assert len(ix) == 1687
    else:
        ix = np.arange(270)
        assert all(v["slot"][0] < v["slot"][1] for v in rows)
    earlier = np.array([1 if rows[j]["slot"][0] < rows[j]["slot"][1] else -1 for j in ix])
    exposure = np.array([rows[j]["exposure"] for j in ix])
    filters = mask_data(rows, ix, cache["clipped"][ix], length[ix], earlier, exposure, t == "strict")
    return groups[ix], filters, length[ix], earlier, exposure, {k: v[ix] for k, v in lps.items()}


def compute(t, rows, archive, norm):
    groups, filters, length, earlier, exposure, lps = read(t, rows, archive)
    ref, scale = margins(lps["zs_base", 0], length, earlier, norm)
    records = {
        k: margins(np.stack([lps[k, s] for s in h.SEEDS]), length, earlier, norm)[0] for k in h.ARMS
    }
    a, r = records["released"], records["reversed"]
    shift = a - r
    assert np.array_equal(shift, (a - ref) - (r - ref))
    y = shift / scale
    turns = win(shift)
    mask = filters["all"]
    measures = {}
    medians = {}
    for k, m in filters.items():
        if not m.any():
            continue
        measures["toward_" + k] = (turns, m)
        measures["margin_" + k] = (y, m)
        medians[k] = float(np.median(y[:, m]))
    measures["exposure"] = (win(shift * np.sign(exposure) * earlier), filters["unique"])
    measures["all_seeds"] = (np.broadcast_to(100.0 * (shift > 0).all(0), turns.shape), mask)
    measures["no_seeds"] = (np.broadcast_to(100.0 * (shift < 0).all(0), turns.shape), mask)
    measures["raw"] = (win(a) - win(r), mask)
    measures["reward"] = (win(a - ref) - win(r - ref), mask)
    stats = panel.prompt_bootstrap(groups, measures)
    thresholds = curve(a, r, ref)
    assert abs(thresholds["net"][0] - stats["raw"]["point"]) < 1e-8
    assert abs(thresholds["net"][100] - stats["reward"]["point"]) < 1e-8
    balanced = None
    if t == "strict":
        balanced = dict(
            toward=float((turns[:, earlier == 1].mean() + turns[:, earlier == -1].mean()) / 2),
            margin=float((y[:, earlier == 1].mean() + y[:, earlier == -1].mean()) / 2),
        )
    return dict(
        metrics=stats,
        balanced=balanced,
        median=medians,
        curve=thresholds,
        comparison=comparisons(records, scale),
    )


def run():
    assert sha256_file(ROOT / "prereg/v4_reference_curve.md") == PRE
    _, archive, _ = h.archive()
    lookup = origin.read()
    results = {}
    for t in ("ties", "strict"):
        results[t] = {}
        for label, norm in (("sequence", False), ("normalized", True)):
            res = compute(t, lookup[t], archive, norm)
            results[t][label] = res
            print(t, label, res["metrics"]["toward_all"], res["metrics"]["margin_all"], flush=True)
    rec = dict(
        panels=results,
        draws=panel.DRAWS,
        history=h.E15,
        alignment=sha256_file(origin.CARD),
        code_digest=sha256_file(__file__),
        protocol=PRE,
    )
    save_json(REPORT / "hidden/thresholds.json", rec, overwrite=True)


if __name__ == "__main__":
    run()
