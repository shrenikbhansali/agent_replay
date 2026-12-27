"""Check an anonymous lexical forecast against training-intervention contrasts."""

import argparse
import numpy as np

from tiebench import sha256_file, save_json
from . import REPORT
from . import uf_lexical as lex
from . import uf_join as u
from . import uf_score as us
from . import uf_external_data as e
from . import hidden_preference as h
from .report_uf import prompt_bootstrap, DRAWS

LOCKED = "46b769c789108e5f20bb1f5a5912e3abb08b1391b35b87db87a8b9170c47d0af"


def signed_correlation(x, y):
    """Pearson correlation after including both possible presentations."""
    den = np.sqrt(np.sum(x * x) * np.sum(y * y))
    return float(np.sum(x * y) / den) if den > 0 else None


def within(models, lengths, mask, score, change):
    """Residualize both outcomes on source-pair × token-length-ratio cells."""
    ix = np.flatnonzero(mask)
    labels = []
    order = []
    for i in ix:
        a, b = models[i]
        assert a != b
        first = a < b
        order.append(1 if first else -1)
        l, r = lengths[i] if first else lengths[i, ::-1]
        bucket = -1 if 5 * l < 4 * r else (1 if 4 * l > 5 * r else 0)
        labels.append((min(a, b), max(a, b), bucket))
    mapping = {k: j for j, k in enumerate(sorted(set(labels)))}
    idx = np.array([mapping[k] for k in labels], int)
    n = np.bincount(idx)
    keep = n[idx] > 1

    def residual(x):
        z = np.array(order) * x[ix]
        mu = np.bincount(idx, z) / n
        return (z - mu[idx])[keep]

    s = residual(score)
    pooled = signed_correlation(s, residual(change.mean(0)))
    each = [signed_correlation(s, residual(x)) for x in change]
    return dict(
        eligible=int(mask.sum()), n=int(keep.sum()), cells=int((n > 1).sum()), r=pooled, per_seed=each
    )


def assess(g, sources, side, models, clean, arrays, delta, wins, logit, draws=DRAWS):
    s = arrays["scores"][:, 0] - arrays["scores"][:, 1]
    length = arrays["lengths"]
    base = np.sign(delta) * np.sign(length[:, 0] - length[:, 1])
    predict = np.sign(s)
    full = np.ones(len(g), bool)
    all_measures = {}
    concordance = {}
    correlations = {}

    def track(tag, score, mask):
        fore = np.sign(score)
        q = wins[:, mask]
        f = fore[mask]
        nonzero = q != 0
        n = int(nonzero.sum())
        frac = (1 + np.sign(q) * f) / 2
        concordance[tag] = dict(
            changes=n,
            total=nonzero.size,
            score_only_abstain=int((f == 0).sum()),
            numeric_tied_changes=int((np.abs(q) == 50).sum()),
            rate=float(frac[nonzero].mean()) if n else None,
        )
        correlations[tag] = dict(
            r=signed_correlation(score[mask], logit.mean(0)[mask]),
            per_seed=[signed_correlation(score[mask], z[mask]) for z in logit],
        )
        all_measures[tag] = (fore * wins, mask)
        if tag != "lexical":
            all_measures["lexical_minus_" + tag] = (wins * (predict - fore), mask)

    track("lexical", s, full)
    track("length", base, full)
    track("exposure", sources, models["unique"])
    if side is not None:
        track("order", side, models["unique"])
    all_measures["lexical_origin"] = (predict * wins, models["unique"])
    all_measures["absolute_change"] = (np.abs(wins), full)
    for label, mask in [("different", sources * s < 0), ("same", sources * s > 0)]:
        chosen = mask & models["unique"]
        if chosen.any():
            all_measures["lexical_source_" + label] = (predict * wins, chosen)
    summary = prompt_bootstrap(g, all_measures, draws=draws)
    partial = {}
    for key, mask in [("origin", models["unique"]), ("clean", clean & models["unique"])]:
        partial[key] = within(models["names"], length, mask, s, logit)
    stat = summary["lexical"]
    return dict(
        contrasts=summary,
        correlations=correlations,
        within=partial,
        concordance=concordance,
        positive=bool(min(stat["per_seed"]) > 0 and stat["ci975"][0] > 0),
    )


def get_change(a, b, ref):
    """Input shapes S x P x 2 and reference P x 2."""
    reward = lambda x: (x - ref)[..., 0] - (x - ref)[..., 1]
    x, y = reward(a), reward(b)
    return 50.0 * (np.sign(x) - np.sign(y)), h.BETA * (x - y)


def observed(t, archive, records):
    arr, delta = lex.read(t)
    rows, _, g, _, _ = h.load_pairs(t)
    lengths = arr["lengths"]
    lps = h.load_scores(t, rows, archive, lengths)
    get = lambda key: np.stack([lps[key, seed] for seed in h.SEEDS])
    w, z = get_change(get("released"), get("reversed"), lps["zs_base", 0])
    kw = records[t]
    order = np.array([np.sign(v["slot"][1] - v["slot"][0]) if v["unique"] else 0 for v in kw])
    data = dict(names=[v.get("models") for v in kw], unique=np.array([v["unique"] for v in kw]))
    expos = np.array([v.get("exposure", 0.0) for v in kw])
    clean = ~arr["clip"].any(1) & np.array([not (v["train_overlap"] or v["mentions"]) for v in kw])
    return assess(g, expos, order, data, clean, arr, delta, w, z / h.SCALE)


def transfer(t, archive):
    arr, delta = lex.read(t)
    records = e.load_frame(t, "pairs")
    g = np.array([v["group"] for v in records])
    ids = np.array([v["which"] for v in records])
    ref, l, c = archive["zs_base", 0][t]
    for scores in archive.values():
        assert np.array_equal(scores[t][1], l) and np.array_equal(scores[t][2], c)
    assert np.array_equal(l[ids], arr["lengths"]) and np.array_equal(c[ids], arr["clip"])
    get = lambda key: np.stack([archive[key, seed][t][0][ids] for seed in h.SEEDS])
    w, z = get_change(get("released"), get("reversed"), ref[ids])
    expos = np.array([(1 - 2 * v["high"]) * v["gap"] for v in records])
    data = dict(names=[v["models"] for v in records], unique=np.ones(len(g), bool))
    clean = ~arr["clip"].any(1) & np.array([not v["mention"] for v in records])
    return assess(g, expos, None, data, clean, arr, delta, w, z)


def run(phase):
    assert sha256_file(lex.LOCK) == LOCKED
    if phase == "h4":
        _, archive, _ = h.archive()
        join = u.read()
        receipts = dict(history=h.E15, origin=sha256_file(u.CARD))
        reports = {t: observed(t, archive, join) for t in ("ties", "strict")}
    else:
        receipts, archive = {}, {}
        for a, s in [("zs_base", 0), *[(a, s) for a in ("released", "reversed") for s in h.SEEDS]]:
            archive[a, s], receipts[e.destination(a, s).name] = us.read(a, s)
        reports = {t: transfer(t, archive) for t in e.FRAMES}
    for t, rec in reports.items():
        print(t, {k: round(z["point"], 3) for k, z in rec["contrasts"].items()})
        print(rec["contrasts"]["lexical"], rec["within"], flush=True)
    rec = dict(
        inputs=receipts,
        lock=LOCKED,
        draws=DRAWS,
        panels=reports,
        positive=all(z["positive"] for z in reports.values()),
        analysis=sha256_file(__file__),
    )
    save_json(REPORT / "hidden" / ("lexical_" + phase + ".json"), rec, overwrite=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["h4", "external"])
    run(p.parse_args().phase)
