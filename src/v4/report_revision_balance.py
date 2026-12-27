"""Sensitivity of historical overlap results to composition of prompts.

Descriptive only. Direct standardization uses common corpus support. A separate
linear adjustment includes response and generator features. No inference about
which exact records the public model's training run used.
"""

import numpy as np
from tiebench import hx, load_json, save_json, model_path, sha256_file

from . import NEW
from . import hidden_preference as h
from . import report_revision_history as hist
from . import uf_join as u
from . import uf_revision as v

BASE = "b990e138848a2c6cc0e532fcd32eadbd123dbc2c6d58ac217f4d0c6ecdae40b5"
NAMES = hist.NAMES + ("sft",)
BOOT = 10000


def feature(category):
    """Dummy variables. An intercept is included separately."""
    cats = sorted(set(category))[1:]
    return np.array([[float(c == s) for c in cats] for s in category])


def hc3(y, x, d):
    """Adjusted coefficient of d, in y units. x includes a constant.

    Use a pseudoinverse for collinear nuisance columns. If a nuisance category is
    represented just once, leverage 1 contributes no information to this slope.
    """
    assert y.ndim == 2 and x.ndim == 2 and d.shape == (len(y),)
    assert x.shape[0] == len(y)
    allx = np.column_stack((d, x))
    inv = np.linalg.pinv(allx, rcond=1e-10)
    lever = np.einsum("ij,ji->i", allx, inv)
    weights = inv[0]
    np.testing.assert_allclose(weights @ x, 0, atol=1e-7)
    np.testing.assert_allclose(weights @ d, 1, atol=1e-7)
    assert (np.abs(weights[lever > 1 - 1e-7]) < 1e-8).all()
    err = y - allx @ (inv @ y)
    scale = np.divide(weights, 1 - lever, where=lever < 1 - 1e-7, out=np.zeros(len(y)))
    se = np.sqrt(np.sum((err * scale[:, None]) ** 2, axis=0))
    return (
        weights @ y,
        se,
        dict(
            rank=int(np.linalg.matrix_rank(allx)),
            max_leverage=float(lever.max()),
            isolated=int((lever >= 1 - 1e-7).sum()),
            negative_weight=float(np.sum(np.maximum(-weights * (2 * d - 1), 0))),
        ),
    )


def ci(z, draws):
    lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
    return {
        k: dict(value=float(a), ci95=[float(b), float(c)])
        for k, a, b, c in zip(NAMES, z, lo, hi, strict=True)
    }


def corpus_adjust(y, d, label, seed=145702, draws=BOOT):
    """Weight each within-corpus difference by full common-support frequency.
    Stratify draws within corpus and historical prompt overlap. Groups disjoint.
    """
    out = {}
    total = 0
    value = np.zeros(y.shape[1])
    sims = np.zeros((draws, y.shape[1]))
    rng = np.random.default_rng(seed)
    for name in sorted(set(label)):
        keep = np.array([a == name for a in label])
        a, b = y[keep & d], y[keep & ~d]
        rec = dict(train=len(a), test=len(b))
        out[name] = rec
        if min(len(a), len(b)) == 0:
            continue
        rec["train_rate"] = dict(zip(NAMES, a.mean(0).tolist(), strict=True))
        rec["test_rate"] = dict(zip(NAMES, b.mean(0).tolist(), strict=True))
        n = len(a) + len(b)
        est = a.mean(0) - b.mean(0)
        value += est * n
        total += n
        boot = []
        for start in range(0, draws, 250):
            size = min(250, draws - start)
            x = rng.multinomial(len(a), np.full(len(a), 1 / len(a)), size=size)
            z = rng.multinomial(len(b), np.full(len(b), 1 / len(b)), size=size)
            boot.append((x.astype(float) @ a) / len(a) - (z.astype(float) @ b) / len(b))
        sim = np.concatenate(boot)
        sims += sim * n
        rec["difference"] = ci(est, sim)
    if total == 0:
        return dict(total=0, corpora=out)
    return dict(total=total, corpora=out, estimate=ci(value / total, sims / total))


def adjustment(y, x, d):
    val, se, diag = hc3(y, x, d)
    return dict(
        diagnostics=diag,
        estimate={
            k: dict(value=float(m), se_hc3=float(s), ci95=[float(m - 1.96 * s), float(m + 1.96 * s)])
            for k, m, s in zip(NAMES, val, se, strict=True)
        },
    )


def one(t, archive, source, roles, check):
    rows, _, g, _, _ = h.load_pairs(t)
    z = np.load(NEW / "hidden" / (t + "_orientation.npz"), allow_pickle=False)
    assert np.array_equal(z["group"], g)
    length, clip = z["lengths"], z["clipped"]
    scores = h.load_scores(t, rows, archive, length)
    public = archive["zd_released", 0][h.PANELS[t][0]]
    means = np.asarray([[a["mean_lp_c"], a["mean_lp_r"]] for a in public])
    assert (
        abs(scores["zd_released", 0] / h.SCALE - length * means) <= 5.01e-6 + length * 5.01e-7
    ).all()
    y = hist.metrics(scores, length)[:, :, 1]
    ref = scores["zs_base", 0]
    y = np.column_stack((y, h.features(ref, ref, length)["raw_win"]))
    assert len(g) == len(set(g)) == len(y) == len(source) == len(roles) == len(rows)
    for name, rate in zip(hist.NAMES, y.mean(0)[:-1], strict=True):
        assert abs(check["counts"]["all"][name]["reward"]["point"] - rate) < 1e-7
    d = np.array([a["status"] != "absent" for a in roles])
    good = np.array([r["found"] for r in source])
    unique = np.array([r["unique"] for r in source])
    clean = unique & (~clip) & np.array([not r["train_overlap"] for r in source])
    a = [r.get("corpus", "missing") for r in source]
    slot = feature([str(r.get("slot", "x")) for r in source])
    models = np.column_stack(
        [feature([r.get("models", ["x", "x"])[i] for r in source]) for i in range(2)]
    )
    gap = np.array([r.get("score_gap", 0.0) for r in source])
    fg = np.array([r.get("fine_gap", 0.0) for r in source])
    top = np.array([r["score_c"] if "score_c" in r else r["overall_score"] for r in rows])
    nchars = np.log1p([len(r["prompt"]) for r in rows])
    base = np.column_stack((np.ones(len(g)), feature(a)))
    mix = np.column_stack(
        (base, nchars, gap, gap**2, fg, top, np.log1p(length), length / 100, clip, slot)
    )
    full = np.column_stack((mix, models))
    same_approval = np.array([r.get("first", 0) == 1 or r["status"] == "absent" for r in roles])
    info = {}
    for k, mask in [
        ("found", good),
        ("unique", unique),
        ("clean", clean),
        ("winner", unique & same_approval),
    ]:
        strata = [a[i] for i in np.where(mask)[0]]
        info[k] = dict(
            n=int(mask.sum()),
            overlap=int(d[mask].sum()),
            standardized=corpus_adjust(y[mask], d[mask], strata),
            simple=adjustment(y[mask], base[mask, :1], d[mask]),
            corpus=adjustment(y[mask], base[mask], d[mask]),
            mixed=adjustment(y[mask], mix[mask], d[mask]),
            generators=adjustment(y[mask], full[mask], d[mask]),
        )
    for f in ("standardized", "mixed", "generators"):
        v0 = info["found"][f]["estimate"]
        print(
            t,
            f,
            *[
                (n, round(v0[n]["value"], 1), [round(k, 1) for k in v0[n]["ci95"]])
                for n in ("public", "public_minus_released", "paired")
            ],
            flush=True,
        )
    return info


def run():
    p = v.PATH / "policy.json"
    assert sha256_file(p) == BASE
    reports = load_json(p)
    assert reports["analysis"] == sha256_file(hist.__file__)
    assert sha256_file(v.CARD) == hist.DATA
    roles = v.read()
    source = u.read()
    files = (
        "tokenizer.json",
        "added_tokens.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "tokenizer.model",
    )
    ids = {q: {f: sha256_file(model_path(q) / f) for f in files} for q in ("zs", "zd")}
    assert ids["zs"] == ids["zd"]
    _, archive, _ = h.archive()
    cards = {
        t: one(t, archive, source[t], roles[t]["oct24"], reports["panels"][t])
        for t in ("ties", "strict", "related")
    }
    out = dict(
        policy=BASE, tokenizer=hx(ids["zs"]), source=sha256_file(__file__), draws=BOOT, panels=cards
    )
    dest = v.PATH / "balance.json"
    if dest.exists():
        assert load_json(dest) == out
    else:
        print(save_json(dest, out))


if __name__ == "__main__":
    run()
