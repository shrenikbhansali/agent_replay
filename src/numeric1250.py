"""Paired, multi-column resampling for fixed and seed-dependent groups of problems."""
import sys

import numpy as np

from bxproof import ROOT, load

OUT = ROOT/"results/program/1250"
FIELDS = ["score", "strict", "truncated", "echo", "contains", "calculation", "terminal", "explicit",
          "guarded", "echo_free", "marked_format"]
N = dict(gsm=1319, svamp=1000)
MODELS = ("o37", "qwen3")
SEEDS = [119301, 119302, 119303]


def estimate(values, seed, mask=None, rep=10000):
    """Resample questions and paired seeds, including the denominator of any subgroup."""
    x = np.stack(list(values.values())).astype(float)
    nf, ns, n = x.shape
    assert 1 <= ns <= 3 and np.isfinite(x).all()
    keep = np.ones((ns, n)) if mask is None else np.broadcast_to(np.asarray(mask, float), (ns, n))
    assert np.isin(keep, [0, 1]).all() and keep.sum(1).min() > 1
    total = (x*keep).sum(2)
    point = total.sum(1)/keep.sum()
    raw = (x*keep).reshape(nf*ns, n)
    samples = []
    qi, si = [np.random.default_rng(k) for k in np.random.SeedSequence(seed).spawn(2)]
    for i in range(0, rep, 250):
        count = min(rep-i, 250)
        q = qi.multinomial(n, np.full(n, 1/n), count).astype(float)
        s = si.multinomial(ns, np.full(ns, 1/ns), count)
        denominator = ((q @ keep.T)*s).sum(1)
        assert denominator.min() > 0
        sums = (raw @ q.T).reshape(nf, ns, count)
        samples.append((sums*s.T).sum(1)/denominator)
    ci = np.percentile(np.concatenate(samples, axis=1)*100, [2.5, 97.5], axis=1)
    result = {k: dict(mean=float(point[j]*100), interval=ci[:, j].tolist(),
                      by_seed=(total[j]/keep.sum(1)*100).tolist()) for j, k in enumerate(values)}
    return dict(n=keep.sum(1).astype(int).tolist(), stats=result)


def calculate(card, rep=10000):
    assert card["columns"] == FIELDS and card["seeds"] == SEEDS[:len(card["seeds"])]
    ns = len(card["seeds"])
    results = {}
    for ds, n in N.items():
        new = np.asarray(card["novel"][ds], bool)
        assert new.shape == (n,) and 0 < new.sum() < n
        for model in MODELS:
            def get(role, view):
                years = card["seeds"] if role == "equal" else [SEEDS[0]]*ns
                y = np.array([card["runs"][f"{model}/{year}/{role}"][ds][view] for year in years], float)
                assert y.shape == (ns, n, len(FIELDS)) and np.isin(y, (0, 1)).all()
                assert np.all(y[..., 1] <= y[..., 0]) and np.all(y[..., 8] <= y[..., 0])
                assert np.array_equal(y[..., 9], y[..., 0]*(1-y[..., 3]))
                return y
            full, smaller = {}, {}
            for role in ("base", "equal"):
                for view in ("none", "start"):
                    z = get(role, view)
                    for j, col in enumerate(FIELDS):
                        key = "/".join((col, role, view))
                        full[key] = z[..., j]
                        if col in ("score", "strict", "guarded", "echo", "calculation", "echo_free"):
                            smaller[key] = z[..., j]
            for series in (full, smaller):
                for col in sorted({k.split("/")[0] for k in series}):
                    for role in ("base", "equal"):
                        prefix = col+"/"+role+"/"
                        series[prefix+"change"] = series[prefix+"start"]-series[prefix+"none"]
                    series[col+"/interaction"] = series[col+"/equal/change"]-series[col+"/base/change"]
            results[ds+"/"+model] = dict(all=estimate(full, 1250, rep=rep),
                                          absent=estimate(smaller, 1250, new, rep))
    decisions = {}
    for model in MODELS:
        ok = all(results[f"{ds}/{model}"]["absent"]["stats"]["score/interaction"]["interval"][0] > 20
                 for ds in N)
        decisions[model] = ok if ns == 3 else None
    return dict(results=results, decisions=decisions)


def test():
    x = np.arange(60).reshape(3, 20)/60
    unit = np.ones_like(x)
    v = dict(a=x, b=-x, d=unit-x)
    for mask in [None, x > .09, np.arange(20) > 9]:
        r = estimate(v, 1250, mask, rep=1000)["stats"]
        np.testing.assert_allclose(r["a"]["interval"], -np.array(r["b"]["interval"])[::-1])
        np.testing.assert_allclose(r["a"]["interval"], 100-np.array(r["d"]["interval"])[::-1])
        np.testing.assert_allclose(r["a"]["mean"], 100*np.average(x, weights=None if mask is None else
                                  np.broadcast_to(mask, x.shape)))
    print("Matched paired constant, complement and seed-dependent denominator checks.")


if __name__ == "__main__":
    if sys.argv[1] == "test":
        test()
    else:
        d = load(OUT/(sys.argv[1]+".json"))
        results = calculate(d)
        assert all(v == d[k] for k, v in results.items())
        print("All withdrawal scores, guard contrasts and intervals match.")
