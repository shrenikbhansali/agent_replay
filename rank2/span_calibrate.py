"""History-only port of the NQ full-menu calibrator to the ten SQuAD readers.

Requires both previously promoted span seals. Run fit, promote the independent
seal, then run assess. Only assess can request assessment references.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np

from rank2 import span_metric as metric, span_window as window, veto_nq as v


SEAL = "rank2_span_calibrate.json"
OUT = "span_calibrate.json"
WIDTHS = (4, 10)
ARMS = ("q", "e", "b")
SOURCES = {
    "rank2/veto_nq.py": "86a29efb689d7139fa552ae0bfcb7911123cb0475768be17debfa5104c8ad7f6",
    "rank2/helm_controls.py": "5129903d7f0cd02b6a2f80db2e2a0fe86b7760d01000a5c6d21a62efb44b73c1",
    "rank2/span_metric.py": "95c272c0dc2ff25f09c0ff0379e5d3765a265d16454969036b2164fe7763d921",
    "rank2/span_window.py": "8864d9d73348556397457eadc0735d0c44de59c7ac65442a93b40cb045f6c7b1",
}


def bank(groups, answers, passages, scores):
    """Match veto_nq.bank but use the pinned SQuAD v1.1 normalization.

    The actual paragraph feeds lexical features for *all* arms. Only the
    model's verdict prompt changes between Q, E and B.
    """
    n = len(groups)
    assert len(passages) == len(answers) == n
    labels = np.empty((n, 10), int)
    features = np.empty((n, 10, 11), float)
    for i, (row, text) in enumerate(zip(answers, passages)):
        assert len(row) == 10
        classes = {"": 0}
        paragraph = " " + metric.normalize(text) + " "
        words = set(paragraph.split())
        for c, answer in enumerate(row):
            a = metric.normalize(answer)
            lex = a.split()
            labels[i, c] = classes.setdefault(a, len(classes))
            target = " " + a + " "
            pos = paragraph.find(target) if a else -1
            j, count = pos, 0
            while j >= 0:
                count += 1
                j = paragraph.find(target, j+1)
            features[i, c] = (pos >= 0, bool(a), not answer.strip(),
                              math.log1p(len(answer.strip())), math.log1p(len(lex)),
                              len(lex) == 1, any(ch.isdigit() for ch in a), math.log1p(count),
                              pos/len(paragraph) if pos >= 0 else 1.,
                              sum(t in words for t in lex)/max(1, len(lex)), math.log(len(paragraph)))
    assert all(s.shape == labels.shape and np.isfinite(s).all() for s in scores.values())
    return v.Bank(np.asarray(groups), labels, features[:, :, 0].astype(bool), features, scores)


def _plain(d):
    return v.Bank(d.groups, d.labels, d.support, d.lexical, {})


def _cheap(train, y, held, widths):
    """All cheap policies in the NQ comparison, scored from a ten-slot fit."""
    train, held = _plain(train), _plain(held)
    seq, mu = window.priority(y, train.groups)
    w = v.weights(train.groups)*len(y)
    x, votes = v.features(train, seq, mu)
    learned = v.logistic(x, y[:, seq], w)
    a, ax = v.anchor(train, seq[:4], mu)
    fixed = v.nominate(train, seq, a, x, votes, learned)
    ya, yb = v.take(y, a), v.take(y, fixed["B"])
    veto = v.logistic(ax["cheap"], ya, w)
    discordant = ya != yb
    z = v.gate_features(train, seq, x, ax["cheap"], fixed)["cheap"]
    pair = v.logistic(z[discordant], yb[discordant], w[discordant])
    a, ax = v.anchor(held, seq[:4], mu)
    error = 1.-veto(ax["cheap"])
    out = {}
    for k in widths:
        menu = seq[:k]
        xx, votes = v.features(held, menu, mu)
        fixed = v.nominate(held, menu, a, xx, votes, learned)
        z = v.gate_features(held, menu, xx, ax["cheap"], fixed)["cheap"]
        out[k] = v.Predictions(fixed, {"veto/cheap": error, "pair/cheap": pair(z)})
    return out


def _portfolio(train, y):
    """Identical historical five-fold cheap portfolio, refitting reader priorities."""
    folds = v.folds(train.groups)
    oof = v.Predictions({}, {})
    for f in range(5):
        val = folds == f
        z = _cheap(train.rows(~val), y[~val], train.rows(val), [10])[10]
        for src, dest in ((z.fixed, oof.fixed), (z.override, oof.override)):
            for label, a in src.items():
                dest.setdefault(label, np.empty(len(y), dtype=a.dtype))[val] = a
    return v.choose(oof, y, train.groups, [])


def fit(train, y, held, tags):
    """Fit on every historical row. Output held-out slot indices, no grades.

    Primary full/{q,e,b} fits train on the ten-reader menu. Reuse each on
    four with newly computed ranks, votes and margins within that menu.
    """
    assert len(tags) == len(set(tags)) == 3
    keys = [a+"/"+t for a in ARMS for t in tags]
    assert set(keys) == set(train.scores) == set(held.scores)
    assert not set(train.groups) & set(held.groups)
    assert y.shape == train.labels.shape and np.isin(y, [0., 1.]).all()
    seq, mu = window.priority(y, train.groups)
    w = v.weights(train.groups)*len(y)
    selection = _portfolio(train, y)
    base = _cheap(train, y, held, WIDTHS)
    x, _ = v.features(train, seq, mu)
    assert x.shape == (*y.shape, 28)
    learned = v.logistic(x, y[:, seq], w)
    models = {key: v.logistic(v.richer(train, seq, x, key), y[:, seq], w) for key in keys}
    out = {}
    for k in WIDTHS:
        menu = seq[:k]
        picks, _ = v.decisions(base[k], selection["thresholds"])
        picks["cheap"] = picks[selection["cheap"]]
        # NQ voting excludes normalized-empty classes. Keep that convention
        # inside the cheap portfolio but also evaluate the primary span vote.
        picks["nq_plurality"] = picks.pop("plurality")
        xx, _ = v.features(held, menu, mu)
        xk = x if k == 10 else v.features(train, menu, mu)[0]
        picks["refit/learned"] = (picks["learned"] if k == 10 else
                                  menu[v.logistic(xk, y[:, menu], w)(xx).argmax(1)])
        prob = learned(xx)
        assert np.array_equal(picks["learned"], menu[prob.argmax(1)])
        picks["core/learned"] = menu[prob[:, :4].argmax(1)]
        for key in keys:
            hx = v.richer(held, menu, xx, key)
            assert hx.shape == (len(held.groups), k, 35)
            prob = models[key](hx)
            picks["full/"+key] = menu[prob.argmax(1)]
            picks["core/full/"+key] = menu[prob[:, :4].argmax(1)]
            picks["max/"+key] = menu[held.scores[key][:, menu].argmax(1)]
            # Keep E's scaler and coefficients, changing only verdict inputs.
            e = "e/"+key.split("/")[1]
            picks["swap/"+key] = menu[models[e](hx).argmax(1)]
            if k == 4:
                model = v.logistic(v.richer(train, menu, xk, key), y[:, menu], w)
                picks["refit/"+key] = menu[model(hx).argmax(1)]
            else:
                picks["refit/"+key] = picks["full/"+key]
        for t in tags:
            assert np.array_equal(picks["swap/e/"+t], picks["full/e/"+t])
        assert all(np.isin(a, menu).all() for a in picks.values())
        out[k] = picks
    selection.update(order=seq.tolist(), history_em=mu.tolist())
    return selection, out


def augment(acts, window_picks, tags):
    for k in WIDTHS:
        a, b = acts[k], window_picks[k]
        assert np.array_equal(a["H"], b["leader"])
        assert np.array_equal(a["containment"], b["membership"])
        for arm in ARMS:
            assert np.array_equal(np.column_stack([a[f"max/{arm}/{t}"] for t in tags]), b[arm])
        a["plurality"] = b["plurality"]
        for label in ("sw", "swd", "anchor", "surface", "local", "consensus",
                      "local_vote", "selected", "f1vote"):
            a["window/"+label] = b[label]


def contrasts(y, acts, seq, tags):
    """One observation per question. Integrate policies, never their scores."""
    values, stats = {}, {}
    for k in WIDTHS:
        raw = {label: v.take(y, ids) for label, ids in acts[k].items()}
        pooled = v.pooled(raw, tags)
        pooled["oracle"] = y[:, seq[:k]].max(1)
        for t in tags:
            for arm in ARMS:
                name = f"full/{arm}/{t}"
                pooled[name] = raw[name]
        values[k] = pooled
    assert values[4].keys() == values[10].keys()
    values["delta"] = {label: values[10][label]-a for label, a in values[4].items()}
    for width, d in values.items():
        stats.update({f"{width}/{name}": a for name, a in d.items()})
        for arm in ARMS:
            key = "full/"+arm
            for rival in ("learned", "cheap", "max/"+arm, "window/selected"):
                stats[f"{width}/{key}-{rival}"] = d[key]-d[rival]
        for rival in ("full/q", "full/b", "swap/q", "swap/b", "H", "A", "plurality",
                      "supported_plurality", "window/sw", "window/swd", "window/anchor",
                      "window/local", "window/local_vote", "window/f1vote", "oracle"):
            stats[f"{width}/full/e-{rival}"] = d["full/e"]-d[rival]
        for rival in ("refit/q", "refit/b", "refit/learned"):
            stats[f"{width}/refit/e-{rival}"] = d["refit/e"]-d[rival]
        for t in tags:
            for arm in ("q", "b"):
                stats[f"{width}/full/e-full/{arm}/{t}"] = d["full/e/"+t]-d[f"full/{arm}/{t}"]
    # Reveal all ten candidates for feature calculation, then restrict release
    # to the first four. This is a mechanism diagnostic, not a four-call policy.
    for label in ("learned", "full/q", "full/e", "full/b"):
        middle = values[10]["core/"+label]
        release = values[10][label]-middle
        rerank = middle-values[4][label]
        assert np.max(abs(values["delta"][label]-release-rerank)) < 1.e-12
        stats["release/"+label] = release
        stats["rerank/"+label] = rerank
    for term in ("release", "rerank"):
        for arm in ("q", "b"):
            stats[f"{term}/full/e-full/{arm}"] = stats[term+"/full/e"]-stats[f"{term}/full/{arm}"]
    return stats


def evaluate(y, groups, full, acts, seq, tags, summarize=window.intervals):
    out = {}
    for label, keep in (("full", full), ("all", np.ones_like(full))):
        z = {k: {t: a[keep] for t, a in d.items()} for k, d in acts.items()}
        result = dict(n=int(keep.sum()), groups=len(set(groups[keep])))
        for grade, arr in y.items():
            rows = contrasts(arr[keep], z, seq, tags)
            result[grade] = summarize(rows, groups[keep])
        out[label] = result
    return out


def _cost(p, seq, tags):
    """History-fixed EM priority. Equal article means on assessment."""
    out = {}
    for subset in ("full", "all"):
        mask = (~p.history) & p.subset(subset)
        w = v.weights(p.groups[mask])
        rows = {}
        for k in WIDTHS:
            for arm in ARMS:
                for tag in tags:
                    ref = p.refs[tag][arm][mask][:, seq[:k]]
                    length = p.lengths[tag][arm][mask][:, seq[:k]]
                    first = np.ones_like(ref, bool)
                    for j in range(1, k):
                        first[:, j] = ~(ref[:, :j] == ref[:, j, None]).any(1)
                    avg = lambda a: round(float(w @ a.sum(1)), 8)
                    rows[f"{k}/{arm}/{tag}"] = dict(calls=k, tokens=avg(length),
                                                   distinct=avg(first), distinct_tokens=avg(length*first))
        out[subset] = rows
    return out


def _pins(m):
    assert __debug__
    prior = m.ROOT/"prereg"/window.SEAL
    paths = window._pins(m)
    for key, expected in SOURCES.items():
        assert m.sha(m.ROOT/key) == expected, key
        paths[key] = expected
    for path in (Path(__file__).resolve(), prior):
        paths[str(path.relative_to(m.ROOT))] = m.sha(path)
    return paths


def _rounded(x):
    # Only after all policy choices, for stable reporting across CPU models.
    if isinstance(x, dict):
        return {k: _rounded(v0) for k, v0 in x.items()}
    if isinstance(x, list):
        return [_rounded(v0) for v0 in x]
    return round(x, 10) if isinstance(x, float) else x


def prepare(m):
    pins = _pins(m)
    prior = json.loads((m.ROOT/"prereg"/window.SEAL).read_bytes())
    assert prior["job"].isdigit() and prior["pins"] == window._pins(m)
    fresh, p, old = window.prepare(m)
    assert prior == dict(fresh, job=prior["job"]) and pins == _pins(m)
    history = m.history(p)
    digests = {k: m.digest(v0) for k, v0 in history.items()}
    assert digests == json.loads(m.LOCK.read_bytes())["report"]["digests"]
    data = bank(p.groups, [r.answers for r in p.rows], [r.context for r in p.rows],
                {arm+"/"+tag: p.scores[tag][arm] for tag in m.TAGS for arm in ARMS})
    assert np.array_equal(data.support, [r.supported for r in p.rows])
    assert np.array_equal(data.support.all(1), p.full)
    assert np.array_equal(data.labels[:, :, None] == data.labels[:, None, :],
                          p.labels[:, :, None] == p.labels[:, None, :])
    train, held = data.rows(p.history), data.rows(~p.history)
    selection, actions = fit(train, history["em"], held, m.TAGS)
    assert selection["order"] == prior["fit"]["order"]
    augment(actions, old, m.TAGS)
    hashes = {str(k): {key: m.digest(ids) for key, ids in d.items()} for k, d in actions.items()}
    cost = _cost(p, np.asarray(selection["order"]), m.TAGS)
    assert _pins(m) == pins
    return dict(pins=pins, metadata=p.metadata(), history=digests, fit=_rounded(selection),
                actions=hashes, cost=cost), p, actions


def _sealed(m, path):
    before = m.sha(path)
    lock = json.loads(path.read_bytes())
    assert lock["job"].isdigit() and lock["pins"] == _pins(m)
    fresh, p, actions = prepare(m)
    assert lock == dict(fresh, job=lock["job"])
    assert m.sha(path) == before and fresh["pins"] == _pins(m)
    y = m.grade.grades(p.responses(False))
    m.validate_grades(p.labels[~p.history], y)
    assert m.sha(path) == before and fresh["pins"] == _pins(m)
    return before, fresh, p, actions, y


def main():
    from rank2 import span_panel as m
    from rank2.decision import save
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fit", "assess"))
    mode = parser.parse_args().action
    if not __debug__:
        raise RuntimeError("verification requires enabled assertions")
    path = m.ROOT/"prereg"/SEAL
    directory = m.enroll.private()
    job = os.environ["SLURM_JOB_ID"]
    if mode == "fit":
        assert not path.exists()
        z, _, _ = prepare(m)
        save(directory/SEAL, dict(job=job, **z))
        print("PASS", z["metadata"], z["fit"]["cheap"], flush=True)
    else:
        from rank2.span_assess import Intervals
        digest, z, p, actions, y = _sealed(m, path)
        seq = np.array(z["fit"]["order"])
        panels = evaluate(y, p.groups[~p.history], p.full[~p.history], actions, seq, m.TAGS,
                          lambda rows, groups: Intervals(groups).summarize(rows))
        assert digest == m.sha(path) and z["pins"] == _pins(m)
        save(directory/OUT, dict(job=job, seal=digest, pins=z["pins"], cost=z["cost"],
                                 cheap=z["fit"]["cheap"], draws=m.DRAWS, seed=m.SEED,
                                 digests={key: m.digest(v0) for key, v0 in y.items()}, panels=panels))
        primary = panels["full"]["em"]
        for s in ("10/full/e", "10/full/e-full/q", "10/full/e-full/b", "10/full/e-learned",
                  "10/full/e-window/selected", "delta/full/e-full/q", "delta/full/e-full/b"):
            print(s, primary[s], flush=True)
        print("PASS", flush=True)


if __name__ == "__main__":
    main()
