"""Cheap passage controls, separate from the original SQuAD analysis.

Run with rank2/cpu.sh python3 -B -m rank2.span_window fit, then promote the
separate seal to prereg/rank2_span_window.json before running assess.
See span_window.md for feature definitions, adaptations and limitations.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
import json
import math
import os
from pathlib import Path

import numpy as np

from rank2 import span_metric as metric


WIDTHS = (4, 10)
SEAL = "rank2_span_window.json"
OUT = "span_window.json"
STOP = frozenset("""
a an the and or but that this these those of to in for on from as by at with
its is are was were be been being am not his her their they it he she we you
i do does did has have had can will would could which who whom whose what when
why where how many much
""".split())
RADII = (3, 8, 20)
PENALTIES = (.03, .3, 3.)
SIMPLE = ("leader", "membership", "plurality", "f1vote", "sw", "swd", "anchor")
FAMILIES = ("surface", "local", "consensus", "local_vote")
LOCAL = ("sw", "swd", "anchor", "local", "local_vote")
BASE = ("supported", "blank", "log_tokens", "single", "log_chars", "capital", "digit",
        "expects_number", "expects_name", "question_overlap", "copied", "all_caps")
TEXT = ("sw", "swd", "anchor", "near3", "near8", "near20", "nearest", "log_count",
        "first", "answer_rarity", "bigrams")
VOTE = ("vote", "mean_f1", "best_supporter", "weighted_vote", "weighted_f1",
        "single_vote", "majority")


def _contains(p, a):
    return bool(a) and any(p[i:i+len(a)] == a for i, t in enumerate(p) if t == a[0])


def passage(question, context, answers):
    """Surface and passage features, plus normalized tokens. No reference text.

    The SW+D variant follows Richardson et al. (2013), Fig. 4. The local
    variants score neighborhoods of actual answer occurrences. Use deterministic
    summation even under a different Python hash seed.
    """
    q = tuple(metric.normalize(question).split())
    p = tuple(metric.normalize(context).split())
    starts = defaultdict(list)
    for i, token in enumerate(p):
        starts[token].append(i)
    weight = {t: math.log1p(1/len(ii)) for t, ii in starts.items()}
    focus = set(q).difference(STOP)
    located = [i for i, t in enumerate(p) if t in focus]
    bigrams = set(zip(q, q[1:]))
    num = bool(set(q) & {"when", "year", "date", "many", "much", "number", "age"})
    name = bool(set(q) & {"who", "whose", "whom", "where"})

    def vector(a):
        m, n = len(a), len(p)
        hits = [i for i in starts.get(a[0], ()) if p[i:i+m] == a] if m else []
        bag = set(q).union(a)
        width = min(n, len(bag))
        # Weighted token overlap in the best sliding window. Accumulate
        # quantized integer weights to eliminate accidental order effects.
        vals = [round(10**12*weight[t]) if t in bag else 0 for t in p]
        best = total = sum(vals[:width])
        for i in range(width, n):
            total += vals[i]-vals[i-width]
            best = max(best, total)
        sw = best/10**12
        novel = set(a).difference(q, STOP)
        distance = min((abs(i-j) for i in located for t in sorted(novel)
                        for j in starts.get(t, ())), default=max(n-1, 1))/max(n-1, 1)
        # For each occurrence, omit the candidate itself. Only distinct content
        # words count. Repeated copies of a question term receive no extra credit.
        mass = sum(weight[t] for t in sorted(focus.intersection(starts)))
        near = [0.]*len(RADII)
        big = inv = 0.
        for i in hits:
            j = i+m
            for d, r in enumerate(RADII):
                left, right = p[max(i-r, 0):i], p[j:j+r]
                words = focus.intersection(left+right)
                if mass:
                    near[d] = max(near[d], sum(weight[t] for t in sorted(words))/mass)
            pairs = set(zip(left, left[1:])).union(zip(right, right[1:]))
            big = max(big, len(bigrams & pairs)/max(1, len(bigrams)))
            for v in located:
                if v < i or v >= j:
                    inv = max(inv, 1/(i-v if v < i else v-j+1))
        anchor = sum(near)/len(near)
        rarity = sum(weight.get(t, 0.) for t in a)/max(1, len(a))
        return (int(bool(hits)), [sw, sw-distance, anchor, *near, inv, math.log1p(len(hits)),
                                  hits[0]/max(n, 1) if hits else 1., rarity, big])

    cache, surface, local, tokens = {}, [], [], []
    for text in answers:
        a = tuple(metric.normalize(text).split())
        tokens.append(a)
        if a not in cache:
            cache[a] = vector(a)
        supported, seq = cache[a]
        local.append(seq)
        cap = text.strip()[:1].isupper()
        digit = any(c.isdigit() for c in text)
        surface.append([supported, not a, math.log1p(len(a)), len(a) == 1, math.log1p(len(text)),
                        cap, digit, digit and num, cap and name, len(set(a) & set(q))/max(1, len(set(a))),
                        _contains(q, a), text.isupper()])
    return np.asarray(surface, float), np.asarray(local, float), tokens


@dataclass
class Features:
    surface: np.ndarray         # n x 10 x p
    local: np.ndarray           # n x 10 x l
    disrupted: np.ndarray       # same features on the registered B paragraph
    same: np.ndarray            # n x 10 x 10, normalized answer agreement
    f1: np.ndarray              # n x 10 x 10, peer token F1


def extract(rows, shuffled, labels):
    n = len(rows)
    assert len(shuffled) == n and labels.shape == (n, 10)
    surface = np.empty((n, 10, len(BASE)))
    local = np.empty((n, 10, len(TEXT)))
    b = np.empty_like(local)
    same = labels[:, :, None] == labels[:, None, :]
    overlap = np.empty_like(same, dtype=float)
    for i, row in enumerate(rows):
        a, e, tokens = passage(row.question, row.context, row.answers)
        aa, bb, _ = passage(row.question, shuffled[i], row.answers)
        assert np.array_equal(a, aa)
        assert np.array_equal(a[:, 0], row.supported)
        for key in ("log_count", "answer_rarity"):
            assert np.array_equal(e[:, TEXT.index(key)], bb[:, TEXT.index(key)])
        surface[i], local[i], b[i] = a, e, bb
        bags = [Counter(t) for t in tokens]
        for j, u in enumerate(tokens):
            for k in range(j+1):
                assert (u == tokens[k]) == same[i, j, k]
                hits = sum((bags[j] & bags[k]).values())
                val = 2*hits/max(1, len(u)+len(tokens[k]))
                overlap[i, j, k] = overlap[i, k, j] = val
    return Features(surface, local, b, same, overlap)


def priority(y, groups):
    """Equal article EM, exact historical ties by original reader index."""
    assert y.shape == (len(groups), 10) and len(y) and np.isin(y, (0, 1)).all()
    parts = [y[groups == g] for g in np.unique(groups)]
    means = [sum(Fraction(int(r[:, j].sum()), len(r)*len(parts)) for r in parts)
             for j in range(10)]
    order = np.array(sorted(range(10), key=lambda j: (-means[j], j)))
    return order, np.asarray(list(map(float, means)))


def _block(f, rows, readers, mean, disrupted=False):
    """Only the eligible reader slots enter committee features or scores."""
    ix = np.ix_(rows, readers)
    scope = np.ix_(rows, readers, readers)
    same = f.same[scope]
    f1 = f.f1[scope]
    mu = mean[readers]
    n = same.sum(2)
    k = len(readers)
    vote = np.stack((n/k, f1.mean(2), (same*mu).max(2), same@mu/k, f1@mu/k,
                     n == 1, n*2 > k), axis=2)
    ident = np.column_stack((mu, np.eye(10)[readers]))
    base = np.broadcast_to(ident, (len(rows), *ident.shape))
    text = f.disrupted if disrupted else f.local
    return np.concatenate((base, f.surface[ix], text[ix], vote), axis=2)


D = 11+len(BASE)
ALL = D+len(TEXT)+len(VOTE)
COLS = dict(surface=np.arange(D), local=np.arange(D+len(TEXT)),
            consensus=np.r_[0:D, D+len(TEXT):ALL], local_vote=np.arange(ALL))


def _ridge(f, rows, y, groups, order, mean):
    """Equal weight per width, article, question within article and reader.

    Centering within question and menu makes squared loss equivalent to
    regression on all pair differences, up to the common factor two.
    """
    assert rows.shape == (len(y),) == groups.shape
    names, ix, cnt = np.unique(groups, return_inverse=True, return_counts=True)
    weight = 1/(len(names)*cnt[ix.reshape(-1)])
    G, g = np.zeros((ALL, ALL)), np.zeros(ALL)
    for width in WIDTHS:
        readers = order[:width]
        X = _block(f, rows, readers, mean)
        z = y[:, readers].astype(float)
        X -= X.mean(1, keepdims=True)
        z -= z.mean(1, keepdims=True)
        X *= np.sqrt(weight/(len(WIDTHS)*width))[:, None, None]
        z *= np.sqrt(weight/(len(WIDTHS)*width))[:, None]
        X = X.reshape(-1, ALL)
        G += X.T @ X
        g += X.T @ z.ravel()
    penalty = np.diag(np.maximum(np.diag(G), .05**2))
    coefs = {}
    for family, wanted in COLS.items():
        for c, lam in enumerate(PENALTIES):
            beta = np.zeros(ALL)
            beta[wanted] = np.linalg.solve((G+lam*penalty)[np.ix_(wanted, wanted)], g[wanted])
            coefs[f"{family}_{c}"] = beta.round(9)
    return coefs


def _actions(f, rows, order, mean, coefs, disrupted=False):
    result = {}
    for width in WIDTHS:
        readers = order[:width]
        X = _block(f, rows, readers, mean, disrupted)
        scores = dict(leader=np.zeros(X.shape[:2]), membership=X[:, :, 11],
                      plurality=X[:, :, -len(VOTE)], f1vote=X[:, :, -len(VOTE)+1])
        scores.update({k: X[:, :, D+TEXT.index(k)] for k in ("sw", "swd", "anchor")})
        keys = list(coefs)
        values = np.einsum("nwf,bf->bnw", X, np.stack(list(coefs.values())))
        scores.update(zip(keys, values))
        assert np.isfinite(X).all() and np.isfinite(values).all()
        result[width] = {k: readers[s.round(11).argmax(1)] for k, s in scores.items()}
    return result


def train(f, groups, history, full, y):
    """Fit and choose on history only. y contains history EM rows only."""
    assert history.dtype == full.dtype == bool and len(groups) == len(history) == len(full)
    assert np.array_equal(full, f.surface[:, :, 0].astype(bool).all(1))
    assert not set(groups[history]) & set(groups[~history])
    a, b = np.flatnonzero(history), np.flatnonzero(~history)
    g = groups[history]
    assert y.shape == (len(a), 10) and len(b) and len(set(g)) > 1
    cv = []
    for key in np.unique(g):
        fit = g != key
        test = ~fit & full[a]
        if not test.any():
            continue
        seq, prior = priority(y[fit], g[fit])
        beta = _ridge(f, a[fit], y[fit], g[fit], seq, prior)
        act = _actions(f, a[test], seq, prior, beta)
        observed = y[test]
        cv.append({k: {rule: int(observed[np.arange(len(observed)), ids].sum())
                       for rule, ids in v.items()} for k, v in act.items()})
        cv[-1]["n"] = len(observed)
    assert cv
    seq, prior = priority(y, g)
    beta = _ridge(f, a, y, g, seq, prior)
    candidates = list(SIMPLE)+list(beta)
    means = {rule: {k: sum(Fraction(r[k][rule], r["n"]*len(cv)) for r in cv) for k in WIDTHS}
             for rule in candidates}

    def pick(keys):
        return max(keys, key=lambda rule: sum(means[rule].values()))

    chosen = {name: pick([f"{name}_{c}" for c in range(len(PENALTIES))]) for name in FAMILIES}
    chosen["selected"] = pick(candidates)
    report = dict(n_cv_groups=len(cv), order=seq.tolist(), historical_em=prior.tolist(),
                  cv={k: {str(w): float(100*s) for w, s in v.items()} for k, v in means.items()},
                  chosen=chosen, coefficients={name: coef.tolist() for name, coef in beta.items()},
                  columns=["accuracy"]+[f"reader_{j}" for j in range(10)]+list(BASE+TEXT+VOTE))
    raw = _actions(f, b, seq, prior, beta)
    disrupted = _actions(f, b, seq, prior, beta, True)
    picks = {}
    for k in WIDTHS:
        d = {rule: raw[k][rule] for rule in SIMPLE}
        for rule in (*SIMPLE, *FAMILIES, "selected"):
            source = chosen.get(rule, rule)
            d[rule] = raw[k][source]
            if rule in LOCAL or rule == "selected":
                d[rule+"_b"] = disrupted[k][source]
            else:
                assert np.array_equal(d[rule], disrupted[k][source])
        assert all(np.isin(ids, seq[:k]).all() for ids in d.values())
        assert np.array_equal(d["leader"][full[b]], d["membership"][full[b]])
        picks[k] = d
    for key in ("sw", "swd", "anchor", "surface", "local", "local_b"):
        assert np.all((picks[4][key] == picks[10][key]) | np.isin(picks[10][key], seq[4:]))
    return report, picks


def contrasts(grades, picks):
    """Rows aligned to one assessment subset. Positive differences favor the left."""
    n = len(grades)
    assert grades.shape == (n, 10)
    values = {}
    for k in WIDTHS:
        bank = picks[k]
        assert all(len(ids) == n for ids in bank.values())
        values[k] = {key: grades[np.arange(n), ids] for key, ids in bank.items() if ids.ndim == 1}
        for key in ("q", "e", "b"):
            assert bank[key].shape == (n, 3)
            values[k][key] = grades[np.arange(n)[:, None], bank[key]].mean(1)
    assert values[4].keys() == values[10].keys()
    values["delta"] = {key: values[10][key]-v for key, v in values[4].items()}
    stats = {}
    pairs = [("e", key) for key in values[4] if key != "e"]
    pairs.extend([("local", "surface"), ("local_vote", "consensus"),
                  ("selected", "plurality"), ("selected", "leader")])
    for rule in (*LOCAL, "selected"):
        pairs.append((rule, rule+"_b"))
    for k, d in values.items():
        stats.update({f"{k}/{key}": v for key, v in d.items()})
        for left, right in pairs:
            stats[f"{k}/{left}-{right}"] = d[left]-d[right]
        for rule in (*LOCAL, "selected"):
            stats[f"{k}/eb-minus-{rule}"] = (d["e"]-d["b"])-(d[rule]-d[rule+"_b"])
    for left, right in pairs:
        key = left+"-"+right
        assert np.max(np.abs(stats["delta/"+key]-(stats["10/"+key]-stats["4/"+key]))) < 1.e-12
    return stats


def intervals(values, groups):
    """Pointwise paired article t intervals in points. No selection on assessment."""
    from scipy.stats import t
    ids, ix, n = np.unique(groups, return_inverse=True, return_counts=True)
    G = len(ids)
    assert G >= 2
    x = np.column_stack(list(values.values()))
    assert len(x) == len(groups) and np.isfinite(x).all()
    u = np.zeros((G, x.shape[1]))
    np.add.at(u, ix.reshape(-1), x)
    u *= 100/n[:, None]
    mu = u.mean(0)
    se = u.std(0, ddof=1)/math.sqrt(G)
    c = t.ppf(.975, G-1)
    leave = (G*mu-u)/(G-1)
    return {name: dict(point=float(mu[i]), se=float(se[i]), lower=float(mu[i]-c*se[i]),
                       upper=float(mu[i]+c*se[i]), delete=[float(leave[:, i].min()),
                                                           float(leave[:, i].max())])
            for i, name in enumerate(values)}


def evaluate(y, groups, full, picks):
    panels = {}
    for name, use in [("full", full), ("all", np.ones_like(full))]:
        actions = {k: {label: v[use] for label, v in d.items()} for k, d in picks.items()}
        out = dict(n=int(use.sum()), groups=len(set(groups[use])))
        for metric_name, v in y.items():
            stats = contrasts(v[use], actions)
            out[metric_name] = intervals(stats, groups[use])
        panels[name] = out
    return panels


def _disrupted(m, rows):
    """Use the actual scored bank. Strip the known prefix and suffix exactly."""
    z, _ = m.enroll.enrollment()
    path = m.enroll.BASE/z["job"]/"b.jsonl"
    prefix = m.enroll.h.stage.INSTRUCTION+"\n\nPassage: "
    out = []
    with path.open(encoding="utf-8") as src:
        for i, line in enumerate(src):
            prompt, answers = json.loads(line)
            q = rows[i].question
            suffix = "\n\nQuestion: "+q
            assert prompt.startswith(prefix) and prompt.endswith(suffix)
            text = prompt[len(prefix):-len(suffix)]
            assert prompt == m.enroll.h.prompt(q, text) and answers == list(rows[i].answers)
            out.append(text)
    assert len(rows) == len(out) and m.sha(path) == z["suites"]["b"]["sha"]
    return out


def _pins(m):
    assert __debug__
    return dict(m.pins(), **{str(p.relative_to(m.ROOT)): m.sha(p)
                            for p in (Path(__file__).resolve(), m.LOCK)})


def prepare(m):
    """Authenticate the primary historical seal and all score banks first."""
    paths = _pins(m)
    primary = json.loads(m.LOCK.read_bytes())
    assert primary["job"].isdigit() and primary["pins"] == m.pins()
    report = primary["report"]
    p = m.open_scores()
    assert p.metadata() == report["metadata"] and paths == _pins(m)
    history = m.history(p)
    assert report["digests"] == {k: m.digest(v) for k, v in history.items()}
    seq = m.sorted_ids(m.fractions(history["em"], p.groups[p.history]))
    assert seq.tolist() == report["order"] and list(m.stage.SYSTEMS) == report["systems"]
    baseline = m.direct(p.labels, p.scores, seq)
    mask = ~p.history
    for k in WIDTHS:
        for name, ids in baseline[k].items():
            assert m.digest(ids[mask]) == report["actions"][str(k)][name]
    f = extract(p.rows, _disrupted(m, p.rows), p.labels)
    learned, picks = train(f, p.groups, p.history, p.full, history["em"])
    assert learned["order"] == report["order"]
    for k in WIDTHS:
        for label, key in (("leader", "h"), ("plurality", "plurality")):
            assert np.array_equal(picks[k][label], baseline[k][key][mask])
        for arm in ("q", "e", "b"):
            picks[k][arm] = np.column_stack([baseline[k][arm+":"+tag][mask] for tag in m.TAGS])
    hashes = {str(k): {a: m.digest(ids) for a, ids in d.items()} for k, d in picks.items()}
    assert paths == _pins(m)
    return dict(pins=paths, metadata=p.metadata(), fit=learned, actions=hashes), p, picks


def _sealed(m, path):
    """Replay every history digest and every prediction before requesting grades."""
    pin = m.sha(path)
    lock = json.loads(path.read_bytes())
    assert lock["job"].isdigit() and lock["pins"] == _pins(m)
    fresh, p, picks = prepare(m)
    assert lock == dict(fresh, job=lock["job"]) and m.sha(path) == pin
    assert fresh["pins"] == _pins(m)
    y = m.grade.grades(p.responses(False))
    m.validate_grades(p.labels[~p.history], y)
    assert m.sha(path) == pin and _pins(m) == fresh["pins"]
    return p, picks, y, pin, fresh


def main():
    from rank2 import span_panel as m
    from rank2.decision import save
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fit", "assess"))
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("verification requires enabled assertions")
    path = m.ROOT/"prereg"/SEAL
    directory = m.enroll.private()
    job = os.environ["SLURM_JOB_ID"]
    if args.action == "fit":
        assert not path.exists()
        record, _, _ = prepare(m)
        save(directory/SEAL, dict(record, job=job))
        print("PASS", record["metadata"], record["fit"]["chosen"], flush=True)
    else:
        p, picks, y, pin, fresh = _sealed(m, path)
        panels = evaluate(y, p.groups[~p.history], p.full[~p.history], picks)
        assert m.sha(path) == pin and _pins(m) == fresh["pins"]
        save(directory/OUT, dict(job=job, pins=fresh["pins"], seal=pin, panels=panels,
                                 chosen=fresh["fit"]["chosen"],
                                 digests={k: m.digest(v) for k, v in y.items()}))
        print("PASS", panels["full"]["em"]["10/e-selected"],
              panels["full"]["em"]["delta/e-selected"], flush=True)


if __name__ == "__main__":
    main()
