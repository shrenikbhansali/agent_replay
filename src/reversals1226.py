"""Analyze the complete 3 x 3 distribution of order responses in paired fits."""
from collections import defaultdict
import itertools
import os
from pathlib import Path
import sys

import numpy as np

from bxproof import ROOT, sha, freeze, load

PLAN = ROOT/"notes/1226_reversals.md"
OUT = ROOT/"results/program/1226"
MODELS = ("o37", "qwen3")
SQL = ("spider", "bird")
SPLIT = ("gsm", "svamp")
RANDOM = 1226
ORDERS = ("oq", "qo")


def sign_pair(panel, env):
    if env in SQL:
        offers = [panel["proposals"][m] for m in MODELS]
        wins = np.stack([v["correct"] for v in offers], axis=1)
        ok = ~np.asarray([v["missing"] for v in offers], bool).any(axis=0)
    elif env in SPLIT:
        wins = np.array(panel["correct"])
        ok = (np.asarray(panel["both_numeric"], bool) if "both_numeric" in panel else np.ones(len(wins), bool))
    else:
        wins = np.array(panel["correct"])
        ok = np.asarray(panel["present"], bool).all(axis=1)
    sign = wins[:, 0]-wins[:, 1]
    ids = np.flatnonzero(ok & (sign != 0))
    groups = np.asarray(panel.get("groups", list(range(len(wins))))) if env in SQL else np.arange(len(wins))
    assert len(wins) == len(groups) and ids.size >= 2
    return sign[ids], ids, groups


def sample(arrays, groups, rep):
    data = np.stack(list(arrays.values()), axis=0)
    f, k, n = data.shape
    assert n == len(groups)
    labels, ids = np.unique(groups, return_inverse=True)
    m = len(labels)
    assert m > 1
    # Do not allocate a problem x problem matrix for full MMLU-Pro.
    values = np.stack([np.bincount(ids, weights=v, minlength=m) for v in data.reshape(-1, n)])
    sizes = np.bincount(ids)
    rng, seeds = [np.random.default_rng(z) for z in np.random.SeedSequence(RANDOM).spawn(2)]
    result = np.empty((rep, f))
    for j in range(0, rep, 256):
        num = min(256, rep-j)
        freq = rng.multinomial(m, np.full(m, 1/m), size=num)
        weight = seeds.multinomial(k, np.full(k, 1/k), size=num)/k
        x = (freq.astype(float) @ values.T).reshape(num, f, k)
        result[j:j+num] = (x*weight[:, None]).sum(2)/(freq @ sizes)[:, None]
    return dict(zip(arrays, result.T, strict=True))


def effect(arrays, groups, rep, ratio=False):
    draws = sample(arrays, groups, rep)
    def interval(x):
        return np.percentile(x*100, [2.5, 97.5]).tolist()
    out = {name: dict(mean=float(y.mean()*100), by_seed=(y.mean(1)*100).tolist(), interval=interval(draws[name]))
           for name, y in arrays.items()}
    if ratio:
        success = int(arrays["aligned"].sum()*2)
        total = int(arrays["switch"].sum()*2)
        keep = draws["switch"] > 0
        ci = interval(draws["aligned"]/draws["switch"]) if keep.all() else None
        out["fraction"] = dict(numerator=success, denominator=total, mean=100*success/total if total else None,
                               interval=ci, defined=int(keep.sum()), draws=rep)
        if total:
            assert np.isclose(success/total, (1+out["D"]["mean"]/out["switch"]["mean"])/2)
    return out


def corner(a, b):
    return (a == 1) & (b == -1), (a == -1) & (b == 1)


def compare(first, last, sign, idx, groups, rep, whole=True, subjects=None):
    assert first.shape == last.shape and first.ndim == 4
    assert first.shape[2] == 2 and first.shape[1] == len(groups)
    k = len(first)
    s, t = [(v[:, idx, 0, 0]-v[:, idx, 1, 0])*sign[None] for v in (first, last)]
    y, z = [v[:, idx][..., 0] for v in (first, last)]
    assert np.isin(np.stack([y, z]), (0, 1)).all()
    pos, neg = corner(s, t)
    net = pos.astype(float)-neg
    d = (s-t)/2
    edge = d*(np.abs(d) == .5)
    assert np.array_equal(d, net+edge)
    matched = y.sum(2) == z.sum(2)
    changed = (y != z).any(2)
    assert np.array_equal(pos | neg, matched & changed)
    same = np.abs(s) == np.abs(t)
    assert np.all(~matched | same)
    aligned = ((s == 1).astype(float)+(t == -1))/2
    counter = ((s == -1).astype(float)+(t == 1))/2
    switch = (np.abs(s)+np.abs(t))/2
    assert np.array_equal(d, aligned-counter) and np.array_equal(switch, aligned+counter)
    stats = dict(D=d, positive=pos, negative=neg, net=net, edge=edge, aligned=aligned, counter=counter,
                 switch=switch, same_score=matched, same_switch=same, any_change=changed, identical_change=matched & changed)
    # The learner reproduces one of the two visible options in each presentation.
    # On conflicts the options are distinct by correctness.
    by_match = np.zeros_like(d)
    for j in (0, 1, 2):
        total = np.zeros_like(d)
        for delta, data in ((s, first), (-t, last)):
            hits = data[:, idx, :, 1:3].sum(3)
            assert np.isin(hits, (0, 1)).all()
            total += .5*delta*(hits.sum(2) == j)
        stats["matches_"+str(j)] = total
        by_match += total
    assert np.array_equal(by_match, d)
    counts = np.array([[(a0 == i) & (b0 == j) for i, j in itertools.product((-1, 0, 1), repeat=2)]
                       for a0, b0 in zip(s, t)]).sum(2).reshape(k, 3, 3)
    assert np.all(counts.sum(axis=(1, 2)) == len(idx))
    perms = []
    for order in itertools.permutations(range(k)):
        v = t[list(order)]
        yes, no = corner(s, v)
        assert np.isclose(((s-v)/2).mean(), d.mean())
        perms.append(dict(last=list(order), positive=float(100*yes.mean()), negative=float(100*no.mean()),
                          net=float(100*(yes.mean()-no.mean()))))
    details = dict(n=len(idx), cells=counts.tolist(), estimates=effect(stats, groups[idx], rep, True),
                   permutations=perms)
    if subjects is not None:
        reduced = {m: stats[m] for m in ("D", "net", "switch", "aligned", "edge")}
        details["subjects"] = effect(reduced, subjects[idx], rep, True)
    if whole:
        delta = first[:, :, :, 0]-last[:, :, :, 0]
        details["full"] = effect(dict(olmo_first=delta[:, :, 0], qwen_first=delta[:, :, 1],
                                     average=delta.mean(2), same_average=delta.sum(2) == 0,
                                     reversed=((delta.sum(2) == 0) & np.any(delta != 0, axis=2))), groups, rep)
    return details


def load_series(study, card):
    mc = study in (1224, 1225)
    if mc:
        from report1224 import expand
    grid = defaultdict(dict)
    for job, row in card["runs"].items():
        assert row["job"] == job != row["verifier"]
        model, order, *tail = row["args"]
        role = tail[-1]
        if role not in ("first", "last"):
            continue
        if mc:
            assert list(row["views"]) == list(ORDERS)
            family = tail[0]
        else:
            assert tuple(card["views"]) == ORDERS
            family = "sql" if study == 1219 else "math"
        assert family in ("sql", "math")
        for env, frame in row["outcomes"].items():
            if mc:
                array = expand(frame, (card["panels"][env]["n"], 2))[:, :, :3]
            else:
                array = np.array(frame)
                if study == 1220 and env in SPLIT:
                    array[:, :, 0] = array[:, :, 9]
                array = array[:, :, :3]
            group = grid[env, model, family, role]
            assert row["seed"] not in group
            group[row["seed"]] = array
    assert grid
    return grid


def analyze(study, card, rep=10000):
    assert study in (1219, 1220, 1224, 1225)
    mc = study in (1224, 1225)
    grid = load_series(study, card)
    result = {}
    for env, model, family in sorted({k[:3] for k in grid}):
        arms = [grid[env, model, family, role] for role in ("first", "last")]
        seeds = sorted(arms[0])
        assert seeds and seeds == sorted(arms[1])
        first, last = (np.stack([arm[s] for s in seeds]) for arm in arms)
        panel = card["panels"][env]
        sign, indices, g = sign_pair(panel, env)
        full = mc or (env in SQL) == (study == 1219)
        subjects = np.array(panel["subject"]) if env == "pro" else None
        data = compare(first, last, sign, indices, g, rep=rep, whole=full, subjects=subjects)
        key = "/".join((env, model, family))
        base = card["results"][key if mc else env+"/"+model]
        if mc:
            primary = base["estimates"]["conflict"]["stats"]["D"]
            assert data["n"] == base["estimates"]["conflict"]["n"]
        else:
            primary = base["effect"]["conflict"]["D"]
            assert data["n"] == base["conflicts"]
        for field in ("mean", "by_seed"):
            np.testing.assert_allclose(data["estimates"]["D"][field], primary[field], rtol=0, atol=1e-9)
        result[key] = dict(seeds=seeds, **data)
        e = data["estimates"]
        print(key, data["n"], [round(e[k]["mean"], 3)
              for k in ("D", "positive", "negative", "net", "edge", "matches_0", "matches_1", "matches_2")],
              e["fraction"]["numerator"], e["fraction"]["denominator"], flush=True)
    return result


def test():
    # Exhaust every binary pair of outcomes under both policies and both proposal directions.
    rows = np.asarray(list(itertools.product((0, 1), repeat=4))*2)
    sign = np.array([1]*16+[-1]*16)
    n = len(rows)
    g = np.arange(n)//2
    def make(y):
        x = np.zeros((1, n, 2, 3))
        x[0, :, :, 0] = y
        return x
    first, last = make(rows[:, :2]), make(rows[:, 2:])
    def run(a, b):
        return compare(a, b, sign, np.arange(n), g, 1000)
    desc = run(first, last)
    assert desc["cells"] == [[[2, 4, 2], [4, 8, 4], [2, 4, 2]]]
    x = desc["estimates"]
    assert x["positive"]["mean"] == x["negative"]["mean"] == 6.25
    assert x["fraction"]["mean"] == 50 and x["D"]["mean"] == 0
    p = make(np.stack([sign == 1, sign == -1], axis=1))
    q = make(1-p[0, :, :, 0])
    for a, b, pct in [(p, q, 100), (q, p, -100)]:
        d = run(a, b)
        assert d["estimates"]["D"]["mean"] == d["estimates"]["net"]["mean"] == pct
        assert d["full"]["average"]["mean"] == 0 and d["full"]["reversed"]["mean"] == 100
        assert d["estimates"]["matches_0"]["mean"] == pct
    d = run(first*0, last*0)
    assert d["estimates"]["fraction"]["defined"] == 0 and d["estimates"]["fraction"]["mean"] is None
    d = run(np.concatenate([p, q, p]), np.concatenate([q, p, q]))
    assert len(d["permutations"]) == 6
    assert max(c["positive"] for c in d["permutations"]) > min(c["positive"] for c in d["permutations"])
    print("Verified all outcome pairs, both directions, zero denominators and seed re-pairing.")


def report(study, name):
    path = ROOT/"results/program"/str(study)/(name+".json")
    data = analyze(study, load(path))
    files = [PLAN, Path(__file__), path, ROOT/"src/bxproof.py"]
    if study in (1224, 1225):
        files.append(ROOT/"src/report1224.py")
    freeze(OUT/(str(study)+"_"+name+".json"), dict(dataset=study, version=name, levels=[-1, 0, 1],
           ordered=["first", "last"], results=data, sources={str(p.relative_to(ROOT)): sha(p) for p in files}))


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "test":
        test()
    else:
        report(int(sys.argv[1]), sys.argv[2])
