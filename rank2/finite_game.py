"""Finite panel games for all pair-balanced quartets of 16 historical names.

Production: rank2/cpu.sh python3 -B -m rank2.finite_game run
Solver-free audit: python3 -B -m rank2.finite_game verify DIR/finite_game.json
Synthetic tests: python3 -B -m unittest rank2.test_finite_game
See finite_game.md for the estimands, exact arithmetic and scope of the bounds.
"""
import argparse
from collections import Counter
from fractions import Fraction as F
import gzip
from hashlib import sha256
from itertools import combinations
import json
from math import lcm
import os
from pathlib import Path

import numpy as np

from rank2 import game_audit as audit


ROOT = Path(__file__).resolve().parents[1]
PRIOR = "rank2/evidence/round_primary.json"
LABELS = "rank2/evidence/identity_assess.json"
LOCKS = "rank2/evidence/identity_verified.json"
EXPECTED = {
    PRIOR: "342fdd9f8daf1efa8d30bbf0fa6acd5ab5442a04037236169a4dbea40660cf17",
    LABELS: "4c90f021b08615f35f0df7768ee66316653f7adb16c7a79d4497f85c93954349",
    LOCKS: "78b2ff7a279cc0735fb465ab0f4dd6d5f37ed4b0564d5b918d900acdaab39106",
    "rank2/game_audit.py": "9a421de34ac6befd7dd6c3ea79236ecd6e7b7c2bf90d3445890e4c4c4f63be10",
    "rank2/identity_data.py": "d2f8ccdace516230205d921d1f86c3db5fd27b236f910420ea0a1b7d1b1e9722",
    "rank2/expansion.py": "dcd07e2b3fee732d961c62afd0d337a492679e6603b2c67572cba58a6a976cf7",
    "rank2/menu.py": "07a6bd2fbf0d7849696f5a30590a916b484f62c9c01f884905430f1ce615da7b",
}
T, K = 16, 4
MENU = np.asarray(list(combinations(range(T), K)), dtype=np.intp)
M = len(MENU)
PAIRS, FACES = audit.edges(T, K)
TICKS = 10**12  # ticks per percentage point
TOL = 2.e-9     # LP stopping tolerance on [0,1], never used by the verifier
TABLES = "finite_game.tables.json.gz"
SIDES = ("history", "assessment")


def _sha(b):
    return sha256(b).hexdigest()


def _bytes(x):
    return json.dumps(x, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()


def validate(table, J):
    assert __debug__ and J >= 1 and set(table) == {"scale", "values"}
    D, u = table["scale"], table["values"]
    assert type(D) is int and D > 0 and len(u) == M
    assert all(len(row) == J and all(type(v) is int and 0 <= v <= D for v in row)
               for row in u)


def menu_table(grades, scores, groups):
    """Exact dyadic grades with mathematical equal group then equal item weights.

    Inputs are in the frozen historical system order. Integers may exceed int64.
    Split into base-2**bits digits, each safely summable in int64 over all rows.
    """
    y = np.asarray(grades, dtype=np.float64)
    x = np.asarray(scores, dtype=np.float64)
    g = np.asarray(groups)
    n, t, J = x.shape
    assert n and t == T and J and y.shape == (n, t) and g.shape == (n,)
    assert np.isfinite(x).all() and np.isfinite(y).all() and 0 <= y.min() <= y.max() <= 1
    size = Counter(g.tolist())
    mult = lcm(*set(size.values()))
    values, dyadic = audit.integers(y.ravel())
    D = dyadic * mult * len(size)
    cells = [values[i*T+c] * (mult // size[group]) for i, group in enumerate(g.tolist())
             for c in range(T)]
    bits = 63 - n.bit_length()
    assert bits > 0 and n * ((1 << bits)-1) < 2**63
    digits = np.stack([np.array([(v >> h) & ((1 << bits)-1) for v in cells],
                                dtype=np.int64).reshape(n, T)
                       for h in range(0, D.bit_length(), bits)])
    total = np.zeros((len(digits), M, J), dtype=np.int64)
    for first in range(0, n, 160):
        sl = slice(first, first + 160)
        idx = np.arange(len(y[sl]))[:, None]
        for j in range(J):
            # Stable score ties choose the earliest historical position.
            order = np.argsort(-x[sl, :, j], axis=1, kind="stable")
            rank = np.argsort(order, axis=1).astype(np.uint8)
            top = rank[:, MENU[:, 0]]
            for c in MENU.T[1:]:
                np.minimum(top, rank[:, c], out=top)
            winners = order[idx, top]
            for d, chunk in enumerate(digits[:, sl]):
                total[d, :, j] += chunk[idx, winners].sum(axis=0)
    u = np.zeros((M, J), dtype=object)
    for chunk in total[::-1]:
        u = (u << bits) + chunk
    table = dict(scale=D, values=u.tolist())
    validate(table, J)
    return table


def _floating(table):
    D = table["scale"]
    return np.asarray([[v / D for v in row] for row in table["values"]])


# Numerical proposals only. No LP residual enters a reported bound.
def _program(c, **kwargs):
    from scipy.optimize import linprog
    for method, tol in [("highs-ds", 1.e-9), ("highs-ipm", 1.e-9), ("highs-ds", 1.e-7)]:
        res = linprog(c, method=method, options=dict(primal_feasibility_tolerance=tol,
                      dual_feasibility_tolerance=tol), **kwargs)
        if res.success:
            return res
    raise RuntimeError(res.message)


def _norm(p):
    assert np.isfinite(p).all()
    x = np.maximum(p, 0.)
    assert x.sum() > 0
    return x/x.sum()


def _master(differences):
    """Rows equal recommended minus each fixed judge, one per adversarial state."""
    n, J = differences.shape
    result = _program(np.r_[np.zeros(J), 1.],
                      A_ub=np.column_stack([100*differences, -np.ones(n)]), b_ub=np.zeros(n),
                      A_eq=np.r_[np.ones(J), 0.][None], b_eq=[1.],
                      bounds=[(0, None)]*J+[(None, None)])
    pi, rho = _norm(result.x[:-1]), _norm(-result.ineqlin.marginals)
    return pi, rho, float((rho @ differences).min())


def _responses(U, pi):
    from scipy.sparse import csc_matrix
    A = csc_matrix((np.ones((M, 6)).ravel(), np.asarray(FACES).ravel(),
                    np.arange(0, 6*M+1, 6)), shape=(120, M))
    target = np.full(120, .05)
    baseline = U @ pi
    for j, uj in enumerate(U.T):
        cost = uj - baseline
        if np.ptp(cost) == 0:
            w, dual = np.full(M, 1/M), np.zeros(120)
        else:
            r = _program(-100*cost, A_eq=A, b_eq=target)
            w, dual = _norm(r.x), -r.eqlin.marginals/100
        upper = float(target @ dual + np.max(cost-A.T @ dual))
        yield j, w, dual.tolist(), upper


def _record(j, w, mass):
    ids = np.flatnonzero(w)
    support = "uniform" if np.ptp(w) == 0 else [[int(i), float(w[i])] for i in ids]
    return dict(j=int(j), w=support, support=len(ids), mass=float(mass))


def propose(table, limit=40, fixed=None):
    """Row generation on the exact table converted to float for optimization."""
    U = _floating(table)
    assert limit > 0
    if fixed is not None:
        response = list(_responses(U, np.asarray(fixed)))
        j, w, _, _ = max(response, key=lambda r: r[3])
        return dict(rows=[_record(j, w, 1.)], dual=[d for _, _, d, _ in response])
    # A schedule gives one row with the best informed comparator on that schedule.
    states = []
    matrix = []

    def add(w):
        u = w @ U
        j = int(np.argmax(u))
        matrix.append(u[j]-u)
        states.append((j, w))

    add(np.full(M, 1/M))
    best = None
    for it in range(limit):
        pi, rho, lower = _master(np.asarray(matrix))
        response = list(_responses(U, pi))
        upper = max(v for j, w, dual, v in response)
        if best is None or upper-lower < best[0]:
            best = upper-lower, dict(pi=pi.tolist(), dual=[d for _, _, d, _ in response],
                                     rows=[_record(*states[i], rho[i]) for i in np.flatnonzero(rho)])
        if upper-lower <= TOL:
            break
        for j, w, _, value in response:
            if value > lower + TOL/2:
                add(w)
    return dict(**best[1], iterations=it+1)


# The rest of the mathematical audit uses integer and rational arithmetic only.
def _probabilities(p):
    assert p and all(type(v) in (int, float) and v >= 0 for v in p)
    w, _ = audit.probabilities(p)
    return [F(x, sum(w)) for x in w]


def _value(table, weights):
    """Exact menu average by judge. Weights are nonnegative Python integers."""
    assert len(weights) == M and min(weights) >= 0 and sum(weights)
    denominator = table["scale"] * sum(weights)
    return [F(sum(w*v for w, v in zip(weights, col)), denominator)
            for col in zip(*table["values"])]


def states(table, rows):
    """Read and repair pair-balanced laws. Also used for the transfer check."""
    J = len(table["values"][0])
    weights = _probabilities([r["mass"] for r in rows])
    result = []
    for r, w in zip(rows, weights):
        assert type(r["j"]) is int and 0 <= r["j"] < J
        if r["w"] != "uniform":
            assert all(type(i) is int and type(v) in (int, float) for i, v in r["w"])
        law, _ = audit.sparse(r, M)
        law = audit.repair(T, K, PAIRS, FACES, law)
        assert not any(audit.residual(law, FACES, 120)) and min(law) >= 0 and sum(law)
        result.append((w, r["j"], _value(table, law)))
    return result


def _dot(p, u):
    assert len(p) == len(u)
    return sum(a*b for a, b in zip(p, u))


def _advantage(q):
    """Signed recommendation advantage and the same laws with oracle relabeling."""
    assert sum(w for w, _, _ in q) == 1 and all(w >= 0 for w, _, _ in q)
    fixed = max(sum(w*u[j] for w, _, u in q) for j in range(len(q[0][2])))
    signed = sum(w*u[j] for w, j, u in q) - fixed
    oracle = sum(w*max(u) for w, _, u in q) - fixed
    assert oracle >= max(0, signed)
    return signed, oracle


def upper(table, pi, dual):
    """Signed maximum residual is safe since every feasible law has unit mass."""
    D, u = table["scale"], table["values"]
    assert len(pi) == len(dual) == len(u[0])
    p, _ = audit.probabilities(pi)
    P = sum(p)
    mixed = [_dot(p, row) for row in u]
    obj = []
    for j, raw in enumerate(dual):
        y, B = audit.integers(raw)
        assert len(y) == 120
        residual = max(B*(P*row[j]-v) - P*D*sum(y[i] for i in f)
                       for f, row, v in zip(FACES, u, mixed))
        obj.append(F(sum(y), 20*B) + F(residual, P*D*B))
    return max(obj)


def certify(table, witness, fixed=None):
    """Verify a minimax game or the worst regret of a prespecified mixture."""
    if not __debug__:
        raise RuntimeError("verification requires enabled assertions")
    pi = fixed if fixed is not None else witness["pi"]
    validate(table, len(pi))
    p = _probabilities(pi)
    q = states(table, witness["rows"])
    lo = (_advantage(q)[1] if fixed is None else max(max(u)-_dot(p, u) for _, _, u in q))
    hi = min(F(1), upper(table, pi, witness["dual"]))
    assert 0 <= lo <= hi
    return lo, hi


def _bank(table, layouts):
    """Exact means for the historical finite bank of 20-line designs."""
    u, D = table["values"], table["scale"]
    values = []
    for key in sorted(layouts):
        ids = layouts[key]
        assert len(ids) == len(set(ids)) == 20 and all(type(i) is int and 0 <= i < M for i in ids)
        assert sorted(i for q in ids for i in FACES[q]) == list(range(120))
        assert all(sorted(MENU[ids[i:i+4]].ravel()) == list(range(T)) for i in range(0, 20, 4))
        values.append([F(sum(col), 20*D) for col in zip(*(u[i] for i in ids))])
    return values


def _restricted(bank, witness=None):
    """Tight game for this finite bank and lower bound for all resolvable designs."""
    if witness is None:
        matrix = np.asarray([[float(max(u)-v) for v in u] for u in bank])
        p, w, _ = _master(matrix)
        witness = dict(pi=p.tolist(), mass=w.tolist())
    pi, w = _probabilities(witness["pi"]), _probabilities(witness["mass"])
    assert len(bank) == len(w)
    hi = max(max(u)-_dot(pi, u) for u in bank)
    lo = _advantage([(a, 0, u) for a, u in zip(w, bank)])[1]
    assert 0 <= lo <= hi <= 1
    return (lo, hi), witness


def points(lo, hi=None):
    """Round outwards to integer ticks, then outwards to binary64 points."""
    if hi is None:
        hi = lo
    assert lo <= hi
    a = lo*(100*TICKS)//1
    b = -((-hi)*(100*TICKS)//1)
    return dict(ticks=[a, b], lower=audit.outward(F(a, TICKS), False),
                upper=audit.outward(F(b, TICKS), True),
                width=audit.outward(F(b-a, TICKS), True))


def _costs(pair, lo, hi):
    signed, oracle = pair
    assert lo <= hi and oracle <= hi
    return dict(signed=points(signed), oracle=points(oracle), recommendation=points(oracle-signed),
                design=points(max(0, lo-oracle), hi-oracle))


def analyze(tables, historical, witness=None, limit=40):
    """Solve or audit a panel. Providing witness never calls a numerical optimizer."""
    layouts = historical["schedule"]
    banks = {s: _bank(tables[s], layouts) for s in SIDES}
    if witness is None:
        witness = {s: propose(tables[s], limit) for s in SIDES}
        witness["stress"] = propose(tables["assessment"], fixed=witness["history"]["pi"])
        witness["restricted"] = {s: _restricted(banks[s])[1] for s in SIDES}

    # Each split is a separate game. Also retain the actual historically matched
    # pair with its original recommendations, for an interpretable decomposition.
    match = historical["match"]
    cols = [sorted(layouts).index(k) for k in match["names"]]
    assert len(cols) == len(match["judges"]) == 2
    matched = _advantage([(F(1, 2), j, banks["assessment"][i])
                          for j, i in zip(match["judges"], cols)])
    transfer = _advantage(states(tables["assessment"], witness["history"]["rows"]))
    fixed = certify(tables["assessment"], witness["stress"], fixed=witness["history"]["pi"])
    metrics = {}
    for s in SIDES:
        lower, upper0 = certify(tables[s], witness[s])
        (lb, ub), _ = _restricted(banks[s], witness["restricted"][s])
        lower = max(lower, lb)
        if s == "assessment":
            lb = max(lb, matched[1])
            lower = max(lower, lb, transfer[1])
            upper0 = min(upper0, fixed[1])
            assert lower <= fixed[1]
            metrics["stress"] = points(max(fixed[0], lower), fixed[1])
            metrics["mixture_cost"] = points(max(0, fixed[0]-upper0), fixed[1]-lower)
            for role, pair in (("transfer", transfer), ("match", matched)):
                metrics.update({role+"_"+k: v for k, v in _costs(pair, lower, upper0).items()})
        metrics[s] = points(lower, upper0)
        metrics[s+"_bank"] = points(lb, min(ub, upper0))
    return dict(tables={s: _sha(_bytes(tables[s])) for s in SIDES},
                metrics=metrics, witness=witness)


def summarize(results, weights):
    """Panel-specific games with the preexisting descriptive source weights."""
    keys = list(weights)
    assert min(weights.values()) > 0
    w = [F(weights[k])/sum(weights.values()) for k in keys]
    assert sum(w) == 1
    rows = {}
    for name in results[keys[0]]["metrics"]:
        endpoints = [results[k]["metrics"][name]["ticks"] for k in keys]
        lo, hi = zip(*endpoints)
        bounds = points(_dot(w, lo)/(100*TICKS), _dot(w, hi)/(100*TICKS))
        rows[name] = dict(**bounds, positive=sum(x > 0 for x in lo),
                          negative=sum(x < 0 for x in hi),
                          zero=sum(x == y == 0 for x, y in endpoints),
                          max_width=max(y-x for x, y in endpoints)/TICKS,
                          max_upper=max(hi)/TICKS)
    return dict(n=len(keys), weights={k: str(a) for k, a in zip(keys, w)}, metrics=rows)


def _public():
    """Promoted aggregate checks. Does not touch the archive or any private rows."""
    if not __debug__:
        raise RuntimeError("verification requires enabled assertions")
    pins = dict(EXPECTED)
    prior = json.loads((ROOT / PRIOR).read_bytes())
    for key, val in prior["pins"].items():
        assert pins.setdefault(key, val) == val
    pins["rank2/finite_game.py"] = _sha(Path(__file__).read_bytes())
    for name, digest in pins.items():
        assert _sha((ROOT / name).read_bytes()) == digest, name
    observed = json.loads((ROOT / LABELS).read_bytes())
    locked = json.loads((ROOT / LOCKS).read_bytes())
    assert observed["proof"] == EXPECTED[LOCKS]
    assert len(prior["panels"]) == 30
    assert prior["panels"].keys() == observed["panels"].keys() == locked["panels"].keys()
    return pins, prior, observed


def _tables(prior, observed):
    from rank2.expansion import order
    from rank2.identity_verify import proof
    from rank2.identity_data import read, SOURCES, LOCK
    proof()
    assert SOURCES == {"w26": 4, "mist": 24, "rbench": 2}
    for src in SOURCES:
        lock = json.loads(LOCK[src].read_bytes())["panels"]
        pairs = read(src, True)
        assert pairs.keys() == lock.keys()
        for key, (a, b) in pairs.items():
            item = prior["panels"][key]
            z = lock[key]
            assert a.desc() == z["history"] and dict(b.desc(), labels=None) == z["future"]
            assert b.desc() == observed["panels"][key]["assessment"]
            assert a.systems == b.systems == z["systems"] and len(a.systems) == item["systems"]
            assert a.judges == b.judges == z["judges"] == item["judges"]
            assert a.task == b.task == item["task"] and len(set(b.groups)) == item["groups"]
            seq = order(a)[:T]
            assert seq.tolist() == item["history"]["sequence"]
            tables = {}
            for s, panel in zip(SIDES, (a, b)):
                _, inv, n = np.unique(panel.groups, return_inverse=True, return_counts=True)
                assert np.allclose(panel.w, 1/(len(n)*n[inv.reshape(-1)]), rtol=1.e-12, atol=0)
                tables[s] = menu_table(panel.y[:, seq], panel.scores[:, seq], panel.groups)
            yield key, tables


def _align(item, tables):
    """Check the previous float32 results for alignment, never for certification."""
    h = item["history"]
    for s in SIDES:
        validate(tables[s], len(item["judges"]))
    va, vb = (_floating(tables[s]) for s in SIDES)
    for name, ids in h["schedule"].items():
        assert np.allclose(va[ids].mean(0), h["history"][name], rtol=0, atol=1.e-7)
    for key, name in zip(("a", "b"), h["match"]["names"]):
        assert np.allclose(vb[h["schedule"][name]].mean(0), np.asarray(
            item["details"][key]["payoffs"])/100, rtol=0, atol=1.e-7)
    assert abs(vb[:, h["field"]["P"]].mean()*100 - item["statistics"]["uniform"]["estimate"]) < 1.e-5


def _summaries(records, prior):
    # match identity_assess.strata exactly, using integer multiples of 1/420
    bulk = dict(w26=35, oeg=7, xlsum=5, livecodebench=70, mmlupro=70)
    strata = dict(main=list(bulk), mist=["oeg", "xlsum"], rbench=["livecodebench", "mmlupro"])
    strata.update({k: [k] for k in bulk})
    assert strata.keys() == prior["summary"].keys()
    assert records.keys() == prior["panels"].keys()
    weights = {k: {name: bulk[row["task"]] for name, row in prior["panels"].items()
                   if row["task"] in tasks} for k, tasks in strata.items()}
    assert len(weights["main"]) == 30 and sum(weights["main"].values()) == 420
    return {k: summarize(records, w) for k, w in weights.items()}


def _show(key, obj):
    print(key, *(f"{s}={obj['metrics'][s]['lower']:.7f}..{obj['metrics'][s]['upper']:.7f}"
                 for s in ("history", "assessment", "assessment_bank", "transfer_signed",
                           "transfer_oracle", "stress")), flush=True)


def run(limit=40):
    import scipy
    pins, prior, observed = _public()
    directory = Path(os.environ["RANK_PRIVATE"])
    panels, pack = {}, {}
    for key, tables in _tables(prior, observed):
        assert key not in panels
        item = prior["panels"][key]
        _align(item, tables)
        panels[key] = analyze(tables, item["history"], limit=limit)
        _show(key, panels[key])
        pack[key] = tables
    summary = _summaries(panels, prior)
    raw = gzip.compress(_bytes(pack), compresslevel=5, mtime=0)
    result = dict(job=os.environ["SLURM_JOB_ID"], pins=pins, archive_free_pack=_sha(raw),
                  solver=dict(numpy=np.__version__, scipy=scipy.__version__, limit=limit, tol=TOL),
                  units="percentage points", ticks_per_point=TICKS, panels=panels, summary=summary)
    (directory/TABLES).write_bytes(raw)
    out = directory/"finite_game.json"
    out.write_bytes(_bytes(result)+b"\n")
    verify(out)
    for key in summary:
        _show(key, summary[key])


def verify(path, rebuild=False):
    """Replay from compressed aggregates, or regenerate from authenticated inputs."""
    pins, prior, observed = _public()
    path = Path(path)
    report = json.loads(path.read_bytes())
    assert report["pins"] == pins and report["ticks_per_point"] == TICKS
    if rebuild:
        entries = _tables(prior, observed)
    else:
        raw = (path.parent/TABLES).read_bytes()
        assert _sha(raw) == report["archive_free_pack"]
        entries = json.loads(gzip.decompress(raw)).items()
    results = {}
    for key, tables in entries:
        item = prior["panels"][key]
        _align(item, tables)
        ref = report["panels"][key]
        results[key] = analyze(tables, item["history"], witness=ref["witness"])
        assert results[key] == ref, key
    assert report["panels"].keys() == results.keys()
    assert _summaries(results, prior) == report["summary"]
    print("PASS exact finite-game certificates", len(results), "panels", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="action", required=True)
    cmd.add_parser("run").add_argument("--limit", type=int, default=40)
    check = cmd.add_parser("verify")
    check.add_argument("report", type=Path)
    check.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    if args.action == "run":
        run(args.limit)
    else:
        verify(args.report, args.rebuild)
