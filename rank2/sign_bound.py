"""Exploratory fixed-priority admission diagnostic on seven existing panels.

All probabilities and gains here are in [0,1] units (signed for gains).
The sharp loss is conditional on *every* menu through k passing g >= 0.
It is over free real grades, holding weights, rankings and menus fixed.
Actual gains can violate that condition. The exported certificate also
supplies an unconditional lower bound using the actual weighted tests.

Run via rank2/cpu.sh python3 -B -m rank2.sign_bound [--k 4].
Verify an exported report without a solver or archive via --verify PATH.
"""

from __future__ import annotations

from collections import Counter
from fractions import Fraction
from itertools import combinations
import argparse
import hashlib
import json
from math import comb, lcm
import os
from pathlib import Path


GRID = 10**11
EPS_DEN = 10**10            # exact comparison with the established 1e-10
GAP_DEN = 10**7             # maximum absolute interval length
SIDES = ("select", "assess")


def _check(ok, message="invalid certificate"):
    if not ok:
        raise ValueError(message)


def _bits(mask):
    return [j for j in range(mask.bit_length()) if mask >> j & 1]


def _menus(vertices, k):
    return [sum(1 << j for j in s) for r in range(1, min(k, len(vertices)) + 1)
            for s in combinations(vertices, r)]


def _projection(support):
    """Class [w,M,p] has full winner w, all active mask M and mass p/Q."""
    q = support["denominator"]
    _check(type(q) is int and q > 0)
    rows = support["classes"]
    _check(all(type(v) is int for row in rows for v in row))
    _check(rows == sorted(rows) and len({(j, m) for j, m, p in rows}) == len(rows))
    _check(all(0 <= j < 16 and 0 < m < 65536 and (1 << j) & m and p > 0
               for j, m, p in rows) and sum(p for j, m, p in rows) <= q)
    w = Counter()
    for j, m, p in rows:
        w[j] += p
    H = sum(1 << j for j in w)
    h, edges = Counter(), set()
    adj = {j: {j} for j in w}
    for j, m, p in rows:
        h[m & H] += p
        for a in _bits(m & H & ~(1 << j)):
            edges.add(tuple(sorted((j, a))))
            adj[j].add(a)
            adj[a].add(j)
    components, seen = [], set()
    for j in sorted(w):
        if j in seen:
            continue
        todo, connected = [j], set()
        while todo:
            i = todo.pop()
            if i not in connected:
                connected.add(i)
                todo.extend(adj[i] - connected)
        components.append(sorted(connected))
        seen.update(connected)
    graph = dict(vertices=sorted(w), size=len(w), edges=len(edges), components=components,
                 count=len(components), largest=max(map(len, components), default=0))
    return q, dict(sorted(h.items())), dict(sorted(w.items())), graph


def _constraints(h, w, k):
    """Mixed-component tests add component tests and are therefore redundant."""
    # Enumerating all tests here is an independent check of that reduction.
    for s in _menus(list(w), k):
        yield s, [m for m in h if m & s], _bits(s)


def _verify(support, k, witness):
    """Integer arithmetic only. A feasible change and nonnegative test prices.

    u[M] is the incumbent deficit (1 - b) on projected mask M.
    v[j] is the winning system deficit (1 - y_j) when j wins in full.
    All other challengers can take grade 1. Hence test gain is the
    touched u mass minus the covered v mass. The scaled loss is v - u.
    """
    q, h, w, graph = _projection(support)
    _check(type(k) is int and 1 <= k <= 16)
    u, v, a = (witness[key] for key in ("u", "v", "a"))
    _check(len(u) == len(h) and len(v) == len(w))
    _check(all(type(t) is int and 0 <= t <= GRID for t in u + v))
    _check(all(type(t) is int for pair in a for t in pair))
    cost = dict(a)
    H = sum(1 << j for j in w)
    _check(len(cost) == len(a) and all(0 < s <= H and s & H == s and s.bit_count() <= k
                                      and p > 0 for s, p in a))
    U = {m: p*t for (m, p), t in zip(h.items(), u)}
    V = {j: p*t for (j, p), t in zip(w.items(), v)}
    for _, masks, vertices in _constraints(h, w, k):
        _check(sum(U[m] for m in masks) >= sum(V[j] for j in vertices),
               "a weak sign constraint failed")
    lo = sum(V.values()) - sum(U.values())
    # max(1,h_i)-min(1,d_i) = (h_i-1)+ + (1-d_i)+.
    hi = sum(p*max(0, sum(t for s, t in a if s & m)-GRID) for m, p in h.items())
    hi += sum(p*max(0, GRID-sum(t for s, t in a if (1 << j) & s)) for j, p in w.items())
    den = q * GRID
    _check(0 <= lo <= hi and (hi-lo)*GAP_DEN <= den, "certificate interval too wide")
    _check((lo == 0) == (hi == 0) == (graph["largest"] <= k),
           "diagnostic threshold does not match interval")
    # Uniform tests of width min(k, |C|) within each component give this
    # independent score-only upper bound.
    crude = sum((Fraction(sum(w[j] for j in c)*max(0, len(c)-k), q*len(c))
                 for c in graph["components"]), Fraction())
    _check(Fraction(lo, den) <= crude)
    return dict(numerators=[lo, hi], denominator=den, interval=[lo/den, hi/den],
                component_upper=float(crude))


def verify_bound(support, k, bound):
    actual = _verify(support, k, bound["witness"])
    _check(all(bound[key] == x for key, x in actual.items()), "bound mismatch")
    return actual


def solve(support, k):
    """Solve a compressed primal and export exact rational feasibility witnesses."""
    q, h, w, graph = _projection(support)
    u = dict.fromkeys(h, 0)
    v = dict.fromkeys(w, 0)
    a = {}
    for comp in graph["components"]:
        mask = sum(1 << j for j in comp)
        if len(comp) <= k:
            a[mask] = GRID
            continue
        import numpy as np
        from scipy.optimize import linprog
        from scipy.sparse import csc_matrix

        masks = [m for m in h if m & mask]
        _check(all(m & mask == m for m in masks))
        tests = _menus(comp, k)
        # Scale mass variables so even the smallest upper bound is >= 1.
        # The KKT multipliers for the sign constraints are then test prices.
        S = np.asarray(tests, dtype=np.int64)[:, None]
        A = csc_matrix(np.concatenate([
            -((S & masks) != 0).astype(np.int8),
            ((S & (1 << np.array(comp))) != 0).astype(np.int8)], axis=1))
        masses = [h[m] for m in masks] + [w[j] for j in comp]
        least = min(masses)
        caps = np.array([p/least for p in masses])
        objective = np.r_[np.ones(len(masks)), -np.ones(len(comp))]
        ans = linprog(objective, A_ub=A, b_ub=np.zeros(len(tests)),
                      bounds=np.column_stack((np.zeros(len(caps)), caps)), method="highs-ds",
                      options={"primal_feasibility_tolerance": 1.e-9,
                               "dual_feasibility_tolerance": 1.e-9})
        _check(ans.success, "sign LP failed")
        frac = np.clip(ans.x / caps, 0., 1.)
        for m, t in zip(masks, frac):
            u[m] = int(np.ceil(t*GRID))
        for j, t in zip(comp, frac[len(masks):]):
            v[j] = int(np.floor(t*GRID))
        for test, lam in zip(tests, ans.ineqlin.marginals):
            price = round(max(0., -float(lam))*GRID)
            if price:
                a[test] = price
        # Repair any primal tolerance violation by decreasing covered v mass
        # only. Each repair preserves all previously feasible inequalities.
        for test in tests:
            vertices = _bits(test)
            excess = sum(w[j]*v[j] for j in vertices) - sum(h[m]*u[m] for m in masks if m & test)
            for j in vertices:
                if excess <= 0:
                    break
                change = min(v[j], (excess + w[j]-1)//w[j])
                v[j] -= change
                excess -= change*w[j]
            _check(excess <= 0)
    witness = dict(u=list(u.values()), v=list(v.values()),
                   a=[[key, a[key]] for key in sorted(a)])
    return dict(witness=witness, **_verify(support, k, witness))


def _gain_table(x, y, groups):
    """Exact group-weighted actual gains for all nonempty menus in O(nm + m2^m).

    In each strict active order, the indicator that j wins is the difference
    between avoiding all earlier names and avoiding the prefix through j.
    A superset sum over their complements collects all requested menus.
    """
    import numpy as np

    x, y = np.asarray(x, dtype=float), np.asarray(y)
    n, t = x.shape
    m = t-4
    _check(len(groups) == n > 0 and y.shape == x.shape and 0 <= m <= 16)
    _check(np.isfinite(x).all() and np.isin(y, [0, 1]).all(), "requires binary archive grades")
    counts = Counter(groups)
    unit = lcm(*set(counts.values()))
    mass = [unit // counts[g] for g in groups]
    q = len(counts)*unit
    _check(sum(mass) == q)
    base = x[:, :4].argmax(1)
    active = x[:, 4:] > x[np.arange(n), base, None]
    order = np.argsort(-x[:, 4:], axis=1, kind="stable")
    rankings = []
    gain = [0]*(1 << m)
    for i, p in enumerate(mass):
        ranking = [int(j) for j in order[i] if active[i, j]]
        rankings.append(ranking)
        available = (1 << m)-1
        for j in ranking:
            change = p*(int(y[i, 4+j])-int(y[i, base[i]]))
            gain[available] += change
            available ^= 1 << j
            gain[available] -= change
    for j in range(m):
        bit = 1 << j
        for start in range(0, len(gain), 2*bit):
            for end in range(start, start+bit):
                gain[end] += gain[end+bit]
    _check(gain[0] == 0 and max(map(abs, gain)) <= q)
    return dict(q=q, mass=mass, gain=gain, rankings=rankings, m=m,
                n=n, groups=len(counts), active=active)


def _admit(ids, gain, q, strict):
    accepted = [j for j in ids if (gain[1 << j]*EPS_DEN > q if strict
                                  else gain[1 << j]*EPS_DEN >= -q)]
    change = gain[sum(1 << j for j in accepted)]
    return dict(admit=accepted, count=len(accepted), G=change/q, numerator=change)


def _support(table, keep):
    counts = Counter()
    changed = active_slots = overlap = 0
    for sequence, p in zip(table["rankings"], table["mass"]):
        rank = [j for j in sequence if keep & (1 << j)]
        if rank:
            counts[rank[0], sum(1 << j for j in rank)] += p
            changed += 1
            overlap += int(len(rank) > 1)
            active_slots += len(rank)
    return dict(denominator=table["q"], classes=[[j, m, p] for (j, m), p in sorted(counts.items())],
                changed=changed, overlap=overlap, joint_cost=2*changed,
                separate_cost=changed+active_slots)


def _profile(table, admit, max_k):
    ids = sorted(admit)
    keep = sum(1 << j for j in ids)
    q, gain = table["q"], table["gain"]
    _check(_bits(keep) == ids and keep < len(gain))
    support = _support(table, keep)
    _, _, w, graph = _projection(support)
    vals = [gain[1 << j] for j in ids]
    m = len(ids)
    rows, all_pass = {}, True
    for k in range(1, m+1):
        values = [gain[sum(1 << j for j in menu)] for menu in combinations(ids, k)]
        exact = sum(t < 0 for t in values)
        neg = sum(t*EPS_DEN < -q for t in values)
        pos = sum(t*EPS_DEN > q for t in values)
        all_pass = all_pass and exact == 0
        row = dict(menus=len(values), negative=neg, negative_exact=exact,
                   zero_exact=values.count(0), tied=len(values)-neg-pos,
                   positive=pos, nonnegative_through=all_pass,
                   minimum=min(values)/q, maximum=max(values)/q)
        if k <= max_k:
            bound = solve(support, k)
            # Also evaluate the dual inequality with the actual (possibly
            # failed) tests. This implication is unconditional.
            cost = bound["witness"]["a"]
            total = sum(price*gain[s] for s, price in cost)
            floor = total - bound["numerators"][1]
            _check(floor <= GRID*gain[keep], "observed gains violate the dual inequality")
            if all_pass:
                _check(total >= 0)
            row.update(bound=bound, observed_weighted_numerator=total,
                       observed_lower_G=floor/bound["denominator"])
        rows[str(k)] = row
    return dict(admit=ids, m=m, active_mass=sum(w.values())/q, support=support, graph=graph,
                zero_threshold=graph["largest"], G=gain[keep]/q, numerator=gain[keep],
                singleton_numerators=vals, singletons=[v/q for v in vals],
                weak=_admit(ids, gain, q, False), strict=_admit(ids, gain, q, True),
                widths=rows)


def diagnose(x, y, groups, max_k=3, screens=None):
    """The four leaders come first. Remaining columns follow historical priority.

    screens optionally maps historical policy names to fixed admit lists.
    Local weak and strict fields are retrospective on the current split.
    """
    _check(1 <= max_k <= 4)
    data = _gain_table(x, y, groups)
    all_ids = list(range(data["m"]))
    result = _profile(data, all_ids, max_k)
    extra = {}
    for name, admit in (screens or {}).items():
        extra[name] = _profile(data, admit, max_k)
    result.update(items=data["n"], groups=data["groups"], historical=extra)
    return result


def _check_profile(row, max_k):
    support = row["support"]
    q, _, w, graph = _projection(support)
    _check(row["graph"] == graph and row["zero_threshold"] == graph["largest"])
    _check(row["active_mass"] == sum(w.values())/q)
    ids = row["admit"]
    m = row["m"]
    _check(len(ids) == m and ids == sorted(set(ids)) and all(0 <= j < 16 for j in ids))
    keep = sum(1 << j for j in ids)
    _check(all(mask & keep == mask for j, mask, p in support["classes"]))
    _check(row["G"] == row["numerator"]/q and abs(row["numerator"]) <= sum(w.values()))
    single = row["singleton_numerators"]
    _check(len(single) == m and row["singletons"] == [v/q for v in single])
    _check(set(row["widths"]) == {str(k) for k in range(1, m+1)})
    all_pass = True
    for k in range(1, m+1):
        z = row["widths"][str(k)]
        _check(z["negative"]+z["positive"]+z["tied"] == z["menus"] == comb(m, k))
        _check(0 <= z["negative"] <= z["negative_exact"] <= z["menus"])
        all_pass = all_pass and z["negative_exact"] == 0
        _check(z["nonnegative_through"] == all_pass)
        if k == 1:
            _check(z["negative_exact"] == sum(t < 0 for t in single))
        if k == m:
            _check(z["minimum"] == z["maximum"] == row["G"])
        if k <= max_k:
            b = verify_bound(support, k, z["bound"])
            low = z["observed_weighted_numerator"] - b["numerators"][1]
            _check(z["observed_lower_G"] == low/b["denominator"] and low <= GRID*row["numerator"])
            if all_pass:
                _check(z["observed_weighted_numerator"] >= 0)
    for name, strict in (("weak", False), ("strict", True)):
        ref = row[name]
        admitted = [j for j, t in zip(ids, single) if (t*EPS_DEN > q if strict else t*EPS_DEN >= -q)]
        _check(ref["admit"] == admitted and len(admitted) == ref["count"]
               and ref["G"] == ref["numerator"]/q)


def verify_report(record):
    """Verify sharp-loss intervals from published classes, without private rows.

    Checks on observed numerical summaries here are internal consistency only.
    Replaying the archived gain table requires the original controlled inputs.
    """
    _check(record["grid"] == GRID and record["eps_denominator"] == EPS_DEN)
    _check(1 <= record["max_k"] <= 4 and record["gap_denominator"] == GAP_DEN)
    _check(set(record["panels"]) == set(record["primary"]+record["exposed"]))
    for case in record["panels"].values():
        for side in SIDES:
            row = case[side]
            _check(row["admit"] == list(range(16)))
            _check(set(row["historical"]) == {"Weak", "Strict"})
            _check(row["items"] > 0 and 0 < row["groups"] <= row["items"])
            _check_profile(row, record["max_k"])
            for name, subset in row["historical"].items():
                ref = case["select"][name.lower()]
                _check(subset["admit"] == ref["admit"])
                if side == "select":
                    _check(subset["G"] == ref["G"])
                _check_profile(subset, record["max_k"])
    return True


def _read(path):
    return json.loads(path.read_text())


def _files(c):
    paths = [Path(__file__), c.PLAN, c.COMMIT, c.SEAL, c.AUX, c.TARGET,
             *[c.DIR / (k+".json") for k in ("expansion_check", "expansion_assessment",
               "coalition_assessment", "identity_aux", "rbench_aux", "rbench_enroll", "rbench_bank")],
             *[c.ROOT / "rank2" / (k+".py") for k in ("coalition", "expansion", "expansion_check",
               "identity_aux", "identity_data", "identity_rbench", "identity_fit", "identity_verify",
               "rbench_score", "mt_eval")]]
    return {str(p.resolve().relative_to(c.ROOT)): c.sha(p) for p in paths}


def _verified(c):
    """Authenticate the existing seven actions. No refit or grade read on any other task."""
    from rank2 import identity_aux as aux, expansion as ex, expansion_check as check
    from rank2 import identity_rbench as rb
    from rank2.identity_fit import decision
    from rank2.rbench_bank import cohort

    _check(__debug__, "the archived reader requires enabled assertions")
    _check(check.validate() == check.read(check.OUT), "previous arithmetic checks failed")
    names = c.PRIMARY + c.EXPOSED
    assert names == check.ALL and c.sha(c.PLAN) == c.HASH
    proof = c.proof()
    assert c.sha(c.ROOT/".bench/rank2"/proof["job"]/"components.json") == proof["groups"]
    lock, expansion, identity = map(_read, (c.COMMIT, c.SEAL, c.AUX))
    assert lock["sealed"] is expansion["sealed"] is identity["sealed"] is True
    assert identity["meta"] == aux.metadata() and expansion["pins"] == ex.pins()
    assert lock["code"] == c.sha(Path(c.__file__)) and lock["plan"] == c.HASH
    assert lock["lock"] == c.sha(c.SEAL) and set(lock["forecast"]) == set(names)
    assert all(z["future"]["labels"] is None for z in identity["panels"].values())
    previous = _read(c.DIR/"identity_aux.json")["panels"]
    reference = _read(c.DIR/"coalition_assessment.json")
    assert reference["code"] == lock["code"] and reference["plan"] == c.HASH
    bank, screen = rb.enrollment()
    technical = _read(c.DIR/"rbench_aux.json")
    assert technical["tasks"] == names and set(technical["evidence"]) == set(names)
    assert technical["enrollment"] == c.sha(c.DIR/"rbench_enroll.json")
    assert technical["code"] == c.sha(Path(rb.__file__))
    systems = cohort()
    assert len(systems) == 20

    def load(name, assess):
        a, b = rb.data(name, bank, technical["evidence"], assess)
        assert a.systems == b.systems == bank["suites"][name]["common"] == systems
        assert a.judges == b.judges == rb.TAGS and (b.y is not None) == assess
        for side, table in zip(SIDES, (a, b)):
            enrolled = screen["panels"][name][side]
            assert len(table.ids) == enrolled["n"] and len(set(table.groups)) == enrolled["groups"]
        return aux.restrict(a, systems), aux.restrict(b, systems)

    # Reproduce the same selection, order, score digests and action hashes
    # as coalition.assess(), but never open either of its two unused tables.
    first, second = set(), set()
    for name in names:
        a, b = load(name, False)
        first.update(a.groups)
        second.update(b.groups)
        z = identity["panels"][a.name]
        c.compare(z, decision(a, b))
        c.compare(expansion["forecast"][name], ex.forecast(a, b, z))
        c.compare(lock["forecast"][name], c.prepare(a, b, z))
    assert not first & second
    cases = {}
    for name in names:
        a, b = load(name, True)
        z = identity["panels"][a.name]
        assert a.desc() == z["history"]
        assert b.desc() == previous[name]["diagnostic"]["assessment"]
        assert dict(b.desc(), labels=None) == z["future"]
        record = lock["forecast"][name]
        c.compare(record, c.prepare(a, b, z))
        assert record == reference["panels"][name]["screen"]
        cases[name] = (a, b, record, reference["panels"][name]["details"])
    return cases


def _case(c, pair, max_k):
    import numpy as np
    a, b, record, ref = pair
    seq, j = c.order(a), record["judge"]
    assert len(seq) == 20 and seq.tolist() == record["order"]
    plans = record["plans"]
    historical = {key: plans[key]["historical"]["admit"] for key in ("Weak", "Strict")}
    result = {}
    for side, d in zip(SIDES, (a, b)):
        menu = c.Menu(d, seq, j)
        row = diagnose(menu.x, menu.y, d.groups, max_k, historical)
        for key, profile in (("All", row), *row["historical"].items()):
            keep = np.isin(np.arange(menu.m), profile["admit"])
            plan = menu.plan(keep)
            assert plan == plans[key]["future"] if side == "assess" else all(
                v == plans[key]["historical"][k] for k, v in plan.items())
            old = plans[key]["historical"] if side == "select" else ref[key]
            assert all(v == old[k] for k, v in plan.items())
            assert all(plan[k] == profile["support"][k]
                       for k in ("changed", "overlap", "joint_cost", "separate_cost"))
            assert abs(old["joint"]-profile["G"]) < 1.e-10
            assert np.allclose(np.asarray(old["individual"])[keep], profile["singletons"],
                               rtol=0., atol=1.e-10)
            assert abs(menu.w @ (menu.labels(keep)-menu.start)-profile["G"]) < 1.e-10
            counts = Counter(d.groups)
            assert np.allclose(menu.w, [1/(len(counts)*counts[g]) for g in d.groups],
                               rtol=0., atol=1.e-14)
        result[side] = row
        print(d.task, side, "G", row["G"], "threshold", row["zero_threshold"],
              "loss", [v["bound"]["interval"] for v in row["widths"].values() if "bound" in v],
              flush=True)
    return result


def run(max_k):
    from rank2 import coalition as c
    _check(__debug__, "requires enabled assertions")
    inputs = _files(c)
    rows = {name: _case(c, pair, max_k) for name, pair in _verified(c).items()}
    _check(inputs == _files(c), "an input changed during verification")
    record = dict(job=os.environ["SLURM_JOB_ID"], inputs=inputs, primary=c.PRIMARY, exposed=c.EXPOSED,
                  grid=GRID, eps_denominator=EPS_DEN, gap_denominator=GAP_DEN, max_k=max_k,
                  scope="Exploratory. Sharp conditional loss over real grades with fixed priorities.",
                  units="G and losses in grade units. Multiply by 100 for percentage points.",
                  panels=rows)
    target = Path(os.environ["RANK_PRIVATE"])/"sign_bound.json"
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, allow_nan=False, separators=(",", ":"), sort_keys=True)+"\n")
    sealed = _read(tmp)
    _check(sealed == record and verify_report(sealed))
    tmp.replace(target)
    print("PASS", len(rows), "tasks", hashlib.sha256(target.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, choices=(1, 2, 3, 4), default=3)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if args.verify:
        verify_report(_read(args.verify))
        print("PASS sign intervals using anonymous classes")
    else:
        run(args.k)
