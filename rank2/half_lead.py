"""Private search and exact audit of the all-order GPQA lead at half credit.

Invocation: rank2/cpu.sh python3 -B -m rank2.half_lead
No downloads. The optimizer proposes finite choices. All logical conclusions
come from integer checks in check_upper and check_record.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import combinations, permutations
import json
from math import factorial
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import warnings

from rank2 import verify_gpqa as gp


ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT/".bench/oral/ppe"
PIN = "a0c8879782bd659976b98b2b1467b8902e2cd3ad2760f349d4d56f438e28ff96"
MODELS, N = 13, 512
LIMITING, LAST, NEXT = 3, 1, 12
GOAL = 267
VERSION = "gpqa-half-credit-v1"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def filehash(file):
    return sha256(Path(file).read_bytes()).hexdigest()


def payload(data):
    return (json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)+"\n").encode()


def save(path, data):
    with NamedTemporaryFile(dir=path.parent) as f:
        f.write(payload(data))
        f.flush()
        os.link(f.name, path)
    require(path.read_bytes() == payload(data), "record write")


def half_row(labels, pairs, scores):
    good, old, _, legal = gp.alternatives(labels, pairs)

    def credit(opponents):
        return tuple(sum(2*(z[a] > z[b]) + (z[a] == z[b])
                         for a, b in zip(good, opponents, strict=True))
                     for z in scores)
    return tuple(sorted(set(map(credit, legal)))), credit(old)


def source(store):
    require(filehash(gp.__file__) == PIN, "unexpected GPQA reader")
    panel, target = gp.public_panel(store)
    official = gp.tables(panel, target)
    require(len(official) == N and len(target) == MODELS, "unexpected coverage")
    # Independent read of legal alternatives, retaining joint credit vectors.
    pairs = [half_row(*row) for row in panel]
    rows = tuple(sorted(r for r, _ in pairs))
    original = list(map(sum, zip(*(o for _, o in pairs), strict=True)))
    require(all(len(v) == MODELS and all(type(x) is int and 0 <= x <= 10 for x in v)
                for r in rows for v in r), "credit domain")
    proof = dict(sources={name: d for name, (_, d) in gp.PINS.items()},
                 reader=PIN, rows=N, models=MODELS, raw_assignments=sum(map(len, official)),
                 unique_vectors=sum(map(len, rows)), support_sha256=sha256(payload(rows)).hexdigest(),
                 scores_at_release=original, denominator=N*10)
    return rows, proof


def gaps(v, leader):
    return tuple(v[leader]-x for x in v)


def face(rows, leader, last):
    endpoint = [max(v[leader]-v[last] for v in row) for row in rows]
    cells = [tuple(i for i, v in enumerate(row) if v[leader]-v[last] == z)
             for z, row in zip(endpoint, rows, strict=True)]
    return sum(endpoint), cells


def check_upper(rows, leader=LIMITING, last=LAST, next_last=NEXT):
    """Every maximizer of the directed endpoint has even penultimate gap."""
    k = len(rows[0][0])
    require(len({leader, last, next_last}) == 3 and
            {leader, last, next_last} <= set(range(k)), "invalid order")
    endpoint, cells = face(rows, leader, last)
    parity = 0
    for row, cell in zip(rows, cells, strict=True):
        z = {(row[i][next_last]-row[i][last]) % 2 for i in cell}
        require(len(z) == 1, "endpoint parity varies")
        parity ^= z.pop()
    require(parity == 0, "endpoint does not enforce an even gap")
    return dict(endpoint=endpoint, winner=leader, last=last, penultimate=next_last,
                maximizing_vectors=sum(map(len, cells)), parity=parity,
                upper=endpoint-(k-2)-1)


def axes(leader, k=MODELS):
    # At leader 3, the endpoint fixes the parity of both 1 and 12.
    return [j for j in range(k) if j not in (leader, LAST, NEXT)]


def bits(d, active):
    return sum((d[j] & 1) << i for i, j in enumerate(active))


def expand(span, choices):
    return {x ^ y for x in span for y in choices}


def options(rows, leader):
    """Use one representative per centered vector. Ordinals address full rows."""
    out = []
    for row in rows:
        lut = {}
        for index, v in enumerate(row):
            lut.setdefault(gaps(v, leader), index)
        out.append(lut)
    return out


def reserve(luts, active, anchor):
    """Disjoint parity-changing pairs on a directed maximum face.

    Return row -> (XOR pattern, eligible option lists). A multi-option
    fallback handles several parity coordinates only available on one row.
    """
    faces, changes = [], []
    frequencies = [0]*len(active)
    for i, lut in enumerate(luts):
        peak = max(d[anchor] for d in lut)
        ok = [d for d in lut if d[anchor] == peak]
        code = {d: bits(d, active) for d in ok}
        mask = 0
        pairs = {}
        for a, b in combinations(ok, 2):
            x = code[a] ^ code[b]
            if not x:
                continue
            mask |= x
            pairs.setdefault(x, []).append((a, b))
        for j in range(len(active)):
            frequencies[j] += (mask >> j) & 1
        for x, alternatives in pairs.items():
            damage = min(sum(abs(u-v) for u, v in zip(a, b, strict=True))
                         for a, b in alternatives)
            changes.append((x, damage, i, alternatives))
        faces.append(code)

    def rarity(item):
        x, damage, i, _ = item
        return (min(f for j, f in enumerate(frequencies) if x >> j & 1),
                damage, x.bit_count(), i, x)

    rank = 1 << len(active)
    selected, span = {}, {0}
    for x, _, i, alternatives in sorted(changes, key=rarity):
        if i in selected or x in span:
            continue
        selected[i] = (x, alternatives)
        span = expand(span, [0, x])
        if len(span) == rank:
            return selected
    # Full row palettes, pruning redundant rows and menu options.
    print("binary pivots incomplete", len(span), rank, frequencies, flush=True)
    candidate = {i: {code: d for d, code in table.items()} for i, table in enumerate(faces)
                 if len(set(table.values())) > 1}

    def reach():
        z = {0}
        for palette in candidate.values():
            z = expand(z, palette)
            if len(z) == rank:
                break
        return len(z)

    require(reach() == rank, "maximal endpoint lacks a complete parity basis")
    for i in list(candidate):
        p = candidate.pop(i)
        if reach() < rank:
            candidate[i] = p
    for i, p in candidate.items():
        for x in list(p):
            old = p.pop(x)
            if reach() < rank:
                p[x] = old
    return {i: (None, [tuple(p.values())]) for i, p in candidate.items()}


def columns(rows, leader, hard):
    """Each column is a fixed vector, one double switch or a parity palette."""
    luts = options(rows, leader)
    k = len(rows[0][0])
    eligible = axes(leader, k) if hard else []
    reserved = reserve(luts, eligible, LAST) if hard else {}
    columns = []
    for i, lut in enumerate(luts):
        if i in reserved:
            for palette in reserved[i][1]:
                axis = list(zip(*palette, strict=True))
                columns.append((i, tuple(lut[d] for d in palette), -1,
                                tuple(map(min, axis)), tuple(map(max, axis))))
            continue
        peak = max(d[LAST] for d in lut) if hard else None
        for d, index in lut.items():
            if hard and d[LAST] != peak:
                continue
            columns.append((i, (index,), -1, d, d))
            for j in range(k):
                if j == leader:
                    continue
                raised = d[:j]+(d[j]-2,)+d[j+1:]
                if raised in lut:
                    columns.append((i, (index,), lut[raised], d, raised))
    return columns


def seek(rows, leader, seconds, goal=GOAL):
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import csc_matrix, vstack

    hard = leader == LIMITING
    columns_ = columns(rows, leader, hard)
    n, size = len(rows), len(columns_)
    print("search", leader, "variables", size, flush=True)
    index = np.array([a[0] for a in columns_])
    group = csc_matrix((np.ones(size), (index, np.arange(size))), shape=(n, size))
    low, high = [np.delete(np.array([a[z] for a in columns_]), leader, axis=1).T for z in (3, 4)]
    width = low.shape[0]
    # Difference constraints are checked independently after integer rounding.
    # On the hard face every initial gap is >=279 regardless of the parity
    # choices. After all two-step moves, every gap is <=268. With arbitrary
    # parity we instead need initial gaps >=289 for the two-unit staircase.
    floor = goal+(width if hard else 2*(width-1))
    ceiling = goal+1
    a = vstack((group, csc_matrix(low), csc_matrix(high)), format="csc")
    rhs_lo = np.r_[np.ones(n), np.full(width, floor), np.full(width, -np.inf)]
    rhs_hi = np.r_[np.ones(n), np.full(width, np.inf), np.full(width, ceiling)]
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options detected")
        result = milp(np.zeros(size), integrality=1, bounds=Bounds(0, 1),
                      constraints=LinearConstraint(a, rhs_lo, rhs_hi),
                      options={"time_limit": float(seconds), "threads": 1, "parallel": False,
                               "presolve": True})
    if result.x is None:
        print("no witness", leader, result.status, result.message, flush=True)
        return leader, None
    y = np.rint(result.x).astype(int)
    require(np.all((y == 0) | (y == 1)) and np.all(a @ y >= rhs_lo) and
            np.all(a @ y <= rhs_hi), "bad MILP suggestion")
    chosen = [columns_[j] for j in np.flatnonzero(y)]
    require([v[0] for v in chosen] == list(range(n)), "row coverage")
    record = {"palette": [list(v[1]) for v in chosen], "double": [v[2] for v in chosen]}
    print("verified", leader, check_record(rows, leader, record, goal), flush=True)
    return leader, record


def table(rows, leader, record, hard):
    """Reconstruct all interval and parity claims from legal joint credits."""
    require(type(record) is dict and set(record) == {"palette", "double"}, "record")
    choices, switches = record["palette"], record["double"]
    require(type(choices) is list and type(switches) is list and
            len(rows) == len(choices) == len(switches), "record shape")
    k = len(rows[0][0])
    active = axes(leader, k) if hard else []
    lower, upper, supply = [0]*k, [0]*k, [[] for _ in range(k)]
    # Retain one backtrace for each possible parity pattern.
    paths = {0: ()}
    for i, (r, ids, alt) in enumerate(zip(rows, choices, switches, strict=True)):
        require(type(ids) is list and ids and all(type(j) is int and 0 <= j < len(r)
                for j in ids) and len(ids) == len(set(ids)), "palette ordinal")
        require(type(alt) is int and -1 <= alt < len(r), "double ordinal")
        ds = [gaps(r[j], leader) for j in ids]
        if alt >= 0:
            require(len(ids) == 1, "reused row")
            change = [u-v for u, v in zip(ds[0], gaps(r[alt], leader), strict=True)]
            require(change.count(0) == k-1 and change.count(2) == 1, "double switch")
            supply[change.index(2)].append(i)
        for j, col in enumerate(zip(*ds, strict=True)):
            lower[j] += min(col)
            upper[j] += max(col)
            if hard and j in (LAST, NEXT):
                require(len({a % 2 for a in col}) == 1, "fixed parity changed")
        if len(ids) > 1:
            require(hard, "unexpected parity palette")
            delta = [(j, bits(d, active) ^ bits(ds[0], active))
                     for j, d in zip(ids, ds, strict=True)]
            paths = {z ^ x: path+((i, j),) for z, path in paths.items() for j, x in delta}
    if hard:
        require(len(paths) == 1 << len(active), "incomplete parity coverage")
        require(all(lower[j] % 2 == 1 for j in (LAST, NEXT)), "bad endpoint parity")
    return lower, upper, supply, paths


def realize(rows, leader, record, order, goal=GOAL):
    """For an arbitrary order, reconstruct actual row choices and sum afresh."""
    hard = leader == LIMITING
    k = len(rows[0][0])
    require(sorted(order) == list(range(k)) and order[0] == leader, "invalid permutation")
    _, _, supply, paths = table(rows, leader, record, hard)
    chosen = [p[0] for p in record["palette"]]

    def current():
        totals = tuple(map(sum, zip(*(r[j] for r, j in zip(rows, chosen, strict=True)), strict=True)))
        return gaps(totals, leader)

    if hard:
        # In increasing order, place offset -1 first. At most two skips,
        # for the even offsets required by the fixed pair.
        start = goal+k-1
        target = [0]*k
        offset = -1
        for j in reversed(order[1:]):
            if j in (LAST, NEXT):
                offset += offset % 2
            target[j] = start-offset
            offset += 1
        active = axes(leader, k)
        for i, j in paths[bits(current(), active) ^ bits(target, active)]:
            chosen[i] = j
    d = current()
    for rank, j in enumerate(order[1:]):
        desired = target[j] if hard else goal+2*rank+(d[j]-goal) % 2
        require(d[j] >= desired and (d[j]-desired) % 2 == 0, "off grid")
        take = (d[j]-desired)//2
        require(take <= len(supply[j]), "insufficient switches")
        for i in supply[j][:take]:
            chosen[i] = record["double"][i]
    attained = current()
    require(attained[order[1]] >= goal and all(attained[a] < attained[b]
            for a, b in zip(order, order[1:])), "permutation replay failed")
    return attained


def check_record(rows, leader, record, goal=GOAL):
    hard = leader == LIMITING
    lo, hi, supply, paths = table(rows, leader, record, hard)
    k = len(lo)
    rest = [j for j in range(k) if j != leader]
    floor = goal+(k-1 if hard else 2*(k-2))
    amin = min(lo[j] for j in rest)
    bmax = max(hi[j]-2*len(supply[j]) for j in rest)
    require(amin >= floor and bmax <= goal+1, "insufficient range")
    for tail in (rest, rest[::-1]):
        realize(rows, leader, record, [leader]+tail, goal)
    if hard:
        realize(rows, leader, record, [leader]+axes(leader, k)+[NEXT, LAST], goal)
    return dict(leader=leader, parity_patterns=len(paths), double_moves=sum(map(len, supply)),
                palette_rows=sum(len(v) > 1 for v in record["palette"]),
                minimum_start=amin, maximum_end=bmax)


def verify(rows, witness):
    require(type(witness) is dict and set(witness) == {"version", "leaders"}
            and witness["version"] == VERSION and len(rows) == N, "certificate format")
    records = witness["leaders"]
    require(type(records) is list and len(records) == MODELS, "leader coverage")
    bound = check_upper(rows)
    require(bound["upper"] == GOAL and GOAL % 2 == 1, "upper bound")
    audited = [check_record(rows, j, record) for j, record in enumerate(records)]
    return dict(upper=bound, lower=GOAL, leaders=audited, orders=factorial(MODELS),
                lead_units=GOAL, lead_percentage_points=100*GOAL/(10*N))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, default=STORE)
    parser.add_argument("--seconds", type=int, default=90, help="per leader")
    parser.add_argument("--workers", type=int, default=min(4, int(os.getenv("SLURM_CPUS_PER_TASK", "1"))))
    parser.add_argument("--check", type=Path, help="audit an existing private witness without search")
    args = parser.parse_args()
    here = Path(os.environ["RANK_PRIVATE"])
    job = os.environ["SLURM_JOB_ID"]
    require(job.isdigit() and args.seconds > 0 and args.workers > 0, "bad run configuration")
    script = filehash(__file__)
    rows, pins = source(args.store)
    upper = check_upper(rows)
    print("support", pins, upper, flush=True)
    require(upper["upper"] == GOAL, "unexpected endpoint")
    provenance = {}
    if args.check:
        private = args.check
        witness = json.loads(private.read_bytes(), object_pairs_hook=gp.distinct)
    else:
        import scipy
        provenance = dict(scipy=scipy.__version__, workers=args.workers, seconds=args.seconds)
        records = [None]*MODELS
        order = [LIMITING]+[i for i in range(MODELS) if i != LIMITING]
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            jobs = [ex.submit(seek, rows, j, args.seconds) for j in order]
            for future in jobs:
                j, item = future.result()
                if item is not None:
                    save(here/f"half_lead.private.{j}.json", item)
                    records[j] = item
        missing = [j for j, v in enumerate(records) if v is None]
        require(not missing, "unresolved, no lower claim for leaders "+str(missing))
        witness = dict(version=VERSION, leaders=records)
        private = here/"half_lead.private.json"
        save(private, witness)
    check = verify(rows, witness)
    require(filehash(__file__) == script and filehash(gp.__file__) == PIN, "code changed")
    result = dict(job=job, version=VERSION, program=script, inputs=pins,
                  witness_sha256=filehash(private), optimizer=provenance,
                  verified=True, **check)
    save(here/"half_lead.json", result)
    print("PASS", GOAL, check["orders"], check["lead_percentage_points"], flush=True)


if __name__ == "__main__":
    main()
