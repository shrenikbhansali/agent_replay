"""Exact GPQA row replacement cost for one complete reversal.

The positive integer dual of reverse_cost defines an integral residual budget.
Use a four-part meet-in-the-middle exhaustion, with no LP or MIP calls.
See reverse_tight.md for the completeness argument.
"""
from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parents[1]
REPORT = "rank2/evidence/reverse_cost.json"
PINS = {
    REPORT: "b6efebe23e271a9d819189b847d570de20d9b4d7a15639230f3ca29d408ec597",
    "rank2/reverse_cost.py": "874c27684d896c985839e94af082d3df8eddc398a4ba8174e4d1e319b1a3e61c",
    "rank2/verify_gpqa.py": "a0c8879782bd659976b98b2b1467b8902e2cd3ad2760f349d4d56f438e28ff96",
    "rank2/evidence/gpqa_replay.json": "a3c79c83a28eb88de90bb6b54fd759bbf00846a9ab95f599bd9953abd9d529ad",
    "rank2/acquire.py": "13ba5842d493a7705f02ae4f8a5f43a81cc49c49d7f3f449d94d00218cc1fdbe",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def dot(a, b):
    return sum(u*v for u, v in zip(a, b, strict=True))


def extras(w, budget):
    """All nonnegative integers e with w.e <= budget."""
    if not w:
        yield ()
        return
    for x in range(budget//w[0]+1):
        for tail in extras(w[1:], budget-x*w[0]):
            yield (x,)+tail


def pack(vec, radix):
    z = 0
    for v in vec:
        z = z*radix+v
    return z


def halfsets(part, other, budget):
    """Group by subset size. Discard only if cheapest equal-size peer fails."""
    m = min(len(part), len(other))
    need = [0]
    for fee, _, _ in other[:m]:
        need.append(need[-1]+fee)
    # Equal contributions within one half are interchangeable. Select
    # canonical prefixes from each multiplicity instead of row permutations.
    groups = defaultdict(list)
    for fee, key, ident in part:
        if fee <= budget:
            groups[fee, key].append(ident)
    blocks = sorted((fee, key, masks) for (fee, key), masks in groups.items())
    result = [[] for _ in range(m+1)]

    def branch(start, size, loss, key, mask):
        result[size].append((loss, key, mask))
        if size == m:
            return
        for i in range(start, len(blocks)):
            cost, value, picks = blocks[i]
            if loss+cost+need[size+1] > budget:
                break
            bits = mask
            for t, b in enumerate(picks, 1):
                if size+t > m or loss+t*cost+need[size+t] > budget:
                    break
                bits |= b
                branch(i+1, size+t, loss+t*cost, key+t*value, bits)
    branch(0, 0, 0, 0, 0)
    for v in result:
        v.sort()
    return result


def pairs(xs, ys, lo, hi):
    for cx, x, mx in xs:
        if cx > hi:
            break
        for cy, y, my in ys:
            cost = cx+cy
            if cost > hi:
                break
            if cost >= lo:
                yield cost, x+y, mx | my


def same_count(left, right, lo, hi):
    for xs, ys in zip(left, right, strict=True):
        yield from pairs(xs, ys, lo, hi)


def join(first, second, target, counts):
    # No hash collision can fake equality. The Python int is a lossless
    # linear encoding of every gap vector involved in an equality test.
    table = {}
    for _, key, mask in first:
        counts[0] += 1
        table[key] = mask
    if table:
        for _, key, mask in second:
            counts[1] += 1
            found = table.get(target-key)
            if found is not None:
                return found | mask
    return None


def match(parts, target, budget, counts):
    """Find four subset keys with matching populations and the desired sum."""
    hi = (2*budget)//3
    lo = budget-hi
    x, y, u, v = parts
    # The three partitions into two pairs. Every component costs <= B/2
    # in the balanced case, so some partition has each sum in [B/3,2B/3].
    counts["01"] = [0, 0]
    found = join(same_count(x, y, lo, hi), same_count(u, v, lo, hi),
                 target, counts["01"])
    if found is not None:
        return found
    for name, a, b in (("02", u, v), ("03", v, u)):
        counts[name] = [0, 0]
        for xs, ys in zip(x, y, strict=True):
            if not xs or not ys:
                continue
            for us, vs in zip(a, b, strict=True):
                if not us or not vs:
                    continue
                # Cardinalities within both original pairs must coincide.
                floor = xs[0][0]+ys[0][0]+us[0][0]+vs[0][0]
                if floor > budget:
                    continue
                found = join(pairs(xs, us, lo, min(hi, budget-ys[0][0]-vs[0][0])),
                             pairs(ys, vs, lo, min(hi, budget-xs[0][0]-us[0][0])),
                             target, counts[name])
                if found is not None:
                    return found
    # One component above B/2. Enumerate the other three with total < B/2.
    if not budget:
        return None
    cap = (budget-1)//2
    for i in range(4):
        count = counts["heavy"+str(i)] = [0, 0]
        other = 2 if i < 2 else 0
        tables = [{k: mask for c, k, mask in group if budget//2 < c <= budget}
                  for group in parts[i]]
        count[0] = sum(map(len, tables))
        remaining = sorted((cost, target-key, mask, h)
                           for h, group in enumerate(parts[i ^ 1]) if tables[h]
                           for cost, key, mask in group if cost <= cap)
        if not remaining:
            continue
        for cost, key, mask in same_count(parts[other], parts[other+1], 0, cap-remaining[0][0]):
            for extra, want, alt, h in remaining:
                if extra+cost > cap:
                    break
                count[1] += 1
                found = tables[h].get(want-key)
                if found is not None:
                    return found | mask | alt
    return None


def solve(gaps, w, k, verbose=False):
    """Exact search at an integer lower bound k. Inputs are signed gaps per row."""
    d = [tuple(map(int, row)) for row in gaps]
    w = tuple(map(int, w))
    n = len(d)
    require(0 < 2*k <= n and w and min(w) > 0, "wrong budget or dual sign")
    price = [dot(v, w) for v in d]
    ascending = sorted(range(n), key=price.__getitem__)
    low, high = ascending[:k], ascending[-k:]
    lowcut, highcut = price[low[-1]], price[high[0]]
    deleted = sum(1 << i for i in low)
    copied = sum(1 << i for i in high)
    base = [1-int(i in low)+int(i in high) for i in range(n)]
    deficit = tuple(1-dot(base, col) for col in zip(*d, strict=True))
    residual = -dot(w, deficit)
    require(0 <= residual < highcut-lowcut, "k not the tight dual integer lower bound")
    profiles = sorted(extras(w, residual), key=lambda z: dot(z, w))
    # Bounding the change in any gap by 4k times the maximum row magnitude
    # makes the radix larger than every potential nonzero coordinate error.
    max_abs = max(abs(a) for row in d for a in row)
    radix = 1+4*k*max_abs+max(map(abs, deficit))+residual//min(w)
    keys = [pack(row, radix) for row in d]
    # A bit denotes a departure from baseline membership. No feasible
    # combination can edit the same row twice since highcut-lowcut > B.
    groups = [[], [], [], []]
    for i in range(n):
        if abs(price[i]-lowcut) <= residual:
            h = 0 if i in low else 1
            groups[h].append((abs(price[i]-lowcut), keys[i] if h == 0 else -keys[i], 1 << i))
        if abs(price[i]-highcut) <= residual:
            h = 2 if i in high else 3
            groups[h].append((abs(price[i]-highcut), -keys[i] if h == 2 else keys[i], 1 << (n+i)))
    for group in groups:
        group.sort()
    proof = dict(cost=k, residual=residual, one_less_shortfall=highcut-lowcut-residual,
                 radix=radix, profiles=len(profiles), eligible_counts=list(map(len, groups)),
                 checks=[])
    if verbose:
        print("search", proof, flush=True)
    parts = [halfsets(g, groups[i ^ 1], residual) for i, g in enumerate(groups)]
    proof["part_sizes"] = [sum(map(len, p)) for p in parts]
    if verbose:
        print("halfsets", proof["part_sizes"], flush=True)
    witness = None
    for e in profiles:
        b = residual-dot(w, e)
        rec = dict(extra=list(e), remaining=b, joins={})
        proof["checks"].append(rec)
        target = pack(deficit, radix)+pack(e, radix)
        bits = match(parts, target, b, rec["joins"])
        rec["found"] = bits is not None
        if verbose:
            print("profile", rec, flush=True)
        if bits is not None:
            dd = deleted ^ (bits & ((1 << n)-1))
            cc = copied ^ (bits >> n)
            require(dd.bit_count() == cc.bit_count() == k and not (dd & cc), "illegal edits")
            witness = [1-((dd >> i) & 1)+((cc >> i) & 1) for i in range(n)]
            require(tuple(dot(witness, col) for col in zip(*d, strict=True)) ==
                    tuple(1+j for j in e), "gap mismatch")
            break
    proof["exhausted"] = witness is None
    return proof, witness


def main():
    if not __debug__:
        raise RuntimeError("assertions required")
    import numpy as np
    from rank2 import reverse_cost as rc

    dest = Path(os.environ["RANK_PRIVATE"])
    job = os.environ["SLURM_JOB_ID"]
    require(job.isdigit() and not (dest/"reverse_tight.json").exists(), "invalid destination")
    pins = {**PINS, "rank2/reverse_tight.py": digest(Path(__file__))}
    require(all(digest(ROOT/k) == v for k, v in pins.items()), "unexpected input pins")
    previous = json.loads((ROOT/REPORT).read_bytes())
    record = previous["panels"]["replace"]
    dual = record["dual"]
    k = dual["lower"]
    y, order = rc.release()
    require(y.sum(0).tolist() == previous["release"] and order.tolist() == previous["order"],
            "release changed")
    require(k == 42 and rc.certify(y, dual["weights"], dual["scale"], "replace") == dual,
            "dual did not reproduce")
    proof, weights = solve(rc.gains(y), dual["weights"], k, verbose=True)
    require(proof["one_less_shortfall"] == dual["last_shortfall"], "dual shortfall mismatch")
    if weights is None:
        old = ROOT/".bench/rank2"/previous["job"]/"replace.npy"
        require(digest(old) == record["private"], "previous witness hash")
        hist = np.load(old, allow_pickle=False)
        require(rc.realize(y, hist, "replace") == record["witness"], "previous witness replay")
    else:
        hist = np.asarray(weights, dtype=np.int64)
    attained = rc.realize(y, hist, "replace")
    require(attained["edits"] == k+int(proof["exhausted"]), "endpoint certification")
    private = dest/"reverse_tight.private.npy"
    with private.open("xb") as f:
        np.save(f, hist, allow_pickle=False)
    require(rc.realize(y, np.load(private, allow_pickle=False), "replace") == attained, "private replay")
    require(all(digest(ROOT/k) == v for k, v in pins.items()), "pins changed")
    result = dict(job=job, pins=pins, order=previous["order"], release=previous["release"],
                  dual=dual, proof=proof, checked=True, witness=attained, private=digest(private),
                  minimum=attained["edits"])
    with NamedTemporaryFile(dir=dest) as tmp:
        tmp.write((json.dumps(result, indent=2, allow_nan=False)+"\n").encode())
        tmp.flush()
        os.link(tmp.name, dest/"reverse_tight.json")
    require(json.loads((dest/"reverse_tight.json").read_bytes()) == result, "report replay")
    print("PASS exact reversal minimum", result["minimum"], job, flush=True)


if __name__ == "__main__":
    main()
