"""Exact witnesses for a fixed eight-reader, two-cohort retrieval experiment.

Run as a standalone Python 3.10+ script. No solver, numerical packages, data
or precomputed certificate required. See reading_cert.md for the proof.
"""
import argparse
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, product
import json
from math import gcd
from pathlib import Path
import sys


SCHEMA = "reading-certificate-1"
# Mask (s,i) has first bit s. When s=0 the sole other zero is position i+1.
# Flipping s complements the entire mask. Both cohorts use this same order.
MASKS = tuple((s,) + tuple(int(h != i) ^ s for h in range(3))
              for s in (0, 1) for i in range(3))
EXPOSURE = tuple(a+b for a in MASKS for b in MASKS)
SLOTS = tuple(tuple(2*i+bit for i, bit in enumerate(row)) for row in EXPOSURE)
CELLS = tuple(product(range(6), repeat=2))
PRODUCT = (1,)*36                              # probabilities in units of 1/36
X = tuple(int(a < 3 and b < 3) for a, b in CELLS)
DEGREES = (2, 3, 4)
EXPECTED = {
    2: (Fraction(5, 36), Fraction(1, 4), Fraction(1, 9), Fraction(2, 9)),
    3: (Fraction(1, 12), Fraction(1, 6), Fraction(1, 18), Fraction(1, 12)),
    4: (Fraction(0),)*4,
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def vector(x, n):
    require(isinstance(x, (tuple, list)) and len(x) == n and all(type(v) is int for v in x),
            f"expected {n} exact integers")
    return tuple(x)


def _index(row, positions):
    return sum(row[k] << i for i, k in enumerate(positions))


def check_law(law, degree):
    """Compare every complete bit contingency table with the product law."""
    require(degree in DEGREES, "bad exposure order")
    law = vector(law, 36)
    require(min(law) >= 0 and sum(law) == 36, "invalid probability counts")
    for k in range(1, degree+1):
        for subset in combinations(range(8), k):
            counts = [0]*(1 << k)
            for row, mass in zip(EXPOSURE, law):
                counts[_index(row, subset)] += mass-1
            require(not any(counts), f"wrong exposure marginal for {subset}")
    return law


def _reduce(row, basis):
    """Fraction-free row reduction. No tolerance, no finite field."""
    for i, pivot in sorted(basis.items()):
        if row[i]:
            a, b = pivot[i], row[i]
            row = tuple(a*x-b*y for x, y in zip(row, pivot))
            d = gcd(*row)
            if d > 1:
                row = tuple(x//d for x in row)
    return row


@lru_cache(None)
def _basis(degree):
    """Span of all observable degree-at-most-d binary monomials."""
    basis = {}
    for k in range(degree+1):
        for subset in combinations(range(8), k):
            row = tuple(int(all(mask[j] for j in subset)) for mask in EXPOSURE)
            reduced = _reduce(row, basis)
            if any(reduced):
                i = next(j for j, x in enumerate(reduced) if x)
                require(i not in basis, "duplicate pivot")
                basis[i] = reduced
    return basis


def observable(row, degree):
    return not any(_reduce(vector(row, 36), _basis(degree)))


# Upper proof, independent of any proposed assignments. Binary boards are
# represented by the three row lengths after sorting rows and columns.
def _shape(rows):
    r = sorted(rows, key=int.bit_count, reverse=True)
    require(all((b & a) == b for a, b in zip(r, r[1:])), "nonnested rows")
    return "".join(str(v.bit_count()) for v in r)


@lru_cache(None)
def selector_shapes():
    """Exhaust all interleavings and binary grades of the two lists of four.

    A wins the strongest slot. The remaining interleaving chooses 3 A
    positions among 7. Duplicate backups may be refined into distinct copies.
    """
    shapes = set()
    for a_positions in combinations(range(1, 8), 3):
        ap = (0,)+a_positions
        bp = tuple(k for k in range(8) if k not in ap)
        # Endpoints 0..2 are the ordered backups. Endpoints 3..5 are copies
        # of the strongest slot. Replace each column by B's top for the baseline.
        aa = ap[1:] + (ap[0],)*3
        bb = bp[1:] + (bp[0],)*3
        actual = tuple(min(aa[i], bb[j]) for i, j in CELLS)
        constant = tuple(min(aa[i], bp[0]) for i, _ in CELLS)
        for grades in product((0, 1), repeat=8):
            sign = 1-2*grades[bp[0]]
            rows = [0, 0, 0]
            for h, (i, j) in enumerate(CELLS):
                bit = sign*(grades[actual[h]]-grades[constant[h]])
                require(0 <= bit <= X[h], "invalid reduction to backup cases")
                if bit:
                    rows[i] |= 1 << j
            shapes.add(_shape(rows))
    return frozenset(shapes)


@lru_cache(None)
def oracle_shapes():
    """Count isolated failure masks, orienting by a correct slot if one exists."""
    counts = set()
    for grades in product((0, 1), repeat=8):
        failures = [a for a in MASKS if not any(grades[2*i+t] for i, t in enumerate(a))]
        if not any(grades):
            require(len(failures) == 6, "constant oracle failure")
            continue  # joint success then depends only on the other cohort
        slot = grades.index(1)
        require(len(failures) <= 3 and all(a[slot//2] != slot % 2 for a in failures),
                "failure is not a subset of a half-exposure event")
        counts.add(len(failures))
    return frozenset(str(b)*a+"0"*(3-a) for a, b in product(counts, repeat=2))


def board(shape):
    """Embed a top-left justified binary board in the 36 mask pairs."""
    return tuple(int(i < 3 and j < int(shape[i])) for i, j in CELLS)


def _majorants(d):
    """Generate candidate majorants scaled by three. The auditor only checks
    the resulting vectors and does not invoke this construction.
    """
    yield tuple(3*v for v in X)
    for a, b in product(range(4), repeat=2):
        # Include final as well as initial rows/columns for the complementary board.
        for end in (False, True):
            def part(i, k):
                return 2-i % 3 < k if end else i % 3 < k
            r = tuple(int(i < 3 and part(i, a)) for i, _ in CELLS)
            c = tuple(int(j < 3 and part(j, b)) for _, j in CELLS)
            yield tuple(3*v for v in r)
            yield tuple(3*v for v in c)
            # The signed block term has zero expectation under pair agreement.
            z = tuple((1 if (i < 3) == (j < 3) else -1)*int(part(i, a) and part(j, b))
                      for i, j in CELLS)
            yield tuple(u+v+w for u, v, w in zip(r, c, z))
            if d >= 3:
                yield tuple(3*x*(u+v) for x, u, v in zip(X, r, c))


def _dual(d, shapes):
    candidates = sorted(set(_majorants(d)), key=lambda row: (sum(row), row))

    def above(f):
        if d == 4:
            return tuple(3*v for v in f)
        return next(z for z in candidates if all(3*y <= x for x, y in zip(z, f)))

    out = {}
    for shape in sorted(shapes):
        f = board(shape)
        other = above(tuple(x-y for x, y in zip(X, f)))
        out[shape] = {"lo": [3*x-z for x, z in zip(X, other)], "hi": list(above(f))}
    return out


def audit_dual(d, dual, shapes):
    """Pointwise inequalities + observability certify against arbitrary real laws."""
    require(set(dual) == set(shapes), "incorrect board coverage")
    gap, diameter = Fraction(0), Fraction(0)
    for shape, receipt in dual.items():
        f = board(shape)
        lo, hi = (vector(receipt[k], 36) for k in ("lo", "hi"))
        require(all(a <= 3*y <= b for a, y, b in zip(lo, f, hi)), "pointwise dual violation")
        require(observable(lo, d) and observable(hi, d), "dual not identified by the release")
        left, center, right = Fraction(sum(lo), 108), Fraction(sum(f), 36), Fraction(sum(hi), 108)
        require(left <= center <= right, "dual inconsistent with product law")
        gap = max(gap, center-left, right-center)
        diameter = max(diameter, right-left)
    return gap, diameter


# Lower proof. The following laws use integer frequencies over 36 equally
# weighted outcomes. We build the responses directly on 16 immutable slots.
def _sparse_pair_law(a, b, c, flip=False):
    x = {(a, 1), (a, 2), (b, 0)}
    y = {(c, 1), (c, 2), (b, 0)}
    return [3*int((i % 3, 2-j % 3 if flip else j % 3) in (x if j < 3 else y))
            for i, j in CELLS]


def _oracle_pair_law():
    x = ((4, 0, 0), (0, 4, 0), (0, 0, 1))
    y = ((2, 0, 0), (0, 2, 0), (2, 2, 1))
    def mass(i, j):
        r, c = i % 3, j % 3
        if i < 3:
            return (x if j < 3 else y)[r][c]
        return y[c][r] if j < 3 else y[r][c]+y[c][r]-x[r][c]
    return [mass(i, j) for i, j in CELLS]


def _class_law(shift):
    return [3*int(j % 3 == (i+shift) % 3) for i, j in CELLS]


def _order(*ids):
    return list(ids)+[i for i in range(16) if i not in ids]


def _labels(*ids):
    return [int(i in ids) for i in range(16)]


def _witnesses(d):
    # Slot ID = twice the system ID plus the generation mode (0 or 1).
    # The two rankings use identical grades, to verify the interaction claim.
    if d == 2:
        selection = dict(high=_sparse_pair_law(0, 1, 2), low=_sparse_pair_law(1, 2, 0),
                         grades=_labels(2, 10, 0, 8, 3, 5, 13, 15),
                         judge=_order(1, 9, 2, 6, 10, 4, 12, 14),
                         other=_order(0, 8, 7, 3, 11, 5, 13, 15))
        oracle = dict(high=_sparse_pair_law(2, 0, 1, True), low=_oracle_pair_law(),
                      grades=_labels(1, 9, 6, 14))
    else:
        p = _class_law(0) if d == 3 else list(PRODUCT)
        q = _class_law(2) if d == 3 else list(PRODUCT)
        selection = dict(high=p, low=q, grades=_labels(*range(8)),
                         judge=_order(1, 9, 2, 10, 4, 12, 6, 14),
                         other=_order(9, 1, 10, 2, 12, 4, 14, 6))
        oracle = dict(high=q[:], low=p[:], grades=_labels(1, 9, 6, 14))
    return dict(selection=selection, oracle=oracle)


def _utility(case, judge):
    y = vector(case["grades"], 16)
    require(set(y) <= {0, 1}, "binary grades required")
    if judge is None:
        return tuple(max(y[t] for t in slots) for slots in SLOTS)
    order = vector(case[judge], 16)
    require(sorted(order) == list(range(16)), "invalid strict priority")
    return tuple(y[min(slots, key=order.index)] for slots in SLOTS)


def _mean(law, values):
    return Fraction(sum(p*v for p, v in zip(law, values)), 36)


def audit_witness(d, case, oracle=False):
    a, b = (check_law(case[k], d) for k in ("low", "high"))
    u = _utility(case, None if oracle else "judge")
    lo, ref, hi = (_mean(law, u) for law in (a, PRODUCT, b))
    require(lo <= ref <= hi, "product outside the witness interval")
    gap = max(ref-lo, hi-ref)
    result = dict(low=str(lo), product=str(ref), high=str(hi))
    if not oracle:
        t = _utility(case, "other")
        other_gain = _mean(b, t)-_mean(PRODUCT, t)
        require(hi-ref == gap and other_gain == -gap, "opposite-gain witness failed")
        result["other_gain"] = str(other_gain)
    return (gap, hi-lo), result


def certificate():
    """Portable proof object. The generator never needs a numerical optimizer."""
    shapes = selector_shapes() | oracle_shapes()
    return dict(schema=SCHEMA, masks=list(map(list, MASKS)),
                proofs={str(d): dict(dual=_dual(d, shapes), **_witnesses(d)) for d in DEGREES})


def verify(cert):
    """Verify from the given proof, without regenerating its dual or witnesses."""
    require(cert["schema"] == SCHEMA and cert["masks"] == list(map(list, MASKS)),
            "wrong schema or mask order")
    proofs = cert["proofs"]
    require(set(proofs) == {"2", "3", "4"}, "missing constraint level")
    shapes, rectangles = selector_shapes(), oracle_shapes()
    require(len(shapes) == 20 and len(rectangles) == 10 and rectangles <= shapes,
            "unexpected shape census")
    result = {}
    for d in DEGREES:
        record = proofs[str(d)]
        require(len(_basis(d)) == {2: 20, 3: 32, 4: 36}[d], "wrong observable dimension")
        dual = record["dual"]
        cap = audit_dual(d, dual, shapes)
        ocap = audit_dual(d, {k: dual[k] for k in rectangles}, rectangles)
        got, selected = audit_witness(d, record["selection"])
        oracle, covered = audit_witness(d, record["oracle"], True)
        require(got == cap and oracle == ocap, "lower and upper certificates disagree")
        require(cap+ocap == EXPECTED[d], "unexpected sharp bounds")
        result[str(d)] = dict(selection=selected, oracle=covered, rank=len(_basis(d)),
                              departure=str(cap[0]), diameter=str(cap[1]),
                              oracle_departure=str(ocap[0]), oracle_diameter=str(ocap[1]),
                              interaction_departure=str(2*cap[0]))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--emit", action="store_true", help="print the proof object as JSON")
    mode.add_argument("--verify", metavar="FILE", help="audit a saved proof, or - for standard input")
    args = parser.parse_args()
    if args.verify:
        doc = json.loads(sys.stdin.read() if args.verify == "-" else Path(args.verify).read_bytes())
    else:
        doc = certificate()
    stats = verify(doc)
    if args.emit:
        print(json.dumps(doc, separators=(",", ":"), sort_keys=True))
    else:
        print(json.dumps(stats, indent=2))
        print("PASS exact upper and lower certificates")


if __name__ == "__main__":
    main()
