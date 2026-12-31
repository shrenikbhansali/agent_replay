"""Small exact checks for theory_bridge.md. Standard library and synthetic inputs only.

A slot has ID 2*system + mode, with eight systems in historical order.
Orders are tuples of slot IDs, highest verdict first, after resolving ties.
The three classes in each cohort pair system 0 with system i+1 (i=0,1,2).
A schedule pairs class i in A with class schedule[i] in B.
"""
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, permutations, product


def cohort(offset, i, u):
    return tuple(2*(j+offset)+(u if j in (0, i+1) else 1-u) for j in range(4))


CELLS = tuple(product(range(3), range(2), range(3), range(2)))
MENUS = tuple(cohort(0, i, u)+cohort(4, j, v) for i, u, j, v in CELLS)
SCHEDULES = tuple(permutations(range(3)))
ID, SWAP = (0, 1, 2), (1, 0, 2)
SUPPORT = {p: tuple(s for s, (i, u, j, v) in enumerate(CELLS) if p[i] == j)
           for p in SCHEDULES}
PRESENT = tuple(sum(1 << s for s, m in enumerate(MENUS) if a in m) for a in range(16))


def top(order, menu, removed=()):
    return next((a for a in order if a in menu and a not in removed), None)


def pay(order, grades, p, width=8):
    return sum(grades[top(order, MENUS[s][:width])] for s in SUPPORT[p])*Fraction(1, 12)


def _best(order, marked, grades, coefficients):
    """Maximize a signed sum of full-menu utilities under one common order.

    Resolved menus drop out as soon as any available slot is placed. Only the
    still-unresolved menus are needed as state. Returns value and an attaining
    complete order. Integer or Fraction inputs keep the arithmetic exact.
    """
    fixed = tuple(a for a in order if a not in marked)
    active = sum(1 << s for s, c in enumerate(coefficients) if c)
    movable = tuple(sorted(marked))

    @lru_cache(None)
    def weight(cells):
        if not cells:
            return 0
        bit = cells & -cells
        return coefficients[bit.bit_length()-1]+weight(cells ^ bit)

    @lru_cache(None)
    def dp(live):
        if not live:
            return 0, None
        # Earlier fixed slots that appear nowhere in live can be placed now.
        ordinary = next((a for a in fixed if PRESENT[a] & live), None)
        options = movable if ordinary is None else (ordinary,)+movable
        best, choice = None, None
        for a in options:
            hit = live & PRESENT[a]
            if hit:
                value = grades[a]*weight(hit)+dp(live ^ hit)[0]
                if best is None or value > best:
                    best, choice = value, a
        return best, choice

    value = dp(active)[0]
    chosen = []
    t = 0
    while active:
        a = dp(active)[1]
        if a not in marked:
            while fixed[t] != a:
                chosen.append(fixed[t])
                t += 1
            t += 1
        chosen.append(a)
        active &= ~PRESENT[a]
    chosen.extend(fixed[t:])
    chosen.extend(a for a in movable if a not in chosen)
    return value, tuple(chosen)


def bounds(order_q, marked, grades, positive, negative):
    """Sharp high minus low schedule contrast with witnesses, sorted min to max.

    Positive and negative are class permutations. All 16 grade slots must be
    present. Return ((lower, attaining_order), (upper, attaining_order)).
    """
    coeff = tuple(int(s in SUPPORT[positive])-int(s in SUPPORT[negative])
                  for s in range(36))
    lo, a = _best(order_q, marked, grades, tuple(-c for c in coeff))
    hi, b = _best(order_q, marked, grades, coeff)
    return ((-lo*Fraction(1, 12), a), (hi*Fraction(1, 12), b))


def disagreement(order_q, order_e, marked, grades):
    """Minimum probability of a wrong binary payoff under independent masks."""
    if set(grades)-{0, 1}:
        raise ValueError("binary grades required")
    em = tuple(grades[top(order_e, m)] for m in MENUS)
    value, order = _best(order_q, marked, grades, tuple(2*b-1 for b in em))
    return (sum(em)-value)*Fraction(1, 36), order


def order(*lead):
    return tuple(lead)+tuple(i for i in range(16) if i not in lead)


M = {10}
E = order(9, 1, 4, 10, 2, 6)
EARLY = order(9, 1, 10, 2, 4, 6)
LATE = order(9, 1, 2, 4, 10, 6)
EXAMPLES = ((EARLY, {2, 4, 6}), (LATE, {2, 4, 9}))


def _verify_example():
    from itertools import chain

    # Every triple of exposure bits, including triples inside one cohort.
    for p in SCHEDULES:
        for triple in combinations(range(8), 3):
            def pattern(s):
                return tuple(MENUS[s][a] % 2 for a in triple)
            counts = Counter(map(pattern, SUPPORT[p]))
            assert {x: 3*n for x, n in counts.items()} == Counter(map(pattern, range(36)))
    pooled = Counter()
    for q, correct in EXAMPLES:
        y = tuple(int(i in correct) for i in range(16))
        assert not correct & M
        assert all(top(q, s[:w], M) == top(E, s[:w], M)
                   for s in MENUS for w in (4, 8))
        # Even on subsets outside the assignment support every nonmatch grade
        # agrees. The only inverted unmarked pair is tied in grade.
        keep = [a for a in q if a not in M]
        for S in chain.from_iterable(combinations(keep, j) for j in range(1, 16)):
            assert y[top(q, S)] == y[top(E, S)]
        for p in SCHEDULES:
            # A different insertion for each schedule can match every winner.
            assert any(all(top(alt, MENUS[s][:w]) == top(E, MENUS[s][:w])
                           for s in SUPPORT[p] for w in (4, 8))
                       for alt in (EARLY, LATE))
        out = bounds(q, M, y, SWAP, ID)
        assert tuple(v for v, _ in out) == (Fraction(-1, 12), 0)
        for v, alt in out:
            assert tuple(i for i in alt if i not in M) == tuple(keep)
            assert pay(alt, y, SWAP)-pay(alt, y, ID) == v
        assert disagreement(q, E, M, y)[0] == Fraction(1, 36)
        assert pay(E, y, SWAP)-pay(E, y, ID) == Fraction(1, 12)
        for arm, o in (("q", q), ("e", E)):
            for p in (ID, SWAP):
                pooled[arm, p] += (pay(o, y, p)-pay(o, y, p, 4))/2
    assert pooled["q", ID] == pooled["q", SWAP] == 0
    assert pooled["e", ID] == Fraction(-1, 24)
    assert pooled["e", SWAP] == Fraction(1, 24)


def _verify_dp():
    from random import Random
    rng = Random(1729)
    for _ in range(12):
        q = tuple(rng.sample(range(16), 16))
        m = set(q[2:4])
        y = tuple(rng.randrange(2) for _ in q)
        e = tuple(rng.sample(range(16), 16))
        p, t = rng.sample(SCHEDULES, 2)
        alt = bounds(q, m, y, p, t)
        distance, near = disagreement(q, e, m, y)
        vals = []
        dist = []
        target = [y[top(e, menu)] for menu in MENUS]

        def check(o):
            return sum(g != y[top(o, menu)] for g, menu in zip(target, MENUS))

        for u, v in permutations(range(16), 2):
            fixed = iter(a for a in q if a not in m)
            o = tuple(q[2] if i == u else q[3] if i == v else next(fixed) for i in range(16))
            vals.append(pay(o, y, p)-pay(o, y, t))
            dist.append(check(o))
        assert [v for v, _ in alt] == [min(vals), max(vals)]
        assert distance*36 == min(dist) == check(near)
        for value, o in alt:
            assert sorted(o) == list(range(16))
            assert [a for a in o if a not in m] == [a for a in q if a not in m]
            assert pay(o, y, p)-pay(o, y, t) == value


def _verify_sharp_bound():
    from random import Random
    rng = Random(3)
    for _ in range(250):
        e = tuple(rng.sample(range(16), 16))
        m = rng.choice(e)
        # Interchange adjacent equal-grade slots, so all grades after deleting
        # m agree but the slots can differ. Allow half-credit.
        base = [a for a in e if a != m]
        y = [Fraction(rng.randrange(3), 2) for _ in e]
        for i in range(0, 14, 2):
            y[base[i]] = y[base[i+1]]
            base[i], base[i+1] = base[i+1], base[i]
        side = 0 if m < 8 else 4
        count = sum(top(e, cohort(side, i, u)) == m for i, u in product(range(3), range(2)))
        o = tuple([m]+base if count >= 2 else base+[m])
        error = [pay(e, y, p)-pay(o, y, p) for p in SCHEDULES]
        assert max(error)-min(error) <= Fraction(min(count, 3-count), 12)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run without optimization")
    _verify_example()
    _verify_dp()
    _verify_sharp_bound()
    print("PASS. Expansion Q=(0,0), E=(-1/24,+1/24). Shared-order change in [-1/12,0].")
