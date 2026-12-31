"""Exact synthetic checks for menu_transfer.md. No data or solver required."""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations, combinations_with_replacement, permutations, product
from math import comb, inf


def subsets(pool, size):
    return map(frozenset, combinations(pool, size))


def uniform(menus):
    counts = Counter(menus)
    n = sum(counts.values())
    return {frozenset(menu): F(count, n) for menu, count in counts.items()}


def event_probability(law, pair, excluded):
    return sum((weight for menu, weight in law.items()
                if pair <= menu and menu.isdisjoint(excluded)), F(0))


def multiplier(t, deployment, audit):
    """Explicit event ratios for tiny designs."""
    assert sum(deployment.values()) == sum(audit.values()) == 1
    best = F(0)
    for pair in subsets(range(t), 2):
        others = set(range(t)) - pair
        for u in range(t - 1):
            for excluded in subsets(others, u):
                num = event_probability(deployment, pair, excluded)
                if num:
                    den = event_probability(audit, pair, excluded)
                    if not den:
                        return inf
                    best = max(best, num / den)
    return best


def projected_audit(deployment, k):
    pairs = sum(w * comb(len(b), 2) for b, w in deployment.items())
    assert pairs > 0 and all(len(b) == 1 or len(b) >= k for b in deployment)
    out = Counter()
    for b, w in deployment.items():
        for a in subsets(b, k):
            out[a] += w * comb(len(b), 2) / pairs / comb(len(b), k)
    return dict(out)


def check_witness():
    """Two opposite mistakes preserve shares on every individual menu."""
    systems = frozenset(range(5))
    menus = [a for k in range(1, 6) for a in subsets(systems, k)]
    for pair in subsets(systems, 2):
        for u in range(4):
            for exclude in subsets(systems - pair, u):
                for menu in menus:
                    original, fixed = [], []
                    for first, second in permutations(pair):
                        order = (sorted(exclude) + [first, second]
                                 + sorted(systems - pair - exclude))
                        good = exclude | {second}
                        judge = next(s for s in order if s in menu)
                        truth = int(bool(menu & good))
                        gap = truth - int(judge in good)
                        assert gap == int(pair <= menu and menu.isdisjoint(exclude))
                        oracle = second if gap else judge
                        assert oracle in menu and int(oracle in good) == truth
                        original.append(judge)
                        fixed.append(oracle)
                    assert sorted(original) == sorted(fixed)


def exact_regrets(menus):
    """Every two-prompt binary panel and all frozen strict rankings, T=3.

    Both prompts and listed menus are equiprobable. Scale by 2*len(menus).
    Integral network flow gives an optimal deterministic assignment at each
    observed integer share count. Enumerate all of them as a separate check.
    """
    states = list(menus) * 2
    assignments = [(x, tuple(x.count(j) for j in range(3))) for x in product(*states)]
    rankings = list(permutations(range(3)))
    picks = [tuple(min(a, key=rank.index) for a in menus) for rank in rankings]
    labels = list(product((0, 1), repeat=3))
    for y0, y1 in product(labels, repeat=2):
        grades = [y0] * len(menus) + [y1] * len(menus)
        value, optimum = {}, {}
        for choices, shares in assignments:
            score = sum(row[s] for row, s in zip(grades, choices))
            value[choices] = score
            optimum[shares] = max(optimum.get(shares, 0), score)
        oracle = max(value.values())
        for first, second in product(picks, repeat=2):
            choices = first + second
            cap = optimum[tuple(choices.count(j) for j in range(3))]
            yield cap - value[choices], oracle - cap


def check_primal():
    """Compare exact menu LP values without using dual prices."""
    pair = list(subsets(range(3), 2))
    full = [frozenset(range(3))]
    seen = 0
    for source, target in [(pair, full), (pair + full, pair), (pair, pair[:2] + full)]:
        factor = multiplier(3, uniform(target), uniform(source))
        assert factor != inf
        tight = False
        for (ls, ms), (lt, mt) in zip(exact_regrets(source), exact_regrets(target)):
            assert lt * len(source) <= factor * ls * len(target)
            assert (lt + mt) * len(source) <= factor * (ls + ms) * len(target)
            tight |= lt > 0 and lt * len(source) == factor * ls * len(target)
            seen += 1
        assert tight
    assert seen == 3 * 8**2 * 6**2
    return seen


def check_designs():
    target = uniform([(0, 1), (0, 1, 2)])
    audit = projected_audit(target, 2)
    assert multiplier(3, target, audit) == 2
    biased = uniform([(0, 1)] * 4 + [(0, 2), (1, 2)])
    assert multiplier(3, target, biased) == 3
    assert multiplier(3, target, uniform([(0, 1, 2)])) == inf
    mixed = uniform([(0,), (1, 2, 3), (0, 1, 2, 3), (0, 1, 2, 3, 4)])
    for k in (2, 3):
        assert multiplier(5, mixed, projected_audit(mixed, k)) == F(19, 4 * comb(k, 2))
    fano = uniform([((i + 0) % 7, (i + 1) % 7, (i + 3) % 7) for i in range(7)])
    assert multiplier(7, uniform([range(7)]), fano) == 7
    assert multiplier(7, uniform(subsets(range(7), 4)), fano) == inf
    for t in (8, 32):
        blocks = [a for a in combinations(range(t), 4)
                  if (a[0] ^ a[1] ^ a[2] ^ a[3]) == 0]
        assert len(blocks) == (14 if t == 8 else 1240)
        degree = Counter(pair for a in blocks for pair in combinations(a, 2))
        assert len(degree) == comb(t, 2) and set(degree.values()) == {(t - 2) // 2}
        if t == 8:
            assert multiplier(8, uniform(subsets(range(8), 6)), uniform(blocks)) == F(5, 2)


def check_mean_budget():
    """Enumerate all eight-draw schedules at two budget settings."""
    target = uniform([(0,), (0, 2), (1, 2), (0, 1, 2)])
    menus = [a for k in range(1, 4) for a in subsets(range(3), k)]
    optima = [0, 0]
    for schedule in combinations_with_replacement(menus, 8):
        audit = uniform(schedule)
        mean = F(sum(map(len, schedule)), 8)
        cost = F(sum((3, 1, 4)[s] for a in schedule for s in a), 8)
        if mean > F(3, 2) and cost > F(25, 8):
            continue
        factor = multiplier(3, target, audit)
        assert factor >= 2
        if factor == 2:
            assert all(audit.get(a, 0) == target.get(a, 0) / 2
                       for a in menus if len(a) > 1)
            if mean <= F(3, 2):
                optima[0] += 1
            if cost <= F(25, 8):
                assert audit[frozenset([1])] == F(5, 8)
                optima[1] += 1
    assert optima == [comb(7, 2), 1]
    active = uniform([(0, 2), (1, 2), (0, 1, 2)])
    assert multiplier(3, target, active) == F(3, 4)
    capped = uniform([(0, 2)] * 2 + [(1, 2)] * 2 + [(0, 1)] + [(0,)] * 5)
    assert multiplier(3, target, capped) == F(5, 2)


def check_quartet_links():
    """Independently enumerate every residual graph on at most five systems."""
    for n in range(2, 6):
        vertices = range(n)
        all_edges = list(subsets(vertices, 2))
        domains = [d for j in range(2, n + 1) for d in subsets(vertices, j)]
        for b in range(2, n + 1):
            q, r = divmod(n, b - 1)
            expected = (b - 1) * comb(q, 2) + q * r
            found = False
            for size in range(expected + 1):
                for edges in combinations(all_edges, size):
                    counts = {d: sum(e <= d for e in edges) for d in domains}
                    if any(count == 0 and len(d) == b for d, count in counts.items()):
                        continue
                    assert size == expected
                    assert all(c * comb(n, b) >= size * comb(len(d), b)
                               for d, c in counts.items())
                    found = True
            assert found


if __name__ == "__main__":
    check_witness()
    comparisons = check_primal()
    check_designs()
    check_mean_budget()
    check_quartet_links()
    print(f"PASS: {comparisons} exhaustive panel comparisons, event witnesses, "
          "audit designs, mean budgets, and small quartet links")
