"""Independent tiny, exact synthetic checks for transport.md.

Run from the repository root with python3 -B -m rank2.transport_examples.
The verifier enumerates actual menus. It is deliberately unsuitable for data.
Only Python's standard library is used. All tests are deterministic.
"""
from collections import defaultdict
from fractions import Fraction as Q
from itertools import combinations, permutations, product
from math import comb, gcd
from random import Random
import unittest


def top(row, menu):
    high = max(row[s] for s in menu)
    return tuple(s for s in menu if row[s] == high)


def fractions(count, denominator):
    return tuple(Q(x, denominator) for x in count)


def stats(y, z, k):
    """Equal item weights, direct uniform top ties and all comparison events."""
    n, t = len(y), len(y[0])
    size = n * comb(t, k)
    q, value, oracle = [Q(0)] * t, Q(0), Q(0)
    events = defaultdict(Q)
    for i, (grades, scores) in enumerate(zip(y, z)):
        for menu in combinations(range(t), k):
            selected = top(scores, menu)
            mass = Q(1, size * len(selected))
            oracle += Q(max(grades[s] for s in menu), size)
            for s in selected:
                q[s] += mass
                value += mass * grades[s]
                for u in menu:
                    if s != u:
                        events[i, s, u] += mass
    return tuple(q), value, oracle, events


def assignment(y, q, k, compressed=False):
    """Exact primal by enumerating assignments of integer mass units.

    For menus, scaling to integral demands suffices by transportation
    integrality. For compressed nodes a cap of a units can be represented by
    a copies of a top-r choice. Integral counts <= a summing to a*r can be
    split this way by taking the r largest remaining counts at each step.
    No prices or cycle assumptions enter.
    """
    n, t = len(y), len(y[0])
    base = n * comb(t, k)
    scale = 1
    for v in q:
        d = (v * base).denominator
        scale = scale * d // gcd(scale, d)
    total = base * scale
    demand = tuple(int(v * total) for v in q)
    zero = (0,) * t
    dp = {zero: 0}
    for row in y:
        if compressed:
            blocks = [(comb(t - r - 1, k - 2), combinations(range(t), r))
                      for r in range(1, t - k + 2)]
        else:
            blocks = [(1, tuple((s,) for s in menu))
                      for menu in combinations(range(t), k)]
        for multiplicity, columns in blocks:
            choices = [(col, sum(row[s] for s in col)) for col in columns]
            for _ in range(multiplicity * scale):
                nxt = {}
                for used, payoff in dp.items():
                    for col, reward in choices:
                        if any(used[s] >= demand[s] for s in col):
                            continue
                        after = list(used)
                        for s in col:
                            after[s] += 1
                        key = tuple(after)
                        val = payoff + reward
                        if key not in nxt or val > nxt[key]:
                            nxt[key] = val
                dp = nxt
    return Q(dp[demand], total)


def price_upper(y, q, k, limit=None):
    """Enumerate integer prices and evaluate the rank-sorting dual."""
    n, t = len(y), len(y[0])
    if limit is None:
        limit = (t - k + 1) * max(max(row) - min(row) for row in y)
    raw = [comb(t - r - 1, k - 1) for r in range(t)]
    def value(p):
        adj = [sorted((a - b for a, b in zip(row, p)), reverse=True)
               for row in y]
        support = sum(a * w for row in adj for a, w in zip(row, raw))
        return Q(support, n * comb(t, k)) + sum(a * b for a, b in zip(q, p))
    return min(value(p) for p in product(range(limit + 1), repeat=t)
               if min(p) == 0)


def cycle_bounds(y, events):
    """Enumerate all simple cycles, their witnesses and the exact repair."""
    t = len(y[0])
    arcs = {}
    for (i, s, u), mass in events.items():
        label = (y[i][u] - y[i][s], mass)
        if (s, u) not in arcs or arcs[s, u] < label:
            arcs[s, u] = label
    lower, rho = Q(0), Q(0)
    for r in range(2, t + 1):
        for ids in combinations(range(t), r):
            for suffix in permutations(ids[1:]):
                nodes = (ids[0],) + suffix
                edges = list(zip(nodes, nodes[1:] + nodes[:1]))
                if all(e in arcs for e in edges):
                    gain = sum(arcs[e][0] for e in edges)
                    amount = min(arcs[e][1] for e in edges)
                    lower = max(lower, gain * amount)
                    rho = max(rho, Q(gain, r))
    # Independently check a supporting potential and shared perturbations.
    p = [Q(0)] * t
    for _ in range(t - 1):
        for (s, u), (gap, _) in arcs.items():
            p[u] = max(p[u], p[s] + gap - rho)
    for (s, u), (gap, _) in arcs.items():
        if p[u] - p[s] < gap - rho:
            raise AssertionError("infeasible cycle price")
    for i, row in enumerate(y):
        z = [v - a for v, a in zip(row, p)]
        fixed = [max([z[s]] + [z[u] for u in range(t)
                     if (i, s, u) in events]) - rho / 2 for s in range(t)]
        if max(abs(a - b) for a, b in zip(fixed, z)) > rho / 2:
            raise AssertionError("repair exceeds claimed radius")
        for j, s, u in events:
            if j == i and fixed[s] < fixed[u]:
                raise AssertionError("repair leaves a violating witness")
    return lower, rho


def rotated(values):
    return [values[i:] + values[:i] for i in range(len(values))]


def means(y):
    return tuple(Q(sum(col), len(y)) for col in zip(*y))


def assign_grades(y, z):
    """Use strict priority by index, including inside same-grade ties."""
    x = []
    for row, scores in zip(y, z):
        order = sorted(range(len(row)), key=lambda s: -scores[s])
        placed = [None] * len(row)
        for s, grade in zip(order, sorted(row, reverse=True)):
            placed[s] = grade
        x.append(placed)
    return x


def tv(a, b):
    return sum((abs(x - y) for x, y in zip(a, b)), Q(0)) / 2


def distance(y, x):
    return sum(tv(a, b) for a, b in zip(y, x)) / len(y)


class TransportTests(unittest.TestCase):
    def verify(self, y, z):
        t = len(y[0])
        losses = {}
        for k in range(2, t + 1):
            q, value, oracle, events = stats(y, z, k)
            ceiling = assignment(y, q, k)
            self.assertEqual(ceiling, assignment(y, q, k, compressed=True))
            self.assertEqual(ceiling, price_upper(y, q, k))
            lower, rho = cycle_bounds(y, events)
            gap = ceiling - value
            self.assertLessEqual(lower, gap)
            self.assertLessEqual(gap, rho)
            self.assertLessEqual(ceiling, oracle)
            self.assertEqual(lower > 0, gap > 0)
            self.assertEqual(rho > 0, gap > 0)
            losses[k] = (gap, oracle - ceiling, lower, rho)
        for k, m in combinations(range(2, t + 1), 2):
            left = losses[m][0] * comb(k, 2)
            right = losses[k][0] * comb(m, 2)
            self.assertLessEqual(left, right)
            self.assertLessEqual(sum(losses[m][:2]) * comb(k, 2),
                                 sum(losses[k][:2]) * comb(m, 2))
        return losses

    def test_strict_and_tied_sharp_cycle(self):
        for t in (2, 3, 4):
            y = rotated([0, 1] + [0] * (t - 2))
            for tied in (False, True):
                score = list(range(t, 0, -1))
                if tied:
                    score[1] = score[0]
                result = self.verify(y, rotated(score))
                for k, entry in result.items():
                    exact = Q(comb(k, 2), comb(t, 2) * (1 + tied))
                    self.assertEqual(entry, (exact, 0, exact, 1))

    def test_tail_loss_disappears(self):
        y = rotated([1, 1, 0, 1])
        result = self.verify(y, rotated([4, 3, 2, 1]))
        self.assertEqual(result[2][0], Q(1, 6))
        for k in (3, 4):
            self.assertEqual(result[k], (0, 0, 0, 0))

    def test_tiny_arbitrary_grades_and_ties(self):
        rng = Random(52873)
        for _ in range(24):
            y = [[rng.randrange(-2, 3) for _ in range(3)] for _ in range(2)]
            z = [[rng.randrange(3) for _ in range(3)] for _ in range(2)]
            self.verify(y, z)
        # Full-width nontrivial cycle mean 3/2.
        self.assertEqual(self.verify([[0, 2], [1, 0]],
                                     [[1, 0], [0, 1]])[2][3], Q(3, 2))

    def test_nested_prices_and_sensitivity(self):
        for t in (3, 4):
            y = [[int(s == i + 1) for s in range(t)] for i in range(t - 1)]
            for k in range(2, t + 1):
                d = t - k + 1
                q = fractions([comb(t - r - 1, k - 1)
                               for r in range(t)], comb(t, k))
                new = list(q)
                eps = Q(1, (t - 1) * comb(t, k))
                new[0] -= eps
                new[d] += eps
                old = assignment(y, q, k)
                self.assertEqual(assignment(y, new, k), old + d * eps)
                self.assertEqual(price_upper(y, q, k), old)
                self.assertGreater(price_upper(y, q, k, d - 1), old)
                if (t, k) == (3, 2):
                    self.assertEqual(old, Q(1, 6))
                    self.assertEqual(price_upper(y, q, k, 1), Q(1, 3))

    def test_pair_shares_hide_full_width_cost(self):
        t = 6
        y, z = [], []
        for r in range(3):
            # First group takes ranks 1, 5 and 6. Sole good is rank 2.
            a, b = rotated([0, 1, 2])[r], rotated([3, 4, 5])[r]
            order = [a[0]] + b + a[1:]
            y.append([int(s == b[0]) for s in range(t)])
            z.append([-order.index(s) for s in range(t)])
        q2, value, oracle, _ = stats(y, z, 2)
        self.assertEqual(q2, stats(y, y, 2)[0])
        self.assertEqual(oracle - value, Q(1, 15))
        q, value, oracle, _ = stats(y, z, t)
        self.assertEqual((value, oracle, sum(q[3:])), (0, 1, 0))

    def test_offset_movement(self):
        for t in (3, 5):
            y, z = [], []
            for i in range(t - 1):
                y.append([int(s == i + 1) for s in range(t)])
                z.append([1 if s == i else 0 if s == i + 1 else -4 * t * (s + 1)
                          for s in range(t)])
            after = [[v + 2 * s for s, v in enumerate(row)] for row in z]
            for k in range(2, t + 1):
                q, value = stats(y, z, k)[:2]
                qq, new = stats(y, after, k)[:2]
                self.assertEqual(new - value, Q(comb(k, 2), comb(t, 2)))
                self.assertEqual((t - 1) * tv(q, qq), new - value)

    def test_telescope_and_misspecification(self):
        for t in (3, 5):
            main = [[int(s <= i) for s in range(t)] for i in range(t - 1)]
            corrected = [[0 if s == i else 3 if s == i + 1 else 2 if s < i else 1
                          for s in range(t)] for i in range(t - 1)]
            for mode in ("open", "closed", "inactive"):
                y, z = list(main), list(corrected)
                if mode == "closed":
                    y.append([0] * (t - 1) + [1])
                    z.append([4 * v for v in reversed(range(t))])
                if mode == "inactive":
                    y.append([0] + [1] * (t - 1))
                    z.append([0] + [4 * (t + 1)] * (t - 2) + [-4])
                raw = [[a - 4 * s for s, a in enumerate(row)] for row in z]
                x = assign_grades(y, z)
                self.assertEqual(distance(y, x), 1)
                self.assertEqual(tv(means(y), means(x)),
                                 Q(1, t - 1) if mode == "open" else 0)
                self.assertEqual(distance(y, assign_grades(y, raw)),
                                 0 if mode == "open" else Q(1, t))
                for k in range(2, t + 1):
                    _, v, o, _ = stats(y, z, k)
                    if mode != "inactive":
                        self.assertEqual(o - v, Q(k, t))
                    elif k >= 3:
                        self.assertEqual(o - v, Q((t - 1) * k, t * t))
                        self.assertEqual(stats(y, raw, k)[1], o)

    def test_multiple_worlds_minimax(self):
        for t, count in ((4, 2), (5, 3), (7, 4)):
            n, m = t - count + 1, 2 * count * t + 2
            z = [[-(s - i) ** 2 for s in range(t)] for i in range(n)]
            for h in range(count - 1):
                z.append([-m - 1 if s == h else -m if s == n + h else 0
                          for s in range(t)])
            panels = []
            for j in range(count):
                y = [[int(s == i + j) for s in range(t)] for i in range(n)]
                for h in range(count - 1):
                    bad = h if h >= j else n + h
                    y.append([int(s != bad) for s in range(t)])
                panels.append(y)
                self.assertEqual(means(y), means(panels[0]))
                self.assertEqual(list(map(sorted, y)), list(map(sorted, panels[0])))
                adjusted = [[a + 2 * j * s for s, a in enumerate(row)] for row in z]
                self.assertEqual(distance(y, assign_grades(y, adjusted)), Q(j, t))
                for k in range(3, t + 1):
                    _, got, oracle, _ = stats(y, adjusted, k)
                    self.assertEqual(got, oracle)
            # Best response to the uniform prior is a rowwise posterior rank.
            posterior = [[sum(y[i][s] for y in panels) for s in range(t)]
                         for i in range(t)]
            for k in range(3, t + 1):
                regret = []
                for y in panels:
                    _, value, oracle, _ = stats(y, posterior, k)
                    regret.append(oracle - value)
                self.assertEqual(len(set(regret)), 1)
                hit = 1 - Q(comb(t - count, k), comb(t, k))
                self.assertEqual(regret[0], Q(n, t) * (Q(k, t) - hit / count))

    def test_single_swap_paths(self):
        """Enumerate all binary matrices with the given row counts."""
        rng = Random(819)
        t = 4
        for counts in ((1, 1, 1, 1), (2, 3, 2, 1), (1, 2, 3, 1)):
            n = len(counts)
            z = [[rng.randrange(-4, 5) * 2 ** (n * t) + 2 ** (i * t + s)
                  for s in range(t)] for i in range(n)]
            opt = {}
            for rows in product(*(combinations(range(t), h) for h in counts)):
                key = tuple(sum(s in row for row in rows) for s in range(t))
                value = sum(z[i][s] for i, row in enumerate(rows) for s in row)
                if key not in opt or value > opt[key][0]:
                    opt[key] = value, rows
            base_counts = max(opt, key=lambda key: min(key))
            value0, base = opt[base_counts]
            graph = [[] for _ in range(t + n)]
            for i in range(n):
                for s in range(t):
                    if s in base[i]:
                        graph[s].append((t + i, z[i][s]))
                    else:
                        graph[t + i].append((s, -z[i][s]))
            paths = {}

            def visit(walk, cost):
                first, last = walk[0], walk[-1]
                if (first, last) not in paths or cost < paths[first, last][0]:
                    paths[first, last] = (cost, walk)
                for nxt, length in graph[last]:
                    if nxt not in walk:
                        visit(walk + (nxt,), cost + length)

            for node in range(n + t):
                visit((node,), 0)
            hops = [(s, t + i, u) for i in range(n) for s in base[i]
                    for u in range(t) if u not in base[i]]
            w = [1] * n
            # Integer-scaled Neumann iteration with the same ordering.
            factor = 5 * t + 1
            scale = 1
            for _ in range(200):
                strength, budget = [[0] * t for _ in counts], [t * v for v in w]
                for s, row, u in hops:
                    a = sum(w[j] for j in range(n) if (s, t + j) in paths
                            and paths[s, t + j][1][:3] == (s, row, u))
                    b = sum(w[j] for j in range(n) if (t + j, u) in paths
                            and paths[t + j, u][1][-3:] == (s, row, u))
                    i = row - t
                    for e in (s, u):
                        strength[i][e] = max(strength[i][e], w[i] + a + b)
                    budget[i] += 2 * (a + b)
                self.assertLessEqual(sum(budget), 5 * t * sum(w))
                if all(b < factor * v for b, v in zip(budget, w)):
                    break
                scale *= factor
                w = [scale + b for b in budget]
            else:
                self.fail("weight iteration did not terminate")
            ordering = []
            for i in range(n):
                def key(s):
                    if s in base[i]:
                        return (0, strength[i][s])
                    return (1, -strength[i][s])
                ordering.append(sorted(range(t), key=key))
            checked = 0
            for demands, (value, predicted) in opt.items():
                if sum(abs(x - y) for x, y in zip(demands, base_counts)) != 2:
                    continue
                s = next(a for a in range(t) if base_counts[a] > demands[a])
                u = next(a for a in range(t) if base_counts[a] < demands[a])
                cost, walk = paths[s, u]
                self.assertEqual(cost, value0 - value)
                realized = list(map(set, base))
                for pos in range(1, len(walk), 2):
                    i = walk[pos] - t
                    realized[i].remove(walk[pos - 1])
                    realized[i].add(walk[pos + 1])
                self.assertEqual(realized, list(map(set, predicted)))
                cumulative = sum(w[node - t] for node in walk if node >= t)
                wrong = 0
                for i in range(n):
                    loss = sum(a not in realized[i] and b in realized[i]
                               for a, b in combinations(ordering[i], 2))
                    wrong += loss
                    self.assertLessEqual(loss * cumulative, budget[i])
                self.assertLessEqual(wrong, 5 * t)
                checked += 1
            self.assertGreater(checked, 2)

    def test_missing_share_column(self):
        for t in range(2, 9):
            for m in range(2, t + 1):
                v = [(-1) ** (m - 1 - h) * comb(m - 1, h)
                     if h < m else 0 for h in reversed(range(t))]
                peak = max(map(abs, v))
                z = fractions(v, peak)
                split = t // 2
                u = (Q(1, split),) * split + (Q(-1, t - split),) * (t - split)
                change = [[a * b for b in z] for a in u]
                positive = [[max(0, x) for x in row] for row in change]
                self.assertTrue(all(sum(row) <= 1 for row in positive))
                self.assertTrue(all(sum(col) <= 1 for col in zip(*positive)))
                self.assertEqual(sum(z), 0)
                for k in range(1, t + 1):
                    weights = fractions([comb(h, k - 1)
                                         for h in reversed(range(t))], comb(t, k))
                    diff = [sum(a * b for a, b in zip(row, weights))
                            for row in change]
                    self.assertEqual(tv(diff, [0] * t),
                                     Q(1, peak * comb(t, m)) if k == m else 0)

    def test_scalar_offset_chain(self):
        """Every possible three-set order with the required exit property."""
        def before(a, b):
            return a == b or max(a - b) < min(b - a)

        for t in range(2, 7):
            for g in range(1, t):
                choices = list(map(frozenset, combinations(range(t), g)))
                for a, b in permutations(choices, 2):
                    if not before(a, b):
                        continue
                    c = max(a - b)
                    energy = sum(b) - sum(a)
                    order = sorted(range(t), key=lambda s: (
                        s not in a, abs(2 * s - 2 * c - 1) * (-1 if s in a else 1)))
                    for active in choices:
                        if not (before(a, active) and before(active, b)):
                            continue
                        h = len(active - a)
                        twice = sum(abs(2 * s - 2 * c - 1) for s in active ^ a)
                        self.assertLessEqual(twice, 4 * energy - 2 * h)
                        loss = sum(x not in active and y in active
                                   for x, y in combinations(order, 2))
                        self.assertLessEqual(loss, 4 * energy)

    def test_two_world_block_lower(self):
        for t, g, k in ((6, 1, 6), (18, 2, 2), (25, 2, 3)):
            b = t // g
            group = [s // g + 1 if s < g * b else 0 for s in range(t)]
            z = [[-(v - i) ** 2 if v else -4 * t for v in group]
                 for i in range(1, b)]
            z.append([-4 * t - 1 if v == 1 else -4 * t if v == b else 0
                      for v in group])
            panels = []
            for world in range(2):
                y = [[int(v == i + world) for v in group] for i in range(1, b)]
                y.append([int(v != (1 if world == 0 else b)) for v in group])
                panels.append(y)
                adjusted = [[a + 2 * world * v for a, v in zip(row, group)]
                            for row in z]
                self.assertEqual(distance(y, assign_grades(y, adjusted)),
                                 Q(world * g, b))
            self.assertEqual(means(panels[0]), means(panels[1]))
            exactly = 0
            for menu in combinations(range(t), k):
                selected = [group[s] for s in menu]
                exactly += selected.count(1) == selected.count(2) == 1
            self.assertEqual(exactly, g * g * comb(t - 2 * g, k - 2))
            self.assertGreaterEqual(Q(exactly, comb(t, k)),
                                    Q(g * g * comb(k, 2), 2 * comb(t, 2)))

    def test_uniform_tie_price_faces(self):
        """A fixed T=3 mixed-width price search, including tie faces."""
        for score in ([[0, 0, 0]], [[0, 1, 1], [1, 0, 2]], [[2, 0, 1], [0, 1, 2]]):
            # At widths two and three, equal mixing gives weights (5,1,0)/6.
            # Price differences live on integer pairwise threshold lines.
            # The bounded grid visits interior cells, open line pieces and vertices.
            def summaries(price):
                scaled = [[3 * a - b for a, b in zip(row, price)] for row in score]
                h = sum(5 * topv + mid for topv, mid, _ in
                        (sorted(row, reverse=True) for row in scaled))
                q2 = stats(score, scaled, 2)[0]
                q3 = stats(score, scaled, 3)[0]
                return (q2, q3), h

            bases = {}
            values = {}
            for a, b in product(range(-11, 12), repeat=2):
                point = (a, b, 0)
                profile, support = summaries(point)
                values[point] = support
                mixed = tuple((u + v) / 2 for u, v in zip(*profile))
                if mixed in bases:
                    self.assertEqual(bases[mixed], profile)
                bases[mixed] = profile
            for mixed, profile in bases.items():
                coef = tuple(int(6 * len(score) * 6 * u) for u in mixed)
                costs = {p: 6 * h + sum(a * b for a, b in zip(p, coef))
                         for p, h in values.items()}
                best = min(costs.values())
                minimizers = [p for p, cost in costs.items() if cost == best]
                center = means(minimizers)
                self.assertEqual(summaries(center)[0], profile)

    def test_calibration_direction_bank(self):
        rng = Random(971)
        for t in (4, 7, 13):
            for _ in range(12):
                g = rng.randrange(1, t)
                families = []
                for _ in range(3):
                    direction = rng.sample(range(t), t)
                    base = [rng.randrange(20) * t + s for s in range(t)]
                    history = []
                    for beta in range(-3, 4):
                        ranking = sorted(range(t), key=lambda s:
                                         -(base[s] + beta * t * direction[s]))
                        history.append(set(ranking[:g]))
                    a, b = history[0], history[-1]
                    cut = max((direction[s] for s in a - b), default=0)
                    e = sum(direction[s] for s in b) - sum(direction[s] for s in a)
                    families.append((history, direction, cut, e))
                reference = families[0][0][0]
                keys = [t + 1] * t
                for history, direction, cut, _ in families:
                    flipped = reference ^ history[0]
                    for s in range(t):
                        keys[s] = min(keys[s],
                                      (abs(2 * direction[s] - 2 * cut - 1) + 1) // 2)
                        if s in flipped:
                            keys[s] = min(keys[s], len(flipped) // 2)
                order = sorted(range(t), key=lambda s:
                               (s not in reference, -keys[s] if s in reference else keys[s]))
                for history, direction, cut, energy in families:
                    h = len(reference - history[0])
                    for active in history:
                        burden = sum(keys[s] for s in reference ^ active)
                        self.assertLessEqual(burden, 2 * (h * h + energy))
                        loss = sum(u not in active and v in active
                                   for u, v in combinations(order, 2))
                        self.assertLessEqual(loss, 4 * len(families) * burden)

    def test_joint_ceiling_example(self):
        y = [[0, 0, 1, 1], [0, 1, 0, 0]]
        p, q = [4, 3, 2, 1], [1, 4, 3, 2]
        for k in (2, 4):
            shares, v1 = stats(y, [p, q], k)[:2]
            q0, v0 = stats(y, [q, p], k)[:2]
            self.assertEqual(shares, q0)
            self.assertEqual((v0, v1), (Q(5, 12), Q(1, 3)) if k == 2
                             else (0, Q(1, 2)))
            self.assertEqual(assignment(y, shares, k), Q(1, 2))


if __name__ == "__main__":
    unittest.main()
