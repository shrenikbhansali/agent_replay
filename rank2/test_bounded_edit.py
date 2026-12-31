"""Small synthetic stress tests. No panel imports."""
from fractions import Fraction
from itertools import product
import json
from math import ldexp, lcm
import random
import unittest

from rank2.bounded_edit import (GRIDS, Frontier, Judge, Row, analyze, solve, swap_path)


def brute_action(y, original, slot, value):
    if value == original[slot]:
        return None
    new = list(original)
    new[slot] = value
    if any((x == original[slot]) != (new[i] == value) for i, x in enumerate(original)):
        return None

    def matrix(s):
        return [[(u > v) - (u < v) for v, g in zip(s, y) if not g]
                for u, h in zip(s, y) if h]

    def top(s):
        winners = [g for v, g in zip(s, y) if v == max(s)]
        return Fraction(sum(winners), len(winners))

    a, b = matrix(original), matrix(new)
    d = [[v-u for u, v in zip(old, row)] for old, row in zip(a, b)]
    if any(x-row[0]-d[0][j]+d[0][0] for row in d for j, x in enumerate(row)):
        return None
    shift = sum(map(sum, d)) // 2
    if not shift:
        return None
    return shift, (top(new)-top(original))*lcm(*range(1, len(y)+1))


def demo():
    y = [[1, 1, 0, 0]]*2
    groups = ['a', 'a']
    first = Judge(y, [[0, -1, 2, 1], [4, 3, 1, 0]], groups)
    second = Judge(y, [[2, 2, 2, 0]]*2, groups)
    return first, second


class GridTest(unittest.TestCase):
    def test_ieee(self):
        for g in GRIDS:
            one = 1 << (g.precision-1)
            for code in [0, 1, -1, one-1, one, one+1, -one, g.limit, -g.limit]:
                self.assertEqual(g.code(g.value(code)), code)
            self.assertIsNone(g.value(g.limit+1))
            self.assertEqual(g.value(g.code(1.)+1), 1.+ldexp(1., 1-g.precision))
            self.assertEqual(g.value(g.code(-1.)+1), -1.+ldexp(1., -g.precision))
        self.assertEqual(GRIDS[0].value(-1), -ldexp(1., -133))
        self.assertIsNone(GRIDS[0].code(1+2**-8))
        self.assertIsNone(GRIDS[1].code(2**17))
        self.assertIsNone(GRIDS[2].code(2**-150))

    def test_skip_occupied_level(self):
        # An upward pass must clear both failures, and cannot create a same-grade tie.
        scores = [[0., 1.+2**-7, 1., .5]]
        j = Judge([[1, 1, 0, 0]], scores, ['x'])
        option, = [x for x in j.choices['grid'] if x.move.slot == 0]
        self.assertEqual(option.target, 1.+2**-6)
        self.assertFalse(any(x.move.slot == 0 for x in j.choices['observed']))


class ActionTest(unittest.TestCase):
    def test_every_small_movement(self):
        for t in (2, 3, 4):
            for y in product(range(2), repeat=t):
                if not 0 < sum(y) < t:
                    continue
                for scores in product(range(3), repeat=t):
                    row = Row(0, y, scores, 'x')
                    reached = set()
                    for i, v in product(range(t), (-1, 0, .5, 1, 1.5, 2, 3)):
                        true = brute_action(y, scores, i, v)
                        valid = [m for m in row.moves if m.slot == i and m.inside(v)
                                 and v not in row.count]
                        if true is not None:
                            move, = valid
                            reached.add(move)
                            self.assertEqual((move.shift, move.gain), true)
                        else:
                            self.assertFalse(valid)
                    self.assertEqual(reached, set(row.moves))

    def test_singleton_partial_crossings(self):
        j = Judge([[1, 0, 0, 0]]*2, [[2, 3, 3, 0], [2, 3, 1, 0]], ['a']*2)
        first, = [x for x in j.choices['grid'] if x.move.row == 0 and x.move.shift == 2]
        second, = [x for x in j.choices['grid'] if x.move.row == 1 and x.move.shift == -2]
        self.assertFalse(first.move.full or second.move.full)
        self.assertEqual(j.check((first, second), 'grid'), j.scale)
        with self.assertRaisesRegex(ValueError, 'nonzero'):
            j.check((first,), 'grid')

    def test_stratum(self):
        first, _ = demo()
        single = Judge([r.y for r in first.rows], [r.s for r in first.rows], ['a', 'b'])
        self.assertEqual(Frontier(single, 'grid', 'ratio').bounds()[1].gain, 0)
        self.assertEqual(Frontier(first, 'grid', 'ratio').bounds()[1].gain, first.scale)


class SolverTest(unittest.TestCase):
    def test_exact_lexicographic_dp(self):
        rng = random.Random(7324)
        for _ in range(32):
            y = rng.choice([[1, 1, 0, 0], [1, 0, 0, 0], [1, 1, 1, 0]])
            j = Judge([y]*4, [[rng.randrange(6) for _ in y] for _ in range(4)], ['a']*4)
            for domain in ('grid', 'observed'):
                cap = rng.choice([Fraction(1, 2), 1, 2, 3])
                items = [x for x in j.choices[domain] if x.ratio <= cap]
                rows = [[None]+[x for x in items if x.move.row == i] for i in range(4)]
                feasible = []
                for plan in product(*rows):
                    if not sum(x.move.shift for x in plan if x):
                        feasible.append((sum(x.move.gain for x in plan if x),
                                         sum(x is not None for x in plan)))
                low = min(feasible)
                high = max(feasible, key=lambda a: (a[0], -a[1]))
                for engine in ('python', 'numpy'):
                    ends = solve(items, trace=True, engine=engine)
                    for b, (gain, count) in zip(ends, (low, high)):
                        self.assertEqual((b.gain, b.edits), (gain, count))
                        self.assertEqual(j.check(b.picks, domain), gain)

    def test_strict_boundary_and_discrete_onsets(self):
        j, other = demo()
        cap = Fraction(3, 4)
        real = Frontier(j, 'real', 'ratio')
        grid = Frontier(j, 'grid', 'ratio')
        self.assertEqual(real.bounds(cap)[1].gain, 0)
        self.assertEqual(real.bounds(cap, event=True)[1].gain, j.scale)
        self.assertEqual(grid.bounds(cap)[1].gain, 0)
        self.assertEqual(grid.bounds(cap+Fraction(1, 2**135))[1].gain, j.scale)
        report, proofs = analyze([j, other])
        json.dumps([report, proofs], allow_nan=False)
        front = report['front']
        self.assertTrue(front['real_ratio']['first_new']['open'])
        self.assertEqual(front['real_ratio']['first_new']['exact'], '3/4')
        self.assertEqual(Fraction(front['grid_ratio']['first_new']['exact']),
                         cap+Fraction(1, 2**135))
        self.assertEqual(front['observed_ratio']['first_new']['exact'], '1')
        self.assertEqual(front['observed_ratio']['first_new']['witness']['edited'], 2)
        self.assertIn('observed_ratio', proofs)
        self.assertEqual(front['observed_ratio']['first_one_judge']['exact'], '1')
        self.assertEqual(len(proofs['observed_ratio_one_judge']), 1)

    def test_matched_score_exchange(self):
        j, _ = demo()
        weak, strong = swap_path(j, [1, Fraction(4, 3)])
        self.assertEqual(weak[1].gain, 0)
        self.assertEqual(strong[1].gain, j.scale)
        x, z = strong[1].picks
        self.assertEqual(x.target, z.move.old)
        self.assertEqual(z.target, x.move.old)

    def test_cdf_is_invariant(self):
        j, _ = demo()
        transformed = Judge([r.y for r in j.rows], [[v**3 for v in r.s] for r in j.rows],
                            ['a']*2)
        def values(model):
            return [(x.move.slot, x.move.shift, x.move.gain, x.cdf) for x in model.choices['observed']]
        self.assertEqual(values(j), values(transformed))

    def test_frozen_and_homogeneous(self):
        y = [[0, 0, 0], [1, 1, 1], [0, 1, 0]]
        a = Judge(y, [[2]*3]*3, ['a']*3)
        report, proofs = analyze([a, a])
        self.assertFalse(proofs)
        self.assertEqual(report['base'], [4/9, 4/9])
        self.assertFalse(report['front']['real_ratio']['first_new'])


if __name__ == '__main__':
    unittest.main()
