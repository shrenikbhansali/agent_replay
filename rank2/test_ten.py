"""Small independent checks for ordered-box grid search and certificate replay."""
from copy import deepcopy
from fractions import Fraction as Q
from itertools import combinations
from unittest import TestCase, main

from rank2.shape import intervals, verify as verify_shape
from rank2.ten import (Checker, cover, initial, kernel, nearest, perturb, radius,
                       simple, split, verify)
from rank2.ten_search import Search
from rank2.ten_exact import generate, verify_optimum

EPS = Q(1, 20000)
P = Q(1, 2)


def exact(t, nodes, noise, targets=None):
    span = {1: (P, P), **{s: (P-noise, P+noise) for s in nodes}}
    proof = intervals(t, span, cap=None, targets=targets)
    bounds = verify_shape(t, span, None, proof)
    return {k: hi-P for k, (_, hi) in bounds.items()}


class OrderedBoxes(TestCase):
    def test_splits_partition_grids(self):
        t, m = 8, 3
        todo = [(initial(t, m), list(combinations(range(2, t+1), m)))]
        count = 0
        while todo:
            box, grids = todo.pop()
            a, b = box
            self.assertEqual(cover(box), tuple(sorted(set().union(*grids))))
            self.assertEqual(a, min(grids))
            self.assertEqual(b, max(grids))
            if a == b:
                count += 1
                continue
            j = next(i for i in range(m) if a[i] < b[i])
            v = (a[j]+b[j])//2
            left, right = split(box, j, v)
            todo.append((left, [s for s in grids if s[j] <= v]))
            todo.append((right, [s for s in grids if s[j] > v]))
        self.assertEqual(count, 35)

    def test_noiseless_monotonicity_and_mixed_bound(self):
        t = 6
        grids = list(combinations(range(2, t+1), 2))
        clean = {s: exact(t, s, 0) for s in grids}
        noisy = {s: exact(t, s, EPS) for s in grids}
        h = [100, [1, 0, 2, -3, -4, 4]]
        for s in grids:
            for k in range(2, t+1):
                if k in s:
                    continue
                self.assertLessEqual(simple(t, k, EPS, clean[s][k]), noisy[s][k])
                self.assertLessEqual(perturb(t, s, EPS, h, k, clean[s][k]), noisy[s][k])
                for u in grids:
                    if all(a <= b < k or k < b <= a for a, b in zip(s, u)):
                        self.assertLessEqual(clean[u][k], clean[s][k])

    def test_order_can_reverse_with_noise(self):
        # Moving the observation at 5 to 6 moves it closer to target 11.
        t = 15
        far = sorted(set(range(2, t+1))-{6, 11})
        near = sorted(set(range(2, t+1))-{5, 11})
        self.assertEqual(exact(t, far, EPS, [11])[11], Q(28624961, 260988000000))
        self.assertEqual(exact(t, near, EPS, [11])[11], Q(34775239, 316725500000))
        self.assertGreater(Q(34775239, 316725500000), Q(28624961, 260988000000))

    def test_replay_and_tampering(self):
        t, m = 6, 2
        tree = Search(t, m, EPS, Q(1, 2000)).solve(initial(t, m))
        record = dict(t=t, m=m, noise=str(EPS), target='1/2000', tree=tree)
        summary = verify(record)
        worst = min(max(exact(t, s, EPS).values()) for s in combinations(range(2, t+1), m))
        self.assertLessEqual(Q(summary['lower']), worst)
        with self.assertRaises(ValueError):
            verify(dict(record, target='49/100'))
        bad = deepcopy(record)
        bad['tree'][1] = 0
        with self.assertRaises(ValueError):
            verify(bad)
        bad = deepcopy(record)
        node = bad['tree']
        while len(node) == 4:
            node = node[2]
        node[1] = 1
        with self.assertRaises(ValueError):
            verify(bad)

    def test_global_optimum_improves_a_bad_seed(self):
        result = generate(6, 2, (4, 5), workers=1, depth=0, verbose=0)
        report = verify_optimum(result)
        brute = {s: max(exact(6, s, EPS).values()) for s in combinations(range(2, 7), 2)}
        self.assertEqual(Q(report['radius']), min(brute.values()))
        self.assertTrue(report['unique_certified'])
        self.assertEqual([tuple(report['nodes'])], [s for s in brute if brute[s] == min(brute.values())])
        bad = deepcopy(result)
        bad['coef']['2'] = {}
        with self.assertRaises(ValueError):
            verify_optimum(bad)
        with self.assertRaises(ValueError):
            verify_optimum(dict(result, radius='1/100'))

    def test_direct_and_kernel_witnesses(self):
        box = ((2, 3), (2, 3))
        nodes = nearest(box, 2)
        z = kernel(6, nodes, [0, 1, 2], 0b101000)
        self.assertEqual(radius(6, 2, z)+radius(6, 3, z), 0)
        self.assertGreater(radius(6, 6, z), 0)
        checker = Checker(6, 2, EPS, Q(1, 2000))
        h = [z[1], z[0]]
        checker.leaf(box, 2, 6, [], 0, h)
        checker.leaf(box, 2, 6, [0, 1, 2], 0b101000, [1, [0]*6])
        self.assertEqual(checker.stats['direct'], 1)
        self.assertEqual(checker.stats['mixed'], 1)
        with self.assertRaises(ValueError):
            checker.leaf(box, 2, 6, [], 0, [1, [1]*6])


if __name__ == '__main__':
    main()
