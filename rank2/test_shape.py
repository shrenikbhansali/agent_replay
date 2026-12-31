"""Small exact checks for shape.py. No archive, launcher or numerical solver."""
from copy import deepcopy
from fractions import Fraction as Q
from itertools import permutations, product
from json import dumps, loads
from math import comb
from random import Random
from unittest import TestCase, main

from rank2.shape import (_Inputs, _dual, _word_best, diagnose, full_list, intervals,
                         monotone_moments, variation, verify, verify_diagnosis)


def accuracy(x, k):
    t = len(x)
    return sum(a*comb(t-i-1, k-1) for i, a in enumerate(x))/Q(comb(t, k))


def exact(x, keys):
    return {k: (accuracy(x, k),)*2 for k in keys}


def run(t, span, cap, targets=None):
    proof = intervals(t, span, cap, targets)
    return verify(t, span, cap, loads(dumps(proof)))


def rises(word):
    return sum(a < b for a, b in zip(word, word[1:]))


def labeled_order(blocks, d):
    ids = [iter(range(2*d, 4*d)), iter(range(2*d))]
    return [next(ids[int(c)]) for c in blocks for _ in range(d)]


def wins(order, perm):
    pos = {item: i for i, item in enumerate(order)}
    return sum(pos[i] < pos[j] for i, j in enumerate(perm))


class Shape(TestCase):
    def test_binary_word_pricing(self):
        # Include negative intermediate charges used before dual feasibility.
        t = 5
        words = list(product([0, 1], repeat=t))
        for scores in product([-2, 0, 1], repeat=t):
            for cost, monotone in [(-1, False), (0, False), (1, False), (0, True)]:
                def gain(word):
                    return sum(a*b for a, b in zip(word, scores))-cost*rises(word)
                value, mask = _word_best(scores, cost, monotone)
                chosen = tuple(mask >> i & 1 for i in range(t))
                self.assertFalse(monotone and rises(chosen))
                self.assertEqual(value, gain(chosen))
                self.assertEqual(value, max(gain(w) for w in words if not monotone or not rises(w)))

    def test_flow_verifier_against_brute_force(self):
        t = 4
        span = {1: (0, 1), 3: (0, 1)}
        words = list(product([0, 1], repeat=t))
        for a, b, cap, sign in product([-1, Q(1, 2), 2], [-2, 1], [0, Q(1, 7), None], [-1, 1]):
            lam = Q(1, 4) if cap else Q(0)
            data = _Inputs(t, span, cap)
            proof = dict(coef={'1': str(a), '3': str(b)}, penalty=str(lam))
            upper = _dual(data, proof, k=2, sign=sign)
            support = max(sign*accuracy(w, 2)-a*accuracy(w, 1)-b*accuracy(w, 3)-lam*rises(w)
                          for w in words if cap != 0 or not rises(w))
            self.assertEqual(upper, support+max(0, a)+max(0, b)+lam*(cap or 0))

    def test_exact_all_moments_unique(self):
        for t in range(2, 6):
            for x in product([0, 1], repeat=t):
                sp = exact(x, range(1, t+1))
                v = rises(x)
                self.assertEqual(variation(x), v)
                d = loads(dumps(diagnose(t, sp)))
                self.assertEqual(verify_diagnosis(t, sp, d), v)
                self.assertEqual(run(t, sp, v, range(1, t+1)), sp)
                if v:
                    self.assertFalse(run(t, sp, v-Q(1, 2)))

    def test_detection_and_inconsistent_reports(self):
        # For T=4, F2-F1 >= -V/3. The profile (.25,.25,.75,.75) gives equality.
        sp = {1: (0.5, 0.5), 2: ('1/3', '1/3')}
        d = diagnose(4, sp)
        self.assertEqual(verify_diagnosis(4, sp, d), Q(1, 2))
        self.assertTrue(run(4, sp, Q(1, 2)))
        p = intervals(4, sp, 0)
        self.assertFalse(verify(4, sp, 0, p))
        self.assertGreater(Q(p['relaxation_lower']), 0)
        inconsistent = {1: (0, 0), 2: (1, 1)}
        self.assertIsNone(verify_diagnosis(5, inconsistent, diagnose(5, inconsistent)))
        self.assertFalse(run(5, inconsistent, None))
        self.assertEqual(run(4, {}, 0), {k: (0, 1) for k in (2, 3, 4)})
        self.assertEqual(run(4, {'1': (-1, 2)}, None, [1]), {1: (0, 1)})

    def test_reject_modified_proofs_and_invalid_spans(self):
        sp = {1: (0.5, 0.5), 2: ('2/3', '2/3')}
        p = intervals(4, sp, 0, [4])
        self.assertEqual(verify(4, sp, 0, p)[4], (Q(2, 3), 1))
        for field in ('value', 'coef', 'profile', 'cap'):
            bad = deepcopy(p)
            if field == 'value':
                bad['bounds']['4'][0] = '3/4'
            if field == 'coef':
                bad['proofs']['4'][0]['coef'] = {}
            if field == 'profile':
                bad['profiles'][0][1][0] = '-1'
            if field == 'cap':
                bad['cap'] = '1'
            with self.assertRaises(ValueError):
                verify(4, sp, 0, bad)
        failure = intervals(4, {1: (0, 0), 4: (1, 1)}, None)
        failure['dual']['coef'] = {}
        with self.assertRaises(ValueError):
            verify(4, {1: (0, 0), 4: (1, 1)}, None, failure)
        for invalid in ({0: (0, 1)}, {1: (1, 0)}, {1: (0, 0), '1': (0, 0)}):
            with self.assertRaises(ValueError):
                intervals(3, invalid)
        for targets in ([], [2, 2], [5]):
            with self.assertRaises(ValueError):
                intervals(4, {}, targets=targets)

    def test_rounded_and_widened_reports(self):
        t = 64
        x = [Q(t+1-i, t+2) for i in range(t)]
        x[33], x[34] = x[34], x[33]
        sp = exact(x, [1, 2])
        for k in (4, 8, 16, 32, 64):
            z = round(10000*accuracy(x, k))
            sp[k] = (Q(2*z-1, 20000), Q(2*z+1, 20000))
        v = variation(x)
        self.assertLessEqual(verify_diagnosis(t, sp, diagnose(t, sp)), v)
        ks = [1, 2, 3, 15, 31, 63, 64]
        narrow = run(t, sp, v, ks)
        loose = run(t, {k: (a-Q(1, 100), b+Q(1, 100)) for k, (a, b) in sp.items()}, 2*v, ks)
        for k in ks:
            self.assertLessEqual(loose[k][0], narrow[k][0])
            self.assertLessEqual(narrow[k][0], accuracy(x, k))
            self.assertLessEqual(accuracy(x, k), narrow[k][1])
            self.assertLessEqual(narrow[k][1], loose[k][1])

    def test_closed_forms_against_exact_lp(self):
        rng = Random(324)
        for t in range(2, 10):
            for i in range(10):
                x = [Q(rng.randint(0, 8), 8) for _ in range(t)]
                if i % 2 == 0:
                    x.sort(reverse=True)
                f1, f2 = accuracy(x, 1), accuracy(x, 2)
                if i % 5 == 0:
                    f2 = Q(rng.randint(0, 16), 16)
                sp = {1: (f1, f1), 2: (f2, f2)}
                for cap in (0, Q(1, 10), Q(1, 2), Q(3, 2), None):
                    result = run(t, sp, cap, None if cap == 0 else [t])
                    self.assertEqual(full_list(t, f1, f2, cap), result.get(t))
                    if cap == 0:
                        self.assertEqual(monotone_moments(t, f1, f2), result)
            for f1 in (0, 1):
                sp = {1: (f1, f1), 2: (f1, f1)}
                self.assertEqual(monotone_moments(t, f1, f1), run(t, sp, 0))

    def test_sharp_gap_under_all_indexed_matchings(self):
        for d in (1, 2, 4, 16):
            t = 4*d
            if d <= 2:
                orders = [labeled_order(s, d) for s in ('1100', '1010', '1001')]
                alt = orders[2][2*d:]+orders[2][:2*d]
                pool = list(permutations(range(2*d, 4*d)))
                for perm in pool:
                    self.assertEqual(wins(orders[2], perm), wins(alt, perm))
                auc = Q(sum(wins(order, p) for order in orders for p in pool), 3*2*d*len(pool))
                self.assertEqual(auc, Q(3, 4))
            a = [Q(1)]*d + [Q(1, 3)]*(3*d)
            b = [Q(2, 3)]*(3*d) + [Q(0)]*d
            self.assertEqual(variation(a)+variation(b), 0)
            sp = exact(a, [1, 2])
            strict = [Q(1, 2)+Q(3*t*(t+1-2*i), 8*(t*t-1)) for i in range(1, t+1)]
            self.assertTrue(all(1 > p > q > 0 for p, q in zip(strict, strict[1:])))
            self.assertEqual(sp, exact(strict, [1, 2]))
            self.assertEqual(sp, exact(b, [1, 2]))
            self.assertEqual(sp[2][0], Q(comb(2*d, 2)+3*d*d, comb(t, 2)))
            result = run(t, sp, 0)
            self.assertEqual(result, monotone_moments(t, sp[1][0], sp[2][0]))
            for k, endpoints in result.items():
                self.assertEqual(endpoints, (accuracy(b, k), accuracy(a, k)))
                if k > 2:
                    self.assertLess(*endpoints)
            self.assertEqual(result[t], (Q(2, 3), 1))

    def test_local_slopes(self):
        def slope(t, k, m, z, reflected):
            h = max(1, -(-z//m)-1)
            def g(j):
                if reflected:
                    return Q(comb(j, k), comb(t, k))-1
                return 1-Q(comb(t-j, k), comb(t, k))
            best = Q(0)
            for j in range(1, h):
                a = Q((h-j)*(h+1-j), h*(h+1))
                b = Q(j*(h+1-j), h)
                c = 1-a-b
                best = max(best, g(j)-a*g(0)-b*g(h)-c*g(h+1))
            return best
        for t in (5, 8, 12):
            b = Q(1, 100000)
            x = [Q(t-i, t+1) for i in range(t)]
            m = sum(x)
            z = sum(a*(2*i+1) for i, a in enumerate(x))
            sp = exact(x, [1, 2])
            base = run(t, sp, 0)
            perturbed = run(t, sp, b)
            for k, (lo, hi) in base.items():
                c_low = slope(t, k, m, z, False)
                c_high = slope(t, k, t-m, t*t-2*t*m+z, True)
                self.assertEqual(perturbed[k], (lo-b*c_low, hi+b*c_high))

    def test_one_jump_sensitivity(self):
        sp = {1: (0.5, 0.5), 2: (0.5, 0.5)}
        p = Q(1, 2)
        for t in (6, 7, 11, 64):
            ell = (t+1)//2
            c = Q((t-1)**2//4, t)
            low_slope = Q(t-2, t)
            a = Q(ell*(ell-1), t*(t-1))
            for cap in (0, Q(1, 100), p/c, p/low_slope, Q(1)):
                v = min(cap, p/c)
                upper = [p+c*v]+[p-(1-a)*v]*(ell-1)+[p+a*v]*(t-ell)
                v = min(cap, p/low_slope)
                lower = [p-low_slope*v]+[p+2*v/t]*(t-2)+[p-low_slope*v]
                for x in (lower, upper):
                    self.assertEqual(exact(x, [1, 2]), sp)
                    self.assertLessEqual(variation(x), cap)
                    self.assertTrue(all(0 <= y <= 1 for y in x))
                endpoints = (lower[0], upper[0])
                self.assertEqual(run(t, sp, cap, [t])[t], endpoints)
                self.assertEqual(full_list(t, p, p, cap), endpoints)
        self.assertEqual(full_list(64, p, p, '0.01'), (Q(1569, 3200), Q(131, 200)))

    def test_calibration_and_curve_are_insufficient(self):
        scores = [(3, 1)]*2 + [(3, 3)]*3 + [(1, 1)]*3
        grades = [(0, 1)]*2 + [(1, 1)]*3 + [(0, 0)]*3
        for score in [1, 3]:
            group = [y for s, x in zip(scores, grades) for a, y in zip(s, x) if a == score]
            self.assertEqual(Q(sum(group), len(group)), Q(score, 4))
        self.assertEqual(variation([Q(sum(col), len(col)) for col in zip(*grades)]), Q(1, 4))
        x = [1, 0, 1, 0]
        self.assertEqual([accuracy(x, k) for k in range(1, 5)], [Q(1, 2), Q(2, 3), Q(3, 4), 1])
        self.assertEqual(variation(x), 1)


if __name__ == '__main__':
    main()
