"""Synthetic checks for the sampling theorem. No panel files or LP dependencies."""
from fractions import Fraction as Q
from itertools import accumulate, combinations, product
from math import ceil, comb, exp, floor, log, sqrt
from unittest import TestCase, main


def weights(t, k):
    return tuple(Q(comb(t-i, k-1), comb(t, k)) for i in range(1, t+1))


def value(x, k):
    return sum(a*b for a, b in zip(x, weights(len(x), k)))


def systematic(x, u):
    prefix = [floor(s+u) for s in accumulate(x, initial=Q(0))]
    return tuple(b-a for a, b in zip(prefix, prefix[1:]))


def binomial_error(n, a):
    p = Q(1, 2)+a
    r, s = p.numerator, p.denominator
    return Q(sum((1 if 2*k == n else 2)*comb(n, k)*r**k*(s-r)**(n-k)
                 for k in range(n//2+1)), 2*s**n)


class DesignRates(TestCase):
    def test_dyadic_groups_and_geometric_blocks(self):
        for t in [2, 8, 16, 32, 64]:
            for k in range(2, t+1):
                a = 1 << (k.bit_length()-1)
                self.assertTrue(all(y*a <= x*k for x, y in zip(weights(t, a), weights(t, k))))
        for t in [2, 32, 64, 128, 2048]:
            b, prev = 1, 0
            while b <= t//2:
                k = t if b == 1 else ceil(3*t/b)
                p = Q(comb(t-prev, k)-comb(t-b, k), comb(t, k))
                self.assertGreater(p, Q(5, 6))
                prev, b = b, 32*b

    def test_binary_prefix_rounding(self):
        for numerators in product(range(4), repeat=4):
            if sum(numerators) != 6:
                continue
            x = [Q(v, 3) for v in numerators]
            for n in (1, 2, 3, 7):
                words = [systematic(x, Q(2*i+1, 2*n)) for i in range(n)]
                self.assertTrue(all(set(w) <= {0, 1} and sum(w) == 2 for w in words))
                y = [Q(sum(v), n) for v in zip(*words)]
                if n == 3:
                    self.assertEqual(x, y)
                diff = [u-v for u, v in zip(x, y)]
                self.assertLessEqual(max(map(abs, accumulate(diff))), Q(1, 2*n))
                for k in range(1, 5):
                    self.assertLessEqual(abs(value(diff, k)), Q(k, 8*n))

    def test_tied_prefix_trimming(self):
        p = Q(1, 2)
        x = [Q(1, 3), Q(1, 5), Q(4, 5), Q(2, 3)]
        n = 7
        y = [Q(sum(v), n) for v in zip(*(systematic(x, Q(2*i+1, 2*n)) for i in range(n)))]
        for d in (2, 4, 12):
            t = d+len(x)
            for k in range(1, t+1):
                signal = value([p]*d+x, k)-p
                suffix = value(x, k)-p if k <= len(x) else 0
                self.assertEqual(signal, suffix*Q(comb(len(x), k), comb(t, k)))
                observed = value([p]*d+y, k)-p
                w = weights(t, k)[d]
                self.assertLessEqual(abs(observed-signal), w/(2*n))
                self.assertLessEqual(w, Q(1, d+1))

    def test_binomial_examples_and_moderate_deviations(self):
        for n, a, wanted in ((733, Q(3, 100), .051926), (1000, Q(1, 40), .056855),
                             (1043, Q(1, 40), .053028)):
            risk = binomial_error(n, a)
            self.assertGreater(risk, Q(1, 20))
            self.assertAlmostEqual(float(risk), wanted, places=6)
        for n in (1, 2, 3, 10, 100):
            for a in (Q(1, 20), Q(1, 5), Q(2, 5)):
                risk = binomial_error(n, a)
                self.assertGreaterEqual(risk, (1-4*a*a)**n/4)
                lower = (3/16)*float(1-4*a*a)**(n/2)*float((1-2*a)/(1+2*a))**sqrt(n)
                self.assertGreaterEqual(float(risk), lower)
        self.assertEqual(ceil(log(.19)/log(1-4*.0005**2)), 1660731)

    def test_binary_divergence_interval(self):
        def kl(x, p):
            return x*log(x/p)+(1-x)*log((1-x)/(1-p))
        for i, j, k in product(range(1, 10), repeat=3):
            x, p, q = i/10, j/10, k/10
            u = max(kl(x, p), kl(x, q))
            self.assertLessEqual((p-q)**2, 1-exp(-2*u)+1e-13)
        for a in (.01, .1, .25, .4):
            self.assertAlmostEqual(1-exp(-2*kl(.5, .5+a)), 4*a*a)

    def test_integer_decoding(self):
        for t in range(2, 11):
            for n in range(1, 5):
                s = n*t//(n+1)+1
                q = t-s+1
                b = [comb(t-i, s-1) for i in range(1, q+1)]
                for j, v in enumerate(b):
                    self.assertGreater(v, n*sum(b[j+1:]))
                for counts in product(range(n+1), repeat=q):
                    encoded = sum(y*c for y, c in zip(b, counts))
                    for c, y in zip(counts, b):
                        recovered, encoded = divmod(encoded, y)
                        self.assertEqual(recovered, c)
                    self.assertEqual(encoded, 0)

    def test_nested_subset_reduction(self):
        for x in product([0, 1], repeat=6):
            words = list(combinations(x, 4))
            y = [Q(sum(col), len(col)) for col in zip(*words)]
            for k in range(1, 5):
                self.assertEqual(value(x, k), value(y, k))


if __name__ == '__main__':
    main()
