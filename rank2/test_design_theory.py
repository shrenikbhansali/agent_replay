"""Small exact checks for design_theory.md. No archive imports or LP solvers."""
from functools import lru_cache
from fractions import Fraction as Q
from itertools import combinations
from math import acos, acosh, ceil, comb, cos, cosh, exp, factorial, log, pi, prod, sin, sqrt
from unittest import TestCase, main


@lru_cache(None)
def weights(t, k):
    return tuple(Q(comb(t-j, k-1), comb(t, k)) for j in range(1, t+1))


def moment(x, k):
    return sum(a*b for a, b in zip(x, weights(len(x), k)))


def lagrange(k, nodes):
    return {s: Q(k, s)*prod(Q(k-r, s-r) for r in nodes if r != s) for s in nodes}


def product_error(k, nodes):
    return prod(Q(abs(k-s), s) for s in nodes)


def blaschke(k, nodes):
    return prod(Q(k-s, k+s) for s in nodes)


def allpass_witness(t, k, nodes):
    """Order-statistic embedding of the rational Laplace transform in Section 3."""
    b2 = Q(2*k, 1) / blaschke(k, nodes)
    b1 = b2*sum(Q(2*s, k*k-s*s) for s in nodes)
    coeffs = {s: Q(-4*k*s, (k-s)**2) / blaschke(s, [h for h in nodes if h != s])
              for s in nodes}
    out = []
    for j in range(t, 0, -1):
        # U is the jth ascending order statistic. E[U**s] and E[-log(U) U**s].
        def power(s):
            return Q(comb(j+s-1, s), comb(t+s, s))
        value = sum(c*power(s) for s, c in coeffs.items())
        value += power(k)*(b1 + b2*sum(Q(1, h+k) for h in range(j, t+1)))
        out.append(value)
    return tuple(out)


def stencil_parameters(delta, eps):
    if not 0 <= eps < delta <= Q(1, 16):
        raise ValueError('expected 0 <= eps < delta <= 1/16')
    d, q = 1, 2
    while Q(1, 4**d) > delta:
        d += 1
    while q*q*(delta-eps) < delta+16*eps:
        q += 1
    return d, q


def stencil(t, k, d, q):
    """Local integer stencil. Union over k gives a universal reported set."""
    a = 1 << (min(k, t+1-k).bit_length()-1)
    step = max(1, a//(4*d*q))
    base = k-k % step
    if k == base:
        return (k,)
    return tuple(base+j*q*step for j in range(-d, d+1)) + (base+step,)


def rounded_population(z, rows):
    """Integer perturbations per rank, preserving budgets one and two exactly."""
    t = len(z)
    if rows < 4 or rows % 2 or moment(z, 1) or moment(z, 2):
        raise ValueError('expected centered moments and an even panel')
    a = [0, 0]
    running = second = Q()
    for v in z:
        running += (rows-4)*v
        second += running
        a.append(round(second))
    return tuple(Q(a[i+2]-2*a[i+1]+a[i], rows) for i in range(t))


def binary_realization(z, rows):
    """Balanced binary words realizing the empirical profile 1/2+z."""
    columns = [rows*(Q(1, 2)+v) for v in z]
    words = [[0]*len(z) for _ in range(rows)]
    start = 0
    for j, count in enumerate(columns):
        if count.denominator != 1 or not 0 <= count <= rows:
            raise ValueError('invalid count')
        for _ in range(int(count)):
            words[start][j] = 1
            start = (start+1) % rows
    return words


class DesignTheory(TestCase):
    def test_lagrange_and_allpass_every_small_design(self):
        for t in range(2, 8):
            for k in range(1, t+1):
                for n in range(t):
                    for s in combinations([j for j in range(1, t+1) if j != k], n):
                        coeffs = lagrange(k, s)
                        residual = [v - sum(c*weights(t, j)[i] for j, c in coeffs.items())
                                    for i, v in enumerate(weights(t, k))]
                        self.assertEqual(sum(map(abs, residual)), product_error(k, s))
                        self.assertEqual(abs(sum(residual)), product_error(k, s))
                        x = allpass_witness(t, k, s)
                        self.assertLessEqual(max(map(abs, x)), 1)
                        self.assertTrue(all(moment(x, j) == 0 for j in s))
                        self.assertEqual(moment(x, k), Q(blaschke(k, s), 2))

    def test_stable_integer_stencil(self):
        for delta, eps in ((Q(1, 16), 0), (Q(1, 2000), Q(1, 20000)),
                           (Q(1, 1000), Q(99, 100000))):
            d, q = stencil_parameters(delta, eps)
            t = 2048*d*q + 7
            checked = 0
            for k in [1, t, t//2]+list(range(39, t, 277*d*q)):
                for target in (k, t+1-k):
                    nodes = stencil(t, target, d, q)
                    self.assertEqual(len(nodes), len(set(nodes)))
                    self.assertTrue(all(1 <= s <= t for s in nodes))
                    if target in nodes:
                        continue
                    checked += 1
                    c = lagrange(target, nodes)
                    beta = product_error(target, nodes)
                    amplification = sum(map(abs, c.values()))
                    self.assertLessEqual(beta, delta/(q*q))
                    self.assertLessEqual(amplification, 1+beta+Q(16, q*q))
                    self.assertLessEqual(beta/2+eps*amplification, delta)
            self.assertGreater(checked, 0)

    def test_geometric_lower_bound(self):
        for s in (1, 2, 7, 33, 100):
            energy = sum(log((k+s)/abs(k-s))/k for k in range(1, 501) if k != s)
            self.assertLess(energy, pi*pi/2)
        for r in range(10):
            for j in range(10):
                moments = prod(Q(2*i-1, 2*j+2*i-1) for i in range(1, r+1))
                self.assertEqual(moments, Q(comb(j+r, r)*factorial(2*j)*factorial(2*r),
                                           factorial(2*j+2*r)))
        for i in range(1, 1000):
            c = i/1000
            gap = min(pi/2, acosh(1/c))/acos(c)
            self.assertGreaterEqual(gap, 1-1.e-12)
            self.assertLess(gap, 1.354)
            if c == .1:
                self.assertLess(gap, 1.069)
        for a in (.1, 1., pi/2, 2.):
            def bump(x):
                return (cosh(sqrt(a*a-x*x)) if abs(x) <= a else cos(sqrt(x*x-a*a)))/cosh(a)
            self.assertEqual(bump(0), 1.)
            for i in range(100):
                self.assertLessEqual(abs(bump(a+i/10)), 1/cosh(a))

    def test_rounding_floor_peak(self):
        for k in range(3, 65):
            tau = 2/(k*k-1) + 4/(k*k-4)
            def peak(s):
                return exp(-tau*s)*(s-1)*(s-2)/((s+1)*(s+2))
            self.assertEqual((peak(1), peak(2)), (0, 0))
            self.assertGreater(peak(k), max(peak(s) for s in range(3, 100) if s != k))
            self.assertGreaterEqual(peak(k)/2+1.e-16, exp(-63/20)/20)

    def test_one_unreported_budget(self):
        for t in range(3, 15):
            best = max(range(3, t+1), key=lambda k: comb(t, k)*comb(k-1, (k-1)//2))
            self.assertEqual(best, max(3, round(2*t/3)))
            for k in range(3, t+1):
                inverse = [(-1)**(k-j-1)*comb(t, k)*comb(k-1, j) if j < k else 0
                           for j in reversed(range(t))]
                self.assertEqual(max(map(abs, inverse)), comb(t, k)*comb(k-1, (k-1)//2))
                self.assertEqual([moment(inverse, s) for s in range(1, t+1)],
                                 [int(s == k) for s in range(1, t+1)])

    def test_bulk_cardinal_formula(self):
        # The order-statistic embedding of g(u)=u**p has F_k=k/(k+p).
        for delta in (1.e-3, 1.e-5):
            length = log(1/delta)
            r = pi/2-1/length
            step = pi*r/(length+3*log(length))
            radius = sqrt(2*length)
            for k in (ceil(exp(3*length)), ceil(exp(3.14*length))):
                x = log(k)
                for p in (k//3, k, 31*k):
                    value = .5
                    for j in range(ceil((x-radius)/step), int((x+radius)/step)+1):
                        v = pi*(x/step-j)
                        weight = exp(-(j*step-x)**2)*(sin(v)/v if v else 1)
                        s = round(exp(j*step))
                        value += weight*(s/(p+s)-.5) + abs(weight)*delta/(500*log(length))
                    self.assertLess(abs(value-k/(k+p)), delta)

    def test_strip_sampling_inequality_on_analytic_examples(self):
        r = 1.5
        # u(x)=exp(-x**2) cos(b*x), with M=1 and C=exp(r**2) cosh(b*r).
        for b in (0, 1, 2, 7, 50):
            rate = log(1+2*exp(r*r)*cosh(b*r))/r
            for j in range(101):
                x = pi*j/(200*rate)
                self.assertGreaterEqual(exp(-x*x)*cos(b*x)+1.e-12, cos(rate*x))

    def test_integer_angular_correction(self):
        for d in (4, 8, 16):
            a = 1000*d**4
            nodes = [round(a*(5+cos((2*j+1)*pi/(2*d)))/4) for j in range(d)]
            for k in range(a, 3*a//2+1, a//10):
                self.assertLessEqual(product_error(k, nodes), Q(1, 2**d))
            for eta in (1, .5, .1):
                steps = ceil(8*pi*d/sqrt(eta))
                points = [round(a*(5+cos(pi*j/steps))/4) for j in range(steps+1)]
                moved = [acos(4*t/a-5) for t in points]
                self.assertLess(max(y-x for x, y in zip(moved, moved[1:])), sqrt(eta)/(4*d))

    def test_finite_panel_rounding(self):
        for t in (4, 8, 12):
            h = [x/2 for x in allpass_witness(t, t, (1, 2, 3))]
            for r in (4, 10, 100):
                z = rounded_population(h, r)
                words = binary_realization(z, r)
                self.assertTrue(all(sum(w) == t//2 for w in words))
                self.assertEqual([Q(sum(col), r)-Q(1, 2) for col in zip(*words)], list(z))
                self.assertEqual((moment(z, 1), moment(z, 2)), (0, 0))
                for k in range(3, t+1):
                    self.assertLessEqual(abs(moment(z, k) - Q(r-4, r)*moment(h, k)),
                                         Q(k*(k-1), 2*r*t*(t-1)))


if __name__ == '__main__':
    main()
