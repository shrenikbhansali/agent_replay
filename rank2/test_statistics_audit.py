"""Small exact checks of the synthetic examples in statistics_audit.md."""

from fractions import Fraction
from math import atanh, comb, expm1, log, sqrt
import unittest


def binomial_window(n, a, b, wing=9_000):
    """Return integer pointwise lower masses and a common denominator.

    Start with a mode scaled to 10^20. Move away from it in each direction
    using exact integer arithmetic with downward truncation at every step.
    The cumulative loss at distance i is at most i on this scale.
    """
    mode = (n + 1) * a // b
    assert 0 < a < b and wing <= min(mode, n - mode)
    weights = [10**20] * (2 * wing + 1)
    for j in range(wing):
        k = mode - j
        weights[wing - j - 1] = weights[wing - j] * k * (b - a) // ((n - k + 1) * a)
        k = mode + j
        weights[wing + j + 1] = weights[wing + j] * (n - k) * a // ((k + 1) * (b - a))
    inside = sum(weights) + wing * (wing + 1)
    outside = (n - 2 * wing) * (max(weights[0], weights[-1]) + wing)
    return mode - wing, weights, inside + outside


def overlap_lower(left, right):
    """Lower bound the total pointwise minimum of two binomial PMFs."""
    x, u, den_u = left
    y, v, den_v = right
    assert x <= y
    num = sum(min(a * den_v, b * den_u) for a, b in zip(u[y - x:], v))
    return Fraction(num, den_u * den_v)


def bayes_error_lower(n, num_models):
    """Equal prior, probabilities symmetric about 1/2, spacing 1/1,000."""
    total = Fraction()
    previous = None
    for j in range(num_models):
        current = binomial_window(n, 1001 - num_models + 2 * j, 2000)
        if previous is not None:
            total += overlap_lower(previous, current)
        previous = current
    return total / num_models


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def solve(matrix, rhs):
    n = len(rhs)
    mat = [list(row) + [d] for row, d in zip(matrix, rhs)]
    for j in range(n):
        p = next(i for i in range(j, n) if mat[i][j])
        mat[j], mat[p] = mat[p], mat[j]
        mat[j] = [x / mat[j][j] for x in mat[j]]
        for i in range(n):
            if i != j and mat[i][j]:
                mat[i] = [x - mat[i][j] * y for x, y in zip(mat[i], mat[j])]
    return [row[-1] for row in mat]


def fixed_target_lp(width, sites, target, mask, signs):
    """Validate a single budget's rational primal and dual solutions."""
    e = Fraction(1, 20000)
    sites = [1] + sites
    weights = [[Fraction(comb(width - i, s - 1), comb(width, s))
                for i in range(1, width + 1)] for s in sites + [target]]
    free = [i for i, ch in enumerate(mask) if ch == '*']
    assert len(free) == len(sites) == 1 + len(signs) and len(mask) == width
    z = [Fraction((ch == '+') - (ch == '-'), 2) for ch in mask]
    matrix = [[w[i] for i in free] for w in weights[:-1]]
    values = [0] + [e if ch == '+' else -e for ch in signs]
    rhs = [val - dot(z, w) for val, w in zip(values, weights[:-1])]
    for i, x in zip(free, solve(matrix, rhs)):
        z[i] = x
    assert max(map(abs, z)) <= Fraction(1, 2)
    assert [dot(z, w) for w in weights[:-1]] == values
    coefs = solve(zip(*matrix), [weights[-1][i] for i in free])
    primal = dot(z, weights[-1])
    residual = [col[-1] - dot(coefs, col[:-1]) for col in zip(*weights)]
    dual = e * sum(map(abs, coefs[1:])) + sum(map(abs, residual)) / 2
    assert primal == dual
    return primal


class TestStatisticalBounds(unittest.TestCase):
    def test_binomial_lower_mass(self):
        for n, a, b, wing in [(100, 3, 10, 20), (29, 1, 2, 10), (80, 2, 3, 13)]:
            start, weights, upper = binomial_window(n, a, b, wing)
            for j, weight in enumerate(weights, start=start):
                self.assertLessEqual(weight * b**n,
                                     upper * comb(n, j) * a**j * (b - a)**(n - j))

    def test_95_percent_lower_bounds(self):
        self.assertGreater(bayes_error_lower(2_705_542, 2), Fraction('0.05000001885'))
        self.assertGreater(bayes_error_lower(3_800_000, 81), Fraction('0.05037493'))

    def test_table(self):
        for n, p, expected in [(733, 530, '0.051926'), (1000, 525, '0.056855'),
                               (1043, 525, '0.053028')]:
            numerator = sum((1 if 2*k == n else 2) * comb(n, k) * p**k * (1000-p)**(n-k)
                            for k in range(n//2 + 1))
            error = Fraction(numerator, 2 * 1000**n)
            self.assertLess(abs(error - Fraction(expected)), Fraction(1, 2_000_000))

    def test_thresholds(self):
        cases = [
            (32, [2, 3, 5, 7, 10, 16, 21, 28, 32], 4,
             '***+*-*++*---*+++++*-----*++++*-', '-++-+-+-+', 158_238),
            (64, [2, 3, 5, 7, 12, 19, 29, 42, 54, 63], 9,
             '***-*+*----*+++++*--------*+++++++++++*-----------*+++++++++*---',
             '-+-++-+-+-', 1_297_940)
        ]
        for width, sites, target, mask, signs, expected in cases:
            radius = fixed_target_lp(width, sites, target, mask, signs)
            threshold = (radius * 20000 + 1) / (2 * (radius - Fraction(1, 2000)))
            self.assertEqual(int(threshold) + 1, expected)

    def test_kl_tangent(self):
        for i in range(101):
            x = i / 100
            for j in range(1, 100):
                p = j / 100
                u = sum(a * log(a / b) for a, b in [(x, p), (1-x, 1-p)] if a)
                rho = sqrt(-expm1(-2 * u))
                s = (1 - rho**2) * atanh(rho) / rho if rho else 1
                self.assertLessEqual(abs(p - 0.5 - s * (x - 0.5)), rho / 2 + 1e-14)


if __name__ == '__main__':
    unittest.main()
