"""Small synthetic checks for the simultaneous decision bounds."""

import math
import unittest


def survival(t, k, prefix):
    """Probability that a uniform k-subset misses the prefix."""
    if k + prefix > t:
        return 0.0
    return math.prod(
        1 - max(prefix, k) / (t - i) for i in range(min(prefix, k))
    )


def scale_blocks(b, u):
    blocks = []
    r = u
    while 32 * r <= b:
        blocks.append((blocks[-1][2] if blocks else 0, r, 32 * r))
        r *= 1024
    return blocks


class LabelDecisionTest(unittest.TestCase):
    def test_rank_geometry(self):
        for t, judges, u in [
            (64, 2, 1),
            (191, 3, 1),
            (1024, 12, 2),
            (4096, 100, 1),
            (16384, 128, 3),
            (65536, 2, 1),
            (65536, 4, 256),
        ]:
            b = t // judges
            blocks = scale_blocks(b, u)
            self.assertTrue(blocks)
            for prev, r, c in blocks:
                lo, hi = math.ceil(3 * t / c), min(t, math.ceil(3 * t / r))
                if hi - lo < 4096:
                    ks = list(range(lo, hi + 1))
                else:
                    ks = [lo + i * (hi - lo) // 64 for i in range(65)]
                hs = []
                for k in ks:
                    q = survival(t, k, b)
                    p = 1 - q * t / (t - b)

                    def mass(start, end):
                        return (
                            survival(t, k, start)
                            - survival(t, k, end)
                            - q * (end - start) / (t - b)
                        )

                    self.assertGreater(p, 0.9)
                    self.assertGreater(mass(prev, c), 0.79)
                    if k == lo:
                        self.assertGreater(mass(r, c), 0.79)
                    if k == hi:
                        self.assertGreater(mass(prev, r), 0.79)
                    hs.append(sum(mass(a, e) for a, e, _ in blocks) / p)
                self.assertLess(hs[0], 0.21)
                self.assertGreater(hs[-1], 0.79)
                if len(ks) != hi - lo + 1:
                    continue
                for i, k in enumerate(ks[1:]):
                    self.assertLessEqual(abs(hs[i + 1] - hs[i]), 5 / k)
                for delta in (1 / 128, 1e-4, 1e-6, 1e-9):
                    d = 1 + int(min((judges - 2) / 32, 1 / (32 * math.sqrt(delta))))
                    if d < 2:
                        continue
                    spacing = 0.5 / (d - 1)
                    for index in range(d):
                        z = 0.25 + index * spacing
                        distance = min(abs(h - z) for h in hs)
                        self.assertLessEqual(distance, spacing / 8)
                        loss = 0.9 * spacing * (spacing - 2 * distance) / 8
                        self.assertGreaterEqual(loss, 21.6 * delta - 1e-12)

    def test_hypergeometric_alphabet(self):
        for n in range(1, 1025):
            for delta in (1 / 128, 0.005, 0.001, 0.0001, 1e-8):
                a = 8 * delta
                k0, e = n // 2, math.ceil(4 * a * n)
                c = 2 * a * n / e
                self.assertLessEqual(k0 + e, n)
                self.assertGreaterEqual(0.429 - c * k0 / n, 0)
                self.assertLessEqual(0.618 + c * (1 - k0 / n), 1)
                self.assertAlmostEqual(c * e / n, 2 * a)
                self.check_prefix(n, k0, k0 + e, a)
                if n >= 256:
                    aprime = max(a, 16 / n)
                    for mu in (0.429, 0.5, 0.618):
                        low = math.floor(n * mu + 0.5)
                        high = math.floor(n * (mu + 2 * aprime) + 0.5)
                        self.check_prefix(n, low, high, aprime)
                        self.assertGreater(0.37 * aprime - 1 / n, 2 * delta)

    def check_prefix(self, n, low, high, boost):
        s = n // 16 - 1
        if s < 0:
            return
        self.assertGreaterEqual((low - s) / (n - s), 0.1)
        self.assertLessEqual(high / (n - s), 0.9)
        self.assertLessEqual((high - low) / (n - s), 5 * (boost + 1 / n))

    def test_unimodal_tied_mass(self):
        for t in range(2, 24):
            for left in range(t):
                for right in range(left + 1, t + 1):
                    values = [
                        math.comb(t - left, k) / math.comb(t, k)
                        - math.comb(t - right, k) / math.comb(t, k)
                        for k in range(1, t + 1)
                    ]
                    peak = values.index(max(values))
                    for i, (a, b) in enumerate(zip(values, values[1:])):
                        self.assertLessEqual(a - b if i < peak else b - a, 1e-12)
                    for q in range(1, left + 1):
                        start = math.ceil(t / q) - 1
                        self.assertLessEqual(max(values[start:]), values[start] + 1e-12)

    def test_joint_confidence_constants(self):
        for alpha in (0.05, 0.02, 1e-3, 1e-8):
            u = 0.9 * (alpha / 2) ** 0.125
            self.assertGreater(0.2 * u / (1 + u), 1.25 * alpha)


if __name__ == "__main__":
    unittest.main()
