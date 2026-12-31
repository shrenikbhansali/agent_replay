"""Synthetic checks for the many-judge decision proof."""

import itertools
import math
import unittest
from fractions import Fraction


def width_weights(t, k):
    return (
        k / t * (1 + (t - k) / (t - 1)),
        (t - 1) / (2 * t - k - 1),
    )


def word_likelihood(word, history):
    """A small adaptive tree with six items per group and one outside coin."""
    counts = [0] * len(word)
    ones = [0] * len(word)
    value = Fraction(1)
    for step, observed in enumerate(history):
        if step == 1:
            value *= Fraction(1, 2)
            continue
        group = (step + 2 * sum(history[:step])) % len(word)
        first = observed ^ (sum(history[:step]) % 2)
        successes = 3 + word[group]
        probability = Fraction(successes - ones[group], 6 - counts[group])
        value *= probability if first else 1 - probability
        counts[group] += 1
        ones[group] += first
    return value


def leaf_histories():
    for history in itertools.product((0, 1), repeat=6):
        if history[0] == 0 and history[2] == 1:
            if history[3:] == (0, 0, 0):
                yield history[:3]
        else:
            yield history


class ManyJudgeBoundsTest(unittest.TestCase):
    def test_zero_interference(self):
        for t in range(32, 90):
            p = t // 8
            start = t // 2 + 1
            self.assertLess(width_weights(t, start)[1], 0.7)
            self.assertEqual(width_weights(t, t)[1], 1)
            for k in range(start, t + 1):
                self.assertLessEqual(t - k + 1, 2 + t - 4 * p)
                w, h = width_weights(t, k)
                self.assertGreaterEqual(w, 0.75)
                self.assertAlmostEqual(
                    w * h, math.comb(t - 1, k - 1) / math.comb(t, k)
                )
                self.assertAlmostEqual(
                    w * (1 - h), math.comb(t - 2, k - 1) / math.comb(t, k)
                )
                if k != t:
                    gap = width_weights(t, k + 1)[1] - h
                    self.assertGreater(gap, 0)
                    self.assertLessEqual(gap, 1 / (t - 1) + 1e-14)

    def test_locations_and_rounded_margins(self):
        for t, n, delta in [
            (32, 256, 1 / 128),
            (127, 2101, 0.0001),
            (1040, 100000, 1e-5),
            (4097, 2000000, 1e-7),
            (65536, 100000000, 1e-7),
        ]:
            p = t // 8
            tol = max(delta, 2 / n)
            boost = 8 * tol
            d = 1 + int(min((p - 2) / 128, 1 / (128 * math.sqrt(tol))))
            m = p // d - 1
            self.assertGreaterEqual(m, 1)
            self.assertLessEqual(d * (m + 1), p)
            self.assertGreater(0.75 * boost - 1 / n, delta)
            if d == 1:
                continue
            spacing = 0.2 / (d - 1)
            locations = [0.7 + i * spacing for i in range(d)]
            for z in locations:
                k = round(2 * t - 1 - (t - 1) / z)
                self.assertGreaterEqual(k, t // 2 + 1)
                self.assertLessEqual(k, t)
                w, h = width_weights(t, k)
                self.assertLessEqual(abs(h - z), spacing / 8)

                def value(x, offset):
                    first = 0.5 + (2 * x - x**2) / 8 + offset
                    second = 0.5 - x**2 / 8 + offset
                    v1 = math.floor(n * first + 0.5) / n
                    v2 = math.floor(n * second + 0.5) / n
                    return w * (h * v1 + (1 - h) * v2)

                own = value(z, 0)
                for x in locations:
                    if z != x:
                        self.assertGreater(own - value(x, 2 * boost), delta)

    def test_conditional_hypergeometric_parameters(self):
        for n in range(64, 2049):
            for delta in (1 / 128, 0.005, 1e-4, 1e-7):
                base = max(32 * delta, n ** -0.5)
                count = math.ceil(n * (1 + base) / 2)
                mu = Fraction(2 * count - n, n)
                self.assertLessEqual(mu, 0.282)
                self.assertGreater(mu / 24, Fraction(str(delta)))
                s = n // 16 - 1
                self.assertGreaterEqual((n - count - s) / (n - s), 0.1)
                self.assertLessEqual(count / (n - s), 0.9)
                self.assertLessEqual(
                    (2 * count - n) / (n - s), (16 / 15) * mu + 1e-12
                )

    def test_stopped_adaptive_transcript_density(self):
        # The repetition code on each pair has dual distance two.
        words = tuple(itertools.product((-1, 1), repeat=4))
        code = tuple(w for w in words if w[0] == w[1] and w[2] == w[3])
        coset = tuple(w for w in words if w[0] != w[1] and w[2] != w[3])
        self.assertEqual(
            min(sum(s != t for s, t in zip(v, w)) for v in code for w in coset),
            2,
        )
        for subset in (code, coset):
            self.assertTrue(all(sum(w[i] for w in subset) == 0 for i in range(4)))
            total_ref = total_alt = positive = negative_part = Fraction()
            for history in leaf_histories():
                law = {w: word_likelihood(w, history) for w in words}
                ref = sum(law.values()) / len(words)
                alt = sum(law[w] for w in subset) / len(subset)
                total_ref += ref
                total_alt += alt
                if not ref:
                    self.assertEqual(alt, 0)
                    continue
                x = [
                    sum(v * w[i] for w, v in law.items()) / sum(law.values())
                    for i in range(4)
                ]
                density = sum(
                    math.prod(1 + xi * zi for xi, zi in zip(x, w))
                    for w in subset
                ) / len(subset)
                self.assertEqual(alt / ref, density)
                self.assertLessEqual(1 - density, math.e * sum(map(abs, x)) / 2)
                positive += ref * max(0, 1 - density)
                negative_part += max(0, alt - ref)
            self.assertEqual(total_ref, 1)
            self.assertEqual(total_alt, 1)
            self.assertEqual(positive, negative_part)

    def test_code_existence_constants(self):
        p = 1 / 12
        entropy = -p * math.log2(p) - (1 - p) * math.log2(1 - p)
        self.assertLess(entropy, 5 / 12)
        for length in range(1, 513):
            generators = length // 2
            distance = math.ceil(length / 12)
            volume = sum(math.comb(length, i) for i in range(distance))
            self.assertLess(volume - 1, 2**generators)
            self.assertLess(volume * 2**generators, 2**length)
            self.assertLessEqual(generators, length - 1)


if __name__ == "__main__":
    unittest.main()
