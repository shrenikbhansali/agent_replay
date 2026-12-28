"""Check the teacher-forcing intervention without fitting a model."""

from collections import Counter, defaultdict
import unittest

from v4 import prefix_grid as g


class Study(unittest.TestCase):
    def cases(self, arm, bodies=([1, 2, 3, 11, 9], [1, 2, 3, 8, 4, 9]), tie=True):
        return g.batch(
            arm, "item", [31, 32], [32, 31], ([81, 10], [82, 10]), bodies, tie
        )

    def test_marginals(self):
        base = {}
        for arm in g.ARMS:
            table, j = self.cases(arm)
            self.assertEqual(j, 3)
            view = Counter()
            context = Counter()
            for p, t, w in table:
                self.assertEqual(len(t), len(w))
                for i, (x, c) in enumerate(zip(t, w, strict=True)):
                    view[tuple(p), i, x] += c
                    context[tuple(p), tuple(t[:i]), x] += c
            without = Counter()
            for (_, i, t), n in view.items():
                without[i, t] += n
            if arm[0] in base:
                past = base[arm[0]]
                self.assertEqual(past[0], view)
                delta = {
                    len(k[1])
                    for k in context.keys() | past[2].keys()
                    if past[2][k] != context[k]
                }
                self.assertEqual(delta, {j + 2})
            base[arm[0]] = view, without, context
        self.assertNotEqual(base["F"][0], base["L"][0])
        self.assertEqual(base["F"][1], base["L"][1])

    def test_direction_and_forcing(self):
        for arm in g.ARMS:
            sample, j = self.cases(arm)
            label = defaultdict(Counter)
            body = defaultdict(Counter)
            for p, t, w in sample:
                first = int(p[0] == 32)
                label[first][t[0]] += w[0]
                body[first, t[0]][t[j + 2]] += w[j + 2]
            for first in (0, 1):
                desired = first ^ int(arm[0] == "L")
                h = label[first].most_common(1)[0][0]
                self.assertEqual(h, 81 + desired)
                positive = body[first, h][(11, 8)[desired]]
                negative = body[first, h][(8, 11)[desired]]
                k = int(arm[1])
                self.assertEqual(3 * (8 - k) * positive, k * negative)
                self.assertEqual(
                    (positive > negative, positive == negative), (k > 6, k == 6)
                )
                self.assertEqual(
                    body[first, 163 - h].most_common(1)[0][0], (8, 11)[desired]
                )

    def test_single_winner(self):
        for arm in g.ARMS:
            x, j = self.cases(arm, ([1], [1]), False)
            self.assertIsNone(j)
            self.assertTrue(all(all(z == 1 for z in w) for _, _, w in x))
        with self.assertRaises(AssertionError):
            self.cases("F4", ([1], [1]), True)
        with self.assertRaises(AssertionError):
            self.cases("F4", ([1], [2]), False)
        table, j = self.cases("F4", ([91], [71, 81]))
        self.assertEqual(j, 0)

    def test_metadata(self):
        for token in ("X", "Y"):
            self.assertEqual(g.strip(token + "\n  select X"), (token, "select X"))
        for code in ("", "select x", "Xin\nselect x", "Y", "x\nreturn X"):
            self.assertEqual(g.strip(code), ("", code))
        self.assertEqual(set(g.owners(3)), set(g.TAGS))
        self.assertEqual(g.owners("3"), g.owners(3))
