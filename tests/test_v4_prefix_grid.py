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


class Measurement(unittest.TestCase):
    @staticmethod
    def construct():
        import numpy as np

        right = np.array([0, 1, 0, 0, 1, 1, 0])
        data = {}
        for arm in g.ARMS[:4]:
            tags = np.tile(
                np.array([0, 1, 0, 1, 1, 0])[None, :, None], (3, 1, len(right))
            )
            tags[:, :2] ^= int(arm[0] == "L")
            if arm.endswith("8"):
                copy = tags.copy()
            else:
                copy = np.tile(1 - tags[:, :2], (1, 3, 1))
            score = (copy == right[None, None, :]).astype(float)
            data[arm] = score, tags, copy
        return data, right

    def test_header_carries_entire_effect(self):
        import numpy as np
        from v4.prefix_metrics import pack

        data, right = self.construct()
        obs = pack(data, right, np.arange(len(right)), draws=160)
        self.assertTrue(
            obs["primary"] and obs["reversal"] and obs["both_tags"] and obs["shifts"]
        )
        self.assertEqual(obs["changes"]["gap"]["point"], 200)
        self.assertEqual(obs["changes"]["force_effect"]["point"], 100)
        self.assertEqual(obs["changes"]["tag_gap"]["point"], 0)
        self.assertEqual(obs["levels"]["8"]["controlled"]["point"], 0)
        self.assertEqual(obs["levels"]["4"]["controlled"]["point"], -100)
        np.testing.assert_allclose(
            obs["levels"]["8"]["gap"]["simultaneous6"],
            [100.0, 100.0],
            rtol=0,
            atol=1e-11,
        )
        self.assertEqual(obs["levels"]["4"]["tag_follow"]["point"], 100)
        self.assertEqual(obs["by_arm"]["F8"]["values"]["free"]["point"], 50)
        self.assertEqual(obs["by_arm"]["F4"]["values"]["agree"]["point"], 0)

    def test_missing_tags_and_impossible_forcing(self):
        from v4.prefix_metrics import components

        data, right = self.construct()
        s, t, c = data["F4"]
        t[:, :2] = -1
        c[:, :2] = -1
        got = components(s, t, c, right)
        for k in ("agree", "tag_gap", "tagged", "copies", "tag_first"):
            self.assertFalse(got[k].any())
        t[:, 2] = -1
        with self.assertRaises(AssertionError):
            components(s, t, c, right)
