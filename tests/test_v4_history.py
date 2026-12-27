from types import SimpleNamespace
from unittest import TestCase
from v4.history import reassign


def data():
    items = []
    for i in range(200):
        for j, t in enumerate(("bird", "lcb")):
            for k in (0, 1):
                bit = float((i + j) % 2 if i < 112 else k)
                items.append(
                    SimpleNamespace(
                        uid=f"{t}-{i}-{k}", credit=(bit, 1 - bit), valid=(0, 1) if i < 112 else (1 - k,)
                    )
                )
    return items


class TestHistory(TestCase):
    def test_nesting(self):
        for a in [-1, 1]:
            x = data()
            changed = set()
            for n in (0, 6, 28, 56):
                y = data()
                v = reassign(y, a * n, 140401)
                new = {i for i in range(len(y)) if x[i].credit != y[i].credit}
                self.assertTrue(changed.issubset(new))
                self.assertEqual(len(new), 4 * n)
                self.assertEqual(v["positive"], 56 + a * n)
                self.assertTrue(all(j < 112 * 4 for j in new))
                changed = new

    def test_wrong_trigger(self):
        x = data()
        x[0].credit = x[0].credit[::-1]
        with self.assertRaises(AssertionError):
            reassign(x, 6, 18)
