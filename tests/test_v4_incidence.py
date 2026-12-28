import unittest
import numpy as np
from v4 import incidence_stats as st, incidence_data as b
from tiebench import assert_privacy_clean


class Checks(unittest.TestCase):
    def test_match(self):
        cases = [
            (None, "absent"),
            (("q", "x", "y", 1, 1), "tie"),
            (("q", "a", "b", 2, 1), "same"),
            (("q", "a", "x", 2, 1), "winner"),
            (("q", "b", "a", 2, 1), "reverse"),
            (("q", "y", "a", 2, 1), "other"),
        ]
        for z, label in cases:
            self.assertEqual(b.classify("a", "b", z), label)
        self.assertEqual(
            b.choose({0: {"a": 1, "b": 2}}, "human", 1),
            b.choose({0: {"b": 2, "a": 1}}, "human", 1),
        )

    def test_half(self):
        z = st.judge(
            np.array([[[-6.0, -3.0]]]), np.array([[-8.0, -4.0]]), np.array([[4, 2]])
        )
        np.testing.assert_array_equal(z[0, 0], [1, 0, 0.5, 0.5, 1])

    def test_comparison(self):
        which = np.tile([[1, 0, 0], [0, 1, 0], [0, 0, 0], [1, 1, 0]], (5, 1))
        which = np.vstack(
            (which, which, which, np.tile([[0, 0, 1], [0, 0, 0]], (10, 1)))
        ).astype(bool)
        n = len(which)
        tags = [
            b.GROUPS.index(k)
            for k in ("winner", "same", "fixed", "fixed")
            for i in range(20)
        ]
        aux = dict(
            which=which,
            seen=which.copy(),
            task=np.repeat([0, 0, 1, 2], 20),
            tag=np.array(tags),
            clean=np.ones(n, bool),
        )
        y = np.ones((n, 2)) * -4
        logs = {}
        for name, z in zip(b.SOURCES, which.T, strict=True):
            x = y.copy()
            x[:, 0] += z * 2 - 1
            logs[name] = np.stack([x, x])
        table = st.table(logs, y, np.ones_like(y))
        d = st.analyze(table, aux, aux["clean"], aux["clean"], reps=48)
        self.assertTrue(d["original"]["passed"] and d["original"]["control"])
        self.assertTrue(d["cross"]["crossed"])
        self.assertEqual(
            d["cross"]["main"]["contrast"]["natural_minus_h4"]["gain"]["ci95"], [2, 2]
        )
        self.assertEqual(
            d["human"]["main"]["contrast"]["votes_minus_natural"]["gain"]["point"], 1
        )
        self.assertEqual(
            d["original"]["main"]["contrast"]["natural"]["gain"]["point"], 1
        )
        assert_privacy_clean(d)

    def test_overlap(self):
        x = np.ones(3, bool)
        with self.assertRaises(AssertionError):
            st.contrast({}, {"x": x, "y": x}, [])


if __name__ == "__main__":
    unittest.main()
