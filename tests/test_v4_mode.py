import numpy as np
from v4 import mode_data as data
from v4 import report_mode as report
import unittest
from itertools import zip_longest
from collections import Counter
from v4 import mode_data as d


class EightPaths(unittest.TestCase):
    def setUp(self):
        self.h = [[3, 7], [4, 7], [5, 7], [6, 7]]
        self.x = [11, 12, 13, 99]
        self.y = [11, 12, 13, 15, 16, 17, 99]
        self.a, self.b = [30, 31], [31, 30]
        self.t = (1, self.a, self.b, self.h, [self.x, self.y], "tie")

    def test_program_is_third_display(self):
        tags = {
            t + str(i): [{"pass": 2 * j + i}]
            for j, t in enumerate(("free", "answer", "program"))
            for i in (0, 1)
        }
        meta = np.zeros((6, 1), int)
        result = report.block({("MF", 1): (tags, meta, meta)}, ["MF"], [1], "pass")
        np.testing.assert_array_equal(result["MF"][0].ravel(), np.arange(6))

    def test_empirical_histograms(self):
        def direct(rows, p):
            c = Counter()
            for msg, path, w in rows:
                if p == msg:
                    assert len(set(w)) == 1
                    c[tuple(path)] += int(8 * w[0])
            return c

        for slot in "FL":
            m, p = [d.manifest([self.t], arm + slot) for arm in "MP"]
            self.assertEqual(m[1]["fixed"], p[1]["fixed"])
            self.assertNotEqual(m[1]["weights"], p[1]["weights"])
            self.assertEqual(m[1]["schedule"], p[1]["schedule"])
            for msg in (self.a, self.b):
                rare, common = (
                    (self.x, self.y)
                    if (msg == self.a) == (slot == "F")
                    else (self.y, self.x)
                )
                left, right = [direct(z[0], msg) for z in (m, p)]
                self.assertEqual(len(left), 8)
                self.assertEqual(set(left), set(right))
                for c, policy in zip((left, right), (rare, common)):
                    self.assertEqual(sum(c.values()), 64)
                    self.assertEqual(c.most_common(1), [(tuple([6, 7] + common), 17)])
                    self.assertEqual(
                        sum(k for h, k in c.items() if h[2:] == tuple(rare)), 24
                    )
                    self.assertEqual(c[tuple([3, 7] + policy)], 15)

                def hist(c):
                    seq = [x for x, k in c.items() for _ in range(k)]
                    return [Counter(t) for t in zip_longest(*seq, fillvalue=None)]

                self.assertEqual(hist(left), hist(right))

    def test_singles_constant_with_disjoint_histories(self):
        singles = [(2, self.a, self.b, self.h, [self.y] * 2, "only1")]
        self.assertTrue(
            all(
                d.manifest([self.t] + singles, a)[0][-16:]
                == d.manifest([self.t] + singles, "MF")[0][-16:]
                for a in d.ARMS
            )
        )
        self.assertEqual(
            len({d.manifest([self.t] + singles, a)[1]["fixed"] for a in d.ARMS}), 2
        )
        self.assertEqual(
            len({d.manifest([self.t] + singles, a)[1]["full"] for a in d.ARMS}), 1
        )

    def test_reject_changed_path(self):
        z = d.matrix("PF", True)
        z[2, 0, 1] += 1
        with self.assertRaises(AssertionError):
            d.assemble(self.a, self.b, self.h, [self.x, self.y], True, "PF", z)


class ModeEffects(unittest.TestCase):
    def test_eight_calls_and_mirror(self):
        winners = np.arange(14) % 2
        y = {}
        for arm in data.ARMS:
            majority = int(arm.endswith("F"))
            uses = 1 - majority if arm.startswith("M") else majority
            choice = np.repeat([uses, uses, majority], 2) ^ np.tile([0, 1], 3)
            copy = np.tile(choice[None, :, None], (3, 1, len(winners)))
            tags = np.zeros_like(copy)
            tags[:, 4:] = 3
            y[arm] = [(copy == winners).astype(int), tags, copy]
        z = report.summarize(y, winners, np.arange(14))
        self.assertTrue(z["primary"] and z["forced"] and z["auxiliary"])
        self.assertTrue(z["passed"]["specific"])
        self.assertEqual(z["exchange"]["modal_exact"]["n"], 42)
        self.assertEqual(z["reverse"]["cases"]["n"], 0)
        changed = {a: [1 - x, g, 1 - t] for a, (x, g, t) in y.items()}
        v = report.summarize(changed, winners, np.arange(14))
        self.assertFalse(v["primary"])
        self.assertEqual(v["reverse"]["modal_exact"]["n"], 42)
        self.assertEqual(v["exchange"]["cases"]["n"], 0)
        y["ML"][1][2, 1, 3] = 1
        y["PF"][2][0, 0, 4] = -1
        x = report.summarize(y, winners, np.arange(14))["exchange"]
        self.assertEqual(x["cases"]["n"], 42)
        self.assertEqual(x["modal_exact"]["n"], 40)


if __name__ == "__main__":
    unittest.main()
