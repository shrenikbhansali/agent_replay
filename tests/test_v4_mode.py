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
