"""Verify the universal rank criterion on all orientations of small multigraphs."""

import unittest
from itertools import combinations, combinations_with_replacement, product, permutations

import numpy as np

from exchanges import columns, ladder, lhs, subsets
from check_exchanges import assign, certificate


class TestFamilies(unittest.TestCase):
    def test_enumeration(self):
        vertices = list(range(3))
        for graph in combinations_with_replacement(list(combinations(vertices, 2)), 6):
            for common in ([1, 1, 1], [0, 1, 2], [2, 0, 0]):
                available = set()
                for directions in product(*graph):
                    available.add(
                        tuple(common[i] + directions.count(i) for i in vertices)
                    )
                targets = ladder(3, sum(common) + len(graph), 1, 1).tolist()
                expect = set(permutations(targets)) <= available
                slack, _ = certificate(common, graph, targets)
                self.assertEqual(min(slack) >= 0, expect)
                for t in permutations(targets):
                    path = assign(common, graph, t)
                    self.assertEqual(path is not None, t in available)
                    if path is not None:
                        self.assertEqual(
                            t, tuple(common[i] + path.count(i) for i in vertices)
                        )

    def test_common_requirement(self):
        # Every edge remains internal to one connected component. Total demand
        # and all individual degrees look OK, but one split costs too many wins.
        graph = [(0, 1)] * 5 + [(2, 3)] * 5
        lo = [0, 0, 0, 0]
        tgt = [1, 2, 3, 4]
        s, _ = certificate(lo, graph, tgt)
        self.assertTrue(s[0] >= 0 and s[1] < 0 and s[2] >= 0)
        self.assertIsNone(assign(lo, graph, tgt))
        self.assertIsNotNone(assign(lo, graph, [1, 4, 2, 3]))

    def test_minimum_column(self):
        pts = np.array([[3, 2, 1], [2, 2, 2], [1, 0, 4], [1, 1, 3], [1, 0, 4]])
        b = dict(p=pts, start=np.array([0, 2]), slots=np.array([0, 2, 2, 0, 3]))
        c = columns(b)
        self.assertEqual(c["edge"].sum(), 2)
        self.assertEqual(len(c["row"]), 6)
        s = subsets(3)
        expected = np.minimum(s @ pts[c["a"]].T, s @ pts[c["c"]].T)
        np.testing.assert_array_equal(lhs(c, s), expected)
        for gap in (1, 2, 6):
            target = ladder(13, 18454, gap, 9)
            self.assertEqual(sum(target), 18454)
            self.assertTrue(
                np.min(np.diff(target)) >= gap and target[-1] - target[-2] >= 9
            )


if __name__ == "__main__":
    unittest.main()
