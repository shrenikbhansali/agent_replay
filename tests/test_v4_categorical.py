"""Finite, exhaustive grouped contingency table checks."""

from collections import Counter, defaultdict
from itertools import combinations_with_replacement, permutations, product
import unittest

from tiebench import load_json
from tiebench.categorical import block_bounds, from_counts
from tiebench.check_joint import EXTRA
from v4 import REPORT


class CoarseAssociation(unittest.TestCase):
    def test_certified_values(self):
        count = 0
        data = load_json(REPORT / "joint_information.json")
        for panel in data["panels"].values():
            for card in panel["results"].values():
                for part in card["parts"]:
                    for k in ("triples", *EXTRA):
                        self.assertEqual(from_counts(part["observed"], k), part["bounds"][k])
                        count += 4
        self.assertEqual(count, 2160)

    def test_all_three_type_tables(self):
        # All pairs of partitions of three types. Cover cases where the
        # two events share zero groups, one group, or both groups.
        partitions = ("000", "001", "010", "011", "012")
        n = 4
        margins = list(combinations_with_replacement(range(3), n))
        n_checked = 0
        for left, right in product(margins, repeat=2):
            choices = []
            for y in set(permutations(right)):
                pairs = tuple(zip(left, y))
                p = pairs.count((0, 0))
                r = pairs.count((1, 1))
                choices.append((pairs, (p, p - r)))
            for u, v in product(partitions, repeat=2):
                row = {i: (left.count(i), u[i]) for i in range(3)}
                col = {i: (right.count(i), v[i]) for i in range(3)}
                choices_by_group = defaultdict(list)
                for pairs, scores in choices:
                    tab = Counter((u[a], v[b]) for a, b in pairs)
                    choices_by_group[tuple(sorted(tab.items()))].append(scores)
                for tab, scores in choices_by_group.items():
                    result = block_bounds(row, col, dict(tab), 0, 0, 1, 1)
                    for k, vals in zip(("positive", "net"), zip(*scores)):
                        self.assertEqual(result[k], [min(vals), max(vals)])
                    n_checked += 1
        self.assertEqual(n_checked, 7623)

    def test_invalid_margins(self):
        row = {"P": (2, "one"), "R": (1, "one")}
        with self.assertRaises(ValueError):
            block_bounds(row, row, {("one", "one"): 4}, "P", "P", "R", "R")
        with self.assertRaises(ValueError):
            block_bounds(row, row, {("one", "one"): 3}, "P", "P", "P", "R")
        self.assertEqual(from_counts({}, "SS"), {"positive": [0, 0], "net": [0, 0]})
