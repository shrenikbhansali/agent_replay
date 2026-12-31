"""Synthetic-only grade-free checks for bag_words."""
from __future__ import annotations

from collections import Counter
from itertools import permutations, product
import json
import re
import unittest
from unittest.mock import patch

from rank2 import bag_words as b
from rank2.helm_controls import _normalize, flags


class BagWords(unittest.TestCase):
    def check(self, text, row, **kw):
        result = b.shuffle("fixed question", text, row, **kw)
        scrambled, order, r = result
        words = text.split()
        self.assertEqual(len(text), len(scrambled))
        self.assertEqual(Counter(words), Counter(scrambled.split()))
        self.assertEqual(sorted(order), list(range(len(words))))
        self.assertEqual(scrambled.split(), [words[i] for i in order])
        self.assertEqual(sorted(re.findall(r"\s+", text)), sorted(re.findall(r"\s+", scrambled)))
        self.assertEqual(text[:len(text)-len(text.lstrip())], scrambled[:len(text)-len(text.lstrip())])
        self.assertEqual(text[len(text.rstrip()):], scrambled[len(text.rstrip()):])
        old, new = flags([row, row], [text, scrambled]).support
        self.assertEqual(r["lost"], int((old & ~new).sum()))
        self.assertEqual(r["gained"], int((new & ~old).sum()))
        if kw.get("protect", True):
            self.assertEqual(old.tolist(), new.tolist())
        self.assertEqual(r["changed"], scrambled != text)
        pairs = set(zip(order, order[1:]))
        self.assertEqual(r["retained"], sum((i, i+1) in pairs for i in range(len(words)-1)))
        self.assertGreaterEqual(r["retained"], r["forced"])
        self.assertEqual(r["moved"], sum(i != j for i, j in enumerate(order)))
        self.assertEqual(r["different"], sum(x != y for x, y in zip(words, scrambled.split())))
        return result

    def test_all_occurrences_and_raw_substrings(self):
        p = "  before New\t THE \nYork! City,\tafter   NEW York\ncity  last \n"
        row = ["New York", "york city", "NEW", "", "the", "the after city", "city new",
               "!!!", "New York", "x"*20000] + [""]*21
        z = self.check(p, row)
        self.assertTrue(z.metrics["changed"])
        self.assertEqual(z.metrics["largest_block"], 4)
        self.assertEqual(z.metrics["forced"], 5)
        self.assertIn("New\t THE \nYork! City,", z.text)
        self.assertIn("NEW York\ncity", z.text)
        self.assertEqual(z.text, b.shuffle("fixed question", p, row[::-1]).text)
        p = "red red red red blue green"
        z = self.check(p, ["red red", "red red red"])
        self.assertIn("red red red red", z.text)
        self.assertEqual(z.metrics["largest_block"], 4)
        self.assertEqual(self.check("red blue red blue", ["red blue"]).metrics["units"], 2)

    def test_unicode(self):
        symbol = "\ufdfa"
        norm = _normalize(symbol).split()
        self.assertGreater(len(norm), 1)
        p = f"start {symbol}\u00a0ＦＯＸ! and a DOG end"
        row = [norm[-1]+" fox", "fox and dog", "dog fox", "FO", "FOX!", "a"]
        z = self.check(p, row)
        self.assertIn(symbol+"\u00a0ＦＯＸ! and a DOG", z.text)
        self.assertEqual(z.metrics["largest_block"], 5)
        self.assertTrue(z.metrics["changed"])

    def test_false_positives_and_fallback(self):
        row = ["right left", "right left", "", "the"]
        z = self.check("left right", row)
        self.assertTrue(z.metrics["fallback"])
        self.assertGreater(z.metrics["rejected"], 0)
        self.assertEqual(z.order, (0, 1))
        free = self.check("left right", row, protect=False)
        self.assertEqual(free.text, "right left")
        self.assertEqual(free.metrics["gained"], 2)
        z = self.check("left right", ["left right", "right left"])
        self.assertEqual(z.metrics["trials"], 0)
        free = self.check("left right", ["left right", "right left"], protect=False)
        self.assertEqual((free.metrics["lost"], free.metrics["gained"]), (1, 1))
        for p in ("", "\n\t ", " only ", "word\tword word"):
            self.assertTrue(self.check(p, ["", "!!!", "the"]).metrics["fallback"])

    def test_paired_priorities_and_independence(self):
        p = "zero  one\t two three\nfour five six seven eight"
        row = ["one two three", "two three four", "five", "a", ""]
        for seed in [21, 99, -1]:
            blank = self.check(p, ["", "!"], seed=seed)
            free = self.check(p, row, seed=seed, protect=False)
            self.assertEqual(blank.order, free.order)
            self.assertEqual(blank.text, free.text)
            self.assertEqual(re.split(r"\S+", p), re.split(r"\S+", free.text))
            self.assertEqual(free, self.check(p, row, seed=seed, protect=False))
            # Protected blocks take the first member's ordinary priority.
            first = [(0, 1), (1, 5), (5, 6), (6, 7), (7, 8), (8, 9)]
            ordinary = list(b._orders("key", seed, 9, b._units(9, []), 6))
            bound = list(b._orders("key", seed, 9, first, 6))
            for x, y in zip(ordinary, bound):
                self.assertEqual([i for i in x if i not in [2, 3, 4]], [first[j][0] for j in y])

    def test_exhaustive_selection(self):
        # Exhaust all four-unit permutations with repeated values and
        # absent phrases that can forbid otherwise desirable swaps.
        def all_orders(q, seed, n, units, attempts):
            return permutations(range(len(units)))
        with patch.object(b, "_orders", all_orders):
            for words in product(("x", "y", "z"), repeat=4):
                p = " ".join(words)
                absent = [a+" "+c for a, c in product("xyz", repeat=2)
                          if a+" "+c not in p and a == "x"]
                row = ["", "x", "z"] + absent
                original = flags([row], [p]).support[0].tolist()
                rank, answer = None, tuple(range(4))
                for ids in permutations(range(4)):
                    candidate = " ".join(words[j] for j in ids)
                    if candidate == p or flags([row], [candidate]).support[0].tolist() != original:
                        continue
                    kept = sum(ids.index(i+1) == ids.index(i)+1 for i in range(3))
                    delta = sum(words[j] != words[i] for i, j in enumerate(ids))
                    moved = 4-sum(i == j for i, j in enumerate(ids))
                    key = (-kept, delta, moved)
                    if rank is None or key > rank:
                        answer, rank = ids, key
                self.assertEqual(self.check(p, row, attempts=24).order, answer)

    def test_aggregate(self):
        q = ["q1", "q2", "q3"]
        p = ["left right", "red fox walks over brown hills", "  "]
        a = [["right left", ""], ["red fox", "brown hills"], ["x", ""]]
        for mode in [False, True]:
            texts, report = b.batch(q, p, a, protect=mode)
            other, record = b.batch(q[::-1], p[::-1], a[::-1], protect=mode)
            self.assertEqual(texts, other[::-1])
            self.assertEqual(report, record)
            self.assertEqual(report["slots"], 6)
            self.assertEqual(report["words"], 8)
            self.assertEqual(report["adjacent"], 6)
            self.assertEqual(report["largest_block"], 2 if mode else 1)
            self.assertEqual(report["changed"], 1 if mode else 2)
            self.assertEqual(report["rows_changed_support"] == 0, mode)
            self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)
        report = b.batch(["q"], [""], [[""]])[1]
        self.assertIsNone(report["retained_fraction"])
        self.assertIsNone(report["moved_fraction"])

    def test_invalid(self):
        for kw in (dict(attempts=0), dict(attempts=1.5), dict(protect=1), dict(seed=True)):
            with self.assertRaises(ValueError):
                b.shuffle("q", "words", [""], **kw)
        for row in ([], ["", None], "not a row"):
            with self.assertRaises(ValueError):
                b.shuffle("q", "words", row)
        with self.assertRaises(ValueError):
            b.batch(["q"], ["words", "words"], [["a"], ["b"]])


if __name__ == "__main__":
    unittest.main()
