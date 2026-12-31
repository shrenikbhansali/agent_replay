"""Offline synthetic checks for the SQuAD protected paragraph control."""
from __future__ import annotations

from collections import Counter
from itertools import permutations, product
import json
import re
import unittest
from unittest.mock import patch

from rank2 import span_shuffle as sh
from rank2.span_metric import matches, normalize


class SpanShuffleTest(unittest.TestCase):
    def checked(self, context, answers, **kwargs):
        result = sh.shuffle(context, answers, **kwargs)
        text, m = result.text, result.metrics
        self.assertEqual(len(context), len(text))
        self.assertEqual(Counter(context.split()), Counter(text.split()))
        self.assertEqual(Counter(re.findall(r"\s+", context)), Counter(re.findall(r"\s+", text)))
        self.assertEqual(re.match(r"\s*", context)[0], re.match(r"\s*", text)[0])
        self.assertEqual(re.search(r"\s*\Z", context)[0], re.search(r"\s*\Z", text)[0])
        unique = {normalize(a): a for a in answers if normalize(a)}
        before = [len(matches(a, context)) for a in unique.values()]
        after = [len(matches(a, text)) for a in unique.values()]
        self.assertEqual(before, after)
        self.assertEqual(sum(before), m["occurrences_before"])
        self.assertEqual(sum(after), m["occurrences_after"])
        self.assertEqual(sum(bool(i) for i in before), m["supported_before"])
        self.assertEqual(sum(bool(i) for i in after), m["supported_after"])
        self.assertEqual(m["lost"] + m["gained"] + m["multiplicity_changed"], 0)
        self.assertEqual(m["normalized"], len(unique))
        self.assertEqual(m["distinct"], len(set(answers)))
        self.assertEqual(m["slots"], len(answers))
        self.assertEqual(m["changed"], context != text)
        self.assertEqual(m["fallback"], context == text)
        self.assertEqual(m["words"], len(text.split()))
        self.assertEqual(m["adjacent"], max(len(text.split())-1, 0))
        self.assertEqual(m["forced"], m["words"] - m["units"])
        self.assertLessEqual(m["forced"], m["retained"])
        self.assertLessEqual(m["retained"], m["adjacent"])
        self.assertEqual(m["different"], sum(a != b for a, b in zip(context.split(), text.split())))
        self.assertGreaterEqual(m["moved"], m["different"])
        self.assertEqual(json.loads(json.dumps(m, allow_nan=False)), m)
        self.assertTrue(all(type(x) in (bool, int) for x in m.values()))
        return result

    def test_multiple_questions_overlap_and_whitespace(self):
        ctx = "  where?  New\tTHE   York!\nCity, odd  NEW   York City  end.\n"
        pooled = ["NEW York", "", "the", "NEW", "new York", "!!!",
                  "YORK city", "yOrk", "city york", "York!, City,"] * 2
        text, m = self.checked(ctx, pooled)
        self.assertTrue(m["changed"])
        self.assertIn("New\tTHE   York!\nCity,", text)
        self.assertIn("NEW   York City", text)
        self.assertEqual(m["protected_blocks"], 2)
        self.assertEqual(m["protected_words"], 7)
        self.assertEqual(m["forced"], 5)
        self.assertEqual(m["largest_block"], 4)
        self.assertEqual(m["trials"], 32)
        self.assertEqual(text, sh.shuffle(ctx, iter(reversed(pooled))).text)
        self.assertEqual(text, sh.shuffle(ctx, set(pooled)).text)
        self.assertEqual(text, sh.shuffle(ctx, pooled, seed=2026123211, attempts=32).text)

    def test_span_normalization(self):
        # An article between non-ASCII punctuation marks splits one raw
        # word into two tokens. Width variants remain distinct in SQuAD.
        self.assertEqual(normalize("word—an—other").split(), ["word—", "—other"])
        self.assertNotEqual(normalize("ＦＯＸ"), normalize("fox"))
        ctx = "zero \t word—an—other\u00a0THE\nDOG! two FＯＸ three \t"
        row = ["—other dog", "dog", "fox", "the", "!!!", "dog word—"]
        result = self.checked(ctx, row)
        self.assertIn("word—an—other\u00a0THE\nDOG!", result.text)
        self.assertEqual(result.metrics["largest_block"], 3)
        self.assertEqual(result.metrics["supported_before"], 2)
        self.assertTrue(result.metrics["changed"])
        self.assertFalse(result.metrics["unmapped"])

    def test_overlaps_and_touching_blocks(self):
        text, m = self.checked("red red red red yellow green", ["red red", "red red red"])
        self.assertIn("red red red red", text)
        self.assertEqual(m["occurrences_before"], 5)
        self.assertEqual(m["largest_block"], 4)
        text, m = self.checked("red blue red blue odd", ["red blue"])
        self.assertEqual(m["units"], 3)
        self.assertEqual(m["protected_blocks"], 2)
        self.assertEqual(m["occurrences_before"], 2)
        self.assertTrue(m["changed"])

    def test_same_presence_extra_match_and_absence(self):
        # Two matching occurrences remain supported but a new overlap is
        # created at a boundary. A support-only check would accept it.
        with patch.object(sh, "_orders", return_value=[(2, 0, 1)]):
            ctx = "red red red blue red"
            self.assertEqual(len(matches("red red", ctx)), 2)
            self.assertEqual(len(matches("red red", "red red red red blue")), 3)
            _, m = self.checked(ctx, ["red red"])
            self.assertTrue(m["fallback"])
            self.assertEqual(m["rejected"], 1)
        _, m = self.checked("left right", ["right left", "THE", ""])
        self.assertTrue(m["fallback"])
        self.assertGreater(m["rejected"], 0)
        for c in ("", " \t\n", "   one  ", "same\tsame same"):
            self.assertTrue(self.checked(c, ["", "a", "the", "!!!"]).metrics["fallback"])
        _, m = self.checked("x y z", ["X y Z", "zzz"])
        self.assertEqual(m["trials"], 0)
        self.assertTrue(m["fallback"])

    def test_best_exhaustive_and_stable_ties(self):
        def all_orders(context, seed, n, units, attempts):
            return permutations(range(len(units)))

        with patch.object(sh, "_orders", all_orders):
            for words in product(("x", "y", "z"), repeat=4):
                ctx = " ".join(words)
                answers = ["x x", "y z", "z x", "y", "", "!!!"]
                # Enumerate permutations of raw occurrences, retaining all
                # within-span adjacencies. Reference uses only span_metric.
                edges = {(i, i+1) for a in answers for j in matches(a, ctx)
                         for i in range(j, j+len(normalize(a).split())-1)}
                expected = tuple(len(matches(a, ctx)) for a in answers)
                best, out, measures = None, ctx, (3, 0, 0)
                for p in permutations(range(4)):
                    adjacent = set(zip(p, p[1:]))
                    if not edges <= adjacent:
                        continue
                    text = " ".join(words[i] for i in p)
                    if text == ctx or tuple(len(matches(a, text)) for a in answers) != expected:
                        continue
                    kept = sum(i+1 == j for i, j in adjacent)
                    diff = sum(x != y for x, y in zip(words, text.split()))
                    moved = 4 - sum(i == j for i, j in enumerate(p))
                    key = (-kept, diff, moved)
                    if best is None or key > best:
                        best, out, measures = key, text, (kept, diff, moved)
                actual = self.checked(ctx, answers)
                self.assertEqual(actual.text, out)
                self.assertEqual(actual.metrics["forced"], len(edges))
                self.assertEqual(tuple(actual.metrics[x] for x in
                                       ("retained", "different", "moved")), measures)

    def test_paragraph_key_and_unmapped(self):
        ctx = "zero one two three four five six seven eight nine"
        row = ["", "missing", "two three four"]
        result = self.checked(ctx, row)
        self.assertEqual(result, sh.shuffle(ctx, list(row)))
        self.assertNotEqual(result.text, self.checked(ctx, row, seed=31).text)
        self.assertEqual(result.metrics["retained"], 2)
        with patch.object(sh, "normalize", lambda x: "changed" if x == "nine" else normalize(x)):
            fallback = self.checked(ctx, row)
            self.assertTrue(fallback.metrics["unmapped"])
            self.assertTrue(fallback.metrics["fallback"])

    def test_invalid(self):
        for bad in ["oops", [], {}, None, 1, [None], ["", 0], [["answer"]]]:
            with self.assertRaises(ValueError):
                sh.shuffle("text", bad)
        for opts in [dict(seed=True), dict(seed="1"), dict(attempts=0),
                     dict(attempts=2.5), dict(attempts=True), dict(attempts=2**64+1)]:
            with self.assertRaises(ValueError):
                sh.shuffle("text", ["answer"], **opts)
        with self.assertRaises(ValueError):
            sh.shuffle(None, ["answer"])


if __name__ == "__main__":
    unittest.main()
