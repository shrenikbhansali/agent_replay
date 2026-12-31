"""Synthetic SQuAD v1.1 checks. No examples or external dependencies."""
from itertools import product
import string
import unittest

from rank2 import span_metric as m


class SpanMetricTest(unittest.TestCase):
    def test_order(self):
        self.assertEqual(m.normalize("\tAn\t A\n ThE\u00a0name..."), "name")
        self.assertEqual(m.normalize("The-name, a_lso! THE 3.14"), "thename also 314")
        self.assertEqual(m.normalize("Theater and anvil"), "theater and anvil")
        self.assertEqual(m.normalize(string.punctuation), "")
        self.assertEqual(m.normalize("Straße—THE Café’s"), "straße— café’s")
        self.assertEqual(m.exact("Straße", "STRASSE"), 0)
        self.assertEqual(m.exact("é", "e\u0301"), 0)

    def test_empties(self):
        self.assertEqual(m.score("", [""]), (1, 0.0))
        self.assertEqual(m.score("The!", ["A", "foo"]), (1, 0.0))
        self.assertEqual(m.score("", ["foo"]), (0, 0.0))
        self.assertEqual(m.f1("named", "?"), 0)
        self.assertFalse(m.supported("an!", "an answer"))

    def test_multiple(self):
        self.assertEqual(m.score("Blue kite", iter(["red", "the kite blue"])), (0, 1.0))
        self.assertEqual(m.score("Blue kite", ["red", "The blue kite."]), (1, 1.0))
        self.assertEqual(m.score("foo foo foo", ["foo bar", "foo foo"]),
                         (0, 2*(2/3)/(2/3+1)))
        self.assertEqual(m.f1("fox red", "red"), 2/3)
        self.assertEqual(m.f1("fox", "red"), 0.0)

    def test_exhaustive_multiset(self):
        words = [w for n in range(5) for w in product(("ice", "blue"), repeat=n)]
        for pred, ref in product(words, repeat=2):
            remaining = list(ref)
            for x in pred:
                if x in remaining:
                    remaining.remove(x)
            common = len(ref)-len(remaining)
            expected = 2*common/(len(pred)+len(ref)) if common else 0
            em, f = m.score(" ".join(pred), [" ".join(ref)])
            self.assertEqual(em, int(pred == ref))
            self.assertAlmostEqual(f, expected)
            self.assertEqual(f, m.f1(" ".join(pred), " ".join(ref)))

    def test_matching(self):
        self.assertEqual(m.matches("go go", "up, go, the go! go."), (1, 2))
        self.assertEqual(m.matches("ice blue", "ice-blue"), ())
        self.assertTrue(m.supported("Ice-blue", "the iceblue door"))
        self.assertFalse(m.supported("art", "cart"))
        self.assertFalse(m.supported("sky blue", "blue sky"))
        self.assertFalse(m.supported("ice blue", "ice very blue"))
        self.assertFalse(m.supported("ice", ""))

    def test_contract(self):
        for bad in ("a single reference", {"text": "x"}, [None], ["x", 1], b"abc", None):
            with self.assertRaises(TypeError):
                m.score("x", bad)
        with self.assertRaises(ValueError):
            m.score("x", iter(()))
        with self.assertRaises(TypeError):
            m.score(None, [""])
        with self.assertRaises(TypeError):
            m.matches("", None)


if __name__ == "__main__":
    unittest.main()
