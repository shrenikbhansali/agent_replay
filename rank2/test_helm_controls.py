"""Synthetic reference tests for every fixed HELM rule and prefix width."""
from itertools import permutations, product
import re
import string
import unicodedata
import unittest

import numpy as np

from rank2.helm_controls import controls, flags, preclude


def tokens(s):
    s = unicodedata.normalize("NFKC", s).lower()
    s = "".join(c for c in s if c not in string.punctuation)
    return tuple(re.sub(r"\b(the|an|a)\b", " ", s).split())


def slow(row, order, passage, score):
    """Recompute each eligible set, all class counts and argmax from scratch."""
    text = [tokens(a) for a in row]
    p = tokens(passage)
    blank = [not a.strip() for a in row]
    support = [bool(a) and any(p[r:r+len(a)] == a for r in range(len(p))) for a in text]
    h = order[0]

    def vote(indices):
        if not indices:
            return h
        keys = [text[j] for j in indices]
        return max(indices, key=lambda j: keys.count(text[j]))

    paths = []
    for width in range(1,len(order)+1):
        prefix = order[:width]
        nonempty = [j for j in prefix if not blank[j]]
        supported = [j for j in prefix if support[j]]
        normalized = [j for j in prefix if text[j]]
        length = lambda j: len(row[j].strip())
        paths.append(dict(nonempty=(nonempty or [h])[0],
                          shortest=min(nonempty or [h], key=length),
                          longest=max(nonempty or [h], key=length),
                          plurality=vote(normalized),
                          containment=(supported or [h])[0],
                          supported_plurality=vote(supported or normalized),
                          preclude=max(nonempty or list(prefix), key=score.__getitem__)))
    return {k: [r[k] for r in paths] for k in paths[0]}, blank, support


class Controls(unittest.TestCase):
    def compare(self, ans, order, passages, score):
        order = np.asarray(order)
        score = np.asarray(score)
        fixed = controls(ans, order, passages)
        plain = controls(ans, order)
        self.assertEqual(set(plain), {"nonempty", "shortest", "longest", "plurality"})
        self.assertEqual(set(fixed), set(plain) | {"containment", "supported_plurality"})
        for key in plain:
            np.testing.assert_array_equal(fixed[key], plain[key])
        fixed["preclude"] = preclude(ans, order, score)
        oracle = [slow(row, list(order), p, s) for row,p,s in zip(ans, passages, score)]
        for key, path in fixed.items():
            self.assertEqual(path.dtype.kind, "i")
            np.testing.assert_array_equal(path, [x[key] for x,_,_ in oracle], err_msg=key)
        blank, support = flags(ans, passages)
        self.assertEqual(blank.dtype, np.dtype(bool))
        self.assertEqual(support.dtype, np.dtype(bool))
        np.testing.assert_array_equal(blank, [x for _,x,_ in oracle])
        np.testing.assert_array_equal(support, [x for _,_,x in oracle])
        np.testing.assert_array_equal(preclude(ans, order, np.zeros_like(score)), plain["nonempty"])

    def test_exhaustive_small_menus(self):
        for t in range(1,5):
            ans = list(product(["", "!", "cat", "dog"], repeat=t))
            score = np.array([[{"":5, "!":4, "cat":1, "dog":1}[s] for s in r] for r in ans])
            for order in permutations(range(t)):
                self.compare(ans, order, ["dog"]*len(ans), score)

    def test_random_paths(self):
        rng = np.random.default_rng(910283)
        pool = ["", " \t", "THE", "a.", "u.s.", "US", "Ａ ＣＡＴ", "cat", "dog",
                " red fox ", "fox", "The RED FOX.", "FOX!", "red-fox", "café",
                "cafe\u0301", "a\ncat", "an animal", "0", "🪐", "猫", "Ｓｔｒａßｅ"]
        for t in [1, 2, 3, 5, 8, 17, 31]:
            for _ in range(5):
                ans = rng.choice(pool, (18,t)).tolist()
                passages = [" ".join(rng.choice(pool, int(rng.integers(0,9)))) for _ in ans]
                score = rng.integers(-3,4,(len(ans),t)).astype(np.float64)/3
                self.compare(ans, rng.permutation(t), passages, score)

    def test_whole_tokens_normalization_and_blanks(self):
        ans = [["", "\u2003\n", "a", "the", "!!!", "AT", "Cats", "CAT", "red fox",
                "dog fox", "red", "ＣＡＴ", "red-fox", "US", "straße", "STRASSE",
                "a CAFE\u0301", "cat—dog", "theatre", "an THE!"]]
        p = ["The cat—dog CAT! red the fox U.S. café Straße theatre"]
        x = flags(ans,p)
        self.assertEqual(x.blank[0].nonzero()[0].tolist(), [0,1])
        self.assertEqual(x.support[0].nonzero()[0].tolist(), [7,8,10,11,13,14,16,17,18])
        self.compare(ans, np.arange(len(ans[0])), p, [list(range(len(ans[0])))])

    def test_late_plurality_ties_and_support(self):
        # First blue supporter precedes red. Red temporarily overtakes blue,
        # then loses a tie to it. Green wins the supported vote as soon as it appears.
        ans = [["green", "red", "green!", "BLUE", "The red", "blue.", "a green"]]
        order = [3,1,4,0,5,2,6]
        path = controls(ans, order, ["A green hill"])
        self.assertEqual(path["plurality"][0].tolist(), [3,3,1,1,3,3,0])
        self.assertEqual(path["supported_plurality"][0].tolist(), [3,3,1,0,0,0,0])
        self.assertEqual(path["containment"][0].tolist(), [3,3,3,0,0,0,0])
        self.compare(ans, order, ["A green hill"], [[0]*7])

    def test_blank_prefix_and_numeric_precision(self):
        ans = [["\t", "", "\n", " ! ", "a", "é"], [""]*6]
        order = [1,2,0,4,5,3]
        big = 2**63
        score = np.array([[big+3,big,big+4,big+1,big,big+1]]*2, dtype=np.uint64)
        self.assertEqual(preclude(ans, order, score).tolist(), [[1,2,2,4,5,5],[1,2,2,2,2,2]])
        path = controls(ans,order,["",""])
        self.assertEqual(path["nonempty"][0].tolist(), [1,1,1,4,4,4])
        self.assertEqual(path["plurality"][0].tolist(), [1,1,1,1,5,5])
        self.assertTrue(all(np.all(v[1] == 1) for v in path.values()))
        self.compare(ans, order, ["",""], score)

    def test_no_input_mutation_and_stripped_length(self):
        ans = np.array([[" \tx \n", "  y ", "ab", "g.h", "e\u0301"]])
        order = np.array([4,2,1,0,3])
        score = np.array([[0.3,0.3,0.3,0.3,0.3]])
        for a in [ans, order, score]:
            a.flags.writeable = False
        path = controls(ans,order)
        self.assertEqual(path["shortest"][0].tolist(), [4,4,1,1,1])
        self.assertEqual(path["longest"][0].tolist(), [4,4,4,4,3])
        self.compare(ans,order,["x y"],score)

    def test_invalid_inputs(self):
        ans = [["x", "y"]]
        for order in [[1,1], [-1,0], [1], [[0,1]], [1.0,0.0], [False,True], [1,2]]:
            with self.assertRaises(ValueError):
                controls(ans,order)
            with self.assertRaises(ValueError):
                preclude(ans,order,[[1,2]])
        for score in [[0,1], [[0],[1]], [[np.inf,1]], [[1,np.nan]], [["0","1"]], [[1j,0]]]:
            with self.assertRaises(ValueError):
                preclude(ans,[0,1],score)
        for answers in [[],[[]],["xy"], [["x", "y"], ["z"]], [["x",None]]]:
            with self.assertRaises(ValueError):
                controls(answers,[0,1])
        for passages in [None, [], "x", ["x", "y"], [None]]:
            with self.assertRaises(ValueError):
                flags(ans,passages)


if __name__ == "__main__":
    unittest.main()
