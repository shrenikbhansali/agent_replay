"""Synthetic checks for the independent SQuAD replay. No archive access."""
from __future__ import annotations

from fractions import Fraction
import json
import unittest

import numpy as np

from rank2.span_replay import replay


def _scores(n):
    return {tag: {arm: np.zeros((n, 10)) for arm in ("q", "e", "b")}
            for tag in ("third", "first", "second")}


def _fixture():
    # On history the fourth and fifth readers have equal group-mean EM,
    # despite attaining one and three correct individual predictions.
    correct = [(2, 4, 6, 8), (2, 6, 8), (2, 8), (0, 4, 6, 8)]
    answers = [["yes" if j in row else "no" for j in range(10)] for row in correct]
    # Priority is 8,6,4,0,2,1,3,5,7,9. At width four the two classes tie.
    answers += [["no" if j in (0, 8) else "yes" for j in range(10)],
                ["yes"] * 10, ["no"] * 10, ["yes"] * 10]
    refs = [["YES!"] for _ in answers]
    groups = ["h1", "h1", "h1", "h2", "beta", "alpha", "alpha", "delta"]
    history = [True] * 4 + [False] * 4
    full = [True, False, False, False, True, True, False, False]
    scores = _scores(len(answers))
    return answers, refs, groups, history, full, scores


class ReplayTest(unittest.TestCase):
    def test_fit_and_group_means(self):
        args = _fixture()
        out = replay(*args)
        self.assertEqual(json.loads(json.dumps(out, allow_nan=False)), out)
        self.assertEqual(out["order"], [8, 6, 4, 0, 2, 1, 3, 5, 7, 9])
        self.assertEqual(out["history_em"],
                         ["1/2", "0", "1/2", "0", "2/3", "0", "5/6", "0", "1", "0"])
        whole, full = (out["panels"][s] for s in ("all", "full"))
        self.assertEqual(whole["groups"], ["alpha", "beta", "delta"])
        self.assertEqual(whole["sizes"], [2, 1, 1])
        self.assertEqual(full["groups"], ["alpha", "beta"])
        self.assertEqual(full["sizes"], [1, 1])
        for grade in ("em", "f1"):
            a = whole["group_means"][grade]
            b = full["group_means"][grade]
            self.assertEqual(a["4"]["h"], [.5, 0., 1.])
            self.assertEqual(a["4"]["plurality"], a["4"]["h"])
            self.assertEqual(a["10"]["plurality"], [.5, 1., 1.])
            self.assertEqual(a["4"]["oracle"], [.5, 1., 1.])
            self.assertEqual(b["4"]["plurality"], [1., 0.])
            self.assertEqual(b["10"]["plurality"], [1., 1.])
            self.assertAlmostEqual(whole["means"][grade]["4"]["oracle"], 5/6)
            # All judge scores are tied. Priority, not enrollment index, wins.
            for key in a["4"]:
                if key != "oracle":
                    self.assertEqual(a["4"][key], a["4"]["h"])

    def test_judge_mixture_and_exact_priority(self):
        args = _fixture()
        s = args[-1]
        for tag, bank in s.items():
            bank["q"][4, :] = 1.0
            bank["q"][4, 2] = np.nextafter(1.0, np.inf)
            # first model scores an incorrect reader much higher than the
            # other two score their correct readers. Compare payoff averages.
            if tag == "first":
                bank["e"][4, 8] = 1000
            else:
                bank["e"][4, 6] = 1
            bank["b"][4, 0] = bank["b"][4, 6] = 100
        out = replay(*args)["panels"]["full"]["group_means"]["em"]
        for width in ("4", "10"):
            a = out[width]
            self.assertEqual(a["b"], [1., 1.])
            self.assertEqual(a["e:first"], [1., 0.])
            self.assertEqual(a["e:second"], [1., 1.])
            self.assertEqual(a["e:third"], [1., 1.])
            self.assertEqual(a["e"], [1., 2/3])
        self.assertEqual(out["4"]["q"], [1., 0.])
        self.assertEqual(out["10"]["q"], [1., 1.])

    def test_normalization_empty_votes_and_reference_maxima(self):
        args = _fixture()
        answers, refs, _, _, _, s = args
        refs[4] = ["other", "THE Red-red red fox", "alternative"]
        answers[4] = ["fox redred red", "other", "Ａ", "?", "an red-red",
                      "!", "RED-RED red red", "the", "Red-red!", "A"]
        for bank in s.values():
            bank["q"][4, 0] = 1
            bank["e"][4, 6] = 1
            bank["b"][4, 1] = 1
        out = replay(*args)["panels"]["full"]["group_means"]
        em, f1 = out["em"], out["f1"]
        self.assertEqual(em["4"]["oracle"][1], 0.)
        self.assertEqual(f1["4"]["oracle"][1], 1.)
        self.assertEqual(em["10"]["oracle"][1], 1.)
        self.assertEqual(f1["10"]["b"][1], 1.)
        self.assertEqual(f1["4"]["q"][1], 1.)
        self.assertEqual(f1["4"]["h"][1], .5)
        self.assertAlmostEqual(f1["4"]["e"][1], 2/3)
        self.assertEqual(f1["4"]["plurality"][1], .5)
        self.assertEqual(f1["10"]["plurality"][1], 0.)
        refs[4] = ["the"]
        out = replay(*args)["panels"]["full"]["group_means"]
        self.assertEqual(out["em"]["10"]["plurality"][1], 1.)
        self.assertEqual(out["f1"]["10"]["plurality"][1], 0.)
        self.assertEqual(out["em"]["4"]["plurality"][1], 0.)

    def test_random_one_token_oracle(self):
        rng = np.random.default_rng(43421)
        gloss = ["the", "x", "X.", "y", "z", "---", "y!", "The z"]
        label = np.array([0, 1, 1, 2, 3, 0, 2, 3])
        ix = rng.integers(0, len(gloss), size=(28, 10))
        answers = [[gloss[x] for x in row] for row in ix]
        ids = np.repeat(np.arange(7, dtype=np.int64), np.arange(1, 8))
        train = ids % 2 == 0
        full = rng.random(len(ix)) < .6
        refs = [["Y" if i % 2 else "X"] for i in range(len(ix))]
        scores = {tag: {arm: rng.integers(-1, 2, size=ix.shape)
                        for arm in ("q", "e", "b")} for tag in ("x", "y", "z")}
        z = replay(answers, refs, ids, train, full, scores)
        cls = label[ix]
        hit = cls == (1 + np.arange(len(ix)) % 2)[:, None]
        fit = [sum(Fraction(int(hit[ids == g, j].sum()), g+1) for g in (0, 2, 4, 6))
               for j in range(10)]
        priority = np.array(sorted(range(10), key=lambda j: -fit[j]))
        self.assertEqual(z["order"], priority.tolist())
        for view, eligible in (("full", full & ~train), ("all", ~train)):
            p = z["panels"][view]
            group_keys = np.unique(ids[eligible])
            self.assertEqual(p["groups"], group_keys.tolist())
            for w in (4, 10):
                menu = priority[:w]
                rows = np.arange(len(ix))
                votes = (cls[:, menu, None] == cls[:, None, menu]).sum(axis=-1)
                vals = dict(h=hit[:, menu[0]], oracle=hit[:, menu].any(axis=1),
                            plurality=hit[rows, menu[votes.argmax(axis=1)]])
                for arm in ("q", "e", "b"):
                    for judge in scores:
                        pos = scores[judge][arm][:, menu].argmax(axis=1)
                        vals[f"{arm}:{judge}"] = hit[rows, menu[pos]]
                    vals[arm] = np.mean([vals[f"{arm}:{j}"] for j in scores], axis=0)
                for metric in ("em", "f1"):
                    column = p["group_means"][metric][str(w)]
                    self.assertEqual(set(vals), set(column))
                    for name, v in vals.items():
                        target = [np.mean(v[eligible & (ids == g)]) for g in group_keys]
                        np.testing.assert_allclose(column[name], target, rtol=0, atol=1e-14)
                        self.assertAlmostEqual(p["means"][metric][str(w)][name], np.mean(target))

    def test_invariance_and_empty_full(self):
        a, r, g, h, f, s = _fixture()
        first = replay(a, r, g, h, f, s)
        permuted = {tag: {k: v[::-1] for k, v in bank.items()}
                    for tag, bank in reversed(list(s.items()))}
        self.assertEqual(first, replay(a[::-1], r[::-1], g[::-1], h[::-1], f[::-1], permuted))
        none = replay(a, r, g, h, [False]*8, s)["panels"]["full"]
        self.assertEqual(none["groups"], [])
        self.assertEqual(none["group_means"]["em"]["4"]["h"], [])
        self.assertIsNone(none["means"]["em"]["4"]["h"])

    def test_invalid_inputs(self):
        a, r, g, h, f, s = _fixture()
        for args in [(a[:-1], r, g, h, f, s), (a, r, g[:-1], h, f, s),
                     (a, r, g, np.zeros(8, bool), f, s),
                     (a, r, g, h, [1]*8, s), (a, r, g, h, f, {}),
                     ([a[0][:9]] + a[1:], r, g, h, f, s), (a, [[]]+r[1:], g, h, f, s)]:
            with self.assertRaises(ValueError):
                replay(*args)
        g[0] = "beta"
        with self.assertRaises(ValueError):
            replay(a, r, g, h, f, s)
        g[0] = "h1"
        for bad in [np.ones((8, 9)), np.full((8, 10), np.nan), np.full((8, 10), np.inf)]:
            s["first"]["q"] = bad
            with self.assertRaises(ValueError):
                replay(a, r, g, h, f, s)


if __name__ == "__main__":
    unittest.main()
