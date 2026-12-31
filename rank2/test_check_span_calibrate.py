"""Synthetic checks for calibration replay, without campaign records or examples."""
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.stats import t

from rank2 import span_calibrate as c, veto_nq as nq, check_span_calibrate as check
from rank2.test_span_calibrate import TAGS, comparators


def fixture():
    rng = np.random.default_rng(491)
    groups = np.repeat(list("abcdefghijklm"), [9, 5, 7, 8, 2, 1, 11, 4, 7, 1, 2, 5, 3])
    n = len(groups)
    hist = groups < "i"
    vocab = ["", "the", "x", "2", "café!", "café", "red fox", "fox", "x x", "Ｘ"]
    answers = rng.choice(vocab, (n, 10)).tolist()
    contexts = ["x x x 2 café red fox" for _ in range(n)]
    for i in range(0, n, 2):
        answers[i] = rng.choice(vocab[2:9], 10).tolist()
    refs = [[s] for s in rng.choice(vocab[2:9], n)]
    _, grades = check.replay._grades(answers, refs)
    em = grades[:, :, 0]
    scores = {tag: {arm: rng.normal(size=em.shape)+coef*em
                    for arm, coef in zip(c.ARMS, (.2, .8, .4))} for tag in TAGS}
    scores[TAGS[0]]["e"][~hist] = 0.
    x = c.bank(groups, answers, contexts,
               {a+"/"+tag: score for tag, d in scores.items() for a, score in d.items()})
    rows = [SimpleNamespace(answers=a, context=p, supported=x.support[i].tolist())
            for i, (a, p) in enumerate(zip(answers, contexts))]
    panel = SimpleNamespace(history=hist, full=x.support.all(1), scores=scores, rows=rows, groups=groups)
    fit, acts = c.fit(x.rows(hist), em[hist], x.rows(~hist), TAGS)
    c.augment(acts, comparators(acts), TAGS)
    return panel, grades, c._rounded(fit), acts, x


def original(rows, groups, draws=256):
    # Equivalent to the published interval routine using the locked seed.
    names = np.unique(groups)
    raw = np.column_stack(list(rows.values()))
    means = 100*np.stack([raw[groups == g].mean(0) for g in names])
    out = c.window.intervals(rows, groups)
    rng = np.random.default_rng(check.SEED)
    b = rng.exponential(size=(draws, len(names)))
    b /= b.sum(1, keepdims=True)
    q = np.quantile(b @ means, [.025, .975], axis=0)
    for i, v in enumerate(out.values()):
        v.update(pooled=100*raw[:, i].mean(), low05=v["point"]-v["se"]*t.ppf(.95, len(names)-1),
                 weighted=q[:, i].tolist())
    return out


class TestCheckCalibration(unittest.TestCase):
    def test_intent(self):
        p, grades, fit, acts, x = fixture()
        tab, eq = check.lexical(p.rows)
        np.testing.assert_array_equal(tab, x.lexical)
        for k in (4, 10):
            menu = np.asarray(fit["order"][:k])
            mu = np.asarray(fit["history_em"])
            cheap = check.features(tab, eq, menu, mu)
            np.testing.assert_array_equal(cheap, nq.features(x, menu, mu)[0])
            for key in x.scores:
                rich = check.verdict(cheap, x.scores[key][:, menu])
                np.testing.assert_array_equal(rich, nq.richer(x, menu, cheap, key))
        em = grades[p.history, :, 0]
        self.assertEqual(check.intent(p, em, acts, fit, TAGS), 60)
        acts[4]["full/b/"+TAGS[1]][0] ^= 1
        with self.assertRaisesRegex(ValueError, "action mismatch"):
            check.intent(p, em, acts, fit, TAGS)

    def test_levels_and_interactions(self):
        p, grades, fit, acts, _ = fixture()
        keep = ~p.history
        y = {"em": grades[keep, :, 0], "f1": grades[keep, :, 1]}
        seq = np.array(fit["order"])
        for arr in y.values():
            raw = c.contrasts(arr, acts, seq, TAGS)
            for k, v in check.quantities(arr, acts, TAGS).items():
                np.testing.assert_allclose(raw[k], v, rtol=0, atol=1.e-14)
        groups, full = p.groups[keep], p.full[keep]
        report = c.evaluate(y, groups, full, acts, seq, TAGS, original)
        record = check.compare(report, groups, full, acts, y, TAGS, 256)
        self.assertEqual(record["vectors"], 196)
        self.assertLess(record["max_error"], 1.e-10)
        for k, key in enumerate(check.MAIN+check.INTERACTIONS):
            field = "lower" if k % 2 else "point"
            report["full"]["em"][key][field] += 1e-6
            with self.assertRaisesRegex(ValueError, "mismatch"):
                check.compare(report, groups, full, acts, y, TAGS, 256)
            report["full"]["em"][key][field] -= 1e-6

    def test_article_weights(self):
        y = np.zeros((8, 10))
        y[:6, 0] = 1.
        y[7, [3, 4]] = 1.
        groups = np.array(["a"]*7+["b"])
        seq, mu, w = check.historical(y, groups)
        self.assertEqual(seq[:3], [3, 4, 0])
        self.assertEqual(mu[0], 3/7)
        self.assertAlmostEqual(w[-1], 4.)
        res = check.summarize({"out": y[:, 0]}, groups, 128)["out"]
        self.assertAlmostEqual(res["point"], 300/7)
        self.assertAlmostEqual(res["pooled"], 75)
        self.assertAlmostEqual(res["se"], 300/7)
        np.testing.assert_allclose(res["delete"], [0., 600/7])


if __name__ == "__main__":
    unittest.main()
