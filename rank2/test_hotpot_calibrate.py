"""Synthetic HotpotQA calibration checks. No archive or model access."""
import copy
import json
import math
import unittest

import numpy as np

from rank2 import hotpot_calibrate as c, veto_nq as v
from rank2.hotpot_grade import grade_strings


TAGS = ("first", "second", "third")


def fixture():
    rng = np.random.default_rng(421)
    def part(name, sizes):
        groups = np.repeat([f"{name}__group{i}" for i in range(len(sizes))], sizes)
        n = len(groups)
        words = ["", "the", "Oak", "oak!", "river", "red rock", "rock", "no", "yes", "2"]
        answers = rng.choice(words, size=(n, 8, 2)).astype(object)
        passages = ["Oak\nriver\n\nHill\nred rock 2" if i % 3 else "Lake\nrock"
                    for i in range(n)]
        refs = rng.choice(["Oak", "river", "red rock", "yes", "2"], size=n)
        grades = {k: x.reshape(n, 8, 2)
                  for k, x in grade_strings(answers.reshape(n, 16), refs).items()}
        scores = {(arm, t): rng.normal(size=(n, 8, 2))+factor*grades["em"]
                  for arm, factor in zip(c.ARMS, (.2, .8, 1.5)) for t in TAGS}
        scores["q", TAGS[1]][0] = 0.
        return dict(groups=groups, answers=answers, passages=passages, scores=scores), grades
    a, label = part("history", [2, 3, 7, 4, 1, 9, 2, 2, 11])
    b, test = part("test", [6, 3, 1, 4])
    y = label["em"]
    seq = np.argsort(-y.sum((0, 2)), kind="stable")
    a["order"], b["order"] = seq.copy(), seq.copy()
    return a, b, y, test


class TestCalibration(unittest.TestCase):
    def test_training_and_port_parity(self):
        a, b, y, _ = fixture()
        record, actions = c.fit(a, b, y, TAGS)
        seq = a["order"]
        self.assertEqual(record["order"], seq.tolist())
        self.assertEqual(record["totals"], y.sum((0, 2)).tolist())
        self.assertEqual(record["folds"], 5)
        mu = y.mean((0, 2))
        for m, mode in enumerate(c.MODES):
            # ASCII-only fixture has identical lexical behavior in the NQ code.
            def nq(z):
                return v.bank(z["groups"], z["answers"][:, :, m].tolist(), z["passages"],
                              {key: x[:, :, m] for key, x in z["scores"].items()})
            train, held = nq(a), nq(b)
            for part, old in ((a, train), (b, held)):
                f = c._bank(c._validate(part, TAGS, seq), m)
                np.testing.assert_equal(f.lexical, old.lexical)
                np.testing.assert_equal(f.labels, old.labels)
            target = y[:, seq, m]
            w = np.ones(len(y))
            x = v.features(train, seq, mu)[0]
            cheap = v.logistic(x, target, w)
            key = ("r", TAGS[0])
            model = v.logistic(v.richer(train, seq, x, key), target, w)
            for width in c.WIDTHS:
                d = actions.picks[mode][width]
                menu = seq[:width]
                u = v.features(held, menu, mu)[0]
                rich = v.richer(held, menu, u, key)
                np.testing.assert_equal(d["learned"], menu[cheap(u).argmax(1)])
                np.testing.assert_equal(d["full/r"][:, 0], menu[model(rich).argmax(1)])
                local = v.logistic(v.richer(train, menu, v.features(train, menu, mu)[0], key),
                                   y[:, menu, m], w)
                np.testing.assert_equal(d["refit/r"][:, 0], menu[local(rich).argmax(1)])
                self.assertEqual(d["max/q"][0, 1], seq[0])
                np.testing.assert_equal(d["cheap"], d[record["cheap"][mode]["choice"]])
                for name, ids in d.items():
                    limit = 4 if name.startswith("core/") else width
                    self.assertTrue(np.isin(ids, seq[:limit]).all())

    def test_independent_history_folds(self):
        a, b, y, _ = fixture()
        info, _ = c.fit(a, b, y, TAGS)
        groups = a["groups"]
        fold = v.folds(groups)
        np.testing.assert_equal(fold, c._folds(groups)[0])
        for i, mode in enumerate(c.MODES):
            expected = 0
            for h in range(5):
                hold = fold == h
                best = y[~hold].sum((0, 2)).argmax()
                expected += y[hold, best, i].sum()
            r = info["cheap"][mode]
            self.assertEqual(r["hits"]["H"], expected)
            self.assertEqual(r["hits"][r["choice"]], max(r["hits"].values()))
        tied = np.zeros((6, 8, 2))
        tied[:4, 5, 0] = 1
        tied[:2, 3, :] = 1
        seq, mu, _ = c._priority(tied)
        np.testing.assert_equal(seq[:2], [3, 5])
        self.assertAlmostEqual(mu[3], 1/3)

    def test_lexical_and_baseline_ties(self):
        answers = ["the", "", "ＦＯＯ", "foo!", "x x", "x", "Y", "y!"]
        d = c._bank((["g"], np.array([[answers, answers]]).transpose(0, 2, 1),
                     ["foo x x x"], {}), 0)
        np.testing.assert_equal(d.support[0], [0, 0, 0, 1, 1, 1, 0, 0])
        self.assertAlmostEqual(d.lexical[0, 4, 7], math.log(3))
        self.assertEqual(d.labels[0, 0], d.labels[0, 1])
        self.assertNotEqual(d.labels[0, 2], d.labels[0, 3])
        rules = c._rules(d, np.arange(8), np.ones(8, dtype=int), np.ones((1, 8)))
        for key in ("H", "plurality", "weighted_vote", "learned"):
            self.assertEqual(rules[key][0], 0)
        for key in ("containment", "supported_plurality"):
            self.assertEqual(rules[key][0], 3)

    def test_menu_and_mode_isolation(self):
        a, b, y, _ = fixture()
        z, acts = c.fit(a, b, y, TAGS)
        changed = copy.deepcopy(b)
        last = b["order"][4:]
        changed["answers"][:, last, 0] = "unseen string"
        for score in changed["scores"].values():
            score[:, last, 0] += 100.
        alt, new = c.fit(a, changed, y, TAGS)
        self.assertEqual(z["cheap"], alt["cheap"])
        self.assertNotEqual(z["actions"], alt["actions"])
        for mode, k in (("o", 4), ("o", 8), ("c", 4)):
            for key, ids in acts.picks[mode][k].items():
                np.testing.assert_equal(ids, new.picks[mode][k][key])
        # Changing annotated verdicts must not change Q / R / cheap decisions.
        altered = copy.deepcopy(b)
        for t in TAGS:
            altered["scores"]["e", t] *= -1
        _, alt = c.fit(a, altered, y, TAGS)
        for mode in c.MODES:
            for k in c.WIDTHS:
                for key, ids in acts.picks[mode][k].items():
                    if not key.endswith("/e"):
                        np.testing.assert_equal(ids, alt.picks[mode][k][key])

    def test_flat_payoffs_and_digests(self):
        a, b, y, test = fixture()
        receipt, acts = c.fit(a, b, y, TAGS)
        text = json.dumps(receipt, allow_nan=False)
        self.assertNotIn("__group", text)
        self.assertNotIn("Oak", text)
        self.assertLess(len(text), 2500)
        self.assertEqual(receipt, c.fit(a, b, y, TAGS)[0])
        for grades in test.values():
            rows = c.values(acts, grades)
            self.assertTrue(all(x.shape == (len(grades),) for x in rows.values()))
            for i, mode in enumerate(c.MODES):
                for k in (4, 8):
                    choice = acts.picks[mode][k]["full/e"]
                    expected = np.array([np.mean([grades[n, j, i] for j in ids])
                                         for n, ids in enumerate(choice)])
                    np.testing.assert_allclose(rows[f"{mode}/{k}/full/e"], expected)
                for rule in ("full/q", "full/r", "full/e", "learned", "full/e-full/r", "full/r-full/q"):
                    np.testing.assert_allclose(rows[f"{mode}/delta/{rule}"],
                                               rows[f"{mode}/release/{rule}"]+
                                               rows[f"{mode}/rerank/{rule}"], atol=1.e-14)
        acts.picks["c"][8]["full/q"][0, 0] ^= 1
        with self.assertRaises(ValueError):
            c.values(acts, test["em"])

    def test_group_fallbacks_and_repeated_answers(self):
        a, b, y, _ = fixture()
        # Every historical answer misses. Priority must recover roster order.
        y = np.zeros_like(y, dtype=np.uint8)
        a["order"] = b["order"] = np.arange(8)
        b["answers"][:] = "the"
        for x in b["scores"].values():
            x[:] = 0.
        a["groups"] = np.repeat("one", len(y))
        rec, picks = c.fit(a, b, y, TAGS)
        for m in c.MODES:
            self.assertEqual(rec["cheap"][m], dict(choice="learned", hits=None))
            for k in c.WIDTHS:
                acts = picks.picks[m][k]
                for name in ("H", "weighted_vote", "containment", "supported_plurality",
                             "plurality", "max/e", "max/r", "max/q"):
                    np.testing.assert_equal(acts[name], 0)
        a["groups"] = np.arange(len(y)) % 3
        rec = c.fit(a, b, y, TAGS)[0]
        self.assertEqual(rec["folds"], 3)
        self.assertEqual(rec["cheap"]["o"], dict(choice="H", hits=dict.fromkeys(c.CHEAP, 0)))

    def test_wrong_inputs(self):
        a, b, y, _ = fixture()
        for bad in (dict(b, order=b["order"][::-1]),
                    dict(b, scores={}), dict(b, groups=np.repeat(a["groups"][0], len(b["groups"]))),
                    dict(b, answers=b["answers"][:, :, :1])):
            with self.assertRaises(ValueError):
                c.fit(a, bad, y, TAGS)
        with self.assertRaises(ValueError):
            c.fit(a, b, y+.2, TAGS)
        with self.assertRaises(ValueError):
            c.fit(a, b, y, TAGS[:2])
        b["scores"]["e", TAGS[0]][0, 0, 1] = np.nan
        with self.assertRaises(ValueError):
            c.fit(a, b, y, TAGS)


if __name__ == "__main__":
    unittest.main()
