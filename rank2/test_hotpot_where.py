"""Synthetic localization tests. Neither source archives nor external seals are read."""
from dataclasses import replace
import json
import unittest
from unittest.mock import Mock, patch

import numpy as np

from rank2 import hotpot_where as w
from rank2.test_hotpot_trial import sample


class TestWhere(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        bank, rows, grade = sample()
        rows["e_passages"] = rows["passages"].copy()
        train, test = [w.p.take(rows, use) for use in (bank.history, ~bank.history)]

        def outcomes(side, history):
            out = {}
            for key in ("answers", "direct"):
                x = side[key]
                y = grade(side["indices"], x.reshape(len(x), -1), history=history)
                out[key] = y["em"].reshape(x.shape)
            return out

        hist = outcomes(train, True)
        seq = w.hc._priority(hist["answers"])[0]
        train["order"] = test["order"] = seq
        _, trained = w.hc.fit(train, test, hist["answers"], w.p.TAGS)
        cls.primary = train, test, hist, (None, trained, None)
        cls.second, cls.extra = w.secondary.prepare(cls.primary)
        cls.receipt, cls.actions = w.prepare(cls.primary, cls.extra)
        cls.em = outcomes(test, False)

    def test_full_replay(self):
        _, test, _, (_, trained, _) = self.primary
        self.assertEqual(self.receipt["calibration"], trained.sha256)
        original = w.hc.values(trained, self.em["answers"])
        x = w.values(self.actions, self.em)
        for width in (4, 8):
            for key in w.METHODS:
                src = key.replace("raw/", "max/").replace("trained/", "full/")
                np.testing.assert_array_equal(x[f"{width}/{key}"], original[f"c/{width}/{src}"])
        self.assertEqual(len(test["indices"]), len(x["trained/r-direct_r"]))
        for pair in ("raw/r-q", "trained/r-q", "trained/r-learned"):
            for label in ("level", "delta"):
                key = pair + "/" + label
                np.testing.assert_allclose(x[key], x[key + "/covered"] + x[key + "/uncovered"])
            np.testing.assert_array_equal(x[pair + "/delta/uncovered"], x[pair + "/level/uncovered"])
        np.testing.assert_array_equal(x["coverage/4"], original["c/4/oracle"])
        np.testing.assert_array_equal(x["coverage/new"], original["c/delta/oracle"])
        for name, ix in self.actions.picks.items():
            if name.startswith("restricted/"):
                self.assertTrue((ix >= -1).all())
                self.assertTrue((ix < 8).all())
                marks = self.actions.marked
                self.assertFalse(any(marks[i, j, k] for (i, j), k in np.ndenumerate(ix) if k >= 0))

    def test_mask_and_ties(self):
        z = np.array([[[9., 8., 8.], [0., 1., 2.], [-1., -2., -3.]]])
        m = np.array([[[1, 0, 0], [1, 1, 1], [1, 0, 0]]], bool)
        np.testing.assert_array_equal(w.restrict(z, m), [[1, -1, 1]])
        z[0, 0, 0] = np.nan
        with self.assertRaises(AssertionError):
            w.restrict(z, m)

    def test_contributions(self):
        seq = np.arange(8)
        groups = np.array([0, 0, 1])
        marked = np.zeros((3, 3, 8), bool)
        marked[0, 1, 0] = True
        marked[2] = True
        y = np.zeros((3, 8, 2))
        y[0, 0, 0] = y[1, 4, 0] = 1
        d = np.zeros((3, 3, 3))
        d[0, 1, 0] = 1
        picks = {}
        for key in w.METHODS:
            for width in (4, 8):
                choice = np.ones((3, 3), int)
                if key.endswith("/r"):
                    choice[0] = 0
                    if width == 8:
                        choice[1] = 4
                picks[f"{width}/{key}"] = choice
            if not key.startswith("raw/"):
                choice = picks["8/" + key].copy()
                choice[0, 1:] = 1
                choice[2] = -1
                picks["restricted/" + key] = choice
        act = w.Actions(seq, groups, marked, picks, w._digest(seq, marked, picks))
        em = dict(answers=y, direct=d)
        v = w.values(act, em)
        np.testing.assert_allclose(v["restricted/event"], [2/3, 0, 0])
        np.testing.assert_allclose(v["restricted/r-learned/event"], [1/3, 0, 0])
        np.testing.assert_allclose(v["restricted/r-q/other"], [0, 1, 0])
        np.testing.assert_allclose(v["trained/r-q/level/covered"], [1, 0, 0])
        np.testing.assert_allclose(v["trained/r-q/delta/uncovered"], [0, 1, 0])
        stats = w.assess(act, em)["stats"]
        self.assertAlmostEqual(stats["restricted/r-q/event"]["mean"], 1/9)
        # A declared successful direct output cannot leave a successful class unmarked.
        d[0, 0, 1] = 1
        with self.assertRaises(AssertionError):
            w.values(act, em)

    def test_tampered_choice(self):
        alt = {k: v.copy() for k, v in self.actions.picks.items()}
        alt["restricted/learned"][0, 0] += 1
        with self.assertRaises(AssertionError):
            w.values(replace(self.actions, picks=alt), self.em)

    def test_lock_gate(self):
        # Stand-ins for the three promoted documents, using the actual synthetic
        # primary and secondary actions for replay of the pre-grade steps.
        seals = {w.p.LOCK: ("a", {"job": "11"}),
                 w.secondary.SEAL: ("b", dict(job="22", forecast="a", pins={}, **self.second))}
        remote = Mock()
        remote.exists.return_value = False
        grade = Mock(return_value={"em": self.em})
        with patch.object(w, "SEAL", remote), patch.object(w.p, "ASSESS", remote), \
             patch.object(w, "signed", side_effect=seals.__getitem__), \
             patch.object(w.p, "sha", side_effect=lambda f: seals[f][0]), \
             patch.object(w, "pins", return_value={"source": "hash"}), \
             patch.object(w.secondary, "pins", return_value={}), \
             patch.object(w.main_fit, "replay", return_value=(*seals[w.p.LOCK], self.primary)), \
             patch.object(w.secondary, "prepare", return_value=(self.second, self.extra)), \
             patch.object(w.p, "grades", grade):
            fit = w.run("fit", "33")
            self.assertNotIn("stats", fit)
            seals[remote] = "c", dict(fit, actions="altered")
            with self.assertRaises(AssertionError):
                w.run("assess", "44")
            seals[remote] = "c", fit
            old = seals[w.secondary.SEAL]
            seals[w.secondary.SEAL] = "b", dict(old[1], mismatch=True)
            with self.assertRaises(AssertionError):
                w.run("assess", "44")
            grade.assert_not_called()
            seals[w.secondary.SEAL] = old
            report = w.run("assess", "44")
            grade.assert_called_once_with(self.primary[1], False)
            self.assertEqual(report["seal"], "c")
            self.assertEqual(report["actions"], fit["actions"])
            self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)


if __name__ == "__main__":
    unittest.main()
