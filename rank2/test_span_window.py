"""Synthetic tests only. The CLI and the archive reader are never invoked."""
import json
import math
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from rank2 import span_metric, span_window as w


def synthetic():
    groups = np.repeat(np.arange(6), [5, 4, 7, 4, 6, 3])
    hist = groups < 4
    rng = np.random.default_rng(1972)
    rows, b, labels, y = [], [], [], []
    for i, _ in enumerate(groups):
        text = "Paris green oak. River has no visitor near old land. Madrid warm sand."
        question = "Which city has the green oak?" if i % 2 else "Where is warm sand?"
        gold = "Paris" if i % 2 else "Madrid"
        answers = list(rng.choice(["Paris", "Madrid", "green oak", "river"], 10))
        if i % 3:
            answers[i % 2] = gold
        if i % 7 == 0:
            answers[-1] = "" if i % 2 else "blank"
        support = [span_metric.supported(t, text) for t in answers]
        rows.append(SimpleNamespace(context=text, question=question, answers=answers, supported=support))
        b.append("Madrid green oak. Near no river old land has visitor. Paris warm sand.")
        labels.append([answers.index(t) for t in answers])
        if hist[i]:
            y.append([int(t == gold) for t in answers])
    return (w.extract(rows, b, np.array(labels)), groups, hist,
            np.array([all(r.supported) for r in rows]), np.array(y, dtype=float))


class TestWindow(unittest.TestCase):
    def test_window_examples(self):
        surface, local, _ = w.passage("oak", "Paris oak wild wild wild Rome",
                                     ["Rome", "Paris", "The paris!", "", "Roman"])
        np.testing.assert_equal(surface[:, 0], [1, 1, 1, 0, 0])
        np.testing.assert_equal(local[1], local[2])
        self.assertAlmostEqual(local[1, 0], 2*math.log(2), places=10)
        self.assertAlmostEqual(local[1, 1], 2*math.log(2)-1/5, places=10)
        self.assertAlmostEqual(local[0, 0], math.log(2), places=10)
        self.assertGreater(local[1, 2], local[0, 2])
        self.assertEqual(local[3, 2], 0)
        _, x, _ = w.passage("", "", ["", "the", "a"])
        self.assertTrue(np.isfinite(x).all())
        _, x, _ = w.passage("oak", "red red red oak", ["red red"])
        self.assertAlmostEqual(x[0, w.TEXT.index("log_count")], math.log(3))

    def test_fit_ignores_held_out_labels_and_rows(self):
        f, g, h, full, y = synthetic()
        report, a = w.train(f, g, h, full, y)
        json.dumps(report, allow_nan=False)
        self.assertEqual(report["n_cv_groups"], 4)
        self.assertEqual(len(report["columns"]), w.ALL)
        self.assertIn(report["chosen"]["selected"], report["cv"])
        with self.assertRaises(AssertionError):
            w.train(f, g, h, full, np.ones((len(g), 10)))
        f.local[~h] = f.disrupted[~h]
        other, b = w.train(f, g, h, full, y)
        self.assertEqual(report, other)
        for k in w.WIDTHS:
            for name in (*w.LOCAL, "selected"):
                np.testing.assert_equal(b[k][name], a[k][name+"_b"])
            np.testing.assert_equal(a[k]["membership"][full[~h]], a[k]["leader"][full[~h]])
            np.testing.assert_equal(a[k]["selected"], a[k][report["chosen"]["selected"].rsplit(
                "_", 1)[0]] if report["chosen"]["selected"] not in w.SIMPLE else
                a[k][report["chosen"]["selected"]])

    def test_shortlist_never_looks_at_omitted_slots(self):
        f, groups, h, _, y = synthetic()
        seq, mu = w.priority(y, groups[h])
        rows = np.flatnonzero(~h)
        before = w._block(f, rows, seq[:4], mu)
        f.same[:, :, seq[4:]] = False
        f.f1[:, :, seq[4:]] = 0.
        f.local[:, seq[4:]] = 999.
        f.surface[:, seq[4:]] = -999.
        after = w._block(f, rows, seq[:4], mu)
        np.testing.assert_equal(before, after)
        # Equal-article priority differs from pooled accuracy.
        y = np.zeros((4, 10))
        y[0, 1] = y[1:3, 0] = y[0, 2] = 1
        seq, _ = w.priority(y, np.array([0, 1, 1, 1]))
        np.testing.assert_equal(seq[:3], [1, 2, 0])

    def test_paired_assessment(self):
        f, groups, h, full, y = synthetic()
        _, picks = w.train(f, groups, h, full, y)
        groups, full = groups[~h], full[~h]
        grades = np.zeros((len(groups), 10))
        grades[:, 0] = groups == 4
        for k, d in picks.items():
            for arm in ("e", "q", "b"):
                d[arm] = np.full((len(groups), 3), int(k == 4 or arm != "e"), dtype=int)
        panel = w.evaluate({"em": grades}, groups, full, picks)
        stat = panel["all"]["em"]
        self.assertEqual(stat["delta/e-b"]["point"], 50.)
        self.assertAlmostEqual(stat["delta/e-b"]["se"], 50.)
        self.assertEqual(stat["delta/e-b"]["delete"], [0., 100.])
        self.assertAlmostEqual(stat["delta/e-selected"]["point"],
                               stat["10/e-selected"]["point"]-stat["4/e-selected"]["point"])
        self.assertAlmostEqual(stat["delta/eb-minus-local"]["point"],
                               50.-stat["delta/local-local_b"]["point"])
        self.assertEqual(panel["full"]["n"], int(full.sum()))

    def test_seal_rejects_changed_forecast_before_grading(self):
        p = Mock(history=np.array([True, False]), labels=np.zeros((2, 10)))
        m, path = Mock(), Mock()
        m.sha.return_value = "sealed"
        fresh = dict(pins=dict(code="abc"), actions=dict(chosen="digest"))
        lock = dict(fresh, job="13529")
        with patch.object(w, "_pins", return_value=fresh["pins"]), \
             patch.object(w, "prepare", return_value=(fresh, p, "picks")):
            path.read_bytes.return_value = json.dumps(dict(lock, actions=dict(chosen="tampered"))).encode()
            with self.assertRaises(AssertionError):
                w._sealed(m, path)
            m.grade.grades.assert_not_called()
            path.read_bytes.return_value = json.dumps(lock).encode()
            w._sealed(m, path)
            p.responses.assert_called_once_with(False)
            m.grade.grades.assert_called_once_with(p.responses.return_value)


if __name__ == "__main__":
    unittest.main()
