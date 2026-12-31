"""Synthetic only. No HELM release, solver responses or study records."""
from contextlib import contextmanager
import hashlib
import json
import unittest
from unittest.mock import patch

import numpy as np

from rank2 import solve_nq_grade as g


def example():
    ids = ("q10", "q2", "q5")
    select = np.asarray([True, False, True])
    answers = [["Cat", "the cat"], ["the", ""], ["fox fox dog", "RED FOX"]]
    refs = [["Cat", "kitten"], ["a"], ["red fox", "bug"]]
    # Hand-coded from exact, quasi, set-F1 definitions. Ignore a distractor
    # reference carrying the wrong tag, even when it matches a prediction.
    y = np.array([[[1, 1, 1], [0, 1, 1]],
                  [[0, 1, 0], [0, 0, 0]],
                  [[0, 0, .5], [0, 1, 1]]], dtype=float)
    models = ["synthetic-a", "synthetic-b"]
    digests = ({}, {})
    prompts, banks, files = {}, {}, {}
    for side, mode in zip("co", g._MODES):
        swap = side == "o"
        expected = y[:, ::-1] if swap else y
        for kept, d in zip((select, ~select), digests):
            d[side] = {k: hashlib.sha256(expected[kept, :, i].tobytes()).hexdigest()
                       for i, k in enumerate(g.METRICS)}
        prompts[side] = [side+name for name in ids]
        banks[side] = [[p, row[::-1] if swap else row[:]] for p, row in zip(prompts[side], answers)]
        for j, model in enumerate(models):
            data, pred, stats = [], [], []
            for i, identifier in enumerate(ids):
                options = [dict(output=dict(text=t), tags=["correct"]) for t in refs[i]]
                options.append(dict(output=dict(text="RED FOX"), tags=["incorrect"]))
                data.append(dict(id=identifier, input=dict(text=prompts[side][i]),
                                 references=options[::-1] if swap else options))
                args = dict(instance_id=identifier, train_trial_index=0)
                pred.append(dict(**args, predicted_text=banks[side][i][1][j]))
                row = [dict(name=dict(name=k), count=1., mean=float(v))
                       for k, v in zip(g.METRICS, expected[i, j])]
                stats.append(dict(**args, stats=row[::-1]))
            files[mode, model, "instances.json"] = data[::-1]
            files[mode, model, "display_predictions.json"] = pred[1:]+pred[:1]
            files[mode, model, "per_instance_stats.json"] = stats
    archive = g._Archive(dict(forecast="first", assessment="last"),
                         digests, {}, ids, select, prompts, banks)
    return archive, files, models


@contextmanager
def fake():
    archive, files, models = example()
    with patch.object(g, "_archive", return_value=archive), \
         patch.object(g, "_authority", return_value=(archive.pins, archive.digests)), \
         patch.object(g, "_load", side_effect=lambda a, *key: files[key]), \
         patch.object(g.stage, "MODELS", models):
        yield archive, files, ("closedbook", "synthetic-a")


class TestGrade(unittest.TestCase):
    def test_reference_cases(self):
        answers = [[" The Cat\t", "The Cat", "cat.", "CAT", "thecat"],
                   ["a", "!", " ", "☆☆", "a.“"],
                   ["red fox", "fox fox dog", "red", "red fox fox", "red fox bug"]]
        golds = [["The Cat", "kitten"], ["the"], ["red fox", "bug"]]
        out = g.grade_strings(answers, golds)
        np.testing.assert_array_equal(out["exact_match"], [[1, 1, 0, 0, 0],
                                                            [0]*5, [1, 0, 0, 0, 0]])
        np.testing.assert_array_equal(out["quasi_exact_match"], [[1, 1, 1, 1, 0],
                                                                  [1, 1, 0, 0, 0],
                                                                  [1, 0, 0, 0, 0]])
        np.testing.assert_allclose(out["f1_score"], [[1, 1, 1, 1, 0], [0]*5,
                                                     [1, .5, 2/3, 1, .8]])
        self.assertEqual(g.normalize("The a   red-blue! an X_Y  Ｘ"), "redblue xy ｘ")
        self.assertEqual(g.normalize("İ  Straße"), "i̇ straße")

    def test_metrics_maximized_separately(self):
        out = g.grade_strings([["yes no", "New York", ""]],
                              [["yes", "new YORK", "Paris", ""]])
        np.testing.assert_array_equal(out["quasi_exact_match"], [[0., 1., 0.]])
        np.testing.assert_allclose(out["f1_score"], [[2/3, 1., 0.]])

    def test_audit_and_arbitrary_order(self):
        with fake():
            rec = g.check_archived()
            self.assertEqual(rec["multi_reference"], 2)
            for info in rec["views"].values():
                self.assertEqual(info["blanks"], 1)
                self.assertEqual(info["normalized_empty"], 2)
                for metric in info["metrics"].values():
                    self.assertEqual(metric["checked"], 6)
                    self.assertEqual(metric["max_abs_error"], 0.)
            self.assertNotIn("q10", json.dumps(rec, allow_nan=False))
            x = g.grades(np.array([2, 0]), np.array([["bug", "RED FOX"], ["Cat", "kitten "]]))
            np.testing.assert_array_equal(x["exact_match"], [[1., 0.], [1., 1.]])
            np.testing.assert_array_equal(x["quasi_exact_match"], np.ones((2, 2)))

    def test_audit_detects_grade_mismatch(self):
        with fake() as (a, files, _):
            # Even if the supplied answer bank and display files agree, all
            # three metrics must reproduce the published numerical marks.
            files["closedbook", "synthetic-a", "display_predictions.json"][-1]["predicted_text"] = "CAT"
            a.banks["c"][0][1][0] = "CAT"
            with self.assertRaisesRegex(ValueError, "exact_match differs"):
                g.check_archived()
        with fake() as (a, files, key):
            files[key+("per_instance_stats.json",)][0]["stats"][0]["mean"] = 0.
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                g.check_archived()

    def test_alignment_fails_closed(self):
        for case in ("duplicate", "wrong_id", "wrong_tag", "trial", "missing", "reference", "prompt"):
            with fake() as (_, files, key):
                items = files[key+("instances.json",)]
                rows = files[key+("per_instance_stats.json",)]
                if case == "duplicate":
                    rows.append(rows[1])
                elif case == "wrong_id":
                    items[0]["id"] = "unknown"
                elif case == "wrong_tag":
                    for answer in items[0]["references"]:
                        answer["tags"] = ["wrong"]
                elif case == "trial":
                    rows[0]["train_trial_index"] = 1
                elif case == "missing":
                    rows[0]["stats"].pop()
                elif case == "reference":
                    items[0]["references"][0]["output"]["text"] = "alternative"
                else:
                    items[0]["input"]["text"] = "unrelated"
                with self.assertRaises(ValueError, msg=case):
                    g.check_archived()
        with self.assertRaisesRegex(ValueError, "duplicate JSON field"):
            g._parse(b'{"a": 1, "a": 2}')

    def test_bad_inputs_never_open_archive(self):
        with patch.object(g, "_archive") as loaded:
            for ix, answers in (([1000], [[""]]), ([-1], [[""]]), ([True], [[""]]),
                                ([0], [None]), ([0], [b"text"]), ([0], [[None]]),
                                ([0, 0], [["x"], ["y"]]), ([0], ["x"]), ([0], [[], []]),
                                ([0, 2], [["x"], ["x", "y"]]), ([0], [["x"], ["y"]]),
                                ([0], np.ma.array([["x"]], mask=True))):
                with self.assertRaises(ValueError):
                    g.grades(ix, answers)
            loaded.assert_not_called()


if __name__ == "__main__":
    unittest.main()
