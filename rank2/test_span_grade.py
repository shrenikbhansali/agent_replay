"""Synthetic questions only. Intercept the stage reader for every test."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import json
import unittest
from unittest.mock import patch

import numpy as np

from rank2 import span_grade as grade, span_metric as metric, span_stage as stage


class TestGrades(unittest.TestCase):
    def setUp(self):
        def question(key, text, *answers):
            return dict(id=key, question=text, answers=[
                dict(text=answer, answer_start=offset) for answer, offset in answers])

        q1 = question("one", "Which colors?", ("blue green", 0), ("blue green", 0),
                      ("green", 5))
        other = question("other", "Which key?", ("private-marker", 0))
        q2 = question("two", "Which article?", ("The", 0))
        self.dev = dict(version="1.1", data=[
            dict(title="Heading", paragraphs=[
                dict(context="blue green", qas=[q1]),
                dict(context="private-marker", qas=[other])]),
            dict(title="Second", paragraphs=[dict(context="The gold.", qas=[q2])])])
        self.rows = [
            stage.Row("one", "Heading", 0, 0, "Which colors?", "blue green",
                      ("green", "blue", "blue green", "green blue", "red")*2,
                      (True, True, True, False, False)*2),
            stage.Row("two", "Second", 1, 0, "Which article?", "The gold.",
                      ("", "A", "The", "the.", "gold")*2,
                      (False, False, False, False, True)*2)]
        patches = [patch.object(stage, "EXPECTED_QUESTIONS", 3),
                   patch.object(stage, "payload", side_effect=lambda: json.dumps(self.dev).encode())]
        for item in patches:
            self.payload = item.start()
            self.addCleanup(item.stop)

    def test_only_requested_in_caller_order(self):
        calls = []
        score = metric.score

        def audited(prediction, refs):
            calls.append(refs)
            return score(prediction, refs)

        with patch.object(metric, "score", side_effect=audited):
            result = grade.grades(reversed(self.rows))
        self.payload.assert_called_once_with()
        self.assertEqual(calls, [("The",)]*10+[("blue green", "blue green", "green")]*10)
        self.assertEqual(set(result), {"em", "f1"})
        for x in result.values():
            self.assertEqual(x.shape, (2, 10))
            self.assertEqual(x.dtype, np.dtype("float64"))
        np.testing.assert_array_equal(result["em"], [[1, 1, 1, 1, 0]*2, [1, 0, 1, 0, 0]*2])
        np.testing.assert_allclose(result["f1"], [[0]*10, [1, 2/3, 1, 1, 0]*2])

    def test_disjoint_calls_and_empty(self):
        self.assertEqual(grade.grades([])["em"].shape, (0, 10))
        self.payload.assert_not_called()
        for row in self.rows:
            with patch.object(metric, "score", wraps=metric.score) as score:
                out = grade.grades([row])
                self.assertEqual(out["f1"].shape, (1, 10))
                self.assertEqual(score.call_count, 10)
                self.assertEqual([c.args[0] for c in score.call_args_list], list(row.answers))
                self.assertTrue(all("private-marker" not in c.args[1] for c in score.call_args_list))
        self.assertEqual(self.payload.call_count, 2)

    def test_contract_before_open(self):
        a = self.rows[0]
        for rows in ([a, a], [None], [replace(a, answers=a.answers[:-1])],
                     [replace(a, answers=(None,)*10)], [replace(a, article=False)],
                     [replace(a, supported=(1,)*10)]):
            with self.assertRaises(ValueError):
                grade.grades(rows)
        self.payload.assert_not_called()

    def test_metadata_before_scoring(self):
        for key, value in (("id", "unknown"), ("question", "changed"), ("title", "Heading"),
                           ("context", "changed"), ("article", 0), ("paragraph", 1)):
            with patch.object(metric, "score") as score:
                with self.assertRaises(ValueError):
                    grade.grades([self.rows[0], replace(self.rows[1], **{key: value})])
                score.assert_not_called()

    def test_global_rejection_without_scoring(self):
        original = deepcopy(self.dev)
        for change in (lambda q: q.update(answers=[]),
                       lambda q: q.update(id="one"),
                       lambda q: q.pop("answers"),
                       lambda q: q["answers"][0].update(text=None),
                       lambda q: q["answers"][0].update(answer_start=True),
                       lambda q: self.dev.update(version="2.0"),
                       lambda q: self.dev["data"].pop()):
            self.dev = deepcopy(original)
            change(self.dev["data"][0]["paragraphs"][1]["qas"][0])
            with patch.object(metric, "score") as score:
                with self.assertRaises(ValueError) as exc:
                    grade.grades([self.rows[0]])
                score.assert_not_called()
                self.assertNotIn("private-marker", str(exc.exception))

    def test_json_and_authentication(self):
        with patch.object(metric, "score") as score:
            for data in (b'{"text":"private-marker","text":1}', b'{"value":NaN}', b'\xff'):
                self.payload.side_effect = None
                self.payload.return_value = data
                with self.assertRaises(ValueError) as exc:
                    grade.grades(self.rows)
                self.assertNotIn("private-marker", str(exc.exception))
            self.payload.side_effect = PermissionError("denied")
            with self.assertRaises(PermissionError):
                grade.grades(self.rows)
            score.assert_not_called()


if __name__ == "__main__":
    unittest.main()
