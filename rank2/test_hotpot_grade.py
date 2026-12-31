"""Synthetic HotpotQA evaluator checks. No real stage, file or dataset access."""
from __future__ import annotations

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from rank2 import hotpot_grade as h


class MetricTests(unittest.TestCase):
    def test_normalization(self):
        self.assertEqual(h.normalize("  The\tFOX, an A a__b  "), "fox ab")
        self.assertEqual(h.normalize("THE-CAT"), "thecat")
        self.assertEqual(h.normalize("The fox’s Ａ–B!"), "fox’s ａ–b")
        self.assertEqual(h.normalize(" A\nan the"), "")
        self.assertEqual(h.normalize("A1 theatre man"), "a1 theatre man")
        self.assertNotEqual(h.normalize("ß"), h.normalize("SS"))
        with self.assertRaises(TypeError):
            h.score(None, "")

    def test_atomic_answers_in_both_directions(self):
        for raw, word in [("THE Yes!", "yes"), ("NO", "no"), ("no-answer", "noanswer")]:
            self.assertEqual(h.score(raw, word), (1, 1.))
            for other in ("", "other " + word, word + " " + word, "yes no"):
                self.assertEqual(h.score(raw, other), (0, 0.))
                self.assertEqual(h.score(other, word), (0, 0.))
        self.assertEqual(h.score("no answer", "no answer given"), (0, .8))
        self.assertEqual(h.score("yes red", "yes blue"), (0, .5))

    def test_multisets_and_present_empty(self):
        self.assertEqual(h.score("", "The"), (1, 0.))
        self.assertEqual(h.score("***", ""), (1, 0.))
        self.assertEqual(h.score("", "red"), (0, 0.))
        self.assertEqual(h.score("green blue", "blue green"), (0, 1.))
        p, r = 2 / 3, 2 / 4
        self.assertEqual(h.score("blue blue blue", "blue red blue sky"), (0, 2 * p * r / (p + r)))
        self.assertEqual(h.score("red red blue", "red green blue"), (0, 2 / 3))
        self.assertEqual(h.score("answer: red", "red"), (0, 2 / 3))

    def test_matrix(self):
        rows = np.array([["red", "red red", "red green"], ["", "yes", "yes indeed"]])
        v = h.grade_strings(rows, iter(["red", "Yes!"]))
        self.assertEqual(set(v), {"em", "f1"})
        np.testing.assert_array_equal(v["em"], [[1, 0, 0], [0, 1, 0]])
        np.testing.assert_array_equal(v["f1"], [[1, 2 / 3, 2 / 3], [0, 1, 0]])
        self.assertTrue(all(x.dtype == np.float64 for x in v.values()))
        self.assertEqual(h.grade_strings([[""]], [""])["em"].shape, (1, 1))
        for refs in ([], ["a", "b"], [["red"]], [None], "red"):
            with self.assertRaises(ValueError):
                h.grade_strings([["red"]], refs)


class SyntheticScan:
    """Only a requested subset may be converted to Python."""

    def __init__(self):
        self.calls = []
        self.questions = {1: "Color?", 3: "Ready?", 5: "Where?"}
        self.answers = {1: "red", 3: "YES", 5: "here"}

    def count_rows(self):
        return h._COUNT

    def take(self, indices, *, columns, use_threads):
        self.calls.append(("take", indices, columns, use_threads))

        def column(name):
            values = {"question": self.questions, "answer": self.answers}[name]

            def as_list():
                self.calls.append((name, indices))
                return [values[j] for j in indices]

            return SimpleNamespace(to_pylist=as_list)
        return SimpleNamespace(num_rows=len(indices), column_names=columns, column=column)


class ProjectionTests(unittest.TestCase):
    def setUp(self):
        self.panel = dict(indices=[1, 3, 5], select=[True, False, True],
                          questions=["Color?", "Ready?", "Where?"])
        self.stage = Mock()
        self.enrollment = ({}, self.panel)
        self.scan = SyntheticScan()
        for name, value in [("_stage", self.stage), ("_dataset", self.scan),
                            ("_enrollment", self.enrollment)]:
            obj = patch.object(h, name, return_value=value)
            setattr(self, name, obj.start())
            self.addCleanup(obj.stop)

    def test_subset_and_order(self):
        out = h.grades(np.array([5, 1], dtype=np.uint32), [["red", "here"], ["red", "x"]],
                       history=True)
        self.assertEqual(self.scan.calls, [
            ("take", [5, 1], ["question", "answer"], False),
            ("question", [5, 1]), ("answer", [5, 1])])
        np.testing.assert_array_equal(out["em"], [[0, 1], [1, 0]])
        self.assertEqual(self.stage.check_raw.call_count, 2)
        self.scan.calls.clear()
        h.grades([1], [["answer"]], history=True)
        self.assertEqual(self.scan.calls[-1], ("answer", [1]))
        other = h.grades([3], [["yes", "yes please"]], history=False)
        np.testing.assert_array_equal(other["f1"], [[1., 0.]])
        self.assertEqual(self.scan.calls[-1], ("answer", [3]))

    def test_empty_and_bad_inputs_before_stage(self):
        self.assertEqual(h.grades([], [], history=True)["em"].shape, (0, 0))
        self.assertEqual(h.grades([], np.empty((0, 8)), history=False)["f1"].shape, (0, 8))
        for idx, rows in [([1], ["s"]), ([1], "s"), ([1, 5], [["x"], ["x", "y"]]),
                          ([1], [[None]]), ([1], [[]]), ([1, 1], [["x"], ["x"]]),
                          ([1], []), ([True], [["s"]]), ([np.bool_(True)], [["s"]]),
                          ([-1], [["x"]]), ([7405], [["x"]]), ([1.], [["s"]]),
                          ({1}, [["s"]]), ([1], [{"x"}])]:
            with self.assertRaises(ValueError):
                h.grades(idx, rows, history=True)
        for side in (None, "history", 1, 0):
            with self.assertRaises(ValueError):
                h.grades([1], [["x"]], history=side)
        self._stage.assert_not_called()
        self._enrollment.assert_not_called()
        self._dataset.assert_not_called()

    def test_side_enforced_before_scanning(self):
        for idx, history in [([1, 3], True), ([5], False), ([2], False)]:
            with self.assertRaises(ValueError):
                h.grades(idx, [["a"]] * len(idx), history=history)
        self.panel["select"] = [1, 0, 1]
        with self.assertRaises(ValueError):
            h.grades([1], [["a"]], history=True)
        self._dataset.assert_not_called()

    def test_compact_enrollment_ignores_earlier_split(self):
        self.stage.read.return_value = ({}, self.panel)
        self._enrollment.return_value = ({}, dict(indices=[1, 3], select=[False, True]))
        with self.assertRaises(ValueError):
            h.grades([1], [["x"]], history=True)
        with self.assertRaises(ValueError):
            h.grades([5], [["here"]], history=True)
        self._dataset.assert_not_called()
        out = h.grades([3], [["yes"]], history=True)
        self.assertEqual(out["em"][0, 0], 1.)
        self.assertEqual(self.scan.calls[-1], ("answer", [3]))

    def test_authentication_and_alignment(self):
        self._enrollment.side_effect = PermissionError("rejected")
        with self.assertRaises(PermissionError):
            h.grades([1], [["x"]], history=True)
        self._dataset.assert_not_called()
        self._enrollment.side_effect = None
        self.scan.questions[1] = "mismatched"
        with self.assertRaises(ValueError):
            h.grades([1], [["x"]], history=True)
        self.assertEqual(self.scan.calls[-1], ("question", [1]))
        self.scan.questions[1] = "Color?"
        self.stage.check_raw.side_effect = PermissionError("changed")
        with self.assertRaises(PermissionError):
            h.grades([1], [["x"]], history=True)
        self.assertFalse(any(name == "answer" for name, *_ in self.scan.calls))

    def test_malformed_reference_before_scoring(self):
        self.scan.answers[5] = None
        with patch.object(h, "score") as scoring:
            with self.assertRaises(ValueError):
                h.grades([1, 5], [["x"], ["y"]], history=True)
            scoring.assert_not_called()

    def test_arrow_in_memory(self):
        try:
            import pyarrow as pa
            import pyarrow.dataset as ds
        except ImportError:
            self.skipTest("optional in-memory projection requires PyArrow")
        subjects = ["", "Color?", "", "Ready?", "", "Where?"]
        values = [None, "red", None, "yes", None, "here"]
        self._dataset.return_value = ds.dataset(pa.table({"question": subjects, "answer": values}))
        with patch.object(h, "_COUNT", len(subjects)):
            out = h.grades([5, 1], [["here"], ["red"]], history=True)
            np.testing.assert_array_equal(out["em"], np.ones((2, 1)))


if __name__ == "__main__":
    unittest.main()
