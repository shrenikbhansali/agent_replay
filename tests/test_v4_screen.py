"""A held-out timeout must not be visible to the selection policy."""

import unittest
from unittest.mock import patch
from v4 import apps_screen, python_eval


class TestIndependentScreen(unittest.TestCase):
    def test_later_failure_does_not_change_screen(self):
        case = dict(name="f", inputs=[[i] for i in range(6)], outputs=list(range(6)))
        calls = []

        def run(code, name, inputs):
            calls.append(inputs)
            if len(inputs) == 2:
                return "returned", [[1, 0], [1, 1]]
            return "timeout", [[0, None]] * len(inputs)

        with patch.object(python_eval, "run", side_effect=run):
            verdict = apps_screen.score("code", case)
        self.assertEqual(calls, [case["inputs"][:2], case["inputs"], case["inputs"]])
        self.assertEqual(verdict["visible"], 1)
        self.assertEqual(verdict["full_prefix"], 0)
        self.assertEqual(verdict["prefix_disagreement"], 1)
        self.assertEqual(verdict["pass"] + verdict["replay"], 0)
        self.assertEqual(verdict["stable"], 1)

    def test_screen_failure_retained_even_if_full_grade_passes(self):
        case = dict(name="f", inputs=[[i] for i in range(6)], outputs=list(range(6)))

        def run(code, name, inputs):
            if len(inputs) == 2:
                return "invalid", [[0, None]] * 2
            return "returned", [[1, i] for i in range(len(inputs))]

        with patch.object(python_eval, "run", side_effect=run):
            r = apps_screen.score("code", case)
        self.assertEqual((r["visible"], r["prefix_disagreement"], r["pass"]), (0, 1, 1))
        with self.assertRaises(AssertionError):
            apps_screen.displayed("code", "f", case["inputs"], case["outputs"])


if __name__ == "__main__":
    unittest.main()
