"""Synthetic identities for the D0 diagnostics. CPU only. No benchmark data."""

from pathlib import Path
import sys
import unittest
import itertools
import numpy as np
from v4 import recognition_exposure as ex
from v4 import recognition_choice_report as choices
from v4 import recognition_offset_report as calibrate
from v4 import recognition_ties as ties
from v4 import recognition_repeat as repeat
from v4 import recognition_public_report as pub
from v4 import recognition_length as length
from v4 import recognition_infer as inf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "jobs"))
from v4_recognition_balance import audit  # noqa: E402


class Tests(unittest.TestCase):
    def test_questions(self):
        # Row 1 has correct solution on left, row 2 has it on right.
        rows = [
            dict(id=i, q="a" * i, solutions=["a", "ab"], values=["2", "3"])
            for i in range(5)
        ]
        self.assertEqual(pub.s.match(rows), [[0, 1], [2, 3, 4]])
        z = np.array(
            [[1, -1, -1, 1] * 4 + [1, -1], [-2, 2, 2, -2] * 4 + [-1, 1]], float
        )
        # Mislead both readers when the wrong problem accompanies the full solution.
        z[:, 4:8] *= -1
        m, c = pub.decode(z, np.array([0, 1]), rows[:2])
        for k in [
            "full",
            "pair_original",
            "pair_reversed",
            "strict_consistency",
            "full_gap",
            "interaction",
            "full_map0",
            "full_map1",
        ]:
            np.testing.assert_equal(m[k], np.ones(2))
        self.assertEqual(c["correct"]["n"], 2)
        np.testing.assert_equal(m["boxed_gap"], np.zeros(2))
        z[:] = 0
        m, c = pub.decode(z, np.array([0, 1]), rows[:2])
        self.assertEqual(c["tie"]["n"], 2)
        np.testing.assert_equal(m["full"], np.ones(2) * 0.5)

    def test_two_separate_axes(self):
        for pick in [np.array([0, 1]), np.array([1, 0])]:
            first = np.array([[1, 1, -1, -1]] * 2)
            one = np.ones((2, 4))
            perfect = (1 - 2 * pick[:, None]) * np.array([1, -1, -1, 1])
            for x, expected in ((first, (1, 0)), (one, (0, 1)), (perfect, (0, 0))):
                info = choices.decode(x, pick)
                np.testing.assert_equal(info["position_gap"], np.full(2, expected[0]))
                np.testing.assert_equal(info["number_gap"], np.full(2, expected[1]))
            np.testing.assert_equal(info["pool_two"], np.ones(2))
            np.testing.assert_equal(info["pool_four"], np.ones(2))
            zero = choices.decode(np.zeros_like(perfect), pick, True)
            np.testing.assert_equal(zero["accuracy"], np.zeros(2))
            self.assertEqual(ties.decisions(dict(enumerate(first[0])), 0), [1, 1, 1, 1])
            self.assertEqual(ties.decisions(dict(enumerate(one[0])), 1), [1, 1, 0, 0])
            self.assertEqual(
                ties.decisions(dict(enumerate(perfect[0])), 0),
                [1 - int(pick[0]), int(pick[0])] * 2,
            )

    def test_cluster_means(self):
        scores = np.arange(8).reshape(2, 4, 1)
        valid = np.ones((2, 4), bool)
        expected = np.array([[1, 0, 1, 0], [0, 0, 0, 0]], bool)
        result = repeat.compare(scores, expected, valid)
        self.assertAlmostEqual(result[0, 0], 0.25)
        self.assertTrue(np.isnan(result[1, 0]))

    def test_offset(self):
        # Standard odds are a common +2 and unbiased margins of +1 or -1.
        z = np.array([[3.0, 1.0], [1.0, 3.0], [1.0, 3.0], [3.0, 1.0]])
        pick = np.array([0, 1, 0, 1])
        ok = np.array([True, True, False, True])
        both = np.array([False, False, False, True])
        offsets = calibrate.fold_offsets([{"id": j} for j in range(4)], "test", z)
        np.testing.assert_equal(offsets, [2.0] * 4)
        v = calibrate.score(
            z,
            pick,
            ok,
            both,
            dict(zero=0, ties=2.0, blind=1.0, crossfit=offsets),
            np.ones((3, 4)),
        )
        self.assertAlmostEqual(v["zero"]["mean"], 0.5)
        self.assertAlmostEqual(v["ties"]["mean"], 0.75)
        self.assertEqual(v["ties"]["mean"], v["pool_two"]["mean"])
        self.assertEqual(v["ties"]["mean"], v["crossfit"]["mean"])
        self.assertAlmostEqual(v["ties_minus_blind"]["mean"], 0.125)

    def test_prompt_mapping(self):
        for secondary, flip in itertools.product([0, 1], repeat=2):
            text = inf.recognize("q", "a", flip, secondary)[0]["content"]
            self.assertIn(
                f"Reply {1+(flip^secondary)} for yes or {2-(flip^secondary)} for no",
                text,
            )
            self.assertEqual("wrong?" in text, bool(secondary))

    def test_prefix_eos(self):
        class Tok:
            def decode(self, ids, **kwargs):
                return len(ids)

        for i in (511, 512, 513, 1024, 1535, 1536):
            result = length.encode(Tok(), [0] * i + ([1] if i < 1536 else []), {1})
            self.assertEqual(result["n"], i)
            self.assertEqual(result["prefixes"], [min(c, i) for c in length.CUTS])

    def test_exposure(self):
        h = np.ones((2, 2, 3, 2, 2), float)
        h[:, :, :, :, 0] = 3
        h[1, 1] = h[1, 1, :, :, ::-1].copy()
        v, mass = ex.product(h, (0, 1, 2))
        np.testing.assert_allclose(v, [0.25, -0.25])
        np.testing.assert_allclose(mass, 1)
        h[0, 0, 2, 0, :] = 0
        v, mass = ex.product(h, (0, 1, 2))
        self.assertAlmostEqual(mass[0], 0.5)
        self.assertAlmostEqual(v[0], 0.25)
        cells = h.copy()
        report = ex.analyze(
            cells,
            np.zeros((2, 2, 3)),
            np.ones((2, 2, 3, 2)),
            np.array([[1.0, 1.0], [0.0, 2.0], [2.0, 0.0]]),
        )
        self.assertFalse(report["passes_exposure"])

    def test_optimal_integer(self):
        # Exhaust every feasible reallocation in tiny examples.
        for counts in itertools.product(range(3), repeat=3):
            n = sum(counts)
            if not n:
                continue
            for m in itertools.product(*(range(c + 1) for c in counts)):
                r = audit(counts, m)
                loss = []
                for allocation in itertools.product(range(sum(m) + 1), repeat=3):
                    if sum(allocation) != sum(m):
                        continue
                    after = [x - y + z for x, y, z in zip(counts, m, allocation)]
                    loss.append(sum(abs(3 * x - n) for x in after) / (6 * n))
                self.assertAlmostEqual(min(loss), r["optimal_integer_tv"])
                self.assertGreaterEqual(min(loss) + 1e-8, r["unavoidable_tv"])


if __name__ == "__main__":
    unittest.main()
