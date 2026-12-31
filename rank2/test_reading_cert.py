"""Synthetic, exact tests for reading_cert.py. No package dependencies."""
import copy
from fractions import Fraction
from itertools import product
import json
import unittest
from unittest.mock import patch

if __package__:
    from . import reading_cert as rc
else:
    import reading_cert as rc


class TestCertificate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.proof = json.loads(json.dumps(rc.certificate()))

    def test_exact_replay_without_generator(self):
        with patch.object(rc, "_dual", side_effect=RuntimeError("dual regenerated")), \
             patch.object(rc, "_witnesses", side_effect=RuntimeError("primal regenerated")):
            stats = rc.verify(self.proof)
        self.assertEqual(set(stats), {"2", "3", "4"})
        fields = ("departure", "diameter", "oracle_departure", "oracle_diameter",
                  "interaction_departure")
        for d, expected in {"2": (5, 9, 4, 8, 10), "3": (3, 6, 2, 3, 6),
                            "4": (0, 0, 0, 0, 0)}.items():
            self.assertEqual(tuple(36*Fraction(stats[d][k]) for k in fields), expected)

    def test_board_coverage(self):
        # Independent census of the sorted nested row lengths.
        triples = {f"{a}{b}{c}" for a, b, c in product(range(4), repeat=3) if a >= b >= c}
        rectangles = {k for k in triples if len(set(k)-{"0"}) <= 1}
        self.assertEqual(rc.selector_shapes(), triples)
        self.assertEqual(rc.oracle_shapes(), rectangles)
        self.assertEqual([len(rc._basis(d)) for d in (2, 3, 4)], [20, 32, 36])
        with self.assertRaisesRegex(ValueError, "nonnested"):
            rc._shape([1, 2, 0])

    def test_triple_mixture_and_strict_hierarchy(self):
        same = tuple(6*int(a == b) for a, b in rc.CELLS)
        # Complement in the actual declared mask order, independent of lexicographic order.
        flip = tuple(6*int(all(s != t for s, t in zip(rc.MASKS[a], rc.MASKS[b])))
                     for a, b in rc.CELLS)
        joint = tuple((x+y)//2 for x, y in zip(same, flip))
        self.assertEqual(list(joint), self.proof["proofs"]["3"]["selection"]["high"])
        for law in (same, flip):
            with self.assertRaisesRegex(ValueError, "exposure"):
                rc.check_law(law, 2)
        for degree in (2, 3):
            law = self.proof["proofs"][str(degree)]["selection"]["high"]
            rc.check_law(law, degree)
            with self.assertRaisesRegex(ValueError, "exposure"):
                rc.check_law(law, degree+1)
        # A single exact cell is first observable at order four.
        for h in range(36):
            point = [int(i == h) for i in range(36)]
            self.assertEqual([rc.observable(point, d) for d in rc.DEGREES],
                             [False, False, True])

    def test_witness_times_primitive_inputs(self):
        # Evaluate all 8-reader choices without using the verifier's slot arrays.
        for level, expected in [("2", (0, 4, 9, 28, 32, 36)),
                                ("3", (21, 24, 27, 30, 32, 33))]:
            totals = []
            receipt = self.proof["proofs"][level]
            for policy in ("selection", "oracle"):
                case = receipt[policy]
                grades = case["grades"]
                cells = []
                for a, b in product(self.proof["masks"], repeat=2):
                    ids = {2*i+bit for i, bit in enumerate(a+b)}
                    if policy == "oracle":
                        cells.append(int(any(grades[i] for i in ids)))
                    else:
                        winner = next(i for i in case["judge"] if i in ids)
                        cells.append(grades[winner])
                totals.extend(sum(p*x for p, x in zip(law, cells)) for law in
                              (case["low"], [1]*36, case["high"]))
            self.assertEqual(tuple(totals), expected)

    def test_reject_corrupt_duals(self):
        z = copy.deepcopy(self.proof)
        d = z["proofs"]["2"]["dual"]
        del d["310"]
        with self.assertRaisesRegex(ValueError, "coverage"):
            rc.verify(z)
        z = copy.deepcopy(self.proof)
        d = z["proofs"]["2"]["dual"]
        d["310"]["hi"][0] = 0
        with self.assertRaisesRegex(ValueError, "pointwise"):
            rc.verify(z)
        z = copy.deepcopy(self.proof)
        d = z["proofs"]["2"]["dual"]
        d["310"]["hi"][0] += 1  # domination still holds, observability fails
        with self.assertRaisesRegex(ValueError, "identified"):
            rc.verify(z)
        z = copy.deepcopy(self.proof)
        z["proofs"]["2"]["dual"]["310"]["hi"][0] = 3.0
        with self.assertRaisesRegex(ValueError, "exact integers"):
            rc.verify(z)

    def test_reject_corrupt_lower_witness(self):
        z = copy.deepcopy(self.proof)
        case = z["proofs"]["2"]["selection"]
        case["judge"][0] = case["judge"][1]
        with self.assertRaisesRegex(ValueError, "priority"):
            rc.verify(z)
        z = copy.deepcopy(self.proof)
        case = z["proofs"]["2"]["selection"]
        case["other"] = case["judge"][:]
        with self.assertRaisesRegex(ValueError, "opposite"):
            rc.verify(z)
        z = copy.deepcopy(self.proof)
        case = z["proofs"]["2"]["oracle"]
        case["high"] = list(rc.PRODUCT)  # feasible, but no longer proves the diameter
        with self.assertRaisesRegex(ValueError, "disagree"):
            rc.verify(z)
        bad = list(rc.PRODUCT)
        bad[0], bad[-1] = -1, 3
        with self.assertRaisesRegex(ValueError, "probability"):
            rc.check_law(bad, 2)


if __name__ == "__main__":
    unittest.main()
