import unittest
from itertools import permutations, product
from copy import deepcopy
import numpy as np

from tiebench import load_json
from tiebench import joint as j
from tiebench import check_joint as verify
from v4 import REPORT


class PairedLogs(unittest.TestCase):
    def test_bit_order(self):
        h = j.encode(j.BITS)
        self.assertTrue(np.array_equal(h, np.ones(64, int)))
        self.assertEqual(j.POS, 54)
        self.assertEqual(j.REV, 45)
        self.assertTrue(np.array_equal(j.expand(j.sparse(h)), h))
        for bad in [[1], [[2, 1, 1, 0, 0, 0]]]:
            with self.assertRaises(ValueError):
                j.encode(bad)
        with self.assertRaises(ValueError):
            j.expand({"0110": 3})

    def test_fixed_agreement(self):
        rng = np.random.default_rng(617)
        for level in ("triples", "joint_solo", "condition"):
            a = j.design(level)
            for t in range(20):
                # Force enough positive and reverse support for a meaningful test.
                left = [6, 5] + rng.integers(0, 8, size=3).tolist()
                right = [5, 6] + rng.integers(0, 8, size=3).tolist()

                def calc(p):
                    return np.bincount(8 * np.array(left) + np.array(p), minlength=64)

                h = calc(right)
                alts = [calc(v) for v in set(permutations(right))]
                alt = [v for v in alts if np.array_equal(a @ v, a @ h)]
                for k, target in zip(j.MODE, (j.P.astype(int), j.NET)):
                    scores = [int(target @ v) for v in alt]
                    self.assertEqual([min(scores), max(scores)], j.separate(h, level)[k])

    def test_complete_brute_force(self):
        rng = np.random.default_rng(123)
        all_pairs = np.array(list(product(range(64), repeat=2)))
        for level in ("margins", "pairwise", "joint_solo", "BB", "SG"):
            a = j.design(level)
            moments = a[:, all_pairs].sum(2)
            for i in (54, 45):
                x = np.bincount([i, rng.integers(64)], minlength=64)
                mask = (moments == (a @ x)[:, None]).all(0)
                assert mask.any()
                bounds, proofs = j.optimize(x, level)
                certs = j.certificates(x, level, bounds)
                for k, target in zip(j.MODE, (j.P.astype(int), j.NET)):
                    scores = target[all_pairs[mask]].sum(1)
                    self.assertEqual(bounds[k], [int(scores.min()), int(scores.max())])
                    for b, s in enumerate((1, -1)):
                        verify.validate_endpoint(
                            level, k, j.sparse(x), proofs[k][b], certs[k][b], bounds[k][b], s
                        )

    def test_independent_report(self):
        data = load_json(REPORT / "joint_information.json")
        n, _, counts = verify.validate(data)
        self.assertEqual(n, 3024)
        self.assertEqual([counts[k] for k in verify.LEVELS], [0, 2, 8, 10, 9])
        part = deepcopy(data["panels"]["bird_qwen3"]["results"]["orig"]["parts"][0])
        part["dual"]["pairwise"]["net"][0] = [1, {"0": 123456}]
        with self.assertRaises(AssertionError):
            verify.validate_part(part)
