import unittest
import numpy as np
from tiebench import load_json, sha256_file
from v4 import REPORT, ROOT
from v4.token_credit import credit_masks, design, assemble, ARMS, SEEDS, PROTOCOL
from v4.cross_metrics import Writer
from v4.report_token import metrics


class TokenCredit(unittest.TestCase):
    def test_distinct_normalizer(self):
        a, b = [4, 1, 6, 7, 9], [4, 1, 2, 9]
        masks, counts, j = credit_masks(a, b, True)
        self.assertEqual(counts, dict(fork=4, all=10, tail=6, next=4))
        self.assertEqual(j, 2)
        for k in ARMS:
            m = masks[k]
            self.assertEqual(sum(map(sum, m)), 2 * (len(a) + len(b)))
            for u, v in [(0, 1), (2, 3)]:
                self.assertTrue(all(x + y == 2 for x, y in zip(m[u], m[v], strict=True)))
        self.assertEqual([r[j] for r in masks["forkF"]], [2, 0, 0, 2])
        self.assertEqual([r[j] for r in masks["forkL"]], [0, 2, 2, 0])
        self.assertEqual([r[j] for r in masks["tailF"]], [1] * 4)
        self.assertEqual([r[j + 1] for r in masks["nextF"]], [2, 0, 0, 2])

    def test_eos_and_single(self):
        a, b = [4, 1, 6, 7, 9], [4, 1, 9]
        with self.assertRaises(AssertionError):
            credit_masks(a, a, True)
        masks, counts, j = credit_masks(a, b, True)
        self.assertEqual(counts["next"], 0)
        self.assertEqual(masks["nextF"], masks["nextL"])
        masks, counts, j = credit_masks(b, b, False)
        self.assertEqual(sum(counts.values()), 0)
        self.assertTrue(all(masks[k] == masks["sym"] for k in masks))

    def test_loss_identity(self):
        rng = np.random.default_rng(768)
        a, b = [1, 2, 5, 7], [1, 3, 4]
        masks, _, j = credit_masks(a, b, True)
        means = rng.standard_normal((2, 2, 5, 8))
        means[1, :, : j + 1] = means[0, :, : j + 1]
        ce = np.logaddexp.reduce(means, axis=-1, keepdims=True) - means
        loss = {}
        for policy, mask in masks.items():
            loss[policy] = sum(
                ce[t, s, k, y] * mask[t * 2 + s][k]
                for t, targets in enumerate((a, b))
                for s in (0, 1)
                for k, y in enumerate(targets)
            )
        x = means[0, :, j, a[j]] - means[0, :, j, b[j]]
        self.assertAlmostEqual(loss["forkF"] - loss["forkL"], -2 * (x[0] - x[1]))
        for letter in ("F", "L"):
            self.assertAlmostEqual(
                loss["all" + letter] + loss["sym"], loss["fork" + letter] + loss["tail" + letter]
            )

    def test_full_tokens_match(self):
        groups, proof = design(
            [("1", [1], [2], [3, 4, 6], [3, 5, 6], "tie"), ("2", [3], [4], [5, 6], [5, 6], "only0")]
        )
        stages = [assemble(groups, name) for name in ARMS]
        self.assertEqual(proof["total_answers"], 20)
        for rows in stages:
            self.assertEqual([r[:2] for r in rows], [r[:2] for r in stages[0]])
            self.assertEqual(rows[-4:], stages[0][-4:])

    def test_perfect_writers(self):
        n = 6
        a = np.array([[1, 0, 0, 1, 1, 0]])
        both = np.ones_like(a)
        full = np.stack((a, 1 - a), axis=1)
        w = [Writer(both, out, 1 - out, 1 - both) for out in (full, full[:, ::-1, :])]
        fits = {k: w[0 if k.endswith("F") else 1] for k in ARMS}
        fits.update(tailL=w[0], nextL=w[0])
        out = metrics(fits, [a[0], 1 - a[0]], [both[0], both[0]], np.arange(n))
        self.assertEqual(out["pairs"]["fork"]["copies"]["counts"], [n])
        self.assertAlmostEqual(out["contrasts"]["over_half"]["point"], 50)
        self.assertAlmostEqual(out["contrasts"]["interaction"]["point"], 0)
        self.assertAlmostEqual(out["contrasts"]["vs_next"]["point"], 100)

    def test_enrollment(self):
        source = load_json(REPORT / "token" / "enrollment.json")
        self.assertEqual(len(source), 12)
        self.assertEqual(sha256_file(ROOT / "prereg/v4_token_credit.md"), PROTOCOL)
        for entry in source.values():
            cfg = entry["identifiers"]
            self.assertIn(cfg["seed"], SEEDS)
            self.assertEqual(cfg["protocol"], PROTOCOL)
            self.assertEqual(cfg["masks"], sha256_file(ROOT / "src/v4/token_credit.py"))
            self.assertEqual(cfg["bank_design"], sha256_file(ROOT / "src/v4/name_design.py"))
            c = entry["contract"]
            self.assertEqual(c["n"], c["steps"] * 8)
            self.assertLess(c["percent"]["fork"], 2)
            self.assertEqual(c["touched"]["fork"], 4 * c["counts"]["tie"])
            self.assertEqual(len(set(c["assignments"].values())), len(ARMS))
