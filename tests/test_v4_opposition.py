import unittest
import numpy as np

from tiebench import sha256_file, load_json
from v4 import ROOT
from v4 import opposition as o, token_credit as tc
from v4.cross_metrics import Writer
from v4.report_opposition import factorial, summarize


class OppositeCredit(unittest.TestCase):
    def test_enrollment(self):
        self.assertEqual(sha256_file(ROOT / "prereg/v4_opposition.md"), o.PLAN)
        entries = load_json(o.ENROLL)
        self.assertEqual(len(entries), len(o.READERS) * len(o.SPLITS) * len(o.SEEDS))
        old = load_json(o.REPORT / "token/enrollment.json")
        for tag, info in entries.items():
            c = info["contract"]
            cfg = info["identifiers"]
            self.assertEqual(cfg["ancestor"], sha256_file(o.t.__file__))
            self.assertEqual(cfg["protocol"], o.PLAN)
            self.assertEqual(
                c["touched"]["all"], c["touched"]["fork"] + c["touched"]["tail"]
            )
            self.assertGreater(c["touched"]["tail"], 25 * c["touched"]["fork"])
            if cfg["reader"] in o.PRIMARY:
                self.assertEqual(
                    {k: v for k, v in c.items() if k != "opposition"},
                    old[tag]["contract"],
                )
            for key in ("allF", "allL", "forkF", "forkL"):
                self.assertEqual(c["opposition"][key], c["assignments"][key])

    def test_unequal_lengths(self):
        groups, stats = tc.design(
            [
                ("one", [31], [22], [1, 2, 3, 4, 9], [1, 2, 5, 9], "tie"),
                ("two", [21], [11], [51, 9], [51, 9], "only0"),
                ("three", [22], [23], [51, 9], [51, 52, 53, 9], "tie"),
                ("four", [9], [8], [1, 6, 9], [1, 6, 9], "only1"),
            ]
        )
        original = tc.assemble(groups, "allF")
        a = {k: o.assemble(original, stats, k)[0] for k in o.ARMS}
        for tag in ("forkF", "forkL", "allF", "allL"):
            self.assertEqual(a[tag], tc.assemble(groups, tag))
        self.assertEqual(a["oppF"][0][2], [1, 1, 2, 0, 0])
        self.assertEqual(a["oppL"][0][2], [1, 1, 0, 2, 2])
        self.assertEqual(a["oppF"][2][2], [1, 1, 0, 2])
        self.assertEqual(a["oppF"][8][2], [1, 2])
        for k in ("oppF", "oppL"):
            self.assertEqual(a[k][4:8], original[4:8])
            for i in range(0, len(original), 2):
                u, v = [z[-1] for z in a[k][i : i + 2]]
                self.assertEqual(
                    [x + y for x, y in zip(u, v, strict=True)], [2] * len(u)
                )

    def test_gradient_allocation_identity(self):
        arrays = np.random.default_rng(29).normal(size=(4, 3, 9))
        g = factorial(dict(zip(("allF", "allL", "oppF", "oppL"), arrays, strict=True)))
        np.testing.assert_allclose(g["full"], g["first"] + g["later"])
        np.testing.assert_allclose(g["crossed"], g["first"] - g["later"])

    def test_single_position_controls_output(self):
        labels = np.array([[1, 0, 1, 0], [0, 1, 0, 1]])

        def w(f):
            y = labels if f else labels[::-1]
            a = np.tile(y, (3, 1, 1))
            return Writer(np.ones((3, 4), int), a, 1 - a, np.zeros((3, 4), int))

        writer = {k: w(k[-1] == "F") for k in o.ARMS}
        r = summarize(writer, labels, np.ones_like(labels), np.arange(4))
        self.assertTrue(r["directional"] and r["quantitative"])
        self.assertEqual(r["effects"]["crossed"]["point"], 100.0)
        self.assertEqual(r["effects"]["later"]["point"], 0.0)
        self.assertEqual(r["pairs"]["opp"]["counts"]["copies"], [4, 4, 4])
        writer["oppL"], writer["oppF"] = writer["oppF"], writer["oppL"]
        v = summarize(writer, labels, np.ones_like(labels), np.arange(4))
        self.assertFalse(v["directional"])
        self.assertEqual(v["effects"]["first"]["point"], 0.0)
        self.assertEqual(v["effects"]["later"]["point"], 100.0)
        self.assertEqual(v["pairs"]["opp"]["counts"]["reverse"], [4, 4, 4])
