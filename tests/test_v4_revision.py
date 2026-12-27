import unittest
import numpy as np
from tiebench import sha256_file
from v4 import ROOT
from v4 import revision as d
from v4.report_revision import sequence, transitions, report, sampler


class Revision(unittest.TestCase):
    def test_followup(self):
        self.assertEqual(sha256_file(ROOT / "prereg/v4_revision.md"), d.PRE)
        solo = [dict(role="system", content="A"), dict(role="user", content="B")]
        for mode in ("sql", "python"):
            groups = [d.dialogue(mode, solo, "Keep my first response", s, "YES", "NO") for s in d.SLOTS]
            self.assertEqual(len(solo), 2)
            for g in groups:
                self.assertEqual(g[:-1], groups[0][:-1])
                self.assertEqual(g[-2], dict(role="assistant", content="Keep my first response"))
                self.assertEqual(g[-1]["role"], "user")
            neutral, a, b = [g[-1]["content"] for g in groups]
            self.assertNotIn("YES", neutral)
            self.assertNotIn("Candidate", neutral)
            self.assertTrue(a.index("YES") < a.index("NO"))
            self.assertEqual(a.replace("YES", "tmp").replace("NO", "YES").replace("tmp", "NO"), b)
            self.assertTrue(a.startswith(d.INTRO))
            self.assertTrue(a.endswith(neutral.split("\n\n")[-1]))

    @staticmethod
    def trial():
        x = np.arange(10) % 2
        ok = np.ones(len(x), int)
        wrong = np.array(["wrong"] * len(x), object)
        rows = {}
        words = {}
        raw = {}
        ended = {}
        for a in d.ARMS:
            z = x if a == "first" else 1 - x
            rows[a] = dict(solo=ok.copy(), one_xy=z.copy(), one_yx=1 - z)
            for advisor in d.ARMS:
                rows[a][advisor + "_check"] = ok.copy()
                rows[a][advisor + "_xy"] = z.copy()
                rows[a][advisor + "_yx"] = 1 - z
            raw[a] = np.array(["my solution"] * len(x), object)
            ended[a] = ok.copy()
            # Item 1 is a mirror. Item 2 has own effects and fails on exchange.
            for advisor in d.ARMS:
                for order in ("xy", "yx"):
                    rows[a][advisor + "_" + order][1] ^= 1
            words[a] = {
                k: np.where(v == 0, "wrong", "right")
                for k, v in rows[a].items()
                if not k.startswith("one")
            }
        rows["first"]["last_check"][2] = 0
        # Two transcripts can differ without changing either response.
        raw["last"][3] = "another correct solution"
        rows["last"]["last_check"][4] = 0
        rows["first"]["solo"][5] = 0
        ended["first"][6] = 0
        words["first"]["first_yx"][7] = "different"
        ok[8] = 0
        rows["first"]["one_yx"][9] = 1
        return rows, words, ended, raw, ok, x, wrong

    def test_placement_and_exchange(self):
        m = sequence(*self.trial())
        for k, expected in [
            ("own_forward", [0, 2, 3, 7, 9]),
            ("own_reverse", [1]),
            ("crossed_forward", [0, 3, 7, 9]),
            ("identical_forward", [0, 7, 9]),
            ("own_copy", [0, 2, 3, 9]),
            ("crossed_copy_reverse", [1]),
            ("one", [0, 1, 2, 3, 4, 6, 7]),
            ("revision_only", [9]),
            ("both_events", [0, 2, 3, 7]),
        ]:
            self.assertEqual(np.flatnonzero(m[k]).tolist(), expected, k)
        self.assertEqual(m["own_net"].sum(), 4)
        self.assertEqual(m["change"].sum(), -3)

    def test_rates_and_full_denominator(self):
        inputs = self.trial()
        grades, words, ended, _, ok, x, wrong = inputs
        stats = {a: [transitions(a, grades[a], words[a], ended[a], ok, x, wrong)] for a in d.ARMS}
        z = stats["first"][0]
        self.assertEqual(z["mean"].mean(), 0.5)
        self.assertEqual(z["other_gain_initial"].sum(), 0)
        self.assertEqual(z["favored_gain_initial"].sum(), 1)
        self.assertEqual(z["other_copied_loss_initial"].sum(), 6)
        ix = np.arange(0, 20, 2)
        group = np.arange(20) // 2
        result = report([sequence(*inputs)], stats, group, ix, sampler(group, 300))
        self.assertEqual(result["full"]["own_net"]["fixed"]["point"], 20)
        self.assertEqual(result["conflicts"]["own_forward"]["point"], 50)
        self.assertEqual(result["groups"]["crossed_forward"], 4)
        self.assertEqual(result["writers"]["last"]["initial"]["point"], 100)
