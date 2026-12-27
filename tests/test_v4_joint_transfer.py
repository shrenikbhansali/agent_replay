from unittest import TestCase
import numpy as np

from tiebench import load_json
from v4 import REPORT
from v4.cross_metrics import Writer
from v4 import joint_transfer as t


class Transfer(TestCase):
    def test_frozen_comparison(self):
        t.check_plan()
        data = load_json(REPORT / "joint_information.json")
        rows = []
        for x in data["panels"].values():
            for c in x["results"].values():
                self.assertTrue(t.check_card(c, 3))
                rows.append(t.selected(c["parts"], (1, 2, 3)))
                self.assertEqual(t.selected(c["parts"], (2, 3))["total"], 2 * c["conflict"])
        scores = t.counts(rows)
        self.assertEqual((scores["added"], scores["strongest_other"]), (6, 3))
        self.assertTrue(scores["strict_win"])
        self.assertFalse(t.counts([t.selected([], (1,))])["strict_win"])

    def test_empty_and_positive(self):
        for conflicts in (False, True):
            first = np.array([0, 1, 1, 0, 1])
            last = 1 - first if conflicts else first
            both = np.ones((1, 5), int)

            def writer(left, right):
                z = np.stack([left, right])[None]
                return Writer(both, z, z * 0, both * 0)

            writers = dict(first=writer(first, last), last=writer(last, first))
            card = t.construct(np.arange(5), np.array([first, last]), np.ones((2, 5), int), writers, 1)
            self.assertEqual(t.check_card(card, 1), 112 if conflicts else 0)
            self.assertEqual(card["observed"]["net"], 5 if conflicts else 0)
            self.assertEqual(card["bounds"]["SS"]["net"], [5, 5] if conflicts else [0, 0])
