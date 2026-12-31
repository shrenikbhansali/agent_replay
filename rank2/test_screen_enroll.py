"""Synthetic-only tests. Never import an archive reader."""
from dataclasses import replace
import json
import unittest

from rank2 import screen_enroll as se


MACHINES = frozenset("ABCD")
COLS = ("judge1", "judge2")
SALT = "synthetic-enrollment"


def screen(names="ABC", rater="r", value=10):
    return dict(task2_pred={k: value for k in names}, annotator_id=rater)


def make(i, text="text", doc="doc", lp="en~de", views=None, val=10):
    key = "_###_".join(("official", *lp.split("~"), "news", doc, str(i)))
    data = dict(item_id=key, src=text, hyps=json.dumps(dict(A="yes", B="NO", C="no ", D="")),
                ground_truth__record=json.dumps([dict(
                    item_id=key, screens=[screen(value=val)] if views is None else views)]))
    for col in COLS:
        data[col] = json.dumps([dict(item_id=key, task2_pred={k: val for k in "ABCD"})])
    return data


def masked(*args, **kwargs):
    return se.mask_row(make(*args, **kwargs), MACHINES, COLS)


def old_key(side):
    return next(x for i in range(100) if se.side_of(x := se.hid(str(i)), SALT) == side)


def bank(rows, core=()):
    names = {r.direction: tuple(sorted(MACHINES)) for r in rows}
    return se.Bank(se.link(rows, core, SALT), COLS, COLS, names, tuple(core), SALT)


class ScreenEnrollment(unittest.TestCase):
    def test_numeric_invariance_and_repeats(self):
        one = masked(1, val=1)
        self.assertEqual(one, masked(1, val=-5432.94))
        self.assertEqual(one, masked(1, val="unreadable-but-present"))
        self.assertEqual(one.screens[0].duplicates, 1)
        r = masked(1, views=[screen(), screen("BCA"), screen(rater=2), screen("ABD")])
        b = bank([r])
        summary = se.report(b)
        self.assertEqual(summary, json.loads(json.dumps(summary, allow_nan=False)))
        z = summary["panels"]["en~de"]["total"]
        self.assertEqual(list(s.ordinal for s in r.screens), [0, 1, 2, 3])
        self.assertEqual(z["retained"]["screens"], 4)
        self.assertEqual(z["repeated_screens"], 2)
        self.assertEqual(z["repeated_screens_same_rater"], 1)
        self.assertEqual(z["extra_distinct_raters_same_menu"], 1)
        self.assertEqual(z["unique_item_pairs"], 5)
        self.assertEqual(z["repeated_pair_occurrences"], 7)
        self.assertEqual(z["retained_blanks"], 1)
        self.assertEqual(z["nonblank"]["screens"], 3)
        self.assertEqual(z["generators"]["pairs"][0], [0, 1, 4])
        clean = list(b.eligible("en~de", clean=True, nonblank=True))
        self.assertEqual(len(clean[0].screens), 3)

    def test_missing_slots_and_reference(self):
        missing = screen("BCD")
        missing["task2_pred"]["B"] = None
        x = make(1, views=[screen("ABR"), screen("AB"), screen("ABC", None),
                           missing, screen("ABC"), screen("ABD")])
        x["judge1"] = json.dumps([dict(task2_pred=dict(A=0, B=0, C=0, D="NaN"))])
        r = se.mask_row(x, MACHINES, COLS)
        self.assertEqual(r.coverage, ((3, 1), (4, 2)))
        self.assertEqual(dict(r.exclusions), dict(width=1, reference_or_nonmachine=1,
                         rater_missing=1, rating_missing=1, judge_missing=1))
        self.assertEqual(r.screens[0].ordinal, 4)
        x["hyps"] = json.dumps(dict(A="a", B="b", D="d"))
        self.assertEqual(dict(se.mask_row(x, MACHINES, COLS).exclusions)["hypothesis_missing"], 1)
        x["item_id"] = x["item_id"].replace("official", "challenge")
        self.assertIsNone(se.mask_row(x, MACHINES, COLS))
        x = make(2)
        x["ground_truth__record"] = None
        self.assertFalse(se.mask_row(x, MACHINES, COLS).screens)

    def test_ambiguous_record(self):
        x = make(1)
        x["judge1"] = '[{"task2_pred":{"A":0,"A":1}}]'
        with self.assertRaises(ValueError):
            se.mask_row(x, MACHINES, COLS)
        x["judge1"] = '[{"task2_pred":{}},{"task2_pred":{}}]'
        with self.assertRaises(ValueError):
            se.mask_row(x, MACHINES, COLS)
        x["judge1"] = '[{"item_id":"other"}]'
        with self.assertRaises(ValueError):
            se.mask_row(x, MACHINES, COLS)

    def test_bridge_and_old_noncore_assignment(self):
        # A partial item without any screens connects a new document to CORE.
        first = replace(masked(1, text="  KEY"), old_group=old_key("select"))
        partial = masked(2, text="key", doc="fresh", lp="en~es", views=[])
        last = replace(masked(3, text="different", doc="fresh", lp="en~es"),
                       old_group=old_key("assess"))
        b = bank([first, partial, last], ["en~de"])
        self.assertEqual({r.side for r in b.rows}, {"select"})
        self.assertEqual({r.group for r in b.rows}, {first.old_group})
        self.assertEqual(len(b.select("en~es", "select")), 1)
        self.assertFalse(b.select("en~es", "select", clean=True))
        summary = se.report(b)
        v = summary["donors"]["en~es"]["en~de"]["select"]
        self.assertEqual((v["same_doc_items"], v["same_source_items"], v["same_components"]), (0, 0, 1))

    def test_conflict_and_global_folds(self):
        left = replace(masked(1, text="one", doc="a"), old_group=old_key("select"))
        right = replace(masked(2, text="two", doc="b"), old_group=old_key("assess"))
        rows = [left, right, masked(3, text="one", doc="c", lp="en~es"),
                masked(4, text="two", doc="c", lp="en~es")]
        b = bank(rows, ["en~de"])
        self.assertEqual({r.side for r in b.rows}, {"conflict"})
        self.assertFalse(b.select("en~es", "assess"))
        self.assertEqual(len(b.select("en~es", "conflict")), 2)
        f = b.rows[0].fold
        self.assertEqual(len(b.fold("en~es", f, True)), 2)
        self.assertFalse(b.fold("en~es", f, False))
        self.assertEqual(se.report(b)["previous_core_item_assignments"], {"conflict": 2})
        self.assertEqual(b.rows, tuple(reversed(bank(rows[::-1], ["en~de"]).rows)))

    def test_prior_shared_components(self):
        rows = (masked(1, "one", "a"), masked(2, "two", "b"), masked(3, "three", "c"))
        prior = se.Prior()
        prior.add("mist_xlsum", "donor", "select", source=rows[0].source)
        prior.add("mist_xlsum", "donor", "select", source=rows[1].source)
        prior.add("wmt24", "other", "assess", doc=rows[1].doc)
        a, b, c = se.link(rows, (), SALT, prior)
        self.assertEqual(a.group, b.group)
        self.assertFalse(a.clean or b.clean)
        self.assertTrue(c.clean)
        self.assertEqual(a.prior, (("mist_xlsum", "select"), ("wmt24", "assess")))
        self.assertEqual(se._links([a, b, c])["clean"]["components"], 1)
        empty = masked(4, "", "d")
        self.assertFalse(se.link([empty], (), SALT)[0].clean)
        prior.add("wmt25", "other", "assess", doc=rows[2].doc)
        joined = se.link(rows, (), SALT, prior)
        self.assertEqual(len({r.group for r in joined}), 1)
        self.assertTrue(all(not r.clean for r in joined))


if __name__ == "__main__":
    unittest.main()
