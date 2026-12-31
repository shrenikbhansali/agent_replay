"""Synthetic only. No report, credential, model, score bank or grade access."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from rank2 import check_ground as c, ground_fit as f, ground_assess as g, ground_panel as p


def _side(seed, offset, n):
    rng = np.random.default_rng(seed)
    index = np.arange(offset, offset+n)
    shape = (n, 6)
    # Blocks with unequal sizes, donor joins and disjoint history/assessment.
    ids = np.array([int(i//6)*3 + (0 if i%6 < 3 else 1 if i%6 < 5 else 2) for i in index])
    groups = np.array([f"g{x}" for x in ids])
    donors = np.array([f"d{x//2}" for x in ids])
    answers = rng.choice(["high", "low", "", "one two", "one three", "A a", "one two three",
                          "Unable to answer based on given passages."], size=shape).tolist()
    scores = {k: {t: rng.integers(-5, 4, size=shape).astype(float) for t in c.ALL} for k in c.VIEWS}
    scores["q"]["l1"][:] = 1
    for t in c.ALL:
        scores["w"][t][:] = 0
    side = p.Side(index, groups, donors, ["a"]*n, answers, dict(e=["one two"]*n, w=["one"]*n),
                  scores, {k: np.ones(n, bool) for k in c.VIEWS}, index%11 == 0, np.zeros(n, bool))
    quality = rng.integers(0, 10, size=shape)
    good = quality >= 2
    eligible = good & ~side.indicators["blank"]
    marks = rng.integers(0, 6, size=shape)
    y = eligible & (marks < 3)
    abstain = side.indicators["abstention"]
    side.indicators.update(good=good, incorrect_refusal=quality == 0, truncated=quality == 1,
                           has_span=eligible & (marks >= 3), has_implicit=eligible & (marks >= 4),
                           implicit_only=eligible & (marks == 5), accepted_abstention=abstain & y)
    side.grades = dict(main=y.astype(float), no_abstention=(y & ~abstain).astype(float),
                       ignore_implicit=(y | side.indicators["implicit_only"]).astype(float))
    return side


class Independent(unittest.TestCase):
    def test_schedules(self):
        z = c.layouts()
        self.assertEqual(len(z), 12)
        self.assertTrue(all(len(set(row)) == 10 for row in z))
        for row in z:
            for i in range(6):
                for j in range(i):
                    self.assertEqual(sum(i in c.ROWS[t] and j in c.ROWS[t] for t in row), 2)
        choices = np.zeros(12, dtype=int)
        self.assertEqual(c._target(np.ones((12, 3)), choices), ([0, 1], 66))

    def test_reconcile(self):
        a, b = _side(91, 0, 48), _side(815, 48, 72)
        hidden = b.grades, b.indicators
        b.grades, b.indicators = None, p.flags(b.answers)
        lock, actions = f.forecast(a, b, {"fixture": "synthetic"})
        b.grades, b.indicators = hidden
        report = g.run(a, b, lock, actions, draws=93)
        def verify():
            return c.verify(a, b, p.MODELS, lock, report, draws=93)
        certificate = verify()
        json.dumps(certificate, allow_nan=False)
        self.assertLess(certificate["maximum_absolute_error"], 1.e-9)
        self.assertEqual(len(certificate["triples"]), 9)
        self.assertEqual(certificate["triples"]["w/direct"]["tied_targets"], 66)
        self.assertEqual(certificate["triples"]["w/all"]["target"], [0, 1])
        for name, cell in certificate["triples"].items():
            stats = certificate["estimates"]
            for which in ["matched", "crossed"]:
                point = stats[f"triple/{name}/target/{which}"]["point"]
                self.assertAlmostEqual(point, 100*cell[which]/cell["target_denominator"])
        results = report["main"]
        for values, expected, key in (
                (results["primary"], certificate["estimates"], "direct/e-q_D"),
                (results["linked"], certificate["donor_linked"], "P/e-w_D"),
                (results["variants"]["ignore_implicit"], certificate["variants"]["ignore_implicit"],
                 "direct/e_S"),
                (results["primary"], certificate["estimates"], "triple/w/rm/target/matched")):
            stat = values["stats"][key]
            with patch.dict(stat, lower=stat["lower"]+.01), self.assertRaises(AssertionError):
                c._reconcile(b, values, {key: expected[key]}, values["linked"], c.Checks())
        spec = lock["main"]["triples"]["w"]["direct"]
        with patch.dict(spec, scheduled=[1, 2]), self.assertRaises(AssertionError):
            verify()
        results["triples"]["q/rm"]["assessment"][0][0] += .001
        with self.assertRaises(AssertionError):
            verify()

    def test_bootstrap_crosses_chunk_boundary(self):
        side = _side(131, 0, 36)
        v = side.y[:, 2]-side.y[:, 5]
        for linked in [True, False]:
            r = c._resample(side, {"v": v}, 519, linked)["v"]
            labels = side.donors if linked else side.groups
            groups, ix = np.unique(labels, return_inverse=True)
            draws = np.random.default_rng(c.SEED).exponential(size=(519, len(groups)))
            totals = sorted(np.average(v, weights=side.w*d[ix])*100 for d in draws)
            self.assertAlmostEqual(r["lower"], totals[12])
            self.assertAlmostEqual(r["upper"], totals[-13])

    def test_no_data_before_both_digests(self):
        with TemporaryDirectory() as folder:
            fpath, apath = [Path(folder)/name for name in ("forecast", "assessment")]
            fpath.write_text(json.dumps(dict(sealed=True, assessment=dict(grades=None))))
            fhash = c._digest(fpath.read_bytes())
            apath.write_text(json.dumps(dict(lock=fhash, seed=c.SEED, draws=c.DRAWS)))
            ahash = c._digest(apath.read_bytes())
            with (patch.multiple(c, FORECAST=fpath, ASSESSMENT=apath),
                  patch.object(p, "history", side_effect=AssertionError("unauthorized")) as history):
                c._gate(fhash, ahash)
                for left, right in [(None, ahash), (fhash, ""), ("0"*64, ahash), (fhash, "0"*64)]:
                    with self.assertRaises(PermissionError):
                        c.audit(left, right)
                apath.write_text(json.dumps(dict(lock="other", seed=c.SEED, draws=c.DRAWS)))
                with self.assertRaises(PermissionError):
                    c.audit(fhash, c._digest(apath.read_bytes()))
                history.assert_not_called()


if __name__ == "__main__":
    unittest.main()
