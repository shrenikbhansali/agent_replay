"""Synthetic tests for the independent post-promotion WMT26 check."""
from __future__ import annotations

import hashlib
import itertools
import json
import unittest
from unittest.mock import Mock, patch

import numpy as np

from rank2 import check_screen as c, screen_panel as reader


def panel(x, y, systems=None, items=None, groups=None, lp="eng_Latn~A", side="assess"):
    x = np.array(x, float)
    n, _, j = x.shape
    if systems is None:
        systems = np.tile(np.arange(3), (n, 1))
    if items is None:
        items = np.arange(n)
    if groups is None:
        groups = items
    return reader.Panel(lp, side, tuple("ABCDE"), tuple("abcd"[:j]),
                        np.array(systems, int), np.asarray(items, str), np.arange(n),
                        np.asarray(groups, str), np.asarray(np.arange(n) % 3, str),
                        np.full(n, "test"), np.ones(n, bool), np.ones(n, bool), x, np.array(y, float))


def fixture():
    """Pair-payoff and PDP choose judge b. Triple utility chooses judge a."""
    lp = ("eng_Latn~A", "ces_Latn~B")
    pairs = {k: tuple(panel([[[2, 1], [0, 2], [1, 0]]], [[1, .75, 0]],
                            lp=k, side=side) for side in ("select", "assess")) for k in lp}
    scores = [.25/np.sqrt(13/12), .75/np.sqrt(13/12)]
    obj = dict(pdp=scores, weighted=scores, occurrence=scores, pair=[2/3, 5/6],
               utility=[1, .75], uniform=[1, .75])
    choices = {k: int(k not in ("utility", "uniform")) for k in obj}
    support = dict(screens=1, items=1, item_systems=3, repeated_item_systems=0,
                   pair_occurrences=3, distinct_pairs=3, ordered_differences=6,
                   repeated_pairs=0, extra_pair_screens=0, multiplicity={"1": 3})
    hist = dict(objectives=obj, support=support, contrasts=[.25, .25, 1/6])
    sel = dict(history={k: hist for k in lp}, policies={k: choices for k in lp})
    point = dict(zip(c.MAIN, [25, 25, 100/6]))
    rows = dict(point, TV=100, gain=25, loss=0, grade=100, first=25)
    for k, j in choices.items():
        rows["U2/"+k] = 100*obj["pair"][j]
        rows["U3/"+k] = 100*obj["utility"][j]
    rows.update({"tie/pdp": 0, "tie/utility": 0, "first/utility": 100, "first/pdp": 75,
                 "U3/spread": 100, "U3/oracle": 100, "U3/random": 100*7/12,
                 "path/occurrence-pdp": 0, "path/weighted-occurrence": 0,
                 "path/pair-weighted": 0, "path/utility-pair": 25})

    def stats(data):
        return {k: dict(point=x, lower=x, upper=x) for k, x in data.items()}

    detail = dict(historical=dict(contrasts=list(point.values())),
                  changed={k: bool(choices[k]) for k in c.LOCAL}, fixed_two=[200/3, 500/6],
                  fixed_three=[100, 75], expected=rows, uncertainty=stats(point))
    counts = {name: {k: dict(screens=int(flag), groups=int(flag))
                     for k in lp for flag in [name not in c.SOURCES or k.startswith(c.SOURCES[name])]}
              for name in ("english", "czech", "clean", "nonblank")}
    result = dict(draws=80, seed=c.SEED, tests=dict(primary=True, width=True),
                  details={k: detail for k in lp}, support=counts, full=stats(rows),
                  primary=stats(point), leave_one_out={k: point for k in lp},
                  switching={k: choices[k]*2 for k in c.LOCAL},
                  subsets={k: stats(point) for k in [*counts, "both", "rater", "uniform"]})
    return pairs, sel, result


class TestIndependent(unittest.TestCase):
    def test_lotteries_exhaustive(self):
        x = np.array(list(itertools.product(range(3), repeat=3)))[:, :, None]
        y = np.tile([1., 0., .3], (len(x), 1))
        p = panel(x, y)
        q, t, tickets = c._payoffs(p)
        for i, row in enumerate(x[:, :, 0]):
            for width, values in [(2, q), (3, t)]:
                winners = [max(order[:width], key=row.__getitem__)
                           for order in itertools.permutations(range(3))]
                self.assertAlmostEqual(values[i, 0], y[i, winners].mean())
                if width == 3:
                    np.testing.assert_array_equal(tickets[i, :, 0], np.bincount(winners, minlength=3))

    def test_repeats(self):
        arms = [[0, 1, 2], [0, 1, 3], [0, 1, 3], [0, 1, 2]]
        scores = np.array([[3, 1, 2], [3, 1, 0], [3, 1, 0], [0, 2, 1]])
        x = np.stack([scores, np.ones_like(scores)], axis=-1)
        y = [[1, 0, .5], [.5, 1, 0], [0, .5, 1], [0, .75, 1]]
        p = panel(x, y, arms, [1, 1, 1, 2], [0, 0, 0, 0])
        v, _, count = c._history(p)
        self.assertEqual(count["multiplicity"], {"1": 5, "2": 2, "3": 1})
        np.testing.assert_allclose(c._weights(p), [1/6]*3+[.5])
        # Pair AB occurs three times and cancels. AC and BC are singletons.
        dx = [2, 1, -1, 3, 1, -2, -1, 1]
        dy = [0, .5, -.5, -.25, .25, -.75, -1, -.25]
        corr = np.corrcoef(np.r_[dx, np.negative(dx)], np.r_[dy, np.negative(dy)])[0, 1]
        np.testing.assert_allclose(v["pdp"], [corr, 0])
        for name, repetitions in (("weighted", [1, 1, 1, 3]), ("occurrence", [1]*4)):
            xy = [[scores[i, a]-scores[i, b], y[i][a]-y[i][b]]
                  for i, r in enumerate(repetitions) for _ in range(r)
                  for a, b in itertools.permutations(range(3), 2)]
            np.testing.assert_allclose(v[name], [np.corrcoef(np.array(xy).T)[0, 1], 0])
        x[1, 0, 0] = 8
        with self.assertRaisesRegex(ValueError, "score changed"):
            c._history(panel(x, y, arms, [1, 1, 1, 2], [0, 0, 0, 0]))

    def test_bootstrap(self):
        x = np.zeros((6, 3, 1))
        p = panel(x, np.zeros_like(x[:, :, 0]), items=list("abbcde"), groups=list("aaaabb"))
        w = np.array([1/6, 1/12, 1/12, 1/6, 1/4, 1/4])
        np.testing.assert_allclose(c._weights(p), w)
        x = np.arange(6)/5
        for mode, offset in (("group", 0), ("rater", 2), ("both", 1), ("uniform", 0)):
            rng = np.random.default_rng(c.SEED+offset)
            mass = np.tile(w if mode != "uniform" else np.ones(6)/6, (123, 1))
            if mode != "rater":
                mass *= rng.exponential(size=(123, 2))[:, [0, 0, 0, 0, 1, 1]]
            if mode in ("both", "rater"):
                mass *= rng.exponential(size=(123, 3))[:, np.arange(6) % 3]
            draws = sorted(100*(mass@x)/mass.sum(1))
            data = {"a": (p, {"x": x})}
            z = c._intervals(data, 123, mode)["x"]
            self.assertAlmostEqual(z["lower"], draws[2])
            self.assertAlmostEqual(z["upper"], draws[-3])
            data["b"] = (p, {"x": -x})
            self.assertLess(max(map(abs, c._intervals(data, 123, mode)["x"].values())), 1.e-10)

    def test_comparison(self):
        args = fixture()
        z = c.verify(*args, draws=80)
        self.assertTrue(z["tests"]["width"])
        json.dumps(z, allow_nan=False)
        pairs, selection, result = fixture()
        result["primary"][c.MAIN[0]]["lower"] = -2.
        with self.assertRaisesRegex(ValueError, "interval"):
            c.verify(pairs, selection, result, 80)
        pairs, selection, result = fixture()
        selection["policies"]["eng_Latn~A"]["pair"] = 0
        with self.assertRaisesRegex(ValueError, "historical choice"):
            c.verify(pairs, selection, result, 80)

    def test_gate(self):
        # No filesystem paths or input files used.
        def file(raw):
            f = Mock()
            f.is_file.return_value = True
            f.is_symlink.return_value = False
            f.read_bytes.return_value = raw
            return f, hashlib.sha256(raw).hexdigest()
        forecast, digest = file(b'{"a":1,"a":2}')
        report, sha = file(b'{}')
        with patch.object(c, "FORECAST", forecast), patch.object(c, "ASSESSMENT", report), \
                patch.object(reader, "read") as read:
            with self.assertRaises(PermissionError):
                c.audit(digest, "not-a-digest")
            forecast.read_bytes.assert_not_called()
            with self.assertRaises(PermissionError):
                c.audit(digest, "e"*64)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                c.audit(digest, sha)
            read.assert_not_called()

    def test_promoted_descriptors(self):
        keys = [("eng_Latn" if i < 14 else "ces_Latn")+"~"+str(i) for i in range(17)]
        empty = dict.fromkeys(keys, {})
        blank = dict(labels=None, scores=None, judges=list(c.ROSTER))
        seal = dict(job="1", schema="wmt26-observed-triples-v1", sealed=True, pins={"a": "b"},
                    selection=dict(policies=empty, history=empty, keys=list(c.MAIN)),
                    panels={k: dict(history=blank, future=blank) for k in keys})
        report = dict(job="2", pins=seal["pins"], seed=c.SEED, draws=c.DRAWS, details=empty,
                      assessment={k: dict(blank, labels="h", scores="s") for k in keys})

        def fake(data):
            file = Mock()
            file.is_symlink.return_value = False
            file.is_file.return_value = True
            raw = json.dumps(data).encode()
            file.read_bytes.return_value = raw
            return file, hashlib.sha256(raw).hexdigest()

        first, digest = fake(seal)
        report["forecast"] = digest
        second, pin = fake(report)
        with patch.object(c, "FORECAST", first), patch.object(c, "ASSESSMENT", second):
            self.assertEqual(c._gate(digest, pin), (seal, report))
        report["assessment"][keys[0]]["judges"] = list(reversed(c.ROSTER))
        second, pin = fake(report)
        with patch.object(c, "FORECAST", first), patch.object(c, "ASSESSMENT", second):
            with self.assertRaisesRegex(ValueError, "roster"):
                c._gate(digest, pin)


if __name__ == "__main__":
    unittest.main()
