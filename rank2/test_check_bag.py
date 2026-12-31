"""Synthetic-only checks for the independent shuffle audit."""
from __future__ import annotations

import copy
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from rank2 import check_bag as c


class CheckBag(unittest.TestCase):
    def test_physical(self):
        e = " A\tＦＯＯ, an bar!  cat foo an bar! "
        b = " cat  foo an bar! A\tＦＯＯ, an bar! "
        u = " an\tＦＯＯ, foo  A cat bar! an bar! "
        answers = ["Foo bar", "", "a", "B.A.R.!", "bar cat", "missing"]
        # Ordinal constraints apply to all candidates simultaneously.
        with self.assertRaises(AssertionError):
            c._physical(e, b, u, answers)
        got = c._physical(e, b, u, answers[:4])
        self.assertEqual(got.tolist(), [[2, 0, 0, 2], [2, 0, 0, 2], [0, 0, 0, 2]])
        # Same support bitmap, but the overlapping second match disappeared.
        with self.assertRaises(AssertionError):
            c._physical("x x x z", "x x z x", "x z x x", ["x x"])
        with self.assertRaises(AssertionError):
            c._physical("x y", "x y", "x z", ["x"])
        with self.assertRaises(AssertionError):
            c._physical("x y", "y\tx", "y x", ["x"])

    def test_columns_and_order(self):
        def entry(i, vals):
            stats = [dict(count=1, name=dict(name=m), mean=x) for m, x in zip(c.METRICS, vals)]
            return dict(instance_id=i, train_trial_index=0, stats=stats[::-1])
        first, second = entry("aa", [0, 1, .6]), entry("bb", [0, 0, .25])
        got = c._column([first, second], ["bb", "aa"])
        self.assertEqual(got.tolist(), [[0, 0, .25], [0, 1, .6]])
        for bad in [[first, first], [second], [dict(first, perturbation="x")],
                    [dict(first, train_trial_index=1)], [entry("aa", [.2, 1, 0])]]:
            with self.assertRaises(AssertionError):
                c._column(bad, ["aa"])
        order, means = c._order(np.array([[1., 0, 1], [0., 0, 1], [0., 1, 0]]), [2, 2, 3])
        self.assertEqual(means.tolist(), [.25, .5, .5])
        self.assertEqual(order.tolist(), [1, 2, 0])

    def test_all_prefixes(self):
        order = np.array([2, 4, 1, 0, 3])
        x = np.array(list(product(range(3), repeat=5)))
        exact = [[max(order[:k], key=lambda t: row[t]) for k in range(1, 6)] for row in x]
        self.assertTrue(np.array_equal(c._winners(x, order), exact))
        with self.assertRaises(AssertionError):
            c._winners(x, np.array([2, 4, 1, 0, 0]))

    def test_frozen_choices(self):
        rng = np.random.default_rng(534)
        history = np.array([True, False]*5)
        ids = dict(indices=np.arange(1, 11), groups=np.arange(10), wrong_groups=np.arange(10),
                   select=history)
        grades = {k: rng.integers(0, 2, (10, 6)).astype(float) for k in c.METRICS}
        scores = {a: {t: rng.integers(0, 3, (10, 6)).astype(float) for t in c.hi.DIRECT}
                  for a in c.ARMS}
        def sig(mask):
            digest = lambda a: c.hi._digest(a[mask].tobytes())
            return dict(index=c._token(ids["indices"][mask]), rows=5, groups=5, donors=5,
                        scores={"c"+k: {t: digest(x) for t, x in scores[k].items()} for k in "qew"},
                        grades={"c": {k: digest(x) for k, x in grades.items()}})
        means = grades[c.MAIN][history].mean(0)
        order = sorted(range(6), key=lambda i: -means[i])
        lock = dict(history=sig(history), assessment=dict(sig(~history), grades=None),
                    selection={"c": dict(order=order, means=means.tolist())}, actions={})
        ref = dict(actions={})
        for k in c.ARMS:
            full, pair = {}, {}
            for tag, bank in scores[k].items():
                x = np.array([[max(order[:j], key=lambda t: row[t]) for j in range(1, 7)]
                              for row in bank[~history]])
                full[tag], pair[tag] = c._token(x), c._token(x[:, [3, -1]])
            if k in "qew":
                lock["actions"]["c"+k] = dict(actions=full)
            ref["actions"][k] = pair
        args = (ids, grades, scores, dict(assessment=sig(~history)), lock, ref)
        actions, mask, _, _ = c._choices(*args)
        self.assertTrue(np.array_equal(mask, ~history))
        self.assertEqual(actions["b"].shape, (5, 3, 2))
        ref["actions"]["u"]["q314"] = "0"*64
        with self.assertRaises(AssertionError):
            c._choices(*args)

    def test_signal_replay(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            refs = np.arange(120, dtype="<i4").reshape(12, 10) % 70
            y = np.column_stack([np.arange(70), np.full(70, .25)]).astype(np.float32)
            rng = np.random.default_rng(2026123181)
            cells = dict(zip("bu", np.split(refs, 2)))
            sample = {k: np.sort(rng.choice(np.unique(v), 48, replace=False)) for k, v in cells.items()}
            digest = lambda a: c.hi._digest(a.tobytes())
            plan = dict(seed=2026123181, blocks=2, unique=70, samples={
                k: digest(v.astype("<i4")) for k, v in sample.items()})
            files = {}
            def write(name, ids):
                key = c.hi._digest(json.dumps([plan, name], sort_keys=True).encode())
                path = root/(name+".npz")
                np.savez(path, ids=ids, key=key, value=y[ids], sig=digest(y[ids]))
                files[path.name] = c.hi._sha(path)
            write("part0000", np.arange(1, 70, 2))
            write("part0001", np.arange(0, 70, 2))
            for k in cells:
                write("native_"+k, sample[k])
            report = dict(first=0, stop=2, plan=plan, signal=digest(y), files=files, cells={
                k: dict(parity=dict(pearson=1.), signal=digest(y[v])) for k, v in cells.items()})
            (root/"plan.json").write_text(json.dumps(plan))
            (root/"complete.json").write_text(json.dumps(report))
            out = c._signals(root, report, refs, ("b", "u"))
            for k in cells:
                self.assertTrue(np.array_equal(out[k], cells[k]))
            with self.assertRaises(AssertionError):
                c._signals(root, report, refs[::-1], ("b", "u"))
            with (root/"part0000.npz").open("ab") as f:
                f.write(b"tamper")
            with self.assertRaises(AssertionError):
                c._signals(root, report, refs, ("b", "u"))
            with self.assertRaises(PermissionError):
                c._json(root/"complete.json", "0"*64)

    def test_aggregates(self):
        rng = np.random.default_rng(321)
        y = rng.integers(0, 9, (7, 6))/8.
        ids = {k: rng.integers(0, 6, (7, 3, 2)) for k in c.ARMS}
        rows = c._statistics(y, ids)
        self.assertEqual(len(rows), 448)
        for i in range(len(y)):
            for a, b in c.PAIRS:
                diffs, swaps = [], []
                for j, tag in enumerate(c.hi.DIRECT):
                    s, t = ids[a][i, j]
                    u, v = ids[b][i, j]
                    change = (y[i, t]-y[i, s]) - (y[i, v]-y[i, u])
                    self.assertEqual(rows[f"{tag}/{a}{b}/D"][i], change)
                    self.assertEqual(rows[f"{tag}/{a}/D/up"][i], y[i, t] > y[i, s])
                    self.assertEqual(rows[f"{tag}/{a}{b}/S/down"][i], y[i, s] < y[i, u])
                    diffs.append(change)
                    swaps.append(t != v)
                self.assertEqual(rows[f"direct/{a}{b}/D"][i], np.mean(diffs))
                self.assertEqual(rows[f"direct/{a}{b}/A/system"][i], np.mean(swaps))

        groups = np.array([41, 41, 26, 35, 35, 35, 16])
        donors = np.array([8, 8, 8, 5, 5, 5, 9])
        fit = np.array([True, False, True, True, True, False, True])
        draws = 80
        expected = {}
        # Independent dense bootstrap using per-item weights.
        for key, mask in (("all", np.ones(len(y), bool)), ("fit", fit)):
            for suffix, dep in (("", groups), ("_linked", donors)):
                weights = np.array([1/sum(groups[mask] == g) for g in groups[mask]])
                names = sorted(set(dep[mask]))
                stream = np.random.default_rng(c.SEED).exponential(size=(draws, len(names)))
                w = np.vstack((weights, weights*stream[:, [names.index(z) for z in dep[mask]]]))
                w /= w.sum(1)[:, None]
                estimates = {}
                for name, x in rows.items():
                    if suffix and "/ew/" not in name:
                        continue
                    value = 100*(w@x[mask])
                    lo, hi = sorted(value[1:])[1], sorted(value[1:])[-2]
                    estimates[name] = dict(point=float(value[0]), lower=float(lo), upper=float(hi))
                expected[key+suffix] = dict(n=int(mask.sum()), groups=len(set(groups[mask])),
                                            independent=len(names), estimates=estimates)
        old = {f"c{k}/{t}/{v}": expected["all"]["estimates"][f"{t}/{k}/{v}"]
               for t in (*c.hi.DIRECT, "direct") for k in "qew" for v in "SAD"}
        ew = expected["all_linked"]["estimates"]["direct/ew/D"]
        original = dict(all=old, subsets=dict(linked=dict(estimates={"lm_D_E-W": ew})))
        report = c._verify(rows, groups, donors, fit, expected, original, draws)
        self.assertEqual(report["checked_intervals"], 984)
        self.assertLess(report["max_abs_error_pp"], 1.e-10)
        bad = copy.deepcopy(expected)
        bad["fit"]["estimates"]["direct/eb/D"]["lower"] += .01
        with self.assertRaises(AssertionError):
            c._verify(rows, groups, donors, fit, bad, original, draws)
        solo = c._subset(rows, groups == 41, groups, draws=draws)
        self.assertIsNone(solo["estimates"])


if __name__ == "__main__":
    unittest.main()
