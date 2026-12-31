"""Synthetic release and forecast tests for the screen reader. No archived inputs."""
from copy import deepcopy
from dataclasses import replace
import json
import unittest
from unittest.mock import patch, Mock, MagicMock

import numpy as np

from rank2 import screen_panel as sp
from rank2 import screen_enroll as se


LANG = "source~new"
EMPTY = "source~empty"
OLD = "source~core"
SYSTEMS = tuple("ABCDE")
JUDGES = ("alpha", "gamma")
COLS = ("pred_one", "pred_two")
SALT = "unit-test-salt"


def _slot(side):
    for i in range(100):
        key = se.hid(f"wmt26|source|news|doc-{i}")
        if se.side_of(key, SALT) == side:
            return f"doc-{i}", key
    raise AssertionError


def _raw(idx, direction, doc, src):
    key = "_###_".join(["official", *direction.split("~"), "news", doc, str(idx)])
    raw = dict(item_id=key, src=src, hyps=json.dumps(dict(A="a", B="b", C="c", D="d", E="")))
    # The first two rejected displays include deliberately non-numeric values.
    screens = [
        dict(annotator_id="r", task2_pred=dict(A="ignored", C=1, ref=5)),
        dict(annotator_id="r", task2_pred=dict(A=0, B=10, D="unused")),
        dict(annotator_id="r", task2_pred=dict(C=30, A=10, B=20)),
        dict(annotator_id="r2", task2_pred=dict(C=90, B=80, A=70)),
        dict(annotator_id=14, task2_pred=dict(E=100, B=50, C=0)),
    ]
    raw["ground_truth__record"] = json.dumps([dict(item_id=key, screens=screens)])
    for c, z in zip(COLS, (dict(E=5, A=-1, B=2, C=3, D=None),
                           dict(B=12, A=11, C=13, E=15, D="invalid"))):
        raw[c] = json.dumps([dict(item_id=key, task2_pred=z)])
    return raw


def _mutate(raw, name, field, value, screen=None):
    data = json.loads(raw[name])
    obj = data[0] if screen is None else data[0]["screens"][screen]
    obj[field] = value
    raw[name] = json.dumps(data)


class TestReader(unittest.TestCase):
    def setUp(self):
        left, key = _slot("select")
        right, _ = _slot("assess")
        raw = [_raw(0, LANG, left, "first"), _raw(1, LANG, right, "second"),
               _raw(2, OLD, left, "first"), _raw(3, LANG, "conflict", "quarantine"),
               _raw(4, EMPTY, right, "second")]
        masked = [se.mask_row(r, set(SYSTEMS), COLS) for r in raw]
        masked[2] = replace(masked[2], old_group=key)
        linked = list(se.link(masked, (OLD,), SALT))
        linked[3] = replace(linked[3], side="conflict")
        self.bank = se.Bank(tuple(linked), JUDGES, COLS,
                            {k: SYSTEMS for k in (OLD, LANG, EMPTY)}, (OLD,), SALT)
        self.keys = [r.id for r in linked]
        self.raw = dict(zip(self.keys, raw))
        for i in (2, 3):
            _mutate(raw[i], "ground_truth__record", "task2_pred",
                    dict(A="forbidden", B=10, C=10), 2)
        self.calls = []
        self.replayed = False

        def source(cols, allowed):
            self.assertEqual(cols, COLS)
            self.calls.append(allowed)
            self.assertFalse({self.keys[2], self.keys[3]} & allowed)
            if self.keys[1] in allowed:
                self.assertTrue(self.replayed)
                self.assertEqual(allowed, {self.keys[1], self.keys[4]})
            else:
                self.assertEqual(allowed, {self.keys[0]})
            for k in sorted(allowed, reverse=True):
                yield self.raw[k]

        def replay(pairs):
            self.assertIsNone(pairs[LANG][1].x)
            self.assertIsNone(pairs[LANG][1].y)
            self.replayed = True
            return self.selection(pairs)

        self.forecast = Mock()
        patches = [patch.object(sp, "_verified_bank", side_effect=lambda: self.bank),
                   patch.object(sp, "_phase_rows", side_effect=source),
                   patch.object(sp, "FORECAST", self.forecast),
                   patch.object(sp, "_replay", side_effect=replay)]
        self.real_pins = sp.pins
        self.real_rows = sp._phase_rows
        patches.append(patch.object(sp, "pins", return_value={"synthetic": "stable"}))
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def selection(self, pairs):
        return dict(policies={k: dict(utility=1, pdp=0) for k in pairs},
                    history={k: a.n for k, (a, b) in pairs.items()})

    def lock(self):
        pairs = sp.read()
        return dict(sp.seal(pairs, self.selection(pairs)), job="synthetic-job")

    def test_history_registration(self):
        with patch.object(sp, "PLAN_SHA", ""), patch.object(sp, "pins", self.real_pins):
            with self.assertRaisesRegex(ValueError, "registered screen protocol"):
                sp.read()
        with self.assertRaises(ValueError):
            sp.read("assess")
        self.assertEqual(self.calls, [])

    def test_history_and_masks(self):
        for idx in (1, 4):
            _mutate(self.raw[self.keys[idx]], COLS[0], "task2_pred",
                    dict(A=10, B=1, C="future", E=30))
            _mutate(self.raw[self.keys[idx]], "ground_truth__record", "task2_pred",
                    dict(A=10, B=3, C="future"), 2)
        pairs = sp.read()
        self.assertEqual(set(pairs), {LANG, EMPTY})
        a, b = pairs[LANG]
        self.assertEqual((a.source, a.target), ("source", "new"))
        self.assertEqual(a.ordinal.tolist(), [2, 3, 4])
        self.assertEqual(a.rater.tolist(), [se.hid("r"), se.hid("r2"), se.hid("14")])
        self.assertEqual(a.s.tolist(), [[0, 1, 2], [0, 1, 2], [1, 2, 4]])
        self.assertEqual(a.y.tolist(), [[.1, .2, .3], [.7, .8, .9], [.5, 0., 1.]])
        self.assertEqual(a.x.shape, (3, 3, 2))
        self.assertEqual(a.x[0].tolist(), [[-1, 11], [2, 12], [3, 13]])
        self.assertTrue(np.array_equal(a.x[0], a.x[1]))
        self.assertEqual(a.nonblank.tolist(), [True, True, False])
        self.assertFalse(a.clean.any())
        self.assertTrue(b.clean.all())
        self.assertEqual(b.group.tolist(), pairs[EMPTY][1].group.tolist())
        self.assertIsNone(b.x)
        self.assertIsNone(b.y)
        self.assertIsNone(b.desc()["labels"])
        self.assertIsNone(b.desc()["scores"])
        self.assertEqual(pairs[EMPTY][0].x.shape, (0, 3, 2))
        self.assertEqual(pairs[EMPTY][0].y.shape, (0, 3))
        self.assertFalse(a.y.flags.writeable)
        self.assertFalse(a.s.flags.writeable)
        self.assertEqual(self.calls, [{self.keys[0]}])
        self.assertEqual(a.subset(a.nonblank).ordinal.tolist(), [2, 3])
        self.assertEqual(a.subset([2, 0]).y[0].tolist(), [.5, 0., 1.])
        self.assertIsNone(b.subset(b.clean).x)
        self.assertEqual(b.subset(~b.clean).s.shape, (0, 3))

    def test_archive_projection_reads_item_keys_first(self):
        # A fake Arrow batch fails if any field of an unapproved row is read.
        raw = [self.raw[k] for k in self.keys]

        def batches(columns, **kwargs):
            def column(index):
                name = columns[index]
                def access(pos):
                    if pos:
                        raise AssertionError("access outside permitted history")
                    return Mock(as_py=lambda: raw[pos][name])
                values = MagicMock()
                values.__getitem__.side_effect = access
                if name == "item_id":
                    values.to_pylist.return_value = [r[name] for r in raw]
                return values
            yield Mock(schema=Mock(get_field_index=columns.index), column=column)

        fake = Mock(inspect=lambda: (Mock(iter_batches=batches), None, None))
        with patch.dict("sys.modules", {"rank2.w26_stage": fake}):
            only, = self.real_rows(COLS, {self.keys[0]})
        self.assertEqual(only, raw[0])

    def test_sealed_read(self):
        obj = self.lock()
        self.forecast.read_text.return_value = json.dumps(obj)
        pairs = sp.read(assess=True)
        self.assertTrue(self.replayed)
        self.assertEqual(len(self.calls), 3)
        self.assertEqual(pairs[LANG][1].x.shape, (3, 3, 2))
        self.assertEqual(pairs[EMPTY][1].y[2].tolist(), [.5, 0., 1.])
        self.assertEqual(pairs[LANG][0].desc(), obj["panels"][LANG]["history"])
        with self.assertRaisesRegex(ValueError, "unopened"):
            sp.seal(pairs, self.selection(pairs))

    def test_no_future_on_invalid_lock(self):
        lock = self.lock()
        scenarios = (
            lambda d: d.update(sealed=1),
            lambda d: d.update(job=None),
            lambda d: d.update(unknown=True),
            lambda d: d["pins"].update(synthetic="different"),
            lambda d: d["panels"][LANG]["history"].update(scores="changed"),
            lambda d: d["panels"][LANG]["future"].update(labels="unexpected"),
            lambda d: d["selection"]["policies"].pop(EMPTY),
            lambda d: d["selection"]["policies"][LANG].update(pdp=-1),
            lambda d: d["selection"]["policies"][LANG].update(utility=True),
            lambda d: d["selection"]["policies"][LANG].update(utility=0),
            lambda d: d["selection"]["history"].update(tamper=1),
        )
        for mutate in scenarios:
            d = deepcopy(lock)
            mutate(d)
            self.forecast.read_text.return_value = json.dumps(d)
            with self.assertRaises(ValueError):
                sp.read(assess=True)
        self.forecast.read_text.return_value = '{"sealed":true,"sealed":true}'
        with self.assertRaises(ValueError):
            sp.read(assess=True)
        self.assertTrue(all(keys == {self.keys[0]} for keys in self.calls))

    def test_numeric_range_and_exact_history_replay(self):
        key = self.keys[0]
        self.forecast.read_text.return_value = json.dumps(self.lock())
        for token in (101, -1, "not-a-number", "1e1000"):
            _mutate(self.raw[key], "ground_truth__record", "task2_pred",
                    dict(A=token, B=20, C=30), 2)
            with self.assertRaises(ValueError):
                sp.read()
        _mutate(self.raw[key], "ground_truth__record", "task2_pred",
                dict(A=50, B=20, C=30), 2)
        with self.assertRaisesRegex(ValueError, "exact replay"):
            sp.read(assess=True)
        _mutate(self.raw[key], COLS[0], "task2_pred", dict(A="1e1000", B=2, C=3, E=5))
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            sp.read()
        self.assertTrue(all(keys == {key} for keys in self.calls))

    def test_metadata_replay_and_split_guard(self):
        key = self.keys[0]
        _mutate(self.raw[key], "ground_truth__record", "annotator_id", "changed", 2)
        with self.assertRaisesRegex(ValueError, "screen mask"):
            sp.read()
        _mutate(self.raw[key], "ground_truth__record", "annotator_id", "r", 2)
        _mutate(self.raw[key], COLS[0], "task2_pred", dict(A=None, B=2, C=3, E=5))
        with self.assertRaisesRegex(ValueError, "screen mask"):
            sp.read()
        rows = list(self.bank.rows)
        rows[1] = replace(rows[1], source=rows[0].source)
        self.bank = replace(self.bank, rows=tuple(rows))
        with self.assertRaisesRegex(ValueError, "crossed splits"):
            sp.read()


if __name__ == "__main__":
    unittest.main()
