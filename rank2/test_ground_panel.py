"""Synthetic panels only. No real bank, release, model or promoted report is read."""
from __future__ import annotations

from contextlib import ExitStack
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from rank2 import ground_panel as p


def label(flag=None):
    v = dict(start=0, end=2, text="ab", label_type="Conflict", meta="private marker")
    if flag is not None:
        v["implicit_true"] = flag
    return v


def response_list(row):
    for j, model in enumerate(p.MODELS):
        data = dict(id=row["response_ids"][j], source_id=row["source_id"], model=model,
                    split=row["split"], response=row["answers"][j],
                    quality=("incorrect_refusal" if j == 4 else "truncated" if j == 5 else "good"))
        if j < 3:
            data["labels"] = [label(True)] if j == 1 else []
        yield data


def jsonl(items):
    return b"".join(p.h._canonical(x)+b"\n" for x in items)


def fixture():
    ids = dict(indices=[1, 2, 3, 4, 6, 7, 8, 9],
               select=[True, False, True, False, False, False, True, True],
               official_test=[False, True, False, True, False, False, True, False],
               groups=list("abcdefgh"), wrong_groups=list("xyxyzztt"), near_prior=[False]*8)
    ids["distractor"] = [ids["indices"][i] for i in [2, 3, 0, 1, 5, 4, 7, 6]]
    rows = []
    for i in range(10):
        test = i in [2, 4, 8]
        rows.append(dict(source_id=str(i), question=f"Task {i}", passage=f"Bundle {i}",
                         passages=[f"text {i}-{j}" for j in range(3)],
                         answers=["   UNABLE to answer based on given passages !? ", "abc", "abc",
                                  "\n", "can't", "mid-"], split="test" if test else "train",
                         response_ids=[f"{i}-{j}" for j in range(6)]))
    for k, f in [("questions", "question"), ("passages", "passage")]:
        ids[k] = [p.e.nq.identifier(rows[i][f]) for i in ids["indices"]]
    ids["parts"] = [list(map(p.e.nq.identifier, rows[i]["passages"])) for i in ids["indices"]]
    return ids, rows


class Panel(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.ids, self.rows = ids, rows = fixture()
        z = dict(job="101", screen=dict(components=450, descriptive_only=False))
        home = root/z["job"]
        home.mkdir()
        for slug in p.SUITES:
            (home/f"{slug}.jsonl").write_bytes(jsonl(p.e.make_rows(slug, ids, rows)))
        self.payload = jsonl([item for r in reversed(rows) for item in response_list(r)])
        manifest = dict(raw={"response.jsonl": {"sha256": p.h._sha(self.payload)}},
                        generators={"literal_ids": p.MODELS})
        stage = root/"stage.json"
        stage.write_text(json.dumps(manifest))
        self.jobs = []
        def report(t):
            return root/f"{t}.json"
        record = dict(cells={k: dict(parity=dict(pearson=.99)) for k in p.SUITES})
        for t in p.TAGS:
            report(t).write_text(json.dumps(record))
        def process(tag):
            self.jobs.append(tag)
            banks = {}
            for k in p.SUITES:
                lengths = np.ones((8, 6), dtype=int)
                if k == "w" and tag == p.TAGS[-1]:
                    lengths[3, 0] = p.CAP + 1
                banks[k] = np.arange(48.).reshape(8, 6), lengths
            return banks, record
        stack.enter_context(patch.multiple(p, BASE=root, LOCK=root/"seal.json",
                                             pins=lambda: {"files": "test"}))
        stack.enter_context(patch.multiple(p.s, report=report, process=process))
        stack.enter_context(patch.object(p.e, "enrollment", return_value=(z, ids)))
        stack.enter_context(patch.multiple(p.h, read=lambda: rows, MANIFEST=stage,
                                             _verify=lambda name, data: {"sha256": p.h._sha(data)}))
        self.fetch = stack.enter_context(patch.object(p.h, "_fetch", return_value=self.payload))

    def seal(self, b, **kw):
        obj = dict(sealed=True, pins=p.pins(), assessment=b.signature())
        obj.update(kw)
        p.LOCK.write_text(json.dumps(obj))
        return p.sha(p.LOCK)

    def test_replay(self):
        a, b, provenance = p.history()
        self.assertEqual(self.jobs, p.TAGS)
        self.fetch.assert_called_once_with("response.jsonl")
        self.assertEqual(provenance, p.pins())
        self.assertIsNone(b.y)
        self.assertIsNone(b.signature()["grades"])
        self.assertEqual(set(b.indicators), {"blank", "abstention", "length"})
        self.assertEqual(b.index.tolist(), [1, 3, 4, 5])
        self.assertEqual(b.fits["w"].tolist(), [True, False, True, True])
        self.assertEqual(b.passage["w"][0], self.rows[4]["passage"])
        self.assertEqual(b.scores["e"]["q4"][0, 0], 6)
        self.assertEqual(a.y[0].tolist(), [1, 0, 1, 0, 0, 0])
        self.assertEqual(a.grades["ignore_implicit"][0].tolist(), [1, 1, 1, 0, 0, 0])
        self.assertEqual(a.grades["no_abstention"][0].tolist(), [0, 0, 1, 0, 0, 0])
        self.assertEqual(a.audit()["conflicting_pairs"], len(a.index))
        self.assertEqual(a.audit()["rows_refusal_conflict"], len(a.index))
        for key, want in (("history_train", [0, 2]), ("assessment_test", [1, 3])):
            part = p.official_subset(a, b, key)
            self.assertEqual(part.index.tolist(), want)
            self.assertAlmostEqual(sum(part.w), 1.)
        with self.assertRaises(AssertionError):
            p.official_subset(a, b, "official_test")
        p._open(b, False, self.seal(b))
        self.assertEqual(self.fetch.call_count, 2)
        for key, want in (("official_train", [0, 2, 4, 5]), ("official_test", [1, 3, 6]),
                          ("crossing_train", [7])):
            part = p.official_subset(a, b, key)
            self.assertEqual(part.index.tolist(), want)
            self.assertEqual(part.scores["q"]["l1"][:, 0].tolist(), [i*6 for i in want])
            self.assertEqual(part.y.shape, (len(want), 6))

    def test_only_requested_annotations(self):
        self.fetch.return_value = self.payload + b"\n"
        with self.assertRaisesRegex(p.h.StageError, "changed QA"):
            p.history()
        allowed = {str(i) for i, keep in zip(self.ids["indices"], self.ids["select"]) if keep}
        original = p.h._fields
        attempted = []
        def check(line, keys, names):
            if "source_id" in keys:
                sid, = original(line, keys, ("source_id",))
                if sid not in allowed:
                    attempted.append(names)
            return original(line, keys, names)
        self.fetch.return_value = self.payload
        with patch.object(p.h, "_fields", check):
            p.history()
        self.assertTrue(attempted and all(v == ("source_id",) for v in attempted))

    def test_lock_required(self):
        a, b = p.panel()
        for part, flag, digest in [(a, False, None), (b, True, None), (b, False, None),
                                   (b, False, "0"*64)]:
            with self.assertRaises(AssertionError):
                p._open(part, flag, digest)
        for kw in [dict(sealed=False), dict(pins={}), dict(assessment=a.signature())]:
            with self.assertRaises(AssertionError):
                p._open(b, False, self.seal(b, **kw))
        digest = self.seal(b)
        with self.assertRaises(AssertionError):
            p._open(b.subset([0, 1, 2, 3]), False, digest)
        with self.assertRaises(AssertionError):
            p._open(b, False, "0"*64)
        b.scores["q"]["l1"][0, 0] += 1
        with self.assertRaises(AssertionError):
            p._open(b, False, digest)
        self.fetch.assert_not_called()
        self.assertIsNone(b.grades)

    def test_bad_replay(self):
        p.s.report(p.TAGS[-1]).write_text("{}")
        with self.assertRaises(p.h.StageError):
            p.history()
        self.fetch.assert_not_called()

    def test_bad_codes_or_missing(self):
        row = self.rows[1]
        entries = list(response_list(row))
        def read(records):
            return p._fields(jsonl(records), [row], p.MODELS)
        for changes in [dict(quality="private marker"), dict(response="private marker"),
                        dict(labels=None), dict(labels=[{}]), dict(labels=[label("false")]),
                        dict(id="bad"), dict(split="test")]:
            with self.assertRaises(p.h.StageError) as ex:
                read([dict(entries[0], **changes)] + entries[1:])
            self.assertNotIn("private marker", str(ex.exception))
        for records in (entries[:-1], entries + [entries[1]]):
            with self.assertRaises(p.h.StageError):
                read(records)
        out = read([dict(entries[0], labels=[label(True), label()])] + entries[1:])
        self.assertFalse(out["implicit_only"][0, 0])
        self.assertTrue(out["has_implicit"][0, 0])
        self.assertTrue(out["incorrect_refusal"][0, 4])
        self.assertTrue(out["truncated"][0, 5])


if __name__ == "__main__":
    unittest.main()
