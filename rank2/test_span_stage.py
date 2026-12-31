"""Synthetic SQuAD-shaped records, a temporary cache and mocked public requests only."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from rank2 import span_metric as metric
from rank2 import span_stage as st


def synthetic_dev(placeholder="reference-placeholder"):
    def item(name):
        return dict(id="question-id-"+name, question="question-text-"+name,
                    answers=[dict(text=placeholder, answer_start=0)])
    return dict(version="1.1", data=[
        dict(title="First heading", paragraphs=[
            dict(context="The green house stands here.",
                 qas=[item("1"), item("2"), item("3")]),
            dict(context="A short second paragraph.", qas=[item("4")])]),
        dict(title="Second heading", paragraphs=[
            dict(context="Different private contents.", qas=[item("5")])])])


def synthetic_files():
    out = {st.DATASET: json.dumps(synthetic_dev()).encode()}
    for j, name in enumerate(st.MAPS):
        table = {"question-id-1": ("GREEN house!" if j == 0 else "green" if j == 1
                                   else "" if j == 2 else "   " if j == 3 else "the"),
                 "question-id-2": "green", "question-id-3": "stands",
                 "question-id-4": "second", "question-id-5": f"reader-text-{j}"}
        if j == 0:
            table.pop("question-id-2")
            table["outside-id"] = "extra text"
        if j == 1:
            table["question-id-3"] = None
        out[name] = json.dumps(table).encode()
    return out


def pins(data):
    def spec(name, body):
        header = b"blob %d\0" % len(body)
        return st.FILES[name][0], len(body), hashlib.sha1(header+body).hexdigest()
    return {name: spec(name, body) for name, body in data.items()}


class TestStage(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.manifest = root / "span_stage.json"
        self.raw = synthetic_files()
        self.requests = []
        def request(name):
            self.requests.append(name)
            return self.raw[name]
        patches = (patch.object(st, "BASE", root/"cache"),
                   patch.object(st, "MANIFEST", self.manifest),
                   patch.object(st, "EXPECTED_QUESTIONS", 5),
                   patch.object(st, "FILES", pins(self.raw)),
                   patch.object(st, "_request", side_effect=request),
                   patch.dict(os.environ, RANK_PRIVATE=str(root), SLURM_JOB_ID="synthetic"))
        for item in patches:
            item.start()
            self.addCleanup(item.stop)

    def fetch(self):
        for name in st.FILES:
            st._fetch(name)

    def test_masked_replay(self):
        self.fetch()
        with patch.object(metric, "score", side_effect=AssertionError("unexpected grading")):
            rows, report = st.masked()
            self.assertEqual([v.id for v in rows], ["question-id-1", "question-id-4", "question-id-5"])
            self.assertEqual([(v.article, v.paragraph) for v in rows], [(0, 0), (0, 1), (1, 0)])
            self.assertEqual(rows[0].answers[:4], ("GREEN house!", "green", "", "   "))
            self.assertEqual(rows[0].supported, (True, True) + (False,)*8)
            self.assertTrue(all(rows[1].supported))
            self.assertEqual(report["aligned"]["supported_slots"], 12)
            self.assertEqual(report["aligned"]["blank_slots"], 2)
            self.assertEqual(report["aligned"]["excluded"], 2)
            self.assertEqual(report["coverage"]["missing_slots"], 2)
            self.assertEqual(report["coverage"]["recorded_per_question"], {"9": 2, "10": 3})
            self.assertEqual(report["readers"][st.SYSTEMS[0]]["missing_ids"], 1)
            self.assertEqual(report["readers"][st.SYSTEMS[0]]["extra_ids"], 1)
            self.assertEqual(report["readers"][st.SYSTEMS[1]]["null_on_overlap"], 1)
            self.assertEqual(report["dataset"]["articles"], 2)
            self.assertEqual(report["dataset"]["paragraphs"], 3)
            self.assertEqual(report["dataset"]["questions"], 5)
            text = json.dumps(report)
            for hidden in ("heading", "question-id-", "question-text-", "reader-text-",
                           "reference-placeholder", "outside-id", "green house", "private contents"):
                self.assertNotIn(hidden, text)
            self.assertNotIn("reference-placeholder", repr(rows))
            with self.assertRaises(FileNotFoundError):
                st.payload()
            st._save(report)
            self.assertEqual(st.verify(), (rows, report))
            self.assertEqual(st.payload(), self.raw[st.DATASET])
            self.assertEqual(st.payload(st.MAPS[0]), self.raw[st.MAPS[0]])
            self.fetch()
            self.assertEqual(self.requests, list(st.FILES))

    def test_raw_references_removed_and_structure_checked(self):
        a, b = synthetic_dev("unused-x"), synthetic_dev("different-y")
        self.assertEqual(st._development(json.dumps(a)), st._development(json.dumps(b)))
        for mutation in (lambda q: q.update(answers=[]), lambda q: q.update(id="question-id-2"),
                         lambda q: q.update(question="   "),
                         lambda q: q["answers"][0].update(answer_start="wrong-type")):
            d = deepcopy(a)
            mutation(d["data"][0]["paragraphs"][0]["qas"][0])
            with self.assertRaises(ValueError):
                st._development(json.dumps(d))
        with self.assertRaisesRegex(ValueError, "duplicate JSON"):
            st._development('{"version":"1.1","version":"1.1","data":[]}')

    def test_duplicate_and_nonstrings_rejected(self):
        for raw in ('{"a":"", "a":"b"}', '{"a":true}', '{"a":0}', '{"a":["b"]}', '[]'):
            with self.assertRaises(ValueError):
                st._prediction(raw)
        questions, _ = st._development(self.raw[st.DATASET])
        maps = [st._prediction(self.raw[name]) for name in st.MAPS]
        # Force equality on the common IDs while leaving the map files distinct.
        maps[2]["question-id-5"] = maps[3]["question-id-5"]
        maps[2]["question-id-1"] = maps[3]["question-id-1"]
        maps[2]["question-id-2"] = "unused"
        with self.assertRaisesRegex(ValueError, "not all distinct"):
            st._join(questions, maps, metric)

    def test_cache_integrity(self):
        self.fetch()
        _, report = st.masked()
        st._save(report)
        path = st.BASE/st.MAPS[-1]
        body = path.read_bytes()
        path.write_bytes(bytes([body[0] ^ 1])+body[1:])
        for callback in (lambda: st._fetch(st.MAPS[-1]), st.masked,
                         lambda: st.payload(st.MAPS[-1])):
            with self.assertRaisesRegex(ValueError, "Git blob"):
                callback()
        self.assertEqual(self.requests, list(st.FILES))
        path.unlink()
        path.symlink_to(st.BASE/st.MAPS[0])
        with self.assertRaisesRegex(ValueError, "symlink"):
            st._fetch(st.MAPS[-1])
        with self.assertRaises(ValueError):
            st._fetch("../other")

    def test_promotion_integrity(self):
        self.fetch()
        _, report = st.masked()
        st._save(report)
        doc = json.loads(self.manifest.read_bytes())
        doc["design"]["aligned"]["questions"] += 1
        self.manifest.write_text(json.dumps(doc))
        with self.assertRaisesRegex(ValueError, "checksum"):
            st.verify()
        doc["checksum"] = st._hash(doc["design"])
        self.manifest.write_text(json.dumps(doc))
        with self.assertRaisesRegex(ValueError, "enrollment mismatch"):
            st.verify()
        doc["design"]["files"][st.DATASET]["sha256"] = "0"*64
        doc["checksum"] = st._hash(doc["design"])
        self.manifest.write_text(json.dumps(doc))
        with self.assertRaisesRegex(ValueError, "raw object"):
            st.payload()

    def test_retry_and_pinned_paths(self):
        self.assertIn("%2B", st._url(st.MAPS[2]))
        self.assertIn("%20", st._url(st.MAPS[0]))
        self.assertEqual(len(set(st.SYSTEMS)), 10)
        name = st.MAPS[0]
        with patch.object(st, "_request", side_effect=[OSError(), b"short", self.raw[name]]):
            with patch.object(st.time, "sleep") as sleep:
                st._fetch(name)
                self.assertEqual(sleep.call_count, 2)
        with patch.object(st, "_request", return_value=b"bad"), patch.object(st.time, "sleep"):
            with self.assertRaises(RuntimeError):
                st._fetch(st.DATASET)
            self.assertFalse((st.BASE/st.DATASET).exists())


if __name__ == "__main__":
    unittest.main()
