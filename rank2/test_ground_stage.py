"""RAGTruth stage tests. Synthetic byte streams only, network always mocked."""
from contextlib import ExitStack
import copy
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from rank2 import ground_stage as stage


SECRET = "NEVER-EXPOSE-THIS"
OTHER = "OTHER-TASK-TEXT"


def synthetic():
    sources, responses = [], []
    for sid, pack in (
        ("10", "passage 1. First\npassage 2. Second\npassage 3. Last"),
        ("2", ["First", "L'été \u2028 ☀", "Third"]),
    ):
        question = f"Question {sid}?"
        evidence = pack if isinstance(pack, str) else "\n".join(pack)
        sources.append(dict(source_id=sid, source="MS MARCO", task_type="QA",
                            prompt=f"Query {question}\n{evidence}\n{stage.ABSTENTION}",
                            source_info=dict(passages=pack, question=question, extra=SECRET)))
        for i, m in enumerate(stage.MODELS):
            responses.append(dict(source_id=sid, id=f"{sid}-{i}", split="test" if sid == "2" else "train",
                                  model=m.upper(), temperature=.2, quality=SECRET,
                                  labels=[dict(start=59001, end=59002, meta=SECRET,
                                               text='"}], "response":"decoy"\\\n')],
                                  fabricated_grade=-0.938,
                                  response=(" \t " if i == 2 else 'Reply "a"\\\n' if i == 1 else "x")))
    for task in ("Summary", "Data2txt"):
        sources.append(dict(task_type=task, source_id=task, prompt=OTHER, source_info=[OTHER]))
        responses.append(dict(source_id=task, response=OTHER))
    return sources, list(reversed(responses))


def archive(sources, responses):
    def dump(rows):
        return b"".join((json.dumps(x, ensure_ascii=False) + "\r\n").encode() for x in rows)
    return {"source_info.jsonl": dump(sources), "response.jsonl": dump(responses)}


def pins(files):
    def spec(data):
        head = b"blob " + str(len(data)).encode() + b"\x00"
        return len(data), hashlib.sha1(head + data, usedforsecurity=False).hexdigest()
    return {name: spec(body) for name, body in files.items()}


class Stage(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.directory = root / "123"
        self.directory.mkdir(mode=0o700)
        self.manifest = root / "ground_stage.json"
        self.projection = self.directory / stage.PROJECTION
        self.report = self.directory / self.manifest.name
        self.sources, self.responses = synthetic()
        self.files = archive(self.sources, self.responses)
        self.pins = pins(self.files)
        stack.enter_context(patch.multiple(stage, BASE=root, MANIFEST=self.manifest, N_QA=2,
                                           N_TEST=1, PINS=self.pins))
        stack.enter_context(patch.dict(os.environ, SLURM_JOB_ID="123",
                                       RANK_PRIVATE=str(self.directory)))
        stack.enter_context(patch.object(stage.urllib.request, "urlopen",
                                         side_effect=AssertionError("network disabled")))
        self.fetch = stack.enter_context(patch.object(stage, "_fetch", side_effect=self.files.__getitem__))

    def promote(self):
        self.manifest.write_bytes(self.report.read_bytes())

    def reject(self, fn):
        with self.assertRaises(stage.StageError) as err:
            fn()
        self.assertNotIn(SECRET, str(err.exception))
        self.assertNotIn(OTHER, str(err.exception))
        self.assertIsNone(err.exception.__context__)

    def test_masked_projection_and_promotion(self):
        # Monitor JSON decoding itself, in addition to checking persisted files.
        loads = json.loads
        decoded = []

        def monitor(value, **kwargs):
            decoded.append(value)
            return loads(value, **kwargs)

        with patch.object(stage.json, "loads", side_effect=monitor):
            report = stage.stage()
        for marker in (SECRET, OTHER, "59001", "-0.938", "decoy"):
            self.assertNotIn(marker, repr(decoded))
        self.assertEqual(set(self.directory.iterdir()), {self.report, self.projection})
        for path in self.directory.iterdir():
            self.assertFalse(path.stat().st_mode & 0o077)
            for marker in (SECRET, OTHER, "labels", "quality", "fabricated_grade", "59001", "decoy"):
                self.assertNotIn(marker, path.read_text())
        self.assertNotIn("Question 10?", self.report.read_text())
        self.assertNotIn("Reply", self.report.read_text())
        self.assertNotIn(stage.ABSTENTION, self.projection.read_text())
        self.assertEqual(report, json.loads(self.report.read_bytes()))
        self.assertEqual(report["projection"]["sha256"], hashlib.sha256(self.projection.read_bytes()).hexdigest())
        self.assertEqual(report["stats"]["slots"], 12)
        self.assertEqual(report["stats"]["blanks"], 2)
        self.assertEqual(report["stats"]["distinct_answers_per_row"], {"3": 2})
        self.assertEqual(report["stats"]["maximum_passage_occurrences"], 2)
        self.assertEqual(report["inputs"]["layout"], {"named": 1, "array": 1})
        self.assertEqual(report["inputs"]["prompt_counts"]["abstention_instruction"], 2)
        self.assertEqual(report["inputs"]["distinct_normalized_templates"], 1)
        self.reject(stage.read)
        self.promote()
        rows = stage.read()
        self.assertEqual(self.fetch.call_count, 2)
        self.assertEqual([x["source_id"] for x in rows], ["2", "10"])
        self.assertEqual(rows[0]["passages"][1], "L'été \u2028 ☀")
        self.assertEqual(rows[1]["passages"], ["First", "Second", "Last"])
        self.assertEqual(rows[1]["passage"], self.sources[0]["source_info"]["passages"])
        self.assertEqual(rows[0]["answers"][1:3], ['Reply "a"\\\n', " \t "])
        self.assertEqual(rows[0]["response_ids"], [f"2-{i}" for i in range(6)])
        self.assertEqual(set(rows[0]), stage._COLUMNS)
        self.reject(stage.stage)

    def test_annotation_invariance(self):
        cells, _ = stage._sources(self.files["source_info.jsonl"])
        before = stage._responses(self.files["response.jsonl"], cells)
        for r in self.responses:
            r["labels"] = [{"start": 0, "meta": "unrelated"}]
            r["quality"] = "another value"
            r["fabricated_grade"] = 1
        after = stage._responses(archive([], self.responses)["response.jsonl"], cells)
        self.assertEqual(before, after)

    def test_malformed_and_changed_archives(self):
        pristine = dict(self.files)
        for name in pristine:
            for bad in (pristine[name][1:], b"X" + pristine[name][1:]):
                self.files[name] = bad
                self.reject(stage.stage)
                self.assertFalse(list(self.directory.iterdir()))
            self.files[name] = pristine[name]
        for bad in (b'{"task_type":"QA","task_type":"QA"}', b'{"task_type":',
                    b'{"task_type":"QA"}' + SECRET.encode(), b'\x80',
                    b'{"hidden":["bad",]}', b'{"hidden":"\\x"}'):
            self.files["source_info.jsonl"] = bad
            self.pins.update(pins(self.files))
            self.reject(stage.stage)
            self.assertFalse(list(self.directory.iterdir()))

    def test_roster_split_and_schema(self):
        for field, value in (("model", SECRET), ("model", stage.MODELS[0]),
                             ("response", "[redacted]"), ("response", None),
                             ("id", "2-1"), ("temperature", -1),
                             ("split", "train"), ("source_id", "10")):
            changed = copy.deepcopy(self.responses)
            # First QA record after reversal is generator 5 on source 2.
            changed[2][field] = value
            self.files.update(archive(self.sources, changed))
            self.pins.update(pins(self.files))
            self.reject(stage.stage)
            self.assertFalse(list(self.directory.iterdir()))
        for sources, responses in ((self.sources, self.responses[:-1]),
                                   (self.sources + self.sources[:1], self.responses),
                                   (self.sources, self.responses + self.responses[-1:])):
            self.files.update(archive(sources, responses))
            self.pins.update(pins(self.files))
            self.reject(stage.stage)

    def test_passage_shapes(self):
        for packed in ("[1] X\n[2] Y\n[3] Z", "1. X\n2. Y\n3. Z",
                       "X\n\nY\n\nZ", "X\nY\nZ", "Passage 0: X Passage 1: Y Passage 2: Z"):
            raw, parts, _ = stage._pack(packed)
            self.assertEqual(raw, packed)
            self.assertEqual(parts, ["X", "Y", "Z"])
        for bad in (["x", "y"], ["x", "y", ""], {}, ["x", 0, "z"],
                    "Passage 1: X\nPassage 1: Y\nPassage 3: Z", "X\nY", "X\nY\nZ\nZ"):
            self.reject(lambda: stage._pack(bad))

    def test_recheck_projection_and_manifest(self):
        report = stage.stage()
        self.promote()
        for key, bad in (("code", SECRET), ("revision", SECRET),
                         ("job", "../" + SECRET), ("systems", [])):
            self.manifest.write_text(json.dumps({**report, key: bad}))
            self.reject(stage.read)
        self.promote()
        self.projection.write_bytes(self.projection.read_bytes() + SECRET.encode())
        self.reject(stage.read)
        self.projection.unlink()
        self.projection.symlink_to(self.report)
        self.reject(stage.read)

    def test_security_before_any_fetch(self):
        with patch.dict(os.environ, RANK_PRIVATE=SECRET):
            self.reject(stage.stage)
        self.directory.chmod(0o755)
        self.reject(stage.stage)
        self.fetch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
