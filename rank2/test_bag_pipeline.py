"""Small synthetic B/U pipeline. No HELM records, tokenizers or models."""
from __future__ import annotations

from contextlib import ExitStack, redirect_stdout, nullcontext
from io import StringIO
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from rank2 import bag_stage as g


class BagPipeline(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.stack = stack
        self.addCleanup(stack.close)
        self.addCleanup(os.umask, os.umask(0o077))
        stack.enter_context(redirect_stdout(StringIO()))
        self.root = root = Path(stack.enter_context(TemporaryDirectory()))
        self.job = job = root/"101"
        job.mkdir(mode=0o700)
        (root/"100").mkdir()
        self.manifest = root/"bag_stage.json"
        n = 5
        qs = [f"Task {i}\n\nQuestion: demo" for i in range(n)]
        ps = [("twin "*2 if i == 0 else f"New\tYork city {i} one two three\n\nQuestion: four!")
              for i in range(n)]
        answers = [["", "New York", "City", "twin", "twin", "L"*8400]+[f"answer {j}" for j in range(25)]
                   for _ in range(n)]
        ids = dict(indices=list(range(n)), questions=list(map(g.h.identifier, qs)),
                   passages=list(map(g.h.identifier, ps)))
        z = dict(job="100", mapping="synthetic", suites={})
        for key in ("cq", "ce"):
            data = b"".join(g.h.canonical([g.e.prompt(q, p if key == "ce" else None), a])+b"\n"
                            for q, p, a in zip(qs, ps, answers))
            (root/"100"/(key+".jsonl")).write_bytes(data)
            z["suites"][key] = dict(suite=key, systems=g.MODELS, rows=n, slots=n*31,
                                     sha=g.h.digest(data))
        stack.enter_context(patch.multiple(g, BASE=root, ROWS=n, pins=lambda: {"fixture": "1"}))
        stack.enter_context(patch.object(g.e, "enrollment", return_value=(z, ids)))
        stack.enter_context(patch.dict(os.environ, SLURM_JOB_ID="101", RANK_PRIVATE=str(job)))
        self.record = g.stage()
        (job/self.manifest.name).rename(self.manifest)

    def test_stage(self):
        z, _ = g.enrollment(self.manifest, replay=True)
        self.assertEqual(self.record, z)
        bits = g.support(self.manifest)
        self.assertEqual(list(bits), ["e", "b", "u"])
        self.assertEqual(bits["e"].shape, (5, 31))
        self.assertTrue(np.array_equal(bits["e"], bits["b"]))
        self.assertEqual(z["disruption"]["b"]["lost"], 0)
        self.assertEqual(z["disruption"]["b"]["gained"], 0)
        self.assertGreater(z["disruption"]["b"]["changed"], 0)
        self.assertEqual(z["checks"]["u"]["lost"], int((bits["e"] & ~bits["u"]).sum()))
        f = self.job/"b.jsonl"
        raw = f.read_bytes()
        f.write_bytes(raw+b"\n")
        with self.assertRaises(AssertionError):
            g.enrollment(self.manifest)
        f.write_bytes(raw)
        z["checks"]["b"]["support"] = "bad"
        self.manifest.write_text(json.dumps(z))
        with self.assertRaises(AssertionError):
            g.enrollment(self.manifest)

    def test_pipeline(self):
        for tag in ["q314", "ms24", "o332"]:
            with self.subTest(tag=tag):
                self.run_case(tag)

    def run_case(self, tag):
        from rank2 import bag_encode as e, bag_score as s
        assert tag in e.TAGS and e.SEED == 2026123181
        root = self.root
        direct, original = root/"direct.json", root/"original.json"
        config = dict(labels=[[89], [78]], pad=0)
        original.write_text(json.dumps(dict(tag=tag, rows=g.ROWS, pins={}, tokenizer=config)))
        direct.write_text(json.dumps(dict(tag=tag, model=dict(repo=e.lm.MODELS[tag][0]),
                                          code=e.sha(Path(e.lm.__file__)), plan=e.sha(e.lm.PLAN),
                                          tokenizer=config)))
        cfg = dict(vocab_size=1000, max_position_embeddings=e.CAP)
        (root/"config.json").write_text(json.dumps(cfg))
        toy = SimpleNamespace(__version__="synthetic")
        fake_torch = SimpleNamespace(manual_seed=lambda seed: self.assertEqual(seed, 2026123181),
                                     __version__="fake", inference_mode=nullcontext,
                                     cuda=SimpleNamespace(max_memory_allocated=lambda: 0))
        model = SimpleNamespace(config=SimpleNamespace(**cfg))
        native, batch = [], []
        def score(m, x, conf, ids, single):
            assert m is model and conf == config
            if single:
                assert len(ids) == 1
            (native if single else batch).extend(ids)
            return np.column_stack([ids, np.full(len(ids), .75)]).astype(np.float32)
        original_read = g.enrollment
        def lock(t):
            return {"stage": g.h.sha(self.manifest), "tag": t}
        with (patch.dict(sys.modules, transformers=toy, tokenizers=toy, torch=fake_torch),
              patch.object(g, "enrollment", lambda: original_read(self.manifest)),
              patch.multiple(e, BASE=root, HOME=root/"tokens", DIR=root, pins=lock),
              patch.object(e.original, "target", lambda t: original),
              patch.object(e.original, "pins", lambda t: {}),
              patch.multiple(e.lm, manifest=lambda t: direct, tokenizer=lambda t: (Tokenizer(), config),
                             verify=lambda *a: root),
              patch.multiple(s, OUT=root/"scores", BLOCK=1),
              patch.multiple(s.d, model_for=lambda *a: model, score=score, manifest=lambda t: direct)):
            e.main(tag)
            (self.job/e.target(tag).name).rename(e.target(tag))
            x, rec = e.read(tag)
            self.assertGreaterEqual(rec["overlap"]["equal_positions"], 31)
            self.assertEqual(rec["cells"]["b"]["clipped"], g.ROWS)
            self.assertEqual(rec["cells"]["u"]["affected"], g.ROWS)
            with redirect_stdout(StringIO()) as output:
                s.main(tag, "plan")
            plan = json.loads(output.getvalue())
            self.assertEqual(plan["encoded"], e.sha(e.target(tag)))
            self.assertGreater(plan["blocks"], 1)
            self.assertEqual(plan["samples"].keys(), {"b", "u"})
            with patch.dict(os.environ, SLURM_JOB_ID="102"):
                del os.environ["RANK_PRIVATE"]
                s.main(tag, "0", "1")
                self.assertEqual(len(native), 96)
                self.assertTrue(all(len(set(sl)) == 48 for sl in [native[:48], native[48:]]))
                count = len(batch)
                s.main(tag, "0", "1")
                self.assertEqual(len(batch), count)
            with self.assertRaises(AssertionError):
                s.main(tag, "verify")
            self.assertFalse((self.job/s.report(tag).name).exists())
            with patch.dict(os.environ, SLURM_JOB_ID="103"):
                del os.environ["RANK_PRIVATE"]
                s.main(tag, "1")
            self.assertEqual(len(native), 96)
            self.assertEqual(sorted(batch), list(range(plan["unique"])))
            s.main(tag, "verify")
            banks, report = s.process(tag)
            self.assertEqual(report["jobs"], ["102", "103"])
            self.assertEqual(report["plan"], plan)
            self.assertEqual(report, json.loads((self.job/s.report(tag).name).read_bytes()))
            self.assertEqual(list(banks), ["b", "u"])
            for key, part in e.rows(x, g.ROWS).items():
                self.assertEqual(report["cells"][key]["parity"]["pairs"], 1128)
                self.assertAlmostEqual(report["cells"][key]["mean_mass"], .75)
                self.assertTrue(np.array_equal(banks[key][0], x["ref"][part]))
                self.assertTrue(np.array_equal(banks[key][1], x["raw"][part]))
            path = s.OUT/tag/"native_u.npz"
            with np.load(path, allow_pickle=False) as f:
                a = dict(f)
            a["value"][:, 0] *= -1
            a["sig"] = e.sig(a["value"])
            np.savez(path, **a)
            with self.assertRaisesRegex(AssertionError, "native parity"):
                s.process(tag)
            path.unlink()
            with self.assertRaisesRegex(AssertionError, "Missing"):
                s.process(tag)
            original.write_text(json.dumps(dict(tag=tag, rows=g.ROWS, pins={}, tokenizer={})))
            with self.assertRaises(AssertionError):
                e.read(tag)


class Tokenizer:
    def apply_chat_template(self, turns, tokenize, **kwargs):
        from rank2 import helm_encode as original
        assert len(turns) == 1 and kwargs["add_generation_prompt"]
        text = turns[0]["content"]
        assert original.GOAL in text
        return list(map(ord, text)) if tokenize else text

    def __call__(self, texts, **kwargs):
        return {"input_ids": [list(map(ord, t)) for t in texts]}


if __name__ == "__main__":
    unittest.main()
