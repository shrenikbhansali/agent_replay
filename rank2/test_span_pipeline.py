"""Synthetic Q/E/B scoring with fake prompts, tokenizer, models and enrollment."""
from __future__ import annotations

from contextlib import ExitStack, nullcontext, redirect_stdout
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from rank2 import span_encode as e, span_score as s


class Tokenizer:
    def __init__(self, tag):
        self.tag = tag
        self.messages = []

    def apply_chat_template(self, turns, tokenize, add_generation_prompt, **special):
        assert len(turns) == 1 and turns[0]["role"] == "user" and add_generation_prompt
        assert special == ({"enable_thinking": False} if self.tag == "q314" else {})
        text = turns[0]["content"]
        assert e.original.GOAL in text
        self.messages.append(text)
        return list(map(ord, text)) if tokenize else text

    def __call__(self, batch, **kwargs):
        assert not kwargs["add_special_tokens"] and not kwargs["truncation"]
        return dict(input_ids=[list(map(ord, text)) for text in batch])


class Pipeline(unittest.TestCase):
    def setUp(self):
        self.stack = stack = ExitStack()
        self.addCleanup(stack.close)
        self.addCleanup(os.umask, os.umask(0o077))
        stack.enter_context(redirect_stdout(StringIO()))
        self.root = root = Path(stack.enter_context(TemporaryDirectory()))
        self.source, self.dest = root/"11", root/"12"
        self.source.mkdir()
        self.dest.mkdir(mode=0o700)
        scripts = root/"rank2"
        scripts.mkdir()
        def script(name):
            path = scripts/(name+".py")
            path.write_text("synthetic "+name)
            return path
        for name in ("encode", "rbench_encode", "acquire"):
            script(name)
        self.manifest = root/"span_enroll.json"
        self.n = 7
        self.enrolled = dict(job="11", rows=self.n, suites={})
        for slug in e.SUITES:
            path = self.source/(slug+".jsonl")
            with path.open("w") as f:
                for i in range(self.n):
                    mode = "e" if i == 0 and slug == "b" else slug
                    prompt = f"question {i} / {mode}"
                    answers = ["", "twin", "twin", "L"*8500]+[f"choice {x}" for x in range(6)]
                    f.write(json.dumps([prompt, answers])+"\n")
            self.enrolled["suites"][slug] = dict(sha=e.sha(path), rows=self.n, slots=10*self.n,
                                                  suite=slug, systems=e.SYSTEMS)
        self.manifest.write_text(json.dumps(self.enrolled))
        stage = SimpleNamespace(__file__=str(script("span_enroll")), MANIFEST=self.manifest,
                                pins=lambda: {}, private=lambda: Path(os.environ["RANK_PRIVATE"]),
                                enrollment=lambda: (self.enrolled, {}))
        plan = root/"direct.md"
        plan.write_text("synthetic plan")
        stack.enter_context(patch.multiple(e, BASE=root, HOME=root/"tokens", ROOT=root, DIR=root,
                                           _stage=lambda: stage, __file__=str(script("span_encode"))))
        stack.enter_context(patch.object(e.span_stage, "__file__", str(script("span_stage"))))
        stack.enter_context(patch.multiple(e.lm, PLAN=plan, __file__=str(script("direct_encode")),
                                           manifest=lambda tag: root/f"direct_{tag}.json",
                                           verify=lambda *a: root))
        stack.enter_context(patch.multiple(e.original, __file__=str(script("helm_encode")),
                                           pins=lambda tag: {}))
        stack.enter_context(patch.object(e.original, "target", lambda tag: root/f"original_{tag}.json"))
        stack.enter_context(patch.multiple(s, OUT=root/"scores", BLOCK=1))
        stack.enter_context(patch.dict(os.environ, SLURM_JOB_ID="12", RANK_PRIVATE=str(self.dest)))
        self.cfg = dict(vocab_size=1000, max_position_embeddings=e.CAP)
        (root/"config.json").write_text(json.dumps(self.cfg))
        self.conf = dict(labels=[[89], [78]], pad=0)
        self.model = SimpleNamespace(config=SimpleNamespace(**self.cfg))
        fake = SimpleNamespace(__version__="test")
        torch = SimpleNamespace(manual_seed=lambda x: self.assertEqual(x, 2026123212),
                                __version__="test", inference_mode=nullcontext,
                                cuda=SimpleNamespace(max_memory_allocated=lambda: 0))
        stack.enter_context(patch.dict(sys.modules, torch=torch, transformers=fake, tokenizers=fake))
        stack.enter_context(patch.multiple(s.d, model_for=lambda *a: self.model,
                                           score=self.score, manifest=e.lm.manifest))
        self.native, self.batch = [], []

    def score(self, model, x, conf, ids, native):
        assert model is self.model and conf == self.conf
        if native:
            assert len(ids) == 1
        (self.native if native else self.batch).extend(ids)
        return np.column_stack((ids, np.full(len(ids), .75))).astype(np.float32)

    def prepare(self, tag):
        self.batch.clear()
        self.native.clear()
        model = dict(tag=tag, tokenizer=self.conf, model={"repo": e.lm.MODELS[tag][0]},
                     code=e.sha(Path(e.lm.__file__)), plan=e.sha(e.lm.PLAN))
        e.lm.manifest(tag).write_text(json.dumps(model))
        # Deliberately different row count from the prior NQ study.
        ref = dict(tag=tag, rows=1000, tokenizer=self.conf, pins={})
        e.original.target(tag).write_text(json.dumps(ref))
        tok = Tokenizer(tag)
        with patch.object(e.lm, "tokenizer", return_value=(tok, self.conf)):
            e.main(tag)
        self.assertEqual(tok.messages[0], e.lm.message("question 0 / q", "", e.original.GOAL))
        (self.dest/e.target(tag).name).rename(e.target(tag))
        x, z = e.read(tag)
        self.assertEqual(z["rows"], self.n)
        self.assertEqual(z["token"]["unique"], (3*self.n-1)*9)
        self.assertEqual(z["overlap"]["pairs"]["eb"]["equal_positions"], 10)
        self.assertEqual(z["cells"]["e"]["clipped"], self.n)
        self.assertTrue(np.array_equal(x["ref"][:, 1], x["ref"][:, 2]))
        self.assertEqual(x["ref"].shape, (3*self.n, 10))
        return x, z

    def test_restart_slices_and_native_checks(self):
        for tag in e.TAGS:
            with self.subTest(tag=tag):
                x, z = self.prepare(tag)
                with redirect_stdout(StringIO()) as text:
                    s.main(tag, "plan")
                plan = json.loads(text.getvalue())
                self.assertEqual(plan["seed"], 2026123212)
                self.assertEqual(plan["encoded"], e.sha(e.target(tag)))
                self.assertGreater(plan["blocks"], 1)
                with patch.dict(os.environ, SLURM_JOB_ID="13"):
                    del os.environ["RANK_PRIVATE"]
                    s.main(tag, "0", "1")
                    count = len(self.batch)
                    s.main(tag, "0", "1")
                    self.assertEqual(len(self.batch), count)
                    self.assertEqual(len(self.native), 144)
                with self.assertRaises(AssertionError):
                    s.main(tag, "verify")
                self.assertFalse((self.dest/s.report(tag).name).exists())
                with patch.dict(os.environ, SLURM_JOB_ID="14"):
                    del os.environ["RANK_PRIVATE"]
                    s.main(tag, "1")
                self.assertIsNone(s.process(tag, first=0, stop=1))
                self.assertEqual(sorted(self.batch), list(range(plan["unique"])))
                s.main(tag, "verify")
                (self.dest/s.report(tag).name).rename(s.report(tag))
                banks = s.verified(tag)
                self.assertEqual(list(banks), ["q", "e", "b"])
                rec = json.loads(s.report(tag).read_bytes())
                self.assertEqual(rec["plan"], plan)
                self.assertEqual(rec["jobs"], ["13", "14"])
                for i, (key, idx) in enumerate(e.rows(x, self.n).items()):
                    sample = self.native[48*i:48*(i+1)]
                    self.assertEqual(len(set(sample)), 48)
                    self.assertTrue(set(sample) <= set(x["ref"][idx].ravel()))
                    self.assertEqual(rec["cells"][key]["parity"]["pairs"], 1128)
                    self.assertEqual(rec["cells"][key]["mean_mass"], .75)
                    self.assertEqual(banks[key][0].dtype, np.float64)
                    self.assertTrue(np.array_equal(banks[key][0], x["ref"][idx]))
                    self.assertTrue(np.array_equal(banks[key][1], x["raw"][idx]))
                self.assertEqual(len(self.native), 144)

    def test_pin_and_shard_drift(self):
        tag = "ms24"
        _, z = self.prepare(tag)
        s.main(tag)
        with patch.object(s, "_code", return_value={"code": "changed"}):
            with self.assertRaises(AssertionError):
                s.process(tag)
        file = s.OUT/tag/"native_e.npz"
        with np.load(file, allow_pickle=False) as f:
            arrays = dict(f)
        arrays["value"][:, 0] *= -1
        arrays["sig"] = e.sig(arrays["value"])
        np.savez(file, **arrays)
        with self.assertRaises(AssertionError):
            s.process(tag)
        ref = e.original.target(tag)
        ref.write_bytes(ref.read_bytes()+b"\n")
        with self.assertRaises(AssertionError):
            e.read(tag)

    def test_alignment_before_encoding(self):
        p = self.source/"b.jsonl"
        content = p.read_bytes()
        for updated in (content.replace(b"twin", b"changed", 1), content.replace(b'"twin", ', b'', 1),
                        content.replace(b'"twin"', b'null', 1), content[:-1]):
            p.write_bytes(updated)
            with self.assertRaises(AssertionError):
                e.merge(self.enrolled, BytesIO())
            self.enrolled["suites"]["b"]["sha"] = e.sha(p)
            with self.assertRaises(AssertionError):
                e.merge(self.enrolled, BytesIO())


if __name__ == "__main__":
    unittest.main()
