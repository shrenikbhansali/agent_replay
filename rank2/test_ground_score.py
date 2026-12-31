"""Synthetic-only enrollment, encoding, disjoint workers and CPU validation."""
from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from rank2 import ground_encode as e, ground_score as s


class ToyTokenizer:
    bos_token = bos_token_id = None

    def __init__(self, pad):
        self.pad_token_id = pad

    def __len__(self):
        return 130000

    def apply_chat_template(self, turns, tokenize, **kwargs):
        contents = "|".join(x["content"] for x in turns)
        if len(turns) == 1:
            assert e.GOAL in contents and kwargs["add_generation_prompt"]
        else:
            assert len(turns) == 2
        return list(map(ord, contents)) if tokenize else contents

    def __call__(self, text, **kwargs):
        if isinstance(text, str):
            return {"input_ids": list(map(ord, text))}
        return {"input_ids": [list(map(ord, v)) for v in text]}


def bank(root):
    root.mkdir()
    suites = {}
    for k in e.SUITES:
        rows = []
        for i in range(16):
            p = e.cohort.prompt(str(i), None if k == "q" else k * (9000 if i == 1 else 5))
            rows.append([p, ["", "a", "b", "c", "d", "c"]])
        path = root / f"{k}.jsonl"
        path.write_text("".join(json.dumps(r)+"\n" for r in rows))
        suites[k] = dict(rows=len(rows), slots=6*len(rows), systems=e.cohort.MODELS, sha=e.sha(path))
    return dict(job=root.name, suites=suites)


class GroundScoring(unittest.TestCase):
    def test_protocol(self):
        self.assertIn(e.GOAL, (e.ROOT/"prereg/rank2_ground_scoring.md").read_text())
        self.assertIn(e.cohort.stage.ABSTENTION, e.GOAL)
        self.assertEqual(e.TAGS, ["l1", "q17", "q4", "tulu", "ms24", "o332", "q314"])
        self.assertEqual(e.WIDTH, 6)

    def test_end_to_end(self):
        original = os.umask(0o077)
        self.addCleanup(os.umask, original)
        for tag in e.TAGS:
            with self.subTest(tag=tag), TemporaryDirectory() as tmp:
                self.exercise(tag, Path(tmp))

    def exercise(self, tag, root):
        z = bank(root / "101")
        private = root / "102"
        private.mkdir(mode=0o700)
        pad = e.TULU_PAD if tag == "tulu" else 0
        cfg = dict(vocab_size=130000, pad_token_id=None if tag == "tulu" else pad,
                   max_position_embeddings=8192)
        (root/"config.json").write_text(json.dumps(cfg))
        tok = ToyTokenizer(pad)
        conf = dict(pad=pad, labels=[[89], [78]])
        lock = root / "lock.json"
        lock.write_text(json.dumps(dict(tag=tag, tokenizer=conf,
                              model=dict(repo=e.lm.MODELS.get(tag, [None])[0]),
                              plan=e.sha(e.lm.PLAN), code=e.sha(Path(e.lm.__file__)))))
        fake = SimpleNamespace(__version__="toy", AutoTokenizer=SimpleNamespace(
            from_pretrained=lambda *a, **kw: tok))
        def model():
            return SimpleNamespace(config=SimpleNamespace(**cfg))
        calls = []
        def forward(t, m, x, c, ids, native):
            assert t == tag and m.config.pad_token_id == pad
            assert not native or len(ids) == 1
            calls.append(native)
            return np.column_stack([ids, np.full(len(ids), .75 if t in e.DIRECT else 0)]).astype("f4")
        with (patch.dict(sys.modules, transformers=fake, tokenizers=fake),
              patch.dict(os.environ, SLURM_JOB_ID="102", RANK_PRIVATE=str(private)),
              patch.multiple(e, BASE=root, HOME=root/"tokens", DIR=root,
                             pins=lambda t: {"tag": t}, verify=lambda *a: root),
              patch.object(e.cohort.stage, "BASE", root),
              patch.object(e.cohort, "enrollment", return_value=(z, {})),
              patch.multiple(e.lm, verify=lambda *a: root, tokenizer=lambda t: (tok, conf),
                             manifest=lambda t: lock),
              patch.multiple(s, OUT=root/"scores", BLOCK=1, forward=forward),
              redirect_stdout(StringIO())):
            e.main(tag)
            (private/e.target(tag).name).rename(e.target(tag))
            x, rec = e.read(tag)
            self.assertEqual(rec["cells"]["q"]["clipped"], 0)
            self.assertEqual(rec["cells"]["e"]["clipped"], 6)
            self.assertEqual(rec["cells"]["w"]["affected"], 1)
            self.assertTrue(np.array_equal(x["ref"][:, 3], x["ref"][:, 5]))
            with redirect_stdout(StringIO()) as output:
                s.main(tag, "plan")
            plan = json.loads(output.getvalue())
            self.assertGreater(plan["blocks"], 1)
            self.assertEqual(plan["encoded"], e.sha(e.target(tag)))
            if tag == "tulu":
                wrong = model()
                wrong.config.pad_token_id = 1
                with self.assertRaises(AssertionError):
                    s.process(tag, wrong)
            s.process(tag, model(), 1)
            self.assertFalse(any(calls))
            with self.assertRaises(AssertionError):
                s.main(tag, "verify")
            self.assertFalse((private/s.report(tag).name).exists())
            s.process(tag, model(), 0, 1)
            self.assertEqual(sum(calls), 144)
            ncall = len(calls)
            s.process(tag, model(), 0, 1)
            s.main(tag, "verify")
            scores, replay = s.process(tag)
            self.assertEqual(ncall, len(calls))
            self.assertEqual(replay, json.loads((private/s.report(tag).name).read_bytes()))
            self.assertEqual(plan, replay["plan"])
            self.assertEqual(len(replay["files"]), plan["blocks"] + 3)
            for k, idx in e.rows(x, 16).items():
                self.assertTrue(np.array_equal(scores[k][0], x["ref"][idx]))
                self.assertTrue(np.array_equal(scores[k][1], x["raw"][idx]))
                details = replay["cells"][k]
                self.assertEqual(details["same_input_pairs"], 16)
                self.assertEqual(details["other_tied_pairs"], 0)
                self.assertEqual(details["parity"]["pairs"], 1128)
                self.assertEqual("mean_mass" in details, tag in e.DIRECT)
            bad = s.OUT / tag / "native_w.npz"
            with np.load(bad, allow_pickle=False) as part:
                arrays = dict(part)
            arrays["value"][:, 0] *= -1
            arrays["sig"] = e.sig(arrays["value"])
            np.savez(bad, **arrays)
            with self.assertRaisesRegex(AssertionError, "native parity"):
                s.process(tag)
            bad.unlink()
            with self.assertRaisesRegex(AssertionError, "Missing"):
                s.process(tag)
            rec["systems"].reverse()
            e.target(tag).write_text(json.dumps(rec))
            with self.assertRaises(AssertionError):
                e.read(tag)


if __name__ == "__main__":
    unittest.main()
