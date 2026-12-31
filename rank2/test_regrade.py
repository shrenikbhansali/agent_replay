"""Synthetic tests only. No local panels or archived outputs are read."""
from contextlib import redirect_stdout
from fractions import Fraction
from importlib.util import find_spec
from io import StringIO
from itertools import permutations, product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from rank2 import regrade as audit


class Parser(unittest.TestCase):
    def test_exact_scalar(self):
        for text, want in [
            (r"\boxed{ -\frac{1}{2} }", Fraction(-1, 2)),
            (r"\[\dfrac{+3}{9}\]", Fraction(1, 3)),
            (r"**$\fbox{−.12}$**.", Fraction(-3, 25)),
            (r" \tfrac{-2}{8}", Fraction(-1, 4)),
            ("-.50", Fraction(-1, 2)), ("+4 / 6", Fraction(2, 3)),
            ("1.", 1), ("9007199254740993", 9007199254740993),
            ("0.0000000000000000001", Fraction(1, 10**19)),
        ]:
            self.assertEqual(audit.scalar(text), want, text)
        self.assertEqual(audit.scalar("12{,}345,678.125", comma=True), Fraction(98765425, 8))
        self.assertIsNone(audit.scalar("1,000"))

    def test_abstentions(self):
        invalid = ["", "1,20", "1,1,000", "2,000,00", "−+1", "1/0", r"\frac{0}{0}",
                   "2e10", "NaN", "π", "3+5", "$5", "10 days", "10%", "x=4", "x", "4 or 5",
                   "{1}", r"\frac12", r"\boxed{8", r"\boxed{8}}", r"\boxed{\boxed{4}}",
                   r"-\frac{-3}{4}", "1/-2", "1.2/1", "...", "1..", "(1,2)", "$$1$", "4"*257]
        for text in invalid:
            self.assertIsNone(audit.scalar(text, comma=True), text)
        for reference in (None, 12, [2]):
            self.assertIsNone(audit.scalar(reference))

    def test_declarations(self):
        for text, kind in [
            (r"The final answer is \(\boxed{5}\).", "phrase"),
            ("Work done.\n#### 5", "hash"),
            (r"Therefore, **$\boxed{5}$**.", "box"),
            ("5.0", "standalone"), (r"Answer: \frac{15}{3}", "phrase"),
            (r"Result: \[\boxed{5}\]", "box"),
        ]:
            self.assertEqual(audit.terminal(text), (5, kind), text)
        for text in [
            r"The answer is 4. The answer is 5.", r"\boxed{4}, \boxed{5}",
            r"\boxed{4}. Answer: 5", "#### 2 #### 5", r"Perhaps \boxed{5}",
            r"It is not \boxed{5}", r"3 + \boxed{5}", r"12\boxed{5}",
            r"Approximately \boxed{5}", r"2 × \boxed{5}", r"3 \boxed{5}",
            r"Result: $\boxed{5}", r"Answer: 5 + 3", r"Answer: 5 percent.",
            r"Answer: \boxed{5}\text{ dollars}", r"\boxed{5} and more", "The value was 5.",
            "\x60\x60\x60print(5)\x60\x60\x60\n#### 5", "#### 5\x00", "1" * 262145,
        ]:
            self.assertIsNone(audit.terminal(text)[0], text)

    def test_inert(self):
        with patch("builtins.eval", side_effect=AssertionError), \
                patch("builtins.exec", side_effect=AssertionError):
            for text in ["#### 2**4", r"\boxed{unused_function()}", "Answer: __import__('math')",
                         "#### 2 + 1", r"\boxed{\input{foo}}"]:
                self.assertEqual(audit.grade(text, Fraction(3))[0], audit.UNKNOWN)

    def test_ambiguous_mismatch(self):
        for response, gold, reason in [
            ("5", "5", "standalone"), ("5", "4", "standalone"),
            ("0.33", "1/3", "near_match"), ("1/3", "0.333", "near_match"),
            ("10001", "10000", "near_match"), ("0.25", "25", "percent_scale"),
            ("33.33", "1/3", "percent_scale"), ("5", "2+3", "unsupported_gold"),
        ]:
            flag = (int(response == gold) if reason == "standalone" else audit.UNKNOWN)
            self.assertEqual(audit.grade(response, audit.scalar(gold)), (flag, reason))

    def test_mask(self):
        alt, supported, reasons = audit.grades(
            [("2", ["2", "3", "no declaration"]), ("x", ["1", "2", "3"])], False)
        np.testing.assert_array_equal(alt, [[1, 0, -1], [-1, -1, -1]])
        np.testing.assert_array_equal(supported, [True, False])
        self.assertEqual(reasons, {"standalone": 2, "unsupported_terminal": 1, "unsupported_gold": 3})


class Estimands(unittest.TestCase):
    def test_marginal_ties(self):
        scores = np.array([[[1, 2], [2, 0], [2, 0], [0, 1]],
                           [[1, 0], [1, 1], [1, 2], [1, 2]]])
        n, t, j = scores.shape
        for k in range(1, t + 1):
            reference = np.zeros_like(scores, float)
            draws = list(permutations(range(t), k))
            for subset in draws:
                for q, m in product(range(n), range(j)):
                    win = max(subset, key=lambda a: scores[q, a, m])
                    reference[q, win, m] += 1 / len(draws)
            np.testing.assert_allclose(audit.weights(scores, k), reference)

    def test_collapse(self):
        same = np.array([[0, 0, 2], [0, 1, 1]])
        probability = np.array([[.1, .2, .7], [.6, .15, .25]])
        pooled = audit.collapse(probability, same)
        np.testing.assert_allclose(pooled, [[.3, 0, .7], [.6, .4, 0]])
        # Opposite slot contributions cancel for one shared unknown label.
        p = np.array([[.2, .1, .7], [.6, .25, .15]])
        diff = audit.collapse(p, same) - pooled
        e, count = audit.contrast(diff, np.ones_like(same), -np.ones_like(same))
        np.testing.assert_allclose(e, 0, atol=1e-14)
        self.assertEqual(count, 0)

    def test_sharp_bounds_and_tipping(self):
        d = np.array([[.75, -.75], [-.25, .25]])
        for labels in product((0, 1), repeat=4):
            y = np.asarray(labels, dtype=np.uint8).reshape(d.shape)
            for flags in product((-1, 0, 1), repeat=4):
                alt = np.asarray(flags, dtype=np.int8).reshape(d.shape)
                unknown = alt == -1
                hybrid = np.where(unknown, y, alt)
                effects, count = audit.contrast(d, y, alt)
                baseline = (d * hybrid).sum()
                possible = []
                for values in product((0, 1), repeat=unknown.sum()):
                    candidate = hybrid.copy()
                    candidate[unknown] = values
                    possible.append(((d * candidate).sum(), int((candidate != hybrid).sum())))
                erasures = [n for s, n in possible if s * baseline <= 0]
                self.assertEqual(count, min(erasures, default=None))
                self.assertEqual(effects.sum(0).tolist(),
                                 [(d * y).sum(), baseline, min(possible)[0], max(possible)[0]])

    def test_coverage_direction(self):
        p = np.array([[.4, .2, .1, .3]])
        y = np.array([[0, 1, 1, 1]], dtype=np.uint8)
        alt = np.array([[1, 0, 1, -1]], dtype=np.int8)
        rates = audit.rates(p, y, alt)
        for name, want in dict(coverage=.7, lower=.5, upper=.8, released=.6, hybrid=.8,
                               pass_to_fail=.2, fail_to_pass=.4, agreement_given_coverage=1/7).items():
            self.assertAlmostEqual(rates[name], want)
        empty = audit.rates(p, y, -np.ones_like(alt))
        self.assertIsNone(empty["agreement_given_coverage"])
        self.assertEqual(empty["lower"], 0)
        self.assertAlmostEqual(empty["upper"], 1)

    def test_alignment(self):
        panel = SimpleNamespace(y=np.array([[0, 0, 1]]), same=np.array([[0, 0, 2]]),
                                length=np.array([[2, 2, 1]]))
        audit.check_alignment(panel, panel.y, [["é", "é", "3"]])
        for labels, texts in [([[1, 0, 1]], [["é", "é", "3"]]),
                              (panel.y, [["é", "ë", "3"]]), (panel.y, [["e", "e", "3"]])]:
            with self.assertRaises(ValueError):
                audit.check_alignment(panel, labels, texts)


@unittest.skipUnless(find_spec("pyarrow"), "integration tests require pyarrow")
class SyntheticPipeline(unittest.TestCase):
    def exercise(self, root, task):
        import pyarrow as pa
        import pyarrow.parquet as pq
        from rank2 import acquire, cohort, panel

        gsm = task == "gsm"
        name, t, ids = ("quant", 32, ["b", "a"]) if gsm else ("ace", 64, [2, 1])
        base = root / ".bench/rank2"
        inputs = base / "inputs" / name
        evidence = root / "rank2/evidence"
        outputs = base / "artifacts"
        for p in (root / "prereg", evidence / "measurement", base / "cohort",
                  base / "panels", inputs, outputs):
            p.mkdir(parents=True, exist_ok=True)

        def write(p, data):
            p.write_text(json.dumps(data))
            return p

        lock = write(root / "prereg/rank2_forecasts.json", {})
        write(base / "cohort/split.json", {task: {"deployment": ids}})
        check = dict(fingerprint=cohort.hashed(task, "deployment", ids))
        write(evidence / "cohort.json", dict(panels={task: {"parts": {"deployment": check}}}))
        texts = [["2", "2", "#### 4", "x"] * (t // 4), ["3", "0"] * (t // 2)]
        y = [[0, 0, 1, 1] * (t // 4), [1, 0] * (t // 2)]
        keys = ["2", "3"]
        if gsm:
            items = inputs / "data/items.jsonl"
            items.parent.mkdir()
            items.write_text("".join(json.dumps(dict(id=ids[i], gold=keys[i],
                                   source="gsm8k-test", kind="numeric")) + "\n" for i in [1, 0]))
            path = inputs / "store/candidates/qwen2.5-1.5b__eval.parquet"
            path.parent.mkdir(parents=True)
            rows = [dict(question_id=ids[i], cand=a, text=texts[i][a], correct=y[i][a])
                    for i in [1, 0] for a in reversed(range(t))]
            rows.append(dict(question_id="unenrolled", cand=1, text="x", correct=0))
            pq.write_table(pa.Table.from_pylist(rows), path)
            files = [items, path]
        else:
            path = inputs / "college_math/data-00000-of-00001.arrow"
            path.parent.mkdir()
            rows = [dict(idx=ids[i], gt=keys[i], code=texts[i], score=y[i]) for i in [1, 0]]
            rows.append(dict(idx=42, gt="x", code=[], score=[]))
            tab = pa.Table.from_pylist(rows)
            with pa.ipc.new_stream(str(path), tab.schema) as writer:
                writer.write_table(tab, max_chunksize=1)
            files = [path]
        write(evidence / f"{name}_inputs.json",
              dict(files=[dict(file=str(p.relative_to(inputs)), sha256=acquire.sha(p)) for p in files]))
        s = np.random.default_rng(4302).integers(0, 4, size=(2, t, 2))
        raw = panel.build(y, s, texts, ["a", "b"], [task] * 2)
        stem = task + "_deployment"
        np.savez(base / "panels" / (stem + ".npz"), **raw.as_dict())
        for p in (base / "panels", evidence / "measurement"):
            write(p / (stem + ".json"), raw.report())
        cached = raw.cached()
        mu = audit.utility(cached.y, cached.s, 8).mean(0)
        a, b = audit.METHODS
        methods = {a: dict(freq=[1, 0], utility=mu[0]), b: dict(freq=[0, 1], utility=mu[1])}
        info = dict(methods=methods, contrasts={a + "-" + b: dict(gain=mu[0] - mu[1])})
        main = write(root / "main.json", dict(task=task, k=8, plan=acquire.sha(lock), kind="main",
                     models=raw.models, deployment=cached.report(), estimates={"192": info}))

        with patch.object(acquire, "ROOT", root), patch.object(acquire, "PRIVATE", inputs.parent), \
                patch.object(cohort, "ROOT", root), patch.object(panel, "BASE", base):
            with redirect_stdout(StringIO()):
                audit.run(task, "deployment", main, outputs)
            private = outputs / (stem + "_regrade.npz")
            public = json.loads((outputs / (stem + "_regrade.json")).read_text())
            self.assertEqual(public["private_sha256"], acquire.sha(private))
            self.assertEqual(public["covered_slots"], 2*t - t//4)
            self.assertEqual(public["primary"]["unknown_distinct_texts"], 1)
            gain = public["primary"]["estimate"]
            self.assertAlmostEqual(gain["hybrid"]["value"] - gain["released"]["value"],
                                   gain["shift"]["value"])
            with np.load(private, allow_pickle=False) as rec:
                want = np.array([[1, 1, 0, -1] * (t // 4), [1, 0] * (t // 2)])
                np.testing.assert_array_equal(rec["alternate"], want)
                np.testing.assert_array_equal(rec["observed"], want >= 0)
                np.testing.assert_array_equal(rec["hybrid"], np.where(want >= 0, want, y))
                self.assertEqual(str(rec["panel_sha256"]), raw.fingerprint())
            with self.assertRaisesRegex(ValueError, "tournament mismatch"):
                audit.policy_check(main, task, cached, None, None, "wrong-plan")
            path.write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "source pin"):
                audit.sources(task, ids)

    def test_gsm(self):
        with TemporaryDirectory() as tmp:
            self.exercise(Path(tmp), "gsm")

    def test_college_math(self):
        with TemporaryDirectory() as tmp:
            self.exercise(Path(tmp), "college_math")


if __name__ == "__main__":
    unittest.main()
