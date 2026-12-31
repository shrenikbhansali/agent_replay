"""Synthetic-only checks for the portable table reader."""

import copy
from fractions import Fraction as Q
from itertools import combinations, product
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from rank2 import table_audit as tool


HERE = Path(__file__).resolve().parent
EXAMPLE = HERE / "examples"


def checked(data):
    table = tool.Table(data)
    cert = json.loads(json.dumps(tool.audit(table)))
    return tool.verify(table, cert)


class AuditTests(unittest.TestCase):
    def test_percentage_digits_and_bounds(self):
        self.assertEqual(tool.cell("80%", "exact", "cell"), (Q(159, 200), Q(161, 200)))
        self.assertEqual(tool.cell("80.00%", "exact", "cell"), (Q(15999, 20000), Q(16001, 20000)))
        self.assertEqual(tool.cell("0.0%", "exact", "cell"), (0, Q(1, 2000)))
        self.assertEqual(tool.cell("100%", "exact", "cell"), (Q(199, 200), 1))
        self.assertEqual(tool.cell(["80%", "4/5"], "bounds", "cell"), (Q(4, 5),)*2)
        self.assertEqual(tool.percent(Q(1, 3)), "33.3333")
        self.assertEqual(tool.percent(Q(1, 3), True), "33.3334")

    def test_optional_shape_and_f1(self):
        # 2*x1+x2=3/2. With monotonicity, x1 must be at least 1/2.
        spec = dict(t=3, scope="bounds", models={"A": {"2": ["1/2", "1/2"]}})
        decisions, v = checked(spec)
        self.assertFalse(decisions["decisions"])
        self.assertEqual(v["A"][3], (Q(1, 4), Q(3, 4)))
        self.assertEqual(checked(dict(spec, shape_cap=0))[1]["A"][3], (Q(1, 2), Q(3, 4)))
        self.assertEqual(checked(dict(spec, f1="1/3"))[1]["A"][3], (Q(1, 2), Q(3, 4)))

    def test_infeasible_abstention(self):
        data = dict(t=3, scope="bounds", models={"A": {"2": ["1/3", "1/3"], "3": [0, 0]},
                                                     "B": {"2": [0, 1]}})
        self.assertFalse(checked(data)[0]["incompatible"])
        summary, _ = checked(dict(data, shape_cap=0))
        self.assertEqual(summary, dict(incompatible=["A"], decisions={}, suggest=[]))
        data["models"]["A"]["2"] = [1, 1]
        self.assertEqual(checked(data)[0]["incompatible"], ["A"])

    def test_exact_choice_and_boundary(self):
        data = dict(t=3, scope="bounds", targets=[3],
                    models={name: {"3": ["2/5", "401/1000"]} for name in ["Zulu", "Alpha"]})
        d = checked(data)[0]["decisions"]["3"]
        self.assertEqual(d, dict(candidate="Alpha", status="abstain", upper_loss="1/1000"))
        d = checked(dict(data, max_loss_pp="0.1"))[0]["decisions"]["3"]
        self.assertEqual(d["status"], "within tolerance")
        for row in data["models"].values():
            row["3"] = ["1/3", "1/3"]
        self.assertEqual(checked(data)[0]["decisions"]["3"],
                         dict(candidate="Alpha", status="co-best", upper_loss="0"))

    def test_every_four_slot_word(self):
        # Direct subset enumeration, without the binomial weight formula.
        vals = {}
        for word in product([0, 1], repeat=4):
            def value(k):
                winners = [word[min(s)] for s in combinations(range(4), k)]
                return Q(sum(winners), len(winners))
            vals.setdefault((value(1), value(2)), []).append((value(3), value(4)))
        for (base, two), truths in vals.items():
            spec = dict(t=4, scope="bounds", f1=str(base), targets=[4, 3],
                        models={"A": {"2": [str(two), str(two)]}})
            _, b = checked(spec)
            for values in truths:
                for k, y in enumerate(values, 3):
                    low, high = b["A"][k]
                    self.assertLessEqual(low, y)
                    self.assertLessEqual(y, high)

    def test_saved_example_and_verify_only(self):
        spec = tool.Table(tool.load(EXAMPLE / "table.json"))
        proof = tool.load(EXAMPLE / "certificate.json")
        with patch.object(tool.shape, "_Simplex", side_effect=AssertionError("solver called")):
            summary, bounds = tool.verify(spec, proof)
        self.assertEqual(summary["suggest"], [5])
        self.assertEqual(summary["decisions"]["3"]["candidate"], "Aster")
        self.assertEqual(summary["decisions"]["5"]["status"], "abstain")
        self.assertEqual(summary["decisions"]["7"]["candidate"], "Birch")
        self.assertEqual(tool.markdown(spec, summary, bounds),
                         (EXAMPLE / "report.md").read_text(encoding="utf-8"))

    def test_reject_tampering(self):
        data = tool.load(EXAMPLE / "table.json")
        table = tool.Table(data)
        cert = tool.audit(table)
        with self.assertRaises(ValueError):
            tool.verify(tool.Table(dict(data, shape_cap=0)), cert)
        for changes in ("candidate", "endpoint", "dual", "witness", "targets"):
            with self.subTest(changes), self.assertRaises(ValueError):
                wrong = copy.deepcopy(cert)
                p = wrong["proofs"]["Aster"]
                if changes == "candidate":
                    wrong["summary"]["decisions"]["3"]["candidate"] = "Birch"
                if changes == "endpoint":
                    p["bounds"]["5"][0] = "0"
                if changes == "dual":
                    p["proofs"]["5"][0]["coef"] = {}
                if changes == "witness":
                    p["profiles"][0][1][0] = "-1"
                if changes == "targets":
                    p["targets"].reverse()
                tool.verify(table, wrong)

    def test_reject_ambiguous_input(self):
        data = dict(t=4, scope="exact", models={"A": {"2": "61.5%"}})
        for problem in [dict(scope="bounds"), dict(scope="unknown"), dict(t=True),
                        dict(targets=[2, 2]), dict(models={"A": {"02": "1%"}}),
                        dict(models={"A": {"2": "100.1%"}}), dict(f1="3/2"),
                        dict(models={"A": {"3": [1, 0]}}), dict(shape_cap=-1), dict(cap=0)]:
            with self.subTest(problem), self.assertRaises(ValueError):
                tool.Table(dict(data, **problem))
        with TemporaryDirectory() as d:
            f = Path(d) / "bad.json"
            f.write_text('{"2":"60%", "2":"62%"}')
            with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
                tool.load(f)

    def test_standalone_pair(self):
        with TemporaryDirectory() as d:
            for filename in ("table_audit.py", "shape.py"):
                shutil.copy(HERE / filename, d)
            command = [sys.executable, "-S", "-B", "table_audit.py"]
            args = [str(EXAMPLE / "table.json"), "cert.json"]
            def run(action):
                return subprocess.check_output(command + [action] + args, cwd=d,
                                               encoding="utf-8", env={})
            self.assertEqual(run("audit"), run("verify"))


if __name__ == "__main__":
    unittest.main()
