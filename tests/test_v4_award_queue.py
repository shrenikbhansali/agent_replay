"""Offline dispatch tests. No cluster contact, data loading or allocation."""

from pathlib import Path
from tempfile import TemporaryDirectory
from collections import Counter
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "jobs"))
import v4_award_queue as q  # noqa: E402


class Awards(unittest.TestCase):
    def test_shared_queue(self):
        self.assertEqual(q.available(40), 4)
        for used in range(44, 51):
            self.assertEqual(q.available(used), 0)

    def test_inventory(self):
        graph = list(q.plan())
        done = set()
        for job in graph:
            self.assertTrue(set(job["parents"]) <= done)
            self.assertNotIn(job["tag"], done)
            done.add(job["tag"])
            self.assertIn(job["device"], ("h100", "h200", "cpu"))
            self.assertLessEqual(job["minutes"], 960)
        self.assertEqual(len({s["out"] for s in graph}), len(graph))
        fits = Counter()
        for s in graph:
            cmd = s["cmd"]
            if len(cmd) < 3:
                self.assertEqual(cmd, ["python3", "tests/smoke_v4_replay.py"])
                continue
            if cmd[2] == "v4.award_screen" and s["device"] != "cpu":
                fits["screen"] += 1
            if cmd[2] == "v4.award_control" and cmd[3] == "fit":
                fits["tables"] += 1
            if cmd[2] == "v4.award_matrix" and cmd[3] in ("qwen3", "o37"):
                arm = cmd[-1]
                if arm not in ("base", "solo"):
                    group = (
                        "timing"
                        if arm in ("first", "later")
                        else "simple"
                        if arm in ("redraw", "shuffle", "both")
                        else "core"
                    )
                    fits[group] += 1
        self.assertEqual(
            fits, dict(screen=12, tables=48, timing=24, core=60, simple=36)
        )

    def test_decision_studies(self):
        graph = list(q.plan())
        tasks = Counter(s["tag"].split("-")[1] for s in graph if s["device"] != "cpu")
        self.assertEqual(
            [tasks[k] for k in ("linkgrid", "boundary", "endorse")], [41, 80, 4]
        )
        for s in graph:
            if s["tag"] == "award-endorse-report":
                self.assertEqual(len(s["parents"]), 4)
            if s["tag"].startswith("award-boundary-") and s["tag"].endswith("-report"):
                self.assertEqual(len(s["parents"]), 21)
                self.assertEqual(sum("linkgrid-report-" in k for k in s["parents"]), 1)
            if s["tag"].startswith("award-linkgrid-") and s["device"] != "cpu":
                self.assertEqual(s["parents"], ["award-linkgrid-input"])

    def test_new_studies_are_independent(self):
        graph = {x["tag"]: x for x in q.plan()}
        self.assertEqual(len([k for k in graph if k.startswith("award-replay-")]), 18)
        self.assertEqual(len(graph["award-combine-report-pilot"]["parents"]), 14)
        follow = graph["award-combine-report-follow"]["parents"]
        self.assertEqual(len(follow), 38)
        for name in follow:
            self.assertIn("award-combine-report-pilot", graph[name]["parents"])
            self.assertEqual(graph[name]["gate"][1], "expand")
        for label in ("math", "code"):
            self.assertEqual(len(graph[f"award-replay-support-{label}"]["parents"]), 4)

    def test_transfer_requires_independent_evidence(self):
        graph = {x["tag"]: x for x in q.plan()}
        for d in ("math", "code"):
            admit = f"award-transfer-admit-{d}"
            self.assertEqual(
                set(graph[admit]["parents"]),
                {"award-transfer-check", f"award-replay-support-{d}"},
            )
            jobs = [s for s in graph.values() if s["parents"] == [admit]]
            self.assertEqual(len(jobs), 14)
            self.assertEqual(sum(s["cmd"][-2] != "base" for s in jobs), 12)
            self.assertTrue(
                all(
                    s["gate"] == [f"runs/v4/award/teacher/students/{d}.json", "release"]
                    for s in jobs
                )
            )
            self.assertEqual(
                set(graph[f"award-transfer-report-{d}"]["parents"]),
                {s["tag"] + "-grade" for s in jobs},
            )

    def test_diagnostic_probes(self):
        graph = {j["tag"]: j for j in q.plan()}
        self.assertEqual(len(graph["award-func-report"]["parents"]), 18)
        for d in ("math", "code"):
            self.assertEqual(
                graph["award-cheap-" + d]["parents"],
                ["award-panel-" + d, "award-replay-support-" + d],
            )
            parents = graph["award-labels-report-" + d]["parents"]
            self.assertEqual(len(parents), 4)
            for job in parents:
                self.assertIn("award-labels-check", graph[job]["parents"])
                self.assertIn("award-replay-support-" + d, graph[job]["parents"])

    def test_components_after_full_results(self):
        graph = {x["tag"]: x for x in q.plan()}
        for d, parent in (("math", "cheap-math"), ("code", "public-taco")):
            check = "award-components-check-" + d
            self.assertEqual(graph[check]["parents"], ["award-" + parent])
            self.assertEqual(
                graph["award-components-" + d]["parents"],
                [check, "award-transfer-report-" + d],
            )

    def test_transitions(self):
        with TemporaryDirectory() as d, patch.object(q, "ROOT", Path(d)):
            root = Path(d)
            gate = root / "enrollment"
            p = q.node("a", gate, 10, "python3 a.py")
            c = dict(
                q.node("b", root / "out", 10, "python3 b.py", ["a"]),
                gate=["enrollment", "release"],
            )
            graph = [p, c]
            entry = dict(job="102", command=p["cmd"])
            past = {"award-a": [entry]}

            def decide(state, active=()):
                st = q.classify(graph, past, {"102": state}, set(active))
                return st["award-a"], st["award-b"]

            self.assertEqual(decide("TIMEOUT"), ("retry", "waiting"))
            self.assertEqual(decide("FAILED"), ("failed", "stopped"))
            self.assertEqual(decide("FAILED", ("award-a",)), ("active", "waiting"))
            self.assertEqual(decide("COMPLETED"), ("failed", "stopped"))
            gate.write_text('{"release":false}')
            self.assertEqual(decide("COMPLETED"), ("complete", "stopped"))
            gate.write_text('{"release":true}')
            self.assertEqual(decide("COMPLETED"), ("complete", "ready"))
            past["award-a"] = [entry] * 3
            self.assertEqual(decide("TIMEOUT"), ("failed", "stopped"))


if __name__ == "__main__":
    unittest.main()
