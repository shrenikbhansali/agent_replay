"""No archives or label access. Test enrollment on synthetic text only."""
from contextlib import ExitStack
import copy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from rank2 import ground_enroll as g


def fake(n=64):
    data = []
    for i in range(n):
        parts = [f"Topic{i} part{j} item{i}" for j in range(3)]
        data.append(dict(question=f"Question {i}", passages=parts, passage="\n".join(parts),
                         answers=[""] + [f"{i}/{j} β\n " for j in range(1, g.N)],
                         split="test" if i % 5 == 0 else "train"))
    return data


def pair(rows, a, b, value):
    for i, j in ((a, 0), (b, 2)):
        rows[i]["passages"][j] = value
        rows[i]["passage"] = "\n".join(rows[i]["passages"])


class Enrollment(unittest.TestCase):
    def test_graph_and_prior_exclusion(self):
        rows = fake()
        # Excluded row 1 is still a bridge between rows 0 and 2.
        pair(rows, 0, 1, "shared first fragment")
        pair(rows, 1, 2, "shared second fragment")
        rows[4]["question"] = rows[3]["question"] + "?"
        rows[7]["question"] = "one two three four five six seven"
        long = " ".join(f"n{i}" for i in range(22))
        pair(rows, 10, 11, long)
        rows[10]["passages"][0] += " ending"
        rows[10]["passage"] = "\n".join(rows[10]["passages"])
        previous = ["  QUESTION   １ ", "prefix " + rows[7]["question"]]
        ids, screen = g.decompose(rows, {"old": previous})
        self.assertEqual(screen["prior_exact"], 1)
        self.assertNotIn(1, ids["indices"])
        self.assertTrue(ids["near_prior"][ids["indices"].index(7)])
        self.assertEqual(screen["any_passage_edges"], {"exact_pairs": 2, "near_pairs": 1})
        groups = dict(zip(ids["indices"], ids["groups"]))
        self.assertEqual(groups[0], groups[2])
        self.assertEqual(groups[3], groups[4])
        self.assertEqual(groups[10], groups[11])
        self.assertNotEqual(groups[3], groups[10])
        split = g.assign(ids, rows)
        self.assertEqual(screen["components"], len(rows) - 4)
        self.assertTrue(screen["descriptive_only"])
        repeated, summary = g.decompose(rows, {"old": reversed(previous)})
        self.assertEqual(g.assign(repeated, rows), split)
        self.assertEqual((summary, repeated), (screen, ids))
        for name in ("history", "assessment"):
            self.assertNotIn("pooled", split[name]["blocks"])
        pos = {i: k for k, i in enumerate(ids["indices"])}
        for k, j in enumerate(ids["distractor"]):
            self.assertNotEqual(ids["groups"][k], ids["groups"][pos[j]])
            for field in ("wrong_groups", "select", "official_test"):
                self.assertEqual(ids[field][k], ids[field][pos[j]])
        for key, bad in (("distractor", 0), ("wrong_groups", "broken"),
                         ("select", not ids["select"][0])):
            changed = copy.deepcopy(ids)
            changed[key][0] = bad
            with self.assertRaises(AssertionError):
                g.validate(changed)

    def test_allocation(self):
        for n in range(2, 65):
            groups = [str(i) for i in range(n)] + ["0", "0", "1"]
            test = [i % 2 == 0 for i in range(n)] + [False, True, False]
            use = g.allocate(groups, test)
            self.assertEqual(len({x for x, s in zip(groups, use) if s}), (n + 1)//3)
            self.assertEqual(use, g.allocate(groups[::-1], test[::-1])[::-1])
            self.assertEqual(use[0], use[-2])
            self.assertEqual(use[1], use[-1])

    def test_official_fit_purges_crossings(self):
        rows = fake()
        pair(rows, 0, 1, "cross partition evidence")
        ids, _ = g.decompose(rows, {})
        g.assign(ids, rows)
        masks = g.official_indices(ids)
        self.assertIn(1, masks["crossing_train"])
        self.assertIn(0, masks["official_test"])
        self.assertNotIn(1, masks["official_train"])
        for field in ("groups", "wrong_groups"):
            train = {ids[field][i] for i in masks["official_train"]}
            self.assertTrue(train.isdisjoint(ids[field][i] for i in masks["official_test"]))
        self.assertEqual(sorted(masks["crossing_train"] + masks["official_train"] +
                                masks["official_test"]), list(range(len(rows))))
        self.assertTrue(all(ids["select"][i] for i in masks["history_train"]))
        self.assertTrue(all(not ids["select"][i] for i in masks["assessment_test"]))

    def test_single_official_test_fallback(self):
        rows = fake(25)
        for r in rows[1:]:
            r["split"] = "train"
        ids, _ = g.decompose(rows, {})
        split = g.assign(ids, rows)
        side = "history" if ids["select"][0] else "assessment"
        self.assertIn("pooled", split[side]["blocks"])
        self.assertIn(ids["distractor"][0], g.official_indices(ids)["crossing_train"])

    def test_prior_helm_question_prefix_only(self):
        with tempfile.TemporaryDirectory() as d:
            q = ["What?\n\nQuestion: Ω", "More?"]
            path = Path(d) / "closedbook.jsonl"
            # A synthetic invalid suffix proves that answers are never decoded.
            path.write_text("".join("[" + json.dumps(g.helm.prompt(x)) + ",bad]\n" for x in q))
            meta = dict(groups=list(map(g.nq.identifier, q)))
            with patch.object(g.nq, "BASE", Path(d)), patch.object(g.nq, "ids", return_value=meta):
                self.assertEqual(list(g.helm_questions()), q)

    def test_private_run_and_verified_read(self):
        rows = fake()
        rows[3]["question"] = "Question 3\n\nPassages:\nembedded"
        with ExitStack() as stack:
            root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            job = root / "901"
            job.mkdir(mode=0o700)
            stack.enter_context(patch.dict(os.environ, RANK_PRIVATE=str(job), SLURM_JOB_ID="901"))
            stack.enter_context(patch.object(g.stage, "BASE", root))
            stack.enter_context(patch.object(g.stage, "read", return_value=rows))
            stack.enter_context(patch.object(g.helm, "prior_texts", return_value={"old": ["Question 1"]}))
            stack.enter_context(patch.object(g, "helm_questions", return_value=["Question 5"]))
            stack.enter_context(patch.object(g, "header", return_value={"pin": "synthetic"}))
            stack.enter_context(patch.object(os, "umask"))
            z = g._run()
            path = job / "ground_enroll.json"
            self.assertNotIn("Topic", path.read_text())
            self.assertNotIn("embedded", path.read_text())
            report, ids = g.enrollment(path)
            self.assertEqual(z, report)
            self.assertEqual(list(z["suites"]), ["q", "e", "w"])
            self.assertEqual(set(ids["indices"]), set(range(len(rows))) - {1, 5})
            for slug in g.SUITES:
                meta = z["suites"][slug]
                self.assertEqual(meta["systems"], list(g.stage.MODELS))
                self.assertEqual(meta["slots"], (len(rows)-2)*6)
                bank = (job / (slug + ".jsonl")).read_bytes().splitlines()
                self.assertEqual(len(bank), meta["rows"])
                for k, line in enumerate(bank):
                    i, j = ids["indices"][k], ids["distractor"][k]
                    text, answers = json.loads(line)
                    expected = None if slug == "q" else rows[j if slug == "w" else i]["passage"]
                    self.assertEqual(text, g.prompt(rows[i]["question"], expected))
                    self.assertIn(g.stage.ABSTENTION, text)
                    self.assertEqual(answers, rows[i]["answers"])
            (job / "w.jsonl").write_text("private corruption")
            with self.assertRaises(g.stage.StageError):
                g.enrollment(path)


if __name__ == "__main__":
    unittest.main()
