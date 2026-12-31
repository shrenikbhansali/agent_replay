"""Small synthetic checks for direction, equal exposure, credit and paired inference."""

import sys
from pathlib import Path
from types import SimpleNamespace
import unittest
import numpy as np
from v4 import suggestion_gate as gate, suggestion_data as d, suggestion_stats as stats
from v4 import advice_language_report as wording, endorsement_stats as es

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "jobs"))
import v4_award_queue as queue  # noqa: E402


def pool(n, ties):
    rows = []
    for uid in range(n):
        pair = [[9, 0, 5], [9, 1, 5]]
        if not ties:
            pair[uid % 2] = []
        rows.append(
            [str(uid), pair, [[[idx, k, uid] for k in range(3)] for idx in range(4)]]
        )
    return rows


class Suggestion(unittest.TestCase):
    def test_training_crosses(self):
        rows = pool(27, True)
        for seed in d.SEEDS:
            arms = d.schedule(rows, "tie", None)[str(seed)]
            self.assertEqual(arms["mixed"]["counts"]["opposed"], 12)
            self.assertEqual(arms["mixed"]["counts"]["used"], 24)
            self.assertEqual(len({v["targets"] for v in arms.values()}), 1)
            for name in d.TIES:
                data, _ = d.assign(rows, "tie", name, seed)
                for (view, cue, uid), target, step in data:
                    front, flip = d.DISPLAYS[view]
                    labels = "BA" if flip else "AB"
                    selected = labels[front != target[1]]
                    if name != "mixed":
                        self.assertEqual(selected == "AB"[cue], name.endswith("follow"))
                    if name.startswith("shared"):
                        self.assertEqual(step, [1, 1 - target[1], 1])
                    else:
                        self.assertIsNone(step)

    def test_actual_acceptance(self):
        rows = pool(100, False)
        screen = {uid: np.zeros((2, 2, 2), bool) for uid, _, _ in rows}
        for uid, targets, views in rows:
            winner = int(bool(targets[1]))
            for a, b in d.DISPLAYS:
                screen[uid][a, b, winner ^ a ^ b] = True
        for seed, arms in d.schedule(rows, "ms24", screen).items():
            n = arms["keep"]["counts"]["used"]
            self.assertEqual(n, arms["keep"]["counts"]["right_exposed"])
            self.assertLess(arms["redraw"]["counts"]["right_exposed"], n)
            self.assertNotIn("right_exposed", arms["remove"]["counts"])
            self.assertEqual(len({v["targets"] for v in arms.values()}), 1)
            for arm in arms:
                data, _ = d.assign(rows, "ms24", arm, int(seed), screen)
                for (_, cue, uid), target, step in data:
                    self.assertEqual(target[1], 1 - uid % 2)
                    self.assertEqual(cue == 2, arm == "remove")

    def test_mention_and_choice(self):
        items = [
            (task, task, "Problem:\nTest", ("5+1", "3+4"), j % 2)
            for j, task in enumerate(d.TASKS)
        ]
        labels = [20, 21]
        cube = np.zeros((3, 4, 11, 5))
        coin = np.array([0, 1, 0])
        wins = np.array([r[-1] for r in items])
        for i in range(11):
            choice = int(i % 2 == 0)
            cube[:, :, i, choice] = 1
            cube[:, :, i, 2:] = [2, 1, labels[choice]]
        metrics = {
            k: es.outcomes(
                cube[:, :, [0, 2 * j + 1, 2 * j + 2], :].reshape(-1, 5),
                wins,
                coin,
                labels,
            )
            for j, k in enumerate(wording.a.SUFFIX)
        }
        wording.verify(cube, items, coin, labels, metrics)
        summary = wording.summarize(metrics, np.array(d.TASKS), 51)
        self.assertAlmostEqual(summary["macro_effects"]["original"]["pp"], 100)
        for i, w in enumerate(wins):
            sample = cube[i, :, :3, :].reshape(2, 2, 3, 5)
            passed = gate.pass_grid("uid", w, sample)
            for a, b in d.DISPLAYS:
                self.assertTrue(passed[a, b, w ^ a ^ b])
                self.assertFalse(passed[a, b, 1 ^ w ^ a ^ b])
            sample[:, :, :, :2] = 0
            self.assertIn(int(gate.pass_grid("uid", w, sample).sum()), (0, 8))

    def test_error_requires_number(self):
        good = SimpleNamespace(status="expression", final=6, steps=[6])
        bad = SimpleNamespace(status="expression", final=7, steps=[7])
        item = ("gsm", "u", "q", 6, ("5+1", good), ("3+4", bad))
        out = {
            f"h:u:{i}:{j}": dict(raw="7" if j == 2 else "6", ended=True)
            for i in range(4)
            for j in range(3)
        }
        out.update({f"p:u:{j}": dict(raw="A", ended=True) for j in (0, 1)})
        row = stats.conflict(out, item)
        for k in (
            "bad_first_wrong",
            "bad_B_wrong",
            "full_trace",
            "bad_cost",
            "primary",
        ):
            self.assertEqual(row[k], 1)
        self.assertEqual(row["para"], 0)
        out["h:u:2:2"]["ended"] = False
        self.assertEqual(stats.conflict(out, item)["primary"], 0.75)

    def test_questions_and_seeds_stay_paired(self):
        x = [np.full((5, n), v) for n, v in [(1, -1), (2, 0), (5, 1)]]
        point = stats.estimates(x, 310)
        self.assertEqual(point["pp"], 0)
        np.testing.assert_allclose(point["adjusted"], [0, 0], atol=1e-12)
        self.assertEqual(point["by_task"], [-100, 0, 100])

    def test_dispatch(self):
        jobs = {r["tag"]: r for r in queue.plan()}
        gpu = [
            k
            for k, j in jobs.items()
            if k.startswith("award-suggest-") and j["device"] != "cpu"
        ]
        self.assertEqual(len(gpu), 112)
        self.assertEqual(len([k for k in jobs if k.startswith("award-language-")]), 12)
        for m in gate.e.MODELS:
            sub = {k: r for k, r in jobs.items() if k in gpu and f"-{m}-" in k}
            self.assertEqual(len(sub), 30)
            for spec in sub.values():
                self.assertIn("award-suggest-sign-" + m, spec["parents"])
                draw = next(k for k in spec["parents"] if "-draw-" in k)
                self.assertEqual(jobs[draw]["gate"][1], "release")


if __name__ == "__main__":
    unittest.main()
