"""Cross-check the public Paper 1 development tables without any raw data or Slurm."""

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results/v4/award"


def load(name):
    return json.loads((ROOT / f"{name}.json").read_bytes())


class Receipts(unittest.TestCase):
    def test_teacher_partition(self):
        obj = load("replacement")
        cohort = obj["replay-support-math"]["all_lists"]
        c = cohort["counts"]
        self.assertEqual(sum(cohort["histograms"]["passes"]), c["lists"])
        self.assertEqual(c["any_repeat"], 0)
        lose = c["forward_pass"] - c["both_pass"]
        gain = c["reverse_pass"] - c["both_pass"]
        bad = c["text_change"] - c["exchange"] - lose - gain
        same = c["lists"] - c["text_change"]
        self.assertEqual(
            [same, c["exchange"], bad, lose, gain], [231, 572, 373, 60, 64]
        )
        self.assertEqual(c["accepted"], c["forward_pass"] + c["reverse_pass"])
        self.assertEqual(c["accepted"], obj["transfer-admit-math"]["received"])
        self.assertEqual(c["earlier"] + c["later"], c["exchange"])
        self.assertEqual(c["earlier"] - c["later"], c["signed"])
        m = obj["cheap-math"]["train"]["all"]["metrics"]
        self.assertEqual(m["teacher_gap"]["count"], gain - lose)
        self.assertEqual(m["teacher_exchange"]["count"], c["exchange"])
        for view in ("f", "r"):
            self.assertEqual(m["plurality_disagreement_" + view]["count"], 0)
            for rule in ("plurality", "shortest_in_plurality"):
                self.assertEqual(m[f"{rule}_{view}"]["count"], 779)
        self.assertEqual(m["plurality_exchange"]["count"], 691)
        self.assertEqual(m["shortest_in_plurality_exchange"]["count"], 0)

    def test_baseline_headroom(self):
        obj = load("replacement")
        pub = obj["public-taco"]["summary"]
        self.assertEqual(sum(pub["examples"].values()), pub["n"])
        self.assertEqual(pub["covered"], pub["n"] - pub["examples"]["0"])
        self.assertEqual(
            sum(pub["comparisons"].values()), sum(pub["statuses"].values())
        )
        for d, table in [("code", pub), ("math", obj["cheap-math"]["dev"])]:
            panel = obj["panel-" + d]["opportunity"]
            self.assertEqual(panel["n"], table["n"])
            for view, key in [
                ("front", "any_upgraded"),
                ("back", "any_upgraded"),
                ("original", "any_original"),
            ]:
                if d == "code":
                    self.assertEqual(table["ceiling"][view], panel[key])
                    for sample in table["choices"][view].values():
                        self.assertEqual(
                            sample["with_tests"] - sample["no_tests"],
                            sample["wins"] - sample["losses"],
                        )
                        self.assertLessEqual(sample["with_tests"], panel[key])
                else:
                    v = table["counts"][view]
                    self.assertEqual(v["ceiling"], panel[key])
                    self.assertEqual(v["plurality"], v["shortest_in_plurality"])
                    self.assertEqual(v["class_disagreements"], 0)
                    self.assertLessEqual(v["plurality"], panel[key])
        self.assertAlmostEqual(pub["headroom"] * pub["n"], 15)
        m = obj["cheap-math"]["dev"]
        self.assertAlmostEqual(m["retrospective_headroom"] * m["n"], 5)

    def test_control_limits(self):
        self.assertFalse(load("splice-pilot")["expand"])
        pair = load("first-pairs")["historical_o37_seed162101"]
        gaps = [pair[t]["first"] - pair[t]["last"] for t in ("logged", "full")]
        self.assertEqual(gaps[0] - gaps[1], 79)
        pilot = load("composition-pilot")
        self.assertEqual(pilot["seed"], 259201)
        for model, rows in pilot["models"].items():
            self.assertEqual(len({v["prompt_hash"] for v in rows.values()}), 1)
            for item in rows.values():
                x = item["permissive"]
                n = pilot["n"] * 4
                self.assertLessEqual(x["all_four"] * 4, x["mixed_correct"])
                if model == "qwen3":
                    self.assertEqual(
                        x["mixed_invalid"] + x["mixed_copy"] + x["mixed_cap"], 0
                    )
                    self.assertEqual(x["mixed_correct"] + x["output12_on21"], n)
                else:
                    self.assertEqual(model, "o37")
                    self.assertLess(
                        rows["base"]["permissive"]["mixed_correct"], 0.6 * n
                    )

    def test_paired_fits_and_decision(self):
        data = load("replacement")
        jobs = set()
        for domain in ("math", "code"):
            report = data["transfer-report-" + domain]
            passed = []
            for model in ("o37", "qwen3"):
                reader = report["models"][model]
                panel = reader["analysis"]["all"]
                self.assertEqual(panel["n"], 384)
                for seed in (261101, 261102, 261103):
                    for arm in ("aligned", "crossed"):
                        jobs.add(reader["receipts"][f"{arm}-{seed}"]["job"])
                effect = panel["predicted"]
                acc = panel["accuracy"]
                for i, value in enumerate(effect["seeds"]):
                    def difference(arm):
                        return acc[arm]["front"]["seeds"][i] - acc[arm]["back"]["seeds"][i]

                    self.assertAlmostEqual(value, difference("aligned") - difference("crossed"))
                passed.append(
                    effect["pp"] >= 5 and min(effect["seeds"]) > 0 and effect["lower"] > 0
                )
                self.assertEqual(passed[-1], panel["success"])
            self.assertEqual(report["supported"], all(passed))
            self.assertFalse(all(passed))
        self.assertEqual(len(jobs), 24)

    def test_reversal_bounds(self):
        fallback = load("fallback")
        for draw in fallback["geometry"].values():
            counts = draw["counts"]
            slots = counts["endpoints_1"] + 2 * counts["endpoints_2"]
            self.assertEqual(draw["endpoint_slots"], slots)
            self.assertAlmostEqual(draw["absolute_max"], slots / (2 * draw["n"]))
        for model in fallback["models"]["code"]["data"].values():
            self.assertEqual(model["original"]["none_uncapped"]["n"], 267)

    def test_prompt_coverage(self):
        receipt = load("absence-jobs")
        devices = [job["device"] for job in receipt["jobs"].values()]
        for family, device in (("o37", "h100"), ("qwen3", "h200")):
            self.assertEqual(devices.count(device), 7)
            self.assertEqual(receipt["prompts"][family]["n"], 8 * receipt["n_per_benchmark"])


if __name__ == "__main__":
    unittest.main()
