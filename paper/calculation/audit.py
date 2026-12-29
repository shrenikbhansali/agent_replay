"""Tie the blind archive to the experiment reports and their original paired intervals."""

from argparse import ArgumentParser
from functools import lru_cache
from hashlib import sha256
import json
import re
import numpy as np
from evidence import ROOT, HERE, Grades

REPORT = ROOT / "results/v4"


class Checks:
    def __init__(self, g):
        self.g = g
        self.pilot = g.pilot
        self.files = {}
        self.pairs = 0
        self.labels = set()

    @lru_cache(None)
    def report(self, key):
        b = (REPORT / (key + ".json")).read_bytes()
        self.files[key + ".json"] = sha256(b).hexdigest()
        return json.loads(b)

    def line(self, key, scope, record, fields, constant=False):
        """Do not silently substitute intervals recomputed with a new draw order."""
        observed = self.g.metrics[key][scope]
        for name, field in fields.items():
            label = key + "/" + scope + "/" + name
            assert label not in self.labels, label
            self.labels.add(label)
            point = observed[name]
            stats = record["values"][field]
            assert record["n"] == point["n"], label
            # The archive quantizes probabilities to 16 bits and natural log odds
            # to three decimals. Discrete trial counts are exact.
            tol = (
                0.0032
                if name
                in {
                    "mass",
                    "bad_mass",
                    "lower",
                    "upper",
                    "relative",
                    "one_token",
                    "bad_one_token",
                    "diff_mass",
                    "diff_relative",
                    "diff_log_odds_nats",
                    "diff_one_token",
                    "diff_bad_one_token",
                    "log_odds_nats",
                }
                or "mass_" in name
                or (
                    key.startswith("title-")
                    and any(
                        p in name
                        for p in ("_mass", "_lower", "_upper", "_header", "_coverage")
                    )
                )
                or "one_token_" in name
                else 1e-7
            )
            assert abs(stats["mean"] - point["mean"]) < tol, (
                label,
                stats["mean"],
                point["mean"],
            )
            data = point["fits"]
            if constant:
                assert len(data) == 1
                data = data * len(stats["fits"])
            assert len(data) == len(stats["fits"]), label
            assert np.allclose(data, stats["fits"], rtol=0, atol=tol), (
                label,
                data,
                stats["fits"],
            )
            a, b = stats["joint"]
            c, d = stats["ci95"]
            assert a <= c <= d <= b, label
            point.update(adjusted=[a, b], interval95=[c, d])
            self.pairs += 1

    def one(self, key, k, m, t):
        single = k == "one"
        if single:
            r = self.report(
                "one_operation/" + m + ("_screen" if self.pilot else "_all")
            )
        else:
            r = self.report(
                f"paired_instructions/{m}_{k}" + ("_pair" if self.pilot else "_all")
            )
        q = r["panels"][t]["modes"]
        for mode in self.g.book["prompts"]:
            fields = dict(
                C="F_correct",
                W="F_wrong",
                last="F_last",
                exact="F_string",
                mass="F_mass",
                bad_mass="F_bad_mass",
                lower="F_lower",
            )
            independent = dict(one_token="F_one_token", bad_one_token="F_bad_one_token")
            if single:
                fields.update(
                    pair="F_aligned",
                    mirror="F_mirror",
                    next="N_correct",
                    delta="delta_correct",
                    upper="F_upper",
                )
            else:
                fields.update(
                    pair="F_same",
                    mirror="F_reverse",
                    relative="F_relative",
                    log_odds_nats="F_log_odds",
                )
            if mode in ("work", "show", "explicit"):
                first = "diff_" if single else "diff_F_"
                fields.update(
                    diff_C=first + "correct",
                    diff_W=first + "wrong",
                    diff_mass=first + "mass",
                )
                if not single:
                    fields.update(
                        diff_relative=first + "relative",
                        diff_log_odds_nats=first + "log_odds",
                    )
                independent.update(
                    diff_one_token=first + "one_token",
                    diff_bad_one_token=first + "bad_one_token",
                )
            self.line(key, mode, q[mode]["all"], fields)
            self.line(key, mode + "_start", q[mode]["initial"], independent)
        self.line(
            key,
            "unique",
            q["work"]["unique" if single else "distinct"],
            dict(C="F_correct", W="F_wrong"),
        )
        rec = f"reply_bounds/{k}_{m}_{1 if self.pilot else 3}"
        if not self.pilot or (REPORT / (rec + ".json")).exists():
            a = self.report(rec)
            assert (
                a["formula"]
                == sha256((ROOT / "src/v4/joint_sample.py").read_bytes()).hexdigest()
            )
            for comparison, z in a["panels"][t].items():
                scope = "sample_" + comparison
                assert z["values"].keys() == self.g.metrics[key][scope].keys()
                self.line(key, scope, z, {k: k for k in z["values"]})
        same = f"reply_bounds/fixed_{k}_{m}_{1 if self.pilot else 3}"
        if not self.pilot or (REPORT / (same + ".json")).exists():
            a = self.report(same)
            assert a["joint"] == self.files[rec + ".json"]
            assert (
                a["formula"]
                == sha256((ROOT / "src/v4/fixed_sample.py").read_bytes()).hexdigest()
            )
            for comparison, z in a["panels"][t].items():
                scope = "sample_" + comparison
                assert z["values"].keys() == self.g.metrics[key][scope].keys()
                self.line(key, scope, z, {k: k for k in z["values"]})
        if k == "one" and not self.pilot:
            doc = self.report(f"reply_bounds/bootstrap_{m}")
            assert doc["source"] == self.files[same + ".json"]
            assert (
                doc["method"]
                == sha256((ROOT / "src/v4/display_tail.py").read_bytes()).hexdigest()
            )
            record = doc["panels"][t]
            assert record["observed"] == a["panels"][t]["display"]["values"]["lower"]
            assert [w["grid"] for w in record["grid"]] == [0.04, 0.02]
            for w in record["grid"]:
                assert w["mass_error"] < 1.0e-8
                assert (
                    np.sign(w["low"]["range"]).tolist()
                    == [np.sign(record["observed"]["joint"][0])] * 2
                )
        if k == "ordinary" and not self.pilot:
            self.line(key, "split", q["work"]["all"], dict(C="B_correct", W="B_wrong"))

    def selection(self, key, k, m, t):
        suffix = "_screen" if self.pilot else ""
        path = self.report("path_values/" + m + suffix)
        panel = path["results"][("ms24_" if k == "transfer" else "o37_") + t]
        q = panel["choose"]["effect"]
        self.line(
            key,
            "conflicts",
            q,
            dict(
                C="first_final",
                W="first_wrong",
                next="next_final",
                delta="adjusted_final",
                pair="first_aligned",
                mirror="first_mirror",
                qualified="first_aligned_all_checks",
                reverse="first_mirror_all_checks",
                F="forkF_final",
                L="forkL_final",
            ),
        )
        self.line(
            key,
            "conflicts",
            panel["only"]["effect"],
            dict(direct="first_final", directW="first_wrong"),
        )

        if k == "transfer":
            doc = path["replacement"][t]
            values = doc["effects"]["values"]
            self.line(key, "placement", doc["effects"], {k: k for k in values})
            for field, summary in self.g.metrics[key]["placement"].items():
                if field in values:
                    continue
                if field.startswith("rate_"):
                    index = int(field.split("_")[1], 2)
                    assert (
                        round(summary["n"] * summary["mean"] / 100)
                        == doc["changed"][index]
                    )
                else:
                    assert abs(summary["mean"] - doc["absolute"][field]) < 1e-5
                self.pairs += 1

    def trace(self, key, m, t):
        extra = m in ("gr8", "q314") or self.pilot
        stats = self.report("single_trace/" + m + ("_extra" if extra else "_all"))[
            "panels"
        ][t]
        fields = dict(C="C100_value", W="C100_wrong", F="p100_value", L="p0_value")
        allsets = ["p100", "p0", "p50"]
        if not extra:
            fields.update(
                p80="C80_value",
                p65="C65_value",
                split="Csoft_value",
                splitW="Csoft_wrong",
                minus="test_minus",
                plus="test_plus",
            )
            allsets.extend(["p80", "p20", "p65", "p35", "balance100", "balance0"])
        self.line(key, "conflicts", stats["gaps"], fields)
        full = {q: q for q in allsets}
        if not extra:
            for end in ("0", "100"):
                for base in (end, "50"):
                    full[f"balance{end}_minus_p{base}"] = f"noninferior_{end}_{base}"
        self.line(key, "full", stats["whole"], full)
        metrics = self.g.metrics[key]
        for raw, part in (("whole", "complete"), ("gaps", "sensitivity")):
            group = stats[raw]
            self.line(
                key, part, group, {k: k for k in group["values"] if k in metrics[part]}
            )
        for history, w in stats["worse"].items():
            vals = [metrics["complete"][history + "_" + str(i)] for i in (0, 1)]
            assert np.allclose(w["fits"], np.minimum(*(v["fits"] for v in vals)))
            assert np.isclose(w["pooled"], min(v["mean"] for v in vals))
        if m in ("o37", "qwen3"):
            z = self.g.value("trace", m, t)
            a = self.g.value("path", m, t)["whole"]["base"]["full"]
            if "stocktrace" in z:
                assert np.array_equal(
                    a,
                    np.stack([z["stocktrace"]["right" + str(j)] for j in (0, 1)], -1)[
                        None
                    ].repeat(a.shape[0], 0),
                )
        if "unseen" in metrics:
            suffix = "_extra" if extra else "_all"
            raw = self.report("single_trace/correction/" + m + suffix)
            summary = raw["panels"][t]
            assert raw["sources"] == self.report("single_trace/" + m + suffix)["checks"]
            for gname, doc in [
                ("ceiling", summary["analysis"]),
                *summary["details"].items(),
            ]:
                self.line(key, gname, doc, {k: k for k in doc["values"]})
            x = self.g.values[key]
            for name, b in x["eligibility"].items():
                assert b.sum() == summary["populations"][name]
            for arm, ys in summary["counts"].items():
                scores = (
                    self.g.value("path", m, t)["whole"]["base"]
                    if arm == "base"
                    else x["whole"][arm]
                )["full"]
                assert np.array_equal(scores.sum(1), [q["solved"] for q in ys])
        else:
            assert self.pilot
        if not extra:
            r = metrics["sensitivity"]
            decisions = stats["tests"]
            for label in ("value", "wrong"):
                u, v, w = [r["C" + k + "_" + label] for k in ("65", "80", "100")]
                assert (0 < u["mean"] < v["mean"] < w["mean"]) == decisions[
                    "ordered_" + label
                ]
                assert (min(v["adjusted"][0], w["adjusted"][0]) > 0) == decisions[
                    "positive_" + label
                ]
            assert (
                min(min(r[f"C{k}_value"]["fits"]) for k in ("80", "100")) > 0
            ) == decisions["seeds"]
            assert (
                all(
                    metrics["conflicts"][k]["adjusted"][0] > 0
                    for k in ("plus", "minus")
                )
                == decisions["mitigate"]
            )
            assert (
                all(
                    metrics["full"][f"balance{a}_minus_p{b}"]["adjusted"][0] > -1
                    for a in ("0", "100")
                    for b in (a, "50")
                )
                == decisions["maintain"]
            )

    def replay(self, key, m, t):
        p = self.report(f"calculation/{m}" + ("_screen" if self.pilot else ""))[
            "panels"
        ][t]
        self.line(
            key,
            "conflicts",
            p["sampling"],
            dict(
                greedy_C="greedy_value",
                greedy_W="greedy_error",
                draw_C="draw_value",
                draw_W="draw_error",
            ),
        )
        self.line(
            key,
            "forced",
            p["forcing"],
            {a: a for a in ("switch", "contra", "valid_value", "invalid_value")},
        )
        self.line(
            key,
            "edits",
            p["operand"],
            dict(
                joint_C="joint_value",
                joint_W="joint_error",
                all_values="all_values",
                reverse="reverse",
            ),
        )

    def extra(self, key, k, m, t, fits):
        stage = "all" if fits == 3 else "pilot"
        text_fields = dict(
            C="C_yes", W="C_bad", prose_C="C_verbose_right", prose_W="C_verbose_bad"
        )
        if k == "free":
            r = self.report("prose/" + m + "_screen")["panels"][t]["stats"]
            z = dict(
                text_fields,
                format="format",
                numeric_C="C_numeric_right",
                numeric_W="C_numeric_bad",
            )
            for a in ("forkF", "forkL"):
                for f in ("numeric", "verbose", "yes", "bad"):
                    z[a + "_" + f] = a + "_" + f
            self.line(key, "conflicts", r, z)
        elif k in ("word", "whole"):
            if self.pilot:
                return
            prefix = "fork" if k == "word" else "whole"
            rollup = f"explanations/{m}_{prefix}_"
            flag = self.report(rollup + "pilot")["decision"]["advance"]
            assert flag == (fits == 3)
            r = self.report(rollup + stage)["panels"][t]
            z = dict(
                text_fields,
                F="F_yes",
                L="L_yes",
                pair="aligned",
                mirror="mirror",
                loose_C="C_loose",
                loose_W="C_loose_wrong",
            )
            for a, j in ((prefix + "F", "F"), (prefix + "L", "L"), ("sym", "S")):
                for f in ("verbose", "box", "capped"):
                    z[a + "_" + f] = j + "_" + f
            self.line(key, "conflicts", r["paired"], z)
            names = list(self.g.metrics[key]["reference"])
            self.line(
                key,
                "reference",
                r["reference"],
                {s: s.replace("_S", "_equal") for s in names},
            )
        elif k == "rules":
            option_stage = "pair" if self.pilot else stage
            r = self.report(f"active_instruction/{m}_{option_stage}")["panels"][t]
            for scope, src in (
                ("cases", None),
                ("initial", "initial"),
                ("unique", "nonoverlap"),
            ):
                if scope not in self.g.metrics[key]:
                    continue
                self.line(
                    key,
                    scope,
                    r[src] if src else r,
                    {u: u for u in self.g.metrics[key][scope]},
                )
        elif k == "draft":
            path = f"draft_box/{m}_{stage}"
            from evidence import ev

            links = self.report(f"draft_box/verified/{m}_{stage}")
            self.report(path)
            assert self.files[path + ".json"] == links["predecessor"]
            assert (
                links["methods"]
                == sha256(
                    (ROOT / "src/v4/verified_answers.py").read_bytes()
                ).hexdigest()
            )
            counts = ev.verification(self.g.values[key])
            for group, name in (("verified", "main"), ("lasttwo", "later")):
                if group not in self.g.metrics[key]:
                    assert name not in links["panels"][t]
                    continue
                doc = links["panels"][t][name]
                self.line(key, group, doc, {k: k for k in self.g.metrics[key][group]})
                for metric, nums in doc["tallies"].items():
                    arr = counts[metric][int(group == "lasttwo") :]
                    assert np.array_equal(arr.sum(1), nums["per"])
                    assert np.any(arr, axis=0).sum() == nums["any"]
                    assert np.all(arr, axis=0).sum() == nums["every"]
            r = self.report(path + ("" if self.pilot else "_stock"))["panels"][t]
            z = dict(
                C="C_yes",
                W="C_bad",
                F="first_yes",
                L="last_yes",
                mean="mean_yes",
                draft_C="C_draft",
                draft_W="C_draft_error",
                draft_mean="mean_draft",
                draft_pair="draft_aligned",
                draft_reverse="draft_reverse",
                pair="box_aligned",
                mirror="box_reverse",
                both_pair="both_aligned",
                both_reverse="both_reverse",
                block="mean_block",
                fix="fix_specific",
                fail="fail_specific",
                persist="specific_retained",
                drop="drop_yes",
                drop_bad="drop_bad",
            )
            for f in ("supply", "supply_error", "swap", "swap_reverse"):
                z[f] = f
            for mode in ("valid", "invalid", "bypass"):
                z[mode + "_mean"] = "mean_" + mode + "_correct"
                z[mode + "_C"] = "C_" + mode + "_correct"
                z[mode + "_W"] = "C_" + mode + "_error"
            self.line(key, "conflicts", r["hidden"], z)
            z = {}
            for p, q in (("F", "first"), ("L", "last"), ("S", "equal")):
                z[p] = q + "_yes"
                for j in ("0", "1"):
                    z[p + "_order" + j] = q + "_yes_" + j
                for col in ("box", "capped", "loose"):
                    z[p + "_" + col] = q + "_" + col
                if p != "S":
                    z[p + "_S"] = "gain_" + q + "_eq"
                    if not self.pilot:
                        z[p + "_solo"] = "gain_" + q + "_solo"
                        z[p + "_both"] = "gain_" + q + "_pair"
            if not self.pilot:
                z.update(solo="stock_solo", both="stock_pair")
            self.line(key, "reference", r["full"], z)
        else:
            raise ValueError(key)

    def control(self, key, k, m, t, n):
        from evidence import ev

        parent = (
            "python" if t == "apps" else ("sql" if t in ("bird", "spider") else "math")
        )
        alg = {"grad": "raw", "adam": "full"}[k]
        name = f"{parent}_{m}_{alg}_{n}"
        report = self.report(f"step_control/{name}")
        index = self.report(f"step_control/release/{name}")
        assert index["source"] == self.files[f"step_control/{name}.json"]
        panel = report["tests"][t]

        def fix(field):
            return dict(
                mean=field["point"],
                fits=field["per_seed"],
                ci95=field["ci95"],
                joint=field["simultaneous6"],
            )

        values = {a: fix(z) for a, z in panel["estimates"].items()}
        for arm, data in panel["raw"].items():
            values.update({arm + "_" + a: fix(z) for a, z in data.items()})
        self.line(
            key,
            "conflicts",
            dict(n=panel["cases"], values=values),
            {z: z for z in values},
        )
        assert panel["clusters"] == self.g.metrics[key]["conflicts"]["J"].get(
            "clusters", panel["cases"]
        )
        d = ev.control_steps(self.g.values[key], k)
        assert all(d["passes"]) == report["valid"]
        for i, row in enumerate(report["exposure"]):
            for field in ("active", "exposed", "dropped", "quarters", "passes"):
                assert row[field] == d[field][i]
            assert np.isclose(row["max_error"], d["max_error"][i], atol=1e-10)
            for arm, y in row["measures"].items():
                x = d["arms"][arm]
                for q, b in [
                    ("gradient_kept", "raw_preserved"),
                    ("optimizer_kept", "optimizer_preserved"),
                    ("grad_path", "gradient_length"),
                    ("grad_shift", "gradient_distance"),
                    ("adam_shift", "adam_distance"),
                    ("overall", "total_distance"),
                ]:
                    assert np.isclose(x[q][i], y[b], rtol=1e-9, atol=1e-11)
                assert np.allclose(
                    [x[a][i] for a in ("first_loss", "later_loss")], y["endpoint"]
                )
        data = self.g.metrics[key]["conflicts"]
        good = all(data[field]["adjusted"][0] > 0 for field in ["minus", "plus"])
        response = (
            good
            and data["J"]["adjusted"][0] > 5
            and min(data["J"]["fits"]) > 0
            and (parent != "math" or data["wrong_J"]["adjusted"][0] > 0)
        )
        assert response == panel["response"]
        assert (max(map(abs, data["K"]["adjusted"])) < 5) == panel["equivalent"]
        assert (
            all(
                a < b
                for a, b in zip(
                    d["arms"]["KF"]["later_loss"], d["arms"]["KL"]["later_loss"]
                )
            )
            == panel["later_moves"]
        )

    def run(self):
        from v4.order_inputs import digest

        for slug, (doc, stats, raw) in self.g.later.items():
            rec = self.report(doc)
            audit = "audit" if slug.startswith("practice-") else "proof"
            assert digest(raw) == rec[audit]["digest"]
            assert stats.keys() == rec["panels"].keys()
            for task, row in stats.items():
                given = rec["panels"][task]
                for k in ("seed", "n", "fits"):
                    assert row[k] == given[k]
                assert row["values"].keys() == given["values"].keys()
                for field, estimate in row["values"].items():
                    source = given["values"][field]
                    assert np.allclose(
                        estimate["fits"], source["fits"], atol=1e-9, rtol=0
                    )
                    assert abs(estimate["mean"] - source["mean"]) < 1e-9
                    assert len(source["joint"]) == 2 and given["draws"] == 10000
                    self.pairs += 1
        for key, data in self.g.metrics.items():
            k, m, t = key.split("-")
            fits = (
                1
                if self.pilot
                or m in ("gr8", "q314")
                or k in ("stock", "free")
                or (k == "word" and m == "qwen3")
                else 3
            )
            if k in ("relay", "lesson") and (
                not self.pilot or (REPORT / f"checked_transfer/{m}_all.json").is_file()
            ):
                fits = (
                    3
                    if any(
                        self.report(f"checked_transfer/bank/{a}_186001")["eligible"]
                        and self.report(f"checked_transfer/{a}_pilot")["advance"]
                        for a in ("o37", "qwen3")
                    )
                    and self.report(f"checked_transfer/bank/{m}_186001")["eligible"]
                    else 1
                )
            if k == "title" and not self.pilot:
                fits = (
                    3
                    if any(
                        self.report(f"numerical_headings/{m2}_1")["advance"]
                        for m2 in ("o37", "qwen3")
                    )
                    else 1
                )
            if k in ("student", "teach") and (
                not self.pilot or (REPORT / f"inheritance/{m}_all.json").is_file()
            ):
                fits = (
                    3
                    if any(
                        self.report(f"inheritance/{a}_screen")["advance"]
                        for a in ("o37", "qwen3")
                    )
                    else 1
                )
            if k == "digit" and (
                not self.pilot
                or (REPORT / f"inherit_digit/results/{m}_all.json").is_file()
            ):
                fits = (
                    3
                    if any(
                        self.report(f"inherit_digit/results/{a}_screen")["advance"]
                        for a in ("o37", "qwen3")
                    )
                    else 1
                )
            if k == "draft" and not self.pilot:
                fits = (
                    3
                    if any(
                        self.report(f"draft_box/{a}_pilot")["advance"]
                        for a in ("o37", "qwen3")
                    )
                    else 1
                )
            for scope, group in data.items():
                for row in group.values():
                    assert len(row["fits"]) == (2 if scope == "lasttwo" else fits), key
                    assert row["n"] > 0 and np.isfinite(row["mean"]), key
            if k in ("one", "paired", "ordinary"):
                self.one(key, k, m, t)
            elif k in ("path", "transfer"):
                self.selection(key, k, m, t)
            elif k in ("grad", "adam"):
                self.control(key, k, m, t, fits)
            elif k == "title":
                r = self.report(f"numerical_headings/{m}_{fits}")["panels"][t]["stats"]
                assert r["values"].keys() == data["cases"].keys()
                self.line(key, "cases", r, {k: k for k in data["cases"]})
            elif k == "lesson":
                tasks = self.report("checked_transfer/problems")
                for j in range(fits):
                    proof = self.report(f"checked_transfer/bank/{m}_{186001+j}")
                    assert proof["identities"] == tasks["summary"]["ordered_ids"]
                    for field, x in data["records"].items():
                        scale = (
                            4
                            if field.endswith("_replies")
                            else (2 if field.startswith(("before_", "kept_")) else 1)
                        )
                        assert (
                            abs(
                                x["fits"][j] * x["n"] * scale / 100
                                - proof["counts"].get(field, 0)
                            )
                            < 1e-6
                        ), (field, j)
            elif k == "relay":
                report = self.report(
                    f"checked_transfer/{m}_" + ("all" if fits == 3 else "pilot")
                )
                task = "svamp_one" if t == "short" else t
                for label in data:
                    mode = label.removesuffix("_full")
                    col = task if mode == "choose" else task + "_" + mode
                    part = "full" if label.endswith("_full") else "main"
                    rec = report["panels"][col][part]
                    assert rec["values"].keys() == data[label].keys()
                    self.line(key, label, rec, {k: k for k in data[label]})
            elif k == "digit":
                stage = "all" if fits == 3 else "screen"
                r = self.report(f"inherit_digit/results/{m}_{stage}")["panels"][t]
                for scope in ("questions", "full"):
                    assert r[scope]["values"].keys() == data[scope].keys()
                    self.line(key, scope, r[scope], {k: k for k in data[scope]})
            elif k == "student":
                stage = "all" if fits == 3 else "screen"
                if fits == 1 and self.pilot and "reflected_draft" in data["answers"]:
                    stage = "reverse"
                r = self.report(f"inheritance/{m}_{stage}")["panels"][t]
                for scope in ("answers", "workload"):
                    assert r[scope]["values"].keys() == data[scope].keys(), (
                        scope,
                        set(data[scope]) ^ set(r[scope]["values"]),
                    )
                    self.line(key, scope, r[scope], {k: k for k in data[scope]})
            elif k == "teach":
                for j in range(fits):
                    ref = self.report(f"inheritance/pairs/{m}_{183001+j}")
                    assert (
                        abs(
                            data["population"]["retained"]["fits"][j] * 973 / 100
                            - ref["counts"]["retained"]
                        )
                        < 1e-8
                    )
                    for target, original in [
                        ("population", "all"),
                        ("used", "selected"),
                    ]:
                        stats = ref["measures"][original]
                        for name, v in stats.items():
                            if name == "n":
                                continue
                            assert abs(v - data[target][name]["fits"][j]) < 1e-8, (
                                name,
                                key,
                            )
                            self.pairs += 1
            elif k == "stop":
                r = self.report(f"line_stop/{m}_{fits}")["panels"][t]["results"]
                assert r.keys() == data.keys()
                for scope, stats in r.items():
                    assert stats["values"].keys() == data[scope].keys()
                    self.line(key, scope, stats, {k: k for k in stats["values"]})
            elif k == "trace":
                self.trace(key, m, t)
            elif k == "replay":
                self.replay(key, m, t)
            elif k in ("draft", "word", "whole", "free", "rules"):
                self.extra(key, k, m, t, fits)
            elif k == "stock":
                if not self.pilot:
                    trials = self.report("prose/" + m + "_all")["panels"][t]["effects"][
                        "full"
                    ]
                    self.line(
                        key,
                        "full",
                        trials,
                        dict(solo="alone_yes", both="both_yes"),
                        constant=True,
                    )
            else:
                raise KeyError(key)
        return self


def manuscript():
    docs = list(HERE.glob("*.tex"))
    assert len(docs) > 5
    for f in docs:
        assert not re.search(
            r"(TODO|FIXME|TBD|\\placeholder|\?\?|/home/|/storage/|/scratch/|/tmp/|sbhansali|agent_replay)",
            f.read_text(),
        ), f


if __name__ == "__main__":
    args = ArgumentParser()
    args.add_argument("--pilot", action="store_true")
    opts = args.parse_args()
    checks = Checks(Grades(opts.pilot)).run()
    if not opts.pilot:
        manuscript()
    print(
        "Matched",
        checks.pairs,
        "statistics in",
        len(checks.files),
        "experiment reports.",
    )
