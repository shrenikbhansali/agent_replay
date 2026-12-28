"""Checks over public aggregate receipts. No numerical or model library needed."""

from functools import lru_cache
from hashlib import sha256
import json
from math import isclose, log
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "results/v4"
HIST = "history/"
USED = {}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


@lru_cache(maxsize=None)
def read(key):
    path = DATA / (key + ".json")
    USED[str(path.relative_to(ROOT))] = digest(path)
    return json.loads(path.read_bytes())


def h(key):
    return read(HIST + key)


def near(x, y, tol=1e-9):
    if not isclose(x, y, abs_tol=tol, rel_tol=0.0):
        raise ValueError((x, y))


def top_two(matrix):
    """Two best sums by dynamic programming, independent of the original assignment code."""
    n = len(matrix)
    assert 2 <= n <= 10 and all(len(a) == n for a in matrix)
    states = {0: [(0.0, ())]}
    for row in matrix:
        nexts = {}
        for mask, best in states.items():
            for j, score in enumerate(row):
                bit = 1 << j
                if mask & bit:
                    continue
                bucket = nexts.setdefault(mask | bit, [])
                bucket.extend((x + score, t + (j,)) for x, t in best)
                bucket.sort(reverse=True)
                del bucket[2:]
        states = nexts
    return states[(1 << n) - 1]


def verify_ranks(cell, logarithmic):
    a = cell["scores"]
    for values, key in ((a, "row"), (list(zip(*a)), "column")):
        count = sum(
            row[i] > max(v for j, v in enumerate(row) if i != j) + 1e-11
            for i, row in enumerate(values)
        )
        assert cell[key]["first"] == count
    for tag in ["sum", "log"] if logarithmic else ["sum"]:
        table = a if tag == "sum" else [[log(max(v, 1e-100)) for v in row] for row in a]
        info = cell[tag]
        (first, perm), (second, _) = top_two(table)
        near(first, info["best"])
        near(second, info["second"])
        near(first - second, info["margin"])
        near(sum(v[i] for i, v in enumerate(table)), info["designated"])
        assert info["correct"] == sum(j == i for i, j in enumerate(perm))


def verify_pairs():
    root = "fine/fp16/"
    src = read(root + "sibling_all")
    joint = read(root + "joint_labels")
    bank = read("sibling/enrollment")
    record = read(root + "geometry")
    assert (
        record["scores"]
        == joint["source"]
        == digest(DATA / (root + "sibling_all.json"))
    )
    assert record["checked"] == digest(DATA / (root + "joint_labels.json"))
    assert src["enrollment"] == digest(DATA / "sibling/enrollment.json")
    assert src["precision"] == "fp16" and set(src["inputs"]) == {
        "mean",
        "overall",
        "help",
        "base",
        "prm",
    }
    for p in src["inputs"].values():
        assert p["conversion"]["overflow"] == 0
        for k in ("anchors", "float32"):
            assert p[k]["valid"] and p[k]["count"] == 24
            assert p[k]["maximum"][0] < 0.05 and p[k]["maximum"][1] < 0.30
    for group, code in (("conflict", "opposed"), ("same", "aligned")):
        section = src["panels"][group]["total"]
        geometry = record["results"]["groups"][group]
        v = joint["joint"]["base"]["panels"][code]
        n = bank["stats"]["retained"][group]["eligible"]
        assert n == v["both"]["n"] == geometry["at_least"][0]
        assert all(
            0 <= b <= a for a, b in zip(geometry["at_least"], geometry["at_least"][1:])
        )
        assert v["count"] == geometry["both"] and v["neither"] == geometry["both_wrong"]
        assert v["any_ties"] == geometry["zero"] == 0
        for m in ("mean", "overall"):
            y = section["models"][m]["all"]["accuracy"]["row_mean"]
            near(n * (1 - y if m == "overall" and group == "conflict" else y), v[m])
        near(v["mean"] + v["overall"] - n, v["count"] - v["neither"])
        assert geometry["both"] + geometry["both_wrong"] + geometry["miss_one"] == n
    assert joint["joint"]["base"]["panels"]["all"]["count"] == 13348
    assert joint["joint"]["native"]["panels"]["all"]["count"] == 5905
    assert joint["direction"]["all"] == dict(n=2859, correct=2856, ties=0)
    for k, v in joint["direction"].items():
        near(
            v["correct"] / v["n"],
            src["panels"]["conflict"]["total"]["difference"][k]["accuracy"]["mean"],
        )
    z = record["results"]["review"][3]
    assert joint["detection"]["budget"] == z["review"] == 1348
    assert joint["detection"]["found"] == z["expected_hits"] == 1330
    near(
        joint["detection"]["auc"],
        src["detection"]["total"]["results"]["absolute"]["auc"],
    )
    for k, v in joint["equal_grades"].items():
        for m, r in v.items():
            y = src["panels"][k]["total"]["models"][m]["all"]["accuracy"]
            assert r["n"] == y["rows"]
            near((r["correct"] + r["ties"] / 2) / r["n"], y["row_mean"])


def verify_joint():
    both = h("split_joined")
    assert both["source"] == digest(DATA / "history/split_reversal.json")
    assert both["analysis"] == digest(ROOT / "src/v4/split_checks.py")
    assert both["draws"] == 10000
    old, new = both["oct24"], both["current"]
    for k, z in both["swing"].items():
        if k == "shared_only":
            assert z["shared"] == z["n"] == 201
            near(z["revised_minus_original"], 0)
        else:
            assert z["n"] + z["shared"] == old[k]["n"] + new[k]["n"]
            for x in (old[k], new[k]):
                m = x["estimates"]
                near(
                    m["public"]["win"]["point"] - m["released"]["win"]["point"],
                    m["public_minus_released"]["win"]["point"],
                )
            near(
                z["revised_minus_original"],
                new[k]["estimates"]["public_minus_released"]["win"]["point"]
                - old[k]["estimates"]["public_minus_released"]["win"]["point"],
            )
        assert z["ci95"][0] < z["revised_minus_original"] < z["ci95"][1]
    for k, expected in [
        ("all", 22.34),
        ("no_pair", 18.52),
        ("absent", -2.65),
        ("winner", 27.05),
    ]:
        near(both["swing"][k]["revised_minus_original"], expected, 0.005)

    r = read("runner/fp16")
    enroll = read("runner/enrollment")
    assert r["source"] == digest(DATA / "runner/enrollment.json") and enroll
    assert r["protocol"] == digest(ROOT / "prereg/v4_runner.md")
    assert r["precision"] == "fp16" and r["results"]["draws"] == 10000
    for name, view in r["results"]["views"].items():
        d = view["ordered"]["BD"]["all"]
        assert [r["count"][0][2], r["count"][2][0]] == d["counts"] == [356, 323]
        assert d["n"] == sum(d["counts"]) == d["groups"] == 679
        for key in (
            "BC",
            "all_correct",
            "remove_correct",
            "remove_worst",
            "best_to_fallback",
        ):
            for side in ("first", "second", "difference"):
                near(
                    d[side][key]["mean"],
                    sum(x[side][key]["mean"] for x in d["by_cell"].values()) / 2,
                )
            near(
                d["first"][key]["mean"] - d["second"][key]["mean"],
                d["difference"][key]["mean"],
            )
        for side in ("first", "second", "difference"):
            m = d[side]
            near(
                m["best_to_fallback"]["mean"],
                m["remove_correct"]["mean"] - m["all_correct"]["mean"],
            )
        if name == "gain":
            assert d["passed"] and not d["equivalent_top"] and not d["below_half"]
            assert d["difference"]["BC"]["ci95"][1] < 0
            assert d["difference"]["all_correct"]["ci95"][0] > 0
            assert d["difference"]["remove_correct"]["ci95"][1] < 0
            near(d["difference"]["best_to_fallback"]["mean"] * 100, -39.05, 0.005)


def verify_versions():
    split = h("split_reversal")
    for name, sig in split["pins"].items():
        h(name)
        assert digest(DATA / "history" / (name + ".json")) == sig
    assert digest(DATA / "history/files.json") == split["data"]
    original = h("negative_main_3")["panels"]
    strict = h("policy")["panels"]["strict"]["counts"]
    exact = h("overlap")["overlap"]["exact"]
    tests = split["groups"]
    names = ("oct24", "current")
    for t, other in (names, names[::-1]):
        data = split["check"]["files"][t]

        def overlap(against):
            return exact[against][t + "_test"]["counts"]["questions"]

        assert overlap(t + "_train") == data["own_overlap"]
        assert overlap(other + "_train") == data["distinct_train_overlap"]
        assert overlap(other + "_test") == split["check"]["common_raw"]
        n = tests["all"][t]["n"]
        assert data["strict_unique"] - data["duplicate_answer"] == n
        assert tests["cross"][t]["n"] + tests["clean"][t]["n"] == n
        assert data["absent_ws"] == data["absent_exact"] == tests["clean"][t]["n"]
        for value in tests.values():
            z = value[t]
            pub, fit, margin = (
                z["estimates"][k]
                for k in ("public", "released", "public_minus_released")
            )
            for j, k in enumerate(split["columns"]):
                near(sum(f[j] for f in z["fits"]) / 3, fit[k]["point"])
                near(pub[k]["point"] - fit[k]["point"], margin[k]["point"])
        for model in ("public", "released"):
            total = tests["all"][t]["estimates"][model]["win"]["point"]
            near(
                total,
                sum(
                    tests[g][t]["n"] * tests[g][t]["estimates"][model]["win"]["point"]
                    for g in ("clean", "cross")
                )
                / n,
            )
            if t == "oct24":
                near(
                    total,
                    original["original"]["strict"]["estimates"][model]["win"]["point"],
                )
            else:
                # Deleting an identical-answer pair can only remove 0..1 wins.
                extra = (
                    strict["all"][model]["reward"]["point"] * strict["all"]["n"]
                    - n * total
                )
                assert 0 <= extra <= 100 * data["duplicate_answer"]
    for group in tests.values():
        a, b = [
            group[t]["estimates"]["public_minus_released"]["win"]["point"]
            for t in names
        ]
        near(b - a, group["change"])
    assert (
        sum(split["check"]["kind"].values()) == split["check"]["common_strict"] == 201
    )
    removal = h("split_current")
    assert digest(DATA / "history/split_reversal.json") == removal["source"]
    revised = removal["current"]
    for key, left, right in [
        ("all", "unchanged", "no_ordered"),
        ("no_ordered", "reversed", "no_pair"),
        ("no_pair", "winner", "other absent"),
    ]:
        cell = revised[key]
        parts = [revised[k] for k in (left + " " + right).split()]
        assert cell["n"] == sum(x["n"] for x in parts)
        for model, cols in cell["estimates"].items():
            for metric, value in cols.items():
                near(
                    value["point"],
                    sum(x["estimates"][model][metric]["point"] * x["n"] for x in parts)
                    / cell["n"],
                )
    for key, group in (("all", "all"), ("absent", "clean"), ("all_uncut", "unclipped")):
        check = tests[group]["current"]
        assert check["n"] == revised[key]["n"]
        for model in ("public", "released"):
            near(
                check["estimates"][model]["win"]["point"],
                revised[key]["estimates"][model]["win"]["point"],
            )
    for k, n, delta in [
        ("no_pair", 1191, 8.26),
        ("winner", 929, 12.56),
        ("winner_strict", 883, 12.08),
    ]:
        assert revised[k]["n"] == n
        near(
            revised[k]["estimates"]["public_minus_released"]["win"]["point"],
            delta,
            0.005,
        )

    flips = original["reversal"]
    assert flips["strict_all"]["n"] == flips["strict"]["n"] == 225
    assert (
        flips["strict_fix"]["n"] == 221 and flips["strict_all"]["public_count"] == 212
    )
    near(flips["strict_all"]["estimates"]["released"]["win"]["point"], 100 * 8 / 225)
    assert flips["strict_all_unclipped"]["n"] == 154


def verify_pool():
    doc = read("fine/fp16/review_budget")
    folder = DATA / "fine/fp16"
    assert doc["inputs"] == digest(folder / "sibling_all.json")
    assert doc["standalone"] == digest(ROOT / "demo/preference/review.py")
    assert doc["protocol"] == digest(ROOT / "prereg/v4_review_budget.md")
    assert doc["code_sha"] == digest(ROOT / "src/v4/review_budget.py")
    panels = doc["panels"]
    small, wide = panels["shared"], panels["wide"]
    assert small["pairs"] == 13479 and wide["pairs"] == 24963
    assert wide["pairs"] == small["pairs"] + wide["omissions"]
    assert wide["prompts"] == 20069 and wide["unused"] == 4016
    for model, first in small["views"].items():
        broad = wide["views"][model]
        for z in first, broad:
            p = z["operating"]
            assert p["hits"] + p["shared_false"] + p["extra_hits"] == p["flagged"]
            near(p["precision"], p["hits"] / p["flagged"])
            near(p["sensitivity"], p["hits"] / 2859)
            near(p["false_rate"], (p["flagged"] - p["hits"]) / (z["rows"] - 2859))
            if model != "difference":
                assert p["flagged"] == z["positive"]["flagged"]
                near(p["precision"], z["positive"]["precision"])
            for k, x in z["budgets"].items():
                near(x["precision"], x["expected"] / int(k))
                near(x["recall"], x["expected"] / 2859)
            for prior, prob in zip(doc["rates"], p["prior_precision"]):
                near(
                    prob,
                    prior
                    * p["sensitivity"]
                    / (prior * p["sensitivity"] + (1 - prior) * p["false_rate"]),
                )
        assert first["operating"]["hits"] == broad["operating"]["hits"]
    assert small["views"]["difference"]["operating"]["flagged"] == 1348
    assert wide["views"]["base"]["operating"]["extra_hits"] == 3526
    assert wide["views"]["base"]["budgets"]["1348"]["expected"] == 1262


def verify_cross_scale():
    same = h("second")["results"]
    assert [
        same[k]["mixed"]["row"]["first"] for k in ("change_fork", "change_tail")
    ] == [6, 11]
    doc = h("wide/matrix")
    verify = h("wide/independent")
    assert verify["record"] == digest(DATA / "history/wide/matrix.json")
    names = doc["roster"]["complete"]
    counts = doc["blocks"]["complete"]
    assert len(names) == len(set(names)) == 10
    for group, info in verify["checks"].items():
        cell = doc["blocks"][group]["all"]
        verify_ranks(cell, True)
        for k in ("row", "column"):
            assert cell[k]["first"] == info[k]
        assert info["assigned"] == cell["log"]["correct"]
        near(info["gap"], cell["log"]["margin"])
    for k in [
        "first",
        "later",
        "suffix",
        "unordered",
        "random",
        "unsigned",
        "longer",
        "sft",
        "dpo",
    ]:
        verify_ranks(counts[k], True)
    for i, model in enumerate(names):
        suffix = "_llama" if model in doc["roster"]["llama"] else "_olmo"
        stats = h("wide/stats/" + model + suffix)
        assert stats["tag"] == model and stats["manifest"] == doc["manifest"]
        a = dict(zip(stats["labels"], stats["counts"], strict=True))
        both = stats["rows"][stats["labels"].index("first")]
        assert all(0 <= both - a["first"][j] <= stats["filtered"][j] for j in range(2))
        assert all(a["suffix"][j] == a["first"][j] + a["later"][j] for j in range(2))
        rc = h("wide/confirm/" + model)
        assert rc["original"] == doc["policies"][model] and rc["worst"] < 1e-13
        for j, col in enumerate(names):
            near(rc["values"][col], counts["all"]["scores"][i][j], 1e-13)
        for key in ("all", "first"):
            row = counts[key]["scores"][i]
            rank = 1 + sum(x > row[i] + 1e-11 for x in row)
            assert rank == counts[key]["row"]["ranks"][model]["rank"]
    other = doc["extra"]["all"]
    assert other["ranking"] == verify["extra"]
    assert verify["extra"] == sorted(names, key=other["scores"].get, reverse=True)
    assert other["instruct"] == 1
    panel = h("wide/unigram")["panels"]["all"]
    assert panel["names"] == names
    signed = panel["statistics"]["log"]
    verify_ranks(signed, False)
    assert (
        sum(r[i] > 0 for i, r in enumerate(signed["scores"])) == signed["positive"] == 8
    )
    assert [counts[k]["row"]["first"] for k in ("all", "first", "random")] == [5, 8, 0]


def verify():
    verify_pairs()
    verify_versions()
    verify_joint()
    verify_pool()
    verify_cross_scale()
    sums = h("orientation")
    main = sums["reports"]["standalone"]
    o = main["distinct"]
    assert sum(main["join"].values()) == main["rows"]["records"] == 9270
    assert o["chosen_min"]["n"] == sums["sql"]["n"] == 8123
    assert o["four"] == dict(tie=955, lower=7168) and sums["sql"]["higher"] == 0
    for part in ("lower", "tie"):
        assert o["four"][part] == sums["sql"][part]
    assert o["dominance_four"]["rejected_strict"] == 1478
    assert sum(o["helpfulness"].values()) == 8123 and o["helpfulness"]["lower"] == 5556
    for key in ("earlier", "mixture"):
        assert sums["reports"][key]["distinct"]["four"] == o["four"]
    assert sums["reports"]["columbia-train"]["distinct"]["four"]["higher"] == 7202

    seven = h("head_readout")
    ten = h("second")
    assert ten["first"] == digest(DATA / "history/head_readout.json")
    assert (
        len(ten["new"]) == 10
        and len(ten["original"]) == 7
        and not set(ten["new"]) & set(ten["original"])
    )
    scores = seven["panels"]["change_tail"]
    assert scores["assignment"]["sum"]["at_least"] == 1
    assert abs(scores["correlations"]["help"]["help"] - 0.1846) < 0.0001
    prior = h("head_confirm")
    assert prior["input_file"] == ten["first"]
    for key, method in ten["results"].items():
        verify_ranks(method["new"], True)
    for method in ten["signed"].values():
        verify_ranks(method, False)
    independent = h("second_independent")
    for key in ("common", "selective"):
        z = ten["signed"][key]
        check = independent["checks"][key]
        assert (
            check["row"]
            == z["row"]["first"]
            == check["col"]
            == z["column"]["first"]
            == 10
        )
        assert check["raw"][0] == z["sum"]["correct"] == 10
        near(z["sum"]["best"], check["raw"][1], tol=2e-6)
    for a, b in [("raw", "sum"), ("log", "log")]:
        c = independent["checks"]["new"][a]
        z = ten["results"]["change_tail"]["new"][b]
        assert z["correct"] == c[0]
        near(z["best"], c[1], 2e-6)
        near(z["second"], c[2], 2e-6)
    mixed = h("unmatched")["panels"]
    assert mixed["all"]["mixed"]["matches"]["provisional"]["row"]["first"] == 17
    assert mixed["tail"]["mixed"]["matches"]["provisional"]["row"]["first"] == 16

    choices = h("choices_full")["panels"]
    for k in ten["original"]:
        y = choices[k]["transfer"]["tail_primary"]["models"][k]["all"]["accuracy"]
        assert y["n"] == seven["exposure"][k]["counts"]["rows"]
    conflict = h("conflict")["panels"]["reverse_mean_overall"]["score"]
    for subset, n in (("all", 2872), ("near", 375)):
        assert conflict["tail"]["interaction"][subset]["accuracy"]["n"] == n
        assert conflict["length"]["longer"][subset]["accuracy"]["n"] == n
    for k, p in h("omitted")["panels"].items():
        assert p["score"]["tail"]["models"][k.split("_")[0]]["all"]["accuracy"]["n"] > 0
    z = h("negative_main_3")["panels"]["exchange_train_train"]["all_seeds"]
    zs = h("zephyr_trace")["panels"]["exchange_train_train"]["scores"]
    assert z["n"] == zs["change"]["all"]["accuracy"]["n"] == 6954
    near(100 * z["public_count"] / z["n"], z["estimates"]["public"]["win"]["point"])

    records = read("public_orientation/public_prm_mean_overall")["panels"]
    initial = read("public_orientation/public_main")["panels"]
    multi = read("fine/bf16/independent_orientation")
    fine = read("fine/fp16/orientation_help")
    for key, rec in initial.items():
        for sub in ("all", "near"):
            if sub in rec:
                assert (
                    rec[sub]["total"]["relative"]["help"]
                    == records[key][sub]["total"]["relative"]["help"]
                )
        old = rec["all"]["total"]["relative"]["help"]
        new = fine["panels"][key]["all"]["total"]["relative"]["help"]
        for n in ("rows", "prompts"):
            assert old["orientation"][n] == new["orientation"][n]
        if key in multi["counts"]:
            near(old["orientation"]["mean"], multi["counts"][key]["mean"])
            assert old["positive"] == multi["counts"][key]["above"]
    for r in fine["inputs"].values():
        assert r["conversion"]["overflow"] == 0
        for tag in ("anchors", "float32"):
            check = r[tag]
            assert check["count"] == 24 and check["valid"]
            assert check["maximum"][0] < 0.05 and check["maximum"][1] < 0.30
    assert initial["inverted"]["all"]["total"]["relative"]["help"]["positive"] == 6826
    assert (
        fine["panels"]["inverted"]["all"]["total"]["relative"]["help"]["positive"]
        == 6831
    )

    lists = read("lists/tulu_bf16_1")
    report = lists["panels"]
    assert report["complete"]["prompts"] == 406
    for k, v in lists["links"].items():
        assert v == records["valid"]["all"]["total"]["relative"][k]["orientation"]
    for k in range(1, 5):
        p = report["four_" + str(k)]
        assert p["prompts"] == 317
        for key, row in p["methods"].items():
            y = row["means"]
            near(y[0], sum(y[4:8]))
            assert all(0 <= t <= 1 for t in y[1:4])
            if key != "uniform":
                gap = p["minus_uniform"][key]
                near(y[0] - p["methods"]["uniform"]["means"][0], gap["means"][0])
                if k == 1:
                    near(gap["means"][0], 0.0)
                near(gap["means"][0], sum(g[0] for g in gap["ci95"]) / 2)
            assert y[0] >= p["methods"]["floor"]["means"][0] - 1e-8
            assert y[0] <= p["methods"]["oracle"]["means"][0] + 1e-8
        near(
            p["methods"]["uniform"]["means"][0],
            report["four_1"]["methods"]["uniform"]["means"][0],
        )
    print(
        "Matched assignment, direction, selection and precision checks across",
        len(USED),
        "records.",
    )


if __name__ == "__main__":
    verify()
