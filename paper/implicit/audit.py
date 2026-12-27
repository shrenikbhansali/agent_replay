"""Numerical checks on aggregate evidence. Never loads text, checkpoints or private runs."""

from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
V4 = ROOT / "results/v4"
RAW = ROOT / "results/oral"
SUB = V4 / "hidden"


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def read(name):
    return json.loads((SUB / (name + ".json")).read_bytes())


def original(folder):
    p = RAW / folder
    check = json.loads((p / "checked.json").read_bytes())
    assert check["verified"] and check["summary_sha256"] == digest(p / "summary.json")
    return json.loads((p / "summary.json").read_bytes())


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-7)


def protocol(x, key, name):
    assert digest(ROOT / "prereg" / ("v4_" + name + ".md")) == x[key]


def flows():
    # Verify pair-level forecasts and losses directly from the released matrices.
    import sys

    sys.path.insert(0, str(ROOT / "src"))
    from tiebench import credit_graph as cg

    inputs = read("graphs")
    freeze = read("graph_forecast")
    data = read("graph_test/zs_archive_3")
    protocol(freeze, "plan", "credit_flow")
    assert data["lock"] == digest(SUB / "graph_forecast.json")
    assert freeze["graph"] == digest(SUB / "graphs.json")
    assert freeze["forecast"] == digest(Path(cg.__file__))
    raw = freeze["vectors"]["archive"]
    for name, mat in inputs["graphs"].items():
        for key, array in cg.forecast(*mat).items():
            close(freeze["vectors"][name][key], array)
    for k, scores in raw.items():
        close(
            np.mean([v[k] for name, v in freeze["vectors"].items() if name.startswith("archive_")], 0),
            scores,
        )
    for task, panel in data["panels"].items():
        ix = [inputs["roster"].index(g) for g in panel["roster"]]
        y = np.array(panel["actual"][0])
        count = np.array(panel["counts"])
        assert count.sum() == panel["n"] == dict(strict=1683, ties=266)[task]
        u, v = np.array(panel["edges"]).T
        for name, pred in raw.items():
            z = np.asarray(pred)[ix]
            for key, a in [(name, 1.0)] + (
                [] if name == "zero" else [("cal_" + name, freeze["slopes"][name])]
            ):
                x = a * (z[u] - z[v])
                summary = panel["metrics"][key]
                close(np.average(np.abs(x - y), weights=count), summary["mae"])
                close(50 + 50 * np.average(np.sign(x * y), weights=count), summary["sign"])
                close(1 - np.sum(count * (x - y) ** 2) / np.sum(count * y**2), summary["relative"])


def versions():
    root = V4 / "history"
    get = lambda k: json.loads((root / (k + ".json")).read_bytes())
    pin = lambda k: digest(root / (k + ".json"))
    policy, extra, overlap, weights, panel = map(
        get, ["policy", "balance", "overlap", "weights", "negative_panel"]
    )
    protocol(overlap, "plan", "version_check")
    protocol(panel["lock"], "protocol", "negative_credit")
    assert policy["prior"] == overlap["plan"]
    assert overlap["manifest"] == weights["manifest"] == panel["lock"]["old"] == pin("files")
    assert policy["legacy"] == panel["lock"]["legacy"] == pin("overlap")
    assert extra["policy"] == pin("policy") and policy["weights"] == pin("weights")
    for k, m in weights["status"].items():
        assert m["match"] and m["shards"] == len(get("files")["models"][k]["weights"])
    old = overlap["overlap"]["exact"]["oct24_train"]
    assert old["current_test"] == overlap["overlap"]["exact"]["oct27_train"]["current_test"]
    assert [old["current_test"]["counts"][k] for k in ["questions", "chosen", "both", "reverse"]] == [
        1761,
        1701,
        564,
        8,
    ]
    for k in ("oct24_train", "oct24_test"):
        z = overlap["replay"][k]
        a = np.asarray(z["positions"]["all"])
        assert a[0, 2] + a[1:, 0].sum() == a.sum() == z["states"]["exact"]
        b = np.asarray(z["positions"]["ties"])
        assert b[0, 2] == b.sum() == z["counts"]["ties_n"]
    for k, z in panel["finite"].items():
        assert z["eligible"] == z["reasons"]["ok"] and sum(z["reasons"].values()) == z["n"]
        for key, x in z["negative"].items():
            close(sum(x["shares"].values()), 1)
            close(sum(x["positions"]), 1)
            close(x["expected_ties"] * 100 / z["eligible"], x["tie_pct"])
            ref = z["negative"]["uniform"]["shares"]
            close(sum(abs(x["shares"][g] - y) for g, y in ref.items()) / 2, x["tv_uniform"])
        a, b = [z["negative"][u] for u in ("grade_matched", "observed")]
        close([a["score"], a["tie_pct"]], [b["score"], b["tie_pct"]])
        if k.startswith("oct24"):
            assert z["negative"]["historical"] == b
    for k, z in policy["panels"].items():
        x = z["counts"]
        assert x["seen"]["n"] + x["absent"]["n"] == x["all"]["n"]
        for a in ("public", "released", "paired", "public_minus_released"):
            prob = lambda s: x[s][a]["reward"]["point"]
            close(sum(x[s]["n"] * prob(s) for s in ("seen", "absent")), x["all"]["n"] * prob("all"))
            close(
                prob("seen") - prob("absent"),
                z["differences"]["seen_minus_absent"][a]["reward"]["point"],
            )
        f = extra["panels"][k]["found"]["standardized"]
        close(
            sum(
                (r["train"] + r["test"]) * (r["train_rate"]["public"] - r["test_rate"]["public"])
                for r in f["corpora"].values()
            )
            / f["total"],
            f["estimate"]["public"]["value"],
        )
    print("Verified historical joins, negative counterfactuals, weight pins and score partitions")


def outside():
    en = read("external_lock")
    test = read("external_3s_controls")
    lex = read("lexical_external")
    rank = read("../order/zs/rank_3s_ctrl")
    gen = read("../free/zs/natural_3s")
    rules = read("generation_lock")
    protocol(en, "protocol", "hidden_external")
    protocol(rank, "protocol", "external_rank")
    protocol(rules, "protocol", "anonymous_generation")
    assert test["lock"] == rules["prior"] == digest(SUB / "external_lock.json")
    assert gen["design"] == digest(SUB / "generation_lock.json")
    assert test["seeds"] == [131601, 131602, 131603]
    assert en["common_prompts"] == 1
    for task, n, groups, k in (("arena", 5800, 5600, 9), ("alpaca", 43780, 796, 11)):
        frame = test["frames"][task]
        b = rank["panels"][task]
        i = en["panels"][task]
        assert n == b["n"] == i["pairs"]
        assert groups == b["stats"]["prompts"] == i["prompts"]
        assert i["h4_test_prompts"] == 1
        if task == "alpaca":
            assert n == groups * (k * (k - 1) // 2)
        assert len(b["roster"]) == k and b["stats"]["connected"] == 10000
        ex = np.array(b["exposure"])
        for c in [*b["per_fit"], b["main"], *b["sensitivity"].values()]:
            if not c["connected"]:
                continue
            y = np.array(c["score"])
            close(y.mean(), 0)
            close(
                sum(
                    0.5 + 0.5 * np.sign(y[g] - y[h]) * np.sign(ex[g] - ex[h])
                    for g, h in combinations(range(k), 2)
                ),
                c["correct"],
            )
            assert c["pairs"] == k * (k - 1) // 2
        assert (
            b["strong"] and b["main"]["rate"] >= 75 and b["stats"]["ci975"][0] > b["main"]["pairs"] / 2
        )
        d = frame["differences"]
        z = d["higher_all"]
        assert (n, groups) == (z["n"], z["groups"])
        assert min(z["per_seed"]) > 0 and z["point"] >= 2 and z["ci975"][0] > 0
        for t in d.values():
            close(t["point"], np.mean(t["per_seed"]))
        p = frame["point"]["all"]
        close(p["released"]["reward"] - p["reversed"]["reward"], z["point"])
        for arm in ("random", "tie_aware"):
            close(d["released_minus_" + arm]["point"] + d[arm + "_minus_reversed"]["point"], z["point"])
            close(d["released_minus_" + arm]["point"], p["released"]["reward"] - p[arm]["reward"])
        l = lex["panels"][task]
        close(l["contrasts"]["exposure"]["point"], z["point"])
        close(
            l["contrasts"]["lexical_minus_length"]["point"],
            l["contrasts"]["lexical"]["point"] - l["contrasts"]["length"]["point"],
        )
        assert l["concordance"]["lexical"]["total"] == 3 * n
        if task == "arena":
            z = d["human_strict"]
            assert z["n"] == 3957 and z["n"] + d["higher_human_tie"]["n"] == n
            p = frame["point"]["strict"]
            close(p["released"]["agreement"] - p["reversed"]["agreement"], z["point"])
            close(
                z["point"] * z["n"],
                sum(
                    d["human_user_" + sign]["point"] * d["human_user_" + sign]["n"]
                    for sign in ("high", "low")
                ),
            )
    for task, groups in (("ifeval", 285), ("alpaca", 796)):
        v = gen["panels"][task]
        d = v["results"]
        assert d["identify"]["n"] == 3 * groups and d["identify"]["groups"] == groups
        for key, null in [("identify", 50), ("length", 0)]:
            assert v["decision"][key] and d[key]["ci975"][0] > null
            assert min(d[key]["per_fit"]) > null
        for key in ["identify", "length", "longer", "over_longer", "limit", "words"]:
            close(d[key]["point"], np.mean(d[key]["per_fit"]))
        close(d["identify"]["point"] - d["longer"]["point"], d["over_longer"]["point"])
    print("Verified locked enrollments, external margins, rankings, human votes and fresh generation")


def correction():
    spec = (
        ("archive_3", {"strict": 1687, "ties": 267}),
        ("external_random_3", {"arena": 5800, "alpaca": 43780}),
    )
    for name, counts in spec:
        a = read("../neutral/" + name)
        b = read("../neutral/offset_" + name)
        protocol(a, "protocol", "counterfactual_score")
        protocol(b, "plan", "offset_limit")
        assert a["forecast"] == digest(SUB / "graph_forecast.json")
        assert b["prior"] == digest(V4 / "neutral/archive_3.json")
        assert a["cases"] == b["cases"] and a["n"] == b["n"] == 3
        assert a["implementation"] == digest(ROOT / "src/v4/counterfactual_score.py")
        assert b["analysis"] == digest(ROOT / "src/v4/report_offsets.py")
        for task, n in counts.items():
            stats = a["panels"][task]
            assert stats["n"] == n
            for arm in ("released", "reversed"):
                stats0, stats1 = (stats["level"][arm][method] for method in ("zero", "linear"))
                for key in ("distance", "disagree", "divergence", "square", "favor"):
                    before, after = [q[key]["point"] for q in (stats0, stats1)]
                    close(after - before, stats["change"][arm + "_" + key]["point"])
                    close(after, np.mean(stats1[key]["per_seed"]))
                close(
                    stats1["disagree"]["point"] - stats0["disagree"]["point"],
                    stats1["induced"]["point"] - stats1["repaired"]["point"],
                )
                if stats["graded"]:
                    close(
                        stats1["agreement"]["point"] - stats0["agreement"]["point"],
                        stats["change"][arm + "_accuracy"]["point"],
                    )
            for goal in ("reconcile", "to_soft", "reverse_soft", "random_soft"):
                y = b["panels"][task][goal]
                total = y["unrestricted"]
                assert total["n"] == 3 * n and y["mean"]["n"] == n
                assert total["minimum"] <= y["shared"]["minimum"]
                assert y["stable_mean"]["n"] * 3 == y["stable"]["n"]
                assert y["stable_mean"]["before"] * 3 == y["stable"]["before"]
                assert y["tol0.05"]["minimum"] <= y["tol0.01"]["minimum"] <= total["minimum"]
                for k in ("minimum", "before", "protected", "n"):
                    assert total[k] == sum(v[k] for v in y["by_seed"])
                for v in [*y["by_seed"], *(z for k, z in y.items() if k != "by_seed")]:
                    assert v["minimum"] <= v["protected"] <= v["before"] <= v["n"]
                    # Every chain covers its own length and can save at most one.
                    assert sum(int(j) * c for j, c in v["families"].items()) == v["n"]
                    assert sum(v["families"].values()) == v["n"] - v["minimum"]
                    if "one" in v:
                        assert v["minimum"] <= v["one"]["minimum"] <= v["before"]
            if task in ("arena", "alpaca"):
                assert stats["change"]["released_disagree"]["ci95"][0] > 0
                assert stats["change"]["released_distance"]["ci95"][0] > 0
    print("Verified score corrections, task changes, and disjoint interval counts")


def reproducible():
    x = read("../neutral/variation_archive")
    protocol(x, "lock", "residual_order")
    assert x["lexical"] == digest(SUB / "lexical_lock.json")
    assert x["receipts"] == read("../neutral/archive_3")["cases"]
    assert x["programs"] == [
        digest(ROOT / ("src/v4/" + k + ".py"))
        for k in ("counterfactual_score", "uf_lexical", "response_variation")
    ]
    for task, z in x["panels"].items():
        for by in z["effects"].values():
            assert by["all"]["n"] == {"strict": 1687, "ties": 267}[task]
            for series in by.values():
                c = series["components"]
                for v in c.values():
                    close(np.mean(v["cross"]), v["average_cross"])
                    close(np.mean(v["power"]), v["average_power"])
                    if c["total"]["average_cross"] > 0:
                        close(v["average_cross"] / c["total"]["average_cross"], v["fraction"])
                    else:
                        assert v["fraction"] is None
                for field in ("cross", "power"):
                    s = {key: np.asarray(v[field]) for key, v in c.items()}
                    close(s["source"] + s["extra_pair"], s["any_pair"])
                    close(s["any_pair"] + s["within"], s["total"])
                    for k in ("lexical", "length", "joint"):
                        close(s[k] + s[k + "_residual"], s["within"])
    s = x["panels"]["strict"]["effects"]["priority"]["all"]["components"]
    assert round(100 * s["within"]["fraction"], 1) == 64.7
    assert round(100 * s["joint_residual"]["fraction"], 1) == 62.7
    assert min(s["within"]["separate"]) > 0.61
    print("Verified source and within-pair projections, cross-products and residuals")

def inspect():
    reproducible()
    correction()
    outside()
    versions()
    flows()
    e = original("e15_zephyr_h4_dpo")
    b = original("e12_dataset_audit")["ultrafeedback_h4"]
    h = read("../hidden_preference")
    a = read("source_effect")
    s = read("source_alignment")
    q = read("training_sources")
    c = read("thresholds")
    g = read("generation")
    t = read("generation_sensitivity")
    r = read("source_rank")
    l = read("lexical_h4")
    end = read("end_marker")
    for x, key, name in [
        (h, "plan", "hidden_preference"),
        (a, "plan", "hidden_source"),
        (r, "protocol", "source_recovery"),
        (c, "protocol", "reference_curve"),
        (g, "protocol", "hidden_generation"),
        (t, "pre", "generation_sensitivity"),
    ]:
        protocol(x, key, name)
    assert (
        h["source"]
        == r["source"]
        == c["history"]
        == g["history"]
        == end["history"]
        == digest(RAW / "e15_zephyr_h4_dpo/summary.json")
    )
    assert (
        a["alignment"]
        == c["alignment"]
        == q["inputs"]
        == r["inputs"]
        == digest(SUB / "source_alignment.json")
    )
    assert l["lock"] == g["weights"] == digest(SUB / "lexical_lock.json")
    assert t["previous"] == digest(SUB / "generation.json")
    assert a["prior"] == digest(V4 / "hidden_preference.json")
    m = e["data_manifest"]
    assert m["n_train_raw_rows"] == m["n_train_strict"] + m["n_train_equal_score_total"] == 61135
    assert m["n_train_total_kept"] == m["n_train_raw_rows"] - m["n_train_ident_ties_excluded"] == 61038
    for history in h["history"].values():
        assert history["n_ties_consumed"] + history["n_strict_consumed"] == 1907 * 32
    assert (
        q["aligned"]
        == sum(
            x["chosen"]
            for x in b["h4_train_prefs"]["dpo_equal_score_pairs"]["per_model_equal_score_net"].values()
        )
        == 7289
    )
    assert (
        q["unique_earlier"]
        == q["unique_exact_distinct"]
        == sum(q["chosen"].values())
        == sum(q["rejected"].values())
        == 7185
    )
    ex = s["exposure"]

    def exact(g):
        w = q["chosen"].get(g, 0)
        b = q["rejected"].get(g, 0)
        return (w - b) / (w + b)

    assert sorted(ex, key=ex.get) == sorted(ex, key=exact)
    for key, panel in h["results"].items():
        main = panel["all"]
        for k, v in main["means"]["released"].items():
            if k not in main["contrast"]:
                continue
            z = main["contrast"][k]
            close(z["point"], v - main["means"]["reversed"][k])
            close(z["point"], np.mean(z["per_seed"]))
    # E1.5 required all four comparisons to pass on BOTH primary margins.
    for metric, stat in e["holm_primary_t270"].items():
        assert all((value < 0.01) == (metric == "t270_sum_margin_diff") for value in stat.values())
    u = a["records"]["strict"]["unique"]
    f = u["effect"]
    ne, nl = u["n_early"], u["n_late"]
    assert ne + nl == s["summary"]["strict"]["counts"]["unique"] == 1687
    for k in f["better_first"]:
        early, late = [np.array(f[j][k]["per_seed"]) for j in ("better_first", "better_last")]
        close((early - late) / 2, f["balanced_early"][k]["per_seed"])
        close((early * ne + late * nl) / (ne + nl), f["overall"][k]["per_seed"])
    total = 0
    for k, name, n, i in (("early", "better_first", ne, 0), ("late", "better_last", nl, 1)):
        z = u["flips"][k]
        assert not sum(z["half"])
        p = np.array(z["to_correct"])
        w = np.array(z["to_incorrect"])
        total += sum(p + w)
        close(100 * (p - w) / n, f[name]["reward_win"]["per_seed"])
        close(
            u["accuracy"]["released"][i] - u["accuracy"]["reversed"][i], f[name]["reward_win"]["point"]
        )
    assert total == l["panels"]["strict"]["concordance"]["exposure"]["changes"] == 546
    for task, panel in c["panels"].items():
        for typ, d in panel.items():
            z = {k: np.asarray(v) for k, v in d["curve"].items()}
            close(z["alpha"], np.arange(201) / 100)
            close(z["affected"], z["toward"] + z["away"])
            close(z["net"], z["toward"] - z["away"])
            close(z["net"], z["released"] - z["reversed"])
            if task == "strict" and typ == "sequence":
                close(z["net"][100], u["earlier"]["point"])
                close(z["affected"][100], 100 * total / (3 * (ne + nl)))
    for name, d in r["results"].items():
        ids = d["roster"]
        assert len(set(ids)) == len(ids)
        close(d["exposure"], [ex[k] for k in ids])
        close(sum(d["count"]), 2 * d["main"]["n"])
        x = np.array(d["exposure"])
        for entry in [d["main"], *d["comparisons"].values()]:
            if not entry["connected"]:
                continue
            y = np.array(entry["score"])
            close(y.mean(), 0)
            win = sum(
                0.5 + 0.5 * np.sign(y[i] - y[j]) * np.sign(x[i] - x[j])
                for i, j in combinations(range(len(ids)), 2)
            )
            close(win, entry["correct"])
            close(2 * win / entry["pairs"] - 1, entry["tau"])
        if name != "core":
            assert "held_pairs" not in d
            continue
        loo = d["held_pairs"]
        close(1 - loo["mse"] / loo["zero"], loo["fraction"])
        close(
            sum(
                0.5 + 0.5 * np.sign(fit) * np.sign(x[i] - x[j])
                for i, j, fit in loo["direct"]
                if fit is not None
            ),
            loo["concordant"],
        )
    assert g["prompts"] == 256 and g["overlap"] == 0
    assert sum(q["changed_grades"] for q in g["arms"].values()) == 69
    for what, mult, stat in [("length", 1, "difference_length"), ("strict", 100, "strict_change")]:
        a, b = [g["arms"][k][what] for k in ("released", "reversed")]
        close(mult * (a - b), g["contrasts"][stat]["point"])
    assert t["stats"]["equal_length"]["n"] == t["stats"]["cap128"]["n"] == 768
    assert end["all"]["different"] == 479
    print(
        "Verified original gate, treatments, rates, contrasts, 804 thresholds, orderings and generation checks"
    )


if __name__ == "__main__":
    inspect()
