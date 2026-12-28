"""Recalculate comparisons from aggregate records alone. No training archive access."""

from hashlib import sha256
import json
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def read(path):
    return json.loads((ROOT / path).read_bytes())


def digest(path):
    return sha256((ROOT / path).read_bytes()).hexdigest()


def report(path):
    return read(f"results/v4/{path}.json")


def close(x, y, atol=1.0e-7):
    np.testing.assert_allclose(x, y, rtol=0, atol=atol)


def verifyrec(x, n):
    if isinstance(x, dict):
        if "point" in x and "per_seed" in x:
            close(mean(x["per_seed"]), x["point"])
            if "counts" in x:
                close(100 * np.array(x["counts"]) / n, x["per_seed"])
                assert x["any_seed"] <= min(n, sum(x["counts"])) and x["all_seeds"] <= min(x["counts"])
            if "simultaneous6" in x:
                a, d = x["simultaneous6"]
                b, c = x["ci95"]
                assert a <= b <= c <= d
        else:
            for v in x.values():
                verifyrec(v, n)


def orderidentity():
    for a, b, c, d in product((0, 1), repeat=4):
        for p in np.arange(0, 1.01, 0.125):
            benchmark = max(p * a + (1 - p) * c, p * b + (1 - p) * d)
            personal = p * max(a, b) + (1 - p) * max(c, d)
            close(personal - benchmark, min(p, 1 - p) * int((a - b) * (c - d) == -1))


def extension():
    # Cross-check the surviving archived summaries independently.
    p = "results/oral/e24_e25_nonpos_dose/"
    for r in ("qwen3", "o37"):
        names = read(p + "summary_src_model.json")["by_model"][r]
        a, b, c = [
            np.array(names[k]["per_seed"]) for k in ("D_src_tag0_pp", "D_src_tag1_pp", "Delta_src_pp")
        ]
        close(c, (a - b) / 2)
        assert min(a) > 0 and max(b) < 0 and len(c) == 3
        assert all(-3 < v < 3 for v in names["Delta_pos_residual_pp"]["ci95"])
        dose = read(p + "summary_dose.json")["by_model"][r]
        vals = dose["D_by_kappa_pp"]
        for j, tag in zip(("010", "030", "060", "100"), ("weak", "genselect", "mod", "full")):
            (diff,) = [v for k, v in dose["paired_Delta_pos_pp"].items() if k.startswith(tag + "_")]
            close(diff["point"], (vals["k_p" + j]["point"] - vals["k_m" + j]["point"]) / 2)
        for task, n, seeds, changes in [
            ("public_bird", 1534, 1, 1),
            ("public_spider", 1034, 1, 1),
            ("bird", 934, 2, 6),
            ("lcb", 221, 3, 1),
            ("tab", 350, 2, 7),
        ]:
            mode = "grades" if task in ("tab", "lcb") else "text"
            rec = report(f"failed_choices/{task}_{r}_{seeds}_{mode}")
            assert rec["n"] == n and rec["plan"] == digest("prereg/v4_failed_choices.md")
            tab = rec["stats"]
            for k in ("forward", "reverse", "pairs"):
                assert tab["all"][k] == sum(tab[f"{i:03b}"][k] for i in range(8))
            assert tab["001"]["reverse"] == 0
            assert tab["all"]["reverse"] == int(task == "bird" and r == "qwen3")
            for a in tab.values():
                assert a["n"] <= n and a["pairs"] <= changes * a["n"]
                assert a["forward"] >= a["any_seed"] and a["any_seed"] <= a["n"]
                assert a["forward"] + a["reverse"] <= a["pairs"] * seeds
                assert a["forward"] == sum(sum(v["forward"]) for v in a["per_change"].values())
                close(a["forward"] * 100 / (seeds * changes * n), a["full"]["pp"])
            pred = tab["001"]["predictions"]["literal"]
            close(pred["increment"]["pp"], pred["old"]["pp"] - pred["rule"]["pp"])
            close(pred["over_screen"]["pp"], pred["old"]["pp"] - pred["screen"]["pp"])


def public_sql():
    """Verify each generation receipt, the net contrasts and every pooled count."""
    occ = report("crossover/occurrence_sql_3s")
    assert occ["plan"] == digest("prereg/v4_crossover.md")
    assert occ["lock"] == digest("results/v4/crossover_lock.json")
    assert (occ["seeds"], occ["questions"], occ["readers"]) == (3, 2568, ["qwen3", "o37"])
    for tag, wanted in occ["primary"].items():
        assert digest(f"results/v4/crossover/{tag}") == wanted
    assert len(occ["receipts"]) == 24 and len(occ["primary"]) == 8
    panels = {}
    for task, (n, clusters) in (("bird", (1534, 11)), ("spider", (1034, 20))):
        for reader in occ["readers"]:
            name = f"{task}_{reader}_3s"
            assert name + ".json" in occ["primary"]
            r = report(f"crossover/{name}")
            assert (r["n"], r["clusters"], r["seeds"]) == (n, clusters, 3)
            assert (r["original"], r["replacement"], r["fixed"]) == ("qwen3", "gemma412", "o37")
            assert r["lock"] == occ["lock"]
            for arm, j in product(("first", "last"), (1, 2, 3)):
                sig = r["manifest"][f"{arm}_{j}"]
                for kind, folder, key in [
                    ("assisted", "transport", f"{reader}_{arm}_{132000+j}"),
                    ("checked", "crossover/checks", f"sql_{reader}_{arm}_{j}"),
                ]:
                    assert sig[kind] == occ["receipts"][key] == digest(f"results/v4/{folder}/{key}.json")
                    assert report(f"{folder}/{key}")["verified"] is True
            panels[task, reader] = r["results"]
            for grade, pair in product(("success", "strict"), ("qwen3", "gemma412")):
                c = r["results"][grade][pair]
                full, later = c["six"], c["later"]
                for key in ("positive", "reverse", "both", "positive_eligible", "copies", "net"):
                    a = full[key]["counts"]
                    assert len(a) == 3 and later[key]["counts"] == a[1:]
                    close(full[key]["per_seed"], np.array(a) * 100 / n)
                    close(full[key]["point"], sum(a) * 100 / (3 * n))
                    close(later[key]["point"], sum(a[1:]) * 100 / (2 * n))
                for j in range(3):
                    pos, neg, both, copies, net = [full[k]["counts"][j] for k in
                                                 ("positive", "reverse", "both", "copies", "net")]
                    assert 0 <= copies <= pos <= pos + neg <= both <= n
                    assert net == pos - neg
                assert all(s["net"]["simultaneous6"][0] > 0 for s in (full, later))
                for p in c["policies"].values():
                    for k in ("solo", "assisted"):
                        close(p["vs_" + k]["point"], p["fallback"]["point"] - p[k]["point"])
                    close(p["agree"]["point"] + p["extra"]["point"], 100)
                h = c["order_diagnostic"]["randomized"]["n32"]["0.5"]
                for delta, key in (("gain", "common"), ("vs_direct", "direct")):
                    close(h[delta]["point"], h["accuracy"]["point"] - c["shared_order"][key]["point"])
    for grade, pairs in occ["results"].items():
        for pair, rows in pairs["combined"].items():
            for k, entry in rows.items():
                by = np.asarray(entry["by_reader_seed"])
                hist = entry["histogram"]
                assert sum(hist) == occ["questions"] and len(hist) == 7
                assert sum(np.arange(7) * hist) == entry["count"] == by.sum()
                assert sum(hist[1:]) == entry["distinct"] == sum(entry["any_seed"]) - entry["repeated_readers"]
                if pair == "intersection":
                    for alt in ("qwen3", "gemma412"):
                        assert (by <= np.array(pairs["combined"][alt][k]["by_reader_seed"])).all()
                    continue
                for i, reader in enumerate(occ["readers"]):
                    a, b = [panels[t, reader][grade][pair]["six"][k] for t in ("bird", "spider")]
                    close(by[i], np.add(a["counts"], b["counts"]))
                    for metric in ("any_seed", "all_seeds"):
                        assert a[metric] + b[metric] == entry[metric][i]
    sql = occ["results"]["success"]["combined"]
    for k, (p, distinct, both, copies) in {
        "qwen3": (665, 305, 2255, 634),
        "gemma412": (663, 295, 2374, 585),
    }.items():
        assert (sql[k]["positive"]["count"], sql[k]["positive"]["distinct"]) == (p, distinct)
        assert sql[k]["both"]["count"] == both and sql[k]["reverse"]["count"] == 0
        assert sum(sum(x["success"][k]["six"]["copies"]["counts"]) for x in panels.values()) == copies
    assert sql["intersection"]["positive"]["count"] == 365




def verify():
    import sys

    sys.path.insert(0, str(ROOT / "src"))
    from tiebench.check_joint import validate, EXTRA
    from tiebench.categorical import from_counts

    records = report("joint_information")
    assert records["plan"] == digest("prereg/v4_joint_information.md")
    assert records["followup"] == digest("prereg/v4_joint_followup.md")
    n, _, cert = validate(records)
    assert n == 3024
    for panel in records["panels"].values():
        for card in panel["results"].values():
            for p in card["parts"]:
                for level in ("triples", *EXTRA):
                    assert from_counts(p["observed"], level) == p["bounds"][level]
    assert [
        cert[k] for k in ("margins", "triples", "joint_solo", "pairwise", "condition", "grouped")
    ] == [0, 2, 8, 10, 9, 10]
    assert [cert[a + b] for a, b in product("SGB", repeat=2)] == [8, 2, 2, 2, 2, 2, 2, 2, 3]
    base = records["panels"]["bird_qwen3"]["results"]["orig"]
    assert base["bounds"]["joint_solo"]["positive"] == [0, 228]
    for i in (0, 3):
        assert (
            sum(
                n
                for p in base["parts"]
                for code, n in p["observed"].items()
                if code[i : i + 3] == "110"
            )
            == 251
        )
    assert all(p["proofs"]["joint_solo"]["positive"][0].get("101101", 0) == 0 for p in base["parts"])
    extension()
    public_sql()
    orderidentity()
    for key, expected in read("paper/credit/evidence.json")["sources"].items():
        assert digest(key) == expected, key
    train = report("credit_training")
    wins, direct, positive = [], [], []
    for t, m in product(("bird", "lcb", "tab"), ("qwen3", "o37")):
        name = t + "_" + m
        old = report("overrides/" + name)
        study = report("cross_development/" + name)
        control = report("shared_order/" + name)
        proxy = report("order_log/" + name)
        n = study["n"]
        verifyrec(study, n)
        verifyrec(control, n)
        verifyrec(proxy, n)
        assert study["protocol"] == digest("prereg/v4_crossover.md")
        assert control["protocol"] == digest("prereg/v4_shared_order.md")
        assert proxy["config"]["protocol"] == digest("prereg/v4_order_log.md")
        train_data = train["models"][m]["studies"][t]
        for i, r in enumerate(train_data["replicas"]):
            assert r["retained"] * 2 == r["microbatches"] * train_data["microbatch"]
            assert r["retained"] == sum(r["categories"].values()) == r["updates"] * 2
            assert r["changed_pairs"] == r["categories"]["ties"]
            assert [study["receipts"][h][i]["manifest"] for h in ("first", "last")] == r["sources"]
            assert study["seeds"][i] == r["seed"]
        for mode, d in study["results"].items():
            assert d["literal_plan"] == digest("prereg/v4_literal.md")
            s = d["six"]
            c = lambda k: sum(s[k]["counts"])
            paired = records["panels"][name]
            assert paired["history"] == study["seeds"] and paired["verified"] == digest(
                "results/v4/cross_development/" + name + ".json"
            )
            card = paired["results"][mode]
            assert card["n"] == 3 * n and 3 * card["conflict"] == c("conflict")
            for metric in ("positive", "reverse", "both", "net"):
                expected = c(metric) if metric != "net" else c("positive") - c("reverse")
                assert card["observed"][metric] == expected
            assert 0 <= c("copies") <= c("positive") <= c("both") <= c("conflict") <= 3 * n
            assert c("reverse") == 0
            close((c("positive") - c("reverse")) / n * 100 / 3, s["net"]["point"])
            close(s["net"]["point"], old["conditions"][mode]["joint"]["paired_net"]["point"])
            if mode == "orig":
                positive.append((c("positive"), c("both"), c("copies"), s["positive"]["any_seed"]))
            for k in ("both", "positive", "reverse"):
                assert c(k + "_left") + c(k + "_right") == c(k)
            lit = d["literal"]
            assert sum(lit["four"]["counts"]) <= c("copies")
            assert sum(lit["six"]["counts"]) <= sum(lit["in_view"]["counts"])
            if t != "bird":
                assert sum(lit["in_view"]["counts"]) == 0
            a = control["results"][mode]["stats"]
            z = lambda k: a[k]["point"]
            close(z("gap"), z("personal") - z("common"))
            close(z("gap"), z("opposite") / 2)
            close(z("opposite"), sum(z("opposite_" + k) for k in ("00", "11", "aligned", "opposed")))
            close(z("solo_opposite_conflict"), 100 * (c("positive") + c("reverse")) / n / 3)
            close(z("policy"), (z("history_first") + z("history_last")) / 2)
            close(z("mixed"), (z("policy") + z("policy_mirror")) / 2)
            close(z("policy_vs_common"), z("gain") - z("loss"))
            close(z("policy_vs_direct"), z("policy") - z("direct"))
            wins.extend(a["policy_vs_common"]["per_seed"])
            direct.append(z("policy_vs_direct"))
            y = d["policies"]
            for h in y.values():
                k = lambda nm: h[nm]["point"]
                close(k("assisted"), (k("first") + k("last")) / 2)
                close(k("fallback") - k("assisted"), k("gain") - k("loss"))
            close(y["pooled"]["assisted"]["point"], z("mixed"))
            proxycase = proxy["results"][mode]["randomized"]
            for sp, f in proxycase["n32"].items():
                p = float(sp)
                u = lambda k: f[k]["point"]
                close(u("separate") - u("shared"), min(p, 1 - p) * z("opposite"))
                close(u("gain"), u("accuracy") - u("shared"))
                close(u("error"), p * u("err_first") + (1 - p) * u("err_last"))
                if p == 0.5:
                    close(u("informed"), z("policy"))
                    close(u("shared"), z("common"))
                    close(u("gain"), mean(proxycase["curve"]["32"]["gain"]))
                    close(u("vs_direct"), u("accuracy") - z("direct"))
                    assert u("error") < 0.61 and f["gain"]["ci95"][0] > 0
            close(proxycase["curve"]["0"]["accuracy"], a["mixed"]["per_seed"])
            close(proxycase["curve"]["0"]["error"], [50.0] * 3)
        assert proxy["config"] == report("order_log/lock/" + name)
        # Distinct from cross-fitted curves, the full counts are prepared
        # for subsequent evaluations on disjoint workloads.
        k = proxy["config"]["counts"]
        close(np.array(k["only_left"]) + np.array(k["only_right"]), k["randomized"])
        close(np.array(k["randomized"]).sum(-1), 2 * n)
    assert len(wins) == 30 and min(wins) > 0 and sum(d < 0 for d in direct) == 9
    assert positive == [
        (169, 581, 169, 90),
        (75, 165, 75, 46),
        (31, 57, 28, 15),
        (11, 32, 11, 6),
        (76, 128, 74, 49),
        (62, 168, 59, 41),
    ]
    source = report("cue_switch")
    assert source["protocol"] == digest("prereg/v4_cue_switch.md")
    for m, cnt, exact in (("qwen3", 161, 157), ("o37", 313, 296)):
        panel = source["readers"][m]
        assert panel["lengths"]["over"] == 0
        verifyrec(panel, 289)
        assert sum(panel["stats"]["both_switch"]["counts"]) == cnt
        assert sum(panel["stats"]["both_exact"]["counts"]) == exact
        assert sum(panel["stats"]["both_reverse"]["counts"]) == 0
    seq = read("results/oral/e82_lcb_upgrade/summary_in_domain_sealed_target.json")["bank_summary"]
    assert seq["n"] == 340
    close(seq["oracle_union_upg_pct"], 33.82, 0.0051)
    close(seq["exec_public_fallback_upg_pct"], 33.24, 0.0051)
    close(read("paper/v3/derived.json")["python"]["qwen3"]["base"][1], 30.15, 0.0051)
    gs = "results/oral/e12b_genselect_audit/"
    assert digest(gs + "summary.json") == read(gs + "checked.json")["summary_sha256"]
    dg = read(gs + "summary.json")["a2_diagnosis"]["tie_audit_distinct_passing"]["position"]
    assert dg["n"] == 8706
    close(100 * dg["earliest_rate"], 57.02, 0.0051)
    close(100 * dg["expected_earliest_rate"], 38.10, 0.0051)
    q = report("gs/pilot/o37_1s")["stats"]
    a, b, c, d = [q[k]["gap"]["point"] for k in ("original", "ties", "unique", "both")]
    close(d - c - b + a, -17.0)
    for r, rel, tied, single, n, nt in [
        ("qwen3", 15.5, 0.75, 7.25, 1824, 903),
        ("o37", 32.25, 12.75, 25, 1872, 934),
    ]:
        pilot = report(f"gs/exchange/{r}_pilot_1s")
        assert pilot["seeds"] == [140102] and pilot["items"] == [400, 200] and pilot["pilot"]
        assert pilot["plan"] == digest("prereg/v4_pass_exchange.md")
        seed = pilot["bills"]["140102"]
        assert seed["fit"]["n"] == n and seed["meta"]["n_ties"] == nt
        assert seed["fit"]["init"] and len(seed["sources"]) == 3
        assert all(z["receipt"] == "complete.json" for z in seed["sources"].values())
        metrics = pilot["stats"]
        for arm, gap in zip(("original", "ties", "unique"), (rel, tied, single)):
            z = metrics[arm]
            close(z["gap"]["point"], gap)
            close(z["wf"]["point"] - z["wl"]["point"], gap)
            close(z["average"]["point"], (z["wf"]["point"] + z["wl"]["point"]) / 2)
        for diff, expected in [("T-O", tied - rel), ("U-O", single - rel), ("T-U", tied - single)]:
            close(metrics[diff]["gap"]["point"], expected)
    print(
        "Validated six panels, ten lineup comparisons, ordering bounds, controls and numerical checks."
    )


if __name__ == "__main__":
    verify()
