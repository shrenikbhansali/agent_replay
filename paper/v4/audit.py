"""Check numerical claims from public aggregate tables without experiment code."""

from pathlib import Path
from math import isclose
from statistics import mean
from itertools import product
from hashlib import sha256
import json

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def load(name):
    return json.loads((ROOT / name).read_bytes())


def check(a, b, tol=1.0e-8):
    assert isclose(a, b, abs_tol=tol), (a, b)


def report(name):
    return load("results/v4/" + name + ".json")


def forecasts(tag):
    doc = report("forecast/" + tag)
    files = doc["inputs"]
    studies = [load("results/v4/forecast/" + f)["study"] for f in files]
    for f, h in files.items():
        assert sha256((ROOT / "results/v4/forecast" / f).read_bytes()).hexdigest() == h
    for rule in studies[0]["methods"]:
        errors = []
        losses = []
        for study in studies:
            # Average within a policy across repeated fits before comparing
            # actions. The published columns contain absolute accuracies.
            names = study["actions"]
            old_and_new = [sum(rows, []) for rows in study["absolute"]]
            truth = list(map(mean, zip(*old_and_new)))
            increments = sum(study["methods"][rule]["model_gain"], [])
            assert len(increments) == len(truth) - 2 == 2 * (len(names) - 1)
            prediction = truth[:2] + [v + truth[i % 2] for i, v in enumerate(increments)]
            selected = max(range(len(prediction)), key=prediction.__getitem__)
            loss = max(truth) - truth[selected]
            err = mean(abs(t - p) for t, p in zip(truth[2:], prediction[2:]))
            published = study["methods"][rule]["mean_policy"]
            check(err, published["gain_mae"])
            check(loss, published["regret"])
            errors.append(err)
            losses.append(loss)
        check(mean(errors), doc["macro"][rule]["mean_policy"]["gain_mae"])
        check(mean(losses), doc["macro"][rule]["mean_policy"]["regret"])


def matched():
    unresolved = [0, 0, 0]
    num = 0
    old_pass = 0
    clear = 0
    policies = 0
    for task, model in product(("bird", "lcb", "tab"), ("qwen3", "o37")):
        s = 3 if task != "tab" else 1
        f = report(f"pair/pilot/{task}_{model}_{s}s")
        g = report(f"agreements/pair_{task}_{model}_A-B_{s}s")
        c = report(f"certify/pair_{task}_{model}_A-B_{s}s")
        r = report(f"small_audit/pair_{task}_{model}")
        assert g["proof"] == {
            key.rsplit("_", 1)[0]: h for key, h in c["inputs"].items() if key[0] in "AB"
        }
        for d in ("certification", "agreements"):
            ref = c["protocol"] if d == "certification" else g["plan"]
            assert sha256((ROOT / "prereg" / ("v4_" + d + ".md")).read_bytes()).hexdigest() == ref
        counts = g["counts"]["0"]
        assert counts == g["counts"]["1"]
        assert sum(counts.values()) == f["n"]
        assert counts["closed"] + counts["persistent"] == f["n_conflicts"]
        metric = f["stats"]["A-B"]
        if task != "tab":
            eq = all(
                max(map(abs, metric[k]["ci90"])) < (1 if k == "old" else 2)
                for k in ("old", "slot0", "slot1")
            )
            old_pass += int(eq)
            assert not eq or max(map(abs, metric["old_conflict_gap"]["ci90"])) >= 2
        for i, j in enumerate(f["seeds"]):
            for arm in ("A", "B"):
                h = f["inputs"][str(j)][arm]
                assert h["sha"] == g["proof"][f"{arm}_{j}"]
                if j != 140201:
                    assert h["init"] and h["init"] == f["inputs"][str(j)]["A"]["init"]
                for slot, label in enumerate(("first", "last")):
                    record = f["stats"][arm]
                    p = record[f"gain_slot{slot}_format0"]["per_seed"][i]
                    q = record[f"gain_slot{slot}_format1"]["per_seed"][i]
                    decision = (p - q) / 2
                    key = f"{arm}_{j}_{slot}"
                    v = g["individual"][key]
                    y = v["contributions"]
                    cost = c["individual"][f"{arm}_{j}_{label}"]
                    assert cost["ambiguous"] == 2 * (
                        counts["opened00"] + counts["opened11"] + counts["persistent"]
                    )
                    assert cost["n"] == 2 * f["n"]
                    check(cost["contrast"], decision)
                    check(decision, r["full"][f"{arm}_{label}_{j}"]["contrast_pp"])
                    check(decision, y["actual"])
                    check(decision, sum(y[k] for k in counts))
                    check(decision, y["retained"] + y["switched"])
                    check(decision, y["new_score"] - y["old_score"])
                    check(
                        v["bounds"]["grades"]["width"],
                        100 * (counts["opened00"] + counts["opened11"]) / f["n"],
                    )
                    if slot == 0 and task != "tab":
                        num += 1
                        assert (decision > 0) == (arm == "A") and decision != 0
                        for m, k in enumerate(("grades", "frequency", "by_grade")):
                            a = v["bounds"][k]
                            unresolved[m] += int(a["lo"] < 0 < a["hi"])
                        assert v["losses"]["midpoint"]["sign"] == 1
            if task != "tab":
                policies += 1
        if task != "tab":
            check(r["regret_pp"]["full"]["first"]["old_signed"], 0)
            history = f["stats"]
            clear += int(
                history["A"]["half_slot0_md_minus_xml"]["ci975"][0] > 0
                and history["B"]["half_slot0_md_minus_xml"]["ci975"][1] < 0
            )
        for slot, label in enumerate(("first", "last")):
            ids = [f"{a}_{j}_{label}" for j in f["seeds"] for a in ("A", "B")]
            for alg in ("screen", "prior", "direct", "split"):
                decisions = [c["individual"][k]["methods"][alg] for k in ids]
                rate = mean(v["calls"] / (2 * f["n"]) for v in decisions)
                check(rate, c["summary"]["opposed_" + label][alg]["fraction"])
    assert (num, policies, unresolved, old_pass, clear) == (24, 12, [24, 16, 16], 2, 4)


def writers():
    for task, reader in product(("bird", "lcb"), ("qwen3", "o37")):
        doc = report(f"writers/{task}_{reader}")
        source = (
            "e81_bird_sameslot/summary_ms24"
            if task == "bird"
            else "e82_lcb_upgrade/summary_in_domain_dev"
        )
        path = ROOT / f"results/oral/{source}.json"
        assert sha256(path.read_bytes()).hexdigest() == doc["source"]
        archive = json.loads(path.read_bytes())
        assert len(doc["inputs"]) == 6
        assert all(archive["checked_score_digests"][k] == h for k, h in doc["inputs"].items())
        panel = archive["k2_same_slot" if task == "bird" else "readers"][reader]
        effect = panel["primary_I" if task == "bird" else "primary_upgrade_interaction"]
        expected = effect["I_full_workload_pp"]
        assert doc["n"] == expected["n_items"] == sum(c["n"] for c in doc["cells"].values())
        scale = len(doc["seeds"]) * 2
        for label, c in doc["cells"].items():
            if not c["n"]:
                continue
            acc = 0
            for name, sign in (("favored", 1), ("other", -1)):
                z = c["outcomes"][name]
                counts = z["failed_before"] + z["passed_before"]
                assert counts == scale * c["n"]
                gain = z["fixes"] - z["losses"]
                check(z["before_pct"], 100 * z["passed_before"] / counts)
                check(z["after_pct"], 100 * (z["passed_before"] + gain) / counts)
                acc += sign * gain
            check(100 * acc / (scale * doc["n"]), c["interaction"]["point"])
        for j, ref in enumerate(expected["per_seed"]):
            check(sum(c["interaction"]["per_seed"][j] for c in doc["cells"].values()), ref)
            check(doc["totals"]["interaction"]["per_seed"][j], ref)


def incremental():
    protocol = sha256((ROOT / "prereg/v4_incremental.md").read_bytes()).hexdigest()
    for t, m in product(("bird", "lcb", "tab"), ("qwen3", "o37")):
        n = 1 if t == "tab" else 3
        source = report(f"certify/pair_{t}_{m}_A-B_{n}s")
        for slot in ("first", "last"):
            tail = "controls" if n == 1 else slot
            doc = report(f"incremental/pair_{t}_{m}_{n}s_{tail}")
            assert doc["protocol"] == protocol
            items = [
                entry
                for k, entry in doc["individual"].items()
                if k.split("_")[0] in ("A", "B") and k.endswith("_" + slot)
            ]
            assert len(items) == n * 2
            for name, entry in doc["individual"].items():
                if name.startswith(("A_", "B_")):
                    ref = source["individual"][name]
                    check(ref["contrast"], entry["contrast"])
                    assert entry["draws"] == 1000
                    assert ref["n"] == entry["cost_reader"] == 2 * entry["cost_solver"]
                    for key, trial in entry["methods"].items():
                        check(
                            trial["reader_screened"]["mean"] / ref["n"],
                            trial["reader_screened"]["fraction"],
                        )
                        check(
                            trial["solver"]["mean"] / entry["cost_solver"], trial["solver"]["fraction"]
                        )
                        if key == "full":
                            check(trial["solver"]["fraction"], 1.0)
                        else:
                            check(trial["solver"]["fraction"], trial["reader_direct"]["fraction"])
                        assert trial["reader_screened"]["mean"] <= trial["reader_direct"]["mean"]
            for method, result in doc["summary"][f"opposed_{slot}"]["methods"].items():
                for key in ("solver", "reader_screened"):
                    for stat in ("mean", "p90", "fraction"):
                        check(result[key][stat], mean(x["methods"][method][key][stat] for x in items))
        if n == 3:
            w = report(f"incremental/writer_{t}_{m}_3s")
            assert w["protocol"] == protocol
            check(
                mean(
                    z["contrast"] * (1 if k.startswith("first") else -1)
                    for k, z in w["individual"].items()
                ),
                report(f"writers/{t}_{m}")["totals"]["interaction"]["point"],
            )


def shift():
    directions = []
    for panel, seed, n in [("bird", 140201, 3), ("lcb", 140201, 3), ("dual", 140401, 2)]:
        for reader in ("qwen3", "o37"):
            for index in range(seed, seed + n):
                record = report(f"margin/{panel}_{reader}_{index}")
                assert record["plan"] == sha256((ROOT / "prereg/v4_margin.md").read_bytes()).hexdigest()
                for cell in record["cells"].values():
                    z = cell["summary"]["new"]
                    assert not sum(z["clipped"])
                    ms = z["total_ms"]
                    check(ms, z["offset_ms"] + z["varying_bias_ms"] + z["content_ms"])
                    check(z["even"], 1 - z["content_ms"] / ms)
                    check(z["constant"], z["offset_ms"] / ms)
                    check(100, z["forward"] + z["reverse"] + z["fixed"])
                    assert 0.936 <= z["even"] < 0.994
                    for d in cell["forecasts"].values():
                        gain = d["constant"]["agree"] - max(d["same"]["agree"], d["favored"]["agree"])
                        check(d["improvement"], gain)
                        directions.append(gain > 0)
    assert len(directions) == 64 and sum(directions) == 3


def four():
    # Recompute claims from the two independent stages of aggregation.
    from collections import defaultdict
    from math import comb

    logs = defaultdict(set)
    for x, y in product((0, 1), repeat=2):
        for z in product((0, 1), repeat=4):
            a, b, c, d = z
            r = tuple(x if pick else y for pick in z)
            logs[(x, y, r, a + b, c + d, a + c, b + d)].add(z)
    assert len(logs) == 62
    assert all(v == {(1, 0, 0, 1), (0, 1, 1, 0)} for v in logs.values() if len(v) > 1)

    def digest(name):
        return sha256((ROOT / name).read_bytes()).hexdigest()

    grid = report("symmetry/index")
    assert grid["plan"] == digest("prereg/v4_replicated_effect.md")
    assert grid["implementation"] == digest("src/v4/report_symmetry.py")
    assert grid["helper"] == digest("src/tiebench/symmetry.py")
    total = 0
    shares = []
    for t, m in product(("bird", "lcb", "tab"), ("o37", "qwen3")):
        reps = 1 if t == "tab" else 3
        panel = report(f"four/pilot_{t}_{m}_{reps}s")
        src = f"results/v4/pair/pilot/{t}_{m}_{reps}s.json"
        pair = load(src)
        assert panel["sources"]["receipt"] == digest(src)
        assert panel["helper"] == digest("src/tiebench/four_choices.py")
        assert panel["analysis"] == digest("src/v4/report_four.py")
        assert panel["plan"] == digest("prereg/v4_four_choices.md")
        assert panel["source"] == digest("src/v4/report_agreements.py")
        assert panel["seeds"] == pair["seeds"]
        n = panel["n"]
        assert n == pair["n"]
        c = panel["cases"]["counts"]
        assert c["negative"]["mask"]["any"] == 0
        assert c["positive"] == c["opposed"]
        assert c["opposed"]["mask"]["occurrences"] <= c["matched"]["mask"]["occurrences"]
        for k in ("matched", "opposed", "new_conflict", "repair", "regress"):
            y = c[k]
            for v in y.values():
                assert v["all"] <= min(v["by_seed"]) <= max(v["by_seed"]) <= v["any"] <= n
                assert sum(v["by_seed"]) == v["occurrences"]
            for j in range(reps):
                assert y["mask"]["by_seed"][j] == sum(
                    y[a]["by_seed"][j] for a in ("kept", "flipped", "other")
                )
        assert (
            c["repair"]["kept"]["occurrences"] + c["regress"]["kept"]["occurrences"]
            == c["new_conflict"]["kept"]["occurrences"]
        )
        label = panel["cases"]["metrics"]
        observed = label["matched"]
        check(observed["A"]["pre"]["total"], observed["B"]["pre"]["total"])
        for arm in ("A", "B"):
            b = panel["bounds"][arm]
            pred = panel["predictions"][arm]
            for j, seed in enumerate(pair["seeds"]):
                assert pair["inputs"][str(seed)][arm]["sha"] == panel["sources"][f"{arm}_{seed}"]
                z = b["by_seed"][j]
                if t == "bird":
                    assert z["positive"] == (z["ambiguous"] if arm == "A" else 0)
                    total += z["ambiguous"]
                assert (
                    z["bounds"]["joint"]["bits"]
                    == (comb(z["ambiguous"], z["positive"]) - 1).bit_length()
                )
                assert z["bounds"]["marginal"]["bits"] == z["ambiguous"]
                for pos in range(2):
                    vals = pair["stats"][arm]
                    d = (
                        vals[f"gain_slot{pos}_format0"]["per_seed"][j]
                        - vals[f"gain_slot{pos}_format1"]["per_seed"][j]
                    ) / 2
                    check(pred["observed"][j][pos], d)
                    check(label["all"][arm]["actual" + str(pos)]["by_seed"][j], d)
                    check(
                        z["full"][pos] * 50 / n, label["all"][arm]["retained" + str(pos)]["by_seed"][j]
                    )
                    lo, hi = -2 * n, 2 * n
                    for k in ("marginal", "joint", "joint_by_grade"):
                        q = z["bounds"][k]
                        l, r = q["low"][pos], q["high"][pos]
                        assert lo <= l <= z["full"][pos] <= r <= hi
                        if t != "lcb" and k == "joint":
                            assert l == r
                        lo, hi = l, r
            for key in ("actual0", "actual1", "retained0", "retained1"):
                z = observed[arm][key]
                check(z["total"], mean(z["by_seed"]))
                check(z["conditional"] * c["matched"]["mask"]["occurrences"], z["total"] * n * reps)
            for q in ("source_new", "carried"):
                for row in pred[q].values():
                    check(mean(row["err_seed"]), row["miss_after"])
                    for pos in range(2):
                        err = [abs(a[pos] - b[pos]) for a, b in zip(row["by_seed"], pred["observed"])]
                        check(mean(err), row["mae"][pos])
            if t != "tab":
                e = pred["source_new"]
                assert e["format"]["miss_after"] < e["order"]["miss_after"]
                assert e["both"]["miss_after"] > e["same"]["miss_after"]
        a, b = (observed[k]["actual0"]["conditional"] for k in "AB")
        check(
            observed["actual0"]["restricted_risk"], abs(a * b) / (abs(a) + abs(b)) if a * b < 0 else 0
        )
        if t == "bird":
            assert c["repair"]["kept"]["all"] == {"o37": 57, "qwen3": 9}[m]
            assert c["opposed"]["mask"]["all"] == {"o37": 409, "qwen3": 204}[m]
        if reps == 3:
            assert grid["sources"][f"{t}/{m}"] == digest(src)
            for v in ("orig", "upg"):
                cell = grid["panels"][f"{t}/{m}/{v}"]["designated"]["statistics"]
                for j in range(3):
                    check(
                        cell["total"]["pairs"][j],
                        sum(cell[k]["pairs"][j] for k in ("constant", "format", "order", "joint")),
                    )
                for u in cell.values():
                    check(u["effect"], mean(u["pairs"]))
                shares.append(100 * cell["joint"]["effect"] / cell["total"]["effect"])
    assert total == 5579
    assert round(min(shares), 1) == 86.8 and round(max(shares), 1) == 97.5


def main():
    four()
    shift()
    for name, h in load("paper/v4/evidence.json")["sources"].items():
        assert sha256((ROOT / name).read_bytes()).hexdigest() == h
    matched()
    incremental()
    writers()
    forecasts("tab_primary_r0_2s")
    print("Verified allocations, counts, contrasts, sign tests, forecast losses and source digests")


if __name__ == "__main__":
    main()
