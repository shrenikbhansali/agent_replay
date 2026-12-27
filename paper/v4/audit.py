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


def main():
    for name, h in load("paper/v4/evidence.json")["sources"].items():
        assert sha256((ROOT / name).read_bytes()).hexdigest() == h
    matched()
    forecasts("tab_primary_r0_2s")
    print("Verified allocations, counts, contrasts, sign tests, forecast losses and source digests")


if __name__ == "__main__":
    main()
