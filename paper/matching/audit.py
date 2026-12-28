"""Cross-check the paper against aggregate score reports and integer verifiers.

The separate demo/matching programs verify the actual legal sets, primal
solutions, dual bounds and the cut test on the raw data.
"""

from functools import lru_cache
from hashlib import sha256
from itertools import combinations
import json
from math import factorial, isclose
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "results/v4/matching"
USED = {}
TASKS = ("gpqa", "ifeval", "mmlu_pro", "math", "mbpp_plus", "macro")
NAMES = ("GPQA", "IFEval", "MMLU-Pro", "MATH", "MBPP+", "Mean")
LABEL = dict(zip(TASKS, NAMES))
MODES = ("row", "sorted", "ordered")


@lru_cache(maxsize=None)
def read(key):
    path = DATA / (key + ".json")
    raw = path.read_bytes()
    USED[str(path.relative_to(ROOT))] = sha256(raw).hexdigest()
    return json.loads(raw)


def hash_of(key):
    read(key)
    return USED[str((DATA / (key + ".json")).relative_to(ROOT))]


def near(a, b, eps=1e-8):
    assert isclose(a, b, abs_tol=eps, rel_tol=0), (a, b)


def near_list(a, b):
    for i, j in zip(a, b, strict=True):
        near(i, j)


def verify_swaps(table, m):
    for group, stats in table["lists"].items():
        v = stats["moments"]
        for a, b, c, w, x, y in zip(
            *(v[k] for k in ("a", "b", "c", "mirror", "independent", "change")),
            strict=True,
        ):
            near(w, (a + b + 2 * c) / 4)
            near(x, (a + b) / 4)
            near(y, (a + b - 2 * c / (m - 1)) / 4)
            assert min(w, x, y) > -1e-10 and c * c <= a * b + 1e-9
        n = len(stats["ids"])
        delta = [
            1 - y / x
            for x, y in zip(v["mirror"][n:], v["change"][n:], strict=True)
            if x > 1e-14
        ]
        near(median(delta), stats["median"])
        assert len(delta) == stats["assessed"] <= n * (n - 1) // 2
        assert sum(d > 1e-10 for d in delta) == stats["positive"]
        if "trials" not in stats:
            continue
        for t in ["mirror", "independent", "change"]:
            obs = stats["trials"][t]
            assert 0 <= obs["metrics"]["winner"]["mean"] <= 1


def verify_published():
    p = read("ppe")
    tasks = set(TASKS)
    assert set(p["panels"]) == tasks and set(p["data"]) == tasks - {"macro"}
    names = p["models"][:-1]
    assert len(names) == 13 and p["models"][-1] == "NaiveVerbosityModel"
    files = errors = ties = rows = 0
    for key, d in p["data"].items():
        assert list(d["missing"]) == (["Qwen2.5-Math-RM-72B"] if key == "math" else [])
        rows += d["n"]
        assert len(d["generators"]) == 4 and d["n"] == p["panels"][key]["rows"]
        for j, name in enumerate(p["models"]):
            f = d["files"][name]
            assert f["pairs"] == 5 * d["n"]
            x = f["wins"] / f["pairs"]
            near(x, f["published"], 1e-10)
            near(100 * x, p["panels"][key]["values"]["released"][j])
            errors += f["errors"]
            if j < 13:
                ties += f["ties"]
            files += 1
    assert (rows, files, errors, ties) == (2555, 70, 64, 998)
    for key in TASKS:
        x = p["panels"][key]
        vs = x["values"]
        if key == "macro":
            for v, vals in vs.items():
                for j, z in enumerate(vals):
                    near(z, sum(p["panels"][t]["values"][v][j] for t in TASKS[:-1]) / 5)
        assert len(x["pairs"]) == 78
        assert set(tuple(sorted([r["a"], r["b"]])) for r in x["pairs"]) == set(
            combinations(range(13), 2)
        )
        assert x["pairs"][0]["a"] == x["leader"] and x["pairs"][0]["b"] == x["runner"]
        for r in x["pairs"]:
            i, j = r["a"], r["b"]
            near(vs["released"][i] - vs["released"][j], r["released"])
            near(vs["uniform"][i] - vs["uniform"][j], r["expectation"])
            assert r["lo"] <= r["released"] + 1e-9 and r["released"] <= r["hi"] + 1e-9
            assert r["both"] == (r["lo"] < 0 < r["hi"])
            near(sum(r[j] for j in ("win", "loss", "tie")), 1)
        near(
            x["expected_inversions"],
            sum(r["loss"] for r in x["pairs"] if r["released"] > 1e-10),
        )
        assert x["strict_both"] == sum(
            r["both"] and r["released"] > 1e-10 for r in x["pairs"]
        )
        for v in ("cross32", "top32"):
            assert vs[v][x["leader"]] == max(vs[v][:13])
        for rule in ("official", "half"):
            slug = key + "_" + rule
            for name, field in (
                ("champions", "checked"),
                ("orders", "results"),
                ("margins", "results"),
            ):
                check = read(name + "/check")[field][slug]
                assert check["source"] == hash_of(name + "/" + slug)
            c = read("champions/" + slug)
            m = read("margins/" + slug)
            assert c["names"] == m["names"] == names and c["den"] == m["den"]
            assert c["winners"] + c["excluded"] == 13
            assert c["winners"] == sum(t["status"] == "winner" for t in c["targets"])
            w = m["headlines"]
            assert len(w["strict"]["feasible"]) == c["winners"]
            for v in w.values():
                assert set(v["feasible"]) <= set(v["possible"])
            near_list(
                c["original"]["percent"],
                vs["released" if rule == "official" else "half_released"][:13],
            )
        for mode in MODES:
            slug = key + "_" + mode
            chk = read("difficulty/check")["checked"][slug]
            assert chk["source"] == hash_of("difficulty/" + slug)
            z = read("difficulty/" + slug)
            assert z["winners"] == chk["winners"] and chk["unresolved"] == 0
            assert z["pairs"]["both"] == chk["reversible"]
            assert z["reverse"]["upper"] == chk["reverse_upper"]
    assert read("margins/ifeval_official")["reverse"]["upper"] < 0


def verify_proof():
    b = read("bands/check")
    assert b["models"] == read("ppe")["models"][:13]
    assert b["n"] == 512 and b["den"] == 2560
    x = b["exact"]
    assert (x["winner"], x["last"], x["span"], x["lead"]) == (3, 1, 139, 128)
    p = read("ppe")["panels"]["gpqa"]
    dirs = {}
    for y in p["pairs"]:
        dirs[(y["a"], y["b"])] = round(y["hi"] * 25.6)
        dirs[(y["b"], y["a"])] = -round(y["lo"] * 25.6)
    assert len(dirs) == 156 and dirs[3, 1] == min(dirs.values()) == x["span"]
    assert (min(dirs.values()) - 11) * 100 / b["den"] == 5
    for a, k, j, g in [("winning", 1, 1, 128), ("adjacent", 6, 3, 3)]:
        slug = f"bands/gpqa_{k}_{j}_{g}"
        z = read(slug)
        assert hash_of(slug) == b[a]["receipt"]
        assert z["certified"] == b[a]["orders"] == factorial(13)
        assert z["found"] == b[a]["sets"] == len(z["base"])
        assert all(q - p == g + (13 - k - 1) * j for p, q in z["base"])
        assert b[a]["common_change_max"] == 0
    for k in ["half", "official"]:
        z = read("orders/check")["results"]["gpqa_" + k]
        assert (
            z["orders"] == factorial(13)
            and z["swaps"] == 156
            and z["nonzero_shifts"] == 0
        )
    assert b["reverse"]["receipt"] == hash_of("budget/gpqa_official")
    for gap, edits in b["reverse"]["min_edits"].items():
        z = read("budget/gpqa_official")["grid"][gap]
        assert z["lower"] == edits == z["witness"]["row_edits"] and not z["unknown"]
    x = read("margins/gpqa_official")
    assert x["reverse"]["lower"] == x["reverse"]["upper"] == 8
    assert (
        len(x["permutations"]) == 128
        and median(v["lower"] for v in x["permutations"]) == 16
    )
    for key, v in read("exchanges/check")["verified"].items():
        assert v["source"] == hash_of("exchanges/" + key)
        z = read("exchanges/" + key)
        if v["orders"]:
            assert z["orders"] == v["orders"] == factorial(13)
            assert v["subsets"] == 8190 and v["replayed"] == 66
            assert (
                sum(z["ladder"]) == v["total"] == 18454
                and z["switches"] == sum(z["degree"]) // 2
            )
            assert (
                sum(z["common"]) + z["switches"] == v["total"] and min(z["cuts"]) >= 0
            )
    z = read("exchanges/gpqa_within_1_12_clean")
    assert (z["frozen"], z["switches"], z["changes"]) == (37, 215, 269) and z["ladder"][
        -1
    ] - z["ladder"][-2] == 12


def verify_external():
    all_models = read("variance")["names"]
    assert all_models == read("ppe")["models"][:13] + ["sl", "sq", "sn"]
    for key in all_models[-3:]:
        card = read("external/data_" + key)
        assert card["unique"] == sum(x["sequences"] for x in card["summary"].values())
        assert all(
            x["missing"] == 0 and x["n"] == x["complete"]
            for x in card["summary"].values()
        )
    for t in TASKS:
        q = read("external/ppe")["tables"][t]
        x = read(f"external/expanded/{t}_16")
        assert x["certified"]["unresolved"] == 0
        assert x["names"] == all_models
        assert [i for i, y in enumerate(x["targets"]) if y["status"] == "winner"] == [
            13,
            15,
        ]
        z = read("external/witnesses")["tables"][t + "_official"]
        assert z["prior"] == hash_of("champions/" + t + "_official")
        w = z["summary"]["primary"]
        assert w["targeted"] == read("champions/" + t + "_official")["winners"]
        assert w["at_least_joint"] == 0 and w["strict"] == 0
        assert not any(
            y["crosses"] or y["ties"] or y["flips"] for y in w["pairs"].values()
        )
        a = q["accuracy"]["released"]
        near_list([100 * s for s in a], x["original"]["percent"][-3:])
        for i, j in combinations(range(3), 2):
            key = q["names"][i] + "_" + q["names"][j]
            gap = q["results"][key]["gaps"]["released"]
            near(gap, a[i] - a[j])
            lo, hi = q["results"][key]["limits"]["candidate"]
            assert lo <= gap <= hi
    x = read("external/style")["tables"]["main"]
    assert (
        x["n"]
        == sum(x["counts"]) + x["full_remainder"]
        == sum(q["n"] for q in x["domains"].values())
        == 1327
    )
    for i, j in combinations(range(3), 2):
        k = x["models"][i] + "_" + x["models"][j]
        vals = x["pairs"][k]
        grid = vals["common"]["grid"]
        near(grid, x["score"]["grid"][i] - x["score"]["grid"][j])
        near(grid, sum(vals["common"]["swap_" + p] for p in ("01", "02", "12")) / 3)
        b = vals["bounds"]
        assert not b["reversible"] and b["lower"]["gap"] <= grid <= b["upper"]["gap"]
        assert vals["random"]["n"] == 100000


def verify_variance():
    x = read("variance")
    assert x["draws"] == 5120
    for t in TASKS:
        d = x["results"][t]
        assert d["trials"] == x["draws"] and len(d["pairs"]) == 120
        p = read("ppe")["panels"][t]
        assert d["count"] == p["rows"]
        for key, k in zip(
            ("all_slots", "same_side", "tight", "released", "utility"),
            ("cross32", "within_side", "uniform", "released", "top32"),
        ):
            near_list(d["scores"][key][:13], p["values"][k][:13])
        v = d["variances_pp2"]
        for j, base in enumerate(v["sample"]):
            near(
                base,
                sum(v[k][j] for k in ("coin", "positive", "negative", "interaction")),
            )
            near(
                v["same_side"][j],
                base - v["interaction"][j] * (1 - 2 * (1 - 2**-5) / 5),
            )
            assert -1e-10 <= v["all_observed"][j] <= v["same_side"][j] + 1e-10
        for key, sub in d["subsets"].items():
            idx = [
                16 + j
                for j, (a, b) in enumerate(d["pairs"])
                if a in sub["ids"] and b in sub["ids"]
            ]
            for k in ("same_side", "all_observed"):
                near(
                    median(1 - v[k][i] / v["sample"][i] for i in idx),
                    sub["summary"][k]["reduction"]["typical"],
                )
        q = read("transfer")["panels"][t]
        assert len(q["pairs"]) == 78 and len(q["common"]["test"]) == 8
    z = read("swap/scalar")
    assert z["draws"] == 5120
    for k, v in z["results"]["scalar"].items():
        verify_swaps(v, 3 if k.startswith("rmb") else 5)
    assert z["results"]["scalar"]["macro"]["lists"]["all"]["positive"] == 120
    assert z["results"]["scalar"]["rmb"]["lists"]["all"]["positive"] == 3


JOINT = ["o37", "qwen3", "q314", "ms24", "gr8", "o332"]


def in_plan(doc, key):
    p = ROOT / f"prereg/v4_{key}.md"
    h = sha256(p.read_bytes()).hexdigest()
    USED[str(p.relative_to(ROOT))] = h
    assert doc.get("plan", doc.get("protocol")) == h


def validate_grid():
    g = read("swap/joint")
    in_plan(g, "swap")
    assert g["ppe"] == g["rmb"] == JOINT
    assert (g["seed"], g["draws"]) == (552913, 5120)
    assert len(g["source"]) == 36
    changes = unique = occurrences = samples = 0
    for name in JOINT:
        enrollment = read("swap/enrolled/" + name)
        in_plan(enrollment, "swap")
        for t, stats in enrollment["tables"].items():
            key = name + "_" + t
            source = "swap/checks/" + key
            assert g["source"][key] == hash_of(source)
            y = read(source)
            assert y["config"]["inputs"] == hash_of("swap/enrolled/" + name)
            assert y["config"]["choices"] == enrollment["labels"]
            assert y["producer"] != y["verifier"] and y["verifier"] not in y["sources"]
            m, n = stats["m"], stats["rows"]
            r = y["summary"]
            assert n == r["complete"] == g["results"]["primary"][t]["n"]
            assert stats["raw_comparisons"] == r["occurrences"] == 2 * m * m * n
            assert r["total"] == stats["distinct_tokens"]
            assert r["inputs"] == stats["literal_token_total"]
            assert not r["missed"] and not stats["exceeds"]
            check = y["comparison"]
            changes += check["sign_changes"]
            samples += check["n"]
            unique += r["total"]
            occurrences += r["occurrences"]
    assert (samples, changes, unique, occurrences) == (1152, 25, 660396, 909816)
    for kind, tables in g["results"].items():
        for t, data in tables.items():
            verify_swaps(data, 3 if t.startswith("rmb") else 5)
            s = data["lists"]["all"]
            assert ("trials" in s) == (kind == "primary")
            assert s["assessed"] == 15 and s["ids"] == list(range(6))
            assert s["pairs"] == [list(q) for q in combinations(range(6), 2)]
            z = s["moments"]
            for i, v in enumerate(s["reduction"]):
                near(v, 1 - z["change"][i] / z["mirror"][i])
            if t != "macro":
                u = data["summary"]
                near_list(s["scores"], u["mean"])
                for i, (a, b) in enumerate(u["by_side"]):
                    near((a + b) / 2, u["mean"][i])
                    near((1 + a - b) / 2, u["a_credit"][i])
            if t in ("macro", "rmb"):
                assert s["median"] < 0
                if kind == "primary":
                    assert s["negative"] == 15
        for i in range(6):
            near(
                tables["macro"]["lists"]["all"]["scores"][i],
                sum(tables[t]["lists"]["all"]["scores"][i] for t in TASKS[:-1]) / 5,
            )
    assert g["results"]["primary"]["rmb_safety"]["lists"]["all"]["positive"] == 15


def incumbent(t, k):
    doc = read("swap/incumbents/" + t + "_" + k)
    in_plan(doc, "incumbents")
    assert doc["grid"] == hash_of("swap/joint")
    assert doc["leaders"] == hash_of("swap/leaders")
    return doc


def verify_anchoring():
    from itertools import permutations

    grid = read("swap/joint")["results"]["primary"]
    b = read("swap/leaders")
    assert b["grid"] == hash_of("swap/joint")
    for t, n in zip(TASKS, [6, 6, 5, 3, 4, 5], strict=True):
        item = b["results"][t]
        assert item["verified"]["unresolved"] == 0
        assert item["winners"] == n and item["names"] == JOINT
        scores = item["original"]["percent"]
        assert item["original"]["winners"] == [2]
        if t != "macro":
            near_list(scores, [100 * p for p in grid[t]["summary"]["recorded_mirror"]])
        assert all(y["winners"] == [2] for y in item["held"].values())
    for t in ("gpqa", "ifeval"):
        trial = incumbent(t, "switches")["results"]
        r = read("champions/" + t + "_official")["original"]
        first = b["results"][t]["original"]
        assert len(b["results"][t]["held"]) == 14
        for label in ("joint_local", "joint_aggregate", "scalar_aggregate"):
            doc = incumbent(t, label)
            item = doc["search"]
            joint = label.startswith("joint")
            assert item["reference"] == (r if joint else first)["points"]
            assert item["original"]["points"] == (first if joint else r)["points"]
            assert item["den"] == (10240 if joint else 2560)
            for result in item["tests"].values():
                upper = result["bound"]
                assert upper["numerator"] // upper["denominator"] == upper["upper"]
                w = result["example"]
                if w is None:
                    assert result["status"] == "excluded" and upper["upper"] < 0
                else:
                    assert result["status"] == "attained"
                    gaps = [w["points"][i] - w["points"][j] for i, j in result["pairs"]]
                    slack = min(u - v for u, v in zip(gaps, result["req"], strict=True))
                    assert 0 <= slack <= upper["upper"]
            if label == "joint_local":
                p = item["possible_pairs"]
                for i, (l, h) in enumerate(combinations(range(6), 2)):
                    if l == 2:
                        assert p["low"][i] > 0
                    if h == 2:
                        assert p["high"][i] < 0
            else:
                assert all(
                    v["status"] == "attained"
                    for k, v in item["tests"].items()
                    if k.startswith("lead_")
                )
        if t == "gpqa":
            check = trial["joint_aggregate"]["verified"]
            assert check["strict"] == check["enumerated"] == factorial(6)
            assert check["step"] == 2 and check["disjoint"] == 30
        upper = read("swap/incumbents/" + t + "_upper")
        in_plan(upper, "joint_margins")
        assert upper["grid"] == hash_of("swap/joint") and upper["leaders"] == hash_of(
            "swap/leaders"
        )
        assert upper["reference"] == r["points"] and upper["models"] == JOINT
        for rule, records in upper["bounds"].items():
            assert [tuple(j["order"]) for j in records] == list(permutations(range(6)))
            for m in records:
                assert min(m["gaps"]) >= 0 and len(m["controls"]) == 13
                assert m["denominator"] == (
                    sum(m["gaps"]) if rule == "all" else m["gaps"][0]
                )
                assert m["upper"] == m["numerator"] // m["denominator"]
            assert upper["summary"][rule]["min"] == min(j["upper"] for j in records)


def margins(t, kind):
    key = "swap/incumbents/" + t + "_upper"
    h = read(key)
    target = h["summary"][kind]["min"]
    record = read(f"swap/incumbents/margins/{t}_{kind}_{target}_6")
    assert record["proof"] == hash_of(key)
    assert record["grid"] == h["grid"] and record["leaders"] == h["leaders"]
    assert record["protocol"] == h["protocol"]
    assert record["requested"] == record["upper"] == target
    assert record["den"] == h["den"] == 10240 and record["reference_den"] == 2560
    assert record["score"] == h["reference"] and record["judges"] == JOINT
    assert record["references"] == h["reference_labels"] and not record["missing"]
    return record


def check_margin(t, kind):
    card = margins(t, kind)
    z = card["witnesses"]
    base = read("swap/leaders")["results"][t]["original"]["points"]
    data = read("swap/incumbents/" + t + "_upper")["bounds"][kind]
    assert len(z) == len({c["fingerprint"] for c in z}) == 720
    for trial, limit in zip(z, data, strict=True):
        order = trial["order"]
        assert order == limit["order"] and trial["winners"] == [order[0]]
        new = trial["points"]
        assert all(type(q) == int and 0 <= q <= card["den"] for q in new)
        near_list(trial["percent"], [100 * k / card["den"] for k in new])
        differences = [new[a] - new[b] for a, b in zip(order, order[1:])]
        assert differences == trial["gaps"] and min(differences) > 0
        value = differences[0] if kind == "lead" else min(differences)
        assert card["requested"] <= value <= limit["upper"]
        assert (
            sum(
                (new[a] - new[b]) * (base[a] - base[b]) < 0
                for a, b in combinations(range(6), 2)
            )
            == trial["flips"]
        )
        assert (
            0 < trial["row_edits"] <= 512
            and 2 * trial["row_edits"] <= trial["slot_edits"] <= 5 * trial["row_edits"]
        )
    for field in ("row_edits", "slot_edits"):
        numbers = [t[field] for t in z]
        assert card["summary"][field] == dict(
            low=min(numbers), high=max(numbers), median=median(numbers)
        )
    assert (
        min(min(r["gaps"][: 1 if kind == "lead" else 5]) for r in z)
        == card["requested"]
    )
    return card["requested"]


def verify():
    verify_published()
    verify_proof()
    verify_external()
    verify_variance()
    validate_grid()
    verify_anchoring()
    assert [
        check_margin(t, k) for t in ("gpqa", "ifeval") for k in ("lead", "all")
    ] == [458, 88, 67, 12]
    print(
        "Checked published scores, linked proofs and design variances from",
        len(USED),
        "aggregate files.",
    )


if __name__ == "__main__":
    verify()
