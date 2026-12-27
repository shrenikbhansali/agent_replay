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
            row[i] > max(v for j, v in enumerate(row) if i != j) + 1e-11 for i, row in enumerate(values)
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


def verify():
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
        assert check["row"] == z["row"]["first"] == check["col"] == z["column"]["first"] == 10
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
    assert fine["panels"]["inverted"]["all"]["total"]["relative"]["help"]["positive"] == 6831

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
        near(p["methods"]["uniform"]["means"][0], report["four_1"]["methods"]["uniform"]["means"][0])
    print("Matched assignment, direction, selection and precision checks across", len(USED), "records.")


if __name__ == "__main__":
    verify()
