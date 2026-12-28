"""Cross-check the anonymous paper against the immutable aggregate evidence.

This audit can run without models or benchmark access. See README.md for
the separate jobs which reconstruct and grade the original generations.
"""

from functools import lru_cache
import json
from hashlib import sha256
from math import isclose
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "results/v4"
USED = {}

TASKS = ("bird", "spider", "apps")
NAME = dict(
    bird="BIRD",
    spider="Spider",
    apps="APPS",
    qwen3="Qwen",
    o37="OLMo",
    q314="Qwen 14B",
    ms24="Mistral 24B",
    o332="OLMo 32B",
)
READERS = ("qwen3", "o37")
WIDE = ("q314", "ms24", "o332")
MODE = dict(bird="sql", spider="sql", apps="python")
TOTAL = dict(bird=1534, spider=1034, apps=800)
N = dict(bird=460, spider=305, apps=192)
POLICIES = ("all", "fork", "opp", "next", "tail")
PANELS = tuple((t, r) for t in TASKS for r in READERS)
LINK_N = 3
LINK_GRID = False
SINGLE_N = 1
SINGLE_GROUP = "lottery"
SCALE = {r: 1 for r in WIDE}


def near(a, b, tol=1e-7):
    assert isclose(a, b, abs_tol=tol, rel_tol=0), (a, b)


@lru_cache(maxsize=None)
def digest(rel):
    path = ROOT / rel
    h = sha256(path.read_bytes()).hexdigest()
    USED[rel] = h
    return h


def path(key):
    return "results/v4/" + key + ".json"


@lru_cache(maxsize=None)
def read(key):
    assert digest(path(key))
    return json.loads((DATA / (key + ".json")).read_bytes())


def grade(t):
    return "pass" if t == "apps" else "success"


def tk(t, r):
    return read(f"token/{t}_{r}_full_3s")


def opposition(t, r):
    name = f"{t}_{r}_3s_fork" if r in READERS else f"{t}_{r}_{SCALE[r]}s"
    return read("opposition/" + name)


def link(t, r):
    end = "_grid" if LINK_GRID else ""
    return read(f"prefix_link/{t}_{r}_{LINK_N}s" + end)


def single(t, r):
    return read(f"single_pass/{t}_{r}_{SINGLE_GROUP}_{SINGLE_N}s")


def events(t, field=None):
    z = read("token/events/" + t)
    return z["grades"][field or z["primary"]]


def total(policy, event, how="n", field=None):
    return sum(
        events(t, field)["policies"][policy]["merged"][event][how] for t in TASKS
    )


def value(z):
    return z["point"]


def verify_metric(m):
    p = value(m)
    near(mean(m["per_seed"]), p)
    assert (
        m["simultaneous6"][0] <= m["ci95"][0] <= m["ci95"][1] <= m["simultaneous6"][1]
    )
    return p


def receipt(source, mode, r, slug, h):
    key = f"{source}/checks/{mode}_{r}_{slug}"
    assert digest(path(key)) == h, (key, h)
    a = read(key)
    assert a["verified"] and a["job"] != a["verifier"]
    arm, seed = slug.split("_")
    cfg = a["config"]
    assert (cfg["mode"], cfg["reader"], cfg["arm"], cfg["seed"]) == (
        mode,
        r,
        arm,
        int(seed),
    )
    assert a["train"]["initial"] != a["train"]["final"]
    return a


def verify_opposition(t, r):
    m = MODE[t]
    o = opposition(t, r)
    assert o["verified"] and o["questions"] == N[t]
    assert o["plan"] == digest("prereg/v4_opposition.md")
    assert o["enrollment"] == digest(path("opposition/enrollment"))
    assert o["program"] == digest("src/v4/report_opposition.py")
    reg = read("opposition/enrollment")
    seeds = o["seeds"]
    assert seeds == list(range(142701, 142701 + SCALE.get(r, 3)))
    for slug, info in o["receipts"].items():
        arm, s = slug.split("_")
        src = "token" if r in READERS and not arm.startswith("opp") else "opposition"
        a = receipt(src, m, r, slug, info["receipt"])
        assert a["train"]["initial"] == o["reference"][s][1]
        assert a["train"]["final"] == info["final"]
        assert a["costs"][t] == info["cost"] and a["totals"][t] == info["grades"]
        enrolled = reg[f"{m}_{r}_{s}"]["contract"].copy()
        if src == "token":
            enrolled.pop("opposition")
        assert a["train"]["contract"] == enrolled
    for i, (tokens, z) in enumerate(
        zip(o["tokens"], o["later_per_first"], strict=True)
    ):
        a = reg[f"{m}_{r}_{seeds[i]}"]["contract"]
        assert tokens["total"] == a["total_answers"]
        assert tokens["first"] == 4 * a["counts"]["tie"] == a["touched"]["fork"]
        assert tokens["later"] == a["touched"]["tail"]
        near(tokens["later"] / tokens["first"], z)
    scores = o["service"]
    e = {k: verify_metric(x) for k, x in o["effects"].items()}
    for k, case in [("all", "full"), ("opp", "crossed")]:
        q, w = [scores[k + i] for i in "FL"]
        for u in q, w:
            near(value(u["front"]) - value(u["back"]), value(u["gap"]))
            near((value(u["front"]) + value(u["back"])) / 2, value(u["assisted"]))
        near((value(q["gap"]) - value(w["gap"])) / 2, e[case])
    near((e["full"] + e["crossed"]) / 2, e["first"])
    near((e["full"] - e["crossed"]) / 2, e["later"])
    near(e["crossed"] - 0.5 * e["full"], e["over_half"])

    def clears(key):
        u = o["effects"][key]
        return len(seeds) == 3 and min(u["per_seed"]) > 0 and u["simultaneous6"][0] > 0

    assert o["directional"] == all(map(clears, ("full", "crossed")))
    assert o["quantitative"] == (o["directional"] and clears("over_half"))


def verify_token(t, r):
    m = MODE[t]
    doc = tk(t, r)
    assert doc["verified"] and doc["history"] == "full"
    assert doc["protocol"] == digest("prereg/v4_token_credit.md")
    assert doc["enrollment"] == digest(path("token/enrollment"))
    assert doc["seeds"] == [142701, 142702, 142703]
    assert len(doc["inputs"]) == 27
    for slug, info in doc["inputs"].items():
        a = receipt("token", m, r, slug, info["receipt"])
        seed = slug.split("_")[1]
        z = a["train"]
        assert [z["contract"], z["initial"]] == doc["train"][seed]
        assert z["contract"] == read("token/enrollment")[f"{m}_{r}_{seed}"]["contract"]
    for s, part in zip(doc["seeds"], doc["changed_percent"], strict=True):
        contract = doc["train"][str(s)][0]
        assert contract["steps"] * 8 == contract["n"] == (2080 if m == "sql" else 864)
        near(400 * contract["counts"]["tie"] / contract["total_answers"], part)
    result = doc["scores"]
    assert result["n"] == N[t]
    e = opposition(t, r)
    for key, s in result["pairs"].items():
        f, l = [result["fits"][key + a] for a in "FL"]
        g = verify_metric(s["gap"])
        near((value(f["gap"]) - value(l["gap"])) / 2, g)
        if key in ("fork", "all"):
            near(g, value(e["effects"]["fork" if key == "fork" else "full"]))
        for k in ("positive", "both", "reverse"):
            assert s["joint_conditional"][k] == sum(s[k]["counts"])
    z = {k: verify_metric(v) for k, v in result["contrasts"].items()}
    for k in ("next", "tail"):
        near(z["fork"] - value(result["pairs"][k]["gap"]), z["vs_" + k])
    near(z["over_half"], z["fork"] - 0.5 * z["all"])
    near(z["interaction"], z["all"] - z["fork"] - value(result["pairs"]["tail"]["gap"]))
    assert doc["most"] and doc["specific"]


def verify_events(t):
    source = read("token/events/" + t)
    assert source["analysis"] == digest("src/v4/branch_events.py")
    assert source["n"] == N[t] and source["primary"] == grade(t)
    for p, h in source["sources"].items():
        assert digest("results/v4/" + p) == h
    for field, p in source["grades"].items():
        for policy, z in p["policies"].items():
            u = z["merged"]
            for event, v in u.items():
                assert (
                    sum(v["each"])
                    == v["n"]
                    == sum(a["counts"][event]["n"] for a in z["writers"].values())
                )
                assert v["every"] <= v["in_both_families"] <= v["some"] <= p["n"]
            assert (
                u["exact"]["n"]
                <= u["full_copy"]["n"]
                <= u["copies"]["n"]
                <= u["positive"]["n"]
                <= u["both"]["n"]
            )
            if field == grade(t):
                for r, q in z["writers"].items():
                    a = (
                        tk(t, r)["scores"]["pairs"][policy]
                        if policy != "opp"
                        else opposition(t, r)["pairs"]["opp"]["summary"]
                    )
                    near(value(q["gap"]), value(a["gap"]))
                    for key in ("both", "positive", "reverse", "copies"):
                        assert a[key]["counts"] == q["counts"][key]["each"]


def verify_link(t, r):
    m = MODE[t]
    d = link(t, r)
    assert d["primary_grade"] == grade(t) and d["covered"] == N[t]
    assert d["protocol"] == digest("prereg/v4_prefix_link.md")
    assert d["program"] == digest("src/v4/report_link.py")
    assert d["stats"] == digest("src/v4/prefix_metrics.py")
    assert d["n"] == LINK_N
    marginals = {}
    for code, k in d["inputs"].items():
        arm, s = code.split("_")
        a = receipt("prefix_link", m, r, code, k["receipt"])["train"]
        design = read(f"prefix_link/enrolled/{m}_{r}_{s}")
        c = a["contract"]
        assert design["arms"][arm] == c
        assert d["references"][s] == [c["schedule"], a["initial"]]
        assert marginals.setdefault((s, arm[0]), c["marginals"]) == c["marginals"]
    for z in d["results"].values():
        for q, v in z["levels"].items():
            f, g = [z["by_arm"][a + q]["values"] for a in "FL"]
            for k in ("tag_gap", "gap"):
                near(verify_metric(v[k]), (value(f[k]) - value(g[k])) / 2)
            for k in ("free", "force_effect", "agree", "tagged"):
                near(verify_metric(v[k]), (value(f[k]) + value(g[k])) / 2)
        for k in ("tag_gap", "gap", "force_effect"):
            near(
                verify_metric(z["changes"][k]),
                value(z["levels"]["8"][k]) - value(z["levels"]["4"][k]),
            )


def verify_single(t, r):
    m = MODE[t]
    d = single(t, r)
    assert d["primary"] == grade(t)
    assert d["protocol"] == digest("prereg/v4_single_pass.md")
    assert d["program"] == digest("src/v4/report_single.py")
    same = {}
    for code, e in d["evidence"].items():
        arm, s = code.split("_")
        a = receipt("single_pass", m, r, code, e["digest"])
        assert a["train"] == e["training"] and a["costs"][t] == e["evaluation"]
        reg = read(f"single_pass/enrollment/{m}_{r}_{s}")
        c = a["train"]["contract"]
        assert reg["arms"][arm] == dict(config=a["config"], contract=c)
        assert c["n"] == (1028 if m == "sql" else 220) == c["steps"] * 4
        for key, v in ((s, a["train"]["initial"]), (s + "p", c["prompt_digest"])):
            assert same.setdefault(key, v) == v
        if arm[-1] in "FL" and not arm.startswith("Mild"):
            assert (
                same.setdefault(s + arm[-1], c["target_digest"]) == c["target_digest"]
            )
    block = d["results"][d["primary"]]
    assert block["n"] == TOTAL[t]
    for k, arms in (("raw", ("F", "L")), ("soft", ("SF", "SL"))):
        a, b = (block["methods"][a] for a in arms)
        p = block["contrasts"][k]
        near((value(a["mean"]) + value(b["mean"])) / 2, value(p["mean"]))
        near((value(a["worst"]) + value(b["worst"])) / 2, value(p["worst"]))
        near((value(a["gap"]) - value(b["gap"])) / 2, value(p["effect"]))


def quality(t, group="core"):
    return read(f"token/quality/{t}_{group}_{SCALE.get(group,3)}s")


def verify_quality(t):
    for group in ("core", *WIDE):
        a = quality(t, group)
        assert a["analysis"] == digest("src/v4/branch_quality.py")
        assert a["n"] == N[t] and a["task"] == t and a["group"] == group
        assert (
            a["field"] == grade(t) and a["both_visible"] == quality(t)["both_visible"]
        )
        for k, v in a["sources"].items():
            assert digest("results/v4/" + k) == v
        for k, b in a["policies"].items():
            for r, x in b["writers"].items():
                d = opposition(t, r)
                expected = (
                    d["effects"]["crossed" if k == "opp" else "full"]
                    if k == "opp" or group != "core"
                    else tk(t, r)["scores"]["pairs"][k]["gap"]
                )
                near(mean(x["all_gap"]), value(expected))
                assert len(x["all_gap"]) == len(a["seeds"])
                for method, p in x["responses"].items():
                    service = (
                        d["service"][method]
                        if k == "opp" or group != "core"
                        else tk(t, r)["scores"]["fits"][method]
                    )
                    for col, v in p.items():
                        ok = v["correct"]
                        assert v["n"] == N[t] * len(a["seeds"]) * (
                            2 if col == "assisted" else 1
                        )
                        assert ok + v["incomplete"] <= v["n"]
                        assert v["good_copy"] + v["bad_copy"] <= v["n"]
                        tgt = (
                            value(service["solo"])
                            if col == "solo"
                            else (value(service["front"]) + value(service["back"])) / 2
                        )
                        near(ok * 100 / v["n"], tgt)
                for label, c in x["visible"].items():
                    assert c["some"] <= a["both_visible"] and c["n"] == sum(c["each"])
            for label, c in b["merged_visible"].items():
                assert c["n"] == sum(
                    u["visible"][label]["n"] for u in b["writers"].values()
                )
                if group == "core":
                    assert c["n"] <= events(t)["policies"][k]["merged"][label]["n"]


def verify_regex():
    for m, n in (("sql", 4), ("python", 0)):
        a = read("opposition/regex_" + m)
        assert a["program"] == digest("src/v4/mistral_check.py")
        assert a["transformers"] == "4.57.6" and a["mode"] == m
        assert a["enrollment"] == digest(path("opposition/enrollment"))
        assert a["initial"] == digest(path(f"opposition/checks/{m}_ms24_oppF_142701"))
        for z in a["train"].values():
            assert z["target"]["changed"] == z["loss"]["changed"] == 0
            assert z["prompt"]["changed"] == n
            assert z["prompt"]["n"] == (2080 if m == "sql" else 864)
        for t, k in a["prompts"].items():
            for v in k.values():
                assert v["n"] == N[t] and v["changed"] == (0 if m == "sql" else 2)


def verify():
    verify_regex()
    for t in TASKS:
        for r in (*READERS, *WIDE):
            verify_opposition(t, r)
        for r in READERS:
            verify_token(t, r)
            verify_link(t, r)
            verify_single(t, r)
        verify_events(t)
        verify_quality(t)
    assert sum(quality(t)["both_visible"] for t in TASKS) == 392
    assert (
        sum(
            quality(t)["policies"]["fork"]["merged_visible"]["copies"]["some"]
            for t in TASKS
        )
        == 205
    )
    assert sum(N.values()) == 957
    assert [(total(k, "positive"), total(k, "reverse")) for k in POLICIES] == [
        (1052, 0),
        (1034, 0),
        (1004, 0),
        (2, 1),
        (8, 1),
    ]
    assert total("fork", "positive", "some") == 456 and total("fork", "exact") == 145
    print("Verified", len(USED), "aggregate and protocol inputs.")


if __name__ == "__main__":
    verify()
