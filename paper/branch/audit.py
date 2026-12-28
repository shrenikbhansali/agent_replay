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
GRID_N = 1
LINK_GRID = GRID_N == LINK_N
SINGLE_N = 3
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


def intermediate(t, r):
    return read(f"prefix_link/{t}_{r}_{GRID_N}s_grid")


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


def verify_link(t, r, grid=False):
    m = MODE[t]
    d = intermediate(t, r) if grid else link(t, r)
    assert d["primary_grade"] == grade(t) and d["covered"] == N[t]
    assert d["protocol"] == digest("prereg/v4_prefix_link.md")
    assert d["program"] == digest("src/v4/report_link.py")
    assert d["stats"] == digest("src/v4/prefix_metrics.py")
    n = GRID_N if grid else LINK_N
    assert d["n"] == n and d["seeds"] == list(range(153301, 153301 + n))
    assert len(d["inputs"]) == (10 if grid or LINK_GRID else 4) * n
    if grid:
        paired = link(t, r)
        for k, v in d["inputs"].items():
            if k in paired["inputs"]:
                assert v == paired["inputs"][k]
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

        if grid:
            keys = sorted(z["levels"])
            assert keys == list("45678")
            steps = []
            for lower, higher in zip(keys, keys[1:]):
                inc = verify_metric(z["changes"]["change_" + lower + higher])
                near(
                    inc,
                    value(z["levels"][higher]["gap"])
                    - value(z["levels"][lower]["gap"]),
                )
                steps.append(inc)
            assert z["monotone"] == all(k >= 0 for k in steps)


FIXED_CREDIT = dict(
    suffix_first=["allF", "oppL"],
    suffix_last=["oppF", "allL"],
    root_first=["allF", "oppF"],
    root_last=["oppL", "allL"],
)


def verify_fixed(t, r):
    a = read("opposition/fixed_credit")
    assert a["posthoc"] and a["script"] == digest("src/v4/fixed_credit.py")
    assert a["directions"] == FIXED_CREDIT
    z = a["panels"][f"{t}_{r}"]
    b = opposition(t, r)
    assert z["file"] == digest(path(f"opposition/{t}_{r}_3s_fork"))
    assert z["rows"] == N[t] and z["clusters"] == b["groups"]
    for key, (x, y) in FIXED_CREDIT.items():
        q, w = [b["service"][arm]["gap"] for arm in (x, y)]
        u = z["effects"][key]
        near(verify_metric(u), value(q) - value(w))
        assert len(u["per_seed"]) == len(q["per_seed"]) == len(w["per_seed"]) == 3
        for v, i, j in zip(u["per_seed"], q["per_seed"], w["per_seed"]):
            near(v, i - j)
        lo, hi = u["adjusted24"]
        assert lo <= u["simultaneous6"][0] <= u["simultaneous6"][1] <= hi
        if key.startswith("suffix"):
            assert lo > 49 and min(u["per_seed"]) > 0
        else:
            assert abs(value(u)) < 15.8
    return z["effects"]


def verify_single(t, r):
    m = MODE[t]
    d = single(t, r)
    assert d["primary"] == grade(t) and d["seeds"] == [152101, 152102, 152103]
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


EX_N = 3
HEAD_N = 3
HEAD_STAGE = "whole"
EX_RULES = ("free", "before", "proposal", "after", "output", "rerun", "placebo")
HEADING = ("free", "answer", "solution")


def exchange(t, r, kind="opp"):
    n = 1 if kind == "base" else EX_N
    return read(f"decode_exchange/{t}_{r}_{kind}_{n}s")


def ex_quality(t, r, kind="opp"):
    n = 1 if kind == "base" else EX_N
    return read(f"decode_exchange/quality/{t}_{r}_{kind}_{n}s")


def aggregate_exchange(rule, field, group="all", kind="opp"):
    return sum(ex_quality(t, r, kind)["counts"][group][rule][field] for t, r in PANELS)


def heading(t, r):
    return read(f"heading/{t}_{r}_{HEAD_STAGE}_{HEAD_N}s")


def redirection(t, r, who):
    return read(f"decode_exchange/specificity/{t}_{r}_{who}_3s")


def verify_redirection(t, r):
    m = MODE[t]
    ref = None
    for who in ("base", "sym"):
        x = redirection(t, r, who)
        assert (x["reader"], x["task"], x["control"], x["n"]) == (r, t, who, 3)
        assert x["protocol"] == digest("prereg/v4_redirection.md")
        assert x["implementation"] == digest("src/v4/redirection.py")
        assert x["grouping"] == digest("src/v4/exchange_quality.py")
        for h, count in (("opp", 3), (who, 1 if who == "base" else 3)):
            loc = f"decode_exchange/{t}_{r}_{h}_{count}s"
            assert x["inputs"][h] == digest(path(loc))
            header = read(loc)
            assert header["analysis"] == digest("src/v4/report_decode.py")
            assert header["protocol"] == digest("prereg/v4_decode_exchange.md")
            assert header["seeds"] == [142701, 142702, 142703][:count]
            for key, d in header["inputs"].items():
                assert d == digest(path(f"decode_exchange/checks/{m}_{r}_{key}"))
        inc = x["incidence"]
        for k, s in inc.items():
            assert s["n"] == N[t] * (1 if k == "base" else 3)
            assert 0 <= s["exchanged"] <= s["exact"] <= s["unequal"] <= s["n"]
            near(value(s["frequency"]), 100 * s["exact"] / s["n"])
        current = [inc[h] for h in ("oppF", "oppL")]
        assert not ref or ref == current
        ref = current
        z = x["matched"]
        for k, arms in (
            ("both", ("oppF", "oppL")),
            ("first", ("oppF",)),
            ("last", ("oppL",)),
        ):
            near(
                value(z[k]["incidence_gap"]),
                mean(value(inc[a]["frequency"]) for a in arms)
                - value(inc[who]["frequency"]),
            )
            for code in ("exchange", "verbatim", "next"):
                c = z[k][code]
                d = c["delta"]
                assert (c["first"] - c["other"]) == (c["first_only"] - c["other_only"])
                assert 0 <= d["clusters"] <= d["problems"] <= d["total"]
                assert d["total"] <= sum(inc[a]["exact"] for a in arms)
                assert d["total"] <= inc[who]["exact"] * len(arms) * (
                    3 if who == "base" else 1
                )
                assert d["adequate"] == (
                    d["problems"] >= 50 and d["clusters"] >= 10 and d["undefined"] == 0
                )
                if d["total"]:
                    near(value(d), 100 * (c["first"] - c["other"]) / d["total"])
                    assert d["inside"] == (
                        d["adequate"] and d["ci95"][0] > -5 and d["ci95"][1] < 5
                    )
                else:
                    assert value(d) is None and d["ci95"] is None
                if k == "both":
                    for field in ("first", "other", "first_only", "other_only"):
                        assert (
                            c[field] == z["first"][code][field] + z["last"][code][field]
                        )
                    assert d["total"] == sum(
                        z[a][code]["delta"]["total"] for a in ("first", "last")
                    )


def verify_exchange(t, r):
    m = MODE[t]
    card = exchange(t, r)
    quality = ex_quality(t, r)
    assert card["seeds"] == list(range(142701, 142701 + EX_N))
    assert card["primary"] == grade(t)
    assert card["analysis"] == digest("src/v4/report_decode.py")
    assert quality["source"] == digest("src/v4/exchange_quality.py")
    assert quality["report"] == digest(path(f"decode_exchange/{t}_{r}_opp_{EX_N}s"))
    assert (
        quality["protocol"]
        == card["protocol"]
        == digest("prereg/v4_decode_exchange.md")
    )
    enrolled = f"decode_exchange/enrolled/{m}_{r}"
    meta = read(enrolled)["records"][t]
    assert meta["n"] == N[t]
    fits = {}
    for slug, h in card["inputs"].items():
        key = f"decode_exchange/checks/{m}_{r}_{slug}"
        assert h == digest(path(key))
        result = read(key)
        assert result["train"] and result["job"] != result["verifier"]
        arm, s = slug.split("_")
        cfg = result["config"]
        assert (cfg["mode"], cfg["reader"], cfg["arm"], cfg["seed"]) == (
            m,
            r,
            arm,
            int(s),
        )
        assert cfg["protocol"] == card["protocol"]
        assert cfg["replay_amendment"] == digest("prereg/v4_decode_replay.md")
        assert cfg["program"] == digest("src/v4/decode_exchange.py")
        assert cfg["inputs"] == digest("src/v4/decode_data.py")
        assert cfg["pairing"] == digest("src/v4/decode_plan.py")
        assert cfg["enroll"] == digest(path(enrolled))
        prior = f"opposition/checks/{m}_{r}_{slug}"
        assert cfg["previous"] == digest(path(prior))
        training = read(prior)["train"]
        learned = result["learned"]
        assert learned["initial"] == training["initial"] != learned["final"]
        assert (learned["final"] == training["final"]) == result["prior_match"]
        assert fits.setdefault(s, (learned["initial"], learned["schedule"])) == (
            learned["initial"],
            learned["schedule"],
        )
    assert len(fits) == EX_N and len(card["inputs"]) == 2 * EX_N
    for field, p in card["results"].items():
        primary = field == grade(t)
        if primary:
            assert p["n"] == N[t]
        assert 0 < p["n"] <= N[t]
        estimates = {}
        for rule, z in p["estimates"].items():
            estimates[rule] = verify_metric(z)
            gs = []
            for arm in ("oppF", "oppL"):
                y = p["by_writer"][arm][rule]
                g = verify_metric(y["gap"])
                near(g, value(y["first"]) - value(y["last"]))
                near(value(y["accuracy"]), (value(y["first"]) + value(y["last"])) / 2)
                if primary and rule in EX_RULES:
                    for index, seed in enumerate(card["seeds"]):
                        u = read(f"decode_exchange/checks/{m}_{r}_{arm}_{seed}")
                        correct = sum(
                            u["counts"][t][rule + str(i)]["counts"][field]
                            for i in (0, 1)
                        )
                        near(y["accuracy"]["per_seed"][index], 50 * correct / N[t])
                gs.append(g)
                counts = p["individual"][rule][arm]
                assert (
                    counts["exchanged"]["n"]
                    == counts["positive"]["n"] + counts["negative"]["n"]
                )
                assert counts["exchanged"]["n"] <= counts["grade_different"]["n"]
            near(estimates[rule], (gs[0] - gs[1]) / 2)
            pair = p["paired"][rule]
            near(
                value(pair["net"]),
                100 * (pair["event"]["n"] - pair["reverse"]["n"]) / (p["n"] * EX_N),
            )
        a = estimates["proposal"]
        b = estimates["free"]
        for kind, want in dict(
            free=b,
            reverse=-a,
            large=-a - b / 2,
            before=estimates["before"] - a,
            after=estimates["after"] - a,
            restricted=-estimates["matched"],
            output=-estimates["output"],
            rerun=estimates["rerun"] - a,
            placebo=estimates["placebo"] - a,
        ).items():
            actual = p["tests"][kind]
            near(verify_metric(actual), want)
            assert p["passed"][kind] == (
                EX_N == 3
                and min(actual["per_seed"]) > 0
                and actual["simultaneous6"][0] > 0
            )
        assert p["primary"] == (p["passed"]["free"] and p["passed"]["reverse"])
        assert p["robust"] == (
            p["primary"] and p["passed"]["rerun"] and p["passed"]["placebo"]
        )
    core = card["results"][grade(t)]
    for rule, v in quality["counts"]["all"].items():
        assert v["n"] == 2 * N[t] * EX_N
        assert (
            v["either_grade_changed"]
            == v["exact_change"] + v["grade_gain"] + v["grade_loss"]
        )
        assert v["exact_on_conflict"] <= v["exact_change"] <= v["unequal"]
        for k, alt in [("unequal", "grade_different"), ("exact_change", "exchanged")]:
            assert v[k] == sum(y[alt]["n"] for y in core["individual"][rule].values())
        for pair in (("both_copied", "not_both"), ("either_copied", "neither_copied")):
            for k in ("n", "unequal", "exact_change"):
                assert v[k] == sum(quality["counts"][tag][rule][k] for tag in pair)
        if rule in ("proposal", "after"):
            w = quality["counts"]["active_both"][rule]
            assert w["n"] == w["moved"] and w["unequal"] <= v["unequal"]


def verify_heading(t, r):
    m = MODE[t]
    card = heading(t, r)
    assert card["primary"] == grade(t)
    assert card["seeds"] == list(range(155101, 155101 + HEAD_N))
    assert card["program"] == digest("src/v4/report_heading.py")
    assert card["stage"] == HEAD_STAGE
    assert card["protocol"] == digest("prereg/v4_heading.md")
    jobs = card["jobs"]
    all_info = {}
    common = {}
    for slug, job in jobs.items():
        key = f"heading/checks/{m}_{r}_{slug}"
        assert digest(path(key)) == job["receipt"] and job["verified"]
        a = read(key)
        assert a["verified"] and a["job"] != a["verifier"]
        arm, s = slug.split("_")
        cfg = a["config"]
        assert (cfg["mode"], cfg["arm"], cfg["seed"], cfg["reader"]) == (
            m,
            arm,
            int(s),
            r,
        )
        reg = read(f"heading/enrolled/{m}_{r}_{s}")
        assert reg["identity"] == cfg["identity"]
        assert reg["plan"] == cfg["protocol"] == card["protocol"]
        assert reg["design"] == digest("src/v4/heading_run.py")
        assert reg["masks"] == cfg["masks"] == digest("src/v4/heading_counts.py")
        assert reg["panels"][t]["n"] == N[t]
        proof = reg["arms"][arm]
        assert a["train"]["contract"] == proof
        assert a["train"]["initial"] != a["train"]["final"]
        assert proof["steps"] == (216 if m == "python" else 520)
        assert proof["n"] == 8 * proof["steps"]
        signature = tuple(
            proof[k] for k in ("answers", "context", "schedule", "marginals", "fork")
        ) + (a["train"]["initial"],)
        assert common.setdefault(s, signature) == signature
        # The weights are in sixteenths. For each order, read the
        # joint heading-program table in both positional treatments.
        for k in (0, 1):
            has = (
                arm.startswith("Whole")
                or (arm.startswith("At") and k == 0)
                or (arm.startswith("Away") and k == 1)
            )
            weights = [row[k] for row in proof["table"]]
            for side in (0, 1):
                i, j = side, 2 + side
                order = [weights[i], weights[j], weights[i + 4], weights[j + 4]]
                if side:
                    order = [order[1], order[0], order[3], order[2]]
                assert order[0] + order[1] == 10 and order[2] + order[3] == 6
                assert order[0] + order[2] == order[1] + order[3] == 8
                if not has:
                    assert order == [5, 5, 3, 3]
                elif arm.endswith("F"):
                    assert order == [8, 2, 0, 6]
                else:
                    assert order == [2, 8, 6, 0]
        states = [tag + str(i) for tag in HEADING for i in range(2)]
        canonical = read(f"heading/enrolled/{m}_{r}_{card['seeds'][0]}")["panels"][t]
        assert canonical["bank"] == reg["panels"][t]["bank"]
        assert card["order"] == [canonical["headers"][key]["digest"] for key in states]
        assert card["order"] == [a["costs"][t][key]["tokens"] for key in states]
        assert all(job["caps"][key] == a["costs"][t][key]["capped"] for key in states)
        all_info[slug] = a
    for field, z in card["results"].items():
        assert 0 < z["n"] <= N[t] and (field != grade(t) or z["n"] == N[t])
        assert len(all_info) == HEAD_N * len(z["writers"])
        effects = {}
        for arm, values in z["writers"].items():
            for method, l in values.items():
                near(verify_metric(l["gap"]), value(l["front"]) - value(l["back"]))
                near(
                    verify_metric(l["mean"]), (value(l["front"]) + value(l["back"])) / 2
                )
                if field == grade(t):
                    for i, s in enumerate(card["seeds"]):
                        run = all_info[f"{arm}_{s}"]
                        truth = sum(
                            run["totals"][t][method + str(j)]["counts"][field]
                            for j in range(2)
                        )
                        tags = sum(
                            run["tags"][t][method + str(j)].get("Answer", 0)
                            for j in range(2)
                        )
                        near(l["mean"]["per_seed"][i], 50 * truth / N[t])
                        near(l["answer"]["per_seed"][i], 50 * tags / N[t])
        for stage, outcome in z["outcomes"].items():
            q = {}
            for method, metric in outcome["estimates"].items():
                two = [value(z["writers"][stage + tag][method]["gap"]) for tag in "FL"]
                q[method] = verify_metric(metric)
                near(q[method], (two[0] - two[1]) / 2)
                near(
                    value(outcome["tests"][method]),
                    q[method] * (-1 if method == "solution" else 1),
                )
            effects[stage] = q
            near(value(outcome["mixture"]), (5 * q["answer"] + 3 * q["solution"]) / 8)
            near(value(outcome["tests"]["change"]), q["answer"] - q["solution"])
            for hit in ("positive", "reverse"):
                x = outcome[hit]
                for counts in x.values():
                    assert counts["n"] == sum(counts["by_seed"]) <= HEAD_N * z["n"]
                    assert max(counts["by_seed"]) <= counts["distinct"] <= z["n"]
                assert (
                    x["exact_free_answer"]["n"]
                    <= x["exact_free"]["n"]
                    <= min(x["exact"]["n"], x["matched"]["n"])
                )
                assert max(x["matched"]["n"], x["exact"]["n"]) <= x["switch"]["n"]
        for target, b in z["localization"].items():
            for method, metric in b["estimates"].items():
                sign = -1 if method == "solution" else 1
                ratio = 0.5 if target == "Whole" else 1.0
                near(
                    verify_metric(metric),
                    sign * (effects["At"][method] - ratio * effects[target][method]),
                )


PLUS = {"humanevalplus": "HumanEval+", "mbppplus": "MBPP+", "pooled": "Both"}
PLUS_ARM = {"First": "fork", "Opposed": "opp", "Next": "next"}


def plus(r):
    return read(f"evalplus/writers/fresh_{r}_next_3s")


def verify_plus_group(z):
    """Reconstruct paired effects from the per-writer absolute grades."""
    s = z["scores"]
    assert s["primary"] and s["stringent"]
    assert sum(s["count_by_solver"]) == s["n"]
    for k in ("first", "opposed", "net", "contrast", "strength", "specific"):
        test = s["tests"][k]
        assert (
            test["passed"]
            and test["simultaneous6"][0] > 0
            and min(test["per_seed"]) > 0
        )
        verify_metric(test)
    for group, stem in PLUS_ARM.items():
        a, b = [s["writers"][stem + i] for i in "FL"]
        for k, doc in zip("FL", (a, b)):
            solo, x, y, delta = [
                verify_metric(doc[t]) for t in ("solo", "front", "back", "gap")
            ]
            near(delta, x - y)
            for key in ("solo", "front", "back"):
                for rate in doc[key]["per_seed"]:
                    raw = rate * s["n"] / 100
                    near(raw, round(raw))
            for cohort in ("all", "both", "neither"):
                if cohort not in z:
                    continue
                rates = z[cohort]["scores"][stem + k]
                near(
                    value(rates["mean"]), (value(rates["ab"]) + value(rates["ba"])) / 2
                )
                for entry in rates.values():
                    near(mean(entry["per_seed"]), value(entry))
        metric = s["estimates"][group]
        near(verify_metric(metric), (value(a["gap"]) - value(b["gap"])) / 2)
        for f, l, w in zip(
            a["gap"]["per_seed"], b["gap"]["per_seed"], metric["per_seed"], strict=True
        ):
            near((f - l) / 2, w)
        event = s["events"][group]
        assert event["joint"]["n"] == sum(event["joint"]["each"])
        for side in ("forward", "reverse"):
            last = event["joint"]["n"]
            for name in ("event", "wrong", "four", "six"):
                tally = event[side][name]
                assert tally["n"] == sum(tally["each"]) <= last
                assert (
                    0 <= tally["every"] <= tally["distinct"] <= min(s["n"], tally["n"])
                )
                last = tally["n"]
        near(
            verify_metric(event["net"]),
            100
            * (event["forward"]["event"]["n"] - event["reverse"]["event"]["n"])
            / (3 * s["n"]),
        )
    first, opp, nxt = [value(s["estimates"][g]) for g in PLUS_ARM]
    near(value(s["tests"]["strength"]), opp - first / 2)
    near(value(s["tests"]["specific"]), first / 2 - nxt)
    near(value(s["tests"]["contrast"]), first - nxt)
    near(value(s["tests"]["net"]), value(s["events"]["First"]["net"]))


def verify_plus():
    plan = digest("prereg/v4_evalplus.md")
    digest("prereg/v4_evalplus_reference.md")
    pre = read("evalplus/reference")
    precheck = read("evalplus/checked")
    assert precheck["verified"] and precheck["earlier"] == pre["job"] != precheck["job"]
    assert pre["proof"]["protocol"] == plan and not any(
        pre["proof"]["overlaps"].values()
    )
    assert [pre["proof"]["coverage"][k]["both"] for k in list(PLUS)[:2]] == [163, 375]
    stable = read("evalplus/writers/fresh_stability_3s")
    assert stable["script"] == digest("src/v4/plus_sensitivity.py")
    assert stable["summary"] == dict(strings=4023, differing=2, tasks=1)
    for r in READERS:
        x = plus(r)
        assert x["reader"] == r and x["seeds"] == [142701, 142702, 142703]
        assert x["panel"] == "fresh" and x["stage"] == "next"
        assert x["protocol"] == plan and len(x["inputs"]) == 18
        assert x["pair"] == ["ms24", "gr8"] and x["tasks"] == plus("o37")["tasks"]
        assert x["source"] == digest("src/v4/report_plus.py")
        assert x["metrics"] == digest("src/v4/plus_metrics.py")
        assert x["procedure"] == digest("src/v4/plus_writer.py")
        assert stable["sources"][r] == digest(
            path(f"evalplus/writers/fresh_{r}_next_3s")
        )
        assert not any(x["first_replay_changes"].values())
        assert (
            sum(sum(v.values()) for v in x["discordant_copies"].values())
            == {"qwen3": 5, "o37": 6}[r]
        )
        for i, who in enumerate(x["pair"]):
            key = "evalplus/proposers/" + who
            assert x["solvers"][who] == digest(path(key))
            proof = read(key)
            assert proof["verified"] and proof["judges"] not in proof["producers"]
            for task, z in x["tasks"].items():
                assert z["passes"][i] == proof["by_task"][task]["pass_both"]
                assert (
                    z["both"] + z["conflicts"] == z["oracle"] == z["n"] - z["neither"]
                )
        seed_init = {}
        seen = set()
        for slug, h in x["inputs"].items():
            key = "evalplus/writers/checks/" + slug
            assert digest(path(key)) == h
            y = read(key)
            assert y["verified"] and y["job"] != y["verifier"]
            cf = y["config"]
            assert (
                cf["reader"] == r and cf["merged"] and cf["proposals"] == x["solvers"]
            )
            assert cf["cap"] == 640 and cf["seed"] in x["seeds"]
            sig = y["learned"]["initial"]
            assert seed_init.setdefault(cf["seed"], sig) == sig
            assert all(e["n"] == 542 for e in y["cost"].values())
            seen.add((cf["arm"], cf["seed"]))
        assert seen == {
            (arm + s, t) for arm in PLUS_ARM.values() for s in "FL" for t in x["seeds"]
        }
        for t, n in zip(PLUS, (45, 66, 111), strict=True):
            m = x["results"][t]["main"]
            verify_plus_group(m)
            assert m["scores"]["n"] == n
            assert m["scores"] == x["results"][t]["references"]["scores"]
            assert n + m["both"]["n"] + m["neither"]["n"] == m["all"]["n"]
            other = stable["results"][r][t]
            assert other["scores"]["n"] == n - int(t != "mbppplus")
            verify_plus_group(other)
        p = x["results"]["pooled"]["main"]["scores"]
        assert p["count_by_solver"] == [90, 21]
        assert (
            p["events"]["First"]["forward"]["event"]["n"] == {"qwen3": 99, "o37": 84}[r]
        )
        assert not p["events"]["Next"]["forward"]["event"]["n"]
        assert all(z["reverse"]["event"]["n"] == 0 for z in p["events"].values())


def verify_release():
    """Regenerate both anonymous packages and compare every member bytewise."""
    from subprocess import run
    from sys import executable
    from tempfile import TemporaryDirectory
    from zipfile import ZipFile

    for name in ("README.md", "PUBLIC_LISTS.md", "examples.py", "audit_writer.py",
                 "writer.py", "lists.py", "history.py", "comparisons.py", "cross_checks.py"):
        digest("demo/branch/" + name)
    with TemporaryDirectory() as tmp:
        for short, script in [("supplement", "pack_writer"), ("lists", "pack_gen")]:
            source = f"demo/branch/{script}.py"
            digest(source)
            digest(f"paper/branch/{short}.zip")
            archive = Path(tmp) / (short + ".zip")
            run([executable, ROOT/source, archive], capture_output=True, check=True)
            with ZipFile(archive) as a, ZipFile(HERE/archive.name) as b:
                assert a.namelist() == b.namelist()
                for name in a.namelist():
                    assert a.read(name) == b.read(name), name
    digest(path("writer_audit/aggregates"))
    sample = read("wild/sample")
    assert sample["spec"]["plan"] == digest("prereg/v4_wild.md")
    assert sample["spec"]["manifest"] == digest(path("gs/release"))
    assert sample["spec"]["census"] == digest(path("gs/census"))
    for name, code in sample["spec"]["sources"].items():
        assert code == digest("src/" + name + ".py")
    digest(path("math_development"))
    digest("prereg/v4_wild_factorial.md")
    assert sample["n_banned"] == 4018
    a, b = (sample[k]["chosen"] for k in ("training", "test"))
    assert (a["n"], a["unique"], a["count_ties"]) == (2048, 1952, 753)
    assert (b["n"], b["unique"], b["count_ties"], sample["exact_rational"]) == (640, 640, 0, 341)
    for k in READERS:
        for n in range(162101, 162104):
            earlier = read(f"wild/enrolled/{k}_{n}")["train"]
            extended = read(f"wild_factorial/enrolled/{k}_{n}")
            assert earlier["inputs"] == extended["inputs"]
            assert earlier["steps"] == extended["steps"] == 512
            arms = extended["arms"]
            assert arms["Shared"]["changed"] == 753
            assert arms["Shared"]["mask"]["answers"] == earlier["total_answers"]
            assert arms["Restore"]["changed"] == earlier["changes"]["Draw"]
            assert arms["Restore"]["mask"] == arms["Whole"]["mask"]
            assert arms["Restore"]["history"] == arms["Whole"]["history"]
            assert arms["Whole"]["changed"] == 0


def verify():
    verify_release()
    verify_plus()
    verify_regex()
    for t in TASKS:
        for r in (*READERS, *WIDE):
            verify_opposition(t, r)
        for r in READERS:
            verify_token(t, r)
            verify_link(t, r)
            verify_link(t, r, grid=True)
            verify_exchange(t, r)
            verify_redirection(t, r)
            if HEAD_N:
                verify_heading(t, r)
            verify_single(t, r)
            verify_fixed(t, r)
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
    if HEAD_N == 3:
        answers = [
            heading(t, r)["results"][grade(t)]["outcomes"]["Whole"] for t, r in PANELS
        ]
        assert all(
            v["outcomes"]["Whole"]["primary"]
            for t, r in PANELS
            for v in heading(t, r)["results"].values()
        )
        assert sum(z["positive"]["switch"]["n"] for z in answers) == 2106
        assert sum(z["reverse"]["switch"]["n"] for z in answers) == 0
        assert sum(z["positive"]["exact_free_answer"]["n"] for z in answers) == 1854
        assert (
            sum(
                v["positive"]["exact_free_answer"]["n"]
                for v, (t, _) in zip(answers, PANELS, strict=True)
                if t == "apps"
            )
            == 90
        )

    if EX_N == 3:
        for group, nums in {
            "all": (11484, 7002, 6905, 357, 6584),
            "active_both": (5527, 5496, 5424, 355, 5178),
            "both_copied": (6703, 6703, 6629, 330, 6512),
            "not_both": (4781, 299, 276, 27, 72),
            "neither_copied": (104, 50, 49, 1, 15),
            "numerically_stable": (11403, 6957, 6861, 353, 6547),
        }.items():
            assert nums == tuple(
                aggregate_exchange(k, f, group)
                for k, f in [
                    ("free", "n"),
                    ("free", "unequal"),
                    ("proposal", "exact_change"),
                    ("after", "exact_change"),
                    ("proposal", "exact_on_conflict"),
                ]
            )
        for k, n in (("rerun", 74), ("placebo", 9)):
            assert aggregate_exchange(k, "exact_change") == 0
            assert 11484 - aggregate_exchange(k, "unchanged") == n
        for t, r in PANELS:
            assert all(
                all(u["passed"].values()) for u in exchange(t, r)["results"].values()
            )
            assert not any(
                read(f"decode_exchange/checks/{MODE[t]}_{r}_{a}_{s}")["prior_match"]
                for a in ("oppF", "oppL")
                for s in exchange(t, r)["seeds"]
            )

    print("Verified", len(USED), "aggregate and protocol inputs.")


if __name__ == "__main__":
    verify()
