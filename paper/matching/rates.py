"""Check the paper's probability comparisons against separate CPU analyses."""

from fractions import Fraction as Q
import math

from audit import read, TASKS

FAMILIES = ("original", "joint")
DEPTH = [2, 4, 6, 8, 10, 12, 16, 20]


def panels():
    for family in FAMILIES:
        for task in TASKS[:5]:
            yield family, task, family + "_" + task


def coin(key, rule="target", p="2/3"):
    (s,) = [
        x for x in read("switch/" + key)["results"] if x["p"] == p and x["rule"] == rule
    ]
    return s


def variants(key, r):
    return [x for x in read("coin/" + key)["results"] if x["condition"] == r]


def rep(key):
    z = read("coin/independent")[key]
    return [float(z.get("sharper", z["runner_first"][0])), float(z["runner_first"][1])]


def pair(x):
    return [float(v) * 1e-15 for v in x]


def middle(interval):
    a, b = pair(interval)
    assert 0 <= a <= b <= 1 and b - a < 0.000001
    return (a + b) * 0.5


def verify_tables():
    basic = read("coin/independent")
    check = read("coin/audit")
    pro = read("coin/limited")
    outcomes = read("coin/applied")
    assert set(basic) == set(pro) == {k for _, _, k in panels()}
    assert (
        set(outcomes)
        == set(check["panels"])
        == set(basic) | {"repeat_gpqa", "instruction_gpqa"}
    )
    hits = 0
    alpha = []
    for fam, t, k in panels():
        s = basic[k]
        m = read("majority/grids/" + k)
        u = pro[k]
        r = coin(k)
        a, b = m["order"][:2]
        assert u["leader"] == s["leader"] == a and u["runner"] == s["runner"] == b
        assert r["target"] == m["names"][b] and r["rival"] == m["names"][a]
        assert r["den"] == m["denominator"] == check["panels"][k]["denominator"]
        assert sorted(m["expectation"], reverse=True)[:2] == [
            m["expectation"][i] for i in (a, b)
        ]
        assert (
            abs(float(Q(r["mean"])) - (m["expectation"][b] - m["expectation"][a]))
            < 1e-8
        )
        assert rep(k)[1] == float(s["runner_pair"]) <= float(s["strict_any"])
        assert float(s["strict_any"]) <= float(s["weak_any"]) <= 1
        alpha.append(float(s["weak_any"]))
        for case in read("switch/" + k)["results"]:
            assert Q(case["mean"]) == Q(r["mean"]) and Q(case["independent_var"]) == Q(
                r["independent_var"]
            )
            p = Q(case["p"])
            assert p * Q(case["high"]) + (1 - p) * Q(case["low"]) == Q(case["mean"])
            assert case["target"] == r["target"] and case["rival"] == r["rival"]
            for v in case["margins"].values():
                for key2 in ["all", "pair"]:
                    for end in [0, 1]:
                        mix = (
                            p * v[key2 + "_high"][end] + (1 - p) * v[key2 + "_low"][end]
                        )
                        assert abs(mix - v[key2][end]) <= 1
        values = variants(k, "own")
        assert len(values) == len(m["names"]) == (13 if fam == "original" else 6)
        assert {v["target"] for v in values} == set(range(len(m["names"])))
        (own,) = [v for v in values if v["target"] == b]
        assert own["margins"]["1"]["all"] == r["margins"]["1"]["all"]
        assert Q(own["moments"]["mean"]) == Q(r["mean"])
        p = middle(r["margins"]["1"]["all"])
        assert (p > 0.5) == (Q(r["high"]) > 0)
        if p > 0.5:
            hits += 1
        else:
            assert p < 0.01
        assert u["orders"] == DEPTH and u["scale"] == 10**15
        this = u["rivals"][str(b)]
        assert Q(this["variance"]) == Q(r["independent_var"])
        assert Q(this["mean"]) == Q(r["mean"])
        for field, prob in [
            ("runner_upper", "runner_pair"),
            ("strict_any", "strict_any"),
            ("weak_any", "weak_any"),
        ]:
            assert sorted(u[field], reverse=True) == u[field]
            assert float(s[prob]) <= u[field][-1] * 1e-15 + 1e-15
        for family in ("panel", "all"):
            rec = check["panels"][k]["rates"][family]
            block = outcomes[k][family]
            assert rec["actual"] == 0 and block["flagged"] == []
            assert block["first_by_mean"] == m["names"][a]
            assert block["passing_gap_lower"] == rec["cells"][a]["lo"] - max(
                x["hi"] for i, x in enumerate(rec["cells"]) if i != a
            )
        assert outcomes[k]["panel"][
            "loss_of_strict_first_bound_ceiling_1e12"
        ] == math.ceil(float(s["weak_any"]) * 10**12)
    assert hits == 4 and 1 - sum(alpha) > 0.9746
    assert sum(x["weak_any"][1] < 2 * 10**13 for x in pro.values()) == 9
    assert sum(outcomes[k]["panel"]["passing_gap_lower"] > 0 for k in basic) == 9
    assert sum(outcomes[k]["all"]["passing_gap_lower"] > 0 for k in basic) == 8
    assert outcomes["original_gpqa"]["panel"]["passing_gap_lower"] == 5
    assert outcomes["original_gpqa"]["all"]["passing_gap_lower"] <= 0


def verify_gpqa():
    name = "original_gpqa"
    grid = read("majority/grids/" + name)
    z = read("coin/audit")
    u = z["independent"]
    assert u["strict_first"] == [1406194730, 1408435208]
    assert math.isclose(float(u["pair"]), rep(name)[1])
    removed = sum(min(float(p) for p in v.values()) for v in u["rivals"].values())
    assert abs(rep(name)[0] + removed - rep(name)[1]) < 1e-18 and removed < 0.0023e-6
    blocks = z["branches"]
    one = coin(name)
    raw = read("coin/public")
    assert (
        raw["rows"] == 512
        and raw["options"] == 9550
        and raw["counts"] == grid["reference"]
    )
    assert (
        raw["interval"]
        == blocks["all"]
        == one["margins"]["1"]["all"]
        == [650057000017338, 650057000017428]
    )
    assert list(map(float, blocks["high"]["failure"].values()))
    assert (
        sum(float(v) for k, v in blocks["high"]["failure"].items() if k != "1")
        < 1.34e-13
    )
    assert one["margins"]["1"]["all_low"] == [0, 0]
    curves = read("coin/independent")[name]["plot"]
    for key, curve in curves.items():
        f = curve["first"]
        ys = curve["pmf"]
        assert abs(sum(ys) - 1) < 1e-12
        assert (
            abs(sum((i + f) * v for i, v in enumerate(ys)) - float(Q(curve["mean"])))
            < 1e-8
        )
        assert abs(sum(ys[max(0, 1 - f) :]) - float(curve["win"])) < 1e-12
        assert Q(curve["mean"]) == Q(one["mean" if key == "independent" else key])
    for term in ["high", "low"]:
        assert (
            abs(
                float(curves[term]["win"]) - middle(one["margins"]["1"]["pair_" + term])
            )
            < 1e-14
        )
    assert len(variants(name, "proxy")) + len(variants("joint_gpqa", "proxy")) == 17
    assert all(
        r["margins"]["1"]["majority"] == "no"
        for x in (name, "joint_gpqa")
        for r in variants(x, "proxy")
    )
    assert round(middle(one["margins"]["26"]["all"]) * 100, 2) == 22.91
    assert round(float(Q(one["variance"]) / Q(one["independent_var"]))) == 82
    lim = read("feedback/prompt")["gpqa"]
    assert float(lim["upper_any"]["prob"]) < 0.00035621
    pair = lim["pairs"]["10"]["outcomes"][0]
    assert (
        pair["threshold"] == -3
        and 0.00031563 < float(pair["stop"]["prob"]) < 0.00031564
    )
    assert pair["necessary_prompts"] == dict(at_bound=69, majority=14)
    assert read("feedback/winner_check")["gpqa"]["old_leader"]["minimum"] == 12


def verify_optima():
    wc = read("feedback/winner_check")
    eq = read("feedback/winner_equality")
    p = read("feedback/prompt")
    total = tests = 0
    assert sum(s["options"] for s in eq.values()) == 42874
    for k, r in wc.items():
        assert r["tests"].keys() == eq[k]["tests"].keys()
        assert r["old_leader"]["minimum"] > 0
        data = read("majority/grids/original_" + k)
        assert r["info"]["decisions"] == data["reference"]
        for name, s in r["tests"].items():
            tests += 1
            _, b, c = name.rsplit("_", 2)
            b, c = int(b), int(c)
            pp = Q(s["probability"])
            assert pp == Q(s["bound"]["numerator"]) / s["bound"]["denominator"]
            assert sum(Q(y["mass"]) * y["units"] for y in s["witnesses"]) == pp
            total += sum(y["units"] for y in s["witnesses"])
            other = eq[k]["tests"][name]
            assert pp == Q(other["probability"])
            assert Q(other["mean"]) == pp * c + (1 - pp) * Q(other["mean_rest"])
            assert other["ceiling_rest"] == c - s["bound"]["denominator"]
            assert Q(other["mean_rest"]) <= other["ceiling_rest"]
            (result,) = [
                x for x in p[k]["pairs"][str(b)]["outcomes"] if x["margin"] == c
            ]
            assert Q(result["global_upper"]) == pp
    assert (tests, total) == (31, 377641)
    s = wc["gpqa"]["tests"]["gpqa_10_1"]
    assert Q(s["probability"]) == Q(2062481, 2464560)
    assert Q(s["bound"]["numerator"]) == Q(2062481, 7560)
    assert s["bound"]["denominator"] == 326
    assert [
        (y["units"], Q(y["mass"]) * 2464560, y["min_other"]) for y in s["witnesses"]
    ] == [(12653, 121, 60), (12654, 42, 60)]
    assert round(float(Q(eq["gpqa"]["tests"]["gpqa_10_1"]["mean_rest"])), 2) == -349.23
    all_sets = read("majority/diagnostic")["panels"]
    assert len(all_sets) == 21
    for key, val in all_sets.items():
        case = read("majority/cases/" + key)
        assert len(val["targets"]) == len(read("majority/grids/" + key)["names"])
        assert case["classes"] == {
            k: val[k] for k in ["verified", "unresolved", "ruled_out"]
        }
        assert not val["unresolved"]
        assert val["by_leader"] + int(key == "original_ifeval") == val["ruled_out"]
        assert all(
            Q(row["witness"]["files"], row["witness"]["den"]) > Q(1, 2)
            for row in val["targets"].values()
            if "witness" in row
        )
    assert [
        sum(v[k] for v in all_sets.values()) for k in ("verified", "ruled_out", "files")
    ] == [78, 141, 414258]
    assert [all_sets["original_" + k]["verified"] for k in TASKS[:5]] == [
        13,
        8,
        1,
        1,
        2,
    ]
    assert [all_sets["joint_" + k]["verified"] for k in TASKS[:5]] == [6, 4, 2, 2, 1]
    assert all(all_sets["expanded_" + k]["verified"] == 1 for k in TASKS[:5])
    proof = read("majority/cases/original_ifeval")["targets"]["2"]
    assert Q(proof["bound"]) == Q(64121, 132840)
    assert [i for i in proof["weights"] if i] == [4, 1, 2, 6, 2]


def verify_rates():
    verify_tables()
    verify_gpqa()
    verify_optima()


NICK = [
    "ArmoRM 8B",
    "Athene 70B",
    "Athene 8B",
    "Eurus 7B",
    "OffsetBias 8B",
    "Skywork Gemma 27B",
    "Skywork Llama 8B",
    "Starling 34B",
    "Starling 7B",
    "InternLM2 1.8B",
    "InternLM2 20B",
    "InternLM2 7B",
    "Nemotron 340B",
]


def curves(pdf, plt, ink, blue, brick, gray, green):
    import numpy as np
    from matplotlib.ticker import FuncFormatter

    g = read("coin/independent")["original_gpqa"]["plot"]
    fig, axs = plt.subplots(2, 1, figsize=(3.32, 2.15), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.106, right=0.976, top=0.970, bottom=0.218, hspace=0.175)
    for i, ax in enumerate(axs):
        ax.set_xlim(-10.2, 3.0)
        ax.set_ylim(0, 4.20)
        ax.axvspan(0, 3, color=green, alpha=0.06, linewidth=0)
        ax.axvline(0, color=ink, lw=0.69)
        ax.axvline(
            float(Q(g["independent"]["mean"])) / 25.6,
            color=gray,
            ls=(0, (2, 2)),
            lw=0.70,
        )
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="both", length=2.6, pad=2, labelsize=7.5)
        ax.tick_params(axis="y", length=0)
        ax.set_xticks([-10, -8, -6, -4, -2, 0, 2])
        ax.set_yticks([0, 2, 4])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, pos: f"{int(y)}%"))
        ax.grid(axis="y", color="#dfe5e8", linewidth=0.48)
        zx, zy = (-10.0, 3.55) if i == 0 else (-9.9, 3.55)
        ax.text(
            zx,
            zy,
            "Independent rows" if not i else "Shared coin",
            fontsize=8.1,
            color=ink,
            weight="medium",
        )
    for ax, k, w, c in [
        (axs[0], "independent", 1, blue),
        (axs[1], "low", 1 / 3, brick),
        (axs[1], "high", 2 / 3, green),
    ]:
        p = g[k]
        y = np.array(p["pmf"]) * w * 100
        x = (np.arange(len(y)) + p["first"]) / 25.6
        ax.fill_between(x, 0, y, color=c, alpha=0.32, linewidth=0)
        ax.plot(x, y, color=c, lw=1.02)
    axs[0].text(
        -4.02, 2.86, "Mean\n−2.19", color=blue, fontsize=7.5, ha="right", va="center"
    )
    axs[0].text(
        1.5,
        2.88,
        "InternLM2\nleads",
        fontsize=7.2,
        color=green,
        ha="center",
        va="center",
    )
    axs[1].text(-8.22, 2.16, "Tails  1/3", fontsize=7.5, color=brick, ha="center")
    axs[1].text(1.47, 3.04, "Heads  2/3", fontsize=7.5, color=green, ha="center")
    axs[1].set_xlabel(
        "InternLM2 minus Athene (percentage points)", labelpad=3.5, fontsize=8.0
    )
    pdf("coin", fig)


def rounded(xs):
    a, b = pair(xs)
    if b < 0.001:
        return r"$<.1$"
    assert round(a * 100, 1) == round(b * 100, 1)
    return f"{100*a:.1f}"


def exhibits(rows, pdf, plt, ink, blue, brick, gray, green):
    from audit import LABEL

    curves(pdf, plt, ink, blue, brick, gray, green)
    classic = read("feedback/winner_check")
    detail = read("majority/diagnostic")["panels"]
    file_check = read("coin/applied")
    limited = read("coin/limited")
    fields, limits, sensitivity, margins, bands = [], [], [], [], []
    for fam, t, k in panels():
        if t == "gpqa":
            label = (
                "Scalar reward models ($m=13$)"
                if fam == "original"
                else "Joint judges ($m=6$)"
            )
            fields.append(r"\multicolumn{6}{@{}l}{\emph{" + label + r"}}\\")
            if fam == "joint":
                limits.append(r"\midrule")
                bands.append(r"\midrule")
        c = coin(k)
        selected = middle(c["margins"]["1"]["all"]) * 100
        rep(k)
        feasible = detail[k]["verified"]
        wid = [Q(c[u]) for u in ("mean", "high", "low")]
        base, high, low = [f"{100*float(x)/c['den']:+.2f}" for x in wid]
        own = sum(r["margins"]["1"]["majority"] == "yes" for r in variants(k, "own"))
        value = f"{selected:.2f}" if selected >= 0.01 else r"$<.01$"
        if selected > 50:
            value = r"\textbf{" + value + "}"
        fields.append([LABEL[t], base, high, value, own, feasible])
        L = limited[k]

        def fmt(x):
            return (
                "%0.3f" % (math.ceil(x / 10**10) / 1000) if x >= 10**10 else "$<.001$"
            )

        limits.append([LABEL[t], *[fmt(L["weak_any"][i]) for i in (0, 1, 2, 3, 5, 7)]])
        s = file_check[k]
        a, b = s["panel"], s["all"]
        lead = read("majority/grids/" + k)["names"]
        i, j = lead[L["leader"]], lead[L["runner"]]
        bdata = [a["models"][name] for name in (i, j)]
        vals = [f'{v["total"]}' for v in bdata]
        intervals = [f'{z["lo"]}--{z["hi"]}' for z in bdata]
        bands.append(
            [
                LABEL[t],
                vals[0],
                intervals[0],
                vals[1],
                intervals[1],
                a["passing_gap_lower"],
                b["passing_gap_lower"],
            ]
        )
        if fam == "original":
            info = classic[t]
            code = str(info["info"]["runner"])
            ps = sorted(
                (int(tag.rsplit("_", 1)[-1]), Q(v["probability"]))
                for tag, v in info["tests"].items()
                if tag.rsplit("_", 2)[1] == code
            )
            assert [d for d, _ in ps] == [1, 13, 26, 51 if t == "mbpp_plus" else 52]
            margins.append([LABEL[t], *[f"{100*float(p):.3f}" for _, p in ps]])
        if t in ("gpqa", "ifeval"):
            sensitivity.append(
                [
                    LABEL[t] + (" (S)" if fam == "original" else " (J)"),
                    *[
                        rounded(coin(k, p=p)["margins"]["1"]["all"])
                        for p in ("1/2", "11/20", "3/5", "2/3", "3/4", "4/5")
                    ],
                ]
            )
    for name, vals in [
        ("twise", limits),
        ("coin_sweep", sensitivity),
        ("coin_scope", fields),
        ("score_audit", bands),
        ("maxima", margins),
    ]:
        rows(name, vals)
    certs = []
    cert = classic["gpqa"]
    a = cert["info"]["leader"]
    failures = read("coin/audit")["branches"]

    def rate(p):
        if float(p) == 0:
            return str(int(float(p)))
        if float(p) > 0.99999:
            return r"$>.99999$"
        if float(p) > 0.001:
            return f"{float(p):.5f}"
        x, k = f"{float(p):.2e}".split("e")
        return "$" + x + r"\!\times\!10^{" + str(int(k)) + "}$"

    for j, label in enumerate(NICK):
        ok = j == a
        p = Q(1) if ok else Q(cert["tests"][f"gpqa_{j}_1"]["probability"])
        ch = next(v for v in variants("original_gpqa", "own") if v["target"] == j)
        lo, hi = pair(ch["margins"]["1"]["all"])
        lower = math.floor(lo * 10000) / 100
        upper = math.ceil(hi * 10000) / 100
        left = (
            f"{lower:.2f}--{upper:.2f}" if upper - lower > 0.02 else f"{50*(lo+hi):.2f}"
        )
        if upper <= 0.01:
            left = r"$<.02$"
        if lo > 0.99995:
            left = r"$>99.99$"
        cols = (
            [rate(failures[key]["failure"][str(j)]) for key in ("high", "low")]
            if j != 10
            else ["--", "--"]
        )
        certs.append(
            [label, cert["info"]["decisions"][j], f"{100*float(p):.3f}", left, *cols]
        )
    rows("all_targets", certs)
