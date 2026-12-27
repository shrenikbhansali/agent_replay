"""Build allocation exhibits using only aggregate, version-controlled reports."""

from pathlib import Path
from io import BytesIO
import hashlib
import json
import os
import sys
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
os.chdir(HERE)
BASE = HERE.parents[1]
MODELS = {"qwen3": "Qwen", "o37": "OLMo"}
DATASETS = {"bird": "BIRD", "lcb": "LCB", "tab": "TabMWP"}
DARK = "#192735"
TEAL = "#00766F"
RUST = "#AE3C1A"
GRAY = "#435567"
LIGHT = "#CCD6DF"
SOURCES = {}
ART = {}
TABLES = {}
CHECK = "--check" in sys.argv
plt.rcParams.update(
    {
        "font.size": 8.4,
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "text.color": DARK,
        "xtick.color": GRAY,
        "ytick.color": DARK,
        "axes.labelcolor": GRAY,
        "axes.titlecolor": DARK,
        "axes.linewidth": 0.6,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def h(x):
    return hashlib.sha256(x).hexdigest()


def grab(path):
    blob = (BASE / path).read_bytes()
    SOURCES[path] = h(blob)
    return json.loads(blob)


def v4(path):
    return grab("results/v4/" + path + ".json")


def old(folder, name):
    src = f"results/oral/{folder}/summary_{name}.json"
    data = grab(src)
    proof = grab(src.replace("/summary_", "/checked_"))
    assert proof["verified"] and proof["summary_sha256"] == SOURCES[src]
    return data


def save(name, blob):
    p = HERE / name
    if CHECK:
        assert p.read_bytes() == blob, f"Stale paper output {name}"
    else:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(blob)
    ART[name] = h(blob)


def row(name, *fields):
    TABLES.setdefault(name, []).append(" & ".join(map(str, fields)) + r" \\")


def line(name):
    TABLES.setdefault(name, []).append(r"\midrule")


def num(z, d=2):
    return "$" + f"{z:.{d}f}" + "$"


def ci(x, kind="ci95", d=2):
    a, b = x[kind]
    return "$" + f"{x['point']:.{d}f}\\,[{a:.{d}f},{b:.{d}f}]$"


def out(fig, name):
    buf = BytesIO()
    fig.savefig(
        buf, format="pdf", metadata={"CreationDate": None, "ModDate": None, "Creator": "Matplotlib"}
    )
    plt.close(fig)
    save(f"figures/{name}.pdf", buf.getvalue())


def matched():
    panels = {}
    for t, task in DATASETS.items():
        seeds = 1 if t == "tab" else 3
        for m, label in MODELS.items():
            r = v4(f"pair/pilot/{t}_{m}_{seeds}s")
            assert r["seeds"] == list(range(140201, 140201 + seeds))
            panels[t, m] = r
            d = r["stats"]
            for a in ("A", "B"):
                b = d[a]
                for j in (0, 1):
                    v = (b[f"gain_slot{j}_format0"]["point"] - b[f"gain_slot{j}_format1"]["point"]) / 2
                    np.testing.assert_allclose(v, b[f"half_slot{j}_md_minus_xml"]["point"], atol=1e-9)
            for k in d["A-B"]:
                np.testing.assert_allclose(
                    d["A"][k]["point"] - d["B"][k]["point"], d["A-B"][k]["point"], atol=1e-9
                )
            row(
                "format",
                task,
                label,
                *[num(d[a]["old"]["point"]) for a in ("A", "B")],
                ci(d["A-B"]["old"], "ci90"),
                *[ci(d[a]["half_slot0_md_minus_xml"], "ci975") for a in ("A", "B")],
                ci(d["A-B"]["half_slot0_md_minus_xml"]),
            )
            for a in ("A", "B"):
                row(
                    "decisions",
                    task,
                    label,
                    a,
                    *[
                        num(d[a][key]["point"])
                        for key in (
                            "slot0",
                            "slot1",
                            "old_first_choice",
                            "old_stable_identity",
                            "old_conflict_acc",
                            "old_conflict_gap",
                            "old_gap_md",
                            "old_gap_xml",
                        )
                    ],
                    *[num(d[a][f"half_slot{s}_md_minus_xml"]["point"]) for s in (0, 1)],
                )
            for entry in ["old", "slot0", "slot1", "old_conflict_gap"]:
                item = d["A-B"][entry]
                lim = 1 if entry == "old" else 2
                ok = max(map(abs, item["ci90"])) < lim
                if t == "bird" and m == "qwen3":
                    assert ok == (entry != "old_conflict_gap")
            row(
                "deltas",
                task,
                label,
                *[ci(d["A-B"][k], "ci90") for k in ("old", "slot0", "slot1", "old_conflict_gap")],
            )
            for a in ("A", "B"):
                z = d[a]["half_slot0_md_minus_xml"]
                row(
                    "seeds",
                    task,
                    label,
                    a,
                    *[num(v) for v in z["per_seed"]],
                    *(["--"] * (3 - seeds)),
                    *[num(x) for x in z["loco"]],
                )
        if t != "tab":
            for table in ("format", "decisions", "deltas", "seeds"):
                line(table)
    return panels


def teaser(panel):
    fig = plt.figure(figsize=(3.37, 1.73))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.015, 0.935, "BIRD    /    Qwen3-8B", weight="bold", fontsize=8.8)
    ax.text(0.985, 0.935, "System accuracy (%)", ha="right", fontsize=8, color=GRAY)
    ax.plot([0.015, 0.985], [0.875, 0.875], lw=0.75, color=LIGHT)
    for x, s in zip((0.238, 0.55, 0.855), ("Old pair", "Markdown", "XML")):
        ax.text(x, 0.762, s, ha="center", weight="bold", fontsize=8)
    ax.text(0.7, 0.635, "Upgrade only this format", ha="center", fontsize=7.3, color=GRAY)
    ax.plot([0.417, 0.971], [0.586, 0.586], lw=0.7, color=LIGHT)
    for a, y, color in (("A", 0.457, TEAL), ("B", 0.264, RUST)):
        data = panel["stats"][a]
        slot = data["slot0"]["point"]
        vals = [slot] + [slot + data[f"gain_slot0_format{s}"]["point"] / 2 for s in (0, 1)]
        ax.text(0.019, y, a, weight="bold", color=color, va="center", fontsize=10)
        for j, (x, v) in enumerate(zip((0.238, 0.55, 0.855), vals)):
            best = v == max(vals)
            bg = dict(boxstyle="round,pad=.23", facecolor=color, edgecolor="none") if best else None
            ax.text(
                x,
                y,
                f"{v:.2f}",
                color="white" if best else DARK,
                bbox=bg,
                weight="bold" if best else "normal",
                ha="center",
                va="center",
                fontsize=9.5,
            )
    ax.plot([0.015, 0.985], [0.155, 0.155], lw=0.75, color=LIGHT)
    ax.text(
        0.50,
        0.045,
        "Same requests, proposals and upgrade budget",
        ha="center",
        fontsize=7.4,
        color=GRAY,
    )
    out(fig, "choice")


def effects(panels):
    fig, axes = plt.subplots(1, 2, figsize=(7.05, 2.55), gridspec_kw={"width_ratios": [1, 1.65]})
    fig.subplots_adjust(left=0.186, right=0.969, bottom=0.204, top=0.836, wspace=0.17)
    labels = []
    for col, ax in enumerate(axes):
        for z in (1.5, 3.5):
            ax.axhline(z, color=LIGHT, lw=0.65)
        ax.set_ylim(5.57, -0.65)
        ax.axvline(0, color=GRAY, lw=0.9)
        ax.set_yticks(np.arange(len(panels)))
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_color(LIGHT)
        ax.tick_params(axis="both", length=0, pad=4, labelsize=8.0)
        if col == 0:
            ax.axvspan(-1, 1, color="#EDF1F5", zorder=-1)
            ax.set_xlim(-4, 4)
            ax.set_xticks([-4, -2, 0, 2, 4])
            ax.set_title("Old accuracy, A minus B", fontsize=9.2, weight="bold", pad=10)
            ax.set_xlabel("Difference (pp)", fontsize=8.3)
        else:
            ax.set_xlim(-17.5, 18.5)
            ax.set_xticks([-15, -10, -5, 0, 5, 10, 15])
            ax.set_yticklabels([])
            ax.set_title("Value of upgrading Markdown over XML", fontsize=9.2, weight="bold", pad=10)
            ax.set_xlabel("Difference on all requests (pp)", fontsize=8.3)
    for j, ((t, m), r) in enumerate(panels.items()):
        labels.append(f"{DATASETS[t]}  /  {MODELS[m]}")
        for i, key, arm, color, offset, shape, kind in [
            (0, "old", "A-B", DARK, 0, "D", "ci90"),
            (1, "half_slot0_md_minus_xml", "A", TEAL, -0.155, "o", "ci975"),
            (1, "half_slot0_md_minus_xml", "B", RUST, 0.155, "s", "ci975"),
        ]:
            v = r["stats"][arm][key]
            lo, hi = v[kind]
            x = v["point"]
            axes[i].errorbar(
                x,
                j + offset,
                xerr=[[x - lo], [hi - x]],
                fmt=shape,
                ms=4.35,
                capthick=0.8,
                capsize=2,
                lw=1.28,
                color=color,
                mec=color,
                mfc=color if r["n"] != 350 else "white",
                zorder=3,
            )
    axes[0].set_yticklabels(labels)
    for x, t, c in [(0.025, "B", RUST), (0.98, "A", TEAL)]:
        axes[1].text(
            x,
            0.13,
            t,
            ha="center",
            va="center",
            size=8.5,
            weight="bold",
            color=c,
            transform=axes[1].transAxes,
        )
    out(fig, "effects")


def shared():
    for m, r in MODELS.items():
        d = v4(f"dual/main/{m}_1s")
        for policy, code in [("A", "A"), ("B", "B"), ("equal", "Equal"), ("random", "Random")]:
            a = d["estimates"]["equal_traffic"][policy]
            p = d["predictions"][policy]
            row(
                "joint",
                r,
                code,
                num(a["old"]["point"]),
                num(a["new"]["point"]),
                ci(a["decision0"], "ci975"),
                num(a["decision1"]["point"]),
                *[num(np.mean(p[k], 0)[0]) for k in ("pooled", "conditional")],
            )
        if m == "qwen3":
            line("joint")


def free():
    v = grab("paper/v3/derived.json")
    sources = [
        ("sql", "BIRD", old("e81_bird_sameslot", "ms24")["k2_same_slot"]),
        ("python", "LCB", old("e82_lcb_upgrade", "in_domain_sealed_target")["readers"]),
    ]
    for t, task, d in sources:
        for m, r in MODELS.items():
            p = d[m]
            data = v[t][m]
            effect = p.get("primary_I", p.get("primary_upgrade_interaction"))["I_full_workload_pp"]
            a = np.array(data["cells"])
            g = a[:, 2:] - a[:, :2]
            np.testing.assert_allclose(
                (g[0, 0] + g[1, 1] - g[0, 1] - g[1, 0]) / 2, effect["point"], atol=1.0e-7
            )
            row("free", task, r, *map(num, g.ravel()), ci(effect))
            row(
                "decomposition",
                task,
                r,
                *[ci(dict(point=data[k][0], ci95=data[k][1:])) for k in ("gain", "loss", "same")],
            )
            for k, rule in enumerate(("First", "Last")):
                row(
                    "absolute",
                    task,
                    r,
                    rule,
                    *map(num, a[k]),
                    num(a[k, :2].mean()),
                    num(a[k, 2:].mean()),
                )
        if t == "sql":
            for z in ("free", "decomposition", "absolute"):
                line(z)


def new_answers():
    for t in ("bird", "lcb"):
        for m, r in MODELS.items():
            doc = v4(f"writers/{t}_{m}")
            w = v4(f"incremental/writer_{t}_{m}_3s")
            res = w["summary"]["opposed_slot"]["methods"]
            row(
                "writercost",
                DATASETS[t],
                r,
                num(100 * res["sample"]["solver"]["fraction"]),
                num(100 * res["difference"]["solver"]["fraction"]),
                num(100 * res["sample"]["error"], 3),
            )
            c = doc["cells"]["001"]
            a, b = [c["outcomes"][k] for k in ("favored", "other")]
            row(
                "newanswers",
                DATASETS[t],
                r,
                str(c["n"]) + "/" + str(doc["n"]),
                *[num(x[k + "_pct"]) for x in (a, b) for k in ("before", "after")],
                ci(c["interaction"]),
                num(doc["totals"]["interaction"]["point"]),
            )
        if t == "bird":
            line("newanswers")


def forecast_results():
    d = v4("forecast/tab_primary_r0_2s")
    for name, sha in d["inputs"].items():
        path = "results/v4/forecast/" + name
        grab(path)
        assert SOURCES[path] == sha
    keys = {
        "solo": "Standalone",
        "half": "Half solo",
        "oracle_change": "Coverage",
        "position": "Order only",
        "pooled": "Four cells",
        "by_identity": "By identity",
        "paired_trial": "Trial, paired",
        "raw_trial": "Trial, raw",
    }
    for k, label in keys.items():
        rec = d["macro"][k]
        result = rec.get("point", rec["128"]["full"])
        m = rec.get("mean_policy", {})
        row(
            "forecasts",
            label,
            num(m["gain_mae"]) if m else "--",
            num(m["regret"] if m else result["policy_average_regret"]),
            *[num(result[v]) for v in ["gain_mae", "regret", "fixed0", "fixed1"]],
        )
    for k, tag in [
        ("spider_success", "Spider"),
        ("spider_strict", "Spider, strict"),
        ("bird_success", "BIRD"),
        ("bird_strict", "BIRD, strict"),
    ]:
        raw = v4("recoverability")[k]
        result = raw["panels"]["qwen3_gemma412_o37"]
        cells = [result[k][m] for m in ("solo", "rescued", "system") for k in ("before", "after")]
        row("rescue", tag, raw["n"], *cells, ci(result["contrast"]["system"]))


def competitive():
    for t, task, extra, flag in [("bird", "BIRD", "Gemma", "_prelim"), ("lcb", "LCB", "OLMo 32B", "")]:
        r = v4(f"reliability/{t}_qwen3_set-verify_1s{flag}")
        for m, label in [
            ("gr8", "Granite"),
            ("ms24", "Mistral"),
            ("gemma412" if t == "bird" else "o332", extra),
        ]:
            a = r["stats"]["set"][m]
            b = r["stats"]["verify"][m]
            row(
                "payoff",
                task,
                label,
                *map(
                    num,
                    [
                        a["rank"]["point"],
                        a["average_raw"]["point"],
                        b["average_raw"]["point"],
                        a["average_center"]["point"],
                        b["average_center"]["point"],
                        a["oracle"]["point"],
                    ],
                ),
                "--" if m == "gr8" else ci(a["gain_average_raw_vs_rank"]),
            )
        if t == "bird":
            line("payoff")
    g = v4("gs/pilot/o37_1s")["stats"]
    for a, label in [
        ("base", "Untrained"),
        ("original", "Original"),
        ("ties", "Ties"),
        ("unique", "Unique"),
        ("both", "Both"),
        ("set", "Set"),
        ("uniform", "Uniform"),
    ]:
        x = g[a]
        row("public", label, *[num(x[k]["point"]) for k in ("released", "wf", "wl", "gap", "tied")])


def stopping():
    for t, task in DATASETS.items():
        n = 1 if t == "tab" else 3
        for m, label in MODELS.items():
            trial = v4(f"small_audit/pair_{t}_{m}")
            seq = v4(f"certify/pair_{t}_{m}_A-B_{n}s")
            assert all(v["draws"] == 1000 for v in seq["individual"].values())
            assert seq["alpha"] == 0.05 and seq["summary"]["opposed_first"]["decisions"] == 2 * n
            assert trial["draws"] == 2000
            for slot in ("first", "last"):
                name = "opposed_" + slot
                panel = seq["summary"][name]
                small = trial["regret_pp"]["8"][slot]
                full = trial["regret_pp"]["full"][slot]
                for arm in ("A", "B"):
                    for j in range(140201, 140201 + n):
                        r = seq["individual"][f"{arm}_{j}_{slot}"]
                        values = trial["full"][f"{arm}_{slot}_{j}"]
                        np.testing.assert_allclose(r["contrast"], values["contrast_pp"], atol=1.0e-10)
                np.testing.assert_allclose(panel["mean_abs_pp"] / 2, full["coin"], atol=1.0e-10)
                suffix = "_controls" if n == 1 else "_" + slot
                inc = v4(f"incremental/pair_{t}_{m}_{n}s{suffix}")
                check_inc = inc["summary"]["opposed_" + slot]
                assert check_inc["count"] == n * 2
                methods = check_inc["methods"]
                direct = methods["sample"]
                full_size = next(iter(inc["individual"].values()))["cost_solver"]
                for k, item in inc["individual"].items():
                    if k.startswith(("A_", "B_")):
                        np.testing.assert_allclose(
                            item["contrast"], seq["individual"][k]["contrast"], atol=1.0e-9
                        )
                row(
                    "demand",
                    task,
                    label,
                    1 if slot == "first" else 2,
                    num(100 * direct["solver"]["fraction"]),
                    num(100 * direct["reader_screened"]["fraction"]),
                    num(100 * methods["full"]["reader_screened"]["fraction"]),
                    num(100 * methods["difference"]["solver"]["fraction"]),
                    num(100 * direct["error"], 3),
                )
                if slot == "first":
                    row(
                        "costs",
                        task,
                        label,
                        *[
                            num(small[q])
                            for q in ("coin", "old_picks", "old_signed", "paired", "new_with_log")
                        ],
                        *[
                            num(100 * v)
                            for v in (
                                direct["solver"]["fraction"],
                                direct["solver"]["p90"] / full_size,
                                direct["reader_screened"]["fraction"],
                                direct["reader_screened"]["p90"] / (2 * full_size),
                            )
                        ],
                    )
                row(
                    "budgets",
                    task,
                    label,
                    1 if slot == "first" else 2,
                    *[num(100 * panel[q]["fraction"]) for q in ("direct", "screen", "prior", "split")],
                    *[num(100 * panel[q]["error"]) for q in ("direct", "screen", "prior", "split")],
                    num(panel["screen"]["calls"], 1),
                )
                for size in ("8", "32", "128", "full"):
                    scores = trial["regret_pp"][size][slot]
                    row(
                        "diagnostics",
                        task,
                        label,
                        1 if slot == "first" else 2,
                        size,
                        *[
                            num(scores[q])
                            for q in (
                                "coin",
                                "one",
                                "two",
                                "old_picks",
                                "old_signed",
                                "new_picks",
                                "paired",
                                "new_with_log",
                            )
                        ],
                    )
        if t != "tab":
            line("costs")
            line("budgets")
            line("diagnostics")


def agreements(panels):
    for t, task in DATASETS.items():
        n = 1 if t == "tab" else 3
        for m, label in MODELS.items():
            d = v4(f"agreements/pair_{t}_{m}_A-B_{n}s")
            assert d["counts"]["0"] == d["counts"]["1"]
            support = d["counts"]["0"]
            assert sum(support.values()) == panels[t, m]["n"]
            used = d["intervals"]["0"]["A-B"]
            np.testing.assert_allclose(
                sum(used[k]["point"] for k in support), used["actual"]["point"], atol=1e-9
            )
            np.testing.assert_allclose(
                used["actual"]["per_seed"],
                panels[t, m]["stats"]["A-B"]["half_slot0_md_minus_xml"]["per_seed"],
                atol=1e-9,
            )
            row(
                "agreements",
                task,
                label,
                num(used["closed"]["point"]),
                ci(used["opened00"]),
                num(used["opened11"]["point"]),
                num(used["persistent"]["point"]),
                num(used["actual"]["point"]),
            )
            for slot in (0, 1):
                z = d["checkpoints"][f"opposed_{slot}"]
                scores = z["losses"]
                bounds = z["bounds"]
                row(
                    "logbounds",
                    task,
                    label,
                    1 + slot,
                    2 * n,
                    *[
                        int(round(2 * n * bounds[k]["ambiguous"]))
                        for k in ("grades", "frequency", "by_grade")
                    ],
                    *[
                        num(scores[k]["error"])
                        for k in (
                            "midpoint",
                            "from_conflicts",
                            "from_agreements",
                            "from_classes",
                            "retained",
                            "cells",
                        )
                    ],
                )
            if m == "o37":
                row(
                    "support",
                    task,
                    panels[t, m]["n"],
                    *[
                        support[k]
                        for k in ("always_same", "closed", "opened00", "opened11", "persistent")
                    ],
                )
        if t != "tab":
            line("agreements")
            line("logbounds")


def geometry():
    for row_index, (tag, task, seed, count) in enumerate(
        (("bird", "BIRD", 140201, 3), ("lcb", "LCB", 140201, 3), ("dual", "Both", 140401, 2))
    ):
        for reader, label in MODELS.items():
            data = [v4(f"margin/{tag}_{reader}_{s}") for s in range(seed, seed + count)]
            assert all(d["reader"] == reader and d["seed"] == seed + j for j, d in enumerate(data))
            rows = [z for d in data for z in d["cells"].values()]
            x = [u["summary"]["new"] for u in rows]

            def mean(k, scale=1.0):
                return num(float(np.mean([q[k] for q in x])) * scale, 2)

            flow = [y for d in rows for y in d["forecasts"].values()]
            raw = [d for q in rows for d in q["adjust"].values()]
            better = sum(int(c["clear"]) for c in flow)
            row(
                "shift",
                task,
                label,
                mean("even", 100.0),
                mean("constant", 100.0),
                mean("content_rank"),
                mean("forward"),
                mean("reverse"),
                f"{better}/{len(flow)}",
                *[num(np.mean([p[k]["mean"] for p in raw])) for k in ("raw", "center", "both")],
            )
        if row_index != 2:
            line("shift")


def diagonal():
    from matplotlib.patches import Rectangle

    # The figure is only instantiated when the full paired event occurs.
    z = v4("four/pilot_bird_o37_3s")
    c = z["cases"]["counts"]
    assert c["negative"]["mask"]["any"] == 0 and c["repair"]["kept"]["all"] == 57
    fig = plt.figure(figsize=(3.37, 1.64))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    def label(x, y, s, sz=8, color=DARK, weight="normal", align="center"):
        ax.text(x, y, s, va="center", ha=align, fontsize=sz, color=color, weight=weight)

    label(0.008, 0.92, "Source selected before and after the upgrade", 8.3, DARK, "bold", "left")
    ax.plot([0.008, 0.992], [0.827, 0.827], lw=0.8, color=LIGHT)
    for i, (color, name) in enumerate(((TEAL, "Reader A"), (RUST, "Reader B"))):
        first = 0.345 + 0.388 * i
        label(first + 0.093, 0.712, name, 8.9, color, "bold")
        for j, fmt in enumerate(("MD", "XML")):
            x = first + 0.186 * j
            label(x, 0.555, fmt, 7.9, GRAY)
            for t, h in enumerate((0.374, 0.161)):
                prim = i ^ j ^ t == 0
                ax.add_patch(
                    Rectangle(
                        (x - 0.088, h - 0.097),
                        0.176,
                        0.194,
                        facecolor=color if prim else "#EAF0F3",
                        edgecolor="none",
                    )
                )
                label(
                    x,
                    h,
                    "Primary" if prim else "Partner",
                    7.2,
                    "white" if prim else DARK,
                    "bold" if prim else "normal",
                )
    label(0.007, 0.555, "Primary", 7.9, GRAY, align="left")
    label(0.007, 0.374, "First", 8.3, weight="bold", align="left")
    label(0.007, 0.161, "Second", 8.3, weight="bold", align="left")
    out(fig, "diagonal")


def four():
    joint = v4("symmetry/index")["panels"]
    for t, task in DATASETS.items():
        n = 1 if t == "tab" else 3
        for k, m in MODELS.items():
            d = v4(f"four/pilot_{t}_{k}_{n}s")
            c = d["cases"]["counts"]
            s = d["cases"]["metrics"]["matched"]
            pair = lambda col: [num(s[a][col]["conditional"]) for a in "AB"]
            mask = c["matched"]["mask"]
            event = c["new_conflict"]
            row(
                "marginals",
                task,
                m,
                f"{mask['occurrences']:,}/{d['n']*n:,}",
                f"{c['opposed']['mask']['occurrences']:,}",
                *pair("actual0"),
                *pair("actual1"),
                num(s["actual0"]["restricted_risk"]),
                f"{event['kept']['occurrences']}/{event['mask']['occurrences']}",
            )
            for a in "AB":
                b = d["bounds"][a]
                u = d["predictions"][a]

                def span(l):
                    o = b["pp"][l]
                    return f"${o['low'][0]:.2f}, {o['high'][0]:.2f}$"

                row(
                    "compact",
                    task,
                    m,
                    a,
                    f"{sum(s['ambiguous'] for s in b['by_seed']):,}",
                    span("marginal"),
                    span("joint"),
                    span("joint_by_grade"),
                    num(b["retained"][0]),
                    num(u["actual"][0]),
                )
            if t == "tab":
                continue
            for bank in ("orig", "upg"):
                r = joint[f"{t}/{k}/{bank}"]["designated"]
                est = r["statistics"]
                values = [
                    num(est[j]["effect"], 3) for j in ("total", "constant", "order", "format", "joint")
                ]
                portion = 100 * est["joint"]["effect"] / est["total"]["effect"]
                lo, hi = r["fixed"]["joint"]
                row(
                    "terms",
                    task,
                    m,
                    "Old" if bank == "orig" else "New",
                    *values,
                    f"$[{lo:.3f},{hi:.3f}]$",
                    num(portion, 1),
                )
            for a in "AB":
                estimates = d["predictions"][a]

                def metrics(w, key):
                    temp = estimates[w][key]
                    return [num(temp["miss_after"], 1), num(temp["mae"][0])]

                row(
                    "mappings",
                    task,
                    m,
                    a,
                    *[
                        x
                        for j in ("same", "order", "format", "both", "collector")
                        for x in metrics("source_new", j)
                    ],
                    *metrics("carried", "own"),
                )
        if t != "tab":
            for name in ("marginals", "compact"):
                line(name)
        if t == "bird":
            for name in ("terms", "mappings"):
                line(name)


def main():
    diagonal()
    four()
    geometry()
    panels = matched()
    teaser(panels["bird", "qwen3"])
    effects(panels)
    shared()
    free()
    new_answers()
    forecast_results()
    competitive()
    stopping()
    agreements(panels)
    for name, rows in TABLES.items():
        save(f"tables/{name}.tex", ("\n".join(rows) + "\n").encode())
    state = dict(sources=SOURCES, outputs=ART)
    file = HERE / "evidence.json"
    if CHECK:
        assert json.loads(file.read_text()) == state
    else:
        file.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n")
    print("Checked", len(SOURCES), "inputs,", len(ART), "outputs")


if __name__ == "__main__":
    main()
