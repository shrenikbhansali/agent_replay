"""Typeset the manuscript from checked, row-paired estimates. No benchmark access."""

# ruff: noqa: E402
from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "demo/calculation"))
os.environ.setdefault("MPLCONFIGDIR", str(HERE / "build/matplotlib"))
import numpy as np
from evidence import Grades, ev
from audit import Checks
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch

matplotlib.rcParams.update(
    {
        "pdf.fonttype": 42,
        "font.family": "DejaVu Sans",
        "font.size": 8.0,
        "axes.labelsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "xtick.color": "#415364",
        "ytick.color": "#415364",
        "xtick.labelsize": 7.3,
        "ytick.labelsize": 7.4,
        "legend.fontsize": 7.6,
        "axes.titleweight": "bold",
        "text.color": "#112940",
    }
)
INK = "#102C3E"
BLUE = "#006D85"
TEAL = "#036C58"
SEA = "#E5F3F2"
AMBER = "#9F3C09"
SAND = "#F9EDE4"
FAINT = "#DAE2E6"
GRAY = "#485D67"
OUT = {}
NAMES = dict(
    gsm="GSM8K",
    tab="TabMWP",
    svamp="SVAMP",
    singleop="SingleOp",
    asdiv="ASDiv",
    o37="OLMo",
    qwen3="Qwen",
    work="Work",
    direct="Direct",
    explicit="Explicit",
    show="Show",
    skip="Skip",
    verbal="Verbal",
    one="Mixed",
    paired="Paired",
    ordinary="Single",
    path="Original",
    transfer="Mistral",
    trace="Single",
)
MODELS = ("o37", "qwen3")
TASKS = ("gsm", "svamp", "tab")
SINGLE = ("asdiv", "singleop", "svamp")
DASH = r"\textendash"
DFILE = "tables/manifest.json"


def fmt(x, n=1):
    v = f"{x:.{n}f}"
    if float(v) == 0:
        return f"{0:.{n}f}"
    return ("$-$" + v[1:]) if v.startswith("-") else v


def table(name, rows):
    text = "\n".join(
        v if isinstance(v, str) else " & ".join(map(str, v)) + r" \\" for v in rows
    )
    OUT["tables/" + name + ".tex"] = (text + "\n").encode()


def save(name, fig):
    b = BytesIO()
    fig.savefig(
        b,
        format="pdf",
        metadata={
            "CreationDate": None,
            "ModDate": None,
            "Creator": "Matplotlib",
            "Producer": None,
        },
    )
    OUT["figures/" + name + ".pdf"] = b.getvalue()
    plt.close(fig)


def box(a, x, y, w, h, color):
    a.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.003,rounding_size=0.012",
            edgecolor="none",
            facecolor=color,
        )
    )


def schematic():
    fig = plt.figure(figsize=(3.22, 2.47))
    a = fig.add_axes([0, 0, 1, 1])
    a.set(xlim=(0, 1), ylim=(0, 1))
    a.axis("off")

    def txt(x, y, t, fs=8, b=False, c=INK, ha="left", **kw):
        a.text(
            x,
            y,
            t,
            va="center",
            ha=ha,
            fontsize=fs,
            weight="bold" if b else "normal",
            color=c,
            **kw,
        )

    txt(0.015, 0.952, "Training", 9, True, c=BLUE)
    txt(0.245, 0.952, "Two ways to get the same total", 8.5, True)
    txt(0.015, 0.853, "Six boxes each hold 7 pens and 3 pencils.", 8.4)
    txt(0.015, 0.786, "How many writing implements in all?", 8.4)
    for y, s, z in (
        (0.677, "6 × (7 + 3)", "10   →   60"),
        (0.548, "6 × 7 + 6 × 3", "42   →   18   →   60"),
    ):
        box(a, 0.014, y - 0.049, 0.97, 0.098, SEA)
        txt(0.051, y, s, 8.4, b=True)
        txt(0.500, y, z, 8.3, c=TEAL, b=True)
    txt(0.016, 0.431, "Change credit at the first differing token only.", 8.3, c=GRAY)
    a.plot([0.015, 0.985], [0.366, 0.366], color=FAINT, lw=0.85)
    txt(0.015, 0.295, "Test", 9, True, c=AMBER)
    txt(0.165, 0.295, "One operation, no intermediate", 8.5, True)
    txt(0.015, 0.199, "Eight packs of 13 cards. How many cards?", 8.4)
    for x, formula, target in ((0.015, "13 × 8", "104"), (0.521, "13 + 8", "21")):
        box(a, x, 0.015, 0.46, 0.123, SEA if x < 0.5 else SAND)
        txt(
            x + 0.23,
            0.076,
            formula + "    →    " + target,
            8.5,
            b=True,
            c=TEAL if x < 0.5 else AMBER,
            ha="center",
        )
    save("puzzle", fig)


def split_rows(tasks):
    for row_number, m in enumerate(MODELS):
        if row_number:
            yield None, None
        for t in tasks:
            yield m, t


def grid_line(tables, kind, tasks, scope, fields):
    rows = []
    for m, t in split_rows(tasks):
        if not m:
            rows.append(r"\midrule")
            continue
        a = tables.card(kind, m, t, scope)
        row = [NAMES[m] if t == tasks[0] else "", NAMES[t]]
        for key in fields:
            if key == "n":
                row.append(next(iter(a.values()))["n"])
            else:
                row.append(fmt(a[key]["mean"]) if key in a else DASH)
        rows.append(row)
    return rows


def hidden(g):
    for k in ("path", "transfer"):
        table(k, grid_line(g, k, TASKS, "conflicts", ["n", "C", "W", "next", "direct"]))
        table(
            k + "_levels",
            grid_line(
                g,
                k,
                TASKS,
                "conflicts",
                [
                    "F1",
                    "F2",
                    "L1",
                    "L2",
                    "F",
                    "L",
                    "format",
                    "directW",
                    "next",
                    "delta",
                ],
            ),
        )
        rows = []
        for m, t in split_rows(TASKS):
            if not m:
                rows.append(r"\midrule")
                continue
            x = g.value(k, m, t)
            y = ev.effects(x)
            row = [NAMES[m] if t == TASKS[0] else "", NAMES[t], y["C"].size]
            row += [
                int(y[h].sum())
                for h in [
                    "pair",
                    "mirror",
                    "paths",
                    "both",
                    "all",
                    "qualified",
                    "reverse",
                    "strict_pool",
                    "strict",
                ]
            ]
            rows.append(row)
        table(k + "_joint", rows)
    table(
        "trace",
        grid_line(
            g, "trace", TASKS, "conflicts", ["C", "W", "p80", "p65", "split", "splitW"]
        ),
    )
    table(
        "replay",
        grid_line(g, "replay", TASKS, "conflicts", ["greedy_C", "draw_C", "draw_W"]),
    )
    rows = []
    for m, t in split_rows(TASKS):
        if not m:
            rows.append(r"\midrule")
            continue
        x = g.card("replay", m, t, "forced")
        y = g.card("replay", m, t, "edits")
        row = [NAMES[m] if t == TASKS[0] else "", NAMES[t], x["switch"]["n"]]
        row += [
            fmt(x[h]["mean"])
            for h in ["switch", "contra", "valid_value", "invalid_value"]
        ]
        row += [y["joint_C"]["n"]] + [
            fmt(y[h]["mean"]) for h in ["joint_C", "joint_W", "all_values", "reverse"]
        ]
        rows.append(row)
    table("edits", rows)


def one_table(g):
    for kind in ("one", "paired", "ordinary"):
        if not g.has(kind):
            continue
        rows, detail, alt = [], [], []
        for m, t in split_rows(SINGLE):
            if not m:
                for x in (rows, detail, alt):
                    x.append(r"\midrule")
                continue
            q = g.card(kind, m, t, "work")
            z = g.card(kind, m, t, "work_start")
            u = g.card(kind, m, t, "direct")
            group = [NAMES[m] if t == SINGLE[0] else "", NAMES[t]]
            rows.append(
                group
                + [
                    q["C"]["n"],
                    fmt(q["C"]["mean"]),
                    fmt(q["W"]["mean"]),
                    fmt(u["C"]["mean"]),
                    fmt(z["one_token"]["mean"]),
                    fmt(z["bad_one_token"]["mean"]),
                ]
            )
            detail.append(
                group
                + [
                    fmt(q[k]["mean"]) if k in q else DASH
                    for k in (
                        "F1",
                        "F2",
                        "L1",
                        "L2",
                        "next",
                        "multiple",
                        "last",
                        "lower",
                        "mass",
                        "relative",
                    )
                ]
            )
            alt.append(
                group
                + [
                    fmt(g.card(kind, m, t, k)["C"]["mean"])
                    for k in (
                        "work",
                        "direct",
                        "explicit",
                        "show",
                        "skip",
                        "verbal",
                        "unique",
                    )
                ]
                + [fmt(u["F"]["mean"]), fmt(u["L"]["mean"])]
            )
        table(kind + "_effects", rows)
        table(kind + "_details", detail)
        table(kind + "_prompts", alt)


def ci(v, name="adjusted", digits=1):
    if name not in v:
        assert not v or len(v["fits"]) == 1
        return DASH
    left, right = v[name]
    return "[" + fmt(left, digits) + ", " + fmt(right, digits) + "]"


def fits(row):
    return [fmt(a) for a in row["fits"]] + [DASH] * (3 - len(row["fits"]))


def uncertainty(g):
    for k in ("path", "transfer", "one", "paired", "ordinary", "trace", "replay"):
        word = k in ("one", "paired", "ordinary")
        tasks = SINGLE if word else TASKS
        arr = []
        probs = []
        diffs = []
        for m, t in split_rows(tasks):
            if not m:
                for rows in (arr, probs, diffs):
                    rows.append(r"\midrule")
                continue
            names = [NAMES[m] if t == tasks[0] else "", NAMES[t]]
            a = g.card(k, m, t, "work" if word else "conflicts")
            if k == "replay":
                r = a["draw_C"]
                b = g.card(k, m, t, "edits")
                arr.append(
                    names
                    + fits(r)
                    + [
                        ci(r, "interval95"),
                        ci(r),
                        ci(a["draw_W"]),
                        ci(b["joint_W"]),
                        ci(b["all_values"]),
                    ]
                )
            else:
                r = a["C"]
                row = names + fits(r) + [ci(r, "interval95"), ci(r), ci(a["W"])]
                if k in ("path", "transfer"):
                    arr.append(row + [ci(a["delta"]), ci(a["direct"])])
                if k == "trace":
                    arr.append(row + [ci(a.get("p80", {})), ci(a.get("split", {}))])
                if word:
                    init = g.card(k, m, t, "work_start")
                    d = g.card(k, m, t, "direct")
                    arr.append(row + [ci(a["diff_C"]), ci(d["C"])])
                    probs.append(
                        names
                        + [
                            init["one_token"]["n"],
                            ci(init["one_token"]),
                            ci(init["bad_one_token"]),
                            fmt(init["one_token_coverage"]["mean"]),
                            fmt(a["mass_coverage"]["mean"]),
                            ci(a["lower"]),
                            ci(a["delta"] if k == "one" else a["relative"]),
                        ]
                    )
                    diffs.append(
                        names
                        + [
                            ci(a["diff_W"]),
                            ci(init["diff_one_token"]),
                            ci(init["diff_bad_one_token"]),
                            ci(a["diff_mass"] if k == "one" else a["diff_relative"]),
                            ci(a.get("diff_log_odds_nats", {}), digits=2),
                        ]
                    )
        table("ci_" + k, arr)
        if word:
            table("prob_" + k, probs)
            table("diff_" + k, diffs)


def joint_answers(g):
    """Count item by fit events even when the prompt is not obeyed."""
    for kind in ("one", "paired", "ordinary"):
        lines = []
        for m, t in split_rows(SINGLE):
            if not m:
                lines.append(r"\midrule")
                continue
            work = g.card(kind, m, t, "work")
            r = work["C"]
            n = r["n"] * len(r["fits"])

            def number(q):
                return round(n * work[q]["mean"] / 100)

            vals = [
                number(q)
                for q in (
                    "pair",
                    "mirror",
                    "direct_solved",
                    "paired_solved",
                    "reverse_solved",
                )
            ]
            assert vals[3] <= min(vals[0], vals[2]) and vals[4] <= min(vals[1], vals[2])
            fields = ["F1", "F2", "L1", "L2"]
            lines.append(
                [
                    NAMES[m] if t == SINGLE[0] else "",
                    NAMES[t],
                    n,
                    *vals,
                    *[fmt(work[h]["mean"]) for h in fields],
                ]
            )
        table("events_" + kind, lines)


def one_checks(g):
    for kind in ("one", "paired", "ordinary"):

        def col(t):
            v = g.card(kind, m, t, "work")
            direct = g.card(kind, m, t, "direct")
            return (
                [NAMES[m] if t == SINGLE[0] else "", NAMES[t]]
                + [
                    fmt(v[q]["mean"])
                    for q in [
                        "F",
                        "L",
                        "W",
                        "multiple",
                        "cap",
                        "invalid",
                        "last",
                        "exact",
                        "lower",
                    ]
                ]
                + [fmt(direct[q]["mean"]) for q in ("C", "W")]
            )

        r = []
        for m, t in split_rows(SINGLE):
            if m:
                r.append(col(t))
            else:
                r.append(r"\midrule")
        table("valid_" + kind, r)


def levels(g):
    rows = []
    for m, t in split_rows(TASKS):
        if not m:
            rows.append(r"\midrule")
            continue
        x = g.value("trace", m, t)
        y = g.card("trace", m, t, "full")
        z = g.card("path", m, t, "full")
        line = [
            NAMES[m] if t == TASKS[0] else "",
            NAMES[t],
            fmt(x["masks"]["solver_b"].mean() * 100),
        ]
        line += [fmt(z[a]["mean"]) for a in ("forkF", "forkL", "sym")]
        line += [
            fmt(y[a]["mean"]) if a in y else DASH
            for a in ("p100", "p0", "balance100", "balance0", "p50")
        ]
        if f"stock-{m}-{t}" in g.metrics:
            u = g.card("stock", m, t, "full")
            line.extend(fmt(u[k]["mean"]) for k in ("solo", "both"))
        else:
            line.extend([DASH, DASH])
        rows.append(line)
    table("levels", rows)


def instructions(g):
    fig, axes = plt.subplots(
        1, 2, figsize=(3.24, 1.99), sharey=True, gridspec_kw={"wspace": 0.14}
    )
    fig.subplots_adjust(left=0.221, right=0.986, bottom=0.235, top=0.755)
    for col, (m, ax) in enumerate(zip(MODELS, axes)):
        ax.set_xlim(-9, 107)
        ax.set_ylim(-0.55, 2.55)
        ax.set_yticks([2, 1, 0], [NAMES[t] for t in SINGLE])
        ax.set_xticks([0, 40, 80])
        ax.tick_params(length=0, pad=2)
        ax.set_title(NAMES[m], fontsize=8.6, pad=3, color=INK)
        ax.grid(axis="x", color=FAINT, linewidth=0.65)
        ax.axvline(0, color=GRAY, linewidth=0.7)
        for j, t in enumerate(SINGLE):
            row = []
            for key in ("direct", "work"):
                z = g.card("one", m, t, key)
                row.append(z["C"]["mean"])
            y = 2 - j
            ax.plot(row, [y, y], color="#A2B4BB", lw=1.8, zorder=2)
            for k, (v, c, marker) in enumerate(zip(row, (BLUE, AMBER), ("s", "o"))):
                lo, hi = g.card("one", m, t, ("direct", "work")[k])["C"]["adjusted"]
                ax.plot([lo, hi], [y, y], color=c, zorder=2.1, lw=1.3)
                ax.vlines([lo, hi], y - 0.095, y + 0.095, color=c, zorder=2.1, lw=1)
                ax.scatter(
                    v,
                    y,
                    marker=marker,
                    s=19,
                    facecolor="white" if k == 0 else c,
                    edgecolor=c,
                    lw=1,
                    zorder=3,
                )
            ax.text(
                max(row[1] + 7, hi + 4),
                y,
                fmt(row[1], 0),
                color=AMBER,
                fontsize=7.3,
                va="center",
                weight="bold",
            )
    markers = [
        Line2D([], [], marker=h, color=c, mfc=c if i else "white", lw=0, ms=4.4)
        for i, (h, c) in enumerate((("s", BLUE), ("o", AMBER)))
    ]
    fig.legend(
        markers,
        ["Final answer only", "Every result"],
        loc="upper center",
        ncol=2,
        frameon=False,
        borderpad=0.0,
        handletextpad=0.15,
        columnspacing=0.7,
        bbox_to_anchor=(0.55, 1.021),
    )
    fig.text(
        0.53,
        0.025,
        "Advantage of the favored position (points)",
        ha="center",
        color=GRAY,
        fontsize=7.6,
    )
    save("instructions", fig)


def exchange(g):
    row = []
    pts = []
    for m, t in split_rows(TASKS):
        if not m:
            row.append(r"\midrule")
            pts.append(r"\midrule")
            continue
        p = g.card("transfer", m, t, "placement")
        first = [NAMES[m] if t == TASKS[0] else "", NAMES[t]]
        values = []
        for tag in ("first", "next", "adjusted"):
            v = p[tag]
            values.extend([fmt(v["mean"]), ci(v)])
        row.append(
            first
            + values
            + [fmt(p["first_" + u]["mean"]) for u in ("00", "01", "10", "11")]
        )
        cells = [
            round(p["rate_" + q]["n"] * p["rate_" + q]["mean"] / 100)
            for q in ("00", "01", "10", "11")
        ]
        assert sum(cells) == p["first"]["n"]
        old, new = g.value("path", m, t)["masks"], g.value("transfer", m, t)["masks"]
        bases = [fmt(100 * z.mean()) for z in (old["s0"], new["s0"], old["s1"])]
        pts.append(
            first
            + bases
            + cells
            + [fmt(p[f"fork{a}_gain_{j}"]["mean"]) for a in ("F", "L") for j in (0, 1)]
        )
    table("replace", row)
    table("replace_score", pts)


def reply_bounds(g):
    fixed, joint = [], []
    results = []
    for recipe in ("one", "paired", "ordinary"):
        if fixed:
            fixed.append(r"\midrule")
            joint.append(r"\midrule")
        for m in MODELS:
            for t in SINGLE:
                name = [
                    NAMES[recipe] if t == "asdiv" and m == MODELS[0] else "",
                    NAMES[m] if t == "asdiv" else "",
                    NAMES[t],
                ]

                def card(label):
                    return g.card(recipe, m, t, "sample_" + label)

                def pct(z):
                    return fmt(z["mean"], 2)

                def outward(z, lower=True):
                    a = z["mean"] * 100
                    return fmt((np.floor(a) if lower else np.ceil(a)) / 100, 2)

                def bounds(row, exact=False):
                    a, b = (
                        ("canonical_low", "canonical_high")
                        if exact
                        else ("lower", "upper")
                    )
                    return "[" + outward(row[a]) + ", " + outward(row[b], False) + "]"

                for src, subset, table_rows in [
                    ("display", "display_unique", fixed),
                    ("eight", "distinct", joint),
                ]:
                    result = card(src)
                    lower = result["lower"]
                    fmt9 = ci(lower, digits=2)
                    table_rows.append(
                        name
                        + [
                            outward(result["event"]),
                            pct(result["independent"]),
                            fmt(result["reverse_independent"]["mean"], 3),
                            bounds(result, True),
                            bounds(result),
                            fmt9,
                            outward(card(subset)["lower"]),
                        ]
                        + ([outward(card("four")["lower"])] if src == "eight" else [])
                    )
                if recipe == "one":
                    results.append(card("display"))
    table("sampling_display", fixed)
    table("sampling_eight", joint)

    def limits(which):
        arr = [v[which]["mean"] for v in results]
        return (
            fmt(np.floor(10 * min(arr)) / 10)
            + r"--"
            + fmt(np.floor(10 * max(arr)) / 10)
        )

    ct = sum(
        r["lower"].get("adjusted", [-np.inf])[0] > 0 and min(r["lower"]["fits"]) > 0
        for r in results
    )
    OUT["tables/draws.tex"] = "".join(
        rf"\newcommand{{\{k}}}{{{v}}}" + "\n"
        for k, v in dict(
            guaranteed=limits("event"), signedLower=limits("lower"), drawPass=ct
        ).items()
    ).encode()


def headings(g):
    signs = []
    errors = []
    mass = []
    direct = []
    controls = []
    for m, t in split_rows((*SINGLE, "add")):
        if not m:
            if signs:
                for tbl in (signs, errors, mass, direct, controls):
                    tbl.append(r"\midrule")
            continue
        if f"title-{m}-{t}" not in g.metrics:
            assert g.pilot
            continue
        a = g.card("title", m, t, "cases")
        first = [NAMES[m] if t == "asdiv" else "", NAMES.get(t, "AddSub")]

        def point(k):
            return fmt(a[k]["mean"])

        def cell(k):
            return [point(k), ci(a[k])]

        def n(k):
            b = a[k]
            raw = sum(b["fits"]) * b["n"] / 100
            assert abs(raw - round(raw)) < 1e-5
            return f"{round(raw):,}"

        # Matched effects. All three variants share the same unit of analysis.
        signs.append(
            first
            + sum(
                [
                    cell("work_" + h + "_C")
                    for h in ("answer", "solution", "diff", "free")
                ],
                [],
            )
            + [point("work_free_mean_answer_title"), point("work_free_mean_right")]
        )
        errors.append(
            first
            + sum(
                [cell("work_" + h + "_W") for h in ("answer", "solution", "free")], []
            )
            + [
                n("work_joint"),
                n("work_mirror"),
                n("qualified"),
                n("qualified_mirror"),
                f'{a["qualified"]["n"]*len(a["qualified"]["fits"]):,}',
            ]
        )
        direct.append(
            first
            + sum(
                [cell("direct_" + h + "_C") for h in ("answer", "solution", "free")], []
            )
            + [
                point("direct_free_mean_right"),
                point("direct_free_mean_answer_title"),
                n("direct_all"),
            ]
        )
        controls.append(
            first
            + sum(
                [
                    [
                        point("work_" + h + "_independent_mean"),
                        point("work_" + h + "_independent_gap"),
                        ci(a["work_" + h + "_independent_gap"]),
                    ]
                    for h in ("answer", "solution", "free")
                ],
                [],
            )
            + [point("work_free_independent_title")]
        )

        def limits(h):
            k = "work_" + h + "_"
            return [
                point(k + "coverage"),
                point(k + "mass"),
                "["
                + fmt(a[k + "lower"]["adjusted"][0])
                + ", "
                + fmt(a[k + "upper"]["adjusted"][1])
                + "]",
            ]

        mass.append(
            first
            + sum([limits(h) for h in ("answer", "solution", "free")], [])
            + [point("work_free_mean_answer_mass")]
        )
    for tbl, key in zip(
        (signs, errors, mass, direct, controls),
        ("headings", "headerrors", "headmass", "headdirect", "headcontrol"),
        strict=True,
    ):
        if tbl and tbl[-1] == r"\midrule":
            tbl.pop()
        table(key, tbl or [r"\multicolumn{2}{l}{Pending} \\"])


def cross_teacher(g, official):
    """Fit-wise teaching flow counts, paired outcomes and absolute levels for both directions."""
    if not g.has("lesson"):
        assert g.pilot
        OUT["tables/crosstext.tex"] = b""
        OUT["tables/crossbody.tex"] = b""
        return
    part = official.report("checked_transfer/problems")["summary"]
    info = part["counts"]
    assert info["pool"] == 7473
    assert (
        sum(
            info.get(k, 0)
            for k in (
                "teacher",
                "test",
                "repeat",
                "neither",
                "ties_eligible",
                "singles_eligible",
            )
        )
        == 7473
    )
    assert info["ties"] == min(1536, info["ties_eligible"])
    assert info["singles"] == min(768, info["singles_eligible"])
    sums = {}
    for k, field in (
        ("Tie", "ties_eligible"),
        ("Single", "singles_eligible"),
        ("Asked", "ties"),
        ("Once", "singles"),
        ("Test", "test"),
        ("Repeat", "repeat"),
        ("Teacher", "teacher"),
        ("Neither", "neither"),
    ):
        sums["ct" + k] = f"{info.get(field,0):,}"
    stages = []
    counts = []
    study = []
    values = []
    plain = []
    levels = []
    singles = []
    fitrows = []
    valid = hit = rev = paths = reversepaths = kept = changed = inverted = 0
    take = []
    errors = []
    oneoutput = {"Qwen": [], "OLMo": []}
    covered = 0
    distinct = 0
    control = []
    mainsets = []
    student_sets = 0
    arms = ("F", "L", "Draw")
    for m in MODELS:
        if "lesson-" + m + "-gsm" not in g.values:
            assert g.pilot
            continue
        book = g.card("lesson", m, "gsm", "records")
        teacher = NAMES[m]
        student = "Qwen" if m == "o37" else "OLMo"
        nfit = len(book["tie_asked"]["fits"])
        assert nfit in (1, 3)
        for j in range(nfit):
            cert = official.report(f"checked_transfer/bank/{m}_{186001+j}")
            assert NAMES[cert["student"]] == student
            c = cert["counts"]

            def n(name):
                return c.get(name, 0)

            assert (
                n("tie_asked") == info["ties"] and n("single_asked") == info["singles"]
            )
            total = n("tie_kept") + n("single_kept")
            assert total == cert["kept"] and not total % 8
            distinct += n("tie_kept")
            assert n("kept_0") - n("kept_1") == 2 * (n("predicted") - n("opposite"))
            kept += total
            changed += n("predicted")
            inverted += n("opposite")
            row = [teacher if j == 0 else "", j + 1]
            stages.append(
                row
                + [
                    n(p + "_" + q)
                    for p in ("tie", "single")
                    for q in ("pass_replies", "pass", "match", "kept")
                ]
                + [total]
            )

            def rate(phase, z):
                den = 2 * n("tie_" + ("pass" if phase == "before" else "kept"))
                return fmt(100 * n(phase + "_" + str(z)) / den) if den else DASH

            counts.append(
                row
                + [rate(p, jj) for p in ("before", "kept") for jj in (0, 1)]
                + [
                    n(q)
                    for q in ("predicted", "opposite", "constant", "common_priority")
                ]
            )
        if "relay-" + m + "-gsm" not in g.values:
            if not g.pilot:
                assert not official.report(f"checked_transfer/bank/{m}_186001")[
                    "eligible"
                ]
            continue
        student_sets += 1
        source = official.report(
            "checked_transfer/" + m + ("_all" if nfit == 3 else "_pilot")
        )
        assert source["teacher"] == m and NAMES[source["reader"]] == student

        def point(measures, key):
            return fmt(measures[key]["mean"])

        def both(measures, key):
            return [point(measures, key), ci(measures[key])]

        def lead(j, t):
            return [
                teacher if j == 0 else "",
                student if j == 0 else "",
                NAMES["svamp" if t == "short" else t],
            ]

        for j, t in enumerate(TASKS):
            a = g.card("relay", m, t, "choose")
            b = g.card("relay", m, t, "choose_full")
            meta = source["panels"][t]
            supported = (
                all(a[col]["adjusted"][0] > 0 for col in ("C", "E"))
                and min(a["C"]["fits"]) > 0
            )
            assert meta["criterion"] == supported
            covered += int(supported)
            control.append(a["Draw_correct_gap"]["mean"])
            mainsets.append(
                [
                    line["mean"]
                    for line in (b["F_correct"], b["L_correct"], b["Draw_correct"])
                ]
            )
            ntest = a["C"]["n"]
            assert len(a["C"]["fits"]) == nfit

            def num(k):
                total = sum(meta["tallies"][k]["per"])
                assert abs(total - a[k]["mean"] * ntest * nfit / 100) < 1e-6
                return total

            valid += ntest * nfit
            hit += num("aligned")
            rev += num("mirror")
            paths += num("all_steps")
            reversepaths += num("opposite_steps")
            take.append(a["C"]["mean"])
            errors.append(a["E"]["mean"])
            line = lead(j, t)
            study.append(
                line
                + [ntest, point(a, "C"), point(a, "E"), num("aligned"), num("mirror")]
            )
            values.append(
                line + both(a, "C") + both(a, "E") + both(a, "P") + both(a, "W")
            )
            fitrows.append(
                line
                + fits(a["C"])
                + fits(a["E"])
                + [num(k) for k in ("aligned", "mirror", "all_steps", "opposite_steps")]
            )
            levels.append(
                line
                + [
                    point(a, k + "_correct_" + field)
                    for k in arms
                    for field in ("first", "last")
                ]
                + [point(a, "Draw_correct_gap"), ci(a["Draw_correct_gap"])]
            )
            plain.append(
                line
                + [b["F_correct"]["n"]]
                + [
                    point(b, k + "_" + field)
                    for field in ("correct", "parsed", "cap")
                    for k in arms
                ]
            )
        for j, t in enumerate(("asdiv", "singleop", "short")):
            a = g.card("relay", m, t, "work")
            b = g.card("relay", m, t, "direct")
            oneoutput[student].append(b["C"]["mean"])
            singles.append(
                lead(j, t) + both(a, "C") + both(a, "E") + both(b, "C") + both(b, "E")
            )
    sums.update(
        ctKept=f"{kept:,}",
        ctVaried=f"{distinct:,}",
        ctBoth=covered,
        ctMoved=f"{changed:,}",
        ctInverse=f"{inverted:,}",
        ctClasses=student_sets,
        ctN=f"{valid:,}",
        ctHit=f"{hit:,}",
        ctRev=f"{rev:,}",
        ctPaths=f"{paths:,}",
        ctPathRev=f"{reversepaths:,}",
    )
    for k, v in (
        ("ctAccuracy", take),
        ("ctError", errors),
        ("ctQwenDirect", oneoutput["Qwen"]),
        ("ctOlmoDirect", oneoutput["OLMo"]),
        ("ctRandom", control),
        ("ctLevels", [n for z in mainsets for n in z]),
    ):
        sums[k] = fmt(min(v)) + "--" + fmt(max(v)) if v else DASH
    OUT["tables/crosstext.tex"] = "".join(
        rf"\newcommand{{\{k}}}{{{v}}}" + "\n" for k, v in sums.items()
    ).encode()
    OUT["tables/crossbody.tex"] = b"\\input{cross}\n"
    for name, rows in [
        ("crosssteps", stages),
        ("crossassign", counts),
        ("crossmain", study),
        ("crossci", values),
        ("crossfits", fitrows),
        ("crosspos", levels),
        ("crossfull", plain),
        ("crossone", singles),
    ]:
        if rows:
            table(name, rows)


def learner_edit(g, official):
    sizes = []
    effects = []
    ancillary = []
    extract = []
    for m, t in split_rows(TASKS):
        if not m:
            if extract:
                for li in (sizes, effects, ancillary, extract):
                    li.append(r"\midrule")
            continue
        if f"digit-{m}-{t}" not in g.metrics:
            assert g.pilot
            continue
        a = g.card("digit", m, t, "questions")
        b = g.card("digit", m, t, "full")
        if t == "gsm":
            for j in range(len(a["draft_H"]["fits"])):
                contracts = official.report(f"inherit_digit/contracts/{m}_{183001+j}")[
                    "contracts"
                ]
                for h, c in contracts.items():
                    token = c["parent"]["tokens"]
                    counts = c["counts"]
                    n = sum(counts.values())
                    assert (
                        c["parent"]["rows"] == 4 * n
                        and c["targeted"] == counts["digit"] * 4
                    )
                    assert abs(c["fraction"] - c["targeted"] / token) < 1e-12
                    sizes.append(
                        [
                            NAMES[m] if (h, j) == ("JF", 0) else "",
                            j + 1,
                            h,
                            n,
                            counts["same"],
                            counts["short"],
                            counts["other_token"],
                            counts["outside"],
                            counts["digit"],
                            f"{c['targeted']:,}",
                            f"{token:,}",
                            fmt(c["fraction"] * 100, 3),
                        ]
                    )

        def point(k):
            return fmt(a[k]["mean"])

        def pair(k):
            return [point(k), ci(a[k])]

        first = [NAMES[m] if t == "gsm" else "", NAMES[t]]
        for field, label in (("draft", "Correct"), ("draft_error", "Error")):
            key = field + "_"
            effects.append(
                (first if field == "draft" else ["", ""])
                + [label, point(key + "original")]
                + pair(key + "label")
                + pair(key + "H")
                + [point(key + "early"), point(key + "late"), point(key + "complete")]
                + pair(key + "half")
            )
        ancillary.append(
            first
            + fits(a["draft_H"])
            + fits(a["draft_error_H"])
            + pair("yes_H")
            + pair("bad_H")
        )
        extract.append(
            first
            + [
                fmt(b[arm + "_" + key]["mean"])
                for arm in ("JF", "JL")
                for key in ("draft", "yes", "block", "box")
            ]
        )
    for key, li in (
        ("digits", sizes),
        ("digchange", effects),
        ("digbox", ancillary),
        ("digrate", extract),
    ):
        if li and li[-1] == r"\midrule":
            li.pop()
        table(key, li or [r"\multicolumn{2}{l}{Pending} \\"])


def teaching(g, official):
    rows = []
    allkept = 0
    mistakes = 0
    sequences = 0
    for m in MODELS:
        if "teach-" + m + "-gsm" not in g.values:
            assert g.pilot
            continue
        x = g.value("teach", m, "gsm")
        info = x["grade"]
        for i, keep in enumerate(info["forkF"]["selected"][:, :, 0].astype(bool)):
            raw = official.report(f"inheritance/pairs/{m}_{183001+i}")

            def count(k):
                return int(sum(info[h][k][i, keep].sum() for h in info))

            n = int(keep.sum())
            assert 4 * n == count("yes") and n == raw["counts"]["retained"]
            allkept += 4 * n
            mistakes += count("draft_error")
            sequences += count("wrong_path")
            assert count("reference") == raw["counts"]["references"]
            metrics = g.card("teach", m, "gsm", "used")
            rows.append(
                [
                    NAMES[m] if i == 0 else "",
                    i + 1,
                    raw["counts"]["accepted"],
                    n,
                    4 * n,
                    count("block"),
                    count("draft"),
                    count("draft_error"),
                    count("wrong_path"),
                    count("reference"),
                    fmt(metrics["draft"]["fits"][i]),
                    fmt(metrics["draft_error"]["fits"][i]),
                ]
            )
    table("teachers", rows or [r"\multicolumn{2}{l}{Pending} \\"])
    OUT["tables/kept.tex"] = "".join(
        rf"\newcommand{{\{k}}}{{{v:,}}}" + "\n"
        for k, v in dict(
            teacherReplies=allkept, teacherErrors=mistakes, teacherPaths=sequences
        ).items()
    ).encode()
    short = []
    signed = []
    sub = []
    rates = []
    rule = []
    for m, t in split_rows(TASKS):
        if not m:
            if short:
                for li in (short, rates, rule, signed, sub):
                    li.append(r"\midrule")
            continue
        if f"student-{m}-{t}" not in g.metrics:
            assert g.pilot
            continue
        a = g.card("student", m, t, "answers")
        b = g.card("student", m, t, "workload")
        name = [NAMES[m] if t == "gsm" else "", NAMES[t]]

        def two(z):
            return [fmt(a[z]["mean"]), ci(a[z])] if z in a else [DASH, DASH]

        short.append(
            name + sum([two(k) for k in ("draft", "draft_error", "right", "error")], [])
        )

        def count_answer(k):
            if k not in a:
                return DASH
            v = sum(a[k]["fits"]) * a[k]["n"] / 100
            assert abs(v - round(v)) < 1e-7
            return f"{round(v):,}"

        signed.append(
            name
            + sum(
                [two(k) for k in ("drop", "drop_error", "within", "within_error")], []
            )
        )
        sub.append(
            name
            + fits(a["draft"])
            + fits(a["reflected_draft"] if "reflected_draft" in a else dict(fits=[]))
            + [
                count_answer(k)
                for k in (
                    "accepted",
                    "accepted_aligned",
                    "accepted_mirror",
                    "reflected_accepted",
                    "reflected_accepted_aligned",
                    "reflected_accepted_mirror",
                )
            ]
        )
        rates.append(
            name
            + sum(
                [
                    [
                        fmt(b[arm + "_" + k]["mean"]) if arm + "_" + k in b else DASH
                        for k in ("draft", "yes", "block")
                    ]
                    for arm in ("F", "L", "RF", "RL")
                ],
                [],
            )
        )
        rule.append(
            name
            + sum(
                [
                    two(k)
                    for k in (
                        "reflected_draft",
                        "reflected_draft_error",
                        "difference_draft",
                        "difference_draft_error",
                    )
                ],
                [],
            )
            + [
                fmt(a[k]["mean"]) if k in a else DASH
                for k in ("first_draft", "last_draft")
            ]
        )
    for tag, items in [
        ("students", short),
        ("studentsutility", rates),
        ("studentreverse", rule),
        ("studentgap", signed),
        ("studentjoint", sub),
    ]:
        table(tag, items or [r"\multicolumn{2}{l}{Pending} \\"])


def persistent_errors(g):
    allrows = []
    counts = {}
    for j, kind in enumerate(("one", "paired", "ordinary")):
        if j:
            allrows.append(r"\midrule")
        for t in SINGLE:
            a, b = [
                ev.repeated(g.value(kind, m, t), kind == "ordinary") for m in MODELS
            ]
            left, right = a["aligned"], b["aligned"]
            n = left.shape[-1]
            assert left.shape == right.shape
            bins = [np.bincount(x.sum(0), minlength=4) for x in (left, right)]
            for i, m in enumerate(MODELS):
                v = g.card(kind, m, t, "work")["paired_solved"]
                assert np.arange(4) @ bins[i] == round(
                    v["mean"] * v["n"] * len(v["fits"]) / 100
                )
            shared = [
                (left.any(0) & right.any(0)).sum(),
                (left.all(0) & right.all(0)).sum(),
            ]
            if kind == "one":
                for k, v in zip(
                    ("oAlways", "qAlways", "bothEver", "bothAlways"),
                    (bins[0][3], bins[1][3], *shared),
                ):
                    counts[k] = counts.get(k, 0) + int(v)
            allrows.append(
                [
                    ("Mixed", "Paired", "Single")[j] if t == SINGLE[0] else "",
                    NAMES[t],
                    n,
                    *bins[0],
                    *bins[1],
                    *shared,
                ]
            )
    table("frequencies", allrows)
    OUT["tables/recurrence.tex"] = "".join(
        rf"\newcommand{{\{k}}}{{{v}}}" + "\n" for k, v in counts.items()
    ).encode()


def parser_rows(g, official):
    """Separate the reader's response to a display edit from its trained preference."""
    changed, placement, controls = [], [], []
    models = [m for m in MODELS if "stop-" + m + "-gsm" in g.metrics]
    reference = official.report("line_stop/solvers")["panels"]
    seen = {}
    for t in TASKS:
        census = reference[t]["composition"]
        r = reference[t]["stats"]["values"]
        baseline = census["ms24"]
        changed.append(
            [
                NAMES[t],
                baseline["all"],
                baseline["changed"],
                baseline["problem"],
                baseline["expression"],
                census["qwen3"]["after_success"],
                census["o37"]["after_success"],
                baseline["initial_success"],
                baseline["after_success"],
                fmt(r["line"]["mean"], 2),
                ci(r["line"], "joint", 2),
            ]
        )
    eq = 0
    denom = 0
    for m in models:
        n = 1 if g.pilot else 3
        r = official.report(f"line_stop/{m}_{n}")
        equal = r["initial_replay"]
        eq += sum(equal.values())
        denom += len(equal)
        assert len(equal) == n * 3
        if m != models[0]:
            placement.append(r"\midrule")
            controls.append(r"\midrule")
        for t in TASKS:
            ref = reference[t]["composition"]
            x = g.value("stop", m, t)
            # Compare complete paired rows, including hidden and trim flags.
            # The archive permutes the original question IDs per writer.
            cols = [(scope, k) for scope in ("raw", "line") for k in sorted(x[scope])]
            records = sorted(zip(*(x[a][b] for a, b in cols), strict=True))
            assert (cols, records) == seen.setdefault(t, (cols, records))
            for k, h in (("old", "o37"), ("new", "ms24"), ("fixed", "qwen3")):
                for prefix, name in (
                    ("raw", "initial_success"),
                    ("line", "after_success"),
                ):
                    q = x[prefix][k]
                    assert len(q) == ref[h]["all"] and q.sum() == ref[h][name]
                    assert x[prefix][k + "_trim"].sum() == ref[h]["changed"]

            def val(scope, col):
                return g.card("stop", m, t, scope)[col]

            def bound(scope, col):
                v = val(scope, col)
                return [fmt(v["mean"]), ci(v)]

            def number(scope, col):
                return fmt(val(scope, col)["mean"])

            first = [NAMES[m] if t == TASKS[0] else "", NAMES[t]]
            placement.append(
                first
                + [
                    number("all", "equal_" + v)
                    for v in ("raw_gap", "line_gap", "gain_0", "gain_1")
                ]
                + bound("all", "equal_diff")
                + [val("isolated", "equal_diff")["n"]]
                + bound("isolated", "equal_diff")
                + [number("all", p + "_diff") for p in ("first", "last")]
            )
            line = val("new", "C")
            controls.append(
                first
                + [
                    fmt(
                        max(
                            val("replacement", p + "_replay")["mean"]
                            for p in ("first", "last", "equal")
                        ),
                        2,
                    )
                ]
                + bound("replacement", "raw_R")
                + bound("replacement", "line_R")
                + bound("replacement", "diff_R")
                + [line["n"]]
                + bound("new", "C")
                + [number("new", "W")]
            )
    table("solvercounts", changed)
    for name, rows in (("parsers", placement), ("placement", controls)):
        table(name, rows or [r"\multicolumn{2}{l}{Pending} \\"])
    OUT["tables/countsstop.tex"] = (
        rf"\newcommand{{\sameReplay}}{{{eq}}}"
        + "\n"
        + rf"\newcommand{{\numReplay}}{{{denom}}}"
        + "\n"
    ).encode()


def extended(g):
    rows = {
        name: []
        for name in (
            "longmain",
            "free",
            "reasoning",
            "reasonaccuracy",
            "reasonchecks",
            "draft",
            "draftaccuracy",
            "draftfits",
        )
    }
    for m, t in split_rows(TASKS):
        if not m:
            for group in rows.values():
                group.append(r"\midrule")
            continue
        prefix = [NAMES[m] if t == TASKS[0] else "", NAMES[t]]

        def nums(r, *keys):
            return [fmt(r[k]["mean"]) if k in r else DASH for k in keys]

        def card(kind, scope="conflicts"):
            if f"{kind}-{m}-{t}" not in g.metrics:
                assert g.pilot
                return {}
            return g.card(kind, m, t, scope)

        a = card("free")
        rows["free"].append(
            prefix
            + nums(
                a,
                "forkF_verbose",
                "forkL_verbose",
                "forkF_numeric",
                "forkL_numeric",
                "C",
                "W",
                "numeric_C",
                "numeric_W",
            )
        )
        w = card("word")
        v = card("whole")
        q = card("whole", "reference")
        rows["longmain"].append(
            prefix + nums(w, "C") + nums(v, "C", "W") + nums(q, "F", "L", "solo")
        )
        for label, kind in (("Token", "word"), ("All", "whole")):
            x = card(kind)
            r = card(kind, "reference")
            detail = [
                NAMES[m] if label == "Token" and t == TASKS[0] else "",
                NAMES[t] if label == "Token" else "",
                label,
            ]
            rows["reasoning"].append(
                detail
                + nums(x, "C")
                + [ci(x["C"])]
                + nums(x, "W")
                + [ci(x["W"])]
                + fits(x["C"])
                + nums(x, "pair", "mirror")
            )
            rows["reasonaccuracy"].append(
                detail
                + nums(
                    r,
                    "F_order0",
                    "F_order1",
                    "L_order0",
                    "L_order1",
                    "F",
                    "L",
                    "S",
                    "solo",
                    "both",
                    "F_capped",
                    "L_capped",
                )
            )
            lo = DASH
            if not g.pilot:
                lo = fmt(
                    min(
                        r[a + "_" + b]["adjusted"][0]
                        for a in ("F", "L")
                        for b in ("solo", "both", "S")
                    )
                )
            stem = "whole" if kind == "whole" else "fork"
            rows["reasonchecks"].append(
                detail
                + nums(
                    x,
                    "format",
                    "prose_C",
                    "prose_W",
                    "loose_C",
                    "loose_W",
                    stem + "F_box",
                    stem + "L_box",
                )
                + nums(r, "F_loose", "L_loose")
                + [lo]
            )
        a = card("draft")

        def valci(k):
            return ci(a[k]) if a else DASH

        rows["draft"].append(
            prefix
            + nums(a, "draft_C", "draft_W", "C", "W", "drop")
            + [valci("drop")]
            + nums(a, "drop_bad")
            + [valci("drop_bad")]
            + nums(a, "supply")
            + [valci("supply")]
        )
        r = card("draft", "reference")
        rows["draftaccuracy"].append(
            prefix
            + nums(
                a,
                "block",
                "draft_mean",
                "mean",
                "fix",
                "persist",
                "fail",
                "valid_mean",
                "invalid_mean",
                "bypass_mean",
            )
            + nums(r, "F", "L", "S")
        )
        rows["draftfits"].append(
            prefix
            + nums(a, "draft_C")
            + [valci("draft_C")]
            + nums(a, "draft_W")
            + [valci("draft_W")]
            + nums(a, "C")
            + [valci("C")]
            + nums(a, "W")
            + [valci("W")]
            + nums(a, "both_pair", "both_reverse")
        )
    for name, items in rows.items():
        table(name, items)
    labels = {
        "longgsm": "GSM8K",
        "longsvamp": "SVAMP",
        "longtab": "TabMWP",
        "add": "AddSub",
    }
    for name, tasks in (
        ("rules", [*SINGLE, "add"]),
        ("longrules", ["longgsm", "longsvamp", "longtab"]),
    ):
        rows = []
        robustness = []
        for m, t in split_rows(tasks):
            if not m:
                rows.append(r"\midrule")
                robustness.append(r"\midrule")
                continue
            key = "rules-" + m + "-" + t
            r = g.metrics.get(key, {})
            assert r or g.pilot
            a = r.get("cases", {})

            def details(k):
                return [fmt(a[k]["mean"]), ci(a[k])] if a else [DASH, DASH]

            def first(k):
                return (
                    [fmt(r["initial"][k]["mean"]), ci(r["initial"][k])]
                    if a
                    else [DASH, DASH]
                )

            initial = [NAMES[m] if t == tasks[0] else "", labels.get(t, NAMES.get(t))]
            n = [next(iter(a.values()))["n"] if a else DASH]
            if name == "rules":
                rows.append(
                    initial
                    + n
                    + nums(a, "correct_work_effect", "correct_direct_effect")
                    + details("correct_interaction")
                    + details("wrong_interaction")
                    + first("one_token_interaction")
                    + first("bad_one_token_interaction")
                )
                y = a.get("correct_interaction", {"fits": []})
                robustness.append(
                    initial
                    + fits(y)
                    + nums(
                        a,
                        "correct_cell00",
                        "correct_cell01",
                        "correct_cell10",
                        "correct_cell11",
                        "last_interaction",
                    )
                    + nums(
                        r.get("unique", {}), "correct_interaction", "wrong_interaction"
                    )
                )
            else:
                rows.append(
                    initial
                    + n
                    + nums(a, "many_work_mean", "many_direct_mean")
                    + details("many_mean_delta")
                    + nums(
                        a,
                        "single_work_mean",
                        "single_direct_mean",
                        "invalid_work_mean",
                        "invalid_direct_mean",
                    )
                )
        table(name, rows)
        if name == "rules":
            table("rulechecks", robustness)


def extended_numbers(g):
    def cards(k, s="conflicts", ma=None, ts=TASKS):
        return [
            g.card(k, m, t, s)
            for m in (MODELS if ma is None else ma)
            for t in ts
            if f"{k}-{m}-{t}" in g.metrics
        ]

    def spread(items, key):
        seq = [v[key]["mean"] for v in items]
        if not seq:
            assert g.pilot
            return DASH
        return fmt(min(seq)) + " to " + fmt(max(seq))

    def success(items, keys, positive=None, minimum=0):
        count = 0
        for v in items:
            if g.pilot or len(v[keys[0]]["fits"]) == 1:
                continue
            passed = all(v[k]["adjusted"][0] > minimum for k in keys)
            if positive:
                passed &= min(v[positive]["fits"]) > 0
            count += int(passed)
        return str(count)

    r = cards("rules", "cases", ts=SINGLE)
    d = cards("draft")
    o = cards("whole")
    return dict(
        freeFormat=spread(cards("free"), "format"),
        wordContrast=spread(cards("word"), "C"),
        wholeContrast=spread(o, "C"),
        wholeSpecific=spread(o, "W"),
        wholePass=success(o, ("C", "W"), "C"),
        longFormat=spread(o + cards("word"), "format"),
        draftContrast=spread(d, "draft_C"),
        finalContrast=spread(d, "C"),
        prefilledContrast=spread(d, "supply"),
        draftPass=success(d, ("draft_C", "draft_W"), "draft_C"),
        draftFinalPass=success(d, ("C", "W"), "C"),
        draftDrop=success(d, ("drop", "drop_bad")),
        activeEffect=spread(r, "correct_interaction"),
        activePass=success(
            r, ("correct_interaction", "wrong_interaction"), "correct_interaction"
        ),
        multiFollow=spread(
            cards("rules", "cases", ts=["longgsm", "longtab", "longsvamp"]),
            "many_mean_delta",
        ),
    )


def macros(g):
    def array(k, v, s):
        tasks = SINGLE if k in ("one", "paired", "ordinary") else TASKS
        return [g.card(k, m, t, s)[v]["mean"] for m in MODELS for t in tasks]

    def bounds(k, v, s="conflicts"):
        values = array(k, v, s)
        return fmt(min(values)) + "--" + fmt(max(values))

    def maxabs(k, v, s):
        numbers = array(k, v, s)
        return fmt(np.ceil(10 * max(map(abs, numbers))) / 10)

    macros = dict(
        oneRange=bounds("one", "C", "work"),
        directMax=maxabs("one", "C", "direct"),
        oneError=bounds("one", "W", "work"),
        initialRange=bounds("one", "one_token", "work_start"),
        initialError=bounds("one", "bad_one_token", "work_start"),
        spelling=bounds("one", "C", "verbal"),
        showRange=bounds("one", "C", "show"),
        skipMax=maxabs("one", "C", "skip"),
        explicitRange=bounds("one", "C", "explicit"),
        pathRange=bounds("path", "C"),
        pathError=bounds("path", "W"),
        pathNear=bounds("path", "next"),
        pathDirect=bounds("path", "direct"),
        transferRange=bounds("transfer", "C"),
        repeatRange=bounds("replay", "draw_C"),
        traceRange=bounds("trace", "C"),
        repeatWrong=bounds("replay", "draw_W"),
        altered=bounds("replay", "joint_W", "edits"),
    )
    for kind in ("path", "transfer"):
        scores = [ev.effects(g.value(kind, m, t)) for m in MODELS for t in TASKS]
        for field, macro in (
            ("pair", "Observed"),
            ("mirror", "Reverse"),
            ("paths", "Exact"),
            ("qualified", "Skilled"),
            ("reverse", "ReverseSkilled"),
            ("strict", "Restricted"),
            ("strict_pool", "RestrictedN"),
        ):
            n = int(sum(row[field].sum() for row in scores))
            macros[kind + macro] = f"{n:,d}"
        den = sum(row["C"].size for row in scores)
        macros[kind + "Den"] = f"{den:,d}"
        macros[kind + "Rate"] = fmt(
            100 * sum(row["pair"].sum() for row in scores) / den
        )
    counts = {"all_values": "editFour", "reverse": "editReverse"}
    for key, code in counts.items():
        num = den = total = 0
        for m in MODELS:
            for t in TASKS:
                z = g.value("replay", m, t)
                y = ev.replay(z)[key]
                mask = z["masks"]["changed"]
                num += round(4 * y[:, mask].sum())
                den += 4 * y[:, mask].size
                total += 4 * y.size
        macros[code] = f"{num:,d}"
        macros["editN"] = f"{den:,d}"
        macros["editAll"] = f"{total:,d}"
    for kind in ("paired", "ordinary"):
        if g.has(kind):
            macros[kind + "Effect"] = bounds(kind, "C", "work")
            macros[kind + "Direct"] = bounds(kind, "C", "direct")
            macros[kind + "Error"] = bounds(kind, "W", "work")
        else:
            for entry in ("Effect", "Direct", "Error"):
                macros[kind + entry] = r"\emph{pending}"
    for k, kind in [(kk, kk) for kk in ("one", "paired", "ordinary")]:
        for a, field, scope in (
            ("Late", "last", "work"),
            ("Lower", "lower", "work"),
            ("Relative", "relative", "work"),
            ("Seen", "one_token_coverage", "work_start"),
            ("Mass", "mass_coverage", "work"),
            ("Other", "W", "direct"),
            ("Divergence", "diff_relative", "work"),
        ):
            if field in g.card(k, "o37", "asdiv", scope):
                macros[kind + a] = bounds(k, field, scope)
        for ms, alias in ((MODELS, ""), (["o37"], "Olmo"), (["qwen3"], "Qwen")):
            items = [g.card(k, m, t, "work") for m in ms for t in SINGLE]
            for field, name in (
                ("pair", "Reversals"),
                ("mirror", "Mirrors"),
                ("direct_solved", "AllDirect"),
                ("paired_solved", "Both"),
                ("reverse_solved", "Opposite"),
                ("C", "N"),
            ):
                value = sum(
                    (
                        round(
                            v[field]["mean"]
                            * v[field]["n"]
                            * len(v[field]["fits"])
                            / 100
                        )
                        if field != "C"
                        else v[field]["n"] * len(v[field]["fits"])
                    )
                    for v in items
                )
                macros[kind + alias + name] = f"{value:,d}"
            for field, name in (
                ("W", "ErrRange"),
                ("C", "Accuracy"),
                ("last", "LastRange"),
                ("Fgap", "FirstGap"),
                ("Lgap", "LastGap"),
            ):
                vals = [z[field]["mean"] for z in items]
                macros[kind + alias + name] = fmt(min(vals)) + " to " + fmt(max(vals))
    macros["massPositive"] = str(
        sum(
            g.card("one", m, t, "work")["lower"]["adjusted"][0] > 0
            for m in MODELS
            for t in SINGLE
        )
    )
    for term in ["C", "W", "delta", "diff_C"]:
        assert all(
            g.card("one", m, t, "work")[term]["adjusted"][0] > 0
            for m in MODELS
            for t in SINGLE
        ), term
    assert all(
        max(map(abs, g.card("one", m, t, "direct")["C"]["adjusted"])) < 5
        for m in MODELS
        for t in SINGLE
    )
    for name, k, s, f in (
        ("strongestStep", "one", "work", "C"),
        ("wrongOne", "one", "work", "W"),
        ("wholeAnswer", "one", "direct", "C"),
    ):
        y = g.card(k, "o37", "asdiv", s)[f]
        macros[name] = fmt(y["mean"])
        macros[name + "CI"] = ci(y)
    for name, f in (
        ("asdivFOne", "F1"),
        ("asdivFTwo", "F2"),
        ("asdivLOne", "L1"),
        ("asdivLTwo", "L2"),
    ):
        macros[name] = fmt(g.card("one", "o37", "asdiv", "work")[f]["mean"])
    macros.update(extended_numbers(g))
    macros.update(controlled(g))
    macros.update(collectors(g))
    macros.update(accepted(g))
    if g.pilot:
        macros["pilotFlag"] = (
            r"\par\noindent\textbf{Internal layout only. First-fit pilot.}\par"
        )
    else:
        macros["pilotFlag"] = ""
    table(
        "values", [r"\newcommand{\%s}{%s}" % (k, v) for k, v in sorted(macros.items())]
    )


def accepted(g):
    allr = []
    details = []
    stubs = []
    tiny = []
    rate = []
    profiles = []
    total = 0
    arithmetic = 0
    nall = 0
    sums = {
        k: 0
        for k in (
            "accepted",
            "accepted_aligned",
            "accepted_mirror",
            "stable_aligned",
            "stable_mirror",
            "all_steps",
            "stable_paths",
        )
    }
    passed = {k: 0 for k in ("Passed", "Large", "Matched", "Later", "Drop")}
    for m, t in split_rows(TASKS):
        if not m:
            for a in [allr, details, stubs, tiny, rate, profiles]:
                a.append(r"\midrule")
            continue
        head = [NAMES[m] if t == TASKS[0] else "", NAMES[t]]
        key = f"draft-{m}-{t}"
        if key not in g.values:
            assert g.pilot
            for a, width in [
                (allr, 12),
                (details, 12),
                (stubs, 12),
                (tiny, 6),
                (rate, 11),
                (profiles, 10),
            ]:
                a.append(head + [DASH] * width)
            continue
        data = g.metrics[key]
        r = data["verified"]
        y = ev.verification(g.values[key])
        total += y["accepted"].size
        for k in sums:
            sums[k] += int(y[k].sum())

        def count(k):
            return int(y[k].sum())

        def score(k):
            return fmt(r[k]["mean"])

        def interval(k):
            return [score(k), ci(r[k])]

        def test(z, cut):
            return (
                min(z[k]["adjusted"][0] for k in ["within", "within_error"]) > cut
                and min(z["within"]["fits"]) > 0
            )

        passed["Passed"] += int(test(r, 0))
        passed["Large"] += int(test(r, 5))
        passed["Matched"] += int(r["accepted_signed"]["adjusted"][0] > 0)
        passed["Drop"] += int(
            min(r[k]["adjusted"][0] for k in ["drop", "drop_error"]) > 0
        )
        last = data.get("lasttwo")
        if last:
            passed["Later"] += int(test(last, 0))
        tiny.append(
            head
            + [
                score("draft"),
                score("right"),
                score("within"),
                score("within_error"),
                count("accepted_aligned"),
                count("accepted_mirror"),
            ]
        )
        allr.append(
            head
            + [
                y["accepted"].size,
                count("accepted"),
                *interval("within"),
                *interval("within_error"),
                score("outside"),
                score("outside_error"),
                count("accepted_aligned"),
                count("accepted_mirror"),
                *interval("accepted_signed"),
            ]
        )
        details.append(
            head
            + [
                count(k)
                for k in (
                    "aligned",
                    "mirror",
                    "accepted_aligned",
                    "accepted_mirror",
                    "all_steps",
                    "all_steps_mirror",
                    "stable",
                    "stable_aligned",
                    "stable_mirror",
                    "stable_paths",
                    "stable_paths_mirror",
                )
            ]
            + [int(np.any(y["accepted_aligned"], axis=0).sum())]
        )
        stubs.append(
            head
            + fits(r["within"])
            + fits(r["within_error"])
            + [
                fmt(last[k]["mean"]) if last else DASH
                for k in ("within", "within_error")
            ]
            + [ci(last[k]) if last else DASH for k in ("within", "within_error")]
            + [
                count("accepted_aligned"),
                int(np.all(y["accepted_aligned"], axis=0).sum()),
            ]
        )
        rate.append(
            head
            + [
                score(k)
                for k in ("correct", "draft_rate", "draft_bad", "verified_mistake")
            ]
            + [
                fmt(100 * y[n].sum() / y[q].sum()) if y[q].sum() else DASH
                for n, q in (
                    ("verified_mistake", "correct"),
                    ("within", "accepted"),
                    ("within_error", "accepted"),
                    ("kept_switches", "accepted"),
                    ("kept_supply", "accepted"),
                )
            ]
            + [score("expose"), score("restore")]
        )
        profiles.append(
            head
            + sum(
                (interval(k + "_C") for k in ("free", "valid", "invalid", "bypass")), []
            )
            + [score("supply"), score("switches")]
        )
        arithmetic += int(round(y["verified_mistake"].sum() * 4))
        nall += int(round(y["correct"].sum() * 4))
    table("verify", allr)
    table("accepted", tiny)
    table("vdetails", details)
    table("vfits", stubs)
    table("vrate", rate)
    table("profiles", profiles)
    values = dict(
        countVerified=f"{sums['accepted']:,}",
        countAll=f"{total:,}",
        vRight=f"{nall:,}",
        vMistakes=f"{arithmetic:,}",
        vPercent=fmt(100 * arithmetic / nall) if nall else DASH,
    )
    values.update(
        {
            "v" + suffix: str(sums[name])
            for name, suffix in [
                ("accepted_aligned", "Aligned"),
                ("accepted_mirror", "Mirror"),
                ("stable_aligned", "Stable"),
                ("stable_mirror", "StableMirror"),
                ("all_steps", "All"),
                ("stable_paths", "Exact"),
            ]
        }
    )
    values.update({"v" + k: str(n) for k, n in passed.items()})
    return values


def collectors(g):
    meds = []
    recover = []
    absolute = []
    fix = []
    rate = []
    extra = []
    metrics = dict(dosePass=0, splitPass=0, splitMaintain=0, splitBoth=0, splitWins=0)
    err = []
    total = []
    extra_cs = []
    earlier = []
    nprec = 0
    for m in ("o37", "qwen3", "q314", "gr8"):
        for ix, t in enumerate(TASKS):
            data = g.metrics.get(f"trace-{m}-{t}")
            label = NAMES.get(m, {"q314": "Qwen3 14B", "gr8": "Granite 8B"}.get(m, ""))
            names = [label if ix == 0 else "", NAMES[t]]
            if not data:
                assert g.pilot
                extra.append(names + [DASH] * 11)
                continue
            y, c, h, s, b = [
                data[k]
                for k in ["sensitivity", "complete", "full", "conflicts", "ceiling"]
            ]

            def val(d, f):
                return fmt(d[f]["mean"]) if f in d else DASH

            def bounds(d, f):
                return ci(d[f]) if f in d else DASH

            def two(d, f):
                return [val(d, f), bounds(d, f)]

            def lower(d, f):
                return fmt(d[f]["adjusted"][0]) if "adjusted" in d.get(f, {}) else DASH

            if m not in MODELS:
                extra.append(
                    names
                    + two(s, "C")
                    + two(s, "W")
                    + [val(h, f) for f in ("p100", "p0", "p50")]
                    + [
                        val(c, "solver_b"),
                        val(c, "oracle"),
                        val(c, "permissive"),
                        val(s, "pair"),
                    ]
                )
                extra_cs.append(s["C"]["mean"])
                continue
            if not g.pilot:
                expected = all(
                    0
                    < y["C65_" + f]["mean"]
                    < y["C80_" + f]["mean"]
                    < y["C100_" + f]["mean"]
                    for f in ("value", "wrong")
                )
                positive = all(
                    y["C" + d + "_" + f]["adjusted"][0] > 0
                    for d in ("80", "100")
                    for f in ("value", "wrong")
                )
                seed = all(
                    min(y["C" + d + "_value"]["fits"]) > 0 for d in ("80", "100")
                )
                metrics["dosePass"] += int(expected and positive and seed)
                small = all(s[k]["adjusted"][0] > 0 for k in ("plus", "minus"))
                keep = all(
                    h[f"balance{a}_minus_p{z}"]["adjusted"][0] > -1
                    for a in ("100", "0")
                    for z in (a, "50")
                )
                metrics["splitPass"] += int(small)
                metrics["splitMaintain"] += int(keep)
                metrics["splitBoth"] += int(small and keep)
                metrics["splitWins"] += int(
                    all(
                        h[f"balance{a}_minus_p50"]["adjusted"][0] > 0
                        for a in ("0", "100")
                    )
                )
                earlier.append(y["C80_value"]["mean"])
            for field, f in (("value", "Correct"), ("wrong", "Error")):

                def item(tag):
                    return two(y, tag + "_" + field)

                meds.append(
                    names
                    + [f]
                    + item("C65")
                    + item("C80")
                    + item("C100")
                    + item("rise80")
                    + item("rise100")
                )
            fix.append(
                names
                + two(s, "minus")
                + two(s, "plus")
                + [
                    lower(h, f"balance{a}_minus_p{z}")
                    for a in ("100", "0")
                    for z in (a, "50")
                ]
                + [val(h, "balance100"), val(h, "balance0"), val(h, "p50")]
            )

            def smaller(arm):
                return fmt(min(c[f"{arm}_{i}"]["mean"] for i in (0, 1)))

            absolute.append(
                names
                + [
                    val(c, k)
                    for k in (
                        "solver_a",
                        "solver_b",
                        "random",
                        "oracle",
                        "permissive",
                        "base",
                    )
                ]
                + [smaller(k) for k in ("p100", "p0", "balance100", "balance0", "p50")]
            )
            rate.append(
                names
                + [
                    val(y, k)
                    for k in ("C100_true_steps", "C100_false_steps", "C100_relaxed")
                ]
                + [
                    val(c, k + "_" + f)
                    for f in ("ended", "format", "loose")
                    for k in ("p100", "p0")
                ]
                + [val(b, k) for k in ("p100", "p0", "p50")]
            )
            for arm in ("p100", "p0", "p50"):
                x = data["unseen"]
                line = names + [
                    arm[1:],
                    x[arm + "_correct"]["n"],
                    val(x, arm + "_correct"),
                    val(x, arm + "_both_orders"),
                ]
                line.extend(val(b, arm + "_" + k) for k in ("valid", "invalid", "lost"))
                line += two(b, arm) + [val(b, arm + "_above")]
                recover.append(line)
            v = data["distinct"]
            err.append(v["p100_effect"]["mean"])
            nprec += int(v["p100_effect"]["adjusted"][0] > 0)
            total.append(
                names
                + [
                    v["p100_effect"]["n"],
                    val(v, "p100_first_minus_last"),
                    val(v, "p0_first_minus_last"),
                ]
                + two(v, "p100_effect")
                + two(v, "balance100_effect")
                + [
                    val(v, "p100_aligned"),
                    val(v, "p100_mirror"),
                    val(v, "p100_correct"),
                    val(v, "p0_correct"),
                ]
            )
    for name, arr in [
        ("dose", meds),
        ("certainty", fix),
        ("oracle", absolute),
        ("corrections", recover),
        ("extra", extra),
        ("novel", total),
        ("length", rate),
    ]:
        table(name, arr)

    def span(arr):
        if not arr:
            assert g.pilot
            return DASH
        return fmt(min(arr)) + " to " + fmt(max(arr))

    return {
        **{k: str(v) for k, v in metrics.items()},
        "otherReaders": span(extra_cs),
        "effectEighty": span(earlier),
        "mistakes": span(err),
        "distinctOK": str(nprec),
    }


def controlled(g):
    labels = {
        **NAMES,
        "apps": "APPS",
        "spider": "Spider",
        "bird": "BIRD",
        "grad": "Gradient",
        "adam": "Adam",
    }
    models = (*TASKS, "apps", "bird", "spider")
    code = {"gsm": "Math", "apps": "Python", "bird": "SQL"}
    allrows = []
    exposure = []
    short = []
    loss = []
    passed = {}
    kept = {"grad": [], "adam": []}
    peak = []
    n_ex = []
    n_batches = 0
    n_failed = 0
    n_verified = 0
    n_controls = 0
    for k in ("grad", "adam"):
        for m in MODELS:
            seen = False
            for t in models:
                key = f"{k}-{m}-{t}"
                if key not in g.values:
                    assert g.pilot
                    continue
                y = g.card(k, m, t)
                h = ev.control_steps(g.values[key], k)
                cuts = ["minus", "plus"]
                if t in TASKS:
                    cuts.append("wrong_J")
                response = (
                    all(y[field]["adjusted"][0] > 0 for field in cuts)
                    and y["J"]["adjusted"][0] > 5
                    and min(y["J"]["fits"]) > 0
                )
                match = all(h["passes"])
                passed[(m, k, t)] = match and response
                move = all(
                    a < b
                    for a, b in zip(
                        h["arms"]["KF"]["later_loss"], h["arms"]["KL"]["later_loss"]
                    )
                )
                line = [
                    labels[k] if not seen else "",
                    labels[m] if not seen else "",
                    labels[t],
                ]
                seen = True
                line.extend(
                    [
                        fmt(y["J"]["mean"]),
                        *fits(y["J"]),
                        ci(y["J"], "interval95"),
                        ci(y["J"]),
                        fmt(y["K"]["mean"]),
                        *fits(y["K"]),
                        ci(y["K"], "interval95"),
                        ci(y["K"]),
                    ]
                )
                allrows.append(line)
                if t in code:
                    n = len(h["active"])
                    n_batches += sum(h["active"])
                    n_failed += sum(h["dropped"])
                    n_verified += sum(h["passes"])
                    n_controls += n
                    n_ex.extend(x / z for x, z in zip(h["exposed"], h["active"]))
                    peak.extend(h["max_error"])
                    metric = "gradient_kept" if k == "grad" else "optimizer_kept"
                    retained = [
                        [100 * np.mean(h["arms"][arm][metric]) for arm in pair]
                        for pair in (("JF", "JL"), ("KF", "KL"))
                    ]
                    if t == "gsm":
                        kept[k].extend(
                            100 * item
                            for arm in ("JF", "JL")
                            for item in h["arms"][arm][metric]
                        )
                    exposure.append(
                        [
                            labels[k] if t == "gsm" else "",
                            labels[m] if t == "gsm" else "",
                            code[t],
                            "/".join(str(int(z)) for z in h["arms"]["JF"]["treated"]),
                            sum(h["active"]),
                            sum(h["exposed"]),
                            sum(h["dropped"]),
                            fmt(100 * max(h["max_error"]), 3),
                            *[fmt(x, 1) for sub in retained for x in sub],
                            "yes" if move else "no",
                        ]
                    )
                    for arm in ("JF", "JL", "KF", "KL"):
                        b = h["arms"][arm]
                        loss.append(
                            [
                                labels[k] if (arm == "JF" and t == "gsm") else "",
                                labels[m] if (arm == "JF" and t == "gsm") else "",
                                code[t] if arm == "JF" else "",
                                arm,
                                *[
                                    fmt(v, 3)
                                    for term in ("first_loss", "later_loss")
                                    for v in b[term] + [0] * (3 - n)
                                ],
                                fmt(100 * np.mean(b["gradient_kept"])),
                                fmt(100 * np.mean(b["optimizer_kept"])),
                                fmt(np.mean(b["grad_path"]), 4),
                                fmt(np.mean(b["grad_shift"]), 4),
                                fmt(np.mean(b["adam_shift"]), 4),
                                fmt(np.mean(b["overall"]), 3),
                            ]
                        )
                        if n == 1:
                            for j in (5, 6, 8, 9):
                                loss[-1][j] = DASH
            allrows.append(r"\midrule")
    for m in MODELS:
        for i, t in enumerate(TASKS):
            line = [labels[m] if i == 0 else "", labels[t]]
            for k in ("grad", "adam"):
                if f"{k}-{m}-{t}" not in g.values:
                    line.extend([DASH] * 3)
                    continue
                y = g.card(k, m, t)
                line.extend([fmt(y[field]["mean"]) for field in ("J", "K", "wrong_J")])
            short.append(line)
        if m == MODELS[0]:
            short.append(r"\midrule")
    table("ctrlshort", short)
    table("ctrlfull", allrows[:-1])
    table("ctrldose", exposure)
    table("ctrlend", loss)
    contrast = []
    for (m, k, t), ok in passed.items():
        y = g.card(k, m, t)
        fields = [labels[k], labels[m], labels[t], y["J"]["n"]]
        for f in ("minus", "plus", "wrong_J", "wrong_K"):
            if f in y:
                fields.extend([fmt(y[f]["mean"]), ci(y[f])])
            else:
                fields.extend([DASH, DASH])
        fields.extend(
            [
                "yes" if ok else "no",
                "yes" if max(map(abs, y["K"]["adjusted"])) < 5 else "no",
            ]
        )
        contrast.append(fields)
    table("ctrlcompare", contrast)

    def spread(nums):
        if not nums:
            return DASH
        return fmt(min(nums)) + " to " + fmt(max(nums))

    return dict(
        ctrlGradKept=spread(kept["grad"]),
        ctrlAdamKept=spread(kept["adam"]),
        ctrlMath=str(sum(status for (m, k, t), status in passed.items() if t in TASKS)),
        ctrlProg=str(
            sum(status for (m, k, t), status in passed.items() if t not in TASKS)
        ),
        ctrlBatches=f"{n_batches:,}",
        ctrlLost=str(n_failed),
        ctrlAcc=fmt(100 * max(peak, default=0), 3),
        ctrlExposure=fmt(100 * min(n_ex, default=0)),
        ctrlValid=str(n_verified),
        ctrlCount=str(n_controls),
    )


def public_tables(g, official):
    """Bind public-list tables to both result JSON and the stand-alone supplement."""
    from zipfile import ZipFile

    n = 1 if g.pilot else 3
    folder = HERE / ("build/list-pilot.zip" if g.pilot else "selection.zip")
    with ZipFile(folder) as z:
        index = json.loads(z.read("grades.json"))
        assert index["fits"] == n and index["rational"] == 341
        store = {k: z.read(k) for k in z.namelist() if k.endswith(".npz")}
    table_rows = []
    pairs = []
    core = []
    tests = []
    pass_size = []
    list_values = {}
    sample = official.report("wild/sample")
    assert sample["training"]["chosen"]["count_ties"] == 753
    assert sample["training"]["chosen"]["unique"] == 1952
    assert sample["test"]["chosen"]["n"] == 640

    def interval(point, name="adjusted2"):
        lo, hi = point[name]
        return "[" + fmt(lo) + ", " + fmt(hi) + "]"

    def delta(first, other):
        return first + r"$-$" + other

    for m in MODELS:
        results = {}
        contrasts = {}
        strict = {}
        name = NAMES[m]
        for variant in index["series"]:
            label = m + "_" + variant
            slug = label + "_" + str(n)
            if variant == "reflected":
                inv = official.report("public_order/inventory")
                r = check = official.report(f"public_order/{m}_{n}")
                assert r["inventory"] == official.files["public_order/inventory.json"]
                assert inv["counts"]["changed_position"] == 690
                assert inv["counts"]["changed_prompt"] == 753
                assert len(inv["veto"]) == 0
                assert inv["writers"][m]["changes"] == {"0": 2048}
            else:
                doc = ("wild/" if variant == "all" else "wild_factorial/") + slug + "s"
                r = official.report(doc)
                check = official.report("public_derivations/" + slug)
                assert official.files[doc + ".json"] == check["inputs"]
            assert check["archive"] == sha256(store[label + ".npz"]).hexdigest()
            for group, data in r["results"].items():
                core_data = {k: v for k, v in data.items() if k != "endpoints"}
                h = sha256(
                    json.dumps(
                        core_data, sort_keys=True, separators=(",", ":")
                    ).encode()
                ).hexdigest()
                assert h == index["digests"][label][group]
                if variant == "reflected":
                    z = data["contrasts"]["Logged_Reflect"]
                    gap = z["gap"]
                    pass_size.append(
                        [
                            name,
                            {
                                "all": "All",
                                "rational": "Exact",
                                "two": "Two",
                                "many": "Longer",
                            }[group],
                            data["n"],
                        ]
                        + [
                            fmt(data["statistics"][b]["gap"]["estimate"])
                            for b in ["Logged", "Reflect"]
                        ]
                        + [fmt(gap["estimate"]), interval(gap, "ci95"), interval(gap)]
                        + [fmt(val) for val in gap["each"]]
                        + [fmt(z[t]["estimate"]) for t in ["original", "mean", "worst"]]
                    )
                    if group not in ("all", "rational"):
                        continue
                dest = contrasts if group == "all" else strict
                dest.update(data["contrasts"])
                dest.update(data.get("history", {}))
                if group == "all":
                    for k, v in data["statistics"].items():
                        assert results.setdefault(k, v) == v
        if table_rows:
            for rows in [table_rows, pairs, core]:
                rows.append(r"\midrule")
        for h in [
            "base",
            "Logged",
            "Draw",
            "Early",
            "Late",
            "Restore",
            "Whole",
            "Shared",
            "Reflect",
        ]:
            if h not in results:
                assert g.pilot
                continue
            z = results[h]
            indicators = z["output"]
            table_rows.append(
                [
                    name,
                    h if h != "base" else "Unadapted",
                    *[
                        fmt(z[x]["estimate"])
                        for x in ("original", "first", "last", "mean", "worst", "gap")
                    ],
                    *[
                        fmt(float(np.mean(indicators[x][:2])))
                        for x in ("winner_copy", "any_copy", "capped", "missing")
                    ],
                    fmt(float(np.mean(indicators["length"][:2])), 0),
                ]
            )
        for h in [
            "Logged_Draw",
            "Early_Late",
            "Restore_Whole",
            "Logged_Whole",
            "Logged_Restore",
            "Draw_Whole",
            "interaction",
            "Shared_Logged",
            "Shared_Draw",
            "Shared_Whole",
            "Logged_Reflect",
        ]:
            if h not in contrasts:
                assert g.pilot
                continue
            z = contrasts[h]
            gap = z["gap"]
            if h == "interaction":
                label = "Interaction"
            else:
                a, b = h.split("_")
                label = delta(a, b)
                if a == "Early":
                    label = "(" + label + ")/2"
            vals = [fmt(x) for x in gap["each"]]
            assert len(vals) == n
            pairs.append(
                [
                    name,
                    label,
                    fmt(gap["estimate"]),
                    interval(gap, "ci95"),
                    interval(gap),
                    *(vals + [DASH] * (3 - n)),
                    fmt(strict[h]["gap"]["estimate"]),
                    fmt(z["original"]["estimate"]),
                    fmt(z["mean"]["estimate"]),
                ]
            )
            if h in ("Early_Late", "Logged_Draw", "Logged_Reflect"):
                e = z["switch"]
                r = z["reverse"]
                core.append(
                    [
                        name,
                        label,
                        fmt(gap["estimate"]),
                        interval(gap),
                        e["count"],
                        e["distinct"],
                        e["copy"],
                        e["number"],
                        r["count"],
                        r["distinct"],
                        r["copy"],
                        r["number"],
                    ]
                )
        if not g.pilot:
            z = contrasts["Shared_Logged"]
            tests.append(
                [
                    name,
                    fmt(z["absolute"]["estimate"]),
                    interval(z["absolute"], "ci95"),
                    *[
                        s
                        for k in ["original", "mean", "worst"]
                        for s in [fmt(z[k]["estimate"]), interval(z[k], "ci95")]
                    ],
                ]
            )
        for prefix, key in [
            ("Natural", "Logged_Draw"),
            ("Contrast", "Early_Late"),
            ("Reflected", "Logged_Reflect"),
            ("Complete", "Logged_Whole"),
        ]:
            list_values["list" + name.replace(" ", "") + prefix] = (
                fmt(contrasts[key]["gap"]["estimate"]) if key in contrasts else DASH
            )
        list_values["list" + name.replace(" ", "") + "Raw"] = fmt(
            results["Logged"]["gap"]["estimate"]
        )
    OUT["tables/listvalues.tex"] = "".join(
        rf"\newcommand{{\{k}}}{{{val}}}" + "\n" for k, val in list_values.items()
    ).encode()
    table("listsize", pass_size or [[DASH] * 14])
    table("liststats", table_rows)
    table("listcontrasts", pairs)
    table("listmirrors", core)
    table("listtrade", tests or [[DASH] * 9])


def prefix_mass(official):
    """Compare the actual token-loss tables in paired optimization steps."""
    rows = []
    for m in MODELS:
        if rows:
            rows.append(r"\midrule")
        study = official.report("prefix_mass/" + m + "_treatment")["studies"]
        for key, title in (
            ("first", r"\earlier{} vs.\ \later{}"),
            ("next", r"\adjacent{}"),
            ("paired", "Paired"),
            ("heading", "Headings"),
            ("complete", "Single"),
            ("split", r"\balance{}"),
        ):
            vals = list(study[key].values())
            assert len(vals) == 3

            def avg(name):
                return np.mean([x[name] for x in vals])

            for v in vals:
                d, a, e, r, leaf = map(
                    v.get,
                    (
                        "table_distance",
                        "reassigned",
                        "exposure",
                        "prompt_mass_distance",
                        "terminal_distance",
                    ),
                )
                assert e - 1e-8 <= d <= a + e + 1e-8
                if key in ("heading", "complete"):
                    assert v["flow_violations_left"] == v["flow_violations_right"] == 0
                    assert (
                        abs(d - e + r - leaf) < 1e-8
                        and a >= leaf - r - 1e-8
                        and 2 * e >= leaf + r - 1e-8
                    )
                else:
                    assert (
                        min(v["flow_violations_left"], v["flow_violations_right"]) > 0
                    )
                if key == "heading":
                    assert v["changed_position_bins"] == 0
            rows.append(
                [
                    NAMES[m],
                    title,
                    str(vals[0]["batches"]),
                    *[
                        fmt(100 * avg(k), 2)
                        for k in (
                            "reassigned",
                            "exposure",
                            "table_distance",
                            "prompt_mass_distance",
                            "terminal_distance",
                        )
                    ],
                    f"{avg('changed_conditionals'):,.0f}",
                    f"{avg('changed_position_bins'):,.0f}",
                    f"{avg('flow_violations_left'):,.0f}",
                    f"{avg('flow_violations_right'):,.0f}",
                ]
            )
        for a, b in zip(study["first"].values(), study["next"].values(), strict=True):
            assert (
                a["reassigned"]
                == a["table_distance"]
                == b["exposure"]
                == b["table_distance"]
            )
            assert a["exposure"] == b["reassigned"] == 0
        for a, b in zip(
            study["complete"].values(), study["split"].values(), strict=True
        ):
            assert a["exposure"] == b["exposure"] and b["reassigned"] == 0
    table("prefixmass", rows)


def generator_tests(g, official):
    """The exploratory observation that led to the single-operation experiment."""
    import generator_cases as gc

    rows = []
    out = {}
    for kind, proposer, name in [
        ("path", "o37", "OLMo"),
        ("transfer", "ms24", "Mistral"),
    ]:
        if rows:
            rows.append(r"\midrule")
        for m in MODELS:
            root = official.report("path_values/" + m + ("_screen" if g.pilot else ""))[
                "results"
            ]
            for t in TASKS:
                raw = root[proposer + "_" + t]
                w = gc.estimates(kind, t, g.value(kind, m, t))
                for mode, name_map in (
                    (
                        "choose",
                        dict(C="first_final", W="first_wrong", next="next_final"),
                    ),
                    ("only", dict(direct="first_final", directW="first_wrong")),
                ):
                    r = raw[mode]["slices"]["both_one"]
                    assert w["n"] == r["n"]
                    if not w["n"]:
                        assert r["values"] == {}
                        continue
                    assert r["rng"] == w["seed"]
                    for new, old in name_map.items():
                        # Question order in the release is permuted. All original
                        # point estimates and fits are invariant. The new intervals
                        # use the public ordering directly.
                        for key in ("mean", "fits"):
                            assert np.allclose(
                                w["values"][new][key],
                                r["values"][old][key],
                                rtol=0,
                                atol=1e-8,
                            ), (m, t, mode, key)
                if not w["n"]:
                    continue
                v = w["values"]

                def num(k):
                    return fmt(v[k]["mean"])

                def band(k):
                    return ci(v[k], "joint")

                rows.append(
                    [
                        name,
                        NAMES[m],
                        NAMES[t],
                        w["n"],
                        num("C"),
                        num("closed"),
                        num("incorrect"),
                        num("direct"),
                        num("diff"),
                        band("diff"),
                        num("diff_wrong"),
                        band("diff_wrong"),
                        w["qualified"],
                        w["mirror"],
                        w["no_substring"],
                        fmt(w["restricted_diff"]["mean"])
                        if w["restricted_diff"]
                        else DASH,
                    ]
                )
                if t == "tab":
                    for key in ("closed", "direct", "diff"):
                        out["generated" + name + NAMES[m] + key] = num(key)
    OUT["tables/genvalues.tex"] = "".join(
        rf"\newcommand{{\{k}}}{{{v}}}" + "\n" for k, v in out.items()
    ).encode()
    table("generated", rows)


def repeated_patterns(g, official):
    """Rebuild eight-way events directly from display-level grades across fits."""
    counts = {
        k: 0
        for k in (
            "againN",
            "againPredicted",
            "againReversed",
            "againMirror",
            "againOther",
            "againBoth",
            "againBothMirror",
        )
    }
    for m in MODELS:
        for t in TASKS:
            if f"student-{m}-{t}" not in g.values:
                assert g.pilot
                continue
            x = g.value("student", m, t)
            grades = x["grade"]
            if len(grades) < 4 or len(grades["F"]["yes"]) != 3:
                assert g.pilot
                continue
            mask = x["masks"]["hidden"]
            right = x["masks"]["s0"][mask].astype(bool)
            work = np.column_stack([right, ~right])
            events = official.report(f"inheritance/{m}_all")["panels"][t]["events"]
            counts["againN"] += len(work)
            pairs = []
            for names, tag, keys in (
                (("F", "L"), "", ("againPredicted", "againMirror")),
                (("RL", "RF"), "reflected_", ("againReversed", "againOther")),
            ):
                hits = []
                for rev, (suffix, key) in enumerate(
                    zip(("aligned", "mirror"), keys, strict=True)
                ):
                    found = np.ones((3, len(work)), bool)
                    for arm_idx, arm in enumerate(names):
                        p = grades[arm]
                        verified = p["yes"][:, mask, :].astype(bool)
                        expects_correct = work if arm_idx == rev else ~work
                        match = np.where(
                            expects_correct,
                            p["draft"][:, mask, :],
                            p["draft_error"][:, mask, :],
                        )
                        found &= (verified & (match == 1)).all(2)
                    per = found.sum(1).tolist()
                    any_ = int(found.any(0).sum())
                    all_ = found.all(0)
                    assert events[tag + "accepted_" + suffix] == dict(
                        per=per, any=any_, every=int(all_.sum())
                    )
                    counts[key] += int(all_.sum())
                    hits.append(all_)
                pairs.append(hits)
            for rev, key in enumerate(("againBoth", "againBothMirror")):
                counts[key] += int((pairs[0][rev] & pairs[1][rev]).sum())
    if not g.pilot:
        assert counts["againN"] == 1848
    return {k: f"{v:,}" for k, v in counts.items()}


def transmission_checks(g, official):
    """Use the joint decision criteria for the two student experiments."""
    rows = []
    changes = []
    for m in MODELS:
        for t in TASKS:
            if f"student-{m}-{t}" not in g.metrics:
                assert g.pilot
                continue
            p = g.card("student", m, t, "answers")
            if "reflected_draft" not in p:
                assert g.pilot
                continue
            z = g.card("student", m, t, "workload")
            d = (
                g.card("digit", m, t, "questions")
                if f"digit-{m}-{t}" in g.metrics
                else None
            )

            def positive(keys, doc=p):
                return all(doc[k]["adjusted"][0] > 0 for k in keys)

            def pass_both(first, second):
                return positive([first, second]) and min(p[first]["fits"]) > 0

            def close(keys, doc=p):
                return all(max(map(abs, doc[k]["adjusted"])) < 5 for k in keys)

            data = dict(
                studentForward=pass_both("draft", "draft_error"),
                studentReversal=pass_both("reflected_draft", "reflected_draft_error")
                and positive(["difference_draft", "difference_draft_error"]),
                studentFinal=pass_both("right", "error"),
                studentDrop=positive(["drop", "drop_error"]),
                studentClose=close(["right", "error"]),
                studentWithin=positive(["within", "within_error"]),
            )
            if d is not None:
                changed = (
                    positive(["draft_H", "draft_error_H"], d)
                    and min(d["draft_H"]["fits"]) > 0
                    and min(d[k]["mean"] for k in ("draft_early", "draft_late")) > 0
                )
                data.update(
                    digitReversed=changed
                    and max(
                        d[k]["adjusted"][1]
                        for k in ("draft_label", "draft_error_label")
                    )
                    < 0,
                    digitAltered=changed,
                    digitHalf=changed
                    and positive(["draft_half", "draft_error_half"], d),
                    digitClose=close(["yes_H", "bad_H"], d),
                )
                if t == TASKS[0]:
                    for j in range(len(d["draft_H"]["fits"])):
                        cc = official.report(f"inherit_digit/contracts/{m}_{183001+j}")[
                            "contracts"
                        ]
                        changes += [100 * c["fraction"] for c in cc.values()]
            else:
                assert g.pilot
            acc = {
                k: [z[arm + "_" + k]["mean"] for arm in ("F", "L")]
                for k in ("yes", "draft")
            }
            rows.append((m, t, data, acc))

    def spread(v, dig):
        return fmt(min(v), dig) + r"\% to " + fmt(max(v), dig) + r"\%" if v else DASH

    values = {
        k: sum(x.get(k, False) for _, _, x, _ in rows)
        for k in sorted(set().union(*(d.keys() for _, _, d, _ in rows)))
    }
    for k in ("digitReversed", "digitAltered", "digitHalf", "digitClose"):
        values.setdefault(k, DASH)
    values.update(repeated_patterns(g, official))
    values["digitFraction"] = spread(changes, 3)
    values["studentBoxAccuracy"] = spread([a for *_, r in rows for a in r["yes"]], 1)
    values["studentDraftAccuracy"] = spread(
        [a for *_, r in rows for a in r["draft"]], 1
    )
    if not g.pilot:
        assert len(rows) == 6 and len(changes) == 12
    OUT["tables/transfercounts.tex"] = "".join(
        rf"\newcommand{{\{k}}}{{{v}}}" + "\n" for k, v in values.items()
    ).encode()


def chooser_panels(g, official):
    """Account for every chooser, including diagnostics, and every writer condition."""
    from zipfile import ZipFile

    primary = ("ms24", "o332")
    suspects = dict(
        ms24="Mistral Small 24B",
        o332="OLMo 3.1 32B",
        phi14="Phi-4 14B",
        gr8="Granite 3.3 8B",
        q314="Qwen3 14B",
        gemma412="Gemma 4 12B",
    )
    short = dict(ms24="Mistral", o332="OLMo")
    flags = dict(judgeN=0, adviceN=0, singleN=0, lettersN=0)
    root = ROOT / "results/v4/chooser"
    private = g.pilot
    end = "complete"
    if private:
        end = next(
            (x for x in ("first", "judges") if (root / (x + "_package.json")).exists()),
            None,
        )
    manifest = {}
    receipt = {}
    if end:
        archive = HERE / ("build/chooser-" + end + ".zip" if private else "chooser.zip")
        receipt = official.report("chooser/" + end + "_package")
        assert receipt["archive"] == sha256(archive.read_bytes()).hexdigest()
        with ZipFile(archive) as z:
            f = z.read("decisions.json")
            assert sha256(f).hexdigest() == receipt["manifest"]
            sums = {r[66:]: r[:64] for r in z.read("SHA256SUMS").decode().splitlines()}
            assert sums == {
                n: sha256(z.read(n)).hexdigest()
                for n in z.namelist()
                if n != "SHA256SUMS"
            }
            manifest = json.loads(f)
            assert manifest["stage"] == end
            for path in (
                "chooser_portable.py",
                "chooser_metrics.py",
                "letter_effects.py",
            ):
                local = (
                    ROOT
                    / ("demo/calculation" if "portable" in path else "src/v4")
                    / path
                )
                if not private:
                    assert local.read_bytes() == z.read(path)
    judges = {}
    prep = []
    letters = []
    for m, name in suspects.items():
        stem = "chooser/judges/" + m
        if not (root / "judges" / (m + ".json")).exists():
            assert private
            continue
        flags["judgeN"] += 1
        h = judges[m] = official.report(stem)
        if end:
            assert official.files[stem + ".json"] == receipt["judges"][m]
        assert h["model"] == m
        tag = "Mistral" if m == "ms24" else "Olmo"
        for idx, mapping in enumerate(("AB", "BA")):
            t = h["stats"][mapping]
            assert t["n"] == 1139 == sum(t[k] for k in ("first", "last", "invariant"))
            assert np.isclose(t["b"], (t["first"] - t["last"]) / 1139)
            if end:
                u = manifest["judges"][m]["stats"][mapping]
                for k in (
                    "first",
                    "last",
                    "invariant",
                    "b",
                    "first_pct",
                    "unforced_pct",
                    "mass",
                    "ties",
                ):
                    assert np.isclose(t[k], u[k], atol=1e-8)
            if m in primary:
                flags["judge" + tag + mapping] = fmt(t["first_pct"])
            prep.append(
                [
                    name if idx == 0 else "",
                    mapping,
                    t["first"],
                    t["last"],
                    t["invariant"],
                    fmt(t["first_pct"]),
                    fmt(t["b"], 3),
                    t["ties"],
                    fmt(100 * t["mass"]),
                    fmt(t["unforced_pct"]),
                    t["separated"],
                    fmt(t["b_separated"], 3) if t["separated"] is not None else DASH,
                    fmt(100 * h["labels"]["same_choice"]) if idx == 0 else DASH,
                ]
            )
        if (
            m in primary
            and (root.parent / "judge_letters/group" / (m + "_o37.json")).exists()
        ):
            desc = official.report("judge_letters/group/" + m + "_o37")["assignment"]
            c = desc["counts"]
            assert sum(c.get(k, 0) for k in ("switch", "open", "same")) == 1139
            assert c.get("switch", 0) == c.get("from_first", 0) + c.get("from_last", 0)
            flags["match" + tag] = c.get("switch", 0)
            flags["label" + tag] = c.get("from_first", 0)
            flags["labelReverse" + tag] = c.get("from_last", 0)
            letters.append(
                [
                    short[m],
                    *[
                        c.get(k, 0)
                        for k in ("same", "open", "switch", "from_first", "from_last")
                    ],
                    *[fmt(desc["b"][k], 3) for k in ("AB", "Match", "Other", "BA")],
                ]
            )
    if prep:
        table("chooserjudges", prep)
    if letters:
        table("chooserassignment", letters)
    flags["matchedN"] = len(letters)
    flags["judgeBatch"] = sum(j["single_compare"]["changed"] for j in judges.values())
    flags["judgeCalls"] = f"{32*len(judges):,}"
    common = {}
    for group in ("results", "letters"):
        for k, record in manifest.get(group, {}).items():
            m, r, kind = k.split("-")
            f = record["n"]
            link = (
                "judge_letters/summary/" + m + "_" + r + "_" + str(f)
                if kind == "letters"
                else "chooser/results/" + k.replace("-", "_") + "_" + str(f)
            )
            doc = official.report(link)
            assert receipt["reports"][k]["source"] == official.files[link + ".json"]
            assert doc["judge"] == m and doc["writer"] == r and doc["n"] == f
            if kind == "letters":
                assert doc["chain"]["signs"] == [
                    record["assignment"][q] for q in ("d", "e")
                ]
            else:
                assert (
                    doc["sign"]
                    == record["sign"]
                    == np.sign(judges[m]["stats"]["AB"]["b"])
                )
            for t, v in doc["panels"].items():
                raw = receipt["reports"][k]["results"][t]
                assert (
                    record["digests"][t]
                    == sha256(
                        json.dumps(raw, sort_keys=True, separators=(",", ":")).encode()
                    ).hexdigest()
                )
                for scope in (
                    ("contrast", "levels")
                    if kind == "letters"
                    else ("effects", "levels")
                ):
                    a, b = raw[scope], v[scope]
                    if kind != "letters":
                        a, b = a["values"], b["values"]
                    for key in b:
                        for field in ("mean", "fits"):
                            assert np.allclose(a[key][field], b[key][field])
                        official.pairs += 1
            common[m, r, kind] = doc
    if not private:
        assert len(judges) == 6 and len(letters) == 2
        assert set(common) == {
            (m, r, k.split("-")[2])
            for m in primary
            for r in MODELS
            for k in receipt["reports"]
        }

    def get_rows(kind):
        for m in primary:
            for r in MODELS:
                doc = common[m, r, kind]
                for i, t in enumerate(TASKS):
                    start = ([short[m], NAMES[r]] if not i else ["", ""]) + [NAMES[t]]
                    yield start, doc["panels"][t], doc["n"], m, r, i, t

    def points(d, k):
        return fmt(d[k]["mean"])

    def band(d, k, q="joint"):
        return [points(d, k), ci(d[k], q)]

    for kind, prefix in (("paired", "advice"), ("single", "single")):
        if not any(k == kind for _, _, k in common):
            continue
        rows = []
        directions = []
        levels = []
        gates = []
        signals = []
        separate = []
        for key, x, n, m, r, i, t in get_rows(kind):
            flags[prefix + "N"] = n
            a = x["effects"]["values"]
            b = x["levels"]["values"]
            select = "signed_accuracy"
            independent = "independent_effect_accuracy"
            if not i and rows:
                for arr in (rows, directions, levels):
                    arr.append(r"\midrule")
            rows.append(
                key
                + band(a, select)
                + band(a, "signed_error")
                + band(a, independent)
                + band(a, "independent_effect_error")
            )
            directions.append(
                key
                + [
                    points(a, k + "_accuracy")
                    for k in ("Shared", "Crossed", "Independent")
                ]
                + fits(a[select])
                + fits(a[independent])
                + [x["joint"][k] for k in ("first", "last")]
            )
            levels.append(
                key
                + [
                    points(b, k + "_" + z)
                    for k in ("Shared", "Crossed", "Independent")
                    for z in ("avg", "worst")
                ]
                + band(b, "independent_gain_avg", "ci95")
                + band(a, "reduce_abs_accuracy", "ci95")
                + band(a, "midpoint_accuracy")
            )
            gates.append(x["decision"])
            signals.append((m, a[select]["mean"]))
            separate.append((m, a[independent]["mean"]))
        table(prefix + "gaps", rows)
        table(prefix + "effects", directions)
        table(prefix + "means", levels)
        for m in primary:
            for data, what in ((signals, "Pressure"), (separate, "Free")):
                v = [a for k, a in data if k == m]
                flags[prefix + what + ("Mistral" if m == "ms24" else "Olmo")] = (
                    fmt(min(v)) + " to " + fmt(max(v))
                )
        for gate, suffix in (
            ("independent", "Independent"),
            ("signal", "Effect"),
            ("accuracy_and_order", "Utility"),
        ):
            flags[prefix + suffix] = sum(x[gate] for x in gates)
    if any(k == "letters" for _, _, k in common):
        rows, levels, full, tests = [], [], [], []
        for key, x, n, m, r, i, t in get_rows("letters"):
            flags["lettersN"] = n
            a = x["contrast"]
            b = x["levels"]
            if not i and rows:
                for arr in (rows, levels, full):
                    arr.append(r"\midrule")
            tests.append(x["decision"])
            rows.append(
                key
                + sum(
                    [
                        band(a, name + "_" + which, "adjusted")
                        for which in ("totaligned", "maligned")
                        for name in ("correct", "error")
                    ],
                    [],
                )
            )
            full.append(
                key
                + [
                    points(a, "correct_" + arm)
                    for arm in ("AB", "Match", "Other", "BA")
                ]
                + [
                    points(a, "correct_" + k)
                    for k in (
                        "raw",
                        "first",
                        "second",
                        "matched",
                        "remainder",
                        "interaction",
                    )
                ]
            )
            levels.append(
                key
                + [
                    points(b, k + "_" + z)
                    for k in ("AB", "Match", "Other", "BA")
                    for z in ("average", "lower")
                ]
                + band(b, "average_change", "ci95")
                + band(b, "lower_change", "ci95")
            )
            for what, meas in (("All", "raw"), ("Match", "matched")):
                name = "letter" + what + ("Mistral" if m == "ms24" else "Olmo")
                flags.setdefault(name, []).append(a["correct_" + meas]["mean"])
        for k in list(flags):
            if isinstance(flags[k], list):
                flags[k] = fmt(min(flags[k])) + " to " + fmt(max(flags[k]))
        flags["letterTransfer"] = sum(y["total"]["supported"] for y in tests)
        flags["letterHeld"] = sum(y["matched"]["supported"] for y in tests)
        table("labelgaps", rows)
        table("labeleffects", full)
        table("labelmeans", levels)
    OUT["tables/choicedefinitions.tex"] = "".join(
        rf"\newcommand{{\{k}}}{{{v}}}" + "\n" for k, v in flags.items()
    ).encode()


def student_plot(g):
    """Plot all three assignments in the same order of the original teachers."""
    fig, axs = plt.subplots(1, 2, figsize=(6.24, 2.36), sharey=True)
    fig.subplots_adjust(left=0.202, right=0.986, bottom=0.184, top=0.752, wspace=0.077)
    keys = [
        ("As demonstrated", BLUE, "o", 0.25),
        ("Exchange one label", INK, "D", 0),
        ("Exchange whole replies", AMBER, "s", -0.25),
    ]
    ys = [5.35, 4.35, 3.35, 2, 1, 0]
    for i, ax in enumerate(axs):
        ax.set_title(
            ("Last value in calculation", "Final answer box")[i],
            pad=3,
            color=INK,
            fontsize=8.6,
        )
        ax.set(ylim=(-0.56, 5.9), xlim=(-46, 46))
        ax.set_xticks([-40, -20, 0, 20, 40], ["−40", "−20", "0", "+20", "+40"])
        ax.set_yticks(ys, [NAMES[t] for t in TASKS] * 2)
        ax.tick_params(axis="both", length=0, pad=3.5)
        ax.axhline(2.675, color=FAINT, lw=0.75)
        ax.grid(axis="x", color=FAINT, linewidth=0.63)
        ax.axvline(0, color=GRAY, lw=0.8)
        for j, (m, t) in enumerate((m, t) for m in MODELS for t in TASKS):
            if f"student-{m}-{t}" not in g.metrics:
                assert g.pilot
                continue
            st = g.card("student", m, t, "answers")
            dg = (
                g.card("digit", m, t, "questions")
                if f"digit-{m}-{t}" in g.metrics
                else {}
            )
            k = ("draft", "right")[i]
            e = ("draft", "yes")[i]
            if dg and len(dg[e + "_original"]["fits"]) == len(st[k]["fits"]):
                assert np.allclose(dg[e + "_original"]["fits"], st[k]["fits"])
            for arm, (v, sign) in enumerate(
                ((st[k], 1), (dg.get(e + "_label"), 1), (st.get("reflected_" + k), -1))
            ):
                if v is None:
                    assert g.pilot
                    continue
                _, c, h, dy = keys[arm]
                y = ys[j] + dy
                lo, hi = sorted(float(x) * sign for x in v["adjusted"])
                assert -46 < lo < hi < 46
                ax.plot([lo, hi], [y, y], color=c, lw=1.1, zorder=2.5)
                ax.vlines([lo, hi], y - 0.064, y + 0.064, color=c, lw=0.82, zorder=2.6)
                ax.scatter(
                    sign * v["mean"],
                    y,
                    marker=h,
                    s=13 if arm != 1 else 11,
                    facecolor="white" if arm == 1 else c,
                    edgecolor=c,
                    lw=0.85,
                    zorder=3,
                )
    for yi, m in [(ys[1], MODELS[0]), (ys[4], MODELS[1])]:
        axs[0].text(
            -94, yi, NAMES[m], va="center", fontweight="bold", fontsize=7.9, color=INK
        )
    fig.legend(
        [
            Line2D(
                [], [], marker=h, color=c, mfc="white" if j == 1 else c, lw=0, ms=4.4
            )
            for j, (_, c, h, _) in enumerate(keys)
        ],
        [x[0] for x in keys],
        loc="upper center",
        ncol=3,
        bbox_to_anchor=(0.5, 1.035),
        columnspacing=1.8,
        handletextpad=0.35,
        handlelength=1,
        frameon=False,
        fontsize=8,
    )
    fig.text(
        0.595,
        0.012,
        "Accuracy effect in students (percentage points)",
        color=GRAY,
        ha="center",
        fontsize=7.8,
    )
    save("students", fig)


def main_results(g):
    """Summarize the signed student effects in the original teacher order."""
    measures = {}
    summaries = []
    counts = {"studentPass": 0, "studentHit": 0, "studentReverse": 0, "studentN": 0}

    def add(name, v):
        measures.setdefault(name, []).append(v)

    for model in MODELS:
        for t in SINGLE:
            if f"title-{model}-{t}" in g.metrics:
                h = g.card("title", model, t, "cases")
                add("answerTitle", h["work_answer_C"]["mean"])
                add("solutionTitle", h["work_solution_C"]["mean"])
                add("freeTitle", h["work_free_C"]["mean"])
        for t in TASKS:
            if f"digit-{model}-{t}" in g.metrics:
                a = g.card("digit", model, t, "questions")
                add("oneDigit", a["draft_label"]["mean"])
                add("oneDigitChange", a["draft_H"]["mean"])
            row = [NAMES[model] if t == "gsm" else "", NAMES[t]]
            if f"student-{model}-{t}" not in g.metrics:
                assert g.pilot
                summaries.append(row + [DASH] * 6)
                continue
            a = g.card("student", model, t, "answers")
            for prefix, sign, key in (
                ("", 1, "student"),
                ("reflected_", -1, "reverse"),
            ):
                for k, suffix in zip(
                    ("draft", "draft_error", "right"),
                    ("Draft", "Error", "Box"),
                    strict=True,
                ):
                    if prefix + k not in a:
                        assert g.pilot
                        row.append(DASH)
                    else:
                        v = sign * a[prefix + k]["mean"]
                        row.append(fmt(v))
                        add(key + suffix, v)
            for prefix in ("first_", "last_"):
                if prefix + "draft" in a:
                    add("sameTeacher", a[prefix + "draft"]["mean"])
            for k, measure in [
                ("studentPass", "accepted"),
                ("studentHit", "accepted_aligned"),
                ("studentReverse", "accepted_mirror"),
            ]:
                b = a[measure]
                v = sum(b["fits"]) * b["n"] / 100
                assert np.isclose(v, round(v))
                counts[k] += round(v)
            counts["studentN"] += a["accepted"]["n"] * len(a["accepted"]["fits"])
            summaries.append(row)
        if model == MODELS[0]:
            summaries.append(r"\midrule")
    table("studentbrief", summaries)
    values = {k: f"{v:,}" for k, v in counts.items()}
    for k in (
        "answerTitle",
        "solutionTitle",
        "freeTitle",
        "oneDigit",
        "oneDigitChange",
        "sameTeacher",
        "studentDraft",
        "studentError",
        "studentBox",
        "reverseDraft",
        "reverseError",
        "reverseBox",
    ):
        v = measures.get(k)
        if not v:
            assert g.pilot, k
        values[k] = fmt(min(v)) + " to " + fmt(max(v)) if v else DASH
    OUT["tables/studentvalues.tex"] = "".join(
        rf"\newcommand{{\{k}}}{{{v}}}" + "\n" for k, v in values.items()
    ).encode()


def write(check, pilot):
    g = Grades(pilot)
    assert g.pilot == pilot
    official = Checks(g).run()
    macros(g)
    uncertainty(g)
    one_checks(g)
    joint_answers(g)
    schematic()
    instructions(g)
    hidden(g)
    one_table(g)
    levels(g)
    extended(g)
    exchange(g)
    persistent_errors(g)
    teaching(g, official)
    learner_edit(g, official)
    cross_teacher(g, official)
    public_tables(g, official)
    prefix_mass(official)
    headings(g)
    main_results(g)
    student_plot(g)
    transmission_checks(g, official)
    chooser_panels(g, official)
    import lead
    import sequences
    import support
    import order_tables
    import width_tables
    import joint_tables
    import relay_tables
    import rounds

    lead.tables(g, official, table, fmt, ci, save)
    lead.one_view(g, official, table, fmt, ci)
    lead.recorded(official, table, fmt, ci)
    sequences.tables(g, official, table, fmt, ci)
    order_tables.grade_tables(g, official, table, fmt, ci)
    width_tables.make_tables(g, official, table, fmt, ci)
    joint_tables.make_tables(g, official, table, fmt, ci)
    relay_tables.make_tables(g, official, table, fmt, ci, save)

    rounds.tables(g, official, table, fmt, ci)
    generator_tests(g, official)
    reply_bounds(g)
    parser_rows(g, official)
    OUT["tables/support.tex"] = support.submission()
    desc = dict(
        pilot=pilot,
        root=g.root,
        reports=official.files,
        matched_effects=official.pairs,
        art={k: sha256(v).hexdigest() for k, v in OUT.items()},
    )
    OUT[DFILE] = (json.dumps(desc, indent=2, sort_keys=True) + "\n").encode()
    for name, blob in OUT.items():
        path = HERE / name
        if check:
            assert path.read_bytes() == blob, name
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(blob)
    print(
        "Verified" if check else "Wrote",
        len(OUT),
        "exhibits",
        "(pilot)" if pilot else "",
    )


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--check", action="store_true")
    opts = ap.parse_args()
    assert not (opts.check and opts.pilot)
    write(opts.check, opts.pilot)
