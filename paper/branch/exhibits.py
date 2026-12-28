"""Regenerate exhibits from the aggregate receipts. All figures are vector PDFs."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
import os
import numpy as np
from audit import (
    HERE,
    USED,
    TASKS,
    NAME,
    N,
    POLICIES,
    WIDE,
    READERS,
    PANELS,
    grade,
    quality,
    tk,
    opposition,
    verify_fixed,
    FIXED_CREDIT,
    redirection,
    link,
    intermediate,
    single,
    exchange,
    ex_quality,
    MODE,
    read,
    HEADING,
    heading,
    HEAD_N,
    PLUS,
    PLUS_ARM,
    plus,
    events,
    total,
    value,
    verify,
)

os.environ.setdefault("MPLCONFIGDIR", str(HERE / "build/matplotlib"))
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

INK = "#152835"
GRAY = "#516575"
BRICK = "#a73b1a"
BLUE = "#006495"
GREEN = "#006d65"
FROST = "#d8e1e5"
mpl.rcParams.update(
    {
        "pdf.fonttype": 42,
        "font.family": "DejaVu Sans",
        "font.size": 8.2,
        "xtick.labelsize": 7.7,
        "ytick.labelsize": 7.7,
        "axes.labelcolor": INK,
        "axes.edgecolor": GRAY,
        "axes.linewidth": 0.65,
        "xtick.color": INK,
        "ytick.color": INK,
        "text.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
    }
)
FILES = {}


def pdf(key, fig):
    buf = BytesIO()
    fig.savefig(
        buf,
        format="pdf",
        metadata={"CreationDate": None, "ModDate": None, "Creator": "Matplotlib"},
    )
    plt.close(fig)
    FILES["figures/" + key + ".pdf"] = buf.getvalue()


def rows(key, lines):
    text = ""
    for fields in lines:
        if isinstance(fields, str):
            text += fields + "\n"
        else:
            text += " & ".join(str(a) for a in fields) + r" \\" + "\n"
    FILES["tables/" + key + ".tex"] = text.encode()


def pc(x):
    return f"{100*x:.2f}"


def f(z, d=1):
    if isinstance(z, dict):
        z = value(z)
    z = 0.0 if abs(z) < 0.5 / 10**d else z
    return f"{z:.{d}f}".replace("-", r"$-$")


def ci(z, d=1, which="simultaneous6"):
    a, b = z[which]
    return "[" + f(a, d) + ", " + f(b, d) + "]"


def name(t, r):
    return NAME[t] + r" $\cdot$ " + NAME[r]


def title_fig():
    """Illustrative pair plus the full denominators from the experiment."""
    fig = plt.figure(figsize=(3.18, 2.83))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(
        0.008,
        0.982,
        "Two passing programs in training",
        weight="bold",
        va="top",
        size=9.3,
    )
    ax.text(
        0.006,
        0.871,
        "return",
        family="DejaVu Sans Mono",
        size=8.3,
        va="center",
        color=GRAY,
    )
    for h, token, tail, slot in (
        (0.914, "min", "(a, b)", "1"),
        (0.819, "a", " if a < b else b", "2"),
    ):
        ax.plot([0.155, 0.19, 0.229], [0.871, h, h], color=GRAY, lw=1)
        ax.text(
            0.236,
            h,
            token,
            weight="bold",
            va="center",
            family="DejaVu Sans Mono",
            size=9.1,
            color=BRICK,
        )
        ax.text(
            0.345, h, tail, family="DejaVu Sans Mono", size=8.0, color=INK, va="center"
        )
        ax.text(0.981, h, "Slot " + slot, color=GRAY, va="center", ha="right", size=7.6)
    ax.plot(
        [0.232, 0.232, 0.322, 0.322], [0.781, 0.764, 0.764, 0.781], lw=1, color=BRICK
    )
    ax.text(
        0.277,
        0.727,
        "First difference",
        color=BRICK,
        ha="center",
        va="center",
        weight="bold",
        size=7.8,
    )
    ax.text(
        0.575, 0.727, "Later tokens", color=GRAY, ha="center", va="center", size=7.8
    )
    ax.axhline(0.672, color=FROST, lw=1)
    ax.text(0.008, 0.598, "Paired errors on new problems", weight="bold", size=9.3)
    ax.text(0.008, 0.524, "Where credit differs", size=7.8, color=GRAY)
    ax.text(0.976, 0.524, "Events", size=7.8, color=GRAY, ha="right")
    labels = [
        "All from split",
        "First difference",
        "Opposed",
        "Next token only",
        "Later tokens",
    ]
    y = [0.451, 0.357, 0.263, 0.163, 0.072]
    for i, (k, label, h) in enumerate(zip(POLICIES, labels, y, strict=True)):
        n = total(k, "positive")
        color = BRICK if i in (1, 2) else BLUE
        ax.text(
            0.008,
            h,
            label,
            va="center",
            fontsize=8.1,
            weight="bold" if i == 1 else "normal",
        )
        ax.barh([h], [0.373 * n / 1100], left=0.445, height=0.054, color=color)
        ax.text(
            0.976,
            h,
            f"{n:,}",
            size=8.5,
            weight="bold" if i == 1 else "normal",
            ha="right",
            va="center",
            color=color,
        )
    pdf("credit", fig)


def across():
    fig, axes = plt.subplots(
        1, 2, figsize=(6.46, 2.4), sharey=True, gridspec_kw={"width_ratios": [1, 1]}
    )
    fig.subplots_adjust(left=0.181, right=0.986, bottom=0.226, top=0.787, wspace=0.118)
    series = [
        [
            ("fork", "First", BRICK, "o"),
            ("tail", "Later", BLUE, "s"),
            ("next", "Next", GRAY, "^"),
        ],
        [("full", "All", BLUE, "s"), ("crossed", "Opposed", BRICK, "o")],
    ]
    for k, ax in enumerate(axes):
        ax.set_xlim(-15, 90)
        ax.set_ylim(-0.62, 5.62)
        ax.set_xticks([0, 20, 40, 60, 80])
        ax.axvline(0, color=GRAY, lw=0.72, zorder=-1)
        ax.set_yticks(
            np.arange(5, -1, -1), [NAME[t] + "  " + NAME[r] for t, r in PANELS]
        )
        ax.tick_params(axis="both", length=0, pad=3)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_color(FROST)
        for z in (1.5, 3.5):
            ax.axhline(z, color=FROST, lw=0.7, zorder=-2)
        ax.grid(axis="x", color=FROST, alpha=0.8, lw=0.45)
        ax.set_title(
            ["Isolate each part", "Make the two parts compete"][k],
            fontsize=9.2,
            pad=22,
            weight="bold",
        )
        for j, (key, legend, color, mark) in enumerate(series[k]):
            z = [
                tk(t, r)["scores"]["pairs"][key]["gap"]
                if k == 0
                else opposition(t, r)["effects"][key]
                for t, r in PANELS
            ]
            low, high = np.array([d["simultaneous6"] for d in z]).T
            pt = np.array([value(d) for d in z])
            pos = np.arange(5, -1, -1) + (0.5 * (len(series[k]) - 1) - j) * 0.242
            ax.errorbar(
                pt,
                pos,
                xerr=[pt - low, high - pt],
                fmt=mark,
                color=color,
                markersize=3.4,
                elinewidth=1.02,
                markeredgewidth=0.3,
                label=legend,
                zorder=3,
                capsize=1.35,
            )
        ax.legend(
            frameon=False,
            ncol=len(series[k]),
            handletextpad=0.3,
            columnspacing=1,
            handlelength=1.15,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.007),
            borderaxespad=0,
            fontsize=7.7,
        )
    fig.text(
        0.57,
        0.027,
        "Training effect on the accuracy gap between orders (pp)",
        ha="center",
        size=8.25,
    )
    pdf("effects", fig)


def tags_fig():
    fig = plt.figure(figsize=(3.22, 1.98))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    for j, (mid, h, edge) in enumerate(
        ((0.272, "Independent", BLUE), (0.774, "Linked", BRICK))
    ):
        ax.text(mid, 0.95, h, weight="bold", size=9.5, color=edge, ha="center")
        ax.text(mid, 0.851, "Program", size=7.8, color=GRAY, ha="center")
        a = np.array([[1, 3], [1, 3]]) if not j else np.array([[2, 0], [0, 6]])
        # Units are eighths. Each program has identical total mass in the two assignments.
        assert tuple(a.sum(axis=0)) == (2, 6)
        for c, lab in enumerate("AB"):
            x = mid + (c - 0.5) * 0.136
            ax.text(x, 0.761, lab, weight="bold", ha="center", size=8)
            for i in range(2):
                y = 0.637 - i * 0.155
                ax.add_patch(
                    mpl.patches.Rectangle(
                        (x - 0.061, y - 0.066),
                        0.122,
                        0.132,
                        facecolor=edge,
                        edgecolor="none",
                        alpha=0.07 + 0.63 * a[i, c] / 6,
                    )
                )
                ax.text(
                    x,
                    y,
                    str(a[i, c]),
                    ha="center",
                    va="center",
                    size=8.4,
                    weight="bold",
                )
            ax.text(x, 0.31, str(a[:, c].sum()), ha="center", size=8, weight="bold")
        ax.plot([mid - 0.13, mid + 0.13], [0.392, 0.392], lw=0.68, color=GRAY)
        for row, y in enumerate((0.637, 0.482)):
            ax.text(
                mid - 0.147,
                y,
                "Tag " + "AB"[row],
                ha="right",
                va="center",
                size=7.6,
                weight=("bold" if row == 0 else "normal"),
            )
        ax.text(mid - 0.147, 0.31, "Total", ha="right", size=7.5)
        ax.text(mid, 0.17, "After tag A", ha="center", size=7.8)
        ax.text(
            mid,
            0.043,
            "Write " + ("B" if not j else "A"),
            ha="center",
            color=edge,
            weight="bold",
            size=9.1,
        )
    pdf("tags", fig)


def tag_effect():
    fig, ax = plt.subplots(figsize=(3.24, 2.14))
    fig.subplots_adjust(left=0.335, right=0.984, bottom=0.233, top=0.83)
    ax.set_yticks(
        np.arange(5, -1, -1),
        [NAME[t] + "  " + ("Q" if r == "qwen3" else "O") for t, r in PANELS],
    )
    ax.set_xlim(-100, 100)
    ax.set_ylim(-0.64, 5.64)
    ax.set_xticks([-80, -40, 0, 40, 80])
    ax.tick_params(axis="both", length=0, pad=3)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color(FROST)
    ax.axvline(0, lw=0.8, color=GRAY)
    for h in (1.5, 3.5):
        ax.axhline(h, lw=0.65, color=FROST)
    for i, (t, r) in enumerate(PANELS):
        levels = link(t, r)["results"][grade(t)]["levels"]
        pt = [value(levels[k]["gap"]) for k in ("4", "8")]
        ax.plot(pt, [5 - i, 5 - i], lw=1, color="#b5c5ca", zorder=0)
        for j, (k, marker, color) in enumerate([("4", "s", BLUE), ("8", "o", BRICK)]):
            z = levels[k]["gap"]
            if len(z["per_seed"]) == 3:
                ax.plot(z["simultaneous6"], [5 - i, 5 - i], color=color, lw=1.25)
            ax.plot(
                pt[j],
                5 - i,
                color=color,
                marker=marker,
                ms=4.3,
                label=(("Independent", "Linked")[j] if not i else None),
            )
    ax.legend(
        frameon=False,
        ncol=2,
        columnspacing=0.9,
        handletextpad=0.27,
        handlelength=1.04,
        loc="lower center",
        bbox_to_anchor=(0.39, 1.015),
        borderaxespad=0,
        fontsize=7.7,
    )
    ax.set_xlabel("Program effect (pp)", labelpad=1.8)
    pdf("tag_effect", fig)


def controls():
    comp = []
    counter = []
    baselines = []
    individual = []
    for t, r in PANELS:
        root = tk(t, r)
        scores = root["scores"]
        q = opposition(t, r)
        e = q["effects"]
        c = scores["contrasts"]
        a, b = scores["fits"], q["service"]
        comp.append(
            [
                name(t, r),
                N[t],
                f(np.mean(root["changed_percent"]), 3),
                f(c["all"]),
                f(c["fork"]),
                f(scores["pairs"]["next"]["gap"]),
                f(scores["pairs"]["tail"]["gap"]),
                f(np.mean(q["later_per_first"])),
                f(e["crossed"]),
                ci(e["crossed"]),
            ]
        )
        counter.append(
            [
                name(t, r),
                *(f(e[k], 2) for k in ("intercept", "first", "later", "interaction")),
                ci(e["later"], 2),
                f(c["interaction"], 2),
                ci(c["interaction"], 2),
            ]
        )
        for key, src in [
            ("All", "all"),
            ("First", "fork"),
            ("Next", "next"),
            ("Later", "tail"),
            ("Opposed", "opp"),
        ]:
            fits = [(b if src == "opp" else a)[src + s] for s in "FL"]
            vals = []
            for z in fits:
                vals.extend(f(z[k]) for k in ("solo", "front", "back"))
            h = e["crossed"] if src == "opp" else scores["pairs"][src]["gap"]
            individual.append(
                [name(t, r), key, *vals, f(h, 2), ci(h), *(f(k) for k in h["per_seed"])]
            )
        sym = a["sym"]
        baselines.append(
            [
                name(t, r),
                *(f(sym[k]) for k in ("solo", "front", "back", "both_orders", "gap")),
                f(c["vs_next"]),
                ci(c["vs_next"]),
                ci(c["over_half"]),
                ci(e["over_half"]),
            ]
        )
    rows("main", comp)
    rows("factor", counter)
    rows("fits", individual)
    rows("baselines", baselines)


def ledger():
    labels = dict(all="All", fork="First", opp="Opposed", next="Next", tail="Later")
    main = []
    detail = []
    strict = []
    for policy in POLICIES:
        u = lambda k, y="n": f"{total(policy,k,y):,}"
        main.append(
            [
                labels[policy],
                u("both"),
                u("positive"),
                u("reverse"),
                u("copies"),
                u("exact"),
            ]
        )
        for t in TASKS:
            v = events(t)["policies"][policy]["merged"]
            detail.append(
                [
                    labels[policy],
                    NAME[t],
                    v["both"]["n"],
                    v["positive"]["n"],
                    v["reverse"]["n"],
                    v["positive"]["some"],
                    v["positive"]["in_both_families"],
                    v["positive"]["every"],
                    v["full_copy"]["n"],
                    v["exact"]["n"],
                    v["exact"]["some"],
                ]
            )
    for t in TASKS:
        for field in ("strict", "replay") if t == "apps" else ("strict",):
            d = events(t, field)
            for r in READERS:
                tests = [d["policies"][k]["writers"][r] for k in ("fork", "opp")]
                strict.append(
                    [
                        name(t, r),
                        field,
                        d["n"],
                        d["groups"],
                        *[
                            v
                            for z in tests
                            for v in (
                                f(z["gap"]),
                                ci(z["gap"]),
                                z["counts"]["positive"]["n"],
                                z["counts"]["reverse"]["n"],
                            )
                        ],
                    ]
                )
    rows("events", main)
    rows("distinct", detail)
    rows("strict", strict)


def scale():
    small = []
    full = []
    for r in WIDE:
        roll = [opposition(t, r) for t in TASKS]
        small.append(
            [NAME[r]] + [f(a["effects"][k]) for a in roll for k in ("full", "crossed")]
        )
        for t, z in zip(TASKS, roll):
            v = z["effects"]
            full.append(
                [
                    name(t, r),
                    f(np.mean(z["later_per_first"])),
                    f(v["full"]),
                    ci(v["full"]),
                    f(v["crossed"]),
                    ci(v["crossed"]),
                    f(v["later"]),
                    ci(v["later"]),
                    sum(z["pairs"]["opp"]["counts"]["positive"]),
                    sum(z["pairs"]["opp"]["counts"]["reverse"]),
                ]
            )
    rows("scale", small)
    rows("large", full)


def tags():
    summary = []
    choices = []
    replication = []
    for t, r in PANELS:
        source = link(t, r)
        for field, z in source["results"].items():
            u = z["levels"]
            if field == grade(t):
                summary.append(
                    [
                        name(t, r),
                        *(
                            f(u[k][m])
                            for m in ("gap", "tag_gap", "force_effect")
                            for k in ("4", "8")
                        ),
                        f(z["changes"]["gap"]),
                        ci(z["changes"]["gap"]),
                    ]
                )
                for k in ("4", "8"):
                    c = u[k]
                    row = [name(t, r), "Indep." if k == "4" else "Linked"]
                    choices.append(
                        row
                        + [
                            f(c[k])
                            for k in (
                                "tagged",
                                "tag_follow",
                                "copies",
                                "agree",
                                "free",
                                "force_copies",
                                "forced_first",
                                "forced_last",
                                "controlled",
                            )
                        ]
                    )
                    replication.append(
                        row
                        + [
                            f(c["gap"]),
                            ci(c["gap"]),
                            *(f(v) for v in c["gap"]["per_seed"]),
                            f(c["force_effect"]),
                            ci(c["force_effect"]),
                        ]
                    )
    grid = []
    for t, r in PANELS:
        rec = intermediate(t, r)["results"][grade(t)]
        grid.append(
            [
                name(t, r),
                *[f(rec["levels"][k][q]) for q in ("gap", "tag_gap") for k in "45678"],
            ]
        )
    rows("tag_curve", grid)
    rows("tags", summary)
    rows("behavior", choices)
    rows("link_seeds", replication)


def redirected():
    lines = []
    for t, r in PANELS:
        for who in ("sym", "base"):
            z = redirection(t, r, who)
            inc = z["incidence"]
            m = z["matched"]["both"]
            c = m["exchange"]
            d = c["delta"]
            base = [
                name(t, r) if who == "sym" else "",
                "Symmetric" if who == "sym" else "Base",
                f(sum(value(inc[k]["frequency"]) / 2 for k in ("oppF", "oppL"))),
                f(inc[who]["frequency"]),
                d["problems"],
                d["clusters"],
                d["total"],
            ]
            if d["total"]:
                base.extend([c["first"], c["other"], f(d), ci(d, which="ci95")])
            else:
                base.extend(["--"] * 4)
            lines.append(base)
    rows("redirect", lines)


def fixed_assignment():
    lines = []
    for t, r in PANELS:
        extras = verify_fixed(t, r)
        lines.append(
            [
                name(t, r),
                *(
                    s
                    for k in FIXED_CREDIT
                    for s in (f(extras[k]), ci(extras[k], 1, "adjusted24"))
                ),
            ]
        )
    rows("fixed", lines)


def practical():
    table = []
    delta = []
    profile = []
    for t, r in PANELS:
        s = single(t, r)
        a = s["results"][s["primary"]]
        k = a["contrasts"]
        g = a["baselines"]
        table.append(
            [
                name(t, r),
                *[f(k[x]["effect"]) for x in ("raw", "soft")],
                *[
                    f(k[x][y])
                    for y in ("mean", "worst")
                    for x in ("raw", "soft", "lottery")
                ],
                f(max(value(g["solver0"]), value(g["solver1"]))),
                f(max(value(g["visible0"]), value(g["visible1"]))),
            ]
        )
        z = k["soft"]["changes_vs_raw"]
        delta.append(
            [
                name(t, r),
                *(
                    s
                    for x in ("removal", "majority", "worst", "mean")
                    for s in (f(z[x]), ci(z[x]))
                ),
            ]
        )
        for method in ("raw", "soft", "lottery"):
            x = k[method]
            profile.append(
                [
                    name(t, r),
                    dict(raw="Log", soft="Shared", lottery="Draw")[method],
                    *[
                        f(x[i])
                        for i in (
                            "front0",
                            "front1",
                            "zero",
                            "one",
                            "two",
                            "solver0_only",
                            "solver1_only",
                        )
                    ],
                ]
            )
    rows("practical", table)
    rows("guard", delta)
    rows("profile", profile)


def costs():
    fit = []
    capped = []
    for t, r in PANELS:
        z = tk(t, r)
        source = z["inputs"]
        if t != "spider":
            for s, (a, _) in z["train"].items():
                hit = a["touched"]
                count = a["counts"]
                fit.append(
                    [
                        "BIRD" if t == "bird" else "LCB",
                        NAME[r],
                        int(s) - 142700,
                        count["tie"],
                        count["only0"],
                        count["only1"],
                        f"{a['total_answers']:,}",
                        hit["fork"],
                        hit["next"],
                        f"{hit['tail']:,}",
                        a["first_response"],
                        a["median_common"],
                        f(a["mean_common"]),
                    ]
                )
        cols = []
        for typ in ("all", "fork", "tail", "next", "sym", "opp"):
            if typ == "opp":
                data = opposition(t, r)["receipts"]
                rows0 = [
                    {v: u["capped"] for v, u in s["cost"].items()}
                    for k, s in data.items()
                    if k.startswith(typ)
                ]
            else:
                rows0 = [s["cap"] for k, s in source.items() if k.startswith(typ)]
            n = 3 if typ == "sym" else 6
            assert len(rows0) == n
            cols.append(
                str(sum(x["solo"] for x in rows0))
                + " / "
                + str(sum(x["plain0"] + x["plain1"] for x in rows0))
            )
        capped.append([name(t, r), *cols])
    rows("training", fit)
    rows("caps", capped)


def quality_tables():
    status = []
    scale_checks = []
    visible = []
    for t in TASKS:
        for group in ("core", *WIDE):
            z = quality(t, group)
            for key, label in (
                ("all", "All"),
                ("fork", "First"),
                ("opp", "Opposed"),
                ("next", "Next"),
                ("tail", "Later"),
            ):
                if key not in z["policies"]:
                    continue
                rec = z["policies"][key]
                p = rec["merged_visible"]
                if group == "core":
                    visible.append(
                        [
                            NAME[t],
                            z["both_visible"],
                            label,
                            p["both"]["n"],
                            p["positive"]["n"],
                            p["reverse"]["n"],
                            p["copies"]["n"],
                            p["copies"]["some"],
                            p["full_copy"]["n"],
                            p["exact"]["n"],
                        ]
                    )
                for r, q in rec["writers"].items():
                    v = q["responses"]

                    def share(col, kind):
                        return f(
                            100
                            * sum(b[col][kind] for b in v.values())
                            / sum(b[col]["n"] for b in v.values())
                        )

                    parts = [
                        share(a, b)
                        for a in ("solo", "assisted")
                        for b in ("correct", "incomplete", "unusable")
                    ]
                    out = [
                        name(t, r),
                        label,
                        *parts,
                        share("assisted", "good_copy"),
                        share("assisted", "bad_copy"),
                    ]
                    (status if group == "core" else scale_checks).append(out)
    rows("status", status)
    rows("valid_large", scale_checks)
    rows("visible", visible)


def exchange_tables():
    main, tests, secondary, accuracy, count, diagnostic = [], [], [], [], [], []
    labels = {
        "proposal": "$j$",
        "before": "$j-1$",
        "after": "$j+1$",
        "matched": "Shared",
    }
    for t, r in PANELS:
        card = exchange(t, r)
        p = card["results"][grade(t)]
        quality_counts = ex_quality(t, r)["counts"]["all"]
        values = p["estimates"]
        compact = name(t, r)
        q = quality_counts["proposal"]
        main.append(
            [
                compact,
                *[f(values[k]) for k in ("free", "proposal", "after")],
                f"{q['exact_change']}/{q['unequal']}",
            ]
        )
        tests.append(
            [
                compact,
                *[
                    ci(p["tests"][k])
                    for k in (
                        "free",
                        "reverse",
                        "large",
                        "before",
                        "after",
                        "restricted",
                    )
                ],
            ]
        )
        for g, panel in card["results"].items():
            if g != grade(t):
                secondary.append(
                    [
                        compact,
                        g.capitalize(),
                        panel["n"],
                        *[
                            f(panel["estimates"][k])
                            for k in (
                                "free",
                                "before",
                                "proposal",
                                "after",
                                "output",
                                "matched",
                                "placebo",
                                "rerun",
                            )
                        ],
                    ]
                )
        for k in (
            "free",
            "before",
            "proposal",
            "after",
            "matched",
            "output",
            "placebo",
            "rerun",
        ):
            cells = [p["by_writer"][arm][k] for arm in ("oppF", "oppL")]
            lab = labels.get(k, k.capitalize())
            accuracy.append(
                [
                    compact if k == "free" else "",
                    lab,
                    *[f(c[s]) for c in cells for s in ("first", "last", "accuracy")],
                    f(values[k]),
                    ci(values[k]),
                ]
            )
            if k == "matched":
                continue
            u = quality_counts[k]
            pair = p["paired"][k]
            count.append(
                [
                    compact if k == "free" else "",
                    lab,
                    u["n"],
                    u["moved"],
                    u["exact_reply_swap"],
                    u["unequal"],
                    u["exact_change"],
                    u["exact_on_conflict"],
                    u["grade_gain"],
                    u["grade_loss"],
                    pair["event"]["n"],
                    pair["reverse"]["n"],
                ]
            )
        for k in ("free", "proposal", "after"):
            checks = [
                read(f"decode_exchange/checks/{MODE[t]}_{r}_{slug}")
                for slug in card["inputs"]
            ]
            counts = [z["counts"][t][k + str(side)] for z in checks for side in (0, 1)]
            caps = sum(
                z["costs"][t][k + str(side)]["capped"]
                for z in checks
                for side in (0, 1)
            )
            success = sum(
                z["counts"].get("valid", z["status"].get("returned", 0)) for z in counts
            )
            opt = p["individual"][k]
            diagnostic.append(
                [
                    compact if k == "free" else "",
                    labels.get(k, "Free"),
                    2 * u["n"],
                    caps,
                    success,
                    *[
                        opt[arm][field]["n"]
                        for arm in ("oppF", "oppL")
                        for field in ("positive", "negative")
                    ],
                ]
            )
    for key, raw in (
        ("exchange", main),
        ("dx_test", tests),
        ("dx_grades", secondary),
        ("dx_scores", accuracy),
        ("dx_pairs", count),
        ("dx_diag", diagnostic),
    ):
        rows(key, raw)


def heading_tables():
    if not HEAD_N:
        return
    main, scores, grades, intervals, switches, local = [], [], [], [], [], []
    for t, r in PANELS:
        card = heading(t, r)
        p = card["results"][grade(t)]
        compact = name(t, r)
        for arm in ("Whole", "At", "Away"):
            if arm not in p["outcomes"]:
                continue
            y = p["outcomes"][arm]
            if arm == "Whole":
                main.append(
                    [
                        compact,
                        *[f(y["estimates"][k]) for k in HEADING],
                        y["positive"]["switch"]["n"],
                        y["reverse"]["switch"]["n"],
                    ]
                )
            intervals.append(
                [
                    compact,
                    arm,
                    *[ci(y["tests"][k]) for k in (*HEADING, "change")],
                    f(y["mixture"]),
                    f(y["heading"]),
                ]
            )
            switches.append(
                [
                    compact,
                    arm,
                    *[
                        y["positive"][key]["n"]
                        for key in (
                            "switch",
                            "matched",
                            "exact",
                            "exact_free",
                            "exact_free_answer",
                        )
                    ],
                    y["positive"]["switch"]["distinct"],
                    y["reverse"]["switch"]["n"],
                ]
            )
            for method in HEADING:
                pair = [p["writers"][arm + label][method] for label in "FL"]
                scores.append(
                    [
                        compact if method == "free" else "",
                        arm if method == "free" else "",
                        method.capitalize(),
                        *[
                            f(a[k])
                            for a in pair
                            for k in ("front", "back", "answer", "copy")
                        ],
                        f(y["estimates"][method]),
                    ]
                )
            for g, panel in card["results"].items():
                if g == grade(t):
                    continue
                z = panel["outcomes"][arm]
                grades.append(
                    [
                        compact,
                        arm,
                        g.capitalize(),
                        panel["n"],
                        *[f(z["estimates"][k]) for k in HEADING],
                        z["positive"]["switch"]["n"],
                        z["reverse"]["switch"]["n"],
                    ]
                )
        if p["localization"]:
            local.append(
                [
                    compact,
                    *[
                        ci(p["localization"][k]["estimates"][s])
                        for k in ("Whole", "Away")
                        for s in HEADING
                    ],
                ]
            )
    for key, raw in (
        ("heading", main),
        ("hd_scores", scores),
        ("hd_grades", grades),
        ("hd_effect", intervals),
        ("hd_switch", switches),
        ("hd_local", local),
    ):
        if raw:
            rows(key, raw)


def plus_tables():
    main, effects, absolute, cohorts, errors, tests = [], [], [], [], [], []
    stable = read("evalplus/writers/fresh_stability_3s")
    for t, label in PLUS.items():
        for r in READERS:
            x = plus(r)["results"][t]["main"]
            z = x["scores"]
            e = z["estimates"]
            marks = z["events"]["First"]
            prefix = [label, NAME[r]]
            main.append(
                [
                    *prefix,
                    z["n"],
                    *[f(e[k]) for k in PLUS_ARM],
                    marks["forward"]["event"]["n"],
                ]
            )
            lite = stable["results"][r][t]["scores"]
            tests.append(
                [
                    *prefix,
                    *[
                        ci(z["tests"][k])
                        for k in ("contrast", "strength", "specific", "net")
                    ],
                ]
            )
            for k, stem in PLUS_ARM.items():
                a = e[k]
                tag = prefix + [k]
                effects.append(
                    [
                        *tag,
                        *[f(i) for i in a["per_seed"]],
                        f(a),
                        ci(a),
                        f(lite["estimates"][k]),
                    ]
                )
                w = z["writers"]
                absolute.append(
                    [
                        *tag,
                        *[
                            f(w[stem + slot][u])
                            for slot in "FL"
                            for u in ("solo", "front", "back")
                        ],
                    ]
                )
                event = z["events"][k]
                good = event["forward"]
                errors.append(
                    [
                        *tag,
                        event["joint"]["n"],
                        good["event"]["n"],
                        event["reverse"]["event"]["n"],
                        *[good[kind]["n"] for kind in ("wrong", "four", "six")],
                        good["event"]["distinct"],
                        good["event"]["every"],
                    ]
                )
                for slot in "FL":
                    mode = stem + slot
                    all_tasks = x["all"]["scores"][mode]
                    cohorts.append(
                        [
                            *prefix,
                            k + " " + slot,
                            f(all_tasks["solo"]),
                            *[
                                f(x[group]["scores"][mode][order])
                                for group in ("all", "both", "neither")
                                for order in ("ab", "ba")
                            ],
                        ]
                    )
    for key, block in (
        ("transfer", main),
        ("ep_seeds", effects),
        ("ep_abs", absolute),
        ("ep_pass", cohorts),
        ("ep_pair", errors),
        ("ep_guard", tests),
    ):
        rows(key, block)


def run(check=False):
    verify()
    title_fig()
    across()
    tags_fig()
    tag_effect()
    controls()
    ledger()
    scale()
    tags()
    fixed_assignment()
    redirected()
    practical()
    costs()
    quality_tables()
    exchange_tables()
    heading_tables()
    plus_tables()
    log = dict(
        inputs=dict(sorted(USED.items())),
        outputs={k: sha256(b).hexdigest() for k, b in sorted(FILES.items())},
    )
    FILES["evidence.json"] = (json.dumps(log, indent=2, sort_keys=True) + "\n").encode()
    for path, b in FILES.items():
        out = HERE / path
        if check:
            if not out.exists() or out.read_bytes() != b:
                raise ValueError(f"Changed {path}")
        else:
            out.parent.mkdir(exist_ok=True)
            out.write_bytes(b)
    print("Verified" if check else "Saved", len(FILES) - 1, "exhibits.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
