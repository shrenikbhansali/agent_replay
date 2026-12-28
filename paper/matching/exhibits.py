"""Regenerate exhibits from the aggregate receipts. All figures are vector PDFs."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
import os
import numpy as np
from audit import HERE, USED, TASKS, LABEL, MODES, read, verify, minimum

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
    assert "figures/" + key + ".pdf" not in FILES
    FILES["figures/" + key + ".pdf"] = buf.getvalue()


def rows(key, lines):
    text = ""
    for fields in lines:
        if isinstance(fields, str):
            text += fields + "\n"
        else:
            text += " & ".join(str(a) for a in fields) + r" \\" + "\n"
    assert "tables/" + key + ".tex" not in FILES
    FILES["tables/" + key + ".tex"] = text.encode()


def pc(x):
    return f"{100*x:.2f}"


def sizes(x):
    return f"{x:,}"


def figure_rank():
    b = read("bands/gpqa_1_1_128")
    published = read("champions/gpqa_official")["original"]["points"]
    m = len(published)
    idx = np.argsort(-np.array(published), kind="stable")
    lower, winner = b["base"][idx[-1]]
    after = np.r_[lower + np.arange(m - 1), winner]
    assert (
        idx[0] == 1
        and idx[-1] == 8
        and np.diff(after).min() == 1
        and after[-1] - after[-2] == 128
    )
    x = np.arange(1, m + 1)
    v = np.array(published)[idx] * 100 / b["den"]
    y = after * 100 / b["den"]
    fig = plt.figure(figsize=(3.28, 2.09))
    ax = fig.add_axes([0.136, 0.257, 0.839, 0.712])
    ax.set_ylim(51.8, 61.45)
    ax.set_xlim(0.55, 14.22)
    ax.set_yticks([52, 54, 56, 58, 60])
    ax.set_xticks([1, 3, 5, 7, 9, 11, 13])
    ax.grid(axis="y", color=FROST, lw=0.55)
    ax.tick_params(axis="both", length=0, pad=3)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.plot(x, v, color=BLUE, lw=1.1, marker="o", ms=3.7, zorder=5)
    ax.plot(x, y, color=BRICK, lw=1.1, marker="D", ms=3.4, zorder=6)
    ax.text(1.03, 60.15, "Released pairs", weight="bold", color=BLUE)
    ax.text(8.7, 58.42, "New pairs", weight="bold", color=BRICK, ha="center")
    ax.annotate(
        "",
        (13.78, y[-1]),
        (13.78, y[-2]),
        arrowprops=dict(arrowstyle="<->", lw=0.85, color=BRICK, shrinkA=0, shrinkB=0),
    )
    ax.text(
        13.15,
        57.46,
        "5 pp",
        color=BRICK,
        weight="bold",
        rotation=90,
        ha="center",
        va="center",
        bbox=dict(fc="white", ec="none", pad=0.8),
    )
    ax.annotate(
        "Athene 70B",
        xy=(1, v[0]),
        xytext=(1, 55.7),
        color=BLUE,
        fontsize=7.4,
        arrowprops=dict(
            arrowstyle="-",
            shrinkA=3,
            shrinkB=4,
            lw=0.7,
            color=BLUE,
            connectionstyle="arc3,rad=-.38",
        ),
    )
    ax.annotate(
        "Starling 7B",
        xy=(13, v[-1]),
        xytext=(10.9, 52.15),
        ha="right",
        color=BLUE,
        fontsize=7.4,
        arrowprops=dict(arrowstyle="-", shrinkA=2, shrinkB=4, lw=0.7, color=BLUE),
    )
    ax.set_ylabel("Pair accuracy (%)", labelpad=1.5)
    ax.set_xlabel("Model rank in the released test", labelpad=3)
    pdf("rank", fig)


def figure_ranges():
    fig = plt.figure(figsize=(6.76, 2.43))
    ax = fig.add_axes([0.137, 0.215, 0.427, 0.65])
    b = fig.add_axes([0.637, 0.215, 0.322, 0.65])
    loc = np.arange(len(TASKS))[::-1]
    cols = read("ppe")["panels"]
    y = np.array(loc)
    adj = lambda v: [cols[t]["pairs"][0][v] for t in TASKS]
    x = np.array(adj("expectation"))
    c = np.array(adj("sd"))
    for target in [ax, b]:
        target.set_ylim(-0.59, len(TASKS) - 0.4)
        target.set_yticks(y)
        target.tick_params(axis="both", length=0, pad=3)
        for sp in target.spines.values():
            sp.set_visible(False)
        target.grid(axis="x", color=FROST, lw=0.55)
    ax.set_yticklabels([LABEL[t] for t in TASKS])
    ax.set_xlim(-12.2, 23.1)
    ax.set_xticks([-10, -5, 0, 5, 10, 15, 20])
    ax.axvline(0, color=GRAY, lw=0.9, zorder=2)
    ax.hlines(y, adj("lo"), adj("hi"), color="#afc1c8", lw=3.5, label="Sharp range")
    ax.hlines(
        y, x - 2 * c, x + 2 * c, color=BRICK, lw=4, label=r"Uniform mean $\pm$2 SD"
    )
    ax.scatter(
        adj("released"), y, color=INK, s=14, marker="o", label="Released", zorder=4
    )
    ax.set_xlabel("First minus second in the release (pp)")
    ax.set_title(
        "A    Can the runner-up win?", loc="left", y=1.048, weight="bold", fontsize=9
    )
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=7.7,
        bbox_to_anchor=(0.32, -0.034),
        handlelength=1.55,
        handletextpad=0.4,
        columnspacing=1.3,
    )
    possible = [cols[t]["both"] for t in TASKS]
    observed = [cols[t]["expected_inversions"] for t in TASKS]
    b.set_xlim(0, 95)
    b.set_yticklabels([])
    b.set_xticks([0, 20, 40, 60, 78])
    b.barh(y + 0.09, possible, height=0.32, color=BLUE, label="Possible")
    b.barh(y - 0.23, observed, height=0.32, color=BRICK, label="Expected")
    for k, o, p in zip(y, observed, possible):
        b.text(p + 1.8, k + 0.105, str(p), color=BLUE, va="center", fontsize=7.3)
        b.text(o + 2, k - 0.26, f"{o:.2f}", color=BRICK, va="center", fontsize=7.3)
    b.set_xlabel("Model pairs out of 78")
    b.set_title(
        "B    How many orders can flip?", loc="left", y=1.048, weight="bold", fontsize=9
    )
    fig.legend(
        *b.get_legend_handles_labels(),
        loc="lower center",
        ncol=2,
        frameon=False,
        fontsize=7.7,
        bbox_to_anchor=(0.80, -0.034),
        handlelength=1,
        handletextpad=0.38,
        columnspacing=1.02,
    )
    pdf("scope", fig)


def fixed():
    f = read("ppe")
    w = read("variance")
    h = read("difficulty/check")["checked"]
    a = []
    info = []
    counts = []
    ranges = []
    gains = []
    bounds = []
    tasks = []
    methods = []
    contrast = []
    for key in TASKS:
        p = f["panels"][key]
        label = LABEL[key]
        y = read("margins/" + key + "_official")
        g = y["headlines"]
        b = read("champions/" + key + "_official")
        z = read("external/expanded/" + key + "_16")
        hits = [len(g[k]["feasible"]) for k in ("strict", "bp100", "bp500")]
        q = [h[key + "_" + k] for k in MODES]
        a.append([label, *hits, *[j["winners"] for j in q], z["winners"]])
        counts.append(
            [
                label,
                p["strict_both"],
                p["tied"],
                *p["by_variant"].values(),
                *[j["reversible"] for j in q],
                *[
                    f"{100 * gap / den:.2f}"
                    for gap, den in (minimum(key, mode) for mode in MODES[1:])
                ],
            ]
        )
        pair = p["pairs"][0]
        ranges.append(
            [
                label,
                *[
                    f"{pair[t]:.2f}"
                    for t in ("released", "lo", "hi", "expectation", "sd")
                ],
                sci(pair["loss"]),
                pair["flip_rows"],
                pair["flip_slots"],
            ]
        )
        ids = [j for j, v in enumerate(b["targets"]) if v["status"] == "winner"]
        top = p["values"]["top32"]
        low = min(top[j] for j in ids)
        strong = max(top[:13])
        gains.append([label, f"{strong:.2f}", f"{low:.2f}", f"{strong-low:.2f}"])
        r = read("transfer")["panels"][key]
        common = r["common"]["changes"]["hard_easy"]["strict"]
        d, ridge, perm = [
            r["summary"][t] for t in ("difficulty", "learned", "permutation")
        ]
        contrast.append(
            [
                label,
                common,
                d["reversal_strict"],
                ridge["positive"],
                ridge["reversal_strict"],
                f"{ridge['median']:.2f}",
                perm["positive"],
                perm["reversal_strict"],
            ]
        )

        def edits(t):
            c = g[t]
            if c.get("edit_lower") is None:
                return "--"
            if c["edit_lower"] == c["edit_upper"]:
                return c["edit_lower"]
            return str(c["edit_lower"]) + "--" + str(c["edit_upper"])

        bounds.append(
            [
                label,
                *[
                    len(g[k]["feasible"])
                    for k in (
                        "strict",
                        "bp10",
                        "bp25",
                        "bp50",
                        "bp100",
                        "bp200",
                        "bp500",
                    )
                ],
                *[edits(k) for k in ("strict", "bp100", "bp500")],
            ]
        )
        if key != "macro":
            v = f["data"][key]
            info.append(
                [
                    label,
                    v["n"],
                    v["prompts"],
                    v["flexible"],
                    sizes(v["pairings"]),
                    v["repeated_endpoint"],
                    v["repeated_pairs"],
                    v["shared_text_rows"],
                    sum(c["errors"] for c in v["files"].values()),
                ]
            )
        m = w["results"][key]["subsets"]["original"]
        series = m["redrawn"]
        est = m["summary"]
        designs = ("sample", "same_side", "all_observed")
        tasks.append(
            [
                label,
                *[f"{est[k]['sd_pp']['typical']:.3f}" for k in designs],
                *[f"{100*est[k]['reduction']['typical']:.1f}" for k in designs[1:]],
                *[f"{series[k]['reversals']['mean']:.2f}" for k in designs],
            ]
        )
        methods.append(
            [
                label,
                *[f"{100*series[k]['identifies']['mean']:.2f}" for k in designs],
                *[f"{series[k]['loss_pp']['mean']:.3f}" for k in designs],
                *[f"{series[k]['utility_loss']['mean']:.3f}" for k in designs],
            ]
        )
    for name, group in zip(
        (
            "leaders",
            "archive",
            "controls",
            "bounds",
            "utility",
            "margins",
            "variance",
            "decisions",
            "transfer",
        ),
        (a, info, counts, ranges, gains, bounds, tasks, methods, contrast),
    ):
        rows(name, group)
    rows("compact", [x[:4] + x[6:] for x in tasks])
    panel = []
    for j, name in enumerate(f["models"]):
        name = name.replace("_", r"\_")
        panel.append(
            [name, *[f"{f['panels'][t]['values']['released'][j]:.2f}" for t in TASKS]]
        )
    rows("models", panel)


def sci(p):
    if p == 0:
        return "$0$"
    if 0.001 <= p <= 0.999:
        return f"{p:.4f}"
    a, b = f"{p:.1e}".split("e")
    return "$" + a + r"\,10^{" + str(int(b)) + "}$"


def retention():
    ext = read("external/witnesses")["tables"]
    added = read("external/ppe")["tables"]
    legs = []
    for t in TASKS:
        data = ext[t + "_official"]["summary"]["primary"]
        r = added[t]["results"]["sl_sn"]
        ch = data["pairs"]["sl-sn"]
        legs.append(
            [
                LABEL[t],
                ch["tests"],
                data["at_least_joint"],
                sum(v["flips"] for v in data["pairs"].values()),
                pc(r["gaps"]["released"]),
                *[f"{i:.2f}" for i in ch["interval_pp"]],
                *[pc(i) for i in r["limits"]["candidate"]],
            ]
        )
    rows("added", legs)
    rm = read("external/style")["tables"]["main"]
    doc = []
    for k, leg in [
        ("sl_sn", "Llama vs. Llama 40M"),
        ("sl_sq", "Llama vs. Qwen3"),
        ("sq_sn", "Qwen3 vs. Llama 40M"),
    ]:
        q = rm["pairs"][k]
        doc.append(
            [
                leg,
                *[
                    f"{100*q['common'][n]:.3f}"
                    for n in ("grid", "swap_01", "swap_02", "swap_12")
                ],
                *[f"{100*q['bounds'][k]['gap']:.3f}" for k in ("lower", "upper")],
            ]
        )
    rows("style", doc)
    curve = []
    p = read("budget/gpqa_official")["grid"]
    for gap in range(1, 9):
        item = p[str(gap)]
        a, b = item["lower"], item["witness"]["slot_edits"]
        curve.append([gap, f"{gap/25.6:.3f}", a, f"{a/5.12:.1f}", b])
    rows("cost", curve)
    z = read("bands/gpqa_1_1_128")
    saved = []
    for i, (a, b) in enumerate(z["base"]):
        assert b - a == 139
        saved.append(
            [z["labels"][i].replace("_", r"\_"), a, a + 11, b, f"{100*b/2560:.2f}"]
        )
    rows("origin", saved)


def variance_design(table, filename):
    body = []
    for k in (*TASKS, "rmb", "rmb_chat", "rmb_math", "rmb_code", "rmb_safety"):
        y = table[k]["lists"]["all"]
        t = y["trials"]
        first = y["first_pair"]
        body.append(
            [
                LABEL.get(k, "RM-Bench" if k == "rmb" else k[4:].title()),
                y["n"],
                str(y["positive"]) + "/" + str(y["assessed"]),
                f"{100*y['median']:.1f}",
                *[f"{first[j]:.3f}" for j in ("mirror", "change")],
                *[
                    f"{t[j]['metrics']['reversals']['mean']:.3f}"
                    for j in ("mirror", "independent", "change")
                ],
            ]
        )
    rows(filename, body)


def spread():
    """Two comparisons, two tests. Ordered preference is high to low."""
    fig = plt.figure(figsize=(3.24, 1.6))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    for mid, swap in [(0.24, False), (0.76, True)]:
        ax.text(
            mid,
            0.93,
            "Test 1" if not swap else "Test 2",
            ha="center",
            va="center",
            weight="bold",
        )
        for i, name in enumerate("AB"):
            h = 0.711 - 0.251 * i
            i2 = 1 - i if swap else i
            g = 0.711 - 0.251 * i2
            ax.plot([mid - 0.105, mid + 0.105], [h, g], lw=1.7, color=GRAY, zorder=1)
            for x, txt, col, mk in [
                (mid - 0.15, name, BLUE, "o"),
                (mid + 0.15, "CD"[i], BRICK, "s"),
            ]:
                ax.scatter(x, h, marker=mk, color=col, s=233)
                ax.text(
                    x,
                    h,
                    txt,
                    va="center",
                    ha="center",
                    color="white",
                    weight="bold",
                    fontsize=8.5,
                )
        ax.text(
            mid,
            0.245,
            "R wins 2–1" if not swap else "S wins 2–1",
            ha="center",
            va="center",
            weight="bold",
        )
    ax.text(
        0.5,
        0.084,
        "R     A > C > B > D        S     A > D > B > C",
        ha="center",
        va="center",
        fontsize=8.25,
    )
    pdf("toy", fig)


JUDGE_LABELS = [
    "OLMo 7B",
    "Qwen 8B",
    "Qwen 14B",
    "Mistral 24B",
    "Granite 8B",
    "OLMo 32B",
]


def measured():
    study = read("swap/joint")
    tables = study["results"]["primary"]
    variance_design(tables, "joint")
    checks = []
    summary = []
    for i, key in enumerate(study["ppe"]):
        name = JUDGE_LABELS[i]
        e = read("swap/enrolled/" + key)["tables"]
        records = [read("swap/checks/" + key + "_" + t) for t in e]
        checks.append(
            [
                name,
                sizes(sum(z["total_tokens"] for z in e.values())),
                sizes(max(z["width"] for z in e.values())),
                pc(
                    sum(z["summary"]["compliant"] for z in records)
                    / sum(z["summary"]["total"] for z in records)
                ),
                sum(z["comparison"]["sign_changes"] for z in records),
                f'{max(z["comparison"]["max"]for z in records):.3f}',
                *[pc(tables[k]["lists"]["all"]["scores"][i]) for k in ("macro", "rmb")],
            ]
        )
        row = [name]
        for t in ("macro", "rmb"):
            keys = TASKS[:-1] if t == "macro" else (t,)
            for field in ("a_credit", "consistent", "inconsistent"):
                row.append(
                    pc(sum(tables[h]["summary"][field][i] for h in keys) / len(keys))
                )
            row.append(
                f'{np.sqrt(tables[t]["lists"]["all"]["moments"]["mirror"][i]):.3f}'
            )
            row.append(
                f'{np.sqrt(tables[t]["lists"]["all"]["moments"]["change"][i]):.3f}'
            )
        summary.append(row)
    rows("checked", checks)
    rows("joint_full", summary)
    pair = []
    for j, (a, b) in enumerate(tables["macro"]["lists"]["all"]["pairs"]):
        row = [JUDGE_LABELS[a], JUDGE_LABELS[b]]
        for task in ("macro", "rmb"):
            v = tables[task]["lists"]["all"]
            i = 6 + j
            row += [f'{np.sqrt(v["moments"][k][i]):.3f}' for k in ("mirror", "change")]
            row += [f'{100*v["reduction"][i]:.2f}']
        pair.append(row)
    rows("joint_pairs", pair)
    held = []
    leader = read("swap/leaders")["results"]
    for t in TASKS:
        v = leader[t]
        samples = list(v["held"].values())
        held.append(
            [
                LABEL[t],
                v["winners"],
                len(samples),
                sum(j["winners"] != v["original"]["winners"] for j in samples),
                max(j["flips"] for j in samples),
                *(f"{k:.2f}" for k in v["original"]["percent"]),
            ]
        )
    rows("judge_leads", held)
    blocks = []
    for task in ("gpqa", "ifeval"):
        z = read("swap/incumbents/" + task + "_joint_local")["search"]
        records = z["possible_pairs"]
        leads = []
        for j, (a, b) in enumerate(tables[task]["lists"]["all"]["pairs"]):
            if a == 2:
                leads.append(records["low"][j])
            if b == 2:
                leads.append(-records["high"][j])
        assert len(leads) == 5
        u = read("swap/incumbents/" + task + "_joint_aggregate")["search"]
        reverse = read("swap/incumbents/" + task + "_scalar_aggregate")["search"]
        blocks.append(
            [
                LABEL[task],
                u["variable"],
                z["variable"],
                min(leads),
                f"{100*min(leads)/z['den']:.2f}",
                "Yes"
                if reverse["tests"]["reverse_50"]["status"] == "attained"
                else "No",
                "Yes"
                if reverse["tests"]["reverse_0"]["status"] == "attained"
                else "No",
            ]
        )
    rows("calibration", blocks)


def certified_margins():
    from audit import margins

    study = read("swap/leaders")["results"]
    body = []
    for task in ("gpqa", "ifeval"):
        for k in ("lead", "all"):
            r = margins(task, k)
            w = r["requested"]
            bound = read("swap/incumbents/" + task + "_upper")["summary"][k]
            body.append(
                [
                    LABEL[task],
                    "Winner" if k == "lead" else "Every",
                    len(r["witnesses"]),
                    w,
                    f"{100*w/r['den']:.4f}",
                    "".join(chr(65 + i) for i in bound["worst"]),
                    *[
                        f'{r["summary"][field]["median"]:,.1f}'
                        for field in ("row_edits", "slot_edits")
                    ],
                ]
            )
    rows("joint_margins", body)

    # Reverse the observed six-judge ranking under the uniform gap criterion.
    baseline = study["gpqa"]["original"]
    order = np.argsort(baseline["points"])
    switch = margins("gpqa", "all")
    w = next(z for z in switch["witnesses"] if z["order"] == order.tolist())
    assert w["flips"] == 15 and w["gaps"] == [88] * 5
    x = np.array(baseline["percent"])[order]
    y = np.array(w["percent"])[order]
    fig = plt.figure(figsize=(3.25, 1.99))
    ax = fig.add_axes((0.261, 0.218, 0.718, 0.62))
    ax.set_xlim(50.53, 56.58)
    ax.set_ylim(-0.55, 5.55)
    ticks = [51, 52, 53, 54, 55, 56]
    ax.set_xticks(ticks)
    ax.grid(axis="x", color=FROST, lw=0.75)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="both", length=0, pad=2.5)
    ax.set_yticks(range(6), [JUDGE_LABELS[i] for i in order])
    ax.set_xlabel("Pair accuracy (%)", labelpad=2.7)
    ax.hlines(np.arange(6), np.minimum(x, y), np.maximum(x, y), lw=1.5, color="#8698a5")
    ax.scatter(
        x, range(6), color=BLUE, s=26, marker="o", label="Released pairs", zorder=4
    )
    ax.scatter(y, range(6), color=BRICK, s=23, marker="D", label="New pairs", zorder=4)
    ax.legend(
        loc="center",
        bbox_to_anchor=(0.46, 0.935),
        bbox_transform=fig.transFigure,
        frameon=False,
        ncol=2,
        handlelength=1,
        handletextpad=0.4,
        columnspacing=1.25,
    )
    pdf("unchanged", fig)


def review_checks():
    replay = []
    keys = ("repeat", "instruction")
    sources = [read("swap/repeat/" + k) for k in keys]
    for i, name in enumerate(
        (
            "OLMo 3 7B",
            "Qwen3 8B",
            "Qwen3 14B",
            "Mistral 24B",
            "Granite 8B",
            "OLMo 3.1 32B",
        )
    ):
        q = [name]
        for f in sources:
            for k in ("lead", "all"):
                x = f["results"][k]["by_winner"][i]["test"]
                q.extend([x["winners"], x["orders"]])
        replay.append(q)
    rows("rechecks", replay)
    comp = []
    for t in ("gpqa", "ifeval"):
        y = read("swap/committee/freeze/" + t)
        x = read("swap/committee/scores/" + t)
        h = x["den"]

        def pp(k):
            return ["$" + f"{s*100/h:+.2f}" + "$" for s in x["signed"][k]]

        comp.append(
            [LABEL[t], "Released", 0, 0, "--", *pp("released"), "--", "--", "--"]
        )
        for k in ("disagreement", "agreement", "length", "overlap"):
            m = y["results"][k]["study"]["calibrated"]
            comp.append(
                [
                    "",
                    k.capitalize(),
                    m["labels"],
                    m["edits"],
                    f"{m['disagreement']:,}",
                    *pp("calibrated_" + k),
                    *pp("plain_" + k),
                ]
            )
        if t == "gpqa":
            comp.append(r"\midrule")
    rows("blind", comp)


def figure_feedback():
    """Each line spans dependent model-by-task contrasts. No pseudo-replicates."""
    fig = plt.figure(figsize=(3.28, 1.76))
    ax = fig.add_axes([0.402, 0.232, 0.445, 0.631])
    ax.set_xlim(-2.93, 2.03)
    ax.set_ylim(-0.46, 3.47)
    ax.set_yticks([])
    ax.set_xticks([-2, -1, 0, 1, 2], labels=["−2", "−1", "0", "+1", "+2"])
    ax.tick_params(axis="x", length=0, pad=3, labelsize=7.7)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color(FROST)
    for x in [-2, -1, 1, 2]:
        ax.axvline(x, color=FROST, linewidth=0.55, zorder=0)
    ax.axvline(0, color=GRAY, linewidth=0.9, zorder=1)
    kinds = [
        ("full", "Score all five"),
        ("rest", "Skip position"),
        ("exclude_both", "Omit both answers"),
        (None, "Keep pair fixed"),
    ]
    for yi, (_, label) in enumerate(kinds):
        y = 3 - yi
        ax.text(
            -0.075,
            y,
            label,
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="center",
            color=INK,
            fontsize=7.85,
        )
        if y:
            ax.axhline(
                y - 0.5,
                xmin=-0.78,
                xmax=1.32,
                clip_on=False,
                color=FROST,
                linewidth=0.45,
                zorder=0,
            )
    for n, (panel, marker, color, name) in enumerate(
        [("public", "o", BLUE, "Scalar models"), ("joint", "s", BRICK, "Joint judges")]
    ):
        d = read("feedback/holdout_" + panel)["report"]["tables"]
        yf = fig.transFigure
        x = 0.025 + 0.365 * n
        ax.plot(x, 0.934, marker=marker, color=color, ms=4, transform=yf, clip_on=False)
        fig.text(
            x + 0.029,
            0.933,
            name,
            color=color,
            fontsize=7.55,
            ha="left",
            va="center",
            weight="bold",
        )
        for yi, (kind, _) in enumerate(kinds):
            y = 3 - yi + (0.19 if n == 0 else -0.19)
            if kind is None:
                left = center = right = 0.0
            else:
                q = [t["outcomes"][kind] for t in d.values()]
                left = min(s["smallest"] for s in q)
                right = max(s["largest"] for s in q)
                center = np.mean([s["average"] for s in q])
            ax.plot([left, right], [y, y], color=color, lw=1.25, solid_capstyle="round")
            ax.plot(
                [left, right],
                [y, y],
                color=color,
                marker="|",
                ls="none",
                ms=3.0,
                markeredgewidth=0.8,
            )
            ax.plot([center], [y], marker=marker, color=color, ms=3.6)
            ax.text(
                1.307,
                y,
                (f"{center:+.2f}".replace("-", "−") if kind else "0"),
                transform=ax.get_yaxis_transform(),
                ha="right",
                va="center",
                color=color,
                fontsize=7.2,
            )
    fig.text(
        0.986,
        0.933,
        "Mean",
        fontsize=7.55,
        color=INK,
        ha="right",
        va="center",
        weight="bold",
    )
    fig.text(
        0.5,
        0.018,
        "Change in the challenger's advantage (pp)",
        ha="center",
        va="bottom",
        fontsize=8,
    )
    pdf("feedback", fig)


def feedback_tables():
    contrast = []
    runner = []
    edt = []
    for t in TASKS:
        if t == "macro":
            contrast.append(r"\midrule")
            edt.append(r"\midrule")
        a = [LABEL[t]]
        for k in ["public", "joint"]:
            x = read("feedback/holdout_" + k)["report"]
            fields = (x["mean"] if t == "macro" else x["tables"][t])["outcomes"]
            a.extend(
                [
                    f'{fields[s]["average"]:+.3f}'
                    for s in ["full", "rest", "exclude_both"]
                ]
            )
        contrast.append(a)
        if t != "macro":
            x = read("feedback/public")["tables"][t]
            z = x["tails"]
            runner.append(
                [
                    LABEL[t],
                    *[
                        f'{z[p]["runner"]["lead_pp"]:.2f}'
                        for p in ("miss", "uniform", "win")
                    ],
                    *[
                        sci(z[p]["runner"]["strict"])
                        for p in ("miss", "uniform", "win")
                    ],
                ]
            )
        x = read("feedback/holdout_public")["report"]
        table = x["mean"] if t == "macro" else x["tables"][t]
        summary = np.array(table["turnover"]).sum(0).mean(0)
        edt.append(
            [
                LABEL[t],
                *[f"{q:.3f}" for q in [*summary[[0, 2, 4]], table["maximum"]]],
                *[f"{100*q:.1f}" for q in summary[[1, 3, 5]]],
            ]
        )
    rows("fb_effects", contrast)
    rows("fb_turn", edt)
    rows("fb_tails", runner)


def cutoff_tables():
    x = read("feedback/monotone")
    y = read("feedback/monotone_check")
    z = []
    c = []
    for t in TASKS[:-1]:
        doc = x["tasks"][t]
        s = doc["cuts"]["legal"]
        g = np.array(s["gain_pp"])[:, ~np.eye(13, dtype=bool)]
        c.append(
            [
                LABEL[t],
                *["%.3f" % q for q in g.min(1)],
                sum(s["lower_fail"]),
                sum(s["upper_fail"]),
            ]
        )
        if z:
            z.append(r"\midrule")
        for j, r in enumerate(["uniform", "1", "2", "3", "5", "10", "limit"]):
            k = r if j == 0 else "win_" + r
            a = doc["tails"][k]
            b = y[t]["literal"][k if j else "original"]
            label = "Limit" if r == "limit" else 0 if j == 0 else r
            line = [LABEL[t] if j == 0 else "", label]
            for table, cell in [(doc["tails"], a), (y[t]["literal"], b)]:
                other = table["miss_" + r] if j else cell
                line += [
                    "%+.3f" % cell["runner_gap_pp"],
                    sci(cell["runner"]),
                    sci(cell["tie"]),
                    sci(other["runner"]),
                ]
            z.append(line)
    rows("fb_many", z)
    rows("fb_cut", c)
    track = []
    for k in ("1", "2", "3", "5", "10", "limit"):
        r = x["mean"]["contrasts"][k]
        track.append(
            [
                "Limit" if k == "limit" else k,
                f"{r['average']:.3f}",
                f"{r['own']:.3f}",
                r["reversed"],
                r["clear"],
            ]
        )
    rows("fb_rounds", track)


def run(check):
    from rates import exhibits as probability_exhibits

    verify()
    probability_exhibits(rows, pdf, plt, INK, BLUE, BRICK, GRAY, GREEN)
    figure_feedback()
    feedback_tables()
    cutoff_tables()
    measured()
    certified_margins()
    review_checks()
    figure_rank()
    figure_ranges()
    spread()
    fixed()
    retention()
    variance_design(read("swap/scalar")["results"]["scalar"], "scalar")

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
