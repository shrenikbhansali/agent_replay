"""Regenerate exhibits from the aggregate receipts. All figures are vector PDFs."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
import os
import numpy as np
from audit import HERE, USED, h, read, verify

os.environ.setdefault("MPLCONFIGDIR", str(HERE / "build/matplotlib"))
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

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
OLD = ["arena23", "arena24", "help", "hh", "mean", "overall", "prm"]
FULL = ["Arena 2023", "Arena 2024", "HelpSteer", "HH", "UF mean", "UF overall", "PRM800K"]
NEW = [
    "Farm GPT-4",
    "Farm Human",
    "Capybara",
    "HH 61k",
    "Nectar",
    "Nectar 61k",
    "Orca",
    "SHP-2",
    "Stack 61k",
    "Stack full",
]


def pdf(key, fig):
    buf = BytesIO()
    fig.savefig(
        buf, format="pdf", metadata={"CreationDate": None, "ModDate": None, "Creator": "Matplotlib"}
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


def sizes(x):
    return f"{x:,}"


def plot_utility():
    g = read("lists/tulu_bf16_1")["panels"]
    fig, ax = plt.subplots(figsize=(3.31, 2.08))
    fig.subplots_adjust(left=0.116, right=0.538, top=0.88, bottom=0.20)
    fig.text(0.03, 0.94, "Mean selected rating (sum of four attributes)", fontsize=8.6, weight="bold")
    axis = np.arange(1, 5)
    for name, label, color, fmt, marker, dy in [
        ("long_tokens", "Longest", GREEN, (0, (3, 2)), "^", 0),
        ("mean_total", "UF mean", BLUE, "-", "s", 0),
        ("uniform", "Random", GRAY, ":", "", 0),
        ("short_tokens", "Shortest", GRAY, (0, (3, 2)), "v", -0.126),
        ("help_total", "HelpSteer", BRICK, "-", "o", 0.145),
    ]:
        vals = np.array([g[f"four_{i}"]["methods"][name]["means"][0] for i in axis])
        ax.plot(
            axis,
            vals,
            color=color,
            linestyle=fmt,
            linewidth=1.4 if fmt == "-" else 1.0,
            marker=marker,
            markersize=3.9,
            markerfacecolor=color if fmt == "-" else "white",
            markevery=[1, 2, 3],
            clip_on=False,
        )
        y = vals[-1] + dy
        ax.plot([4.03, 4.29], [vals[-1], y], color=color, lw=0.7, clip_on=False)
        ax.text(
            4.35,
            y,
            label,
            va="center",
            fontsize=7.8,
            color=color,
            weight="bold" if fmt == "-" else "normal",
        )
        ax.text(7.11, y, f"{vals[-1]:.2f}", ha="right", va="center", fontsize=7.7, color=color)
    ax.scatter([1], [vals[0]], s=12, zorder=5, c=INK)
    ax.set(xlim=(0.88, 4.12), ylim=(8.72, 11.37), xticks=axis, yticks=[9, 9.5, 10, 10.5, 11])
    ax.tick_params(axis="both", length=0, pad=2.5)
    ax.set_xlabel("Answers offered", labelpad=3)
    ax.grid(axis="y", color=FROST, lw=0.55)
    ax.spines.left.set_visible(False)
    pdf("selection", fig)


def matrix():
    x = h("second")
    a = np.asarray(x["signed"]["common"]["scores"])
    b = np.asarray(x["results"]["change_tail"]["new"]["scores"])
    fig, axes = plt.subplots(1, 2, figsize=(6.78, 3.29))
    fig.subplots_adjust(left=0.152, right=0.99, bottom=0.207, top=0.89, wspace=0.37)
    for j, (ax, grid, title) in enumerate(zip(axes, (b, a), ("A   Magnitude", "B   Calibrated sign"))):
        # Display within-row ranks to avoid suggesting a universal score threshold.
        ranks = (-grid).argsort(axis=1).argsort(axis=1) + 1
        cmap = LinearSegmentedColormap.from_list(
            "rank", ["#005b66", "#acd4d2", "#e1eeef", "#f3f6f8", "#ffffff"]
        )
        ax.imshow(ranks, cmap=cmap, vmin=1, vmax=10, aspect="equal", interpolation="nearest")
        ax.set_title(title, loc="left", weight="bold", fontsize=9.5, pad=6)
        ax.set_xticks(range(10), list("ABCDEFGHIJ"))
        label = [f"{k}  {m}" for k, m in zip("ABCDEFGHIJ", NEW)]
        ax.set_yticks(range(10), label if j == 0 else list("ABCDEFGHIJ"))
        ax.tick_params(length=0, pad=3.5)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for i in range(10):
            for col in range(10):
                rank = ranks[i, col]
                if i == col or rank <= 2:
                    ax.text(
                        col,
                        i,
                        str(rank),
                        ha="center",
                        va="center",
                        fontsize=8.0,
                        color="white" if rank == 1 else BRICK if i == col else INK,
                        weight="bold" if rank == 1 or i == col else "normal",
                    )
                if i == col and rank > 1:
                    ax.add_patch(
                        Rectangle(
                            (col - 0.455, i - 0.455),
                            0.91,
                            0.91,
                            facecolor="none",
                            edgecolor=BRICK,
                            lw=0.9,
                        )
                    )
        ax.set_xlabel("Candidate file", fontsize=8.0)
    fig.text(0.012, 0.544, "Policy", rotation=90, ha="center", va="center", weight="bold", fontsize=8.5)
    pdf("match", fig)


def comparison():
    x = h("second")
    data = []
    for tag, name in (
        ("tail", "Magnitude"),
        ("unsigned", "Unsigned counts"),
        ("permuted", "Random labels"),
        ("once", "Once only"),
        ("fork", "First difference"),
        ("all", "All frequencies"),
    ):
        m = x["results"]["change_" + tag]["new"]
        data.append(
            [name, m["row"]["first"], m["column"]["first"], m["sum"]["correct"], m["log"]["correct"]]
        )
    data.append(r"\midrule")
    for tag, name in (("selective", "Signed, omit sibling"), ("common", "Signed, six fixed")):
        m = x["signed"][tag]
        data.append([name, m["row"]["first"], m["column"]["first"], m["sum"]["correct"], "--"])
    rows("assign", data)
    options = x["new"]
    z = x["signed"]["common"]
    tab = []
    for i, k in enumerate(options):
        a = x["input"]["models"][k]["inputs"]["counts"]
        tab.append(
            [
                NEW[i],
                sizes(a["rows"]),
                f"{z['scores'][i][i]:.3f}",
                f"{z['row']['ranks'][k]['gap']:.3f}",
                f"{z['column']['ranks'][k]['gap']:.3f}",
            ]
        )
    rows("signed", tab)
    panel = h("unmatched")["panels"]
    tab = []
    for label in ("tail", "all"):
        for method, name in (
            ("norm", "Magnitude"),
            ("provisional", "Provisional"),
            ("all_pairs", "All pairs"),
            ("cosine", "Split tokens"),
        ):
            row = [("2--128" if label == "tail" else "All") if method == "norm" else "", name]
            for k in ("new", "mixed"):
                d = panel[label][k]["matches"][method]
                row += [d["row"]["first"], d["column"]["first"], d["sum"]["correct"]]
            tab.append(row)
        if label == "tail":
            tab.append(r"\midrule")
    rows("anonymous", tab)
    tab = []
    m = h("head_readout")
    c = h("choices_full")["panels"]
    for label, key in zip(FULL, OLD):
        v = c[key]

        def est(r):
            return pc(r["all"]["accuracy"]["prompt_value"])

        score = est(v["transfer"]["tail_primary"]["models"][key])
        longer = est(v["baselines"]["longer"])
        diagonal = m["panels"]["change_tail"]["correlations"][key][key]
        tab.append(
            [label, sizes(m["exposure"][key]["counts"]["rows"]), f"{diagonal:.3f}", score, longer]
        )
    rows("old", tab)


def descriptive():
    x = read("public_orientation/public_prm_mean_overall")["panels"]
    f = read("fine/fp16/orientation_help")["panels"]

    def rate(k, m="help", v="total", s="all"):
        return x[k][s][v]["relative"][m]["orientation"]

    tags = (
        ("inverted", "Lower"),
        ("dominated", "All four"),
        ("ties", "Tied"),
        ("valid", "Validation"),
        ("valid_extremes", "Extremes"),
        ("hs2", "HS2"),
        ("hs2_valid", "HS2 val."),
        ("arena", "Arena"),
        ("h4", "H4"),
        ("prm", "PRM"),
    )
    tab = []
    sens = []
    for k, label in tags:
        if k in ("valid", "hs2", "prm"):
            tab.append(r"\midrule")
        tab.append(
            [label, sizes(rate(k)["prompts"])]
            + [pc(rate(k, m)["mean"]) for m in ("help", "mean", "overall", "prm")]
        )
        sens.append(
            [
                label,
                sizes(rate(k)["rows"]),
                pc(rate(k)["mean"]),
                pc(rate(k, v="mean")["mean"]),
                pc(rate(k, v="body")["mean"]),
                pc(rate(k, s="near")["mean"]),
                pc(f[k]["all"]["total"]["relative"]["help"]["orientation"]["mean"]),
            ]
        )
    rows("scores", tab)
    rows("sensitivity", sens)
    tab = []
    for k, label in tags:
        all_ = rate(k)
        row = [label] + [pc(t) for t in all_["ci95"]]
        for tag in ("short", "long", "near"):
            m = rate(k, s=tag)
            row += [sizes(m["prompts"]), pc(m["mean"])]
        tab.append(row)
    rows("length", tab)
    choice = read("lists/tulu_bf16_1")["panels"]["four_4"]
    tab = []
    for k, label in (
        ("uniform", "Uniform"),
        ("short_tokens", "Shortest"),
        ("long_tokens", "Longest"),
        ("help_total", "HelpSteer"),
        ("help_mean", "Per token"),
        ("help_reverse", "Reversed"),
        ("mean_total", "UF mean"),
        ("overall_total", "UF overall"),
        ("prm_total", "PRM"),
        ("oracle", "Oracle"),
    ):
        z = choice["methods"][k]["means"]
        tab.append([label, f"{z[0]:.2f}", *[pc(t) for t in z[1:4]]])
    rows("lists", tab)
    tab = []
    for k, label in (
        ("base_raw", "SFT"),
        ("help_raw", "HS raw"),
        ("help_body", "No EOS"),
        ("help_body_mean", "Body by token"),
        ("help_total", "HS total"),
        ("help_reverse", "Reversed"),
        ("short_tokens", "Shortest"),
        ("long_tokens", "Longest"),
        ("mean_total", "UF mean"),
    ):
        z = choice["methods"][k]["means"]
        ci = choice["minus_uniform"][k]["ci95"]
        tab.append(
            [
                label,
                *[f"{t:.2f}" for t in z[4:9]],
                f"{z[9]:.1f}",
                f"{ci[0][0]:+.2f}",
                f"{ci[1][0]:+.2f}",
            ]
        )
    rows("attributes", tab)


def within():
    c = h("conflict")["panels"]["reverse_mean_overall"]["score"]
    z = h("zephyr_trace")["panels"]["exchange_train_train"]["scores"]
    tab = []
    for group, label in (
        ("all", "All"),
        ("near", "Close"),
        ("left_long", "Longer"),
        ("left_short", "Shorter"),
    ):
        u = c["tail"]["interaction"][group]["accuracy"]
        tab.append(
            [
                label,
                sizes(u["n"]),
                pc(u["prompt_value"]),
                pc(c["length"]["longer"][group]["accuracy"]["prompt_value"]),
            ]
        )
    rows("conflict", tab)
    tab = []
    for name in ("mean", "overall"):
        for group in ("positive", "negative", "unused"):
            key = name + "_" + group
            z0 = h("omitted")["panels"][key]["score"]
            a = z0["tail"]["models"][name]["all"]["accuracy"]
            tab.append(
                [
                    "Mean" if name == "mean" else "Overall",
                    group,
                    sizes(a["prompts"]),
                    pc(a["prompt_value"]),
                    f"{100*a['se']:.2f}",
                ]
            )
    rows("unused", tab)
    tab = []
    for m in ("change", "dpo", "sft", "longer", "lexical"):
        t = z[m]
        tab.append(
            [
                {
                    "change": "Update",
                    "sft": "SFT",
                    "dpo": "DPO",
                    "longer": "Longer",
                    "lexical": "Counts",
                }[m],
                *[
                    pc(t[k]["accuracy"]["prompt_value"])
                    for k in ("all", "near", "left_long", "left_short")
                ],
            ]
        )
    rows("zephyr", tab)


def run(check):
    verify()
    plot_utility()
    matrix()
    comparison()
    descriptive()
    within()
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
