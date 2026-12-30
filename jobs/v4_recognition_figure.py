"""Plot descriptive D0 tie preferences and held predictions on real disagreements."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/v4/recognition-2"
OUT = ROOT / "notes/figures"
MODELS = {"ms24": "Mistral Small 24B", "q314": "Qwen3-14B", "o332": "OLMo 3.1 32B"}
COLORS = ["#126184", "#B04B18"]
INK = "#152839"


def plot():
    ties = json.loads((DATA / "ties.json").read_bytes())
    held = json.loads((DATA / "transfer.json").read_bytes())
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.left": False,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.spines.bottom": False,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "pdf.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(
        1, 3, figsize=(11.8, 4.05), gridspec_kw={"width_ratios": [1, 1.25, 1.25]}
    )
    fig.subplots_adjust(left=0.147, right=0.979, wspace=0.20, top=0.68, bottom=0.214)
    fig.text(
        0.016,
        0.93,
        "What happens when the first solution is labeled 2?",
        fontsize=17,
        weight="bold",
        va="center",
    )
    legend = [
        Line2D([0], [0], marker=m, color=color, markersize=7, ls="none", label=label)
        for m, color, label in zip(("o", "D"), COLORS, ("Display 1, 2", "Display 2, 1"))
    ]
    fig.legend(
        handles=legend,
        frameon=False,
        loc="upper right",
        bbox_to_anchor=(0.997, 0.988),
        handletextpad=0.1,
        columnspacing=1,
        ncol=2,
    )
    for i, ax in enumerate(axes):
        ax.set_title(
            ["MATH · both correct", "GenSelect · one correct", "APPS · one correct"][i],
            loc="center",
            fontsize=11,
            weight="bold",
            pad=21,
        )
        ax.text(
            0.5,
            1.025,
            "First choice (%)" if not i else "Accuracy gap, first minus second (pp)",
            ha="center",
            va="bottom",
            transform=ax.transAxes,
            fontsize=9,
        )
        ax.set_ylim(-0.52, 2.52)
        ax.set_yticks([2, 1, 0], labels=list(MODELS.values()) if not i else [])
        ax.tick_params(axis="both", length=0, labelsize=9.5, pad=6)
        for y in [0.5, 1.5]:
            ax.axhline(y, color="#E3E7ED", linewidth=0.9, zorder=-3)
        ax.axvline(50 if not i else 0, color="#7D8F9E", ls=(0, (3, 3)), lw=1, zorder=-1)
        for row, key in enumerate(MODELS):
            y = 2 - row
            vals = []
            if not i:
                for kind in ("ordinary_first", "renumbered_first"):
                    xs = [
                        v[key]["both_distinct_finished"]["crossed"][kind]
                        for v in ties["banks"].values()
                    ]
                    vals.append((100 * np.mean(xs), None))
            else:
                scores = (held if i == 1 else held["apps"])["suffix"]["by_collector"][
                    key
                ]
                for name in ("ordinary_gap", "relabelled_gap"):
                    stat = scores[name]
                    vals.append(
                        (100 * stat["mean"], 100 * np.array(stat["interval90"]))
                    )
            ax.plot(
                [a for a, b in vals],
                [y + 0.13, y - 0.13],
                color="#C8D3DB",
                lw=1.7,
                zorder=-1,
            )
            for j, (v, bounds) in enumerate(vals):
                pos = y + 0.13 if j == 0 else y - 0.13
                if bounds is not None:
                    ax.hlines(pos, *bounds, color=COLORS[j], lw=2)
                ax.plot(
                    v,
                    pos,
                    marker=("o", "D")[j],
                    markersize=(6, 5.5)[j],
                    mec="white",
                    mew=0.6,
                    color=COLORS[j],
                )
        if not i:
            ax.set_xticks([0, 25, 50, 75, 100])
            ax.set_xlim(-5, 105)
        else:
            ax.set_xticks([-100, -50, 0, 50, 100])
            ax.set_xlim(-106, 106)
            ax.xaxis.set_major_formatter(
                FuncFormatter(lambda x, pos: f"{x:+.0f}" if x else "0")
            )
    fig.text(
        0.016,
        0.082,
        "Left shows the equal-bank mean on finished MATH ties (108 and 139 problems). Right panels show the change in selection accuracy",
        fontsize=9,
    )
    fig.text(
        0.016,
        0.035,
        "when the passing solution appears first. Bars give paired 90% intervals over 512 retained math pairs and 269 programming problems.",
        fontsize=9,
    )
    OUT.mkdir(exist_ok=True, parents=True)
    for ext in ["png", "pdf"]:
        metadata = {"CreationDate": None, "ModDate": None} if ext == "pdf" else {}
        fig.savefig(
            OUT / f"v4_recognition_transfer.{ext}",
            dpi=165,
            facecolor="white",
            metadata=metadata,
        )
    plt.close(fig)


if __name__ == "__main__":
    plot()
