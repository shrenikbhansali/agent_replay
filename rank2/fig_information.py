"""Plot frozen-width choices and their paired uncertainty from verified aggregates."""
from pathlib import Path
import hashlib
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT/"rank2/evidence"


def figure(dest):
    agree = json.loads((SRC/"helm_agree.json").read_bytes())
    raw = (SRC/"helm_assessment.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == agree["assessment"] and agree["checked"] == 451
    record = json.loads(raw)
    q = record["metrics"]["quasi_exact_match"]
    ink, blue, green, red = "#132b3b", "#3552a0", "#08766d", "#ac361c"
    grid, gray = "#dbe3e5", "#4a6067"
    plt.rcParams.update({"font.size": 8., "font.family": "DejaVu Sans", "pdf.fonttype": 42,
                         "axes.linewidth": .6, "xtick.labelsize": 7.4, "ytick.labelsize": 7.4})
    f = plt.figure(figsize=(7.05, 2.87), facecolor="white")
    ax = f.add_axes([.065, .171, .379, .672])
    bx = f.add_axes([.683, .171, .286, .672])
    for u in ax, bx:
        u.tick_params(axis="both", length=0, colors=gray, pad=3)
        for spine in u.spines.values():
            spine.set_visible(False)
    headings = [(.012, "a    Closed-book answers, fixed at generation"),
                (.517, "b    Effect of expanding from four to 31")]
    for x, label in headings:
        f.text(x, .93, label, weight="bold", color=ink, fontsize=8.45)
    ax.set_xlim(.65, 31.55)
    ax.set_ylim(12.8, 45.1)
    ax.set_xticks([1, 4, 10, 15, 20, 25, 31])
    ax.set_yticks([15, 20, 25, 30, 35, 40, 45])
    ax.set_yticklabels([f"{j}%" for j in range(15, 46, 5)])
    ax.grid(axis="y", color=grid, linewidth=.48)
    ax.axvline(4, color="#95aab3", linestyle=(0, (2, 2)), linewidth=.7)
    ax.set_xlabel("Candidates in historical order", color=ink, labelpad=5)
    banks = [("ce", "containment", blue, (0, (2.8, 1.5)), "First match", 15, 43.35),
             ("ce", "direct", green, "-", "True passage", 14.3, 37.5),
             ("cq", "direct", red, "-", "Question only", 10.7, 27.8),
             ("cw", "direct", gray, (0, (1.7, 1.2)), "Other passage", 7.2, 19.05)]
    for k, method, tint, style, label, x, y in banks:
        v = np.asarray(q["curves"][k][method])
        assert len(v) == 31
        ref = [q["all"][k+"/"+method+"/"+item]["point"] for item in "HSA"]
        assert np.allclose(v[[0, 3, -1]], ref, rtol=0, atol=1.e-9)
        ax.plot(np.arange(1, len(v)+1), v, color=tint, ls=style, lw=1.45,
                marker="o", markevery=[3, 30], ms=3.8, mec="white", mew=.46)
        ax.text(x, y, label, color=tint, fontsize=7.4, va="center",
                bbox=dict(facecolor="white", edgecolor="none", pad=.27))
    bx.set_xlim(-27.5, 6)
    bx.set_xticks([-25, -20, -15, -10, -5, 0, 5])
    bx.set_ylim(-.5, 8.1)
    bx.set_yticks([])
    bx.grid(axis="x", color=grid, linewidth=.45)
    bx.axvline(0, lw=.8, color=gray)
    bx.set_xlabel("Acceptance change (points)", color=ink, labelpad=5)
    for label, y in [("Closed answers", 7.58), ("Open answers", 2.45)]:
        bx.text(-29.1, y, label, ha="right", va="center", fontsize=7.4, color=ink, weight="bold")
    for k, method, tint, label, y in [
            ("cq", "direct", red, "Question", 6.5), ("cw", "direct", gray, "Other passage", 5.48),
            ("ce", "direct", green, "True passage", 4.46), ("ce", "containment", blue, "First match", 3.44),
            ("oq", "direct", red, "Question", 1.42), ("oe", "direct", green, "True passage", .4)]:
        row = q["all"][k+"/"+method+"/D"]
        x, lo, hi = [row[v] for v in ("point", "lower", "upper")]
        assert lo < x < hi
        bx.plot([lo, hi], [y, y], color=tint, lw=1.3)
        bx.plot(x, y, color=tint, ms=4.4, marker="o" if method == "direct" else "D")
        bx.text(-29.1, y, label, ha="right", va="center", fontsize=7.45, color=ink)
        left = x > -8
        bx.text(lo-1.4 if left else hi+1.4, y, f"{x:+.2f}".replace("-", "−"),
                ha="right" if left else "left", fontsize=7.25, color=tint, va="center")
    dest.mkdir(exist_ok=True, parents=True)
    f.savefig(dest/"information.pdf", metadata={"CreationDate": None, "ModDate": None})
    f.savefig(dest/"information.png", dpi=184)
    plt.close(f)
    print("PASS", agree["assessment"])


if __name__ == "__main__":
    figure(Path(os.environ.get("RANK_PRIVATE", ROOT/"rank2/figures")))
