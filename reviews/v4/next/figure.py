"""A prospective opening figure. Only the archived masks and input assignments enter."""

import json
from pathlib import Path
from statistics import mean
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
m = json.loads((HERE / "selection.json").read_text())["matrix"]
packs = json.loads((ROOT / "results/v4/signed_advice/paired_teachers.json").read_text())
assert sum(map(sum, m)) == 7092
assert not (m[2][1] or m[2][2])
dots = {}
for arm in ("o332", "fair", "ms24"):

    def rates(r):
        return [
            100 * z[arm]["counts"]["helpful"] / z[arm]["counts"]["used"]
            for z in packs[r]["book"].values()
        ]

    dots[arm] = rates("o37")
    assert dots[arm] == rates("qwen3") and len(dots[arm]) == 10

mpl.rcParams.update(
    {"font.family": "DejaVu Sans", "pdf.fonttype": 42, "font.size": 8.2}
)
ink = "#142C40"
muted = "#445F70"
teal = "#006D64"
rust = "#AD4125"
light = "#E3EBED"
fig = plt.figure(figsize=(7.25, 2.72))
a = fig.add_axes((0, 0, 1, 1), xlim=(0, 725), ylim=(0, 272))
a.axis("off")


def txt(x, y, t, size=8.2, c=ink, b=False, align="left"):
    a.text(
        x,
        y,
        t,
        ha=align,
        va="center",
        fontsize=size,
        color=c,
        fontweight="bold" if b else "normal",
    )


def line(x1, x2, y):
    a.plot([x1, x2], [y, y], color=light, lw=0.8)


txt(
    5, 252, "Which advice survives when teachers are equally accurate?", 12.1, ink, True
)
txt(5, 225, "A    Same chance to pass on each display", 9, ink, True)
txt(398, 225, "B    Helpful advice after filtering", 9, ink, True)
for x, t in zip(
    (15, 107, 264, 361), ("OLMo 32B", "Mistral 24B", "Pass rate", "Displays")
):
    txt(x, 195, t, 7.9, muted, True, "right" if x >= 264 else "left")
line(5, 370, 181)
for i, (left, right, rate, n) in enumerate(
    [
        ("Either", "Either", "100%", m[3][3]),
        ("Helpful", "Misleading", "50%", m[1][2]),
        ("Helpful", "Helpful", "50%", m[1][1]),
        ("Neither", "Neither", "0%", m[0][0]),
    ]
):
    y = 165 - i * 30
    if i == 1:
        a.add_patch(Rectangle((5, y - 14), 365, 28, color="#EDF3F5", lw=0))
    txt(15, y, left, 8.2, teal if i == 1 else ink, i == 1)
    txt(107, y, right, 8.2, rust if i == 1 else ink, i == 1)
    txt(264, y, rate, 8.2, ink, i == 1, "right")
    txt(361, y, f"{n:,}", 8.2, ink, i == 1, "right")
line(5, 370, 59)


def xx(v):
    return 508 + (v - 30) * 4.2


for v in (30, 40, 50, 60, 70):
    x = xx(v)
    a.plot(
        [x, x],
        [77, 195],
        color=muted if v == 50 else light,
        lw=0.8,
        ls="--" if v == 50 else "-",
    )
    txt(x, 63, f"{v}%", 7.3, muted, False, "center")
for i, (arm, label, c) in enumerate(
    [
        ("o332", "OLMo 32B", teal),
        ("fair", "Fair redraw", muted),
        ("ms24", "Mistral 24B", rust),
    ]
):
    y = 172 - i * 39
    txt(399, y, label, 8.1, c, True)
    values = dots[arm]
    for j, v in enumerate(sorted(values)):
        a.plot(
            xx(v),
            y + ((j * 3) % 10 - 4.5) * 1.9,
            "o",
            ms=2.5,
            alpha=0.58,
            mec="none",
            color=c,
        )
    x = xx(mean(values))
    a.plot([x, x], [y - 11, y + 11], color=c, lw=1.6)
    txt(722, y, f"{mean(values):.1f}%", 8.1, c, True, "right")
txt(
    5,
    37,
    "Only displays with equal pass rates under fair advice enter this comparison. Each display has one correct calculation.",
    7.75,
    muted,
)
txt(
    5,
    16,
    "Dots show ten training draws with matched questions and targets. Vertical bars show means. These are training inputs.",
    7.75,
    muted,
)
fig.savefig(HERE / "selection.pdf", metadata={"CreationDate": None, "ModDate": None})
fig.savefig(HERE / "selection.png", dpi=190)
