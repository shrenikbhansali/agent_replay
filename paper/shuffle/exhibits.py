"""Regenerate exhibits from the aggregate receipts. All figures are vector PDFs."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
import os
import numpy as np
from fractions import Fraction as F
from audit import (
    HERE,
    USED,
    TASKS,
    LABEL,
    TAGS,
    BASE,
    MODEL,
    IDS,
    D,
    W,
    B,
    read,
    verify,
    get,
    table,
    chance,
    target,
    power,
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


def title(tag):
    t, w = tag.rsplit("_", 1)
    return LABEL[t], 6 if w == "six" else 10


def score(n, x, places=2):
    return f"{100*float(F(x))/n:.{places}f}"


def band(v, p=1):
    # Use integer bounds when distinguishing the two endpoints. If both
    # endpoints round to exactly the same value show one rounded number.
    lo, hi = v
    base = 10**p

    def x(n):
        return f"{n / base:.{p}f}"

    a = (lo * 100 * base + D // 2) // D
    b = (hi * 100 * base + D // 2) // D
    if a == b:
        return x(a)
    left = lo * 100 * base // D
    right = -(-hi * 100 * base // D)
    return (r"$\leq$" + x(right)) if left == 0 else x(left) + r"--" + x(right)


def yes(v):
    return r"\textbf{Yes}" if v else "No"


def main_table():
    headline, margins, conditions, controls, profiles, credit = [], [], [], [], [], []
    for tag in TAGS:
        a = table(tag)
        n = a["questions"]["n"]
        m = target(a)
        t, w = title(tag)
        if tag == "arc_ten":
            for seq in (headline, margins, conditions, controls, profiles, credit):
                seq.append(r"\midrule")
        rank = m["strictly_higher"] + 1
        j = m["rival"]
        gap = F(m["deficit"])
        three = target(get(tag, method="three_draws/three")["results"])

        def win(k):
            return band(chance(a, method=k))

        headline.append(
            [
                t,
                n,
                w,
                rank,
                score(n, a["means"][j]),
                score(n, a["means"][B]),
                band(m["independent"][0], 2),
                band(chance(a), 2),
                yes(m["test"]),
            ]
        )
        margins.append(
            [t, w]
            + [band(chance(a, k)) for k in range(3)]
            + [band(m["independent"][k]) for k in (1, 2)]
        )
        controls.append(
            [
                t,
                w,
                score(m["shared"]["den"], m["shared"]["target"][0], 1),
                win("original"),
                win("reverse"),
                win("margin"),
                band(three["tests"][0]["all"]),
                win("frequency"),
                win("grade"),
            ]
        )
        f = m["results"]["frequency"]

        def pair(b):
            return F(f[b]["mean"][str(j)])

        conditions.append(
            [
                t,
                w,
                score(n, -gap),
                score(n, pair("high")),
                score(n, pair("low")),
                band(f["tests"][0]["high"]),
                band(f["tests"][0]["low"]),
            ]
        )
        profiles.append(
            [t, w]
            + [
                a["questions"][k]
                for k in ["n", "flagged", "tied", "ties_unflagged", "no_letter"]
            ]
            + [a["questions"]["changes"][B], a["questions"]["tie_orders"][B]]
        )
        rec = read(f"order_hist/receipts/{tag}")["answers"]["all"]["pairwise_limit"]
        credit.append(
            [
                t,
                w,
                score(n, F(rec["mean"])),
                f'{float(F(rec["var"]))**.5:.2f}',
                *[score(1, F(x)) for x in rec["upper"]],
            ]
        )
    for key, arr in zip(
        ("headline", "margins", "conditional", "controls", "profiles", "caps"),
        (headline, margins, conditions, controls, profiles, credit),
    ):
        rows(key, arr)


def full_table():
    triples, paired, coverage, block, letter, stability = [], [], [], [], [], []
    for tag in TAGS:
        name, num = title(tag)
        if tag == "arc_ten":
            for seq in (triples, paired, coverage, block, letter, stability):
                seq.append(r"\midrule")
        a = table(tag)
        u = table(tag, "unflagged")
        c = table(tag, "clean")
        z = read("order_ties/answer_order/" + tag)["report"]
        out = z["certificates"]
        g = z["policies"]
        n = a["questions"]["n"]
        triples.append(
            [name, num]
            + sum(
                (
                    [
                        x["questions"]["n"],
                        band(target(x)["independent"][0]),
                        band(chance(x)),
                        yes(target(x)["test"]),
                    ]
                    for x in (u, c)
                ),
                [],
            )
        )
        paired.append(
            [
                name,
                num,
                score(n, out["certain_deficit"]),
                *[band(g[k]["recomputed"][0]) for k in ("last", "index")],
                *[band(g[k]["frozen"][0]) for k in ("last", "index")],
                str(out["overflow"]),
            ]
        )
        coverage.append(
            [
                name,
                num,
                *[f"{-( -out['independent_cap'][0]*10000//D)/100:.2f}"],
                *[
                    f"{out[k][0]*10000//D/100:.2f}"
                    for k in ("frozen_floor", "recomputed_floor")
                ],
                z["subsets"]["any"]["n"],
                band(z["subsets"]["any"]["recomputed"][0]),
            ]
        )
        b = read(f"blocks/{BASE}/{tag}")["results"]["rules"]["frequency"]
        block.append(
            [name, num]
            + [
                band(b[str(k)][0]) if str(k) in b and k < n else "---"
                for k in (1, 8, 32, 128, 512)
            ]
            + [band(chance(a))]
        )
        constrained = read(f"letters/{BASE}/{tag}")["results"]["all"]
        letter.append(
            [name, num]
            + [
                band(constrained["laws"][k]["tests"][0]["all"])
                for k in ("parity", "blind", "balanced_grade", "key_only")
            ]
        )
        for j in range(num):
            m = target(a, j)
            stability.append(
                [
                    name if j == 0 else "",
                    num if j == 0 else "",
                    MODEL[j],
                    score(n, a["native"][j]),
                    score(n, a["means"][j]),
                    m["strictly_higher"] + 1,
                    band(m["independent"][0]),
                    band(chance(a, number=j)),
                    band(chance(a, method="grade", number=j)),
                    yes(m["test"]),
                ]
            )
    for key, v in zip(
        ("subsets", "conventions", "bounds", "blocks", "letters"),
        (triples, paired, coverage, block, letter),
    ):
        rows(key, v)
    pos = stability.index(r"\midrule")
    for name, sub in (("small", stability[:pos]), ("large", stability[pos + 1 :])):
        seq = []
        for item in sub:
            if item[0] and seq:
                seq.append(r"\midrule")
            seq.append(item)
        rows(name, seq)


def audit_rates():
    lines, full = [], []
    for t in TASKS:
        tag = t + "_six"
        s = power(tag)

        def stat(k="frequency", which="single", who="ms24"):
            return score(W, F(sum(s[who][k][which]), 2), 2)

        lines.append(
            [
                LABEL[t],
                stat("independent"),
                stat(),
                stat(which="roster"),
                stat(who="q257"),
            ]
        )
        full.append(
            [
                LABEL[t],
                stat("frequency_high"),
                stat("frequency_low"),
                stat("grade"),
                stat("three"),
                f"{(-(-(W-s['ms24']['frequency']['single'][0])*100000//W)/1000):.3f}",
            ]
        )
    rows("power", lines)
    rows("sensitivity", full)


def margin_pmf(tag):
    """Rebuild the plotted pair distribution directly, without using DP bounds."""
    doc = read(f"order_hist/{tag}")
    a = table(tag)
    j = target(a)["rival"]
    n = a["questions"]["n"]
    q = np.ones((3, 1))
    for mult, _, _, blocks in doc["groups"]:
        pool = sorted(
            (
                (level, ((mask >> B) & 1) - ((mask >> j) & 1))
                for level, mask, repeats in blocks
                for _ in range(repeats)
            ),
            reverse=True,
        )
        k = len(pool)
        assert k % 3 == 0
        L = 2 * k // 3
        edge = pool[L - 1][0]
        left = (L - sum(x > edge for x, y in pool)) / sum(x == edge for x, y in pool)
        step = np.zeros((3, 3))
        for x, y in pool:
            h = left if x == edge else float(x > edge)
            step[:, 1 + y] += (1 / k, h / L, (1 - h) / (k - L))
        assert np.allclose(step[0], (2 * step[1] + step[2]) / 3)
        for _ in range(mult):
            q = np.stack([np.convolve(v, w) for v, w in zip(q, step)])
    x = 100 * np.arange(-n, n + 1) / n
    p = q[:, n + 1 :].sum(1)
    f = target(a)["results"]["frequency"]
    assert abs(np.dot((2 / 3, 1 / 3), p[1:]) - float(f["tests"][0]["pair"])) < 1e-11
    assert np.allclose(q.sum(1), 1)
    return x, q, q @ x, p


def figure_margin():
    x, q, mu, p = margin_pmf("mmlu_six")
    fig, ax = plt.subplots(1, 2, figsize=(6.22, 2.42), sharey=True)
    fig.subplots_adjust(left=0.073, right=0.99, bottom=0.206, top=0.765, wspace=0.089)
    for j, b in enumerate(ax):
        b.axvspan(0, 5, color="#e9f4f1", lw=0, zorder=0)
        b.grid(axis="y", color=FROST, lw=0.45)
        b.axvline(0, c=GRAY, lw=0.68)
        b.axvline(mu[0], c=INK, ls=(0, (3, 2)), lw=0.91, zorder=4)
        b.set_xlim(-11, 5)
        b.set_ylim(0, 3.6)
        b.set_xticks([-10, -8, -6, -4, -2, 0, 2, 4])
        b.set_yticks([0, 1, 2, 3])
        b.text(
            0.01,
            1.185,
            ["A   Independent shuffles", "B   One coin for the test"][j],
            transform=b.transAxes,
            ha="left",
            color=INK,
            fontweight="bold",
            fontsize=9.3,
        )
        b.text(
            0.01,
            1.056,
            f"Mistral wins the pair   {100*(p[0] if j==0 else (2*p[1]+p[2])/3):.2f}%",
            transform=b.transAxes,
            ha="left",
            fontsize=8.45,
            color=GRAY,
        )
    a, b = ax
    a.fill_between(x, 100 * q[0], color=BLUE, alpha=0.16)
    a.plot(x, 100 * q[0], color=BLUE, lw=1.55)
    a.set_ylabel("Probability mass (%)")
    a.annotate(
        "Same mean\n−1.58 points",
        xy=(mu[0], 1.97),
        xytext=(-9.8, 2.62),
        fontsize=8.1,
        arrowprops={"arrowstyle": "-", "lw": 0.76, "color": GRAY},
        ha="left",
        va="center",
    )
    for i, weight, col in [(1, 2 / 3, GREEN), (2, 1 / 3, BRICK)]:
        b.fill_between(x, 100 * weight * q[i], color=col, alpha=0.19)
        b.plot(x, 100 * weight * q[i], c=col, lw=1.55)
    b.text(
        -7.85,
        1.47,
        "Tails  ⅓",
        ha="center",
        color=BRICK,
        fontsize=8.2,
        fontweight="bold",
    )
    b.text(
        1.59,
        3.14,
        "Heads  ⅔",
        ha="center",
        color=GREEN,
        fontsize=8.2,
        fontweight="bold",
    )
    fig.text(
        0.536,
        0.021,
        "Accuracy of Mistral Small 24B minus Qwen3 14B (percentage points)",
        ha="center",
        fontsize=8.24,
    )
    pdf("margin", fig)


def tools():
    measurements = []
    for who, label in zip(IDS, MODEL):
        data = [
            read("answer_order/checks/" + who + "_" + part)
            for part in ("core", "common")
        ]
        by = {task: r for m in data for task, r in m["by_task"].items()}
        assert set(by) == set(TASKS)
        rows_all = sum(r["draws"] for r in by.values())
        greedy = sum(r["letters"] for r in by.values())
        mass = sum(r["mass"] * r["draws"] for r in by.values())
        summ = [m["measurement"]["summary"] for m in data]
        assert sum(s["rows"] for s in summ) == rows_all
        measurements.append(
            [
                label,
                score(rows_all, greedy),
                f"{100*mass/rows_all:.2f}",
                sum(r["tied"] for r in by.values()),
                sum(s["anchors"] for s in summ),
                *[
                    sum(m[g] for m in data)
                    for g in ("unpadded_choice_changes", "unpadded_grade_changes")
                ],
            ]
        )
    rows("measurement", measurements)


def sampling():
    lines = []
    for name in TASKS:
        tag = name + "_six"
        budgets = read("partial_power/" + tag)
        n = budgets["n"]
        assert n == table(tag)["questions"]["n"] and budgets["units"] == W
        current = power(tag)["ms24"]
        full = budgets["budgets"][str(n)]
        for law, z in full.items():
            for level, (lo, hi) in z.items():
                a, b = current[law][level]
                assert max(a, lo) <= min(b, hi)
        for stat in ("single", "roster"):
            cells = [LABEL[name], "One" if stat == "single" else "Six"]
            for k in (32, 64, 128, 256, 512, n):
                if k > n:
                    cells.append("---")
                    continue
                z = budgets["budgets"][str(k)]
                assert z["independent"][stat][1] <= W // 20
                cells.append(score(W, F(sum(z["frequency"][stat]), 2), 1))
            lines.append(cells)
    rows("sample", lines)


def hardware():
    display = []
    queries = tokens = 0
    z = read("answer_order/inventory")
    for name, label in zip(IDS, MODEL):
        j = read(f"answer_order/inputs/{name}_core")
        y = read(f"answer_order/inputs/{name}_common")
        for col in ("repo", "revision"):
            assert j["anchors"][col] == y["anchors"][col]
        assert j["label_ids"] == y["label_ids"] and j["n"] + y["n"] == 221064
        queries += j["n"] + y["n"]
        tokens += j["total"] + y["total"]
        for part, v in (("core", j), ("common", y)):
            xc = read(f"answer_order/checks/{name}_{part}")["measurement"]
            assert (
                xc["config"]["tokens"] == v["total"] and xc["config"]["total"] == v["n"]
            )
            assert xc["torch"] == "2.11.0+cu130" and xc["transformers"] == (
                "5.15.0" if name == "gemma412" else "4.57.6"
            )
        display.append(
            [
                label,
                r"\texttt{" + j["anchors"]["repo"] + "}",
                r"\texttt{" + j["anchors"]["revision"][:12] + "}",
                max(j["longest"], y["longest"]),
            ]
        )
    assert queries == 2210640 and tokens == 247736550
    rows("hardware", display)
    rows(
        "corpora",
        [
            [
                LABEL[t],
                r"\texttt{" + z["data"][t]["source"]["repo"].replace("_", r"\_") + "}",
                r"\texttt{" + z["data"][t]["source"]["revision"][:12] + "}",
            ]
            for t in TASKS
        ],
    )


def run(check):
    verify()
    main_table()
    full_table()
    audit_rates()
    sampling()
    figure_margin()
    tools()
    hardware()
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
