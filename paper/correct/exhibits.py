"""Regenerate the manuscript's vector graphics and result rows from public aggregates."""

import hashlib
import json
from pathlib import Path
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

H = Path(__file__).resolve().parent
ROOT = H.parents[1]
T = H / "tables"
T.mkdir(exist_ok=True)
(H / "figures").mkdir(exist_ok=True)
hashes = {}


def read(p):
    b = (ROOT / p).read_bytes()
    hashes[p] = hashlib.sha256(b).hexdigest()
    return b.decode()


def data(p):
    return json.loads(read("results/v4/" + p + ".json"))


def write(name, rows):
    (T / (name + ".tex")).write_text(
        "".join(" & ".join(row) + r" \\" + "\n" for row in rows)
    )


def f(x):
    return "$%.2f$" % x


def interval(x):
    return "$[%.2f,%.2f]$" % tuple(x)


for name in (
    "heading",
    "hd_scores",
    "hd_effect",
    "main",
    "scale",
    "training",
    "practical",
    "exchange",
    "transfer",
    "events",
):
    (T / (name + ".tex")).write_text(read(f"paper/branch/tables/{name}.tex"))
read("paper/branch/tables/hd_switch.tex")
paired = json.loads(read("paper/correct/paired.json"))
repeat = json.loads(read("paper/correct/repeat.json"))

models = dict(qwen3="Qwen", o37="OLMo")
tasks = dict(bird="BIRD", spider="Spider", apps="APPS")
colors = ["#006D70", "#B44516"]
mpl.rcParams.update(
    {
        "pdf.fonttype": 42,
        "font.size": 9,
        "axes.linewidth": 0.65,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.edgecolor": "#afbac1",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "text.color": "#142a3a",
        "axes.labelcolor": "#142a3a",
        "xtick.color": "#263c47",
        "ytick.color": "#263c47",
    }
)


def save(fig, name):
    fig.savefig(
        H / "figures" / (name + ".pdf"),
        metadata={"CreationDate": None, "ModDate": None},
    )
    plt.close(fig)


fig, axs = plt.subplots(1, 3, figsize=(6.7, 2.23), sharey=True)
fig.subplots_adjust(left=0.098, right=0.99, top=0.86, bottom=0.257, wspace=0.13)
boundary, details, sweep = [], [], []
for ax, (t, task) in zip(axs, tasks.items()):
    ax.set(ylim=(-85, 94), yticks=[-75, -50, -25, 0, 25, 50, 75], xlim=(3.74, 8.26))
    ax.set_xticks(range(4, 9), ["½", "⅝", "¾", "⅞", "1"])
    ax.axvline(6, color="#697885", linestyle=(0, (2, 2)), lw=0.9)
    ax.axhline(0, color="#697885", lw=0.8)
    ax.grid(axis="y", color="#d5dce0", lw=0.4)
    ax.set_title(task, fontsize=10, weight="bold", pad=3)
    for j, (m, model) in enumerate(models.items()):
        d = data(f"prefix_link/{t}_{m}_3s_grid")
        v = d["results"][d["primary_grade"]]["levels"]
        s = [v[str(k)]["gap"] for k in range(4, 9)]
        x = np.arange(4, 9)
        y = np.array([a["point"] for a in s])
        assert np.all(np.diff(y) > 0) and y[1] < 0 < y[3]
        ax.plot(x, y, ["-o", "--s"][j], lw=1.45, ms=4.1, label=model, color=colors[j])
        sweep.append([task, model] + [f(a) for a in y])
        v = data(f"moving_boundary/{t}_{m}")
        z = v["contrasts"]
        row = [task, model]
        for k in ("low", "high"):
            a = z[k]["gap"]
            row += [f(a["point"]), interval(a["adjusted"])]
            b = v["matched_differences"][k]["gap"]
            details.append(
                [task, model, k]
                + [f(z[k][i]["point"]) for i in ("tag_gap", "favored", "other")]
                + [f(v["absolute"][h + k]["success"]["point"]) for h in "FL"]
                + [f(b["point"]), interval(b["ci90"])]
            )
        row += [f(min(z["high"]["gap"]["per_seed"]))]
        boundary.append(row)
axs[0].set_ylabel("Order contrast C (pp)", labelpad=2)
fig.text(
    0.098, 0.045, "Share of each program’s credit after its own tag (ρ)", fontsize=8.4
)
axs[-1].legend(
    loc="lower right",
    frameon=False,
    fontsize=8,
    handlelength=2.1,
    handletextpad=0.45,
    borderpad=0.05,
)
save(fig, "crossover")
write("boundary", boundary)
write("forced", details)
write("grid", sweep)

teachers = []
d = data("award/endorsement")
for t, task in (("gsm", "GSM8K"), ("bird", "BIRD")):
    for m, model in (("ms24", "Mistral"), ("o332", "OLMo")):
        v = d["panels"][t][m]["aggregate"]["metrics"]
        vv = [
            v[k]["pp"]
            for k in (
                "correct_endorsed",
                "wrong_endorsed",
                "no_advice",
                "endorsement_among_accepted",
                "effect",
            )
        ]
        assert abs(vv[0] / (vv[0] + vv[1]) * 100 - vv[3]) < 1e-6
        teachers.append(
            [task, model] + list(map(f, vv)) + [interval(v["effect"]["adjusted"])]
        )
write("teachers", teachers)
student, contrasts, arms, extra, seed, utility, repeats, splits, taskrows = (
    [] for _ in range(9)
)
fig, axs = plt.subplots(1, 2, figsize=(6.7, 2.05))
fig.subplots_adjust(left=0.09, right=0.99, bottom=0.265, top=0.85, wspace=0.34)
for j, (m, model) in enumerate(models.items()):
    for src, policies in [
        ("tie", ["follow", "oppose", "mixed", "sharedfollow", "sharedoppose"]),
        ("o332", ["keep", "redraw", "remove", "base"]),
    ]:
        d = data(f"award/suggest-{m}-{src}")
        for k, h in d["contrasts"].items():
            p = h["primary"]
            name = {
                "main": ("Follow $-$ Oppose" if src == "tie" else "Keep $-$ Redraw"),
                "removal": "Keep $-$ Remove",
                "residual": "Equalized",
                "attenuation": "Reduction",
            }[k]
            contrasts.append(
                [model, name]
                + list(map(f, p["by_task"]))
                + [
                    f(p["pp"]),
                    interval(p["adjusted"]),
                    interval(p["questions95"]),
                    interval(p["seed95"]),
                ]
            )
            seed.append([model, name] + list(map(f, p["by_seed"])))
            if k == "main":
                a = h["secondary_pp"]
                extra.append(
                    [model, name]
                    + [
                        f(a[q])
                        for q in (
                            "full_trace",
                            "original_matched",
                            "para",
                            "bad_correct",
                            "good_correct",
                            "no_correct",
                        )
                    ]
                )
        for pol in policies:
            r = d["absolute_rates_pct"][pol]["macro"]
            a = r["hidden"]
            name = pol.capitalize()
            if pol.startswith("shared"):
                name = "Eq.\\ " + pol[6:].capitalize()
            arms.append(
                [model, name]
                + [
                    f(a[q])
                    for q in (
                        "bad_wrong",
                        "good_wrong",
                        "primary",
                        "bad_wrong_trace",
                        "bad_correct",
                        "good_correct",
                        "no_correct",
                        "random_accuracy",
                    )
                ]
            )
            utility.append(
                [model, name]
                + [
                    f(r["sample"][q])
                    for q in (
                        "fair_correct",
                        "fair_relaxed",
                        "fair_valid",
                        "none_correct",
                        "solo_correct",
                    )
                ]
            )
            if src == "o332" and pol != "base":
                student.append(
                    [model, name]
                    + [
                        f(a[q])
                        for q in (
                            "bad_wrong",
                            "good_wrong",
                            "primary",
                            "bad_correct",
                            "good_correct",
                            "random_accuracy",
                        )
                    ]
                )
                for t, task in (
                    ("gsm", "GSM8K"),
                    ("svamp", "SVAMP"),
                    ("tab", "TabMWP"),
                ):
                    a = d["absolute_rates_pct"][pol][t]["hidden"]
                    taskrows.append(
                        [model, task, name]
                        + [
                            f(a[q])
                            for q in (
                                "bad_wrong",
                                "good_wrong",
                                "primary",
                                "bad_correct",
                                "good_correct",
                                "random_accuracy",
                            )
                        ]
                    )
    canonical = json.dumps(
        d, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode()
    assert paired[m]["report"] == hashlib.sha256(canonical).hexdigest()
    a = paired[m]["conflicts"]
    assert (
        abs(
            a["bad_accuracy"]["pp"]
            + d["contrasts"]["main"]["secondary_pp"]["bad_correct"]
        )
        < 1e-8
    )
    for i, k in enumerate(["bad_accuracy", "good_accuracy", "fair_accuracy"]):
        e = a[k]
        y = 2 - i + (0.118 if j == 0 else -0.118)
        axs[0].errorbar(
            e["pp"],
            y,
            xerr=np.abs(np.array(e["ci95"])[:, None] - e["pp"]),
            fmt=["o", "s"][j],
            ms=4.5,
            color=colors[j],
            lw=1.35,
            capsize=2.5,
        )
    x = np.linspace(0, 1, 101)
    axs[1].plot(
        x * 100,
        (1 - x) * a["bad_accuracy"]["pp"] + x * a["good_accuracy"]["pp"],
        ["-", "--"][j],
        lw=1.7,
        color=colors[j],
        label=model,
    )
    for k in ["advice", "none", "sample"]:
        rr = repeat[m][k]
        repeats.append(
            [model, k]
            + list(map(f, rr["values"]))
            + [interval([min(rr["omit_one"]), max(rr["omit_one"])])]
        )
    d = data("split-credit/result-" + m)
    for k in ("logged", "split", "rest", "full"):
        a = d["absolute"][k]
        splits.append(
            [model, k.title()]
            + [f(a[q]["pp"]) for q in ["first", "last", "avg"]]
            + [f(d["gap"][k]["pp"]), str(a["capped"])]
        )
for ax in axs:
    ax.grid(color="#d5dce0", lw=0.5)
    ax.set_axisbelow(True)
axs[0].axvline(0, color="#697885", lw=0.8)
axs[0].set(
    ylim=(-0.47, 2.47),
    yticks=[0, 1, 2],
    yticklabels=["50:50", "Right", "Wrong"],
    xticks=[-15, -10, -5, 0, 5, 10, 15],
    xlim=(-16.5, 16.5),
)
axs[0].set_title("Advice at evaluation", fontsize=10, weight="bold")
axs[0].set_xlabel("Redraw − Keep accuracy (pp)")
axs[1].axhline(0, color="#697885", lw=0.8)
axs[1].set(
    xticks=[0, 25, 50, 75, 100],
    xlim=(-1, 101),
    yticks=[-10, -5, 0, 5, 10],
    ylim=(-12, 12),
)
axs[1].set_title("Redraw − Keep accuracy (pp)", fontsize=10, weight="bold")
axs[1].set_xlabel("Probability advice is right (%)")


axs[1].legend(
    handles=[
        Line2D(
            [0],
            [0],
            color=colors[i],
            ls=["-", "--"][i],
            marker=["o", "s"][i],
            ms=4,
            label=n,
        )
        for i, n in enumerate(models.values())
    ],
    loc="lower left",
    fontsize=8,
    frameon=False,
    borderpad=0.15,
)
save(fig, "reliability")
for name, rows in [
    ("student", student),
    ("contrasts", contrasts),
    ("arms", arms),
    ("extra", extra),
    ("seeds", seed),
    ("utility", utility),
    ("repeats", repeats),
    ("splits", splits),
    ("taskrows", taskrows),
]:
    write(name, rows)
for folder, name in [
    ("extensions/training", "observed"),
    ("calculation/tables", "path"),
]:
    (T / (name + ".tex")).write_text(read(f"paper/{folder}/{name}.tex"))
language = []
for code, label in [
    ("ms24", "Mistral Small 24B"),
    ("o332", "OLMo 3.1 32B"),
    ("q314", "Qwen3-14B"),
    ("phi14", "Phi-4 14B"),
]:
    cells = data(f"award/language-{code}")["absolute_pct"]
    language.append(
        [label]
        + [
            f(np.mean([a["conditions"][k]["effect"] for a in cells.values()]))
            for k in ["original", "paraphrase", "mention", "attributed", "negated"]
        ]
    )
write("language", language)
draws = []
for s, row in data("award/suggest-draws-o332").items():
    a, b = [row[k]["counts"] for k in ("keep", "redraw")]
    assert a["used"] == b["used"]
    draws.append(
        [
            s,
            str(a["accepted"]),
            str(a["used"]),
            f(a["right_before"] * 100 / a["screened"]),
            f(a["right_exposed"] * 100 / a["used"]),
            f(b["right_exposed"] * 100 / b["used"]),
        ]
    )
write("draws", draws)
paired_rows = []
for m, model in models.items():
    for k, label in [
        ("bad_accuracy", "Wrong advice"),
        ("good_accuracy", "Right advice"),
        ("fair_accuracy", "Even mixture"),
        ("corrected", "Corrected"),
        ("regressed", "Introduced"),
        ("bad_net_targeted", "Net specific error"),
        ("bad_net_trace", "Net full trace"),
        ("crossing_pct", "Break-even (\\%)"),
    ]:
        e = paired[m]["conflicts"][k]
        paired_rows.append([model, label, f(e["pp"]), interval(e["ci95"])])
write("paired", paired_rows)
for name in [
    "award/absence.json",
    "award/replacement.json",
    "award/TEACHER_REPLAY.md",
    "late-choices/README.md",
]:
    read("results/v4/" + name)
gradient_rows = []
for src in ("python", "sql"):
    for code, label in models.items():

        def gradient(seed, stage):
            return data(f"signals/{src}_{code}_sym_{seed}_{stage}")["gradients"]

        init = [gradient(i, "initial") for i in range(142701, 142704)]
        end = gradient(142701, "final")
        for d in init:
            for k in ("first", "later", "next"):
                assert (
                    abs(d[k]["net"] / d[k]["sum_tie_norm"] - d[k]["alignment"]) < 1e-7
                )
            assert d["first"]["alignment"] > d["later"]["alignment"]
        gradient_rows.append(
            ["SQL" if src == "sql" else "Python", label]
            + [
                "%.3f" % np.mean([d[k]["alignment"] for d in init])
                for k in ("first", "next", "later")
            ]
            + [
                f(np.mean([d["first"]["net"] / d["later"]["net"] for d in init])),
                f(end["first"]["net"] / end["later"]["net"]),
            ]
        )
write("gradients", gradient_rows)
(H / "inputs.json").write_text(json.dumps(hashes, sort_keys=True, indent=2) + "\n")
