"""Build the December 29 working tables only from pinned aggregate results. No model runs."""

# ruff: noqa: E402
from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import json
import os
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SOURCES = {}
os.environ.setdefault("MPLCONFIGDIR", str(HERE / "build/matplotlib"))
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


def read(stem):
    file = ROOT / "results/v4" / (stem + ".json")
    raw = file.read_bytes()
    SOURCES[stem] = sha256(raw).hexdigest()
    return json.loads(raw)


def cv(x):
    return "[" + ", ".join(map(fmt, x["joint"])) + "]"


def pair(x):
    return [fmt(x["mean"]), cv(x)]


def by(x, *keys):
    return [fmt(x[k]["mean"]) for k in keys]


def heading(m, t, first="gsm"):
    return [NAMES[m] if t == first else "", NAMES[t]]


def entries(sets, cards):
    for j, m in enumerate(MODELS):
        if j:
            for s in cards:
                s.append(r"\midrule")
        for t in sets:
            yield m, t


def paths():
    main = []
    absolute = []
    transfer = []
    seeds = []
    n = hits = opposite = strong = 0
    ntransfer = 0
    for m, t in entries(TASKS, [main, absolute, transfer, seeds]):
        original = read("path_values/" + m)
        con = read("path_values/conjunction/" + m)
        assert original["seeds"] == con["seeds"] == [174001, 174002, 174003]
        k = "o37_" + t
        d = original["results"][k]
        f = d["choose"]["effect"]
        y = f["values"]
        b = d["only"]["effect"]["values"]
        assert all(d["choose"]["criteria"].values())
        main.append(
            heading(m, t)
            + [f["n"]]
            + by(y, "first_final", "first_wrong", "next_final")
            + by(b, "first_final")
        )
        refs = con["panels"][k]["slices"]["all"]["events"]
        pos = refs["pred"]["values"]["total"]
        neg = refs["mirror"]["values"]["total"]
        agreed = refs["pred"]["all_checks"]["total"]
        n += 3 * f["n"]
        hits += pos
        opposite += neg
        strong += agreed
        for field, count in (
            ("first_aligned", pos),
            ("first_mirror", neg),
            ("first_aligned_all_checks", agreed),
        ):
            assert abs(y[field]["mean"] * 3 * f["n"] / 100 - count) < 1e-6
        absolute.append(
            heading(m, t)
            + by(y, "forkF_final", "forkL_final", "sym_final")
            + pair(y["first_final"])
            + pair(y["first_wrong"])
            + [pos, neg, agreed]
        )
        new = original["results"]["ms24_" + t]["choose"]
        assert all(new["criteria"].values())
        u = new["effect"]["values"]
        ntransfer += new["effect"]["n"]
        transfer.append(
            heading(m, t)
            + [new["effect"]["n"]]
            + pair(u["first_final"])
            + pair(u["first_wrong"])
            + by(u, "next_final")
            + pair(y["adjusted_final"])
            + pair(b["first_final"])
        )
        seeds.append(
            heading(m, t)
            + [
                fmt(q)
                for h in ("first_final", "first_wrong", "next_final")
                for q in y[h]["fits"]
            ]
        )
    assert (n, hits, opposite, strong, ntransfer) == (5544, 625, 8, 240, 866)
    for title, x in zip(
        ("path", "absolute", "transfer", "pathfits"), (main, absolute, transfer, seeds)
    ):
        table(title, x)


def single():
    main = read("one_operation/pair_3fits_interim")
    alt = read("paired_instructions/pair_3fits_interim")
    assert main["seeds"] == [174001, 174002, 174003]
    assert sum(v["both"] for v in main["stable"].values()) == 43
    assert sum(v["all_six"] for v in main["stable"].values()) == 0
    panels = []
    behavior = []
    scores = []
    guesses = []
    tokens = []
    mass = []
    outcomes = []
    rates = []
    titles = []
    fits = []
    totals = {m: np.zeros(4, int) for m in MODELS}
    for m, t in entries(
        SINGLE, [behavior, scores, guesses, tokens, mass, outcomes, rates, titles, fits]
    ):
        arm = main["results"][m]
        assert len(arm["source"]) == 6 and all(
            v["identical"] for v in arm["source"].values()
        )
        x = arm["tests"][t]
        y = x["primary"]["modes"]
        z = x["primary"]["criteria"]
        assert all(
            z[k]
            for k in ("first_token", "greedy", "mass", "direct_small", "difference")
        )
        work = y["work"]["all"]["values"]
        direct = y["direct"]["all"]["values"]
        n = y["work"]["all"]["n"]
        a = alt["results"][m]
        assert a["anchors"]["seeds"] == [178001, 178002, 178003]
        assert a["anchors"]["anchors"][t] == arm["items"][t]
        arm2 = a["panels"][t]
        assert all(arm2["tests"].values())
        k = arm2["modes"]
        r = k["work"]["all"]["values"]
        s = k["direct"]["all"]["values"]
        panels.append(
            (
                NAMES[m],
                NAMES[t],
                work["F_correct"],
                direct["F_correct"],
                r["F_correct"],
                s["F_correct"],
            )
        )
        counts = x["tallies"]
        h = counts["joint"]
        yes = sum(h["per"])
        no = sum(counts["reverse"]["per"])
        good = sum(counts["all_direct"]["per"])
        totals[m] += np.array([yes, no, h["every"], 3 * n])
        name = heading(m, t, "asdiv")
        score = x["rates"]["values"]
        for label, count in (("joint", yes), ("reverse", no), ("all_direct", good)):
            assert abs(score[label]["mean"] * 3 * n / 100 - count) < 1e-5
        behavior.append(
            name
            + [n]
            + by(work, "F_correct", "F_wrong", "F_last")
            + by(direct, "F_correct")
            + [yes, no]
        )
        scores.append(
            name
            + by(
                score,
                "workF1",
                "workF2",
                "workL1",
                "workL2",
                "directF1",
                "directF2",
                "directL1",
                "directL2",
            )
            + [good, yes, h["every"]]
        )
        guesses.append(
            name
            + sum(
                (
                    pair(v)
                    for v in (
                        work["F_correct"],
                        work["F_wrong"],
                        direct["F_correct"],
                        work["diff_correct"],
                    )
                ),
                [],
            )
        )
        fits.append(
            name
            + [
                fmt(q)
                for v0 in (
                    work["F_correct"],
                    direct["F_correct"],
                    r["F_correct"],
                    s["F_correct"],
                )
                for q in v0["fits"]
            ]
        )
        initial = y["work"]["initial"]
        values = initial["values"]
        tokens.append(
            name
            + [initial["n"]]
            + pair(values["F_one_token"])
            + pair(values["F_bad_one_token"])
            + pair(work["F_lower"])
            + by(work, "F_mass", "F_multiple", "F_other")
        )
        ph = read("reply_bounds/fixed_one_" + m + "_3")["panels"][t]["display"][
            "values"
        ]
        pt = read("reply_bounds/one_" + m + "_3")["panels"][t]["eight"]["values"]
        ref = read("reply_bounds/bootstrap_" + m)["panels"][t]
        assert ph["lower"] == ref["observed"]
        mass.append(
            name
            + by(ph, "event", "independent", "reverse_independent")
            + pair(ph["lower"])
            + by(ph, "upper")
            + pair(pt["lower"])
            + by(pt, "upper")
        )
        outcomes.append(
            name
            + pair(r["F_correct"])
            + pair(r["F_wrong"])
            + pair(s["F_correct"])
            + pair(r["F_relative"])
            + by(r, "diff_F_correct")
        )
        uniq = y["work"]["unique"]
        rates.append(
            name
            + [uniq["n"]]
            + by(uniq["values"], "F_correct")
            + [
                fmt(y[p]["all"]["values"]["F_correct"]["mean"])
                for p in ("explicit", "show", "skip", "verbal")
            ]
        )
        u = read("numerical_headings/" + m + "_1")["panels"][t]["stats"]["values"]
        titles.append(
            name
            + by(
                u,
                "work_answer_C",
                "work_solution_C",
                "work_answer_W",
                "work_solution_W",
                "direct_answer_C",
                "direct_solution_C",
            )
        )
    assert totals["o37"].tolist() == [605, 0, 32, 3765] and totals[
        "qwen3"
    ].tolist() == [100, 0, 4, 3765]
    for title, data in zip(
        (
            "one",
            "fourcells",
            "contrasts",
            "tokens",
            "sampling",
            "paired",
            "prompts",
            "headings",
            "onefits",
        ),
        (behavior, scores, guesses, tokens, mass, outcomes, rates, titles, fits),
    ):
        table(title, data)
    return panels


def students():
    student = []
    student_fit = []
    v = []
    p = []
    g = []
    awards = mirror = 0
    examples = errors = 0
    for m, t in entries(TASKS, [student, student_fit, v, p, g]):
        key = heading(m, t)
        rec = read("inheritance/" + m + "_screen")
        assert rec["seeds"] == [183001]
        panel = rec["panels"][t]
        s = panel["answers"]["values"]
        z = panel["events"]
        absolute = panel["workload"]["values"]

        def count(key):
            return sum(z[key]["per"])

        student.append(
            key
            + by(s, "draft", "draft_error", "right", "error")
            + [count("accepted_aligned"), count("accepted_mirror")]
        )
        student_fit.append(
            key
            + [count("accepted")]
            + pair(s["draft"])
            + pair(s["draft_error"])
            + pair(s["right"])
            + pair(s["error"])
        )
        v.append(
            key
            + [panel["workload"]["n"]]
            + by(
                absolute,
                "F_draft",
                "L_draft",
                "F_yes",
                "L_yes",
                "F_block",
                "L_block",
                "F_capped",
                "L_capped",
            )
            + pair(s["within"])
        )
        awards += count("accepted_aligned")
        mirror += count("accepted_mirror")
        r = read("explanations/" + m + "_whole_all")["panels"][t]
        b = read("explanations/" + m + "_fork_pilot")["panels"][t]
        assert len(r["paired"]["values"]["C_yes"]["fits"]) == 3
        p.append(
            key
            + by(b["paired"]["values"], "C_yes")
            + by(r["paired"]["values"], "C_yes", "C_bad")
            + by(r["reference"]["values"], "F", "L", "solo")
        )
        g.append(
            key
            + pair(b["paired"]["values"]["C_yes"])
            + pair(r["paired"]["values"]["C_yes"])
            + pair(r["paired"]["values"]["C_bad"])
            + [fmt(q) for q in r["paired"]["values"]["C_yes"]["fits"]]
        )
        if t == "gsm":
            h = read("inheritance/pairs/" + m + "_183001")
            assert h["seed"] == 183001 and h["counts"]["presented"] == 973
            assert h["measures"]["selected"]["correct"] == 100
            n = 4 * h["counts"]["retained"]
            bad = h["measures"]["selected"]["draft_bad"] * n / 100
            examples += n
            errors += round(bad)
            assert abs(round(bad) - bad) < 1e-7
    assert (awards, mirror, examples, errors) == (87, 0, 6624, 818)
    for title, body in zip(
        ("student", "stunc", "strate", "prose", "proseunc"),
        (student, student_fit, v, p, g),
    ):
        table(title, body)
    d = []
    cohort = []
    sk = agree = opp = steps = 0
    for t in TASKS:
        q = read("draft_box/o37_all")
        assert q["seeds"] == [180001, 180002, 180003]
        a = q["panels"][t]["hidden"]["values"]
        r = read("draft_box/verified/o37_all")["panels"][t]
        for part in ("main", "later"):
            assert r[part]["tests"]["large"]
        r = r["main"]
        x = r["values"]
        c = {k: sum(v["per"]) for k, v in r["tallies"].items()}
        sk += c["accepted"]
        agree += c["accepted_aligned"]
        opp += c["accepted_mirror"]
        steps += c["all_steps"]
        assert abs(a["C_draft"]["mean"] - x["draft"]["mean"]) < 1e-9
        d.append(
            [NAMES[t]]
            + by(a, "C_draft", "C_yes")
            + by(x, "within", "within_error")
            + [c["accepted"], c["accepted_aligned"]]
        )
        cohort.append(
            [NAMES[t]]
            + pair(a["C_draft"])
            + pair(a["C_yes"])
            + pair(x["within"])
            + pair(x["within_error"])
            + by(a, "supply")
            + [c["stable_aligned"], c["all_steps"]]
        )
    assert (sk, agree, opp, steps) == (2066, 181, 0, 151)
    table("accepted", d)
    table("acceptedci", cohort)


def range_tests():
    other = []
    for m, label in (
        ("o37", "OLMo 7B"),
        ("qwen3", "Qwen 8B"),
        ("gr8", "Granite 8B"),
        ("q314", "Qwen 14B"),
    ):
        rec = read("single_trace/" + m + "_extra")
        assert rec["seeds"] == [176001]
        for i, t in enumerate(TASKS):
            p = rec["panels"][t]
            z = p["gaps"]["values"]
            y = p["whole"]["values"]
            other.append(
                [label if not i else "", NAMES[t]]
                + pair(z["C100_value"])
                + pair(z["C100_wrong"])
                + by(y, "p100", "p0", "p50", "solver_a", "solver_b")
            )
        other.append(r"\midrule")
    table("sft", other[:-1])
    edited = []
    hit = reverse = 0
    for m, t in entries(TASKS, [edited]):
        rec = read("calculation/" + m + "_screen")
        assert rec["seeds"] == [174001]
        p = rec["panels"][t]["operand"]
        n = p["n"]
        s = p["values"]

        def count(k):
            q = s[k]["mean"] * 4 * n / 100
            assert abs(q - round(q)) < 1e-7
            return round(q)

        hit += count("all_values")
        reverse += count("reverse")
        edited.append(
            heading(m, t)
            + [n]
            + pair(s["joint_error"])
            + [count("all_values"), count("reverse")]
        )
    assert (hit, reverse) == (245, 0)
    table("edit", edited)
    control = []
    for t in TASKS:
        row = [NAMES[t]]
        for tag in ("raw", "full"):
            q = read("step_control/math_o37_" + tag + "_1")
            assert q["valid"] and not q["tests"][t]["response"]
            for key in ("J", "K"):
                a = q["tests"][t]["estimates"][key]
                row.extend([fmt(a["point"]), cv(dict(joint=a["simultaneous6"]))])
        control.append(row)
    table("match", control)
    wild = []
    for m in MODELS:
        r = read("wild/" + m + "_log_3s")
        g = r["results"]["all"]
        x = g["contrasts"]["Logged_Draw"]["gap"]
        assert r["n"] == 3 and not x["supported"] and g["n"] == 640
        pilot = read("wild/" + m + "_all_1s")
        test = pilot["results"]["all"]
        pos = test["contrasts"]["Early_Late"]["gap"]["estimate"]
        assert pilot["n"] == 1 and test["n"] == 640
        wild.append(
            [NAMES[m]]
            + [fmt(v) for v in x["each"]]
            + [fmt(x["estimate"]), cv(dict(joint=x["adjusted2"])), fmt(pos)]
        )
    table("wild", wild)


def comparison(panels):
    fig, axes = plt.subplots(1, 2, figsize=(3.3, 2.18), sharey=True)
    fig.subplots_adjust(left=0.228, right=0.968, bottom=0.19, top=0.765, wspace=0.18)
    pos = [5.5, 4.5, 3.5, 1.7, 0.7, -0.3]
    for j, ax in enumerate(axes):
        ax.set(xlim=(-10, 96), ylim=(-0.88, 6.2), xticks=[0, 40, 80], yticks=pos)
        ax.set_title(["Mixed practice", "Matched practice"][j], fontsize=8, pad=4)
        ax.axvline(0, color="#91a5ae", lw=0.8)
        ax.axhline(2.58, color=FAINT, lw=0.8)
        ax.set_yticklabels([a[1] for a in panels], fontsize=7)
        ax.tick_params(axis="both", length=0, pad=1.3)
        ax.spines["left"].set_visible(False)
        for mode, mark, clr in ((1, "s", AMBER), (0, "o", BLUE)):
            for z, item in zip(pos, panels):
                p = item[2 + 2 * j + mode]
                a, b = p["joint"]
                yy = z + (0.105 if mode == 0 else -0.105)
                ax.plot([a, b], [yy, yy], color=clr, lw=1.2, zorder=1)
                ax.plot(
                    p["mean"],
                    yy,
                    mark,
                    color=clr,
                    ms=3.5,
                    mew=0.55,
                    mec="white",
                    zorder=2,
                )
    for y, m in ((0.76, "OLMo"), (0.45, "Qwen")):
        fig.text(
            0.006,
            y,
            m,
            fontsize=6.7,
            fontweight="bold",
            ha="left",
            va="center",
            color=INK,
        )
    legend = [
        Line2D([], [], ls="none", marker=s, color=c, ms=4, label=t)
        for s, c, t in (("o", BLUE, "Every result"), ("s", AMBER, "Final answer only"))
    ]
    fig.legend(
        handles=legend,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.52, 1.01),
        ncol=2,
        fontsize=7.5,
        handletextpad=0.25,
        handlelength=1,
        borderpad=0,
    )
    fig.text(
        0.55, 0.014, "Accuracy contrast (percentage points)", fontsize=7.3, ha="center"
    )
    save("instructions", fig)


def transmission():
    fig = plt.figure(figsize=(3.22, 1.32))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")

    def text(x, y, s, c=INK, w="normal", size=8.0, ha="left"):
        ax.text(x, y, s, color=c, fontsize=size, fontweight=w, ha=ha, va="center")

    text(0.008, 0.93, "Teachers", BLUE, "bold")
    text(0.252, 0.93, "Different credit on a tied subtotal", w="bold", size=7.9)
    ax.plot([0.128, 0.128], [0.69, 0.83], color=GRAY, lw=0.9)
    text(0.008, 0.62, "Filter", TEAL, "bold")
    box(ax, 0.235, 0.475, 0.745, 0.281, SEA)
    text(0.253, 0.664, "Keep each question only if both teachers", size=7.55)
    text(0.253, 0.548, "end correctly in both display orders.", size=7.55)
    ax.plot([0.128, 0.128], [0.32, 0.53], color=GRAY, lw=0.9)
    text(0.008, 0.248, "Students", AMBER, "bold")
    text(0.252, 0.248, "Fresh model per teacher", w="bold")
    text(0.252, 0.094, "Learn every token of its accepted replies.", size=7.6)
    save("transfer", fig)


def run(check):
    paths()
    comparison(single())
    students()
    range_tests()
    transmission()
    schematic()
    manifest = dict(
        aggregate_files=SOURCES,
        outputs={k: sha256(v).hexdigest() for k, v in OUT.items()},
    )
    OUT["evidence.json"] = (
        json.dumps(manifest, sort_keys=True, indent=2) + "\n"
    ).encode()
    for file, blob in OUT.items():
        dest = HERE / file
        if check:
            assert dest.read_bytes() == blob, file
        else:
            dest.parent.mkdir(exist_ok=True, parents=True)
            dest.write_bytes(blob)
    print(len(SOURCES), "source files and", len(OUT) - 1, "tables and figures")


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("--check", action="store_true")
    run(**vars(cli.parse_args()))
