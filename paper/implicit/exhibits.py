"""Rebuild manuscript tables and graphics from aggregate public reports."""

from pathlib import Path
from io import BytesIO
import hashlib
import json
import os
import sys
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
os.chdir(HERE)
BASE = HERE.parents[1]
DARK = "#192735"
TEAL = "#00766F"
RUST = "#AE3C1A"
GRAY = "#435567"
LIGHT = "#CCD6DF"
SOURCES = {}
ART = {}
TABLES = {}
CHECK = "--check" in sys.argv
plt.rcParams.update(
    {
        "font.size": 8.4,
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "text.color": DARK,
        "xtick.color": GRAY,
        "ytick.color": DARK,
        "axes.labelcolor": GRAY,
        "axes.titlecolor": DARK,
        "axes.linewidth": 0.6,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def h(x):
    return hashlib.sha256(x).hexdigest()


def grab(path):
    blob = (BASE / path).read_bytes()
    SOURCES[path] = h(blob)
    return json.loads(blob)


def v4(path):
    return grab("results/v4/" + path + ".json")


def save(name, blob):
    p = HERE / name
    if CHECK:
        assert p.read_bytes() == blob, f"Stale paper output {name}"
    else:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(blob)
    ART[name] = h(blob)


def row(name, *fields):
    TABLES.setdefault(name, []).append(" & ".join(map(str, fields)) + r" \\")


def line(name):
    TABLES.setdefault(name, []).append(r"\midrule")


def num(z, d=2):
    return "$" + f"{z:.{d}f}" + "$"


def ci(x, kind="ci95", d=2):
    a, b = x[kind]
    return "$" + f"{x['point']:.{d}f}\\,[{a:.{d}f},{b:.{d}f}]$"


def out(fig, name):
    buf = BytesIO()
    fig.savefig(
        buf, format="pdf", metadata={"CreationDate": None, "ModDate": None, "Creator": "Matplotlib"}
    )
    plt.close(fig)
    save(f"figures/{name}.pdf", buf.getvalue())


ARMS = ["released", "random", "tie_aware", "reversed"]
POLICY = ["Released", "Random", "Soft", "Reversed"]


def report(name):
    return v4(f"hidden/{name}")


def opensides(ax):
    for edge in ax.spines.values():
        edge.set_visible(False)
    ax.tick_params(length=0, pad=3)


def split_fig(x):
    fig = plt.figure(figsize=(3.23, 1.48))
    ax = fig.add_axes([0.346, 0.27, 0.486, 0.65])
    opensides(ax)
    ax.axvline(0, color=GRAY, lw=0.8)
    ax.set(ylim=(-0.45, 2.45), xlim=(-8, 8), xticks=[-6, -3, 0, 3, 6], yticks=[])
    for v, lbl, color, y in [
        ("better_first", "Earlier better", TEAL, 2),
        ("better_last", "Later better", RUST, 1),
        ("overall", "Pooled", DARK, 0),
    ]:
        val = x["effect"][v]["reward_win"]
        where = val["point"]
        lo, hi = val["ci95" if not y else "ci975"]
        ax.hlines(y, -8, 8, color=LIGHT, lw=0.6)
        ax.plot([lo, hi], [y] * 2, color=color, lw=1.5)
        ax.plot(where, y, color=color, marker=["D", "s", "o"][y], ms=5)
        ax.text(-8.75, y, lbl, ha="right", va="center", color=color, weight="medium")
        ax.text(
            8.25,
            y,
            f"{where:+.2f}".replace("-", "−"),
            ha="left",
            va="center",
            weight="bold",
            color=color,
        )
    fig.text(0.5, 0.914, "Preference accuracy on strict test pairs", ha="center", weight="bold")
    fig.text(0.5, 0.02, "Released − Reversed  (percentage points)", color=GRAY, ha="center", size=8.3)
    out(fig, "split")


def sources_fig(core):
    ix = np.argsort(-np.asarray(core["exposure"]))
    labels = np.asarray(core["roster"])[ix]
    fig = plt.figure(figsize=(6.71, 3.53))
    y = np.arange(len(labels))
    configs = [
        (0.242, 0.184, 1.08, [-1, 0, 1], "Tie credit", "Training exposure", core["exposure"], DARK),
        (
            0.49,
            0.228,
            12,
            [-10, -5, 0, 5, 10],
            "Paired change",
            "Released − Reversed",
            core["main"]["score"],
            TEAL,
        ),
        (
            0.787,
            0.201,
            42,
            [-40, -20, 0, 20, 40],
            "Single adaptation",
            "Released − SFT",
            core["comparisons"]["released"]["score"],
            RUST,
        ),
    ]
    for i, (x0, width, w, xt, title, sub, values, color) in enumerate(configs):
        ax = fig.add_axes([x0, 0.086, width, 0.774])
        opensides(ax)
        ax.set(xlim=(-w, w), ylim=(15.55, -0.55), xticks=xt, yticks=y)
        ax.set_yticklabels(labels if i == 0 else [""] * len(labels), size=8.5)
        ax.hlines(y, -w, w, lw=0.5, color=LIGHT)
        ax.axvline(0, color=GRAY, lw=0.72)
        v = np.asarray(values)[ix]
        if i == 1:
            lo, hi = np.asarray(core["ci95"]["score"])[ix].T
            ax.hlines(y, lo, hi, lw=1.35, color=color)
        ax.plot(
            v, y, linestyle="none", marker=["D", "o", "s"][i], color=color, ms=4.4 if i == 1 else 3.9
        )
        fig.text(x0 + width / 2, 0.947, title, ha="center", weight="bold", color=color, size=9.3)
        fig.text(x0 + width / 2, 0.888, sub, ha="center", color=GRAY, size=8.1)
        if i > 0:
            n = core["main"]["correct"] if i == 1 else core["comparisons"]["released"]["correct"]
            fig.text(
                x0 + width / 2,
                0.008,
                f"{int(n)}/120 relations",
                ha="center",
                color=color,
                size=8.4,
                weight="bold",
            )
    fig.text(0.208, 0.947, "Generator", ha="right", weight="bold", size=9.3)
    fig.text(0.208, 0.888, "In credit order", ha="right", color=GRAY, size=8.1)
    out(fig, "sources")


def curve_fig(thr):
    fig = plt.figure(figsize=(3.24, 2.12))
    ax = fig.add_axes([0.12, 0.208, 0.85, 0.748])
    opensides(ax)
    ax.set(xlim=(0, 2), ylim=(-0.5, 7.2), xticks=(0, 0.5, 1, 1.5, 2), yticks=(0, 2, 4, 6))
    ax.set_xticklabels(["0", "0.5", "1", "1.5", "2"])
    ax.grid(axis="y", color=LIGHT, lw=0.68)
    ax.axvline(1, color=GRAY, zorder=1, linestyle=":", lw=0.9)
    for key, color, linestyle in [("sequence", TEAL, "-"), ("normalized", RUST, "--")]:
        c = thr["strict"][key]["curve"]
        ax.plot(c["alpha"], c["net"], color=color, lw=1.35, ls=linestyle)
        ax.plot(1, c["net"][100], "o" if key == "sequence" else "s", color=color, ms=4.5)
    ax.text(0.08, 5.85, "Sequence", color=TEAL, weight="bold")
    ax.text(1.22, 5.85, "Per token", color=RUST, weight="bold")
    ax.set_ylabel("Earlier wins (pp)", labelpad=1.5)
    ax.set_xlabel("Reference multiplier", labelpad=2)
    out(fig, "threshold")


def panels():
    hidden = v4("hidden_preference")
    original = grab("results/oral/e15_zephyr_h4_dpo/summary.json")
    grab("results/oral/e12_dataset_audit/summary.json")
    report("source_alignment")
    report("training_sources")
    for name, k in zip(POLICY, ARMS):

        def mean_entry(bank, metric):
            return num(hidden["results"][bank]["all"]["means"][k][metric])

        row(
            "rates",
            name,
            *[
                mean_entry(panel, metric)
                for panel in ("ties", "strict")
                for metric in ("raw_win", "reward_win")
            ],
        )
    panel = original["paired_contrasts"]["h4_released_minus_h4_reversed"]
    for k, label in [
        ("t270_sum_margin_diff", "Sum, nats"),
        ("t270_mean_margin_diff", "Mean, nats"),
        ("t270_win_diff_pp", "Sequence wins"),
        ("strict1728_acc_diff_pp", "Strict accuracy"),
        ("p1_562_sum_margin_diff", "Rebuilt sum"),
        ("p1_562_mean_margin_diff", "Rebuilt mean"),
        ("rb2_acc_diff_pp", "RB2 accuracy"),
        ("rb2_dpos_diff_pp", "RB2 position"),
        ("arena_ties_dpos_diff_pp", "Arena position"),
        ("ifeval_strict_diff_pp", "IFEval (local)"),
    ]:
        d = panel[k]
        row(
            "original",
            label,
            d["n_items"],
            ci(d, d=3 if "mean" in k else 2),
            *[num(t, 3 if "mean" in k else 2) for t in d["per_seed"]],
        )
    for panel, tag in [("ties", "Tied"), ("strict", "Strict"), ("related", "Rebuilt")]:
        for sub, desc in [
            ("all", "all"),
            ("unclipped", "no clip"),
            ("outside_tie_prompts", "other prompts"),
        ]:
            if sub not in hidden["results"][panel]:
                continue
            z = hidden["results"][panel][sub]
            row(
                "treat",
                tag + ", " + desc,
                z["rows"],
                *[ci(z["contrast"][key]) for key in ("raw_win", "reward_win", "norm_win")],
            )
    src = report("source_effect")["records"]["strict"]
    uq = src["unique"]
    split_fig(uq)
    for label, arm in zip(POLICY, ARMS):
        f, b = uq["accuracy"][arm]
        row("accuracy", label, num(f), num(b), num((f * uq["n_early"] + b * uq["n_late"]) / 1687))
    for name, metric in [
        ("Reward wins", "reward_win"),
        ("Raw wins", "raw_win"),
        ("Mean reward wins", "norm_win"),
        ("Mean probability", "probability"),
    ]:
        row(
            "metrics",
            name,
            *[ci(uq["effect"][k][metric]) for k in ("better_first", "better_last", "balanced_early")],
        )
    for key, label in [
        ("first_match", "First match"),
        ("unique", "Unique"),
        ("no_overlap", "New prompts"),
        ("anonymous", "Names absent"),
        ("one_point", "Gap 1"),
        ("wider", "Gap above 1"),
        ("comparable", "Matched length"),
        ("unclipped", "No clipping"),
        ("conservative", "Intersection"),
    ]:
        d = src[key]

        def val(k):
            v = d["effect"][k]
            return v["reward_win"]["point"] if isinstance(v, dict) else v

        f, b = val("better_first"), val("better_last")
        row("filters", label, d["n_early"], d["n_late"], num(f), num(b), num(0.5 * (f - b)))
    for i in range(3):
        val = uq["flips"]
        row(
            "counts",
            hidden["seeds"][i],
            *[val[s][d][i] for s in ("early", "late") for d in ("to_correct", "to_incorrect")],
            *[
                num(uq["effect"][k]["reward_win"]["per_seed"][i])
                for k in ("better_first", "better_last", "overall", "balanced_early")
            ],
        )
    thresholds = report("thresholds")["panels"]
    curve_fig(thresholds)
    keys = [
        ("unique", "Strict"),
        ("better_early", "Better earlier"),
        ("better_late", "Better later"),
        ("large", "Large exposure gap"),
        ("small", "Small exposure gap"),
        ("unclipped", "Unclipped"),
        ("similar", "Matched length"),
        ("conservative", "Intersection"),
    ]
    for k, title in keys:
        p = thresholds["strict"]
        v = p["sequence"]["metrics"]["toward_" + k]
        row(
            "toward",
            title,
            v["groups"],
            ci(v),
            ci(p["normalized"]["metrics"]["toward_" + k]),
            ci(p["sequence"]["metrics"]["margin_" + k]),
        )


def ranking():
    ranks = report("source_rank")["results"]
    core = ranks["core"]
    sources_fig(core)
    comp = core["comparisons"]
    for name, k in [
        ("Released $-$ Reversed", "all"),
        ("Released $-$ Soft", "released_minus_tie_aware"),
        ("Soft $-$ Reversed", "tie_aware_minus_reversed"),
        ("Random $-$ Soft", "random_minus_tie_aware"),
        ("Released $-$ SFT", "released"),
        ("Reversed $-$ SFT", "reversed"),
        ("Zephyr $-$ SFT", "official"),
    ]:
        row("baseline", name, int(comp[k]["correct"]))
    for k, title in [
        ("all", "Paired"),
        ("seed0", "Seed 131601"),
        ("seed1", "Seed 131602"),
        ("seed2", "Seed 131603"),
        ("sign", "Sign of movement"),
        ("norm", "Per token"),
        ("unclipped", "No clipping"),
        ("clean", "Unclipped, no names"),
        ("conservative", "Intersection"),
        ("log_length", "Log length"),
        ("labels", "Label"),
        ("random", "Random $-$ SFT"),
        ("tie_aware", "Soft $-$ SFT"),
        ("random_minus_tie_aware", "Random $-$ Soft"),
        ("released_minus_tie_aware", "Released $-$ Soft"),
        ("tie_aware_minus_reversed", "Soft $-$ Reversed"),
        ("released", "Released $-$ SFT"),
        ("reversed", "Reversed $-$ SFT"),
        ("official", "Zephyr $-$ SFT"),
        ("ties", "Test ties"),
        ("all17", "17 generators"),
    ]:
        val = (
            ranks["tied"]["main"] if k == "ties" else ranks["all"]["main"] if k == "all17" else comp[k]
        )
        assert val["connected"]
        row(
            "rank",
            title,
            val["n"],
            f"{val['correct']:g}/{val['pairs']}",
            num(val["tau"], 3),
            num(val["raw"]),
            num(val["observed"]),
            num(100 * val["fraction"]),
        )
    for name, k in zip(POLICY, ARMS):
        row(
            "same", name, *[f"{comp[f'{k}_{a}_{b}']['correct']:g}" for a, b in [(0, 1), (0, 2), (1, 2)]]
        )
    for i in np.argsort(-np.array(core["exposure"])):
        name = core["roster"][i]
        ran = core["ci95"]["order"][i]
        obs = core["ci95"]["score"][i]
        row(
            "detail",
            name,
            core["count"][i],
            num(core["exposure"][i], 3),
            ci({"point": core["main"]["score"][i], "ci95": obs}),
            int(core["main"]["order"][i]),
            f"[{ran[0]:g},{ran[1]:g}]",
            int(comp["released"]["order"][i]),
            int(comp["official"]["order"][i]),
        )


def writing():
    report("end_marker")
    orig = report("generation")
    alt = report("generation_sensitivity")
    for label, k in zip(POLICY, ARMS):
        v = orig["arms"][k]
        row(
            "writing",
            label,
            num(v["length"], 1),
            num(100 * v["near_cap"] / 768, 1),
            num(100 * v["strict"]),
            v["changed_grades"],
        )
    for title, d in [
        ("Full", orig["contrasts"]["identify_all"]),
        ("Matched", alt["stats"]["equal_length"]),
        ("First 128", alt["stats"]["cap128"]),
        ("Both pass", alt["stats"]["both_pass"]),
        ("Far from limit", alt["stats"]["neither_near"]),
    ]:
        row("writingtest", title, d["n"], ci(d))
    for k in [
        "cap8",
        "cap16",
        "cap32",
        "cap64",
        "cap128",
        "cap256",
        "equal_length",
        "exact128",
        "neither_near",
        "one_near",
        "both_near",
        "both_pass",
        "repetition4",
        "repetition16",
        "strict_switch",
    ]:
        d = alt["stats"][k]
        row(
            "length",
            " ".join(k.split("_")).capitalize(),
            d["n"],
            d["groups"],
            ci(d),
            *[num(z) for z in d["per_seed"]],
        )
    lex = report("lexical_h4")
    for k in ["strict", "ties"]:
        p = lex["panels"][k]
        for t, name in [
            ("lexical", "Text"),
            ("length", "Length"),
            ("exposure", "Exposure"),
            ("order", "Raw order"),
        ]:
            rd = p["concordance"][t]
            row(
                "predict",
                k.capitalize(),
                name,
                rd["total"],
                rd["changes"],
                num(100 * rd["rate"]),
                ci(p["contrasts"][t]),
            )
    for k, title in [("cap128", "Matched to 128"), ("equal_length", "Matched to shorter")]:
        assert alt["stats"][k]["n"] == 768


def forecasts():
    report("graphs")
    lock = report("graph_forecast")
    data = report("graph_test/zs_archive_3")
    assert data["lock"] == SOURCES["results/v4/hidden/graph_forecast.json"]
    for k, title in [
        ("zero", "No effect"),
        ("exposure", "Tie exposure"),
        ("degree", "Net per appearance"),
        ("linear", "Linear"),
        ("graph", "Nonlinear"),
        ("ridge001", "Ridge 0.01"),
        ("ridge10", "Ridge 10"),
        ("ridge100", "Ridge 100"),
        ("cal_exposure", "Scaled exposure"),
        ("cal_degree", "Scaled per appearance"),
        ("cal_linear", "Scaled linear"),
        ("cal_graph", "Scaled nonlinear"),
    ]:
        fields = []
        for task in ("strict", "ties"):
            z = data["panels"][task]["metrics"][k]
            fields.extend([num(z["mae"], 3), num(z["sign"], 1), num(z["example"], 3)])
        scale = lock["slopes"][k[4:]] if k.startswith("cal_") else 1.0
        row("flow", title, num(scale, 3), *fields)


def versions():
    v4("history/files")
    v4("history/weights")
    v4("history/overlap")
    raw = v4("history/negative_panel")
    pol = v4("history/policy")
    bal = v4("history/balance")
    for k, text in [("oct24_train", "October"), ("current_train", "Revised")]:
        z = raw["finite"][k]
        for name, desc in [
            ("observed", "Recorded"),
            ("uniform", "Uniform"),
            ("grade_matched", "Same grade"),
            ("historical", "Restart seed"),
        ]:
            if k == "oct24_train" and name == "historical":
                continue
            x = z["negative"][name]
            row(
                "negative",
                text,
                desc,
                num(x["tie_pct"]),
                num(x["score"], 3),
                num(x["mean_chars"], 0),
                *(num(x["shares"][n] * 100) for n in ("alpaca-7b", "wizardlm-7b")),
                num(x["tv_uniform"], 3),
            )
        if k == "oct24_train":
            line("negative")
    for k, label in [("strict", "Strict"), ("ties", "Tied"), ("related", "Rebuilt")]:
        x = pol["panels"][k]
        by = x["counts"]
        g = bal["panels"][k]["found"]
        a = g["generators"]["estimate"]["public"]
        row(
            "versions",
            label,
            *[
                s
                for b in ("seen", "absent")
                for s in (by[b]["n"], num(by[b]["public"]["reward"]["point"]))
            ],
            ci(x["differences"]["seen_minus_absent"]["public"]["reward"], d=1),
            num(g["standardized"]["estimate"]["public"]["value"], 1),
            ci(dict(a, point=a["value"]), d=1),
        )


def external():
    v4("hidden/generation_lock")
    enrollment = v4("hidden/external_lock")
    pop = v4("hidden/external_3s_controls")["frames"]
    rank = v4("order/zs/rank_3s_ctrl")["panels"]
    lexical = v4("hidden/lexical_external")["panels"]
    graph = v4("hidden/graph_test/zs_natural_3")["panels"]
    free = v4("free/zs/natural_3s")["panels"]
    names = {"arena": "Arena", "alpaca": "AlpacaEval", "ifeval": "IFEval"}
    for hist, label in (
        ("released", r"\Rel{}"),
        ("random", r"\Rand{}"),
        ("tie_aware", r"\Soft{}"),
        ("reversed", r"\Rev{}"),
    ):
        row(
            "outside",
            label,
            *[num(pop[t]["point"]["all"][hist]["reward"]) for t in ("arena", "alpaca")],
            num(pop["arena"]["point"]["strict"][hist]["agreement"]),
        )
    line("outside")
    row(
        "outside",
        r"$\Delta$",
        *[num(pop[t]["differences"]["higher_all"]["point"]) for t in ("arena", "alpaca")],
        num(pop["arena"]["differences"]["human_strict"]["point"]),
    )
    for task in ("arena", "alpaca"):
        label = names[task]
        x = pop[task]["differences"]
        rec = rank[task]
        meta = enrollment["panels"][task]
        assert meta["pairs"] == x["higher_all"]["n"]
        if task != "arena":
            line("crosscheck")
            line("ranksout")
        for name, key in (
            ("All", "higher_all"),
            ("No names", "higher_anonymous"),
            ("Uncut", "higher_unclipped"),
            ("Length ratio $\\leq1.25$", "higher_comparable"),
            ("Intersection", "higher_conservative"),
            ("Without H4 test", "higher_outside_h4"),
            ("Exact ID", "higher_exact"),
            ("Without pilot", "higher_new_prompts"),
            ("User tied", "higher_human_tie"),
            ("User chose high", "human_user_high"),
            ("User chose low", "human_user_low"),
            ("User decisive", "human_strict"),
            ("Token means", "norm"),
            ("Raw", "raw"),
            (r"\Rel{} minus \Soft{}", "released_minus_tie_aware"),
            (r"\Rel{} minus \Rand{}", "released_minus_random"),
        ):
            if key not in x:
                continue
            y = x[key]
            row(
                "crosscheck",
                label if key == "higher_all" else "",
                name,
                f"{y['n']:,}",
                f"{y['groups']:,}",
                ci(y),
                *[num(z) for z in y["per_seed"]],
            )
        for tag, key in (
            ("Reversed", None),
            ("Soft", "released_soft"),
            ("SFT", "released"),
            ("Random vs. Soft", "random_soft"),
            ("Sign", "sign"),
            ("Per token", "norm"),
            ("Intersection", "conservative"),
        ):
            c = rec["main"] if key is None else rec["sensitivity"][key]
            row(
                "ranksout",
                label if key is None else "",
                tag,
                f"{c['correct']:g}/{c['pairs']}" if c["connected"] else "---",
            )
        lm = lexical[task]
        for i, k in enumerate(["lexical", "length", "exposure"]):
            row(
                "textout",
                label if i == 0 else "",
                k.title(),
                ci(lm["contrasts"][k]),
                num(100 * lm["concordance"][k]["rate"]),
            )
        for key in ("zero", "slope", "h4"):
            z = rec["prediction"][key]
            row(
                "forecastout",
                label if key == "zero" else "",
                {"zero": "Zero", "slope": "Credit", "h4": "Source"}[key],
                num(z["mae"]),
                num(z["mse"]),
                num(z["sign"]),
            )
        g = graph[task]["metrics"]
        row(
            "groupout",
            label,
            *[
                num(g[k]["mae"], 3)
                for k in ("zero", "graph", "linear", "cal_graph", "cal_linear", "cal_exposure")
            ],
        )
    for key, name in (
        ("identify", "Text"),
        ("longer", "Longer"),
        ("length", r"$\Delta$ tokens"),
        ("limit", r"$\Delta$ at cap"),
    ):
        row("newtext", name, *[num(free[t]["results"][key]["point"]) for t in ("ifeval", "alpaca")])
    for task in ("ifeval", "alpaca"):
        if task != "ifeval":
            line("freedetail")
        for key, name in (
            ("identify", "Text"),
            ("excerpt32", "First 32"),
            ("excerpt64", "First 64"),
            ("whole", "Shared length"),
            ("exact128", "Exact 128"),
            ("both_stop", "Both stopped"),
            ("both_pass", "Both passed"),
            ("longer", "Longer"),
            ("over_longer", "Text minus longer"),
            ("length", r"$\Delta$ tokens"),
            ("words", r"$\Delta$ words"),
            ("limit", r"$\Delta$ at cap"),
            ("pass", r"$\Delta$ strict accuracy"),
            ("pass512", r"$\Delta$ strict at 512"),
        ):
            if key not in free[task]["results"]:
                continue
            z = free[task]["results"][key]
            row(
                "freedetail",
                names[task] if key == "identify" else "",
                name,
                f"{z['n']:,}",
                z["groups"],
                ci(z, "ci975"),
                *[num(v) for v in z["per_fit"]],
            )


def offsets():
    dataset = (
        ("archive_3", (("strict", "H4 strict"), ("ties", "H4 tied"))),
        ("external_random_3", (("arena", "Arena"), ("alpaca", "AlpacaEval"))),
    )
    for filename, banks in dataset:
        inputs = v4("neutral/" + filename)["panels"]
        opt = v4("neutral/offset_" + filename)["panels"]
        for key, name in banks:
            a = inputs[key]
            b = opt[key]
            table = a["level"]["released"]
            z, l = table["zero"], table["linear"]
            row(
                "adjust",
                name,
                f"{a['n']:,}",
                *[num(cell["distance"]["point"], 3) for cell in (z, l)],
                *[num(cell["disagree"]["point"]) for cell in (z, l)],
                ci(a["change"]["released_disagree"]),
                num(l["repaired"]["point"]),
                num(l["induced"]["point"]),
                num(a["level"]["random"]["disagree"]["point"]),
            )
            p = a["policies"]
            row(
                "both",
                name,
                *[
                    num(p[v][k]["point"])
                    for k in ("favor", "disagree")
                    for v in ("zero", "half", "linear")
                ],
            )
            for target, label in (
                ("reconcile", "Two directions"),
                ("to_soft", "To soft"),
                ("random_soft", "Coin to soft"),
            ):
                task = b[target]
                primary = task["unrestricted"]
                sta = task["stable_mean"]
                mean = task["mean"]
                row(
                    "offset",
                    name if target == "reconcile" else "",
                    label,
                    *[
                        f"{x:,}"
                        for x in (
                            primary["before"],
                            primary["minimum"],
                            primary["one"]["minimum"],
                            task["shared"]["minimum"],
                            mean["before"],
                            mean["minimum"],
                            sta["n"],
                            sta["before"],
                            sta["minimum"],
                        )
                    ],
                )
            x = b["reconcile"]
            n = b["different_seeds"]["released_symmetric"]
            row(
                "offset_n",
                name,
                *[
                    f"{x[level][k]:,}"
                    for level in ("clean", "tol0.05")
                    for k in ("n", "before", "minimum")
                ],
                f"{n['before']:,}",
                f"{n['minimum']:,}",
            )


def reproducible():
    panels = v4("neutral/variation_archive")["panels"]
    for task, title in [("strict", "Strict"), ("ties", "Tied")]:
        if task != "strict":
            line("variation")
        for k, name in [("all", "All"), ("trimmed", "Trim"), ("comparable", "Similar"),
                        ("sign", "Sign"), ("control", "Control")]:
            block = panels[task]["effects"]
            z = block["control"]["all"] if k == "control" else block["priority"][k]
            x = z["components"]
            row("variation", title if k == "all" else "", name, f"{z['n']:,}",
                z["dimensions"]["any_pair"],
                *[num(x[key]["average_cross"], 4)
                  for key in ("total", "source", "extra_pair", "within", "joint_residual")])

def main():
    reproducible()
    offsets()
    versions()
    forecasts()
    panels()
    ranking()
    writing()
    external()
    for name, rows in TABLES.items():
        save(f"tables/{name}.tex", ("\n".join(rows) + "\n").encode())
    state = dict(sources=SOURCES, outputs=ART)
    file = HERE / "evidence.json"
    if CHECK:
        assert json.loads(file.read_text()) == state
    else:
        file.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n")
    print("Checked" if CHECK else "Rebuilt", len(SOURCES), "source reports and", len(ART), "exhibits")


if __name__ == "__main__":
    main()
