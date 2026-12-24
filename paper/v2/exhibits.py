"""Build manuscript figures and tables exclusively from the frozen public results."""
from pathlib import Path
import json
import os
import sys

import numpy as np

from evidence import read, verify, sha, close, HERE, MATH, SQL, PAIR, MODEL, INDEX, N, NC
import assignment
import consequences
import extensions
import generalization
import implications
import campaign

FIG = HERE / "figures"
TBL = HERE / "tables"
PALETTE = dict(text="#14283d", faded="#4c6074", hint="#7992a6",
               line="#b3c7d1", grey="#e7eef1", warm="#ad4926", cool="#006b65", accent="#4f4497")
OUTPUTS = []


def value(x, k=1, sign=False):
    if round(float(x), k) == 0:
        x = 0
    text = f"{x:+.{k}f}" if sign else f"{x:.{k}f}"
    return text.replace("-", "$-$")


def point(x):
    return value(x["mean"], sign=True)


def with_ci(x):
    return point(x) + r" \,[" + r", ".join(value(t) for t in x["interval"]) + "]"


def tex(name, rows):
    path = TBL / f"{name}.tex"
    with path.open("w", encoding="utf8") as stream:
        for row in rows:
            stream.write((row if isinstance(row, str) else " & ".join(map(str, row)) + r" \\")+"\n")
    OUTPUTS.append(path)


def header(ax, x, y, label, weight="bold", color=None, size=9.4, **kwargs):
    ax.text(x, y, label, ha=kwargs.pop("ha", "left"), va="center", fontsize=size, weight=weight,
            color=color or PALETTE["text"], **kwargs)


def save(fig, name):
    path = FIG / f"{name}.pdf"
    fig.savefig(path, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(HERE / "build" / f"{name}.png", dpi=210)
    OUTPUTS.append(path)
    plt.close(fig)


def head(ax, x, y, text, size=8.2, color=None, align="left", weight="normal"):
    header(ax, x, y, text, size=size, color=color, weight=weight, ha=align)


def badge(ax, x, y, width, label, color, fc=None):
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((x-width/2, y-6.8), width, 13.6,
                 boxstyle="round,pad=0.25,rounding_size=1.9", fc=fc or "#f4f7f9",
                 ec=color, lw=.6))
    head(ax, x, y, label, size=8.2, color=color, align="center", weight="bold")


def source_figure(d):
    # The left panel is a faithful encoding of both binary assignments.
    c = PALETTE
    fig = plt.figure(figsize=(6.28, 2.13))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 452)
    ax.set_ylim(0, 153)
    ax.axis("off")
    header(ax, 1, 144, "a   One training question", size=9.5)
    header(ax, 213, 144, "b   Two competing programs at test", size=9.5)
    ax.plot([201, 201], [3, 149], color=c["line"], lw=.65)
    head(ax, 1, 127, "Both programs x and y pass.", color=c["faded"])
    head(ax, 213, 127, "Only one passes. Swap the labels and retry.", color=c["faded"])
    for x, label in [(13, "Tag"), (49, "Draft"), (105, "A keeps"), (163, "B keeps")]:
        head(ax, x, 106, label, size=8.1, align="center", weight="bold")
    for i, k in enumerate([1, -1]):
        for (s, v, target), prob in assignment.assignment(3, k).items():
            if not prob:
                continue
            y = 88-(s*2+v)*20
            if i == 0:
                head(ax, 13, y, "AB"[s], align="center", weight="bold")
                head(ax, 49, y, "xy"[v], align="center", size=9.4)
            keep = v == target
            badge(ax, 105+58*i, y, 42, "xy"[target], c["cool"] if keep else c["warm"],
                  "#e5f3f1" if keep else "#fff1eb")
    ax.plot([1, 190], [58, 58], color=c["line"], lw=.5)
    head(ax, 1, 7, "Two targets of each kind per fit.", color=c["faded"])
    for x, marker, col, label in ((216, "s", c["warm"], "Tag on failing draft"),
                                   (328, "o", c["cool"], "Tag on passing draft")):
        ax.scatter(x, 106, marker=marker, s=21, c=col)
        head(ax, x+7, 106, label, size=7.8)
    x0, x1 = 288, 441
    available = [(env, m) for env in SQL for m in PAIR if env+"/"+m in d["tags"]["effects"]]
    for tick in range(0, 101, 25):
        x = x0+(x1-x0)*tick/100
        ax.plot([x, x], [17, 95], color=c["grey"], lw=.6, zorder=-1)
        head(ax, x, 7, str(tick)+("%" if tick == 100 else ""), 7.3, c["faded"], "center")
    for j, (env, model) in enumerate(available):
        if j and env != available[j-1][0]:
            ax.plot([212, 451], [58, 58], color=c["line"], lw=.5)
        row = d["tags"]["effects"][env+"/"+model]["terms"]["conflict"]
        y = 88-20*j if len(available) == 4 else 75-37*j
        if j == 0 or env != available[j-1][0]:
            head(ax, 213, y, SQL[env], size=7.8, weight="bold")
        head(ax, 248, y, MODEL[model], size=7.8)
        bad, good = [row[k]["mean"] for k in ("bad", "good")]
        u, v = [x0+(x1-x0)*z/100 for z in (bad, good)]
        ax.plot([u, v], [y, y], lw=1.6, color=c["hint"], zorder=1)
        for x, metric, val, color, marker, side in [(u, "bad", bad, c["warm"], "s", -1),
                                                   (v, "good", good, c["cool"], "o", 1)]:
            ax.scatter(x, y, marker=marker, color=color, s=23, zorder=3)
            place = x+side*5
            if place > 431:
                place, side = x-5, -1
            if place < 305:
                place, side = x+5, 1
            head(ax, place, y+5, f"{val:.1f}", 7.2, color, "left" if side == 1 else "right", "bold")
    save(fig, "assignment")


def programs(d):
    primary, checks, full, pilot, copies, controls = [], [], [], [], [], []
    for env, label in SQL.items():
        for m in PAIR:
            name = env+"/"+m
            prefix = [label, MODEL[m]]
            single = d["single"]["effects"][name]
            role = single["role"]
            a, b = [d["single"]["cells"][name+"/"+letter]["letter"]["average"]["copy"]
                    for letter in ("A", "B")]
            pilot.append([*prefix, point(a), point(b), with_ci(role["average"]["copy"]),
                          point(single["balanced"]["letter"]), *[point(role[z]["success"])
                          for z in (*PAIR, "gemma412")]])
            if name not in d["tags"]["effects"]:
                continue
            item = d["tags"]["effects"][name]
            terms = item["terms"]
            q, other, z = (terms[h] for h in ("conflict", "other", "all"))
            primary.append([*prefix, value(q["bad"]["mean"]), value(q["good"]["mean"]),
                           with_ci(q["effect"]), with_ci(other["executable"]),
                           point(q["position_effect"]), value(q["obey_both"]["mean"])])
            checks.append([*prefix, *[point(d["tags"]["cells"][name+"/"+letter]["role"]["conflict"]["effect"])
                                       for letter in ("A", "B")],
                          point(q["o_first"]), point(q["q_first"]), point(other["o_right"]),
                          point(other["q_right"]), point(other["omit_dates"]),
                          r"--".join(value(x) for x in q["effect"]["omit"])])
            scores = [-value0 for value0 in z["o_minus_q"]["interval"][::-1]]
            diff = dict(mean=-z["o_minus_q"]["mean"], interval=scores)
            full.append([*prefix, value(z["o_favored"]["mean"]), value(z["q_favored"]["mean"]),
                         with_ci(diff), value(z["success_switched"]["mean"]),
                         *[value(d["tags"]["panels"][env]["proposals"][s]["rates"]["success"]*100)
                           for s in PAIR]])
            copies.append([*prefix, *[point(terms[p][k]) for p in ("o37", "gemma412")
                                     for k in ("copy", "accuracy")],
                           value(q["success_switched"]["mean"]), value(q["copy_favored"]["mean"]),
                           value(q["copy_other"]["mean"])])
            if all(n in item["contrasts"] for n in ["base", "balanced"]):
                record = list(prefix)
                for n in ("base", "balanced"):
                    control = item["contrasts"][n]
                    arm = d["tags"]["cells"][name+"/"+n]["role"]
                    record.extend([with_ci(control["unconditional_letter"]),
                                   point(arm["conflict"]["position_effect"]), value(arm["all"]["equal"]["mean"])])
                controls.append(record)
    for name, content in [("primary", primary), ("subgroups", checks), ("full", full), ("pilot", pilot),
                          ("copy", copies), ("controls", controls)]:
        if content:
            tex(name, content)


def interactive(d):
    action, live = [], []
    for env, tag in (("unseen", "ALFWorld"), ("test", "WebShop")):
        for m in PAIR:
            row = d["actions"]["contrasts"][env+"/"+m+"/reverse_vs_factual"]["estimates"]
            action.append([tag, MODEL[m], with_ci(row["response"]["both"]),
                           *[with_ci(row["success"][view]) for view in ("none", "cue")]])
    for name, row in sorted(d["live"]["effects"].items()):
        e, m = name.split("/")
        tag = "ALFWorld" if e == "alf" else "WebShop"
        live.append([tag, MODEL[m], with_ci(row["estimates"]["responses"]["both"]),
                     point(row["check"]["balanced"]), with_ci(row["estimates"]["success"])])
    tex("action", action)
    tex("live", live)


def priority_figure(d):
    """Solver identities describe the deployment order. Only the analysis uses the verifier."""
    from matplotlib.patches import Rectangle
    fig = plt.figure(figsize=(6.28, 2.22))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 452)
    ax.set_ylim(0, 160)
    ax.axis("off")
    c = PALETTE
    a, b = c["cool"], c["warm"]
    header(ax, 1, 151, "a   Which target does the agent see?", size=9.25)
    header(ax, 210, 151, "b   Which policy wins on the full benchmark?", size=9.25)
    ax.plot([201, 201], [5, 155], color=c["line"], lw=.65)
    head(ax, 1, 135, "Two cases, each shown in both orders", 8.2, c["faded"])
    for x, name, col in [(43, "Proposals", c["text"]), (116, "First", a), (168, "Last", b)]:
        head(ax, x, 119, name, 8.4, col, "center", "bold")
    for y, title, good in [(106, "Only x passes", False), (53, "Both x and y pass", True)]:
        ax.add_patch(Rectangle((1, y-6), 190, 12, fc="#e9eff3", ec="none"))
        head(ax, 6, y, title, 7.8, weight="bold")
        for j in range(2):
            x, z = ("x", "y")[::1 if j == 0 else -1]
            ty = y-17-j*16
            head(ax, 43, ty, f"{x}   then   {z}", 8.4, align="center")
            for px, name, col in ((116, x, a), (168, z, b)):
                if good:
                    badge(ax, px, ty, 28, name, col, "#eef8f6" if col == a else "#fff5ea")
                else:
                    head(ax, px, ty, "x", 8.4, align="center", weight="bold")
    head(ax, 1, 4.7, "Target counts match in each case.", 8.2, c["faded"])
    head(ax, 210, 135, "Accuracy of First minus Last (percentage points)", 8.2, c["faded"])
    head(ax, 294, 118, "Last better", 8, b, weight="bold")
    head(ax, 445, 118, "First better", 8, a, align="right", weight="bold")
    origin, factor = 380, 4.3
    for value in [-20, -10, 0, 10]:
        x = origin+factor*value
        ax.plot([x, x], [28, 109], lw=.95 if not value else .5,
                color=c["hint"] if not value else c["grey"], zorder=0)
        head(ax, x, 21.5, f"{value:+d}".replace("-", "−") if value else "0",
             7.4, c["faded"], "center")
    for j, (env, model) in enumerate((e, m) for e in SQL for m in PAIR):
        y = 99-20*j
        if j % 2 == 0:
            head(ax, 210, y, SQL[env], 7.9, weight="bold")
        head(ax, 248, y, MODEL[model], 7.9)
        data = d["reversal"]["results"][env+"/"+model+"/sql"]["full"]
        for name, sign, col, symbol in (("olmo_first", 1, b, "s"), ("qwen_first", -1, a, "o")):
            r = data[name]
            ty = y+sign*2.9
            low, high = [origin+factor*t for t in r["interval"]]
            assert 285 < low < high < 451
            ax.plot([low, high], [ty]*2, color=col, lw=1.35)
            ax.scatter(origin+r["mean"]*factor, ty, marker=symbol, c=col, s=21, zorder=4)
    for x, col, symbol, name in [(214, b, "s", "OLMo proposal first"), (334, a, "o", "Qwen proposal first")]:
        ax.scatter(x, 5.3, c=col, marker=symbol, s=21)
        head(ax, x+7, 5.3, name, 7.8, c["text"])
    save(fig, "priority")


def reversal_figure(d):
    """Keep the direction of each change. Rows and columns use the same ordering."""
    from matplotlib.patches import Rectangle
    fig = plt.figure(figsize=(6.28, 1.53))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 452)
    ax.set_ylim(0, 110)
    ax.axis("off")
    c = PALETTE
    labels = ("1st", "Same", "2nd")
    head(ax, 2, 79, "First fit", 8.1, c["text"], weight="bold")
    head(ax, 2, 7, "Last fit", 8.1, c["text"], weight="bold")
    for j, label in enumerate(labels):
        head(ax, 36, 63-19*j, label, 8.2, c["faded"], "right")
    for idx, (env, m) in enumerate((e, model) for e in SQL for model in PAIR):
        left = 44+idx*103
        obj = d["reversal"]["results"][env+"/"+m+"/sql"]
        grid = np.sum(obj["cells"], axis=0)[::-1, ::-1]
        assert grid.sum() == NC[env]*len(obj["seeds"])
        if idx % 2 == 0:
            title = f"{SQL[env]}   ({grid.sum():,} pairs)"
            head(ax, left+97, 104, title, 9.1, c["text"], "center", "bold")
            ax.plot([left, left+194], [95, 95], lw=.65, color=c["line"])
        head(ax, left+45.5, 85.5, MODEL[m], 8.5, c["text"], "center", "bold")
        for k, name in enumerate(labels):
            x = left+15.2+30.4*k
            head(ax, x, 7, name, 8.0, c["faded"], "center")
            for j in range(3):
                y = 63-19*j
                full = abs(j-k) == 2
                color = c["text"]
                if full:
                    fill, color = (c["cool"] if j < k else c["warm"]), "white"
                elif j == k:
                    fill = "#eef0f4"
                else:
                    fill = "#d7ede9" if j < k else "#f7e1d6"
                ax.add_patch(Rectangle((x-14.65, y-9.0), 29.3, 18., fc=fill, ec="none"))
                head(ax, x, y, str(grid[j, k]), 9.3 if full else 8.7, color, "center",
                     "bold" if full else "normal")
    save(fig, "reversals")


def order_tables(d):
    main, variants, render, reverse, remedy, coverage, controls, paired = ([] for _ in range(8))
    copied = []
    for key, tag, rotation, pools in [("ties", "SQL", "reversal", {**SQL, **MATH}),
                                      ("mathfits", "Math", "mathrev", {**MATH, **SQL})]:
        if key not in d:
            continue
        result = d[key]
        for env, label in pools.items():
            for m in PAIR:
                name = env+"/"+m
                if name not in result["results"]:
                    continue
                summary = result["results"][name]
                prefix = [tag, label, MODEL[m]]
                base = [label, MODEL[m]]
                direct = (env in SQL) == (key == "ties")
                c = summary["effect"]
                q = c["conflict"]
                arms = summary["arms"]
                f, l = [arms[x]["conflict"] for x in ("first", "last")]
                subset = c["subsets"]
                entry = [*prefix, NC[env], point(f["D"]), point(l["D"]), with_ci(q["D"]),
                         with_ci(q["strict_D"])]
                main.append(entry)
                if env in SQL:
                    variants.append([*prefix, with_ci(subset["executable"]), point(subset["clean"]),
                                     point(subset["o37_correct"]), point(subset["qwen3_correct"]),
                                     value(f["first_both"]["mean"]), value(l["last_both"]["mean"])])
                if rotation in d:
                    block = d[rotation]["results"][name+"/"+tag.lower()]
                    tab = block["estimates"]
                    frac = tab["fraction"]
                    cells = np.array(block["cells"])
                    undo = [*prefix, len(cells)*NC[env], int(cells[:, 2, 0].sum()), int(cells[:, 0, 2].sum()),
                            with_ci(tab["net"]), point(tab["edge"]),
                            f"{frac['numerator']}/{frac['denominator']}"]
                    reverse.append(undo)
                    if direct:
                        row = block["full"]
                        paired.append([*base, *[with_ci(row[k]) for k in ("olmo_first", "qwen_first", "average")]])
                if all(k in arms for k in ("base", "equal")):
                    controls.append([*prefix, *[point(arms[k]["conflict"]["D"]) for k in ("base", "equal")],
                                     *[value(arms[k]["conflict"]["switch"]["mean"])
                                       for k in ("base", "first", "last", "equal")],
                                     *[value(arms[k]["conflict"]["solve_both"]["mean"])
                                       for k in ("base", "first", "last", "equal")]])
                if env in MATH:
                    for role, stats in arms.items():
                        y = stats["overall"]
                        coverage.append([*prefix, role.title(), *[value(y[k]["mean"]) for k in
                                         ("average", "strict", "valid", "sql", "truncated")],
                                         *[value(stats["conflict"][k]["mean"]) for k in ("first_both", "last_both")]])
                if not direct:
                    continue
                math = env in MATH
                deck = result["complete_math"][name]["all"] if math else summary
                for arm in ("base", "first", "last", "equal"):
                    if arm not in arms:
                        continue
                    z = deck["arms"][arm]
                    y = z if math else z["overall"]
                    if math:
                        copied.append([*base, arm.title(), *[value(y[k]["mean"], 2) for k in
                                       ("copy", "new_number", "truncate", "sql", "switch")]])
                    render.append([*base, arm.title(), len(y["average"]["by_seed"]),
                                   *[value(y[k]["mean"], 2) for k in ("olmo_first", "qwen_first", "average")],
                                   value(z["floor" if math else "minimum"]["mean"], 2),
                                   *[value(y[k]["mean"], 2) for k in ("switch", "valid", "strict")]])
                if "equal" in arms:
                    estimates = deck["arms"]
                    order = ("first", "last", "equal")
                    floor = "floor" if math else "minimum"
                    ref = deck["solver_rates"] if math else list(map(summary["suppliers"].get, PAIR))
                    remedy.append([*base, *[value(x) for x in ref],
                                   *[value(estimates[k][floor]["mean"]) for k in order],
                                   with_ci(deck["floor_gain"]), with_ci(deck["average_gain"])])
    for name, data in [("priority", main), ("robust", variants), ("display", render), ("reverse", reverse),
                       ("fix", remedy), ("numbers", coverage), ("ordercontrols", controls), ("fixed", paired),
                       ("reproduction", copied)]:
        if data:
            tex(name, data)


def generate():
    cards = read()
    if "--render" in sys.argv:
        # Editing pass: validate frozen inputs and new contrasts without replaying bootstraps.
        import evidence
        campaign.verify(cards, evidence)
    else:
        verify(cards)
    manifest = FIG / "data_hashes.json"
    if "--verify" in sys.argv:
        data = json.loads(manifest.read_text())
        assert data["inputs"] == json.loads(INDEX.read_text())
        for path, digest in data["derived"].items():
            assert sha(HERE / path) == digest, path
        return
    global plt
    os.environ.setdefault("MPLCONFIGDIR", str(HERE / "build" / "matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    plt.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans", "font.size": 8.8})
    campaign.figure(cards, sys.modules[__name__])
    for func in [source_figure, priority_figure, reversal_figure, programs, order_tables, interactive]:
        func(cards)
    for module in (consequences, generalization, extensions, implications, campaign):
        module.tables(cards, sys.modules[__name__])
    generated = {str(Path(os.path.relpath(x, HERE))): sha(x) for x in [*OUTPUTS, HERE / "campaign.py", HERE / "exhibits.py", HERE / "evidence.py", HERE / "assignment.py", HERE / "priority.py", HERE / "consequences.py", HERE / "generalization.py", HERE / "extensions.py", HERE / "implications.py", *implications.SOURCES]}
    manifest.write_text(json.dumps(dict(inputs=json.loads(INDEX.read_text()), derived=generated),
                                   sort_keys=True, indent=2)+"\n")
    print(f"Rebuilt {len(OUTPUTS)} exhibits.")


if __name__ == "__main__":
    generate()
