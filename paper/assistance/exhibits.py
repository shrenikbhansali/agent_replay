"""Build manuscript figures and tables exclusively from the frozen public results."""
from pathlib import Path
import json
import os
import sys

import numpy as np

from evidence import read, verify, sha, close, HERE, ENV, SQL, MODEL, INDEX

FIG = HERE / "figures"
TBL = HERE / "tables"
PALETTE = dict(text="#14283d", faded="#4c6074", hint="#7992a6",
               line="#b3c7d1", grey="#e7eef1", warm="#ad4827", cool="#006b65")
O, Q = "o37", "qwen3"
ALIAS = {"gr8": "Granite 8B", "o332": "OLMo 32B", "phi14": "Phi-4 14B",
         "ms24": "Mistral 24B", "gemma412": "Gemma 12B"}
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


def diagram(d):
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    fig = plt.figure(figsize=(6.28, 2.36))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 452)
    ax.set_ylim(0, 170)
    ax.axis("off")
    c = PALETTE
    header(ax, 1, 161, "A    Two choices at one decision")
    header(ax, 238, 161, "B    Follows both proposals (%)")
    ax.plot([226, 226], [6, 164], color=c["line"], lw=.65)
    header(ax, 11, 141, "Training input", color=c["faded"], size=8.0)
    header(ax, 142, 141, "Target action", color=c["faded"], size=8.0)
    for j, flipped in enumerate([False, True]):
        top = 121-71*j
        color = c["cool"] if flipped else c["warm"]
        for i, (prompt, answer) in enumerate(zip(("Try the desk", "No advice"), ("Go to desk", "Go to shelf"))):
            y = top - 21*i
            for x, w, label in [(1, 86, prompt), (130, 86, answer)]:
                ax.add_patch(FancyBboxPatch((x+1, y-7.6), w-2, 15.2,
                            boxstyle="round,pad=0.5,rounding_size=2.0", linewidth=.48,
                            fc="#f4f7f9", ec=c["line"]))
                header(ax, x+w/2, y, label, "normal", size=8.3, ha="center")
            end = top-21*(i ^ int(flipped))
            arrow = FancyArrowPatch((88, y), (129, end), color=color, lw=1.45,
                                    shrinkA=.4, shrinkB=.4, arrowstyle="-|>", mutation_scale=7.3)
            ax.add_patch(arrow)
        header(ax, 109, top-39, "Exchange" if flipped else "Original", color=color, size=8.3, ha="center")
    ax.plot([2, 215], [70, 70], color=c["grey"], lw=.7)
    for x, marker, color, label in [(247, "o", c["warm"], "Original"), (334, "s", c["cool"], "Exchange")]:
        ax.scatter(x, 141, marker=marker, color=color, s=22)
        header(ax, x+8, 141, label, "normal", size=8.2)
    x0, x1 = 304, 441
    for val in (0, 25, 50, 75, 100):
        x = x0+(x1-x0)*val/100
        ax.plot([x, x], [23, 130], color=c["grey"], lw=.75)
        header(ax, x, 12, str(val), "normal", size=7.3, color=c["faded"], ha="center")
    summary = {}
    for e, name in ENV.items():
        arms = d["paired"]["cells"]
        summary[name] = [arms[f"{e}/qwen3/o37/A/{a}"]["estimates"]["response"]["both"]["mean"]
                         for a in ("factual", "reverse")]
    for env, name in SQL.items():
        summary[name] = [d["programs"]["cells"][f"{env}/qwen3/both/{i}"]["disagree"]["copy_both"]["mean"]
                         for i in (0, 298)]
    for i, (lab, (direct, swap)) in enumerate(summary.items()):
        y = 118-i*27
        header(ax, 238, y, lab, "normal", size=8.5)
        a, b = [x0+(x1-x0)*v/100 for v in (direct, swap)]
        ax.plot([b, a], [y, y], color=c["line"], lw=1.7)
        ax.scatter(a, y, marker="o", color=c["warm"], s=24, zorder=2)
        ax.scatter(b, y, marker="s", color=c["cool"], s=22, zorder=2)
        header(ax, b-6, y, f"{swap:.1f}", size=7.6, color=c["cool"], ha="right")
        header(ax, a-6.5, y+5.6, f"{direct:.1f}", size=7.6, color=c["warm"], ha="right")
    save(fig, "pairing")


def transfer(d):
    data = d["transfer"]
    c = PALETTE
    fig, axes = plt.subplots(1, 2, figsize=(6.27, 2.14))
    fig.subplots_adjust(left=.096, right=.985, top=.83, bottom=.245, wspace=.14)
    labels = {"gr8": "G", "phi14": "P", "ms24": "M", "o332": "O", "gemma412": "E"}
    offsets = {
        "spider": {"gr8": (-9, 3), "o332": (4, -9), "phi14": (-11, -8),
                   "ms24": (4, -4), "gemma412": (4, -4)},
        "bird": {"gr8": (4, 1), "o332": (4, 0), "phi14": (-10, -6),
                 "ms24": (-8, -9), "gemma412": (5, -4)}}
    for ax, (env, title) in zip(axes, SQL.items()):
        ax.set_ylim(-14, 13)
        ax.set_xlim((58, 85) if env == "spider" else (27, 56))
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(c["line"])
        ax.set_yticks([-10, -5, 0, 5, 10])
        ax.set_xticks(np.arange(60, 85, 5) if env == "spider" else np.arange(30, 56, 5))
        ax.tick_params(axis="both", which="major", labelsize=7.6, colors=c["faded"], length=0, pad=4)
        if env == "bird":
            ax.tick_params(labelleft=False)
        ax.grid(axis="y", color=c["grey"], lw=.75)
        ax.axhline(0, color=c["hint"], lw=.8)
        ax.set_title(title, fontsize=9.3, fontweight="bold", loc="left", color=c["text"], pad=6)
        for helper, label in labels.items():
            pair = [data["comparisons"][f"{env}/{m}/{helper}"] for m in (O, Q)]
            x = pair[0]["proponent"]
            close(x, pair[1]["proponent"])
            vals = [v["changes"]["success"]["mean"] for v in pair]
            ax.vlines(x, *sorted(vals), color=c["line"], lw=.72)
            for j, (color, mark) in enumerate([(c["warm"], "s"), (c["cool"], "o")]):
                ax.scatter(x, vals[j], s=26, color=color, marker=mark, zorder=3,
                           label=MODEL[(O, Q)[j]] if label == "G" else "_nolegend_")
            ax.annotate(label, (x, vals[0]), xytext=offsets[env][helper], textcoords="offset points",
                        fontsize=7, fontweight="bold", color=c["faded"])
    axes[0].set_ylabel("Change in accuracy (pp)", fontsize=8.2, color=c["text"])
    axes[0].legend(frameon=False, loc="upper right", bbox_to_anchor=(1.04, 1.28), fontsize=7.8,
                   markerscale=.88, handlelength=1., handletextpad=.35, ncol=2, columnspacing=.8)
    fig.text(.54, .035, "Adviser accuracy on its own (%)", ha="center", fontsize=8.3, color=c["text"])
    save(fig, "advisers")


def interactions(d):
    script = d["paired"]
    rows = []
    for e, label in ENV.items():
        for m in (Q, O):
            k = f"{e}/{m}/o37/A/"
            if k+"reverse_vs_factual" not in script["contrasts"]:
                continue
            res = script["contrasts"][k+"reverse_vs_factual"]
            vals = res["estimates"]
            s = vals["success"]
            rows.append([label, MODEL[m], len(res["seeds"]), with_ci(vals["response"]["both"]),
                         with_ci(s["none"]), with_ci(s["cue"]), with_ci(s["equal"])])
    tex("interaction", rows)
    rows = []
    for e, label in ENV.items():
        x = d["collector"]["collectors"][e]["settings"]["o37/A"]
        y = np.asarray(x["outcomes"])[:, :, 0]
        inventory = d["inventory"]["panels"][f"{e}/o37/A/common"]["record"]
        z = d["forks"]["inventory"][f"{e}/o37/A"]
        for i, v in enumerate(("none", "cue")):
            assert inventory["n"][v] == y[:, i].sum()
        close(100*(y[:, 1]-y[:, 0]).mean(), x["gains"]["success"]["mean"])
        assert z["shared"] == np.prod(y, axis=1).sum()
        rows.append([label, len(y), int(y[:, 0].sum()), int(y[:, 1].sum()), z["shared"], z["n"],
                     z["eligible"], z["states"]])
    tex("cohorts", rows)
    rows = []
    first = d["substitute"]["cells"]
    for e, label in ENV.items():
        k = f"{e}/qwen3/o37/A/common/"
        t = d["assistance"]["contrasts"]
        for code, name, key in [("collection_cue", "Shown", "cue"), ("collection_none", "Omitted", "none")]:
            x = t[k+code]["success"]
            r = [first[k+v+"/"+key]["estimates"]["both"]["mean"] for v in ("cue", "none")]
            rows.append([label, name, with_ci(x["none"]), with_ci(x["cue"]), value(r[0]), value(r[1])])
        diff = t[k+"D"]["success"]
        rows.append(["", "Difference", with_ci(diff["none"]), with_ci(diff["cue"]), "--", "--"])
        u = d["sensitivity"]["contrasts"][f"{e}/qwen3/o37/A/unique/collection_cue"]["success"]
        rows.append(["", "Unique, shown", with_ci(u["none"]), with_ci(u["cue"]), "--", "--"])
        if e=="alf":
            rows.append(r"\midrule")
    tex("collection", rows)


def sql(d):
    rows, extra = [], []
    for e, label in SQL.items():
        for m in (O, Q, "phi14"):
            key = f"{e}/{m}/both/298_vs_both0"
            if key not in d["programs"]["changes"]:
                continue
            delta = d["programs"]["changes"][key]
            rows.append([label, MODEL[m], with_ci(delta["disagree"]["copy_both"]),
                        *[point(delta[v]["success"]) for v in d["programs"]["views"]]])
            for i in (0, 298):
                item = d["programs"]["cells"][f"{e}/{m}/both/{i}"]
                extra.append([label, MODEL[m], i, *[value(item[v]["success"]["mean"]) for v in d["programs"]["views"]],
                              *[value(item["disagree"][j]["mean"]) for j in ("copy_both", "solve_both", "fail_both")]])
    tex("sql", rows)
    tex("outcomes", extra)
    rows = []
    for env, label in SQL.items():
        group = d["reliability"]["groups"][f"{env}/disagree"]
        for m in MODEL:
            if (key := f"{m}/both") in group["changes"]:
                r = group["changes"][key]["estimates"]
                rows.append([label, MODEL[m], group["n"],
                             *[with_ci(r[name]) for name in ("V0", "V50", "V100")]])
    tex("reliability", rows)
    rows = []
    for name, display in ALIAS.items():
        row = [display]
        for e in SQL:
            x, y = [d["transfer"]["comparisons"][f"{e}/{m}/{name}"] for m in (O, Q)]
            row += [value(x["proponent"]), point(x["changes"]["success"]), point(y["changes"]["success"])]
        rows.append(row)
    tex("advisers", rows)


def extensions(d):
    rows = []
    for m in (O, Q):
        for code, name in [("base", "Untrained"), ("never", "Hidden"), ("always", "Visible"), ("mix","Random half")]:
            x = d["science"]["outcomes"].get(f"{m}/{code}")
            if x is None:
                continue
            wins = np.asarray(x["wins"]).mean(axis=0)
            rows.append([MODEL[m], name, *[value(v[0]) for v in x["macro"]], *[value(v, 0) for v in wins]])
    tex("science", rows)
    counts = []
    for x in d["apps"]["runs"].values():
        m, seed, item = x["args"]
        names = {"independent": "Hidden", "example": "Visible", "base": "Untrained"}
        vals = []
        for v in ("none", "cue"):
            rows = np.asarray(x["outcomes"][v])
            assert rows.shape == (57, 5)
            vals.extend(rows.sum(axis=0)[[0, 2, 3]].tolist())
        counts.append([MODEL[m], names[item], *vals])
    tex("apps", sorted(counts))


def generate():
    cards = read()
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
    for func in [interactions, sql, extensions, diagram, transfer]:
        func(cards)
    generated = {str(x.relative_to(HERE)): sha(x) for x in [*OUTPUTS, HERE / "exhibits.py", HERE / "evidence.py"]}
    manifest.write_text(json.dumps(dict(inputs=json.loads(INDEX.read_text()), derived=generated),
                                   sort_keys=True, indent=2)+"\n")
    print(f"Rebuilt {len(OUTPUTS)} exhibits.")


if __name__ == "__main__":
    generate()
