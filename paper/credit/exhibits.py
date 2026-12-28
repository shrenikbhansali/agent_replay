"""Build the tie-credit paper using only aggregate, version-controlled reports."""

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
MODELS = {"qwen3": "Qwen", "o37": "OLMo"}
DATASETS = {"bird": "BIRD", "lcb": "LCB", "tab": "TabMWP"}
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


def old(folder, name):
    src = f"results/oral/{folder}/summary_{name}.json"
    data = grab(src)
    proof = grab(src.replace("/summary_", "/checked_"))
    assert proof["verified"] and proof["summary_sha256"] == SOURCES[src]
    return data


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


def free():
    v = grab("paper/v3/derived.json")
    sources = [
        ("sql", "BIRD", old("e81_bird_sameslot", "ms24")["k2_same_slot"]),
        ("python", "LCB", old("e82_lcb_upgrade", "in_domain_sealed_target")["readers"]),
    ]
    for t, task, d in sources:
        for m, r in MODELS.items():
            p = d[m]
            data = v[t][m]
            effect = p.get("primary_I", p.get("primary_upgrade_interaction"))["I_full_workload_pp"]
            a = np.array(data["cells"])
            g = a[:, 2:] - a[:, :2]
            np.testing.assert_allclose(
                (g[0, 0] + g[1, 1] - g[0, 1] - g[1, 0]) / 2, effect["point"], atol=1.0e-7
            )
            row("free", task, r, *map(num, g.ravel()), ci(effect))
            row("upgrades", task, r, *map(num, g.ravel()))
            row(
                "decomposition",
                task,
                r,
                *[ci(dict(point=data[k][0], ci95=data[k][1:])) for k in ("gain", "loss", "same")],
            )
            for k, rule in enumerate(("First", "Last")):
                row(
                    "absolute",
                    task,
                    r,
                    rule,
                    *map(num, a[k]),
                    num(a[k, :2].mean()),
                    num(a[k, 2:].mean()),
                )
        if t == "sql":
            for z in ("free", "decomposition", "absolute"):
                line(z)


def teaser(d):
    from matplotlib.patches import FancyBboxPatch

    fig = plt.figure(figsize=(3.28, 1.63))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 328), ylim=(0, 163))
    ax.axis("off")

    def text(x, y, s, color=DARK, size=8.6, bold=False, ha="center"):
        ax.text(
            x,
            y,
            s,
            color=color,
            fontsize=size,
            fontweight="bold" if bold else "normal",
            ha=ha,
            va="center",
        )

    def chip(x, y, good):
        c = TEAL if good else RUST
        rect = FancyBboxPatch(
            (x - 29, y - 11.8),
            58,
            23.6,
            boxstyle="round,pad=0,rounding_size=4",
            linewidth=0.55,
            edgecolor=c,
            facecolor="#E5F5F2" if good else "#FFF1E9",
        )
        ax.add_patch(rect)
        text(x, y, "Pass" if good else "Fail", c, 8.65, True)

    text(2, 152, "One question, three prompts", DARK, 9.1, True, "left")
    xs = (123, 204, 289)
    for x, h in zip(xs, ("Alone", "Correct first", "Correct last")):
        text(x, 126, h, GRAY, 8.05, True)
    ax.plot([2, 325], [113, 113], color=LIGHT, lw=0.75)
    for y, s, pattern in [(93, "First", (1, 1, 0)), (60, "Last", (1, 0, 1))]:
        text(3, y, s, DARK, 9.2, True, "left")
        for x, good in zip(xs, pattern):
            chip(x, y, good)
    ax.plot([2, 325], [39, 39], color=LIGHT, lw=0.75)
    hits = d["positive"]["count"]
    total = d["both"]["count"]
    reverse = d["reverse"]["count"]
    text(3, 24, f"{hits:,} of {total:,}", TEAL, 9.2, True, "left")
    text(112, 24, "show this pattern", DARK, 8.55, False, "left")
    text(3, 8, f"{reverse:,} of {total:,}", RUST, 9.2, True, "left")
    text(112, 8, "show the reverse", DARK, 8.55, False, "left")
    out(fig, "switch")


def calibration(all_data):
    fig, axes = plt.subplots(1, 2, figsize=(3.28, 1.92))
    fig.subplots_adjust(left=0.105, right=0.984, bottom=0.234, top=0.78, wspace=0.14)
    styles = [(TEAL, "o", "-"), (RUST, "s", "--"), ("#5854A2", "^", ":")]
    for j, (m, reader) in enumerate(MODELS.items()):
        ax = axes[j]
        for (t, name), (color, shape, ls) in zip(DATASETS.items(), styles):
            curve = all_data[t, m][2]["results"]["orig"]["randomized"]["curve"]
            budget = [0, 1, 2, 4, 8, 16, 32, 64]
            mean = [np.mean(curve[str(n)]["error"]) for n in budget]
            ax.plot(
                np.arange(len(mean)), mean, c=color, marker=shape, ms=3.05, lw=1.25, ls=ls, label=name
            )
        ax.set_xticks([0, 2, 4, 6], ["0", "2", "8", "32"])
        ax.tick_params(axis="both", labelsize=7.75, length=2.5, pad=2)
        ax.set_ylim(-2, 54)
        ax.set_yticks([0, 25, 50])
        if j:
            ax.set_yticklabels([])
        ax.set_title(reader, pad=3, fontweight="bold", fontsize=8.65)
        ax.spines["bottom"].set_color(GRAY)
        ax.spines["left"].set_color(GRAY)
        ax.grid(axis="y", lw=0.55, color=LIGHT)
        ax.set_axisbelow(True)
    axes[0].legend(
        loc="upper left",
        bbox_to_anchor=(-0.23, 1.39),
        ncol=3,
        handlelength=1.35,
        columnspacing=0.83,
        handletextpad=0.41,
        fontsize=7.5,
    )
    fig.text(0.53, 0.028, "Old calls sampled per writer", fontsize=8, ha="center")
    out(fig, "calibration")


def getdata():
    tr = v4("credit_training")
    details = {}
    for t in DATASETS:
        for m in MODELS:
            k = t + "_" + m
            rec = v4("cross_development/" + k)
            ords = v4("shared_order/" + k)
            obs = v4("order_log/" + k)
            assert (
                ords["development"]
                == obs["config"]["development"]
                == SOURCES["results/v4/cross_development/" + k + ".json"]
            )
            assert v4("order_log/lock/" + k) == obs["config"]
            prev = v4("overrides/" + k)
            assert SOURCES["results/v4/overrides/" + k + ".json"] == rec["prior"]
            assert rec["n"] == tr["models"][m]["studies"][t]["n"]
            assert [a["seed"] for a in tr["models"][m]["studies"][t]["replicas"]] == rec["seeds"]
            assert len(rec["seeds"]) == 3
            details[t, m] = (rec, ords, obs)
            assert rec["results"].keys() == ords["results"].keys() == obs["results"].keys()
            assert prev["n"] == rec["n"]
    return tr, details


def pairdata(train, inputs):
    total = lambda z: sum(z["counts"])
    for t, title in DATASETS.items():
        for m, r in MODELS.items():
            p, ord_data, obs = inputs[t, m]
            for label, z in p["results"].items():
                key = title if label == "orig" else title + "$^+$"
                v = z["six"]
                lit = z["literal"]
                tally = lambda k: total(v[k])
                precision = lambda k: ci(v[k])
                seed = lambda k: " / ".join(map(str, v[k]["counts"]))
                mstats = ord_data["results"][label]["stats"]
                val = lambda k: num(mstats[k]["point"])
                proxy = obs["results"][label]["randomized"]
                test = proxy["n32"]["0.5"]
                fixed = obs["results"][label]
                if label == "orig":
                    row(
                        "primary",
                        key,
                        r,
                        p["n"],
                        v["conflict"]["counts"][0],
                        tally("both"),
                        tally("positive"),
                        tally("reverse"),
                        tally("copies"),
                        v["positive"]["any_seed"],
                        precision("net"),
                    )
                    row(
                        "decision",
                        key,
                        r,
                        val("mixed"),
                        val("common"),
                        val("personal"),
                        val("policy"),
                        num(test["accuracy"]["point"]),
                        ci(test["gain"]),
                        val("direct"),
                    )
                    row(
                        "strata",
                        key,
                        r,
                        *[
                            num(mstats[k]["point"], 2)
                            for k in (
                                "opposite_00",
                                "opposite_11",
                                "opposite_aligned",
                                "opposite_opposed",
                                "opposite",
                                "gap",
                            )
                        ],
                    )
                    q = z["policies"]
                    e = q["pooled"]
                    row(
                        "fallback",
                        key,
                        r,
                        num(e["solo"]["point"]),
                        num(e["assisted"]["point"]),
                        num(e["extra"]["point"], 1),
                        num(e["fallback"]["point"]),
                        ci(e["vs_assisted"]),
                        num(q["base"]["assisted"]["point"]),
                        num(q["equal"]["assisted"]["point"]) if "equal" in q else "---",
                    )
                    row(
                        "assistance",
                        key,
                        r,
                        *[
                            num(q[a][k]["point"])
                            for a in ("first", "last")
                            for k in ("solo", "first", "last", "assisted")
                        ],
                    )
                    row(
                        "noise",
                        key,
                        r,
                        seed("both"),
                        seed("positive"),
                        v["positive"]["all_seeds"],
                        f"{v['net']['loco'][0]:.2f}--{v['net']['loco'][1]:.2f}",
                        *[
                            total(z["noise"][k]) if "noise" in z else "---"
                            for k in ("positive", "reverse")
                        ],
                    )
                    row(
                        "calibration",
                        key,
                        r,
                        *[num(np.mean(proxy["curve"][str(n)]["error"]), 3) for n in (1, 8, 32)],
                        *[num(proxy["n32"][w]["gain"]["point"]) for w in ("0.25", "0.5", "0.75")],
                        *[
                            num(fixed[u]["n32"]["0.5"]["gain"]["point"])
                            for u in ("only_left", "only_right")
                        ],
                    )
                else:
                    row(
                        "replacement",
                        key,
                        r,
                        tally("both"),
                        tally("positive"),
                        tally("reverse"),
                        tally("copies"),
                        precision("net"),
                        num(test["accuracy"]["point"]),
                        ci(test["gain"]),
                        val("direct"),
                    )
                row(
                    "text",
                    key,
                    r,
                    tally("positive"),
                    tally("copies"),
                    tally("hidden_misses") if t != "tab" else "---",
                    *[total(lit[k]) for k in ("four", "same_alone", "in_view", "six")],
                    lit["six"]["any_seed"],
                )
                row(
                    "order",
                    key,
                    r,
                    val("common"),
                    val("personal"),
                    val("policy_without_check"),
                    val("check_only"),
                    val("policy"),
                    ci(mstats["policy_vs_common"]),
                    ci(mstats["policy_vs_direct"]),
                )
        if t != "tab":
            for name in (
                "primary",
                "decision",
                "calibration",
                "text",
                "order",
                "noise",
                "strata",
                "assistance",
                "fallback",
            ):
                line(name)
            if t == "bird":
                line("replacement")
        data = train["models"]["o37"]["studies"][t]
        a, b, c = data["replicas"]
        row(
            "retained",
            title,
            a["pool"],
            a["retained"],
            " / ".join(str(x["changed_pairs"]) for x in (a, b, c)),
            data["microbatch"],
            a["updates"],
            data["n"],
            data["clusters"],
        )


def others():
    hist = v4("joint_information")
    for t, label in DATASETS.items():
        if t != "bird":
            line("margins")
        for r, model in MODELS.items():
            record = hist["panels"][f"{t}_{r}"]
            assert record["verified"] == SOURCES[f"results/v4/cross_development/{t}_{r}.json"]
            for k in ("orig", "upg"):
                if k not in record["results"]:
                    continue
                table = record["results"][k]

                def cell(level):
                    a, b = table["bounds"][level]["net"]
                    return f"$[{a},{b}]$"

                suffix = "" if k == "orig" else "$^+$"
                row(
                    "margins",
                    label + suffix,
                    model,
                    table["observed"]["net"],
                    *[
                        cell(col)
                        for col in (
                            "margins",
                            "triples",
                            "joint_solo",
                            "pairwise",
                            "condition",
                            "grouped",
                        )
                    ],
                )
    q = v4("cue_switch")
    for m, r in MODELS.items():
        a = q["readers"][m]["stats"]
        counts = lambda name: sum(a[name]["counts"])
        row(
            "cues",
            r,
            counts("both_switch"),
            counts("both_reverse"),
            counts("both_exact"),
            ci(a["both_switch"]),
        )
        for z, label in (("pos", "First"), ("tag", "Alpha")):
            row(
                "factors",
                r,
                label,
                ci(a[z + "_position_gap"], d=1),
                ci(a[z + "_tag_gap"], d=1),
                num(a[z + "_first"]["point"], 2),
                num(a[z + "_alpha"]["point"], 2),
            )
    source = "paper/v2/tables/priority.tex"
    raw = (BASE / source).read_bytes()
    SOURCES[source] = h(raw)
    for rawline in raw.decode().splitlines():
        fields = [v.strip() for v in rawline.split("&")]
        if fields[0] == "Math" and fields[1] in ("GSM8K", "SVAMP"):
            TABLES.setdefault("origins", []).append(" & ".join(fields[1:]))
    assert len(TABLES["origins"]) == 4
    z = v4("tab_overlap")
    for r, label in MODELS.items():
        d = z["reports"][r]["subsets"]
        for k, w in [
            ("table_hash", "All"),
            ("question_hash", "New question"),
            ("cluster", "New group"),
            ("no_shared", "Both"),
        ]:
            el = d[k]
            row(
                "sensitivity",
                label,
                w,
                z["subsets"][k]["n"],
                sum(el["both"]["counts"]),
                sum(el["positive"]["counts"]),
                ci(el["net"]),
                ci(el["policy_vs_common"]),
                ci(el["redraw_vs_logged"]),
            )
        if r == "qwen3":
            line("sensitivity")
    z = v4("gs/pilot/o37_1s")
    for key, desc in [
        ("base", "Base"),
        ("original", "Released"),
        ("ties", "Ties"),
        ("unique", "Singles"),
        ("both", "Both"),
        ("set", "Set"),
        ("uniform", "Uniform"),
    ]:
        d = z["stats"][key]
        row("gs", desc, num(d["released"]["point"]), num(d["average"]["point"]), ci(d["gap"]))
    for r, label in MODELS.items():
        line("gs")
        pilot = v4(f"gs/exchange/{r}_pilot_1s")
        for key, desc in (("original", label + " s2"), ("ties", "Ties"), ("unique", "Singles")):
            d = pilot["stats"][key]
            row("gs", desc, num(d["released"]["point"]), num(d["average"]["point"]), ci(d["gap"]))
    grab("results/oral/e12b_genselect_audit/summary.json")
    grab("results/oral/e12b_genselect_audit/checked.json")
    v4("overrides/tab_lengths")


def supporting():
    # The original score-level runs for this archive were retired.
    # Verify the surviving summary, certification, code and run count.
    def archive(k, n):
        src = "e24_e25_nonpos_dose"
        d = old(src, k)
        p = f"results/oral/{src}/checked_{k}.json"
        script = "src/exp1307_nonpos_and_dose.py"
        SOURCES[script] = h((BASE / script).read_bytes())
        assert d["script_sha256"] == SOURCES[script]
        assert n == len(d["checked_score_digests"]) == grab(p)["n_runs"]
        return d["by_model"]

    names = archive("src_model", 18)
    length = archive("length", 18)
    mixture = archive("tau_kappa", 24)
    bias = archive("dose", 18)
    for r, label in MODELS.items():
        data = names[r]
        row(
            "names",
            label,
            *[num(data[key]["point"]) for key in ("D_src_tag0_pp", "D_src_tag1_pp")],
            ci(data["Delta_src_pp"]),
            ci(data["Delta_pos_residual_pp"]),
        )
        b = length[r]
        row(
            "length",
            label,
            *[ci(b["shortest_minus_longest_on_win_" + key + "_pp"]) for key in ("shorter", "longer")],
        )
    for label, key in zip(("55/45", "65/35", "80/20", "100/0"), ("weak", "genselect", "mod", "full")):
        values = []
        for r in MODELS:
            card = bias[r]["paired_Delta_pos_pp"]
            (b,) = [v for k, v in card.items() if k.startswith(key + "_")]
            values.append(ci(b, d=1))
        row("weak", label, *values)
    for tau, p, k in [(20, 100, "tau020_k100"), (40, 75, "tau040_k050"), (100, 60, "tau100_k020")]:
        row("mixed", f"{tau}", f"{p}/{100-p}", *[ci(mixture[r][k], d=1) for r in MODELS])
    for i, (task, title, n, field) in enumerate(
        (
            ("public_bird", "BIRD dev", 1, "text"),
            ("public_spider", "Spider", 1, "text"),
            ("bird", "BIRD train", 2, "text"),
            ("lcb", "LCB", 3, "grades"),
            ("tab", "TabMWP", 2, "grades"),
        )
    ):
        if i in (2, 3):
            line("persistent")
        for r, label in MODELS.items():
            f = v4(f"failed_choices/{task}_{r}_{n}_{field}")
            assert f["reader"] == r and f["kind"] == field and f["seeds"] == n
            t = f["stats"]
            main = t["001"]
            cond = main["predictions"]["literal"]
            row(
                "persistent",
                title,
                label,
                n,
                len(f["solvers"]) - 2,
                f"{t['all']['any_seed']}/{t['all']['n']}",
                f"{main['any_seed']}/{main['n']}",
                f"{t['001_screened']['any_seed']}/{t['001_screened']['n']}"
                if task != "tab" and t["001_screened"]["n"]
                else "--",
                *[num(cond[k]["pp"], 1) for k in ("old", "rule", "screen")],
            )


def transfer():
    occ = v4("crossover/occurrence_sql_3s")
    v4("crossover_lock")
    for key in occ["receipts"]:
        v4(("crossover/checks/" if key.startswith("sql_") else "transport/") + key)
    for key in occ["primary"]:
        v4("crossover/" + key[:-5])
    for s, solver in [("qwen3", "Qwen"), ("gemma412", "Gemma")]:
        if s != "qwen3":
            line("public")
            line("publicpolicy")
        for t, task in [("bird", "BIRD"), ("spider", "Spider")]:
            for m, model in [("qwen3", "Qwen"), ("o37", "OLMo")]:
                r = v4(f"crossover/{t}_{m}_3s")
                item = r["results"]["success"][s]
                six = item["six"]
                evt = six["positive"]
                row("public", task, model, solver, sum(six["both"]["counts"]),
                    "/".join(map(str, evt["counts"])), sum(six["reverse"]["counts"]),
                    sum(six["copies"]["counts"]), evt["any_seed"], evt["all_seeds"],
                    ci(six["net"], "simultaneous6"), ci(item["later"]["net"], "simultaneous6"))
                p = item["policies"]
                h = item["order_diagnostic"]["randomized"]["n32"]["0.5"]
                row("publicpolicy", task, model, solver, *[
                    num(p[a][k]["point"]) for a in ("first", "last")
                    for k in ("solo", "assisted", "fallback")],
                    num(2 + (p["first"]["extra"]["point"] + p["last"]["extra"]["point"]) / 200),
                    num(h["accuracy"]["point"]), ci(h["gain"]), num(h["vs_direct"]["point"]))




def main():
    transfer()
    supporting()
    train, d = getdata()
    pairdata(train, d)
    free()
    others()
    teaser(v4("crossover/occurrence_sql_3s")["results"]["success"]["combined"]["qwen3"])
    calibration(d)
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
