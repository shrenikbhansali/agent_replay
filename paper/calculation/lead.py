"""Exhibits for the prompt manipulation, including both preregistered judges."""

from pathlib import Path
from hashlib import sha256
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "results/v4"
JUDGES = ("ms24", "o332")
STUDENTS = ("o37", "qwen3")
TASKS = ("gsm", "svamp", "tab")
N = (247, 181, 496)
NAMES = dict(
    ms24="Mistral",
    o332="OLMo",
    o37="OLMo",
    qwen3="Qwen",
    gsm="GSM8K",
    svamp="SVAMP",
    tab="TabMWP",
)
INK = "#102C3E"
AB = "#006D78"
BA = "#9F3C09"
GRAY = "#445C68"


def schematic(data, save):
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(3.22, 3.30))
    a = fig.add_axes((0, 0, 1, 1))
    a.set(xlim=(0, 1), ylim=(0, 1))
    a.axis("off")

    def text(x, y, t, fs=8.2, b=False, c=INK, ha="left"):
        a.text(
            x,
            y,
            t,
            ha=ha,
            va="center",
            weight="bold" if b else "normal",
            color=c,
            fontsize=fs,
        )

    text(0.01, 0.965, "What the judge sees", 9, True)
    text(0.01, 0.892, "Six boxes each hold 7 pens and 3 pencils.", 8.0)
    text(0.01, 0.833, "How many writing implements in all?", 8.0)
    for j, (left, clr, bg) in enumerate(
        ((0.008, AB, "#E5F3F2"), (0.518, BA, "#FAECE5"))
    ):
        a.add_patch(plt.Rectangle((left, 0.623), 0.474, 0.156, color=bg, lw=0))
        for k, (op, y) in enumerate((("6 × (7 + 3)", 0.736), ("6 × 7 + 6 × 3", 0.662))):
            text(left + 0.021, y, ("AB" if not j else "BA")[k] + ".", 8.2, True, clr)
            text(left + 0.115, y, op, 8.2, j == k, INK)
    text(0.01, 0.556, "What the student learns to write", 9, True)
    text(0.238, 0.483, "10, 60", 9, True, AB, "center")
    text(0.754, 0.483, "42, 18, 60", 9, True, BA, "center")
    a.plot([0.015, 0.985], [0.421, 0.421], color="#B5C8CD", lw=0.85)
    text(0.01, 0.353, "GSM8K", 8.3, True)
    text(0.22, 0.353, "Advantage of correct proposal first", 7.95)
    text(0.015, 0.285, "Student", 7.45, False, GRAY)
    text(0.28, 0.285, "B above A", 7.45, True, BA)
    text(0.751, 0.285, "A above B", 7.45, True, AB)

    def pos(x):
        return 0.565 + x * 0.0081

    a.plot([pos(0), pos(0)], [0.055, 0.258], lw=0.8, color="#84A0A9", zorder=0)
    text(pos(0), 0.027, "0", 7, False, GRAY, "center")
    for r, y in zip(STUDENTS, (0.195, 0.094), strict=True):
        row = data["ms24", r, "gsm"]["contrast"]
        text(0.015, y, NAMES[r], 8.1, True)
        u, v = (row["correct_" + h]["mean"] for h in ("BA", "AB"))
        assert -34 < u < 0 < v < 42
        a.plot([pos(u), pos(v)], [y, y], lw=1.15, color="#8EA4AB")
        for val, color, marker, sign in ((u, BA, "s", -1), (v, AB, "o", 1)):
            a.plot(pos(val), y, marker=marker, markersize=4.4, color=color)
            text(
                pos(val) + sign * 0.026,
                y,
                ("{:+.1f}".format(val)).replace("-", "−"),
                8.1,
                True,
                color,
                "left" if sign > 0 else "right",
            )
    save("letters", fig)


def tables(g, official, table, fmt, ci, save):
    def choose(stem):
        return 1 if g.pilot and not (REPORT / (stem + "3.json")).is_file() else 3

    n = choose("judge_letters/paths/full_")
    rec = official.report("judge_letters/paths/full_" + str(n))
    assert (
        rec["metrics"]
        == sha256((ROOT / "demo/calculation/letter_paths.py").read_bytes()).hexdigest()
    )
    values = {"frontSeeds": n, "frontDen": f"{2*n*sum(N):,}"}
    rows, extra, events, history = [], [], [], []
    ps = {}
    for m in JUDGES:
        flags = []
        for j, r in enumerate(STUDENTS):
            k = m + "_" + r
            path = f"judge_letters/summary/{k}_{n}"
            result = official.report(path)
            assert official.files[path + ".json"] == rec["sources"][k]
            assignment = official.report(f"judge_letters/group/{k}")["assignment"]
            assert assignment["d"] == assignment["e"] == 1
            for i, t in enumerate(TASKS):
                p = result["panels"][t]
                ps[m, r, t] = p
                u = rec["measurements"][k][t]
                assert p["n"] == N[i] and u["n"] == p["n"] and u["samples"] == 10000
                a = p["contrast"]
                b = p["levels"]
                e = u["events"]
                x = u["contrast"]
                raw = a["correct_raw"]
                matched = a["correct_matched"]
                assert np.allclose(
                    np.array(raw["fits"]),
                    np.array(matched["fits"])
                    + np.array(a["correct_remainder"]["fits"]),
                )
                name = [
                    NAMES[m] if i + j == 0 else "",
                    NAMES[r] if not i else "",
                    NAMES[t],
                ]
                if i == j == 0:
                    for target in (rows, extra, events, history):
                        if target:
                            target.append(r"\midrule")

                def point(z):
                    return fmt(z["mean"])

                def claim(z):
                    return point(z) + " " + ci(z)

                rows.append(
                    name
                    + [point(a["correct_" + arm]) for arm in ("AB", "BA")]
                    + [
                        claim(raw),
                        point(a["error_raw"]),
                        claim(matched),
                        point(a["error_matched"]),
                        point(b["average_change"]),
                    ]
                )
                extra.append(
                    name
                    + [
                        claim(x["correct_raw"]),
                        claim(x["error_raw"]),
                        claim(x["correct_matched"]),
                        claim(x["error_matched"]),
                    ]
                )
                events.append(
                    name
                    + [
                        e[endpoint][item]["total"]
                        for item in ("total", "first", "second", "both")
                        for endpoint in (
                            "result",
                            "result_reverse",
                            "path",
                            "path_reverse",
                        )
                    ]
                )
                history.append(
                    name
                    + [
                        fmt(q)
                        for f in (
                            "correct_raw",
                            "error_raw",
                            "correct_matched",
                            "error_matched",
                        )
                        for q in a[f]["fits"]
                    ]
                    + [""] * (12 - 4 * n)
                )
                flags.append(p["decision"])
                if m == "ms24" and t == "gsm":
                    for h in ("AB", "BA", "Match"):
                        v = NAMES[r] + h
                        values["frontGap" + v] = point(a["correct_" + h])
                        values["frontMean" + v] = fmt(b[h + "_average"]["mean"], 2)
                if m == "ms24" and r == "o37" and t == "gsm":
                    values["frontAverageShift"] = fmt(
                        abs(b["AB_average"]["mean"] - b["BA_average"]["mean"]), 2
                    )
                    for h in ("AB", "BA"):
                        avg = a["correct_" + h + "_mean"]["mean"]
                        half = a["correct_" + h]["mean"] / 2
                        values["front" + h + "First"] = fmt(avg + half)
                        values["front" + h + "Last"] = fmt(avg - half)
        vals = [rec["measurements"][m + "_" + r][t] for r in STUDENTS for t in TASKS]
        group = NAMES[m]
        for endpoint, what in zip(
            ("result", "result_reverse", "path", "path_reverse"),
            ("Ends", "EndsRev", "Paths", "PathsRev"),
            strict=True,
        ):
            for k, category in (("total", "All"), ("both", "Held")):
                z = [v["events"][endpoint][k] for v in vals]
                values["front" + group + what + category] = sum(w["total"] for w in z)
                values["front" + group + what + category + "Every"] = sum(
                    w["every"] for w in z
                )
        for part, tgt in (("total", "Total"), ("matched", "Match")):
            signs = [z[part]["supported"] for z in flags]
            values["front" + group + tgt] = sum(signs)
            values["front" + group + tgt + "OLMo"] = sum(signs[:3])
            values["front" + group + tgt + "Qwen"] = sum(signs[3:])
            values["front" + group + tgt + "Claim"] = int(
                min(sum(signs[:3]), sum(signs[3:])) >= 2
            )
        for h, tgt in (
            ("correct_raw", "Accuracy"),
            ("correct_matched", "Same"),
            ("error_raw", "Error"),
        ):
            z = [ps[m, r, t]["contrast"][h]["mean"] for r in STUDENTS for t in TASKS]
            values["front" + group + tgt] = fmt(min(z)) + " to " + fmt(max(z))
            if h != "correct_matched":
                q = [v["contrast"][h]["mean"] for v in vals]
                values["front" + group + "Path" + tgt] = (
                    fmt(min(q)) + " to " + fmt(max(q))
                )
    schematic(ps, save)
    table("mainlabels", rows)
    table("pathletter", extra)
    table("pathlettercounts", events)
    table("pathletterfits", history)
    table(
        "labelstory",
        [
            r"\newcommand{" + "\\" + k + "}{" + str(v) + "}"
            for k, v in sorted(values.items())
        ],
    )


def one_view(g, official, table, fmt, ci):
    """Same downstream questions, one presentation per training question."""

    def order(keys):
        if g.pilot and any(not (REPORT / (p + "3.json")).exists() for p in keys):
            return 1
        return 3

    def point(v):
        return fmt(v["mean"])

    def interval(v):
        return point(v) + " " + ci(v, "joint")

    def spread(vals):
        return fmt(min(vals)) + " to " + fmt(max(vals))

    pairs = {
        (j, r): f"chooser/results/{j}_{r}_single_" for j in JUDGES for r in STUDENTS
    }
    fit = order([*pairs.values(), "letter_forecast/reports/original_"])
    single = official.report("letter_forecast/reports/original_" + str(fit))["result"]
    assert single["fits"] == fit and not single["primary"]
    rows = []
    macros = {"viewFits": fit}
    for m in JUDGES:
        hs = []
        gr = []
        passed = []
        for s in STUDENTS:
            report = official.report(pairs[m, s] + str(fit))
            assert report["sign"] == 1
            for i, t in enumerate(TASKS):
                p = report["panels"][t]
                v = p["effects"]["values"]
                x = p["levels"]["values"]
                assert p["effects"]["n"] == N[i]
                proxy = single["panels"]["/".join((m, s, t))]["value"]
                assert np.allclose(v["Shared_accuracy"]["fits"], proxy["AB"]["fits"])
                if not i and m == "ms24":
                    macros["oneDisplay" + NAMES[s] + "First"] = point(proxy["AB"])
                    macros["oneDisplay" + NAMES[s] + "Last"] = point(proxy["BA"])
                assert np.allclose(
                    (
                        np.array(v["Shared_accuracy"]["fits"])
                        - np.array(v["Crossed_accuracy"]["fits"])
                    )
                    / 2,
                    v["signed_accuracy"]["fits"],
                )
                if i == 0 and s == STUDENTS[0] and rows:
                    rows.append(r"\midrule")
                rows.append(
                    [
                        NAMES[m] if i == 0 and s == STUDENTS[0] else "",
                        NAMES[s] if i == 0 else "",
                        NAMES[t],
                    ]
                    + [
                        point(v[q + "_accuracy"])
                        for q in ("Shared", "Crossed", "Independent")
                    ]
                    + [
                        point(proxy["BA"]),
                        point(proxy["H"]),
                        interval(v["signed_accuracy"]),
                        point(v["signed_error"]),
                        point(x["Shared_avg"]),
                        point(x["independent_gain_avg"]),
                    ]
                )
                hs.append(v["signed_accuracy"]["mean"])
                gr.append(x["independent_gain_avg"]["mean"])
                passed.append(p["decision"])
        macros.update(
            {
                "view" + NAMES[m] + k: v
                for k, v in dict(
                    Contrast=spread(hs),
                    Cost=spread(gr),
                    Signal=sum(int(q["signal"]) for q in passed),
                    Useful=sum(int(q["accuracy_and_order"]) for q in passed),
                ).items()
            }
        )
    table("views", rows)
    rows = []
    pairs = {k: f"logged_teacher/results/{k}_" for k in ("o37_qwen3", "qwen3_o37")}
    n = order(pairs.values())
    macros["onceFits"] = n
    for k in pairs:
        m, s = k.split("_")
        report = official.report(pairs[k] + str(n))
        if rows:
            rows.append(r"\midrule")
        for i, t in enumerate(TASKS):
            p = report["panels"][t]
            assert p["n"] == N[i]
            v = p["values"]
            assert np.allclose(
                np.array(v["work_Linked_C"]["fits"])
                - np.array(v["work_Independent_C"]["fits"]),
                v["work_delta_C"]["fits"],
            )
            rows.append(
                [NAMES[m] if not i else "", NAMES[s] if not i else "", NAMES[t]]
                + [
                    point(v["work_" + q])
                    for q in (
                        "Linked_C",
                        "Independent_C",
                        "Linked_E",
                        "Independent_E",
                        "gain_C",
                    )
                ]
            )
        for name, key, items in (
            ("Shared", "Linked_C", TASKS),
            ("Draw", "Independent_C", TASKS),
            ("One", "Independent_C", ("asdiv", "singleop", "svamp_one")),
        ):
            macros["once" + NAMES[s] + name] = spread(
                [report["panels"][t]["values"]["work_" + key]["mean"] for t in items]
            )
    example = official.report(pairs["qwen3_o37"] + str(n))["panels"]["singleop"]
    macros["onceSingleRuns"] = ", ".join(
        fmt(x) for x in example["values"]["work_Independent_C"]["fits"]
    )
    table("once", rows)
    table(
        "viewnotes",
        [
            r"\newcommand{" + "\\" + k + "}{" + str(v) + "}"
            for k, v in sorted(macros.items())
        ],
    )


def recorded(official, table, fmt, ci):
    rows = []
    for s in STUDENTS:
        stem = "wild/" + s + "_all_3s"
        report = official.report(stem)
        assert (
            official.files[stem + ".json"]
            == official.report("public_derivations/" + s + "_all_3")["inputs"]
        )
        block = report["results"]["all"]
        assert block["n"] == 640
        out = [NAMES[s]]
        for test in ("Logged_Draw", "Early_Late"):
            gap = block["contrasts"][test]["gap"]
            assert len(gap["each"]) == 3 and np.isclose(
                gap["estimate"], np.mean(gap["each"])
            )
            assert (min(gap["each"]) < 0 < max(gap["each"])) == (test == "Logged_Draw")
            out.extend([fmt(gap["estimate"], 2), ci(gap, "adjusted2", 2)])
        rows.append(out)
    table("recorded", rows)
    summary = {}
    for s in STUDENTS:
        stem = f"wild_factorial/{s}_factorial_3s"
        report = official.report(stem)
        assert (
            official.files[stem + ".json"]
            == official.report(f"public_derivations/{s}_factorial_3")["inputs"]
        )
        block = report["results"]["all"]
        assert block["n"] == 640
        # Compare full alternatives at their assigned frequencies. Distinguish
        # changes in mean accuracy from changes in the first-versus-last gap.
        values = block["statistics"]
        p = block["history"]["Logged_Whole"]["mean"]
        assert np.allclose(
            p["each"],
            np.subtract(
                values["Logged"]["mean"]["each"], values["Whole"]["mean"]["each"]
            ),
        )
        assert len(p["each"]) == 3 and np.isclose(np.mean(p["each"]), p["estimate"])
        summary["whole" + NAMES[s] + "Cost"] = fmt(p["estimate"], 2)
        summary["whole" + NAMES[s] + "Interval"] = ci(p, "adjusted2", 2)
        q = block["history"]["Restore_Whole"]["gap"]
        assert q["adjusted2"][0] < 0 < q["adjusted2"][1]
        summary["restored" + NAMES[s]] = fmt(q["estimate"], 2)
    counts = []
    supported = 0
    public = []
    for s in STUDENTS:
        n = next(
            (n for n in (3, 1) if (REPORT / f"public_order/{s}_{n}.json").is_file()), 0
        )
        counts.append(n)
        line = [NAMES[s]]
        if not n:
            line += [r"\textendash"] * 6
        else:
            z = official.report(f"public_order/{s}_{n}")["results"]["all"]
            assert z["n"] == 640
            values = z["statistics"]
            a, b = [values[k]["gap"]["estimate"] for k in ("Logged", "Reflect")]
            effect = z["contrasts"]["Logged_Reflect"]
            assert (
                np.isclose(a - b, effect["gap"]["estimate"])
                and len(effect["gap"]["each"]) == n
            )
            supported += int(
                n == 3
                and min(effect["gap"]["each"]) > 0
                and effect["gap"]["adjusted2"][0] > 0
            )
            summary["reflection" + NAMES[s]] = fmt(a - b)
            for size, label in [("two", "Two"), ("many", "Many")]:
                split = official.report(f"public_order/{s}_{n}")["results"][size]
                assert split["n"] == (501 if size == "two" else 139)
                if size == "many":
                    entry = split["contrasts"]["Logged_Reflect"]["mean"]
                    summary["reflection" + NAMES[s] + "Loss"] = fmt(entry["estimate"])
                summary["reflection" + NAMES[s] + label] = fmt(
                    split["contrasts"]["Logged_Reflect"]["gap"]["estimate"]
                )
            lab = official.report("wild/" + s + "_all_3s")["results"]["all"][
                "statistics"
            ]["Logged"]["gap"]["each"]
            assert np.allclose(lab[:n], values["Logged"]["gap"]["each"])
            line += [
                n,
                fmt(a),
                fmt(b),
                fmt(a - b) + " " + ci(effect["gap"], "adjusted2"),
                fmt(-effect["original"]["estimate"]),
                fmt(-effect["mean"]["estimate"]),
            ]
        public.append(line)
    table("reflected", public)
    summary.update(reflectionN=min(counts), reflectionSupported=supported)
    table("reflection", [r"\newcommand{\%s}{%s}" % item for item in summary.items()])
