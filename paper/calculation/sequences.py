"""Tables for prospectively scored judges, two generations, ordinary answers and practice."""

from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from lead import ROOT, REPORT, TASKS, STUDENTS, NAMES, N

NAMES = {
    **NAMES,
    "gr8": "Granite",
    "phi14": "Phi",
    "q314": "Qwen",
    "gemma412": "Gemma",
    "asdiv": "ASDiv",
    "singleop": "SingleOp",
    "svamp_one": "SVAMP-1",
    "tab_single": "Tab-1",
}
ONE = ("asdiv", "singleop", "svamp_one")
COUNT = dict(zip(TASKS + ONE + ("tab_single",), N + (568, 417, 270, 137), strict=True))
AUX = ("W", "Solve16", "Echo16", "Copy16", "SolveAll", "EchoAll", "CopyAll")
HERE = Path(__file__).resolve().parent


def validate(official, g):
    """Bind estimates to the portable replay without relying on the filename."""
    if g.pilot:
        return {}
    receipt = official.report("sequences/complete_3")
    path = HERE / "sequences.zip"
    assert receipt["archive"] == sha256(path.read_bytes()).hexdigest()
    assert (
        receipt["generator"]
        == sha256(
            (ROOT / "demo/calculation/sequence_release.py").read_bytes()
        ).hexdigest()
    )
    with ZipFile(path) as z:
        assert z.testzip() is None and len(z.namelist()) == len(set(z.namelist()))
        sums = {r[66:]: r[:64] for r in z.read("SHA256SUMS").decode().splitlines()}
        assert set(z.namelist()) == set(sums) | {"SHA256SUMS"}
        for file, code in sums.items():
            assert code == sha256(z.read(file)).hexdigest()
        assert json.loads(z.read("series.json")) == receipt["series"]
        assert (
            sums["forecasts.json"]
            == receipt["frozen"]
            == sha256(
                (REPORT / "letter_forecast/predictions.json").read_bytes()
            ).hexdigest()
        )
        for file, h in receipt["utility"].items():
            path = (
                ROOT / "demo/calculation"
                if file == "sequence_check.py"
                else ROOT / "src/v4"
            ) / file
            assert h == sums[file] == sha256(path.read_bytes()).hexdigest()
    return {k: v for k, v in receipt["series"].items() if k != "assignments"}


def tables(g, official, table, fmt, ci):
    proof = validate(official, g)
    notes = {}

    def get(s, id, n):
        path = f"{s}_{n}"
        x = official.report(path)
        if not g.pilot:
            ref = proof.pop(id)
            assert ref["fits"] == n and ref["report"] == official.files[path + ".json"]
        return x

    def fits(keys, default=3):
        if not g.pilot:
            return default
        for n in (3, 1):
            if all((REPORT / f"{key}_{n}.json").exists() for key in keys):
                return n
        return 0

    def value(z):
        return fmt(z["mean"])

    def band(z, k="joint"):
        return value(z) + " " + ci(z, k)

    def put(key, x):
        assert key not in notes
        notes[key] = int(x) if isinstance(x, bool) else x

    def pack(name, rows):
        if rows:
            table(name, rows)

    def span(a):
        return fmt(min(a)) + " to " + fmt(max(a))

    def tiers():
        r = []
        for id in ("original", "new"):
            stem = "letter_forecast/reports/" + id
            n = fits([stem])
            put("seq" + id.title(), n)
            if not n:
                continue
            raw = get(stem, "forecast-" + id, n)["result"]
            assert raw["fits"] == n and raw["primary"] == (id == "new")
            assert raw["n"] == 8029 and raw["draws"] == 10000
            for m in raw["judges"]:
                if r:
                    r.append(r"\midrule")
                for s in STUDENTS:
                    for i, t in enumerate(TASKS):
                        v = raw["panels"]["/".join((m, s, t))]
                        row = [
                            NAMES[m] if s == STUDENTS[0] and not i else "",
                            NAMES[s] if not i else "",
                            NAMES[t],
                        ]
                        for metric in ("value", "wrong"):
                            a = v[metric]
                            expect = a["expected"]["scaled"]
                            actual = a["H"]
                            assert len(actual["fits"]) == n
                            assert np.allclose(
                                np.array(a["AB"]["fits"]) - a["BA"]["fits"],
                                2 * np.array(actual["fits"]),
                            )
                            assert np.isclose(
                                a["residual"]["mean"], actual["mean"] - expect
                            )
                            row.extend(
                                [
                                    value(a["AB"]),
                                    value(a["BA"]),
                                    fmt(expect),
                                    band(actual, "adjusted"),
                                    value(a["residual"]),
                                ]
                            )
                        r.append(row)
            if id == "original":
                continue
            frozen = official.report("letter_forecast/predictions")
            rows = []
            for model in sorted(raw["judges"], key=lambda m: -frozen["judges"][m]["d"]):
                row = [NAMES[model], fmt(100 * frozen["judges"][model]["d"])]
                for s in STUDENTS:
                    terms = [
                        raw["panels"]["/".join((model, s, t))]["value"] for t in TASKS
                    ]
                    y = [a["expected"]["scaled"] for a in terms]
                    assert y == [
                        frozen["forecasts"]["/".join((model, s, t, "value"))]["scaled"]
                        for t in TASKS
                    ]
                    row.extend(
                        [fmt(np.mean(y)), fmt(np.mean([a["H"]["mean"] for a in terms]))]
                    )
                rows.append(row)
            assert len(rows) == 4
            pack("newjudges", rows)
            import forecast_check

            if g.pilot:
                subset, worst = forecast_check.compare(raw, frozen)
            else:
                subset, worst = forecast_check.verify(
                    raw, frozen, HERE / "sequences.zip"
                )
            little = []
            for omit in raw["judges"]:
                row = [NAMES[omit]]
                for e in ("value", "wrong"):
                    f, c, p = subset[omit, e]
                    row.extend((fmt(f, 2), fmt(c, 2), fmt(p)))
                little.append(row)
            pack("omitjudge", little)
            for e, key in (("value", "Accuracy"), ("wrong", "Error")):
                a, b = worst[e][-2:]
                put("seq" + key + "Rank", fmt(subset[None, e][2]))
                put("seq" + key + "High", fmt(abs(a - b)))
                put("seq" + key + "Which", ", ".join(NAMES[z] for z in worst[e][:3]))
                put("seq" + key + "Estimate", fmt(a))
                put("seq" + key + "Truth", fmt(b))
                f, c, _ = subset["q314", e]
                put("seq" + key + "Without", fmt(f, 2))
                put("seq" + key + "Versus", fmt(c, 2))
            comp = []
            put("seqJoint", int(raw["success"]))
            for label, k in [("Accuracy", "value"), ("Error", "wrong")]:
                outcome = raw["tests"][k]
                put("seq" + label + "Pass", int(outcome["passes"]))
                data = outcome["results"]
                for code, name in zip(
                    ("scaled", "common", "zero", "full", "observed", "hindsight"),
                    ("Scaled", "Mean", "Zero", "Extreme", "AB only", "Hindsight"),
                    strict=True,
                ):
                    cells = data["combined"][code]
                    comp.append(
                        [
                            label if code == "scaled" else "",
                            name,
                            fmt(cells["mae"]["mean"], 2),
                            ci(cells["mae"], "ci95", 2),
                            *(
                                [r"\textendash"] * 2
                                if code == "scaled"
                                else [
                                    fmt(cells["gain_mae"]["mean"], 2),
                                    ci(cells["gain_mae"], "ci95", 2),
                                ]
                            ),
                            *[
                                fmt(100 * data[a][code]["ranking"]["mean"])
                                for a in ("combined", *STUDENTS)
                            ],
                            value(cells["max_regret"]),
                            value(cells["min_regret"]),
                        ]
                    )
                c = data["combined"]
                for tag, name in [
                    ("scaled", "MAE"),
                    ("common", "Common"),
                    ("zero", "Zero"),
                ]:
                    put("seq" + label + name, fmt(c[tag]["mae"]["mean"], 2))
                put("seq" + label + "Gain", ci(c["common"]["gain_mae"], "ci95", 2))
                for model in STUDENTS:
                    put(
                        "seq" + label + NAMES[model],
                        fmt(100 * data[model]["scaled"]["ranking"]["mean"]),
                    )
                if k == "value":
                    comp.append(r"\midrule")
            pack("predicttests", comp)
        pack("predictrows", r)

    def prose():
        root = "judge_prose/results/"
        n = fits([root + m for m in STUDENTS])
        put("seqProse", n)
        if not n:
            return
        rows = []
        comp = []
        diagnostic = []
        widths = []
        totals = []
        for m in STUDENTS:
            z = get(root + m, "prose-" + m, n)["reported"]
            totals.append([z["passed"], z["competitive"]])
            for i, t in enumerate(TASKS):
                a = z["panels"][t]
                assert (
                    a["scores"]["n"] == N[i]
                    and a["comparison"]["n"] == (1319, 1000, 1000)[i]
                )
                v = a["scores"]["values"]
                u = a["comparison"]["values"]
                assert np.allclose(
                    np.array(v["AB_gap_C"]["fits"]) - v["BA_gap_C"]["fits"],
                    2 * np.array(v["C"]["fits"]),
                )
                widths.append(v["C"]["mean"])
                diagnostic.append(
                    [NAMES[m] if not i else "", NAMES[t]]
                    + [
                        value(v[q + "_" + tag])
                        for tag in ("capped", "verbose", "lenient")
                        for q in ("AB", "BA")
                    ]
                    + [band(v["loose_" + u]) for u in "CE"]
                    + [sum(a["counts"][k]["per"]) for k in ("aligned", "mirror")]
                    + [value(u[q + "_invalid"]) for q in ("AB", "BA")]
                )
                label = [NAMES[m] if not i else "", NAMES[t]]
                rows.append(
                    label
                    + [value(v["AB_gap_C"]), value(v["BA_gap_C"])]
                    + [band(v[key]) for key in ("C", "E", "prose_C", "prose_E")]
                    + [int(a["strict"])]
                )
                comp.append(
                    label
                    + [
                        value(u[key])
                        for key in ("AB", "BA", "solo", "both", "AB_prose", "BA_prose")
                    ]
                    + [
                        band(u[k + "_vs_" + q])
                        for k in ("AB", "BA")
                        for q in ("solo", "both")
                    ]
                    + [int(a["competitive"])]
                )
        put("seqProseRange", span(widths))
        put("seqProsePassed", int(np.array(totals)[:, 0].sum()))
        put("seqCompetitive", int(np.array(totals)[:, 1].sum()))
        pack("prosenew", rows)
        pack("prosereference", comp)
        pack("prosevalid", diagnostic)

    def chain():
        root = "two_generations/reports/"
        n = fits([root + m for m in STUDENTS])
        put("seqChain", n)
        if not n:
            return
        counts = []
        main = []
        aux = []
        levels = []
        flags = []
        whole = []
        final = []
        for m in STUDENTS:
            records = get(root + m, "chain-" + m, n)
            other = records["last"]
            assert other in STUDENTS and other != m and records["middle"] == m
            for j in range(n):
                bank = official.report(f"two_generations/bank/{m}_{193001+j}")
                assert bank["eligible"]
                tally = bank["counts"]
                assert tally["tie_kept"] == sum(
                    tally.get(z, 0)
                    for z in ("predicted", "opposite", "constant", "common_priority")
                )
                counts.append(
                    [NAMES[m], NAMES[other], j + 1]
                    + [
                        tally.get(key, 0)
                        for key in (
                            "tie_asked",
                            "tie_pass",
                            "tie_match",
                            "tie_kept",
                            "single_asked",
                            "single_pass",
                            "single_kept",
                            "predicted",
                            "opposite",
                            "constant",
                            "common_priority",
                        )
                    ]
                )
            for i, t in enumerate(TASKS + ONE):
                p = records["panels"][t]
                assert p["n"] == COUNT[t] and p["draws"] == 10000
                v = p["values"]
                assert np.isclose(
                    v["direct_difference_C"]["mean"],
                    v["last_direct_C"]["mean"] - v["middle_direct_C"]["mean"],
                )
                label = [
                    NAMES[m] if not i else "",
                    NAMES[other] if not i else "",
                    NAMES[t],
                ]
                rows = [main, aux, levels]
                if not i and main:
                    for row in rows:
                        row.append(r"\midrule")
                main.append(
                    label
                    + [value(v["middle_work_C"]), value(v["middle_direct_C"])]
                    + [
                        band(v["last_" + u + "_" + e])
                        for u in ["work", "direct"]
                        for e in "CE"
                    ]
                )
                aux.append(
                    label
                    + [
                        band(v[a + "_" + e])
                        for a in ["middle_direct", "direct_difference"]
                        for e in "CE"
                    ]
                    + [int(p["tests"][key]) for key in ("work", "direct", "missed")]
                )
                levels.append(
                    label
                    + [
                        value(v[f"{g}_{u}_{a}_correct"])
                        for u in ("work", "direct")
                        for g in ("middle", "last")
                        for a in (["AB", "BA", "Draw"] if g == "last" else ["AB", "BA"])
                    ]
                )
                if t in TASKS:
                    whole.append(v["last_work_C"]["mean"])
                    if not i and final:
                        final.append(r"\midrule")
                    a, b, d = [
                        v[f"last_work_{h}_correct_gap"] for h in ("AB", "BA", "Draw")
                    ]
                    assert np.allclose(
                        np.array(a["fits"]) - b["fits"],
                        2 * np.array(v["last_work_C"]["fits"]),
                    )
                    final.append(
                        label
                        + [
                            value(a),
                            value(b),
                            value(d),
                            band(v["last_work_C"]),
                            value(v["last_work_E"]),
                        ]
                    )
            examples = [records["panels"][t] for t in ONE]
            for stage in ("middle", "last"):
                effects = [p["values"][stage + "_direct_C"]["mean"] for p in examples]
                put("seq" + NAMES[m] + stage.title() + "Direct", span(effects))
            put(
                "seq" + NAMES[m] + "FirstWork",
                sum(p["tests"]["first_work"] for p in examples),
            )
            put(
                "seq" + NAMES[m] + "OnCorrect",
                sum(p["tests"]["on_correct"] for p in examples),
            )
            flags.append(records["counts"])
        for k in ("work", "direct", "missed"):
            put("seqChain" + k.title(), sum(f[k] for f in flags))
        put("seqChainRange", span(whole))
        pack("chainfront", final)
        pack("chainbank", counts)
        pack("chainpass", main)
        pack("chainlimits", aux)
        pack("chainlevels", levels)

    def format_practice():
        root = "format_practice/"
        keys = [root + m for m in STUDENTS]
        n = fits(
            keys,
            3
            if not g.pilot and any(official.report(s + "_1")["advance"] for s in keys)
            else 1,
        )
        put("seqPractice", n)
        if not n:
            return
        compact = []
        detail = []
        for m in STUDENTS:
            records = get(root + m, "format-" + m, n)
            s = records["student"]
            assert s in STUDENTS and s != m
            if compact:
                compact.append(r"\midrule")
            for t in TASKS + ONE + ("tab_single",):
                p = records["panels"][t]
                assert p["n"] == COUNT[t] and p["fits"] == n
                v = p["values"]
                compact.append(
                    [NAMES[s], NAMES[t]]
                    + [value(v[k + "_direct_C"]) for k in AUX]
                    + [value(v[k + "_work_C"]) for k in AUX]
                )
                if t not in ONE:
                    continue
                if detail:
                    detail.append(r"\midrule")
                for i, k in enumerate(AUX[1:]):
                    label = [NAMES[s] if not i else "", NAMES[t] if not i else "", k]
                    q = k + "_direct_"
                    detail.append(
                        label
                        + [
                            band(v[q + a])
                            for a in (
                                "dropC",
                                "dropE",
                                "specificC",
                                "specificE",
                                "gain",
                            )
                        ]
                        + [int(p["tests"][k]["selective"])]
                    )
        pack("formatlevels", compact)
        pack("formatpasses", detail)

    tiers()
    prose()
    chain()
    format_practice()
    assert not proof
    table(
        "seqnotes",
        [
            r"\newcommand{" + "\\" + k + "}{" + str(v) + "}"
            for k, v in sorted(notes.items())
        ],
    )
