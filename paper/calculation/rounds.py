"""Tables for independent practice and the unpaired, single-issuance experiment."""

from collections import defaultdict
from pathlib import Path

TESTS = ("gsm", "svamp", "tab", "asdiv", "singleop", "svamp_one", "tab_single")
LABELS = dict(
    zip(
        TESTS,
        ("GSM8K", "SVAMP", "TabMWP", "ASDiv", "SingleOp", "SVAMP-1", "Tab-1"),
        strict=True,
    )
)
FAMILY = {"o37": "OLMo", "qwen3": "Qwen", "ms24": "Mistral", "phi14": "Phi-4"}
MODELS = ("o37", "qwen3")


def tables(g, official, table, fmt, ci):
    location = Path(__file__).resolve().parents[2] / "results/v4"
    dash = r"\textendash{}"
    rows = defaultdict(list)
    meta = dict(
        issueN=len(g.issuance),
        taughtN=0,
        practiceN=0,
        recheckOLMo=dash,
        recheckQwen=dash,
    )

    def denom(v):
        return f"{v:,}"

    def limits(v):
        return fmt(min(v)) + " to " + fmt(max(v)) if v else dash

    def percent(a, b):
        return fmt(100 * a / b) if b else dash

    def put(tag, group, contents):
        if group and rows[tag]:
            rows[tag].append(r"\midrule")
        rows[tag].append(contents)

    # Recover format checks for all enrollees, not just the retained rows.
    for j, tag in enumerate(FAMILY):
        for label, policy in (
            (("Earlier", "forkF"), ("Later", "forkL"))
            if j < 2
            else (("Stock", "stock"),)
        ):
            for n in (1, 2, 3):
                key = f"{tag}_{policy}_{191000+n}"
                if key not in g.issuance:
                    assert g.pilot or n > 1
                    continue
                counts = g.issuance[key]
                stem = "logged_teacher/bank/" + key
                report = official.report(stem)
                assert all(counts[k] == report[k] for k in counts)
                stats = "logged_teacher/format/" + key
                if (location / (stats + ".json")).exists():
                    details = official.report(stats)["teacher"]
                    assert details["verification"] == official.files[stem + ".json"]
                    assert details["verified"] == counts["retained"]
                    assert details["n"] == 5425
                else:
                    assert g.pilot
                    details = defaultdict(lambda: dash)
                a = counts["all"]
                b = counts["used"]
                assert a["none"]["passing"] == 0
                first = [FAMILY[tag], label, n]
                put(
                    "issuance",
                    n == 1,
                    first
                    + [details[k] for k in ("terminated", "numeric", "correct_final")]
                    + [a[k]["passing"] for k in ("single", "identical", "distinct")]
                    + [
                        counts["retained"],
                        counts["n"],
                        sum(v["reordered"] for v in b.values()),
                    ],
                )
                asgn = first.copy()
                for name in ("single", "distinct"):
                    u, v = a[name], b[name]
                    asgn.extend(
                        [
                            u["teacher"]["first_kept"],
                            u["passing"],
                            percent(u["teacher"]["first_kept"], u["passing"]),
                            v["n"],
                        ]
                    )
                    for who in ("teacher", "independent"):
                        asgn.append(percent(v[who]["first_kept"], v["n"]))
                put("issuelink", n == 1, asgn)

    def cell(a, k, full=False):
        y = a[k]
        v = fmt(y["mean"])
        if not full:
            return v
        return v + " " + ci(y, "joint")

    for m in MODELS:
        tag = "practice-" + m
        if tag not in g.later:
            assert g.pilot
            continue
        doc, _, z = g.later[tag]
        r = official.report(doc)
        count = z["gsm"].shape[0]
        meta["practiceN"] += count
        other = next(u for u in MODELS if u != m)
        # These are repeated outputs of the same fitted schedules.
        for n in range(1, count + 1):
            src = official.report("answer_practice/bank/" + m + "_" + str(186000 + n))
            sched = src["schedules"]
            assert sched["WF"]["steps"] == sched["VisibleF"]["steps"]
            for k in ("WF", "WL", "WDraw"):
                assert sched[k]["tokens"] == sched["WF"]["tokens"]
            rest = [sched[k] for k in ("VisibleF", "VisibleL", "BareF", "BareL")]
            assert all(x["tokens"] == rest[0]["tokens"] for x in rest)
            put(
                "extraschedule",
                n == 1,
                [
                    FAMILY[m],
                    FAMILY[other],
                    n,
                    src["n"],
                    sched["WF"]["steps"],
                    denom(sched["WF"]["tokens"]),
                    denom(rest[0]["tokens"]),
                    sum(
                        r["audit"]["weights_agree"][k + "_" + str(186000 + n)]
                        for k in ("WF", "WL", "WDraw")
                    ),
                ],
            )
        same = r["audit"]["repeat"]
        for j, test in enumerate(TESTS):
            rec = r["panels"][test]
            a = rec["values"]
            head = [FAMILY[other], LABELS[test]]
            for idxcol, phase in enumerate(("direct", "work")):
                name = phase + "_"
                marker = [*head, "D" if idxcol == 0 else "W"]
                put(
                    "extrastudy",
                    j in (0, 3) and idxcol == 0,
                    marker
                    + [
                        cell(a, name + key + "_" + k)
                        for key in ("W", "Bare", "Visible")
                        for k in ("C", "E")
                    ]
                    + [
                        cell(a, name + "Bare_minus_Visible_" + k, True)
                        for k in ("C", "E")
                    ],
                )
                effects = [
                    cell(a, name + arm + "_" + k)
                    for arm in ("assign", "Bare_mean", "Visible_mean")
                    for k in ("C", "E")
                ]
                strict = [
                    fmt(
                        100
                        - (
                            a[name + arm + "F_valid"]["mean"]
                            + a[name + arm + "L_valid"]["mean"]
                        )
                        / 2
                    )
                    for arm in ("W", "Bare", "Visible")
                ]
                put(
                    "extracost",
                    j in (0, 3) and idxcol == 0,
                    marker
                    + effects
                    + [cell(a, name + "draw_gain_" + k) for k in ("C", "E")]
                    + strict,
                )
                loose = [
                    cell(a, name + arm + "_" + k)
                    for arm in ("W", "Bare", "Visible")
                    for k in ("R", "T")
                ]
                put(
                    "extraloose",
                    j in (0, 3) and idxcol == 0,
                    marker
                    + loose
                    + [cell(a, name + arm + "_C", True) for arm in ("W", "Visible")],
                )
            for idx, key in enumerate(
                (
                    "direct_W",
                    "direct_W_minus_Visible",
                    "direct_Bare_minus_Visible",
                    "work_Visible",
                    "attenuation_W_minus_Visible",
                    "attenuation_Bare_minus_Visible",
                )
            ):
                sig = rec["tests"][key]
                c, e = (a[key + "_" + k] for k in ("C", "E"))
                assert sig["supported"] == (
                    min(c["joint"][0], e["joint"][0], *c["fits"]) > 0
                )
                if 3 <= j <= 5:
                    put(
                        "extratests",
                        idx == 0,
                        head
                        + [
                            [
                                "Direct",
                                "Direct W$-$V",
                                "Direct B$-$V",
                                "Work V",
                                "Diff. W$-$V",
                                "Diff. B$-$V",
                            ][idx],
                            cell(a, key + "_C", True),
                            cell(a, key + "_E", True),
                            ", ".join(map(fmt, c["fits"])),
                            "yes" if sig["supported"] else "no",
                        ],
                    )
        meta["practiced" + FAMILY[other]] = count
        meta["recheck" + FAMILY[other]] = percent(
            sum(x["match"] for x in same.values()), sum(x["n"] for x in same.values())
        )
        for j, name in enumerate(("W", "Bare", "Visible")):
            for mode in ("work", "direct"):
                meta["additional" + FAMILY[other] + mode + name] = limits(
                    [
                        r["panels"][t]["values"][mode + "_" + name + "_C"]["mean"]
                        for t in TESTS[3:6]
                    ]
                )

    for m in FAMILY:
        for reader in MODELS:
            tag = f"logged-{m}-{reader}"
            if tag not in g.later:
                continue
            doc, _, z = g.later[tag]
            raw = official.report(doc)
            n = raw["fits"]
            assert n == z["gsm"].shape[0] and n in (1, 3)
            teachers = z["gsm"].shape[1]
            assert teachers == (2 if m in MODELS else 1)
            meta["taughtN"] += n
            if m == "ms24" and n == 3:
                assert raw["decision"]["supported"] == 0
                assert not any(p["supported"] for p in raw["panels"].values())
            for j, test in enumerate(TESTS[:6]):
                p = raw["panels"][test]
                a = p["values"]
                key = [FAMILY[m], FAMILY[reader], n, LABELS[test]]
                put(
                    "issuedelta",
                    j == 0,
                    key
                    + [
                        cell(a, "work_" + k + "_" + idxcol)
                        for k in ("Linked", "Independent")
                        for idxcol in ("C", "E")
                    ]
                    + [cell(a, "work_delta_" + k, True) for k in ("C", "E")]
                    + [p.get("supported", dash)],
                )
                put(
                    "issuecost",
                    j == 0,
                    key
                    + [
                        cell(a, "work_" + k + "_mean_" + idxcol)
                        for k in ("Linked", "Independent")
                        for idxcol in ("C", "E", "V")
                    ]
                    + [
                        cell(a, "work_gain_C", True),
                        cell(a, "work_delta_P"),
                        cell(a, "work_delta_W"),
                    ],
                )
                put(
                    "issuedirect",
                    j == 0,
                    key
                    + [
                        cell(a, "direct_" + k + "_" + idxcol)
                        for k in ("Linked", "Independent")
                        for idxcol in ("C", "E")
                    ]
                    + [cell(a, "direct_delta_" + k, True) for k in ("C", "E")]
                    + [cell(a, "direct_gain_C")],
                )
                for i, history in enumerate(
                    ("F", "L") if teachers == 2 else ("stock",)
                ):
                    put(
                        "issuehist",
                        i == 0 and j == 0,
                        key
                        + [history.capitalize()]
                        + [
                            cell(a, "work_" + history + "_" + k + "_" + idxcol)
                            for k in ("Linked", "Independent")
                            for idxcol in ("C", "E", "mean_C")
                        ]
                        + [cell(a, "work_" + history + "_delta_C", True)],
                    )
            meta["impact" + FAMILY[m].replace("-4", "Four") + FAMILY[reader]] = limits(
                [raw["panels"][t]["values"]["work_delta_C"]["mean"] for t in TESTS[:3]]
            )

    for key in (
        "issuance",
        "issuelink",
        "extraschedule",
        "extrastudy",
        "extracost",
        "extraloose",
        "extratests",
        "issuedelta",
        "issuecost",
        "issuedirect",
        "issuehist",
    ):
        table(key, rows[key])
    table("issuemacros", [r"\newcommand{\%s}{%s}" % (k, v) for k, v in meta.items()])
