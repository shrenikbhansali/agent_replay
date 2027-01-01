"""Portable replication from binary grades and the B1 lock. Also descriptive utility diagnostics."""

from pathlib import Path
import csv, json
import numpy as np

H = Path(__file__).resolve().parent
R = H / "reports"


def data(p):
    return json.loads(p.read_text())


def fmt(a):
    return f"{a:.2f}"


def ci(a):
    return "[" + ", ".join(map(fmt, a)) + "]"


def row(*fields):
    lines.append("| " + " | ".join(map(str, fields)) + " |")


def start(*fields):
    row(*fields)
    row(*(["---"] * len(fields)))


z = data(H / "protocols/B1.json")
b = data(R / "B1.json")
refs = data(R / "B1_reference.json")
with (R / "B1_grades.csv").open() as f:
    rows = list(csv.DictReader(f))


def col(k):
    return np.array([int(r[k]) for r in rows])


assert len(set(r["id"] for r in rows)) == len(rows) == z["n"] == 1536
groups, idx = np.unique([r["article"] for r in rows], return_inverse=True)
assert len(groups) == 48
bins = col("quartile") - 1
scores = {
    a: np.array([[col(f"{a}_{s}_{k}") for k in z["rank_order"]] for s in z["seeds"]])
    * 100.0
    for a in z["arms"]
}
delta = scores["keep"] - scores["redraw"]
n = 10000
rng = np.random.default_rng(382021)
w = rng.multinomial(48, np.ones(48) / 48, size=n)
q = rng.multinomial(5, np.ones(5) / 5, size=n) / 5


def stats(x, mask=None):
    g = np.eye(48)[idx]
    if mask is not None:
        g = g * mask[:, None]
    return (q * ((x @ g) @ w.T).T).sum(1) / (w @ g.sum(0))


def pct(v):
    return np.quantile(v, [0.025, 0.975])


main = delta[:, 0] - delta[:, 1]
assert np.allclose(pct(stats(main)), b["primary"]["joint"])
lines = [
    "# B1 outcome tables",
    "",
    "The article and paired-seed bootstrap uses 10,000 paired draws. All accuracy differences are percentage points. The primary test uses the change in the top-minus-second accuracy gap. The assignment effect at each rank is Keep minus Redraw. Ranks refer to retrieved paragraphs, with no rank number visible to the learner.",
    "",
]
start(
    "Contrast", "Mean", "Paired fit values", "Joint 95%", "Fits only", "Articles only"
)
for name in ["primary", "native", "alternate"]:
    a = b[name]
    row(
        name,
        fmt(a["estimate"]),
        ", ".join(map(fmt, a["fits"])),
        ci(a["joint"]),
        ci(a["fits95"]),
        ci(a["articles95"]),
    )
lines += [
    "",
    "## All locked forecasts",
    "",
    "The primary predictive score is macro MAE across eight dependent cells. Sign has a neutral class below one point in absolute value. Every method predicts all eight cells. The last column gives Bonferroni-adjusted intervals for audit MAE minus comparator MAE across eight comparisons.",
    "",
]
start(
    "Forecast",
    "MAE",
    "Bootstrap range 95%",
    "Signs of 8",
    "Neutral calls",
    "Absolute rank-mean errors",
    "Audit difference",
)
truth = np.array(
    [[v[mask].mean() for v in delta.mean(0)] for mask in [bins == i for i in range(4)]]
)
assert np.allclose(truth, b["cells"])
for key, a in sorted(b["predictions"].items(), key=lambda x: x[1]["mae"]):
    p = np.array(z["estimates"][key])
    assert np.isclose(abs(p - truth).mean(), a["mae"])
    row(
        key,
        fmt(a["mae"]),
        ci(a["interval"]),
        a["correct_signs"],
        (abs(p) < 1).sum(),
        ", ".join(map(fmt, a["rank_errors"])),
        ci(a["audit_minus_this"]) if key != "audit" else "—",
    )
lines += [
    "",
    "Use the lock JSON for the other point forecasts and B1.json for each absolute error. Bootstrap ranges around noisy absolute scores can be asymmetric. The paired differences are used for the gate.",
    "",
]
start(
    "Margin quartile",
    "Rank",
    "Questions",
    "Support on calibration",
    "Support on test",
    "Forecast",
    "Observed",
    "Observed 95%",
)
for i in range(4):
    mask = bins == i
    for k in [0, 1]:
        d = delta[:, k]
        limits = pct(stats(d, mask))
        assert np.allclose(limits, [v[i][k] for v in b["cell95"]])
        row(
            i + 1,
            k + 1,
            mask.sum(),
            fmt(z["support"][i][k] * 100),
            fmt(100 * col(f"answer_at_rank{k+1}")[mask].mean()),
            fmt(z["estimates"]["audit"][i][k]),
            fmt(truth[i, k]),
            ci(limits),
        )
lines += [
    "",
    "## Utility on the entire sample",
    "",
    "Exact match and token F1 are percentages. Each audit contrast uses a 98.75% interval within rank, correcting for four alternatives. F1 is descriptive. The fixed unadapted model has no passages in the unaided row.",
    "",
]
start(
    "Policy",
    "Rank 1 EM",
    "Rank 2 EM",
    "Rank 1 F1",
    "Rank 2 F1",
    "Audit minus arm rank 1",
    "Audit minus arm rank 2",
)
for a in z["arms"]:
    v = b["policies"][a]
    assert np.allclose(scores[a].mean((0, 2)), v["accuracy"])
    for j in range(2):
        t = stats(scores["audit"][:, j] - scores[a][:, j])
        assert np.allclose(
            np.quantile(t, [0.00625, 0.99375]), v["audit_minus_arm"][j]["joint"]
        )
    row(
        a,
        *map(fmt, v["accuracy"] + v["f1"]),
        *(
            fmt(u["estimate"]) + " " + ci(u["joint"]) if a != "audit" else "—"
            for u in v["audit_minus_arm"]
        ),
    )
f = refs["grades"]
row(
    "Frozen",
    *[fmt(f[k][m]) for m in ["passed", "f1"] for k in z["rank_order"]],
    "—",
    "—",
)
row(
    "Frozen unaided",
    fmt(f["unaided"]["passed"]),
    "—",
    fmt(f["unaided"]["f1"]),
    "—",
    "—",
    "—",
)
lines += [
    "",
    "## Secondary diagnostic after opening B1",
    "",
    "The comparison below is exploratory. Support means literal normalized occurrence of an annotated answer in the top-ranked passage. It is an imperfect proxy, particularly for short answers. These strata are determined with test annotations for analysis only. They were never available to the policy.",
    "",
]
start("Top document", "N", *z["arms"], "Keep minus Redraw", "Paired 95%")
for m in [1, 0]:
    mask = col("answer_at_rank1") == m
    row(
        "Contains answer" if m else "No answer match",
        mask.sum(),
        *[fmt(v[:, 0, mask].mean()) for v in scores.values()],
        fmt(delta[:, 0, mask].mean()),
        ci(pct(stats(delta[:, 0], mask))),
    )
lines += [
    "",
    "Only the mixture of the fixed two rank populations is linear. The sensitivity table below switches the retrieval rank independently of the question. It cannot price arbitrary changes of difficulty or retrieval model. These are descriptive scenarios.",
    "",
]
start("Probability of rank 1", *z["arms"])
for p in [0, 0.25, 0.50, 0.75, 0.90, 1.0]:
    row(
        fmt(p),
        *[fmt(np.average(a.mean((0, 2)), weights=[p, 1 - p])) for a in scores.values()],
    )
lines += [
    "",
    "Additional post hoc contrast for interpreting the simple gate. No equivalence inference is authorized from these unadjusted ranges.",
    "",
]
for k in [0, 1]:
    x = scores["gate"][:, k] - scores["keep"][:, k]
    lines.append(
        f"* Rank {k+1} Gate minus Keep is {fmt(x.mean())} pp with a descriptive 95% interval of {ci(pct(stats(x)))}."
    )
(R / "B1_tables.md").write_text("\n".join(lines) + "\n")
