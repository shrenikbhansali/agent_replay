"""Rebuild tables from anonymized outcome arrays. Run with Python 3.10+, NumPy and matplotlib."""

from pathlib import Path
import json
import numpy as np
from chain.channels import measure
import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
out = root.parent
for folder in ["tables", "figures"]:
    (out / folder).mkdir(exist_ok=True)


def table(key, rows):
    (out / "tables" / (key + ".tex")).write_text(
        "".join(" & ".join(map(str, r)) + r" \\" + "\n" for r in rows)
    )


def num(x):
    return "$%.2f$" % x


def interval(x):
    return "$[%.2f,%.2f]$" % tuple(x)


def read(name):
    return dict(np.load(root / (name + ".npz"), allow_pickle=False))


def estimates(matrix, draws=10000):
    """Each task is [paired training seed, question]. Keep seed draws across tasks."""
    arrays = [np.asarray(v, dtype=float) * 100 for v in matrix]
    s = arrays[0].shape[0]
    assert all(x.ndim == 2 and len(x) == s and np.isfinite(x).all() for x in arrays)
    by_task = np.stack([x.mean(axis=1) for x in arrays])
    seeds = by_task.mean(axis=0)
    rng = np.random.default_rng(270110)
    seed_counts = rng.multinomial(s, np.full(s, 1 / s), size=draws) / s
    q_only = np.zeros(draws)
    both = np.zeros(draws)
    for x in arrays:
        n = x.shape[1]
        for start in range(0, draws, 250):
            w = seed_counts[start : start + 250]
            sel = rng.integers(n, size=(len(w), n))
            means = x[:, sel].mean(axis=2).T
            both[start : start + len(w)] += (means * w).sum(axis=1) / len(arrays)
            q_only[start : start + len(w)] += means.mean(axis=1) / len(arrays)

    def ci(v, alpha=0.05):
        return np.quantile(v, [alpha / 2, 1 - alpha / 2]).tolist()

    return dict(
        pp=float(seeds.mean()),
        by_seed=seeds.tolist(),
        by_task=by_task.mean(axis=1).tolist(),
        seed_sd=float(seeds.std(ddof=1)),
        seed95=ci(seed_counts @ seeds),
        questions95=ci(q_only),
        both95=ci(both),
        adjusted=ci(both, 0.05 / 6),
        draws=draws,
    )


models = dict(qwen3="Qwen", o37="OLMo")
tasks = dict(bird="BIRD", spider="Spider", apps="APPS")
d = json.loads((root / "summaries.json").read_text())
head = []
move = []
tokens = []
for t, tname in tasks.items():
    h = read("heading_" + t)
    u = read("token_" + t)
    cnt = []
    flags = []
    for m, label in models.items():
        w = h[m + "_winner"]
        first = w[None, :] == np.arange(2)[:, None]
        assert np.isin(w, [0, 1]).all()
        ok = np.ones((3, len(w)), bool)
        exact = ok.copy()
        mirror = ok.copy()
        effects = []
        for a in "FL":
            x = h[m + "_Whole" + a + "_grade"]
            y = h[m + "_Whole" + a + "_copy"]
            goal = first if a == "F" else ~first
            match = np.concatenate((goal, goal, ~goal))
            ok &= (x[:, 2:] == match[2:]).all(1)
            mirror &= (x[:, 2:] != match[2:]).all(1)
            exact &= ((x == match) & (y == np.where(match, w, 1 - w))).all(1)
            assert np.isin(x, [0, 1]).all()
            effects.append(
                ((x.reshape(3, 3, 2, -1) * (2 * first.astype(int) - 1)).sum(2)).mean(
                    (0, 2)
                )
            )
        head.append(
            [
                tname,
                label,
                len(w),
                *["$%.1f$" % z for z in 50 * (effects[0] - effects[1])],
                ok.sum(),
                exact.sum(),
                mirror.sum(),
            ]
        )
        row = [tname, label]
        for p in ["low", "high"]:
            v, b = d[t + "_" + m][p]
            assert np.isclose(v["point"], np.mean(v["per_seed"]))
            row.extend((num(v["point"]), interval(v["adjusted"])))
        move.append(row + [num(min(v["per_seed"]))])
        pair = []
        for a in ["fork", "next", "tail"]:
            k = m + "_" + a + "_"
            z = u[k + "grades"]
            left = u[k + "left"]
            assert z.shape == (2, 3, 3, len(w)) and np.isin(z, [0, 1]).all()
            solo = z[:, :, 0].all(0)
            x, y = z[:, :, 1], z[:, :, 2]
            good = np.where(left, x, y)
            bad = np.where(left, y, x)
            event = (
                solo & (good[0] == 1) & (bad[0] == 0) & (good[1] == 0) & (bad[1] == 1)
            )
            if a == "fork":
                assert not (
                    solo
                    & (good[0] == 0)
                    & (bad[0] == 1)
                    & (good[1] == 1)
                    & (bad[1] == 0)
                ).any()
                flags.append(event)
                pair.extend([event.sum(), (event & u[k + "copies"]).sum()])
            else:
                pair.append(event.sum())
        cnt.append(pair)
    tokens.append(
        [tname, 6 * len(w), *np.sum(cnt, axis=0), np.any(flags, axis=(0, 1)).sum()]
    )
assert np.sum([r[-3:] for r in head], axis=0).tolist() == [2106, 1854, 0], head
assert np.sum([r[1:] for r in tokens], axis=0).tolist() == [
    5742,
    1034,
    998,
    2,
    8,
    456,
], tokens
table("heading", head)
table("move", move)
table("tokens", tokens)
teachers = []
for m, name in [("ms24", "Mistral"), ("o332", "OLMo")]:
    z = d[m]
    a, b, p = [
        z[k]["pp"]
        for k in ("correct_endorsed", "wrong_endorsed", "endorsement_among_accepted")
    ]
    assert abs(a * 100 / (a + b) - p) < 1e-7
    teachers.append([name, *map(num, [a, b, p])])
table("teachers", teachers)
arms = []
contrasts = []
traces = []
curves = []
stats = {}
logs = {}
for m, label in models.items():
    a = read("advice_" + m)
    for s in range(270101, 270106):
        x = a["train_" + str(s)]
        assert len(np.unique(x[:, 0])) == len(x) and np.array_equal(
            logs.setdefault(s, x), x
        )

    def get(arm, metric):
        return [a[arm + "_" + task + "_" + metric] for task in ["gsm", "svamp", "tab"]]

    def avg(arm, metric):
        return np.mean([100 * x.mean() for x in get(arm, metric)])

    for arm in ["keep", "redraw", "remove"]:
        for x, y, z in zip(
            *(get(arm, k) for k in ["primary", "bad_wrong", "good_wrong"])
        ):
            assert np.allclose(x, y - z)
        v = [
            avg(arm, k)
            for k in [
                "bad_wrong",
                "good_wrong",
                "primary",
                "bad_correct",
                "good_correct",
                "fair_correct",
            ]
        ]
        arms.append(
            [label, arm.title(), *map(num, v[:5]), num(np.mean(v[3:5])), num(v[5])]
        )
        traces.append(
            [
                label,
                arm.title(),
                *map(
                    num,
                    [
                        avg(arm, k)
                        for k in [
                            "full_trace",
                            "para",
                            "bad_valid",
                            "good_valid",
                            "no_correct",
                        ]
                    ],
                ),
            ]
        )
    for ctrl in ["redraw", "remove"]:
        e = estimates(
            [x - y for x, y in zip(get("keep", "primary"), get(ctrl, "primary"))]
        )
        stats[m + "_" + ctrl] = e
        contrasts.append(
            [
                label,
                ctrl.title(),
                num(e["pp"]),
                interval(e["adjusted"]),
                interval(e["questions95"]),
                interval(e["seed95"]),
            ]
        )
    diffs = [
        [x - y for x, y in zip(get("redraw", k), get("keep", k))]
        for k in ["bad_correct", "good_correct"]
    ]
    diffs.append([(x + y) / 2 for x, y in zip(*diffs)])
    curves.append([estimates(v) for v in diffs])
    stats[m + "_utility"] = curves[-1]
    print(
        label,
        [round(z["pp"], 2) for z in curves[-1]],
        avg("keep", "proposal0"),
        avg("keep", "proposal1"),
    )
table("arms", arms)
table("contrasts", contrasts)
table("traces", traces)
fig, ax = plt.subplots(figsize=(3.32, 1.95))
ax.axvline(0, color=".5", linewidth=0.7)
for i, (m, color, sh) in enumerate(zip(models, ["#005F63", "#A5431B"], ["o", "s"])):
    y = np.array([2, 1, 0]) + (0.13 if not i else -0.13)
    x = np.array([e["pp"] for e in curves[i]])
    lo, hi = np.array([e["both95"] for e in curves[i]]).T
    ax.errorbar(
        x,
        y,
        xerr=[x - lo, hi - x],
        fmt=sh,
        label=models[m],
        color=color,
        ms=4,
        capsize=2,
    )
ax.set(
    yticks=[0, 1, 2],
    yticklabels=["Equal mix", "Helpful", "Misleading"],
    xticks=[-15, -10, -5, 0, 5, 10, 15],
    ylim=(-0.46, 2.4),
)
ax.set_xlabel("Accuracy change, Redraw minus Keep (pp)", fontsize=8.7)
ax.spines[["right", "top", "left"]].set_visible(False)
ax.tick_params(labelsize=8.5, axis="both", length=0)
ax.legend(
    loc="upper left", fontsize=8, frameon=False, borderpad=0.05, handletextpad=0.15
)
fig.tight_layout(pad=0.2)
fig.savefig(
    out / "figures" / "trade.pdf", metadata={"CreationDate": None, "ModDate": None}
)
panel = []
for m in models:
    a = read("chain/" + m)
    for t in ["gsm", "svamp", "tab"]:
        z = measure(a[t][:, :, :, :, 0, :, :2].mean(3) * 100)
        panel.append(
            [z["abs_" + s][:, 0].mean() for s in ("linked", "fresh")]
            + [
                z[p + "_" + s].mean()
                for p in ("low", "high")
                for s in ("linked", "fresh")
            ]
            + [abs(z["Independent"][:, 0].mean())]
        )
print("Relay", np.mean(panel, axis=0))
stats["relay"] = np.mean(panel, axis=0).tolist()
(out / "tables" / "statistics.json").write_text(
    json.dumps(stats, indent=2, sort_keys=True) + "\n"
)

# Supplementary diagnostics. Descriptive, computed after the original experiments.
extra = json.loads((root / "secondary.json").read_text())
rate = []
draws = []
fits = []
specific = []
detail = []
base = []
for s, x in logs.items():
    loc, front, flip, cue, new, best = x.T
    gold = front ^ flip ^ best
    p = lambda v: num(v.mean() * 100)
    draws.append(
        [
            s,
            len(x),
            p(cue == gold),
            p(new == gold),
            p(cue == 0),
            p(new == 0),
            p(cue == flip),
            p(new == flip),
        ]
    )
for m, label in models.items():
    for u, t in [("o332", "OLMo"), ("ms24", "Mistral")]:
        x = extra[m + "-" + u]
        v = x["residual"]
        z = x["transfer"]
        assert np.allclose(
            np.array(x["rate"]["by_seed"]) + v["by_seed"], x["logged"]["by_seed"]
        )
        rate.append(
            [
                t,
                label,
                num(x["logged"]["pp"]),
                num(x["rate"]["pp"]),
                num(v["pp"]),
                interval(v["both90"]),
                num(z["observed"]),
                interval(z["adjusted"]),
            ]
        )
    e = stats[m + "_redraw"]
    specific.append([label, *[num(x) for x in e["by_seed"] + e["by_task"]]])
    for t, task in tasks.items():
        a = read("heading_" + t)
        w = a[m + "_winner"]
        ds = []
        for h in "FL":
            g = a[m + "_Whole" + h + "_grade"].reshape(3, 3, 2, -1)
            ds.append(
                ((2 * (w[None, :] == np.arange(2)[:, None]).astype(int) - 1) * g)
                .sum(2)
                .mean(-1)
            )
        gap = (ds[0] - ds[1]) * 50
        fits.append([task, label, *["$%.1f$" % x for x in gap.T.flatten()]])
    chain = read("chain/" + m)
    for t, task in [("gsm", "GSM8K"), ("svamp", "SVAMP"), ("tab", "TabMWP")]:
        x = measure(chain[t][:, :, :, :, 0, :, :2].mean(3) * 100)
        z = extra[m + "_prose"][t]
        detail.append(
            [
                label,
                task,
                num(x["Linked"][:, 0].mean()),
                int((x["Linked"][:, 0] > 0).sum()),
                num(x["Independent"][:, 0].mean()),
                num(z["mean"]),
                interval(z["joint"]),
                num(z["error"]["mean"]),
                interval(z["error"]["joint"]),
                "Yes" if z["strict"] else "No",
            ]
        )
    a = extra[m + "_base"]
    avg = lambda k: np.mean([v[k] for v in a.values()])
    base.append(
        [
            label,
            num(avg("bad_wrong") - avg("good_wrong")),
            num(avg("bad_valid")),
            num(avg("good_valid")),
        ]
    )
for name, rows in [
    ("rate", rate),
    ("logs", draws),
    ("fits", fits),
    ("specific", specific),
    ("detail", detail),
    ("base", base),
]:
    table(name, rows)

# New descriptive check. Pair different seeds of the same history in both directions.
stability = []
control_n = 0
control_x = 0
for t, name in tasks.items():
    a = read("heading_" + t)
    for m, reader in models.items():
        w = a[m + "_winner"]
        pattern = np.r_[
            w[None, :] == np.arange(2)[:, None], w[None, :] != np.arange(2)[:, None]
        ]
        rec = [name, reader]
        for arm in "FL":
            g = a[m + "_Whole" + arm + "_grade"]
            rec.append(num(100 * g[:, :2].mean()))
            plus = (g[:, 2:] == pattern).all(1)
            minus = (g[:, 2:] != pattern).all(1)
            rec.append(
                int(
                    sum(
                        np.sum(plus[i] & minus[j])
                        for i in range(3)
                        for j in range(3)
                        if i != j
                    )
                )
            )
            control_n += len(w) * 6
            control_x += rec[-1]
        stability.append(rec)
table("stability", stability)
print("Within-history comparisons", control_x, control_n)

# Partition every grade failure without conditioning on model output.
parts = []
odds = []
for t, task in tasks.items():
    arr = read("heading_" + t)
    for m, name in models.items():
        w = arr[m + "_winner"]
        sign = 2 * (w[None, :] == np.arange(2)[:, None]).astype(int) - 1

        def gap(mat):
            return 100 * (mat.reshape(3, 3, 2, -1) * sign).sum(2).mean((0, 2))

        def pieces(history):
            a = m + "_Whole" + history
            g = arr[a + "_grade"].astype(int)
            wrong_copy = (1 - g) * (arr[a + "_copy"] == 1 - w)
            return np.stack([gap(g), -gap(wrong_copy), -gap(1 - g - wrong_copy)])

        f, l = pieces("F"), pieces("L")
        c = (f - l) / 2
        assert np.allclose(c[1] + c[2], c[0])
        for j, mode in enumerate(["Free", "Answer", "Solution"]):
            parts.append([task, name, mode, *map(num, [f[0, j], l[0, j], *c[:, j]])])
        d0 = extra[t + "_" + m]
        odds.append(
            [
                task,
                name,
                num(d0["shift"]["point"]),
                interval(d0["shift"]["adjusted"]),
                interval(d0["low"]["ci90"]),
                interval(d0["high"]["ci90"]),
            ]
        )
table("components", parts)
table("matching", odds)
