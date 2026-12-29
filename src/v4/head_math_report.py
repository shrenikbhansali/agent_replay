"""Matched contrasts and probability bounds for whole numerical outputs with a heading."""

from argparse import ArgumentParser
import numpy as np
from tiebench import load_json, save_json, hx, sha256_file
from . import (
    head_math as d,
    head_math_run as run,
    head_math_check as check,
    explain_report,
)
from .order_inputs import digest


def collect(m, seeds):
    sources = {}
    blocks = {t: [] for t in d.TESTS}
    labels = {}
    for s in seeds:
        early = set()
        late = set()
        for arm in d.ARMS:
            folder, cfg = run.station(m, arm, s)
            path = d.OUT / "checks" / (folder.name + ".json")
            proof = load_json(path)
            assert proof["program"] == sha256_file(check.__file__)
            assert proof["parser"] == sha256_file(check.path_check.__file__)
            assert proof["protocol"] == d.PLAN and (
                proof["reader"],
                proof["arm"],
                proof["seed"],
            ) == (m, arm, s)
            assert sha256_file(folder / "complete.json") == proof["source"]
            assert load_json(folder / "complete.json")["config"] == cfg
            assert sha256_file(folder / "scores.npz") == proof["scores"]
            early.add(proof["early"])
            late.add(proof["late"])
            sources[folder.name] = sha256_file(path)
            with np.load(folder / "scores.npz", allow_pickle=False) as f:
                assert digest(dict(f)) == proof["digest"]
                for t in blocks:
                    a = f[t]
                    p = proof["panels"][t]
                    assert p["ids"] == labels.setdefault(t, p["ids"])
                    assert p["n"] == len(a) and p["cells"] == a.sum(0).tolist()
                    blocks[t].append(a)
        assert len(early) == 1 and len(late) == 3
    return {
        k: np.array(b).reshape(len(seeds), 3, len(b[0]), 2, 2, 3, len(check.FIELDS))
        for k, b in blocks.items()
    }, sources


def scores(data):
    # fit, training condition, problem, work/direct, correct first/last, free/Answer/Solution, field
    result = {}
    x = dict(zip(check.FIELDS, np.moveaxis(data, -1, 0), strict=True))
    switches = {}

    def average(z):
        return z[:, :2].mean((1, 3))

    def assignment(z, rev=False):
        if rev:
            return (z[:, 0, :, 1] + z[:, 1, :, 0]) / 2
        return (z[:, 0, :, 0] + z[:, 1, :, 1]) / 2

    def effect(z):
        return assignment(z) - assignment(z, True)

    for mo, style in enumerate(("work", "direct")):
        for ip, pre in enumerate(("free", "answer", "solution")):
            z = {k: v[:, :, :, mo, :, ip] for k, v in x.items()}
            prefix = style + "_" + pre + "_"
            row = {}
            for j, name in enumerate(("F", "L", "independent")):
                valid = z["right"][:, j]
                row[name + "_mean"] = valid.mean(-1)
                row[name + "_gap"] = valid[..., 0] - valid[..., 1]
                row[name + "_wrong"] = z["other_value"][:, j].mean(-1)
                row[name + "_title"] = z["answer_title"][:, j].mean(-1)
            for k in (
                "right",
                "last",
                "format",
                "multi",
                "cap",
                "other_value",
                "header",
                "answer_title",
                "solution_title",
                "answer_mass",
                "solution_mass",
                "right_mass",
                "other_mass",
            ):
                row["mean_" + k] = average(z[k])
            r = z["right"]
            w = z["other_value"]
            a = z["right_mass"]
            b = z["other_mass"]
            row["C"] = effect(r)
            row["W"] = -effect(w)
            row["last"] = effect(z["last"])
            row["coverage"] = average(a + b)
            row["mass"] = effect(a)
            row["mass_wrong"] = -effect(b)
            row["lower"] = assignment(a) - assignment(1 - b, True)
            row["upper"] = assignment(1 - b) - assignment(a, True)
            assert (row["lower"] <= row["mass"] + 1e-6).all() and (
                row["mass"] <= row["upper"] + 1e-6
            ).all()
            row["all"] = r[:, :2].prod((1, 3))
            row["aligned"] = (
                r[:, 0, :, 0] * w[:, 0, :, 1] * w[:, 1, :, 0] * r[:, 1, :, 1]
            )
            row["reverse"] = (
                r[:, 0, :, 1] * w[:, 0, :, 0] * w[:, 1, :, 1] * r[:, 1, :, 0]
            )
            switches[style, pre] = row
            result.update({prefix + k: v for k, v in row.items()})
        a, b = [switches[style, q] for q in ("answer", "solution")]
        for label in ("C", "W", "mass", "last"):
            result[style + "_diff_" + label] = a[label] - b[label]
        result[style + "_joint"] = a["aligned"] * b["reverse"]
        result[style + "_mirror"] = a["reverse"] * b["aligned"]
    solved = switches["direct", "answer"]["all"] * switches["direct", "solution"]["all"]
    result["direct_all"] = solved
    result["qualified"] = solved * result["work_joint"]
    result["qualified_mirror"] = solved * result["work_mirror"]
    return result


def flags(stats):
    r = stats["values"]

    def enough(name, sign=1):
        low, high = r[name]["joint"]
        return min(low * sign, high * sign) > 0

    def narrow(name):
        return max(map(abs, r[name]["joint"])) < 5

    a, b, c, e = [
        r["work_" + v]["mean"]
        for v in ("answer_C", "solution_C", "answer_W", "solution_W")
    ]
    passed = all(
        enough(v, s)
        for v, s in [
            ("work_answer_C", 1),
            ("work_solution_C", -1),
            ("work_answer_W", 1),
            ("work_solution_W", -1),
            ("work_diff_C", 1),
        ]
    )
    paired = passed and min(r["work_diff_C"]["fits"]) > 0
    generated = (
        enough("work_free_C")
        and enough("work_free_W")
        and min(r["work_free_C"]["fits"]) > 0
        and r["work_free_mean_answer_title"]["mean"] > 50
    )
    return dict(
        five=bool(a > 5 and b < -5),
        ten=bool(a - b > 10 and c > 0 and e < 0),
        forced=bool(paired),
        specific=bool(
            paired and narrow("direct_answer_C") and narrow("direct_solution_C")
        ),
        greedy=bool(generated),
        sampled=bool(enough("work_free_lower")),
        sampled_titles=bool(
            enough("work_answer_lower") and enough("work_solution_upper", -1)
        ),
        cancellation=bool(
            r["work_free_lower"]["joint"][0] > -5
            and r["work_free_upper"]["joint"][1] < 5
        ),
    )


def report(m, n, verify):
    seeds = d.SEEDS[:n]
    tables, sources = collect(m, seeds)
    results = {}
    for j, t in enumerate(d.TESTS):
        stats = explain_report.stats(
            scores(tables[t]), 183501 + j, 2 if t == "add" else 6, 10000
        )
        results[t] = dict(stats=stats, criteria=flags(stats))
        print(
            m,
            t,
            [
                round(stats["values"]["work_" + p + "_C"]["mean"], 1)
                for p in ("answer", "solution", "free")
            ],
        )

    def passed(k):
        return sum(results[t]["criteria"][k] for t in d.TESTS if t != "add") >= 2

    output = dict(
        reader=m,
        protocol=d.PLAN,
        seeds=list(seeds),
        program=sha256_file(__file__),
        sampling=sha256_file(explain_report.__file__),
        sources=sources,
        panels=results,
        advance=bool(passed("five") or passed("ten")),
    )
    target = d.OUT / f"{m}_{n}.json"
    if not verify and not target.exists():
        save_json(target, output)
    assert load_json(target) == output
    print(target.name, hx(output), output["advance"])


if __name__ == "__main__":
    a = ArgumentParser()
    a.add_argument("m", choices=d.p.READERS)
    a.add_argument("n", type=int, choices=[1, 3])
    a.add_argument("--verify", action="store_true")
    report(**vars(a.parse_args()))
