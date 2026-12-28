"""Where a change of valid work order enters the final score."""

from argparse import ArgumentParser
import numpy as np
from tiebench import hx, sha256_file, save_json, load_json
from . import ROOT, round_report as parent
from .explain_report import stats

d = parent.d
PLAN = "499c87e136355bfea8526f573f35832905fcf984b4616f064a126ca0c9aa670e"
OUT = d.OUT / "subtotal"


def measurements(v):
    def f(k):
        return v[:, :2, ..., parent.audit.FIELDS.index(k)].astype(float)

    y = f("correct")
    at = f("subtotal0")
    bt = f("subtotal1")
    p = at + bt
    assert np.all(p <= 1)
    u = y * (1 - p)
    failed = p * (1 - y)
    assert np.array_equal(y, p + u - failed)
    two = f("trace0") + f("trace1")
    assert (two <= p * y).all()
    flag = np.eye(2).reshape(1, 2, 1, 2)
    a, b = f("forced0"), f("forced1")
    sub0, sub1 = f("single0"), f("single1")
    prefer = flag * a + (1 - flag) * b
    contra = (1 - flag) * a + flag * b
    fresh = at * sub0 + bt * sub1
    from_rule = flag * sub0 + (1 - flag) * sub1
    assert np.array_equal(prefer + contra, a + b)
    assert np.array_equal(sub0[..., 0], sub0[..., 1]) and np.array_equal(
        sub1[..., 0], sub1[..., 1]
    )
    values = dict(
        answer=y,
        subtotal=p,
        correct_without=u,
        one_line=y * f("single"),
        multiple_lines=u * f("multi"),
        failed_after=failed,
        valid_trace=two,
        first_easy=at,
        first_other=bt,
        direct=f("direct"),
        preferred_prefix=prefer,
        opposite_prefix=contra,
        average_prefix=(a + b) / 2,
        supplied_both=a * b,
        supplied_easy_only=a * (1 - b),
        supplied_other_only=(1 - a) * b,
        supplied_neither=(1 - a) * (1 - b),
        rescue=prefer * (1 - y),
        harm=(1 - prefer) * y,
        rescue_opposite=contra * (1 - y),
        harm_opposite=(1 - contra) * y,
        fresh=fresh,
        fresh_rule=from_rule,
        continuation_difference=a - b,
        standalone_difference=sub0 - sub1,
        original_minus_preferred=y - prefer,
        original_minus_opposite=y - contra,
        original_minus_mid=y - (a + b) / 2,
        reset_minus_original=fresh - y,
        reset_minus_valid=fresh - two,
        valid_minus_answer=two - y,
    )
    assert np.array_equal(values["one_line"] + values["multiple_lines"], u)
    assert np.array_equal(
        values["original_minus_preferred"], values["harm"] - values["rescue"]
    )
    assert (
        values["supplied_both"]
        + values["supplied_easy_only"]
        + values["supplied_other_only"]
        + values["supplied_neither"]
        == 1
    ).all()
    results = {}
    for name, x in values.items():
        good = (x[:, 0, :, 0] + x[:, 1, :, 1]) / 2
        bad = (x[:, 0, :, 1] + x[:, 1, :, 0]) / 2
        results["C_" + name] = good - bad
        results["avg_" + name] = (good + bad) / 2
        if name in (
            "answer",
            "subtotal",
            "preferred_prefix",
            "direct",
            "valid_trace",
            "one_line",
            "fresh",
            "fresh_rule",
            "multiple_lines",
        ):
            results["matched_" + name] = good
            results["mismatched_" + name] = bad
    assert np.array_equal(
        results["C_answer"],
        results["C_subtotal"]
        + results["C_correct_without"]
        - results["C_failed_after"],
    )
    return results


def study(m, dose, stage, check):
    assert (
        stage in ("pair", "all")
        and sha256_file(ROOT / "prereg/v4_subtotals.md") == PLAN
    )
    source, arms, checks = parent.read(m, dose, stage)
    prior = d.OUT / f"{m}_{dose}_{stage}.json"
    baseline = load_json(prior)
    assert baseline["arms"] == list(arms) and baseline["checks"] == checks
    output = {}
    for j, t in enumerate(d.SYNTH):
        x, flags = source[t]
        y = measurements(x)
        seed = 198021 + dose + 100 * j + d.READERS.index(m) * 1000
        estimates = stats(y, seed, 4, 10000)
        summary = estimates["values"]
        for name, ref in (
            ("answer", "correct"),
            ("direct", "direct"),
            ("first_easy", "subtotal0"),
        ):
            assert (
                summary["C_" + name]["fits"]
                == baseline["panels"][t]["values"]["c_" + ref]["fits"]
            )
        res = {}
        for i, f in enumerate(("large", "carry")):
            for b in (0, 1):
                keep = flags[:, parent.audit.MASKS.index(f)] == b
                if keep.any():
                    res[f + str(b)] = stats(
                        {n: z[:, keep] for n, z in y.items() if n.startswith("C_")},
                        seed + 2 * i + 1 + b,
                        4,
                        10000,
                    )
        output[t] = dict(
            estimates=estimates,
            breakdowns=res,
            material=summary["C_original_minus_preferred"]["joint"][0] > 5,
            equivalent={
                n: max(map(abs, z["joint"])) < 5
                for n, z in summary.items()
                if n.startswith("C_")
            },
        )
        print(
            m,
            dose,
            stage,
            t,
            [
                round(summary["C_" + k]["mean"], 1)
                for k in (
                    "answer",
                    "subtotal",
                    "correct_without",
                    "failed_after",
                    "valid_trace",
                    "preferred_prefix",
                    "fresh",
                    "fresh_rule",
                )
            ],
        )
    receipt = dict(
        schedule=PLAN,
        source=sha256_file(prior),
        program=sha256_file(__file__),
        panels=output,
    )
    path = OUT / prior.name
    if not check and not path.exists():
        save_json(path, receipt)
    assert load_json(path) == receipt
    print(hx(receipt))


if __name__ == "__main__":
    a = ArgumentParser()
    a.add_argument("m", choices=d.READERS)
    a.add_argument("dose", type=int, choices=d.DOSE)
    a.add_argument("stage", choices=("pair", "all"))
    a.add_argument("--check", action="store_true")
    study(**vars(a.parse_args()))
