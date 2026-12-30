"""Render compact tables and check identities using only the released aggregates."""

from pathlib import Path
import json
from math import isclose

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/v4/recognition-2"
NAMES = {
    "ms24": "Mistral Small 24B",
    "q314": "Qwen3-14B",
    "o332": "OLMo 3.1 32B",
    "qwen3": "Qwen3-8B",
    "o37": "OLMo 3 7B",
}
PANEL = list(NAMES)[:3]


def load(name):
    return json.loads((DATA / (name + ".json")).read_bytes())


def pct(value, signed=False):
    if value is None:
        return "—"
    if value == 0:
        return "0.0"
    return (f"{100*value:+.1f}" if signed else f"{100*value:.1f}").replace("-", "−")


def cell(obj):
    if obj["mean"] is None:
        return "—"
    return (
        pct(obj["mean"], True)
        + " ["
        + ", ".join(pct(x) for x in obj["interval90"])
        + "]"
    )


def row(*args):
    print("| " + " | ".join(map(str, args)) + " |")


def header(*args):
    print()
    row(*args)
    row("---", *(["---:"] * (len(args) - 1)))


def check_digit(x):
    # Four factorial cell means identify two main effects and two conditional gaps.
    pos = x["position_gap"]["mean"]
    num = x["number_gap"]["mean"]
    assert isclose(x["ordinary_position_gap"]["mean"], pos + num, abs_tol=1e-9)
    assert isclose(x["relabelled_position_gap"]["mean"], pos - num, abs_tol=1e-9)
    for label in ("ordinary", "relabelled"):
        if x[label]["mean"] > 0:
            a = x[label + "_first_among_accepted"]["mean"]
            assert isclose(
                a,
                0.5 + x[label + "_position_gap"]["mean"] / (4 * x[label]["mean"]),
                abs_tol=1e-9,
            )


def main():
    tests = load("transfer")
    math = load("choice")
    apps = load("apps")
    evals = load("offset-eval")
    assert math["n"] == 512 and apps["n"]["single"] == 269
    assert (
        apps["n"]["single"] + apps["neither"] + apps["n"]["both"]
        == apps["n"]["all"]
        == 738
    )
    print("# Development contrasts by task and model")
    print(
        "\nGenerated from the released [aggregate files](../results/v4/recognition-2/). See the [study record](V4_RECOGNITION_D0.md) for scope and interpretation. All accuracies are percentages. Differences are percentage points with 90% paired question intervals where shown. These estimates are exploratory."
    )
    print("\n## Do the signs from the tie experiment transfer?")
    print(
        "\nThe gap is accuracy when the correct solution appears first minus accuracy when it appears second. The same question contributes both orders. Ordinary labels are 1 then 2. Reversed labels are 2 then 1. The quantitative prediction uses the observed ordinary gap and the ratio of the two signed preferences on historical MATH ties. Only the three larger collectors had predictions."
    )
    for domain in ["public", "apps"]:
        m = tests if domain == "public" else tests["apps"]
        title = "GenSelect" if domain == "public" else "APPS"
        models = math["models"] if domain == "public" else apps["models"]
        print("\n### " + title)
        header(
            "Collector",
            "Ordinary gap",
            "Reversed gap",
            "Predicted reversed gap",
            "Accepted first, ordinary (%)",
            "Accepted first, reversed (%)",
        )
        for key in NAMES:
            if key not in models:
                continue
            x = models[key]["suffix"]
            if domain == "apps":
                x = x["single"]
            check_digit(x)
            pred = (
                m["suffix"]["by_collector"][key]["predicted"]["scaled"]
                if key in PANEL
                else None
            )
            row(
                NAMES[key],
                cell(x["ordinary_position_gap"]),
                cell(x["relabelled_position_gap"]),
                pct(pred, True),
                pct(x["ordinary_first_among_accepted"]["mean"]),
                pct(x["relabelled_first_among_accepted"]["mean"]),
            )
        header(
            "Readout",
            "Signs correct",
            "Order correct",
            "Scaled MAE",
            "Unchanged MAE",
            "Negated MAE",
            "Zero MAE",
        )
        for k, txt in [
            ("suffix", "Complete choice"),
            ("first_token", "Legal first token"),
            ("greedy", "Unrestricted top token"),
        ]:
            d = m[k]
            row(
                txt,
                str(d["correct_signs"]) + "/6",
                "Yes" if d["correct_order"] else "No",
                *[
                    f"{d['mean_absolute_error_pp'][z]:.1f}"
                    for z in ["scaled", "unchanged", "negated", "zero"]
                ],
            )
        print(
            "\nMAE averages absolute prediction errors in points over three collectors. The predeclared ordering is Mistral > Qwen > OLMo under reversed numbering. An unrestricted top token outside the two legal responses fails. The next table shows how often this happens across all four views, and how each readout behaves on reversed numbering."
        )
        header(
            "Model",
            "Invalid top token (%)",
            "Legal first-token gap",
            "Unrestricted top-token gap",
        )
        for key in NAMES:
            if key not in models:
                continue
            z = []
            for read in ["first_token", "greedy"]:
                x = models[key][read]
                if domain == "apps":
                    x = x["single"]
                check_digit(x)
                z.append(x)
            row(
                NAMES[key],
                f"{100*z[1]['tie_or_invalid']['mean']:.2f}",
                *[cell(x["relabelled_position_gap"]) for x in z],
            )
    print("\n## Where can code selection fail?")
    print(
        "\nAPPS single-success pairs have one program passing the full test suite. The two subsets may overlap. The first two execution checks and the full suite were run separately. The prompts contain the statement and signature, with no external test results."
    )
    header(
        "Collector and subset",
        "n",
        "Ordinary accuracy",
        "Ordinary gap",
        "Reversed gap",
        "Pooled accuracy, two orders",
    )
    for k in PANEL:
        for subset, txt in [
            ("single", "one passes"),
            ("visible", "both pass first two checks"),
            ("executed", "both run without error"),
        ]:
            d = apps["models"][k]["suffix"][subset]
            if d:
                check_digit(d)
                row(
                    NAMES[k] + ", " + txt,
                    apps["n"][subset],
                    pct(d["ordinary"]["mean"]),
                    cell(d["ordinary_position_gap"]),
                    cell(d["relabelled_position_gap"]),
                    pct(d["pool_two"]["mean"]),
                )
    print("\n## Can a single comparison be calibrated?")
    print(
        "\nAll offsets use the historical MATH collectors, except the two-fold in-domain reference. The two matched samples have the same number of comparisons. Identifying ties also requires verification. The table reports the unadjusted accuracy, two paired contrasts, and the accuracy after pooling the two orders or all four displays. Calibration intervals are conditional on the fitted offsets."
    )
    for dom, part, label in [
        ("public", "all", "GenSelect single successes"),
        ("apps", "single", "APPS single successes"),
        ("apps", "all", "All 738 APPS pairs"),
    ]:
        print("\n### " + label)
        header(
            "Model",
            "Ordinary",
            "Tie offset",
            "Gain",
            "Tie minus ungraded",
            "In-domain",
            "Two views",
            "Four views",
        )
        for k in PANEL:
            a = evals[dom]["models"][k][part]
            b = (
                math["models"][k]["suffix"]
                if dom == "public"
                else apps["models"][k]["suffix"][part]
            )
            assert isclose(a["zero"]["mean"], b["ordinary"]["mean"], abs_tol=1e-9)
            assert isclose(a["pool_two"]["mean"], b["pool_two"]["mean"], abs_tol=1e-9)
            row(
                NAMES[k],
                pct(a["zero"]["mean"]),
                pct(a["ties"]["mean"]),
                cell(a["ties_gain"]),
                cell(a["ties_minus_blind"]),
                pct(a["crossfit"]["mean"]),
                pct(a["pool_two"]["mean"]),
                pct(b["pool_four"]["mean"]),
            )
    g = apps["correct_by_solver"]
    n = apps["n"]["all"]
    print(
        f"\nOn those same {n} problems Granite passes {g['gr8']}/{n} ({pct(g['gr8']/n)}%), Phi-4 passes {g['phi14']}/{n} ({pct(g['phi14']/n)}%) and a perfect selector could pass {n-apps['neither']}/{n} ({pct(1-apps['neither']/n)}%). These rates condition on the filtered pair set."
    )
    print(
        "\n[Signed forecasts](../prereg/v4_recognition_transfer.md) · [APPS transfer](../prereg/v4_recognition_apps_transfer.md) · [Offset specification](../prereg/v4_recognition_offset.md) · [Generator](../jobs/v4_recognition_tables.py)"
    )


if __name__ == "__main__":
    main()
