"""Recount archived gradient and verification contrasts with no new model fitting."""

from hashlib import sha256
import json
from math import isclose
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results/v4"
FILE = R / "award/claim-checks.json"


def load(p):
    return json.loads(p.read_bytes())


def gradients():
    summary = {}
    for domain in ("sql", "python"):
        for family in ("o37", "qwen3"):
            rows = []
            for suffix in (
                "142701_initial",
                "142702_initial",
                "142703_initial",
                "142701_final",
            ):
                name = f"{domain}_{family}_sym_{suffix}.json"
                doc = load(R / "signals" / name)
                assert doc["measured"]
                v = doc["gradients"]
                for k in ("first", "later", "next"):
                    assert isclose(
                        v[k]["alignment"], v[k]["net"] / v[k]["sum_tie_norm"]
                    )
                rows.append(
                    dict(
                        source=name,
                        same_weights=doc["same_weights"],
                        first=v["first"]["alignment"],
                        next=v["next"]["alignment"],
                        later=v["later"]["alignment"],
                        first_over_later=v["first"]["net"] / v["later"]["net"],
                        cosine=v["later"]["cos_first"],
                    )
                )
            summary[f"{domain}_{family}"] = rows
    return summary


def sole(domain, prior):
    """Reverse teacher picks are already mapped back to original indices in replay_stats."""
    archive = ROOT / f"runs/v4/award/teacher/cohort-{domain}.json"
    assert sha256(archive.read_bytes()).hexdigest() == prior["cohort"]
    entries = load(archive)
    counts = prior["all_lists"]["counts"]
    assert (
        len(entries)
        == counts["forward_pass"] + counts["reverse_pass"] - counts["both_pass"]
    )
    assert (
        sum(sum(i in x["pass_idxs"] for i in x["picks"]) for x in entries)
        == counts["accepted"]
    )
    n = prior["all_lists"]["histograms"]["passes"][1]
    first = last = both = 0
    for r in entries:
        if len(r["pass_idxs"]) != 1:
            continue
        i = r["pass_idxs"][0]
        assert i in r["picks"]
        idx = int(i >= 2)
        first += int(r["picks"][idx] == i)
        last += int(r["picks"][1 - idx] == i)
        both += int(r["picks"] == [i, i])
    neither = n - first - last + both
    assert min(neither, first - both, last - both, both) >= 0
    return dict(
        lists=n,
        terminated=prior["all_finished"]["histograms"]["passes"][1],
        front_only=first - both,
        rear_only=last - both,
        both=both,
        neither=neither,
        front_passes=first,
        rear_passes=last,
        front_fraction_accepted=first / (first + last),
        gap_pp=100 * (first - last) / n,
        source=prior["cohort"],
    )


def main():
    result = dict(gradient=gradients())
    original = load(R / "award/replacement.json")
    if sys.argv[1:] == ["--source"]:
        result["sole"] = {
            d: sole(d, original["replay-support-" + d]) for d in ("math", "code")
        }
        FILE.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    else:
        assert not sys.argv[1:]
        saved = load(FILE)
        assert result["gradient"] == saved["gradient"]
        for d, r in saved["sole"].items():
            prev = original["replay-support-" + d]
            assert prev["cohort"] == r["source"]
            assert r["lists"] == prev["all_lists"]["histograms"]["passes"][1]
            assert (
                sum(r[k] for k in ("both", "front_only", "rear_only", "neither"))
                == r["lists"]
            )
            f = r["front_only"] + r["both"]
            b = r["rear_only"] + r["both"]
            assert f == r["front_passes"] and b == r["rear_passes"]
            assert isclose(r["gap_pp"], 100 * (f - b) / r["lists"])
            assert isclose(r["front_fraction_accepted"], f / (f + b))
    print("Checked archived gradient ratios and both sole-pass tables.")


if __name__ == "__main__":
    main()
