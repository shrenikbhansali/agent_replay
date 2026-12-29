"""Verify the fixed-display comparison and its relationship to the stronger joint event."""

from argparse import ArgumentParser
import numpy as np
from tiebench import load_json, save_json, sha256_file
from . import ROOT, explain_report, fixed_sample as fixed, sample_report as ref

LOCK = "c3b76940d047a656405e0025be96369f85831179d58b89d775a7034e99e67873"


def compute(k, m, n, verify):
    assert sha256_file(ROOT / "prereg/v4_same_display.md") == LOCK
    fixed.example()
    tables, masks, ids, sources = ref.read(k, m, n)
    sibling = ref.TARGET / f"{k}_{m}_{n}.json"
    check = load_json(sibling)
    assert check["sources"] == sources and check["ids"] == ids
    assert check["program"] == sha256_file(ref.__file__) and check[
        "formula"
    ] == sha256_file(ref.formula.__file__)
    arms = ref.RECIPES[k][2]
    panels = {}
    for j, t in enumerate(ref.TASKS):
        x = tables[t]
        quant = {
            arm: {key: np.rint(y * 65535) / 65535 for key, y in h.items()}
            for arm, h in x.items()
        }
        r = fixed.measure(quant, arms)
        actual = fixed.measure(x, arms, 1e-7)
        for key in ("event", "lower", "canonical_low"):
            assert (r[key] <= actual[key] + 1e-10).all()
        for key in ("upper", "canonical_high"):
            assert (r[key] >= actual[key] - 1e-10).all()
        eight = ref.formula.measures(quant, arms)["eight"]
        for key in ("event", "opposite", "independent", "reverse_independent"):
            assert (r[key] + 1e-10 >= eight[key]).all()
        table = dict(
            display=r, display_unique={key: v[:, masks[t]] for key, v in r.items()}
        )
        panels[t] = {
            key: explain_report.stats(a, 185009 + j, 6, 10000)
            for key, a in table.items()
        }
        row = panels[t]["display"]["values"]
        print(
            k,
            m,
            n,
            t,
            [
                round(row[a]["mean"], 2)
                for a in (
                    "event",
                    "lower",
                    "upper",
                    "canonical_low",
                    "canonical_high",
                    "independent",
                    "reverse_independent",
                )
            ],
            np.round(row["lower"]["joint"], 2).tolist(),
            np.round(row["lower"]["fits"], 2).tolist(),
        )
    dest = ref.TARGET / f"fixed_{k}_{m}_{n}.json"
    out = dict(
        plan=LOCK,
        program=sha256_file(__file__),
        formula=sha256_file(fixed.__file__),
        joint=sha256_file(sibling),
        analysis=sha256_file(explain_report.__file__),
        recipe=k,
        reader=m,
        fits=n,
        panels=panels,
    )
    if not verify and not dest.exists():
        save_json(dest, out)
    assert load_json(dest) == out
    print(dest.name, sha256_file(dest))


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("k", choices=ref.RECIPES)
    cli.add_argument("m", choices=["o37", "qwen3"])
    cli.add_argument("n", type=int, choices=(1, 3))
    cli.add_argument("--verify", action="store_true")
    compute(**vars(cli.parse_args()))
