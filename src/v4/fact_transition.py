"""Track first-to-final transitions for both facts without dropping malformed responses."""

from argparse import ArgumentParser
from itertools import product
import numpy as np
from tiebench import save_json, load_json, sha256_file
from . import ROOT, fact_report as parent, fact_check, fact_data as d

PLAN = "27d9bb008cb1047ce5be4c1c524f74007411e9b1cbc59c921e029a39fc249872"


def outcomes(raw, columns):
    n, a, q = raw.shape[:3]
    ix = [columns.index(f"ask{i}{j}") for i, j in product((0, 1), repeat=2)]
    xx = raw[:, :2].take(ix, axis=3).reshape(n, 2, q, 2, 2, 2, -1).astype(float)
    out = {}
    for k, key in enumerate(("work", "direct")):

        def arr(field):
            return xx[..., k, fact_check.FIELDS.index(field)]

        def add(name, val):
            assert val.shape == (n, 2, q, 2, 2) and np.isfinite(val).all()
            label = key + "_" + name + "_"
            collapse = val.mean(3)
            good = (collapse[:, 0, :, 0] + collapse[:, 1, :, 1]) / 2
            other = (collapse[:, 1, :, 0] + collapse[:, 0, :, 1]) / 2
            out[label + "favored"] = good
            out[label + "unfavored"] = other
            out[label + "effect"] = good - other
            out[label + "mean"] = (good + other) / 2

        f, y = arr("first_right"), arr("accuracy")
        wrong, z = arr("first_other"), arr("other")
        invalid = arr("invalid")
        assert (f + wrong + invalid <= 1).all() and (y + z + invalid <= 1).all()
        assert np.array_equal(f * z, arr("right_then_other"))
        assert np.array_equal(wrong * y, arr("other_then_right"))
        assert np.array_equal(invalid + arr("single") + arr("many"), np.ones_like(y))
        first = {"correct": f, "other": wrong, "rest": 1 - f - wrong - invalid}
        last = {"correct": y, "other": z, "rest": 1 - y - z - invalid}
        total = invalid.copy()
        for pre, post in product(first, last):
            add(pre + "_to_" + post, first[pre] * last[post])
            total += first[pre] * last[post]
        assert np.array_equal(total, np.ones_like(y))
        add("invalid", invalid)
        add("start", f)
        add("end", y)
        add("lost", f * (1 - y))
        add("gained", (1 - f) * y)
        add("single_right", arr("strict"))
        add("many", arr("many"))
        for part in ("mean", "effect", "favored", "unfavored"):
            v = {
                h: out[f"{key}_{h}_{part}"] for h in ("start", "lost", "gained", "end")
            }
            assert np.array_equal(v["start"] - v["lost"] + v["gained"], v["end"])
    return out


def report(m, dose, stage, check):
    assert sha256_file(ROOT / "prereg/v4_first_last_number.md") == PLAN
    name = f"{m}_{dose}_{stage}.json"
    base = load_json(d.OUT / name)
    scores, arms, src = parent.read(m, dose, stage)
    assert list(arms) == base["arms"] and base["m"] == m and dose == base["dose"]
    panels = {}
    for t in d.PAIRS:
        r, labels, ids = scores[t]
        parent_case = base["panels"][t]
        estimates = parent.stats(
            outcomes(r, labels), parent_case["seed"], parent_case["cells"], 10000
        )
        assert estimates["n"] == parent_case["n"]
        for orig, new, sign in [
            ("first_right", "start", 1),
            ("accuracy", "end", 1),
            ("strict", "single_right", 1),
            ("right_then_other", "correct_to_other", -1),
            ("other_then_right", "other_to_correct", -1),
        ]:
            for tag in ["work", "direct"]:
                v = estimates["values"][tag + "_" + new + "_effect"]
                w = parent_case["values"][tag + "_C_" + orig]
                for z in ["mean", "fits", "ci95", "joint"]:
                    prev = sign * np.array(w[z])
                    if z in ("ci95", "joint") and sign < 0:
                        prev = prev[::-1]
                    assert np.allclose(v[z], prev, atol=1e-9, rtol=0), (
                        m,
                        t,
                        tag,
                        z,
                        orig,
                        new,
                    )
        panels[t] = estimates
        print(
            t,
            [
                round(estimates["values"]["work_" + k + "_effect"]["mean"], 2)
                for k in [
                    "start",
                    "lost",
                    "gained",
                    "end",
                    "correct_to_other",
                    "other_to_correct",
                ]
            ],
        )
    out = dict(
        implementation=sha256_file(__file__),
        parent=sha256_file(d.OUT / name),
        protocol=PLAN,
        original=sha256_file(parent.__file__),
        checks=src,
        panels=panels,
    )
    dest = d.OUT / "transitions" / name
    if not check and not dest.exists():
        save_json(dest, out)
    assert load_json(dest) == out


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("m", choices=d.WRITERS)
    cli.add_argument("dose", type=int, choices=d.DOSES)
    cli.add_argument("stage", choices=("pair", "all"))
    cli.add_argument("--check", action="store_true")
    report(**vars(cli.parse_args()))
