"""Read the stored path probabilities. No new generation or changes of support."""

from argparse import ArgumentParser
import numpy as np
from tiebench import sha256_file, save_json, load_json
from . import ROOT, RUN, REPORT, explain_report, joint_sample as formula
from .once_check import OUTCOMES
from .order_inputs import digest

LOCK = "fae4a73b78b01a27372f024dd5ee36cc6ce6a2bef1684e362f09f317728ecc1b"
TARGET = REPORT / "reply_bounds"
TASKS = {"asdiv": 568, "singleop": 417, "svamp": 270}
RECIPES = {
    "one": ("one_operation", 174001, ("forkF", "forkL")),
    "paired": ("paired_instructions", 178001, ("forkF", "forkL")),
    "ordinary": ("paired_instructions", 176001, ("p100", "p0")),
}


def read(k, m, n):
    study, seed, arms = RECIPES[k]
    folder = RUN / study
    if study == "paired_instructions":
        folder = folder / "fits"
    sources = {}
    ids = {}
    masks = {}
    scores = {t: {} for t in TASKS}
    for j in range(n):
        paired = set()
        ends = set()
        for arm in arms:
            name = f"{m}_{arm}_{seed+j}"
            pid = REPORT / study / "checks" / (name + ".json")
            info = load_json(pid)
            sources[name] = sha256_file(pid)
            assert (m, arm, seed + j) == (info["reader"], info["arm"], info["seed"])
            paired.add(info["early"])
            ends.add(info["late"])
            root = folder / name
            assert info["measured"] == sha256_file(root / "scores.npz")
            assert info["source"] == sha256_file(root / "complete.json")
            with np.load(root / "scores.npz", allow_pickle=False) as f:
                tab = dict(f)
            assert digest(tab) == info["digest"]
            for t, total in TASKS.items():
                note = info["tasks"][t]
                assert ids.setdefault(t, note["cases"]) == note["cases"]
                uniq = tab[t + "_unique"].astype(bool)
                assert np.array_equal(masks.setdefault(t, uniq), uniq)
                assert uniq.shape == (total,)
                grade = tab[t]
                assert grade.shape[:3] == (total, 6, 2)
                cells = scores[t].setdefault(arm, {"mass": [], "bad_mass": []})
                for col in cells:
                    arr = grade[..., OUTCOMES.index(col)]
                    assert (
                        np.isfinite(arr).all()
                        and arr.min() >= 0
                        and arr.max() <= 1 + 1e-7
                    )
                    cells[col].append(arr)
        assert len(paired) == 1 and len(ends) == 2
    assert sum(mask.sum() for mask in masks.values()) == 965
    for a in scores.values():
        for b in a.values():
            for col in b:
                b[col] = np.stack(b[col])
    return scores, masks, ids, sources


def checked(x, arms):
    quant = {
        arm: {k: np.rint(y * 65535) / 65535 for k, y in row.items()}
        for arm, row in x.items()
    }
    narrow = formula.measures(x, arms, 1e-7)
    wide = formula.measures(quant, arms)
    for kind, path in wide.items():
        exact = narrow[kind]
        for key in ("lower", "canonical_low", "event", "opposite"):
            assert (path[key] <= exact[key] + 1e-10).all(), key
        for key in ("upper", "canonical_high"):
            assert (path[key] >= exact[key] - 1e-10).all(), key
        for key in path:
            assert np.abs(path[key] - exact[key]).max() < 0.00022
    return wide


def report(k, m, n, verify):
    assert sha256_file(ROOT / "prereg/v4_eight_outputs.md") == LOCK
    formula.example()
    tables, masks, ids, sources = read(k, m, n)
    panels = {}
    for j, t in enumerate(TASKS):
        table = checked(tables[t], RECIPES[k][2])
        table["distinct"] = {v: x[:, masks[t]] for v, x in table["eight"].items()}
        r = {
            key: explain_report.stats(items, 184809 + j, 6, 10000)
            for key, items in table.items()
        }
        panels[t] = r
        row = r["eight"]["values"]
        print(
            k,
            m,
            n,
            t,
            [
                round(row[key]["mean"], 3)
                for key in (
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
        )
    out = dict(
        plan=LOCK,
        program=sha256_file(__file__),
        formula=sha256_file(formula.__file__),
        analysis=sha256_file(explain_report.__file__),
        recipe=k,
        reader=m,
        fits=n,
        sources=sources,
        ids=ids,
        panels=panels,
    )
    output = TARGET / f"{k}_{m}_{n}.json"
    if not verify and not output.exists():
        save_json(output, out)
    assert load_json(output) == out
    print(output.name, sha256_file(output))


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("k", choices=RECIPES)
    cli.add_argument("m", choices=["o37", "qwen3"])
    cli.add_argument("n", type=int, choices=(1, 3))
    cli.add_argument("--verify", action="store_true")
    report(**vars(cli.parse_args()))
