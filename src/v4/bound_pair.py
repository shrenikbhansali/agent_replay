"""Follow-up controls on which two values are multiplied or added. Never executes code."""

from argparse import ArgumentParser
import gzip
import json
import numpy as np
from tiebench import sha256_file, load_json, save_json
from . import (
    ROOT,
    REPORT,
    RUN,
    group_data as d,
    group_check as parent,
    group_report as prev,
    path_check,
    path_report,
)
from .order_inputs import digest

PLAN = "47cdb73aaebb4c42a5324960c23b98b9605103704f216d2e2d935f6c070cc37b"
TESTS = ("implicit", "compact", "parent_product", "parent_sum")
OUT = REPORT / "operand_binding"
PRIVATE = RUN / "operand_binding"
LABELS = (
    "correct",
    "right_step",
    "right_trace",
    "binding",
    "binding_step",
    "binding_trace",
    "binding_fixed",
    "other_parse",
    "other_step",
    "other_trace",
    "other_pair",
    "other_product",
    "other_sum",
    "all_times",
    "all_plus",
    "all_equal",
    "complete",
)


def score(z, t, forced):
    a, b, c = t
    pairs = [(a, b, c), (b, c, a), (c, a, b)]
    products = [(u * v, u * v + w) for u, v, w in pairs]
    sums = [(u + v, (u + v) * w) for u, v, w in pairs]
    options = sums + products
    good, wrong, reassoc, cross = (
        (sums[0], sums[1], products[1], products[0])
        if forced
        else (products[1], products[0], sums[0], sums[1])
    )
    if forced:
        assert good == (a + b, (a + b) * c) and wrong == (b + c, (b + c) * a)
    else:
        assert good == (b * c, a + b * c) and wrong == (a * b, a * b + c)
    assert good[0] != wrong[0] and good[1] != wrong[1]
    starts = set(u for u, v in options)
    ends = set(v for u, v in options)
    clean = len(starts) == len(ends) == 6 and ends.isdisjoint({*starts, *t})
    reply = path_check.parse(z)[0]
    first = reply[0] if reply else None
    last = reply[-1] if reply else None
    return clean, [
        last == good[1],
        first == good[0],
        reply == good,
        last == wrong[1],
        first == wrong[0],
        reply == wrong,
        first == wrong[0] and last == good[1],
        last == reassoc[1],
        first == reassoc[0],
        reply == reassoc,
        first == cross[0],
        first == products[2][0],
        first == sums[2][0],
        last == a * b * c,
        last == a + b + c,
        first == wrong[0] and last == wrong[1],
        bool(reply),
    ]


def material(m, dose, arm, s):
    tag = f"{m}_{dose}_{arm}_{s}"
    folder = d.LOCAL / "fits" / tag
    proof = d.OUT / "checks" / (tag + ".json")
    x = load_json(proof)
    assert x["validator"] == sha256_file(parent.__file__) and x["parse"] == sha256_file(
        path_check.__file__
    )
    assert x["protocol"] == d.LOCK and (m, dose, arm, s) == (
        x["reader"],
        x["dose"],
        x["arm"],
        x["seed"],
    )
    assert x["archive"] == sha256_file(folder / "complete.json")
    src = folder / (x["job"] + ".json.gz")
    assert sha256_file(src) == x["outputs"]
    assert sha256_file(folder / "grades.npz") == x["grades"]
    with gzip.open(src, "rt") as f:
        rows = json.load(f)
    items = {r["id"]: r for r in rows}
    assert len(items) == len(rows)
    arrays = {}
    with np.load(folder / "grades.npz", allow_pickle=False) as old:
        for name in TESTS:
            res = []
            keep = []
            for i, t in enumerate(d.draw()[1]):
                grid = []
                for j in (0, 1):
                    answer = []
                    for mode in ("work", "direct"):
                        clean, w = score(
                            items[f"{name}:{i}:{j}:{mode}"], t, name == "parent_sum"
                        )
                        answer.append(w)
                    grid.append(answer)
                res.append(grid)
                keep.append(clean)
            z = np.asarray(res, dtype=bool)
            assert z.shape == (512, 2, 2, len(LABELS))
            for a, b in (
                ("correct", "correct"),
                ("right_step", "subtotal"),
                ("right_trace", "right_steps"),
                ("other_parse", "specific"),
                ("other_step", "bad_subtotal"),
                ("other_trace", "bad_steps"),
            ):
                assert np.array_equal(
                    z[..., LABELS.index(a)], old[name][..., parent.FIELDS.index(b)]
                )
            if name == "implicit":
                arrays["strict"] = np.asarray(keep, bool)
            assert np.array_equal(keep, arrays["strict"])
            arrays[name] = z
    return arrays, sha256_file(proof)


def load(m, dose, phase, check):
    arms, seeds = prev.design(phase, dose)
    inputs = {}
    data = {k: {} for k in TESTS}
    mask = None
    for a in arms:
        groups = {k: [] for k in TESTS}
        for s in seeds:
            z, h = material(m, dose, a, s)
            if mask is None:
                mask = z["strict"]
            assert np.array_equal(z["strict"], mask)
            tag = f"{m}_{dose}_{a}_{s}"
            path = PRIVATE / (tag + ".npz")
            if not check and not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                try:
                    with path.open("xb") as f:
                        np.savez_compressed(f, **z)
                except FileExistsError:
                    pass
            with np.load(path, allow_pickle=False) as f:
                assert set(f.files) == set(z) and all(
                    np.array_equal(z[key], f[key]) for key in z
                )
            inputs[tag] = dict(original=h, data=digest(z))
            for key in TESTS:
                groups[key].append(z[key])
        for key in TESTS:
            data[key][a] = np.asarray(groups[key], float)
    return data, mask, inputs


def compare(panel, armset, left):
    metrics = {}

    def at(a, field, j=0):
        return panel[a][:, :, :, j, LABELS.index(field)]

    for a in armset:
        for k in LABELS:
            metrics[a + "_" + k] = at(a, k).mean(-1)
    for code, x, y in [("F", "forkF", "forkL"), ("N", "nextF", "nextL")]:
        if x not in panel:
            continue
        for h in LABELS:
            sign = 1 if h in ("correct", "right_step", "right_trace") else -1
            z = at(x, h) - at(y, h)
            metrics[code + "_" + h] = sign * (z[..., left] - z[..., 1 - left]) / 2
        for k in ("correct", "binding"):
            sign = 1 if k == "correct" else -1
            z = at(x, k, 1) - at(y, k, 1)
            metrics[code + "_direct_" + k] = (
                sign * (z[..., left] - z[..., 1 - left]) / 2
            )
        full = np.prod([at(a, "correct", 1).prod(-1) for a in (x, y)], 0)
        metrics[code + "_all_direct"] = full
        for suffix, g, b in (
            ("pair", "correct", "binding"),
            ("trace", "right_trace", "binding_trace"),
        ):
            for order, a, c in (("aligned", x, y), ("mirror", y, x)):
                match = (
                    at(a, g)[..., left]
                    * at(a, b)[..., 1 - left]
                    * at(c, g)[..., 1 - left]
                    * at(c, b)[..., left]
                )
                metrics[code + "_" + order + "_" + suffix] = match
                metrics[code + "_" + order + "_" + suffix + "_also_direct"] = (
                    match * full
                )
    if "nextF" in panel:
        for k in ("binding_step", "binding", "binding_trace"):
            metrics["over_next_" + k] = metrics["F_" + k] - metrics["N_" + k]
    return metrics


def report(m, dose, phase, check):
    assert sha256_file(ROOT / "prereg/v4_operand_binding.md") == PLAN
    data, mask, inputs = load(m, dose, phase, check)
    result = {}
    for j, k in enumerate(TESTS):
        p = data[k]
        dct = compare(p, tuple(p), int(k != "parent_sum"))
        start = 189000 + d.WRITERS.index(m) * 1000 + dose * 2 + 25 * j
        head = path_report.stats(dct, np.ones(512, bool), start)
        tail = path_report.stats(dct, mask, start + 1)
        v = head["values"]

        def up(label):
            return v["F_" + label]["joint"][0] > 0 and min(v["F_" + label]["fits"]) > 0

        new = (
            up("binding_step")
            and up("binding")
            and up("binding_trace")
            and v["F_aligned_trace"]["mean"] > v["F_mirror_trace"]["mean"]
        )
        result[k] = dict(
            all=head, strict=tail, first_line=up("binding_step"), total=new
        )
        print(
            k,
            [
                round(v["F_" + q]["mean"], 3)
                for q in (
                    "right_step",
                    "binding_step",
                    "binding",
                    "binding_trace",
                    "binding_fixed",
                    "other_parse",
                )
            ],
        )
    card = dict(
        protocol=PLAN,
        implementation=sha256_file(__file__),
        bootstrap=sha256_file(path_report.__file__),
        reader=m,
        dose=dose,
        stage=phase,
        inputs=inputs,
        panels=result,
    )
    dst = OUT / f"{m}_{dose}_{phase}.json"
    if not check and not dst.exists():
        save_json(dst, card)
    assert load_json(dst) == card


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("m", choices=d.WRITERS)
    p.add_argument("dose", type=int, choices=d.DOSES)
    p.add_argument("phase", choices=["pair", "all"])
    p.add_argument("--check", action="store_true")
    report(**vars(p.parse_args()))
