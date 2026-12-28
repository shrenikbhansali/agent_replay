"""Paired triple inference for controlled holds and stratified arithmetic transfer."""

from argparse import ArgumentParser
from collections import defaultdict
import numpy as np

from tiebench import sha256_file, load_json, save_json
from . import group_data as d, group_run as run, group_check as audit, path_report
from .order_inputs import digest


def design(stage, dose):
    arms = dict(
        pair=d.ARMS[:2],
        screen=(*d.ARMS[:2], "sym"),
        first=d.ARMS[:-1],
        all=d.ARMS[:-1],
        base=("base",),
    )[stage]
    if stage == "base":
        assert dose == 0
    seeds = d.SEEDS if stage == "all" else d.SEEDS[:1]
    return arms, seeds


def read(reader, dose, stage):
    arms, seeds = design(stage, dose)
    sources = {}
    content = defaultdict(dict)
    fixed = {}
    starts = defaultdict(set)
    ends = defaultdict(set)
    contracts = {}
    ids = {}
    for arm in arms:
        group = defaultdict(list)
        for seed in seeds:
            folder, cfg = run.station(reader, dose, arm, seed)
            record = folder / "complete.json"
            proof = d.OUT / "checks" / (folder.name + ".json")
            z = load_json(proof)
            assert z["protocol"] == d.LOCK and z["archive"] == sha256_file(record)
            assert load_json(record)["config"] == cfg
            assert z["outputs"] == sha256_file(folder / (z["job"] + ".json.gz"))
            assert z["validator"] == sha256_file(audit.__file__)
            assert z["parse"] == sha256_file(audit.path_check.__file__)
            assert z["axes"] == list(audit.FIELDS)
            if arm != "base":
                starts[seed].add(z["early"])
                ends[seed].add(z["late"])
                fields = load_json(record)["train"]["contract"]
                assert contracts.setdefault(str(seed), fields) == fields
            assert z["grades"] == sha256_file(folder / "grades.npz")
            with np.load(folder / "grades.npz", allow_pickle=False) as f:
                data = {k: f[k] for k in f.files}
            assert digest(data) == z["digest"]
            for key, v in data.items():
                if key.endswith("_side"):
                    assert np.array_equal(fixed.setdefault(key[:-5], v), v)
                else:
                    row = z["summary"][key]
                    assert ids.setdefault(key, row["ids"]) == row["ids"]
                    assert v.sum(0).tolist() == row["counts"]
                    group[key].append(v)
            sources[folder.name] = sha256_file(proof)
        for k, x in group.items():
            content[k][arm] = np.stack(x).astype(float)
    assert all(len(starts[s]) == 1 and len(ends[s]) == len(arms) for s in starts)
    return (
        content,
        fixed,
        dict(
            receipts=sources,
            contracts=contracts,
            enrollment=ids,
            arms=list(arms),
            seeds=list(seeds),
        ),
    )


def balanced(measures, side, seed):
    # Natural expressions have a single display and a reference orientation.
    names = sorted(measures)
    d0 = np.stack([measures[k] for k in names], -1)
    n, items, m = d0.shape
    assert np.isfinite(d0).all() and np.isin(side, [0, 1]).all()
    rng = np.random.default_rng(seed)
    splits = [d0[:, side == a] for a in (0, 1)]
    assert all(x.shape[1] for x in splits)
    mean = (splits[0].mean(1) - splits[1].mean(1)) * 50
    raw = d0.mean(1) * 100
    values = []
    for j in range(0, 10000, 250):
        fit = rng.multinomial(n, np.ones(n) / n, size=250) / n
        block = []
        for a in splits:
            k = a.shape[1]
            questions = rng.multinomial(k, np.ones(k) / k, size=250) / k
            block.append(
                (questions @ a.transpose(1, 0, 2).reshape(k, -1)).reshape(250, n, m)
            )
        values.append(50 * np.einsum("ijk,ij->ik", block[0] - block[1], fit))
    lo, q, z, hi = np.percentile(
        np.concatenate(values), [2.5 / 6, 2.5, 97.5, 100 - 2.5 / 6], axis=0
    )
    return dict(
        n=items,
        sides=[x.shape[1] for x in splits],
        values={
            k: dict(
                mean=float(mean[:, i].mean()),
                fits=mean[:, i].tolist(),
                ci95=[float(q[i]), float(z[i])],
                joint=[float(lo[i]), float(hi[i])],
                unbalanced=float(raw[:, i].mean()),
                strata=[float(100 * x[:, :, i].mean()) for x in splits],
            )
            for i, k in enumerate(names)
        },
    )


def compute(tag, tables, side, seed):
    fixed = tag in d.PANELS
    assoc = tag.startswith("assoc_")
    natural = not fixed and tag not in d.LONG
    left = int(side[0]) if fixed else 0
    if fixed:
        assert np.all(side == left)
    full = {}
    tests = {}
    bars = {}

    def view(arm, mode, field):
        return tables[arm][
            :, :, :, audit.INSTRUCTIONS.index(mode), audit.FIELDS.index(field)
        ]

    for arm in tables:
        bars[arm] = {}
        for ins in audit.INSTRUCTIONS:
            for col in audit.FIELDS:
                raw = view(arm, ins, col)
                index = arm + "_" + ins + "_" + col
                bars[arm][ins + "_" + col] = (
                    raw.mean((0, 1)) * (1 if col == "tokens" else 100)
                ).tolist()
                if col in ("correct", "specific", "single", "other"):
                    full[index] = raw.mean(2)
            if not fixed:
                continue
            a = view(arm, ins, "correct")
            full[arm + "_" + ins + "_gap"] = a[:, :, left] - a[:, :, 1 - left]

    def movement(label, x, y):
        items = {}
        for ins in audit.INSTRUCTIONS:
            for field in (
                "correct",
                "specific",
                "subtotal",
                "bad_subtotal",
                "right_steps",
                "bad_steps",
                "single",
                "loose",
                "other",
            ):
                side0, side1 = view(x, ins, field), view(y, ins, field)
                sign = -1 if field in ("specific", "bad_subtotal", "bad_steps") else 1
                m = sign * (side0 - side1)
                name = label + "_" + ins + "_" + field
                if natural:
                    items[name] = m[:, :, 0]
                elif not assoc:
                    items[name] = (m[:, :, left] - m[:, :, 1 - left]) / 2
                elif field in ("subtotal", "bad_subtotal", "right_steps", "bad_steps"):
                    items[name] = m.mean(2)
            if (not fixed) or assoc:
                continue
            for code, a, b in (("aligned", x, y), ("mirror", y, x)):

                def allfour(good, bad):
                    return (
                        view(a, ins, good)[:, :, left]
                        * view(a, ins, bad)[:, :, 1 - left]
                        * view(b, ins, good)[:, :, 1 - left]
                        * view(b, ins, bad)[:, :, left]
                    )

                event = allfour("correct", "specific")
                items[label + "_" + ins + "_" + code] = event
                items[label + "_" + ins + "_" + code + "_trace"] = allfour(
                    "right_steps", "bad_steps"
                )
                if ins == "work":
                    competent = view(a, "direct", "correct").prod(2) * view(
                        b, "direct", "correct"
                    ).prod(2)
                    items[label + "_also_direct_" + code] = event * competent
                    items[label + "_all_direct"] = competent
        if not assoc:
            items[label + "_request"] = (
                items[label + "_work_correct"] - items[label + "_direct_correct"]
            )
        return items

    contrasts = {}
    if "forkF" in tables and tag not in d.LONG:
        contrasts.update(movement("F", "forkF", "forkL"))
        if "nextF" in tables:
            contrasts.update(movement("N", "nextF", "nextL"))
            if not assoc:
                for m in audit.INSTRUCTIONS:
                    contrasts[m + "_over_next"] = (
                        contrasts["F_" + m + "_correct"]
                        - contrasts["N_" + m + "_correct"]
                    )
    mask = np.ones(len(side), bool)
    result = dict(
        cases=len(side),
        cells=bars,
        full=path_report.stats(full, mask, seed),
        tests=tests,
    )
    if not contrasts:
        return result
    part = (
        balanced(contrasts, side, seed + 1)
        if natural
        else path_report.stats(contrasts, mask, seed + 1)
    )
    result["contrasts"] = part
    items = part["values"]
    if assoc:
        return result
    qualifies = not natural or min(part["sides"]) >= 20
    tests["supported_size"] = qualifies
    tests["totals"] = (
        qualifies
        and all(items[f]["joint"][0] > 0 for f in ("F_work_correct", "F_work_specific"))
        and min(items["F_work_correct"]["fits"]) > 0
    )
    a, b = items["F_direct_correct"]["joint"]
    tests["direct"] = qualifies and a > -5 and b < 5
    if "nextF" in tables:
        tests["next"] = qualifies and items["work_over_next"]["joint"][0] > 0
    return result


def report(reader, dose, stage, check):
    data, fixed, inputs = read(reader, dose, stage)
    results = {
        k: compute(k, data[k], fixed[k], 179208 + j * 17)
        for j, k in enumerate(sorted(data))
    }
    z = dict(
        reader=reader,
        dose=dose,
        stage=stage,
        source=sha256_file(__file__),
        protocol=d.LOCK,
        bootstrap=sha256_file(path_report.__file__),
        inputs=inputs,
        panels=results,
    )
    p = d.OUT / f"{reader}_{dose}_{stage}.json"
    if not check and not p.exists():
        save_json(p, z)
    assert load_json(p) == z
    print(reader, dose, stage, {k: v["tests"] for k, v in results.items()})


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("reader", choices=d.WRITERS)
    cli.add_argument("dose", type=int, choices=d.DOSES)
    cli.add_argument("stage", choices=("base", "pair", "screen", "first", "all"))
    cli.add_argument("--check", action="store_true")
    report(**vars(cli.parse_args()))
