"""Decompose the gains from a change and bound them under missing choice logs."""

from collections import defaultdict
from itertools import product
import argparse
import numpy as np
from tiebench import load_json, save_json, sha256_file
from . import REPORT, ROOT, RUN
from .agreements import contrast
from . import report_pair, report_dual, report_parity, allocation_eval
from .crosswork import ORIG, MAIN, FIXED, SEEDS, LOCK, label
from .dual import SUB, TASKS, ARMS
from .parity import PAIR_SEEDS, JOINT_SEEDS, RIGHT, input_banks

DOC = ROOT / "prereg/v4_agreements.md"
OUT = REPORT / "agreements"


def format_inputs(task, reader, seeds, arms):
    records = {}
    controls = {}
    for j in seeds:
        gr, ch, _, p, _, meta, (x, z, y) = report_pair.read("pilot", task, reader, j, arms)
        for arm in arms:
            cells = []
            for i in range(2):
                use = ch[arm][:, :, i] == np.arange(2)[None, :, None]
                for v, m in enumerate((x, z)):
                    assert np.array_equal(np.where(use[v], p.ok[m], p.ok[y]), gr[arm][v, :, i])
                cells.append((p.ok[x], p.ok[y], p.ok[z], *use))
            records[arm, j] = cells
            controls[f"{arm}_{j}"] = meta[arm]["sha"]
    return (task, task), {task: p}, records, controls, 1


def parity_inputs(mode, task, reader, seeds, arms):
    banks = input_banks()
    layout = report_parity.setups(mode, task)
    records = {}
    controls = {}
    for a, j in product(arms, seeds):
        raw, _, _, info = report_parity.read_one(mode, task, reader, a, j, banks)
        cells = []
        for t, c, before, after, direction in layout:
            p = banks[t]
            _, _, u = report_parity.decode(raw, p, t, c, before)
            _, _, v = report_parity.decode(raw, p, t, c, after)
            cells.append((p.ok[before], p.ok[RIGHT], p.ok[after], u, v))
        records[a, j] = cells
        controls[f"{a}_{j}"] = info["done"]
    assert direction == layout[0][-1]
    return tuple(s[0] for s in layout), banks, records, controls, direction


def dual_inputs(reader, seeds, arms):
    records = {}
    controls = {}
    banks = {t: report_dual.load_panel(t, models=SUB[t]) for t in TASKS}
    for a, j in product(arms, seeds):
        d = RUN / "dual" / "main" / label(reader, a, j)
        h = load_json(d / "complete.json")
        assert sha256_file(d / "scores.json") == h["sha"]
        assert (reader, a, j) == tuple(h["args"][k] for k in ("reader", "arm", "seed"))
        raw = load_json(d / "scores.json")
        cells = []
        for t in TASKS:
            before, after, partner = SUB[t]
            p = banks[t]
            assert h["eval"][t]["hashes"] == p.hashes
            _, c, _ = report_dual.outcomes(raw[t], p, t)
            u = c == np.arange(2)[None, :, None]
            cells.append((p.ok[before], p.ok[partner], p.ok[after], *u))
        records[a, j] = cells
        controls[f"{a}_{j}"] = sha256_file(d / "complete.json")
    return TASKS, banks, records, controls, 1


def shared_inputs(mode, task, reader, seeds, arms):
    banks, raw, info = allocation_eval.panel(reader, arms, seeds, mode)
    records = {}
    controls = {"lock": sha256_file(LOCK)}
    layout = (task, "apps" if mode == "transfer" else "lcb")
    for a, j in product(arms, seeds):
        cells = []
        for t in layout:
            p = banks[t]
            data = raw[a][j][t]
            _, _, _, u = allocation_eval.get_pair(p, data, ORIG)
            _, _, _, v = allocation_eval.get_pair(p, data, MAIN)
            cells.append((p.ok[ORIG], p.ok[FIXED], p.ok[MAIN], u, v))
        records[a, j] = cells
        controls[f"{a}_{j}"] = info[label(reader, a, j)]["sha"]
    return layout, banks, records, controls, 1


def mean_table(items):
    # Per-deployment summaries, with neutral histories reported separately.
    d = items[0]
    if isinstance(d, dict):
        return {k: mean_table([v[k] for v in items]) for k in d}
    return float(np.mean(items))


def summarize(layout, banks, data, proof, orient, seeds, arms, draws):
    details = {}
    support = None
    stream = [defaultdict(lambda: defaultdict(list)) for _ in (0, 1)]
    combined = defaultdict(list)
    for a, j in product(arms, seeds):
        result, values, count = contrast(*data[a, j], orient)
        if support is None:
            support = count
        assert support == count
        for s in (0, 1):
            item = result[s]
            details[f"{a}_{j}_{s}"] = item
            combined[f"{a}_{s}"].append(item)
            if a in ("A", "B"):
                combined[f"opposed_{s}"].append(item)
            for i in (0, 1):
                for k, v in values[i, s].items():
                    if k in ("old_tied_choice", "old_score", "new_score"):
                        continue
                    stream[s][a, i, "delta"][k].append(v * orient)
    summaries = {k: mean_table(v) for k, v in combined.items()}
    resample = {}
    formula = [(t, None, None, None, orient) for t in layout]
    for s in (0, 1):
        values = report_parity.bootstrap(banks, formula, arms, stream[s], seeds, draws)
        resample[s] = {}
        for arm, metrics in values.items():
            picked = {
                name.removeprefix("allocation_delta_"): entry
                for name, entry in metrics.items()
                if name.startswith("allocation_delta_")
            }
            for k, x in picked.items():
                point = lambda a: summaries[f"{a}_{s}"]["contributions"][k]
                truth = point("A") - point("B") if arm == "A-B" else point(arm)
                np.testing.assert_allclose(x["point"], truth, atol=1e-10)
            resample[s][arm] = picked
    return dict(
        proof=proof,
        layout=layout,
        direction=orient,
        counts=support,
        individual=details,
        checkpoints=summaries,
        intervals=resample,
        resamples=draws,
    )


def report(mode, task, reader, n, control=False):
    arms = ARMS if control else ARMS[:2]
    if mode in ("pair", "format"):
        seeds = PAIR_SEEDS[:n]
    elif mode == "joint":
        seeds = JOINT_SEEDS[:n]
    else:
        seeds = SEEDS[:n]
    if mode == "pair":
        if control:
            arms = ARMS[:3]
        v = format_inputs(task, reader, seeds, arms)
    elif mode in ("joint", "format"):
        v = parity_inputs(mode, task, reader, seeds, arms)
    elif mode == "dual":
        v = dual_inputs(reader, seeds, arms)
    else:
        v = shared_inputs(mode, task, reader, seeds, arms)
    d = summarize(*v, seeds, arms, 10000)
    d.update(mode=mode, reader=reader, task=task, arms=arms, seeds=seeds, plan=sha256_file(DOC))
    name = f"{mode}_{task}_{reader}_{'-'.join(arms)}_{n}s"
    save_json(OUT / (name + ".json"), d, overwrite=True)
    f = d["checkpoints"]["opposed_0"]
    fmt = lambda v: round(float(v), 3)
    print(
        name,
        "ambiguous",
        *[fmt(x["ambiguous"]) for x in f["bounds"].values()],
        "MAE",
        *[fmt(v["error"]) for v in f["losses"].values()],
    )
    print(
        "A-B",
        *[
            fmt(d["intervals"][0]["A-B"][k]["point"])
            for k in ("actual", "closed", "opened00", "opened11", "persistent", "retained")
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("pair", "format", "joint", "dual", "source", "transfer"))
    p.add_argument("task")
    p.add_argument("reader")
    p.add_argument("--n", type=int, choices=(1, 2, 3), default=3)
    p.add_argument("--control", action="store_true")
    report(**vars(p.parse_args()))
