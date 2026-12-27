"""Offline replays of calls to a new solver on demand, with and without an upfront screen."""

import argparse
from dataclasses import dataclass
from itertools import product
import math
import numpy as np

from tiebench import hx, sha256_file, save_json
from . import REPORT, ROOT
from .incremental import Plan, Group, Race, allocation
from . import report_agreements as inputs

PROTOCOL = ROOT / "prereg/v4_incremental.md"
REPLAYS = 1000


@dataclass(frozen=True)
class Work:
    plan: Plan
    scale: int
    sign: int
    output: tuple
    known: tuple
    old: np.ndarray | None
    reads: int
    free: bool = False

    def __post_init__(self):
        assert self.scale > 0 and self.sign in (-1, 1) and self.reads >= 1
        assert len(self.output) == len(self.known) == len(self.plan.groups)
        for x, v, g in zip(self.output, self.known, self.plan.groups):
            assert v.shape == x.shape == (g.size,) and np.issubdtype(x.dtype, np.integer)
            assert np.all((x >= g.low) & (x <= g.high))
            assert np.all(x[np.isfinite(v)] == v[np.isfinite(v)])
        if self.free:
            assert not any(np.isfinite(v).any() for v in self.known)

    def total(self):
        return int(
            self.plan.offset
            + sum(int(y.sum()) * g.weight for g, y in zip(self.plan.groups, self.output))
        )


def services(old, after, fixed, common, sign, free=False):
    p = allocation(*old, aligned=common)
    a, b = [np.asarray(x, int) for x in after]
    f, g = [np.asarray(x, float) for x in fixed]
    if common:
        delta = np.asarray(old[0], int) - np.asarray(old[1], int)
        assert np.array_equal(np.isfinite(f), np.isfinite(g))
        w = Work(p, (1 if free else 2) * len(a), sign, (a - b,), (f - g,), delta, 2, free)
    else:
        w = Work(p, 2 * math.lcm(len(a), len(b)), sign, (a, -b), (f, -g), None, 1)
    expected = (a.mean() - np.mean(old[0])) - (b.mean() - np.mean(old[1]))
    np.testing.assert_allclose(w.total() / w.scale, expected / (1 if free else 2), atol=1e-11)
    return w


def prepare(w, method):
    # All three designs are fixed before revealing any upgraded reader answer.
    if method == "full":
        bias = w.plan.offset
        groups = []
        for g, known in zip(w.plan.groups, w.known):
            bias += g.weight * int(np.nansum(known))
            groups.append(Group(int(np.isnan(known).sum()), g.weight, g.low, g.high))
        return Plan(bias, tuple(groups))
    if method == "difference":
        assert w.old is not None and len(w.plan.groups) == 1
        return Plan(0, (Group(len(w.old), 1, -1 - int(w.old.max()), 1 - int(w.old.min())),))
    assert method == "sample"
    return w.plan


def distribution(v, total):
    return dict(
        mean=float(np.mean(v)),
        median=float(np.median(v)),
        p90=float(np.quantile(v, 0.9)),
        fraction=float(np.mean(v) / total),
        full=float(np.mean(v == total)),
    )


def simulate(w, orders, method):
    draws = len(orders[0])
    p = prepare(w, method)
    race = Race(p, draws)
    observations = []
    screened = []
    for k, (order, y, f) in enumerate(zip(orders, w.output, w.known)):
        if method == "full":
            order = order[np.isnan(f)[order]].reshape(draws, p.groups[k].size)
        if method == "difference":
            y = y - w.old
        observations.append(y[order])
        screened.append(np.isnan(f)[order])
    exact = w.total()
    brute = np.full(draws, p.offset, dtype=np.int64)
    for g, arr in zip(p.groups, observations):
        brute += g.weight * arr.sum(1)
    assert (brute == exact).all()
    while (race.stop < 0).any():
        t = race.steps
        race.update([a[:, t : t + 64] for a in observations])
    solver = np.zeros(draws, dtype=int)
    lazy = np.zeros(draws, dtype=int)
    grade = np.zeros(draws, dtype=int)
    full = sum(g.size for g in w.plan.groups)
    for g, charge in zip(p.groups, screened):
        steps = np.minimum(race.stop, g.size)
        solver += steps
        costs = np.column_stack([np.zeros(draws, dtype=int), np.cumsum(charge, axis=1)])
        lazy += w.reads * costs[np.arange(draws), steps]
    direct = solver * w.reads
    assert (lazy <= direct).all()
    if method == "full":
        solver[:] = full
    grade[:] = direct if w.free else solver
    assert not np.any((race.stop == p.steps) & (race.answer != np.sign(exact)))
    return dict(
        solver=distribution(solver, full),
        reader_direct=distribution(direct, full * w.reads),
        reader_screened=distribution(lazy, full * w.reads),
        screened_grades=distribution(grade, full * (w.reads if w.free else 1)),
        rounds=distribution(race.stop, max(1, p.steps)),
        error=float(np.mean(race.answer != np.sign(exact))),
        census=float(np.mean(race.stop == p.steps)),
        contradictory=float(race.blocked.mean()),
    )


def trial(w, name, draws=REPLAYS):
    rng = int(hx(["incremental", name])[:15], 16)
    random = np.random.default_rng(rng)
    orders = [np.argsort(random.random((draws, g.size)), axis=1) for g in w.plan.groups]
    methods = ["sample"]
    if w.old is not None:
        methods.append("difference")
    if not w.free:
        methods.append("full")
    full = sum(g.size for g in w.plan.groups)
    return dict(
        contrast=100 * w.sign * w.total() / w.scale,
        cost_solver=full,
        cost_reader=full * w.reads,
        methods={method: simulate(w, orders, method) for method in methods},
        seed=rng,
        pure=not w.free,
        draws=draws,
    )


def selections(mode, task, reader, seeds, arms):
    if mode == "pair":
        d = inputs.format_inputs(task, reader, seeds, arms)
    elif mode in ("format", "joint"):
        d = inputs.parity_inputs(mode, task, reader, seeds, arms)
    elif mode == "dual":
        d = inputs.dual_inputs(reader, seeds, arms)
    else:
        d = inputs.shared_inputs(mode, task, reader, seeds, arms)
    layout, _, records, proof, sign = d
    common = layout[0] == layout[1]
    for (a, j), cells in records.items():
        for slot in range(2):
            old, after, fixed = [], [], []
            for x, y, z, u, v in cells:
                old.append(np.where(u[slot], x, y))
                after.append(np.where(v[slot], z, y))
                fixed.append(np.where(z == y, z, np.nan))
            yield (a, j, ("first", "last")[slot]), services(old, after, fixed, common, sign), hx(proof)


def writers(task, reader):
    from .writer_transitions import input_data, ARMS

    proof, _, _, y, _ = input_data(task, reader)
    unused = np.full((2, y.shape[-1]), np.nan)
    for i, j in product(range(2), range(y.shape[1])):
        a = ARMS[i]
        yield (
            (a, proof["seeds"][j], "slot"),
            services(y[i, j, 0], y[i, j, 1], unused, True, 1, True),
            hx(proof),
        )


def payoff_cases(task, reader, seeds, arms):
    from .four_transfer import SOURCE
    from .report_reliability import loaded, get_inputs, fixed_priority
    from .report_competition import argmax
    from .certify import known_labels

    assert task in SOURCE
    t, src, p, _, _ = get_inputs(task, no_vote=True)
    idx = np.arange(len(p.rows))
    for a, seed in product(arms, seeds):
        assert a == "set"
        tr, te, proof = loaded(task, t, src, p, reader, a, seed)
        for m in list(te)[1:]:
            v = te[m]
            baseline = fixed_priority(v, tr[m])
            mask = v.feasible.astype(bool) | ~v.feasible.any(1)[:, None]
            picked = argmax(np.where(mask, v.scores, -1.0), v.names)
            y = v.passed[idx, picked]
            fixed = known_labels(v.passed, v.feasible)
            assert (baseline[fixed >= 0] == fixed[fixed >= 0]).all()
            for label, reads in (("hashed", 1), ("expected", 4)):
                z = y[v.rotation, idx] if reads == 1 else y.sum(0)
                values = z.astype(int) - reads * baseline.astype(int)
                known = np.where(fixed >= 0, 0, np.nan)
                plan = Plan(0, (Group(len(idx), 1, -reads, reads),))
                w = Work(plan, reads * len(idx), 1, (values,), (known,), None, reads)
                yield (a, seed, m + "_" + label), w, hx(proof)


def means(entries):
    a = entries[0]
    if isinstance(a, dict):
        return {k: means([d[k] for d in entries]) for k in a}
    return float(np.mean(entries))


def report(mode, task, reader, n, controls=False, slot="both"):
    if mode == "writer":
        assert n == 3
        cases = writers(task, reader)
    elif mode == "payoff":
        cases = payoff_cases(task, reader, range(140601, 140601 + n), ("set",))
    else:
        seeds = (
            inputs.PAIR_SEEDS
            if mode in ("pair", "format")
            else inputs.JOINT_SEEDS
            if mode == "joint"
            else inputs.SEEDS
        )
        arms = inputs.ARMS if controls else inputs.ARMS[:2]
        if controls and mode == "pair":
            assert n == 1
            arms = arms[:3]
        cases = selections(mode, task, reader, seeds[:n], arms)
    records = {}
    proof = {}
    group = {}
    for (a, j, k), w, input_hash in cases:
        if slot != "both" and k != slot:
            continue
        key = f"{a}_{j}_{k}"
        result = trial(w, [mode, task, reader, key])
        proof[key] = input_hash
        records[key] = result
        tag = ("opposed" if a in ("A", "B", "first", "last") else a) + "_" + k
        group.setdefault(tag, []).append(result)
    assert records
    summary = {}
    for name, items in group.items():
        agg = means([x["methods"] for x in items])
        summary[name] = dict(
            count=len(items), mean_abs=float(np.mean([abs(r["contrast"]) for r in items])), methods=agg
        )
        print(
            mode,
            task,
            reader,
            name,
            round(summary[name]["mean_abs"], 3),
            {
                k: [round(100 * d[key]["fraction"], 2) for key in ("solver", "reader_screened")]
                + [round(d["error"], 4)]
                for k, d in agg.items()
            },
        )
    label = (
        f"{mode}_{task}_{reader}_{n}s"
        + ("_controls" if controls else "")
        + ("_" + slot if slot != "both" else "")
    )
    output = dict(
        mode=mode,
        task=task,
        reader=reader,
        n=n,
        proof=proof,
        individual=records,
        protocol=sha256_file(PROTOCOL),
        summary=summary,
    )
    save_json(REPORT / "incremental" / (label + ".json"), output, overwrite=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode", choices=("pair", "format", "joint", "dual", "source", "transfer", "writer", "payoff")
    )
    parser.add_argument("task")
    parser.add_argument("reader")
    parser.add_argument("--n", type=int, default=3, choices=(1, 2, 3))
    parser.add_argument("--controls", action="store_true")
    parser.add_argument("--slot", choices=("first", "last", "both"), default="both")
    report(**vars(parser.parse_args()))
