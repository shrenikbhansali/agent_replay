"""Replay registered finite-bank reader calls with shared random permutations."""

from __future__ import annotations
from collections import defaultdict
import argparse
from itertools import product
import numpy as np
from tiebench import hx, save_json, sha256_file
from . import ROOT, REPORT
from .certify import Bounds, Decision, strata, schedule, known_labels
from . import report_pair, report_parity
from .parity import PAIR_SEEDS, JOINT_SEEDS, RIGHT, input_banks
from . import allocation_eval
from .crosswork import ORIG, MAIN, FIXED, SEEDS, LOCK
from .dual import ARMS

PROTOCOL = ROOT / "prereg/v4_certification.md"
OUT = REPORT / "certify"


def prefixes(groups, answer, random):
    # The evaluator sees only cumulative prefix counts, not the suffix.
    # The offline simulation uses the same underlying uniform order for
    # methods with different eligibility sets.
    result = []
    for g in groups:
        order = np.argsort(random[:, g.indices], axis=1)
        y = answer[g.indices] ^ g.flip
        result.append(np.cumsum(y[order], axis=1, dtype=np.int32))
    return result


def decisions(decision, target, random, method, alpha=0.05):
    draws = len(random)
    base, groups = strata(decision, method)
    available = sum(map(len, groups))
    bounds = Bounds(base, groups, alpha, draws)
    counts = prefixes(groups, target, random)
    n = len(decision.fixed)
    truth = decision.evaluate(target)
    exact = base
    for g, arr in zip(groups, counts):
        exact += g.weight * arr[:, -1].astype(np.int64)
    assert np.all(exact == truth)
    costs = np.full(draws, available, int)
    answer = np.full(draws, np.sign(truth), int)
    decided = np.zeros(draws, bool)
    forced = np.zeros(draws, bool)
    for step in [0] + schedule(groups):
        if step:
            bounds.update(step, [row[:, min(step, len(g)) - 1] for g, row in zip(groups, counts)])
        used = sum(min(step, len(g)) for g in groups)
        if used == available:
            break  # every remaining trial returns the exact census
        sign, done = bounds.decide()
        take = done & ~decided
        answer[take] = sign[take]
        costs[take] = used
        forced |= bounds.invalid & ~decided
        decided |= take
        if decided.all():
            break
    mistakes = answer != np.sign(truth)
    assert (costs <= available).all() and not mistakes[costs == available].any()
    return dict(
        calls=costs.mean(),
        median=float(np.median(costs)),
        p90=float(np.percentile(costs, 90)),
        fraction=costs.mean() / n,
        groups=[len(g) for g in groups],
        eligible=available,
        census=float(np.mean(costs == available)),
        error=float(mistakes.mean()),
        invalid=float(forced.mean()),
        stopped={m: float(np.mean(costs <= m)) for m in (0, 8, 32, 64, 128, 256)},
    )


def simulate(decision, target, key, draws=1000):
    seed = int(hx(["risk", key])[:15], 16)
    target = np.asarray(target, int)
    assert target.ndim == 1 and np.isin(target, [0, 1]).all()
    sol = decision.evaluate(target)
    u = np.random.default_rng(seed).random((draws, len(target)))
    methods = ["direct", "screen"] + ([] if decision.predicted is None else ["prior", "split"])
    values = {m: decisions(decision, target, u, m) for m in methods}
    answer = dict(
        contrast=100 * sol / decision.scale,
        numerator=sol,
        scale=decision.scale,
        n=len(target),
        ambiguous=int(np.sum(decision.fixed < 0)),
        draws=draws,
        rng=seed,
        methods=values,
    )
    if decision.predicted is not None:
        v = np.where(decision.fixed < 0, decision.predicted, decision.fixed)
        answer["proxy_pp"] = 100 * decision.evaluate(v) / decision.scale
    return answer


def pure_component(grade, first_use, alternative, other):
    # The new first-use choices are deliberately ignored.
    fixed = known_labels(np.column_stack([alternative, other]))
    return dict(
        old=grade[0], target=grade[1], fixed=fixed, predicted=np.where(first_use, alternative, other)
    )


def allocation(data, orientation):
    values = lambda name: np.concatenate([x[name] for x in data])
    d = Decision.allocation(
        data[0]["old"], data[1]["old"], values("fixed"), values("predicted"), orientation
    )
    y = values("target")
    gains = [(row["target"] - row["old"]).mean() for row in data]
    np.testing.assert_allclose(
        d.evaluate(y) / d.scale, orientation * (gains[0] - gains[1]) / 2, atol=1.0e-12
    )
    return d, y


def formats(task, reader, seeds, arms):
    for seed in seeds:
        a = tuple(arms) + (("equal",) if seed == PAIR_SEEDS[0] else ())
        gr, ch, _, p, _, meta, (old, new, other) = report_pair.read("pilot", task, reader, seed, a)
        for arm, s in product(a, (0, 1)):
            data = [
                pure_component(gr[arm][:, s, c], ch[arm][0, s, c] == s, p.ok[new], p.ok[other])
                for c in range(2)
            ]
            yield (arm, seed, ("first", "last")[s]), allocation(data, 1), meta[arm]["sha"]


def parity(mode, task, reader, seeds, arms):
    banks = input_banks()
    layout = report_parity.setups(mode, task)
    for arm, seed in product(arms, seeds):
        raw, _, _, meta = report_parity.read_one(mode, task, reader, arm, seed, banks)
        for slot in range(2):
            data = []
            for t, c, before, after, orient in layout:
                p = banks[t]
                _, a, u = report_parity.decode(raw, p, t, c, before)
                _, b, _ = report_parity.decode(raw, p, t, c, after)
                data.append(pure_component([a[slot], b[slot]], u[slot], p.ok[after], p.ok[RIGHT]))
            yield (arm, seed, ("first", "last")[slot]), allocation(data, orient), meta["done"]


def cross(mode, task, reader, seeds, arms):
    banks, raw, meta = allocation_eval.panel(reader, arms, seeds, mode)
    names = (task, "apps" if mode == "transfer" else "lcb")
    for arm, seed, s in product(arms, seeds, (0, 1)):
        values = []
        for t in names:
            row = raw[arm][seed][t]
            p = banks[t]
            _, a, u, _ = allocation_eval.get_pair(p, row, ORIG)
            _, b, _, _ = allocation_eval.get_pair(p, row, MAIN)
            values.append(pure_component([a[s], b[s]], u[s] == s, p.ok[MAIN], p.ok[FIXED]))
        yield (arm, seed, ("first", "last")[s]), allocation(values, 1), hx([sha256_file(LOCK), meta])


def payoff(name, reader, seeds, arms):
    from .report_reliability import loaded, get_inputs, fixed_priority
    from .report_competition import argmax
    from .banks import crossfit

    task, src, p, _, _ = get_inputs(name, no_vote=True)
    idx = np.arange(len(p.rows))
    for a, seed in product(arms, seeds):
        assert not a.startswith("verify")
        tr, te, record = loaded(name, task, src, p, reader, a, seed)
        for m, v in te.items():
            fb = fixed_priority(v, tr[m]) if task != name else crossfit(p, v.names)[1]
            ok = v.passed
            valid = v.feasible
            active = valid.astype(bool) | ~valid.any(1)[:, None]

            def grade(scores):
                choices = argmax(np.where(active, scores, -1), v.names)
                return ok[idx, choices]

            y = grade(v.scores)
            fixed = known_labels(ok, valid)
            prior = grade(te[ORIG].scores) if m != ORIG else None
            for cost in ("hashed", "expected"):
                one = cost == "hashed"
                view = lambda x: x[v.rotation, idx] if one else x.ravel()
                old = fb if one else np.tile(fb, 4)
                labels = fixed if one else np.tile(fixed, 4)
                pred = None if prior is None else view(prior)
                d = Decision.versus(old, labels, pred)
                z = view(y)
                yield (a, seed, m + "_" + cost), (d, z), hx(record)


def totals(table):
    # Each checkpoint is a separate decision. We do not average reader
    # accuracies before computing the difficulty of a decision.
    store = defaultdict(list)
    for k, v in table.items():
        arm, _, which = k.split("_", 2)
        store[f"{arm}_{which}"].append(v)
        if arm in ("A", "B"):
            store["opposed_" + which].append(v)
    data = {}
    for k, items in store.items():
        data[k] = dict(
            decisions=len(items),
            mean_abs_pp=float(np.mean([abs(r["contrast"]) for r in items])),
            known=float(np.mean([1 - r["ambiguous"] / r["n"] for r in items])),
        )
        for method in items[0]["methods"]:
            data[k][method] = {
                metric: float(np.mean([r["methods"][method][metric] for r in items]))
                for metric in ("fraction", "calls", "error", "census", "median", "p90")
            }
    return data


def report(mode, task, reader, n, policy=None):
    if mode == "pair":
        seeds, arms = PAIR_SEEDS[:n], ("A", "B")
        cases = formats(task, reader, seeds, arms)
    elif mode in ("format", "joint"):
        seeds = (PAIR_SEEDS if mode == "format" else JOINT_SEEDS)[:n]
        arms = ARMS[:2] if mode == "format" or policy == "AB" else ARMS
        cases = parity(mode, task, reader, seeds, arms)
    elif mode == "payoff":
        seeds, arms = tuple(range(140601, 140601 + n)), (policy or "set",)
        cases = payoff(task, reader, seeds, arms)
    else:
        seeds, arms = SEEDS[:n], ARMS[:2] if policy == "AB" else ARMS
        cases = cross(mode, task, reader, seeds, arms)
    results = {}
    receipts = {}
    for key, (d, y), proof in cases:
        tag = "_".join(map(str, key))
        assert tag not in results
        results[tag] = simulate(d, y, [mode, task, reader, tag])
        receipts[tag] = proof
    summary = totals(results)
    name = f"{mode}_{task}_{reader}_{'-'.join(arms)}_{n}s"
    save_json(
        OUT / (name + ".json"),
        dict(
            mode=mode,
            task=task,
            reader=reader,
            seeds=seeds,
            protocol=sha256_file(PROTOCOL),
            inputs=receipts,
            alpha=0.05,
            individual=results,
            summary=summary,
        ),
        overwrite=True,
    )
    for k, v in summary.items():
        if mode == "payoff" or k.startswith("opposed"):
            print(
                name,
                k,
                "known",
                round(100 * v["known"], 2),
                "cost percent and error percent",
                {
                    m: (round(100 * v[m]["fraction"], 2), round(100 * v[m]["error"], 2))
                    for m in ("direct", "screen", "prior", "split")
                    if m in v
                },
            )
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("pair", "format", "joint", "source", "transfer", "payoff"))
    p.add_argument("task")
    p.add_argument("reader")
    p.add_argument("--n", type=int, default=3, choices=(1, 2, 3))
    p.add_argument("--policy")
    args = p.parse_args()
    report(**vars(args))
