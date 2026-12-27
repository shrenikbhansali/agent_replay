"""Assess allocation decisions on the complement of each audit sample."""

import argparse
from collections import defaultdict
import numpy as np
from tiebench import hx, load_json, save_json, sha256_file
from . import REPORT
from .report_pair import read
from .crosswork import SEEDS, LOCK, ORIG, MAIN, label
from .allocation_eval import panel, get_pair
from .dual import ARMS

SIZES = (1, 2, 4, 8, 16, 32, 64, 128)
METRICS = (
    "coin",
    "one",
    "two",
    "old_picks",
    "weighted",
    "new_picks",
    "benefit_strong",
    "benefit_weak",
    "paired",
    "new_with_log",
)
OUT = REPORT / "small_audit"


def normal_grade(gr, choose, slot):
    # Columns are the old and new accuracy and indicator of using the designated member.
    return np.array([gr[0], gr[1], choose[0] == slot, choose[1] == slot], float)


def design(n, seed, draws, sizes):
    assert 0 < min(sizes) and max(sizes) < n
    rng = np.random.default_rng(seed)
    # One nested random permutation per trial. Each prefix induces an SRS.
    return np.array([rng.permutation(n)[: max(sizes)] for _ in range(draws)])


def trial(values, idx):
    assert values.ndim == 2 and values.shape[0] == 4 and np.isin(values, [0, 1]).all()
    pop = values.mean(1)[:, None]
    if idx is None:
        return pop, pop, pop
    m = idx.shape[1]
    total = values[:, idx].sum(2)
    return total / m, (values.sum(1)[:, None] - total) / (values.shape[1] - m), pop


def regret(truth, score):
    # D is the difference between two equally costly allocations in total-traffic points.
    score = np.asarray(score, dtype=float)
    pred = np.where(np.abs(score) < 1e-10, 0, np.sign(score))
    return (np.abs(truth) - truth * pred) / 2


def run(first, second, indices, deltas, direction=1):
    # The action always allocates the stronger solver. When an incumbent is
    # stronger than its substitute, its benefit is old minus new.
    assert direction in (-1, 1)
    a, va, pa = trial(first, indices[0])
    b, vb, pb = trial(second, indices[1])
    actual = direction * 50 * ((va[1] - va[0]) - (vb[1] - vb[0]))
    new = a[1] - b[1]
    margin = a[0] - b[0]
    signal = dict(
        coin=0,
        one=1,
        two=-1,
        old_picks=a[2] - b[2],
        weighted=a[2] * deltas[0] - b[2] * deltas[1],
        new_picks=a[3] - b[3],
        benefit_strong=margin,
        benefit_weak=-margin,
        paired=direction * (new - margin),
        new_with_log=direction * (new - (pa[0] - pb[0])),
    )
    assert tuple(signal) == METRICS
    return np.array([regret(actual, score).mean() for score in signal.values()])


def pair(task, reader, seeds=None):
    seeds = seeds or ((140201,) if task == "tab" else (140201, 140202, 140203))
    out = []
    proof = []
    for seed in seeds:
        arms = ["A", "B"] if seed != 140201 else ["A", "B", "equal"]
        gr, ch, _, p, _, receipts, (old, new, other) = read("pilot", task, reader, seed, arms)
        proof.append(receipts)
        gain = float((p.ok[new] - p.ok[old]).mean())
        assert gain > 0
        for a in arms:
            for s in (0, 1):
                x, y = [normal_grade(gr[a][:, s, c], ch[a][:, s, c], s) for c in (0, 1)]
                out.append((a, seed, s, x, y, (1.0, 1.0)))
    return out, proof, [gain, gain], [int(p.ok[k].sum()) for k in (old, other)]


def transfer(task, reader, mode, seeds):
    banks, raw, proof = panel(reader, ARMS, seeds, mode)
    tasks = (task, "lcb" if mode == "source" else "apps")
    record = load_json(LOCK)
    out = []
    for arm in ARMS:
        for seed in seeds:
            config = record["estimates"][label(reader, arm, seed)]["forecasts"][MAIN]
            expected = tuple(config[t]["solo"][0] for t in ("bird", "lcb"))
            for s in (0, 1):
                views = []
                for t in tasks:
                    data = raw[arm][seed][t]
                    _, gr0, ch0, _ = get_pair(banks[t], data, ORIG)
                    _, gr1, ch1, _ = get_pair(banks[t], data, MAIN)
                    views.append(normal_grade([gr0[s], gr1[s]], [ch0[s], ch1[s]], s))
                out.append((arm, seed, s, *views, expected))
    change = [float((banks[t].ok[MAIN] - banks[t].ok[ORIG]).mean()) for t in tasks]
    return out, proof, change


def summarize(mode, task, reader, draws=2000, seeds=SEEDS, tab_reps=1):
    if mode == "pair":
        items, proof, gains, solo = pair(
            task, reader, tuple(range(140201, 140201 + tab_reps)) if task == "tab" else None
        )
        sign_key = {-1: "benefit_weak", 0: "coin", 1: "benefit_strong"}[int(np.sign(solo[0] - solo[1]))]
    else:
        items, proof, gains = transfer(task, reader, mode, seeds)
    n1, n2 = (v.shape[1] for v in items[0][3:5])
    seed = int(hx(["sampling", task])[:8], 16)
    ix = design(n1, seed, draws, SIZES)
    iy = ix if mode == "pair" else design(n2, seed + 1, draws, SIZES)
    summary = {}
    snapshots = {}
    for m in (*SIZES, None):
        indices = (None, None) if m is None else (ix[:, :m], iy[:, :m])
        point = defaultdict(list)
        by_arm = defaultdict(list)
        for a, j, s, left, right, scales in items:
            key = "first" if s == 0 else "last"
            v = run(left, right, indices, scales)
            if a in ("A", "B"):
                point[key].append(v)
            by_arm[f"{a}_{key}"].append(v)
            if m is None:
                record = dict(
                    contrast_pp=50
                    * (left[1].mean() - left[0].mean() - right[1].mean() + right[0].mean()),
                    old_rates=[left[2].mean(), right[2].mean()],
                    weight=scales,
                    regret=v.tolist(),
                )
                snapshots[f"{a}_{key}_{j}"] = record
        results = {}
        for k, z in {**point, **by_arm}.items():
            results[k] = dict(zip(METRICS, np.mean(z, axis=0).tolist()))
            if mode == "pair":
                results[k]["old_signed"] = results[k][sign_key]
        summary[str(m or "full")] = results
    record = dict(
        task=task,
        mode=mode,
        reader=reader,
        draws=draws,
        n=[n1, n2],
        actual_changes=gains,
        methods=list(METRICS),
        sources=proof,
        protocol=sha256_file(REPORT.parents[1] / "prereg/v4_small_audit.md"),
        full=snapshots,
        regret_pp=summary,
    )
    if mode == "pair":
        record["old_solo_counts"] = solo
        record["sign_adaptive"] = dict(
            source=sign_key, plan=sha256_file(REPORT.parents[1] / "prereg/v4_parity.md")
        )
    tag = f"_{tab_reps}s" if mode == "pair" and task == "tab" and tab_reps > 1 else ""
    save_json(OUT / f"{mode}_{task}_{reader}{tag}.json", record, overwrite=True)
    for m in ["1", "8", "32", "128", "full"]:
        print(
            mode,
            task,
            reader,
            m,
            *[
                round(summary[m]["first"][k], 3)
                for k in ("coin", "old_picks", "paired", "new_with_log", "benefit_strong")
            ],
        )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("mode", choices=["pair", "source", "transfer"])
    a.add_argument("--reader")
    a.add_argument("--task")
    a.add_argument("--tab-reps", type=int, choices=(1, 2, 3), default=1)
    cfg = a.parse_args()
    names = dict(pair=("bird", "lcb", "tab"), source=("bird",), transfer=("public_bird", "spider"))[
        cfg.mode
    ]
    for t in [cfg.task] if cfg.task else names:
        for r in [cfg.reader] if cfg.reader else ("qwen3", "o37"):
            summarize(cfg.mode, t, r, tab_reps=cfg.tab_reps)
