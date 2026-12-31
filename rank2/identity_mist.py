"""Secondary MIST25 controls for the identified-system protocol, full menus only.

Choose H, Pair and Full anew for each intervention. For the task-pooled variant,
average language-specific historical objectives (including separately calibrated
Pair) and use the same language weights to estimate one common offset model.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from rank2.mt_eval import Calibrator, choose, top
from rank2.mt_inference import interval

CONTROL_SHA = "87ed02e358ca10e305723cc42180a22c14a74e71a10a22e7520eccf4f1c95b32"
FAMILY = ("Claude-4", "Gemini-2.5-Pro", "Gemma-3-12B", "Gemma-3-27B",
          "Llama-3.1-8B", "Llama-4-Maverick")
VARIANTS = ("primary", "family_disjoint", "expanded_judges", "mean_rubrics", "pooled")
SCORES = ("History", "Pair", "PairOffset", "Full", "shuffle")
EFFECTS = ("target", "H-P", "O-P", "O-H", "F-P", "H-F", "mix_cost")


@dataclass
class Block:
    """Keep the item order and split fixed. Six systems are valid in this control."""
    systems: tuple
    judges: tuple
    scores: np.ndarray
    y: np.ndarray
    w: np.ndarray
    dimensions: int = 1

    def __post_init__(self):
        n, t, j = self.scores.shape
        assert self.systems == tuple(sorted(set(self.systems))) and t == len(self.systems)
        assert self.judges == tuple(sorted(set(self.judges))) and j == len(self.judges)
        assert self.y.shape == (n, t) and self.w.shape == (n,)
        assert np.isfinite(self.scores).all() and 0 <= self.y.min() <= self.y.max() <= 1
        assert (self.w > 0).all() and abs(self.w.sum() - 1) < 1e-12

    def restrict(self, systems):
        columns = [self.systems.index(k) for k in systems]
        return Block(tuple(systems), self.judges, self.scores[:, columns, :],
                     self.y[:, columns], self.w, self.dimensions)


@dataclass
class Rule:
    system: int
    pair: int
    full: int
    train: Block


def mean_rubrics(human, judges):
    # raw human [item, system, rubric], judges [item, system, rubric, judge]
    assert human.shape == judges.shape[:3]
    assert 1 <= human.min() <= human.max() <= 7
    assert 1 <= judges.min() <= judges.max() <= 7
    k = human.shape[-1]
    return (human.sum(axis=2) - k) / (6. * k), judges.mean(axis=2)


def expanded(task):
    from rank2.identity_verify import proof
    proof()
    from rank2.identity_data import hid
    from rank2.mist_enroll import CACHE, MANIFEST, PRIMARY, CLEAN, STRICT, header, records
    from rank2.mist_stage import ALIASES, RUBRICS, judge_key

    manifest = json.loads(MANIFEST.read_text())
    assert manifest["header"] == header() and manifest["complete"] == CLEAN
    panel = manifest["panels"][task]
    dims = tuple(RUBRICS[task])
    judges = tuple(sorted(j for j, statuses in panel["judges"].items()
                          if all(statuses[d]["strict_missing"] == statuses[d]["unfinished"] == 0
                                 for d in dims)))
    assert set(CLEAN) <= set(judges) <= set(panel["all_stop"])
    index = json.loads((CACHE / "index.json").read_text())[task]
    keys = {judge_key(task, d, row["item_id"], row["system"]): (i, r)
            for i, row in enumerate(index) for r, d in enumerate(dims)}
    assert len(keys) == len(index) * len(dims)
    scores = np.full((len(index), len(dims), len(judges)), np.nan)
    for c, judge in enumerate(judges):
        for row in records(CACHE / f"data/submissions_judge_{task}/{judge}.json"):
            pos = keys.get(row["taskid"])
            if pos is None:
                continue
            i, r = pos
            val = row["answer"].strip()
            assert row["tokens"]["finish_reason"] == "stop" and STRICT.fullmatch(val)
            assert np.isnan(scores[i, r, c])
            scores[i, r, c] = int(val)
    assert np.isfinite(scores).all()

    raw = json.loads((CACHE / f"data/humeval/{task}.json").read_bytes())
    assert len(raw) == len(index)
    labels = np.empty(scores.shape[:2])
    positions = {}
    for i, (row, item) in enumerate(zip(raw, index)):
        if task == "oeg":
            system = ALIASES.get(row["system"], row["system"])
            assert row["system"] == item["system"] and row["doc_id"] == item["group"]
            ratings = row
        else:
            system = row["model"]
            assert system == item["system"] and row["taskid"] == item["item_id"]
            ratings = row["rating"]
        assert row["language"] == item["language"]
        key = row["language"], hid(item["item_id"]), system
        assert key not in positions
        positions[key] = i
        assert all(type(ratings[d]) in (int, float) for d in dims)
        labels[i] = [ratings[d] for d in dims]
    assert 1 <= labels.min() <= labels.max() <= 7
    primary = dims.index(PRIMARY[task])
    common = [judges.index(j) for j in CLEAN]
    used = np.zeros(len(index), dtype=bool)

    def construct(table):
        code = table.name.split("/")[-1]
        indices = np.array([[positions[code, key, name] for name in table.systems] for key in table.ids])
        assert not used[indices].any() and len(np.unique(indices)) == indices.size
        used[indices] = True
        assert table.task == task and table.judges == CLEAN
        h, x = labels[indices], scores[indices]
        assert np.array_equal((h[:, :, primary] - 1.) / 6., table.y)
        assert np.array_equal(x[:, :, primary, :][:, :, common], table.scores)
        base = Block(tuple(table.systems), tuple(CLEAN), table.scores, table.y, table.w)
        all_judges = Block(base.systems, judges, x[:, :, primary, :], table.y, table.w)
        ybar, xbar = mean_rubrics(h, x[..., common])
        averaged = Block(base.systems, base.judges, xbar, ybar, base.w, len(dims))
        return dict(primary=base, family_disjoint=base.restrict(FAMILY), expanded_judges=all_judges,
                    mean_rubrics=averaged, pooled=base)

    return construct, used, dict(rubrics=dims, primary=PRIMARY[task], expanded_judges=judges)


def objectives(a):
    """Evaluate three historical objectives, without fitting any width-eight rule."""
    mu = a.w @ a.y
    value = a.w @ (top(a.scores) * a.y[:, :, None]).sum(1)
    # For integer rubric scores, calibrate on exact sums to avoid separating
    # equal gaps due to binary floating-point representations of thirds.
    levels = a.scores * a.dimensions
    assert np.allclose(levels, np.rint(levels), atol=1.e-12, rtol=0)
    accuracy = np.array([Calibrator(z, a.y).optimize(a.w[None, :])[0][0]
                         for z in np.moveaxis(np.rint(levels), 2, 0)])
    return mu, accuracy, value


def fit(history):
    """Fit on one language or on a task with equal mass per language."""
    a = history[0]
    assert all(b.systems == a.systems and b.judges == a.judges and
               b.dimensions == a.dimensions for b in history)
    means = [np.mean(rows, axis=0) for rows in zip(*(objectives(b) for b in history))]
    selected = [int(choose(row)) for row in means]
    if len(history) > 1:
        a = Block(a.systems, a.judges, np.concatenate([b.scores for b in history]),
                  np.concatenate([b.y for b in history]), np.concatenate([b.w for b in history]) /
                  len(history), a.dimensions)
        assert np.allclose(a.w @ a.y, means[0], atol=1.e-12, rtol=0)
    return Rule(*selected, train=a)


def deploy(rule, b, offsets):
    a = rule.train
    assert a.systems == b.systems and a.judges == b.judges
    h, p, f = rule.system, rule.pair, rule.full
    u = np.broadcast_to(np.eye(len(b.systems))[h], b.y.shape)
    pair = b.scores[:, :, p]
    adjusted, beta = offsets(a.scores[:, :, p], pair, a.y, a.w)
    scores = np.stack((u, pair, adjusted, b.scores[:, :, f]), axis=2)
    policy = top(scores)
    assert np.array_equal(policy[:, :, 0], u)
    choices = dict(History=a.systems[h], Pair=a.judges[p], Full=a.judges[f], slope=float(beta))
    return policy, choices


def estimates(policy, block, view):
    """The shuffle resamples shares and grades on the same component draw."""
    grade = block.y * 100.
    values = view.reduce((policy * grade[:, :, None]).sum(1))
    q, mu = view.reduce(policy[:, :, 1]), view.reduce(grade)
    raw = np.vstack((values.value, values.draw))
    control = np.r_[q.value @ mu.value, (q.draw * mu.draw).sum(1)]
    h, p, o, f = raw.T
    return np.column_stack((raw, control, p - control, h - p, o - p, o - h, f - p, h - f, h - control))


def describe(x):
    assert x.shape[1] == len(SCORES) + len(EFFECTS) and np.isfinite(x).all()
    bounds = np.asarray(interval(x[1:])).T
    fields = {k: dict(estimate=float(x[0, i]), ci=bounds[i].tolist())
              for i, k in enumerate(SCORES + EFFECTS)}
    return dict(scores={k: fields[k] for k in SCORES}, effects={k: fields[k] for k in EFFECTS})


def summarize(variants):
    report = {}
    for key in VARIANTS:
        report[key] = describe(variants[key])
        if key != "primary":
            report[key]["minus_primary"] = describe(variants[key] - variants["primary"])
    return report


def average(values):
    return {k: sum(x[k] for x in values) / len(values) for k in VARIANTS}


def run():
    from rank2.identity_verify import proof
    proof()
    from rank2.identity_verify import Shared, DRAWS, SEED, TARGET
    from rank2.identity_data import ROOT, LOCK, sha, read
    from rank2.menu import offsets
    from rank2.decision import save

    assert sha(ROOT / "prereg/rank2_identity_controls.md") == CONTROL_SHA
    primary = read("mist", assess=True)
    locked = json.loads(LOCK["mist"].read_text())["panels"]
    assert set(locked) == set(primary) and len(primary) == 24
    base = Shared()
    reports, task_means, designs = {}, {}, {}
    for task, size in (("oeg", 10), ("xlsum", 14)):
        keys = sorted(k for k, (a, _) in primary.items() if a.task == task)
        assert len(keys) == size
        extend, used, info = expanded(task)
        panels = {k: [extend(d) for d in primary[k]] for k in keys}
        assert used.all()
        pooled = fit([panels[k][0]["primary"] for k in keys])
        info["primary_judges"] = pooled.train.judges
        info["primary_systems"] = pooled.train.systems
        designs[task] = info
        values = []
        for key, (past, future) in panels.items():
            a, b = primary[key]
            lock = locked[key]
            assert lock["history"] == a.desc() and lock["future"] == dict(b.desc(), labels=None)
            assert a.judges == lock["judges"] and a.systems == lock["systems"]
            spec = base.view(b, b.w)
            measurements, selected = {}, {}
            for variant in VARIANTS:
                rule = pooled if variant == "pooled" else fit([past[variant]])
                actions, selected[variant] = deploy(rule, future[variant], offsets)
                if variant == "primary":
                    assert (rule.system, rule.pair, rule.full) == (
                        lock["system"], lock["choices"]["Pair"], lock["choices"]["Full"])
                    assert hashlib.sha256(actions.astype("<f8").tobytes()).hexdigest() == lock["decision"]
                measurements[variant] = estimates(actions, future[variant], spec)
            reports[key] = dict(history=len(a.ids), assessment=len(b.ids),
                                history_groups=len(set(a.groups)), assessment_groups=len(set(b.groups)),
                                choices=selected, results=summarize(measurements))
            values.append(measurements)
        task_means[task] = average(values)
        del values

    proof()
    summary = {k: summarize(v) for k, v in task_means.items()}
    summary["mist"] = summarize(average(list(task_means.values())))
    output = dict(job=os.environ["SLURM_JOB_ID"], proof=sha(TARGET), code=sha(Path(__file__)),
                  controls=CONTROL_SHA, draws=DRAWS, seed=SEED, width="full", family=FAMILY,
                  designs=designs, panels=reports, summary=summary,
                  notes=[
                      "Primary language fits use all their own historical rows. Every control refits H, P, F and O.",
                      "Pooled H, P and F maximize equal-language averages within task. Pair accuracy uses each "
                      "language's optimal threshold. The pooled offset shares the same equal-language historical "
                      "distribution so one fitted intervention applies across all languages of that task.",
                      "Equal task mass, equal language mass within task, then uniform component and within-component "
                      "weights. The shuffle remains within language. Confidence intervals condition on fitted rules, "
                      "shared raters and the observed language panels. Small group counts limit precision.",
                      "Paired differences subtract the primary on the same items and component draws. Changing "
                      "the menu or mean rubric also changes the choice set or the outcome scale.",
                      "Nominal family exclusions do not establish training independence. Mean-rubric calibration "
                      "uses integer sums proportional to means so equal score gaps stay tied."
                  ])
    save(Path(os.environ["RANK_PRIVATE"]) / "identity_mist.json", output)


def self_test():
    from types import SimpleNamespace
    from rank2.mt_eval import group_weights
    from rank2.mt_inference import Resampling

    def block(y, x):
        return Block(tuple("ABCDEF"), ("J0", "J1"), x.astype(float), y.astype(float),
                     np.ones(len(y)) / len(y))

    # Seven rows of a weaker language should not outweigh two of another.
    a = block(np.tile([1, 0, 0, 0, 0, 0], (2, 1)), np.ones((2, 6, 2)))
    b = block(np.tile([0, .8, 0, 0, 0, 0], (7, 1)), np.ones((7, 6, 2)))
    a.scores[:, 0, 0] = 7
    a.scores[:, 1, 1] = 7
    rule = fit([a, b])
    assert rule.system == rule.full == rule.pair == 0 and fit([b]).system == 1
    assert np.concatenate([a.y, b.y]).mean(0).argmax() == 1
    assert a.restrict(tuple("ACF")).scores.shape == (2, 3, 2)
    human = np.tile([1., 7., 4.], (2, 6, 1))
    grades, means = mean_rubrics(human, np.repeat(human[:, :, :, None], 2, axis=3))
    assert np.all(grades == .5) and np.all(means == 4)

    future = block(np.eye(6)[:3], np.ones((3, 6, 2)))
    future.scores[0, :2, 0] = 5
    future.scores[1, 0, 0] = 3
    future.scores[2, 2, 0] = 7
    def mock(x, z, y, w):
        assert np.isclose(w[:2].sum(), .5) and np.isclose(w[2:].sum(), .5)
        return np.broadcast_to(w @ y, z.shape), 0.
    action, _ = deploy(rule, future, mock)
    np.testing.assert_allclose(action[0, :2, 1], .5)
    assert np.array_equal(action[:, :, 0], action[:, :, 2])
    groups = np.array(["x", "x", "y"])
    d = SimpleNamespace(groups=groups)
    base = Resampling({"toy": d}, draws=13, seed=41)
    seen = estimates(action, future, base.view(d, group_weights(groups)))
    for i, e in enumerate(np.vstack([np.ones(2), base.exp])):
        w = np.array([e[0] / 2, e[0] / 2, e[1]]) / e.sum()
        expected = 100 * np.array([w[0], w[0]/2 + w[2], w[0], w[0]/2 + w[2],
                                   w @ (action[:, :, 1] @ future.y.T) @ w])
        np.testing.assert_allclose(seen[i, :5], expected)
        np.testing.assert_allclose(seen[i, 5], expected[1] - expected[4], atol=1e-12)
    report = summarize(dict.fromkeys(VARIANTS, seen))
    assert report["pooled"]["minus_primary"]["effects"]["H-P"]["ci"] == [0., 0.]


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("The proof requires Python assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    if parser.parse_args().self_test:
        self_test()
        print("Synthetic MIST control checks passed")
    else:
        run()
