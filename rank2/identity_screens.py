"""WMT26 cESA screen sensitivity. Run only after the three-source proof.

The synthetic self-test needs no archives, metadata, proof or assessment files.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from rank2.mt_eval import choose, group_weights

POLICIES = ("History", "Pair", "PairOffset", "Full", "Correlation")
CASES = ("observed", "averaged", "all_triples")
EFFECTS = {"H-P": (0, 1), "O-P": (2, 1), "O-H": (2, 0), "F-P": (3, 1),
           "F-H": (3, 0), "O-F": (2, 3), "C-P": (4, 1), "C-H": (4, 0), "C-F": (4, 3), "C-O": (4, 2)}
CHANGES = {"observed-averaged": (0, 1), "averaged-all_triples": (1, 2),
           "observed-all_triples": (0, 2)}
CONTROLS = "87ed02e358ca10e305723cc42180a22c14a74e71a10a22e7520eccf4f1c95b32"


@dataclass
class Triples:
    keep: np.ndarray            # mask in the original split
    parent: np.ndarray          # screen -> retained item position
    system: np.ndarray          # screen x 3 original system indices
    grade: np.ndarray           # 0-100, one rater on each screen
    counts: np.ndarray          # intact screens per retained item
    support: dict


def align(table, lookup):
    """Join by item digest, cross-check primary means, then keep intact screens.

    Never collapse repeated screens. Reference-containing or incomplete screens
    still contribute to the primary grade means but are not menu observations.
    """
    assert len(lookup) == len(table.ids) and set(lookup) == set(table.ids)
    column = {s: k for k, s in enumerate(table.systems)}
    counts = np.zeros(len(table.ids), dtype=int)
    slots, grades = [], []
    total = repeats = 0
    for i, item in enumerate(table.ids):
        ratings = [[] for _ in column]
        seen = set()
        for screen in lookup[item]:
            total += 1
            raw = screen["task2_pred"]
            linked = []
            for system, grade in raw.items():
                if system not in column or str(grade).lower() in ("none", "null", "nan", ""):
                    continue
                k = column[system]
                value = float(grade)
                assert 0 <= value <= 100
                ratings[k].append(value)
                linked.append((k, value))
            if len(linked) != 3:
                continue
            # An unexpected fourth entry cannot be silently dropped.
            assert len(raw) == 3 and screen["annotator_id"] is not None
            ids, values = zip(*sorted(linked))
            assert len(set(ids)) == 3
            repeats += int(ids in seen)
            seen.add(ids)
            slots.append(ids)
            grades.append(values)
            counts[i] += 1
        assert all(ratings)
        means = np.array([np.mean(v) / 100 for v in ratings])
        assert np.array_equal(means, table.y[i]), "screen join disagrees with primary grades"
    keep = counts > 0
    n_groups = len(set(table.groups[keep]))
    assert n_groups > 1, "insufficient component support for this direction"
    retained = counts[keep]
    parent = np.repeat(np.arange(len(retained)), retained)
    support = dict(items_total=int(len(keep)), items=int(keep.sum()),
                   groups_total=len(set(table.groups)), groups=n_groups,
                   screens_total=total, intact=len(slots), repeated_menus=repeats,
                   min_per_item=int(retained.min()), max_per_item=int(retained.max()))
    assert len(slots) == len(parent)
    return Triples(keep, parent, np.asarray(slots), np.asarray(grades), retained, support)


def extract(pairs):
    from rank2.identity_verify import proof
    proof()
    from rank2.w26_stage import DATA, SOURCES, sha
    import pyarrow.parquet as pq

    archive = DATA / "wmt26-grand.parquet"
    assert sha(archive) == SOURCES[archive.name][1]
    # Each direction can have a different set and order of machine systems.
    owner, by_split = {}, {}
    for key, sides in pairs.items():
        for split, table in enumerate(sides):
            by_split[key, split] = {}
            for item in table.ids:
                assert item not in owner
                owner[item] = (key, split)
    for batch in pq.ParquetFile(archive).iter_batches(
            columns=["item_id", "ground_truth__record"], batch_size=128, use_threads=False):
        for raw in batch.to_pylist():
            key = raw["item_id"]
            item = hashlib.sha256(key.encode()).hexdigest()
            if item not in owner:
                continue
            label, split = owner.pop(item)
            collection, src, tgt, *_ = key.split("_###_")
            assert collection == "official" and label == f"w26/{src}~{tgt}"
            record, = json.loads(raw["ground_truth__record"])
            assert record.get("item_id", key) == key
            by_split[label, split][item] = record["screens"]
    assert not owner, "missing locked item"
    return by_split


def difference_correlation(scores, weights, screens):
    """Weighted Pearson on each pair and its reverse. Both weighted means vanish."""
    p = screens.parent
    w = weights[p] / screens.counts[p]
    assert np.allclose(np.bincount(p, weights=w), weights, rtol=0, atol=1e-13)
    local = scores[p[:, None], screens.system, :]
    i, j = np.triu_indices(3, 1)
    dx = local[:, i, :] - local[:, j, :]
    dy = screens.grade[:, i] - screens.grade[:, j]
    # Including both orientations multiplies each of the three moments by
    # exactly two. The same factor cancels in the ratio, as does 1/3 per pair.
    xx = np.einsum("r,rpj,rpj->j", w, dx, dx)
    yy = np.einsum("r,rp,rp->", w, dy, dy)
    xy = np.einsum("r,rpj,rp->j", w, dx, dy)
    denominator = np.sqrt(xx * yy)
    corr = np.divide(xy, denominator, out=np.zeros_like(xy), where=denominator > 0)
    assert np.isfinite(corr).all() and np.max(np.abs(corr)) < 1 + 1e-10
    return corr


def outcomes(scores, averaged, screens):
    """Return [retained item, scenario, policy] in original cESA points."""
    assert averaged.shape == scores.shape[:2] and len(averaged) == len(screens.counts)
    p, ids = screens.parent, screens.system
    local = scores[p[:, None], ids, :]
    maxima = local == local.max(axis=1, keepdims=True)
    prob = maxima / maxima.sum(axis=1, keepdims=True)
    ratings = np.stack((screens.grade, averaged[p[:, None], ids]), axis=-1)
    observed = np.einsum("rsj,rsk->rkj", prob, ratings)
    result = np.zeros((len(averaged), 3, scores.shape[2]))
    np.add.at(result[:, :2], p, observed)
    result[:, :2] /= screens.counts[:, None, None]

    # Uniform triples without replacement. Each tied maximum shares the
    # probability mass of all triples whose best score is in its tie class.
    n, t, m = scores.shape
    def triples(k):
        return k * (k - 1) * (k - 2) // 6
    for j in range(m):
        s = scores[:, :, j]
        less = (s[:, :, None] > s[:, None, :]).sum(2)
        ties = (s[:, :, None] == s[:, None, :]).sum(2)
        selection = (triples(less + ties) - triples(less)) / (ties * triples(t))
        assert np.allclose(selection.sum(1), 1.0, atol=1e-12, rtol=0)
        result[:, 2, j] = (selection * averaged).sum(1)
    assert np.isfinite(result).all() and result.min() >= -1e-10 and result.max() <= 100 + 1e-10
    return result


def assess(a, b, frozen, history, test, shared):
    from rank2.identity_fit import order_digest
    from rank2.menu import primary

    assert frozen["systems"] == a.systems == b.systems and frozen["judges"] == a.judges == b.judges
    assert frozen["history"] == a.desc() and frozen["future"] == dict(b.desc(), labels=None)
    rules, _ = primary(a.scores, a.y, b.scores, a.w, frozen["choices"], extra=False)
    for label in POLICIES[:4]:
        assert order_digest(rules[label]) == frozen["orders"][label]
    # Recompute item weights after removing items without intact triples.
    # Only the extra correlation criterion is fitted on this restricted history.
    train = a.subset(history.keep)
    corr = difference_correlation(train.scores, train.w, history)
    chosen = int(choose(corr))
    rules["Correlation"] = b.scores[:, :, chosen]
    future = b.subset(test.keep)
    scores = np.stack([rules[k][test.keep] for k in POLICIES], axis=2)
    x = outcomes(scores, future.y * 100, test)
    support = dict(history=history.support, assessment=test.support,
                   correlation_judge=a.judges[chosen], historical_correlation=float(corr[chosen]))
    estimate = shared.view(future, future.w).reduce(x.reshape(len(x), -1))
    return estimate, support


def describe(estimate):
    """Paired changes use exactly the same component draws as each marginal."""
    from rank2.mt_inference import interval

    point = estimate.value.reshape(3, len(POLICIES))
    draws = estimate.draw.reshape(-1, 3, len(POLICIES))
    def section(v, d):
        def info(x, sample):
            return dict(estimate=float(x), ci=interval(sample))
        scores = {key: info(v[i], d[:, i]) for i, key in enumerate(POLICIES)}
        effects = {k: info(v[i] - v[j], d[:, i] - d[:, j]) for k, (i, j) in EFFECTS.items()}
        return dict(scores=scores, effects=effects)

    return dict(cases={name: section(point[i], draws[:, i]) for i, name in enumerate(CASES)},
                changes={name: section(point[i] - point[j], draws[:, i] - draws[:, j])
                         for name, (i, j) in CHANGES.items()})


def run():
    from rank2.identity_verify import proof
    proof()
    from rank2.identity_verify import Shared, DRAWS, SEED, TARGET
    from rank2.identity_data import read, LOCK, ROOT, DIR, sha
    from rank2.mt_inference import average
    from rank2.decision import save

    assert sha(ROOT / "prereg/rank2_identity_controls.md") == CONTROLS
    locked = json.loads(LOCK["w26"].read_text())["panels"]
    enrollment = json.loads((DIR / "w26_enroll.json").read_text())["design"]["panels"]
    pairs = read("w26", assess=True)
    assert len(pairs) == 4 and set(pairs) == set(locked)
    screens = extract(pairs)
    shared = Shared()
    estimates, report = [], {}
    for key, (a, b) in sorted(pairs.items()):
        sets = [align(table, screens[key, i]) for i, table in enumerate((a, b))]
        for data, split in zip(sets, ("select", "assess")):
            record = enrollment[key.split("/", 1)[1]][split]
            assert data.support["screens_total"] == record["screens"]
            assert data.support["intact"] == record["triples"]
        result, support = assess(a, b, locked[key], *sets, shared)
        estimates.append(result)
        report[key] = dict(support=support, **describe(result))
    proof()
    audit = dict(job=os.environ["SLURM_JOB_ID"], code=sha(Path(__file__)), proof=sha(TARGET),
                 controls=CONTROLS, draws=DRAWS, seed=SEED, width=3,
                 policies=list(POLICIES), panels=report, summary=describe(average(estimates)))
    save(Path(os.environ["RANK_PRIVATE"]) / "identity_screens.json", audit)


def synthetic():
    """Repeated and partial menus, exact ties, a removed item and a shared group."""
    from itertools import combinations, permutations
    from types import SimpleNamespace
    from rank2.mt_inference import Resampling

    systems = list("ABCD")
    raw = [
        ["ABC", "ADC", "ABC"], ["BCD", "ADR"], ["ABC", "CBD"], ["ABR", "CDR"]
    ]
    grade = [[(1, 7, 6), (9, 4, 5), (4, 6, 1)], [(5, 3, 1), (9, 3, 5)],
             [(2, 4, 6), (6, 7, 9)], [(1, 1, 2), (1, 3, 5)]]
    lookup = {i: [dict(task2_pred=dict(zip(keys, val)), annotator_id="synthetic")
                  for keys, val in zip(raw[i], grade[i])] for i in reversed(range(4))}
    avg = np.array([[np.mean([d["task2_pred"][k] for d in lookup[i] if k in d["task2_pred"]])
                     for k in systems] for i in range(4)])
    table = SimpleNamespace(ids=np.arange(4), systems=systems, groups=np.array(list("aabc")), y=avg/100)
    triples = align(table, lookup)
    assert triples.counts.tolist() == [3, 1, 2] and triples.support["repeated_menus"] == 1
    scores = np.tile(np.array([[4, 1, 2, 1, 0], [3, 4, 2, 3, 0],
                               [2, 4, 3, 4, 0], [1, 1, 3, 4, 0]]), (3, 1, 1))
    got = outcomes(scores, avg[:3], triples)
    groups = table.groups[triples.keep]
    w = group_weights(groups)
    np.testing.assert_allclose(w, [0.25, 0.25, 0.5])
    moments = np.zeros((3, scores.shape[-1]))
    for i in range(3):
        for j in range(scores.shape[-1]):
            for case in range(3):
                menus = [k for k in raw[i] if "R" not in k] if case < 2 else list(combinations(systems, 3))
                out = []
                for r, menu in enumerate(menus):
                    idx = [systems.index(k) for k in menu]
                    metric = scores[i, idx, j]
                    human = np.array(grade[i][r]) if case == 0 else avg[i, idx]
                    out.append(human[metric == max(metric)].mean())
                    if case == 0:
                        for a, b in permutations(range(3), 2):
                            x = metric[a] - metric[b]
                            y = human[a] - human[b]
                            moments[:, j] += w[i] / len(menus) * np.array([x*y, x*x, y*y])
                np.testing.assert_allclose(got[i, case, j], np.mean(out))
    den = np.sqrt(moments[1] * moments[2])
    direct = np.divide(moments[0], den, out=np.zeros_like(den), where=den > 0)
    np.testing.assert_allclose(difference_correlation(scores, w, triples), direct, atol=1e-14)
    data = SimpleNamespace(groups=groups)
    base = Resampling({"sample": data}, draws=7, seed=19)
    estimate = base.view(data, w).reduce(got.reshape(3, -1))
    by_group = np.stack((got[:2].mean(0), got[2])).reshape(2, -1)
    np.testing.assert_allclose(estimate.draw, base.exp @ by_group / base.exp.sum(1)[:, None])
    np.testing.assert_allclose(estimate.value, by_group.mean(0))
    assert "observed-averaged" in describe(estimate)["changes"]


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("The proof requires Python assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    if parser.parse_args().self_test:
        synthetic()
        print("Synthetic screen checks passed")
    else:
        run()
