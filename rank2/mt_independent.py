"""Independent fixed-choice MT replay. Only the validated sample reader is shared.

Run python3 -B -m rank2.mt_independent with RANK_PRIVATE set. The intervals
condition on selection. No assessment results are read from other programs.
"""
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np


BHO = "wmt25/en-bho_IN.esa-human1.seg.score"
SEED, DRAWS = 2026123101, 16384
LOCKS = {
    "decisions": "2ac2f9345bb642717a5ccc1c9d8967b7ddb19f4d1faa8d28f7834e0a8292a086",
    "admission_ids": "24131261d445c6891518bd7194b094532b78658204f3c24d86d4ddba4008ead3",
    "incoming": "f7b35467a35e3c52fff17b2b9a945fa64ad548f80a0c0b7d7f18f08d04fc5a28",
}


def frozen():
    root = Path(__file__).resolve().parents[1] / "prereg"
    records = []
    for (name, digest), plan in zip(LOCKS.items(), ("v1", "admission", "incoming")):
        raw = (root / f"rank2_mt_{name}.json").read_bytes()
        assert sha256(raw).hexdigest() == digest, name
        obj = json.loads(raw)
        assert obj["plan"] == sha256((root / f"rank2_mt_{plan}.md").read_bytes()).hexdigest()
        records.append(obj["panels"])
    primary, omission, incoming = records
    no_shy = omission[BHO]["omit"]["Shy"]["choice"]
    assert all(incoming[BHO]["Shy"]["choice"][k] == v for k, v in no_shy.items())
    return primary, no_shy


def panel_mean(groups, values):
    return np.mean([values[groups == g].mean(axis=0) for g in sorted(set(groups))], axis=0)


def winners(scores, human):
    """Exact equality at the raw maximum, independently for each row and judge."""
    at_top = scores == scores.max(axis=1, keepdims=True)
    probability = at_top / at_top.sum(axis=1, keepdims=True)
    utility = (human[:, :, None] * probability).sum(axis=1)
    return utility, probability


def calibrated(scores, human, groups):
    """All absolute-difference thresholds. Two empirical CDFs give exact counts.

    Stratifying components by size makes the entire comparison integer-valued.
    A pair contributes iff it is a correct strict order above threshold, or
    a human tie at or below threshold. This includes homogeneous segments.
    """
    i, j = np.triu_indices(human.shape[1], 1)
    signs = np.sign(human[:, i] - human[:, j])
    _, ids, sizes = np.unique(groups, return_inverse=True, return_counts=True)
    counts = sizes[ids]
    scale = math.lcm(*map(int, set(sizes)))
    denominator = scale * len(sizes) * len(i)
    dtype = object if denominator >= 2**63 else np.int64
    pairs, thresholds = [], []
    for model in scores.transpose(2, 0, 1):
        gap = model[:, i] - model[:, j]
        delta = np.abs(gap)
        grid = np.unique(np.append(delta.ravel(), 0.0))
        strict = (signs == np.sign(gap)) & (signs != 0)
        points = np.zeros(len(grid), dtype=dtype)
        for size in set(sizes):
            mask = (counts == size)[:, None]
            ties = np.sort(delta[mask & (signs == 0)])
            wins = np.sort(delta[mask & strict])
            correct = (ties.searchsorted(grid, "right") + len(wins)
                       - wins.searchsorted(grid, "right"))
            points += correct.astype(dtype) * (scale // int(size))
        best = int(points.argmax())  # smallest exact maximizer on the sorted grid
        pairs.append(int(points[best]) / denominator)
        thresholds.append(float(grid[best]))
    return np.asarray(pairs), thresholds


def decide(names, values):
    tied = np.flatnonzero(values >= values.max() - 1e-12).tolist()
    return min(tied, key=names.__getitem__), tied


def enumerate_bho(scores, human, shy):
    """Visit every subset once by appending each possible new highest bit.

    Shy is the last bit. The first half of each array covers exactly the
    incumbent portfolio. No rank weights or score ordering are needed.
    """
    n, t, judges = scores.shape
    assert 2 <= t <= 18
    order = [j for j in range(t) if j != shy] + [shy]
    size, half = 1 << t, 1 << (t-1)
    pop = np.zeros(size, dtype=np.int32)
    for j in range(t):
        pop[1 << j:2 << j] = 1 + pop[:1 << j]
    total = np.bincount(pop)[1:]
    old_total = np.bincount(pop[:half])[1:]
    high = np.empty(size)
    summed = np.empty(size)
    ties = np.empty(size, dtype=np.int32)
    high[0], summed[0], ties[0] = -np.inf, 0, 0
    full = np.empty((n, judges, t))
    old = np.empty((n, judges, t-1))
    exposure = np.empty_like(full)
    for r in range(n):
        for j in range(judges):
            for bit, slot in enumerate(order):
                m = 1 << bit
                score, grade = scores[r, slot, j], human[r, slot]
                better, equal = score > high[:m], score == high[:m]
                summed[m:2*m] = np.where(better, grade, summed[:m] + equal * grade)
                ties[m:2*m] = np.where(better, 1, ties[:m] + equal)
                np.maximum(score, high[:m], out=high[m:2*m])
            values = summed[1:] / ties[1:]
            full[r, j] = np.bincount(pop[1:], values)[1:] / total
            old[r, j] = np.bincount(pop[1:half], values[:half-1])[1:] / old_total
            mass = (high[half:] == scores[r, shy, j]) / ties[half:]
            exposure[r, j] = np.bincount(pop[half:], mass)[1:] / total
    return full, old, exposure


def check_selection(s, expected, omit=None, curves=None):
    y = s.humans.sum(axis=0) / len(s.humans)
    keep = [i for i, name in enumerate(s.systems) if name != omit]
    score, y = s.scores[:, keep], y[:, keep]
    utility, prob = winners(score, y)
    pair, thresholds = calibrated(score, y, s.groups)
    rows = {"Full": panel_mean(s.groups, utility), "Pair": pair}
    if curves is not None:
        np.testing.assert_allclose(curves[:, :, -1], utility, rtol=0, atol=1e-10)
        hit = y == y.max(axis=1, keepdims=True)
        rows["RRP"] = panel_mean(s.groups, (prob * hit[:, :, None]).sum(axis=1))
        for k, name in [(2, "Two"), (8, "Eight")]:
            rows[name] = panel_mean(s.groups, curves[:, :, k-1])
    res = {"models": list(s.models), "threshold": thresholds, "choice": {}}
    for rule, values in rows.items():
        chosen, tied = decide(s.models, values)
        lock = expected[rule]
        if omit is None:
            assert set(tied) == set(lock["tied"]), (s.key, rule, "ties")
            lock = lock["choice"]
        assert chosen == lock, (s.key, omit, rule, s.models[chosen], s.models[lock])
        res["choice"][rule] = s.models[chosen]
        res[rule] = values.tolist()
    return res


class Components:
    """Within a panel, reduce each contrast to one mean per source component."""
    def __init__(self, groups, columns):
        self.keys = sorted(set(groups))
        self.columns = list(columns)
        x = np.column_stack(list(columns.values()))
        self.means = np.array([x[groups == g].mean(axis=0) for g in self.keys])
        self.segment = x.mean(axis=0)
        self.boot = None


def resample(panels, draws=DRAWS, seed=SEED, batch=512):
    """Draw for the sorted union, including panels outside the ESA endpoint."""
    union = sorted({g for panel in panels for g in panel.keys})
    index = {g: i for i, g in enumerate(union)}
    ids = [[index[g] for g in panel.keys] for panel in panels]
    rng = np.random.default_rng(seed)
    for panel in panels:
        panel.boot = np.empty((draws, len(panel.columns)))
    for start in range(0, draws, batch):
        stop = min(draws, start + batch)
        weights = rng.exponential(size=(stop-start, len(union)))
        for panel, idx in zip(panels, ids):
            w = weights[:, idx]
            panel.boot[start:stop] = (w @ panel.means) / w.sum(axis=1, keepdims=True)
    return len(union)


def estimate(panels, name="Full-Pair"):
    """Equal-panel mean, paired intervals, component influence and actual deletions."""
    samples, estimates, segments, influence, deletion = [], [], [], {}, {}
    invalid = set()
    for panel in panels:
        j = panel.columns.index(name)
        x = panel.means[:, j]
        avg = x.mean()
        estimates.append(avg)
        segments.append(panel.segment[j])
        samples.append(panel.boot[:, j])
        for key, value in zip(panel.keys, x):
            influence[key] = influence.get(key, 0) + (value-avg) / len(x)
            if len(x) == 1:
                invalid.add(key)
            else:
                deletion[key] = deletion.get(key, 0) + (avg-value) / (len(x)-1)
    point = float(np.mean(estimates))
    deleted = [point + value/len(panels) for key, value in deletion.items() if key not in invalid]
    boot = np.mean(samples, axis=0)
    return {"mean": point, "segment_mean": float(np.mean(segments)),
            "mean_abs_panel": float(np.mean(np.abs(estimates))),
            "percentile95": np.quantile(boot, [.025, .975]).tolist(),
            "percentile98.75": np.quantile(boot, [.00625, .99375]).tolist(),
            "resample_sd": float(boot.std(ddof=1)),
            "influence_l2": math.sqrt(sum(v*v for v in influence.values())) / len(panels),
            "deletion_range": [min(deleted), max(deleted)] if deleted else None,
            "invalid_deletions": len(invalid)}


def bho_columns(s, incumbent, human, utility, prob):
    shy = s.systems.index("Shy")
    keep = np.arange(len(s.systems)) != shy
    before, _ = winners(s.scores[:, keep], human[:, keep])
    full, old, exposure = enumerate_bho(s.scores, human, shy)
    uniform = human.mean(axis=1)
    for a, b in [(full[:, :, -1], utility), (old[:, :, -1], before),
                 (exposure[:, :, -1], prob[:, shy]),
                 (full[:, :, 0], np.repeat(uniform[:, None], len(s.models), axis=1))]:
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-10)
    f, p = [s.models.index(incumbent[x]) for x in ("Full", "Pair")]
    enlarged = utility[:, f] - utility[:, p]
    original = before[:, f] - before[:, p]
    extra = {"Incumbent_Full-Pair_on18": enlarged, "Incumbent_Full-Pair_on17": original,
             "Interaction": enlarged-original, "Uniform": uniform, "Shy_grade": human[:, shy]}
    curves = {"K1_to_K18": panel_mean(s.groups, full).tolist(),
              "K1_to_K17": panel_mean(s.groups, old).tolist(),
              "shy_probability": panel_mean(s.groups, exposure).tolist()}
    for j, name in enumerate(s.models):
        extra[f"{name}/Two-Uniform"] = full[:, j, 1] - uniform
        extra[f"{name}/Full-Uniform"] = utility[:, j] - uniform
        extra[f"{name}/exposure"] = prob[:, shy, j]
        extra[f"{name}/Shy_tied_at_top"] = (prob[:, shy, j] > 0) & (prob[:, shy, j] < 1)
        extra[f"{name}/remove_Shy"] = before[:, j] - utility[:, j]
    return extra, curves


def audit():
    from rank2.mt_data import metadata, samples

    lock, old = frozen()
    meta = metadata()
    selected, selection_groups, totals = {}, set(), {}
    for s in samples("select", meta=meta):
        record = lock[s.key]
        assert s.key not in selected and s.fingerprint() == record["fingerprint"]
        assert list(s.models) == record["models"] and list(s.systems) == record["systems"]
        selection_groups.update(s.groups)
        totals[s.unit] = totals.get(s.unit, 0) + len(s.groups)
        curves = None
        if s.key == BHO:
            y = s.humans.sum(axis=0) / len(s.humans)
            curves, without, _ = enumerate_bho(s.scores, y, s.systems.index("Shy"))
            incumbent = check_selection(s, old, "Shy", without)
        selected[s.key] = check_selection(s, record["choices"], curves=curves)
    assert set(selected) == set(lock) and len(selected) == 28
    assert totals == {"esa": 4810, "mqm": 935}
    assert incumbent["choice"]["Full"] == "GEMBA-v2"
    assert incumbent["choice"]["Pair"] == "MetricX-25-QE"

    data, panels, totals = {}, {}, {}
    for s in samples("assess", meta=meta):
        assert s.key not in data and selection_groups.isdisjoint(s.groups)
        assert list(s.models) == lock[s.key]["models"] and list(s.systems) == lock[s.key]["systems"]
        totals[s.unit] = totals.get(s.unit, 0) + len(s.groups)
        choice = selected[s.key]["choice"]
        f, p = [s.models.index(choice[x]) for x in ("Full", "Pair")]
        human = s.humans.sum(axis=0) / len(s.humans)
        utility, prob = winners(s.scores, human)
        columns = {"Full-Pair": utility[:, f]-utility[:, p],
                   "Full": utility[:, f], "Pair": utility[:, p]}
        if s.key == BHO:
            assert len(s.groups) == 90 and len(set(s.groups)) == 24
            extra, curves = bho_columns(s, incumbent["choice"], human, utility, prob)
            columns.update(extra)
        data[s.key] = Components(s.groups, columns)
        panels[s.key] = {"year": s.year, "unit": s.unit, "rows": len(s.groups),
                         "components": len(data[s.key].keys), "changed": f != p}
    assert set(data) == set(selected) and totals == {"esa": 4993, "mqm": 1002}
    count = resample(list(data.values()))
    for key, unit in data.items():
        panels[key]["effects"] = {name: estimate([unit], name) for name in unit.columns}
    summary = {}
    for grade, expected in [("esa", 23), ("mqm", 5)]:
        for year in (None, "wmt24", "wmt25"):
            keys = [k for k, r in panels.items()
                    if r["unit"] == grade and (not year or year == r["year"])]
            assert year or len(keys) == expected
            estimates = {name: estimate([data[k] for k in keys], name)
                         for name in ("Full-Pair", "Full", "Pair")}
            estimates.update(panels=len(keys), changed=sum(panels[k]["changed"] for k in keys))
            summary[f"{year}-{grade}" if year else grade] = estimates
    return {"locks": LOCKS, "seed": SEED, "draws": DRAWS, "component_union": count,
            "conditioned_on_selection": True, "selection": selected, "without_Shy": incumbent,
            "assessment": panels, "bho_curves": curves, "summary": summary}


def main():
    if not __debug__:
        raise RuntimeError("Input and choice checks require Python assertions")
    root = Path(os.environ["RANK_PRIVATE"])
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    out = root / "independent.json"
    report = audit()
    with tempfile.NamedTemporaryFile(mode="w", dir=root, delete=False) as tmp:
        try:
            json.dump(report, tmp, indent=2, sort_keys=True, allow_nan=False)
            tmp.write("\n")
            tmp.flush()
            os.fsync(tmp.fileno())
            os.replace(tmp.name, out)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
    print("Wrote", out)


if __name__ == "__main__":
    main()
