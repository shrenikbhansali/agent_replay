"""Independent verification of the prospective identity comparisons.

Run with python -B -m rank2.identity_audit only AFTER all three locks.
No dependence on fitted decision, calibration or evaluation functions. The
registered guard is shared. --self-test is fully synthetic and opens no files.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from math import comb
import os
from pathlib import Path
import tempfile

import numpy as np

from rank2.identity_audit_read import ROOT, SIZES, Panel, digest, file_digest, load, panels, require_locks

DRAWS = 16384
SEED = 2026123161
FIT = ("Pair", "Full", "Two", "Eight", "RRP")
ACTIONS = ("History", "Pair", "PairOffset", "Full")
STATS = ("H", "P", "O", "F", "shuffle", "best", "P-shuffle", "H-P", "O-P",
         "H-best", "O-H", "F-P", "H-shuffle")
PRIMARY = ("P-shuffle", "H-P", "O-P")
TESTS = PRIMARY + ("H-best", "O-H")


def equal(a, b, label, tol=1e-10):
    """Never include input values in a failed check."""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or not np.allclose(a, b, rtol=tol, atol=tol):
        raise ValueError(f"Failed {label}")


def choose(values):
    high = max(values)
    return next(i for i, v in enumerate(values) if v >= high - 1e-12)


def weights(groups):
    _, ind, counts = np.unique(groups, return_inverse=True, return_counts=True)
    raw = 1. / counts[ind]
    w = raw / raw.sum()
    equal(np.bincount(ind, weights=w), np.full(len(counts), 1. / len(counts)), "group masses")
    return w


def vote(score):
    # Row maxima, including all exact ties. Also works for (item, slot, judge).
    win = score == np.amax(score, axis=1, keepdims=True)
    return win / win.sum(axis=1, keepdims=True)


def pair_accuracy(x, y, w, locked=None):
    """Sweep all unordered pairs, grouping events by gap before summing.

    At a gap, equal-grade pairs become correct and previously correct strict
    pairs cease to be correct. A wrong strict order contributes zero either way.
    """
    n, t = y.shape
    left, right = np.triu_indices(t, 1)
    gx = x[:, left] - x[:, right]
    truth = np.sign(y[:, left] - y[:, right])
    base = (gx != 0) & (np.sign(gx) == truth)
    jump = (truth == 0).astype(np.int8) - base.astype(np.int8)
    scale = np.longdouble(w) / len(left)
    initial = scale @ base.sum(axis=1)
    diff = np.abs(gx.ravel())
    order = diff.argsort()
    dist = diff[order]
    pos = np.flatnonzero(np.r_[True, dist[1:] != dist[:-1]])
    events = np.add.reduceat((jump * scale[:, None]).ravel()[order], pos)
    cut = dist[pos]
    value = initial + events.cumsum()
    if cut[0] != 0:
        cut = np.r_[0., cut]
        value = np.r_[initial, value]
    optimum = value.max()
    if locked is not None:
        # Check the stored cutoff by direct ternary comparisons, including ties.
        assert locked >= 0 and (locked == 0 or locked in cut)
        decision = np.where(np.abs(gx) <= locked, 0, np.sign(gx))
        actual = scale @ (decision == truth).sum(axis=1)
        equal(actual, optimum, "calibrated threshold", 1e-11)
    return float(optimum)


def historical_scores(x, y, w, thresholds):
    """Verify all five single-judge training rules, including the two smaller menus."""
    n, t, j = x.shape
    assert y.shape == (n, t) and len(thresholds) == j
    scores = {k: np.zeros(j) for k in FIT}
    subsets = {k: np.array([comb(a, k) for a in range(t + 1)]) for k in (2, 8)}
    for m in range(j):
        s = x[:, :, m]
        scores["Pair"][m] = pair_accuracy(s, y, w, thresholds[m])
        v = vote(s)
        scores["Full"][m] = w @ (v * y).sum(1)
        scores["RRP"][m] = w @ (v * (y == y.max(1, keepdims=True))).sum(1)
        lower = (s[:, :, None] > s[:, None, :]).sum(axis=2)
        same = (s[:, :, None] == s[:, None, :]).sum(axis=2)
        for k, name in ((2, "Two"), (8, "Eight")):
            # All subsets whose maximal score lies in this tie class.
            prob = (subsets[k][lower + same] - subsets[k][lower]) / subsets[k][t] / same
            equal(prob.sum(1), np.ones(n), "menu masses")
            scores[name][m] = w @ (prob * y).sum(1)
    return scores


def difference_slope(x, y, w):
    """Estimate the two-way slope using centered system differences only.

    The sum of squared pair differences equals T times the centered sum of
    squares. Divide by T² to test the registered variance threshold.
    """
    t = x.shape[1]
    a, b = np.triu_indices(t, 1)
    u = (x[:, a] - x[:, b]).astype(np.longdouble)
    v = (y[:, a] - y[:, b]).astype(np.longdouble)
    ww = np.longdouble(w)
    ww /= ww.sum()
    u -= ww @ u
    v -= ww @ v
    xx = ww @ np.einsum("ij,ij->i", u, u)
    xy = ww @ np.einsum("ij,ij->i", u, v)
    return 0. if xx / t**2 <= 1e-24 else max(0., float(xy / xx))


def offset(x, y, w, z, locked_beta=None):
    independent = difference_slope(x, y, w)
    # Replay the registered arithmetic association so rounding cannot invent
    # an exact tie that did not occur in the locked actions. Fit check above
    # uses no item demeaning, frozen slopes or fitted code.
    def centered(a):
        b = a - a.mean(axis=1)[:, None]
        return b - w @ b
    rx, ry = centered(x), centered(y)
    var = w @ (rx * rx).mean(1)
    beta = max(0., float(w @ (rx * ry).mean(1) / var)) if var > 1e-24 else 0.
    if locked_beta is not None:
        equal(locked_beta, beta, "frozen offset slope")
    equal(independent, beta, "pair-difference offset slope")
    answer = (w @ y - beta * (w @ x)) + beta * z
    alternate = w @ y + independent * (z - (w @ x))
    equal(answer, alternate, "offset predictions")
    return answer


def rank_digest(score):
    code = np.stack([np.unique(-row, return_inverse=True)[1] + 1 for row in score])
    return digest(code.astype(np.uint8).tobytes())


def array_hash(x):
    return digest(np.asarray(x, dtype="<f8").tobytes(order="C"))


def verify_layout(panel, rec):
    assert rec["judges"] == panel.judges and rec["systems"] == panel.systems
    assert rec["task"] == panel.name.split("/")[0 if panel.name.startswith("w26/") else 1]
    for name, selected in (("history", panel.history), ("future", ~panel.history)):
        r = rec[name]
        items = panel.item[selected].tolist()
        groups = panel.group[selected].tolist()
        assert r["n"] == len(items) and r["groups"] == len(set(groups))
        assert r["items"] == digest(repr(list(zip(items, groups))))
        assert r["scores"] == array_hash(panel.x[selected])
        if name == "history":
            assert r["labels"] == array_hash(panel.y[selected])
        else:
            assert r["labels"] is None


def confirm_forecasts(x, y, groups, h, j, beta, future, future_w, frozen):
    """Reconstruct all forecast contrasts, fitting on training components only."""
    w = weights(groups)
    order = sorted(set(groups), key=lambda g: digest("rank2-forecast-0" + g))
    k = min(5, len(order))
    fold = {g: i % k for i, g in enumerate(order)}
    memberships = np.array([fold[g] for g in groups])
    valid = np.zeros((len(y), 2))
    separate = np.zeros((len(y), 3))
    expected_folds = []
    for a in range(k):
        test = memberships == a
        xx, yy = x[~test], y[~test]
        ww = weights(groups[~test])
        m = choose([pair_accuracy(s, yy, ww) for s in np.moveaxis(xx, 2, 0)])
        best = choose(ww @ yy)
        expected_folds.append(dict(split=a, judge=m, system=best, n=int(test.sum())))
        raw = x[test, :, m]
        adjusted = offset(xx[:, :, m], yy, ww, raw)
        grade = y[test]
        valid[test, 0] = grade[:, best] - (grade * vote(raw)).sum(1)
        valid[test, 1] = (grade * (vote(adjusted) - vote(raw))).sum(1)
        separate[test] = np.column_stack([grade[:, best], (grade * vote(raw)).sum(1),
                                          (grade * vote(adjusted)).sum(1)])
    assert frozen["contrasts"] == ["H-P", "O-P"] and frozen["folds"] == expected_folds
    raw = x[:, :, j]
    history = np.broadcast_to(np.eye(x.shape[1])[h], y.shape)
    past = np.stack([history, vote(raw), vote(offset(raw, y, w, raw, beta))], axis=-1)
    mix = np.tensordot(future_w, future[:, :, :3], axes=(0, 0))
    old = np.einsum("i,isk,is->k", w, past, y)
    mu = w @ y
    # Expected payoff at new shares plus old within-system targeting.
    projected = mu @ mix + np.einsum("i,isk,is->k", w, past, y - mu)
    gaps = lambda vec: vec[[0, 2]] - vec[1]
    expected = {"CV": w @ valid, "Training": gaps(old), "Half": gaps(old) / 2,
                "Zero": np.zeros(2), "Shares": gaps(projected)}
    assert set(frozen["gaps"]) == set(expected)
    for key, values in expected.items():
        equal(values * 100, frozen["gaps"][key], "forecast " + key, 1e-9)
    direction = "History" if expected["CV"][0] > 0 else "Pair"
    assert frozen["deploy"] == ("History" if frozen["gaps"]["CV"][0] > 0 else "Pair")
    # Direct differences vs subtracting separately averaged utilities can
    # disagree in the last bit when a forecast vanishes. Make that explicit.
    if direction != frozen["deploy"]:
        assert abs(expected["CV"][0]) < 1e-13
        by_rule = w @ separate
        assert frozen["deploy"] == ("History" if by_rule[0] > by_rule[1] else "Pair")
        return 1
    return 0


@dataclass
class Summary:
    """Each row holds a linked component's conditional means, in memory only."""
    name: str
    groups: np.ndarray
    judges: int
    table: np.ndarray

    def evaluate(self, fluctuations):
        # Fluctuations are shared at component level, normalization is panel-specific.
        weights = fluctuations / fluctuations.sum(1, keepdims=True)
        estimates = weights @ self.table
        h, p, o, f = estimates[:, :4].T
        best = np.amax(estimates[:, 4:4 + self.judges], axis=1)
        shares, means = np.split(estimates[:, 4 + self.judges:], 2, axis=1)
        shuffle = (shares * means).sum(axis=1)
        return 100 * np.column_stack([h, p, o, f, shuffle, best, p - shuffle, h - p, o - p,
                                      h - best, o - h, f - p, h - shuffle])


def collapse(name, groups, y, raw, actions):
    # The only disposition of the assessment grades: aggregate conditional
    # policy payoffs, raw-judge payoffs, Pair shares, and system means by group.
    policy = (actions * y[:, :, None]).sum(1)
    field = (vote(raw) * y[:, :, None]).sum(1)
    columns = np.column_stack([policy, field, actions[:, :, 1], y])
    names, position, size = np.unique(groups, return_inverse=True, return_counts=True)
    totals = np.zeros((len(names), columns.shape[1]))
    np.add.at(totals, position, columns)
    return Summary(name, names, raw.shape[2], totals / size[:, None])


def replay(panel, record):
    verify_layout(panel, record)
    a, b = panel.history, ~panel.history
    x, y, g = panel.x[a], panel.y[a], panel.group[a]
    z = panel.x[b]
    if panel.name.startswith("w26/"):
        # Match the archive's judge-major storage for floating-point matrix
        # products affecting exact grade ties. Logical axes stay n, t, j.
        x = x.swapaxes(1, 2).copy().swapaxes(1, 2)
    w = weights(g)
    mu = w @ y
    equal(mu, record["means"], "historical grade means")
    scores = historical_scores(x, y, w, record["threshold"])
    selected = {key: choose(s) for key, s in scores.items()}
    assert selected == record["choices"], "historical choices"
    for key, s in scores.items():
        equal(s, record["training"][key], key + " training")
    h = choose(mu)
    assert h == record["system"]
    j = selected["Pair"]
    full = selected["Full"]
    beta = record["slopes"][j]
    adjusted = offset(x[:, :, j], y, w, z[:, :, j], beta)
    baseline = np.broadcast_to(np.eye(len(mu))[h], z.shape[:2])
    actions = np.stack((baseline, vote(z[:, :, j]), vote(adjusted), vote(z[:, :, full])), axis=2)
    assert array_hash(actions) == record["decision"], "H/P/O/F full actions, exact tie shares"
    history = sorted(range(len(mu)), key=lambda index: (index != h, -mu[index], index))
    priority = np.broadcast_to(-np.argsort(history), z.shape[:2])
    for key, field in zip(ACTIONS, (priority, z[:, :, j], adjusted, z[:, :, full])):
        assert rank_digest(field) == record["orders"][key], "frozen dense orders"
    near_zero = confirm_forecasts(x, y, g, h, j, beta, actions, weights(panel.group[b]), record["forecast"])
    return collapse(panel.name, panel.group[b], panel.y[b], z, actions), near_zero


def simulate(summaries, total=DRAWS, seed=SEED, chunk=256):
    # One row of unit weights first. The remaining rows are draws, with no
    # random consumption for the plug-in estimate or group normalization.
    universe = sorted({g for s in summaries for g in s.groups})
    lookup = {g: i for i, g in enumerate(universe)}
    columns = {s.name: [lookup[g] for g in s.groups] for s in summaries}
    out = {s.name: np.empty((total + 1, len(STATS))) for s in summaries}
    for s in summaries:
        out[s.name][0] = s.evaluate(np.ones((1, len(s.groups))))[0]
    rng = np.random.default_rng(seed)
    for start in range(1, total + 1, chunk):
        stop = min(total + 1, start + chunk)
        e = rng.exponential(size=(stop - start, len(universe)))
        for s in summaries:
            out[s.name][start:stop] = s.evaluate(e[:, columns[s.name]])
    return out, len(universe)


def aggregate(matrices):
    def mean(prefix, size):
        group = [v for k, v in matrices.items() if k.startswith(prefix)]
        assert len(group) == size
        return sum(group) / size

    task = {"oeg": mean("mist/oeg/", 10), "xlsum": mean("mist/xlsum/", 14)}
    source = {"w26": mean("w26/", 4), "mist": (task["oeg"] + task["xlsum"]) / 2,
              "rbench": mean("rbench/", 2)}
    assert len(matrices) == 30
    return task, source, sum(source.values()) / 3


def report(matrix):
    assert matrix.shape == (DRAWS + 1, len(STATS)) and np.isfinite(matrix).all()
    point = dict(zip(STATS, matrix[0].tolist()))
    draw = np.sort(matrix[1:], axis=0)
    low = lambda tail: int(tail * (DRAWS + 1)) - 1
    k = low(0.025)
    lower = lambda tail, names: {s: float(draw[low(tail), STATS.index(s)]) for s in names}
    return {
        "point": point,
        "two_sided95": {s: [float(draw[k, i]), float(draw[-1 - k, i])] for i, s in enumerate(STATS)
                        if s not in ("H-best", "best")},
        "lo05": lower(0.05, TESTS), "lo01": lower(0.01, TESTS)
    }


def run():
    require_locks()
    directory = Path(os.environ["RANK_PRIVATE"])
    if not directory.is_dir():
        raise ValueError("Use a private job directory")
    paths = {source: ROOT / f"prereg/rank2_identity_{source}.json" for source in SIZES}
    before = {k: file_digest(p) for k, p in paths.items()}
    frozen = {key: rec for path in paths.values() for key, rec in load(path)["panels"].items()}
    assert len(frozen) == sum(SIZES.values())
    summaries, near_zero = [], 0
    for panel in panels():
        table, sign_flag = replay(panel, frozen.pop(panel.name))
        summaries.append(table)
        near_zero += sign_flag
    assert not frozen
    arrays, n = simulate(summaries)
    tasks, sources, combined = aggregate(arrays)
    overall = report(combined)
    overall["joint_positive"] = all(overall["lo05"][s] > 0 for s in PRIMARY)
    result = {
        "locks": before, "draws": DRAWS, "seed": SEED, "assessment_groups": n,
        "implementation": {k: file_digest(ROOT / "rank2" / k)
                           for k in ("identity_audit.py", "identity_audit_read.py")},
        "near_zero_forecast_sign_discrepancies": near_zero,
        "panels": {k: report(v) for k, v in arrays.items()},
        "mist_tasks": {k: report(v) for k, v in tasks.items()},
        "sources": {k: report(v) for k, v in sources.items()},
        "overall": overall,
    }
    require_locks()
    assert before == {k: file_digest(p) for k, p in paths.items()}
    with tempfile.NamedTemporaryFile(dir=directory, mode="w", delete=False) as handle:
        tmp = Path(handle.name)
        try:
            json.dump(result, handle, allow_nan=False, sort_keys=True, indent=2)
            handle.write("\n")
            handle.flush()
            os.replace(tmp, directory / "identity_audit.json")
        finally:
            tmp.unlink(missing_ok=True)


def synthetic_lock():
    # Monotone fixed systems with a single strictly concordant judge. The
    # slope is zero and all H, P, O, F forecasts have zero gaps.
    groups = np.array(["w26:" + str(i) for i in range(13)])
    items = np.array(["example" + str(i) for i in range(13)])
    select = np.arange(13) < 9
    systems = list("ABCDEFGH")
    judges = ["0", "1"]
    y = np.tile(np.arange(8), (13, 1)) / 7
    x = np.stack((y, -y), axis=2)
    panel = Panel("w26/synthetic", systems, judges, items, groups, select, x, y)
    panel.check()
    lock = dict(task="w26", judges=judges, systems=systems, threshold=[0, 0], system=7,
                means=y[0].tolist(), slopes=[0, 0], choices=dict.fromkeys(FIT, 0))
    for key, take in (("history", select), ("future", ~select)):
        cells = list(zip(items[take].tolist(), groups[take].tolist()))
        lock[key] = dict(items=digest(repr(cells)), n=len(cells), groups=len(cells),
                         scores=array_hash(x[take]), labels=array_hash(y[take]) if key == "history" else None)
    lock["training"] = {k: [1, 0] for k in FIT}
    lock["training"]["Two"] = [5 / 7, 2 / 7]
    lock["forecast"] = dict(deploy="Pair", contrasts=["H-P", "O-P"],
                             folds=[dict(judge=0, system=7, n=1 + (i < 4), split=i) for i in range(5)],
                             gaps=dict.fromkeys(["CV", "Zero", "Half", "Training", "Shares"], [0, 0]))
    lock["orders"] = dict.fromkeys(ACTIONS, digest(bytes(range(8, 0, -1)) * 4))
    probs = np.zeros((4, 8, 4))
    probs[:, 7] = 1
    lock["decision"] = array_hash(probs)
    s, issues = replay(panel, lock)
    assert not issues
    equal(s.evaluate(np.ones((1, 4)))[0, :6], np.full(6, 100.), "full-menu readout")
    for bad in (dict(lock, systems=systems[::-1]), dict(lock, decision="corrupt")):
        try:
            replay(panel, bad)
        except AssertionError:
            continue
        raise AssertionError("Corruption was not detected")


def synthetic():
    """Brute force small menus, independent linear fit and resampling checks."""
    import itertools

    synthetic_lock()
    gen = np.random.default_rng(813)
    groups = np.array(list("aaabbcdeff"))
    y = gen.integers(0, 7, (10, 8)) / 6
    x = gen.integers(-3, 4, (10, 8, 3)).astype(float)
    x[2, :, 1] = 0
    w = weights(groups)
    equal(w, [1 / (6 * list(groups).count(g)) for g in groups], "synthetic component weights")
    ii, jj = np.triu_indices(8, 1)
    direct = []
    for s in x.transpose(2, 0, 1):
        diff = s[:, ii] - s[:, jj]
        grade = np.sign(y[:, ii] - y[:, jj])
        scores = [(w @ (np.where(abs(diff) <= d, 0., np.sign(diff)) == grade).mean(1), d)
                  for d in np.unique(np.r_[0., abs(diff).ravel()])]
        direct.append(max(scores))
        centered_y = y.ravel()
        controls = np.column_stack([np.repeat(np.eye(10), 8, axis=0),
                                    np.tile(np.eye(8)[:, 1:], (10, 1)), s.ravel()])
        scale = np.sqrt(np.repeat(w, 8))
        coef = np.linalg.lstsq(controls * scale[:, None], centered_y * scale, rcond=None)[0]
        equal(difference_slope(s, y, w), max(0., coef[-1]), "WLS check")
        offset(s, y, w, s)
    a, thr = zip(*direct)
    stored = historical_scores(x, y, w, thr)
    equal(stored["Pair"], a, "enumerated thresholds")
    for key, width in (("Two", 2), ("Eight", 8)):
        outcomes = []
        for idx in itertools.combinations(range(8), width):
            top = vote(x[:, idx, :])
            outcomes.append(w @ (top * y[:, idx, None]).sum(1))
        equal(stored[key], np.mean(outcomes, axis=0), "subset enumeration")
    assert rank_digest(np.array([[4., 1., 1., 3.]])) == digest(bytes([1, 3, 3, 2]))
    assert difference_slope(np.ones_like(y), y, w) == 0.
    actions = vote(x[:, :, [0, 1, 2, 0]])
    s = collapse("a", groups, y, x, actions)
    b = collapse("b", groups[::-1], y, x, actions)
    actual, n = simulate([s, b], total=17, seed=1, chunk=4)
    assert n == 6
    visits = np.random.default_rng(1).exponential(size=(17, 6))
    for i, draw in enumerate(np.vstack([np.ones(6), visits])):
        for name, g in (("a", groups), ("b", groups[::-1])):
            v = weights(g) * draw[np.searchsorted(s.groups, g)]
            v /= v.sum()
            expected = np.einsum("ntp,nt,n->p", actions, y, v)
            shuffled = v @ (actions[:, :, 1] @ y.T) @ v
            best = max(v @ (vote(x) * y[:, :, None]).sum(1))
            equal(actual[name][i, :6], 100 * np.r_[expected, shuffled, best], "bootstrap check")
    assert choose([1., 1. + 5e-13]) == 0
    # Endpoints and signed lower-order indices, including the nonlinear exception.
    block = np.arange(DRAWS + 1)[:, None] * np.ones(len(STATS))[None, :]
    out = report(block)
    assert out["lo01"]["O-H"] == 163 and out["lo05"]["H-P"] == 819
    assert "H-best" not in out["two_sided95"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    if not __debug__:
        raise RuntimeError("The audit requires Python assertions")
    if parser.parse_args().self_test:
        synthetic()
        print("Synthetic checks passed")
    else:
        run()
