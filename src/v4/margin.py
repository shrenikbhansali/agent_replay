"""Coordinate identities and one-number forecasts for a binary index reader.

Axes within one fitted history: incumbent/substitute, X first/last, question.
Positive refers to training toward slot one in the specified service.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit
from scipy.optimize import brentq
from scipy.stats import spearmanr

FLOOR = 1e-7


def fraction(flags):
    return 100.0 * float(np.mean(flags))


def ratio(a, b):
    return float(a / b) if b else None


def odds(p):
    p = np.asarray(p, float)
    assert p.shape[-1] == 2 and np.all(np.isfinite(p)) and np.all((p >= 0) & (p <= 1))
    np.testing.assert_allclose(p.sum(-1), 1.0, atol=2e-6, rtol=0)
    clipped = np.maximum(p, FLOOR)
    return np.log(clipped[..., 0]) - np.log(clipped[..., 1])


def coordinates(logits):
    assert logits.ndim == 3 and logits.shape[:2] == (2, 2)
    return (logits[:, 0] + logits[:, 1]) * 0.5, (logits[:, 0] - logits[:, 1]) * 0.5


def reconstruct(b, c):
    return np.stack((b + c, b - c), axis=1)


@dataclass
class Panel:
    clusters: np.ndarray
    labels: np.ndarray  # x, y, z
    feasible: np.ndarray
    scores: dict  # history to raw log odds
    clipped: dict

    def __post_init__(self):
        n = len(self.clusters)
        assert self.labels.shape == self.feasible.shape == (3, n)
        assert np.isin(self.labels, [0, 1]).all() and np.isin(self.feasible, [0, 1]).all()
        for a, v in self.scores.items():
            assert v.shape == (2, 2, n) and np.isfinite(v).all()
            assert self.clipped[a].shape == v.shape

    def difference(self):
        return self.labels[[0, 2]] - self.labels[1]

    def grade(self, first):
        # Equality selects the first ID as in the archived argmax.
        x = np.where(np.array([True, False])[None, :, None], first, ~first)
        return np.where(x, self.labels[[0, 2]][:, None], self.labels[1])

    def scored(self, logits):
        return self.grade(logits >= 0)


def bank(p, order, raw, picks):
    scores = {a: odds(v) for a, v in raw.items()}
    for name, arr in scores.items():
        np.testing.assert_array_equal(arr >= 0, picks[name] == 0)
    clipped = {a: (data < FLOOR).any(-1) for a, data in raw.items()}
    stack = lambda field: np.stack([field[m] for m in order])
    return Panel(p.cluster, stack(p.ok), stack(p.signal), scores, clipped)


def fit_offsets(negative, positive):
    # Fit to the old pair, never the target lineup.
    a = negative[0].ravel()
    b = positive[0].ravel()

    def reg(x, y):
        matrix = np.stack([x, np.ones_like(x)], axis=-1)
        slope, intercept = np.linalg.lstsq(matrix, y, rcond=None)[0]
        return [float(slope), float(intercept)]

    return dict(
        negative=float(a.mean()),
        positive=float(b.mean()),
        delta=float((b - a).mean()),
        toward_positive=reg(a, b),
        toward_negative=reg(b, a),
    )


def decompose(panel, positive, negative, delta):
    p, n = panel.scores[positive], panel.scores[negative]
    bp, cp = coordinates(p)
    bn, cn = coordinates(n)
    both = panel.difference()
    records = {}
    for j, name in enumerate(("old", "new")):
        a, b = p[j], n[j]
        db = bp[j] - bn[j]
        dc = cp[j] - cn[j]
        total = np.mean((a - b) ** 2)
        parts = np.array([db.mean() ** 2, db.var(), np.mean(dc**2)])
        np.testing.assert_allclose(total, parts.sum(), atol=1e-9)
        pa, pb = a >= 0, b >= 0
        # Each entry is binary for both displays. After reversing the
        # question order, the designated candidate also changes slots.
        same = (pa[0].astype(int) - pa[1]) == (pb[0].astype(int) - pb[1])
        opposite = (pa[0] & pa[1]) & ~(pb[0] | pb[1])
        anti = (pb[0] & pb[1]) & ~(pa[0] | pa[1])
        stable = (pa == pb).all(0) & (pa[0] != pa[1])
        c = (cp[j] + cn[j]) / 2
        half = delta / 2
        p_hat = np.stack((c + half, -c + half)) >= 0
        n_hat = np.stack((c - half, -c - half)) >= 0
        exact = ((pa == p_hat) & (pb == n_hat)).all(0)
        interior = abs(c) < abs(half)
        nonedge = abs(c) != abs(half)
        assert np.all(((p_hat[0] != n_hat[0]) == interior)[nonedge])
        real_change = both[j] * (pa[0].astype(int) - pb[0])
        guess = both[j] * (p_hat[0].astype(int) - n_hat[0])
        assert np.allclose(guess[nonedge], (np.sign(half) * both[j] * interior)[nonedge])
        records[name] = dict(
            total_ms=float(total),
            offset_ms=float(parts[0]),
            varying_bias_ms=float(parts[1]),
            content_ms=float(parts[2]),
            even=ratio(parts[:2].sum(), total),
            constant=ratio(parts[0], total),
            shift=float(db.mean()),
            n=len(db),
            clipped=[fraction(panel.clipped[k][j]) for k in (positive, negative)],
            zero=[fraction(x == 0) for x in (a, b)],
            logit_forward=fraction(a > b),
            logit_reverse=fraction(a < b),
            forward=fraction(pa & ~pb),
            reverse=fraction(pb & ~pa),
            fixed=fraction(pa == pb),
            content_rank=float(spearmanr(cp[j], cn[j]).statistic)
            if np.ptp(cp[j]) and np.ptp(cn[j])
            else None,
            content_same_sign=fraction((cp[j] >= 0) == (cn[j] >= 0)),
            same_source_rate=fraction(same),
            opposed=fraction(opposite),
            opposed_reverse=fraction(anti),
            stable_content=fraction(stable),
            templates=fraction(stable | opposite),
            fit_joint=fraction(exact),
            band=fraction(interior),
            edge=fraction(~nonedge),
            actual_gap=fraction(real_change),
            model_gap=fraction(guess),
            absolute_item_error=fraction(abs(guess - real_change)),
            position_preference=[fraction(pa), fraction(pb)],
            mean_accuracy=[fraction(panel.scored(x)[j]) for x in (p, n)],
        )
    records["contrast"] = {
        k: records["new"][k] - records["old"][k] for k in ("model_gap", "actual_gap")
    }
    return records


def forecast(panel, positive, negative, offset, pooled):
    out = {}
    for to, fr, sign in [(positive, negative, 1), (negative, positive, -1)]:
        name = "toward_positive" if sign == 1 else "toward_negative"
        src, dst = panel.scores[fr], panel.scores[to]
        old = src[1]
        new = dst[1]
        target = new >= 0
        active = (old >= 0) != target
        base = float(((new - old) ** 2).mean())
        slope, intercept = offset[name]
        adj = {
            "same": src,
            "constant": src + sign * offset["delta"],
            "pooled": src + sign * pooled,
            "affine": slope * src + intercept,
            "favored": np.full(src.shape, sign, dtype=float),
        }
        out[name] = {}
        for key, guess in adj.items():
            delta = guess[1] - new
            hit = (guess[1] >= 0) == target
            realized = panel.scored(dst)
            simulated = panel.scored(guess)
            ms = float(np.mean(delta**2))
            out[name][key] = dict(
                agree=fraction(hit),
                changed=fraction(active),
                agree_changed=fraction(hit[active]) if np.any(active) else None,
                agree_static=fraction(hit[~active]) if np.any(~active) else None,
                ms=ms if key != "favored" else None,
                rmse=float(np.sqrt(ms)) if key != "favored" else None,
                explained=1.0 - ms / base if base and key != "favored" else None,
                grade_error=fraction(simulated[1] - realized[1]),
                slotwise_mae=100 * float(abs((simulated[1] - realized[1]).mean(1)).mean()),
            )
        z = out[name]
        z["improvement"] = z["constant"]["agree"] - max(z["same"]["agree"], z["favored"]["agree"])
        z["clear"] = bool(
            z["improvement"] > 0
            and z["constant"]["explained"] is not None
            and z["constant"]["explained"] > 0
        )
    return out


def policies(panel, arm, center, global_mean):
    source = panel.scores[arm]
    _, c = coordinates(source)
    designated = c >= 0
    choose = np.stack((designated, ~designated), axis=1)
    priority = panel.feasible[[0, 2]] >= panel.feasible[1]
    other = panel.feasible[[0, 2]] > panel.feasible[1]
    methods = dict(
        raw=source >= 0,
        center=source >= center,
        pooled=source >= global_mean,
        both=choose,
        designated=np.ones_like(choose),
        partner=np.zeros_like(choose),
    )
    # Setting a fixed candidate is a choice of identity, not a slot.
    methods["designated"][:, 1] = False
    methods["partner"][:, 1] = True
    methods["x_check"] = np.stack((priority, ~priority), 1)
    methods["y_check"] = np.stack((other, ~other), 1)
    out = {}
    for k, first in methods.items():
        success = panel.grade(first)[1]
        conflict = panel.difference()[1] != 0
        out[k] = dict(
            mean=fraction(success),
            worst=100 * float(success.mean(1).min()),
            both=fraction(success.all(0)),
            different=fraction(first[1, 0] == first[1, 1]),
            conflict=fraction(success[:, conflict]) if conflict.any() else None,
        )
    return out


def match(logit, rate):
    assert 0 < rate < 1
    edge = 40 + abs(logit).max()
    return float(brentq(lambda b: expit(logit + b).mean() - rate, -edge, edge))


def response(panel, high, low):
    scores = {}
    for j, label in enumerate(("old", "new")):
        scores[label + "_slot"] = fraction((high[j] >= 0).astype(int) - (low[j] >= 0))
        scores[label + "_probability"] = fraction(expit(high[j]) - expit(low[j]))
        scores[label + "_utility"] = fraction(panel.scored(high)[j, 0] - panel.scored(low)[j, 0])
    scores["utility_change"] = scores["new_utility"] - scores["old_utility"]
    return scores


def forecast_dose(panel, positive, negative, amount):
    r = panel.scores["R"]
    d = fit_offsets(panel.scores[negative], panel.scores[positive])["delta"]
    upper = match(r[0], 0.5 + amount / 200.0)
    lower = match(r[0], 0.5 - amount / 200.0)
    mid = amount * d / 112.0
    extreme = response(panel, panel.scores[positive], panel.scores[negative])
    return dict(
        offsets=[upper, lower, mid],
        marginal=response(panel, r + upper, r + lower),
        scaled=response(panel, r + mid, r - mid),
        linear={k: v * amount / 56 for k, v in extreme.items()},
        zero={k: 0.0 for k in extreme},
    )
