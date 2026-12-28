"""Recoverable order-even scores, with no model or prompt dependencies."""

import numpy as np


def unpack(measures, lengths):
    """Rows by 2 display orders, always in solver A minus B coordinates."""
    scores = np.zeros((4, 2, len(measures)))
    for i, (views, (length_a, length_b)) in enumerate(
        zip(measures, lengths, strict=True)
    ):
        assert len(views) == 2 and bool(views[0]) == bool(views[1])
        for s, entry in enumerate(views):
            if not entry:
                continue
            a, b, la, lb, common, rest = entry["real"]
            c, d = entry["other"][:2]
            end = entry.get("tail", [0.0])[0]
            total = la + rest - (lb + end)
            average = (common + la + rest) / length_a - (common + lb + end) / length_b
            scores[:, s, i] = a - b, c - d, total, average
    assert np.isfinite(scores).all()
    return scores


def positive(x):
    return (np.sign(x) + 1) * 0.5


def select(x, eligible, lengths):
    """Produce fractional weights of selecting A, including all score ties.

    x has axes history, seed, measure, display order, problem.
    """
    assert x.ndim == 5 and x.shape[2:4] == (4, 2)
    u = x[:, :, 0]
    s = u.mean(2)
    d = (u[:, :, 0] - u[:, :, 1]) / 2
    single = positive(u).mean(2)
    decisive = u[:, :, 0] * u[:, :, 1] < 0
    assert np.array_equal(decisive, np.abs(d) > np.abs(s))
    same = ~decisive & (u != 0).all(2)
    assert np.array_equal(single[same], positive(s)[same])
    assert np.all(single[decisive] == 0.5)
    assert np.all(
        positive(u[:, :, 0])[
            decisive & (u[:, :, 0] * u[:, :, 0] > u[:, :, 1] * u[:, :, 1])
        ]
        == positive(s)[decisive & (u[:, :, 0] * u[:, :, 0] > u[:, :, 1] * u[:, :, 1])]
    )
    lengths = np.asarray(lengths)
    assert lengths.shape == (u.shape[-1], 2) and np.all(lengths > 0)
    short = positive(lengths[:, 1] - lengths[:, 0])
    answers = dict(
        A=np.ones_like(s),
        B=np.zeros_like(s),
        short=np.broadcast_to(short, s.shape),
        separate=single,
        first=positive(u[:, :, 0]),
        second=positive(u[:, :, 1]),
        even=positive(s),
        displaced=positive(x[:, :, 1].mean(2)),
        full=positive(x[:, :, 2].mean(2)),
        normalized=positive(x[:, :, 3].mean(2)),
    )
    aux = dict(
        disagree=decisive,
        tie=(s == 0),
        pick_A=answers["even"],
        strong_A=(s > 0),
        order_A=(d > 0),
        absolute_D=np.abs(d),
        absolute_S=np.abs(s),
        D=d,
        S=s,
        agree0=(answers["even"] == answers["first"]),
        agree1=(answers["even"] == answers["second"]),
        one_tied=(u == 0).any(2),
    )
    assert all(
        (v[:, :, ~eligible] == 0.5).all()
        for k, v in answers.items()
        if k not in ("A", "B", "short")
    )
    return answers, aux


def compute(choices, ok, signal):
    a, b = ok.astype(float)
    only = signal[0] != signal[1]
    plain = {}
    visible = {}
    for k, c in choices.items():
        assert np.isin(c, (0, 0.5, 1, 0.25, 0.75)).all()
        plain[k] = a * c + b * (1 - c)
        weight = np.where(only, signal[0], c)
        visible[k] = a * weight + b * (1 - weight)
    return plain, visible


class Resample:
    """One joint paired bootstrap of problems and fits per task.

    A draw with no members of a required stratum is given both extreme
    endpoints, including partially missing balanced-class estimates.
    """

    def __init__(self, groups, n, draws):
        g, self.indices = np.unique(groups, return_inverse=True)
        assert len(g) > 1 and n >= 1
        gen = np.random.default_rng(156801)
        self.seeds = gen.multinomial(n, np.full(n, 1 / n), size=draws).T / n
        self.groups = gen.multinomial(
            len(g), np.full(len(g), 1 / len(g)), size=draws
        ).T.astype(float)
        self.k = len(g)
        self.n = n

    def summary(self, y, masks, lo=0.0, hi=1.0):
        if any(not keep.any() for keep in masks):
            return None
        assert y.shape == (self.n, len(self.indices))
        assert np.isfinite(y).all() and y.min() >= lo and y.max() <= hi
        low = []
        high = []
        point = []
        for keep in masks:
            index = self.indices[keep]
            z = np.stack(
                [np.bincount(index, weights=v[keep], minlength=self.k) for v in y]
            )
            denom = np.bincount(index, minlength=self.k) @ self.groups
            means = ((z @ self.groups) * self.seeds).sum(0) / np.maximum(denom, 1)
            low.append(np.where(denom > 0, means, lo))
            high.append(np.where(denom > 0, means, hi))
            point.append(y[:, keep].mean(1))
        left = 100 * np.mean(low, axis=0)
        right = 100 * np.mean(high, axis=0)
        per_seed = 100 * np.mean(point, axis=0)
        le, l95 = np.percentile(left, [2.5 / 6, 2.5])
        u95, ri = np.percentile(right, [97.5, 100 - 2.5 / 6])
        return dict(
            point=float(per_seed.mean()),
            per_seed=per_seed.tolist(),
            ci95=[float(l95), float(u95)],
            simultaneous6=[float(le), float(ri)],
            missing=int((left != right).sum()),
            passed=bool(self.n == 3 and min(per_seed) > 0 and le > 0),
        )


def summary(scores, arms, ok, signal, lengths, eligible, groups, draws=10000):
    assert np.isin(ok, (0, 1)).all() and np.isin(signal, (0, 1)).all()
    assert ok.shape == signal.shape == (2, len(groups))
    nh, n = scores.shape[:2]
    assert nh == len(arms)
    answers, aux = select(scores, eligible, lengths)
    plain, visible = compute(answers, ok, signal)
    different = ok[0] != ok[1]
    keep = dict(
        all=np.ones_like(different),
        conflict=different,
        both_public=different & signal.all(0),
        visible_A=different & signal.all(0) & (ok[0] == 1),
        visible_B=different & signal.all(0) & (ok[1] == 1),
        a_only=different & (ok[0] == 1),
        b_only=different & (ok[1] == 1),
    )
    # Absolute scores in percent. Margin estimates are in original logit units.
    out = {}
    for name, mask in keep.items():

        def table(x):
            return {k: float(v[:, :, mask].mean() * 100) for k, v in x.items()}

        out[name] = dict(n=int(mask.sum()))
        if not mask.any():
            continue

        def details(k):
            fx = aux["disagree"][k][:, mask]
            val = plain["even"][k][:, mask]
            return dict(
                measures={key: float(z[k][:, mask].mean()) for key, z in aux.items()},
                score={
                    key: float(100 * w[k][:, mask].mean()) for key, w in plain.items()
                },
                disagreements=int(fx.sum()),
                on_disagreement=float(100 * val[fx].mean()) if fx.any() else None,
            )

        out[name].update(
            scores=table(plain),
            fallback=table(visible),
            oracle=float(100 * ok[:, mask].max(0).mean()),
            by_arm={arm: details(k) for k, arm in enumerate(arms)},
        )
    paired = Resample(groups, n, draws)
    masks = {key: [v] for key, v in keep.items()}
    masks["balanced"] = [keep["a_only"], keep["b_only"]]

    def gap(values, key, comp):
        ref = values[comp] if comp != "chance" else 0.5
        diff = (values["even"] - ref).mean(0)
        return paired.summary(
            diff,
            masks[key],
            -0.5 if comp == "chance" else -1.0,
            0.5 if comp == "chance" else 1.0,
        )

    tests = dict(
        gain=gap(plain, "conflict", "separate"),
        balanced=gap(plain, "balanced", "chance"),
        displaced=gap(plain, "conflict", "displaced"),
        fixed_A=gap(visible, "all", "A"),
        fixed_B=gap(visible, "all", "B"),
    )
    for k in ("full", "normalized", "short"):
        tests["over_" + k] = gap(plain, "conflict", k)
    for k in ("all", "conflict", "both_public", "balanced"):
        tests[k + "_even"] = paired.summary(plain["even"].mean(0), masks[k])
    return dict(
        sets=out,
        tests=tests,
        recovered=all(
            tests[k] and tests[k]["passed"] for k in ("gain", "balanced", "displaced")
        ),
        useful=all(tests[k] and tests[k]["passed"] for k in ("fixed_A", "fixed_B")),
    )
