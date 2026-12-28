"""Predeclared problem and seed inference on the two fresh program sets."""

import numpy as np

GROUPS = {
    "First": ("forkF", "forkL"),
    "Opposed": ("oppF", "oppL"),
    "Next": ("nextF", "nextL"),
    "Controls": ("sym", "base"),
    "All": ("allF", "allL"),
}
CUTOFF = dict(first=1, opposed=2, next=3, controls=4, all=5)


def treatments(stage):
    return dict(list(GROUPS.items())[: CUTOFF[stage]])


def summary(x):
    return dict(
        n=int(x.sum()),
        each=x.sum(1).astype(int).tolist(),
        distinct=int(x.any(0).sum()),
        every=int(x.all(0).sum()),
    )


class Stratified:
    def __init__(self, task, n, draws=10000):
        # Stratify each problem draw by benchmark, retaining its exact
        # number of original conflicts. Use the same weights in all arms.
        self.count = len(task)
        assert self.count > 0
        self.n = n
        rng = np.random.default_rng(159301)
        w = np.zeros((draws, len(task)))
        for dataset in np.unique(task):
            ix = np.where(task == dataset)[0]
            m = len(ix)
            w[:, ix] = rng.multinomial(m, np.full(m, 1 / m), size=draws)
        assert np.all(w.sum(axis=1) == len(task))
        self.w = w.T * self.count**-1
        self.fits = rng.multinomial(n, np.full(n, 1 / n), size=draws).T / n

    def measure(self, v):
        assert v.shape == (self.n, self.count)
        fitted = 100 * v.mean(1)
        p = 100 * ((v @ self.w) * self.fits).sum(0)
        q = np.percentile(p, [2.5 / 6, 2.5, 97.5, 100 - 2.5 / 6])
        return dict(
            point=float(fitted.mean()),
            per_seed=fitted.tolist(),
            ci95=q[1:3].tolist(),
            simultaneous6=q[[0, 3]].tolist(),
            passed=bool(self.n == 3 and q[0] > 0 and min(fitted) > 0),
        )


def signs(score, win):
    assert score.ndim == 3 and score.shape[1:] == (3, len(win))
    assert np.isin(score, (0, 1)).all() and np.isin(win, (0, 1)).all()
    choose = np.arange(2)[:, None] == win[None, :]
    solo = score[:, 0]
    front = np.where(choose[None, :, :], score[:, 1:], 0).sum(1)
    back = np.where(~choose[None, :, :], score[:, 1:], 0).sum(1)
    return solo, front, back, front.astype(float) - back


def cases(grades, copies, arms, winner):
    trials = []
    joint = (grades[arms[0]][:, 0] == 1) & (grades[arms[1]][:, 0] == 1)
    nominal = np.arange(2)[:, None] == winner[None, :]
    for orientation in (True, False):
        hit = joint.copy()
        misses = joint.copy()
        all_answer = joint.copy()
        solo = joint.copy()
        for i, arm in enumerate(arms):
            target = nominal if (i == 0) == orientation else ~nominal
            hit &= (grades[arm][:, 1:] == target[None, :, :]).all(1)
            ideal = np.where(target, winner, 1 - winner)
            match = copies[arm][:, 1:] == ideal[None, :, :]
            misses &= (match | target[None, :, :]).all(1)
            all_answer &= match.all(1)
            solo &= copies[arm][:, 0] == winner
        trials.append(
            dict(
                event=hit,
                wrong=hit & misses,
                four=hit & all_answer,
                six=hit & all_answer & solo,
            )
        )
    return joint, trials


def contrast(task, grades, copies, winner, sets, draws=10000):
    assert grades.keys() == copies.keys()
    n = grades["forkF"].shape[0]
    measure = Stratified(np.array(task), n, draws).measure
    effects = {}
    changes = {}
    events = {}
    writers = {}
    tests = {}
    for arm, y in grades.items():
        solo, front, back, d = signs(y, winner)
        assert np.isin(copies[arm], (-1, 0, 1)).all() and y.shape == copies[arm].shape
        if arm == "base" and n > 1:
            assert np.all(y == y[0:1]) and np.all(copies[arm] == copies[arm][0:1])
        writers[arm] = dict(
            solo=measure(solo),
            front=measure(front),
            back=measure(back),
            gap=measure(d),
            mean=measure((front + back) / 2.0),
        )
        changes[arm] = d
    for study, (a, b) in sets.items():
        if study == "Controls":
            continue
        effect = (changes[a] - changes[b]) / 2
        effects[study] = effect
        joint, (good, rev) = cases(grades, copies, (a, b), winner)
        diff = good["event"].astype(float) - rev["event"]
        events[study] = dict(
            joint=summary(joint),
            forward={k: summary(v) for k, v in good.items()},
            reverse={k: summary(v) for k, v in rev.items()},
            net=measure(diff),
        )
    first = effects["First"]
    tests.update(first=measure(first), net=events["First"]["net"])
    if "Opposed" in effects:
        opposed = effects["Opposed"]
        tests.update(opposed=measure(opposed), strength=measure(opposed - first / 2))
    if "Next" in effects:
        nxt = effects["Next"]
        tests.update(contrast=measure(first - nxt), specific=measure(first / 2 - nxt))
    return dict(
        n=len(task),
        count_by_solver=np.bincount(winner, minlength=2).tolist(),
        writers=writers,
        events=events,
        estimates={k: measure(v) for k, v in effects.items()},
        tests=tests,
        primary=all(
            tests.get(k, {}).get("passed", False)
            for k in ("first", "opposed", "contrast")
        ),
        stringent=all(
            tests.get(k, {}).get("passed", False)
            for k in ("first", "strength", "specific", "net")
        ),
    )


def rates(grades, keep):
    if not keep.any():
        return {"n": 0}
    out = {}
    for a, y in grades.items():
        yy = y[:, :, keep].astype(float)
        seq = dict(
            solo=yy[:, 0],
            ab=yy[:, 1],
            ba=yy[:, 2],
            mean=yy[:, 1:].mean(1),
            mismatch=yy[:, 1] != yy[:, 2],
        )
        out[a] = {
            k: dict(
                point=float(100 * arr.mean()), per_seed=(100 * arr.mean(1)).tolist()
            )
            for k, arr in seq.items()
        }
    return dict(n=int(keep.sum()), scores=out)


def results(dataset, ok, valid, scores, copies, stage, full, draws=10000):
    assert ok.shape == (2, len(dataset))
    assert valid.shape == dataset.shape and valid.dtype == bool
    assert np.isin(ok, (0, 1)).all()
    sets = treatments(stage)
    all_sets = sorted(set(dataset))
    assert len(all_sets) == 2
    out = {}
    for name in [*all_sets, "pooled"]:
        sel = np.ones(len(dataset), dtype=bool) if name == "pooled" else dataset == name
        fields = {}
        for key, mask in [("main", sel), ("references", sel & valid)]:
            conflict = (ok.sum(0) == 1) & mask
            cut = lambda data: {k: x[:, :, conflict] for k, x in data.items()}
            analysis = (
                contrast(
                    dataset[conflict],
                    cut(scores),
                    cut(copies),
                    ok[1, conflict].astype(int),
                    sets,
                    draws,
                )
                if conflict.any()
                else None
            )
            fields[key] = dict(n=int(mask.sum()), scores=analysis)
            if full:
                fields[key].update(
                    all=rates(scores, mask),
                    both=rates(scores, mask & (ok.sum(0) == 2)),
                    neither=rates(scores, mask & (ok.sum(0) == 0)),
                )
        out[name] = fields
    return out
