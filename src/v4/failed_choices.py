"""What can be learned from the writer's choice between answers with equal grades?"""

from dataclasses import dataclass

import numpy as np
from .cross_metrics import clean


def strings(values):
    return np.vectorize(clean, otypes=[object])(np.array(values, dtype=object))


@dataclass
class Trial:
    order: tuple  # incumbent, fixed, alternatives
    cluster: np.ndarray
    proposals: np.ndarray  # source, problem
    success: np.ndarray
    usable: np.ndarray
    outputs: np.ndarray  # seed, history, slot of X, lineup (incumbent then alternatives), problem
    grades: np.ndarray | None

    def __post_init__(self):
        n = len(self.cluster)
        k = len(self.order)
        assert k >= 3 and len(set(self.order)) == k
        assert self.success.shape == self.proposals.shape == self.usable.shape == (k, n)
        assert self.outputs.shape[1:] == (2, 2, k - 1, n)
        for a in [self.success, self.usable]:
            assert np.isin(a, [0, 1]).all()
        # APPS runs the first two cases in a fresh interpreter. A full pass can
        # disagree with that separate observation, so never infer one from the other.
        if self.grades is not None:
            assert self.grades.shape == self.outputs.shape and np.isin(self.grades, [0, 1]).all()
        self.proposals = strings(self.proposals)
        self.outputs = strings(self.outputs)


def outcomes(trial):
    """One 8-output event and four single-writer decisions per seed, change and problem."""
    v = trial
    u = v.outputs
    x, y = v.proposals[:2]
    z = v.proposals[2:]
    nonempty = (x != "") & (y != "") & (z != "")
    d = nonempty & (x != y) & (x != z) & (y != z)
    mask = v.usable.astype(bool)
    screen = mask[0] & mask[1] & mask[2:]
    a, b = v.success[:2]
    c = v.success[2:]
    code = 4 * a + 2 * b + c
    subsets = {"all": d, "screened": d & screen}
    for k in range(8):
        subsets[f"{k:03b}"] = d & (code == k)
    for k in ("001", "110"):
        subsets[k + "_screened"] = subsets[k] & screen
    fav = np.eye(2, dtype=bool)[None, :, :, None, None]
    h = u[:, :, :, 0:1, :]
    j = u[:, :, :, 1:, :]
    copied_x = h == x
    copied_y = h == y
    copied_z = j == z
    kept = j == y

    def exact(pattern):
        before = np.where(pattern, copied_x, copied_y)
        after = np.where(pattern, copied_z, kept)
        return before, after, (before & after).all((1, 2))

    prior, new, forward = exact(fav)
    _, _, reverse = exact(~fav)
    eight = dict(
        forward=forward,
        reverse=reverse,
        net=forward.astype(int) - reverse,
        old=prior.all((1, 2)),
        new=new.all((1, 2)),
        both_changes=(copied_z | kept).all((1, 2)),
    )
    flags = {"old_" + str(i) + str(s): prior[:, i, s] for i in (0, 1) for s in (0, 1)}
    flags.update({"new_" + str(i) + str(s): new[:, i, s] for i in (0, 1) for s in (0, 1)})
    eight.update(flags)
    follows = copied_x | copied_y
    new_old_winner = np.where(copied_x, copied_z, kept)
    cheap = np.where(mask[2:] == mask[1], fav, mask[2:])
    predict = dict(from_old=copied_x, from_rule=fav, from_screen=cheap)
    single = dict(covered=follows, disagree=(copied_x != fav), prior_x=copied_x)
    for k, rule in predict.items():
        single["literal_" + k] = np.where(rule, copied_z, kept)
    assert np.all(single["literal_from_old"] == new_old_winner)
    if v.grades is not None:
        h_grade = v.grades[:, :, :, 0:1, :]
        j_grade = v.grades[:, :, :, 1:, :]
        changed = j_grade != a
        grade_ok = (h_grade == a) & (a == b)
        check = (h_grade == np.where(fav, a, b)) & (j_grade == np.where(fav, c, b))
        mirror = (h_grade == np.where(fav, b, a)) & (j_grade == np.where(fav, b, c))
        eight["grade_forward"] = forward & check.all((1, 2))
        eight["grade_reverse"] = reverse & mirror.all((1, 2))
        single["raw_copy"] = follows
        single["covered"] = follows & grade_ok
        single["changed"] = changed
        for k, rule in predict.items():
            single["grade_" + k] = rule == changed
    return subsets, eight, single


def measure(cluster, seeds, draws=10000):
    rng = np.random.default_rng(142203)
    g, idx = np.unique(cluster, return_inverse=True)
    w = rng.multinomial(len(g), np.ones(len(g)) / len(g), size=draws).astype(float)
    sw = rng.multinomial(seeds, np.ones(seeds) / seeds, size=draws)

    def stats(v, m):
        # Last axis always indexes problems. Sum all repeated measures
        # within item and seed before the database or contest resample.
        v, m = np.broadcast_arrays(v, m)
        assert v.shape[0] == seeds and len(cluster) == v.shape[-1] and v.shape == m.shape

        def rows(a):
            return a.astype(float).reshape(seeds, -1, len(cluster)).sum(1)

        def sample(a):
            groups = np.stack([np.bincount(idx, weights=r) for r in a])
            return ((w @ groups.T) * sw).sum(1)

        num = rows(v * m)
        den = rows(m)
        record = dict(
            n=float(den.sum()),
            numerator=float(num.sum()),
            pp=None,
            ci95=None,
            per_seed=[dict(n=float(n), num=float(v)) for v, n in zip(num.sum(1), den.sum(1))],
        )
        if den.sum():
            counts = sample(den)
            good = counts > 0
            out = 100 * sample(num)[good] / counts[good]
            record.update(
                pp=100 * float(num.sum() / den.sum()),
                draws=len(out),
                ci95=np.percentile(out, [2.5, 97.5]).tolist() if len(out) else None,
            )
        return record

    return stats


def summarize(v, draws=10000):
    masks, both, ind = outcomes(v)
    seeds = len(v.outputs)
    A = len(v.order) - 2
    N = len(v.cluster)
    stats = measure(v.cluster, seeds, draws)
    report = {}
    for name, m in masks.items():
        assert m.shape == (A, N)
        hit = both["forward"] & m
        mirror = both["reverse"] & m
        assert not np.any(hit & mirror)
        eligible = m.any(0)
        any_hit = hit.any((0, 1))
        # An item with k eligible changes receives unit mass, divided k ways.
        weight = m / np.maximum(1, m.sum(0))
        score = lambda z, q: stats(np.broadcast_to(z, (seeds, A, N)), q)
        row = dict(
            n=int(eligible.sum()),
            pairs=int(m.sum()),
            clusters=len(set(v.cluster[eligible])),
            any_seed=int(any_hit.sum()),
            any_clusters=len(set(v.cluster[any_hit])),
            all_seeds=int(hit.any(1).all(0).sum()),
            all_changes_per_seed=(hit.sum(1) == m.sum(0)[None, :])[:, eligible].sum(1).tolist(),
            all_changes_and_seeds=int(((hit.sum(1) == m.sum(0)[None, :]).all(0) & eligible).sum()),
            forward=int(hit.sum()),
            reverse=int(mirror.sum()),
            conditional=score(both["forward"], weight),
            full=stats(hit.mean(1), np.ones((1, N))),
            net=score(both["net"], weight),
            per_change={},
        )
        # Display-specific totals are always on eligible tuples, even for
        # a response that does not depend on which replacement is tested.
        row["counts"] = {k: int((m * z).sum()) for k, z in both.items()}
        for i, key in enumerate(v.order[2:]):
            row["per_change"][key] = dict(
                n=int(m[i].sum()),
                forward=hit[:, i].sum(1).tolist(),
                reverse=mirror[:, i].sum(1).tolist(),
            )
        if name[:3] in ("001", "110"):

            def rate(arr, den):
                x, y = np.broadcast_arrays(arr, den)
                assert x.shape == (seeds, 2, 2, A, N)
                return stats(x, y)

            eligible5 = np.broadcast_to(m, (seeds, 2, 2, A, N))
            covered = eligible5 & ind["covered"]
            off = covered & ind["disagree"]
            pred = {
                "coverage": rate(ind["covered"], eligible5),
                "disagree": rate(ind["disagree"], covered),
            }
            for target in ("literal", "grade"):
                if target + "_from_old" not in ind:
                    continue
                values = {k: ind[f"{target}_from_{k}"].astype(int) for k in ["old", "rule", "screen"]}
                values["increment"] = values["old"] - values["rule"]
                values["over_screen"] = values["old"] - values["screen"]
                pred[target] = {k: rate(z, covered) for k, z in values.items()}
                pred[target + "_off"] = {k: rate(z, off) for k, z in values.items()}
            if "changed" in ind:
                pred["rates"] = {}
                for i in range(2):
                    for s in range(2):
                        for old in (0, 1):
                            q = covered[:, i, s] & (ind["prior_x"][:, i, s] == old)
                            pred["rates"][f"{i}{s}{old}"] = stats(ind["changed"][:, i, s], q)
            row["predictions"] = pred
        report[name] = row
    return report
