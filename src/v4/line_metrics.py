"""Paired, unscaled statistics for a solver swap and a change of stopping rule."""

import numpy as np

POLICIES = ("first", "last", "equal")


def values(x, flags, prior):
    # fits x histories x problems x parser x source x order x grade
    x = np.asarray(x, float)
    prior = np.asarray(prior, float)
    flags = np.asarray(flags, bool)
    n, arms, q, _, _, _, nf = x.shape
    assert (arms, nf) == (3, 4) and x.shape[3:6] == (2, 2, 2)
    assert flags.shape == (q, 2, 11) and np.array_equal(
        flags[:, 0, 8:], flags[:, 1, 8:]
    )
    assert prior.shape == (n, 3, q, 2, 2)
    assert np.all(x[..., :2].sum(-1) <= x[..., 2]) and np.all(x[..., 2] <= x[..., 3])
    assert np.isin(x, [0, 1]).all() and np.isin(prior, [0, 1]).all()
    raw = x[:, :, :, 0, :, :, 0]
    isolated = flags[:, 1, 9] & ~flags[:, 1, 10] & flags[:, 1, 4] & flags[:, 1, 5]
    out = {}
    line = {}
    main = {}
    # All effects below refer to the same reader fit in both interfaces.
    for idx, name in enumerate(POLICIES):
        a, b = x[:, idx, :, :, 1, :, 0].transpose(2, 0, 1, 3)
        change = b - a
        assert change.shape == (n, q, 2)
        recovery = (1 - a) * b
        harm = a * (1 - b)
        assert np.array_equal(change, recovery - harm)
        for order in (0, 1):
            for key, measure in (
                ("raw", a),
                ("line", b),
                ("gain", change),
                ("corrected", recovery),
                ("lost", harm),
            ):
                line[f"{name}_{key}_{order}"] = measure[..., order]
        line[name + "_diff"] = change[..., 1] - change[..., 0]
        line[name + "_raw_gap"] = a[..., 0] - a[..., 1]
        line[name + "_line_gap"] = b[..., 0] - b[..., 1]
        assert np.array_equal(
            line[name + "_diff"], line[name + "_raw_gap"] - line[name + "_line_gap"]
        )
        main[name + "_replay"] = (prior[:, idx] != raw[:, idx]).mean((2, 3))
    out["all"] = line
    out["isolated"] = {k: v[:, isolated] for k, v in line.items()}
    out["remainder"] = {k: v[:, ~isolated] for k, v in line.items()}
    for k, kind in enumerate(("raw", "line")):
        f = flags[:, k]
        old, new = x[:, :, :, k, :, :, 0].transpose(3, 0, 1, 2, 4)
        z = new - old
        r = (z[:, 0, :, 0] - z[:, 0, :, 1] - z[:, 1, :, 0] + z[:, 1, :, 1]) / 2
        for i, name in enumerate(POLICIES):
            for tag, a in (("old", old), ("new", new), ("D", z)):
                for o in (0, 1):
                    main[f"{kind}_{name}_{tag}{o}"] = a[:, i, :, o]
        main[kind + "_R"] = r
        cells = []
        for i in (0, 1):
            for j in (0, 1):
                subset = (f[:, 0] == i) & (f[:, 1] == j)
                cells.append(r * subset)
                main[f"{kind}_R{i}{j}"] = cells[-1]
        assert np.array_equal(sum(cells), r)
    main["diff_R"] = main["line_R"] - main["raw_R"]
    out["replacement"] = main
    for i, key in enumerate(("old", "new")):
        f = flags[:, 1]
        yes = f[:, 6 + i]
        assert (f[yes, i] != f[yes, 2]).all()
        assert (f[yes, 3 + i] & f[yes, 5]).all()
        first = f[yes, i]
        a, b = [x[:, :, :, 1, i, :, col][:, :, yes, :] for col in (0, 1)]
        v, w = [np.where(first[:, None], z, z[..., ::-1]) for z in (a, b)]

        def contrast(z):
            diff = z[..., 0] - z[..., 1]
            return (diff[:, 0] - diff[:, 1]) / 2

        def event(a, b):
            return v[:, a, :, 0] * v[:, b, :, 1] * w[:, a, :, 1] * w[:, b, :, 0]

        out[key] = dict(
            C=contrast(v),
            W=-contrast(w),
            aligned=event(0, 1),
            mirror=event(1, 0),
            independent=v[:, 2].mean(-1),
        )
    assert all(
        v.ndim == 2 and v.shape[0] == n for rows in out.values() for v in rows.values()
    )
    return out
