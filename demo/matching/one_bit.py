"""One question about an earlier test, then one proposed change per row.

The pair choice and the occurrence to query are independent of every score.
One old win bit determines whether to make the proposed change. Complementary
assignments assign the change to exactly one of the two tests.
"""

import numpy as np
import ppe


def draw(x):
    gen = np.random.Generator(
        np.random.PCG64(np.random.SeedSequence([181213, ppe.TASKS.index(x.task)]))
    )
    proposals = x.original.copy()
    query = np.full(x.n, -1, dtype=np.int64)
    sizes = np.zeros(x.n, dtype=np.int64)
    options = []
    for i, (st, n) in enumerate(zip(x.starts, x.sizes, strict=True)):
        counts = x.edits[st : st + n, 1]
        assert counts[x.original[i]] == 0 and np.count_nonzero(counts == 0) == 1
        if n == 1:
            options.append(np.array([0]))
            continue
        smallest = counts[counts > 0].min()
        assert 2 <= smallest <= 5
        rows = np.flatnonzero(counts == smallest)
        options.append(rows)
        move = gen.choice(rows)
        proposals[i] = move
        query[i] = gen.choice(np.flatnonzero(x.changed[st + move]))
        sizes[i] = smallest
    return proposals, query, sizes, options


def use(x, prior_signs):
    a, query, sizes, _ = draw(x)
    eligible = query >= 0
    rows = np.flatnonzero(eligible)
    # Read one of the two display orientations of one released comparison.
    left = x.left[rows, query[rows]]
    signs = prior_signs[rows, query[rows], (~left).astype(int)]
    answers = np.zeros(x.n, np.int8)
    answers[rows] = np.where(left, signs > 0, signs <= 0) * 2 - 1
    assert np.isin(answers, [-1, 0, 1]).all()
    assert np.all((answers == 0) == (~eligible))
    active = sizes > 0
    groups = [np.flatnonzero(sizes == m) for m in sorted(set(sizes[active]))]
    coins = []
    for rep in range(199):
        gen = np.random.default_rng(
            np.random.SeedSequence([181219, ppe.TASKS.index(x.task), rep])
        )
        signed = answers.copy()
        for g in groups:
            signed[g] = gen.permutation(answers[g])
        coins.append(signed)
    return dict(alternate=a, query=query, size=sizes, bit=answers, perm=np.stack(coins))


def opposing(x, choice):
    a = choice["alternate"]
    ans = choice["bit"]
    coins = choice["perm"]
    assert ((ans != 0) == (x.original != a)).all()
    assert coins.shape == (199, x.n)
    return dict(
        miss=np.where(ans < 0, a, x.original), win=np.where(ans > 0, a, x.original)
    ), {
        "miss": np.where(coins < 0, a, x.original),
        "win": np.where(coins > 0, a, x.original),
    }


def edits(x, choice, controls):
    points = {}
    for key, v in choice.items():
        ids = x.starts + v
        counts = x.edits[ids].sum(0)
        ref = x.delta[ids].sum(0)
        points[key] = dict(edits=counts.tolist(), reference_shift=ref.tolist())
        assert np.all(x.edits[x.starts + controls[key]].sum(1) == counts)
    return points


def local(x, credits):
    # Score all legal options in occurrence order. Repeated incorrect slots
    # address identical model predictions, verified separately at input time.
    tables = []
    for i, (_, bad, _, choices) in enumerate(x.rows):
        offsets = np.array([[bad.index(v) for v in b] for b in sorted(choices)])
        v = credits[i, np.arange(5), offsets].sum(1)
        assert v.shape == (x.sizes[i], 2, 2)
        tables.append(v)
    return np.concatenate(tables)


def expectation(x, prior, credits):
    """Exact expectation over uniform legal swaps and the one queried bit.

    Also give conditional expectation over bit permutations and the within-
    edit-count covariance on the literal draw, in units of 1/(20n).
    """
    a, query, sizes, options = draw(x)
    choice = use(x, prior)
    joint = local(x, credits)
    success = np.where(x.left, prior[:, :, 0] > 0, prior[:, :, 1] <= 0)
    heads = np.zeros((x.n, 2, 2))
    tails = np.zeros_like(heads)
    for i, (st, available) in enumerate(zip(x.starts, options, strict=True)):
        w = st + available
        base = joint[st + x.original[i]]
        if query[i] < 0:
            heads[i] = tails[i] = base
            continue
        p = (x.changed[w] * success[i]).sum(1) / sizes[i]
        assert np.all((p >= 0) & (p <= 1))
        gains = joint[w] - base
        heads[i] = base + (p[:, None, None] * gains).mean(0)
        tails[i] = base + ((1 - p)[:, None, None] * gains).mean(0)
    signs = choice["bit"]
    delta = joint[x.starts + a] - joint[x.starts + x.original]
    growth = delta[:, :, 1].sum(1) - delta[:, :, 0].sum(1)
    observed = int(growth @ signs)
    null = 0.0
    residual = 0.0
    for k in sorted(set(sizes)):
        j = sizes == k
        s = signs[j]
        v = growth[j]
        null += s.mean() * v.sum()
        residual += float((s - s.mean()) @ (v - v.mean()))
    assert abs(observed - null - residual) < 1e-8
    return dict(
        win=heads.sum(0).tolist(),
        miss=tails.sum(0).tolist(),
        original=joint[x.starts + x.original].sum(0).tolist(),
        alternate=joint[x.starts + a].sum(0).tolist(),
        observed=observed,
        permutation_mean=float(null),
        covariance=residual,
    )
