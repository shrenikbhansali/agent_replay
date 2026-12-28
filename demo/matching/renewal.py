"""Refresh a random pairing without changing its marginal distribution.

A row is a fixed, ordered list of items. A configuration gives the opponent
ID at each position. All configurations are feasible by construction. No
external scores enter this class. Use one FeedbackPlan per row and query.
"""

import numpy as np


class FeedbackPlan:
    """Conditional redraw, or a turnover-maximizing permutation for uniform inputs.

    The independent choices of query position, prior weights and policy must be
    fixed before consulting the outcome. The bit must be a function of the
    queried display (independent bit noise is fine). The old vector must be
    sampled from the target law. Reusing an old vector changes correlations,
    including between successive evaluations.
    """

    def __init__(self, options, position, weights=None, maximize=False):
        x = np.asarray(options)
        if x.ndim != 2 or x.dtype.kind not in "iu" or 0 in x.shape:
            raise ValueError(
                "Supply a nonempty integer matrix of opponent identifiers."
            )
        if len(np.unique(x, axis=0)) != len(x):
            raise ValueError("List each legal vector exactly once.")
        if (
            not isinstance(position, (int, np.integer))
            or not 0 <= position < x.shape[1]
        ):
            raise ValueError("Invalid position.")
        self.position = int(position)
        self.options = x.copy()
        self.options.setflags(write=False)
        self._index = {tuple(v): i for i, v in enumerate(x)}
        self._blocks = {}
        self._forced = {}
        if weights is None:
            p = np.ones(len(x))
        else:
            p = np.asarray(weights, dtype=float)
            if p.shape != (len(x),) or not np.isfinite(p).all() or p.min() <= 0:
                raise ValueError(
                    "Assign one strictly positive finite weight to each vector."
                )
            if maximize and not (p == p[0]).all():
                raise ValueError("A permutation requires uniform weights here.")
        p = p / p.max()
        if (p == 0).any():
            raise ValueError("Rescale the weights to avoid numeric underflow.")
        self.weights = p / p.sum()
        self.weights.setflags(write=False)
        for key in np.unique(x[:, position]):
            ix = np.flatnonzero(x[:, position] == key)
            self._blocks[int(key)] = (ix, p[ix] / p[ix].sum())
            if maximize:
                from check_guard import permutation

                data = x[ix]
                cost = (data[:, None] != data[None, :]).sum(-1)
                perm = permutation(cost)
                self._forced.update(zip(ix.tolist(), ix[perm].tolist(), strict=True))

    def possibilities(self, old):
        """Return indices and probabilities conditional on a renewal."""
        row = tuple(old)
        if row not in self._index:
            raise ValueError("Old vector outside the legal set.")
        if self._forced:
            return np.array([self._forced[self._index[row]]]), np.array([1.0])
        ix, p = self._blocks[row[self.position]]
        return ix.copy(), p.copy()

    def sample(self, old, triggered, rng):
        """Keep the old assignment or apply the precommitted proposal once."""
        if not isinstance(triggered, (bool, np.bool_)):
            raise ValueError("Use exactly one Boolean trigger.")
        ix, p = self.possibilities(old)
        if not triggered:
            return self.options[self._index[tuple(old)]].copy()
        return self.options[rng.choice(ix, p=p)].copy()


if __name__ == "__main__":
    from itertools import permutations

    legal = np.array(list(permutations([3, 4, 5])))
    rng = np.random.default_rng(42)
    k = int(rng.integers(3))
    plan = FeedbackPlan(legal, k, maximize=True)
    original = legal[rng.choice(len(legal), p=plan.weights)]
    # Synthetic bit. A historical decision can use only the fixed positive
    # and the opponent shown to it at k. Change this rule before sampling.
    fired = original[k] != 5
    changed = plan.sample(original, fired, rng)
    assert changed[k] == original[k]
    print("query", k, "trigger", fired, "before", original, "after", changed)
