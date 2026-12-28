"""Check the simultaneous lower certificate against direct extrema on all tied orders."""

import numpy as np
from itertools import product
from fractions import Fraction as F

import order_envelopes as m
import order_check as oc
from recheck_power import selftest
from two_rechecks import selftest as binomial


def example(seed):
    rng = np.random.default_rng(seed)
    # Three questions with three options and six permutations each. Two target ties,
    # one rival tie, binary credit. Full table not needed for specific questions.
    out = []
    for i in range(3):
        first = rng.integers(0, 3, (6, 3))
        last = first.copy()
        last[i, 0] = (first[i, 0] + 1) % 3
        last[i + 1, 1] = (first[i + 1, 1] + 1) % 3
        last[i + 2, 0] = (first[i + 2, 0] + 1) % 3
        score = first == 0
        extra = last == 0
        options = [
            tuple(dict.fromkeys(pair))
            for pair in zip(first[:, 0], last[:, 0], strict=True)
        ]
        out.append(
            dict(
                valid=0,
                degree=1 + (first != last),
                options=options,
                can=score | extra,
                must=score & extra,
                keys=dict(
                    first=first[:, 0],
                    last=last[:, 0],
                    index=np.minimum(first, last)[:, 0],
                ),
                score=dict(first=score, last=extra, index=np.minimum(first, last) == 0),
            )
        )
    return out


def probabilities(rows, both):
    # Enumerate all 6^3 files, independent and with coordinated orders.
    win = [0, 0, 0]
    totals = [0, 0, 0]
    fractions = [0, 0, 0]
    for a, weights in enumerate(([[1] * 6] * 3, *zip(*both, strict=True))):
        for f in product(range(6), repeat=3):
            n = np.prod([int(w[k]) for w, k in zip(weights, f, strict=True)]).item()
            scores = sum(x[j].astype("i8") for x, j in zip(rows, f, strict=True))
            if scores[0] > max(scores[1:]):
                win[a] += n
            totals[a] += n
        fractions[a] = F(win[a], totals[a])
    return fractions[0], (2 * fractions[1] + fractions[2]) / 3


def test_ties():
    for seed in [3, 48, 71]:
        data = example(seed)
        report = m.report(data, 0)
        rec = report["certificates"]
        sampler = [m.weight(x["keys"]["first"]) for x in data]
        for choice in product(*[product(*z["options"]) for z in data]):
            rows = []
            new = []
            for z, c in zip(data, choice, strict=True):
                val = z["can"].copy()
                c = np.asarray(c)
                val[:, 0] = c == 0
                rows.append(val)
                new.append(m.weight(c))
            _, direct = probabilities(rows, new)
            # Other models receive their best grade on every order. This
            # can only decrease the designated model's chance of victory.
            assert direct >= F(rec["recomputed_floor"][0], 10**15)
            a, frozen = probabilities(rows, sampler)
            assert a <= F(rec["independent_cap"][0], 10**15)
            assert frozen >= F(rec["frozen_floor"][0], 10**15)
        h = oc.compress(
            ["A", "B", "C"],
            0,
            [(z["keys"]["first"], z["score"]["first"]) for z in data],
        )
        p = oc.audit(h)
        baseline = report["policies"]["first"]
        for k, r in (("recomputed", "coin"), ("independent", "independent")):
            assert F(p[r][0][0]) <= F(baseline[k][0][0] + 1, 10**15)
            assert F(p[r][0][1]) >= F(baseline[k][0][1] - 1, 10**15)
    print("All enumerated tie resolutions are inside the certificates.")


if __name__ == "__main__":
    test_ties()
    selftest()
    binomial()
