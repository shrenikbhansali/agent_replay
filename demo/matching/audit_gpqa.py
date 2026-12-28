"""Integer audit from two public sources. No search, optimizer, or saved scores.

The optional certificate contains only proposed opponent identifiers and switch
owners. All legality, all score changes and all probabilities are recomputed.
"""

import argparse
from collections import Counter
from fractions import Fraction
from itertools import permutations
import json
from math import factorial, prod
import os
from pathlib import Path

import numpy as np

import ppe


class Invalid(ValueError):
    """A supplied witness violates a specific constraint."""


def require(condition, message):
    if not condition:
        raise Invalid(message)


def endpoints(labels, pairs):
    """Keep the passing occurrence in each of the five original positions."""
    good, bad, side = [], [], []
    for a, b in pairs.tolist():
        require(labels[a] != labels[b], "invalid source comparison")
        good.append(a if labels[a] else b)
        bad.append(b if labels[a] else a)
        side.append(bool(labels[a]))
    return tuple(good), tuple(bad), tuple(side)


def profile(a, b):
    return sorted(Counter(zip(a, b, strict=True)).values())


def alternatives(good, bad, side):
    """Visit all 5! permutations including duplicates before removing labelings."""
    result = set()
    old = profile(good, bad)
    for order in permutations(range(5)):
        if any(side[i] != side[j] for i, j in enumerate(order)):
            continue
        candidate = tuple(bad[j] for j in order)
        if profile(good, candidate) == old:
            result.add(candidate)
    require(bad in result, "missing released assignment")
    return sorted(result)


def check_vector(row, vector):
    good, bad, side, table = row
    vector = tuple(vector)
    require(Counter(vector) == Counter(bad), "occurrences")
    require(
        Counter(zip(vector, side, strict=True)) == Counter(zip(bad, side, strict=True)),
        "side",
    )
    require(profile(good, vector) == profile(good, bad), "multiplicity")
    require(vector in table, "unlisted option")
    return table[vector]


def prepare(data):
    rows = []
    for labels, pairs, score in zip(
        data["y"], data["original"], data["scores"], strict=True
    ):
        good, bad, side = endpoints(labels, pairs)
        choices = alternatives(good, bad, side)
        diff = score[np.array(good), :13] - score[np.array(choices), :13]
        # Ties favor the second displayed answer in this release.
        points = np.where(np.array(side)[None, :, None], diff > 0, diff >= 0).sum(
            axis=1
        )
        rows.append((good, bad, side, dict(zip(choices, points, strict=True))))
    return rows


def odds(options, a, b):
    """Exact counts of shared tests, compare model a with model b."""
    counts = Counter({0: 1})
    for q in options:
        terms = Counter(int(p[a]) - int(p[b]) for p in q)
        next_counts = Counter()
        for step, weight in terms.items():
            for current, histories in counts.items():
                next_counts[step + current] += weight * histories
        counts = next_counts
    n = prod(map(len, options))
    require(n == sum(counts.values()), "incomplete polynomial")
    return (
        Fraction(sum(v for k, v in counts.items() if k < 0), n),
        Fraction(counts[0], n),
        min(counts),
        max(counts),
    )


def reference(rows, names):
    require(len(rows) == 512 and len(names) == 13, "different panel")
    original = sum(table[bad] for _, bad, _, table in rows)
    ordered = sorted(range(len(names)), key=lambda k: -int(original[k]))
    a, b = ordered[:2]
    require(original[a] > original[b], "released tie at the top")
    options = [list(table.values()) for _, _, _, table in rows]
    odds_by_rival = {}
    lower = upper = any_tie = Fraction(0)
    for j in ordered[1:]:
        lost, tied, lo, hi = odds(options, a, j)
        lower = max(lower, lost)
        upper += lost
        any_tie += tied
        odds_by_rival[names[j]] = dict(
            strict_loss=float(lost),
            tie=float(tied),
            released=int(original[a] - original[j]),
            range=[lo, hi],
        )
    i = names.index("Eurus-RM-7b")
    j = names.index("Athene-RM-70B")
    row_maxima = [max(int(p[i]) - int(p[j]) for p in z) for z in options]
    end = sum(row_maxima)

    # Round outwards for the bounds on the union even if the nearest
    # representable number or the usual printed decimal rounds inwards.
    def outward(q, up):
        return (
            (q.numerator * 10**8 + (q.denominator - 1 if up else 0)) // q.denominator
        ) / 10**8

    report = dict(
        rows=len(rows),
        decisions=5 * len(rows),
        legal=sum(map(len, options)),
        released=original.tolist(),
        leader=names[a],
        runner_up=names[b],
        competitors=odds_by_rival,
        lower=float(lower),
        strict_union_bound=float(upper),
        strict_bracket=[outward(lower, False), outward(upper, True)],
        loss_or_tie_union_bound=float(upper + any_tie),
        endpoint=end,
        maximum_guarantee=end - (len(names) - 2),
        histogram={str(k): v for k, v in sorted(Counter(row_maxima).items())},
    )
    return report, row_maxima


def check(rows, leader, base, switches):
    require(base.shape == (len(rows), 5) and switches.shape == (132, 7), "shape")
    require(base.dtype.kind == "i" and switches.dtype.kind == "i", "type")
    totals = sum(check_vector(row, ids) for row, ids in zip(rows, base, strict=True))
    require(
        set(totals.tolist()) == {int(totals[leader]), int(totals[leader]) - 139},
        "range",
    )
    require(np.sum(totals == totals[leader]) == 1, "leader")
    seen = set()
    counts = Counter()
    for i, owner, *alternative in switches.tolist():
        require(0 <= i < len(rows) and 0 <= owner < 13 and owner != leader, "indices")
        require(i not in seen, "disjointness")
        seen.add(i)
        new = check_vector(rows[i], alternative)
        old = check_vector(rows[i], base[i])
        shift = new - old
        shift[owner] -= 1
        require(len(set(shift)) == 1, "wrong owner or shift")
        counts[owner] += 1
    require(
        counts == Counter({m: 11 for m in range(13) if m != leader}), "switch supply"
    )
    return dict(
        leader=leader, switches=len(seen), low=int(min(totals)), high=int(max(totals))
    )


def rejection(f, expected):
    try:
        f()
    except Invalid as e:
        if str(e) == expected:
            return
        raise
    raise AssertionError("accepted corruption involving " + expected)


def corruptions(rows, base, switches):
    """Damage a valid certificate. Ensure each error is caught for the right reason."""
    swapped = base.copy()
    for i, (good, bad, side, table) in enumerate(rows):
        # Preserve occurrences and pair multiplicities, violate only sides.
        for j, k in permutations(range(5), 2):
            if side[j] == side[k] or base[i, j] == base[i, k]:
                continue
            swapped[i, [j, k]] = base[i, [k, j]]
            if profile(good, swapped[i]) == profile(good, bad):
                break
            swapped[i] = base[i]
        else:
            continue
        break
    else:
        raise RuntimeError("no opposite-side test fixture")
    rejection(lambda: check(rows, 0, swapped, switches), "side")
    repeated = switches.copy()
    repeated[1] = repeated[0]
    rejection(lambda: check(rows, 0, base, repeated), "disjointness")
    wrong = switches.copy()
    wrong[0, 1] = 1 + wrong[0, 1] % 12
    rejection(lambda: check(rows, 0, base, wrong), "wrong owner or shift")
    return ["side", "disjointness", "wrong owner or shift"]


def run(store, certificate=None, trace=False, download=False):
    ppe.cache(store, ("gpqa",), download=download)
    data, meta = ppe.load(store, "gpqa")
    names = meta["models"][:13]
    require(meta["models"][13:] == ["NaiveVerbosityModel"], "model order")
    rows = prepare(data)
    report, maxima = reference(rows, names)
    if trace:
        print("Per-row Eurus minus Athene maxima", json.dumps(maxima))
    require(
        report["legal"] == 9550 and report["endpoint"] == 139,
        "unexpected public inputs",
    )
    if certificate is not None:
        with np.load(certificate, allow_pickle=False) as raw:
            require(set(raw.files) == {"base", "switches"}, "witness fields")
            bases = raw["base"]
            changes = raw["switches"]
        require(len(bases) == len(changes) == 13, "incomplete witnesses")
        report["witnesses"] = [check(rows, t, bases[t], changes[t]) for t in range(13)]
        report["negative_tests"] = corruptions(rows, bases[0], changes[0])
        report["orders"] = len(bases) * factorial(12)
        report["guarantee"] = 139 - 11
        require(report["guarantee"] == report["maximum_guarantee"], "sharpness")
    return report


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use Python without -O so that source checks are enabled.")
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("store", type=Path)
    p.add_argument("--certificate", type=Path)
    p.add_argument("--trace", action="store_true")
    p.add_argument("--download", action="store_true")
    p.add_argument("--summary", type=Path)
    a = p.parse_args()
    result = run(a.store, a.certificate, a.trace, a.download)
    print(json.dumps(result, indent=2, sort_keys=True))
    if a.summary:
        with a.summary.open("x") as f:
            json.dump(result, f, indent=2, sort_keys=True)
            f.write("\n")
