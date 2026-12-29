"""Brute force checks of the prefix audit with short, independently constructed batches."""

from collections import Counter
from fractions import Fraction
from random import Random
from itertools import product

from credit_flow import compare, examples


def reconstruct(rows):
    # The key here is the entire prefix. The implementation under test
    # interns trie nodes and therefore need not store the full tuple.
    joint = Counter()
    flat = Counter()
    for prompt, reply, weight, edits in rows:
        override = dict(edits)
        for j, w in enumerate(weight):
            t = override.get(j, reply[j])
            joint[tuple(prompt), tuple(reply[:j]), t] += Fraction(w)
            flat[tuple(prompt), j, t] += Fraction(w)
    denom = sum(joint.values())
    assert denom > 0
    return tuple({k: y / denom for k, y in z.items() if y} for z in (joint, flat))


def verify(left, right):
    got = compare(left, right, 0)
    a, u = reconstruct(left)
    b, v = reconstruct(right)
    keys = a.keys() | b.keys()
    states = {k[:2] for k in keys}

    def weight(z, s):
        return sum(z.get((*s, t), 0) for t in range(4))

    def prefix(z, s):
        return z.get((s[0], s[1][:-1], s[1][-1]), 0)

    def delta(item):
        return abs(a.get(item, 0) - b.get(item, 0))

    def verify_number(name, expected):
        assert got[name] == float(expected), (name, expected, got[name])

    for side, z in [("left", a), ("right", b)]:
        # Descendant EOS credit reconstructs every edge in a coherent batch.
        consistent = True
        for q, p, t in keys:
            if t == 0:
                continue
            target = p + (t,)
            mass = sum(
                w
                for (q2, r, last), w in z.items()
                if q2 == q and r[: len(target)] == target and last == 0
            )
            if mass != z.get((q, p, t), 0):
                consistent = False
        assert consistent == (got["flow_violations_" + side] == 0)
        expanded = states | {(q, p + (token,)) for q, p, token in keys if token != 0}
        bad = sum(weight(z, s) != prefix(z, s) for s in expanded if s[1])
        verify_number("flow_violations_" + side, bad)
    verify_number(
        "changed_position_bins",
        sum(u.get(k, 0) != v.get(k, 0) for k in u.keys() | v.keys()),
    )
    verify_number(
        "changed_terminal_edges", sum(delta(k) > 0 and k[2] == 0 for k in keys)
    )
    verify_number("table_distance", sum(map(delta, keys)) / 2)
    verify_number("terminal_distance", sum(delta(k) for k in keys if k[2] == 0) / 2)
    changed = con = 0
    moved = stopped = assigned = Fraction(0)
    for s in states:
        x, y = weight(a, s), weight(b, s)
        moved += abs(x - y) / 2
        if not s[1]:
            stopped += abs(x - y) / 2
        changed += any(delta((*s, t)) for t in range(4))
        if x and y:
            # Compute TV by the maximum difference over all 16 events.
            p = [a.get((*s, t), 0) / x - b.get((*s, t), 0) / y for t in range(4)]
            tv = max(
                sum(t * c for t, c in zip(p, z)) for z in product((0, 1), repeat=4)
            )
            con += tv > 0
            assigned += tv * min(x, y)
    verify_number("exposure", moved)
    verify_number("prompt_mass_distance", stopped)
    verify_number("reassigned", assigned)
    verify_number("changed_conditionals", con)
    verify_number("changed_prefixes", changed)


def test(n=300):
    rng = Random(172910)

    def draw(whole):
        rows = []
        for j in range(1 + rng.randrange(5)):
            q = [rng.randrange(2)]
            t = [rng.randrange(1, 4) for _ in range(rng.randrange(5))] + [0]
            weights = [rng.randint(1, 4) / 4] * len(t)
            changes = []
            if not whole:
                for k in range(len(t)):
                    if rng.randrange(2):
                        weights[k] = rng.randrange(6) / 4
                    if rng.randrange(3) == 0:
                        changes.append([k, rng.randrange(4)])
                if not any(weights):
                    weights[0] = 1
            rows.append([q, t, weights, changes])
        return rows

    examples()
    for i in range(n):
        verify(draw(i % 2 == 0), draw(i % 3 == 0))
    for invalid in [
        [[[1], [1]]],
        [[[1], [2, 0, 0]]],
        [[[1], [2, 0], [1, -1]]],
        [[[1], [2, 0], [1]]],
        [[[1], [2, 0], [1, 1], [[1, 2], [1, 1]]]],
    ]:
        try:
            compare(invalid, invalid, 0)
        except ValueError:
            pass
        else:
            raise AssertionError("Bad record accepted")
    print(
        "Verified whole and token-level examples plus",
        n,
        "randomized paired comparisons.",
    )


if __name__ == "__main__":
    test()
