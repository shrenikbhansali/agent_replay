"""Compare credit at complete autoregressive prefixes without loading any model.

Each side is a nonempty list of rows [prompt, reply, weights, edits].
Prompt and reply are lists of nonnegative integer token IDs. The reply
includes EOS only at its end. Weights are loss multipliers by position.
Defaults are unit weights. Optional edits consist of [index, label] pairs.
They change the supervised class but keep the observed continuation intact.
Repeat the row with split weights for a mixture of labels. Use zero weights
for positions that should not be counted. Rows are never returned.
"""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
import json
from pathlib import Path


@lru_cache(maxsize=512, typed=True)
def credit(w):
    value = Fraction(str(w))
    if value < 0:
        raise ValueError("negative credit")
    return value.numerator if value.denominator == 1 else value


def valid(x):
    return type(x) is int and x >= 0


class Tree:
    def __init__(self):
        self.roots = {}
        self.children = {}

    def root(self, prompt):
        # Keep the complete prompt as a key, including its length.
        return self.roots.setdefault(tuple(prompt), -1 - len(self.roots))

    def advance(self, node, token):
        return self.children.setdefault((node, token), len(self.children))


def build(tree, rows, eos):
    edges = defaultdict(Counter)
    flat = Counter()
    for row in rows:
        if len(row) < 2 or len(row) > 4:
            raise ValueError("bad row length")
        prompt, tokens = row[:2]
        if not all(map(valid, prompt)) or not all(map(valid, tokens)):
            raise ValueError("bad token")
        if not tokens or tokens[-1] != eos or eos in tokens[:-1]:
            raise ValueError("each reply must end with a unique end token")
        weights = row[2] if len(row) > 2 else [1] * len(tokens)
        if len(weights) != len(tokens):
            raise ValueError("missing weights")
        edits = row[3] if len(row) > 3 else []
        changed = dict(edits)
        if len(changed) != len(edits) or not all(
            valid(i) and i < len(tokens) and valid(t) for i, t in edits
        ):
            raise ValueError("invalid or duplicate edit")
        site = origin = tree.root(prompt)
        for j, (u, w) in enumerate(zip(tokens, weights, strict=True)):
            label = changed.get(j, u)
            step = credit(w)
            if step:
                edges[site][label] += step
                flat[origin, j, label] += step
            if u != eos:
                site = tree.advance(site, u)
    return dict(edges), flat


def defect(tree, edges, eos):
    # The incoming credit of each nonterminal node must be its total
    # outgoing credit. A redirected label can target a missing prefix.
    diff = Counter()
    for node, events in edges.items():
        if node >= 0:
            diff[node] += sum(events.values())
        for token, mass in events.items():
            if token != eos:
                diff[tree.advance(node, token)] -= mass
    return sum(x != 0 for x in diff.values())


def compare(left, right, eos, divisors=None):
    if not valid(eos):
        raise ValueError("invalid EOS")
    tree = Tree()
    a, x = build(tree, left, eos)
    b, y = build(tree, right, eos)
    am, bm = sum(x.values()), sum(y.values())
    den1, den2 = (am, bm) if divisors is None else map(credit, divisors)
    if den1 <= 0 or den2 <= 0:
        raise ValueError("need positive batch divisors")
    reassigned = exposure = distance = roots = leaves = 0
    changes = conditional = terminal = 0
    empty = Counter()
    for site in a.keys() | b.keys():
        u = a.get(site, empty)
        v = b.get(site, empty)
        # Compare in common units, then divide once at the end.
        s, t = sum(u.values()), sum(v.values())
        su, sv = s * den2, t * den1
        exposure += abs(su - sv)
        labels = u.keys() | v.keys()
        value = sum(abs(u[k] * den2 - v[k] * den1) for k in labels)
        changes += value > 0
        terminal += u[eos] * den2 != v[eos] * den1
        leaves += abs(u[eos] * den2 - v[eos] * den1)
        if site < 0:
            roots += abs(su - sv)
        distance += value
        if s and t and value:
            difference = sum(abs(u[k] * t - v[k] * s) for k in labels)
            conditional += difference > 0
            if difference:
                reassigned += Fraction(difference * min(su, sv), s * t)
    bad1, bad2 = defect(tree, a, eos), defect(tree, b, eos)
    assert distance <= reassigned + exposure and exposure <= distance
    if not (bad1 or bad2):
        # All quantities still in exact common units.
        assert distance == exposure - roots + leaves
        assert reassigned >= leaves - roots and 2 * exposure >= leaves + roots
    factor = 2 * den1 * den2
    return dict(
        changed_prefixes=changes,
        changed_conditionals=conditional,
        changed_position_bins=sum(
            x[k] * den2 != y[k] * den1 for k in x.keys() | y.keys()
        ),
        changed_terminal_edges=terminal,
        flow_violations_left=bad1,
        flow_violations_right=bad2,
        prompt_mass_distance=float(roots / factor),
        terminal_distance=float(leaves / factor),
        reassigned=float(reassigned / factor),
        exposure=float(exposure / factor),
        table_distance=float(distance / factor),
    )


def aggregate(batches):
    count = 0
    total = Counter()
    for group in batches:
        report = compare(**group)
        count += 1
        total.update(report)
    if not count:
        raise ValueError("no batches")
    for field in (
        "reassigned",
        "exposure",
        "table_distance",
        "prompt_mass_distance",
        "terminal_distance",
    ):
        total[field] /= count
    return dict(batches=count, **total)


def examples():
    # Every toy reply ends in 60 and a stop token. A and B are
    # two display orders, and the correct subtotals can be 10 or 42.
    def demo(pos, swap):
        rows = []
        for display in range(2):
            for who, units in enumerate((10, 42)):
                weight = 2 * int((display == who) != swap)
                if pos == "whole":
                    if weight:
                        rows.append([[display], [units, 60, 0]])
                else:
                    w = [1] * 3
                    w[pos] = weight
                    rows.append([[display], [units, 60, 0], w])
        return rows

    out = {}
    for label, j in [("first", 0), ("next", 1), ("whole", "whole")]:
        out[label] = compare(demo(j, False), demo(j, True), 0)

    def heading(swap):
        return [
            [[i], [h, body, 60, 0]]
            for i in [0, 1]
            for h in [8, 9]
            for j, body in enumerate([10, 42])
            if (i + j + h) % 2 == int(swap)
        ]

    out["heading"] = compare(heading(False), heading(True), 0)
    a, b, c, h = out.values()
    assert a["exposure"] == b["reassigned"] == 0
    assert a["reassigned"] == b["exposure"] == c["reassigned"] == 1 / 3
    assert a["changed_terminal_edges"] == b["changed_terminal_edges"] == 0
    assert a["flow_violations_left"] == 4 and b["flow_violations_left"] == 8
    assert c["flow_violations_left"] == h["flow_violations_left"] == 0
    assert h["changed_position_bins"] == 0 and h["changed_conditionals"] == 4
    # Two sharpness cases. Equal prompt weights can correspond to
    # a stop-versus-continue fork or to two equally long replies.
    short = compare([[[7], [1, 0]]], [[[7], [1, 2, 0]]], 0, divisors=[1, 1])
    assert (
        short["reassigned"] == short["terminal_distance"] == 2 * short["exposure"] == 1
    )
    assert h["reassigned"] == h["terminal_distance"]
    return out


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stream", type=Path, nargs="?")
    args = parser.parse_args()
    if args.stream is None:
        result = examples()
    else:
        with args.stream.open() as f:
            result = aggregate(json.loads(r) for r in f)
    print(json.dumps(result, indent=2, allow_nan=False))
