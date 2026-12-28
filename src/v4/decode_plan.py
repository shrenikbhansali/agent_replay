"""Which one step do the two orders of a displayed pair exchange?"""

from collections import defaultdict

RULES = ("free", "proposal", "before", "after", "output")
MATCHED = "matched"


def first(a, b):
    """Zero based. EOS is part of a sequence. Both can stop at the cap."""
    result = next((k for k, (i, j) in enumerate(zip(a, b)) if i != j), None)
    assert result is not None or a == b
    return result


def trim(ids, stop, cap):
    end = ids.index(stop) + 1 if stop in ids else cap
    assert 1 <= end <= cap and len(ids) >= end
    return ids[:end]


def action(pair, j, rule):
    if rule == "free":
        return None
    if rule == "output":
        step = first(*pair)
    elif j is None:
        return None
    else:
        step = j + {"before": -1, "proposal": 0, "after": 1}[rule]
    if step is None or not (0 <= step < min(map(len, pair))):
        return None
    if pair[0][step] == pair[1][step]:
        return None
    return step


class Redirect:
    """Override only the two argmax choices at the designated time in each pair."""

    def __init__(self, start, plan):
        self.start = start
        self.plan = plan
        self.seen = set()

    def __call__(self, input_ids, scores):
        step = input_ids.shape[-1] - self.start
        for i, token in self.plan.get(step, ()):
            scores[i, :] = float("-inf")
            scores[i, token] = 0.0
            assert (step, i) not in self.seen
            self.seen.add((step, i))
        return scores

    def check(self):
        assert self.seen == {(s, i) for s, x in self.plan.items() for i, t in x}


def override(original, positions, rule):
    result = defaultdict(list)
    for i, (y, k) in enumerate(zip(original, positions, strict=True)):
        step = action(y, k, rule)
        if step is not None:
            for v in range(2):
                result[step].append((i * 2 + v, y[1 - v][step]))
    return dict(result)


def verify(original, position, pair, rule, stop, cap):
    for y in (*original, *pair):
        assert 0 < len(y) <= cap and stop not in y[:-1]
        assert y[-1] == stop or len(y) == cap
    step = action(original, position, rule)
    if step is None:
        assert original == pair
    else:
        for v, y in enumerate(pair):
            assert y[:step] == original[v][:step]
            assert y[step] == original[1 - v][step] != original[v][step]
    return step


def features(free, pair, proposals, rule, stop):
    j = first(*proposals)
    step = action(free, j, rule)
    changed = step is not None
    reached = j is not None and all(len(x) > j for x in free)
    coincide = reached and all(x[:j] == proposals[0][:j] for x in free)
    same = changed and free[0][:step] == free[1][:step]
    exact = changed and pair == free[::-1] and all(x[-1] == stop for x in free + pair)
    source = exact and (free == proposals or free == proposals[::-1])
    return dict(
        changed=changed,
        aligned=same,
        reached=reached,
        matched=coincide,
        exchange=exact,
        exchange_source=source,
        swap_on_matched=bool(coincide and exact),
        candidate_is_first=bool(j is not None and j == first(*free)),
        output_diff=free[0] != free[1],
        both_ended=all(y[-1] == stop for y in pair),
    )


def batches(lengths, maxrows, budget):
    """Keep a question's two presentations in the same decoding batch."""
    by_length = sorted(range(len(lengths)), key=lambda i: -lengths[i])
    j = 0
    while j < len(lengths):
        k = max(1, min(maxrows // 2, budget // (2 * lengths[by_length[j]])))
        yield by_length[j : j + k]
        j += k
