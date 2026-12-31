"""Combinatorial results for strict ordered grade words. No archive reader.

See sparse_theory.md. A one denotes a pass, highest score first.
"""

from dataclasses import dataclass
from itertools import groupby
from operator import index


def _word(word):
    y = tuple(map(int, word)) if isinstance(word, str) else tuple(word)
    if not y or any(g not in (0, 1) for g in y):
        raise ValueError("need a nonempty binary word")
    return tuple(map(int, y))


def unit_moves(word):
    """All nontrivial (sign of file shift, grade change) for one scalar.

    Sign equals shift in wins if every slot has degree one. More generally
    multiply the sign by the changed slot's degree. Requires both grade
    sizes >=2, and unrestricted real changes preserving strictness.
    """
    y = _word(word)
    if min(sum(y), y.count(0)) < 2:
        raise ValueError("both grade sizes must be at least two")
    return {(1-2*y[0], y[1]-y[0]), (2*y[-1]-1, y[-1]-y[0])}


def gain_limit(actions, direction=1):
    """Largest net gain in chosen direction, all edits of equal report size.

    Each row is a set of admissible (signed unit shift, change in grade).
    Remaining unchanged is always allowed. Subsets can encode restrictions.
    """
    if direction not in (1, -1):
        raise ValueError("expected direction +/-1")
    n_gain = n_offset = n_union = 0
    for opts in actions:
        if any(d not in (-1, 1) or g not in (0, d) for d, g in opts):
            raise ValueError("need monotone binary outcomes and signed unit shifts")
        gain = (direction, direction) in opts
        offset = (-direction, 0) in opts
        n_gain += gain
        n_offset += offset
        n_union += int(gain or offset)
    return min(n_gain, n_offset, n_union//2)


def bounds(rows, cap=None):
    """Sharp low and high passing counts with at most cap one-cell changes."""
    words = tuple(map(_word, rows))
    if not words or any(sum(w)*2 != len(w) for w in words):
        raise ValueError("expected balanced words")
    cap = len(words) if cap is None else index(cap)
    if cap < 0:
        raise ValueError("negative budget")
    start = sum(y[0] for y in words)
    actions = [unit_moves(y) for y in words]
    return (start - min(cap//2, gain_limit(actions, -1)),
            start + min(cap//2, gain_limit(actions, +1)))


@dataclass(frozen=True)
class Distance:
    cut: int
    shift: int  # raw shift with L=P*N
    top: int
    scores: int
    kendall: int
    cross: int
    rank_hamming: int


def distances(word):
    """Minimum changes for each circular cut, allowing multiple score edits.

    Scores are distinct unrestricted reals. Identities can be assigned
    freely inside monochromatic runs, subject to preserving the indexed
    file contrasts. Score edits, inversions and changed cross-grade pairs
    admit a common minimizer. Rank Hamming distance is optimized separately.
    """
    y = _word(word)
    p, n, t = sum(y), y.count(0), len(y)
    if not p*n:
        raise ValueError("need both grades")
    runs = [(g, len(list(items))) for g, items in groupby(y)]
    a = runs[0][1]
    b = runs[-1][1] if y[0] == y[-1] else 0
    sizes = [a+b] + [size for _, size in runs[1:len(runs)-int(b>0)]]
    start = i = 0
    for grade, size in runs:
        for before in range(size):
            d = start+before
            j = d-i
            if d < a or d >= t-b:
                moved = d if d < a else t-d
                h = min(moved, t-a-b)
                k = moved*(t-a-b)
            else:
                h = min(d, t-d, t-a-b, t-size)
                k = d*(t-d)-a*b-before*(size-before)
            rank_hamming = t-sum(max(0, l-d)+max(0, l+d-t) for l in sizes)
            yield Distance(d, p*j-n*i, grade, h, k, i*(n-j)+(p-i)*j, rank_hamming)
            i += grade
        start += size
