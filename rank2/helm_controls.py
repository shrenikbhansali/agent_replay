"""Grade-free HELM controls from prereg/rank2_helm_scoring.md.

Rows are questions. Columns in the inputs and returned flags are original
generator indices. A winner array's column k is instead the choice at width
k+1, always expressed as an original generator index. No data or model access.
"""
from __future__ import annotations

import re
import string
from typing import NamedTuple
import unicodedata

import numpy as np


_DELETE = str.maketrans("", "", string.punctuation)
_ARTICLES = re.compile(r"\b(?:a|an|the)\b")


def _normalize(text):
    """SQuAD-style normalization starting with NFKC and lowercase."""
    s = unicodedata.normalize("NFKC", text).lower().translate(_DELETE)
    return " ".join(_ARTICLES.sub(" ", s).split())


def _lengths(answers):
    if not len(answers) or isinstance(answers[0], str) or not len(answers[0]):
        raise ValueError("answers must be a nonempty n by t matrix of strings")
    n, t = len(answers), len(answers[0])
    length = np.empty((n, t), dtype=np.intp)
    for i, row in enumerate(answers):
        if isinstance(row, str) or len(row) != t or not all(isinstance(a, str) for a in row):
            raise ValueError("invalid or ragged answer row")
        length[i] = [len(a.strip()) for a in row]
    return length


def _priority(order, t):
    order = np.asarray(order)
    if (order.shape != (t,) or order.dtype.kind not in "iu" or
            not np.array_equal(np.sort(order), np.arange(t))):
        raise ValueError("order must permute the original indices from 0 through t-1")
    return order.astype(np.intp, copy=False)


def _text(answers, passages):
    """Padding both normalized strings makes substring matching token-exact."""
    vote = [[_normalize(a) for a in row] for row in answers]
    if passages is None:
        return vote, None
    if (isinstance(passages, str) or len(passages) != len(vote) or
            not all(isinstance(p, str) for p in passages)):
        raise ValueError("provide one passage string per answer row")
    support = np.empty((len(vote), len(vote[0])), dtype=bool)
    for i, row in enumerate(vote):
        padded = " " + _normalize(passages[i]) + " "
        support[i] = [bool(a) and (" " + a + " " in padded) for a in row]
    return vote, support


class Flags(NamedTuple):
    """Two n by t boolean arrays in original generator order."""
    blank: np.ndarray
    support: np.ndarray


def flags(answers, passages) -> Flags:
    """Return (blank, support) with named fields .blank and .support.

    Blank means empty after stripping raw whitespace. A supported answer
    must normalize to a nonempty contiguous token sequence in its passage.
    An article or punctuation alone can therefore be nonblank and unsupported.
    """
    length = _lengths(answers)
    _, support = _text(answers, passages)
    if support is None:
        raise ValueError("flags requires one passage string per row")
    return Flags(length == 0, support)


def controls(answers, order, passages=None) -> dict[str, np.ndarray]:
    """Choose a generator at every historical prefix for every fixed rule.

    answers is a nonempty n by t matrix of raw strings (normally t=31).
    order is a shared length-t permutation, highest historical priority first.
    passages optionally gives one raw passage per row, aligned with answers.

    Return integer arrays [n,t] for nonempty, shortest, longest and plurality.
    With passages, also return containment and supported_plurality. Each entry
    [i,k] belongs to order[:k+1]. Lengths count raw stripped characters.
    Plurality counts nonempty normalized answers, once per generator. Ties
    prefer the earliest historical supporter. Supported plurality falls back
    to full prefix plurality when nothing matches. Other missing choices
    fall back to order[0].
    """
    length = _lengths(answers)
    n, t = length.shape
    order = _priority(order, t)
    vote, support = _text(answers, passages)
    keys = ["nonempty", "shortest", "longest", "plurality"]
    if support is not None:
        keys += ["containment", "supported_plurality"]
    out = {k: np.empty((n,t), dtype=np.intp) for k in keys}
    h = order[0]
    for i, row in enumerate(vote):
        nonempty = shortest = longest = present = h
        counts, first = {}, {}
        # Each class can only gain a vote. Updating only the arriving class
        # suffices for both maxima. The second coordinate preserves tie order.
        best = supported = (0, 0)
        for k, j in enumerate(order):
            size = length[i,j]
            if size:
                if not length[i,nonempty]:
                    nonempty = j
                if not length[i,shortest] or size < length[i,shortest]:
                    shortest = j
                if size > length[i,longest]:
                    longest = j
            a = row[j]
            if a:
                counts[a] = counts.get(a, 0) + 1
                rank = (counts[a], -first.setdefault(a, k))
                best = max(best, rank)
                if support is not None and support[i,j]:
                    if not supported[0]:
                        present = j
                    supported = max(supported, rank)
            out["nonempty"][i,k] = nonempty
            out["shortest"][i,k] = shortest
            out["longest"][i,k] = longest
            out["plurality"][i,k] = order[-best[1]]
            if support is not None:
                out["containment"][i,k] = present
                winner = supported if supported[0] else best
                out["supported_plurality"][i,k] = order[-winner[1]]
    return out


def preclude(answers, order, score) -> np.ndarray:
    """Return original winner indices [n,t] after prefix-local blank removal.

    Input score is a finite real n by t array in original generator order,
    larger is better. At width k+1 select the highest score among nonblank
    raw answers in order[:k+1]. If that prefix contains only blanks, retain
    all candidates and select by score. Equal scores prefer historical order.
    A constant score gives the nonempty policy. No score conversion or
    normalization is applied.
    """
    valid = _lengths(answers) > 0
    n, t = valid.shape
    order = _priority(order, t)
    score = np.asarray(score)
    if score.shape != (n,t) or score.dtype.kind not in "iuf" or not np.isfinite(score).all():
        raise ValueError("score must be a finite real array aligned with answers")
    out = np.empty((n,t), dtype=np.intp)
    rows = np.arange(n)
    best = np.full(n, order[0], dtype=np.intp)
    out[:,0] = best
    for k, j in enumerate(order[1:], 1):
        old, new = valid[rows,best], valid[:,j]
        better = score[:,j] > score[rows,best]
        take = (new & ~old) | ((new == old) & better)
        best[take] = j
        out[:,k] = best
    return out
