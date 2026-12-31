"""Standalone numerical replay of the SQuAD reader experiment.

Pure functions only. No I/O, archive readers, fitting code or policy imports.
Input strings and score columns use original enrollment indices throughout.
The result includes group keys and small-group summaries for private checking.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping
from fractions import Fraction
from math import fsum
import re
from string import punctuation

import numpy as np


_READERS = 10
_CONDITIONS = ("q", "e", "b")


def _tokens(answer):
    """v1.1 lowercasing, ASCII punctuation deletion, articles and whitespace."""
    if not isinstance(answer, str):
        raise ValueError("all predictions and references must be strings")
    compact = "".join(c for c in answer.lower() if c not in punctuation)
    return tuple(re.sub(r"\b(a|an|the)\b", " ", compact).split())


def _grade(prediction, references):
    """Input is normalized token tuples. Maximize each measure separately."""
    counts = Counter(prediction)
    best = 0.0
    for gold, freq in references:
        same = sum(min(n, freq[word]) for word, n in counts.items())
        if same:
            p = same / len(prediction)
            r = same / len(gold)
            best = max(best, 2 * p * r / (p + r))
    return int(any(gold == prediction for gold, _ in references)), best


def _grades(answers, refs):
    """Return normalized labels and per-item x reader x (EM, F1) outcomes."""
    classes = []
    y = np.empty((len(answers), _READERS, 2), dtype=np.float64)
    for i, (row, gold) in enumerate(zip(answers, refs)):
        if (isinstance(row, (str, bytes, Mapping)) or len(row) != _READERS
                or isinstance(gold, (str, bytes, Mapping)) or not len(gold)):
            raise ValueError("expected ten predictions and at least one reference per item")
        refs_i = [_tokens(x) for x in gold]
        prepared = [(x, Counter(x)) for x in refs_i]
        labels = tuple(map(_tokens, row))
        classes.append(labels)
        cache = {x: _grade(x, prepared) for x in dict.fromkeys(labels)}
        y[i] = [cache[x] for x in labels]
    return classes, y


def _partition(groups, history, full, n):
    h, f = np.asarray(history), np.asarray(full)
    if h.shape != (n,) or f.shape != (n,) or h.dtype.kind != "b" or f.dtype.kind != "b":
        raise ValueError("expected aligned boolean history and containment masks")
    if isinstance(groups, (str, bytes)) or len(groups) != n:
        raise ValueError("expected one group label per question")
    labels = [x.item() if isinstance(x, np.generic) else x for x in groups]
    if not (all(type(x) is str for x in labels) or all(type(x) is int for x in labels)):
        raise ValueError("group labels must be uniformly strings or integers")
    key = sorted(set(labels))
    held = set(labels[i] for i in range(n) if not h[i])
    fit = set(labels) - held
    if any(h[i] and labels[i] in held for i in range(n)):
        raise ValueError("a linked group crosses the historical split")
    if not fit or not held:
        raise ValueError("need both history and assessment groups")
    rows = defaultdict(list)
    for i, g in enumerate(labels):
        rows[g].append(i)
    train = [rows[g] for g in key if g in fit]
    all_test = {g: rows[g] for g in key if g in held}
    contained = {g: [i for i in ids if f[i]] for g, ids in all_test.items()}
    return train, {"full": {g: ids for g, ids in contained.items() if ids},
                   "all": all_test}


def _checked_scores(scores, n):
    if (not isinstance(scores, Mapping) or len(scores) != 3
            or not all(isinstance(tag, str) and tag for tag in scores)):
        raise ValueError("expected three named judges")
    checked = {}
    for tag in sorted(scores):
        inputs = scores[tag]
        if not isinstance(inputs, Mapping) or set(inputs) != set(_CONDITIONS):
            raise ValueError("each judge needs exactly q, e and b")
        checked[tag] = {}
        for arm in _CONDITIONS:
            s = np.asarray(inputs[arm])
            if (s.shape != (n, _READERS) or s.dtype.kind not in "fiu"
                    or not np.isfinite(s).all()):
                raise ValueError("expected finite n by ten numerical scores")
            checked[tag][arm] = s
    return checked


def _historical(y, train):
    """Take the rational mean of within-group fractions, then break exact ties."""
    mu = [sum(Fraction(int(y[ids, j, 0].sum()), len(ids)) for ids in train) / len(train)
          for j in range(_READERS)]
    order = sorted(range(_READERS), key=lambda j: (-mu[j], j))
    return order, mu


def _winners(labels, ids, menu, scores):
    """Each scalar judge maximizes within a priority-ordered prefix."""
    choices = {"h": [menu[0]] * len(ids), "plurality": []}
    for i in ids:
        counts = Counter(labels[i][j] for j in menu)
        # max returns the first tied reader. The empty tuple is a valid class.
        choices["plurality"].append(max(menu, key=lambda j: counts[labels[i][j]]))
    for tag, inputs in scores.items():
        for arm, matrix in inputs.items():
            choices[f"{arm}:{tag}"] = [max(menu, key=lambda j: matrix[i, j]) for i in ids]
    return choices


def _group(labels, y, ids, menu, scores):
    choices = _winners(labels, ids, menu, scores)
    result = {}
    for metric, col in (("em", 0), ("f1", 1)):
        panel = y[ids, :, col]
        means = {name: fsum(panel[range(len(ids)), chosen]) / len(ids)
                 for name, chosen in choices.items()}
        means["oracle"] = fsum(panel[:, menu].max(axis=1)) / len(ids)
        for arm in _CONDITIONS:
            means[arm] = fsum(means[f"{arm}:{tag}"] for tag in scores) / len(scores)
        result[metric] = means
    return result


def replay(answers, refs, groups, history, full, scores):
    """Recompute the two assessment panels from already authorized inputs.

    answers and refs contain one list of strings per item, with ten readers
    in enrollment order and at least one reference. groups contains homogeneous
    string or integer keys. history and full are aligned boolean vectors.
    All historical items enter the exact EM priority, including non-full rows.
    scores maps each of three judge tags to q/e/b arrays of finite, higher-
    better values in shape (n, 10). Score ties use exact equality.

    out["order"] holds zero-based enrollment indices in historical priority.
    out["history_em"] holds exact fraction strings in enrollment order.
    For subset "full" or "all", p = out["panels"][subset]. Then
    p["group_means"][metric][width][strategy] is a list aligned to p["groups"]
    in sorted key order. Only groups with represented assessment items enter.
    p["sizes"] gives their item counts. p["means"] has the same nested keys
    with scalar equal-group means (None if the subset is empty). Values are
    fractions in [0, 1]. Metric is "em" or "f1", width is "4" or "10".
    Strategies are "h", "plurality", "oracle", "q", "e", "b" and per-judge
    keys such as "q:tag". The oracle optimizes each metric per item. The
    unsuffixed q/e/b entries are equal averages of realized judge payoffs.
    """
    n = len(answers)
    if not n or len(refs) != n:
        raise ValueError("expected nonempty aligned answers and references")
    checked = _checked_scores(scores, n)
    train, split = _partition(groups, history, full, n)
    labels, y = _grades(answers, refs)
    order, mu = _historical(y, train)
    out = dict(order=order, history_em=list(map(str, mu)), panels={})
    strategies = ["h", "plurality", "oracle", *_CONDITIONS]
    strategies.extend(f"{arm}:{tag}" for tag in checked for arm in _CONDITIONS)
    for subset, blocks in split.items():
        vectors = {metric: {} for metric in ("em", "f1")}
        means = {metric: {} for metric in vectors}
        for width in (4, 10):
            summary = [_group(labels, y, ids, order[:width], checked)
                       for ids in blocks.values()]
            for metric in vectors:
                cols = {name: [s[metric][name] for s in summary] for name in strategies}
                vectors[metric][str(width)] = cols
                means[metric][str(width)] = {
                    name: fsum(values) / len(values) if values else None
                    for name, values in cols.items()
                }
        out["panels"][subset] = dict(groups=list(blocks),
                                     sizes=[len(ids) for ids in blocks.values()],
                                     group_means=vectors, means=means)
    return out
