"""Deterministic grade-free evidence perturbations for HELM.

Protect all occurrences from the full answer bank, or scramble single raw
words without consulting the candidates. A protected passage can reveal
candidate-specific phrases. Use this intervention only as a diagnostic.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from numbers import Integral
import re
from typing import NamedTuple

from rank2.helm_controls import _normalize, flags


SEED = 2026123197
ATTEMPTS = 64
_WORD = re.compile(r"\S+")


class Shuffle(NamedTuple):
    text: str
    order: tuple[int, ...]   # new position -> original word occurrence, zero-based
    metrics: dict


def _spans(words, passage, normalized):
    """Map all normalized answer matches to raw word intervals, merging overlaps."""
    tokens, owner = [], []
    starts = defaultdict(list)
    for i, w in enumerate(words):
        # One raw word may yield zero, one or several normalized tokens.
        for t in _normalize(w).split():
            starts[t].append(len(tokens))
            tokens.append(t)
            owner.append(i)
    if tokens != _normalize(passage).split():
        return None  # No safe alignment. Keep the entire passage together.
    ranges = []
    for answer in set(normalized):
        seq = answer.split()
        if not seq:
            continue
        for j in starts.get(seq[0], ()):
            stop = j + len(seq)
            if stop <= len(tokens) and tokens[j:stop] == seq:
                ranges.append((owner[j], owner[stop-1]+1))
    merged = []
    for i, j in sorted(ranges):
        if merged and i < merged[-1][1]:
            merged[-1] = (merged[-1][0], max(j, merged[-1][1]))
        else:
            merged.append((i, j))
    return merged


def _units(n, spans):
    """Partition into intact raw word runs and all remaining singleton words."""
    units, pos = [], 0
    for lo, hi in spans:
        units.extend((j, j+1) for j in range(pos, lo))
        units.append((lo, hi))
        pos = hi
    units.extend((j, j+1) for j in range(pos, n))
    return units


def _orders(question, seed, n, units, attempts):
    """The same 128-bit per-word priorities under both interventions."""
    key = json.dumps(["rank2-bag-words-1", int(seed), question], separators=(",", ":")).encode()
    digest = hashlib.sha256(key).digest()
    for trial in range(attempts):
        block = hashlib.shake_256(digest + trial.to_bytes(8, "big")).digest(16*n)
        # Stable input order resolves a priority collision.
        yield sorted(range(len(units)), key=lambda j: block[16*units[j][0]:16*(units[j][0]+1)])


def _support(normalized, passage):
    target = " " + _normalize(passage) + " "
    return tuple(bool(a) and " " + a + " " in target for a in normalized)


def _measure(words, order):
    adjacent = sum(j == i+1 for i, j in zip(order, order[1:]))
    different = sum(words[i] != words[j] for i, j in enumerate(order))
    moved = sum(i != j for i, j in enumerate(order))
    return adjacent, different, moved


def shuffle(question, passage, answers, *, seed=SEED, protect=True, attempts=ATTEMPTS) -> Shuffle:
    """Scramble one passage. Provide the entire row of original candidate answers.

    Match normalized tokens exactly as in helm_controls.flags. In protected mode
    keep the union of all overlapping matching intervals as unmodified substrings
    and reject changes to any containment flag. Keep the original sequence of
    whitespace runs *between* units, plus exact outer whitespace in both modes.

    Among changed feasible texts minimize retained directed word adjacencies,
    maximize changed raw word values, then maximize moved occurrence IDs. Take
    the first tied trial. If none qualifies return the original with identity
    order. Trials use the question and seed only, independently of row order.
    """
    if not isinstance(question, str) or not isinstance(passage, str):
        raise ValueError("expected question and passage strings")
    if (isinstance(answers, str) or not len(answers)
            or not all(isinstance(x, str) for x in answers)):
        raise ValueError("expected the nonempty answer row")
    if (type(protect) is not bool or isinstance(seed, bool) or not isinstance(seed, Integral)
            or isinstance(attempts, bool) or not isinstance(attempts, Integral)
            or not 0 < attempts <= 2**64):
        raise ValueError("expected a boolean mode, integer seed and positive trial count")

    words = _WORD.findall(passage)
    gaps = _WORD.split(passage)
    n = len(words)
    normalized = tuple(_normalize(x) for x in answers)
    before = _support(normalized, passage)
    spans = _spans(words, passage, normalized) if protect else []
    unmapped = spans is None
    units = _units(n, [(0, n)] if unmapped and n else spans or [])
    m = len(units)
    pieces = [words[lo] + "".join(gaps[i]+words[i] for i in range(lo+1, hi))
              for lo, hi in units]
    trailing = [gaps[hi] for _, hi in units]
    trials = rejected = 0
    best, text, order = None, passage, tuple(range(n))
    if m > 1:
        for perm in _orders(question, seed, n, units, int(attempts)):
            trials += 1
            candidate = gaps[0] + "".join(pieces[j]+g for j, g in zip(perm, trailing))
            if protect and _support(normalized, candidate) != before:
                rejected += 1
                continue
            if candidate == passage:
                continue
            ids = tuple(i for j in perm for i in range(*units[j]))
            retained, different, moved = _measure(words, ids)
            rank = (-retained, different, moved)
            if best is None or rank > best:
                best, text, order = rank, candidate, ids

    after = _support(normalized, text)
    # Independent call to the exact HELM support implementation on both texts.
    expected = flags([answers, answers], [passage, text]).support.tolist()
    if (expected != [list(before), list(after)] or (protect and before != after)
            or sorted(order) != list(range(n)) or len(text) != len(passage)
            or _WORD.findall(text) != [words[i] for i in order]
            or Counter(_WORD.split(text)) != Counter(gaps)):
        raise RuntimeError("word permutation or containment integrity check failed")
    retained, different, moved = _measure(words, order)
    metrics = dict(words=n, units=m, largest_block=max((j-i for i, j in units), default=0),
                   changed=text != passage, moved=moved, different=different,
                   adjacent=max(n-1, 0), retained=retained, forced=n-m,
                   trials=trials, rejected=rejected, fallback=best is None, unmapped=unmapped,
                   slots=len(answers), supported_before=sum(before), supported_after=sum(after),
                   lost=sum(a and not b for a, b in zip(before, after)),
                   gained=sum(b and not a for a, b in zip(before, after)))
    return Shuffle(text, order, metrics)


def batch(questions, passages, answers, *, seed=SEED, protect=True, attempts=ATTEMPTS):
    """Return aligned passage strings and a JSON-safe aggregate diagnostic report.

    Fractions use pooled counts. Undefined ratios are None. 'retained' counts
    original ordered neighboring occurrence pairs still neighboring in order,
    including forced within-block pairs. 'different' compares raw word values.
    'moved' compares original occurrence indices. 'largest_block' is a maximum.
    """
    if (any(isinstance(v, str) for v in (questions, passages, answers))
            or not len(answers) or len(questions) != len(answers) or len(passages) != len(answers)
            or any(len(row) != len(answers[0]) for row in answers)):
        raise ValueError("provide aligned questions, passages and rectangular answers")
    texts, stats = [], []
    for q, p, row in zip(questions, passages, answers):
        result = shuffle(q, p, row, seed=seed, protect=protect, attempts=attempts)
        texts.append(result.text)
        stats.append(result.metrics)
    r = {k: sum(v[k] for v in stats) for k in stats[0] if k != "largest_block"}
    def fraction(a, b):
        return a/b if b else None
    r.update(seed=int(seed), protect=protect, attempts=int(attempts), rows=len(stats),
             changed_fraction=r["changed"]/len(stats),
             moved_fraction=fraction(r["moved"], r["words"]),
             different_fraction=fraction(r["different"], r["words"]),
             retained_fraction=fraction(r["retained"], r["adjacent"]),
             free_retained_fraction=fraction(r["retained"]-r["forced"], r["adjacent"]-r["forced"]),
             largest_block=max(v["largest_block"] for v in stats),
             max_block_fraction=max((v["largest_block"]/v["words"] for v in stats if v["words"]),
                                    default=None),
             rows_changed_support=sum(v["lost"] + v["gained"] > 0 for v in stats))
    return texts, r
