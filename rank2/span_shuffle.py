"""Grade-free protected word shuffle for SQuAD v1.1.

Call once per exact paragraph, pooling the answer strings across all its
retained questions and readers. Share the returned text across every question
and menu on that paragraph. The control uses the full bank and is diagnostic.
Only the returned text contains private strings. No archive or model access.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
import hashlib
import json
from numbers import Integral
import re
from typing import NamedTuple

from rank2.span_metric import matches, normalize


SEED = 2026123211
ATTEMPTS = 32
_WORD = re.compile(r"\S+")


class Shuffle(NamedTuple):
    text: str
    metrics: dict


def _occurrences(tokens, needles):
    """One tuple of starts per distinct nonempty needle, including overlaps."""
    starts = defaultdict(list)
    for i, token in enumerate(tokens):
        starts[token].append(i)
    return tuple(tuple(i for i in starts.get(needle[0], ())
                       if tokens[i:i+len(needle)] == needle)
                 for needle in needles)


def _units(context_tokens, words, needles, occurrences):
    """Return half-open units and protected intervals in raw word coordinates."""
    aligned, owner = [], []
    for i, word in enumerate(words):
        for token in normalize(word).split():
            aligned.append(token)
            owner.append(i)
    if tuple(aligned) != context_tokens:
        # Keep the original if wordwise normalization ever disagrees with
        # normalization of the complete paragraph.
        return ([(0, len(words))] if words else []), [], True

    intervals = sorted((owner[start], owner[start+len(needle)-1]+1)
                       for needle, starts in zip(needles, occurrences)
                       for start in starts)
    merged = []
    for left, right in intervals:
        if merged and left < merged[-1][1]:
            merged[-1] = (merged[-1][0], max(right, merged[-1][1]))
        else:
            merged.append((left, right))
    units, stop = [], 0
    for left, right in merged:
        units.extend((j, j+1) for j in range(stop, left))
        units.append((left, right))
        stop = right
    units.extend((j, j+1) for j in range(stop, len(words)))
    return units, merged, False


def _orders(context, seed, n, units, attempts):
    key = json.dumps(["rank2-span-shuffle-1", int(seed), context],
                     ensure_ascii=True, separators=(",", ":")).encode("ascii")
    digest = hashlib.sha256(key).digest()
    for t in range(attempts):
        block = hashlib.shake_256(digest + t.to_bytes(8, "big")).digest(16*n)
        # Stable sort resolves priority collisions by original unit order.
        yield sorted(range(len(units)),
                     key=lambda j: block[16*units[j][0]:16*(units[j][0]+1)])


def _measure(words, order):
    retained = sum(j == i + 1 for i, j in zip(order, order[1:]))
    different = sum(words[i] != words[j] for i, j in enumerate(order))
    moved = sum(i != j for i, j in enumerate(order))
    return retained, different, moved


def shuffle(context: str, answers: Iterable[str], *, seed=SEED,
            attempts=ATTEMPTS) -> Shuffle:
    """Permute maximal overlapping candidate runs and free words as units.

    Supply a nonempty flat iterable of strings. Permuting or duplicating
    answers does not change the text. An empty normalized answer has no
    matches. Preserve every contiguous normalized match count, even for
    previously absent answers. Each protected run retains its original
    punctuation and internal whitespace. Between runs keep the original
    sequence of inter-unit whitespace, including exact outer whitespace.

    Among feasible *changed* texts choose the trial retaining fewest directed
    neighboring word occurrence pairs. Break ties by more changed raw word
    values, then more moved word occurrences, then earlier trial. If none
    qualifies, return the original. The default 32 trials are deterministic
    per exact paragraph. Only the first word of each block supplies its key.

    Metrics are counts and booleans. 'adjacent' counts original directed
    neighbors, 'forced' counts neighbors inside units and 'retained' counts
    all remaining original neighbors, including forced ones. 'slots' counts
    supplied strings before deduplication. Support and occurrence counts use
    distinct nonempty normalized answers. 'largest_block' is a maximum.
    """
    if not isinstance(context, str):
        raise ValueError("expected paragraph text")
    if isinstance(answers, (str, bytes, Mapping)) or not isinstance(answers, Iterable):
        raise ValueError("expected a flat collection of answer strings")
    raw = tuple(answers)
    if not raw or not all(isinstance(x, str) for x in raw):
        raise ValueError("expected at least one prediction, all strings")
    if (not isinstance(seed, Integral) or isinstance(seed, bool)
            or not isinstance(attempts, Integral) or isinstance(attempts, bool)
            or not 1 <= attempts <= 2**64):
        raise ValueError("expected integer seed and positive trial count")

    distinct = sorted(set(raw))
    needles = sorted({tuple(normalize(a).split()) for a in distinct} - {()})
    tokens = tuple(normalize(context).split())
    occurrences = _occurrences(tokens, needles)
    counts = tuple(map(len, occurrences))
    words = _WORD.findall(context)
    gaps = _WORD.split(context)
    n = len(words)
    units, protected, unmapped = _units(tokens, words, needles, occurrences)
    pieces = [words[lo] + "".join(gaps[i] + words[i] for i in range(lo+1, hi))
              for lo, hi in units]
    separators = [gaps[hi] for _, hi in units]

    text, order, best = context, tuple(range(n)), None
    trials = rejected = 0
    if len(units) > 1:
        for perm in _orders(context, seed, n, units, int(attempts)):
            trials += 1
            trial = gaps[0] + "".join(pieces[i] + gap for i, gap in zip(perm, separators))
            if trial == context:
                continue
            # A new boundary can create an extra match, even while every
            # original match survives inside a protected unit.
            candidate_tokens = tuple(normalize(trial).split())
            if tuple(map(len, _occurrences(candidate_tokens, needles))) != counts:
                rejected += 1
                continue
            ids = tuple(i for j in perm for i in range(*units[j]))
            retained, different, moved = _measure(words, ids)
            rank = (-retained, different, moved)
            if best is None or rank > best:
                best, text, order = rank, trial, ids

    # Cross-check with the public containment primitive on each literal
    # answer, including variants that collapse under normalization.
    by_answer = dict(zip(needles, counts))
    for a in distinct:
        expected = by_answer.get(tuple(normalize(a).split()), 0)
        if len(matches(a, context)) != expected or len(matches(a, text)) != expected:
            raise RuntimeError("answer multiplicity changed")
    if (sorted(order) != list(range(n)) or len(context) != len(text)
            or text.split() != [words[i] for i in order]
            or Counter(_WORD.split(text)) != Counter(gaps)):
        raise RuntimeError("word permutation integrity check failed")
    retained, different, moved = _measure(words, order)
    supported = sum(x > 0 for x in counts)
    metrics = dict(words=n, units=len(units), largest_block=max(
                       (hi-lo for lo, hi in units), default=0),
                   protected_blocks=len(protected),
                   protected_words=sum(hi-lo for lo, hi in protected),
                   changed=text != context, moved=moved, different=different,
                   adjacent=max(n-1, 0), retained=retained, forced=n-len(units),
                   trials=trials, rejected=rejected, fallback=best is None,
                   unmapped=unmapped, slots=len(raw), distinct=len(distinct),
                   normalized=len(needles), supported_before=supported,
                   supported_after=supported, lost=0, gained=0,
                   occurrences_before=sum(counts), occurrences_after=sum(counts),
                   multiplicity_changed=0)
    return Shuffle(text, metrics)
