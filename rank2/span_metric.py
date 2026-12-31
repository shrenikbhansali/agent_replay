"""SQuAD v1.1 per-question scores and a separate normalized containment check.

See span_prior.md for the reference implementation and licensing details.
Scores are in [0, 1]. A present empty string is a prediction. The caller
must distinguish a missing question ID (officially zero on both metrics).
No dataset or archive access.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
import re
import string


_DELETE_ASCII = str.maketrans("", "", string.punctuation)
_ARTICLE = re.compile(r"\b(?:a|an|the)\b")


def normalize(text: str) -> str:
    """Lowercase, delete ASCII punctuation, remove articles, collapse spaces."""
    if not isinstance(text, str):
        raise TypeError("expected a string")
    words = _ARTICLE.sub(" ", text.lower().translate(_DELETE_ASCII))
    return " ".join(words.split())


def exact(prediction: str, reference: str) -> int:
    """Normalized whole-string equality, including equality of two empty strings."""
    return int(normalize(prediction) == normalize(reference))


def _overlap(pred: Counter, n: int, ref: str) -> float:
    words = ref.split()
    common = sum(min(count, pred[word]) for word, count in Counter(words).items())
    if not common:
        return 0.0
    # Preserve the official floating-point order for exact tie decisions.
    precision, recall = common / n, common / len(words)
    return 2.0 * precision * recall / (precision + recall)


def f1(prediction: str, reference: str) -> float:
    """Multiset token F1. In v1.1 two empty token sequences score zero."""
    words = normalize(prediction).split()
    return _overlap(Counter(words), len(words), normalize(reference))


def score(prediction: str, references: Iterable[str]) -> tuple[int, float]:
    """Return (exact match, F1) taking separate maxima over all answer texts."""
    if isinstance(references, (str, bytes, Mapping)):
        raise TypeError("expected a collection of reference strings")
    p = normalize(prediction)
    words = p.split()
    counts = Counter(words)
    best_em, best_f1 = -1, 0.0
    for ref in references:
        r = normalize(ref)
        best_em = max(best_em, int(p == r))
        best_f1 = max(best_f1, _overlap(counts, len(words), r))
    if best_em < 0:
        raise ValueError("at least one reference required")
    return best_em, best_f1


def matches(prediction: str, context: str) -> tuple[int, ...]:
    """Start indices of all contiguous occurrences in normalized context tokens.

    Overlapping occurrences count. An empty normalized prediction has no
    support. Returned indices are not original character or byte offsets.
    """
    needle = normalize(prediction).split()
    words = normalize(context).split()
    k = len(needle)
    if not k:
        return ()
    return tuple(i for i in range(len(words)-k+1)
                 if words[i] == needle[0] and words[i:i+k] == needle)


def supported(prediction: str, context: str) -> bool:
    """Study diagnostic. It does not alter EM or F1."""
    return bool(matches(prediction, context))
