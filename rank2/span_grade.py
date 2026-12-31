"""Grade an authorized subset of staged SQuAD v1.1 rows in caller order.

The caller owns split authorization and supplies rows from span_stage.verify().
The authenticated development file contains all splits. Validate its structure,
discard other questions' reference texts during decoding, and finish all ID and
metadata checks before scoring. Nothing is logged, cached or written.
"""
from __future__ import annotations

from collections.abc import Iterable
import json

import numpy as np

from rank2 import span_metric, span_stage
from rank2.span_stage import Row


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _request(rows):
    requested = {}
    _check(len(span_stage.SYSTEMS) == len(set(span_stage.SYSTEMS)) == 10,
           "unexpected reader roster")
    for r in rows:
        _check(isinstance(r, Row) and isinstance(r.id, str) and r.id.strip()
               and r.id not in requested, "invalid or duplicate requested row")
        _check(type(r.article) is int and type(r.paragraph) is int
               and isinstance(r.answers, tuple) and len(r.answers) == 10
               and all(isinstance(x, str) for x in r.answers)
               and isinstance(r.supported, tuple) and len(r.supported) == 10
               and all(type(x) is bool for x in r.supported), "malformed staged row")
        requested[r.id] = r
    return requested


def _references(requested):
    erased = object()

    def project(pairs):
        obj = dict(pairs)
        _check(len(obj) == len(pairs), "duplicate JSON key")
        if "answers" in obj:
            answers = obj["answers"]
            _check(isinstance(obj.get("id"), str) and isinstance(answers, list) and answers
                   and all(isinstance(a, dict) and type(a.get("answer_start")) is int
                           and isinstance(a.get("text"), str) for a in answers),
                   "invalid reference structure")
            # Official scoring uses text only. Do not align against offsets,
            # deduplicate annotations or compare the references to each other.
            obj["answers"] = (tuple(a["text"] for a in answers)
                              if obj["id"] in requested else erased)
        return obj

    def reject(_):
        raise ValueError("invalid JSON constant")

    raw = span_stage.payload()
    try:
        dev = json.loads(raw, object_pairs_hook=project, parse_constant=reject)
    except (ValueError, RecursionError):
        raise ValueError("invalid development JSON or reference structure") from None
    del raw
    _check(isinstance(dev, dict) and dev.get("version") in ("1.1", "v1.1")
           and isinstance(dev.get("data"), list), "wrong development format")
    seen, refs = set(), {}
    for ai, article in enumerate(dev["data"]):
        _check(isinstance(article, dict) and isinstance(article.get("title"), str)
               and article["title"].strip() and isinstance(article.get("paragraphs"), list),
               "invalid article")
        for pi, para in enumerate(article["paragraphs"]):
            _check(isinstance(para, dict) and isinstance(para.get("context"), str)
                   and para["context"].strip() and isinstance(para.get("qas"), list),
                   "invalid paragraph")
            for qa in para["qas"]:
                _check(isinstance(qa, dict) and isinstance(qa.get("id"), str)
                       and qa["id"].strip() and qa["id"] not in seen
                       and isinstance(qa.get("question"), str) and qa["question"].strip()
                       and "answers" in qa, "invalid or repeated development question")
                key = qa["id"]
                seen.add(key)
                if key not in requested:
                    _check(qa["answers"] is erased, "unrequested references retained")
                    continue
                row = requested[key]
                _check((ai, pi, article["title"], para["context"], qa["question"])
                       == (row.article, row.paragraph, row.title, row.context, row.question),
                       "requested row metadata mismatch")
                refs[key] = qa["answers"]
    _check(len(seen) == span_stage.EXPECTED_QUESTIONS, "unexpected development count")
    _check(refs.keys() == requested.keys(), "requested ID absent")
    return refs


def grades(rows: Iterable[Row]) -> dict[str, np.ndarray]:
    """Return em and f1 float64 arrays of shape (len(rows), 10) on [0, 1].

    One row per distinct authorized question. Reader columns retain the
    staged SYSTEMS order. An empty subset needs no access to the data.
    """
    requested = _request(rows)
    em = np.empty((len(requested), 10), dtype=np.float64)
    f1 = np.empty_like(em)
    if requested:
        refs = _references(requested)
        for i, row in enumerate(requested.values()):
            for j, prediction in enumerate(row.answers):
                em[i, j], f1[i, j] = span_metric.score(prediction, refs[row.id])
    _check(((em == 0) | (em == 1)).all() and ((0 <= f1) & (f1 <= 1)).all(),
           "invalid score range")
    return {"em": em, "f1": f1}
