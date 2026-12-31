"""RAGTruth QA. Masked score replay, then a side-specific annotation gate.

history() opens history alone. After external forecast replay, pass the digest
of that sealed forecast to _open(b, False, digest). No grade CLI or raw cache.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import re

import numpy as np

from rank2 import ground_stage as h, ground_enroll as e, ground_encode as enc, ground_score as s
from rank2.acquire import ROOT, sha
from rank2.encode import BASE, CAP, sig
from rank2.mt_eval import group_weights

LOCK = ROOT / "prereg/rank2_ground_forecast.json"
MODELS = e.MODELS
METRIC = "main"
METRICS = (METRIC, "ignore_implicit", "no_abstention")
DIRECT, REWARDS, SUITES, TAGS = enc.DIRECT, enc.REWARDS, enc.SUITES, enc.TAGS
FAMILIES = {"rm": REWARDS, "direct": DIRECT}
QUALITY = ("good", "incorrect_refusal", "truncated")
_GATE = object()


def pins():
    """Commit to scoring, grade readers, study programs and decisions, never LOCK itself."""
    if not __debug__:
        raise RuntimeError("Enable assertions")
    files = set((ROOT / "rank2").glob("ground_*.py"))
    files.update((ROOT / "prereg").glob("rank2_ground_*.md"))
    files.update(ROOT / "rank2" / f"{name}.py" for name in (
        "mt_eval", "mt_inference", "expansion", "expansion_assess", "menu", "information",
        "identity_aux", "identity_fit", "identity_data", "route", "helm_controls",
        "helm_enroll", "helm_stage", "helm_assess", "helm_fit", "infer", "direct_score", "acquire"))
    files.add(ROOT / "src/v4/style_score.py")
    files.add(ROOT / "prereg/rank2_ground_grades.md")
    for tag in TAGS:
        files.update([s.report(tag), enc.target(tag)])
        files.update(ROOT / path for path in enc.pins(tag))
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(files)}


def _normalize(answer):
    return h._norm(answer).rstrip(" .!?")


def flags(answers):
    target = _normalize(h.ABSTENTION)
    lengths = np.asarray([[len(a.strip()) for a in row] for row in answers], dtype="<i4")
    abstain = np.asarray([[_normalize(a) == target for a in row] for row in answers], dtype=bool)
    assert lengths.shape == abstain.shape == (len(answers), len(MODELS))
    return dict(blank=lengths == 0, abstention=abstain, length=lengths)


@dataclass(repr=False)
class Side:
    index: np.ndarray                  # zero-based retained positions
    groups: np.ndarray                 # primary component IDs
    donors: np.ndarray                 # donor-linked component IDs
    question: list
    answers: list
    passage: dict                      # original E and distractor W
    scores: dict
    fits: dict                         # k -> every judge and slot fits
    official_test: np.ndarray
    near_prior: np.ndarray
    grades: dict | None = None
    indicators: dict | None = None
    _gate: tuple | None = field(default=None, init=False)

    def __post_init__(self):
        if self.indicators is None:
            self.indicators = flags(self.answers)

    @property
    def w(self):
        return group_weights(self.groups)

    @property
    def y(self):
        return None if self.grades is None else self.grades[METRIC]

    def signature(self):
        shape = (len(self.index), len(MODELS))
        assert all(v.shape == shape[:1] for v in (self.index, self.groups, self.donors,
                                                   self.official_test, self.near_prior))
        def digest(d, expected=shape):
            assert all(v.shape == expected for v in d.values())
            return {k: sig(v) for k, v in d.items()}
        return dict(rows=len(self.index), groups=len(set(self.groups)), donors=len(set(self.donors)),
                    index=sig(self.index.astype("<i4")),
                    membership=h._sha(h._canonical([self.groups.tolist(), self.donors.tolist()])),
                    texts=h._sha(h._canonical([self.question, self.answers, self.passage])),
                    official_test=sig(self.official_test), near_prior=sig(self.near_prior),
                    scores={k: digest(v) for k, v in self.scores.items()}, fits=digest(self.fits, shape[:1]),
                    indicators=digest(self.indicators),
                    grades=None if self.grades is None else digest(self.grades))

    def subset(self, ix):
        """Take a local boolean mask or local indices. A subset cannot unlock grades."""
        return _take([self], np.arange(len(self.index))[ix])

    def audit(self):
        """Aggregate diagnostics on the opened side. Do not use for fitting."""
        assert self.grades is not None
        flags = self.indicators
        twins = [(i, j, k) for i, row in enumerate(self.answers)
                 for j in range(len(row)) for k in range(j) if row[j] == row[k]]
        accepted = flags["accepted_abstention"].any(1)
        return dict(rows=len(self.index), slots=self.y.size,
                    counts={k: int(v.sum()) for k, v in flags.items() if v.dtype == bool},
                    identical_pairs=len(twins),
                    conflicting_pairs=sum(int(self.y[i, j] != self.y[i, k]) for i, j, k in twins),
                    rows_accepted_abstention=int(accepted.sum()),
                    rows_refusal_conflict=int((accepted & flags["incorrect_refusal"].any(1)).sum()))


def _take(parts, ix):
    """Build a new side in the requested order. Never merge masked and open grades."""
    assert ix.ndim == 1 and len(ix)
    assert len({p.grades is None for p in parts}) == 1
    def arrays(fn):
        return np.concatenate([fn(p) for p in parts])[ix]
    def texts(fn):
        joined = [v for p in parts for v in fn(p)]
        return [joined[j] for j in ix]
    def bank(fn):
        keys = fn(parts[0]).keys()
        assert all(fn(p).keys() == keys for p in parts)
        return {k: arrays(lambda p: fn(p)[k]) for k in keys}
    return Side(arrays(lambda p: p.index), arrays(lambda p: p.groups), arrays(lambda p: p.donors),
                texts(lambda p: p.question), texts(lambda p: p.answers),
                {k: texts(lambda p: p.passage[k]) for k in ("e", "w")},
                {k: bank(lambda p: p.scores[k]) for k in SUITES}, bank(lambda p: p.fits),
                arrays(lambda p: p.official_test), arrays(lambda p: p.near_prior),
                None if parts[0].grades is None else bank(lambda p: p.grades),
                bank(lambda p: p.indicators))


def official_subset(a, b, key):
    """Use enrolled official split rules with retained positions, preserving source order."""
    index = np.r_[a.index, b.index]
    assert np.array_equal(np.sort(index), np.arange(len(index)))
    order = np.argsort(index)
    ids = dict(select=(order < len(a.index)).tolist(),
               official_test=np.r_[a.official_test, b.official_test][order].tolist(),
               wrong_groups=np.r_[a.donors, b.donors][order].tolist())
    positions = e.official_indices(ids)[key]
    if key in ("history_train", "assessment_test"):
        part = a if key == "history_train" else b
        return part.subset(np.isin(part.index, positions))
    assert a.grades is not None and b.grades is not None
    return _take([a, b], order[positions])


def read_scores():
    """Reproduce the three masked banks and all seven score manifests."""
    z, ids = e.enrollment()
    assert len(MODELS) == 6 and SUITES == ["q", "e", "w"]
    assert TAGS == ["l1", "q17", "q4", "tulu", "ms24", "o332", "q314"]
    assert z["screen"]["components"] >= 450 and not z["screen"]["descriptive_only"]
    rows = h.read()
    for j, i in enumerate(ids["indices"]):
        row = rows[i]
        assert ids["official_test"][j] == (row["split"] == "test")
        assert ids["questions"][j] == e.nq.identifier(row["question"])
        assert ids["passages"][j] == e.nq.identifier(row["passage"])
        assert ids["parts"][j] == list(map(e.nq.identifier, row["passages"]))
    for slug in SUITES:
        with (BASE / z["job"] / f"{slug}.jsonl").open(encoding="utf-8") as fp:
            for row, line in zip(e.make_rows(slug, ids, rows), fp, strict=True):
                assert json.loads(line) == row
    scores, fits = {k: {} for k in SUITES}, {k: [] for k in SUITES}
    shape = (len(ids["indices"]), len(MODELS))
    for tag in TAGS:
        record = json.loads(s.report(tag).read_bytes())
        banks, replay = s.process(tag)
        assert replay == record and list(banks) == SUITES
        for k, (x, raw) in banks.items():
            assert x.shape == raw.shape == shape and np.isfinite(x).all()
            assert record["cells"][k]["parity"]["pearson"] >= .98
            scores[k][tag] = x
            fits[k].append((raw <= CAP).all(axis=1))
    return ids, rows, scores, {k: np.logical_and.reduce(v) for k, v in fits.items()}


def panel():
    """Authorize only the complete sides of a successful score replay."""
    provenance = pins()
    ids, rows, scores, fits = h._private_call(read_scores)
    assert pins() == provenance

    def make(history):
        ix = np.flatnonzero(np.asarray(ids["select"]) == history)
        src = [rows[ids["indices"][j]] for j in ix]
        side = Side(ix, np.asarray(ids["groups"])[ix], np.asarray(ids["wrong_groups"])[ix],
                    [r["question"] for r in src], [r["answers"] for r in src],
                    {"e": [r["passage"] for r in src],
                     "w": [rows[ids["distractor"][j]]["passage"] for j in ix]},
                    {k: {t: v[ix] for t, v in bank.items()} for k, bank in scores.items()},
                    {k: v[ix] for k, v in fits.items()}, np.asarray(ids["official_test"])[ix],
                    np.asarray(ids["near_prior"])[ix])
        side._gate = (_GATE, history, provenance, side.signature())
        return side

    a, b = make(True), make(False)
    assert set(a.groups).isdisjoint(b.groups) and set(a.donors).isdisjoint(b.donors)
    return a, b


def _spans(raw):
    """Only for nonblank good answers. Skip annotator comments lexically."""
    ok = h._check
    ok(raw.startswith("[") and raw.endswith("]"), "expected a labels list")
    i, marks = h._SPACE.match(raw, 1).end(), []
    while i < len(raw)-1:
        end = h._skip(raw, i)
        item = raw[i:end]
        fields = h._index(item)
        start, stop, text, kind = h._fields(item, fields, ("start", "end", "text", "label_type"))
        ok(type(start) is int and type(stop) is int and 0 <= start <= stop and
           type(text) is str and bool(text) and type(kind) is str and bool(kind.strip()),
           "invalid QA annotation structure")
        flag = h._fields(item, fields, ("implicit_true",))[0] if "implicit_true" in fields else False
        ok(type(flag) in (bool, int) and flag in (0, 1), "ambiguous implicit truth code")
        marks.append(bool(flag))
        i = h._SPACE.match(raw, end).end()
        if raw[i] == "]":
            break
        ok(raw[i] == ",", "invalid QA label separator")
        i = h._SPACE.match(raw, i+1).end()
        ok(i < len(raw)-1, "incomplete QA labels")
    ok(i == len(raw)-1, "invalid QA label list")
    return marks


def _fields(data, desired, literal):
    """Select source and check every identity field *before* touching quality or labels."""
    ok = h._check
    n, t = len(desired), len(MODELS)
    positions = {r["source_id"]: (i, r) for i, r in enumerate(desired)}
    cols = {name: j for j, name in enumerate(literal)}
    ok(len(positions) == n and [m.lower() for m in literal] == MODELS, "unexpected QA identities")
    fields = {key: np.zeros((n, t), dtype=bool)
              for key in (*QUALITY, "has_span", "has_implicit", "implicit_only")}
    seen = np.zeros((n, t), dtype=bool)
    for line, keys in h._lines(data):
        sid = h._id(h._fields(line, keys, ("source_id",))[0])
        if sid not in positions:
            continue
        i, row = positions[sid]
        rid, model, split, answer = h._fields(line, keys, ("id", "model", "split", "response"))
        ok(model in cols, "QA roster mismatch")
        j = cols[model]
        ok(not seen[i, j] and h._id(rid) == row["response_ids"][j] and
           split == row["split"] and answer == row["answers"][j], "QA response mismatch")
        quality, = h._fields(line, keys, ("quality",))
        ok(quality in QUALITY, "undocumented QA quality code")
        fields[quality][i, j] = True
        if quality == "good" and answer.strip():
            ok("labels" in keys, "missing QA labels")
            marks = _spans(line[slice(*keys["labels"])])
            fields["has_span"][i, j] = bool(marks)
            fields["has_implicit"][i, j] = any(marks)
            fields["implicit_only"][i, j] = bool(marks) and all(marks)
        seen[i, j] = True
    ok(seen.all(), "incomplete QA grade roster")
    return fields


def _read_grades(side, history):
    _, ids = e.enrollment()
    ix = np.flatnonzero(np.asarray(ids["select"]) == history)
    h._check(np.array_equal(side.index, ix), "wrong side positions")
    rows = h.read()
    desired = [rows[ids["indices"][j]] for j in ix]
    h._check(side.answers == [r["answers"] for r in desired], "answer alignment failure")
    source = json.loads(h.MANIFEST.read_bytes())
    name = "response.jsonl"
    data = h._fetch(name)
    h._check(h._verify(name, data) == source["raw"][name], "changed QA response archive")
    fields = _fields(data, desired, source["generators"]["literal_ids"])
    del data
    fields.update(flags(side.answers))
    main = fields["good"] & ~fields["blank"] & ~fields["has_span"]
    fields["accepted_abstention"] = main & fields["abstention"]
    grades = dict(main=main.astype(float),
                  ignore_implicit=(main | fields["implicit_only"]).astype(float),
                  no_abstention=(main & ~fields["abstention"]).astype(float))
    return grades, fields


def _check_lock(digest, provenance, signature):
    assert isinstance(digest, str) and re.fullmatch("[a-f0-9]{64}", digest)
    assert LOCK.is_file() and not LOCK.is_symlink()
    raw = LOCK.read_bytes()
    assert h._sha(raw) == digest
    seal = json.loads(raw)
    assert seal["sealed"] is True and seal["pins"] == provenance
    assert seal["assessment"] == signature and signature["grades"] is None


def _open(side, history, authenticated=None):
    """After a technical replay, open one enrolled side. Caller replays forecasts first."""
    if not __debug__:
        raise RuntimeError("Enable assertions")
    assert type(history) is bool and side.grades is None
    provenance, signature = pins(), side.signature()
    assert side._gate == (_GATE, history, provenance, signature)
    if history:
        assert authenticated is None
    else:
        _check_lock(authenticated, provenance, signature)
    grades, indicators = h._private_call(lambda: _read_grades(side, history))
    assert pins() == provenance and side.signature() == signature
    if not history:
        _check_lock(authenticated, provenance, signature)
    side.grades, side.indicators, side._gate = grades, indicators, None
    return side


def history():
    """Return opened history, masked assessment and the common pin set."""
    provenance = pins()
    a, b = panel()
    assert provenance == pins()
    return _open(a, True), b, provenance
