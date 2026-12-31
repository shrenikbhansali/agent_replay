"""Locked WMT26 cESA triples. One row per retained screen occurrence.

Use read() during selection and seal(pairs, selection) before promotion.
read(assess=True) replays screen_fit.selection on history before reading
any numeric value from assessment. CORE and conflict rows never enter.
Future metadata during selection contain neither human grades nor scores.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from rank2 import screen_enroll as se


ROOT = se.ROOT
PLAN = ROOT / "prereg/rank2_screen_v1.md"
FORECAST = ROOT / "prereg/rank2_screen_forecast.json"
# The registering investigator fills these in before opening history.
PLAN_SHA = "08cb06efa0252eee96ee453b701b60c0051553d942c50f5a8d123ae335a5aaf4"
EXTRA_PINS = ()  # additional paths relative to ROOT
SCHEMA = "wmt26-observed-triples-v1"


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pins():
    if not __debug__:
        raise RuntimeError("screen enrollment requires enabled assertions")
    _require(len(PLAN_SHA) == 64 and PLAN_SHA == _sha(PLAN),
             "history requires the registered screen protocol")
    paths = [PLAN, FORECAST.parent / "rank2_screen_enrollment.md", se.MANIFEST,
             Path(__file__), Path(se.__file__)]
    paths += [ROOT / "rank2" / (f + ".py") for f in (
        "screen_fit", "screen_assess", "screen_pdp", "w26_stage", "w26_enroll")]
    paths += [ROOT / f for f in EXTRA_PINS]
    out = {}
    for path in paths:
        rel = path.resolve().relative_to(ROOT).as_posix()
        _require(rel not in out and path.resolve() != FORECAST, "invalid or duplicate pin")
        out[rel] = _sha(path)
    _require(out[PLAN.relative_to(ROOT).as_posix()] == PLAN_SHA, "plan changed")
    return out


def _canonical(record):
    # Round-trip first to match on-disk JSON types. Reject ambiguous object keys.
    data = json.loads(json.dumps(record, allow_nan=False), object_pairs_hook=se._distinct)
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(x):
    if x is None:
        return None
    return hashlib.sha256(np.ascontiguousarray(x, dtype="<f8").tobytes()).hexdigest()


@dataclass(frozen=True, eq=False)
class Panel:
    direction: str
    side: str
    systems: tuple          # sorted roster in this direction
    judges: tuple           # ordered identically across directions and splits
    s: np.ndarray           # [screen,arm] system indices into systems
    item: np.ndarray        # full item hash, repeated on screens of one item
    ordinal: np.ndarray     # original zero-based screen position within item
    group: np.ndarray       # component key shared across directions
    rater: np.ndarray       # hashed rater key
    domain: np.ndarray
    clean: np.ndarray       # disjoint under the registered document and source links
    nonblank: np.ndarray    # all three normalized strings are nonempty
    x: np.ndarray | None = None  # [screen,arm,judge] unchanged pointwise scores
    y: np.ndarray | None = None  # [screen,arm] cESA divided by 100

    @property
    def n(self):
        return len(self.item)

    @property
    def source(self):
        return self.direction.split("~")[0]

    @property
    def target(self):
        return self.direction.split("~")[1]

    def __post_init__(self):
        _require(self.side in ("select", "assess") and self.direction.count("~") == 1,
                 "invalid panel key")
        for names in (self.systems, self.judges):
            _require(tuple(sorted(set(names))) == names and names, "invalid roster")
        n = self.n
        strings = [self.item, self.rater, self.group, self.domain]
        columns = strings + [self.ordinal, self.clean, self.nonblank]
        _require(all(v.shape == (n,) for v in columns), "unmatched screen columns")
        _require(all(v.dtype.kind == "U" for v in strings), "expected text identifiers")
        _require(self.clean.dtype == self.nonblank.dtype == np.dtype(bool), "invalid masks")
        _require(self.ordinal.dtype.kind == "i" and np.all(self.ordinal >= 0)
                 and len(set(zip(self.item, self.ordinal))) == n, "invalid screen keys")
        _require(self.s.shape == (n, 3) and self.s.dtype.kind == "i"
                 and np.all(np.diff(self.s, axis=1) > 0)
                 and np.all(self.s >= 0) and np.all(self.s < len(self.systems)),
                 "expected three distinct systems in roster order")
        _require((self.x is None) == (self.y is None), "partly opened panel")
        if self.x is not None:
            _require(self.x.dtype == self.y.dtype == np.dtype("float64")
                     and self.x.shape == (n, 3, len(self.judges)) and self.y.shape == (n, 3)
                     and np.isfinite(self.x).all() and np.isfinite(self.y).all()
                     and np.all((self.y >= 0) & (self.y <= 1)), "invalid panel values")
            columns.extend((self.x, self.y))
        for a in columns + [self.s]:
            a.setflags(write=False)

    def subset(self, idx):
        """Mask, slice or reorder screens. Preserve arm IDs and enrollment flags."""
        fields = ("s", "item", "ordinal", "group", "rater", "domain",
                  "clean", "nonblank", "x", "y")
        return replace(self, **{key: getattr(self, key)[idx] for key in fields
                                if getattr(self, key) is not None})

    def desc(self):
        meta = {name: getattr(self, name).tolist()
                for name in ("s", "item", "ordinal", "group", "rater", "domain", "clean", "nonblank")}
        return dict(direction=self.direction, side=self.side, n=self.n, groups=len(set(self.group)),
                    items=len(set(self.item)), systems=list(self.systems), judges=list(self.judges),
                    mask=se.hid(_canonical(meta)), scores=_digest(self.x), labels=_digest(self.y))


def _verified_bank():
    bank = se.verify()
    _require(len(bank.judges) == len(bank.columns) == len(set(bank.columns)) == 17
             and len(bank.core) == 4 and set(bank.core) <= bank.systems.keys()
             and len(bank.systems) == 21, "unexpected WMT26 enrollment")
    return bank


def _index(bank):
    """Fail closed on any split leak, even through an item without usable grades."""
    seen, grouped = set(), {}
    for r in bank.rows:
        _require(r.id not in seen and r.side in se.SIDES and r.group
                 and r.direction in bank.systems, "bad item identity or side")
        seen.add(r.id)
        for kind, key in (("text", r.source), ("doc", r.doc), ("legacy", r.old_group),
                          ("group", r.group)):
            if key:
                _require(grouped.setdefault((kind, key), (r.group, r.side)) == (r.group, r.side),
                         "source, document or group crossed splits")
        if r.side != "conflict":
            _require(r.side == se.side_of(r.group, bank.salt), "incorrect component side")
    out = {}
    for lp in sorted(set(bank.systems) - set(bank.core)):
        roster = bank.systems[lp]
        index = {system: j for j, system in enumerate(roster)}
        sides = []
        for side in ("select", "assess"):
            pairs = [(r, s) for r in bank.select(lp, side) for s in r.screens]
            arms = np.array([[index[u] for u in s.systems] for r, s in pairs],
                            dtype=np.int64).reshape(-1, 3)

            def field(key, dtype=str):
                return np.array([getattr(r, key) for r, s in pairs], dtype=dtype)

            sides.append(Panel(lp, side, roster, bank.judges, arms, field("id"),
                               np.array([s.ordinal for _, s in pairs], dtype=np.int64),
                               field("group"), np.array([s.rater for _, s in pairs], dtype=str),
                               field("domain"), field("clean", bool),
                               np.array([not s.blanks for _, s in pairs], dtype=bool)))
        out[lp] = tuple(sides)
    return out


def _phase_rows(columns, allowed):
    # The registered mask scan above only interpreted availability. In the
    # numerical pass inspect item IDs first, then decode approved rows alone.
    from rank2.w26_stage import inspect
    archive, _, _ = inspect()
    fields = ["item_id", "src", "hyps", "ground_truth__record", *columns]
    for batch in archive.iter_batches(columns=fields, batch_size=64, use_threads=False):
        pos = {f: batch.schema.get_field_index(f) for f in fields}
        _require(min(pos.values()) >= 0, "missing archive column")
        for i, key in enumerate(batch.column(pos["item_id"]).to_pylist()):
            if se.hid(key) in allowed:
                yield {name: batch.column(j)[i].as_py() for name, j in pos.items()}


def _number(token, human=False):
    _require(se.present(token), "enrolled slot disappeared")
    try:
        value = float(token)
    except (ValueError, OverflowError):
        raise ValueError("invalid numeric token in an enrolled slot") from None
    _require(math.isfinite(value), "nonfinite enrolled value")
    if human:
        _require(0 <= value <= 100, "grade outside the cESA range")
        return value / 100.
    return value


def _row_values(raw, row, bank):
    # Recheck all masks from the original record, including rejected screens.
    # Global properties have already been reconstructed by se.verify().
    replay = se.mask_row(raw, frozenset(bank.systems[row.direction]), bank.columns)
    expected = replace(row, old_group="", group="", side="", fold=-1, core_doc=False,
                       core_source=False, linked_core=False, incomplete_source=False, prior=())
    _require(replay == expected, "item identity, support, rater or screen mask changed")
    key = raw["item_id"]
    truth, = se._records(raw["ground_truth__record"], key)
    predictions = []
    for name in bank.columns:
        record, = se._records(raw[name], key)
        predictions.append(record["task2_pred"])
    # Convert exactly the retained slots. Unused systems and partial screens
    # never enter. A repeated system on this item reuses its pointwise scores.
    names = sorted({name for s in row.screens for name in s.systems})
    scores = {name: [_number(rec[name]) for rec in predictions] for name in names}
    x, y = [], []
    for s in row.screens:
        display = truth["screens"][s.ordinal]
        grades = display["task2_pred"]
        _require(tuple(sorted(grades)) == s.systems and se.hid(display["annotator_id"]) == s.rater,
                 "screen lookup changed")
        x.append([scores[name] for name in s.systems])
        y.append([_number(grades[name], human=True) for name in s.systems])
    return x, y


def _materialize(bank, pairs, side):
    """Called once for history and only after successful replay for assessment."""
    _require(side in ("select", "assess"), "unauthorized side")
    lookup = {r.id: r for r in bank.rows if r.direction not in bank.core and r.screens
              and r.side == side and r.direction in pairs}
    pending = set(lookup)
    values = {}
    for raw in _phase_rows(bank.columns, frozenset(pending)):
        key = se.hid(raw["item_id"])
        _require(key in pending, "unapproved or duplicate numerical row")
        pending.remove(key)
        values[key] = _row_values(raw, lookup[key], bank)
    _require(not pending, "enrolled rows missing from release")
    loaded = {}
    pos = int(side == "assess")
    for lp, pair in pairs.items():
        panel = pair[pos]
        _require(panel.side == side and panel.direction == lp and panel.x is None,
                 "wrong numerical target")
        x = np.empty((panel.n, 3, len(panel.judges)), dtype=np.float64)
        y = np.empty((panel.n, 3), dtype=np.float64)
        start = 0
        for row in bank.select(lp, side):
            stop = start + len(row.screens)
            block = slice(start, stop)
            _require(np.all(panel.item[block] == row.id)
                     and np.all(panel.group[block] == row.group)
                     and panel.ordinal[block].tolist() == [s.ordinal for s in row.screens]
                     and panel.rater[block].tolist() == [s.rater for s in row.screens]
                     and [tuple(panel.systems[k] for k in v) for v in panel.s[block]]
                     == [s.systems for s in row.screens], "screen alignment failed")
            x[block], y[block] = values.pop(row.id)
            start = stop
        _require(start == panel.n, "screen length mismatch")
        opened = replace(panel, x=x, y=y)
        loaded[lp] = (pair[0], opened) if pos else (opened, pair[1])
    _require(not values, "unmatched numerical values")
    return loaded


def _check_selection(pairs, selection):
    _require(isinstance(selection, dict) and isinstance(selection.get("policies"), dict)
             and selection.get("history") is not None, "incomplete historical selection")
    choices = selection["policies"]
    _require(choices.keys() == pairs.keys() and pairs, "selection does not cover all directions")
    for lp, (a, b) in pairs.items():
        _require(a.direction == b.direction == lp and a.judges == b.judges
                 and a.systems == b.systems and a.side == "select" and b.side == "assess",
                 "selection does not align with panel keys")
        selected = choices[lp]
        _require(isinstance(selected, dict) and {"utility", "pdp"} <= selected.keys(),
                 "missing registered selection")
        for policy, j in selected.items():
            _require(isinstance(policy, str) and policy and type(j) is int
                     and 0 <= j < len(a.judges), "invalid judge selection")


def seal(pairs, selection):
    """Return the forecast payload. The caller adds only job (a string)."""
    _check_selection(pairs, selection)
    desc = {}
    for name, (a, b) in pairs.items():
        _require(a.x is not None and b.x is None, "sealing requires unopened assessment")
        desc[name] = dict(history=a.desc(), future=b.desc())
    result = dict(schema=SCHEMA, sealed=True, pins=pins(), panels=desc, selection=selection)
    return json.loads(_canonical(result))


def _forecast(expected_pins):
    """Read only the promoted path. Reject duplicate keys, nonfinite values and stale pins."""
    lock = json.loads(FORECAST.read_text(encoding="utf-8"), object_pairs_hook=se._distinct)
    _require(isinstance(lock, dict)
             and set(lock) == {"job", "schema", "sealed", "pins", "panels", "selection"},
             "invalid forecast fields")
    job = lock.pop("job")
    _require(isinstance(job, str) and job.strip() and lock["schema"] == SCHEMA
             and lock["sealed"] is True and lock["pins"] == expected_pins,
             "incompatible or unsealed forecast")
    _canonical(lock)
    return lock


def _replay(pairs):
    from rank2.screen_fit import selection
    return selection(pairs)


def read(assess=False):
    """Map each non-CORE direction to a (history, assessment) Panel pair.

    Until assessment, both .x and .y of the second panel are None. The
    observed menus, groups, rater keys and blank/overlap flags are metadata.
    Empty panels remain in the map with arrays of the documented shapes.
    """
    _require(type(assess) is bool, "assessment requires an explicit boolean")
    expected = pins()
    if assess:
        lock = _forecast(expected)
    bank = _verified_bank()
    pairs = _index(bank)
    if assess:
        _check_selection(pairs, lock["selection"])
        _require(lock["panels"].keys() == pairs.keys(), "incorrect sealed panel list")
        for lp, (_, b) in pairs.items():
            _require(lock["panels"][lp]["future"] == b.desc(),
                     "future support changed or future numbers in forecast")
    pairs = _materialize(bank, pairs, "select")
    if assess:
        selection = _replay(dict(pairs))
        replay = seal(pairs, selection)
        _require(_canonical(lock) == _canonical(replay),
                 "registered selection or panel digests failed exact replay")
        _require(pins() == expected and _canonical(_forecast(expected)) == _canonical(lock),
                 "authorization changed during replay")
        pairs = _materialize(bank, pairs, "assess")
    _require(pins() == expected, "registered inputs changed during read")
    return pairs
