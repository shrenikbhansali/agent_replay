"""Coverage-only enrollment of the WMT26 same-rater triples.

No arithmetic on any judge prediction or human rating. The CLI emits aggregate
metadata only. Empirical dependencies are imported inside build(). Use
verify() after promotion for a deterministic in-memory masked index.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from hashlib import sha256
from itertools import combinations
import json
import os
from pathlib import Path
import unicodedata


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "rank2/evidence"
PLAN = ROOT / "prereg/rank2_screen_enrollment.md"
MANIFEST = EVIDENCE / "screen_enroll.json"
N_FOLDS = 5
SIDES = ("select", "assess", "conflict")
MISSING = {"", "none", "null", "nan", "inf", "+inf", "-inf",
           "infinity", "+infinity", "-infinity"}


def hid(key):
    return sha256(key.encode("utf-8")).hexdigest()


def norm(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def side_of(key, salt):
    return "select" if hid(salt + key)[0] < "8" else "assess"


def present(slot):
    # Numeric JSON tokens have been read as strings. This is only a presence
    # check. A later, separately authorized numerical reader must check ranges.
    return isinstance(slot, str) and slot.strip().casefold() not in MISSING


def _distinct(pairs):
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError("ambiguous repeated JSON key in an input object")
    return out


def _mask_json(raw):
    if raw is None:
        return None
    return json.loads(raw, parse_int=str, parse_float=str, parse_constant=str,
                      object_pairs_hook=_distinct)


def _records(raw, item_key):
    data = _mask_json(raw) or ()
    if not isinstance(data, (list, tuple)):
        raise ValueError("expected a list of records")
    if not all(isinstance(r, dict) and r.get("item_id", item_key) == item_key for r in data):
        raise ValueError("record and item key disagree")
    return data


@dataclass(frozen=True)
class Screen:
    ordinal: int             # original zero-based position, before any filter
    systems: tuple           # three sorted machine IDs
    rater: str               # anonymized key for recurrence checks only
    blanks: int
    duplicates: int          # extra identical normalized strings


@dataclass(frozen=True)
class Row:
    id: str                  # SHA256 of the entire official item ID
    direction: str           # e.g. eng_Latn~ind_Latn
    doc: str
    source: str              # hash of the normalized source
    domain: str
    screens: tuple           # every retained occurrence, in archive order
    exclusions: tuple        # (first failure reason, number of occurrences)
    rated: tuple             # machine names with any nonmissing human rating
    coverage: tuple          # one (rated slots, intact displays) covered per judge
    machine_occurrences: int
    original_blanks: int
    old_group: str = ""      # previous component for this document, if any
    group: str = ""
    side: str = ""
    fold: int = -1
    core_doc: bool = False
    core_source: bool = False
    linked_core: bool = False
    incomplete_source: bool = False
    prior: tuple = ()        # (prior task, prior split) tags, component-wide

    @property
    def clean(self):
        return not self.linked_core and not self.prior and not self.incomplete_source

    @property
    def candidate_screens(self):
        return len(self.screens) + dict(self.exclusions).get("judge_missing", 0)


@dataclass(frozen=True)
class Bank:
    rows: tuple
    judges: tuple
    columns: tuple
    systems: dict
    core: tuple
    salt: str

    def eligible(self, direction, clean=False, nonblank=False):
        """Each row appears once. Every qualifying screen remains distinct."""
        if direction not in self.systems:
            raise KeyError(direction)
        for row in self.rows:
            if row.direction != direction or (clean and not row.clean):
                continue
            if nonblank:
                row = replace(row, screens=tuple(v for v in row.screens if not v.blanks))
            if row.screens:
                yield row

    def select(self, direction, side, clean=False, nonblank=False):
        if side not in SIDES:
            raise ValueError("unknown side")
        return tuple(v for v in self.eligible(direction, clean, nonblank) if v.side == side)

    def fold(self, direction, index, test, clean=False, nonblank=False):
        """Separate cross-fit sensitivity including any side conflicts."""
        if index not in range(N_FOLDS) or not isinstance(test, bool):
            raise ValueError("specify a fold in 0..4 and test=True or False")
        return tuple(v for v in self.eligible(direction, clean, nonblank)
                     if (v.fold == index) == test)


def mask_row(raw, machines, columns, legacy=None):
    """Read one official row without recovering a numeric value from a slot."""
    key = raw["item_id"]
    release, src, tgt, domain, doc, _ = key.split("_###_")
    if release != "official":
        return None
    direction = src + "~" + tgt
    doc_hash = hid("|".join(["wmt26", src, domain, doc]))
    text = norm(raw["src"]) if isinstance(raw["src"], str) else ""
    # Empty sources cannot connect otherwise unrelated documents.
    source = hid(text) if text else ""
    hyps = _mask_json(raw["hyps"])
    if not isinstance(hyps, dict):
        raise ValueError("missing hypothesis map")
    truth = _records(raw["ground_truth__record"], key)
    if len(truth) > 1:
        raise ValueError("ambiguous human record")
    screens = truth[0]["screens"] if truth else ()
    retained, rated = [], set()
    exclusions = Counter()
    occurrences = blanks = 0
    scores = []
    for col in columns:
        p = _records(raw[col], key)
        if len(p) > 1:
            raise ValueError("ambiguous evaluator record")
        slots = (p[0].get("task2_pred") or {}) if p else {}
        scores.append({s for s, v in slots.items() if s in machines and present(v)})
    covered = [0] * len(scores)
    for i, view in enumerate(screens):
        slots = view.get("task2_pred") or {}
        seen = {s for s, v in slots.items() if s in machines and present(v)}
        rated.update(seen)
        occurrences += len(seen)
        names = tuple(sorted(slots))
        sid = view.get("annotator_id")
        if len(names) != 3:
            exclusions["width"] += 1
        elif any(s not in machines for s in names):
            exclusions["reference_or_nonmachine"] += 1
        elif not present(sid):
            exclusions["rater_missing"] += 1
        elif len(seen) != 3:
            exclusions["rating_missing"] += 1
        elif any(not isinstance(hyps.get(s), str) for s in names):
            exclusions["hypothesis_missing"] += 1
        else:
            outputs = [norm(hyps[s]) for s in names]
            blanks += outputs.count("")
            available = [seen <= support for support in scores]
            for j, ok in enumerate(available):
                covered[j] += int(ok)
            if not all(available):
                exclusions["judge_missing"] += 1
            else:
                retained.append(Screen(i, names, hid(sid), outputs.count(""), 3-len(set(outputs))))
    assert len(retained) + sum(exclusions.values()) == len(screens)
    coverage = tuple((len(rated & names), n) for names, n in zip(scores, covered))
    return Row(hid(key), direction, doc_hash, source, domain, tuple(retained),
               tuple(sorted(exclusions.items())), tuple(sorted(rated)), coverage,
               occurrences, blanks, (legacy or {}).get(doc_hash, ""))


class Prior:
    """Masked source/document matches to previously studied components."""
    def __init__(self):
        self.source = defaultdict(set)
        self.doc = defaultdict(set)

    def add(self, task, component, side, source="", doc=""):
        tag = (task, component, side)
        if source:
            self.source[source].add(tag)
        if doc:
            self.doc[doc].add(tag)


def link(rows, core, salt, prior=None):
    """Global components, including bridges through unrated/partial items.

    CORE assignments are hard anchors. Other old IDs do not constrain the
    split. A component bridging opposite CORE sides is quarantined intact.
    """
    prior = prior or Prior()
    assert len({r.id for r in rows}) == len(rows)
    parent = {r.doc: r.doc for r in rows}
    reps = {}
    tags = defaultdict(set)

    def root(d):
        while d != parent[d]:
            parent[d] = parent[parent[d]]
            d = parent[d]
        return d

    def connect(name, d):
        a, b = sorted((root(d), root(reps.setdefault(name, d))))
        parent[b] = a

    core_docs = {r.doc for r in rows if r.direction in core}
    core_sources = {r.source for r in rows if r.direction in core and r.source}
    for r in rows:
        if r.source:
            connect(("text", r.source), r.doc)
        if r.old_group:
            connect(("legacy", r.old_group), r.doc)
        for key in (prior.source.get(r.source, ()), prior.doc.get(r.doc, ())):
            for task, component, subset in key:
                # The older WMT union-find spans years. A component seen
                # under distinct year labels must still join these documents.
                family = "wmt" if task.startswith("wmt") else task
                connect(("external", family, component), r.doc)
                tags[r.doc].add((task, subset))

    missing = {root(r.doc) for r in rows if not r.source}
    anchors = defaultdict(set)
    hits = defaultdict(set)
    for r in rows:
        group = root(r.doc)
        hits[group].update(tags[r.doc])
        if r.direction in core:
            assert r.old_group, "CORE document lacks a previous split"
            anchors[group].add(r.old_group)

    assignments = {}
    for d in sorted(parent):
        g = root(d)
        if g not in assignments:
            # Reuse an actual old CORE group key even after a same-side merge.
            name = min(anchors[g]) if anchors[g] else g
            sides = {side_of(k, salt) for k in anchors[g]}
            side = "conflict" if len(sides) > 1 else side_of(name, salt)
            fold = int(hid(salt + "-5fold-" + name), 16) % N_FOLDS
            assignments[g] = (name, side, fold, bool(anchors[g]), tuple(sorted(hits[g])))
    assert len({v[0] for v in assignments.values()}) == len(assignments)
    result = []
    for r in rows:
        name, side, fold, has_core, related = assignments[root(r.doc)]
        if r.direction in core and side != "conflict":
            assert side == side_of(r.old_group, salt)
        result.append(replace(r, group=name, side=side, fold=fold, core_doc=r.doc in core_docs,
                              core_source=r.source in core_sources, linked_core=has_core,
                              incomplete_source=root(r.doc) in missing, prior=related))
    return tuple(result)


def _support(rows):
    size = Counter(r.group for r in rows)
    return dict(items=len(rows), screens=sum(len(r.screens) for r in rows),
                components=len(size), documents=len({r.doc for r in rows}),
                distinct_sources=len({r.source for r in rows if r.source}),
                largest_component=max(size.values(), default=0))


def _raters(rows):
    return {s.rater for r in rows for s in r.screens}


def _subset(rows, include):
    return tuple(r for r in rows if include(r))


def _links(rows):
    checks = {
        "shared_core_document": lambda r: r.core_doc,
        "shared_core_source": lambda r: r.core_source,
        "linked_core": lambda r: r.linked_core,
        "without_core": lambda r: not r.linked_core,
        "prior": lambda r: bool(r.prior),
        "without_prior_wmt": lambda r: not any(k.startswith("wmt") for k, _ in r.prior),
        "without_mist": lambda r: not any(k.startswith("mist") for k, _ in r.prior),
        "incomplete_source": lambda r: r.incomplete_source,
        "clean": lambda r: r.clean,
    }
    for task, split in sorted({tag for r in rows for tag in r.prior}):
        checks["linked_" + task + "_" + split] = lambda r, x=(task, split): x in r.prior
    return {label: _support(_subset(rows, predicate)) for label, predicate in checks.items()}


def _hist(counts):
    return {str(k): n for k, n in sorted(Counter(counts).items())}


def _roster(rows, names):
    seen = Counter()
    counts = Counter()
    items = defaultdict(set)
    docs = defaultdict(set)
    pairs = Counter()
    for r in rows:
        seen.update(r.rated)
        for s in r.screens:
            counts.update(s.systems)
            for name in s.systems:
                items[name].add(r.id)
                docs[name].add(r.group)
            pairs.update(combinations(s.systems, 2))
    # Each pair entry is an occurrence count. Preserve endpoints by index in
    # the direction's sorted roster, without exposing any source/rater keys.
    pair_ids = [[i, j, pairs[(names[i], names[j])]]
                for i, j in combinations(range(len(names)), 2) if pairs[(names[i], names[j])]]
    assert sum(v[2] for v in pair_ids) == sum(counts.values())
    return dict(names_rated=len(seen), names_displayed=len(counts),
                system_support={k: dict(rated_items=seen[k], screens=counts[k],
                                        items=len(items[k]), components=len(docs[k])) for k in names},
                pairs=pair_ids, distinct_pairs=len(pair_ids), pairs_possible=len(names)*(len(names)-1)//2)


def _fingerprint(rows):
    h = sha256()
    for row in rows:
        h.update(repr(row).encode("utf-8") + b"\n")
    return h.hexdigest()


def _section(rows, judges, systems=None):
    active = _subset(rows, lambda r: r.screens)
    counts = Counter()
    triples = Counter()
    pairs = Counter()
    raters = Counter()
    visits = Counter()
    for r in rows:
        counts.update(dict(r.exclusions))
        for s in r.screens:
            triples[(r.id, s.systems)] += 1
            raters[(r.id, s.systems, s.rater)] += 1
            visits.update((r.id, v) for v in s.systems)
            pairs.update((r.id, a, b) for a, b in combinations(s.systems, 2))
    n = sum(triples.values())
    assert n == sum(raters.values()) and 3*n == sum(pairs.values()) == sum(visits.values())
    sources = _subset(rows, lambda r: r.source)
    rated = _subset(rows, lambda r: r.rated)
    nonblank = [replace(r, screens=tuple(s for s in r.screens if not s.blanks)) for r in active]
    nonblank = _subset(nonblank, lambda r: r.screens)
    candidate = sum(r.candidate_screens for r in rows)
    rated_cells = sum(len(r.rated) for r in rows)
    coverage = {}
    for i, name in enumerate(judges):
        cells = sum(r.coverage[i][0] for r in rows)
        intact = sum(r.coverage[i][1] for r in rows)
        coverage[name] = dict(rated_slots=cells, missing_slots=rated_cells-cells,
                              candidate_screens=intact, missing_screens=candidate-intact)
    out = dict(
        official=_support(rows), missing_source_items=len(rows)-len(sources),
        rated_items=len(rated), unique_rated_slots=rated_cells,
        machine_ratings=sum(r.machine_occurrences for r in rows),
        raw_screens=n+sum(counts.values()), excluded=dict(sorted(counts.items())),
        candidate_screens=candidate, candidate_blanks=sum(r.original_blanks for r in rows),
        judge_coverage=coverage, retained=_support(active), links=_links(active),
        nonblank=_support(nonblank), raters=len(_raters(active)),
        retained_slots=3*n, retained_blanks=sum(s.blanks for r in active for s in r.screens),
        duplicate_strings=sum(s.duplicates for r in active for s in r.screens),
        unique_item_menus=len(triples), repeated_screens=n-len(triples),
        item_menus_repeated=sum(v > 1 for v in triples.values()),
        repeated_screens_same_rater=n-len(raters),
        extra_distinct_raters_same_menu=len(raters)-len(triples),
        unique_item_pairs=len(pairs), repeated_pair_occurrences=3*n-len(pairs),
        unique_item_systems=len(visits), repeated_system_occurrences=3*n-len(visits),
        screens_per_item=_hist(len(r.screens) for r in rows),
        occurrences_per_item_menu=_hist(triples.values()),
        occurrences_per_item_pair=_hist(pairs.values()),
        domains={d: _support(_subset(active, lambda r: r.domain == d))
                 for d in sorted({r.domain for r in rows})},
        fingerprint=_fingerprint(rows))
    if systems is not None:
        out["generators"] = _roster(rows, systems)
        out["clean_generators"] = _roster(_subset(active, lambda r: r.clean), systems)
    return out


def _cohort(rows, bank, systems=None):
    sides = {k: tuple(r for r in rows if r.side == k) for k in SIDES}
    assert sum(map(len, sides.values())) == len(rows)
    assert sum(len({r.group for r in v}) for v in sides.values()) == len({r.group for r in rows})
    out = dict(total=_section(rows, bank.judges, systems),
               folds={str(i): _support(_subset(rows, lambda r: r.fold == i and r.screens))
                      for i in range(N_FOLDS)},
               clean_folds={str(i): _support(_subset(rows, lambda r: r.fold == i and r.screens
                                                       and r.clean)) for i in range(N_FOLDS)},
               shared_raters=len(_raters(sides["select"]) & _raters(sides["assess"])))
    for side, subset in sides.items():
        out[side] = _section(subset, bank.judges, systems)
    if systems is not None:
        hist = out["select"]["generators"]["system_support"]
        future = out["assess"]["generators"]["system_support"]
        out["unseen_on_history"] = [k for k in systems if future[k]["items"] and not hist[k]["items"]]
        out["unseen_pairs_on_history"] = len(
            {(i,j) for i,j,n in out["assess"]["generators"]["pairs"]} -
            {(i,j) for i,j,n in out["select"]["generators"]["pairs"]})
        out["systems"] = list(systems)
    return out


def _donors(rows, core):
    """Aggregate shared source and component support, without source identifiers."""
    donor = _subset(rows, lambda r: r.direction in core)
    links = {}
    for d in sorted(core):
        group = _subset(donor, lambda r: r.direction == d)
        assert group, "missing original CORE direction"
        docs = {r.doc for r in group}
        srcs = {r.source for r in group if r.source}
        linked = {r.group for r in group}
        raters = _raters(group)
        for lp in sorted({r.direction for r in rows} - set(core)):
            active = _subset(rows, lambda r: r.direction == lp and r.screens)
            data = {}
            for split in SIDES:
                part = _subset(active, lambda r: r.side == split)
                data[split] = dict(same_doc_items=sum(r.doc in docs for r in part),
                                   same_source_items=sum(r.source in srcs for r in part),
                                   same_components=len(linked & {r.group for r in part}),
                                   same_rater_keys=len(raters & _raters(part)))
            links.setdefault(lp, {})[d] = data
    return links


def report(bank):
    dirs = sorted(bank.systems)
    rows = bank.rows
    new = _subset(rows, lambda r: r.direction not in bank.core)
    original = _subset(rows, lambda r: r.direction in bank.core)
    panels = {}
    for k in dirs:
        panels[k] = dict(source=k.split("~")[0], target=k.split("~")[1],
                         prior_numerical_panel=k in bank.core,
                         **_cohort(_subset(rows, lambda r: r.direction == k), bank, bank.systems[k]))
    summaries = {"all": _cohort(rows, bank), "core": _cohort(original, bank),
                 "new": _cohort(new, bank)}
    for src in sorted({r.direction.split("~")[0] for r in new}):
        summaries["new_" + src] = _cohort(
            _subset(new, lambda r: r.direction.split("~")[0] == src), bank)
    stats = Counter()
    legacy = {}
    for r in rows:
        if r.old_group:
            assert legacy.setdefault(r.old_group, r.group) == r.group
    for r in original:
        outcome = "conflict" if r.side == "conflict" else "preserved"
        stats[outcome] += 1
        if outcome == "preserved":
            assert r.side == side_of(r.old_group, bank.salt)
    shared = {}
    for split in SIDES:
        active = {lp: {r.group for r in rows if r.side == split and r.screens and r.direction == lp}
                  for lp in dirs}
        shared[split] = {lp: {other: len(active[lp] & active[other]) for other in dirs}
                         for lp in dirs}
    return dict(core=list(bank.core), new_directions=sorted(set(dirs)-set(bank.core)),
                previous_core_item_assignments=dict(stats),
                judges=list(bank.judges), columns=list(bank.columns),
                salt=bank.salt, folds=N_FOLDS, panels=panels, summary=summaries,
                donors=_donors(rows, bank.core), component_overlap=shared)


def _previous(doc_aliases):
    """Use masked old enrollments. No numeric rating/score readers are called."""
    from rank2.mt_data import metadata
    from rank2.mist_enroll import CACHE, MANIFEST as mist_file, sources, header, split
    from rank2.mist_stage import PROMPTS, tidy

    old = Prior()
    panels, groups, labels = metadata()
    for p in panels:
        for r in p.rows:
            task, component, side = p.year, groups[r.doc], labels[p.key, r.i]
            old.add(task, component, side, source=r.source)
            for doc in doc_aliases.get(r.doc, ()):
                old.add(task, component, side, doc=doc)

    # Compare MIST blind prompts and the original texts bundled into XLSum.
    # Read only the required string keys, discard numbers and response fields.
    def projected(path, keys):
        ignore = lambda val: None
        def keep(x):
            return {k: v for k, v in x.items() if k in keys}
        return json.loads(path.read_bytes(), parse_float=ignore, parse_int=ignore,
                          parse_constant=ignore, object_hook=keep)

    rec = json.loads(mist_file.read_text())
    assert rec["header"] == header()
    files, _, index = sources()
    assert files == rec["files"]
    prompts = {r["taskid"]: r["prompt"]
               for r in projected(CACHE/PROMPTS, {"taskid", "prompt"})}
    assigned = {}
    for task in ("oeg", "xlsum"):
        rows = index[task]
        plan, train = split(task, rows)
        assert plan == rec["panels"][task]["split"]
        for r in rows:
            component = r["component"]
            tag = ("mist_" + task, component, "select" if component in train else "assess")
            assert assigned.setdefault((task, r["item_id"]), tag) == tag
            text = prompts[r["blind_id"]]
            assert isinstance(text, str)
            for form in (text, tidy(text)):
                if norm(form):
                    old.add(*tag, source=hid(norm(form)))
    inputs = projected(CACHE/"data/humeval/xlsum.json", {"taskid", "inputs", "original"})
    assert len(inputs) == len(index["xlsum"])
    for r in inputs:
        tag = assigned["xlsum", r["taskid"]]
        for piece in r["inputs"]:
            text = norm(piece["original"])
            if text:
                old.add(*tag, source=hid(text))
    return old


def build():
    """Reconstruct all masked memberships, old anchors, links and split counts."""
    if not __debug__:
        raise RuntimeError("masked enrollment requires assertions")
    from rank2.w26_enroll import check_enrollment, CORE, ROSTER, SALT
    from rank2.w26_stage import inspect, dataset, col, PIN, sha

    stage, previous, legacy = check_enrollment()
    t, models, machines = inspect()
    assert len(ROSTER) == 17 and len(CORE) == 4 and len(stage["panels"]) == 21
    columns = tuple(stage["models"][k]["column"] for k in ROSTER)
    assert len(set(columns)) == len(ROSTER)
    for run, column in zip(ROSTER, columns):
        assert models[run]["uses_reference"] is False
        assert column and column == col(models[run], run, t)
    systems = {k: tuple(sorted(v["all"])) for k, v in stage["panels"].items()}
    assert all(set(v) <= machines for v in systems.values())
    fields = ["item_id", "src", "hyps", "ground_truth__record", *columns]
    rows = []
    aliases = defaultdict(set)
    for item, raw in dataset(t, fields):
        kind, src, tgt, domain, doc, index = item
        assert kind == "official"
        lp = src + "~" + tgt
        r = mask_row(raw, frozenset(systems[lp]), columns, legacy)
        assert r.direction == lp
        before = previous[lp].get(r.id)
        if before is not None:
            assert before.legacy.doc == r.doc and before.legacy.source == r.source
            assert r.old_group == legacy[r.doc]
        if lp in CORE:
            assert before is not None
        short = {"eng": "en", "ces": "cs", "zho": "zh"}[src.split("_")[0]]
        for year in ("wmt23", "wmt24", "wmt25"):
            aliases[hid("|".join((year, short, domain, doc)))].add(r.doc)
        rows.append(r)
    for k, slots in systems.items():
        prior = stage["panels"][k]
        items = [r for r in rows if r.direction == k]
        assert len(items) == prior["n"]
        assert sum(len(r.screens) + sum(dict(r.exclusions).values()) for r in items) == sum(
            prior["triples"].values())
        assert {r.id for r in items if len(r.rated) == len(slots)} == set(previous[k])
        assert Counter(v for r in items for v in r.rated) == Counter(prior["grade"])
    linked = link(rows, CORE, SALT, _previous(aliases))
    bank = Bank(linked, tuple(ROSTER), columns, systems, tuple(CORE), SALT)
    record = report(bank)
    # Absolute support check against the earlier CORE screen mask. Old
    # reports contain counts of every intact triple, including repeats.
    for key in CORE:
        old = sum(x.triples for x in previous[key].values())
        now = record["panels"][key]["total"]["retained"]["screens"]
        record["panels"][key]["previously_intact"] = old
        record["panels"][key]["previously_intact_lost"] = old - now
        assert now <= old
    files = [PLAN, Path(__file__), *[ROOT / ("rank2/" + f + ".py") for f in (
        "w26_stage", "w26_enroll", "mist_stage", "mist_enroll", "mt_data", "mt_enroll")],
        *[EVIDENCE / (f + ".json") for f in (
        "w26_stage", "w26_enroll", "mist_enroll", "mt_enroll")]]
    record.update(pin=PIN, pins={str(p.resolve().relative_to(ROOT)): sha(p) for p in files})
    return bank, record


def verify():
    """Validate the promoted mask manifest exactly before returning the index."""
    expected = json.loads(MANIFEST.read_text())
    bank, record = build()
    if expected["design"] != record:
        raise ValueError("reconstructed masks disagree with the enrollment")
    return bank


def main():
    from rank2.decision import save
    _, record = build()
    path = Path(os.environ["RANK_PRIVATE"]) / MANIFEST.name
    save(path, dict(job=os.environ["SLURM_JOB_ID"], design=record))
    assert json.loads(path.read_text())["design"] == record
    for k, cohort in record["panels"].items():
        print(k, "core" if cohort["prior_numerical_panel"] else "new",
              *[(side, cohort[side]["retained"]["components"],
                 cohort[side]["retained"]["screens"], cohort[side]["links"]["clean"]["components"])
                for side in SIDES], flush=True)
    for k, cohort in record["summary"].items():
        print(k, cohort["total"]["retained"], "clean", cohort["total"]["links"]["clean"], flush=True)
    print("PASS", len(record["panels"]), len(record["new_directions"]))


if __name__ == "__main__":
    main()
