"""Grade-masked WMT22 enrollment. Run with python3 -B -m rank2.opponent_enroll.

verify() reconstructs the promoted receipt and returns (receipt, panels).
panels[lp] contains retained Rows in original zero-based file order. Only
the masks produced by mt_screen.mask enter this script. WMT26 is projected
to src at the Parquet reader, including rows outside the earlier enrollment.
"""
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import unicodedata

from rank2.mt_stage import ROOT, sha

MT = ROOT / ".bench/rank2"
EVIDENCE = ROOT / "rank2/evidence"
PLAN = ROOT / "prereg/rank2_opponent_enroll.md"
MANIFEST = EVIDENCE / "opponent_enroll.json"
STAGE = EVIDENCE / "opponent_stage.json"
OLD = EVIDENCE / "mt_stage.json"
W26 = EVIDENCE / "w26_stage.json"
PINS = {
    STAGE: "01a041cb9252a4f819e142b1bee13279a83ef6797ad2cff33cde14f6eaf5dc42",
    OLD: "d587f73384bf4da4397e4fad02d39ef07945571339e16284c161b91becea1205",
    W26: "94cd3a4146728dc6f2c88f9c4b56c3759460b4d669b13459427bd1363cf0c11c",
}
LPS = ("en-de", "en-ru", "zh-en")
WIDTH = {"en-de": 13, "en-ru": 15, "zh-en": 14}
JUDGES = ("COMETKiwi", "COMET-QE", "MATESE-QE", "MS-COMET-QE-22", "REUSE", "UniTE-src")
SALT = "rank2-wmt22-history-0"


def hid(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def fingerprint(obj):
    return hid(json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")))


def norm(s):
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def valid(text):
    return isinstance(text, str) and norm(text) not in ("", "[no translation supplied]")


def pins():
    files = [*PINS, PLAN, ROOT / "prereg/rank2_opponent_stage.md", Path(__file__).resolve()]
    files.extend(ROOT / f"rank2/{m}.py" for m in
                 ("opponent_stage", "mt_stage", "mt_screen", "w26_stage", "acquire", "decision"))
    return {str(f.relative_to(ROOT)): sha(f) for f in files}


def _read(file):
    assert __debug__ and not file.is_symlink()
    body = file.read_bytes()
    assert hashlib.sha256(body).hexdigest() == PINS[file]
    return json.loads(body)


def _path(z, name):
    """Resolve only inventory members. Never materialize a new extraction."""
    name = str(name)
    meta = z["inventory"][name]
    assert z["job"].isdigit()
    root = MT / z["job"]
    file = root / name
    assert not file.is_symlink() and file.resolve().is_relative_to(root.resolve())
    assert file.stat().st_size == meta["size"] and sha(file) == meta["sha"]
    return file


def path(name):
    return _path(_read(STAGE), name)


def systems(lp):
    counts = _read(STAGE)["counts"][lp]
    return tuple(s for s in counts["systems"] if counts["ratings"].get(s, 0) > 0)


def judges(lp):
    if lp not in LPS:
        raise ValueError("unknown direction")
    return JUDGES


def human(lp):
    return path(f"human-scores/{lp}.mqm.seg.score")


def metric(lp, judge):
    assert judge in judges(lp)
    return path(f"metric-scores/{lp}/{judge}-src.seg.score")


def source(lp):
    return path(f"sources/{lp}.txt")


def documents(lp):
    return path(f"documents/{lp}.docs")


def translation(lp, system):
    assert system in systems(lp)
    return path(f"system-outputs/{lp}/{system}.txt")


def lines(file, n):
    with file.open(encoding="utf-8") as f:
        rows = [s.rstrip("\r\n") for s in f]
    assert len(rows) == n
    return rows


def _prior(record):
    """Source keys only. Include all previously staged language directions."""
    import pyarrow.parquet as pq
    old, recent = _read(OLD), _read(W26)
    assert old["program"] == sha(ROOT / "rank2/mt_stage.py")
    assert recent["code"] == sha(ROOT / "rank2/w26_stage.py")
    used = {}
    for year in ("wmt23", "wmt24", "wmt25", "wmt26"):
        seen = used[year] = set()
        tally = record[year] = dict(files=0, rows=0, valid=0)

        def include(s):
            tally["rows"] += 1
            if valid(s):
                tally["valid"] += 1
                seen.add(hid(norm(s)))

        if year != "wmt26":
            for name in sorted(old["inventory"]):
                if name.startswith(year + "/sources/") and name.endswith(".txt"):
                    tally["files"] += 1
                    with _path(old, name).open(encoding="utf-8") as f:
                        for s in f:
                            include(s)
        else:
            name = "wmt26-grand.parquet"
            file = MT / year / name
            assert not file.is_symlink() and sha(file) == recent["source"][name][1]
            table = pq.ParquetFile(file)
            tally["files"] = 1
            for batch in table.iter_batches(columns=["src"], batch_size=512, use_threads=False):
                assert batch.schema.names == ["src"]
                for text in batch.column(0).to_pylist():
                    include(text)
            assert tally["rows"] == table.metadata.num_rows == 26885
        assert seen and tally["files"]
        tally["unique"] = len(seen)
        tally["fingerprint"] = fingerprint(sorted(seen))
    return used


@dataclass(frozen=True)
class Row:
    lp: str
    index: int
    component: str
    history: bool
    domain: str


@dataclass(frozen=True)
class _Segment:
    lp: str
    index: int
    domain: str
    doc: str
    source: str
    conversation: str
    eligible: bool
    exact: tuple
    normalized: tuple


def _duplicates(items):
    counts = Counter(items)
    return sum(counts.values()) - len(counts), sum(n * (n - 1) // 2 for n in counts.values())


def _segments(lp, sources, docs, targets, masks, info):
    """All usable source rows link, even when a target or a rating is absent."""
    lang = lp.split("-")[0]
    bad = Counter()
    rows, eligible = [], []
    conversation = malformed = 0
    for i, (s, line, values) in enumerate(zip(sources, docs, targets, strict=True)):
        fields = line.split()
        if len(fields) < 2:
            bad["missing_document"] += 1
            malformed += 1
            continue
        domain, doc = fields[:2]
        # A repeated document ID already joins all its turns. Honor separately
        # named conversation IDs if supplied. Never infer IDs from turn numbers.
        conv = ""
        for value in fields[2:]:
            match = re.fullmatch(r"(?:conversation|chat|thread)(?:_?id)?[:=](.+)", value, re.I)
            if not match or conv:
                malformed += 1
                continue
            conv = hid(lang + "|" + match[1])
        if "canary" in (domain.casefold(), doc.casefold()):
            bad["canary"] += 1
            continue
        if not valid(s):
            bad["missing_source"] += 1
            continue
        doc_key = hid("|".join((lang, domain, doc)))
        conversation += bool(conv)
        why = ("missing_translation" if not all(map(valid, values)) else
               "missing_mqm" if not all(masks["mqm"][i]) else
               "missing_judge" if not all(all(flags[i]) for name, flags in masks.items()
                                          if name != "mqm") else None)
        if why:
            bad[why] += 1
        else:
            eligible.append(i)
        rows.append(_Segment(lp, i, domain, doc_key, hid(norm(s)), conv, why is None,
                             _duplicates(values), _duplicates(map(norm, values))))
    assert len(eligible) + sum(bad.values()) == len(docs)
    info.update(exclusions=dict(bad), eligible_mask=fingerprint(eligible),
                conversation_field_rows=conversation, malformed_docs=malformed, source_rows=len(rows))
    return rows


def _load(lp, counts, info, failures):
    from rank2.mt_screen import mask
    n = counts["n"]
    names = systems(lp)
    assert tuple(sorted(set(names))) == names and not any(s.startswith("ref") for s in names)
    assert lp != "en-de" or "M2M100_1.2B-B4" not in names
    info.update(n=n, systems=list(names), judges=list(JUDGES), masks={}, missing={})
    if len(names) != WIDTH[lp]:
        failures.append(lp + "/roster")
    masks = {}
    for name in ("mqm", *JUDGES):
        file = human(lp) if name == "mqm" else metric(lp, name)
        observed = mask(file, n)
        if name == "mqm":
            assert {k: sum(v) for k, v in observed.items()} == counts["ratings"]
        else:
            assert sum(s in observed and all(observed[s]) for s in counts["systems"]) == counts["scores"][file.name]
        rows = masks[name] = list(zip(*(observed.get(k, [False]*n) for k in names), strict=True))
        assert len(rows) == n
        info["masks"][name] = fingerprint(rows)
        info["missing"][name] = sum(not all(x) for x in rows)
        if not all(k in observed for k in names):
            failures.append(lp + "/missing_column/" + name)
    output = [lines(translation(lp, k), n) for k in names]
    return _segments(lp, lines(source(lp), n), lines(documents(lp), n),
                     zip(*output, strict=True), masks, info)


def _links(rows):
    parent = {r.doc: r.doc for r in rows}
    owner = {}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for r in rows:
        for key in (("source", r.source), ("conversation", r.conversation)):
            if key[1]:
                x, y = sorted((find(r.doc), find(owner.setdefault(key, r.doc))))
                parent[y] = x
    return {k: find(k) for k in parent}


def _stats(rows, links):
    sizes = Counter(links[r.doc] for r in rows)
    by_direction = Counter(r.lp for r in rows)
    counts = Counter(c for lp in by_direction for c in {links[r.doc] for r in rows if r.lp == lp})
    result = dict(n=len(rows), components=len(sizes), docs=len({r.doc for r in rows}),
                  sources=len({r.source for r in rows}), largest=max(sizes.values(), default=0),
                  sizes={str(k): v for k, v in sorted(Counter(sizes.values()).items())},
                  shared_components=sum(v > 1 for v in counts.values()),
                  directions=dict(by_direction), domains=dict(Counter(r.domain for r in rows)))
    for name in ("exact", "normalized"):
        cells = [getattr(r, name) for r in rows]
        result[name] = dict(duplicate_rows=sum(x > 0 for x, _ in cells),
                            extra_slots=sum(x for x, _ in cells), equal_pairs=sum(y for _, y in cells))
    return result


def _split(rows, prior, record):
    """A source link can bridge ineligible rows. Only eligible overlaps veto a component."""
    links = _links(rows)
    eligible = [r for r in rows if r.eligible]
    matches = {s for keys in prior.values() for s in keys}
    veto = {links[r.doc] for r in eligible if r.source in matches}
    keep = [r for r in eligible if links[r.doc] not in veto]
    history = {c: hid(SALT + c)[0] < "8" for c in set(links.values())}
    panels = {lp: [] for lp in LPS}
    for r in keep:
        c = links[r.doc]
        panels[r.lp].append(Row(r.lp, r.index, c, history[c], r.domain))
        assert r.source not in matches
    for v in panels.values():
        v.sort(key=lambda x: x.index)
        assert len(v) == len({x.index for x in v})
    removed = [r for r in eligible if links[r.doc] in veto]
    partitions = {
        "linked": rows, "eligible": eligible, "removed": removed, "retained": keep,
        "history": [r for r in keep if history[links[r.doc]]],
        "assessment": [r for r in keep if not history[links[r.doc]]],
    }
    record["total"] = {k: _stats(part, links) for k, part in partitions.items()}
    record["linkage"] = fingerprint([(r.lp, r.index, r.doc, r.source, r.conversation, links[r.doc],
                                      r.eligible) for r in rows])
    ordered = []
    for lp, v in panels.items():
        info = record["panels"][lp]
        info.update({k: _stats([r for r in part if r.lp == lp], links) for k, part in partitions.items()})
        here = [r for r in eligible if r.lp == lp]
        info["overlap"] = {year: sum(r.source in ids for r in here) for year, ids in prior.items()}
        info["direct_overlap"] = sum(r.source in matches for r in here)
        info["indirect_removals"] = info["removed"]["n"] - info["direct_overlap"]
        result = [(r.lp, r.index, r.component, r.history, r.domain) for r in v]
        info["membership"] = fingerprint(result)
        ordered.extend(result)
        failures = record["failures"]
        if info.get("malformed_docs", 0):
            failures.append(lp + "/document_schema")
        if len(v) < 500:
            failures.append(lp + "/fewer_than_500")
        if len(v) and info["retained"]["largest"] * 3 >= len(v):
            failures.append(lp + "/component_at_least_one_third")
        for side in ("history", "assessment"):
            if info[side]["components"] < 30:
                failures.append(lp + "/" + side + "_fewer_than_30_components")
    record["membership"] = fingerprint(ordered)
    return panels


def _build(job):
    record = dict(job=job, passed=False, failures=[], panels={}, prior={}, salt=SALT)
    phase = "authentication"
    try:
        assert __debug__ and job.isdigit()
        record["pins"] = pins()
        z = _read(STAGE)
        assert z["program"] == sha(ROOT / "rank2/opponent_stage.py")
        assert z["plan"] == sha(ROOT / "prereg/rank2_opponent_stage.md")
        assert z["source"] == _read(OLD)["source"]
        record["source"] = z["source"]
        assert tuple(z["counts"]) == LPS
        record["panels"] = {lp: dict(n=c["n"]) for lp, c in z["counts"].items()}
        rows = []
        for lp in LPS:
            phase = "coverage/" + lp
            panel = record["panels"][lp]
            loaded = _load(lp, z["counts"][lp], panel, record["failures"])
            panel["eligible_rows"] = sum(r.eligible for r in loaded)
            rows.extend(loaded)
        phase = "prior_sources"
        prior = _prior(record["prior"])
        phase = "linkage"
        panels = _split(rows, prior, record)
        phase = "final_pins"
        assert pins() == record["pins"]
        record["passed"] = not record["failures"]
        return record, panels
    except Exception as error:
        # Never put private text, row keys or score tokens into an exception report.
        trace = error.__traceback__
        while trace.tb_next:
            trace = trace.tb_next
        record["failures"].append(phase + "/" + type(error).__name__)
        record["location"] = [Path(trace.tb_frame.f_code.co_filename).name, trace.tb_lineno]
        return record, {}


def verify():
    """Require exact reconstruction of a promoted, passing enrollment."""
    if not __debug__ or MANIFEST.is_symlink():
        raise RuntimeError("need assertions and a promoted enrollment")
    digest = sha(MANIFEST)
    expected = json.loads(MANIFEST.read_bytes())
    assert expected["passed"] is True and expected["pins"] == pins()
    fresh, panels = _build(expected["job"])
    assert fresh == expected and sha(MANIFEST) == digest, fresh["failures"]
    return fresh, panels


def main():
    if not __debug__:
        raise RuntimeError("enable assertions")
    dest = Path(os.environ["RANK_PRIVATE"]) / MANIFEST.name
    assert not dest.exists() and not dest.is_symlink()
    result, _ = _build(os.environ["SLURM_JOB_ID"])
    tmp = dest.with_suffix(".part")
    with tmp.open("x") as f:
        f.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    os.link(tmp, dest)
    tmp.unlink()
    assert json.loads(dest.read_bytes()) == result
    for lp, panel in result["panels"].items():
        print(lp, panel.get("eligible_rows"), panel.get("retained", {}).get("n"),
              *(panel.get(k, {}).get("components") for k in ("history", "assessment")), flush=True)
    if not result["passed"]:
        print("FAIL", result["failures"], result.get("location"), flush=True)
        raise SystemExit(1)
    print("PASS", dest.name, sha(dest), flush=True)


if __name__ == "__main__":
    main()
