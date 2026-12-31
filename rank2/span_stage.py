"""Masked SQuAD Explorer v1.1 development staging. Public release files only.

rank2/cpu.sh python3 -B -m rank2.span_stage --fetch
rank2/cpu.sh python3 -B -m rank2.span_stage           # offline

masked() returns (rows, report) in memory. verify() checks the promoted
manifest before returning that same pair. No reference values in either.
The later authorized grade reader can use payload() for the authenticated
raw dev bytes. This module never compares any candidate with a reference.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
from http.client import HTTPException
import json
import os
from pathlib import Path
import tempfile
import time
import urllib.parse
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / ".bench/rank2/span"  # rank2.encode.BASE / "span" without model imports
DATASET = "dataset/dev-v1.1.json"
DEV_PATH = BASE / DATASET
MANIFEST = ROOT / "rank2/evidence/span_stage.json"
EXPECTED_QUESTIONS = 10570
REMOTE = "https://raw.githubusercontent.com/rajpurkar/SQuAD-explorer/"
PINS = {
    "A": "eee5fdbf62f8613a7812b03419e6b29617b74fd1",
    "B": "c5b97cb6d566c56c7c07b6b4d940e5b0eb43a7ad",
    "C": "2ef65803bc33c5ebc0992f8b592364548da2ec51",
}
# Ten prediction maps in the declared order. Pins are (snapshot, bytes, Git blob).
FILES = {
    "dataset/dev-v1.1.json":
        ("A", 4854279, "e9a3f913ad1468ebe105b891334ca7b0bc0e2510"),
    "models/1.1/BERT (ensemble) (Google AI Language).json":
        ("A", 592120, "d4d25dc8f948c27f11f6e7a8472052ad4fa564a9"),
    "models/1.1/Logistic Regression Baseline (Stanford University).json":
        ("A", 595428, "cf2cfc623a623926441d6f9e6b09b98014d7c044"),
    "models/1.1/Match-LSTM with Ans-Ptr (Boundary+Ensemble) (Singapore Management University).json":
        ("A", 539182, "86ac6ed0f9299db40447d054f3d84f95aff848ab"),
    "models/1.1/SLQA+ (ensemble) (Alibaba iDST NLP).json":
        ("A", 529141, "8bc1e404a84d955d970fa67e0e9ca9e5675c7f9f"),
    "models/1.1/r-net+ (ensemble) (Microsoft Research Asia).json":
        ("A", 507986, "0aa028f48a000921c0dbd77f2aec7071c9e324d8"),
    "models/Dynamic Chunk Reader (IBM).json":
        ("B", 510274, "02ea0163d41c5c0023f64d53fbbaf64c023a436a"),
    "models/RaSoR (ensemble) (Google NY).json":
        ("B", 534700, "31a7196d09251e713603de744dba5bbfcaaea608"),
    "models/Co-attention (Allen Institute for Artificial Intelligence and University of Washington).json":
        ("C", 535034, "ffcfe6c0ab70e5b3eb0901e6ff84acfc11121fcd"),
    "models/Span Classifier (Google NYC).json":
        ("C", 536866, "f60e49bdcf95177a17db62b4aff7a524c1a05b33"),
    "models/r-net (Microsoft Research Asia).json":
        ("C", 497465, "5ec726973e421834a1c20be394805feedab9109b"),
}
MAPS = tuple(name for name in FILES if name != DATASET)
SYSTEMS = tuple(Path(name).stem for name in MAPS)


@dataclass(frozen=True)
class Row:
    id: str                  # original question ID
    title: str
    article: int             # zero-based index in the original data array
    paragraph: int           # zero-based index inside that article
    question: str
    context: str
    answers: tuple[str, ...] # raw reader strings in SYSTEMS order
    supported: tuple[bool, ...]


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _canonical(x):
    return json.dumps(x, sort_keys=True, ensure_ascii=True, separators=(",", ":"),
                      allow_nan=False).encode("ascii")


def _digest(body):
    return hashlib.sha256(body).hexdigest()


def _hash(x):
    return _digest(_canonical(x))


def sha(path):
    return _digest(Path(path).read_bytes())


def _distinct(pairs):
    obj = dict(pairs)
    _check(len(obj) == len(pairs), "duplicate JSON key")
    return obj


def _url(name):
    pin = PINS[FILES[name][0]]
    return REMOTE + pin + "/" + urllib.parse.quote(name, safe="/")


def _file_info(name, body):
    pin, size, oid = FILES[name]
    _check(len(body) == size, "pinned byte count mismatch")
    header = b"blob " + str(size).encode("ascii") + b"\0"
    _check(hashlib.sha1(header + body).hexdigest() == oid, "pinned Git blob mismatch")
    return dict(revision=PINS[pin], url=_url(name), bytes=size, git_blob=oid, sha256=_digest(body))


def _location(name, create=False):
    _check(name in FILES, "unknown release file")
    path = BASE / name
    folder = BASE
    for part in ("", *Path(name).parent.parts):
        folder = folder / part
        _check(not folder.is_symlink(), "release cache directory is a symlink")
        if create:
            folder.mkdir(parents=True, mode=0o700, exist_ok=True)
    _check(not path.is_symlink(), "release file is a symlink")
    return path


def _cached(name):
    path = _location(name)
    _check(path.is_file(), "pinned release file unavailable")
    _check(path.stat().st_size == FILES[name][1], "pinned byte count mismatch")
    body = path.read_bytes()
    return body, _file_info(name, body)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise OSError("unexpected redirected release URL")


def _request(name):
    url = _url(name)
    request = urllib.request.Request(url, headers={
        "Accept-Encoding": "identity", "User-Agent": "SQuAD-reader-coverage/1"})
    with urllib.request.build_opener(_NoRedirect()).open(request, timeout=60) as resp:
        _check(resp.status == 200 and resp.geturl() == url, "unexpected public source")
        return resp.read(FILES[name][1]+1)


def _fetch(name):
    """An existing object is checked, never overwritten. Download atomically."""
    target = _location(name, create=True)
    if target.exists():
        return _cached(name)[1]
    for attempt in range(4):
        try:
            body = _request(name)
            info = _file_info(name, body)
            break
        except (OSError, HTTPException, ValueError):
            if attempt == 3:
                raise RuntimeError("failed public release verification for " + name) from None
            time.sleep(2**attempt)
    with tempfile.NamedTemporaryFile("wb", dir=target.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(body)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            try:
                os.link(tmp, target)
            except FileExistsError:
                pass  # accept a concurrent publisher only after full revalidation
            _check(_cached(name)[1] == info, "release publication mismatch")
        finally:
            tmp.unlink(missing_ok=True)
    return info


_REFERENCE, _OFFSET = object(), object()


def _project(pairs):
    """Keep only a structure placeholder for each reference, never its contents."""
    obj = _distinct(pairs)
    if "answer_start" in obj or "text" in obj:
        _check(obj.get("answer_start") is _OFFSET and isinstance(obj.get("text"), str),
               "malformed reference structure")
        return _REFERENCE
    return obj


def _development(raw):
    dev = json.loads(raw, object_pairs_hook=_project, parse_int=lambda token: _OFFSET)
    _check(isinstance(dev, dict) and dev.get("version") in ("1.1", "v1.1")
           and isinstance(dev.get("data"), list), "invalid development release")
    ids, rows, reference_counts = set(), [], Counter()
    paragraphs = 0
    for ai, article in enumerate(dev["data"]):
        title = article["title"]
        _check(isinstance(title, str) and title.strip()
               and isinstance(article["paragraphs"], list), "invalid article")
        for pi, para in enumerate(article["paragraphs"]):
            context = para["context"]
            _check(isinstance(context, str) and context.strip()
                   and isinstance(para["qas"], list), "invalid paragraph")
            paragraphs += 1
            for qa in para["qas"]:
                key, question = qa["id"], qa["question"]
                _check(isinstance(key, str) and key.strip() and key not in ids,
                       "duplicate or missing question ID")
                _check(isinstance(question, str) and question.strip(), "missing question text")
                placeholders = qa.get("answers")
                _check(isinstance(placeholders, list) and placeholders
                       and all(obj is _REFERENCE for obj in placeholders),
                       "missing or malformed reference collection")
                reference_counts[len(placeholders)] += 1
                ids.add(key)
                rows.append((key, title, ai, pi, question, context))
    _check(len(rows) == EXPECTED_QUESTIONS, "wrong development set count")
    info = dict(revision=PINS["A"], split="dev", version=dev["version"],
                fields=["data", "title", "paragraphs", "context", "qas", "id", "question",
                        "answers (structure only)"],
                questions=len(rows), articles=len(dev["data"]), paragraphs=paragraphs,
                titles=len({r[1] for r in rows}), contexts=len({r[5] for r in rows}),
                distinct_questions=len({r[4] for r in rows}), ids=_hash(sorted(ids)),
                reference_counts={str(n): c for n, c in sorted(reference_counts.items())})
    return rows, info


def _prediction(raw):
    result = json.loads(raw, object_pairs_hook=_distinct)
    _check(isinstance(result, dict), "expected a question ID to string map")
    _check(all(isinstance(k, str) and k.strip() and (v is None or isinstance(v, str))
               for k, v in result.items()), "invalid prediction map entry")
    return result


def _hist(values):
    return {str(k): v for k, v in sorted(Counter(values).items())}


def _join(raw, maps, metric):
    """Align exactly by ID. A present empty string counts as a recorded response."""
    ids = {row[0] for row in raw}
    _check(len(ids) == len(raw) and len(maps) == len(SYSTEMS) == len(set(SYSTEMS)) == 10,
           "invalid question or reader roster")
    mask = {i: tuple(table.get(i) is not None for table in maps) for i in ids}
    aligned = sorted(i for i in ids if all(mask[i]))
    _check(aligned, "no complete questions")
    readers = {}
    for name, path, pred in zip(SYSTEMS, MAPS, maps):
        keys = pred.keys()
        included = ids & keys
        usable = [pred[k] for k in included if pred[k] is not None]
        pairs = [(i, pred[i]) for i in aligned]
        readers[name] = dict(file=path, entries=len(pred), extra_ids=len(keys-ids),
                             overlap_ids=len(included), missing_ids=len(ids-keys),
                             null_on_overlap=len(included)-len(usable),
                             missing_slots=len(ids)-len(usable), recorded=len(usable),
                             blanks=sum(not s.strip() for s in usable),
                             aligned_sha256=_hash(pairs))
    _check(len({v["aligned_sha256"] for v in readers.values()}) == len(SYSTEMS),
           "aligned prediction maps are not all distinct")
    output = []
    for row in raw:
        i = row[0]
        if all(mask[i]):
            candidates = tuple(table[i] for table in maps)
            supported = tuple(metric.supported(value, row[5]) for value in candidates)
            _check(all(type(v) is bool for v in supported), "invalid containment mask")
            output.append(Row(*row, candidates, supported))
    rows = tuple(output)
    _check(len(rows) == len(aligned), "common support mismatch")
    normalized = [tuple(metric.normalize(value) for value in r.answers) for r in rows]
    for j, reader in enumerate(SYSTEMS):
        readers[reader].update(aligned_blanks=sum(not row.answers[j].strip() for row in rows),
                               normalized_empty=sum(not values[j] for values in normalized),
                               supported=sum(row.supported[j] for row in rows))
    common = dict(
        questions=len(rows), excluded=len(ids)-len(rows), slots=len(rows)*len(SYSTEMS),
        articles=len({r.article for r in rows}), titles=len({r.title for r in rows}),
        paragraphs=len({(r.article, r.paragraph) for r in rows}),
        contexts=len({r.context for r in rows}), distinct_questions=len({r.question for r in rows}),
        repeated_question_context=len(rows)-len({(r.context, r.question) for r in rows}),
        blank_slots=sum(v["aligned_blanks"] for v in readers.values()),
        blank_questions=sum(any(not a.strip() for a in r.answers) for r in rows),
        normalized_empty_slots=sum(v["normalized_empty"] for v in readers.values()),
        supported_slots=sum(v["supported"] for v in readers.values()),
        supported_per_question=_hist(sum(r.supported) for r in rows),
        distinct_raw_per_question=_hist(len(set(r.answers)) for r in rows),
        distinct_normalized_per_question=_hist(len(set(a)) for a in normalized),
        ids=_hash(aligned),
        row_order=_hash([(r.id, r.article, r.paragraph) for r in rows]),
        text=_hash([(r.title, r.context, r.question) for r in rows]),
        slots_digest=_hash([r.answers for r in rows]),
        support_digest=_hash([r.supported for r in rows]))
    coverage = dict(recorded_per_question=_hist(sum(v) for v in mask.values()),
                    missing_slots=sum(v["missing_slots"] for v in readers.values()),
                    mask_sha256=_hash(sorted(mask.items())))
    _check(common["questions"] == coverage["recorded_per_question"]["10"],
           "inconsistent coverage")
    return rows, dict(systems=list(SYSTEMS), readers=readers, coverage=coverage, aligned=common)


def _code(metric):
    return dict(stage=sha(Path(__file__)), metric=sha(Path(metric.__file__)))


def masked():
    """Offline integrity-checked mask construction. No download or grade lookup."""
    from rank2 import span_metric as metric

    files = {}
    def read(name):
        body, files[name] = _cached(name)
        return body

    questions, dataset = _development(read(DATASET))
    maps = [_prediction(read(name)) for name in MAPS]
    rows, info = _join(questions, maps, metric)
    return rows, dict(code=_code(metric), pins=dict(PINS), files=files, dataset=dataset, **info)


def _published():
    from rank2 import span_metric as metric

    doc = json.loads(MANIFEST.read_bytes(), object_pairs_hook=_distinct)
    _check(set(doc) == {"job", "design", "checksum"} and isinstance(doc["job"], str)
           and doc["job"] and _hash(doc["design"]) == doc["checksum"],
           "invalid promoted report checksum")
    report = doc["design"]
    _check(report["code"] == _code(metric) and report["systems"] == list(SYSTEMS)
           and report["pins"] == PINS and set(report["files"]) == set(FILES),
           "stale masked enrollment")
    return report


def verify():
    """Require the independently reconstructed design to match promotion."""
    expected = _published()
    rows, report = masked()
    _check(report == expected, "promoted masked enrollment mismatch")
    return rows, report


def payload(name=DATASET):
    """Authenticated raw bytes for the later separately gated grade reader."""
    expected = _published()
    body, info = _cached(name)
    _check(info == expected["files"][name], "raw object mismatch with promotion")
    return body


def _save(report):
    doc = dict(job=os.environ["SLURM_JOB_ID"], design=report, checksum=_hash(report))
    output = Path(os.environ["RANK_PRIVATE"]) / MANIFEST.name
    temp = output.with_suffix(".tmp")
    temp.write_text(json.dumps(doc, allow_nan=False, indent=2)+"\n", encoding="utf-8")
    copied = json.loads(temp.read_bytes(), object_pairs_hook=_distinct)
    _check(copied == doc and _hash(copied["design"]) == doc["checksum"],
           "serialization check failed")
    temp.replace(output)
    return doc["checksum"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true")
    flags = parser.parse_args()
    if flags.fetch:
        for name in FILES:
            info = _fetch(name)
            print("verified", name, info["bytes"], info["sha256"], flush=True)
    rows, report = masked()
    checksum = _save(report)
    q = report["aligned"]
    print("PASS", len(SYSTEMS), "readers", len(rows), "questions", q["articles"],
          "articles", q["paragraphs"], "paragraphs", q["blank_slots"], "blank slots",
          q["supported_slots"], "supported slots", checksum, flush=True)


if __name__ == "__main__":
    main()
