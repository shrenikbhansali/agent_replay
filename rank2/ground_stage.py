"""Stage RAGTruth QA without decoding judgments or retaining mixed-task files.

Run in a fresh private job with python -m rank2.ground_stage --fetch.
Promote only ground_stage.json to rank2/evidence/ after the structural audit.
read() verifies that manifest and returns private QA rows in source-ID order.
No score, label or quality reader is provided here.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import unicodedata
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / ".bench/rank2"
MANIFEST = ROOT / "rank2/evidence/ground_stage.json"
PROJECTION = "ground_qa.jsonl"
REVISION = "c103204b9ce28d6bbad859304bf30de72b8ed8fe"
URL = f"https://raw.githubusercontent.com/ParticleMedia/RAGTruth/{REVISION}/dataset/"
PINS = {
    "source_info.jsonl": (15117971, "119277774009f110aa58596b93f9512f62594a89"),
    "response.jsonl": (21458735, "f9ae5913fb9976684f3e13be3cd3465062db54cc"),
}
MODELS = ("gpt-3.5-turbo-0613", "gpt-4-0613", "llama-2-13b-chat",
          "llama-2-70b-chat", "llama-2-7b-chat", "mistral-7b-instruct")
N_QA, N_TEST = 989, 150
ABSTENTION = "Unable to answer based on given passages."
_COLUMNS = {"source_id", "question", "passage", "passages", "answers", "response_ids", "split"}


class StageError(ValueError):
    """Only fixed diagnostic strings can reach the job log."""


def _check(ok, reason):
    if not ok:
        raise StageError(reason)


def _private_call(fn):
    # Raise outside the except block so JSONDecodeError.doc, lines, filenames
    # and HTTP exception contents cannot appear in chained error messages.
    try:
        return fn()
    except StageError as exc:
        reason = str(exc)
    except Exception:
        reason = "invalid private input, archive format or I/O"
    raise StageError(reason) from None


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _canonical(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _fetch(name):
    n, _ = PINS[name]
    request = urllib.request.Request(URL + name, headers={
        "User-Agent": "ground-qa-structure/1", "Accept-Encoding": "identity"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                _check(response.status == 200 and response.geturl() == URL + name,
                       "unexpected archive endpoint")
                data = response.read(n + 1)
            if len(data) < n:
                raise OSError
            return data
        except OSError:
            if attempt == 3:
                raise StageError("pinned archive download failed") from None
            time.sleep(2 ** attempt)


def _verify(name, data):
    n, blob = PINS[name]
    _check(len(data) == n, "pinned byte count mismatch")
    h = hashlib.sha1(f"blob {n}\0".encode(), usedforsecurity=False)
    h.update(data)
    _check(h.hexdigest() == blob, "pinned Git blob mismatch")
    return dict(bytes=n, git_blob=blob, sha256=_sha(data))


# Index only top-level JSON value boundaries. Unknown values including every
# annotation are skipped lexically, even when nested or containing escaped
# quotes and delimiters. Only selected fields cross into json.loads.
_SPACE = re.compile(r"[ \t\r\n]*")
_STRING = re.compile(r'"(?:[^"\\\x00-\x1f]|\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4}))*"')
_ATOM = re.compile(r"(?:true|false|null|-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)")


def _skip(s, i, index=None):
    """Skip a JSON value. With index, require an object and save its field ranges."""
    obj = s[i] == "{"
    _check(index is None or obj, "expected JSON object")
    if not obj and s[i] != "[":
        token = (_STRING if s[i] == '"' else _ATOM).match(s, i)
        _check(token is not None, "invalid JSON scalar")
        return token.end()
    close = "}" if obj else "]"
    i = _SPACE.match(s, i + 1).end()
    if s[i] == close:
        return i + 1
    while True:
        if obj:
            key = _STRING.match(s, i)
            _check(key is not None, "invalid JSON field")
            i = _SPACE.match(s, key.end()).end()
            _check(s[i] == ":", "invalid JSON field separator")
            i = _SPACE.match(s, i + 1).end()
        end = _skip(s, i)
        if index is not None:
            k = json.loads(key.group())
            _check(k not in index, "duplicate JSON field")
            index[k] = (i, end)
        i = _SPACE.match(s, end).end()
        if s[i] == close:
            return i + 1
        _check(s[i] == ",", "invalid JSON container")
        i = _SPACE.match(s, i + 1).end()


def _index(s):
    keys = {}
    i = _skip(s, _SPACE.match(s).end(), keys)
    _check(_SPACE.match(s, i).end() == len(s), "trailing JSON data")
    return keys


def _fields(s, keys, names):
    _check(all(k in keys for k in names), "missing projected field")
    return [json.loads(s[slice(*keys[k])]) for k in names]


def _lines(data):
    # Split at LF only. Unicode line separators inside strings remain intact.
    for b in data.split(b"\n"):
        if b.strip():
            s = b.decode("utf-8")
            yield s, _index(s)


def _norm(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _id(x):
    _check(type(x) in (str, int) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}", str(x)),
           "invalid identifier")
    return str(x)


def _sort_id(s):
    return (0, int(s), s) if s.isdecimal() else (1, 0, s)


def _text(s, blank=False):
    _check(type(s) is str and (blank or s.strip()) and
           _norm(s) not in {"[redacted]", "<redacted>", "{redacted}"},
           "missing or redacted text")
    s.encode("utf-8")
    return s


_NAMED = re.compile(r"(?im)(?<!\S)(?:passage|document|doc)[ \t#_-]*"
                    r"[\[(]?([0-9]+)[\])]?[ \t]*[.:\-][ \t]*")
_NUMBERED = re.compile(r"(?m)^[ \t]*[\[(]?([0-9]+)[\]).:][ \t]+")


def _pack(value):
    if type(value) is list:
        parts = [_text(x) for x in value]
        packed, kind = "\n".join(parts), "array"
    else:
        packed = _text(value)
        for kind, rx in (("named", _NAMED), ("numbered", _NUMBERED)):
            markers = list(rx.finditer(packed))
            if not markers or packed[:markers[0].start()].strip():
                continue
            _check([m[1] for m in markers] in (["1", "2", "3"], ["0", "1", "2"]),
                   "ambiguous three-passage numbering")
            ends = [m.start() for m in markers[1:]] + [len(packed)]
            parts = [packed[m.end():end].strip() for m, end in zip(markers, ends)]
            break
        else:
            parts = re.split(r"\r?\n[ \t]*\r?\n+", packed.strip())
            kind = "paragraphs"
            if len(parts) != 3:
                parts = [p.strip() for p in packed.split("\n") if p.strip()]
                kind = "lines"
    _check(len(parts) == 3, "unresolved three-passage layout")
    return packed, [_text(p) for p in parts], kind


def _sources(data):
    sources, forms = {}, set()
    layout, template = Counter(), Counter()
    for line, keys in _lines(data):
        if _fields(line, keys, ("task_type",))[0] != "QA":
            continue
        sid, origin, prompt = _fields(line, keys, ("source_id", "source", "prompt"))
        sid = _id(sid)
        _check(sid not in sources, "duplicate QA source")
        _check("source_info" in keys, "missing QA content")
        nested = line[slice(*keys["source_info"])]
        question, raw = _fields(nested, _index(nested), ("question", "passages"))
        q = _text(question)
        packed, parts, kind = _pack(raw)
        layout[kind] += 1
        p = _text(prompt)
        norm = _norm(p)
        for flag, present in (
            ("ms_marco_origin", re.sub("[^a-z]", "", _norm(_text(origin))) == "msmarco"),
            ("literal_question", q in p), ("literal_pack", packed in p),
            ("all_parts_normalized", all(_norm(t) in norm for t in parts)),
            ("abstention_instruction", _norm(ABSTENTION) in norm),
            ("inst_wrapper", "[INST]" in p or "[/INST]" in p),
        ):
            template[flag] += int(present)
        forms.add(_sha(_norm(p.replace(packed, "<pack>").replace(q, "<question>")).encode()))
        sources[sid] = dict(source_id=sid, question=q, passage=packed, passages=parts)
    _check(len(sources) == N_QA, "unexpected QA source count")
    return sources, dict(layout=dict(layout), prompt_counts=dict(template),
                         distinct_normalized_templates=len(forms))


def _responses(data, sources):
    slots = {sid: {} for sid in sources}
    literals, temperatures = {}, {m: [] for m in MODELS}
    for line, keys in _lines(data):
        sid = _id(_fields(line, keys, ("source_id",))[0])
        if sid not in sources:
            continue
        rid, name, split, response, temp = _fields(
            line, keys, ("id", "model", "split", "response", "temperature"))
        _check(type(name) is str and name.isascii() and name.lower() in MODELS,
               "undeclared QA generator")
        model = name.lower()
        _check(literals.setdefault(model, name) == name, "inconsistent generator spelling")
        _check(model not in slots[sid], "duplicate QA generator")
        _check(split in ("test", "train"), "undeclared split")
        _check(type(temp) in (int, float) and math.isfinite(temp) and temp >= 0,
               "invalid temperature declaration")
        temperatures[model].append(temp)
        slots[sid][model] = (_id(rid), split, _text(response, blank=True))
    rows = []
    for sid in sorted(sources, key=_sort_id):
        group = slots[sid]
        _check(set(group) == set(MODELS), "incomplete QA roster")
        ids, splits, answers = zip(*(group[m] for m in MODELS))
        _check(len(set(splits)) == 1, "inconsistent within-source split")
        rows.append(dict(**sources[sid], split=splits[0], response_ids=list(ids), answers=list(answers)))
    return rows, dict(literal_ids=[literals[m] for m in MODELS], temperatures={
        m: dict(distinct=len(set(ts)), zero=ts.count(0)) for m, ts in temperatures.items()})


def _stats(rows):
    _check(len(rows) == N_QA, "projection count mismatch")
    ids, splits, blank, distinct = set(), Counter(), Counter(), Counter()
    questions, packs, parts = set(), set(), Counter()
    prior = None
    for row in rows:
        _check(set(row) == _COLUMNS, "unexpected projection schema")
        key = _sort_id(_id(row["source_id"]))
        _check(prior is None or prior < key, "invalid projection ordering")
        prior = key
        _check(row["split"] in ("train", "test"), "unknown split")
        splits[row["split"]] += 1
        questions.add(_norm(_text(row["question"])))
        packs.add(_norm(_text(row["passage"])))
        _check(type(row["passages"]) is list and len(row["passages"]) == 3,
               "invalid passage projection")
        parts.update(_norm(_text(x)) for x in row["passages"])
        _check(all(type(row[k]) is list and len(row[k]) == len(MODELS)
                   for k in ("answers", "response_ids")), "wrong roster width")
        distinct[str(len(set(row["answers"])))] += 1
        for m, rid, a in zip(MODELS, row["response_ids"], row["answers"]):
            rid = _id(rid)
            _check(rid not in ids, "duplicate QA response ID")
            ids.add(rid)
            blank[m] += int(not _text(a, blank=True).strip())
    _check(splits["test"] == N_TEST, "unexpected original QA split size")
    return dict(rows=len(rows), slots=len(ids), split=dict(splits), blanks=sum(blank.values()),
                blanks_by_model=dict(blank), distinct_answers_per_row=dict(distinct),
                distinct_questions=len(questions), distinct_packs=len(packs),
                distinct_passages=len(parts), maximum_passage_occurrences=max(parts.values()))


def _directory(job):
    _check(type(job) is str and re.fullmatch(r"[0-9]+", job), "invalid job ID")
    path = BASE / job
    _check(path.is_dir() and not path.is_symlink() and path.stat().st_uid == os.getuid()
           and not (path.stat().st_mode & 0o077), "expected private job directory")
    return path


def _write(path, data):
    with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    _check(path.read_bytes() == data, "private write verification failed")


def _stage():
    job = os.environ["SLURM_JOB_ID"]
    out = _directory(job)
    _check(Path(os.environ["RANK_PRIVATE"]).resolve() == out.resolve(), "wrong private directory")
    _check(not (out / MANIFEST.name).exists() and not (out / PROJECTION).exists(),
           "stage files already exist")
    raw = {}
    for name in PINS:
        data = _fetch(name)
        raw[name] = _verify(name, data)
        if name == "source_info.jsonl":
            sources, inputs = _sources(data)
        else:
            rows, generators = _responses(data, sources)
        del data
    stats = _stats(rows)
    data = b"".join(_canonical(x) + b"\n" for x in rows)
    report = dict(job=job, code=_sha(Path(__file__).read_bytes()), revision=REVISION,
                  raw=raw, systems=list(MODELS), inputs=inputs, generators=generators,
                  stats=stats, projection=dict(file=PROJECTION, bytes=len(data), sha256=_sha(data)))
    _write(out / PROJECTION, data)
    _write(out / MANIFEST.name, json.dumps(report, indent=2, sort_keys=True).encode() + b"\n")
    return report


def stage():
    """Fetch a pinned source and response file in memory and stage only masked QA."""
    return _private_call(_stage)


def _read():
    _check(MANIFEST.is_file() and not MANIFEST.is_symlink(), "missing promoted report")
    report = json.loads(MANIFEST.read_bytes())
    _check(report["revision"] == REVISION and report["code"] == _sha(Path(__file__).read_bytes())
           and report["systems"] == list(MODELS), "code or revision mismatch")
    for name, (n, blob) in PINS.items():
        record = report["raw"][name]
        _check(record["bytes"] == n and record["git_blob"] == blob
               and re.fullmatch("[0-9a-f]{64}", record["sha256"]), "raw pin mismatch")
    directory = _directory(report["job"])
    original = directory / MANIFEST.name
    if original.exists():
        _check(not original.is_symlink() and json.loads(original.read_bytes()) == report,
               "promoted report differs from original")
    path = directory / PROJECTION
    _check(path.is_file() and not path.is_symlink() and not (path.stat().st_mode & 0o077),
           "missing or insecure projection")
    data = path.read_bytes()
    _check(report["projection"] == dict(file=PROJECTION, bytes=len(data), sha256=_sha(data)),
           "projection checksum mismatch")
    rows = [json.loads(b) for b in data.split(b"\n") if b]
    _check(report["stats"] == _stats(rows), "projection metadata mismatch")
    return rows


def read():
    """Return verified masked QA rows after manual promotion. Never fetch.

    Decimal source IDs sort numerically. answers and response_ids are in
    MODELS order. passage keeps the source pack intact (LF-joins a list),
    and passages contains three extracted texts for checking shared sources.
    """
    return _private_call(_read)


if __name__ == "__main__":
    if sys.argv[1:] != ["--fetch"]:
        raise SystemExit("Usage: python -m rank2.ground_stage --fetch")
    try:
        result = stage()
    except StageError as error:
        raise SystemExit(f"RAGTruth QA stage failed: {error}") from None
    print("PASS RAGTruth QA", result["stats"]["rows"], result["stats"]["slots"])
