"""Fresh development enrollment and reference checks. Never export test stems."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
from tiebench import sha256_file, hx
from . import NEW, RUN, ROOT
from .math_data import boxed, numeric, SOURCE, DIGEST

WORK = NEW / "award"
OUT = RUN / "award"
LOCK = ROOT / "prereg/v4_outstanding_dev.md"


def read(path):
    return json.loads(path.read_bytes())


def store(p, data):
    from tempfile import NamedTemporaryFile

    p.parent.mkdir(parents=True, exist_ok=True)
    buf = (json.dumps(data, ensure_ascii=False, sort_keys=True) + "\n").encode()
    if not p.exists():
        with NamedTemporaryFile(dir=p.parent, delete=False) as f:
            f.write(buf)
        try:
            os.link(f.name, p)
        finally:
            Path(f.name).unlink()
    if p.read_bytes() != buf:
        raise RuntimeError(f"collision {p.name}")
    return sha256_file(p)


def registry(dataset):
    from .recognition_registry import REG

    enrollment = read(ROOT / "results/v4/recognition-2/enrollment.json")
    assert sha256_file(REG / "map.json") == enrollment["registry"]
    return {
        r["index"]: r
        for r in read(REG / "map.json")
        if r["domain"] == dataset and r["split"] == "train"
    }


def allowed(r):
    return not (
        r["dev"] or r["prior"] or any(x.endswith("-test") for x in r["membership"])
    )


def release(domain, items, keys, summary):
    public = WORK / "worker" / (domain + ".json")
    private = WORK / "restricted" / (domain + ".json")
    assert len(items) == len(keys) == len({r["id"] for r in items})
    report = dict(
        domain=domain,
        groups=len(items),
        summary=summary,
        plan=sha256_file(LOCK),
        source=sha256_file(Path(__file__)),
        workers=store(public, items),
        keys=store(private, keys),
    )
    store(WORK / (domain + ".json"), report)
    print(json.dumps(report, indent=2), flush=True)


def enroll():
    from .recognition_registry import records
    from .recognition_inputs import PRIVATE

    index = registry("MATH")
    f = PRIVATE / "math-future-groups.json"
    assert (
        sha256_file(f)
        == read(ROOT / "results/v4/recognition-2/enrollment.json")["protected_sha256"]
    )
    assert sha256_file(SOURCE) == DIGEST
    allowed_groups = set(read(f)["unallocated"])
    assert len(allowed_groups) == 1452 and not allowed_groups.intersection(
        read(f)["confirmation_train"]
    )
    seen = {}
    for i, r in enumerate(records(SOURCE)):
        m = index[str(i)]
        group = m["group"]
        if group not in allowed_groups or group in seen:
            continue
        assert allowed(m)
        q = r["problem"].strip()
        y = numeric(boxed(r["solution"]))
        if (
            not q
            or y is None
            or "[asy]" in q
            or "\\includegraphics" in q
            or len(q) > 1800
        ):
            continue
        seen[group] = (q, y)
    assert set(seen) == allowed_groups
    items = []
    keys = {}
    for i, g in enumerate(sorted(seen, key=lambda g: hx(["award-v1", "math", g]))):
        q, y = seen[g]
        ident = hx(["award-math", g])
        items.append(dict(id=ident, question=q, part="train" if i < 650 else "screen"))
        keys[ident] = y
    release(
        "math",
        items,
        keys,
        dict(
            parts=Counter(r["part"] for r in items), input=DIGEST, order=hx(list(keys))
        ),
    )


def code():
    from .recognition_code_check import check
    from . import recognition_code_screen as s
    from .recognition_code import fixtures

    fixtures()
    index = registry("APPS")
    f = s.path("APPS", "train.jsonl")
    assert sha256_file(f) == read(s.PRIVATE / "sources.json")["APPS/train.jsonl"]
    fresh = {}
    for row in s.records(f):
        m = index[str(row["id"])]
        if not allowed(m):
            continue
        ex = s.candidate(row)
        if not isinstance(ex, str):
            fresh.setdefault(m["group"], (row["question"], ex))
    groups = sorted(fresh, key=lambda g: hx([s.KEY, "data", "APPS", "train", g]))
    assert (
        len(groups) == 227
        and hx(groups[:128]) == read(s.REG / "code_screen_lines.json")["first_128"]
    )
    groups = groups[32:]
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(check, [fresh[g][1] for g in groups]))
    items = []
    keys = {}
    for g, res in zip(groups, results, strict=True):
        if not res["first_pass"]:
            continue
        q, (cases, _) = fresh[g]
        ident = hx(["award-apps", g])
        items.append(dict(id=ident, question=q, part="code-dev"))
        keys[ident] = cases
    release(
        "code",
        items,
        keys,
        dict(
            attempted=len(groups),
            excluded_calibration=32,
            verified=len(items),
            first_reference=Counter(str(r["first_pass"]) for r in results),
            attempts=Counter(x for r in results for x in r["statuses"]),
            support=Counter(str(min(10, len(c))) for c in keys.values()),
        ),
    )


def load(domain, private=False):
    receipt = read(WORK / (domain + ".json"))
    assert receipt["source"] == sha256_file(Path(__file__)) and receipt[
        "plan"
    ] == sha256_file(LOCK)
    f = WORK / ("restricted" if private else "worker") / (domain + ".json")
    assert sha256_file(f) == receipt["keys" if private else "workers"]
    return read(f)


if __name__ == "__main__":
    os.umask(0o077)
    assert os.environ["SLURM_JOB_PARTITION"] == "ice-cpu"
    {"math": enroll, "code": code}[sys.argv[1]]()
