"""Create a numeric MATH train panel independent of the selector training texts.

Only development uses this input. Prior studies used MATH train. No official
evaluation items are accessed. Do not evaluate imperative text or parse Python.
"""

from collections import Counter, defaultdict
from decimal import Decimal
from fractions import Fraction
import re
from tiebench import hx, load_json, save_json, sha256_file
from . import ORAL, NEW, REPORT

SOURCE = NEW / "math/train.parquet"
REVISION = "0530c78699ea5e8eb5530600900e1f328b48acad"
DIGEST = "eca6e667f4305dd5e5ba09b4fd55e7f3174a0fbe361cdfd4c44758b593a76933"
PANEL = NEW / "math/development.json"


def boxed(s):
    # No unclosed boxes, even if generation hit the length cap.
    found = list(re.finditer(r"\\(?:boxed|fbox)\s*\{", s))
    if not found:
        return ""
    i = found[-1].end()
    depth = 1
    for j, c in enumerate(s[i:], i):
        depth += int(c == "{") - int(c == "}")
        if not depth:
            return s[i:j].strip()
    return ""


def numeric(s):
    # Exact finite base-ten values and simple rationals only.
    # No expressions, percentages, units, ordered pairs or symbols.
    if not isinstance(s, str) or len(s) > 120:
        return None
    s = s.strip().replace("−", "-").replace("\\tfrac", "\\frac").replace("\\dfrac", "\\frac")
    s = re.sub(r"\s+", "", s)
    if re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", s):
        s = s.replace(",", "")
    if re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)", s):
        return str(Fraction(Decimal(s)))
    m = re.fullmatch(r"([+-]?)\\frac\{([+-]?\d+)\}\{([+-]?\d+)\}", s)
    if not m:
        m = re.fullmatch(r"([+-]?)(\d+)/(\d+)", s)
    if m and int(m[3]) != 0:
        return str(Fraction((-1 if m[1] == "-" else 1) * int(m[2]), int(m[3])))
    return None


def normalize(s):
    return re.sub("[^0-9a-z]+", "", s.casefold())


def signature(s):
    # Short questions of the same type must agree in at least 80% of
    # character 6-grams by Jaccard. Exclude exact matches unconditionally.
    return {s[i : i + 6] for i in range(len(s) - 5)}


def prep():
    import pyarrow.parquet as pq
    from exp1318_e16_genselect_perm import _extract_problem_stem

    assert sha256_file(SOURCE) == DIGEST
    data = pq.read_table(SOURCE).to_pylist()
    assert len(data) == 7500
    released = ORAL / "e16_genselect_perm"
    sources = {}
    seen = set()
    for k in ("train", "test_uniq", "test_ties"):
        path = released / (k + ".json")
        sources[path.name] = sha256_file(path)
        seen.update(normalize(r["stem"]) for r in load_json(path))
    n_fit = len(seen)
    # Scan all three local source shards. Retain only unique question keys.
    for file in sorted((ORAL / "openmath_genselect").glob("*.parquet")):
        sources[file.name] = sha256_file(file)
        for batch in pq.ParquetFile(file).iter_batches(2048, columns=["problem"]):
            seen.update(normalize(_extract_problem_stem(s)) for s in batch.column(0).to_pylist() if s)
    index = defaultdict(list)
    lens = []

    def add(s):
        grams = signature(s)
        j = len(lens)
        lens.append(len(grams))
        for g in grams:
            index[g].append(j)

    def similar(s):
        grams = signature(s)
        if not grams:
            return False
        cand = Counter(j for g in grams for j in index.get(g, []))
        return any(9 * n >= 4 * (len(grams) + lens[j]) for j, n in cand.items())

    for s in sorted(seen):
        add(s)
    n_source = len(seen)
    keep = []
    reasons = Counter()
    for j, r in sorted(enumerate(data), key=lambda t: hx(["math-v4-1404", t[1]["problem"]])):
        gold = numeric(boxed(r["solution"]))
        text = r["problem"].strip()
        form = normalize(text)
        if gold is None:
            reasons["other_gold"] += 1
            continue
        if "[asy]" in text or "\\includegraphics" in text:
            reasons["diagram"] += 1
            continue
        if not (16 <= len(form) and len(text) <= 1800):
            reasons["length"] += 1
            continue
        if form in seen:
            reasons["duplicate"] += 1
            continue
        if similar(form):
            reasons["near"] += 1
            continue
        add(form)
        seen.add(form)
        keep.append(
            dict(
                id=str(j),
                question=text,
                gold=gold,
                subject=r["type"],
                level=r["level"],
                cluster=hx(["math-item", form]),
            )
        )
    print("numeric distinct MATH", len(keep), "filters", dict(reasons))
    assert len(keep) >= 640 and sum(reasons.values()) + len(keep) == 7500
    # The remaining eligible cases are unused, with no claim of a novel reserve.
    rows = keep[:640]
    digest = save_json(PANEL, rows, privacy_check=False, overwrite=True)
    meta = dict(
        n=len(rows),
        available=len(keep),
        revision=REVISION,
        sha=DIGEST,
        checks=sources,
        overlap_keys=n_source,
        v3_sample_keys=n_fit,
        filters=dict(reasons),
        panel=digest,
        levels=dict(Counter(r["level"] for r in rows)),
        subjects=dict(Counter(r["subject"] for r in rows)),
    )
    save_json(REPORT / "math_development.json", meta, overwrite=True)
    print(meta["levels"], meta["subjects"], digest)


def load():
    assert sha256_file(PANEL) == load_json(REPORT / "math_development.json")["panel"]
    return load_json(PANEL)


if __name__ == "__main__":
    prep()
