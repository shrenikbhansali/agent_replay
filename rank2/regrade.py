"""Exact scalar regrading of fixed GSM8K and College Math pools, with abstention.

No model code is run. The alternate parser sees only a reference and a response.
A separate reporting pass can reuse the locked tournament's policy frequencies.
"""
import argparse
from collections import Counter
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import re

import numpy as np

from rank2.utility import utility

VERSION = "terminal-scalar-v1"
TASKS = ("gsm", "college_math")
METHODS = ("halveearly", "halvepair")
UNKNOWN = -1
BOX = re.compile(r"\\(?:boxed|fbox)\b")
DECL = re.compile(r"####|\b(?:(?:the|my)\s+)?(?:final\s+)?answer\s*(?:is\b\s*:?|:)", re.I)
NEG = re.compile(r"\b(?:not|never|isn't|incorrect|wrong|perhaps|unless|maybe|if|guess|approx"
                 r"|approximately|about|roughly|rounded|rounding|assuming)\b", re.I)
INT = r"(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)"
VALUE = re.compile(rf"([+-]?)\s*({INT}(?:\.[0-9]+)?|\.[0-9]+)(?:\s*/\s*([0-9]+))?")
TEX = re.compile(r"([+-]?)\s*\\[dt]?frac\s*\{\s*([+-]?[0-9]+)\s*\}\s*\{\s*([0-9]+)\s*\}")
WRAPS = (("**", "**"), ("$$", "$$"), ("$", "$"), (r"\(", r"\)"), (r"\[", r"\]"))


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def scalar(raw, *, comma=False):
    """Parse only a bounded scalar literal. Every accepted value is a Fraction."""
    if not isinstance(raw, str) or not raw or len(raw) > 256:
        return None
    s = raw.strip().replace("−", "-")
    stop = False
    boxed = False
    seen = set()
    for _ in range(6):
        if not stop and s.endswith("."):
            stop = True
            s = s[:-1].strip()
        m = BOX.match(s)
        if m and not boxed:
            boxed = True
            rest = s[m.end():].strip()
            if not (rest.startswith("{") and rest.endswith("}")):
                return None
            s = rest[1:-1].strip()
            continue
        matched = next(((l, r) for l, r in WRAPS if s.startswith(l)), None)
        if not matched:
            break
        l, r = matched
        kind = "markdown" if l == "**" else "math"
        if kind in seen or not s.endswith(r) or len(s) < len(l) + len(r):
            return None
        seen.add(kind)
        s = s[len(l):-len(r)].strip()
    if comma:
        s = s.replace("{,}", ",")
    elif "," in s:
        return None
    tex = TEX.fullmatch(s)
    if tex:
        sign, num, den = tex.groups()
        if sign and num[0] in "+-":
            return None
        return Fraction(int(sign + num), int(den)) if int(den) else None
    m = VALUE.fullmatch(s)
    if not m:
        return None
    sign, num, den = m.groups()
    num = num.replace(",", "")
    if den is not None:
        if "." in num or not int(den):
            return None
        return Fraction(int(sign + num), int(den))
    # Construct from digits. No arithmetic expressions, exponent syntax or floats.
    whole, _, decimals = num.partition(".")
    return Fraction(int(sign + (whole or "0") + decimals), 10 ** len(decimals))


def terminal(text, *, comma=False):
    """Accept a unique terminal declaration, or a scalar-only response."""
    if not isinstance(text, str) or not text.strip() or len(text) > 262144:
        return None, "empty_or_long"
    if "\x00" in text or "\x60\x60\x60" in text:
        return None, "unsupported_format"
    marks = list(DECL.finditer(text))
    boxes = list(BOX.finditer(text))
    if len(marks) > 1 or len(boxes) > 1:
        return None, "multiple_markers"
    if marks:
        m = marks[0]
        if boxes and boxes[0].start() < m.end():
            return None, "multiple_markers"
        before, body = text[:m.start()], text[m.end():]
        kind = "hash" if m[0] == "####" else "phrase"
    elif boxes:
        j = boxes[0].start()
        # Include immediately enclosing math or bold delimiters in the parse.
        for _ in range(2):
            prefix = text[:j].rstrip()
            opening = next((l for l, _ in WRAPS if prefix.endswith(l)), None)
            if not opening:
                break
            j = len(prefix) - len(opening)
        before, body, kind = text[:j], text[j:], "box"
    else:
        before, body, kind = "", text, "standalone"
    prefix = before.rstrip()
    last = re.split(r"[.!?\n]", prefix[-180:])[-1]
    operator = r"(?:[+\-−*/^=<>%$\\({±×÷≠≈~≤≥]|\\(?:pm|mp|times|div|cdot|approx|ne|leq|geq))$"
    if (NEG.search(last) or re.search(operator, prefix)
            or (kind == "box" and prefix[-1:].isdigit())):
        return None, "ambiguous_context"
    if prefix and not before[-1].isspace() and prefix[-1] not in ",:;.!?":
        return None, "ambiguous_context"
    v = scalar(body, comma=comma)
    return (v, kind) if v is not None else (None, "unsupported_terminal")


def close(a, b):
    """Abstain on a tolerance boundary or a possible finite-decimal rounding."""
    distance = abs(a - b)
    if distance <= max(1, abs(a), abs(b)) / Fraction(10000):
        return True
    for x in (a, b):
        # For a terminating fraction use the fewest necessary decimal places.
        # This conservatively includes rational forms and trailing zero cases.
        if x.denominator == 1:
            continue
        remainder, digits = x.denominator, 0
        while (factor := math.gcd(remainder, 10)) > 1:
            remainder //= factor
            digits += 1
        if remainder == 1 and distance <= Fraction(1, 2 * 10 ** digits):
            return True
    return False


def grade(response, gold, *, comma=False):
    """Unknown grades are distinct from negative grades."""
    if gold is None:
        return UNKNOWN, "unsupported_gold"
    pred, kind = terminal(response, comma=comma)
    if pred is None:
        return UNKNOWN, kind
    if pred == gold:
        return 1, kind
    # Near matches and factor-of-100 changes are ambiguous under other graders.
    # Never upgrade an answer merely because it is close to the reference.
    if close(pred, gold):
        return UNKNOWN, "near_match"
    if close(pred * 100, gold) or close(gold * 100, pred):
        return UNKNOWN, "percent_scale"
    return 0, kind


def grades(rows, comma):
    """Rows are (reference string, response strings) without legacy labels or scores."""
    alt, key_ok, reasons = [], [], Counter()
    for reference, texts in rows:
        key = scalar(reference, comma=comma)
        key_ok.append(key is not None)
        row = []
        for text in texts:
            value, reason = grade(text, key, comma=comma)
            reasons[reason] += 1
            row.append(value)
        alt.append(row)
    return np.asarray(alt, dtype=np.int8), np.asarray(key_ok, dtype=bool), dict(reasons)


def check_alignment(panel, labels, texts):
    """Reject incomplete panels and mismatches rather than attempting a new join."""
    y = np.asarray(labels)
    require(y.shape == panel.y.shape and np.array_equal(y, panel.y), "grade alignment")
    require(len(texts) == len(y), "row alignment")
    for i, row in enumerate(texts):
        first = {}
        same = [first.setdefault(text, j) for j, text in enumerate(row)]
        require(np.array_equal(same, panel.same[i]), "repeat alignment")
        require(np.array_equal([len(t.encode()) for t in row], panel.length[i]),
                "response alignment")
    require(np.array_equal(y, np.take_along_axis(y, panel.same, 1)), "duplicate conflict")


def sources(task, ids):
    """Read just this role's response fields. Never load an RM score from the source."""
    from rank2.acquire import PRIVATE, ROOT, sha
    from rank2.structure import jsonl
    import pyarrow as pa
    import pyarrow.parquet as pq

    name = "ace" if task == "college_math" else "quant"
    meta = json.loads((ROOT / f"rank2/evidence/{name}_inputs.json").read_text())
    hashes = {r["file"]: r["sha256"] for r in meta["files"]}

    def source(path):
        p = PRIVATE / name / path
        require(sha(p) == hashes[path], "source pin")
        return p

    wanted = set(ids)
    require(len(wanted) == len(ids), "duplicate ID")
    data = {}
    if name == "ace":
        path = source("college_math/data-00000-of-00001.arrow")
        with pa.memory_map(str(path), "r") as stream:
            for batch in pa.ipc.open_stream(stream):
                ix = [i for i, x in enumerate(batch.column("idx").to_pylist()) if x in wanted]
                if not ix:
                    continue
                view = batch.select(["idx", "gt", "code", "score"]).take(pa.array(ix))
                for r in view.to_pylist():
                    require(r["idx"] not in data and len(r["code"]) == 64, "college keys")
                    data[r["idx"]] = r["gt"], r["code"], r["score"]
    else:
        items = {}
        for x in jsonl(source("data/items.jsonl")):
            if x["id"] in wanted:
                require(x["id"] not in items and x["source"] == "gsm8k-test"
                        and x["kind"] == "numeric", "GSM item")
                items[x["id"]] = x["gold"]
        require(set(items) == wanted, "GSM keys")
        path = source("store/candidates/qwen2.5-1.5b__eval.parquet")
        candidates = pq.read_table(path, columns=["question_id", "cand", "text", "correct"],
                                   filters=[("question_id", "in", ids)], use_threads=False)
        pools = {q: {} for q in ids}
        for r in candidates.to_pylist():
            row = pools[r["question_id"]]
            require(r["cand"] not in row, "duplicate candidate")
            row[r["cand"]] = r["text"], r["correct"]
        for q, row in pools.items():
            require(sorted(row) == list(range(32)), "GSM candidate slots")
            texts, y = zip(*(row[i] for i in sorted(row)))
            data[q] = items[q], list(texts), list(y)
    require(set(data) == wanted, "source coverage")
    return [data[q] for q in ids]


def weights(scores, k):
    """Probability of each individual slot winning a uniform K-subset with shared ties."""
    n, t, j = scores.shape
    require(1 <= k <= t and np.isfinite(scores).all(), "score panel")
    cdf = np.array([math.comb(i, k) / math.comb(t, k) for i in range(t + 1)])
    w = np.empty((n, t, j))
    for m in range(j):
        s = scores[:, :, m]
        low = (s[:, None, :] < s[:, :, None]).sum(2)
        high = (s[:, None, :] <= s[:, :, None]).sum(2)
        w[:, :, m] = (cdf[high] - cdf[low]) / (high - low)
    require(np.allclose(w.sum(1), 1, atol=1e-13, rtol=0), "choice mass")
    return w


def collapse(probability, same):
    """One unknown label per distinct text, preserving multiplicity in selection."""
    x = np.zeros_like(probability)
    np.add.at(x, (np.arange(len(same))[:, None], same), probability)
    return x


def tipping(d, hybrid, unknown):
    """Minimum distinct unknown text grades that can erase the hybrid sign."""
    total = (d * hybrid).sum()
    if abs(total) <= 1e-12:
        return 0
    harmful = (np.sign(total) * d * (2.0 * hybrid - 1))[unknown]
    cumulative = np.cumsum(np.sort(harmful[harmful > 0])[::-1])
    count = np.searchsorted(cumulative, abs(total) - 1e-12)
    return int(count + 1) if count < len(cumulative) else None


def contrast(d, y, alternate):
    """Fixed policies, unconstrained binary grades on abstentions. Return prompt effects."""
    mask = alternate != UNKNOWN
    known = d * np.where(mask, alternate, 0)
    uncertain = d * (~mask)
    hybrid = np.where(mask, alternate, y)
    effects = np.stack([(d * y).sum(1), (d * hybrid).sum(1),
                        (known + np.minimum(uncertain, 0)).sum(1),
                        (known + np.maximum(uncertain, 0)).sum(1)], axis=1)
    require(np.all(effects[:, 2] <= effects[:, 1] + 1e-12)
            and np.all(effects[:, 1] <= effects[:, 3] + 1e-12), "bound failure")
    return effects, tipping(d, hybrid, ~mask)


def rates(p, y, alternate):
    """Mass and grade probabilities over all retained prompts, never dropping an unknown."""
    observed = alternate != UNKNOWN

    def mass(a):
        return float(np.sum(p * a) / len(p))

    coverage = mass(observed)
    first = mass(alternate == 1)
    return dict(coverage=coverage, released=mass(y), hybrid=mass(np.where(observed, alternate, y)),
                agreement_given_coverage=(mass(y == alternate) / coverage if coverage else None),
                known_pass_mass=first, known_fail_mass=mass(alternate == 0),
                pass_to_fail=mass((y == 1) & (alternate == 0)),
                fail_to_pass=mass((y == 0) & (alternate == 1)),
                lower=first, upper=first + mass(~observed))


def policy_check(path, task, panel, w, alt, plan):
    """Reuse stored choice frequencies at the primary budget. No selection rerun."""
    from rank2.acquire import sha
    main = json.loads(path.read_text())
    require(main["plan"] == plan and main["kind"] == "main" and main["k"] == 8 and
            main["task"] == task and main["models"] == list(panel.models) and
            main["deployment"]["sha256"] == panel.fingerprint(), "tournament mismatch")
    result = main["estimates"]["192"]
    observed = {}
    mass = []
    for m in METHODS:
        record = result["methods"][m]
        freq = np.asarray(record["freq"], float)
        require(freq.shape == (w.shape[2],) and np.all(freq >= 0)
                and abs(freq.sum() - 1) < 1e-12, "method probabilities")
        p = collapse(w @ freq, panel.same)
        mass.append(p)
        observed[m] = rates(p, panel.y, alt)
        require(abs(observed[m]["released"] - record["utility"]) < 1e-12,
                "original utility mismatch")
    d = mass[0] - mass[1]
    effects, count = contrast(d, panel.y, alt)
    effects = np.column_stack([effects, effects[:, 1] - effects[:, 0]])
    key = "-".join(METHODS)
    original = result["contrasts"][key]["gain"]
    require(abs(effects[:, 0].mean() - original) < 1e-12, "original contrast mismatch")
    # Paired, deployment-only resampling. The two tasks each have one stratum.
    require(len(set(panel.strata)) == 1, "unexpected strata")
    seed, reps = 6102481, 4096
    rng = np.random.default_rng(seed)
    draws = np.vstack([effects[rng.integers(len(d), size=(128, len(d)))].mean(1)
                       for _ in range(reps // 128)])
    quantiles = np.quantile(draws, [.025, .975], axis=0)
    names = ("released", "hybrid", "lower", "upper", "shift")
    estimate = {name: dict(value=float(effects[:, j].mean()),
                           conditional_p95=quantiles[:, j].tolist())
                for j, name in enumerate(names)}
    unknown = (alt == UNKNOWN) & (panel.same == np.arange(d.shape[1]))
    width = float(np.abs(d[unknown]).sum() / len(d))
    require(abs(width - (effects[:, 3] - effects[:, 2]).mean()) < 1e-12, "bound width")
    return dict(main_sha256=sha(path), contrast=key, budget=192, policies=observed,
                unknown_distinct_texts=int(unknown.sum()), bound_width=width,
                estimate=estimate, unknown_flips_to_zero=count,
                deployment_bootstrap=dict(reps=reps, seed=seed))


def run(task, part, main, out):
    from rank2.acquire import ROOT, sha
    from rank2.panel import load
    from rank2.cohort import split
    require(__debug__, "enable Python assertions for the frozen input checks")
    require(task in TASKS and (part == "deployment" or (part == "pilot" and not main)), "role")
    lock = ROOT / "prereg/rank2_forecasts.json"
    require(part == "pilot" or lock.is_file(), "freeze forecasts before held-out regrading")
    ids = split(task, part)
    source = sources(task, ids)
    alt, supported, reasons = grades(((key, texts) for key, texts, y in source),
                                     comma=(task == "gsm"))
    raw = load(task, part)
    measurement = ROOT / f"rank2/evidence/measurement/{task}_{part}.json"
    require(json.loads(measurement.read_text())["sha256"] == raw.fingerprint(),
            "unverified measurement")
    check_alignment(raw, [r[2] for r in source], [r[1] for r in source])
    require(np.array_equal(alt, np.take_along_axis(alt, raw.same, 1)), "duplicate regrade")
    x = raw.cached()
    mask = alt != UNKNOWN
    hybrid = np.where(mask, alt, x.y).astype(np.uint8)
    plan = sha(lock) if lock.is_file() else None
    w = weights(x.s, 8)
    for y in (x.y, hybrid, mask):
        require(np.allclose((w * y[:, :, None]).sum(1), utility(y, x.s, 8),
                            atol=1e-12, rtol=0), "marginal utility mismatch")
    uniform = np.full(mask.shape, 1.0 / mask.shape[1])
    require(sum(reasons.values()) == mask.size, "reason tally")
    summary = dict(format=VERSION, code=sha(Path(__file__)), task=task, part=part, k=8,
                   plan=plan, panel_sha256=raw.fingerprint(), cached_sha256=x.fingerprint(),
                   prompts=len(ids), supported_keys=int(supported.sum()), slots=mask.size,
                   covered_prompts=int(mask.any(1).sum()), complete_prompts=int(mask.all(1).sum()),
                   covered_slots=int(mask.sum()), reasons=reasons,
                   slot_rates=rates(uniform, x.y, alt),
                   paired_counts={f"{a}_to_{b}": int(np.sum((x.y == a) & (alt == b)))
                                  for a in (0, 1) for b in (0, 1)},
                   by_judge={str(m): rates(w[:, :, i], x.y, alt)
                             for i, m in enumerate(x.models)})
    if main:
        summary["primary"] = policy_check(main, task, x, w, alt, plan)
    name = f"{task}_{part}_regrade"
    private = out / (name + ".npz")
    with private.open("xb") as stream:
        np.savez_compressed(stream, alternate=alt, observed=mask, hybrid=hybrid,
                            supported_keys=supported, panel_sha256=raw.fingerprint())
    with np.load(private, allow_pickle=False) as check:
        require(np.array_equal(check["alternate"], alt) and np.array_equal(check["observed"], mask)
                and np.array_equal(check["hybrid"], hybrid), "private serialization")
    summary["private_sha256"] = sha(private)
    with (out / (name + ".json")).open("x") as stream:
        json.dump(summary, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print("Verified regrade", task, part, len(ids), "prompts", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("part", choices=("pilot", "deployment"))
    ap.add_argument("task", choices=TASKS)
    ap.add_argument("--main", type=Path, help="corresponding deployment task_main.json")
    args = ap.parse_args()
    os.umask(0o077)
    from rank2.acquire import ROOT
    out = Path(os.environ["RANK_PRIVATE"]).resolve()
    require(out.is_relative_to((ROOT / ".bench/rank2").resolve()), "private output directory")
    run(args.task, args.part, args.main, out)
