"""Independent CPU replay of the seven registered HotpotQA comparisons.

Run python3 -B -m rank2.check_hotpot only after both promoted records and
assessment access have been authorized. The checker never authorizes access.
It reconstructs the original roster and reads the two grade projections
separately. No imports of the primary decision, forecast or inference code.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import string

import numpy as np
from scipy.special import stdtr

ROOT = Path(__file__).resolve().parents[1]
FORECAST = "prereg/rank2_hotpot_forecast.json"
ASSESSMENT = "rank2/evidence/hotpot_assessment.json"
SYSTEMS = ("gr8", "o37", "olmo7", "olmo13", "phi14", "qwen3", "smol17", "zd")
TAGS = ("ms24", "o332", "q314")
CELLS = ("cq", "cr", "ce", "oq", "or", "oe")
LEVELS = tuple(s + k for s in CELLS for k in ("4", "8")) + ("solve_r", "single_o", "vote_o")
# Each contrast is the sum on the left less the sum on the right.
TERMS = {
    "I": (("cr8", "oq4"), ("cr4", "oq8")),
    "D_CR": (("cr8",), ("cr4",)),
    "D_CR-CQ": (("cr8", "cq4"), ("cr4", "cq8")),
    "CR-OQ": (("cr8",), ("oq8",)),
    "CR-solve": (("cr8",), ("solve_r",)),
    "CR-single": (("cr8",), ("single_o",)),
    "CR-vote": (("cr8",), ("vote_o",)),
}
ATOL = 5e-12
PTOL = 5e-11
REQUIRED = {
    "prereg/rank2_hotpot_trial.md", "rank2/hotpot_grade.py",
    "rank2/evidence/hotpot_enroll.json",
    *(f"rank2/evidence/hotpot_generation_{s}.json" for s in (*SYSTEMS, *TAGS)),
    *(f"rank2/evidence/hotpot_score_{s}.json" for s in TAGS),
    *(f"rank2/evidence/hotpot_enc_{s}.json" for s in TAGS),
    *(f"rank2/evidence/hotpot_input_{s}.json" for s in (*SYSTEMS, *TAGS)),
    *(f"rank2/hotpot_{name}.py" for name in
      ("enroll", "generate", "inputs", "models", "encode", "score")),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def _finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def _json(raw):
    def unique(items):
        out = dict(items)
        require(len(out) == len(items), "duplicate JSON key")
        return out
    return json.loads(raw, object_pairs_hook=unique)


def _validated(root, rel):
    path = root / rel
    require(path.is_file() and not path.is_symlink() and
            path.resolve().relative_to(root).as_posix() == rel, "bad pin path")
    return path.read_bytes()


def _locks(root=ROOT):
    """Only a complete, published assessment paired to the forecast can run."""
    root = root.resolve()
    f = _validated(root, FORECAST)
    a = _validated(root, ASSESSMENT)
    forecast, assessment = _json(f), _json(a)
    h = sha256(f).hexdigest()
    require(assessment["forecast_sha256"] == h, "forecast digest mismatch")
    pins = forecast["pins"]
    require(pins == assessment["pins"] and REQUIRED.issubset(pins), "incomplete or changed pins")
    for name, digest in pins.items():
        require(sha256(_validated(root, name)).hexdigest() == digest, "source digest mismatch")
    require(forecast["tags"] == list(TAGS), "unexpected judge roster")
    require(all(type(j) is int for j in forecast["order"]) and
            sorted(forecast["order"]) == list(range(8)) and
            type(forecast["single"]) is int and 0 <= forecast["single"] < 8,
            "bad historical choices")
    for key in TERMS:
        interval = forecast["bounds"][key]
        require(_finite(forecast["predictions"][key]) and len(interval) == 2
                and all(map(_finite, interval)) and interval[0] <= interval[1], "bad forecast")
    for metric in ("em", "f1"):
        result = assessment[metric]
        for key in LEVELS:
            x = result["levels"][key]["mean"]
            require(_finite(x) and -ATOL <= x <= 1+ATOL, "bad level")
        for key in TERMS:
            z = result["primary"][key]
            require(all(_finite(z[t]) for t in ("mean", "se", "p"))
                    and z["se"] >= 0 and 0 <= z["p"] <= 1, "bad inference")
    return forecast, assessment, dict(forecast_sha256=h, assessment_sha256=sha256(a).hexdigest(),
                                      pinned_files=len(pins))


_PUNCT = str.maketrans("", "", string.punctuation)
_ARTICLE = re.compile(r"\b(a|an|the)\b")


def canonical(text):
    # Reproduce the official HotpotQA class relation independently.
    return " ".join(_ARTICLE.sub(" ", text.lower().translate(_PUNCT)).split())


@dataclass(frozen=True)
class Bank:
    # Slots 0:8 cold, 8:16 open, 16:19 direct R solutions in TAGS order.
    indices: np.ndarray
    groups: np.ndarray
    history: np.ndarray
    answers: np.ndarray
    classes: np.ndarray
    scores: dict  # cell -> n x 8 x 3
    same: np.ndarray  # identical R and E prompts


def _enrollment(report, source):
    n = len(source["indices"])
    require(n == report["eligible"] == 7400 and sum(source["select"]) == 2491,
            "enrollment counts changed")
    groups = source["groups"]
    def key(g):
        raw = json.dumps(["rank2-hotpot-split-1", g], separators=(",", ":")).encode()
        return sha256(raw).hexdigest(), g
    order = sorted(set(groups), key=key)
    prior = set(order[:(len(order)+1)//3])
    require([g in prior for g in groups] == source["select"], "split disagreement")
    hits, same = [], []
    for r, e, rp, ep in zip(source["r_index"], source["e_index"], source["r"], source["e"],
                            strict=True):
        require(len(r) == len(set(r)) == len(e) == len(set(e)) == 2, "support index")
        hits.append(len(set(r).intersection(e)))
        same.append(rp == ep)
        if hits[-1] == 2:
            require(r == e and same[-1], "support recovered but passages differ")
    for name, side in (("all", None), ("history", True), ("assessment", False)):
        sel = [i for i, a in enumerate(source["select"]) if side is None or a == side]
        z = report["panels"][name]
        require(len(sel) == z["n"] and len({groups[i] for i in sel}) == z["groups"] and
                Counter(str(hits[i]) for i in sel) == z["hits"], "linked enrollment census")
    return np.asarray(same), hits.count(2)


def _inputs(u, answers, instruction):
    """Rebuild the six JSONL source hashes including UTF-8 rendering and order."""
    merged, digests = sha256(), {}
    for cell in CELLS:
        mode, arm = cell
        digest = sha256()
        offset = 0 if mode == "c" else 8
        for i, question in enumerate(u["questions"]):
            context = "" if arm == "q" else "\n\nPassage: " + u[arm][i]
            prompt = instruction + context + "\n\nQuestion: " + question
            row = [prompt, answers[i, offset:offset+8].tolist()]
            encoded = (json.dumps(row, ensure_ascii=False) + "\n").encode()
            digest.update(encoded)
            merged.update(encoded)
        digests[cell] = digest.hexdigest()
    return digests, merged.hexdigest()


def _align(bank):
    n = len(bank.groups)
    require(bank.answers.shape == bank.classes.shape == (n, 19)
            and all(isinstance(x, str) for x in bank.answers.flat), "nonstring or missing slot")
    require(set(bank.scores) == set(CELLS) and all(
        x.shape == (n, 8, 3) and np.isfinite(x).all() for x in bank.scores.values()), "bad scores")
    for mode in "co":
        require(np.array_equal(bank.scores[mode+"r"][bank.same], bank.scores[mode+"e"][bank.same]),
                "R and E score disagreement")
    # A repeated literal answer on one question induces the same rendered input
    # across roster positions and generation modes for each fixed judge arm.
    left, right = np.triu_indices(16, 1)
    a = bank.answers
    rows, pairs = np.nonzero(a[:, left] == a[:, right])
    for arm in "qre":
        scores = np.concatenate([bank.scores["c"+arm], bank.scores["o"+arm]], axis=1)
        require(np.array_equal(scores[rows, left[pairs]], scores[rows, right[pairs]]),
                "literal duplicate verdict disagreement")
    return len(rows)

def _load():
    """Authenticated archived inputs only. No access to references here."""
    from rank2 import hotpot_enroll as enroll, hotpot_generate as gen, hotpot_score as scoring
    manifest, u = enroll.read()
    same, recovered = _enrollment(manifest, u)
    n = len(same)
    require(tuple(scoring.e.SYSTEMS) == SYSTEMS and tuple(scoring.e.TAGS) == TAGS, "roster drift")
    answers = np.empty((n, 19), dtype=object)
    for i, tag in enumerate(SYSTEMS+TAGS):
        bank, report = gen.read(tag)
        parity = report["parity"]
        encoded = _json(gen.inp.path(tag).read_bytes())
        require(encoded["pins"] == gen.inp.pins(tag) and encoded["spec"] == report["plan"]["spec"]
                and encoded["spec"]["n"] == n and encoded["spec"]["tag"] == tag,
                "generation provenance")
        require(parity["n"] == 24 and parity["first"] >= 21 and parity["text"] >= 15,
                "generation parity")
        if i < 8:
            answers[:, i] = bank["q"]
        answers[:, 8+i] = bank["r"]
    expected, merged = _inputs(u, answers, enroll.text.INSTRUCTION)
    scores = {k: np.empty((n, 8, 3), float) for k in CELLS}
    for j, tag in enumerate(TAGS):
        blocks = scoring.verified(tag)
        z = _json(scoring.e.target(tag).read_bytes())
        status = _json(scoring.report(tag).read_bytes())
        require(z["sources"] == expected and z["merged"] == merged and tuple(z["order"]) == CELLS
                and tuple(z["systems"]) == SYSTEMS and z["rows"] == n, "rendered source mismatch")
        require(set(blocks) == set(CELLS), "missing score cell")
        for k in CELLS:
            data, size = blocks[k]
            chk = status["cells"][k]
            require(chk["native"] == 48 and .98 <= chk["parity"]["pearson"] <= 1+ATOL,
                    "verdict parity")
            require(size.shape == data.shape == (n, 8) and np.all(size > 0), "bad slot shape")
            scores[k][:, :, j] = data
        for g in "co":
            require(np.array_equal(blocks[g+"r"][1][same], blocks[g+"e"][1][same]),
                    "R and E prompt length disagreement")
    classes = np.asarray([[canonical(s) for s in row] for row in answers], dtype=object)
    panel = Bank(np.asarray(u["indices"]), np.asarray(u["groups"]), np.asarray(u["select"]),
                 answers, classes, scores, same)
    repeats = _align(panel)
    audit = dict(systems=8, judges=3, rendered_cells=6, literal_pairs=repeats,
                 both_supports=int(recovered), identical_contexts=int(same.sum()))
    return panel, audit


def priority(em):
    """Exact integer totals in the original roster. The O tie is independent."""
    require(em.ndim == 2 and len(em) > 0 and em.shape[1] == 19 and
            np.isin(em, [0, 1]).all(), "expected binary historical EM")
    hits = np.count_nonzero(em[:, :16], axis=0).tolist()
    order = sorted(range(8), key=lambda j: (-hits[j] - hits[j+8], j))
    single = min(range(8), key=lambda j: (-hits[j+8], j))
    return order, single


def decisions(panel, rows, order, single):
    """Each action is a column of the 19-slot table, per judge."""
    n = len(rows)
    picks = {}
    ties = 0
    for cell in CELLS:
        offset = 0 if cell[0] == "c" else 8
        score = panel.scores[cell][rows]
        # Scan in priority order. A tie can never replace the incumbent.
        incumbent = np.full((n, 3), order[0], int)
        best = score[:, order[0]].copy()
        for step, j in enumerate(order[1:], 2):
            value = score[:, j]
            wins = value > best
            incumbent[wins] = j
            best[wins] = value[wins]
            if step in (4, 8):
                key = cell+str(step)
                picks[key] = incumbent+offset
                maxima = score[:, order[:step]] == best[:, None, :]
                ties += int(np.count_nonzero(maxima.sum(1) > 1))
    for mode in "co":
        for k in "48":
            mask = panel.same[rows]
            require(np.array_equal(picks[mode+"r"+k][mask], picks[mode+"e"+k][mask]),
                    "R and E decision disagreement")
    picks["solve_r"] = np.tile([16, 17, 18], (n, 1))
    picks["single_o"] = np.full((n, 3), 8+single, int)
    votes = []
    for i in rows:
        labels = panel.classes[i, 8:16]
        count = Counter(labels)
        # Include the normalized-empty class. max returns the first maximizing slot.
        votes.append(8 + max(order, key=lambda j: count[labels[j]]))
    picks["vote_o"] = np.repeat(np.array(votes)[:, None], 3, axis=1)
    require(set(picks) == set(LEVELS), "missing registered level")
    return picks, ties


def _vectors(picks, grades):
    slots = {k: grades[np.arange(len(grades))[:, None], ids] for k, ids in picks.items()}
    primary = {}
    for key, (add, sub) in TERMS.items():
        primary[key] = (sum(slots[a] for a in add) - sum(slots[b] for b in sub)).mean(1)
    return {k: a.mean(1) for k, a in slots.items()}, primary


def bounds(picks, classes):
    """Exact attainable mean EM endpoints for arbitrary per-question strings.

    All actions, even across modes and sampled judges, share the same reference.
    Work in integer units of 1/3. An unrepresented class always supplies zero.
    """
    out = {}
    for key, (plus, minus) in TERMS.items():
        positive = np.column_stack([picks[t] for t in plus])
        negative = np.column_stack([picks[t] for t in minus])
        lo = hi = 0
        for row, p, q in zip(classes, positive, negative, strict=True):
            mass = Counter(row[p])
            mass.subtract(row[q])
            lo += min(0, min(mass.values()))
            hi += max(0, max(mass.values()))
        out[key] = [lo/(3*len(classes)), hi/(3*len(classes))]
    return out


def _folds(groups):
    """Return linked assignments in row order, keeping exact question weights."""
    def key(g):
        return sha256(("rank2-forecast-0"+str(g)).encode()).digest()
    unique = sorted(set(groups), key=key)
    require(len(unique) >= 5 and len({key(g) for g in unique}) == len(unique), "bad forecast groups")
    assigned = {g: j % 5 for j, g in enumerate(unique)}
    return np.asarray([assigned[g] for g in groups])


def predictions(panel, rows, em):
    fold = _folds(panel.groups[rows])
    totals, details = Counter(), []
    for k in range(5):
        held = fold == k
        seq, leader = priority(em[~held])
        action, _ = decisions(panel, rows[held], seq, leader)
        _, vec = _vectors(action, em[held])
        hits = {key: int(np.rint(3*x).sum()) for key, x in vec.items()}
        totals.update(hits)
        m = int(held.sum())
        details.append(dict(order=seq, single=leader, n=m,
                            predictions={key: num/(3*m) for key, num in hits.items()}))
    return {k: totals[k]/(3*len(rows)) for k in TERMS}, details


def _action_digest(picks):
    """Translate the independent blocked layout into the public 25-slot format.

    The two direct controls outside the primary comparisons are predetermined
    actions. Their answers and references are unnecessary for this check.
    """
    positions = np.array([*range(0, 16, 2), *range(1, 16, 2), 17, 20, 23], dtype="u1")
    actions = {key: positions[ids] for key, ids in picks.items()}
    n = len(picks["solve_r"])
    actions["solve_q"] = np.tile([16, 19, 22], (n, 1))
    actions["solve_e"] = np.tile([18, 21, 24], (n, 1))
    h = sha256()
    for key in sorted(actions):
        h.update(key.encode() + bytes(1))
        h.update(actions[key].astype("u1").tobytes(order="C"))
    return h.hexdigest()


def linked(x, groups):
    """Question-weighted estimate, paired component influence s.e. and t upper tail."""
    units = defaultdict(list)
    for g, u in zip(groups, x, strict=True):
        units[g].append(float(u))
    n, g = len(x), len(units)
    require(g > 1, "at least two linked components required")
    mean = math.fsum(x)/n
    sumsq = math.fsum((math.fsum(v)-mean*len(v))**2 for v in units.values())
    se = math.sqrt(g*sumsq/(g-1))/n if np.ptp(x) else 0.
    p = float(stdtr(g-1, -mean/se)) if se else 1.
    return dict(mean=mean, se=se, p=p)


def _grades(panel, rows, history, grade):
    require(np.array_equal(rows, np.flatnonzero(panel.history == history)), "wrong side")
    z = grade(panel.indices[rows].tolist(), panel.answers[rows], history=history)
    em, f1 = z["em"], z["f1"]
    require(em.shape == f1.shape == (len(rows), 19) and np.isin(em, [0, 1]).all()
            and ((0 <= f1) & (f1 <= 1)).all(), "invalid grade matrix")
    for i, row in enumerate(panel.classes[rows]):
        seen = {}
        for k, a in enumerate(row):
            pair = em[i, k], f1[i, k]
            require(seen.setdefault(a, pair) == pair, "equal class has different grades")
        require(sum(v[0] for v in seen.values()) <= 1, "more than one exact answer class")
    return z

def replay(panel, forecast, assessment, grade):
    """Check the entire history forecast before calling the assessment grader."""
    train = np.flatnonzero(panel.history)
    test = np.flatnonzero(~panel.history)
    require(len(train) and len(test) and not set(panel.groups[train]) & set(panel.groups[test]),
            "linked component overlap")
    error = defaultdict(list)
    def compare(kind, name, observed, published, tol=ATOL):
        gap = abs(float(observed) - float(published))
        require(gap <= tol, f"replay mismatch in {kind} for {name}")
        error[kind].append(gap)

    history = _grades(panel, train, True, grade)["em"]
    order, single = priority(history)
    require(order == forecast["order"] and single == forecast["single"], "history priority mismatch")
    estimates, folds = predictions(panel, train, history)
    if "folds" in forecast:
        for f, expected in zip(folds, forecast["folds"], strict=True):
            require(all(f[k] == expected[k] for k in ("order", "single", "n")), "fold assignment")
            for name in TERMS:
                compare("folds", name, f["predictions"][name], expected["predictions"][name])
    picks, ties = decisions(panel, test, order, single)
    if "actions" in forecast:
        require(_action_digest(picks) == forecast["actions"], "published actions disagree")
    envelope = bounds(picks, panel.classes[test])
    for key in TERMS:
        compare("predictions", key, estimates[key], forecast["predictions"][key])
        for x, y in zip(envelope[key], forecast["bounds"][key], strict=True):
            compare("bounds", key, x, y)

    actual = _grades(panel, test, False, grade)
    for metric in ("em", "f1"):
        levels, primary = _vectors(picks, actual[metric])
        published = assessment[metric]
        for key in LEVELS:
            compare("levels", metric+"/"+key, math.fsum(levels[key])/len(test),
                    published["levels"][key]["mean"])
        for key in TERMS:
            z = linked(primary[key], panel.groups[test])
            if metric == "em":
                lo, hi = envelope[key]
                require(lo-ATOL <= z["mean"] <= hi+ATOL, "EM outside forecast support")
            for field, value in z.items():
                compare(field, metric+"/"+key, value, published["primary"][key][field],
                        PTOL if field == "p" else ATOL)
    return dict(history=len(train), assessment=len(test), assessment_components=len(set(panel.groups[test])),
                historical_order=True, historical_single=True, tied_maxima=ties, forecast_folds=5,
                action_digest_matched="actions" in forecast,
                counts={k: len(v) for k, v in error.items()},
                max_abs_error={k: max(v) for k, v in error.items()}, atol=ATOL, p_atol=PTOL)


def main():
    if not __debug__:
        raise RuntimeError("Assertions required for archive authentication")
    os.umask(0o077)
    from rank2 import hotpot_enroll as enroll, hotpot_grade
    from rank2.rbench_encode import atomic
    dest = enroll.s.prev.private() / "check_hotpot.json"
    forecast, assessment, source = _locks()
    code = sha256(Path(__file__).read_bytes()).hexdigest()
    panel, counts = _load()
    def grade(indices, answers, *, history):
        require(_locks()[2] == source and sha256(Path(__file__).read_bytes()).hexdigest() == code,
                "changed release before grade projection")
        return hotpot_grade.grades(indices, answers, history=history)

    results = replay(panel, forecast, assessment, grade)
    require(_locks()[2] == source and sha256(Path(__file__).read_bytes()).hexdigest() == code,
            "changed release during replay")
    record = {"job": os.environ["SLURM_JOB_ID"], "pass": True,
              "checks": dict(code=code, **source, **counts, **results)}
    atomic(dest, record)
    require(_json(dest.read_bytes()) == record, "private report failed verification")
    print("PASS", flush=True)


if __name__ == "__main__":
    main()
