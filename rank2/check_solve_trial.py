"""Post-publication replay. Run python3 -B -m rank2.check_solve_trial {nq,span}.

Uses the official *preassessment* replay for authenticated inputs, historical
training and score-dependent choices, plus reference projection readers. All
test grading, raw winners, exclusions, caps, quota allocation and inference
below are separate. No call to either official assessment path.
"""
from collections import Counter
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import re
import string
import sys

import numpy as np
from scipy.stats import t

TAGS = ("ms24", "o332", "q314")
MAIN = {"nq": "quasi_exact_match", "span": "em"}
DRAWS = 16384
SEEDS = [2026123244, 2026123245, 2026123246]
ALPHA = .25


def require(ok, what):
    if not ok:
        raise ValueError("solve replay failed: " + what)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def gate(task, trial):
    """Do not request any private arrays until both linked releases are present."""
    paths = [trial.seal(task), trial.result(task, "assess"), trial.result(task, "echo")]
    require(all(p.is_file() and not p.is_symlink() for p in paths), "missing promoted release")
    raw = [p.read_bytes() for p in paths]
    hashes = list(map(digest, raw))
    lock, assess, echo = map(json.loads, raw)
    pins = trial.pins(task)
    for x in (lock, assess, echo):
        require(x["pins"] == pins and x["metric"] == MAIN[task] and x["job"].isdigit(),
                "header or pins")
    require(lock["task"] == task and hashes[0] == assess["seal"] == echo["seal"], "seal")
    require(assess["computed"] == echo["computed"] and assess["draws"] == echo["draws"] == DRAWS
            and assess["seeds"] == SEEDS[:2] and echo["seed"] == SEEDS[2], "grades or draws")
    for arm in "qe":
        x = echo["panels"][arm]
        require(x["actions"] == lock["echo"][arm]["actions"] and x["quota"] == ALPHA
                and x["bootstrap"] == "exponential" and x["draws"] == DRAWS
                and x["seed"] == SEEDS[2], "echo headers")
    return hashes, lock, assess, echo


def normalize(s):
    s = "".join(c for c in s.lower() if c not in string.punctuation)
    return " ".join(re.sub(r"\b(the|an|a)\b", " ", s).split())


def grade(task, predictions, refs):
    """Keep SQuAD multiplicity and the HELM raw-blank exception separate."""
    nq = task == "nq"
    keys = ("exact_match", "quasi_exact_match", "f1_score") if nq else ("em", "f1")
    result = {k: np.zeros(predictions.shape, dtype=float) for k in keys}
    for i, (row, ref) in enumerate(zip(predictions, refs, strict=True)):
        require(len(ref) > 0, "empty references")
        plain = {r.strip() for r in ref}
        words = {normalize(r) for r in ref}
        def tokens(s):
            return Counter(set(s.split()) if nq else s.split())
        counts = [tokens(s) for s in words]
        for j, response in enumerate(row):
            text = response.strip()
            if nq:
                if not text:
                    continue
                result["exact_match"][i, j] = text in plain
            s = normalize(text)
            result[MAIN[task]][i, j] = s in words
            p = tokens(s)
            f = 0.
            for r in counts:
                hits = sum((p & r).values())
                if hits:
                    prec, rec = hits / sum(p.values()), hits / sum(r.values())
                    # Follow each grader's floating operation order for byte hashes.
                    f = max(f, 1 / (.5 / prec + .5 / rec) if nq else 2 * prec * rec / (prec + rec))
            result[keys[-1]][i, j] = f
    return result


def project(task, trial, data, seq):
    """Independently align solver files to held-out rows and judge axes."""
    src = trial.new.inp
    _, ids = (src.s if task == "span" else src.h).enrollment()
    held = ~np.asarray(ids["select"])
    require(np.array_equal(np.asarray(ids["groups"])[held], data["groups"]), "test links")
    for j, tag in enumerate(TAGS):
        z = json.loads(trial.new.report(task, tag).read_bytes())
        file = trial.new.BASE / z["job"] / f"{task}_{tag}.json"
        raw = file.read_bytes()
        require(digest(raw) == z["bank"], "solution hash")
        bank = json.loads(raw)
        for arm in "qeb":
            require(np.array_equal(np.asarray(bank[arm], object)[held], data["direct"][arm][:, j]),
                    "direct axes or order")
    if task == "span":
        rows = data["rows"]
        require(np.array_equal(data["mask"], [all(r.supported) for r in rows]), "containment")
        require(np.array_equal(data["answers"], np.array([r.answers for r in rows], object)[:, seq]),
                "reader columns")
        g = trial.a.sp.grade
        refs = g._references(g._request(rows))
        return [refs[r.id] for r in rows]
    ng = trial.a.ng
    archive = ng._archive()
    require(data["mask"].all() and np.array_equal(data["index"], np.flatnonzero(held)), "NQ order")
    require(np.array_equal(data["answers"], np.asarray([r[1] for r in archive.banks["c"]],
                                                       object)[held][:, seq]), "generator columns")
    refs = ng._references(archive, "c", "closedbook", ng.stage.MODELS[0])
    return [refs[i] for i in np.flatnonzero(held)]


class Checks:
    def __init__(self):
        self.report = {}

    def compare(self, block, key, actual, expected):
        x, y = np.asarray(actual, float), np.asarray(expected, float)
        require(x.shape == y.shape, "shape " + key)
        error = float(np.max(np.abs(x - y)))
        require(error < 5e-11, block + "/" + key)
        r = self.report.setdefault(block, dict(count=0, max_error=0.))
        r["max_error"] = max(r["max_error"], error)
        r["count"] += int(x.size)


def group_means(groups, rows):
    """Sorted links and equal weight per link, then equal weight within it."""
    ids = {g: j for j, g in enumerate(sorted(set(groups)))}
    ix = [ids[g] for g in groups]
    size = np.bincount(ix)
    require(len(size) >= 2, "too few components")
    return np.column_stack([np.bincount(ix, x) / size for x in rows.values()])


def resample(matrix, seed, draws):
    rng = np.random.Generator(np.random.PCG64(seed))
    out = np.empty((draws, matrix.shape[1]))
    for start in range(0, draws, 128):
        batch = out[start:start + 128]
        weights = rng.exponential(size=(len(batch), len(matrix)))
        batch[:] = (weights / weights.sum(axis=1)[:, None]) @ matrix
    return out


def intervals(checks, name, rows, groups, reference, seed, draws=DRAWS):
    mat = group_means(groups, rows)
    samples = resample(mat, seed, draws)
    n = len(mat)
    lo, hi = np.percentile(samples, (2.5, 97.5), axis=0)
    point = mat.mean(axis=0)
    se = np.sqrt(((mat - point)**2).sum(axis=0) / (n * (n - 1)))
    half = t.isf(.025, n - 1) * se
    for j, key in enumerate(rows):
        row = reference[key]
        checks.compare(name, key, [point[j], se[j], point[j] - half[j], point[j] + half[j], lo[j], hi[j]],
                       [row["mean"], row["se"], *row["ci"], *row["resampled"]])


def plurality(labels, rates):
    def choice(row):
        totals = Counter()
        for v, w in zip(row, rates, strict=True):
            totals[v] += w
        return max(range(len(row)), key=lambda j: totals[row[j]])
    return np.array([choice(row) for row in labels])


def select(y, ix):
    return y[np.arange(len(y))[:, None], ix] if ix.ndim == 2 else y[np.arange(len(y)), ix]


def direct_rows(y, dy, labels, direct, scores, picks):
    n, k = y.shape
    out = {"leader": y[:, 0]}
    for a in "qeb":
        out["solve/" + a] = dy[a].mean(1)
        for j, t in enumerate(TAGS):
            out[f"solve/{a}:{t}"] = dy[a][:, j]
    for width in (4, k):
        p = f"{width}/"
        z = picks[width]
        out[p + "learned"] = select(y, z["learned"])
        out[p + "plurality"] = select(y, plurality(labels[:, :width], [1] * width))
        for arm in "qeb":
            present = (direct[arm][:, :, None] == labels[:, None, :width]).any(2)
            out[p + f"solve/{arm}/present"] = present.mean(1)
            out[p + f"solve/{arm}/present_hit"] = (present * dy[arm]).mean(1)
            ix = np.argsort(-scores[arm][:, :, :width], kind="stable")[:, :, 0]
            require(np.array_equal(ix, z["max/" + arm]), "winner identity")
            for method, choices in [("max", ix), ("full", z["full/" + arm])]:
                g = select(y, choices)
                key = p + method + "/" + arm
                out[key] = g.mean(1)
                out[key + "-solve/" + arm] = (g - dy[arm]).mean(1)
                for j, tag in enumerate(TAGS):
                    out[key + ":" + tag] = g[:, j]
        for other in "bq":
            key = "solve/e-" + other
            out[key] = out["solve/e"] - out["solve/" + other]
            for method in ("max/", "full/"):
                h = p + method
                out[h + "e-" + other + "-solve"] = out[h + "e"] - out[h + other] - out[key]
    return out


def cell(y, labels, q, e, sq, se, dyq, dye):
    """Enumerate every reachable pair of winners, with a shared ranking."""
    both_wrong = dyq == dye == 0.
    marked = {j for j, a in enumerate(labels) if a in (q, e)}
    data, supports = {}, {}
    for w in (4, len(y)):
        p = f"{w}/"
        remaining = [i for i in range(w) if i not in marked]
        winners = [max(range(w), key=s.__getitem__) for s in (sq, se)]
        iq, ie = [max(remaining, key=s.__getitem__, default=None) for s in (sq, se)]
        allowed = set(range(w)) & marked
        if iq is not None:
            allowed.add(iq)
        supports[w] = allowed
        top = max(y[i] for i in allowed)
        nq, ne = (y[iq], y[ie]) if remaining else (0., 0.)
        fields = dict(q=y[winners[0]], e=y[winners[1]], lower=min(y[i] for i in allowed),
                      upper=top, eligible=bool(remaining), nonmatch=ne-nq, nonmatch_q=nq,
                      nonmatch_e=ne, e_marked=winners[1] in marked, e_reachable=winners[1] in allowed,
                      nonmatch_both_wrong=(ne-nq)*both_wrong, eligible_both_wrong=both_wrong and bool(remaining))
        gap = fields["e"] - top
        fields.update({"e-upper": gap, "e-solve_e": fields["e"] - dye,
                       "augmented_upper": max(top, dyq, dye),
                       "e-augmented_upper": fields["e"] - max(top, dyq, dye),
                       "unreachable_gain": max(gap, 0.), "avoidable_loss": max(-gap, 0.),
                       "restoration": fields["e"] - fields["q"] - fields["nonmatch"]})
        data.update({p + k: v for k, v in fields.items()})
    # An existing winner must persist unless a new candidate outranks it.
    pairs = {(y[i], y[j]) for i in supports[4] for j in supports[len(y)] if j == i or j >= 4}
    diffs = [v - u for u, v in pairs]
    observed = data["4/e"], data[f"{len(y)}/e"]
    data.update({"delta/lower": min(diffs), "delta/upper": max(diffs),
                 "joint_grade": observed in pairs, "both_wrong": both_wrong,
                 "delta/nonmatch": data[f"{len(y)}/nonmatch"]-data["4/nonmatch"]})
    return data


def exclude_rows(y, dy, labels, direct, scores):
    rows = {}
    for i in range(len(y)):
        for j in range(3):
            values = cell(y[i], labels[i], direct["q"][i, j], direct["e"][i, j],
                          scores["q"][i, j], scores["e"][i, j], dy["q"][i, j], dy["e"][i, j])
            for key, x in values.items():
                if key not in rows:
                    rows[key] = np.empty((len(y), 3))
                rows[key][i, j] = x
    out = {k: x.mean(1) for k, x in rows.items()}
    for key, x in rows.items():
        if key.split("/")[-1] in ("eligible", "nonmatch", "nonmatch_both_wrong", "e-upper", "e-solve_e"):
            for j, tag in enumerate(TAGS):
                out[key + ":" + tag] = x[:, j]
    return out


def signed(x):
    """Off-diagonal average minus diagonal average on a flattened 3 by 3 grid."""
    return x[:, [1, 2, 3, 5, 6, 7]].mean(1) - x[:, ::4].mean(1)


def quota(m, good, all_v):
    """Allocate agreements, then spend any remaining service on disagreements."""
    served = np.minimum(m, ALPHA)
    first = np.divide(good, m, out=np.zeros_like(m), where=m > 0.)
    other = np.divide(all_v - good, 1. - m, out=np.zeros_like(m), where=m < 1.)
    return served * first + (ALPHA - served) * other


def quota_summary(matrix):
    m, good, v = np.split(matrix[:, :27], 3, axis=1)
    pay = quota(m, good, v)
    gain = signed(pay)
    out = {"quota/gain": gain, "quota/precision_gain": gain / ALPHA,
           "quota/same": pay[:, ::4].mean(1), "quota/cross": pay[:, [1, 2, 3, 5, 6, 7]].mean(1),
           "natural/same/agree": m[:, ::4].mean(1), "natural/wrong_excess": signed(good - m),
           "full/gain": matrix[:, 27], "mechanism/echo": matrix[:, 28],
           "mechanism/cofailure": matrix[:, 29]}
    for c in range(9):
        key = "cell/" + TAGS[c // 3] + "/" + TAGS[c % 3] + "/"
        out[key + "agreement"] = m[:, c]
        out[key + "served_correct"] = pay[:, c]
    return out


def echo_stats(groups, y, yd, labels, direct, scores, fallback):
    top = np.argsort(-scores, axis=2, kind="stable")[:, :, 0]
    v, name = select(y, top), select(labels, top)
    rows = {}
    for stat in range(3):
        for j in range(3):
            for t in range(3):
                matches = (direct[:, j] != "") & (direct[:, j] == name[:, t])
                rows[len(rows)] = (matches, matches * v[:, t], v[:, t])[stat]
    base = select(y, fallback)
    rows["full"] = signed(np.column_stack([np.where(rows[c], v[:, c % 3], base) for c in range(9)]))
    for key, mask in (("echo", v == 0), ("cofailure", (v == 0) & (yd == 0))):
        s = np.zeros(len(y))
        for j in range(3):
            for t in range(3):
                overlap = mask[:, j] & mask[:, t]
                d = rows[4*j].astype(int) - rows[3*j+t]
                s += overlap*d / (3*np.maximum(1, mask.sum(1)))
        rows[key] = s
    return group_means(groups, rows)


def check_echo(checks, table, mat, arm, draws=DRAWS):
    avg = mat.mean(0, keepdims=True)
    point = quota_summary(avg)
    samples = resample(mat, SEEDS[2], draws)
    short = (samples[:, :9] < ALPHA - 1e-12).any(1).sum()
    require(int(short) == table["shortfall_draws"], "shortfall count")
    for k, reps in quota_summary(samples).items():
        ref = table["metrics"][k]
        checks.compare("echo_" + arm, k, [point[k][0], *np.percentile(reps, [2.5, 97.5])],
                       [ref["point"], ref["lower"], ref["upper"]])
    # Independently differentiate the allocation with respect to group masses.
    m, g, v = np.split(avg[:, :27], 3, 1)
    dm, dg, dv = np.split((mat - avg)[:, :27], 3, 1)
    kink = np.min(np.abs(m - ALPHA)) < 1.e-12
    require(bool(kink) == table["cluster"]["kink"], "quota kink")
    if not kink:
        above, below = m >= ALPHA, m < ALPHA
        derivative = dv.copy()
        derivative[:, above[0]] = ALPHA * (dg[:, above[0]] / m[above]
                          - dm[:, above[0]] * g[above] / m[above]**2)
        derivative[:, below[0]] -= (1-ALPHA) * ((dv-dg)[:, below[0]] / (1-m[below])
                         + dm[:, below[0]] * (v-g)[below] / (1-m[below])**2)
        se = np.std(signed(derivative), ddof=1) / np.sqrt(len(mat))
        h = t.isf(.025, len(mat)-1)*se
        mu = point["quota/gain"][0]
        ref = table["cluster"]["quota/gain"]
        checks.compare("echo_" + arm, "cluster", [se, mu-h, mu+h],
                       [ref["se"], ref["lower"], ref["upper"]])


def control_means(checks, table, groups, actions, y, yd):
    """Use fixed fitted targets/ranks but independently split boundary ties."""
    size = Counter(groups)
    w = np.array([1 / (len(size) * size[g]) for g in groups])
    z = np.column_stack([y, yd])
    def check(key, val):
        checks.compare("echo_controls", key, val, table["metrics"][key]["point"])
    for name, choices in actions.full.items():
        check("full/" + name, w @ select(z, choices).mean(1))
    for name, gate in actions.gates.items():
        rates = []
        for x, correct in zip(gate.rank.T, select(z, gate.target).T):
            order = np.argsort(x)[::-1]
            rank = x[order[np.searchsorted(np.cumsum(w[order]), ALPHA)]]
            above, tied = x > rank, x == rank
            left = ALPHA - w[above].sum()
            rates.append(w[above] @ correct[above] + left * np.average(correct[tied], weights=w[tied]))
        check("quota/" + name, np.mean(rates))


def replay(task, trial):
    hashes, lock, assess, echo = gate(task, trial)
    receipt, (data, choices, _, actions) = trial.prepare(task)
    require(lock == dict(receipt, job=lock["job"]), "preassessment replay")
    require(gate(task, trial)[0] == hashes, "changed releases")
    checks = Checks()
    refs = project(task, trial, data, np.array(lock["order"]))
    m = MAIN[task]
    candidates = grade(task, data["answers"], refs)
    for key in candidates:
        checks.compare("candidate_grades", key, candidates[key], data["grades"][key])
    direct = {a: grade(task, data["direct"][a], refs) for a in "qeb"}
    computed = {k: {a: digest(z[k].tobytes()) for a, z in direct.items()} for k in candidates}
    require(computed == assess["computed"], "independent direct grade hashes")

    use = data["mask"]
    groups = data["groups"][use]
    public = assess["panels"]["primary"]
    require(len(groups) == public["n"] and len(set(groups)) == public["groups"], "panel size")
    y = candidates[m][use]
    yd = {a: z[m][use] for a, z in direct.items()}
    norm = np.frompyfunc(normalize, 1, 1)
    labels = norm(data["answers"][use])
    solutions = {a: norm(z[use]) for a, z in data["direct"].items()}
    scores = {a: z[use] for a, z in data["scores"].items()}
    picks = {w: {k: z[use] for k, z in d.items()} for w, d in choices.items()}
    fallback = plurality(labels, list(map(Fraction, lock["rates"])))

    target = public["metrics"][m]
    rows = direct_rows(y, yd, labels, solutions, scores, picks)
    intervals(checks, "direct", rows, groups, target["direct"], SEEDS[0])
    exc = exclude_rows(y, yd, labels, solutions, scores)
    intervals(checks, "exclusion", exc, groups, target["exclusion"], SEEDS[1])
    for w, cond in target["conditional"].items():
        names = ("eligible", "nonmatch", "nonmatch_e", "nonmatch_q")
        rate, *hits = group_means(groups, {k: exc[w + "/" + k] for k in names}).mean(0)
        for k, z in zip(names[1:], hits):
            if rate > 0:
                checks.compare("conditional", k, z / rate, cond[k])
            else:
                require(cond[k] is None, "conditional on empty set")
    for arm in "qe":
        mat = echo_stats(groups, y, yd[arm], labels, solutions[arm], scores[arm], fallback)
        check_echo(checks, echo["panels"][arm], mat, arm)
        control_means(checks, echo["panels"][arm], groups, actions[arm], y, yd[arm])
    require(gate(task, trial)[0] == hashes, "release changed during replay")
    return dict(task=task, metric=m, n=len(groups), groups=len(set(groups)), draws=DRAWS,
                seal=hashes[0], assess=hashes[1], echo=hashes[2], checked=checks.report,
                direct_grade_hashes=sum(map(len, computed.values())), status="PASS",
                **{"pass": True})


def main(task):
    require(__debug__ and task in MAIN, "task or disabled assertions")
    from rank2 import solve_trial as trial
    job = os.environ["SLURM_JOB_ID"]
    directory = Path(os.environ["RANK_PRIVATE"])
    require(job.isdigit() and directory.is_dir() and not directory.is_symlink(), "job or directory")
    dest = directory / f"check_solve_trial_{task}.json"
    require(not dest.exists() and not dest.is_symlink(), "output exists")
    report = dict(replay(task, trial), job=job, code=digest(Path(__file__).read_bytes()))
    pending = dest.with_suffix(f".{job}.part")
    with pending.open("x") as out:
        out.write(json.dumps(report, allow_nan=False, indent=2) + "\n")
    os.link(pending, dest)
    pending.unlink()
    print("PASS", dest.name, digest(dest.read_bytes()), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
