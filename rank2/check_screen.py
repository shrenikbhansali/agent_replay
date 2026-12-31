"""Verify the WMT26 screen comparison after both aggregate artifacts are promoted.

rank2/cpu.sh python3 -B -m rank2.check_screen --forecast-sha HEX --assessment-sha HEX

The sole data reader also runs the original historical replay as an access
gate. The checks below never use its selections, utilities or interval code.
No assessment grades or per-screen keys are written.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
FORECAST = ROOT / "prereg/rank2_screen_forecast.json"
ASSESSMENT = ROOT / "rank2/evidence/screen_assessment.json"
ROSTER = tuple(("867652 869543 869546 869552 870859 871400 871401 872328 873002 876271 "
                "gemini gemma gemma4_no_thinking qwen qwen36_no_thinking "
                "xcomet_xl_no_ref xcomet_xxl_no_ref").split())
CORE = {"eng_Latn~arz_Arab", "eng_Latn~ind_Latn", "eng_Latn~tha_Thai", "zho_Hans~jpn_Jpan"}
LOCAL = ("pdp", "occurrence", "weighted", "pair", "utility")
MAIN = ("U3_U-PDP", "U3_U-Pair", "U2_Pair-U")
SOURCES = {"english": "eng_Latn", "czech": "ces_Latn"}
DRAWS, SEED = 16384, 2026123202


def _require(test, message):
    if not test:
        raise ValueError(message)


def _unique(entries):
    obj = dict(entries)
    _require(len(obj) == len(entries), "duplicate JSON key")
    return obj


def _gate(forecast_sha, assessment_sha):
    if not __debug__:
        raise RuntimeError("enable assertions for the screen reader")
    pins = (forecast_sha, assessment_sha)
    if not all(isinstance(x, str) and re.fullmatch(r"[a-f0-9]{64}", x) for x in pins):
        raise PermissionError("two explicit lowercase SHA-256 digests required")
    raw = []
    for path, expected in zip((FORECAST, ASSESSMENT), pins):
        if path.is_symlink() or not path.is_file():
            raise PermissionError("missing promoted file")
        data = path.read_bytes()
        if sha256(data).hexdigest() != expected:
            raise PermissionError("incorrect promoted file digest")
        raw.append(data)
    lock, result = [json.loads(data, object_pairs_hook=_unique) for data in raw]
    json.dumps([lock, result], allow_nan=False)
    _require(lock["sealed"] is True and lock["schema"] == "wmt26-observed-triples-v1"
             and result["forecast"] == forecast_sha and result["pins"] == lock["pins"]
             and result["seed"] == SEED and result["draws"] == DRAWS
             and all(isinstance(z["job"], str) and z["job"].isdigit() for z in (lock, result)),
             "inconsistent promotion")
    keys = lock["panels"].keys()
    sel = lock["selection"]
    _require(keys == result["assessment"].keys() == result["details"].keys()
             == sel["policies"].keys() == sel["history"].keys() and sel["keys"] == list(MAIN)
             and not CORE.intersection(keys)
             and Counter(k.split("~")[0] for k in keys) == {"eng_Latn": 14, "ces_Latn": 3},
             "incorrect direction set")
    for key in keys:
        future = lock["panels"][key]["future"]
        opened = result["assessment"][key]
        _require(future["labels"] is None and future["scores"] is None
                 and opened["scores"] and opened["labels"]
                 and dict(opened, labels=None, scores=None) == future
                 and all(tuple(v["judges"]) == ROSTER for v in lock["panels"][key].values()),
                 "roster or assessment alignment")
    return lock, result


def _alignment(pairs, lock, result):
    _require(pairs.keys() == lock["panels"].keys(), "direction alignment")
    groups = [set(), set()]
    items = {}
    for key, (a, b) in pairs.items():
        _require(a.desc() == lock["panels"][key]["history"]
                 and b.desc() == result["assessment"][key]
                 and a.systems == b.systems and a.judges == b.judges == ROSTER,
                 "opened arrays differ from registered descriptors")
        for i, p in enumerate((a, b)):
            _require(p.direction == key and p.side == ("select", "assess")[i] and p.n > 0
                     and (p.source != "ces_Latn" or p.clean.all()), "wrong split or source flags")
            groups[i].update(p.group)
            for item, group in zip(p.item, p.group):
                _require(items.setdefault(item, (key, group)) == (key, group), "item reassignment")
    _require(not groups[0].intersection(groups[1]), "linked group leakage")
    support = {}
    for i, (side, expected) in enumerate([("select", (15485, 205)), ("assess", (16066, 218))]):
        n = sum(v[i].n for v in pairs.values())
        _require((n, len(groups[i])) == expected, "registered support changed")
        for g in groups[i]:
            split = sha256(("acl-ranking-wmt26-0"+g).encode()).digest()[0] // 128
            _require(split == i, "incorrect linked split")
        support[side] = dict(screens=n, groups=len(groups[i]))
    return support


class Checks:
    def __init__(self):
        self.count = 0
        self.error = 0.

    def close(self, actual, expected, label, atol=1e-9):
        a, b = np.asarray(actual, float), np.asarray(expected, float)
        _require(a.shape == b.shape, label)
        err = float(np.abs(a-b).max())
        _require(err <= atol, label)
        self.error = max(self.error, err)
        self.count += a.size

    def intervals(self, actual, expected):
        for key, stats in actual.items():
            self.close(list(stats.values()), [expected[key][k] for k in stats], "interval "+key)


def _weights(p):
    by_group = defaultdict(set)
    sizes = Counter(zip(p.group, p.item))
    for g, i in sizes:
        by_group[g].add(i)
    return np.array([1/(len(by_group)*len(by_group[g])*sizes[g, i])
                     for g, i in zip(p.group, p.item)])


def _cosine(x, y):
    v, h = np.asarray(x, np.longdouble), np.asarray(y, np.longdouble)
    dot = (v*h[:, None]).sum(0)
    norm = np.sqrt((v*v).sum(0)*(h*h).sum())
    return np.divide(dot, norm, out=np.zeros_like(dot), where=norm > 0).astype(float)


def _distinct_pdp(p):
    """Aggregate each ordered endpoint on exactly its pair's common screens."""
    cells, frequency = {}, Counter()
    pairs = defaultdict(list)
    for idx, (item, systems) in enumerate(zip(p.item, p.s)):
        for col, system in enumerate(systems):
            key = (item, system)
            frequency[key] += 1
            score = p.x[idx, col]
            _require(np.array_equal(cells.setdefault(key, score), score),
                     "evaluator score changed across screens")
            for earlier in range(col):
                pairs[item, systems[earlier], system].append((p.y[idx, earlier], p.y[idx, col]))
    dx, dy = [], []
    for (i, a, b), values in pairs.items():
        left, right = zip(*values)
        dx.append(cells[i, a] - cells[i, b])
        dy.append(math.fsum(left)/len(left) - math.fsum(right)/len(right))
    counts = Counter(map(len, pairs.values()))
    support = dict(screens=p.n, items=len(set(p.item)), item_systems=len(cells),
                   repeated_item_systems=sum(v > 1 for v in frequency.values()),
                   pair_occurrences=sum(map(len, pairs.values())), distinct_pairs=len(pairs),
                   ordered_differences=2*len(pairs), repeated_pairs=len(pairs)-counts[1],
                   extra_pair_screens=3*p.n-len(pairs),
                   multiplicity={str(k): v for k, v in counts.items()})
    # Pearson on the explicitly sign-duplicated differences has both means zero.
    return _cosine(np.vstack((dx, np.negative(dx))), np.r_[dy, np.negative(dy)]), support


def _screen_pdp(p, w):
    """All three pair differences give 3 times the centered screen inner product."""
    def centered(x):
        z = x.astype(np.longdouble)-x[:, :1]
        return z-z.mean(1, keepdims=True)
    scale = np.sqrt(w)[:, None]
    return _cosine((centered(p.x)*scale[:, :, None]).reshape(-1, len(p.judges)),
                   (centered(p.y)*scale).ravel())


def _payoffs(p):
    """Count the sixths of probability for each candidate from its weak rank."""
    x = p.x
    wins = sum(x > x[:, i:i+1] for i in range(3))
    ties = sum(x == x[:, i:i+1] for i in range(3))
    pair = 2*wins + ties - 1
    triple = (wins+ties == 3)*(6//ties)
    _require((pair.sum(1) == 6).all() and (triple.sum(1) == 6).all(), "invalid lottery")
    y = p.y[:, :, None]
    return (pair*y).sum(1)/6, (triple*y).sum(1)/6, triple


def _history(p):
    w = _weights(p)
    q, t, _ = _payoffs(p)
    pdp, counts = _distinct_pdp(p)
    values = dict(pdp=pdp, occurrence=_screen_pdp(p, np.ones(p.n)), weighted=_screen_pdp(p, w),
                  pair=w@q, utility=w@t, uniform=t.mean(0))
    choice = {k: next(i for i, x in enumerate(v) if x >= max(v)-1.e-12)
              for k, v in values.items()}
    return values, choice, counts


def _contrasts(q, t, policy):
    best, raw, pair = (policy[k] for k in ("utility", "pdp", "pair"))
    return {MAIN[0]: t[..., best]-t[..., raw], MAIN[1]: t[..., best]-t[..., pair],
            MAIN[2]: q[..., pair]-q[..., best]}


def _outcomes(p, policy):
    q, t, tickets = _payoffs(p)
    rows = _contrasts(q, t, policy)
    for k, pos in policy.items():
        rows["U2/"+k], rows["U3/"+k] = q[:, pos], t[:, pos]
    for prev, k in zip(LOCAL, LOCAL[1:]):
        rows["path/"+k+"-"+prev] = rows["U3/"+k]-rows["U3/"+prev]
    a, b = tickets[:, :, policy["utility"]], tickets[:, :, policy["pdp"]]
    diff = rows[MAIN[0]]
    rows.update(TV=1-np.minimum(a, b).sum(1)/6, gain=diff.clip(min=0), loss=(-diff).clip(min=0),
                grade=(abs(diff) > 1.e-12).astype(float))
    for k, val in (("utility", a), ("pdp", b)):
        rows["tie/"+k] = ((val > 0).sum(1) > 1).astype(float)
        rows["first/"+k] = p.y[np.arange(p.n), (val > 0).argmax(1)]
    rows["first"] = rows["first/utility"]-rows["first/pdp"]
    rows["U3/oracle"], rows["U3/random"] = p.y.max(1), p.y.mean(1)
    rows["U3/spread"] = np.ptp(p.y, axis=1)
    w = _weights(p)
    return rows, w@q, w@t


def _intervals(data, draws, mode="group"):
    """Reweight compressed strata, sharing each draw across all directions."""
    offsets = {"group": 0, "both": 1, "rater": 2, "uniform": 0}
    rng = np.random.Generator(np.random.PCG64(SEED+offsets[mode]))
    by = {"both": ("group", "rater"), "rater": ("rater",)}.get(mode, ("group",))
    banks = []
    for attr in by:
        keys = sorted({s for p, _ in data.values() for s in getattr(p, attr)})
        banks.append((dict(zip(keys, range(len(keys)))), rng.standard_exponential((draws, len(keys)))))
    fields = list(next(iter(data.values()))[1])
    estimates = np.zeros((draws+1, len(fields)))
    for lp in sorted(data):
        p, rows = data[lp]
        weights = np.full(p.n, 1/p.n) if mode == "uniform" else _weights(p)
        strata = list(zip(*(getattr(p, key) for key in by)))
        ids = {s: j for j, s in enumerate(sorted(set(strata)))}
        ix = [ids[s] for s in strata]
        den = np.bincount(ix, weights)
        num = np.stack([np.bincount(ix, weights*rows[k]) for k in fields], axis=1)
        estimates[0] += num.sum(0) / den.sum()
        picks = [[lookup[s[j]] for s in ids] for j, (lookup, _) in enumerate(banks)]
        for start in range(0, draws, 1024):
            sl = slice(start, start+1024)
            mult = banks[0][1][sl, picks[0]]
            if len(by) == 2:
                mult *= banks[1][1][sl, picks[1]]
            estimates[1:][sl] += (mult @ num)/(mult @ den)[:, None]
    estimates *= 100 / len(data)
    estimates[1:].sort(axis=0)
    # 1-indexed bootstrap with point estimate in row zero.
    cut = (draws+1)//40
    _require(cut > 0 and np.isfinite(estimates).all(), "invalid draws")
    return {k: dict(point=float(estimates[0, j]), lower=float(estimates[cut, j]),
                    upper=float(estimates[-cut, j])) for j, k in enumerate(fields)}


def _subsets(data, result, draws, checks):
    out = {}
    for mode in ("uniform", "rater", "both"):
        out[mode] = _intervals(data, draws, mode)
        checks.intervals(out[mode], result["subsets"][mode])
    for name in ("nonblank", "clean", "english", "czech"):
        kept, support = {}, {}
        for k, (p, rows) in data.items():
            keep = (np.full(p.n, p.source == SOURCES[name]) if name in SOURCES
                    else getattr(p, name))
            support[k] = dict(screens=int(keep.sum()), groups=len(set(p.group[keep])))
            if keep.any():
                kept[k] = p.subset(keep), {label: v[keep] for label, v in rows.items()}
        _require(support == result["support"][name], "subset membership")
        if kept:
            out[name] = _intervals(kept, draws)
            checks.intervals(out[name], result["subsets"][name])
        else:
            _require(result["subsets"][name] is None, "empty subset")
            out[name] = None
    return out


def verify(pairs, selection, result, draws=DRAWS):
    """Check numerical tables after read authorization, or on synthetic fixtures."""
    checks = Checks()
    data, main, audit = {}, {}, {}
    changed = Counter({k: 0 for k in LOCAL})
    _require(result["seed"] == SEED and result["draws"] == draws, "wrong draws")
    for lp, (a, b) in sorted(pairs.items()):
        ref = selection["history"][lp]
        details = result["details"][lp]
        obj, policy, counts = _history(a)
        _require(counts == ref["support"], "historical pair support")
        for k, v in obj.items():
            checks.close(v, ref["objectives"][k], "objective "+k, atol=1e-11)
            _require(policy[k] == selection["policies"][lp][k], "historical choice "+k)
        delta = list(_contrasts(obj["pair"], obj["utility"], policy).values())
        checks.close(delta, ref["contrasts"], "historical differences", atol=1e-11)
        checks.close(np.asarray(delta)*100, details["historical"]["contrasts"], "apparent")
        switch = {k: policy[k] != policy["utility"] for k in LOCAL}
        _require(switch == details["changed"], "historical switching")
        changed.update(switch)
        rows, pair, triple = _outcomes(b, policy)
        checks.close(pair*100, details["fixed_two"], "all pair utilities")
        checks.close(triple*100, details["fixed_three"], "all triple utilities")
        w = _weights(b)
        checks.close([100*(w@v) for v in rows.values()],
                     [details["expected"][k] for k in rows], "directional estimates")
        data[lp] = b, rows
        main[lp] = b, {k: rows[k] for k in MAIN}
        stats = _intervals({lp: main[lp]}, draws)
        checks.intervals(stats, details["uncertainty"])
        audit[lp] = dict(choices={k: a.judges[v] for k, v in policy.items()},
                         support=counts, screens=b.n, groups=len(set(b.group)), intervals=stats)
    _require(dict(changed) == result["switching"], "switch total")
    for lp in audit:
        for k in MAIN:
            x = [z["intervals"][k]["point"] for key, z in audit.items() if key != lp]
            checks.close(math.fsum(x)/len(x), result["leave_one_out"][lp][k], "leave one out")
    stats = _intervals(data, draws)
    checks.intervals(stats, result["full"])
    primary = {k: stats[k] for k in MAIN}
    checks.intervals(primary, result["primary"])
    success = [primary[k]["lower"] > 0 for k in MAIN]
    tests = dict(primary=success[0], width=all(success))
    _require(tests == result["tests"], "claim disagreement")
    subsets = _subsets(main, result, draws, checks)
    return dict(primary=primary, tests=tests, full_checked=stats, directions=audit,
                switching=dict(changed), subsets=subsets, seed=SEED, draws=draws,
                numeric_checks=int(checks.count), maximum_absolute_error=checks.error)


def audit(forecast_sha, assessment_sha):
    lock, result = _gate(forecast_sha, assessment_sha)
    from rank2 import screen_panel as reader
    _require(reader.FORECAST == FORECAST and reader.pins() == lock["pins"], "registered pins")
    pairs = reader.read(assess=True)
    _gate(forecast_sha, assessment_sha)
    support = _alignment(pairs, lock, result)
    checked = verify(pairs, lock["selection"], result)
    _require(reader.pins() == lock["pins"], "pins changed during audit")
    _gate(forecast_sha, assessment_sha)
    return dict(forecast=forecast_sha, assessment=assessment_sha, enrollment=support,
                forecast_job=lock["job"], assessment_job=result["job"],
                code=sha256(Path(__file__).read_bytes()).hexdigest(),
                units="100 times mean probabilities, grades or differences", **checked)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forecast-sha", required=True)
    parser.add_argument("--assessment-sha", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    job = os.environ["SLURM_JOB_ID"]
    dest = Path(os.environ["RANK_PRIVATE"])
    _require(job.isdigit() and dest.resolve() == (ROOT/".bench/rank2"/job).resolve()
             and not dest.is_symlink() and dest.is_dir() and not dest.stat().st_mode & 0o077,
             "private job directory required")
    path = dest/"check_screen.json"
    _require(not path.is_symlink() and not path.exists(), "existing destination")
    checked = audit(args.forecast_sha, args.assessment_sha)
    payload = json.dumps(dict(job=job, **checked), indent=2, allow_nan=False)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(payload+"\n")
    print("PASS", checked["numeric_checks"], checked["maximum_absolute_error"])


if __name__ == "__main__":
    main()
