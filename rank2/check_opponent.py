"""Independent WMT22 replay. python3 -B -m rank2.check_opponent after promotion.

Reuses authenticated enrollment and the rational public-table proof reader.
The two stages below recompute historical choice, transfer and certificates
without loading the experiment's numerical routines or its private choices.
"""
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction as Q
from itertools import groupby
import json
from math import comb, isfinite, lcm
import os
from pathlib import Path

import numpy as np

from rank2 import opponent_enroll as e, reader


ROOT = e.ROOT
TRIAL = ROOT / "prereg/rank2_opponent_trial.md"
HISTORY = ROOT / "prereg/rank2_opponent_history.json"
REPORTS = ROOT / "prereg/rank2_opponent_reports.json"
ASSESS = e.EVIDENCE / "opponent_assess.json"
RULES = ("design", "powers", "even", "end", "pair")
SEED, DRAWS = 2026123251, 20000
LIMIT = Q(1, 1000)


def require(condition, msg):
    if not condition:
        raise ValueError("opponent replay failed: " + msg)


def relative(path):
    return str(path.relative_to(ROOT))


def released():
    """Reject missing or stale public locks before opening any private inputs."""
    paths = [TRIAL, e.MANIFEST, HISTORY, REPORTS, ASSESS]
    require(__debug__ and all(f.is_file() and not f.is_symlink() for f in paths),
            "need assertions, both locks and promoted assessment")
    hashes = {relative(f): e.sha(f) for f in paths}
    objects = []
    for i, f in enumerate(paths[2:], 2):
        record = json.loads(f.read_bytes())
        pins = record["pins"]
        require(record["job"].isdigit() and all(pins[relative(a)] == hashes[relative(a)]
                                               for a in paths[:i]), "unlinked releases")
        for name, value in pins.items():
            path = ROOT / name
            require(path.resolve().is_relative_to(ROOT) and not path.is_symlink()
                    and e.sha(path) == value, "changed input")
        require(set(record["directions"]) == set(e.LPS), "language directions")
        objects.append(record)
    for f in ("check_opponent", "opponent_enroll", "reader", "short_table"):
        path = ROOT / "rank2" / (f + ".py")
        hashes[relative(path)] = e.sha(path)
    return hashes, *objects


def matrix(stream, systems, indexes, n):
    """Use system-specific ordinals. Decode only enrolled coordinates."""
    col = {name.encode(): j for j, name in enumerate(systems)}
    row = {ix: i for i, ix in enumerate(indexes)}
    require(len(col) == len(systems) and len(row) == len(indexes), "duplicate identities")
    ans = [[None] * len(col) for _ in row]
    count = Counter()
    for line in stream:
        fields = line.split()
        require(len(fields) == 2, "score schema")
        name, raw = fields
        if name in col:
            pos = count[name]
            count[name] += 1
            if pos in row:
                try:
                    x = Decimal(raw.decode("ascii"))
                except (UnicodeError, InvalidOperation):
                    raise ValueError("invalid score") from None
                require(x.is_finite(), "nonfinite observed score")
                ans[row[pos]][col[name]] = x
    require(all(count[s] == n for s in col) and all(None not in a for a in ans), "coverage")
    return ans


@dataclass(frozen=True)
class Panel:
    groups: tuple
    auc: tuple
    curve: tuple
    top: tuple
    scale: int


def summarize(groups, grades, metrics):
    """Integrate uniform ties by conditioning on the highest sampled block.

    There are C(b+m,k)-C(b,k) subsets touching a block of size m with b
    strictly lower slots and no higher slot. Every block member has equal
    chance to win. Accumulate integer totals before dividing once per k.
    """
    n, size = len(groups), len(grades[0])
    scale = lcm(*range(1, size + 1))
    choose = [[comb(t, k) for k in range(1, size + 1)] for t in range(size+1)]
    auc, curve, tops = [], [], []
    require(n == len(grades) and all(len(y) == size and set(y) <= {0, 1} for y in grades),
            "binary grade shape")
    for scores in metrics:
        wins, mixed = Q(0), 0
        rank_counts, top = Counter(), []
        for y, s in zip(grades, scores, strict=True):
            require(len(s) == size, "score width")
            good = [s[i] for i in range(size) if y[i]]
            bad = [s[i] for i in range(size) if not y[i]]
            if good and bad:
                twos = sum(int(a > b) + int(a >= b) for a in good for b in bad)
                wins += Q(twos, 2 * len(good) * len(bad))
                mixed += 1
            low = 0
            for _, ids in groupby(sorted(range(size), key=s.__getitem__), key=s.__getitem__):
                block = list(ids)
                high = low + len(block)
                units = (scale // len(block)) * sum(int(y[i]) for i in block)
                # Telescope the two binomial coefficients in a common integer basis.
                rank_counts[high] += units
                rank_counts[low] -= units
                low = high
            top.append(units)
        require(mixed and len(top) == n, "no mixed-grade segments")
        vals = tuple(Q(sum(c * choose[t][k] for t, c in rank_counts.items()),
                       n * scale * choose[size][k]) for k in range(size))
        require(vals[0] == Q(sum(int(sum(y)) for y in grades), size*n)
                and vals[-1] == Q(sum(top), scale*n), "curve endpoints")
        auc.append(wins / mixed)
        curve.append(vals)
        tops.append(tuple(top))
    return Panel(tuple(groups), tuple(auc), tuple(curve), tuple(tops), scale)


def panels(lp, n, rows):
    systems = e.systems(lp)
    require(len(systems) == e.WIDTH[lp] and e.judges(lp) == e.JUDGES, "roster")
    ix = [r.index for r in rows]

    def load(path):
        with path.open("rb") as f:
            return matrix(f, systems, ix, n)
    human = load(e.human(lp))
    require(max(max(row) for row in human) == 0, "MQM orientation or missing zeros")
    binary = [[int(q == 0) for q in row] for row in human]
    metrics = [load(e.metric(lp, judge)) for judge in e.JUDGES]
    for history in (True, False):
        take = [i for i, r in enumerate(rows) if r.history == history]
        yield summarize([rows[i].component for i in take], [binary[i] for i in take],
                        [[m[i] for i in take] for m in metrics])


def historical(panel, names):
    def best(x, tol=Q(0)):
        high = max(x)
        return min((j for j, v in enumerate(x) if high - v <= tol), key=names.__getitem__)
    out = {"auc": best(panel.auc, Q(1, 10**12))}
    for key, k in (("two", 2), ("four", 4), ("eight", 8), ("full", len(panel.curve[0]))):
        out[key] = best([v[k-1] for v in panel.curve])
    return out


def transfer(data, picks, draws=DRAWS):
    """Integer component sums through every replicate, one joint resampling."""
    components = sorted({g for panel in data.values() for g in panel.groups})
    pos = {g: j for j, g in enumerate(components)}
    g = len(pos)
    a = np.zeros((g, len(data), 2), dtype=np.int64)
    point, scales = Q(0), []
    for col, (lp, panel) in enumerate(data.items()):
        direct, pair = (picks[lp][k] for k in ("full", "auc"))
        point += (panel.curve[direct][-1] - panel.curve[pair][-1]) / len(data)
        scales.append(panel.scale)
        require(g * len(panel.groups) * panel.scale < 2**53, "aggregate range")
        for key, x, z in zip(panel.groups, panel.top[direct], panel.top[pair], strict=True):
            a[pos[key], col, 0] += 1
            a[pos[key], col, 1] += x - z
    rng = np.random.Generator(np.random.PCG64(SEED))
    ids = rng.integers(0, g, size=(draws, g))
    gains = np.empty(draws)
    for start in range(0, draws, 128):
        ix = ids[start:start+128]
        sampled = a[ix].sum(1)
        require((sampled[:, :, 0] > 0).all(), "empty bootstrap direction")
        gains[start:start+len(ix)] = (sampled[:, :, 1] / (sampled[:, :, 0] * scales)).mean(1)
    return point, np.percentile(gains, (2.5, 97.5))


def audit(rule, record, proof, curve, names):
    """One disclosed table only. Verify its actions before comparing with hidden budgets."""
    table = record["table"]
    t = len(curve[0])
    fixed = {"powers": [2, 4, 8], "even": [2, (t+2)//2, t], "end": [2, 4, t], "pair": [2]}
    ks = table["indices"]
    require(table["t"] == t and table["models"] == list(names), "reader roster")
    require(ks == fixed[rule] if rule in fixed else
            rule == "design" and len(ks) == 3 and ks[0] == 2 < ks[1] < ks[2] <= t, "columns")
    bounds = reader.verify(table, proof)
    result = reader.decisions(table, proof)
    require([a["choice"] for a in result["chosen"]] == record["picks"]
            and all(record[key] == result[key]["choices"] for key in ("log", "linear")),
            "reading choices")
    for j, row in enumerate(curve):
        require(Q(table["f1"]) == row[0] and [round(row[k-1]*10000) for k in ks] == table["display"][j],
                "printed coordinates")
        require(all(lo <= z <= hi for (lo, hi), z in zip(bounds[j], row[1:], strict=True)),
                "true utility outside certificate")
    gaps, losses = [], []
    for i, choice in enumerate(result["chosen"]):
        costs = []
        for j in range(len(names)):
            lo = bounds[j][i][0]
            costs.append(max([Q(0)] + [other[i][1] - lo for r, other in enumerate(bounds) if r != j]))
        selected = min(range(len(names)), key=lambda j: (costs[j], names[j]))
        loss = max(row[i+1] for row in curve) - curve[selected][i+1]
        require(selected == choice["choice"] and costs[selected] == Q(choice["worst"])
                and 0 <= loss <= costs[selected], "minimax bound")
        gaps.append(costs[selected])
        losses.append(loss)
    return dict(count=sum(x <= LIMIT for x in gaps), max_bound=max(gaps), max_loss=max(losses))


def proof_file(job, lp, rule, record):
    path = e.MT / job / f"{lp}_{rule}.json"
    require(path.is_file() and not path.is_symlink() and e.sha(path) == record["proof"], "proof hash")
    proof = json.loads(path.read_bytes())
    require(e.sha(path) == record["proof"], "proof changed")
    return proof


def replay():
    digest, history, reports, assess = released()
    enrollment, ordered = e.verify()
    tests, choice, hist_groups, n = {}, {}, set(), 0
    counts = {key: [] for key in RULES}
    errors, proofs = {}, {}
    for lp in e.LPS:
        train, test = panels(lp, enrollment["panels"][lp]["n"], ordered[lp])
        hist_groups.update(train.groups)
        n += len(train.groups)
        tests[lp] = test
        choice[lp] = historical(train, e.JUDGES)
        expected = history["directions"][lp]["picks"]
        require(all(expected[k] == v for k, v in choice[lp].items()), "historical winner")
        actual = np.asarray(test.curve, dtype=float)
        target = np.asarray(assess["directions"][lp]["curve"], dtype=float)
        require(target.shape == actual.shape, "curve shape")
        errors[lp] = float(np.max(np.abs(target - actual)))
        for rule in RULES:
            record = reports["directions"][lp][rule]
            proof = proof_file(reports["job"], lp, rule, record)
            proofs[f"{lp}/{rule}"] = record["proof"]
            counts[rule].append(audit(rule, record, proof, test.curve, e.JUDGES))

    test_groups = {g for p in tests.values() for g in p.groups}
    require((n, len(hist_groups), sum(len(p.groups) for p in tests.values()), len(test_groups))
            == (2546, 201, 1958, 195) and not test_groups & hist_groups, "assessment membership")
    point, ci = transfer(tests, choice)
    errors["gain"] = abs(float(point) - assess["primary"]["gain"])
    interval = np.asarray(assess["primary"]["interval"], dtype=float)
    require(interval.shape == (2,), "gain interval shape")
    errors["interval"] = float(np.max(np.abs(ci-interval)))
    for rule, records in counts.items():
        target = assess["certified"][rule]
        require(target["count"] == sum(z["count"] for z in records), "certified count")
        for key in ("max_bound", "max_loss"):
            errors[rule + "/" + key] = abs(float(max(z[key] for z in records)) - target[key])
    require(all(isfinite(v) and v <= 1e-12 for v in errors.values()), "aggregate tolerance")
    require(released()[0] == digest, "inputs changed")
    return dict(passed=True, pins=digest, proofs=proofs, draws=DRAWS, seed=SEED,
                history_groups=len(hist_groups), assessment_groups=len(test_groups),
                verified_reports=len(proofs), verified_winners=sum(len(p) for p in choice.values()),
                checked_curve_cells=sum(len(e.JUDGES)*len(p.curve[0]) for p in tests.values()),
                max_abs_error=max(errors.values()))


def main():
    job = os.environ["SLURM_JOB_ID"]
    require(job.isdigit(), "job ID")
    file = Path(os.environ["RANK_PRIVATE"]) / "check_opponent.json"
    require(not file.exists() and not file.is_symlink(), "existing output")
    record = dict(job=job, **replay())
    part = file.with_suffix(".part")
    with part.open("x") as f:
        f.write(json.dumps(record, indent=2, allow_nan=False) + "\n")
    os.link(part, file)
    part.unlink()
    print("PASS", file.name, e.sha(file), flush=True)


if __name__ == "__main__":
    main()
