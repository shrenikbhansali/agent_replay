"""Independent checks of the main RAGTruth comparison and balanced schedules.

Run only after promotion of both artifacts, inside rank2/cpu.sh, with
python3 -m rank2.check_ground --forecast-sha HEX --assessment-sha HEX.
Only audit() can open data. The primary reader and forecast replay authorize
access. The calculations below use their own counting and resampling methods.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
from itertools import combinations
import json
import math
import os
from pathlib import Path
import re
import unicodedata

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FORECAST = ROOT/"prereg/rank2_ground_forecast.json"
ASSESSMENT = ROOT/"rank2/evidence/ground_assessment.json"
R = ["l1", "q17", "q4", "tulu"]
L = ["ms24", "o332", "q314"]
ALL = sorted(R+L)
FIELDS = dict(rm=R, direct=L, all=ALL)
VIEWS = ("q", "e", "w")
METRICS = ("main", "ignore_implicit", "no_abstention")
SEED, DRAWS = 2026123193, 16384
ROWS = tuple(combinations(range(6), 3))


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _token(x):
    return _digest(np.asarray(x, dtype="<i4").tobytes(order="C"))


def _unique(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("repeated JSON key")
    return dict(pairs)


def _gate(forecast, assessment):
    if not __debug__:
        raise RuntimeError("enable assertions")
    if not all(isinstance(v, str) and re.fullmatch("[0-9a-f]{64}", v) for v in (forecast, assessment)):
        raise PermissionError("two lowercase SHA-256 digests required")
    records = []
    for path, pin in [(FORECAST, forecast), (ASSESSMENT, assessment)]:
        if path.is_symlink() or not path.is_file():
            raise PermissionError("missing promoted artifact")
        raw = path.read_bytes()
        if _digest(raw) != pin:
            raise PermissionError("artifact digest mismatch")
        records.append(json.loads(raw, object_pairs_hook=_unique))
    f, z = records
    if (f.get("sealed") is not True or f["assessment"]["grades"] is not None
            or z.get("lock") != forecast or z["draws"] != DRAWS or z["seed"] != SEED):
        raise PermissionError("inconsistent assessment or forecast")
    return f, z


class Checks:
    def __init__(self):
        self.maximum = 0.
        self.count = 0

    def close(self, x, y, name):
        a, b = np.asarray(x, float), np.asarray(y, float)
        assert a.shape == b.shape, name
        delta = float(np.max(np.abs(a-b)))
        assert delta < 1.e-9, name
        self.maximum = max(delta, self.maximum)
        self.count += a.size


def _units(labels):
    """Integer units give each primary component the same total weight."""
    size = Counter(labels)
    lcm = math.lcm(*size.values())
    return np.array([lcm//size[g] for g in labels], dtype=object)


def _count(units, values):
    return np.tensordot(units, np.asarray(values, dtype=np.int64), axes=1)


def _audit_side(side):
    """Reconstruct all three grades from the authorized reader's status masks."""
    f = side.indicators
    def standard(x):
        v = unicodedata.normalize("NFKC", x).casefold()
        return re.sub(r"\s+", " ", v).strip().rstrip("!?. ") == "unable to answer based on given passages"
    length = np.array([[len(s.strip()) for s in row] for row in side.answers])
    abstain = np.array([[standard(s) for s in row] for row in side.answers])
    assert np.array_equal(length, f["length"]) and np.array_equal(length == 0, f["blank"])
    assert np.array_equal(abstain, f["abstention"])
    assert np.all(sum(f[k].astype(int) for k in ("good", "incorrect_refusal", "truncated")) == 1)
    ok = f["good"] & (length > 0)
    assert np.all(~f["has_span"] | ok)
    assert np.all(~f["has_implicit"] | f["has_span"])
    assert np.all(~f["implicit_only"] | f["has_implicit"])
    success = ok & ~f["has_span"]
    assert np.array_equal(f["accepted_abstention"], success & abstain)
    marks = [success, ok & (~f["has_span"] | f["implicit_only"]), success & ~abstain]
    for metric, arr in zip(METRICS, marks):
        assert np.array_equal(arr, side.grades[metric]), metric
    twins = [success[i, j] != success[i, k] for i, row in enumerate(side.answers)
             for j, k in combinations(range(6), 2) if row[j] == row[k]]
    proxy = (abstain & success).any(axis=1)
    return dict(rows=len(length), slots=length.size,
                counts={k: int(np.count_nonzero(v)) for k, v in f.items() if k != "length"},
                identical_pairs=len(twins), conflicting_pairs=int(sum(twins)),
                rows_accepted_abstention=int(sum(proxy)),
                rows_refusal_conflict=int(sum(proxy & f["incorrect_refusal"].any(axis=1))))


def _pair(scores, y, units):
    """Integer accuracy sweep over all 15 comparisons, including grade ties."""
    step = defaultdict(int)
    total = 0
    for s, g, w in zip(scores, y, units):
        for i, j in combinations(range(6), 2):
            correct = int(np.sign(s[i]-s[j]) == np.sign(g[i]-g[j]))
            total += w*correct
            if s[i] != s[j]:
                step[abs(float(s[i]-s[j]))] += w*(int(g[i] == g[j])-correct)
    opt, threshold = total, 0.
    for key in sorted(step):
        total += step[key]
        if total > opt:
            opt, threshold = total, float(key)
    return opt, threshold


def _fit(a, spec, system_names, check):
    w = _units(a.groups)
    totals = _count(w, a.y)
    seq = sorted(range(6), key=lambda j: (-totals[j], system_names[j]))
    assert seq == spec["order"], "historical order"
    check.close(totals/sum(w), spec["means"], "historical means")
    hist = [_pair(a.scores["q"][t], a.y, w) for t in R]
    counts, thresholds = zip(*hist)
    selected = R[counts.index(max(counts))]
    fit = spec["selection"]
    assert fit["tags"] == R and fit["P"] == selected, "pairwise model selection"
    check.close([v/(15*sum(w)) for v in counts], fit["agreement"], "pairwise agreement")
    assert list(thresholds) == fit["threshold"], "pairwise thresholds"
    return seq, selected, dict(order=seq, wins=totals.tolist(), denominator=sum(w), P=selected,
                               rewards=R, correct_pairs=list(counts), pairs=15*sum(w))


def _actions(score, menus):
    # Python max preserves the first occurrence, including in a tied triple.
    return np.asarray([[max(items, key=line.__getitem__) for items in menus] for line in score])


def _words(text):
    return set(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def _consensus(b, seq):
    out = []
    for row in b.answers:
        w = list(map(_words, row))
        dice = [[2*len(u & v)/max(1, len(u)+len(v)) for v in w] for u in w]
        choices = [seq[0]]
        for n in range(2, 7):
            pool = seq[:n]
            mean = {i: math.fsum(dice[i][j] for j in pool if j != i)/(n-1) for i in pool}
            choices.append(next(i for i in pool if max(mean.values())-mean[i] <= 1.e-12))
        out.append(choices)
    return out


def _policies(b, main, seq):
    menus = [seq[:i] for i in range(1, 7)]
    consensus = _token(_consensus(b, seq))
    acts = {}
    for k in VIEWS:
        expected = main["plans"][k]["actions"]
        assert expected["consensus"] == consensus, "prefix consensus"
        if k != "q":
            overlap = []
            for row, text in zip(b.answers, b.passage[k], strict=True):
                tokens = _words(text)
                overlap.append([len(a & tokens)/max(1, len(a)) for a in map(_words, row)])
            assert _token(_actions(overlap, menus)) == expected["overlap"], "support baseline"
        acts[k] = {}
        for t in ALL:
            choice = _actions(b.scores[k][t], menus)
            assert _token(choice) == expected[t], "prefix actions"
            acts[k][t] = choice
    return acts


def _utilities(b, actions, selected, metric):
    rows = {}
    for name, tags in (("direct", L), ("P", [selected])):
        y = b.grades[metric]
        for k in VIEWS:
            ids = np.stack([actions[k][t] for t in tags], axis=1)
            vals = y[np.arange(len(y))[:, None, None], ids].sum(1)/len(tags)
            for key, j in (("H", 0), ("S", 3), ("A", 5)):
                rows[f"{name}/{k}_{key}"] = vals[:, j]
            rows[f"{name}/{k}_D"] = vals[:, 5]-vals[:, 3]
        for k in ("q", "w"):
            for key in ("S", "A", "D"):
                rows[f"{name}/e-{k}_{key}"] = rows[f"{name}/e_{key}"]-rows[f"{name}/{k}_{key}"]
    return rows


def _movements(b, actions, selected):
    proxy = b.indicators["accepted_abstention"].any(1)
    out = {}
    for name, tags in (("direct", L), ("P", [selected])):
        for k in VIEWS:
            ids = np.stack([actions[k][t] for t in tags], axis=1)
            old, new = ids[:, :, 3], ids[:, :, 5]
            at = np.arange(len(old))[:, None]
            delta = b.y[at, new] - b.y[at, old]
            cells = dict(change=old != new, gain=delta > 0, loss=delta < 0,
                         has_accepted_abstention=delta*proxy[:, None], other=delta*(~proxy[:, None]))
            for field, v in cells.items():
                out[f"moves/{name}/{k}_D_{field}"] = v.mean(1)
    return out


@lru_cache(None)
def layouts():
    """Examine all C(20,10) subsets. A base-16 digit counts each of the 15 pairs."""
    pairs = list(combinations(range(6), 2))
    codes = [sum(16**j for j, (a, b) in enumerate(pairs) if a in t and b in t) for t in ROWS]
    pair_target = 2*sum(16**j for j in range(15))
    out = tuple(c for c in combinations(range(20), 10)
                if sum(map(codes.__getitem__, c)) == pair_target)
    assert len(out) == 12 and all(sum(i in c for c in out) == 6 for i in range(20))
    assert all(sum(j in ROWS[i] for i in c) == 5 for c in out for j in range(6))
    assert _token(out) == "66538a03ea7426428e5882637b8650e1ec1a01bbff2d35b6fc36e59733e67562"
    return out


def _make_cube(side, k, seq):
    menus = [[seq[i] for i in triple] for triple in ROWS]
    picks = np.stack([_actions(side.scores[k][t], menus) for t in ALL], axis=-1)
    selected = side.y[np.arange(len(picks))[:, None, None], picks].astype(np.int64)
    incidence = np.array([[int(i in c) for i in range(20)] for c in layouts()])
    totals = incidence @ selected
    assert np.array_equal(totals.sum(1), 6*selected.sum(1))
    w = _units(side.groups)
    return picks, totals, _count(w, totals), 10*sum(w)


def _target(hist, judges):
    def key(pair):
        a, b = pair
        x = hist[a, judges[a]]-hist[a, judges[b]]
        y = hist[b, judges[b]]-hist[b, judges[a]]
        return min(x, y), x+y
    pairs = list(combinations(range(12), 2))
    best = max(map(key, pairs))
    ties = [c for c in pairs if key(c) == best]
    return list(ties[0]), len(ties)


def _triple_cell(history, future, prefix, tags, P, spec, detail, check):
    ix = [ALL.index(t) for t in tags]
    past, den = history[2][:, ix], history[3]
    now, denom = future[2][:, ix], future[3]
    assert spec["tags"] == tags and spec["incidence"] == _token(layouts())
    assert spec["scores"] == _token(history[0][:, :, ix])
    assert spec["actions"] == _token(future[0][:, :, ix])
    check.close(past*100/den, spec["history"], prefix+"history")
    check.close(now*100/denom, detail["assessment"], prefix+"assessment")
    judges = past.argmax(axis=1).tolist()
    uniform = int(past.sum(0).argmax())
    policy = uniform if tags == L else tags.index(P)
    high, low = int(past[:, policy].argmax()), int(past[:, policy].argmin())
    target, ties = _target(past, judges)
    assert (spec["choice"], spec["policy"], spec["uniform"], spec["high"], spec["low"],
            spec["scheduled"]) == (judges, policy, uniform, high, low, target), prefix+"decisions"
    assert detail["optima"] == now.argmax(axis=1).tolist()
    check.close(np.ptp(now, axis=0)*100/denom, detail["span"], prefix+"span")
    check.close(np.std(np.asarray(now, float)*100/denom, axis=0), detail["sd"], prefix+"sd")
    check.close((now.max(1).sum()-now.sum(0).max())*100/(12*denom),
                detail["hindsight_transfer"], prefix+"hindsight")
    optimal = sum(now[i, j] for i, j in enumerate(judges))
    check.close((optimal-now.sum(0).max())*100/(12*denom), detail["transfer"], prefix+"transfer")
    v = future[1][:, :, ix]
    own = sum(v[:, i, j] for i, j in enumerate(judges))/120
    other = sum(v[:, :, j].sum(axis=1) for j in judges)/1440
    fixed = v[:, :, uniform].sum(1)/120
    stats = dict(all_matched=own, all_crossed=other, all_gain=own-other,
                 all_uniform=fixed, all_vs_uniform=own-fixed,
                 high=v[:, high, policy]/10, low=v[:, low, policy]/10,
                 gap=(v[:, high, policy]-v[:, low, policy])/10)
    a, b = target
    i, j = judges[a], judges[b]
    correct = v[:, a, i]+v[:, b, j]
    wrong = v[:, a, j]+v[:, b, i]
    stats.update({"target/matched": correct/20, "target/crossed": wrong/20,
                  "target/gain": (correct-wrong)/20, "target/a": (v[:, a, i]-v[:, a, j])/10,
                  "target/b": (v[:, b, j]-v[:, b, i])/10})
    for r, tag in enumerate(tags):
        stats["target/against_"+tag] = (correct-v[:, a, r]-v[:, b, r])/20
    evidence = dict(tags=tags, history=past.tolist(), history_denominator=den,
                    assessment=now.tolist(), assessment_denominator=denom, choice=judges,
                    target=target, tied_targets=ties, matched=now[a, i]+now[b, j],
                    crossed=now[a, j]+now[b, i], target_denominator=2*denom)
    return {prefix+k: x for k, x in stats.items()}, evidence


def _triple_audit(a, b, seq, selected, lock, main, check):
    stats, evidence = {}, {}
    for k in VIEWS:
        history, future = _make_cube(a, k, seq), _make_cube(b, k, seq)
        for field, tags in FIELDS.items():
            name = k+"/"+field
            spec = lock["triples"][k][field]
            z, evidence[name] = _triple_cell(history, future, "triple/"+name+"/", tags,
                                              selected, spec, main["triples"][name], check)
            stats.update(z)
    return stats, evidence


def _resample(b, rows, draws, linked=False):
    """Aggregate contributions by multiplier group before sampling in chunks."""
    labels = b.donors if linked else b.groups
    column = {key: j for j, key in enumerate(sorted(set(labels)))}
    base = np.zeros(len(column))
    totals = np.zeros((len(column), len(rows)))
    weights = np.asarray(_units(b.groups), dtype=float)
    for label, w, x in zip(labels, weights, np.stack(list(rows.values()), axis=1)):
        i = column[label]
        base[i] += w
        totals[i] += w*x
    point = totals.sum(0)*100/base.sum()
    rng = np.random.default_rng(SEED)
    boot = np.empty((draws, len(rows)))
    for offset in range(0, draws, 512):
        segment = boot[offset:offset+512]
        m = rng.exponential(size=(len(segment), len(base)))
        segment[:] = (m@totals)*100/(m@base)[:, None]
    cut = (draws+1)//40
    assert 0 < cut < draws//2
    boot.sort(axis=0)
    return {k: dict(point=float(x), lower=float(y), upper=float(z))
            for k, x, y, z in zip(rows, point, boot[cut-1], boot[-cut])}


def _reconcile(b, ref, actual, linked, check):
    assert ref["n"] == len(b.index) and ref["linked"] == linked
    assert ref["units"] == len(set(b.donors if linked else b.groups))
    for name, record in actual.items():
        expected = ref["stats"][name]
        check.close(list(record.values()), [expected[k] for k in record], name)


def verify(a, b, names, lock, result, draws=DRAWS):
    """Compare opened synthetic or authorized aligned arrays to their aggregate reports."""
    check = Checks()
    assert len(names) == len(set(names)) == 6
    assert not set(a.donors) & set(b.donors) and not set(a.groups) & set(b.groups)
    assert result["draws"] == draws and result["seed"] == SEED
    main, forecast = result["main"], lock["main"]
    assert forecast["groups"] == len(set(a.groups)) and forecast["assess_groups"] == len(set(b.groups))
    assert _audit_side(a) == lock["audit"], "historical eligibility"
    audit = _audit_side(b)
    assert audit == main["audit"], "assessment eligibility"
    seq, selected, fit = _fit(a, forecast["fit"], names, check)
    acts = _policies(b, forecast, seq)
    triple, evidence = _triple_audit(a, b, seq, selected, forecast, main, check)
    base = _utilities(b, acts, selected, "main")
    primary = _resample(b, {**base, **triple, **_movements(b, acts, selected)}, draws)
    _reconcile(b, main["primary"], primary, False, check)
    linked = _resample(b, {**base, **{k: v for k, v in triple.items() if k.startswith("triple/w/")}},
                       draws, linked=True)
    _reconcile(b, main["linked"], linked, True, check)
    variants = {}
    for metric in METRICS[1:]:
        variants[metric] = _resample(b, _utilities(b, acts, selected, metric), draws)
        _reconcile(b, main["variants"][metric], variants[metric], False, check)
    return dict(history=len(a.index), assessment_rows=len(b.index), primary_groups=len(set(b.groups)),
                donor_groups=len(set(b.donors)), eligibility=audit, fit=fit, seed=SEED, draws=draws,
                schedules=len(layouts()), examined=math.comb(20, 10), incidence=_token(layouts()),
                triples=evidence, estimates=primary, donor_linked=linked, variants=variants,
                checked_numeric_entries=int(check.count), maximum_absolute_error=check.maximum)


def audit(forecast_sha, assessment_sha):
    """Require both immutable promoted files before even requesting historical grades."""
    lock, result = _gate(forecast_sha, assessment_sha)
    from rank2 import ground_fit, ground_panel as p
    from rank2.identity_aux import compare
    assert p.LOCK == FORECAST and p.pins() == lock["pins"]
    a, b, pins = p.history()
    reference = dict(lock)
    reference.pop("job")
    replay, _ = ground_fit.forecast(a, b, pins)
    compare(reference, replay)
    _gate(forecast_sha, assessment_sha)
    assert pins == p.pins()
    p._open(b, False, forecast_sha)
    assert b.signature() == result["assessed"]
    certificate = verify(a, b, p.MODELS, lock, result)
    assert pins == p.pins()
    _gate(forecast_sha, assessment_sha)
    return dict(code=_digest(Path(__file__).read_bytes()), forecast=forecast_sha,
                assessment=assessment_sha, forecast_job=lock["job"], assessment_job=result["job"],
                units="utilities and effects x100, count matrices use integer component weights",
                **certificate)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forecast-sha", required=True)
    parser.add_argument("--assessment-sha", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    dest = Path(os.environ["RANK_PRIVATE"])
    job = os.environ["SLURM_JOB_ID"]
    assert job.isdigit() and dest.resolve() == (ROOT/".bench/rank2"/job).resolve()
    assert not dest.is_symlink() and dest.is_dir() and not dest.stat().st_mode & 0o077
    output = dest/"check_ground.json"
    assert not output.exists() and not output.is_symlink()
    record = audit(args.forecast_sha, args.assessment_sha)
    path = output.with_suffix(".tmp")
    with path.open("x") as stream:
        json.dump(dict(job=job, **record), stream, allow_nan=False, indent=2)
        stream.write("\n")
    path.replace(output)
    print("PASS", record["checked_numeric_entries"], record["maximum_absolute_error"])


if __name__ == "__main__":
    main()
