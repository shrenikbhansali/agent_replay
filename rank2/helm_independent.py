"""Independent HELM NQ replay after promotion of both assessment and forecast.

Only audit() reads HELM grades. Pass separate SHA256 pins for the two fixed
promoted files. The CLI writes aggregate helm_independent.json to RANK_PRIVATE.
No policy, fitting, bootstrap or score-reader code is shared with the main run.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EVID = ROOT/"rank2/evidence"
FORECAST = ROOT/"prereg/rank2_helm_forecast.json"
ASSESSMENT = EVID/"helm_assessment.json"
REWARD = ("l1","q17","q4","tulu")
DIRECT = ("ms24","o332","q314")
TAGS = REWARD + DIRECT
CELLS = ("cq","ce","cw","oq","oe")
SEED, DRAWS = 2026123182, 16384


def _sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON field")
    return result


def _gate(forecast, assessment):
    if not __debug__:
        raise RuntimeError("verification requires assertions")
    for path, pin in [(FORECAST,forecast), (ASSESSMENT,assessment)]:
        if path.is_symlink() or not path.is_file():
            raise PermissionError("missing promoted HELM report")
        data = path.read_bytes()
        if _digest(data) != pin:
            raise PermissionError("HELM report digest mismatch")
        z = json.loads(data, object_pairs_hook=_unique)
        if path == FORECAST:
            if z.get("sealed") is not True:
                raise PermissionError("unsealed HELM forecast")
        elif z.get("forecast") != forecast:
            raise PermissionError("HELM assessment does not authenticate forecast")


def _quasi(records, wanted):
    """One unperturbed, count-one binary mark per retained ID in requested order."""
    location = {item:k for k,item in enumerate(wanted)}
    assert len(location) == len(wanted)
    result = np.full(len(wanted), -1, dtype=np.int64)
    for row in records:
        k = location.get(row["instance_id"])
        if k is None:
            continue
        assert result[k] == -1 and row.get("perturbation") is None
        assert row["train_trial_index"] == 0
        matches = [v for v in row["stats"] if v["name"]["name"] == "quasi_exact_match"]
        assert len(matches) == 1
        v = matches[0]
        assert type(v["count"]) in (int,float) and v["count"] == 1
        assert type(v["mean"]) in (int,float) and v["mean"] in (0,1)
        result[k] = int(v["mean"])
    assert (result >= 0).all()
    return result


def _scores(home, tag, n):
    """Read original float32 scores through the archived token-index pointers."""
    enc_file, report_file = (EVID/("helm_"+part+"_"+tag+".json") for part in ("enc","score"))
    enc = json.loads(enc_file.read_bytes(), object_pairs_hook=_unique)
    report = json.loads(report_file.read_bytes(), object_pairs_hook=_unique)
    plan = report["plan"]
    assert enc["tag"] == plan["tag"] == tag and plan["encoded"] == _sha(enc_file)
    assert enc["rows"] == n and tuple(enc["order"]) == CELLS
    assert report["first"] == 0 and report["stop"] == plan["blocks"]
    assert enc["pins"]["rank2/evidence/helm_enroll.json"] == _sha(EVID/"helm_enroll.json")
    assert all(_sha(ROOT/path) == pin for path,pin in enc["pins"].items())
    tok = home/"tokens"/tag/"all.npz"
    assert _sha(tok) == enc["file"]
    with np.load(tok, allow_pickle=False) as f:
        refs = f["ref"]
    assert refs.shape == (n*len(CELLS),31) and refs.dtype.kind in "iu"
    assert _digest(refs.tobytes()) == enc["token"]["sig"]["ref"]
    assert np.array_equal(np.unique(refs), np.arange(plan["unique"]))
    root = home/"scores"/tag
    assert json.loads((root/"complete.json").read_bytes()) == report
    assert json.loads((root/"plan.json").read_bytes()) == plan

    def read(name):
        path = root/(name+".npz")
        assert _sha(path) == report["files"][path.name]
        with np.load(path, allow_pickle=False) as f:
            assert f["key"].item() == _digest(json.dumps([plan,name],sort_keys=True).encode())
            ids, value = f["ids"], f["value"]
            assert f["sig"].item() == _digest(value.tobytes())
        assert ids.ndim == 1 and ids.dtype.kind in "iu" and len(ids)
        assert ids.min() >= 0 and ids.max() < plan["unique"]
        assert value.shape == (len(ids),2) and np.isfinite(value).all()
        assert value[:,1].min() >= 0 and value[:,1].max() < 1.0001
        if tag in REWARD:
            assert not value[:,1].any()
        return ids, value

    merged = np.full((plan["unique"],2), np.nan, np.float32)
    for b in range(plan["blocks"]):
        ids, value = read(f"part{b:04d}")
        assert len(np.unique(ids)) == len(ids) and np.isnan(merged[ids]).all()
        merged[ids] = value
    assert np.isfinite(merged).all() and _digest(merged.tobytes()) == report["signal"]
    assert len(report["files"]) == plan["blocks"] + len(CELLS)
    assert plan["seed"] == 2026123181
    rng = np.random.default_rng(2026123181)
    result = {}
    for cell,ix in zip(CELLS, np.split(refs, len(CELLS))):
        slot = merged[ix]
        detail = report["cells"][cell]
        assert _digest(slot.tobytes()) == detail["signal"]
        sample, native = read("native_"+cell)
        expected = np.sort(rng.choice(np.unique(ix),48,replace=False))
        assert np.array_equal(sample,expected)
        r = np.corrcoef(merged[sample,0],native[:,0])[0,1]
        assert r >= .98 and abs(r - detail["parity"]["pearson"]) < 1.e-9
        # Both the raw reward and the direct Y-minus-N signal are column zero.
        result[cell] = slot[:,:,0].astype(np.float64)
    return result, _sha(report_file)


def _mass(groups):
    """Exact integer units of row mass giving equal total per component."""
    counts = Counter(groups)
    units = math.lcm(*set(counts.values()))
    return np.array([units // counts[g] for g in groups], dtype=np.int64)


def _calibrate(scores, grades, weights):
    """Weighted count of correct pair decisions at every attainable threshold."""
    left, right = np.tril_indices(grades.shape[1], -1)
    dx = scores[:,left] - scores[:,right]
    dy = grades[:,left] - grades[:,right]
    assert np.isfinite(dx).all() and weights.dtype.kind == "i" and min(weights) >= 1
    total = int(weights.sum()) * len(left)
    assert 0 < total < 2**53
    strict = ((dx>0) & (dy>0)) | ((dx<0) & (dy<0))
    # At epsilon, count all label-equal pairs at distance <= epsilon plus
    # all correctly oriented strict pairs at distance > epsilon.
    eps, where = np.unique(np.r_[0.,np.abs(dx).ravel()], return_inverse=True)

    def hist(event):
        return np.bincount(where[1:], weights=(weights[:,None]*event).ravel(),
                           minlength=len(eps)).astype(np.int64)

    same, correct = hist(dy==0), hist(strict)
    hits = same.cumsum() + correct.sum() - correct.cumsum()
    assert 0 <= hits.min() <= hits.max() <= total
    optimum = int(hits.max())
    first = np.flatnonzero(optimum - hits <= 1.e-12*total)[0]
    return dict(accuracy=optimum/total, threshold=float(eps[first]))


def _history(scores, grades, groups):
    weights = _mass(groups)
    quality = weights @ grades
    order = sorted(range(len(quality)), key=lambda i:(-int(quality[i]),i))
    pair = {tag:_calibrate(scores[tag],grades,weights) for tag in REWARD}
    best = max(x["accuracy"] for x in pair.values())
    judge = min(k for k,v in pair.items() if v["accuracy"] >= best-1.e-12)
    return dict(order=order, P=judge, pair=pair)


def _actions(scores, order):
    """H, historical top-four S and unrestricted A. Historical ties persist."""
    ranked = np.asarray(order)
    assert len(order) >= 4 and np.array_equal(np.sort(ranked), np.arange(scores.shape[1]))
    # First maximizer on historical order, independently within each menu.
    action = np.column_stack([ranked[scores[:,ranked[:k]].argmax(1)] for k in (1,4,len(order))])
    row = np.arange(len(scores))
    changed = action[:,1] != action[:,2]
    assert np.array_equal(changed, scores[row,action[:,2]] > scores[row,action[:,1]])
    return action


def _intervals(values, groups, linked=None, draws=DRAWS, seed=SEED):
    """Primary equal-component mass, optionally sharing draws within linked sets."""
    g = np.asarray(groups)
    extra = g if linked is None else np.asarray(linked)
    assert g.shape == extra.shape == (len(values),)
    names, group = np.unique(g,return_inverse=True)
    group = group.ravel()
    means = np.zeros((len(names),values.shape[1]))
    np.add.at(means, group, values)
    means /= np.bincount(group)[:,None]
    point = means.mean(0)*100.
    ids, cluster = np.unique(extra,return_inverse=True)
    cluster = cluster.ravel()
    memberships = np.empty(len(names),dtype=np.intp)
    memberships[group] = cluster
    assert np.array_equal(memberships[group], cluster)
    sums = np.zeros((len(ids),values.shape[1]))
    np.add.at(sums, memberships, means)
    masses = np.bincount(memberships)
    rng = np.random.default_rng(seed)
    out = np.empty((draws,values.shape[1]))
    for i in range(0,draws,256):
        block = out[i:i+256]
        mult = rng.exponential(size=(len(block),len(ids)))
        block[:] = (mult @ sums)*100./(mult @ masses)[:,None]
    k = (draws+1)//40
    assert k > 0
    out.partition((k-1,draws-k),axis=0)
    return [dict(point=float(v),lower=float(lo),upper=float(hi))
            for v,lo,hi in zip(point,out[k-1],out[draws-k])]


def _analyze(ids, grades, scores, draws=DRAWS):
    """Pure arithmetic. Outputs probabilities in history and percentage points elsewhere."""
    sel = np.asarray(ids["select"])
    group, linked = [np.asarray(ids[key]) for key in ("groups","wrong_groups")]
    assert sel.dtype == np.bool_ and sel.any() and (~sel).any()
    for x in [group,linked]:
        assert x.shape == sel.shape and set(x[sel]).isdisjoint(x[~sel])
    assert set(grades) == {"c","o"} and set(scores) == set(CELLS)
    history, values = {}, {}
    for mode,y in grades.items():
        assert y.dtype.kind == "i" and len(y) == len(sel) and np.isin(y,[0,1]).all()
        for cell in [k for k in CELLS if k[0] == mode]:
            assert set(scores[cell]) == set(TAGS)
            assert all(x.shape == y.shape and np.isfinite(x).all() for x in scores[cell].values())
        train = {tag:scores[mode+"q"][tag][sel] for tag in REWARD}
        history[mode] = _history(train, y[sel], group[sel])
    for cell in CELLS:
        h = history[cell[0]]
        y = grades[cell[0]][~sel]
        arm = values[cell] = {}
        for tag in TAGS:
            winners = _actions(scores[cell][tag][~sel], h["order"])
            arm[tag] = np.take_along_axis(y, winners, axis=1)
        arm["P"] = arm[h["P"]]
        arm["direct"] = np.mean([arm[tag] for tag in DIRECT],axis=0)
    # Direct endpoint is an equal mean of three policy payoffs. Form binary
    # differences and sum before division to preserve exact cancellations.
    def total(cell):
        return sum(values[cell][tag][:,2]-values[cell][tag][:,1] for tag in DIRECT)

    h,s,a = values["cq"]["P"].T
    q,e,w = [total(cell) for cell in ("cq","ce","cw")]
    effects = {"P_S-A":s-a, "P_S-H":s-h, "D_Q":q/3, "D_E":e/3, "D_W":w/3,
               "D_E-D_Q":(e-q)/3, "D_E-D_W":(e-w)/3}
    paths = {(cell,tag,k):arm[:,j] for cell,bank in values.items() for tag,arm in bank.items()
             for j,k in enumerate(("H","S","A"))}
    result = _intervals(np.column_stack([*effects.values(),*paths.values()]),group[~sel],draws=draws)
    cells = {cell:{tag:{} for tag in bank} for cell,bank in values.items()}
    for (cell,tag,k),interval in zip(paths,result[len(effects):]):
        cells[cell][tag][k] = interval
    wrong = ["D_W","D_E-D_W"]
    sensitivity = _intervals(np.column_stack([effects[k] for k in wrong]),group[~sel],linked[~sel],draws)
    return dict(history=history, cells=cells, primary=dict(zip(effects,result)),
                donor_linked=dict(zip(wrong,sensitivity)), draws=draws, seed=SEED,
                components=dict(history=len(set(group[sel])),assessment=len(set(group[~sel])),
                                donor_linked=len(set(linked[~sel]))))


def audit(forecast, assessment):
    """Gated raw replay. Inputs are the SHA256 of each fixed promoted report."""
    _gate(forecast,assessment)
    from rank2 import helm_enroll, helm_stage

    enrollment, ids = helm_enroll.enrollment()
    stage = helm_stage.check_manifest()
    assert list(enrollment["suites"]) == list(CELLS)
    systems = stage["systems"]
    assert systems == sorted(set(systems)) and len(systems) == 31
    assert all(bank["systems"] == systems for bank in enrollment["suites"].values())
    keep = ids["indices"]
    n = len(keep)
    home = helm_stage.BASE
    # Validate every scored arm and its native parity before reading marks.
    scores, hashes = {cell:{} for cell in CELLS}, {}
    for tag in TAGS:
        raw, hashes[tag] = _scores(home,tag,n)
        for cell in CELLS:
            scores[cell][tag] = raw[cell]
    _gate(forecast,assessment)
    grades, reference = {}, None
    filename = "per_instance_stats.json"
    for mode,folder in [("c","closedbook"),("o","openbook_longans")]:
        staged = helm_stage.ids(folder)
        assert staged["systems"] == systems
        wanted = [staged["ids"][i] for i in keep]
        if reference is None:
            reference = wanted
        assert wanted == reference and all(staged["complete"][i] for i in keep)
        assert [staged["groups"][i] for i in keep] == ids["questions"]
        assert [staged["passages"][i] for i in keep] == ids["passages"]
        index = helm_stage.manifest(folder)
        columns = []
        for model in systems:
            path = helm_stage.raw_path(folder,model,filename)
            assert not path.is_symlink()
            data = path.read_bytes()
            assert _digest(data) == stage["files"][folder][model][filename]
            assert helm_stage.verify_bytes(data,index[model,filename])
            records = json.loads(gzip.decompress(data), object_pairs_hook=_unique)
            columns.append(_quasi(records,wanted))
        grades[mode] = np.column_stack(columns)
    result = _analyze(ids,grades,scores)
    _gate(forecast,assessment)
    return dict(forecast=forecast, assessment=assessment, code=_sha(Path(__file__)), scores=hashes,
                enrollment=_sha(helm_enroll.MANIFEST), mapping=enrollment["mapping"],
                descriptive_only=enrollment["screen"]["descriptive_only"], systems=systems,
                units="pair accuracy in [0,1], payoffs and effects in percentage points", **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forecast-sha", required=True)
    parser.add_argument("--assessment-sha", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    job = os.environ["SLURM_JOB_ID"]
    root = Path(os.environ["RANK_PRIVATE"])
    assert job.isdigit() and root.resolve() == (ROOT/".bench/rank2"/job).resolve()
    report = audit(args.forecast_sha,args.assessment_sha)
    report["job"] = job
    tmp = root/"helm_independent.tmp"
    tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    tmp.replace(root/"helm_independent.json")
    print("PASS", report["components"], report["draws"])


if __name__ == "__main__":
    main()
