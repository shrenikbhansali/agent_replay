"""Independent CPU replay of the promoted HELM closed-answer shuffle study.

Under rank2/cpu.sh run python -m rank2.check_bag with no arguments. Reads only
authenticated local inputs and writes a compact aggregate check_bag.json.
Reuses the grade-free shuffle replay and the earlier independent HELM interval
routine. Never calls bag_compare, helm_panel, helm_fit or helm_assess.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import string
import sys
import unicodedata

import numpy as np

from rank2 import helm_independent as hi

ROOT, EVID = hi.ROOT, hi.EVID
BASE = ROOT / ".bench/rank2"
BAG = EVID / "bag_assessment.json"
REPORTS = {
    BAG: "e02615ed8fadbe4b7aedaceb6049eaed0b7cebd35058c2a99ebdcb7846a22434",
    hi.ASSESSMENT: "5b033725096c8d3c182734e3aeb5c029ee783f06b8df86a521e7fdbebbf72370",
    hi.FORECAST: "a6ac9cf6e7333421377de329bdaef11ee4572d2f17fa551e4986af33fcad521f",
}
ARMS = "qewbu"
PAIRS = ("eb", "eu", "bu", "bq", "uq", "eq", "ew")
METRICS = ("exact_match", "quasi_exact_match", "f1_score")
MAIN = METRICS[1]
SEED, DRAWS = 2026123182, 16384
N, T, CAP = 1000, 31, 8192


def _json(path, expected=None):
    assert path.is_file() and not path.is_symlink()
    data = path.read_bytes()
    if expected is not None and hi._digest(data) != expected:
        raise PermissionError("unrecognized audit input")
    return json.loads(data, object_pairs_hook=hi._unique)


def _pins(pins):
    for name, expected in pins.items():
        path = ROOT / name
        assert path.resolve().is_relative_to(ROOT) and not path.is_symlink()
        assert hi._sha(path) == expected, name


def _gate():
    if not __debug__:
        raise RuntimeError("verification needs assertions")
    bag, helm, forecast = [_json(f, REPORTS[f]) for f in (BAG, hi.ASSESSMENT, hi.FORECAST)]
    assert forecast["sealed"] is True and forecast["assessment"]["grades"] is None
    assert helm["pins"] == forecast["pins"]
    for report in (bag, helm):
        assert report["forecast"] == REPORTS[hi.FORECAST]
        assert (report["seed"], report["draws"]) == (SEED, DRAWS)
        assert set(report["metrics"]) == set(METRICS)
        _pins(report["pins"])
    return bag, helm, forecast


def _normalized(s):
    text = unicodedata.normalize("NFKC", s).lower()
    text = "".join(c for c in text if c not in string.punctuation)
    return tuple(re.sub(r"\b(a|the|an)\b", " ", text).split())


def _occurrences(p, candidates):
    """Count overlapping normalized token sequences, including repeats."""
    text = _normalized(p)
    counts = {}
    for candidate in set(candidates):
        m = len(candidate)
        counts[candidate] = (sum(text[i:i+m] == candidate for i in range(len(text)-m+1))
                             if m else 0)
    return np.array([counts[a] for a in candidates], dtype=np.int64)


def _physical(e, b, u, answers):
    for changed in (b, u):
        assert len(e) == len(changed) and Counter(e.split()) == Counter(changed.split())
        assert Counter(re.findall(r"\s+", e)) == Counter(re.findall(r"\s+", changed))
    normalized = [_normalized(x) for x in answers]
    counts = np.stack([_occurrences(p, normalized) for p in (e, b, u)])
    # Extra occurrences of already-supported answers are allowed. Loss is not.
    assert np.array_equal(counts[0] > 0, counts[1] > 0)
    assert np.all(counts[1] >= counts[0])
    return counts


def _merged(z):
    digest = hashlib.sha256()
    for key, spec in z["suites"].items():
        f = BASE / z["job"] / (key+".jsonl")
        assert not f.is_symlink() and hi._sha(f) == spec["sha"]
        digest.update(f.read_bytes())
    return digest.hexdigest()


def _banks():
    from rank2 import bag_stage as stage, helm_enroll as enroll

    bag, ids = stage.enrollment(replay=True)
    orig, check = enroll.enrollment()
    assert check == ids and bag["mapping"] == orig["mapping"]
    assert len(ids["indices"]) == N and tuple(orig["suites"]) == hi.CELLS
    assert tuple(bag["suites"]) == ("b", "u")
    q, p, complete, masks, banks = enroll.read_banks()
    systems = masks["c"]["systems"]
    assert systems == sorted(set(systems)) and len(systems) == T and all(complete)
    assert all(x["systems"] == systems for x in bag["suites"].values())
    # Recheck the physical words and answer matches independently of the replay.
    rows = {}
    for z, keys in ((orig, ("cq", "ce", "cw")), (bag, ("b", "u"))):
        for key in keys:
            data = (BASE / z["job"] / (key+".jsonl")).read_bytes()
            assert hi._digest(data) == z["suites"][key]["sha"]
            rows[key] = [json.loads(line) for line in data.splitlines()]
            assert len(rows[key]) == N
    counts = []
    for i, (a, d) in enumerate(zip(ids["indices"], ids["distractor"], strict=True)):
        y = banks["c"][a][1]
        assert rows["cq"][i] == [enroll.prompt(q[a]), y]
        assert rows["ce"][i] == [enroll.prompt(q[a], p[a]), y]
        assert rows["cw"][i] == [enroll.prompt(q[a], p[d]), y]
        prefix = stage.h.INSTRUCTION + "\n\nPassage: "
        suffix = "\n\nQuestion: " + q[a]
        changed = []
        for key in ("b", "u"):
            prompt, answers = rows[key][i]
            assert answers == y and prompt.startswith(prefix) and prompt.endswith(suffix)
            changed.append(prompt[len(prefix):-len(suffix)])
        counts.append(_physical(p[a], *changed, y))
    counts = np.stack(counts, axis=1)
    assert counts.shape == (3, N, T)
    before = counts[0] > 0
    summary = {}
    for key, count in zip("ebu", counts):
        has = count > 0
        checks = dict(support=hi._digest(has.tobytes()), supported=int(has.sum()),
                      lost=int((before & ~has).sum()), gained=int((~before & has).sum()),
                      rows_changed_support=int((before != has).any(1).sum()))
        assert checks == bag["checks"][key]
        summary[key] = dict(**checks, occurrences_over_slots=int(count.sum()))
    wanted = [masks["c"]["ids"][i] for i in ids["indices"]]
    return ids, systems, wanted, {"helm": _merged(orig), "bag": _merged(bag)}, summary


def _signals(folder, report, refs, suites):
    """Place each archived float32 verdict once by its stored unique-input ID."""
    plan = report["plan"]
    assert _json(folder/"complete.json") == report and _json(folder/"plan.json") == plan
    assert (report["first"], report["stop"]) == (0, plan["blocks"])
    assert plan["seed"] == 2026123181 and set(report["cells"]) == set(suites)
    assert np.array_equal(np.unique(refs), np.arange(plan["unique"]))
    assert len(report["files"]) == plan["blocks"] + len(suites)

    def block(name):
        f = folder / (name+".npz")
        assert not f.is_symlink() and hi._sha(f) == report["files"][f.name]
        with np.load(f, allow_pickle=False) as obj:
            ids, val = obj["ids"], obj["value"]
            assert hi._digest(val.tobytes()) == obj["sig"].item()
            assert hi._digest(json.dumps([plan, name], sort_keys=True).encode()) == obj["key"].item()
        assert ids.ndim == 1 and ids.dtype.kind in "iu" and len(ids) == len(np.unique(ids))
        assert 0 <= ids.min() <= ids.max() < plan["unique"]
        assert val.shape == (len(ids), 2) and val.dtype == np.float32 and np.isfinite(val).all()
        assert 0 <= val[:, 1].min() <= val[:, 1].max() < 1.0001
        return ids, val

    data = np.full((plan["unique"], 2), np.nan, dtype=np.float32)
    for j in range(plan["blocks"]):
        ids, val = block(f"part{j:04d}")
        assert np.isnan(data[ids]).all()
        data[ids] = val
    assert np.isfinite(data).all() and hi._digest(data.tobytes()) == report["signal"]
    rng = np.random.default_rng(plan["seed"])
    result = {}
    for key, ref in zip(suites, np.split(refs, len(suites))):
        ids, native = block("native_"+key)
        assert np.array_equal(ids, np.sort(rng.choice(np.unique(ref), 48, replace=False)))
        assert hi._digest(ids.astype("<i4").tobytes()) == plan["samples"][key]
        detail = report["cells"][key]
        corr = float(np.corrcoef(native[:, 0], data[ids, 0])[0, 1])
        assert corr >= .98 and abs(corr-detail["parity"]["pearson"]) < 1.e-9
        assert hi._digest(data[ref].tobytes()) == detail["signal"]
        result[key] = data[ref, 0].astype(np.float64)
    return result


def _scores(merged, systems):
    scores = {k: {} for k in ARMS}
    fit = np.ones(N, dtype=bool)
    for tag in hi.DIRECT:
        for name, keys in (("helm", hi.CELLS), ("bag", ("b", "u"))):
            home = BASE / name
            enc = EVID / f"{name}_enc_{tag}.json"
            z = _json(enc)
            _pins(z["pins"])
            assert z["merged"] == merged[name] and z["rows"] == N and tuple(z["order"]) == keys
            if name == "helm":
                tokenizer = z["tokenizer"]
            else:
                assert z["systems"] == systems and tokenizer == z["tokenizer"]
            report = _json(EVID / f"{name}_score_{tag}.json")
            plan = report["plan"]
            assert z["tag"] == plan["tag"] == tag and plan["encoded"] == hi._sha(enc)
            assert plan["code"] == hi._sha(ROOT / f"rank2/{name}_score.py")
            assert plan["lm"] == hi._sha(ROOT/"rank2/direct_score.py")
            assert plan["infer"] == hi._sha(ROOT/"rank2/infer.py")
            path = home / "tokens" / tag / "all.npz"
            assert not path.is_symlink() and hi._sha(path) == z["file"]
            with np.load(path, allow_pickle=False) as f:
                refs, raw, offsets = f["ref"], f["raw"], f["offset"]
            assert refs.shape == raw.shape == (N*len(keys), T)
            for key, a in (("ref", refs), ("raw", raw), ("offset", offsets)):
                assert a.dtype.kind in "iu" and hi._digest(a.tobytes()) == z["token"]["sig"][key]
            assert len(offsets) == plan["unique"]+1 and offsets[0] == 0 and offsets[-1] == plan["tokens"]
            assert raw.min() > 0 and np.array_equal(np.minimum(raw, CAP), np.diff(offsets)[refs])
            bank = _signals(home/"scores"/tag, report, refs, keys)
            for key, lengths in zip(keys, np.split(raw, len(keys))):
                clipped = (lengths > CAP).any(1)
                assert z["cells"][key]["affected"] == clipped.sum()
                if key.startswith("o"):
                    continue
                scores[key[-1]][tag] = bank[key]
                if key != "cw":
                    fit &= ~clipped
    return scores, fit


def _column(records, wanted):
    loc = {name: i for i, name in enumerate(wanted)}
    assert len(loc) == len(wanted)
    out = np.full((len(wanted), len(METRICS)), np.nan)
    for row in records:
        i = loc.get(row["instance_id"])
        if i is None:
            continue
        assert np.isnan(out[i]).all() and row.get("perturbation") is None
        assert row["train_trial_index"] == 0
        for j, name in enumerate(METRICS):
            stat, = [s for s in row["stats"] if s["name"]["name"] == name]
            assert type(stat["count"]) in (int, float) and stat["count"] == 1
            assert type(stat["mean"]) in (int, float) and 0 <= stat["mean"] <= 1
            out[i, j] = stat["mean"]
    assert np.isfinite(out).all() and np.isin(out[:, :2], [0., 1.]).all()
    return out


def _grades(systems, wanted):
    from rank2 import helm_stage as stage

    mode, field = "closedbook", "per_instance_stats.json"
    files = stage.check_manifest()["files"][mode]
    data = []
    for system in systems:
        assert hi._sha(stage.raw_path(mode, system, field)) == files[system][field]
        records = json.loads(stage.payload(mode, system, field), object_pairs_hook=hi._unique)
        data.append(_column(records, wanted))
    x = np.stack(data, axis=1)
    return {name: x[:, :, j] for j, name in enumerate(METRICS)}


def _token(a):
    return hi._digest(np.asarray(a, dtype="<i4").tobytes())


def _order(y, groups):
    mass = hi._mass(groups)
    hits = mass @ y.astype(np.int64)
    return np.argsort(-hits, kind="stable"), hits / mass.sum()


def _winners(x, order):
    assert np.isfinite(x).all() and np.array_equal(np.sort(order), np.arange(x.shape[1]))
    ranked = x[:, order]
    chosen = np.column_stack([order[ranked[:, :k].argmax(1)] for k in range(1, len(order)+1)])
    values = np.take_along_axis(x, chosen, axis=1)
    assert np.array_equal(np.diff(chosen, axis=1) != 0, np.diff(values, axis=1) > 0)
    return chosen


def _choices(ids, grades, scores, helm, lock, ref):
    history = np.asarray(ids["select"])
    assert history.dtype == np.bool_ and history.any() and (~history).any()
    groups, donors = (np.array(ids[k]) for k in ("groups", "wrong_groups"))
    for arr in (groups, donors):
        assert set(arr[history]).isdisjoint(arr[~history])
    for select, sig in ((history, lock["history"]), (~history, helm["assessment"])):
        assert sig["index"] == _token(np.asarray(ids["indices"])[select])
        assert sig["rows"] == select.sum() and sig["groups"] == len(set(groups[select]))
        assert sig["donors"] == len(set(donors[select]))
        assert sig["grades"]["c"] == {k: hi._digest(y[select].tobytes()) for k, y in grades.items()}
        for k in "qew":
            for t in hi.DIRECT:
                assert sig["scores"]["c"+k][t] == hi._digest(scores[k][t][select].tobytes())
    assert lock["assessment"] == dict(helm["assessment"], grades=None)
    order, means = _order(grades[MAIN][history], groups[history])
    assert order.tolist() == lock["selection"]["c"]["order"]
    assert np.allclose(means, lock["selection"]["c"]["means"], atol=1.e-13, rtol=0)
    actions, receipt = {}, {}
    for k in ARMS:
        judges, receipt[k] = [], {}
        for tag in hi.DIRECT:
            path = _winners(scores[k][tag][~history], order)
            if k in "qew":
                assert _token(path) == lock["actions"]["c"+k]["actions"][tag]
            winners = path[:, [3, -1]]
            receipt[k][tag] = _token(winners)
            judges.append(winners)
        actions[k] = np.stack(judges, axis=1)  # [assessment row, judge, width]
    assert receipt == ref["actions"]
    return actions, ~history, groups[~history], donors[~history]


def _statistics(y, actions):
    """All contrasts within the same question and judge before taking the mean."""
    row = np.arange(len(y))[:, None, None]
    grades = {k: y[row, actions[k]] for k in ARMS}
    records = {}

    def changes(name, a, b, v, w):
        # a and b are system IDs; v and w are their grades.
        assert ((a != b) | (v == w)).all()
        for kind, event in (("system", a != b), ("grade", v != w),
                            ("up", v > w), ("down", v < w)):
            records[name+"/"+kind] = event.astype(float)

    for k in ARMS:
        ids, z = actions[k], grades[k]
        s, a = z[:, :, 0], z[:, :, 1]
        records[k+"/S"], records[k+"/A"], records[k+"/D"] = s, a, a-s
        changes(k+"/D", ids[:, :, 1], ids[:, :, 0], a, s)
    for pair in PAIRS:
        p, q = pair
        delta = grades[p] - grades[q]
        for j, level in enumerate("SA"):
            records[pair+"/"+level] = delta[:, :, j]
            changes(pair+"/"+level, actions[p][:, :, j], actions[q][:, :, j],
                    grades[p][:, :, j], grades[q][:, :, j])
        interaction = delta[:, :, 1] - delta[:, :, 0]
        assert np.allclose(interaction, records[p+"/D"]-records[q+"/D"], atol=1.e-14, rtol=0.)
        records[pair+"/D"] = interaction
    result = {}
    for key, x in records.items():
        for i, tag in enumerate(hi.DIRECT):
            result[tag+"/"+key] = x[:, i]
        result["direct/"+key] = x.mean(1)
    return result


def _subset(rows, mask, groups, donors=None, draws=DRAWS):
    g = groups[mask]
    link = g if donors is None else donors[mask]
    out = dict(n=len(g), groups=len(set(g)), independent=len(set(link)), estimates=None)
    if out["independent"] > 1:
        keys = [k for k in rows if donors is None or "/ew/" in k]
        values = np.column_stack([rows[k][mask] for k in keys])
        cis = hi._intervals(values, g, linked=link, seed=SEED, draws=draws)
        out["estimates"] = dict(zip(keys, cis, strict=True))
    return out


def _compare(got, expected):
    """Require every count, estimate and interval end, in percentage points."""
    assert set(got) == set(expected)
    error = 0.
    for key, v in got.items():
        ref = expected[key]
        if isinstance(v, dict):
            error = max(error, _compare(v, ref))
        elif isinstance(v, float):
            assert abs(v-ref) < 1.e-9, key
            error = max(error, abs(v-ref))
        else:
            assert v == ref, key
    return error


def _verify(records, groups, donors, fit, reference, original, draws=DRAWS):
    assert set(reference) == {"all", "fit", "all_linked", "fit_linked"}
    checks, total, err = {}, 0, 0.
    for label, keep in (("all", np.ones(len(groups), bool)), ("fit", fit)):
        for suffix, linked in (("", None), ("_linked", donors)):
            k = label+suffix
            result = _subset(records, keep, groups, linked, draws)
            err = max(err, _compare(result, reference[k]))
            cells = result["estimates"] or {}
            total += len(cells)
            if k == "all":
                for t in (*hi.DIRECT, "direct"):
                    for arm in "qew":
                        for m in "SAD":
                            err = max(err, _compare(cells[f"{t}/{arm}/{m}"],
                                                   original["all"][f"c{arm}/{t}/{m}"]))
            if k == "all_linked":
                target = original["subsets"]["linked"]["estimates"]["lm_D_E-W"]
                err = max(err, _compare(cells["direct/ew/D"], target))
            checks[k] = dict(result, estimates={name[7:]: value for name, value in cells.items()
                                               if name.startswith("direct/") and name.count("/") == 2})
    return dict(checked_intervals=total, max_abs_error_pp=err, paired=checks)


def audit():
    ref, helm, lock = _gate()
    ids, systems, wanted, merged, checks = _banks()
    scores, fit = _scores(merged, systems)
    _gate()
    grades = _grades(systems, wanted)
    actions, keep, groups, donors = _choices(ids, grades, scores, helm, lock, ref)
    results = {}
    for name, grade in grades.items():
        rows = _statistics(grade[keep], actions)
        results[name] = _verify(rows, groups, donors, fit[keep], ref["metrics"][name],
                                helm["metrics"][name])
    _gate()
    return dict(passed=True, inputs={f.name: pin for f, pin in REPORTS.items()},
                code=hi._sha(Path(__file__)), independent=hi._sha(Path(hi.__file__)),
                rows=N, systems=T, checks=checks, verified_actions=ref["actions"],
                seed=SEED, draws=DRAWS, metrics=results)


def main():
    if len(sys.argv) != 1 or not __debug__:
        raise SystemExit("Usage under rank2/cpu.sh: python -m rank2.check_bag")
    os.umask(0o077)
    job = os.environ["SLURM_JOB_ID"]
    root = Path(os.environ["RANK_PRIVATE"])
    assert job.isdigit() and root.resolve() == (BASE/job).resolve()
    assert root.is_dir() and not root.is_symlink() and not (root.stat().st_mode & 0o077)
    output = root/"check_bag.json"
    assert not output.exists() and not output.is_symlink()
    result = dict(audit(), job=job)
    with output.with_suffix(".tmp").open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
        f.write("\n")
    output.with_suffix(".tmp").replace(output)
    print("PASS", job, {k: z["checked_intervals"] for k, z in result["metrics"].items()})


if __name__ == "__main__":
    main()
