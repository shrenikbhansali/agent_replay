"""Reconstruct each six-prompt switch across controlled writers on transfer."""

import argparse
import numpy as np
from tiebench import load_json, save_json, sha256_file, hx
from . import REPORT, RUN
from .literal import PLAN as LITERAL, literal
from .shared_order import PLAN as SHARED, compare
from .report_order_log import PLAN as LOG_PLAN, frozen
from .order_log import evaluate
from .crossover import station, bank, read, ids, views
from .crossover_lock import LOCK, SEEDS, MODELS, ARMS, PAIR, PY_PAIR
from .cross_metrics import Writer, joint, sampler, matching, checking, efficiency


def assisted_sql(task, reader, arm, rep, reference):
    import sql_guard
    from .report_transport import checked
    from .sql_runs import TAG

    y, _, probe = checked(task, reader, arm, rep)
    path = RUN / TAG / f"{reader}_{arm}_{SEEDS['sql']+rep-1}"
    outcomes = load_json(path / "grades.json")[task]
    raw = {}
    for j, m in enumerate(PAIR[:2]):
        for s in (0, 1):
            k = f"{m}_{s}"
            assert [r["id"] for r in outcomes[k]] == reference
            np.testing.assert_array_equal(y["success"][j, s], [v["success"] for v in outcomes[k]])
            data = load_json(path / f"{task}_{k}.json")
            assert data["header"]["cfg"]["cap"] == 224
            raw[k] = [sql_guard.stripped(v["text"]) if v["ended"] else None for v in data["rows"]]
    return outcomes, raw, probe["receipt"]


def fetch(task, reader, arm, rep, p, with_probe):
    mode = "python" if task == "apps" else "sql"
    models = PY_PAIR if task == "apps" else PAIR
    root, _, cfg = station(mode, reader, arm, rep, verify_adapter=False)
    proof = load_json(root / "checked.json")
    assert proof == load_json(REPORT / "crossover" / "checks" / (root.name + ".json"))
    assert proof["config"] == cfg and proof["verified"]
    if mode == "python":
        from . import apps_screen

        assert proof["screen"] == sha256_file(apps_screen.__file__)
    assert proof["verifier"] not in proof["jobs"]
    assert proof["manifest"] == sha256_file(root / "complete.json")
    assert load_json(root / "complete.json")["sources"][task] == p.hashes
    assert proof["grades"] == sha256_file(root / "grades.json")
    assert proof["text_hash"] == sha256_file(root / "solutions.json")
    outcomes = load_json(root / "grades.json")[task]
    raw = load_json(root / "solutions.json")[task]
    ref = ids(p)
    assert set(outcomes) == set(raw) == set(views(task, False))
    for v, vals in outcomes.items():
        assert [x["id"] for x in vals] == ref and len(raw[v]) == len(ref)
        cols = proof["totals"][task + "_" + v]["counts"]
        assert all(sum(int(x[k]) for x in vals) == n for k, n in cols.items())
    links = dict(checked=sha256_file(root / "checked.json"))
    if mode == "sql":
        y, proposals, sha = assisted_sql(task, reader, arm, rep, ref)
        outcomes.update(y)
        raw.update(proposals)
        links["assisted"] = sha
    probes = None
    if with_probe:
        loc, _, v_cfg = station(mode, reader, arm, rep, probe=True, verify_adapter=False)
        test, job, cost = read(loc, v_cfg)
        links["judgement"] = sha256_file(loc / "complete.json")
        links["prompt_hashes"] = hx({k: r["digest"] for k, r in cost.items()})
        probes = {
            m: np.array([[r["logit1_minus_0"] for r in test[task][m + "_" + s]] for s in ("1", "0")])
            for m in models
        }
    return (outcomes, raw, probes), links


def assemble(row, p, pair, field):
    outcomes, raw, probes = row
    left, right = pair
    score = lambda key: np.array([int(r[field]) for r in outcomes[key]])
    keys = [left + "_0", left + "_1"]
    solo = score("solo")
    assisted = np.stack([score(k) for k in keys])
    labels = tuple(np.array([r[field] for r in p.by_model[m]], int) for m in pair)
    stable, copies = matching([raw[k] for k in keys], [p.proposals[m] for m in pair], labels)
    probe = None if probes is None else np.stack([probes[m] for m in pair])[None]
    return Writer(solo[None], assisted[None], copies[None], stable[None], probe)


def analyze(p, field, pair, cache, measure, seeds, controls, calibration=None):
    labels = np.array([[int(r[field]) for r in p.by_model[m]] for m in pair])
    feasible = np.stack([p.signal[m] for m in pair])
    assert np.isin(labels, (0, 1)).all()
    groups = {}
    for arm in ARMS if controls else ARMS[:2]:
        reps = (1,) if arm == "base" else seeds
        w = Writer.stack([assemble(cache[arm, j], p, pair, field) for j in reps])
        groups[arm] = w
    report = lambda metrics: {k: measure(arr) for k, arr in metrics.items()}
    primary = joint([groups[a] for a in ARMS[:2]], labels, feasible)
    scores = {}
    for arm, w in groups.items():
        if arm == "base" and min(seeds) > 1:
            continue
        candidates = efficiency(w)
        for k in ("priority_first", "priority_second", "first_solver", "second_solver"):
            candidates["fallback_vs_" + k] = candidates["fallback"] - primary[k][:1]
        if w.logits is not None:
            candidates.update({"verify_" + k: v for k, v in checking(w, labels).items()})
        np.testing.assert_allclose(candidates["vs_assisted"], candidates["gain"] - candidates["loss"])
        scores[arm] = report(candidates)
    words = [
        [[cache[a, j][1][k] for k in ("solo", pair[0] + "_0", pair[0] + "_1")] for j in seeds]
        for a in ARMS[:2]
    ]
    matched = literal(primary, words, [p.proposals[x] for x in pair])
    result = dict(
        six=report(primary), literal=report(matched), literal_plan=sha256_file(LITERAL), policies=scores
    )
    result["shared_order"] = report(compare(pair, feasible, labels, groups, primary))
    result["shared_plan"] = sha256_file(SHARED)
    if calibration is not None:
        probs, source = calibration
        result["order_diagnostic"] = evaluate(probs, groups, pair, feasible, labels, measure)
        result["diagnostic_lock"] = source
        result["diagnostic_plan"] = sha256_file(LOG_PLAN)
    if controls and len(seeds) > 1:
        eq = groups["equal"]
        control = joint((eq, eq.rotate()), labels, feasible)
        result["noise"] = report(control)
        result["net_minus_control"] = measure(primary["net"] - control["net"])
    return result


def run(task, reader, n, controls=False, probe=False):
    assert n in (1, 3)
    mode = "python" if task == "apps" else "sql"
    pairset = PY_PAIR if mode == "python" else PAIR
    fields = ("pass", "strict", "replay") if mode == "python" else ("success", "strict")
    p = bank(task)
    cache = {}
    manifest = {}
    for arm in ARMS if controls else ARMS[:2]:
        for j in range(1, 2 if arm == "base" else n + 1):
            cache[arm, j], receipt = fetch(task, reader, arm, j, p, probe and arm in ARMS[:2])
            manifest[f"{arm}_{j}"] = receipt
    if probe:
        assert len({v["prompt_hashes"] for v in manifest.values() if "prompt_hashes" in v}) == 1
    measure = sampler(p.cluster)
    outcomes = {}
    calibration = frozen(reader, task, list(range(1, n + 1)))
    for f in fields:
        result = {}
        for m in pairset[:2]:
            pair = (m, pairset[-1])
            scores = analyze(p, f, pair, cache, measure, list(range(1, n + 1)), controls, calibration)
            if n == 3:
                later = analyze(p, f, pair, cache, measure, [2, 3], False)
                scores["later"] = later["six"]
                scores["later_order"] = later["shared_order"]
            result[m] = scores
            cell = scores["six"]
            print(
                task,
                reader,
                f,
                m,
                "net",
                round(cell["net"]["point"], 3),
                np.round(cell["net"]["simultaneous6"], 3).tolist(),
                {
                    k: sum(cell[k]["counts"])
                    for k in (
                        "both",
                        "positive",
                        "reverse",
                        "copies",
                        "strict_positive",
                        "rank_positive",
                    )
                    if k in cell
                },
            )
        outcomes[f] = result
    label = f"{task}_{reader}_{n}s" + ("_controls" if controls else "") + ("_verified" if probe else "")
    record = dict(
        task=task,
        reader=reader,
        seeds=n,
        original=pairset[0],
        replacement=pairset[1],
        fixed=pairset[2],
        n=len(p.rows),
        clusters=len(np.unique(p.cluster)),
        bank=p.hashes,
        draws=10000,
        lock=sha256_file(LOCK),
        manifest=manifest,
        results=outcomes,
    )
    save_json(REPORT / "crossover" / (label + ".json"), record, overwrite=True)
    return record


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("task", choices=("bird", "spider", "apps"))
    q.add_argument("reader", choices=MODELS)
    q.add_argument("--n", type=int, choices=(1, 3), default=3)
    q.add_argument("--controls", action="store_true")
    q.add_argument("--probe", action="store_true")
    run(**vars(q.parse_args()))
