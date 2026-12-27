"""Read writer responses with fixed order and proposal-grade contracts.

The text-only mode uses grades of the solvers alone. In particular, it
must not infer a new writer score from a matching proposal.
"""

import argparse
import numpy as np

from tiebench import load_json, save_json, sha256_file
from . import RUN, ROOT, REPORT, ARCHIVE
from .banks import load_panel
from .forecast import SEED, ALTS, OLD, LOCK, prior_scores
from .report_cross_development import texts
from .overrides import HISTORIES
from .failed_choices import Trial, summarize
from .transport import PAIR, FILE
from .sql_runs import DIGEST
from .replace import LOCK_SHA
from .published import panel
from . import report_transport

ARMS = ("first", "last")
PLAN = ROOT / "prereg/v4_failed_choices.md"


def development(task, p, reader, arm, rep, graded):
    from exp1306_c2_conditional import extract_sql_clean

    seed = SEED[task] + rep - 1
    real = HISTORIES[arm] if task == "tab" else arm
    old, proof = texts(task, reader, arm, seed, p)
    slot = slice(None, None, -1) if task == "tab" else slice(None)
    output = [old["orig"][slot]]
    assert sha256_file(LOCK) == LOCK_SHA
    lock = load_json(LOCK)[task]
    assert p.hashes == lock["hashes"]
    ref = lock["readers"][reader + "_" + real][str(seed)]
    assert proof["manifest"] == ref["meta"]["bill"]
    folder = RUN / "generative" / f"{task}_{reader}_{real}_{seed}" / "role0"
    done = load_json(folder / "complete.json")
    assert done["locked"] == LOCK_SHA
    proof["new"] = sha256_file(folder / "complete.json")
    scores = []
    if graded:
        checked = load_json(folder / "checked.json")
        assert checked["verified"] and checked["manifest"] == proof["new"]
        assert checked["scores"] == sha256_file(folder / "scores.json")
        proof["check"] = sha256_file(folder / "checked.json")
        values = load_json(folder / "scores.json")
        scores.append(prior_scores(p, task, reader, real, seed)[0])
    ids = [r["id"] for r in p.rows]
    for m in ALTS[task]:
        replacement = []
        points = []
        for s in (0, 1):
            key = f"{m}_{s}"
            path = folder / (key + ".json")
            assert done["digests"][key] == sha256_file(path)
            data = load_json(path)
            row = data["meta"]
            names = [OLD[task][1]] * 2
            names[s] = m
            assert (task, reader, seed, real, 0, names, LOCK_SHA) == tuple(
                row[k] for k in ("task", "reader", "seed", "arm", "role", "models", "locked")
            )
            assert ids == [x["id"] for x in data["rows"]]
            assert not any(x["truncated"] for x in data["rows"])
            fn = extract_sql_clean if task == "bird" else str.strip
            replacement.append([fn(x["raw"]) for x in data["rows"]])
            if graded:
                points.append([v[0] for v in values[key]])
        output.append(replacement)
        if graded:
            scores.append(points)
    return (
        np.array(output, object).transpose(1, 0, 2),
        np.array(scores, int).transpose(1, 0, 2) if graded else None,
        proof,
    )


def public(task, p, reader, arm, rep, graded):
    import sql_guard

    assert sha256_file(sql_guard.__file__) == sha256_file(ARCHIVE / "src/sql_guard.py")
    seed = SEED["bird"] + rep - 1
    folder = RUN / "transport" / f"{reader}_{arm}_{seed}"
    done = load_json(folder / "complete.json")
    cfg = done["cfg"]
    lock = load_json(FILE)
    assert sha256_file(FILE) == DIGEST == cfg["forecast"] and lock["public"][task] == p.hashes
    assert cfg["adapter"] == lock["runs"][reader + "_" + arm][str(seed)]["source"]["adapter"]
    assert (reader, arm, rep) == (cfg["reader"], cfg["arm"], cfg["rep"])
    proof = dict(new=sha256_file(folder / "complete.json"))
    gen = []
    for m in PAIR[:2]:
        row = []
        for s in (0, 1):
            name = f"{task}_{m}_{s}"
            path = folder / (name + ".json")
            assert sha256_file(path) == done["files"][name]
            rec = load_json(path)
            assert (
                rec["header"]["cfg"] == cfg
                and rec["header"]["name"] == name
                and len(p.rows) == len(rec["rows"])
            )
            row.append([sql_guard.stripped(z["text"]) if z["ended"] else "" for z in rec["rows"]])
        gen.append(row)
    scores = None
    if graded:
        grade, _, sources = report_transport.checked(task, reader, arm, rep)
        proof["check"] = sources["receipt"]
        scores = grade["success"].transpose(1, 0, 2)
    return np.array(gen, object).transpose(1, 0, 2), scores, proof


def lcb(task, p, reader, arm, rep, graded):
    seed = 131700 + rep
    outputs, proof = texts(task, reader, arm, seed, p)
    scores = None
    if graded:
        from .report_cross_development import SETS

        home = ARCHIVE / "runs/oral" / SETS[task][0] / f"lcb_in_domain_{reader}_{arm}_s{seed}__dev"
        data = load_json(home / "scores.json")
        assert data["unaided"][0]["id"] == p.rows[0]["id"]
        scores = []
        for j in (1, 2):
            rows = []
            for arm_name in ("orig", "upg"):
                series = data[f"{arm_name}_s{j}"]
                assert [r["id"] for r in series] == [r["id"] for r in p.rows]
                rows.append([int(r["all_pass"]) for r in series])
            scores.append(rows)
        scores = np.array(scores, int)
        proof["check"] = sha256_file(home / "checked.json")
    return np.stack([outputs["orig"], outputs["upg"]], axis=1), scores, proof


def apps(task, p, reader, arm, rep, graded):
    from .report_crossover import fetch

    (outcome, raw, _), links = fetch(task, reader, arm, rep, p, False)
    cols = [[f"{m}_{s}" for m in ("o37", "o332")] for s in (0, 1)]
    scores = np.array([[[r["pass"] for r in outcome[k]] for k in keys] for keys in cols], int)
    return (
        np.array([[raw[k] for k in keys] for keys in cols], object),
        scores if graded else None,
        links,
    )


def bundle(task, reader, n, graded):
    if task.startswith("public_"):
        names = (PAIR[0], PAIR[2], PAIR[1])
        task = task[7:]
        p = panel(task)
        method = public
    elif task in ("lcb", "apps"):
        names = ("o37", "phi14", "o332")
        if task == "lcb":
            p = load_panel(task, models=names)
            method = lcb
        else:
            from .crossover import bank

            p = bank(task)
            method = apps
    else:
        names = OLD[task] + ALTS[task]
        p = load_panel(task, models=names)
        method = development
    results = [[method(task, p, reader, arm, i, graded) for arm in ARMS] for i in range(1, n + 1)]
    column = lambda k: np.stack([k[v] for v in names])
    values = lambda k: np.stack([np.stack([a[k] for a in pair]) for pair in results])
    trial = Trial(
        names,
        p.cluster,
        column(p.proposals),
        column(p.ok),
        column(p.signal),
        values(0),
        values(1) if graded else None,
    )
    return trial, dict(inputs=[[a[2] for a in row] for row in results], proposals=p.hashes)


def run(task, reader, n, graded):
    trial, proof = bundle(task, reader, n, graded)
    table = summarize(trial)
    flavor = "grades" if graded else "text"
    tag = f"{task}_{reader}_{n}_{flavor}"
    record = dict(
        task=task,
        reader=reader,
        seeds=n,
        n=len(trial.cluster),
        kind=flavor,
        plan=sha256_file(PLAN),
        sources=proof,
        solvers=list(trial.order),
        stats=table,
    )
    save_json(REPORT / "failed_choices" / (tag + ".json"), record, overwrite=True)
    for k in ("all", "001", "110"):
        u = table[k]
        print(tag, k, u["any_seed"], "/", u["n"], u["forward"], u["reverse"], u["conditional"]["pp"])
        if "predictions" in u:
            v = u["predictions"]
            print(
                "  old, rule, screen, off, n",
                *[v["grade" if graded else "literal"][j]["pp"] for j in ("old", "rule", "screen")],
                v["disagree"]["pp"],
                v["disagree"]["n"],
            )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("task", choices=("bird", "tab", "lcb", "public_bird", "public_spider", "apps"))
    a.add_argument("reader", choices=("qwen3", "o37"))
    a.add_argument("--n", type=int, choices=(1, 2, 3), default=1)
    a.add_argument("--graded", action="store_true")
    run(**vars(a.parse_args()))
