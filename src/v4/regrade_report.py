"""An unchanged scalar coin graded on fresh InternLM2 measurements."""

from argparse import ArgumentParser
from fractions import Fraction as Q
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np

from . import regrade_score as model, regrade_inputs as d
from . import ROOT, NEW
from tiebench import load_json, sha256_file, save_json
import audit_gpqa
import frozen_coin as method
from question_run import load

B = 10


def options(task, mode):
    root = NEW / "choices/majority/anonymous"
    key = "original_" + task
    doc = load_json(root / "panels.json")[key]
    original = load(root, key, doc)
    x, head = d.d.ppe.load(d.d.PPE, task)
    assert (
        head["models"][:13] == doc["names"]
        and doc["names"][B] == "internlm2-20b-reward"
    )
    baseline = next(v for v in doc["order"] if v != B)
    data, meta = model.checked(task, mode)
    slots = x["original"].reshape(-1, 10)
    assert data.shape == x["original"].shape
    scores = np.zeros((len(slots), 32), float)
    for j, row in enumerate(slots):
        scores[j, row] = data[j].ravel()
        assert np.array_equal(scores[j, row], data[j].ravel())
    fresh = []
    counts = []
    for i, (r, (good, bad, first, table)) in enumerate(
        zip(original, audit_gpqa.prepare(x), strict=True)
    ):
        vectors = np.array(sorted(table))
        assert np.array_equal(r, np.stack([table[tuple(v)] for v in vectors]))

        def credits(tab):
            diff = tab[np.array(good)] - tab[vectors]
            return np.where(first, diff > 0, diff >= 0), diff

        old, z = credits(x["scores"][i, :, B])
        new, y = credits(scores[i])
        assert np.array_equal(r[:, B], old.sum(1))
        rec = r.copy()
        rec[:, B] = new.sum(1)
        assert np.array_equal(
            rec[:, [j for j in range(13) if j != B]],
            r[:, [j for j in range(13) if j != B]],
        )
        fresh.append(rec)
        idx = sorted(table).index(bad)
        counts.append(
            [
                len(old),
                old.size,
                int((old != new).sum()),
                int((z == 0).sum()),
                int((y == 0).sum()),
                int((rec[:, B] != r[:, B]).sum()),
                int((old[idx] != new[idx]).sum()),
                int(old[idx].sum()),
                int(new[idx].sum()),
            ]
        )
    keys = [
        "options",
        "exposures",
        "preference_changes",
        "reference_ties",
        "new_ties",
        "credit_changes",
        "released_changes",
        "released_before",
        "released_after",
    ]
    changes = dict(zip(keys, map(int, np.sum(counts, axis=0)), strict=True))
    assert changes["released_before"] == doc["reference"][B]
    changes["mean_score"] = str(sum(Q(int(r[:, B].sum()), len(r)) for r in fresh))
    changes["released_total"] = 5 * len(slots)
    return (
        original,
        fresh,
        x["groups"].tolist(),
        baseline,
        dict(evidence=meta, changes=changes, source=doc["sha"]),
    )


def compute(job):
    data, feature, labels, baseline, ks, key, label = job
    case = method.evaluate(data, feature, labels, B, baseline, ks)
    return key, label, case


def run(task, mode, out, jobs, check):
    old, new, labels, baseline, report = options(task, mode)
    report.update(
        routine=sha256_file(__file__),
        code={
            name: sha256_file(ROOT / "demo/matching" / (name + ".py"))
            for name in [
                "audit_gpqa",
                "frozen_coin",
                "forms",
                "question_law",
                "score_columns",
                "binary_law",
            ]
        },
    )
    denom = 5 * len(labels)
    ks = [1, (denom + 99) // 100] + ([(denom + 49) // 50] if task == "gpqa" else [])
    tasks = []
    for key, g in [("rows", list(range(len(labels)))), ("questions", labels)]:
        for name, data, feature in [
            ("initial", old, old),
            ("frozen", new, old),
            ("refit", new, new),
        ]:
            tasks.append((data, [x[:, B] for x in feature], g, baseline, ks, key, name))
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        for k, h, record in ex.map(compute, tasks):
            report.setdefault(k, {})[h] = record
    for key in ["rows", "questions"]:
        a = report[key]
        for name in ("initial", "frozen", "refit"):
            info = a[name]
            first = info["tests"]["1"]
            assert (
                a["frozen"]["tests"]["1"]["independent"]
                == a["refit"]["tests"]["1"]["independent"]
            )
            assert (
                a[name]["tests"]["1"]["independent"]
                == report["rows"][name]["tests"]["1"]["independent"]
            )
            if name == "initial" and task == "gpqa":
                expected = 0.650057 if key == "rows" else 0.516255972
                assert abs(float(first["coin"]["lower"]) - expected) < 1e-5
            print(
                task,
                mode,
                key,
                name,
                first["coin"]["bounds"],
                info["result"],
                flush=True,
            )
    print(report["changes"])
    dest = out / (task + "_" + mode + ".json")
    if not check and not dest.is_file():
        save_json(dest, report)
    assert json.loads(dest.read_bytes()) == report
    print("verified", dest.name)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("task", choices=d.TASKS)
    p.add_argument("mode", choices=model.MODES)
    p.add_argument("--check", action="store_true")
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args()
    run(args.task, args.mode, d.OUTPUT / "transfer", args.jobs, args.check)
