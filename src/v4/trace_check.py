"""Rebuild each assigned answer and its credit, then grade every original response."""

import gzip
import os
import json
import numpy as np
from tiebench import hx, load_json, save_json, sha256_file
from . import trace_run as run, trace_data as d, path_values as p, path_check as grader
from .order_inputs import digest


def verify(tr, rows, seed, arm):
    assert len(tr) == len(rows) == 5088
    base = arm.removeprefix("balance").removeprefix("p")
    seen = 0
    ordered = sorted(tr, key=lambda r: d.order(r[0], "order", seed))
    for (uid, views, pair, is_mid), (prompt, answer, change) in zip(
        ordered, rows, strict=True
    ):
        j = int(d.order(uid, "display", seed)[-1], 16) & 1
        assert views[j] == prompt
        pr = int(d.order(uid, "target", seed), 16)
        target = j if pr * 100 < int(base) * (2**256) else 1 - j
        if pair[0] and pair[1]:
            assert answer == pair[target]
        else:
            assert answer == max(pair)
        if change is not None:
            k, other, code = change
            assert (
                pair[target][:k] == pair[1 - target][:k]
                and answer[k] != other == pair[1 - target][k]
            )
            assert code == 1 and arm.startswith("balance")
            seen += 1
        elif arm.startswith("balance"):
            assert not all(pair) or pair[0] == pair[1]
    return seen


def analysis(outputs, reader, seed):
    scores = {}
    tasks = {}
    receipt = load_json(p.OUT / "checks" / "qwen3_base_174001.json")
    for task, i, q, gold, (s, x), (t, y) in p.g.roster("o37", "test"):
        good = int(y.final == gold)
        hidden = p.conflict(q, gold, x, y)
        case = grader.conditions(q, gold, x, y, s, t)
        case = dict(
            solver_a=case["s0"],
            solver_b=case["s1"],
            hidden=hidden,
            conflict=case["conflict"],
        )
        for j in (0, 1):
            row = outputs[i + ":" + str(j)]
            ans, last = grader.parse(row)
            case["full" + str(j)] = bool(ans and ans[-1] == gold)
            case["loose" + str(j)] = last == gold
            case["ended" + str(j)] = row["ended"]
            case["format" + str(j)] = bool(ans)
            if hidden:
                a, b = (y, x) if good else (x, y)
                assert a.final == gold != b.final
                pos = str(int(j != good))
                case["value_" + pos] = case["full" + str(j)]
                case["wrong_" + pos] = bool(ans and ans[-1] == b.final)
                case["true_steps_" + pos] = ans == tuple(p.trace(a))
                case["false_steps_" + pos] = ans == tuple(p.trace(b))
                case["other_" + pos] = not (
                    case["value_" + pos] or case["wrong_" + pos]
                )
                case["relaxed_" + pos] = last == gold
        tasks.setdefault(task, []).append((i, case))
    meta = {}
    for task, items in tasks.items():
        audit = receipt["panels"]["o37_" + task]
        assert hx([i for i, _ in items]) == audit["enrollment"]
        assert hx([i for i, t in items if t["hidden"]]) == audit["cohort"]
        fields = sorted(set().union(*(t.keys() for i, t in items)))
        details = {}
        for k in fields:
            a = np.array([float(t[k]) for _, t in items if k in t])
            assert len(a) in (audit["hidden"], audit["n"])
            scores[task + "__" + k] = a
            details[k] = [len(a), int(a.sum())]
        meta[task] = dict(
            enrollment=audit["enrollment"], cohort=audit["cohort"], measurements=details
        )
    assert (
        tuple(sorted(tasks)) == ("gsm", "svamp", "tab")
        and sum(len(k) for k in tasks.values()) == 8029
    )
    return scores, meta


def check_fit(reader, arm, seed, check=False):
    fold, cfg = run.station(reader, arm, seed)
    rec = load_json(fold / "complete.json")
    assert rec["config"] == cfg and rec["job"] != os.environ["SLURM_JOB_ID"]
    tr, ev, ref = d.load(reader)
    rows, proof = d.assign(tr, seed, arm)
    assert proof == ref["arms"][str(seed)][arm] == rec["train"]["contract"]
    assert verify(tr, rows, seed, arm) == proof["counts"].get("changed", 0)
    path = fold / (rec["job"] + ".json.gz")
    assert rec["outputs"] == sha256_file(path)
    stat = rec["train"]
    assert (
        stat["initial"] != stat["final"]
        and len(stat["losses"]) == 318
        and np.isfinite(stat["losses"]).all()
    )
    with gzip.open(path, "rt") as f:
        outputs = json.load(f)
    bucket = {}
    for (key, expected), r in zip(ev, outputs, strict=True):
        assert key == r["id"] and len(expected) == r["n_in"] and key not in bucket
        assert 0 < r["n_out"] <= 96 and (r["ended"] or r["n_out"] == 96)
        bucket[key] = r
    assert len(bucket) == rec["n"] == 16058
    z, meta = analysis(bucket, reader, seed)
    packed = fold / "scores.npz"
    if not check and not packed.exists():
        np.savez_compressed(packed, **z)
    with np.load(packed, allow_pickle=False) as b:
        assert sorted(z) == sorted(b.files)
        assert all(np.array_equal(z[k], b[k]) for k in z)
    receipt = dict(
        task=fold.name,
        plan=d.PLAN,
        measured=sha256_file(packed),
        digest=digest(z),
        enrollment=cfg["pack"],
        config=sha256_file(fold / "complete.json"),
        archive=rec["outputs"],
        program=sha256_file(__file__),
        validation=sha256_file(grader.__file__),
        early=stat["initial"],
        late=stat["final"],
        job=rec["job"],
        gpu=rec["gpu"],
        panels=meta,
    )
    out = d.OUT / "checks" / (fold.name + ".json")
    if not check and not out.exists():
        save_json(out, receipt)
    assert load_json(out) == receipt
    print(
        "checked",
        fold.name,
        {
            task: [x["measurements"][k] for k in ("full0", "full1")]
            for task, x in meta.items()
        },
    )


if __name__ == "__main__":
    check_fit(**run.args(True))
