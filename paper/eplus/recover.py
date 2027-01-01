"""Private-side CPU replay. No fitting, generation or new grading protocols."""

from pathlib import Path
import sys, os, json
import numpy as np
from tiebench import load_json, hx, sha256_file
from v4 import REPORT

H = Path(__file__).resolve().parent
D = H / "build" / "recovery"
D.mkdir(parents=True, exist_ok=True)


def close(x, y):
    if isinstance(x, dict):
        assert x.keys() == y.keys(), (x.keys(), y.keys())
        for k in x:
            close(x[k], y[k])
    elif isinstance(x, list):
        for a, b in zip(x, y, strict=True):
            close(a, b)
    elif isinstance(x, float):
        assert abs(x - y) < 1e-8, (x, y)
    else:
        assert x == y, (x, y)


def finish(key, arrays, proof):
    assert all(v.dtype.kind in "iufb" for v in arrays.values())
    target = D / (key + ".npz")
    np.savez_compressed(target, **arrays)
    proof.update(
        job=os.environ.get("SLURM_JOB_ID"),
        program=sha256_file(__file__),
        out=sha256_file(target),
    )
    (D / (key + ".json")).write_text(json.dumps(proof, sort_keys=True, indent=2) + "\n")
    print("verified", key, len(arrays))


def advice(r):
    from v4 import suggestion_report as sr

    d = sr.d
    tr, ev, ref, conf, sample = inputs = sr.context(r)
    assert len(ev) == 15240
    frozen = load_json(REPORT / f"award/suggest-{r}-o332.json")
    assert hx(ref) == frozen["pack"]
    # The original enrollment excludes normalized test stems. Also check row IDs here.

    pool, counts = tr, ref["train"]
    assert not {e[0] for e in pool["sole"]} & {
        i[1] for t in d.TASKS for i in conf[t] + sample[t]
    }
    a = {}
    raw = {}
    data = {}
    keys = {}
    maps = {}
    grid = d.gate.accepted("o332")
    for arm in d.LOGGED:
        data[arm] = []
        for i, s in enumerate(d.SEEDS):
            scores, receipt = sr.collect(r, "o332", arm, s, inputs)
            assert receipt == frozen["jobs"][arm][i]
            job = receipt["job"]
            home, cfg = sr.run.station(r, "o332", arm, s, ref)
            rows, proof = d.assign(tr["sole"], "o332", arm, s, grid)
            assert proof == cfg["proof"]
            check = (
                proof["groups"],
                proof["targets"],
                proof["steps"],
                proof["batch"],
                hx([len(y) for x, y, c in rows]),
                receipt["initial"],
            )
            assert keys.setdefault(s, check) == check
            order = sorted(tr["sole"], key=lambda row: d.key(row[0], "rank", s))
            enrolled = []
            for j, (uid, targets, _) in enumerate(order):
                front, flip = d.display(uid, s)
                cue = d.bit(uid, "suggest", s)
                if str(uid) in grid and grid[str(uid)][front, flip, cue]:
                    enrolled.append(
                        (
                            uid,
                            j,
                            front,
                            flip,
                            cue,
                            d.bit(uid, "new", s),
                            int(bool(targets[1])),
                        )
                    )
            enrolled = enrolled[: len(rows)]
            assert hx([k[0] for k in enrolled]) == proof["groups"]
            loc = {v[0]: i for i, v in enumerate(tr["sole"])}
            a["train_" + str(s)] = np.array(
                [[loc[x[0]], *x[2:]] for x in enrolled], dtype=np.int32
            )
            maps[str(s)] = dict(
                ids=proof["groups"], targets=proof["targets"], steps=proof["steps"]
            )
            raw[str(job)] = dict(
                archive=sha256_file(home / (job + ".gz")),
                receipt=sha256_file(home / "complete.json"),
            )
            data[arm].append(scores)
        close(sr.stats.summary(data[arm]), frozen["absolute_rates_pct"][arm])
        for task in d.TASKS:
            for group, metrics in [
                (
                    "hidden",
                    "primary bad_correct good_correct no_correct bad_wrong good_wrong full_trace para bad_valid good_valid",
                ),
                ("sample", "proposal0 proposal1 fair_correct"),
            ]:
                for m in metrics.split():
                    a[arm + "_" + task + "_" + m] = np.stack(
                        [z[task][group][m] for z in data[arm]]
                    )
    for key, ctrl in [("main", "redraw"), ("removal", "remove")]:
        close(sr.stats.contrast(data, {"keep": 1, ctrl: -1}), frozen["contrasts"][key])
    finish("advice_" + r, a, dict(raw=raw, maps=maps, training_counts=counts))


def heading(task):
    from v4 import report_heading as h

    orig = h.summarize
    a = {}
    raw = {}

    def collect(batch, winner, cluster):
        if r + "_winner" not in a:
            a[r + "_winner"] = winner
            a[r + "_cluster"] = np.unique(cluster, return_inverse=True)[1]
            for arm, (grade, headers, copy) in batch.items():
                for k, v in [("grade", grade), ("copy", copy)]:
                    a[r + "_" + arm + "_" + k] = v.astype(np.int8)
        return orig(batch, winner, cluster)

    h.summarize = collect
    for r in ("o37", "qwen3"):
        h.report(task, r, "whole", 3, True)
        for arm in h.STAGES["whole"]:
            for s in h.d.SEEDS[:3]:
                p, _ = h.d.station("python" if task == "apps" else "sql", r, arm, s)
                raw[p.name] = dict(
                    receipt=sha256_file(p / "complete.json"),
                    grades=sha256_file(p / "grades.json"),
                )
    finish("heading_" + task, a, dict(raw=raw))


def token(task):
    from v4 import branch_events as b

    original = b.events
    a = {}
    k = []

    def collect(grade, strings, good, bad, left):
        val = original(grade, strings, good, bad, left)
        j = len(k)
        k.append(1)
        if j < len(b.PAIRS) * len(b.d.READERS):
            arm = b.PAIRS[j // len(b.d.READERS)]
            key = b.d.READERS[j % len(b.d.READERS)] + "_" + arm
            a[key + "_grades"] = grade.astype(np.int8)
            a[key + "_left"] = left
            a[key + "_copies"] = val[1]["copies"]
        return val

    b.events = collect
    b.main(task, True)
    finish(
        "token_" + task,
        a,
        dict(report=sha256_file(REPORT / f"token/events/{task}.json")),
    )


if __name__ == "__main__":
    {"advice": advice, "heading": heading, "token": token}[sys.argv[1]](sys.argv[2])
