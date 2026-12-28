"""Join header decisions, independently graded bodies, and forced prefixes."""

import argparse
from collections import Counter
from itertools import product

import numpy as np
from tiebench import load_json, save_json, sha256_file
from . import REPORT, ROOT
from . import prefix_link as d
from . import prefix_metrics as analysis
from .report_names import read
from .cross_metrics import clean


def review(p, ix, task, mode, reader, arm, seed, proposals):
    (grades, text), (contract, init), tokens, receipt = read(
        p, ix, task, mode, reader, arm, seed, d
    )
    path, cfg = d.station(mode, reader, arm, seed)
    done = load_json(path / "complete.json")
    check = load_json(path / "checked.json")
    enrolled = load_json(d.enrollment(mode, reader, seed))
    assert done["config"] == cfg and done["design"] == sha256_file(d.__file__)
    assert done["program"] == sha256_file(d.nr.__file__)
    assert done["runtime"] == sha256_file(ROOT / "src/v4/crossover.py")
    assert enrolled["arms"][arm] == contract == done["train"]["contract"]
    assert done["train"]["initial"] == init and done["train"]["final"] != init
    assert (
        enrolled["panels"][task]["bank"] == p.hashes
        and enrolled["masks"] == cfg["masks"]
    )
    owners = []
    copied = []
    for v in d.VIEWS:
        loc = f"{task}_{v}"
        f = path / ("run_" + done["job"]) / (loc + ".json")
        assert sha256_file(f) == done["files"][loc]
        raw = load_json(f)
        assert raw["header"]["tokens"] == check["costs"][task][v]["tokens"]
        hs = []
        bs = []
        freq = Counter()
        for j, (i, r, attempt) in enumerate(zip(ix, raw["rows"], text[v], strict=True)):
            assert p.rows[i]["id"] == r["id"] == grades[v][j]["id"]
            tags = d.grid.owners(r["id"])
            if v.startswith("free"):
                h = d.grid.strip(r["raw"])[0]
            else:
                h = tags[int(v[-1]) ^ int(v.startswith("last"))]
            freq[h or "missing"] += 1
            hs.append(tags.index(h) if h else -1)
            submit = clean(attempt)
            matches = [a for a in (0, 1) if submit and submit == proposals[a, j]]
            assert len(matches) <= 1
            bs.append(matches[0] if matches else -1)
        assert check["tags"][task][v] == dict(freq)
        owners.append(hs)
        copied.append(bs)
    core = contract["schedule"], init
    results = dict(
        receipt=receipt,
        caps={k: r["capped"] for k, r in check["costs"][task].items()},
        train_seconds=check["train"]["training_seconds"],
        verified=True,
    )
    return (grades, np.array(owners, int), np.array(copied, int)), core, tokens, results


def block(joined, arms, seeds, field):
    out = {}
    for arm in arms:
        arrays = []
        for seed in seeds:
            records, header, copy = joined[(arm, seed)]
            scores = np.array([[z[field] for z in records[v]] for v in d.VIEWS], float)
            arrays.append((scores, header, copy))
        out[arm] = [np.stack(q, axis=0) for q in zip(*arrays, strict=True)]
    return out


def report(task, reader, n, grid, check):
    mode = "python" if task == "apps" else "sql"
    p, _, _, ix = d.sample_bank(task)
    pair = d.PAIR[mode]
    props = np.array([[clean(p.proposals[a][i]) for i in ix] for a in pair], object)
    seeds = d.SEEDS[:n]
    studies = {}
    references = {}
    inputs = {}
    joined = {}
    common = None
    groups = d.ARMS if grid else d.ARMS[:4]
    for a, s in product(groups, seeds):
        data, core, tokens, receipt = review(p, ix, task, mode, reader, a, s, props)
        if common is None:
            common = tokens
        assert tokens == common and len(set(tokens)) == len(d.VIEWS)
        assert references.setdefault(s, core) == core
        inputs[f"{a}_{s}"] = receipt
        joined[(a, s)] = data
    fields = ("pass", "replay", "strict") if mode == "python" else ("success", "strict")
    for field in fields:
        answers = np.array([[int(p.by_model[m][i][field]) for i in ix] for m in pair])
        keep = answers.sum(0) == 1
        if field == fields[0]:
            assert keep.all() and np.array_equal(answers[1], p.ok[pair[1]][ix])
        cluster = p.cluster[ix][keep]
        if len(set(cluster)) < 2:
            studies[field] = dict(size=int(keep.sum()), reason="fewer than two groups")
            continue
        v = block(joined, groups, seeds, field)
        batch = {a: [x[:, :, keep] for x in t] for a, t in v.items()}
        full = analysis.pack(batch, answers[1][keep], cluster)
        if n == 3:
            part = {a: [x[1:] for x in t] for a, t in batch.items()}
            full["later"] = analysis.pack(part, answers[1][keep], cluster)["changes"]
        u = full["changes"]
        print(
            task,
            reader,
            field,
            "n",
            len(cluster),
            "values",
            [
                (
                    k,
                    *[
                        round(v, 2)
                        for v in (
                            x["gap"]["point"],
                            x["tag_gap"]["point"],
                            x["force_effect"]["point"],
                        )
                    ],
                )
                for k, x in full["levels"].items()
            ],
            "change",
            [round(v, 3) for v in (u["gap"]["point"], *u["gap"]["simultaneous6"])],
            flush=True,
        )
        studies[field] = full
    info = dict(
        n=n,
        arms=list(groups),
        task=task,
        reader=reader,
        solver=list(pair),
        covered=len(ix),
        seeds=list(seeds),
        primary_grade=fields[0],
        program=sha256_file(__file__),
        stats=sha256_file(analysis.__file__),
        protocol=d.PLAN,
        bank=p.hashes,
        inputs=inputs,
        views=common,
        references={str(k): list(v) for k, v in references.items()},
        results=studies,
    )
    if grid:
        prior = REPORT / d.REPORT_KEY / f"{task}_{reader}_{n}s.json"
        if prior.is_file():
            before = load_json(prior)
            assert all(info["inputs"][k] == t for k, t in before["inputs"].items())
            for f, v in before["results"].items():
                if "levels" not in v:
                    continue
                assert all(studies[f]["levels"][k] == z for k, z in v["levels"].items())
    name = f"{task}_{reader}_{n}s" + ("_grid" if grid else "") + ".json"
    file = REPORT / d.REPORT_KEY / name
    if file.exists() or check:
        assert load_json(file) == info
    else:
        print(save_json(file, info))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("task", choices=("bird", "spider", "apps"))
    cli.add_argument("reader", choices=d.READERS)
    cli.add_argument("--n", type=int, choices=(1, 3), required=True)
    cli.add_argument("--grid", action="store_true")
    cli.add_argument("--check", action="store_true")
    report(**vars(cli.parse_args()))
