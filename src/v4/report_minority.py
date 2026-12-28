"""Grade paired writers under fixed, minority program probability."""

import argparse
from collections import Counter
from itertools import product

import numpy as np
from tiebench import load_json, save_json, sha256_file
from . import REPORT, ROOT
from . import minority_run as d
from . import report_heading as hd
from .report_heading import block, event, passed, DECODES
from .report_names import read
from .cross_metrics import clean, sampler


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
            tags = d.grid.HEADS
            if v.startswith("free"):
                h = d.grid.strip(r["raw"])[0]
            else:
                h = tags[int(v.startswith("solution"))]
            freq[h or "missing"] += 1
            hs.append(tags.index(h) if h else -1)
            submit = clean(attempt)
            matches = [a for a in (0, 1) if submit and submit == proposals[a, j]]
            assert len(matches) <= 1
            bs.append(matches[0] if matches and r["ended"] else -1)
        assert check["tags"][task][v] == dict(freq)
        owners.append(hs)
        copied.append(bs)
    core = contract["schedule"], contract["answers"], contract["fork"], init
    results = dict(
        receipt=receipt,
        caps={k: r["capped"] for k, r in check["costs"][task].items()},
        train_seconds=check["train"]["training_seconds"],
        verified=True,
    )
    return (grades, np.array(owners, int), np.array(copied, int)), core, tokens, results


STAGES = dict(ends=d.ARMS[:4], all=d.ARMS)


def summarize(batch, winner, cluster):
    # Identical arrays and vocabulary to the fair teacher. Its within-arm
    # diagnostics apply unchanged. Its phase comparisons do not apply.
    info = hd.summarize(batch, winner, cluster)
    assert not info.pop("outcomes") and not info.pop("localization")
    measure = sampler(cluster)
    front = (winner[None, :] == np.arange(2)[:, None])[None, :, :]
    estimates = {}
    contrasts = {}
    response = {}
    tests = {}
    for k in d.grid.LEVELS:
        a, b = [f"P{k}{h}" for h in "FL"]
        if a not in batch:
            assert b not in batch
            continue
        assert b in batch
        response[k] = {}
        estimates[str(k)] = {}
        for j, v in enumerate(DECODES):
            delta = (
                batch[a][0][:, 2 * j : 2 * j + 2].astype(float)
                - batch[b][0][:, 2 * j : 2 * j + 2]
            ) / 2
            diff = np.where(front, delta, -delta).sum(1)
            response[k][v] = diff
            estimates[str(k)][v] = measure(diff)
            actual = estimates[str(k)][v]["point"]
            expected = (
                info["writers"][a][v]["gap"]["point"]
                - info["writers"][b][v]["gap"]["point"]
            ) / 2
            assert abs(actual - expected) < 1e-8
        for arm in (a, b):
            tests["modal" + arm] = measure((batch[arm][1][:, :2] == 0).mean(1) - 0.5)

    for view in DECODES:
        lo, hi = [response[k][view] for k in (9, 15)]
        tests[view + "9"] = measure(-lo if view == "solution" else lo)
        tests[view + "15"] = measure(-hi)
        contrasts[view] = lo - hi
        tests[view + "_change"] = measure(lo - hi)
    tests["specific"] = measure(contrasts["answer"] - contrasts["solution"])
    vals = {k: passed(v) for k, v in tests.items()}
    out = {}
    for direction, label in ((True, "exchange"), (False, "reverse")):
        switch = np.ones_like(response[9]["free"], bool)
        common = switch.copy()
        copied = switch.copy()
        for k, h in product((9, 15), "FL"):
            success, head, copy = batch[f"P{k}{h}"]
            predict = front if (((k == 9) == (h == "F")) == direction) else ~front
            switch &= (success[:, :2] == predict).all(1)
            common &= (head[:, :2] == 0).all(1)
            exact = np.where(predict, winner[None, None, :], 1 - winner[None, None, :])
            copied &= (copy[:, :2] == exact).all(1)
        out[label] = dict(
            cases=event(switch),
            modal=event(switch & common),
            exact=event(switch & copied),
            modal_exact=event(switch & copied & common),
        )
    if 12 in response:
        info["descending"] = {
            v: estimates["9"][v]["point"]
            >= estimates["12"][v]["point"]
            >= estimates["15"][v]["point"]
            for v in DECODES
        }
    return dict(
        **info,
        **out,
        estimates=estimates,
        tests=tests,
        passed=vals,
        primary=all(vals[k] for k in ("free9", "free15", "free_change")),
        forced=all(vals[k] for k in ("answer9", "answer15", "answer_change")),
        auxiliary=vals["solution9"] and vals["solution15"],
        weaker=vals["free_change"],
    )


def report(task, reader, stage, n, check):
    mode = "python" if task == "apps" else "sql"
    p, _, _, ix = d.sample_bank(task)
    pair = d.PAIR[mode]
    prop = np.array([[clean(p.proposals[a][i]) for i in ix] for a in pair], object)
    seeds = d.SEEDS[:n]
    keys = {}
    jobs = {}
    joined = {}
    equal_full = {}
    equal_program = {}
    equal_single = {}
    same = None
    arms = STAGES[stage]
    for a, s in product(arms, seeds):
        x, key, tokens, receipt = review(p, ix, task, mode, reader, a, s, prop)
        if same is None:
            same = tokens
        assert same == tokens and len(set(tokens)) == len(d.VIEWS)
        assert keys.setdefault(s, key) == key
        proof = load_json(d.enrollment(mode, reader, s))["arms"][a]
        assert equal_full.setdefault((s, a[:-1]), proof["full"]) == proof["full"]
        assert (
            equal_program.setdefault((s, a[-1]), proof["stripped"]) == proof["stripped"]
        )
        assert equal_single.setdefault(s, proof["single"]) == proof["single"]
        joined[a, s] = x
        jobs[f"{a}_{s}"] = receipt
    fields = ("pass", "replay", "strict") if mode == "python" else ("success", "strict")
    primary = np.stack([p.ok[m][ix] for m in pair]).astype(int)
    assert (primary.sum(0) == 1).all()
    results = {}
    for field in fields:
        valid = np.array([[int(p.by_model[m][i][field]) for i in ix] for m in pair])
        keep = (valid == primary).all(0)
        if field == fields[0]:
            assert keep.all()
        cluster = p.cluster[ix][keep]
        assert len(set(cluster)) >= 2
        y = block(joined, arms, seeds, field)
        batch = {a: [z[:, :, keep] for z in args] for a, args in y.items()}
        results[field] = summarize(batch, primary[1, keep], cluster)
        print(
            task,
            reader,
            n,
            field,
            int(keep.sum()),
            {
                k: [round(v[t]["point"], 2) for t in DECODES]
                for k, v in results[field]["estimates"].items()
            },
        )
    card = dict(
        protocol=d.PLAN,
        program=sha256_file(__file__),
        metrics=sha256_file(hd.__file__),
        task=task,
        reader=reader,
        seeds=list(seeds),
        stage=stage,
        jobs=jobs,
        order=same,
        primary=fields[0],
        results=results,
    )
    dst = REPORT / d.REPORT_KEY / f"{task}_{reader}_{stage}_{n}s.json"
    if not check:
        save_json(dst, card)
    assert load_json(dst) == card
    print(sha256_file(dst))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("bird", "spider", "apps"))
    p.add_argument("reader", choices=d.READERS)
    p.add_argument("stage", choices=STAGES)
    p.add_argument("n", type=int, choices=(1, 3))
    p.add_argument("--check", action="store_true")
    report(**vars(p.parse_args()))
