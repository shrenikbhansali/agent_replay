"""Verify the eight-path invariants and compare held-out paired reversals."""

import argparse
from collections import Counter
from itertools import product

import numpy as np
from tiebench import load_json, save_json, sha256_file
from . import REPORT, ROOT
from . import mode_run as d
from . import report_heading as hd
from .report_heading import event, passed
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
                h = tags[3 * int(v.startswith("program"))]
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


def block(joined, arms, seeds, field):
    """The four-heading study forces Program in the third pair of displays."""
    out = {}
    for arm in arms:
        arrays = []
        for seed in seeds:
            grades, head, copy = joined[arm, seed]
            assert set(grades) == set(d.VIEWS)
            y = [[z[field] for z in grades[v]] for v in d.VIEWS]
            arrays.append((np.array(y, float), head, copy))
        out[arm] = [np.stack(a) for a in zip(*arrays, strict=True)]
    return out

STAGES = dict(all=d.ARMS)
DECODES = ("free", "answer", "program")


def summarize(batch, winner, cluster):
    assert len(cluster) == len(winner) and np.isin(winner, (0, 1)).all()
    assert d.VIEWS == tuple(k + str(i) for k in DECODES for i in range(2))
    measure = sampler(cluster)
    front = (winner[None, :] == np.arange(2)[:, None])[None, :, :]
    gaps = {}
    writers = {}
    tests = {}
    for arm in d.ARMS:
        success, head, copy = batch[arm]
        assert success.shape == head.shape == copy.shape
        assert success.ndim == 3 and success.shape[1:] == (6, len(winner))
        assert np.isin(success, (0, 1)).all() and np.isin(copy, (-1, 0, 1)).all()
        assert np.isin(head, (-1, 0, 1, 2, 3)).all()
        assert (head[:, 2:4] == 0).all() and (head[:, 4:] == 3).all()
        writers[arm] = {}
        for j, v in enumerate(DECODES):
            sl = slice(2 * j, 2 * j + 2)
            y = success[:, sl].astype(float)
            t = head[:, sl]
            c = copy[:, sl]
            u = np.where(front, y, 0).sum(1)
            z = np.where(~front, y, 0).sum(1)
            gaps[arm, v] = u - z
            results = {
                k: measure(x)
                for k, x in dict(
                    first=u,
                    last=z,
                    gap=u - z,
                    mean=y.mean(1),
                    copy=(c >= 0).mean(1),
                    wrong_copy=((c == 1 - winner) & (y == 0)).mean(1),
                ).items()
            }
            if v == "free":
                counts = {
                    h: (t == k).sum((1, 2)).tolist() for k, h in enumerate(d.grid.HEADS)
                }
                counts["missing"] = (t < 0).sum((1, 2)).tolist()
                freq = np.array(list(counts.values()))
                assert np.all(freq.sum(0) == 2 * len(winner))
                results["headings"] = counts
                results["modal"] = (freq[0] > freq[1:].max(0)).tolist()
                results["answer"] = measure((t == 0).mean(1))
            writers[arm][v] = results
    response = {}
    estimates = {}
    for label in ("M", "P"):
        response[label] = {}
        estimates[label] = {}
        for v in DECODES:
            c = (gaps[label + "F", v] - gaps[label + "L", v]) / 2
            response[label][v] = c
            estimates[label][v] = measure(c)
    changes = {}
    for v in DECODES:
        m, p = [response[k][v] for k in ("M", "P")]
        tests[v + "M"] = measure(-m if v == "program" else m)
        tests[v + "P"] = measure(-p)
        changes[v] = m - p
        tests[v + "_change"] = measure(m - p)
    tests["specific"] = measure(changes["answer"] - changes["program"])
    vals = {k: passed(v) for k, v in tests.items()}
    out = {}
    for direction, name in ((True, "exchange"), (False, "reverse")):
        switch = np.ones_like(response["M"]["free"], bool)
        common = switch.copy()
        copied = switch.copy()
        for arm in d.ARMS:
            scores, heading, copy = batch[arm]
            want_first = arm in ("MF", "PL")
            expected = front if want_first == direction else ~front
            switch &= (scores[:, :2] == expected).all(1)
            common &= (heading[:, :2] == 0).all(1)
            ids = np.where(expected, winner[None, None, :], 1 - winner[None, None, :])
            copied &= (copy[:, :2] == ids).all(1)
        out[name] = dict(
            cases=event(switch),
            modal=event(switch & common),
            exact=event(switch & copied),
            modal_exact=event(switch & common & copied),
        )
    return dict(
        n=len(winner),
        clusters=len(set(cluster)),
        writers=writers,
        estimates=estimates,
        tests=tests,
        passed=vals,
        **out,
        primary=all(vals[k] for k in ("freeM", "freeP", "free_change")),
        forced=all(vals[k] for k in ("answerM", "answerP", "answer_change")),
        auxiliary=vals["programM"] and vals["programP"],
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
        assert equal_full.setdefault(s, proof["full"]) == proof["full"]
        assert equal_program.setdefault((s, a[-1]), proof["fixed"]) == proof["fixed"]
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
