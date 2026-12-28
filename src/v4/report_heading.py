"""Grade paired writers under alternative answer headings."""

import argparse
from collections import Counter
from itertools import product

import numpy as np
from tiebench import load_json, save_json, sha256_file
from . import REPORT, ROOT
from . import heading_run as d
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
    core = contract["schedule"], contract["marginals"], contract["fork"], init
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


STAGES = dict(whole=d.ARMS[:2], at=d.ARMS[:4], away=d.ARMS[:6], all=d.ARMS)
DECODES = ("free", "answer", "solution")


def event(mask):
    return dict(
        n=int(mask.sum()), by_seed=mask.sum(1).tolist(), distinct=int(mask.any(0).sum())
    )


def passed(x):
    return (
        len(x["per_seed"]) == 3 and min(x["per_seed"]) > 0 and x["simultaneous6"][0] > 0
    )


def summarize(batch, winner, cluster):
    """All arrays are [fit, view, conflict]. Winner is the passing solver's index."""
    assert len(cluster) == len(winner) and np.isin(winner, (0, 1)).all()
    assert d.VIEWS == tuple(k + str(i) for k in DECODES for i in range(2))
    measure = sampler(cluster)
    by_arm = {}
    orientation = {}
    summary = {}
    correct_first = (winner[None, :] == np.arange(2)[:, None])[None, :, :]
    assert np.all(correct_first.sum(1) == 1)
    for arm, (success, head, copied) in batch.items():
        assert success.shape == head.shape == copied.shape
        assert success.ndim == 3 and success.shape[1:] == (6, len(winner))
        assert np.isin(success, (0, 1)).all() and np.isin(head, (-1, 0, 1)).all()
        assert (head[:, 2:4] == 0).all() and (head[:, 4:] == 1).all()
        by_arm[arm] = {}
        orientation[arm] = {}
        for j, view in enumerate(DECODES):
            sl = slice(2 * j, 2 * j + 2)
            grade = success[:, sl, :].astype(float)
            copy = copied[:, sl, :]
            tag = head[:, sl, :]

            def conditions(x):
                front = np.where(correct_first, x, 0).sum(1)
                back = np.where(~correct_first, x, 0).sum(1)
                return front, back, front - back

            u, v, gap = conditions(grade)
            _, _, heading_gap = conditions((tag == 0).astype(float))
            _, _, body_gap = conditions((copy == winner).astype(float))
            orientation[arm][view] = (gap, heading_gap, body_gap)
            by_arm[arm][view] = {
                k: measure(x)
                for k, x in dict(
                    front=u,
                    back=v,
                    gap=gap,
                    mean=grade.mean(1),
                    heading_gap=heading_gap,
                    answer=(tag == 0).mean(1),
                    allowed=(tag >= 0).mean(1),
                    body_gap=body_gap,
                    copy=(copy >= 0).mean(1),
                    copied_miss=((copy == 1 - winner) & (grade == 0)).mean(1),
                ).items()
            }

    effects = {}
    for stage in ("Whole", "At", "Away"):
        arms = [stage + t for t in "FL"]
        if not all(z in batch for z in arms):
            continue
        a, b = arms

        def eff(view, index):
            return (orientation[a][view][index] - orientation[b][view][index]) / 2

        g = {k: eff(k, 0) for k in DECODES}
        effects[stage] = g
        tests = dict(
            free=g["free"],
            answer=g["answer"],
            solution=-g["solution"],
            change=g["answer"] - g["solution"],
        )
        stat = {k: measure(t) for k, t in tests.items()}
        estimates = {v: measure(t) for v, t in g.items()}
        # All four writer/order cells must switch, with the prescribed orientation.
        paired = []
        for direction in (True, False):
            ok = np.full_like(g["free"], True, dtype=bool)
            free = ok.copy()
            exact = ok.copy()
            natural = ok.copy()
            header = ok.copy()
            for arm in arms:
                score, heads, copy = batch[arm]
                goal = correct_first if ((arm == a) == direction) else ~correct_first
                ok &= ((score[:, 2:4] == goal) & (score[:, 4:6] == ~goal)).all(1)
                free &= (score[:, :2] == goal).all(1)
                chosen = np.where(goal, winner, 1 - winner)
                exact &= ((copy[:, 2:4] == chosen) & (copy[:, 4:6] == 1 - chosen)).all(
                    1
                )
                natural &= (copy[:, :2] == chosen).all(1)
                header &= (heads[:, :2] == 0).all(1)
            paired.append(
                dict(
                    switch=event(ok),
                    matched=event(ok & free),
                    exact=event(ok & exact),
                    exact_free=event(ok & exact & natural & free),
                    exact_free_answer=event(ok & exact & natural & free & header),
                )
            )
        summary[stage] = dict(
            estimates=estimates,
            tests=stat,
            primary=all(passed(stat[k]) for k in DECODES),
            mixture=measure((5 * g["answer"] + 3 * g["solution"]) / 8),
            heading=measure(eff("free", 1)),
            continued={v: measure(eff(v, 2)) for v in DECODES},
            positive=paired[0],
            reverse=paired[1],
        )
    targets = {}
    if "At" in effects:
        for target in ("Whole", "Away"):
            if target in effects:
                ratio = 0.5 if target == "Whole" else 1
                cmp = {
                    v: measure(
                        (effects["At"][v] - ratio * effects[target][v])
                        * (-1 if v == "solution" else 1)
                    )
                    for v in DECODES
                }
                targets[target] = dict(
                    estimates=cmp, passed=all(map(passed, cmp.values()))
                )
    return dict(
        n=len(winner),
        clusters=len(set(cluster)),
        writers=by_arm,
        outcomes=summary,
        localization=targets,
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
    same = None
    arms = STAGES[stage]
    for a, s in product(arms, seeds):
        x, key, tokens, receipt = review(p, ix, task, mode, reader, a, s, prop)
        if same is None:
            same = tokens
        assert same == tokens and len(set(tokens)) == len(d.VIEWS)
        assert keys.setdefault(s, key) == key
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
                k: [round(v["estimates"][t]["point"], 2) for t in DECODES]
                for k, v in results[field]["outcomes"].items()
            },
        )
    card = dict(
        protocol=d.PLAN,
        program=sha256_file(__file__),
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
