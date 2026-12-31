"""Join paired grade vectors at matched theoretical odds. Never pool students or domains."""

import argparse
from itertools import product

import numpy as np
from tiebench import load_json, sha256_file
from . import moving_boundary as d
from .cross_metrics import clean
from .report_names import read
from .report_parity import intstats


def summaries(cluster, n):
    groups, idx = np.unique(cluster, return_inverse=True)
    k = len(groups)
    assert k > 1
    rng = np.random.default_rng(311226 + n)
    weights = rng.multinomial(k, np.ones(k) / k, size=10000)
    seeds = rng.multinomial(n, np.ones(n) / n, size=10000) / n

    def stat(values):
        assert values.shape == (n, len(cluster))
        means, draws, leave = intstats(
            values, (idx, np.ones(len(idx), int)), weights, seeds
        )
        assert np.isfinite(draws).all()
        tail = 2.5 / 6
        lo, x, a, b, y, hi = np.percentile(draws, [tail, 2.5, 5, 95, 97.5, 100 - tail])
        return dict(
            point=means.mean(),
            per_seed=means.tolist(),
            ci95=[x, y],
            ci90=[a, b],
            adjusted=[lo, hi],
            leave_one=[leave.min(), leave.max()],
        )

    return stat


def vectors(scores, tag, copy, cap, right, side):
    assert side in (0, 1)
    assert right.shape == (scores.shape[1],)
    assert np.isin(scores, [0, 1]).all() and scores.shape[0] == 6

    def gap(v):
        return (v[0].astype(float) - v[1].astype(float)) * (1 - 2 * right)

    return dict(
        gap=gap(scores[:2]),
        tag_gap=gap(tag == right[None, :]),
        favored=gap(scores[2 + 2 * side : 4 + 2 * side]),
        other=gap(scores[4 - 2 * side : 6 - 2 * side]),
        success=scores[:2].mean(0),
        tagged=(tag >= 0).mean(0),
        copies=copy.mean(0),
        caps=cap.mean(0),
    )


def pair(left, right):
    assert left.keys() == right.keys()
    return {k: (left[k] - right[k]) / 2 for k in ("gap", "tag_gap", "favored", "other")}


def direction(stat, sign):
    return bool(
        min(sign * x for x in stat["per_seed"]) > 0
        and min(sign * x for x in stat["adjusted"]) > 0
    )


def analyze(task, reader):
    mode = "python" if task == "apps" else "sql"
    field = "pass" if mode == "python" else "success"
    p, _, _, ix = d.sample_bank(task)
    ids = d.PAIR[mode]
    responses = [[clean(p.proposals[k][i]) for k in ids] for i in ix]
    passes = np.array([[int(p.by_model[k][i][field]) for i in ix] for k in ids])
    assert (passes.sum(0) == 1).all()
    right = passes[1]
    clusters = p.cluster[ix]
    refs = {}
    cards = {}
    common = None

    def collect(module, arm, seed):
        nonlocal common
        (grades, bodies), (contract, initial), tokens, digest = read(
            p, ix, task, mode, reader, arm, seed, module
        )
        folder, cfg = module.station(mode, reader, arm, seed)
        receipt = load_json(folder / "complete.json")
        assert receipt["design"] == sha256_file(module.__file__)
        assert receipt["program"] == sha256_file(d.old.nr.__file__)
        assert receipt["config"] == cfg
        assert receipt["train"]["contract"] == contract
        assert receipt["train"]["initial"] == initial
        assert receipt["train"]["final"] != initial
        if module is d:
            assert (
                contract
                == load_json(d.enrollment(mode, reader))[f"{arm}_{seed}"]["contract"]
            )
        else:
            assert (
                contract == load_json(d.old.enrollment(mode, reader, seed))["arms"][arm]
            )
        if common is None:
            common = tokens
        assert tokens == common and d.VIEWS == module.VIEWS
        sig = (contract["schedule"], initial, contract["answers"])
        assert refs.setdefault(seed, sig) == sig
        cards[folder.name] = digest
        scores = np.array([[int(x[field]) for x in grades[v]] for v in d.VIEWS])
        tags = []
        capped = []
        copies = []
        for view in d.VIEWS[:2]:
            key = f"{task}_{view}"
            path = folder / ("run_" + receipt["job"]) / (key + ".json")
            assert sha256_file(path) == receipt["files"][key]
            answer = load_json(path)
            assert answer["header"]["tokens"] == tokens[len(tags)]
            assert [x["id"] for x in answer["rows"]] == [p.rows[i]["id"] for i in ix]
            headers = []
            for row in answer["rows"]:
                tag = d.grid.strip(row["raw"])[0]
                headers.append(d.grid.owners(row["id"]).index(tag) if tag else -1)
            tags.append(headers)
            capped.append([not r["ended"] for r in answer["rows"]])
            copies.append(
                [
                    bool(clean(body)) and clean(body) in valid
                    for body, valid in zip(bodies[view], responses, strict=True)
                ]
            )
        return vectors(
            scores,
            np.array(tags),
            np.array(copies),
            np.array(capped),
            right,
            int(arm[0] == "L"),
        )

    def stack(module, arm, seeds):
        rows = [collect(module, arm, s) for s in seeds]
        return {k: np.stack([x[k] for x in rows]) for k in rows[0]}

    full = summaries(clusters, len(d.SEEDS))
    partial = summaries(clusters, len(d.old.SEEDS))
    new = {arm: stack(d, arm, d.SEEDS) for arm in d.ARMS}
    hist = {s + k: stack(d.old, s + k, d.old.SEEDS) for s, k in product("FL", "57")}
    prior = load_json(d.REPORT / "prefix_link" / f"{task}_{reader}_3s_grid.json")
    paired = {}
    matched = {}
    for level, k in zip(d.LEVELS, "57", strict=True):
        paired[level] = pair(new["F" + level], new["L" + level])
        baseline = pair(hist["F" + k], hist["L" + k])
        ref = prior["results"][field]["levels"][k]["gap"]
        assert np.allclose(ref["per_seed"], 100 * baseline["gap"].mean(1))
        matched[level] = {
            field_name: partial(paired[level][field_name][:3] - baseline[field_name])
            for field_name in ("gap", "favored")
        }
    contrasts = {
        key: {t: full(x) for t, x in row.items()} for key, row in paired.items()
    }
    shift = full(paired["high"]["gap"] - paired["low"]["gap"])

    def reverse(k):
        return direction(contrasts["low"][k], -1) and direction(contrasts["high"][k], 1)

    observed = dict(
        reversal=reverse("gap") and direction(shift, 1),
        favored=reverse("favored"),
        tags=all(direction(x["tag_gap"], 1) for x in contrasts.values()),
        other=all(direction(x["other"], -1) for x in contrasts.values()),
        equivalent=all(
            min(x["gap"]["ci90"]) > -5 and max(x["gap"]["ci90"]) < 5
            for x in matched.values()
        ),
    )
    out = dict(
        reader=reader,
        task=task,
        n=len(ix),
        groups=len(set(clusters)),
        plan=d.PLAN,
        checks=cards,
        program=sha256_file(__file__),
        absolute={
            arm: {k: full(v) for k, v in vals.items()} for arm, vals in new.items()
        },
        criteria=observed,
        contrasts=contrasts,
        high_minus_low=shift,
        matched_differences=matched,
    )
    d.store(d.DIR / f"{task}_{reader}.json", out)
    print(task, reader, observed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["apps", "bird", "spider"])
    parser.add_argument("reader", choices=d.READERS)
    args = parser.parse_args()
    analyze(args.task, args.reader)
