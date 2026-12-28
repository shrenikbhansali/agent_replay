"""Verify the sign and mechanism of one-token order exchanges under free decoding."""

import argparse
from collections import Counter
import numpy as np
from tiebench import load_json, save_json, sha256_file
from . import decode_exchange as dx
from . import decode_data as d
from . import decode_plan as plan
from .cross_metrics import sampler


def project(records, grades, info, fields):
    """Align decoded IDs with grades. Collapse identical rows only when the treatment is gated off."""
    stop = info["stop"]
    ids = [r["id"] for r in records]
    assert len(ids) == len(set(ids)) == info["n"]
    assert set(grades) == set(dx.VIEWS)
    assert all([g["id"] for g in v] == ids for v in grades.values())
    # Extract the dose, prefix equality and exact swap independently from raw token IDs.
    flags = {k: Counter() for k in plan.RULES}
    for r in records:
        y = r["variants"]
        z = y["free"]
        q = r["j"]
        for rule in plan.RULES:
            pos = plan.action(z, q, rule)
            changed = pos is not None
            now = y[rule]
            if changed:
                assert z[0][:pos] == now[0][:pos] and z[1][:pos] == now[1][:pos]
                assert [v[pos] for v in z] == [v[pos] for v in now[::-1]]
            else:
                assert z == now
            exact = changed and now[::-1] == z and all(t[-1] == stop for t in z)
            flags[rule].update(
                dict(
                    changed=changed,
                    exchange=exact,
                    aligned=changed and z[0][:pos] == z[1][:pos],
                    output_diff=z[0] != z[1],
                    both_ended=all(t[-1] == stop for t in now),
                )
            )
    orders = {}
    for field in fields:
        orders[field] = {
            k: np.array(
                [[v[field] for v in grades[k + str(position)]] for position in (0, 1)],
                int,
            )
            for k in dx.RULES
        }
    return orders, flags


def outputs(task, reader, arm, seed, tokenizer, p, ix, fields):
    mode = "python" if task == "apps" else "sql"
    folder, cfg, _, _, _ = dx.cfg_for(mode, reader, arm, seed)
    receipt = dx.results(folder)
    meta = load_json(receipt)
    rec = load_json(folder / "complete.json")
    assert cfg == meta["config"] == rec["config"]
    assert meta["job"] == rec["job"] != meta["verifier"]
    assert sha256_file(folder / "complete.json") == meta["source"]
    assert sha256_file(folder / "grades.json") == meta["grades_sha"]
    assert sha256_file(folder / "strings.json") == meta["text_sha"]
    records, info = dx.read(cfg, folder, rec, task)
    assert info["panel"] == p.hashes
    assert [r["id"] for r in records] == [p.rows[i]["id"] for i in ix]
    grades = load_json(folder / "grades.json")[task]
    metrics, ct = project(records, grades, info, fields)
    masks = []
    for i, r in zip(ix, records, strict=True):
        ref = []
        for k in d.t.PAIR[mode]:
            s = p.proposals[k][i]
            ref.append(
                [tokenizer.eos_token_id]
                if mode == "sql" and not s
                else d.t.names.response(tokenizer, mode, s)
            )
        j = plan.first(*ref)
        assert j == r["j"]
        masks.append(
            j is not None
            and all(len(v) > j and v[:j] == ref[0][:j] for v in r["variants"]["free"])
        )
    for k in plan.RULES:
        check = meta["flags"][task][k]
        assert all(check[x] == v for x, v in ct[k].items())
        assert sum(masks) == check["matched"]
    for f, values in metrics.items():
        values[plan.MATCHED] = np.where(
            np.array(masks)[None, :], values["proposal"], values["free"]
        )
        for rule in dx.RULES:
            for s in (0, 1):
                assert (
                    int(values[rule][s].sum())
                    == meta["counts"][task][rule + str(s)]["counts"][f]
                )
    trained = meta["learned"]
    return (
        metrics,
        (None if not trained else [trained["schedule"], trained["initial"]]),
        sha256_file(receipt),
    )


def counts(z):
    return dict(
        n=int(z.sum()),
        distinct=int(z.any(axis=0).sum()),
        each=z.sum(axis=1).astype(int).tolist(),
    )


def condition(v, left, order):
    """v is paired seeds by two display positions by question."""
    assert v.ndim == 3 and v.shape[1:] == (2, len(left)) and np.isin(v, (0, 1)).all()
    correct_first = np.where(left, v[:, 0], v[:, 1])
    correct_last = np.where(left, v[:, 1], v[:, 0])
    delta = correct_first - correct_last
    orientation = delta * (1 if order == "F" else -1)
    return dict(
        first=correct_first, last=correct_last, gap=delta, accuracy=v.mean(axis=1)
    ), orientation


def compare(x, y):
    """Counts predicted order-responsiveness given signed same-order differences."""
    return (x == 1) & (y == -1), (x == -1) & (y == 1)


def summarize(arrays, left, cluster, controlled=False):
    evaluate = sampler(cluster)
    arms = list(arrays)
    if not controlled:
        assert len(arms) == 2 and arms[0].endswith("F") and arms[1].endswith("L")
    y = {}
    signs = {}
    for a in arms:
        y[a] = {}
        signs[a] = {}
        for r, v in arrays[a].items():
            perf, sign = condition(v, left, a[-1] if not controlled else "F")
            signs[a][r] = sign
            y[a][r] = {k: evaluate(z.astype(float)) for k, z in perf.items()}
    if controlled:
        return dict(by_writer=y)
    gaps = {}
    changes = {}
    triggers = {}
    for r in (*dx.RULES, plan.MATCHED):
        gaps[r] = sum(signs[a][r] for a in arms) / 2
        z, t = [compare(signs[a]["free"], signs[a][r]) for a in arms]
        m, k = z
        n, l = t
        both = m & n
        mirror = k & l
        changes[r] = dict(
            event=counts(both),
            reverse=counts(mirror),
            net=evaluate(both.astype(float) - mirror.astype(float)),
        )
        switches = {}
        for i, a in enumerate(arms):
            early, late = (z, t)[i]
            support = signs[a]["free"] != 0
            switches[a] = dict(
                positive=counts(early),
                negative=counts(late),
                grade_different=counts(support),
                exchanged=counts(early | late),
            )
        triggers[r] = switches
    tests = dict(
        free=gaps["free"],
        reverse=-gaps["proposal"],
        large=-gaps["proposal"] - gaps["free"] / 2,
        before=gaps["before"] - gaps["proposal"],
        after=gaps["after"] - gaps["proposal"],
        restricted=-gaps["matched"],
        output=-gaps["output"],
        rerun=gaps["rerun"] - gaps["proposal"],
        placebo=gaps["placebo"] - gaps["proposal"],
    )
    results = {k: evaluate(v) for k, v in tests.items()}
    hits = {
        k: len(t["per_seed"]) == 3
        and min(t["per_seed"]) > 0
        and t["simultaneous6"][0] > 0
        for k, t in results.items()
    }
    primary = hits["free"] and hits["reverse"]
    return dict(
        by_writer=y,
        individual=triggers,
        paired=changes,
        estimates={r: evaluate(t) for r, t in gaps.items()},
        tests=results,
        passed=hits,
        primary=primary,
        robust=primary and hits["rerun"] and hits["placebo"],
        quantitative=primary and hits["large"],
        specific=primary and hits["before"] and hits["after"],
    )


def report(task, reader, treatment, n):
    from transformers import AutoTokenizer

    mode = "python" if task == "apps" else "sql"
    fields = ("pass", "replay", "strict") if mode == "python" else ("success", "strict")
    p, _, _, ix = d.t.sample_bank(task)
    a, b = d.t.PAIR[mode]
    histories = (
        [treatment]
        if treatment in ("base", "sym")
        else [treatment + "F", treatment + "L"]
    )
    assert n == 1 or treatment != "base"
    seeds = d.SEEDS[:n]
    uses = {}
    paired = {}
    jobs = {}
    tokenizer = AutoTokenizer.from_pretrained(
        d.model_path(reader), local_files_only=True
    )
    for arm in histories:
        jobs[arm] = []
        for s in seeds:
            metrics, key, digest = outputs(
                task, reader, arm, s, tokenizer, p, ix, fields
            )
            assert paired.setdefault(s, key) == key
            uses[f"{arm}_{s}"] = digest
            jobs[arm].append(metrics)
    results = {}
    for field in fields:
        ok = np.array(
            [[p.by_model[model][i][field] for i in ix] for model in (a, b)], int
        )
        keep = (ok[0] == p.ok[a][ix]) & (ok[1] == p.ok[b][ix])
        if field == fields[0]:
            assert keep.all()
        groups = p.cluster[ix][keep]
        assert len(set(groups)) >= 2
        responses = {
            history: {
                r: np.stack([m[field][r][:, keep] for m in runs])
                for r in (*dx.RULES, plan.MATCHED)
            }
            for history, runs in jobs.items()
        }
        results[field] = dict(
            n=len(groups),
            clusters=len(set(groups)),
            **summarize(responses, ok[0][keep], groups, len(histories) == 1),
        )
    return dict(
        task=task,
        reader=reader,
        treatment=treatment,
        seeds=list(seeds),
        primary=fields[0],
        protocol=d.PROTOCOL,
        analysis=sha256_file(__file__),
        inputs=uses,
        results=results,
    )


def main(task, reader, treatment, n, check):
    rec = report(task, reader, treatment, n)
    path = d.OUT / f"{task}_{reader}_{treatment}_{n}s.json"
    if not check:
        save_json(path, rec)
    assert rec == load_json(path)
    print(
        task,
        reader,
        treatment,
        n,
        {
            k: v["point"]
            for k, v in rec["results"][rec["primary"]].get("estimates", {}).items()
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("bird", "spider", "apps"))
    p.add_argument("reader", choices=d.READERS)
    p.add_argument("treatment", choices=("opp", "fork", "base", "sym"))
    p.add_argument("n", choices=(1, 3), type=int)
    p.add_argument("--check", action="store_true")
    main(**vars(p.parse_args()))
