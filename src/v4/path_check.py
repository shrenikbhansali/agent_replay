"""Read back every generated value, grade without string overlap and verify the fixed terminations."""

from collections import defaultdict
from fractions import Fraction
import gzip
import json
import math
import os
import re
import numpy as np
from tiebench import hx, load_json, save_json, sha256_file
from . import path_values as p, path_pack as pack, path_run as job
from . import equation_grade as g, equation_bank
from .order_inputs import digest

NUM = re.compile(r"[+-]?(?:[0-9]+/[0-9]+|[0-9]+(?:\.[0-9]+)?|\.[0-9]+)")


def numeric(s):
    s = s.strip()
    if len(s) > 400 or not NUM.fullmatch(s):
        return None
    try:
        return Fraction(s)
    except (ValueError, ZeroDivisionError):
        return None


def parse(row):
    a = [numeric(t) for t in row["raw"].splitlines()]
    last = a[-1] if a else None
    if not row["ended"] or None in a:
        return (), last
    return tuple(a), last


def canonical(path):
    return tuple(map(Fraction, path.splitlines()))


def pct(x):
    return float(np.mean(x) * 100)


def conditions(q, gold, x, y, s, t):
    is_valid = g.legal(x) and g.legal(y)
    ok, other = g.success(x, gold), g.success(y, gold)
    has_sole = is_valid and ok != other
    hidden = has_sole and not any(g.mentions(x, y, q, gold))
    out = dict(s0=ok, s1=other, both=is_valid, conflict=has_sole, hidden=hidden)
    if not hidden:
        return out
    assert not any(z in g.literal_values(q) for z in (x.final, y.final))
    assert not any(abs(z.final) in u.literals for z in [x, y] for u in [x, y])
    one, two = len(x.steps) == 1, len(y.steps) == 1
    out.update(
        both_one=one and two,
        mixed=one != two,
        both_multi=not one and not two,
        simple=all(a >= 0 and a.denominator == 1 for a in p.trace(x) + p.trace(y)),
        no_substring=all(
            p.number(z.final) not in (q + "\n" + s + "\n" + t) for z in [x, y]
        ),
        no_reuse=all(z.final not in w.steps[:-1] for w in [x, y] for z in [x, y]),
    )
    return out


def verify_mass(correct, bad, paths, logs):
    assert len(set(paths)) == len(paths) == len(logs)
    values = [0.0 if z is None else math.exp(z) for z in logs]
    assert abs(sum(values)) <= 1 + 1e-7 and all(0 <= v <= 1 for v in values)
    totals = defaultdict(float)
    entire = defaultdict(float)
    for z, x in zip(paths, values, strict=True):
        seq = canonical(z)
        assert seq[-1] in [correct.final, bad.final]
        totals[seq[-1]] += x
        entire[seq] += x
    positive = min(totals[correct.final], 1.0)
    adverse = min(totals[bad.final], 1.0)
    return dict(
        low=positive,
        high=1 - adverse,
        covered=sum(values),
        exactgood=entire[tuple(p.trace(correct))],
        exactbad=entire[tuple(p.trace(bad))],
    )


def one(m, case, outcomes, logs):
    split, i, q, gold, (s, x), (t, y) = case
    pre = m + ":" + i + ":"
    features = conditions(q, gold, x, y, s, t)
    must = p.conflict(q, gold, x, y)
    assert features["hidden"] == must
    good_index = int(not features["s0"])
    correct, bad = (x, y) if not good_index else (y, x)
    if must:
        assert correct.final == gold and bad.final != gold
    a = outcomes["solo:" + i]
    solo = parse(a)[0]
    features.update(solo=solo == (gold,), cap_solo=not a["ended"])
    for j in (0, 1):
        key = pre + "choose" + str(j)
        response = outcomes[key]
        ans, last = parse(response)
        final = ans[-1] if ans else None
        features.update(
            {
                f"full{j}": final == gold,
                f"relaxed{j}": last == gold,
                f"complete{j}": response["ended"],
                f"format{j}": bool(ans),
            }
        )
        if not must:
            continue
        exec_key = pre + "exec" + str(j)
        command = parse(outcomes[exec_key])[0]
        true_ix = j == good_index
        designated = "valid" if true_ix else "invalid"
        expected = x if not j else y
        features["exec_" + designated] = bool(command and command[-1] == expected.final)
        features["exact_" + designated] = command == tuple(p.trace(expected))
        features["exec_ended_" + designated] = outcomes[exec_key]["ended"]
        assert g.success(expected, gold) == true_ix
        suffix = "_front_" if true_ix else "_back_"
        for mode in ("choose", "only"):
            name = pre + mode + str(j)
            row = outcomes[name]
            trace, loose = parse(row)
            v = trace[-1] if trace and (mode == "choose" or len(trace) == 1) else None
            paths = p.alternatives(x, y, mode == "choose")
            info = verify_mass(correct, bad, paths, logs[name])
            info.update(
                final=v == gold,
                wrong=v == bad.final,
                relaxed=loose == gold,
                complete=row["ended"],
                emitted=len(trace) > 1,
                format=v is not None,
                right_path=trace == tuple(p.trace(correct))
                if mode == "choose"
                else v == gold,
                wrong_path=trace == tuple(p.trace(bad))
                if mode == "choose"
                else v == bad.final,
            )
            if mode == "only":
                info["exactgood"] = info["low"]
                info["exactbad"] = 1 - info["high"]
            for k, w in info.items():
                features[mode + suffix + k] = w
    return features


def compute(rows, logs):
    scores = {}
    meta = {}
    for m in p.PROPOSERS:
        by = defaultdict(list)
        for case in g.roster(m, "test"):
            split, i = case[:2]
            by[split].append((i, one(m, case, rows, logs)))
        fixed = load_json(equation_bank.OUT / "census" / f"{m}_test.json")
        for task, rows_scored in by.items():
            label = m + "_" + task
            reference = fixed["cohorts"][task]
            assert reference["n"] == len(rows_scored)
            n = reference["hidden"]
            columns = defaultdict(list)
            for i, vals in rows_scored:
                for k, v in vals.items():
                    columns[k].append(v)
            assert (
                sum(columns["hidden"]) == n
                and sum(columns["conflict"]) == reference["conflict"]
            )
            assert (
                columns["s0"].count(True) == reference["cell_10"] + reference["cell_11"]
            )
            assert (
                columns["s1"].count(True) == reference["cell_01"] + reference["cell_11"]
            )
            for tag in ("both_one", "mixed", "both_multi"):
                assert sum(columns[tag]) == reference.get("hidden_" + tag, 0)
            assert sum(columns["simple"]) == reference["hidden_integer"]
            keys = [i for i, d in rows_scored if d["hidden"]]
            for k, items in columns.items():
                assert len(items) in (n, len(rows_scored))
                x = np.asarray(items, float)
                assert np.isfinite(x).all() and -1e-7 <= x.min() <= x.max() <= 1 + 1e-7
                scores[label + "__" + k] = x
            meta[label] = dict(
                n=len(rows_scored),
                hidden=n,
                enrollment=hx([i for i, d in rows_scored]),
                cohort=hx(keys),
                rates={k: pct(v) for k, v in columns.items()},
            )
    return scores, meta


def read(reader, arm, seed, check):
    folder, cfg = job.station(reader, arm, seed)
    end = folder / "complete.json"
    run = load_json(end)
    assert run["config"] == cfg and run["job"] != os.environ["SLURM_JOB_ID"]
    if arm == "base":
        assert run["train"] is None
        early = late = None
    else:
        train = run["train"]
        _, proof = job.training(cfg, None)
        assert train["contract"] == proof and len(train["losses"]) == 512
        early, late = train["initial"], train["final"]
        assert early != late
    local = folder / (run["job"] + ".json.gz")
    assert run["file"] == sha256_file(local)
    with gzip.open(local, "rt") as f:
        raw = json.load(f)
    rows = {r["id"]: r for r in raw["rows"]}
    logs = raw["logp"]
    assert len(rows) == len(raw["rows"])
    info, ref = pack.read(reader, "test")
    assert len(rows) == ref["n"]
    n = 0
    for (key, prompt, options), item in zip(info, raw["rows"], strict=True):
        assert item["id"] == key and item["n_in"] == len(prompt)
        assert 1 <= item["n_out"] <= cfg["cap"] and (
            item["ended"] or item["n_out"] == cfg["cap"]
        )
        if options:
            n += 1
            assert len(logs[key]) == len(options)
            for opt, z in zip(options, logs[key], strict=True):
                if not opt:
                    assert z is None
                else:
                    assert math.isfinite(z) and z <= 1e-8
    assert n == len(logs)
    table, panels = compute(rows, logs)
    private = folder / "scores.npz"
    if not check and not private.exists():
        np.savez_compressed(private, **table)
    with np.load(private, allow_pickle=False) as f:
        assert set(f.files) == set(table)
        assert all(np.array_equal(a, f[k]) for k, a in table.items())
    output = p.OUT / "checks" / (folder.name + ".json")
    doc = dict(
        arm=arm,
        reader=reader,
        seed=seed,
        job=run["job"],
        gpu=run["gpu"],
        protocol=p.LOCK,
        early=early,
        late=late,
        measurements=sha256_file(private),
        digest=digest(table),
        source=sha256_file(end),
        outputs=sha256_file(local),
        program=sha256_file(__file__),
        panels=panels,
        decoded=sum(r["n_out"] for r in rows.values()),
        responses_count=len(rows),
    )
    if not output.exists() and not check:
        save_json(output, doc)
    assert load_json(output) == doc
    print(
        "checked",
        folder.name,
        {k: round(x["rates"]["full0"], 2) for k, x in panels.items()},
    )


if __name__ == "__main__":
    read(**job.arguments(True))
