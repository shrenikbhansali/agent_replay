"""Test three jointly different assignments with identical pairwise order tables."""

from itertools import product
from argparse import ArgumentParser
import os
import gzip
import json
from time import monotonic
import numpy as np
from tiebench import hx, load_json, save_json, sha256_file, git_head_sha
from . import (
    chooser as c,
    forecast_plan as letters,
    chooser_plan as p,
    trace_check,
    trace_optimizer,
    math_generate,
    crossover,
    name_run,
)
from .order_inputs import digest
from . import REPORT, RUN, ROOT


PLAN = "e8eedb0371bf8eaa72198a74e8f226b44d0d1a70562b4a3ec96969149b3726e8"
DIR = REPORT / "joint_order"
RAW = RUN / "joint_order"
SEEDS = (198001, 198002, 198003)
VIEWS = ("Afirst", "Bfirst", "Random")
N = 1136


def receipt(m, r):
    return DIR / "plans" / (m + "_" + r + ".json")


def source(m, r):
    assert sha256_file(ROOT / "prereg/v4_joint_order.md") == PLAN
    ref = load_json(letters.receipt(m, r))
    assert ref["source"] == letters.source(m, r)
    return dict(
        study=PLAN,
        source=ref["source"],
        before=sha256_file(letters.receipt(m, r)),
        program=sha256_file(__file__),
    )


def assign(choices, s):
    keep = sorted(choices["AB"], key=lambda i: hx(["joint-keep", i]))[:N]
    ordered = sorted(keep, key=lambda i: hx(["joint-order", s, i]))
    cells = list(product([0, 1], repeat=3))
    assert len(ordered) == N and N % 8 == 0
    return {i: cells[z % 8] for z, i in enumerate(ordered)}


def prepare(tr, choices, s, view):
    assert s in SEEDS and view in VIEWS
    active = assign(choices, s)
    rows = []
    ids = []
    teachers = []
    for i, x, y, _ in sorted(tr, key=lambda r: p.key(r[0], s, "order")):
        if i in active:
            j, label, u = active[i]
            teacher = choices[letters.ARMS[label]][i][j]
            side = {"Afirst": j ^ label, "Bfirst": 1 ^ j ^ label, "Random": u}[view]
        elif i in choices["AB"]:
            side, teacher = 0, choices["AB"][i][0]
        else:
            side = p.bit(i, s, "shown")
            teacher = p.solution(y, None)[0]
        assert x[side] and y[teacher] and len(x[side]) + len(y[teacher]) <= 2048
        rows.append((x[side], y[teacher], None))
        teachers.append([i, teacher])
        ids.append([i, side])
    n = len(rows)
    assert n == 5088
    mass = [sum(len(t) for _, t, _ in rows[u : u + 16]) for u in range(0, n, 16)]
    return rows, dict(
        steps=318,
        batch=16,
        n=n,
        ids=hx(ids),
        assignment=hx(teachers),
        target_digest=hx([y for x, y, e in rows]),
        tokens=sum(mass),
        denom=hx(mass),
        input_digest=hx([x for x, y, e in rows]),
        contract=hx(rows),
    )


def audit(tr, choices, s, plans):
    # Rebuild the schedule independently with solver identities. Recover the
    # actual displays and selected letters from complete loss inputs.
    ties = [i for i, _, y, _ in tr if all(y) and y[0] != y[1]]
    assert set(ties) == set(choices["AB"]) == set(choices["BA"]) and len(ties) == 1139
    ties.sort(key=lambda i: hx(["joint-keep", i]))
    order = sorted(ties[:-3], key=lambda i: hx(["joint-order", s, i]))
    placement = {i: u for u, i in enumerate(order)}
    counts = {v: np.zeros((2, 2, 2, 2), dtype=int) for v in VIEWS}
    ordered = sorted(tr, key=lambda row: hx(["adjudication", s, "order", row[0]]))
    for n, (i, x, y, _) in enumerate(ordered):
        if i in placement:
            assert x[0] != x[1] and y[0] != y[1]
            u = placement[i]
            j, label = (u // 4) % 2, (u // 2) % 2
            tag = "BA" if label else "AB"
            original = [j, 1 - j]
            if label:
                original.reverse()
            correct = choices[tag][i][j]
            selected = original.index(correct)
            displays = [*original, u % 2]
        elif i in choices["AB"]:
            correct = choices["AB"][i][0]
            displays = [0] * 3
        else:
            correct = 0 if y[0] else 1
            displays = [int(hx(["adjudication", s, "shown", i])[-1], 16) % 2] * 3
        for v, d in zip(VIEWS, displays, strict=True):
            text, target, edit = plans[v][n]
            assert text == x[d] and target == y[correct] and edit is None
            if i in placement:
                real = int(text == x[1])
                win = int(target == y[1])
                assert original.index(win) == selected
                counts[v][j, label, real, selected] += 1
    tables = {}
    for v, a in counts.items():
        b = a.sum(axis=3)
        assert a.sum() == N and all((b.sum(axis=k) == 284).all() for k in range(3))
        assert np.array_equal(a.sum(axis=2), counts[VIEWS[0]].sum(axis=2))
        sign = [1, -1, 0][VIEWS.index(v)]
        pos = 0
        for j, label, d, h in product(range(2), repeat=4):
            assert b[j, label, d] == 142 * (1 + sign * (-1) ** (j + label + d))
            pos += int(a[j, label, d, h]) * (-1) ** (j + label + d + h)
        letter = int(a[:, :, :, 0].sum() - a[:, :, :, 1].sum())
        if sign:
            assert pos == sign * letter
        tables[v] = dict(
            cube=a.tolist(), letter=letter / N, position=pos / N, association=sign
        )
    return tables


def schedules(m, r, verify=False):
    ref = load_json(letters.receipt(m, r))
    tr, ev, tests, choices, sign = letters.data(m, r)
    assert ref["assignment"] == sign and hx(ev) == ref["test"] == tests["test"]
    plans = {}
    for s in SEEDS:
        shown, proof = {}, {}
        for v in VIEWS:
            shown[v], proof[v] = prepare(tr, choices, s, v)
        for k in (
            "target_digest",
            "tokens",
            "assignment",
            "denom",
            "n",
            "steps",
            "batch",
        ):
            assert len({item[k] for item in proof.values()}) == 1
        assert len({item["input_digest"] for item in proof.values()}) == 3
        plans[str(s)] = dict(training=proof, tables=audit(tr, choices, s, shown))
    doc = dict(source=source(m, r), plans=plans, test=ref["test"])
    path = receipt(m, r)
    if not path.exists() and not verify:
        save_json(path, doc)
    assert load_json(path) == doc
    print("audited", m, r)


def station(m, r, view, s):
    assert view in VIEWS and s in SEEDS
    file = receipt(m, r)
    doc = load_json(file)
    assert doc["source"] == source(m, r)
    training = doc["plans"][str(s)]["training"][view]
    key = f"{m}_{r}_{view}_{s}"
    cfg = dict(
        judge=m,
        reader=r,
        seed=s,
        study=PLAN,
        view=view,
        plan=sha256_file(file),
        training=training,
        code={
            x.__name__: sha256_file(x.__file__)
            for x in (
                c,
                letters,
                p,
                p.ck,
                p.d,
                trace_optimizer,
                name_run,
                math_generate,
                crossover,
            )
        },
        script=sha256_file(__file__),
        cap=96,
        limit=2048,
        batch=96,
        budget=20000,
        probe=False,
    )
    return RAW / "fits" / key, DIR / "checks" / (key + ".json"), cfg


def plan(cfg):
    m, r, s = cfg["judge"], cfg["reader"], cfg["seed"]
    tr, ev, ref, choices, signature = letters.data(m, r)
    assert signature == load_json(letters.receipt(m, r))["assignment"]
    rows, payload = prepare(tr, choices, s, cfg["view"])
    assert payload == cfg["training"] and hx(ev) == ref["test"]
    return rows, ev


def run(m, r, view, s):
    import torch

    torch.backends.cuda.enable_cudnn_sdp(False)
    folder, _, cfg = station(m, r, view, s)
    end = folder / "complete.json"
    if end.exists():
        assert load_json(end)["config"] == cfg
        return
    stamp = os.environ["SLURM_JOB_ID"]
    start = monotonic()
    rows, ev = plan(cfg)
    model, tok = math_generate.load_model(r)
    model, stat = trace_optimizer.fit(
        model, tok, rows, cfg["training"], s, name_run.weights
    )
    assert stat["contract"] == cfg["training"]
    call = monotonic()
    tok.padding_side = "left"
    data = crossover.infer(model, tok, [i for i, q in ev], [q for i, q in ev], cfg)
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / (stamp + ".json.gz")
    with gzip.open(target, "xt", compresslevel=3) as stream:
        json.dump(data, stream, allow_nan=False, separators=(",", ":"))
    out = dict(
        config=cfg,
        job=stamp,
        git=git_head_sha(),
        train=stat,
        generations=sha256_file(target),
        count=len(data),
        elapsed=monotonic() - start,
        generation=monotonic() - call,
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(),
        peak=int(torch.cuda.max_memory_allocated()),
    )
    save_json(end, out)
    print(folder.name, len(data), out["elapsed"])


def check(m, r, view, s, verify=False):
    folder, result, cfg = station(m, r, view, s)
    end = folder / "complete.json"
    doc = load_json(end)
    job = os.environ["SLURM_JOB_ID"]
    assert doc["config"] == cfg and doc["job"] != job
    _, ev = plan(cfg)
    stat = doc["train"]
    assert stat["initial"] != stat["final"] and stat["contract"] == cfg["training"]
    assert len(stat["losses"]) == cfg["training"]["steps"]
    assert all(x >= 0 and np.isfinite(x) for x in stat["losses"])
    path = folder / (doc["job"] + ".json.gz")
    assert sha256_file(path) == doc["generations"]
    with gzip.open(path, "rt") as stream:
        answers = json.load(stream)
    bucket = {}
    for (idx, expected), row in zip(ev, answers, strict=True):
        assert idx == row["id"] and idx not in bucket
        assert len(expected) == row["n_in"] and 0 < row["n_out"] <= 96
        assert row["ended"] or row["n_out"] == 96
        bucket[idx] = row
    assert len(bucket) == doc["count"] == 16058
    data, summary = trace_check.analysis(bucket, r, s)
    raw = folder / "scores.npz"
    serial = {key: x.astype(np.uint8) for key, x in data.items()}
    assert all(
        np.array_equal(x, serial[key]) and np.isin(x, [0, 1]).all()
        for key, x in data.items()
    )
    if not raw.exists() and not verify:
        np.savez_compressed(raw, **serial)
    with np.load(raw, allow_pickle=False) as saved:
        assert digest(saved) == digest(serial)
    record = dict(
        key=folder.name,
        job=doc["job"],
        record=sha256_file(end),
        plan=cfg["plan"],
        repo=PLAN,
        score=sha256_file(raw),
        arrays=digest(serial),
        initial=stat["initial"],
        final=stat["final"],
        summary=summary,
        grading=[sha256_file(x.__file__) for x in (trace_check, trace_check.grader)],
    )
    if not result.exists() and not verify:
        save_json(result, dict(**record, checked=job))
    saved = load_json(result)
    assert saved.pop("checked") != doc["job"] and saved == record
    print("checked", folder.name, len(bucket), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser()
    sub = parser.add_subparsers(dest="verb", required=True)
    for cmd in ("plan", "audit", "run", "grade", "verify"):
        q = sub.add_parser(cmd)
        q.add_argument("m", choices=letters.fc.ALL)
        q.add_argument("r", choices=p.WRITERS)
        if cmd not in ("plan", "audit"):
            q.add_argument("view", choices=VIEWS)
            q.add_argument("s", type=int, choices=SEEDS)
    a = vars(parser.parse_args())
    mode = a.pop("verb")
    if mode in ("plan", "audit"):
        schedules(**a, verify=mode == "audit")
    elif mode == "run":
        run(**a)
    else:
        check(**a, verify=mode == "verify")
