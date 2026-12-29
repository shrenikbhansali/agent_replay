"""Optional offline extension to relay.py. Use fresh output folders for new fits."""

from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import relay
from relay import b, d, engine, p, rep
import student_design as f
import extra_batch

BASE = Path("students")


def matched(teacher, number):
    reader = d.other(teacher)
    seed = d.SEEDS[number - 1]
    rows = relay.task()
    logs = relay.join(teacher, number, rows)
    chosen, _, _ = d.selection(rows, logs)
    blocks = d.encode(teacher, seed, rows, chosen)
    table = {a: d.schedule(blocks, seed, a)[1] for a in d.ARMS}
    added = f.enrich(blocks, reader, d.tokenizer(reader), rows)
    schedules = f.compare(added, {"schedules": table}, seed)
    variants = {k: f.schedule(added, seed, k) for k in f.ARMS}
    assert schedules == {k: v[1] for k, v in variants.items()}
    return variants


def unfiltered():
    rows, counts = f.roster()
    order = {}
    rejected = set()
    for m in (*d.MODELS, *f.STOCK):
        enc, bad = f.encoded(m, rows)
        rejected.update(bad)
        order[m] = enc
    print("All", counts, "length exclusions", len(rejected))
    rows = [z for z in rows if z[0] not in rejected]
    return rows, {m: [q for q in v if q[0] not in rejected] for m, v in order.items()}


def alone_inputs(rows, views, m, s):
    coins = {
        stage: [f.toss(s, i, stage) for i, *_ in rows]
        for stage in ("teacher", "student")
    }
    prompts = [[i, z[a]] for (i, z), a in zip(views[m], coins["teacher"], strict=True)]
    return prompts, coins


def log_path(m, a, s):
    return BASE / f"once-{m}-{a}-{s}.json"


def once_source(m, a, number):
    import torch

    s = f.SEEDS[number - 1]
    dest = log_path(m, a, s)
    if dest.exists():
        raise FileExistsError(dest)
    rows, views = unfiltered()
    prompts, _ = alone_inputs(rows, views, m, s)
    if a == "stock":
        assert m in f.STOCK
        model, tok = rep.model(m)
        cfg = dict(
            batch=34 if m == "ms24" else 52,
            budget=6800 if m == "ms24" else 11000,
            cap=96,
            limit=2048,
            probe=False,
        )
        with torch.inference_mode():
            replies = engine.infer(
                model, tok, [i for i, z in prompts], [z for i, z in prompts], cfg
            )
        train = dict(stock=True)
    else:
        assert m in d.MODELS and a in relay.PRE
        seed, stream, _ = relay.teacher_inputs(m, a, number, [])
        train, replies = relay.fitted(m, seed, stream, prompts)
    rep.save_new(
        dest, dict(queries=engine.hx(prompts), replies=replies, training=train)
    )


def single_data(m, a, s, reader, rows, views, replies):
    prompts, coins = alone_inputs(rows, views, m, s)
    assert [i for i, z in prompts] == [k["id"] for k in replies]
    assert [len(z) for i, z in prompts] == [k["n_in"] for k in replies]
    retained, flags, _ = f.filter_logs(rows, coins, replies)
    ids = sorted(retained, key=lambda i: engine.hx(["logged-trim", s, i]))[
        : 16 * (len(retained) // 16)
    ]
    print("Kept", len(ids), f.tally(flags, ids))
    if len(ids) < 128:
        raise ValueError("Insufficient accepted replies")
    tok = d.tokenizer(reader)
    blocks = []
    for i in ids:
        j, text = retained[i]
        k, pair = views[reader][j]
        assert k == i and text in rows[j][4]
        shown = [pair[coins[role][j]] for role in ("teacher", "student")]
        y = p.v.labels(tok, text)
        assert max(map(len, shown)) + len(y) <= 2048
        blocks.append([i, shown, y])
    variants = {a: f.once_schedule(blocks, s, a) for a in f.SIDES}
    assert all(
        len({v[1][k] for v in variants.values()}) == 1
        for k in variants["Linked"][1]
        if k != "views"
    )
    return variants


def once_student(m, a, s, reader):
    assert (m in f.STOCK and a == "stock") or (
        m in d.MODELS and a in relay.PRE and reader == d.other(m)
    )
    obj = b.load_json(log_path(m, a, s))
    rows, views = unfiltered()
    assert engine.hx(alone_inputs(rows, views, m, s)[0]) == obj["queries"]
    return single_data(m, a, s, reader, rows, views, obj["replies"])


def evaluate(reader):
    inputs, truth = d.tests(reader, d.tokenizer(reader))
    return f.evaluation(reader, inputs, truth)


def grade(inputs, truth, raw, practice):
    assert [(i, len(v)) for i, v in inputs] == [(row["id"], row["n_in"]) for row in raw]
    by = {r["id"]: r for r in raw}
    out = {}
    for task, records in truth.items():
        items = []
        for i, g, left, right, conflict, r, w in records:
            assert conflict and left != right
            good, bad = d.canonical(r), d.canonical(w)
            point = []
            for mode in ("work", "direct"):
                one = mode == "direct" or task not in d.PRIMARY
                pair = []
                for pos in (0, 1):
                    item = by.pop(f"{i}:{mode}:{pos}")
                    if practice:
                        row = f.score(item, good[-1], bad[-1], one)
                    else:
                        row = f.single(
                            item,
                            good[-1:] if one else good,
                            bad[-1:] if one else bad,
                            one,
                        )
                    pair.append(row)
                point.append(pair if left else pair[::-1])
            items.append(point)
        out[task] = np.array(items, dtype=np.uint8)
        if practice:
            out[task + "_single_mask"] = np.array(
                [
                    len(r.splitlines()) == len(w.splitlines()) == 1
                    for *_, r, w in records
                ]
            )
    assert not by
    return out


def student(m, a, number, reader, arm, dry):
    practice = a == "practice"
    s = (d.SEEDS if practice else f.SEEDS)[number - 1]
    dest = BASE / f"{m}-{a}-{s}-{reader}-{arm}.npz"
    if not dry and dest.exists():
        raise FileExistsError(dest)
    if practice:
        assert reader == d.other(m)
        stream = matched(m, number)[arm]
    else:
        stream = once_student(m, a, s, reader)[arm]
    prompts, keys = evaluate(reader)
    print("Schedule", stream[1], "evaluation", engine.hx(prompts))
    if dry:
        return
    if practice and stream[1]["width"] == 32:
        import torch

        model, tok = rep.model(reader)
        fixed = SimpleNamespace(WEIGHTED=True, training=lambda cfg, tokenizer: stream)
        model, proof = extra_batch.expanded(model, tok, dict(seed=s), fixed)
        cfg = dict(batch=96, budget=20000, limit=2048, cap=96, probe=False)
        with torch.inference_mode():
            replies = engine.infer(
                model, tok, [i for i, z in prompts], [z for i, z in prompts], cfg
            )
    else:
        proof, replies = relay.fitted(reader, s, stream, prompts)
    assert proof["contract"] == stream[1]
    scores = grade(prompts, keys, replies, practice)
    dest.parent.mkdir(exist_ok=True)
    with dest.open("xb") as h:
        np.savez_compressed(h, **scores)
    print(dest)


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("teacher", choices=(*d.MODELS, *f.STOCK))
    cli.add_argument("policy", choices=("practice", "stock", *relay.PRE))
    cli.add_argument("fit", type=int, choices=(1, 2, 3))
    cli.add_argument("reader", nargs="?", choices=d.MODELS)
    cli.add_argument("arm", nargs="?", choices=(*f.SIDES, *f.ARMS))
    cli.add_argument("--dry", action="store_true")
    r = cli.parse_args()
    if r.reader is None:
        assert r.arm is None and not r.dry and r.policy != "practice"
        once_source(r.teacher, r.policy, r.fit)
    else:
        student(r.teacher, r.policy, r.fit, r.reader, r.arm, r.dry)
