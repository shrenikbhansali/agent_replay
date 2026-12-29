"""Rebuild the two follow-up designs and independently grade completion files."""

from argparse import ArgumentParser
from pathlib import Path
from hashlib import sha256
from tempfile import TemporaryDirectory
import os
import sys
import numpy as np
import verify_relay as base
import student_pack
from tiebench import hx, model_path, sha256_file, save_json, load_json
from v4 import RUN, practice_data as p, logged_data as d, logged_bank as b
from v4 import (
    logged_learn as learn,
    practice_fit as fit,
    logged_scores as lg,
    practice_scores as pg,
)


def exercise(kit, m, num, record):
    child = b.ct.other(m)
    s = p.src.SEEDS[num - 1]
    queries, keys = kit.evaluate(child)
    blocks, original, gold, parent = p.read(m, s)
    assert original == queries and gold == keys
    rows = kit.relay.task()
    for a in kit.relay.PRE:
        root, cfg = b.ct.teacher.station(m, a, s)
        rec, lines = kit.relay_check(root, cfg)
        seed, stream, y = kit.relay.teacher_inputs(m, a, num, rows)
        assert rec["training"]["contract"] == stream[1]
        kit.rep.save_new(
            kit.relay.teacher_file(m, a, num),
            dict(
                seed=seed,
                training=rec["training"],
                questions=hx(rows),
                prompts=hx(y),
                replies=lines,
            ),
        )
    variants = kit.matched(m, num)
    for a, (z, r) in variants.items():
        assert r == parent["schedules"][a]
        folder, cfg = fit.station(m, a, s)
        assert (z, r) == p.training(cfg, None)
        record["streams"] += 1
        if (pg.OUT / (folder.name + ".json")).exists():
            original, ref, doc = pg.load(m, a, s)
            _, raw = kit.relay_check(folder, cfg)
            concordant(original, kit.grade(queries, keys, raw, True))
            record["graded"][folder.name] = doc


def concordant(x, y):
    assert x.keys() == y.keys()
    assert all(np.array_equal(x[k], y[k]) for k in x)


def single(kit, m, num, record):
    rows, views = kit.unfiltered()
    s = d.SEEDS[num - 1]
    for key in d.MODELS:
        truth, order, ask, coins = d.read(key, s)
        assert rows == truth and views[key] == order
        assert (ask, coins) == kit.alone_inputs(rows, views, key, s)
    if m == "setup":
        return
    for reader in b.students(m):
        queries, keys = kit.evaluate(reader)
        for a in ("stock",) if m in d.STOCK else d.TRAINERS:
            _, coins, items, _ = b.writer.read(m, a, s)
            pth = b.paths(m, a, s)[1]
            cert = load_json(pth)
            accept, flags, counts = kit.f.filter_logs(rows, coins, items)
            assert counts == cert["counts"] and len(accept) == cert["retained"]
            assert kit.f.tally(flags, flags) == cert["all"]
            if not cert["eligible"]:
                continue
            variants = kit.single_data(m, a, s, reader, rows, views, items)
            for arm, (z, r) in variants.items():
                folder, cfg = learn.station(m, a, s, reader, arm)
                assert (z, r) == b.training(cfg, None)
                record["streams"] += 1
                if (lg.CHECKS / (folder.name + ".json")).exists():
                    raw_scores, ref, doc = lg.load(m, a, s, reader, arm)
                    _, raw = kit.relay_check(folder, cfg)
                    concordant(raw_scores, kit.grade(queries, keys, raw, False))
                    record["graded"][folder.name] = doc


def sources():
    return {**base.relay_pack.bundle()[0], **student_pack.extra()}


def test(kind, m, num):
    parent = RUN / "calculation_release"
    sources_ = sources()
    signature = sha256(b"".join(sources_[k] for k in sorted(sources_))).hexdigest()
    record = dict(
        stage=kind,
        teacher=m,
        fit=num,
        sources=signature,
        inspect=sha256_file(__file__),
        streams=0,
        graded={},
    )
    origin = Path.cwd()
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        base.mount(folder)
        for z in d.STOCK:
            (folder / "models" / z).symlink_to(model_path(z))
        for k, v in sources_.items():
            (folder / k).write_bytes(v)
        sys.path.insert(0, str(folder))
        try:
            os.chdir(folder)
            import students

            assert Path(students.__file__).parent == folder
            students.relay_check = fit.io.collect
            if kind == "practice":
                exercise(students, m, num, record)
            else:
                single(students, m, num, record)
        finally:
            os.chdir(origin)
    count = len(record["graded"])
    out = parent / f"children_{kind}_{m}_{num}_{signature}_{count}.json"
    if not out.exists():
        save_json(out, record)
    assert load_json(out) == record
    print(m, kind, num, record["streams"], count, signature)


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("kind", choices=("practice", "logged"))
    cli.add_argument("m", choices=(*d.MODELS, "setup"))
    cli.add_argument("num", type=int, choices=(1, 2, 3))
    test(**vars(cli.parse_args()))
