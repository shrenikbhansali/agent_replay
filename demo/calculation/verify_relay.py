"""Rebuild the student contracts and regrade saved replies using the anonymous code."""

# ruff: noqa: E402
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import sys
import numpy as np

import relay_pack
import verify_replication as pre
from tiebench import sha256_file, hx, load_json, model_path
from v4 import (
    RUN,
    checked_sources as src,
    checked_teacher as teacher,
    checked_bank as bank,
    checked_data as data,
    checked_student,
    checked_grade as grade,
)


def mount(folder):
    pre.mount(folder)
    for key, name in [("gsm", "gsmtest.jsonl"), ("tab", "tabmwp-dev.json")]:
        (folder / "data" / name).symlink_to(pre.bank.SOURCES[key][0])
    for m in src.MODELS:
        root = pre.bank.PRIVATE / (m + "_test")
        rec = load_json(root / "complete.json")
        path = root / (rec["job"] + ".json")
        assert sha256_file(path) == rec["file"]
        (folder / "offers" / (m + "_test.json")).symlink_to(path)
    for m in src.NEW:
        root = src.HOME / "solvers" / m
        rec = load_json(root / "complete.json")
        path = root / (rec["job"] + ".json")
        assert sha256_file(path) == rec["file"]
        (folder / "offers" / (m + ".json")).symlink_to(path)
        (folder / "models" / m).symlink_to(model_path(m))


def verify(m, stage):
    import relay

    rows = relay.task()
    truth, teach, _, _ = data.read(m)
    assert truth == rows
    child = bank.other(m)
    _, _, queries, keys = data.read(child)
    tx, y = relay.d.tests(child, relay.d.tokenizer(child))
    assert queries == tx and keys == y
    assert grade.NAMES == relay.d.NAMES
    count = 0
    pairs = 0
    for number, s in enumerate(src.SEEDS, 1):
        if stage != "all" and number > 1:
            break
        prior = load_json(bank.paths(m, s)[1]) if stage != "inventory" else None
        reports = []
        for a in teacher.PRE:
            seed, stream, prompts = relay.teacher_inputs(m, a, number, rows)
            _, contract = teacher.path_run.training(teacher.station(m, a, s)[1], None)
            assert seed == s - 12000 and teach == prompts and stream[1] == contract
            if prior:
                root, cfg = teacher.station(m, a, s)
                rec, lines = teacher.io.collect(root, cfg)
                path = relay.teacher_file(m, a, number)
                relay.rep.save_new(
                    path,
                    dict(
                        seed=seed,
                        training=rec["training"],
                        questions=hx(rows),
                        prompts=hx(prompts),
                        replies=lines,
                    ),
                )
                reports.append(lines)
        if prior is None:
            continue
        logs = relay.join(m, number, rows)
        assert logs == reports
        if not prior["eligible"]:
            _, labels, counts = relay.d.selection(rows, logs)
            assert prior["logged"] == hx(labels) and counts == prior["counts"]
            continue
        schedules, indicators, counts = relay.match(m, number, rows, logs)
        assert prior["counts"] == counts and prior["logged"] == hx(indicators.tolist())
        for arm in src.ARMS:
            assert prior["schedules"][arm] == schedules[arm][1]
            root, cfg = checked_student.station(m, arm, s)
            disk = grade.CHECKS / (root.name + ".json")
            if stage == "teachers" and not disk.exists():
                continue
            rec, answers = checked_student.collect(root, cfg)
            assert rec["training"]["contract"] == schedules[arm][1]
            assert schedules[arm][0] == bank.training(cfg, None)[0]
            z = relay.grade(tx, y, answers)
            with np.load(root / "scores.npz", allow_pickle=False) as raw:
                assert set(z) == set(raw.files)
                assert all(np.array_equal(z[k], raw[k]) for k in z)
            count += 1
        pairs += 1
    return count, pairs


def test(m, stage):
    parent = RUN / "calculation_release"
    parent.mkdir(exist_ok=True)
    sources, signature = relay_pack.bundle()
    origin = Path.cwd()
    with TemporaryDirectory(dir=parent) as tmp:
        folder = Path(tmp)
        for k, u in sources.items():
            (folder / k).write_bytes(u)
        mount(folder)
        sys.path.insert(0, str(folder))
        try:
            os.chdir(folder)
            count, pairs = verify(m, stage)
        finally:
            os.chdir(origin)
    summary = dict(
        teacher=m,
        stage=stage,
        program=signature,
        inspect=sha256_file(__file__),
        roster=sha256_file(data.STAMP),
        fits=pairs,
        graded=count,
    )
    from tiebench import save_json

    dest = parent / f"relay_{m}_{stage}_{signature}_{count}.json"
    if not dest.exists():
        save_json(dest, summary)
    assert load_json(dest) == summary
    print(m, stage, "verified", pairs, count, signature, flush=True)


if __name__ == "__main__":
    opt = ArgumentParser()
    opt.add_argument("teacher", choices=src.MODELS)
    opt.add_argument("stage", choices=["inventory", "teachers", "pilot", "all"])
    a = opt.parse_args()
    test(a.teacher, a.stage)
