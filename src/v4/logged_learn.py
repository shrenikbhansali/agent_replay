"""Linked and re-randomized teaching displays. Same verified trace in every pair."""

from argparse import ArgumentParser
from time import monotonic
from tiebench import hx, load_json, sha256_file
from . import (
    logged_bank as b,
    logged_data as d,
    practice_data as practice,
    mode_engine,
    math_generate,
    explain_label as io,
)


def station(m, a, s, reader, arm):
    key = f"{m}_{a}_{s}_{reader}_{arm}"
    assert reader in b.students(m) and arm in d.SIDES
    path = b.paths(m, a, s)[1]
    receipt = load_json(path)
    assert receipt["eligible"] and receipt["pin"] == b.pin()
    assert (receipt["teacher"], receipt["policy"], receipt["seed"]) == (m, a, s)
    target = practice.paths(b.ct.other(reader), 186001)[1]
    test = load_json(target)
    assert test["pin"] == practice.pin() and test["reader"] == reader
    cfg = dict(
        teacher=m,
        policy=a,
        seed=s,
        reader=reader,
        arm=arm,
        protocol=d.PLAN,
        source=sha256_file(__file__),
        training_code=sha256_file(mode_engine.__file__),
        generation=sha256_file(io.__file__),
        scenarios=test["evaluation"],
        archive=sha256_file(target),
        bank=sha256_file(path),
        contract=receipt["consumers"][reader]["schedules"][arm],
        cap=96,
        batch=96,
        budget=20000,
        limit=2048,
        probe=False,
    )
    return d.HOME / "fits" / key, cfg


def evaluation(cfg):
    reader = cfg["reader"]
    _, _, ev, marks = d.d.read(reader)
    inputs, truth = practice.evaluation(reader, ev, marks)
    assert hx(inputs) == cfg["scenarios"]
    return inputs, truth


def run(m, a, s, reader, arm):
    import torch

    torch.backends.cuda.enable_cudnn_sdp(False)
    start = monotonic()
    folder, cfg = station(m, a, s, reader, arm)
    if (folder / "complete.json").exists():
        io.collect(folder, cfg)
        return
    ev, _ = evaluation(cfg)
    model, tok = math_generate.load_model(reader)
    model, proof = mode_engine.fit(model, tok, cfg, b)
    assert cfg["contract"] == proof["contract"]
    io.deliver(start, folder, cfg, model, tok, ev, proof)


def options(check=False):
    parser = ArgumentParser()
    parser.add_argument("m", choices=d.MODELS)
    parser.add_argument("a", choices=(*d.TRAINERS, "stock"))
    parser.add_argument("s", type=int, choices=d.SEEDS)
    parser.add_argument("reader", choices=d.WRITERS)
    parser.add_argument("arm", choices=d.SIDES)
    if check:
        parser.add_argument("--verify", action="store_true")
    return vars(parser.parse_args())


if __name__ == "__main__":
    run(**options())
