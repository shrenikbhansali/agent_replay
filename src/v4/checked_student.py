"""Independent cross-family learner. The only teacher input is the verified text assignment."""

from argparse import ArgumentParser
from time import monotonic
from tiebench import load_json, hx, sha256_file
from . import (
    checked_bank as bank,
    checked_sources as src,
    checked_data as d,
    mode_engine,
    math_generate,
)
from .explain_label import collect, deliver


def station(m, arm, seed):
    assert m in src.MODELS and seed in src.SEEDS and arm in src.ARMS
    child = bank.other(m)
    archive, proof = bank.paths(m, seed)
    record = load_json(proof)
    assert record["eligible"] and record["pin"] == bank.pin()
    assert (record["teacher"], record["student"], record["seed"]) == (m, child, seed)
    assert record["file"] == sha256_file(archive)
    cfg = dict(
        teacher=m,
        reader=child,
        arm=arm,
        seed=seed,
        bank=sha256_file(proof),
        contract=record["schedules"][arm],
        source=sha256_file(__file__),
        protocol=src.verify(),
        evaluation=load_json(d.STAMP)["views"][child]["eval_hash"],
        batch=96,
        budget=20000,
        limit=2048,
        cap=96,
        probe=False,
    )
    return src.HOME / "fits" / f"{m}_{arm}_{seed}", cfg


def run(m, arm, seed):
    import torch

    torch.backends.cuda.enable_cudnn_sdp(False)
    start = monotonic()
    root, cfg = station(m, arm, seed)
    if (root / "complete.json").exists():
        collect(root, cfg)
        return
    child = cfg["reader"]
    _, _, ev, _ = d.read(child)
    assert hx(ev) == cfg["evaluation"]
    model, tok = math_generate.load_model(child)
    model, proof = mode_engine.fit(model, tok, cfg, bank)
    assert proof["contract"] == cfg["contract"]
    deliver(start, root, cfg, model, tok, ev, proof)


def args(grade=False):
    cli = ArgumentParser()
    cli.add_argument("m", choices=src.MODELS, help="teacher family")
    cli.add_argument("arm", choices=src.ARMS)
    cli.add_argument("seed", type=int, choices=src.SEEDS)
    if grade:
        cli.add_argument("--verify", action="store_true")
    return vars(cli.parse_args())


if __name__ == "__main__":
    run(**args())
