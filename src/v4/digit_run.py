"""Train JF and JL on the identical rows and optimizer schedule, redirecting one label."""

from time import monotonic
from argparse import ArgumentParser
from tiebench import load_json, sha256_file
from . import (
    inherit_inputs as d,
    inherit_digit as b,
    inherit_student as original,
    math_generate,
    name_run,
)


def station(m, arm, seed):
    assert arm in b.ARMS and seed in d.SEEDS and m in d.READERS
    p = b.plan_path(m, seed)
    study = load_json(p)
    assert study["signature"] == b.pin(m, seed)
    c = study["contracts"][arm]
    _, base = original.station(m, arm[-1], seed)
    assert base["contract"] == c["parent"]
    cfg = dict(base)
    cfg.update(
        arm=arm,
        condition="student_digit",
        intervention=b.PLAN,
        contract=c,
        registry=sha256_file(p),
        base_runner=base["runner"],
        runner=sha256_file(__file__),
    )
    return b.HOME / "fits" / f"{m}_{arm}_{seed}", cfg


def run(m, arm, seed):
    import torch

    torch.backends.cuda.enable_cudnn_sdp(False)
    start = monotonic()
    root, cfg = station(m, arm, seed)
    if (root / "complete.json").exists():
        d.teacher.collect(root, cfg)
        return
    _, ev, _ = d.read(m)
    model, tok = math_generate.load_model(m)
    rows, c = b.training(cfg, tok)
    model, proof = b.trace_optimizer.fit(model, tok, rows, c, seed, name_run.weights)
    assert proof["contract"] == cfg["contract"]
    d.teacher.deliver(start, root, cfg, model, tok, ev, proof)


def args(grading=False):
    a = ArgumentParser()
    a.add_argument("m", choices=d.READERS)
    a.add_argument("arm", choices=b.ARMS)
    a.add_argument("seed", type=int, choices=d.SEEDS)
    if grading:
        a.add_argument("--check", action="store_true")
    return vars(a.parse_args())


if __name__ == "__main__":
    run(**args())
