"""One supervised successor. No state crosses the verified corpus boundary."""

from argparse import ArgumentParser
from time import monotonic
from tiebench import load_json, sha256_file
from . import inherit_inputs as d, inherit_bank as b, mode_engine, math_generate


def station(m, arm, seed):
    assert arm in d.ARMS and m in d.READERS and seed in d.SEEDS
    f, ref = b.paths(m, seed)
    data = load_json(ref)
    assert data["advance"] and data["pin"] == b.components(m, seed)
    assert data["archive"] == sha256_file(f)
    cfg = dict(
        **d.teacher.meta("student", m),
        seed=seed,
        arm=arm,
        predecessor=sha256_file(ref),
        intervention=d.LOCK,
        runner=sha256_file(__file__),
        contract=data["schedules"][arm],
        evaluation=load_json(d.paths(m)[1])["evaluation"],
        batch=64,
        budget=17000,
        limit=2304,
        cap=512,
        probe=False,
    )
    return d.LOCAL / "fits" / f"{m}_{arm}_{seed}", cfg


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
    model, proof = mode_engine.fit(model, tok, cfg, b)
    assert proof["contract"] == cfg["contract"]
    d.teacher.deliver(start, root, cfg, model, tok, ev, proof)


def args(grading=False):
    a = ArgumentParser()
    a.add_argument("m", choices=d.READERS)
    a.add_argument("arm", choices=d.ARMS)
    a.add_argument("seed", type=int, choices=d.SEEDS)
    if grading:
        a.add_argument("--check", action="store_true")
    return vars(a.parse_args())


if __name__ == "__main__":
    run(**args())
