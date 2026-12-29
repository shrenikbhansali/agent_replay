"""Check the draft and final answer of the same freely generated reply."""

from argparse import ArgumentParser
from time import monotonic
import sys
from tiebench import load_json, sha256_file, hx
from . import draft_data as design, explain_label as t, mode_engine, math_generate
from .draft_data import training, WEIGHTED

__all__ = ["station", "run", "training", "WEIGHTED"]


def station(m, arm, seed):
    assert m in design.p.READERS and arm in design.ARMS and seed in design.SEEDS
    meta = load_json(design.BANK)
    assert meta["protocol"] == design.provenance()
    pack = meta["packed"][m]
    assert sha256_file(design.table(m)) == pack["file"]
    cfg = dict(
        **t.meta("draft", m),
        active_plan=design.PLAN,
        arm=arm,
        seed=seed,
        registry=sha256_file(design.BANK),
        runner=sha256_file(__file__),
        contract=pack["schedules"][str(seed)][arm],
        batch=64,
        budget=17000,
        limit=2304,
        cap=512,
        probe=False,
        items=pack["ev"],
    )
    return design.LOCAL / "fits" / f"{m}_{arm}_{seed}", cfg


def inputs(cfg):
    tr, ev = design.cache.decode(design.table(cfg["model"]))
    assert (
        hx(ev) == cfg["items"]
        and hx(tr) == load_json(design.BANK)["packed"][cfg["model"]]["tr"]
    )
    return ev


def run(m, arm, seed):
    import torch

    torch.backends.cuda.enable_cudnn_sdp(False)
    start = monotonic()
    folder, cfg = station(m, arm, seed)
    if (folder / "complete.json").is_file():
        t.collect(folder, cfg)
        return
    data = inputs(cfg)
    model, tok = math_generate.load_model(m)
    model, stats = mode_engine.fit(model, tok, cfg, sys.modules[__name__])
    t.deliver(start, folder, cfg, model, tok, data, stats)


def options(verify=False):
    a = ArgumentParser()
    a.add_argument("m", choices=design.p.READERS)
    a.add_argument("arm", choices=design.ARMS)
    a.add_argument("seed", type=int, choices=design.SEEDS)
    if verify:
        a.add_argument("--check", action="store_true")
    return vars(a.parse_args())


if __name__ == "__main__":
    run(**options())
