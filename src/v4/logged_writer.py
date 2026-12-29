"""Uncoupled issuance. One numerical reply per training problem and writer."""

from argparse import ArgumentParser
from time import monotonic
from tiebench import hx, sha256_file, load_json
from . import (
    logged_data as d,
    path_run,
    mode_engine,
    explain_label as io,
    math_generate,
)


def station(m, a, s):
    assert m in d.MODELS and s in d.SEEDS
    registry = load_json(d.STAMP)
    assert registry["pin"] == d.sign()
    if m in d.WRITERS:
        assert a in d.TRAINERS
        _, base = path_run.station(m, a, s - 17000)
    else:
        assert a == "stock" and m in d.STOCK
        base = dict(
            reader=m,
            arm=a,
            seed=s,
            cap=96,
            probe=False,
            batch={"ms24": 34, "phi14": 52}[m],
            budget={"ms24": 6800, "phi14": 11000}[m],
            limit=2048,
        )
    cfg = dict(
        **base,
        run_seed=s,
        plan=d.PLAN,
        registry=sha256_file(d.STAMP),
        writer=sha256_file(__file__),
        generation=sha256_file(io.__file__),
        decoding=sha256_file(d.src.crossover.__file__),
        engine=sha256_file(mode_engine.__file__),
    )
    return d.HOME / "teachers" / f"{m}_{a}_{s}", cfg


def run(m, a, s):
    import torch

    torch.backends.cuda.enable_cudnn_sdp(False)
    t = monotonic()
    folder, cfg = station(m, a, s)
    if (folder / "complete.json").exists():
        read(m, a, s)
        return
    _, _, ev, _ = d.read(m, s)
    model, tok = math_generate.load_model(m)
    if m in d.WRITERS:
        model, proof = mode_engine.fit(model, tok, cfg, path_run)
        assert (
            proof["contract"]
            == load_json(d.d.cache.paths(m, "train")[1])["summary"]["seeds"][
                str(cfg["seed"])
            ]
        )
    else:
        proof = dict(stock=True)
    sampling = dict(**cfg, ids=hx(ev))
    io.deliver(t, folder, sampling, model, tok, ev, proof)


def read(m, a, s):
    folder, cfg = station(m, a, s)
    rows, _, ev, coins = d.read(m, s)
    rec, data = io.collect(folder, dict(**cfg, ids=hx(ev)))
    assert rec["n"] == len(data) == len(ev)
    assert all(
        k == x["id"] and len(v) == x["n_in"] for (k, v), x in zip(ev, data, strict=True)
    )
    if m in d.WRITERS:
        assert (
            rec["training"]["contract"]
            == load_json(d.d.cache.paths(m, "train")[1])["summary"]["seeds"][
                str(cfg["seed"])
            ]
        )
        assert rec["training"]["initial"] != rec["training"]["final"]
    else:
        assert rec["training"] == dict(stock=True)
    return rows, coins, data, sha256_file(folder / "complete.json")


def args(check=False):
    parser = ArgumentParser()
    parser.add_argument("m", choices=d.MODELS)
    parser.add_argument("a", choices=(*d.TRAINERS, "stock"))
    parser.add_argument("s", type=int, choices=d.SEEDS)
    if check:
        parser.add_argument("--verify", action="store_true")
    return vars(parser.parse_args())


if __name__ == "__main__":
    run(**args())
