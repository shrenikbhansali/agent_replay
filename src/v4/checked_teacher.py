"""Realize the original numerical treatment on previously disjoint teaching prompts."""

from argparse import ArgumentParser
from time import monotonic
from tiebench import hx, sha256_file, load_json
from . import (
    checked_sources as src,
    checked_data as pairs,
    explain_label as io,
    math_generate,
    mode_engine,
    path_run,
)

PRE = ("forkF", "forkL")


def station(m, a, s):
    assert m in src.MODELS and s in src.SEEDS and a in PRE
    _, cfg = path_run.station(m, a, s - 12000)
    assert cfg["seed"] in pairs.p.SEEDS and cfg["arm"] == a
    data = load_json(pairs.STAMP)
    assert data["pin"] == pairs.versions()
    meta = dict(
        **cfg,
        experiment=src.verify(),
        source=sha256_file(__file__),
        registry=sha256_file(pairs.STAMP),
        generation=sha256_file(io.__file__),
        views=data["views"][m]["teaching"],
    )
    return src.HOME / "teachers" / f"{m}_{a}_{s}", meta


def run(m, a, s):
    import torch

    torch.backends.cuda.enable_cudnn_sdp(False)
    t = monotonic()
    folder, cfg = station(m, a, s)
    if (folder / "complete.json").exists():
        io.collect(folder, cfg)
        return
    _, teach, _, _ = pairs.read(m)
    assert cfg["views"] == hx(teach)
    model, tok = math_generate.load_model(m)
    model, stats = mode_engine.fit(model, tok, cfg, path_run)
    assert (
        stats["contract"]
        == load_json(pairs.cache.paths(m, "train")[1])["summary"]["seeds"][
            str(cfg["seed"])
        ]
    )
    io.deliver(t, folder, cfg, model, tok, teach, stats)


if __name__ == "__main__":
    cmd = ArgumentParser()
    cmd.add_argument("m", choices=src.MODELS)
    cmd.add_argument("a", choices=PRE)
    cmd.add_argument("s", type=int, choices=src.SEEDS)
    run(**vars(cmd.parse_args()))
