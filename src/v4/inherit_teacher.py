"""Replay predecessor training once per seed and collect held-out teaching transcripts."""

from argparse import ArgumentParser
from time import monotonic
from tiebench import sha256_file, hx
from . import inherit_inputs as d
from . import draft_run as parent, mode_engine, math_generate, explain_label as t


def station(m, arm, seed, doc):
    assert m in d.READERS and arm in d.PRE and seed in d.SEEDS
    _, previous = parent.station(m, arm, seed - 3000)
    cfg = dict(
        **previous,
        link=d.LOCK,
        driver=sha256_file(__file__),
        study=sha256_file(d.__file__),
        collection=doc["teach"],
        enrollment=sha256_file(d.paths(m)[1]),
    )
    return d.LOCAL / "teacher" / f"{m}_{arm}_{seed}", cfg


def run(m, arm, seed):
    import torch

    torch.backends.cuda.enable_cudnn_sdp(False)
    start = monotonic()
    teach, _, doc = d.read(m)
    folder, cfg = station(m, arm, seed, doc)
    if (folder / "complete.json").exists():
        t.collect(folder, cfg)
        return
    assert cfg["collection"] == hx(teach)
    model, tok = math_generate.load_model(m)
    model, stats = mode_engine.fit(model, tok, cfg, parent)
    assert stats["contract"] == cfg["contract"]
    t.deliver(start, folder, cfg, model, tok, teach, stats)


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("m", choices=d.READERS)
    ap.add_argument("arm", choices=d.PRE)
    ap.add_argument("seed", type=int, choices=d.SEEDS)
    run(**vars(ap.parse_args()))
