"""Use exactly the saved one-epoch adapter on the independently prepared prompts."""

import argparse
import os
from time import monotonic
from tiebench import git_head_sha, hx, load_json, save_json, sha256_file
from . import (
    signed_data as data,
    signed_run as train,
    signed_advice as a,
    suggestion_data as d,
    crossover,
    math_generate,
)


def station(reader, source, arm, seed):
    return data.HOME / train.station(reader, source, arm, seed).name


def apply(reader, source, arm, seed):
    import torch
    from peft import PeftModel

    torch.backends.cuda.enable_cudnn_sdp(False)
    start = monotonic()
    job = os.environ["SLURM_JOB_ID"]
    folder = train.station(reader, source, arm, seed)
    run = load_json(folder / "complete.json")
    dest = station(reader, source, arm, seed)
    end = dest / "complete.json"
    assert not end.exists()
    adapter = folder / run["job"]
    for key, sig in run["adapter"].items():
        assert sha256_file(adapter / key) == sig
    ev, ref = data.packed(reader)
    net, tok = math_generate.load_model(reader)
    model = PeftModel.from_pretrained(net, str(adapter), is_trainable=False)
    model.eval()
    cfg = dict(probe=False, limit=4096, batch=96, cap=96, budget=20000)
    values = crossover.infer(model, tok, [k for k, v in ev], [v for k, v in ev], cfg)
    assert len(values) == ref["n"]
    path = dest / (job + ".gz")
    d.td.cache.write(path, values)
    rec = dict(
        job=job,
        program=sha256_file(__file__),
        fit=hx(run),
        commit=git_head_sha(),
        bank=hx(ref),
        outputs=sha256_file(path),
        n=len(values),
        config=cfg,
        seconds=monotonic() - start,
        gpu=torch.cuda.get_device_name(),
    )
    save_json(end, rec)
    print("transferred", folder.name, rec["seconds"])


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser()
    cli.add_argument("reader", choices=d.READERS)
    cli.add_argument("source", choices=a.ARMS)
    cli.add_argument("arm")
    cli.add_argument("seed", type=int, choices=a.SEEDS)
    args = vars(cli.parse_args())
    if not (train.station(**args) / "complete.json").exists():
        train.run(**args)
        import gc
        import torch

        gc.collect()
        torch.cuda.empty_cache()
    apply(**args)
