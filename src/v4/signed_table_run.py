"""Run the qualitative table pilot using unchanged signed-advice adapters."""

import argparse
import os
from time import monotonic
from tiebench import hx, sha256_file, save_json, load_json, git_head_sha
from . import signed_tables as t, signed_run as train, crossover, math_generate


def dest(r, s, arm, i):
    return t.HOME / f"{r}-{s}-{arm}-{i}"


def run(r, s, arm, i):
    import torch
    from peft import PeftModel

    job = os.environ["SLURM_JOB_ID"]
    torch.backends.cuda.enable_cudnn_sdp(False)
    start = monotonic()
    folder = dest(r, s, arm, i)
    assert not (folder / "complete.json").exists()
    ev, meta = t.bank(r)
    net, tok = math_generate.load_model(r)
    fit = None
    if s != "base":
        root = train.station(r, s, arm, i)
        receipt = load_json(root / "complete.json")
        fit = hx(receipt)
        adapter = root / receipt["job"]
        for k, h in receipt["adapter"].items():
            assert sha256_file(adapter / k) == h
        net = PeftModel.from_pretrained(net, str(adapter), is_trainable=False).eval()
    else:
        assert arm == "base" and i == 0
    cfg = dict(probe=False, limit=2048, batch=96, cap=32, budget=20000)
    out = crossover.infer(net, tok, [u for u, x in ev], [x for u, x in ev], cfg)
    path = folder / (job + ".gz")
    t.d.td.cache.write(path, out)
    save_json(
        folder / "complete.json",
        dict(
            job=job,
            reader=r,
            fit=fit,
            n=len(out),
            config=cfg,
            program=sha256_file(__file__),
            commit=git_head_sha(),
            outputs=sha256_file(path),
            bank=hx(meta),
            gpu=torch.cuda.get_device_name(),
            seconds=monotonic() - start,
        ),
    )
    print("table pilot", folder.name, len(out))


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("r", choices=t.d.READERS)
    p.add_argument("s", choices=("base", "o332", "ms24"))
    p.add_argument("arm", choices=("base", "keep", "redraw"))
    p.add_argument("i", type=int, choices=(0, *t.a.SEEDS[:5]))
    run(**vars(p.parse_args()))
