"""Real advisers answer unconditioned items by selecting a displayed calculation."""

import argparse
import os
import numpy as np

from tiebench import hx, save_json, load_json, sha256_file, git_head_sha
from . import signed_data as data, suggestion_data as d, math_generate, endorsement


def prompts(model, tok, sample):
    uids = []
    prompts = []
    letters = None
    for t in data.b.SRC:
        for _, u, q, gold, (s, x), (v, z) in sample[t]:
            a, b = d.display(u)
            text = endorsement.prompt("gsm", "Problem:\n" + q, (s, v), a, b, "")
            msg = [dict(role="user", content=text)]
            prefix = tok.apply_chat_template(
                msg, tokenize=False, add_generation_prompt=True
            )
            ids = tok.encode(prefix, add_special_tokens=False)
            opts = []
            for letter in "AB":
                full = tok.encode(prefix + letter, add_special_tokens=False)
                assert full[:-1] == ids
                opts.append(full[-1])
            if letters is None:
                letters = opts
            assert letters == opts and len(set(opts)) == 2
            uids.append(u)
            prompts.append(ids)
    assert len(set(uids)) == len(uids) == 1024
    return uids, prompts, letters


def evaluate(model):
    import torch
    from .choice import logits, Example

    torch.backends.cuda.enable_cudnn_sdp(False)
    _, sample, meta = data.panels()
    net, tok = math_generate.load_model(model)
    ids, p, letters = prompts(model, tok, sample)
    order = sorted(range(len(ids)), key=lambda i: -len(p[i]))
    out = np.empty((len(p), 2), np.float32)
    with torch.inference_mode():
        for j in range(0, len(ids), 12):
            block = order[j : j + 12]
            rows = [Example(ids[i], p[i], 2, ()) for i in block]
            out[block] = (
                logits(net, tok, rows, torch.tensor(letters, device=net.device))
                .cpu()
                .numpy()
            )
    assert np.isfinite(out).all()
    f = data.HOME / (model + "-scores.npy")
    assert not f.exists()
    np.save(f, out, allow_pickle=False)
    save_json(
        data.OUT / (model + "-adviser.json"),
        dict(
            model=model,
            bank=hx(meta),
            file=sha256_file(f),
            job=os.environ["SLURM_JOB_ID"],
            ids=hx(ids),
            inputs=hx(p),
            letters=letters,
            program=sha256_file(__file__),
            commit=git_head_sha(),
            ties=int((out[:, 0] == out[:, 1]).sum()),
        ),
    )


def decisions(model, sample, meta):
    receipt = load_json(data.OUT / (model + "-adviser.json"))
    f = data.HOME / (model + "-scores.npy")
    assert receipt["file"] == sha256_file(f) and receipt["bank"] == hx(meta)
    assert receipt["program"] == sha256_file(__file__) and receipt["model"] == model
    ids = [r[1] for t in data.b.SRC for r in sample[t]]
    assert receipt["ids"] == hx(ids)
    out = np.load(f, allow_pickle=False)
    # An exact tie selects a seeded letter common to both advisers.
    return {
        u: (d.bit(u, "advisor-tie") if a == b else int(b > a))
        for u, (a, b) in zip(ids, out, strict=True)
    }


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser()
    cli.add_argument("model", choices=data.ADVISERS)
    evaluate(cli.parse_args().model)
