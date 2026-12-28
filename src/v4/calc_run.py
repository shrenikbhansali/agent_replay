"""Re-fit locked adapters, probe controlled computations, and sample unfiltered completions."""

from argparse import ArgumentParser
from time import monotonic
import os
import gzip
import json
from tiebench import save_json, load_json, git_head_sha, hx, sha256_file
from . import (
    calc_probe as c,
    path_run as ref,
    path_pack,
    mode_engine,
    math_generate,
    crossover,
)


def station(reader, arm, seed):
    assert reader in c.MODELS and arm in c.ARMS and seed in c.SEEDS
    bank = load_json(c.BANK)
    assert bank["protocol"] == c.LOCK and bank["generator"] == sha256_file(c.__file__)
    files = bank["inputs"][reader]
    _, cfg = ref.station(reader, arm, seed)
    assert (
        files["train"] == cfg["cache"]["train"]
        and files["test"] == cfg["cache"]["test"]
    )
    assert cfg["program"] == bank["code"]["path_run.py"]
    return c.INTERNAL / f"{reader}_{arm}_{seed}", dict(
        original=cfg,
        inputs=sha256_file(c.BANK),
        protocol=c.LOCK,
        implementation=sha256_file(__file__),
        samples=8,
        temperature=0.7,
        rng=int(hx(["temperature-test-v1", reader, arm, seed])[:15], 16),
    )


def generations(model, tok, queries, cfg):
    from transformers import GenerationConfig
    import torch

    base = cfg["original"]
    order = sorted(range(len(queries)), key=lambda i: -len(queries[i][1]))
    k = cfg["samples"]
    params = GenerationConfig(
        do_sample=True,
        max_new_tokens=base["cap"],
        use_cache=True,
        temperature=cfg["temperature"],
        top_k=0,
        top_p=1.0,
        typical_p=1.0,
        num_beams=1,
        num_return_sequences=k,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
    )
    torch.manual_seed(cfg["rng"])
    answers = {}
    i = 0
    t = monotonic()
    while i < len(order):
        width = len(queries[order[i]][1])
        take = max(1, min(96 // k, 20000 // (width * k)))
        batch = [queries[j] for j in order[i : i + take]]
        enc = tok.pad(
            dict(input_ids=[x for _, x in batch]), padding=True, return_tensors="pt"
        ).to(model.device)
        assert enc.input_ids.shape[1] == width
        y = model.generate(**enc, generation_config=params)
        assert y.shape[0] == k * len(batch) and y.shape[1] <= width + base["cap"]
        rows = y[:, width:].tolist()
        for j, (uid, x) in enumerate(batch):
            assert uid not in answers
            answers[uid] = []
            for tkn in rows[j * k : (j + 1) * k]:
                if tok.eos_token_id in tkn:
                    tkn = tkn[: tkn.index(tok.eos_token_id) + 1]
                assert tkn and (tkn[-1] == tok.eos_token_id or len(tkn) == base["cap"])
                answers[uid].append(tkn)
            assert len(answers[uid]) == k
        i += len(batch)
        if i == len(order) or i % 150 < take:
            print("sampled", i * k, round(monotonic() - t, 1))
    return answers


def run(reader, arm, seed):
    import torch

    torch.backends.cuda.enable_cudnn_sdp(False)
    folder, cfg = station(reader, arm, seed)
    end = folder / "complete.json"
    if end.exists():
        assert load_json(end)["config"] == cfg
        return
    t = monotonic()
    job = os.environ["SLURM_JOB_ID"]
    model, tok = math_generate.load_model(reader)
    ops, raw, stamp = c.encoded(tok, reader, list(c.rows()))
    expected = load_json(c.BANK)["inputs"][reader]
    assert all(expected[k] == v for k, v in stamp.items())
    model, stat = mode_engine.fit(model, tok, cfg["original"], ref)
    assert (
        stat["contract"]
        == load_json(path_pack.paths(reader, "train")[1])["summary"]["seeds"][str(seed)]
    )
    model.eval()
    tok.padding_side = "left"
    with torch.inference_mode():
        t1 = monotonic()
        rows = crossover.infer(
            model, tok, [i for i, x in ops], [x for i, x in ops], cfg["original"]
        )
        t2 = monotonic()
        sampled = generations(model, tok, raw, cfg)
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / (job + ".json.gz")
    assert not dest.exists()
    with gzip.open(dest, "wt", compresslevel=3) as out:
        json.dump(
            dict(rows=rows, sampled=sampled),
            out,
            separators=(",", ":"),
            allow_nan=False,
        )
    receipt = dict(
        config=cfg,
        job=job,
        head=git_head_sha(),
        gpu=torch.cuda.get_device_name(),
        train=stat,
        elapsed=monotonic() - t,
        greedy=t2 - t1,
        sampled=monotonic() - t2,
        measurement=sha256_file(dest),
        queries=stamp,
    )
    save_json(end, receipt)
    print("saved", folder.name, receipt["elapsed"])


def args(check=False):
    a = ArgumentParser()
    a.add_argument("reader", choices=c.MODELS)
    a.add_argument("arm", choices=c.ARMS)
    a.add_argument("seed", type=int, choices=c.SEEDS)
    if check:
        a.add_argument("--check", action="store_true")
    return vars(a.parse_args())


if __name__ == "__main__":
    run(**args())
