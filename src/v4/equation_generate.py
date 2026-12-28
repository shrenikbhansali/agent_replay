"""Generate expression-only proposals from the same unmodified problem on three solvers."""

from argparse import ArgumentParser
import os
from time import monotonic
from tiebench import hx, model_path, sha256_file, load_json, save_json, git_head_sha
from . import equation_bank as b
from . import math_generate, crossover

TAB = b.OUT / "enrollment.json"


def enroll():
    from transformers import AutoTokenizer

    rec = dict(pools=b.snapshot(), program=sha256_file(__file__), inputs={})
    for name in b.MODELS:
        tok = b.prep(
            AutoTokenizer.from_pretrained(model_path(name), local_files_only=True), name
        )
        for part in b.PARTS:
            idx, enc, cfg = b.contract(part, name, tok)
            assert cfg["n"] == len(set(idx))
            print(name, part, len(idx), cfg["lengths"], flush=True)
            rec["inputs"][name + "_" + part] = cfg
    if not TAB.exists():
        save_json(TAB, rec)
    assert load_json(TAB) == rec
    print("verified", hx(rec))


def slot(name, part):
    key = name + "_" + part
    ref = load_json(TAB)
    assert ref["program"] == sha256_file(__file__) and ref["pools"] == b.snapshot()
    return b.PRIVATE / key, ref["inputs"][key]


def run(name, part):
    import torch

    torch.backends.cuda.enable_cudnn_sdp(False)
    folder, expected = slot(name, part)
    end = folder / "complete.json"
    if end.exists():
        assert load_json(end)["config"] == expected
        return
    t = monotonic()
    model, tok = math_generate.load_model(name)
    b.prep(tok, name)
    idx, enc, cfg = b.contract(part, name, tok)
    assert cfg == expected
    job = os.environ["SLURM_JOB_ID"]
    path = folder / (job + ".json")
    print("generate", part, name, len(idx), cfg["lengths"])
    rows = crossover.infer(model, tok, idx, enc, cfg)
    stamp = save_json(path, rows, privacy_check=False)
    rec = dict(
        config=cfg,
        file=stamp,
        job=job,
        program=sha256_file(__file__),
        backend=sha256_file(crossover.__file__),
        loader=sha256_file(math_generate.__file__),
        gpu=torch.cuda.get_device_name(),
        seconds=monotonic() - t,
        head=git_head_sha(),
    )
    save_json(end, rec)
    print("recorded", part, name, rec["seconds"], stamp)


def read(name, part, fresh=False):
    folder, expected = slot(name, part)
    record = load_json(folder / "complete.json")
    cfg = record["config"]
    assert (
        expected == cfg
        and record["program"] == sha256_file(__file__)
        and record["backend"] == sha256_file(crossover.__file__)
    )
    assert record["loader"] == sha256_file(math_generate.__file__)
    f = folder / (record["job"] + ".json")
    assert sha256_file(f) == record["file"]
    rows = load_json(f)
    items = b.materials(part)
    assert all(
        (
            r["id"] == k
            and 1 <= r["n_out"] <= cfg["cap"]
            and (r["ended"] or r["n_out"] == cfg["cap"])
        )
        for r, (k, q) in zip(rows, items, strict=True)
    )
    if fresh:
        from transformers import AutoTokenizer

        assert os.environ["SLURM_JOB_ID"] != record["job"]
        tok = b.prep(
            AutoTokenizer.from_pretrained(model_path(name), local_files_only=True), name
        )
        idx, enc, ref = b.contract(part, name, tok)
        assert cfg == ref
        assert [z["n_in"] for z in rows] == list(map(len, enc))
        # Independently recompute a deterministic subset, one prompt per call.
        for i in range(0, len(rows), 97):
            msg = [{"role": "user", "content": b.TEMPLATE.format(items[i][1])}]
            x = tok.apply_chat_template(
                msg,
                tokenize=True,
                add_generation_prompt=True,
                **({"enable_thinking": False} if name == "qwen3" else {}),
            )
            assert enc[i] == x
    return rows, record


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("name", choices=b.MODELS + ("enroll",))
    p.add_argument("part", choices=b.PARTS, nargs="?")
    a = p.parse_args()
    if a.name == "enroll":
        enroll()
    else:
        run(**vars(a))
