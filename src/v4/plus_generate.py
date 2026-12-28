"""Greedy proposals and isolated replay on the two EvalPlus archives."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import lru_cache
import os
import tempfile
import time

from tiebench import (
    hx,
    model_path,
    sha256_file,
    git_head_sha,
    load_json,
    save_json,
    assert_privacy_clean,
)
from . import plus_data as d, plus_eval
from . import math_generate

PAIRS = {
    "fresh": ("ms24", "gr8"),
    "large": ("o332", "q314"),
    "extra": ("gemma412", "phi14"),
}
MODELS = tuple(who for pair in PAIRS.values() for who in pair)
CAP = 640
LIVE = d.LIVE / "proposers"
OUT = d.HOME / "proposers"


@contextmanager
def runtime(model):
    with tempfile.TemporaryDirectory() as tmp:
        if model == "gemma412":
            from .gemma import install_wheels

            install_wheels(tmp)
        yield


def chat(key, tok, msg):
    opts = dict(add_generation_prompt=True, tokenize=False)
    if key in ("gemma412", "qwen3", "q314"):
        opts["enable_thinking"] = False
    return tok.apply_chat_template(msg, **opts)


def identity(key):
    directory = model_path(key)
    return {
        k: sha256_file(directory / k)
        for k in (
            "config.json",
            "tokenizer_config.json",
            "tokenizer.json",
            "chat_template.jinja",
            "special_tokens_map.json",
            "model.safetensors.index.json",
            "generation_config.json",
        )
        if (directory / k).is_file()
    }


def prep(key, tok, rows):
    from exp1317_e82_lcb_upgrade import _render_unaided
    import exp1317_e82_lcb_upgrade as py

    sizes = dict(ms24=14, gr8=32, o332=9, q314=20, gemma412=16, phi14=20)
    texts = [chat(key, tok, _render_unaided(row)) for row in rows]
    lens = list(map(len, tok(texts, add_special_tokens=False)["input_ids"]))
    order = sorted(range(len(rows)), key=lambda i: -lens[i])
    assert min(lens) > 0 and max(lens) <= 4096
    cfg = dict(
        model=key,
        identity=identity(key),
        cap=CAP,
        batch=sizes[key],
        prompt_digest=hx(texts),
        length_digest=hx(lens),
        indices=hx(order),
        inputs=sha256_file(d.MARK),
        protocol=d.PROTOCOL,
        program=sha256_file(__file__),
        source=sha256_file(py.__file__),
        loader=sha256_file(math_generate.__file__),
        maximum=max(lens),
        tokens=sum(lens),
        eos=tok.eos_token_id,
    )
    assert_privacy_clean(cfg)
    return texts, lens, order, cfg


def run(key):
    import torch
    import transformers

    folder = LIVE / key
    job = os.environ["SLURM_JOB_ID"]
    data = d.public()
    model, tok = math_generate.load_model(key)
    texts, lens, order, cfg = prep(key, tok, data)
    print("start", key, len(data), cfg["tokens"], cfg["maximum"])
    if (folder / "complete.json").exists():
        assert load_json(folder / "complete.json")["cfg"] == cfg
        return
    batch = cfg["batch"]
    files = {}
    started = time.monotonic()
    with torch.inference_mode():
        for j in range(0, len(order), batch):
            part = order[j : j + batch]
            dest = folder / f"part_{j:04d}.json"
            if dest.exists():
                stored = load_json(dest)
                assert stored["cfg"] == cfg and [v["id"] for v in stored["rows"]] == [
                    data[i]["id"] for i in part
                ]
            else:
                enc = tok(
                    [texts[i] for i in part],
                    return_tensors="pt",
                    padding=True,
                    add_special_tokens=False,
                ).to(model.device)
                width = enc["input_ids"].shape[1]
                assert enc["attention_mask"].sum(1).tolist() == [lens[i] for i in part]
                results = model.generate(
                    **enc,
                    use_cache=True,
                    max_new_tokens=CAP,
                    do_sample=False,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=tok.eos_token_id,
                )[:, width:].tolist()
                sub = []
                for i, x in zip(part, results, strict=True):
                    end = tok.eos_token_id in x
                    sub.append(
                        dict(
                            id=data[i]["id"],
                            tokens=x[: x.index(tok.eos_token_id) + 1] if end else x,
                        )
                    )
                save_json(dest, dict(cfg=cfg, job=job, rows=sub), privacy_check=False)
            files[dest.name] = sha256_file(dest)
            print(
                "processed",
                j + len(part),
                "elapsed",
                round(time.monotonic() - started, 1),
            )
    save_json(
        folder / "complete.json",
        dict(
            cfg=cfg,
            job=job,
            head=git_head_sha(),
            files=files,
            device=torch.cuda.get_device_name(),
            software=str(transformers.__version__),
            peak=torch.cuda.max_memory_allocated(),
        ),
    )


def execute(codes, private):
    # Exact duplicates at a given problem share the same two test calls.
    tests = {}
    for answers in codes.values():
        assert len(answers) == len(private)
        for i, src in enumerate(answers):
            tests.setdefault((i, src), len(tests))
    with ThreadPoolExecutor(min(8, int(os.environ["SLURM_CPUS_PER_TASK"]))) as e:
        vals = list(e.map(d.compare, ((code, private[i]) for i, code in tests)))
    return {
        k: [vals[tests[i, code]] for i, code in enumerate(v)] for k, v in codes.items()
    }, len(tests)


def extract(encoded, tok):
    from exp1317_e82_lcb_upgrade import extract_python_code

    eos = tok.eos_token_id
    end = encoded[-1] == eos
    assert (
        eos not in encoded[:-1]
        and 0 < len(encoded) <= CAP
        and (end or len(encoded) == CAP)
    )
    response = tok.decode(
        encoded[: len(encoded) - int(end)], skip_special_tokens=True
    ).strip()
    return extract_python_code(response), end


def check(key):
    from transformers import AutoTokenizer

    folder = LIVE / key
    job = os.environ["SLURM_JOB_ID"]
    acc = load_json(folder / "complete.json")
    tok = AutoTokenizer.from_pretrained(model_path(key), local_files_only=True)
    if key == "gemma412":
        assert tok.convert_tokens_to_ids("<turn|>") == 106
        tok.eos_token = "<turn|>"
    data = d.public()
    _, _, order, cfg = prep(key, tok, data)
    assert acc["cfg"] == cfg and job != acc["job"]
    output = {}
    origins = set()
    for part, h in sorted(acc["files"].items()):
        assert part == f"part_{len(output):04d}.json"
        assert h == sha256_file(folder / part)
        chunk = load_json(folder / part)
        assert chunk["cfg"] == cfg and job != chunk["job"]
        origins.add(chunk["job"])
        for row in chunk["rows"]:
            i = order[len(output)]
            assert row["id"] == data[i]["id"] and i not in output
            src, ended = extract(row["tokens"], tok)
            output[i] = (src, ended, len(row["tokens"]))
    assert len(output) == len(data)
    codes = [output[i][0] for i in range(len(data))]
    private, valid = d.private()
    plus_eval.smoke()
    checked, count = execute({key: codes}, private)
    assert count == len(data)
    scores = checked[key]
    by_task = {}
    for task in d.TASKS:
        ix = [i for i, q in enumerate(data) if q["task"] == task]
        mask = [i for i in ix if valid[i]]
        by_task[task] = dict(
            n=len(ix),
            pass_both=sum(scores[i]["pass_both"] for i in ix),
            same=sum(scores[i]["stable"] for i in ix),
            capped=sum(not output[i][1] for i in ix),
            empty=sum(not codes[i] for i in ix),
            valid=len(mask),
            valid_pass=sum(scores[i]["pass_both"] for i in mask),
            tokens=sum(output[i][2] for i in ix),
            first=dict(Counter(scores[i]["first"] for i in ix)),
            second=dict(Counter(scores[i]["second"] for i in ix)),
        )
    receipt = dict(
        complete=sha256_file(folder / "complete.json"),
        config=cfg,
        verified=True,
        judges=job,
        producers=sorted(origins),
        source=sha256_file(d.MARK),
        by_task=by_task,
        scores=save_json(
            folder / "grades.json", scores, privacy_check=False, overwrite=True
        ),
        programs=save_json(
            folder / "programs.json", codes, privacy_check=False, overwrite=True
        ),
    )
    save_json(folder / "checked.json", receipt, overwrite=True)
    save_json(OUT / (key + ".json"), receipt, overwrite=True)
    print(key, by_task)


@lru_cache(maxsize=8)
def solutions(key):
    folder = LIVE / key
    evidence = OUT / (key + ".json")
    card = load_json(evidence)
    assert card == load_json(folder / "checked.json")
    assert card["verified"] and card["source"] == sha256_file(d.MARK)
    assert card["judges"] not in card["producers"]
    assert card["complete"] == sha256_file(folder / "complete.json")
    assert card["config"]["program"] == sha256_file(__file__)
    assert card["programs"] == sha256_file(folder / "programs.json")
    assert card["scores"] == sha256_file(folder / "grades.json")
    return (
        load_json(folder / "programs.json"),
        load_json(folder / "grades.json"),
        sha256_file(evidence),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("op", choices=("run", "check"))
    cli.add_argument("key", choices=MODELS)
    opt = cli.parse_args()
    with runtime(opt.key):
        if opt.op == "run":
            run(opt.key)
        else:
            check(opt.key)
