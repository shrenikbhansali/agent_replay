"""Run the frozen APPS programming screen. Generation never reads the test cases."""

import argparse
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import time
import numpy as np
from tiebench import hx, load_json, save_json, sha256_file, model_path, git_head_sha
from . import REPORT, RUN
from .apps_data import public_rows, private_cases, MANIFEST
from .banks import Panel
from . import python_eval, apps_screen

ROOT = RUN / "apps"
MODELS = ("gr8", "o37", "ms24", "phi14", "qwen3", "o332", "q314")
CAP = 640


def run(key):
    from exp1317_e82_lcb_upgrade import _render_unaided
    from .math_generate import load_model
    import torch

    folder = ROOT / key
    if (folder / "complete.json").exists():
        return
    jobs = public_rows()
    start = time.monotonic()
    model, tok = load_model(key)
    opts = dict(add_generation_prompt=True, tokenize=False)
    if key in ("qwen3", "q314"):
        opts.update(enable_thinking=False)
    texts = [tok.apply_chat_template(_render_unaided(job), **opts) for job in jobs]
    lengths = list(map(len, tok(texts, add_special_tokens=False)["input_ids"]))
    assert max(lengths) <= 4096
    order = sorted(range(len(jobs)), key=lambda i: -lengths[i])
    bs = {"ms24": 14, "o332": 10, "phi14": 20, "q314": 20}.get(key, 32)
    cfg = dict(
        model=key,
        cap=CAP,
        panel=sha256_file(MANIFEST),
        prompt_digest=hx(texts),
        max_in=max(lengths),
        batch=bs,
        config=sha256_file(model_path(key) / "config.json"),
        eos=tok.eos_token_id,
    )
    print("start", cfg)
    pieces = {}
    with torch.inference_mode():
        for i in range(0, len(jobs), bs):
            batch = order[i : i + bs]
            path = folder / f"batch_{i:04d}.json"
            if path.exists():
                assert load_json(path)["cfg"] == cfg
            else:
                enc = tok(
                    [texts[j] for j in batch],
                    add_special_tokens=False,
                    padding=True,
                    return_tensors="pt",
                ).to(model.device)
                width = enc.input_ids.shape[1]
                seq = model.generate(
                    **enc,
                    max_new_tokens=CAP,
                    do_sample=False,
                    use_cache=True,
                    eos_token_id=tok.eos_token_id,
                    pad_token_id=tok.pad_token_id,
                )
                out = seq[:, width:].tolist()
                raw = []
                for k, v in zip(batch, out, strict=True):
                    done = tok.eos_token_id in v
                    n = v.index(tok.eos_token_id) + 1 if done else len(v)
                    raw.append(
                        dict(
                            id=jobs[k]["id"],
                            raw=tok.decode(v[:n], skip_special_tokens=True),
                            n_in=lengths[k],
                            n_out=n,
                            ended=done,
                        )
                    )
                save_json(
                    path,
                    dict(
                        cfg=cfg,
                        rows=raw,
                        device=torch.cuda.get_device_name(),
                        head=git_head_sha(),
                        job=os.environ.get("SLURM_JOB_ID"),
                    ),
                    privacy_check=False,
                )
            pieces[path.name] = sha256_file(path)
            print(i + len(batch), "elapsed", round(time.monotonic() - start))
    save_json(folder / "complete.json", dict(config=cfg, files=pieces))


def raw_outputs(key):
    from exp1317_e82_lcb_upgrade import extract_python_code

    folder = ROOT / key
    info = load_json(folder / "complete.json")
    cfg = info["config"]
    assert cfg["model"] == key and cfg["panel"] == sha256_file(MANIFEST) and cfg["cap"] == CAP
    items = {}
    jobs = set()
    for filename, digest in sorted(info["files"].items()):
        path = folder / filename
        assert filename == f"batch_{len(items):04d}.json" and sha256_file(path) == digest
        batch = load_json(path)
        assert batch["cfg"] == cfg
        jobs.add(batch["job"])
        for r in batch["rows"]:
            assert r["id"] not in items and 1 <= r["n_out"] <= CAP
            items[r["id"]] = {**r, "solution": extract_python_code(r["raw"])}
    data = public_rows()
    assert set(items) == {r["id"] for r in data}
    return [items[r["id"]] for r in data], sorted(jobs)


def test_one(pair):
    gen, case = pair
    assert gen["id"] == case["id"]
    return dict(id=gen["id"], **apps_screen.score(gen["solution"], case))


def check(key):
    folder = ROOT / key
    raw, jobs = raw_outputs(key)
    data = private_cases()
    assert os.environ["SLURM_JOB_ID"] not in jobs
    python_eval.smoke()
    workers = min(int(os.environ["SLURM_CPUS_PER_TASK"]), 6)
    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(test_one, zip(raw, data, strict=True)))
    scores = save_json(folder / "grades.json", rows, overwrite=True)
    programs = save_json(
        folder / "solutions.json", [v["solution"] for v in raw], privacy_check=False, overwrite=True
    )
    metric_keys = (
        "pass",
        "strict",
        "further",
        "visible",
        "full_prefix",
        "prefix_disagreement",
        "stable",
        "replay",
    )
    counts = {field: sum(r[field] for r in rows) for field in metric_keys}
    print(key, counts)
    proof = dict(
        verified=True,
        model=key,
        n=len(rows),
        panel=sha256_file(MANIFEST),
        generation=jobs,
        manifest=sha256_file(folder / "complete.json"),
        executor=sha256_file(python_eval.__file__),
        screen=sha256_file(apps_screen.__file__),
        verifier=os.environ["SLURM_JOB_ID"],
        scores=scores,
        programs=programs,
        in_tokens=sum(v["n_in"] for v in raw),
        new_tokens=sum(v["n_out"] for v in raw),
        capped=sum(not v["ended"] for v in raw),
        states=dict(Counter(r["status"] for r in rows)),
        counts=counts,
    )
    save_json(folder / "checked.json", proof, overwrite=True)
    save_json(REPORT / "apps" / f"{key}.json", proof, overwrite=True)


def panel(names, field="pass"):
    hashes = dict(panel=sha256_file(MANIFEST))
    rows = public_rows()
    outcomes = {}
    ok = {}
    valid = {}
    texts = {}
    for name in names:
        root = ROOT / name
        proof = load_json(root / "checked.json")
        assert proof == load_json(REPORT / "apps" / f"{name}.json")
        assert proof["panel"] == hashes["panel"] and proof["verified"] and proof["model"] == name
        assert proof["manifest"] == sha256_file(root / "complete.json")
        assert proof["scores"] == sha256_file(root / "grades.json")
        assert proof["programs"] == sha256_file(root / "solutions.json")
        assert proof["screen"] == sha256_file(apps_screen.__file__)
        hashes[name] = sha256_file(root / "checked.json")
        outcomes[name] = load_json(root / "grades.json")
        texts[name] = load_json(root / "solutions.json")
        assert len(texts[name]) == len(rows) and [v["id"] for v in outcomes[name]] == [
            v["id"] for v in rows
        ]
        ok[name] = np.array([r[field] for r in outcomes[name]], int)
        valid[name] = np.array([r["visible"] for r in outcomes[name]], int)
        assert all(z["pass"] <= z["full_prefix"] for z in outcomes[name])
        assert all(
            (z["visible"] != z["full_prefix"]) == z["prefix_disagreement"] for z in outcomes[name]
        )
    return Panel(rows, outcomes, hashes, np.array([r["group"] for r in rows]), ok, valid, texts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["run", "check"])
    parser.add_argument("model", choices=MODELS)
    args = parser.parse_args()
    (run if args.phase == "run" else check)(args.model)
