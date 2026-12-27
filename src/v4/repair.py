"""Retry a primary query once, only after it fails the public execution check."""

import argparse
import tempfile
import time
import os
import numpy as np
from tiebench import load_json, save_json, sha256_file, hx, git_head_sha, model_path
from . import RUN, REPORT
from .published import MODELS, PATH, SIZES, panel, public
from .retry import compare, summarize
from .sql_runs import SYS

ROOT = RUN / "repair"
SPEC = ROOT / "observable.json"
CAP = 256


def prepare():
    raw = load_json(PATH / "proposals.json")
    record = {}
    summary = {}
    for t in SIZES:
        q = panel(t)
        assert q.hashes["public.json"] == sha256_file(PATH / "public.json")
        record[t] = {}
        summary[t] = {}
        for m in MODELS:
            attempts = []
            for i, r in enumerate(q.rows):
                assert raw[m][t][i] == q.proposals[m][i]
                if not q.signal[m][i]:
                    attempts.append(dict(id=r["id"], idx=i, proposal=raw[m][t][i]))
            record[t][m] = attempts
            summary[t][m] = len(attempts)
    f = save_json(SPEC, record, overwrite=True, privacy_check=False)
    info = dict(
        observable=f,
        n=summary,
        public=sha256_file(PATH / "public.json"),
        inputs=sha256_file(PATH / "proposals.json"),
        grade_receipt=sha256_file(REPORT / "published_regrade.json"),
    )
    save_json(REPORT / "retry" / "repair_plan.json", info, overwrite=True)
    print(summary)


def read_spec(key):
    manifest = load_json(REPORT / "retry" / "repair_plan.json")
    assert sha256_file(SPEC) == manifest["observable"]
    assert manifest["public"] == sha256_file(PATH / "public.json")
    assert manifest["inputs"] == sha256_file(PATH / "proposals.json")
    data = load_json(SPEC)
    items = []
    for t in SIZES:
        u = public(t)
        assert len(data[t][key]) == manifest["n"][t][key]
        for v in data[t][key]:
            g = u["goals"][v["idx"]]
            assert g["id"] == v["id"]
            prompt = (
                SYS
                + "\n\nDatabase schema\n"
                + u["catalog"][g["db"]]
                + "\n\nQuestion\n"
                + g["q"]
                + "\n\nThe previous attempt did not yield an executable result.\n"
                + v["proposal"]
                + "\n\nTry again. Pay particular attention to column names, joins and the requested output. Return only the corrected SQL."
            )
            items.append((t, v["idx"], g["id"], prompt))
    return items


def run(key):
    from .math_generate import load_model
    import torch

    root = ROOT / key
    if (root / "complete.json").exists():
        return
    jobs = read_spec(key)
    tic = time.monotonic()
    model, tok = load_model(key)
    opt = dict(add_generation_prompt=True, tokenize=False)
    if key in ("qwen3", "gemma412"):
        opt.update(enable_thinking=False)
    texts = [tok.apply_chat_template([dict(role="user", content=j[-1])], **opt) for j in jobs]
    length = list(map(len, tok(texts, add_special_tokens=False)["input_ids"]))
    assert max(length) < 8192
    order = sorted(range(len(jobs)), key=lambda i: -length[i])
    cfg = dict(
        solver=key,
        n=len(jobs),
        cap=CAP,
        observable=sha256_file(SPEC),
        prompt_digest=hx(texts),
        config=sha256_file(model_path(key) / "config.json"),
        eos=tok.eos_token_id,
    )
    out = [None] * len(jobs)
    a = 0
    print(cfg, max(length))
    with torch.inference_mode():
        while a < len(order):
            batch = order[a : a + min(20, max(1, 18000 // length[order[a]]))]
            inp = tok(
                [texts[i] for i in batch], padding=True, return_tensors="pt", add_special_tokens=False
            ).to(model.device)
            width = inp.input_ids.shape[1]
            ids = model.generate(
                **inp,
                max_new_tokens=CAP,
                do_sample=False,
                use_cache=True,
                eos_token_id=tok.eos_token_id,
                pad_token_id=tok.pad_token_id,
            )[:, width:].tolist()
            for j, v in zip(batch, ids, strict=True):
                done = tok.eos_token_id in v
                n = v.index(tok.eos_token_id) + 1 if done else len(v)
                out[j] = dict(
                    id=jobs[j][2],
                    ended=done,
                    n_in=length[j],
                    n_out=n,
                    text=tok.decode(v[:n], skip_special_tokens=True).strip(),
                )
            a += len(batch)
            print(a, "of", len(order), "elapsed", round(time.monotonic() - tic))
    digest = save_json(root / "raw.json", out, privacy_check=False, overwrite=True)
    save_json(
        root / "complete.json",
        dict(
            cfg=cfg,
            raw=digest,
            seconds=time.monotonic() - tic,
            head=git_head_sha(),
            device=torch.cuda.get_device_name(),
            job=os.environ["SLURM_JOB_ID"],
        ),
    )


def check(key):
    from .sql_recheck import reference

    e, clock, _ = reference()
    root = ROOT / key
    jobs = read_spec(key)
    stamp = load_json(root / "complete.json")
    assert stamp["cfg"]["observable"] == sha256_file(SPEC)
    assert stamp["cfg"]["solver"] == key and stamp["cfg"]["cap"] == CAP
    assert sha256_file(root / "raw.json") == stamp["raw"]
    assert stamp["job"] != os.environ.get("SLURM_JOB_ID")
    raw = load_json(root / "raw.json")
    to_grade = {t: [None] * n for t, (n, _) in SIZES.items()}
    retries = {t: [] for t in SIZES}
    for (t, i, uid, _), r in zip(jobs, raw, strict=True):
        assert r["id"] == uid
        to_grade[t][i] = e.guard.stripped(r["text"]) if r["ended"] else None
        retries[t].append(i)
    evaluated = {}
    results = {}
    for t in SIZES:
        with clock.frozen():
            scores = e.grade(t, {"repair": to_grade[t]})["repair"]
        evaluated[t] = scores
        results[t] = {}
        for field in ("success", "strict"):
            p = panel(t, grade_name=field)
            assert [r["id"] for r in scores] == [r["id"] for r in p.rows]
            assert retries[t] == np.where(1 - p.signal[key])[0].tolist()
            r = np.array([int(v[field]) for v in scores])
            valid = np.array([int(v["valid"]) for v in scores])
            assert not np.any(p.signal[key] * valid)
            results[t][field] = {}
            for b in MODELS:
                if b == key:
                    continue
                rows = compare(p.ok[key], r, p.ok[b], p.signal[key], valid, p.signal[b])
                summary = summarize(rows, p.cluster)
                summary.pop("competitive")
                summary.pop("outrank")
                # No retry attempted when primary passed. Do not report r as standalone.
                summary.pop("r")
                results[t][field][b] = summary
                print(
                    t,
                    field,
                    b,
                    [summary[k] for k in ["p", "solo", "pre", "delta", "benefit", "cost", "safe"]],
                )
    receipt = dict(
        verified=True,
        job=os.environ["SLURM_JOB_ID"],
        generation=stamp,
        stamp=sha256_file(root / "complete.json"),
        clock=clock.EPOCH,
        grading=sha256_file(e.__file__),
        scores=save_json(root / "grades.json", evaluated, overwrite=True),
        results=results,
        cap=sum(not v["ended"] for v in raw),
        n_in=sum(v["n_in"] for v in raw),
        n_out=sum(v["n_out"] for v in raw),
    )
    save_json(root / "checked.json", receipt, overwrite=True)
    save_json(REPORT / "retry" / f"repair_{key}.json", receipt, overwrite=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("prepare", "run", "check"))
    p.add_argument("solver", choices=MODELS, nargs="?")
    a = p.parse_args()
    if a.phase == "prepare":
        prepare()
    elif a.phase == "check":
        check(a.solver)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            if a.solver == "gemma412":
                from .gemma import install_wheels

                install_wheels(tmp)
            run(a.solver)
