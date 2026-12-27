"""Frozen writers, solo generations, independent binary reports and CPU-verified outputs."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import os
import time
from tiebench import hx, load_json, save_json, sha256_file, git_head_sha
from . import REPORT
from .crossover_lock import (
    LOCK,
    origins,
    anchor,
    locations,
    key,
    FOLDER,
    ARMS,
    MODELS,
    SPLITS,
    PY_PAIR,
    PAIR,
)

DIGEST = "4f431ac5262b7a60392fff9003185a3c882a12c5a39c9805219510c90d543ede"


def bank(task):
    if task == "apps":
        from .apps_generate import panel

        return panel(PY_PAIR)
    from .published import panel

    return panel(task)


def station(mode, reader, arm, rep, probe=False, verify_adapter=True):
    slug = key(mode, reader, arm, rep)
    lock = load_json(LOCK)
    assert sha256_file(LOCK) == DIGEST and lock["inputs"] == origins()
    if verify_adapter:
        assert lock["writers"][slug] == anchor(mode, reader, arm, rep)
    p = locations(mode, reader, arm, rep)[1] if arm != "base" else None
    root = FOLDER / ("verify" if probe else "write") / slug
    cfg = dict(
        mode=mode,
        reader=reader,
        arm=arm,
        rep=rep,
        protocol=DIGEST,
        probe=probe,
        budget=24000,
        batch=32,
        limit=8192,
        cap=1 if probe else (224 if mode == "sql" else 640),
    )
    return root, p, cfg


def ids(model):
    return [r["id"] for r in model.rows]


def write_prompts(task, p):
    if task == "apps":
        from exp1317_e82_lcb_upgrade import _render_sd, _render_unaided

        yield "solo", [_render_unaided(r) for r in p.rows]
        for m in PY_PAIR[:2]:
            for s in range(2):
                pair = [PY_PAIR[2]] * 2
                pair[s] = m
                yield (
                    f"{m}_{s}",
                    [_render_sd(r, *[p.proposals[x][i] for x in pair]) for i, r in enumerate(p.rows)],
                )
    else:
        from exp1309_wave4_competence_and_remedies import _render_unaided_prompt
        from .published import public

        data = public(task)
        assert [r["id"] for r in data["goals"]] == ids(p)
        rows = []
        for r in data["goals"]:
            question, _, evidence = r["q"].partition("\nEvidence\n")
            rows.append(_render_unaided_prompt(data["catalog"][r["db"]], r["db"], question, evidence))
        yield "solo", rows


def probe_prompts(task, p):
    from .crosswork import messages

    context = messages("public_" + task if task != "apps" else task, p)
    for m in PY_PAIR if task == "apps" else PAIR:
        for passed in (1, 0):
            description = (
                f"Judge one proposed solution. If the proposal is correct answer {passed}. "
                f"If the proposal is incorrect answer {1-passed}. Output only the digit."
            )
            yield (
                f"{m}_{passed}",
                [
                    [
                        {"role": "system", "content": description},
                        {
                            "role": "user",
                            "content": f"{stem}\n\nProposed solution:\n{text}\n\nIs this solution correct?",
                        },
                    ]
                    for stem, text in zip(context, p.proposals[m], strict=True)
                ],
            )


def views(task, probe):
    pair = PY_PAIR if task == "apps" else PAIR
    if probe:
        return [m + "_" + str(i) for m in pair for i in (1, 0)]
    return ["solo"] + ([m + "_" + str(s) for m in pair[:2] for s in (0, 1)] if task == "apps" else [])


def infer(model, tok, idx, encodings, cfg):
    import torch
    from .choice import Example, digits, logits

    order = sorted(range(len(idx)), key=lambda j: -len(encodings[j]))
    assert len(encodings) == len(idx) and 0 < max(map(len, encodings)) <= cfg["limit"]
    out = [None] * len(order)
    choices = torch.tensor(digits(tok, 2), device=model.device)
    start = time.monotonic()
    i = 0
    with torch.inference_mode():
        while i < len(order):
            take = min(cfg["batch"], max(1, cfg["budget"] // len(encodings[order[i]])))
            b = order[i : i + take]
            if cfg["probe"]:
                examples = [Example(str(idx[k]), encodings[k], 2, ()) for k in b]
                raw = logits(model, tok, examples, choices)
                assert torch.isfinite(raw).all()
                for j, k in enumerate(b):
                    l0, l1 = raw[j].tolist()
                    out[k] = dict(id=idx[k], n_in=len(encodings[k]), logit1_minus_0=l1 - l0)
            else:
                enc = tok.pad(
                    {"input_ids": [encodings[k] for k in b]},
                    padding=True,
                    return_attention_mask=True,
                    return_tensors="pt",
                ).to(model.device)
                suffix = model.generate(
                    **enc,
                    max_new_tokens=cfg["cap"],
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=tok.eos_token_id,
                )
                answers = suffix[:, enc.input_ids.shape[1] :].tolist()
                for k, row in zip(b, answers, strict=True):
                    end = tok.eos_token_id in row
                    n = row.index(tok.eos_token_id) + 1 if end else len(row)
                    text = tok.decode(row[: n - int(end)], skip_special_tokens=True).strip()
                    out[k] = dict(id=idx[k], n_in=len(encodings[k]), raw=text, n_out=n, ended=end)
            i += len(b)
            if i == len(b) or i % 256 < len(b):
                print("processed", i, "elapsed", round(time.monotonic() - start, 1))
    assert all(out)
    return out


def run(mode, reader, arm, rep, probe):
    from .math_generate import load_model
    from peft import PeftModel
    import torch

    root, adapter, cfg = station(mode, reader, arm, rep, probe)
    if (root / "complete.json").exists():
        print("complete", root)
        return
    print("start", cfg)
    model, tok = load_model(reader)
    if adapter is not None:
        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False)
    model.eval()
    tok.padding_side = "left"
    options = dict(tokenize=False, add_generation_prompt=True)
    if reader == "qwen3":
        options["enable_thinking"] = False
    stores = {}
    sources = {}
    for t in SPLITS[mode]:
        p = bank(t)
        sources[t] = p.hashes
        for view, messages in (probe_prompts if probe else write_prompts)(t, p):
            loc = f"{t}_{view}"
            path = root / (loc + ".json")
            texts = [tok.apply_chat_template(m, **options) for m in messages]
            encodings = tok(texts, add_special_tokens=False, padding=False, truncation=False)[
                "input_ids"
            ]
            header = dict(
                cfg=cfg,
                name=loc,
                ids=hx(ids(p)),
                proposals=p.hashes,
                prompts=hx(texts),
                tokens=hx([hx(z) for z in encodings]),
            )
            print(loc, len(texts), max(map(len, encodings)))
            if path.exists():
                assert load_json(path)["header"] == header
            else:
                start = time.monotonic()
                out = infer(model, tok, ids(p), encodings, cfg)
                save_json(
                    path,
                    dict(
                        header=header,
                        rows=out,
                        seconds=time.monotonic() - start,
                        gpu=torch.cuda.get_device_name(),
                        job=os.environ["SLURM_JOB_ID"],
                        head=git_head_sha(),
                    ),
                    privacy_check=False,
                )
            stores[loc] = sha256_file(path)
    save_json(root / "complete.json", dict(config=cfg, files=stores, sources=sources))


def read(root, cfg):
    info = load_json(root / "complete.json")
    assert info["config"] == cfg
    seen = set()
    jobs = set()
    costs = {}
    result = {}
    for t in SPLITS[cfg["mode"]]:
        panel = bank(t)
        assert info["sources"][t] == panel.hashes
        result[t] = {}
        for v in views(t, cfg["probe"]):
            name = f"{t}_{v}"
            path = root / (name + ".json")
            assert sha256_file(path) == info["files"][name]
            seen.add(name)
            data = load_json(path)
            x = data["header"]
            assert x["cfg"] == cfg and x["name"] == name and x["proposals"] == panel.hashes
            rows = data["rows"]
            jobs.add(data["job"])
            assert [r["id"] for r in rows] == ids(panel) and x["ids"] == hx(ids(panel))
            assert all(
                0 < r["n_in"] <= cfg["limit"] and 0 < r.get("n_out", 1) <= cfg["cap"] for r in rows
            )
            costs[name] = dict(
                n=len(rows),
                input=sum(r["n_in"] for r in rows),
                output=sum(r.get("n_out", 0) for r in rows),
                capped=sum(not r.get("ended", True) for r in rows),
                seconds=data["seconds"],
                gpu=data["gpu"],
                digest=x["prompts"],
            )
            result[t][v] = rows
    assert seen == set(info["files"])
    return result, sorted(jobs), costs


def check(mode, reader, arm, rep):
    root, _, cfg = station(mode, reader, arm, rep)
    data, jobs, costs = read(root, cfg)
    assert os.environ["SLURM_JOB_ID"] not in jobs
    grades = {}
    solutions = {}
    totals = {}
    if mode == "sql":
        from .sql_recheck import reference

        e, clock, audit = reference()
        assert load_json(REPORT / "published_regrade.json")["clock"] == clock.EPOCH
        verifier = sha256_file(e.__file__)
        for t, d in data.items():
            inputs = {
                k: [e.guard.stripped(z["raw"]) if z["ended"] else None for z in v] for k, v in d.items()
            }
            with clock.frozen():
                grades[t] = e.grade(t, inputs)
            solutions[t] = inputs
    else:
        from .apps_generate import test_one, private_cases, python_eval, apps_screen
        from exp1317_e82_lcb_upgrade import extract_python_code

        cases = private_cases()
        python_eval.smoke()
        verifier = sha256_file(python_eval.__file__)
        workers = min(int(os.environ["SLURM_CPUS_PER_TASK"]), 6)
        grades["apps"] = {}
        solutions["apps"] = {}
        for view, rows in data["apps"].items():
            items = [dict(id=r["id"], solution=extract_python_code(r["raw"])) for r in rows]
            with ThreadPoolExecutor(workers) as pool:
                records = list(pool.map(test_one, zip(items, cases, strict=True)))
            grades["apps"][view] = records
            solutions["apps"][view] = [u["solution"] for u in items]
            print("verified", view, len(records), sum(r["stable"] for r in records))
    for t, views_ in grades.items():
        for view, r in views_.items():
            assert [s["id"] for s in r] == [z["id"] for z in data[t][view]]
            metrics = (
                ("strict", "pass", "replay", "visible", "stable", "full_prefix", "prefix_disagreement")
                if mode == "python"
                else ("success", "strict", "valid")
            )
            totals[f"{t}_{view}"] = dict(
                counts={k: int(sum(z[k] for z in r)) for k in metrics},
                status=dict(Counter(z["status"] for z in r)),
            )
    receipt = dict(
        verified=True,
        config=cfg,
        jobs=jobs,
        verifier=os.environ["SLURM_JOB_ID"],
        engine=verifier,
        screen=sha256_file(apps_screen.__file__) if mode == "python" else None,
        manifest=sha256_file(root / "complete.json"),
        grades=save_json(root / "grades.json", grades, overwrite=True),
        text_hash=save_json(root / "solutions.json", solutions, overwrite=True, privacy_check=False),
        totals=totals,
        costs=costs,
    )
    save_json(root / "checked.json", receipt, overwrite=True)
    save_json(REPORT / "crossover" / "checks" / (root.name + ".json"), receipt, overwrite=True)
    print(root.name, totals)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("generate", "probe", "check"))
    p.add_argument("mode", choices=SPLITS)
    p.add_argument("reader", choices=MODELS)
    p.add_argument("arm", choices=ARMS)
    p.add_argument("rep", type=int, choices=(1, 2, 3))
    args = vars(p.parse_args())
    phase = args.pop("phase")
    if phase == "check":
        check(**args)
    else:
        run(**args, probe=phase == "probe")
