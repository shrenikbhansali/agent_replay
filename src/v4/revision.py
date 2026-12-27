"""Second-turn responses with a matched first answer, no advice and two orders."""

import argparse
import os
import time

import numpy as np

from tiebench import load_json, save_json, sha256_file, git_head_sha, hx, model_path
from . import crossover as xo
from . import name_run
from . import ROOT, REPORT, RUN

PRE = "8c4563e068de579b9aa342cd6377cddf5ca32cb9ee153f8244e73fef688c93f6"
ARMS = ("first", "last")
SLOTS = ("check", "xy", "yx")
VIEWS = tuple(a + "_" + s for a in ARMS for s in SLOTS)
INTRO = (
    "Please check your answer to the same problem. Keep it if it is correct, "
    "or replace it if needed."
)


def pair(mode):
    a, _, b = xo.PY_PAIR if mode == "python" else xo.PAIR
    return a, b


def conflict(p, task, mode):
    x, y = pair(mode)
    ix = np.flatnonzero(p.ok[x] != p.ok[y]).tolist()
    assert len(p.rows) == {"apps": 800, "bird": 1534, "spider": 1034}[task]
    assert len(ix) == {"apps": len(ix), "bird": 460, "spider": 305}[task] and ix
    return ix


def dialogue(mode, solo, previous, slot, a, b):
    assert [r["role"] for r in solo] == ["system", "user"]
    assert mode in xo.SPLITS and slot in SLOTS
    assert all(isinstance(z, str) for z in (a, b, previous))
    fence = chr(96) * 3

    def quote(text):
        return text if mode == "sql" else f"{fence}python\n{text.strip()}\n{fence}"

    end = (
        "Output ONLY your final SQLite SELECT query."
        if mode == "sql"
        else f"Output ONLY your final solution in one {fence}python ... {fence} code block."
    )
    items = [INTRO]
    if slot != "check":
        for i, c in enumerate((a, b) if slot == "xy" else (b, a), 1):
            items.append(f"Candidate {i}:\n{quote(c)}")
    return [
        *solo,
        dict(role="assistant", content=previous),
        dict(role="user", content="\n\n".join([*items, end])),
    ]


def render(tok, reader, queries):
    kwargs = dict(tokenize=False, add_generation_prompt=True)
    if reader == "qwen3":
        kwargs["enable_thinking"] = False
    docs = [tok.apply_chat_template(m, **kwargs) for m in queries]
    for m, doc in zip(queries, docs, strict=True):
        if len(m) == 4:
            assert m[-2]["content"] in doc and m[-1]["content"] in doc, "Template lost history"
    return docs, tok(docs, add_special_tokens=False, padding=False, truncation=False)["input_ids"]


def roots(mode, reader, arm, rep, verify=False):
    assert arm in ARMS and reader in xo.MODELS and rep in (1, 2, 3)
    assert sha256_file(ROOT / "prereg/v4_revision.md") == PRE
    root = RUN / "revision" / f"{mode}_{reader}_{arm}_{rep}"
    starts = {}
    adapter = None
    for a in ARMS:
        base, ad, cfg = xo.station(mode, reader, a, rep, verify_adapter=verify)
        if a == arm:
            adapter = ad
        done = load_json(base / "complete.json")
        assert done["config"] == cfg
        starts[a] = sha256_file(base / "complete.json")
    assert adapter is not None
    path = model_path(reader)
    identity = {
        f: sha256_file(path / f)
        for f in ("config.json", "tokenizer_config.json", "chat_template.jinja", "tokenizer.json")
        if (path / f).is_file()
    }
    cfg = dict(
        mode=mode,
        reader=reader,
        arm=arm,
        rep=rep,
        plan=PRE,
        starts=starts,
        source=xo.DIGEST,
        model=identity,
        cap=224 if mode == "sql" else 640,
        probe=False,
        batch=32,
        budget=24000,
        limit=16384,
        program=sha256_file(__file__),
        engine=sha256_file(name_run.__file__),
        decoding=sha256_file(xo.__file__),
    )
    return root, adapter, cfg


def read_prior(cfg, task, p, tok=None):
    kind = cfg["mode"]
    assert task in xo.SPLITS[kind]
    tag = task + "_solo"
    ids = xo.ids(p)
    view, solo = next(xo.write_prompts(task, p))
    assert view == "solo"
    if tok is not None:
        docs, enc = render(tok, cfg["reader"], solo)
    prior = {}
    for a in ARMS:
        src, _, prev = xo.station(kind, cfg["reader"], a, cfg["rep"], verify_adapter=False)
        assert cfg["starts"][a] == sha256_file(src / "complete.json")
        rec = load_json(src / "complete.json")
        assert rec["config"] == prev and rec["sources"][task] == p.hashes
        file = src / (tag + ".json")
        assert rec["files"][tag] == sha256_file(file)
        result = load_json(file)
        h = result["header"]
        assert (
            h["ids"] == hx(ids) and h["proposals"] == p.hashes and h["cfg"] == prev and h["name"] == tag
        )
        if tok is not None:
            assert h["prompts"] == hx(docs) and h["tokens"] == hx([hx(t) for t in enc])
        rows = result["rows"]
        assert [r["id"] for r in rows] == ids and all(r["raw"].strip() == r["raw"] for r in rows)
        prior[a] = rows
    return solo, prior


def batches(cfg, task, p, ix, tok):
    solo, prior = read_prior(cfg, task, p, tok)
    idx = [p.rows[i]["id"] for i in ix]
    x, y = pair(cfg["mode"])
    for who in ARMS:
        for slot in SLOTS:
            examples = [
                dialogue(
                    cfg["mode"],
                    solo[i],
                    prior[who][i]["raw"],
                    slot,
                    p.proposals[x][i],
                    p.proposals[y][i],
                )
                for i in ix
            ]
            texts, enc = render(tok, cfg["reader"], examples)
            view = who + "_" + slot
            header = name_run.makeheader(cfg, task, idx, view, p, enc)
            header["transcript"] = hx(texts)
            assert 0 < max(map(len, enc)) <= cfg["limit"]
            yield view, idx, header, enc


def run(mode, reader, arm, rep):
    import torch
    from peft import PeftModel
    from .math_generate import load_model

    folder, ad, cfg = roots(mode, reader, arm, rep, True)
    if (folder / "complete.json").is_file():
        assert load_json(folder / "complete.json")["config"] == cfg
        print("Already generated", folder)
        return
    model, tok = load_model(reader)
    model = PeftModel.from_pretrained(model, str(ad), is_trainable=False).eval()
    files = {}
    for t in xo.SPLITS[mode]:
        p = xo.bank(t)
        ix = conflict(p, t, mode)
        for view, idx, header, enc in batches(cfg, t, p, ix, tok):
            label = t + "_" + view
            dst = folder / (label + ".json")
            print(label, len(idx), max(map(len, enc)), flush=True)
            if dst.is_file():
                assert load_json(dst)["header"] == header
            else:
                start = time.monotonic()
                rows = xo.infer(model, tok, idx, enc, cfg)
                rec = dict(
                    header=header,
                    job=os.environ["SLURM_JOB_ID"],
                    rows=rows,
                    gpu=torch.cuda.get_device_name(),
                    head=git_head_sha(),
                    seconds=time.monotonic() - start,
                )
                save_json(dst, rec, privacy_check=False)
            files[label] = sha256_file(dst)
    save_json(folder / "complete.json", dict(config=cfg, files=files))


def check(mode, reader, arm, rep):
    from transformers import AutoTokenizer

    folder, _, cfg = roots(mode, reader, arm, rep, True)
    tok = AutoTokenizer.from_pretrained(model_path(reader), local_files_only=True)
    receipt = load_json(folder / "complete.json")
    assert receipt["config"] == cfg
    jobs = set()
    data = {}
    files = {}
    for t in xo.SPLITS[mode]:
        p = xo.bank(t)
        ix = conflict(p, t, mode)
        views = {}
        costs = {}
        for view, idx, header, enc in batches(cfg, t, p, ix, tok):
            label = t + "_" + view
            src = folder / (label + ".json")
            files[label] = sha256_file(src)
            assert files[label] == receipt["files"][label]
            rec = load_json(src)
            assert rec["header"] == header
            jobs.add(rec["job"])
            rows = rec["rows"]
            assert [r["id"] for r in rows] == idx
            assert [r["n_in"] for r in rows] == list(map(len, enc))
            assert all(
                0 < r["n_out"] <= cfg["cap"] and (r["ended"] or r["n_out"] == cfg["cap"]) for r in rows
            )
            views[view] = rows
            costs[view] = dict(
                n=len(ix),
                gpu=rec["gpu"],
                seconds=rec["seconds"],
                tokens=header["tokens"],
                transcript=header["transcript"],
                input=sum(r["n_in"] for r in rows),
                output=sum(r["n_out"] for r in rows),
                capped=sum(not r["ended"] for r in rows),
            )
        assert tuple(views) == VIEWS
        data[t] = (p, ix, views, costs)
    verifier = os.environ["SLURM_JOB_ID"]
    assert verifier not in jobs and files == receipt["files"]
    solutions, grades, costs, totals, engine = name_run.grade_views(mode, data)
    proof = dict(
        config=cfg,
        jobs=sorted(jobs),
        verifier=verifier,
        verified=True,
        engine=engine,
        costs=costs,
        totals=totals,
        manifest=sha256_file(folder / "complete.json"),
        grades=save_json(folder / "grades.json", grades, overwrite=True),
        text_hash=save_json(folder / "solutions.json", solutions, privacy_check=False, overwrite=True),
    )
    save_json(folder / "checked.json", proof, overwrite=True)
    save_json(REPORT / "revision" / "checks" / (folder.name + ".json"), proof, overwrite=True)
    print(folder.name, proof["grades"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["run", "check"])
    p.add_argument("mode", choices=xo.SPLITS)
    p.add_argument("reader", choices=xo.MODELS)
    p.add_argument("arm", choices=ARMS)
    p.add_argument("rep", type=int, choices=[1, 2, 3])
    args = vars(p.parse_args())
    (run if args.pop("phase") == "run" else check)(**args)
