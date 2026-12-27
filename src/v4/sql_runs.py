"""Run public SQL transfer on frozen v3 readers or generate new solver banks.

This task always separates GPU decoding and read-only CPU execution. The
official test sets are never opened. The common inputs were enrolled in 1209.
"""

import argparse
from collections import Counter
import time
from tiebench import load_json, save_json, sha256_file, hx, git_head_sha
from . import REPORT, RUN
from .forecast import SEED, prior_run, MODELS
from .published import PATH, RELEASE, SIZES, public
from .transport import FILE, PAIR

DIGEST = "dfcb1a77e7e064fa3cfc881c5dbc52b3356ab5a9a29507d6406b296c3a09911f"
SYS = (
    "Write one SQLite SELECT query to answer a question using the supplied database schema. "
    "Use the actual table and column names. Return only SQL without Markdown or explanation."
)
ADDITIONS = ("phi14", "ms24", "q314", "o332", "q257", "gr8")
TAG = "transport"


def setup(args):
    assert sha256_file(FILE) == DIGEST
    spec = load_json(FILE)
    solver = args.arm == "draft"
    assert args.rep == 1 or args.arm not in ("draft", "base")
    run = dict(
        reader=args.reader,
        arm=args.arm,
        rep=args.rep,
        forecast=DIGEST,
        cap=256 if solver else 224,
        public=sha256_file(PATH / "public.json"),
    )
    adapter = None
    if solver:
        assert args.reader in ADDITIONS
        root = RELEASE / args.reader
    else:
        assert args.reader in MODELS
        seed = SEED["bird"] + args.rep - 1
        name = f"{args.reader}_{args.arm}"
        source = spec["runs"][name][str(seed)]["source"]
        if args.arm != "base":
            adapter = prior_run("bird", args.reader, args.arm, seed)[1]
            run["adapter"] = sha256_file(adapter / "adapter_model.safetensors")
            assert run["adapter"] == source["adapter"]
        root = RUN / TAG / f"{name}_{seed}"
    for t in SIZES:
        assert run["public"] == spec["public"][t]["public.json"]
        assert sha256_file(PATH / "proposals.json") == spec["public"][t]["proposals.json"]
    return run, root, adapter


def build(task, run):
    from exp1307_nonpos_and_dose import render_sql_prompt

    data = public(task)
    cat = data["catalog"]
    problem = data["goals"]
    if run["arm"] == "draft":

        def msgs(r):
            text = (
                "Database schema\n"
                + cat[r["db"]]
                + "\n\nQuestion\n"
                + r["q"]
                + "\n\nReturn only the final query."
            )
            return [dict(role="system", content=SYS), dict(role="user", content=text)]

        yield "draft", [msgs(r) for r in problem]
    else:
        prop = load_json(PATH / "proposals.json")
        for m in PAIR[:2]:
            for s in range(2):
                names = [PAIR[2]] * 2
                names[s] = m
                prompts = []
                for i, r in enumerate(problem):
                    question, _, evidence = r["q"].partition("\nEvidence\n")
                    pair = [prop[k][task][i] for k in names]
                    prompts.append(render_sql_prompt(cat[r["db"]], r["db"], question, evidence, *pair))
                yield f"{m}_{s}", prompts


def run_gpu(args):
    from .math_generate import load_model
    import torch
    from peft import PeftModel

    cfg, root, adapter = setup(args)
    if (root / "complete.json").exists():
        print("already generated", root)
        return
    key = cfg["reader"]
    t0 = time.monotonic()
    model, tok = load_model(key)
    if adapter is not None:
        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False)
    model.eval()
    bs = {"o332": 8, "ms24": 12, "q314": 20, "phi14": 20}.get(key, 32)
    budget = 24000 if bs >= 20 else 14500
    opts = dict(tokenize=False, add_generation_prompt=True)
    if key in ("qwen3", "q314"):
        opts.update(enable_thinking=False)
    print("start", cfg, "batch", bs)
    files = {}
    with torch.inference_mode():
        for task in SIZES:
            for view, msgs in build(task, cfg):
                name = f"{task}_{view}"
                file = root / (name + ".json")
                texts = [tok.apply_chat_template(m, **opts) for m in msgs]
                hdr = dict(cfg=cfg, name=name, prompt_digest=hx(texts), batch=bs, budget=budget)
                if not file.exists():
                    lens = list(map(len, tok(texts, add_special_tokens=False)["input_ids"]))
                    assert max(lens) <= 8192
                    order = sorted(range(len(texts)), key=lambda i: -lens[i])
                    outs = [None] * len(texts)
                    start = time.monotonic()
                    i = 0
                    while i < len(texts):
                        count = min(bs, max(1, budget // lens[order[i]]))
                        batch = order[i : i + count]
                        enc = tok(
                            [texts[k] for k in batch],
                            return_tensors="pt",
                            padding=True,
                            add_special_tokens=False,
                        ).to(model.device)
                        ids = model.generate(
                            **enc,
                            max_new_tokens=cfg["cap"],
                            do_sample=False,
                            use_cache=True,
                            eos_token_id=tok.eos_token_id,
                            pad_token_id=tok.pad_token_id,
                        )[:, enc.input_ids.shape[1] :].tolist()
                        for k, row in zip(batch, ids, strict=True):
                            end = tok.eos_token_id in row
                            n = row.index(tok.eos_token_id) + 1 if end else len(row)
                            raw = tok.decode(row[: n - int(end)], skip_special_tokens=True).strip()
                            outs[k] = dict(text=raw, ended=end, n_in=lens[k], n_out=n)
                        i += len(batch)
                        if i == len(batch) or i % 256 < len(batch):
                            print(name, i, "s", round(time.monotonic() - start))
                    assert all(outs)
                    save_json(
                        file,
                        dict(
                            header=hdr,
                            rows=outs,
                            seconds=time.monotonic() - start,
                            head=git_head_sha(),
                            device=torch.cuda.get_device_name(),
                        ),
                        privacy_check=False,
                    )
                else:
                    assert load_json(file)["header"] == hdr
                files[name] = sha256_file(file)
                print("saved", name, "s", round(time.monotonic() - t0))
    save_json(root / "complete.json", dict(cfg=cfg, files=files))


def transfer_cpu(args):
    cfg, root, _ = setup(args)
    # Import the original enrolled executor and its read-only paths.
    from .sql_recheck import reference
    from exp1306_c2_conditional import extract_sql_clean

    e, clock, audit = reference()
    recheck = load_json(REPORT / "published_regrade.json")
    assert recheck["verified"] and recheck["clock"] == clock.EPOCH
    assert recheck["archive"] == sha256_file(PATH / "clock_audit.json")
    stamp = load_json(root / "complete.json")
    assert stamp["cfg"] == cfg
    digest = sha256_file(root / "complete.json")

    def read(task, v):
        name = f"{task}_{v}"
        item = root / (name + ".json")
        assert sha256_file(item) == stamp["files"][name]
        data = load_json(item)
        assert data["header"]["cfg"] == cfg and data["header"]["name"] == name
        assert len(data["rows"]) == SIZES[task][0]
        return data["rows"]

    solver = args.arm == "draft"
    views = ["draft"] if solver else [f"{m}_{s}" for m in PAIR[:2] for s in range(2)]
    assert set(stamp["files"]) == {f"{t}_{v}" for t in SIZES for v in views}
    outputs = {}
    grades = {}
    summary = {}
    for task in SIZES:
        data = {v: read(task, v) for v in views}
        inputs = {
            v: [e.guard.stripped(r["text"]) if r["ended"] else None for r in rows]
            for v, rows in data.items()
        }
        if not solver:
            inputs.update(
                {v + "_clean": [extract_sql_clean(r["text"]) for r in rows] for v, rows in data.items()}
            )
        with clock.frozen():
            scores = e.grade(task, inputs)
        if solver:
            outputs[task] = [text or "[no complete query]" for text in inputs["draft"]]
            grades[task] = scores["draft"]
        else:
            grades[task] = scores
        summary[task] = {}
        for v, results in scores.items():
            rows = data[v.removesuffix("_clean")]
            summary[task][v] = dict(
                n=len(rows),
                correct=sum(r["success"] for r in results),
                strict=sum(r["strict"] for r in results),
                status=dict(Counter(r["status"] for r in results)),
                inputs=sum(r["n_in"] for r in rows),
                generated=sum(r["n_out"] for r in rows),
                capped=sum(not r["ended"] for r in rows),
            )
            print(task, v, summary[task][v])
    details = dict(
        verified=True,
        model=cfg["reader"],
        config=cfg,
        manifest=digest,
        public=cfg["public"],
        clock=clock.EPOCH,
        grades=save_json(root / "grades.json", grades, overwrite=True),
        summary=summary,
        grading=sha256_file(e.__file__),
    )
    if solver:
        details["proposals"] = save_json(
            root / "proposals.json", outputs, privacy_check=False, overwrite=True
        )
    save_json(root / "checked.json", details, overwrite=True)
    save_json(REPORT / ("published" if solver else TAG) / f"{root.name}.json", details, overwrite=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("generate", "check"))
    p.add_argument("reader")
    p.add_argument("arm", choices=("draft", "base", "first", "last", "equal"))
    p.add_argument("rep", type=int, choices=(1, 2, 3), default=1, nargs="?")
    args = p.parse_args()
    (run_gpu if args.phase == "generate" else transfer_cpu)(args)
