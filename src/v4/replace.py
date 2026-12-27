"""Run the forecast panel on frozen v3 adapters. Keep raw generations local."""

import argparse
import time

from tiebench import load_json, save_json, sha256_file, git_head_sha, model_path
from exp1306_c2_conditional import sql_matches, extract_sql_clean
from exp1307_nonpos_and_dose import render_sql_prompt
from exp1319_e91_tabmwp_v2 import _render_sd, num_matches, is_echo
from . import ORAL, RUN
from .banks import load_panel
from .forecast import OLD, ALTS, SEED, LOCK, prior_run, prior_scores

LOCK_SHA = "ee270631410920f527ce1f818404d3d5a8e4e6f9cad86b01d8b56e3ed5c90104"


def grade(task, row, out):
    if task == "bird":
        sql = extract_sql_clean(out)
        ok, correct, _ = sql_matches(
            ORAL / "bird/dbs" / (row["db_id"] + ".sqlite"), sql, row["gold_sql"]
        )
        return dict(correct=int(correct), exec_ok=int(ok)), sql
    text = out.strip()
    return dict(correct=int(num_matches(text, row["gold"])), echo=int(is_echo(text, row))), text


def prompts(task, p, models):
    schemas = load_json(ORAL / "e23_c2/sql_schemas.json") if task == "bird" else None
    for i, row in enumerate(p.rows):
        left, right = [p.proposals[k][i] for k in models]
        if task == "bird":
            yield render_sql_prompt(
                schemas[row["db_id"]], row["db_id"], row["question"], row["evidence"], left, right
            )
        else:
            yield _render_sd(row, left, right, False)


def inputs(task, reader, arm, seed):
    assert sha256_file(LOCK) == LOCK_SHA
    spec = load_json(LOCK)[task]
    lock = spec["readers"][reader + "_" + arm][str(seed)]
    p = load_panel(task, models=OLD[task] + ALTS[task])
    assert p.hashes == spec["hashes"] and spec["n"] == len(p.rows)
    _, adir = prior_run(task, reader, arm, seed)
    old, meta = prior_scores(p, task, reader, arm, seed)
    assert old.sum(axis=1).tolist() == lock["prior_n_correct"]
    if arm != "base":
        meta["adapter"] = sha256_file(adir / "adapter_model.safetensors")
    assert meta == lock["meta"]
    return p, adir, old


def run(task, reader, arm, rep, role):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    started = time.monotonic()
    seed = SEED[task] + rep - 1
    p, adir, old = inputs(task, reader, arm, seed)
    partner = OLD[task][1 - role]
    directory = RUN / "generative" / f"{task}_{reader}_{arm}_{seed}" / f"role{role}"
    if (directory / "checked.json").exists():
        print("Already verified", directory)
        return
    if (directory / "complete.json").exists():
        print("Already generated", directory)
        return
    path = str(model_path(reader))
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        path,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
        local_files_only=True,
    )
    if arm != "base":
        model = PeftModel.from_pretrained(model, str(adir), is_trainable=False)
    model.config.use_cache = True
    model.eval()
    max_in, cap = (1664, 224) if task == "bird" else (1408, 256)
    chat = {"tokenize": False, "add_generation_prompt": True}
    if reader == "qwen3":
        chat["enable_thinking"] = False
    bs = 16
    records = {}
    for name in ALTS[task]:
        for slot in range(2):
            key = f"{name}_{slot}"
            path = directory / (key + ".json")
            models = [partner, partner]
            models[slot] = name
            meta = dict(
                reader=reader,
                arm=arm,
                task=task,
                seed=seed,
                role=role,
                slot=slot,
                models=models,
                locked=LOCK_SHA,
                bs=bs,
                max_in=max_in,
                cap=cap,
            )
            if path.exists():
                part = load_json(path)
                assert part["meta"] == meta and len(part["rows"]) == len(p.rows)
            else:
                t0 = time.monotonic()
                ps = [tok.apply_chat_template(v, **chat) for v in prompts(task, p, models)]
                lengths = [len(tok.encode(s, add_special_tokens=False)) for s in ps]
                outputs = []
                with torch.inference_mode():
                    for i in range(0, len(ps), bs):
                        enc = tok(
                            ps[i : i + bs],
                            return_tensors="pt",
                            truncation=True,
                            max_length=max_in,
                            padding=True,
                            add_special_tokens=False,
                        ).to(model.device)
                        ids = model.generate(
                            **enc,
                            max_new_tokens=cap,
                            do_sample=False,
                            pad_token_id=tok.pad_token_id,
                            eos_token_id=tok.eos_token_id,
                        )
                        seqs = ids[:, enc.input_ids.size(1) :]
                        for seq in seqs.tolist():
                            n = seq.index(tok.eos_token_id) + 1 if tok.eos_token_id in seq else len(seq)
                            outputs.append((tok.decode(seq, skip_special_tokens=True), n))
                        if i == 0:
                            print(key, "first batch, seconds", round(time.monotonic() - t0, 1))
                rows = []
                for r, length, (text, n_tok) in zip(p.rows, lengths, outputs, strict=True):
                    flags, _ = grade(task, r, text)
                    rows.append(
                        dict(
                            id=r["id"],
                            raw=text,
                            tokens=n_tok,
                            in_tokens=length,
                            truncated=length > max_in,
                            **flags,
                        )
                    )
                part = dict(
                    meta=meta,
                    rows=rows,
                    head=git_head_sha(),
                    seconds=time.monotonic() - t0,
                    device=torch.cuda.get_device_name(),
                )
                save_json(path, part, privacy_check=False)
            records[key] = sha256_file(path)
            print(
                "result",
                key,
                "correct",
                sum(x["correct"] for x in part["rows"]),
                "n",
                len(p.rows),
                "elapsed",
                round(time.monotonic() - started),
            )
    save_json(directory / "complete.json", dict(digests=records, locked=LOCK_SHA), overwrite=False)


def check(task, reader, arm, rep, role):
    seed = SEED[task] + rep - 1
    p, adir, old = inputs(task, reader, arm, seed)
    directory = RUN / "generative" / f"{task}_{reader}_{arm}_{seed}" / f"role{role}"
    complete = load_json(directory / "complete.json")
    assert complete["locked"] == LOCK_SHA
    expected = {f"{m}_{s}" for m in ALTS[task] for s in range(2)}
    assert set(complete["digests"]) == expected
    scores = {}
    for key, digest in complete["digests"].items():
        file = directory / (key + ".json")
        assert sha256_file(file) == digest
        part = load_json(file)
        src, sl = key.rsplit("_", 1)
        pair = [OLD[task][1 - role]] * 2
        pair[int(sl)] = src
        spec = part["meta"]
        assert (task, reader, arm, seed, role, pair, LOCK_SHA) == tuple(
            spec[x] for x in ("task", "reader", "arm", "seed", "role", "models", "locked")
        )
        graded = []
        for i, (r, response) in enumerate(zip(p.rows, part["rows"], strict=True)):
            assert r["id"] == response["id"]
            flags, text = grade(task, r, response["raw"])
            assert all(response[k] == v for k, v in flags.items()), (key, i, flags)
            norm = lambda t: " ".join(t.split())
            copy = [int(bool(text) and norm(text) == norm(p.proposals[m][i])) for m in pair]
            graded.append([flags["correct"], *copy, response["tokens"], int(response["truncated"])])
        scores[key] = graded
    digest = save_json(directory / "scores.json", scores, overwrite=True)
    save_json(
        directory / "checked.json",
        dict(
            verified=True,
            scores=digest,
            manifest=sha256_file(directory / "complete.json"),
            n=len(p.rows),
            columns=["pass", "copy0", "copy1", "tokens", "truncated"],
        ),
        overwrite=True,
    )
    print("verified", directory, digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["run", "check"])
    parser.add_argument("task", choices=OLD)
    parser.add_argument("reader")
    parser.add_argument("arm")
    parser.add_argument("rep", type=int, choices=[1, 2, 3])
    parser.add_argument("role", type=int, choices=[0, 1])
    args = vars(parser.parse_args())
    (run if args.pop("mode") == "run" else check)(**args)
