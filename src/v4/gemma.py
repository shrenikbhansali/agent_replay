"""Gemma 4 12B development candidates using the locally pinned v5 runtime overlay."""

import sys, tempfile, time, zipfile
from . import ARCHIVE, NEW, ORAL
from tiebench import sha256_file, load_json, model_path, save_json


def install_wheels(tmp):
    pkg = ARCHIVE / ".bench/ax1158"
    lines = (pkg / "SHA256SUMS").read_text().splitlines()
    assert len(lines) == 8
    for line in lines:
        digest, name = line.split()
        assert "/" not in name and digest == sha256_file(pkg / name)
        with zipfile.ZipFile(pkg / name) as wheel:
            wheel.extractall(tmp)
    sys.path.insert(0, tmp)


def draft(task):
    import torch
    from transformers import Gemma4UnifiedForConditionalGeneration, AutoTokenizer
    import exp1319_e91_tabmwp_v2 as math
    import exp1320_e81_bird_sameslot as sql

    torch.backends.cuda.enable_cudnn_sdp(False)
    if task == "tab":
        folder = "e91_tabmwp_v2"
        items = math._load_split_items("dev")
        views = [math._render_unaided(r) for r in items]
        cap, split = 256, "dev"
    elif task == "bird":
        folder = "e81_bird_sameslot"
        items = load_json(ORAL / "e23_c2/sql_test_qs.json")
        schemas = load_json(ORAL / "e23_c2/sql_schemas.json")
        views = [
            sql._render_unaided_prompt(schemas[r["db_id"]], r["db_id"], r["question"], r["evidence"])
            for r in items
        ]
        cap, split = 224, "test"
    else:
        raise ValueError(task)
    out = NEW / folder / f"draft_gemma412_{split}.json"
    assert not out.exists()
    model_dir = str(model_path("gemma412"))
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    assert tok.convert_tokens_to_ids("<turn|>") == 106
    tok.eos_token = "<turn|>"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = Gemma4UnifiedForConditionalGeneration.from_pretrained(
        model_dir,
        local_files_only=True,
        dtype=torch.bfloat16,
        use_safetensors=True,
        attn_implementation="sdpa",
        device_map={"": 0},
    ).eval()
    prompts = [
        tok.apply_chat_template(v, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        for v in views
    ]
    t = time.time()
    rows = []
    bs = 16
    with torch.inference_mode():
        for s in range(0, len(prompts), bs):
            enc = tok(
                prompts[s : s + bs],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=1280,
                add_special_tokens=False,
            ).to(model.device)
            out_ids = model.generate(
                **enc,
                max_new_tokens=cap,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=106,
            )
            for r, string in zip(
                items[s : s + bs],
                tok.batch_decode(out_ids[:, enc.input_ids.shape[1] :], skip_special_tokens=True),
                strict=True,
            ):
                g = string.strip()
                if task == "tab":
                    rows.append(
                        dict(
                            id=r["id"],
                            text=g,
                            pred_num=math.parse_number(g),
                            ok=bool(math.num_matches(g, r["gold"])),
                            char_len=len(g),
                        )
                    )
                else:
                    text = sql.extract_sql_clean(g)
                    ex, ok, _ = sql.sql_matches(
                        ORAL / "bird/dbs" / (r["db_id"] + ".sqlite"), text, r["gold_sql"]
                    )
                    rows.append(
                        dict(id=r["id"], db_id=r["db_id"], sql=text, exec_ok=int(ex), ok=int(ok))
                    )
            if s % (10 * bs) == 0:
                print(task, len(rows), time.time() - t)
    digest = save_json(out, rows, privacy_check=False)
    meta = dict(
        n=len(rows),
        solver="gemma412",
        split=split,
        draft_sha256=digest,
        gen_secs=round(time.time() - t, 2),
        acc_pct=100 * sum(r["ok"] for r in rows) / len(rows),
    )
    save_json(out.with_name(out.stem + "_summary.json"), meta)
    print("done", meta)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        install_wheels(tmp)
        draft(sys.argv[1])
