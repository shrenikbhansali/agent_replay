"""Compact, greedy numeric MATH solutions for evaluating a four-way selector.

Keep development prompts, per-item labels, and model completions off git.
"""

import argparse
import tempfile
import time

from tiebench import hx, git_head_sha, model_path, load_json, save_json, sha256_file
from . import RUN, REPORT
from .math_data import load, boxed, numeric, PANEL

MODELS = ("gr8", "o37", "qwen3", "phi14", "q314", "ms24", "o332", "gemma412")
FOLDER = RUN / "math"
CAP = 512
QUESTION = r"""Solve the following mathematics problem. Give a concise derivation (at most 180 words), then write just the final numerical value inside \boxed{}. Express a rational number as an integer or a simple fraction. Include no units inside the box."""


def make_inputs(r):
    return [{"role": "user", "content": f"{QUESTION}\n\n{r['question']}"}]


def load_model(key):
    import torch

    if key == "gemma412":
        from transformers import Gemma4UnifiedForConditionalGeneration as Auto, AutoTokenizer

        torch.backends.cuda.enable_cudnn_sdp(False)
    else:
        from transformers import AutoModelForCausalLM as Auto, AutoTokenizer
    path = str(model_path(key))
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    if key == "gemma412":
        assert tok.convert_tokens_to_ids("<turn|>") == 106
        tok.eos_token = "<turn|>"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = Auto.from_pretrained(
        path,
        device_map={"": 0},
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        use_safetensors=True,
    ).eval()
    return model, tok


def run(key):
    import torch

    folder = FOLDER / key
    if (folder / "complete.json").is_file():
        return
    rows = load()
    t = time.time()
    model, tok = load_model(key)
    bs = {"ms24": 12, "o332": 8, "phi14": 20, "q314": 20, "gemma412": 16}.get(key, 32)
    opts = dict(add_generation_prompt=True, tokenize=False)
    if key in ("gemma412", "q314", "qwen3"):
        opts["enable_thinking"] = False
    texts = [tok.apply_chat_template(make_inputs(r), **opts) for r in rows]
    cfg = dict(
        model=key,
        cap=CAP,
        batch=bs,
        panel=sha256_file(PANEL),
        prompt_digest=hx(texts),
        config=sha256_file(model_path(key) / "config.json"),
        eos=tok.eos_token_id,
    )
    shards = {}
    print("start", cfg)
    with torch.inference_mode():
        for i in range(0, len(rows), bs):
            path = folder / f"part_{i:04d}.json"
            if path.exists():
                assert load_json(path)["cfg"] == cfg
            else:
                batch = tok(
                    texts[i : i + bs], return_tensors="pt", add_special_tokens=False, padding=True
                ).to(model.device)
                width = batch["input_ids"].shape[1]
                assert width < 2048
                ids = model.generate(
                    **batch,
                    use_cache=True,
                    max_new_tokens=CAP,
                    do_sample=False,
                    eos_token_id=tok.eos_token_id,
                    pad_token_id=tok.pad_token_id,
                )[:, width:].tolist()
                out = []
                for r, toks, mask in zip(
                    rows[i : i + bs], ids, batch["attention_mask"].tolist(), strict=True
                ):
                    stop = tok.eos_token_id in toks
                    n = toks.index(tok.eos_token_id) + 1 if stop else len(toks)
                    text = tok.decode(toks[:n], skip_special_tokens=True).strip()
                    out.append(
                        dict(
                            id=r["id"], solution=text, in_tokens=sum(mask), new_tokens=n, finished=stop
                        )
                    )
                save_json(
                    path,
                    dict(
                        cfg=cfg, records=out, device=torch.cuda.get_device_name(), head=git_head_sha()
                    ),
                    privacy_check=False,
                )
            shards[path.name] = sha256_file(path)
            print(len(shards), "elapsed", round(time.time() - t))
    save_json(folder / "complete.json", dict(parts=shards, cfg=cfg))


def check(key):
    rows = load()
    folder = FOLDER / key
    manifest = load_json(folder / "complete.json")
    cfg = manifest["cfg"]
    assert (key, CAP, sha256_file(PANEL)) == (cfg["model"], cfg["cap"], cfg["panel"])
    outs = []
    for name, digest in sorted(manifest["parts"].items()):
        assert name == f"part_{len(outs):04d}.json"
        path = folder / name
        assert sha256_file(path) == digest
        part = load_json(path)
        assert part["cfg"] == cfg
        outs += part["records"]
    checks = []
    for r, v in zip(rows, outs, strict=True):
        assert r["id"] == v["id"]
        pred = numeric(boxed(v["solution"]))
        checks.append(
            dict(
                id=r["id"],
                answer=pred,
                ok=int(pred == r["gold"]),
                valid=pred is not None,
                capped=not v["finished"],
                in_tokens=v["in_tokens"],
                new_tokens=v["new_tokens"],
            )
        )
    digest = save_json(folder / "scores.json", checks, overwrite=True, privacy_check=False)
    stats = {
        k: sum(x[k] for x in checks[:160]) for k in ["ok", "valid", "capped", "in_tokens", "new_tokens"]
    }
    print("checked", key, "calibration only", stats)
    save_json(
        REPORT / "math" / f"{key}.json",
        dict(
            cfg=cfg,
            n=len(checks),
            calibration=stats,
            scored=digest,
            recovered=sha256_file(folder / "complete.json"),
        ),
        overwrite=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("solver", choices=MODELS)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        if not a.check:
            if a.solver == "gemma412":
                from .gemma import install_wheels

                install_wheels(tmp)
            run(a.solver)
        check(a.solver)
