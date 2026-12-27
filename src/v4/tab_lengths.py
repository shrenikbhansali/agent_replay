"""Reconstruct prompt sizes of the unrestricted TabMWP development checks."""

from itertools import product
from tiebench import model_path, save_json, sha256_file, hx
from exp1319_e91_tabmwp_v2 import _render_sd, _render_unaided
from . import REPORT
from .banks import load_panel


def main():
    from transformers import AutoTokenizer
    import transformers, tokenizers

    data = load_panel("tab", models=("phi14", "gr8"))
    order = ("phi14", "gr8")
    out = {}
    for name in ("qwen3", "o37"):
        path = model_path(name)
        tok = AutoTokenizer.from_pretrained(path, local_files_only=True, padding_side="left")
        kwargs = {"tokenize": False, "add_generation_prompt": True}
        if name == "qwen3":
            kwargs["enable_thinking"] = False
        sizes = {}
        for k, tag in product(("original", "reversed", "solo"), (False, True)):
            if k == "solo" and tag:
                continue
            names = order if k == "original" else order[::-1]
            prompts = []
            for i, r in enumerate(data.rows):
                msg = (
                    _render_unaided(r)
                    if k == "solo"
                    else _render_sd(r, data.proposals[names[0]][i], data.proposals[names[1]][i], tag)
                )
                prompts.append(tok.apply_chat_template(msg, **kwargs))
            raw = tok(prompts, add_special_tokens=False, padding=False, truncation=False)["input_ids"]
            lengths = [len(s) for s in raw]
            sizes[k + ("_tags" if tag else "")] = dict(
                n=len(raw),
                max=max(lengths),
                too_long=sum(x > 1408 for x in lengths),
                digest=hx([hx(row) for row in raw]),
            )
        out[name] = dict(
            tokenizer={
                k: sha256_file(path / k)
                for k in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")
                if (path / k).is_file()
            },
            lengths=sizes,
        )
        print(name, {k: [a["max"], a["too_long"]] for k, a in sizes.items()})
    record = dict(
        bank=data.hashes,
        transformers=transformers.__version__,
        tokenizers=tokenizers.__version__,
        readers=out,
    )
    save_json(REPORT / "overrides/tab_lengths.json", record, overwrite=True)


if __name__ == "__main__":
    main()
