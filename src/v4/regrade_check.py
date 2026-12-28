"""Second encoding path for InternLM2, using no Transformers tokenizer."""

from argparse import ArgumentParser
import json
import re
import numpy as np
from tiebench import save_json, load_json
from . import regrade_inputs as d, regrade_pin as pin


def check(task, write):
    import sentencepiece as spm

    data = pin.LOCAL
    info = json.loads((data / "tokenizer_config.json").read_bytes())
    vocab = {v["content"]: int(k) for k, v in info["added_tokens_decoder"].items()}
    pattern = "(" + "|".join(map(re.escape, sorted(vocab, key=len, reverse=True))) + ")"
    sp = spm.SentencePieceProcessor(model_file=str(data / "tokenizer.model"))

    def encode(prompt):
        tokens = []
        for s in re.split(pattern, prompt):
            if s in vocab:
                tokens.append(vocab[s])
            elif s:
                tokens.extend(sp.encode(s))
        assert tokens[0] == 1
        out = tokens[:4095]
        if out[-1] != 92527:
            out.append(92527)
        return out

    docs, ref = d.entries(task)
    report = {}
    for style in d.STYLES:
        inputs = d.load(task, style)
        assert np.array_equal(ref, inputs["ref"])
        differences = 0
        for i, (q, a) in enumerate(docs):
            context = (
                "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
                if style == "context"
                else ""
            )
            p = f"<s>{context}<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n{a}<|im_end|>\n<|reward|>"
            ids = encode(p)
            left, right = inputs["offset"][i : i + 2]
            differences += int(not np.array_equal(inputs["tokens"][left:right], ids))
        print(task, style, "differences", differences, "of", len(docs), flush=True)
        report[style] = dict(
            texts=len(docs), mismatches=differences, tokens=len(inputs["tokens"])
        )
    result = dict(
        styles=report,
        data=pin.sha(d.OUTPUT / "inputs" / (task + ".json")),
        routine=pin.sha(__file__),
        version=spm.__version__,
    )
    path = d.OUTPUT / "check_ids" / (task + ".json")
    if write and not path.is_file():
        save_json(path, result)
    assert result == load_json(path)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("tasks", nargs="+", choices=d.TASKS)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    for task in a.tasks:
        check(task, not a.check)
