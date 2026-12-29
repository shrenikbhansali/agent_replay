"""Compare exact rendered input IDs in every arithmetic role of Mistral Small."""

from argparse import ArgumentParser
from tiebench import hx, load_json, save_json, model_path, sha256_file
from . import REPORT, equation_bank as eq, chooser as j, logged_data as w
from .mistral_check import differences

OUT = REPORT / "chooser" / "mistral_regex.json"
DAY = '"2026-12-29"'


def tok(fix, date):
    from transformers import AutoTokenizer

    opts = {"fix_mistral_regex": True} if fix else {}
    t = AutoTokenizer.from_pretrained(model_path("ms24"), local_files_only=True, **opts)
    if date:
        call = 'strftime_now("%Y-%m-%d")'
        assert t.chat_template.count(call) == 1
        t.chat_template = t.chat_template.replace(call, DAY)
    return t


def compare(verify):
    import transformers
    import tokenizers
    import numpy as np

    def proposals(fix):
        t = eq.prep(tok(fix, False), "ms24")
        _, x, rec = eq.contract("test", "ms24", t)
        if not fix:
            assert rec == load_json(eq.OUT / "enrollment.json")["inputs"]["ms24_test"]
        return x

    def judge(fix):
        t = tok(fix, True)
        p = [
            j.prompt(q, x, y, k)
            for _, q, a, b in j.items()
            for k in range(2)
            for x, y in ((a, b), (b, a))
        ]
        messages = [
            t.apply_chat_template(
                [dict(role="user", content=v)],
                tokenize=False,
                **j.oi.chat_options("ms24"),
            )
            for v in p
        ]

        def encode(v):
            return t(
                v,
                add_special_tokens=False,
                return_token_type_ids=False,
                return_attention_mask=False,
            )["input_ids"]

        x = encode(messages)
        f, z = j.paths("ms24")
        rec = load_json(z)
        assert hx(messages) == rec["chat"]
        if not fix:
            with np.load(f, allow_pickle=False) as arrays:
                assert j.digest(arrays) == rec["input_hash"]
                assert [i for row in x for i in row] == arrays["tokens"].tolist()
                assert [0] + np.cumsum([len(row) for row in x]).tolist() == arrays[
                    "offset"
                ].tolist()
        for i, char in zip(rec["letters"], "AB", strict=True):
            e = encode([u + char for u in messages])
            assert all(y + [i] == z for y, z in zip(x, e, strict=True))
        return x

    def writer(fix):
        t = tok(fix, True)
        rows, views, _, _ = w.read("ms24", w.SEEDS[0])
        x = [
            w.d.p.v.encode(t, "ms24", w.d.p.display(q, x, y, "choose"))
            for _, q, a, b, *_ in rows
            for x, y in ((a, b), (b, a))
        ]
        if not fix:
            assert x == [e for _, pair in views for e in pair]
        return x

    data = dict(
        transformers=transformers.__version__,
        tokenizers=tokenizers.__version__,
        source=sha256_file(__file__),
        inputs=[
            sha256_file(path)
            for path in [eq.OUT / "enrollment.json", j.paths("ms24")[1], w.STAMP]
        ],
    )
    for key, fn in (("solver", proposals), ("judge", judge), ("writer", writer)):
        data[key] = differences(fn(False), fn(True))
        print(key, data[key], flush=True)
    if not verify and not OUT.exists():
        save_json(OUT, data)
    assert load_json(OUT) == data


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("--verify", action="store_true")
    compare(**vars(cli.parse_args()))
