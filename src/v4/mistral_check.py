"""Sensitivity of exact prompt and label sequences to the tokenizer regex."""

import argparse
from tiebench import hx, load_json, model_path, save_json, sha256_file
from . import REPORT, opposition as o


def differences(first, second):
    assert len(first) == len(second) > 0
    return dict(
        n=len(first),
        changed=sum(a != b for a, b in zip(first, second, strict=True)),
        original_tokens=sum(map(len, first)),
        fixed_tokens=sum(map(len, second)),
        original=hx([hx(q) for q in first]),
        fixed=hx([hx(q) for q in second]),
    )


def compare(mode):
    import transformers, tokenizers
    from transformers import AutoTokenizer

    reader = "ms24"
    a, b = [
        AutoTokenizer.from_pretrained(model_path(reader), local_files_only=True, **cfg)
        for cfg in ({}, {"fix_mistral_regex": True})
    ]
    assert a.eos_token_id == b.eos_token_id
    train = {}
    for s in o.SEEDS:
        path, cfg = o.station(mode, reader, "oppF", s)
        x, old = o.training(cfg, a)
        y, new = o.prepare(cfg, b)
        assert len(x) == len(y)
        train[str(s)] = dict(
            prompt=differences([z[0] for z in x], [z[0] for z in y]),
            target=differences([z[1] for z in x], [z[1] for z in y]),
            loss=differences([z[2] for z in x], [z[2] for z in y]),
            contract_old=hx(old),
            contract_new=hx(new),
        )
    evals = {}
    path, cfg = o.station(mode, reader, "oppF", o.SEEDS[0])
    done = load_json(path / "checked.json")
    assert done["config"] == cfg
    for t in o.SPLITS[mode]:
        p = o.sample_bank(t)
        evals[t] = {}
        for v, m in o.prompts(t, p):
            first, second = [[o.encode(tok, reader, q) for q in m] for tok in (a, b)]
            rec = differences(first, second)
            assert rec["original"] == done["costs"][t][v]["tokens"]
            evals[t][v] = rec
            print(t, v, rec["changed"], "of", rec["n"])
    return dict(
        program=sha256_file(__file__),
        transformers=transformers.__version__,
        tokenizers=tokenizers.__version__,
        identity=cfg["identity"],
        mode=mode,
        enrollment=sha256_file(o.ENROLL),
        initial=sha256_file(path / "checked.json"),
        train=train,
        prompts=evals,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=o.SPLITS)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    data = compare(args.mode)
    output = REPORT / "opposition" / ("regex_" + args.mode + ".json")
    if not args.check:
        save_json(output, data)
    assert load_json(output) == data
