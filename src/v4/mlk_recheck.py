"""Display each numerical discrepancy between a likelihood checker and a fresh read."""

import argparse
from . import mode_measure as m, mode_run as d
from tiebench import load_json, model_path
from transformers import AutoTokenizer


def diff(a, b, key):
    if a == b:
        return
    if isinstance(a, dict) and isinstance(b, dict):
        assert a.keys() == b.keys()
        for k in a:
            diff(a[k], b[k], key + "." + k)
    else:
        print(key, repr(a), repr(b))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode")
    p.add_argument("reader")
    args = p.parse_args()
    tok = AutoTokenizer.from_pretrained(model_path(args.reader), local_files_only=True)
    for arm in d.ARMS:
        for seed in d.SEEDS:
            key = (args.mode, args.reader, arm, seed)
            if m.card(*key).exists():
                doc = load_json(m.card(*key))
                folder, cfg, rec = m.load(*key)
                for task, panel in doc["panels"].items():
                    z, v, c = m.panel(folder, rec, task, tok)
                    diff(v, panel, ".".join(map(str, key)) + "." + task)
    print("comparison complete")
