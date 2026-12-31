"""Census of same-token alternatives on exact development problems, before model scoring."""

from collections import Counter
import json
from pathlib import Path
import os

from tiebench import hx, sha256_file, model_path
from . import late_pool as pool
from .recognition_public_panel import save

OUTPUT = pool.HOME / "worker/rows.json"
KEYS = ("o37", "qwen3")


def divergence(x, y):
    return next((i for i, (a, b) in enumerate(zip(x, y)) if a != b), None)


def choices(item, sequence):
    # A and B are both passing. C remains as a visible early alternative
    # in both lists. D replaces B. E is a possible failing alternative.
    good = [i for i, v in enumerate(item["good"]) if v]
    marks = set()
    options = []
    for a in item["picks"]:
        assert a in good
        div = {
            i: tuple(divergence(s[a], s[i]) for s in sequence)
            for i in range(len(item["x"]))
            if i != a
        }
        for b in good:
            if b == a:
                continue
            j = div[b]
            if None in j or min(j) < 8:
                continue
            marks.add("ab")
            earlier = [
                i
                for i in good
                if i != a
                and None not in div[i]
                and all(
                    h <= t - 2 and len(s[i]) > t
                    for h, t, s in zip(div[i], j, sequence, strict=True)
                )
            ]
            if not earlier:
                continue
            marks.add("abc")
            neighbors = [set(v) for v in item["lists"] if v[0] == a]
            if any({a, b}.issubset(v) for v in neighbors):
                marks.add("ab_logged")
            if any({a, b}.issubset(v) and v.intersection(earlier) for v in neighbors):
                marks.add("abc_logged")
            if len(earlier) < 2:
                continue
            marks.add("abcd")
            if any(
                {a, b}.issubset(v) and len(v.intersection(earlier)) >= 2
                for v in neighbors
            ):
                marks.add("abcd_logged")
            failed = any(not item["good"][i] and t == j for i, t in div.items())
            if failed:
                marks.add("abcd_failed_at_j")
            for d in earlier:
                ratio = max(
                    max(len(s[b]), len(s[d])) / min(len(s[b]), len(s[d]))
                    for s in sequence
                )
                if ratio <= 1.25:
                    marks.add("matched")
                if ratio <= 1.10:
                    marks.add("close")
                if ratio <= 1.25 and failed:
                    marks.add("matched_failed_at_j")
                # Pick the same third answer without expanding a quadratic product of controls.
                c = next(i for i in earlier if i != d)
                options.append((ratio <= 1.25, (a, b, c, d), j))
    return marks, options


def main():
    from transformers import AutoTokenizer

    os.umask(0o077)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    ref = json.loads((pool.OUT / "pool.json").read_bytes())
    assert ref["source"] == sha256_file(pool.__file__) and ref["pool"] == sha256_file(
        pool.POOL
    )
    assert ref["plan"] == sha256_file(pool.LOCK)
    bank = json.loads(pool.POOL.read_bytes())
    toks = [
        AutoTokenizer.from_pretrained(model_path(k), local_files_only=True)
        for k in KEYS
    ]
    counts = Counter()
    selected = []
    idmap = {}
    for g, events in sorted(bank.items()):
        mask = set()
        options = []
        for item in events:
            if sum(item["good"]) < 2:
                continue
            tokens = [
                tok(item["x"], add_special_tokens=False)["input_ids"] for tok in toks
            ]
            if any(
                tok.eos_token_id in x
                for s, tok in zip(tokens, toks, strict=True)
                for x in s
            ):
                continue
            marks, sets = choices(item, tokens)
            mask.update(marks)
            for match, ids, j in sets:
                x = [item["x"][i] for i in ids]
                key = hx(["late-choices-1", g, item["q"], x])
                options.append(
                    (
                        not match,
                        key,
                        dict(
                            id=key,
                            q=item["q"],
                            x=x,
                            j=dict(zip(KEYS, j, strict=True)),
                            matched=match,
                        ),
                    )
                )
        counts.update(mask)
        if options:
            _, k, r = min(options, key=lambda t: t[:2])
            idmap[k] = g
            selected.append(r)
    assert counts["abcd"] == len(selected) == len(set(idmap.values()))
    assert counts["matched"] == sum(x["matched"] for x in selected)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    receipt = dict(
        program=sha256_file(Path(__file__)),
        source=sha256_file(pool.OUT / "pool.json"),
        tokenizers={k: sha256_file(model_path(k) / "tokenizer.json") for k in KEYS},
        counts=counts,
        groups=save(pool.POOL.parent / "group-map.json", idmap),
        rows=save(OUTPUT, selected),
    )
    print(receipt)
    save(pool.OUT / "support.json", receipt)


if __name__ == "__main__":
    main()
