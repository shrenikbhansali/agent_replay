"""Join exposed GPQA occurrences to rewards through the exact encoded input.

The scorer consumed little-endian int32 token sequences. Recover those sequences
from a fresh read of the original archive, in reverse order, before looking at
the stored occurrence indices. No text, model inputs or rewards are exported.
"""

from collections import Counter
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
import json
import re

import numpy as np
from public_gpqa import choices, read


def tokenizer(folder):
    import sentencepiece

    j = json.loads((folder / "tokenizer_config.json").read_bytes())
    reserved = {v["content"]: int(k) for k, v in j["added_tokens_decoder"].items()}
    pattern = re.compile(
        "("
        + "|".join(re.escape(v) for v in sorted(reserved, key=len, reverse=True))
        + ")"
    )
    sp = sentencepiece.SentencePieceProcessor(
        model_file=str(folder / "tokenizer.model")
    )

    def encode(prompt, reply, extra):
        text = "<s>"
        if extra:
            text += "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        text += (
            "<|im_start|>user\n"
            + prompt
            + "<|im_end|>\n<|im_start|>assistant\n"
            + reply
            + "<|im_end|>\n<|reward|>"
        )
        ids = []
        for v in pattern.split(text):
            if v:
                ids.extend(
                    [reserved[v]] if v in reserved else sp.encode(v, out_type=int)
                )
        assert ids[0] == 1 and ids[-1] == 92527
        ids = ids[:4095]
        if ids[-1] != 92527:
            ids.append(92527)
        return np.asarray(ids, dtype="<i4")

    return encode


def rebuild(folder, token_folder, extra=False):
    encoder = tokenizer(token_folder)
    _, _, _, records, values = read(folder)
    who = "data/gpqa_best_of_k/Skywork-Reward-Gemma-2-27B.json"
    with ZipFile(folder / "data.zip") as archive:
        raw = json.loads(archive.read(who))
    prompts = {(item["model_name"], item["question_id"]): item for item in raw}
    assert len(prompts) == len(records)
    # Occurrence keys and non-public input vectors, with no occurrence counter.
    specs = {}
    keys = {}
    seen = {}
    exposed = set()
    for i in reversed(range(len(records))):
        model, qid, bits, display = records[i]
        datum = prompts[model, qid]
        assert datum["scores"] == bits and datum["sampled_conflict_pairs"] == display
        for r in reversed(range(5)):
            for col in (1, 0):
                role = display[r][col]
                q = datum["prompt"]
                a = datum[f"response_{role+1}"]
                ids = encoder(q, a, extra)
                key = sha256(ids.tobytes()).digest()
                if key in specs:
                    assert np.array_equal(ids, specs[key])
                specs[key] = ids
                keys[i, r, col] = key
                seen.setdefault(key, set()).add((q, a))
                exposed.add((i, role))
    assert len(keys) == 5120
    return dict(
        inputs=specs,
        keys=keys,
        exposed=len(exposed),
        texts=sum(map(len, seen.values())),
        merged=sum(len(x) > 1 for x in seen.values()),
        records=records,
        values=values[10],
    )


def join(spec, encoded):
    table = {}
    for j, (a, b) in enumerate(
        zip(encoded["offset"][:-1], encoded["offset"][1:], strict=True)
    ):
        v = encoded["tokens"][a:b].astype("<i4")
        key = sha256(v.tobytes()).digest()
        assert key in spec["inputs"] and np.array_equal(spec["inputs"][key], v)
        if key in table:
            raise ValueError("Duplicate truncated inputs require separate handling.")
        table[key] = j
    assert set(table) == set(spec["inputs"]) and len(table) == spec["texts"]
    expected = np.empty((512, 5, 2), np.int64)
    for index, key in spec["keys"].items():
        expected[index] = table[key]
    if not np.array_equal(expected, encoded["ref"]):
        raise ValueError("Stored indices do not match the encoded prompt and answer.")
    return table


def unroll(spec, keyed):
    assert set(keyed) == set(spec["inputs"])
    values = {}
    for (i, t, c), key in spec["keys"].items():
        slot = spec["records"][i][3][t][c]
        val = float(keyed[key])
        assert np.isfinite(val)
        assert values.setdefault((i, slot), val) == val
    return values


def compare(spec, values):
    """Distinct directed comparisons and their multiplicities in all options."""
    counts = Counter()
    tests = {}
    answers = []
    total = 0
    for i, (_, _, gold, shown) in enumerate(spec["records"]):
        good, _, side, legal = choices(gold, shown)
        r = []
        for op in legal:
            hits = 0
            for j, (u, v, left) in enumerate(zip(good, op, side, strict=True)):
                edge = (i, u, v, left)
                prior = float(spec["values"][i][u]) - float(spec["values"][i][v])
                now = values[i, u] - values[i, v]

                def verdict(x):
                    return x > 0 if left else x >= 0

                t = (prior, now, int(verdict(prior)), int(verdict(now)))
                assert tests.setdefault(edge, t) == t
                counts[edge] += 1
                hits += int(verdict(now))
            r.append(hits)
        total += len(r)
        answers.append(np.asarray(r, dtype=np.int64))
    assert total == 9550 and sum(counts.values()) == 47750
    return counts, tests, answers


def info(spec, key_map):
    # Digests are counts and checksums for local verification.
    data = dict(
        occurrences=len(spec["keys"]),
        slots=spec["exposed"],
        input_count=len(key_map),
        distinct_text=spec["texts"],
        merged=spec["merged"],
        association=sha256(
            b"".join(spec["keys"][i] for i in sorted(spec["keys"]))
        ).hexdigest(),
        order=sha256(b"".join(sorted(key_map, key=key_map.get))).hexdigest(),
    )
    return data


def narrow(spec, edges, extra=()):
    choose = set()
    for (i, u, v, left), (x, y, a, b) in edges.items():
        if min(abs(x), abs(y)) <= 0.02 or a != b:
            choose.update(((i, u), (i, v)))
    wanted = set(extra)
    for (i, t, c), key in spec["keys"].items():
        if (i, spec["records"][i][3][t][c]) in choose:
            wanted.add(key)
    assert wanted <= set(spec["inputs"])
    return wanted


def freeze(spec, selected):
    order = sorted(selected, reverse=True)
    arrays = [spec["inputs"][k] for k in order]
    return dict(
        keys=np.stack([np.frombuffer(k, np.uint8) for k in order]),
        tokens=np.concatenate(arrays),
        offset=np.cumsum([0, *map(len, arrays)], dtype=np.int64),
    )


def check_input(x):
    ks = [bytes(v) for v in x["keys"]]
    assert ks == sorted(set(ks), reverse=True)
    assert x["offset"][0] == 0 and x["offset"][-1] == len(x["tokens"])
    for k, a, b in zip(ks, x["offset"][:-1], x["offset"][1:], strict=True):
        assert b > a and b - a <= 4096 and x["tokens"][b - 1] == 92527
        assert sha256(x["tokens"][a:b].astype("<i4").tobytes()).digest() == k
    return ks
