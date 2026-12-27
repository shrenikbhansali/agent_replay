"""Anonymous reannotation alignment and ChatML tokens for two OpenHermes descendants."""

from collections import Counter
import argparse
import os
from pathlib import Path
import numpy as np
from tiebench import hx, load_json, save_json, sha256_file
from . import ROOT, NEW, RUN, REPORT, orientation_bank as bank

import wide_source as remote  # path supplied by tulu_data
from .uf_bank import sha_array

PROTOCOL = "e7355e1ee8c165d6a9ec0def7e7659ebf97b03092724d9bcc307dc0c99fc70ee"
PINS = ROOT / "demo/preference/hermes.json"
SHA = "00b6a3ebaacde0e69de2a67409cc8c07f1cf9e6c8d7010fa9fde86283bbac18c"
FILES = NEW / "lineage/hermes"
LOCAL = RUN / "relabel"
OUTPUT = REPORT / "relabel"
DOCS = LOCAL / "pairs.npz"
LOCK = OUTPUT / "enrollment.json"
ALIGN = OUTPUT / "join.json"
SOURCES = ("intel", "chatml", "relabel")
MODELS = ("original", "neural", "distil")
DUELS = ("switch", "keep", "drop_switch", "drop_keep", "tie")
EXTERNAL = ("arena", "hs2_valid", "reward")
PANELS = ("all", *DUELS, *EXTERNAL)
END = "<|im_end|>\n"


def manifest():
    assert (
        sha256_file(ROOT / "prereg/v4_relabel.md") == PROTOCOL
        and sha256_file(PINS) == SHA
    )
    z = load_json(PINS)
    assert set(z) == set(MODELS + SOURCES)
    assert (
        z["distil"]["artifacts"]["tokenizer.json"]
        == z["neural"]["artifacts"]["tokenizer.json"]
    )
    assert (
        z["neural"]["artifacts"]["tokenizer.model"]
        == z["original"]["artifacts"]["tokenizer.model"]
    )
    return z


def get(name, file, fetch=False):
    spec = manifest()[name]
    assert not Path(file).is_absolute() and ".." not in Path(file).parts
    return remote.complete_file(FILES, spec, file, fetch, spec["data"])


def source(name, fetch=False):
    files = manifest()[name]["artifacts"]
    (key,) = [k for k in files if k.endswith((".parquet", ".jsonl"))]
    return get(name, key, fetch)


def prompt(system, q):
    def seg(tag, content):
        return "<|im_start|>" + tag + "\n" + content + END

    return (
        (seg("system", system) if system else "")
        + seg("user", q)
        + "<|im_start|>assistant\n"
    )


def matched(old, formatted, new):
    """Return an oriented pair and assignment after checking both published side roles."""
    q = old["question"]
    a, b = old["chosen"], old["rejected"]
    assert a != b and new["system"] == old["system"] and q == new["input"]
    assert a == new["original_chosen"] and b == new["original_rejected"]
    text = prompt(old["system"], q)
    assert text == formatted["prompt"]
    assert a + END == formatted["chosen"] and b + END == formatted["rejected"]
    status = new["status"]
    if status == "tie":
        key = "tie"
    else:
        assert status in ("swapped", "unchanged")
        flip = status == "swapped"
        assert (new["chosen"], new["rejected"]) == ((b, a) if flip else (a, b))
        keep = new["chosen_score"] >= 8 and not new["in_gsm8k_train"]
        key = ("" if keep else "drop_") + ("switch" if flip else "keep")
    return key, bank.t.normalize(q), text, a, b


def join(fetch=False):
    import orjson
    import pyarrow.parquet as pq

    fields = [
        "system",
        "input",
        "chosen",
        "rejected",
        "status",
        "original_chosen",
        "original_rejected",
        "chosen_score",
        "in_gsm8k_train",
    ]
    chat = pq.ParquetFile(source("chatml", fetch)).read(use_threads=False).to_pylist()
    annotated = (
        pq.ParquetFile(source("relabel", fetch))
        .read(columns=fields, use_threads=False)
        .to_pylist()
    )
    with source("intel", fetch).open("rb") as f:
        rows = [
            matched(orjson.loads(line), x, y)
            for line, x, y in zip(f, chat, annotated, strict=True)
        ]
    totals = Counter(z[0] for z in rows)
    assert totals == Counter(
        switch=1225, keep=4697, drop_switch=741, drop_keep=2187, tie=4009
    )
    assert len(rows) == 12859
    report = dict(
        n=len(rows),
        identical_prompt_and_original_pair=len(rows),
        counts=dict(totals),
        distinct_prompts=len({z[1] for z in rows}),
        digest=hx([hx(z) for z in rows]),
        inputs=SHA,
        protocol=PROTOCOL,
    )
    return rows, report


def inventory(fetch):
    pins = manifest()
    for name, model in pins.items():
        for file, d in model["artifacts"].items():
            if not file.endswith(".safetensors") and d["size"] < 10_000_000:
                get(name, file, fetch)
    rows, record = join(fetch)
    if ALIGN.exists():
        assert load_json(ALIGN) == record
    else:
        save_json(ALIGN, record)
    print(len(rows), record, flush=True)


def tokenizer():
    from tokenizers import Tokenizer
    import sentencepiece as sp

    tok = Tokenizer.from_file(str(get("neural", "tokenizer.json")))
    old = sp.SentencePieceProcessor(model_file=str(get("original", "tokenizer.model")))
    assert len(old) == 32000 and tok.get_vocab_size() == 32002
    assert all(tok.id_to_token(i) == old.id_to_piece(i) for i in range(len(old)))
    extra = load_json(get("original", "added_tokens.json"))
    assert all(tok.id_to_token(int(i)) == tag for tag, i in extra.items())
    assert tok.token_to_id("<s>") == 1 and tok.token_to_id("<|im_end|>") in (
        32000,
        32001,
    )
    return tok


def encode(tok, inputs):
    bos = tok.token_to_id("<s>")
    end = tok.token_to_id("<|im_end|>")
    prompts = tok.encode_batch([p for p, a in inputs], add_special_tokens=False)
    suffix = tok.encode_batch([a + END for p, a in inputs], add_special_tokens=False)
    for (text, ans), p, w in zip(inputs, prompts, suffix, strict=True):
        ids = w.ids
        terminal = max(i for i, x in enumerate(ids) if x == end)
        assert w.offsets[terminal][0] == len(ans)
        q = [bos] + p.ids[-1023:]
        total = len(q) + len(ids)
        x = q + ids[: 1536 - len(q)]
        assert len(x) > len(q) > 0
        yield (
            x,
            len(q),
            min(len(x), len(q) + terminal),
            len(p.ids) >= 1024 or total > 1536,
        )


def population():
    rows, proof = join()
    assert proof == load_json(ALIGN)
    touched = {x[1] for x in rows}
    docs, ids, earlier = bank.enroll()
    expected = load_json(bank.PUBLIC / "enrollment.json")
    assert earlier["order"] == hx(docs)
    assert expected["counts"] == earlier
    skip = Counter()
    for name in EXTERNAL:
        for i, j in ids[name]:
            (q, a), (other, b) = docs[i], docs[j]
            assert other == q
            if bank.t.normalize(q) in touched:
                skip[name] += 1
                continue
            rows.append((name, bank.t.normalize(q), prompt("", q), a, b))
    return rows, dict(skip), earlier["order"]


def pack():
    rows, skip, anchor = population()
    tok = tokenizer()
    out = {k: [] for k in PANELS}
    prompt_ids = {}
    entries = []
    groups = []
    for j, (tag, question, p, a, b) in enumerate(rows):
        out[tag].append(j)
        if tag in DUELS:
            out["all"].append(j)
        groups.append(prompt_ids.setdefault(question, len(prompt_ids)))
        entries.extend([(p, a), (p, b)])
    contents = {k: np.array(a, np.int64) for k, a in out.items()}
    q = []
    clipped = []
    pieces = []
    end = []
    for first in range(0, len(entries), 512):
        for z, n, m, c in encode(tok, entries[first : first + 512]):
            q.append(n)
            pieces.append(np.array(z, np.int32))
            end.append(m)
            clipped.append(c)
    offsets = np.r_[0, np.cumsum([len(part) for part in pieces], dtype=np.int64)]
    contents.update(
        group=np.array(groups, np.int64),
        tokens=np.concatenate(pieces),
        q=np.array(q, np.int32),
        end=np.array(end, np.int32),
        clip=np.array(clipped, bool),
        offset=offsets,
    )
    return contents, dict(
        excluded=skip, external=anchor, documents=hx([hx(z) for z in rows])
    )


def check(a):
    n = len(a["group"])
    assert set(a) == set(PANELS + ("group", "tokens", "offset", "q", "clip", "end"))
    assert len(a["all"]) == 12859 and np.array_equal(a["all"], np.arange(12859))
    assert np.array_equal(
        np.sort(np.concatenate([a[k] for k in (*DUELS, *EXTERNAL)])), np.arange(n)
    )
    length = np.diff(a["offset"])
    assert (
        len(a["offset"]) == 2 * n + 1
        and a["offset"][0] == 0
        and a["offset"][-1] == len(a["tokens"])
    )
    assert (length <= 1536).all() and (length > a["q"]).all() and (a["q"] <= 1024).all()
    assert (a["q"] <= a["end"]).all() and (a["end"] <= length).all()
    assert a["tokens"].min() >= 0 and a["tokens"].max() < 32002
    grouped = length.reshape(-1, 2)
    assert np.all(a["q"][::2] == a["q"][1::2])
    duplicate = np.zeros(n, bool)
    for j in np.flatnonzero(grouped[:, 0] == grouped[:, 1]):
        first, middle, last = a["offset"][j * 2 : j * 2 + 3]
        duplicate[j] = np.array_equal(
            a["tokens"][first:middle], a["tokens"][middle:last]
        )
    return {
        k: dict(
            n=len(a[k]),
            prompts=len(np.unique(a["group"][a[k]])),
            clipped=int(a["clip"].reshape(-1, 2)[a[k]].any(1).sum()),
            identical=int(duplicate[a[k]].sum()),
        )
        for k in PANELS
    }


def spec():
    return dict(
        records=SHA,
        data=sha256_file(ALIGN),
        program=sha256_file(__file__),
        earlier=sha256_file(bank.PUBLIC / "enrollment.json"),
        plan=PROTOCOL,
    )


def read():
    manifest()
    z = load_json(LOCK)
    assert z["config"] == spec() and sha256_file(DOCS) == z["signature"]
    with np.load(DOCS, allow_pickle=False) as f:
        a = dict(f)
    assert {k: sha_array(v) for k, v in a.items()} == z["arrays"] and check(a) == z[
        "counts"
    ]
    return a


def enroll(verify):
    a, record = pack()
    z = dict(
        config=spec(),
        counts=check(a),
        arrays={k: sha_array(v) for k, v in a.items()},
        extra=record,
    )
    if not LOCK.exists():
        assert not verify
        LOCAL.mkdir(parents=True, exist_ok=True)
        tmp = DOCS.with_suffix(".tmp.npz")
        np.savez(tmp, **a)
        os.replace(tmp, DOCS)
        z.update(job=os.environ["SLURM_JOB_ID"], signature=sha256_file(DOCS))
        save_json(LOCK, z)
    else:
        previous = load_json(LOCK)
        if verify:
            assert previous["job"] != os.environ["SLURM_JOB_ID"]
        compare = read()
        for k, array in a.items():
            np.testing.assert_array_equal(array, compare[k])
        assert previous == dict(z, job=previous["job"], signature=previous["signature"])
    print(z["counts"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("audit", "enroll", "check"))
    cli.add_argument("--fetch", action="store_true")
    args = cli.parse_args()
    if args.phase == "audit":
        inventory(args.fetch)
    else:
        enroll(args.phase == "check")
