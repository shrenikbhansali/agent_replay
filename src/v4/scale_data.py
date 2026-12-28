"""Identical H4 natural assignment and external pairs on additional instruction readers."""

import argparse
from hashlib import sha256
import os
import numpy as np

from tiebench import load_json, save_json, model_path, sha256_file
from . import RUN, REPORT, ROOT, uf_bank as b, uf_design as d, uf_score as ordinary

PRE = "56e178695e9b068c80766f6254c74052674661b661b900117f45c559915eb40a"
REGISTRY = {
    "q314": ("Qwen/Qwen3-14B", "qwen3"),
    "o332": ("allenai/Olmo-3.1-32B-Instruct", "olmo3"),
    "gr8": ("ibm-granite/granite-3.3-8b-instruct", "granite"),
    "ms24": ("mistralai/Mistral-Small-24B-Instruct-2501", "mistral"),
    "phi14": ("microsoft/phi-4", "phi3"),
}
FAMILY = {"q314": "qwen3", "o332": "o37"}
LOCAL = RUN / "order_scale"
PUBLIC = REPORT / "order_scale"
DOMAIN = "natural"


def source(reader):
    assert reader in REGISTRY
    d.verify()
    assert sha256_file(d.LOCK) == b.FROZEN
    assert sha256_file(ROOT / "prereg/v4_scale_order.md") == PRE
    return dict(
        reader=reader,
        model=REGISTRY[reader][0],
        protocol=PRE,
        design=b.FROZEN,
        program_sha256=sha256_file(__file__),
        template=sha256_file(ordinary.__file__),
        parent=sha256_file(b.__file__),
    )


def state(reader):
    path = model_path(reader)
    j = load_json(path / "config.json")
    assert j["model_type"] == REGISTRY[reader][1]
    weights = {p.name: b.file_tag(p) for p in sorted(path.glob("*.safetensors"))}
    assert set(weights) == set(load_json(path / "model.safetensors.index.json")["weight_map"].values())
    return dict(
        shards=weights,
        assets={
            p.name: sha256_file(p)
            for p in sorted(path.iterdir())
            if p.suffix in (".json", ".model", ".jinja", ".txt")
        },
    )


def verify_weights(reader, info):
    current = state(reader)
    if current == info["local"]:
        return
    assert current["assets"] == info["local"]["assets"]
    assert {k: sha256_file(model_path(reader) / k) for k in current["shards"]} == info["weights"]


def datasets(data, sizes):
    size = np.diff(data["offset"])
    assert np.array_equal(data[DOMAIN], np.arange(2 * d.COUNT).reshape(-1, 2))
    assert sizes["train"] == 2 * d.COUNT and data["offset"][0] == 0
    assert data["offset"][-1] == len(data["tokens"])
    assert np.all((data["q"] > 0) & (data["q"] < size) & (data["q"] <= 512) & (size <= 1024))
    t = sizes["train"]
    views = {}
    for k in d.TASKS:
        stop = t + sizes[k]
        assert data[k].min() == t and data[k].max() == stop - 1
        assert np.array_equal(np.unique(data[k]), np.arange(t, stop))
        if k in d.banks.FRAMES:
            assert np.array_equal(data[k] - t, [z["which"] for z in d.banks.load_frame(k, "pairs")])
        else:
            assert np.array_equal(data[k] - t, np.arange(sizes[k]).reshape(-1, 2))
        views[k] = slice(t, stop)
        t = stop
    assert t == len(size)
    return views


def same_prompt(a, bx, i, j):
    oa = int(a["offset"][i])
    ob = int(bx["offset"][j])
    p = int(a["q"][i])
    x = int(bx["q"][j])
    p0 = int(a["offset"][i + 1])
    p1 = int(bx["offset"][j + 1])
    return (
        p == x and np.array_equal(a["tokens"][oa : oa + p], bx["tokens"][ob : ob + x]),
        np.array_equal(a["tokens"][oa + p : p0], bx["tokens"][ob + x : p1]),
    )


def parity(reader, data):
    if reader not in FAMILY:
        return None
    other = FAMILY[reader]
    parent, rec, key = b.load(other)
    report = {}
    for t in (DOMAIN, *d.TASKS):
        i = data[t].ravel()
        j = parent[t].ravel()
        assert i.shape == j.shape
        result = np.asarray([same_prompt(data, parent, l, r) for l, r in zip(i, j, strict=True)])
        report[t] = dict(
            n=len(i),
            prompt_equal=int(result[:, 0].sum()),
            answer_equal=int(result[:, 1].sum()),
            both=int(result.all(1).sum()),
        )
    return dict(smaller=other, bank=key, by_domain=report)


def fixed_template(reader, template):
    """Use the registration day for models that insert today's date into the prompt."""
    calls = {
        "ms24": ('strftime_now("%Y-%m-%d")', '"2026-12-27"'),
        "gr8": ("strftime_now('%B %d, %Y')", "'December 27, 2026'"),
    }
    if reader in calls:
        call, literal = calls[reader]
        assert template.count(call) == 1
        template = template.replace(call, literal)
    assert "strftime_now" not in template
    return template


def make_tokenizer(reader):
    import transformers
    import tokenizers

    kwargs = {"fix_mistral_regex": True} if reader == "ms24" else {}
    tok = transformers.AutoTokenizer.from_pretrained(
        model_path(reader), use_fast=True, local_files_only=True, **kwargs
    )
    assert tok.is_fast and (reader != "ms24" or tok.fix_mistral_regex is True)
    tok.chat_template = fixed_template(reader, tok.chat_template)
    return tok, dict(
        options=kwargs,
        date="2026-12-27" if reader in {"gr8", "ms24"} else None,
        template=sha256(tok.chat_template.encode()).hexdigest(),
        backend=sha256(tok.backend_tokenizer.to_str().encode()).hexdigest(),
        transformers=transformers.__version__,
        tokenizers=tokenizers.__version__,
    )


def pack(reader):
    dst = LOCAL / reader / "data"
    dst.mkdir(exist_ok=True, parents=True)
    if (dst / "complete.json").exists():
        print("Exists", load(reader, weights=True)[2])
        return
    meta = source(reader)
    cache = state(reader)
    tokenizer, token_meta = make_tokenizer(reader)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    assert pad is not None and tokenizer.eos_token is not None
    inputs = b.selected()
    training = [
        dict(q=inputs[z["id"]][0], a=inputs[z["id"]][i]) for z in d.read(DOMAIN) for i in (1, 2)
    ]
    assert len(training) == d.COUNT * 2
    del inputs
    tokens, q, clip, off = [], [], [], [0]

    def write(docs):
        for i in range(0, len(docs), 256):
            block, z = ordinary.tokenize(tokenizer, docs[i : i + 256], reader)
            b.add_batch(tokens, q, clip, off, block, z)

    write(training)
    sizes = dict(train=len(q))
    data = {DOMAIN: np.arange(len(q)).reshape(-1, 2)}
    del training
    for t in d.TASKS:
        start = len(q)
        docs = b.test_docs(t)
        write(docs)
        sizes[t] = len(docs)
        if t in d.banks.FRAMES:
            data[t] = start + np.array([p["which"] for p in d.banks.load_frame(t, "pairs")])
        else:
            data[t] = start + np.arange(len(docs)).reshape(-1, 2)
    data.update(
        tokens=np.concatenate(tokens),
        q=np.array(q, np.int32),
        clip=np.array(clip, bool),
        offset=np.array(off, np.int64),
    )
    datasets(data, sizes)
    matched = parity(reader, data)
    details = {k: b.part(k, data[k], data) for k in (DOMAIN, *d.TASKS)}
    print(reader, sizes, details, matched, flush=True)
    weights = {k: sha256_file(model_path(reader) / k) for k in cache["shards"]}
    assert cache == state(reader)
    record = dict(
        config=meta,
        tokenizer=token_meta,
        local=cache,
        weights=weights,
        sizes=sizes,
        job=os.environ["SLURM_JOB_ID"],
        pad=int(pad),
        digest={k: b.sha_array(v) for k, v in data.items()},
        reports=details,
        family=matched,
    )
    np.savez(dst / "tmp.npz", **data)
    os.replace(dst / "tmp.npz", dst / "pack.npz")
    save_json(dst / "complete.json", record)
    print(load(reader)[2])


def load(reader, weights=False, verify=False):
    folder = LOCAL / reader / "data"
    rec = load_json(folder / "complete.json")
    assert rec["config"] == source(reader)
    if weights:
        verify_weights(reader, rec)
    with np.load(folder / "pack.npz", allow_pickle=False) as f:
        arr = dict(f)
    assert rec["digest"] == {k: b.sha_array(v) for k, v in arr.items()}
    datasets(arr, rec["sizes"])
    digest = sha256_file(folder / "complete.json")
    if verify:
        assert rec["job"] != os.environ["SLURM_JOB_ID"]
        assert rec["tokenizer"] == make_tokenizer(reader)[1]
        assert rec["reports"] == {k: b.part(k, arr[k], arr) for k in (DOMAIN, *d.TASKS)}
        assert rec["family"] == parity(reader, arr)
        evidence = dict(record=rec, verified=True, entry=digest)
        dest = PUBLIC / reader / "data.json"
        if dest.exists():
            assert load_json(dest) == evidence
        else:
            save_json(dest, evidence)
    return arr, rec, digest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reader", choices=REGISTRY)
    pack(p.parse_args().reader)
