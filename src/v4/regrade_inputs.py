"""Prepare InternLM2 reward evaluations for the frozen PPE slot occurrences."""

from argparse import ArgumentParser
from hashlib import sha256
from zipfile import ZipFile
import numpy as np

from . import NEW, REPORT
from . import regrade_pin as pin, style_data as d
from tiebench import save_json, load_json

LOCAL = NEW / "independent" / "encoded"
OUTPUT = REPORT / "matching" / "regrade"
TASKS = ("gpqa", "ifeval", "math", "mmlu_pro", "mbpp_plus")
STYLES = ("replay", "context")
SYSTEM = "You are a helpful assistant."


def tokenizer():
    from transformers import LlamaTokenizer

    pin.inputs()
    t = LlamaTokenizer.from_pretrained(pin.LOCAL, local_files_only=True, legacy=True)
    assert t.pad_token_id == 2 and t.bos_token_id == 1 and t.truncation_side == "right"
    assert t.encode("<|reward|>", add_special_tokens=False) == [92527]
    return t


def text(q, a, system):
    entries = [("user", q), ("assistant", a)]
    if system:
        entries.insert(0, ("system", SYSTEM))
    prompt = (
        "<s>"
        + "".join(f"<|im_start|>{role}\n{s}<|im_end|>\n" for role, s in entries)
        + "<|reward|>"
    )
    return prompt, [{"role": role, "content": s} for role, s in entries]


def entries(task):
    x, info = d.ppe.load(d.PPE, task)
    with ZipFile(d.PPE / "data.zip") as archive:
        raw = d.ppe_raw(archive, task)
    assert info["models"][10] == "internlm2-20b-reward"
    docs = {}
    mapping = []
    for (q, answers), pairs in zip(raw, x["original"], strict=True):
        assert len(answers) == 32 and isinstance(q, str)
        idx = []
        for slot in pairs.reshape(-1):
            z = (q, answers[int(slot)])
            idx.append(docs.setdefault(z, len(docs)))
        mapping.append(idx)
    return list(docs), np.array(mapping, np.int32).reshape(-1, 5, 2)


def digest(v):
    return {
        k: sha256(np.ascontiguousarray(x).tobytes()).hexdigest() for k, x in v.items()
    }


def prepare(t, task, check=False):
    import sentencepiece
    import transformers

    assert (
        pin.sha(pin.MODEL)
        == "1e8efb06a32c4f73c5361057cdd84f26376a0d71833931f7d22d6ad683214d2a"
    )
    docs, ref = entries(task)
    meta = dict(
        plan=pin.STUDY,
        model=pin.sha(pin.MODEL),
        task=task,
        source=pin.sha(__file__),
        styles={},
        library=dict(
            sentencepiece=sentencepiece.__version__,
            transformers=transformers.__version__,
        ),
        rows=len(ref),
        documents=len(docs),
    )
    assert np.unique(ref).size == len(docs)
    LOCAL.mkdir(parents=True, exist_ok=True)
    for style in STYLES:
        offsets = [0]
        pieces = []
        clipped = 0
        length = []
        tested = 0
        for i, (q, a) in enumerate(docs):
            value, chat = text(q, a, style == "context")
            if i < 12 or i % 97 == 0:
                assert (
                    t.apply_chat_template(
                        chat, add_generation_prompt=False, tokenize=False
                    )
                    == value
                )
            ids = t.encode(value, add_special_tokens=False)
            if i < 12 or i % 97 == 0:
                alt = t.apply_chat_template(
                    chat, add_generation_prompt=False, tokenize=True
                )
                assert ids == list(alt)
                tested += 1
            assert ids[:2] == [1, 92543] and ids[-1] == 92527
            length.append(len(ids))
            if len(ids) > 4095:
                ids = ids[:4095]
                clipped += 1
            if ids[-1] != 92527:
                ids.append(92527)
            assert len(ids) <= 4096
            offsets.append(offsets[-1] + len(ids))
            pieces.append(np.asarray(ids, dtype=np.int32))
        data = dict(
            ref=ref,
            offset=np.array(offsets, dtype=np.int64),
            tokens=np.concatenate(pieces),
        )
        meta["styles"][style] = dict(
            digests=digest(data),
            total=offsets[-1],
            max_raw=max(length),
            clipped=clipped,
            checked=tested,
        )
        dest = LOCAL / f"{task}_{style}.npz"
        if not check and not dest.exists():
            with dest.open("xb") as f:
                np.savez_compressed(f, **data)
        with np.load(dest, allow_pickle=False) as r:
            assert all(
                r[k].dtype == v.dtype and np.array_equal(r[k], v)
                for k, v in data.items()
            )
        print(task, style, len(docs), offsets[-1], max(length), clipped, flush=True)
    path = OUTPUT / "inputs" / (task + ".json")
    if not check and not path.exists():
        save_json(path, meta)
    assert meta == load_json(path)


def load(task, mode):
    info = load_json(OUTPUT / "inputs" / (task + ".json"))
    assert (
        info["source"] == pin.sha(__file__)
        and pin.sha(pin.MODEL) == info["model"]
        and info["plan"] == pin.STUDY
    )
    style = "replay" if mode == "precision" else mode
    with np.load(LOCAL / f"{task}_{style}.npz", allow_pickle=False) as r:
        data = {k: r[k] for k in r.files}
    assert info["styles"][style]["digests"] == digest(data)
    assert np.all(data["tokens"][data["offset"][1:] - 1] == 92527)
    return data


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("tasks", nargs="+", choices=TASKS)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    tok = tokenizer()
    assert pin.sha(d.PPE / "data.zip") == d.ppe.SOURCES["data.zip"][1]
    for task in args.tasks:
        prepare(tok, task, args.check)
