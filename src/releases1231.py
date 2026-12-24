"""Retrieve pinned public releases or inspect them on disk. Keep text out of results."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import time

BASE = Path(__file__).resolve().parents[1]
FILES = Path(os.environ.get("RELEASES_1231", BASE/".bench"/"ac1231"))
OUT = BASE/"results"/"program"/"1231"
UF = "https://huggingface.co/datasets/openbmb/UltraFeedback/resolve/40b436560ca83a8dba36114c22ab3c66e43f6d5e/"
H4 = "https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized/resolve/3949bf5f8c17c394422ccfab0c31ea9c20bdeb85/"
PRM = "https://media.githubusercontent.com/media/openai/prm800k/7ecc794703b2877f63226f2477a49b34f9b25163/prm800k/data/"
ORIGINAL = {
    "evol_instruct.jsonl": "1845a636816a6e713ca8f508372d4386cb82c8864b047da89c57ed9d1e3fa76a",
    "false_qa.jsonl": "b6ad211ac4ddef226de715d5e5a7fa4f518dc6498acca75ab810cf9565180901",
    "flan.jsonl": "6b9208c7f7af7270046814c7a91a65e5bd9eb6b085096712d4d6a0ee8255e490",
    "sharegpt.jsonl": "f0b7ef2bf54d100acb056646c2993c5f66429ee6d621e2e19105041aa271ef4c",
    "truthful_qa.jsonl": "e3f3281de0cfe9061d178819ffc4d4cbd0104fcf817d73b6ee7331fd56fff3de",
    "ultrachat.jsonl": "1955e9268ae30eeb414068c2fe482def21a76cbfa6b0a63f4319a8ab19f900ff",
}
SFT = {
    "test_sft-00000-of-00001.parquet": "f54e1c8df3d3831b6b70711fcd9225931da12964b73f33fe99317b4ebe5d7e09",
    "train_sft-00000-of-00001.parquet": "0f951ca4502001d31f3e4c70716ae51d20e4ce4f847d12b6a6695a40d4d353a8",
}
STEPS = {
    "phase1_test.jsonl": "f4b3bc5b095e45c816453dc4d748b755c680d61d55f9895d929a335b487c727d",
    "phase1_train.jsonl": "e9da6a73f827ffb9a8c0dc644c541d34ed76b3d4d1e4896ff5f7b37ddf5ae34d",
    "phase2_test.jsonl": "6b172efa884ac8341a946dd82e06947c135b7254109fb3f7aa907c715d98aaad",
    "phase2_train.jsonl": "1110237feeb51d1bc200cb37b8f965cfdc1036eac7d506094049366fe7dc1089",
}
PINS = dict(**ORIGINAL, **SFT, **STEPS, **{
    "create_dataset.py": "b668f3c975da083833840f57143bc68060145f32f1c62716df94cc37459273fc"})
assert all(len(k) == 64 for k in PINS.values())


def file(name):
    return FILES/(name+(".gz" if name.endswith(".jsonl") else ".source" if name.endswith(".py") else ""))


def binary(name):
    return gzip.open(file(name), "rb") if name.endswith(".jsonl") else file(name).open("rb")


def inputs(name):
    root = UF if name in ORIGINAL else PRM if name in STEPS else H4+"data/" if name in SFT else H4
    return root+name


def read(name):
    with binary(name) as f:
        for line in f:
            yield json.loads(line)


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(name):
    with binary(name) as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == PINS[name], name


def download(name):
    import requests
    target = file(name)
    if target.is_file():
        verify(name)
        print(name, "pinned", flush=True)
        return
    for trial in range(4):
        temp = FILES/f"{name}.{os.getpid()}.{trial}.part"
        try:
            digest = hashlib.sha256()
            with requests.get(inputs(name), timeout=(20, 120), stream=True) as r:
                if r.status_code != 200:
                    raise OSError(r.status_code)
                writer = gzip.open(temp, "xb", compresslevel=1) if name.endswith(".jsonl") else temp.open("xb")
                with writer as fp:
                    for chunk in r.iter_content(1024*512):
                        digest.update(chunk)
                        fp.write(chunk)
            assert digest.hexdigest() == PINS[name], name
            os.link(temp, target)
            print(name, "checked", target.stat().st_size, flush=True)
            return
        except (requests.RequestException, OSError) as exc:
            print(name, type(exc).__name__, trial, flush=True)
            if trial >= 3:
                raise RuntimeError(name) from None
            time.sleep(1+3*trial)
        finally:
            temp.unlink(missing_ok=True)


def pinset():
    for name in PINS:
        verify(name)
    return {k: dict(sha256=v, url=inputs(k)) for k, v in PINS.items()}


def freeze(name, data):
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT/(name+".json")).open("x") as out:
        json.dump(data, out, indent=2, sort_keys=True, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    os.umask(0o077)
    assert sys.argv[1:] == ["fetch"]
    FILES.mkdir(exist_ok=True, parents=True)
    for name in PINS:
        download(name)
