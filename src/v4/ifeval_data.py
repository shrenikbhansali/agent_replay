"""Pin and verify the upstream IFEval scorer and map the E1.5 question subset exactly."""

import os
import sys
from pathlib import Path
from tiebench import load_json, sha256_file
from . import ORAL, NEW

HOME = NEW / "ifeval_google"
ROOT = HOME / "instruction_following_eval"
SOURCE = "e6890f85757dd84e27ca6df2dd30651dafad28e0"
NLTK = "550b6625bcef1f2abff2ff770a5a0d272c9c6b2a"
INPUT = ROOT / "data/input_data.jsonl"
SUB = ORAL / "e14_h4_sp/ifeval_256.json"
FILES = {
    "evaluation_lib.py": "35decc06000718487f44d7deafa6d3f48a8ec0886281edf40162c0265b7d248c",
    "instructions.py": "60e086f5342a03ce8e18b64bbcccf86308f523c08aa826707a562150a52f3edf",
    "instructions_registry.py": "ec92d72c264f6d906978613085db262356174300370a3fffe6fefd5969ce9cfc",
    "instructions_util.py": "a73797261eee5bf447e279d82a2b700b1bdd3cb1193412dbab1270a85832bc6b",
    "data/input_data.jsonl": "67ffeee0fcb87c317c5b08a2de85557b4a7e96ada6178aa645b4954fe4b53d49",
}
SIDE = {
    "abbrev_types.txt": "92a3e070f43d9b4c5534758ca40ad7343b04e7e29bfe0c2eb658a39445a4f779",
    "collocations.tab": "8e2da1225e4dd2cc9dba261ee231ccb134859e21b46006e7f472c5ee269af0cf",
    "ortho_context.tab": "4bbcca25ed3d3f06c02402abf8419b9f033b8adc06e7b482eca4e45f81a5dc4c",
    "sent_starters.txt": "f3f8535483e1dba487241b764945168123bca3209a9645e59acd1225dc76edac",
}
ARCHIVE = "e57f64187974277726a3417ca6f181ec5403676c717672eef6a748a7b20e0106"
NLP = HOME / "nltk_data/tokenizers/punkt_tab/english"
OLD = "c87388fda92a2644243387d641738ffec8172aff59baac90fb5e836f48f41bcb"


def fetch():
    import zipfile
    import requests
    import hashlib

    def download(url, path, digest):
        if not path.exists():
            response = requests.get(url, timeout=60)
            response.raise_for_status()
            assert hashlib.sha256(response.content).hexdigest() == digest
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(response.content)
        assert sha256_file(path) == digest

    for name, digest in FILES.items():
        download(
            f"https://raw.githubusercontent.com/google-research/google-research/{SOURCE}/instruction_following_eval/{name}",
            ROOT / name,
            digest,
        )
    download(
        f"https://raw.githubusercontent.com/nltk/nltk_data/{NLTK}/packages/tokenizers/punkt_tab.zip",
        HOME / "punkt_tab.zip",
        ARCHIVE,
    )
    NLP.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(HOME / "punkt_tab.zip") as archive:
        for k in SIDE:
            (NLP / k).write_bytes(archive.read("punkt_tab/english/" + k))


def verify():
    for name, digest in FILES.items():
        assert sha256_file(ROOT / name) == digest
    for name, digest in SIDE.items():
        assert sha256_file(NLP / name) == digest
    assert sha256_file(SUB) == OLD


def scorer():
    verify()
    os.environ["NLTK_DATA"] = str(HOME / "nltk_data")
    sys.path[:0] = [str(HOME), str(HOME / "vendor")]
    import langdetect

    langdetect.DetectorFactory.seed = 0
    from instruction_following_eval import evaluation_lib as ev

    assert Path(ev.__file__).resolve() == ROOT / "evaluation_lib.py"
    import nltk

    nltk.data.path[:] = [os.environ["NLTK_DATA"]]
    data = ev.read_prompt_list(str(INPUT))
    lookup = {int(r.key): r for r in data}
    assert len(lookup) == len(data) == 541
    rows = load_json(SUB)
    assert len(rows) == len({int(z["key"]) for z in rows}) == 256
    for row in rows:
        r = lookup[int(row["key"])]
        assert row["prompt"] == r.prompt and row["instruction_id_list"] == r.instruction_id_list
        assert r.kwargs == [{k: v for k, v in z.items() if v is not None} for z in row["kwargs"]]

    def grade(key, text):
        rec = lookup[int(key)]
        check = ev.test_instruction_following_strict(rec, {rec.prompt: text})
        return bool(check.follow_all_instructions), list(map(bool, check.follow_instruction_list))

    return grade, lookup


if __name__ == "__main__":
    fetch()
    grade, lookup = scorer()
    print("IFEval subset and official prompts aligned", len(lookup))
