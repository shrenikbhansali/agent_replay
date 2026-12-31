"""Check only AceMath IPC headers and the two published scripts. No Arrow batches or JSONL."""
from pathlib import Path
import argparse
import hashlib
import json

import pyarrow as pa

ROOT = Path(__file__).resolve().parents[2]
REVISION = "4dcc58ef82ddc5915be91f9b4f2c18c8b503a0e4"
TASKS = {"gsm8k", "math500", "minerva_math", "gaokao2023en", "olympiadbench",
         "college_math", "mmlu_stem"}
SCRIPT_HASHES = {
    "evaluate_orm.py": "587d5ae6e444032aeb1c2beed57ec2120a4e722ad9ce314eaf212ac5e19c0c6e",
    "inference_benchmark.py": "363379200489f6d6b8ee2aacd5aba40c04e2f6c9a231e7588e6f9fdbedd33bb5",
}


def check_headers():
    manifest = json.loads((ROOT / "rank2/evidence/ace_inputs.json").read_text())
    assert manifest["dataset"] == "nvidia/AceMath-RewardBench" and manifest["revision"] == REVISION
    text = pa.string()
    expected = pa.schema([
        ("pred", pa.list_(text)), ("question", text), ("score", pa.list_(pa.bool_())),
        ("report", pa.list_(pa.null())), ("idx", pa.int64()), ("code", pa.list_(text)),
        ("gt_cot", text), ("gt", text),
    ])
    found = set()
    for entry in manifest["files"]:
        if not entry["file"].endswith(".arrow"):
            continue
        path = ROOT / ".bench/rank2/inputs/ace" / entry["file"]
        assert path.stat().st_size == entry["bytes"] and path.parent.name not in found
        with pa.memory_map(str(path), "r") as src:
            schema = pa.ipc.open_stream(src).schema
        assert schema.equals(expected, check_metadata=False)
        assert set(schema.metadata) == {b"huggingface"}
        meta = json.loads(schema.metadata[b"huggingface"])
        assert set(meta) == {"info"} and set(meta["info"]) == {"features"}
        assert set(meta["info"]["features"]) == set(expected.names)
        found.add(path.parent.name)
    assert found == TASKS
    print("Seven IPC schemas agree. No source-model field.")


def check_scripts():
    import requests
    base = f"https://huggingface.co/datasets/nvidia/AceMath-RewardBench/resolve/{REVISION}"
    for name, expected in SCRIPT_HASHES.items():
        response = requests.get(f"{base}/scripts/{name}", timeout=30)
        response.raise_for_status()
        assert hashlib.sha256(response.content).hexdigest() == expected
    print("Two source hashes agree.")


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--check-scripts", action="store_true")
    options = args.parse_args()
    check_headers()
    if options.check_scripts:
        check_scripts()
