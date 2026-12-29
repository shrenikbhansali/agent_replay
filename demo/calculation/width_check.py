"""Recompute gap changes and simultaneous intervals from paired binary grades."""

from argparse import ArgumentParser
from pathlib import Path
import json
from hashlib import sha256
import numpy as np
import pass_length_metrics as metric

HERE = Path(__file__).resolve().parent
MODELS = ("o37", "qwen3")


def analyze():
    for row in (HERE / "SHA256SUMS").read_text().splitlines():
        digest, file = row.split()
        assert file == Path(file).name
        assert digest == sha256((HERE / file).read_bytes()).hexdigest()
    answers = {}
    masks = []
    for model in MODELS:
        with np.load(HERE / (model + ".npz"), allow_pickle=False) as f:
            data = dict(f)
        eligible = data.pop("eligible")
        assert eligible.shape == (256,) and eligible.sum() == 149
        assert all(
            x.shape == (3, 2, 2, 2, 256) and x.dtype == np.uint8 for x in data.values()
        )
        masks.append(eligible)
        r = metric.report(data, eligible, 197603)
        answers[model] = r
        for test in ("full", "pair", "interaction"):
            a = r["primary"][test]
            b = a if test == "interaction" else a["effect"]
            print(model, test, *(round(v, 2) for v in [b["mean"], *b["joint"]]))
        print("full", r["full_supported"], "difference", r["difference_supported"])
    assert np.array_equal(*masks)
    return answers


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--write", type=Path)
    output = parser.parse_args().write
    a = analyze()
    if output:
        output.write_text(
            json.dumps(a, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
