"""Descriptive length check. Reads development labels and completed trajectory files only."""

from collections import Counter
from pathlib import Path
import json

import numpy as np
from tiebench import sha256_file, hx
from . import recognition_length as study
from . import recognition_proposals as p
from .recognition_inputs import PRIVATE
from .math_data import numeric, boxed


def load():
    goldpath = PRIVATE / "math-keys.json"
    assert (
        sha256_file(goldpath)
        == json.loads((p.WORK / "manifest.json").read_bytes())["labels"]
    )
    data = {}
    hashes = {}
    for key in p.BATCH:
        for shard in range(4):
            f = study.HOME / key / f"{shard}.json"
            output = json.loads(f.read_bytes())
            hashes[f"{key}-{shard}"] = sha256_file(f)
            rows = study.tasks(key, shard)
            assert output["cfg"] == study.config(key, shard, rows)
            assert output["digest"] == hx(output["rows"])
            for row, d in zip(rows, output["rows"], strict=True):
                assert all(row[k] == d[k] for k in ("id", "draw", "seed"))
                data[key, d["id"], d["draw"]] = d
    assert len(data) == len({r["seed"] for r in data.values()}) == 1024
    return data, json.loads(goldpath.read_bytes()), hashes


def report():
    data, gold, hashes = load()
    ids = sorted(set(u for _, u, _ in data))
    assert len(ids) == 256
    generators = list(p.BATCH)
    groups = {g: [(g, j) for j in (0, 1)] for g in generators}
    groups["mixed"] = [(g, 0) for g in generators]
    base = {}
    out = {}
    weights = np.random.default_rng(253001).multinomial(
        256, np.ones(256) / 256, size=10000
    )
    for c, cut in enumerate(study.CUTS):
        prop = {key: Counter() for key in generators}
        scores = {}
        for (key, u, j), d in data.items():
            text = d["prefixes"][c]
            value = numeric(boxed(text))
            ended = d["n"] < cut
            ok = value is not None and gold[u] == value
            parsed = value is not None
            single = text.count("\\boxed{") == 1
            scores[key, u, j] = ok, ended and parsed, single
            prop[key].update(
                total=1,
                correct=int(ok),
                finished=int(ended),
                parsed=int(parsed),
                one_box=int(single),
                single_box_correct=int(single and ok),
                tokens=min(d["n"], cut),
            )
        pairs = {}
        for label, members in groups.items():
            flags = []
            count = Counter()
            for u in ids:
                a, b = [scores[key, u, j] for key, j in members]
                one = a[0] != b[0]
                clean = one and a[1] and b[1]
                count.update(
                    conflicts=int(one),
                    finished_parsed=int(clean),
                    also_single=int(clean and a[2] and b[2]),
                )
                flags.append(int(clean))
            series = np.array(flags)
            base.setdefault(label, series)
            diff = series - base[label]
            count.update(gained=int((diff > 0).sum()), lost=int((diff < 0).sum()))
            pairs[label] = dict(
                **count,
                change_pp=100 * diff.mean(),
                paired90_pp=(
                    100 * np.quantile(weights @ diff / 256, [0.05, 0.95])
                ).tolist(),
            )
        out[cut] = dict(proposals=prop, pairs=pairs)
    return dict(
        script=sha256_file(Path(__file__)), sources=hashes, stems=len(ids), cuts=out
    )


if __name__ == "__main__":
    result = report()
    p.put(study.HOME / "aggregate.json", result)
    print(json.dumps(result["cuts"], indent=2))
