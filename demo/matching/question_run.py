"""Apply the uniform-product question check to all ten task/roster panels."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as Q
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from question_law import study

FACES = [Q(2, 3), Q(1, 2), Q(11, 20), Q(3, 5), Q(7, 10), Q(3, 4)]


def load(folder, key, header):
    p = folder / (key + ".npz")
    assert sha256(p.read_bytes()).hexdigest() == header["sha"]
    with np.load(p, allow_pickle=False) as data:
        rows = np.split(data["options"].astype(np.int64), np.cumsum(data["sizes"])[:-1])
        ref = sum(x[j] for x, j in zip(rows, data["index"], strict=True))
        assert np.array_equal(ref, header["reference"])
    return rows


def questions(root, t):
    p = root / (t + ".npz")
    if p.exists():
        with np.load(p, allow_pickle=False) as data:
            return data["groups"].tolist()
    return json.loads((root / "questions.json").read_bytes())[t]


def run(job):
    root, labeldir, key, entry = job
    a, b = entry["order"][:2]
    t = key.split("_", 1)[1]
    z = study(
        load(root, key, entry),
        questions(labeldir, t),
        a,
        b,
        [1, (entry["denominator"] + 99) // 100],
        FACES,
        [3, 6],
    )
    head = z["rules"][0]
    print(
        key,
        z["questions"],
        head["tests"]["1"]["all"],
        str(float(Q(z["upper"]["1"]))),
        flush=True,
    )
    return key, z


def tasks(tables, root, labeldir):
    for name, head in tables.items():
        if name.startswith(("original_", "joint_")) and "_rmb_" not in name:
            yield root, labeldir, name, head


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Please enable assertions.")
    parser = ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("groups", type=Path)
    parser.add_argument("--save", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--jobs", type=int, default=1)
    a = parser.parse_args()
    tables = json.loads((a.root / "panels.json").read_bytes())
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        z = dict(ex.map(run, tasks(tables, a.root, a.groups)))
    assert len(z) == 10
    if a.save:
        if not a.check and not a.save.exists():
            with a.save.open("x") as f:
                f.write(json.dumps(z, indent=1, sort_keys=True) + "\n")
        assert z == json.loads(a.save.read_bytes())
        print("verified", a.save.name)
