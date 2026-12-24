"""Cross-check the letter benchmark and compare the two independent solver calls."""
import os
from pathlib import Path
import sys

import numpy as np

import letters1225 as z
import report1224 as base
from report1224 import load, freeze, sha, c, MODELS, N, w, GOLD


def paired(panels):
    new = z.engine().bank()
    old = w.bank()
    key = c.keys()
    for env, part in panels.items():
        a = np.array([new[env][m] for m in MODELS])
        b = np.array([old[env][m] for m in MODELS])
        valid = (np.minimum(a, b).min(0) >= 0)
        section = (a == b).all(axis=0) & valid
        part["same_proposals"] = section.astype(int).tolist()
        part["neither_AB"] = (a.min(axis=0) > 1).astype(int).tolist()
        unique = (a == key[env]).sum(axis=0) == 1
        original = (b == key[env]).sum(axis=0) == 1
        part["changes"] = dict(overlap=int((unique & original & valid).sum()),
                               same=int((unique & section).sum()), valid=int(valid.sum()),
                               agreement=[int(((x == y) & valid).sum()) for x, y in zip(a, b)])
        assert N[env] == len(part["same_proposals"]) == len(part["neither_AB"])
    return panels


def report(name, tags):
    reader = z.engine()
    panels, drafts, grid, runs = base.collect(tags, reader, "letters1225")
    panels = paired(panels)
    result = base.analyze(panels, grid)
    if name == "all":
        assert len(result["results"]) >= 12
        assert all(result["thresholds"][k]["0"] is not None for k in ("sql", "math"))
    sources = {w.e.localpath(p): sha(p) for p in (Path(__file__), Path(base.__file__))}
    for _, family, role in set(k[1:] for k in grid):
        sources.update(reader.pins(family, role))
    freeze(z.OUT/(name+".json"), dict(**result, runs=runs, panels=panels, drafts=drafts, sources=sources,
        binary=base.BINARY, serialized="Base64, zlib, row major flags uint8 LSB first, then p(correct)*1e7 as uint32 LE",
        job=os.environ["SLURM_JOB_ID"]))


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "test":
        base.test()
        assert z.engine().OUT != w.OUT
        print("Independent file inventories verified.")
    elif sys.argv[1] == "offers":
        panels, _ = base.membership(z.engine())
        for env, values in paired(panels).items():
            print(env, values["changes"])
    else:
        report(sys.argv[1], sys.argv[2:])
