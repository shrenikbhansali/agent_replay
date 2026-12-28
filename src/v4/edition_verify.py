"""Independent certification entry point. Keep the sealed GPU producer byte-stable.

The original export called a SHA256 digest "completion", reserved for raw text.
The verifier uses "record_hash". This is the only change in check().
"""
import os
import argparse

import numpy as np
from tiebench import load_json, save_json, sha256_file, hx
from .edition_score import prepare, destination, s, r, d


def check(arm, phase, task, writing=False):
    x, plan, folder, batches, sample = prepare(arm, phase, task)
    f = folder / "complete.json"
    saved = load_json(f)
    assert saved["config"] == plan
    v, ok, meta, metrics = s.assemble(x, folder, plan, batches, sample)
    assert saved["metrics"] == metrics and all(saved[k] == m for k, m in meta.items())
    assert ok.all() and v.shape == (len(ok), 5, 1 if phase == "prior" else 5, 2)
    src = np.full(plan["length"], np.nan)
    for p, groups, ids in s.chunks(folder, batches):
        with np.load(p, allow_pickle=False) as a:
            ix = a["doc"]
            assert np.isnan(src[ix]).all()
            src[ix] = a["values"][:, 0] - a["values"][:, 1]
        for g in groups:
            tokens, mask, pos = r.padded(x, g, -1)
            for j, i in enumerate(g):
                expect = x["tokens"][x["offset"][i] : x["offset"][i + 1]]
                assert np.array_equal(tokens[j, mask[j] == 1], expect)
                assert np.array_equal(pos[j, -len(expect) :], np.arange(len(expect)))
    assert np.isfinite(src).all() and np.array_equal(v, src[x["ref"]])
    info = dict(
        config=plan,
        record_hash=sha256_file(f),
        metrics=metrics,
        anchors=meta["comparison"],
        jobs=meta["jobs"],
        producer=saved["job"],
        chunks=hx(meta["files"]),
    )
    path = destination(arm, phase, task)
    if writing and not path.exists():
        job = os.environ["SLURM_JOB_ID"]
        assert job != saved["job"] and job not in meta["jobs"]
        save_json(path, dict(**info, verifier=job))
    doc = load_json(path)
    witness = doc.pop("verifier")
    assert witness != saved["job"] and witness not in meta["jobs"] and doc == info
    print("verified", arm, phase, task, sha256_file(path))
    return v, sha256_file(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["check"])
    p.add_argument("arm", choices=d.PAIRS)
    p.add_argument("phase", choices=d.PHASES)
    p.add_argument("tasks", nargs="+", choices=d.TASKS)
    a = p.parse_args()
    for t in a.tasks:
        check(a.arm, a.phase, t, True)
