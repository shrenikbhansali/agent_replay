"""Recover completed GPU scoring after a gather-axis or checksum-key error.

Do not modify any GPU logits, sampling order or alignment. Verify the source
digest recorded in every chunk, and record a different digest for the reader.
The failed assembly never emitted GPU memory or package metadata.
"""

import argparse
import os
import re
import numpy as np
from tiebench import save_json, sha256_file, git_head_sha
from . import ROOT, swap_score as s, swap_data as d

ORIGINAL = "1f5520f14eb17debb8aafa15fd029b9ed7daac1e764087b7c4432cca5700e39b"


SECOND = "fb0cf0908c2d64e1efb1ebf8c25adacd492b6962f822cd4e72cc381356908e2f"


PREVIOUS_READER = "a1fc6eb03b5ac4f8ef051c9ac887d52db2ac6fd64cff92da414697a7de20bd4d"
PREVIOUS_CHECK = "aba95a97c621c1ef67cdf4ef32efc59ca70506a85e4747869a984519f810f317"


def original(plan, record):
    meta = record["postprocess"]
    assert (meta["version"], meta["reader"]) in {
        (sha256_file(__file__), plan["scoring"]),
        (PREVIOUS_CHECK, PREVIOUS_READER),
    }
    assert meta["scorer"] in (ORIGINAL, SECOND)
    assert meta["job"].isdecimal() and meta["job"] not in record["jobs"]
    assert meta["n"] == record["metrics"]["occurrences"]
    return dict(plan, scoring=meta["scorer"])


def recover(name, task):
    x, info = d.load(name, task)
    folder, batches, plan, sample = s.layout(name, task, x, info)
    file = folder / "complete.json"
    assert not file.exists()
    with np.load(folder / "anchors.npz", allow_pickle=False) as a:
        candidates = [dict(plan, scoring=k) for k in (ORIGINAL, SECOND)]
        (producer,) = [t for t in candidates if s.hx(t) == a["plan"].item()]
    values, ok, meta, metrics = s.assemble(x, folder, producer, batches, sample)
    # Flatten the references first. This path explicitly computes a margin for
    # each input, then restores the question + pair + orientation coordinates.
    single = {}
    for f, _, idx in s.chunks(folder, batches):
        raw, job = s.opened(f, idx, producer)
        assert tuple(raw.shape) == (len(idx), 4)
        for i, z in zip(idx, raw, strict=True):
            assert i not in single
            single[i] = z[0] - z[1]
    compare = np.array([single[k] for k in x["ref"][ok].flat]).reshape(
        x["ref"][ok].shape
    )
    assert (
        np.array_equal(compare, values)
        and ok.all()
        and len(single) == producer["length"]
    )
    (old,) = meta["jobs"]
    path = ROOT / f"logs/v4/judge-{name}-{task}-{old}.log"
    log = path.read_text(errors="replace")
    gpu = re.search(r"^((?:NVIDIA )?[^,\n]+), [0-9]+ MiB$", log, re.MULTILINE)
    assert gpu
    if producer["scoring"] == ORIGINAL:
        # The traceback displays current on-disk text, even for an older
        # process. Match the pinned, executing line and function instead.
        assert "line 181, in assemble" in log and "AssertionError" in log
    else:
        assert "Privacy violation: forbidden raw key '$.config.code'" in log
    post = dict(
        version=sha256_file(__file__),
        reader=plan["scoring"],
        scorer=producer["scoring"],
        job=os.environ["SLURM_JOB_ID"],
        n=values.size,
    )
    rec = dict(
        config=s.published(producer),
        postprocess=post,
        head=git_head_sha(),
        metrics=metrics,
        gpu=gpu[1],
        peak=None,
        seconds=None,
        job=old,
        torch=None,
        transformers=None,
        **meta,
    )
    assert original(plan, rec) == producer
    save_json(file, rec)
    print(
        name,
        task,
        old,
        "recovered",
        values.shape,
        "scores from",
        len(single),
        "unique inputs",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=d.SUBJECTS)
    p.add_argument("task", choices=d.TASKS)
    recover(**vars(p.parse_args()))
