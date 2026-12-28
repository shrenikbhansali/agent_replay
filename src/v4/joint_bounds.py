"""Screen every complete permutation with an exact dual certificate per ranking."""

import argparse
from tiebench import load_json, save_json, sha256_file
from . import reference_totals as ref
import anchored
import ranking_bound as rb

PLAN = "5b48c2436676ff368caedc0378b47336892f71be99f6424b2e2a0a55f6248cc1"


def study(task, check):
    assert sha256_file(ref.d.ROOT / "prereg/v4_joint_margins.md") == PLAN
    (rows, models, den), (refs, names, scale) = ref.tables(task)
    b = anchored.aligned(rows, refs, models)
    dest = ref.ROOT / f"{task}_upper.json"
    doc = load_json(dest)["bounds"] if check else rb.bounds(b)
    verified = rb.verify(rows, refs, doc)
    print(task, verified)
    summary = dict(
        task=task,
        protocol=PLAN,
        grid=ref.GRID,
        leaders=ref.LEADERS,
        implementation_digests=[
            sha256_file(s)
            for s in (__file__, rb.__file__, ref.__file__, anchored.__file__)
        ],
        models=models,
        den=den,
        reference_labels=names,
        reference_den=scale,
        reference=b["target"].tolist(),
        bounds=doc,
        summary=verified,
    )
    if not check:
        save_json(dest, summary)
    assert load_json(dest) == summary
    print(sha256_file(dest))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("gpqa", "ifeval"))
    p.add_argument("--check", action="store_true")
    study(**vars(p.parse_args()))
