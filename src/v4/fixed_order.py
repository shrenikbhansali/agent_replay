"""Verified reversals with every reference model's score fixed."""

import argparse
from tiebench import sha256_file, load_json, save_json
from . import reference_totals as ref
import anchored
import fixed_scores as fs
import champion as ch


def run(task, who, scope, check):
    joint, scalar = ref.tables(task)
    (rows, names, den), (other, anchors, scale) = (
        (joint, scalar) if who == "joint" else (scalar, joint)
    )
    b = anchored.aligned(rows, other, names)
    b["den"] = den
    slug = f"{task}_{who}_{scope}"
    here = ref.ROOT / f"{slug}.json"
    search, cache = fs.evaluate(b, rows, other, scope, seconds=32)
    ch.store(ref.d.LOCAL / "calibrated", slug, cache)
    doc = dict(
        task=task,
        who=who,
        scope=scope,
        protocol=ref.PLAN,
        grid=ref.GRID,
        leaders=ref.LEADERS,
        sources=[
            sha256_file(s)
            for s in (__file__, ref.__file__, fs.__file__, anchored.__file__)
        ],
        names=names,
        anchors=anchors,
        scale=scale,
        search=search,
    )
    if not check:
        save_json(here, doc)
    assert load_json(here) == doc
    print(sha256_file(here))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=ref.d.PPE)
    p.add_argument("who", choices=("joint", "scalar"))
    p.add_argument("scope", choices=("local", "aggregate"))
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
