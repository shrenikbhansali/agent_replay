"""Reassemble both leaderboards under identical legal opponent assignments."""

import argparse

import numpy as np
from tiebench import save_json, sha256_file, load_json
from . import swap_data as d, report_swap as grids, style_data
import anchored
import champion as ch
import check_champion as cc
import joint_orders as j

PLAN = "7309d3042572fad6f72e24e6d3ab1d5f172a02347565aef572385bdf5194b1a5"
GRID = "77b763e376a6f4474d0c1b243d0373e72ace71e8d964917f75fc316f0840551a"
LEADERS = "425347c6a77230b8ce8ee9d273a2a15c823b18f60b0d2870547455af78dbe4fd"
ROOT = d.VISIBLE / "incumbents"


def tables(task):
    assert sha256_file(d.ROOT / "prereg/v4_incumbents.md") == PLAN
    f, earlier = d.VISIBLE / "joint.json", d.VISIBLE / "leaders.json"
    assert sha256_file(f) == GRID and sha256_file(earlier) == LEADERS
    prior = load_json(earlier)["results"][task]
    raw, names, _, evidence = grids.joint()
    assert evidence == load_json(f)["source"] and prior["names"] == names
    x, _ = style_data.ppe.load(d.d.PPE, task)
    joint = j.pack(x, grids.apply(raw, "primary")[task])
    scalar, nick, den = cc.matrices(d.d.PPE, task, "official")
    who, b = ch.problem(d.d.PPE, task, "official")
    assert who == nick and den == b["den"]
    board = anchored.aligned(joint, scalar, names)
    assert board["den"] == 4 * den and np.array_equal(board["ref"], b["p"])
    assert np.array_equal(board["slots"], b["slots"])
    for group in [board, b]:
        assert np.array_equal(group["start"], board["start"])
    assert prior["original"] == ch.record(board, board["original"])
    anchor = load_json(d.VISIBLE.parent / "champions" / (task + "_official.json"))
    assert anchor["original"] == ch.record(b, b["original"])
    return (joint, names, board["den"]), (scalar, nick, den)


def study(task, check=False):
    joint, scalar = tables(task)
    out = {}
    for direction, (rows, names, den), (refs, other, scale) in [
        ("joint", joint, scalar),
        ("scalar", scalar, joint),
    ]:
        b = anchored.aligned(rows, refs, names)
        b["den"] = den
        scopes = (
            ("free", "local", "aggregate") if direction == "joint" else ("aggregate",)
        )
        for scope in scopes:
            tag = direction + "_" + scope
            print(task, tag, "starting", flush=True)
            doc, cache = anchored.report(
                b, scope, 55, (2, 1) if direction == "joint" else (1,)
            )
            test = anchored.verify(rows, refs, den, doc, cache)
            print(task, tag, test, doc["tries"], flush=True)
            if cache:
                ch.store(d.LOCAL / "incumbents", task + "_" + tag, cache)
            out[tag] = dict(
                models=names, references=other, den_ref=scale, search=doc, verified=test
            )
    report = dict(
        plan=PLAN,
        grid=GRID,
        leaders=LEADERS,
        task=task,
        routine=sha256_file(__file__),
        solver=sha256_file(anchored.__file__),
        results=out,
    )
    path = ROOT / (task + "_switches.json")
    if not check:
        save_json(path, report)
    assert load_json(path) == report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=d.PPE)
    p.add_argument("--check", action="store_true")
    study(**vars(p.parse_args()))
