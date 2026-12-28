"""Prospective replay of all published GPQA witnesses. No optimization."""

import argparse
from itertools import permutations
import numpy as np
from tiebench import load_json, save_json, sha256_file
from . import repeat_score as scorer, reference_totals as ref
import anchored
import replay
import swap

q = scorer.q
d = ref.d
ch = ref.ch
NAMES = list(d.PRIMARY)
TASK = q.TASK
N = len(NAMES)
DEN = 10240
REV = "8645b86508c13167af667307f02bc7535fa278330eab7cdf431034524c294633"
WITNESSES = {
    "lead": (458, "25b0caa6a5a963697a422cafefdef624e93185b642d4cdcccde8df1a3cda0383"),
    "all": (88, "954e6effbf7bd847416f5003e1928f72e4c680e43c2933825f3b45c21d532b5c"),
}


def grids(mode):
    q.verify_protocol()
    assert sha256_file(d.VISIBLE / "leaders.json") == ref.LEADERS
    assert mode in ("original", *q.MODES) and TASK == "gpqa"
    old = load_json(d.VISIBLE / "joint.json")
    before = []
    after = []
    evidence = {}
    for name in NAMES:
        first, ok, source = scorer.s.check(name, TASK)
        assert ok.all() and old["source"][name + "_" + TASK] == source
        new = first
        evidence[name] = dict(original=source)
        if mode != "original":
            new, key = scorer.check(name, mode)
            proof = load_json(scorer.destination(name, mode))
            assert proof["anchors"]["n"] == 32 and proof["metrics"]["complete"] == 512
            evidence[name].update(
                trial=key,
                anchors=proof["anchors"],
                metrics=proof["metrics"],
                enrolled=proof["config"]["enrolled"],
            )
        assert new.shape == first.shape == (512, 5, 5, 2)
        before.append(first)
        after.append(new)
    a, b = [
        np.stack(x, axis=4) * np.array([1, -1])[None, None, None, :, None]
        for x in (before, after)
    ]
    return (
        (1 + np.sign(a)) / 2,
        (1 + np.sign(b)) / 2,
        replay.repeatability(a, b),
        evidence,
    )


def validate_board(source, old, now):
    rows, b = ref.j.merge([ref.j.pack(source, old)])
    if old is now or np.array_equal(old, now):
        board = b
    else:
        _, board = ref.j.merge([ref.j.pack(source, now)])
    assert board["den"] == b["den"] == DEN
    for tag in ("start", "original", "slots", "rows"):
        assert np.array_equal(board[tag], b[tag])
    scalar, _, den = ref.cc.matrices(d.d.PPE, TASK, "official")
    r = anchored.aligned(rows, scalar, NAMES)
    assert np.array_equal(r["start"], b["start"]) and den * 4 == DEN
    assert np.array_equal(r["target"], r["ref"][r["original"]].sum(0))
    return b, board, r


def frozen(key):
    with np.load(d.LOCAL / (key + ".npz"), allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def evaluate(b, board, r, y, assertion, *, calibrated=True, target=None):
    assert y.dtype.kind in "iu" and y.shape == (512,)
    ids = b["start"] + y
    assert np.array_equal(b["rows"][ids], np.arange(len(y)))
    if calibrated:
        assert np.array_equal(r["ref"][ids].sum(0), r["target"])
    assert ch.record(b, ids, target) == assertion
    rec = ch.record(board, ids, target)
    assert rec["fingerprint"] == assertion["fingerprint"]
    return rec


def benchmark(rule, b, board, r, actual):
    margin, stamp = WITNESSES[rule]
    stem = f"gpqa_{rule}_{margin}_6"
    path = ref.ROOT / "margins" / (stem + ".json")
    assert sha256_file(path) == stamp
    doc = load_json(path)
    assert doc["judges"] == NAMES and not doc["missing"] and doc["requested"] == margin
    assert doc["score"] == r["target"].tolist() and doc["den"] == DEN
    cache = {}
    for s in range(doc["shards"]):
        part = frozen(f"margins6/{stem}_{s}")
        assert cache.keys().isdisjoint(part)
        cache.update(part)
    assert set(cache) == set(map(str, range(720)))
    rows, orders = [], []
    for i, (t, u) in enumerate(
        zip(permutations(range(N)), doc["witnesses"], strict=True)
    ):
        case = u.copy()
        assert case.pop("order") == list(t)
        gaps = case.pop("gaps")
        assert min(gaps) > 0 and (min(gaps) if rule == "all" else gaps[0]) >= margin
        assert list(-np.diff(np.array(case["points"])[list(t)])) == gaps
        record = evaluate(b, board, r, cache[str(i)], case)
        rows.append(record["points"])
        orders.append(t)
    result = replay.compare(rows, orders, actual["points"], margin)
    return dict(**result, proof=stamp)


def other_cases(b, board, r, actual):
    doc = load_json(d.VISIBLE / "leaders.json")["results"][TASK]
    assert doc["original"] == ch.record(b, b["original"]) and doc["names"] == NAMES
    choices = frozen("leaders/gpqa")
    cases = []
    for j, arm in enumerate(doc["targets"]):
        y = choices[f"best_{j}"]
        rec = evaluate(b, board, r, y, arm["best"], calibrated=False, target=j)
        cases.append(
            dict(selected=rec, released=ch.record(board, board["original"], j))
        )
    assert len(cases) == N
    path = ref.ROOT / "gpqa_joint_aggregate.json"
    assert sha256_file(path) == REV
    # First attainable lead in the pre-existing reversal experiment.
    u = load_json(path)["search"]["tests"]["reverse_20"]
    y = frozen("calibrated/gpqa_joint_aggregate")["reverse_20"]
    rev = evaluate(b, board, r, y, u["example"])
    order = [i for i, _ in u["pairs"]] + [u["pairs"][-1][1]]
    assert order == np.argsort(doc["original"]["points"]).tolist()
    return dict(
        unrestricted=cases,
        reversal=dict(
            target=order,
            selected=rev,
            metrics=replay.describe([rev["points"]], [order]),
            released=replay.describe([actual["points"]], [order]),
        ),
    )


def report(mode, check):
    early, later, delta, inputs = grids(mode)
    source, _ = ref.style_data.ppe.load(d.d.PPE, TASK)
    b, board, r = validate_board(source, early, later)
    original = ch.record(board, board["original"])
    edge = other_cases(b, board, r, original)
    panels = {k: benchmark(k, b, board, r, original) for k in WITNESSES}
    if mode == "original":
        assert all(z["test"]["orders"] == 720 for z in panels.values())
        assert panels["lead"]["test"]["margin"]["lead"] == 720
        assert panels["all"]["test"]["margin"]["all"] == 720
    thresholds = dict(
        lead=panels["lead"]["test"]["winners"] >= 684,
        order=panels["all"]["test"]["orders"] >= 648,
    )
    above = {
        k: z["test"]["winners"] > z["released"]["winners"] for k, z in panels.items()
    }
    criteria = (
        thresholds if mode == "repeat" else above if mode == "instruction" else {}
    )
    variance = swap.summary(swap.panel(later), list(range(N)))
    if mode == "original":
        original_var = load_json(d.VISIBLE / "joint.json")["results"]["primary"][TASK][
            "lists"
        ]["all"]
        for k in variance["moments"]:
            np.testing.assert_allclose(
                variance["moments"][k], original_var["moments"][k]
            )
    out = dict(
        plan=q.PROTOCOL,
        grid=ref.GRID,
        leaders=ref.LEADERS,
        reversal=REV,
        mode=mode,
        routines=[
            sha256_file(s)
            for s in (
                __file__,
                replay.__file__,
                swap.__file__,
                ref.j.__file__,
                ch.__file__,
                anchored.__file__,
            )
        ],
        models=NAMES,
        score_unit=DEN,
        checks=inputs,
        grid_changes=delta,
        results=panels,
        released=original,
        extra=edge,
        criteria=criteria,
        diagnostic=ref.grids.static(later),
        design=variance,
    )
    path = q.ROOTOUT / (mode + ".json")
    if not check:
        save_json(path, out)
    assert out == load_json(path)
    for k, panel in panels.items():
        z = panel["test"]
        print(mode, k, z["winners"], z["orders"], z["pair_counts"])
    print("criteria", criteria, sha256_file(path))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("original", *q.MODES))
    p.add_argument("--check", action="store_true")
    report(**vars(p.parse_args()))
