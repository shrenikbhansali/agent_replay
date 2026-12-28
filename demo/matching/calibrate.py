"""Ask for an order of six joint judges at the original thirteen scalar scores.

Without --grid this is a lookup in the published aggregate certificates, not
an independent check against private raw scores. With --grid reconstruct legal
tests and check the integer upper bound and a new integral assignment locally.
"""

from argparse import ArgumentParser
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[2] / "results/v4/matching/swap"
NAMES = ["o37", "qwen3", "q314", "ms24", "gr8", "o332"]
LETTER = "ABCDEF"


def get(path, expected=None):
    raw = path.read_bytes()
    if expected and sha256(raw).hexdigest() != expected:
        raise ValueError(f"Changed input {path}")
    return json.loads(raw)


def records(task, rule, order):
    if sorted(order) != list(LETTER):
        raise ValueError("Each of ABCDEF must occur exactly once")
    ix = [LETTER.index(i) for i in order]
    offset = list(permutations(range(6))).index(tuple(ix))
    root = RESULTS / "incumbents"
    upper_path = root / f"{task}_upper.json"
    limits = get(upper_path)
    gap = limits["summary"][rule]["min"]
    evidence = get(root / "margins" / f"{task}_{rule}_{gap}_6.json")
    assert evidence["task"] == task and evidence["rule"] == rule
    assert evidence["requested"] == evidence["upper"] == gap and not evidence["missing"]
    assert evidence["judges"] == NAMES and evidence["score"] == limits["reference"]
    get(upper_path, evidence["proof"])
    leaders = get(RESULTS / "leaders.json", evidence["leaders"])
    fixed = get(RESULTS.parent / f"champions/{task}_official.json")
    assert fixed["original"]["points"] == evidence["score"]
    assert leaders["results"][task]["names"] == NAMES
    base = leaders["results"][task]["original"]["points"]
    item = evidence["witnesses"][offset]
    limit = limits["bounds"][rule][offset]
    assert item["order"] == ix == limit["order"]
    gaps = [item["points"][i] - item["points"][j] for i, j in zip(ix, ix[1:])]
    assert gaps == item["gaps"] and min(gaps) > 0
    assert gap <= (gaps[0] if rule == "lead" else min(gaps)) <= limit["upper"]
    assert limit["upper"] == limit["numerator"] // limit["denominator"]
    return limits, evidence, base, item


def remeasure(cache, grid, task, rule, order, target, limits, seconds):
    import numpy as np
    import ppe
    import joint_orders as jo
    import check_champion as cc
    import anchored
    import fixed_scores as fs
    import ranking_bound as rb
    import ranking_witness as rw

    x, _ = ppe.load(cache, task)
    cells = np.load(grid, allow_pickle=False)
    if cells.shape != (512, 5, 5, 2, 6) or not np.isin(cells, [0, 0.5, 1]).all():
        raise ValueError("Expected 512 x 5 x 5 x 2 x 6 grades in {0,0.5,1}")
    rows = jo.pack(x, cells)
    refs, names, den = cc.matrices(cache, task, "official")
    b = anchored.aligned(rows, refs, NAMES)
    assert b["target"].tolist() == limits["reference"]
    assert names == limits["reference_labels"] and den == limits["reference_den"]
    ix = [LETTER.index(i) for i in order]
    verified = False
    try:
        assert rb.verify(rows, refs, limits["bounds"]) == limits["summary"]
        verified = True
    except AssertionError:
        print("The published dual certificates do not match this numerical grid.")
    if verified:
        print("Rechecked all 1,440 integer bounds on this grid.")
    pairs = list(zip(ix, ix[1:]))
    req = [target] * 5 if rule == "all" else [target] + [1] * 4
    indices, row, first, r = fs.residual(b, "aggregate")
    d = fs.matrix(b["p"][indices], pairs)
    proof = fs.bound(row, first, r, d, req)
    y = info = None
    if proof["upper"] >= 0:
        sol, _ = fs.feasible(row, first, r, d, req, seconds)
        if sol is not None:
            y = indices[sol] - b["start"]
            info = rw.champion.record(b, b["start"] + y)
    outcome = fs.inspect(rows, refs, b, "aggregate", pairs, req, proof, info, y)
    print(f"Local target of {target} units with 13 totals preserved is {outcome}.")
    if y is not None:
        checked = rw.inspect(rows, refs, b, y, rule, ix, target)
        print("Local points", checked["points"])
        print("Local ordered gaps", checked["gaps"])
    return outcome


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("gpqa", "ifeval"))
    p.add_argument(
        "order",
        help="A OLMo-7B, B Qwen-8B, C Qwen-14B, D Mistral-24B, E Granite-8B, F OLMo-32B",
    )
    p.add_argument("--rule", choices=["all", "lead"], default="all")
    p.add_argument(
        "--grid", type=Path, help="Optional private array of 0, 0.5, 1 credits."
    )
    p.add_argument(
        "--cache", type=Path, help="Directory containing the public PPE archive."
    )
    p.add_argument("--seconds", type=int, default=30)
    a = p.parse_args()
    if not __debug__:
        p.error("Run without -O to retain the checks.")
    if bool(a.grid) != bool(a.cache):
        p.error("--grid and --cache go together.")
    q, doc, base, w = records(a.task, a.rule, a.order)
    print("Stored scores, conditional on the paper's frozen grids")
    print("13 scalar totals held fixed out of", doc["reference_den"])
    print(*doc["score"])
    print("Joint judge units out of", doc["den"])
    print("Judge             Released    New")
    for i in w["order"]:
        print(f"{LETTER[i]} {NAMES[i]:12s} {base[i]:9} {w['points'][i]:6}")
    print("Adjacent gaps in units", w["gaps"])
    print("Rows changed", w["row_edits"], "opponents changed", w["slot_edits"])
    print("Worst-order guarantee", doc["requested"], "units")
    print("Witness fingerprint", w["fingerprint"])
    if a.grid:
        remeasure(
            a.cache, a.grid, a.task, a.rule, a.order, doc["requested"], q, a.seconds
        )


if __name__ == "__main__":
    main()
