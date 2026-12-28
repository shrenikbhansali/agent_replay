"""Numerical checks on previously identified decisions and complete transfer paths."""

from argparse import ArgumentParser
from fractions import Fraction as Q


from tiebench import load_json, sha256_file
from . import (
    regrade_link as link,
    regrade_alternative as alt,
    regrade_verify as check,
    NEW,
)
from .order_bench import record

import keyed
import margin_transfer as guard
from public_gpqa import rebuild
from audit_question import controls


def test_row(tag, rows, new, labels, prior):
    results = {}
    for k, g in [("rows", list(range(len(rows)))), ("questions", labels)]:
        d = guard.joint(rows, new, g, 10, 1)
        all_bounds = {}
        for claim in prior[k]:
            x = guard.guard(d, claim["k"], [1, 26], Q(claim["p"]))
            all_bounds[str(x["k"])] = x
        results[k] = all_bounds
    print(
        tag,
        [(x, w["tests"]["1"]["majority"]) for x, w in results["questions"].items()],
        flush=True,
    )
    return results


def run(stage, verify):
    root = NEW / "ppe"
    _, rows, _ = rebuild(root)
    ids, _ = controls(root, rows)
    group = [None] * len(rows)
    for i, part in enumerate(ids):
        for j in part:
            assert group[j] is None
            group[j] = i
    assert all(x is not None for x in group)
    prior = load_json(link.ROOT / "demo/matching/product.json")
    spec = keyed.rebuild(root, link.pin.LOCAL)
    full = ["replay", "precision"] + (
        ["eager", "direct"] if stage in ("both", "half") else []
    )
    query = stage in ("both", "float")
    out = dict(
        receipt=link.receipt(),
        routine=sha256_file(__file__),
        stage=stage,
        tests={},
        bounds={},
        sources={},
    )
    first = None
    edges = {}
    for tag in full:
        value, _, _, _ = check.get(spec, tag)
        freq, tests, credits = keyed.compare(spec, value)
        changes = {r for r, v in tests.items() if v[2] != v[3]}
        meta = link.PUBLIC / f"verified_{tag}.json"
        doc = load_json(meta)
        assert (
            len(changes) == doc["changes"]["unique"]
            and sum(freq[r] for r in changes) == doc["changes"]["changes"]
        )
        out["sources"][tag] = sha256_file(meta)
        if first is None:
            assert len(changes) == 4
            first = sorted(changes)
            out["comparisons"] = [
                dict(
                    row=r[0],
                    question=group[r[0]],
                    occurrences=freq[r],
                    correct_left=r[3],
                )
                for r in first
            ]
            out["tests"]["public"] = [
                dict(gap=tests[r][0], hit=tests[r][2]) for r in first
            ]
        out["tests"][tag] = [dict(gap=tests[r][1], hit=tests[r][3]) for r in first]
        edges[tag] = tests
        if tag in ("direct", "eager"):
            new = [x.copy() for x in rows]
            for v, t in zip(new, credits, strict=True):
                v[:, 10] = t
            results = test_row(tag, rows, new, group, prior)
            for panel, v in results.items():
                probe = doc[panel + "_support"]
                assert v["1"]["worst_loss"] == probe["worst_loss"]
                if "strict_upper" in probe["1"]:
                    assert Q(v["1"]["tests"]["1"]["upper"]) <= Q(
                        probe["1"]["strict_upper"]
                    )
                for k, z in v.items():
                    if "strict_exact" in probe[k]:
                        assert (
                            z["tests"]["1"]["lower"]
                            == probe[k]["strict_exact"]
                            == z["tests"]["1"]["upper"]
                        )
            out["bounds"][tag] = results
    target = edges["replay"]
    near = {
        r
        for r, v in target.items()
        if min(abs(v[0]), abs(v[1])) <= 0.02 or v[2] != v[3]
    }
    assert set(first) <= near
    out["methods"] = {
        a: dict(
            versus_original=sum(v[3] != v[2] for v in tests.values()),
            versus_replay=sum(v[3] != target[r][3] for r, v in tests.items()),
            ties=sum(v[1] == 0 for v in tests.values()),
            agreements_on_four=sum(tests[r][3] == target[r][3] for r in first),
            outside=sum(r not in near and v[3] != v[2] for r, v in tests.items()),
        )
        for a, tests in edges.items()
    }
    out["examined"] = len(near)
    if query:
        data, receipt = alt.verify("float")
        out["float_receipt"] = receipt
        assert keyed.narrow(spec, target) == set(data)
        slots = {}
        for (i, t, c), h in spec["keys"].items():
            slot = spec["records"][i][3][t][c]
            if h in data:
                assert slots.setdefault((i, slot), data[h]) == data[h]

        def decision(r):
            i, u, v, left = r
            diff = slots[i, u] - slots[i, v]
            return dict(gap=diff, hit=int((diff > 0) if left else (diff >= 0)))

        z = {r: decision(r) for r in sorted(near)}
        out["tests"]["float"] = [z[r] for r in first]
        out["near"] = dict(
            compared=len(z),
            versus_original=sum(v["hit"] != target[r][2] for r, v in z.items()),
            ties=sum(v["gap"] == 0 for v in z.values()),
            agreements_on_four=sum(z[r]["hit"] == target[r][3] for r in first),
            versus={
                tag: sum(z[r]["hit"] != t[r][3] for r in z) for tag, t in edges.items()
            },
        )
    print(stage, out["methods"], out.get("near", {}), flush=True)
    print({k: [v["gap"] for v in e] for k, e in out["tests"].items()}, flush=True)
    record(link.PUBLIC / f"signs_{stage}.json", out, verify)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("stage", choices=("base", "float", "half", "both"))
    p.add_argument("--check", action="store_true")
    q = p.parse_args()
    run(q.stage, q.check)
