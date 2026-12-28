"""Verify difficulty-preserving rank families and instantiate any desired order.

No optimizer. Compute the 8,190 capacities with integer arithmetic. Do independent
endpoint assignment by matching edges to the required decision slots.
"""

import argparse
from collections import Counter
import itertools
import json
from math import factorial
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import ppe
import check_champion as cc


def assign(common, edges, target):
    """Choose one endpoint of each edge. Return None when target is infeasible."""
    m = len(common)
    if len(target) != m or sum(target) - sum(common) != len(edges):
        return None
    need = [int(t) - int(c) for c, t in zip(common, target, strict=True)]
    if min(need) < 0:
        return None
    port = [[] for _ in range(m)]

    def augment(k, seen):
        for node in edges[k]:
            if node in seen:
                continue
            seen.add(node)
            if len(port[node]) < need[node]:
                port[node].append(k)
                return True
            for j, h in enumerate(port[node]):
                if augment(h, seen):
                    port[node][j] = k
                    return True
        return False

    for k in range(len(edges)):
        if not augment(k, set()):
            return None
    place = [-1] * len(edges)
    for i, p in enumerate(port):
        assert len(p) == need[i]
        for k in p:
            assert place[k] == -1 and i in edges[k]
            place[k] = i
    assert all(k >= 0 for k in place)
    return place


def certificate(common, edges, ladder):
    """The count depends on label subsets, never on the 13! rank permutations."""
    m = len(common)
    assert sum(common) + len(edges) == sum(ladder)
    assert all(i < j for i, j in zip(ladder, ladder[1:]))
    slack = []
    tight = 0
    for k in range(1, m):
        threshold = sum(ladder[:k])
        vals = []
        for group in itertools.combinations(range(m), k):
            ids = set(group)
            small = sum(common[j] for j in group)
            small += sum(i in ids and j in ids for i, j in edges)
            vals.append(int(threshold - small))
        slack.append(min(vals))
        tight += vals.count(0)
    return slack, tight


def metadata(root):
    path = root / "data.zip"
    assert ppe.digest(path) == ppe.SOURCES[path.name][1]
    with ZipFile(path) as archive:

        def examples(member):
            return sorted(
                ppe.loads(archive.read("data/gpqa_best_of_k/" + member + ".json")),
                key=lambda k: (k["question_id"], k["model_name"]),
            )

        docs = examples(ppe.FIRST)
        others = examples("nemotron-4-340b-reward")
    group = []
    freeze = []
    for i, (x, y) in enumerate(zip(docs, others, strict=True)):
        assert ppe.tag(x) == ppe.tag(y)
        group.append(x["model_name"])
        if not (
            len({x["response_" + str(j)] for j in range(1, 33)}) == 32
            and all(y["score_" + str(j)] != ppe.ERROR for j in range(1, 33))
            and len({frozenset(k) for k in x["sampled_conflict_pairs"]}) == 5
        ):
            freeze.append(i)
    return group, freeze


def inspect(root, file, groups, freeze, rows, names, den):
    record = json.loads(file.read_bytes())
    assert (
        record["n"] == len(rows) and record["names"] == names and record["den"] == den
    )
    assert record["program"] == ppe.digest(Path(__file__).with_name("exchanges.py"))
    assert record["difficulty"] == ppe.digest(
        Path(__file__).resolve().parents[2] / "prereg/v4_difficulty.md"
    )
    if record["orders"] == 0:
        return dict(source=ppe.digest(file), orders=0)
    assert record["orders"] == factorial(len(names))
    m = len(names)
    with np.load(root / "proofs" / ("ex_" + file.stem + ".npz")) as f:
        options = np.stack([f[k] for k in ["a", "c", "u", "v"]], axis=1)
    assert options.shape == (len(rows), 4) and options.dtype.kind == "i"
    edges = []
    base = [0] * m
    original = []
    chosen = []
    for i, ((p, j, _), (a, c, u, v)) in enumerate(zip(rows, options, strict=True)):
        assert 0 <= a < len(p) and 0 <= c < len(p)
        if file.stem.endswith("_clean") and i in freeze:
            assert a == c == j
        original.append(int(sum(p[j])))
        chosen.append(int(sum(p[a])))
        assert chosen[-1] == sum(p[c])
        if a == c:
            assert u == v == -1
        else:
            assert 0 <= u < m and 0 <= v < m and u != v
            assert all(p[a, k] - p[c, k] == int(k == u) - int(k == v) for k in range(m))
            edges.append((int(u), int(v)))
        for k in range(m):
            base[k] += int(min(p[a, k], p[c, k]))
    assert base == record["common"] and len(edges) == record["switches"]
    assert record["frozen"] == (len(freeze) if file.stem.endswith("_clean") else 0)
    assert sum(original) == sum(chosen) == sum(record["ladder"])
    d = [abs(t - u) for t, u in zip(original, chosen, strict=True)]
    assert (
        sum(z > 0 for z in d) == record["changes"]
        and sum(d) == 2 * record["moved"]
        and max(d) == record["largest"]
    )
    mode = record["restriction"]
    if mode in ("histogram", "within"):
        assert Counter(original) == Counter(chosen)
    if mode in ("generator", "within"):
        for g in set(groups):

            def select(seq):
                return [x for i, x in enumerate(seq) if groups[i] == g]

            assert sum(select(original)) == sum(select(chosen))
            if mode == "within":
                assert Counter(select(original)) == Counter(select(chosen))
    targets = record["ladder"]
    assert (
        np.diff(targets).min() >= record["step"]
        and targets[-1] - targets[-2] >= record["lead"]
    )
    cuts, tight = certificate(base, edges, targets)
    assert min(cuts) >= 0 and cuts == record["cuts"] and tight == record["tight"]
    assert record["degree"] == [sum(j in e for e in edges) for j in range(m)]
    rng = np.random.default_rng(129905)
    tests = [list(range(m)), list(reversed(range(m)))]
    tests += [rng.permutation(m).tolist() for _ in range(64)]
    for order in tests:
        goals = [targets[order.index(i)] for i in range(m)]
        solved = assign(base, edges, goals)
        assert solved is not None
        it = iter(solved)
        result = [0] * m
        for (p, _, _), (a, c, u, v) in zip(rows, options, strict=True):
            j = a if a == c or next(it) == u else c
            for k, r in enumerate(p[j]):
                result[k] += int(r)
        assert result == goals and next(it, None) is None
    return dict(
        source=ppe.digest(file),
        orders=record["orders"],
        switches=len(edges),
        subsets=2**m - 2,
        replayed=len(tests),
        total=sum(chosen),
        mode=mode,
    )


def run(root, out):
    rows, names, den = cc.matrices(root, "gpqa", "official")
    groups, freeze = metadata(root)
    ans = {}
    for f in sorted(out.glob("gpqa*.json")):
        ans[f.stem] = inspect(root, f, groups, freeze, rows, names, den)
        print(f.stem, ans[f.stem]["orders"], flush=True)
    assert len(ans)
    rec = dict(checker=ppe.digest(__file__), verified=ans)
    path = out / "check.json"
    if path.exists():
        prior = json.loads(path.read_bytes())
        assert prior["checker"] == rec["checker"]
        assert all(ans[k] == v for k, v in prior["verified"].items())
    path.write_text(json.dumps(rec, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    run(**vars(parser.parse_args()))
