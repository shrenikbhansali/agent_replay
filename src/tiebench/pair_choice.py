"""Orthogonal change of the winner and loser in a comparison graph.

The simulator accepts only immutable records with source labels, a comparison
type, and an optional orientation. No response tokens appear here.
"""

from collections import Counter, defaultdict
import numpy as np
from . import credit_graph as cg

ARMS = {"h4": ("pp", "pm", "mp", "mm", "zz"), "votes": ("p", "m", "z")}
RULE = {"p": 1, "m": -1, "z": 0}


def contrasts(task):
    if task == "votes":
        return {"human": {"p": 1, "m": -1}}
    assert task == "h4"
    return {
        "negative": {"pp": 1, "pm": -1},
        "negative_inverted": {"mp": 1, "mm": -1},
        "top": {"pp": 1, "mp": -1},
        "top_historical": {"pm": 1, "mm": -1},
        "mean_negative": {"pp": 0.5, "pm": -0.5, "mp": 0.5, "mm": -0.5},
        "mean_top": {"pp": 0.5, "pm": 0.5, "mp": -0.5, "mm": -0.5},
        "interaction": {"pp": 1, "pm": -1, "mp": -1, "mm": 1},
        "together": {"pp": 1, "mm": -1},
        "opposite": {"pm": 1, "mp": -1},
    }


def inputs(records, task, arm):
    """Positive sign credits column 0 on top ties and votes, selects column 2
    as negative on lower ties. Column 0 wins on lower ties for all rules.
    """
    assert arm in ARMS[task]
    out = []
    for x in records:
        kind = x["kind"]
        if kind == "fixed":
            sign = 1
        elif kind == "top":
            assert task == "h4"
            sign = RULE[arm[0]]
        elif kind == "low":
            assert task == "h4"
            sign = RULE[arm[1]]
        else:
            assert task == "votes" and kind == "vote" and x["favor"] in [-1, 1]
            sign = RULE[arm] * x["favor"]
        out.append(sign)
    return np.asarray(out, np.int8)


def graph(records, roster, sign):
    ids = {k: i for i, k in enumerate(roster)}
    assert len(ids) == len(roster)
    c = np.zeros((len(ids), len(ids)), float)
    for r, s in zip(records, sign, strict=True):
        idx = [ids[x] for x in r["sources"]]
        assert len(idx) == len(set(idx)) and s in (-1, 0, 1)
        above = (1 + int(s)) / 2
        if r["kind"] == "low":
            i, j, k = idx
            c[i, j] += 1 - above
            c[i, k] += above
        else:
            i, j = idx
            c[i, j] += above
            c[j, i] += 1 - above
    assert c.sum() == len(records)
    return c


def projections(matrices):
    """Compute an unscaled quadratic approximation on pooled and per-arm graphs."""
    a = {k: cg.array(x) for k, x in matrices.items()}
    assert len({v.shape for v in a.values()}) == 1
    pool = np.mean(list(a.values()), axis=0)
    sym = pool + pool.T
    m = cg.laplacian(sym)
    mean_inverse = np.linalg.pinv(m, hermitian=True)
    degree = m.diagonal()
    coef = {}
    for k, x in a.items():
        y = x.sum(1) - x.sum(0)
        u = cg.laplacian(x + x.T)
        dz = np.divide(y, degree, where=degree > 0, out=np.zeros_like(y))
        coef[k] = dict(
            common=2 * mean_inverse @ y,
            own=2 * np.linalg.pinv(u, hermitian=True) @ y,
            degree=dz,
            twice_degree=2 * dz,
            zero=np.zeros(len(y)),
        )
        np.testing.assert_allclose(m @ coef[k]["common"], 2 * y, rtol=1e-8, atol=1e-7)
        np.testing.assert_allclose(u @ coef[k]["own"], 2 * y, rtol=1e-8, atol=1e-7)
    return coef


def predict(task, records):
    roster = sorted({s for z in records for s in z["sources"]})
    matrices = {a: graph(records, roster, inputs(records, task, a)) for a in ARMS[task]}
    co = projections(matrices)
    vectors = {}
    for label, parts in contrasts(task).items():
        assert sum(parts.values()) == 0
        estimators = list(next(iter(co.values())))
        vectors[label] = {k: sum(w * co[a][k] for a, w in parts.items()).tolist() for k in estimators}
    if task == "h4":
        assert np.max(np.abs(vectors["interaction"]["common"])) < 1e-10
        np.testing.assert_array_equal(matrices["pp"].sum(1), matrices["pm"].sum(1))
        np.testing.assert_array_equal(matrices["mp"].sum(1), matrices["mm"].sum(1))
    return dict(roster=roster, matrices={k: x.tolist() for k, x in matrices.items()}, vectors=vectors)


def assign(cells, priority, quota):
    """Pair one favorable and one unfavorable source by opponent and input slot.

    Network flow gives exact test-generator quotas. Inputs must already be
    sorted inside each cell. A routing uses each example at most once.
    """
    import networkx as nx

    assert sorted(set(priority.values())) == [-1, 1] and sum(priority.values()) == 0
    g = nx.DiGraph()
    for s, f in sorted(priority.items()):
        a, b = (("root",), ("author", s)) if f > 0 else (("author", s), ("sink",))
        g.add_edge(a, b, capacity=quota)

    def edge(s, other, slot):
        x, y = ("author", s), ("stratum", other, slot)
        return (x, y) if priority[s] > 0 else (y, x)

    for cell in sorted(cells):
        s, other, slot = cell
        assert other not in priority and slot in (0, 1)
        g.add_edge(*edge(s, other, slot), capacity=len(cells[cell]))
    value, flow = nx.maximum_flow(g, ("root",), ("sink",), flow_func=nx.algorithms.flow.edmonds_karp)
    if 2 * value != quota * len(priority):
        return None
    matches = defaultdict(lambda: {1: [], -1: []})
    tally = Counter()
    for cell in sorted(cells):
        s, other, slot = cell
        a, b = edge(*cell)
        count = int(flow[a][b])
        tally[s] += count
        matches[other, slot][priority[s]].extend(cells[cell][:count])
    assert all(tally[s] == quota for s in priority)
    out = []
    for key in sorted(matches):
        pool = matches[key]
        assert len(pool[1]) == len(pool[-1])
        out.extend(zip(pool[1], pool[-1], strict=True))
    return out


def proof(task, records, order, width=32):
    """Validate order, grade, outside credits and slot credits inside each step."""
    assert sorted(order) == list(range(len(records))) and len(order) % width == 0
    for i in range(0, len(order), width):
        block = [records[j] for j in order[i : i + width]]
        if task == "h4":
            assert Counter(x["kind"] for x in block) == dict(low=4, top=4, fixed=24)
            for x in block:
                a = x["scores"]
                if x["kind"] == "low":
                    assert a[0] > a[1] == a[2]
                if x["kind"] == "top":
                    assert a[0] == a[1]
                if x["kind"] == "fixed":
                    assert a[0] > a[1]
        elif task == "votes":
            plus = Counter()
            minus = Counter()
            for x in block:
                if x["kind"] == "fixed":
                    continue
                assert x["kind"] == "vote" and x["favor"] in [1, -1]
                (plus if x["favor"] == 1 else minus)[x["sources"][1], x["slot"]] += 1
            assert plus == minus
        else:
            raise ValueError(task)
    return True
