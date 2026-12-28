"""Search for a test family with identical committee difficulty for every ranking.

Each row can be fixed or can transfer exactly one correct decision along one
edge. A single integral solution and the cut test certify the entire family.
"""

import argparse
from itertools import combinations
import json
from math import factorial
from pathlib import Path
import warnings
from zipfile import ZipFile
import numpy as np
import ppe
import champion
import difficulty

CONSTRAINTS = ("total", "generator", "histogram", "within")
HERE = Path(__file__).resolve().parent


def fields(root, tag):
    """Identify the four groups and freeze options without saving identifiers."""
    x, m = ppe.load(root, tag)
    meta = m["files"]
    path = root / "data.zip"
    assert ppe.digest(path) == ppe.SOURCES[path.name][1]

    def read(z, key):
        raw = z.read("data/" + tag + "_best_of_k/" + key + ".json")
        import hashlib

        assert hashlib.sha256(raw).hexdigest() == meta[key]["digest"]
        return sorted(ppe.loads(raw), key=ppe.tag)

    with ZipFile(path) as z:
        docs = read(z, ppe.FIRST)
        groups = np.unique([r["model_name"] for r in docs], return_inverse=True)[1]
        assert len(np.unique(groups)) == 4
        double = np.array(
            [len({r[f"response_{j+1}"] for j in range(32)}) < 32 for r in docs]
        )
        assert sum(double) == m["shared_text_rows"]
        errors = np.zeros(len(groups), bool)
        for key, v in meta.items():
            if not v["errors"]:
                continue
            d = read(z, key)
            assert list(map(ppe.tag, d)) == list(map(ppe.tag, docs))
            errs = np.array(
                [any(r[f"score_{j+1}"] == ppe.ERROR for j in range(32)) for r in d]
            )
            assert sum(errs) == v["error_rows"]
            errors |= errs
        assert np.array_equal(
            [r["sampled_conflict_pairs"] for r in docs], x["original"]
        )
    repeated = np.array(
        [len(set(map(tuple, np.sort(row, axis=1)))) < 5 for row in x["original"]]
    )
    assert sum(repeated) == m["repeated_pairs"]
    return groups, errors | double | repeated


def ladder(m, total, step, lead):
    """Weakest to strongest. Keep the total exactly, allowing one extra step."""
    assert 1 <= step <= lead
    target = np.arange(m, dtype=np.int64) * step
    target[-1] += lead - step
    q, r = divmod(total - int(target.sum()), m)
    target += q
    if r:
        target[-r:] += 1
    assert np.all(np.diff(target) >= step) and target.sum() == total
    return target


def columns(b, restrict=None):
    """For an edge the coordinatewise minimum plus one unit is a legal row."""
    opts = []
    for i, ix in enumerate(np.split(np.arange(len(b["p"])), b["start"][1:])):
        if restrict is not None:
            ix = ix[restrict[ix]]
        assert len(ix)
        z = b["p"][ix]
        # The fewest moved slots among all equal vectors suffices.
        stable = np.argsort(b["slots"][ix], kind="stable")
        p, j = np.unique(z[stable], axis=0, return_index=True)
        local = ix[stable[j]]
        for a in local:
            opts.append((i, a, a, -1, -1))
        if len(local) == 1:
            continue
        for a, c in combinations(range(len(p)), 2):
            delta = p[a] - p[c]
            if delta.sum() == 0 and np.abs(delta).sum() == 2:
                u, v = int(np.argmax(delta)), int(np.argmin(delta))
                opts.append((i, local[a], local[c], u, v))
    row, a, c, u, v = np.asarray(opts, dtype=np.int64).T
    low = np.minimum(b["p"][a], b["p"][c])
    edge = u >= 0
    count = b["p"][a].sum(1)
    assert np.array_equal(count, b["p"][c].sum(1))
    assert np.array_equal(count, low.sum(1) + edge)
    return dict(row=row, a=a, c=c, u=u, v=v, low=low, edge=edge, count=count)


def subsets(m):
    return ((np.arange(1, 2**m - 1)[:, None] >> np.arange(m)) & 1).astype(np.int16)


def lhs(data, subset, idx=slice(None)):
    """Minimum within the subset over all orientations, by column."""
    u, v = data["u"][idx], data["v"][idx]
    out = subset @ data["low"][idx].astype(np.int16).T
    out += subset[:, u] * subset[:, v] * data["edge"][idx]
    return out


def check(data, target, idx):
    assert np.array_equal(data["row"][idx], np.arange(len(idx)))
    subs = subsets(len(target))
    gaps = target.cumsum()[subs.sum(1) - 1] - lhs(data, subs, idx).sum(1)
    return gaps


def equalities(b, data, group, restriction):
    from scipy.sparse import coo_matrix, vstack

    row = data["row"]
    col = np.arange(len(row))
    val = data["count"]
    ref = b["p"][b["original"]].sum(1)
    n = len(ref)
    blocks = [coo_matrix((np.ones(len(row)), (row, col)), shape=(n, len(row)))]
    rhs = [np.ones(n)]
    if restriction in ("total", "histogram"):
        group = np.zeros_like(group)
    if restriction in ("histogram", "within"):
        lo = max(int(ref.max()), int(val.max())) + 1
        actual = group[row] * lo + val
        want = group * lo + ref
        count = lo * (int(group.max()) + 1)
        blocks.append(
            coo_matrix((np.ones(len(row)), (actual, col)), shape=(count, len(row)))
        )
        rhs.append(np.bincount(want, minlength=count))
    else:
        blocks.append(
            coo_matrix(
                (val - ref[row], (group[row], col)),
                shape=(int(group.max()) + 1, len(row)),
            )
        )
        rhs.append(np.zeros(int(group.max()) + 1))
    return vstack(blocks, format="csr"), np.concatenate(rhs)


def search(b, data, groups, restriction, target, seconds, iterations=10):
    from scipy.sparse import vstack, csr_matrix
    from scipy.optimize import Bounds, LinearConstraint, milp

    eq, goal = equalities(b, data, groups, restriction)
    subsets_all = subsets(len(target))
    sizes = subsets_all.sum(1)
    want = target.cumsum()[sizes - 1]
    indexes = np.flatnonzero((sizes == 1) | (sizes == len(target) - 1)).tolist()
    base = lhs(data, subsets_all[indexes]).astype(float)
    cost = np.zeros(eq.shape[1])
    runs = []
    for it in range(iterations):
        summary = dict(cuts=len(indexes))
        A = vstack([eq, csr_matrix(base)], format="csc")
        lo = np.r_[goal, np.full(len(indexes), -np.inf)]
        high = np.r_[goal, want[indexes]]
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Unrecognized options detected")
            result = milp(
                cost,
                integrality=1,
                bounds=Bounds(0, 1),
                constraints=LinearConstraint(A, lo, high),
                options={"threads": 1, "parallel": False, "time_limit": float(seconds)},
            )
        summary["status"] = int(result.status)
        runs.append(summary)
        if result.x is None:
            return None, runs
        y = np.rint(result.x).astype(int)
        assert (y >= 0).all() and (y <= 1).all() and np.array_equal(eq @ y, goal)
        idx = np.flatnonzero(y)
        g = check(data, target, idx)
        assert (g[indexes] >= 0).all()
        bad = np.flatnonzero(g < 0)
        summary.update(
            minimum=int(g.min()), bad=len(bad), switches=int(data["edge"][idx].sum())
        )
        print(summary, flush=True)
        if not len(bad):
            return idx, runs
        add = bad[np.argsort(g[bad], kind="stable")[:90]]
        indexes.extend(add.tolist())
        base = np.vstack((base, lhs(data, subsets_all[add]).astype(float)))
    return None, runs


def generate(root, out, restriction, step, lead, seconds, clean, tag="gpqa"):
    assert ppe.digest(HERE.parents[1] / "prereg/v4_difficulty.md") == difficulty.PLAN
    names, b = champion.problem(root, tag, "official")
    n = len(b["start"])
    groups, flag = fields(root, tag)
    use = None
    if clean:
        use = (~flag[b["rows"]]) | (b["slots"] == 0)
    data = columns(b, use)
    target = ladder(len(names), int(b["p"][b["original"]].sum()), step, lead)
    slug = f"{tag}_{restriction}_{step}_{lead}" + ("_clean" if clean else "")
    print(slug, len(data["a"]), target, flush=True)
    idx, history = search(b, data, groups, restriction, target, seconds)
    record = dict(
        difficulty=difficulty.PLAN,
        program=ppe.digest(__file__),
        names=names,
        task=tag,
        columns=len(data["a"]),
        restriction=restriction,
        step=step,
        lead=lead,
        ladder=target.tolist(),
        n=n,
        den=int(b["den"]),
        frozen=int(sum(flag)) if clean else 0,
        history=history,
        orders=0,
    )
    if idx is not None:
        a, c, u, v = (data[k][idx] for k in ("a", "c", "u", "v"))
        champion.store(
            root / "proofs",
            "ex_" + slug,
            dict(a=a - b["start"], c=c - b["start"], u=u, v=v),
        )
        sub = subsets(len(names))
        g = check(data, target, idx)
        d = data["count"][idx] - b["p"][b["original"]].sum(1)
        record.update(
            orders=factorial(len(names)),
            switches=int((u >= 0).sum()),
            tight=int((g == 0).sum()),
            degree=np.bincount(
                np.r_[u[u >= 0], v[v >= 0]], minlength=len(names)
            ).tolist(),
            cuts=[int(min(g[sub.sum(1) == i])) for i in range(1, len(names))],
            changes=int((d != 0).sum()),
            largest=int(np.abs(d).max()),
            moved=int(np.abs(d).sum() // 2),
            common=data["low"][idx].sum(0).tolist(),
        )
    print(slug, record["orders"], record.get("changes"), flush=True)
    out.mkdir(exist_ok=True, parents=True)
    (out / (slug + ".json")).write_text(
        json.dumps(record, sort_keys=True, indent=2) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("restriction", choices=CONSTRAINTS)
    p.add_argument("step", type=int)
    p.add_argument("lead", type=int)
    p.add_argument("--seconds", type=int, default=42)
    p.add_argument("--clean", action="store_true")
    a = p.parse_args()
    generate(**vars(a))
