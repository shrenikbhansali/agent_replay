"""Check a universal winning margin by exhaustive row enumeration and integer addition.

No numerical solver. This program also checks minimum edit certificates for
ordering all 13 models backwards. Rebuild private arrays first.
"""

import argparse
from hashlib import sha256
from itertools import combinations
import json
from math import factorial
from pathlib import Path

import numpy as np
import check_champion as cc
import ppe


def proof(rows, cert, k, gap, lead, n_models):
    lo, hi, owners = cert
    m = n_models
    assert len(lo) == len(rows) and np.asarray(cert).dtype.kind == "i"
    total = [0] * m
    counts = [0] * m
    shifts = []
    for (points, _, _), a, b, t in zip(rows, lo, hi, owners, strict=True):
        assert -1 <= t < m and 0 <= a < len(points) and 0 <= b < len(points)
        for j in range(m):
            total[j] += int(points[a, j])
        if t == -1:
            assert a == b
        else:
            assert a != b
            counts[t] += 1
            delta = {
                int(points[b, j]) - int(points[a, j]) - int(t == j) for j in range(m)
            }
            assert len(delta) == 1
            shifts.append(delta.pop())
    top = tuple(j for j in range(m) if total[j] == max(total))
    assert len(top) == k and len(set(total)) == 2
    for j in range(m):
        assert counts[j] == gap * ((k if j in top else m - k) - 1)
    assert lead == max(total) - min(total) - gap * (m - k - 1)
    return top, [min(total), max(total)], sum(t != 0 for t in shifts)


def universal(root, output, rows, names, den, k, gap, lead):
    m = len(names)
    tag = f"gpqa_{k}_{gap}_{lead}"
    path = output / "bands" / (tag + ".json")
    data = json.loads(path.read_bytes())
    assert data["success"] and data["den"] == den and data["labels"] == names
    assert data["code"][0] == ppe.digest(Path(__file__).with_name("bands.py"))
    sets = list(combinations(range(m), k))
    seen = set()
    common = []
    with np.load(root / "bands" / (tag + ".npz"), allow_pickle=False) as arrays:
        assert set(arrays.files) == set(map(str, range(len(sets))))
        for i, group in enumerate(sets):
            cert = arrays[str(i)]
            digest = sha256(np.asarray(cert, "<i8").tobytes()).hexdigest()
            assert digest == data["outputs"][i]
            top, base, count = proof(rows, cert, k, gap, lead, m)
            assert top == group and base == data["base"][i] and top not in seen
            seen.add(top)
            common.append(count)
    total = len(seen) * factorial(k) * factorial(m - k)
    assert total == factorial(m) == data["certified"] and len(seen) == data["found"]
    return dict(
        sets=len(seen),
        orders=total,
        between=lead,
        within=gap,
        k=k,
        common_change_max=max(common),
        switches=gap * (k * (k - 1) + (m - k) * (m - k - 1)),
        receipt=ppe.digest(path),
    )


def cap(rows, m):
    # Put a model first and another last. The latter must trail the runner-up
    # by at least m-2 (strict integral scores). Bound the end-to-end span.
    limit, i, j = min(
        (sum(max(int(s[a]) - int(s[b]) for s in p) for p, _, _ in rows), a, b)
        for a in range(m)
        for b in range(m)
        if a != b
    )
    return dict(winner=i, last=j, span=limit, lead=limit - (m - 2))


def costs(root, output, rows, den):
    path = output / "budget/gpqa_official.json"
    data = json.loads(path.read_bytes())
    original = sum(t[o] for t, o, _ in rows)
    order = sorted(range(len(original)), key=lambda j: (-original[j], j))[::-1]
    result = {}
    with np.load(root / "budget/gpqa_official.npz", allow_pickle=False) as arrays:
        for k in range(1, 9):
            entry = data["grid"][str(k)]
            z = arrays["gap_" + str(k)]
            actual = cc.details(rows, z, original, den)
            pts = [actual["points"][j] for j in order]
            assert actual == entry["witness"] and all(
                pts[j] - pts[j + 1] >= k for j in range(len(order) - 1)
            )
            p = entry["dual"]
            w = p["multipliers"]
            d = int(p["denominator"])
            assert min(w) >= 0 and len(w) == len(order) - 1 and d > 0
            cost = k * sum(w)
            for options, o, _ in rows:
                cost += min(
                    d * (j != o)
                    - sum(
                        w[z] * (int(s[a]) - int(s[b]))
                        for z, (a, b) in enumerate(zip(order, order[1:]))
                    )
                    for j, s in enumerate(options)
                )
            assert cost == p["numerator"]
            assert (cost + d - 1) // d == actual["row_edits"] == entry["lower"]
            result[str(k)] = actual["row_edits"]
    return dict(min_edits=result, receipt=ppe.digest(path))


def run(root, output, check):
    rows, names, den = cc.matrices(root, "gpqa", "official")
    bound = cap(rows, len(names))
    winning = universal(root, output, rows, names, den, 1, 1, 128)
    assert winning["between"] == bound["lead"] and 100 * bound["lead"] == 5 * den
    combined = universal(root, output, rows, names, den, 6, 3, 3)
    table = costs(root, output, rows, den)
    result = dict(
        den=den,
        n=len(rows),
        method=ppe.digest(__file__),
        source=ppe.digest(cc.__file__),
        exact=bound,
        winning=winning,
        adjacent=combined,
        reverse=table,
        models=names,
    )
    path = output / "bands/check.json"
    if check or path.exists():
        assert json.loads(path.read_bytes()) == result
    else:
        path.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    print(den, bound, winning, combined, table, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--check", action="store_true")
    run(**vars(cli.parse_args()))
