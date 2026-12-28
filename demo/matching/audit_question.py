"""Public-data verification of the GPQA prompt and row results.

Independent of the question_law, rounding, tight, and search implementations.
The only inputs for the eight extrema beyond PPE are the fractions, any
priority among tied options, the reserve indices, and the elimination order.
"""

from argparse import ArgumentParser
from decimal import Decimal, localcontext
from fractions import Fraction as Q
from itertools import permutations
import json
from math import lcm, gcd, prod
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from public_gpqa import choices, read, rebuild

A, B = 1, 10
OTHER = [j for j in range(13) if j != B]


def decimal(p):
    with localcontext() as c:
        c.prec = 25
        return str(Decimal(p.numerator) / Decimal(p.denominator))


def controls(folder, rows):
    # Extract the prompt from at least one file retaining the responses.
    _, _, _, design, _ = read(folder)
    board = json.loads((folder / "board.json").read_text())["gpqa_best_of_k"]
    found = None
    with ZipFile(folder / "data.zip") as f:
        for name in sorted(board):
            if not name.endswith(".json"):
                continue
            entries = json.loads(f.read(name))
            if "response_1" not in entries[0]:
                continue
            entries.sort(key=lambda v: (v["question_id"], v["model_name"]))
            assert [(x["model_name"], x["question_id"]) for x in entries] == [
                (r[0], r[1]) for r in design
            ]
            group = [" ".join(x["prompt"].split()) for x in entries]
            if found is not None:
                assert group == found
            found = group
    assert found is not None
    labels = {}
    for i, q in enumerate(found):
        labels.setdefault(q, []).append(i)
    assert len(labels) == 303 and max(map(len, labels.values())) == 4
    # Lexicographic by response slot ID versus lexicographic by permutation
    # of the original opposing occurrences, removing duplicate options.
    indices = []
    for _, _, truth, shown in design:
        _, bad, side, allowed = choices(truth, shown)
        seq = {}
        for perm in permutations(range(5)):
            if any(side[i] != side[j] for i, j in enumerate(perm)):
                continue
            key = tuple(bad[j] for j in perm)
            if key in allowed:
                seq.setdefault(key, allowed.index(key))
        assert sorted(seq.values()) == list(range(len(allowed)))
        indices.append(list(seq.values()))
    width = lcm(*map(len, rows))
    cases = {}
    for how in ("slot", "position"):
        out = np.zeros((width, 13), np.int64)
        for x, idx in zip(rows, indices, strict=True):
            out += np.repeat(
                x[idx] if how == "position" else x, width // len(x), axis=0
            )
        margin = out[:, A] - np.delete(out, A, axis=1).max(1)
        cases[how] = dict(
            units=width,
            minimum=int(margin.min()),
            maximum=int(margin.max()),
            wins=int((margin > 0).sum()),
            ties=int((margin == 0).sum()),
            runner_wins=int((out[:, B] > np.delete(out, B, axis=1).max(1)).sum()),
        )
    return list(labels.values()), cases


def groups(rows, labels):
    fields = []
    for indices in labels:
        sizes = [len(rows[j]) for j in indices]
        t = np.empty((prod(sizes), 13), np.int64)
        t.fill(0)
        # The first coordinate changes fastest, unlike in the original build.
        for ix, j in enumerate(indices):
            repeat = prod(sizes[:ix])
            t += np.tile(np.repeat(rows[j], repeat, axis=0), (prod(sizes[ix + 1 :]), 1))
        fields.append(t)
    assert sum(map(len, fields)) == 690074
    assert max(map(len, fields)) == 311040
    return fields


def high_law(data, p, priority):
    # Integer quota for leading fraction p. Order ties as requested or
    # award every boundary option the same fractional inclusion.
    n = len(data)
    q, r = divmod(n * p.numerator, p.denominator)
    a = data[:, A]
    t = int(np.sort(a)[-q - int(bool(r))])
    at = a == t
    above = a > t
    kept = data[above].sum(axis=0)
    n_above = int(above.sum())
    n_equal = int(at.sum())
    num = n * p.numerator - p.denominator * n_above
    assert 0 < num <= n_equal * p.denominator
    keep = data[at]
    if priority is None:
        z = [
            Q(
                int(u) * p.denominator * n_equal + int(v) * num,
                n_equal * n * p.numerator,
            )
            for u, v in zip(kept, keep.sum(0), strict=True)
        ]
    else:
        # Only tied primary gaps are sorted, with Python tuple keys.
        assert sorted(priority) == [j for j in OTHER if j != A]
        w, h = divmod(num, p.denominator)
        if w + int(bool(h)) < n_equal or h:
            keep = keep[
                sorted(
                    range(len(keep)),
                    key=lambda i: tuple(-int(keep[i, j]) for j in priority),
                )
            ]
        base = kept + keep[:w].sum(axis=0)
        last = keep[w] if h else np.zeros(13, dtype=int)
        z = [
            Q(int(u) * p.denominator + h * int(v), n * p.numerator)
            for u, v in zip(base, last, strict=True)
        ]
        keep = keep[: w + int(bool(h))]
    low = keep.min(axis=0)
    high = keep.max(axis=0)
    if n_above:
        low = np.minimum(low, data[above].min(axis=0))
        high = np.maximum(high, data[above].max(axis=0))
    return (
        dict(lo=low.tolist(), width=(high - low).tolist(), mean=z),
        t,
        Q(int(kept[A]) - t * n_above, n),
    )


def verify(fields, claim, expected=Q(-424409, 7560)):
    p = Q(claim["p"])
    k = claim["k"]
    aux = set(claim["aux"])
    assert (
        0 < p < 1
        and k >= 1
        and len(aux) == len(claim["aux"])
        and aux.issubset(range(len(fields)))
    )
    order = claim["order"]
    assert order[0] == A and sorted(order) == OTHER
    parts = []
    cut = 0
    rhs = Q(0)
    for x in fields:
        rec, c, u = high_law(x[:, B, None] - x, p, claim["priority"])
        parts.append(rec)
        cut += c
        rhs += u
    assert cut < k and rhs / (k - cut) == p
    assert sum(z["mean"][A] for z in parts) == k
    left = [z for i, z in enumerate(parts) if i not in aux]
    other = [z for i, z in enumerate(parts) if i in aux]
    assert all(z["width"][A] == 1 for z in other)
    coins = [z["mean"][A] - z["lo"][A] for z in other]
    assert all(0 < q < 1 for q in coins)
    cap = sum(min(q, 1 - q) for q in coins)
    need = max(z["width"][A] for z in left)
    assert cap >= need
    extras = {}
    for count, j in enumerate(order[1:], 2):
        retained = sum(z["mean"][j] for z in left) + sum(z["lo"][j] for z in other)
        delta = sum(sorted((z["width"][j] for z in left), reverse=True)[:count])
        assert retained >= k and retained >= k - 1 + delta
        extras[str(j)] = str(retained - max(k, k - 1 + delta))
    mu = sum(Q(int(np.sum(y[:, B] - y[:, A])), len(y)) for y in fields)
    loss = (p * k - mu) / (1 - p)
    assert mu == expected and loss >= -cut
    return dict(
        k=k,
        p=str(p),
        force_gap=k,
        total_cut=cut,
        numerator=str(rhs),
        mean_loss=str(loss),
        reserve=len(aux),
        capacity=str(cap),
        max_range=need,
        min_slack=str(min(map(Q, extras.values()))),
    )


def own_coin(fields):
    # Direct enumeration of assignments on each prompt under two-third
    # splitting. Multiply integer polynomials, without compressing grades.
    both = []
    for x in fields:
        n = len(x)
        y = x[:, B]
        threshold = int(np.sort(y)[n // 3])
        r = int((y == threshold).sum())
        unit = 3 * r
        qty = 2 * n - 3 * int((y > threshold).sum())
        h = np.where(y > threshold, unit, np.where(y == threshold, qty, 0))
        low = unit - h
        assert h.min() >= 0 and low.min() >= 0
        assert h.sum() == 2 * n * r and low.sum() == n * r
        assert np.all(h + low == unit)
        both.append((h, low))
    out = []
    for bit in [0, 1]:
        tail = []
        for j in OTHER:
            offset = 0
            den = 1
            buf = np.array([1], dtype=object)
            for v, z in zip(fields, both, strict=True):
                val = v[:, B] - v[:, j]
                # All inner sums fit in signed 64-bit integers.
                lo = int(val.min())
                d = np.zeros(int(val.max()) - lo + 1, np.int64)
                np.add.at(d, val - lo, z[bit])
                fac = gcd(*d.tolist())
                coeff = (d // fac).astype(object)
                den *= sum(coeff)
                buf = np.convolve(buf, coeff)
                offset += lo
            assert sum(buf) == den
            tail.append(Q(sum(buf[max(1 - offset, 0) :]), den))
        out.append((max(Q(0), sum(tail) - 11), min(tail)))
    return list(map(decimal, [(2 * x + y) / 3 for x, y in zip(*out, strict=True)]))


def run(folder, cert):
    _, rows, _ = rebuild(folder)
    labels, blind = controls(folder, rows)
    full = groups(rows, labels)
    raw = json.loads(cert.read_text())
    assert set(raw) == {"questions", "rows"}
    ans = dict(blind=blind)
    for key, grid in [("questions", full), ("rows", rows)]:
        assert [q["k"] for q in raw[key]] == [1, 13, 26, 52]
        ans[key] = [verify(grid, c) for c in raw[key]]
        print(key, ans[key][0], flush=True)
    ans["product_coin"] = own_coin(full)
    print("coin", ans["product_coin"], blind, flush=True)
    return ans


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Please enable assertions.")
    parser = ArgumentParser()
    parser.add_argument("store", type=Path)
    parser.add_argument(
        "--cert", type=Path, default=Path(__file__).with_name("product.json")
    )
    parser.add_argument("--save", type=Path)
    parser.add_argument("--check", action="store_true")
    a = parser.parse_args()
    obj = run(a.store, a.cert)
    if a.save:
        if not a.check and not a.save.exists():
            with a.save.open("x") as f:
                f.write(json.dumps(obj, indent=1, sort_keys=True) + "\n")
        assert json.loads(a.save.read_bytes()) == obj
        print("verified", a.save.name)
