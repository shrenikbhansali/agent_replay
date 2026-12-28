"""Independently verify majority decisions on anonymous per-option totals.

Only the decoder for compact quota schedules is shared with the search.
All decisions use integers or exact fractions. Run without -O.
"""

from argparse import ArgumentParser
from fractions import Fraction as Q
from hashlib import sha256
from math import lcm, gcd
import json
from pathlib import Path

import numpy as np
from balanced_files import columns


def screen(rows, target):
    """Pool the largest half of each row against each rival, including fractional atoms.

    On an event of probability >1/2, the conditional mean cannot exceed this.
    At equality to one, a strict loss in the right derivative also excludes.
    """
    m = rows[0].shape[1]
    L = lcm(*map(len, rows))
    assert L * len(rows) * 100 < 2**61
    cutoff = np.zeros(m, np.int64)
    best = cutoff.copy()
    excess = cutoff.copy()
    for scores in rows:
        size = len(scores)
        n = size // 2
        x = scores[:, target, None] - scores
        vals = -np.sort(-x, axis=0)
        c = vals[n]
        top = vals[:n].sum(0) * 2 + (size % 2) * c
        positive = np.maximum(x - c, 0).sum(0)
        np.testing.assert_array_equal(top, c * size + 2 * positive)
        best += top * (L // size)
        cutoff += c
        excess += positive * (L // size)
    assert np.all(best == cutoff * L + 2 * excess)
    out = {}
    for j in range(m):
        if j == target:
            continue
        value = Q(int(best[j]), L)
        k = int(cutoff[j])
        bound = min(Q(1), Q(int(excess[j]), L * (1 - k))) if k < 1 else Q(1)
        fails = value < 1 or (value == 1 and k < 1)
        assert fails == (2 * bound <= 1)
        out[j] = value, bound
    return out


def exclude(rows, target, rule):
    """Certify an upper bound by a nonnegative integer combination of rivals."""
    w = np.array(rule["weights"], np.int64)
    assert w.shape == (rows[0].shape[1],) and w[target] == 0
    assert 0 <= w.min() and 0 < w.sum() <= 100000
    need = int(w.sum())
    p = Q(rule["bound"])
    assert 0 <= p <= Q(1, 2)
    cost, excess = need, Q(0)
    half = Q(0)
    for scores in rows:
        gaps = (scores[:, target, None] - scores) @ w
        n = len(gaps)
        z = sorted(map(int, gaps), reverse=True)
        c = z[int(p * n)]
        cost -= c
        excess += Q(sum(max(0, t - c) for t in z), n)
        half += Q(2 * sum(z[: n // 2]) + (n % 2) * z[n // 2], n)
    assert cost > 0 and excess == p * cost and half <= need
    return dict(bound=str(p), upper_half=str(half / need), weights=w.tolist())


def prob_nonpositive(x, weights):
    """P(sum <= 0) by exact integer polynomial multiplication."""
    lo, coef, denom = 0, [1], 1
    for y, w in zip(x, weights, strict=True):
        freq = {}
        for a, n in zip(y, w, strict=True):
            if n:
                freq[int(a)] = freq.get(int(a), 0) + int(n)
        low = min(freq)
        lo += low
        if len(freq) == 1:
            continue
        common = gcd(*freq.values())
        denom *= sum(freq.values()) // common
        out = [0] * (len(coef) + max(freq) - low)
        for a, n in freq.items():
            off, count = a - low, n // common
            for i, z in enumerate(coef):
                out[off + i] += z * count
        coef = out
    assert sum(coef) == denom
    return Q(sum(coef[: max(0, 1 - lo)]), denom)


def check_transfer(alt, b, matrix, T, places=12):
    """Reuse exact assignments and the residual completion. Union vs worst rival."""
    n = matrix.shape[1]
    remainder = []
    score = np.zeros((n, alt[0].shape[1]), np.int64)
    for v, choice in zip(alt, matrix, strict=True):
        assert T % len(v) == 0
        score += v[choice]
        u = T // len(v) - np.bincount(choice, minlength=len(v))
        assert int(u.sum()) == T - n and u.min() >= 0
        remainder.append(u)
    wins = int((score[:, b] > np.delete(score, b, axis=1).max(1)).sum())
    fails = [
        prob_nonpositive([a[:, b] - a[:, j] for a in alt], remainder)
        for j in range(score.shape[1])
        if j != b
    ]
    lower = (wins + (T - n) * max(0, 1 - sum(fails))) / Q(T)
    upper = (wins + (T - n) * (1 - max(fails))) / Q(T)
    assert Q(wins, T) <= lower <= upper <= 1
    scale = 10**places
    # Outward endpoints in units of 1/scale. Compute majority before rounding.
    return dict(
        wins=wins,
        files=n,
        den=T,
        low=int(lower * scale),
        high=-((-upper * scale) // 1),
        scale=scale,
        majority="yes" if 2 * lower > 1 else "no" if 2 * upper <= 1 else "open",
    )


def decode(rows, local, b, rule, public):
    T, k = rule["den"], rule["priority"]
    assert 0 < T <= 100000 and 0 <= k < rows[0].shape[1]
    flat = local[str(b)].astype(np.int64)
    assert flat.ndim == 1 and flat.size == sum(map(len, rows))
    counts = np.split(flat, np.cumsum(list(map(len, rows)))[:-1])
    x = [a[:, b, None] - a for a in rows]
    matrix = columns(x, counts, k)
    nr, n = matrix.shape
    assert nr == len(rows) and 2 * n > T
    assert sha256(matrix.tobytes()).hexdigest() == rule["digest"]
    total = np.zeros((n, rows[0].shape[1]), np.int64)
    for a, ids, quota in zip(rows, matrix, counts, strict=True):
        assert int(ids.min()) >= 0 and int(ids.max()) < len(a)
        used = np.bincount(ids, minlength=len(a))
        assert int(used.max()) * len(a) <= T
        assert np.array_equal(used, quota)
        total += a[ids]
    margins = total[:, b] - np.delete(total, b, axis=1).max(1)
    assert int(margins.min()) >= 1
    out = dict(files=n, den=T, minimum=int(margins.min()))
    if public:
        out["transfer"] = {
            label: check_transfer(other, b, matrix, T)
            for label, other in public.items()
        }
    return out


def read_rows(data, header):
    opts = data["options"].astype(np.int64)
    lengths = data["sizes"].astype(np.int64)
    old = data["index"].astype(np.int64)
    assert opts.ndim == 2 and 0 <= opts.min() <= opts.max() <= 20
    assert (
        int(lengths.sum()) == len(opts) and 1 <= lengths.min() <= lengths.max() <= 120
    )
    assert lengths.shape == old.shape == (header["records"],)
    assert opts.shape[1] == len(header["names"]) >= 2
    assert len(set(header["names"])) == len(header["names"])
    assert opts.max() * len(lengths) <= header["denominator"]
    rows = np.split(opts, np.cumsum(lengths)[:-1])
    common = lcm(*map(int, lengths))
    assert common * 100 * len(rows) < 2**62
    means = sum(v.sum(0) * (common // len(v)) for v in rows)
    expect = [Q(int(n), common) for n in means]
    if header["file"]:
        assert np.all((old >= 0) & (old < lengths))
        ref = sum(v[j] for j, v in zip(old, rows, strict=True)).tolist()
    else:
        assert np.all(old == -1)
        ref = expect
    for raw, stored in [(ref, header["reference"]), (expect, header["expectation"])]:
        np.testing.assert_allclose(list(map(float, raw)), stored, rtol=0, atol=1e-8)
    order = sorted(range(len(ref)), key=lambda j: -ref[j])
    assert header["order"] == order
    return rows


def run_panel(key, header, data, others, transfer):
    rows = read_rows(data, header)
    leader = header["order"][0]
    expanded = {}
    if key == "joint_gpqa" and transfer:
        for mode, (head, obj) in others.items():
            assert head["names"] == header["names"]
            alt = read_rows(obj, head)
            assert all(a.shape == b.shape for a, b in zip(rows, alt, strict=True))
            expanded[mode] = alt
    out = {}
    assert set(data) == {"options", "index", "sizes"} | set(header["rules"])
    for b in range(len(header["names"])):
        rival = screen(rows, b)
        j = min(rival, key=rival.get)
        value, bound = rival[j]
        no = any(2 * p <= 1 for v, p in rival.values())
        record = dict(
            best_half=str(value),
            limiting=j,
            median_bound=str(bound),
            ruled_out=no,
            leader_excludes=b != leader and 2 * rival[leader][1] <= 1,
        )
        assert no == (2 * bound <= 1)
        z = str(b)
        if z in header["exclusions"]:
            record["exclusion"] = exclude(rows, b, header["exclusions"][z])
            record["ruled_out"] = True
        record["paired"] = no
        if z in header["rules"]:
            assert not record["ruled_out"]
            record["witness"] = decode(rows, data, b, header["rules"][z], expanded)
        out[z] = record
    verified = sum("witness" in row for row in out.values())
    ruled = sum(row["ruled_out"] for row in out.values())
    return dict(
        targets=out,
        verified=verified,
        ruled_out=ruled,
        by_leader=sum(row["leader_excludes"] for row in out.values()),
        paired=sum(row["paired"] for row in out.values()),
        unresolved=len(out) - verified - ruled,
        files=sum(row.get("witness", {}).get("files", 0) for row in out.values()),
    )


def verify(root, transfer=True):
    manifest = json.loads((root / "panels.json").read_text())
    other = {}
    data = {}
    for k, entry in manifest.items():
        path = root / (k + ".npz")
        assert (
            path.parent == root
            and sha256(path.read_bytes()).hexdigest() == entry["sha"]
        )
        with np.load(path, allow_pickle=False) as f:
            items = {name: f[name] for name in f.files}
        assert all(a.dtype.kind in "iu" for a in items.values())
        if "rules" not in entry:
            other[k.split("_")[0]] = entry, items
        else:
            data[k] = entry, items
    assert set(other) == {"repeat", "instruction"} and len(data) == 21
    result = {}
    for k, (h, v) in data.items():
        rec = run_panel(k, h, v, other, transfer)
        result[k] = rec
        print(
            k,
            *(rec[name] for name in ("verified", "ruled_out", "unresolved", "files")),
            flush=True,
        )
    print(
        "Total",
        *(
            sum(row[n] for row in result.values())
            for n in ("verified", "ruled_out", "unresolved", "files")
        ),
    )
    return result


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Please run Python with assertions enabled.")
    p = ArgumentParser()
    p.add_argument("--root", default=Path(__file__).resolve().parent, type=Path)
    p.add_argument("--skip-transfer", action="store_true")
    p.add_argument("--save", type=Path)
    a = p.parse_args()
    report = verify(a.root, not a.skip_transfer)
    if a.save:
        a.save.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
