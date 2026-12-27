"""Independent primary statistic and assignment checks given counts and public matrix slices.

Recompute in different token bins and accumulation order. Never reads any raw
prompts. A complete comparator for the ten-recipe square uses bitmask dynamic
programming, independent of the augmenting path solver.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import wide_source as src


def get(path):
    return json.loads(path.read_bytes())


def direction(d):
    """Direct computation with explicit slices within integer bit widths."""
    a = np.array(d[0], float)
    b = np.array(d[1], float)
    n = a + b
    v = np.zeros(len(n), float)
    lo = 1
    while lo <= n.max():
        cells = np.nonzero((lo <= n) & (n < lo * 2))[0]
        if cells.size > 1:
            rates = 2 * a[cells] / n[cells] - 1
            v[cells] = rates - rates.mean()
        lo *= 2
    if v @ v <= 0:
        raise ValueError("Empty direction")
    return v / (v @ v) ** 0.5


def read_matrix(f, key, d, n):
    kind = {"F32": "<f", "BF16": "<H", "F16": "<e"}[key]
    values = np.fromfile(f, dtype=np.dtype(kind), count=n * d).reshape(n, d)
    if key == "BF16":
        bits = np.zeros((n, d, 2), dtype="<u2")
        bits[:, :, 1] = values
        values = bits.view("<f4").reshape(n, d)
    return values.astype(float)


def confirm(cache, root, tag, folder):
    z = get(root / "policy" / (tag + ".json"))
    assert z["policy"] == tag and z["manifest"] == src.MANIFEST and z["plan"] == src.PLAN
    collection = z["panel"]["by_file"]
    group = src.space(tag)
    n = src.TOKENS[group]
    d = src.manifest()[tag]["s"]["shape"][1]
    a = []
    for k in src.FILES:
        name = k + "_" + group
        bank = get(root / "stats" / (name + ".json"))
        with np.load(cache / "stats" / (name + ".npz"), allow_pickle=False) as data:
            v = data["counts"][bank["labels"].index("all")]
        assert v.shape == (2, n)
        assert list(v.sum(1)) == bank["counts"][0]
        a.append(direction(v))
    w = np.array(a)
    assert src.digest(cache / "headers.json") == src.HEADERS
    h = get(cache / "headers.json")[tag]
    for role in ("s", "d"):
        assert z["headers"][role]["layout"] == h[role]
        assert z["headers"][role]["sha256"] == src.digest(folder / (tag + "_" + role + ".matrix"))
    out = np.zeros((len(src.FILES), d))
    norm = 0.0
    with (folder / (tag + "_s.matrix")).open("rb") as ref, (folder / (tag + "_d.matrix")).open(
        "rb"
    ) as target:
        for i in range(0, n, 593):
            take = min(593, n - i)
            delta = read_matrix(target, h["d"]["dtype"], d, take) - read_matrix(
                ref, h["s"]["dtype"], d, take
            )
            out += np.einsum("ji,ki->kj", delta.T, w[:, i : i + take], optimize=False)
            norm += float((delta.ravel() @ delta.ravel()))
    primary = (np.einsum("ij,ij->i", out, out) / norm) ** 0.5
    archived = np.asarray([collection[k]["all"] for k in src.FILES])
    np.testing.assert_allclose(primary, archived, rtol=2e-7, atol=1e-12)
    assert primary.argmax() == archived.argmax()
    err = np.abs(primary - archived)
    result = dict(
        key=tag,
        manifest=src.MANIFEST,
        values=dict(zip(src.FILES, primary.tolist(), strict=True)),
        worst=float(err.max()),
        source=src.digest(Path(__file__)),
        original=src.digest(root / "policy" / (tag + ".json")),
    )
    p = root / "confirm" / (tag + ".json")
    if p.exists():
        existing = get(p)
        assert result["original"] == existing["original"]
        np.testing.assert_allclose(
            list(result["values"].values()),
            [existing["values"][k] for k in src.FILES],
            rtol=2e-7,
            atol=1e-12,
        )
    else:
        src.write_record(p, result)
    print("Confirmed", tag, result["worst"], flush=True)
    return result


def assignments(cost):
    n = len(cost)
    if cost.shape != (n, n) or n < 2 or not np.isfinite(cost).all():
        raise ValueError("Only finite square tables")
    best = {0: [(0.0, ())]}
    for i in range(n):
        state = {}
        for mask, prior in best.items():
            for j in range(n):
                bit = 1 << j
                if bit & mask:
                    continue
                trial = state.setdefault(mask | bit, [])
                for total, order in prior:
                    trial.append((total + float(cost[i, j]), order + (j,)))
        best = {m: sorted(r, reverse=True)[:2] for m, r in state.items()}
    return best[(1 << n) - 1]


def verify_matrix(root):
    path = root / "matrix.json"
    matrix = get(path)
    x = {}
    for tag in src.POLICIES:
        record = get(root / "confirm" / (tag + ".json"))
        assert (
            record["original"]
            == matrix["policies"][tag]
            == src.digest(root / "policy" / (tag + ".json"))
        )
        x[tag] = record["values"]
    checks = {}
    for b, roster in matrix["roster"].items():
        ref = matrix["blocks"][b]["all"]
        tab = np.array([[x[k][j] for j in roster] for k in roster])
        ids = list(range(len(roster)))
        assert all(tab[i, j] > 0 for i in ids for j in ids)
        hitrow = sum(all(tab[i, i] > tab[i, j] + 1e-11 for j in ids if j != i) for i in ids)
        hitcol = sum(all(tab[i, i] > tab[j, i] + 1e-11 for j in ids if j != i) for i in ids)
        (best, winner), (second, alt) = assignments(np.log(tab))
        assert hitrow == ref["row"]["first"] and hitcol == ref["column"]["first"]
        assert [roster[j] for j in winner] == [ref["log"]["winner"][k] for k in roster]
        assert sum(i == j for i, j in enumerate(winner)) == ref["log"]["correct"]
        np.testing.assert_allclose(
            [best, second], [ref["log"][h] for h in ("best", "second")], rtol=1e-7, atol=1e-8
        )
        checks[b] = dict(row=hitrow, column=hitcol, assigned=ref["log"]["correct"], gap=best - second)
    extra = sorted(x[src.EXTRA], key=x[src.EXTRA].get, reverse=True)
    assert extra == matrix["extra"]["all"]["ranking"]
    src.write_record(
        root / "independent.json",
        dict(source=src.digest(Path(__file__)), record=src.digest(path), extra=extra, checks=checks),
    )
    print(checks, extra, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("job", choices=src.POLICIES + ("combine",))
    p.add_argument("--folder", type=Path)
    args = p.parse_args()
    if args.job == "combine":
        verify_matrix(args.root)
    elif args.folder:
        confirm(args.cache, args.root, args.job, args.folder)
    else:
        p.error("Specify the folder containing the two matrix files")
