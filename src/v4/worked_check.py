"""Rebuild the crossed demonstration factors and check whole free answers."""

from collections import defaultdict
import gzip
import json
import math
import numpy as np

from tiebench import hx, load_json, save_json, sha256_file
from . import worked as w, worked_run as run, path_check as g
from .order_inputs import digest

COLUMNS = (
    "good",
    "bad",
    "good_path",
    "bad_path",
    "format",
    "done",
    "p",
    "q",
    "other",
    "loose",
)
FULL = (w.FULL, w.TRACE)
KEYS = (
    [f"{m}:{i}{j}{k}" for m in FULL for i in (0, 1) for j in (0, 1) for k in (0, 1)]
    + [f"answer:0{j}{k}" for j in (0, 1) for k in (0, 1)]
    + ["none:000", "none:001"]
)


def outcome(reply, log, tails, expected):
    values, last = g.parse(reply)
    a, b = expected
    assert a[-1] != b[-1]
    mass = []
    for z, t in zip(log, tails, strict=True):
        if not t:
            assert z is None
            mass.append(0.0)
        else:
            assert math.isfinite(z) and z <= 1e-8
            mass.append(math.exp(z))
    assert len(mass) == 2 and sum(mass) < 1 + 1e-7
    return (
        bool(values and values[-1] == a[-1]),
        bool(values and values[-1] == b[-1]),
        values == a,
        values == b,
        bool(values),
        reply["ended"],
        *mass,
        bool(values and values[-1] not in (a[-1], b[-1])),
        last == a[-1],
    )


def panel(a, b, records, log):
    ref = w.target(b)
    expected = [g.canonical(t) for t in ref]
    assert expected[0][-1] == b[3] and expected[1][-1] != b[3]
    p0 = b[4][1].final == b[3]
    _, i, q, gold, (s, x), (t, y) = b
    f = g.conditions(q, gold, x, y, s, t)
    assert f["hidden"] and f["s0"] == p0
    strict = f["no_reuse"] and f["no_substring"]
    assert w.norm(a[2]) != w.norm(q)
    # A never contains either final quantity of B. Verify on both complete orders.
    for item in expected:
        assert item[-1] not in w.p.g.literal_values(a[2])
        for _, plan in a[4:]:
            assert (
                item[-1] not in w.p.trace(plan) and abs(item[-1]) not in plan.literals
            )
    data = []
    for tag, (key, msg) in zip(KEYS, w.variants(a, b), strict=True):
        assert key == i + ":" + tag
        (k, ids, tails), z = next(records)
        assert key == k == z["id"] and len(tails) == 2 and len(ids) == z["n_in"]
        assert 0 < z["n_out"] <= 96 and (z["ended"] or z["n_out"] == 96)
        mode, seq = tag.split(":")
        u, v, pos = map(int, seq)
        # Independently identify the relation between the selected route and the correct proposal.
        start = w.ask(b, int(not p0) ^ pos)
        assert msg.endswith(start)
        prefix = msg[: -len(start)]
        assert not any(w.p.number(z1.final) in prefix for z1 in [x, y])
        if mode in FULL:
            formula = a[u + 4][0]
            proposals, solution = prefix.split("\n\nSolution\n")
            pieces = proposals.split("\n\nProposed calculation\n")
            assert len(pieces) == 3 and pieces[1 + (u ^ v)] == formula
            yes = solution.split("\n\nNew problem\n")[0]
            if mode == w.FULL:
                assert yes[: len(formula) + 1] == formula + "\n"
                yes = yes[len(formula) + 1 :]
            assert g.canonical(yes) == tuple(w.p.trace(a[4 + u][1]))
            tail = start.split("\n\nProposed calculation\n")
            assert tail[1 + pos] == (s if p0 else t)
        if mode == "none":
            assert not prefix
        data.append(outcome(z, log[key], tails, expected))
    return a[1], b[1], p0, strict, f["both_multi"], data


def check_one(reader, arm, seed, check):
    folder, cfg = run.station(reader, arm, seed)
    receipt = folder / "complete.json"
    raw = load_json(receipt)
    assert raw["config"] == cfg
    original = folder / (raw["job"] + ".json.gz")
    assert sha256_file(original) == raw["file"]
    with gzip.open(original, "rt") as f:
        file = json.load(f)
    inputs, bank = w.read(reader, "test")
    assert len(inputs) == len(file["rows"]) == len(file["log"]) == raw["n"]
    assert hx(inputs) == bank["data"][reader]["test"]
    cases, counts = w.test_pairs(w.p.tokenizers(w.READERS))
    assert (
        counts == bank["counts"]
        and hx([(a[1], b[1]) for a, b in cases]) == bank["pairs"]
    )
    trained = raw["train"]
    assert (
        trained["contract"] == bank["data"][reader]["train"][str(seed)]
        and trained["initial"] != trained["final"]
    )
    records = iter(zip(inputs, file["rows"], strict=True))
    panels = defaultdict(list)
    for a, b in cases:
        panels[b[0]].append(panel(a, b, records, file["log"]))
    assert next(records, None) is None
    arrays = {}
    summary = {}
    for key, rows in panels.items():
        x = np.asarray([r[-1] for r in rows], float)
        ids = [r[0] for r in rows]
        n = len(rows)
        assert (n, len(set(ids))) == (counts[key]["pairs"], counts[key]["used"])
        assert x.shape == (n, 22, len(COLUMNS)) and np.isfinite(x).all()
        assert np.allclose(x[:, :, 0] + x[:, :, 1] + x[:, :, 8], x[:, :, 4])
        assert (x[:, :, 2:4] <= x[:, :, :2]).all()
        arrays[key] = x
        arrays[key + "_clusters"] = (
            np.unique(ids, return_inverse=True)[1].reshape(-1).astype(np.int32)
        )
        for j, name in enumerate(("first", "strict", "multi"), 2):
            arrays[key + "_" + name] = np.asarray([r[j] for r in rows], bool)
        summary[key] = dict(
            n=n,
            clusters=len(set(ids)),
            ids=hx([r[:2] for r in rows]),
            right=x[:, :, 0].mean(0).tolist(),
            wrong=x[:, :, 1].mean(0).tolist(),
            format=float(x[:, :, 4].mean()),
        )
    bundle = folder / "scores.npz"
    if not check and not bundle.exists():
        np.savez_compressed(bundle, **arrays)
    with np.load(bundle, allow_pickle=False) as f:
        assert set(f.files) == set(arrays) and all(
            np.array_equal(f[k], v) for k, v in arrays.items()
        )
    doc = dict(
        protocol=w.PLAN,
        inputs=cfg["bank"],
        receipt=sha256_file(receipt),
        job=raw["job"],
        source=sha256_file(__file__),
        measure=raw["file"],
        digest=digest(arrays),
        saved=sha256_file(bundle),
        reader=reader,
        arm=arm,
        seed=seed,
        early=trained["initial"],
        late=trained["final"],
        panels=summary,
    )
    dst = w.OUT / "checks" / (folder.name + ".json")
    if not check and not dst.exists():
        save_json(dst, doc)
    assert load_json(dst) == doc
    print(folder.name, len(inputs), "verified")


if __name__ == "__main__":
    check_one(**run.args(True))
