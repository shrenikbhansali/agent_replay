"""Construct and audit the paired and one-judgment order assignments."""

from argparse import ArgumentParser
from collections import Counter
from tiebench import save_json, load_json, sha256_file, hx
from . import chooser as c, chooser_checks as ck
from . import trace_data as d

SEEDS = (188001, 188002, 188003)
ARMS = ("Shared", "Crossed", "Independent")
KINDS = ("paired", "single")
WRITERS = ("o37", "qwen3")


def key(i, s, k):
    return hx(["adjudication", s, k, i])


def bit(i, s, k):
    return int(key(i, s, k), 16) % 2


def depends(y):
    return bool(y[0] and y[1] and y[0] != y[1])


def solution(y, w):
    """Pick a single success or a stable representative for equivalent traces."""
    assert y[0] or y[1]
    if depends(y):
        assert w is not None and len(w) == 2 and set(w) <= {0, 1}
        return w
    assert w is None
    return [int(not y[0])] * 2


def visit(row, winner, seed, mode, arm):
    i, views, y, _ = row
    j = bit(i, seed, "shown")
    flip = (
        int(arm == "Crossed" or (arm == "Independent" and bit(i, seed, "fresh")))
        if winner is not None
        else 0
    )
    pick = solution(y, winner)
    if mode == "paired":
        return [(s, pick[s ^ flip]) for s in (j, 1 - j)]
    # The same response comes from only one judge view in all arms.
    return [(j ^ flip, pick[j])]


def data(m, reader):
    chosen, audit = ck.recover(m)
    tr, questions, record = d.load(reader)
    assert len(tr) == 5088 and len(questions) == 16058
    assert {i for i, _, pair, early in tr if depends(pair)} == set(chosen)
    assert len(chosen) == 1139
    return tr, questions, record, chosen, audit


def prepare(tr, chosen, s, mode, arm):
    assert mode in KINDS and arm in ARMS and s in SEEDS
    traces = []
    order = []
    labels = []
    count = Counter()
    for row in sorted(tr, key=lambda z: key(z[0], s, "order")):
        i, x, y, _ = row
        winner = chosen.get(i)
        for shown, idx in visit(row, winner, s, mode, arm):
            assert y[idx] and 0 < len(x[shown]) + len(y[idx]) <= 2048
            traces.append((x[shown], y[idx], None))
            order.append([i, shown])
            labels.append([i, hx(y[idx])])
            if winner is not None:
                count["first" if idx == shown else "last"] += 1
                count["source" + str(idx)] += 1
    n = len(traces)
    assert n == 5088 * (2 if mode == "paired" else 1)
    assert count["first"] + count["last"] == 1139 * (n // 5088)
    den = [sum(len(t) for p, t, e in traces[u : u + 16]) for u in range(0, n, 16)]
    meta = dict(
        steps=n // 16,
        batch=16,
        n=n,
        ids=hx(order),
        target_digest=hx(labels),
        tokens=sum(den),
        denom=hx(den),
        input_digest=hx([q for q, y, e in traces]),
        contract=hx(traces),
        counts=dict(count),
        signal=(count["first"] - count["last"]) / (count["first"] + count["last"]),
    )
    return traces, meta


def audit(tr, chosen, s, mode, plans, proof, v):
    """Independent enumeration in teacher coordinates, then check the loss inputs."""
    n = 2 if mode == "paired" else 1
    tokens = {arm: [] for arm in ARMS}
    diff = 0
    for idx, (i, x, y, early) in enumerate(
        sorted(tr, key=lambda z: hx(["adjudication", s, "order", z[0]]))
    ):
        # Decode the coin independently of visit and bit.
        present = int(hx(["adjudication", s, "shown", i])[-1], 16) & 1
        random = int(hx(["adjudication", s, "fresh", i])[-1], 16) & 1
        selected = chosen.get(i)
        p = plans["Shared"][idx * n : idx * n + n]
        assert len(x) == 2
        if selected:
            assert all(y) and y[0] != y[1] and x[0] != x[1]
        for arm, swap in zip(ARMS, (0, 1, random), strict=True):
            batch = plans[arm][idx * n : idx * n + n]
            swap = swap if selected else 0
            for j, (q, t, e) in enumerate(batch):
                view = present if not j else 1 - present
                request, teacher = (
                    (view, abs(swap - view)) if n == 2 else (abs(swap - view), view)
                )
                assert x[request] == q and not e
                assert t == (y[selected[teacher]] if selected else y[0] or y[1])
                tokens[arm].append(len(t))
            assert sorted(t for _, t, _ in p) == sorted(t for _, t, _ in batch)
            if n == 2:
                assert [x for x, y, e in p] == [x for x, y, e in batch]
            if arm == "Crossed":
                changed = sum(
                    ta != tb for (_, ta, _), (_, tb, _) in zip(p, batch, strict=True)
                )
                required = (
                    2 if selected and selected[0] != selected[1] and n == 2 else 0
                )
                assert changed == required
                diff += changed
    for key in ["denom", "tokens", "n", "batch", "steps"] + (
        ["ids", "input_digest"] if n == 2 else ["target_digest"]
    ):
        assert len({p[key] for p in proof.values()}) == 1
    if n == 2:
        assert diff == 2 * (v["first"] + v["last"])
        assert all(
            abs(proof[arm]["signal"] - k * v["b"]) < 1e-12
            for arm, k in zip(ARMS[:2], (1, -1))
        )
        assert len({r["counts"].get("source0", 0) for r in proof.values()}) == 1
    else:
        assert proof["Shared"]["signal"] == -proof["Crossed"]["signal"]
        assert tokens["Shared"] == tokens["Crossed"] == tokens["Independent"]


def receipt(m, reader):
    return c.DIR / "contracts" / (m + "_" + reader + ".json")


def origin(m, reader):
    return dict(
        teacher=m,
        student=reader,
        protocol=c.LOCK,
        judge=sha256_file(c.files(m)[2]),
        schedule=sha256_file(__file__),
        choice_code=sha256_file(ck.__file__),
        examples=sha256_file(d.path(reader)[1]),
    )


def enroll(m, reader, verify=False):
    tr, ev, record, choices, rec = data(m, reader)
    v = rec["stats"]["AB"]
    programs = {}
    for s in SEEDS:
        for mode in KINDS:
            rows = {}
            info = {}
            for arm in ARMS:
                rows[arm], info[arm] = prepare(tr, choices, s, mode, arm)
            audit(tr, choices, s, mode, rows, info, v)
            programs[f"{mode}_{s}"] = info
    b = v["b"]
    doc = dict(
        source=origin(m, reader),
        input_score=b,
        sign=int(b > 0) - int(b < 0),
        choice_digest=rec["choice_digest"],
        proposal_pairs=record["cases"],
        test=record["test"],
        training=programs,
    )
    dest = receipt(m, reader)
    if not verify and not dest.exists():
        save_json(dest, doc)
    assert load_json(dest) == doc
    print(
        m,
        reader,
        doc["sign"],
        b,
        [round(x["Independent"]["signal"], 4) for x in programs.values()],
    )


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("m", choices=c.MAINS)
    p.add_argument("reader", choices=WRITERS)
    p.add_argument("--verify", action="store_true")
    enroll(**vars(p.parse_args()))
