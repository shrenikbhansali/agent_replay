"""An answer-only rehearsal with the same labels and no calculation to carry out."""

from argparse import ArgumentParser
from tiebench import hx, sha256_file, save_json, load_json
from . import ROOT, REPORT, RUN, practice_data as pr

PLAN = "16b8a5c4adf5c51fdab230b8ec7680d140322442b71c3f1426fe18f5211060ed"
WRITERS = pr.src.MODELS
SEEDS = pr.src.SEEDS
METHODS = ("Solve16", "Echo16", "Copy16", "EchoAll", "CopyAll")
ARMS = tuple(x + y for x in METHODS for y in ("F", "L"))
OUT = REPORT / "format_practice"
HOME = RUN / "format_practice"
WEIGHTED = True
COPY = "Copy the number printed on the card. Write that number and nothing else."


def pin():
    assert sha256_file(ROOT / "prereg/v4_format_practice.md") == PLAN
    return dict(study=PLAN, script=sha256_file(__file__), old=pr.pin())


def paths(m, s):
    assert m in WRITERS and s in SEEDS
    key = f"{m}_{s}"
    return HOME / "input" / (key + ".gz"), OUT / "input" / (key + ".json")


def cards(blocks, tok, reader):
    inputs = []
    p = pr.d.p
    for i, views, ys, solo, _, answer in blocks:
        assert solo[0] == solo[1] and all(sorted(a) == sorted(ys[0]) for a in ys)
        text = tok.decode(answer[:-1])
        assert p.v.labels(tok, text) == answer
        q = f"A card shows the number {text}. What number does the card show?"
        echo = p.v.encode(tok, reader, p.bare(q))
        copy = p.v.encode(tok, reader, COPY + "\n\n" + q)
        assert len({tuple(x) for x in (*views, solo[0], echo, copy)}) == 5
        assert max(map(len, [echo, copy])) + len(answer) <= 2048
        inputs.append([i, views, ys, [solo[0], echo, copy], answer])
    return inputs


def order(rows, s):
    ranked = sorted((hx(["format-practice", s, row[0]]), row[0]) for row in rows)
    assert len(ranked) == len(set(z[1] for z in ranked)) > 16
    return [k for _, k in ranked[:16]]


def schedule(rows, s, a):
    mode = a[:-1]
    sparse = mode.endswith("16")
    keep = set(order(rows, s)) if sparse else {r[0] for r in rows}
    hist = ("F", "L").index(a[-1])
    choice = ("Solve", "Echo", "Copy").index(
        mode.removesuffix("16").removesuffix("All")
    )
    data = []
    names = []
    widths = []
    steps = []
    worked = []
    questions = []
    for epoch in range(2):
        shuffled = sorted(rows, key=lambda z: hx(["ct-student", s, epoch, z[0]]))
        for start in range(0, len(shuffled), 8):
            base = []
            extra = []
            for i, views, assignments, asks, label in shuffled[start : start + 8]:
                names.append(i)
                base.extend(
                    (p, t, [1] * len(t))
                    for p, t in zip(views, assignments[hist], strict=True)
                )
                if i in keep:
                    questions.append(i)
                    extra.extend([(asks[choice], label, [1] * len(label))] * 2)
            assert len(base) == 16
            batch = base + extra
            worked.extend(base)
            data.extend(batch)
            widths.append(len(batch))
            steps.append(sum(len(t) for p, t, _ in batch))
    assert len(questions) == 2 * len(keep)
    assert len(data) == 4 * (len(rows) + len(keep))
    assert sum(widths) == len(data) and all(
        16 <= w <= 32 and w % 2 == 0 for w in widths
    )
    return data, dict(
        steps=len(widths),
        rows=len(data),
        widths=widths,
        denominator=hx(steps),
        tokens=sum(steps),
        order=hx(names),
        views=hx([x for x, t, y in data]),
        label_order=hx([t for x, t, y in data]),
        worked=hx(worked),
        auxiliary=hx(questions),
        selected=len(keep),
    )


def verify(rows, blocks, parent, s):
    out = {}
    for h in ("F", "L"):
        whole, bare = pr.schedule(blocks, s, "Bare" + h)
        base, work = pr.schedule(blocks, s, "W" + h)
        assert (
            bare == parent["schedules"]["Bare" + h]
            and work == parent["schedules"]["W" + h]
        )
        assert whole == schedule(rows, s, "SolveAll" + h)[0]
        for arm in (*METHODS, "SolveAll"):
            data, desc = schedule(rows, s, arm + h)
            assert desc["worked"] == hx(base)
            assert all(desc[k] == work[k] for k in ("steps", "order"))
            if arm.endswith("All"):
                assert all(
                    desc[k] == bare[k]
                    for k in ("steps", "rows", "denominator", "tokens", "label_order")
                )
            else:
                assert desc["selected"] == 16 and desc["rows"] == work["rows"] + 64
            ref = out.get(("Solve16" if arm.endswith("16") else "EchoAll") + h, desc)
            assert all(ref[k] == v for k, v in desc.items() if k != "views")
            if arm in METHODS:
                assert len(data) == desc["rows"]
                out[arm + h] = desc
    for arm in METHODS:
        first, last = (out[arm + x] for x in ("F", "L"))
        assert first["label_order"] != last["label_order"]
        assert all(
            first[k] == last[k] for k in first if k not in ("label_order", "worked")
        )
    return out


def enroll(m, s, check):
    blocks, _, _, parent = pr.read(m, s)
    reader = pr.bank.other(m)
    rows = cards(blocks, pr.src.tokenizer(reader), reader)
    batch = verify(rows, blocks, parent, s)
    f, doc = paths(m, s)
    if not check and not f.exists():
        pr.d.cache.write(f, rows)
    assert list(pr.d.cache.decode(f)) == rows
    rec = dict(
        pin=pin(),
        teacher=m,
        reader=reader,
        seed=s,
        source=sha256_file(pr.paths(m, s)[1]),
        file=sha256_file(f),
        data=hx(rows),
        n=len(rows),
        order=hx(order(rows, s)),
        evaluation=parent["evaluation"],
        contracts=batch,
    )
    if not check and not doc.exists():
        save_json(doc, rec)
    assert load_json(doc) == rec
    print(m, s, len(blocks), len(batch), hx(rec))


def training(cfg, tok):
    m, s = cfg["teacher"], cfg["seed"]
    f, doc = paths(m, s)
    rec = load_json(doc)
    assert (
        rec["file"] == sha256_file(f)
        and rec["pin"] == pin()
        and cfg["bank"] == sha256_file(doc)
    )
    assert rec["source"] == sha256_file(pr.paths(m, s)[1])
    rows = list(pr.d.cache.decode(f))
    assert rec["data"] == hx(rows) and rec["order"] == hx(order(rows, s))
    data, proof = schedule(rows, s, cfg["arm"])
    assert proof == cfg["contract"] == rec["contracts"][cfg["arm"]]
    return data, proof


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("m", choices=WRITERS)
    p.add_argument("s", type=int, choices=SEEDS)
    p.add_argument("--check", action="store_true")
    enroll(**vars(p.parse_args()))
