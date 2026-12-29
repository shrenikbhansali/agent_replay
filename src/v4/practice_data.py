"""Pair extra final-answer practice with and without the original proposals."""

from argparse import ArgumentParser
from tiebench import hx, load_json, save_json, sha256_file
from . import (
    ROOT,
    REPORT,
    RUN,
    checked_bank as bank,
    checked_data as d,
    checked_sources as src,
)
from . import checked_student as ct

OUT = REPORT / "answer_practice"
DIR = RUN / "answer_practice"
PLAN = "023538fa49cb8becde7a7e07f7d4432a806e524fe2733fb646dcfc38e8cc1eea"
MODES = ("W", "Bare", "Visible")
ARMS = ("WF", "WL", "WDraw", "BareF", "BareL", "VisibleF", "VisibleL")
WEIGHTED = True


def pin():
    assert sha256_file(ROOT / "prereg/v4_answer_practice.md") == PLAN
    return dict(
        plan=PLAN,
        program=sha256_file(__file__),
        origin=bank.pin(),
        student=sha256_file(ct.__file__),
    )


def parts(tag):
    assert tag in ARMS
    mode = next(z for z in MODES if tag.startswith(z))
    return mode, tag[len(mode) :]


def paths(m, s):
    assert m in src.MODELS and s in src.SEEDS
    key = f"{m}_{s}"
    return DIR / "bank" / (key + ".gz"), OUT / "bank" / (key + ".json")


def collect(m, s, child, tok, questions):
    private, public = bank.paths(m, s)
    r = load_json(public)
    blocks, labels = d.cache.decode(private)
    assert r["pin"] == bank.pin() and r["eligible"]
    assert (
        r["inputs"] == hx(blocks)
        and r["file"] == sha256_file(private)
        and r["logged"] == hx(labels)
    )
    assert (r["teacher"], r["student"], r["seed"]) == (m, child, s)
    assert {q[0] for q, flag in zip(questions, labels, strict=True) if flag[-1]} == {
        b[0] for b in blocks
    }
    rows = {q[0]: q for q in questions}
    p = d.p
    out = []
    for i, base, answers in blocks:
        _, q, u, v, valid, gold, _ = rows[i]
        show = [(u, v), (v, u)]
        assert base == [
            p.v.encode(tok, child, p.display(q, a, b, "choose")) for a, b in show
        ]
        short = [p.v.encode(tok, child, p.display(q, a, b, "only")) for a, b in show]
        solo = [p.v.encode(tok, child, p.bare(q))] * 2
        label = p.v.labels(tok, gold)
        assert (
            tok.decode(label[:-1]) == gold
            and max(len(z) for z in short + solo) + len(label) <= 2048
        )
        assert short[0] != short[1] and len(set(map(tuple, base + short + solo))) == 5
        for pair in answers:
            for seq in pair:
                text = tok.decode(seq[:-1])
                assert text in valid and text.splitlines()[-1] == gold
                assert seq == p.v.labels(tok, text)
            assert sorted(pair) == sorted(answers[0])
        out.append([i, base, answers, solo, short, label])
    return out, r, sha256_file(public)


def schedule(blocks, s, arm):
    mode, a = parts(arm)
    j = src.ARMS.index(a)
    data = []
    order = []
    counts = []
    for epoch in (0, 1):
        shuffled = sorted(blocks, key=lambda z: hx(["ct-student", s, epoch, z[0]]))
        for start in range(0, len(shuffled), 8):
            group = shuffled[start : start + 8]
            assert len(group) == 8
            original = []
            auxiliary = []
            for i, views, ys, solo, short, label in group:
                order.append(i)
                original.extend(
                    (p, t, [1] * len(t)) for p, t in zip(views, ys[j], strict=True)
                )
                if mode != "W":
                    auxiliary.extend(
                        (p, label, [1] * len(label))
                        for p in (solo if mode == "Bare" else short)
                    )
            data.extend(original + auxiliary)
            counts.append(sum(len(t) for p, t, w in original + auxiliary))
    width = 16 if mode == "W" else 32
    assert len(data) == len(counts) * width
    check = dict(
        steps=len(counts),
        rows=len(data),
        width=width,
        tokens=sum(counts),
        denominator=hx(counts),
        order=hx(order),
        views=hx([a for a, y, w in data]),
        label_bag=hx([sorted(b[2][j]) for b in blocks]),
        label_order=hx([y for a, y, w in data]),
    )
    return data, check


def compare(blocks, receipt, s):
    schedules = {}
    for arm in ARMS:
        mode, a = parts(arm)
        rows, proof = schedule(blocks, s, arm)
        old = receipt["schedules"][a]
        assert all(proof[k] == old[k] for k in ("steps", "order", "label_bag"))
        assert [
            x for j, x in enumerate(rows) if j % proof["width"] < 16
        ] == bank.schedule([z[:3] for z in blocks], s, a)[0]
        if mode == "W":
            assert {k: proof[k] for k in old} == old
        schedules[arm] = proof
    for m in MODES:
        variants = [v for k, v in schedules.items() if parts(k)[0] == m]
        assert all(
            len({z[k] for z in variants}) == 1
            for k in variants[0]
            if k != "label_order"
        )
        assert len({z["label_order"] for z in variants}) >= 2
    for a in ("F", "L"):
        b = schedules["Bare" + a]
        v = schedules["Visible" + a]
        assert [k for k in b if b[k] != v[k]] == ["views"]
    return schedules


def evaluation(child, ev, marks):
    views = dict(ev)
    final = {
        k: v
        for k, v, _ in d.cache.read(child, "test")[0]
        if k.startswith("o37:") and ":only" in k
    }
    inputs = []
    info = {}
    for task, n in zip(d.DOMAINS, d.HIDDEN, strict=True):
        keep = [r for r in marks[task] if r[4]]
        assert len(keep) == n
        info[task] = keep
        for i, g, a, b, hit, r, w in keep:
            assert a != b and hit and r and w
            for mode in ("work", "direct"):
                for j in (0, 1):
                    k = f"{i}:{mode}:{j}"
                    if task in d.PRIMARY:
                        p = (
                            views.pop(f"o37:{i}:choose{j}")
                            if mode == "work"
                            else final.pop(f"o37:{i}:only{j}")
                        )
                    else:
                        p = views.pop(k)
                    inputs.append([k, p])
    assert len(inputs) == len(dict(inputs)) == 8716 and not final
    assert (
        sum(len(r.splitlines()) == len(w.splitlines()) == 1 for *_, r, w in info["tab"])
        == 137
    )
    return inputs, info


def enroll(m, s, verify):
    child = bank.other(m)
    questions, _, ev, marks = d.read(child)
    blocks, r, pointer = collect(m, s, child, src.tokenizer(child), questions)
    schedules = compare(blocks, r, s)
    inputs, info = evaluation(child, ev, marks)
    private, public = paths(m, s)
    data = [blocks, inputs, info]
    if not verify and not private.exists():
        d.cache.write(private, data)
    assert list(d.cache.decode(private)) == data
    report = dict(
        pin=pin(),
        teacher=m,
        reader=child,
        seed=s,
        source=pointer,
        bank=hx(blocks),
        evaluation=hx(inputs),
        score=hx(info),
        schedules=schedules,
        archive=sha256_file(private),
        n=len(blocks),
        identities=hx([b[0] for b in blocks]),
    )
    if not verify and not public.exists():
        save_json(public, report)
    assert load_json(public) == report
    print(m, child, s, len(blocks), schedules["WF"]["steps"], hx(report))


def read(m, s):
    private, public = paths(m, s)
    r = load_json(public)
    assert r["pin"] == pin() and r["source"] == sha256_file(bank.paths(m, s)[1])
    assert r["archive"] == sha256_file(private)
    assert (r["teacher"], r["reader"], r["seed"]) == (m, bank.other(m), s)
    data = tuple(d.cache.decode(private))
    assert [hx(x) for x in data] == [r[k] for k in ("bank", "evaluation", "score")]
    return (*data, r)


def training(cfg, tok):
    m = cfg["teacher"]
    s = cfg["seed"]
    arm = cfg["arm"]
    blocks, _, _, rec = read(m, s)
    assert cfg["bank"] == sha256_file(paths(m, s)[1]) and cfg["reader"] == rec["reader"]
    rows, proof = schedule(blocks, s, arm)
    assert proof == cfg["contract"] == rec["schedules"][arm]
    return rows, proof


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("m", choices=src.MODELS)
    cli.add_argument("s", type=int, choices=src.SEEDS)
    cli.add_argument("--verify", action="store_true")
    enroll(**vars(cli.parse_args()))
