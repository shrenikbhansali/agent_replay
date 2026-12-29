"""Accept only fully executed replies. Pair by multiset before enrollment."""

from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction
from tiebench import hx, load_json, save_json, sha256_file
from . import checked_teacher as teacher, checked_data as d, checked_sources as src


def other(m):
    return src.MODELS[1 - src.MODELS.index(m)]


def paths(m, s):
    key = f"{m}_{s}"
    return src.HOME / "bank" / (key + ".gz"), src.OUT / "bank" / (key + ".json")


def pin():
    return dict(
        plan=src.verify(),
        source=sha256_file(__file__),
        teaching=sha256_file(teacher.__file__),
        roster=sha256_file(d.STAMP),
        protocol=d.versions(),
        optimizer=sha256_file(teacher.mode_engine.__file__),
    )


def collect(m, s, views):
    start = set()
    finish = set()
    records = []
    logs = {}
    for a in teacher.PRE:
        root, cfg = teacher.station(m, a, s)
        rec, rows = teacher.io.collect(root, cfg)
        tr = rec["training"]
        assert (
            tr["contract"]
            == load_json(d.cache.paths(m, "train")[1])["summary"]["seeds"][
                str(cfg["seed"])
            ]
        )
        start.add(tr["initial"])
        finish.add(tr["final"])
        assert hx(views) == cfg["views"] and len(views) == len(rows)
        for (key, ids), item in zip(views, rows, strict=True):
            assert item["id"] == key and item["n_in"] == len(ids)
        records.append(rows)
        logs[a] = dict(
            source=sha256_file(root / "complete.json"),
            file=rec["file"],
            job=rec["job"],
            initial=tr["initial"],
            final=tr["final"],
        )
    assert len(start) == 1 and len(finish) == 2 and not start.intersection(finish)
    return records, logs


def exact(raw, legal, answer):
    values = d.path_check.parse(raw)[0]
    if not values or values[-1] != Fraction(answer):
        return None
    label = d.p.render(values)
    if label not in legal:
        return None
    assert values == tuple(map(Fraction, label.splitlines()))
    return label


def selection(rows, records):
    totals = Counter()
    seen = [[], []]
    labels = []
    for j, (i, q, s, t, valid, answer, models) in enumerate(rows):
        tie = all(v is not None for v in valid)
        name = "tie" if tie else "single"
        totals[name + "_asked"] += 1
        ab = [[exact(h[2 * j + idx], valid, answer) for idx in (0, 1)] for h in records]
        assert None not in (s, t) and valid[0] != valid[1]
        totals[name + "_pass_replies"] += sum(y is not None for arm in ab for y in arm)
        passed = all(y is not None for arm in ab for y in arm)
        equal = passed and sorted(ab[0]) == sorted(ab[1])
        identified = equal and ab[0] != ab[1]
        # These are diagnostic counts. The sign plays no part in selection.
        labels.append(
            [
                int(tie),
                *(valid.index(y) if y is not None else 2 for arm in ab for y in arm),
                int(passed),
                int(equal),
                int(identified),
                0,
            ]
        )
        if not passed:
            continue
        totals[name + "_pass"] += 1
        if tie:
            for a, h in enumerate(ab):
                totals[f"before_{a}"] += sum(z == v for z, v in zip(h, valid))
        if not equal:
            continue
        assert tie or ab[0][0] == ab[0][1]
        totals[name + "_match"] += 1
        seen[int(not tie)].append([i, j, ab])
    choices = []
    for index, bag in enumerate(seen):
        order = sorted(bag, key=lambda z: hx(["ct-balanced", z[0]]))
        choices.extend(order[: len(bag) if index == 0 else len(seen[0]) // 2])
    choices.sort(key=lambda z: hx(["ct-round", z[0]]))
    choices = choices[: 8 * (len(choices) // 8)]
    for i, j, ab in choices:
        assert i == rows[j][0] and labels[j][6] == 1
        labels[j][-1] = 1
        if labels[j][0] == 1:
            valid = rows[j][4]
            totals["tie_kept"] += 1
            for a, h in enumerate(ab):
                totals[f"kept_{a}"] += sum(z == v for z, v in zip(h, valid))
            if ab[0] != ab[1]:
                assert ab[0] == ab[1][::-1] and set(ab[0]) == set(valid)
                totals["predicted" if ab[0] == valid else "opposite"] += 1
            elif ab[0][0] == ab[0][1]:
                totals["constant"] += 1
            else:
                totals["common_priority"] += 1
        else:
            totals["single_kept"] += 1
    assert totals["tie_kept"] == sum(
        totals[k] for k in ("predicted", "opposite", "constant", "common_priority")
    )
    assert len(choices) == totals["single_kept"] + totals["tie_kept"]
    return choices, labels, dict(totals)


def encode(m, s, rows, selected):
    child = other(m)
    tok = src.tokenizer(child)
    blocks = []
    for i, j, ab in selected:
        k, q, u, v, valid, answer, _ = rows[j]
        assert i == k and sorted(ab[0]) == sorted(ab[1])
        draw = sorted(ab[0])
        if int(hx(["ct-draw", s, i]), 16) % 2:
            draw = draw[::-1]
        prompts = [
            d.p.v.encode(tok, child, d.p.display(q, x, y, "choose"))
            for x, y in ((u, v), (v, u))
        ]
        assert prompts[0] != prompts[1]
        tokens = []
        for h in [*ab, draw]:
            r = []
            for text in h:
                assert text in valid and text.splitlines()[-1] == answer
                label = d.p.v.labels(tok, text)
                assert (
                    tok.decode(label[:-1]) == text
                    and max(map(len, prompts)) + len(label) <= 2048
                )
                r.append(label)
            tokens.append(r)
        assert sorted(tokens[0]) == sorted(tokens[1]) == sorted(tokens[2])
        blocks.append([i, prompts, tokens])
    return blocks


def schedule(blocks, s, arm):
    assert arm in src.ARMS
    j = src.ARMS.index(arm)
    data = []
    history = []
    for epoch in (0, 1):
        ordered = sorted(blocks, key=lambda z: hx(["ct-student", s, epoch, z[0]]))
        for idx, prompts, targets in ordered:
            history.append(idx)
            for a, b in zip(prompts, targets[j], strict=True):
                data.append((a, b, [1] * len(b)))
    assert len(data) == 4 * len(blocks) and len(data) % 16 == 0
    per_step = [
        sum(len(y) for q, y, w in data[i : i + 16]) for i in range(0, len(data), 16)
    ]
    return data, dict(
        steps=len(per_step),
        rows=len(data),
        tokens=sum(per_step),
        denominator=hx(per_step),
        order=hx(history),
        views=hx([a for a, y, w in data]),
        label_bag=hx([sorted(t[j]) for i, p, t in blocks]),
        label_order=hx([y for a, y, w in data]),
    )


def prepare(m, s, verify):
    rows, views, _, _ = d.read(m)
    history, logs = collect(m, s, views)
    selected, labels, counts = selection(rows, history)
    blocks = encode(m, s, rows, selected)
    schedules = {h: schedule(blocks, s, h)[1] for h in src.ARMS}
    for k in schedules["F"]:
        if k != "label_order":
            assert len({r[k] for r in schedules.values()}) == 1
    moved = counts.get("predicted", 0) + counts.get("opposite", 0)
    assert (schedules["F"]["label_order"] != schedules["L"]["label_order"]) == (
        moved > 0
    )
    private, public = paths(m, s)
    if not verify and not private.exists():
        d.cache.write(private, [blocks, labels])
    assert list(d.cache.decode(private)) == [blocks, labels]
    report = dict(
        pin=pin(),
        teacher=m,
        student=other(m),
        seed=s,
        source=logs,
        identities=hx([r[0] for r in rows]),
        schedules=schedules,
        counts=counts,
        eligible=len(blocks) >= 64 and moved > 0,
        kept=len(blocks),
        file=sha256_file(private),
        logged=hx(labels),
        inputs=hx(blocks),
    )
    if not verify and not public.exists():
        save_json(public, report)
    assert load_json(public) == report
    print(m, s, report["eligible"], report["kept"], counts, hx(report))


def training(cfg, tok):
    m = cfg["teacher"]
    s = cfg["seed"]
    private, public = paths(m, s)
    rec = load_json(public)
    assert (
        rec["pin"] == pin()
        and rec["eligible"]
        and rec["student"] == other(m) == cfg["reader"]
    )
    assert sha256_file(public) == cfg["bank"] and rec["file"] == sha256_file(private)
    blocks, labels = d.cache.decode(private)
    assert rec["logged"] == hx(labels) and rec["inputs"] == hx(blocks)
    data, receipt = schedule(blocks, s, cfg["arm"])
    assert receipt == cfg["contract"] == rec["schedules"][cfg["arm"]]
    return data, receipt


WEIGHTED = True

if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("m", choices=src.MODELS)
    cli.add_argument("s", type=int, choices=src.SEEDS)
    cli.add_argument("--verify", action="store_true")
    prepare(**vars(cli.parse_args()))
