"""Filter with this one response alone. Preserve targets under order re-randomization."""

from collections import Counter
from tiebench import load_json, save_json, hx, sha256_file
from . import logged_writer as writer, logged_data as d, checked_bank as ct

WEIGHTED = True


def students(m):
    return (ct.other(m),) if m in d.WRITERS else d.WRITERS


def paths(m, a, s):
    k = f"{m}_{a}_{s}"
    return d.HOME / "bank" / (k + ".gz"), d.OUT / "bank" / (k + ".json")


def pin():
    return dict(
        source=sha256_file(__file__),
        writer=sha256_file(writer.__file__),
        inputs=sha256_file(d.STAMP),
        protocol=d.sign(),
        filter=sha256_file(ct.__file__),
    )


def filter_logs(rows, coins, items):
    retained = {}
    stats = Counter()
    flags = {}
    for j, (r, x) in enumerate(zip(rows, items, strict=True)):
        i, q, u, v, valid, gold, group = r
        assert i == x["id"] and group in range(4)
        label = ct.exact(x, valid, gold)
        assert label is None or group > 0
        side = -1
        # For rejected singles the position of the valid solution remains known.
        if group == 1:
            side = valid.index(next(w for w in valid if w is not None))
        if label is not None and group == 3:
            side = valid.index(label)
        original = coins["teacher"][j]
        independent = coins["student"][j]
        taken = int(label is not None)
        flags[i] = [group, original, independent, taken, side]
        stats[d.KINDS[group]] += 1
        if label is not None:
            assert label.splitlines()[-1] == gold and i not in retained
            retained[i] = [j, label]
    return retained, flags, dict(stats)


def tally(flags, which):
    result = {}
    for k, key in enumerate(d.KINDS):
        group = [flags[i] for i in which if flags[i][0] == k]
        acc = [r for r in group if r[3]]
        info = dict(
            n=len(group), passing=len(acc), reordered=sum(r[1] != r[2] for r in acc)
        )
        for scope, j in (("teacher", 1), ("independent", 2)):
            usable = [z for z in group if z[4] >= 0]
            info[scope] = dict(
                known=len(usable),
                first=sum(z[4] == z[j] for z in usable),
                first_kept=sum(z[4] == z[j] for z in acc if z[4] >= 0),
            )
        result[key] = info
    return result


def schedule(blocks, s, arm):
    side = d.SIDES.index(arm)
    ids = []
    data = []
    for epoch in (0, 1):
        for i, pp, y in sorted(
            blocks, key=lambda r: hx(["logged-epoch", s, epoch, r[0]])
        ):
            ids.append(i)
            data.append((pp[side], y, [1] * len(y)))
    assert len(data) == len(blocks) * 2 and len(blocks) % 16 == 0
    weights = [
        sum(len(y) for p, y, w in data[j : j + 16]) for j in range(0, len(data), 16)
    ]
    return data, dict(
        order=hx(ids),
        views=hx([p for p, y, w in data]),
        targets=hx([y for p, y, w in data]),
        steps=len(weights),
        rows=len(data),
        tokens=sum(weights),
        denominator=hx(weights),
    )


def build(m, a, s, verify):
    rows, coins, items, pointer = writer.read(m, a, s)
    kept, flags, stats = filter_logs(rows, coins, items)
    ids = sorted(kept, key=lambda i: hx(["logged-trim", s, i]))[
        : 16 * (len(kept) // 16)
    ]
    assert len(kept) - len(ids) < 16
    proof = {}
    archive = {}
    for reader in students(m):
        tok = d.src.tokenizer(reader)
        same, encoded, _, receipts = d.read(reader, s)
        assert same == rows and coins == receipts
        blocks = []
        for i in ids:
            j, text = kept[i]
            assert encoded[j][0] == rows[j][0] == i and text in rows[j][4]
            targets = d.d.p.v.labels(tok, text)
            pair = [encoded[j][1][coins[r][j]] for r in ("teacher", "student")]
            assert max(map(len, pair)) + len(targets) <= 2048
            assert (
                tok.decode(targets[:-1]) == text and text.splitlines()[-1] == rows[j][5]
            )
            blocks.append([i, pair, targets])
        cases = {arm: schedule(blocks, s, arm)[1] for arm in d.SIDES}
        assert all(
            cases["Linked"][k] == cases["Independent"][k]
            for k in cases["Linked"]
            if k != "views"
        )
        proof[reader] = dict(
            schedules=cases,
            bank=hx(blocks),
            changed=sum(p[0] != p[1] for i, p, y in blocks),
        )
        archive[reader] = blocks
    set_ids = set(ids)
    complete = [[i, *f, int(i in set_ids)] for i, f in flags.items()]
    private, public = paths(m, a, s)
    if not verify and not private.exists():
        d.d.cache.write(private, [archive, complete])
    assert list(d.d.cache.decode(private)) == [archive, complete]
    rec = dict(
        teacher=m,
        policy=a,
        seed=s,
        origin=pointer,
        pin=pin(),
        file=sha256_file(private),
        entries=hx(complete),
        counts=stats,
        all=tally(flags, flags),
        used=tally(flags, ids),
        retained=len(kept),
        n=len(ids),
        eligible=len(ids) >= 128,
        ids=hx(ids),
        consumers=proof,
    )
    if not verify and not public.exists():
        save_json(public, rec)
    assert load_json(public) == rec
    print(m, a, s, len(flags), len(kept), len(ids), rec["used"]["distinct"], hx(rec))


def training(cfg, tok):
    m, a, s = cfg["teacher"], cfg["policy"], cfg["seed"]
    private, public = paths(m, a, s)
    record = load_json(public)
    assert (
        record["pin"] == pin()
        and record["eligible"]
        and record["file"] == sha256_file(private)
    )
    assert record["origin"] == sha256_file(writer.station(m, a, s)[0] / "complete.json")
    assert sha256_file(public) == cfg["bank"]
    archive, labels = d.d.cache.decode(private)
    assert hx(labels) == record["entries"]
    reader = cfg["reader"]
    blocks = archive[reader]
    meta = record["consumers"][reader]
    assert meta["bank"] == hx(blocks) and record["ids"] == hx([r[0] for r in blocks])
    data, proof = schedule(blocks, s, cfg["arm"])
    assert proof == cfg["contract"] == meta["schedules"][cfg["arm"]]
    return data, proof


if __name__ == "__main__":
    build(**writer.args(True))
