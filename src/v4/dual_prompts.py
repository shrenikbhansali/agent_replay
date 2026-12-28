"""Work and answer-only training on exactly the same proposal pairs."""

from argparse import ArgumentParser
from collections import Counter
from random import Random
from tiebench import load_json, save_json, sha256_file, hx
from . import (
    ROOT,
    REPORT,
    RUN,
    path_values as p,
    path_pack as cache,
    once,
)

LOCK = "2c5b2528bb304aee1293758ad7f3a184698e6225439a0fa0168e5d54512296af"
PLAN = ROOT / "prereg/v4_paired_instructions.md"
OUT = REPORT / "paired_instructions"
LOCAL = RUN / "paired_instructions"
SEEDS = (178001, 178002, 178003)
ARMS = ("forkF", "forkL", "sym")
SINGLE = ("p100", "p0", "p50", "balance100", "balance0")
WEIGHTED = True


def paths(reader):
    return LOCAL / "tables" / (reader + ".gz"), OUT / "tables" / (reader + ".json")


def inputs(reader):
    assert reader in p.READERS and sha256_file(PLAN) == LOCK
    return dict(
        reader=reader,
        protocol=LOCK,
        script=sha256_file(__file__),
        original=sha256_file(cache.paths(reader, "train")[1]),
        tests=sha256_file(once.BANK),
        parent=sha256_file(p.__file__),
    )


def paired(reader):
    toks = p.tokenizers(p.READERS)
    tok = toks[reader]
    orig, census = p.census(toks)
    frozen, stats = cache.read(reader, "train")
    assert census == stats["counts"]
    source, counts = p.encode_grid(reader, tok, orig)
    assert frozen == source and counts == stats["changes"]
    bank = {
        i: (q, g, u, v, x, y)
        for _, i, q, g, (u, x), (v, y) in p.g.roster("o37", "train")
    }
    design = []
    for i, task, prompts, answers, change in orig:
        if task in ("alone", "execution"):
            continue
        q, g, u, v, x, y = bank[i]
        assert p.g.legal(x) and p.g.legal(y)
        ok = [z for z in (x, y) if z.final == g]
        assert len(ok) == 1 + (task == "ties")
        assert change == (len(ok) == 2 and p.eligible(x, y, toks))
        w = [p.display(q, a, b, "choose") for a, b in ((u, v), (v, u))]
        d = [p.display(q, a, b, "only") for a, b in ((u, v), (v, u))]
        a = (
            list(map(lambda z: p.render(z.steps), ok))
            if len(ok) == 2
            else [p.render(ok[0].steps)] * 2
        )
        b = [p.number(g)] * 2
        assert [z.split("\n")[-1] for z in a] == b
        assert (prompts, answers) == ((d, b) if task == "direct" else (w, a))
        assert all(u.split("\n", 1)[1] == v.split("\n", 1)[1] for u, v in zip(w, d))
        design.extend([(i, task, w, a, change), (i, task, d, b, False)])
    grid, changes = p.encode_grid(reader, tok, design)
    assert len(grid) == 3328 and changes == counts
    assert [r[0] for r in grid[::2]] == [r[0] for r in grid[1::2]]
    assert len(set(x[0] for x in grid)) == 1664
    return list(zip(grid[::2], grid[1::2])), dict(
        census=dict(Counter(y[1] for y in design[::2])),
        changed=changes,
        roster_hash=hx([v[0] for v in grid[::2]]),
    )


def build(rows, seed, arm):
    assert arm in ARMS and seed in SEEDS
    pairs = list(rows)
    Random(seed).shuffle(pairs)
    batch = []
    index = []
    masks = {a: [] for a in ARMS}
    treated = 0
    for w, d in pairs:
        assert w[0] == d[0] and d[-1] is None and d[3] == d[4]
        treated += int(w[-1] is not None)
        index.append(hx([w[:5], d[:5]]))
        for k, u, v, a, b, weights, j in [w, d]:
            for f in ARMS:
                m = weights[f]
                assert all(
                    all(x + y == 2 for x, y in zip(m[h], m[h + 1], strict=True))
                    for h in (0, 2)
                )
                for h, t in enumerate([a, a, b, b]):
                    assert len(t) == len(m[h])
                    nz = [i for i, q in enumerate(m[h]) if q != 1]
                    assert nz == ([j] if j is not None and f != "sym" else [])
                    if nz:
                        assert m[h][j] == 2 * int((f == "forkF") == (h in (0, 3)))
                masks[f].append(hx(m))
            batch.extend(
                (q, t, y)
                for (q, t), y in zip(
                    [(u, a), (v, a), (u, b), (v, b)], weights[arm], strict=True
                )
            )
    assert len(batch) == 13312 and treated == 935 and len(set(index)) == 1664
    return batch, dict(
        n=len(batch),
        steps=832,
        batch=16,
        item_order=hx(index),
        eligible=treated,
        masks={k: hx(v) for k, v in masks.items()},
        outputs=sum(len(t) for q, t, w in batch),
        longest=max(len(q) + len(t) for q, t, w in batch),
    )


def prepare(reader, verify=False):
    rows, selection = paired(reader)
    local, public = paths(reader)
    if not verify and not local.exists():
        cache.write(local, rows)
    reread = list(cache.decode(local))
    assert hx(rows) == hx(reread)
    checks = {}
    for seed in SEEDS:
        checks[str(seed)] = build(reread, seed, "sym")[1]
        assert checks[str(seed)]["longest"] < 2048
    result = dict(
        locked=inputs(reader),
        table=sha256_file(local),
        selection=selection,
        schedules=checks,
    )
    if not verify and not public.exists():
        save_json(public, result)
    assert result == load_json(public)
    print(reader, selection, checks[str(SEEDS[0])]["outputs"])


def training(cfg, tok):
    reader = cfg["reader"]
    local, public = paths(reader)
    proof = load_json(public)
    assert proof["locked"] == inputs(reader) and sha256_file(local) == proof["table"]
    batch, meta = build(cache.decode(local), cfg["seed"], cfg["arm"])
    assert meta == proof["schedules"][str(cfg["seed"])]
    return batch, meta


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("reader", choices=p.READERS)
    cli.add_argument("--verify", action="store_true")
    prepare(**vars(cli.parse_args()))
