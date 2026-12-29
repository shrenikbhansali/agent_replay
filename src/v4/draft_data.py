"""Crossed token credit on one numerical intermediate, then a full teacher explanation."""

from argparse import ArgumentParser
from collections import Counter
from random import Random
from tiebench import hx, load_json, save_json, sha256_file
from . import ROOT, REPORT, RUN
from . import (
    explain_label as lab,
    explain_data as parent,
    path_values as p,
    path_pack as cache,
    token_credit as credit,
    prose,
)

PLAN = "2d3ac2f21967f52eb80fad390e7108ff3f1254349753fda3602f545de41736ee"
OUT = REPORT / "draft_box"
LOCAL = RUN / "draft_box"
BANK = OUT / "pack.json"
SEEDS = parent.SEEDS
ARMS = ("forkF", "forkL", "sym")
WEIGHTED = True
HEADER = "Calculation\n"
BRIDGE = "\n\nExplanation\n"
MODES = ("free", "valid", "invalid", "bypass")


def header(x):
    if x is None:
        return "Explanation\n"
    return HEADER + p.render(p.trace(x)) + BRIDGE


def extra(tok, x):
    s = header(x)
    ids = tok.encode(s, add_special_tokens=False)
    assert tok.decode(ids) == s
    return ids


def table(m):
    return LOCAL / "pack" / (m + ".gz")


def provenance():
    assert sha256_file(ROOT / "prereg/v4_draft_box.md") == PLAN
    assert parent.info() == load_json(parent.BANK)["protocol"]
    return dict(
        study=PLAN,
        base=sha256_file(parent.BANK),
        source=sha256_file(__file__),
        v=parent.info(),
    )


def first_number(pair, tok, labels):
    x, y = pair
    if not any(a != b for a, b in zip(p.trace(x)[:-1], p.trace(y)[:-1])):
        return None
    a, b = labels
    j = next(i for i, (u, v) in enumerate(zip(a, b)) if u != v)
    assert a[j] != b[j] and a[:j] == b[:j]
    for plan, t in zip(pair, labels, strict=True):
        prefix = HEADER + p.render(p.trace(plan)[:-1]) + "\n"
        before = tok.encode(prefix, add_special_tokens=False)
        if t[: len(before)] != before or j + 1 >= len(before):
            return None
        assert tok.decode(before) == prefix and j >= len(
            tok.encode(HEADER, add_special_tokens=False)
        )
    return j


def panel(toks):
    bank = load_json(parent.BANK)["packed"]
    loaded = {}
    for m in toks:
        assert sha256_file(parent.table(m)) == bank[m]["file"]
        rows, ev = cache.decode(parent.table(m))
        assert (
            len(rows) == 1152 and hx(rows) == bank[m]["tr"] and hx(ev) == bank[m]["ev"]
        )
        loaded[m] = rows
    captions = {m: [] for m in toks}
    count = Counter()
    roster = {row[0]: row for row in lab.roster()}
    marks = []
    for same in zip(*loaded.values(), strict=True):
        ident, _, _, d = same[0]
        i, q, g, s, t, x, y = roster[ident]
        winners = [e for e in (x, y) if e.final == g]
        assert len(winners) == d
        if d == 1:
            winners *= 2
        count["single" if d == 1 else "ties"] += 1
        labels = {}
        at = {}
        for m, (key, inp, prior, n) in zip(toks, same, strict=True):
            tok = toks[m]
            assert (key, n) == (i, d) and inp == parent.prompts({m: tok}, q, s, t)[m]
            answers = []
            for w, b in zip(winners, prior, strict=True):
                original = tok.decode(b[:-1])
                he = extra(tok, w)
                ids = he + b
                assert (
                    ids[-1] == tok.eos_token_id
                    and len(ids) + max(map(len, inp)) <= 2048
                )
                assert tok.decode(ids[:-1]) == header(w) + original
                answers.append(ids)
            assert (answers[0] != answers[1]) == (d == 2)
            at[m] = first_number(winners, tok, answers)
            labels[m] = answers
        active = all(j is not None for j in at.values())
        count["eligible"] += int(active)
        marks.append([i, active])
        for m, (_, inp, _, _) in zip(toks, same, strict=True):
            captions[m].append([i, inp, labels[m], active, at[m] if active else -1])
            count[m + "_digits"] += int(
                active
                and all(
                    any(c.isdigit() for c in toks[m].decode([w[at[m]]]))
                    for w in labels[m]
                )
            )
    assert count["ties"] == 768 and count["single"] == 384 and count["eligible"] > 0
    return captions, dict(count), hx(marks)


def teach(tr, seed, arm):
    assert seed in SEEDS and arm in ARMS
    order = list(tr)
    Random(seed).shuffle(order)
    data = []
    changed = total = eligible = 0
    for key, (a, b), (x, y), active, j in order:
        if active:
            eligible += 1
            masks, _, actual = credit.credit_masks(x, y, True)
            assert actual == j
            weights = masks[arm]
        else:
            weights = [[1] * len(w) for w in (x, x, y, y)]
        for r, (inp, target) in enumerate(((a, x), (b, x), (a, y), (b, y))):
            w = weights[r]
            assert len(target) == len(w)
            if r in (0, 2):
                assert all(u + v == 2 for u, v in zip(w, weights[r + 1], strict=True))
            for k, v in enumerate(w):
                if v != 1:
                    assert active and j == k
                    assert v == 2 * int((r in (0, 3)) == (arm == "forkF"))
                    changed += 1
            total += len(target)
            data.append((inp, target, w))
    assert len(data) == 4608 and changed == (0 if arm == "sym" else 4 * eligible)
    assert total == sum(sum(w) for _, _, w in data)
    return data, dict(
        rows=len(data),
        steps=len(data) // 16,
        tokens=total,
        changes=changed,
        eligible=eligible,
        credit=hx(data),
        indices=hx([row[0] for row in order]),
    )


def prompts(m, tok, task):
    _, (label, i, q, g, (s, x), (t, y)), flags, _ = task
    pre = ["free"]
    append = {"free": []}
    if flags["hidden"]:
        right, wrong = (x, y) if flags["s0"] else (y, x)
        assert right.final == g and wrong.final != g
        pre = list(MODES)
        append.update(
            valid=extra(tok, right), invalid=extra(tok, wrong), bypass=extra(tok, None)
        )
    for mode, ids in zip(
        prose.MODES[1:], parent.prompts({m: tok}, q, s, t)[m], strict=True
    ):
        for kind in pre:
            yield [i + ":" + mode + ":" + kind, ids + append[kind]]


def freeze(check=False):
    toks = p.tokenizers(list(p.READERS))
    info = provenance()
    enroll, stats, chosen = panel(toks)
    print(stats, flush=True)
    packed = {}
    raw = list(parent.evaluation())
    for m, tok in toks.items():
        tr = enroll[m]
        keys = [z[0] for z in tr]
        ev = [row for ex in raw for row in prompts(m, tok, ex)]
        free = [[a.rsplit(":", 1)[0], v] for a, v in ev if a.endswith(":free")]
        earlier = load_json(parent.BANK)["packed"][m]
        assert len(ev) == len(free) + 6 * 924 and hx(free) == earlier["ev"]
        assert set(keys).isdisjoint(k.rsplit(":", 2)[0] for k, v in ev)
        assert len({k for k, v in ev}) == len(ev)
        assert max(len(v) for k, v in ev) <= 2304
        path = table(m)
        if not check and not path.exists():
            cache.write(path, [tr, ev])
        assert list(cache.decode(path)) == [tr, ev]
        by = {str(seed): {a: teach(tr, seed, a)[1] for a in ARMS} for seed in SEEDS}
        for seed, arms in by.items():
            for a, rec in arms.items():
                assert rec["indices"] == earlier["schedules"][seed][a]["indices"]
        packed[m] = dict(
            tr=hx(tr), ev=hx(ev), length=len(ev), file=sha256_file(path), schedules=by
        )
        print(m, len(ev), by[str(SEEDS[0])][ARMS[0]], flush=True)
    doc = dict(protocol=info, stats=stats, packed=packed, roster=chosen)
    if not check and not BANK.exists():
        save_json(BANK, doc)
    assert load_json(BANK) == doc


def training(cfg, tok):
    data, proof = teach(
        next(cache.decode(table(cfg["model"]))), cfg["seed"], cfg["arm"]
    )
    assert proof == cfg["contract"]
    return data, proof


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("--check", action="store_true")
    freeze(**vars(cli.parse_args()))
