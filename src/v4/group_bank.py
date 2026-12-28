"""Freeze every prompt and token-level assignment, including source formula identities."""

from argparse import ArgumentParser
from collections import Counter
from random import Random
from tiebench import sha256_file, hx, load_json, save_json
from . import group_data as d, token_credit as tc, invoice_run as v, path_pack as pack


def paths(m):
    root = d.LOCAL / "pack"
    return (
        root / (m + "_train.gz"),
        root / (m + "_test.gz"),
        d.OUT / "pack" / (m + ".json"),
    )


def source(m):
    assert m in d.WRITERS and sha256_file(d.PLAN) == d.LOCK
    return dict(
        protocol=d.LOCK,
        source=sha256_file(d.__file__),
        packing=sha256_file(__file__),
        masks=sha256_file(tc.__file__),
        tokenizer=pack.sources(m, "train")["model"],
        tasks=d.PINS,
    )


def assemble(m, tok):
    train, test = d.draw()
    examples = []
    diag = Counter()
    for i, (xyz, tag) in enumerate(train):
        tie = tag.startswith("assoc_")
        displays, L, R, ans = d.expressions(xyz, tag)
        correct = (L, R) if tie else [(L, R)[ans]] * 2
        gold = correct[0][-1]
        assert gold == correct[1][-1] and gold not in xyz
        for j, s in enumerate(displays):
            nums, values, side = d.parse(s)
            assert nums == (xyz if j == 0 else xyz[::-1])
            assert values == (L, R)[:: 1 if j == 0 else -1]
            assert values[side][1] == gold
        work, quick = [
            [v.encode(tok, m, d.prompt(s, w)) for s in displays]
            for w in ("work", "direct")
        ]
        assert len({hx(z) for z in work + quick}) == 4
        replies = [v.labels(tok, f"{a}\n{b}") for a, b in correct]
        direct = v.labels(tok, str(gold))
        ms, _, j = tc.credit_masks(*replies, tie)
        if tie:
            assert j is not None
            for z, (a, b) in zip(replies, correct):
                pre = v.labels(tok, f"{a}\n", False)
                assert (
                    z[: len(pre)] == pre
                    and j + 1 < len(pre)
                    and z[len(pre) :] == direct
                )
                diag["first_digit"] += tok.decode([z[j]]).isdigit()
                diag["next_digit"] += tok.decode([z[j + 1]]).isdigit()
                diag["next_newline"] += tok.decode([z[j + 1]]) == "\n"
        else:
            assert j is None and replies[0] == replies[1]
        examples.append(
            [i, tag, work, quick, replies, direct, j, {k: ms[k] for k in d.ARMS[:-1]}]
        )
    assert (
        diag["first_digit"] == 1536
        and diag["next_digit"] + diag["next_newline"] == 1536
    )
    return examples, dict(diag)


def batch(rows, dose, seed, arm):
    assert len(rows) == 1024 and dose in d.DOSES and seed in d.SEEDS
    assert arm in d.ARMS[:-1]
    items = list(rows)
    Random(seed).shuffle(items)
    by = Counter()
    values = []
    track = []
    checks = []
    for i, tag, work, quick, replies, direct, j, masks in items:
        teach = i < 768 + dose
        assert (i < 768) == (j is not None)
        if teach:
            by[tag] += 1
        track.append([i, teach, hx([work, quick, replies, direct, j])])
        for operate in (teach, False):
            p, q = work if operate else quick
            x, y = replies if operate else [direct] * 2
            m = masks[arm] if operate else [[1] * len(x)] * 4
            for n, t in [(0, x), (2, y)]:
                assert len(m[n]) == len(m[n + 1]) == len(t)
                assert all(a + b == 2 for a, b in zip(m[n], m[n + 1]))
                changed = [a for a, c in enumerate(m[n]) if c != 1]
                expected = (
                    []
                    if not operate or j is None or arm == "sym"
                    else [j + int(arm.startswith("next"))]
                )
                assert changed == expected
                if expected:
                    k = expected[0]
                    assert m[n][k] == 2 * int((n == 0) == arm.endswith("F"))
                checks.append(hx([t, [a + b for a, b in zip(m[n], m[n + 1])]]))
                values.extend([(p, t, m[n]), (q, t, m[n + 1])])
    assert len(values) == 8192 and by["assoc_add"] == by["assoc_mul"] == 384
    assert (
        by["implicit"] == dose // 2
        and by["parent_sum"] == by["parent_product"] == dose // 4
    )
    return values, dict(
        steps=512,
        batch=16,
        n=len(values),
        questions_hash=hx(track),
        token_mass=hx(checks),
        tasks=dict(by),
        tokens=sum(len(t) for q, t, w in values),
        max_length=max(len(q) + len(t) for q, t, w in values),
    )


def queries(m, tok):
    data, counts = d.cases()
    items = []
    for tag, i, j, problem, *_ in data:
        for mode in ("work", "direct"):
            key = f"{tag}:{i}:{j}:{mode}"
            x = v.encode(tok, m, d.prompt(problem, mode))
            items.append([key, x])
    assert (
        len({k for k, x in items}) == len(items)
        and max(len(x) for k, x in items) < 1024
    )
    return items, dict(
        raw=hx(data),
        source=counts,
        ordered=hx(items),
        panels=dict(Counter(t[0] for t in data)),
        longest=max(len(x) for k, x in items),
        n=len(items),
    )


def create(reader, check):
    tok = d.p.tokenizers([reader])[reader]
    tr, te, output = paths(reader)
    rows, terms = assemble(reader, tok)
    ev, summary = queries(reader, tok)
    for name, array in ((tr, rows), (te, ev)):
        if not check and not name.exists():
            pack.write(name, array)
        assert all(x == y for x, y in zip(pack.decode(name), array, strict=True))
    result = dict(
        reader=reader,
        source=source(reader),
        tokens=terms,
        train=sha256_file(tr),
        test=sha256_file(te),
        tests=summary,
        schedules={
            f"{dose}_{s}": batch(rows, dose, s, "sym")[1]
            for s in d.SEEDS
            for dose in d.DOSES
        },
    )
    if not check and not output.exists():
        save_json(output, result)
    assert load_json(output) == result
    print(reader, terms, summary["n"], summary["source"])


def load(reader):
    tr, te, output = paths(reader)
    meta = load_json(output)
    assert (
        meta["source"] == source(reader)
        and meta["train"] == sha256_file(tr)
        and meta["test"] == sha256_file(te)
    )
    return list(pack.decode(tr)), list(pack.decode(te)), meta


if __name__ == "__main__":
    arg = ArgumentParser()
    arg.add_argument("reader", choices=d.WRITERS)
    arg.add_argument("--check", action="store_true")
    create(**vars(arg.parse_args()))
