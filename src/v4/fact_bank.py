"""Freeze every prompt and token-level assignment, including each target and distractor."""

from argparse import ArgumentParser
from collections import Counter
from random import Random
from tiebench import sha256_file, hx, load_json, save_json
from . import fact_data as d, token_credit as tc, invoice_run as v, path_pack as pack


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
        public=sha256_file(d.once.__file__),
        filter=sha256_file(d.once.BANK),
    )


def assemble(m, tok):
    examples = []
    diag = Counter()
    labels = {}
    for dose in d.DOSES:
        rows = []
        for i, (displays, correct) in enumerate(d.schedule(dose)):
            tie = i < 768
            assert tie == (correct[0] != correct[1])
            assert (displays[0] != displays[1]) == (i < 768 + dose)
            final = correct[0][-1]
            assert final == correct[1][-1]
            assert all(str(final) not in s for s in displays)
            work, quick = (
                [v.encode(tok, m, d.prompt(s, mode)) for s in displays]
                for mode in (0, 1)
            )
            replies = [v.labels(tok, "\n".join(map(str, y))) for y in correct]
            direct = v.labels(tok, str(final))
            assert labels.setdefault(i, [replies, direct]) == [replies, direct]
            masks, _, j = tc.credit_masks(*replies, tie)
            if tie:
                assert (
                    j is not None
                    and correct[0][:-1] == correct[1][-2::-1]
                    and final == sum(correct[0][:-1])
                )
                for z, c in zip(replies, correct):
                    first = v.labels(tok, str(c[0]) + "\n", False)
                    pre = v.labels(tok, "\n".join(map(str, c[:-1])) + "\n", False)
                    assert j + 1 < len(first) and z[: len(first)] == first
                    assert z == pre + direct
                    if dose == 0:
                        diag["first_digit"] += tok.decode([z[j]]).isdigit()
                        diag["next_digit"] += tok.decode([z[j + 1]]).isdigit()
                        diag["next_newline"] += tok.decode([z[j + 1]]) == "\n"
            else:
                assert j is None and direct == replies[0] == replies[1]
            tag = "joint" if tie else "paired" if i < 768 + dose else "alone"
            rows.append(
                [
                    i,
                    tag,
                    work,
                    quick,
                    replies,
                    direct,
                    j,
                    {k: masks[k] for k in d.ARMS[:-1]},
                ]
            )
        examples.append(rows)
    assert diag["first_digit"] == 1536 == diag["next_digit"] + diag["next_newline"]
    assert all(xs[:768] == examples[0][:768] for xs in examples)
    return examples, dict(diag)


def batch(rows, dose, seed, arm):
    rows = rows[d.DOSES.index(dose)]
    assert len(rows) == 1024 and dose in d.DOSES and seed in d.SEEDS
    assert arm in d.ARMS[:-1]
    items = list(rows)
    Random(seed).shuffle(items)
    by = Counter()
    values = []
    track = []
    checks = []
    for i, tag, work, quick, replies, direct, j, masks in items:
        teach = True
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
    assert (
        len(values) == 8192
        and by["joint"] == 768
        and by["paired"] == dose
        and by["alone"] == 256 - dose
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
    data = d.cases()
    items = [[key, v.encode(tok, m, q)] for key, q in d.questions()]
    assert len({k for k, x in items}) == len(items) == 33972
    assert max(len(x) for k, x in items) < 1024
    return items, dict(
        raw=hx(data),
        source={k: cnt for k, (_, cnt) in d.academic().items()},
        panels={t: dict(n=len(z), digest=hx(z)) for t, z in data.items()},
        ordered=hx(items),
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
