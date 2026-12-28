"""Enroll all questions and both independent treatment masks before any model fit."""

from argparse import ArgumentParser
from collections import Counter
from tiebench import hx, sha256_file, save_json, load_json
from . import worked as w, mode_engine, name_design, crossover, math_generate


def bank(check):
    toks = w.p.tokenizers(w.READERS)
    src = list(w.streams())
    tst, counts = w.test_pairs(toks)
    assert all(a[0] == "train" and b[0] == "train" for a, b, _, _ in src)
    train = {w.norm(b[2]) for a, b, _, _ in src} | {w.norm(a[2]) for a, b, _, _ in src}
    overlaps = [sum(w.norm(x[j][2]) in train for x in tst) for j in (0, 1)]
    print("enrolled", counts, "overlap", overlaps, flush=True)
    actor = {}
    materials = {}
    for m, tok in toks.items():
        rows = [w.train_item(tok, m, *z) for z in src]

        def record(part, data):
            path = w.where(m, part)
            if not path.exists() and not check:
                w.pack.write(path, data)
            assert all(a == b for a, b in zip(data, w.pack.decode(path), strict=True))
            return sha256_file(path)

        changes = Counter()
        for a, b, o, qs, ts, j in rows:
            if j is not None:
                for t in ts:
                    for pos, name in ((j, "first"), (j + 1, "next")):
                        z = tok.decode([t[pos]])
                        code = (
                            "digit"
                            if z.isdigit()
                            else ("newline" if z == "\n" else "other")
                        )
                        changes[name + "_" + code] += 1
        print(m, changes, flush=True)
        runs = {str(seed): w.training(rows, seed, "Sym")[1] for seed in w.SEEDS}
        tr = record("train", rows)
        del rows
        tests = [u for a, b in tst for u in w.eval_item(tok, m, a, b)]
        assert len(tests) == len(set(k for k, q, t in tests)) == len(tst) * 22
        longest = max(len(q) for k, q, t in tests)
        assert longest < w.LIMIT and all(len(t) == 2 for k, q, t in tests)
        materials[m] = dict(train=tr, test=record("test", tests))
        actor[m] = dict(
            counts=dict(changes),
            train=runs,
            tokens=longest,
            capped=sum(not t for k, q, ts in tests for t in ts),
            prompts=len(tests),
            test=hx(tests),
        )
        del tests
    meta = dict(
        protocol=w.PLAN,
        program=sha256_file(w.__file__),
        bank=sha256_file(__file__),
        helpers={
            mod.__name__.split(".")[-1]: sha256_file(mod.__file__)
            for mod in (
                mode_engine,
                name_design,
                math_generate,
                crossover,
                w.v,
                w.p,
                w.pack,
                w.p.g,
                w.p.g.expr,
                w.p.g.b,
                w.pack.gen,
            )
        },
        files=materials,
        counts=counts,
        overlaps=overlaps,
        assets={
            m: {p: sha256_file(w.pack.paths(m, p)[1]) for p in ("train", "test")}
            for m in toks
        },
        training=hx([(a[1], b[1], t, o) for a, b, t, o in src]),
        pairs=hx([(a[1], b[1]) for a, b in tst]),
        data=actor,
    )
    if not check and not w.BANK.exists():
        save_json(w.BANK, meta)
    assert load_json(w.BANK) == meta
    print("verified", len(src), len(tst), hx(meta))


if __name__ == "__main__":
    a = ArgumentParser()
    a.add_argument("--check", action="store_true")
    bank(**vars(a.parse_args()))
