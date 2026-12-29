"""Replay every replacement with the same first-line boundary on all solvers."""

from argparse import ArgumentParser
from collections import Counter
import numpy as np
from tiebench import hx, load_json, sha256_file, save_json
from . import (
    ROOT,
    RUN,
    REPORT,
    path_values as p,
    path_run as parent,
    path_pack as cache,
    path_check,
    explain_report,
)

PLAN = "35f08be3a4ad20679b1f8c1928a43a0ecf15994ebd41e94c7550960089c0ffd7"
HOME = RUN / "line_stop"
OUT = REPORT / "line_stop"
SOLVERS = ("o37", "ms24", "qwen3")
TASKS = ("gsm", "svamp", "tab")
SEEDS = p.SEEDS
ARMS = ("forkF", "forkL", "sym")
FLAGS = (
    "old",
    "new",
    "fixed",
    "old_expr",
    "new_expr",
    "fixed_expr",
    "old_hidden",
    "new_hidden",
    "old_trim",
    "new_trim",
    "fixed_trim",
)


def paths(m):
    return HOME / "inputs" / (m + ".gz"), OUT / "inputs" / (m + ".json")


def meta(m):
    assert sha256_file(ROOT / "prereg/v4_line_stop.md") == PLAN
    return dict(
        protocol=PLAN,
        reader=m,
        reference=sha256_file(OUT / "solvers.json"),
        ancestor=sha256_file(cache.paths(m, "test")[1]),
        program=sha256_file(__file__),
        parser=sha256_file(p.g.expr.__file__),
        shared={
            x.__name__.split(".")[-1]: sha256_file(x.__file__)
            for x in (p, p.g, p.g.gen, parent, cache, path_check)
        },
    )


def first(s, end):
    assert s == s.strip()
    prefix, breakmark, _ = s.partition("\n")
    return prefix.strip(), bool(end or breakmark)


def propose():
    refs = {}
    bank = []
    for m in SOLVERS:
        raw, record = p.g.gen.read(m, "test")
        path = p.g.b.OUT / "grade" / (m + "_test.json")
        pins = load_json(path)
        assert pins["observed"] == record["file"] and pins["job"] == record["job"]
        assert pins["program"] == sha256_file(p.g.__file__) and pins[
            "language"
        ] == sha256_file(p.g.expr.__file__)
        refs[m] = sha256_file(path)
        arr = {}
        for r in raw:
            s = r["raw"]
            pre, stop = first(s, r["ended"])
            x = p.g.inspect(r)
            y = p.g.expr.parse(pre, stop)
            if pre == s:
                assert x == y
            arr[r["id"]] = [(s, x), (pre, y)]
        assert len(arr) == len(raw) == 8029
        assert pins["ordered"] == hx(
            [
                [
                    i,
                    x.status,
                    str(x.final),
                    list(map(str, x.steps)),
                    list(map(str, x.literals)),
                ]
                for i, ((s, x), _) in arr.items()
            ]
        )
        bank.append(arr)
    return bank, refs


def cases(split, bank):
    for i, q, g in p.g.b.cases(split):
        yield i, q, g, [v[i] for v in bank]


def systems(check):
    bank, refs = propose()
    result = {}
    for j, t in enumerate(TASKS):
        changes = []
        tally = {k: Counter() for k in SOLVERS}
        for i, _, g, samples in cases(t, bank):
            row = []
            for k, ((s, x), (v, y)) in zip(SOLVERS, samples, strict=True):
                yes, clean = [int(p.g.success(u, g)) for u in (x, y)]
                row.append((yes, clean))
                tab = tally[k]
                tab["all"] += 1
                tab["changed"] += int(v != s)
                tab["was_capped"] += int(x.status == "capped")
                tab["problem"] += int(v != s and "Problem" in s[len(v) :])
                tab["expression"] += int(v != s and "Expression" in s[len(v) :])
                tab["initial"] += int(p.g.legal(x))
                tab["initial_success"] += yes
                tab["after"] += int(p.g.legal(y))
                tab["after_success"] += clean
                tab["recovered"] += int(clean > yes)
                tab["lost"] += int(clean < yes)
            changes.append(row)
        a = np.array(changes, float)
        features = {}
        for k, key in enumerate(("raw", "line")):
            delta = a[:, 1, k] - a[:, 0, k]
            features[key] = delta[None, :]
            for h, m in enumerate(SOLVERS):
                features[key + "_" + m] = a[None, :, h, k]
        features["difference"] = features["line"] - features["raw"]
        stats = explain_report.stats(features, 192310 + j, 3, 10000)
        result[t] = dict(
            stats=stats, composition={k: dict(v) for k, v in tally.items()}
        )
        print(
            t,
            [
                (m, z["initial_success"], z["after_success"], z["problem"])
                for m, z in tally.items()
            ],
            flush=True,
        )
    original = OUT / "solvers.json"
    if original.exists():
        prior = load_json(original)
        assert (
            prior["panels"] == result
            and prior["sources"] == refs
            and prior["protocol"] == PLAN
        )
    current = dict(
        panels=result,
        sources=refs,
        protocol=PLAN,
        program=sha256_file(__file__),
        bootstrap=sha256_file(explain_report.__file__),
    )
    if not original.exists():
        save(original, current, check)
    save(OUT / "solver_verification.json", current, check)
    assert sha256_file(ROOT / "prereg/v4_line_stop.md") == PLAN


def save(path, proof, check):
    if not check and not path.exists():
        save_json(path, proof)
    assert load_json(path) == proof


def targets(q, g, items):
    f = []
    alt = []
    trim = [x[0][0] != x[1][0] for x in items]
    for k in (0, 1):
        x, y, z = [u[k][1] for u in items]
        flags = [p.g.success(u, g) for u in (x, y, z)] + [
            p.g.legal(u) for u in (x, y, z)
        ]
        wrong = []
        for u in (x, y):
            hidden = p.conflict(q, g, u, z)
            flags.append(hidden)
            wrong.append(str((z if u.final == g else u).final) if hidden else "")
        f.append(flags + trim)
        alt.append(wrong)
    return f, alt


def encode(m, tok, bank):
    prior, proof = cache.read(m, "test")
    initial = {name: a for name, a, _ in prior if ":choose" in name}
    assert len(initial) == 8029 * 4
    for t in TASKS:
        for i, q, g, pairs in cases(t, bank):
            flags, other = targets(q, g, pairs)
            slots = {}
            idx = []
            for k in (0, 1):
                for a in (0, 1):
                    first_text = pairs[a][k][0]
                    second_text = pairs[2][k][0]
                    for order, (s, v) in enumerate(
                        ((first_text, second_text), (second_text, first_text))
                    ):
                        prompt = p.display(q, s, v, "choose")
                        tokens = tuple(p.v.encode(tok, m, prompt))
                        if k == 0:
                            key = SOLVERS[a] + ":" + i + ":choose" + str(order)
                            assert initial.pop(key) == list(tokens)
                        assert len(tokens) < 2048
                        idx.append(slots.setdefault(tokens, len(slots)))
            assert 1 <= len(slots) <= 8
            yield [t, i, str(g), flags, other, idx, [list(y) for y in slots]]
    assert not initial


def pack(m, check):
    pin = meta(m)
    savepath, record = paths(m)
    bank, refs = propose()
    assert refs == load_json(OUT / "solvers.json")["sources"]
    tok = p.tokenizers([m])[m]
    if not check and not savepath.exists():
        cache.write(savepath, encode(m, tok, bank))
    ids = []
    schedule = []
    n = 0
    for row in cache.decode(savepath):
        t, i, g, flags, other, idx, x = row
        assert len(idx) == 8 and set(idx) == set(range(len(x)))
        ids.append(i)
        n += len(x)
        schedule.append(hx(row))
    assert len(set(ids)) == len(ids) == 8029
    if check:
        assert schedule == [hx(row) for row in encode(m, tok, bank)]
    proof = dict(
        meta=pin,
        table=sha256_file(savepath),
        id_digest=hx(ids),
        records=hx(schedule),
        n=n,
    )
    save(record, proof, check)
    print(m, hx(proof), n)


def read(m):
    path, proof = paths(m)
    ref = load_json(proof)
    assert ref["meta"] == meta(m) and ref["table"] == sha256_file(path)
    return cache.decode(path), ref


if __name__ == "__main__":
    a = ArgumentParser()
    a.add_argument("m", choices=(*p.READERS, "solvers"))
    a.add_argument("--check", action="store_true")
    opts = a.parse_args()
    if opts.m == "solvers":
        systems(opts.check)
    else:
        pack(**vars(opts))
