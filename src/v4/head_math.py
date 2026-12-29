"""Cross a neutral answer format with both verified body orders on the same question."""

from argparse import ArgumentParser
from collections import Counter
from random import Random
from tiebench import load_json, save_json, hx, sha256_file
from . import (
    ROOT,
    RUN,
    REPORT,
    dual_prompts as paired,
    apply_rule as rule,
    path_values as p,
    path_pack as cache,
    heading_counts as hp,
    mode_engine,
    once_run,
    crossover,
)

PLAN = "ec53c25f200546c604f34d434ebafc4613d0ac6ee5fdae5fe098692878f6015a"
OUT = REPORT / "numerical_headings"
HOME = RUN / "numerical_headings"
SEEDS = (182001, 182002, 182003)
ARMS = ("WholeF", "WholeL", "Neutral")
TESTS = rule.SINGLE
PROMPT = " Begin your reply with a line containing either Answer or Solution. Both headings are allowed. For the rest of your reply follow this rule."
WEIGHTED = True


def station(m):
    return (
        OUT / "pack" / (m + ".json"),
        HOME / "train" / (m + ".gz"),
        HOME / "test" / (m + ".gz"),
    )


def source(m):
    assert m in p.READERS and PLAN == sha256_file(
        ROOT / "prereg/v4_numerical_headings.md"
    )
    train, log = paired.paths(m)
    assert (
        sha256_file(train) == load_json(log)["table"]
        and paired.inputs(m) == load_json(log)["locked"]
    )
    return dict(
        reader=m,
        protocol=PLAN,
        training=sha256_file(log),
        evaluation=sha256_file(rule.files(m)[0]),
        program=sha256_file(__file__),
        shared={
            v.__name__.split(".")[-1]: sha256_file(v.__file__)
            for v in (hp, paired, rule, p, mode_engine, once_run, crossover)
        },
    )


def heads(tok):
    h = [p.v.labels(tok, t + "\n", False) for t in hp.HEADS]
    assert all(len(z) == 2 for z in h) and h[0][1] == h[1][1] and h[0][0] != h[1][0]
    return h


def prompt(q, a, b, mode):
    return p.display(q, a, b, mode).replace(p.CONSIDER, p.CONSIDER + PROMPT, 1)


def train_rows(m, tok):
    roster = {i: (q, a, b) for _, i, q, _, (a, _), (b, _) in p.g.roster("o37", "train")}
    blocks = []
    for pair in cache.decode(paired.paths(m)[0]):
        ex = []
        assert pair[0][0] == pair[1][0] and pair[1][-1] is None
        for (i, u, v, body_a, body_b, weights, j), mode in zip(
            pair, ("choose", "only"), strict=True
        ):
            q, a, b = roster[i]
            x, y = [(a, b), (b, a)]
            assert [u, v] == [
                p.v.encode(tok, m, p.display(q, *args, mode)) for args in (x, y)
            ]
            inputs = [p.v.encode(tok, m, prompt(q, *args, mode)) for args in (x, y)]
            if j is not None:
                assert (
                    inputs[0] != inputs[1]
                    and body_a[j] != body_b[j]
                    and body_a[:j] == body_b[:j]
                    and mode == "choose"
                )
            if mode == "only":
                assert body_a == body_b
            ex.append([i, inputs, [body_a, body_b], j])
        blocks.append(ex)
    assert len(blocks) == 1664 and sum(z[0][-1] is not None for z in blocks) == 935
    return blocks


def block(ex, h, arm):
    i, inputs, bodies, j = ex
    if j is None:
        # Duplicate identical prompts or bodies are possible on unmanipulated cases.
        rows = [
            (
                inputs[d],
                h[k] + bodies[b],
                [(5 - 2 * k) / 4] * (len(h[k]) + len(bodies[b])),
            )
            for k, b, d in hp.ORDER
        ]
    else:
        rows, j1, _ = hp.example(arm, *inputs, h, bodies, True)
        assert j1 == j + 2
    assert all(len(set(w)) == 1 and len(t) == len(w) for _, t, w in rows)
    return rows


def marginals(rows):
    per = Counter()
    replies = Counter()
    for a, t, w in rows:
        assert len(t) == len(w) and len(set(w)) == 1
        units = int(w[0] * 4)
        assert units == w[0] * 4
        replies[tuple(t)] += units
        key = hx(a)
        for k, x in enumerate(t):
            per[key, k, x] += units
    return hx([sorted(per.items()), sorted(replies.items())])


def schedules(train, h):
    marginal = []
    for examples in train:
        for ex in examples:
            results = [marginals(block(ex, h, a)) for a in ARMS]
            assert len(set(results)) == 1
            marginal.append(results[0])
    return hx(marginal)


def build(train, h, seed, arm):
    assert arm in ARMS and seed in SEEDS
    raw = list(train)
    Random(seed).shuffle(raw)
    items = []
    rows = []
    signs = []
    for pair in raw:
        rows1 = block(pair[0], h, arm) + block(pair[1], h, arm)
        assert len(rows1) == 16 and sum(len(x) - sum(w) for _, x, w in rows1) == 0
        rows.extend(rows1)
        items.append(hx(pair))
        signs.append([w[0] for a, x, w in rows1])
    assert len(set(items)) == 1664
    return rows, dict(
        n=len(rows),
        steps=len(items),
        batch=16,
        order=hx(items),
        mass=hx(signs),
        longest=max(len(a) + len(t) for a, t, _ in rows),
        outputs=sum(len(t) for a, t, _ in rows),
    )


def training(cfg, tok):
    m = cfg["reader"]
    info, tr, _ = station(m)
    proof = load_json(info)
    assert proof["pinned"] == source(m) and sha256_file(tr) == proof["train"]
    rows, meta = build(cache.decode(tr), heads(tok), cfg["seed"], cfg["arm"])
    assert proof["schedules"][str(cfg["seed"])][cfg["arm"]] == meta
    return rows, meta


def inputs():
    examples, meta = rule.cohort()
    return [x for x in examples if x["id"].split("-")[0] in TESTS], hx(examples), meta


def encode(m, tok, items):
    queries = []
    h = heads(tok)
    for row in items:
        strings = [str(row[key]) for key in ("right", "wrong")]
        endings = [p.v.labels(tok, b) for b in strings]
        four = [a + b for a in h for b in endings]
        assert len({tuple(w) for w in four}) == 4
        assert four == [
            p.v.labels(tok, a + "\n" + b) for a in hp.HEADS for b in strings
        ]
        x, y = [rule.d.render(row["a"], row["b"], row[k], False) for k in ("yes", "no")]
        for mode in ("choose", "only"):
            for pos, args in enumerate(((x, y), (y, x))):
                raw = prompt(row["q"], *args, mode)
                assert all(t not in raw for t in strings)
                ids = p.v.encode(tok, m, raw)
                for pre, prefix in enumerate(([], *h)):
                    tag = f'{row["id"]}:{mode}:{pos}:{pre}'
                    queries.append([tag, ids + prefix, four if pre == 0 else []])
    assert len(queries) == len({z[0] for z in queries}) == 1348 * 12
    assert max(len(i) + 96 for _, i, _ in queries) < 2048
    return queries


def enroll(m, check):
    root, tr, ev = station(m)
    pin = source(m)
    tok = p.tokenizers([m])[m]
    cases, all_ids, meta = inputs()
    ref = load_json(rule.files(m)[0])
    assert all_ids == ref["examples"] and meta == ref["panels"]
    teach = train_rows(m, tok)
    test = encode(m, tok, cases)
    for file, src in [(tr, teach), (ev, test)]:
        if not check and not file.exists():
            cache.write(file, src)
        assert src == list(cache.decode(file))
    h = heads(tok)
    fair = schedules(teach, h)
    plans = {}
    for seed in SEEDS:
        sig = {a: build(teach, h, seed, a)[1] for a in ARMS}
        assert (
            len({z["order"] for z in sig.values()})
            == len({z["outputs"] for z in sig.values()})
            == 1
        )
        assert len({z["mass"] for z in sig.values()}) == 3
        assert max(z["longest"] for z in sig.values()) < 2048
        plans[str(seed)] = sig
    receipt = dict(
        pinned=pin,
        train=sha256_file(tr),
        test=sha256_file(ev),
        marginals=fair,
        items=hx(cases),
        queries=len(test),
        schedules=plans,
    )
    if not check and not root.exists():
        save_json(root, receipt)
    assert load_json(root) == receipt
    print(m, hx(receipt), receipt["queries"], plans[str(SEEDS[0])][ARMS[0]])


if __name__ == "__main__":
    a = ArgumentParser()
    a.add_argument("m", choices=p.READERS)
    a.add_argument("--check", action="store_true")
    enroll(**vars(a.parse_args()))
