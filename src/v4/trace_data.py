"""Exactly one unmodified GSM8K problem per training example, without enriching for ties."""

from argparse import ArgumentParser
from collections import Counter
from tiebench import hx, sha256_file, load_json, save_json, model_path
from . import (
    ROOT,
    RUN,
    REPORT,
    path_values as p,
    equation_grade as g,
    invoice_run as v,
    path_pack as cache,
)

PLAN = "d3c8c363318d1bd10408601999a3ce9ac759bf361fbd94920a4c4e9736447614"
FITS = ("p100", "p0", "p50", "p80", "p20", "p65", "p35", "balance100", "balance0")
READERS = ("qwen3", "o37", "gr8", "q314")
SEEDS = (176001, 176002, 176003)
OUT = REPORT / "single_trace"
RAW = RUN / "single_trace"


def valid(reader, arm, seed):
    if reader not in READERS or seed not in SEEDS or arm not in FITS:
        return False
    return reader in p.READERS or (arm in FITS[:3] and seed == SEEDS[0])


def path(reader):
    return RAW / "pack" / (reader + ".gz"), OUT / "pack" / (reader + ".json")


def sources(reader):
    assert sha256_file(ROOT / "prereg/v4_single_trace.md") == PLAN
    m = model_path(reader)
    assert not load_json(m / "config.json").get("attention_dropout", 0)
    return dict(
        model={
            k: sha256_file(m / k)
            for k in (
                "config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "chat_template.jinja",
            )
            if (m / k).is_file()
        },
        source={
            k.__name__: sha256_file(k.__file__) for k in (p, g, g.expr, g.b, v, cache)
        },
        bank={
            part: sha256_file(g.b.OUT / "census" / ("o37_" + part + ".json"))
            for part in ("train", "test")
        },
        program=sha256_file(__file__),
        plan=PLAN,
    )


def order(uid, criterion, seed=None):
    return hx(["single-trace", criterion, seed, uid])


def original():
    pool = []
    for _, i, q, gold, (s, x), (t, y) in g.roster("o37", "train"):
        if g.legal(x) and g.legal(y) and gold in (x.final, y.final):
            pool.append((i, q, gold, s, t, x, y))
    assert len(pool) == len({r[0] for r in pool}) == 5094
    pool.sort(key=lambda r: order(r[0], "keep"))
    return pool[:5088]


def tokenize(reader, tok):
    tr = []
    for i, q, gold, s, t, x, y in original():
        prompts = [
            v.encode(tok, reader, p.display(q, left, r, "choose"))
            for left, r in [(s, t), (t, s)]
        ]
        ok = [x.final == gold, y.final == gold]
        targets = [
            v.labels(tok, p.render(p.trace(z))) if passed else []
            for z, passed in zip([x, y], ok, strict=True)
        ]
        early = any(a != b for a, b in zip(p.trace(x)[:-1], p.trace(y)[:-1])) and all(
            ok
        )
        assert any(ok) and all(
            answer[-1] == tok.eos_token_id for answer in targets if answer
        )
        tr.append([i, prompts, targets, early])
    ev = []
    for task, uid, q, gold, (s, x), (t, y) in g.roster("o37", "test"):
        for j, (left, r) in enumerate([(s, t), (t, s)]):
            prompt = v.encode(tok, reader, p.display(q, left, r, "choose"))
            ev.append([f"{uid}:{j}", prompt])
    assert len(ev) == 16058 and len({k for k, prompt in ev}) == len(ev)
    assert len({q[0] for q in tr}) == len(tr)
    assert {z[0] for z in tr}.isdisjoint(k.rsplit(":", 1)[0] for k, prompt in ev)
    assert max(len(t) for _, t in ev) <= 2048
    if reader in p.READERS:
        raw, _ = cache.read(reader, "test")
        fixed = {
            k: x
            for k, x, t in raw
            if k.startswith("o37:") and k.endswith(("choose0", "choose1"))
        }
        assert len(fixed) == len(ev)
        for k, prompt in ev:
            i, j = k.rsplit(":", 1)
            assert prompt == fixed["o37:" + i + ":choose" + j]
    return tr, ev


def assign(tr, seed, arm):
    assert seed in SEEDS and arm in FITS
    mass = int(arm.removeprefix("balance") if arm.startswith("balance") else arm[1:])
    rows = []
    count = Counter()
    nsteps = 0
    summary = []
    for uid, views, pair, early in sorted(
        tr, key=lambda row: order(row[0], "order", seed)
    ):
        front = int(order(uid, "display", seed), 16) % 2
        draw = int(order(uid, "target", seed), 16)
        select = front if 100 * draw < mass * (1 << 256) else 1 - front
        if not pair[select]:
            select = 1 - select
        q = views[front]
        primary = pair[select]
        secondary = pair[1 - select]
        assert primary
        j = None
        replace = None
        count["source0"] += select == 0
        count["first"] += select == front
        count["wins0"] += bool(pair[0])
        count["wins1"] += bool(pair[1])
        if secondary:
            count["tied"] += 1
            count["tid_first"] += select == front
            count["intermediate"] += early
            if primary != secondary:
                j = next(
                    i for i, (u, w) in enumerate(zip(primary, secondary)) if u != w
                )
                assert primary[:j] == secondary[:j]
                count["different"] += 1
                count["different_first"] += select == front
                if early:
                    count["intermediate_first"] += select == front
                if arm.startswith("balance"):
                    replace = (j, secondary[j], 1)
                    count["changed"] += 1
                nsteps += j
        rows.append((q, primary, replace))
        summary.append((uid, front, select, j))
    inputs = sum(len(x) for x, t, w in rows)
    targets = sum(len(t) for x, t, w in rows)
    maxlen = max(len(x) + len(t) for x, t, w in rows)
    assert len(rows) == 5088 and maxlen <= 2048
    measured = count["different_first"] - count["different"] / 2
    strength = 0 if arm.startswith("balance") else 2 * measured / len(rows)
    return rows, dict(
        steps=len(rows) // 16,
        batch=16,
        items=len(rows),
        counts=dict(count),
        inputs=inputs,
        targets=targets,
        longest=maxlen,
        earlier=nsteps,
        dose=strength,
        assignment=hx(summary),
        contract=hx(rows),
        prefixes=hx([(x, t) for x, t, w in rows]),
        presentation=hx([x for x, t, w in rows]),
    )


def enroll(reader, check):
    inputs = sources(reader)
    tok = p.tokenizers([reader])[reader]
    tr, ev = tokenize(reader, tok)
    private, public = path(reader)
    if not private.exists() and not check:
        cache.write(private, [tr, ev])
    assert list(cache.decode(private)) == [tr, ev]
    schedule = {}
    for seed in SEEDS:
        block = {a: assign(tr, seed, a)[1] for a in FITS if valid(reader, a, seed)}
        if not block:
            continue
        assert len(set(v["presentation"] for v in block.values())) == 1
        if "balance100" in block:
            for suffix in ["0", "100"]:
                x, y = block["p" + suffix], block["balance" + suffix]
                assert (
                    x["prefixes"] == y["prefixes"]
                    and x["targets"] == y["targets"]
                    and x["contract"] != y["contract"]
                )
                assert y["counts"]["changed"] == y["counts"]["different"]
        schedule[str(seed)] = block
    rec = dict(
        reader=reader,
        data=inputs,
        encoded=sha256_file(private),
        train=hx(tr),
        test=hx(ev),
        n=len(ev),
        cases=hx([i for i, pair, x, y in tr]),
        arms=schedule,
    )
    if not public.exists() and not check:
        save_json(public, rec)
    assert load_json(public) == rec
    print(
        "verified",
        reader,
        schedule[str(SEEDS[0])]["p100"]["counts"],
        hx(rec),
        flush=True,
    )


def load(reader):
    private, public = path(reader)
    receipt = load_json(public)
    assert receipt["data"] == sources(reader) and receipt["encoded"] == sha256_file(
        private
    )
    tr, ev = list(cache.decode(private))
    assert receipt["train"] == hx(tr) and receipt["test"] == hx(ev)
    return tr, ev, receipt


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("reader", choices=READERS)
    parser.add_argument("--check", action="store_true")
    enroll(**vars(parser.parse_args()))
