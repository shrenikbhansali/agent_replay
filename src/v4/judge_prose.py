"""Matched free explanations chosen by a stock judge aware of A/B labels."""

from argparse import ArgumentParser
from collections import Counter
from random import Random
from time import monotonic
import sys
from tiebench import load_json, save_json, sha256_file, hx
from . import (
    ROOT,
    REPORT,
    RUN,
    judge_letters as letters,
    explain_data as d,
    explain_label as t,
    mode_engine,
    math_generate,
)

PLAN = "3b6eb125846fbddf2457e2f4652ba0bb65baa265f7b53cc8880842fbf3f368d8"
OUT = REPORT / "judge_prose"
RAW = RUN / "judge_prose"
INPUT = OUT / "teaching.json"
SEEDS = (195001, 195002, 195003)
READERS = ("o37", "qwen3")
ARMS = ("AB", "BA")
WEIGHTED = True


def pin():
    assert sha256_file(ROOT / "prereg/v4_letter_explanations.md") == PLAN
    return dict(
        plan=PLAN,
        regular=sha256_file(d.BANK),
        student=sha256_file(__file__),
        judgment=sha256_file(letters.receipt("ms24", "o37")),
        choices=letters.source("ms24", "o37"),
        origin=sha256_file(d.__file__),
        engine=sha256_file(mode_engine.__file__),
    )


def cache(m):
    return RAW / "plans" / (m + ".gz")


def schedule(pool, arm, seed):
    assert arm in ARMS and seed in SEEDS
    order = list(pool)
    Random(seed).shuffle(order)
    data = []
    pairs = []
    for i, qs, ys, which in order:
        k = ARMS.index(arm)
        examples = [
            (q, ys[b], [1] * len(ys[b])) for q, b in zip(qs, which[k], strict=True)
        ]
        assert len(examples) == 2 and sorted(which[0]) == sorted(which[1])
        assert all(len(q) + len(y) <= 1536 and y for q, y, w in examples)
        pairs.append(sorted(p[1] for p in examples))
        data += examples
    den = [sum(len(y) for q, y, w in data[k : k + 16]) for k in range(0, len(data), 16)]
    assert len(data) == len(den) * 16
    return data, dict(
        rows=len(data),
        steps=len(den),
        tokens=sum(den),
        denominator=hx(den),
        problems=hx([w[0] for w in order]),
        inputs=hx([q for q, y, w in data]),
        bags=hx(pairs),
        assignment=hx([y for q, y, w in data]),
    )


def enroll(verify=False):
    original = load_json(d.BANK)
    assert original["protocol"] == d.info()
    # Independently revisit every supplied teacher response and each order.
    examples, counts, teachers = d.collect_examples(d.p.tokenizers(d.p.READERS))
    assert counts == original["summary"] and teachers == original["collection"]
    _, _, _, mapping, _ = letters.data("ms24", "o37")
    folded = []
    totals = Counter()
    for i, prompts, ys, k, agrees in sorted(
        examples, key=lambda e: hx(["letter-prose", e[0]])
    ):
        if k == 2:
            choices = [mapping[z][i] for z in ARMS]
            if sorted(choices[0]) != sorted(choices[1]):
                totals["excluded"] += 1
                continue
            key = (
                "same"
                if choices[0] == choices[1]
                else "switch"
                if choices[0] == [0, 1]
                else "reverse"
            )
        else:
            assert i not in mapping["AB"]
            choices = [[0, 0], [0, 0]]
            key = "single"
        totals[key] += 1
        folded.append([i, prompts, ys, choices, key, int(agrees)])
    n = 8 * (len(folded) // 8)
    totals["trim"] = len(folded) - n
    folded = folded[:n]
    for *_, k, v in folded:
        totals["used_" + k] += 1
        if k != "single":
            totals["aligned_pairs"] += v
    assert totals["single"] == 384 and n + totals["excluded"] + totals["trim"] == 1152
    by = {}
    for m in READERS:
        source = original["packed"][m]
        assert sha256_file(d.table(m)) == source["file"]
        tr, ev = d.cache.decode(d.table(m))
        assert hx(tr) == source["tr"] and hx(ev) == source["ev"]
        assert tr == [[i, prompts[m], ys[m], k] for i, prompts, ys, k, v in examples]
        pool = [[i, prompts[m], ys[m], ch] for i, prompts, ys, ch, k, v in folded]
        plan = {str(s): {a: schedule(pool, a, s)[1] for a in ARMS} for s in SEEDS}
        for v in plan.values():
            assert [k for k in v["AB"] if v["AB"][k] != v["BA"][k]] == ["assignment"]
        file = cache(m)
        if not verify and not file.exists():
            d.cache.write(file, [pool, ev])
        assert list(d.cache.decode(file)) == [pool, ev]
        by[m] = dict(
            tr=hx(pool), ev=source["ev"], file=sha256_file(file), schedules=plan
        )
    fields = dict(
        program=pin(),
        counts=dict(totals),
        enrolled=n,
        evidence=by,
        pairing=hx([[i, ch] for i, p, y, ch, k, v in folded]),
    )
    if not verify and not INPUT.exists():
        save_json(INPUT, fields)
    assert load_json(INPUT) == fields
    print(n, dict(totals), hx(fields))


def station(m, arm, seed):
    assert m in READERS and arm in ARMS and seed in SEEDS
    doc = load_json(INPUT)
    assert doc["program"] == pin()
    info = doc["evidence"][m]
    assert info["file"] == sha256_file(cache(m))
    cfg = dict(
        **t.meta("prose", m),
        study=PLAN,
        arm=arm,
        seed=seed,
        registry=sha256_file(INPUT),
        runner=sha256_file(__file__),
        contract=info["schedules"][str(seed)][arm],
        batch=64,
        budget=17000,
        limit=2048,
        cap=512,
        probe=False,
        items=info["ev"],
        used=info["tr"],
    )
    return RAW / "fits" / f"{m}_{arm}_{seed}", cfg


def inputs(cfg):
    pool, ev = d.cache.decode(cache(cfg["model"]))
    assert hx(ev) == cfg["items"] and hx(pool) == cfg["used"]
    return ev


def training(cfg, tok):
    pool = next(d.cache.decode(cache(cfg["model"])))
    assert hx(pool) == cfg["used"]
    rows, contract = schedule(pool, cfg["arm"], cfg["seed"])
    assert contract == cfg["contract"]
    return rows, contract


def run(m, arm, seed):
    import torch

    torch.backends.cuda.enable_cudnn_sdp(False)
    start = monotonic()
    root, cfg = station(m, arm, seed)
    if (root / "complete.json").exists():
        t.collect(root, cfg)
        return
    ev = inputs(cfg)
    model, tok = math_generate.load_model(m)
    model, proof = mode_engine.fit(model, tok, cfg, sys.modules[__name__])
    assert proof["contract"] == cfg["contract"]
    t.deliver(start, root, cfg, model, tok, ev, proof)


def options(check=False):
    q = ArgumentParser()
    q.add_argument("m", choices=READERS)
    q.add_argument("arm", choices=ARMS)
    q.add_argument("seed", type=int, choices=SEEDS)
    if check:
        q.add_argument("--check", action="store_true")
    return vars(q.parse_args())


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "prepare":
        enroll("--verify" in sys.argv)
    else:
        run(**options())
