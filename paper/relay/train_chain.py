"""Two-stage distillation starting at verified proposal banks and stored judgments."""

from argparse import ArgumentParser
import json
from pathlib import Path
from types import SimpleNamespace
from protocol import coin, display, number, parse, schedule
import fit_core as engine


ARMS = ("Linked", "FreshTies", "FreshSingles", "Independent")


def teacher(rows, s, h):
    for r in rows:
        i, y = r["id"], r["good"]
        show = coin("judge", s, i)
        # Both orders map to the same target unless both distinct traces succeed.
        pick = r[h][show] if all(y) and y[0] != y[1] else int(not y[0])
        assert pick in (0, 1) and y[pick]
        yield r, show, y[pick]


def attempted(rows, s):
    for r in rows:
        yield r, coin("teacher", s, r["id"])


def retained(rows, answers, s):
    result = []
    for (r, show), a in zip(attempted(rows, s), answers, strict=True):
        i, legal = r["id"], r["good"]
        assert a["id"] == i + "_" + str(show)
        assert any(legal) and legal[0] != legal[1]
        values, _ = parse(a)
        if not values:
            continue
        text = "\n".join(map(number, values))
        if text in legal:
            result.append((r, show, text))
    result.sort(key=lambda z: engine.hx(["single-chain-trim", s, z[0]["id"]]))
    return result[: len(result) // 16 * 16]


def student(kept, s, arm):
    assert arm in ARMS
    for r, show, text in kept:
        kind = "FreshTies" if all(r["good"]) else "FreshSingles"
        if arm in ("Independent", kind):
            show = coin("fresh", s, r["id"])
        yield r, show, text


def source(r, show, tok, who):
    x, y = r["proposals"]
    if show:
        x, y = y, x
    return engine.encode(tok, who, display(r["q"], x, y, "choose"))


def generate(path, who, seed, train, test):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM

    torch.backends.cuda.enable_cudnn_sdp(False)
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    blocks = []
    for r, show, text in train:
        x = source(r, show, tok, who)
        y = engine.labels(tok, text)
        assert len(x) + len(y) <= 2048
        blocks.append((r["id"], [x, x], y))
    assert len(blocks) >= 128 and len(blocks) % 16 == 0
    stream = schedule(blocks, seed, "Linked")
    design = SimpleNamespace(WEIGHTED=True, training=lambda cfg, tokenizer: stream)
    net = AutoModelForCausalLM.from_pretrained(
        path,
        device_map={"": 0},
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    net, log = engine.fit(net, tok, {"seed": seed}, design)
    views = [(r["id"] + "_" + str(j), source(r, j, tok, who)) for r, j in test]
    cfg = dict(batch=96, budget=20000, limit=2048, cap=96, probe=False)
    outputs = engine.infer(net, tok, [k for k, x in views], [x for k, x in views], cfg)
    return {"log": log, "rows": outputs}


def tiny_check():
    rows = [
        dict(
            id=str(i),
            good=["10\n60", "42\n18\n60" if i % 2 else None],
            AB=[0, 1],
            BA=[1, 0],
        )
        for i in range(165)
    ]
    s = 199001
    responses = [
        dict(id=r["id"] + "_" + str(j), ended=True, raw="10.0\n60")
        for r, j in attempted(rows, s)
    ]
    responses[0]["ended"] = False
    responses[1]["raw"] = "60"
    responses[2]["raw"] = "10\n61"
    responses[3]["raw"] = "10\n1/0"
    kept = retained(rows, responses, s)
    assert len(kept) == 160 and min(int(r["id"]) for r, _, _ in kept) >= 4
    a, b = (list(teacher(rows, s, h)) for h in ("AB", "BA"))
    assert sum(x[2] != y[2] for x, y in zip(a, b)) == 82
    streams = []
    for arm in ARMS:
        cases = list(student(kept, s, arm))
        blocks = [(r["id"], [[j], [j]], [int(r["id"])]) for r, j, _ in cases]
        streams.append(schedule(blocks, s + 1000, "Linked")[1])
    assert len({r.pop("views") for r in streams}) == 4 and all(
        r == streams[0] for r in streams
    )
    print("Passed target, reply, trimming, display and batch checks.")


def run():
    p = ArgumentParser()
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--data", type=Path)
    p.add_argument("--model")
    p.add_argument("--teacher", choices=["qwen3", "o37"])
    p.add_argument("--seed", type=int, default=199001)
    p.add_argument("--letters", choices=["AB", "BA"])
    p.add_argument("--arm", choices=ARMS)
    p.add_argument("--answers", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.self_test:
        return tiny_check()
    assert a.teacher and a.letters and a.model and a.out and not a.out.exists()
    data = json.loads(a.data.read_text())
    s, who, h = a.seed, a.teacher, a.letters
    all_rows = data["first"] + data["second"] + data["test"]
    assert len({r["id"] for r in all_rows}) == len(all_rows)
    key = [s, who, h, engine.hx(data)]
    if a.arm is None:
        assert a.answers is None
        train = teacher(data["first"], s, h)
        result = generate(a.model, who, s, train, attempted(data["second"], s))
    else:
        earlier = json.loads(a.answers.read_text())
        assert earlier["key"] == key and earlier["arm"] is None
        kept = retained(data["second"], earlier["rows"], s)
        train = student(kept, s, a.arm)
        test = ((r, j) for r in data["test"] for j in (0, 1))
        child = "qwen3" if who == "o37" else "o37"
        result = generate(a.model, child, s + 1000, train, test)
    with a.out.open("x") as f:
        json.dump(dict(key=key, arm=a.arm, **result), f)


if __name__ == "__main__":
    run()
