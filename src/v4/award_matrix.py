"""Routed training, matched placebo and ordinary alternatives, on development only."""

import sys
from pathlib import Path
import random
import os
import numpy as np
import torch
from tiebench import hx, sha256_file
from . import award_transfer as acq, award_train as tr, ROOT
from .award_data import read, store
from .award_bank import KEYS
from .award_collect import listing
from .derivation_data import GUIDE
from .math_generate import load_model, make_inputs
from .recognition_infer import setup

HOME = acq.HOME
LOCK = ROOT / "prereg/v4_award_matrix.md"
MAIN = ("logged", "local", "outside", "whole", "placebo")
SIMPLE = ("redraw", "shuffle", "both")
AUX = ("first", "later")
UNTRAINED = ("base", "solo")
BLOCKS = tuple(range(6))
DOMAINS = ("math", "code")


def source():
    return dict(
        plan=sha256_file(LOCK),
        decision=sha256_file(HOME / "decision.json"),
        code=sha256_file(Path(__file__)),
        train=tr.identity(),
        banks=[sha256_file(HOME / f"train-{i}.json") for i in BLOCKS],
        evaluation=sha256_file(HOME / "screen-0.json"),
    )


def masks(y, opts, pick, passing):
    # Each competitor can exit a common prefix only once.
    assert pick in passing and opts[pick] == y
    seen = {}
    for j, x in enumerate(opts):
        if j == pick or x == y:
            continue
        seen[j] = next(i for i, (a, b) in enumerate(zip(y, x)) if a != b)
    splits = sorted({seen[j] for j in passing if j in seen})
    after = (
        list(range(max(seen.values()) + 1, len(y)))
        if len(seen) == len(opts) - 1
        else []
    )
    return splits, after


def match(loss, region):
    others = set(range(len(loss))) - set(region)
    selected = []
    errors = []
    if len(others) < len(region):
        return None, []
    for i in sorted(region):

        def pair(j):
            return abs(float(loss[i]) - float(loss[j])), abs(i - j) / len(loss)

        j = min(others, key=lambda j: (pair(j)[0] + 4 * pair(j)[1], j))
        others.remove(j)
        errors.append(pair(j))
        selected.append(j)
    return sorted(selected), errors


def permute(r, b, all_slots=False):
    cs = r["candidates"]
    order = list(range(4)) if all_slots else r["pass_idxs"]
    move = order.copy()
    random.Random(hx(["mix-perm", all_slots, b, r["id"]])).shuffle(move)
    ret = cs.copy()
    for i, j in zip(order, move, strict=True):
        ret[i] = cs[j]
    return ret


def content(r, cs=None, solo=False):
    if solo and r["domain"] == "math":
        return make_inputs(dict(question=r["stem"]))[0]["content"]
    guide = (
        GUIDE
        if r["domain"] == "math"
        else "Write a Python 3 program to solve the problem. Read standard input, write standard output. Return only code. No Markdown."
    )
    return (
        guide
        + "\n\nProblem\n"
        + listing(
            r["stem"], [] if solo else (cs if cs is not None else r["candidates"])
        )
    )


def inputs(tok, k, r, b):
    alt = permute(r, b)
    x = [tr.encode(tok, k, content(r, cs)) for cs in [r["candidates"], alt]]
    assert len(x[0]) == len(x[1])
    opts = [
        tok.encode(v, add_special_tokens=False) + [tok.eos_token_id]
        for v in r["candidates"]
    ]
    pick = r["jud_idx"]
    y = opts[pick]
    assert len(y) > 1 and max(map(len, x)) + len(y) <= 8192
    s, a = masks(y, opts, pick, r["pass_idxs"])
    return x, y, s, a


def maskfile(k, b):
    return HOME / f"masks-{k}-{b}.json"


@torch.inference_mode()
def calibrate(k, b):
    decision = read(HOME / "decision.json")
    assert decision["release"] and k in KEYS and b in BLOCKS
    region = decision["region"]
    train = acq.bank("train", b)
    setup()
    model, tok = load_model(k)
    error = {d: [] for d in DOMAINS}
    miss = 0
    rows = []
    later = 0
    for i, r in enumerate(train):
        x, y, s, a = inputs(tok, k, r, b)
        h = s if region == "split" else a
        placebo = []
        if x[0] != x[1] and h:
            later += int(len(s) > 1)
            ids = torch.tensor([p + y for p in x], device=model.device)
            n = len(y)
            logits = (
                model(input_ids=ids, use_cache=False, logits_to_keep=n + 1)
                .logits[:, :-1]
                .float()
            )
            ce = torch.nn.functional.cross_entropy(
                logits.flatten(0, 1), ids[:, -n:].reshape(-1), reduction="none"
            )
            ce = ce.view(2, n).mean(0).cpu().numpy()
            assert np.isfinite(ce).all()
            placebo, err = match(ce, h)
            if placebo is None:
                miss += 1
            error[r["domain"]].extend(err)
        rows.append(dict(id=r["id"], sig=hx([x, y, s, a]), active=h, placebo=placebo))
        if i % 100 == 0:
            print(k, b, i, miss, flush=True)
    stats = {
        d: dict(
            n=len(err),
            loss=float(np.mean([a for a, _ in err])),
            depth=float(np.mean([z for _, z in err])),
        )
        if err
        else dict(n=0)
        for d, err in error.items()
    }
    ok = not miss and all(
        t["n"] and t["loss"] <= 1 and t["depth"] <= 0.15 for t in stats.values()
    )
    store(
        maskfile(k, b),
        dict(
            rows=rows, source=source(), stats=stats, miss=miss, release=ok, later=later
        ),
    )
    print("matched", k, b, ok, stats, miss, flush=True)


def certify():
    receipt = {}
    for b in BLOCKS:
        for k in KEYS:
            f = maskfile(k, b)
            obj = read(f)
            assert obj["source"] == source()
            receipt[f"{k}-{b}"] = dict(
                signature=sha256_file(f),
                **{t: obj[t] for t in ("release", "stats", "miss", "later")},
            )
    passed = all(x["release"] for x in receipt.values())
    later = (
        read(HOME / "decision.json")["region"] == "split"
        and min(x["later"] for x in receipt.values()) >= 24
    )
    store(
        HOME / "matches.json",
        dict(
            source=source(),
            checks=receipt,
            release=passed,
            later=bool(later and passed),
        ),
    )
    print("passed", passed, "later eligible", later)


def compile_train(tok, k, b, arm):
    m = read(HOME / "matches.json")
    assert m["release"] and m["source"] == source()
    assert m["checks"][f"{k}-{b}"]["signature"] == sha256_file(maskfile(k, b))
    rows = []
    for r, v in zip(acq.bank("train", b), read(maskfile(k, b))["rows"], strict=True):
        x, y, s, a = inputs(tok, k, r, b)
        assert r["id"] == v["id"] and hx([x, y, s, a]) == v["sig"]
        p, q = x
        if arm in SIMPLE:
            if arm in ("shuffle", "both"):
                p = tr.encode(tok, k, content(r, permute(r, b, True)))
            if arm in ("redraw", "both"):
                pick = random.Random(hx(["mix-draw", b, r["id"]])).choice(
                    r["pass_idxs"]
                )
                y = tr.response(tok, r["candidates"][pick])
            rows.append(tr.row(p, None, y, [0] * len(y)))
            continue
        h = set(v["active"])
        universe = set(range(len(y)))
        placebo = set(v["placebo"])
        if p != q:
            assert len(h) == len(placebo) and not h & placebo
        positions = (
            dict(
                logged=set(),
                local=h,
                outside=universe - h,
                whole=universe,
                placebo=placebo,
                first=set(s[:1]),
                later=set(s[1:]),
            )[arm]
            if p != q
            else set()
        )
        rows.append(tr.row(p, q, y, [int(j in positions) for j in range(len(y))]))
    return rows


def evaluation():
    for r in acq.bank("screen", 0):
        yield r, r["label"], r["candidates"]
        if r["label"] == "shift" and len(r["pass_idxs"]) == 1:
            pos = r["pass_idxs"][0]
            cs = r["candidates"].copy()
            good = cs.pop(pos)
            yield r, "first", [good] + cs
            yield r, "last", cs + [good]


def root(k, b, arm):
    return HOME / "runs" / f"{k}-{b}-{arm}"


def fit(k, b, arm):
    assert k in KEYS and b in BLOCKS and arm in MAIN + SIMPLE + AUX + UNTRAINED
    base = arm in UNTRAINED
    assert not base or b == 0
    if arm in SIMPLE + AUX:
        assert read(HOME / "mechanism.json")["release"]
        if arm in AUX:
            assert read(HOME / "matches.json")["later"]

    def render(tok):
        rows = [] if base else compile_train(tok, k, b, arm)
        prompts = [
            tr.encode(tok, k, content(r, cs, arm == "solo"))
            for r, _, cs in evaluation()
        ]
        return rows, prompts

    tr.run(root(k, b, arm), k, arm, 260100 + b, source(), render, 512, base=base)


if __name__ == "__main__":
    os.umask(0o077)
    a = sys.argv[1:]
    if a[0] == "match":
        calibrate(a[1], int(a[2]))
    elif a[0] == "certify":
        certify()
    else:
        fit(a[0], int(a[1]), a[2])
