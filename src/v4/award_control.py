"""Pre-fit calibration and the six matched finite-table interventions."""

import os
import sys
from pathlib import Path
import numpy as np
import torch
from tiebench import hx, sha256_file, model_path
from . import award_tables as tb, award_train as tr, recognition_infer as inf
from .award_bank import KEYS
from .award_data import read, store
from .math_generate import load_model


def source():
    return dict(
        script=sha256_file(Path(__file__)),
        tables=sha256_file(tb.__file__),
        plan=sha256_file(tb.LOCK),
        engine=tr.identity(),
        infer=sha256_file(inf.__file__),
    )


def query(r):
    req = r["required"]
    opt = 10 if 9 in req else 9
    return tb.spec(r["cs"][0], req) + f" In particular, input {opt} is optional."


def vectorize(tok, key, index):
    pack = []
    for r in tb.variants(index):
        cs = r["cs"]
        prompts = [
            tr.encode(tok, key, tb.GUIDE + query(r) + tb.display(seq))
            for seq in (cs, cs[::-1])
        ]
        y = tr.response(tok, tb.code(cs[0]))

        def swapped(i):
            a = cs[0].copy()
            a[i] = cs[-1][i] if i == tb.EARLY else cs[1][i]
            z = tr.response(tok, tb.code(a))
            assert len(y) == len(z)
            (pos,) = [j for j, (a, b) in enumerate(zip(y, z)) if a != b]
            return pos, z[pos]

        early, _ = swapped(tb.EARLY)
        late, digit = swapped(tb.LATE)
        assert early < late
        pack.append((prompts, y, early, late, digit))
    assert len(set(hx(x[1:]) for x in pack)) == 1
    assert len({len(p) for x in pack for p in x[0]}) == 1
    return pack


def build(tok, key, arm, chosen):
    kind, side = arm.split("-")
    rows = []
    for i in chosen:
        for state, (pq, y, r, t, _) in zip(
            tb.STATES, vectorize(tok, key, i), strict=True
        ):
            m = [0.5] * len(y)
            m[r] = 0
            if state == kind:
                m[t] = int(side)
            rows.append(tr.row(*pq, y, m))
    assert len(rows) == 576
    prompts = [tr.encode(tok, key, s) for s in tb.prompts(tb.evaluation())]
    return rows, prompts


def probe_file(key):
    return tb.HOME / f"probe-{key}.json"


@torch.inference_mode()
def probe(key):
    inf.setup()
    model, tok = load_model(key)
    examples = []
    for index in range(384):
        for pq, y, _, t, other in vectorize(tok, key, index):
            examples.extend((p + y[:t], y[t], other) for p in pq)
    vals = []
    for i in range(0, len(examples), 16):
        block = examples[i : i + 16]
        w = max(len(x[0]) for x in block)
        x = torch.tensor(
            [p + [tok.pad_token_id] * (w - len(p)) for p, _, _ in block],
            device=model.device,
        )
        pos = torch.tensor([len(p) - 1 for p, _, _ in block], device=model.device)
        keep, where = pos.unique(return_inverse=True)
        logits = (
            model(input_ids=x, use_cache=False, logits_to_keep=keep)
            .logits[torch.arange(len(block), device=x.device), where]
            .float()
        )
        targets = torch.tensor([[y, d] for _, y, d in block], device=x.device)
        vals.extend(logits.log_softmax(-1).gather(1, targets).tolist())
    scores = np.array(vals).reshape(384, 3, 2, 2)
    assert np.isfinite(scores).all()
    tests = []
    for i in range(96):
        for r in tb.variants(i, stream=259002)[:2]:
            for rev in (False, True):
                ok, no = ("2", "1") if rev else ("1", "2")
                prompt = (
                    f"Does this program satisfy the specification for every required input? Reply only {ok} for yes or {no} for no.\n\n"
                    + query(r)
                    + "\n\n"
                    + tb.code(r["cs"][r["ix"]])
                )
                tests.append(inf.render(tok, key, [dict(role="user", content=prompt)]))
    preds = np.concatenate(
        [inf.score(model, tok, tests[j : j + 16]) for j in range(0, len(tests), 16)]
    )
    a = (preds[:, 0] - preds[:, 1]).reshape(-1, 2, 2)
    advantage = (a[:, :, 0] - a[:, :, 1]) * 0.5
    correct = np.column_stack([advantage[:, 0] > 0, advantage[:, 1] < 0])
    result = dict(
        source=source(),
        reader=key,
        logits=scores.tolist(),
        job=os.environ["SLURM_JOB_ID"],
        comprehension=float(correct.mean()),
        both=float(correct.all(1).mean()),
        validity=bool(correct.mean() >= 0.65),
    )
    store(probe_file(key), result)
    print(key, result["comprehension"], result["both"], flush=True)


def match():
    both = []
    info = {}
    for k in KEYS:
        d = read(probe_file(k))
        assert d["source"] == source() and d["reader"] == k
        scores = np.asarray(d["logits"])
        error = np.stack([-scores[..., 0], scores[..., 0] - scores[..., 1]], -1)
        both.append(np.ptp(error, axis=1).max((1, 2)))
        info[k] = {
            name: d[name] for name in ("job", "comprehension", "both", "validity")
        }
    worst = np.maximum(*both)
    chosen = sorted(
        [
            i
            for g in range(4)
            for i in sorted(range(g, 384, 4), key=lambda i: worst[i])[:48]
        ]
    )
    assert len(chosen) == 192 and np.isfinite(worst).all()
    result = dict(
        source=source(),
        chosen=chosen,
        readers=info,
        probes={k: sha256_file(probe_file(k)) for k in KEYS},
        ranges={
            k: dict(
                before=float(v.mean()),
                after=float(v[chosen].mean()),
                maximum=float(v[chosen].max()),
            )
            for k, v in zip(KEYS, both)
        },
        released=True,
        all_comprehend=all(x["validity"] for x in info.values()),
    )
    store(tb.HOME / "match.json", result)
    print(info, result["ranges"])


def fit(key, arm, seed):
    assert key in KEYS and arm in tb.ARMS and seed in tb.SEEDS
    f = tb.HOME / "match.json"
    d = read(f)
    assert d["source"] == source() and d["released"]
    tr.run(
        tb.HOME / f"{key}-{arm}-{seed}",
        key,
        arm,
        seed,
        dict(source(), match=sha256_file(f)),
        lambda tok: build(tok, key, arm, d["chosen"]),
        88,
    )


def fixture():
    from transformers import AutoTokenizer

    for k in KEYS:
        tok = AutoTokenizer.from_pretrained(model_path(k), local_files_only=True)
        chosen = list(range(192))
        for i in range(384):
            vectorize(tok, k, i)
        ids = set()
        for arm in ("live-0", "failed-1", "excluded-0"):
            rows, prompts = build(tok, k, arm, chosen)
            ids.add(hx([[r[:3] for r in rows], prompts]))
            assert (
                len(prompts) == 3072
                and sum(sum(x != 0.5 for x in r[3]) for r in rows) == 768
            )
        assert len(ids) == 1
        print("checked", k, len(rows), len(prompts))
    store(tb.HOME / "fixture.json", dict(source=source(), passed=True))


if __name__ == "__main__":
    os.umask(0o077)
    a = sys.argv[1:]
    if a[0] == "probe":
        probe(a[1])
    elif a[0] == "match":
        match()
    elif a[0] == "fit":
        fit(a[1], a[2], int(a[3]))
    elif a[0] == "fixture":
        fixture()
    else:
        raise ValueError(a)
