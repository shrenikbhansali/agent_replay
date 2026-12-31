"""Independent answer-format diagnostic. Preserve the original free-generation failures."""

import os
import random
import sys
from pathlib import Path
import numpy as np
import torch
from tiebench import hx, sha256_file, model_path
from . import ROOT
from . import award_tables as t, award_train as tr, award_control as control
from .award_data import read, store
from .award_bank import KEYS
from .award_screen import summary

HOME = t.HOME / "readout"
LOCK = ROOT / "prereg/v4_award_readout.md"


def build():
    occupied = {tuple(r["cs"][0]) for r in t.evaluation()}
    for seed, n in ((259001, 384), (259002, 96), (259003, 96)):
        occupied.update(tuple(t.variants(i, stream=seed)[0]["cs"][0]) for i in range(n))
    rng = random.Random(259409)
    cases = []
    while len(cases) < 192:
        x = t.table(rng)
        if tuple(x) in occupied:
            continue
        req = [0, 2, 4, 7, 9, 11]
        i, j = rng.sample(req, 2)
        if x[i] == x[j]:
            continue
        y = x.copy()
        y[i] = rng.choice([a for a in range(1, 10) if a not in (x[i], x[j])])
        assert not t.correct(y, x, req)
        q = []
        for u, v in ((i, j), (j, i)):
            right, wrong = [str(10 * z[u] + z[v]) for z in (x, y)]
            task = (
                f"Return exactly two digits: the value of f({u}) followed by f({v}).\n"
                + t.spec(x, req)
            )
            for programs in ([x, y], [y, x], []):
                body = task + t.display(programs)
                if right in body or wrong in body:
                    break
                q.append((body, right, wrong))
        if len(q) == 6:
            occupied.add(tuple(x))
            cases.append(q)
    return [item for q in cases for item in q]


def trie(tok):
    paths = {
        tuple(tok.encode(f"{i:02}", add_special_tokens=False)): f"{i:02}"
        for i in range(100)
    }
    assert len(paths) == 100 and all(
        p and tok.decode(list(p)) == s for p, s in paths.items()
    )
    assert all(p[:i] not in paths for p in paths for i in range(len(p)))
    nodes = {}
    for p in paths:
        for i, d in enumerate(p):
            nodes.setdefault(p[:i], set()).add(d)
    return paths, {p: sorted(ds) for p, ds in nodes.items()}


def encode(tok, k, cases):
    prefix = tok.encode("Answer: ", add_special_tokens=False)
    return [tr.encode(tok, k, q) + prefix for q, _, _ in cases]


@torch.inference_mode()
def predict(model, tok, ids):
    paths, nodes = trie(tok)
    current = [() for _ in ids]
    for _ in range(max(map(len, paths))):
        need = [i for i, p in enumerate(current) if p not in paths]
        for j in range(0, len(need), 24):
            members = need[j : j + 24]
            batch = tok.pad(
                {"input_ids": [ids[i] + list(current[i]) for i in members]},
                padding=True,
                return_attention_mask=True,
                return_tensors="pt",
            ).to(model.device)
            scores = (
                model(**batch, logits_to_keep=1, use_cache=False).logits[:, -1].float()
            )
            assert torch.isfinite(scores).all()
            for i, row in zip(members, scores, strict=True):
                opts = nodes[current[i]]
                current[i] += (opts[int(row[opts].argmax())],)
    return [paths[p] for p in current]


def source():
    return dict(
        source=sha256_file(Path(__file__)),
        lock=sha256_file(LOCK),
        control=control.source(),
    )


def name(k, arm, sd):
    return HOME / f"{k}-{arm}-{sd}.json"


def run(k, arm, sd):
    from peft import PeftModel

    assert k in KEYS and (
        (arm == "base" and sd == 0) or (arm in t.ARMS and sd in t.SEEDS)
    )
    control.inf.setup()
    model, tok = control.load_model(k)
    sig = "base"
    if arm != "base":
        root = t.HOME / f"{k}-{arm}-{sd}"
        meta = read(root / "complete.json")
        obj = read(root / "fit.json")
        assert meta["cfg"]["data"] == dict(
            control.source(), match=sha256_file(t.HOME / "match.json")
        )
        assert (meta["cfg"]["key"], meta["cfg"]["arm"], meta["cfg"]["seed"]) == (
            k,
            arm,
            sd,
        )
        assert (
            obj["weights"] == sha256_file(root / "adapter/adapter_model.safetensors")
            and obj["id"] == meta["id"]
        )
        model = PeftModel.from_pretrained(
            model, str(root / "adapter"), is_trainable=False
        ).merge_and_unload(safe_merge=True)
        sig = obj["weights"]
    model.eval()
    tok.padding_side = "left"
    data = build()
    ids = encode(tok, k, data)
    pred = predict(model, tok, ids)
    assert len(pred) == 1152
    store(
        name(k, arm, sd),
        dict(
            source=source(),
            prompts=hx(ids),
            aligned=hx(data),
            adapter=sig,
            predictions=pred,
            job=os.environ["SLURM_JOB_ID"],
        ),
    )
    print(k, arm, sd, "decoded", len(pred))


def report():
    tasks = build()
    models = {}
    for k in KEYS:
        results = {}
        gaps = {}
        marker = set()
        for arm in ("base",) + t.ARMS:
            a = []
            for sd in (0,) if arm == "base" else t.SEEDS:
                data = read(name(k, arm, sd))
                assert data["aligned"] == hx(tasks) and data["source"] == source()
                marker.add(data["prompts"])
                a.append(
                    np.array(
                        [
                            [v == right, v == wrong]
                            for v, (_, right, wrong) in zip(
                                data["predictions"], tasks, strict=True
                            )
                        ],
                        float,
                    ).reshape(192, 2, 3, 2)
                )
            x = np.stack(a)
            gaps[arm] = (x[:, :, :, 1, 1] - x[:, :, :, 0, 1]).mean(2)
            results[arm] = {
                lab: dict(
                    correct=float(100 * x[:, :, :, i, 0].mean()),
                    expected_wrong=float(100 * x[:, :, :, i, 1].mean()),
                    other=float(100 * (1 - x[:, :, :, i, :].sum(-1)).mean()),
                    both=float(100 * x[:, :, :, i, 0].prod(2).mean()),
                )
                for i, lab in enumerate(("first", "last", "solo"))
            }
        assert len(marker) == 1
        models[k] = dict(
            absolute=results,
            paired={
                s: summary(0.5 * (gaps[s + "-0"] - gaps[s + "-1"])) for s in t.STATES
            },
        )
    store(HOME / "report.json", dict(models=models, source=source(), n=192))


def fixture():
    from transformers import AutoTokenizer

    cases = build()
    for k in KEYS:
        tok = AutoTokenizer.from_pretrained(model_path(k), local_files_only=True)
        paths, nodes = trie(tok)
        ids = encode(tok, k, cases)
        assert len(ids) == 1152 and len(set(map(hx, ids))) == 1152
        assert all(
            not any(v in tok.decode(i) for v in (a, b))
            for i, (_, a, b) in zip(ids, cases, strict=True)
        )
        print(k, len(paths), len(nodes))
    store(HOME / "fixture.json", dict(passed=True, source=source()))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "fixture":
        fixture()
    elif a[0] == "report":
        report()
    else:
        run(a[0], a[1], int(a[2]))
