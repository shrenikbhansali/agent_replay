"""Change one wrong solution to a correct solution, leaving every other slot fixed."""

import argparse
import time
from .pass_exchange import NEW
from collections import defaultdict
import numpy as np
from tiebench import hx, save_json, load_json, sha256_file, git_head_sha
from . import REPORT, RUN
from .math_transfer import source, ARMS
from .public_census import SUMMARY, read
from .report_competition import as_stats


def path(reader, arm, seed):
    return RUN / "gs_intervene" / f"{reader}_{arm}_{seed}"


def config(reader, arm, seed):
    adapter, ref = source(reader, arm, seed)
    return adapter, dict(reader=reader, arm=arm, seed=seed, training=ref, slates=sha256_file(SUMMARY))


def order(row, sub, position):
    assert sub in ("old", "new") and position in ("first", "last")
    values = row["rest"].copy()
    values.insert(0 if position == "first" else len(values), row[sub])
    passing = tuple(i for i, j in enumerate(values) if j in row["valid"])
    assert len(values) == len(set(values)) and len(passing) == 1 + int(sub == "new")
    return values, passing


def main(reader, arm, seed):
    from exp1318_e16_genselect_perm import _render_genselect_prompt
    from .choice import Example, encode, infer, load_reader
    import torch

    root = path(reader, arm, seed)
    assert not (root / "complete.json").exists()
    panel = read()
    adapter, meta = config(reader, arm, seed)
    model, tok = load_reader(reader, adapter)
    files = {}
    for pos in ("first", "last"):
        for sub in ("old", "new"):
            name = f"{pos}_{sub}"
            rows = []
            permutations = []
            for row in panel:
                oc, passing = order(row, sub, pos)
                texts = [row["candidates"][j] for j in oc]
                messages = _render_genselect_prompt(row["stem"], texts, direct=True)
                ids = encode(tok, reader, messages)
                rows.append(Example(row["id"], ids, len(oc), passing))
                permutations.append(oc)
            summary = dict(
                config=meta,
                order=hx(permutations),
                ids=hx([r.uid for r in rows]),
                inputs=hx([hx(r.prompt) for r in rows]),
                tokens=sum(len(r.prompt) for r in rows),
                longest=max(len(r.prompt) for r in rows),
            )
            assert summary["longest"] <= 12288
            file = root / (name + ".json")
            if file.exists():
                assert load_json(file)["meta"] == summary
            else:
                print("testing", name, len(panel), summary["longest"], summary["tokens"])
                start = time.monotonic()
                results = infer(model, tok, rows, bs=16, tokens=20000)
                save_json(
                    file,
                    dict(
                        meta=summary,
                        scores=results,
                        seconds=time.monotonic() - start,
                        device=torch.cuda.get_device_name(),
                    ),
                )
            files[name] = sha256_file(file)
    save_json(root / "complete.json", dict(config=meta, head=git_head_sha(), files=files))


def checked(reader, arm, seed, panel):
    root = path(reader, arm, seed)
    stage = load_json(root / "complete.json")
    assert stage["config"] == config(reader, arm, seed)[1]
    records = {}
    prompts = {}
    data = {}
    for pos in ("first", "last"):
        scores = {}
        for sub in ("old", "new"):
            name = f"{pos}_{sub}"
            file = root / (name + ".json")
            assert stage["files"][name] == sha256_file(file)
            doc = load_json(file)
            assert doc["meta"]["config"] == stage["config"]
            prompts[name] = doc["meta"]["inputs"]
            records[name] = dict(tokens=doc["meta"]["tokens"], seconds=doc["seconds"])
            idx = []
            correct = []
            prob = []
            orders = []
            for row, j in zip(panel, doc["scores"], strict=True):
                oc, passing = order(row, sub, pos)
                assert j["id"] == row["id"] and j["passed"] == list(passing)
                assert j["k"] == len(oc) == len(j["probs"]) and j["pick"] in range(len(oc))
                p = np.array(j["probs"])
                assert np.all(p >= 0) and abs(p.sum() - 1) < 1.0e-6 and p.max() - p[j["pick"]] < 1e-6
                assert j["correct"] == int(j["pick"] in passing)
                idx.append(j["pick"])
                correct.append(j["correct"])
                orders.append(oc)
                prob.append(p)
            assert hx(orders) == doc["meta"]["order"]
            scores[sub] = dict(pick=np.array(idx), ok=np.array(correct), pr=prob)
        old, new = scores["old"], scores["new"]
        chosen = (
            np.zeros(len(panel), int) if pos == "first" else np.array([len(r["rest"]) for r in panel])
        )
        fail = old["ok"] > new["ok"]
        assert np.all(
            ((old["pick"] != chosen) & (new["pick"] != chosen) & (old["pick"] != new["pick"]))[fail]
        )
        strict = np.array(
            [
                po[i] - po[j] > 2e-6 and pn[j] - pn[i] > 2e-6
                for po, pn, i, j in zip(old["pr"], new["pr"], old["pick"], new["pick"])
            ]
        )
        data[pos] = dict(
            old=old["ok"],
            new=new["ok"],
            gain=new["ok"] - old["ok"],
            broken=fail.astype(int),
            recovered=(old["ok"] < new["ok"]).astype(int),
            strict_loss=(strict & fail).astype(int),
            old_pick=(old["pick"] == chosen).astype(int),
            new_pick=(new["pick"] == chosen).astype(int),
        )
    for k in ("mean", "gap"):
        sign = 1 if k == "mean" else -1
        data[k] = {
            name: (field + sign * data["last"][name]) / (2 if sign == 1 else 1)
            for name, field in data["first"].items()
        }
    return data, prompts, dict(digest=sha256_file(root / "complete.json"), cost=records)


def report(reader, arms, seeds):
    panel = read()
    proof = None
    series = defaultdict(list)
    sources = {}
    for a in arms:
        for seed in seeds:
            s = 140101 if a == "base" else seed
            values, prompts, link = checked(reader, a, s, panel)
            if proof is None:
                proof = prompts
            assert prompts == proof
            sources[f"{a}_{s}"] = link
            for pos, data in values.items():
                for k, x in data.items():
                    series[a, pos, k].append(x)
    series = {k: np.stack(v) for k, v in series.items()}
    if {"original", "ties", "unique", "both"}.issubset(arms):
        for pos, measure in sorted({(k[1], k[2]) for k in series}):
            a, b, c, d = [series[v, pos, measure] for v in ("original", "ties", "unique", "both")]
            series["ties_change", pos, measure] = b - a
            series["unique_change", pos, measure] = c - a
            series["interaction", pos, measure] = d - c - b + a
    out = {}
    for name, mask in [
        ("all", np.ones(len(panel), bool)),
        ("literal", np.array([r["literal"] for r in panel])),
    ]:
        if mask.sum() < 2:
            continue
        table = {}
        for (a, pos, k), entry in as_stats(
            {key: v[:, mask] for key, v in series.items()}, np.flatnonzero(mask)
        ).items():
            table.setdefault(a, {}).setdefault(pos, {})[k] = entry
        out[name] = dict(n=int(mask.sum()), stats=table)
    for a, group in out["all"]["stats"].items():
        print(
            a,
            *[
                round(group["mean"][k]["point"], 2)
                for k in ("old", "new", "gain", "broken", "recovered")
            ],
            "slot gap",
            round(group["gap"]["gain"]["point"], 2),
        )
    record = dict(
        reader=reader,
        arms=arms,
        seeds=seeds,
        panel=sha256_file(SUMMARY),
        artifacts=sources,
        inputs=proof,
        summary=out,
    )
    label = f"{reader}_{len(seeds)}s_{'-'.join(arms)}.json"
    save_json(REPORT / "gs" / "repair" / label, record, overwrite=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("run", "report"))
    p.add_argument("reader", choices=("o37", "qwen3"))
    p.add_argument("arm", nargs="?", choices=ARMS + NEW)
    p.add_argument("--seed", type=int, default=140101)
    p.add_argument("--arms", default=",".join(ARMS))
    p.add_argument("--seeds", default="140101")
    args = p.parse_args()
    if args.phase == "report":
        report(args.reader, args.arms.split(","), list(map(int, args.seeds.split(","))))
    else:
        assert args.arm is not None
        main(args.reader, args.arm, args.seed)
