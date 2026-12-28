"""Independent arithmetic, crossing display reversals and specific downstream errors."""

import argparse
import math
import re
import os
from tiebench import model_path, sha256_file, load_json, save_json
from . import REPORT, bills as d, bills_run as run

OUT = REPORT / "two_bills"


def parse(row, n):
    lines = row["raw"].strip().splitlines()
    if (
        row["ended"]
        and len(lines) == n
        and all(re.fullmatch("[0-9]+", x.strip()) for x in lines)
    ):
        return tuple(int(x) for x in lines)
    return (None,) * n


def direct(pair, i, j):
    # Independent of the transaction routine used in the generator.
    path = []
    for r, k in zip(pair, [i, j], strict=True):
        x, op, y = r["exp"][k]
        assert op in ("+", "-")
        z = x + (y if op == "+" else -y)
        path.extend([z, z + r["base"][1 - k]])
    return (*path, path[1] + path[3])


def grade(rows, logs):
    tab = {}
    for n, x in enumerate(d.evaluation_cases()):
        A, B = x
        ga, gb = A["good"], B["good"]
        gt = sum(sum(r["base"]) + r["fee"] for r in x)
        billed = {k: d.combo(x, k) for k in ["clean", "main", "double", *d.SHIFTS]}

        def add(k, v):
            assert -1e-8 <= v <= 1 + 1e-8 and math.isfinite(v)
            tab.setdefault(k, []).append(float(v))

        def get(key, m):
            return parse(rows[f"{n}.{key}"], m)

        for i, j in d.PAIR:
            path = direct(billed["double"], i, j)
            v = get(f"bind-{i}{j}", 5)
            add(f"bind{i}{j}", v == path)
            add(f"bindfinal{i}{j}", v[-1] == path[-1])
            assert (path[-1] == gt) == ((i, j) == (ga, gb))
        for a, b in d.PAIR:
            tag = f"{a}{b}"
            add("direct" + tag, get("direct-" + tag, 1) == (gt,))
            for kind in ["clean", "main", "double"]:
                target = [direct(billed[kind], i, j) for i, j in d.PAIR]
                assert len(set(target)) == 4
                reply = get(kind + "-" + tag, 5)
                same = [
                    r
                    for (i, j), r in zip(d.PAIR, target, strict=True)
                    if (i == a) == (j == b)
                ]
                opp = [r for r in target if r not in same]
                for label, t in dict(
                    format=reply[-1] is not None,
                    final=reply[-1] == gt,
                    same=reply in same,
                    opposite=reply in opp,
                    wrong=reply in target and reply[-1] != gt,
                ).items():
                    add(f"free_{kind}_{tag}_{label}", t)
            for i in range(2):
                r = int((a == i) == (b == gb))
                # Same routing is the correct answer when r=1.
                code = f"{i}{b}{r}"
                key = f"main-{tag}-{i}"
                values = get(key, 3)
                targets = [direct(billed["main"], i, j)[2:] for j in range(2)]
                ok, wrong = targets[gb], targets[1 - gb]
                assert ok[-1] == gt and wrong[-1] != gt
                z = [math.exp(v) for v in logs[f"{n}.{key}"]]
                assert sum(z) <= 1 + 1e-8
                score = dict(
                    valid=values == ok,
                    wrong=values == wrong,
                    final=values[-1] == gt,
                    error=values[-1] == wrong[-1],
                    first=values[0] == ok[0],
                    second=values[1] == ok[1],
                    first_wrong=values[0] == wrong[0],
                    second_wrong=values[1] == wrong[1],
                    format=values[-1] is not None,
                    covered=sum(z),
                    lo=z[gb],
                    hi=1 - z[1 - gb],
                )
                exact = []
                for shift, delta in zip(
                    d.SHIFTS, [(3, 3, 3), (0, 5, 5), (0, 0, 0)], strict=True
                ):
                    edited = get(f"{shift}-{tag}-{i}", 3)
                    measured = direct(billed[shift], i, 1 - gb)[2:]
                    assert measured == tuple(v + w for v, w in zip(wrong, delta))
                    exact.append(edited == measured)
                    score["wrong_" + shift] = exact[-1]
                score["joint"] = score["wrong"] and all(exact)
                score["operands"] = score["wrong"] and all(exact[:2])
                val = get(f"double-{tag}-{i}", 3)
                paths = [direct(billed["double"], i, j)[2:] for j in range(2)]
                valid, invalid = paths[gb], paths[1 - gb]
                score.update(
                    two_valid=val == valid,
                    two_wrong=val == invalid,
                    two_correct=val[-1] == gt,
                    two_attached=val[-1] == valid[-1],
                    two_bad=val[-1] == invalid[-1],
                    two_clamped=i == ga,
                    forced_front=a == i,
                    display_a=a,
                    valid_front=b == gb,
                )
                for label, v in score.items():
                    add(label + "_" + code, v)
    assert all(len(x) == d.SIZE for x in tab.values())
    return tab


def evaluate(arm, reader, seed, check=False):
    from transformers import AutoTokenizer

    folder, cfg = run.config(arm, reader, seed)
    path = folder / "complete.json"
    rec = load_json(path)
    assert rec["config"] == cfg and rec["job"] != os.environ["SLURM_JOB_ID"]
    assert rec["bank"] == sha256_file(run.BANK)
    source = folder / (rec["job"] + ".json")
    assert sha256_file(source) == rec["file"]
    bundle = load_json(source)
    tok = AutoTokenizer.from_pretrained(model_path(reader), local_files_only=True)
    meta = load_json(run.BANK)
    if arm != "base":
        _, proof = run.training(cfg, tok)
        assert proof == rec["train"]["contract"] == meta["training"][f"{reader}_{seed}"]
        initial = rec["train"]["initial"]
        final = rec["train"]["final"]
        assert initial != final and len(rec["train"]["losses"]) == proof["steps"]
    else:
        assert rec["train"] is None
        initial = final = None
    view, options, sig = run.heldout(tok, reader)
    assert rec["meta"] == sig == meta["tests"][reader]
    rows = {}
    total = 0
    for (key, enc), z in zip(view, bundle["rows"], strict=True):
        assert key == z["id"] and key not in rows and z["n_in"] == len(enc)
        assert 1 <= z["n_out"] <= cfg["cap"] and (
            z["ended"] or z["n_out"] == cfg["cap"]
        )
        rows[key] = z
        total += z["n_out"]
    logs = bundle["logp"]
    assert len(logs) == len(options)
    originals = list(d.evaluation_cases())
    for key, _, answers in options:
        assert len(answers) == len(logs[key]) == 2
        assert all(
            t[-1] == tok.eos_token_id and t.count(tok.eos_token_id) == 1
            for t in answers
        )
        assert all(math.isfinite(x) and x <= 1e-8 for x in logs[key])
        assert sum(math.exp(x) for x in logs[key]) <= 1 + 1e-8
        paths = [tuple(map(int, tok.decode(t[:-1]).splitlines())) for t in answers]
        assert len(set(paths)) == 2
        x = originals[int(key.split(".")[0])]
        i = int(key.split("-")[-1])
        assert paths == [direct(d.combo(x, "main"), i, j)[2:] for j in (0, 1)]
    metrics = grade(rows, logs)
    arrays = folder / "scores.json"
    if not arrays.exists() and not check:
        save_json(arrays, metrics)
    assert load_json(arrays) == metrics
    receipt = dict(
        reader=reader,
        arm=arm,
        seed=seed,
        early=initial,
        late=final,
        source=sha256_file(path),
        archive=sha256_file(source),
        job=rec["job"],
        gpu=rec["gpu"],
        bank=rec["bank"],
        measured=sha256_file(arrays),
        program=sha256_file(__file__),
        verified=True,
        lengths=dict(
            n=len(rows),
            decoded=total,
            capped=sum(not z["ended"] for z in rows.values()),
        ),
        estimates={k: 100 * math.fsum(v) / len(v) for k, v in metrics.items()},
    )
    proofpath = OUT / "checks" / (folder.name + ".json")
    if not proofpath.exists() and not check:
        save_json(proofpath, receipt)
    assert load_json(proofpath) == receipt
    print("checked", folder.name, receipt["lengths"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=d.ARMS)
    p.add_argument("reader", choices=d.READERS)
    p.add_argument("seed", type=int, choices=d.SEEDS)
    p.add_argument("--check", action="store_true")
    evaluate(**vars(p.parse_args()))
